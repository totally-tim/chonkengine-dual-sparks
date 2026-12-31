#include "comm/allreduce_kernels.cuh"
#include "core/model_dims.h"
#include "kernels/common/pdl.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace chonkengine::comm {
namespace {

constexpr int kFusedThreads  = 512;
constexpr int kBulkThreads   = 256;
constexpr int kMaxBulkBlocks = 512;

inline void check_comm_launch(cudaError_t err, const char* name) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(name) + " launch failed: " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ void st_release_sys_u64(std::uint64_t* ptr, std::uint64_t val) {
    const unsigned long long v = static_cast<unsigned long long>(val);
    asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(v) : "memory");
}

__device__ __forceinline__ std::uint64_t ld_acquire_sys_u64(const std::uint64_t* ptr) {
    unsigned long long v = 0;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return static_cast<std::uint64_t>(v);
}

__device__ __forceinline__ uint4 ld_cv_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint2 ld_cs_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_cv_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ std::uint16_t ld_cs_u16(const void* ptr) {
    unsigned short v = 0;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return static_cast<std::uint16_t>(v);
}

__device__ __forceinline__ std::uint64_t ld_cv_u64(const void* ptr) {
    unsigned long long v = 0;
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return static_cast<std::uint64_t>(v);
}

__device__ __forceinline__ std::uint16_t ld_cv_u16(const void* ptr) {
    unsigned short v = 0;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(ptr) : "memory");
    return static_cast<std::uint16_t>(v);
}

__device__ __forceinline__ float4 ld_cs_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_ca_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

// Guardrail A: On GB10 (sm_121a-only builds), ld.acquire.sys.global.u64 on the RDMA trailer
// emits CCTL.IVALL so subsequent ConnectX-7 DMA payload loads via ld.global.ca / ld.global.cs
// are coherent. On sm_120a / fat binaries, retain ld.global.cv.
__device__ __forceinline__ uint4 ld_rx_u4(const void* ptr) {
#if defined(CHONKENGINE_GB10)
    return ld_ca_u4(ptr);
#else
    return ld_cv_u4(ptr);
#endif
}

__device__ __forceinline__ uint4 ld_rx_stream_u4(const void* ptr) {
#if defined(CHONKENGINE_GB10)
    return ld_cs_u4(ptr);
#else
    return ld_cv_u4(ptr);
#endif
}

__device__ __forceinline__ uint2 ld_rx_stream_u2(const void* ptr) {
#if defined(CHONKENGINE_GB10)
    return ld_cs_u2(ptr);
#else
    return ld_cv_u2(ptr);
#endif
}

__device__ __forceinline__ std::uint16_t ld_rx_stream_u16(const void* ptr) {
#if defined(CHONKENGINE_GB10)
    return ld_cs_u16(ptr);
#else
    return ld_cv_u16(ptr);
#endif
}

__device__ __forceinline__ float4 ld_nc_f4(const float* ptr) {
    float4 v;
    asm volatile("ld.global.nc.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_nc_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.nc.f32 %0, [%1];"
                 : "=f"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_acquire_gpu_u32(const std::uint32_t* ptr) {
    std::uint32_t v = 0;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_gpu_u32(std::uint32_t* ptr, std::uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void st_relaxed_gpu_u32(std::uint32_t* ptr, std::uint32_t val) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ std::uint64_t ld_acquire_gpu_u64(const std::uint64_t* ptr) {
    unsigned long long v = 0;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return static_cast<std::uint64_t>(v);
}

__device__ __forceinline__ void st_release_gpu_u64(std::uint64_t* ptr, std::uint64_t val) {
    const unsigned long long v = static_cast<unsigned long long>(val);
    asm volatile("st.release.gpu.global.u64 [%0], %1;" : : "l"(ptr), "l"(v) : "memory");
}

__device__ __forceinline__ std::uint64_t ld_relaxed_gpu_u64(const std::uint64_t* ptr) {
    unsigned long long v = 0;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return static_cast<std::uint64_t>(v);
}

__device__ __forceinline__ void st_relaxed_gpu_u64(std::uint64_t* ptr, std::uint64_t val) {
    const unsigned long long v = static_cast<unsigned long long>(val);
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" : : "l"(ptr), "l"(v) : "memory");
}

// GPU-coherent accessors for DeviceSeqState::ar_seq so PDL-overlapped multi-CTA kernels across
// SMs never read a stale ar_seq from SM L1 cache.
__device__ __forceinline__ std::uint64_t ld_ar_seq(const DeviceSeqState* state) {
    return ld_acquire_gpu_u64(&state->ar_seq);
}

__device__ __forceinline__ void st_ar_seq(DeviceSeqState* state, std::uint64_t seq) {
    st_release_gpu_u64(&state->ar_seq, seq);
}

__device__ __forceinline__ std::uint32_t atom_add_acq_rel_gpu_u32(std::uint32_t* ptr,
                                                                  std::uint32_t val) {
    std::uint32_t old = 0;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(ptr), "r"(val)
                 : "memory");
    return old;
}

__device__ __forceinline__ void atom_add_relaxed_gpu_u64(std::uint64_t* ptr, std::uint64_t val) {
    const unsigned long long v = static_cast<unsigned long long>(val);
    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" : : "l"(ptr), "l"(v) : "memory");
}

// GPU-only multi-CTA publish/tag broadcast + monotonic rail-arrival broadcast lines placed
// immediately after DeviceSeqState inside the dedicated 4 KiB seq_state slab page.
struct alignas(64) GridSyncLine {
    std::uint32_t leader_claimed;
    std::uint32_t ready;
    std::uint32_t done_cnt;
    std::uint32_t pad0;
    std::uint64_t tag;
    std::uint32_t pad[10];
    // Separate 64B cache line for monotonic rail arrival broadcast (never needs reset!).
    alignas(64) std::uint64_t rail_a_tag;
    std::uint64_t rail_b_tag;
    std::uint64_t pad2[6];
};
static_assert(sizeof(GridSyncLine) == 128);
static_assert(sizeof(DeviceSeqState) % alignof(GridSyncLine) == 0,
              "GridSyncLine after DeviceSeqState must be 64-byte aligned");
static_assert(sizeof(DeviceSeqState) + sizeof(GridSyncLine) == kTrailerTrapDiagOffset,
              "TrailerTrapDiag must follow GridSyncLine at kTrailerTrapDiagOffset");
static_assert(kPageAlign >= kTrailerTrapDiagOffset + sizeof(TrailerTrapDiag),
              "GridSyncLine + TrailerTrapDiag must fit inside the 4 KiB seq_state slab page");

__device__ __forceinline__ GridSyncLine* grid_sync_line(DeviceSeqState* d_seq) {
    return reinterpret_cast<GridSyncLine*>(d_seq + 1);
}

__device__ __forceinline__ TrailerTrapDiag* trailer_trap_diag(DeviceSeqState* d_seq) {
    return reinterpret_cast<TrailerTrapDiag*>(
        reinterpret_cast<std::uint8_t*>(d_seq) + kTrailerTrapDiagOffset);
}

__device__ __forceinline__ void record_wait_stats_gpu(DeviceSeqState* state,
                                                      std::uint64_t wait_ns) {
    if (wait_ns != 0ull) {
        atom_add_relaxed_gpu_u64(&state->wait_ns_accum, wait_ns);
        atom_add_relaxed_gpu_u64(&state->wait_misses_accum, 1ull);
    }
}

__device__ __forceinline__ void record_trap_and_halt(DeviceSeqState* state,
                                                     std::uint64_t reason,
                                                     std::uint64_t expected_tag,
                                                     std::uint64_t observed_tag,
                                                     std::uint64_t abort_val) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
        TrailerTrapDiag* d = trailer_trap_diag(state);
        st_relaxed_gpu_u64(&d->expected_tag, expected_tag);
        st_relaxed_gpu_u64(&d->observed_tag, observed_tag);
        st_relaxed_gpu_u64(&d->ar_seq, ld_ar_seq(state));
        st_relaxed_gpu_u64(&d->abort_val, abort_val);
        st_release_sys_u64(&d->reason, reason);
    }
    asm volatile("trap;");
}

__device__ __forceinline__ void st_cs_f4(float4* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ std::uint32_t add_bf16x2_bits(std::uint32_t a, std::uint32_t b) {
    const __nv_bfloat162 va = *reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162 vb = *reinterpret_cast<const __nv_bfloat162*>(&b);
    const __nv_bfloat162 vr = __hadd2(va, vb);
    return *reinterpret_cast<const std::uint32_t*>(&vr);
}

__device__ __forceinline__ __nv_bfloat16 add_bf16_scalar(__nv_bfloat16 a, std::uint16_t b_bits) {
    const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&b_bits);
    return __hadd(a, b);
}

__device__ __forceinline__ float2 add_bf16x2_to_f32(std::uint32_t a, std::uint32_t b) {
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    return make_float2(fa.x + fb.x, fa.y + fb.y);
}

__device__ __forceinline__ std::uint32_t add_scale_bf16x2_bits(std::uint32_t a,
                                                               std::uint32_t b,
                                                               std::uint32_t res,
                                                               bool has_res,
                                                               float scale) {
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    float2 out;
    if (has_res) {
        const float2 fr = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&res));
        out.x           = fmaf(scale, fa.x + fb.x, fr.x);
        out.y           = fmaf(scale, fa.y + fb.y, fr.y);
    } else {
        out.x = scale * (fa.x + fb.x);
        out.y = scale * (fa.y + fb.y);
    }
    const __nv_bfloat162 vr = __float22bfloat162_rn(out);
    return *reinterpret_cast<const std::uint32_t*>(&vr);
}

constexpr unsigned kDefaultTrailerSleepNs = 8u;

template <bool AllowMismatchTrap = true, bool DeferStats = false>
__device__ __forceinline__ std::uint64_t wait_for_trailer_ns_ret(DeviceSeqState* state,
                                                                 const std::uint64_t* trailer,
                                                                 std::uint64_t expected_tag,
                                                                 unsigned sleep_ns) {
    const std::uint64_t first = ld_acquire_sys_u64(trailer);
    if (first == expected_tag) return 0ull;
    const std::uint64_t expected_seq = trailer_tag_seq(expected_tag);
    // Untouched trailers start at 0 while every valid tag has bytes >= 1 (tag != 0),
    // so requiring first != 0 avoids false mismatch traps if the 37-bit seq wraps to 0.
    if constexpr (AllowMismatchTrap) {
        if (first != 0ull && trailer_tag_seq(first) == expected_seq) {
            record_trap_and_halt(state, 1ull, expected_tag, first, 0ull);
        }
    }
    unsigned long long start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    for (unsigned polls = 1;; ++polls) {
        const std::uint64_t obs = ld_acquire_sys_u64(trailer);
        if (obs == expected_tag) {
            if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
                unsigned long long end;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end));
                const std::uint64_t elapsed = static_cast<std::uint64_t>(end - start);
                if constexpr (DeferStats) {
                    return elapsed ? elapsed : 1ull;
                } else {
                    record_wait_stats_gpu(state, elapsed ? elapsed : 1ull);
                }
            }
            return 0ull;
        }
        // Same collective sequence arrived with different byte count or rail mode:
        // peer launched a different collective shape -> trap immediately rather than
        // silently mixing rows across sequences or waiting 60 s.
        if constexpr (AllowMismatchTrap) {
            if (obs != 0ull && trailer_tag_seq(obs) == expected_seq) {
                record_trap_and_halt(state, 1ull, expected_tag, obs, 0ull);
            }
        }
        if ((polls & 255u) == 0) {
            unsigned long long now;
            // An aborted wait must never return into an RX consumer, including
            // subsequent nodes in a captured graph. Park until process teardown,
            // retaining the original hard deadline if the supervisor fails.
            do {
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                const std::uint64_t abort_v = ld_acquire_sys_u64(&state->abort);
                if (now - start >= 60'000'000'000ULL) {
                    record_trap_and_halt(state, 2ull, expected_tag, obs, abort_v);
                }
                if (!abort_v) break;
                __nanosleep(1'000'000u);
            } while (true);
            // During a long stall the last local WR may already have completed.
            // Ask the proxy to check for peer death without polling TCP on
            // healthy collectives. Coarsen the timer to ~34 ms per epoch.
            if (now - start >= 100'000'000ULL && (polls & 4095u) == 0) {
                st_release_sys_u64(&state->wait_epoch, now >> 25);
            }
        }
        __nanosleep(sleep_ns);
    }
}

template <bool AllowMismatchTrap = true>
__device__ __forceinline__ void wait_for_trailer_ns(DeviceSeqState* state,
                                                    const std::uint64_t* trailer,
                                                    std::uint64_t expected_tag,
                                                    unsigned sleep_ns) {
    (void)wait_for_trailer_ns_ret<AllowMismatchTrap, false>(state, trailer, expected_tag, sleep_ns);
}

__device__ __forceinline__ void wait_for_trailer(DeviceSeqState* state,
                                                 const std::uint64_t* trailer,
                                                 std::uint64_t expected_tag) {
    wait_for_trailer_ns<true>(state, trailer, expected_tag, kDefaultTrailerSleepNs);
}

// Deadlock-free cooperative multi-CTA trailer wait:
// The designated rail leader polls system-coherent `trailer` at 8 ns and broadcasts arrival to a
// monotonic GPU-L2 slot (`gpu_bcast_tag`). Follower CTAs spin on GPU-L2 (eliminating N-way SM
// CCTL.IVALL coherence storms) with a 64-iter direct fallback so any CTA scheduling order finishes
// cleanly, and always execute 1x ld.acquire.sys (CCTL.IVALL) before returning!
__device__ __forceinline__ std::uint64_t wait_trailer_coop_ret(DeviceSeqState* state,
                                                               const std::uint64_t* trailer,
                                                               std::uint64_t* gpu_bcast_tag,
                                                               std::uint64_t expected_tag,
                                                               bool is_rail_leader) {
    if (is_rail_leader) {
        const std::uint64_t w = wait_for_trailer_ns_ret<true, true>(
            state, trailer, expected_tag, kDefaultTrailerSleepNs);
        st_release_gpu_u64(gpu_bcast_tag, expected_tag);
        return w;
    }
    if (ld_acquire_gpu_u64(gpu_bcast_tag) == expected_tag) {
        if (ld_acquire_sys_u64(trailer) == expected_tag) return 0ull;
    }
    const std::uint64_t first = ld_acquire_sys_u64(trailer);
    if (first == expected_tag) return 0ull;
    const std::uint64_t expected_seq = trailer_tag_seq(expected_tag);
    if (first != 0ull && trailer_tag_seq(first) == expected_seq) {
        record_trap_and_halt(state, 1ull, expected_tag, first, 0ull);
    }
    for (unsigned polls = 1;; ++polls) {
        if (ld_acquire_gpu_u64(gpu_bcast_tag) == expected_tag) {
            if (ld_acquire_sys_u64(trailer) == expected_tag) return 0ull;
        }
        if ((polls & 63u) == 0u) {
            const std::uint64_t obs = ld_acquire_sys_u64(trailer);
            if (obs == expected_tag) return 0ull;
            if (obs != 0ull && trailer_tag_seq(obs) == expected_seq) {
                record_trap_and_halt(state, 1ull, expected_tag, obs, 0ull);
            }
            if (ld_acquire_sys_u64(&state->abort) != 0ull) {
                return wait_for_trailer_ns_ret<true, true>(state, trailer, expected_tag, 256u);
            }
        }
        __nanosleep(16u);
    }
}

template <bool SmallBf16 = false, bool AllowOneWqe = false, bool AllowDualOneWqe = false>
__device__ __forceinline__ std::uint64_t publish_collective(const DeviceCommHandle& handle,
                                                            std::uint32_t slot,
                                                            std::uint32_t bytes) {
    const std::uint64_t seq = ld_ar_seq(handle.d_seq) + 1ull;
    st_ar_seq(handle.d_seq, seq);

    const DualRailSplit split = compute_dual_rail_split(
        bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
    const std::uint64_t expected_tag = make_trailer_tag(seq, bytes, split.use_dual_rail);
    const bool single_one_wqe =
        AllowOneWqe && can_use_one_wqe(handle.one_wqe_bf_active, slot, bytes, split.use_dual_rail);
    const bool dual_one_wqe =
        AllowDualOneWqe && can_use_dual_one_wqe(handle.one_wqe_bf_active, slot, bytes, split);
    const bool one_wqe = single_one_wqe || dual_one_wqe;

    RingCmd* cmd     = &handle.d_ring[ring_index(seq)];
    cmd->slot        = slot;
    cmd->bytes       = bytes;
    cmd->flags       = (split.use_dual_rail ? kRingFlagDualRail : 0u) |
                       (one_wqe ? kRingFlagOneWqe : 0u);
    cmd->trailer_tag = expected_tag;

    // On sm_121a (CHONKENGINE_GB10), st.release.sys.global.u64 lowers to
    // MEMBAR.ALL.SYS ; STG.E.64.STRONG.SYS directly, so a preceding __threadfence_system()
    // is redundant. Keep the explicit fence on non-GB10 builds.
#if !defined(CHONKENGINE_GB10)
    if constexpr (!SmallBf16) __threadfence_system();
#endif
    st_release_sys_u64(&cmd->seq, seq);
    return expected_tag;
}

template <bool SmallBf16 = false, bool AllowOneWqe = false>
__device__ __forceinline__ void signal_and_wait_device(const DeviceCommHandle& handle,
                                                       std::uint32_t slot,
                                                       std::uint32_t bytes) {
    const auto tag  = publish_collective<SmallBf16, AllowOneWqe>(handle, slot, bytes);
    const bool dual = trailer_tag_dual_rail(tag);
    if constexpr (AllowOneWqe) {
        if (can_use_one_wqe(handle.one_wqe_bf_active, slot, bytes, dual)) {
            const auto* inline_tr = reinterpret_cast<const std::uint64_t*>(
                handle.rx_buf_as<const std::uint8_t>(slot) + kSmallSlotBytes);
            wait_for_trailer(handle.d_seq, inline_tr, tag);
            return;
        }
    }
    wait_for_trailer(handle.d_seq, &handle.d_rx_trailer_a[slot].seq, tag);
    if (dual) {
        wait_for_trailer(handle.d_seq, &handle.d_rx_trailer_b[slot].seq, tag);
    }
}

struct SmallSlotRxPlan {
    const std::uint64_t* tr_a;
    const std::uint64_t* tr_b;
    const std::uint8_t* rx_a_base;
    const std::uint8_t* rx_b_base;
    std::size_t rail_a_bytes;
    bool use_dual;
};

template <bool AllowDualOneWqe>
__device__ __forceinline__ SmallSlotRxPlan resolve_small_slot_rx_plan(
    const DeviceCommHandle& handle,
    std::uint32_t slot,
    const void* rx_base,
    std::uint32_t bytes) {
    const DualRailSplit split = compute_dual_rail_split(
        bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
    const bool single_1wqe =
        can_use_one_wqe(handle.one_wqe_bf_active, slot, bytes, split.use_dual_rail);
    const bool dual_1wqe =
        AllowDualOneWqe && can_use_dual_one_wqe(handle.one_wqe_bf_active, slot, bytes, split);
    const auto* rx_u8 = reinterpret_cast<const std::uint8_t*>(rx_base);
    SmallSlotRxPlan p{};
    p.rail_a_bytes = static_cast<std::size_t>(split.rail_a_bytes);
    p.use_dual     = split.use_dual_rail;
    if (single_1wqe) {
        p.tr_a      = reinterpret_cast<const std::uint64_t*>(rx_u8 + kSmallSlotBytes);
        p.tr_b      = nullptr;
        p.rx_a_base = rx_u8 + (kSmallSlotBytes - static_cast<std::size_t>(bytes));
        p.rx_b_base = p.rx_a_base + p.rail_a_bytes;
    } else if (dual_1wqe) {
        p.tr_a      = reinterpret_cast<const std::uint64_t*>(rx_u8 + kSmallRxDualATrailerOff);
        p.tr_b      = reinterpret_cast<const std::uint64_t*>(rx_u8 + kSmallSlotBytes);
        p.rx_a_base = rx_u8 + (kSmallRxDualATrailerOff - p.rail_a_bytes);
        p.rx_b_base = rx_u8 + (kSmallSlotBytes - static_cast<std::size_t>(split.rail_b_bytes));
    } else {
        p.tr_a      = &handle.d_rx_trailer_a[slot].seq;
        p.tr_b      = split.use_dual_rail ? &handle.d_rx_trailer_b[slot].seq : nullptr;
        p.rx_a_base = rx_u8;
        p.rx_b_base = rx_u8 + static_cast<std::size_t>(split.rail_b_offset);
    }
    return p;
}

__device__ __forceinline__ bool is_16b_aligned(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u;
}

// ---------------------------------------------------------------------------
// Single-CTA fused BF16 AllReduce (bytes <= 64 KiB, T <= 16 @ H=2048).
// ---------------------------------------------------------------------------
__global__ void tp2_allreduce_bf16_fused_cta_kernel(DeviceCommHandle handle,
                                                    std::uint32_t slot,
                                                    const __nv_bfloat16* __restrict__ partial_in,
                                                    __nv_bfloat16* __restrict__ reduced_out,
                                                    std::size_t num_elems,
                                                    bool direct_tx) {
    const int tid      = threadIdx.x;
    const int nthreads = blockDim.x;

    auto* tx = handle.tx_buf_as<__nv_bfloat16>(slot);
    auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot);

    if (!direct_tx) {
        if (is_16b_aligned(partial_in)) {
            const std::size_t vec_n = num_elems >> 3;
            const auto* src4        = reinterpret_cast<const uint4*>(partial_in);
            auto* dst4              = reinterpret_cast<uint4*>(tx);
            for (std::size_t i = tid; i < vec_n; i += nthreads) { dst4[i] = src4[i]; }
            for (std::size_t i = (vec_n << 3) + tid; i < num_elems; i += nthreads) {
                tx[i] = partial_in[i];
            }
        } else {
            for (std::size_t i = tid; i < num_elems; i += nthreads) { tx[i] = partial_in[i]; }
        }
        // Flush every thread's global writes to system coherence domain before thread 0 rings proxy.
        __threadfence_system();
        __syncthreads();
    }

    const std::uint32_t bytes = static_cast<std::uint32_t>(num_elems * sizeof(__nv_bfloat16));
    const SmallSlotRxPlan rxp = resolve_small_slot_rx_plan<true>(handle, slot, rx, bytes);
    if (tid == 0) {
        const auto tag = publish_collective<true, true, true>(handle, slot, bytes);
        wait_for_trailer(handle.d_seq, rxp.tr_a, tag);
        if (rxp.tr_b != nullptr) {
            wait_for_trailer(handle.d_seq, rxp.tr_b, tag);
        }
    }
    __syncthreads();

    auto rx_ptr_at = [&](std::size_t byte_off) -> const void* {
        return (byte_off < rxp.rail_a_bytes) ? (rxp.rx_a_base + byte_off)
                                             : (rxp.rx_b_base + (byte_off - rxp.rail_a_bytes));
    };

    if (is_16b_aligned(reduced_out)) {
        const std::size_t vec_n = num_elems >> 3;
        const auto* tx4         = reinterpret_cast<const uint4*>(tx);
        auto* out4              = reinterpret_cast<uint4*>(reduced_out);
        for (std::size_t i = tid; i < vec_n; i += nthreads) {
            const uint4 a = tx4[i];
            const uint4 b = ld_rx_u4(rx_ptr_at(i * 16u));
            uint4 r;
            r.x     = add_bf16x2_bits(a.x, b.x);
            r.y     = add_bf16x2_bits(a.y, b.y);
            r.z     = add_bf16x2_bits(a.z, b.z);
            r.w     = add_bf16x2_bits(a.w, b.w);
            out4[i] = r;
        }
        for (std::size_t i = (vec_n << 3) + tid; i < num_elems; i += nthreads) {
            reduced_out[i] = add_bf16_scalar(
                tx[i], ld_cv_u16(reinterpret_cast<const __nv_bfloat16*>(rx_ptr_at(i * 2u))));
        }
    } else {
        for (std::size_t i = tid; i < num_elems; i += nthreads) {
            reduced_out[i] = add_bf16_scalar(
                tx[i], ld_cv_u16(reinterpret_cast<const __nv_bfloat16*>(rx_ptr_at(i * 2u))));
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-CTA pipeline kernels for large prefill payloads (bytes > 64 KiB).
// ---------------------------------------------------------------------------
__global__ void tp2_copy_bf16_to_tx_kernel(const __nv_bfloat16* __restrict__ src,
                                           __nv_bfloat16* __restrict__ tx_dst,
                                           std::size_t num_elems) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    if (is_16b_aligned(src)) {
        const std::size_t vec_n = num_elems >> 3;
        const auto* src4        = reinterpret_cast<const uint4*>(src);
        auto* dst4              = reinterpret_cast<uint4*>(tx_dst);
        for (std::size_t i = idx; i < vec_n; i += stride) { dst4[i] = src4[i]; }
        for (std::size_t i = (vec_n << 3) + idx; i < num_elems; i += stride) { tx_dst[i] = src[i]; }
    } else {
        for (std::size_t i = idx; i < num_elems; i += stride) { tx_dst[i] = src[i]; }
    }
}

__global__ void tp2_signal_and_wait_kernel(DeviceCommHandle handle,
                                           std::uint32_t slot,
                                           std::uint32_t bytes) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        signal_and_wait_device(handle, slot, bytes);
    }
}

__global__ void tp2_signal_stripes_kernel(DeviceCommHandle handle,
                                          std::uint32_t slot,
                                          std::uint32_t num_stripes,
                                          std::uint32_t stripe_bytes,
                                          std::uint32_t trailer_slot_base) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }

    const std::uint64_t base_seq = ld_ar_seq(handle.d_seq);
    st_ar_seq(handle.d_seq, base_seq + static_cast<std::uint64_t>(num_stripes));

    const DualRailSplit split = compute_dual_rail_split(
        stripe_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
    const std::uint32_t flags =
        (split.use_dual_rail ? kRingFlagDualRail : 0u) | kRingFlagSubStripe;

    // Flush all prior GPU TX-buffer writes to system coherence domain once before ringing proxy.
    // On sm_121a (CHONKENGINE_GB10), st.release.sys.global.u64 emits MEMBAR.ALL.SYS directly.
#if !defined(CHONKENGINE_GB10)
    __threadfence_system();
#endif
    for (std::uint32_t i = 0; i < num_stripes; ++i) {
        const std::uint64_t seq = base_seq + 1ull + static_cast<std::uint64_t>(i);
        RingCmd* cmd            = &handle.d_ring[ring_index(seq)];
        cmd->slot               = slot;
        cmd->bytes              = stripe_bytes;
        cmd->flags              = flags;
        cmd->byte_offset        = i * stripe_bytes;
        cmd->trailer_slot       = trailer_slot_base + i;
        cmd->trailer_tag        = make_trailer_tag(seq, stripe_bytes, split.use_dual_rail);

        st_release_sys_u64(&cmd->seq, seq);
    }
}

__global__ void tp2_signal_stripes_range_kernel(DeviceCommHandle handle,
                                                std::uint32_t slot,
                                                std::uint32_t base_byte_offset,
                                                std::uint32_t num_stripes,
                                                std::uint32_t stripe_bytes,
                                                std::uint32_t last_stripe_bytes,
                                                std::uint32_t trailer_slot_base,
                                                std::uint32_t trailer_stride = 1u) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }

    const std::uint64_t base_seq = ld_ar_seq(handle.d_seq);
    st_ar_seq(handle.d_seq, base_seq + static_cast<std::uint64_t>(num_stripes));

#if !defined(CHONKENGINE_GB10)
    __threadfence_system();
#endif
    for (std::uint32_t i = 0; i < num_stripes; ++i) {
        const std::uint32_t bytes = (i + 1u == num_stripes) ? last_stripe_bytes : stripe_bytes;
        const DualRailSplit split = compute_dual_rail_split(
            bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
        const std::uint32_t flags =
            (split.use_dual_rail ? kRingFlagDualRail : 0u) | kRingFlagSubStripe;

        const std::uint64_t seq = base_seq + 1ull + static_cast<std::uint64_t>(i);
        RingCmd* cmd            = &handle.d_ring[ring_index(seq)];
        cmd->slot               = slot;
        cmd->bytes              = bytes;
        cmd->flags              = flags;
        cmd->byte_offset        = base_byte_offset + i * stripe_bytes;
        cmd->trailer_slot       = trailer_slot_base + i * trailer_stride;
        cmd->trailer_tag        = make_trailer_tag(seq, bytes, split.use_dual_rail);

        st_release_sys_u64(&cmd->seq, seq);
    }
}

__global__ void tp2_wait_stripe_kernel(DeviceCommHandle handle,
                                       std::uint32_t trailer_slot,
                                       std::uint32_t seq_back_offset,
                                       std::uint32_t stripe_bytes) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }

    const std::uint64_t expected_seq =
        ld_ar_seq(handle.d_seq) - static_cast<std::uint64_t>(seq_back_offset);
    const DualRailSplit split = compute_dual_rail_split(
        stripe_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
    const std::uint64_t expected_tag =
        make_trailer_tag(expected_seq, stripe_bytes, split.use_dual_rail);

    wait_for_trailer(handle.d_seq, &handle.d_rx_trailer_a[trailer_slot].seq, expected_tag);
    if (split.use_dual_rail) {
        wait_for_trailer(handle.d_seq, &handle.d_rx_trailer_b[trailer_slot].seq, expected_tag);
    }
}

__global__ void tp2_reduce_bf16_kernel(const __nv_bfloat16* __restrict__ tx,
                                       const __nv_bfloat16* __restrict__ rx,
                                       __nv_bfloat16* __restrict__ out,
                                       std::size_t num_elems) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    if (is_16b_aligned(out)) {
        const std::size_t vec_n = num_elems >> 3;
        const auto* tx4         = reinterpret_cast<const uint4*>(tx);
        const auto* rx4         = reinterpret_cast<const uint4*>(rx);
        auto* out4              = reinterpret_cast<uint4*>(out);
        for (std::size_t i = idx; i < vec_n; i += stride) {
            const uint4 a = tx4[i];
            const uint4 b = ld_cv_u4(rx4 + i);
            uint4 r;
            r.x     = add_bf16x2_bits(a.x, b.x);
            r.y     = add_bf16x2_bits(a.y, b.y);
            r.z     = add_bf16x2_bits(a.z, b.z);
            r.w     = add_bf16x2_bits(a.w, b.w);
            out4[i] = r;
        }
        for (std::size_t i = (vec_n << 3) + idx; i < num_elems; i += stride) {
            out[i] = add_bf16_scalar(tx[i], ld_cv_u16(rx + i));
        }
    } else {
        for (std::size_t i = idx; i < num_elems; i += stride) {
            out[i] = add_bf16_scalar(tx[i], ld_cv_u16(rx + i));
        }
    }
}

// ---------------------------------------------------------------------------
// Optional fused AllReduce + scale + residual add kernels.
// ---------------------------------------------------------------------------
__global__ void tp2_allreduce_bf16_add_scale_fused_cta_kernel(
    DeviceCommHandle handle,
    std::uint32_t slot,
    const __nv_bfloat16* __restrict__ partial_in,
    const __nv_bfloat16* __restrict__ residual_in,
    __nv_bfloat16* __restrict__ reduced_out,
    float scale,
    std::size_t num_elems,
    bool direct_tx) {
    const int tid      = threadIdx.x;
    const int nthreads = blockDim.x;

    auto* tx = handle.tx_buf_as<__nv_bfloat16>(slot);
    auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot);

    if (!direct_tx) {
        if (is_16b_aligned(partial_in)) {
            const std::size_t vec_n = num_elems >> 3;
            const auto* src4        = reinterpret_cast<const uint4*>(partial_in);
            auto* dst4              = reinterpret_cast<uint4*>(tx);
            for (std::size_t i = tid; i < vec_n; i += nthreads) { dst4[i] = src4[i]; }
            for (std::size_t i = (vec_n << 3) + tid; i < num_elems; i += nthreads) {
                tx[i] = partial_in[i];
            }
        } else {
            for (std::size_t i = tid; i < num_elems; i += nthreads) { tx[i] = partial_in[i]; }
        }
        __threadfence_system();
        __syncthreads();
    }

    const std::uint32_t bytes = static_cast<std::uint32_t>(num_elems * sizeof(__nv_bfloat16));
    const SmallSlotRxPlan rxp = resolve_small_slot_rx_plan<true>(handle, slot, rx, bytes);
    if (tid == 0) {
        const auto tag = publish_collective<true, true, true>(handle, slot, bytes);
        wait_for_trailer(handle.d_seq, rxp.tr_a, tag);
        if (rxp.tr_b != nullptr) {
            wait_for_trailer(handle.d_seq, rxp.tr_b, tag);
        }
    }
    __syncthreads();

    auto rx_ptr_at = [&](std::size_t byte_off) -> const void* {
        return (byte_off < rxp.rail_a_bytes) ? (rxp.rx_a_base + byte_off)
                                             : (rxp.rx_b_base + (byte_off - rxp.rail_a_bytes));
    };

    const bool has_res = (residual_in != nullptr);
    const bool aligned = is_16b_aligned(reduced_out) && (!has_res || is_16b_aligned(residual_in));

    if (aligned) {
        const std::size_t vec_n = num_elems >> 3;
        const auto* tx4         = reinterpret_cast<const uint4*>(tx);
        const auto* res4        = reinterpret_cast<const uint4*>(residual_in);
        auto* out4              = reinterpret_cast<uint4*>(reduced_out);
        for (std::size_t i = tid; i < vec_n; i += nthreads) {
            const uint4 a = tx4[i];
            const uint4 b = ld_rx_u4(rx_ptr_at(i * 16u));
            const uint4 c = has_res ? res4[i] : make_uint4(0, 0, 0, 0);
            uint4 r;
            r.x     = add_scale_bf16x2_bits(a.x, b.x, c.x, has_res, scale);
            r.y     = add_scale_bf16x2_bits(a.y, b.y, c.y, has_res, scale);
            r.z     = add_scale_bf16x2_bits(a.z, b.z, c.z, has_res, scale);
            r.w     = add_scale_bf16x2_bits(a.w, b.w, c.w, has_res, scale);
            out4[i] = r;
        }
        for (std::size_t i = (vec_n << 3) + tid; i < num_elems; i += nthreads) {
            const std::uint16_t b_bits =
                ld_cv_u16(reinterpret_cast<const __nv_bfloat16*>(rx_ptr_at(i * 2u)));
            const float sum = __bfloat162float(tx[i]) +
                              __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b_bits));
            const float res = has_res ? __bfloat162float(residual_in[i]) : 0.0f;
            reduced_out[i]  = __float2bfloat16_rn(fmaf(scale, sum, res));
        }
    } else {
        for (std::size_t i = tid; i < num_elems; i += nthreads) {
            const std::uint16_t b_bits =
                ld_cv_u16(reinterpret_cast<const __nv_bfloat16*>(rx_ptr_at(i * 2u)));
            const float sum = __bfloat162float(tx[i]) +
                              __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b_bits));
            const float res = has_res ? __bfloat162float(residual_in[i]) : 0.0f;
            reduced_out[i]  = __float2bfloat16_rn(fmaf(scale, sum, res));
        }
    }
}

__global__ void tp2_reduce_bf16_add_scale_kernel(const __nv_bfloat16* __restrict__ tx,
                                                 const __nv_bfloat16* __restrict__ rx,
                                                 const __nv_bfloat16* __restrict__ residual_in,
                                                 __nv_bfloat16* __restrict__ out,
                                                 float scale,
                                                 std::size_t num_elems) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const bool has_res       = (residual_in != nullptr);
    const bool aligned       = is_16b_aligned(out) && (!has_res || is_16b_aligned(residual_in));

    if (aligned) {
        const std::size_t vec_n = num_elems >> 3;
        const auto* tx4         = reinterpret_cast<const uint4*>(tx);
        const auto* rx4         = reinterpret_cast<const uint4*>(rx);
        const auto* res4        = reinterpret_cast<const uint4*>(residual_in);
        auto* out4              = reinterpret_cast<uint4*>(out);
        for (std::size_t i = idx; i < vec_n; i += stride) {
            const uint4 a = tx4[i];
            const uint4 b = ld_cv_u4(rx4 + i);
            const uint4 c = has_res ? res4[i] : make_uint4(0, 0, 0, 0);
            uint4 r;
            r.x     = add_scale_bf16x2_bits(a.x, b.x, c.x, has_res, scale);
            r.y     = add_scale_bf16x2_bits(a.y, b.y, c.y, has_res, scale);
            r.z     = add_scale_bf16x2_bits(a.z, b.z, c.z, has_res, scale);
            r.w     = add_scale_bf16x2_bits(a.w, b.w, c.w, has_res, scale);
            out4[i] = r;
        }
        for (std::size_t i = (vec_n << 3) + idx; i < num_elems; i += stride) {
            const std::uint16_t b_bits = ld_cv_u16(rx + i);
            const float sum = __bfloat162float(tx[i]) +
                              __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b_bits));
            const float res = has_res ? __bfloat162float(residual_in[i]) : 0.0f;
            out[i]          = __float2bfloat16_rn(fmaf(scale, sum, res));
        }
    } else {
        for (std::size_t i = idx; i < num_elems; i += stride) {
            const std::uint16_t b_bits = ld_cv_u16(rx + i);
            const float sum = __bfloat162float(tx[i]) +
                              __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b_bits));
            const float res = has_res ? __bfloat162float(residual_in[i]) : 0.0f;
            out[i]          = __float2bfloat16_rn(fmaf(scale, sum, res));
        }
    }
}

__global__ void tp1_bf16_add_scale_kernel(const __nv_bfloat16* __restrict__ in,
                                          const __nv_bfloat16* __restrict__ residual_in,
                                          __nv_bfloat16* __restrict__ out,
                                          float scale,
                                          std::size_t num_elems) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const bool has_res       = (residual_in != nullptr);
    for (std::size_t i = idx; i < num_elems; i += stride) {
        const float v = __bfloat162float(in[i]);
        const float r = has_res ? __bfloat162float(residual_in[i]) : 0.0f;
        out[i]        = __float2bfloat16_rn(fmaf(scale, v, r));
    }
}

// ---------------------------------------------------------------------------
// Exchange 64-bit words (PDL-enabled, zero-copy when direct_tx/direct_rx).
// ---------------------------------------------------------------------------
__global__ void tp2_exchange_fused_cta_kernel(DeviceCommHandle handle,
                                              std::uint32_t slot,
                                              const std::uint64_t* __restrict__ src,
                                              std::uint64_t* __restrict__ dst,
                                              std::size_t count,
                                              bool direct_tx,
                                              bool direct_rx) {
    kernels::pdl_wait();
    src          = kernels::pdl_coherent(src);
    dst          = kernels::pdl_coherent(dst);
    handle.d_seq = kernels::pdl_coherent(handle.d_seq);

    const int tid      = threadIdx.x;
    const int nthreads = blockDim.x;

    auto* tx = kernels::pdl_coherent(handle.tx_buf_as<std::uint64_t>(slot));
    auto* rx = kernels::pdl_coherent(handle.rx_buf_as<const std::uint64_t>(slot));

    if (!direct_tx) {
        for (std::size_t i = tid; i < count; i += nthreads) { tx[i] = src[i]; }
        __threadfence_system();
        __syncthreads();
    }

    const auto bytes           = static_cast<std::uint32_t>(count * sizeof(std::uint64_t));
    std::uint64_t expected_tag = 0ull;
    if (tid == 0) {
        expected_tag = direct_tx ? publish_collective<false>(handle, slot, bytes)
                                 : publish_collective<true>(handle, slot, bytes);
    }
    kernels::pdl_trigger();

    if (tid == 0) {
        wait_for_trailer(handle.d_seq, &handle.d_rx_trailer_a[slot].seq, expected_tag);
        if (trailer_tag_dual_rail(expected_tag)) {
            wait_for_trailer(handle.d_seq, &handle.d_rx_trailer_b[slot].seq, expected_tag);
        }
    }
    __syncthreads();

    if (!direct_rx) {
        for (std::size_t i = tid; i < count; i += nthreads) { dst[i] = ld_cv_u64(rx + i); }
    }
}

__global__ void tp2_wait_slot_kernel(DeviceCommHandle handle,
                                     std::uint32_t slot,
                                     std::uint32_t bytes) {
    kernels::pdl_wait();
    handle.d_seq = kernels::pdl_coherent(handle.d_seq);
    const std::uint64_t seq = ld_ar_seq(handle.d_seq);
    const DualRailSplit split = compute_dual_rail_split(
        bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
    const std::uint64_t expected_tag = make_trailer_tag(seq, bytes, split.use_dual_rail);
    kernels::pdl_trigger();
    wait_for_trailer(handle.d_seq, &handle.d_rx_trailer_a[slot].seq, expected_tag);
    if (split.use_dual_rail) {
        wait_for_trailer(handle.d_seq, &handle.d_rx_trailer_b[slot].seq, expected_tag);
    }
}

__global__ void tp2_copy_u64_to_tx_kernel(const std::uint64_t* __restrict__ src,
                                          std::uint64_t* __restrict__ dst,
                                          std::size_t count) {
    kernels::pdl_wait();
    src = kernels::pdl_coherent(src);
    dst = kernels::pdl_coherent(dst);
    kernels::pdl_trigger();
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    if (is_16b_aligned(src) && is_16b_aligned(dst)) {
        const std::size_t vec_n = count >> 1;
        const auto* src4        = reinterpret_cast<const uint4*>(src);
        auto* dst4              = reinterpret_cast<uint4*>(dst);
        for (std::size_t i = idx; i < vec_n; i += stride) { dst4[i] = src4[i]; }
        if ((count & 1u) != 0u && idx == 0u) { dst[count - 1u] = src[count - 1u]; }
    } else {
        for (std::size_t i = idx; i < count; i += stride) { dst[i] = src[i]; }
    }
}

__global__ void tp2_copy_rx_u64_cv_kernel(const std::uint64_t* __restrict__ rx,
                                          std::uint64_t* __restrict__ dst,
                                          std::size_t count) {
    kernels::pdl_wait();
    rx  = kernels::pdl_coherent(rx);
    dst = kernels::pdl_coherent(dst);
    kernels::pdl_trigger();
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    if (is_16b_aligned(rx) && is_16b_aligned(dst)) {
        const std::size_t vec_n = count >> 1;
        const auto* rx4         = reinterpret_cast<const uint4*>(rx);
        auto* dst4              = reinterpret_cast<uint4*>(dst);
        for (std::size_t i = idx; i < vec_n; i += stride) { dst4[i] = ld_cv_u4(rx4 + i); }
        if ((count & 1u) != 0u && idx == 0u) { dst[count - 1u] = ld_cv_u64(rx + (count - 1u)); }
    } else {
        for (std::size_t i = idx; i < count; i += stride) { dst[i] = ld_cv_u64(rx + i); }
    }
}

// ---------------------------------------------------------------------------
// Fused BF16 AllReduce + 4-stream GR residual write (H = 2048, 4 streams).
// ---------------------------------------------------------------------------
constexpr std::size_t kGrHidden      = 2048;
constexpr int kGrStreams             = 4;
constexpr std::size_t kGrWidth       = kGrHidden * kGrStreams;  // 8192
constexpr std::size_t kGrVecsPerRow  = kGrHidden / 8;           // 256 uint4 (8 BF16) per token
constexpr float kGrRmsEps            = 1e-6f;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// A lane updates eight features in each residual stream. Keep the local
// operands in registers while the peer's result is in flight.
struct GrResidual8 {
    float4* base;
    float4 injection;
    float4 x[kGrStreams][2];

    __device__ __forceinline__ GrResidual8(const float* inj, float* X, std::size_t vec) {
        const auto token = vec / kGrVecsPerRow;
        const auto col   = (vec % kGrVecsPerRow) * 8;
        base = reinterpret_cast<float4*>(X + token * kGrWidth + col);
        injection = reinterpret_cast<const float4*>(inj)[token];
#pragma unroll
        for (int s = 0; s < kGrStreams; ++s) {
            x[s][0] = base[s * (kGrHidden / 4)];
            x[s][1] = base[s * (kGrHidden / 4) + 1];
        }
    }

    __device__ __forceinline__ void update(uint4 a, uint4 b) const {
        const float2 f0 = add_bf16x2_to_f32(a.x, b.x);
        const float2 f1 = add_bf16x2_to_f32(a.y, b.y);
        const float2 f2 = add_bf16x2_to_f32(a.z, b.z);
        const float2 f3 = add_bf16x2_to_f32(a.w, b.w);
        const float w[kGrStreams] = {injection.x, injection.y, injection.z, injection.w};
#pragma unroll
        for (int s = 0; s < kGrStreams; ++s) {
            const float4 u = x[s][0], v = x[s][1];
            auto* dst = base + s * (kGrHidden / 4);
            dst[0] = {fmaf(w[s], f0.x, u.x), fmaf(w[s], f0.y, u.y),
                      fmaf(w[s], f1.x, u.z), fmaf(w[s], f1.y, u.w)};
            dst[1] = {fmaf(w[s], f2.x, v.x), fmaf(w[s], f2.y, v.y),
                      fmaf(w[s], f3.x, v.z), fmaf(w[s], f3.y, v.w)};
        }
    }
};

// The producer has already written directly to this slot. A separate
// publication node fixes ar_seq for every block in the consumer grid.
template <bool AllowOneWqe = false>
__global__ void tp2_publish_gr_kernel(DeviceCommHandle handle, std::uint32_t slot,
                                      std::uint32_t bytes) {
    kernels::pdl_wait();
    handle.d_seq = kernels::pdl_coherent(handle.d_seq);
    (void)publish_collective<false, AllowOneWqe>(handle, slot, bytes);
    kernels::pdl_trigger();
}

__global__ void tp2_decode_gr_kernel(const uint4* __restrict__ tx, const uint4* __restrict__ rx,
                                      const float* __restrict__ inj, float* __restrict__ X,
                                      const std::uint64_t* trailer_a, const std::uint64_t* trailer_b,
                                      DeviceSeqState* state, std::uint32_t bytes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint4 local = ld_cs_u4(tx + i);
    const GrResidual8 residual(inj, X, i);
    if (threadIdx.x == 0) {
        const auto tag = make_trailer_tag(ld_ar_seq(state), bytes, trailer_b != nullptr);
        wait_for_trailer(state, trailer_a, tag);
        if (trailer_b != nullptr) wait_for_trailer(state, trailer_b, tag);
    }
    __syncthreads();
    residual.update(local, ld_rx_u4(rx + i));
}

__global__ __launch_bounds__(kBulkThreads) void tp2_reduce_gr_write_kernel(
    const __nv_bfloat16* __restrict__ tx,
    const __nv_bfloat16* __restrict__ rx,
    const float* __restrict__ inj,
    float* __restrict__ X,
    std::int32_t T,
    const std::uint64_t* wait_trailer_a = nullptr,
    const std::uint64_t* wait_trailer_b = nullptr,
    DeviceSeqState* wait_state          = nullptr,
    std::uint32_t wait_seq_back         = 0u,
    std::uint32_t wait_stripe_bytes     = 0u) {
    if (wait_trailer_a != nullptr) {
        if (threadIdx.x == 0) {
            const std::uint64_t expected_seq =
                ld_ar_seq(wait_state) - static_cast<std::uint64_t>(wait_seq_back);
            const std::uint64_t expected_tag =
                make_trailer_tag(expected_seq, wait_stripe_bytes, wait_trailer_b != nullptr);
            const unsigned sleep_ns = (blockIdx.x == 0) ? kDefaultTrailerSleepNs : 256u;
            wait_for_trailer_ns(wait_state, wait_trailer_a, expected_tag, sleep_ns);
            if (wait_trailer_b != nullptr) {
                wait_for_trailer_ns(wait_state, wait_trailer_b, expected_tag, sleep_ns);
            }
        }
        __syncthreads();
    }
    const std::size_t idx      = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride   = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t num_vecs = static_cast<std::size_t>(T) * kGrVecsPerRow;
    const auto* tx4            = reinterpret_cast<const uint4*>(tx);
    const auto* rx4            = reinterpret_cast<const uint4*>(rx);
    for (std::size_t i = idx; i < num_vecs; i += stride) {
        const uint4 a = ld_cs_u4(tx4 + i);
        const uint4 b = ld_cv_u4(rx4 + i);
        GrResidual8(inj, X, i).update(a, b);
    }
}

__global__ __launch_bounds__(kBulkThreads) void tp1_bf16_gr_write_kernel(
    const __nv_bfloat16* __restrict__ partial_in,
    const float* __restrict__ inj,
    float* __restrict__ X,
    std::int32_t T) {
    const std::size_t idx       = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride    = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t num_elems = static_cast<std::size_t>(T) * kGrHidden;
    for (std::size_t i = idx; i < num_elems; i += stride) {
        const std::size_t t = i / kGrHidden;
        const std::size_t d = i - t * kGrHidden;
        const float y       = __bfloat162float(partial_in[i]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            X[(t * 4u + static_cast<std::size_t>(s)) * kGrHidden + d] += inj[t * 4u + s] * y;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused BF16 AllReduce sum + 4-stream GR residual write + next-layer gr_norm
// (+ optional block-64 E4M3 A8 activation quantization & streaming X access).
// Grid: T CTAs (1 CTA per token), Block: 256 threads (8 warps, 8 contiguous dims/thread).
// Matches kernels/gr/gr.cu::gr_norm_kernel and kernels/linear/fp8/fp8_a8.cu bit-for-bit.
// Note: `inj` and `inj_out` are not __restrict__ because callers may alias inj_out == inj.
// ---------------------------------------------------------------------------
template <bool Inject, bool Tp2, bool QuantA8, bool StreamX, bool FuseWait = false>
__global__ __launch_bounds__(kBulkThreads, 4) void tp2_sum_gr_write_norm_kernel(
    const __nv_bfloat16* __restrict__ tx,
    const __nv_bfloat16* __restrict__ rx,
    const float* inj,
    float* __restrict__ X,
    const float* __restrict__ hc_norm,
    const __nv_bfloat16* __restrict__ inject,
    __nv_bfloat16* __restrict__ Xn,
    float* inj_out,
    std::uint8_t* __restrict__ xn_q_codes,
    float* __restrict__ xn_q_scales,
    std::int32_t T_tokens,
    const std::uint64_t* wait_trailer_a = nullptr,
    const std::uint64_t* wait_trailer_b = nullptr,
    DeviceSeqState* wait_state          = nullptr,
    std::uint32_t wait_seq_back         = 0u,
    std::uint32_t wait_stripe_bytes     = 0u) {
    constexpr int kWarps = kBulkThreads / 32;  // 8
    __shared__ float s_w[kGrStreams];
    __shared__ float s_sq[kGrStreams][kWarps];
    __shared__ float4 s_dot[Inject ? kWarps : 1];

    const std::size_t t   = static_cast<std::size_t>(blockIdx.x);
    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & 31;
    const int warp        = tid >> 5;
    const std::size_t d0  = static_cast<std::size_t>(tid) * 8u;
    const std::size_t vec = t * kGrVecsPerRow + static_cast<std::size_t>(tid);

    if (tid < kGrStreams) s_w[tid] = inj[t * kGrStreams + static_cast<std::size_t>(tid)];

    float y[8];
    if constexpr (Tp2) {
        if constexpr (FuseWait) {
            if (tid == 0) {
                const std::uint64_t expected_seq =
                    ld_ar_seq(wait_state) - static_cast<std::uint64_t>(wait_seq_back);
                const std::uint64_t expected_tag =
                    make_trailer_tag(expected_seq, wait_stripe_bytes, wait_trailer_b != nullptr);
                const unsigned sleep_ns = (blockIdx.x == 0) ? 32u : 256u;
                wait_for_trailer_ns(wait_state, wait_trailer_a, expected_tag, sleep_ns);
                if (wait_trailer_b != nullptr) {
                    wait_for_trailer_ns(wait_state, wait_trailer_b, expected_tag, sleep_ns);
                }
            }
            __syncthreads();
            const uint4 tx4 =
                StreamX ? ld_cs_u4(reinterpret_cast<const uint4*>(tx) + vec)
                        : reinterpret_cast<const uint4*>(tx)[vec];
            const uint4 rx4 = ld_cv_u4(reinterpret_cast<const uint4*>(rx) + vec);
            const float2 f0 = add_bf16x2_to_f32(tx4.x, rx4.x);
            const float2 f1 = add_bf16x2_to_f32(tx4.y, rx4.y);
            const float2 f2 = add_bf16x2_to_f32(tx4.z, rx4.z);
            const float2 f3 = add_bf16x2_to_f32(tx4.w, rx4.w);
            y[0] = f0.x;
            y[1] = f0.y;
            y[2] = f1.x;
            y[3] = f1.y;
            y[4] = f2.x;
            y[5] = f2.y;
            y[6] = f3.x;
            y[7] = f3.y;
        } else {
            (void)wait_trailer_a;
            (void)wait_trailer_b;
            (void)wait_state;
            (void)wait_seq_back;
            (void)wait_stripe_bytes;
            const uint4 tx4 =
                StreamX ? ld_cs_u4(reinterpret_cast<const uint4*>(tx) + vec)
                        : reinterpret_cast<const uint4*>(tx)[vec];
            const uint4 rx4 = ld_cv_u4(reinterpret_cast<const uint4*>(rx) + vec);
            __syncthreads();
            const float2 f0 = add_bf16x2_to_f32(tx4.x, rx4.x);
            const float2 f1 = add_bf16x2_to_f32(tx4.y, rx4.y);
            const float2 f2 = add_bf16x2_to_f32(tx4.z, rx4.z);
            const float2 f3 = add_bf16x2_to_f32(tx4.w, rx4.w);
            y[0] = f0.x;
            y[1] = f0.y;
            y[2] = f1.x;
            y[3] = f1.y;
            y[4] = f2.x;
            y[5] = f2.y;
            y[6] = f3.x;
            y[7] = f3.y;
        }
    } else {
        (void)rx;
        (void)wait_trailer_a;
        (void)wait_trailer_b;
        (void)wait_state;
        (void)wait_seq_back;
        (void)wait_stripe_bytes;
        __syncthreads();
        if (is_16b_aligned(tx)) {
            const uint4 p4  = reinterpret_cast<const uint4*>(tx)[vec];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.w));
            y[0] = f0.x;
            y[1] = f0.y;
            y[2] = f1.x;
            y[3] = f1.y;
            y[4] = f2.x;
            y[5] = f2.y;
            y[6] = f3.x;
            y[7] = f3.y;
        } else {
            const __nv_bfloat16* p = tx + t * kGrHidden + d0;
#pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = __bfloat162float(p[i]);
        }
    }

    float* xt                        = X + t * kGrWidth;
    __nv_bfloat16* xnt               = Xn + t * kGrWidth;
    [[maybe_unused]] float dot[4]    = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
    for (int s = 0; s < kGrStreams; ++s) {
        const std::size_t soff = static_cast<std::size_t>(s) * kGrHidden + d0;
        auto* x4               = reinterpret_cast<float4*>(xt + soff);
        float4 cur0;
        float4 cur1;
        if constexpr (StreamX) {
            cur0 = ld_cs_f4(x4);
            cur1 = ld_cs_f4(x4 + 1);
        } else {
            cur0 = x4[0];
            cur1 = x4[1];
        }
        const float ws         = s_w[s];

        float xn_v[8];
        xn_v[0] = fmaf(ws, y[0], cur0.x);
        xn_v[1] = fmaf(ws, y[1], cur0.y);
        xn_v[2] = fmaf(ws, y[2], cur0.z);
        xn_v[3] = fmaf(ws, y[3], cur0.w);
        xn_v[4] = fmaf(ws, y[4], cur1.x);
        xn_v[5] = fmaf(ws, y[5], cur1.y);
        xn_v[6] = fmaf(ws, y[6], cur1.z);
        xn_v[7] = fmaf(ws, y[7], cur1.w);

        const float4 out0 = make_float4(xn_v[0], xn_v[1], xn_v[2], xn_v[3]);
        const float4 out1 = make_float4(xn_v[4], xn_v[5], xn_v[6], xn_v[7]);
        if constexpr (StreamX) {
            st_cs_f4(x4, out0);
            st_cs_f4(x4 + 1, out1);
        } else {
            x4[0] = out0;
            x4[1] = out1;
        }

        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sq = fmaf(xn_v[i], xn_v[i], sq);
        sq = warp_sum_f32(sq);
        if (lane == 0) s_sq[s][warp] = sq;
        __syncthreads();

        float total_sq = 0.0f;
#pragma unroll
        for (int ww = 0; ww < kWarps; ++ww) total_sq += s_sq[s][ww];
        const float inv_rms =
            rsqrtf(total_sq * (1.0f / static_cast<float>(kGrHidden)) + kGrRmsEps);

        const auto* h4   = reinterpret_cast<const float4*>(hc_norm + soff);
        const float4 ha  = h4[0];
        const float4 hb  = h4[1];
        const float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};

        std::uint32_t packed[4];
        [[maybe_unused]] float rounded[8];
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const __nv_bfloat16 lo = __float2bfloat16_rn(xn_v[i] * inv_rms * h[i]);
            const __nv_bfloat16 hi = __float2bfloat16_rn(xn_v[i + 1] * inv_rms * h[i + 1]);
            if constexpr (Inject || QuantA8) {
                rounded[i]     = __bfloat162float(lo);
                rounded[i + 1] = __bfloat162float(hi);
            }
            packed[i / 2] = static_cast<std::uint32_t>(__bfloat16_as_ushort(lo)) |
                            (static_cast<std::uint32_t>(__bfloat16_as_ushort(hi)) << 16);
        }
        *reinterpret_cast<uint4*>(xnt + soff) =
            make_uint4(packed[0], packed[1], packed[2], packed[3]);

        if constexpr (QuantA8) {
            constexpr float kInvFp8Max = 1.0F / 448.0F;
            const float a0 = fabsf(rounded[0]), a1 = fabsf(rounded[1]);
            const float a2 = fabsf(rounded[2]), a3 = fabsf(rounded[3]);
            const float a4 = fabsf(rounded[4]), a5 = fabsf(rounded[5]);
            const float a6 = fabsf(rounded[6]), a7 = fabsf(rounded[7]);
            float maximum = fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)),
                                  fmaxf(fmaxf(a4, a5), fmaxf(a6, a7)));
            const unsigned qmask = 0xffu << (static_cast<unsigned>(tid) & 24u);
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                maximum = fmaxf(maximum, __shfl_xor_sync(qmask, maximum, off, 8));
            }
            const float scale   = maximum > 0.0F ? maximum * kInvFp8Max : 0.0F;
            const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
            const std::uint16_t p0 = __nv_cvt_float2_to_fp8x2(
                make_float2(rounded[0] * inverse, rounded[1] * inverse), __NV_SATFINITE, __NV_E4M3);
            const std::uint16_t p1 = __nv_cvt_float2_to_fp8x2(
                make_float2(rounded[2] * inverse, rounded[3] * inverse), __NV_SATFINITE, __NV_E4M3);
            const std::uint16_t p2 = __nv_cvt_float2_to_fp8x2(
                make_float2(rounded[4] * inverse, rounded[5] * inverse), __NV_SATFINITE, __NV_E4M3);
            const std::uint16_t p3 = __nv_cvt_float2_to_fp8x2(
                make_float2(rounded[6] * inverse, rounded[7] * inverse), __NV_SATFINITE, __NV_E4M3);
            const uint2 q_packed = make_uint2(
                static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16),
                static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16));
            *reinterpret_cast<uint2*>(xn_q_codes + t * kGrWidth + soff) = q_packed;
            if ((tid & 7) == 0) {
                const std::size_t kb =
                    static_cast<std::size_t>(s) * 32u + static_cast<std::size_t>(tid >> 3);
                xn_q_scales[kb * static_cast<std::size_t>(T_tokens) + t] = scale;
            }
        }

        if constexpr (Inject) {
#pragma unroll
            for (int r = 0; r < kGrStreams; ++r) {
                const uint4 iw = *reinterpret_cast<const uint4*>(
                    inject + static_cast<std::size_t>(r) * kGrWidth + soff);
                const float2 w0 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iw.x));
                const float2 w1 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iw.y));
                const float2 w2 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iw.z));
                const float2 w3 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iw.w));
                const float wf[8] = {w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y};
#pragma unroll
                for (int i = 0; i < 8; ++i) dot[r] = fmaf(wf[i], rounded[i], dot[r]);
            }
        }
    }

    if constexpr (!QuantA8) {
        (void)xn_q_codes;
        (void)xn_q_scales;
        (void)T_tokens;
    }

    if constexpr (Inject) {
        const float d0_w = warp_sum_f32(dot[0]);
        const float d1_w = warp_sum_f32(dot[1]);
        const float d2_w = warp_sum_f32(dot[2]);
        const float d3_w = warp_sum_f32(dot[3]);
        if (lane == 0) s_dot[warp] = make_float4(d0_w, d1_w, d2_w, d3_w);
        __syncthreads();

        if (tid == 0) {
            float4 total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int ww = 0; ww < kWarps; ++ww) {
                const float4 p = s_dot[ww];
                total.x += p.x;
                total.y += p.y;
                total.z += p.z;
                total.w += p.w;
            }
            reinterpret_cast<float4*>(inj_out)[t] = make_float4(
                2.0f / (1.0f + expf(-total.x * 0.25f)),
                2.0f / (1.0f + expf(-total.y * 0.25f)),
                2.0f / (1.0f + expf(-total.z * 0.25f)),
                2.0f / (1.0f + expf(-total.w * 0.25f)));
        }
    } else {
        (void)s_dot;
        (void)inject;
        (void)inj_out;
    }
}

template <bool Inject, bool QuantA8>
void launch_sum_gr_write_norm_stripe_impl(cudaStream_t stream,
                                          const __nv_bfloat16* tx,
                                          const __nv_bfloat16* rx,
                                          const float* inj,
                                          float* X,
                                          const GrNormNextQuantParams& next_norm,
                                          std::int32_t T_stripe,
                                          bool stream_x,
                                          const std::uint64_t* wait_trailer_a,
                                          const std::uint64_t* wait_trailer_b,
                                          DeviceSeqState* wait_state,
                                          std::uint32_t wait_seq_back,
                                          std::uint32_t wait_stripe_bytes) {
    const __nv_bfloat16* inject_ptr = Inject ? next_norm.inject : nullptr;
    float* inj_out_ptr              = Inject ? next_norm.inj_out : nullptr;
    std::uint8_t* q_codes_ptr       = QuantA8 ? next_norm.Xn_q_codes : nullptr;
    float* q_scales_ptr             = QuantA8 ? next_norm.Xn_q_scales : nullptr;
    const bool fuse_wait            = (wait_trailer_a != nullptr);
    if (stream_x) {
        if (fuse_wait) {
            tp2_sum_gr_write_norm_kernel<Inject, true, QuantA8, true, true>
                <<<static_cast<unsigned>(T_stripe), kBulkThreads, 0, stream>>>(
                    tx, rx, inj, X, next_norm.hc_norm, inject_ptr, next_norm.Xn, inj_out_ptr,
                    q_codes_ptr, q_scales_ptr, T_stripe, wait_trailer_a, wait_trailer_b,
                    wait_state, wait_seq_back, wait_stripe_bytes);
        } else {
            tp2_sum_gr_write_norm_kernel<Inject, true, QuantA8, true, false>
                <<<static_cast<unsigned>(T_stripe), kBulkThreads, 0, stream>>>(
                    tx, rx, inj, X, next_norm.hc_norm, inject_ptr, next_norm.Xn, inj_out_ptr,
                    q_codes_ptr, q_scales_ptr, T_stripe);
        }
    } else {
        if (fuse_wait) {
            tp2_sum_gr_write_norm_kernel<Inject, true, QuantA8, false, true>
                <<<static_cast<unsigned>(T_stripe), kBulkThreads, 0, stream>>>(
                    tx, rx, inj, X, next_norm.hc_norm, inject_ptr, next_norm.Xn, inj_out_ptr,
                    q_codes_ptr, q_scales_ptr, T_stripe, wait_trailer_a, wait_trailer_b,
                    wait_state, wait_seq_back, wait_stripe_bytes);
        } else {
            tp2_sum_gr_write_norm_kernel<Inject, true, QuantA8, false, false>
                <<<static_cast<unsigned>(T_stripe), kBulkThreads, 0, stream>>>(
                    tx, rx, inj, X, next_norm.hc_norm, inject_ptr, next_norm.Xn, inj_out_ptr,
                    q_codes_ptr, q_scales_ptr, T_stripe);
        }
    }
}

bool is_16b_aligned_host(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u;
}

int bulk_grid_size(std::size_t work_items) {
    const std::size_t blocks = (work_items + kBulkThreads - 1) / kBulkThreads;
    return static_cast<int>(std::min<std::size_t>(std::max<std::size_t>(blocks, 1), kMaxBulkBlocks));
}

void validate_launch(const DeviceCommHandle& handle,
                     std::uint32_t slot,
                     std::size_t bytes,
                     const void* output_ptr) {
    if (handle.d_slab_base == nullptr) {
        throw std::logic_error("DeviceCommHandle is uninitialized for TP=2 launch");
    }
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("TP=2 comm launch: invalid slot " + std::to_string(slot));
    }
    if (bytes > slot_capacity(slot)) {
        throw std::invalid_argument("TP=2 comm launch: payload " + std::to_string(bytes) +
                                    " bytes exceeds slot " + std::to_string(slot) +
                                    " capacity (" + std::to_string(slot_capacity(slot)) + ")");
    }
    if (output_ptr != nullptr && output_ptr == handle.tx_buf(slot)) {
        throw std::invalid_argument(
            "TP=2 comm launch: output buffer must not alias handle.tx_buf(slot) while TX DMA may "
            "still be in flight");
    }
}

// ---------------------------------------------------------------------------
// Fused TP=2 BF16 AllReduce + 3-stream WideRes write + 1-or-2 reads + RMSNorm
// (+ optional OCP MXFP8 block-32 UE8M0 quant + optional packed y_lat [T][768]).
// Matches src/kernels/wide_res/wide_res.cu and tp2_allreduce_bf16 bit-for-bit.
// ---------------------------------------------------------------------------
constexpr std::size_t kWrHidden          = 3072;
constexpr int kWrStreams                 = 3;
constexpr std::size_t kWrLatent          = 768;
constexpr int kWrThreads                 = 384;  // 12 warps; 3072 / 384 = 8 BF16 (1 uint4) per thread
constexpr int kWrWarps                   = kWrThreads / 32;  // 12
constexpr std::size_t kWrVecsPerRow      = kWrHidden / 8;    // 384
constexpr int kWrLatVecsPerRow           = static_cast<int>(kWrLatent / 8);  // 96
constexpr std::int32_t kWrLowLatencyMaxT = 32;

static_assert(kWrHidden == 3072 && kWrStreams == 3 && kWrLatent == 768);
static_assert(kWrHidden % kWrThreads == 0 && kWrHidden / kWrThreads == 8);
static_assert(kWrLatent % 8 == 0 && kWrLatVecsPerRow <= kWrThreads);
static_assert(kWrWarps == 12 && kWrWarps >= 2 && kWrWarps <= 32);

__device__ __forceinline__ float wr_fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ void wr_unpack_u4_to_f32(uint4 v, float (&out)[8]) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
}

__device__ __forceinline__ uint4 wr_add_u4_bf16(uint4 a, uint4 b) {
    uint4 r;
    r.x = add_bf16x2_bits(a.x, b.x);
    r.y = add_bf16x2_bits(a.y, b.y);
    r.z = add_bf16x2_bits(a.z, b.z);
    r.w = add_bf16x2_bits(a.w, b.w);
    return r;
}

__device__ __forceinline__ uint4 wr_load_bf16x8(const __nv_bfloat16* __restrict__ src_row,
                                                int col_base) {
    if (is_16b_aligned(src_row)) {
        return *reinterpret_cast<const uint4*>(src_row + col_base);
    }
    alignas(16) __nv_bfloat16 vals[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = src_row[col_base + i];
    }
    return *reinterpret_cast<const uint4*>(vals);
}

__device__ __forceinline__ void wr_store_bf16x8(__nv_bfloat16* __restrict__ dst_row,
                                                int col_base,
                                                uint4 packed) {
    if (is_16b_aligned(dst_row)) {
        *reinterpret_cast<uint4*>(dst_row + col_base) = packed;
    } else {
        const auto* vals = reinterpret_cast<const __nv_bfloat16*>(&packed);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst_row[col_base + i] = vals[i];
        }
    }
}

__device__ __forceinline__ void wr_load_norm_w_nc(const float* __restrict__ norm_w,
                                                  int col_base,
                                                  float (&w)[8]) {
    const float4 w0 = ld_nc_f4(norm_w + col_base);
    const float4 w1 = ld_nc_f4(norm_w + col_base + 4);
    w[0] = w0.x;
    w[1] = w0.y;
    w[2] = w0.z;
    w[3] = w0.w;
    w[4] = w1.x;
    w[5] = w1.y;
    w[6] = w1.z;
    w[7] = w1.w;
}

// Exact OCP MXFP8 block-32 UE8M0 quantization across 4 consecutive threads (4 x 8 = 32 elements).
// Bit-for-bit identical to src/kernels/wide_res/wide_res.cu::quantize_block32_mxfp8.
__device__ __forceinline__ void wr_quantize_block32_mxfp8(const float (&vals)[8],
                                                          int lane,
                                                          std::uint8_t* __restrict__ q_row,
                                                          std::uint8_t* __restrict__ s_row,
                                                          int col_base,
                                                          std::uint8_t* __restrict__ ag_tx_row = nullptr) {
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        local_max = fmaxf(local_max, fabsf(vals[i]));
    }
    // Reduce across 4-thread sub-group (lanes 4g .. 4g+3 cover 32 contiguous columns).
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

    const float raw_scale  = local_max * (1.0f / 448.0f);
    const std::uint32_t b  = __float_as_uint(raw_scale);
    const std::uint32_t e  = (b >> 23) & 0xFFu;
    const std::uint32_t m  = b & 0x7FFFFFu;
    const std::uint32_t up = (m != 0u) && ((e != 0u) || (m > 0x400000u)) ? 1u : 0u;
    const std::uint32_t e8 = min(e + up, 254u);
    const float inv_scale  = (e8 == 0u) ? 0.0f : __uint_as_float((254u - e8) << 23);

    const std::uint16_t p0 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(vals[0] * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(vals[1] * inv_scale, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p1 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(vals[2] * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(vals[3] * inv_scale, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p2 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(vals[4] * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(vals[5] * inv_scale, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p3 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(vals[6] * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(vals[7] * inv_scale, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3);
    const uint2 packed_q = make_uint2(
        static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16),
        static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16));
    *reinterpret_cast<uint2*>(q_row + col_base) = packed_q;
    if ((lane & 3) == 0) {
        s_row[col_base >> 5] = static_cast<std::uint8_t>(e8);
    }
    if (ag_tx_row != nullptr) {
        *reinterpret_cast<uint2*>(ag_tx_row + col_base) = packed_q;
        if ((lane & 3) == 0) {
            ag_tx_row[kWrHidden + (col_base >> 5)] = static_cast<std::uint8_t>(e8);
        }
    }
}

__device__ __forceinline__ float wr_block_reduce_sum(float val, float* smem, int lane, int warp) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < kWrWarps) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, off);
        }
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

template <bool StreamOut = false>
__device__ __forceinline__ void wr_store_norm_out(const float (&x)[8],
                                                  float total_sq,
                                                  float eps,
                                                  const float (&w)[8],
                                                  __nv_bfloat16* __restrict__ out_bf16,
                                                  std::uint8_t* __restrict__ out_q,
                                                  std::uint8_t* __restrict__ out_s,
                                                  int col_base,
                                                  int lane,
                                                  std::uint8_t* __restrict__ ag_tx_row = nullptr) {
    const float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(kWrHidden)) + eps);
    const __nv_bfloat162 b0 =
        __float22bfloat162_rn(make_float2(x[0] * inv_rms * w[0], x[1] * inv_rms * w[1]));
    const __nv_bfloat162 b1 =
        __float22bfloat162_rn(make_float2(x[2] * inv_rms * w[2], x[3] * inv_rms * w[3]));
    const __nv_bfloat162 b2 =
        __float22bfloat162_rn(make_float2(x[4] * inv_rms * w[4], x[5] * inv_rms * w[5]));
    const __nv_bfloat162 b3 =
        __float22bfloat162_rn(make_float2(x[6] * inv_rms * w[6], x[7] * inv_rms * w[7]));
    const uint4 packed = make_uint4(
        *reinterpret_cast<const std::uint32_t*>(&b0),
        *reinterpret_cast<const std::uint32_t*>(&b1),
        *reinterpret_cast<const std::uint32_t*>(&b2),
        *reinterpret_cast<const std::uint32_t*>(&b3));
    if (out_bf16 != nullptr) {
        if constexpr (StreamOut) {
            st_cs_u4(out_bf16 + col_base, packed);
        } else {
            *reinterpret_cast<uint4*>(out_bf16 + col_base) = packed;
        }
    }
    if (out_q != nullptr && out_s != nullptr) {
        float out_f[8];
        wr_unpack_u4_to_f32(packed, out_f);
        wr_quantize_block32_mxfp8(out_f, lane, out_q, out_s, col_base, ag_tx_row);
    }
}

template <bool StreamOut = false>
__device__ __forceinline__ void wr_store_read_row(const float (&x)[8],
                                                  float total_sq,
                                                  const WideResReadSpec& r,
                                                  const float (&w)[8],
                                                  std::size_t t,
                                                  int col_base,
                                                  int lane,
                                                  std::uint8_t* __restrict__ ag_tx_row = nullptr) {
    wr_store_norm_out<StreamOut>(x, total_sq, r.eps, w,
                                 r.out_bf16 ? r.out_bf16 + t * kWrHidden : nullptr,
                                 r.out_q ? r.out_q + t * kWrHidden : nullptr,
                                 r.out_s ? r.out_s + t * (kWrHidden / 32u) : nullptr,
                                 col_base, lane, ag_tx_row);
}

template <bool DoRead1, bool DoRead2, bool PreloadedW, bool StreamR2 = false>
__device__ __forceinline__ void wr_finish_reads(float (&mix1)[8],
                                                float (&mix2)[8],
                                                const WideResReadSpec& r1,
                                                const WideResReadSpec& r2,
                                                const float (&w1_pre)[8],
                                                const float (&w2_pre)[8],
                                                std::size_t t,
                                                int col_base,
                                                int lane,
                                                int warp,
                                                float* smem1,
                                                float* smem2,
                                                std::uint8_t* __restrict__ ag_tx_row = nullptr) {
    static_assert(DoRead1, "wr_finish_reads requires DoRead1");
    if constexpr (DoRead2) {
        // Reduce both reads with disjoint SMEM arrays and a single pair of CTA barriers,
        // matching wide_res.cu::block_reduce_sum summation order bit-for-bit.
        float sq1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 xb = __float2bfloat16_rn(mix1[i]);
            mix1[i]                = __bfloat162float(xb);
            sq1 += mix1[i] * mix1[i];
        }
        float sq2 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 xb = __float2bfloat16_rn(mix2[i]);
            mix2[i]                = __bfloat162float(xb);
            sq2 += mix2[i] * mix2[i];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq1 += __shfl_down_sync(0xffffffffu, sq1, off);
            sq2 += __shfl_down_sync(0xffffffffu, sq2, off);
        }
        if (lane == 0) {
            smem1[warp] = sq1;
            smem2[warp] = sq2;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWrWarps) ? smem1[lane] : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) smem1[0] = v;
        } else if (warp == 1) {
            float v = (lane < kWrWarps) ? smem2[lane] : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) smem2[0] = v;
        }
        __syncthreads();
        const float total_sq1 = smem1[0];
        const float total_sq2 = smem2[0];

        if constexpr (PreloadedW) {
            wr_store_read_row<false>(mix1, total_sq1, r1, w1_pre, t, col_base, lane, ag_tx_row);
            wr_store_read_row<StreamR2>(mix2, total_sq2, r2, w2_pre, t, col_base, lane);
        } else {
            (void)w1_pre;
            (void)w2_pre;
            float nw1[8];
            wr_load_norm_w_nc(r1.norm_w, col_base, nw1);
            wr_store_read_row<false>(mix1, total_sq1, r1, nw1, t, col_base, lane, ag_tx_row);
            float nw2[8];
            wr_load_norm_w_nc(r2.norm_w, col_base, nw2);
            wr_store_read_row<StreamR2>(mix2, total_sq2, r2, nw2, t, col_base, lane);
        }
    } else {
        (void)mix2;
        (void)r2;
        (void)w2_pre;
        (void)smem2;
        float sq1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 xb = __float2bfloat16_rn(mix1[i]);
            mix1[i]                = __bfloat162float(xb);
            sq1 += mix1[i] * mix1[i];
        }
        const float total_sq1 = wr_block_reduce_sum(sq1, smem1, lane, warp);

        if constexpr (PreloadedW) {
            wr_store_read_row(mix1, total_sq1, r1, w1_pre, t, col_base, lane, ag_tx_row);
        } else {
            (void)w1_pre;
            float nw1[8];
            wr_load_norm_w_nc(r1.norm_w, col_base, nw1);
            wr_store_read_row(mix1, total_sq1, r1, nw1, t, col_base, lane, ag_tx_row);
        }
    }
}

// Stores reduced y_lat [768] BF16 for warps 0..2 (tid < 96), or fuses bit-exact
// moe_latent_rms_norm (matching src/kernels/moe/moe_decode.cu::moe_latent_rms_norm_kernel)
// and writes this rank's contiguous [768 / tp_size] BF16 slice directly into y_lat_out.
__device__ __forceinline__ void wr_store_y_lat_maybe_norm(uint4 y_sum,
                                                          __nv_bfloat16* __restrict__ y_lat_out,
                                                          const float* __restrict__ y_lat_norm_w,
                                                          std::size_t t,
                                                          int lane,
                                                          int warp,
                                                          int col_base,
                                                          int tp_size,
                                                          int tp_rank,
                                                          float* smem_lat) {
    if (y_lat_norm_w == nullptr) {
        wr_store_bf16x8(y_lat_out + t * kWrLatent, col_base, y_sum);
        return;
    }

    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&y_sum);
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        v[2 * i]       = f.x;
        v[2 * i + 1]   = f.y;
        sq += f.x * f.x + f.y * f.y;
    }

    sq = warp_sum_f32(sq);
    if (lane == 0) smem_lat[warp] = sq;
    // Synchronize ONLY warps 0..2 (96 threads) without stalling warps 3..11.
    asm volatile("bar.sync 1, 96;" ::: "memory");
    const float total_sq = smem_lat[0] + smem_lat[1] + smem_lat[2];
    const float inv_rms  = rsqrtf(total_sq * (1.0f / static_cast<float>(kWrLatent)) + dims::kRmsEps);

    const int local_dim = static_cast<int>(kWrLatent) / tp_size;
    const int col_begin = tp_rank * local_dim;
    if (col_base < col_begin || col_base >= col_begin + local_dim) return;

    const float4 w0  = ld_nc_f4(y_lat_norm_w + col_base);
    const float4 w1  = ld_nc_f4(y_lat_norm_w + col_base + 4);
    const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    alignas(16) __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv_rms * w[i]);
    *reinterpret_cast<uint4*>(y_lat_out + t * static_cast<std::size_t>(local_dim) +
                              (col_base - col_begin)) = *reinterpret_cast<const uint4*>(ob);
}

// Per-thread operands preloaded from local DRAM while RDMA is in flight (T <= 32 low-latency path).
// Scalar WideRes logits (wr/ret/fac1/fac2) are hoisted to shared memory once per CTA (tid < 3).
template <bool DoRead1, bool DoRead2, bool HasYLat>
struct WrPreloaded {
    uint4 tx_m{};
    uint4 tx_y{};
    uint4 x_raw[kWrStreams]{};
    float w1[8]{};
    float w2[8]{};

    __device__ __forceinline__ void preload(const __nv_bfloat16* __restrict__ tx,
                                            const __nv_bfloat16* __restrict__ X,
                                            std::size_t t,
                                            std::size_t T_sz,
                                            int tid,
                                            int col_base,
                                            const WideResWriteSpec& write_spec,
                                            const WideResReadSpec& r1,
                                            const WideResReadSpec& r2,
                                            float (&s_wr)[kWrStreams],
                                            float (&s_ret)[kWrStreams],
                                            float (&s_f1)[kWrStreams],
                                            float (&s_f2)[kWrStreams]) {
        const auto* tx4 = reinterpret_cast<const uint4*>(tx);
        tx_m            = ld_cs_u4(tx4 + t * kWrVecsPerRow + tid);
        if constexpr (HasYLat) {
            if (tid < kWrLatVecsPerRow) {
                tx_y = ld_cs_u4(tx4 + T_sz * kWrVecsPerRow + t * kWrLatVecsPerRow + tid);
            }
        } else {
            (void)T_sz;
        }
#pragma unroll
        for (int s = 0; s < kWrStreams; ++s) {
            x_raw[s] = ld_ca_u4(X + (t * kWrStreams + static_cast<std::size_t>(s)) * kWrHidden +
                                col_base);
        }
        if (tid < kWrStreams) {
            s_wr[tid]  = wr_fast_sigmoid(ld_nc_f32(write_spec.write_logit + tid)) * 2.0f;
            s_ret[tid] = fmaf(wr_fast_sigmoid(-ld_nc_f32(write_spec.retention_logit + tid)),
                              -write_spec.max_forget, 1.0f);
            if constexpr (DoRead1) {
                s_f1[tid] = __bfloat162float(
                    __float2bfloat16_rn(wr_fast_sigmoid(ld_nc_f32(r1.read_logit + tid))));
            }
            if constexpr (DoRead2) {
                s_f2[tid] = __bfloat162float(
                    __float2bfloat16_rn(wr_fast_sigmoid(ld_nc_f32(r2.read_logit + tid))));
            }
        }
        if constexpr (DoRead1) {
            wr_load_norm_w_nc(r1.norm_w, col_base, w1);
        } else {
            (void)r1;
            (void)s_f1;
        }
        if constexpr (DoRead2) {
            wr_load_norm_w_nc(r2.norm_w, col_base, w2);
        } else {
            (void)r2;
            (void)s_f2;
        }
    }

    __device__ __forceinline__ void finish_split(const std::uint8_t* __restrict__ rx_a_base,
                                                 const std::uint8_t* __restrict__ rx_b_base,
                                                 std::size_t rail_a_bytes,
                                                 __nv_bfloat16* __restrict__ X,
                                                 __nv_bfloat16* __restrict__ y_lat_out,
                                                 const float* __restrict__ y_lat_norm_w,
                                                 int tp_size,
                                                 int tp_rank,
                                                 std::size_t t,
                                                 std::size_t T_sz,
                                                 int tid,
                                                 int lane,
                                                 int warp,
                                                 int col_base,
                                                 const WideResReadSpec& r1,
                                                 const WideResReadSpec& r2,
                                                 const float (&s_wr)[kWrStreams],
                                                 const float (&s_ret)[kWrStreams],
                                                 const float (&s_f1)[kWrStreams],
                                                 const float (&s_f2)[kWrStreams],
                                                 float* smem1,
                                                 float* smem2,
                                                 float* smem_lat) const {
        auto rx_ptr_at = [&](std::size_t byte_off) -> const void* {
            return (byte_off < rail_a_bytes) ? (rx_a_base + byte_off)
                                             : (rx_b_base + (byte_off - rail_a_bytes));
        };
        const std::size_t m_off = (t * kWrVecsPerRow + static_cast<std::size_t>(tid)) * 16u;
        const uint4 rx_m        = ld_rx_u4(rx_ptr_at(m_off));

        if constexpr (HasYLat) {
            if (tid < kWrLatVecsPerRow) {
                const std::size_t y_off =
                    (T_sz * kWrVecsPerRow + t * kWrLatVecsPerRow + static_cast<std::size_t>(tid)) *
                    16u;
                const uint4 rx_y = ld_rx_u4(rx_ptr_at(y_off));
                wr_store_y_lat_maybe_norm(wr_add_u4_bf16(tx_y, rx_y), y_lat_out, y_lat_norm_w, t,
                                          lane, warp, col_base, tp_size, tp_rank, smem_lat);
            }
        } else {
            (void)y_lat_out;
            (void)y_lat_norm_w;
            (void)tp_size;
            (void)tp_rank;
            (void)T_sz;
            (void)smem_lat;
        }

        float upd[8];
        wr_unpack_u4_to_f32(wr_add_u4_bf16(tx_m, rx_m), upd);

        float mix1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float mix2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
        for (int s = 0; s < kWrStreams; ++s) {
            float xv[8];
            wr_unpack_u4_to_f32(x_raw[s], xv);
            const float wr  = s_wr[s];
            const float ret = s_ret[s];
            const __nv_bfloat162 b0 = __float22bfloat162_rn(
                make_float2(fmaf(upd[0], wr, xv[0] * ret), fmaf(upd[1], wr, xv[1] * ret)));
            const __nv_bfloat162 b1 = __float22bfloat162_rn(
                make_float2(fmaf(upd[2], wr, xv[2] * ret), fmaf(upd[3], wr, xv[3] * ret)));
            const __nv_bfloat162 b2 = __float22bfloat162_rn(
                make_float2(fmaf(upd[4], wr, xv[4] * ret), fmaf(upd[5], wr, xv[5] * ret)));
            const __nv_bfloat162 b3 = __float22bfloat162_rn(
                make_float2(fmaf(upd[6], wr, xv[6] * ret), fmaf(upd[7], wr, xv[7] * ret)));
            const uint4 out_packed = make_uint4(
                *reinterpret_cast<const std::uint32_t*>(&b0),
                *reinterpret_cast<const std::uint32_t*>(&b1),
                *reinterpret_cast<const std::uint32_t*>(&b2),
                *reinterpret_cast<const std::uint32_t*>(&b3));
            *reinterpret_cast<uint4*>(
                X + (t * kWrStreams + static_cast<std::size_t>(s)) * kWrHidden + col_base) =
                out_packed;

            if constexpr (DoRead1 || DoRead2) {
                wr_unpack_u4_to_f32(out_packed, xv);
            }
            if constexpr (DoRead1) {
                const float fac1 = s_f1[s];
#pragma unroll
                for (int i = 0; i < 8; ++i) mix1[i] = fmaf(fac1, xv[i], mix1[i]);
            }
            if constexpr (DoRead2) {
                const float fac2 = s_f2[s];
#pragma unroll
                for (int i = 0; i < 8; ++i) mix2[i] = fmaf(fac2, xv[i], mix2[i]);
            }
        }

        if constexpr (DoRead1) {
            wr_finish_reads<DoRead1, DoRead2, true, false>(
                mix1, mix2, r1, r2, w1, w2, t, col_base, lane, warp, smem1, smem2);
        } else {
            (void)lane;
            (void)warp;
            (void)r1;
            (void)r2;
            (void)s_f1;
            (void)s_f2;
            (void)smem1;
            (void)smem2;
            (void)mix1;
            (void)mix2;
        }
    }
};

// Fast-path blockIdx.x == 0 + fallback AtomicCAS multi-CTA publish helper (zero Cycle-0 atomic
// contention on GB10 while remaining 100% scheduler-order-independent and deadlock-free on any GPU).
template <bool AllowDualOneWqe = false>
__device__ __forceinline__ bool grid_sync_try_publish_b0(const DeviceCommHandle& handle,
                                                         std::uint32_t slot,
                                                         std::uint32_t bytes,
                                                         std::uint64_t& tag_out) {
    GridSyncLine* sync = grid_sync_line(handle.d_seq);
    if (atomicCAS(&sync->leader_claimed, 0u, 1u) == 0u) {
        const std::uint64_t tag =
            publish_collective<false, true, AllowDualOneWqe>(handle, slot, bytes);
        st_relaxed_gpu_u64(&sync->tag, tag);
        st_release_gpu_u32(&sync->ready, 1u);
        tag_out = tag;
        return true;
    }
    return false;
}

template <bool AllowDualOneWqe = false>
__device__ __forceinline__ std::uint64_t grid_sync_resolve_and_reset(const DeviceCommHandle& handle,
                                                                     std::uint32_t slot,
                                                                     std::uint32_t bytes,
                                                                     bool is_leader,
                                                                     std::uint64_t leader_tag) {
    GridSyncLine* sync = grid_sync_line(handle.d_seq);
    std::uint64_t tag  = leader_tag;
    if (!is_leader) {
        if (ld_acquire_gpu_u32(&sync->ready) == 0u) {
            if (atomicCAS(&sync->leader_claimed, 0u, 1u) == 0u) {
                tag = publish_collective<false, true, AllowDualOneWqe>(handle, slot, bytes);
                st_relaxed_gpu_u64(&sync->tag, tag);
                st_release_gpu_u32(&sync->ready, 1u);
                is_leader = true;
            } else {
                while (ld_acquire_gpu_u32(&sync->ready) == 0u) {}
            }
        }
        if (!is_leader) {
            tag = ld_relaxed_gpu_u64(&sync->tag);
        }
    }
    if (atom_add_acq_rel_gpu_u32(&sync->done_cnt, 1u) == gridDim.x - 1u) {
        st_relaxed_gpu_u32(&sync->done_cnt, 0u);
        st_relaxed_gpu_u32(&sync->ready, 0u);
        st_release_gpu_u32(&sync->leader_claimed, 0u);
    }
    return tag;
}

// Single-CTA T=1 fused kernel: publishes RDMA immediately in thread 0, overlaps all local DRAM
// loads (X[0][0..2], tx, logits, norm_w) with RoCEv2 RTT, waits for completion trailer(s), then
// executes WideRes write + 1-or-2 reads + RMSNorm (+ optional MXFP8 + optional y_lat) in 1 launch.
template <bool DoRead1, bool DoRead2, bool HasYLat>
__global__ __launch_bounds__(kWrThreads, 1) void tp2_allreduce_wide_res_t1_kernel(
    DeviceCommHandle handle,
    std::uint32_t slot,
    const __nv_bfloat16* __restrict__ partial_in,
    __nv_bfloat16* __restrict__ X,
    WideResWriteSpec write_spec,
    WideResReadSpec r1,
    WideResReadSpec r2,
    __nv_bfloat16* __restrict__ y_lat_out,
    const float* __restrict__ y_lat_norm_w,
    bool direct_tx) {
    static_assert(!DoRead2 || DoRead1, "DoRead2 requires DoRead1");

    kernels::pdl_wait();
    partial_in   = kernels::pdl_coherent(partial_in);
    X            = kernels::pdl_coherent(X);
    handle.d_seq = kernels::pdl_coherent(handle.d_seq);

    const int tid      = static_cast<int>(threadIdx.x);
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int col_base = tid * 8;

    __shared__ float s_wr[kWrStreams];
    __shared__ float s_ret[kWrStreams];
    __shared__ float s_f1[kWrStreams];
    __shared__ float s_f2[kWrStreams];
    __shared__ float smem1[DoRead1 ? kWrWarps : 1];
    __shared__ float smem2[DoRead2 ? kWrWarps : 1];
    __shared__ float smem_lat[HasYLat ? 3 : 1];

    auto* tx = kernels::pdl_coherent(handle.tx_buf_as<__nv_bfloat16>(slot));
    auto* rx = kernels::pdl_coherent(handle.rx_buf_as<const __nv_bfloat16>(slot));

    constexpr std::size_t kTotalElems = HasYLat ? (kWrHidden + kWrLatent) : kWrHidden;
    constexpr std::uint32_t kBytes =
        static_cast<std::uint32_t>(kTotalElems * sizeof(__nv_bfloat16));

    if (!direct_tx) {
        if (is_16b_aligned(partial_in)) {
            constexpr std::size_t kVecN = kTotalElems >> 3;
            const auto* src4            = reinterpret_cast<const uint4*>(partial_in);
            auto* dst4                  = reinterpret_cast<uint4*>(tx);
            for (std::size_t i = static_cast<std::size_t>(tid); i < kVecN; i += kWrThreads) {
                dst4[i] = src4[i];
            }
        } else {
            for (std::size_t i = static_cast<std::size_t>(tid); i < kTotalElems; i += kWrThreads) {
                tx[i] = partial_in[i];
            }
        }
        __threadfence_system();
        __syncthreads();
    }

    std::uint64_t expected_tag = 0ull;
    if (tid == 0) {
        expected_tag = publish_collective<false, true, true>(handle, slot, kBytes);
    }
    kernels::pdl_trigger();

    WrPreloaded<DoRead1, DoRead2, HasYLat> pre;
    pre.preload(tx, X, 0u, 1u, tid, col_base, write_spec, r1, r2, s_wr, s_ret, s_f1, s_f2);

    const SmallSlotRxPlan rxp = resolve_small_slot_rx_plan<true>(handle, slot, rx, kBytes);
    std::uint64_t wait_ns     = 0ull;
    if (tid == 0) {
        wait_ns = wait_for_trailer_ns_ret<true, true>(handle.d_seq, rxp.tr_a, expected_tag,
                                                      kDefaultTrailerSleepNs);
        if (rxp.tr_b != nullptr) {
            wait_ns += wait_for_trailer_ns_ret<true, true>(handle.d_seq, rxp.tr_b, expected_tag,
                                                           kDefaultTrailerSleepNs);
        }
    }
    __syncthreads();

    pre.finish_split(rxp.rx_a_base, rxp.rx_b_base, rxp.rail_a_bytes, X, y_lat_out, y_lat_norm_w,
                     handle.world_size, handle.rank, 0u, 1u, tid, lane, warp, col_base, r1, r2,
                     s_wr, s_ret, s_f1, s_f2, smem1, smem2, smem_lat);

    // Off-critical-path wait telemetry (after all output stores have issued).
    if (tid == 0 && wait_ns != 0ull) {
        record_wait_stats_gpu(handle.d_seq, wait_ns);
    }
}

// 1-Kernel fused multi-CTA (2 <= T <= 32, direct_tx) WideRes AllReduce:
// Dual-rail 1-WQE 64B BlueFlame + per-rail trailer filtering + deadlock-free cooperative
// leader-poll/L2-broadcast + deferred off-critical-path telemetry.
template <bool DoRead1, bool DoRead2, bool HasYLat>
__global__ __launch_bounds__(kWrThreads) void tp2_allreduce_wide_res_multi_kernel(
    DeviceCommHandle handle,
    std::uint32_t slot,
    __nv_bfloat16* __restrict__ X,
    std::int32_t T,
    WideResWriteSpec write_spec,
    WideResReadSpec r1,
    WideResReadSpec r2,
    __nv_bfloat16* __restrict__ y_lat_out,
    const float* __restrict__ y_lat_norm_w) {
    static_assert(!DoRead2 || DoRead1, "DoRead2 requires DoRead1");

    kernels::pdl_wait();
    X            = kernels::pdl_coherent(X);
    handle.d_seq = kernels::pdl_coherent(handle.d_seq);
    auto* tx     = kernels::pdl_coherent(handle.tx_buf_as<const __nv_bfloat16>(slot));
    auto* rx     = kernels::pdl_coherent(handle.rx_buf_as<const __nv_bfloat16>(slot));

    const std::size_t t    = static_cast<std::size_t>(blockIdx.x);
    const std::size_t T_sz = static_cast<std::size_t>(T);
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int col_base     = tid * 8;

    constexpr std::size_t kElemsPerTok = HasYLat ? (kWrHidden + kWrLatent) : kWrHidden;
    const std::uint32_t bytes =
        static_cast<std::uint32_t>(T_sz * kElemsPerTok * sizeof(__nv_bfloat16));

    bool is_leader             = false;
    std::uint64_t expected_tag = 0ull;
    if (tid == 0 && blockIdx.x == 0) {
        is_leader = grid_sync_try_publish_b0<true>(handle, slot, bytes, expected_tag);
    }
    kernels::pdl_trigger();

    __shared__ float s_wr[kWrStreams];
    __shared__ float s_ret[kWrStreams];
    __shared__ float s_f1[kWrStreams];
    __shared__ float s_f2[kWrStreams];
    __shared__ float smem1[DoRead1 ? kWrWarps : 1];
    __shared__ float smem2[DoRead2 ? kWrWarps : 1];
    __shared__ float smem_lat[HasYLat ? 3 : 1];

    WrPreloaded<DoRead1, DoRead2, HasYLat> pre;
    pre.preload(tx, X, t, T_sz, tid, col_base, write_spec, r1, r2, s_wr, s_ret, s_f1, s_f2);

    const SmallSlotRxPlan rxp = resolve_small_slot_rx_plan<true>(handle, slot, rx, bytes);
    std::uint64_t wait_ns     = 0ull;
    if (tid == 0) {
        expected_tag =
            grid_sync_resolve_and_reset<true>(handle, slot, bytes, is_leader, expected_tag);
        GridSyncLine* sync        = grid_sync_line(handle.d_seq);
        constexpr std::size_t kRowB = kWrHidden * sizeof(__nv_bfloat16);
        const std::size_t row_beg   = t * kRowB;
        const std::size_t row_end   = row_beg + kRowB;
        const bool need_a           = !rxp.use_dual || (row_beg < rxp.rail_a_bytes);
        const bool need_b           = rxp.use_dual && (HasYLat || (row_end > rxp.rail_a_bytes));
        if (need_a) {
            wait_ns += wait_trailer_coop_ret(handle.d_seq, rxp.tr_a, &sync->rail_a_tag,
                                             expected_tag, blockIdx.x == 0);
        }
        if (need_b) {
            wait_ns += wait_trailer_coop_ret(handle.d_seq, rxp.tr_b, &sync->rail_b_tag,
                                             expected_tag, blockIdx.x == gridDim.x - 1u);
        }
    }
    __syncthreads();

    pre.finish_split(rxp.rx_a_base, rxp.rx_b_base, rxp.rail_a_bytes, X, y_lat_out, y_lat_norm_w,
                     handle.world_size, handle.rank, t, T_sz, tid, lane, warp, col_base, r1, r2,
                     s_wr, s_ret, s_f1, s_f2, smem1, smem2, smem_lat);

    if (tid == 0 && blockIdx.x == 0 && wait_ns != 0ull) {
        record_wait_stats_gpu(handle.d_seq, wait_ns);
    }
}

// Wave-aligned R2 stripe descriptor (14 free % 3 == 2 slots per large AR slot, validated in comm_protocol.h).
static_assert(kR2MaxStripes == PrefillArTilePlan::kMaxStripes,
              "kR2MaxStripes must match PrefillArTilePlan::kMaxStripes");

struct R2StripePlan {
    std::uint32_t count;
    std::uint32_t row_off[kR2MaxStripes];
    std::uint32_t rows[kR2MaxStripes];
    std::uint32_t bytes[kR2MaxStripes];
};

constexpr std::uint32_t wire_row_bytes(PrefillArWireMode mode) noexcept {
    return (mode == PrefillArWireMode::Fp8)
               ? kFp8WireRowBytes
               : static_cast<std::uint32_t>(kWrHidden * sizeof(__nv_bfloat16));
}

// Minimax-optimal 14-stripe planner solving r_k / r_{k-1} = d / w:
// - BF16 DoRead1 (wire-limited d/w ~ 0.80): tapers from larger first stripe to tiny final stripe
//   so GPU finishes right after the last wire byte arrives (fixes the old 1312-row T=4096 tail!).
// - BF16 DoRead1+2 (balanced d/w ~ 0.95): near-uniform gently-tapered 14 stripes.
// - FP8 wire (DRAM-limited d/w ~ 1.45): grows from small 48-row Stripe 0 so wire hides 100% in DRAM.
inline R2StripePlan make_r2_stripe_plan(std::uint32_t T,
                                        bool do_read2,
                                        PrefillArWireMode wire_mode) noexcept {
    const std::uint32_t row_b = wire_row_bytes(wire_mode);
    R2StripePlan plan{};
    if (T <= 128u) {
        plan.count      = 1u;
        plan.row_off[0] = 0u;
        plan.rows[0]    = T;
        plan.bytes[0]   = T * row_b;
        return plan;
    }

    if (wire_mode != PrefillArWireMode::Bf16) {
        // DRAM-limited FP8 wire: grow smoothly from 48-row wave-aligned Stripe 0.
        constexpr std::uint32_t kFp8Seeds[kR2MaxStripes - 1u] = {
            48u, 48u, 64u, 80u, 112u, 144u, 192u, 256u, 336u, 448u, 576u, 752u, 960u};
        std::uint32_t off = 0u;
        for (std::uint32_t i = 0u; i + 1u < kR2MaxStripes; ++i) {
            const std::uint32_t rem = T - off;
            const std::uint32_t s   = kFp8Seeds[i];
            if (rem <= s + (s >> 1)) { break; }
            plan.row_off[plan.count] = off;
            plan.rows[plan.count]    = s;
            plan.bytes[plan.count]   = s * row_b;
            off += s;
            ++plan.count;
        }
        const std::uint32_t last_rows = T - off;
        plan.row_off[plan.count]      = off;
        plan.rows[plan.count]         = last_rows;
        plan.bytes[plan.count]        = last_rows * row_b;
        ++plan.count;
        return plan;
    }

    // BF16 minimax-optimal 14-stripe weights matching exact d/w (DoRead1 ~0.80, DoRead1+2 ~0.95).
    static constexpr std::uint32_t kWRead1[kR2MaxStripes] = {
        960u, 752u, 576u, 448u, 336u, 256u, 208u, 160u, 112u, 96u, 64u, 48u, 48u, 32u};
    static constexpr std::uint32_t kWRead2[kR2MaxStripes] = {
        416u, 368u, 352u, 336u, 320u, 304u, 288u, 288u, 272u, 256u, 240u, 224u, 224u, 208u};
    const std::uint32_t* wts = do_read2 ? kWRead2 : kWRead1;
    const std::uint32_t n    = (T >= 1024u) ? kR2MaxStripes : 8u;
    std::uint32_t wsum       = 0u;
    for (std::uint32_t i = 0u; i < n; ++i) wsum += wts[i];

    std::uint32_t off = 0u;
    for (std::uint32_t i = 0u; i + 1u < n; ++i) {
        std::uint32_t r = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(T) * wts[i] + (wsum >> 1)) / wsum);
        r = std::max<std::uint32_t>(16u, (r + 8u) & ~15u);
        const std::uint32_t min_rem = (n - 1u - i) * 16u;
        if (off + r + min_rem > T) { r = (T > off + min_rem) ? (T - off - min_rem) : 16u; }
        plan.row_off[i] = off;
        plan.rows[i]    = r;
        plan.bytes[i]   = r * row_b;
        off += r;
    }
    plan.row_off[n - 1u] = off;
    plan.rows[n - 1u]    = T - off;
    plan.bytes[n - 1u]   = (T - off) * row_b;
    plan.count           = n;
    return plan;
}

__global__ void tp2_signal_r2_plan_kernel(DeviceCommHandle handle,
                                          std::uint32_t slot,
                                          R2StripePlan plan,
                                          std::uint32_t trailer_slot_base,
                                          std::uint32_t row_bytes) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }

    const std::uint64_t base_seq = ld_ar_seq(handle.d_seq);
    st_ar_seq(handle.d_seq, base_seq + static_cast<std::uint64_t>(plan.count));

#if !defined(CHONKENGINE_GB10)
    __threadfence_system();
#endif
    for (std::uint32_t i = 0u; i < plan.count; ++i) {
        const std::uint32_t bytes = plan.bytes[i];
        const DualRailSplit split = compute_dual_rail_split(
            bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
        const std::uint64_t seq = base_seq + 1ull + static_cast<std::uint64_t>(i);
        RingCmd* cmd            = &handle.d_ring[ring_index(seq)];
        cmd->slot               = slot;
        cmd->bytes              = bytes;
        cmd->flags              = (split.use_dual_rail ? kRingFlagDualRail : 0u) |
                                  kRingFlagSubStripe;
        cmd->byte_offset        = plan.row_off[i] * row_bytes;
        cmd->trailer_slot       = trailer_slot_base + i * kR2TrailerStride;
        cmd->trailer_tag        = make_trailer_tag(seq, bytes, split.use_dual_rail);
        st_release_sys_u64(&cmd->seq, seq);
    }
}

// Opt-in block-32 FP8 E4M3FN + FP16-scale prefill wire compressor (3264 B/row, -46.9% wire).
// 1 CTA/token (384 threads, 8 elems/thread, 4 threads = 32 elems, zero SMEM, zero __syncthreads).
__global__ __launch_bounds__(kWrThreads, 4) void tp2_quantize_bf16_to_fp8_wire_kernel(
    const __nv_bfloat16* __restrict__ bf16_src,
    std::uint8_t* __restrict__ wire_dst) {
    constexpr std::size_t kRowB = static_cast<std::size_t>(kFp8WireRowBytes);
    const std::size_t t   = static_cast<std::size_t>(blockIdx.x);
    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & 31;
    const int col_base    = tid * 8;

    const uint4 v_raw = *reinterpret_cast<const uint4*>(bf16_src + t * kWrHidden + col_base);
    float vals[8];
    wr_unpack_u4_to_f32(v_raw, vals);

    float local_max = fmaxf(
        fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3]))),
        fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7]))));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

    std::uint8_t* dst_row = wire_dst + t * kRowB;
    const float raw_scale = fminf(local_max * (1.0f / 448.0f), 65504.0f);
    const __half s_h      = __float2half_ru(raw_scale);
    const float s_val     = __half2float(s_h);
    const float inv_scale = (s_val > 0.0f) ? (1.0f / s_val) : 0.0f;
    if ((lane & 3) == 0) {
        reinterpret_cast<__half*>(dst_row + kWrHidden)[tid >> 2] = s_h;
    }

    const std::uint16_t p0 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(vals[0] * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(vals[1] * inv_scale, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p1 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(vals[2] * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(vals[3] * inv_scale, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p2 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(vals[4] * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(vals[5] * inv_scale, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p3 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(vals[6] * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(vals[7] * inv_scale, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint2*>(dst_row + col_base) = make_uint2(
        static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16),
        static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16));
}

__device__ __forceinline__ void wr_unpack_fp8x8_to_f32(uint2 q, float (&out)[8]) {
    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(q.x & 0xFFFFu), __NV_E4M3);
    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(q.x >> 16), __NV_E4M3);
    const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(q.y & 0xFFFFu), __NV_E4M3);
    const __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(q.y >> 16), __NV_E4M3);
    const float2 f0 = __half22float2(__half2(h0));
    const float2 f1 = __half22float2(__half2(h1));
    const float2 f2 = __half22float2(__half2(h2));
    const float2 f3 = __half22float2(__half2(h3));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
}

// Multi-CTA (1 CTA per token, 384 threads/CTA) WideRes streaming consumer:
// - PdlRole == 0: standard PDL (pdl_wait at entry, pdl_trigger immediately after) — TP=1, R1-Ready, Bulk.
// - PdlRole == 1: R2 non-final stripes (0..count-2): waits on its own stripe trailer,
//   then calls pdl_trigger() so the next disjoint stripe overlaps its tail wave with 0 launch gap.
// - PdlRole == 2: R2 final stripe (count-1): overlaps stripe count-2's tail wave, never triggers
//   early, and executes pdl_wait() at exit so ALL sibling stripes strictly complete before exit.
// - StreamX: uses ld.global.cs / st.global.cs on 72 MiB X and st.global.cs on r2.out_bf16.
// - Fp8Wire: false = exact BF16 (0.0000 KL), true = opt-in block-32 E4M3 + FP16 scale.
template <bool Tp2, bool DoRead1, bool DoRead2, bool HasYLat, int PdlRole = 0,
          bool StreamX = false, bool Fp8Wire = false>
__global__ __launch_bounds__(kWrThreads, DoRead2 ? 3 : 4) void tp2_wide_res_reduce_kernel(
    const __nv_bfloat16* __restrict__ tx,
    const __nv_bfloat16* __restrict__ rx,
    __nv_bfloat16* __restrict__ X,
    std::int32_t T,
    WideResWriteSpec write_spec,
    WideResReadSpec r1,
    WideResReadSpec r2,
    __nv_bfloat16* __restrict__ y_lat_out,
    const std::uint64_t* wait_trailer_a = nullptr,
    const std::uint64_t* wait_trailer_b = nullptr,
    DeviceSeqState* wait_state          = nullptr,
    std::uint32_t wait_bytes            = 0u,
    std::uint32_t wait_seq_back         = 0u,
    const float* y_lat_norm_w           = nullptr,
    int tp_size                         = 1,
    int tp_rank                         = 0) {
    static_assert(!DoRead2 || DoRead1, "DoRead2 requires DoRead1");
    static_assert(PdlRole == 0 || Tp2, "R2 PdlRole requires Tp2");
    static_assert(!Fp8Wire || (Tp2 && !HasYLat), "FP8 wire mode requires Tp2 && !HasYLat");

    if constexpr (PdlRole == 0) {
        kernels::pdl_wait();
    }
    tx = kernels::pdl_coherent(tx);
    rx = kernels::pdl_coherent(rx);
    X  = kernels::pdl_coherent(X);
    if (wait_state != nullptr) {
        wait_state = kernels::pdl_coherent(wait_state);
    }
    if constexpr (PdlRole == 0) {
        kernels::pdl_trigger();
    }

    const std::size_t t    = static_cast<std::size_t>(blockIdx.x);
    const std::size_t T_sz = static_cast<std::size_t>(T);
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int col_base     = tid * 8;

    __shared__ float s_wr[kWrStreams];
    __shared__ float s_ret[kWrStreams];
    __shared__ float s_f1[DoRead1 ? kWrStreams : 1];
    __shared__ float s_f2[DoRead2 ? kWrStreams : 1];
    __shared__ float smem1[DoRead1 ? kWrWarps : 1];
    __shared__ float smem2[DoRead2 ? kWrWarps : 1];
    __shared__ float smem_lat[HasYLat ? 3 : 1];

    if (tid < kWrStreams) {
        s_wr[tid]  = wr_fast_sigmoid(ld_nc_f32(write_spec.write_logit + tid)) * 2.0f;
        s_ret[tid] = fmaf(wr_fast_sigmoid(-ld_nc_f32(write_spec.retention_logit + tid)),
                          -write_spec.max_forget, 1.0f);
        if constexpr (DoRead1) {
            s_f1[tid] = __bfloat162float(
                __float2bfloat16_rn(wr_fast_sigmoid(ld_nc_f32(r1.read_logit + tid))));
        }
        if constexpr (DoRead2) {
            s_f2[tid] = __bfloat162float(
                __float2bfloat16_rn(wr_fast_sigmoid(ld_nc_f32(r2.read_logit + tid))));
        }
    }

    bool fused_stripe_wait = false;
    if constexpr (Tp2) {
        if (wait_trailer_a != nullptr) {
            fused_stripe_wait = true;
            if (tid == 0) {
                const std::uint64_t expected_tag = make_trailer_tag(
                    ld_ar_seq(wait_state) - static_cast<std::uint64_t>(wait_seq_back), wait_bytes,
                    wait_trailer_b != nullptr);
                const unsigned sleep_ns = (blockIdx.x == 0) ? kDefaultTrailerSleepNs : 256u;
                wait_for_trailer_ns<true>(wait_state, wait_trailer_a, expected_tag, sleep_ns);
                if (wait_trailer_b != nullptr) {
                    wait_for_trailer_ns<true>(wait_state, wait_trailer_b, expected_tag, sleep_ns);
                }
            }
        }
    } else {
        (void)wait_trailer_a;
        (void)wait_trailer_b;
        (void)wait_state;
        (void)wait_bytes;
        (void)wait_seq_back;
    }
    __syncthreads();
    if constexpr (PdlRole == 1) {
        kernels::pdl_trigger();
    }

    float upd[8];
    if constexpr (Tp2) {
        if constexpr (Fp8Wire) {
            constexpr std::size_t kRowB = static_cast<std::size_t>(kFp8WireRowBytes);
            const auto* tx_row = reinterpret_cast<const std::uint8_t*>(tx) + t * kRowB;
            const auto* rx_row = reinterpret_cast<const std::uint8_t*>(rx) + t * kRowB;
            const uint2 tx_q   = ld_cs_u2(tx_row + col_base);
            const uint2 rx_q   = fused_stripe_wait ? ld_rx_stream_u2(rx_row + col_base)
                                                   : ld_cv_u2(rx_row + col_base);
            const std::uint16_t ht = ld_cs_u16(tx_row + kWrHidden + (tid >> 2) * 2);
            const std::uint16_t hr = fused_stripe_wait
                                         ? ld_rx_stream_u16(rx_row + kWrHidden + (tid >> 2) * 2)
                                         : ld_cv_u16(rx_row + kWrHidden + (tid >> 2) * 2);
            const float s_tx = __half2float(*reinterpret_cast<const __half*>(&ht));
            const float s_rx = __half2float(*reinterpret_cast<const __half*>(&hr));
            float tx_f[8], rx_f[8];
            wr_unpack_fp8x8_to_f32(tx_q, tx_f);
            wr_unpack_fp8x8_to_f32(rx_q, rx_f);
            // Bit-identically commutative across ranks (no asymmetric FMA!):
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float sum = __fadd_rn(__fmul_rn(tx_f[i], s_tx), __fmul_rn(rx_f[i], s_rx));
                upd[i]          = __bfloat162float(__float2bfloat16_rn(sum));
            }
            (void)y_lat_out;
            (void)y_lat_norm_w;
            (void)tp_size;
            (void)tp_rank;
            (void)T_sz;
            (void)smem_lat;
        } else {
            const auto* tx4  = reinterpret_cast<const uint4*>(tx);
            const auto* rx4  = reinterpret_cast<const uint4*>(rx);
            const uint4 tx_m = ld_cs_u4(tx4 + t * kWrVecsPerRow + tid);
            const uint4 rx_m = fused_stripe_wait
                                   ? (StreamX ? ld_rx_stream_u4(rx4 + t * kWrVecsPerRow + tid)
                                              : ld_rx_u4(rx4 + t * kWrVecsPerRow + tid))
                                   : ld_cv_u4(rx4 + t * kWrVecsPerRow + tid);
            wr_unpack_u4_to_f32(wr_add_u4_bf16(tx_m, rx_m), upd);

            if constexpr (HasYLat) {
                if (tid < kWrLatVecsPerRow) {
                    const std::size_t y_vec = T_sz * kWrVecsPerRow + t * kWrLatVecsPerRow + tid;
                    const uint4 tx_y        = ld_cs_u4(tx4 + y_vec);
                    const uint4 rx_y        = fused_stripe_wait
                                                  ? (StreamX ? ld_rx_stream_u4(rx4 + y_vec)
                                                             : ld_rx_u4(rx4 + y_vec))
                                                  : ld_cv_u4(rx4 + y_vec);
                    wr_store_y_lat_maybe_norm(wr_add_u4_bf16(tx_y, rx_y), y_lat_out, y_lat_norm_w,
                                              t, lane, warp, col_base, tp_size, tp_rank, smem_lat);
                }
            } else {
                (void)y_lat_out;
                (void)y_lat_norm_w;
                (void)tp_size;
                (void)tp_rank;
                (void)T_sz;
                (void)smem_lat;
            }
        }
    } else {
        (void)rx;
        (void)fused_stripe_wait;
        const uint4 p_m = wr_load_bf16x8(tx + t * kWrHidden, col_base);
        wr_unpack_u4_to_f32(p_m, upd);

        if constexpr (HasYLat) {
            if (tid < kWrLatVecsPerRow) {
                const __nv_bfloat16* y_src = tx + T_sz * kWrHidden + t * kWrLatent;
                const uint4 p_y            = wr_load_bf16x8(y_src, col_base);
                wr_store_y_lat_maybe_norm(p_y, y_lat_out, y_lat_norm_w, t, lane, warp, col_base,
                                          tp_size, tp_rank, smem_lat);
            }
        } else {
            (void)y_lat_out;
            (void)y_lat_norm_w;
            (void)tp_size;
            (void)tp_rank;
            (void)T_sz;
            (void)smem_lat;
        }
    }

    float mix1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float mix2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int s = 0; s < kWrStreams; ++s) {
        __nv_bfloat16* x_ptr =
            X + (t * kWrStreams + static_cast<std::size_t>(s)) * kWrHidden + col_base;
        const uint4 x_raw = StreamX ? ld_cs_u4(x_ptr) : *reinterpret_cast<const uint4*>(x_ptr);
        float xv[8];
        wr_unpack_u4_to_f32(x_raw, xv);

        const float wr  = s_wr[s];
        const float ret = s_ret[s];
        const __nv_bfloat162 b0 = __float22bfloat162_rn(
            make_float2(fmaf(upd[0], wr, xv[0] * ret), fmaf(upd[1], wr, xv[1] * ret)));
        const __nv_bfloat162 b1 = __float22bfloat162_rn(
            make_float2(fmaf(upd[2], wr, xv[2] * ret), fmaf(upd[3], wr, xv[3] * ret)));
        const __nv_bfloat162 b2 = __float22bfloat162_rn(
            make_float2(fmaf(upd[4], wr, xv[4] * ret), fmaf(upd[5], wr, xv[5] * ret)));
        const __nv_bfloat162 b3 = __float22bfloat162_rn(
            make_float2(fmaf(upd[6], wr, xv[6] * ret), fmaf(upd[7], wr, xv[7] * ret)));
        const uint4 out_packed = make_uint4(
            *reinterpret_cast<const std::uint32_t*>(&b0),
            *reinterpret_cast<const std::uint32_t*>(&b1),
            *reinterpret_cast<const std::uint32_t*>(&b2),
            *reinterpret_cast<const std::uint32_t*>(&b3));
        if constexpr (StreamX) {
            st_cs_u4(x_ptr, out_packed);
        } else {
            *reinterpret_cast<uint4*>(x_ptr) = out_packed;
        }
        if constexpr (DoRead1 || DoRead2) {
            wr_unpack_u4_to_f32(out_packed, xv);
        }

        if constexpr (DoRead1) {
            const float fac = s_f1[s];
#pragma unroll
            for (int i = 0; i < 8; ++i) mix1[i] = fmaf(fac, xv[i], mix1[i]);
        }
        if constexpr (DoRead2) {
            const float fac = s_f2[s];
#pragma unroll
            for (int i = 0; i < 8; ++i) mix2[i] = fmaf(fac, xv[i], mix2[i]);
        }
    }

    if constexpr (DoRead1) {
        float dummy_w[8] = {};
        wr_finish_reads<DoRead1, DoRead2, false, StreamX>(
            mix1, mix2, r1, r2, dummy_w, dummy_w, t, col_base, lane, warp, smem1, smem2);
    } else {
        (void)lane;
        (void)warp;
        (void)s_f1;
        (void)s_f2;
        (void)smem1;
        (void)smem2;
        (void)mix1;
        (void)mix2;
    }

    if constexpr (PdlRole == 2) {
        kernels::pdl_wait();
    }
}

// Standalone 96-thread/CTA (3 warps = 768 BF16) y_lat reduce + exact RMSNorm
// for R1 MoE mixers: waits on tr_lat in-kernel with configurable wait_seq_back,
// writes this rank's [T][384] y_lat_norm slice, and optionally waits PDL at exit.
template <bool UsePdl = true>
__global__ __launch_bounds__(kWrLatVecsPerRow, 4) void tp2_y_lat_reduce_norm_kernel(
    const __nv_bfloat16* __restrict__ tx_y,
    const __nv_bfloat16* __restrict__ rx_y,
    __nv_bfloat16* __restrict__ y_lat_out,
    const float* __restrict__ y_lat_norm_w,
    const std::uint64_t* wait_trailer_a,
    const std::uint64_t* wait_trailer_b,
    DeviceSeqState* wait_state,
    std::uint32_t wait_bytes,
    int tp_size,
    int tp_rank,
    std::uint32_t wait_seq_back = 0u) {
    if constexpr (UsePdl) {
        tx_y       = kernels::pdl_coherent(tx_y);
        rx_y       = kernels::pdl_coherent(rx_y);
        wait_state = kernels::pdl_coherent(wait_state);
    }

    const std::size_t t = static_cast<std::size_t>(blockIdx.x);
    const int tid       = static_cast<int>(threadIdx.x);
    const int lane      = tid & 31;
    const int warp      = tid >> 5;
    const int col_base  = tid * 8;

    __shared__ float smem_lat[3];

    if (tid == 0) {
        const std::uint64_t expected_tag = make_trailer_tag(
            ld_ar_seq(wait_state) - static_cast<std::uint64_t>(wait_seq_back), wait_bytes,
            wait_trailer_b != nullptr);
        const unsigned sleep_ns = (blockIdx.x == 0) ? kDefaultTrailerSleepNs : 256u;
        wait_for_trailer_ns<true>(wait_state, wait_trailer_a, expected_tag, sleep_ns);
        if (wait_trailer_b != nullptr) {
            wait_for_trailer_ns<true>(wait_state, wait_trailer_b, expected_tag, sleep_ns);
        }
    }
    __syncthreads();

    const auto* tx4 = reinterpret_cast<const uint4*>(tx_y);
    const auto* rx4 = reinterpret_cast<const uint4*>(rx_y);
    const std::size_t idx = t * kWrLatVecsPerRow + static_cast<std::size_t>(tid);
    const uint4 y_sum = wr_add_u4_bf16(ld_cs_u4(tx4 + idx), ld_rx_stream_u4(rx4 + idx));

    if (y_lat_norm_w == nullptr) {
        wr_store_bf16x8(y_lat_out + t * kWrLatent, col_base, y_sum);
    } else {
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&y_sum);
        float v[8];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(pairs[i]);
            v[2 * i]       = f.x;
            v[2 * i + 1]   = f.y;
            sq += f.x * f.x + f.y * f.y;
        }
        sq = warp_sum_f32(sq);
        if (lane == 0) smem_lat[warp] = sq;
        __syncthreads();
        const float total_sq = smem_lat[0] + smem_lat[1] + smem_lat[2];
        const float inv_rms =
            rsqrtf(total_sq * (1.0f / static_cast<float>(kWrLatent)) + dims::kRmsEps);

        const int local_dim = static_cast<int>(kWrLatent) / tp_size;
        const int col_begin = tp_rank * local_dim;
        if (col_base >= col_begin && col_base < col_begin + local_dim) {
            const float4 w0  = ld_nc_f4(y_lat_norm_w + col_base);
            const float4 w1  = ld_nc_f4(y_lat_norm_w + col_base + 4);
            const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const __nv_bfloat162 b0 =
                __float22bfloat162_rn(make_float2(v[0] * inv_rms * w[0], v[1] * inv_rms * w[1]));
            const __nv_bfloat162 b1 =
                __float22bfloat162_rn(make_float2(v[2] * inv_rms * w[2], v[3] * inv_rms * w[3]));
            const __nv_bfloat162 b2 =
                __float22bfloat162_rn(make_float2(v[4] * inv_rms * w[4], v[5] * inv_rms * w[5]));
            const __nv_bfloat162 b3 =
                __float22bfloat162_rn(make_float2(v[6] * inv_rms * w[6], v[7] * inv_rms * w[7]));
            *reinterpret_cast<uint4*>(y_lat_out + t * static_cast<std::size_t>(local_dim) +
                                      (col_base - col_begin)) =
                make_uint4(*reinterpret_cast<const std::uint32_t*>(&b0),
                           *reinterpret_cast<const std::uint32_t*>(&b1),
                           *reinterpret_cast<const std::uint32_t*>(&b2),
                           *reinterpret_cast<const std::uint32_t*>(&b3));
        }
    }

    if constexpr (UsePdl) {
        // Ensure preceding WideRes grid is strictly complete before the next kernel starts.
        kernels::pdl_wait();
    }
}

template <bool DoRead1, bool DoRead2, bool Fp8Wire>
void launch_r2_stripe_consumers(cudaStream_t stream,
                                const DeviceCommHandle& handle,
                                std::uint32_t slot,
                                const R2StripePlan& plan,
                                std::uint32_t tr_base,
                                __nv_bfloat16* X,
                                const WideResWriteSpec& write_spec,
                                const WideResReadSpec& r1,
                                const WideResReadSpec& r2) {
    constexpr std::size_t kRowB =
        Fp8Wire ? static_cast<std::size_t>(kFp8WireRowBytes) : (kWrHidden * sizeof(__nv_bfloat16));
    const auto* tx_u8 = handle.tx_buf_as<const std::uint8_t>(slot);
    const auto* rx_u8 = handle.rx_buf_as<const std::uint8_t>(slot);
    auto offset_read  = [](const WideResReadSpec& rs, std::size_t row_off) -> WideResReadSpec {
        WideResReadSpec out = rs;
        if (out.out_bf16 != nullptr) out.out_bf16 += row_off * kWrHidden;
        if (out.out_q != nullptr) out.out_q += row_off * kWrHidden;
        if (out.out_s != nullptr) out.out_s += row_off * (kWrHidden / 32u);
        return out;
    };

    for (std::uint32_t i = 0u; i < plan.count; ++i) {
        const std::size_t row_off   = static_cast<std::size_t>(plan.row_off[i]);
        const std::int32_t T_s      = static_cast<std::int32_t>(plan.rows[i]);
        const std::uint32_t s_bytes = plan.bytes[i];
        const std::uint32_t tr_slot = tr_base + i * kR2TrailerStride;
        const DualRailSplit split   = compute_dual_rail_split(
            s_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
        const auto* tr_a             = &handle.d_rx_trailer_a[tr_slot].seq;
        const auto* tr_b             = split.use_dual_rail ? &handle.d_rx_trailer_b[tr_slot].seq : nullptr;
        const std::uint32_t seq_back = plan.count - 1u - i;
        const auto* tx_s = reinterpret_cast<const __nv_bfloat16*>(tx_u8 + row_off * kRowB);
        const auto* rx_s = reinterpret_cast<const __nv_bfloat16*>(rx_u8 + row_off * kRowB);

        if (plan.count == 1u) {
            tp2_wide_res_reduce_kernel<true, DoRead1, DoRead2, false, 0, true, Fp8Wire>
                <<<static_cast<unsigned int>(T_s), kWrThreads, 0, stream>>>(
                    tx_s, rx_s, X + row_off * kWrStreams * kWrHidden, T_s, write_spec,
                    offset_read(r1, row_off), offset_read(r2, row_off),
                    static_cast<__nv_bfloat16*>(nullptr), tr_a, tr_b, handle.d_seq, s_bytes,
                    seq_back, static_cast<const float*>(nullptr), handle.world_size, handle.rank);
            check_comm_launch(cudaGetLastError(), "tp2_wide_res_reduce_kernel(r2_single)");
        } else if (i == 0u) {
            // Stripe 0 uses a normal launch so signal_r2_plan and producer GEMM are 100% done.
            tp2_wide_res_reduce_kernel<true, DoRead1, DoRead2, false, 1, true, Fp8Wire>
                <<<static_cast<unsigned int>(T_s), kWrThreads, 0, stream>>>(
                    tx_s, rx_s, X + row_off * kWrStreams * kWrHidden, T_s, write_spec,
                    offset_read(r1, row_off), offset_read(r2, row_off),
                    static_cast<__nv_bfloat16*>(nullptr), tr_a, tr_b, handle.d_seq, s_bytes,
                    seq_back, static_cast<const float*>(nullptr), handle.world_size, handle.rank);
            check_comm_launch(cudaGetLastError(), "tp2_wide_res_reduce_kernel(r2_s0)");
        } else if (i + 1u == plan.count) {
            check_comm_launch(
                kernels::pdl_launch(
                    tp2_wide_res_reduce_kernel<true, DoRead1, DoRead2, false, 2, true, Fp8Wire>,
                    dim3(static_cast<unsigned int>(T_s)), dim3(kWrThreads), 0, stream,
                    tx_s, rx_s, X + row_off * kWrStreams * kWrHidden, T_s, write_spec,
                    offset_read(r1, row_off), offset_read(r2, row_off),
                    static_cast<__nv_bfloat16*>(nullptr), tr_a, tr_b, handle.d_seq, s_bytes,
                    seq_back, static_cast<const float*>(nullptr), handle.world_size, handle.rank),
                "tp2_wide_res_reduce_kernel(r2_last)");
        } else {
            check_comm_launch(
                kernels::pdl_launch(
                    tp2_wide_res_reduce_kernel<true, DoRead1, DoRead2, false, 1, true, Fp8Wire>,
                    dim3(static_cast<unsigned int>(T_s)), dim3(kWrThreads), 0, stream,
                    tx_s, rx_s, X + row_off * kWrStreams * kWrHidden, T_s, write_spec,
                    offset_read(r1, row_off), offset_read(r2, row_off),
                    static_cast<__nv_bfloat16*>(nullptr), tr_a, tr_b, handle.d_seq, s_bytes,
                    seq_back, static_cast<const float*>(nullptr), handle.world_size, handle.rank),
                "tp2_wide_res_reduce_kernel(r2_mid)");
        }
    }
}

template <bool DoRead1, bool DoRead2, bool HasYLat>
void dispatch_wide_res_impl(cudaStream_t stream,
                            const DeviceCommHandle& handle,
                            std::uint32_t slot,
                            const __nv_bfloat16* partial_in,
                            __nv_bfloat16* X,
                            std::int32_t T,
                            const WideResWriteSpec& write_spec,
                            const WideResReadSpec& r1,
                            const WideResReadSpec& r2,
                            __nv_bfloat16* y_lat_out,
                            const float* y_lat_norm_w,
                            PrefillArWireMode wire_mode) {
    if (handle.world_size <= 1) {
        if (T >= 512) {
            check_comm_launch(
                kernels::pdl_launch(
                    tp2_wide_res_reduce_kernel<false, DoRead1, DoRead2, HasYLat, 0, true, false>,
                    dim3(static_cast<unsigned int>(T)), dim3(kWrThreads), 0, stream,
                    partial_in, static_cast<const __nv_bfloat16*>(nullptr), X, T, write_spec, r1, r2,
                    y_lat_out, static_cast<const std::uint64_t*>(nullptr),
                    static_cast<const std::uint64_t*>(nullptr),
                    static_cast<DeviceSeqState*>(nullptr), 0u, 0u, y_lat_norm_w, 1, 0),
                "tp2_wide_res_reduce_kernel(tp1_stream)");
        } else {
            check_comm_launch(
                kernels::pdl_launch(
                    tp2_wide_res_reduce_kernel<false, DoRead1, DoRead2, HasYLat, 0, false, false>,
                    dim3(static_cast<unsigned int>(T)), dim3(kWrThreads), 0, stream,
                    partial_in, static_cast<const __nv_bfloat16*>(nullptr), X, T, write_spec, r1, r2,
                    y_lat_out, static_cast<const std::uint64_t*>(nullptr),
                    static_cast<const std::uint64_t*>(nullptr),
                    static_cast<DeviceSeqState*>(nullptr), 0u, 0u, y_lat_norm_w, 1, 0),
                "tp2_wide_res_reduce_kernel(tp1)");
        }
        return;
    }

    constexpr std::size_t kElemsPerTok = HasYLat ? (kWrHidden + kWrLatent) : kWrHidden;
    const std::size_t total_elems      = static_cast<std::size_t>(T) * kElemsPerTok;
    const std::size_t bytes            = collective_bytes(total_elems, sizeof(__nv_bfloat16));
    const bool direct_tx = (static_cast<const void*>(partial_in) == handle.tx_buf(slot));
    auto* tx             = handle.tx_buf_as<__nv_bfloat16>(slot);
    auto* rx             = handle.rx_buf_as<const __nv_bfloat16>(slot);

    if (T == 1 && bytes <= kFusedSingleCtaMaxBytes) {
        check_comm_launch(
            kernels::pdl_launch(
                tp2_allreduce_wide_res_t1_kernel<DoRead1, DoRead2, HasYLat>,
                dim3(1), dim3(kWrThreads), 0, stream,
                handle, slot, partial_in, X, write_spec, r1, r2, y_lat_out, y_lat_norm_w,
                direct_tx),
            "tp2_allreduce_wide_res_t1_kernel");
    } else if (T <= kWrLowLatencyMaxT && bytes <= kSmallSlotBytes) {
        if (!direct_tx) {
            const int copy_grid = bulk_grid_size((total_elems + 7u) >> 3);
            tp2_copy_bf16_to_tx_kernel<<<copy_grid, kBulkThreads, 0, stream>>>(
                partial_in, tx, total_elems);
            check_comm_launch(cudaGetLastError(), "tp2_copy_bf16_to_tx_kernel");
        }
        check_comm_launch(
            kernels::pdl_launch(
                tp2_allreduce_wide_res_multi_kernel<DoRead1, DoRead2, HasYLat>,
                dim3(static_cast<unsigned int>(T)), dim3(kWrThreads), 0, stream,
                handle, slot, X, T, write_spec, r1, r2, y_lat_out, y_lat_norm_w),
            "tp2_allreduce_wide_res_multi_kernel");
    } else if (!HasYLat && slot >= kSmallSlots && slot < kSmallSlots + kLargeArSlots && T >= 512 &&
               wire_mode == PrefillArWireMode::Fp8 && !direct_tx) {
        // 2-stage pipelined FP8 wire quantize + growing-stripe R2 AllReduce + fused dequant WideRes:
        // Stage 0 quantizes & publishes Stripe 0 (48..128 rows) immediately so Stripe 0 finishes
        // crossing RoCEv2 WHILE Stage 1 quantizes Stripes 1..N-1!
        const R2StripePlan plan     = make_r2_stripe_plan(static_cast<std::uint32_t>(T), DoRead2, wire_mode);
        const std::uint32_t tr_base = r2_geom_trailer_base(slot);
        const std::uint32_t row_b   = wire_row_bytes(wire_mode);
        auto* tx_u8                 = handle.tx_buf_as<std::uint8_t>(slot);

        auto quant_slice = [&](std::uint32_t r_off, std::uint32_t r_cnt) {
            tp2_quantize_bf16_to_fp8_wire_kernel<<<r_cnt, kWrThreads, 0, stream>>>(
                partial_in + static_cast<std::size_t>(r_off) * kWrHidden,
                tx_u8 + static_cast<std::size_t>(r_off) * row_b);
            check_comm_launch(cudaGetLastError(), "tp2_quantize_bf16_to_fp8_wire_kernel");
        };

        if (plan.count >= 2u) {
            quant_slice(0u, plan.rows[0]);
            tp2_signal_stripes_range_kernel<<<1, 32, 0, stream>>>(
                handle, slot, 0u, 1u, plan.bytes[0], plan.bytes[0], tr_base, kR2TrailerStride);
            check_comm_launch(cudaGetLastError(), "tp2_signal_fp8_s0");

            const std::uint32_t rem_off  = plan.row_off[1];
            const std::uint32_t rem_rows = static_cast<std::uint32_t>(T) - rem_off;
            quant_slice(rem_off, rem_rows);
            R2StripePlan tail_plan{};
            tail_plan.count = plan.count - 1u;
            for (std::uint32_t i = 0u; i < tail_plan.count; ++i) {
                tail_plan.row_off[i] = plan.row_off[i + 1u];
                tail_plan.rows[i]    = plan.rows[i + 1u];
                tail_plan.bytes[i]   = plan.bytes[i + 1u];
            }
            tp2_signal_r2_plan_kernel<<<1, 32, 0, stream>>>(
                handle, slot, tail_plan, tr_base + kR2TrailerStride, row_b);
            check_comm_launch(cudaGetLastError(), "tp2_signal_fp8_tail");
        } else {
            quant_slice(0u, static_cast<std::uint32_t>(T));
            tp2_signal_r2_plan_kernel<<<1, 32, 0, stream>>>(handle, slot, plan, tr_base, row_b);
            check_comm_launch(cudaGetLastError(), "tp2_signal_fp8_all");
        }

        if constexpr (!HasYLat) {
            launch_r2_stripe_consumers<DoRead1, DoRead2, true>(
                stream, handle, slot, plan, tr_base, X, write_spec, r1, r2);
        }
    } else if (!HasYLat && direct_tx && slot >= kSmallSlots &&
               slot < kSmallSlots + kLargeArSlots && T >= 512) {
        // R2: 14-stripe minimax-optimal row-pipelined BF16 AllReduce + streaming WideRes (0.0000 KL).
        const R2StripePlan plan =
            make_r2_stripe_plan(static_cast<std::uint32_t>(T), DoRead2, PrefillArWireMode::Bf16);
        const std::uint32_t tr_base = r2_geom_trailer_base(slot);
        tp2_signal_r2_plan_kernel<<<1, 32, 0, stream>>>(
            handle, slot, plan, tr_base, wire_row_bytes(PrefillArWireMode::Bf16));
        check_comm_launch(cudaGetLastError(), "tp2_signal_r2_plan_kernel");
        if constexpr (!HasYLat) {
            launch_r2_stripe_consumers<DoRead1, DoRead2, false>(
                stream, handle, slot, plan, tr_base, X, write_spec, r1, r2);
        }
    } else {
        if (!direct_tx) {
            const int copy_grid = bulk_grid_size((total_elems + 7u) >> 3);
            tp2_copy_bf16_to_tx_kernel<<<copy_grid, kBulkThreads, 0, stream>>>(
                partial_in, tx, total_elems);
        }
        tp2_signal_and_wait_kernel<<<1, 1, 0, stream>>>(
            handle, slot, static_cast<std::uint32_t>(bytes));
        if (T >= 512) {
            check_comm_launch(
                kernels::pdl_launch(
                    tp2_wide_res_reduce_kernel<true, DoRead1, DoRead2, HasYLat, 0, true, false>,
                    dim3(static_cast<unsigned int>(T)), dim3(kWrThreads), 0, stream,
                    tx, rx, X, T, write_spec, r1, r2, y_lat_out,
                    static_cast<const std::uint64_t*>(nullptr),
                    static_cast<const std::uint64_t*>(nullptr),
                    static_cast<DeviceSeqState*>(nullptr), 0u, 0u, y_lat_norm_w, handle.world_size,
                    handle.rank),
                "tp2_wide_res_reduce_kernel(bulk_stream)");
        } else {
            check_comm_launch(
                kernels::pdl_launch(
                    tp2_wide_res_reduce_kernel<true, DoRead1, DoRead2, HasYLat, 0, false, false>,
                    dim3(static_cast<unsigned int>(T)), dim3(kWrThreads), 0, stream,
                    tx, rx, X, T, write_spec, r1, r2, y_lat_out,
                    static_cast<const std::uint64_t*>(nullptr),
                    static_cast<const std::uint64_t*>(nullptr),
                    static_cast<DeviceSeqState*>(nullptr), 0u, 0u, y_lat_norm_w, handle.world_size,
                    handle.rank),
                "tp2_wide_res_reduce_kernel(bulk)");
        }
    }
}

// MTP uses the WideRes row and packed latent layout. The attention and
// shortcut norms share the sum of squares of one BF16 residual.
static_assert(kWrHidden == dims::kHidden && kWrLatent == dims::kExpertLatent);

struct MtpNormParams {
    __nv_bfloat16* residual;
    const float* norm_w;
    __nv_bfloat16* out;
    const float* norm_w2;
    __nv_bfloat16* out2;
    __nv_bfloat16* y_lat;
    const float* y_lat_norm_w = nullptr;
    int tp_size               = 2;
    int tp_rank               = 0;
    const uint4* tx           = nullptr;
    const uint4* rx           = nullptr;
};

enum class MtpOp { Linear, LinearShortcut, Attention, Moe };

template <MtpOp Op, bool FuseWait>
__global__ __launch_bounds__(kWrThreads) void tp2_mtp_norm_kernel(
    DeviceCommHandle handle, std::uint32_t slot, std::uint32_t bytes, MtpNormParams p) {
    constexpr bool add         = Op == MtpOp::Attention || Op == MtpOp::Moe;
    const int tid              = static_cast<int>(threadIdx.x);
    const int lane             = tid & 31;
    const int warp             = tid >> 5;
    const int col              = tid * 8;
    const std::size_t t        = blockIdx.x;
    const std::size_t m        = t * kWrVecsPerRow + tid;
    const std::size_t y        = t * kWrLatVecsPerRow + tid;
    const std::size_t packed_y = gridDim.x * kWrVecsPerRow + y;

    kernels::pdl_wait();
    p.tx         = kernels::pdl_coherent(p.tx);
    p.rx         = kernels::pdl_coherent(p.rx);
    p.residual   = kernels::pdl_coherent(p.residual);
    handle.d_seq = kernels::pdl_coherent(handle.d_seq);

    bool is_leader    = false;
    std::uint64_t tag = 0;
    if constexpr (FuseWait) {
        if (tid == 0 && blockIdx.x == 0) {
            if (gridDim.x == 1u) {
                tag       = publish_collective<false, true, true>(handle, slot, bytes);
                is_leader = true;
            } else {
                is_leader = grid_sync_try_publish_b0<true>(handle, slot, bytes, tag);
            }
        }
    }
    kernels::pdl_trigger();

    const uint4 local = ld_cs_u4(p.tx + m);
    uint4 local_y{}, prev{};
    if constexpr (Op == MtpOp::Attention) {
        if (tid < kWrLatVecsPerRow) local_y = ld_cs_u4(p.tx + packed_y);
    }
    if constexpr (add) prev = ld_ca_u4(p.residual + t * kWrHidden + col);
    float w[8];
    wr_load_norm_w_nc(p.norm_w, col, w);

    SmallSlotRxPlan rxp{};
    std::uint64_t wait_ns = 0ull;
    if constexpr (FuseWait) {
        rxp = resolve_small_slot_rx_plan<true>(handle, slot, p.rx, bytes);
        if (tid == 0) {
            if (gridDim.x > 1u) {
                tag = grid_sync_resolve_and_reset<true>(handle, slot, bytes, is_leader, tag);
                GridSyncLine* sync          = grid_sync_line(handle.d_seq);
                constexpr std::size_t kRowB = kWrHidden * sizeof(__nv_bfloat16);
                const std::size_t row_beg   = t * kRowB;
                const std::size_t row_end   = row_beg + kRowB;
                const bool need_a           = !rxp.use_dual || (row_beg < rxp.rail_a_bytes);
                const bool need_b =
                    rxp.use_dual && ((Op == MtpOp::Attention) || (row_end > rxp.rail_a_bytes));
                if (need_a) {
                    wait_ns += wait_trailer_coop_ret(handle.d_seq, rxp.tr_a, &sync->rail_a_tag, tag,
                                                     blockIdx.x == 0);
                }
                if (need_b) {
                    wait_ns += wait_trailer_coop_ret(handle.d_seq, rxp.tr_b, &sync->rail_b_tag, tag,
                                                     blockIdx.x == gridDim.x - 1u);
                }
            } else {
                wait_ns = wait_for_trailer_ns_ret<true, true>(handle.d_seq, rxp.tr_a, tag,
                                                              kDefaultTrailerSleepNs);
                if (rxp.tr_b != nullptr) {
                    wait_ns += wait_for_trailer_ns_ret<true, true>(handle.d_seq, rxp.tr_b, tag,
                                                                   kDefaultTrailerSleepNs);
                }
            }
        }
        __syncthreads();
    } else {
        (void)is_leader;
        (void)tag;
        rxp.rx_a_base    = reinterpret_cast<const std::uint8_t*>(p.rx);
        rxp.rx_b_base    = rxp.rx_a_base;
        rxp.rail_a_bytes = ~std::size_t{0};
    }

    auto rx_ptr_at = [&](std::size_t byte_off) -> const void* {
        return (byte_off < rxp.rail_a_bytes) ? (rxp.rx_a_base + byte_off)
                                             : (rxp.rx_b_base + (byte_off - rxp.rail_a_bytes));
    };
    const uint4 peer_m = FuseWait ? ld_rx_u4(rx_ptr_at(m * 16u)) : ld_cv_u4(p.rx + m);
    const uint4 update = wr_add_u4_bf16(local, peer_m);
    __shared__ float smem_lat[Op == MtpOp::Attention ? 3 : 1];
    if constexpr (Op == MtpOp::Attention) {
        if (tid < kWrLatVecsPerRow) {
            const uint4 peer_y =
                FuseWait ? ld_rx_u4(rx_ptr_at(packed_y * 16u)) : ld_cv_u4(p.rx + packed_y);
            wr_store_y_lat_maybe_norm(wr_add_u4_bf16(local_y, peer_y), p.y_lat, p.y_lat_norm_w, t,
                                      lane, warp, col, p.tp_size, p.tp_rank, smem_lat);
        }
    } else {
        (void)smem_lat;
    }

    float v[8];
    wr_unpack_u4_to_f32(update, v);
    float sq = 0.0f;
    if constexpr (add) {
        // mtp_add_rms_norm rounds twice: once at the collective boundary,
        // then again after adding the update to the old residual in FP32.
        float r[8];
        wr_unpack_u4_to_f32(prev, r);
        alignas(16) __nv_bfloat16 rb[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            rb[i] = __float2bfloat16_rn(r[i] + v[i]);
            v[i]  = __bfloat162float(rb[i]);
            sq += v[i] * v[i];
        }
        reinterpret_cast<uint4*>(p.residual)[m] = *reinterpret_cast<const uint4*>(rb);
    } else {
        reinterpret_cast<uint4*>(p.residual)[m] = update;
        // Plain mtp_rms_norm accumulates pairs, unlike the add kernel.
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            sq += v[i] * v[i] + v[i + 1] * v[i + 1];
        }
    }

    // Same two XOR butterflies and zero padding as mtp.cu::block_sum_12.
    __shared__ float sums[kWrWarps];
    sq = warp_sum_f32(sq);
    if (lane == 0) sums[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        const float total = warp_sum_f32(lane < kWrWarps ? sums[lane] : 0.0f);
        if (lane == 0) sums[0] = total;
    }
    __syncthreads();
    const float total_sq = sums[0];
    wr_store_norm_out(v, total_sq, dims::kRmsEps, w, p.out + t * kWrHidden, nullptr, nullptr,
                      col, lane);
    if constexpr (Op == MtpOp::LinearShortcut) {
        wr_load_norm_w_nc(p.norm_w2, col, w);
        wr_store_norm_out(v, total_sq, dims::kRmsEps, w, p.out2 + t * kWrHidden, nullptr, nullptr,
                          col, lane);
    }
    if constexpr (FuseWait) {
        if (tid == 0 && blockIdx.x == 0 && wait_ns != 0ull) {
            record_wait_stats_gpu(handle.d_seq, wait_ns);
        }
    }
}

bool ranges_overlap(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) {
    if (!a || !b) return false;
    const auto x = reinterpret_cast<std::uintptr_t>(a);
    const auto y = reinterpret_cast<std::uintptr_t>(b);
    return x >= y ? x - y < b_bytes : y - x < a_bytes;
}

template <MtpOp Op>
void dispatch_mtp_norm(cudaStream_t stream, const DeviceCommHandle& handle, std::uint32_t slot,
                       const __nv_bfloat16* partial_in, std::int32_t T, MtpNormParams p) {
    if (T <= 0) return;
    if (handle.world_size != 2 || !partial_in || !p.residual || !p.norm_w || !p.out ||
        (p.norm_w2 == nullptr) != (p.out2 == nullptr)) {
        throw std::invalid_argument("MTP AllReduce requires TP=2 and complete norm inputs/outputs");
    }
    if (!is_16b_aligned_host(p.residual) || !is_16b_aligned_host(p.norm_w) ||
        !is_16b_aligned_host(p.out) || !is_16b_aligned_host(p.norm_w2) ||
        !is_16b_aligned_host(p.out2) || !is_16b_aligned_host(p.y_lat) ||
        !is_16b_aligned_host(p.y_lat_norm_w)) {
        throw std::invalid_argument("MTP AllReduce weights and outputs must be 16-byte aligned");
    }

    const auto rows = static_cast<std::size_t>(T);
    const auto hidden_bytes = collective_bytes(rows, kWrHidden * sizeof(__nv_bfloat16));
    const auto latent_bytes = collective_bytes(rows, kWrLatent * sizeof(__nv_bfloat16));
    const auto bytes = hidden_bytes + (Op == MtpOp::Attention ? latent_bytes : 0u);
    validate_launch(handle, slot, bytes, p.residual);
    auto* tx               = handle.tx_buf_as<__nv_bfloat16>(slot);
    p.tx                   = reinterpret_cast<const uint4*>(tx);
    p.rx                   = handle.rx_buf_as<const uint4>(slot);
    p.tp_size              = handle.world_size;
    p.tp_rank              = handle.rank;
    const bool direct_tx   = partial_in == tx;
    const auto* extra      = p.out2 ? p.out2 : p.y_lat;
    const auto extra_bytes = p.out2 ? hidden_bytes
                                    : (p.y_lat_norm_w
                                           ? (latent_bytes / static_cast<std::size_t>(handle.world_size))
                                           : latent_bytes);
    auto overlaps_slot = [&](const void* ptr, std::size_t len) {
        return ranges_overlap(ptr, len, p.tx, slot_capacity(slot)) ||
               ranges_overlap(ptr, len, p.rx, slot_capacity(slot));
    };
    // The peer can write RX before our copy-in finishes.
    if ((!direct_tx && overlaps_slot(partial_in, bytes)) ||
        overlaps_slot(p.residual, hidden_bytes) || overlaps_slot(p.out, hidden_bytes) ||
        overlaps_slot(extra, extra_bytes) ||
        ranges_overlap(p.residual, hidden_bytes, p.out, hidden_bytes) ||
        ranges_overlap(p.residual, hidden_bytes, extra, extra_bytes) ||
        ranges_overlap(p.out, hidden_bytes, extra, extra_bytes)) {
        throw std::invalid_argument("MTP AllReduce: overlapping buffers");
    }

    const auto size = static_cast<std::uint32_t>(bytes);
    const auto grid = static_cast<unsigned>(T);
    if (T <= kWrLowLatencyMaxT && bytes <= kSmallSlotBytes) {
        if (!direct_tx) {
            const auto elems = bytes / sizeof(__nv_bfloat16);
            tp2_copy_bf16_to_tx_kernel<<<bulk_grid_size(elems / 8), kBulkThreads, 0, stream>>>(
                partial_in, tx, elems);
            check_comm_launch(cudaGetLastError(), "tp2_copy_bf16_to_tx_kernel");
        }
        check_comm_launch(
            kernels::pdl_launch(tp2_mtp_norm_kernel<Op, true>, dim3(grid), dim3(kWrThreads), 0,
                                stream, handle, slot, size, p),
            "tp2_mtp_norm_kernel(lowlat)");
    } else {
        if (!direct_tx) {
            const auto elems = bytes / sizeof(__nv_bfloat16);
            tp2_copy_bf16_to_tx_kernel<<<bulk_grid_size(elems / 8), kBulkThreads, 0, stream>>>(
                partial_in, tx, elems);
        }
        tp2_signal_and_wait_kernel<<<1, 1, 0, stream>>>(handle, slot, size);
        check_comm_launch(
            kernels::pdl_launch(tp2_mtp_norm_kernel<Op, false>, dim3(grid), dim3(kWrThreads), 0,
                                stream, handle, slot, size, p),
            "tp2_mtp_norm_kernel(bulk)");
    }
}

} // namespace

void launch_tp2_allreduce_mtp_rms_norm(cudaStream_t stream, const DeviceCommHandle& handle,
                                       std::uint32_t slot, const __nv_bfloat16* partial_in,
                                       __nv_bfloat16* residual, std::int32_t T,
                                       const float* norm_w1, __nv_bfloat16* out1,
                                       const float* norm_w2, __nv_bfloat16* out2) {
    const MtpNormParams p{residual, norm_w1, out1, norm_w2, out2, nullptr};
    if (norm_w2) {
        dispatch_mtp_norm<MtpOp::LinearShortcut>(stream, handle, slot, partial_in, T, p);
    } else {
        dispatch_mtp_norm<MtpOp::Linear>(stream, handle, slot, partial_in, T, p);
    }
}

void launch_tp2_allreduce_mtp_add_rms_norm(cudaStream_t stream, const DeviceCommHandle& handle,
                                           std::uint32_t slot, const __nv_bfloat16* partial_in,
                                           __nv_bfloat16* residual, std::int32_t T,
                                           const float* norm_w, __nv_bfloat16* out,
                                           __nv_bfloat16* y_lat_out, const float* y_lat_norm_w) {
    if (y_lat_norm_w != nullptr && y_lat_out == nullptr) {
        throw std::invalid_argument(
            "launch_tp2_allreduce_mtp_add_rms_norm: y_lat_norm_w requires non-null y_lat_out");
    }
    const MtpNormParams p{residual, norm_w, out, nullptr, nullptr, y_lat_out, y_lat_norm_w};
    if (y_lat_out) {
        dispatch_mtp_norm<MtpOp::Attention>(stream, handle, slot, partial_in, T, p);
    } else {
        dispatch_mtp_norm<MtpOp::Moe>(stream, handle, slot, partial_in, T, p);
    }
}

void launch_tp2_allreduce_bf16(cudaStream_t stream,
                               const DeviceCommHandle& handle,
                               std::uint32_t slot,
                               const __nv_bfloat16* partial_in,
                               __nv_bfloat16* reduced_out,
                               std::size_t num_elems) {
    if (num_elems == 0) { return; }

    if (handle.world_size <= 1) {
        if (partial_in != reduced_out) {
            const cudaError_t err = cudaMemcpyAsync(reduced_out, partial_in,
                                                    collective_bytes(num_elems, sizeof(__nv_bfloat16)),
                                                    cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("cudaMemcpyAsync failed: ") +
                                         cudaGetErrorString(err));
            }
        }
        return;
    }

    const std::size_t bytes = collective_bytes(num_elems, sizeof(__nv_bfloat16));
    validate_launch(handle, slot, bytes, reduced_out);

    const bool direct_tx = (static_cast<const void*>(partial_in) == handle.tx_buf(slot));

    if (bytes <= kFusedSingleCtaMaxBytes) {
        tp2_allreduce_bf16_fused_cta_kernel<<<1, kFusedThreads, 0, stream>>>(
            handle, slot, partial_in, reduced_out, num_elems, direct_tx);
    } else {
        auto* tx = handle.tx_buf_as<__nv_bfloat16>(slot);
        auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot);

        const int grid = bulk_grid_size((num_elems + 7) >> 3);
        if (!direct_tx) {
            tp2_copy_bf16_to_tx_kernel<<<grid, kBulkThreads, 0, stream>>>(partial_in, tx,
                                                                          num_elems);
        }
        tp2_signal_and_wait_kernel<<<1, 1, 0, stream>>>(
            handle, slot, static_cast<std::uint32_t>(bytes));
        tp2_reduce_bf16_kernel<<<grid, kBulkThreads, 0, stream>>>(tx, rx, reduced_out, num_elems);
    }
}

void launch_tp2_allreduce_bf16_add_scale(cudaStream_t stream,
                                         const DeviceCommHandle& handle,
                                         std::uint32_t slot,
                                         const __nv_bfloat16* partial_in,
                                         const __nv_bfloat16* residual_in,
                                         __nv_bfloat16* reduced_out,
                                         float scale,
                                         std::size_t num_elems) {
    if (num_elems == 0) { return; }

    if (handle.world_size <= 1) {
        const int grid = bulk_grid_size(num_elems);
        tp1_bf16_add_scale_kernel<<<grid, kBulkThreads, 0, stream>>>(
            partial_in, residual_in, reduced_out, scale, num_elems);
        return;
    }

    const std::size_t bytes = collective_bytes(num_elems, sizeof(__nv_bfloat16));
    validate_launch(handle, slot, bytes, reduced_out);

    const bool direct_tx = (static_cast<const void*>(partial_in) == handle.tx_buf(slot));

    if (bytes <= kFusedSingleCtaMaxBytes) {
        tp2_allreduce_bf16_add_scale_fused_cta_kernel<<<1, kFusedThreads, 0, stream>>>(
            handle, slot, partial_in, residual_in, reduced_out, scale, num_elems, direct_tx);
    } else {
        auto* tx = handle.tx_buf_as<__nv_bfloat16>(slot);
        auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot);

        const int grid = bulk_grid_size((num_elems + 7) >> 3);
        if (!direct_tx) {
            tp2_copy_bf16_to_tx_kernel<<<grid, kBulkThreads, 0, stream>>>(partial_in, tx,
                                                                          num_elems);
        }
        tp2_signal_and_wait_kernel<<<1, 1, 0, stream>>>(
            handle, slot, static_cast<std::uint32_t>(bytes));
        tp2_reduce_bf16_add_scale_kernel<<<grid, kBulkThreads, 0, stream>>>(
            tx, rx, residual_in, reduced_out, scale, num_elems);
    }
}

void launch_tp2_exchange_bytes(cudaStream_t stream,
                               const DeviceCommHandle& handle,
                               std::uint32_t slot,
                               const void* local,
                               void* peer,
                               std::size_t bytes) {
    if (bytes == 0 || handle.world_size <= 1) return;
    if (!local || !peer || (bytes | reinterpret_cast<std::uintptr_t>(local) |
                           reinterpret_cast<std::uintptr_t>(peer)) % sizeof(std::uint64_t)) {
        throw std::invalid_argument("TP=2 exchange requires 8-byte aligned buffers and size");
    }
    validate_launch(handle, slot, bytes, peer);
    const auto count     = bytes / sizeof(std::uint64_t);
    const auto* src      = static_cast<const std::uint64_t*>(local);
    auto* dst            = static_cast<std::uint64_t*>(peer);
    const bool direct_tx = local == handle.tx_buf(slot);
    const bool direct_rx = peer == handle.rx_buf(slot);

    if (bytes <= kFusedSingleCtaMaxBytes) {
        check_comm_launch(
            kernels::pdl_launch(tp2_exchange_fused_cta_kernel, dim3(1), dim3(kBulkThreads), 0,
                                stream, handle, slot, src, dst, count, direct_tx, direct_rx),
            "tp2_exchange_fused_cta_kernel");
    } else {
        auto* tx       = handle.tx_buf_as<std::uint64_t>(slot);
        auto* rx       = handle.rx_buf_as<const std::uint64_t>(slot);
        const int grid = bulk_grid_size(count);
        if (!direct_tx) {
            check_comm_launch(
                kernels::pdl_launch(tp2_copy_u64_to_tx_kernel, dim3(grid), dim3(kBulkThreads), 0,
                                    stream, src, tx, count),
                "tp2_copy_u64_to_tx_kernel");
        }
        tp2_signal_and_wait_kernel<<<1, 1, 0, stream>>>(
            handle, slot, static_cast<std::uint32_t>(bytes));
        if (!direct_rx) {
            check_comm_launch(
                kernels::pdl_launch(tp2_copy_rx_u64_cv_kernel, dim3(grid), dim3(kBulkThreads), 0,
                                    stream, rx, dst, count),
                "tp2_copy_rx_u64_cv_kernel");
        }
    }
}

void launch_tp2_exchange_publish(cudaStream_t stream,
                                 const DeviceCommHandle& handle,
                                 std::uint32_t slot,
                                 const void* local,
                                 std::size_t bytes) {
    if (bytes == 0 || handle.world_size <= 1) return;
    if (!local || (bytes | reinterpret_cast<std::uintptr_t>(local)) % sizeof(std::uint64_t)) {
        throw std::invalid_argument(
            "TP=2 exchange publish requires 8-byte aligned local buffer and size");
    }
    validate_launch(handle, slot, bytes, nullptr);
    const auto count     = bytes / sizeof(std::uint64_t);
    const auto* src      = static_cast<const std::uint64_t*>(local);
    const bool direct_tx = (local == handle.tx_buf(slot));
    if (!direct_tx) {
        auto* tx       = handle.tx_buf_as<std::uint64_t>(slot);
        const int grid = bulk_grid_size(count);
        check_comm_launch(
            kernels::pdl_launch(tp2_copy_u64_to_tx_kernel, dim3(grid), dim3(kBulkThreads), 0,
                                stream, src, tx, count),
            "tp2_copy_u64_to_tx_kernel(publish)");
    }
    check_comm_launch(
        kernels::pdl_launch(tp2_publish_gr_kernel<false>, dim3(1), dim3(1), 0, stream, handle, slot,
                            static_cast<std::uint32_t>(bytes)),
        "tp2_publish_gr_kernel(exchange)");
}

void launch_tp2_exchange_wait(cudaStream_t stream,
                              const DeviceCommHandle& handle,
                              std::uint32_t slot,
                              void* peer,
                              std::size_t bytes) {
    if (bytes == 0 || handle.world_size <= 1) return;
    if (!peer || (bytes | reinterpret_cast<std::uintptr_t>(peer)) % sizeof(std::uint64_t)) {
        throw std::invalid_argument(
            "TP=2 exchange wait requires 8-byte aligned peer buffer and size");
    }
    validate_launch(handle, slot, bytes, peer);
    check_comm_launch(
        kernels::pdl_launch(tp2_wait_slot_kernel, dim3(1), dim3(1), 0, stream, handle, slot,
                            static_cast<std::uint32_t>(bytes)),
        "tp2_wait_slot_kernel(exchange)");
    const bool direct_rx = (peer == handle.rx_buf(slot));
    if (!direct_rx) {
        const auto count = bytes / sizeof(std::uint64_t);
        auto* rx         = handle.rx_buf_as<const std::uint64_t>(slot);
        auto* dst        = static_cast<std::uint64_t*>(peer);
        const int grid   = bulk_grid_size(count);
        check_comm_launch(
            kernels::pdl_launch(tp2_copy_rx_u64_cv_kernel, dim3(grid), dim3(kBulkThreads), 0,
                                stream, rx, dst, count),
            "tp2_copy_rx_u64_cv_kernel(wait)");
    }
}

void launch_tp2_allreduce_gr_write(cudaStream_t stream,
                                   const DeviceCommHandle& handle,
                                   std::uint32_t slot,
                                   const __nv_bfloat16* partial_in,
                                   const float* inj,
                                   float* X,
                                   std::int32_t T) {
    if (T <= 0) { return; }

    const std::size_t num_elems = static_cast<std::size_t>(T) * kGrHidden;
    if (handle.world_size <= 1) {
        const int grid = bulk_grid_size(num_elems);
        tp1_bf16_gr_write_kernel<<<grid, kBulkThreads, 0, stream>>>(partial_in, inj, X, T);
        return;
    }

    const std::size_t bytes = collective_bytes(num_elems, sizeof(__nv_bfloat16));
    validate_launch(handle, slot, bytes, X);

    const bool direct_tx = (static_cast<const void*>(partial_in) == handle.tx_buf(slot));

    auto* tx = handle.tx_buf_as<__nv_bfloat16>(slot);
    auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot);
    if (direct_tx && bytes <= kFusedSingleCtaMaxBytes) {
        constexpr int threads = 64;
        static_assert(kGrVecsPerRow % threads == 0);
        const int grid = T * (kGrVecsPerRow / threads);
        const auto size = static_cast<std::uint32_t>(bytes);
        const auto split = compute_dual_rail_split(size, handle.dual_rail_threshold_bytes,
                                                   handle.dual_rail_active != 0u);
        tp2_publish_gr_kernel<false><<<1, 1, 0, stream>>>(handle, slot, size);
        tp2_decode_gr_kernel<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(tx), reinterpret_cast<const uint4*>(rx), inj, X,
            &handle.d_rx_trailer_a[slot].seq,
            split.use_dual_rail ? &handle.d_rx_trailer_b[slot].seq : nullptr, handle.d_seq, size);
    } else {
        const int grid = bulk_grid_size(static_cast<std::size_t>(T) * kGrVecsPerRow);
        if (!direct_tx) {
            tp2_copy_bf16_to_tx_kernel<<<grid, kBulkThreads, 0, stream>>>(partial_in, tx,
                                                                          num_elems);
        }
        tp2_signal_and_wait_kernel<<<1, 1, 0, stream>>>(
            handle, slot, static_cast<std::uint32_t>(bytes));
        tp2_reduce_gr_write_kernel<<<grid, kBulkThreads, 0, stream>>>(tx, rx, inj, X, T);
    }
}

void launch_tp2_allreduce_gr_write_norm(cudaStream_t stream,
                                        const DeviceCommHandle& handle,
                                        std::uint32_t slot,
                                        const __nv_bfloat16* partial_in,
                                        const float* inj,
                                        float* X,
                                        std::int32_t T,
                                        const GrNormNextParams& next_norm) {
    if (T <= 0) { return; }

    if (partial_in == nullptr || inj == nullptr || X == nullptr ||
        next_norm.hc_norm == nullptr || next_norm.Xn == nullptr ||
        (next_norm.inject != nullptr && next_norm.inj_out == nullptr)) {
        throw std::invalid_argument("launch_tp2_allreduce_gr_write_norm: null pointer");
    }
    if (!is_16b_aligned_host(inj) || !is_16b_aligned_host(X) ||
        !is_16b_aligned_host(next_norm.hc_norm) || !is_16b_aligned_host(next_norm.Xn) ||
        (next_norm.inject != nullptr &&
         (!is_16b_aligned_host(next_norm.inject) || !is_16b_aligned_host(next_norm.inj_out)))) {
        throw std::invalid_argument(
            "launch_tp2_allreduce_gr_write_norm: pointers must be 16-byte aligned");
    }

    const bool has_inject = (next_norm.inject != nullptr);

    if (handle.world_size <= 1) {
        if (has_inject) {
            tp2_sum_gr_write_norm_kernel<true, false, false, false>
                <<<static_cast<unsigned>(T), kBulkThreads, 0, stream>>>(
                    partial_in, nullptr, inj, X, next_norm.hc_norm, next_norm.inject, next_norm.Xn,
                    next_norm.inj_out, nullptr, nullptr, T);
        } else {
            tp2_sum_gr_write_norm_kernel<false, false, false, false>
                <<<static_cast<unsigned>(T), kBulkThreads, 0, stream>>>(
                    partial_in, nullptr, inj, X, next_norm.hc_norm, nullptr, next_norm.Xn, nullptr,
                    nullptr, nullptr, T);
        }
        return;
    }

    const std::size_t num_elems = static_cast<std::size_t>(T) * kGrHidden;
    const std::size_t bytes     = num_elems * sizeof(__nv_bfloat16);
    validate_launch(handle, slot, bytes, X);
    if (static_cast<const void*>(next_norm.Xn) == handle.tx_buf(slot)) {
        throw std::invalid_argument(
            "launch_tp2_allreduce_gr_write_norm: Xn must not alias handle.tx_buf(slot)");
    }

    const bool direct_tx = (static_cast<const void*>(partial_in) == handle.tx_buf(slot));
    auto* tx             = handle.tx_buf_as<__nv_bfloat16>(slot);
    auto* rx             = handle.rx_buf_as<const __nv_bfloat16>(slot);

    if (!direct_tx) {
        const int grid = bulk_grid_size(static_cast<std::size_t>(T) * kGrVecsPerRow);
        tp2_copy_bf16_to_tx_kernel<<<grid, kBulkThreads, 0, stream>>>(partial_in, tx, num_elems);
    }
    tp2_signal_and_wait_kernel<<<1, 32, 0, stream>>>(
        handle, slot, static_cast<std::uint32_t>(bytes));
    if (has_inject) {
        tp2_sum_gr_write_norm_kernel<true, true, false, false>
            <<<static_cast<unsigned>(T), kBulkThreads, 0, stream>>>(
                tx, rx, inj, X, next_norm.hc_norm, next_norm.inject, next_norm.Xn,
                next_norm.inj_out, nullptr, nullptr, T);
    } else {
        tp2_sum_gr_write_norm_kernel<false, true, false, false>
            <<<static_cast<unsigned>(T), kBulkThreads, 0, stream>>>(
                tx, rx, inj, X, next_norm.hc_norm, nullptr, next_norm.Xn, nullptr,
                nullptr, nullptr, T);
    }
}

void launch_tp2_signal_stripes(cudaStream_t stream,
                               const DeviceCommHandle& handle,
                               std::uint32_t slot,
                               std::uint32_t num_stripes,
                               std::uint32_t stripe_bytes,
                               std::uint32_t trailer_slot_base) {
    if (handle.world_size <= 1) { return; }
    if (handle.d_slab_base == nullptr) {
        throw std::logic_error("launch_tp2_signal_stripes: DeviceCommHandle is uninitialized");
    }
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("launch_tp2_signal_stripes: invalid slot " + std::to_string(slot));
    }
    if (num_stripes < 1u || num_stripes > 16u) {
        throw std::invalid_argument("launch_tp2_signal_stripes: num_stripes must be in [1, 16]");
    }
    if (stripe_bytes == 0u) {
        throw std::invalid_argument("launch_tp2_signal_stripes: stripe_bytes must be > 0");
    }
    if (trailer_slot_base > kSmallSlots || num_stripes > kSmallSlots - trailer_slot_base) {
        throw std::out_of_range(
            "launch_tp2_signal_stripes: trailer_slot_base + num_stripes exceeds kSmallSlots");
    }
    if (static_cast<std::size_t>(num_stripes) * static_cast<std::size_t>(stripe_bytes) >
        slot_capacity(slot)) {
        throw std::invalid_argument(
            "launch_tp2_signal_stripes: total stripe bytes exceed slot capacity");
    }

    tp2_signal_stripes_kernel<<<1, 32, 0, stream>>>(
        handle, slot, num_stripes, stripe_bytes, trailer_slot_base);
}

void launch_tp2_signal_stripes_range(cudaStream_t stream,
                                     const DeviceCommHandle& handle,
                                     std::uint32_t slot,
                                     std::uint32_t base_byte_offset,
                                     std::uint32_t num_stripes,
                                     std::uint32_t stripe_bytes,
                                     std::uint32_t last_stripe_bytes,
                                     std::uint32_t trailer_slot_base) {
    if (handle.world_size <= 1) { return; }
    if (handle.d_slab_base == nullptr) {
        throw std::logic_error("launch_tp2_signal_stripes_range: DeviceCommHandle is uninitialized");
    }
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("launch_tp2_signal_stripes_range: invalid slot " +
                                std::to_string(slot));
    }
    if (num_stripes < 1u || num_stripes > 16u) {
        throw std::invalid_argument(
            "launch_tp2_signal_stripes_range: num_stripes must be in [1, 16]");
    }
    if (stripe_bytes == 0u || last_stripe_bytes == 0u) {
        throw std::invalid_argument("launch_tp2_signal_stripes_range: stripe_bytes must be > 0");
    }
    if (trailer_slot_base > kSmallSlots || num_stripes > kSmallSlots - trailer_slot_base) {
        throw std::out_of_range(
            "launch_tp2_signal_stripes_range: trailer_slot_base + num_stripes exceeds kSmallSlots");
    }
    const std::size_t total_bytes =
        static_cast<std::size_t>(num_stripes - 1u) * static_cast<std::size_t>(stripe_bytes) +
        static_cast<std::size_t>(last_stripe_bytes);
    if (static_cast<std::size_t>(base_byte_offset) + total_bytes > slot_capacity(slot)) {
        throw std::invalid_argument(
            "launch_tp2_signal_stripes_range: stripe range exceeds slot capacity");
    }

    tp2_signal_stripes_range_kernel<<<1, 32, 0, stream>>>(
        handle, slot, base_byte_offset, num_stripes, stripe_bytes, last_stripe_bytes,
        trailer_slot_base);
}

void launch_tp2_wait_stripe(cudaStream_t stream,
                            const DeviceCommHandle& handle,
                            std::uint32_t trailer_slot,
                            std::uint32_t seq_back_offset,
                            std::uint32_t stripe_bytes) {
    if (handle.world_size <= 1) { return; }
    if (handle.d_slab_base == nullptr) {
        throw std::logic_error("launch_tp2_wait_stripe: DeviceCommHandle is uninitialized");
    }
    if (!is_valid_slot(trailer_slot)) {
        throw std::out_of_range("launch_tp2_wait_stripe: invalid trailer_slot " +
                                std::to_string(trailer_slot));
    }
    if (stripe_bytes == 0u) {
        throw std::invalid_argument("launch_tp2_wait_stripe: stripe_bytes must be > 0");
    }

    tp2_wait_stripe_kernel<<<1, 32, 0, stream>>>(
        handle, trailer_slot, seq_back_offset, stripe_bytes);
}

void launch_tp2_receive_mix(cudaStream_t stream, const DeviceCommHandle& handle,
                            std::uint32_t slot, std::uint32_t byte_offset,
                            const StripeWaitParams& wait) {
    if (handle.world_size <= 1) return;
    if (!is_valid_slot(slot) || (byte_offset | wait.stripe_bytes) % sizeof(std::uint64_t) != 0 ||
        std::size_t(byte_offset) + wait.stripe_bytes > slot_capacity(slot)) {
        throw std::invalid_argument("launch_tp2_receive_mix: invalid transfer range");
    }
    launch_tp2_wait_stripe(stream, handle, wait.trailer_slot, wait.seq_back_offset,
                           wait.stripe_bytes);
    const auto off   = byte_offset / sizeof(std::uint64_t);
    const auto count = wait.stripe_bytes / sizeof(std::uint64_t);
    const auto* rx   = handle.rx_buf_as<const std::uint64_t>(slot);
    auto* tx         = handle.tx_buf_as<std::uint64_t>(slot);
    tp2_copy_rx_u64_cv_kernel<<<bulk_grid_size(count), kBulkThreads, 0, stream>>>(rx + off, tx + off, count);
}

void launch_tp2_sum_gr_write_norm_stripe(cudaStream_t stream,
                                         const DeviceCommHandle& handle,
                                         std::uint32_t slot,
                                         std::int32_t token_offset,
                                         std::int32_t T_stripe,
                                         const float* inj,
                                         float* X,
                                         const GrNormNextQuantParams& next_norm,
                                         bool stream_x,
                                         const StripeWaitParams* wait) {
    if (T_stripe <= 0) { return; }
    if (handle.world_size <= 1 || handle.d_slab_base == nullptr) {
        throw std::logic_error(
            "launch_tp2_sum_gr_write_norm_stripe requires initialized TP=2 DeviceCommHandle");
    }
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("launch_tp2_sum_gr_write_norm_stripe: invalid slot " +
                                std::to_string(slot));
    }
    if (token_offset < 0) {
        throw std::invalid_argument("launch_tp2_sum_gr_write_norm_stripe: negative token_offset");
    }

    const std::size_t end_bytes =
        (static_cast<std::size_t>(token_offset) + static_cast<std::size_t>(T_stripe)) *
        kGrHidden * sizeof(__nv_bfloat16);
    if (end_bytes > slot_capacity(slot)) {
        throw std::invalid_argument(
            "launch_tp2_sum_gr_write_norm_stripe: stripe range exceeds slot capacity");
    }

    const bool has_inject = (next_norm.inject != nullptr);
    const bool quant_a8   = (next_norm.Xn_q_codes != nullptr);
    if (inj == nullptr || X == nullptr || next_norm.hc_norm == nullptr ||
        next_norm.Xn == nullptr || (has_inject && next_norm.inj_out == nullptr) ||
        (quant_a8 && next_norm.Xn_q_scales == nullptr)) {
        throw std::invalid_argument("launch_tp2_sum_gr_write_norm_stripe: null pointer");
    }
    if (!is_16b_aligned_host(inj) || !is_16b_aligned_host(X) ||
        !is_16b_aligned_host(next_norm.hc_norm) || !is_16b_aligned_host(next_norm.Xn) ||
        (has_inject &&
         (!is_16b_aligned_host(next_norm.inject) || !is_16b_aligned_host(next_norm.inj_out)))) {
        throw std::invalid_argument(
            "launch_tp2_sum_gr_write_norm_stripe: pointers must be 16-byte aligned");
    }
    if (quant_a8 &&
        (((reinterpret_cast<std::uintptr_t>(next_norm.Xn_q_codes) & 7u) != 0u) ||
         ((reinterpret_cast<std::uintptr_t>(next_norm.Xn_q_scales) & 3u) != 0u))) {
        throw std::invalid_argument(
            "launch_tp2_sum_gr_write_norm_stripe: Xn_q_codes/Xn_q_scales misaligned");
    }
    if (static_cast<const void*>(X) == handle.tx_buf(slot) ||
        static_cast<const void*>(next_norm.Xn) == handle.tx_buf(slot)) {
        throw std::invalid_argument(
            "launch_tp2_sum_gr_write_norm_stripe: output buffer must not alias handle.tx_buf(slot)");
    }

    const std::uint64_t* wait_trailer_a = nullptr;
    const std::uint64_t* wait_trailer_b = nullptr;
    DeviceSeqState* wait_state          = nullptr;
    std::uint32_t wait_seq_back         = 0u;
    std::uint32_t wait_stripe_bytes     = 0u;
    if (wait != nullptr) {
        if (!is_valid_slot(wait->trailer_slot) || wait->stripe_bytes == 0u) {
            throw std::invalid_argument("launch_tp2_sum_gr_write_norm_stripe: invalid wait params");
        }
        const DualRailSplit split = compute_dual_rail_split(
            wait->stripe_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
        wait_trailer_a    = &handle.d_rx_trailer_a[wait->trailer_slot].seq;
        wait_trailer_b    =
            split.use_dual_rail ? &handle.d_rx_trailer_b[wait->trailer_slot].seq : nullptr;
        wait_state        = handle.d_seq;
        wait_seq_back     = wait->seq_back_offset;
        wait_stripe_bytes = wait->stripe_bytes;
    }

    const auto* tx = handle.tx_buf_as<const __nv_bfloat16>(slot) +
                     static_cast<std::size_t>(token_offset) * kGrHidden;
    const auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot) +
                     static_cast<std::size_t>(token_offset) * kGrHidden;

    if (has_inject) {
        if (quant_a8) {
            launch_sum_gr_write_norm_stripe_impl<true, true>(
                stream, tx, rx, inj, X, next_norm, T_stripe, stream_x, wait_trailer_a,
                wait_trailer_b, wait_state, wait_seq_back, wait_stripe_bytes);
        } else {
            launch_sum_gr_write_norm_stripe_impl<true, false>(
                stream, tx, rx, inj, X, next_norm, T_stripe, stream_x, wait_trailer_a,
                wait_trailer_b, wait_state, wait_seq_back, wait_stripe_bytes);
        }
    } else {
        if (quant_a8) {
            launch_sum_gr_write_norm_stripe_impl<false, true>(
                stream, tx, rx, inj, X, next_norm, T_stripe, stream_x, wait_trailer_a,
                wait_trailer_b, wait_state, wait_seq_back, wait_stripe_bytes);
        } else {
            launch_sum_gr_write_norm_stripe_impl<false, false>(
                stream, tx, rx, inj, X, next_norm, T_stripe, stream_x, wait_trailer_a,
                wait_trailer_b, wait_state, wait_seq_back, wait_stripe_bytes);
        }
    }
}

void launch_tp2_sum_gr_write_stripe(cudaStream_t stream,
                                    const DeviceCommHandle& handle,
                                    std::uint32_t slot,
                                    std::int32_t token_offset,
                                    std::int32_t T_stripe,
                                    const float* inj,
                                    float* X,
                                    const StripeWaitParams* wait) {
    if (T_stripe <= 0) { return; }
    if (handle.world_size <= 1 || handle.d_slab_base == nullptr) {
        throw std::logic_error(
            "launch_tp2_sum_gr_write_stripe requires initialized TP=2 DeviceCommHandle");
    }
    if (!is_valid_slot(slot) || token_offset < 0) {
        throw std::out_of_range("launch_tp2_sum_gr_write_stripe: invalid slot or token_offset");
    }
    if (inj == nullptr || X == nullptr) {
        throw std::invalid_argument("launch_tp2_sum_gr_write_stripe: null pointer");
    }
    const std::size_t end_bytes =
        (static_cast<std::size_t>(token_offset) + static_cast<std::size_t>(T_stripe)) *
        kGrHidden * sizeof(__nv_bfloat16);
    if (end_bytes > slot_capacity(slot)) {
        throw std::invalid_argument(
            "launch_tp2_sum_gr_write_stripe: stripe range exceeds slot capacity");
    }

    const std::uint64_t* wait_trailer_a = nullptr;
    const std::uint64_t* wait_trailer_b = nullptr;
    DeviceSeqState* wait_state          = nullptr;
    std::uint32_t wait_seq_back         = 0u;
    std::uint32_t wait_stripe_bytes     = 0u;
    if (wait != nullptr) {
        if (!is_valid_slot(wait->trailer_slot) || wait->stripe_bytes == 0u) {
            throw std::invalid_argument("launch_tp2_sum_gr_write_stripe: invalid wait params");
        }
        const DualRailSplit split = compute_dual_rail_split(
            wait->stripe_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
        wait_trailer_a    = &handle.d_rx_trailer_a[wait->trailer_slot].seq;
        wait_trailer_b    =
            split.use_dual_rail ? &handle.d_rx_trailer_b[wait->trailer_slot].seq : nullptr;
        wait_state        = handle.d_seq;
        wait_seq_back     = wait->seq_back_offset;
        wait_stripe_bytes = wait->stripe_bytes;
    }

    const auto* tx = handle.tx_buf_as<const __nv_bfloat16>(slot) +
                     static_cast<std::size_t>(token_offset) * kGrHidden;
    const auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot) +
                     static_cast<std::size_t>(token_offset) * kGrHidden;
    const int grid = bulk_grid_size(static_cast<std::size_t>(T_stripe) * kGrVecsPerRow);
    tp2_reduce_gr_write_kernel<<<grid, kBulkThreads, 0, stream>>>(
        tx, rx, inj, X, T_stripe, wait_trailer_a, wait_trailer_b, wait_state, wait_seq_back,
        wait_stripe_bytes);
}

void launch_tp2_allreduce_wide_res(cudaStream_t stream,
                                   const DeviceCommHandle& handle,
                                   std::uint32_t slot,
                                   const __nv_bfloat16* partial_in,
                                   __nv_bfloat16* X,
                                   std::int32_t T,
                                   const WideResWriteSpec& write_spec,
                                   const WideResReadSpec& r1,
                                   const WideResReadSpec& r2,
                                   __nv_bfloat16* y_lat_out,
                                   const float* y_lat_norm_w,
                                   PrefillArWireMode wire_mode) {
    if (T <= 0) { return; }

    if (partial_in == nullptr || X == nullptr ||
        write_spec.write_logit == nullptr || write_spec.retention_logit == nullptr) {
        throw std::invalid_argument("launch_tp2_allreduce_wide_res: null pointer");
    }
    if (y_lat_norm_w != nullptr && y_lat_out == nullptr) {
        throw std::invalid_argument(
            "launch_tp2_allreduce_wide_res: y_lat_norm_w requires non-null y_lat_out");
    }
    if (!is_16b_aligned_host(X) ||
        (y_lat_out != nullptr && !is_16b_aligned_host(y_lat_out)) ||
        (y_lat_norm_w != nullptr && !is_16b_aligned_host(y_lat_norm_w))) {
        throw std::invalid_argument(
            "launch_tp2_allreduce_wide_res: X, y_lat_out, and y_lat_norm_w must be 16-byte aligned");
    }

    auto validate_read = [](const WideResReadSpec& r) {
        if (r.read_logit == nullptr) { return; }
        if (r.norm_w == nullptr) {
            throw std::invalid_argument("launch_tp2_allreduce_wide_res: active read has null norm_w");
        }
        if ((r.out_q != nullptr) != (r.out_s != nullptr)) {
            throw std::invalid_argument(
                "launch_tp2_allreduce_wide_res: out_q and out_s must both be null or non-null");
        }
        if (!is_16b_aligned_host(r.norm_w) ||
            (r.out_bf16 != nullptr && !is_16b_aligned_host(r.out_bf16))) {
            throw std::invalid_argument(
                "launch_tp2_allreduce_wide_res: norm_w and out_bf16 must be 16-byte aligned");
        }
        if (r.out_q != nullptr &&
            (reinterpret_cast<std::uintptr_t>(r.out_q) & 7u) != 0u) {
            throw std::invalid_argument(
                "launch_tp2_allreduce_wide_res: out_q must be 8-byte aligned");
        }
    };
    validate_read(r1);
    validate_read(r2);

    // Canonicalize so r2 is only active when r1 is also active.
    WideResReadSpec eff_r1 = r1;
    WideResReadSpec eff_r2 = r2;
    if (eff_r1.read_logit == nullptr && eff_r2.read_logit != nullptr) {
        eff_r1 = eff_r2;
        eff_r2 = {};
    }
    const bool do_r1 = (eff_r1.read_logit != nullptr);
    const bool do_r2 = (eff_r2.read_logit != nullptr);
    bool has_y_lat   = (y_lat_out != nullptr);
    const auto T_sz  = static_cast<std::size_t>(T);

    if (handle.world_size > 1) {
        const std::size_t elems_per_tok = has_y_lat ? (kWrHidden + kWrLatent) : kWrHidden;
        const bool use_fp8_wire = (!has_y_lat && slot >= kSmallSlots &&
                                   slot < kSmallSlots + kLargeArSlots && T >= 512 &&
                                   wire_mode != PrefillArWireMode::Bf16 &&
                                   static_cast<const void*>(partial_in) != handle.tx_buf(slot));
        const std::size_t bytes =
            use_fp8_wire ? collective_bytes(T_sz, wire_row_bytes(wire_mode))
                         : collective_bytes(T_sz, elems_per_tok * sizeof(__nv_bfloat16));
        validate_launch(handle, slot, bytes, X);

        const auto tx_addr = reinterpret_cast<std::uintptr_t>(handle.tx_buf(slot));
        auto overlaps_tx   = [&](const void* ptr, std::size_t len) -> bool {
            if (ptr == nullptr || len == 0u) { return false; }
            const auto p0 = reinterpret_cast<std::uintptr_t>(ptr);
            return (p0 >= tx_addr) ? (p0 - tx_addr < bytes) : (tx_addr - p0 < len);
        };
        const bool direct_tx = (static_cast<const void*>(partial_in) == handle.tx_buf(slot));
        if (!direct_tx && overlaps_tx(partial_in, collective_bytes(T_sz, elems_per_tok * sizeof(__nv_bfloat16)))) {
            throw std::invalid_argument(
                "launch_tp2_allreduce_wide_res: partial_in partially overlaps handle.tx_buf(slot)");
        }
        const std::size_t x_bytes     = T_sz * kWrStreams * kWrHidden * sizeof(__nv_bfloat16);
        const std::size_t bf16_bytes  = T_sz * kWrHidden * sizeof(__nv_bfloat16);
        const std::size_t q_bytes     = T_sz * kWrHidden;
        const std::size_t s_bytes     = T_sz * (kWrHidden / 32u);
        const std::size_t y_lat_bytes =
            T_sz *
            (y_lat_norm_w != nullptr ? (kWrLatent / static_cast<std::size_t>(handle.world_size))
                                     : kWrLatent) *
            sizeof(__nv_bfloat16);
        if (overlaps_tx(X, x_bytes) ||
            (do_r1 && (overlaps_tx(eff_r1.out_bf16, bf16_bytes) ||
                       overlaps_tx(eff_r1.out_q, q_bytes) ||
                       overlaps_tx(eff_r1.out_s, s_bytes))) ||
            (do_r2 && (overlaps_tx(eff_r2.out_bf16, bf16_bytes) ||
                       overlaps_tx(eff_r2.out_q, q_bytes) ||
                       overlaps_tx(eff_r2.out_s, s_bytes))) ||
            (has_y_lat && overlaps_tx(y_lat_out, y_lat_bytes))) {
            throw std::invalid_argument(
                "launch_tp2_allreduce_wide_res: output buffer must not overlap "
                "handle.tx_buf(slot)");
        }
    } else if (has_y_lat && y_lat_norm_w == nullptr && y_lat_out == partial_in + T_sz * kWrHidden) {
        has_y_lat = false;
        y_lat_out = nullptr;
    }

    if (has_y_lat) {
        if (do_r1 && do_r2) {
            dispatch_wide_res_impl<true, true, true>(stream, handle, slot, partial_in, X, T,
                                                     write_spec, eff_r1, eff_r2, y_lat_out,
                                                     y_lat_norm_w, PrefillArWireMode::Bf16);
        } else if (do_r1) {
            dispatch_wide_res_impl<true, false, true>(stream, handle, slot, partial_in, X, T,
                                                      write_spec, eff_r1, eff_r2, y_lat_out,
                                                      y_lat_norm_w, PrefillArWireMode::Bf16);
        } else {
            dispatch_wide_res_impl<false, false, true>(stream, handle, slot, partial_in, X, T,
                                                       write_spec, eff_r1, eff_r2, y_lat_out,
                                                       y_lat_norm_w, PrefillArWireMode::Bf16);
        }
    } else {
        if (do_r1 && do_r2) {
            dispatch_wide_res_impl<true, true, false>(stream, handle, slot, partial_in, X, T,
                                                      write_spec, eff_r1, eff_r2, y_lat_out,
                                                      nullptr, wire_mode);
        } else if (do_r1) {
            dispatch_wide_res_impl<true, false, false>(stream, handle, slot, partial_in, X, T,
                                                       write_spec, eff_r1, eff_r2, y_lat_out,
                                                       nullptr, wire_mode);
        } else {
            dispatch_wide_res_impl<false, false, false>(stream, handle, slot, partial_in, X, T,
                                                        write_spec, eff_r1, eff_r2, y_lat_out,
                                                        nullptr, wire_mode);
        }
    }
}

namespace {

R2StripePlan build_tile_sub_plan(PrefillArWireMode wire_mode,
                                 std::uint32_t row_off,
                                 std::uint32_t tile_rows,
                                 std::uint32_t sub_stripes) noexcept {
    const std::uint32_t row_b = wire_row_bytes(wire_mode);
    R2StripePlan sub_plan{};
    sub_plan.count = sub_stripes;
    if (sub_stripes == 1u) {
        sub_plan.row_off[0] = row_off;
        sub_plan.rows[0]    = tile_rows;
        sub_plan.bytes[0]   = tile_rows * row_b;
    } else if (sub_stripes == 4u && tile_rows >= 256u && wire_mode == PrefillArWireMode::Bf16) {
        // Taper final BF16 tile [37.5%, 28.1%, 18.8%, 15.6%] so the tail finishes with wire.
        const std::uint32_t r0    = ((tile_rows * 3u) / 8u) & ~15u;
        const std::uint32_t r1    = ((tile_rows * 9u) / 32u) & ~15u;
        const std::uint32_t r2    = ((tile_rows * 3u) / 16u) & ~15u;
        const std::uint32_t r3    = tile_rows - r0 - r1 - r2;
        const std::uint32_t rs[4] = {r0, r1, r2, r3};
        std::uint32_t off         = row_off;
        for (std::uint32_t j = 0u; j < 4u; ++j) {
            sub_plan.row_off[j] = off;
            sub_plan.rows[j]    = rs[j];
            sub_plan.bytes[j]   = rs[j] * row_b;
            off += rs[j];
        }
    } else {
        std::uint32_t off = row_off;
        for (std::uint32_t j = 0u; j < sub_stripes; ++j) {
            const std::uint32_t rem        = (row_off + tile_rows) - off;
            const std::uint32_t tail_left  = sub_stripes - 1u - j;
            std::uint32_t r                = rem;
            if (tail_left > 0u) {
                const std::uint32_t aligned = (rem / (sub_stripes - j)) & ~15u;
                const std::uint32_t want    = std::max<std::uint32_t>(16u, aligned);
                r                           = std::min<std::uint32_t>(want, rem - tail_left);
            }
            sub_plan.row_off[j] = off;
            sub_plan.rows[j]    = r;
            sub_plan.bytes[j]   = r * row_b;
            off += r;
        }
    }
    return sub_plan;
}

} // namespace

PrefillArTilePlan make_prefill_ar_tile_plan(std::uint32_t slot,
                                            PrefillArWireMode wire_mode) noexcept {
    PrefillArTilePlan plan{};
    plan.slot         = slot;
    plan.trailer_base = r2_geom_trailer_base(slot);
    plan.num_stripes  = 0u;
    plan.wire_mode    = wire_mode;
    return plan;
}

void append_prefill_ar_tile(PrefillArTilePlan& plan,
                            std::uint32_t row_off,
                            std::uint32_t tile_rows,
                            std::uint32_t sub_stripes) {
    if (tile_rows == 0u) { return; }
    if (sub_stripes < 1u || plan.num_stripes > PrefillArTilePlan::kMaxStripes ||
        sub_stripes > PrefillArTilePlan::kMaxStripes - plan.num_stripes) {
        throw std::invalid_argument("append_prefill_ar_tile: stripe count exceeds kMaxStripes");
    }
    if (tile_rows < sub_stripes) {
        throw std::invalid_argument("append_prefill_ar_tile: tile_rows < sub_stripes");
    }
    const R2StripePlan sub_plan = build_tile_sub_plan(plan.wire_mode, row_off, tile_rows, sub_stripes);
    for (std::uint32_t j = 0u; j < sub_stripes; ++j) {
        const std::uint32_t k = plan.num_stripes + j;
        plan.row_off[k]       = sub_plan.row_off[j];
        plan.rows[k]          = sub_plan.rows[j];
        plan.wire_bytes[k]    = sub_plan.bytes[j];
    }
    plan.num_stripes += sub_stripes;
}

void launch_tp2_publish_prefill_tile(cudaStream_t stream,
                                     const DeviceCommHandle& handle,
                                     PrefillArTilePlan& plan,
                                     const __nv_bfloat16* bf16_src,
                                     std::uint32_t row_off,
                                     std::uint32_t tile_rows,
                                     std::uint32_t sub_stripes) {
    if (tile_rows == 0u || handle.world_size <= 1) { return; }
    if (plan.slot < kSmallSlots || plan.slot >= kSmallSlots + kLargeArSlots) {
        throw std::invalid_argument("launch_tp2_publish_prefill_tile: requires large AR slot 128/129");
    }
    if (sub_stripes < 1u || plan.num_stripes > PrefillArTilePlan::kMaxStripes ||
        sub_stripes > PrefillArTilePlan::kMaxStripes - plan.num_stripes) {
        throw std::invalid_argument("launch_tp2_publish_prefill_tile: stripe count exceeds kMaxStripes");
    }
    if (tile_rows < sub_stripes) {
        throw std::invalid_argument("launch_tp2_publish_prefill_tile: tile_rows < sub_stripes");
    }
    const std::uint32_t row_b = wire_row_bytes(plan.wire_mode);
    const std::size_t end_bytes =
        (static_cast<std::size_t>(row_off) + static_cast<std::size_t>(tile_rows)) * row_b;
    if (end_bytes > slot_capacity(plan.slot)) {
        throw std::invalid_argument("launch_tp2_publish_prefill_tile: tile exceeds slot capacity");
    }

    if (plan.wire_mode == PrefillArWireMode::Fp8) {
        auto* tx_dst = handle.tx_buf_as<std::uint8_t>(plan.slot) +
                       static_cast<std::size_t>(row_off) * row_b;
        tp2_quantize_bf16_to_fp8_wire_kernel<<<tile_rows, kWrThreads, 0, stream>>>(
            bf16_src, tx_dst);
        check_comm_launch(cudaGetLastError(), "tp2_quantize_bf16_to_fp8_wire_kernel(tile)");
    }

    const R2StripePlan sub_plan = build_tile_sub_plan(plan.wire_mode, row_off, tile_rows, sub_stripes);
    const std::uint32_t tr_start = plan.trailer_base + plan.num_stripes * kR2TrailerStride;
    tp2_signal_r2_plan_kernel<<<1, 32, 0, stream>>>(handle, plan.slot, sub_plan, tr_start, row_b);
    check_comm_launch(cudaGetLastError(), "tp2_signal_r2_plan_kernel(tile)");

    for (std::uint32_t j = 0u; j < sub_stripes; ++j) {
        const std::uint32_t k = plan.num_stripes + j;
        plan.row_off[k]       = sub_plan.row_off[j];
        plan.rows[k]          = sub_plan.rows[j];
        plan.wire_bytes[k]    = sub_plan.bytes[j];
    }
    plan.num_stripes += sub_stripes;
}

void launch_tp2_consume_prefill_tiles_wide_res(cudaStream_t stream,
                                               const DeviceCommHandle& handle,
                                               const PrefillArTilePlan& plan,
                                               __nv_bfloat16* X,
                                               std::int32_t T,
                                               const WideResWriteSpec& write_spec,
                                               const WideResReadSpec& r1,
                                               const WideResReadSpec& r2) {
    if (T <= 0 || plan.num_stripes == 0u) { return; }
    if (handle.world_size <= 1) {
        throw std::logic_error("launch_tp2_consume_prefill_tiles_wide_res requires TP=2");
    }
    WideResReadSpec eff_r1 = r1;
    WideResReadSpec eff_r2 = r2;
    if (eff_r1.read_logit == nullptr && eff_r2.read_logit != nullptr) {
        eff_r1 = eff_r2;
        eff_r2 = {};
    }
    const bool do_r1 = (eff_r1.read_logit != nullptr);
    const bool do_r2 = (eff_r2.read_logit != nullptr);

    R2StripePlan rp{};
    rp.count = plan.num_stripes;
    for (std::uint32_t i = 0u; i < plan.num_stripes; ++i) {
        rp.row_off[i] = plan.row_off[i];
        rp.rows[i]    = plan.rows[i];
        rp.bytes[i]   = plan.wire_bytes[i];
    }

    auto dispatch = [&]<bool Fp8Wire>() {
        if (do_r1 && do_r2) {
            launch_r2_stripe_consumers<true, true, Fp8Wire>(
                stream, handle, plan.slot, rp, plan.trailer_base, X, write_spec, eff_r1, eff_r2);
        } else if (do_r1) {
            launch_r2_stripe_consumers<true, false, Fp8Wire>(
                stream, handle, plan.slot, rp, plan.trailer_base, X, write_spec, eff_r1, eff_r2);
        } else {
            launch_r2_stripe_consumers<false, false, Fp8Wire>(
                stream, handle, plan.slot, rp, plan.trailer_base, X, write_spec, eff_r1, eff_r2);
        }
    };
    if (plan.wire_mode == PrefillArWireMode::Fp8) {
        dispatch.template operator()<true>();
    } else {
        dispatch.template operator()<false>();
    }
}

void launch_tp2_wide_res_r1_pipelined(cudaStream_t stream,
                                      const DeviceCommHandle& handle,
                                      std::uint32_t slot,
                                      __nv_bfloat16* X,
                                      std::int32_t T,
                                      const WideResWriteSpec& write_spec,
                                      const WideResReadSpec& r1,
                                      const WideResReadSpec& r2,
                                      __nv_bfloat16* y_lat_out,
                                      const float* y_lat_norm_w) {
    if (T <= 0) { return; }
    if (handle.world_size <= 1) {
        throw std::logic_error("launch_tp2_wide_res_r1_pipelined requires TP=2");
    }
    if (y_lat_out == nullptr) {
        throw std::invalid_argument("launch_tp2_wide_res_r1_pipelined requires non-null y_lat_out");
    }
    WideResReadSpec eff_r1 = r1;
    WideResReadSpec eff_r2 = r2;
    if (eff_r1.read_logit == nullptr && eff_r2.read_logit != nullptr) {
        eff_r1 = eff_r2;
        eff_r2 = {};
    }
    const bool do_r1 = (eff_r1.read_logit != nullptr);
    const bool do_r2 = (eff_r2.read_logit != nullptr);

    const std::size_t mixer_elems   = static_cast<std::size_t>(T) * kWrHidden;
    const std::uint32_t mixer_bytes = static_cast<std::uint32_t>(mixer_elems * sizeof(__nv_bfloat16));
    const std::uint32_t lat_bytes =
        static_cast<std::uint32_t>(static_cast<std::size_t>(T) * kWrLatent * sizeof(__nv_bfloat16));
    validate_launch(handle, slot, static_cast<std::size_t>(mixer_bytes) + lat_bytes, X);

    const std::uint32_t tr_mix = r1_trailer_mixer(slot);
    const std::uint32_t tr_lat = r1_trailer_latent(slot);
    const DualRailSplit mix_sp = compute_dual_rail_split(
        mixer_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
    const DualRailSplit lat_sp = compute_dual_rail_split(
        lat_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);

    const auto* mix_tr_a = &handle.d_rx_trailer_a[tr_mix].seq;
    const auto* mix_tr_b = mix_sp.use_dual_rail ? &handle.d_rx_trailer_b[tr_mix].seq : nullptr;
    const auto* lat_tr_a = &handle.d_rx_trailer_a[tr_lat].seq;
    const auto* lat_tr_b = lat_sp.use_dual_rail ? &handle.d_rx_trailer_b[tr_lat].seq : nullptr;

    const auto* tx = handle.tx_buf_as<const __nv_bfloat16>(slot);
    const auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot);

    // 1. WideRes on already-arrived mixer prefix (normal launch -> waits for signal(tr_lat),
    //    PdlRole=1 triggers PDL after tr_mix check so y_lat kernel overlaps WideRes's tail wave!).
    auto run_wr = [&]<bool R1, bool R2>() {
        tp2_wide_res_reduce_kernel<true, R1, R2, false, 1, true, false>
            <<<static_cast<unsigned int>(T), kWrThreads, 0, stream>>>(
                tx, rx, X, T, write_spec, eff_r1, eff_r2, static_cast<__nv_bfloat16*>(nullptr),
                mix_tr_a, mix_tr_b, handle.d_seq, mixer_bytes, /*wait_seq_back=*/1u,
                static_cast<const float*>(nullptr), handle.world_size, handle.rank);
        check_comm_launch(cudaGetLastError(), "tp2_wide_res_reduce_kernel(r1_pipe)");
    };
    if (do_r1 && do_r2) run_wr.template operator()<true, true>();
    else if (do_r1)     run_wr.template operator()<true, false>();
    else                run_wr.template operator()<false, false>();

    // 2. PDL-overlapped y_lat reduce + exact RMSNorm (tr_lat finished ~0.5 ms ago -> 0 wait!).
    check_comm_launch(
        kernels::pdl_launch(tp2_y_lat_reduce_norm_kernel<true>, dim3(static_cast<unsigned int>(T)),
                            dim3(kWrLatVecsPerRow), 0, stream,
                            tx + mixer_elems, rx + mixer_elems, y_lat_out, y_lat_norm_w,
                            lat_tr_a, lat_tr_b, handle.d_seq, lat_bytes, handle.world_size,
                            handle.rank, 0u),
        "tp2_y_lat_reduce_norm_kernel");
}

void launch_tp2_wide_res_reduce_ready(cudaStream_t stream,
                                      const DeviceCommHandle& handle,
                                      std::uint32_t slot,
                                      __nv_bfloat16* X,
                                      std::int32_t T,
                                      const WideResWriteSpec& write_spec,
                                      const WideResReadSpec& r1,
                                      const WideResReadSpec& r2,
                                      __nv_bfloat16* y_lat_out,
                                      const float* y_lat_norm_w) {
    if (T <= 0) { return; }
    if (handle.world_size <= 1) {
        throw std::logic_error("launch_tp2_wide_res_reduce_ready requires TP=2");
    }
    if (y_lat_norm_w != nullptr && y_lat_out == nullptr) {
        throw std::invalid_argument(
            "launch_tp2_wide_res_reduce_ready: y_lat_norm_w requires non-null y_lat_out");
    }
    if ((y_lat_out != nullptr && !is_16b_aligned_host(y_lat_out)) ||
        (y_lat_norm_w != nullptr && !is_16b_aligned_host(y_lat_norm_w))) {
        throw std::invalid_argument(
            "launch_tp2_wide_res_reduce_ready: y_lat_out and y_lat_norm_w must be 16-byte aligned");
    }
    WideResReadSpec eff_r1 = r1;
    WideResReadSpec eff_r2 = r2;
    if (eff_r1.read_logit == nullptr && eff_r2.read_logit != nullptr) {
        eff_r1 = eff_r2;
        eff_r2 = {};
    }
    const bool do_r1                = (eff_r1.read_logit != nullptr);
    const bool do_r2                = (eff_r2.read_logit != nullptr);
    const bool has_y_lat            = (y_lat_out != nullptr);
    const std::size_t elems_per_tok = has_y_lat ? (kWrHidden + kWrLatent) : kWrHidden;
    const std::size_t bytes =
        collective_bytes(static_cast<std::size_t>(T), elems_per_tok * sizeof(__nv_bfloat16));
    validate_launch(handle, slot, bytes, X);
    const auto* tx = handle.tx_buf_as<const __nv_bfloat16>(slot);
    const auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot);

    auto run = [&]<bool R1, bool R2, bool YLat>() {
        if (T >= 512) {
            check_comm_launch(
                kernels::pdl_launch(
                    tp2_wide_res_reduce_kernel<true, R1, R2, YLat, 0, true, false>,
                    dim3(static_cast<unsigned int>(T)), dim3(kWrThreads), 0, stream,
                    tx, rx, X, T, write_spec, eff_r1, eff_r2, y_lat_out,
                    static_cast<const std::uint64_t*>(nullptr),
                    static_cast<const std::uint64_t*>(nullptr),
                    static_cast<DeviceSeqState*>(nullptr), 0u, 0u, y_lat_norm_w, handle.world_size,
                    handle.rank),
                "tp2_wide_res_reduce_kernel(ready_stream)");
        } else {
            check_comm_launch(
                kernels::pdl_launch(
                    tp2_wide_res_reduce_kernel<true, R1, R2, YLat, 0, false, false>,
                    dim3(static_cast<unsigned int>(T)), dim3(kWrThreads), 0, stream,
                    tx, rx, X, T, write_spec, eff_r1, eff_r2, y_lat_out,
                    static_cast<const std::uint64_t*>(nullptr),
                    static_cast<const std::uint64_t*>(nullptr),
                    static_cast<DeviceSeqState*>(nullptr), 0u, 0u, y_lat_norm_w, handle.world_size,
                    handle.rank),
                "tp2_wide_res_reduce_kernel(ready)");
        }
    };
    if (has_y_lat) {
        if (do_r1 && do_r2) run.template operator()<true, true, true>();
        else if (do_r1)     run.template operator()<true, false, true>();
        else                run.template operator()<false, false, true>();
    } else {
        if (do_r1 && do_r2) run.template operator()<true, true, false>();
        else if (do_r1)     run.template operator()<true, false, false>();
        else                run.template operator()<false, false, false>();
    }
}

namespace {

struct SpWaitResolved {
    DeviceSeqState* state          = nullptr;
    const std::uint64_t* tr0_a     = nullptr;
    const std::uint64_t* tr0_b     = nullptr;
    std::uint32_t bytes0           = 0u;
    std::uint32_t seq_back0        = 0u;
    const std::uint64_t* tr1_a     = nullptr;
    const std::uint64_t* tr1_b     = nullptr;
    std::uint32_t bytes1           = 0u;
    std::uint32_t seq_back1        = 0u;
};

inline SpWaitResolved resolve_sp_waits(const DeviceCommHandle& handle,
                                       const SpWaitStripe* stripes,
                                       std::uint32_t count) {
    SpWaitResolved out{};
    if (count == 0u || stripes == nullptr) return out;
    if (count > 2u) {
        throw std::invalid_argument("resolve_sp_waits: at most 2 RS stripes supported");
    }
    out.state = handle.d_seq;
    for (std::uint32_t i = 0u; i < count; ++i) {
        const SpWaitStripe& s = stripes[i];
        if (!is_valid_slot(s.trailer_slot) || s.bytes == 0u) {
            throw std::invalid_argument("resolve_sp_waits: invalid stripe descriptor");
        }
        const DualRailSplit sp = compute_dual_rail_split(
            s.bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
        const auto* ta = &handle.d_rx_trailer_a[s.trailer_slot].seq;
        const auto* tb = sp.use_dual_rail ? &handle.d_rx_trailer_b[s.trailer_slot].seq : nullptr;
        if (i == 0u) {
            out.tr0_a     = ta;
            out.tr0_b     = tb;
            out.bytes0    = s.bytes;
            out.seq_back0 = s.seq_back;
        } else {
            out.tr1_a     = ta;
            out.tr1_b     = tb;
            out.bytes1    = s.bytes;
            out.seq_back1 = s.seq_back;
        }
    }
    return out;
}

// Sequence-Parallel owned-row WideRes superkernel (T_own CTAs, 384 threads/CTA, 0.0000 KL):
//   WriteMode == 0 (ReadOnly):      read owned X only (no RS wait, no X write)
//   WriteMode == 1 (StandardWrite): wait RS, update owned X, read + optional AG_MX8 pack
//   WriteMode == 2 (DeferWrite):    wait RS, save upd_m to defer_upd, skip X_mid write, read + AG_MX8
//   WriteMode == 3 (ApplyDeferred): wait RS, apply exact deferred mixer + FFN BF16 writes to X once
template <int WriteMode, bool Tp2, bool DoRead1, bool DoRead2, bool PackAgMx8>
__global__ __launch_bounds__(kWrThreads, (WriteMode == 3 || DoRead2) ? 3 : 4)
void tp2_sp_owner_wide_res_kernel(
    const __nv_bfloat16* __restrict__ tx_own,
    const __nv_bfloat16* __restrict__ rx_own,
    __nv_bfloat16* __restrict__ X_own,
    WideResWriteSpec write_spec,
    WideResReadSpec r1_own,
    WideResReadSpec r2_own,
    __nv_bfloat16* __restrict__ defer_upd,
    WideResWriteSpec defer_write_spec,
    SpWaitResolved wait,
    std::uint8_t* __restrict__ ag_tx_base) {
    static_assert(!DoRead2 || DoRead1, "DoRead2 requires DoRead1");
    static_assert(!PackAgMx8 || DoRead1, "PackAgMx8 requires DoRead1");

    const std::size_t t = static_cast<std::size_t>(blockIdx.x);
    const int tid       = static_cast<int>(threadIdx.x);
    const int lane      = tid & 31;
    const int warp      = tid >> 5;
    const int col_base  = tid * 8;

    __shared__ float s_wr[WriteMode != 0 ? kWrStreams : 1];
    __shared__ float s_ret[WriteMode != 0 ? kWrStreams : 1];
    __shared__ float s_wr_m[WriteMode == 3 ? kWrStreams : 1];
    __shared__ float s_ret_m[WriteMode == 3 ? kWrStreams : 1];
    __shared__ float s_f1[DoRead1 ? kWrStreams : 1];
    __shared__ float s_f2[DoRead2 ? kWrStreams : 1];
    __shared__ float smem1[DoRead1 ? kWrWarps : 1];
    __shared__ float smem2[DoRead2 ? kWrWarps : 1];

    if (tid < kWrStreams) {
        if constexpr (WriteMode != 0) {
            s_wr[tid]  = wr_fast_sigmoid(ld_nc_f32(write_spec.write_logit + tid)) * 2.0f;
            s_ret[tid] = fmaf(wr_fast_sigmoid(-ld_nc_f32(write_spec.retention_logit + tid)),
                              -write_spec.max_forget, 1.0f);
        }
        if constexpr (WriteMode == 3) {
            s_wr_m[tid] = wr_fast_sigmoid(ld_nc_f32(defer_write_spec.write_logit + tid)) * 2.0f;
            s_ret_m[tid] =
                fmaf(wr_fast_sigmoid(-ld_nc_f32(defer_write_spec.retention_logit + tid)),
                     -defer_write_spec.max_forget, 1.0f);
        }
        if constexpr (DoRead1) {
            s_f1[tid] = __bfloat162float(
                __float2bfloat16_rn(wr_fast_sigmoid(ld_nc_f32(r1_own.read_logit + tid))));
        }
        if constexpr (DoRead2) {
            s_f2[tid] = __bfloat162float(
                __float2bfloat16_rn(wr_fast_sigmoid(ld_nc_f32(r2_own.read_logit + tid))));
        }
    }

    if constexpr (WriteMode != 0 && Tp2) {
        if (tid == 0 && wait.tr0_a != nullptr) {
            const std::uint64_t ar_seq = ld_ar_seq(wait.state);
            const unsigned sleep_ns    = (blockIdx.x == 0) ? kDefaultTrailerSleepNs : 256u;
            const std::uint64_t tag0   = make_trailer_tag(
                ar_seq - static_cast<std::uint64_t>(wait.seq_back0), wait.bytes0,
                wait.tr0_b != nullptr);
            wait_for_trailer_ns<true>(wait.state, wait.tr0_a, tag0, sleep_ns);
            if (wait.tr0_b != nullptr) {
                wait_for_trailer_ns<true>(wait.state, wait.tr0_b, tag0, sleep_ns);
            }
            if (wait.tr1_a != nullptr) {
                const std::uint64_t tag1 = make_trailer_tag(
                    ar_seq - static_cast<std::uint64_t>(wait.seq_back1), wait.bytes1,
                    wait.tr1_b != nullptr);
                wait_for_trailer_ns<true>(wait.state, wait.tr1_a, tag1, sleep_ns);
                if (wait.tr1_b != nullptr) {
                    wait_for_trailer_ns<true>(wait.state, wait.tr1_b, tag1, sleep_ns);
                }
            }
        }
    } else {
        (void)wait;
    }
    __syncthreads();

    float upd[8];
    float upd_m[8];
    if constexpr (WriteMode != 0) {
        uint4 upd_u4{};
        if constexpr (Tp2) {
            const auto* tx4 = reinterpret_cast<const uint4*>(tx_own);
            const auto* rx4 = reinterpret_cast<const uint4*>(rx_own);
            const std::size_t vec = t * kWrVecsPerRow + static_cast<std::size_t>(tid);
            const uint4 tx_v      = ld_cs_u4(tx4 + vec);
            const uint4 rx_v      = (wait.tr0_a != nullptr) ? ld_rx_stream_u4(rx4 + vec)
                                                            : ld_cv_u4(rx4 + vec);
            upd_u4                = wr_add_u4_bf16(tx_v, rx_v);
        } else {
            (void)rx_own;
            upd_u4 = ld_cs_u4(reinterpret_cast<const uint4*>(tx_own) + t * kWrVecsPerRow +
                              static_cast<std::size_t>(tid));
        }
        if constexpr (WriteMode == 2) {
            st_cs_u4(defer_upd + t * kWrHidden + col_base, upd_u4);
        }
        wr_unpack_u4_to_f32(upd_u4, upd);
        if constexpr (WriteMode == 3) {
            const uint4 um_u4 = ld_cs_u4(defer_upd + t * kWrHidden + col_base);
            wr_unpack_u4_to_f32(um_u4, upd_m);
        }
    } else {
        (void)tx_own;
        (void)rx_own;
        (void)defer_upd;
    }

    float mix1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float mix2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int s = 0; s < kWrStreams; ++s) {
        __nv_bfloat16* x_ptr =
            X_own + (t * kWrStreams + static_cast<std::size_t>(s)) * kWrHidden + col_base;
        const uint4 x_raw = ld_cs_u4(x_ptr);
        float xv[8];
        wr_unpack_u4_to_f32(x_raw, xv);

        if constexpr (WriteMode == 3) {
            // Exact deferred mixer write + BF16 rounding, then exact FFN write + BF16 rounding.
            const float wrm  = s_wr_m[s];
            const float retm = s_ret_m[s];
            const __nv_bfloat162 m0 = __float22bfloat162_rn(
                make_float2(fmaf(upd_m[0], wrm, xv[0] * retm), fmaf(upd_m[1], wrm, xv[1] * retm)));
            const __nv_bfloat162 m1 = __float22bfloat162_rn(
                make_float2(fmaf(upd_m[2], wrm, xv[2] * retm), fmaf(upd_m[3], wrm, xv[3] * retm)));
            const __nv_bfloat162 m2 = __float22bfloat162_rn(
                make_float2(fmaf(upd_m[4], wrm, xv[4] * retm), fmaf(upd_m[5], wrm, xv[5] * retm)));
            const __nv_bfloat162 m3 = __float22bfloat162_rn(
                make_float2(fmaf(upd_m[6], wrm, xv[6] * retm), fmaf(upd_m[7], wrm, xv[7] * retm)));
            const uint4 mid_packed = make_uint4(
                *reinterpret_cast<const std::uint32_t*>(&m0),
                *reinterpret_cast<const std::uint32_t*>(&m1),
                *reinterpret_cast<const std::uint32_t*>(&m2),
                *reinterpret_cast<const std::uint32_t*>(&m3));
            wr_unpack_u4_to_f32(mid_packed, xv);
        }

        if constexpr (WriteMode != 0) {
            const float wr  = s_wr[s];
            const float ret = s_ret[s];
            const __nv_bfloat162 b0 = __float22bfloat162_rn(
                make_float2(fmaf(upd[0], wr, xv[0] * ret), fmaf(upd[1], wr, xv[1] * ret)));
            const __nv_bfloat162 b1 = __float22bfloat162_rn(
                make_float2(fmaf(upd[2], wr, xv[2] * ret), fmaf(upd[3], wr, xv[3] * ret)));
            const __nv_bfloat162 b2 = __float22bfloat162_rn(
                make_float2(fmaf(upd[4], wr, xv[4] * ret), fmaf(upd[5], wr, xv[5] * ret)));
            const __nv_bfloat162 b3 = __float22bfloat162_rn(
                make_float2(fmaf(upd[6], wr, xv[6] * ret), fmaf(upd[7], wr, xv[7] * ret)));
            const uint4 out_packed = make_uint4(
                *reinterpret_cast<const std::uint32_t*>(&b0),
                *reinterpret_cast<const std::uint32_t*>(&b1),
                *reinterpret_cast<const std::uint32_t*>(&b2),
                *reinterpret_cast<const std::uint32_t*>(&b3));
            if constexpr (WriteMode != 2) {
                st_cs_u4(x_ptr, out_packed);
            }
            if constexpr (DoRead1 || DoRead2) {
                wr_unpack_u4_to_f32(out_packed, xv);
            }
        }

        if constexpr (DoRead1) {
            const float fac = s_f1[s];
#pragma unroll
            for (int i = 0; i < 8; ++i) mix1[i] = fmaf(fac, xv[i], mix1[i]);
        }
        if constexpr (DoRead2) {
            const float fac = s_f2[s];
#pragma unroll
            for (int i = 0; i < 8; ++i) mix2[i] = fmaf(fac, xv[i], mix2[i]);
        }
    }

    if constexpr (DoRead1) {
        float dummy_w[8] = {};
        std::uint8_t* ag_row =
            PackAgMx8 ? (ag_tx_base + t * static_cast<std::size_t>(kSpMx8RowBytes)) : nullptr;
        wr_finish_reads<DoRead1, DoRead2, false, true>(
            mix1, mix2, r1_own, r2_own, dummy_w, dummy_w, t, col_base, lane, warp, smem1, smem2,
            ag_row);
    } else {
        (void)lane;
        (void)warp;
        (void)s_f1;
        (void)s_f2;
        (void)smem1;
        (void)smem2;
        (void)mix1;
        (void)mix2;
        (void)ag_tx_base;
    }
}

// 192-thread/CTA coalesced 16B AG_MX8 unpack: 192 * 16 B = 3072 B codes + 6 * 16 B = 96 B scales.
template <bool FuseWait>
__global__ __launch_bounds__(192, 4) void tp2_sp_ag_mx8_wait_unpack_kernel(
    const std::uint8_t* __restrict__ rx_base,
    std::uint8_t* __restrict__ q_out,
    std::uint8_t* __restrict__ s_out,
    const std::uint64_t* wait_trailer_a,
    const std::uint64_t* wait_trailer_b,
    DeviceSeqState* wait_state,
    std::uint32_t wait_bytes,
    std::uint32_t wait_seq_back) {
    const std::size_t t = static_cast<std::size_t>(blockIdx.x);
    const int tid       = static_cast<int>(threadIdx.x);

    if constexpr (FuseWait) {
        if (tid == 0) {
            const std::uint64_t expected_tag = make_trailer_tag(
                ld_ar_seq(wait_state) - static_cast<std::uint64_t>(wait_seq_back), wait_bytes,
                wait_trailer_b != nullptr);
            const unsigned sleep_ns = (blockIdx.x == 0) ? kDefaultTrailerSleepNs : 256u;
            wait_for_trailer_ns<true>(wait_state, wait_trailer_a, expected_tag, sleep_ns);
            if (wait_trailer_b != nullptr) {
                wait_for_trailer_ns<true>(wait_state, wait_trailer_b, expected_tag, sleep_ns);
            }
        }
        __syncthreads();
    } else {
        (void)wait_trailer_a;
        (void)wait_trailer_b;
        (void)wait_state;
        (void)wait_bytes;
        (void)wait_seq_back;
    }

    const std::uint8_t* src_row = rx_base + t * static_cast<std::size_t>(kSpMx8RowBytes);
    const uint4 qv = FuseWait ? ld_rx_stream_u4(src_row + tid * 16) : ld_cs_u4(src_row + tid * 16);
    *reinterpret_cast<uint4*>(q_out + t * kWrHidden + tid * 16) = qv;
    if (tid < 6) {
        const uint4 sv = FuseWait ? ld_rx_stream_u4(src_row + kWrHidden + tid * 16)
                                  : ld_cs_u4(src_row + kWrHidden + tid * 16);
        *reinterpret_cast<uint4*>(s_out + t * (kWrHidden / 32u) + tid * 16) = sv;
    }
}

__global__ __launch_bounds__(kBulkThreads, 4) void tp2_sp_db_wait_unpack_kernel(
    const std::uint8_t* __restrict__ rx_base,
    std::uint32_t beta_off,
    std::uint32_t g_vecs,
    std::uint32_t beta_vecs,
    float* __restrict__ g_peer_out,
    float* __restrict__ beta_peer_out,
    const std::uint64_t* wait_trailer_a,
    const std::uint64_t* wait_trailer_b,
    DeviceSeqState* wait_state,
    std::uint32_t wait_bytes,
    std::uint32_t wait_seq_back) {
    if (threadIdx.x == 0) {
        const std::uint64_t expected_tag = make_trailer_tag(
            ld_ar_seq(wait_state) - static_cast<std::uint64_t>(wait_seq_back), wait_bytes,
            wait_trailer_b != nullptr);
        const unsigned sleep_ns = (blockIdx.x == 0) ? kDefaultTrailerSleepNs : 256u;
        wait_for_trailer_ns<true>(wait_state, wait_trailer_a, expected_tag, sleep_ns);
        if (wait_trailer_b != nullptr) {
            wait_for_trailer_ns<true>(wait_state, wait_trailer_b, expected_tag, sleep_ns);
        }
    }
    __syncthreads();

    const std::uint32_t tid    = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x * blockDim.x);
    const auto* rx_g           = reinterpret_cast<const uint4*>(rx_base);
    const auto* rx_b           = reinterpret_cast<const uint4*>(rx_base + beta_off);
    auto* dst_g                = reinterpret_cast<uint4*>(g_peer_out);
    auto* dst_b                = reinterpret_cast<uint4*>(beta_peer_out);

    for (std::uint32_t i = tid; i < g_vecs; i += stride) {
        dst_g[i] = ld_rx_stream_u4(rx_g + i);
    }
    for (std::uint32_t i = tid; i < beta_vecs; i += stride) {
        dst_b[i] = ld_rx_stream_u4(rx_b + i);
    }
}

__global__ __launch_bounds__(kBulkThreads, 4) void tp2_sp_aux_pack_kernel(
    SpAuxPlan plan,
    std::uint8_t* __restrict__ tx_aux_base) {
    const std::uint32_t tid    = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x * blockDim.x);

    for (int s = 0; s < plan.count; ++s) {
        const auto* src_u8        = static_cast<const std::uint8_t*>(plan.segs[s].own_ptr);
        std::uint8_t* dst_u8      = tx_aux_base + plan.off[s];
        const std::uint32_t bytes = plan.segs[s].bytes;
        const std::uintptr_t mask =
            reinterpret_cast<std::uintptr_t>(src_u8) | reinterpret_cast<std::uintptr_t>(dst_u8) |
            static_cast<std::uintptr_t>(bytes);
        if ((mask & 15u) == 0u) {
            const std::uint32_t n = bytes >> 4;
            const auto* src4      = reinterpret_cast<const uint4*>(src_u8);
            auto* dst4            = reinterpret_cast<uint4*>(dst_u8);
            for (std::uint32_t i = tid; i < n; i += stride) {
                dst4[i] = ld_cs_u4(src4 + i);
            }
        } else {
            const std::uint32_t n = bytes >> 3;
            const auto* src2      = reinterpret_cast<const uint2*>(src_u8);
            auto* dst2            = reinterpret_cast<uint2*>(dst_u8);
            for (std::uint32_t i = tid; i < n; i += stride) {
                dst2[i] = ld_cs_u2(src2 + i);
            }
        }
    }
}

__global__ __launch_bounds__(kBulkThreads, 4) void tp2_sp_aux_wait_unpack_kernel(
    SpAuxPlan plan,
    const std::uint8_t* __restrict__ rx_aux_base,
    const std::uint64_t* wait_trailer_a,
    const std::uint64_t* wait_trailer_b,
    DeviceSeqState* wait_state,
    std::uint32_t wait_seq_back) {
    if (threadIdx.x == 0) {
        const std::uint64_t expected_tag = make_trailer_tag(
            ld_ar_seq(wait_state) - static_cast<std::uint64_t>(wait_seq_back), plan.total_bytes,
            wait_trailer_b != nullptr);
        const unsigned sleep_ns = (blockIdx.x == 0) ? kDefaultTrailerSleepNs : 256u;
        wait_for_trailer_ns<true>(wait_state, wait_trailer_a, expected_tag, sleep_ns);
        if (wait_trailer_b != nullptr) {
            wait_for_trailer_ns<true>(wait_state, wait_trailer_b, expected_tag, sleep_ns);
        }
    }
    __syncthreads();

    const std::uint32_t tid    = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x * blockDim.x);

    for (int s = 0; s < plan.count; ++s) {
        const std::uint8_t* src_u8 = rx_aux_base + plan.off[s];
        auto* dst_u8               = static_cast<std::uint8_t*>(plan.segs[s].peer_ptr);
        const std::uint32_t bytes  = plan.segs[s].bytes;
        const std::uintptr_t mask =
            reinterpret_cast<std::uintptr_t>(src_u8) | reinterpret_cast<std::uintptr_t>(dst_u8) |
            static_cast<std::uintptr_t>(bytes);
        if ((mask & 15u) == 0u) {
            const std::uint32_t n = bytes >> 4;
            const auto* src4      = reinterpret_cast<const uint4*>(src_u8);
            auto* dst4            = reinterpret_cast<uint4*>(dst_u8);
            for (std::uint32_t i = tid; i < n; i += stride) {
                dst4[i] = ld_rx_stream_u4(src4 + i);
            }
        } else {
            const std::uint32_t n = bytes >> 3;
            const auto* src2      = reinterpret_cast<const uint2*>(src_u8);
            auto* dst2            = reinterpret_cast<uint2*>(dst_u8);
            for (std::uint32_t i = tid; i < n; i += stride) {
                dst2[i] = ld_rx_stream_u2(src2 + i);
            }
        }
    }
}

}  // namespace

void launch_tp2_sp_owner_wide_res(cudaStream_t stream,
                                  const DeviceCommHandle& handle,
                                  SpWideResMode mode,
                                  std::uint32_t slot,
                                  __nv_bfloat16* X,
                                  std::int32_t my_row0,
                                  std::int32_t T_own,
                                  const WideResWriteSpec& write_spec,
                                  const WideResReadSpec& r1,
                                  const WideResReadSpec& r2,
                                  __nv_bfloat16* defer_upd,
                                  const WideResWriteSpec* defer_write_spec,
                                  const SpWaitStripe* wait_stripes,
                                  std::uint32_t num_wait_stripes,
                                  std::uint32_t ag_trailer_slot,
                                  const __nv_bfloat16* local_upd_override,
                                  std::uint8_t* ag_tx_override) {
    if (T_own <= 0) return;
    if (X == nullptr) {
        throw std::invalid_argument("launch_tp2_sp_owner_wide_res: null X");
    }
    if ((mode == SpWideResMode::DeferWrite || mode == SpWideResMode::ApplyDeferred) &&
        defer_upd == nullptr) {
        throw std::invalid_argument("launch_tp2_sp_owner_wide_res: null defer_upd");
    }
    if (mode == SpWideResMode::ApplyDeferred && defer_write_spec == nullptr) {
        throw std::invalid_argument("launch_tp2_sp_owner_wide_res: null defer_write_spec");
    }

    WideResReadSpec eff_r1 = r1;
    WideResReadSpec eff_r2 = r2;
    if (eff_r1.read_logit == nullptr && eff_r2.read_logit != nullptr) {
        eff_r1 = eff_r2;
        eff_r2 = {};
    }
    const bool do_r1 = (eff_r1.read_logit != nullptr);
    const bool do_r2 = (eff_r2.read_logit != nullptr);

    const std::size_t row0_sz = static_cast<std::size_t>(my_row0);
    auto offset_read = [row0_sz](const WideResReadSpec& rs) -> WideResReadSpec {
        WideResReadSpec out = rs;
        if (out.out_bf16 != nullptr) out.out_bf16 += row0_sz * kWrHidden;
        if (out.out_q != nullptr) out.out_q += row0_sz * kWrHidden;
        if (out.out_s != nullptr) out.out_s += row0_sz * (kWrHidden / 32u);
        return out;
    };
    const WideResReadSpec r1_own = offset_read(eff_r1);
    const WideResReadSpec r2_own = offset_read(eff_r2);
    __nv_bfloat16* X_own         = X + row0_sz * kWrStreams * kWrHidden;

    const bool tp2 = (handle.world_size > 1);
    const __nv_bfloat16* tx_own = nullptr;
    const __nv_bfloat16* rx_own = nullptr;
    SpWaitResolved wait{};
    if (mode != SpWideResMode::ReadOnly) {
        if (tp2) {
            if (!is_valid_slot(slot)) {
                throw std::invalid_argument("launch_tp2_sp_owner_wide_res: invalid RDMA slot");
            }
            tx_own = handle.tx_buf_as<const __nv_bfloat16>(slot) + row0_sz * kWrHidden;
            rx_own = handle.rx_buf_as<const __nv_bfloat16>(slot) + row0_sz * kWrHidden;
            wait   = resolve_sp_waits(handle, wait_stripes, num_wait_stripes);
        } else {
            tx_own = (local_upd_override != nullptr) ? (local_upd_override + row0_sz * kWrHidden)
                                                     : nullptr;
            if (tx_own == nullptr) {
                throw std::invalid_argument(
                    "launch_tp2_sp_owner_wide_res: TP=1 write requires local_upd_override");
            }
        }
    }

    const std::uint32_t ag_bytes = static_cast<std::uint32_t>(T_own) * kSpMx8RowBytes;
    const bool want_ag_signal    = tp2 && (ag_trailer_slot != 0u);
    const bool r1_has_mxfp8      = (r1_own.out_q != nullptr) && (r1_own.out_s != nullptr);
    if (want_ag_signal && (!do_r1 || !r1_has_mxfp8 || ag_trailer_slot >= kSmallSlots)) {
        throw std::invalid_argument(
            "launch_tp2_sp_owner_wide_res: ag_trailer_slot requires valid small trailer slot and "
            "active r1 with non-null out_q and out_s");
    }
    std::uint8_t* ag_tx_base     = nullptr;
    if (want_ag_signal) {
        if (ag_bytes > kSpAuxSlotOffset) {
            throw std::invalid_argument("launch_tp2_sp_owner_wide_res: AG_MX8 exceeds 8 MiB");
        }
        ag_tx_base = handle.tx_buf_as<std::uint8_t>(kDsaPrefillExchangeSlot);
    } else if (ag_tx_override != nullptr) {
        ag_tx_base = ag_tx_override;
    }
    const bool pack_ag = (ag_tx_base != nullptr) && do_r1 && r1_has_mxfp8;

    const WideResWriteSpec defer_ws = defer_write_spec ? *defer_write_spec : WideResWriteSpec{};
    const auto grid                 = static_cast<unsigned int>(T_own);

    auto launch_one = [&]<int Mode, bool IsTp2, bool R1, bool R2, bool PackAg>() {
        tp2_sp_owner_wide_res_kernel<Mode, IsTp2, R1, R2, PackAg><<<grid, kWrThreads, 0, stream>>>(
            tx_own, rx_own, X_own, write_spec, r1_own, r2_own, defer_upd, defer_ws, wait,
            ag_tx_base);
        check_comm_launch(cudaGetLastError(), "tp2_sp_owner_wide_res_kernel");
    };

    auto dispatch_reads = [&]<int Mode, bool IsTp2>() {
        if (do_r1 && do_r2) {
            if (pack_ag) launch_one.template operator()<Mode, IsTp2, true, true, true>();
            else         launch_one.template operator()<Mode, IsTp2, true, true, false>();
        } else if (do_r1) {
            if (pack_ag) launch_one.template operator()<Mode, IsTp2, true, false, true>();
            else         launch_one.template operator()<Mode, IsTp2, true, false, false>();
        } else {
            launch_one.template operator()<Mode, IsTp2, false, false, false>();
        }
    };

    auto dispatch_mode = [&]<bool IsTp2>() {
        switch (mode) {
            case SpWideResMode::ReadOnly:
                dispatch_reads.template operator()<0, IsTp2>();
                break;
            case SpWideResMode::StandardWrite:
                dispatch_reads.template operator()<1, IsTp2>();
                break;
            case SpWideResMode::DeferWrite:
                dispatch_reads.template operator()<2, IsTp2>();
                break;
            case SpWideResMode::ApplyDeferred:
                dispatch_reads.template operator()<3, IsTp2>();
                break;
        }
    };

    if (tp2) dispatch_mode.template operator()<true>();
    else     dispatch_mode.template operator()<false>();

    if (want_ag_signal) {
        tp2_signal_stripes_range_kernel<<<1, 32, 0, stream>>>(
            handle, kDsaPrefillExchangeSlot, 0u, 1u, ag_bytes, ag_bytes, ag_trailer_slot, 1u);
        check_comm_launch(cudaGetLastError(), "tp2_signal_sp_ag_mx8");
    }
}

void launch_tp2_sp_ag_mx8_wait_unpack(cudaStream_t stream,
                                      const DeviceCommHandle& handle,
                                      std::uint32_t ag_trailer_slot,
                                      std::uint32_t seq_back,
                                      std::int32_t peer_row0,
                                      std::int32_t T_own,
                                      std::uint8_t* norm_a_q,
                                      std::uint8_t* norm_a_s) {
    if (T_own <= 0 || handle.world_size <= 1) return;
    if (!is_valid_slot(ag_trailer_slot) || norm_a_q == nullptr || norm_a_s == nullptr) {
        throw std::invalid_argument("launch_tp2_sp_ag_mx8_wait_unpack: invalid args");
    }
    const std::uint32_t ag_bytes = static_cast<std::uint32_t>(T_own) * kSpMx8RowBytes;
    if (ag_bytes > kSpAuxSlotOffset) {
        throw std::invalid_argument("launch_tp2_sp_ag_mx8_wait_unpack: exceeds 8 MiB");
    }
    const DualRailSplit sp = compute_dual_rail_split(
        ag_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
    const auto* tr_a = &handle.d_rx_trailer_a[ag_trailer_slot].seq;
    const auto* tr_b = sp.use_dual_rail ? &handle.d_rx_trailer_b[ag_trailer_slot].seq : nullptr;
    const auto* rx   = handle.rx_buf_as<const std::uint8_t>(kDsaPrefillExchangeSlot);
    const auto p0    = static_cast<std::size_t>(peer_row0);

    tp2_sp_ag_mx8_wait_unpack_kernel<true><<<static_cast<unsigned int>(T_own), 192, 0, stream>>>(
        rx, norm_a_q + p0 * kWrHidden, norm_a_s + p0 * (kWrHidden / 32u), tr_a, tr_b, handle.d_seq,
        ag_bytes, seq_back);
    check_comm_launch(cudaGetLastError(), "tp2_sp_ag_mx8_wait_unpack_kernel");
}

void launch_sp_ag_mx8_unpack_local(cudaStream_t stream,
                                   const std::uint8_t* packed_in,
                                   std::int32_t T_own,
                                   std::uint8_t* q_out,
                                   std::uint8_t* s_out) {
    if (T_own <= 0) return;
    tp2_sp_ag_mx8_wait_unpack_kernel<false><<<static_cast<unsigned int>(T_own), 192, 0, stream>>>(
        packed_in, q_out, s_out, nullptr, nullptr, nullptr, 0u, 0u);
    check_comm_launch(cudaGetLastError(), "tp2_sp_ag_mx8_wait_unpack_kernel(local)");
}

void launch_tp2_sp_y_lat_reduce_norm(cudaStream_t stream,
                                     const DeviceCommHandle& handle,
                                     std::uint32_t slot,
                                     std::int32_t T,
                                     std::uint32_t seq_back,
                                     __nv_bfloat16* y_lat_out,
                                     const float* y_lat_norm_w) {
    if (T <= 0 || handle.world_size <= 1) return;
    if (y_lat_out == nullptr) {
        throw std::invalid_argument("launch_tp2_sp_y_lat_reduce_norm: null y_lat_out");
    }
    const std::size_t mixer_elems = static_cast<std::size_t>(T) * kWrHidden;
    const std::uint32_t lat_bytes =
        static_cast<std::uint32_t>(static_cast<std::size_t>(T) * kWrLatent * sizeof(__nv_bfloat16));
    const std::uint32_t tr_lat = r1_trailer_latent(slot);
    const DualRailSplit lat_sp = compute_dual_rail_split(
        lat_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
    const auto* tr_a = &handle.d_rx_trailer_a[tr_lat].seq;
    const auto* tr_b = lat_sp.use_dual_rail ? &handle.d_rx_trailer_b[tr_lat].seq : nullptr;
    const auto* tx   = handle.tx_buf_as<const __nv_bfloat16>(slot) + mixer_elems;
    const auto* rx   = handle.rx_buf_as<const __nv_bfloat16>(slot) + mixer_elems;

    tp2_y_lat_reduce_norm_kernel<false><<<static_cast<unsigned int>(T), kWrLatVecsPerRow, 0, stream>>>(
        tx, rx, y_lat_out, y_lat_norm_w, tr_a, tr_b, handle.d_seq, lat_bytes, handle.world_size,
        handle.rank, seq_back);
    check_comm_launch(cudaGetLastError(), "tp2_y_lat_reduce_norm_kernel(sp)");
}

void launch_tp2_sp_db_wait_unpack(cudaStream_t stream,
                                  const DeviceCommHandle& handle,
                                  std::uint32_t db_slot,
                                  std::uint32_t seq_back,
                                  std::int32_t peer_row0,
                                  std::int32_t T_own,
                                  float* g_out,
                                  float* beta_out) {
    if (T_own <= 0 || handle.world_size <= 1) return;
    std::uint32_t beta_off    = 0u;
    std::uint32_t total_bytes = 0u;
    sp_db_exchange_layout(T_own, beta_off, total_bytes);
    if (!is_valid_slot(db_slot) || total_bytes > slot_capacity(db_slot)) {
        throw std::invalid_argument("launch_tp2_sp_db_wait_unpack: invalid db_slot or size");
    }
    const DualRailSplit sp = compute_dual_rail_split(
        total_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
    const auto* tr_a            = &handle.d_rx_trailer_a[db_slot].seq;
    const auto* tr_b            = sp.use_dual_rail ? &handle.d_rx_trailer_b[db_slot].seq : nullptr;
    const auto* rx              = handle.rx_buf_as<const std::uint8_t>(db_slot);
    const std::uint32_t g_vecs  = static_cast<std::uint32_t>(T_own) * 3u;  // 12 floats = 3 uint4
    const std::uint32_t b_vecs  = static_cast<std::uint32_t>(T_own) * 9u;  // 36 floats = 9 uint4
    const int grid              = bulk_grid_size(static_cast<std::size_t>(std::max(g_vecs, b_vecs)));
    const auto p0               = static_cast<std::size_t>(peer_row0);

    tp2_sp_db_wait_unpack_kernel<<<grid, kBulkThreads, 0, stream>>>(
        rx, beta_off, g_vecs, b_vecs, g_out + p0 * 12u, beta_out + p0 * 36u, tr_a, tr_b,
        handle.d_seq, total_bytes, seq_back);
    check_comm_launch(cudaGetLastError(), "tp2_sp_db_wait_unpack_kernel");
}

void launch_tp2_sp_aux_pack(cudaStream_t stream,
                            const DeviceCommHandle& handle,
                            const SpAuxPlan& plan) {
    if (plan.count <= 0 || plan.total_bytes == 0u || handle.world_size <= 1) return;
    if (plan.total_bytes > kDsaPrefillSlotBytes - kSpAuxSlotOffset) {
        throw std::invalid_argument("launch_tp2_sp_aux_pack: exceeds 8 MiB Region B");
    }
    auto* tx_aux = handle.tx_buf_as<std::uint8_t>(kDsaPrefillExchangeSlot) + kSpAuxSlotOffset;
    const int grid = bulk_grid_size(static_cast<std::size_t>(plan.total_bytes + 15u) >> 4);
    tp2_sp_aux_pack_kernel<<<grid, kBulkThreads, 0, stream>>>(plan, tx_aux);
    check_comm_launch(cudaGetLastError(), "tp2_sp_aux_pack_kernel");
}

void launch_tp2_sp_aux_publish(cudaStream_t stream,
                               const DeviceCommHandle& handle,
                               const SpAuxPlan& plan,
                               std::uint32_t aux_trailer_slot) {
    if (plan.count <= 0 || plan.total_bytes == 0u || handle.world_size <= 1) return;
    if (!is_valid_slot(aux_trailer_slot) ||
        plan.total_bytes > kDsaPrefillSlotBytes - kSpAuxSlotOffset) {
        throw std::invalid_argument("launch_tp2_sp_aux_publish: invalid slot or size");
    }
    tp2_signal_stripes_range_kernel<<<1, 32, 0, stream>>>(
        handle, kDsaPrefillExchangeSlot, kSpAuxSlotOffset, 1u, plan.total_bytes, plan.total_bytes,
        aux_trailer_slot, 1u);
    check_comm_launch(cudaGetLastError(), "tp2_signal_sp_aux");
}

void launch_tp2_sp_aux_wait_unpack(cudaStream_t stream,
                                   const DeviceCommHandle& handle,
                                   const SpAuxPlan& plan,
                                   std::uint32_t aux_trailer_slot,
                                   std::uint32_t seq_back) {
    if (plan.count <= 0 || plan.total_bytes == 0u || handle.world_size <= 1) return;
    if (!is_valid_slot(aux_trailer_slot) ||
        plan.total_bytes > kDsaPrefillSlotBytes - kSpAuxSlotOffset) {
        throw std::invalid_argument("launch_tp2_sp_aux_wait_unpack: invalid slot or size");
    }
    const DualRailSplit sp = compute_dual_rail_split(
        plan.total_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
    const auto* tr_a   = &handle.d_rx_trailer_a[aux_trailer_slot].seq;
    const auto* tr_b   = sp.use_dual_rail ? &handle.d_rx_trailer_b[aux_trailer_slot].seq : nullptr;
    const auto* rx_aux = handle.rx_buf_as<const std::uint8_t>(kDsaPrefillExchangeSlot) +
                         kSpAuxSlotOffset;
    const int grid = bulk_grid_size(static_cast<std::size_t>(plan.total_bytes + 15u) >> 4);
    tp2_sp_aux_wait_unpack_kernel<<<grid, kBulkThreads, 0, stream>>>(
        plan, rx_aux, tr_a, tr_b, handle.d_seq, seq_back);
    check_comm_launch(cudaGetLastError(), "tp2_sp_aux_wait_unpack_kernel");
}

} // namespace chonkengine::comm
