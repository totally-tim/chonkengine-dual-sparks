// Prefill / batched OCP MXFP4 Shortcut Latent MoE using Count-Aware Bimodal
// hardware-native W4A8 MXFP8 x MXFP4 Tensor Core GEMMs + 0.0000-KL Sparse w2_col
// FP16 Tensor Core Down (sm_120a / sm_121a):
//   1. moe_route -> idx[T*10], wts[T*10]
//   2. Count per expert -> 512-thread scan + bitonic sort + load-balanced batch emission:
//      - T <= 16:  Single-launch TM16 Up (128t, 4 CTAs/SM) + Sparse w2_col FP16 TC Down
//                  (256t, TileN=256, 128B/active-col coalesced loads; skips all zero cols!).
//                  Every expert has count <= T <= 16 (single tile -> bit-exact deterministic).
//      - T > 16:   Bimodal 3-Tier Count-Aware (STACK:0 warp-parallel LPT bin-packing):
//                  * Tier A Cold (1..16 rows):  TM16 Up + Sparse w2_col FP16 TC Down
//                  * Tier B Med  (17..64 rows): TM64 Up + Dense W4A8 Down
//                  * Tier C Hot  (> 64 rows):   HOT_128x128_BK64 (256t, 2 CTAs/SM,
//                    pre-unpacked sB + ldmatrix_x4 on A & B + ping-pong a_cur/a_nxt + uniform
//                    dead-row mr skipping + 2-step bv lookahead, L2-balanced LPT batches).
//   3. Quantize h_lat BF16 [T][768] -> MXFP8 (x_q, x_s) right into L2.
//   4. Up (exact ClampedRelu2 + register-direct MXFP8 quant) -> LIFO reverse-order Down
//      (4-shuffle 64B st.global.cs into contiguous ws.down) per batch to preserve L2 act_q hits.
//   5. Deterministic k=0..9 2-way pipelined SMEM-cached combine -> y_lat BF16 [T][768].

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/mma.cuh"
#include "kernels/common/mx_mma.cuh"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <atomic>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

constexpr int kE          = dims::kExperts;       // 512
constexpr int kTopK       = dims::kTopK;          // 10
constexpr int kLatent     = dims::kExpertLatent;  // 768
constexpr int kTileK      = 128;                  // Cold/Med: 4 x k32 block-scale steps
constexpr int kHotTileK   = 64;                   // Hot 128x128 W4A8: 2 x k32 block-scale steps
constexpr int kMaxBatches = 32;

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

bool moe_w4a8_use_ref() noexcept {
    static const bool use_ref = [] {
        const char* env = std::getenv("CHONKENGINE_MOE_W4A8_REF");
        return env != nullptr && env[0] == '1';
    }();
    return use_ref;
}

__device__ __forceinline__ std::int32_t warp_scan_excl_i32(std::int32_t v, int lane,
                                                           std::int32_t& warp_total) {
    std::int32_t x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const std::int32_t n = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += n;
    }
    warp_total = __shfl_sync(0xffffffffu, x, 31);
    return x - v;
}

// -----------------------------------------------------------------------------
// Grouping + STACK:0 3-Tier Count-Aware LPT Bin-Packed & Serpentine Batch Emission.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void moe_count_kernel(
    const std::int32_t* __restrict__ idx, std::int32_t num_pairs,
    std::int32_t* __restrict__ counts) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < num_pairs) atomicAdd(&counts[idx[i]], 1);
}

template <int ColdMax, int MedMax, int HotTileM, int MedBatches, int HotBatches>
__global__ __launch_bounds__(512) void moe_scan_tiers_kernel(
    const std::int32_t* __restrict__ counts, std::int32_t* __restrict__ offsets,
    std::int32_t* __restrict__ cursors, int4* __restrict__ tiles,
    std::int32_t* __restrict__ batch_base, std::int32_t* __restrict__ batch_tiles) {
    constexpr int kTotalSlots = 1 + MedBatches + HotBatches;
    static_assert(kTotalSlots <= kMaxBatches);
    static_assert(MedBatches >= 1 && HotBatches >= 1);

    const int e    = static_cast<int>(threadIdx.x);
    const int warp = e >> 5;
    const int lane = e & 31;

    __shared__ std::int32_t s_wp[16];
    __shared__ std::int32_t s_off[kE];
    __shared__ std::uint32_t s_key[kE];
    __shared__ std::uint8_t s_slot[kE];
    __shared__ std::int32_t s_slot_rows[kTotalSlots];
    __shared__ std::int32_t s_slot_nt[kTotalSlots];
    __shared__ std::int32_t s_slot_tcur[kTotalSlots];

    const std::int32_t c  = counts[e];
    std::int32_t wp_tot   = 0;
    const std::int32_t ep = warp_scan_excl_i32(c, lane, wp_tot);
    if (lane == 31) s_wp[warp] = wp_tot;
    if (e < kTotalSlots) {
        s_slot_rows[e] = 0;
        s_slot_nt[e]   = 0;
    }
    __syncthreads();

    if (warp == 0) {
        const std::int32_t vp = (lane < 16) ? s_wp[lane] : 0;
        std::int32_t gp_tot   = 0;
        const std::int32_t sp = warp_scan_excl_i32(vp, lane, gp_tot);
        if (lane < 16) s_wp[lane] = sp;
        if (lane == 0) offsets[kE] = gp_tot;
    }
    __syncthreads();

    const std::int32_t off = s_wp[warp] + ep;
    offsets[e]             = off;
    cursors[e]             = off;
    s_off[e]               = off;
    s_key[e] = (static_cast<std::uint32_t>(c) << 9) | static_cast<std::uint32_t>((kE - 1) - e);
    __syncthreads();

    for (int k = 2; k <= kE; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = e ^ j;
            if (ixj > e) {
                const std::uint32_t a = s_key[e];
                const std::uint32_t b = s_key[ixj];
                const bool want_desc  = ((e & k) == 0);
                if (want_desc ? (a < b) : (a > b)) {
                    s_key[e]   = b;
                    s_key[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    __shared__ int s_n_active;
    if (e == 0) {
        int n_active = 0;
        for (int r = 0; r < kE; ++r) {
            const std::int32_t cnt = static_cast<std::int32_t>(s_key[r] >> 9);
            if (cnt == 0) break;
            ++n_active;
            int slot        = 0;
            std::int32_t nt = 1;
            if (cnt <= ColdMax) {
                slot = 0;
                nt   = 1;
            } else if (cnt <= MedMax) {
                int best            = 1;
                std::int32_t best_r = s_slot_rows[1];
                for (int b = 1; b < MedBatches; ++b) {
                    if (s_slot_rows[1 + b] < best_r) {
                        best_r = s_slot_rows[1 + b];
                        best   = 1 + b;
                    }
                }
                slot = best;
                nt   = 1;
            } else {
                const int h0        = 1 + MedBatches;
                int best            = h0;
                std::int32_t best_r = s_slot_rows[h0];
                for (int b = 1; b < HotBatches; ++b) {
                    if (s_slot_rows[h0 + b] < best_r) {
                        best_r = s_slot_rows[h0 + b];
                        best   = h0 + b;
                    }
                }
                slot = best;
                nt   = (cnt + HotTileM - 1) / HotTileM;
            }
            s_slot[r] = static_cast<std::uint8_t>(slot);
            s_slot_rows[slot] += cnt;
            s_slot_nt[slot] += nt;
        }
        s_n_active = n_active;

        std::int32_t running = 0;
        for (int s = 0; s < kTotalSlots; ++s) {
            s_slot_tcur[s] = running;
            batch_base[s]  = running;
            batch_tiles[s] = s_slot_nt[s];
            running += s_slot_nt[s];
        }
    }
    __syncthreads();

    if (warp == 0 && lane < kTotalSlots) {
        const int n_act    = s_n_active;
        std::int32_t t_cur = s_slot_tcur[lane];
        std::int32_t a_cur = 0;
        const bool is_hot  = (lane >= 1 + MedBatches);
        for (int r = 0; r < n_act; ++r) {
            if (static_cast<int>(s_slot[r]) != lane) continue;
            const std::uint32_t key   = s_key[r];
            const std::int32_t cnt    = static_cast<std::int32_t>(key >> 9);
            const std::int32_t exp_id = (kE - 1) - static_cast<std::int32_t>(key & 511u);
            const std::int32_t p_beg  = s_off[exp_id];
            if (!is_hot) {
                tiles[t_cur++] = make_int4(exp_id, p_beg, cnt, a_cur);
            } else {
                const std::int32_t nt = (cnt + HotTileM - 1) / HotTileM;
                for (std::int32_t t = 0; t < nt; ++t) {
                    const std::int32_t sub_off = t * HotTileM;
                    const std::int32_t sub_cnt = min(HotTileM, cnt - sub_off);
                    tiles[t_cur++] =
                        make_int4(exp_id, p_beg + sub_off, sub_cnt, a_cur + sub_off);
                }
            }
            a_cur += cnt;
        }
    }
}

template <int TileM, int NumBatches>
__global__ __launch_bounds__(512) void moe_scan_serpentine_kernel(
    const std::int32_t* __restrict__ counts, std::int32_t* __restrict__ offsets,
    std::int32_t* __restrict__ cursors, int4* __restrict__ tiles,
    std::int32_t* __restrict__ batch_base, std::int32_t* __restrict__ batch_tiles) {
    constexpr int kGroups = kE / NumBatches;
    const int e           = static_cast<int>(threadIdx.x);
    const int warp        = e >> 5;
    const int lane        = e & 31;

    __shared__ std::int32_t s_wp[16];
    __shared__ std::int32_t s_off[kE];
    __shared__ std::uint32_t s_key[kE];

    const std::int32_t c  = counts[e];
    std::int32_t wp_tot   = 0;
    const std::int32_t ep = warp_scan_excl_i32(c, lane, wp_tot);
    if (lane == 31) s_wp[warp] = wp_tot;
    __syncthreads();

    if (warp == 0) {
        const std::int32_t vp = (lane < 16) ? s_wp[lane] : 0;
        std::int32_t gp_tot   = 0;
        const std::int32_t sp = warp_scan_excl_i32(vp, lane, gp_tot);
        if (lane < 16) s_wp[lane] = sp;
        if (lane == 0) offsets[kE] = gp_tot;
    }
    __syncthreads();

    const std::int32_t off = s_wp[warp] + ep;
    offsets[e]             = off;
    cursors[e]             = off;
    s_off[e]               = off;
    s_key[e] = (static_cast<std::uint32_t>(c) << 9) | static_cast<std::uint32_t>((kE - 1) - e);
    __syncthreads();

    for (int k = 2; k <= kE; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = e ^ j;
            if (ixj > e) {
                const std::uint32_t a = s_key[e];
                const std::uint32_t b = s_key[ixj];
                const bool want_desc  = ((e & k) == 0);
                if (want_desc ? (a < b) : (a > b)) {
                    s_key[e]   = b;
                    s_key[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    if (warp == 0) {
        std::int32_t my_nt = 0;
        if (lane < NumBatches) {
            for (int g = 0; g < kGroups; ++g) {
                const int r = (g & 1) ? (g * NumBatches + (NumBatches - 1 - lane))
                                      : (g * NumBatches + lane);
                const std::int32_t cnt = static_cast<std::int32_t>(s_key[r] >> 9);
                if (cnt == 0) break;
                my_nt += (cnt + TileM - 1) / TileM;
            }
        }
        std::int32_t tot_t         = 0;
        const std::int32_t my_base = warp_scan_excl_i32(my_nt, lane, tot_t);
        if (lane < NumBatches) {
            batch_base[lane]  = my_base;
            batch_tiles[lane] = my_nt;
            std::int32_t t_cur   = my_base;
            std::int32_t act_cur = 0;
            for (int g = 0; g < kGroups; ++g) {
                const int r = (g & 1) ? (g * NumBatches + (NumBatches - 1 - lane))
                                      : (g * NumBatches + lane);
                const std::uint32_t key = s_key[r];
                const std::int32_t cnt  = static_cast<std::int32_t>(key >> 9);
                if (cnt == 0) break;
                const std::int32_t exp_id = (kE - 1) - static_cast<std::int32_t>(key & 511u);
                const std::int32_t p_beg  = s_off[exp_id];
                const std::int32_t nt     = (cnt + TileM - 1) / TileM;
                for (std::int32_t t = 0; t < nt; ++t) {
                    const std::int32_t sub_off = t * TileM;
                    const std::int32_t sub_cnt = min(TileM, cnt - sub_off);
                    tiles[t_cur++] = make_int4(exp_id, p_beg + sub_off, sub_cnt, act_cur + sub_off);
                }
                act_cur += cnt;
            }
        }
    }
}

__global__ __launch_bounds__(256) void moe_scatter_pairs_kernel(
    const std::int32_t* __restrict__ idx, std::int32_t num_pairs,
    std::int32_t* __restrict__ cursors, std::int32_t* __restrict__ pair_token,
    std::int32_t* __restrict__ token_to_pair) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= num_pairs) return;
    const std::int32_t e   = idx[i];
    const std::int32_t pos = atomicAdd(&cursors[e], 1);
    pair_token[pos]        = i / kTopK;
    token_to_pair[i]       = pos;
}

// -----------------------------------------------------------------------------
// Swizzle, streaming memory, unpack, exact fast ClampedRelu2, {ByteId,0} MMA, transpose, ref MMA.
// -----------------------------------------------------------------------------
__device__ __forceinline__ int moe_swiz128(int row, int byte_col) {
    return byte_col ^ ((row & 7) << 4);
}

__device__ __forceinline__ int moe_swiz64(int row, int byte_col) {
    return byte_col ^ (((row >> 1) & 3) << 4);
}

__device__ __forceinline__ int moe_swiz_a16(int row, int half_col) {
    return half_col ^ (((row >> 2) & 1) << 3);
}

__device__ __forceinline__ int moe_swiz_b256(int k_row, int n_half) {
    return n_half ^ ((k_row & 7) << 3);
}

__device__ __forceinline__ uint4 moe_ld_nc256_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 moe_ld_nc256_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void moe_st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void moe_cp_async16_ca_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int src_sz   = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 ::"r"(dst), "l"(gmem), "r"(src_sz)
                 : "memory");
}

__device__ __forceinline__ void moe_cp_async16_cg_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int src_sz   = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 ::"r"(dst), "l"(gmem), "r"(src_sz)
                 : "memory");
}

__device__ __forceinline__ void moe_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void moe_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// Fast exact ClampedRelu2 (< 1 FP32 ULP / 0 BF16 ULP error vs tanhf everywhere):
//   - y < 0.25: 4-term odd Taylor avoids 1 - exp(-2y) cancellation near 0 (max err < 8e-8).
//   - y >= 0.25: (1 - __expf(-2y)) / (1 + __expf(-2y)) (well-conditioned, zero cancellation).
__device__ __forceinline__ float moe_exact_clamped_relu2_f32(float x) {
    if (x <= 0.0f) return 0.0f;
    const float y = x * (1.0f / dims::kClampedRelu2Max);
    float t;
    if (y < 0.25f) {
        const float y2 = y * y;
        t = y * fmaf(y2, fmaf(y2, fmaf(y2, -0.053968254f, 0.13333334f), -0.33333334f), 1.0f);
    } else {
        const float e = __expf(-2.0f * y);
        t             = __fdividef(1.0f - e, 1.0f + e);
    }
    const float c_bf16 = __bfloat162float(__float2bfloat16_rn(dims::kClampedRelu2Max * t));
    return c_bf16 * c_bf16;
}

__device__ __forceinline__ std::uint32_t moe_fast_unpack_e2m1x4(std::uint16_t raw16) {
    const std::uint32_t x = static_cast<std::uint32_t>(raw16);
    std::uint32_t spread;
    asm("prmt.b32 %0, %1, 0, 0x1100;" : "=r"(spread) : "r"(x));
    const std::uint32_t lo_s = spread << 2;
    const std::uint32_t hi_s = spread >> 2;
    std::uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(out) : "r"(lo_s), "r"(hi_s), "r"(0x3C003C00u));
    return out & 0x3C3C3C3Cu;
}

template <int ByteId>
__device__ __forceinline__ void moe_mma_w4a8_sf(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1,
    std::uint32_t scale_a, std::uint32_t scale_b) {
    static_assert(ByteId >= 0 && ByteId <= 3);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (ByteId == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
            "f32.e4m3.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b));
    } else if constexpr (ByteId == 1) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
            "f32.e4m3.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {1,0}, %11, {1,0};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b));
    } else if constexpr (ByteId == 2) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
            "f32.e4m3.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {2,0}, %11, {2,0};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
            "f32.e4m3.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {3,0}, %11, {3,0};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b));
    }
#endif
}

__device__ __forceinline__ void moe_transpose_4x4_u32(
    std::uint32_t p0, std::uint32_t p1, std::uint32_t p2, std::uint32_t p3, int tg,
    std::uint32_t& o0, std::uint32_t& o1, std::uint32_t& o2, std::uint32_t& o3) {
    const std::uint32_t x0 = __shfl_xor_sync(0xffffffffu, (tg & 2) ? p0 : p2, 2);
    const std::uint32_t x1 = __shfl_xor_sync(0xffffffffu, (tg & 2) ? p1 : p3, 2);
    const std::uint32_t v0 = (tg & 2) ? x0 : p0;
    const std::uint32_t v1 = (tg & 2) ? x1 : p1;
    const std::uint32_t v2 = (tg & 2) ? p2 : x0;
    const std::uint32_t v3 = (tg & 2) ? p3 : x1;
    const std::uint32_t y0 = __shfl_xor_sync(0xffffffffu, (tg & 1) ? v0 : v1, 1);
    const std::uint32_t y1 = __shfl_xor_sync(0xffffffffu, (tg & 1) ? v2 : v3, 1);
    o0                     = (tg & 1) ? y0 : v0;
    o1                     = (tg & 1) ? v1 : y0;
    o2                     = (tg & 1) ? y1 : v2;
    o3                     = (tg & 1) ? v3 : y1;
}

template <int TileM, int TileN>
__device__ __forceinline__ void w4a8_mma_step_ref(
    float& d0, float& d1, float& d2, float& d3,
    const std::uint8_t (&sA)[TileM][kTileK], const std::uint8_t (&sB)[TileN][kTileK / 2],
    std::uint8_t sa0_u8, std::uint8_t sa1_u8, std::uint8_t sb0_u8, std::uint8_t sb1_u8,
    int row0, int row1, int nb_row, int ks, int thr_in_g) {
    const int k_sub = ks * 32;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int ko = k_sub + half * 16;
        const std::uint16_t* a0p =
            reinterpret_cast<const std::uint16_t*>(&sA[row0][moe_swiz128(row0, ko + thr_in_g * 2)]);
        const std::uint16_t* a1p =
            reinterpret_cast<const std::uint16_t*>(&sA[row1][moe_swiz128(row1, ko + thr_in_g * 2)]);
        const std::uint16_t* a2p = reinterpret_cast<const std::uint16_t*>(
            &sA[row0][moe_swiz128(row0, ko + 8 + thr_in_g * 2)]);
        const std::uint16_t* a3p = reinterpret_cast<const std::uint16_t*>(
            &sA[row1][moe_swiz128(row1, ko + 8 + thr_in_g * 2)]);
        const std::uint32_t ra0 = mx::f16x2_from_e4m3x2(*a0p);
        const std::uint32_t ra1 = mx::f16x2_from_e4m3x2(*a1p);
        const std::uint32_t ra2 = mx::f16x2_from_e4m3x2(*a2p);
        const std::uint32_t ra3 = mx::f16x2_from_e4m3x2(*a3p);

        const std::uint8_t bb0 = sB[nb_row][moe_swiz64(nb_row, ks * 16 + half * 8 + thr_in_g)];
        const std::uint8_t bb1 = sB[nb_row][moe_swiz64(nb_row, ks * 16 + half * 8 + 4 + thr_in_g)];
        std::uint32_t rb0, rb1;
        mx::f16x2_from_e2m1x4(
            static_cast<std::uint16_t>(bb0) | (static_cast<std::uint16_t>(bb1) << 8), rb0, rb1);
        mma_f16(p0, p1, p2, p3, ra0, ra1, ra2, ra3, rb0, rb1);
    }
    const float sa0 = mx::ue8m0_to_f32(sa0_u8);
    const float sa1 = mx::ue8m0_to_f32(sa1_u8);
    const float sb0 = mx::ue8m0_to_f32(sb0_u8);
    const float sb1 = mx::ue8m0_to_f32(sb1_u8);
    d0 = fmaf(p0, sa0 * sb0, d0);
    d1 = fmaf(p1, sa0 * sb1, d1);
    d2 = fmaf(p2, sa1 * sb0, d2);
    d3 = fmaf(p3, sa1 * sb1, d3);
}

// =============================================================================
// PART 1: STREAMING COLD & MEDIUM TIER KERNELS (TileK = 128, {ByteId,0} scales)
// =============================================================================
template <int TileM, int TileN>
struct UpSmemLayout {
    alignas(16) std::uint8_t sA[2][TileM][kTileK];
    alignas(16) std::uint8_t sB[2][TileN][kTileK / 2];
    alignas(16) std::uint8_t sSA_all[TileM][24];
    alignas(16) std::uint8_t sSB_all[TileN][24];
    alignas(16) std::int32_t s_tok[TileM];
};

template <int TileM, int TileN, int WarpsM, int WarpsN, int MinBlocks, bool UseNativeW4A8,
          bool Blk8>
__global__ __launch_bounds__(WarpsM * WarpsN * 32, MinBlocks) void moe_prefill_up_w4a8_kernel(
    const std::uint8_t* __restrict__ x_q, const std::uint8_t* __restrict__ x_s,
    const std::uint8_t* __restrict__ w1, const std::uint8_t* __restrict__ w1_scale,
    const std::uint64_t* __restrict__ w1_scale_s2,
    const int4* __restrict__ tiles, const std::int32_t* __restrict__ batch_base,
    const std::int32_t* __restrict__ batch_tiles, std::int32_t batch_idx,
    const std::int32_t* __restrict__ pair_token, std::int32_t inter_dim,
    std::uint8_t* __restrict__ act_q, std::uint8_t* __restrict__ act_s) {
    constexpr int kThreads = WarpsM * WarpsN * 32;
    constexpr int kMReps   = TileM / (WarpsM * 16);
    constexpr int kHalfM   = WarpsM * 16;
    constexpr int kNTiles  = TileN / (WarpsN * 8);
    constexpr int kBLoads  = (TileN * 4) / kThreads;
    constexpr int kNumK    = kLatent / kTileK;  // 6
    static_assert(kMReps == 1 || kMReps == 2);
    static_assert(kNTiles == 4);
    static_assert((TileN * 4) % kThreads == 0);
    static_assert((TileN * 24) % 16 == 0);

    const std::int32_t local_tile = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t n_tiles    = batch_tiles[batch_idx];
    if (local_tile >= n_tiles) return;

    const int4 tile      = tiles[batch_base[batch_idx] + local_tile];
    const int expert     = tile.x;
    const int pair_begin = tile.y;
    const int count      = tile.z;
    const int act_begin  = tile.w;
    const int block_n    = static_cast<int>(blockIdx.x) * TileN;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp / WarpsN;
    const int warp_n   = warp % WarpsN;
    const int group_id = lane >> 2;
    const int thr_in_g = lane & 3;

    const bool has_hi    = (kMReps == 2) && (count > kHalfM);
    const bool active_m0 = (warp_m * 16 < count);
    const bool active_m1 = (kMReps == 2) && (kHalfM + warp_m * 16 < count);
    const int a_loads    = has_hi ? (TileM * 8) : (kHalfM * 8);

    extern __shared__ std::uint8_t raw_smem[];
    auto& smem = *reinterpret_cast<UpSmemLayout<TileM, TileN>*>(raw_smem);

    if (tid < TileM) {
        smem.s_tok[tid] = (tid < count) ? pair_token[pair_begin + tid] : -1;
    }
    __syncthreads();

    auto issue_cp_a = [&](int k0, int st) {
        for (int i = tid; i < a_loads; i += kThreads) {
            const int lr   = i >> 3;
            const int lc   = (i & 7) * 16;
            const int tok  = smem.s_tok[lr];
            const bool ok  = (tok >= 0);
            const void* gp = ok ? (x_q + static_cast<std::int64_t>(tok) * kLatent + k0 + lc) : x_q;
            moe_cp_async16_ca_zfill(&smem.sA[st][lr][moe_swiz128(lr, lc)], gp, ok);
        }
        moe_cp_async_commit();
    };

    auto load_b_reg = [&](int k0, uint4 (&bv)[kBLoads]) {
#pragma unroll
        for (int p = 0; p < kBLoads; ++p) {
            const int i = p * kThreads + tid;
            if constexpr (Blk8) {
                const int nt  = i >> 5;
                const int rem = i & 31;
                const int ks  = rem >> 3;
                const int r8  = rem & 7;
                const int kb  = (k0 >> 5) + ks;
                const std::int64_t wnt =
                    static_cast<std::int64_t>(expert) * (inter_dim >> 3) + (block_n >> 3) + nt;
                bv[p] = moe_ld_nc256_u4(w1 + (wnt * 24 + kb) * 128 + r8 * 16);
            } else {
                const int lr = i >> 2;
                const int lc = (i & 3) * 16;
                const std::int64_t wrow =
                    static_cast<std::int64_t>(expert) * inter_dim + block_n + lr;
                bv[p] = moe_ld_nc256_u4(w1 + wrow * 384 + (k0 >> 1) + lc);
            }
        }
    };

    auto store_b_smem = [&](int st, const uint4 (&bv)[kBLoads]) {
#pragma unroll
        for (int p = 0; p < kBLoads; ++p) {
            const int i = p * kThreads + tid;
            if constexpr (Blk8) {
                const int nt  = i >> 5;
                const int rem = i & 31;
                const int ks  = rem >> 3;
                const int r8  = rem & 7;
                const int lr  = (nt << 3) + r8;
                const int lc  = ks * 16;
                *reinterpret_cast<uint4*>(&smem.sB[st][lr][moe_swiz64(lr, lc)]) = bv[p];
            } else {
                const int lr = i >> 2;
                const int lc = (i & 3) * 16;
                *reinterpret_cast<uint4*>(&smem.sB[st][lr][moe_swiz64(lr, lc)]) = bv[p];
            }
        }
    };

    uint4 bv_cur[kBLoads], bv_nxt[kBLoads];
    load_b_reg(0, bv_cur);
    if (kNumK > 1) load_b_reg(kTileK, bv_nxt);
    issue_cp_a(0, 0);

    if (w1_scale_s2 != nullptr) {
        if (tid < TileN) {
            const std::int64_t row =
                static_cast<std::int64_t>(expert) * inter_dim + block_n + tid;
            const std::uint64_t s2 = __ldg(&w1_scale_s2[row]);
            if ((s2 & (1ULL << 56)) == 0ULL) {
                const std::uint8_t mn = static_cast<std::uint8_t>(s2 & 0xFFu);
#pragma unroll
                for (int kb = 0; kb < 24; ++kb) {
                    smem.sSB_all[tid][kb] =
                        static_cast<std::uint8_t>(mn + ((s2 >> (8 + (kb << 1))) & 3u));
                }
            } else {
                const auto* sr = reinterpret_cast<const std::uint64_t*>(w1_scale + row * 24);
                auto* dst      = reinterpret_cast<std::uint64_t*>(&smem.sSB_all[tid][0]);
                dst[0]         = __ldg(&sr[0]);
                dst[1]         = __ldg(&sr[1]);
                dst[2]         = __ldg(&sr[2]);
            }
        }
    } else {
        constexpr int kSbVecs = (TileN * 24) / 16;
        for (int i = tid; i < kSbVecs; i += kThreads) {
            const std::uint8_t* base =
                w1_scale + (static_cast<std::int64_t>(expert) * inter_dim + block_n) * 24;
            reinterpret_cast<uint4*>(&smem.sSB_all[0][0])[i] = moe_ld_nc256_u4(base + i * 16);
        }
    }
    const int sa_rows = has_hi ? TileM : kHalfM;
    const int sa_vecs = sa_rows * 3;
    for (int i = tid; i < sa_vecs; i += kThreads) {
        const int r   = i / 3;
        const int c8  = (i - r * 3) * 8;
        const int tok = smem.s_tok[r];
        *reinterpret_cast<uint2*>(&smem.sSA_all[r][c8]) =
            (tok >= 0) ? *reinterpret_cast<const uint2*>(
                             x_s + static_cast<std::int64_t>(tok) * 24 + c8)
                       : make_uint2(0u, 0u);
    }

    float acc[kMReps][kNTiles][4];
#pragma unroll
    for (int mr = 0; mr < kMReps; ++mr) {
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mr][nt][c] = 0.0f;
        }
    }

    store_b_smem(0, bv_cur);
    moe_cp_async_wait<0>();
    __syncthreads();

    int stage = 0;
    for (int k_idx = 0; k_idx < kNumK; ++k_idx) {
        const int next_stage = stage ^ 1;
        const int fetch_idx  = k_idx + 1;
        if (fetch_idx < kNumK) {
            issue_cp_a(fetch_idx * kTileK, next_stage);
            if (k_idx + 2 < kNumK) load_b_reg((k_idx + 2) * kTileK, bv_cur);
        }

        if (active_m0) {
            const int kb_base = k_idx * 4;
            const int m_base0 = warp_m * 16;
            const int m_base1 = kHalfM + m_base0;

            if constexpr (UseNativeW4A8) {
                const int row0_0 = m_base0 + group_id;
                const int sa_r0  = (thr_in_g & 1) ? (row0_0 + 8) : row0_0;
                const std::uint32_t sf_a0 =
                    *reinterpret_cast<const std::uint32_t*>(&smem.sSA_all[sa_r0][kb_base]);
                std::uint32_t sf_a1 = 0u;
                if constexpr (kMReps == 2) {
                    if (active_m1) {
                        const int row0_1 = m_base1 + group_id;
                        const int sa_r1  = (thr_in_g & 1) ? (row0_1 + 8) : row0_1;
                        sf_a1            = *reinterpret_cast<const std::uint32_t*>(
                            &smem.sSA_all[sa_r1][kb_base]);
                    }
                }
                std::uint32_t sf_b[kNTiles];
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    const int nb_row = warp_n * (kNTiles * 8) + nt * 8 + group_id;
                    sf_b[nt] =
                        *reinterpret_cast<const std::uint32_t*>(&smem.sSB_all[nb_row][kb_base]);
                }

                auto run_ks = [&]<int KS>() {
                    const int a_c  = KS * 32 + (lane >> 4) * 16;
                    const int a_r0 = m_base0 + (lane & 15);
                    std::uint32_t a0_0, a1_0, a2_0, a3_0;
                    ldmatrix_x4(a0_0, a1_0, a2_0, a3_0,
                                smem_addr(&smem.sA[stage][a_r0][moe_swiz128(a_r0, a_c)]));

                    [[maybe_unused]] std::uint32_t a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
                    if constexpr (kMReps == 2) {
                        if (active_m1) {
                            const int a_r1 = m_base1 + (lane & 15);
                            ldmatrix_x4(a0_1, a1_1, a2_1, a3_1,
                                        smem_addr(&smem.sA[stage][a_r1][moe_swiz128(a_r1, a_c)]));
                        }
                    }

#pragma unroll
                    for (int nt = 0; nt < kNTiles; ++nt) {
                        const int nb_row = warp_n * (kNTiles * 8) + nt * 8 + group_id;
                        const int cb0    = moe_swiz64(nb_row, KS * 16 + thr_in_g * 2);
                        const int cb1    = moe_swiz64(nb_row, KS * 16 + 8 + thr_in_g * 2);
                        const std::uint32_t b0 = moe_fast_unpack_e2m1x4(
                            *reinterpret_cast<const std::uint16_t*>(&smem.sB[stage][nb_row][cb0]));
                        const std::uint32_t b1 = moe_fast_unpack_e2m1x4(
                            *reinterpret_cast<const std::uint16_t*>(&smem.sB[stage][nb_row][cb1]));
                        moe_mma_w4a8_sf<KS>(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2],
                                            acc[0][nt][3], a0_0, a1_0, a2_0, a3_0, b0, b1, sf_a0,
                                            sf_b[nt]);
                        if constexpr (kMReps == 2) {
                            if (active_m1) {
                                moe_mma_w4a8_sf<KS>(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2],
                                                    acc[1][nt][3], a0_1, a1_1, a2_1, a3_1, b0, b1,
                                                    sf_a1, sf_b[nt]);
                            }
                        }
                    }
                };
                run_ks.template operator()<0>();
                run_ks.template operator()<1>();
                run_ks.template operator()<2>();
                run_ks.template operator()<3>();
            } else {
                const int row0_0 = m_base0 + group_id;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const std::uint8_t sa0 = smem.sSA_all[row0_0][kb_base + ks];
                    const std::uint8_t sa1 = smem.sSA_all[row0_0 + 8][kb_base + ks];
#pragma unroll
                    for (int nt = 0; nt < kNTiles; ++nt) {
                        const int nb_base      = warp_n * (kNTiles * 8) + nt * 8;
                        const int nb_row       = nb_base + group_id;
                        const std::uint8_t sb0 = smem.sSB_all[nb_base + thr_in_g * 2][kb_base + ks];
                        const std::uint8_t sb1 =
                            smem.sSB_all[nb_base + thr_in_g * 2 + 1][kb_base + ks];
                        w4a8_mma_step_ref<TileM, TileN>(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2],
                                                        acc[0][nt][3], smem.sA[stage],
                                                        smem.sB[stage], sa0, sa1, sb0, sb1, row0_0,
                                                        row0_0 + 8, nb_row, ks, thr_in_g);
                        if constexpr (kMReps == 2) {
                            if (active_m1) {
                                const int row0_1 = m_base1 + group_id;
                                w4a8_mma_step_ref<TileM, TileN>(
                                    acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                                    smem.sA[stage], smem.sB[stage],
                                    smem.sSA_all[row0_1][kb_base + ks],
                                    smem.sSA_all[row0_1 + 8][kb_base + ks], sb0, sb1, row0_1,
                                    row0_1 + 8, nb_row, ks, thr_in_g);
                            }
                        }
                    }
                }
            }
        }

        if (fetch_idx < kNumK) {
            store_b_smem(next_stage, bv_nxt);
#pragma unroll
            for (int p = 0; p < kBLoads; ++p) bv_nxt[p] = bv_cur[p];
            moe_cp_async_wait<0>();
            __syncthreads();
            stage = next_stage;
        }
    }

    const int col32 = block_n + warp_n * 32;
#pragma unroll
    for (int mr = 0; mr < kMReps; ++mr) {
        if (mr == 0 || has_hi) {
            const int om0 = mr * kHalfM + warp_m * 16 + group_id;
            const int om1 = om0 + 8;

            auto quant_store_row = [&](int om, int row_half) {
                const bool valid_row = (om < count);
                float vals[8];
                float local_max = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x0 = acc[mr][j][row_half * 2 + 0];
                    const float x1 = acc[mr][j][row_half * 2 + 1];
                    const float a  = UseNativeW4A8 ? moe_exact_clamped_relu2_f32(x0)
                                                   : mx::clamped_relu2_f32(x0, dims::kClampedRelu2Max);
                    const float b  = UseNativeW4A8 ? moe_exact_clamped_relu2_f32(x1)
                                                   : mx::clamped_relu2_f32(x1, dims::kClampedRelu2Max);
                    vals[j * 2 + 0] = valid_row ? a : 0.0f;
                    vals[j * 2 + 1] = valid_row ? b : 0.0f;
                    local_max       = fmaxf(local_max, fmaxf(vals[j * 2 + 0], vals[j * 2 + 1]));
                }
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

                float inv_sc          = 0.0f;
                const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_sc);

                std::uint32_t p[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float s0 = fminf(vals[j * 2 + 0] * inv_sc, 448.0f);
                    const float s1 = fminf(vals[j * 2 + 1] * inv_sc, 448.0f);
                    const std::uint32_t q0 = static_cast<std::uint8_t>(
                        __nv_cvt_float_to_fp8(s0, __NV_SATFINITE, __NV_E4M3));
                    const std::uint32_t q1 = static_cast<std::uint8_t>(
                        __nv_cvt_float_to_fp8(s1, __NV_SATFINITE, __NV_E4M3));
                    p[j] = q0 | (q1 << 8);
                }

                const std::uint32_t x0 =
                    __shfl_xor_sync(0xffffffffu, (thr_in_g & 1) ? p[0] : p[1], 1);
                const std::uint32_t x1 =
                    __shfl_xor_sync(0xffffffffu, (thr_in_g & 1) ? p[2] : p[3], 1);
                const std::uint32_t u0 =
                    (thr_in_g & 1) ? (x0 | (p[1] << 16)) : (p[0] | (x0 << 16));
                const std::uint32_t u1 =
                    (thr_in_g & 1) ? (x1 | (p[3] << 16)) : (p[2] | (x1 << 16));
                const std::uint32_t y      = __shfl_xor_sync(0xffffffffu, (thr_in_g & 2) ? u0 : u1, 2);
                const std::uint32_t out_lo = (thr_in_g & 2) ? y : u0;
                const std::uint32_t out_hi = (thr_in_g & 2) ? u1 : y;

                if (valid_row) {
                    const std::int64_t apair = static_cast<std::int64_t>(act_begin + om);
                    *reinterpret_cast<uint2*>(act_q + apair * inter_dim + col32 + thr_in_g * 8) =
                        make_uint2(out_lo, out_hi);
                    if (thr_in_g == 0) {
                        act_s[apair * (inter_dim >> 5) + (col32 >> 5)] = e8;
                    }
                }
            };
            quant_store_row(om0, 0);
            quant_store_row(om1, 1);
        }
    }
}

template <int TileM, int TileN, bool ScalePreload>
struct DownSmemLayout {
    alignas(16) std::uint8_t sA[2][TileM][kTileK];
    alignas(16) std::uint8_t sB[2][TileN][kTileK / 2];
    alignas(16) std::uint8_t sSA_all[ScalePreload ? TileM : 1][ScalePreload ? 64 : 1];
    alignas(16) std::uint8_t sSB_all[ScalePreload ? TileN : 1][ScalePreload ? 64 : 1];
    alignas(4) std::uint8_t sSA[ScalePreload ? 1 : 2][ScalePreload ? 1 : TileM][4];
    alignas(4) std::uint8_t sSB[ScalePreload ? 1 : 2][ScalePreload ? 1 : TileN][4];
};

template <int TileM, int TileN, int WarpsM, int WarpsN, int MinBlocks, bool UseNativeW4A8,
          bool Blk8, bool ScalePreload>
__global__ __launch_bounds__(WarpsM * WarpsN * 32, MinBlocks) void moe_prefill_down_w4a8_kernel(
    const std::uint8_t* __restrict__ act_q, const std::uint8_t* __restrict__ act_s,
    const std::uint8_t* __restrict__ w2, const std::uint8_t* __restrict__ w2_scale,
    const int4* __restrict__ tiles, const std::int32_t* __restrict__ batch_base,
    const std::int32_t* __restrict__ batch_tiles, std::int32_t batch_idx,
    std::int32_t inter_dim, __nv_bfloat16* __restrict__ down_out) {
    constexpr int kThreads = WarpsM * WarpsN * 32;
    constexpr int kMReps   = TileM / (WarpsM * 16);
    constexpr int kHalfM   = WarpsM * 16;
    constexpr int kNTiles  = TileN / (WarpsN * 8);
    constexpr int kBLoads  = (TileN * 4) / kThreads;
    static_assert(kMReps == 1 || kMReps == 2);
    static_assert(kNTiles == 4);
    static_assert(TileM <= kThreads && TileN <= kThreads);
    static_assert((TileN * 4) % kThreads == 0);

    const std::int32_t local_tile = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t n_tiles    = batch_tiles[batch_idx];
    if (local_tile >= n_tiles) return;

    // LIFO reverse tile order consumes the most recently written act_q tiles while hot in L2.
    const int4 tile      = tiles[batch_base[batch_idx] + (n_tiles - 1 - local_tile)];
    const int expert     = tile.x;
    const int pair_begin = tile.y;
    const int count      = tile.z;
    const int act_begin  = tile.w;
    const int block_n    = static_cast<int>(blockIdx.x) * TileN;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp / WarpsN;
    const int warp_n   = warp % WarpsN;
    const int group_id = lane >> 2;
    const int thr_in_g = lane & 3;

    const bool has_hi    = (kMReps == 2) && (count > kHalfM);
    const bool active_m0 = (warp_m * 16 < count);
    const bool active_m1 = (kMReps == 2) && (kHalfM + warp_m * 16 < count);
    const int a_loads    = has_hi ? (TileM * 8) : (kHalfM * 8);

    extern __shared__ std::uint8_t raw_smem[];
    auto& smem = *reinterpret_cast<DownSmemLayout<TileM, TileN, ScalePreload>*>(raw_smem);

    const int k_blocks_total = inter_dim >> 5;
    const int row_bytes      = inter_dim >> 1;
    const int num_k          = inter_dim >> 7;

    auto issue_cp_a = [&](int k0, int st) {
        for (int i = tid; i < a_loads; i += kThreads) {
            const int lr              = i >> 3;
            const int lc              = (i & 7) * 16;
            const bool ok             = (lr < count);
            const std::int64_t ap_row = static_cast<std::int64_t>(act_begin + lr);
            const void* gp            = ok ? (act_q + ap_row * inter_dim + k0 + lc) : act_q;
            moe_cp_async16_cg_zfill(&smem.sA[st][lr][moe_swiz128(lr, lc)], gp, ok);
        }
        moe_cp_async_commit();
    };

    auto load_b_reg = [&](int k0, uint4 (&bv)[kBLoads]) {
#pragma unroll
        for (int p = 0; p < kBLoads; ++p) {
            const int i = p * kThreads + tid;
            if constexpr (Blk8) {
                const int nt  = i >> 5;
                const int rem = i & 31;
                const int ks  = rem >> 3;
                const int r8  = rem & 7;
                const int kb  = (k0 >> 5) + ks;
                const std::int64_t wnt =
                    static_cast<std::int64_t>(expert) * (kLatent >> 3) + (block_n >> 3) + nt;
                bv[p] = moe_ld_nc256_u4(w2 + (wnt * k_blocks_total + kb) * 128 + r8 * 16);
            } else {
                const int lr = i >> 2;
                const int lc = (i & 3) * 16;
                const std::int64_t wrow =
                    static_cast<std::int64_t>(expert) * kLatent + block_n + lr;
                bv[p] = moe_ld_nc256_u4(w2 + wrow * row_bytes + (k0 >> 1) + lc);
            }
        }
    };

    auto store_b_smem = [&](int st, const uint4 (&bv)[kBLoads]) {
#pragma unroll
        for (int p = 0; p < kBLoads; ++p) {
            const int i = p * kThreads + tid;
            if constexpr (Blk8) {
                const int nt  = i >> 5;
                const int rem = i & 31;
                const int ks  = rem >> 3;
                const int r8  = rem & 7;
                const int lr  = (nt << 3) + r8;
                const int lc  = ks * 16;
                *reinterpret_cast<uint4*>(&smem.sB[st][lr][moe_swiz64(lr, lc)]) = bv[p];
            } else {
                const int lr = i >> 2;
                const int lc = (i & 3) * 16;
                *reinterpret_cast<uint4*>(&smem.sB[st][lr][moe_swiz64(lr, lc)]) = bv[p];
            }
        }
    };

    const bool owns_sa         = (!ScalePreload) && (tid < TileM);
    const bool owns_sb         = (!ScalePreload) && (tid < TileN);
    const bool sa_valid        = owns_sa && (tid < count);
    const std::int64_t sa_row  = static_cast<std::int64_t>(act_begin + tid);
    const std::int64_t sb_wrow = static_cast<std::int64_t>(expert) * kLatent + block_n + tid;

    auto ld_scale_reg = [&](int k0, std::uint32_t& sa_out, std::uint32_t& sb_out) {
        if constexpr (!ScalePreload) {
            const int kb0 = k0 >> 5;
            sa_out = sa_valid
                         ? __ldg(reinterpret_cast<const std::uint32_t*>(
                               act_s + sa_row * k_blocks_total + kb0))
                         : 0u;
            sb_out = owns_sb
                         ? __ldg(reinterpret_cast<const std::uint32_t*>(
                               w2_scale + sb_wrow * k_blocks_total + kb0))
                         : 0u;
        }
    };

    auto st_scale_reg = [&](int st, std::uint32_t sa_v, std::uint32_t sb_v) {
        if constexpr (!ScalePreload) {
            if (owns_sa) *reinterpret_cast<std::uint32_t*>(&smem.sSA[st][tid][0]) = sa_v;
            if (owns_sb) *reinterpret_cast<std::uint32_t*>(&smem.sSB[st][tid][0]) = sb_v;
        }
    };

    uint4 bv_cur[kBLoads], bv_nxt[kBLoads];
    load_b_reg(0, bv_cur);
    if (num_k > 1) load_b_reg(kTileK, bv_nxt);
    std::uint32_t sa0_r = 0u, sb0_r = 0u, sa_pend = 0u, sb_pend = 0u;
    ld_scale_reg(0, sa0_r, sb0_r);

    if constexpr (ScalePreload) {
        constexpr int kSbVecs = TileN * 4;
        for (int i = tid; i < kSbVecs; i += kThreads) {
            const int r   = i >> 2;
            const int c16 = (i & 3) * 16;
            const int gn  = block_n + r;
            *reinterpret_cast<uint4*>(&smem.sSB_all[r][c16]) = moe_ld_nc256_u4(
                w2_scale + (static_cast<std::int64_t>(expert) * kLatent + gn) * 64 + c16);
        }
        const int sa_rows = has_hi ? TileM : kHalfM;
        const int sa_vecs = sa_rows * 4;
        for (int i = tid; i < sa_vecs; i += kThreads) {
            const int r    = i >> 2;
            const int c16  = (i & 3) * 16;
            const bool ok  = (r < count);
            const void* gp = ok ? (act_s + static_cast<std::int64_t>(act_begin + r) * 64 + c16)
                                : act_s;
            moe_cp_async16_cg_zfill(&smem.sSA_all[r][c16], gp, ok);
        }
    }
    issue_cp_a(0, 0);

    float acc[kMReps][kNTiles][4];
#pragma unroll
    for (int mr = 0; mr < kMReps; ++mr) {
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mr][nt][c] = 0.0f;
        }
    }

    store_b_smem(0, bv_cur);
    st_scale_reg(0, sa0_r, sb0_r);
    moe_cp_async_wait<0>();
    __syncthreads();

    int stage = 0;
    for (int k_idx = 0; k_idx < num_k; ++k_idx) {
        const int next_stage = stage ^ 1;
        const int fetch_idx  = k_idx + 1;
        if (fetch_idx < num_k) {
            issue_cp_a(fetch_idx * kTileK, next_stage);
            if (k_idx + 2 < num_k) load_b_reg((k_idx + 2) * kTileK, bv_cur);
            ld_scale_reg(fetch_idx * kTileK, sa_pend, sb_pend);
        }

        if (active_m0) {
            const int kb_base = k_idx * 4;
            const int m_base0 = warp_m * 16;
            const int m_base1 = kHalfM + m_base0;

            if constexpr (UseNativeW4A8) {
                const int row0_0 = m_base0 + group_id;
                const int sa_r0  = (thr_in_g & 1) ? (row0_0 + 8) : row0_0;
                const std::uint32_t sf_a0 =
                    ScalePreload
                        ? *reinterpret_cast<const std::uint32_t*>(&smem.sSA_all[sa_r0][kb_base])
                        : *reinterpret_cast<const std::uint32_t*>(&smem.sSA[stage][sa_r0][0]);
                std::uint32_t sf_a1 = 0u;
                if constexpr (kMReps == 2) {
                    if (active_m1) {
                        const int row0_1 = m_base1 + group_id;
                        const int sa_r1  = (thr_in_g & 1) ? (row0_1 + 8) : row0_1;
                        sf_a1            = ScalePreload
                                               ? *reinterpret_cast<const std::uint32_t*>(
                                                     &smem.sSA_all[sa_r1][kb_base])
                                               : *reinterpret_cast<const std::uint32_t*>(
                                                     &smem.sSA[stage][sa_r1][0]);
                    }
                }
                std::uint32_t sf_b[kNTiles];
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    const int nb_row = warp_n * (kNTiles * 8) + nt * 8 + group_id;
                    sf_b[nt]         = ScalePreload
                                           ? *reinterpret_cast<const std::uint32_t*>(
                                                 &smem.sSB_all[nb_row][kb_base])
                                           : *reinterpret_cast<const std::uint32_t*>(
                                                 &smem.sSB[stage][nb_row][0]);
                }

                auto run_ks = [&]<int KS>() {
                    const int a_c  = KS * 32 + (lane >> 4) * 16;
                    const int a_r0 = m_base0 + (lane & 15);
                    std::uint32_t a0_0, a1_0, a2_0, a3_0;
                    ldmatrix_x4(a0_0, a1_0, a2_0, a3_0,
                                smem_addr(&smem.sA[stage][a_r0][moe_swiz128(a_r0, a_c)]));

                    [[maybe_unused]] std::uint32_t a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
                    if constexpr (kMReps == 2) {
                        if (active_m1) {
                            const int a_r1 = m_base1 + (lane & 15);
                            ldmatrix_x4(a0_1, a1_1, a2_1, a3_1,
                                        smem_addr(&smem.sA[stage][a_r1][moe_swiz128(a_r1, a_c)]));
                        }
                    }

#pragma unroll
                    for (int nt = 0; nt < kNTiles; ++nt) {
                        const int nb_row = warp_n * (kNTiles * 8) + nt * 8 + group_id;
                        const int cb0    = moe_swiz64(nb_row, KS * 16 + thr_in_g * 2);
                        const int cb1    = moe_swiz64(nb_row, KS * 16 + 8 + thr_in_g * 2);
                        const std::uint32_t b0 = moe_fast_unpack_e2m1x4(
                            *reinterpret_cast<const std::uint16_t*>(&smem.sB[stage][nb_row][cb0]));
                        const std::uint32_t b1 = moe_fast_unpack_e2m1x4(
                            *reinterpret_cast<const std::uint16_t*>(&smem.sB[stage][nb_row][cb1]));
                        moe_mma_w4a8_sf<KS>(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2],
                                            acc[0][nt][3], a0_0, a1_0, a2_0, a3_0, b0, b1, sf_a0,
                                            sf_b[nt]);
                        if constexpr (kMReps == 2) {
                            if (active_m1) {
                                moe_mma_w4a8_sf<KS>(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2],
                                                    acc[1][nt][3], a0_1, a1_1, a2_1, a3_1, b0, b1,
                                                    sf_a1, sf_b[nt]);
                            }
                        }
                    }
                };
                run_ks.template operator()<0>();
                run_ks.template operator()<1>();
                run_ks.template operator()<2>();
                run_ks.template operator()<3>();
            } else {
                const int row0_0 = m_base0 + group_id;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const std::uint8_t sa0 = ScalePreload ? smem.sSA_all[row0_0][kb_base + ks]
                                                          : smem.sSA[stage][row0_0][ks];
                    const std::uint8_t sa1 = ScalePreload ? smem.sSA_all[row0_0 + 8][kb_base + ks]
                                                          : smem.sSA[stage][row0_0 + 8][ks];
#pragma unroll
                    for (int nt = 0; nt < kNTiles; ++nt) {
                        const int nb_base      = warp_n * (kNTiles * 8) + nt * 8;
                        const int nb_row       = nb_base + group_id;
                        const std::uint8_t sb0 = ScalePreload
                                                     ? smem.sSB_all[nb_base + thr_in_g * 2]
                                                                   [kb_base + ks]
                                                     : smem.sSB[stage][nb_base + thr_in_g * 2][ks];
                        const std::uint8_t sb1 =
                            ScalePreload
                                ? smem.sSB_all[nb_base + thr_in_g * 2 + 1][kb_base + ks]
                                : smem.sSB[stage][nb_base + thr_in_g * 2 + 1][ks];
                        w4a8_mma_step_ref<TileM, TileN>(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2],
                                                        acc[0][nt][3], smem.sA[stage],
                                                        smem.sB[stage], sa0, sa1, sb0, sb1, row0_0,
                                                        row0_0 + 8, nb_row, ks, thr_in_g);
                        if constexpr (kMReps == 2) {
                            if (active_m1) {
                                const int row0_1         = m_base1 + group_id;
                                const std::uint8_t sa0_1 = ScalePreload
                                                               ? smem.sSA_all[row0_1][kb_base + ks]
                                                               : smem.sSA[stage][row0_1][ks];
                                const std::uint8_t sa1_1 =
                                    ScalePreload ? smem.sSA_all[row0_1 + 8][kb_base + ks]
                                                 : smem.sSA[stage][row0_1 + 8][ks];
                                w4a8_mma_step_ref<TileM, TileN>(
                                    acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                                    smem.sA[stage], smem.sB[stage], sa0_1, sa1_1, sb0, sb1, row0_1,
                                    row0_1 + 8, nb_row, ks, thr_in_g);
                            }
                        }
                    }
                }
            }
        }

        if (fetch_idx < num_k) {
            store_b_smem(next_stage, bv_nxt);
#pragma unroll
            for (int p = 0; p < kBLoads; ++p) bv_nxt[p] = bv_cur[p];
            st_scale_reg(next_stage, sa_pend, sb_pend);
            moe_cp_async_wait<0>();
            __syncthreads();
            stage = next_stage;
        }
    }

    const int col_base_warp = block_n + warp_n * 32;
#pragma unroll
    for (int mr = 0; mr < kMReps; ++mr) {
        if (mr == 0 || has_hi) {
            const int om0 = mr * kHalfM + warp_m * 16 + group_id;
            const int om1 = om0 + 8;

            auto store_row_bf16 = [&](int om, int row_half) {
                std::uint32_t p[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[mr][j][row_half * 2 + 0],
                                                                     acc[mr][j][row_half * 2 + 1]);
                    p[j]                    = *reinterpret_cast<const std::uint32_t*>(&b2);
                }
                std::uint32_t o0, o1, o2, o3;
                moe_transpose_4x4_u32(p[0], p[1], p[2], p[3], thr_in_g, o0, o1, o2, o3);
                if (om < count) {
                    const std::int64_t gpair = static_cast<std::int64_t>(pair_begin + om);
                    moe_st_cs_u4(down_out + gpair * kLatent + col_base_warp + thr_in_g * 8,
                                 make_uint4(o0, o1, o2, o3));
                }
            };
            store_row_bf16(om0, 0);
            store_row_bf16(om1, 1);
        }
    }
}

// =============================================================================
// PART 1B: 0.0000-KL SPARSE w2_col FP16 TENSOR CORE DOWN KERNEL (TileN = 256)
//          - Exploits Mistral 5 Nano's ~90-95% ClampedRelu2 sparsity to skip all
//            zero columns and zero k-blocks, reading ONLY active 128B cache lines
//            from existing w2_col (0 B extra VRAM!).
//          - Every E4M3 activation and every E2M1 weight converts losslessly into
//            FP16; UE8M0 scales are exact powers of 2 -> 0.0000 KL!
// =============================================================================
template <int TileM>
struct SparseDownSmemLayout {
    alignas(16) __half sB[16][256];      // 8192 B (16B XOR swizzled via moe_swiz_b256)
    alignas(16) __half sA[TileM][16];    // 512..2048 B (16B XOR swizzled via moe_swiz_a16)
    alignas(16) float s_sb[256];         // 1024 B
    alignas(16) std::uint32_t s_mask[128];  // 512 B (covers TP=2 64 & TP=1 128 k_blocks)
    alignas(16) float s_sa[TileM];       // 64..256 B
    alignas(16) std::uint8_t s_cols[32]; // 32 B
};

template <int TileM>
__global__ __launch_bounds__(256, (TileM <= 16) ? 3 : 2) void moe_prefill_sparse_down_tc_kernel(
    const std::uint8_t* __restrict__ act_q, const std::uint8_t* __restrict__ act_s,
    const std::uint8_t* __restrict__ w2_col, const std::uint8_t* __restrict__ w2_scale,
    const std::uint8_t* __restrict__ w2_col_scale,
    const std::uint8_t* __restrict__ w2_col_s2_base,
    const std::uint8_t* __restrict__ w2_col_s2_deltas,
    const std::uint32_t* __restrict__ w2_live_mask,
    const int4* __restrict__ tiles, const std::int32_t* __restrict__ batch_base,
    const std::int32_t* __restrict__ batch_tiles, std::int32_t batch_idx,
    std::int32_t inter_dim, __nv_bfloat16* __restrict__ down_out) {
    constexpr int kMReps = TileM / 16;  // 1, 2, or 4
    static_assert(TileM == 16 || TileM == 32 || TileM == 64);

    const std::int32_t local_tile = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t n_tiles    = batch_tiles[batch_idx];
    if (local_tile >= n_tiles) return;

    // LIFO reverse tile order consumes the most recently written act_q tiles while hot in L2!
    const int4 tile      = tiles[batch_base[batch_idx] + (n_tiles - 1 - local_tile)];
    const int expert     = tile.x;
    const int pair_begin = tile.y;
    const int count      = tile.z;
    const int act_begin  = tile.w;
    const int block_n    = static_cast<int>(blockIdx.x) * 256;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;   // 0..7 (each warp owns 32 N-cols = 4 x 8!)
    const int lane     = tid & 31;   // 0..31
    const int group_id = lane >> 2;  // 0..7
    const int thr_in_g = lane & 3;   // 0..3

    const int k_blocks = inter_dim >> 5;  // 64 (TP=2) or 128 (TP=1)
    const int kg4      = k_blocks >> 2;   // 16 or 32
    const int n_mr     = (count + 15) >> 4;

    __shared__ SparseDownSmemLayout<TileM> smem;

    // Preload w2_col_s2_base[expert][block_n + tid] ONCE into a register!
    const bool use_s2 = (w2_col_s2_base != nullptr && w2_col_s2_deltas != nullptr);
    const std::uint8_t base_b =
        use_s2 ? __ldg(&w2_col_s2_base[static_cast<std::int64_t>(expert) * kLatent + block_n + tid])
               : 0u;

    // Phase 1: 8-warp parallel union nonzero bitmask across `count` rows of L2-hot `act_q`.
    // 4 threads/k_block (uint2 = 8 B/thread -> 256 B coalesced per warp!).
    {
        const int sub4 = tid & 3;
        for (int kb = tid >> 2; kb < k_blocks; kb += 64) {
            std::uint32_t or_lo = 0u, or_hi = 0u;
            const std::uint8_t* col_base =
                act_q + static_cast<std::int64_t>(act_begin) * inter_dim + kb * 32 + sub4 * 8;
            for (int r = 0; r < count; ++r) {
                const uint2 v = *reinterpret_cast<const uint2*>(
                    col_base + static_cast<std::int64_t>(r) * inter_dim);
                or_lo |= (v.x & 0x7F7F7F7Fu);
                or_hi |= (v.y & 0x7F7F7F7Fu);
            }
            std::uint32_t m8 = 0u;
            if (or_lo & 0x0000007Fu) m8 |= 1u;
            if (or_lo & 0x00007F00u) m8 |= 2u;
            if (or_lo & 0x007F0000u) m8 |= 4u;
            if (or_lo & 0x7F000000u) m8 |= 8u;
            if (or_hi & 0x0000007Fu) m8 |= 16u;
            if (or_hi & 0x00007F00u) m8 |= 32u;
            if (or_hi & 0x007F0000u) m8 |= 64u;
            if (or_hi & 0x7F000000u) m8 |= 128u;
            std::uint32_t m32 = m8 << (sub4 * 8);
            m32 |= __shfl_xor_sync(0xffffffffu, m32, 1);
            m32 |= __shfl_xor_sync(0xffffffffu, m32, 2);
            if (sub4 == 0) {
                if (w2_live_mask != nullptr) {
                    m32 &= __ldg(&w2_live_mask[static_cast<std::int64_t>(expert) * k_blocks + kb]);
                }
                smem.s_mask[kb] = m32;
            }
        }
    }
    __syncthreads();

    float acc[kMReps][4][4];
#pragma unroll
    for (int mr = 0; mr < kMReps; ++mr) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mr][nt][c] = 0.0f;
        }
    }

    const std::uint8_t* w2_exp =
        w2_col + static_cast<std::int64_t>(expert) * inter_dim * (kLatent / 2) + (block_n >> 1);
    const std::uint8_t* w2s_row =
        w2_scale + (static_cast<std::int64_t>(expert) * kLatent + block_n + tid) * k_blocks;
    const std::uint8_t* del_exp =
        use_s2 ? (w2_col_s2_deltas + static_cast<std::int64_t>(expert) * kg4 * kLatent + block_n +
                  tid)
               : nullptr;
    const std::uint8_t* w2cs_exp =
        (!use_s2) ? (w2_col_scale + static_cast<std::int64_t>(expert) * k_blocks * kLatent +
                     block_n + tid)
                  : nullptr;

    const int col_grp = tid >> 4;  // 0..15 (active col slot in sB)
    const int n_grp   = tid & 15;  // 0..15 (16 N-dims = 8 packed E2M1 bytes)
    const int c_a     = tid & 15;
    const int kb_r    = lane & 15;
    const int nb0     = warp * 32 + ((lane >> 4) * 8);
    const int nb1     = nb0 + 16;

    // Phase 2: Loop over 4-block groups; skip empty groups & zero blocks completely!
    for (int g = 0; g < kg4; ++g) {
        const std::uint32_t m0 = smem.s_mask[g * 4 + 0];
        const std::uint32_t m1 = smem.s_mask[g * 4 + 1];
        const std::uint32_t m2 = smem.s_mask[g * 4 + 2];
        const std::uint32_t m3 = smem.s_mask[g * 4 + 3];
        if ((m0 | m1 | m2 | m3) == 0u) continue;

        const std::uint8_t del_b =
            use_s2 ? __ldg(del_exp + static_cast<std::int64_t>(g) * kLatent) : 0u;
        const std::uint32_t ms[4] = {m0, m1, m2, m3};

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const std::uint32_t m = ms[sub];
            if (m == 0u) continue;

            const int kb  = (g << 2) + sub;
            const int nnz = __popc(m);

            // Decode W2 scale for dim (block_n + tid) and act_s for rows 0..count-1.
            std::uint8_t e8;
            if (use_s2) {
                e8 = (base_b == 255u) ? __ldg(w2s_row + kb)
                                      : static_cast<std::uint8_t>(base_b + ((del_b >> (sub << 1)) & 3u));
            } else {
                e8 = __ldg(w2cs_exp + static_cast<std::int64_t>(kb) * kLatent);
            }
            smem.s_sb[tid] = mx::ue8m0_to_f32(e8);

            if (tid < TileM) {
                smem.s_sa[tid] =
                    (tid < count)
                        ? mx::ue8m0_to_f32(
                              __ldg(&act_s[static_cast<std::int64_t>(act_begin + tid) * k_blocks + kb]))
                        : 0.0f;
            }
            if (warp == 0) {
                if ((m >> lane) & 1u) {
                    const int pos    = __popc(m & ((1u << lane) - 1u));
                    smem.s_cols[pos] = static_cast<std::uint8_t>(lane);
                }
            }
            __syncthreads();

            float sb[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nc = warp * 32 + nt * 8 + thr_in_g * 2;
                sb[nt][0]    = smem.s_sb[nc + 0];
                sb[nt][1]    = smem.s_sb[nc + 1];
            }

            // Process up to 16 active columns per FP16 m16n8k16 TC pass (1 pass for nnz<=16, 2 for 17..32).
            for (int c0 = 0; c0 < nnz; c0 += 16) {
                const int ck = min(16, nnz - c0);

                // 1. Load ONLY active w2_col columns (128 B full cache line per active col!) -> sB.
                if (col_grp < ck) {
                    const int k_glob = kb * 32 + static_cast<int>(smem.s_cols[c0 + col_grp]);
                    const uint2 raw  = moe_ld_nc256_u2(
                        w2_exp + static_cast<std::int64_t>(k_glob) * (kLatent / 2) + n_grp * 8);
                    std::uint32_t f_lo[4], f_hi[4];
                    mx::f16x2_from_e2m1x8(raw.x, f_lo);
                    mx::f16x2_from_e2m1x8(raw.y, f_hi);
                    *reinterpret_cast<uint4*>(
                        &smem.sB[col_grp][moe_swiz_b256(col_grp, n_grp * 16 + 0)]) =
                        make_uint4(f_lo[0], f_lo[1], f_lo[2], f_lo[3]);
                    *reinterpret_cast<uint4*>(
                        &smem.sB[col_grp][moe_swiz_b256(col_grp, n_grp * 16 + 8)]) =
                        make_uint4(f_hi[0], f_hi[1], f_hi[2], f_hi[3]);
                } else {
                    *reinterpret_cast<uint4*>(
                        &smem.sB[col_grp][moe_swiz_b256(col_grp, n_grp * 16 + 0)]) =
                        make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(
                        &smem.sB[col_grp][moe_swiz_b256(col_grp, n_grp * 16 + 8)]) =
                        make_uint4(0u, 0u, 0u, 0u);
                }

                // 2. Load active E4M3 activations from L2-hot act_q -> lossless FP16 in sA.
                const int j_a = (c_a < ck) ? static_cast<int>(smem.s_cols[c0 + c_a]) : 0;
                for (int r = tid >> 4; r < n_mr * 16; r += 16) {
                    std::uint16_t h_bits = 0u;
                    if (r < count && c_a < ck) {
                        const std::uint8_t q =
                            act_q[static_cast<std::int64_t>(act_begin + r) * inter_dim + kb * 32 +
                                  j_a];
                        h_bits = static_cast<std::uint16_t>(
                            mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(q)) & 0xFFFFu);
                    }
                    *reinterpret_cast<std::uint16_t*>(&smem.sA[r][moe_swiz_a16(r, c_a)]) = h_bits;
                }
                __syncthreads();

                // 3. Load B fragments (2x ldmatrix_x4_t = 32 cols x 16 K, 0 bank conflicts!)
                std::uint32_t b0[4], b1[4];
                ldmatrix_x4_t(b0[0], b1[0], b0[1], b1[1],
                              smem_addr(&smem.sB[kb_r][moe_swiz_b256(kb_r, nb0)]));
                ldmatrix_x4_t(b0[2], b1[2], b0[3], b1[3],
                              smem_addr(&smem.sB[kb_r][moe_swiz_b256(kb_r, nb1)]));

                // 4. Exact FP16 TC m16n8k16 + exact power-of-2 UE8M0 scaling!
#pragma unroll
                for (int mr = 0; mr < kMReps; ++mr) {
                    if (mr < n_mr) {
                        const int a_r = mr * 16 + (lane & 15);
                        const int a_c = (lane >> 4) * 8;
                        std::uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3,
                                    smem_addr(&smem.sA[a_r][moe_swiz_a16(a_r, a_c)]));
                        const float sa0 = smem.s_sa[mr * 16 + group_id];
                        const float sa1 = smem.s_sa[mr * 16 + group_id + 8];
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                            mma_f16(p0, p1, p2, p3, a0, a1, a2, a3, b0[nt], b1[nt]);
                            acc[mr][nt][0] = fmaf(p0, sa0 * sb[nt][0], acc[mr][nt][0]);
                            acc[mr][nt][1] = fmaf(p1, sa0 * sb[nt][1], acc[mr][nt][1]);
                            acc[mr][nt][2] = fmaf(p2, sa1 * sb[nt][0], acc[mr][nt][2]);
                            acc[mr][nt][3] = fmaf(p3, sa1 * sb[nt][1], acc[mr][nt][3]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Phase 3: Coalesced 64B st.global.cs epilogue -> ws.down.
    const int col_base_warp = block_n + warp * 32;
#pragma unroll
    for (int mr = 0; mr < kMReps; ++mr) {
        if (mr < n_mr) {
            const int om0 = mr * 16 + group_id;
            const int om1 = om0 + 8;

            auto store_row_bf16 = [&](int om, int row_half) {
                std::uint32_t p[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[mr][j][row_half * 2 + 0],
                                                                     acc[mr][j][row_half * 2 + 1]);
                    p[j]                    = *reinterpret_cast<const std::uint32_t*>(&b2);
                }
                std::uint32_t o0, o1, o2, o3;
                moe_transpose_4x4_u32(p[0], p[1], p[2], p[3], thr_in_g, o0, o1, o2, o3);
                if (om < count) {
                    const std::int64_t gpair = static_cast<std::int64_t>(pair_begin + om);
                    moe_st_cs_u4(down_out + gpair * kLatent + col_base_warp + thr_in_g * 8,
                                 make_uint4(o0, o1, o2, o3));
                }
            };
            store_row_bf16(om0, 0);
            store_row_bf16(om1, 1);
        }
    }
}

// =============================================================================
// PART 2: COMPUTE-OPTIMAL HOT-EXPERT TIER C KERNELS (128x128x64, 256t, 2 CTAs/SM)
// =============================================================================
struct HotUpSmemLayout {
    alignas(16) std::uint8_t sA[2][128][kHotTileK];
    alignas(16) std::uint8_t sB[2][128][kHotTileK];
    alignas(16) std::uint8_t sSA_all[128][24];
    alignas(16) std::uint8_t sSB_all[128][24];
    alignas(16) std::int32_t s_tok[128];
};

__device__ __forceinline__ void unpack_and_store_b64(std::uint8_t (&sB)[128][kHotTileK], int lr,
                                                     int ks, uint4 raw) {
    const std::uint32_t u0 = moe_fast_unpack_e2m1x4(static_cast<std::uint16_t>(raw.x & 0xFFFFu));
    const std::uint32_t u1 = moe_fast_unpack_e2m1x4(static_cast<std::uint16_t>(raw.x >> 16));
    const std::uint32_t u2 = moe_fast_unpack_e2m1x4(static_cast<std::uint16_t>(raw.y & 0xFFFFu));
    const std::uint32_t u3 = moe_fast_unpack_e2m1x4(static_cast<std::uint16_t>(raw.y >> 16));
    const std::uint32_t u4 = moe_fast_unpack_e2m1x4(static_cast<std::uint16_t>(raw.z & 0xFFFFu));
    const std::uint32_t u5 = moe_fast_unpack_e2m1x4(static_cast<std::uint16_t>(raw.z >> 16));
    const std::uint32_t u6 = moe_fast_unpack_e2m1x4(static_cast<std::uint16_t>(raw.w & 0xFFFFu));
    const std::uint32_t u7 = moe_fast_unpack_e2m1x4(static_cast<std::uint16_t>(raw.w >> 16));
    *reinterpret_cast<uint4*>(&sB[lr][moe_swiz64(lr, ks * 32 + 0)])  = make_uint4(u0, u1, u2, u3);
    *reinterpret_cast<uint4*>(&sB[lr][moe_swiz64(lr, ks * 32 + 16)]) = make_uint4(u4, u5, u6, u7);
}

__device__ __forceinline__ void moe_hot_up_quant_store_row(
    const float (&acc_row)[4][4], int row_half, int om, int count, int act_begin, int inter_dim,
    int col32, int thr_in_g, std::uint8_t* __restrict__ act_q, std::uint8_t* __restrict__ act_s) {
    const bool valid_row = (om < count);
    float vals[8];
    float local_max = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a   = valid_row ? moe_exact_clamped_relu2_f32(acc_row[j][row_half * 2 + 0]) : 0.0f;
        const float b   = valid_row ? moe_exact_clamped_relu2_f32(acc_row[j][row_half * 2 + 1]) : 0.0f;
        vals[j * 2 + 0] = a;
        vals[j * 2 + 1] = b;
        local_max       = fmaxf(local_max, fmaxf(a, b));
    }
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

    float inv_sc          = 0.0f;
    const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_sc);

    std::uint32_t p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float s0 = fminf(vals[j * 2 + 0] * inv_sc, 448.0f);
        const float s1 = fminf(vals[j * 2 + 1] * inv_sc, 448.0f);
        const std::uint32_t q0 =
            static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s0, __NV_SATFINITE, __NV_E4M3));
        const std::uint32_t q1 =
            static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s1, __NV_SATFINITE, __NV_E4M3));
        p[j] = q0 | (q1 << 8);
    }

    const std::uint32_t x0     = __shfl_xor_sync(0xffffffffu, (thr_in_g & 1) ? p[0] : p[1], 1);
    const std::uint32_t x1     = __shfl_xor_sync(0xffffffffu, (thr_in_g & 1) ? p[2] : p[3], 1);
    const std::uint32_t u0     = (thr_in_g & 1) ? (x0 | (p[1] << 16)) : (p[0] | (x0 << 16));
    const std::uint32_t u1     = (thr_in_g & 1) ? (x1 | (p[3] << 16)) : (p[2] | (x1 << 16));
    const std::uint32_t y      = __shfl_xor_sync(0xffffffffu, (thr_in_g & 2) ? u0 : u1, 2);
    const std::uint32_t out_lo = (thr_in_g & 2) ? y : u0;
    const std::uint32_t out_hi = (thr_in_g & 2) ? u1 : y;

    if (valid_row) {
        const std::int64_t apair = static_cast<std::int64_t>(act_begin + om);
        *reinterpret_cast<uint2*>(act_q + apair * inter_dim + col32 + thr_in_g * 8) =
            make_uint2(out_lo, out_hi);
        if (thr_in_g == 0) {
            act_s[apair * (inter_dim >> 5) + (col32 >> 5)] = e8;
        }
    }
}

template <bool Blk8>
__global__ __launch_bounds__(256, 2) void moe_prefill_hot_up_128x128_kernel(
    const std::uint8_t* __restrict__ x_q, const std::uint8_t* __restrict__ x_s,
    const std::uint8_t* __restrict__ w1, const std::uint8_t* __restrict__ w1_scale,
    const std::uint64_t* __restrict__ w1_scale_s2,
    const int4* __restrict__ tiles, const std::int32_t* __restrict__ batch_base,
    const std::int32_t* __restrict__ batch_tiles, std::int32_t batch_idx,
    const std::int32_t* __restrict__ pair_token, std::int32_t inter_dim,
    std::uint8_t* __restrict__ act_q, std::uint8_t* __restrict__ act_s) {
    constexpr int kNumK = kLatent / kHotTileK;  // 12

    const std::int32_t local_tile = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t n_tiles    = batch_tiles[batch_idx];
    if (local_tile >= n_tiles) return;

    const int4 tile      = tiles[batch_base[batch_idx] + local_tile];
    const int expert     = tile.x;
    const int pair_begin = tile.y;
    const int count      = tile.z;
    const int act_begin  = tile.w;
    const int block_n    = static_cast<int>(blockIdx.x) * 128;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp >> 2;
    const int warp_n   = warp & 3;
    const int group_id = lane >> 2;
    const int thr_in_g = lane & 3;

    const bool has_mr1 = (count > 32);
    const bool has_mr2 = (count > 64);
    const bool has_mr3 = (count > 96);

    extern __shared__ std::uint8_t raw_smem[];
    auto& smem = *reinterpret_cast<HotUpSmemLayout*>(raw_smem);

    if (tid < 128) {
        smem.s_tok[tid] = (tid < count) ? pair_token[pair_begin + tid] : -1;
    }
    __syncthreads();

    auto issue_cp_a = [&](int k0, int st) {
        const int lr0   = tid >> 2;
        const int lc0   = (tid & 3) * 16;
        const int tok0  = smem.s_tok[lr0];
        const bool ok0  = (tok0 >= 0);
        const void* gp0 = ok0 ? (x_q + static_cast<std::int64_t>(tok0) * kLatent + k0 + lc0) : x_q;
        moe_cp_async16_ca_zfill(&smem.sA[st][lr0][moe_swiz64(lr0, lc0)], gp0, ok0);
        if (has_mr2) {
            const int lr1   = 64 + lr0;
            const int tok1  = smem.s_tok[lr1];
            const bool ok1  = (tok1 >= 0);
            const void* gp1 = ok1 ? (x_q + static_cast<std::int64_t>(tok1) * kLatent + k0 + lc0) : x_q;
            moe_cp_async16_ca_zfill(&smem.sA[st][lr1][moe_swiz64(lr1, lc0)], gp1, ok1);
        }
        moe_cp_async_commit();
    };

    auto load_b_reg = [&](int k0) -> uint4 {
        if constexpr (Blk8) {
            const int nt  = tid >> 4;
            const int rem = tid & 15;
            const int ks  = rem >> 3;
            const int r8  = rem & 7;
            const int kb  = (k0 >> 5) + ks;
            const std::int64_t wnt =
                static_cast<std::int64_t>(expert) * (inter_dim >> 3) + (block_n >> 3) + nt;
            return moe_ld_nc256_u4(w1 + (wnt * 24 + kb) * 128 + r8 * 16);
        } else {
            const int lr = tid >> 1;
            const int ks = tid & 1;
            const std::int64_t wrow =
                static_cast<std::int64_t>(expert) * inter_dim + block_n + lr;
            return moe_ld_nc256_u4(w1 + wrow * 384 + (k0 >> 1) + ks * 16);
        }
    };

    auto store_b_smem = [&](int st, uint4 raw) {
        if constexpr (Blk8) {
            const int nt  = tid >> 4;
            const int rem = tid & 15;
            const int ks  = rem >> 3;
            const int r8  = rem & 7;
            unpack_and_store_b64(smem.sB[st], (nt << 3) + r8, ks, raw);
        } else {
            unpack_and_store_b64(smem.sB[st], tid >> 1, tid & 1, raw);
        }
    };

    uint4 bv_cur = load_b_reg(0);
    uint4 bv_nxt = load_b_reg(kHotTileK);
    issue_cp_a(0, 0);

    if (w1_scale_s2 != nullptr) {
        if (tid < 128) {
            const std::int64_t row =
                static_cast<std::int64_t>(expert) * inter_dim + block_n + tid;
            const std::uint64_t s2 = __ldg(&w1_scale_s2[row]);
            if ((s2 & (1ULL << 56)) == 0ULL) {
                const std::uint8_t mn = static_cast<std::uint8_t>(s2 & 0xFFu);
#pragma unroll
                for (int kb = 0; kb < 24; ++kb) {
                    smem.sSB_all[tid][kb] =
                        static_cast<std::uint8_t>(mn + ((s2 >> (8 + (kb << 1))) & 3u));
                }
            } else {
                const auto* sr = reinterpret_cast<const std::uint64_t*>(w1_scale + row * 24);
                auto* dst      = reinterpret_cast<std::uint64_t*>(&smem.sSB_all[tid][0]);
                dst[0]         = __ldg(&sr[0]);
                dst[1]         = __ldg(&sr[1]);
                dst[2]         = __ldg(&sr[2]);
            }
        }
    } else {
        constexpr int kSbVecs = (128 * 24) / 16;
        if (tid < kSbVecs) {
            const std::uint8_t* base =
                w1_scale + (static_cast<std::int64_t>(expert) * inter_dim + block_n) * 24;
            reinterpret_cast<uint4*>(&smem.sSB_all[0][0])[tid] = moe_ld_nc256_u4(base + tid * 16);
        }
    }
    const int sa_lim = has_mr2 ? (128 * 3) : (64 * 3);
    for (int i = tid; i < sa_lim; i += 256) {
        const int r   = i / 3;
        const int c8  = (i - r * 3) * 8;
        const int tok = smem.s_tok[r];
        *reinterpret_cast<uint2*>(&smem.sSA_all[r][c8]) =
            (tok >= 0) ? *reinterpret_cast<const uint2*>(
                             x_s + static_cast<std::int64_t>(tok) * 24 + c8)
                       : make_uint2(0u, 0u);
    }

    float acc[4][4][4];
#pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mr][nt][c] = 0.0f;
        }
    }

    store_b_smem(0, bv_cur);
    moe_cp_async_wait<0>();
    __syncthreads();

    int stage = 0;
    for (int k_idx = 0; k_idx < kNumK; ++k_idx) {
        const int next_stage = stage ^ 1;
        const int fetch_idx  = k_idx + 1;
        if (fetch_idx < kNumK) {
            issue_cp_a(fetch_idx * kHotTileK, next_stage);
            if (k_idx + 2 < kNumK) bv_cur = load_b_reg((k_idx + 2) * kHotTileK);
        }

        const int kb_base = k_idx * 2;
        std::uint32_t sf_b[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nb_row = warp_n * 32 + nt * 8 + group_id;
            sf_b[nt]         = static_cast<std::uint32_t>(
                *reinterpret_cast<const std::uint16_t*>(&smem.sSB_all[nb_row][kb_base]));
        }

        auto run_ks = [&]<int KS>() {
            const int b_c  = KS * 32 + (((lane >> 3) & 1) * 16);
            const int b_r0 = warp_n * 32 + ((lane >> 4) * 8) + (lane & 7);
            const int b_r1 = b_r0 + 16;
            std::uint32_t b0[4], b1[4];
            ldmatrix_x4(b0[0], b1[0], b0[1], b1[1],
                        smem_addr(&smem.sB[stage][b_r0][moe_swiz64(b_r0, b_c)]));
            ldmatrix_x4(b0[2], b1[2], b0[3], b1[3],
                        smem_addr(&smem.sB[stage][b_r1][moe_swiz64(b_r1, b_c)]));

            const int a_c = KS * 32 + (lane >> 4) * 16;
            std::uint32_t a0[4], a1[4], sfa0, sfa1;
            auto load_a = [&](int mr, std::uint32_t (&af)[4], std::uint32_t& sfa) {
                const int m_base = mr * 32 + warp_m * 16;
                const int a_r    = m_base + (lane & 15);
                ldmatrix_x4(af[0], af[1], af[2], af[3],
                            smem_addr(&smem.sA[stage][a_r][moe_swiz64(a_r, a_c)]));
                const int row0 = m_base + group_id;
                const int sa_r = (thr_in_g & 1) ? (row0 + 8) : row0;
                sfa            = static_cast<std::uint32_t>(
                    *reinterpret_cast<const std::uint16_t*>(&smem.sSA_all[sa_r][kb_base]));
            };
            auto do_mma = [&](int mr_idx, const std::uint32_t (&af)[4], std::uint32_t sfa) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    moe_mma_w4a8_sf<KS>(acc[mr_idx][nt][0], acc[mr_idx][nt][1], acc[mr_idx][nt][2],
                                        acc[mr_idx][nt][3], af[0], af[1], af[2], af[3], b0[nt],
                                        b1[nt], sfa, sf_b[nt]);
                }
            };
            load_a(0, a0, sfa0);
            if (has_mr1) load_a(1, a1, sfa1);
            do_mma(0, a0, sfa0);
            if (has_mr1) {
                if (has_mr2) load_a(2, a0, sfa0);
                do_mma(1, a1, sfa1);
                if (has_mr2) {
                    if (has_mr3) load_a(3, a1, sfa1);
                    do_mma(2, a0, sfa0);
                    if (has_mr3) {
                        do_mma(3, a1, sfa1);
                    }
                }
            }
        };
        run_ks.template operator()<0>();
        run_ks.template operator()<1>();

        if (fetch_idx < kNumK) {
            store_b_smem(next_stage, bv_nxt);
            bv_nxt = bv_cur;
            moe_cp_async_wait<0>();
            __syncthreads();
            stage = next_stage;
        }
    }

    const int col32 = block_n + warp_n * 32;
#pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
        if (mr * 32 < count) {
            const int om0 = mr * 32 + warp_m * 16 + group_id;
            const int om1 = om0 + 8;
            moe_hot_up_quant_store_row(acc[mr], 0, om0, count, act_begin, inter_dim, col32,
                                       thr_in_g, act_q, act_s);
            moe_hot_up_quant_store_row(acc[mr], 1, om1, count, act_begin, inter_dim, col32,
                                       thr_in_g, act_q, act_s);
        }
    }
}

template <bool ScalePreload>
struct HotDownSmemLayout;

template <>
struct HotDownSmemLayout<true> {
    alignas(16) std::uint8_t sA[2][128][kHotTileK];
    alignas(16) std::uint8_t sB[2][128][kHotTileK];
    alignas(16) std::uint8_t sSA_all[128][64];
    alignas(16) std::uint8_t sSB_all[128][64];
};
static_assert(sizeof(HotDownSmemLayout<true>) == 49152u);

template <>
struct HotDownSmemLayout<false> {
    alignas(16) std::uint8_t sA[2][128][kHotTileK];
    alignas(16) std::uint8_t sB[2][128][kHotTileK];
    alignas(2) std::uint8_t sSA[2][128][2];
    alignas(2) std::uint8_t sSB[2][128][2];
};

template <bool Blk8, bool ScalePreload>
__global__ __launch_bounds__(256, 2) void moe_prefill_hot_down_128x128_kernel(
    const std::uint8_t* __restrict__ act_q, const std::uint8_t* __restrict__ act_s,
    const std::uint8_t* __restrict__ w2, const std::uint8_t* __restrict__ w2_scale,
    const int4* __restrict__ tiles, const std::int32_t* __restrict__ batch_base,
    const std::int32_t* __restrict__ batch_tiles, std::int32_t batch_idx,
    std::int32_t inter_dim, __nv_bfloat16* __restrict__ down_out) {
    const std::int32_t local_tile = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t n_tiles    = batch_tiles[batch_idx];
    if (local_tile >= n_tiles) return;

    // LIFO reverse tile order consumes the most recently written act_q tiles while hot in L2.
    const int4 tile      = tiles[batch_base[batch_idx] + (n_tiles - 1 - local_tile)];
    const int expert     = tile.x;
    const int pair_begin = tile.y;
    const int count      = tile.z;
    const int act_begin  = tile.w;
    const int block_n    = static_cast<int>(blockIdx.x) * 128;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp >> 2;
    const int warp_n   = warp & 3;
    const int group_id = lane >> 2;
    const int thr_in_g = lane & 3;

    const bool has_mr1 = (count > 32);
    const bool has_mr2 = (count > 64);
    const bool has_mr3 = (count > 96);

    extern __shared__ std::uint8_t raw_smem[];
    auto& smem = *reinterpret_cast<HotDownSmemLayout<ScalePreload>*>(raw_smem);

    const int k_blocks_total = inter_dim >> 5;
    const int row_bytes      = inter_dim >> 1;
    const int num_k          = inter_dim >> 6;  // 32 (TP=2) or 64 (TP=1)

    auto issue_cp_a = [&](int k0, int st) {
        const int lr0  = tid >> 2;
        const int lc0  = (tid & 3) * 16;
        const bool ok0 = (lr0 < count);
        const void* gp0 =
            ok0 ? (act_q + static_cast<std::int64_t>(act_begin + lr0) * inter_dim + k0 + lc0)
                : act_q;
        moe_cp_async16_cg_zfill(&smem.sA[st][lr0][moe_swiz64(lr0, lc0)], gp0, ok0);
        if (has_mr2) {
            const int lr1  = 64 + lr0;
            const bool ok1 = (lr1 < count);
            const void* gp1 =
                ok1 ? (act_q + static_cast<std::int64_t>(act_begin + lr1) * inter_dim + k0 + lc0)
                    : act_q;
            moe_cp_async16_cg_zfill(&smem.sA[st][lr1][moe_swiz64(lr1, lc0)], gp1, ok1);
        }
        moe_cp_async_commit();
    };

    auto load_b_reg = [&](int k0) -> uint4 {
        if constexpr (Blk8) {
            const int nt  = tid >> 4;
            const int rem = tid & 15;
            const int ks  = rem >> 3;
            const int r8  = rem & 7;
            const int kb  = (k0 >> 5) + ks;
            const std::int64_t wnt =
                static_cast<std::int64_t>(expert) * (kLatent >> 3) + (block_n >> 3) + nt;
            return moe_ld_nc256_u4(w2 + (wnt * k_blocks_total + kb) * 128 + r8 * 16);
        } else {
            const int lr = tid >> 1;
            const int ks = tid & 1;
            const std::int64_t wrow =
                static_cast<std::int64_t>(expert) * kLatent + block_n + lr;
            return moe_ld_nc256_u4(w2 + wrow * row_bytes + (k0 >> 1) + ks * 16);
        }
    };

    auto store_b_smem = [&](int st, uint4 raw) {
        if constexpr (Blk8) {
            const int nt  = tid >> 4;
            const int rem = tid & 15;
            const int ks  = rem >> 3;
            const int r8  = rem & 7;
            unpack_and_store_b64(smem.sB[st], (nt << 3) + r8, ks, raw);
        } else {
            unpack_and_store_b64(smem.sB[st], tid >> 1, tid & 1, raw);
        }
    };

    const bool owns_sa         = (!ScalePreload) && (tid < 128);
    const bool owns_sb         = (!ScalePreload) && (tid >= 128);
    const bool sa_valid        = owns_sa && (tid < count);
    const std::int64_t sa_row  = static_cast<std::int64_t>(act_begin + tid);
    const std::int64_t sb_wrow = static_cast<std::int64_t>(expert) * kLatent + block_n + (tid - 128);

    auto ld_scale16 = [&](int k0) -> std::uint16_t {
        if constexpr (!ScalePreload) {
            const int kb0 = k0 >> 5;
            if (sa_valid) {
                return __ldg(reinterpret_cast<const std::uint16_t*>(
                    act_s + sa_row * k_blocks_total + kb0));
            }
            if (owns_sb) {
                return __ldg(reinterpret_cast<const std::uint16_t*>(
                    w2_scale + sb_wrow * k_blocks_total + kb0));
            }
        }
        return 0u;
    };

    auto st_scale16 = [&](int st, std::uint16_t val) {
        if constexpr (!ScalePreload) {
            if (owns_sa) {
                *reinterpret_cast<std::uint16_t*>(&smem.sSA[st][tid][0]) = val;
            } else {
                *reinterpret_cast<std::uint16_t*>(&smem.sSB[st][tid - 128][0]) = val;
            }
        }
    };

    uint4 bv_cur           = load_b_reg(0);
    uint4 bv_nxt           = load_b_reg(kHotTileK);
    const std::uint16_t s0 = ld_scale16(0);
    std::uint16_t s_pend   = 0u;

    if constexpr (ScalePreload) {
        for (int i = tid; i < 512; i += 256) {
            const int r   = i >> 2;
            const int c16 = (i & 3) * 16;
            *reinterpret_cast<uint4*>(&smem.sSB_all[r][c16]) = moe_ld_nc256_u4(
                w2_scale + (static_cast<std::int64_t>(expert) * kLatent + block_n + r) * 64 + c16);
            if (r < 64 || has_mr2) {
                const bool ok  = (r < count);
                const void* gp = ok ? (act_s + static_cast<std::int64_t>(act_begin + r) * 64 + c16)
                                    : act_s;
                moe_cp_async16_cg_zfill(&smem.sSA_all[r][c16], gp, ok);
            }
        }
    }
    issue_cp_a(0, 0);

    float acc[4][4][4];
#pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mr][nt][c] = 0.0f;
        }
    }

    store_b_smem(0, bv_cur);
    st_scale16(0, s0);
    moe_cp_async_wait<0>();
    __syncthreads();

    int stage = 0;
    for (int k_idx = 0; k_idx < num_k; ++k_idx) {
        const int next_stage = stage ^ 1;
        const int fetch_idx  = k_idx + 1;
        if (fetch_idx < num_k) {
            issue_cp_a(fetch_idx * kHotTileK, next_stage);
            if (k_idx + 2 < num_k) bv_cur = load_b_reg((k_idx + 2) * kHotTileK);
            if constexpr (!ScalePreload) s_pend = ld_scale16(fetch_idx * kHotTileK);
        }

        const int kb_base = k_idx * 2;
        std::uint32_t sf_b[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nb_row = warp_n * 32 + nt * 8 + group_id;
            if constexpr (ScalePreload) {
                sf_b[nt] = static_cast<std::uint32_t>(
                    *reinterpret_cast<const std::uint16_t*>(&smem.sSB_all[nb_row][kb_base]));
            } else {
                sf_b[nt] = static_cast<std::uint32_t>(
                    *reinterpret_cast<const std::uint16_t*>(&smem.sSB[stage][nb_row][0]));
            }
        }

        auto run_ks = [&]<int KS>() {
            const int b_c  = KS * 32 + (((lane >> 3) & 1) * 16);
            const int b_r0 = warp_n * 32 + ((lane >> 4) * 8) + (lane & 7);
            const int b_r1 = b_r0 + 16;
            std::uint32_t b0[4], b1[4];
            ldmatrix_x4(b0[0], b1[0], b0[1], b1[1],
                        smem_addr(&smem.sB[stage][b_r0][moe_swiz64(b_r0, b_c)]));
            ldmatrix_x4(b0[2], b1[2], b0[3], b1[3],
                        smem_addr(&smem.sB[stage][b_r1][moe_swiz64(b_r1, b_c)]));

            const int a_c = KS * 32 + (lane >> 4) * 16;
            std::uint32_t a0[4], a1[4], sfa0, sfa1;
            auto load_a = [&](int mr, std::uint32_t (&af)[4], std::uint32_t& sfa) {
                const int m_base = mr * 32 + warp_m * 16;
                const int a_r    = m_base + (lane & 15);
                ldmatrix_x4(af[0], af[1], af[2], af[3],
                            smem_addr(&smem.sA[stage][a_r][moe_swiz64(a_r, a_c)]));
                const int row0 = m_base + group_id;
                const int sa_r = (thr_in_g & 1) ? (row0 + 8) : row0;
                if constexpr (ScalePreload) {
                    sfa = static_cast<std::uint32_t>(
                        *reinterpret_cast<const std::uint16_t*>(&smem.sSA_all[sa_r][kb_base]));
                } else {
                    sfa = static_cast<std::uint32_t>(
                        *reinterpret_cast<const std::uint16_t*>(&smem.sSA[stage][sa_r][0]));
                }
            };
            auto do_mma = [&](int mr_idx, const std::uint32_t (&af)[4], std::uint32_t sfa) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    moe_mma_w4a8_sf<KS>(acc[mr_idx][nt][0], acc[mr_idx][nt][1], acc[mr_idx][nt][2],
                                        acc[mr_idx][nt][3], af[0], af[1], af[2], af[3], b0[nt],
                                        b1[nt], sfa, sf_b[nt]);
                }
            };
            load_a(0, a0, sfa0);
            if (has_mr1) load_a(1, a1, sfa1);
            do_mma(0, a0, sfa0);
            if (has_mr1) {
                if (has_mr2) load_a(2, a0, sfa0);
                do_mma(1, a1, sfa1);
                if (has_mr2) {
                    if (has_mr3) load_a(3, a1, sfa1);
                    do_mma(2, a0, sfa0);
                    if (has_mr3) {
                        do_mma(3, a1, sfa1);
                    }
                }
            }
        };
        run_ks.template operator()<0>();
        run_ks.template operator()<1>();

        if (fetch_idx < num_k) {
            store_b_smem(next_stage, bv_nxt);
            bv_nxt = bv_cur;
            st_scale16(next_stage, s_pend);
            moe_cp_async_wait<0>();
            __syncthreads();
            stage = next_stage;
        }
    }

    const int col_base_warp = block_n + warp_n * 32;
#pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
        if (mr * 32 < count) {
            const int om0 = mr * 32 + warp_m * 16 + group_id;
            const int om1 = om0 + 8;

            auto store_row_bf16 = [&](int om, int row_half) {
                std::uint32_t p[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[mr][j][row_half * 2 + 0],
                                                                     acc[mr][j][row_half * 2 + 1]);
                    p[j]                    = *reinterpret_cast<const std::uint32_t*>(&b2);
                }
                std::uint32_t o0, o1, o2, o3;
                moe_transpose_4x4_u32(p[0], p[1], p[2], p[3], thr_in_g, o0, o1, o2, o3);
                if (om < count) {
                    const std::int64_t gpair = static_cast<std::int64_t>(pair_begin + om);
                    moe_st_cs_u4(down_out + gpair * kLatent + col_base_warp + thr_in_g * 8,
                                 make_uint4(o0, o1, o2, o3));
                }
            };
            store_row_bf16(om0, 0);
            store_row_bf16(om1, 1);
        }
    }
}

using UpKernelFn = void (*)(const std::uint8_t*, const std::uint8_t*, const std::uint8_t*,
                            const std::uint8_t*, const std::uint64_t*, const int4*,
                            const std::int32_t*, const std::int32_t*, std::int32_t,
                            const std::int32_t*, std::int32_t, std::uint8_t*, std::uint8_t*);

using DownKernelFn = void (*)(const std::uint8_t*, const std::uint8_t*, const std::uint8_t*,
                              const std::uint8_t*, const int4*, const std::int32_t*,
                              const std::int32_t*, std::int32_t, std::int32_t, __nv_bfloat16*);

using SparseDownKernelFn = void (*)(const std::uint8_t*, const std::uint8_t*, const std::uint8_t*,
                                    const std::uint8_t*, const std::uint8_t*, const std::uint8_t*,
                                    const std::uint8_t*, const std::uint32_t*, const int4*,
                                    const std::int32_t*, const std::int32_t*, std::int32_t,
                                    std::int32_t, __nv_bfloat16*);

struct TierKernelPair {
    UpKernelFn up_fn             = nullptr;
    DownKernelFn dn_fn           = nullptr;
    SparseDownKernelFn sparse_dn = nullptr;
    int threads                  = 256;
    std::size_t up_smem          = 0;
    std::size_t dn_smem          = 0;
};

template <typename Fn>
void moe_configure_smem_carveout(Fn fn, std::size_t bytes) {
    if (bytes >= 16u * 1024u) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
    }
    if (bytes >= 48u * 1024u) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(bytes)));
    }
}

template <int TileM, int TileN, int WarpsM, int WarpsN, int MinBlocks>
TierKernelPair select_stream_pair(bool use_ref, bool b1, bool b2, bool tp2, bool use_sparse_dn) {
    TierKernelPair p;
    p.threads = WarpsM * WarpsN * 32;
    p.up_smem = sizeof(UpSmemLayout<TileM, TileN>);
    p.dn_smem = tp2 ? sizeof(DownSmemLayout<TileM, TileN, true>)
                    : sizeof(DownSmemLayout<TileM, TileN, false>);
    if (!use_ref) {
        p.up_fn = b1 ? &moe_prefill_up_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, MinBlocks, true,
                                                   true>
                     : &moe_prefill_up_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, MinBlocks, true,
                                                   false>;
        if (tp2) {
            p.dn_fn = b2 ? &moe_prefill_down_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, MinBlocks,
                                                         true, true, true>
                         : &moe_prefill_down_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, MinBlocks,
                                                         true, false, true>;
        } else {
            p.dn_fn = b2 ? &moe_prefill_down_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, MinBlocks,
                                                         true, true, false>
                         : &moe_prefill_down_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, MinBlocks,
                                                         true, false, false>;
        }
        if constexpr (TileM == 16) {
            if (use_sparse_dn) {
                p.sparse_dn = &moe_prefill_sparse_down_tc_kernel<16>;
            }
        }
    } else {
        p.up_fn = b1 ? &moe_prefill_up_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, MinBlocks, false,
                                                   true>
                     : &moe_prefill_up_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, MinBlocks, false,
                                                   false>;
        if (tp2) {
            p.dn_fn = b2 ? &moe_prefill_down_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, MinBlocks,
                                                         false, true, true>
                         : &moe_prefill_down_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, MinBlocks,
                                                         false, false, true>;
        } else {
            p.dn_fn = b2 ? &moe_prefill_down_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, MinBlocks,
                                                         false, true, false>
                         : &moe_prefill_down_w4a8_kernel<TileM, TileN, WarpsM, WarpsN, MinBlocks,
                                                         false, false, false>;
        }
    }
    static std::atomic<std::uint64_t> configured_mask[16] = {};
    int dev                                               = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const int key             = (use_ref ? 8 : 0) | (b1 ? 4 : 0) | (b2 ? 2 : 0) | (tp2 ? 1 : 0);
    const std::uint64_t bit   = (dev >= 0 && dev < 64) ? (std::uint64_t{1} << dev) : 0u;
    const bool already_config = (bit != 0u) && ((configured_mask[key].load(std::memory_order_acquire) & bit) != 0u);
    if (!already_config) {
        moe_configure_smem_carveout(p.up_fn, p.up_smem);
        moe_configure_smem_carveout(p.dn_fn, p.dn_smem);
        if (bit != 0u) configured_mask[key].fetch_or(bit, std::memory_order_release);
    }
    return p;
}

TierKernelPair select_hot_pair(bool b1, bool b2, bool tp2) {
    TierKernelPair p;
    p.threads = 256;
    UpKernelFn uf   = b1 ? &moe_prefill_hot_up_128x128_kernel<true>
                         : &moe_prefill_hot_up_128x128_kernel<false>;
    DownKernelFn df = tp2 ? (b2 ? &moe_prefill_hot_down_128x128_kernel<true, true>
                                : &moe_prefill_hot_down_128x128_kernel<false, true>)
                          : (b2 ? &moe_prefill_hot_down_128x128_kernel<true, false>
                                : &moe_prefill_hot_down_128x128_kernel<false, false>);
    const std::size_t dsz =
        tp2 ? sizeof(HotDownSmemLayout<true>) : sizeof(HotDownSmemLayout<false>);
    static std::atomic<std::uint64_t> configured_mask[8] = {};
    int dev                                              = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const int key             = (b1 ? 4 : 0) | (b2 ? 2 : 0) | (tp2 ? 1 : 0);
    const std::uint64_t bit   = (dev >= 0 && dev < 64) ? (std::uint64_t{1} << dev) : 0u;
    const bool already_config = (bit != 0u) && ((configured_mask[key].load(std::memory_order_acquire) & bit) != 0u);
    if (!already_config) {
        moe_configure_smem_carveout(uf, sizeof(HotUpSmemLayout));
        moe_configure_smem_carveout(df, dsz);
        if (bit != 0u) configured_mask[key].fetch_or(bit, std::memory_order_release);
    }
    p.up_fn   = uf;
    p.up_smem = sizeof(HotUpSmemLayout);
    p.dn_fn   = df;
    p.dn_smem = dsz;
    return p;
}

__global__ __launch_bounds__(96) void moe_prefill_combine_kernel(
    const __nv_bfloat16* __restrict__ down, const std::int32_t* __restrict__ token_to_pair,
    const float* __restrict__ wts, __nv_bfloat16* __restrict__ y_lat_out) {
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int col        = tid * 8;

    __shared__ std::int32_t s_pair[kTopK];
    __shared__ float s_wt[kTopK];
    if (tid < kTopK) {
        s_pair[tid] = token_to_pair[t * kTopK + tid];
        s_wt[tid]   = wts[t * kTopK + tid];
    }
    __syncthreads();

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < kTopK; k += 2) {
        const std::int64_t p0    = static_cast<std::int64_t>(s_pair[k]);
        const std::int64_t p1    = static_cast<std::int64_t>(s_pair[k + 1]);
        const float w0           = s_wt[k];
        const float w1           = s_wt[k + 1];
        const uint4 raw0         = moe_ld_nc256_u4(down + p0 * kLatent + col);
        const uint4 raw1         = moe_ld_nc256_u4(down + p1 * kLatent + col);
        const __nv_bfloat162* q0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
        const __nv_bfloat162* q1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(q0[i]);
            sum[2 * i]      = fmaf(f0.x, w0, sum[2 * i]);
            sum[2 * i + 1]  = fmaf(f0.y, w0, sum[2 * i + 1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f1 = __bfloat1622float2(q1[i]);
            sum[2 * i]      = fmaf(f1.x, w1, sum[2 * i]);
            sum[2 * i + 1]  = fmaf(f1.y, w1, sum[2 * i + 1]);
        }
    }

    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(sum[i]);
    *reinterpret_cast<uint4*>(y_lat_out + t * kLatent + col) = *reinterpret_cast<const uint4*>(ob);
}

}  // namespace

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens, std::int32_t tp_size) {
    const std::int32_t inter    = dims::kExpertInter / tp_size;
    const std::size_t pairs     = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t max_tiles = pairs / 16 + kE + 1;
    return align256(pairs * sizeof(std::int32_t)) +                          // idx
           align256(pairs * sizeof(float)) +                                 // wts
           align256(kE * sizeof(std::int32_t)) +                             // counts
           align256((kE + 1) * sizeof(std::int32_t)) +                       // offsets
           align256(kE * sizeof(std::int32_t)) +                             // cursors
           align256(kMaxBatches * sizeof(std::int32_t)) +                    // batch_base
           align256(kMaxBatches * sizeof(std::int32_t)) +                    // batch_tiles
           align256(max_tiles * sizeof(int4)) +                              // tiles
           align256(pairs * sizeof(std::int32_t)) +                          // pair_token
           align256(pairs * sizeof(std::int32_t)) +                          // token_to_pair
           align256(static_cast<std::size_t>(max_tokens) * kLatent) +        // x_q
           align256(static_cast<std::size_t>(max_tokens) * (kLatent >> 5)) + // x_s
           align256(pairs * static_cast<std::size_t>(inter)) +               // act_q
           align256(pairs * static_cast<std::size_t>(inter >> 5)) +          // act_s
           align256(pairs * kLatent * sizeof(__nv_bfloat16));                // down
}

MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens,
                                               std::int32_t tp_size) {
    const std::int32_t inter    = dims::kExpertInter / tp_size;
    const std::size_t pairs     = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t max_tiles = pairs / 16 + kE + 1;
    auto* p                     = static_cast<std::uint8_t*>(base);
    MoePrefillWorkspace ws;
    auto take = [&](std::size_t bytes) -> void* {
        void* r = p;
        p += align256(bytes);
        return r;
    };
    ws.idx           = static_cast<std::int32_t*>(take(pairs * sizeof(std::int32_t)));
    ws.wts           = static_cast<float*>(take(pairs * sizeof(float)));
    ws.counts        = static_cast<std::int32_t*>(take(kE * sizeof(std::int32_t)));
    ws.offsets       = static_cast<std::int32_t*>(take((kE + 1) * sizeof(std::int32_t)));
    ws.cursors       = static_cast<std::int32_t*>(take(kE * sizeof(std::int32_t)));
    ws.batch_base    = static_cast<std::int32_t*>(take(kMaxBatches * sizeof(std::int32_t)));
    ws.batch_tiles   = static_cast<std::int32_t*>(take(kMaxBatches * sizeof(std::int32_t)));
    ws.tiles         = static_cast<int4*>(take(max_tiles * sizeof(int4)));
    ws.pair_token    = static_cast<std::int32_t*>(take(pairs * sizeof(std::int32_t)));
    ws.token_to_pair = static_cast<std::int32_t*>(take(pairs * sizeof(std::int32_t)));
    ws.x_q           = static_cast<std::uint8_t*>(take(static_cast<std::size_t>(max_tokens) * kLatent));
    ws.x_s           = static_cast<std::uint8_t*>(
        take(static_cast<std::size_t>(max_tokens) * (kLatent >> 5)));
    ws.act_q         = static_cast<std::uint8_t*>(take(pairs * static_cast<std::size_t>(inter)));
    ws.act_s         = static_cast<std::uint8_t*>(take(pairs * static_cast<std::size_t>(inter >> 5)));
    ws.down          = static_cast<__nv_bfloat16*>(take(pairs * kLatent * sizeof(__nv_bfloat16)));
    return ws;
}

void moe_prefill(const __nv_bfloat16* h_lat, const float* router_logits, const float* router_biases,
                 std::int32_t T, const Mxfp4Experts& experts, __nv_bfloat16* y_lat,
                 const MoePrefillWorkspace& ws, cudaStream_t stream) {
    if (T <= 0) return;
    if ((experts.inter_dim & 127) != 0) {
        throw std::invalid_argument("moe_prefill: inter_dim must be a multiple of 128");
    }
    const std::int32_t num_pairs = T * kTopK;
    const bool use_ref           = moe_w4a8_use_ref();
    const bool b1                = (experts.w1_blk8 != nullptr);
    const bool b2                = (experts.w2_blk8 != nullptr);
    const bool tp2               = (experts.inter_dim == 2048);
    const bool use_sparse_cold =
        !use_ref && (experts.w2_col != nullptr) &&
        ((experts.w2_col_s2_base != nullptr && experts.w2_col_s2_deltas != nullptr) ||
         experts.w2_col_scale != nullptr);

    moe_route(router_logits, router_biases, T, ws.idx, ws.wts, stream);
    CUDA_CHECK(cudaMemsetAsync(ws.counts, 0, kE * sizeof(std::int32_t), stream));
    moe_count_kernel<<<div_up(num_pairs, 256), 256, 0, stream>>>(ws.idx, num_pairs, ws.counts);
    quantize_activations_mxfp8(h_lat, T, kLatent, ws.x_q, ws.x_s, stream);

    const std::uint8_t* w1_ptr = b1 ? experts.w1_blk8 : experts.w1;
    const std::uint8_t* w2_ptr = b2 ? experts.w2_blk8 : experts.w2;
    const unsigned int up_nx   = div_up(experts.inter_dim, 128);
    const unsigned int dn_nx   = div_up(kLatent, 128);

    auto launch_slot = [&](const TierKernelPair& kp, int slot, std::int32_t max_tiles_y) {
        if (max_tiles_y <= 0) return;
        const dim3 grid_up(up_nx, static_cast<unsigned int>(max_tiles_y));
        kp.up_fn<<<grid_up, kp.threads, kp.up_smem, stream>>>(
            ws.x_q, ws.x_s, w1_ptr, experts.w1_scale, experts.w1_scale_s2, ws.tiles, ws.batch_base,
            ws.batch_tiles, slot, ws.pair_token, experts.inter_dim, ws.act_q, ws.act_s);
        if (kp.sparse_dn != nullptr) {
            const dim3 grid_sp(static_cast<unsigned int>(kLatent / 256),
                               static_cast<unsigned int>(max_tiles_y));
            kp.sparse_dn<<<grid_sp, 256, 0, stream>>>(
                ws.act_q, ws.act_s, experts.w2_col, experts.w2_scale, experts.w2_col_scale,
                experts.w2_col_s2_base, experts.w2_col_s2_deltas, experts.w2_live_mask, ws.tiles,
                ws.batch_base, ws.batch_tiles, slot, experts.inter_dim, ws.down);
        } else {
            const dim3 grid_dn(dn_nx, static_cast<unsigned int>(max_tiles_y));
            kp.dn_fn<<<grid_dn, kp.threads, kp.dn_smem, stream>>>(
                ws.act_q, ws.act_s, w2_ptr, experts.w2_scale, ws.tiles, ws.batch_base,
                ws.batch_tiles, slot, experts.inter_dim, ws.down);
        }
    };

    const TierKernelPair cold_kp =
        select_stream_pair<16, 128, 1, 4, 3>(use_ref, b1, b2, tp2, use_sparse_cold);

    if (T <= 16) {
        // Guaranteed count <= T <= 16 for every expert -> every Cold tile holds the entire
        // expert, so sparse_down's union bitmask is invariant to scatter atomic order.
        moe_scan_serpentine_kernel<16, 1><<<1, kE, 0, stream>>>(
            ws.counts, ws.offsets, ws.cursors, ws.tiles, ws.batch_base, ws.batch_tiles);
        moe_scatter_pairs_kernel<<<div_up(num_pairs, 256), 256, 0, stream>>>(
            ws.idx, num_pairs, ws.cursors, ws.pair_token, ws.token_to_pair);
        const std::int32_t max_y = std::min<std::int32_t>(num_pairs, kE);
        launch_slot(cold_kp, 0, max_y);
    } else {
        // Bimodal 3-Tier Count-Aware (T > 16):
        //   Tier A Cold (1..16 rows):  TM16 Up + 0.0000-KL Sparse w2_col FP16 TC Down
        //                              (always 1 tile/expert -> bit-exact deterministic!)
        //   Tier B Med  (17..64 rows): TM64 Up + Dense W4A8 Down
        //   Tier C Hot  (> 64 rows):   HOT_128x128 W4A8 (L2-balanced LPT batches)
        const int med_batches       = (T <= 512) ? 1 : ((T <= 2048) ? 2 : 1);
        const int hot_batches       = (T <= 512) ? 1 : ((T <= 2048) ? 2 : 4);
        const TierKernelPair med_kp =
            select_stream_pair<64, 128, 2, 4, 2>(use_ref, b1, b2, tp2, /*use_sparse_dn=*/false);
        const TierKernelPair hot_kp = use_ref ? med_kp : select_hot_pair(b1, b2, tp2);

        if (use_ref) {
            if (T <= 512) {
                moe_scan_tiers_kernel<16, 64, 64, 1, 1><<<1, kE, 0, stream>>>(
                    ws.counts, ws.offsets, ws.cursors, ws.tiles, ws.batch_base, ws.batch_tiles);
            } else if (T <= 2048) {
                moe_scan_tiers_kernel<16, 64, 64, 2, 2><<<1, kE, 0, stream>>>(
                    ws.counts, ws.offsets, ws.cursors, ws.tiles, ws.batch_base, ws.batch_tiles);
            } else {
                moe_scan_tiers_kernel<16, 64, 64, 1, 4><<<1, kE, 0, stream>>>(
                    ws.counts, ws.offsets, ws.cursors, ws.tiles, ws.batch_base, ws.batch_tiles);
            }
        } else if (T <= 512) {
            moe_scan_tiers_kernel<16, 64, 128, 1, 1><<<1, kE, 0, stream>>>(
                ws.counts, ws.offsets, ws.cursors, ws.tiles, ws.batch_base, ws.batch_tiles);
        } else if (T <= 2048) {
            moe_scan_tiers_kernel<16, 64, 128, 2, 2><<<1, kE, 0, stream>>>(
                ws.counts, ws.offsets, ws.cursors, ws.tiles, ws.batch_base, ws.batch_tiles);
        } else {
            moe_scan_tiers_kernel<16, 64, 128, 1, 4><<<1, kE, 0, stream>>>(
                ws.counts, ws.offsets, ws.cursors, ws.tiles, ws.batch_base, ws.batch_tiles);
        }
        moe_scatter_pairs_kernel<<<div_up(num_pairs, 256), 256, 0, stream>>>(
            ws.idx, num_pairs, ws.cursors, ws.pair_token, ws.token_to_pair);

        launch_slot(cold_kp, 0, std::min<std::int32_t>(num_pairs, kE));
        const std::int32_t max_med_y = std::min<std::int32_t>(kE, num_pairs / 17);
        for (int b = 0; b < med_batches; ++b) {
            launch_slot(med_kp, 1 + b, max_med_y);
        }

        if (T > 64) {
            const std::int32_t max_hot_rows = T + num_pairs / hot_batches;
            const std::int32_t div          = use_ref ? 32 : 64;
            const std::int32_t max_hot_y    = std::min<std::int32_t>(num_pairs, max_hot_rows / div + 2);
            for (int b = 0; b < hot_batches; ++b) {
                launch_slot(hot_kp, 1 + med_batches + b, max_hot_y);
            }
        }
    }

    moe_prefill_combine_kernel<<<static_cast<unsigned int>(T), 96, 0, stream>>>(
        ws.down, ws.token_to_pair, ws.wts, y_lat);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::kernels
