// OCP MXFP8 (E4M3FN + block-32 UE8M0) linear kernels for Mistral 5 Nano on Blackwell (sm_121a/sm_120a):
//   - Decode / small batch (T <= 16): bandwidth-saturated A16 GEMV/SIMT with evict-first weight loads
//   - Prefill / large batch (T > 16): dynamic MXFP8 activation quant + native Blackwell
//     mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0
//     Tensor Core GEMM (with exact BF16-widened MMA verification fallback via CHONKENGINE_MXFP8_REF=1).

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.cuh"
#include "kernels/common/math.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/linear/blood_ptx_kernels.h"
#include "kernels/linear/coalesced_mma.h"
#include "kernels/linear/hadamard.cuh"
#include "kernels/linear/linear.h"
#include "kernels/linear/linear_output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace chonkengine::kernels {

const char* linear_epilogue_name(LinearEpilogue epilogue) {
    switch (epilogue) {
    case LinearEpilogue::StoreBf16:    return "StoreBf16";
    case LinearEpilogue::StoreF32:     return "StoreF32";
    case LinearEpilogue::ClampedRelu2: return "ClampedRelu2";
    case LinearEpilogue::AddBf16:      return "AddBf16";
    }
    return "Unknown";
}

namespace {

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

bool mxfp8_use_ref_mma() noexcept {
    static const bool use_ref = [] {
        const char* env = std::getenv("CHONKENGINE_MXFP8_REF");
        return env != nullptr && env[0] == '1';
    }();
    return use_ref;
}

bool mxfp8_small_m_all() noexcept {
    static const bool enable_all = [] {
        const char* env = std::getenv("CHONKENGINE_MXFP8_SMALL_M_ALL");
        return env == nullptr || env[0] != '0';
    }();
    return enable_all;
}

constexpr int kMxfp8StreamKGrid = 96;
__device__ float g_mxfp8_sk_partials[kMxfp8StreamKGrid * 128 * 128];
__device__ std::uint32_t g_mxfp8_sk_ready[kMxfp8StreamKGrid];

bool claim_mxfp8_streamk_stream(cudaStream_t stream) noexcept {
    static std::atomic<std::uintptr_t> owner{0};
    const auto key     = reinterpret_cast<std::uintptr_t>(stream) + 1u;
    std::uintptr_t cur = owner.load(std::memory_order_acquire);
    if (cur == key) return true;
    if (cur == 0 && owner.compare_exchange_strong(cur, key, std::memory_order_acq_rel)) {
        return true;
    }
    return cur == key;
}

constexpr std::size_t kNvfp4HadBufElems = 32u * 6144u;
__device__ __nv_bfloat16 g_nvfp4_had_x[kNvfp4HadBufElems];

bool claim_nvfp4_had_stream(cudaStream_t stream) noexcept {
    static std::atomic<std::uintptr_t> owner{0};
    const auto key     = reinterpret_cast<std::uintptr_t>(stream) + 1u;
    std::uintptr_t cur = owner.load(std::memory_order_acquire);
    if (cur == key) return true;
    if (cur == 0 && owner.compare_exchange_strong(cur, key, std::memory_order_acq_rel)) {
        return true;
    }
    return cur == key;
}

template <int HBlock>
__global__ __launch_bounds__(256) void hadamard_rotate_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::int32_t k) {
    pdl_trigger();
    pdl_wait();
    src = pdl_coherent(src);
    const std::int32_t t        = static_cast<std::int32_t>(blockIdx.x);
    const int tid               = static_cast<int>(threadIdx.x);
    const int vecs_per_row      = k >> 3;
    const int sub_mask          = (HBlock >> 3) - 1;
    const __nv_bfloat16* x_row  = src + static_cast<std::int64_t>(t) * k;
    __nv_bfloat16* y_row        = dst + static_cast<std::int64_t>(t) * k;
    for (int v = tid; v < vecs_per_row; v += 256) {
        const uint4 raw             = *reinterpret_cast<const uint4*>(x_row + v * 8);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float vals[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f  = __bfloat1622float2(pairs[j]);
            vals[2 * j]     = f.x;
            vals[2 * j + 1] = f.y;
        }
        hadamard_transform_8_per_lane<HBlock>(vals, v & sub_mask);
        __nv_bfloat162 out2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out2[j] = __floats2bfloat162_rn(vals[2 * j], vals[2 * j + 1]);
        }
        *reinterpret_cast<uint4*>(y_row + v * 8) = *reinterpret_cast<const uint4*>(out2);
    }
}

void launch_hadamard_rotate_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst,
                                 std::int32_t tokens, std::int32_t k, int hblk,
                                 cudaStream_t stream) {
    if (hblk == 32) {
        CUDA_CHECK(pdl_launch(hadamard_rotate_bf16_kernel<32>, dim3(tokens), dim3(256), 0, stream,
                              src, dst, k));
    } else if (hblk == 64) {
        CUDA_CHECK(pdl_launch(hadamard_rotate_bf16_kernel<64>, dim3(tokens), dim3(256), 0, stream,
                              src, dst, k));
    } else {
        CUDA_CHECK(pdl_launch(hadamard_rotate_bf16_kernel<128>, dim3(tokens), dim3(256), 0, stream,
                              src, dst, k));
    }
}

__device__ __forceinline__ void mx_transpose_4x4_u32(std::uint32_t u0, std::uint32_t u1,
                                                     std::uint32_t u2, std::uint32_t u3,
                                                     int thr_in_g,
                                                     std::uint32_t& o0, std::uint32_t& o1,
                                                     std::uint32_t& o2, std::uint32_t& o3) {
    const std::uint32_t x0 = __shfl_xor_sync(0xffffffffu, (thr_in_g & 2) ? u0 : u2, 2);
    const std::uint32_t x1 = __shfl_xor_sync(0xffffffffu, (thr_in_g & 2) ? u1 : u3, 2);
    const std::uint32_t v0 = (thr_in_g & 2) ? x0 : u0;
    const std::uint32_t v1 = (thr_in_g & 2) ? x1 : u1;
    const std::uint32_t v2 = (thr_in_g & 2) ? u2 : x0;
    const std::uint32_t v3 = (thr_in_g & 2) ? u3 : x1;
    const std::uint32_t y0 = __shfl_xor_sync(0xffffffffu, (thr_in_g & 1) ? v0 : v1, 1);
    const std::uint32_t y1 = __shfl_xor_sync(0xffffffffu, (thr_in_g & 1) ? v2 : v3, 1);
    o0                     = (thr_in_g & 1) ? y0 : v0;
    o1                     = (thr_in_g & 1) ? v1 : y0;
    o2                     = (thr_in_g & 1) ? y1 : v2;
    o3                     = (thr_in_g & 1) ? v3 : y1;
}

// -----------------------------------------------------------------------------
// 1. Dynamic BF16 -> OCP MXFP8 activation quantization (block-32 UE8M0).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void quantize_act_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t tokens, std::int32_t k,
    std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales) {
    // Each warp of 32 threads quantizes 8 blocks of 32 elements (4 threads per 32-element block,
    // each thread owns 8 contiguous BF16 values = 1 uint4 load).
    const std::int32_t blocks_per_row = k >> 5;
    const std::int64_t total_blocks   = static_cast<std::int64_t>(tokens) * blocks_per_row;
    const std::int64_t blk_id         = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 2) +
                                        static_cast<std::int64_t>(threadIdx.x >> 2);
    if (blk_id >= total_blocks) return;

    const int sub                     = static_cast<int>(threadIdx.x) & 3;
    const std::int64_t base           = blk_id * 32 + sub * 8;
    const uint4 raw                   = *reinterpret_cast<const uint4*>(x + base);
    const __nv_bfloat162* pairs       = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float vals[8];
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        vals[2 * i]     = f.x;
        vals[2 * i + 1] = f.y;
        local_max       = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

    float inv_scale = 0.0f;
    const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_scale);

    std::uint8_t q8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float s = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        q8[i] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
    }
    *reinterpret_cast<uint2*>(codes + base) = *reinterpret_cast<const uint2*>(q8);
    if (sub == 0) {
        scales[blk_id] = e8;
    }
}

__device__ __forceinline__ uint4 ld_mxfp8_u4(const void* p, std::uint64_t pol) {
    uint4 v;
    if constexpr (l2::hinted<l2::Evict::first>) {
        asm volatile(
            "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    }
    return v;
}

// -----------------------------------------------------------------------------
// 2. Decode / small-batch OCP MXFP8 A16 GEMV (T <= 8).
//    PDL weight preload (first kb issued before pdl_wait()) + software-pipelined
//    next-kb weight fetch + dual-accumulator FMA ILP + coalesced 512B/warp bursts.
// -----------------------------------------------------------------------------
template <int Tokens, int RowsPerWarp, int RowWarps, int KSplit, class Output, bool FullTokens>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void mxfp8_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::int32_t n, std::int32_t k,
    std::int32_t live_tokens, Output output) {
    if constexpr (FullTokens) live_tokens = Tokens;

    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int row_warp  = warp / KSplit;
    const int k_slice   = warp % KSplit;
    const int cta_row_base = static_cast<int>(blockIdx.x) * RowWarps * RowsPerWarp;
    if (detail::head_tile_inactive(output, cta_row_base, RowWarps * RowsPerWarp)) return;
    const int row_base = cta_row_base + row_warp * RowsPerWarp;

    pdl_trigger();

    const std::int32_t k_blocks = k >> 5;  // number of 32-element blocks
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();
    const int blk_in_warp       = lane >> 1;  // 0..15 (2 lanes share one 32-elem MXFP8 block)
    const int half              = lane & 1;   // 0: [0..15], 1: [16..31] -> 100% coalesced 512B/warp!
    const std::int32_t kb_step  = KSplit * 16;

    // Preload first K-tile weights & scales BEFORE pdl_wait() so DRAM fetch overlaps predecessor tail!
    std::int32_t kb_cur = k_slice * 16 + blk_in_warp;
    uint4 w_cur[RowsPerWarp];
    float sc_cur[RowsPerWarp];
    if (kb_cur < k_blocks) {
        const std::int64_t k_off0 = static_cast<std::int64_t>(kb_cur) * 32 + half * 16;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
            if (row < n) {
                w_cur[r]  = ld_mxfp8_u4(codes + static_cast<std::int64_t>(row) * k + k_off0, pol);
                sc_cur[r] = mx::ue8m0_to_f32(scales[static_cast<std::int64_t>(row) * k_blocks + kb_cur]);
            } else {
                w_cur[r]  = make_uint4(0u, 0u, 0u, 0u);
                sc_cur[r] = 0.0f;
            }
        }
    }

    pdl_wait();
    x = pdl_coherent(x);

    float acc[RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
    }

    // Software-pipelined K-loop: issue next kb's weight loads before computing current kb's dots!
    for (std::int32_t kb = kb_cur; kb < k_blocks; kb += kb_step) {
        const std::int64_t k_off = static_cast<std::int64_t>(kb) * 32 + half * 16;
        const std::int32_t kb_nx = kb + kb_step;

        uint4 w_next[RowsPerWarp];
        float sc_next[RowsPerWarp];
        if (kb_nx < k_blocks) {
            const std::int64_t k_off_nx = static_cast<std::int64_t>(kb_nx) * 32 + half * 16;
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::int32_t row = row_base + r;
                if (row < n) {
                    w_next[r]  = ld_mxfp8_u4(codes + static_cast<std::int64_t>(row) * k + k_off_nx, pol);
                    sc_next[r] = mx::ue8m0_to_f32(scales[static_cast<std::int64_t>(row) * k_blocks + kb_nx]);
                } else {
                    w_next[r]  = make_uint4(0u, 0u, 0u, 0u);
                    sc_next[r] = 0.0f;
                }
            }
        }

        if constexpr (Tokens == 1) {
            // Unpack x[16] from BF16 -> FP32 ONCE outside the RowsPerWarp loop (2x fewer unpacks!).
            const __nv_bfloat16* xp  = x + k_off;
            const uint4 xr0          = *reinterpret_cast<const uint4*>(xp);
            const uint4 xr1          = *reinterpret_cast<const uint4*>(xp + 8);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xr0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xr1);
            float2 xf[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                xf[j]     = __bfloat1622float2(p0[j]);
                xf[j + 4] = __bfloat1622float2(p1[j]);
            }

#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::int32_t row = row_base + r;
                if (row >= n) continue;

                float dot0 = 0.0f, dot1 = 0.0f;
                const std::uint16_t* h16 = reinterpret_cast<const std::uint16_t*>(&w_cur[r]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const std::uint32_t f2 = mx::f16x2_from_e4m3x2(h16[j]);
                    const float2 wf        = __half22float2(*reinterpret_cast<const __half2*>(&f2));
                    dot0                   = fmaf(xf[j].x, wf.x, dot0);
                    dot1                   = fmaf(xf[j].y, wf.y, dot1);
                }
                acc[r][0] = fmaf(dot0 + dot1, sc_cur[r], acc[r][0]);
            }
        } else if constexpr (Tokens <= 4) {
            uint4 x_raw[Tokens][2];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    const __nv_bfloat16* xp = x + static_cast<std::int64_t>(t) * k + k_off;
                    x_raw[t][0]             = *reinterpret_cast<const uint4*>(xp);
                    x_raw[t][1]             = *reinterpret_cast<const uint4*>(xp + 8);
                }
            }

            float dot0[RowsPerWarp][Tokens], dot1[RowsPerWarp][Tokens];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    dot0[r][t] = 0.0f;
                    dot1[r][t] = 0.0f;
                }
            }

            // Hoist BF16 -> FP32 x unpack outside RowsPerWarp loop (2x fewer unpacks, <=8 extra regs).
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xf[Tokens];
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (FullTokens || t < live_tokens) {
                        const __nv_bfloat162* xp2 =
                            reinterpret_cast<const __nv_bfloat162*>(&x_raw[t][j >> 2]);
                        xf[t] = __bfloat1622float2(xp2[j & 3]);
                    }
                }
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    if (row_base + r >= n) continue;
                    const std::uint16_t* h16 = reinterpret_cast<const std::uint16_t*>(&w_cur[r]);
                    const std::uint32_t f2   = mx::f16x2_from_e4m3x2(h16[j]);
                    const float2 wf          = __half22float2(*reinterpret_cast<const __half2*>(&f2));
#pragma unroll
                    for (int t = 0; t < Tokens; ++t) {
                        if (FullTokens || t < live_tokens) {
                            dot0[r][t] = fmaf(xf[t].x, wf.x, dot0[r][t]);
                            dot1[r][t] = fmaf(xf[t].y, wf.y, dot1[r][t]);
                        }
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                if (row_base + r >= n) continue;
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (FullTokens || t < live_tokens) {
                        acc[r][t] = fmaf(dot0[r][t] + dot1[r][t], sc_cur[r], acc[r][t]);
                    }
                }
            }
        } else {
            // For Tokens > 4 (e.g. T=8), stream x from L1 per token chunk of 4 to avoid register spills!
#pragma unroll
            for (int t0 = 0; t0 < Tokens; t0 += 4) {
                uint4 x_raw[4][2];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int t = t0 + c;
                    if (t < Tokens && (FullTokens || t < live_tokens)) {
                        const __nv_bfloat16* xp = x + static_cast<std::int64_t>(t) * k + k_off;
                        x_raw[c][0]             = *reinterpret_cast<const uint4*>(xp);
                        x_raw[c][1]             = *reinterpret_cast<const uint4*>(xp + 8);
                    }
                }
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    const std::int32_t row = row_base + r;
                    if (row >= n) continue;

                    float dot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float dot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const std::uint16_t* h16 = reinterpret_cast<const std::uint16_t*>(&w_cur[r]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const std::uint32_t f2 = mx::f16x2_from_e4m3x2(h16[j]);
                        const float2 wf        = __half22float2(*reinterpret_cast<const __half2*>(&f2));
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int t = t0 + c;
                            if (t < Tokens && (FullTokens || t < live_tokens)) {
                                const __nv_bfloat162* xp2 =
                                    reinterpret_cast<const __nv_bfloat162*>(&x_raw[c][j >> 2]);
                                const float2 xf = __bfloat1622float2(xp2[j & 3]);
                                dot0[c]         = fmaf(xf.x, wf.x, dot0[c]);
                                dot1[c]         = fmaf(xf.y, wf.y, dot1[c]);
                            }
                        }
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int t = t0 + c;
                        if (t < Tokens && (FullTokens || t < live_tokens)) {
                            acc[r][t] = fmaf(dot0[c] + dot1[c], sc_cur[r], acc[r][t]);
                        }
                    }
                }
            }
        }

        if (kb_nx < k_blocks) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                w_cur[r]  = w_next[r];
                sc_cur[r] = sc_next[r];
            }
        }
    }

    // Warp reduction + deterministic K-split reduction in shared memory (zero SMEM/sync for KSplit==1!).
    if constexpr (KSplit == 1) {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    const float s = warp_sum(acc[r][t]);
                    if (lane == 0 && row < n) output.store(row, t, s);
                }
            }
        }
    } else {
        __shared__ float smem[RowWarps][KSplit][RowsPerWarp][Tokens];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    const float s = warp_sum(acc[r][t]);
                    if (lane == 0) smem[row_warp][k_slice][r][t] = s;
                }
            }
        }
        __syncthreads();

        if (k_slice == 0 && lane < RowsPerWarp) {
            const std::int32_t row = row_base + lane;
            if (row < n) {
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (FullTokens || t < live_tokens) {
                        float total = smem[row_warp][0][lane][t];
#pragma unroll
                        for (int ks = 1; ks < KSplit; ++ks) total += smem[row_warp][ks][lane][t];
                        output.store(row, t, total);
                    }
                }
            }
        }
    }
}

template <int Tokens, int kR, int kRW, int kKS, class Output>
void launch_mxfp8_gemv_cfg(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp8Weight& w,
                           Output output, cudaStream_t stream) {
    const int blocks = div_up(w.n, kR * kRW);
    if (tokens == Tokens) {
        CUDA_CHECK(pdl_launch(mxfp8_gemv_kernel<Tokens, kR, kRW, kKS, Output, true>,
                              dim3(blocks), dim3(kRW * kKS * 32), 0, stream, x, w.codes, w.scales,
                              w.n, w.k, Tokens, output));
    } else {
        CUDA_CHECK(pdl_launch(mxfp8_gemv_kernel<Tokens, kR, kRW, kKS, Output, false>,
                              dim3(blocks), dim3(kRW * kKS * 32), 0, stream, x, w.codes, w.scales,
                              w.n, w.k, tokens, output));
    }
}

template <int Tokens, class Output>
void launch_mxfp8_gemv_t(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp8Weight& w,
                         Output output, cudaStream_t stream) {
    // Choose KSplit so (K/32) is evenly divisible by KSplit*16 (zero idle K-tail warps!):
    //   K <= 1024 (e.g. gdp.wo TP=2 K=768):   KSplit=1, RowWarps=8, RowsPerWarp=2 (16 rows/CTA, 0 sync!)
    //   Large K with small N (e.g. N <= 512):  KSplit=4, RowWarps=2, RowsPerWarp=2 (4 rows/CTA)
    //   K == 2048/3072/6144 (exact mult 1024): KSplit=2, RowWarps=4, RowsPerWarp=2 (8 rows/CTA, 0 tail!)
    if (w.k <= 1024) {
        launch_mxfp8_gemv_cfg<Tokens, 2, 8, 1>(x, tokens, w, output, stream);
    } else if (w.n <= 512) {
        launch_mxfp8_gemv_cfg<Tokens, 2, 2, 4>(x, tokens, w, output, stream);
    } else if (w.n <= 4096) {
        // 128 threads (4 rows/CTA, KSplit=2): 512 CTAs for shared_w1 (N=2048) eliminates 67% GB10 wave tail!
        launch_mxfp8_gemv_cfg<Tokens, 2, 2, 2>(x, tokens, w, output, stream);
    } else {
        launch_mxfp8_gemv_cfg<Tokens, 2, 4, 2>(x, tokens, w, output, stream);
    }
}

template <class Output>
void dispatch_mxfp8_gemv(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp8Weight& w,
                         Output output, cudaStream_t stream) {
    if (tokens == 1)      return launch_mxfp8_gemv_t<1>(x, tokens, w, output, stream);
    if (tokens == 2)      return launch_mxfp8_gemv_t<2>(x, tokens, w, output, stream);
    if (tokens == 3)      return launch_mxfp8_gemv_t<3>(x, tokens, w, output, stream);
    if (tokens == 4)      return launch_mxfp8_gemv_t<4>(x, tokens, w, output, stream);
    if (tokens == 5)      return launch_mxfp8_gemv_t<5>(x, tokens, w, output, stream);
    if (tokens == 6)      return launch_mxfp8_gemv_t<6>(x, tokens, w, output, stream);
    if (tokens == 7)      return launch_mxfp8_gemv_t<7>(x, tokens, w, output, stream);
    if (tokens <= 8)      return launch_mxfp8_gemv_t<8>(x, tokens, w, output, stream);
    return launch_mxfp8_gemv_t<16>(x, tokens, w, output, stream);
}

// -----------------------------------------------------------------------------
// 2B. Fused MXFP8 + BF16/LBF12 GEMV (T <= 8, e.g. shared_w2 + routed up_proj).
//     Eliminates the intermediate out[T][3072] BF16 store + reload + second kernel launch.
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint2 ld_lbf12_sm_cg(const std::uint8_t* p) {
    uint2 v;
    asm volatile("ld.global.cg.L2::256B.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_lbf12_ec_cg(const std::uint8_t* p) {
    std::uint32_t v;
    asm volatile("ld.global.cg.L2::256B.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_bf16_cg(const __nv_bfloat16* p) {
    uint4 v;
    asm volatile("ld.global.cg.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

template <int Tokens, int RowsPerWarp, int RowWarps, int KSplit, bool UseLbf12>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void mxfp8_plus_bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x_mx, const std::uint8_t* __restrict__ mx_codes,
    const std::uint8_t* __restrict__ mx_scales, std::int32_t k_mx,
    const __nv_bfloat16* __restrict__ x_bf, const __nv_bfloat16* __restrict__ bf_raw,
    const std::uint8_t* __restrict__ bf_sm, const std::uint8_t* __restrict__ bf_ec,
    const std::uint8_t* __restrict__ bf_ebase, std::int32_t k_bf,
    std::int32_t n, __nv_bfloat16* __restrict__ out) {
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int row_warp = warp / KSplit;
    const int k_slice  = warp % KSplit;
    const int row_base = (static_cast<int>(blockIdx.x) * RowWarps + row_warp) * RowsPerWarp;

    pdl_trigger();

    const std::int32_t k_blocks = k_mx >> 5;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();
    const int blk_in_warp       = lane >> 1;
    const int half              = lane & 1;
    const std::int32_t kb_step  = KSplit * 16;

    std::int32_t kb_cur = k_slice * 16 + blk_in_warp;
    uint4 w_cur[RowsPerWarp];
    float sc_cur[RowsPerWarp];
    if (kb_cur < k_blocks) {
        const std::int64_t k_off0 = static_cast<std::int64_t>(kb_cur) * 32 + half * 16;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
            if (row < n) {
                w_cur[r]  = ld_mxfp8_u4(mx_codes + static_cast<std::int64_t>(row) * k_mx + k_off0, pol);
                sc_cur[r] = mx::ue8m0_to_f32(mx_scales[static_cast<std::int64_t>(row) * k_blocks + kb_cur]);
            } else {
                w_cur[r]  = make_uint4(0u, 0u, 0u, 0u);
                sc_cur[r] = 0.0f;
            }
        }
    }

    pdl_wait();
    x_mx = pdl_coherent(x_mx);
    x_bf = pdl_coherent(x_bf);

    float acc[RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
    }

    // Phase 1: software-pipelined MXFP8 projection (e.g. shared_w2).
    for (std::int32_t kb = kb_cur; kb < k_blocks; kb += kb_step) {
        const std::int64_t k_off = static_cast<std::int64_t>(kb) * 32 + half * 16;
        const std::int32_t kb_nx = kb + kb_step;

        uint4 w_next[RowsPerWarp];
        float sc_next[RowsPerWarp];
        if (kb_nx < k_blocks) {
            const std::int64_t k_off_nx = static_cast<std::int64_t>(kb_nx) * 32 + half * 16;
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::int32_t row = row_base + r;
                if (row < n) {
                    w_next[r]  = ld_mxfp8_u4(mx_codes + static_cast<std::int64_t>(row) * k_mx + k_off_nx, pol);
                    sc_next[r] = mx::ue8m0_to_f32(mx_scales[static_cast<std::int64_t>(row) * k_blocks + kb_nx]);
                } else {
                    w_next[r]  = make_uint4(0u, 0u, 0u, 0u);
                    sc_next[r] = 0.0f;
                }
            }
        }

#pragma unroll
        for (int t0 = 0; t0 < Tokens; t0 += 4) {
            uint4 x_raw[4][2];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int t = t0 + c;
                if (t < Tokens) {
                    const __nv_bfloat16* xp = x_mx + static_cast<std::int64_t>(t) * k_mx + k_off;
                    x_raw[c][0]             = *reinterpret_cast<const uint4*>(xp);
                    x_raw[c][1]             = *reinterpret_cast<const uint4*>(xp + 8);
                }
            }
            float dot0[RowsPerWarp][4], dot1[RowsPerWarp][4];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) dot0[r][c] = dot1[r][c] = 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xf[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (t0 + c < Tokens) {
                        const __nv_bfloat162* xp2 =
                            reinterpret_cast<const __nv_bfloat162*>(&x_raw[c][j >> 2]);
                        xf[c] = __bfloat1622float2(xp2[j & 3]);
                    }
                }
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    if (row_base + r >= n) continue;
                    const std::uint16_t* h16 = reinterpret_cast<const std::uint16_t*>(&w_cur[r]);
                    const std::uint32_t f2   = mx::f16x2_from_e4m3x2(h16[j]);
                    const float2 wf          = __half22float2(*reinterpret_cast<const __half2*>(&f2));
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (t0 + c < Tokens) {
                            dot0[r][c] = fmaf(xf[c].x, wf.x, dot0[r][c]);
                            dot1[r][c] = fmaf(xf[c].y, wf.y, dot1[r][c]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                if (row_base + r >= n) continue;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (t0 + c < Tokens) {
                        acc[r][t0 + c] = fmaf(dot0[r][c] + dot1[r][c], sc_cur[r], acc[r][t0 + c]);
                    }
                }
            }
        }

        if (kb_nx < k_blocks) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                w_cur[r]  = w_next[r];
                sc_cur[r] = sc_next[r];
            }
        }
    }

    // Phase 2: inline BF16 / LBF12 projection (e.g. routed up_proj) into the SAME acc[r][t]!
    const int slice_bf = k_bf / KSplit;
    const int bf_begin = k_slice * slice_bf;
    const int bf_end   = bf_begin + slice_bf;
    const int bf_blks  = k_bf >> 5;
    const int bf_half  = k_bf >> 1;

    for (int kk = bf_begin + lane * 8; kk < bf_end; kk += 256) {
        float wf[RowsPerWarp][8];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int row = row_base + r;
            if (row < n) {
                const std::int64_t r64 = row;
                if constexpr (UseLbf12) {
                    const std::uint32_t eb = __ldg(bf_ebase + r64 * bf_blks + (kk >> 5));
                    const uint2 sm         = ld_lbf12_sm_cg(bf_sm + r64 * k_bf + kk);
                    const std::uint32_t ec = ld_lbf12_ec_cg(bf_ec + r64 * bf_half + (kk >> 1));
                    if (eb != 255u) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const std::uint32_t s_m = (sm.x >> (i * 8)) & 0xFFu;
                            const std::uint32_t d   = (ec >> (i * 4)) & 0xFu;
                            const std::uint32_t e   = (d == 15u) ? 0u : (eb - d);
                            wf[r][i] = __uint_as_float(((s_m & 0x80u) << 24) | (e << 23) | ((s_m & 0x7Fu) << 16));
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const std::uint32_t s_m = (sm.y >> (i * 8)) & 0xFFu;
                            const std::uint32_t d   = (ec >> ((i + 4) * 4)) & 0xFu;
                            const std::uint32_t e   = (d == 15u) ? 0u : (eb - d);
                            wf[r][i + 4] = __uint_as_float(((s_m & 0x80u) << 24) | (e << 23) | ((s_m & 0x7Fu) << 16));
                        }
                    } else {
                        const uint4 wp = ld_bf16_cg(bf_raw + r64 * k_bf + kk);
                        const float2 a = bf16x2_bits_to_float2(wp.x);
                        const float2 b = bf16x2_bits_to_float2(wp.y);
                        const float2 c = bf16x2_bits_to_float2(wp.z);
                        const float2 d = bf16x2_bits_to_float2(wp.w);
                        wf[r][0] = a.x, wf[r][1] = a.y, wf[r][2] = b.x, wf[r][3] = b.y;
                        wf[r][4] = c.x, wf[r][5] = c.y, wf[r][6] = d.x, wf[r][7] = d.y;
                    }
                } else {
                    const uint4 wp = ld_bf16_cg(bf_raw + r64 * k_bf + kk);
                    const float2 a = bf16x2_bits_to_float2(wp.x);
                    const float2 b = bf16x2_bits_to_float2(wp.y);
                    const float2 c = bf16x2_bits_to_float2(wp.z);
                    const float2 d = bf16x2_bits_to_float2(wp.w);
                    wf[r][0] = a.x, wf[r][1] = a.y, wf[r][2] = b.x, wf[r][3] = b.y;
                    wf[r][4] = c.x, wf[r][5] = c.y, wf[r][6] = d.x, wf[r][7] = d.y;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) wf[r][i] = 0.0f;
            }
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const uint4 xp = *reinterpret_cast<const uint4*>(
                x_bf + static_cast<std::int64_t>(t) * k_bf + kk);
            const float2 a   = bf16x2_bits_to_float2(xp.x);
            const float2 b   = bf16x2_bits_to_float2(xp.y);
            const float2 c   = bf16x2_bits_to_float2(xp.z);
            const float2 d   = bf16x2_bits_to_float2(xp.w);
            const float v[8] = {a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y};
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r][t] = fmaf(wf[r][i], v[i], acc[r][t]);
            }
        }
    }

    // Phase 3: single KSplit reduction + single BF16 store.
    __shared__ float smem[RowWarps][KSplit][RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float s = warp_sum(acc[r][t]);
            if (lane == 0) smem[row_warp][k_slice][r][t] = s;
        }
    }
    __syncthreads();

    if (k_slice == 0 && lane < RowsPerWarp) {
        const std::int32_t row = row_base + lane;
        if (row < n) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                float total = smem[row_warp][0][lane][t];
#pragma unroll
                for (int ks = 1; ks < KSplit; ++ks) total += smem[row_warp][ks][lane][t];
                out[static_cast<std::int64_t>(t) * n + row] = __float2bfloat16_rn(total);
            }
        }
    }
}

template <int Tokens>
void launch_mxfp8_plus_bf16_t(const __nv_bfloat16* x_mx, const Mxfp8Weight& w_mx,
                              const __nv_bfloat16* x_bf, const Bf16Weight& w_bf,
                              __nv_bfloat16* out, cudaStream_t stream) {
    constexpr int kR = 2, kRW = 2, kKS = 2;
    const int blocks  = div_up(w_mx.n, kR * kRW);
    const bool packed = w_bf.has_lbf12() && (w_bf.k & 31) == 0 && ((w_bf.k / kKS) & 31) == 0;
    if (packed) {
        CUDA_CHECK(pdl_launch(mxfp8_plus_bf16_gemv_kernel<Tokens, kR, kRW, kKS, true>,
                              dim3(blocks), dim3(kRW * kKS * 32), 0, stream, x_mx, w_mx.codes,
                              w_mx.scales, w_mx.k, x_bf, w_bf.data, w_bf.lbf12_sm, w_bf.lbf12_ec,
                              w_bf.lbf12_ebase, w_bf.k, w_mx.n, out));
    } else {
        CUDA_CHECK(pdl_launch(mxfp8_plus_bf16_gemv_kernel<Tokens, kR, kRW, kKS, false>,
                              dim3(blocks), dim3(kRW * kKS * 32), 0, stream, x_mx, w_mx.codes,
                              w_mx.scales, w_mx.k, x_bf, w_bf.data, w_bf.lbf12_sm, w_bf.lbf12_ec,
                              w_bf.lbf12_ebase, w_bf.k, w_mx.n, out));
    }
}

// -----------------------------------------------------------------------------
// 3. Multi-stage cp.async + XOR-swizzled Blackwell OCP MXFP8 x MXFP8 Tensor Core GEMM.
//    - True non-blocking cp.async.cg.shared.global (hardware zero-fill on OOB) overlaps DRAM
//      weight/activation streaming with native mma.sync.aligned.m16n8k32.kind::mxf8f6f4.block_scale!
//    - Bank-conflict-free XOR swizzle on 16B chunks: swiz16(row, col) = col ^ (((row >> 1) & 3) << 4).
//    - Register-pipelined uint16_t scale loads (BM + BN <= kThreads -> <= 1 load/thread, 0 LDG->STS stall).
//    Instantiated for:
//      - T <= 16, N <= 4096:  BM=16,  BN=16,  1x2 warps (64t,  3-stage) -> 128..256 CTAs (0 idle SMs!)
//      - T <= 16, N >  4096:  BM=16,  BN=32,  1x4 warps (128t, 3-stage) -> 2x A reuse
//      - 17 <= T <= 32:       BM=32,  BN=64,  2x4 warps (256t, 3-stage)
//      - 33 <= T <= 256:      BM=64,  BN=128, 4x2 warps (256t, 3-stage)
//      - T > 256 (prefill):   BM=128, BN=128, 4x4 warps (512t, 2-stage) -> 32 warps/SM, 128 FLOPs/B!
// -----------------------------------------------------------------------------
__device__ __forceinline__ int mx_swiz16(int row, int byte_col) {
    return byte_col ^ (((row >> 1) & 3) << 4);
}

__device__ __forceinline__ void mx_cp_async16_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int src_sz   = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 ::"r"(dst), "l"(gmem), "r"(src_sz)
                 : "memory");
}

__device__ __forceinline__ void mx_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void mx_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

__device__ __forceinline__ void mx_st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void mx_st_cs_f4(void* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

template <int BM, int BN, int WarpsM, int WarpsN, int Stages, class Output, bool UseNativeMx>
__global__ __launch_bounds__(WarpsM * WarpsN * 32, 2) void mxfp8_gemm_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_codes, const std::uint8_t* __restrict__ b_scales,
    std::int32_t M, std::int32_t N, std::int32_t K, Output output) {
    constexpr int BK       = 64;  // 2 x k32 block-scale MMA steps per K-tile
    constexpr int kBlocks  = BK / 32;  // 2
    constexpr int kThreads = WarpsM * WarpsN * 32;
    constexpr int kMTiles  = BM / (WarpsM * 16);
    constexpr int kNTiles  = BN / (WarpsN * 8);
    static_assert(BM % (WarpsM * 16) == 0 && BN % (WarpsN * 8) == 0);
    static_assert(BM + BN <= kThreads, "1 scale uint16 per thread requires BM + BN <= kThreads");
    static_assert(Stages == 2 || Stages == 3);

    int tile_n = static_cast<int>(blockIdx.x);
    int tile_m = static_cast<int>(blockIdx.y);
    if constexpr (BM >= 64) {
        // L2-friendly GroupN=4 swizzle: reuse each 512-row B weight slab (~1.57 MB) across ALL M
        // tiles so B is read from DRAM once instead of gridDim.y times on GB10's 24 MiB L2!
        constexpr int kGroupN  = 4;
        const int num_m        = static_cast<int>(gridDim.y);
        const int num_n        = static_cast<int>(gridDim.x);
        const int linear       = tile_m * num_n + tile_n;
        const int group_blocks = num_m * kGroupN;
        const int group_id_n   = linear / group_blocks;
        const int n_start      = group_id_n * kGroupN;
        const int group_w      = min(kGroupN, num_n - n_start);
        const int in_group     = linear - group_id_n * group_blocks;
        tile_m                 = in_group / group_w;
        tile_n                 = n_start + (in_group % group_w);
    }
    const int block_m = tile_m * BM;
    const int block_n = tile_n * BN;
    if (detail::head_tile_inactive(output, block_n, BN)) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp / WarpsN;
    const int warp_n   = warp % WarpsN;
    const int group_id = lane >> 2;   // 0..7
    const int thr_in_g = lane & 3;    // 0..3

    constexpr bool kUseSmemQuant = (kNTiles % 4 != 0 && BN >= 32);
    union SmemGemm {
        struct {
            alignas(16) std::uint8_t sA[Stages][BM][BK];
            alignas(16) std::uint8_t sB[Stages][BN][BK];
            alignas(4) std::uint8_t sSA[Stages][BM][kBlocks];
            alignas(4) std::uint8_t sSB[Stages][BN][kBlocks];
        } k;
        float out[kUseSmemQuant ? BM : 1][kUseSmemQuant ? BN : 1];
    };
    __shared__ SmemGemm smem;
    auto& sA  = smem.k.sA;
    auto& sB  = smem.k.sB;
    auto& sSA = smem.k.sSA;
    auto& sSB = smem.k.sSB;

    float acc[kMTiles][kNTiles][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;
        }
    }

    const std::int32_t k_blocks_total = K >> 5;
    const std::int32_t num_k          = K >> 6;  // K / 64

    auto issue_cp_ab = [&](std::int32_t k0, int st) {
#pragma unroll
        for (int i = tid; i < BM * 4; i += kThreads) {
            const int lr   = i >> 2;
            const int lc   = (i & 3) * 16;
            const int gm   = block_m + lr;
            const bool ok  = (gm < M);
            const void* gp = ok ? (a_codes + static_cast<std::int64_t>(gm) * K + k0 + lc) : a_codes;
            mx_cp_async16_zfill(&sA[st][lr][mx_swiz16(lr, lc)], gp, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += kThreads) {
            const int lr   = i >> 2;
            const int lc   = (i & 3) * 16;
            const int gn   = block_n + lr;
            const bool ok  = (gn < N);
            const void* gp = ok ? (b_codes + static_cast<std::int64_t>(gn) * K + k0 + lc) : b_codes;
            mx_cp_async16_zfill(&sB[st][lr][mx_swiz16(lr, lc)], gp, ok);
        }
        mx_cp_async_commit();
    };

    // Scale ownership: tid in [0, BM) owns row tid of sSA; tid in [BM, BM+BN) owns row (tid-BM) of sSB.
    const bool owns_sa  = (tid < BM);
    const bool owns_sb  = (tid >= BM && tid < BM + BN);
    const int s_row_gm  = block_m + tid;
    const int s_row_gn  = block_n + (tid - BM);
    const bool sa_valid = owns_sa && (s_row_gm < M);
    const bool sb_valid = owns_sb && (s_row_gn < N);

    auto ld_scale_reg = [&](std::int32_t k0) -> std::uint16_t {
        const std::int32_t kb0 = k0 >> 5;
        if (sa_valid) {
            return *reinterpret_cast<const std::uint16_t*>(
                a_scales + static_cast<std::int64_t>(s_row_gm) * k_blocks_total + kb0);
        }
        if (sb_valid) {
            return *reinterpret_cast<const std::uint16_t*>(
                b_scales + static_cast<std::int64_t>(s_row_gn) * k_blocks_total + kb0);
        }
        return 0u;
    };

    auto st_scale_reg = [&](int st, std::uint16_t val) {
        if (owns_sa) {
            *reinterpret_cast<std::uint16_t*>(&sSA[st][tid][0]) = val;
        } else if (owns_sb) {
            *reinterpret_cast<std::uint16_t*>(&sSB[st][tid - BM][0]) = val;
        }
    };

    auto compute_stage = [&](int stage) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 32;

            std::uint32_t a_reg[kMTiles][4];
            std::uint32_t sfa_reg[kMTiles];
            float sa0_ref[kMTiles], sa1_ref[kMTiles];
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                const int m_base = (warp_m * kMTiles + mt) * 16;
                const int row0   = m_base + group_id;
                const int row1   = row0 + 8;
                const int a_r    = m_base + (lane & 15);
                const int a_c    = k_sub + (lane >> 4) * 16;
                ldmatrix_x4(a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                            smem_addr(&sA[stage][a_r][mx_swiz16(a_r, a_c)]));
                if constexpr (UseNativeMx) {
                    sfa_reg[mt] = static_cast<std::uint32_t>(sSA[stage][(thr_in_g & 1) ? row1 : row0][ks]);
                } else {
                    sa0_ref[mt] = mx::ue8m0_to_f32(sSA[stage][row0][ks]);
                    sa1_ref[mt] = mx::ue8m0_to_f32(sSA[stage][row1][ks]);
                }
            }

            if constexpr (kNTiles % 2 == 0) {
#pragma unroll
                for (int nt = 0; nt < kNTiles; nt += 2) {
                    const int nb0 = (warp_n * kNTiles + nt) * 8;
                    const int b_r = nb0 + (lane & 7) + ((lane >> 4) * 8);
                    const int b_c = k_sub + (((lane >> 3) & 1) * 16);
                    std::uint32_t b_reg[2][2];
                    ldmatrix_x4(b_reg[0][0], b_reg[0][1], b_reg[1][0], b_reg[1][1],
                                smem_addr(&sB[stage][b_r][mx_swiz16(b_r, b_c)]));
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int nb_base = nb0 + sub * 8;
                        const int nb_row  = nb_base + group_id;
                        if constexpr (UseNativeMx) {
                            const std::uint32_t sf_b = static_cast<std::uint32_t>(sSB[stage][nb_row][ks]);
#pragma unroll
                            for (int mt = 0; mt < kMTiles; ++mt) {
                                mx::mma_mxfp8_mxfp8_m16n8k32(
                                    acc[mt][nt + sub][0], acc[mt][nt + sub][1],
                                    acc[mt][nt + sub][2], acc[mt][nt + sub][3],
                                    a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                                    b_reg[sub][0], b_reg[sub][1], sfa_reg[mt], sf_b);
                            }
                        } else {
                            const float sb0 = mx::ue8m0_to_f32(sSB[stage][nb_base + thr_in_g * 2][ks]);
                            const float sb1 = mx::ue8m0_to_f32(sSB[stage][nb_base + thr_in_g * 2 + 1][ks]);
#pragma unroll
                            for (int mt = 0; mt < kMTiles; ++mt) {
                                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                                asm volatile(
                                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                                    : "r"(a_reg[mt][0]), "r"(a_reg[mt][1]), "r"(a_reg[mt][2]),
                                      "r"(a_reg[mt][3]), "r"(b_reg[sub][0]), "r"(b_reg[sub][1]));
                                acc[mt][nt + sub][0] = fmaf(d0, sa0_ref[mt] * sb0, acc[mt][nt + sub][0]);
                                acc[mt][nt + sub][1] = fmaf(d1, sa0_ref[mt] * sb1, acc[mt][nt + sub][1]);
                                acc[mt][nt + sub][2] = fmaf(d2, sa1_ref[mt] * sb0, acc[mt][nt + sub][2]);
                                acc[mt][nt + sub][3] = fmaf(d3, sa1_ref[mt] * sb1, acc[mt][nt + sub][3]);
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    const int nb_base = (warp_n * kNTiles + nt) * 8;
                    const int nb_row  = nb_base + group_id;
                    const int b_r     = nb_base + (lane & 7);
                    const int b_c     = k_sub + (((lane >> 3) & 1) * 16);
                    std::uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, smem_addr(&sB[stage][b_r][mx_swiz16(b_r, b_c)]));
                    if constexpr (UseNativeMx) {
                        const std::uint32_t sf_b = static_cast<std::uint32_t>(sSB[stage][nb_row][ks]);
#pragma unroll
                        for (int mt = 0; mt < kMTiles; ++mt) {
                            mx::mma_mxfp8_mxfp8_m16n8k32(
                                acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3], b0, b1,
                                sfa_reg[mt], sf_b);
                        }
                    } else {
                        const float sb0 = mx::ue8m0_to_f32(sSB[stage][nb_base + thr_in_g * 2][ks]);
                        const float sb1 = mx::ue8m0_to_f32(sSB[stage][nb_base + thr_in_g * 2 + 1][ks]);
#pragma unroll
                        for (int mt = 0; mt < kMTiles; ++mt) {
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                                : "r"(a_reg[mt][0]), "r"(a_reg[mt][1]), "r"(a_reg[mt][2]),
                                  "r"(a_reg[mt][3]), "r"(b0), "r"(b1));
                            acc[mt][nt][0] = fmaf(d0, sa0_ref[mt] * sb0, acc[mt][nt][0]);
                            acc[mt][nt][1] = fmaf(d1, sa0_ref[mt] * sb1, acc[mt][nt][1]);
                            acc[mt][nt][2] = fmaf(d2, sa1_ref[mt] * sb0, acc[mt][nt][2]);
                            acc[mt][nt][3] = fmaf(d3, sa1_ref[mt] * sb1, acc[mt][nt][3]);
                        }
                    }
                }
            }
        }
    };

    if constexpr (Stages == 3) {
        // Prologue: issue stage 0 and stage 1 cp.async, load stage 0 scales into SMEM,
        // and prefetch stage 1 scales into register!
        issue_cp_ab(0, 0);
        const std::uint16_t s0 = ld_scale_reg(0);
        std::uint16_t s_pend   = 0u;
        if (num_k > 1) {
            issue_cp_ab(BK, 1);
            s_pend = ld_scale_reg(BK);
        }
        st_scale_reg(0, s0);
        if (num_k > 1) mx_cp_async_wait<1>();
        else           mx_cp_async_wait<0>();
        __syncthreads();

        int stage = 0;
        for (std::int32_t k_idx = 0; k_idx < num_k; ++k_idx) {
            const std::int32_t fetch_idx = k_idx + 2;
            const int next_stage         = (stage == 2) ? 0 : (stage + 1);
            const int fetch_stage        = (next_stage == 2) ? 0 : (next_stage + 1);
            if (fetch_idx < num_k) {
                issue_cp_ab(fetch_idx * BK, fetch_stage);
            }

            compute_stage(stage);

            if (k_idx + 1 < num_k) {
                st_scale_reg(next_stage, s_pend);
                if (fetch_idx < num_k) {
                    s_pend = ld_scale_reg(fetch_idx * BK);
                    mx_cp_async_wait<1>();
                } else {
                    mx_cp_async_wait<0>();
                }
                __syncthreads();
                stage = next_stage;
            }
        }
    } else {
        // 2-stage pipeline (used for BM=128, BN=128): overlaps next K-tile cp.async + scale load
        // completely behind all 16 QMMA.SF instructions per warp!
        issue_cp_ab(0, 0);
        const std::uint16_t s0 = ld_scale_reg(0);
        st_scale_reg(0, s0);
        mx_cp_async_wait<0>();
        __syncthreads();

        int stage = 0;
        for (std::int32_t k_idx = 0; k_idx < num_k; ++k_idx) {
            const bool has_next    = (k_idx + 1 < num_k);
            const int next_stage   = stage ^ 1;
            std::uint16_t s_next   = 0u;
            if (has_next) {
                issue_cp_ab((k_idx + 1) * BK, next_stage);
                s_next = ld_scale_reg((k_idx + 1) * BK);
            }

            compute_stage(stage);

            if (has_next) {
                st_scale_reg(next_stage, s_next);
                mx_cp_async_wait<0>();
                __syncthreads();
                stage = next_stage;
            }
        }
    }

    // Store outputs through epilogue (fused ClampedRelu2 -> MXFP8 when requested, else vectorized stores).
    if constexpr (std::is_same_v<Output, detail::OutClampedRelu2>) {
        if (output.mx_codes != nullptr && output.mx_scales != nullptr) {
            if constexpr (kNTiles % 4 == 0) {
                // Zero-SMEM, zero-barrier register-direct ClampedRelu2 -> MXFP8 + 4-shuffle transpose!
                constexpr int kBlocks32 = kNTiles / 4;
                const int col_base_warp = block_n + warp_n * (kNTiles * 8);
                auto quant_store_row = [&](int mt, int out_m, int row_half) {
                    const bool valid_m = (out_m < M);
#pragma unroll
                    for (int blk = 0; blk < kBlocks32; ++blk) {
                        const int col32    = col_base_warp + blk * 32;
                        const bool valid_b = valid_m && (col32 < N);
                        float vals[8];
                        float local_max = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float a = mx::clamped_relu2_f32(acc[mt][blk * 4 + j][row_half * 2 + 0],
                                                                  output.clamp_scale);
                            const float b = mx::clamped_relu2_f32(acc[mt][blk * 4 + j][row_half * 2 + 1],
                                                                  output.clamp_scale);
                            if (output.data != nullptr && valid_m) {
                                const int on0 = col32 + j * 8 + thr_in_g * 2;
                                if (on0 + 1 < N) {
                                    *reinterpret_cast<__nv_bfloat162*>(
                                        output.data + static_cast<std::int64_t>(out_m) * output.ld + on0) =
                                        __floats2bfloat162_rn(a, b);
                                } else if (on0 < N) {
                                    output.data[static_cast<std::int64_t>(out_m) * output.ld + on0] =
                                        __float2bfloat16_rn(a);
                                }
                            }
                            vals[j * 2 + 0] = valid_b ? a : 0.0f;
                            vals[j * 2 + 1] = valid_b ? b : 0.0f;
                            local_max       = fmaxf(local_max, fmaxf(vals[j * 2 + 0], vals[j * 2 + 1]));
                        }
                        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
                        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

                        float inv_sc          = 0.0f;
                        const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_sc);

                        std::uint32_t p[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float s0 = fminf(fmaxf(vals[j * 2 + 0] * inv_sc, -448.0f), 448.0f);
                            const float s1 = fminf(fmaxf(vals[j * 2 + 1] * inv_sc, -448.0f), 448.0f);
                            const std::uint32_t q0 = static_cast<std::uint8_t>(
                                __nv_cvt_float_to_fp8(s0, __NV_SATFINITE, __NV_E4M3));
                            const std::uint32_t q1 = static_cast<std::uint8_t>(
                                __nv_cvt_float_to_fp8(s1, __NV_SATFINITE, __NV_E4M3));
                            p[j] = q0 | (q1 << 8);
                        }

                        const std::uint32_t x0 = __shfl_xor_sync(0xffffffffu, (thr_in_g & 1) ? p[0] : p[1], 1);
                        const std::uint32_t x1 = __shfl_xor_sync(0xffffffffu, (thr_in_g & 1) ? p[2] : p[3], 1);
                        const std::uint32_t u0 = (thr_in_g & 1) ? (x0 | (p[1] << 16)) : (p[0] | (x0 << 16));
                        const std::uint32_t u1 = (thr_in_g & 1) ? (x1 | (p[3] << 16)) : (p[2] | (x1 << 16));
                        const std::uint32_t y  = __shfl_xor_sync(0xffffffffu, (thr_in_g & 2) ? u0 : u1, 2);
                        const std::uint32_t lo = (thr_in_g & 2) ? y : u0;
                        const std::uint32_t hi = (thr_in_g & 2) ? u1 : y;

                        if (valid_b) {
                            *reinterpret_cast<uint2*>(
                                output.mx_codes + static_cast<std::int64_t>(out_m) * N + col32 + thr_in_g * 8) =
                                make_uint2(lo, hi);
                            if (thr_in_g == 0) {
                                output.mx_scales[static_cast<std::int64_t>(out_m) * (N >> 5) + (col32 >> 5)] = e8;
                            }
                        }
                    }
                };
#pragma unroll
                for (int mt = 0; mt < kMTiles; ++mt) {
                    const int out_m0 = block_m + (warp_m * kMTiles + mt) * 16 + group_id;
                    quant_store_row(mt, out_m0, 0);
                    quant_store_row(mt, out_m0 + 8, 1);
                }
                return;
            } else if constexpr (kUseSmemQuant) {
                __syncthreads();  // guard union switch smem.k -> smem.out
#pragma unroll
                for (int mt = 0; mt < kMTiles; ++mt) {
                    const int lm0 = (warp_m * kMTiles + mt) * 16 + group_id;
                    const int lm1 = lm0 + 8;
                    const int gm0 = block_m + lm0;
                    const int gm1 = block_m + lm1;
#pragma unroll
                    for (int nt = 0; nt < kNTiles; ++nt) {
                        const int ln0 = (warp_n * kNTiles + nt) * 8 + thr_in_g * 2;
                        const float v0 = mx::clamped_relu2_f32(acc[mt][nt][0], output.clamp_scale);
                        const float v1 = mx::clamped_relu2_f32(acc[mt][nt][1], output.clamp_scale);
                        const float v2 = mx::clamped_relu2_f32(acc[mt][nt][2], output.clamp_scale);
                        const float v3 = mx::clamped_relu2_f32(acc[mt][nt][3], output.clamp_scale);
                        smem.out[lm0][ln0]     = v0;
                        smem.out[lm0][ln0 + 1] = v1;
                        smem.out[lm1][ln0]     = v2;
                        smem.out[lm1][ln0 + 1] = v3;
                        if (output.data != nullptr) {
                            const int gn0 = block_n + ln0;
                            if (gm0 < M && gn0 + 1 < N) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    output.data + static_cast<std::int64_t>(gm0) * output.ld + gn0) =
                                    __floats2bfloat162_rn(v0, v1);
                            }
                            if (gm1 < M && gn0 + 1 < N) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    output.data + static_cast<std::int64_t>(gm1) * output.ld + gn0) =
                                    __floats2bfloat162_rn(v2, v3);
                            }
                        }
                    }
                }
                __syncthreads();

                constexpr int kBlksPerRow  = BN >> 5;
                constexpr int kTotalBlks   = BM * kBlksPerRow;
                constexpr int kAlignedBlks = (kTotalBlks + 7) & ~7;
                const int sub              = tid & 3;
                for (int b = tid >> 2; b < kAlignedBlks; b += kThreads >> 2) {
                    const bool in_b  = (b < kTotalBlks);
                    const int lm     = in_b ? (b / kBlksPerRow) : 0;
                    const int blk_n  = in_b ? (b % kBlksPerRow) : 0;
                    const int gm     = block_m + lm;
                    const int gn32   = block_n + blk_n * 32;
                    const bool valid = in_b && (gm < M) && (gn32 < N);
                    float vals[8];
                    float local_max = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        vals[i]   = valid ? smem.out[lm][blk_n * 32 + sub * 8 + i] : 0.0f;
                        local_max = fmaxf(local_max, fabsf(vals[i]));
                    }
                    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
                    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));
                    if (valid) {
                        float inv_sc          = 0.0f;
                        const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_sc);
                        std::uint8_t q8[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float s = fminf(fmaxf(vals[i] * inv_sc, -448.0f), 448.0f);
                            q8[i]         = static_cast<std::uint8_t>(
                                __nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
                        }
                        *reinterpret_cast<uint2*>(
                            output.mx_codes + static_cast<std::int64_t>(gm) * N + gn32 + sub * 8) =
                            *reinterpret_cast<const uint2*>(q8);
                        if (sub == 0) {
                            output.mx_scales[static_cast<std::int64_t>(gm) * (N >> 5) + (gn32 >> 5)] = e8;
                        }
                    }
                }
                return;
            }
        }
    }

    auto store_pair = [&](int out_m, int out_n0, float v0, float v1) {
        if (out_m >= M || out_n0 >= N) return;
        if ((output.ld & 1) == 0 && out_n0 + 1 < N) {
            if constexpr (std::is_same_v<Output, detail::OutBf16>) {
                *reinterpret_cast<__nv_bfloat162*>(
                    output.data + static_cast<std::int64_t>(out_m) * output.ld + out_n0) =
                    __floats2bfloat162_rn(v0, v1);
                return;
            } else if constexpr (std::is_same_v<Output, detail::OutAddBf16>) {
                auto* p = reinterpret_cast<__nv_bfloat162*>(
                    output.data + static_cast<std::int64_t>(out_m) * output.ld + out_n0);
                const float2 prev = __bfloat1622float2(*p);
                *p                = __floats2bfloat162_rn(prev.x + v0, prev.y + v1);
                return;
            } else if constexpr (std::is_same_v<Output, detail::OutClampedRelu2>) {
                if (output.data != nullptr) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        output.data + static_cast<std::int64_t>(out_m) * output.ld + out_n0) =
                        __floats2bfloat162_rn(mx::clamped_relu2_f32(v0, output.clamp_scale),
                                              mx::clamped_relu2_f32(v1, output.clamp_scale));
                }
                return;
            } else if constexpr (std::is_same_v<Output, detail::OutF32>) {
                *reinterpret_cast<float2*>(
                    output.data + static_cast<std::int64_t>(out_m) * output.ld + out_n0) =
                    make_float2(v0, v1);
                return;
            }
        }
        output.store(out_n0, out_m, v0);
        if (out_n0 + 1 < N) output.store(out_n0 + 1, out_m, v1);
    };

#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int out_m0 = block_m + (warp_m * kMTiles + mt) * 16 + group_id;
        const int out_m1 = out_m0 + 8;
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int out_n0 = block_n + (warp_n * kNTiles + nt) * 8 + thr_in_g * 2;
            store_pair(out_m0, out_n0, acc[mt][nt][0], acc[mt][nt][1]);
            store_pair(out_m1, out_n0, acc[mt][nt][2], acc[mt][nt][3]);
        }
    }
}

template <int BM, int BN, int WarpsM, int WarpsN, int Stages, class Output>
void launch_mxfp8_gemm_cfg(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                           std::int32_t tokens, const Mxfp8Weight& w, Output output,
                           cudaStream_t stream) {
    const dim3 grid(div_up(w.n, BN), div_up(tokens, BM));
    const dim3 block(WarpsM * WarpsN * 32);
    if (mxfp8_use_ref_mma()) {
        mxfp8_gemm_kernel<BM, BN, WarpsM, WarpsN, Stages, Output, false><<<grid, block, 0, stream>>>(
            a_codes, a_scales, w.codes, w.scales, tokens, w.n, w.k, output);
    } else {
        mxfp8_gemm_kernel<BM, BN, WarpsM, WarpsN, Stages, Output, true><<<grid, block, 0, stream>>>(
            a_codes, a_scales, w.codes, w.scales, tokens, w.n, w.k, output);
    }
    CUDA_CHECK(cudaGetLastError());
}

// -----------------------------------------------------------------------------
// 3A. High-throughput 2-CTA/SM Prefill OCP MXFP8 x MXFP8 Tensor Core GEMM (T > 32):
//     - Eliminates B-scale sector explosion via load-time K-panel layout [K/64][align8(N)][2]
//       streamed with 16B cp.async.cg inside the main A/B async group (16x fewer L2/DRAM sectors).
//     - Eliminates A-scale sector explosion via coalesced 1024-K slab preload into bank-conflict-
//       free sSA_slab[BM][36] (16x fewer L2 sectors, zero extra SMEM bank conflicts).
//     - Fits 2 CTAs/SM on GB10 (<= 39 KiB SMEM, 125 regs, 0 spills, 16 warps/SM) while using
//       hardware {ByteId, 0} QMMA.SF scale selection (2x fewer scale LDS), double-buffered
//       ldmatrix_x4 B loads, serpentine GroupN=8 L2 swizzle, and coalesced 512B/warp SMEM-staged
//       epilogue (st.global.cs on large outputs to keep A resident in GB10's 24 MiB L2).
//     - Exact ascending k=0,32,64,... accumulation order -> 0-ULP bit-identical vs reference.
// -----------------------------------------------------------------------------
template <int ByteId>
__device__ __forceinline__ void mx_mma_m16n8k32_b(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1,
    std::uint32_t scale_a, std::uint32_t scale_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,0}, %11, {%12,0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(scale_a), "r"(scale_b), "n"(ByteId));
#endif
}

template <int BM, int BN, int Stages, int SlabIters = 16>
struct Mxfp8PrefillSmem {
    static constexpr int kSlabCols = (SlabIters == 16) ? 36 : (SlabIters * 2);
    alignas(16) std::uint8_t sA[Stages][BM][64];
    alignas(16) std::uint8_t sB[Stages][BN][64];
    alignas(16) std::uint8_t sSB[Stages][BN][2];
    alignas(16) std::uint8_t sSA_slab[BM][kSlabCols];
};

template <int BM, int BN, int WarpsM, int WarpsN, int Stages, int GroupN, int MinBlocks,
          class Output, bool UseKPanelB, int SlabIters = 16>
__global__ __launch_bounds__(WarpsM * WarpsN * 32, MinBlocks) void mxfp8_gemm_prefill_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_codes, const std::uint8_t* __restrict__ b_scales,
    const std::uint8_t* __restrict__ b_scales_kpanel, std::int32_t M, std::int32_t N,
    std::int32_t K, Output output) {
    constexpr int BK         = 64;
    constexpr int kK32       = 2;
    constexpr int kVecsRow   = 4;
    constexpr int kSlabIters = SlabIters;  // 16 -> 1024 K, 4 -> 256 K (fits 2 CTAs/SM at Stages=3)
    constexpr int kThreads   = WarpsM * WarpsN * 32;
    constexpr int kMTiles    = BM / (WarpsM * 16);
    constexpr int kNTiles    = BN / (WarpsN * 8);
    static_assert(BM % (WarpsM * 16) == 0 && BN % (WarpsN * 8) == 0);
    static_assert(kNTiles % 4 == 0, "prefill kernel requires kNTiles % 4 == 0");
    static_assert(BN <= kThreads, "fallback B-scale load requires BN <= kThreads");
    static_assert(Stages == 2 || Stages == 3);

    int tile_n = static_cast<int>(blockIdx.x);
    int tile_m = static_cast<int>(blockIdx.y);
    {
        // Serpentine GroupN L2 swizzle: reuse each (GroupN * BN) B slab across all M tiles
        // while reversing M direction on odd N-groups so A's tail stays hot in GB10's 24 MiB L2.
        const int num_m        = static_cast<int>(gridDim.y);
        const int num_n        = static_cast<int>(gridDim.x);
        const int linear       = tile_m * num_n + tile_n;
        const int group_blocks = num_m * GroupN;
        const int group_id_n   = linear / group_blocks;
        const int n_start      = group_id_n * GroupN;
        const int group_w      = min(GroupN, num_n - n_start);
        const int in_group     = linear - group_id_n * group_blocks;
        const int local_m      = in_group / group_w;
        tile_m                 = (group_id_n & 1) ? (num_m - 1 - local_m) : local_m;
        tile_n                 = n_start + (in_group % group_w);
    }
    const int block_m = tile_m * BM;
    const int block_n = tile_n * BN;
    if (detail::head_tile_inactive(output, block_n, BN)) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp / WarpsN;
    const int warp_n   = warp % WarpsN;
    const int group_id = lane >> 2;
    const int thr_in_g = lane & 3;

    extern __shared__ std::uint8_t smem_raw[];
    auto& smem = *reinterpret_cast<Mxfp8PrefillSmem<BM, BN, Stages, SlabIters>*>(smem_raw);
    auto& sA   = smem.sA;
    auto& sB   = smem.sB;
    auto& sSB  = smem.sSB;
    auto& sSA  = smem.sSA_slab;

    float acc[kMTiles][kNTiles][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;
        }
    }

    const std::int32_t k_blocks_total = K >> 5;
    const std::int32_t num_k          = K / BK;
    const std::int32_t n_pad          = (N + 7) & ~7;

    // Compact coalesced slab loader for A scales into sSA[BM][kSlabCols].
    auto load_sa_slab = [&](std::int32_t kb_slab) {
        constexpr int kSlabBlks = kSlabIters * kK32;
        const std::int32_t blks = min(kSlabBlks, k_blocks_total - kb_slab);
        if ((k_blocks_total & 7) == 0 && (blks & 7) == 0) {
            const int n_u2 = blks >> 3;
            for (int i = tid; i < BM * n_u2; i += kThreads) {
                const int lr  = i / n_u2;
                const int c8  = (i - lr * n_u2) * 8;
                const int gm  = block_m + lr;
                const uint2 v = (gm < M)
                                    ? *reinterpret_cast<const uint2*>(
                                          a_scales + static_cast<std::int64_t>(gm) * k_blocks_total +
                                          kb_slab + c8)
                                    : make_uint2(0u, 0u);
                auto* dst = reinterpret_cast<std::uint32_t*>(&sSA[lr][c8]);
                dst[0] = v.x;
                dst[1] = v.y;
            }
        } else {
            const int n_u16 = blks >> 1;
            for (int i = tid; i < BM * n_u16; i += kThreads) {
                const int lr = i / n_u16;
                const int c2 = (i - lr * n_u16) * 2;
                const int gm = block_m + lr;
                const std::uint16_t v =
                    (gm < M) ? *reinterpret_cast<const std::uint16_t*>(
                                   a_scales + static_cast<std::int64_t>(gm) * k_blocks_total +
                                   kb_slab + c2)
                             : 0u;
                *reinterpret_cast<std::uint16_t*>(&sSA[lr][c2]) = v;
            }
        }
    };

    auto issue_stage = [&](std::int32_t k_idx, int st) {
        const std::int32_t k0 = k_idx * BK;
#pragma unroll
        for (int i = tid; i < BM * kVecsRow; i += kThreads) {
            const int lr   = i / kVecsRow;
            const int lc   = (i - lr * kVecsRow) * 16;
            const int gm   = block_m + lr;
            const bool ok  = (gm < M);
            const void* gp = ok ? (a_codes + static_cast<std::int64_t>(gm) * K + k0 + lc) : a_codes;
            mx_cp_async16_zfill(&sA[st][lr][mx_swiz16(lr, lc)], gp, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * kVecsRow; i += kThreads) {
            const int lr   = i / kVecsRow;
            const int lc   = (i - lr * kVecsRow) * 16;
            const int gn   = block_n + lr;
            const bool ok  = (gn < N);
            const void* gp = ok ? (b_codes + static_cast<std::int64_t>(gn) * K + k0 + lc) : b_codes;
            mx_cp_async16_zfill(&sB[st][lr][mx_swiz16(lr, lc)], gp, ok);
        }
        if constexpr (UseKPanelB) {
            constexpr int kSbVecs = BN >> 3;  // 16B = 8 rows x 2 scales
            if (tid < kSbVecs) {
                const int gn8  = block_n + tid * 8;
                const bool ok  = (gn8 < N);
                const void* gp = ok ? (b_scales_kpanel +
                                       (static_cast<std::int64_t>(k_idx) * n_pad + gn8) * 2)
                                    : b_scales_kpanel;
                mx_cp_async16_zfill(&sSB[st][tid * 8][0], gp, ok);
            }
        }
        mx_cp_async_commit();
    };

    const bool owns_sb_fb = !UseKPanelB && (tid < BN);
    const int sb_row_gn   = block_n + tid;
    const bool sb_fb_ok   = owns_sb_fb && (sb_row_gn < N);
    auto ld_sb_reg = [&](std::int32_t k_idx) -> std::uint16_t {
        if constexpr (!UseKPanelB) {
            if (sb_fb_ok) {
                return *reinterpret_cast<const std::uint16_t*>(
                    b_scales + static_cast<std::int64_t>(sb_row_gn) * k_blocks_total + k_idx * 2);
            }
        }
        return 0u;
    };
    auto st_sb_reg = [&](int st, std::uint16_t val) {
        if constexpr (!UseKPanelB) {
            if (owns_sb_fb) {
                *reinterpret_cast<std::uint16_t*>(&sSB[st][tid][0]) = val;
            }
        }
    };

    auto compute_stage = [&](int stage, int sa_base) {
        std::uint32_t sfa_pair[kMTiles];
        std::uint32_t sfb_pair[kNTiles];
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            const int m_base = (warp_m * kMTiles + mt) * 16;
            const int sf_row = m_base + group_id + ((thr_in_g & 1) ? 8 : 0);
            sfa_pair[mt]     = static_cast<std::uint32_t>(
                *reinterpret_cast<const std::uint16_t*>(&sSA[sf_row][sa_base]));
        }
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int nb_row = (warp_n * kNTiles + nt) * 8 + group_id;
            sfb_pair[nt]     = static_cast<std::uint32_t>(
                *reinterpret_cast<const std::uint16_t*>(&sSB[stage][nb_row][0]));
        }

        auto run_k32 = [&]<int Ks>() {
            const int k_sub = Ks * 32;

            std::uint32_t a_reg[kMTiles][4];
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                const int m_base = (warp_m * kMTiles + mt) * 16;
                const int a_r    = m_base + (lane & 15);
                const int a_c    = k_sub + (lane >> 4) * 16;
                ldmatrix_x4(a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                            smem_addr(&sA[stage][a_r][mx_swiz16(a_r, a_c)]));
            }

            std::uint32_t b_reg[2][2][2];
            {
                const int nb0 = (warp_n * kNTiles) * 8;
                const int b_r = nb0 + (lane & 7) + ((lane >> 4) * 8);
                const int b_c = k_sub + (((lane >> 3) & 1) * 16);
                ldmatrix_x4(b_reg[0][0][0], b_reg[0][0][1], b_reg[0][1][0], b_reg[0][1][1],
                            smem_addr(&sB[stage][b_r][mx_swiz16(b_r, b_c)]));
            }

#pragma unroll
            for (int nt = 0; nt < kNTiles; nt += 2) {
                const int cur = (nt >> 1) & 1;
                if (nt + 2 < kNTiles) {
                    const int nb_nx = (warp_n * kNTiles + nt + 2) * 8;
                    const int b_r   = nb_nx + (lane & 7) + ((lane >> 4) * 8);
                    const int b_c   = k_sub + (((lane >> 3) & 1) * 16);
                    ldmatrix_x4(b_reg[cur ^ 1][0][0], b_reg[cur ^ 1][0][1],
                                b_reg[cur ^ 1][1][0], b_reg[cur ^ 1][1][1],
                                smem_addr(&sB[stage][b_r][mx_swiz16(b_r, b_c)]));
                }
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                    for (int mt = 0; mt < kMTiles; ++mt) {
                        mx_mma_m16n8k32_b<Ks>(
                            acc[mt][nt + sub][0], acc[mt][nt + sub][1],
                            acc[mt][nt + sub][2], acc[mt][nt + sub][3],
                            a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                            b_reg[cur][sub][0], b_reg[cur][sub][1],
                            sfa_pair[mt], sfb_pair[nt + sub]);
                    }
                }
            }
        };
        run_k32.template operator()<0>();
        run_k32.template operator()<1>();
    };

    if constexpr (Stages == 3) {
        issue_stage(0, 0);
        load_sa_slab(0);
        const std::uint16_t sb0 = ld_sb_reg(0);
        std::uint16_t sb_pend   = 0u;
        if (num_k > 1) {
            issue_stage(1, 1);
            sb_pend = ld_sb_reg(1);
        }
        st_sb_reg(0, sb0);
        if (num_k > 1) mx_cp_async_wait<1>();
        else           mx_cp_async_wait<0>();
        __syncthreads();

        int stage = 0;
        for (std::int32_t k_idx = 0; k_idx < num_k; ++k_idx) {
            const std::int32_t fetch_idx = k_idx + 2;
            const int next_stage         = (stage == 2) ? 0 : (stage + 1);
            const int fetch_stage        = (next_stage == 2) ? 0 : (next_stage + 1);
            if (fetch_idx < num_k) {
                issue_stage(fetch_idx, fetch_stage);
            }

            compute_stage(stage, (k_idx & (kSlabIters - 1)) * kK32);

            if (k_idx + 1 < num_k) {
                if (((k_idx + 1) & (kSlabIters - 1)) == 0) {
                    __syncthreads();
                    load_sa_slab((k_idx + 1) * kK32);
                }
                st_sb_reg(next_stage, sb_pend);
                if (fetch_idx < num_k) {
                    sb_pend = ld_sb_reg(fetch_idx);
                    mx_cp_async_wait<1>();
                } else {
                    mx_cp_async_wait<0>();
                }
                __syncthreads();
                stage = next_stage;
            }
        }
    } else {
        issue_stage(0, 0);
        load_sa_slab(0);
        const std::uint16_t sb0 = ld_sb_reg(0);
        st_sb_reg(0, sb0);
        mx_cp_async_wait<0>();
        __syncthreads();

        int stage = 0;
        for (std::int32_t k_idx = 0; k_idx < num_k; ++k_idx) {
            const bool has_next  = (k_idx + 1 < num_k);
            const int next_stage = stage ^ 1;
            std::uint16_t sb_nx  = 0u;
            if (has_next) {
                issue_stage(k_idx + 1, next_stage);
                sb_nx = ld_sb_reg(k_idx + 1);
            }

            compute_stage(stage, (k_idx & (kSlabIters - 1)) * kK32);

            if (has_next) {
                if (((k_idx + 1) & (kSlabIters - 1)) == 0) {
                    __syncthreads();
                    load_sa_slab((k_idx + 1) * kK32);
                }
                st_sb_reg(next_stage, sb_nx);
                mx_cp_async_wait<0>();
                __syncthreads();
                stage = next_stage;
            }
        }
    }

    // Fused ClampedRelu2 -> MXFP8 zero-SMEM register-direct warp-shuffle epilogue.
    if constexpr (std::is_same_v<Output, detail::OutClampedRelu2>) {
        if (output.mx_codes != nullptr && output.mx_scales != nullptr) {
            constexpr int kBlocks32 = kNTiles / 4;
            const int col_base_warp = block_n + warp_n * (kNTiles * 8);
            auto quant_store_row = [&](int mt, int out_m, int row_half) {
                const bool valid_m = (out_m < M);
#pragma unroll
                for (int blk = 0; blk < kBlocks32; ++blk) {
                    const int col32    = col_base_warp + blk * 32;
                    const bool valid_b = valid_m && (col32 < N);
                    float vals[8];
                    float local_max = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float a = mx::clamped_relu2_f32(acc[mt][blk * 4 + j][row_half * 2 + 0],
                                                              output.clamp_scale);
                        const float b = mx::clamped_relu2_f32(acc[mt][blk * 4 + j][row_half * 2 + 1],
                                                              output.clamp_scale);
                        if (output.data != nullptr && valid_m) {
                            const int on0 = col32 + j * 8 + thr_in_g * 2;
                            if (on0 + 1 < N) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    output.data + static_cast<std::int64_t>(out_m) * output.ld + on0) =
                                    __floats2bfloat162_rn(a, b);
                            } else if (on0 < N) {
                                output.data[static_cast<std::int64_t>(out_m) * output.ld + on0] =
                                    __float2bfloat16_rn(a);
                            }
                        }
                        vals[j * 2 + 0] = valid_b ? a : 0.0f;
                        vals[j * 2 + 1] = valid_b ? b : 0.0f;
                        local_max       = fmaxf(local_max, fmaxf(vals[j * 2 + 0], vals[j * 2 + 1]));
                    }
                    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
                    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

                    float inv_sc          = 0.0f;
                    const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_sc);

                    std::uint32_t p[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float s0 = fminf(fmaxf(vals[j * 2 + 0] * inv_sc, -448.0f), 448.0f);
                        const float s1 = fminf(fmaxf(vals[j * 2 + 1] * inv_sc, -448.0f), 448.0f);
                        const std::uint32_t q0 = static_cast<std::uint8_t>(
                            __nv_cvt_float_to_fp8(s0, __NV_SATFINITE, __NV_E4M3));
                        const std::uint32_t q1 = static_cast<std::uint8_t>(
                            __nv_cvt_float_to_fp8(s1, __NV_SATFINITE, __NV_E4M3));
                        p[j] = q0 | (q1 << 8);
                    }

                    const std::uint32_t x0 = __shfl_xor_sync(0xffffffffu, (thr_in_g & 1) ? p[0] : p[1], 1);
                    const std::uint32_t x1 = __shfl_xor_sync(0xffffffffu, (thr_in_g & 1) ? p[2] : p[3], 1);
                    const std::uint32_t u0 = (thr_in_g & 1) ? (x0 | (p[1] << 16)) : (p[0] | (x0 << 16));
                    const std::uint32_t u1 = (thr_in_g & 1) ? (x1 | (p[3] << 16)) : (p[2] | (x1 << 16));
                    const std::uint32_t y  = __shfl_xor_sync(0xffffffffu, (thr_in_g & 2) ? u0 : u1, 2);
                    const std::uint32_t lo = (thr_in_g & 2) ? y : u0;
                    const std::uint32_t hi = (thr_in_g & 2) ? u1 : y;

                    if (valid_b) {
                        *reinterpret_cast<uint2*>(
                            output.mx_codes + static_cast<std::int64_t>(out_m) * N + col32 + thr_in_g * 8) =
                            make_uint2(lo, hi);
                        if (thr_in_g == 0) {
                            output.mx_scales[static_cast<std::int64_t>(out_m) * (N >> 5) + (col32 >> 5)] = e8;
                        }
                    }
                }
            };
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                const int out_m0 = block_m + (warp_m * kMTiles + mt) * 16 + group_id;
                quant_store_row(mt, out_m0, 0);
                quant_store_row(mt, out_m0 + 8, 1);
            }
            return;
        }
    }

    // Coalesced 512B/warp SMEM-staged epilogue (eliminates 16B half-sector write RMW!).
    if ((output.ld & 7) == 0 && block_n + BN <= N &&
        (reinterpret_cast<std::uintptr_t>(output.data) & 15u) == 0u) {
        if constexpr (std::is_same_v<Output, detail::OutBf16> ||
                      std::is_same_v<Output, detail::OutClampedRelu2>) {
            if (output.data == nullptr) return;
            constexpr int kEpiM      = 64;
            constexpr int kEpiStride = BN + 8;  // 16B-aligned, 0 bank conflicts on bf16x2 writes
            constexpr int kVecsRow   = BN >> 3;
            auto* epi                = reinterpret_cast<__nv_bfloat16*>(smem_raw);
            const bool use_cs =
                std::is_same_v<Output, detail::OutBf16> &&
                (static_cast<std::int64_t>(M) * static_cast<std::int64_t>(N) >= 8LL * 1024LL * 1024LL);
            __syncthreads();

#pragma unroll
            for (int em = 0; em < BM; em += kEpiM) {
#pragma unroll
                for (int mt = 0; mt < kMTiles; ++mt) {
                    const int lm0 = (warp_m * kMTiles + mt) * 16 + group_id;
                    if (lm0 >= em && lm0 < em + kEpiM) {
                        const int r0 = lm0 - em;
                        const int r1 = r0 + 8;
#pragma unroll
                        for (int nt = 0; nt < kNTiles; ++nt) {
                            const int ln0 = (warp_n * kNTiles + nt) * 8 + thr_in_g * 2;
                            float v0 = acc[mt][nt][0], v1 = acc[mt][nt][1];
                            float v2 = acc[mt][nt][2], v3 = acc[mt][nt][3];
                            if constexpr (std::is_same_v<Output, detail::OutClampedRelu2>) {
                                v0 = mx::clamped_relu2_f32(v0, output.clamp_scale);
                                v1 = mx::clamped_relu2_f32(v1, output.clamp_scale);
                                v2 = mx::clamped_relu2_f32(v2, output.clamp_scale);
                                v3 = mx::clamped_relu2_f32(v3, output.clamp_scale);
                            }
                            *reinterpret_cast<__nv_bfloat162*>(epi + r0 * kEpiStride + ln0) =
                                __floats2bfloat162_rn(v0, v1);
                            *reinterpret_cast<__nv_bfloat162*>(epi + r1 * kEpiStride + ln0) =
                                __floats2bfloat162_rn(v2, v3);
                        }
                    }
                }
                __syncthreads();

                for (int idx = tid; idx < kEpiM * kVecsRow; idx += kThreads) {
                    const int r  = idx / kVecsRow;
                    const int gm = block_m + em + r;
                    if (gm < M) {
                        const int col = (idx - r * kVecsRow) * 8;
                        const uint4 v = *reinterpret_cast<const uint4*>(epi + r * kEpiStride + col);
                        auto* dst     = output.data + static_cast<std::int64_t>(gm) * output.ld +
                                        block_n + col;
                        if (use_cs) {
                            mx_st_cs_u4(dst, v);
                        } else {
                            *reinterpret_cast<uint4*>(dst) = v;
                        }
                    }
                }
                if (em + kEpiM < BM) __syncthreads();
            }
            return;
        } else if constexpr (std::is_same_v<Output, detail::OutF32> ||
                             std::is_same_v<Output, detail::OutAddBf16>) {
            constexpr int kEpiM      = 32;
            constexpr int kEpiStride = BN + 8;  // 16B-aligned float4
            auto* epi                = reinterpret_cast<float*>(smem_raw);
            const bool use_cs =
                std::is_same_v<Output, detail::OutF32> &&
                (static_cast<std::int64_t>(M) * static_cast<std::int64_t>(N) >= 4LL * 1024LL * 1024LL);
            __syncthreads();

#pragma unroll
            for (int em = 0; em < BM; em += kEpiM) {
#pragma unroll
                for (int mt = 0; mt < kMTiles; ++mt) {
                    const int lm0 = (warp_m * kMTiles + mt) * 16 + group_id;
                    if (lm0 >= em && lm0 < em + kEpiM) {
                        const int r0 = lm0 - em;
                        const int r1 = r0 + 8;
#pragma unroll
                        for (int nt = 0; nt < kNTiles; ++nt) {
                            const int ln0 = (warp_n * kNTiles + nt) * 8 + thr_in_g * 2;
                            *reinterpret_cast<float2*>(epi + r0 * kEpiStride + ln0) =
                                make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                            *reinterpret_cast<float2*>(epi + r1 * kEpiStride + ln0) =
                                make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                        }
                    }
                }
                __syncthreads();

                if constexpr (std::is_same_v<Output, detail::OutF32>) {
                    constexpr int kVecsRow = BN >> 2;
                    for (int idx = tid; idx < kEpiM * kVecsRow; idx += kThreads) {
                        const int r  = idx / kVecsRow;
                        const int gm = block_m + em + r;
                        if (gm < M) {
                            const int col  = (idx - r * kVecsRow) * 4;
                            const float4 v = *reinterpret_cast<const float4*>(
                                epi + r * kEpiStride + col);
                            auto* dst = output.data + static_cast<std::int64_t>(gm) * output.ld +
                                        block_n + col;
                            if (use_cs) {
                                mx_st_cs_f4(dst, v);
                            } else {
                                *reinterpret_cast<float4*>(dst) = v;
                            }
                        }
                    }
                } else {
                    constexpr int kVecsRow = BN >> 3;
                    for (int idx = tid; idx < kEpiM * kVecsRow; idx += kThreads) {
                        const int r  = idx / kVecsRow;
                        const int gm = block_m + em + r;
                        if (gm < M) {
                            const int col = (idx - r * kVecsRow) * 8;
                            auto* dst     = output.data + static_cast<std::int64_t>(gm) * output.ld +
                                            block_n + col;
                            const uint4 prev_raw     = *reinterpret_cast<const uint4*>(dst);
                            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&prev_raw);
                            const float4 a0          = *reinterpret_cast<const float4*>(epi + r * kEpiStride + col);
                            const float4 a1          = *reinterpret_cast<const float4*>(epi + r * kEpiStride + col + 4);
                            __nv_bfloat162 o2[4];
                            const float2 f0 = __bfloat1622float2(p2[0]);
                            const float2 f1 = __bfloat1622float2(p2[1]);
                            const float2 f2 = __bfloat1622float2(p2[2]);
                            const float2 f3 = __bfloat1622float2(p2[3]);
                            o2[0] = __floats2bfloat162_rn(f0.x + a0.x, f0.y + a0.y);
                            o2[1] = __floats2bfloat162_rn(f1.x + a0.z, f1.y + a0.w);
                            o2[2] = __floats2bfloat162_rn(f2.x + a1.x, f2.y + a1.y);
                            o2[3] = __floats2bfloat162_rn(f3.x + a1.z, f3.y + a1.w);
                            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(o2);
                        }
                    }
                }
                if (em + kEpiM < BM) __syncthreads();
            }
            return;
        }
    }

    // Boundary / unaligned fallback store.
    auto store_pair = [&](int out_m, int out_n0, float v0, float v1) {
        if (out_m >= M || out_n0 >= N) return;
        if ((output.ld & 1) == 0 && out_n0 + 1 < N) {
            if constexpr (std::is_same_v<Output, detail::OutBf16>) {
                *reinterpret_cast<__nv_bfloat162*>(
                    output.data + static_cast<std::int64_t>(out_m) * output.ld + out_n0) =
                    __floats2bfloat162_rn(v0, v1);
                return;
            } else if constexpr (std::is_same_v<Output, detail::OutAddBf16>) {
                auto* p = reinterpret_cast<__nv_bfloat162*>(
                    output.data + static_cast<std::int64_t>(out_m) * output.ld + out_n0);
                const float2 prev = __bfloat1622float2(*p);
                *p                = __floats2bfloat162_rn(prev.x + v0, prev.y + v1);
                return;
            } else if constexpr (std::is_same_v<Output, detail::OutClampedRelu2>) {
                if (output.data != nullptr) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        output.data + static_cast<std::int64_t>(out_m) * output.ld + out_n0) =
                        __floats2bfloat162_rn(mx::clamped_relu2_f32(v0, output.clamp_scale),
                                              mx::clamped_relu2_f32(v1, output.clamp_scale));
                }
                return;
            } else if constexpr (std::is_same_v<Output, detail::OutF32>) {
                *reinterpret_cast<float2*>(
                    output.data + static_cast<std::int64_t>(out_m) * output.ld + out_n0) =
                    make_float2(v0, v1);
                return;
            }
        }
        output.store(out_n0, out_m, v0);
        if (out_n0 + 1 < N) output.store(out_n0 + 1, out_m, v1);
    };

#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int out_m0 = block_m + (warp_m * kMTiles + mt) * 16 + group_id;
        const int out_m1 = out_m0 + 8;
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int out_n0 = block_n + (warp_n * kNTiles + nt) * 8 + thr_in_g * 2;
            store_pair(out_m0, out_n0, acc[mt][nt][0], acc[mt][nt][1]);
            store_pair(out_m1, out_n0, acc[mt][nt][2], acc[mt][nt][3]);
        }
    }
}

// -----------------------------------------------------------------------------
// 3A-SK. 96-CTA Reverse-Ordered Stream-K 128x128x64 Prefill OCP MXFP8 GEMM:
//        Preserves full 128x128 arithmetic intensity & 2 CTAs/SM occupancy while
//        eliminating tail-wave SM underutilization on 4-quarter shared_w1
//        (M=1024, N=2048: 128 tiles -> 96 CTAs x 64 iters; M=512: 64 tiles -> 96 x 32).
//        Reverse tile execution (producer/full tile first, consumer tile last) hides
//        100% of inter-CTA sync latency; atomicCAS self-resets flags for CUDA graphs.
// -----------------------------------------------------------------------------
template <int GroupN, class Output, bool UseKPanelB>
__global__ __launch_bounds__(256, 2) void mxfp8_gemm_prefill_streamk_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_codes, const std::uint8_t* __restrict__ b_scales,
    const std::uint8_t* __restrict__ b_scales_kpanel, std::int32_t M, std::int32_t N,
    std::int32_t K, Output output) {
    constexpr int BM         = 128;
    constexpr int BN         = 128;
    constexpr int BK         = 64;
    constexpr int kK32       = 2;
    constexpr int kVecsRow   = 4;
    constexpr int kSlabIters = 16;
    constexpr int WarpsN     = 4;
    constexpr int kThreads   = 256;
    constexpr int kMTiles    = 4;
    constexpr int kNTiles    = 4;

    const int cta_id = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp / WarpsN;
    const int warp_n = warp % WarpsN;
    const int group_id = lane >> 2;
    const int thr_in_g = lane & 3;

    const int num_m              = (M + BM - 1) / BM;
    const int num_n              = (N + BN - 1) / BN;
    const int num_tiles          = num_m * num_n;
    const std::int32_t num_k     = K / BK;
    const std::int32_t k_blocks_total = K >> 5;
    const std::int32_t n_pad     = (N + 7) & ~7;
    const int total_iters        = num_tiles * num_k;
    const int base_iters         = total_iters / kMxfp8StreamKGrid;
    const int rem                = total_iters - base_iters * kMxfp8StreamKGrid;
    const int iter_begin         = cta_id * base_iters + min(cta_id, rem);
    const int iter_end           = iter_begin + base_iters + (cta_id < rem ? 1 : 0);
    if (iter_begin >= iter_end) return;

    const int t0 = iter_begin / num_k;
    const int t1 = (iter_end - 1) / num_k;

    extern __shared__ std::uint8_t smem_raw[];
    auto& smem = *reinterpret_cast<Mxfp8PrefillSmem<BM, BN, 2, 16>*>(smem_raw);
    auto& sA   = smem.sA;
    auto& sB   = smem.sB;
    auto& sSB  = smem.sSB;
    auto& sSA  = smem.sSA_slab;

    // Reverse tile order: run producer/full tiles FIRST so ready flag is published early,
    // and run consumer tile LAST so producer has already finished (zero spin cycles!).
    for (int linear = t1; linear >= t0; --linear) {
        const int group_blocks = num_m * GroupN;
        const int group_id_n   = linear / group_blocks;
        const int n_start      = group_id_n * GroupN;
        const int group_w      = min(GroupN, num_n - n_start);
        const int in_group     = linear - group_id_n * group_blocks;
        const int local_m      = in_group / group_w;
        const int tile_m       = (group_id_n & 1) ? (num_m - 1 - local_m) : local_m;
        const int tile_n       = n_start + (in_group % group_w);
        const int block_m      = tile_m * BM;
        const int block_n      = tile_n * BN;

        const int tile_base_iter = linear * num_k;
        const int k_start        = max(iter_begin, tile_base_iter) - tile_base_iter;
        const int k_stop         = min(iter_end, tile_base_iter + num_k) - tile_base_iter;

        float acc[kMTiles][kNTiles][4];
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;
            }
        }

        auto load_sa_slab = [&](std::int32_t kb_slab) {
            const std::int32_t blks = min(32, k_blocks_total - kb_slab);
            if ((k_blocks_total & 7) == 0 && (blks & 7) == 0) {
                const int n_u2 = blks >> 3;
                for (int i = tid; i < BM * n_u2; i += kThreads) {
                    const int lr  = i / n_u2;
                    const int c8  = (i - lr * n_u2) * 8;
                    const int gm  = block_m + lr;
                    const uint2 v = (gm < M)
                                        ? *reinterpret_cast<const uint2*>(
                                              a_scales +
                                              static_cast<std::int64_t>(gm) * k_blocks_total +
                                              kb_slab + c8)
                                        : make_uint2(0u, 0u);
                    auto* dst = reinterpret_cast<std::uint32_t*>(&sSA[lr][c8]);
                    dst[0] = v.x;
                    dst[1] = v.y;
                }
            } else {
                const int n_u16 = blks >> 1;
                for (int i = tid; i < BM * n_u16; i += kThreads) {
                    const int lr = i / n_u16;
                    const int c2 = (i - lr * n_u16) * 2;
                    const int gm = block_m + lr;
                    const std::uint16_t v =
                        (gm < M) ? *reinterpret_cast<const std::uint16_t*>(
                                       a_scales + static_cast<std::int64_t>(gm) * k_blocks_total +
                                       kb_slab + c2)
                                 : 0u;
                    *reinterpret_cast<std::uint16_t*>(&sSA[lr][c2]) = v;
                }
            }
        };

        auto issue_stage = [&](std::int32_t k_idx, int st) {
            const std::int32_t k0 = k_idx * BK;
#pragma unroll
            for (int i = tid; i < BM * kVecsRow; i += kThreads) {
                const int lr   = i / kVecsRow;
                const int lc   = (i - lr * kVecsRow) * 16;
                const int gm   = block_m + lr;
                const bool ok  = (gm < M);
                const void* gp = ok ? (a_codes + static_cast<std::int64_t>(gm) * K + k0 + lc)
                                    : a_codes;
                mx_cp_async16_zfill(&sA[st][lr][mx_swiz16(lr, lc)], gp, ok);
            }
#pragma unroll
            for (int i = tid; i < BN * kVecsRow; i += kThreads) {
                const int lr   = i / kVecsRow;
                const int lc   = (i - lr * kVecsRow) * 16;
                const int gn   = block_n + lr;
                const bool ok  = (gn < N);
                const void* gp = ok ? (b_codes + static_cast<std::int64_t>(gn) * K + k0 + lc)
                                    : b_codes;
                mx_cp_async16_zfill(&sB[st][lr][mx_swiz16(lr, lc)], gp, ok);
            }
            if constexpr (UseKPanelB) {
                constexpr int kSbVecs = BN >> 3;
                if (tid < kSbVecs) {
                    const int gn8  = block_n + tid * 8;
                    const bool ok  = (gn8 < N);
                    const void* gp = ok ? (b_scales_kpanel +
                                           (static_cast<std::int64_t>(k_idx) * n_pad + gn8) * 2)
                                        : b_scales_kpanel;
                    mx_cp_async16_zfill(&sSB[st][tid * 8][0], gp, ok);
                }
            }
            mx_cp_async_commit();
        };

        const bool owns_sb_fb = !UseKPanelB && (tid < BN);
        const int sb_row_gn   = block_n + tid;
        const bool sb_fb_ok   = owns_sb_fb && (sb_row_gn < N);
        auto ld_sb_reg = [&](std::int32_t k_idx) -> std::uint16_t {
            if constexpr (!UseKPanelB) {
                if (sb_fb_ok) {
                    return *reinterpret_cast<const std::uint16_t*>(
                        b_scales + static_cast<std::int64_t>(sb_row_gn) * k_blocks_total +
                        k_idx * 2);
                }
            }
            return 0u;
        };
        auto st_sb_reg = [&](int st, std::uint16_t val) {
            if constexpr (!UseKPanelB) {
                if (owns_sb_fb) {
                    *reinterpret_cast<std::uint16_t*>(&sSB[st][tid][0]) = val;
                }
            }
        };

        issue_stage(k_start, 0);
        load_sa_slab((k_start & ~(kSlabIters - 1)) * kK32);
        const std::uint16_t sb0 = ld_sb_reg(k_start);
        st_sb_reg(0, sb0);
        mx_cp_async_wait<0>();
        __syncthreads();

        int stage = 0;
        for (std::int32_t k_idx = k_start; k_idx < k_stop; ++k_idx) {
            const bool has_next  = (k_idx + 1 < k_stop);
            const int next_stage = stage ^ 1;
            std::uint16_t sb_nx  = 0u;
            if (has_next) {
                issue_stage(k_idx + 1, next_stage);
                sb_nx = ld_sb_reg(k_idx + 1);
            }

            const int sa_base = (k_idx & (kSlabIters - 1)) * kK32;
            std::uint32_t sfa_pair[kMTiles];
            std::uint32_t sfb_pair[kNTiles];
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                const int m_base = (warp_m * kMTiles + mt) * 16;
                const int sf_row = m_base + group_id + ((thr_in_g & 1) ? 8 : 0);
                sfa_pair[mt]     = static_cast<std::uint32_t>(
                    *reinterpret_cast<const std::uint16_t*>(&sSA[sf_row][sa_base]));
            }
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                const int nb_row = (warp_n * kNTiles + nt) * 8 + group_id;
                sfb_pair[nt]     = static_cast<std::uint32_t>(
                    *reinterpret_cast<const std::uint16_t*>(&sSB[stage][nb_row][0]));
            }

            auto run_k32 = [&]<int Ks>() {
                const int k_sub = Ks * 32;
                std::uint32_t a_reg[kMTiles][4];
#pragma unroll
                for (int mt = 0; mt < kMTiles; ++mt) {
                    const int m_base = (warp_m * kMTiles + mt) * 16;
                    const int a_r    = m_base + (lane & 15);
                    const int a_c    = k_sub + (lane >> 4) * 16;
                    ldmatrix_x4(a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                                smem_addr(&sA[stage][a_r][mx_swiz16(a_r, a_c)]));
                }
                std::uint32_t b_reg[2][2][2];
                {
                    const int nb0 = (warp_n * kNTiles) * 8;
                    const int b_r = nb0 + (lane & 7) + ((lane >> 4) * 8);
                    const int b_c = k_sub + (((lane >> 3) & 1) * 16);
                    ldmatrix_x4(b_reg[0][0][0], b_reg[0][0][1], b_reg[0][1][0], b_reg[0][1][1],
                                smem_addr(&sB[stage][b_r][mx_swiz16(b_r, b_c)]));
                }
#pragma unroll
                for (int nt = 0; nt < kNTiles; nt += 2) {
                    const int cur = (nt >> 1) & 1;
                    if (nt + 2 < kNTiles) {
                        const int nb_nx = (warp_n * kNTiles + nt + 2) * 8;
                        const int b_r   = nb_nx + (lane & 7) + ((lane >> 4) * 8);
                        const int b_c   = k_sub + (((lane >> 3) & 1) * 16);
                        ldmatrix_x4(b_reg[cur ^ 1][0][0], b_reg[cur ^ 1][0][1],
                                    b_reg[cur ^ 1][1][0], b_reg[cur ^ 1][1][1],
                                    smem_addr(&sB[stage][b_r][mx_swiz16(b_r, b_c)]));
                    }
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                        for (int mt = 0; mt < kMTiles; ++mt) {
                            mx_mma_m16n8k32_b<Ks>(
                                acc[mt][nt + sub][0], acc[mt][nt + sub][1],
                                acc[mt][nt + sub][2], acc[mt][nt + sub][3],
                                a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                                b_reg[cur][sub][0], b_reg[cur][sub][1],
                                sfa_pair[mt], sfb_pair[nt + sub]);
                        }
                    }
                }
            };
            run_k32.template operator()<0>();
            run_k32.template operator()<1>();

            if (has_next) {
                if (((k_idx + 1) & (kSlabIters - 1)) == 0) {
                    __syncthreads();
                    load_sa_slab((k_idx + 1) * kK32);
                }
                st_sb_reg(next_stage, sb_nx);
                mx_cp_async_wait<0>();
                __syncthreads();
                stage = next_stage;
            }
        }

        if (k_start > 0) {
            // Consumer / middle-chain partial: GPU-scope acquire-wait on predecessor `cta_id - 1`,
            // reset ready flag before kernel exit, then accumulate predecessor partial.
            if (tid == 0) {
                std::uint32_t v = 0u;
                do {
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                 : "=r"(v)
                                 : "l"(&g_mxfp8_sk_ready[cta_id - 1])
                                 : "memory");
                } while (v != 1u);
                asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                             :: "l"(&g_mxfp8_sk_ready[cta_id - 1]), "r"(0u)
                             : "memory");
            }
            __syncthreads();
            const float4* sk_in = reinterpret_cast<const float4*>(
                g_mxfp8_sk_partials + static_cast<std::size_t>(cta_id - 1) * 128u * 128u);
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    const float4 p = sk_in[(mt * kNTiles + nt) * kThreads + tid];
                    acc[mt][nt][0] += p.x;
                    acc[mt][nt][1] += p.y;
                    acc[mt][nt][2] += p.z;
                    acc[mt][nt][3] += p.w;
                }
            }
        }

        if (k_stop < num_k) {
            // Producer / middle-chain partial: coalesced 128B float4 write to L2 slot `cta_id`,
            // then GPU-scope release publish so downstream `cta_id + 1` observes all writes.
            float4* sk_out = reinterpret_cast<float4*>(
                g_mxfp8_sk_partials + static_cast<std::size_t>(cta_id) * 128u * 128u);
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    sk_out[(mt * kNTiles + nt) * kThreads + tid] = make_float4(
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                }
            }
            __syncthreads();
            if (tid == 0) {
                asm volatile("st.release.gpu.global.u32 [%0], %1;"
                             :: "l"(&g_mxfp8_sk_ready[cta_id]), "r"(1u)
                             : "memory");
            }
            __syncthreads();
            continue;
        }

        // Direct epilogue (identical to mxfp8_gemm_prefill_kernel).
        bool epilogue_done = false;
        if constexpr (std::is_same_v<Output, detail::OutClampedRelu2>) {
            if (output.mx_codes != nullptr && output.mx_scales != nullptr) {
                const int col_base_warp = block_n + warp_n * 32;
                auto quant_store_row = [&](int mt, int out_m, int row_half) {
                    const bool valid_m = (out_m < M);
                    const bool valid_b = valid_m && (col_base_warp < N);
                    float vals[8];
                    float local_max = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float a = mx::clamped_relu2_f32(acc[mt][j][row_half * 2 + 0],
                                                              output.clamp_scale);
                        const float b = mx::clamped_relu2_f32(acc[mt][j][row_half * 2 + 1],
                                                              output.clamp_scale);
                        if (output.data != nullptr && valid_m) {
                            const int on0 = col_base_warp + j * 8 + thr_in_g * 2;
                            if (on0 + 1 < N) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    output.data + static_cast<std::int64_t>(out_m) * output.ld +
                                    on0) = __floats2bfloat162_rn(a, b);
                            } else if (on0 < N) {
                                output.data[static_cast<std::int64_t>(out_m) * output.ld + on0] =
                                    __float2bfloat16_rn(a);
                            }
                        }
                        vals[j * 2 + 0] = valid_b ? a : 0.0f;
                        vals[j * 2 + 1] = valid_b ? b : 0.0f;
                        local_max = fmaxf(local_max, fmaxf(vals[j * 2 + 0], vals[j * 2 + 1]));
                    }
                    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
                    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));
                    float inv_sc          = 0.0f;
                    const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_sc);
                    std::uint32_t p[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float s0 = fminf(fmaxf(vals[j * 2 + 0] * inv_sc, -448.0f), 448.0f);
                        const float s1 = fminf(fmaxf(vals[j * 2 + 1] * inv_sc, -448.0f), 448.0f);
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
                    const std::uint32_t y  = __shfl_xor_sync(0xffffffffu, (thr_in_g & 2) ? u0 : u1, 2);
                    const std::uint32_t lo = (thr_in_g & 2) ? y : u0;
                    const std::uint32_t hi = (thr_in_g & 2) ? u1 : y;
                    if (valid_b) {
                        *reinterpret_cast<uint2*>(
                            output.mx_codes + static_cast<std::int64_t>(out_m) * N +
                            col_base_warp + thr_in_g * 8) = make_uint2(lo, hi);
                        if (thr_in_g == 0) {
                            output.mx_scales[static_cast<std::int64_t>(out_m) * (N >> 5) +
                                             (col_base_warp >> 5)] = e8;
                        }
                    }
                };
#pragma unroll
                for (int mt = 0; mt < kMTiles; ++mt) {
                    const int out_m0 = block_m + (warp_m * kMTiles + mt) * 16 + group_id;
                    quant_store_row(mt, out_m0, 0);
                    quant_store_row(mt, out_m0 + 8, 1);
                }
                epilogue_done = true;
            }
        }
        if (!epilogue_done) {
            if ((output.ld & 7) == 0 && block_n + BN <= N &&
                (reinterpret_cast<std::uintptr_t>(output.data) & 15u) == 0u) {
                if constexpr (std::is_same_v<Output, detail::OutBf16> ||
                              std::is_same_v<Output, detail::OutClampedRelu2>) {
                    if (output.data != nullptr) {
                        constexpr int kEpiM      = 64;
                        constexpr int kEpiStride = BN + 8;
                        constexpr int kVecsRow   = BN >> 3;
                        auto* epi                = reinterpret_cast<__nv_bfloat16*>(smem_raw);
                        __syncthreads();
#pragma unroll
                        for (int em = 0; em < BM; em += kEpiM) {
#pragma unroll
                            for (int mt = 0; mt < kMTiles; ++mt) {
                                const int lm0 = (warp_m * kMTiles + mt) * 16 + group_id;
                                if (lm0 >= em && lm0 < em + kEpiM) {
                                    const int r0 = lm0 - em;
                                    const int r1 = r0 + 8;
#pragma unroll
                                    for (int nt = 0; nt < kNTiles; ++nt) {
                                        const int ln0 = (warp_n * kNTiles + nt) * 8 + thr_in_g * 2;
                                        float v0 = acc[mt][nt][0], v1 = acc[mt][nt][1];
                                        float v2 = acc[mt][nt][2], v3 = acc[mt][nt][3];
                                        if constexpr (std::is_same_v<Output,
                                                                     detail::OutClampedRelu2>) {
                                            v0 = mx::clamped_relu2_f32(v0, output.clamp_scale);
                                            v1 = mx::clamped_relu2_f32(v1, output.clamp_scale);
                                            v2 = mx::clamped_relu2_f32(v2, output.clamp_scale);
                                            v3 = mx::clamped_relu2_f32(v3, output.clamp_scale);
                                        }
                                        *reinterpret_cast<__nv_bfloat162*>(
                                            epi + r0 * kEpiStride + ln0) =
                                            __floats2bfloat162_rn(v0, v1);
                                        *reinterpret_cast<__nv_bfloat162*>(
                                            epi + r1 * kEpiStride + ln0) =
                                            __floats2bfloat162_rn(v2, v3);
                                    }
                                }
                            }
                            __syncthreads();
                            for (int idx = tid; idx < kEpiM * kVecsRow; idx += kThreads) {
                                const int r  = idx / kVecsRow;
                                const int gm = block_m + em + r;
                                if (gm < M) {
                                    const int col = (idx - r * kVecsRow) * 8;
                                    const uint4 v =
                                        *reinterpret_cast<const uint4*>(epi + r * kEpiStride + col);
                                    *reinterpret_cast<uint4*>(
                                        output.data + static_cast<std::int64_t>(gm) * output.ld +
                                        block_n + col) = v;
                                }
                            }
                            if (em + kEpiM < BM) __syncthreads();
                        }
                        epilogue_done = true;
                    }
                }
            }
            if (!epilogue_done) {
#pragma unroll
                for (int mt = 0; mt < kMTiles; ++mt) {
                    const int out_m0 = block_m + (warp_m * kMTiles + mt) * 16 + group_id;
                    const int out_m1 = out_m0 + 8;
#pragma unroll
                    for (int nt = 0; nt < kNTiles; ++nt) {
                        const int out_n0 = block_n + (warp_n * kNTiles + nt) * 8 + thr_in_g * 2;
                        if (out_m0 < M) {
                            if (out_n0 < N) output.store(out_n0, out_m0, acc[mt][nt][0]);
                            if (out_n0 + 1 < N) output.store(out_n0 + 1, out_m0, acc[mt][nt][1]);
                        }
                        if (out_m1 < M) {
                            if (out_n0 < N) output.store(out_n0, out_m1, acc[mt][nt][2]);
                            if (out_n0 + 1 < N) output.store(out_n0 + 1, out_m1, acc[mt][nt][3]);
                        }
                    }
                }
            }
        }
        if (linear > t0) __syncthreads();
    }
}

template <int BM, int BN, int WarpsM, int WarpsN, int Stages, int GroupN, int MinBlocks,
          class Output, bool UseKPanelB, int SlabIters = 16>
void launch_mxfp8_prefill_impl(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                               std::int32_t tokens, const Mxfp8Weight& w, Output output,
                               cudaStream_t stream) {
    constexpr std::size_t kSmemBytes = sizeof(Mxfp8PrefillSmem<BM, BN, Stages, SlabIters>);
    auto* kernel =
        &mxfp8_gemm_prefill_kernel<BM, BN, WarpsM, WarpsN, Stages, GroupN, MinBlocks, Output,
                                   UseKPanelB, SlabIters>;
    if constexpr (kSmemBytes > 48u * 1024u) {
        static const bool attr_set = [&]() {
            CUDA_CHECK(cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kSmemBytes)));
            return true;
        }();
        (void)attr_set;
    }
    const dim3 grid(div_up(w.n, BN), div_up(tokens, BM));
    const dim3 block(WarpsM * WarpsN * 32);
    kernel<<<grid, block, kSmemBytes, stream>>>(a_codes, a_scales, w.codes, w.scales,
                                                w.scales_kpanel, tokens, w.n, w.k, output);
    CUDA_CHECK(cudaGetLastError());
}

template <int BM, int BN, int WarpsM, int WarpsN, int Stages, int GroupN, int MinBlocks,
          class Output, int SlabIters = 16>
void launch_mxfp8_prefill_cfg(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                              std::int32_t tokens, const Mxfp8Weight& w, Output output,
                              cudaStream_t stream) {
    if (mxfp8_use_ref_mma()) {
        if constexpr (BM == 64) {
            launch_mxfp8_gemm_cfg<64, 128, 4, 2, 3>(a_codes, a_scales, tokens, w, output, stream);
        } else {
            launch_mxfp8_gemm_cfg<128, 128, 4, 4, 2>(a_codes, a_scales, tokens, w, output, stream);
        }
        return;
    }
    if (w.scales_kpanel != nullptr) {
        launch_mxfp8_prefill_impl<BM, BN, WarpsM, WarpsN, Stages, GroupN, MinBlocks, Output,
                                  true, SlabIters>(a_codes, a_scales, tokens, w, output, stream);
    } else {
        launch_mxfp8_prefill_impl<BM, BN, WarpsM, WarpsN, Stages, GroupN, MinBlocks, Output,
                                  false, SlabIters>(a_codes, a_scales, tokens, w, output, stream);
    }
}

template <class Output>
bool try_launch_mxfp8_prefill_streamk(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                                      std::int32_t tokens, const Mxfp8Weight& w, Output output,
                                      cudaStream_t stream) {
    if (mxfp8_use_ref_mma()) return false;
    if constexpr (std::is_same_v<Output, detail::OutF32>) {
        if (output.head_tiles != nullptr) return false;
    }
    const int num_tiles   = div_up(tokens, 128) * div_up(w.n, 128);
    const int num_k       = w.k / 64;
    const int total_iters = num_tiles * num_k;
    const int base_iters  = total_iters / kMxfp8StreamKGrid;
    // Require sufficient K-work per CTA and genuine wave-tail benefit (arbitrary multi-CTA tile
    // chains are supported via chained acquire->add->release; verify >=48 SMs for full 96-CTA
    // co-residency so reverse-order producer->consumer waits always make forward progress).
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        sms < (kMxfp8StreamKGrid / 2)) {
        return false;
    }
    if (num_k < 4 || num_tiles >= 192 || (num_tiles % kMxfp8StreamKGrid) == 0 ||
        base_iters * 2 <= num_k) {
        return false;
    }
    if (!claim_mxfp8_streamk_stream(stream)) return false;
    constexpr std::size_t kSmemBytes = sizeof(Mxfp8PrefillSmem<128, 128, 2, 16>);
    if (w.scales_kpanel != nullptr) {
        mxfp8_gemm_prefill_streamk_kernel<8, Output, true>
            <<<dim3(kMxfp8StreamKGrid), dim3(256), kSmemBytes, stream>>>(
                a_codes, a_scales, w.codes, w.scales, w.scales_kpanel, tokens, w.n, w.k, output);
    } else {
        mxfp8_gemm_prefill_streamk_kernel<8, Output, false>
            <<<dim3(kMxfp8StreamKGrid), dim3(256), kSmemBytes, stream>>>(
                a_codes, a_scales, w.codes, w.scales, w.scales_kpanel, tokens, w.n, w.k, output);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// -----------------------------------------------------------------------------
// 3B. Hybrid SMEM-sA + direct-load register-B MXFP8 Tensor Core GEMM (T <= 32):
//     Cooperative double-buffered XOR-swizzled sA (2-4 KiB, 4x less L2 A-traffic,
//     ldmatrix_x4) + zero B-SMEM cp.async (100% coalesced 512B/warp direct weight
//     bursts via 80B bank-conflict-free warp SMEM straight into mma.m16n8k32!).
// -----------------------------------------------------------------------------
template <int MTiles, int RowWarps, int KSplit, class Output>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void mxfp8_gemm_small_m_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_codes, const std::uint8_t* __restrict__ b_scales,
    std::int32_t M, std::int32_t N, std::int32_t K, Output output) {
    constexpr int kWarps   = RowWarps * KSplit;
    constexpr int kBM      = MTiles * 16;
    constexpr int kStrideB = 80;
    static_assert(kBM <= RowWarps * 32, "cooperative sSA load requires kBM <= RowWarps * 32");
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int row_warp     = warp / KSplit;
    const int k_slice      = warp % KSplit;
    const int tid_in_ks    = row_warp * 32 + lane;
    const int group_id     = lane >> 2;
    const int thr_in_g     = lane & 3;

    // Uniform CTA-level HeadTiles skip so __syncthreads() is 100% deadlock-free!
    const int cta_n_base = static_cast<int>(blockIdx.x) * RowWarps * 8;
    if (detail::head_tile_inactive(output, cta_n_base, RowWarps * 8)) return;
    const int n_base = cta_n_base + row_warp * 8;

    pdl_trigger();

    const int b_row             = n_base + group_id;
    const bool b_valid          = (b_row < N);
    const std::int32_t k_blocks = K >> 5;
    const std::int32_t k_step   = KSplit * 64;
    const std::int32_t num_iter = (K + k_step - 1) / k_step;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();

    const std::uint8_t* b_row_ptr = b_valid ? (b_codes + static_cast<std::int64_t>(b_row) * K) : b_codes;
    const std::uint8_t* bs_ptr    = b_valid ? (b_scales + static_cast<std::int64_t>(b_row) * k_blocks) : b_scales;

    const std::int32_t k0_init = k_slice * 64;
    uint4 b_cur                = make_uint4(0u, 0u, 0u, 0u);
    std::uint16_t sb_cur       = 0u;
    if (b_valid && k0_init < K) {
        b_cur = ld_mxfp8_u4(b_row_ptr + k0_init + thr_in_g * 16, pol);
        if (thr_in_g == 0) {
            sb_cur = *reinterpret_cast<const std::uint16_t*>(bs_ptr + (k0_init >> 5));
        }
    }

    pdl_wait();
    a_codes  = pdl_coherent(a_codes);
    a_scales = pdl_coherent(a_scales);

    union SmemSmallM {
        struct {
            alignas(16) std::uint8_t sB[kWarps][8 * kStrideB];
            alignas(16) std::uint8_t sA[2][KSplit][kBM][64];
            alignas(4) std::uint8_t sSA[2][KSplit][kBM][2];
        } k;
        float red[RowWarps][MTiles][16][8];
    };
    __shared__ SmemSmallM smem;
    std::uint8_t* my_sB = &smem.k.sB[warp][0];

    auto load_sa = [&](int buf, std::int32_t k0) {
        const bool k_ok = (k0 < K);
#pragma unroll
        for (int i = tid_in_ks; i < kBM * 4; i += RowWarps * 32) {
            const int r   = i >> 2;
            const int c   = (i & 3) * 16;
            const uint4 v = (k_ok && r < M)
                                ? *reinterpret_cast<const uint4*>(
                                      a_codes + static_cast<std::int64_t>(r) * K + k0 + c)
                                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.k.sA[buf][k_slice][r][mx_swiz16(r, c)]) = v;
        }
        if (tid_in_ks < kBM) {
            const std::uint16_t sv = (k_ok && tid_in_ks < M)
                                         ? *reinterpret_cast<const std::uint16_t*>(
                                               a_scales + static_cast<std::int64_t>(tid_in_ks) * k_blocks + (k0 >> 5))
                                         : 0u;
            *reinterpret_cast<std::uint16_t*>(&smem.k.sSA[buf][k_slice][tid_in_ks][0]) = sv;
        }
    };

    load_sa(0, k0_init);
    __syncthreads();

    float acc[MTiles][4];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }

    int buf = 0;
    for (std::int32_t it = 0; it < num_iter; ++it) {
        const std::int32_t k0   = it * k_step + k0_init;
        const std::int32_t k_nx = k0 + k_step;
        const bool has_next_it  = (it + 1 < num_iter);

        *reinterpret_cast<uint4*>(my_sB + group_id * kStrideB + thr_in_g * 16) = b_cur;
        __syncwarp();

        uint4 b_next          = make_uint4(0u, 0u, 0u, 0u);
        std::uint16_t sb_next = 0u;
        if (b_valid && k_nx < K) {
            b_next = ld_mxfp8_u4(b_row_ptr + k_nx + thr_in_g * 16, pol);
            if (thr_in_g == 0) {
                sb_next = *reinterpret_cast<const std::uint16_t*>(bs_ptr + (k_nx >> 5));
            }
        }
        if (has_next_it) {
            load_sa(buf ^ 1, k_nx);
        }

        if (k0 < K) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_sub = ks * 32;
                const std::uint32_t b0 =
                    *reinterpret_cast<const std::uint32_t*>(my_sB + group_id * kStrideB + k_sub + thr_in_g * 4);
                const std::uint32_t b1 =
                    *reinterpret_cast<const std::uint32_t*>(my_sB + group_id * kStrideB + k_sub + 16 + thr_in_g * 4);
                const std::uint32_t sfb = (ks == 0) ? (sb_cur & 0xFFu) : (sb_cur >> 8);

#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
                    const int m_base = mt * 16;
                    const int a_r    = m_base + (lane & 15);
                    const int a_c    = k_sub + (lane >> 4) * 16;
                    std::uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_addr(&smem.k.sA[buf][k_slice][a_r][mx_swiz16(a_r, a_c)]));
                    const int sf_row        = m_base + group_id + ((thr_in_g & 1) ? 8 : 0);
                    const std::uint32_t sfa = static_cast<std::uint32_t>(smem.k.sSA[buf][k_slice][sf_row][ks]);
                    mx::mma_mxfp8_mxfp8_m16n8k32(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                                 a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        }
        b_cur  = b_next;
        sb_cur = sb_next;
        if (has_next_it) {
            __syncthreads();
            buf ^= 1;
        }
    }

    if constexpr (std::is_same_v<Output, detail::OutClampedRelu2> && RowWarps >= 4) {
        if (output.mx_codes != nullptr && output.mx_scales != nullptr) {
            if constexpr (KSplit == 1) {
                __syncthreads();
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
                    const float v0 = mx::clamped_relu2_f32(acc[mt][0], output.clamp_scale);
                    const float v1 = mx::clamped_relu2_f32(acc[mt][1], output.clamp_scale);
                    const float v2 = mx::clamped_relu2_f32(acc[mt][2], output.clamp_scale);
                    const float v3 = mx::clamped_relu2_f32(acc[mt][3], output.clamp_scale);
                    smem.red[row_warp][mt][group_id][thr_in_g * 2]         = v0;
                    smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1]     = v1;
                    smem.red[row_warp][mt][group_id + 8][thr_in_g * 2]     = v2;
                    smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1] = v3;
                    if (output.data != nullptr) {
                        const int m0 = mt * 16 + group_id;
                        const int m1 = m0 + 8;
                        const int n0 = n_base + thr_in_g * 2;
                        if (m0 < M && n0 + 1 < N) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                output.data + static_cast<std::int64_t>(m0) * output.ld + n0) =
                                __floats2bfloat162_rn(v0, v1);
                        }
                        if (m1 < M && n0 + 1 < N) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                output.data + static_cast<std::int64_t>(m1) * output.ld + n0) =
                                __floats2bfloat162_rn(v2, v3);
                        }
                    }
                }
            } else {
                __syncthreads();
                if (k_slice == 1) {
#pragma unroll
                    for (int mt = 0; mt < MTiles; ++mt) {
                        smem.red[row_warp][mt][group_id][thr_in_g * 2]         = acc[mt][0];
                        smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1]     = acc[mt][1];
                        smem.red[row_warp][mt][group_id + 8][thr_in_g * 2]     = acc[mt][2];
                        smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1] = acc[mt][3];
                    }
                }
                __syncthreads();
                if (k_slice == 0) {
#pragma unroll
                    for (int mt = 0; mt < MTiles; ++mt) {
                        const float v0 = mx::clamped_relu2_f32(
                            acc[mt][0] + smem.red[row_warp][mt][group_id][thr_in_g * 2], output.clamp_scale);
                        const float v1 = mx::clamped_relu2_f32(
                            acc[mt][1] + smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1], output.clamp_scale);
                        const float v2 = mx::clamped_relu2_f32(
                            acc[mt][2] + smem.red[row_warp][mt][group_id + 8][thr_in_g * 2], output.clamp_scale);
                        const float v3 = mx::clamped_relu2_f32(
                            acc[mt][3] + smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1], output.clamp_scale);
                        smem.red[row_warp][mt][group_id][thr_in_g * 2]         = v0;
                        smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1]     = v1;
                        smem.red[row_warp][mt][group_id + 8][thr_in_g * 2]     = v2;
                        smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1] = v3;
                        if (output.data != nullptr) {
                            const int m0 = mt * 16 + group_id;
                            const int m1 = m0 + 8;
                            const int n0 = n_base + thr_in_g * 2;
                            if (m0 < M && n0 + 1 < N) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    output.data + static_cast<std::int64_t>(m0) * output.ld + n0) =
                                    __floats2bfloat162_rn(v0, v1);
                            }
                            if (m1 < M && n0 + 1 < N) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    output.data + static_cast<std::int64_t>(m1) * output.ld + n0) =
                                    __floats2bfloat162_rn(v2, v3);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            constexpr int kThreads     = kWarps * 32;
            constexpr int kBlksPerRow  = (RowWarps * 8) >> 5;  // 1 or 2
            constexpr int kTotalBlks   = kBM * kBlksPerRow;
            constexpr int kAlignedBlks = (kTotalBlks + 7) & ~7;
            const int sub              = tid & 3;
            for (int b = tid >> 2; b < kAlignedBlks; b += kThreads >> 2) {
                const bool in_b  = (b < kTotalBlks);
                const int m      = in_b ? (b / kBlksPerRow) : 0;
                const int blk_n  = in_b ? (b % kBlksPerRow) : 0;
                const int gn32   = cta_n_base + blk_n * 32;
                const bool valid = in_b && (m < M) && (gn32 < N);
                const int rw_idx = blk_n * 4 + sub;
                const int mt_idx = m >> 4;
                const int r_in   = m & 15;
                float vals[8];
                float local_max = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    vals[i]   = valid ? smem.red[rw_idx][mt_idx][r_in][i] : 0.0f;
                    local_max = fmaxf(local_max, fabsf(vals[i]));
                }
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));
                if (valid) {
                    float inv_sc          = 0.0f;
                    const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_sc);
                    std::uint8_t q8[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float s = fminf(fmaxf(vals[i] * inv_sc, -448.0f), 448.0f);
                        q8[i]         = static_cast<std::uint8_t>(
                            __nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
                    }
                    *reinterpret_cast<uint2*>(
                        output.mx_codes + static_cast<std::int64_t>(m) * N + gn32 + sub * 8) =
                        *reinterpret_cast<const uint2*>(q8);
                    if (sub == 0) {
                        output.mx_scales[static_cast<std::int64_t>(m) * (N >> 5) + (gn32 >> 5)] = e8;
                    }
                }
            }
            return;
        }
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            const int m0 = mt * 16 + group_id;
            const int m1 = m0 + 8;
            const int n0 = n_base + thr_in_g * 2;
            const int n1 = n0 + 1;
            if (m0 < M) {
                if (n0 < N) output.store(n0, m0, acc[mt][0]);
                if (n1 < N) output.store(n1, m0, acc[mt][1]);
            }
            if (m1 < M) {
                if (n0 < N) output.store(n0, m1, acc[mt][2]);
                if (n1 < N) output.store(n1, m1, acc[mt][3]);
            }
        }
    } else {
        __syncthreads();
        if (k_slice == 1) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                smem.red[row_warp][mt][group_id][thr_in_g * 2]         = acc[mt][0];
                smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1]     = acc[mt][1];
                smem.red[row_warp][mt][group_id + 8][thr_in_g * 2]     = acc[mt][2];
                smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (k_slice == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m0 = mt * 16 + group_id;
                const int m1 = m0 + 8;
                const int n0 = n_base + thr_in_g * 2;
                const int n1 = n0 + 1;
                if (m0 < M) {
                    if (n0 < N) output.store(n0, m0, acc[mt][0] + smem.red[row_warp][mt][group_id][thr_in_g * 2]);
                    if (n1 < N) output.store(n1, m0, acc[mt][1] + smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1]);
                }
                if (m1 < M) {
                    if (n0 < N) output.store(n0, m1, acc[mt][2] + smem.red[row_warp][mt][group_id + 8][thr_in_g * 2]);
                    if (n1 < N) output.store(n1, m1, acc[mt][3] + smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1]);
                }
            }
        }
    }
}

template <int MTiles, class Output>
void launch_mxfp8_small_m(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                          std::int32_t tokens, const Mxfp8Weight& w, Output output,
                          cudaStream_t stream) {
    bool needs_32_cols = false;
    if constexpr (std::is_same_v<Output, detail::OutClampedRelu2>) {
        needs_32_cols = (output.mx_codes != nullptr && output.mx_scales != nullptr);
    }
    if (w.k <= 1024) {
        const int blocks = div_up(w.n, 64);
        CUDA_CHECK(pdl_launch(mxfp8_gemm_small_m_kernel<MTiles, 8, 1, Output>, dim3(blocks),
                              dim3(256), 0, stream, a_codes, a_scales, w.codes, w.scales, tokens,
                              w.n, w.k, output));
    } else if (w.n <= 4096 && !needs_32_cols) {
        // 128 threads (16 N-rows/CTA, KSplit=2): 128 CTAs for shared_w1, 192 CTAs for shared_w2!
        const int blocks = div_up(w.n, 16);
        CUDA_CHECK(pdl_launch(mxfp8_gemm_small_m_kernel<MTiles, 2, 2, Output>, dim3(blocks),
                              dim3(128), 0, stream, a_codes, a_scales, w.codes, w.scales, tokens,
                              w.n, w.k, output));
    } else {
        const int blocks = div_up(w.n, 32);
        CUDA_CHECK(pdl_launch(mxfp8_gemm_small_m_kernel<MTiles, 4, 2, Output>, dim3(blocks),
                              dim3(256), 0, stream, a_codes, a_scales, w.codes, w.scales, tokens,
                              w.n, w.k, output));
    }
}

template <class Output>
void launch_mxfp8_gemm(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                       std::int32_t tokens, const Mxfp8Weight& w, Output output,
                       cudaStream_t stream) {
    bool needs_32_cols = false;
    if constexpr (std::is_same_v<Output, detail::OutClampedRelu2>) {
        needs_32_cols = (output.mx_codes != nullptr && output.mx_scales != nullptr);
    }
    if (!mxfp8_use_ref_mma() && tokens <= 16) {
        launch_mxfp8_small_m<1>(a_codes, a_scales, tokens, w, output, stream);
        return;
    }
    if (!mxfp8_use_ref_mma() && tokens <= 32 && (w.n > 4096 || mxfp8_small_m_all())) {
        launch_mxfp8_small_m<2>(a_codes, a_scales, tokens, w, output, stream);
        return;
    }
    if (tokens <= 16) {
        if (w.n <= 4096 && !needs_32_cols) {
            launch_mxfp8_gemm_cfg<16, 16, 1, 2, 3>(a_codes, a_scales, tokens, w, output, stream);
        } else {
            launch_mxfp8_gemm_cfg<16, 32, 1, 4, 3>(a_codes, a_scales, tokens, w, output, stream);
        }
    } else if (tokens <= 32) {
        launch_mxfp8_gemm_cfg<32, 64, 2, 4, 3>(a_codes, a_scales, tokens, w, output, stream);
    } else if (tokens <= 256) {
        launch_mxfp8_prefill_cfg<64, 128, 2, 4, 3, 8, 2>(a_codes, a_scales, tokens, w, output,
                                                         stream);
    } else {
        if (try_launch_mxfp8_prefill_streamk(a_codes, a_scales, tokens, w, output, stream)) {
            return;
        }
        launch_mxfp8_prefill_cfg<128, 128, 2, 4, 2, 8, 2>(a_codes, a_scales, tokens, w, output,
                                                          stream);
    }
}

namespace {

bool blood_ptx_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("CHONKENGINE_BLOOD_PTX");
        if (!v || !*v) return true;
        return std::atoi(v) != 0;
    }();
    return enabled;
}

}  // namespace

template <LinearEpilogue Kind>
void dispatch_mxfp8_kind(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp8Weight& w,
                         const LinearEpilogueParams& ep, void* workspace,
                         std::size_t workspace_bytes, cudaStream_t stream, Mxfp8LinearPath path) {
    using Traits = detail::EpilogueTraits<Kind>;
    auto output  = Traits::make(ep, w.n);

    const bool wants_fused_mx =
        (Kind == LinearEpilogue::ClampedRelu2 && ep.out_mx_codes != nullptr &&
         ep.out_mx_scales != nullptr);
    if (wants_fused_mx && (w.n & 31) != 0) {
        throw std::invalid_argument("linear_mxfp8: fused ClampedRelu2->MXFP8 requires n % 32 == 0");
    }

    const bool use_a8 =
        (path == Mxfp8LinearPath::A8Prequantized) ||
        (path == Mxfp8LinearPath::A8) ||
        (path == Mxfp8LinearPath::Auto && (tokens > 8 || (wants_fused_mx && ep.out == nullptr)));

    if (!use_a8) {
        if (ep.out == nullptr) {
            throw std::invalid_argument("linear_mxfp8: A16 path requires non-null epilogue.out");
        }
        if constexpr (Kind == LinearEpilogue::StoreBf16) {
            if (blood_ptx_enabled() && ep.head_tiles == nullptr && !wants_fused_mx &&
                blood_ptx::can_dispatch_mxfp8(tokens, w.n, w.k, /*relu2=*/false)) {
                CUDA_CHECK(blood_ptx::launch_mxfp8(x, w.codes, w.scales, ep.out, tokens, w.n, w.k,
                                                   /*relu2=*/false, stream, /*pdl=*/true));
                return;
            }
        } else if constexpr (Kind == LinearEpilogue::ClampedRelu2) {
            if (blood_ptx_enabled() && ep.head_tiles == nullptr && !wants_fused_mx &&
                ep.clamp_scale == 16.0f &&
                blood_ptx::can_dispatch_mxfp8(tokens, w.n, w.k, /*relu2=*/true)) {
                CUDA_CHECK(blood_ptx::launch_mxfp8(x, w.codes, w.scales, ep.out, tokens, w.n, w.k,
                                                   /*relu2=*/true, stream, /*pdl=*/true));
                return;
            }
        }
        // Handle arbitrary tokens in A16 mode by chunking in groups of 16 if T > 16.
        for (std::int32_t off = 0; off < tokens; off += 16) {
            const std::int32_t chunk = std::min<std::int32_t>(16, tokens - off);
            auto sub_ep              = ep;
            if constexpr (Kind == LinearEpilogue::StoreF32) {
                sub_ep.out = static_cast<float*>(ep.out) + static_cast<std::int64_t>(off) * w.n;
            } else {
                sub_ep.out =
                    static_cast<__nv_bfloat16*>(ep.out) + static_cast<std::int64_t>(off) * w.n;
            }
            dispatch_mxfp8_gemv(x + static_cast<std::int64_t>(off) * w.k, chunk, w,
                                Traits::make(sub_ep, w.n), stream);
        }
        if (wants_fused_mx) {
            quantize_activations_mxfp8(static_cast<const __nv_bfloat16*>(ep.out), tokens, w.n,
                                       ep.out_mx_codes, ep.out_mx_scales, stream);
        }
        return;
    }

    const std::size_t codes_bytes  = align256(static_cast<std::size_t>(tokens) * w.k);
    const std::size_t scales_bytes = align256(static_cast<std::size_t>(tokens) * (w.k >> 5));
    if (workspace == nullptr || workspace_bytes < codes_bytes + scales_bytes) {
        throw std::invalid_argument("linear_mxfp8: insufficient workspace for MXFP8 activations");
    }
    auto* a_codes  = static_cast<std::uint8_t*>(workspace);
    auto* a_scales = a_codes + codes_bytes;
    if (path != Mxfp8LinearPath::A8Prequantized) {
        quantize_activations_mxfp8(x, tokens, w.k, a_codes, a_scales, stream);
    }
    launch_mxfp8_gemm(a_codes, a_scales, tokens, w, output, stream);
}


// -----------------------------------------------------------------------------
// 4. Low-bit A16 GEMV for narrow decode steps (NVFP4 and Q6 share the kernel).
//    One lane reads 32 consecutive weights, so a warp iteration streams 1024 columns of one row.
//    A format supplies the block load, its two block-16 scales and an exact FP32 decode of 8 weights.
// -----------------------------------------------------------------------------
struct Nvfp4Format {
    using Weight = Nvfp4Weight;
    struct Block {
        uint4 codes;
    };

    __device__ __forceinline__ static Block load(const Weight& w, std::int32_t row, std::int32_t kb,
                                                 std::uint64_t pol) {
        return {ld_mxfp8_u4(w.codes + static_cast<std::int64_t>(row) * (w.k >> 1) + kb * 16, pol)};
    }
    __device__ __forceinline__ static float2 scales(const Weight& w, std::int32_t row,
                                                    std::int32_t kb) {
        const std::uint32_t f = mx::f16x2_from_e4m3x2(__ldg(reinterpret_cast<const std::uint16_t*>(
            w.scales + static_cast<std::int64_t>(row) * (w.k >> 4) + kb * 2)));
        return __half22float2(*reinterpret_cast<const __half2*>(&f));
    }
    __device__ __forceinline__ static void decode8(const Block& b, int g, float2 (&out)[4]) {
        const std::uint32_t words[4] = {b.codes.x, b.codes.y, b.codes.z, b.codes.w};
        std::uint32_t f[4];
        mx::f16x2_from_e2m1x8(words[g], f);
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = __half22float2(*reinterpret_cast<const __half2*>(&f[j]));
    }
};

// Block-32 symmetric INT6. Format from nemochonk-nano-95b-dgx-spark, see NOTICE.
struct Q6Format {
    using Weight = Q6Weight;
    struct Block {
        uint4 lo;
        uint2 hi;
    };

    __device__ __forceinline__ static Block load(const Weight& w, std::int32_t row, std::int32_t kb,
                                                 std::uint64_t pol) {
        Block b;
        b.lo = ld_mxfp8_u4(w.lo4 + static_cast<std::int64_t>(row) * (w.k >> 1) + kb * 16, pol);
        const std::uint8_t* hp = w.hi2 + static_cast<std::int64_t>(row) * (w.k >> 2) + kb * 8;
        if constexpr (l2::hinted<l2::Evict::first>) {
            asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
                         : "=r"(b.hi.x), "=r"(b.hi.y)
                         : "l"(hp), "l"(pol));
        } else {
            asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                         : "=r"(b.hi.x), "=r"(b.hi.y)
                         : "l"(hp));
        }
        return b;
    }
    __device__ __forceinline__ static float2 scales(const Weight& w, std::int32_t row,
                                                    std::int32_t kb) {
        const std::uint32_t f = mx::f16x2_from_e4m3x2(
            __ldg(w.scales + static_cast<std::int64_t>(row) * (w.k >> 5) + kb));
        const float s = __half22float2(*reinterpret_cast<const __half2*>(&f)).x;
        return make_float2(s, s);
    }
    __device__ __forceinline__ static void decode8(const Block& b, int g, float2 (&out)[4]) {
        const std::uint32_t words[4] = {b.lo.x, b.lo.y, b.lo.z, b.lo.w};
        const std::uint32_t lo       = words[g];
        const std::uint32_t hi       = (g < 2 ? b.hi.x : b.hi.y) >> ((g & 1) * 16);
        // OR-ing the 6-bit code into the mantissa of 2^23 converts it exactly with one FP32 add.
        const auto value = [&](int i) {
            const std::uint32_t u = ((lo >> (i * 4)) & 0xFu) | (((hi >> (i * 2)) & 0x3u) << 4);
            return __uint_as_float(0x4B000000u | u) - 8388640.0f;  // 2^23 + 32
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = make_float2(value(2 * j), value(2 * j + 1));
    }
};

__device__ __forceinline__ uint2 ld_evict_first_u2(const void* p, std::uint64_t pol) {
    uint2 v;
    if constexpr (l2::hinted<l2::Evict::first>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(p));
    }
    return v;
}

__device__ __forceinline__ std::uint32_t ld_evict_first_u1(const void* p, std::uint64_t pol) {
    std::uint32_t v;
    if constexpr (l2::hinted<l2::Evict::first>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
                     : "=r"(v)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                     : "=r"(v)
                     : "l"(p));
    }
    return v;
}

// Block-32 symmetric INT5 (5.25 bpw): 16B lo4 + 4B hi1 + 1B E4M3 scale.
struct Q5Format {
    using Weight = Q5Weight;
    struct Block {
        uint4 lo;
        std::uint32_t hi;
    };

    __device__ __forceinline__ static Block load(const Weight& w, std::int32_t row, std::int32_t kb,
                                                 std::uint64_t pol) {
        const std::int64_t row64 = row;
        Block b;
        b.lo = ld_mxfp8_u4(w.lo4 + row64 * (w.k >> 1) + static_cast<std::int64_t>(kb) * 16, pol);
        b.hi = ld_evict_first_u1(w.hi1 + row64 * (w.k >> 3) + static_cast<std::int64_t>(kb) * 4, pol);
        return b;
    }
    __device__ __forceinline__ static float2 scales(const Weight& w, std::int32_t row,
                                                    std::int32_t kb) {
        const std::uint32_t f = mx::f16x2_from_e4m3x2(
            __ldg(w.scales + static_cast<std::int64_t>(row) * (w.k >> 5) + kb));
        const float s = __half22float2(*reinterpret_cast<const __half2*>(&f)).x;
        return make_float2(s, s);
    }
    __device__ __forceinline__ static void decode8(const Block& b, int g, float2 (&out)[4]) {
        const std::uint32_t words[4] = {b.lo.x, b.lo.y, b.lo.z, b.lo.w};
        const std::uint32_t lo       = words[g];
        const std::uint32_t hi       = b.hi >> (g * 8);
        const auto value = [&](int i) {
            const std::uint32_t u = ((lo >> (i * 4)) & 0xFu) | (((hi >> i) & 1u) << 4);
            return __uint_as_float(0x4B000000u | u) - 8388624.0f;  // 2^23 + 16
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = make_float2(value(2 * j), value(2 * j + 1));
    }
};

// Additive separable 64-level split-plane Q6 ([-28..+35] with signed E4M3 block-32 scales):
//   u = (h3 << 3) | l3 in [0..63]
//   exact(h3, l3) = u - 28  =  (8*h3 - 24.5) + (l3 - 3.5)  =  coarse(h3) + res(l3).
// Zero branches, zero LUTs: mantissa-OR into 2^23 (0x4B000000) + 1 FP32 subtract!

// Full exact 6-bit split-plane format (reads both hi3 and lo3).
struct Q6SplitFormat {
    using Weight = Q6SplitWeight;
    struct Block {
        uint2 hi_lo2;
        std::uint32_t hi_b2;
        uint2 lo_lo2;
        std::uint32_t lo_b2;
    };

    __device__ __forceinline__ static Block load(const Weight& w, std::int32_t row, std::int32_t kb,
                                                 std::uint64_t pol) {
        const std::int64_t row64 = row;
        const std::int64_t off2  = row64 * (w.k >> 2) + static_cast<std::int64_t>(kb) * 8;
        const std::int64_t off1  = row64 * (w.k >> 3) + static_cast<std::int64_t>(kb) * 4;
        Block b;
        b.hi_lo2 = ld_evict_first_u2(w.hi3_lo2 + off2, pol);
        b.hi_b2  = ld_evict_first_u1(w.hi3_b2 + off1, pol);
        b.lo_lo2 = ld_evict_first_u2(w.lo3_lo2 + off2, pol);
        b.lo_b2  = ld_evict_first_u1(w.lo3_b2 + off1, pol);
        return b;
    }
    __device__ __forceinline__ static float2 scales(const Weight& w, std::int32_t row,
                                                    std::int32_t kb) {
        const std::uint32_t f = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(
            __ldg(w.scales + static_cast<std::int64_t>(row) * (w.k >> 5) + kb)));
        const float s = __half22float2(*reinterpret_cast<const __half2*>(&f)).x;
        return make_float2(s, s);
    }
    __device__ __forceinline__ static void decode8(const Block& b, int g, float2 (&out)[4]) {
        const std::uint32_t h_lo2 = ((g < 2 ? b.hi_lo2.x : b.hi_lo2.y) >> ((g & 1) * 16));
        const std::uint32_t h_b2  = b.hi_b2 >> (g * 8);
        const std::uint32_t l_lo2 = ((g < 2 ? b.lo_lo2.x : b.lo_lo2.y) >> ((g & 1) * 16));
        const std::uint32_t l_b2  = b.lo_b2 >> (g * 8);
        const auto value = [&](int i) {
            const std::uint32_t h3 = ((h_lo2 >> (i * 2)) & 3u) | (((h_b2 >> i) & 1u) << 2);
            const std::uint32_t l3 = ((l_lo2 >> (i * 2)) & 3u) | (((l_b2 >> i) & 1u) << 2);
            const std::uint32_t u  = (h3 << 3) | l3;
            return __uint_as_float(0x4B000000u | u) - 8388636.0f;  // 2^23 + 28
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = make_float2(value(2 * j), value(2 * j + 1));
    }
};

// Coarse 3-bit plane only (Stage 1: zero lo3 reads -> 3.25 bits/wt total!).
struct Q6SplitCoarseFormat {
    using Weight = Q6SplitWeight;
    struct Block {
        uint2 hi_lo2;
        std::uint32_t hi_b2;
    };

    __device__ __forceinline__ static Block load(const Weight& w, std::int32_t row, std::int32_t kb,
                                                 std::uint64_t pol) {
        const std::int64_t row64 = row;
        Block b;
        b.hi_lo2 = ld_evict_first_u2(w.hi3_lo2 + row64 * (w.k >> 2) + static_cast<std::int64_t>(kb) * 8, pol);
        b.hi_b2  = ld_evict_first_u1(w.hi3_b2 + row64 * (w.k >> 3) + static_cast<std::int64_t>(kb) * 4, pol);
        return b;
    }
    __device__ __forceinline__ static float2 scales(const Weight& w, std::int32_t row,
                                                    std::int32_t kb) {
        return Q6SplitFormat::scales(w, row, kb);
    }
    __device__ __forceinline__ static void decode8_2x(const Block& b, int g, float2 (&out)[4]) {
        const std::uint32_t h_lo2 = ((g < 2 ? b.hi_lo2.x : b.hi_lo2.y) >> ((g & 1) * 16));
        const std::uint32_t h_b2  = b.hi_b2 >> (g * 8);
        const auto value = [&](int i) {
            const std::uint32_t h3 = ((h_lo2 >> (i * 2)) & 3u) | (((h_b2 >> i) & 1u) << 2);
            return __uint_as_float(0x4B000000u | (h3 << 4)) - 8388657.0f;  // 16*h3 - 49
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = make_float2(value(2 * j), value(2 * j + 1));
    }
};

// Residual 3-bit plane only (Stage 2: zero hi3 reads -> -48% Stage 2 DRAM!).
struct Q6SplitResidualFormat {
    using Weight = Q6SplitWeight;
    struct Block {
        uint2 lo_lo2;
        std::uint32_t lo_b2;
    };

    __device__ __forceinline__ static Block load(const Weight& w, std::int32_t row, std::int32_t kb,
                                                 std::uint64_t pol) {
        const std::int64_t row64 = row;
        Block b;
        b.lo_lo2 = ld_evict_first_u2(w.lo3_lo2 + row64 * (w.k >> 2) + static_cast<std::int64_t>(kb) * 8, pol);
        b.lo_b2  = ld_evict_first_u1(w.lo3_b2 + row64 * (w.k >> 3) + static_cast<std::int64_t>(kb) * 4, pol);
        return b;
    }
    __device__ __forceinline__ static float scale_half(const Weight& w, std::int32_t row,
                                                       std::int32_t kb) {
        const std::uint32_t f = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(
            __ldg(w.scales + static_cast<std::int64_t>(row) * (w.k >> 5) + kb)));
        return __half22float2(*reinterpret_cast<const __half2*>(&f)).x * 0.5f;
    }
    __device__ __forceinline__ static void decode8_2x(const Block& b, int g, float2 (&out)[4]) {
        const std::uint32_t l_lo2 = ((g < 2 ? b.lo_lo2.x : b.lo_lo2.y) >> ((g & 1) * 16));
        const std::uint32_t l_b2  = b.lo_b2 >> (g * 8);
        const auto value = [&](int i) {
            const std::uint32_t l3 = ((l_lo2 >> (i * 2)) & 3u) | (((l_b2 >> i) & 1u) << 2);
            return __uint_as_float(0x4B000000u | (l3 << 1)) - 8388615.0f;  // 2*l3 - 7
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = make_float2(value(2 * j), value(2 * j + 1));
    }
};

// -----------------------------------------------------------------------------
// 5. 2-Stage Coarse-to-Fine Screened Q6Split lm_head (1 <= T <= 32, StoreF32).
//    Zero extra VRAM, 100% CUDA-graph capturable, exact top-64/128 parity with full Q6Split,
//    per-row exact_row_mask_dev support, deterministic ties, lo3-only residual Stage 2!
// -----------------------------------------------------------------------------
constexpr float kQ6ScreenPrunedLogit = -1e30f;
constexpr int kQ6ScreenHistBins      = 2048;  // 11-bit radix pass -> 2 passes = 22-bit precision
constexpr int kQ6ScreenHistSplits    = 16;

}  // namespace

namespace detail {
struct Q6ScreenMeta {
    std::uint32_t screen_mask;   // bit t == 1 => token t uses 2-stage coarse->lo3 screening
    std::uint32_t exact_mask;    // bit t == 1 => token t runs exact full Q6Split directly
    std::uint32_t cand_count;    // unique surviving candidate rows in cand_rows[]
    std::uint32_t reserved;
    std::uint32_t b1[32];        // top 11-bit threshold bin per token
    std::uint32_t need1[32];     // count needed inside bin b1 per token
    std::uint32_t above1[32];    // count strictly above bin b1 per token
    std::uint32_t refine_b1[32]; // 1 if bin b1 needs 2nd 11-bit pass, else 0
};
static_assert(sizeof(Q6ScreenMeta) <= 768);
}  // namespace detail

namespace {

using detail::Q6ScreenMeta;

struct Q6ScreenWorkspace {
    Q6ScreenMeta* meta;
    std::uint32_t* hist1;     // [max_tokens][2048]
    std::uint32_t* hist2;     // [max_tokens][2048]
    std::int32_t* cand_rows;  // [n]
    std::uint32_t* cand_mask; // [n] per-candidate bitmask of selecting tokens
};

inline Q6ScreenWorkspace bind_q6_screen_ws(void* workspace, std::int32_t n,
                                           std::int32_t tokens) noexcept {
    auto* base                 = static_cast<std::uint8_t*>(workspace);
    const std::size_t meta_sz  = align256(sizeof(Q6ScreenMeta));
    const std::size_t hist_sz  = align256(static_cast<std::size_t>(tokens) * kQ6ScreenHistBins * sizeof(std::uint32_t));
    const std::size_t cand_sz  = align256(static_cast<std::size_t>(n) * sizeof(std::int32_t));
    Q6ScreenWorkspace sw{};
    sw.meta      = reinterpret_cast<Q6ScreenMeta*>(base);
    sw.hist1     = reinterpret_cast<std::uint32_t*>(base + meta_sz);
    sw.hist2     = reinterpret_cast<std::uint32_t*>(base + meta_sz + hist_sz);
    sw.cand_rows = reinterpret_cast<std::int32_t*>(base + meta_sz + 2u * hist_sz);
    sw.cand_mask = reinterpret_cast<std::uint32_t*>(base + meta_sz + 2u * hist_sz + cand_sz);
    return sw;
}

__device__ __forceinline__ std::uint32_t q6_screen_ord_f32(float v) {
    std::uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) bits = __float_as_uint(kQ6ScreenPrunedLogit);
    if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;  // canonicalize -0.0f -> +0.0f
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Parallel 256-thread descending scan of a 2048-bin histogram in SMEM (~1 us).
// Returns (out_bin, out_above, out_cnt) such that out_above < target <= out_above + out_cnt.
__device__ __forceinline__ void q6_screen_hist_find_bin(
    const std::uint32_t* __restrict__ hist, std::uint32_t target,
    std::uint32_t& out_bin, std::uint32_t& out_above, std::uint32_t& out_cnt) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    std::uint32_t c[8];
    std::uint32_t lsum = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int bin = (kQ6ScreenHistBins - 1) - (tid * 8 + j);
        c[j]          = hist[bin];
        lsum += c[j];
    }

    std::uint32_t w_incl = lsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const std::uint32_t up = __shfl_up_sync(0xffffffffu, w_incl, off);
        if (lane >= off) w_incl += up;
    }

    __shared__ std::uint32_t s_warp[8];
    __shared__ std::uint32_t s_res[3];
    if (lane == 31) s_warp[warp] = w_incl;
    if (tid == 0) {
        s_res[0] = 0u;
        s_res[1] = 0u;
        s_res[2] = 0u;
    }
    __syncthreads();

    std::uint32_t warp_excl = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) warp_excl += s_warp[w];
    }
    std::uint32_t running = warp_excl + (w_incl - lsum);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const std::uint32_t next = running + c[j];
        if (running < target && next >= target) {
            s_res[0] = static_cast<std::uint32_t>((kQ6ScreenHistBins - 1) - (tid * 8 + j));
            s_res[1] = running;
            s_res[2] = c[j];
        }
        running = next;
    }
    __syncthreads();
    out_bin   = s_res[0];
    out_above = s_res[1];
    out_cnt   = s_res[2];
    __syncthreads();
}

// Compute CTA-uniform (screen_mask, exact_mask) for `live_tokens` in [1..32] and initialize
// meta + hist1/hist2 inside Stage 1 so PDL overlap with final_norm remains unbroken.
template <int kThreads, bool HasTiles>
__device__ __forceinline__ void q6_screen_resolve_masks(
    int tid, std::int32_t n, std::int32_t live_tokens, const HeadTiles* tiles,
    const std::int32_t* force_exact_dev, const std::uint32_t* exact_row_mask_dev,
    Q6ScreenMeta* meta, std::uint32_t* hist1, std::uint32_t* hist2,
    std::uint32_t& screen_mask_out, std::uint32_t& exact_mask_out) {
    const std::uint32_t all_mask =
        (live_tokens >= 32) ? 0xFFFFFFFFu : ((1u << static_cast<unsigned>(live_tokens)) - 1u);
    std::uint32_t exact_mask = 0u;
    if (force_exact_dev != nullptr && *pdl_coherent(force_exact_dev) != 0) {
        exact_mask = all_mask;
    }
    bool all_tiles_active = true;
    if constexpr (HasTiles) {
        const HeadTiles* tiles_coh = pdl_coherent(tiles);
        if (tiles_coh != nullptr) {
            if (tiles_coh->force_exact != 0) {
                exact_mask = all_mask;
            }
            exact_mask |= (static_cast<std::uint32_t>(tiles_coh->exact_row_mask) & all_mask);
            const int num_tiles = div_up(n, HeadTiles::kRows);
            const int num_words = min(HeadTiles::kWords, div_up(num_tiles, 32));
            bool my_all         = true;
            for (int wi = tid; wi < num_words; wi += kThreads) {
                const int rem_bits = num_tiles - wi * 32;
                const std::uint32_t expected =
                    (rem_bits >= 32) ? 0xFFFFFFFFu : ((1u << rem_bits) - 1u);
                if ((static_cast<std::uint32_t>(tiles_coh->bits[wi]) & expected) != expected) {
                    my_all = false;
                }
            }
            all_tiles_active = (__syncthreads_and(my_all) != 0);
        }
    }
    if (exact_row_mask_dev != nullptr) {
        exact_mask |= (*pdl_coherent(exact_row_mask_dev) & all_mask);
    }
    if (!all_tiles_active && exact_mask == 0u) {
        exact_mask = all_mask;  // legacy sparse HeadTiles without per-row exact mask
    }
    const std::uint32_t screen_mask = all_mask & ~exact_mask;

    if (blockIdx.x == 0 && tid == 0) {
        meta->screen_mask = screen_mask;
        meta->exact_mask  = exact_mask;
        meta->cand_count  = 0u;
#pragma unroll
        for (int t = 0; t < 32; ++t) meta->refine_b1[t] = 0u;
    }
    if (screen_mask != 0u) {
        const int init_ctas = min(static_cast<int>(gridDim.x), 32);
        if (static_cast<int>(blockIdx.x) < init_ctas) {
            const std::int32_t total_bins = live_tokens * kQ6ScreenHistBins;
            const int gtid                = static_cast<int>(blockIdx.x) * kThreads + tid;
            const int stride              = init_ctas * kThreads;
            for (std::int32_t i = gtid; i < total_bins; i += stride) {
                hist1[i] = 0u;
                hist2[i] = 0u;
            }
        }
    }
    screen_mask_out = screen_mask;
    exact_mask_out  = exact_mask;
}

// Stage 1 (T = 1..8): pure 3-bit coarse plane ONLY (zero lo3 loads, zero exact-path register bloat!).
template <int Tokens, int RowsPerWarp, int RowWarps, bool HasTiles>
__global__ __launch_bounds__(RowWarps * 32) void q6_split_screen_stage1_kernel(
    const __nv_bfloat16* x, Q6SplitWeight w, float* logits, const HeadTiles* tiles,
    const std::int32_t* force_exact_dev, const std::uint32_t* exact_row_mask_dev,
    Q6ScreenMeta* meta, std::uint32_t* hist1, std::uint32_t* hist2) {
    constexpr int kThreads = RowWarps * 32;
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int row_base     = (static_cast<int>(blockIdx.x) * RowWarps + warp) * RowsPerWarp;

    pdl_trigger();

    const std::int32_t k_blocks = w.k >> 5;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();

    struct CoarseRowBlocks {
        Q6SplitCoarseFormat::Block codes[RowsPerWarp];
        float2 scales[RowsPerWarp];
    };
    const auto load_coarse = [&](std::int32_t kb) {
        CoarseRowBlocks b;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = min(row_base + r, w.n - 1);
            b.codes[r]             = Q6SplitCoarseFormat::load(w, row, kb, pol);
            b.scales[r]            = Q6SplitCoarseFormat::scales(w, row, kb);
        }
        return b;
    };

    CoarseRowBlocks cur;
    if (lane < k_blocks) cur = load_coarse(lane);

    pdl_wait();
    x = pdl_coherent(x);

    std::uint32_t screen_mask = 0u, exact_mask = 0u;
    q6_screen_resolve_masks<kThreads, HasTiles>(tid, w.n, Tokens, tiles, force_exact_dev,
                                                exact_row_mask_dev, meta, hist1, hist2, screen_mask,
                                                exact_mask);
    if (screen_mask == 0u || row_base >= w.n) return;

    float acc[RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
    }

    for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
        CoarseRowBlocks next;
        if (kb + 32 < k_blocks) next = load_coarse(kb + 32);

        float dot[RowsPerWarp][Tokens];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) dot[r][t] = 0.0f;
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float2 wf[RowsPerWarp][4];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                Q6SplitCoarseFormat::decode8_2x(cur.codes[r], g, wf[r]);
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if ((screen_mask >> t) & 1u) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(
                        x + static_cast<std::int64_t>(t) * w.k + kb * 32 + g * 8);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xf = __bfloat1622float2(x2[j]);
#pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            dot[r][t] = fmaf(xf.x, wf[r][j].x, fmaf(xf.y, wf[r][j].y, dot[r][t]));
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float sc = cur.scales[r].x * 0.5f;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if ((screen_mask >> t) & 1u) {
                    acc[r][t] = fmaf(dot[r][t], sc, acc[r][t]);
                }
            }
        }
        cur = next;
    }

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = row_base + r;
        if (row >= w.n) continue;
        const float row_scale = __ldg(w.row_scales + row);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if ((screen_mask >> t) & 1u) {
                const float total = warp_sum(acc[r][t]);
                if (lane == 0) {
                    logits[static_cast<std::int64_t>(t) * w.n + row] = total * row_scale;
                }
            }
        }
    }
}

// Stage 1 BF16-MMA (T = 9..32): Tensor Core m16n8k16 on exact BF16 2*coarse (16*h3 - 49).
// Reads ONLY hi3 + scales (3.25 bits/wt), 4-shuffle register-B transpose, zero B-SMEM!
template <int MTiles, int RowWarps, int KSplit, bool HasTiles>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void q6_split_screen_stage1_mma_kernel(
    const __nv_bfloat16* x, Q6SplitWeight w, std::int32_t live_tokens, float* logits,
    const HeadTiles* tiles, const std::int32_t* force_exact_dev,
    const std::uint32_t* exact_row_mask_dev, Q6ScreenMeta* meta, std::uint32_t* hist1,
    std::uint32_t* hist2) {
    constexpr int kThreads = RowWarps * KSplit * 32;
    constexpr int kBM      = MTiles * 16;
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int row_warp     = warp / KSplit;
    const int k_slice      = warp % KSplit;
    const int tid_in_ks    = row_warp * 32 + lane;
    const int group_id     = lane >> 2;
    const int thr_in_g     = lane & 3;
    const int cta_n_base   = static_cast<int>(blockIdx.x) * RowWarps * 8;
    const int n_base       = cta_n_base + row_warp * 8;

    pdl_trigger();

    const int b_row             = n_base + group_id;
    const bool b_valid          = (b_row < w.n);
    const std::int32_t k_blocks = w.k >> 5;
    const std::int32_t k_step   = KSplit * 32;
    const std::int32_t num_iter = (w.k + k_step - 1) / k_step;

    struct CoarseReg {
        std::uint16_t h_lo2;
        std::uint8_t h_b2;
        float sc_half;
    };
    const auto load_b = [&](std::int32_t k0) -> CoarseReg {
        CoarseReg r{0u, 0u, 0.0f};
        if (b_valid && k0 < w.k) {
            const std::int32_t kb    = k0 >> 5;
            const std::int64_t row64 = b_row;
            r.h_lo2 = __ldg(reinterpret_cast<const std::uint16_t*>(
                w.hi3_lo2 + row64 * (w.k >> 2) + static_cast<std::int64_t>(kb) * 8 + thr_in_g * 2));
            r.h_b2  = __ldg(w.hi3_b2 + row64 * (w.k >> 3) + static_cast<std::int64_t>(kb) * 4 + thr_in_g);
            if (thr_in_g == 0) {
                const std::uint32_t f = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(
                    __ldg(w.scales + row64 * k_blocks + kb)));
                r.sc_half = __half22float2(*reinterpret_cast<const __half2*>(&f)).x * 0.5f;
            }
        }
        return r;
    };

    const std::int32_t k0_init = k_slice * 32;
    CoarseReg b_cur            = load_b(k0_init);

    pdl_wait();
    x = pdl_coherent(x);

    std::uint32_t screen_mask = 0u, exact_mask = 0u;
    q6_screen_resolve_masks<kThreads, HasTiles>(tid, w.n, live_tokens, tiles, force_exact_dev,
                                                exact_row_mask_dev, meta, hist1, hist2, screen_mask,
                                                exact_mask);
    if (screen_mask == 0u) return;

    union SmemStage1Mma {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][kBM][64];
        } k;
        float red[RowWarps][MTiles][16][8];
    };
    __shared__ SmemStage1Mma smem;

    auto load_sa = [&](int buf, std::int32_t k0) {
        const bool k_ok = (k0 < w.k);
#pragma unroll
        for (int i = tid_in_ks; i < kBM * 4; i += RowWarps * 32) {
            const int r       = i >> 2;
            const int c_elems = (i & 3) * 8;
            const int c_bytes = (i & 3) * 16;
            const uint4 v     = (k_ok && r < live_tokens && ((screen_mask >> r) & 1u))
                                    ? *reinterpret_cast<const uint4*>(
                                          x + static_cast<std::int64_t>(r) * w.k + k0 + c_elems)
                                    : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.k.sA[buf][k_slice][r][mx_swiz16(r, c_bytes)]) = v;
        }
    };

    load_sa(0, k0_init);
    __syncthreads();

    float acc[MTiles][4];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }

    int buf = 0;
    for (std::int32_t it = 0; it < num_iter; ++it) {
        const std::int32_t k0   = it * k_step + k0_init;
        const std::int32_t k_nx = k0 + k_step;
        const bool has_next     = (it + 1 < num_iter);

        CoarseReg b_nx{0u, 0u, 0.0f};
        if (has_next) {
            b_nx = load_b(k_nx);
            load_sa(buf ^ 1, k_nx);
        }

        if (k0 < w.k) {
            auto c2x = [&](int i) -> float {
                const std::uint32_t h3 = ((b_cur.h_lo2 >> (i * 2)) & 3u) | (((b_cur.h_b2 >> i) & 1u) << 2);
                return __uint_as_float(0x4B000000u | (h3 << 4)) - 8388657.0f;
            };
            const std::uint32_t u0 = pack_bf16x2(c2x(0), c2x(1));
            const std::uint32_t u1 = pack_bf16x2(c2x(2), c2x(3));
            const std::uint32_t u2 = pack_bf16x2(c2x(4), c2x(5));
            const std::uint32_t u3 = pack_bf16x2(c2x(6), c2x(7));

            std::uint32_t b0_k0, b1_k0, b0_k1, b1_k1;
            mx_transpose_4x4_u32(u0, u1, u2, u3, thr_in_g, b0_k0, b1_k0, b0_k1, b1_k1);

            const float sc0 = __shfl_sync(0xffffffffu, b_cur.sc_half, (thr_in_g * 2) * 4);
            const float sc1 = __shfl_sync(0xffffffffu, b_cur.sc_half, (thr_in_g * 2 + 1) * 4);

#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m_base = mt * 16;
                const int a_r    = m_base + (lane & 15);
                const int a_c0   = (lane >> 4) * 16;
                const int a_c1   = 32 + a_c0;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                std::uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&smem.k.sA[buf][k_slice][a_r][mx_swiz16(a_r, a_c0)]));
                mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k0, b1_k0);
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&smem.k.sA[buf][k_slice][a_r][mx_swiz16(a_r, a_c1)]));
                mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k1, b1_k1);
                acc[mt][0] = fmaf(d0, sc0, acc[mt][0]);
                acc[mt][1] = fmaf(d1, sc1, acc[mt][1]);
                acc[mt][2] = fmaf(d2, sc0, acc[mt][2]);
                acc[mt][3] = fmaf(d3, sc1, acc[mt][3]);
            }
        }
        if (has_next) {
            b_cur = b_nx;
            __syncthreads();
            buf ^= 1;
        }
    }

    static_assert(KSplit == 2);
    __syncthreads();
    if (k_slice == 1) {
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            smem.red[row_warp][mt][group_id][thr_in_g * 2]         = acc[mt][0];
            smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1]     = acc[mt][1];
            smem.red[row_warp][mt][group_id + 8][thr_in_g * 2]     = acc[mt][2];
            smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1] = acc[mt][3];
        }
    }
    __syncthreads();
    if (k_slice == 0) {
        const int n0     = n_base + thr_in_g * 2;
        const int n1     = n0 + 1;
        const float rsc0 = (n0 < w.n) ? __ldg(w.row_scales + n0) : 0.0f;
        const float rsc1 = (n1 < w.n) ? __ldg(w.row_scales + n1) : 0.0f;
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            const int m0 = mt * 16 + group_id;
            const int m1 = m0 + 8;
            if (m0 < live_tokens && ((screen_mask >> m0) & 1u)) {
                const float v0 = (acc[mt][0] + smem.red[row_warp][mt][group_id][thr_in_g * 2]) * rsc0;
                const float v1 = (acc[mt][1] + smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1]) * rsc1;
                if ((w.n & 1) == 0 && n1 < w.n) {
                    *reinterpret_cast<float2*>(logits + static_cast<std::int64_t>(m0) * w.n + n0) =
                        make_float2(v0, v1);
                } else {
                    if (n0 < w.n) logits[static_cast<std::int64_t>(m0) * w.n + n0] = v0;
                    if (n1 < w.n) logits[static_cast<std::int64_t>(m0) * w.n + n1] = v1;
                }
            }
            if (m1 < live_tokens && ((screen_mask >> m1) & 1u)) {
                const float v2 = (acc[mt][2] + smem.red[row_warp][mt][group_id + 8][thr_in_g * 2]) * rsc0;
                const float v3 = (acc[mt][3] + smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1]) * rsc1;
                if ((w.n & 1) == 0 && n1 < w.n) {
                    *reinterpret_cast<float2*>(logits + static_cast<std::int64_t>(m1) * w.n + n0) =
                        make_float2(v2, v3);
                } else {
                    if (n0 < w.n) logits[static_cast<std::int64_t>(m1) * w.n + n0] = v2;
                    if (n1 < w.n) logits[static_cast<std::int64_t>(m1) * w.n + n1] = v3;
                }
            }
        }
    }
}

// Kernel 2a: Top 11-bit ordered-float radix histogram over L2-resident coarse logits.
__global__ __launch_bounds__(256) void q6_screen_hist1_kernel(
    const float* logits, std::int32_t n, const Q6ScreenMeta* meta, std::uint32_t* hist1) {
    pdl_trigger();
    pdl_wait();
    const int t = static_cast<int>(blockIdx.y);
    if (((pdl_coherent(meta)->screen_mask >> t) & 1u) == 0u) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.x);

    __shared__ std::uint32_t s_hist[kQ6ScreenHistBins];
#pragma unroll
    for (int i = tid; i < kQ6ScreenHistBins; i += 256) s_hist[i] = 0u;
    __syncthreads();

    const int chunk   = (n + kQ6ScreenHistSplits - 1) / kQ6ScreenHistSplits;
    const int r_begin = split * chunk;
    const int r_end   = min(n, r_begin + chunk);
    const float* rowp = pdl_coherent(logits) + static_cast<std::int64_t>(t) * n;

    for (int r = r_begin + tid; r < r_end; r += 256) {
        const std::uint32_t b1 = q6_screen_ord_f32(rowp[r]) >> 21;
        atomicAdd(&s_hist[b1], 1u);
    }
    __syncthreads();

    std::uint32_t* dst = hist1 + static_cast<std::size_t>(t) * kQ6ScreenHistBins;
#pragma unroll
    for (int i = tid; i < kQ6ScreenHistBins; i += 256) {
        const std::uint32_t v = s_hist[i];
        if (v != 0u) atomicAdd(&dst[i], v);
    }
}

// Kernel 2b: Finds exact 11-bit threshold bin b1 and builds 2nd 11-bit histogram inside bin b1.
__global__ __launch_bounds__(256) void q6_screen_hist2_kernel(
    const float* logits, std::int32_t n, std::int32_t k_cand, Q6ScreenMeta* meta,
    const std::uint32_t* hist1, std::uint32_t* hist2) {
    pdl_trigger();
    pdl_wait();
    Q6ScreenMeta* meta_coh = pdl_coherent(meta);
    const int t            = static_cast<int>(blockIdx.y);
    if (((meta_coh->screen_mask >> t) & 1u) == 0u) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.x);

    std::uint32_t b1 = 0u, above1 = 0u, cnt1 = 0u;
    q6_screen_hist_find_bin(pdl_coherent(hist1) + static_cast<std::size_t>(t) * kQ6ScreenHistBins,
                            static_cast<std::uint32_t>(k_cand), b1, above1, cnt1);
    const std::uint32_t need1 = static_cast<std::uint32_t>(k_cand) - above1;
    const bool need_refine    = (cnt1 > need1);

    if (split == 0 && tid == 0) {
        meta_coh->b1[t]        = b1;
        meta_coh->need1[t]     = need1;
        meta_coh->above1[t]    = above1;
        meta_coh->refine_b1[t] = need_refine ? 1u : 0u;
    }
    if (!need_refine) return;

    __shared__ std::uint32_t s_hist[kQ6ScreenHistBins];
#pragma unroll
    for (int i = tid; i < kQ6ScreenHistBins; i += 256) s_hist[i] = 0u;
    __syncthreads();

    const int chunk   = (n + kQ6ScreenHistSplits - 1) / kQ6ScreenHistSplits;
    const int r_begin = split * chunk;
    const int r_end   = min(n, r_begin + chunk);
    const float* rowp = pdl_coherent(logits) + static_cast<std::int64_t>(t) * n;

    for (int r = r_begin + tid; r < r_end; r += 256) {
        const std::uint32_t ord = q6_screen_ord_f32(rowp[r]);
        if ((ord >> 21) == b1) {
            atomicAdd(&s_hist[(ord >> 10) & 2047u], 1u);
        }
    }
    __syncthreads();

    std::uint32_t* dst = hist2 + static_cast<std::size_t>(t) * kQ6ScreenHistBins;
#pragma unroll
    for (int i = tid; i < kQ6ScreenHistBins; i += 256) {
        const std::uint32_t v = s_hist[i];
        if (v != 0u) atomicAdd(&dst[i], v);
    }
}

// Kernel 2c: Deterministic 22-bit threshold selection, per-candidate `cand_mask[]` emission,
// preserves `y_coarse` on selected `(row, t)` pairs for Stage 2's lo3-only residual add, and
// overwrites every unselected `(row, t)` pair (on screened tokens) with -1e30f!
__global__ __launch_bounds__(256) void q6_screen_select_emit_kernel(
    float* logits, std::int32_t n, std::int32_t tokens, Q6ScreenMeta* meta,
    const std::uint32_t* hist2, std::int32_t* cand_rows, std::uint32_t* cand_mask) {
    pdl_trigger();
    pdl_wait();
    Q6ScreenMeta* meta_coh          = pdl_coherent(meta);
    const std::uint32_t screen_mask = meta_coh->screen_mask;
    if (screen_mask == 0u) return;

    float* logits_coh              = pdl_coherent(logits);
    const std::uint32_t* hist2_coh = pdl_coherent(hist2);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ std::uint32_t s_thresh22[32];
    __shared__ std::uint32_t s_need2[32];
    __shared__ std::uint32_t s_take_all_b2[32];

    for (int t = 0; t < tokens; ++t) {
        if (((screen_mask >> t) & 1u) == 0u) continue;
        if (meta_coh->refine_b1[t] == 0u) {
            if (tid == 0) {
                s_thresh22[t]    = meta_coh->b1[t] << 11;
                s_need2[t]       = 0xFFFFFFFFu;
                s_take_all_b2[t] = 1u;
            }
        } else {
            std::uint32_t b2 = 0u, above2 = 0u, cnt2 = 0u;
            q6_screen_hist_find_bin(hist2_coh + static_cast<std::size_t>(t) * kQ6ScreenHistBins,
                                    meta_coh->need1[t], b2, above2, cnt2);
            if (tid == 0) {
                const std::uint32_t need2 = meta_coh->need1[t] - above2;
                const bool take_all       = (cnt2 <= need2 + 256u);
                s_thresh22[t]             = (meta_coh->b1[t] << 11) | b2;
                s_need2[t]                = need2;
                s_take_all_b2[t]          = take_all ? 1u : 0u;
            }
        }
    }
    __syncthreads();

    // 100% deterministic tie-breaking: if every screened token takes all ties in its boundary
    // bin (cnt2 <= need2 + 256, >99.999% of steps), run lock-free parallel sweep across all CTAs.
    // Otherwise (huge tie plateau), CTA 0 sweeps in strict ascending row-ID order.
    bool any_tie_limit = false;
    {
        std::uint32_t sm = screen_mask;
        while (sm) {
            const int t = __ffs(sm) - 1;
            sm &= (sm - 1u);
            if (s_take_all_b2[t] == 0u) any_tie_limit = true;
        }
    }

    const int n_aligned = (n + 31) & ~31;

    if (!any_tie_limit) {
        const int total_threads = static_cast<int>(gridDim.x) * 256;
        for (int base = static_cast<int>(blockIdx.x) * 256; base < n_aligned;
             base += total_threads) {
            const int r       = base + tid;
            const bool valid  = (r < n);
            std::uint32_t tmask = 0u;
            if (valid) {
                std::uint32_t sm = screen_mask;
                while (sm) {
                    const int t = __ffs(sm) - 1;
                    sm &= (sm - 1u);
                    float* lp               = logits_coh + static_cast<std::int64_t>(t) * n + r;
                    const std::uint32_t k22 = q6_screen_ord_f32(*lp) >> 10;
                    if (k22 >= s_thresh22[t]) {
                        tmask |= (1u << t);  // preserve y_coarse in *lp for Stage 2!
                    } else {
                        *lp = kQ6ScreenPrunedLogit;
                    }
                }
            }
            const bool keep     = (tmask != 0u);
            const unsigned mask = __ballot_sync(0xffffffffu, keep);
            if (mask != 0u) {
                std::uint32_t out_base = 0u;
                if (lane == 0) {
                    out_base = atomicAdd(&meta_coh->cand_count,
                                         static_cast<std::uint32_t>(__popc(mask)));
                }
                out_base = __shfl_sync(0xffffffffu, out_base, 0);
                if (keep) {
                    const std::uint32_t off =
                        static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                    cand_rows[out_base + off] = r;
                    cand_mask[out_base + off] = tmask;
                }
            }
        }
        return;
    }

    if (blockIdx.x != 0) return;

    __shared__ std::uint32_t s_taken[32];
    __shared__ std::uint32_t s_warp_cnt[8];
    if (tid < 32) s_taken[tid] = 0u;
    __syncthreads();

    for (int base = 0; base < n_aligned; base += 256) {
        const int r         = base + tid;
        const bool valid    = (r < n);
        std::uint32_t tmask = 0u;

        std::uint32_t sm = screen_mask;
        while (sm) {
            const int t = __ffs(sm) - 1;
            sm &= (sm - 1u);
            float* lp = valid ? (logits_coh + static_cast<std::int64_t>(t) * n + r) : nullptr;
            const std::uint32_t k22 = valid ? (q6_screen_ord_f32(*lp) >> 10) : 0u;
            const std::uint32_t th  = s_thresh22[t];
            bool keep_t             = valid && (k22 > th);
            const bool is_tie       = valid && (k22 == th);
            if (s_take_all_b2[t] != 0u) {
                if (is_tie) keep_t = true;
            } else {
                const unsigned bmask = __ballot_sync(0xffffffffu, is_tie);
                const std::uint32_t w_rank =
                    static_cast<std::uint32_t>(__popc(bmask & ((1u << lane) - 1u)));
                if (lane == 0) s_warp_cnt[warp] = static_cast<std::uint32_t>(__popc(bmask));
                __syncthreads();
                std::uint32_t before_w = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (w < warp) before_w += s_warp_cnt[w];
                }
                if (is_tie && (s_taken[t] + before_w + w_rank) < s_need2[t]) keep_t = true;
                __syncthreads();
                if (tid == 0) {
                    std::uint32_t tot = 0u;
#pragma unroll
                    for (int w = 0; w < 8; ++w) tot += s_warp_cnt[w];
                    s_taken[t] += tot;
                }
                __syncthreads();
            }
            if (valid) {
                if (keep_t) tmask |= (1u << t);
                else        *lp = kQ6ScreenPrunedLogit;
            }
        }

        const bool keep     = (tmask != 0u);
        const unsigned mask = __ballot_sync(0xffffffffu, keep);
        if (mask != 0u) {
            std::uint32_t out_base = 0u;
            if (lane == 0) {
                out_base =
                    atomicAdd(&meta_coh->cand_count, static_cast<std::uint32_t>(__popc(mask)));
            }
            out_base = __shfl_sync(0xffffffffu, out_base, 0);
            if (keep) {
                const std::uint32_t off =
                    static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                cand_rows[out_base + off] = r;
                cand_mask[out_base + off] = tmask;
            }
        }
    }
}

// Helper for Stage 2 lo3-only residual refinement on `MaxC` active token IDs of one candidate row.
template <int MaxC>
__device__ __forceinline__ void q6_stage2_refine_res_c(
    const __nv_bfloat16* x, const Q6SplitWeight& w, std::int32_t row, const int (&toks)[MaxC],
    int live_c, float* logits, std::int32_t k_blocks, int lane, std::uint64_t pol) {
    Q6SplitResidualFormat::Block cur_c{};
    float cur_s = 0.0f;
    if (lane < k_blocks) {
        cur_c = Q6SplitResidualFormat::load(w, row, lane, pol);
        cur_s = Q6SplitResidualFormat::scale_half(w, row, lane);
    }

    float acc[MaxC];
#pragma unroll
    for (int c = 0; c < MaxC; ++c) acc[c] = 0.0f;

    for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
        Q6SplitResidualFormat::Block next_c{};
        float next_s = 0.0f;
        if (kb + 32 < k_blocks) {
            next_c = Q6SplitResidualFormat::load(w, row, kb + 32, pol);
            next_s = Q6SplitResidualFormat::scale_half(w, row, kb + 32);
        }

        float dot[MaxC];
#pragma unroll
        for (int c = 0; c < MaxC; ++c) dot[c] = 0.0f;

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float2 wf[4];
            Q6SplitResidualFormat::decode8_2x(cur_c, g, wf);
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < live_c) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(
                        x + static_cast<std::int64_t>(toks[c]) * w.k + kb * 32 + g * 8);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xf = __bfloat1622float2(x2[j]);
                        dot[c]          = fmaf(xf.x, wf[j].x, fmaf(xf.y, wf[j].y, dot[c]));
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            if (c < live_c) acc[c] = fmaf(dot[c], cur_s, acc[c]);
        }
        cur_c = next_c;
        cur_s = next_s;
    }

    const float row_scale = __ldg(w.row_scales + row);
#pragma unroll
    for (int c = 0; c < MaxC; ++c) {
        if (c < live_c) {
            const float sum = warp_sum(acc[c]);
            if (lane == 0) {
                logits[static_cast<std::int64_t>(toks[c]) * w.n + row] += sum * row_scale;
            }
        }
    }
}

// Stage 2 (ALL T = 1..32): Persistent lo3-only residual refinement with per-candidate `tmask`
// token-skipping (-48% weight DRAM vs full hi3+lo3, zero wasted FLOPs on non-selecting tokens!).
__global__ __launch_bounds__(128) void q6_split_screen_stage2_kernel(
    const __nv_bfloat16* x, Q6SplitWeight w, const Q6ScreenMeta* meta,
    const std::int32_t* cand_rows, const std::uint32_t* cand_mask, float* logits) {
    pdl_trigger();
    pdl_wait();

    const std::uint32_t total = pdl_coherent(meta)->cand_count;
    if (total == 0u) return;

    x                             = pdl_coherent(x);
    const std::int32_t* cands     = pdl_coherent(cand_rows);
    const std::uint32_t* cmasks   = pdl_coherent(cand_mask);
    const int warp_id             = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int num_warps           = static_cast<int>(gridDim.x) * 4;
    const int lane                = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t k_blocks   = w.k >> 5;
    const std::uint64_t pol       = l2::policy<l2::Evict::first>();

    for (std::uint32_t idx = static_cast<std::uint32_t>(warp_id); idx < total;
         idx += static_cast<std::uint32_t>(num_warps)) {
        const std::int32_t row  = cands[idx];
        std::uint32_t tmask     = cmasks[idx];
        const int n_tok         = __popc(tmask);

        if (n_tok == 1) {
            int toks[1] = {__ffs(tmask) - 1};
            q6_stage2_refine_res_c<1>(x, w, row, toks, 1, logits, k_blocks, lane, pol);
        } else if (n_tok == 2) {
            const int t0 = __ffs(tmask) - 1;
            tmask &= (tmask - 1u);
            const int t1 = __ffs(tmask) - 1;
            int toks[2]  = {t0, t1};
            q6_stage2_refine_res_c<2>(x, w, row, toks, 2, logits, k_blocks, lane, pol);
        } else {
            while (tmask != 0u) {
                int toks[4] = {0, 0, 0, 0};
                int live_c  = 0;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (tmask != 0u) {
                        toks[c] = __ffs(tmask) - 1;
                        tmask &= (tmask - 1u);
                        ++live_c;
                    }
                }
                q6_stage2_refine_res_c<4>(x, w, row, toks, live_c, logits, k_blocks, lane, pol);
            }
        }
    }
}

// Dedicated exact-row kernel: exits in 1 cycle when `meta->exact_mask == 0` (unconstrained steps).
// When grammar/exact rows exist, computes full exact Q6Split ONLY for tokens in `exact_mask`
// (respecting sparse HeadTiles when `screen_mask == 0`).
template <int RowsPerWarp, int RowWarps>
__global__ __launch_bounds__(RowWarps * 32) void q6_split_screen_exact_rows_kernel(
    const __nv_bfloat16* x, Q6SplitWeight w, const Q6ScreenMeta* meta, const HeadTiles* tiles,
    float* logits) {
    pdl_trigger();
    pdl_wait();

    const Q6ScreenMeta* meta_coh   = pdl_coherent(meta);
    const std::uint32_t exact_mask = meta_coh->exact_mask;
    if (exact_mask == 0u) return;

    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int row_base = (static_cast<int>(blockIdx.x) * RowWarps + warp) * RowsPerWarp;
    if (row_base >= w.n) return;

    if (tiles != nullptr && meta_coh->screen_mask == 0u) {
        const HeadTiles* tiles_coh = pdl_coherent(tiles);
        const int first_tile       = row_base / HeadTiles::kRows;
        const int last_tile        = min(row_base + RowsPerWarp - 1, w.n - 1) / HeadTiles::kRows;
        bool active                = false;
        for (int tile = first_tile; tile <= last_tile; ++tile) {
            if (tile < HeadTiles::kTiles &&
                ((static_cast<std::uint32_t>(tiles_coh->bits[tile >> 5]) >> (tile & 31)) & 1u)) {
                active = true;
            }
        }
        if (!active) return;
    }

    x                           = pdl_coherent(x);
    const std::int32_t k_blocks = w.k >> 5;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();

    struct FullRowBlocks {
        Q6SplitFormat::Block codes[RowsPerWarp];
        float scale[RowsPerWarp];
    };
    const auto load_full = [&](std::int32_t kb) {
        FullRowBlocks b;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = min(row_base + r, w.n - 1);
            b.codes[r]             = Q6SplitFormat::load(w, row, kb, pol);
            b.scale[r]             = Q6SplitFormat::scales(w, row, kb).x;
        }
        return b;
    };

    std::uint32_t em = exact_mask;
    while (em != 0u) {
        int toks[4] = {0, 0, 0, 0};
        int live_c  = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (em != 0u) {
                toks[c] = __ffs(em) - 1;
                em &= (em - 1u);
                ++live_c;
            }
        }

        FullRowBlocks cur;
        if (lane < k_blocks) cur = load_full(lane);

        float acc[RowsPerWarp][4];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
        }

        for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
            FullRowBlocks next;
            if (kb + 32 < k_blocks) next = load_full(kb + 32);

            float dot[RowsPerWarp][4];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) dot[r][c] = 0.0f;
            }
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                float2 wf[RowsPerWarp][4];
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) Q6SplitFormat::decode8(cur.codes[r], g, wf[r]);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < live_c) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(
                            x + static_cast<std::int64_t>(toks[c]) * w.k + kb * 32 + g * 8);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 xf = __bfloat1622float2(x2[j]);
#pragma unroll
                            for (int r = 0; r < RowsPerWarp; ++r) {
                                dot[r][c] = fmaf(xf.x, wf[r][j].x, fmaf(xf.y, wf[r][j].y, dot[r][c]));
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < live_c) acc[r][c] = fmaf(dot[r][c], cur.scale[r], acc[r][c]);
                }
            }
            cur = next;
        }

#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
            if (row >= w.n) continue;
            const float row_scale = __ldg(w.row_scales + row);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < live_c) {
                    const float total = warp_sum(acc[r][c]);
                    if (lane == 0) {
                        logits[static_cast<std::int64_t>(toks[c]) * w.n + row] = total * row_scale;
                    }
                }
            }
        }
    }
}

void launch_q6_split_screened_tail(const __nv_bfloat16* x, std::int32_t tokens,
                                   const Q6SplitWeight& w, float* logits, const HeadTiles* tiles,
                                   const Q6ScreenWorkspace& sw, std::int32_t k_cand,
                                   cudaStream_t stream) {
    const dim3 hist_grid(kQ6ScreenHistSplits, static_cast<unsigned int>(tokens));
    CUDA_CHECK(pdl_launch(q6_screen_hist1_kernel, hist_grid, dim3(256), 0, stream,
                          static_cast<const float*>(logits), w.n,
                          static_cast<const Q6ScreenMeta*>(sw.meta), sw.hist1));
    CUDA_CHECK(pdl_launch(q6_screen_hist2_kernel, hist_grid, dim3(256), 0, stream,
                          static_cast<const float*>(logits), w.n, k_cand, sw.meta,
                          static_cast<const std::uint32_t*>(sw.hist1), sw.hist2));
    CUDA_CHECK(pdl_launch(q6_screen_select_emit_kernel, dim3(96), dim3(256), 0, stream, logits, w.n,
                          tokens, sw.meta, static_cast<const std::uint32_t*>(sw.hist2),
                          sw.cand_rows, sw.cand_mask));
    CUDA_CHECK(pdl_launch(q6_split_screen_stage2_kernel, dim3(288), dim3(128), 0, stream, x, w,
                          static_cast<const Q6ScreenMeta*>(sw.meta),
                          static_cast<const std::int32_t*>(sw.cand_rows),
                          static_cast<const std::uint32_t*>(sw.cand_mask), logits));
    const dim3 exact_grid(div_up(w.n, 8));
    CUDA_CHECK(pdl_launch(q6_split_screen_exact_rows_kernel<2, 4>, exact_grid, dim3(128), 0, stream,
                          x, w, static_cast<const Q6ScreenMeta*>(sw.meta), tiles, logits));
}

template <int Tokens>
void launch_q6_split_screened_simt(const __nv_bfloat16* x, const Q6SplitWeight& w, float* logits,
                                   const HeadTiles* tiles, const std::int32_t* force_exact_dev,
                                   const std::uint32_t* exact_row_mask_dev,
                                   const Q6ScreenWorkspace& sw, std::int32_t k_cand,
                                   cudaStream_t stream) {
    constexpr int kRowsPerWarp = 2;
    constexpr int kRowWarps    = 4;
    const dim3 grid1(div_up(w.n, kRowWarps * kRowsPerWarp));
    const dim3 block1(kRowWarps * 32);
    if (tiles != nullptr) {
        CUDA_CHECK(pdl_launch(q6_split_screen_stage1_kernel<Tokens, kRowsPerWarp, kRowWarps, true>,
                              grid1, block1, 0, stream, x, w, logits, tiles, force_exact_dev,
                              exact_row_mask_dev, sw.meta, sw.hist1, sw.hist2));
    } else {
        CUDA_CHECK(pdl_launch(q6_split_screen_stage1_kernel<Tokens, kRowsPerWarp, kRowWarps, false>,
                              grid1, block1, 0, stream, x, w, logits, tiles, force_exact_dev,
                              exact_row_mask_dev, sw.meta, sw.hist1, sw.hist2));
    }
    launch_q6_split_screened_tail(x, Tokens, w, logits, tiles, sw, k_cand, stream);
}

template <int MTiles>
void launch_q6_split_screened_mma(const __nv_bfloat16* x, std::int32_t tokens,
                                  const Q6SplitWeight& w, float* logits, const HeadTiles* tiles,
                                  const std::int32_t* force_exact_dev,
                                  const std::uint32_t* exact_row_mask_dev,
                                  const Q6ScreenWorkspace& sw, std::int32_t k_cand,
                                  cudaStream_t stream) {
    constexpr int kRowWarps = 4;
    constexpr int kKSplit   = 2;
    const dim3 grid1(div_up(w.n, kRowWarps * 8));
    const dim3 block1(kRowWarps * kKSplit * 32);
    if (tiles != nullptr) {
        CUDA_CHECK(pdl_launch(q6_split_screen_stage1_mma_kernel<MTiles, kRowWarps, kKSplit, true>,
                              grid1, block1, 0, stream, x, w, tokens, logits, tiles, force_exact_dev,
                              exact_row_mask_dev, sw.meta, sw.hist1, sw.hist2));
    } else {
        CUDA_CHECK(pdl_launch(q6_split_screen_stage1_mma_kernel<MTiles, kRowWarps, kKSplit, false>,
                              grid1, block1, 0, stream, x, w, tokens, logits, tiles, force_exact_dev,
                              exact_row_mask_dev, sw.meta, sw.hist1, sw.hist2));
    }
    launch_q6_split_screened_tail(x, tokens, w, logits, tiles, sw, k_cand, stream);
}

// -----------------------------------------------------------------------------
// 5B. Exact BF16 Tensor Core MMA kernel for Q6 (9 <= T <= 32, zero workspace!).
//     Eliminates the TRUNK_LOWBIT_MAX_T=8 cliff on GDP wqkv_gate (-236 MB/step at B=4/8!).
//     INT6 codes [-31..+31] convert losslessly to BF16 -> mma_bf16 (FP32 accumulate) ->
//     exact block-32 E4M3 scale -> row_scale!
// -----------------------------------------------------------------------------
template <int MTiles, int RowWarps, int KSplit, class Output>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void q6_gemm_small_m_kernel(
    const __nv_bfloat16* __restrict__ x, Q6Weight w, std::int32_t live_tokens, Output output) {
    constexpr int kBM    = MTiles * 16;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int row_warp   = warp / KSplit;
    const int k_slice    = warp % KSplit;
    const int tid_in_ks  = row_warp * 32 + lane;
    const int group_id   = lane >> 2;
    const int thr_in_g   = lane & 3;
    const int cta_n_base = static_cast<int>(blockIdx.x) * RowWarps * 8;
    if (detail::head_tile_inactive(output, cta_n_base, RowWarps * 8)) return;
    const int n_base = cta_n_base + row_warp * 8;

    pdl_trigger();

    const int b_row             = n_base + group_id;
    const bool b_valid          = (b_row < w.n);
    const std::int32_t k_blocks = w.k >> 5;
    const std::int32_t k_step   = KSplit * 32;
    const std::int32_t num_iter = (w.k + k_step - 1) / k_step;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();

    struct Q6Reg {
        std::uint32_t lo;
        std::uint16_t hi;
        float sc;
    };
    const auto load_b = [&](std::int32_t k0) -> Q6Reg {
        Q6Reg r{0u, 0xAAAAu, 0.0f};
        if (b_valid && k0 < w.k) {
            const std::int32_t kb    = k0 >> 5;
            const std::int64_t row64 = b_row;
            r.lo = ld_evict_first_u1(w.lo4 + row64 * (w.k >> 1) + static_cast<std::int64_t>(kb) * 16 + thr_in_g * 4, pol);
            r.hi = __ldg(reinterpret_cast<const std::uint16_t*>(
                w.hi2 + row64 * (w.k >> 2) + static_cast<std::int64_t>(kb) * 8 + thr_in_g * 2));
            if (thr_in_g == 0) {
                const std::uint32_t f = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(
                    __ldg(w.scales + row64 * k_blocks + kb)));
                r.sc = __half22float2(*reinterpret_cast<const __half2*>(&f)).x;
            }
        }
        return r;
    };

    const std::int32_t k0_init = k_slice * 32;
    Q6Reg b_cur                = load_b(k0_init);

    pdl_wait();
    x = pdl_coherent(x);

    union SmemQ6Mma {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][kBM][64];
        } k;
        float red[RowWarps][MTiles][16][8];
    };
    __shared__ SmemQ6Mma smem;

    auto load_sa = [&](int buf, std::int32_t k0) {
        const bool k_ok = (k0 < w.k);
#pragma unroll
        for (int i = tid_in_ks; i < kBM * 4; i += RowWarps * 32) {
            const int r       = i >> 2;
            const int c_elems = (i & 3) * 8;
            const int c_bytes = (i & 3) * 16;
            const uint4 v     = (k_ok && r < live_tokens)
                                    ? *reinterpret_cast<const uint4*>(
                                          x + static_cast<std::int64_t>(r) * w.k + k0 + c_elems)
                                    : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.k.sA[buf][k_slice][r][mx_swiz16(r, c_bytes)]) = v;
        }
    };

    load_sa(0, k0_init);
    __syncthreads();

    float acc[MTiles][4];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }

    int buf = 0;
    for (std::int32_t it = 0; it < num_iter; ++it) {
        const std::int32_t k0   = it * k_step + k0_init;
        const std::int32_t k_nx = k0 + k_step;
        const bool has_next     = (it + 1 < num_iter);

        Q6Reg b_nx{0u, 0xAAAAu, 0.0f};
        if (has_next) {
            b_nx = load_b(k_nx);
            load_sa(buf ^ 1, k_nx);
        }

        if (k0 < w.k) {
            auto val = [&](int i) -> float {
                const std::uint32_t u =
                    ((b_cur.lo >> (i * 4)) & 0xFu) | (((b_cur.hi >> (i * 2)) & 0x3u) << 4);
                return __uint_as_float(0x4B000000u | u) - 8388640.0f;  // 2^23 + 32
            };
            const std::uint32_t u0 = pack_bf16x2(val(0), val(1));
            const std::uint32_t u1 = pack_bf16x2(val(2), val(3));
            const std::uint32_t u2 = pack_bf16x2(val(4), val(5));
            const std::uint32_t u3 = pack_bf16x2(val(6), val(7));

            std::uint32_t b0_k0, b1_k0, b0_k1, b1_k1;
            mx_transpose_4x4_u32(u0, u1, u2, u3, thr_in_g, b0_k0, b1_k0, b0_k1, b1_k1);

            const float sc0 = __shfl_sync(0xffffffffu, b_cur.sc, (thr_in_g * 2) * 4);
            const float sc1 = __shfl_sync(0xffffffffu, b_cur.sc, (thr_in_g * 2 + 1) * 4);

#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m_base = mt * 16;
                const int a_r    = m_base + (lane & 15);
                const int a_c0   = (lane >> 4) * 16;
                const int a_c1   = 32 + a_c0;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                std::uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&smem.k.sA[buf][k_slice][a_r][mx_swiz16(a_r, a_c0)]));
                mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k0, b1_k0);
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&smem.k.sA[buf][k_slice][a_r][mx_swiz16(a_r, a_c1)]));
                mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k1, b1_k1);
                acc[mt][0] = fmaf(d0, sc0, acc[mt][0]);
                acc[mt][1] = fmaf(d1, sc1, acc[mt][1]);
                acc[mt][2] = fmaf(d2, sc0, acc[mt][2]);
                acc[mt][3] = fmaf(d3, sc1, acc[mt][3]);
            }
        }
        if (has_next) {
            b_cur = b_nx;
            __syncthreads();
            buf ^= 1;
        }
    }

    const int n0     = n_base + thr_in_g * 2;
    const int n1     = n0 + 1;
    const float rsc0 = (n0 < w.n) ? __ldg(w.row_scales + n0) : 0.0f;
    const float rsc1 = (n1 < w.n) ? __ldg(w.row_scales + n1) : 0.0f;

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            const int m0 = mt * 16 + group_id;
            const int m1 = m0 + 8;
            if (m0 < live_tokens) {
                if (n0 < w.n) output.store(n0, m0, acc[mt][0] * rsc0);
                if (n1 < w.n) output.store(n1, m0, acc[mt][1] * rsc1);
            }
            if (m1 < live_tokens) {
                if (n0 < w.n) output.store(n0, m1, acc[mt][2] * rsc0);
                if (n1 < w.n) output.store(n1, m1, acc[mt][3] * rsc1);
            }
        }
    } else {
        static_assert(KSplit == 2);
        __syncthreads();
        if (k_slice == 1) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                smem.red[row_warp][mt][group_id][thr_in_g * 2]         = acc[mt][0];
                smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1]     = acc[mt][1];
                smem.red[row_warp][mt][group_id + 8][thr_in_g * 2]     = acc[mt][2];
                smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (k_slice == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m0 = mt * 16 + group_id;
                const int m1 = m0 + 8;
                if (m0 < live_tokens) {
                    if (n0 < w.n) output.store(n0, m0, (acc[mt][0] + smem.red[row_warp][mt][group_id][thr_in_g * 2]) * rsc0);
                    if (n1 < w.n) output.store(n1, m0, (acc[mt][1] + smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1]) * rsc1);
                }
                if (m1 < live_tokens) {
                    if (n0 < w.n) output.store(n0, m1, (acc[mt][2] + smem.red[row_warp][mt][group_id + 8][thr_in_g * 2]) * rsc0);
                    if (n1 < w.n) output.store(n1, m1, (acc[mt][3] + smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1]) * rsc1);
                }
            }
        }
    }
}

template <int MTiles, class Output>
void launch_q6_small_m(const __nv_bfloat16* x, std::int32_t tokens, const Q6Weight& w, Output output,
                       cudaStream_t stream) {
    if (w.k <= 1024) {
        const int blocks = div_up(w.n, 32);
        CUDA_CHECK(pdl_launch(q6_gemm_small_m_kernel<MTiles, 4, 1, Output>, dim3(blocks), dim3(128),
                              0, stream, x, w, tokens, output));
    } else if (w.n <= 768) {
        const int blocks = div_up(w.n, 16);
        CUDA_CHECK(pdl_launch(q6_gemm_small_m_kernel<MTiles, 2, 2, Output>, dim3(blocks), dim3(128),
                              0, stream, x, w, tokens, output));
    } else {
        const int blocks = div_up(w.n, 32);
        CUDA_CHECK(pdl_launch(q6_gemm_small_m_kernel<MTiles, 4, 2, Output>, dim3(blocks), dim3(256),
                              0, stream, x, w, tokens, output));
    }
}

// -----------------------------------------------------------------------------
// 5C. Exact BF16 Tensor Core MMA kernel for NVFP4 (9 <= T <= 32, zero workspace!).
//     Reads 4-bit weights ONCE across all tokens (instead of looping T=8 twice!),
//     decoding E2M1 losslessly into BF16 and applying exact block-16 E4M3 scales
//     separately on k0..k0+15 and k0+16..k0+31.
// -----------------------------------------------------------------------------
template <int MTiles, int RowWarps, int KSplit, class Output>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void nvfp4_gemm_small_m_kernel(
    const __nv_bfloat16* __restrict__ x, Nvfp4Weight w, std::int32_t live_tokens, Output output) {
    constexpr int kBM    = MTiles * 16;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int row_warp   = warp / KSplit;
    const int k_slice    = warp % KSplit;
    const int tid_in_ks  = row_warp * 32 + lane;
    const int group_id   = lane >> 2;
    const int thr_in_g   = lane & 3;
    const int cta_n_base = static_cast<int>(blockIdx.x) * RowWarps * 8;
    if (detail::head_tile_inactive(output, cta_n_base, RowWarps * 8)) return;
    const int n_base = cta_n_base + row_warp * 8;

    pdl_trigger();

    const int b_row             = n_base + group_id;
    const bool b_valid          = (b_row < w.n);
    const std::int32_t k_step   = KSplit * 32;
    const std::int32_t num_iter = (w.k + k_step - 1) / k_step;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();

    struct Nvfp4Reg {
        std::uint32_t codes;
        float sc0;
        float sc1;
    };
    const auto load_b = [&](std::int32_t k0) -> Nvfp4Reg {
        Nvfp4Reg r{0u, 0.0f, 0.0f};
        if (b_valid && k0 < w.k) {
            const std::int32_t kb    = k0 >> 5;
            const std::int64_t row64 = b_row;
            r.codes = ld_evict_first_u1(
                w.codes + row64 * (w.k >> 1) + static_cast<std::int64_t>(kb) * 16 + thr_in_g * 4,
                pol);
            if (thr_in_g == 0) {
                const std::uint16_t raw = __ldg(reinterpret_cast<const std::uint16_t*>(
                    w.scales + row64 * (w.k >> 4) + kb * 2));
                const std::uint32_t f = mx::f16x2_from_e4m3x2(raw);
                const float2 sc       = __half22float2(*reinterpret_cast<const __half2*>(&f));
                r.sc0                 = sc.x;
                r.sc1                 = sc.y;
            }
        }
        return r;
    };

    const std::int32_t k0_init = k_slice * 32;
    Nvfp4Reg b_cur             = load_b(k0_init);

    pdl_wait();
    x = pdl_coherent(x);

    union SmemNvfp4Mma {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][kBM][64];
        } k;
        float red[RowWarps][MTiles][16][8];
    };
    __shared__ SmemNvfp4Mma smem;

    auto load_sa = [&](int buf, std::int32_t k0) {
        const bool k_ok = (k0 < w.k);
#pragma unroll
        for (int i = tid_in_ks; i < kBM * 4; i += RowWarps * 32) {
            const int r       = i >> 2;
            const int c_elems = (i & 3) * 8;
            const int c_bytes = (i & 3) * 16;
            const uint4 v     = (k_ok && r < live_tokens)
                                    ? *reinterpret_cast<const uint4*>(
                                          x + static_cast<std::int64_t>(r) * w.k + k0 + c_elems)
                                    : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.k.sA[buf][k_slice][r][mx_swiz16(r, c_bytes)]) = v;
        }
    };

    load_sa(0, k0_init);
    __syncthreads();

    float acc[MTiles][4];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    int buf = 0;
    for (std::int32_t it = 0; it < num_iter; ++it) {
        const std::int32_t k0   = it * k_step + k0_init;
        const std::int32_t k_nx = k0 + k_step;
        const bool has_next     = (it + 1 < num_iter);

        Nvfp4Reg b_nx{0u, 0.0f, 0.0f};
        if (has_next) {
            b_nx = load_b(k_nx);
            load_sa(buf ^ 1, k_nx);
        }

        if (k0 < w.k) {
            std::uint32_t f16[4];
            mx::f16x2_from_e2m1x8(b_cur.codes, f16);
            auto h2_to_bf2 = [](std::uint32_t h2_u) -> std::uint32_t {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2_u));
                return pack_bf16x2(f.x, f.y);
            };
            const std::uint32_t u0 = h2_to_bf2(f16[0]);
            const std::uint32_t u1 = h2_to_bf2(f16[1]);
            const std::uint32_t u2 = h2_to_bf2(f16[2]);
            const std::uint32_t u3 = h2_to_bf2(f16[3]);

            std::uint32_t b0_k0, b1_k0, b0_k1, b1_k1;
            mx_transpose_4x4_u32(u0, u1, u2, u3, thr_in_g, b0_k0, b1_k0, b0_k1, b1_k1);

            const float sc0_n0 = __shfl_sync(0xffffffffu, b_cur.sc0, (thr_in_g * 2) * 4);
            const float sc0_n1 = __shfl_sync(0xffffffffu, b_cur.sc0, (thr_in_g * 2 + 1) * 4);
            const float sc1_n0 = __shfl_sync(0xffffffffu, b_cur.sc1, (thr_in_g * 2) * 4);
            const float sc1_n1 = __shfl_sync(0xffffffffu, b_cur.sc1, (thr_in_g * 2 + 1) * 4);

#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m_base = mt * 16;
                const int a_r    = m_base + (lane & 15);
                const int a_c0   = (lane >> 4) * 16;
                const int a_c1   = 32 + a_c0;
                std::uint32_t a0, a1, a2, a3;

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&smem.k.sA[buf][k_slice][a_r][mx_swiz16(a_r, a_c0)]));
                mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k0, b1_k0);
                acc[mt][0] = fmaf(d0, sc0_n0, acc[mt][0]);
                acc[mt][1] = fmaf(d1, sc0_n1, acc[mt][1]);
                acc[mt][2] = fmaf(d2, sc0_n0, acc[mt][2]);
                acc[mt][3] = fmaf(d3, sc0_n1, acc[mt][3]);

                d0 = 0.0f;
                d1 = 0.0f;
                d2 = 0.0f;
                d3 = 0.0f;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&smem.k.sA[buf][k_slice][a_r][mx_swiz16(a_r, a_c1)]));
                mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k1, b1_k1);
                acc[mt][0] = fmaf(d0, sc1_n0, acc[mt][0]);
                acc[mt][1] = fmaf(d1, sc1_n1, acc[mt][1]);
                acc[mt][2] = fmaf(d2, sc1_n0, acc[mt][2]);
                acc[mt][3] = fmaf(d3, sc1_n1, acc[mt][3]);
            }
        }
        if (has_next) {
            b_cur = b_nx;
            __syncthreads();
            buf ^= 1;
        }
    }

    const int n0     = n_base + thr_in_g * 2;
    const int n1     = n0 + 1;
    const float rsc0 = (n0 < w.n) ? __ldg(w.row_scales + n0) : 0.0f;
    const float rsc1 = (n1 < w.n) ? __ldg(w.row_scales + n1) : 0.0f;

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            const int m0 = mt * 16 + group_id;
            const int m1 = m0 + 8;
            if (m0 < live_tokens) {
                if (n0 < w.n) output.store(n0, m0, acc[mt][0] * rsc0);
                if (n1 < w.n) output.store(n1, m0, acc[mt][1] * rsc1);
            }
            if (m1 < live_tokens) {
                if (n0 < w.n) output.store(n0, m1, acc[mt][2] * rsc0);
                if (n1 < w.n) output.store(n1, m1, acc[mt][3] * rsc1);
            }
        }
    } else {
        static_assert(KSplit == 2);
        __syncthreads();
        if (k_slice == 1) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                smem.red[row_warp][mt][group_id][thr_in_g * 2]         = acc[mt][0];
                smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1]     = acc[mt][1];
                smem.red[row_warp][mt][group_id + 8][thr_in_g * 2]     = acc[mt][2];
                smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (k_slice == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m0 = mt * 16 + group_id;
                const int m1 = m0 + 8;
                if (m0 < live_tokens) {
                    if (n0 < w.n) {
                        output.store(n0, m0,
                                     (acc[mt][0] + smem.red[row_warp][mt][group_id][thr_in_g * 2]) *
                                         rsc0);
                    }
                    if (n1 < w.n) {
                        output.store(
                            n1, m0,
                            (acc[mt][1] + smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1]) *
                                rsc1);
                    }
                }
                if (m1 < live_tokens) {
                    if (n0 < w.n) {
                        output.store(
                            n0, m1,
                            (acc[mt][2] + smem.red[row_warp][mt][group_id + 8][thr_in_g * 2]) *
                                rsc0);
                    }
                    if (n1 < w.n) {
                        output.store(
                            n1, m1,
                            (acc[mt][3] + smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1]) *
                                rsc1);
                    }
                }
            }
        }
    }
}

template <int MTiles, class Output>
void launch_nvfp4_small_m(const __nv_bfloat16* x, std::int32_t tokens, const Nvfp4Weight& w,
                          Output output, cudaStream_t stream) {
    if (w.k <= 1024) {
        const int blocks = div_up(w.n, 32);
        CUDA_CHECK(pdl_launch(nvfp4_gemm_small_m_kernel<MTiles, 4, 1, Output>, dim3(blocks),
                              dim3(128), 0, stream, x, w, tokens, output));
    } else if (w.n <= 768) {
        const int blocks = div_up(w.n, 16);
        CUDA_CHECK(pdl_launch(nvfp4_gemm_small_m_kernel<MTiles, 2, 2, Output>, dim3(blocks),
                              dim3(128), 0, stream, x, w, tokens, output));
    } else {
        const int blocks = div_up(w.n, 32);
        CUDA_CHECK(pdl_launch(nvfp4_gemm_small_m_kernel<MTiles, 4, 2, Output>, dim3(blocks),
                              dim3(256), 0, stream, x, w, tokens, output));
    }
}

template <class Format, int Tokens, int RowsPerWarp, int RowWarps, class Output, bool FullTokens>
__global__ __launch_bounds__(RowWarps * 32) void lowbit_gemv_kernel(
    const __nv_bfloat16* x, typename Format::Weight w, std::int32_t live_tokens, Output output) {
    if constexpr (FullTokens) live_tokens = Tokens;

    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int row_base = (static_cast<int>(blockIdx.x) * RowWarps + warp) * RowsPerWarp;
    if (detail::head_tile_inactive(output, row_base, RowsPerWarp)) return;

    pdl_trigger();

    const std::int32_t k_blocks = w.k >> 5;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();

    struct RowBlocks {
        typename Format::Block codes[RowsPerWarp];
        float2 scales[RowsPerWarp];
    };
    const auto load_rows = [&](std::int32_t kb) {
        RowBlocks b;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = min(row_base + r, w.n - 1);  // past the end: read, never stored
            b.codes[r]             = Format::load(w, row, kb, pol);
            b.scales[r]            = Format::scales(w, row, kb);
        }
        return b;
    };

    // Weights are immutable, so the first block streams in while the previous kernel finishes, and
    // each later one while its predecessor is multiplied.
    RowBlocks cur;
    if (lane < k_blocks) cur = load_rows(lane);
    pdl_wait();
    // Ordinary loads: x is written earlier in the step, so it must not become ld.global.nc.
    x = pdl_coherent(x);

    float acc[RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
    }

    for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
        RowBlocks next;
        if (kb + 32 < k_blocks) next = load_rows(kb + 32);

        float dot[RowsPerWarp][2][Tokens];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) dot[r][0][t] = dot[r][1][t] = 0.0f;
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float2 wf[RowsPerWarp][4];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) Format::decode8(cur.codes[r], g, wf[r]);
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(
                        x + static_cast<std::int64_t>(t) * w.k + kb * 32 + g * 8);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xf = __bfloat1622float2(x2[j]);
#pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            float& d = dot[r][g >> 1][t];
                            d        = fmaf(xf.x, wf[r][j].x, fmaf(xf.y, wf[r][j].y, d));
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float2 sc = cur.scales[r];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    acc[r][t] = fmaf(dot[r][1][t], sc.y, fmaf(dot[r][0][t], sc.x, acc[r][t]));
                }
            }
        }
        cur = next;
    }

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = row_base + r;
        if (row >= w.n) continue;
        const float row_scale = __ldg(w.row_scales + row);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (FullTokens || t < live_tokens) {
                const float total = warp_sum(acc[r][t]);
                if (lane == 0) output.store(row, t, total * row_scale);
            }
        }
    }
}

template <class Format, int Tokens, class Output>
void launch_lowbit_gemv(const __nv_bfloat16* x, std::int32_t tokens,
                        const typename Format::Weight& w, Output output, cudaStream_t stream) {
    // Fastest or level with the best of 8x2, 4x2, 2x2, 8x1 and 4x1 for every trunk shape at T = 1..4.
    constexpr int kRowWarps = 4, kRowsPerWarp = 2;
    const dim3 grid(div_up(w.n, kRowWarps * kRowsPerWarp));
    const dim3 block(kRowWarps * 32);
    if (tokens == Tokens) {
        CUDA_CHECK(pdl_launch(lowbit_gemv_kernel<Format, Tokens, kRowsPerWarp, kRowWarps, Output, true>,
                              grid, block, 0, stream, x, w, tokens, output));
    } else {
        CUDA_CHECK(pdl_launch(lowbit_gemv_kernel<Format, Tokens, kRowsPerWarp, kRowWarps, Output, false>,
                              grid, block, 0, stream, x, w, tokens, output));
    }
}

template <class Format, class Output>
void dispatch_lowbit_gemv(const __nv_bfloat16* x, std::int32_t tokens,
                          const typename Format::Weight& w, Output output, cudaStream_t stream) {
    if constexpr (std::is_same_v<Format, Q6Format>) {
        // Use exact BF16 Tensor Core MMA for T >= 9 (zero workspace, removes T=8 Q6 cliff!).
        for (; tokens > 32; tokens -= 32) {
            launch_q6_small_m<2>(x, 32, w, output, stream);
            x += static_cast<std::int64_t>(32) * w.k;
            output.data += static_cast<std::int64_t>(32) * output.ld;
        }
        if (tokens > 16) return launch_q6_small_m<2>(x, tokens, w, output, stream);
        if (tokens > 8)  return launch_q6_small_m<1>(x, tokens, w, output, stream);
    } else if constexpr (std::is_same_v<Format, Nvfp4Format>) {
        // Exact BF16 Tensor Core MMA for T >= 9 (single pass over 4-bit weights, zero workspace!).
        for (; tokens > 32; tokens -= 32) {
            launch_nvfp4_small_m<2>(x, 32, w, output, stream);
            x += static_cast<std::int64_t>(32) * w.k;
            output.data += static_cast<std::int64_t>(32) * output.ld;
        }
        if (tokens > 16) return launch_nvfp4_small_m<2>(x, tokens, w, output, stream);
        if (tokens > 8)  return launch_nvfp4_small_m<1>(x, tokens, w, output, stream);
    } else {
        for (; tokens > 8; tokens -= 8) {
            launch_lowbit_gemv<Format, 8>(x, 8, w, output, stream);
            x += static_cast<std::int64_t>(8) * w.k;
            output.data += static_cast<std::int64_t>(8) * output.ld;
        }
    }
    if (tokens == 1)      launch_lowbit_gemv<Format, 1>(x, tokens, w, output, stream);
    else if (tokens == 2) launch_lowbit_gemv<Format, 2>(x, tokens, w, output, stream);
    else if (tokens == 3) launch_lowbit_gemv<Format, 3>(x, tokens, w, output, stream);
    else if (tokens == 4) launch_lowbit_gemv<Format, 4>(x, tokens, w, output, stream);
    else if (tokens == 5) launch_lowbit_gemv<Format, 5>(x, tokens, w, output, stream);
    else if (tokens == 6) launch_lowbit_gemv<Format, 6>(x, tokens, w, output, stream);
    else if (tokens == 7) launch_lowbit_gemv<Format, 7>(x, tokens, w, output, stream);
    else                  launch_lowbit_gemv<Format, 8>(x, tokens, w, output, stream);
}

template <int HBlock, int Tokens, int RowsPerWarp, int RowWarps, class Output, bool FullTokens>
__global__ __launch_bounds__(RowWarps * 32) void nvfp4_hadamard_gemv_kernel(
    const __nv_bfloat16* x, Nvfp4Weight w, std::int32_t live_tokens, Output output) {
    static_assert(HBlock == 32 || HBlock == 64 || HBlock == 128);
    if constexpr (FullTokens) live_tokens = Tokens;

    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int row_base = (static_cast<int>(blockIdx.x) * RowWarps + warp) * RowsPerWarp;
    if (detail::head_tile_inactive(output, row_base, RowsPerWarp)) return;

    pdl_trigger();

    const std::int32_t k_blocks = w.k >> 5;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();
    const int sub_in_block      = lane & ((HBlock >> 5) - 1);
    const unsigned sub_mask     = (HBlock == 32)
                                      ? (1u << lane)
                                      : ((HBlock == 64) ? (0x3u << (lane & 30))
                                                        : (0xFu << (lane & 28)));

    struct RowBlocks {
        Nvfp4Format::Block codes[RowsPerWarp];
        float2 scales[RowsPerWarp];
    };
    const auto load_rows = [&](std::int32_t kb) {
        RowBlocks b;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = min(row_base + r, w.n - 1);
            b.codes[r]             = Nvfp4Format::load(w, row, kb, pol);
            b.scales[r]            = Nvfp4Format::scales(w, row, kb);
        }
        return b;
    };

    RowBlocks cur;
    if (lane < k_blocks) cur = load_rows(lane);
    pdl_wait();
    x = pdl_coherent(x);

    float acc[RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
    }

    for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
        RowBlocks next;
        if (kb + 32 < k_blocks) next = load_rows(kb + 32);

#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (!(FullTokens || t < live_tokens)) continue;
            float xv_f[32];
            const __nv_bfloat16* xp = x + static_cast<std::int64_t>(t) * w.k + kb * 32;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 xv           = *reinterpret_cast<const uint4*>(xp + g * 8);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf          = __bfloat1622float2(x2[j]);
                    xv_f[g * 8 + j * 2 + 0]  = xf.x;
                    xv_f[g * 8 + j * 2 + 1]  = xf.y;
                }
            }
            hadamard_transform_32_per_lane<HBlock>(xv_f, sub_in_block, sub_mask);

#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float2 wf[4];
                    Nvfp4Format::decode8(cur.codes[r], g, wf);
                    float& d = (g < 2) ? dot0 : dot1;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        d = fmaf(xv_f[g * 8 + j * 2 + 0], wf[j].x,
                                 fmaf(xv_f[g * 8 + j * 2 + 1], wf[j].y, d));
                    }
                }
                const float2 sc = cur.scales[r];
                acc[r][t]       = fmaf(dot1, sc.y, fmaf(dot0, sc.x, acc[r][t]));
            }
        }
        cur = next;
    }

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = row_base + r;
        if (row >= w.n) continue;
        const float row_scale = __ldg(w.row_scales + row);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (FullTokens || t < live_tokens) {
                const float total = warp_sum(acc[r][t]);
                if (lane == 0) output.store(row, t, total * row_scale);
            }
        }
    }
}

template <int HBlock, int Tokens, class Output>
void launch_nvfp4_hadamard_gemv(const __nv_bfloat16* x, std::int32_t tokens, const Nvfp4Weight& w,
                                Output output, cudaStream_t stream) {
    constexpr int kRowWarps = 4, kRowsPerWarp = 2;
    const dim3 grid(div_up(w.n, kRowWarps * kRowsPerWarp));
    const dim3 block(kRowWarps * 32);
    if (tokens == Tokens) {
        CUDA_CHECK(pdl_launch(
            nvfp4_hadamard_gemv_kernel<HBlock, Tokens, kRowsPerWarp, kRowWarps, Output, true>, grid,
            block, 0, stream, x, w, tokens, output));
    } else {
        CUDA_CHECK(pdl_launch(
            nvfp4_hadamard_gemv_kernel<HBlock, Tokens, kRowsPerWarp, kRowWarps, Output, false>,
            grid, block, 0, stream, x, w, tokens, output));
    }
}

template <int HBlock, class Output>
void dispatch_nvfp4_hadamard_gemv(const __nv_bfloat16* x, std::int32_t tokens, const Nvfp4Weight& w,
                                  Output output, cudaStream_t stream) {
    for (; tokens > 8; tokens -= 8) {
        launch_nvfp4_hadamard_gemv<HBlock, 8>(x, 8, w, output, stream);
        x += static_cast<std::int64_t>(8) * w.k;
        output.data += static_cast<std::int64_t>(8) * output.ld;
    }
    if (tokens == 1)      launch_nvfp4_hadamard_gemv<HBlock, 1>(x, tokens, w, output, stream);
    else if (tokens == 2) launch_nvfp4_hadamard_gemv<HBlock, 2>(x, tokens, w, output, stream);
    else if (tokens == 3) launch_nvfp4_hadamard_gemv<HBlock, 3>(x, tokens, w, output, stream);
    else if (tokens == 4) launch_nvfp4_hadamard_gemv<HBlock, 4>(x, tokens, w, output, stream);
    else if (tokens == 5) launch_nvfp4_hadamard_gemv<HBlock, 5>(x, tokens, w, output, stream);
    else if (tokens == 6) launch_nvfp4_hadamard_gemv<HBlock, 6>(x, tokens, w, output, stream);
    else if (tokens == 7) launch_nvfp4_hadamard_gemv<HBlock, 7>(x, tokens, w, output, stream);
    else                  launch_nvfp4_hadamard_gemv<HBlock, 8>(x, tokens, w, output, stream);
}

template <int HBlock>
void linear_nvfp4_hadamard_fallback(const __nv_bfloat16* x, std::int32_t tokens,
                                    const Nvfp4Weight& w, const LinearEpilogueParams& epilogue,
                                    cudaStream_t stream) {
    if ((w.k % HBlock) != 0) {
        throw std::invalid_argument("linear_nvfp4: k must be multiple of hadamard_block");
    }
    const auto run = [&]<LinearEpilogue Kind>() {
        dispatch_nvfp4_hadamard_gemv<HBlock>(
            x, tokens, w, detail::EpilogueTraits<Kind>::make(epilogue, w.n), stream);
    };
    switch (epilogue.kind) {
    case LinearEpilogue::StoreBf16:    return run.template operator()<LinearEpilogue::StoreBf16>();
    case LinearEpilogue::StoreF32:     return run.template operator()<LinearEpilogue::StoreF32>();
    case LinearEpilogue::ClampedRelu2: return run.template operator()<LinearEpilogue::ClampedRelu2>();
    case LinearEpilogue::AddBf16:      return run.template operator()<LinearEpilogue::AddBf16>();
    }
    throw std::invalid_argument("linear_nvfp4: unknown epilogue");
}

template <class Format>
void linear_lowbit(const __nv_bfloat16* x, std::int32_t tokens, const typename Format::Weight& w,
                   const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((w.k & 31) != 0) throw std::invalid_argument("linear_lowbit: k must be multiple of 32");
    const auto run = [&]<LinearEpilogue Kind>() {
        dispatch_lowbit_gemv<Format>(x, tokens, w, detail::EpilogueTraits<Kind>::make(epilogue, w.n),
                                     stream);
    };
    switch (epilogue.kind) {
    case LinearEpilogue::StoreBf16:    return run.template operator()<LinearEpilogue::StoreBf16>();
    case LinearEpilogue::StoreF32:     return run.template operator()<LinearEpilogue::StoreF32>();
    case LinearEpilogue::ClampedRelu2: return run.template operator()<LinearEpilogue::ClampedRelu2>();
    case LinearEpilogue::AddBf16:      return run.template operator()<LinearEpilogue::AddBf16>();
    }
    throw std::invalid_argument("linear_lowbit: unknown epilogue");
}

}  // namespace

std::size_t linear_mxfp8_workspace_bytes(std::int32_t k, std::int32_t max_tokens) {
    if (max_tokens <= 0 || k <= 0) return 0;
    return align256(static_cast<std::size_t>(max_tokens) * k) +
           align256(static_cast<std::size_t>(max_tokens) * (k >> 5));
}

void quantize_activations_mxfp8(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t k,
                                std::uint8_t* codes_out, std::uint8_t* scales_out,
                                cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("quantize_activations_mxfp8: k must be multiple of 32");
    const std::int64_t total_blocks = static_cast<std::int64_t>(tokens) * (k >> 5);
    constexpr int kBlocksPerCta     = 256 / 4;  // 64 blocks of 32 elems per CTA
    const auto grid                 = static_cast<unsigned int>((total_blocks + kBlocksPerCta - 1) / kBlocksPerCta);
    quantize_act_mxfp8_kernel<<<grid, 256, 0, stream>>>(x, tokens, k, codes_out, scales_out);
    CUDA_CHECK(cudaGetLastError());
}

void linear_mxfp8(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp8Weight& weight,
                  const LinearEpilogueParams& epilogue, void* workspace,
                  std::size_t workspace_bytes, cudaStream_t stream, Mxfp8LinearPath path) {
    if (tokens <= 0) return;
    if ((weight.k & 63) != 0) {
        throw std::invalid_argument("linear_mxfp8: k must be multiple of 64");
    }
    switch (epilogue.kind) {
    case LinearEpilogue::StoreBf16:
        dispatch_mxfp8_kind<LinearEpilogue::StoreBf16>(x, tokens, weight, epilogue, workspace,
                                                       workspace_bytes, stream, path);
        return;
    case LinearEpilogue::StoreF32:
        dispatch_mxfp8_kind<LinearEpilogue::StoreF32>(x, tokens, weight, epilogue, workspace,
                                                      workspace_bytes, stream, path);
        return;
    case LinearEpilogue::ClampedRelu2:
        dispatch_mxfp8_kind<LinearEpilogue::ClampedRelu2>(x, tokens, weight, epilogue, workspace,
                                                          workspace_bytes, stream, path);
        return;
    case LinearEpilogue::AddBf16:
        dispatch_mxfp8_kind<LinearEpilogue::AddBf16>(x, tokens, weight, epilogue, workspace,
                                                     workspace_bytes, stream, path);
        return;
    }
    throw std::invalid_argument("linear_mxfp8: unknown epilogue");
}

void linear_mxfp8_prequantized(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                               std::int32_t tokens, const Mxfp8Weight& weight,
                               const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((weight.k & 63) != 0) {
        throw std::invalid_argument("linear_mxfp8_prequantized: k must be multiple of 64");
    }
    if (epilogue.kind == LinearEpilogue::ClampedRelu2 && epilogue.out_mx_codes != nullptr &&
        epilogue.out_mx_scales != nullptr && (weight.n & 31) != 0) {
        throw std::invalid_argument(
            "linear_mxfp8_prequantized: fused ClampedRelu2->MXFP8 requires n % 32 == 0");
    }
    switch (epilogue.kind) {
    case LinearEpilogue::StoreBf16:
        launch_mxfp8_gemm(a_codes, a_scales, tokens, weight,
                          detail::EpilogueTraits<LinearEpilogue::StoreBf16>::make(epilogue, weight.n),
                          stream);
        return;
    case LinearEpilogue::StoreF32:
        launch_mxfp8_gemm(a_codes, a_scales, tokens, weight,
                          detail::EpilogueTraits<LinearEpilogue::StoreF32>::make(epilogue, weight.n),
                          stream);
        return;
    case LinearEpilogue::ClampedRelu2:
        launch_mxfp8_gemm(a_codes, a_scales, tokens, weight,
                          detail::EpilogueTraits<LinearEpilogue::ClampedRelu2>::make(epilogue, weight.n),
                          stream);
        return;
    case LinearEpilogue::AddBf16:
        launch_mxfp8_gemm(a_codes, a_scales, tokens, weight,
                          detail::EpilogueTraits<LinearEpilogue::AddBf16>::make(epilogue, weight.n),
                          stream);
        return;
    }
    throw std::invalid_argument("linear_mxfp8_prequantized: unknown epilogue");
}


void linear_mxfp8_plus_bf16(const __nv_bfloat16* x_mxfp8, const Mxfp8Weight& w_mxfp8,
                            const __nv_bfloat16* x_bf16, const Bf16Weight& w_bf16,
                            std::int32_t tokens, __nv_bfloat16* out, CublasLtContext* cublas,
                            void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
                            Mxfp8LinearPath path) {
    if (tokens <= 0) return;
    const bool use_fused =
        (tokens <= 8) && (path == Mxfp8LinearPath::Auto || path == Mxfp8LinearPath::A16) &&
        (w_mxfp8.n == w_bf16.n) && (w_mxfp8.k & 63) == 0 && (w_bf16.k & 63) == 0 &&
        w_bf16.k <= 1024;
    if (use_fused) {
        if (blood_ptx_enabled() && w_bf16.has_lbf12() && w_bf16.data != nullptr &&
            blood_ptx::can_dispatch_mxfp8_plus_lbf12(tokens, w_mxfp8.n, w_mxfp8.k, w_bf16.k)) {
            CUDA_CHECK(blood_ptx::launch_mxfp8_plus_lbf12(
                x_mxfp8, w_mxfp8.codes, w_mxfp8.scales, x_bf16, w_bf16.data, w_bf16.lbf12_sm,
                w_bf16.lbf12_ec, w_bf16.lbf12_ebase, out, tokens, w_mxfp8.n, w_mxfp8.k, w_bf16.k,
                stream, /*pdl=*/true));
            return;
        }
        if (tokens == 1) return launch_mxfp8_plus_bf16_t<1>(x_mxfp8, w_mxfp8, x_bf16, w_bf16, out, stream);
        if (tokens == 2) return launch_mxfp8_plus_bf16_t<2>(x_mxfp8, w_mxfp8, x_bf16, w_bf16, out, stream);
        if (tokens == 3) return launch_mxfp8_plus_bf16_t<3>(x_mxfp8, w_mxfp8, x_bf16, w_bf16, out, stream);
        if (tokens == 4) return launch_mxfp8_plus_bf16_t<4>(x_mxfp8, w_mxfp8, x_bf16, w_bf16, out, stream);
        if (tokens == 5) return launch_mxfp8_plus_bf16_t<5>(x_mxfp8, w_mxfp8, x_bf16, w_bf16, out, stream);
        if (tokens == 6) return launch_mxfp8_plus_bf16_t<6>(x_mxfp8, w_mxfp8, x_bf16, w_bf16, out, stream);
        if (tokens == 7) return launch_mxfp8_plus_bf16_t<7>(x_mxfp8, w_mxfp8, x_bf16, w_bf16, out, stream);
        return launch_mxfp8_plus_bf16_t<8>(x_mxfp8, w_mxfp8, x_bf16, w_bf16, out, stream);
    }
    linear_mxfp8(x_mxfp8, tokens, w_mxfp8, linear_store_bf16(out), workspace, workspace_bytes,
                 stream, path);
    linear_bf16(x_bf16, tokens, w_bf16, linear_add_bf16(out), cublas, workspace, workspace_bytes,
                stream);
}

void linear_nvfp4(const __nv_bfloat16* x, std::int32_t tokens, const Nvfp4Weight& weight,
                  const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    if (tokens <= 0) return;
    const int hblk = static_cast<int>(weight.hadamard_block);
    if (hblk != 0 && hblk != 32 && hblk != 64 && hblk != 128) {
        throw std::invalid_argument("linear_nvfp4: hadamard_block must be 0, 32, 64, or 128");
    }
    const bool is_relu2    = (epilogue.kind == LinearEpilogue::ClampedRelu2);
    const bool fast_ep_ok  = (epilogue.kind == LinearEpilogue::StoreBf16) ||
                             (is_relu2 && epilogue.out_mx_codes == nullptr &&
                              epilogue.out_mx_scales == nullptr);
    if (fast_ep_ok && epilogue.head_tiles == nullptr && epilogue.out != nullptr) {
        if (tokens <= 8 && !is_relu2 && blood_ptx_enabled() &&
            blood_ptx::can_dispatch_nvfp4(tokens, weight.n, weight.k)) {
            if (hblk == 0) {
                CUDA_CHECK(blood_ptx::launch_nvfp4(x, weight.codes, weight.scales,
                                                   weight.row_scales, epilogue.out, tokens,
                                                   weight.n, weight.k, stream, /*pdl=*/true));
                return;
            }
            if (static_cast<std::size_t>(tokens) * static_cast<std::size_t>(weight.k) <=
                    kNvfp4HadBufElems &&
                claim_nvfp4_had_stream(stream)) {
                __nv_bfloat16* x_rot = nullptr;
                CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&x_rot), g_nvfp4_had_x));
                launch_hadamard_rotate_bf16(x, x_rot, tokens, weight.k, hblk, stream);
                CUDA_CHECK(blood_ptx::launch_nvfp4(x_rot, weight.codes, weight.scales,
                                                   weight.row_scales, epilogue.out, tokens,
                                                   weight.n, weight.k, stream, /*pdl=*/true));
                return;
            }
        }
        if (tokens >= 9 && tokens <= 32 &&
            can_dispatch_coalesced_mma_nvfp4(tokens, weight, epilogue)) {
            linear_nvfp4_coalesced_mma(x, tokens, weight, epilogue, stream);
            return;
        }
        if (tokens > 32 && hblk != 0 && can_dispatch_coalesced_mma_nvfp4(32, weight, epilogue)) {
            for (std::int32_t off = 0; off < tokens; off += 32) {
                const std::int32_t chunk = std::min<std::int32_t>(32, tokens - off);
                auto sub_ep              = epilogue;
                sub_ep.out               = static_cast<__nv_bfloat16*>(epilogue.out) +
                             static_cast<std::int64_t>(off) * weight.n;
                if (chunk >= 9) {
                    linear_nvfp4_coalesced_mma(x + static_cast<std::int64_t>(off) * weight.k, chunk,
                                               weight, sub_ep, stream);
                } else {
                    linear_nvfp4(x + static_cast<std::int64_t>(off) * weight.k, chunk, weight,
                                 sub_ep, stream);
                }
            }
            return;
        }
    }
    if (hblk == 32) {
        linear_nvfp4_hadamard_fallback<32>(x, tokens, weight, epilogue, stream);
        return;
    }
    if (hblk == 64) {
        linear_nvfp4_hadamard_fallback<64>(x, tokens, weight, epilogue, stream);
        return;
    }
    if (hblk == 128) {
        linear_nvfp4_hadamard_fallback<128>(x, tokens, weight, epilogue, stream);
        return;
    }
    linear_lowbit<Nvfp4Format>(x, tokens, weight, epilogue, stream);
}

void linear_q6(const __nv_bfloat16* x, std::int32_t tokens, const Q6Weight& weight,
               const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    linear_lowbit<Q6Format>(x, tokens, weight, epilogue, stream);
}

void linear_q5(const __nv_bfloat16* x, std::int32_t tokens, const Q5Weight& weight,
               const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    linear_lowbit<Q5Format>(x, tokens, weight, epilogue, stream);
}

void linear_q6_split(const __nv_bfloat16* x, std::int32_t tokens, const Q6SplitWeight& weight,
                     const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    linear_lowbit<Q6SplitFormat>(x, tokens, weight, epilogue, stream);
}

std::size_t linear_q6_split_screened_workspace_bytes(std::int32_t n, std::int32_t max_tokens) {
    if (n <= 0 || max_tokens <= 0) return 0;
    const std::int32_t t      = std::min<std::int32_t>(max_tokens, kQ6ScreenMaxTokens);
    const std::size_t meta_sz = align256(sizeof(Q6ScreenMeta));
    const std::size_t hist_sz =
        align256(static_cast<std::size_t>(t) * kQ6ScreenHistBins * sizeof(std::uint32_t));
    const std::size_t cand_sz = align256(static_cast<std::size_t>(n) * sizeof(std::int32_t));
    const std::size_t mask_sz = align256(static_cast<std::size_t>(n) * sizeof(std::uint32_t));
    return meta_sz + 2u * hist_sz + cand_sz + mask_sz;
}

void linear_q6_split_screened(const __nv_bfloat16* x, std::int32_t tokens,
                              const Q6SplitWeight& weight, float* logits, const HeadTiles* tiles,
                              void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
                              std::int32_t k_cand, const std::int32_t* force_exact_dev,
                              const std::uint32_t* exact_row_mask_dev) {
    if (tokens <= 0) return;
    if ((weight.k & 31) != 0) {
        throw std::invalid_argument("linear_q6_split_screened: k must be multiple of 32");
    }
    if (k_cand <= 0) k_cand = kQ6ScreenDefaultCand;

    const std::size_t needed = linear_q6_split_screened_workspace_bytes(weight.n, tokens);
    if (tokens > kQ6ScreenMaxTokens || weight.n <= k_cand || workspace == nullptr ||
        workspace_bytes < needed) {
        linear_q6_split(x, tokens, weight, linear_store_f32(logits, tiles), stream);
        return;
    }

    const Q6ScreenWorkspace sw = bind_q6_screen_ws(workspace, weight.n, tokens);
    if (tokens == 1)      launch_q6_split_screened_simt<1>(x, weight, logits, tiles, force_exact_dev, exact_row_mask_dev, sw, k_cand, stream);
    else if (tokens == 2) launch_q6_split_screened_simt<2>(x, weight, logits, tiles, force_exact_dev, exact_row_mask_dev, sw, k_cand, stream);
    else if (tokens == 3) launch_q6_split_screened_simt<3>(x, weight, logits, tiles, force_exact_dev, exact_row_mask_dev, sw, k_cand, stream);
    else if (tokens == 4) launch_q6_split_screened_simt<4>(x, weight, logits, tiles, force_exact_dev, exact_row_mask_dev, sw, k_cand, stream);
    else if (tokens == 5) launch_q6_split_screened_simt<5>(x, weight, logits, tiles, force_exact_dev, exact_row_mask_dev, sw, k_cand, stream);
    else if (tokens <= 16) launch_q6_split_screened_mma<1>(x, tokens, weight, logits, tiles, force_exact_dev, exact_row_mask_dev, sw, k_cand, stream);
    else                  launch_q6_split_screened_mma<2>(x, tokens, weight, logits, tiles, force_exact_dev, exact_row_mask_dev, sw, k_cand, stream);
}

}  // namespace chonkengine::kernels
