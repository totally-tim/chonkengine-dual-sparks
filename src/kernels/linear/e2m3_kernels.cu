// OCP MXFP6 E2M3 (6.25 bpw, block-32 UE8M0) quantizer & Blackwell sm_121a linear kernels:
//   - Startup GPU quantizer: exact hardware round-to-nearest-even (`cvt.rn.satfinite.e2m3x2.f32`)
//     with 2-candidate MSE UE8M0 scale search over {E_ceil, E_ceil - 1}.
//   - Narrow decode (T = 1..8): Blood PTX 8.8 GEMV + fused E2M3 + LBF12 (`shared_w2 + up_proj`),
//     with general CUDA fallback for arbitrary K % 32 == 0 / epilogues / HeadTiles.
//   - Medium decode / verify (T = 5..32): 128B-coalesced Blackwell native W6A8 Tensor Core MMA
//     (`mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m3.f32.ue8m0`)
//     for StoreBf16, ClampedRelu2 (BF16 or fused MXFP8), and fused E2M3 + LBF12/BF16!

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.cuh"
#include "kernels/common/math.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/linear/blood_ptx_kernels.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/linear_output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace chonkengine::kernels {
namespace {

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

bool e2m3_blood_ptx_enabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("CHONKENGINE_BLOOD_PTX");
        if (!env || !*env) return true;
        const std::string_view v(env);
        if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF") return false;
        return true;
    }();
    return enabled;
}

std::int32_t e2m3_mma_min_t() noexcept {
    static const std::int32_t min_t = [] {
        const char* env = std::getenv("CHONKENGINE_E2M3_MMA_MIN_T");
        if (!env || !*env) return std::int32_t{9};
        return std::clamp<std::int32_t>(static_cast<std::int32_t>(std::atoi(env)), 5, 33);
    }();
    return min_t;
}

bool device_supports_sm120() noexcept {
    static const bool supported = [] {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            return false;
        }
        return maj >= 12;
    }();
    return supported;
}

__device__ __forceinline__ uint4 ld_stream_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_stream_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_stream_u1(const void* p) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ int swiz16(int r, int bc) { return bc ^ (((r >> 1) & 3) << 4); }

__device__ __forceinline__ void ldmatrix_x4(std::uint32_t& r0, std::uint32_t& r1,
                                            std::uint32_t& r2, std::uint32_t& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(std::uint32_t& r0, std::uint32_t& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                                  std::uint32_t a0, std::uint32_t a1,
                                                  std::uint32_t a2, std::uint32_t a3,
                                                  std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint32_t decode_lbf12_pair_bf16x2(std::uint32_t sm16,
                                                                  std::uint32_t ec8,
                                                                  std::uint32_t eb) {
    const std::uint32_t sm0 = sm16 & 0xFFu;
    const std::uint32_t sm1 = (sm16 >> 8) & 0xFFu;
    const std::uint32_t d0  = ec8 & 0xFu;
    const std::uint32_t d1  = (ec8 >> 4) & 0xFu;
    const std::uint32_t e0  = (d0 == 15u) ? 0u : (eb - d0);
    const std::uint32_t e1  = (d1 == 15u) ? 0u : (eb - d1);
    const std::uint32_t b0  = ((sm0 & 0x80u) << 8) | (e0 << 7) | (sm0 & 0x7Fu);
    const std::uint32_t b1  = ((sm1 & 0x80u) << 8) | (e1 << 7) | (sm1 & 0x7Fu);
    return b0 | (b1 << 16);
}

// =============================================================================
// 1. Startup GPU Quantizer: BF16 [N][K] -> OCP MXFP6 E2M3 (2-candidate MSE UE8M0)
//    4 adjacent threads per 32-element block (each thread owns 8 contiguous BF16s).
//    Evaluates {E_ceil, max(E_ceil - 1, 0)} with exact hardware E2M3 round-to-nearest-even.
// =============================================================================
__global__ __launch_bounds__(256) void quantize_e2m3_kernel(const __nv_bfloat16* __restrict__ src,
                                                            E2m3Weight dst) {
    const std::int32_t k_blocks   = dst.k >> 5;
    const std::int64_t total_blks = static_cast<std::int64_t>(dst.n) * k_blocks;
    const std::int64_t blk        = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 2) +
                                    static_cast<std::int64_t>(threadIdx.x >> 2);
    if (blk >= total_blks) return;

    const int tid           = static_cast<int>(threadIdx.x);
    const int sub           = tid & 3;
    const unsigned sub_mask = 0xFu << (tid & 28);
    const std::int64_t row  = blk / k_blocks;
    const std::int32_t b_k  = static_cast<std::int32_t>(blk - row * k_blocks);
    const std::int64_t base = row * dst.k + b_k * 32 + sub * 8;

    const uint4 raw             = *reinterpret_cast<const uint4*>(src + base);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float vals[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f  = __bfloat1622float2(pairs[i]);
        vals[2 * i]     = f.x;
        vals[2 * i + 1] = f.y;
        amax            = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));

    std::uint8_t best_e8 = 0u;
    std::uint8_t best_c[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

    if (amax > 0.0f) {
        const std::uint8_t e_ceil = mx::amax_to_ue8m0_e2m3_ceil(amax);
        const std::uint8_t cands[2] = {
            e_ceil,
            (e_ceil > 0u) ? static_cast<std::uint8_t>(e_ceil - 1u) : std::uint8_t{0u},
        };
        const int n_cands = (cands[1] != cands[0]) ? 2 : 1;
        float best_mse    = INFINITY;

#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            if (ci >= n_cands) break;
            const std::uint8_t e8 = cands[ci];
            const float sc        = mx::ue8m0_to_f32(e8);
            const float inv_sc    = mx::ue8m0_inv_to_f32(e8);
            float mse             = 0.0f;
            std::uint8_t codes[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float x0           = vals[2 * i] * inv_sc;
                const float x1           = vals[2 * i + 1] * inv_sc;
                const std::uint16_t pk2  = mx::e2m3x2_from_f32x2(x0, x1);
                codes[2 * i]             = static_cast<std::uint8_t>(pk2 & 0x3Fu);
                codes[2 * i + 1]         = static_cast<std::uint8_t>((pk2 >> 8) & 0x3Fu);
                const std::uint32_t f16p = mx::f16x2_from_e2m3x2(pk2);
                const float2 dq          = __half22float2(*reinterpret_cast<const __half2*>(&f16p));
                const float d0           = fmaf(-dq.x, sc, vals[2 * i]);
                const float d1           = fmaf(-dq.y, sc, vals[2 * i + 1]);
                mse                      = fmaf(d0, d0, fmaf(d1, d1, mse));
            }
            mse += __shfl_xor_sync(sub_mask, mse, 1);
            mse += __shfl_xor_sync(sub_mask, mse, 2);
            if (mse < best_mse) {
                best_mse = mse;
                best_e8  = e8;
#pragma unroll
                for (int i = 0; i < 8; ++i) best_c[i] = codes[i];
            }
        }
    }

    // Pack into planar 16-element half-block format:
    //   lo_word: byte j = lo(j) | (lo(j+4) << 4)
    //   hi_word: byte j = (hi(j+8)<<0) | (hi(j+12)<<2) | (hi(j)<<4) | (hi(j+4)<<6)
    std::uint32_t lo_word = 0u;
    std::uint32_t hi_part = 0u;
    const bool is_lo_half = ((sub & 1) == 0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const std::uint32_t c0 = best_c[j];
        const std::uint32_t c1 = best_c[j + 4];
        lo_word |= ((c0 & 0xFu) | ((c1 & 0xFu) << 4)) << (j * 8);
        const std::uint32_t h0 = (c0 >> 4) & 3u;
        const std::uint32_t h1 = (c1 >> 4) & 3u;
        if (is_lo_half) {
            hi_part |= ((h0 << 4) | (h1 << 6)) << (j * 8);
        } else {
            hi_part |= ((h0 << 0) | (h1 << 2)) << (j * 8);
        }
    }
    const std::uint32_t hi_word = hi_part | __shfl_xor_sync(sub_mask, hi_part, 1);

    auto* lo4_u32 = reinterpret_cast<std::uint32_t*>(
        const_cast<std::uint8_t*>(dst.lo4 + row * (dst.k >> 1) + b_k * 16));
    lo4_u32[sub] = lo_word;

    if (is_lo_half) {
        auto* hi2_u32 = reinterpret_cast<std::uint32_t*>(
            const_cast<std::uint8_t*>(dst.hi2 + row * (dst.k >> 2) + b_k * 8));
        hi2_u32[sub >> 1] = hi_word;
    }
    if (sub == 0) {
        const_cast<std::uint8_t*>(dst.scales)[row * k_blocks + b_k] = best_e8;
    }
}

// =============================================================================
// 2. General CUDA E2M3 GEMV Fallback (any K % 32 == 0, all epilogues & HeadTiles)
// =============================================================================
template <int Tokens, int RowsPerWarp, int RowWarps, int KSplit, class Output, bool FullTokens>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void e2m3_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, E2m3Weight w, std::int32_t live_tokens, Output output) {
    if constexpr (FullTokens) live_tokens = Tokens;

    const int warp         = static_cast<int>(threadIdx.x) >> 5;
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    const int row_warp     = warp / KSplit;
    const int k_slice      = warp % KSplit;
    const int cta_row_base = static_cast<int>(blockIdx.x) * RowWarps * RowsPerWarp;
    if (detail::head_tile_inactive(output, cta_row_base, RowWarps * RowsPerWarp)) return;
    const int row_base = cta_row_base + row_warp * RowsPerWarp;

    pdl_trigger();

    const std::int32_t k_blocks = w.k >> 5;
    const int blk_in_warp       = lane >> 1;
    const int half              = lane & 1;
    const std::int32_t kb_step  = KSplit * 16;

    auto load_blk = [&](std::int32_t kb, uint2 (&lo)[RowsPerWarp], std::uint32_t (&hi)[RowsPerWarp],
                        float (&sc)[RowsPerWarp]) {
        const std::int64_t k_off = static_cast<std::int64_t>(kb) * 32 + half * 16;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
            if (row < w.n && kb < k_blocks) {
                lo[r] = ld_stream_u2(w.lo4 + static_cast<std::int64_t>(row) * (w.k >> 1) +
                                     (k_off >> 1));
                hi[r] = ld_stream_u1(w.hi2 + static_cast<std::int64_t>(row) * (w.k >> 2) +
                                     (k_off >> 2));
                sc[r] = mx::ue8m0_to_f32(w.scales[static_cast<std::int64_t>(row) * k_blocks + kb]);
            } else {
                lo[r] = make_uint2(0u, 0u);
                hi[r] = 0u;
                sc[r] = 0.0f;
            }
        }
    };

    const std::int32_t kb_cur = k_slice * 16 + blk_in_warp;
    uint2 lo_cur[RowsPerWarp];
    std::uint32_t hi_cur[RowsPerWarp];
    float sc_cur[RowsPerWarp];
    if (kb_cur < k_blocks) load_blk(kb_cur, lo_cur, hi_cur, sc_cur);

    pdl_wait();
    x = pdl_coherent(x);

    float acc[RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
    }

    for (std::int32_t kb = kb_cur; kb < k_blocks; kb += kb_step) {
        const std::int64_t k_off = static_cast<std::int64_t>(kb) * 32 + half * 16;
        const std::int32_t kb_nx = kb + kb_step;

        uint2 lo_nx[RowsPerWarp];
        std::uint32_t hi_nx[RowsPerWarp];
        float sc_nx[RowsPerWarp];
        if (kb_nx < k_blocks) load_blk(kb_nx, lo_nx, hi_nx, sc_nx);

#pragma unroll
        for (int t0 = 0; t0 < Tokens; t0 += 4) {
            uint4 x_raw[4][2];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int t = t0 + c;
                if (t < Tokens && (FullTokens || t < live_tokens)) {
                    const __nv_bfloat16* xp = x + static_cast<std::int64_t>(t) * w.k + k_off;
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
            for (int r = 0; r < RowsPerWarp; ++r) {
                if (row_base + r >= w.n) continue;
                const uint4 u            = mx::unpack_e2m3x16_to_u4(lo_cur[r], hi_cur[r]);
                const std::uint16_t* h16 = reinterpret_cast<const std::uint16_t*>(&u);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const std::uint32_t f2 = mx::f16x2_from_e2m3x2(h16[j]);
                    const float2 wf        = __half22float2(*reinterpret_cast<const __half2*>(&f2));
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int t = t0 + c;
                        if (t < Tokens && (FullTokens || t < live_tokens)) {
                            const __nv_bfloat162* xp2 =
                                reinterpret_cast<const __nv_bfloat162*>(&x_raw[c][j >> 2]);
                            const float2 xf = __bfloat1622float2(xp2[j & 3]);
                            dot0[r][c]      = fmaf(xf.x, wf.x, dot0[r][c]);
                            dot1[r][c]      = fmaf(xf.y, wf.y, dot1[r][c]);
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int t = t0 + c;
                    if (t < Tokens && (FullTokens || t < live_tokens)) {
                        acc[r][t] = fmaf(dot0[r][c] + dot1[r][c], sc_cur[r], acc[r][t]);
                    }
                }
            }
        }

        if (kb_nx < k_blocks) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                lo_cur[r] = lo_nx[r];
                hi_cur[r] = hi_nx[r];
                sc_cur[r] = sc_nx[r];
            }
        }
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    const float s = warp_sum(acc[r][t]);
                    if (lane == 0 && row < w.n) output.store(row, t, s);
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
            if (row < w.n) {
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
void launch_e2m3_gemv_cfg(const __nv_bfloat16* x, std::int32_t tokens, const E2m3Weight& w,
                          Output output, cudaStream_t stream) {
    const int blocks = div_up(w.n, kR * kRW);
    if (tokens == Tokens) {
        CUDA_CHECK(pdl_launch(e2m3_gemv_kernel<Tokens, kR, kRW, kKS, Output, true>, dim3(blocks),
                              dim3(kRW * kKS * 32), 0, stream, x, w, Tokens, output));
    } else {
        CUDA_CHECK(pdl_launch(e2m3_gemv_kernel<Tokens, kR, kRW, kKS, Output, false>, dim3(blocks),
                              dim3(kRW * kKS * 32), 0, stream, x, w, tokens, output));
    }
}

template <int Tokens, class Output>
void launch_e2m3_gemv_t(const __nv_bfloat16* x, std::int32_t tokens, const E2m3Weight& w,
                        Output output, cudaStream_t stream) {
    if (w.k <= 1024) {
        launch_e2m3_gemv_cfg<Tokens, 2, 4, 1>(x, tokens, w, output, stream);
    } else if (w.n <= 512) {
        launch_e2m3_gemv_cfg<Tokens, 2, 2, 4>(x, tokens, w, output, stream);
    } else {
        launch_e2m3_gemv_cfg<Tokens, 2, 2, 2>(x, tokens, w, output, stream);
    }
}

template <class Output>
void dispatch_e2m3_gemv_cuda(const __nv_bfloat16* x, std::int32_t tokens, const E2m3Weight& w,
                             Output output, cudaStream_t stream) {
    for (; tokens > 8; tokens -= 8) {
        launch_e2m3_gemv_t<8>(x, 8, w, output, stream);
        x += static_cast<std::int64_t>(8) * w.k;
        output.data += static_cast<std::int64_t>(8) * output.ld;
    }
    if (tokens == 1)      launch_e2m3_gemv_t<1>(x, tokens, w, output, stream);
    else if (tokens == 2) launch_e2m3_gemv_t<2>(x, tokens, w, output, stream);
    else if (tokens == 3) launch_e2m3_gemv_t<3>(x, tokens, w, output, stream);
    else if (tokens == 4) launch_e2m3_gemv_t<4>(x, tokens, w, output, stream);
    else if (tokens == 5) launch_e2m3_gemv_t<5>(x, tokens, w, output, stream);
    else if (tokens == 6) launch_e2m3_gemv_t<6>(x, tokens, w, output, stream);
    else if (tokens == 7) launch_e2m3_gemv_t<7>(x, tokens, w, output, stream);
    else                  launch_e2m3_gemv_t<8>(x, tokens, w, output, stream);
}

// =============================================================================
// 3. 128B-Coalesced Blackwell W6A8 MXFP8 x MXFP6 (E2M3) Tensor Core MMA (T <= 32)
//    EpilogueMode: 0 = StoreBf16, 1 = ClampedRelu2 -> BF16, 2 = ClampedRelu2 -> MXFP8 (+opt BF16)
// =============================================================================
template <int MTiles, int RowWarps, int KSplit, bool TwoAhead, int EpilogueMode>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void e2m3_coalesced128_mma_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_lo4, const std::uint8_t* __restrict__ b_hi2,
    const std::uint8_t* __restrict__ b_scales, std::int32_t M, std::int32_t N, std::int32_t K,
    float clamp_scale, __nv_bfloat16* __restrict__ out_bf, std::uint8_t* __restrict__ out_mc,
    std::uint8_t* __restrict__ out_ms) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int kWarps = RowWarps * KSplit;
    constexpr int kBM    = MTiles * 16;
    constexpr int kBK    = 128;
    constexpr int kBN    = RowWarps * 8;

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int row_warp  = warp / KSplit;
    const int k_slice   = warp % KSplit;
    const int tid_in_ks = row_warp * 32 + lane;
    const int gid       = lane >> 2;
    const int tg        = lane & 3;
    const int sub_r4    = lane >> 3;
    const int sub_c8    = lane & 7;

    const int cta_n  = static_cast<int>(blockIdx.x) * kBN;
    const int n_base = cta_n + row_warp * 8;

    pdl_trigger();

    const std::int32_t k_blocks = K >> 5;
    const std::int32_t k_half   = K >> 1;
    const std::int32_t k_qtr    = K >> 2;
    const std::int32_t k_step   = KSplit * kBK;
    const std::int32_t k_iters  = K / k_step;
    const std::int32_t k0_init  = k_slice * kBK;

    auto load_b128 = [&](std::int32_t k0, uint2& lo0, std::uint32_t& hi0, uint2& lo1,
                         std::uint32_t& hi1, std::uint32_t& sb) {
        const std::int64_t r0 = n_base + sub_r4;
        const std::int64_t r1 = n_base + 4 + sub_r4;
        const std::int64_t lo_off = (k0 >> 1) + sub_c8 * 8;
        const std::int64_t hi_off = (k0 >> 2) + sub_c8 * 4;
        if (r0 < N) {
            lo0 = ld_stream_u2(b_lo4 + r0 * k_half + lo_off);
            hi0 = ld_stream_u1(b_hi2 + r0 * k_qtr + hi_off);
        } else {
            lo0 = make_uint2(0u, 0u);
            hi0 = 0u;
        }
        if (r1 < N) {
            lo1 = ld_stream_u2(b_lo4 + r1 * k_half + lo_off);
            hi1 = ld_stream_u1(b_hi2 + r1 * k_qtr + hi_off);
        } else {
            lo1 = make_uint2(0u, 0u);
            hi1 = 0u;
        }
        if (tg == 0 && (n_base + gid) < N) {
            sb = *reinterpret_cast<const std::uint32_t*>(
                b_scales + static_cast<std::int64_t>(n_base + gid) * k_blocks + (k0 >> 5));
        } else {
            sb = 0u;
        }
    };

    uint2 lo_c0{}, lo_c1{}, lo_p0{}, lo_p1{};
    std::uint32_t hi_c0 = 0u, hi_c1 = 0u, hi_p0 = 0u, hi_p1 = 0u;
    std::uint32_t sb_c = 0u, sb_p = 0u;
    load_b128(k0_init, lo_c0, hi_c0, lo_c1, hi_c1, sb_c);
    if constexpr (TwoAhead) {
        if (k_iters > 1) load_b128(k_step + k0_init, lo_p0, hi_p0, lo_p1, hi_p1, sb_p);
    }

    pdl_wait();
    a_codes  = pdl_coherent(a_codes);
    a_scales = pdl_coherent(a_scales);

    union Smem {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][kBM][kBK];
            alignas(4)  std::uint8_t sSA[2][KSplit][kBM][4];
            alignas(16) std::uint8_t sB[kWarps][8][kBK];
        } mx;
        float red[KSplit > 1 ? KSplit - 1 : 1][RowWarps][MTiles][16][8];
        float out[EpilogueMode == 2 ? kBM : 1][EpilogueMode == 2 ? kBN : 1];
    };
    static_assert(sizeof(Smem) <= 49152, "e2m3_coalesced128 SMEM exceeds 48 KiB");
    __shared__ Smem smem;

    auto load_sa_mx = [&](int buf, std::int32_t k0) {
        constexpr int kTotalVecs = kBM * 8;
#pragma unroll
        for (int i = tid_in_ks; i < kTotalVecs; i += RowWarps * 32) {
            const int r = i >> 3;
            const int c = (i & 7) * 16;
            *reinterpret_cast<uint4*>(&smem.mx.sA[buf][k_slice][r][swiz16(r, c)]) =
                (r < M) ? *reinterpret_cast<const uint4*>(
                              a_codes + static_cast<std::int64_t>(r) * K + k0 + c)
                        : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid_in_ks < kBM) {
            *reinterpret_cast<std::uint32_t*>(&smem.mx.sSA[buf][k_slice][tid_in_ks][0]) =
                (tid_in_ks < M)
                    ? *reinterpret_cast<const std::uint32_t*>(
                          a_scales + static_cast<std::int64_t>(tid_in_ks) * k_blocks + (k0 >> 5))
                    : 0u;
        }
    };
    load_sa_mx(0, k0_init);
    __syncthreads();

    float acc[MTiles][4];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    const int b_r    = lane & 7;
    const int b_half = (lane >> 3) & 1;

    int buf = 0;
    for (std::int32_t it = 0; it < k_iters; ++it) {
        const bool has_nx = (it + 1 < k_iters);
        *reinterpret_cast<uint4*>(&smem.mx.sB[warp][sub_r4][swiz16(sub_r4, sub_c8 * 16)]) =
            mx::unpack_e2m3x16_to_u4(lo_c0, hi_c0);
        *reinterpret_cast<uint4*>(&smem.mx.sB[warp][4 + sub_r4][swiz16(4 + sub_r4, sub_c8 * 16)]) =
            mx::unpack_e2m3x16_to_u4(lo_c1, hi_c1);
        __syncwarp();

        uint2 lo_n0{}, lo_n1{};
        std::uint32_t hi_n0 = 0u, hi_n1 = 0u, sb_n = 0u;
        if constexpr (TwoAhead) {
            if (it + 2 < k_iters) {
                load_b128((it + 2) * k_step + k0_init, lo_n0, hi_n0, lo_n1, hi_n1, sb_n);
            }
            if (has_nx) load_sa_mx(buf ^ 1, (it + 1) * k_step + k0_init);
        } else {
            if (has_nx) {
                load_b128((it + 1) * k_step + k0_init, lo_n0, hi_n0, lo_n1, hi_n1, sb_n);
                load_sa_mx(buf ^ 1, (it + 1) * k_step + k0_init);
            }
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int base_bc = ks * 32;
            const int b_c     = base_bc + b_half * 16;
            std::uint32_t b0, b1;
            ldmatrix_x2(b0, b1,
                        static_cast<unsigned>(
                            __cvta_generic_to_shared(&smem.mx.sB[warp][b_r][swiz16(b_r, b_c)])));
            const std::uint32_t sfb = (sb_c >> (ks * 8)) & 0xFFu;
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int a_r = mt * 16 + (lane & 15);
                const int a_c = base_bc + (lane >> 4) * 16;
                std::uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            static_cast<unsigned>(__cvta_generic_to_shared(
                                &smem.mx.sA[buf][k_slice][a_r][swiz16(a_r, a_c)])));
                const int sf_row        = mt * 16 + gid + ((tg & 1) ? 8 : 0);
                const std::uint32_t sfa = smem.mx.sSA[buf][k_slice][sf_row][ks];
                mx::mma_mxfp8_mxfp6_m16n8k32(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1,
                                             a2, a3, b0, b1, sfa, sfb);
            }
        }

        if (has_nx) {
            if constexpr (TwoAhead) {
                lo_c0 = lo_p0;
                hi_c0 = hi_p0;
                lo_c1 = lo_p1;
                hi_c1 = hi_p1;
                sb_c  = sb_p;
                lo_p0 = lo_n0;
                hi_p0 = hi_n0;
                lo_p1 = lo_n1;
                hi_p1 = hi_n1;
                sb_p  = sb_n;
            } else {
                lo_c0 = lo_n0;
                hi_c0 = hi_n0;
                lo_c1 = lo_n1;
                hi_c1 = hi_n1;
                sb_c  = sb_n;
            }
            __syncthreads();
            buf ^= 1;
        }
    }

    if constexpr (KSplit > 1) {
        __syncthreads();
        if (k_slice > 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2]         = acc[mt][0];
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2 + 1]     = acc[mt][1];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2]     = acc[mt][2];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (k_slice == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                for (int ks = 0; ks < KSplit - 1; ++ks) {
                    acc[mt][0] += smem.red[ks][row_warp][mt][gid][tg * 2];
                    acc[mt][1] += smem.red[ks][row_warp][mt][gid][tg * 2 + 1];
                    acc[mt][2] += smem.red[ks][row_warp][mt][gid + 8][tg * 2];
                    acc[mt][3] += smem.red[ks][row_warp][mt][gid + 8][tg * 2 + 1];
                }
            }
        }
    }

    if constexpr (EpilogueMode == 0 || EpilogueMode == 1) {
        if (k_slice == 0) {
            const int n0 = n_base + tg * 2;
            if (n0 + 1 < N) {
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
                    const int m0 = mt * 16 + gid;
                    const int m1 = m0 + 8;
                    float v0 = acc[mt][0], v1 = acc[mt][1], v2 = acc[mt][2], v3 = acc[mt][3];
                    if constexpr (EpilogueMode == 1) {
                        v0 = mx::clamped_relu2_f32(v0, clamp_scale);
                        v1 = mx::clamped_relu2_f32(v1, clamp_scale);
                        v2 = mx::clamped_relu2_f32(v2, clamp_scale);
                        v3 = mx::clamped_relu2_f32(v3, clamp_scale);
                    }
                    if (m0 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            out_bf + static_cast<std::int64_t>(m0) * N + n0) =
                            __floats2bfloat162_rn(v0, v1);
                    }
                    if (m1 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            out_bf + static_cast<std::int64_t>(m1) * N + n0) =
                            __floats2bfloat162_rn(v2, v3);
                    }
                }
            }
        }
    } else {
        __syncthreads();
        if (k_slice == 0) {
            const int ln0 = row_warp * 8 + tg * 2;
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int lm0  = mt * 16 + gid;
                const int lm1  = lm0 + 8;
                const float v0 = mx::clamped_relu2_f32(acc[mt][0], clamp_scale);
                const float v1 = mx::clamped_relu2_f32(acc[mt][1], clamp_scale);
                const float v2 = mx::clamped_relu2_f32(acc[mt][2], clamp_scale);
                const float v3 = mx::clamped_relu2_f32(acc[mt][3], clamp_scale);
                smem.out[lm0][ln0]     = v0;
                smem.out[lm0][ln0 + 1] = v1;
                smem.out[lm1][ln0]     = v2;
                smem.out[lm1][ln0 + 1] = v3;
                if (out_bf != nullptr) {
                    const int gn0 = cta_n + ln0;
                    if (gn0 + 1 < N) {
                        if (lm0 < M) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                out_bf + static_cast<std::int64_t>(lm0) * N + gn0) =
                                __floats2bfloat162_rn(v0, v1);
                        }
                        if (lm1 < M) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                out_bf + static_cast<std::int64_t>(lm1) * N + gn0) =
                                __floats2bfloat162_rn(v2, v3);
                        }
                    }
                }
            }
        }
        __syncthreads();

        constexpr int kBlksPerRow  = (kBN >= 32) ? (kBN >> 5) : 1;
        constexpr int kTotalBlks   = kBM * (kBN >> 5);
        constexpr int kAlignedBlks = (kTotalBlks + 7) & ~7;
        const int sub              = tid & 3;
        for (int b = tid >> 2; b < kAlignedBlks; b += (kWarps * 32) >> 2) {
            const bool in_b  = (b < kTotalBlks);
            const int lm     = in_b ? (b / kBlksPerRow) : 0;
            const int bn     = in_b ? (b % kBlksPerRow) : 0;
            const int gn32   = cta_n + bn * 32;
            const bool valid = in_b && (lm < M) && (gn32 < N);
            float vals[8];
            float lmax = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                vals[i] = valid ? smem.out[lm][bn * 32 + sub * 8 + i] : 0.0f;
                lmax    = fmaxf(lmax, fabsf(vals[i]));
            }
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 2));
            if (valid) {
                float inv_sc          = 0.0f;
                const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(lmax, inv_sc);
                std::uint8_t q8[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float s = fminf(fmaxf(vals[i] * inv_sc, -448.0f), 448.0f);
                    q8[i]         = static_cast<std::uint8_t>(
                        __nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
                }
                *reinterpret_cast<uint2*>(
                    out_mc + static_cast<std::int64_t>(lm) * N + gn32 + sub * 8) =
                    *reinterpret_cast<const uint2*>(q8);
                if (sub == 0) {
                    out_ms[static_cast<std::int64_t>(lm) * (N >> 5) + (gn32 >> 5)] = e8;
                }
            }
        }
    }
#endif
}

// =============================================================================
// 4. Fused E2M3 (shared_w2) + LBF12/BF16 (up_proj) Coalesced MMA (T in [9, 32])
// =============================================================================
template <int MTiles, int RowWarps, int KSplit, bool TwoAheadMx, bool BfPacked>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void e2m3_plus_bf16_coalesced_mma_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_lo4, const std::uint8_t* __restrict__ b_hi2,
    const std::uint8_t* __restrict__ b_scales, std::int32_t M, std::int32_t N, std::int32_t K,
    const __nv_bfloat16* __restrict__ x_bf, const __nv_bfloat16* __restrict__ bf_raw,
    const std::uint8_t* __restrict__ bf_sm, const std::uint8_t* __restrict__ bf_ec,
    const std::uint8_t* __restrict__ bf_eb, std::int32_t K_bf,
    __nv_bfloat16* __restrict__ out_bf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int kWarps = RowWarps * KSplit;
    constexpr int kBM    = MTiles * 16;
    constexpr int kBN    = RowWarps * 8;

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int row_warp  = warp / KSplit;
    const int k_slice   = warp % KSplit;
    const int tid_in_ks = row_warp * 32 + lane;
    const int gid       = lane >> 2;
    const int tg        = lane & 3;
    const int sub_r4    = lane >> 3;
    const int sub_c8    = lane & 7;

    const int cta_n  = static_cast<int>(blockIdx.x) * kBN;
    const int n_base = cta_n + row_warp * 8;

    pdl_trigger();

    const std::int32_t k_blocks = K >> 5;
    const std::int32_t k_half   = K >> 1;
    const std::int32_t k_qtr    = K >> 2;
    const std::int32_t k_step   = KSplit * 128;
    const std::int32_t k_iters  = K / k_step;
    const std::int32_t k0_init  = k_slice * 128;

    auto load_b128 = [&](std::int32_t k0, uint2& lo0, std::uint32_t& hi0, uint2& lo1,
                         std::uint32_t& hi1, std::uint32_t& sb) {
        const std::int64_t r0     = n_base + sub_r4;
        const std::int64_t r1     = n_base + 4 + sub_r4;
        const std::int64_t lo_off = (k0 >> 1) + sub_c8 * 8;
        const std::int64_t hi_off = (k0 >> 2) + sub_c8 * 4;
        if (r0 < N) {
            lo0 = ld_stream_u2(b_lo4 + r0 * k_half + lo_off);
            hi0 = ld_stream_u1(b_hi2 + r0 * k_qtr + hi_off);
        } else {
            lo0 = make_uint2(0u, 0u);
            hi0 = 0u;
        }
        if (r1 < N) {
            lo1 = ld_stream_u2(b_lo4 + r1 * k_half + lo_off);
            hi1 = ld_stream_u1(b_hi2 + r1 * k_qtr + hi_off);
        } else {
            lo1 = make_uint2(0u, 0u);
            hi1 = 0u;
        }
        if (tg == 0 && (n_base + gid) < N) {
            sb = *reinterpret_cast<const std::uint32_t*>(
                b_scales + static_cast<std::int64_t>(n_base + gid) * k_blocks + (k0 >> 5));
        } else {
            sb = 0u;
        }
    };

    uint2 lo_c0{}, lo_c1{}, lo_p0{}, lo_p1{};
    std::uint32_t hi_c0 = 0u, hi_c1 = 0u, hi_p0 = 0u, hi_p1 = 0u;
    std::uint32_t sb_c = 0u, sb_p = 0u;
    load_b128(k0_init, lo_c0, hi_c0, lo_c1, hi_c1, sb_c);
    if constexpr (TwoAheadMx) {
        if (k_iters > 1) load_b128(k_step + k0_init, lo_p0, hi_p0, lo_p1, hi_p1, sb_p);
    }

    pdl_wait();
    a_codes  = pdl_coherent(a_codes);
    a_scales = pdl_coherent(a_scales);
    x_bf     = pdl_coherent(x_bf);

    union Smem {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][kBM][128];
            alignas(4)  std::uint8_t sSA[2][KSplit][kBM][4];
            alignas(16) std::uint8_t sB[kWarps][8][128];
        } mx;
        float red[KSplit > 1 ? KSplit - 1 : 1][RowWarps][MTiles][16][8];
    };
    static_assert(sizeof(Smem) <= 49152, "e2m3_plus_bf16 SMEM exceeds 48 KiB");
    __shared__ Smem smem;

    auto load_sa_mx = [&](int buf, std::int32_t k0) {
        constexpr int kTotalVecs = kBM * 8;
#pragma unroll
        for (int i = tid_in_ks; i < kTotalVecs; i += RowWarps * 32) {
            const int r = i >> 3;
            const int c = (i & 7) * 16;
            *reinterpret_cast<uint4*>(&smem.mx.sA[buf][k_slice][r][swiz16(r, c)]) =
                (r < M) ? *reinterpret_cast<const uint4*>(
                              a_codes + static_cast<std::int64_t>(r) * K + k0 + c)
                        : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid_in_ks < kBM) {
            *reinterpret_cast<std::uint32_t*>(&smem.mx.sSA[buf][k_slice][tid_in_ks][0]) =
                (tid_in_ks < M)
                    ? *reinterpret_cast<const std::uint32_t*>(
                          a_scales + static_cast<std::int64_t>(tid_in_ks) * k_blocks + (k0 >> 5))
                    : 0u;
        }
    };
    load_sa_mx(0, k0_init);
    __syncthreads();

    float acc[MTiles][4];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    const int b_r    = lane & 7;
    const int b_half = (lane >> 3) & 1;

    // Phase 1: E2M3 W6A8 K-loop
    int buf = 0;
    for (std::int32_t it = 0; it < k_iters; ++it) {
        const bool has_nx = (it + 1 < k_iters);
        *reinterpret_cast<uint4*>(&smem.mx.sB[warp][sub_r4][swiz16(sub_r4, sub_c8 * 16)]) =
            mx::unpack_e2m3x16_to_u4(lo_c0, hi_c0);
        *reinterpret_cast<uint4*>(&smem.mx.sB[warp][4 + sub_r4][swiz16(4 + sub_r4, sub_c8 * 16)]) =
            mx::unpack_e2m3x16_to_u4(lo_c1, hi_c1);
        __syncwarp();

        uint2 lo_n0{}, lo_n1{};
        std::uint32_t hi_n0 = 0u, hi_n1 = 0u, sb_n = 0u;
        if constexpr (TwoAheadMx) {
            if (it + 2 < k_iters) {
                load_b128((it + 2) * k_step + k0_init, lo_n0, hi_n0, lo_n1, hi_n1, sb_n);
            }
            if (has_nx) load_sa_mx(buf ^ 1, (it + 1) * k_step + k0_init);
        } else {
            if (has_nx) {
                load_b128((it + 1) * k_step + k0_init, lo_n0, hi_n0, lo_n1, hi_n1, sb_n);
                load_sa_mx(buf ^ 1, (it + 1) * k_step + k0_init);
            }
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int base_bc = ks * 32;
            std::uint32_t b0, b1;
            ldmatrix_x2(b0, b1,
                        static_cast<unsigned>(__cvta_generic_to_shared(
                            &smem.mx.sB[warp][b_r][swiz16(b_r, base_bc + b_half * 16)])));
            const std::uint32_t sfb = (sb_c >> (ks * 8)) & 0xFFu;
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int a_r = mt * 16 + (lane & 15);
                std::uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            static_cast<unsigned>(__cvta_generic_to_shared(
                                &smem.mx.sA[buf][k_slice][a_r]
                                           [swiz16(a_r, base_bc + (lane >> 4) * 16)])));
                const int sf_row        = mt * 16 + gid + ((tg & 1) ? 8 : 0);
                const std::uint32_t sfa = smem.mx.sSA[buf][k_slice][sf_row][ks];
                mx::mma_mxfp8_mxfp6_m16n8k32(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1,
                                             a2, a3, b0, b1, sfa, sfb);
            }
        }
        if (has_nx) {
            if constexpr (TwoAheadMx) {
                lo_c0 = lo_p0;
                hi_c0 = hi_p0;
                lo_c1 = lo_p1;
                hi_c1 = hi_p1;
                sb_c  = sb_p;
                lo_p0 = lo_n0;
                hi_p0 = hi_n0;
                lo_p1 = lo_n1;
                hi_p1 = hi_n1;
                sb_p  = sb_n;
            } else {
                lo_c0 = lo_n0;
                hi_c0 = hi_n0;
                lo_c1 = lo_n1;
                hi_c1 = hi_n1;
                sb_c  = sb_n;
            }
            __syncthreads();
            buf ^= 1;
        }
    }

    // Phase 2: Scoped LBF12/BF16 up_proj (`BK_bf = 64`, reuses smem.mx)
    __syncthreads();
    {
        const std::int32_t bf_b     = K_bf >> 5;
        const std::int32_t bf_h     = K_bf >> 1;
        const std::int32_t bf_step  = KSplit * 64;
        const std::int32_t bf_iters = (K_bf + bf_step - 1) / bf_step;

        auto load_bf64 = [&](std::int32_t k0, uint2 (&sm)[2], std::uint32_t (&ec)[2],
                             std::uint32_t (&eb)[2], uint4 (&rw)[2]) {
            const bool k_ok       = (k0 < K_bf);
            const std::int32_t kk = k0 + sub_c8 * 8;
            const std::int32_t kb = kk >> 5;
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const std::int64_t r64 = n_base + rr * 4 + sub_r4;
                if (!k_ok || r64 >= N) {
                    if constexpr (BfPacked) {
                        eb[rr] = 0u;
                        sm[rr] = make_uint2(0u, 0u);
                        ec[rr] = 0xFFFFFFFFu;
                    } else {
                        rw[rr] = make_uint4(0u, 0u, 0u, 0u);
                    }
                } else if constexpr (BfPacked) {
                    eb[rr] = __ldg(bf_eb + r64 * bf_b + kb);
                    sm[rr] = ld_stream_u2(bf_sm + r64 * K_bf + kk);
                    ec[rr] = ld_stream_u1(bf_ec + r64 * bf_h + (kk >> 1));
                } else {
                    rw[rr] = ld_stream_u4(bf_raw + r64 * K_bf + kk);
                }
            }
        };

        auto load_sa_bf = [&](int b_idx, std::int32_t k0) {
            constexpr int kTotalVecs = kBM * 8;
            const bool k_ok          = (k0 < K_bf);
#pragma unroll
            for (int i = tid_in_ks; i < kTotalVecs; i += RowWarps * 32) {
                const int r = i >> 3;
                const int v = i & 7;
                *reinterpret_cast<uint4*>(&smem.mx.sA[b_idx][k_slice][r][swiz16(r, v * 16)]) =
                    (k_ok && r < M) ? *reinterpret_cast<const uint4*>(
                                          x_bf + static_cast<std::int64_t>(r) * K_bf + k0 + v * 8)
                                    : make_uint4(0u, 0u, 0u, 0u);
            }
        };

        uint2 sm_c[2];
        std::uint32_t ec_c[2], eb_c[2];
        uint4 rw_c[2];
        load_bf64(k_slice * 64, sm_c, ec_c, eb_c, rw_c);
        load_sa_bf(0, k_slice * 64);
        __syncthreads();

        int bbuf = 0;
        for (std::int32_t it = 0; it < bf_iters; ++it) {
            const std::int32_t k0   = it * bf_step + k_slice * 64;
            const std::int32_t k_nx = k0 + bf_step;
            const bool active       = (k0 < K_bf);
            const bool has_nx       = (it + 1 < bf_iters);

            uint2 sm_n[2];
            std::uint32_t ec_n[2], eb_n[2];
            uint4 rw_n[2];
            if (has_nx) {
                load_bf64(k_nx, sm_n, ec_n, eb_n, rw_n);
                load_sa_bf(bbuf ^ 1, k_nx);
            }

            if (active) {
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int r = rr * 4 + sub_r4;
                    uint4 bv;
                    if constexpr (BfPacked) {
                        if (eb_c[rr] != 255u) {
                            bv.x = decode_lbf12_pair_bf16x2(sm_c[rr].x & 0xFFFFu, ec_c[rr] & 0xFFu,
                                                            eb_c[rr]);
                            bv.y = decode_lbf12_pair_bf16x2(sm_c[rr].x >> 16,
                                                            (ec_c[rr] >> 8) & 0xFFu, eb_c[rr]);
                            bv.z = decode_lbf12_pair_bf16x2(sm_c[rr].y & 0xFFFFu,
                                                            (ec_c[rr] >> 16) & 0xFFu, eb_c[rr]);
                            bv.w = decode_lbf12_pair_bf16x2(sm_c[rr].y >> 16, ec_c[rr] >> 24,
                                                            eb_c[rr]);
                        } else {
                            const std::int64_t r64 = n_base + r;
                            bv = (r64 < N) ? ld_stream_u4(bf_raw + r64 * K_bf + k0 + sub_c8 * 8)
                                           : make_uint4(0u, 0u, 0u, 0u);
                        }
                    } else {
                        bv = rw_c[rr];
                    }
                    *reinterpret_cast<uint4*>(&smem.mx.sB[warp][r][swiz16(r, sub_c8 * 16)]) = bv;
                }
                __syncwarp();
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int base_bc = ks * 32;
                    std::uint32_t b0, b1;
                    ldmatrix_x2(b0, b1,
                                static_cast<unsigned>(__cvta_generic_to_shared(
                                    &smem.mx.sB[warp][b_r][swiz16(b_r, base_bc + b_half * 16)])));
#pragma unroll
                    for (int mt = 0; mt < MTiles; ++mt) {
                        const int a_r = mt * 16 + (lane & 15);
                        std::uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3,
                                    static_cast<unsigned>(__cvta_generic_to_shared(
                                        &smem.mx.sA[bbuf][k_slice][a_r]
                                                   [swiz16(a_r, base_bc + (lane >> 4) * 16)])));
                        mma_bf16_m16n8k16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1,
                                          a2, a3, b0, b1);
                    }
                }
            }

            if (has_nx) {
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    if constexpr (BfPacked) {
                        sm_c[rr] = sm_n[rr];
                        ec_c[rr] = ec_n[rr];
                        eb_c[rr] = eb_n[rr];
                    } else {
                        rw_c[rr] = rw_n[rr];
                    }
                }
                __syncthreads();
                bbuf ^= 1;
            }
        }
    }

    if constexpr (KSplit > 1) {
        __syncthreads();
        if (k_slice > 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2]         = acc[mt][0];
                smem.red[k_slice - 1][row_warp][mt][gid][tg * 2 + 1]     = acc[mt][1];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2]     = acc[mt][2];
                smem.red[k_slice - 1][row_warp][mt][gid + 8][tg * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (k_slice == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                for (int ks = 0; ks < KSplit - 1; ++ks) {
                    acc[mt][0] += smem.red[ks][row_warp][mt][gid][tg * 2];
                    acc[mt][1] += smem.red[ks][row_warp][mt][gid][tg * 2 + 1];
                    acc[mt][2] += smem.red[ks][row_warp][mt][gid + 8][tg * 2];
                    acc[mt][3] += smem.red[ks][row_warp][mt][gid + 8][tg * 2 + 1];
                }
            }
        }
    }

    if (k_slice == 0) {
        const int n0 = n_base + tg * 2;
        if (n0 + 1 < N) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m0 = mt * 16 + gid;
                const int m1 = m0 + 8;
                if (m0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        out_bf + static_cast<std::int64_t>(m0) * N + n0) =
                        __floats2bfloat162_rn(acc[mt][0], acc[mt][1]);
                }
                if (m1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        out_bf + static_cast<std::int64_t>(m1) * N + n0) =
                        __floats2bfloat162_rn(acc[mt][2], acc[mt][3]);
                }
            }
        }
    }
#endif
}

// =============================================================================
// 5. CUDA Fallback Fused E2M3 + BF16/LBF12 GEMV (T <= 8, non-Blood shapes)
// =============================================================================
template <int Tokens, int RowsPerWarp, int RowWarps, int KSplit, bool UseLbf12>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void e2m3_plus_bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x_e2m3, E2m3Weight w_e2m3,
    const __nv_bfloat16* __restrict__ x_bf, const __nv_bfloat16* __restrict__ bf_raw,
    const std::uint8_t* __restrict__ bf_sm, const std::uint8_t* __restrict__ bf_ec,
    const std::uint8_t* __restrict__ bf_ebase, std::int32_t k_bf,
    __nv_bfloat16* __restrict__ out) {
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int row_warp = warp / KSplit;
    const int k_slice  = warp % KSplit;
    const int row_base = (static_cast<int>(blockIdx.x) * RowWarps + row_warp) * RowsPerWarp;

    pdl_trigger();
    pdl_wait();
    x_e2m3 = pdl_coherent(x_e2m3);
    x_bf   = pdl_coherent(x_bf);

    float acc[RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
    }

    const std::int32_t k_blocks = w_e2m3.k >> 5;
    const int blk_in_warp       = lane >> 1;
    const int half              = lane & 1;
    const std::int32_t kb_step  = KSplit * 16;

    for (std::int32_t kb = k_slice * 16 + blk_in_warp; kb < k_blocks; kb += kb_step) {
        const std::int64_t k_off = static_cast<std::int64_t>(kb) * 32 + half * 16;
        uint2 lo[RowsPerWarp];
        std::uint32_t hi[RowsPerWarp];
        float sc[RowsPerWarp];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
            if (row < w_e2m3.n) {
                lo[r] = ld_stream_u2(w_e2m3.lo4 + static_cast<std::int64_t>(row) * (w_e2m3.k >> 1) +
                                     (k_off >> 1));
                hi[r] = ld_stream_u1(w_e2m3.hi2 + static_cast<std::int64_t>(row) * (w_e2m3.k >> 2) +
                                     (k_off >> 2));
                sc[r] =
                    mx::ue8m0_to_f32(w_e2m3.scales[static_cast<std::int64_t>(row) * k_blocks + kb]);
            } else {
                lo[r] = make_uint2(0u, 0u);
                hi[r] = 0u;
                sc[r] = 0.0f;
            }
        }
#pragma unroll
        for (int t0 = 0; t0 < Tokens; t0 += 4) {
            uint4 x_raw[4][2];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (t0 + c < Tokens) {
                    const __nv_bfloat16* xp =
                        x_e2m3 + static_cast<std::int64_t>(t0 + c) * w_e2m3.k + k_off;
                    x_raw[c][0] = *reinterpret_cast<const uint4*>(xp);
                    x_raw[c][1] = *reinterpret_cast<const uint4*>(xp + 8);
                }
            }
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                if (row_base + r >= w_e2m3.n) continue;
                float d0[4]              = {0.0f, 0.0f, 0.0f, 0.0f};
                float d1[4]              = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint4 u            = mx::unpack_e2m3x16_to_u4(lo[r], hi[r]);
                const std::uint16_t* h16 = reinterpret_cast<const std::uint16_t*>(&u);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const std::uint32_t f2 = mx::f16x2_from_e2m3x2(h16[j]);
                    const float2 wf        = __half22float2(*reinterpret_cast<const __half2*>(&f2));
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (t0 + c < Tokens) {
                            const __nv_bfloat162* xp2 =
                                reinterpret_cast<const __nv_bfloat162*>(&x_raw[c][j >> 2]);
                            const float2 xf = __bfloat1622float2(xp2[j & 3]);
                            d0[c]           = fmaf(xf.x, wf.x, d0[c]);
                            d1[c]           = fmaf(xf.y, wf.y, d1[c]);
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (t0 + c < Tokens) acc[r][t0 + c] = fmaf(d0[c] + d1[c], sc[r], acc[r][t0 + c]);
                }
            }
        }
    }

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
            if (row < w_e2m3.n) {
                const std::int64_t r64 = row;
                if constexpr (UseLbf12) {
                    const std::uint32_t eb = __ldg(bf_ebase + r64 * bf_blks + (kk >> 5));
                    const uint2 sm         = ld_stream_u2(bf_sm + r64 * k_bf + kk);
                    const std::uint32_t ec = ld_stream_u1(bf_ec + r64 * bf_half + (kk >> 1));
                    if (eb != 255u) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const std::uint32_t s_m = (sm.x >> (i * 8)) & 0xFFu;
                            const std::uint32_t d   = (ec >> (i * 4)) & 0xFu;
                            const std::uint32_t e   = (d == 15u) ? 0u : (eb - d);
                            wf[r][i] = __uint_as_float(((s_m & 0x80u) << 24) | (e << 23) |
                                                       ((s_m & 0x7Fu) << 16));
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const std::uint32_t s_m = (sm.y >> (i * 8)) & 0xFFu;
                            const std::uint32_t d   = (ec >> ((i + 4) * 4)) & 0xFu;
                            const std::uint32_t e   = (d == 15u) ? 0u : (eb - d);
                            wf[r][i + 4] = __uint_as_float(((s_m & 0x80u) << 24) | (e << 23) |
                                                           ((s_m & 0x7Fu) << 16));
                        }
                    } else {
                        const uint4 wp = ld_stream_u4(bf_raw + r64 * k_bf + kk);
                        const float2 a = bf16x2_bits_to_float2(wp.x);
                        const float2 b = bf16x2_bits_to_float2(wp.y);
                        const float2 c = bf16x2_bits_to_float2(wp.z);
                        const float2 d = bf16x2_bits_to_float2(wp.w);
                        wf[r][0] = a.x, wf[r][1] = a.y, wf[r][2] = b.x, wf[r][3] = b.y;
                        wf[r][4] = c.x, wf[r][5] = c.y, wf[r][6] = d.x, wf[r][7] = d.y;
                    }
                } else {
                    const uint4 wp = ld_stream_u4(bf_raw + r64 * k_bf + kk);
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
            const uint4 xp =
                *reinterpret_cast<const uint4*>(x_bf + static_cast<std::int64_t>(t) * k_bf + kk);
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
        if (row < w_e2m3.n) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                float total = smem[row_warp][0][lane][t];
#pragma unroll
                for (int ks = 1; ks < KSplit; ++ks) total += smem[row_warp][ks][lane][t];
                out[static_cast<std::int64_t>(t) * w_e2m3.n + row] = __float2bfloat16_rn(total);
            }
        }
    }
}

template <int Tokens>
void launch_e2m3_plus_bf16_cuda_t(const __nv_bfloat16* x_e2m3, const E2m3Weight& w_e2m3,
                                  const __nv_bfloat16* x_bf, const Bf16Weight& w_bf,
                                  __nv_bfloat16* out, cudaStream_t stream) {
    constexpr int kR = 2, kRW = 2, kKS = 2;
    const int blocks  = div_up(w_e2m3.n, kR * kRW);
    const bool packed = w_bf.has_lbf12() && (w_bf.k & 31) == 0 && ((w_bf.k / kKS) & 31) == 0;
    if (packed) {
        CUDA_CHECK(pdl_launch(e2m3_plus_bf16_gemv_kernel<Tokens, kR, kRW, kKS, true>, dim3(blocks),
                              dim3(kRW * kKS * 32), 0, stream, x_e2m3, w_e2m3, x_bf, w_bf.data,
                              w_bf.lbf12_sm, w_bf.lbf12_ec, w_bf.lbf12_ebase, w_bf.k, out));
    } else {
        CUDA_CHECK(pdl_launch(e2m3_plus_bf16_gemv_kernel<Tokens, kR, kRW, kKS, false>, dim3(blocks),
                              dim3(kRW * kKS * 32), 0, stream, x_e2m3, w_e2m3, x_bf, w_bf.data,
                              w_bf.lbf12_sm, w_bf.lbf12_ec, w_bf.lbf12_ebase, w_bf.k, out));
    }
}

template <int EpilogueMode>
void launch_e2m3_mma_impl(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                          std::int32_t tokens, const E2m3Weight& weight,
                          const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    auto* out_bf        = static_cast<__nv_bfloat16*>(epilogue.out);
    const bool k_div384 = (weight.k % 384) == 0;
    const bool k_div512 = (weight.k & 511) == 0;

    if constexpr (EpilogueMode == 2) {
        const dim3 grid(static_cast<unsigned int>(weight.n / 32));
        if (tokens <= 16) {
            if (k_div384) {
                CUDA_CHECK(pdl_launch(e2m3_coalesced128_mma_kernel<1, 4, 3, false, 2>, grid,
                                      dim3(384), 0, stream, a_codes, a_scales, weight.lo4,
                                      weight.hi2, weight.scales, tokens, weight.n, weight.k,
                                      epilogue.clamp_scale, out_bf, epilogue.out_mx_codes,
                                      epilogue.out_mx_scales));
            } else {
                CUDA_CHECK(pdl_launch(e2m3_coalesced128_mma_kernel<1, 4, 2, true, 2>, grid,
                                      dim3(256), 0, stream, a_codes, a_scales, weight.lo4,
                                      weight.hi2, weight.scales, tokens, weight.n, weight.k,
                                      epilogue.clamp_scale, out_bf, epilogue.out_mx_codes,
                                      epilogue.out_mx_scales));
            }
        } else {
            if (k_div384) {
                CUDA_CHECK(pdl_launch(e2m3_coalesced128_mma_kernel<2, 4, 3, true, 2>, grid,
                                      dim3(384), 0, stream, a_codes, a_scales, weight.lo4,
                                      weight.hi2, weight.scales, tokens, weight.n, weight.k,
                                      epilogue.clamp_scale, out_bf, epilogue.out_mx_codes,
                                      epilogue.out_mx_scales));
            } else {
                CUDA_CHECK(pdl_launch(e2m3_coalesced128_mma_kernel<2, 4, 2, true, 2>, grid,
                                      dim3(256), 0, stream, a_codes, a_scales, weight.lo4,
                                      weight.hi2, weight.scales, tokens, weight.n, weight.k,
                                      epilogue.clamp_scale, out_bf, epilogue.out_mx_codes,
                                      epilogue.out_mx_scales));
            }
        }
        return;
    }

    const dim3 grid2(static_cast<unsigned int>(weight.n / 16));
    if (tokens <= 16) {
        if (k_div512) {
            CUDA_CHECK(pdl_launch(e2m3_coalesced128_mma_kernel<1, 2, 4, false, EpilogueMode>, grid2,
                                  dim3(256), 0, stream, a_codes, a_scales, weight.lo4, weight.hi2,
                                  weight.scales, tokens, weight.n, weight.k, epilogue.clamp_scale,
                                  out_bf, nullptr, nullptr));
        } else if (k_div384) {
            CUDA_CHECK(pdl_launch(e2m3_coalesced128_mma_kernel<1, 2, 3, false, EpilogueMode>, grid2,
                                  dim3(192), 0, stream, a_codes, a_scales, weight.lo4, weight.hi2,
                                  weight.scales, tokens, weight.n, weight.k, epilogue.clamp_scale,
                                  out_bf, nullptr, nullptr));
        } else {
            CUDA_CHECK(pdl_launch(e2m3_coalesced128_mma_kernel<1, 2, 2, false, EpilogueMode>, grid2,
                                  dim3(128), 0, stream, a_codes, a_scales, weight.lo4, weight.hi2,
                                  weight.scales, tokens, weight.n, weight.k, epilogue.clamp_scale,
                                  out_bf, nullptr, nullptr));
        }
    } else {
        if (k_div384) {
            CUDA_CHECK(pdl_launch(e2m3_coalesced128_mma_kernel<2, 2, 3, true, EpilogueMode>, grid2,
                                  dim3(192), 0, stream, a_codes, a_scales, weight.lo4, weight.hi2,
                                  weight.scales, tokens, weight.n, weight.k, epilogue.clamp_scale,
                                  out_bf, nullptr, nullptr));
        } else {
            CUDA_CHECK(pdl_launch(e2m3_coalesced128_mma_kernel<2, 2, 2, true, EpilogueMode>, grid2,
                                  dim3(128), 0, stream, a_codes, a_scales, weight.lo4, weight.hi2,
                                  weight.scales, tokens, weight.n, weight.k, epilogue.clamp_scale,
                                  out_bf, nullptr, nullptr));
        }
    }
}

}  // namespace

void quantize_bf16_to_e2m3(const __nv_bfloat16* src, const E2m3Weight& dst, cudaStream_t stream) {
    if (dst.n <= 0 || dst.k <= 0) return;
    if ((dst.k & 31) != 0) throw std::invalid_argument("quantize_bf16_to_e2m3: k must be multiple of 32");
    if (!dst.valid()) throw std::invalid_argument("quantize_bf16_to_e2m3: null destination buffer");
    const std::int64_t total_blks = static_cast<std::int64_t>(dst.n) * (dst.k >> 5);
    constexpr int kBlksPerCta     = 256 / 4;
    const auto grid = static_cast<unsigned int>((total_blks + kBlksPerCta - 1) / kBlksPerCta);
    quantize_e2m3_kernel<<<grid, 256, 0, stream>>>(src, dst);
    CUDA_CHECK(cudaGetLastError());
}

bool can_dispatch_e2m3_prequantized(std::int32_t tokens, const E2m3Weight& weight,
                                    const LinearEpilogueParams& epilogue) noexcept {
    if (!device_supports_sm120()) return false;
    if (tokens < 1 || tokens > 32) return false;
    if (!weight.valid() || weight.n <= 0 || weight.k <= 0 || (weight.k & 255) != 0) return false;
    if (epilogue.head_tiles != nullptr) return false;
    if (epilogue.kind == LinearEpilogue::StoreBf16) {
        return (weight.n & 15) == 0;
    }
    if (epilogue.kind == LinearEpilogue::ClampedRelu2) {
        const bool has_mx = (epilogue.out_mx_codes != nullptr && epilogue.out_mx_scales != nullptr);
        if ((epilogue.out_mx_codes != nullptr) != (epilogue.out_mx_scales != nullptr)) return false;
        return has_mx ? ((weight.n & 31) == 0) : ((weight.n & 15) == 0);
    }
    return false;
}

void linear_e2m3_prequantized(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                              std::int32_t tokens, const E2m3Weight& weight,
                              const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    if (tokens <= 0) return;
    if (!can_dispatch_e2m3_prequantized(tokens, weight, epilogue)) {
        throw std::invalid_argument("linear_e2m3_prequantized: unsupported shape/epilogue/arch");
    }
    if (epilogue.kind == LinearEpilogue::StoreBf16) {
        launch_e2m3_mma_impl<0>(a_codes, a_scales, tokens, weight, epilogue, stream);
        return;
    }
    if (epilogue.out_mx_codes != nullptr && epilogue.out_mx_scales != nullptr) {
        launch_e2m3_mma_impl<2>(a_codes, a_scales, tokens, weight, epilogue, stream);
        return;
    }
    launch_e2m3_mma_impl<1>(a_codes, a_scales, tokens, weight, epilogue, stream);
}

bool can_dispatch_e2m3_plus_bf16_prequantized(std::int32_t tokens, const E2m3Weight& w_e2m3,
                                              const Bf16Weight& w_bf16) noexcept {
    if (!device_supports_sm120()) return false;
    if (tokens < 1 || tokens > 32) return false;
    if (!w_e2m3.valid() || w_bf16.data == nullptr) return false;
    if (w_e2m3.n != w_bf16.n || w_e2m3.n <= 0 || (w_e2m3.n & 31) != 0) return false;
    if ((w_e2m3.k & 255) != 0 || (w_bf16.k & 127) != 0 || w_e2m3.k <= 0 || w_bf16.k <= 0) {
        return false;
    }
    return true;
}

void linear_e2m3_plus_bf16_prequantized(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                                        const E2m3Weight& w_e2m3, const __nv_bfloat16* x_bf16,
                                        const Bf16Weight& w_bf16, std::int32_t tokens,
                                        __nv_bfloat16* out, cudaStream_t stream) {
    if (tokens <= 0) return;
    if (!can_dispatch_e2m3_plus_bf16_prequantized(tokens, w_e2m3, w_bf16)) {
        throw std::invalid_argument("linear_e2m3_plus_bf16_prequantized: unsupported shape/arch");
    }
    const bool packed   = w_bf16.has_lbf12() && (w_bf16.k & 31) == 0;
    const bool k_div512 = (w_e2m3.k & 511) == 0;
    const dim3 grid(static_cast<unsigned int>(w_e2m3.n / 16));

    if (tokens <= 16) {
        if (packed) {
            if (k_div512) {
                CUDA_CHECK(pdl_launch(e2m3_plus_bf16_coalesced_mma_kernel<1, 2, 4, false, true>,
                                      grid, dim3(256), 0, stream, a_codes, a_scales, w_e2m3.lo4,
                                      w_e2m3.hi2, w_e2m3.scales, tokens, w_e2m3.n, w_e2m3.k, x_bf16,
                                      w_bf16.data, w_bf16.lbf12_sm, w_bf16.lbf12_ec,
                                      w_bf16.lbf12_ebase, w_bf16.k, out));
            } else {
                CUDA_CHECK(pdl_launch(e2m3_plus_bf16_coalesced_mma_kernel<1, 2, 2, false, true>,
                                      grid, dim3(128), 0, stream, a_codes, a_scales, w_e2m3.lo4,
                                      w_e2m3.hi2, w_e2m3.scales, tokens, w_e2m3.n, w_e2m3.k, x_bf16,
                                      w_bf16.data, w_bf16.lbf12_sm, w_bf16.lbf12_ec,
                                      w_bf16.lbf12_ebase, w_bf16.k, out));
            }
        } else {
            if (k_div512) {
                CUDA_CHECK(pdl_launch(e2m3_plus_bf16_coalesced_mma_kernel<1, 2, 4, false, false>,
                                      grid, dim3(256), 0, stream, a_codes, a_scales, w_e2m3.lo4,
                                      w_e2m3.hi2, w_e2m3.scales, tokens, w_e2m3.n, w_e2m3.k, x_bf16,
                                      w_bf16.data, w_bf16.lbf12_sm, w_bf16.lbf12_ec,
                                      w_bf16.lbf12_ebase, w_bf16.k, out));
            } else {
                CUDA_CHECK(pdl_launch(e2m3_plus_bf16_coalesced_mma_kernel<1, 2, 2, false, false>,
                                      grid, dim3(128), 0, stream, a_codes, a_scales, w_e2m3.lo4,
                                      w_e2m3.hi2, w_e2m3.scales, tokens, w_e2m3.n, w_e2m3.k, x_bf16,
                                      w_bf16.data, w_bf16.lbf12_sm, w_bf16.lbf12_ec,
                                      w_bf16.lbf12_ebase, w_bf16.k, out));
            }
        }
    } else {
        if (packed) {
            CUDA_CHECK(pdl_launch(e2m3_plus_bf16_coalesced_mma_kernel<2, 2, 2, true, true>, grid,
                                  dim3(128), 0, stream, a_codes, a_scales, w_e2m3.lo4, w_e2m3.hi2,
                                  w_e2m3.scales, tokens, w_e2m3.n, w_e2m3.k, x_bf16, w_bf16.data,
                                  w_bf16.lbf12_sm, w_bf16.lbf12_ec, w_bf16.lbf12_ebase, w_bf16.k,
                                  out));
        } else {
            CUDA_CHECK(pdl_launch(e2m3_plus_bf16_coalesced_mma_kernel<2, 2, 2, true, false>, grid,
                                  dim3(128), 0, stream, a_codes, a_scales, w_e2m3.lo4, w_e2m3.hi2,
                                  w_e2m3.scales, tokens, w_e2m3.n, w_e2m3.k, x_bf16, w_bf16.data,
                                  w_bf16.lbf12_sm, w_bf16.lbf12_ec, w_bf16.lbf12_ebase, w_bf16.k,
                                  out));
        }
    }
}

void linear_e2m3(const __nv_bfloat16* x, std::int32_t tokens, const E2m3Weight& weight,
                 const LinearEpilogueParams& epilogue, void* workspace,
                 std::size_t workspace_bytes, cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((weight.k & 31) != 0) throw std::invalid_argument("linear_e2m3: k must be multiple of 32");

    // 1. Blackwell native W6A8 Tensor Core MMA for T >= mma_min_t (default 9, sweepable 5..32).
    const std::size_t need_ws = linear_mxfp8_workspace_bytes(weight.k, tokens);
    if (tokens >= e2m3_mma_min_t() && workspace != nullptr && workspace_bytes >= need_ws &&
        can_dispatch_e2m3_prequantized(tokens, weight, epilogue)) {
        auto* base           = static_cast<std::uint8_t*>(workspace);
        const std::size_t cb = align256(static_cast<std::size_t>(tokens) * weight.k);
        std::uint8_t* a_c    = base;
        std::uint8_t* a_s    = base + cb;
        quantize_activations_mxfp8(x, tokens, weight.k, a_c, a_s, stream);
        linear_e2m3_prequantized(a_c, a_s, tokens, weight, epilogue, stream);
        return;
    }

    // 2. Blood PTX 8.8 GEMV for T = 1..8 on Blackwell sm_121a.
    if (e2m3_blood_ptx_enabled() && epilogue.head_tiles == nullptr &&
        epilogue.out_mx_codes == nullptr && epilogue.out_mx_scales == nullptr &&
        (epilogue.kind == LinearEpilogue::StoreBf16 ||
         (epilogue.kind == LinearEpilogue::ClampedRelu2 && epilogue.clamp_scale == 16.0f &&
          epilogue.out != nullptr))) {
        const bool is_relu2 = (epilogue.kind == LinearEpilogue::ClampedRelu2);
        if (blood_ptx::can_dispatch_e2m3(tokens, weight.n, weight.k, is_relu2)) {
            CUDA_CHECK(blood_ptx::launch_e2m3(x, weight.lo4, weight.hi2, weight.scales,
                                              epilogue.out, tokens, weight.n, weight.k, is_relu2,
                                              stream, /*pdl=*/true));
            return;
        }
    }

    // 3. General CUDA E2M3 GEMV fallback (any K % 32 == 0, all non-MXFP8-quantized epilogues & HeadTiles).
    if (epilogue.out_mx_codes != nullptr || epilogue.out_mx_scales != nullptr) {
        throw std::invalid_argument(
            "linear_e2m3: MXFP8-quantized epilogue requires MMA dispatch (workspace + aligned shape)");
    }
    const auto run = [&]<LinearEpilogue Kind>() {
        dispatch_e2m3_gemv_cuda(x, tokens, weight,
                                detail::EpilogueTraits<Kind>::make(epilogue, weight.n), stream);
    };
    switch (epilogue.kind) {
    case LinearEpilogue::StoreBf16:    return run.template operator()<LinearEpilogue::StoreBf16>();
    case LinearEpilogue::StoreF32:     return run.template operator()<LinearEpilogue::StoreF32>();
    case LinearEpilogue::ClampedRelu2: return run.template operator()<LinearEpilogue::ClampedRelu2>();
    case LinearEpilogue::AddBf16:      return run.template operator()<LinearEpilogue::AddBf16>();
    }
    throw std::invalid_argument("linear_e2m3: unknown epilogue");
}

void linear_e2m3_plus_bf16(const __nv_bfloat16* x_e2m3, const E2m3Weight& w_e2m3,
                           const __nv_bfloat16* x_bf16, const Bf16Weight& w_bf16,
                           std::int32_t tokens, __nv_bfloat16* out, CublasLtContext* cublas,
                           void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    if (tokens <= 0) return;

    const bool use_fused = (tokens <= 8) && (w_e2m3.n == w_bf16.n) && (w_e2m3.k & 63) == 0 &&
                           (w_bf16.k & 63) == 0 && w_bf16.k <= 1024;
    if (use_fused) {
        if (e2m3_blood_ptx_enabled() && w_bf16.has_lbf12() && w_bf16.data != nullptr &&
            blood_ptx::can_dispatch_e2m3_plus_lbf12(tokens, w_e2m3.n, w_e2m3.k, w_bf16.k)) {
            CUDA_CHECK(blood_ptx::launch_e2m3_plus_lbf12(
                x_e2m3, w_e2m3.lo4, w_e2m3.hi2, w_e2m3.scales, x_bf16, w_bf16.data,
                w_bf16.lbf12_sm, w_bf16.lbf12_ec, w_bf16.lbf12_ebase, out, tokens, w_e2m3.n,
                w_e2m3.k, w_bf16.k, stream, /*pdl=*/true));
            return;
        }
        if (tokens == 1) return launch_e2m3_plus_bf16_cuda_t<1>(x_e2m3, w_e2m3, x_bf16, w_bf16, out, stream);
        if (tokens == 2) return launch_e2m3_plus_bf16_cuda_t<2>(x_e2m3, w_e2m3, x_bf16, w_bf16, out, stream);
        if (tokens == 3) return launch_e2m3_plus_bf16_cuda_t<3>(x_e2m3, w_e2m3, x_bf16, w_bf16, out, stream);
        if (tokens == 4) return launch_e2m3_plus_bf16_cuda_t<4>(x_e2m3, w_e2m3, x_bf16, w_bf16, out, stream);
        if (tokens == 5) return launch_e2m3_plus_bf16_cuda_t<5>(x_e2m3, w_e2m3, x_bf16, w_bf16, out, stream);
        if (tokens == 6) return launch_e2m3_plus_bf16_cuda_t<6>(x_e2m3, w_e2m3, x_bf16, w_bf16, out, stream);
        if (tokens == 7) return launch_e2m3_plus_bf16_cuda_t<7>(x_e2m3, w_e2m3, x_bf16, w_bf16, out, stream);
        return launch_e2m3_plus_bf16_cuda_t<8>(x_e2m3, w_e2m3, x_bf16, w_bf16, out, stream);
    }

    // For T in [9, 32], use coalesced W6A8 + LBF12 MMA when workspace fits activation quant!
    const std::size_t need_ws = linear_mxfp8_workspace_bytes(w_e2m3.k, tokens);
    if (tokens >= 9 && tokens <= 32 && workspace != nullptr && workspace_bytes >= need_ws &&
        can_dispatch_e2m3_plus_bf16_prequantized(tokens, w_e2m3, w_bf16)) {
        auto* base           = static_cast<std::uint8_t*>(workspace);
        const std::size_t cb = align256(static_cast<std::size_t>(tokens) * w_e2m3.k);
        std::uint8_t* a_c    = base;
        std::uint8_t* a_s    = base + cb;
        quantize_activations_mxfp8(x_e2m3, tokens, w_e2m3.k, a_c, a_s, stream);
        linear_e2m3_plus_bf16_prequantized(a_c, a_s, w_e2m3, x_bf16, w_bf16, tokens, out, stream);
        return;
    }

    linear_e2m3(x_e2m3, tokens, w_e2m3, linear_store_bf16(out), workspace, workspace_bytes, stream);
    linear_bf16(x_bf16, tokens, w_bf16, linear_add_bf16(out), cublas, workspace, workspace_bytes,
                stream);
}

}  // namespace chonkengine::kernels
