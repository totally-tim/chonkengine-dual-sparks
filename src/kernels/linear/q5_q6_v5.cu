// V5 128B-aligned superblock kernels for Q5 (`02a_gdp_qkvg`) and Q6Split (`07_lm_head`).
// Pure GB10 sm_121a streaming loads (NO `.L2::cache_hint` evict_first, NO `.L2::256B` on sparse
// candidate gathers), PDL-native, CUDA-Graph capturable, zero spills.

#include "kernels/linear/q5_q6_v5.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/math.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/linear/blood_ptx_kernels.h"
#include "kernels/linear/linear_output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace chonkengine::kernels {
namespace {

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

// Dense contiguous streaming loads (Stage 1 / Q5Aligned8x16 — NO .L2::cache_hint!).
__device__ __forceinline__ uint4 ld_nc256_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_nc256_u32(const void* p) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// Sparse candidate-row loads (Stage 2 — NO .L2::256B to avoid dead neighbor-row prefetch!).
__device__ __forceinline__ uint2 ld_nc_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_nc_u32(const void* p) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint8_t ld_nc_u8(const void* p) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return static_cast<std::uint8_t>(v);
}

__device__ __forceinline__ float e4m3_to_f32(std::uint8_t s8) {
    const std::uint32_t f = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(s8));
    return __half22float2(*reinterpret_cast<const __half2*>(&f)).x;
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(std::uint16_t s16) {
    const std::uint32_t f = mx::f16x2_from_e4m3x2(s16);
    return __half22float2(*reinterpret_cast<const __half2*>(&f));
}

__device__ __forceinline__ std::uint32_t bf16x2_sub(std::uint32_t a, std::uint32_t b) {
    std::uint32_t r;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ void mx_transpose_4x4_u32(
    std::uint32_t u0, std::uint32_t u1, std::uint32_t u2, std::uint32_t u3, int tg,
    std::uint32_t& o0, std::uint32_t& o1, std::uint32_t& o2, std::uint32_t& o3) {
    const std::uint32_t x0 = __shfl_xor_sync(0xffffffffu, (tg & 2) ? u0 : u2, 2);
    const std::uint32_t x1 = __shfl_xor_sync(0xffffffffu, (tg & 2) ? u1 : u3, 2);
    const std::uint32_t v0 = (tg & 2) ? x0 : u0;
    const std::uint32_t v1 = (tg & 2) ? x1 : u1;
    const std::uint32_t v2 = (tg & 2) ? u2 : x0;
    const std::uint32_t v3 = (tg & 2) ? u3 : x1;
    const std::uint32_t y0 = __shfl_xor_sync(0xffffffffu, (tg & 1) ? v0 : v1, 1);
    const std::uint32_t y1 = __shfl_xor_sync(0xffffffffu, (tg & 1) ? v2 : v3, 1);
    o0 = (tg & 1) ? y0 : v0;
    o1 = (tg & 1) ? v1 : y0;
    o2 = (tg & 1) ? y1 : v2;
    o3 = (tg & 1) ? v3 : y1;
}

__device__ __forceinline__ int mx_swiz16(int row, int byte_col) {
    return byte_col ^ (((row >> 1) & 3) << 4);
}

// =============================================================================
// PART 1: Q5Aligned8x16 (`02a_gdp_qkvg`, 0% extra VRAM, T=1..4 GEMV & T=5..32 MMA)
// =============================================================================

__device__ __forceinline__ void decode_q5_4x_bf16x2(std::uint32_t lo_w, std::uint32_t hi_g,
                                                    std::uint32_t (&w2)[4]) {
    constexpr std::uint32_t kBias = 0x43004300u;
    constexpr std::uint32_t kSub  = 0x43104310u;
    w2[0] = bf16x2_sub(((lo_w & 0x000F000Fu) | kBias) | ((hi_g << 4) & 0x00100010u), kSub);
    w2[1] = bf16x2_sub((((lo_w >> 4) & 0x000F000Fu) | kBias) | ((hi_g << 3) & 0x00100010u), kSub);
    w2[2] = bf16x2_sub((((lo_w >> 8) & 0x000F000Fu) | kBias) | ((hi_g << 2) & 0x00100010u), kSub);
    w2[3] = bf16x2_sub((((lo_w >> 12) & 0x000F000Fu) | kBias) | ((hi_g << 1) & 0x00100010u), kSub);
}

template <class Output>
__device__ __forceinline__ void store_pair_epilogue(const Output& output, std::int32_t n0,
                                                    std::int32_t n1, std::int32_t m, float v0,
                                                    float v1, std::int32_t n) {
    if constexpr (std::is_same_v<Output, detail::OutBf16>) {
        if (n1 < n) {
            *reinterpret_cast<__nv_bfloat162*>(
                output.data + static_cast<std::int64_t>(m) * output.ld + n0) =
                __floats2bfloat162_rn(v0, v1);
        } else if (n0 < n) {
            output.store(n0, m, v0);
        }
    } else if constexpr (std::is_same_v<Output, detail::OutF32>) {
        if (n1 < n) {
            *reinterpret_cast<float2*>(
                output.data + static_cast<std::int64_t>(m) * output.ld + n0) = make_float2(v0, v1);
        } else if (n0 < n) {
            output.store(n0, m, v0);
        }
    } else {
        if (n0 < n) output.store(n0, m, v0);
        if (n1 < n) output.store(n1, m, v1);
    }
}

// 1A. FP32-exact GEMV on Q5Aligned8x16 (T=1..4 fallback when Blood PTX is off; 0 spills).
template <int Tokens, int RowWarps, int KSplit, class Output>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void q5_gemv_aligned8x16_kernel(
    const __nv_bfloat16* __restrict__ x, Q5Aligned8x16Weight w, Output output) {
    const int cta_n_base = static_cast<int>(blockIdx.x) * RowWarps * 8;
    if (cta_n_base >= w.n) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rw   = warp / KSplit;
    const int ks   = warp % KSplit;
    const int r8   = lane >> 2;
    const int kb4  = lane & 3;
    const int n8   = static_cast<int>(blockIdx.x) * RowWarps + rw;
    const int row  = n8 * 8 + r8;
    const int k16_tot = w.k >> 9;

    pdl_trigger();

    auto base_p = [&](int k16) {
        return w.data + (static_cast<std::int64_t>(n8) * k16_tot + k16) * 2688;
    };

    uint4 lo_c[4];
    uint4 hi4_c         = make_uint4(0u, 0u, 0u, 0u);
    std::uint32_t sc4_c = 0u;
    if (row < w.n && ks < k16_tot) {
        const std::uint8_t* p = base_p(ks);
        lo_c[0]               = ld_nc256_u4(p + lane * 16);
        lo_c[1]               = ld_nc256_u4(p + 512 + lane * 16);
        lo_c[2]               = ld_nc256_u4(p + 1024 + lane * 16);
        lo_c[3]               = ld_nc256_u4(p + 1536 + lane * 16);
        hi4_c                 = ld_nc256_u4(p + 2048 + lane * 16);
        sc4_c                 = ld_nc256_u32(p + 2560 + lane * 4);
    }

    pdl_wait();
    if (detail::head_tile_inactive(output, cta_n_base, RowWarps * 8)) return;
    x = pdl_coherent(x);

    float acc[Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t] = 0.0f;

    for (int k16 = ks; k16 < k16_tot; k16 += KSplit) {
        uint4 lo_n[4];
        uint4 hi4_n         = make_uint4(0u, 0u, 0u, 0u);
        std::uint32_t sc4_n = 0u;
        const bool has_nx   = (k16 + KSplit < k16_tot);
        if (has_nx && row < w.n) {
            const std::uint8_t* np = base_p(k16 + KSplit);
            lo_n[0]                = ld_nc256_u4(np + lane * 16);
            lo_n[1]                = ld_nc256_u4(np + 512 + lane * 16);
            lo_n[2]                = ld_nc256_u4(np + 1024 + lane * 16);
            lo_n[3]                = ld_nc256_u4(np + 1536 + lane * 16);
            hi4_n                  = ld_nc256_u4(np + 2048 + lane * 16);
            sc4_n                  = ld_nc256_u32(np + 2560 + lane * 4);
        }
        if (row < w.n) {
            const std::uint32_t his[4] = {hi4_c.x, hi4_c.y, hi4_c.z, hi4_c.w};
            const float2 s01           = e4m3x2_to_f32x2(static_cast<std::uint16_t>(sc4_c & 0xFFFFu));
            const float2 s23           = e4m3x2_to_f32x2(static_cast<std::uint16_t>(sc4_c >> 16));
            const float scs[4]         = {s01.x, s01.y, s23.x, s23.y};
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int kb                = k16 * 16 + sub * 4 + kb4;
                const std::uint32_t lows[4] = {lo_c[sub].x, lo_c[sub].y, lo_c[sub].z, lo_c[sub].w};
                float dot[Tokens];
#pragma unroll
                for (int t = 0; t < Tokens; ++t) dot[t] = 0.0f;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    std::uint32_t w2[4];
                    decode_q5_4x_bf16x2(lows[g], his[sub] >> (g * 4), w2);
                    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(w2);
                    float2 wf[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wb[j]);
#pragma unroll
                    for (int t = 0; t < Tokens; ++t) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(
                            x + static_cast<std::int64_t>(t) * w.k + kb * 32 + g * 8);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 xf = __bfloat1622float2(x2[j]);
                            dot[t]          = fmaf(xf.x, wf[j].x, fmaf(xf.y, wf[j].y, dot[t]));
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < Tokens; ++t) acc[t] = fmaf(dot[t], scs[sub], acc[t]);
            }
        }
        if (has_nx) {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) lo_c[sub] = lo_n[sub];
            hi4_c = hi4_n;
            sc4_c = sc4_n;
        }
    }

#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 2);
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 1);
    }
    if constexpr (KSplit == 1) {
        if (kb4 == 0 && row < w.n) {
            const float rsc = __ldg(w.row_scales + row);
#pragma unroll
            for (int t = 0; t < Tokens; ++t) output.store(row, t, acc[t] * rsc);
        }
    } else {
        __shared__ float smem[RowWarps][KSplit][8][Tokens];
        if (kb4 == 0) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) smem[rw][ks][r8][t] = acc[t];
        }
        __syncthreads();
        if (ks == 0 && lane < 8) {
            const int r_out = n8 * 8 + lane;
            if (r_out < w.n) {
                const float rsc = __ldg(w.row_scales + r_out);
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    float tot = smem[rw][0][lane][t];
#pragma unroll
                    for (int k = 1; k < KSplit; ++k) tot += smem[rw][k][lane][t];
                    output.store(r_out, t, tot * rsc);
                }
            }
        }
    }
}

// 1B. BF16->FP32 Tensor Core MMA on Q5Aligned8x16 (T=5..32, 0 spills, 99.99% BF16 exact).
template <int MTiles, int RowWarps, int KSplit, class Output>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void q5_mma_aligned8x16_kernel(
    const __nv_bfloat16* __restrict__ x, Q5Aligned8x16Weight w, std::int32_t live_tokens,
    Output output) {
    const int cta_n_base = static_cast<int>(blockIdx.x) * RowWarps * 8;
    if (cta_n_base >= w.n) return;

    constexpr int kBM  = MTiles * 16;
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int rw       = warp / KSplit;
    const int ks       = warp % KSplit;
    const int tid_ks   = rw * 32 + lane;
    const int gid      = lane >> 2;
    const int tg       = lane & 3;
    const int n8       = static_cast<int>(blockIdx.x) * RowWarps + rw;
    const int n_base   = n8 * 8;
    const int k16_tot  = w.k >> 9;
    const int k4_tot   = w.k >> 7;
    const int num_k16  = (k16_tot + KSplit - 1) / KSplit;
    const int tot_subs = num_k16 * 4;

    pdl_trigger();

    auto base_p = [&](int k16) {
        return w.data + (static_cast<std::int64_t>(n8) * k16_tot + k16) * 2688;
    };

    uint4 lo_c          = make_uint4(0u, 0u, 0u, 0u);
    uint4 hi4_c         = make_uint4(0u, 0u, 0u, 0u);
    std::uint32_t sc4_c = 0u;
    if (n_base < w.n && ks < k16_tot) {
        const std::uint8_t* p = base_p(ks);
        lo_c                  = ld_nc256_u4(p + lane * 16);
        hi4_c                 = ld_nc256_u4(p + 2048 + lane * 16);
        sc4_c                 = ld_nc256_u32(p + 2560 + lane * 4);
    }

    pdl_wait();
    if (detail::head_tile_inactive(output, cta_n_base, RowWarps * 8)) return;
    x = pdl_coherent(x);

    union Sm {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][4][kBM][64];
        } k;
        float red[RowWarps][KSplit > 1 ? KSplit - 1 : 1][MTiles][16][8];
    };
    static_assert(sizeof(Sm) <= 49152, "q5_mma_aligned8x16 static SMEM exceeds 48 KiB");
    __shared__ Sm sm;

    auto ld_sa = [&](int buf, int k4) {
        const bool ok = (k4 < k4_tot);
#pragma unroll
        for (int i = tid_ks; i < kBM * 16; i += RowWarps * 32) {
            const int r   = i >> 4;
            const int s4  = (i >> 2) & 3;
            const int c4  = i & 3;
            const uint4 v = (ok && r < live_tokens)
                                ? *reinterpret_cast<const uint4*>(
                                      x + static_cast<std::int64_t>(r) * w.k + k4 * 128 + s4 * 32 +
                                      c4 * 8)
                                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.k.sA[buf][ks][s4][r][mx_swiz16(r, c4 * 16)]) = v;
        }
    };

    ld_sa(0, ks * 4);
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
    for (int s_idx = 0; s_idx < tot_subs; ++s_idx) {
        const int it16     = s_idx >> 2;
        const int sub      = s_idx & 3;
        const int k16      = it16 * KSplit + ks;
        const bool valid_k = (n_base < w.n && k16 < k16_tot);
        const bool has_nx  = (s_idx + 1 < tot_subs);

        uint4 lo_n          = make_uint4(0u, 0u, 0u, 0u);
        uint4 hi4_n         = hi4_c;
        std::uint32_t sc4_n = sc4_c;
        if (has_nx) {
            const int n_k16 = ((s_idx + 1) >> 2) * KSplit + ks;
            const int n_sub = (s_idx + 1) & 3;
            if (n_base < w.n && n_k16 < k16_tot) {
                const std::uint8_t* np = base_p(n_k16);
                lo_n                   = ld_nc256_u4(np + n_sub * 512 + lane * 16);
                if (n_sub == 0) {
                    hi4_n = ld_nc256_u4(np + 2048 + lane * 16);
                    sc4_n = ld_nc256_u32(np + 2560 + lane * 4);
                }
            }
            ld_sa(buf ^ 1, n_k16 * 4 + n_sub);
        }

        if (valid_k) {
            const std::uint32_t hi_c =
                (sub == 0) ? hi4_c.x : (sub == 1) ? hi4_c.y : (sub == 2) ? hi4_c.z : hi4_c.w;
            const float sc_c = e4m3_to_f32(static_cast<std::uint8_t>((sc4_c >> (sub * 8)) & 0xFFu));
            std::uint32_t lo_kb[4];
            mx_transpose_4x4_u32(lo_c.x, lo_c.y, lo_c.z, lo_c.w, tg, lo_kb[0], lo_kb[1], lo_kb[2],
                                 lo_kb[3]);
#pragma unroll
            for (int kb4 = 0; kb4 < 4; ++kb4) {
                const std::uint32_t hi_kb = __shfl_sync(0xffffffffu, hi_c, gid * 4 + kb4);
                std::uint32_t w2[4];
                decode_q5_4x_bf16x2(lo_kb[kb4], hi_kb >> (tg * 4), w2);
                std::uint32_t b0_k0, b1_k0, b0_k1, b1_k1;
                mx_transpose_4x4_u32(w2[0], w2[1], w2[2], w2[3], tg, b0_k0, b1_k0, b0_k1, b1_k1);
                const float sc0 = __shfl_sync(0xffffffffu, sc_c, (tg * 2) * 4 + kb4);
                const float sc1 = __shfl_sync(0xffffffffu, sc_c, (tg * 2 + 1) * 4 + kb4);
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
                    const int a_r  = mt * 16 + (lane & 15);
                    const int a_c0 = (lane >> 4) * 16;
                    const int a_c1 = 32 + a_c0;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    unsigned a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_addr(&sm.k.sA[buf][ks][kb4][a_r][mx_swiz16(a_r, a_c0)]));
                    mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k0, b1_k0);
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_addr(&sm.k.sA[buf][ks][kb4][a_r][mx_swiz16(a_r, a_c1)]));
                    mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k1, b1_k1);
                    acc[mt][0] = fmaf(d0, sc0, acc[mt][0]);
                    acc[mt][1] = fmaf(d1, sc1, acc[mt][1]);
                    acc[mt][2] = fmaf(d2, sc0, acc[mt][2]);
                    acc[mt][3] = fmaf(d3, sc1, acc[mt][3]);
                }
            }
        }
        if (has_nx) {
            lo_c  = lo_n;
            hi4_c = hi4_n;
            sc4_c = sc4_n;
            __syncthreads();
            buf ^= 1;
        }
    }

    const std::int32_t n0 = n_base + tg * 2;
    const std::int32_t n1 = n0 + 1;
    const float rsc0      = (n0 < w.n) ? __ldg(w.row_scales + n0) : 0.0f;
    const float rsc1      = (n1 < w.n) ? __ldg(w.row_scales + n1) : 0.0f;
    if constexpr (KSplit == 1) {
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            const int m0 = mt * 16 + gid;
            const int m1 = m0 + 8;
            if (m0 < live_tokens) {
                store_pair_epilogue(output, n0, n1, m0, acc[mt][0] * rsc0, acc[mt][1] * rsc1, w.n);
            }
            if (m1 < live_tokens) {
                store_pair_epilogue(output, n0, n1, m1, acc[mt][2] * rsc0, acc[mt][3] * rsc1, w.n);
            }
        }
    } else {
        __syncthreads();
        if (ks > 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                sm.red[rw][ks - 1][mt][gid][tg * 2]         = acc[mt][0];
                sm.red[rw][ks - 1][mt][gid][tg * 2 + 1]     = acc[mt][1];
                sm.red[rw][ks - 1][mt][gid + 8][tg * 2]     = acc[mt][2];
                sm.red[rw][ks - 1][mt][gid + 8][tg * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (ks == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m0 = mt * 16 + gid;
                const int m1 = m0 + 8;
                float v0 = acc[mt][0], v1 = acc[mt][1], v2 = acc[mt][2], v3 = acc[mt][3];
#pragma unroll
                for (int k = 0; k < KSplit - 1; ++k) {
                    v0 += sm.red[rw][k][mt][gid][tg * 2];
                    v1 += sm.red[rw][k][mt][gid][tg * 2 + 1];
                    v2 += sm.red[rw][k][mt][gid + 8][tg * 2];
                    v3 += sm.red[rw][k][mt][gid + 8][tg * 2 + 1];
                }
                if (m0 < live_tokens) {
                    store_pair_epilogue(output, n0, n1, m0, v0 * rsc0, v1 * rsc1, w.n);
                }
                if (m1 < live_tokens) {
                    store_pair_epilogue(output, n0, n1, m1, v2 * rsc0, v3 * rsc1, w.n);
                }
            }
        }
    }
}

template <class Output>
void dispatch_q5_aligned8x16_chunk(const __nv_bfloat16* x, std::int32_t tokens,
                                   const Q5Aligned8x16Weight& w, const Output& output,
                                   cudaStream_t stream) {
    if (tokens <= 3) {
        constexpr int kRW = 2;
        constexpr int kKS = 3;
        const dim3 grid(div_up(w.n, kRW * 8));
        const dim3 block(kRW * kKS * 32);
        if (tokens == 1) {
            CUDA_CHECK(pdl_launch(q5_gemv_aligned8x16_kernel<1, kRW, kKS, Output>, grid, block, 0,
                                  stream, x, w, output));
        } else if (tokens == 2) {
            CUDA_CHECK(pdl_launch(q5_gemv_aligned8x16_kernel<2, kRW, kKS, Output>, grid, block, 0,
                                  stream, x, w, output));
        } else {
            CUDA_CHECK(pdl_launch(q5_gemv_aligned8x16_kernel<3, kRW, kKS, Output>, grid, block, 0,
                                  stream, x, w, output));
        }
        return;
    }
    if (tokens == 4) {
        constexpr int kRW = 2;
        constexpr int kKS = 3;
        const dim3 grid(div_up(w.n, kRW * 8));
        const dim3 block(kRW * kKS * 32);
        CUDA_CHECK(pdl_launch(q5_mma_aligned8x16_kernel<1, kRW, kKS, Output>, grid, block, 0, stream,
                              x, w, tokens, output));
        return;
    }
    if (tokens <= 16) {
        constexpr int kRW = 4;
        constexpr int kKS = 3;
        const dim3 grid(div_up(w.n, kRW * 8));
        const dim3 block(kRW * kKS * 32);
        CUDA_CHECK(pdl_launch(q5_mma_aligned8x16_kernel<1, kRW, kKS, Output>, grid, block, 0, stream,
                              x, w, tokens, output));
    } else {
        constexpr int kRW = 4;
        constexpr int kKS = 2;
        const dim3 grid(div_up(w.n, kRW * 8));
        const dim3 block(kRW * kKS * 32);
        CUDA_CHECK(pdl_launch(q5_mma_aligned8x16_kernel<2, kRW, kKS, Output>, grid, block, 0, stream,
                              x, w, tokens, output));
    }
}

template <LinearEpilogue Kind>
void launch_q5_aligned8x16_epilogue(const __nv_bfloat16* x, std::int32_t tokens,
                                    const Q5Aligned8x16Weight& w,
                                    const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    using Traits = detail::EpilogueTraits<Kind>;
    for (std::int32_t off = 0; off < tokens; off += 32) {
        const std::int32_t chunk = std::min<std::int32_t>(32, tokens - off);
        LinearEpilogueParams sub = epilogue;
        if (sub.out != nullptr && off > 0) {
            if constexpr (Kind == LinearEpilogue::StoreF32) {
                sub.out = static_cast<float*>(sub.out) + static_cast<std::int64_t>(off) * w.n;
            } else {
                sub.out =
                    static_cast<__nv_bfloat16*>(sub.out) + static_cast<std::int64_t>(off) * w.n;
            }
        }
        const auto output = Traits::make(sub, w.n);
        dispatch_q5_aligned8x16_chunk(x + static_cast<std::int64_t>(off) * w.k, chunk, w, output,
                                      stream);
    }
}

// =============================================================================
// PART 2: Q6Split V3 Screened lm_head (`07_lm_head`, unified `hi3_sb8x16`)
// =============================================================================

constexpr float kQ6ScreenPrunedLogit = -1e30f;
constexpr int kQ6ScreenHistBins      = 2048;
constexpr int kQ6ScreenHist1Bins     = 8192;

__device__ __forceinline__ void st_cs_f4(float4* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

struct Q6ScreenV3Meta {
    std::uint32_t screen_mask;
    std::uint32_t exact_mask;
    std::uint32_t cand_count;
    std::uint32_t reserved;
    std::uint32_t b1[32];
    std::uint32_t need1[32];
    std::uint32_t above1[32];
    std::uint32_t refine_b1[32];
};
static_assert(sizeof(Q6ScreenV3Meta) <= 768);

struct Q6ScreenV3Workspace {
    Q6ScreenV3Meta* meta;
    std::uint32_t* hist1;
    std::uint32_t* hist2;
    std::int32_t* cand_rows;
    std::uint32_t* cand_mask;
};

inline Q6ScreenV3Workspace bind_q6_screen_v3_ws(void* workspace, std::int32_t n,
                                                std::int32_t tokens) noexcept {
    auto* base                = static_cast<std::uint8_t*>(workspace);
    const std::size_t meta_sz = align256(sizeof(Q6ScreenV3Meta));
    const std::size_t hist_sz =
        align256(static_cast<std::size_t>(tokens) * kQ6ScreenHistBins * sizeof(std::uint32_t));
    const std::size_t cand_sz = align256(static_cast<std::size_t>(n) * sizeof(std::int32_t));
    Q6ScreenV3Workspace sw{};
    sw.meta      = reinterpret_cast<Q6ScreenV3Meta*>(base);
    sw.hist1     = reinterpret_cast<std::uint32_t*>(base + meta_sz);
    sw.hist2     = reinterpret_cast<std::uint32_t*>(base + meta_sz + hist_sz);
    sw.cand_rows = reinterpret_cast<std::int32_t*>(base + meta_sz + 2u * hist_sz);
    sw.cand_mask = reinterpret_cast<std::uint32_t*>(base + meta_sz + 2u * hist_sz + cand_sz);
    return sw;
}

__device__ __forceinline__ std::uint32_t q6_screen_ord_f32(float v) {
    std::uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) bits = __float_as_uint(kQ6ScreenPrunedLogit);
    if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void decode_hi3_4x_bf16x2(std::uint32_t lo2_g, std::uint32_t b2_g,
                                                     std::uint32_t (&w2)[4]) {
    constexpr std::uint32_t kBias = 0x43004300u;
    constexpr std::uint32_t kSub  = 0x43314331u;
    w2[0] = bf16x2_sub((((lo2_g << 4) & 0x00300030u) | kBias) | ((b2_g << 6) & 0x00400040u), kSub);
    w2[1] = bf16x2_sub((((lo2_g << 2) & 0x00300030u) | kBias) | ((b2_g << 5) & 0x00400040u), kSub);
    w2[2] = bf16x2_sub(((lo2_g & 0x00300030u) | kBias) | ((b2_g << 4) & 0x00400040u), kSub);
    w2[3] = bf16x2_sub((((lo2_g >> 2) & 0x00300030u) | kBias) | ((b2_g << 3) & 0x00400040u), kSub);
}

template <int NBins>
__device__ __forceinline__ void q6_v3_hist_find_bin_1024(
    const std::uint32_t* __restrict__ hist, std::uint32_t target, std::uint32_t& out_bin,
    std::uint32_t& out_above, std::uint32_t& out_cnt) {
    static_assert(NBins % 1024 == 0);
    constexpr int kPerThr = NBins / 1024;
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;

    std::uint32_t c[kPerThr];
    std::uint32_t lsum = 0u;
#pragma unroll
    for (int j = 0; j < kPerThr; ++j) {
        c[j] = hist[(NBins - 1) - (tid * kPerThr + j)];
        lsum += c[j];
    }

    std::uint32_t w_incl = lsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const std::uint32_t up = __shfl_up_sync(0xffffffffu, w_incl, off);
        if (lane >= off) w_incl += up;
    }

    __shared__ std::uint32_t s_warp[32];
    __shared__ std::uint32_t s_res[3];
    if (lane == 31) s_warp[warp] = w_incl;
    if (tid == 0) {
        s_res[0] = 0u;
        s_res[1] = 0u;
        s_res[2] = 0u;
    }
    __syncthreads();

    if (warp == 0) {
        const std::uint32_t v = s_warp[lane];
        std::uint32_t incl    = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const std::uint32_t up = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += up;
        }
        s_warp[lane] = incl - v;
    }
    __syncthreads();

    std::uint32_t running = s_warp[warp] + (w_incl - lsum);
#pragma unroll
    for (int j = 0; j < kPerThr; ++j) {
        const std::uint32_t next = running + c[j];
        if (running < target && next >= target) {
            s_res[0] = static_cast<std::uint32_t>((NBins - 1) - (tid * kPerThr + j));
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

template <int kThreads, bool HasTiles>
__device__ __forceinline__ void q6_v3_resolve_masks(
    int tid, std::int32_t n, std::int32_t live_tokens, const HeadTiles* tiles,
    const std::int32_t* force_exact_dev, const std::uint32_t* exact_row_mask_dev,
    Q6ScreenV3Meta* meta, std::uint32_t& screen_mask_out, std::uint32_t& exact_mask_out) {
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
            if (tiles_coh->force_exact != 0) exact_mask = all_mask;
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
    if (!all_tiles_active && exact_mask == 0u) exact_mask = all_mask;
    const std::uint32_t screen_mask = all_mask & ~exact_mask;

    if (blockIdx.x == 0 && tid == 0) {
        meta->screen_mask = screen_mask;
        meta->exact_mask  = exact_mask;
        meta->cand_count  = 0u;
#pragma unroll
        for (int t = 0; t < 32; ++t) meta->refine_b1[t] = 0u;
    }
    screen_mask_out = screen_mask;
    exact_mask_out  = exact_mask;
}

// 2A. Stage 1 FP32 GEMV on unified `hi3_sb8x16` (T=1..4, 4 LDGs/tile, 8x x-reuse, 2 shuffles).
template <int Tokens, int RowWarps, int KSplit, bool HasTiles>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void q6_v3_s1_gemv_sb8x16_kernel(
    const __nv_bfloat16* __restrict__ x, Q6SplitPackedV3Weight w, float* __restrict__ logits,
    const HeadTiles* tiles, const std::int32_t* force_exact_dev,
    const std::uint32_t* exact_row_mask_dev, Q6ScreenV3Meta* meta) {
    constexpr int kThreads = RowWarps * KSplit * 32;
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int rw           = warp / KSplit;
    const int ks           = warp % KSplit;
    const int r8           = lane >> 2;
    const int kb4          = lane & 3;
    const int n8           = static_cast<int>(blockIdx.x) * RowWarps + rw;
    const int row          = n8 * 8 + r8;
    const int k16_tot      = w.base.k >> 9;

    pdl_trigger();

    auto ld_t = [&](int k16, uint4& l01, uint4& l23, uint4& b03, std::uint32_t& s03) {
        const std::uint8_t* p =
            w.hi3_sb8x16 + (static_cast<std::int64_t>(n8) * k16_tot + k16) * 1664;
        l01 = ld_nc256_u4(p + lane * 16);
        l23 = ld_nc256_u4(p + 512 + lane * 16);
        b03 = ld_nc256_u4(p + 1024 + lane * 16);
        s03 = ld_nc256_u32(p + 1536 + lane * 4);
    };

    uint4 l01_c        = make_uint4(0u, 0u, 0u, 0u);
    uint4 l23_c        = make_uint4(0u, 0u, 0u, 0u);
    uint4 b03_c        = make_uint4(0u, 0u, 0u, 0u);
    std::uint32_t s03_c = 0u;
    if (row < w.base.n && ks < k16_tot) ld_t(ks, l01_c, l23_c, b03_c, s03_c);

    pdl_wait();
    x = pdl_coherent(x);

    std::uint32_t screen_mask = 0u, exact_mask = 0u;
    q6_v3_resolve_masks<kThreads, HasTiles>(tid, w.base.n, Tokens, tiles, force_exact_dev,
                                            exact_row_mask_dev, meta, screen_mask, exact_mask);
    if (screen_mask == 0u || static_cast<int>(blockIdx.x) * RowWarps * 8 >= w.base.n) return;

    float acc[Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t] = 0.0f;

    for (int k16 = ks; k16 < k16_tot; k16 += KSplit) {
        uint4 l01_n, l23_n, b03_n;
        std::uint32_t s03_n;
        const bool hn = (k16 + KSplit < k16_tot);
        if (row < w.base.n && hn) ld_t(k16 + KSplit, l01_n, l23_n, b03_n, s03_n);

        if (row < w.base.n) {
            const uint2 los[4]         = {{l01_c.x, l01_c.y},
                                          {l01_c.z, l01_c.w},
                                          {l23_c.x, l23_c.y},
                                          {l23_c.z, l23_c.w}};
            const std::uint32_t b2s[4] = {b03_c.x, b03_c.y, b03_c.z, b03_c.w};
            const float2 s01           = e4m3x2_to_f32x2(static_cast<std::uint16_t>(s03_c & 0xFFFFu));
            const float2 s23           = e4m3x2_to_f32x2(static_cast<std::uint16_t>(s03_c >> 16));
            const float scs[4]         = {s01.x * 0.5f, s01.y * 0.5f, s23.x * 0.5f, s23.y * 0.5f};
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int kb = k16 * 16 + sub * 4 + kb4;
                float dot[Tokens];
#pragma unroll
                for (int t = 0; t < Tokens; ++t) dot[t] = 0.0f;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const std::uint32_t lw = ((g < 2 ? los[sub].x : los[sub].y) >> ((g & 1) * 8));
                    const std::uint32_t bw = b2s[sub] >> (g * 4);
                    std::uint32_t w2[4];
                    decode_hi3_4x_bf16x2(lw, bw, w2);
                    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(w2);
                    float2 wf[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wb[j]);
#pragma unroll
                    for (int t = 0; t < Tokens; ++t) {
                        if ((screen_mask >> t) & 1u) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(
                                x + static_cast<std::int64_t>(t) * w.base.k + kb * 32 + g * 8);
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float2 xf = __bfloat1622float2(x2[j]);
                                dot[t] = fmaf(xf.x, wf[j].x, fmaf(xf.y, wf[j].y, dot[t]));
                            }
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if ((screen_mask >> t) & 1u) acc[t] = fmaf(dot[t], scs[sub], acc[t]);
                }
            }
        }
        if (hn) {
            l01_c = l01_n;
            l23_c = l23_n;
            b03_c = b03_n;
            s03_c = s03_n;
        }
    }

#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 2);
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 1);
    }
    if constexpr (KSplit == 1) {
        if (kb4 == 0 && row < w.base.n) {
            const float rsc = __ldg(w.base.row_scales + row);
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if ((screen_mask >> t) & 1u) {
                    logits[static_cast<std::int64_t>(t) * w.base.n + row] = acc[t] * rsc;
                }
            }
        }
    } else {
        __shared__ float smem[RowWarps][KSplit][8][Tokens];
        if (kb4 == 0) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) smem[rw][ks][r8][t] = acc[t];
        }
        __syncthreads();
        if (ks == 0 && lane < 8) {
            const int ro = n8 * 8 + lane;
            if (ro < w.base.n) {
                const float rsc = __ldg(w.base.row_scales + ro);
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if ((screen_mask >> t) & 1u) {
                        float tot = smem[rw][0][lane][t];
#pragma unroll
                        for (int k = 1; k < KSplit; ++k) tot += smem[rw][k][lane][t];
                        logits[static_cast<std::int64_t>(t) * w.base.n + ro] = tot * rsc;
                    }
                }
            }
        }
    }
}

// 2B. Stage 1 Small-SMEM BF16-MMA on unified `hi3_sb8x16` (T=5..32, 0 spills, 220+ GB/s).
template <int MTiles, int RowWarps, int KSplit, bool HasTiles>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void q6_v3_s1_mma_sb8x16_kernel(
    const __nv_bfloat16* __restrict__ x, Q6SplitPackedV3Weight w, std::int32_t live_tokens,
    float* __restrict__ logits, const HeadTiles* tiles, const std::int32_t* force_exact_dev,
    const std::uint32_t* exact_row_mask_dev, Q6ScreenV3Meta* meta) {
    constexpr int kThreads = RowWarps * KSplit * 32;
    constexpr int kBM      = MTiles * 16;
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int rw           = warp / KSplit;
    const int ks           = warp % KSplit;
    const int tid_ks       = rw * 32 + lane;
    const int gid          = lane >> 2;
    const int tg           = lane & 3;
    const int n8           = static_cast<int>(blockIdx.x) * RowWarps + rw;
    const int n_base       = n8 * 8;
    const int k16_tot      = w.base.k >> 9;
    const int k4_tot       = w.base.k >> 7;
    const int num_k16      = (k16_tot + KSplit - 1) / KSplit;
    const int tot_subs     = num_k16 * 4;

    pdl_trigger();

    auto base_p = [&](int k16) {
        return w.hi3_sb8x16 + (static_cast<std::int64_t>(n8) * k16_tot + k16) * 1664;
    };

    uint4 lo01_c        = make_uint4(0u, 0u, 0u, 0u);
    uint4 lo23_c        = make_uint4(0u, 0u, 0u, 0u);
    uint4 b2_c          = make_uint4(0u, 0u, 0u, 0u);
    std::uint32_t sc_c  = 0u;
    if (n_base < w.base.n && ks < k16_tot) {
        const std::uint8_t* p = base_p(ks);
        lo01_c                = ld_nc256_u4(p + lane * 16);
        b2_c                  = ld_nc256_u4(p + 1024 + lane * 16);
        sc_c                  = ld_nc256_u32(p + 1536 + lane * 4);
    }

    pdl_wait();
    x = pdl_coherent(x);

    std::uint32_t screen_mask = 0u, exact_mask = 0u;
    q6_v3_resolve_masks<kThreads, HasTiles>(tid, w.base.n, live_tokens, tiles, force_exact_dev,
                                            exact_row_mask_dev, meta, screen_mask, exact_mask);
    if (screen_mask == 0u || static_cast<int>(blockIdx.x) * RowWarps * 8 >= w.base.n) return;

    union Sm {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][4][kBM][64];
        } k;
        float red[RowWarps][KSplit > 1 ? KSplit - 1 : 1][MTiles][16][8];
    };
    static_assert(sizeof(Sm) <= 49152, "q6_v3_s1_mma_sb8x16 static SMEM exceeds 48 KiB");
    __shared__ Sm sm;

    auto ld_sa = [&](int buf, int k4) {
        const bool ok = (k4 < k4_tot);
#pragma unroll
        for (int i = tid_ks; i < kBM * 16; i += RowWarps * 32) {
            const int r   = i >> 4;
            const int s4  = (i >> 2) & 3;
            const int c4  = i & 3;
            const uint4 v = (ok && r < live_tokens && ((screen_mask >> r) & 1u))
                                ? *reinterpret_cast<const uint4*>(
                                      x + static_cast<std::int64_t>(r) * w.base.k + k4 * 128 +
                                      s4 * 32 + c4 * 8)
                                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.k.sA[buf][ks][s4][r][mx_swiz16(r, c4 * 16)]) = v;
        }
    };

    ld_sa(0, ks * 4);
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
    for (int s_idx = 0; s_idx < tot_subs; ++s_idx) {
        const int it16     = s_idx >> 2;
        const int sub      = s_idx & 3;
        const int k16      = it16 * KSplit + ks;
        const bool valid_k = (n_base < w.base.n && k16 < k16_tot);
        const bool has_nx  = (s_idx + 1 < tot_subs);

        uint4 lo01_n       = lo01_c;
        uint4 lo23_n       = lo23_c;
        uint4 b2_n         = b2_c;
        std::uint32_t sc_n = sc_c;
        if (has_nx) {
            const int n_k16 = ((s_idx + 1) >> 2) * KSplit + ks;
            const int n_sub = (s_idx + 1) & 3;
            if (n_base < w.base.n && n_k16 < k16_tot) {
                const std::uint8_t* np = base_p(n_k16);
                if (n_sub == 0) {
                    lo01_n = ld_nc256_u4(np + lane * 16);
                    b2_n   = ld_nc256_u4(np + 1024 + lane * 16);
                    sc_n   = ld_nc256_u32(np + 1536 + lane * 4);
                } else if (n_sub == 2) {
                    lo23_n = ld_nc256_u4(np + 512 + lane * 16);
                }
            }
            ld_sa(buf ^ 1, n_k16 * 4 + n_sub);
        }

        if (valid_k) {
            const uint2 lo_s = (sub == 0)   ? make_uint2(lo01_c.x, lo01_c.y)
                               : (sub == 1) ? make_uint2(lo01_c.z, lo01_c.w)
                               : (sub == 2) ? make_uint2(lo23_c.x, lo23_c.y)
                                            : make_uint2(lo23_c.z, lo23_c.w);
            const std::uint32_t b2_s =
                (sub == 0) ? b2_c.x : (sub == 1) ? b2_c.y : (sub == 2) ? b2_c.z : b2_c.w;
            const float sc_s =
                e4m3_to_f32(static_cast<std::uint8_t>((sc_c >> (sub * 8)) & 0xFFu)) * 0.5f;

#pragma unroll
            for (int kb4 = 0; kb4 < 4; ++kb4) {
                const int src          = gid * 4 + kb4;
                const std::uint32_t lx = __shfl_sync(0xffffffffu, lo_s.x, src);
                const std::uint32_t ly = __shfl_sync(0xffffffffu, lo_s.y, src);
                const std::uint32_t bw = __shfl_sync(0xffffffffu, b2_s, src) >> (tg * 4);
                const std::uint32_t lw = ((tg < 2) ? lx : ly) >> ((tg & 1) * 8);
                std::uint32_t w2[4];
                decode_hi3_4x_bf16x2(lw, bw, w2);
                std::uint32_t b0_k0, b1_k0, b0_k1, b1_k1;
                mx_transpose_4x4_u32(w2[0], w2[1], w2[2], w2[3], tg, b0_k0, b1_k0, b0_k1, b1_k1);
                const float sc0 = __shfl_sync(0xffffffffu, sc_s, (tg * 2) * 4 + kb4);
                const float sc1 = __shfl_sync(0xffffffffu, sc_s, (tg * 2 + 1) * 4 + kb4);
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
                    const int a_r  = mt * 16 + (lane & 15);
                    const int a_c0 = (lane >> 4) * 16;
                    const int a_c1 = 32 + a_c0;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    unsigned a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_addr(&sm.k.sA[buf][ks][kb4][a_r][mx_swiz16(a_r, a_c0)]));
                    mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k0, b1_k0);
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_addr(&sm.k.sA[buf][ks][kb4][a_r][mx_swiz16(a_r, a_c1)]));
                    mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k1, b1_k1);
                    acc[mt][0] = fmaf(d0, sc0, acc[mt][0]);
                    acc[mt][1] = fmaf(d1, sc1, acc[mt][1]);
                    acc[mt][2] = fmaf(d2, sc0, acc[mt][2]);
                    acc[mt][3] = fmaf(d3, sc1, acc[mt][3]);
                }
            }
        }
        if (has_nx) {
            lo01_c = lo01_n;
            lo23_c = lo23_n;
            b2_c   = b2_n;
            sc_c   = sc_n;
            __syncthreads();
            buf ^= 1;
        }
    }

    const std::int32_t n0 = n_base + tg * 2;
    const std::int32_t n1 = n0 + 1;
    const float r0        = (n0 < w.base.n) ? __ldg(w.base.row_scales + n0) : 0.0f;
    const float r1        = (n1 < w.base.n) ? __ldg(w.base.row_scales + n1) : 0.0f;
    if constexpr (KSplit == 1) {
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            const int m0 = mt * 16 + gid;
            const int m1 = m0 + 8;
            if (m0 < live_tokens && ((screen_mask >> m0) & 1u) && n1 < w.base.n) {
                *reinterpret_cast<float2*>(
                    logits + static_cast<std::int64_t>(m0) * w.base.n + n0) =
                    make_float2(acc[mt][0] * r0, acc[mt][1] * r1);
            }
            if (m1 < live_tokens && ((screen_mask >> m1) & 1u) && n1 < w.base.n) {
                *reinterpret_cast<float2*>(
                    logits + static_cast<std::int64_t>(m1) * w.base.n + n0) =
                    make_float2(acc[mt][2] * r0, acc[mt][3] * r1);
            }
        }
    } else {
        __syncthreads();
        if (ks > 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                sm.red[rw][ks - 1][mt][gid][tg * 2]         = acc[mt][0];
                sm.red[rw][ks - 1][mt][gid][tg * 2 + 1]     = acc[mt][1];
                sm.red[rw][ks - 1][mt][gid + 8][tg * 2]     = acc[mt][2];
                sm.red[rw][ks - 1][mt][gid + 8][tg * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (ks == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m0 = mt * 16 + gid;
                const int m1 = m0 + 8;
                float v0 = acc[mt][0], v1 = acc[mt][1], v2 = acc[mt][2], v3 = acc[mt][3];
#pragma unroll
                for (int k = 0; k < KSplit - 1; ++k) {
                    v0 += sm.red[rw][k][mt][gid][tg * 2];
                    v1 += sm.red[rw][k][mt][gid][tg * 2 + 1];
                    v2 += sm.red[rw][k][mt][gid + 8][tg * 2];
                    v3 += sm.red[rw][k][mt][gid + 8][tg * 2 + 1];
                }
                if (m0 < live_tokens && ((screen_mask >> m0) & 1u) && n1 < w.base.n) {
                    *reinterpret_cast<float2*>(
                        logits + static_cast<std::int64_t>(m0) * w.base.n + n0) =
                        make_float2(v0 * r0, v1 * r1);
                }
                if (m1 < live_tokens && ((screen_mask >> m1) & 1u) && n1 < w.base.n) {
                    *reinterpret_cast<float2*>(
                        logits + static_cast<std::int64_t>(m1) * w.base.n + n0) =
                        make_float2(v2 * r0, v3 * r1);
                }
            }
        }
    }
}

// 2C. Single-pass 13-bit (8192-bin = 32 KiB SMEM, 1024-thread) fused histogram with exact 11-bit
//     Pass-2 tie-plateau fallback (24-bit threshold ord >> 8), plus batched-flush select_emit.
__global__ __launch_bounds__(1024) void q6_v3_hist12_fused_kernel(
    const float* logits, std::int32_t n, std::int32_t k_cand, Q6ScreenV3Meta* meta) {
    pdl_trigger();
    pdl_wait();
    Q6ScreenV3Meta* meta_c = pdl_coherent(meta);
    const int t            = static_cast<int>(blockIdx.x);
    if (((meta_c->screen_mask >> t) & 1u) == 0u) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int n4     = n >> 2;
    const float4* p4 =
        reinterpret_cast<const float4*>(pdl_coherent(logits) + static_cast<std::int64_t>(t) * n);

    __shared__ alignas(16) std::uint32_t sh[kQ6ScreenHist1Bins];
    uint4* sh4 = reinterpret_cast<uint4*>(sh);
    sh4[tid]        = make_uint4(0u, 0u, 0u, 0u);
    sh4[tid + 1024] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    for (int i = tid; i < n4; i += 1024) {
        const float4 v = p4[i];
        atomicAdd(&sh[q6_screen_ord_f32(v.x) >> 19], 1u);
        atomicAdd(&sh[q6_screen_ord_f32(v.y) >> 19], 1u);
        atomicAdd(&sh[q6_screen_ord_f32(v.z) >> 19], 1u);
        atomicAdd(&sh[q6_screen_ord_f32(v.w) >> 19], 1u);
    }
    __syncthreads();

    std::uint32_t b1 = 0u, a1 = 0u, c1 = 0u;
    q6_v3_hist_find_bin_1024<kQ6ScreenHist1Bins>(sh, static_cast<std::uint32_t>(k_cand), b1, a1, c1);
    const std::uint32_t need1 = static_cast<std::uint32_t>(k_cand) - a1;
    if (c1 <= need1 + 256u) {
        if (tid == 0) {
            meta_c->b1[t]        = b1 << 11;
            meta_c->need1[t]     = 0xFFFFFFFFu;
            meta_c->above1[t]    = 1u;
            meta_c->refine_b1[t] = 0u;
        }
        return;
    }

    if (tid < (kQ6ScreenHistBins >> 2)) sh4[tid] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    for (int i = tid; i < n4; i += 1024) {
        const float4 v         = p4[i];
        const std::uint32_t o0 = q6_screen_ord_f32(v.x);
        const std::uint32_t o1 = q6_screen_ord_f32(v.y);
        const std::uint32_t o2 = q6_screen_ord_f32(v.z);
        const std::uint32_t o3 = q6_screen_ord_f32(v.w);
        if ((o0 >> 19) == b1) atomicAdd(&sh[(o0 >> 8) & 2047u], 1u);
        if ((o1 >> 19) == b1) atomicAdd(&sh[(o1 >> 8) & 2047u], 1u);
        if ((o2 >> 19) == b1) atomicAdd(&sh[(o2 >> 8) & 2047u], 1u);
        if ((o3 >> 19) == b1) atomicAdd(&sh[(o3 >> 8) & 2047u], 1u);
    }
    __syncthreads();

    std::uint32_t b2 = 0u, a2 = 0u, c2 = 0u;
    q6_v3_hist_find_bin_1024<kQ6ScreenHistBins>(sh, need1, b2, a2, c2);
    if (tid == 0) {
        const std::uint32_t need2 = need1 - a2;
        meta_c->b1[t]             = (b1 << 11) | b2;
        meta_c->need1[t]          = need2;
        meta_c->above1[t]         = (c2 <= need2 + 256u) ? 1u : 0u;
        meta_c->refine_b1[t]      = 1u;
    }
}

__global__ __launch_bounds__(256) void q6_v3_select_emit_kernel(
    float* logits, std::int32_t n, std::int32_t tokens, Q6ScreenV3Meta* meta,
    std::int32_t* crows, std::uint32_t* cmask) {
    pdl_trigger();
    pdl_wait();
    Q6ScreenV3Meta* meta_c          = pdl_coherent(meta);
    const std::uint32_t screen_mask = meta_c->screen_mask;
    if (screen_mask == 0u) return;

    float* logits_c = pdl_coherent(logits);
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    __shared__ std::uint32_t sth[32];
    __shared__ std::uint32_t sneed2[32];
    __shared__ std::uint32_t stake_all[32];
    __shared__ int s_toks[32];
    __shared__ int s_n_active;
    if (tid < tokens) {
        sth[tid]       = meta_c->b1[tid];
        sneed2[tid]    = meta_c->need1[tid];
        stake_all[tid] = meta_c->above1[tid];
    }
    if (tid == 0) {
        int na           = 0;
        std::uint32_t sm = screen_mask;
        while (sm != 0u) {
            s_toks[na++] = __ffs(sm) - 1;
            sm &= (sm - 1u);
        }
        s_n_active = na;
    }
    __syncthreads();

    const int n_active = s_n_active;
    bool any_tie_limit = false;
    for (int a = 0; a < n_active; ++a) {
        if (stake_all[s_toks[a]] == 0u) any_tie_limit = true;
    }

    if (!any_tie_limit) {
        constexpr int kBufCap = 2048;
        __shared__ std::int32_t s_rows[kBufCap];
        __shared__ std::uint32_t s_mask[kBufCap];
        __shared__ std::uint32_t s_local_cnt;
        __shared__ std::uint32_t s_global_base;
        if (tid == 0) s_local_cnt = 0u;
        __syncthreads();

        auto flush_buf = [&]() {
            const std::uint32_t cnt = s_local_cnt;
            if (cnt == 0u) return;
            if (tid == 0) s_global_base = atomicAdd(&meta_c->cand_count, cnt);
            __syncthreads();
            const std::uint32_t gb = s_global_base;
            for (std::uint32_t idx = tid; idx < cnt; idx += 256) {
                crows[gb + idx] = s_rows[idx];
                cmask[gb + idx] = s_mask[idx];
            }
            __syncthreads();
            if (tid == 0) s_local_cnt = 0u;
            __syncthreads();
        };

        const int w_off    = (static_cast<int>(blockIdx.x) + warp) % n_active;
        const int n4       = n >> 2;
        const int step_tot = static_cast<int>(gridDim.x) * 256;
        for (int base = static_cast<int>(blockIdx.x) * 256; base < n4; base += step_tot) {
            const int i = base + tid;
            std::uint32_t tm0 = 0u, tm1 = 0u, tm2 = 0u, tm3 = 0u;
            if (i < n4) {
                for (int a = 0; a < n_active; ++a) {
                    int idx = a + w_off;
                    if (idx >= n_active) idx -= n_active;
                    const int t = s_toks[idx];
                    float4* lp4 = reinterpret_cast<float4*>(
                        logits_c + static_cast<std::int64_t>(t) * n) + i;
                    float4 v               = *lp4;
                    const std::uint32_t th = sth[t];
                    const bool k0          = (q6_screen_ord_f32(v.x) >> 8) >= th;
                    const bool k1          = (q6_screen_ord_f32(v.y) >> 8) >= th;
                    const bool k2          = (q6_screen_ord_f32(v.z) >> 8) >= th;
                    const bool k3          = (q6_screen_ord_f32(v.w) >> 8) >= th;
                    if (k0) tm0 |= (1u << t); else v.x = kQ6ScreenPrunedLogit;
                    if (k1) tm1 |= (1u << t); else v.y = kQ6ScreenPrunedLogit;
                    if (k2) tm2 |= (1u << t); else v.z = kQ6ScreenPrunedLogit;
                    if (k3) tm3 |= (1u << t); else v.w = kQ6ScreenPrunedLogit;
                    if (!(k0 && k1 && k2 && k3)) st_cs_f4(lp4, v);
                }
            }
            const std::uint32_t tms[4] = {tm0, tm1, tm2, tm3};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool keep     = (tms[j] != 0u);
                const unsigned mask = __ballot_sync(0xffffffffu, keep);
                if (mask != 0u) {
                    std::uint32_t ob = 0u;
                    if (lane == 0) {
                        ob = atomicAdd(&s_local_cnt, static_cast<std::uint32_t>(__popc(mask)));
                    }
                    ob = __shfl_sync(0xffffffffu, ob, 0);
                    if (keep) {
                        const std::uint32_t off =
                            static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                        s_rows[ob + off] = i * 4 + j;
                        s_mask[ob + off] = tms[j];
                    }
                }
            }
            __syncthreads();
            if (s_local_cnt >= 1024u) flush_buf();
        }
        flush_buf();
        return;
    }

    // Exact ascending row-ID deterministic tie-break fallback for flat-logit plateaus.
    if (blockIdx.x != 0) return;
    __shared__ std::uint32_t s_taken[32];
    __shared__ std::uint32_t s_warp_cnt[8];
    if (tid < 32) s_taken[tid] = 0u;
    __syncthreads();

    const int n_aligned = (n + 31) & ~31;
    for (int base = 0; base < n_aligned; base += 256) {
        const int r         = base + tid;
        const bool valid    = (r < n);
        std::uint32_t tmask = 0u;
        std::uint32_t sm    = screen_mask;
        while (sm != 0u) {
            const int t = __ffs(sm) - 1;
            sm &= (sm - 1u);
            float* lp               = valid ? (logits_c + static_cast<std::int64_t>(t) * n + r) : nullptr;
            const std::uint32_t k24 = valid ? (q6_screen_ord_f32(*lp) >> 8) : 0u;
            const std::uint32_t th  = sth[t];
            bool keep_t             = valid && (k24 > th);
            const bool is_tie       = valid && (k24 == th);
            if (stake_all[t] != 0u) {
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
                if (is_tie && (s_taken[t] + before_w + w_rank) < sneed2[t]) keep_t = true;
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
            std::uint32_t ob = 0u;
            if (lane == 0) {
                ob = atomicAdd(&meta_c->cand_count, static_cast<std::uint32_t>(__popc(mask)));
            }
            ob = __shfl_sync(0xffffffffu, ob, 0);
            if (keep) {
                const std::uint32_t off =
                    static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                crows[ob + off] = r;
                cmask[ob + off] = tmask;
            }
        }
    }
}

// 2D0. Stage 2 Fast Path (K == 3072, ALL T=1..32): 3-warp KS=3 zero-stack zero-spill kernel on
// contiguous `lo3_row_std` (NO .L2::256B, 1 DRAM read/row across all active tokens, next-row prefetch).
template <int MaxC>
__device__ __forceinline__ void q6_v3_stage2_ks3_chunk_dot(
    const __nv_bfloat16* x, std::int32_t k, int kb, uint2 l_c, std::uint32_t b_c, float s_c,
    const int (&toks)[MaxC], int lc, float (&out)[MaxC]) {
    float dot[MaxC];
#pragma unroll
    for (int c = 0; c < MaxC; ++c) dot[c] = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const std::uint32_t ll = ((g < 2 ? l_c.x : l_c.y) >> ((g & 1) * 16));
        const std::uint32_t lb = b_c >> (g * 8);
        float2 wf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t l0 = ((ll >> (j * 4)) & 3u) | (((lb >> (2 * j)) & 1u) << 2);
            const std::uint32_t l1 =
                ((ll >> (j * 4 + 2)) & 3u) | (((lb >> (2 * j + 1)) & 1u) << 2);
            wf[j] = make_float2(__uint_as_float(0x4B000000u | (l0 << 1)) - 8388615.0f,
                                __uint_as_float(0x4B000000u | (l1 << 1)) - 8388615.0f);
        }
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            if (c < lc) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(toks[c]) * k + kb * 32 + g * 8);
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
        if (c < lc) out[c] = warp_sum(dot[c] * s_c);
    }
}

__global__ __launch_bounds__(96) void q6_v3_stage2_ks3_row_kernel(
    const __nv_bfloat16* x, Q6SplitPackedV3Weight w, const Q6ScreenV3Meta* meta,
    const std::int32_t* crows, const std::uint32_t* cmask, float* logits) {
    pdl_trigger();
    pdl_wait();
    const std::uint32_t tot = pdl_coherent(meta)->cand_count;
    if (tot == 0u) return;

    x                            = pdl_coherent(x);
    const std::int32_t* crows_c  = pdl_coherent(crows);
    const std::uint32_t* cmask_c = pdl_coherent(cmask);

    const int tid    = static_cast<int>(threadIdx.x);
    const int ks     = tid >> 5;
    const int lane   = tid & 31;
    const int kb     = ks * 32 + lane;
    const int chunks = w.base.k >> 10;

    const std::uint32_t start_idx = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t stride    = static_cast<std::uint32_t>(gridDim.x);
    if (start_idx >= tot) return;

    __shared__ float s_red[3][4];

    auto ld_row_chunk = [&](std::int32_t row, uint2& l2, std::uint32_t& b2, float& sc) {
        const std::uint8_t* p =
            w.lo3_row_std + (static_cast<std::int64_t>(row) * chunks + ks) * 416;
        l2 = ld_nc_u2(p + lane * 8);
        b2 = ld_nc_u32(p + 256 + lane * 4);
        sc = e4m3_to_f32(ld_nc_u8(p + 384 + lane)) * 0.5f;
    };

    std::int32_t row_c = crows_c[start_idx];
    std::uint32_t tm_c = cmask_c[start_idx];
    uint2 l_c          = make_uint2(0u, 0u);
    std::uint32_t b_c  = 0u;
    float s_c          = 0.0f;
    ld_row_chunk(row_c, l_c, b_c, s_c);

    for (std::uint32_t idx = start_idx; idx < tot; idx += stride) {
        const std::uint32_t nx_idx = idx + stride;
        const bool has_nx          = (nx_idx < tot);
        const std::int32_t row_n   = has_nx ? crows_c[nx_idx] : -1;
        const std::uint32_t tm_n   = has_nx ? cmask_c[nx_idx] : 0u;
        uint2 l_n                  = make_uint2(0u, 0u);
        std::uint32_t b_n          = 0u;
        float s_n                  = 0.0f;
        if (has_nx) ld_row_chunk(row_n, l_n, b_n, s_n);

        const float rsc  = __ldg(w.base.row_scales + row_c);
        std::uint32_t tm = tm_c;
        const int nt     = __popc(tm);
        if (nt == 1) {
            const int t0 = __ffs(tm) - 1;
            int toks[1]  = {t0};
            float out[1];
            q6_v3_stage2_ks3_chunk_dot<1>(x, w.base.k, kb, l_c, b_c, s_c, toks, 1, out);
            if (lane == 0) s_red[ks][0] = out[0];
            __syncthreads();
            if (ks == 0 && lane == 0) {
                logits[static_cast<std::int64_t>(t0) * w.base.n + row_c] +=
                    (s_red[0][0] + s_red[1][0] + s_red[2][0]) * rsc;
            }
        } else if (nt == 2) {
            const int t0 = __ffs(tm) - 1;
            tm &= (tm - 1u);
            const int t1 = __ffs(tm) - 1;
            int toks[2]  = {t0, t1};
            float out[2];
            q6_v3_stage2_ks3_chunk_dot<2>(x, w.base.k, kb, l_c, b_c, s_c, toks, 2, out);
            if (lane == 0) {
                s_red[ks][0] = out[0];
                s_red[ks][1] = out[1];
            }
            __syncthreads();
            if (ks == 0 && lane < 2) {
                const int tk = (lane == 0) ? t0 : t1;
                logits[static_cast<std::int64_t>(tk) * w.base.n + row_c] +=
                    (s_red[0][lane] + s_red[1][lane] + s_red[2][lane]) * rsc;
            }
        } else {
            while (tm != 0u) {
                int t0 = 0, t1 = 0, t2 = 0, t3 = 0, lc = 0;
                if (tm != 0u) { t0 = __ffs(tm) - 1; tm &= (tm - 1u); ++lc; }
                if (tm != 0u) { t1 = __ffs(tm) - 1; tm &= (tm - 1u); ++lc; }
                if (tm != 0u) { t2 = __ffs(tm) - 1; tm &= (tm - 1u); ++lc; }
                if (tm != 0u) { t3 = __ffs(tm) - 1; tm &= (tm - 1u); ++lc; }
                int toks[4] = {t0, t1, t2, t3};
                float out[4];
                q6_v3_stage2_ks3_chunk_dot<4>(x, w.base.k, kb, l_c, b_c, s_c, toks, lc, out);
                if (lane == 0) {
                    s_red[ks][0] = out[0];
                    s_red[ks][1] = out[1];
                    s_red[ks][2] = out[2];
                    s_red[ks][3] = out[3];
                }
                __syncthreads();
                if (ks == 0 && lane < lc) {
                    const int tk = (lane == 0) ? t0 : (lane == 1) ? t1 : (lane == 2) ? t2 : t3;
                    logits[static_cast<std::int64_t>(tk) * w.base.n + row_c] +=
                        (s_red[0][lane] + s_red[1][lane] + s_red[2][lane]) * rsc;
                }
                if (tm != 0u) __syncthreads();
            }
        }
        __syncthreads();
        row_c = row_n;
        tm_c  = tm_n;
        l_c   = l_n;
        b_c   = b_n;
        s_c   = s_n;
    }
}

// 2D. Stage 2A (T <= 4): Contiguous row-major FP32 `lo3_row_std` (NO .L2::256B, 100% FP32 exact).
template <int MaxC>
__device__ __forceinline__ void q6_v3_stage2_row_c(
    const __nv_bfloat16* x, const Q6SplitPackedV3Weight& w, std::int32_t row,
    int t0, int t1, int t2, int t3, int lc, float* logits, int lane) {
    const int chunks             = w.base.k >> 10;
    const std::uint8_t* row_base = w.lo3_row_std + static_cast<std::int64_t>(row) * chunks * 416;
    auto ld_ch                   = [&](int ch, uint2& l2, std::uint32_t& b2, float& sc) {
        const std::uint8_t* p = row_base + ch * 416;
        l2                    = ld_nc_u2(p + lane * 8);
        b2                    = ld_nc_u32(p + 256 + lane * 4);
        sc                    = e4m3_to_f32(ld_nc_u8(p + 384 + lane)) * 0.5f;
    };
    uint2 l_c;
    std::uint32_t b_c;
    float s_c;
    ld_ch(0, l_c, b_c, s_c);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int ch = 0; ch < chunks; ++ch) {
        uint2 l_n;
        std::uint32_t b_n;
        float s_n;
        if (ch + 1 < chunks) ld_ch(ch + 1, l_n, b_n, s_n);
        const int kb = ch * 32 + lane;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const std::uint32_t ll = ((g < 2 ? l_c.x : l_c.y) >> ((g & 1) * 16));
            const std::uint32_t lb = b_c >> (g * 8);
            float2 wf[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::uint32_t l0 = ((ll >> (j * 4)) & 3u) | (((lb >> (2 * j)) & 1u) << 2);
                const std::uint32_t l1 =
                    ((ll >> (j * 4 + 2)) & 3u) | (((lb >> (2 * j + 1)) & 1u) << 2);
                wf[j] = make_float2(__uint_as_float(0x4B000000u | (l0 << 1)) - 8388615.0f,
                                    __uint_as_float(0x4B000000u | (l1 << 1)) - 8388615.0f);
            }
            auto accum = [&](int tk, float& d) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(tk) * w.base.k + kb * 32 + g * 8);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(x2[j]);
                    d               = fmaf(xf.x, wf[j].x, fmaf(xf.y, wf[j].y, d));
                }
            };
            if constexpr (MaxC >= 1) { if (0 < lc) accum(t0, d0); }
            if constexpr (MaxC >= 2) { if (1 < lc) accum(t1, d1); }
            if constexpr (MaxC >= 3) { if (2 < lc) accum(t2, d2); }
            if constexpr (MaxC >= 4) { if (3 < lc) accum(t3, d3); }
        }
        if constexpr (MaxC >= 1) { if (0 < lc) acc0 = fmaf(d0, s_c, acc0); }
        if constexpr (MaxC >= 2) { if (1 < lc) acc1 = fmaf(d1, s_c, acc1); }
        if constexpr (MaxC >= 3) { if (2 < lc) acc2 = fmaf(d2, s_c, acc2); }
        if constexpr (MaxC >= 4) { if (3 < lc) acc3 = fmaf(d3, s_c, acc3); }
        l_c = l_n;
        b_c = b_n;
        s_c = s_n;
    }

    const float rsc = __ldg(w.base.row_scales + row);
    auto finish = [&](int tk, float a) {
        const float s = warp_sum(a);
        if (lane == 0) logits[static_cast<std::int64_t>(tk) * w.base.n + row] += s * rsc;
    };
    if constexpr (MaxC >= 1) { if (0 < lc) finish(t0, acc0); }
    if constexpr (MaxC >= 2) { if (1 < lc) finish(t1, acc1); }
    if constexpr (MaxC >= 3) { if (2 < lc) finish(t2, acc2); }
    if constexpr (MaxC >= 4) { if (3 < lc) finish(t3, acc3); }
}

__global__ __launch_bounds__(128) void q6_v3_stage2_row_kernel(
    const __nv_bfloat16* x, Q6SplitPackedV3Weight w, const Q6ScreenV3Meta* meta,
    const std::int32_t* crows, const std::uint32_t* cmask, float* logits) {
    pdl_trigger();
    pdl_wait();
    const std::uint32_t tot = pdl_coherent(meta)->cand_count;
    if (tot == 0u) return;

    x                             = pdl_coherent(x);
    const std::int32_t* crows_c   = pdl_coherent(crows);
    const std::uint32_t* cmask_c  = pdl_coherent(cmask);
    const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int nw  = static_cast<int>(gridDim.x) * 4;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    for (std::uint32_t idx = static_cast<std::uint32_t>(wid); idx < tot;
         idx += static_cast<std::uint32_t>(nw)) {
        const std::int32_t row = crows_c[idx];
        std::uint32_t tm       = cmask_c[idx];
        const int nt           = __popc(tm);
        if (nt == 1) {
            q6_v3_stage2_row_c<1>(x, w, row, __ffs(tm) - 1, 0, 0, 0, 1, logits, lane);
        } else if (nt == 2) {
            const int t0 = __ffs(tm) - 1;
            tm &= (tm - 1u);
            q6_v3_stage2_row_c<2>(x, w, row, t0, __ffs(tm) - 1, 0, 0, 2, logits, lane);
        } else {
            while (tm != 0u) {
                int t0 = 0, t1 = 0, t2 = 0, t3 = 0, lc = 0;
                if (tm != 0u) { t0 = __ffs(tm) - 1; tm &= (tm - 1u); ++lc; }
                if (tm != 0u) { t1 = __ffs(tm) - 1; tm &= (tm - 1u); ++lc; }
                if (tm != 0u) { t2 = __ffs(tm) - 1; tm &= (tm - 1u); ++lc; }
                if (tm != 0u) { t3 = __ffs(tm) - 1; tm &= (tm - 1u); ++lc; }
                q6_v3_stage2_row_c<4>(x, w, row, t0, t1, t2, t3, lc, logits, lane);
            }
        }
    }
}

// 2E. Stage 2B (T > 4 guardrail #114/#118): 3-stream lo3 residual (NO .L2::256B, 100% FP32 exact).
template <int MaxC>
__device__ __forceinline__ void q6_v3_stage2_base_c(
    const __nv_bfloat16* x, const Q6SplitWeight& w, std::int32_t row, const int (&toks)[MaxC],
    int lc, float* logits, std::int32_t k_blocks, int lane) {
    const std::int64_t r64 = row;
    uint2 l_c              = make_uint2(0u, 0u);
    std::uint32_t b_c      = 0u;
    float s_c              = 0.0f;
    if (lane < k_blocks) {
        l_c = ld_nc_u2(w.lo3_lo2 + r64 * (w.k >> 2) + static_cast<std::int64_t>(lane) * 8);
        b_c = ld_nc_u32(w.lo3_b2 + r64 * (w.k >> 3) + static_cast<std::int64_t>(lane) * 4);
        s_c = e4m3_to_f32(__ldg(w.scales + r64 * k_blocks + lane)) * 0.5f;
    }

    float acc[MaxC];
#pragma unroll
    for (int c = 0; c < MaxC; ++c) acc[c] = 0.0f;

    for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
        uint2 l_n         = make_uint2(0u, 0u);
        std::uint32_t b_n = 0u;
        float s_n         = 0.0f;
        if (kb + 32 < k_blocks) {
            l_n = ld_nc_u2(w.lo3_lo2 + r64 * (w.k >> 2) + static_cast<std::int64_t>(kb + 32) * 8);
            b_n = ld_nc_u32(w.lo3_b2 + r64 * (w.k >> 3) + static_cast<std::int64_t>(kb + 32) * 4);
            s_n = e4m3_to_f32(__ldg(w.scales + r64 * k_blocks + kb + 32)) * 0.5f;
        }
        float dot[MaxC];
#pragma unroll
        for (int c = 0; c < MaxC; ++c) dot[c] = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const std::uint32_t ll = ((g < 2 ? l_c.x : l_c.y) >> ((g & 1) * 16));
            const std::uint32_t lb = b_c >> (g * 8);
            float2 wf[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::uint32_t l0 = ((ll >> (j * 4)) & 3u) | (((lb >> (2 * j)) & 1u) << 2);
                const std::uint32_t l1 =
                    ((ll >> (j * 4 + 2)) & 3u) | (((lb >> (2 * j + 1)) & 1u) << 2);
                wf[j] = make_float2(__uint_as_float(0x4B000000u | (l0 << 1)) - 8388615.0f,
                                    __uint_as_float(0x4B000000u | (l1 << 1)) - 8388615.0f);
            }
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < lc) {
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
            if (c < lc) acc[c] = fmaf(dot[c], s_c, acc[c]);
        }
        l_c = l_n;
        b_c = b_n;
        s_c = s_n;
    }

    const float rsc = __ldg(w.row_scales + row);
#pragma unroll
    for (int c = 0; c < MaxC; ++c) {
        if (c < lc) {
            const float s = warp_sum(acc[c]);
            if (lane == 0) logits[static_cast<std::int64_t>(toks[c]) * w.n + row] += s * rsc;
        }
    }
}

__global__ __launch_bounds__(128) void q6_v3_stage2_base_kernel(
    const __nv_bfloat16* x, Q6SplitWeight w, const Q6ScreenV3Meta* meta, const std::int32_t* crows,
    const std::uint32_t* cmask, float* logits) {
    pdl_trigger();
    pdl_wait();
    const std::uint32_t tot = pdl_coherent(meta)->cand_count;
    if (tot == 0u) return;

    x                            = pdl_coherent(x);
    const std::int32_t* crows_c  = pdl_coherent(crows);
    const std::uint32_t* cmask_c = pdl_coherent(cmask);
    const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int nw  = static_cast<int>(gridDim.x) * 4;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t k_blocks = w.k >> 5;

    for (std::uint32_t idx = static_cast<std::uint32_t>(wid); idx < tot;
         idx += static_cast<std::uint32_t>(nw)) {
        const std::int32_t row = crows_c[idx];
        std::uint32_t tm       = cmask_c[idx];
        const int nt           = __popc(tm);
        if (nt == 1) {
            int toks[1] = {__ffs(tm) - 1};
            q6_v3_stage2_base_c<1>(x, w, row, toks, 1, logits, k_blocks, lane);
        } else if (nt == 2) {
            const int t0 = __ffs(tm) - 1;
            tm &= (tm - 1u);
            int toks[2] = {t0, __ffs(tm) - 1};
            q6_v3_stage2_base_c<2>(x, w, row, toks, 2, logits, k_blocks, lane);
        } else {
            while (tm != 0u) {
                int toks[4] = {0, 0, 0, 0};
                int lc      = 0;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (tm != 0u) {
                        toks[c] = __ffs(tm) - 1;
                        tm &= (tm - 1u);
                        ++lc;
                    }
                }
                q6_v3_stage2_base_c<4>(x, w, row, toks, lc, logits, k_blocks, lane);
            }
        }
    }
}

// 2F. Dedicated persistent exact-row kernel (1-cycle exit when exact_mask == 0; full exact Q6Split otherwise).
template <int RowsPerWarp, int RowWarps>
__global__ __launch_bounds__(RowWarps * 32) void q6_v3_exact_rows_kernel(
    const __nv_bfloat16* x, Q6SplitWeight w, const Q6ScreenV3Meta* meta, const HeadTiles* tiles,
    float* logits) {
    pdl_trigger();
    pdl_wait();

    const Q6ScreenV3Meta* meta_c   = pdl_coherent(meta);
    const std::uint32_t exact_mask = meta_c->exact_mask;
    if (exact_mask == 0u) return;

    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int wid               = static_cast<int>(blockIdx.x) * RowWarps + warp;
    const int row_stride        = static_cast<int>(gridDim.x) * RowWarps * RowsPerWarp;
    const HeadTiles* tiles_c    = (tiles != nullptr && meta_c->screen_mask == 0u) ? pdl_coherent(tiles) : nullptr;
    x                           = pdl_coherent(x);
    const std::int32_t k_blocks = w.k >> 5;

    struct FullBlk {
        uint2 hl, ll;
        std::uint32_t hb, lb;
        float sc;
    };

    for (int row_base = wid * RowsPerWarp; row_base < w.n; row_base += row_stride) {
        if (tiles_c != nullptr) {
            const int first_tile = row_base / HeadTiles::kRows;
            const int last_tile  = min(row_base + RowsPerWarp - 1, w.n - 1) / HeadTiles::kRows;
            bool active          = false;
            for (int tile = first_tile; tile <= last_tile; ++tile) {
                if (tile < HeadTiles::kTiles &&
                    ((static_cast<std::uint32_t>(tiles_c->bits[tile >> 5]) >> (tile & 31)) & 1u)) {
                    active = true;
                }
            }
            if (!active) continue;
        }

        auto ld_full = [&](int kb, FullBlk (&b)[RowsPerWarp]) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::int64_t r64 = min(row_base + r, w.n - 1);
                b[r].hl = ld_nc_u2(w.hi3_lo2 + r64 * (w.k >> 2) + static_cast<std::int64_t>(kb) * 8);
                b[r].hb = ld_nc_u32(w.hi3_b2 + r64 * (w.k >> 3) + static_cast<std::int64_t>(kb) * 4);
                b[r].ll = ld_nc_u2(w.lo3_lo2 + r64 * (w.k >> 2) + static_cast<std::int64_t>(kb) * 8);
                b[r].lb = ld_nc_u32(w.lo3_b2 + r64 * (w.k >> 3) + static_cast<std::int64_t>(kb) * 4);
                b[r].sc = e4m3_to_f32(__ldg(w.scales + r64 * k_blocks + kb));
            }
        };

        std::uint32_t em = exact_mask;
        while (em != 0u) {
            int toks[4] = {0, 0, 0, 0};
            int lc      = 0;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (em != 0u) {
                    toks[c] = __ffs(em) - 1;
                    em &= (em - 1u);
                    ++lc;
                }
            }

            FullBlk cur[RowsPerWarp];
            if (lane < k_blocks) ld_full(lane, cur);

            float acc[RowsPerWarp][4];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
            }

            for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
                FullBlk nx[RowsPerWarp];
                if (kb + 32 < k_blocks) ld_full(kb + 32, nx);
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
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        const std::uint32_t hl =
                            ((g < 2 ? cur[r].hl.x : cur[r].hl.y) >> ((g & 1) * 16));
                        const std::uint32_t hb = cur[r].hb >> (g * 8);
                        const std::uint32_t ll =
                            ((g < 2 ? cur[r].ll.x : cur[r].ll.y) >> ((g & 1) * 16));
                        const std::uint32_t lb = cur[r].lb >> (g * 8);
                        auto dec = [&](int i) {
                            const std::uint32_t h3 =
                                ((hl >> (i * 2)) & 3u) | (((hb >> i) & 1u) << 2);
                            const std::uint32_t l3 =
                                ((ll >> (i * 2)) & 3u) | (((lb >> i) & 1u) << 2);
                            const std::uint32_t u = (h3 << 3) | l3;
                            return __uint_as_float(0x4B000000u | u) - 8388636.0f;  // u - 28
                        };
#pragma unroll
                        for (int j = 0; j < 4; ++j) wf[r][j] = make_float2(dec(2 * j), dec(2 * j + 1));
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < lc) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(
                                x + static_cast<std::int64_t>(toks[c]) * w.k + kb * 32 + g * 8);
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float2 xf = __bfloat1622float2(x2[j]);
#pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    dot[r][c] =
                                        fmaf(xf.x, wf[r][j].x, fmaf(xf.y, wf[r][j].y, dot[r][c]));
                                }
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < lc) acc[r][c] = fmaf(dot[r][c], cur[r].sc, acc[r][c]);
                    }
                }
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) cur[r] = nx[r];
            }

#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::int32_t row = row_base + r;
                if (row >= w.n) continue;
                const float rsc = __ldg(w.row_scales + row);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < lc) {
                        const float tot = warp_sum(acc[r][c]);
                        if (lane == 0) {
                            logits[static_cast<std::int64_t>(toks[c]) * w.n + row] = tot * rsc;
                        }
                    }
                }
            }
        }
    }
}

void launch_q6_v3_tail(const __nv_bfloat16* x, std::int32_t tokens, const Q6SplitPackedV3Weight& w,
                       float* logits, const HeadTiles* tiles, bool maybe_exact,
                       const Q6ScreenV3Workspace& sw, std::int32_t k_cand, cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(q6_v3_hist12_fused_kernel, dim3(static_cast<unsigned int>(tokens)),
                          dim3(1024), 0, stream, static_cast<const float*>(logits), w.base.n,
                          k_cand, sw.meta));
    CUDA_CHECK(pdl_launch(q6_v3_select_emit_kernel, dim3(96), dim3(256), 0, stream, logits,
                          w.base.n, tokens, sw.meta, sw.cand_rows, sw.cand_mask));

    if (w.lo3_row_std != nullptr && w.base.k == 3072) {
        CUDA_CHECK(pdl_launch(q6_v3_stage2_ks3_row_kernel, dim3(384), dim3(96), 0, stream, x, w,
                              static_cast<const Q6ScreenV3Meta*>(sw.meta),
                              static_cast<const std::int32_t*>(sw.cand_rows),
                              static_cast<const std::uint32_t*>(sw.cand_mask), logits));
    } else if (tokens <= 4 && w.lo3_row_std != nullptr && (w.base.k & 1023) == 0) {
        CUDA_CHECK(pdl_launch(q6_v3_stage2_row_kernel, dim3(288), dim3(128), 0, stream, x, w,
                              static_cast<const Q6ScreenV3Meta*>(sw.meta),
                              static_cast<const std::int32_t*>(sw.cand_rows),
                              static_cast<const std::uint32_t*>(sw.cand_mask), logits));
    } else {
        CUDA_CHECK(pdl_launch(q6_v3_stage2_base_kernel, dim3(288), dim3(128), 0, stream, x, w.base,
                              static_cast<const Q6ScreenV3Meta*>(sw.meta),
                              static_cast<const std::int32_t*>(sw.cand_rows),
                              static_cast<const std::uint32_t*>(sw.cand_mask), logits));
    }

    if (maybe_exact) {
        const dim3 exact_grid(std::min<std::uint32_t>(div_up(w.base.n, 8), 192u));
        CUDA_CHECK(pdl_launch(q6_v3_exact_rows_kernel<2, 4>, exact_grid, dim3(128), 0, stream, x,
                              w.base, static_cast<const Q6ScreenV3Meta*>(sw.meta), tiles, logits));
    }
}

template <int Tokens>
void launch_q6_v3_simt(const __nv_bfloat16* x, const Q6SplitPackedV3Weight& w, float* logits,
                       const HeadTiles* tiles, const std::int32_t* force_exact_dev,
                       const std::uint32_t* exact_row_mask_dev, const Q6ScreenV3Workspace& sw,
                       std::int32_t k_cand, cudaStream_t stream) {
    static_assert(offsetof(HeadTiles, bits) == 0, "Blood PTX expects HeadTiles::bits at offset 0");
    static_assert(offsetof(HeadTiles, force_exact) == 512,
                  "Blood PTX expects HeadTiles::force_exact at offset 512");
    static_assert(offsetof(HeadTiles, exact_row_mask) == 516,
                  "Blood PTX expects HeadTiles::exact_row_mask at offset 516");
    static_assert(HeadTiles::kRows == 32 && HeadTiles::kWords == 128 && HeadTiles::kTiles == 4096,
                  "Blood PTX HeadTiles geometry mismatch");
    static const bool kBloodPtxEnabled = []() {
        const char* v = std::getenv("CHONKENGINE_BLOOD_PTX");
        return (!v || !*v) ? true : (std::atoi(v) != 0);
    }();
    if (kBloodPtxEnabled &&
        blood_ptx::can_dispatch_q6_hi3_sb8x16(Tokens, w.base.n, w.base.k)) {
        CUDA_CHECK(blood_ptx::launch_q6_hi3_sb8x16(
            x, w.hi3_sb8x16, w.base.row_scales, logits, tiles, force_exact_dev, exact_row_mask_dev,
            sw.meta, Tokens, w.base.n, w.base.k, stream, /*pdl=*/true));
    } else {
        constexpr int kRW = 1;
        constexpr int kKS = 3;
        const dim3 grid(div_up(w.base.n, kRW * 8));
        const dim3 block(kRW * kKS * 32);
        if (tiles != nullptr) {
            CUDA_CHECK(pdl_launch(q6_v3_s1_gemv_sb8x16_kernel<Tokens, kRW, kKS, true>, grid, block,
                                  0, stream, x, w, logits, tiles, force_exact_dev,
                                  exact_row_mask_dev, sw.meta));
        } else {
            CUDA_CHECK(pdl_launch(q6_v3_s1_gemv_sb8x16_kernel<Tokens, kRW, kKS, false>, grid, block,
                                  0, stream, x, w, logits, tiles, force_exact_dev,
                                  exact_row_mask_dev, sw.meta));
        }
    }
    const bool maybe_exact =
        (tiles != nullptr || force_exact_dev != nullptr || exact_row_mask_dev != nullptr);
    launch_q6_v3_tail(x, Tokens, w, logits, tiles, maybe_exact, sw, k_cand, stream);
}

template <int MTiles>
void launch_q6_v3_mma(const __nv_bfloat16* x, std::int32_t tokens, const Q6SplitPackedV3Weight& w,
                      float* logits, const HeadTiles* tiles, const std::int32_t* force_exact_dev,
                      const std::uint32_t* exact_row_mask_dev, const Q6ScreenV3Workspace& sw,
                      std::int32_t k_cand, cudaStream_t stream) {
    constexpr int kRW = 4;
    constexpr int kKS = 2;
    const dim3 grid(div_up(w.base.n, kRW * 8));
    const dim3 block(kRW * kKS * 32);
    if (tiles != nullptr) {
        CUDA_CHECK(pdl_launch(q6_v3_s1_mma_sb8x16_kernel<MTiles, kRW, kKS, true>, grid, block, 0,
                              stream, x, w, tokens, logits, tiles, force_exact_dev,
                              exact_row_mask_dev, sw.meta));
    } else {
        CUDA_CHECK(pdl_launch(q6_v3_s1_mma_sb8x16_kernel<MTiles, kRW, kKS, false>, grid, block, 0,
                              stream, x, w, tokens, logits, tiles, force_exact_dev,
                              exact_row_mask_dev, sw.meta));
    }
    const bool maybe_exact =
        (tiles != nullptr || force_exact_dev != nullptr || exact_row_mask_dev != nullptr);
    launch_q6_v3_tail(x, tokens, w, logits, tiles, maybe_exact, sw, k_cand, stream);
}

}  // namespace

void linear_q5_aligned8x16(const __nv_bfloat16* x, std::int32_t tokens,
                           const Q5Aligned8x16Weight& weight,
                           const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    if (tokens <= 0) return;
    if (!weight.valid()) {
        throw std::invalid_argument(
            "linear_q5_aligned8x16: requires valid Q5Aligned8x16Weight with n%8==0 and k%512==0");
    }
    switch (epilogue.kind) {
        case LinearEpilogue::StoreBf16:
            launch_q5_aligned8x16_epilogue<LinearEpilogue::StoreBf16>(x, tokens, weight, epilogue,
                                                                      stream);
            return;
        case LinearEpilogue::AddBf16:
            launch_q5_aligned8x16_epilogue<LinearEpilogue::AddBf16>(x, tokens, weight, epilogue,
                                                                    stream);
            return;
        case LinearEpilogue::StoreF32:
            launch_q5_aligned8x16_epilogue<LinearEpilogue::StoreF32>(x, tokens, weight, epilogue,
                                                                     stream);
            return;
        case LinearEpilogue::ClampedRelu2:
            launch_q5_aligned8x16_epilogue<LinearEpilogue::ClampedRelu2>(x, tokens, weight,
                                                                         epilogue, stream);
            return;
    }
}

void linear_q6_split_screened_v3(const __nv_bfloat16* x, std::int32_t tokens,
                                 const Q6SplitPackedV3Weight& weight, float* logits,
                                 const HeadTiles* tiles, void* workspace,
                                 std::size_t workspace_bytes, cudaStream_t stream,
                                 std::int32_t k_cand, const std::int32_t* force_exact_dev,
                                 const std::uint32_t* exact_row_mask_dev) {
    if (tokens <= 0) return;
    if (!weight.valid()) {
        linear_q6_split_screened(x, tokens, weight.base, logits, tiles, workspace, workspace_bytes,
                                 stream, k_cand, force_exact_dev, exact_row_mask_dev);
        return;
    }
    if (k_cand <= 0) k_cand = kQ6ScreenDefaultCand;
    const std::size_t needed = linear_q6_split_screened_workspace_bytes(weight.base.n, tokens);
    if (tokens > kQ6ScreenMaxTokens || weight.base.n <= k_cand || workspace == nullptr ||
        workspace_bytes < needed) {
        linear_q6_split(x, tokens, weight.base, linear_store_f32(logits, tiles), stream);
        return;
    }

    const Q6ScreenV3Workspace sw = bind_q6_screen_v3_ws(workspace, weight.base.n, tokens);
    if (tokens == 1) {
        launch_q6_v3_simt<1>(x, weight, logits, tiles, force_exact_dev, exact_row_mask_dev, sw,
                             k_cand, stream);
    } else if (tokens == 2) {
        launch_q6_v3_simt<2>(x, weight, logits, tiles, force_exact_dev, exact_row_mask_dev, sw,
                             k_cand, stream);
    } else if (tokens == 3) {
        launch_q6_v3_simt<3>(x, weight, logits, tiles, force_exact_dev, exact_row_mask_dev, sw,
                             k_cand, stream);
    } else if (tokens == 4) {
        launch_q6_v3_simt<4>(x, weight, logits, tiles, force_exact_dev, exact_row_mask_dev, sw,
                             k_cand, stream);
    } else if (tokens <= 16) {
        launch_q6_v3_mma<1>(x, tokens, weight, logits, tiles, force_exact_dev, exact_row_mask_dev,
                            sw, k_cand, stream);
    } else {
        launch_q6_v3_mma<2>(x, tokens, weight, logits, tiles, force_exact_dev, exact_row_mask_dev,
                            sw, k_cand, stream);
    }
}

}  // namespace chonkengine::kernels
