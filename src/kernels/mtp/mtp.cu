#include "kernels/mtp/mtp.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/math.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <math_constants.h>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

constexpr int kH                  = dims::kHidden;  // 3072
constexpr int kThreads            = 384;            // 12 warps x 8 elems = 3072
constexpr int kWarps              = 12;
constexpr int kMtpLmHeadFusedCtas        = 96;   // 2.00 exact waves x 8 warps on GB10 48 SMs (T=1)
constexpr int kMtpLmHeadFusedBatchedCtas = 128;  // Exact 2/4/8 tiles/CTA for 16K/32K/64K vocab (T>=2)
constexpr int kMtpGemvPersCtas    = 96;             // 2.00 exact waves x 8 warps for T=3..4 hot-L2 GEMV

__device__ __forceinline__ float4 mtp_ld_const_f4(const void* p) {
    float4 v;
    asm volatile("ld.global.nc.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 mtp_ld_cached_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t mtp_ld_cached_u1(const void* p) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ int mtp_swiz16(int row, int byte_col) {
    return byte_col ^ (((row >> 1) & 3) << 4);
}

__device__ __forceinline__ void mtp_transpose_4x4_u32(std::uint32_t u0, std::uint32_t u1,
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

__device__ __forceinline__ std::uint32_t mtp_h2_to_bf2(std::uint32_t h2_u) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2_u));
    return pack_bf16x2(f.x, f.y);
}

__device__ __forceinline__ uint4 mtp_ld_stream_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 mtp_ld_stream_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t mtp_ld_stream_u1(const void* p) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint16_t mtp_ld_stream_u16(const void* p) {
    std::uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u16 %0, [%1];"
                 : "=h"(v)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ float2 mtp_bf16x2_to_f2(std::uint32_t bits) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
}

// Exact bit-compatible sort key matching sampling_device.cuh (`sampling_sort_key`).
__device__ __forceinline__ std::uint32_t mtp_float_to_ordered(float x) {
    const std::uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float mtp_ordered_to_float(std::uint32_t o) {
    const std::uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned long long mtp_sort_key(float logit, std::int32_t id) {
    if (::isnan(logit)) return 0ull;
    const unsigned long long hi = static_cast<unsigned long long>(mtp_float_to_ordered(logit));
    const unsigned long long lo =
        static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<std::uint32_t>(id));
    return (hi << 32) | lo;
}

__device__ __forceinline__ unsigned long long mtp_warp_bitonic_sort_desc(unsigned long long v,
                                                                         int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, j);
            const bool is_lo           = ((lane & j) == 0);
            const bool want_hi         = (k == 32) ? is_lo : (dir ? is_lo : !is_lo);
            v                          = want_hi ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}

__device__ __forceinline__ unsigned long long mtp_warp_merge_top32(unsigned long long a,
                                                                   unsigned long long b,
                                                                   int lane) {
    const unsigned long long b_rev = __shfl_sync(0xffffffffu, b, 31 - lane);
    unsigned long long v           = (a > b_rev) ? a : b_rev;
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, j);
        const bool is_lo           = ((lane & j) == 0);
        v                          = is_lo ? (v > o ? v : o) : (v < o ? v : o);
    }
    return v;
}

__device__ __forceinline__ float block_sum_12(float v, float* smem) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < kWarps) ? smem[lane] : 0.0f;
        s       = warp_sum(s);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

__global__ __launch_bounds__(kThreads) void mtp_rms_norm_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ out, std::int32_t out_stride, std::int32_t out_col_off) {
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int col        = static_cast<int>(threadIdx.x) * 8;
    // Preload immutable norm weights ahead of pdl_wait() (asm volatile prevents ptxas sinking).
    const float4 w0 = mtp_ld_const_f4(weight + col);
    const float4 w1 = mtp_ld_const_f4(weight + col + 4);
    pdl_wait();
    pdl_trigger();

    const uint4 raw             = *reinterpret_cast<const uint4*>(pdl_coherent(x) + t * kH + col);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        v[2 * i]       = f.x;
        v[2 * i + 1]   = f.y;
        sq += f.x * f.x + f.y * f.y;
    }
    __shared__ float smem[kWarps];
    const float inv = rsqrtf(block_sum_12(sq, smem) * (1.0f / static_cast<float>(kH)) + dims::kRmsEps);

    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv * wf[i]);
    *reinterpret_cast<uint4*>(out + t * out_stride + out_col_off + col) =
        *reinterpret_cast<const uint4*>(ob);
}

__global__ __launch_bounds__(kThreads) void mtp_add_rms_norm_kernel(
    __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update, const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ out) {
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int col        = static_cast<int>(threadIdx.x) * 8;
    const float4 w0      = mtp_ld_const_f4(weight + col);
    const float4 w1      = mtp_ld_const_f4(weight + col + 4);
    pdl_wait();
    pdl_trigger();

    const uint4 r_raw = *reinterpret_cast<const uint4*>(residual + t * kH + col);
    const uint4 u_raw = *reinterpret_cast<const uint4*>(pdl_coherent(update) + t * kH + col);
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&r_raw);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&u_raw);

    float v[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 rf = __bfloat1622float2(rp[i]);
        const float2 uf = __bfloat1622float2(up[i]);
        v[2 * i]        = rf.x + uf.x;
        v[2 * i + 1]    = rf.y + uf.y;
    }
    if (extra_update != nullptr) {
        const uint4 e_raw = *reinterpret_cast<const uint4*>(pdl_coherent(extra_update) + t * kH + col);
        const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&e_raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 ef = __bfloat1622float2(ep[i]);
            v[2 * i] += ef.x;
            v[2 * i + 1] += ef.y;
        }
    }

    __nv_bfloat16 rb[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        rb[i] = __float2bfloat16_rn(v[i]);
        v[i]  = __bfloat162float(rb[i]);
        sq += v[i] * v[i];
    }
    *reinterpret_cast<uint4*>(residual + t * kH + col) = *reinterpret_cast<const uint4*>(rb);

    __shared__ float smem[kWarps];
    const float inv = rsqrtf(block_sum_12(sq, smem) * (1.0f / static_cast<float>(kH)) + dims::kRmsEps);

    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv * wf[i]);
    *reinterpret_cast<uint4*>(out + t * kH + col) = *reinterpret_cast<const uint4*>(ob);
}

__global__ __launch_bounds__(kThreads) void mtp_eagle3_concat_rms_norm_kernel(
    const __nv_bfloat16* __restrict__ tap0, const __nv_bfloat16* __restrict__ tap1,
    const __nv_bfloat16* __restrict__ tap2, const float* __restrict__ norm0,
    const float* __restrict__ norm1, const float* __restrict__ norm2,
    __nv_bfloat16* __restrict__ out_cat) {
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int ti         = static_cast<int>(blockIdx.y);
    const int col        = static_cast<int>(threadIdx.x) * 8;
    const float* weight  = (ti == 0) ? norm0 : ((ti == 1) ? norm1 : norm2);
    const float4 w0      = mtp_ld_const_f4(weight + col);
    const float4 w1      = mtp_ld_const_f4(weight + col + 4);
    pdl_wait();
    pdl_trigger();

    const __nv_bfloat16* tap = (ti == 0) ? tap0 : ((ti == 1) ? tap1 : tap2);

    const uint4 raw             = *reinterpret_cast<const uint4*>(pdl_coherent(tap) + t * kH + col);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        v[2 * i]       = f.x;
        v[2 * i + 1]   = f.y;
        sq += f.x * f.x + f.y * f.y;
    }
    __shared__ float smem[kWarps];
    const float inv = rsqrtf(block_sum_12(sq, smem) * (1.0f / static_cast<float>(kH)) + dims::kRmsEps);

    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv * wf[i]);
    *reinterpret_cast<uint4*>(out_cat + t * (dims::kEagle3Taps * kH) +
                              static_cast<std::int64_t>(ti) * kH + col) =
        *reinterpret_cast<const uint4*>(ob);
}

__global__ __launch_bounds__(256) void mtp_add_bf16_kernel(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, std::int64_t n_vec8) {
    pdl_wait();
    pdl_trigger();
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= n_vec8) return;

    const uint4 a_raw        = *reinterpret_cast<const uint4*>(pdl_coherent(a) + idx * 8);
    const uint4 b_raw        = *reinterpret_cast<const uint4*>(pdl_coherent(b) + idx * 8);
    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a_raw);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b_raw);
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 af = __bfloat1622float2(ap[i]);
        const float2 bf = __bfloat1622float2(bp[i]);
        ob[2 * i]       = __float2bfloat16_rn(af.x + bf.x);
        ob[2 * i + 1]   = __float2bfloat16_rn(af.y + bf.y);
    }
    *reinterpret_cast<uint4*>(out + idx * 8) = *reinterpret_cast<const uint4*>(ob);
}

// Fused embed_gather + RMSNorm(3072, 1e-5): eliminates ws.mtp_emb intermediate buffer and
// skips embedding gather completely on TP=2 rank 1.
template <bool DualSliceTp1>
__global__ __launch_bounds__(kThreads) void mtp_embed_gather_rms_norm_kernel(
    const __nv_bfloat16* __restrict__ emb_table, const std::int32_t* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ hidden, const float* __restrict__ norm_e,
    const float* __restrict__ norm_h, __nv_bfloat16* __restrict__ out, std::int32_t out_stride) {
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int slice      = DualSliceTp1 ? static_cast<int>(blockIdx.y) : 0;
    const int col        = static_cast<int>(threadIdx.x) * 8;
    const float* weight  = (slice == 0) ? norm_e : norm_h;
    const float4 w0      = mtp_ld_const_f4(weight + col);
    const float4 w1      = mtp_ld_const_f4(weight + col + 4);
    pdl_wait();
    pdl_trigger();

    uint4 raw;
    if (slice == 0) {
        const std::int64_t tok = static_cast<std::int64_t>(pdl_coherent(tokens)[t]);
        raw                    = *reinterpret_cast<const uint4*>(emb_table + tok * kH + col);
    } else {
        raw = *reinterpret_cast<const uint4*>(pdl_coherent(hidden) + t * kH + col);
    }

    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        v[2 * i]       = f.x;
        v[2 * i + 1]   = f.y;
        sq += f.x * f.x + f.y * f.y;
    }
    __shared__ float smem[kWarps];
    const float inv =
        rsqrtf(block_sum_12(sq, smem) * (1.0f / static_cast<float>(kH)) + dims::kRmsEps);

    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv * wf[i]);
    *reinterpret_cast<uint4*>(out + t * out_stride + static_cast<std::int64_t>(slice) * kH + col) =
        *reinterpret_cast<const uint4*>(ob);
}

// L2-cached NVFP4 GEMV (plain ld.global.nc.L2::256B, zero L2::cache_hint overhead) for reused
// <= 18.1 MB MTP layer weights across drafts d=0..2.
template <int Tokens, int RowsPerWarp, bool Relu2>
__global__ __launch_bounds__(128) void mtp_nvfp4_cached_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, Nvfp4Weight w, float clamp_scale,
    __nv_bfloat16* __restrict__ out) {
    constexpr int kRowWarps = 4;
    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int row_base      = (static_cast<int>(blockIdx.x) * kRowWarps + warp) * RowsPerWarp;
    pdl_trigger();

    const std::int32_t k_blocks = w.k >> 5;
    auto ld_sc                  = [&](std::int32_t row, std::int32_t kb) -> float2 {
        const std::uint32_t f = mx::f16x2_from_e4m3x2(__ldg(reinterpret_cast<const std::uint16_t*>(
            w.scales + static_cast<std::int64_t>(row) * (w.k >> 4) + kb * 2)));
        return __half22float2(*reinterpret_cast<const __half2*>(&f));
    };

    uint4 c_cur[RowsPerWarp];
    float2 s_cur[RowsPerWarp];
    if (lane < k_blocks) {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
            c_cur[r] = (row < w.n)
                           ? mtp_ld_cached_u4(w.codes + static_cast<std::int64_t>(row) * (w.k >> 1) +
                                              lane * 16)
                           : make_uint4(0u, 0u, 0u, 0u);
            s_cur[r] = (row < w.n) ? ld_sc(row, lane) : make_float2(0.0f, 0.0f);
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

    for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
        uint4 c_nx[RowsPerWarp];
        float2 s_nx[RowsPerWarp];
        if (kb + 32 < k_blocks) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::int32_t row = row_base + r;
                c_nx[r] =
                    (row < w.n)
                        ? mtp_ld_cached_u4(w.codes + static_cast<std::int64_t>(row) * (w.k >> 1) +
                                           (kb + 32) * 16)
                        : make_uint4(0u, 0u, 0u, 0u);
                s_nx[r] = (row < w.n) ? ld_sc(row, kb + 32) : make_float2(0.0f, 0.0f);
            }
        }

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float dot[RowsPerWarp][Tokens];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
                for (int t = 0; t < Tokens; ++t) dot[r][t] = 0.0f;
            }
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int g = half * 2 + sub;
                float2 wf[RowsPerWarp][4];
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    const std::uint32_t words[4] = {c_cur[r].x, c_cur[r].y, c_cur[r].z, c_cur[r].w};
                    std::uint32_t f[4];
                    mx::f16x2_from_e2m1x8(words[g], f);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        wf[r][j] = __half22float2(*reinterpret_cast<const __half2*>(&f[j]));
                    }
                }
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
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
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const float sc = (half == 0) ? s_cur[r].x : s_cur[r].y;
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    acc[r][t] = fmaf(dot[r][t], sc, acc[r][t]);
                }
            }
        }
        if (kb + 32 < k_blocks) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                c_cur[r] = c_nx[r];
                s_cur[r] = s_nx[r];
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = row_base + r;
        if (row >= w.n) continue;
        const float rs = __ldg(w.row_scales + row);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float tot = warp_sum(acc[r][t]) * rs;
            if (lane == 0) {
                const float val = Relu2 ? mx::clamped_relu2_f32(tot, clamp_scale) : tot;
                out[static_cast<std::int64_t>(t) * w.n + row] = __float2bfloat16_rn(val);
            }
        }
    }
}

// Fused MTP shared_w2 (NVFP4, L2-cached) + up_proj (LBF12/BF16, L1::no_allocate streaming).
// 100% lane utilization across K_bf (32 lanes x 4 elems = 128 cols/step) + full ebase==255 fallback.
template <int Tokens, int RowsPerWarp, bool BfPacked>
__global__ __launch_bounds__(128) void mtp_nvfp4_plus_bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x_fp4, Nvfp4Weight w_fp4,
    const __nv_bfloat16* __restrict__ x_bf, Bf16Weight w_bf, __nv_bfloat16* __restrict__ out) {
    constexpr int kRowWarps = 4;
    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int row_base      = (static_cast<int>(blockIdx.x) * kRowWarps + warp) * RowsPerWarp;
    pdl_trigger();

    const std::int32_t k_blocks = w_fp4.k >> 5;
    auto ld_sc                  = [&](std::int32_t row, std::int32_t kb) -> float2 {
        const std::uint32_t f = mx::f16x2_from_e4m3x2(__ldg(reinterpret_cast<const std::uint16_t*>(
            w_fp4.scales + static_cast<std::int64_t>(row) * (w_fp4.k >> 4) + kb * 2)));
        return __half22float2(*reinterpret_cast<const __half2*>(&f));
    };

    uint4 c_cur[RowsPerWarp];
    float2 s_cur[RowsPerWarp];
    if (lane < k_blocks) {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
            c_cur[r] =
                (row < w_fp4.n)
                    ? mtp_ld_cached_u4(w_fp4.codes + static_cast<std::int64_t>(row) * (w_fp4.k >> 1) +
                                       lane * 16)
                    : make_uint4(0u, 0u, 0u, 0u);
            s_cur[r] = (row < w_fp4.n) ? ld_sc(row, lane) : make_float2(0.0f, 0.0f);
        }
    }

    pdl_wait();
    x_fp4 = pdl_coherent(x_fp4);
    x_bf  = pdl_coherent(x_bf);

    float acc[RowsPerWarp][Tokens];
    float up_acc[RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            acc[r][t]    = 0.0f;
            up_acc[r][t] = 0.0f;
        }
    }

    // Phase 1: NVFP4 shared_w2 (L2-cached across drafts d=0..2!)
    for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
        uint4 c_nx[RowsPerWarp];
        float2 s_nx[RowsPerWarp];
        if (kb + 32 < k_blocks) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::int32_t row = row_base + r;
                c_nx[r] = (row < w_fp4.n)
                              ? mtp_ld_cached_u4(w_fp4.codes +
                                                 static_cast<std::int64_t>(row) * (w_fp4.k >> 1) +
                                                 (kb + 32) * 16)
                              : make_uint4(0u, 0u, 0u, 0u);
                s_nx[r] = (row < w_fp4.n) ? ld_sc(row, kb + 32) : make_float2(0.0f, 0.0f);
            }
        }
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
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::uint32_t words[4] = {c_cur[r].x, c_cur[r].y, c_cur[r].z, c_cur[r].w};
                std::uint32_t f[4];
                mx::f16x2_from_e2m1x8(words[g], f);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wf[r][j] = __half22float2(*reinterpret_cast<const __half2*>(&f[j]));
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x_fp4 + static_cast<std::int64_t>(t) * w_fp4.k + kb * 32 + g * 8);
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
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                acc[r][t] =
                    fmaf(dot[r][1][t], s_cur[r].y, fmaf(dot[r][0][t], s_cur[r].x, acc[r][t]));
            }
        }
        if (kb + 32 < k_blocks) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                c_cur[r] = c_nx[r];
                s_cur[r] = s_nx[r];
            }
        }
    }

    // Phase 2: LBF12/BF16 up_proj streamed with L1::no_allocate (does not evict hot L2 weights!)
    const std::int32_t bf_k    = w_bf.k;
    const std::int32_t bf_blks = bf_k >> 5;
    const std::int32_t bf_half = bf_k >> 1;
    for (std::int32_t kk = lane * 4; kk < bf_k; kk += 128) {
        float wv[RowsPerWarp][4];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
            if (row >= w_bf.n) {
                wv[r][0] = wv[r][1] = wv[r][2] = wv[r][3] = 0.0f;
            } else if constexpr (BfPacked) {
                const std::int64_t r64 = row;
                const std::uint32_t eb = __ldg(w_bf.lbf12_ebase + r64 * bf_blks + (kk >> 5));
                if (eb != 255u) {
                    const std::uint32_t sm = mtp_ld_stream_u1(w_bf.lbf12_sm + r64 * bf_k + kk);
                    const std::uint16_t ec =
                        mtp_ld_stream_u16(w_bf.lbf12_ec + r64 * bf_half + (kk >> 1));
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const std::uint32_t s_m = (sm >> (i * 8)) & 0xFFu;
                        const std::uint32_t d   = (ec >> (i * 4)) & 0xFu;
                        const std::uint32_t e   = (d == 15u) ? 0u : (eb - d);
                        wv[r][i]                = __uint_as_float(
                            ((s_m & 0x80u) << 24) | (e << 23) | ((s_m & 0x7Fu) << 16));
                    }
                } else {
                    const uint2 wp = mtp_ld_stream_u2(w_bf.data + r64 * bf_k + kk);
                    const float2 a = mtp_bf16x2_to_f2(wp.x);
                    const float2 b = mtp_bf16x2_to_f2(wp.y);
                    wv[r][0] = a.x;
                    wv[r][1] = a.y;
                    wv[r][2] = b.x;
                    wv[r][3] = b.y;
                }
            } else {
                const uint2 wp = mtp_ld_stream_u2(w_bf.data + static_cast<std::int64_t>(row) * bf_k + kk);
                const float2 a = mtp_bf16x2_to_f2(wp.x);
                const float2 b = mtp_bf16x2_to_f2(wp.y);
                wv[r][0] = a.x;
                wv[r][1] = a.y;
                wv[r][2] = b.x;
                wv[r][3] = b.y;
            }
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const uint2 xp =
                *reinterpret_cast<const uint2*>(x_bf + static_cast<std::int64_t>(t) * bf_k + kk);
            const float2 xa = mtp_bf16x2_to_f2(xp.x);
            const float2 xb = mtp_bf16x2_to_f2(xp.y);
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                up_acc[r][t] = fmaf(
                    wv[r][0], xa.x,
                    fmaf(wv[r][1], xa.y, fmaf(wv[r][2], xb.x, fmaf(wv[r][3], xb.y, up_acc[r][t]))));
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = row_base + r;
        if (row >= w_fp4.n) continue;
        const float rs = __ldg(w_fp4.row_scales + row);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float tot = warp_sum(acc[r][t]) * rs + warp_sum(up_acc[r][t]);
            if (lane == 0) {
                out[static_cast<std::int64_t>(t) * w_fp4.n + row] = __float2bfloat16_rn(tot);
            }
        }
    }
}

// 96-CTA x 8-warp Contiguous-Row Strided Fused NVFP4 MTP lm_head + Bitonic Top-32 (T=1).
// All 8 warps in each CTA read 16 consecutive rows simultaneously (full DRAM row-buffer & L1
// scale/row_scale coalescing), preload row-0 weights BEFORE pdl_wait(), cross-row double-buffer
// prefetch across row pairs (zero pipeline drain), and stream 24-48 MiB codes with L1::no_allocate
// so hot <= 18.6 MB MTP layer weights stay resident in GB10's 24 MiB L2 (~1,195 GB/s reuse!).
__global__ __launch_bounds__(256) void mtp_lm_head_fused_topk32_kernel(
    const __nv_bfloat16* __restrict__ x, Nvfp4Weight w, std::int32_t vocab_offset,
    const std::int32_t* __restrict__ id_map, unsigned long long* __restrict__ cta_top32) {
    constexpr int kLocalWarps = 8;
    const int warp            = static_cast<int>(threadIdx.x) >> 5;
    const int lane            = static_cast<int>(threadIdx.x) & 31;
    pdl_trigger();

    const std::int32_t k_blocks = w.k >> 5;
    const std::int32_t gw       = static_cast<std::int32_t>(blockIdx.x) * kLocalWarps + warp;
    const std::int32_t stride   = static_cast<std::int32_t>(gridDim.x) * kLocalWarps * 2;
    const std::int32_t r_start  = gw * 2;

    auto ld_c = [&](std::int32_t row, std::int32_t kb) -> uint4 {
        return mtp_ld_stream_u4(w.codes + static_cast<std::int64_t>(row) * (w.k >> 1) + kb * 16);
    };
    auto ld_s = [&](std::int32_t row, std::int32_t kb) -> float2 {
        const std::uint16_t raw = __ldg(reinterpret_cast<const std::uint16_t*>(
            w.scales + static_cast<std::int64_t>(row) * (w.k >> 4) + kb * 2));
        const std::uint32_t f = mx::f16x2_from_e4m3x2(raw);
        return __half22float2(*reinterpret_cast<const __half2*>(&f));
    };

    // Preload FIRST row pair's kb=lane weights ahead of pdl_wait()!
    uint4 c0{}, c1{};
    float2 s0{}, s1{};
    if (r_start < w.n && lane < k_blocks) {
        const std::int32_t rA = r_start;
        const std::int32_t rB = min(r_start + 1, w.n - 1);
        c0                    = ld_c(rA, lane);
        c1                    = ld_c(rB, lane);
        s0                    = ld_s(rA, lane);
        s1                    = ld_s(rB, lane);
    }

    pdl_wait();
    x = pdl_coherent(x);

    unsigned long long top32 = 0ull;
    unsigned long long buf   = 0ull;
    int batch_cnt            = 0;

    for (std::int32_t r0 = r_start; r0 < w.n; r0 += stride) {
        const std::int32_t rA  = r0;
        const std::int32_t rB  = min(r0 + 1, w.n - 1);
        const bool r1_ok       = (r0 + 1 < w.n);
        const std::int32_t nr0 = r0 + stride;
        const bool has_nx      = (nr0 < w.n);
        const std::int32_t nrA = min(nr0, w.n - 1);
        const std::int32_t nrB = min(nr0 + 1, w.n - 1);

        float a0 = 0.0f, a1 = 0.0f;

        auto body_pass = [&](std::int32_t kb, bool next_in_row) {
            uint4 c0_n{}, c1_n{};
            float2 s0_n{}, s1_n{};
            if (next_in_row) {
                c0_n = ld_c(rA, kb + 32);
                c1_n = ld_c(rB, kb + 32);
                s0_n = ld_s(rA, kb + 32);
                s1_n = ld_s(rB, kb + 32);
            } else if (has_nx && lane < k_blocks) {
                c0_n = ld_c(nrA, lane);
                c1_n = ld_c(nrB, lane);
                s0_n = ld_s(nrA, lane);
                s1_n = ld_s(nrB, lane);
            }

            const std::uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
            const std::uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int g              = half * 2 + sub;
                    const uint4 xv           = *reinterpret_cast<const uint4*>(x + kb * 32 + g * 8);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    std::uint32_t f0[4], f1[4];
                    mx::f16x2_from_e2m1x8(w0[g], f0);
                    mx::f16x2_from_e2m1x8(w1[g], f1);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xf  = __bfloat1622float2(x2[j]);
                        const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&f0[j]));
                        const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&f1[j]));
                        d0               = fmaf(xf.x, wf0.x, fmaf(xf.y, wf0.y, d0));
                        d1               = fmaf(xf.x, wf1.x, fmaf(xf.y, wf1.y, d1));
                    }
                }
                a0 = fmaf(d0, (half == 0) ? s0.x : s0.y, a0);
                a1 = fmaf(d1, (half == 0) ? s1.x : s1.y, a1);
            }

            if (next_in_row || (has_nx && lane < k_blocks)) {
                c0 = c0_n;
                c1 = c1_n;
                s0 = s0_n;
                s1 = s1_n;
            }
        };

        if (k_blocks == 96) {
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                body_pass(lane + pass * 32, pass < 2);
            }
        } else {
            for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
                body_pass(kb, kb + 32 < k_blocks);
            }
        }

        const float v0        = warp_sum(a0) * __ldg(w.row_scales + rA);
        const float v1        = r1_ok ? (warp_sum(a1) * __ldg(w.row_scales + rB)) : -CUDART_INF_F;
        const std::int32_t g0 = (id_map != nullptr) ? __ldg(id_map + rA) : (vocab_offset + rA);
        const std::int32_t g1 =
            r1_ok ? ((id_map != nullptr) ? __ldg(id_map + rB) : (vocab_offset + rB)) : 0;
        if (lane == batch_cnt) buf = mtp_sort_key(v0, g0);
        if (lane == batch_cnt + 1) buf = r1_ok ? mtp_sort_key(v1, g1) : 0ull;
        batch_cnt += 2;
        if (batch_cnt == 32) {
            top32     = mtp_warp_merge_top32(top32, mtp_warp_bitonic_sort_desc(buf, lane), lane);
            buf       = 0ull;
            batch_cnt = 0;
        }
    }
    if (batch_cnt > 0) {
        top32 = mtp_warp_merge_top32(top32, mtp_warp_bitonic_sort_desc(buf, lane), lane);
    }

    __shared__ unsigned long long st[kLocalWarps][32];
    st[warp][lane] = top32;
    __syncthreads();
    if (warp == 0) {
        unsigned long long m = st[0][lane];
#pragma unroll
        for (int wi = 1; wi < kLocalWarps; ++wi) {
            m = mtp_warp_merge_top32(m, st[wi][lane], lane);
        }
        cta_top32[static_cast<std::size_t>(blockIdx.x) * 32 + lane] = m;
    }
}

__global__ __launch_bounds__(256) void mtp_topk32_merge_1cta_kernel(
    const unsigned long long* __restrict__ cta_top32, std::int32_t num_ctas, std::int32_t v_local,
    LocalTopKEntry* __restrict__ out_topk) {
    pdl_wait();
    pdl_trigger();
    cta_top32      = pdl_coherent(cta_top32);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    unsigned long long best = 0ull;
    for (int c = warp; c < num_ctas; c += 8) {
        best = mtp_warp_merge_top32(best, cta_top32[static_cast<std::size_t>(c) * 32 + lane], lane);
    }
    __shared__ unsigned long long st[8][32];
    st[warp][lane] = best;
    __syncthreads();
    if (warp == 0) {
        unsigned long long m = st[0][lane];
#pragma unroll
        for (int wi = 1; wi < 8; ++wi) {
            m = mtp_warp_merge_top32(m, st[wi][lane], lane);
        }
        LocalTopKEntry entry;
        if (lane < v_local && m != 0ull) {
            entry.logit    = mtp_ordered_to_float(static_cast<std::uint32_t>(m >> 32));
            entry.token_id = static_cast<std::int32_t>(0xFFFFFFFFu - static_cast<std::uint32_t>(m));
        } else {
            entry.logit    = -CUDART_INF_F;
            entry.token_id = INT_MAX;
        }
        out_topk[lane] = entry;
    }
}

// 128-CTA x 8-warp BF16 Tensor Core MMA Fused Batched NVFP4 MTP lm_head + Exact Top-32 (2 <= T <= 16).
// Reads cold lm_head weights ONCE across all T tokens with L1::no_allocate (preserving hot MTP
// layer weights in GB10's 24 MiB L2!), eliminates ws.logits DRAM round-trip & head_verify_topk!
// SmallTokens=true (tokens <= 8) halves SMEM (2x CTA occupancy) and halves accumulator FMAs.
template <bool SmallTokens>
__global__ __launch_bounds__(256) void mtp_lm_head_fused_topk32_batched_kernel(
    const __nv_bfloat16* __restrict__ x, Nvfp4Weight w, std::int32_t tokens,
    std::int32_t vocab_offset, const std::int32_t* __restrict__ id_map,
    unsigned long long* __restrict__ cta_top32) {
    constexpr int kLocalWarps = 8;
    constexpr int kRowCap     = SmallTokens ? 8 : 16;
    const int tid             = static_cast<int>(threadIdx.x);
    const int warp            = tid >> 5;
    const int lane            = tid & 31;
    const int group_id        = lane >> 2;
    const int thr_in_g        = lane & 3;
    pdl_trigger();

    const std::int32_t k_blocks = w.k >> 5;
    const std::int32_t stride   = static_cast<std::int32_t>(gridDim.x) * (kLocalWarps * 8);
    const std::int32_t r_start  = static_cast<std::int32_t>(blockIdx.x) * (kLocalWarps * 8);

    struct Nvfp4Reg {
        std::uint32_t codes;
        float sc0;
        float sc1;
    };
    auto load_b = [&](std::int32_t b_row, std::int32_t kb) -> Nvfp4Reg {
        Nvfp4Reg r{0u, 0.0f, 0.0f};
        if (b_row < w.n && kb < k_blocks) {
            const std::int64_t row64 = b_row;
            r.codes = mtp_ld_stream_u1(
                w.codes + row64 * (w.k >> 1) + static_cast<std::int64_t>(kb) * 16 + thr_in_g * 4);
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

    // Preload tile-0 kb=0 weights ahead of pdl_wait()!
    Nvfp4Reg b_first{0u, 0.0f, 0.0f};
    if (r_start < w.n) {
        b_first = load_b(r_start + warp * 8 + group_id, 0);
    }

    pdl_wait();
    x = pdl_coherent(x);

    __shared__ alignas(16) std::uint8_t sA[2][kRowCap][64];
    __shared__ float s_logits[kRowCap][64];
    __shared__ unsigned long long s_top32[kRowCap][32];

    for (int t = warp; t < tokens; t += kLocalWarps) {
        s_top32[t][lane] = 0ull;
    }

    auto load_sa = [&](int buf, std::int32_t kb) {
        if (tid < kRowCap * 4) {
            const int r           = tid >> 2;
            const std::int32_t k0 = kb << 5;
            const int c_elems     = (tid & 3) * 8;
            const int c_bytes     = (tid & 3) * 16;
            const uint4 v         = (r < tokens && k0 < w.k)
                                        ? *reinterpret_cast<const uint4*>(
                                              x + static_cast<std::int64_t>(r) * w.k + k0 + c_elems)
                                        : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[buf][r][mtp_swiz16(r, c_bytes)]) = v;
        }
    };

    for (std::int32_t r_cta = r_start; r_cta < w.n; r_cta += stride) {
        const std::int32_t n_base = r_cta + warp * 8;
        const std::int32_t b_row  = n_base + group_id;
        Nvfp4Reg b_cur            = (r_cta == r_start) ? b_first : load_b(b_row, 0);
        load_sa(0, 0);
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int buf      = 0;
        for (std::int32_t kb = 0; kb < k_blocks; ++kb) {
            const bool has_next = (kb + 1 < k_blocks);
            Nvfp4Reg b_nx{0u, 0.0f, 0.0f};
            if (has_next) {
                b_nx = load_b(b_row, kb + 1);
                load_sa(buf ^ 1, kb + 1);
            }

            std::uint32_t f16[4];
            mx::f16x2_from_e2m1x8(b_cur.codes, f16);
            const std::uint32_t u0 = mtp_h2_to_bf2(f16[0]);
            const std::uint32_t u1 = mtp_h2_to_bf2(f16[1]);
            const std::uint32_t u2 = mtp_h2_to_bf2(f16[2]);
            const std::uint32_t u3 = mtp_h2_to_bf2(f16[3]);

            std::uint32_t b0_k0, b1_k0, b0_k1, b1_k1;
            mtp_transpose_4x4_u32(u0, u1, u2, u3, thr_in_g, b0_k0, b1_k0, b0_k1, b1_k1);

            const float sc0_n0 = __shfl_sync(0xffffffffu, b_cur.sc0, (thr_in_g * 2) * 4);
            const float sc0_n1 = __shfl_sync(0xffffffffu, b_cur.sc0, (thr_in_g * 2 + 1) * 4);
            const float sc1_n0 = __shfl_sync(0xffffffffu, b_cur.sc1, (thr_in_g * 2) * 4);
            const float sc1_n1 = __shfl_sync(0xffffffffu, b_cur.sc1, (thr_in_g * 2 + 1) * 4);

            const int a_r  = SmallTokens ? (lane & 7) : (lane & 15);
            const int a_c0 = (lane >> 4) * 16;
            const int a_c1 = 32 + a_c0;
            std::uint32_t a0, a1, a2, a3;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            ldmatrix_x4(a0, a1, a2, a3, smem_addr(&sA[buf][a_r][mtp_swiz16(a_r, a_c0)]));
            mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k0, b1_k0);
            acc[0] = fmaf(d0, sc0_n0, acc[0]);
            acc[1] = fmaf(d1, sc0_n1, acc[1]);
            if constexpr (!SmallTokens) {
                acc[2] = fmaf(d2, sc0_n0, acc[2]);
                acc[3] = fmaf(d3, sc0_n1, acc[3]);
            }

            d0 = 0.0f;
            d1 = 0.0f;
            d2 = 0.0f;
            d3 = 0.0f;
            ldmatrix_x4(a0, a1, a2, a3, smem_addr(&sA[buf][a_r][mtp_swiz16(a_r, a_c1)]));
            mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k1, b1_k1);
            acc[0] = fmaf(d0, sc1_n0, acc[0]);
            acc[1] = fmaf(d1, sc1_n1, acc[1]);
            if constexpr (!SmallTokens) {
                acc[2] = fmaf(d2, sc1_n0, acc[2]);
                acc[3] = fmaf(d3, sc1_n1, acc[3]);
            }

            if (has_next) {
                b_cur = b_nx;
                __syncthreads();
                buf ^= 1;
            }
        }

        const std::int32_t n0 = n_base + thr_in_g * 2;
        const std::int32_t n1 = n0 + 1;
        const float rsc0      = (n0 < w.n) ? __ldg(w.row_scales + n0) : 0.0f;
        const float rsc1      = (n1 < w.n) ? __ldg(w.row_scales + n1) : 0.0f;
        const int ln0         = warp * 8 + thr_in_g * 2;
        const int ln1         = ln0 + 1;
        const int m0          = group_id;
        if (m0 < tokens) {
            s_logits[m0][ln0] = (n0 < w.n) ? (acc[0] * rsc0) : -CUDART_INF_F;
            s_logits[m0][ln1] = (n1 < w.n) ? (acc[1] * rsc1) : -CUDART_INF_F;
        }
        if constexpr (!SmallTokens) {
            const int m1 = group_id + 8;
            if (m1 < tokens) {
                s_logits[m1][ln0] = (n0 < w.n) ? (acc[2] * rsc0) : -CUDART_INF_F;
                s_logits[m1][ln1] = (n1 < w.n) ? (acc[3] * rsc1) : -CUDART_INF_F;
            }
        }
        __syncthreads();

        for (int t = warp; t < tokens; t += kLocalWarps) {
            unsigned long long top = s_top32[t][lane];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int c            = half * 32 + lane;
                const std::int32_t row = r_cta + c;
                unsigned long long key = 0ull;
                if (row < w.n) {
                    const std::int32_t gid =
                        (id_map != nullptr) ? __ldg(id_map + row) : (vocab_offset + row);
                    key = mtp_sort_key(s_logits[t][c], gid);
                }
                top = mtp_warp_merge_top32(top, mtp_warp_bitonic_sort_desc(key, lane), lane);
            }
            s_top32[t][lane] = top;
        }
        __syncthreads();
    }

    for (int t = warp; t < tokens; t += kLocalWarps) {
        cta_top32[(static_cast<std::size_t>(t) * gridDim.x + blockIdx.x) * 32 + lane] =
            s_top32[t][lane];
    }
}

__global__ __launch_bounds__(256) void mtp_topk32_merge_batched_kernel(
    const unsigned long long* __restrict__ cta_top32, std::int32_t num_ctas, std::int32_t v_local,
    LocalTopKEntry* __restrict__ out_topk) {
    pdl_wait();
    pdl_trigger();
    cta_top32      = pdl_coherent(cta_top32);
    const int t    = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const unsigned long long* row_cta =
        cta_top32 + static_cast<std::size_t>(t) * static_cast<std::size_t>(num_ctas) * 32u;
    unsigned long long best = 0ull;
    for (int c = warp; c < num_ctas; c += 8) {
        best = mtp_warp_merge_top32(best, row_cta[static_cast<std::size_t>(c) * 32u + lane], lane);
    }
    __shared__ unsigned long long st[8][32];
    st[warp][lane] = best;
    __syncthreads();
    if (warp == 0) {
        unsigned long long m = st[0][lane];
#pragma unroll
        for (int wi = 1; wi < 8; ++wi) {
            m = mtp_warp_merge_top32(m, st[wi][lane], lane);
        }
        LocalTopKEntry entry;
        if (lane < v_local && m != 0ull) {
            entry.logit    = mtp_ordered_to_float(static_cast<std::uint32_t>(m >> 32));
            entry.token_id = static_cast<std::int32_t>(0xFFFFFFFFu - static_cast<std::uint32_t>(m));
        } else {
            entry.logit    = -CUDART_INF_F;
            entry.token_id = INT_MAX;
        }
        out_topk[static_cast<std::size_t>(t) * 32u + lane] = entry;
    }
}

// L2-cached BF16 Tensor Core MMA for hot reused MTP NVFP4 weights at 9 <= T <= 16.
template <int RowWarps, int KSplit, bool Relu2>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void mtp_nvfp4_cached_mma_kernel(
    const __nv_bfloat16* __restrict__ x, Nvfp4Weight w, std::int32_t live_tokens,
    float clamp_scale, __nv_bfloat16* __restrict__ out) {
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int row_warp   = warp / KSplit;
    const int k_slice    = warp % KSplit;
    const int tid_in_ks  = row_warp * 32 + lane;
    const int group_id   = lane >> 2;
    const int thr_in_g   = lane & 3;
    const int cta_n_base = static_cast<int>(blockIdx.x) * RowWarps * 8;
    const int n_base     = cta_n_base + row_warp * 8;

    pdl_trigger();

    const int b_row             = n_base + group_id;
    const bool b_valid          = (b_row < w.n);
    const std::int32_t k_step   = KSplit * 32;
    const std::int32_t num_iter = (w.k + k_step - 1) / k_step;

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
            r.codes = mtp_ld_cached_u1(
                w.codes + row64 * (w.k >> 1) + static_cast<std::int64_t>(kb) * 16 + thr_in_g * 4);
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

    union SmemMtpMma {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][16][64];
        } k;
        float red[RowWarps][16][8];
    };
    __shared__ SmemMtpMma smem;

    auto load_sa = [&](int buf, std::int32_t k0) {
        const bool k_ok = (k0 < w.k);
#pragma unroll
        for (int i = tid_in_ks; i < 64; i += RowWarps * 32) {
            const int r       = i >> 2;
            const int c_elems = (i & 3) * 8;
            const int c_bytes = (i & 3) * 16;
            const uint4 v     = (k_ok && r < live_tokens)
                                    ? *reinterpret_cast<const uint4*>(
                                          x + static_cast<std::int64_t>(r) * w.k + k0 + c_elems)
                                    : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.k.sA[buf][k_slice][r][mtp_swiz16(r, c_bytes)]) = v;
        }
    };

    load_sa(0, k0_init);
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int buf      = 0;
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
            const std::uint32_t u0 = mtp_h2_to_bf2(f16[0]);
            const std::uint32_t u1 = mtp_h2_to_bf2(f16[1]);
            const std::uint32_t u2 = mtp_h2_to_bf2(f16[2]);
            const std::uint32_t u3 = mtp_h2_to_bf2(f16[3]);

            std::uint32_t b0_k0, b1_k0, b0_k1, b1_k1;
            mtp_transpose_4x4_u32(u0, u1, u2, u3, thr_in_g, b0_k0, b1_k0, b0_k1, b1_k1);

            const float sc0_n0 = __shfl_sync(0xffffffffu, b_cur.sc0, (thr_in_g * 2) * 4);
            const float sc0_n1 = __shfl_sync(0xffffffffu, b_cur.sc0, (thr_in_g * 2 + 1) * 4);
            const float sc1_n0 = __shfl_sync(0xffffffffu, b_cur.sc1, (thr_in_g * 2) * 4);
            const float sc1_n1 = __shfl_sync(0xffffffffu, b_cur.sc1, (thr_in_g * 2 + 1) * 4);

            const int a_r  = lane & 15;
            const int a_c0 = (lane >> 4) * 16;
            const int a_c1 = 32 + a_c0;
            std::uint32_t a0, a1, a2, a3;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            ldmatrix_x4(a0, a1, a2, a3,
                        smem_addr(&smem.k.sA[buf][k_slice][a_r][mtp_swiz16(a_r, a_c0)]));
            mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k0, b1_k0);
            acc[0] = fmaf(d0, sc0_n0, acc[0]);
            acc[1] = fmaf(d1, sc0_n1, acc[1]);
            acc[2] = fmaf(d2, sc0_n0, acc[2]);
            acc[3] = fmaf(d3, sc0_n1, acc[3]);

            d0 = 0.0f;
            d1 = 0.0f;
            d2 = 0.0f;
            d3 = 0.0f;
            ldmatrix_x4(a0, a1, a2, a3,
                        smem_addr(&smem.k.sA[buf][k_slice][a_r][mtp_swiz16(a_r, a_c1)]));
            mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_k1, b1_k1);
            acc[0] = fmaf(d0, sc1_n0, acc[0]);
            acc[1] = fmaf(d1, sc1_n1, acc[1]);
            acc[2] = fmaf(d2, sc1_n0, acc[2]);
            acc[3] = fmaf(d3, sc1_n1, acc[3]);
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
    const auto store_val = [&](int n, int m, float v) {
        const float y = Relu2 ? mx::clamped_relu2_f32(v, clamp_scale) : v;
        out[static_cast<std::int64_t>(m) * w.n + n] = __float2bfloat16_rn(y);
    };

    if constexpr (KSplit == 1) {
        const int m0 = group_id;
        const int m1 = group_id + 8;
        if (m0 < live_tokens) {
            if (n0 < w.n) store_val(n0, m0, acc[0] * rsc0);
            if (n1 < w.n) store_val(n1, m0, acc[1] * rsc1);
        }
        if (m1 < live_tokens) {
            if (n0 < w.n) store_val(n0, m1, acc[2] * rsc0);
            if (n1 < w.n) store_val(n1, m1, acc[3] * rsc1);
        }
    } else {
        static_assert(KSplit == 2);
        __syncthreads();
        if (k_slice == 1) {
            smem.red[row_warp][group_id][thr_in_g * 2]         = acc[0];
            smem.red[row_warp][group_id][thr_in_g * 2 + 1]     = acc[1];
            smem.red[row_warp][group_id + 8][thr_in_g * 2]     = acc[2];
            smem.red[row_warp][group_id + 8][thr_in_g * 2 + 1] = acc[3];
        }
        __syncthreads();
        if (k_slice == 0) {
            const int m0 = group_id;
            const int m1 = group_id + 8;
            if (m0 < live_tokens) {
                if (n0 < w.n) {
                    store_val(n0, m0, (acc[0] + smem.red[row_warp][group_id][thr_in_g * 2]) * rsc0);
                }
                if (n1 < w.n) {
                    store_val(n1, m0,
                              (acc[1] + smem.red[row_warp][group_id][thr_in_g * 2 + 1]) * rsc1);
                }
            }
            if (m1 < live_tokens) {
                if (n0 < w.n) {
                    store_val(n0, m1,
                              (acc[2] + smem.red[row_warp][group_id + 8][thr_in_g * 2]) * rsc0);
                }
                if (n1 < w.n) {
                    store_val(n1, m1,
                              (acc[3] + smem.red[row_warp][group_id + 8][thr_in_g * 2 + 1]) * rsc1);
                }
            }
        }
    }
}

// Persistent 96-CTA x 256t contiguous-row strided L2-cached NVFP4 GEMV with cross-row
// double-buffered prefetch for T=3..4 (eliminates 75% of CTA startup/drain waves on hot L2!).
template <int Tokens, bool Relu2>
__global__ __launch_bounds__(256) void mtp_nvfp4_cached_pers_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, Nvfp4Weight w, float clamp_scale,
    __nv_bfloat16* __restrict__ out) {
    constexpr int kLocalWarps = 8;
    const int warp            = static_cast<int>(threadIdx.x) >> 5;
    const int lane            = static_cast<int>(threadIdx.x) & 31;
    pdl_trigger();

    const std::int32_t k_blocks = w.k >> 5;
    const std::int32_t gw       = static_cast<std::int32_t>(blockIdx.x) * kLocalWarps + warp;
    const std::int32_t stride   = static_cast<std::int32_t>(gridDim.x) * kLocalWarps * 2;
    const std::int32_t r_start  = gw * 2;

    auto ld_c = [&](std::int32_t row, std::int32_t kb) -> uint4 {
        return mtp_ld_cached_u4(w.codes + static_cast<std::int64_t>(row) * (w.k >> 1) + kb * 16);
    };
    auto ld_s = [&](std::int32_t row, std::int32_t kb) -> std::uint16_t {
        return __ldg(reinterpret_cast<const std::uint16_t*>(
            w.scales + static_cast<std::int64_t>(row) * (w.k >> 4) + kb * 2));
    };

    uint4 c0{}, c1{};
    std::uint16_t s0 = 0u, s1 = 0u;
    if (r_start < w.n && lane < k_blocks) {
        const std::int32_t rA = r_start;
        const std::int32_t rB = min(r_start + 1, w.n - 1);
        c0                    = ld_c(rA, lane);
        c1                    = ld_c(rB, lane);
        s0                    = ld_s(rA, lane);
        s1                    = ld_s(rB, lane);
    }

    pdl_wait();
    x = pdl_coherent(x);

    for (std::int32_t r0 = r_start; r0 < w.n; r0 += stride) {
        const std::int32_t rA  = r0;
        const std::int32_t rB  = min(r0 + 1, w.n - 1);
        const bool r1_ok       = (r0 + 1 < w.n);
        const std::int32_t nr0 = r0 + stride;
        const bool has_nx      = (nr0 < w.n);
        const std::int32_t nrA = min(nr0, w.n - 1);
        const std::int32_t nrB = min(nr0 + 1, w.n - 1);

        float a0[Tokens], a1[Tokens];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            a0[t] = 0.0f;
            a1[t] = 0.0f;
        }

        auto body_pass = [&](std::int32_t kb, bool next_in_row) {
            uint4 c0_n{}, c1_n{};
            std::uint16_t s0_n = 0u, s1_n = 0u;
            if (next_in_row) {
                c0_n = ld_c(rA, kb + 32);
                c1_n = ld_c(rB, kb + 32);
                s0_n = ld_s(rA, kb + 32);
                s1_n = ld_s(rB, kb + 32);
            } else if (has_nx && lane < k_blocks) {
                c0_n = ld_c(nrA, lane);
                c1_n = ld_c(nrB, lane);
                s0_n = ld_s(nrA, lane);
                s1_n = ld_s(nrB, lane);
            }

            const std::uint32_t sf0_u = mx::f16x2_from_e4m3x2(s0);
            const std::uint32_t sf1_u = mx::f16x2_from_e4m3x2(s1);
            const float2 sf0          = __half22float2(*reinterpret_cast<const __half2*>(&sf0_u));
            const float2 sf1          = __half22float2(*reinterpret_cast<const __half2*>(&sf1_u));

            const std::uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
            const std::uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float d0[Tokens], d1[Tokens];
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    d0[t] = 0.0f;
                    d1[t] = 0.0f;
                }
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int g = half * 2 + sub;
                    std::uint32_t f0[4], f1[4];
                    mx::f16x2_from_e2m1x8(w0[g], f0);
                    mx::f16x2_from_e2m1x8(w1[g], f1);
#pragma unroll
                    for (int t = 0; t < Tokens; ++t) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(
                            x + static_cast<std::int64_t>(t) * w.k + kb * 32 + g * 8);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 xf  = __bfloat1622float2(x2[j]);
                            const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&f0[j]));
                            const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&f1[j]));
                            d0[t]            = fmaf(xf.x, wf0.x, fmaf(xf.y, wf0.y, d0[t]));
                            d1[t]            = fmaf(xf.x, wf1.x, fmaf(xf.y, wf1.y, d1[t]));
                        }
                    }
                }
                const float sc0 = (half == 0) ? sf0.x : sf0.y;
                const float sc1 = (half == 0) ? sf1.x : sf1.y;
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    a0[t] = fmaf(d0[t], sc0, a0[t]);
                    a1[t] = fmaf(d1[t], sc1, a1[t]);
                }
            }
            if (next_in_row || (has_nx && lane < k_blocks)) {
                c0 = c0_n;
                c1 = c1_n;
                s0 = s0_n;
                s1 = s1_n;
            }
        };

        if (k_blocks == 96) {
#pragma unroll
            for (int p = 0; p < 3; ++p) body_pass(lane + p * 32, p < 2);
        } else if (k_blocks == 64) {
#pragma unroll
            for (int p = 0; p < 2; ++p) body_pass(lane + p * 32, p < 1);
        } else {
            for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
                body_pass(kb, kb + 32 < k_blocks);
            }
        }

        const float rs0 = __ldg(w.row_scales + rA);
        const float rs1 = r1_ok ? __ldg(w.row_scales + rB) : 0.0f;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float tot0 = warp_sum(a0[t]) * rs0;
            const float tot1 = warp_sum(a1[t]) * rs1;
            if (lane == 0) {
                const float v0 = Relu2 ? mx::clamped_relu2_f32(tot0, clamp_scale) : tot0;
                out[static_cast<std::int64_t>(t) * w.n + rA] = __float2bfloat16_rn(v0);
                if (r1_ok) {
                    const float v1 = Relu2 ? mx::clamped_relu2_f32(tot1, clamp_scale) : tot1;
                    out[static_cast<std::int64_t>(t) * w.n + rB] = __float2bfloat16_rn(v1);
                }
            }
        }
    }
}

// Persistent 96-CTA x 256t contiguous-row strided fused NVFP4 + LBF12/BF16 GEMV for T=3..4.
template <int Tokens, bool BfPacked>
__global__ __launch_bounds__(256) void mtp_nvfp4_plus_bf16_pers_gemv_kernel(
    const __nv_bfloat16* __restrict__ x_fp4, Nvfp4Weight w_fp4,
    const __nv_bfloat16* __restrict__ x_bf, Bf16Weight w_bf, __nv_bfloat16* __restrict__ out) {
    constexpr int kLocalWarps = 8;
    const int warp            = static_cast<int>(threadIdx.x) >> 5;
    const int lane            = static_cast<int>(threadIdx.x) & 31;
    pdl_trigger();

    const std::int32_t k_blocks = w_fp4.k >> 5;
    const std::int32_t gw       = static_cast<std::int32_t>(blockIdx.x) * kLocalWarps + warp;
    const std::int32_t stride   = static_cast<std::int32_t>(gridDim.x) * kLocalWarps * 2;
    const std::int32_t r_start  = gw * 2;

    auto ld_c = [&](std::int32_t row, std::int32_t kb) -> uint4 {
        return mtp_ld_cached_u4(w_fp4.codes + static_cast<std::int64_t>(row) * (w_fp4.k >> 1) +
                                kb * 16);
    };
    auto ld_s = [&](std::int32_t row, std::int32_t kb) -> std::uint16_t {
        return __ldg(reinterpret_cast<const std::uint16_t*>(
            w_fp4.scales + static_cast<std::int64_t>(row) * (w_fp4.k >> 4) + kb * 2));
    };

    uint4 c0{}, c1{};
    std::uint16_t s0 = 0u, s1 = 0u;
    if (r_start < w_fp4.n && lane < k_blocks) {
        const std::int32_t rA = r_start;
        const std::int32_t rB = min(r_start + 1, w_fp4.n - 1);
        c0                    = ld_c(rA, lane);
        c1                    = ld_c(rB, lane);
        s0                    = ld_s(rA, lane);
        s1                    = ld_s(rB, lane);
    }

    pdl_wait();
    x_fp4 = pdl_coherent(x_fp4);
    x_bf  = pdl_coherent(x_bf);

    const std::int32_t bf_k    = w_bf.k;
    const std::int32_t bf_blks = bf_k >> 5;
    const std::int32_t bf_half = bf_k >> 1;

    for (std::int32_t r0 = r_start; r0 < w_fp4.n; r0 += stride) {
        const std::int32_t rA  = r0;
        const std::int32_t rB  = min(r0 + 1, w_fp4.n - 1);
        const bool r1_ok       = (r0 + 1 < w_fp4.n);
        const std::int32_t nr0 = r0 + stride;
        const bool has_nx      = (nr0 < w_fp4.n);
        const std::int32_t nrA = min(nr0, w_fp4.n - 1);
        const std::int32_t nrB = min(nr0 + 1, w_fp4.n - 1);

        float a0[Tokens], a1[Tokens], u0[Tokens], u1[Tokens];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            a0[t] = 0.0f;
            a1[t] = 0.0f;
            u0[t] = 0.0f;
            u1[t] = 0.0f;
        }

        auto body_pass = [&](std::int32_t kb, bool next_in_row) {
            uint4 c0_n{}, c1_n{};
            std::uint16_t s0_n = 0u, s1_n = 0u;
            if (next_in_row) {
                c0_n = ld_c(rA, kb + 32);
                c1_n = ld_c(rB, kb + 32);
                s0_n = ld_s(rA, kb + 32);
                s1_n = ld_s(rB, kb + 32);
            } else if (has_nx && lane < k_blocks) {
                c0_n = ld_c(nrA, lane);
                c1_n = ld_c(nrB, lane);
                s0_n = ld_s(nrA, lane);
                s1_n = ld_s(nrB, lane);
            }

            const std::uint32_t sf0_u = mx::f16x2_from_e4m3x2(s0);
            const std::uint32_t sf1_u = mx::f16x2_from_e4m3x2(s1);
            const float2 sf0          = __half22float2(*reinterpret_cast<const __half2*>(&sf0_u));
            const float2 sf1          = __half22float2(*reinterpret_cast<const __half2*>(&sf1_u));

            const std::uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
            const std::uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float d0[Tokens], d1[Tokens];
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    d0[t] = 0.0f;
                    d1[t] = 0.0f;
                }
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int g = half * 2 + sub;
                    std::uint32_t f0[4], f1[4];
                    mx::f16x2_from_e2m1x8(w0[g], f0);
                    mx::f16x2_from_e2m1x8(w1[g], f1);
#pragma unroll
                    for (int t = 0; t < Tokens; ++t) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(
                            x_fp4 + static_cast<std::int64_t>(t) * w_fp4.k + kb * 32 + g * 8);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 xf  = __bfloat1622float2(x2[j]);
                            const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&f0[j]));
                            const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&f1[j]));
                            d0[t]            = fmaf(xf.x, wf0.x, fmaf(xf.y, wf0.y, d0[t]));
                            d1[t]            = fmaf(xf.x, wf1.x, fmaf(xf.y, wf1.y, d1[t]));
                        }
                    }
                }
                const float sc0 = (half == 0) ? sf0.x : sf0.y;
                const float sc1 = (half == 0) ? sf1.x : sf1.y;
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    a0[t] = fmaf(d0[t], sc0, a0[t]);
                    a1[t] = fmaf(d1[t], sc1, a1[t]);
                }
            }
            if (next_in_row || (has_nx && lane < k_blocks)) {
                c0 = c0_n;
                c1 = c1_n;
                s0 = s0_n;
                s1 = s1_n;
            }
        };

        if (k_blocks == 64) {
#pragma unroll
            for (int p = 0; p < 2; ++p) body_pass(lane + p * 32, p < 1);
        } else {
            for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
                body_pass(kb, kb + 32 < k_blocks);
            }
        }

        for (std::int32_t kk = lane * 4; kk < bf_k; kk += 128) {
            float wv[2][4];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const std::int64_t r64 = (r == 0) ? rA : rB;
                if constexpr (BfPacked) {
                    const std::uint32_t eb = __ldg(w_bf.lbf12_ebase + r64 * bf_blks + (kk >> 5));
                    if (eb != 255u) {
                        const std::uint32_t sm = mtp_ld_stream_u1(w_bf.lbf12_sm + r64 * bf_k + kk);
                        const std::uint16_t ec =
                            mtp_ld_stream_u16(w_bf.lbf12_ec + r64 * bf_half + (kk >> 1));
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const std::uint32_t s_m = (sm >> (i * 8)) & 0xFFu;
                            const std::uint32_t d   = (ec >> (i * 4)) & 0xFu;
                            const std::uint32_t e   = (d == 15u) ? 0u : (eb - d);
                            wv[r][i]                = __uint_as_float(
                                ((s_m & 0x80u) << 24) | (e << 23) | ((s_m & 0x7Fu) << 16));
                        }
                    } else {
                        const uint2 wp = mtp_ld_stream_u2(w_bf.data + r64 * bf_k + kk);
                        const float2 a = mtp_bf16x2_to_f2(wp.x);
                        const float2 b = mtp_bf16x2_to_f2(wp.y);
                        wv[r][0]       = a.x;
                        wv[r][1]       = a.y;
                        wv[r][2]       = b.x;
                        wv[r][3]       = b.y;
                    }
                } else {
                    const uint2 wp = mtp_ld_stream_u2(w_bf.data + r64 * bf_k + kk);
                    const float2 a = mtp_bf16x2_to_f2(wp.x);
                    const float2 b = mtp_bf16x2_to_f2(wp.y);
                    wv[r][0]       = a.x;
                    wv[r][1]       = a.y;
                    wv[r][2]       = b.x;
                    wv[r][3]       = b.y;
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const uint2 xp = *reinterpret_cast<const uint2*>(
                    x_bf + static_cast<std::int64_t>(t) * bf_k + kk);
                const float2 xa = mtp_bf16x2_to_f2(xp.x);
                const float2 xb = mtp_bf16x2_to_f2(xp.y);
                u0[t]           = fmaf(
                    wv[0][0], xa.x,
                    fmaf(wv[0][1], xa.y, fmaf(wv[0][2], xb.x, fmaf(wv[0][3], xb.y, u0[t]))));
                u1[t] = fmaf(
                    wv[1][0], xa.x,
                    fmaf(wv[1][1], xa.y, fmaf(wv[1][2], xb.x, fmaf(wv[1][3], xb.y, u1[t]))));
            }
        }

        const float rs0 = __ldg(w_fp4.row_scales + rA);
        const float rs1 = r1_ok ? __ldg(w_fp4.row_scales + rB) : 0.0f;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float tot0 = warp_sum(a0[t]) * rs0 + warp_sum(u0[t]);
            const float tot1 = warp_sum(a1[t]) * rs1 + warp_sum(u1[t]);
            if (lane == 0) {
                out[static_cast<std::int64_t>(t) * w_fp4.n + rA] = __float2bfloat16_rn(tot0);
                if (r1_ok) {
                    out[static_cast<std::int64_t>(t) * w_fp4.n + rB] = __float2bfloat16_rn(tot1);
                }
            }
        }
    }
}

template <int Tokens>
void launch_mtp_nvfp4_cached_t(const __nv_bfloat16* x, const Nvfp4Weight& w,
                               const LinearEpilogueParams& ep, cudaStream_t stream) {
    auto* out = static_cast<__nv_bfloat16*>(ep.out);
    if constexpr (Tokens >= 3 && Tokens <= 4) {
        const std::int32_t max_ctas = div_up(w.n, 16);
        const dim3 grid(static_cast<unsigned int>(
            (max_ctas < kMtpGemvPersCtas) ? max_ctas : kMtpGemvPersCtas));
        if (ep.kind == LinearEpilogue::ClampedRelu2) {
            CUDA_CHECK(pdl_launch(mtp_nvfp4_cached_pers_gemv_kernel<Tokens, true>, grid, dim3(256),
                                  0, stream, x, w, ep.clamp_scale, out));
        } else {
            CUDA_CHECK(pdl_launch(mtp_nvfp4_cached_pers_gemv_kernel<Tokens, false>, grid, dim3(256),
                                  0, stream, x, w, ep.clamp_scale, out));
        }
        return;
    }
    constexpr int kR = (Tokens <= 4) ? 2 : 1;
    const dim3 grid(static_cast<unsigned int>(div_up(w.n, 4 * kR)));
    if (ep.kind == LinearEpilogue::ClampedRelu2) {
        CUDA_CHECK(pdl_launch(mtp_nvfp4_cached_gemv_kernel<Tokens, kR, true>, grid, dim3(128), 0,
                              stream, x, w, ep.clamp_scale, out));
    } else {
        CUDA_CHECK(pdl_launch(mtp_nvfp4_cached_gemv_kernel<Tokens, kR, false>, grid, dim3(128), 0,
                              stream, x, w, ep.clamp_scale, out));
    }
}

template <int Tokens>
void launch_mtp_nvfp4_plus_bf16_t(const __nv_bfloat16* x_fp4, const Nvfp4Weight& w_fp4,
                                  const __nv_bfloat16* x_bf, const Bf16Weight& w_bf,
                                  __nv_bfloat16* out, cudaStream_t stream) {
    const bool packed = w_bf.has_lbf12() && (w_bf.k & 31) == 0;
    if constexpr (Tokens >= 3 && Tokens <= 4) {
        const std::int32_t max_ctas = div_up(w_fp4.n, 16);
        const dim3 grid(static_cast<unsigned int>(
            (max_ctas < kMtpGemvPersCtas) ? max_ctas : kMtpGemvPersCtas));
        if (packed) {
            CUDA_CHECK(pdl_launch(mtp_nvfp4_plus_bf16_pers_gemv_kernel<Tokens, true>, grid,
                                  dim3(256), 0, stream, x_fp4, w_fp4, x_bf, w_bf, out));
        } else {
            CUDA_CHECK(pdl_launch(mtp_nvfp4_plus_bf16_pers_gemv_kernel<Tokens, false>, grid,
                                  dim3(256), 0, stream, x_fp4, w_fp4, x_bf, w_bf, out));
        }
        return;
    }
    constexpr int kR = (Tokens <= 4) ? 2 : 1;
    const dim3 grid(static_cast<unsigned int>(div_up(w_fp4.n, 4 * kR)));
    if (packed) {
        CUDA_CHECK(pdl_launch(mtp_nvfp4_plus_bf16_gemv_kernel<Tokens, kR, true>, grid, dim3(128), 0,
                              stream, x_fp4, w_fp4, x_bf, w_bf, out));
    } else {
        CUDA_CHECK(pdl_launch(mtp_nvfp4_plus_bf16_gemv_kernel<Tokens, kR, false>, grid, dim3(128),
                              0, stream, x_fp4, w_fp4, x_bf, w_bf, out));
    }
}

}  // namespace

void mtp_rms_norm(const __nv_bfloat16* x, const float* weight, std::int32_t T,
                  __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(mtp_rms_norm_kernel, dim3(static_cast<unsigned int>(T)), dim3(kThreads),
                          0, stream, x, weight, out, kH, 0));
}

void mtp_add_rms_norm(__nv_bfloat16* residual, const __nv_bfloat16* update,
                      const __nv_bfloat16* extra_update, const float* weight, std::int32_t T,
                      __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(mtp_add_rms_norm_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(kThreads), 0, stream, residual, update, extra_update, weight, out));
}

void mtp_prepare_input(const __nv_bfloat16* embed, const __nv_bfloat16* hidden,
                       const float* norm_e, const float* norm_h, std::int32_t T,
                       std::int32_t tp_size, std::int32_t tp_rank, __nv_bfloat16* out,
                       cudaStream_t stream) {
    if (T <= 0) return;
    if (tp_size == 1) {
        CUDA_CHECK(pdl_launch(mtp_rms_norm_kernel, dim3(static_cast<unsigned int>(T)),
                              dim3(kThreads), 0, stream, embed, norm_e, out, 2 * kH, 0));
        CUDA_CHECK(pdl_launch(mtp_rms_norm_kernel, dim3(static_cast<unsigned int>(T)),
                              dim3(kThreads), 0, stream, hidden, norm_h, out, 2 * kH, kH));
    } else if (tp_rank == 0) {
        CUDA_CHECK(pdl_launch(mtp_rms_norm_kernel, dim3(static_cast<unsigned int>(T)),
                              dim3(kThreads), 0, stream, embed, norm_e, out, kH, 0));
    } else {
        CUDA_CHECK(pdl_launch(mtp_rms_norm_kernel, dim3(static_cast<unsigned int>(T)),
                              dim3(kThreads), 0, stream, hidden, norm_h, out, kH, 0));
    }
}

void mtp_embed_gather_prepare_input(const __nv_bfloat16* emb_table, const std::int32_t* tokens,
                                    const __nv_bfloat16* hidden, const float* norm_e,
                                    const float* norm_h, std::int32_t T, std::int32_t tp_size,
                                    std::int32_t tp_rank, __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    if (tp_size == 1) {
        CUDA_CHECK(pdl_launch(mtp_embed_gather_rms_norm_kernel<true>,
                              dim3(static_cast<unsigned int>(T), 2u), dim3(kThreads), 0, stream,
                              emb_table, tokens, hidden, norm_e, norm_h, out, 2 * kH));
    } else if (tp_rank == 0) {
        CUDA_CHECK(pdl_launch(mtp_embed_gather_rms_norm_kernel<false>,
                              dim3(static_cast<unsigned int>(T)), dim3(kThreads), 0, stream,
                              emb_table, tokens, nullptr, norm_e, nullptr, out, kH));
    } else {
        // TP=2 rank 1 never consumes embeddings — skip gather completely!
        CUDA_CHECK(pdl_launch(mtp_rms_norm_kernel, dim3(static_cast<unsigned int>(T)),
                              dim3(kThreads), 0, stream, hidden, norm_h, out, kH, 0));
    }
}

void mtp_nvfp4_cached_gemv(const __nv_bfloat16* x, std::int32_t tokens, const Nvfp4Weight& weight,
                           const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    if (tokens <= 0) return;
    if (tokens > 16 || (weight.k & 31) != 0) {
        throw std::invalid_argument("mtp_nvfp4_cached_gemv: requires tokens in [1,16] and k%32==0");
    }
    if (epilogue.kind != LinearEpilogue::StoreBf16 &&
        epilogue.kind != LinearEpilogue::ClampedRelu2) {
        throw std::invalid_argument("mtp_nvfp4_cached_gemv: only StoreBf16/ClampedRelu2 supported");
    }
    if (tokens > 8) {
        auto* out        = static_cast<__nv_bfloat16*>(epilogue.out);
        const int blocks = div_up(weight.n, 32);
        if (weight.k <= 1024) {
            if (epilogue.kind == LinearEpilogue::ClampedRelu2) {
                CUDA_CHECK(pdl_launch(mtp_nvfp4_cached_mma_kernel<4, 1, true>, dim3(blocks),
                                      dim3(128), 0, stream, x, weight, tokens, epilogue.clamp_scale,
                                      out));
            } else {
                CUDA_CHECK(pdl_launch(mtp_nvfp4_cached_mma_kernel<4, 1, false>, dim3(blocks),
                                      dim3(128), 0, stream, x, weight, tokens, epilogue.clamp_scale,
                                      out));
            }
        } else {
            if (epilogue.kind == LinearEpilogue::ClampedRelu2) {
                CUDA_CHECK(pdl_launch(mtp_nvfp4_cached_mma_kernel<4, 2, true>, dim3(blocks),
                                      dim3(256), 0, stream, x, weight, tokens, epilogue.clamp_scale,
                                      out));
            } else {
                CUDA_CHECK(pdl_launch(mtp_nvfp4_cached_mma_kernel<4, 2, false>, dim3(blocks),
                                      dim3(256), 0, stream, x, weight, tokens, epilogue.clamp_scale,
                                      out));
            }
        }
        return;
    }
    switch (tokens) {
    case 1: launch_mtp_nvfp4_cached_t<1>(x, weight, epilogue, stream); return;
    case 2: launch_mtp_nvfp4_cached_t<2>(x, weight, epilogue, stream); return;
    case 3: launch_mtp_nvfp4_cached_t<3>(x, weight, epilogue, stream); return;
    case 4: launch_mtp_nvfp4_cached_t<4>(x, weight, epilogue, stream); return;
    case 5: launch_mtp_nvfp4_cached_t<5>(x, weight, epilogue, stream); return;
    case 6: launch_mtp_nvfp4_cached_t<6>(x, weight, epilogue, stream); return;
    case 7: launch_mtp_nvfp4_cached_t<7>(x, weight, epilogue, stream); return;
    case 8: launch_mtp_nvfp4_cached_t<8>(x, weight, epilogue, stream); return;
    default: break;
    }
}

void mtp_nvfp4_plus_bf16_gemv(const __nv_bfloat16* x_fp4, const Nvfp4Weight& w_fp4,
                              const __nv_bfloat16* x_bf16, const Bf16Weight& w_bf16,
                              std::int32_t tokens, __nv_bfloat16* out, cudaStream_t stream) {
    if (tokens <= 0) return;
    if (tokens > 8 || w_fp4.n != w_bf16.n || (w_fp4.k & 31) != 0 || (w_bf16.k & 3) != 0) {
        throw std::invalid_argument("mtp_nvfp4_plus_bf16_gemv: invalid tokens or dimensions");
    }
    switch (tokens) {
    case 1: launch_mtp_nvfp4_plus_bf16_t<1>(x_fp4, w_fp4, x_bf16, w_bf16, out, stream); return;
    case 2: launch_mtp_nvfp4_plus_bf16_t<2>(x_fp4, w_fp4, x_bf16, w_bf16, out, stream); return;
    case 3: launch_mtp_nvfp4_plus_bf16_t<3>(x_fp4, w_fp4, x_bf16, w_bf16, out, stream); return;
    case 4: launch_mtp_nvfp4_plus_bf16_t<4>(x_fp4, w_fp4, x_bf16, w_bf16, out, stream); return;
    case 5: launch_mtp_nvfp4_plus_bf16_t<5>(x_fp4, w_fp4, x_bf16, w_bf16, out, stream); return;
    case 6: launch_mtp_nvfp4_plus_bf16_t<6>(x_fp4, w_fp4, x_bf16, w_bf16, out, stream); return;
    case 7: launch_mtp_nvfp4_plus_bf16_t<7>(x_fp4, w_fp4, x_bf16, w_bf16, out, stream); return;
    case 8: launch_mtp_nvfp4_plus_bf16_t<8>(x_fp4, w_fp4, x_bf16, w_bf16, out, stream); return;
    default: break;
    }
}

std::size_t mtp_lm_head_topk32_workspace_bytes(std::int32_t tokens) noexcept {
    if (tokens <= 1) {
        return static_cast<std::size_t>(kMtpLmHeadFusedCtas) * 32u * sizeof(unsigned long long);
    }
    return static_cast<std::size_t>(tokens) *
           static_cast<std::size_t>(kMtpLmHeadFusedBatchedCtas) * 32u * sizeof(unsigned long long);
}

void mtp_lm_head_nvfp4_local_topk32(const __nv_bfloat16* x, const Nvfp4Weight& lm_head,
                                    std::int32_t vocab_offset, const std::int32_t* id_map,
                                    LocalTopKEntry* out_topk32, void* workspace,
                                    std::size_t workspace_bytes, cudaStream_t stream,
                                    std::int32_t tokens) {
    if (lm_head.n <= 0 || tokens <= 0) return;
    if (tokens > 16) {
        throw std::invalid_argument("mtp_lm_head_nvfp4_local_topk32: requires tokens in [1,16]");
    }
    if ((lm_head.k & 31) != 0) {
        throw std::invalid_argument("mtp_lm_head_nvfp4_local_topk32: k must be multiple of 32");
    }
    if (workspace == nullptr || workspace_bytes < mtp_lm_head_topk32_workspace_bytes(tokens)) {
        throw std::invalid_argument("mtp_lm_head_nvfp4_local_topk32: insufficient workspace");
    }
    auto* cta_ws = static_cast<unsigned long long*>(workspace);
    if (tokens == 1) {
        CUDA_CHECK(pdl_launch(mtp_lm_head_fused_topk32_kernel, dim3(kMtpLmHeadFusedCtas), dim3(256),
                              0, stream, x, lm_head, vocab_offset, id_map, cta_ws));
        CUDA_CHECK(pdl_launch(mtp_topk32_merge_1cta_kernel, dim3(1), dim3(256), 0, stream, cta_ws,
                              kMtpLmHeadFusedCtas, lm_head.n, out_topk32));
        return;
    }
    if (tokens <= 8) {
        CUDA_CHECK(pdl_launch(mtp_lm_head_fused_topk32_batched_kernel<true>,
                              dim3(kMtpLmHeadFusedBatchedCtas), dim3(256), 0, stream, x, lm_head,
                              tokens, vocab_offset, id_map, cta_ws));
    } else {
        CUDA_CHECK(pdl_launch(mtp_lm_head_fused_topk32_batched_kernel<false>,
                              dim3(kMtpLmHeadFusedBatchedCtas), dim3(256), 0, stream, x, lm_head,
                              tokens, vocab_offset, id_map, cta_ws));
    }
    CUDA_CHECK(pdl_launch(mtp_topk32_merge_batched_kernel, dim3(static_cast<unsigned int>(tokens)),
                          dim3(256), 0, stream, cta_ws, kMtpLmHeadFusedBatchedCtas, lm_head.n,
                          out_topk32));
}

void mtp_eagle3_concat_rms_norm(const __nv_bfloat16* tap0, const __nv_bfloat16* tap1,
                                const __nv_bfloat16* tap2, const float* norm0, const float* norm1,
                                const float* norm2, std::int32_t T, __nv_bfloat16* out_cat,
                                cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(
        mtp_eagle3_concat_rms_norm_kernel,
        dim3(static_cast<unsigned int>(T), static_cast<unsigned int>(dims::kEagle3Taps)),
        dim3(kThreads), 0, stream, tap0, tap1, tap2, norm0, norm1, norm2, out_cat));
}

void mtp_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out,
                  std::int64_t elems, cudaStream_t stream) {
    if (elems <= 0) return;
    if ((elems & 7) != 0) {
        throw std::invalid_argument("mtp_add_bf16: elems must be a multiple of 8");
    }
    const std::int64_t n_vec8 = elems >> 3;
    const unsigned int grid   = static_cast<unsigned int>((n_vec8 + 255) / 256);
    CUDA_CHECK(pdl_launch(mtp_add_bf16_kernel, dim3(grid), dim3(256), 0, stream, a, b, out,
                          n_vec8));
}

}  // namespace chonkengine::kernels
