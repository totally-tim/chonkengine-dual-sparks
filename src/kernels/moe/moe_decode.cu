// GPU-resident MXFP4 Shortcut Latent MoE decode/verify kernels + expert deduplication + routing +
// latent RMSNorm for Mistral 5 Nano (E=512, top_k=10, latent=768, inter=4096/2048).

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

constexpr int kE       = dims::kExperts;       // 512
constexpr int kTopK    = dims::kTopK;          // 10
constexpr int kLatent  = dims::kExpertLatent;  // 768
constexpr float kScale = dims::kRoutedScale;   // 3.16f

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

__device__ __forceinline__ uint4 ld_stream_u4(const void* p, std::uint64_t pol) {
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

__device__ __forceinline__ std::uint8_t ld_nc_u8(const void* p) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return static_cast<std::uint8_t>(v);
}

__device__ __forceinline__ std::uint16_t ld_nc_u16(const void* p) {
    std::uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_nc_u32(const void* p) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint64_t ld_nc_u64(const void* p) {
    unsigned long long v;
    asm volatile("ld.global.nc.L1::no_allocate.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return static_cast<std::uint64_t>(v);
}

// Bit-exact MXFP4-S2 W1 scale packer: [512][inter_dim][24] -> [512][inter_dim] uint64_t.
__global__ __launch_bounds__(256) void moe_pack_w1_scale_s2_kernel(
    const std::uint8_t* __restrict__ w1_scale, std::int32_t inter_dim,
    std::uint64_t* __restrict__ w1_scale_s2) {
    const std::int64_t total_rows = static_cast<std::int64_t>(kE) * inter_dim;
    const std::int64_t row        = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= total_rows) return;

    const std::uint8_t* sr = w1_scale + row * 24;
    std::uint8_t mn = sr[0];
    std::uint8_t mx = mn;
#pragma unroll
    for (int b = 1; b < 24; ++b) {
        const std::uint8_t v = sr[b];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    if (static_cast<std::uint32_t>(mx) - static_cast<std::uint32_t>(mn) > 3u) {
        w1_scale_s2[row] = (1ULL << 56);
        return;
    }
    std::uint64_t packed = static_cast<std::uint64_t>(mn);
#pragma unroll
    for (int b = 0; b < 24; ++b) {
        packed |= static_cast<std::uint64_t>(sr[b] - mn) << (8 + (b << 1));
    }
    w1_scale_s2[row] = packed;
}

__device__ __forceinline__ std::uint64_t load_w1_s2_warp(
    const std::uint64_t* __restrict__ w1_scale_s2, int e, int tile, int inter_dim, int tid) {
    if (w1_scale_s2 == nullptr) return (1ULL << 56);
    const int lane      = tid & 31;
    const int warp      = tid >> 5;
    const int warp_row0 = tile * 32 + warp * 4;
    std::uint64_t s2w_l = (1ULL << 56);
    if (lane < 4) {
        const int r = warp_row0 + lane;
        if (r < inter_dim) {
            s2w_l = ld_nc_u64(w1_scale_s2 + static_cast<std::int64_t>(e) * inter_dim + r);
        }
    }
    const unsigned lo = __shfl_sync(0xffffffffu, static_cast<unsigned>(s2w_l), lane >> 3);
    const unsigned hi = __shfl_sync(0xffffffffu, static_cast<unsigned>(s2w_l >> 32), lane >> 3);
    return static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32);
}

__device__ __forceinline__ std::uint32_t decode_w1_s2_byte(
    std::uint64_t s2w, const std::uint8_t* __restrict__ s_row, int kb) {
    if ((s2w & (1ULL << 56)) == 0ULL) {
        return static_cast<std::uint32_t>((s2w & 0xFFu) + ((s2w >> (8 + (kb << 1))) & 3u));
    }
    std::uint32_t v;
    asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(s_row + kb));
    return v;
}

__device__ __forceinline__ __half2 f16x2_from_e2m1x2(std::uint8_t packed1b) {
    std::uint32_t out;
    const std::uint16_t b16 = packed1b;
    asm("{\n"
        ".reg .b8 b0, b1;\n"
        "mov.b16 {b0, b1}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "}"
        : "=r"(out)
        : "h"(b16));
    return *reinterpret_cast<const __half2*>(&out);
}

// -----------------------------------------------------------------------------
// 0. Bit-exact load-time W2 transpose -> column-major w2_col + w2_col_scale + w2_live_mask.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(384) void moe_pack_w2_col_kernel(
    const std::uint8_t* __restrict__ w2, std::int32_t inter_dim,
    std::uint8_t* __restrict__ w2_col, std::uint32_t* __restrict__ w2_live_mask) {
    const int k          = static_cast<int>(blockIdx.x);
    const int e          = static_cast<int>(blockIdx.y);
    const int r2         = static_cast<int>(threadIdx.x);  // 0..383 (covers d = 2*r2, 2*r2+1)
    const int row_bytes  = inter_dim >> 1;
    const int k_blocks   = inter_dim >> 5;
    const int col_byte   = k >> 1;
    const int odd        = k & 1;

    const std::int64_t base0 = (static_cast<std::int64_t>(e) * kLatent + 2 * r2) * row_bytes + col_byte;
    const std::uint8_t b0    = w2[base0];
    const std::uint8_t b1    = w2[base0 + row_bytes];
    const std::uint8_t nib0  = odd ? (b0 >> 4) : (b0 & 0xFu);
    const std::uint8_t nib1  = odd ? (b1 >> 4) : (b1 & 0xFu);

    w2_col[(static_cast<std::int64_t>(e) * inter_dim + k) * (kLatent / 2) + r2] =
        static_cast<std::uint8_t>(nib0 | (nib1 << 4));

    // In E2M1, both 0x0 (+0) and 0x8 (-0) are exact zero -> nonzero iff (nibble & 0x7) != 0.
    const int alive_r2  = ((nib0 & 7u) != 0u) || ((nib1 & 7u) != 0u);
    const int col_alive = __syncthreads_or(alive_r2);
    if (r2 == 0 && col_alive) {
        atomicOr(&w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + (k >> 5)],
                 1u << (k & 31));
    }
}

__global__ __launch_bounds__(256) void moe_pack_w2_scale_kernel(
    const std::uint8_t* __restrict__ w2_scale, std::int32_t inter_dim,
    std::uint8_t* __restrict__ w2_col_scale) {
    const int kb       = static_cast<int>(blockIdx.x);
    const int e        = static_cast<int>(blockIdx.y);
    const int k_blocks = inter_dim >> 5;
    const std::int64_t dst_base = (static_cast<std::int64_t>(e) * k_blocks + kb) * kLatent;
    const std::int64_t src_e    = static_cast<std::int64_t>(e) * kLatent;
    for (int d = static_cast<int>(threadIdx.x); d < kLatent; d += 256) {
        w2_col_scale[dst_base + d] = w2_scale[(src_e + d) * k_blocks + kb];
    }
}

// -----------------------------------------------------------------------------
// 1. Sigmoid + score-space bias Top-10 routing (exact match to moe.py).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 8) void moe_route_kernel(
    const float* __restrict__ logits, const float* __restrict__ biases, std::int32_t M,
    std::int32_t* __restrict__ idx_out, float* __restrict__ wts_out) {
    pdl_wait();
    pdl_trigger();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int m    = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + warp;
    if (m >= M) return;

    const float* row = pdl_coherent(logits) + static_cast<std::int64_t>(m) * kE;

    std::uint32_t keys[16];
    float scores[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e              = i * 32 + lane;
        const float lg           = row[e];
        const float sc           = 1.0f / (1.0f + __expf(-lg));
        scores[i]                = sc;
        const float k            = sc + biases[e];
        const std::uint32_t bits = __float_as_uint(k);
        keys[i]                  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    }

    int my_top_id     = 0;
    float my_top_sc   = 0.0f;
    float score_sum   = 0.0f;

    // Two 32-bit warp reductions implement the original lexicographic max
    // (ordered score, 511 - expert). Track removals even for an ordered key of zero.
    unsigned live = 0xffffu;
#pragma unroll 1
    for (int k = 0; k < kTopK; ++k) {
        std::uint32_t best_local = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (keys[i] > best_local) best_local = keys[i];
        }
        const auto best = __reduce_max_sync(kFullWarpMask, best_local);
        unsigned ties = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (keys[i] == best) ties |= 1u << i;
        }
        const int first = __ffs(ties & live) - 1;
        const int rev   = first < 0 ? -1 : kE - 1 - (first * 32 + lane);
        const int win_e = kE - 1 - __reduce_max_sync(kFullWarpMask, rev);
        float win_score = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i * 32 + lane == win_e) {
                win_score = scores[i];
                keys[i]   = 0;
                live &= ~(1u << i);
            }
        }
        win_score = __shfl_sync(0xffffffffu, win_score, win_e & 31);
        if (lane == k) {
            my_top_id = win_e;
            my_top_sc = win_score;
        }
        score_sum += win_score;
    }

    if (lane < kTopK) {
        const float inv = (score_sum > 0.0f) ? (kScale / score_sum) : 0.0f;
        idx_out[static_cast<std::int64_t>(m) * kTopK + lane] = my_top_id;
        wts_out[static_cast<std::int64_t>(m) * kTopK + lane] = my_top_sc * inv;
    }
}

// -----------------------------------------------------------------------------
// 2. Single-CTA GPU expert deduplication for M >= 2 (<= 640 pairs across E=512).
//    Runs in ~2 us; CUDA-graph capturable (fixed grid for downstream grouped kernels).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void moe_group_decode_kernel(
    const std::int32_t* __restrict__ idx, std::int32_t M, std::int32_t* __restrict__ unique_e,
    std::int32_t* __restrict__ group_off, std::int32_t* __restrict__ group_cnt,
    std::int32_t* __restrict__ group_pairs, std::int32_t* __restrict__ num_unique) {
    pdl_wait();
    pdl_trigger();

    const int tid         = static_cast<int>(threadIdx.x);
    const int total_pairs = M * kTopK;

    __shared__ std::uint32_t s_cnt[kE];
    __shared__ std::uint32_t s_cur[kE];

    s_cnt[tid]       = 0u;
    s_cnt[tid + 256] = 0u;
    __syncthreads();

    const std::int32_t* idx_p = pdl_coherent(idx);
    for (int i = tid; i < total_pairs; i += 256) {
        const int e = idx_p[i];
        if (e >= 0 && e < kE) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    // Parallel 256-thread block scan over 512 experts (2 experts/thread -> zero serial loop!).
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const std::uint32_t c0 = s_cnt[tid];
    const std::uint32_t c1 = s_cnt[tid + 256];
    const std::uint32_t u0 = (c0 > 0u) ? 1u : 0u;
    const std::uint32_t u1 = (c1 > 0u) ? 1u : 0u;

    // Warp-level inclusive scan on (c0+c1, u0+u1) for lo-half (0..255) and hi-half (256..511) separately
    // so expert order remains strictly ascending 0..511!
    auto warp_scan_excl = [](std::uint32_t v, int ln, std::uint32_t& warp_tot) {
        std::uint32_t x = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const std::uint32_t n = __shfl_up_sync(0xffffffffu, x, off);
            if (ln >= off) x += n;
        }
        warp_tot = __shfl_sync(0xffffffffu, x, 31);
        return x - v;
    };

    std::uint32_t wc0, wc1, wu0, wu1;
    const std::uint32_t ec0 = warp_scan_excl(c0, lane, wc0);
    const std::uint32_t ec1 = warp_scan_excl(c1, lane, wc1);
    const std::uint32_t eu0 = warp_scan_excl(u0, lane, wu0);
    const std::uint32_t eu1 = warp_scan_excl(u1, lane, wu1);

    __shared__ std::uint32_t s_wc[16];
    __shared__ std::uint32_t s_wu[16];
    if (lane == 0) {
        s_wc[warp]     = wc0;
        s_wc[warp + 8] = wc1;
        s_wu[warp]     = wu0;
        s_wu[warp + 8] = wu1;
    }
    __syncthreads();

    if (warp == 0) {
        std::uint32_t vc = (lane < 16) ? s_wc[lane] : 0u;
        std::uint32_t vu = (lane < 16) ? s_wu[lane] : 0u;
        std::uint32_t tc, tu;
        const std::uint32_t sc = warp_scan_excl(vc, lane, tc);
        const std::uint32_t su = warp_scan_excl(vu, lane, tu);
        if (lane < 16) {
            s_wc[lane] = sc;
            s_wu[lane] = su;
        }
        if (lane == 0) *num_unique = static_cast<std::int32_t>(tu);
    }
    __syncthreads();

    if (c0 > 0u) {
        const std::uint32_t off = s_wc[warp] + ec0;
        const std::uint32_t u   = s_wu[warp] + eu0;
        s_cur[tid]    = off;
        unique_e[u]   = tid;
        group_off[u]  = static_cast<std::int32_t>(off);
        group_cnt[u]  = static_cast<std::int32_t>(c0);
    }
    if (c1 > 0u) {
        const std::uint32_t off = s_wc[warp + 8] + ec1;
        const std::uint32_t u   = s_wu[warp + 8] + eu1;
        s_cur[tid + 256] = off;
        unique_e[u]      = tid + 256;
        group_off[u]     = static_cast<std::int32_t>(off);
        group_cnt[u]     = static_cast<std::int32_t>(c1);
    }
    __syncthreads();

    for (int i = tid; i < total_pairs; i += 256) {
        const int e = idx_p[i];
        if (e >= 0 && e < kE) {
            const std::uint32_t dst = atomicAdd(&s_cur[e], 1u);
            group_pairs[dst]        = i;
        }
    }
}

// -----------------------------------------------------------------------------
// Packed FP16x2 (HFMA2) block-32 E2M1 dot-product helpers.
// E2M1 values {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6} decode losslessly to __half2 via
// native Blackwell `cvt.rn.f16x2.e2m1x2` (4 insts / 8 elems). Accumulating 32 products
// in two independent __half2 lanes keeps max partial <= 16 * 256 * 6 = 24576 (< 65504
// HALF_MAX -> overflow-proof!) and cuts inner-loop ALU instructions by ~3.6x vs scalar FP32.
// -----------------------------------------------------------------------------
__device__ __forceinline__ float dot32_e2m1_h2_ptr(uint4 w_raw, const __half* __restrict__ x_ptr) {
    const std::uint32_t w[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
    __half2 acc0             = __float2half2_rn(0.0f);
    __half2 acc1             = __float2half2_rn(0.0f);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 x_raw = *reinterpret_cast<const uint4*>(x_ptr + g * 8);
        std::uint32_t f16x2[4];
        mx::f16x2_from_e2m1x8(w[g], f16x2);
        const __half2* x2 = reinterpret_cast<const __half2*>(&x_raw);
        const __half2* w2 = reinterpret_cast<const __half2*>(f16x2);
        acc0              = __hfma2(x2[0], w2[0], acc0);
        acc1              = __hfma2(x2[1], w2[1], acc1);
        acc0              = __hfma2(x2[2], w2[2], acc0);
        acc1              = __hfma2(x2[3], w2[3], acc1);
    }
    const float2 sf = __half22float2(__hadd2(acc0, acc1));
    return sf.x + sf.y;
}

// Each 128-byte store wavefront spans two subgroups of four g values.
// XOR assigns eight distinct uint4 bank groups and stays a permutation for fixed g.
__device__ __forceinline__ int x_smem_sub(int sub, int g) { return sub ^ (g << 1); }

__device__ __forceinline__ float dot32_e2m1_h2_smem(uint4 w_raw, const uint4 (&s_x_p)[4][8], int sub) {
    const std::uint32_t w[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
    __half2 acc0             = __float2half2_rn(0.0f);
    __half2 acc1             = __float2half2_rn(0.0f);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 x_raw = s_x_p[g][x_smem_sub(sub, g)];
        std::uint32_t f16x2[4];
        mx::f16x2_from_e2m1x8(w[g], f16x2);
        const __half2* x2 = reinterpret_cast<const __half2*>(&x_raw);
        const __half2* w2 = reinterpret_cast<const __half2*>(f16x2);
        acc0              = __hfma2(x2[0], w2[0], acc0);
        acc1              = __hfma2(x2[1], w2[1], acc1);
        acc0              = __hfma2(x2[2], w2[2], acc0);
        acc1              = __hfma2(x2[3], w2[3], acc1);
    }
    const float2 sf = __half22float2(__hadd2(acc0, acc1));
    return sf.x + sf.y;
}

// Stage one 768-element BF16 h_lat vector into bank-conflict-free SMEM `s_x[p=0..2][g=0..3][sub=0..7]`
// as FP16 with automatic overflow/underflow-proof scaling (`|val| <= 256` -> exact FP16 dot range).
// Caller guarantees ALL 256 threads in the CTA participate; performs synchronizing barriers internally.
__device__ __forceinline__ void stage_h_lat_to_fp16_smem(const __nv_bfloat16* hp,
                                                         uint4 (&s_x)[3][4][8], float* s_wmax,
                                                         float* s_scale, int tid) {
    float v[8];
    if (tid < 96) {
        const uint4 raw          = *reinterpret_cast<const uint4*>(hp + tid * 8);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float amax               = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(x2[i]);
            v[2 * i]       = f.x;
            v[2 * i + 1]   = f.y;
            amax           = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        if ((tid & 31) == 0) s_wmax[tid >> 5] = amax;
    }
    __syncthreads();
    if (tid < 96) {
        const float amax   = fmaxf(s_wmax[0], fmaxf(s_wmax[1], s_wmax[2]));
        const bool rescale = (amax > 256.0f) || (amax > 0.0f && amax < 1e-2f);
        const float scale  = rescale ? (amax * (1.0f / 256.0f)) : 1.0f;
        const float inv_s  = rescale ? (256.0f / amax) : 1.0f;
        if (tid == 0) *s_scale = scale;
        __half2 h2[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h2[i] = __floats2half2_rn(v[2 * i] * inv_s, v[2 * i + 1] * inv_s);
        }
        const int p   = tid >> 5;
        const int sub = (tid >> 2) & 7;
        const int g   = tid & 3;
        s_x[p][g][x_smem_sub(sub, g)] = *reinterpret_cast<const uint4*>(h2);
    }
    __syncthreads();
}

// -----------------------------------------------------------------------------
// 3A. SMEM-FP16, 100%-lane-utilized MXFP4 Up + ClampedRelu2 (M == 1).
//     32 rows/CTA (8 lanes/row), all 3 weight bursts issued up-front, zero-bank-conflict SMEM x!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void moe_up_decode_m1_kernel(
    const __nv_bfloat16* __restrict__ h_lat, const std::int32_t* __restrict__ idx,
    const std::uint8_t* __restrict__ w1, const std::uint8_t* __restrict__ w1_scale,
    const std::uint64_t* __restrict__ w1_scale_s2,
    std::int32_t inter_dim, __half* __restrict__ act_out,
    const std::uint32_t* __restrict__ w2_live_mask, std::uint32_t* __restrict__ act_mask) {
    pdl_wait();
    pdl_trigger();

    const int pair   = static_cast<int>(blockIdx.y);
    const int tid    = static_cast<int>(threadIdx.x);
    const int row_in = tid >> 3;  // 0..31 (32 rows/CTA, 8 lanes/row)
    const int sub    = tid & 7;   // 0..7
    const int tile   = static_cast<int>(blockIdx.x);
    const int row    = tile * 32 + row_in;

    const int e             = pdl_coherent(idx)[pair];
    const std::uint64_t pol = l2::policy<l2::Evict::first>();
    const std::uint64_t s2w = load_w1_s2_warp(w1_scale_s2, e, tile, inter_dim, tid);
    // Keep both streams in flight across the latent conversion and its two barriers.
    uint4 w_raw[3];
    std::uint32_t scale_bits[3];
    if (row < inter_dim) {
        const std::int64_t row_idx = static_cast<std::int64_t>(e) * inter_dim + row;
        const std::uint8_t* w_base = w1 + row_idx * 384;
        const std::uint8_t* s_base = w1_scale + row_idx * 24;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int kb  = p * 8 + sub;
            w_raw[p]      = ld_stream_u4(w_base + kb * 16, pol);
            scale_bits[p] = decode_w1_s2_byte(s2w, s_base, kb);
        }
    }

    const __nv_bfloat16* hp =
        pdl_coherent(h_lat) + static_cast<std::int64_t>(pair / kTopK) * kLatent;

    __shared__ uint4 s_x[3][4][8];
    __shared__ float s_wmax[3];
    __shared__ float s_scale;
    stage_h_lat_to_fp16_smem(hp, s_x, s_wmax, &s_scale, tid);
    if (row >= inter_dim) return;

    float dot = 0.0f;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const float sc = mx::ue8m0_to_f32(static_cast<std::uint8_t>(scale_bits[p]));
        dot = fmaf(dot32_e2m1_h2_smem(w_raw[p], s_x[p], sub), sc, dot);
    }
    dot *= s_scale;

    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
    __half hv = __float2half_rn(0.0f);
    if (sub == 0) {
        hv = __float2half_rn(mx::clamped_relu2_f32(dot, dims::kClampedRelu2Max));
        act_out[static_cast<std::int64_t>(pair) * inter_dim + row] = hv;
    }
    if (act_mask != nullptr) {
        __shared__ std::uint32_t s_nib[8];
        const bool nz    = (sub == 0) && ((__half_as_ushort(hv) & 0x7FFFu) != 0u);
        const unsigned b = __ballot_sync(0xffffffffu, nz);
        if ((tid & 31) == 0) {
            s_nib[tid >> 5] = ((b >> 0) & 1u) | (((b >> 8) & 1u) << 1)
                            | (((b >> 16) & 1u) << 2) | (((b >> 24) & 1u) << 3);
        }
        __syncthreads();
        if (tid == 0) {
            std::uint32_t m = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) m |= (s_nib[w] << (w * 4));
            const int kb       = static_cast<int>(blockIdx.x);
            const int k_blocks = inter_dim >> 5;
            if (w2_live_mask != nullptr) m &= w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb];
            act_mask[static_cast<std::int64_t>(pair) * k_blocks + kb] = m;
        }
    }
}

// -----------------------------------------------------------------------------
// 3B. SMEM-FP16, Expert-Deduplicated MXFP4 Up (M >= 2).
//     Each job covers 32 rows, reusing W1 over up to four tokens at a time.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void moe_up_grouped_tile(
    int tile, int e, int off, int cnt, const std::int32_t* gp, const __nv_bfloat16* h_p,
    const std::uint8_t* __restrict__ w1, const std::uint8_t* __restrict__ w1_scale,
    const std::uint64_t* __restrict__ w1_scale_s2,
    std::int32_t inter_dim, __half* __restrict__ act_out,
    const std::uint32_t* __restrict__ w2_live_mask, std::uint32_t* __restrict__ act_mask) {
    const int tid    = static_cast<int>(threadIdx.x);
    const int row_in = tid >> 3;  // 0..31 (32 rows/CTA)
    const int sub    = tid & 7;   // 0..7
    const int row    = tile * 32 + row_in;

    // Both arrays use the same 32-element block index. Even TP=1 W1 fits in 32 bits.
    static_assert(std::int64_t{kE} * dims::kExpertInter * (kLatent / 2) <= std::numeric_limits<int>::max());
    const int block             = (e * inter_dim + row) * 24 + sub;
    const std::uint8_t* s_row   = w1_scale + static_cast<std::int64_t>(e * inter_dim + row) * 24;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();
    const std::uint64_t s2w     = load_w1_s2_warp(w1_scale_s2, e, tile, inter_dim, tid);

    __shared__ uint4 s_x[4][3][4][8];
    __shared__ float s_wmax[3];
    __shared__ float s_scale[4];
    __shared__ std::uint32_t s_nib[4][8];
    const int k_blocks = inter_dim >> 5;

    // Singletons retain the two independent half2 accumulators in the dot helper, and
    // pre-issue all 3 w1 DRAM bursts + scales BEFORE staging barriers (exact M1 overlap!).
    if (cnt == 1) {
        uint4 w_raw[3];
        std::uint32_t scale_bits[3];
        if (row < inter_dim) {
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                const int kb  = block + p * 8;
                w_raw[p]      = ld_stream_u4(w1 + kb * 16, pol);
                scale_bits[p] = decode_w1_s2_byte(s2w, s_row, p * 8 + sub);
            }
        }
        const int pair          = gp[off];
        const __nv_bfloat16* hp = h_p + (pair / kTopK) * kLatent;
        stage_h_lat_to_fp16_smem(hp, s_x[0], s_wmax, &s_scale[0], tid);
        if (row >= inter_dim) return;

        float dot = 0.0f;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float sc = mx::ue8m0_to_f32(static_cast<std::uint8_t>(scale_bits[p]));
            dot            = fmaf(dot32_e2m1_h2_smem(w_raw[p], s_x[0][p], sub), sc, dot);
        }
        dot *= s_scale[0];
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        __half hv = __float2half_rn(0.0f);
        if (sub == 0) {
            hv = __float2half_rn(mx::clamped_relu2_f32(dot, dims::kClampedRelu2Max));
            act_out[static_cast<std::int64_t>(pair) * inter_dim + row] = hv;
        }
        if (act_mask != nullptr) {
            const bool nz    = (sub == 0) && ((__half_as_ushort(hv) & 0x7FFFu) != 0u);
            const unsigned b = __ballot_sync(0xffffffffu, nz);
            if ((tid & 31) == 0) {
                s_nib[0][tid >> 5] = ((b >> 0) & 1u) | (((b >> 8) & 1u) << 1)
                                   | (((b >> 16) & 1u) << 2) | (((b >> 24) & 1u) << 3);
            }
            __syncthreads();
            if (tid == 0) {
                std::uint32_t m = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) m |= (s_nib[0][w] << (w * 4));
                if (w2_live_mask != nullptr) m &= w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + tile];
                act_mask[static_cast<std::int64_t>(pair) * k_blocks + tile] = m;
            }
        }
        return;
    }

    // Collisions reuse each W1 load across up to 4 tokens per pass with 2-stage software
    // pipelining (only 4 extra regs -> zero spills, overlaps p=0..2 W1 DRAM reads behind
    // SMEM staging and the 64 __hfma2 inner loop!).
    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int n = (cnt - t0 >= 4) ? 4 : (cnt - t0);
        uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
        if (row < inter_dim) {
            w_cur = ld_stream_u4(w1 + block * 16, pol);
        }
        int pairs[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            pairs[t] = (t < n) ? gp[off + t0 + t] : 0;
            if (t < n) {
                stage_h_lat_to_fp16_smem(h_p + (pairs[t] / kTopK) * kLatent,
                                         s_x[t], s_wmax, &s_scale[t], tid);
            }
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row < inter_dim) {
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                uint4 w_next = make_uint4(0u, 0u, 0u, 0u);
                if (p + 1 < 3) {
                    w_next = ld_stream_u4(w1 + (block + (p + 1) * 8) * 16, pol);
                }
                const float sc = mx::ue8m0_to_f32(
                    static_cast<std::uint8_t>(decode_w1_s2_byte(s2w, s_row, p * 8 + sub)));
                const std::uint32_t w[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
                __half2 bh[4];
#pragma unroll
                for (int t = 0; t < 4; ++t) bh[t] = __float2half2_rn(0.0f);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    std::uint32_t f16x2[4];
                    mx::f16x2_from_e2m1x8(w[g], f16x2);
                    const __half2* w2 = reinterpret_cast<const __half2*>(f16x2);
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < n) {
                            const uint4 xvt   = s_x[t][p][g][x_smem_sub(sub, g)];
                            const __half2* xt = reinterpret_cast<const __half2*>(&xvt);
                            bh[t]             = __hfma2(xt[0], w2[0], bh[t]);
                            bh[t]             = __hfma2(xt[1], w2[1], bh[t]);
                            bh[t]             = __hfma2(xt[2], w2[2], bh[t]);
                            bh[t]             = __hfma2(xt[3], w2[3], bh[t]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n) {
                        const float2 sft = __half22float2(bh[t]);
                        acc[t]           = fmaf(sft.x + sft.y, sc, acc[t]);
                    }
                }
                w_cur = w_next;
            }
        }

        __half hv[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            hv[t] = __float2half_rn(0.0f);
            if (t < n) {
                acc[t] *= s_scale[t];
                acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 4);
                acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 2);
                acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 1);
                if (sub == 0 && row < inter_dim) {
                    hv[t] = __float2half_rn(mx::clamped_relu2_f32(acc[t], dims::kClampedRelu2Max));
                    act_out[static_cast<std::int64_t>(pairs[t]) * inter_dim + row] = hv[t];
                }
            }
        }

        if (act_mask != nullptr) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n) {
                    const bool nz    = (sub == 0) && ((__half_as_ushort(hv[t]) & 0x7FFFu) != 0u);
                    const unsigned b = __ballot_sync(0xffffffffu, nz);
                    if ((tid & 31) == 0) {
                        s_nib[t][tid >> 5] = ((b >> 0) & 1u) | (((b >> 8) & 1u) << 1)
                                           | (((b >> 16) & 1u) << 2) | (((b >> 24) & 1u) << 3);
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                const std::uint32_t live = (w2_live_mask != nullptr)
                    ? w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + tile] : 0xFFFFFFFFu;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n) {
                        std::uint32_t m = 0u;
#pragma unroll
                        for (int w = 0; w < 8; ++w) m |= (s_nib[t][w] << (w * 4));
                        act_mask[static_cast<std::int64_t>(pairs[t]) * k_blocks + tile] = m & live;
                    }
                }
            }
        }
        if (t0 + 4 < cnt) __syncthreads();
    }
}

__global__ __launch_bounds__(256, 4) void moe_up_decode_grouped_kernel(
    const __nv_bfloat16* __restrict__ h_lat, const std::int32_t* __restrict__ unique_e,
    const std::int32_t* __restrict__ group_off, const std::int32_t* __restrict__ group_cnt,
    const std::int32_t* __restrict__ group_pairs, const std::int32_t* __restrict__ num_unique,
    const std::uint8_t* __restrict__ w1, const std::uint8_t* __restrict__ w1_scale,
    const std::uint64_t* __restrict__ w1_scale_s2,
    std::int32_t inter_dim, __half* __restrict__ act_out,
    const std::uint32_t* __restrict__ w2_live_mask, std::uint32_t* __restrict__ act_mask) {
    pdl_wait();
    pdl_trigger();

    const int u = static_cast<int>(blockIdx.y);
    if (u >= *pdl_coherent(num_unique)) return;
    moe_up_grouped_tile(static_cast<int>(blockIdx.x), pdl_coherent(unique_e)[u],
                        pdl_coherent(group_off)[u], pdl_coherent(group_cnt)[u],
                        pdl_coherent(group_pairs), pdl_coherent(h_lat), w1, w1_scale, w1_scale_s2,
                        inter_dim, act_out, w2_live_mask, act_mask);
}

// -----------------------------------------------------------------------------
// 4A. Single-token MXFP4 Down + Weighted Combine (M == 1).
//     KSplit=2 (4 rows/CTA x 2 K-slices = 8 warps, 192 CTAs = 4 CTAs/SM = 32 warps/SM!),
//     PDL weight preload for slot 0 + software-pipelined 2-expert-in-flight loop + HFMA2!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void moe_down_combine_decode_m1_kernel(
    const __half* __restrict__ act, const std::int32_t* __restrict__ idx,
    const float* __restrict__ wts, const std::uint8_t* __restrict__ w2,
    const std::uint8_t* __restrict__ w2_scale, std::int32_t inter_dim,
    __nv_bfloat16* __restrict__ y_lat_out) {
    pdl_trigger();

    const int m       = static_cast<int>(blockIdx.y);
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row_in  = warp >> 1;  // 0..3 (4 output dims per CTA)
    const int k_slice = warp & 1;   // 0..1 (2 K-split warps per row -> 32 warps/SM!)
    const int d       = static_cast<int>(blockIdx.x) * 4 + row_in;

    const std::int32_t k_blocks  = inter_dim >> 5;  // 64 (TP=2) or 128 (TP=1)
    const std::int32_t row_bytes = inter_dim >> 1;  // 1024 (TP=2) or 2048 (TP=1)
    const std::uint64_t pol      = l2::policy<l2::Evict::first>();
    const std::int32_t* idx_m    = idx + static_cast<std::int64_t>(m) * kTopK;

    // moe_up_decode ran pdl_wait() before pdl_trigger(), so idx (from moe_route) is settled!
    const int e0           = pdl_load_settled(&idx_m[0]);
    const std::int32_t kb0 = k_slice * 32 + lane;
    uint4 w_cur            = make_uint4(0u, 0u, 0u, 0u);
    float sc_cur           = 0.0f;
    if (d < kLatent && kb0 < k_blocks) {
        const std::int64_t w_row0 = static_cast<std::int64_t>(e0) * kLatent + d;
        w_cur  = ld_stream_u4(w2 + w_row0 * row_bytes + kb0 * 16, pol);
        sc_cur = mx::ue8m0_to_f32(w2_scale[w_row0 * k_blocks + kb0]);
    }

    pdl_wait();
    const __half* act_m          = pdl_coherent(act) + static_cast<std::int64_t>(m) * kTopK * inter_dim;
    const std::int32_t* idx_coh  = pdl_coherent(idx_m);
    const float* wts_m           = pdl_coherent(wts) + static_cast<std::int64_t>(m) * kTopK;

    float total_acc = 0.0f;
    if (d < kLatent) {
        if (k_blocks == 64) {
            // TP=2 hot path: exactly 1 kb per warp per expert; software-pipeline slot+1 load!
#pragma unroll
            for (int slot = 0; slot < kTopK; ++slot) {
                const __half* ap = act_m + static_cast<std::int64_t>(slot) * 2048 + kb0 * 32;
                const float wt   = wts_m[slot];

                uint4 w_next  = make_uint4(0u, 0u, 0u, 0u);
                float sc_next = 0.0f;
                if (slot + 1 < kTopK) {
                    const std::int64_t next_row =
                        static_cast<std::int64_t>(idx_coh[slot + 1]) * kLatent + d;
                    w_next  = ld_stream_u4(w2 + next_row * 1024 + kb0 * 16, pol);
                    sc_next = mx::ue8m0_to_f32(w2_scale[next_row * 64 + kb0]);
                }

                total_acc = fmaf(dot32_e2m1_h2_ptr(w_cur, ap) * sc_cur, wt, total_acc);
                if (slot + 1 < kTopK) {
                    w_cur  = w_next;
                    sc_cur = sc_next;
                }
            }
        } else {
            // General path (TP=1 k_blocks=128, etc.).
            for (int slot = 0; slot < kTopK; ++slot) {
                const float wt           = wts_m[slot];
                const __half* a_row      = act_m + static_cast<std::int64_t>(slot) * inter_dim;
                const std::int64_t w_row = static_cast<std::int64_t>(idx_coh[slot]) * kLatent + d;
                float slot_acc           = 0.0f;
                for (std::int32_t kb = kb0; kb < k_blocks; kb += 64) {
                    const uint4 w_v = (slot == 0 && kb == kb0)
                                          ? w_cur
                                          : ld_stream_u4(w2 + w_row * row_bytes + kb * 16, pol);
                    const float sc  = (slot == 0 && kb == kb0)
                                          ? sc_cur
                                          : mx::ue8m0_to_f32(w2_scale[w_row * k_blocks + kb]);
                    slot_acc = fmaf(dot32_e2m1_h2_ptr(w_v, a_row + kb * 32), sc, slot_acc);
                }
                total_acc = fmaf(slot_acc, wt, total_acc);
            }
        }
    }

    total_acc = warp_sum(total_acc);
    __shared__ float smem[4][2];
    if (lane == 0) smem[row_in][k_slice] = total_acc;
    __syncthreads();
    if (k_slice == 0 && lane == 0 && d < kLatent) {
        y_lat_out[static_cast<std::int64_t>(m) * kLatent + d] =
            __float2bfloat16_rn(smem[row_in][0] + smem[row_in][1]);
    }
}

// -----------------------------------------------------------------------------
// 4B. Expert-Deduplicated MXFP4 Down (M >= 2) + fast L2 weighted combine!
//     Each warp owns one latent dimension, with one or two tokens per weight load.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void moe_down_grouped_tile(
    int tile, int e, int off, int cnt, const std::int32_t* gp, const __half* act_p,
    const std::uint8_t* __restrict__ w2, const std::uint8_t* __restrict__ w2_scale,
    std::int32_t inter_dim, float* __restrict__ down_tmp) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d    = tile * 8 + warp;

    const std::int32_t k_blocks  = inter_dim >> 5;
    const std::int32_t row_bytes = inter_dim >> 1;
    const std::uint64_t pol      = l2::policy<l2::Evict::first>();
    const std::int64_t w_row     = static_cast<std::int64_t>(e) * kLatent + d;

    if (cnt == 1) {
        const int pair   = gp[off];
        const __half* ap = act_p + static_cast<std::int64_t>(pair) * inter_dim;
        float acc        = 0.0f;
        for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
            const uint4 w_v = ld_stream_u4(w2 + w_row * row_bytes + kb * 16, pol);
            const float sc  = mx::ue8m0_to_f32(w2_scale[w_row * k_blocks + kb]);
            acc             = fmaf(dot32_e2m1_h2_ptr(w_v, ap + kb * 32), sc, acc);
        }
        const float total = warp_sum(acc);
        if (lane == 0) down_tmp[static_cast<std::int64_t>(pair) * kLatent + d] = total;
        return;
    }

    for (int t0 = 0; t0 < cnt; t0 += 2) {
        const int pair0   = gp[off + t0];
        const bool has1   = (t0 + 1 < cnt);
        const int pair1   = has1 ? gp[off + t0 + 1] : 0;
        const __half* ap0 = act_p + static_cast<std::int64_t>(pair0) * inter_dim;
        const __half* ap1 = act_p + static_cast<std::int64_t>(pair1) * inter_dim;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
            const float sc               = mx::ue8m0_to_f32(w2_scale[w_row * k_blocks + kb]);
            const uint4 w_raw            = ld_stream_u4(w2 + w_row * row_bytes + kb * 16, pol);
            const std::uint32_t words[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
            __half2 bh0                  = __float2half2_rn(0.0f);
            __half2 bh1                  = __float2half2_rn(0.0f);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                std::uint32_t f16x2[4];
                mx::f16x2_from_e2m1x8(words[g], f16x2);
                const __half2* w2h = reinterpret_cast<const __half2*>(f16x2);
                const int col      = kb * 32 + g * 8;
                const uint4 a0     = *reinterpret_cast<const uint4*>(ap0 + col);
                const __half2* x0  = reinterpret_cast<const __half2*>(&a0);
                bh0                = __hfma2(x0[0], w2h[0], bh0);
                bh0                = __hfma2(x0[1], w2h[1], bh0);
                bh0                = __hfma2(x0[2], w2h[2], bh0);
                bh0                = __hfma2(x0[3], w2h[3], bh0);
                if (has1) {
                    const uint4 a1    = *reinterpret_cast<const uint4*>(ap1 + col);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&a1);
                    bh1               = __hfma2(x1[0], w2h[0], bh1);
                    bh1               = __hfma2(x1[1], w2h[1], bh1);
                    bh1               = __hfma2(x1[2], w2h[2], bh1);
                    bh1               = __hfma2(x1[3], w2h[3], bh1);
                }
            }
            const float2 sf0 = __half22float2(bh0);
            acc0             = fmaf(sf0.x + sf0.y, sc, acc0);
            if (has1) {
                const float2 sf1 = __half22float2(bh1);
                acc1             = fmaf(sf1.x + sf1.y, sc, acc1);
            }
        }
        const float tot0 = warp_sum(acc0);
        if (lane == 0) down_tmp[static_cast<std::int64_t>(pair0) * kLatent + d] = tot0;
        if (has1) {
            const float tot1 = warp_sum(acc1);
            if (lane == 0) down_tmp[static_cast<std::int64_t>(pair1) * kLatent + d] = tot1;
        }
    }
}

__global__ __launch_bounds__(256) void moe_down_decode_grouped_kernel(
    const __half* __restrict__ act, const std::int32_t* __restrict__ unique_e,
    const std::int32_t* __restrict__ group_off, const std::int32_t* __restrict__ group_cnt,
    const std::int32_t* __restrict__ group_pairs, const std::int32_t* __restrict__ num_unique,
    const std::uint8_t* __restrict__ w2, const std::uint8_t* __restrict__ w2_scale,
    std::int32_t inter_dim, float* __restrict__ down_tmp) {
    pdl_wait();
    pdl_trigger();

    const int u = static_cast<int>(blockIdx.y);
    if (u >= *pdl_coherent(num_unique)) return;
    const int cnt = pdl_coherent(group_cnt)[u];
    moe_down_grouped_tile(static_cast<int>(blockIdx.x), pdl_coherent(unique_e)[u],
                          pdl_coherent(group_off)[u], cnt,
                          pdl_coherent(group_pairs), pdl_coherent(act), w2, w2_scale, inter_dim,
                          down_tmp);
}

// -----------------------------------------------------------------------------
// 4C. Activation-sparse MXFP4 Down (column-major w2_col).
//     Same weights and same nonzero terms as 4A/4B, but one FP16 chain per output instead of four
//     (4A, singletons in 4B) or two (4B collisions), so the last bit can differ from those kernels.
// -----------------------------------------------------------------------------
template <int DimsPerThread>
__device__ __forceinline__ std::uint32_t load_e2m1_col_raw(const std::uint8_t* ptr) {
    if constexpr (DimsPerThread == 2) {
        return static_cast<std::uint32_t>(ld_nc_u8(ptr));
    } else if constexpr (DimsPerThread == 4) {
        return static_cast<std::uint32_t>(ld_nc_u16(ptr));
    } else {
        static_assert(DimsPerThread == 8);
        return ld_nc_u32(ptr);
    }
}

template <int DimsPerThread>
__device__ __forceinline__ void decode_e2m1_col_h2(std::uint32_t raw,
                                                   __half2 (&w)[DimsPerThread / 2]) {
    if constexpr (DimsPerThread == 2) {
        w[0] = f16x2_from_e2m1x2(static_cast<std::uint8_t>(raw));
    } else if constexpr (DimsPerThread == 4) {
        std::uint32_t f0, f1;
        mx::f16x2_from_e2m1x4(static_cast<std::uint16_t>(raw), f0, f1);
        w[0] = *reinterpret_cast<const __half2*>(&f0);
        w[1] = *reinterpret_cast<const __half2*>(&f1);
    } else {
        static_assert(DimsPerThread == 8);
        std::uint32_t f[4];
        mx::f16x2_from_e2m1x8(raw, f);
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = *reinterpret_cast<const __half2*>(&f[i]);
    }
}

template <int DimsPerThread>
__device__ __forceinline__ void load_e2m1_col_h2(const std::uint8_t* ptr, __half2 (&w)[DimsPerThread / 2]) {
    decode_e2m1_col_h2<DimsPerThread>(load_e2m1_col_raw<DimsPerThread>(ptr), w);
}

template <int DimsPerThread>
__device__ __forceinline__ void load_col_scales_f32(const std::uint8_t* ptr, float (&sc)[DimsPerThread]) {
    if constexpr (DimsPerThread == 2) {
        const std::uint16_t raw = *reinterpret_cast<const std::uint16_t*>(ptr);
        sc[0] = mx::ue8m0_to_f32(static_cast<std::uint8_t>(raw & 0xFFu));
        sc[1] = mx::ue8m0_to_f32(static_cast<std::uint8_t>(raw >> 8));
    } else if constexpr (DimsPerThread == 4) {
        const std::uint32_t raw = *reinterpret_cast<const std::uint32_t*>(ptr);
        sc[0] = mx::ue8m0_to_f32(static_cast<std::uint8_t>(raw & 0xFFu));
        sc[1] = mx::ue8m0_to_f32(static_cast<std::uint8_t>((raw >> 8) & 0xFFu));
        sc[2] = mx::ue8m0_to_f32(static_cast<std::uint8_t>((raw >> 16) & 0xFFu));
        sc[3] = mx::ue8m0_to_f32(static_cast<std::uint8_t>(raw >> 24));
    } else {
        static_assert(DimsPerThread == 8);
        const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        sc[0] = mx::ue8m0_to_f32(static_cast<std::uint8_t>(raw.x & 0xFFu));
        sc[1] = mx::ue8m0_to_f32(static_cast<std::uint8_t>((raw.x >> 8) & 0xFFu));
        sc[2] = mx::ue8m0_to_f32(static_cast<std::uint8_t>((raw.x >> 16) & 0xFFu));
        sc[3] = mx::ue8m0_to_f32(static_cast<std::uint8_t>(raw.x >> 24));
        sc[4] = mx::ue8m0_to_f32(static_cast<std::uint8_t>(raw.y & 0xFFu));
        sc[5] = mx::ue8m0_to_f32(static_cast<std::uint8_t>((raw.y >> 8) & 0xFFu));
        sc[6] = mx::ue8m0_to_f32(static_cast<std::uint8_t>((raw.y >> 16) & 0xFFu));
        sc[7] = mx::ue8m0_to_f32(static_cast<std::uint8_t>(raw.y >> 24));
    }
}

template <int DimsPerThread>
__device__ __forceinline__ void store_down_tmp(float* dst, const float (&v)[DimsPerThread]) {
    if constexpr (DimsPerThread == 2) {
        *reinterpret_cast<float2*>(dst) = make_float2(v[0], v[1]);
    } else if constexpr (DimsPerThread == 4) {
        *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
    } else {
        static_assert(DimsPerThread == 8);
        *reinterpret_cast<float4*>(dst)     = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
}

template <int DimsPerThread, int KWarps>
__device__ __forceinline__ void reduce_and_store_sparse(
    int kw, int lane, int d0, int pair, const float (&acc)[DimsPerThread],
    float (&s_red)[KWarps][32 * DimsPerThread], float* __restrict__ down_tmp) {
    if constexpr (KWarps == 1) {
        store_down_tmp<DimsPerThread>(down_tmp + static_cast<std::int64_t>(pair) * kLatent + d0, acc);
    } else {
#pragma unroll
        for (int i = 0; i < DimsPerThread; ++i) s_red[kw][lane * DimsPerThread + i] = acc[i];
        __syncthreads();
        if (kw == 0) {
            float tot[DimsPerThread];
#pragma unroll
            for (int i = 0; i < DimsPerThread; ++i) {
                float sum = s_red[0][lane * DimsPerThread + i];
#pragma unroll
                for (int w = 1; w < KWarps; ++w) sum += s_red[w][lane * DimsPerThread + i];
                tot[i] = sum;
            }
            store_down_tmp<DimsPerThread>(down_tmp + static_cast<std::int64_t>(pair) * kLatent + d0, tot);
        }
    }
}

template <int DimsPerThread>
__device__ __forceinline__ void decode_s2_scales_f32(
    const std::uint8_t (&base_b)[DimsPerThread], const std::uint8_t (&del_b)[DimsPerThread],
    int sub, const std::uint8_t* __restrict__ w2_scale_e, int d0, int k_blocks, int kb,
    float (&sc)[DimsPerThread]) {
    const int sh = sub * 2;
#pragma unroll
    for (int i = 0; i < DimsPerThread; ++i) {
        const std::uint8_t b = base_b[i];
        const std::uint8_t e8 = (b == 255u)
            ? w2_scale_e[static_cast<std::int64_t>(d0 + i) * k_blocks + kb]
            : static_cast<std::uint8_t>(b + ((del_b[i] >> sh) & 3u));
        sc[i] = mx::ue8m0_to_f32(e8);
    }
}

template <int DimsPerThread>
__device__ __forceinline__ void load_u8_vec(const std::uint8_t* ptr, std::uint8_t (&out)[DimsPerThread]) {
    if constexpr (DimsPerThread == 2) {
        const std::uint16_t raw = *reinterpret_cast<const std::uint16_t*>(ptr);
        out[0] = static_cast<std::uint8_t>(raw & 0xFFu);
        out[1] = static_cast<std::uint8_t>(raw >> 8);
    } else if constexpr (DimsPerThread == 4) {
        const std::uint32_t raw = *reinterpret_cast<const std::uint32_t*>(ptr);
        out[0] = static_cast<std::uint8_t>(raw & 0xFFu);
        out[1] = static_cast<std::uint8_t>((raw >> 8) & 0xFFu);
        out[2] = static_cast<std::uint8_t>((raw >> 16) & 0xFFu);
        out[3] = static_cast<std::uint8_t>(raw >> 24);
    } else {
        static_assert(DimsPerThread == 8);
        const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        out[0] = static_cast<std::uint8_t>(raw.x & 0xFFu);
        out[1] = static_cast<std::uint8_t>((raw.x >> 8) & 0xFFu);
        out[2] = static_cast<std::uint8_t>((raw.x >> 16) & 0xFFu);
        out[3] = static_cast<std::uint8_t>(raw.x >> 24);
        out[4] = static_cast<std::uint8_t>(raw.y & 0xFFu);
        out[5] = static_cast<std::uint8_t>((raw.y >> 8) & 0xFFu);
        out[6] = static_cast<std::uint8_t>((raw.y >> 16) & 0xFFu);
        out[7] = static_cast<std::uint8_t>(raw.y >> 24);
    }
}

template <int DimsPerThread, int KWarps>
__device__ __forceinline__ void moe_down_sparse_single_pair_s2(
    int d_tile, int e, int pair, const __half* act_p, const std::uint32_t* mask_p,
    const std::uint8_t* __restrict__ w2_col, const std::uint8_t* __restrict__ w2_scale,
    const std::uint8_t* __restrict__ s2_base, const std::uint8_t* __restrict__ s2_deltas,
    std::int32_t inter_dim, float* __restrict__ down_tmp) {
    constexpr int kHalf2Count = DimsPerThread / 2;
    constexpr int kTileDims   = 32 * DimsPerThread;
    const int tid      = static_cast<int>(threadIdx.x);
    const int kw       = tid >> 5;
    const int lane     = tid & 31;
    const int d0       = d_tile * kTileDims + lane * DimsPerThread;
    const int col_byte = d0 >> 1;
    const int k_blocks = inter_dim >> 5;
    const int kg4      = k_blocks >> 2;

    const std::uint32_t* mp       = mask_p + static_cast<std::int64_t>(pair) * k_blocks;
    const __half* ap              = act_p + static_cast<std::int64_t>(pair) * inter_dim;
    const std::uint8_t* w_exp     = w2_col + static_cast<std::int64_t>(e) * inter_dim * (kLatent / 2) + col_byte;
    const std::uint8_t* w2s_exp   = w2_scale + static_cast<std::int64_t>(e) * kLatent * k_blocks;
    const std::uint8_t* del_exp   = s2_deltas + static_cast<std::int64_t>(e) * kg4 * kLatent + d0;

    std::uint8_t base_b[DimsPerThread];
    load_u8_vec<DimsPerThread>(s2_base + static_cast<std::int64_t>(e) * kLatent + d0, base_b);

    float acc[DimsPerThread];
#pragma unroll
    for (int i = 0; i < DimsPerThread; ++i) acc[i] = 0.0f;

    for (int g = kw; g < kg4; g += KWarps) {
        const std::uint32_t m0 = mp[g * 4 + 0];
        const std::uint32_t m1 = mp[g * 4 + 1];
        const std::uint32_t m2 = mp[g * 4 + 2];
        const std::uint32_t m3 = mp[g * 4 + 3];
        if ((m0 | m1 | m2 | m3) == 0u) continue;
        std::uint8_t del_b[DimsPerThread];
        load_u8_vec<DimsPerThread>(del_exp + static_cast<std::int64_t>(g) * kLatent, del_b);
        const std::uint32_t ms[4] = {m0, m1, m2, m3};
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            std::uint32_t m = ms[sub];
            if (m == 0u) continue;
            const int kb = (g << 2) + sub;
            float sc[DimsPerThread];
            decode_s2_scales_f32<DimsPerThread>(base_b, del_b, sub, w2s_exp, d0, k_blocks, kb, sc);
            __half2 bh[kHalf2Count];
#pragma unroll
            for (int i = 0; i < kHalf2Count; ++i) bh[i] = __float2half2_rn(0.0f);
            const std::uint8_t* w_blk = w_exp + static_cast<std::int64_t>(kb * 32) * (kLatent / 2);
            const __half* a_blk       = ap + kb * 32;
            int j_cur                 = __ffs(m) - 1;
            m &= (m - 1u);
            std::uint32_t raw_cur =
                load_e2m1_col_raw<DimsPerThread>(w_blk + static_cast<std::int64_t>(j_cur) * (kLatent / 2));
            while (true) {
                const bool has_next = (m != 0u);
                int j_next          = 0;
                std::uint32_t raw_next = 0u;
                if (has_next) {
                    j_next = __ffs(m) - 1;
                    m &= (m - 1u);
                    raw_next = load_e2m1_col_raw<DimsPerThread>(
                        w_blk + static_cast<std::int64_t>(j_next) * (kLatent / 2));
                }
                const __half2 xh = __half2half2(a_blk[j_cur]);
                __half2 w[kHalf2Count];
                decode_e2m1_col_h2<DimsPerThread>(raw_cur, w);
#pragma unroll
                for (int i = 0; i < kHalf2Count; ++i) bh[i] = __hfma2(xh, w[i], bh[i]);
                if (!has_next) break;
                j_cur   = j_next;
                raw_cur = raw_next;
            }
#pragma unroll
            for (int i = 0; i < kHalf2Count; ++i) {
                const float2 f = __half22float2(bh[i]);
                acc[2 * i]     = fmaf(f.x, sc[2 * i], acc[2 * i]);
                acc[2 * i + 1] = fmaf(f.y, sc[2 * i + 1], acc[2 * i + 1]);
            }
        }
    }

    __shared__ float s_red[KWarps][kTileDims];
    reduce_and_store_sparse<DimsPerThread, KWarps>(kw, lane, d0, pair, acc, s_red, down_tmp);
}

template <int DimsPerThread, int KWarps>
__global__ __launch_bounds__(KWarps * 32) void moe_down_decode_sparse_m1_s2_kernel(
    const __half* __restrict__ act, const std::uint32_t* __restrict__ act_mask,
    const std::int32_t* __restrict__ idx, const std::uint8_t* __restrict__ w2_col,
    const std::uint8_t* __restrict__ w2_scale, const std::uint8_t* __restrict__ s2_base,
    const std::uint8_t* __restrict__ s2_deltas, std::int32_t inter_dim,
    float* __restrict__ down_tmp) {
    pdl_wait();
    pdl_trigger();
    const int pair = static_cast<int>(blockIdx.y);
    const int e    = pdl_coherent(idx)[pair];
    moe_down_sparse_single_pair_s2<DimsPerThread, KWarps>(
        static_cast<int>(blockIdx.x), e, pair, pdl_coherent(act), pdl_coherent(act_mask),
        w2_col, w2_scale, s2_base, s2_deltas, inter_dim, down_tmp);
}

template <int DimsPerThread, int KWarps>
__global__ __launch_bounds__(KWarps * 32) void moe_down_decode_sparse_grouped_s2_kernel(
    const __half* __restrict__ act, const std::uint32_t* __restrict__ act_mask,
    const std::int32_t* __restrict__ unique_e, const std::int32_t* __restrict__ group_off,
    const std::int32_t* __restrict__ group_cnt, const std::int32_t* __restrict__ group_pairs,
    const std::int32_t* __restrict__ num_unique, const std::uint8_t* __restrict__ w2_col,
    const std::uint8_t* __restrict__ w2_scale, const std::uint8_t* __restrict__ s2_base,
    const std::uint8_t* __restrict__ s2_deltas, std::int32_t inter_dim,
    float* __restrict__ down_tmp) {
    pdl_wait();
    pdl_trigger();

    const int u = static_cast<int>(blockIdx.y);
    if (u >= *pdl_coherent(num_unique)) return;
    const int cnt = pdl_coherent(group_cnt)[u];

    const int e      = pdl_coherent(unique_e)[u];
    const int off    = pdl_coherent(group_off)[u];
    const int d_tile = static_cast<int>(blockIdx.x);
    const std::int32_t* gp      = pdl_coherent(group_pairs);
    const __half* act_p         = pdl_coherent(act);
    const std::uint32_t* mask_p = pdl_coherent(act_mask);

    if (cnt == 1) {
        moe_down_sparse_single_pair_s2<DimsPerThread, KWarps>(
            d_tile, e, gp[off], act_p, mask_p, w2_col, w2_scale, s2_base, s2_deltas,
            inter_dim, down_tmp);
        return;
    }

    constexpr int kHalf2Count = DimsPerThread / 2;
    constexpr int kTileDims   = 32 * DimsPerThread;
    const int tid      = static_cast<int>(threadIdx.x);
    const int kw       = tid >> 5;
    const int lane     = tid & 31;
    const int d0       = d_tile * kTileDims + lane * DimsPerThread;
    const int col_byte = d0 >> 1;
    const int k_blocks = inter_dim >> 5;
    const int kg4      = k_blocks >> 2;

    const std::uint8_t* w_exp   = w2_col + static_cast<std::int64_t>(e) * inter_dim * (kLatent / 2) + col_byte;
    const std::uint8_t* w2s_exp = w2_scale + static_cast<std::int64_t>(e) * kLatent * k_blocks;
    const std::uint8_t* del_exp = s2_deltas + static_cast<std::int64_t>(e) * kg4 * kLatent + d0;
    std::uint8_t base_b[DimsPerThread];
    load_u8_vec<DimsPerThread>(s2_base + static_cast<std::int64_t>(e) * kLatent + d0, base_b);
    __shared__ float s_red[KWarps][kTileDims];

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int n = (cnt - t0 >= 4) ? 4 : (cnt - t0);
        int pairs[4];
        const __half* ap[4];
        const std::uint32_t* mp[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int p = (t < n) ? gp[off + t0 + t] : gp[off + t0];
            pairs[t]    = p;
            ap[t]       = act_p + static_cast<std::int64_t>(p) * inter_dim;
            mp[t]       = mask_p + static_cast<std::int64_t>(p) * k_blocks;
        }

        if (n == 2) {
            float acc0[DimsPerThread], acc1[DimsPerThread];
#pragma unroll
            for (int i = 0; i < DimsPerThread; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
            for (int g = kw; g < kg4; g += KWarps) {
                const std::uint32_t m0 = mp[0][g * 4 + 0] | mp[1][g * 4 + 0];
                const std::uint32_t m1 = mp[0][g * 4 + 1] | mp[1][g * 4 + 1];
                const std::uint32_t m2 = mp[0][g * 4 + 2] | mp[1][g * 4 + 2];
                const std::uint32_t m3 = mp[0][g * 4 + 3] | mp[1][g * 4 + 3];
                if ((m0 | m1 | m2 | m3) == 0u) continue;
                std::uint8_t del_b[DimsPerThread];
                load_u8_vec<DimsPerThread>(del_exp + static_cast<std::int64_t>(g) * kLatent, del_b);
                const std::uint32_t ms[4] = {m0, m1, m2, m3};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    std::uint32_t m = ms[sub];
                    if (m == 0u) continue;
                    const int kb = (g << 2) + sub;
                    float sc[DimsPerThread];
                    decode_s2_scales_f32<DimsPerThread>(base_b, del_b, sub, w2s_exp, d0, k_blocks, kb, sc);
                    __half2 bh0[kHalf2Count], bh1[kHalf2Count];
#pragma unroll
                    for (int i = 0; i < kHalf2Count; ++i) {
                        bh0[i] = __float2half2_rn(0.0f);
                        bh1[i] = __float2half2_rn(0.0f);
                    }
                    const std::uint8_t* w_blk = w_exp + static_cast<std::int64_t>(kb * 32) * (kLatent / 2);
                    const __half* a0 = ap[0] + kb * 32;
                    const __half* a1 = ap[1] + kb * 32;
                    int j_cur        = __ffs(m) - 1;
                    m &= (m - 1u);
                    std::uint32_t raw_cur = load_e2m1_col_raw<DimsPerThread>(
                        w_blk + static_cast<std::int64_t>(j_cur) * (kLatent / 2));
                    while (true) {
                        const bool has_next    = (m != 0u);
                        int j_next             = 0;
                        std::uint32_t raw_next = 0u;
                        if (has_next) {
                            j_next = __ffs(m) - 1;
                            m &= (m - 1u);
                            raw_next = load_e2m1_col_raw<DimsPerThread>(
                                w_blk + static_cast<std::int64_t>(j_next) * (kLatent / 2));
                        }
                        __half2 w[kHalf2Count];
                        decode_e2m1_col_h2<DimsPerThread>(raw_cur, w);
                        const __half2 x0 = __half2half2(a0[j_cur]);
                        const __half2 x1 = __half2half2(a1[j_cur]);
#pragma unroll
                        for (int i = 0; i < kHalf2Count; ++i) {
                            bh0[i] = __hfma2(x0, w[i], bh0[i]);
                            bh1[i] = __hfma2(x1, w[i], bh1[i]);
                        }
                        if (!has_next) break;
                        j_cur   = j_next;
                        raw_cur = raw_next;
                    }
#pragma unroll
                    for (int i = 0; i < kHalf2Count; ++i) {
                        const float2 f0 = __half22float2(bh0[i]);
                        const float2 f1 = __half22float2(bh1[i]);
                        acc0[2 * i]     = fmaf(f0.x, sc[2 * i], acc0[2 * i]);
                        acc0[2 * i + 1] = fmaf(f0.y, sc[2 * i + 1], acc0[2 * i + 1]);
                        acc1[2 * i]     = fmaf(f1.x, sc[2 * i], acc1[2 * i]);
                        acc1[2 * i + 1] = fmaf(f1.y, sc[2 * i + 1], acc1[2 * i + 1]);
                    }
                }
            }
            reduce_and_store_sparse<DimsPerThread, KWarps>(kw, lane, d0, pairs[0], acc0, s_red, down_tmp);
            if constexpr (KWarps > 1) __syncthreads();
            reduce_and_store_sparse<DimsPerThread, KWarps>(kw, lane, d0, pairs[1], acc1, s_red, down_tmp);
        } else {
            float acc[4][DimsPerThread];
#pragma unroll
            for (int t = 0; t < 4; ++t)
#pragma unroll
                for (int i = 0; i < DimsPerThread; ++i) acc[t][i] = 0.0f;
            for (int g = kw; g < kg4; g += KWarps) {
                std::uint32_t ms[4];
                std::uint32_t any = 0u;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int kb = (g << 2) + sub;
                    std::uint32_t m = mp[0][kb];
                    if (n > 1) m |= mp[1][kb];
                    if (n > 2) m |= mp[2][kb];
                    if (n > 3) m |= mp[3][kb];
                    ms[sub] = m;
                    any |= m;
                }
                if (any == 0u) continue;
                std::uint8_t del_b[DimsPerThread];
                load_u8_vec<DimsPerThread>(del_exp + static_cast<std::int64_t>(g) * kLatent, del_b);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    std::uint32_t m = ms[sub];
                    if (m == 0u) continue;
                    const int kb = (g << 2) + sub;
                    float sc[DimsPerThread];
                    decode_s2_scales_f32<DimsPerThread>(base_b, del_b, sub, w2s_exp, d0, k_blocks, kb, sc);
                    __half2 bh[4][kHalf2Count];
#pragma unroll
                    for (int t = 0; t < 4; ++t)
#pragma unroll
                        for (int i = 0; i < kHalf2Count; ++i) bh[t][i] = __float2half2_rn(0.0f);
                    const std::uint8_t* w_blk = w_exp + static_cast<std::int64_t>(kb * 32) * (kLatent / 2);
                    while (m) {
                        const int j = __ffs(m) - 1;
                        m &= (m - 1u);
                        __half2 w[kHalf2Count];
                        load_e2m1_col_h2<DimsPerThread>(w_blk + static_cast<std::int64_t>(j) * (kLatent / 2), w);
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            if (t < n) {
                                const __half2 xt = __half2half2(ap[t][kb * 32 + j]);
#pragma unroll
                                for (int i = 0; i < kHalf2Count; ++i) bh[t][i] = __hfma2(xt, w[i], bh[t][i]);
                            }
                        }
                    }
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < n) {
#pragma unroll
                            for (int i = 0; i < kHalf2Count; ++i) {
                                const float2 ft = __half22float2(bh[t][i]);
                                acc[t][2 * i]     = fmaf(ft.x, sc[2 * i], acc[t][2 * i]);
                                acc[t][2 * i + 1] = fmaf(ft.y, sc[2 * i + 1], acc[t][2 * i + 1]);
                            }
                        }
                    }
                }
            }
            for (int t = 0; t < n; ++t) {
                if (t > 0) { if constexpr (KWarps > 1) __syncthreads(); }
                reduce_and_store_sparse<DimsPerThread, KWarps>(kw, lane, d0, pairs[t], acc[t], s_red, down_tmp);
            }
        }
        if (t0 + 4 < cnt) { if constexpr (KWarps > 1) __syncthreads(); }
    }
}

template <int DimsPerThread, int KWarps>
__device__ __forceinline__ void moe_down_sparse_single_pair(
    int d_tile, int e, int pair, const __half* act_p, const std::uint32_t* mask_p,
    const std::uint8_t* __restrict__ w2_col, const std::uint8_t* __restrict__ w2_col_scale,
    std::int32_t inter_dim, float* __restrict__ down_tmp) {
    constexpr int kHalf2Count = DimsPerThread / 2;
    constexpr int kTileDims   = 32 * DimsPerThread;
    const int tid      = static_cast<int>(threadIdx.x);
    const int kw       = tid >> 5;
    const int lane     = tid & 31;
    const int d0       = d_tile * kTileDims + lane * DimsPerThread;
    const int col_byte = d0 >> 1;
    const int k_blocks = inter_dim >> 5;

    const std::uint32_t* mp     = mask_p + static_cast<std::int64_t>(pair) * k_blocks;
    const __half* ap            = act_p + static_cast<std::int64_t>(pair) * inter_dim;
    const std::uint8_t* w_exp   = w2_col + static_cast<std::int64_t>(e) * inter_dim * (kLatent / 2) + col_byte;
    const std::uint8_t* s_exp   = w2_col_scale + static_cast<std::int64_t>(e) * k_blocks * kLatent + d0;

    float acc[DimsPerThread];
#pragma unroll
    for (int i = 0; i < DimsPerThread; ++i) acc[i] = 0.0f;

    for (int kb = kw; kb < k_blocks; kb += KWarps) {
        std::uint32_t m = mp[kb];
        if (m == 0u) continue;
        float sc[DimsPerThread];
        load_col_scales_f32<DimsPerThread>(s_exp + static_cast<std::int64_t>(kb) * kLatent, sc);
        __half2 bh[kHalf2Count];
#pragma unroll
        for (int i = 0; i < kHalf2Count; ++i) bh[i] = __float2half2_rn(0.0f);
        const std::uint8_t* w_blk = w_exp + static_cast<std::int64_t>(kb * 32) * (kLatent / 2);
        const __half* a_blk       = ap + kb * 32;
        while (m) {
            const int j = __ffs(m) - 1;
            m &= (m - 1u);
            const __half2 xh = __half2half2(a_blk[j]);
            __half2 w[kHalf2Count];
            load_e2m1_col_h2<DimsPerThread>(w_blk + static_cast<std::int64_t>(j) * (kLatent / 2), w);
#pragma unroll
            for (int i = 0; i < kHalf2Count; ++i) bh[i] = __hfma2(xh, w[i], bh[i]);
        }
#pragma unroll
        for (int i = 0; i < kHalf2Count; ++i) {
            const float2 f = __half22float2(bh[i]);
            acc[2 * i]     = fmaf(f.x, sc[2 * i], acc[2 * i]);
            acc[2 * i + 1] = fmaf(f.y, sc[2 * i + 1], acc[2 * i + 1]);
        }
    }

    __shared__ float s_red[KWarps][kTileDims];
    reduce_and_store_sparse<DimsPerThread, KWarps>(kw, lane, d0, pair, acc, s_red, down_tmp);
}

template <int DimsPerThread, int KWarps>
__global__ __launch_bounds__(KWarps * 32) void moe_down_decode_sparse_m1_kernel(
    const __half* __restrict__ act, const std::uint32_t* __restrict__ act_mask,
    const std::int32_t* __restrict__ idx, const std::uint8_t* __restrict__ w2_col,
    const std::uint8_t* __restrict__ w2_col_scale, std::int32_t inter_dim,
    float* __restrict__ down_tmp) {
    pdl_wait();
    pdl_trigger();
    const int pair = static_cast<int>(blockIdx.y);
    const int e    = pdl_coherent(idx)[pair];
    moe_down_sparse_single_pair<DimsPerThread, KWarps>(
        static_cast<int>(blockIdx.x), e, pair, pdl_coherent(act), pdl_coherent(act_mask),
        w2_col, w2_col_scale, inter_dim, down_tmp);
}

template <int DimsPerThread, int KWarps>
__global__ __launch_bounds__(KWarps * 32) void moe_down_decode_sparse_grouped_kernel(
    const __half* __restrict__ act, const std::uint32_t* __restrict__ act_mask,
    const std::int32_t* __restrict__ unique_e, const std::int32_t* __restrict__ group_off,
    const std::int32_t* __restrict__ group_cnt, const std::int32_t* __restrict__ group_pairs,
    const std::int32_t* __restrict__ num_unique, const std::uint8_t* __restrict__ w2_col,
    const std::uint8_t* __restrict__ w2_col_scale, std::int32_t inter_dim,
    float* __restrict__ down_tmp) {
    pdl_wait();
    pdl_trigger();

    const int u = static_cast<int>(blockIdx.y);
    if (u >= *pdl_coherent(num_unique)) return;
    const int cnt = pdl_coherent(group_cnt)[u];

    const int e      = pdl_coherent(unique_e)[u];
    const int off    = pdl_coherent(group_off)[u];
    const int d_tile = static_cast<int>(blockIdx.x);
    const std::int32_t* gp      = pdl_coherent(group_pairs);
    const __half* act_p         = pdl_coherent(act);
    const std::uint32_t* mask_p = pdl_coherent(act_mask);

    if (cnt == 1) {
        moe_down_sparse_single_pair<DimsPerThread, KWarps>(
            d_tile, e, gp[off], act_p, mask_p, w2_col, w2_col_scale, inter_dim, down_tmp);
        return;
    }

    constexpr int kHalf2Count = DimsPerThread / 2;
    constexpr int kTileDims   = 32 * DimsPerThread;
    const int tid      = static_cast<int>(threadIdx.x);
    const int kw       = tid >> 5;
    const int lane     = tid & 31;
    const int d0       = d_tile * kTileDims + lane * DimsPerThread;
    const int col_byte = d0 >> 1;
    const int k_blocks = inter_dim >> 5;

    const std::uint8_t* w_exp = w2_col + static_cast<std::int64_t>(e) * inter_dim * (kLatent / 2) + col_byte;
    const std::uint8_t* s_exp = w2_col_scale + static_cast<std::int64_t>(e) * k_blocks * kLatent + d0;
    __shared__ float s_red[KWarps][kTileDims];

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int n = (cnt - t0 >= 4) ? 4 : (cnt - t0);
        int pairs[4];
        const __half* ap[4];
        const std::uint32_t* mp[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int p = (t < n) ? gp[off + t0 + t] : gp[off + t0];
            pairs[t]    = p;
            ap[t]       = act_p + static_cast<std::int64_t>(p) * inter_dim;
            mp[t]       = mask_p + static_cast<std::int64_t>(p) * k_blocks;
        }

        if (n == 2) {
            float acc0[DimsPerThread], acc1[DimsPerThread];
#pragma unroll
            for (int i = 0; i < DimsPerThread; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
            for (int kb = kw; kb < k_blocks; kb += KWarps) {
                std::uint32_t m = mp[0][kb] | mp[1][kb];
                if (m == 0u) continue;
                float sc[DimsPerThread];
                load_col_scales_f32<DimsPerThread>(s_exp + static_cast<std::int64_t>(kb) * kLatent, sc);
                __half2 bh0[kHalf2Count], bh1[kHalf2Count];
#pragma unroll
                for (int i = 0; i < kHalf2Count; ++i) {
                    bh0[i] = __float2half2_rn(0.0f);
                    bh1[i] = __float2half2_rn(0.0f);
                }
                const std::uint8_t* w_blk = w_exp + static_cast<std::int64_t>(kb * 32) * (kLatent / 2);
                const __half* a0          = ap[0] + kb * 32;
                const __half* a1          = ap[1] + kb * 32;
                while (m) {
                    const int j = __ffs(m) - 1;
                    m &= (m - 1u);
                    __half2 w[kHalf2Count];
                    load_e2m1_col_h2<DimsPerThread>(w_blk + static_cast<std::int64_t>(j) * (kLatent / 2), w);
                    const __half2 x0 = __half2half2(a0[j]);
                    const __half2 x1 = __half2half2(a1[j]);
#pragma unroll
                    for (int i = 0; i < kHalf2Count; ++i) {
                        bh0[i] = __hfma2(x0, w[i], bh0[i]);
                        bh1[i] = __hfma2(x1, w[i], bh1[i]);
                    }
                }
#pragma unroll
                for (int i = 0; i < kHalf2Count; ++i) {
                    const float2 f0 = __half22float2(bh0[i]);
                    const float2 f1 = __half22float2(bh1[i]);
                    acc0[2 * i]     = fmaf(f0.x, sc[2 * i], acc0[2 * i]);
                    acc0[2 * i + 1] = fmaf(f0.y, sc[2 * i + 1], acc0[2 * i + 1]);
                    acc1[2 * i]     = fmaf(f1.x, sc[2 * i], acc1[2 * i]);
                    acc1[2 * i + 1] = fmaf(f1.y, sc[2 * i + 1], acc1[2 * i + 1]);
                }
            }
            reduce_and_store_sparse<DimsPerThread, KWarps>(kw, lane, d0, pairs[0], acc0, s_red, down_tmp);
            if constexpr (KWarps > 1) __syncthreads();
            reduce_and_store_sparse<DimsPerThread, KWarps>(kw, lane, d0, pairs[1], acc1, s_red, down_tmp);
        } else {
            float acc[4][DimsPerThread];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int i = 0; i < DimsPerThread; ++i) acc[t][i] = 0.0f;
            }
            for (int kb = kw; kb < k_blocks; kb += KWarps) {
                std::uint32_t m = mp[0][kb];
                if (n > 1) m |= mp[1][kb];
                if (n > 2) m |= mp[2][kb];
                if (n > 3) m |= mp[3][kb];
                if (m == 0u) continue;
                float sc[DimsPerThread];
                load_col_scales_f32<DimsPerThread>(s_exp + static_cast<std::int64_t>(kb) * kLatent, sc);
                __half2 bh[4][kHalf2Count];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
#pragma unroll
                    for (int i = 0; i < kHalf2Count; ++i) bh[t][i] = __float2half2_rn(0.0f);
                }
                const std::uint8_t* w_blk = w_exp + static_cast<std::int64_t>(kb * 32) * (kLatent / 2);
                while (m) {
                    const int j = __ffs(m) - 1;
                    m &= (m - 1u);
                    __half2 w[kHalf2Count];
                    load_e2m1_col_h2<DimsPerThread>(w_blk + static_cast<std::int64_t>(j) * (kLatent / 2), w);
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < n) {
                            const __half2 xt = __half2half2(ap[t][kb * 32 + j]);
#pragma unroll
                            for (int i = 0; i < kHalf2Count; ++i) bh[t][i] = __hfma2(xt, w[i], bh[t][i]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n) {
#pragma unroll
                        for (int i = 0; i < kHalf2Count; ++i) {
                            const float2 ft = __half22float2(bh[t][i]);
                            acc[t][2 * i]     = fmaf(ft.x, sc[2 * i], acc[t][2 * i]);
                            acc[t][2 * i + 1] = fmaf(ft.y, sc[2 * i + 1], acc[t][2 * i + 1]);
                        }
                    }
                }
            }
            for (int t = 0; t < n; ++t) {
                if (t > 0) { if constexpr (KWarps > 1) __syncthreads(); }
                reduce_and_store_sparse<DimsPerThread, KWarps>(kw, lane, d0, pairs[t], acc[t], s_red, down_tmp);
            }
        }
        if (t0 + 4 < cnt) { if constexpr (KWarps > 1) __syncthreads(); }
    }
}

__global__ __launch_bounds__(96) void moe_combine_decode_kernel(
    const float* __restrict__ down_tmp, const float* __restrict__ wts,
    __nv_bfloat16* __restrict__ y_lat_out) {
    pdl_wait();
    pdl_trigger();
    const std::int64_t m = static_cast<std::int64_t>(blockIdx.x);
    const int col        = static_cast<int>(threadIdx.x) * 8;

    const float* dt = pdl_coherent(down_tmp);
    const float* wp = pdl_coherent(wts) + m * kTopK;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const float wt      = wp[k];
        const float* base   = dt + (m * kTopK + k) * kLatent + col;
        const float4 f0     = *reinterpret_cast<const float4*>(base);
        const float4 f1     = *reinterpret_cast<const float4*>(base + 4);
        sum[0]              = fmaf(f0.x, wt, sum[0]);
        sum[1]              = fmaf(f0.y, wt, sum[1]);
        sum[2]              = fmaf(f0.z, wt, sum[2]);
        sum[3]              = fmaf(f0.w, wt, sum[3]);
        sum[4]              = fmaf(f1.x, wt, sum[4]);
        sum[5]              = fmaf(f1.y, wt, sum[5]);
        sum[6]              = fmaf(f1.z, wt, sum[6]);
        sum[7]              = fmaf(f1.w, wt, sum[7]);
    }

    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(sum[i]);
    *reinterpret_cast<uint4*>(y_lat_out + m * kLatent + col) = *reinterpret_cast<const uint4*>(ob);
}

// -----------------------------------------------------------------------------
// 5. Latent RMSNorm(768, eps=1e-5) after TP=2 AllReduce.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(96) void moe_latent_rms_norm_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, std::int32_t tp_size, std::int32_t tp_rank) {
    pdl_wait();
    pdl_trigger();
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid & 31;
    const int warp       = tid >> 5;
    const int col        = tid * 8;

    const uint4 raw             = *reinterpret_cast<const uint4*>(pdl_coherent(x) + t * kLatent + col);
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

    __shared__ float smem[3];
    sq = warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    const float total_sq = smem[0] + smem[1] + smem[2];
    const float inv_rms  = rsqrtf(total_sq * (1.0f / static_cast<float>(kLatent)) + dims::kRmsEps);

    const int local_dim = kLatent / tp_size;
    const int col_begin = tp_rank * local_dim;
    if (col < col_begin || col >= col_begin + local_dim) return;

    const float4 w0  = *reinterpret_cast<const float4*>(norm_w + col);
    const float4 w1  = *reinterpret_cast<const float4*>(norm_w + col + 4);
    const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv_rms * w[i]);
    *reinterpret_cast<uint4*>(out + t * local_dim + (col - col_begin)) =
        *reinterpret_cast<const uint4*>(ob);
}

}  // namespace

void moe_pack_w1_scale_s2(const std::uint8_t* w1_scale, std::int32_t inter_dim,
                          std::uint64_t* w1_scale_s2, cudaStream_t stream) {
    const std::int64_t total_rows = static_cast<std::int64_t>(kE) * inter_dim;
    const unsigned int blocks     = static_cast<unsigned int>((total_rows + 255) / 256);
    moe_pack_w1_scale_s2_kernel<<<blocks, 256, 0, stream>>>(w1_scale, inter_dim, w1_scale_s2);
    CUDA_CHECK(cudaGetLastError());
}

void moe_pack_w2_col(const std::uint8_t* w2, const std::uint8_t* w2_scale,
                     std::int32_t inter_dim, std::uint8_t* w2_col,
                     std::uint8_t* w2_col_scale, std::uint32_t* w2_live_mask,
                     cudaStream_t stream) {
    const std::int32_t k_blocks = inter_dim >> 5;
    CUDA_CHECK(cudaMemsetAsync(w2_live_mask, 0,
                               static_cast<std::size_t>(kE) * k_blocks * sizeof(std::uint32_t),
                               stream));
    moe_pack_w2_col_kernel<<<dim3(static_cast<unsigned int>(inter_dim), static_cast<unsigned int>(kE)),
                             dim3(kLatent / 2), 0, stream>>>(w2, inter_dim, w2_col, w2_live_mask);
    CUDA_CHECK(cudaGetLastError());
    if (w2_col_scale != nullptr) {
        moe_pack_w2_scale_kernel<<<dim3(static_cast<unsigned int>(k_blocks), static_cast<unsigned int>(kE)),
                                   dim3(256), 0, stream>>>(w2_scale, inter_dim, w2_col_scale);
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {
__global__ void __launch_bounds__(256) moe_pack_w2_col_s2_kernel(
    const std::uint8_t* __restrict__ w2_scale, std::int32_t inter_dim,
    std::uint8_t* __restrict__ s2_base, std::uint8_t* __restrict__ s2_deltas) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(kE) * kLatent;
    if (idx >= total) return;
    const std::int32_t e = static_cast<std::int32_t>(idx / kLatent);
    const std::int32_t d = static_cast<std::int32_t>(idx % kLatent);
    const std::int32_t k_blocks = inter_dim >> 5;
    const std::int32_t kg4      = k_blocks >> 2;
    const std::uint8_t* row     = w2_scale + idx * k_blocks;

    std::uint32_t mn = 255u, mx = 0u;
    for (std::int32_t kb = 0; kb < k_blocks; ++kb) {
        const std::uint32_t v = row[kb];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    if (mx - mn <= 3u && mn < 255u) {
        s2_base[idx] = static_cast<std::uint8_t>(mn);
        std::uint8_t* dst = s2_deltas + static_cast<std::int64_t>(e) * kg4 * kLatent + d;
        for (std::int32_t g = 0; g < kg4; ++g) {
            const std::uint32_t d0 = static_cast<std::uint32_t>(row[g * 4 + 0]) - mn;
            const std::uint32_t d1 = static_cast<std::uint32_t>(row[g * 4 + 1]) - mn;
            const std::uint32_t d2 = static_cast<std::uint32_t>(row[g * 4 + 2]) - mn;
            const std::uint32_t d3 = static_cast<std::uint32_t>(row[g * 4 + 3]) - mn;
            dst[static_cast<std::int64_t>(g) * kLatent] =
                static_cast<std::uint8_t>(d0 | (d1 << 2) | (d2 << 4) | (d3 << 6));
        }
    } else {
        s2_base[idx] = 255u;
    }
}
}  // namespace

void moe_pack_w2_col_s2(const std::uint8_t* w2_scale, std::int32_t inter_dim,
                        std::uint8_t* w2_col_s2_base, std::uint8_t* w2_col_s2_deltas,
                        cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(kE) * kLatent;
    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    moe_pack_w2_col_s2_kernel<<<blocks, 256, 0, stream>>>(
        w2_scale, inter_dim, w2_col_s2_base, w2_col_s2_deltas);
    CUDA_CHECK(cudaGetLastError());
}


std::size_t moe_decode_workspace_bytes(std::int32_t max_m, std::int32_t tp_size) {
    const std::int32_t inter = dims::kExpertInter / tp_size;
    const std::size_t pairs  = static_cast<std::size_t>(max_m) * kTopK;
    return align256(pairs * sizeof(std::int32_t)) +
           align256(pairs * sizeof(float)) +
           align256(pairs * inter * sizeof(__half)) +
           align256(pairs * kLatent * sizeof(float)) +
           align256(pairs * sizeof(std::int32_t)) * 4u +
           align256(sizeof(std::int32_t)) +
           align256(pairs * static_cast<std::size_t>(inter >> 5) * sizeof(std::uint32_t));
}

MoeDecodeWorkspace make_moe_decode_workspace(void* base, std::int32_t max_m,
                                             std::int32_t tp_size) {
    const std::int32_t inter = dims::kExpertInter / tp_size;
    const std::size_t pairs  = static_cast<std::size_t>(max_m) * kTopK;
    auto* p                  = static_cast<std::uint8_t*>(base);
    MoeDecodeWorkspace ws{};
    ws.idx = reinterpret_cast<std::int32_t*>(p);
    p += align256(pairs * sizeof(std::int32_t));
    ws.wts = reinterpret_cast<float*>(p);
    p += align256(pairs * sizeof(float));
    ws.act = reinterpret_cast<__half*>(p);
    p += align256(pairs * inter * sizeof(__half));
    ws.down_tmp = reinterpret_cast<float*>(p);
    p += align256(pairs * kLatent * sizeof(float));
    ws.unique_e = reinterpret_cast<std::int32_t*>(p);
    p += align256(pairs * sizeof(std::int32_t));
    ws.group_off = reinterpret_cast<std::int32_t*>(p);
    p += align256(pairs * sizeof(std::int32_t));
    ws.group_cnt = reinterpret_cast<std::int32_t*>(p);
    p += align256(pairs * sizeof(std::int32_t));
    ws.group_pairs = reinterpret_cast<std::int32_t*>(p);
    p += align256(pairs * sizeof(std::int32_t));
    ws.num_unique = reinterpret_cast<std::int32_t*>(p);
    p += align256(sizeof(std::int32_t));
    ws.act_mask = reinterpret_cast<std::uint32_t*>(p);
    return ws;
}

void moe_route(const float* router_logits, const float* router_biases, std::int32_t M,
               std::int32_t* idx, float* wts, cudaStream_t stream) {
    if (M <= 0) return;
    const int blocks = div_up(M, 4);
    CUDA_CHECK(pdl_launch(moe_route_kernel, dim3(blocks), dim3(128), 0, stream, router_logits,
                          router_biases, M, idx, wts));
}

void moe_group_decode(const std::int32_t* idx, std::int32_t M, const MoeDecodeWorkspace& ws,
                      cudaStream_t stream) {
    if (M <= 1) return;
    CUDA_CHECK(pdl_launch(moe_group_decode_kernel, dim3(1), dim3(256), 0, stream, idx, M,
                          ws.unique_e, ws.group_off, ws.group_cnt, ws.group_pairs, ws.num_unique));
}

void moe_up_decode(const __nv_bfloat16* h_lat, std::int32_t M, const std::int32_t* idx,
                   const Mxfp4Experts& experts, __half* act, cudaStream_t stream,
                   const MoeDecodeWorkspace* ws) {
    if (M <= 0) return;
    std::uint32_t* mask_out        = (experts.has_sparse_w2() && ws != nullptr) ? ws->act_mask : nullptr;
    const std::uint32_t* live_mask = experts.has_sparse_w2() ? experts.w2_live_mask : nullptr;
    if (M >= 2 && ws != nullptr && ws->unique_e != nullptr) {
        const dim3 grid(static_cast<unsigned int>(div_up(experts.inter_dim, 32)),
                        static_cast<unsigned int>(M * kTopK < kE ? M * kTopK : kE));
        CUDA_CHECK(pdl_launch(moe_up_decode_grouped_kernel, grid, dim3(256), 0, stream, h_lat,
                              ws->unique_e, ws->group_off, ws->group_cnt, ws->group_pairs,
                              ws->num_unique, experts.w1, experts.w1_scale, experts.w1_scale_s2,
                              experts.inter_dim, act, live_mask, mask_out));
        return;
    }
    const dim3 grid(static_cast<unsigned int>(div_up(experts.inter_dim, 32)),
                    static_cast<unsigned int>(M * kTopK));
    CUDA_CHECK(pdl_launch(moe_up_decode_m1_kernel, grid, dim3(256), 0, stream, h_lat, idx,
                          experts.w1, experts.w1_scale, experts.w1_scale_s2, experts.inter_dim,
                          act, live_mask, mask_out));
}

namespace {
template <int DimsPerThread, int KWarps>
void launch_sparse_m1(const __half* act, const std::uint32_t* act_mask, const std::int32_t* idx,
                      const Mxfp4Experts& experts, float* down_tmp, std::int32_t M,
                      cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(kLatent / (32 * DimsPerThread)),
                    static_cast<unsigned int>(M * kTopK));
    if (experts.w2_col_s2_base != nullptr) {
        CUDA_CHECK(pdl_launch(moe_down_decode_sparse_m1_s2_kernel<DimsPerThread, KWarps>, grid,
                              dim3(KWarps * 32), 0, stream, act, act_mask, idx, experts.w2_col,
                              experts.w2_scale, experts.w2_col_s2_base, experts.w2_col_s2_deltas,
                              experts.inter_dim, down_tmp));
        return;
    }
    CUDA_CHECK(pdl_launch(moe_down_decode_sparse_m1_kernel<DimsPerThread, KWarps>, grid,
                          dim3(KWarps * 32), 0, stream, act, act_mask, idx, experts.w2_col,
                          experts.w2_col_scale, experts.inter_dim, down_tmp));
}

template <int DimsPerThread, int KWarps>
void launch_sparse_grouped(const __half* act, const MoeDecodeWorkspace& ws,
                           const Mxfp4Experts& experts, std::int32_t M, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(kLatent / (32 * DimsPerThread)),
                    static_cast<unsigned int>(M * kTopK < kE ? M * kTopK : kE));
    if (experts.w2_col_s2_base != nullptr) {
        CUDA_CHECK(pdl_launch(moe_down_decode_sparse_grouped_s2_kernel<DimsPerThread, KWarps>, grid,
                              dim3(KWarps * 32), 0, stream, act, ws.act_mask, ws.unique_e, ws.group_off,
                              ws.group_cnt, ws.group_pairs, ws.num_unique, experts.w2_col,
                              experts.w2_scale, experts.w2_col_s2_base, experts.w2_col_s2_deltas,
                              experts.inter_dim, ws.down_tmp));
        return;
    }
    CUDA_CHECK(pdl_launch(moe_down_decode_sparse_grouped_kernel<DimsPerThread, KWarps>, grid,
                          dim3(KWarps * 32), 0, stream, act, ws.act_mask, ws.unique_e, ws.group_off,
                          ws.group_cnt, ws.group_pairs, ws.num_unique, experts.w2_col,
                          experts.w2_col_scale, experts.inter_dim, ws.down_tmp));
}
}  // namespace

void moe_down_combine_decode(const __half* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Mxfp4Experts& experts, __nv_bfloat16* y_lat,
                             cudaStream_t stream, const MoeDecodeWorkspace* ws) {
    if (M <= 0) return;
    if (experts.has_sparse_w2() && ws != nullptr && ws->down_tmp != nullptr &&
        ws->act_mask != nullptr) {
        if (M >= 2 && ws->unique_e != nullptr) {
            launch_sparse_grouped<8, 8>(act, *ws, experts, M, stream);
            CUDA_CHECK(pdl_launch(moe_combine_decode_kernel, dim3(static_cast<unsigned int>(M)),
                                  dim3(96), 0, stream, ws->down_tmp, wts, y_lat));
            return;
        }
        launch_sparse_m1<4, 8>(act, ws->act_mask, idx, experts, ws->down_tmp, M, stream);
        CUDA_CHECK(pdl_launch(moe_combine_decode_kernel, dim3(static_cast<unsigned int>(M)),
                              dim3(96), 0, stream, ws->down_tmp, wts, y_lat));
        return;
    }
    if (M >= 2 && ws != nullptr && ws->down_tmp != nullptr) {
        const dim3 grid(static_cast<unsigned int>(kLatent / 8),
                        static_cast<unsigned int>(M * kTopK < kE ? M * kTopK : kE));
        CUDA_CHECK(pdl_launch(moe_down_decode_grouped_kernel, grid, dim3(256), 0, stream, act,
                              ws->unique_e, ws->group_off, ws->group_cnt, ws->group_pairs,
                              ws->num_unique, experts.w2, experts.w2_scale, experts.inter_dim,
                              ws->down_tmp));
        CUDA_CHECK(pdl_launch(moe_combine_decode_kernel, dim3(static_cast<unsigned int>(M)),
                              dim3(96), 0, stream, ws->down_tmp, wts, y_lat));
        return;
    }
    const dim3 grid(static_cast<unsigned int>(kLatent / 4), static_cast<unsigned int>(M));
    CUDA_CHECK(pdl_launch(moe_down_combine_decode_m1_kernel, grid, dim3(256), 0, stream, act, idx,
                          wts, experts.w2, experts.w2_scale, experts.inter_dim, y_lat));
}

void moe_latent_rms_norm(const __nv_bfloat16* x, const float* norm_w, std::int32_t T,
                         __nv_bfloat16* out, cudaStream_t stream, std::int32_t tp_size,
                         std::int32_t tp_rank) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(moe_latent_rms_norm_kernel, dim3(static_cast<unsigned int>(T)), dim3(96),
                          0, stream, x, norm_w, out, tp_size, tp_rank));
}

}  // namespace chonkengine::kernels
