// GPU-resident MXFP4 Shortcut Latent MoE decode/verify kernels + expert deduplication + routing +
// latent RMSNorm for Mistral 5 Nano (E=512, top_k=10, latent=768, inter=4096/2048).

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/mma.cuh"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

constexpr int kE       = dims::kExperts;       // 512
constexpr int kTopK    = dims::kTopK;          // 10
constexpr int kLatent  = dims::kExpertLatent;  // 768
constexpr float kScale = dims::kRoutedScale;   // 3.16f

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

__device__ __forceinline__ uint4 ld_stream_u4(const void* p, std::uint64_t /*pol*/) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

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
    std::int32_t* __restrict__ idx_out, float* __restrict__ wts_out,
    const std::int32_t* __restrict__ row_positions) {
    pdl_wait();
    pdl_trigger();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int m    = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + warp;
    if (m >= M) return;

    if (row_positions != nullptr && __ldg(pdl_coherent(row_positions) + m) < 0) {
        if (lane < kTopK) {
            idx_out[static_cast<std::int64_t>(m) * kTopK + lane] = -1;
            wts_out[static_cast<std::int64_t>(m) * kTopK + lane] = 0.0f;
        }
        return;
    }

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
    if (e < 0 || e >= kE) {
        if (sub == 0 && row < inter_dim) {
            act_out[static_cast<std::int64_t>(pair) * inter_dim + row] = __float2half_rn(0.0f);
        }
        if (act_mask != nullptr && tid == 0) {
            const int kb       = static_cast<int>(blockIdx.x);
            const int k_blocks = inter_dim >> 5;
            act_mask[static_cast<std::int64_t>(pair) * k_blocks + kb] = 0u;
        }
        return;
    }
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
    if (d < kLatent && kb0 < k_blocks && e0 >= 0 && e0 < kE) {
        const std::int64_t w_row0 = static_cast<std::int64_t>(e0) * kLatent + d;
        w_cur  = ld_stream_u4(w2 + w_row0 * row_bytes + kb0 * 16, pol);
        sc_cur = mx::ue8m0_to_f32(w2_scale[w_row0 * k_blocks + kb0]);
    }

    pdl_wait();
    const __half* act_m          = pdl_coherent(act) + static_cast<std::int64_t>(m) * kTopK * inter_dim;
    const std::int32_t* idx_coh  = pdl_coherent(idx_m);
    const float* wts_m           = pdl_coherent(wts) + static_cast<std::int64_t>(m) * kTopK;

    float total_acc = 0.0f;
    if (d < kLatent && e0 >= 0 && e0 < kE) {
        if (k_blocks == 64) {
            // TP=2 hot path: exactly 1 kb per warp per expert; software-pipeline slot+1 load!
#pragma unroll
            for (int slot = 0; slot < kTopK; ++slot) {
                const int e_cur = idx_coh[slot];
                const __half* ap = act_m + static_cast<std::int64_t>(slot) * 2048 + kb0 * 32;
                const float wt   = wts_m[slot];

                uint4 w_next  = make_uint4(0u, 0u, 0u, 0u);
                float sc_next = 0.0f;
                if (slot + 1 < kTopK) {
                    const int e_nx = idx_coh[slot + 1];
                    if (e_nx >= 0 && e_nx < kE) {
                        const std::int64_t next_row = static_cast<std::int64_t>(e_nx) * kLatent + d;
                        w_next  = ld_stream_u4(w2 + next_row * 1024 + kb0 * 16, pol);
                        sc_next = mx::ue8m0_to_f32(w2_scale[next_row * 64 + kb0]);
                    }
                }

                if (e_cur >= 0 && e_cur < kE && wt != 0.0f) {
                    total_acc = fmaf(dot32_e2m1_h2_ptr(w_cur, ap) * sc_cur, wt, total_acc);
                }
                if (slot + 1 < kTopK) {
                    w_cur  = w_next;
                    sc_cur = sc_next;
                }
            }
        } else {
            // General path (TP=1 k_blocks=128, etc.).
            for (int slot = 0; slot < kTopK; ++slot) {
                const int e_cur = idx_coh[slot];
                const float wt           = wts_m[slot];
                if (e_cur < 0 || e_cur >= kE || wt == 0.0f) continue;
                const __half* a_row      = act_m + static_cast<std::int64_t>(slot) * inter_dim;
                const std::int64_t w_row = static_cast<std::int64_t>(e_cur) * kLatent + d;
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
    if (e < 0 || e >= kE) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int kw   = tid >> 5;
        const int lane = tid & 31;
        if (kw == 0) {
            const int d0 = static_cast<int>(blockIdx.x) * (32 * DimsPerThread) + lane * DimsPerThread;
            float z[DimsPerThread];
#pragma unroll
            for (int i = 0; i < DimsPerThread; ++i) z[i] = 0.0f;
            store_down_tmp<DimsPerThread>(down_tmp + static_cast<std::int64_t>(pair) * kLatent + d0, z);
        }
        return;
    }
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
    if (e < 0 || e >= kE) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int kw   = tid >> 5;
        const int lane = tid & 31;
        if (kw == 0) {
            const int d0 = static_cast<int>(blockIdx.x) * (32 * DimsPerThread) + lane * DimsPerThread;
            float z[DimsPerThread];
#pragma unroll
            for (int i = 0; i < DimsPerThread; ++i) z[i] = 0.0f;
            store_down_tmp<DimsPerThread>(down_tmp + static_cast<std::int64_t>(pair) * kLatent + d0, z);
        }
        return;
    }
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
        if (wt == 0.0f) continue;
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

// -----------------------------------------------------------------------------
// 6. V5 Fused Persistent MXFP4 MoE Decode (128B-aligned w1_blk8/w2_blk8, NO evict_first,
//    NO .L2::256B on sparse w2_col, FP32-accumulating FP16-MMA on hot experts).
// -----------------------------------------------------------------------------
namespace {

__device__ __forceinline__ void mx_transpose_4x4_u32_v5(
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

__device__ __forceinline__ int mx_swiz16_v5(int row, int byte_col) {
    return byte_col ^ (((row >> 1) & 3) << 4);
}

__device__ __forceinline__ float dot32_e2m1_h2_blk8_v5(uint4 w_raw, const uint4* s_x_kb) {
    const std::uint32_t w[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
    __half2 acc0             = __float2half2_rn(0.0f);
    __half2 acc1             = __float2half2_rn(0.0f);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 x_raw = s_x_kb[g];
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

// Associative Q37.26 signed fixed-point accumulation helpers (pure FP32, bit-exact deterministic).
// Max possible TP=1 M=1 contributions = 10 experts * 64 chunks = 640; 640 * 1e8 = 6.4e10 < 2^63 / 2^26 (1.374e11).
__device__ __forceinline__ std::int64_t f32_to_q26_v5(float val) {
    const float c = isnan(val) ? 0.0f : fminf(fmaxf(val, -1.0e8f), 1.0e8f);
    return static_cast<std::int64_t>(__float2ll_rn(c * 0x1p26f));
}

__device__ __forceinline__ void atomic_add_i64_v5(std::int64_t* dst, std::int64_t q) {
    if (q != 0LL) {
        atomicAdd(reinterpret_cast<unsigned long long*>(dst),
                  static_cast<unsigned long long>(q));
    }
}

__device__ __forceinline__ void atomic_add_q26_v5(std::int64_t* dst, float val) {
    if (val != 0.0f) atomic_add_i64_v5(dst, f32_to_q26_v5(val));
}

// 100% IN-PLACE SAFE (`w1_blk8 == w1` allowed, 0 B scratch): 1 CTA per 8-row tile (3 KiB SMEM).
__global__ __launch_bounds__(192) void moe_pack_w1_blk8_kernel(
    const std::uint8_t* w1, std::uint8_t* w1_blk8) {
    const std::int64_t tile_idx = static_cast<std::int64_t>(blockIdx.x);
    const int tid               = static_cast<int>(threadIdx.x);  // 0..191 (8 rows x 24 kb)
    const uint4* src            = reinterpret_cast<const uint4*>(w1) + tile_idx * 192;
    uint4* dst                  = reinterpret_cast<uint4*>(w1_blk8) + tile_idx * 192;
    __shared__ uint4 smem[192];
    smem[tid] = src[tid];
    __syncthreads();
    const int kb = tid >> 3;  // 0..23
    const int r8 = tid & 7;   // 0..7
    dst[tid]     = smem[r8 * 24 + kb];
}

// 100% IN-PLACE SAFE (`w2_blk8 == w2` allowed, 0 B scratch): 1 CTA per 8-row tile (8/16 KiB SMEM).
__global__ __launch_bounds__(256) void moe_pack_w2_blk8_kernel(
    const std::uint8_t* w2, std::int32_t k_blocks, std::uint8_t* w2_blk8) {
    extern __shared__ uint4 smem[];
    const std::int64_t tile_idx = static_cast<std::int64_t>(blockIdx.x);
    const int tile_u4           = k_blocks << 3;  // 512 (TP=2) or 1024 (TP=1)
    const int tid               = static_cast<int>(threadIdx.x);
    const uint4* src            = reinterpret_cast<const uint4*>(w2) + tile_idx * tile_u4;
    uint4* dst                  = reinterpret_cast<uint4*>(w2_blk8) + tile_idx * tile_u4;
    for (int i = tid; i < tile_u4; i += 256) smem[i] = src[i];
    __syncthreads();
    for (int i = tid; i < tile_u4; i += 256) {
        const int kb = i >> 3;
        const int r8 = i & 7;
        dst[i]       = smem[r8 * k_blocks + kb];
    }
}

// V5 M == 1 single-CTA prologue: zeros y_lat_i64 + cursor and pre-scales h_lat -> h_lat_fp16 ONCE.
// Entry boundary uses pdl_launch + pdl_wait() to overlap launch with moe_route; omits pdl_trigger()
// so the internal persistent kernel starts cleanly after prep without spinning on SMs.
__global__ __launch_bounds__(256) void moe_v5_prep_t1_kernel(
    const __nv_bfloat16* __restrict__ h_lat, __half* __restrict__ h_fp16,
    float* __restrict__ h_scale, std::int64_t* __restrict__ y_lat_i64,
    std::int32_t* __restrict__ cursor) {
    pdl_wait();

    const int tid              = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* h_coh = pdl_coherent(h_lat);
    __half* h_fp16_c           = pdl_coherent(h_fp16);
    float* h_scale_c           = pdl_coherent(h_scale);
    uint4* y4                  = reinterpret_cast<uint4*>(pdl_coherent(y_lat_i64));
    for (int i = tid; i < (kLatent >> 1); i += 256) {
        y4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid == 0 && cursor != nullptr) *pdl_coherent(cursor) = 0;

    __shared__ float s_wmax[3];
    float v[8];
    if (tid < 96) {
        const uint4 raw          = *reinterpret_cast<const uint4*>(h_coh + tid * 8);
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
        const float amax  = fmaxf(s_wmax[0], fmaxf(s_wmax[1], s_wmax[2]));
        const bool rs     = (amax > 256.0f) || (amax > 0.0f && amax < 1e-2f);
        const float scale = rs ? (amax * (1.0f / 256.0f)) : 1.0f;
        const float inv   = rs ? (256.0f / amax) : 1.0f;
        if (tid == 0) h_scale_c[0] = scale;
        __half2 h2[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h2[i] = __floats2half2_rn(v[2 * i] * inv, v[2 * i + 1] * inv);
        }
        reinterpret_cast<uint4*>(h_fp16_c)[tid] = *reinterpret_cast<const uint4*>(h2);
    }
}

__global__ __launch_bounds__(96) void moe_v5_cast_i64_to_bf16_kernel(
    const std::int64_t* __restrict__ y_lat_i64, __nv_bfloat16* __restrict__ y_lat_out) {
    pdl_trigger();
    const std::int64_t m  = static_cast<std::int64_t>(blockIdx.x);
    const int col         = static_cast<int>(threadIdx.x) * 8;
    const std::int64_t* p = y_lat_i64 + m * kLatent + col;
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16_rn(static_cast<float>(p[i]) * 0x1p-26f);
    }
    *reinterpret_cast<uint4*>(y_lat_out + m * kLatent + col) = *reinterpret_cast<const uint4*>(ob);
}

// V5 M == 1 Persistent Register-Accumulating Q37.26 Fused Up + ClampedRelu2 + Sparse Down.
template <int ChunkRows, int InterDim, int W1Warps = 6>
__global__ __launch_bounds__(W1Warps * 32, 3) void moe_v5_t1_pers_kernel(
    const __half* __restrict__ h_fp16, const float* __restrict__ h_scale,
    const std::int32_t* __restrict__ idx, const float* __restrict__ wts, Mxfp4Experts exp,
    std::int32_t* __restrict__ cursor, std::int64_t* __restrict__ y_lat_i64) {
    constexpr int kChunkNT = ChunkRows >> 3;
    constexpr int kChunkKB = ChunkRows >> 5;
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int k_in_4       = lane >> 3;
    const int r_in_8       = lane & 7;
    const int d0           = tid * 4;

    const std::int32_t inter_dim = (InterDim > 0) ? InterDim : exp.inter_dim;
    const int inter_nt           = inter_dim >> 3;
    const int k_blocks           = inter_dim >> 5;
    const int kg4                = k_blocks >> 2;
    const int num_chunks         = inter_dim / ChunkRows;
    const int total_tiles        = kTopK * num_chunks;

    __shared__ uint4 s_x[24][5];
    __shared__ __half s_act[ChunkRows];
    __shared__ std::uint32_t s_mask[kChunkKB];
    __shared__ std::int32_t s_ti;

    if (tid < 96) {
        s_x[tid >> 2][tid & 3] = reinterpret_cast<const uint4*>(h_fp16)[tid];
    }
    const float x_scale   = h_scale[0];
    std::int64_t y_acc[4] = {0LL, 0LL, 0LL, 0LL};
    __syncthreads();

    while (true) {
        if (tid == 0) s_ti = atomicAdd(cursor, 1);
        __syncthreads();
        const int ti = s_ti;
        if (ti >= total_tiles) break;

        const int pair = ti / num_chunks;
        const int ch   = ti % num_chunks;
        const int e    = __ldg(idx + pair);
        if (e < 0 || e >= kE) continue;
        const float wt     = __ldg(wts + pair);
        const int nt_start = ch * kChunkNT;
        const int kb_start = ch * kChunkKB;

        if (tid < kChunkKB) s_mask[tid] = 0u;
        __syncthreads();

        for (int nt_loc = warp; nt_loc < kChunkNT; nt_loc += W1Warps) {
            const int nt_glob       = nt_start + nt_loc;
            const int row_base      = nt_glob * 8;
            const std::uint8_t* wnt =
                exp.w1_blk8 + (static_cast<std::int64_t>(e) * inter_nt + nt_glob) * 24 * 128;
            uint4 w_cur = ld_nc256_u4(wnt + lane * 16);
            std::uint64_t s2w_l =
                (lane < 8)
                    ? ld_nc_u64(exp.w1_scale_s2 + static_cast<std::int64_t>(e) * inter_dim +
                                row_base + lane)
                    : 0ULL;
            const std::uint64_t s2w =
                static_cast<std::uint64_t>(
                    __shfl_sync(0xffffffffu, static_cast<unsigned>(s2w_l), r_in_8)) |
                (static_cast<std::uint64_t>(
                     __shfl_sync(0xffffffffu, static_cast<unsigned>(s2w_l >> 32), r_in_8))
                 << 32);
            const std::uint8_t* s_row =
                exp.w1_scale +
                (static_cast<std::int64_t>(e) * inter_dim + row_base + r_in_8) * 24;
            float dot = 0.0f;
#pragma unroll
            for (int kblk = 0; kblk < 6; ++kblk) {
                const uint4 w_nx = (kblk + 1 < 6)
                                       ? ld_nc256_u4(wnt + (kblk + 1) * 512 + lane * 16)
                                       : make_uint4(0u, 0u, 0u, 0u);
                const int kb     = kblk * 4 + k_in_4;
                const float sc =
                    mx::ue8m0_to_f32(static_cast<std::uint8_t>(decode_w1_s2_byte(s2w, s_row, kb)));
                dot   = fmaf(dot32_e2m1_h2_blk8_v5(w_cur, s_x[kb]), sc, dot);
                w_cur = w_nx;
            }
            dot *= x_scale;
            dot += __shfl_xor_sync(0xffffffffu, dot, 16);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            __half hv = __float2half_rn(0.0f);
            if (lane < 8) {
                hv                       = __float2half_rn(mx::clamped_relu2_f32(dot, dims::kClampedRelu2Max));
                s_act[nt_loc * 8 + lane] = hv;
            }
            const unsigned b =
                __ballot_sync(0xffffffffu, (lane < 8) && ((__half_as_ushort(hv) & 0x7FFFu) != 0u));
            if (lane == 0 && b != 0u) {
                atomicOr(&s_mask[nt_loc >> 2], (b & 0xFFu) << ((nt_loc & 3) * 8));
            }
        }
        __syncthreads();

        if (tid < 192) {
            std::uint8_t base_b[4], del_b[4];
            load_u8_vec<4>(exp.w2_col_s2_base + static_cast<std::int64_t>(e) * kLatent + d0,
                           base_b);
            const std::uint8_t* w2_exp =
                exp.w2_col + static_cast<std::int64_t>(e) * inter_dim * (kLatent / 2) + (d0 >> 1);
            const std::uint8_t* w2s_exp =
                exp.w2_scale + static_cast<std::int64_t>(e) * kLatent * k_blocks;
            const std::uint8_t* del_exp =
                exp.w2_col_s2_deltas + static_cast<std::int64_t>(e) * kg4 * kLatent + d0;

            float d_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int last_g     = -1;
#pragma unroll
            for (int kbl = 0; kbl < kChunkKB; ++kbl) {
                const int kb_glob = kb_start + kbl;
                std::uint32_t m =
                    s_mask[kbl] &
                    exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_glob];
                if (m == 0u) continue;
                const int g_glob = kb_glob >> 2;
                if (g_glob != last_g) {
                    load_u8_vec<4>(del_exp + static_cast<std::int64_t>(g_glob) * kLatent, del_b);
                    last_g = g_glob;
                }
                float sc[4];
                decode_s2_scales_f32<4>(base_b, del_b, kb_glob & 3, w2s_exp, d0, k_blocks, kb_glob,
                                        sc);
                const std::uint8_t* w_blk =
                    w2_exp + static_cast<std::int64_t>(kb_glob * 32) * (kLatent / 2);
                __half2 bh0 = __float2half2_rn(0.0f);
                __half2 bh1 = __float2half2_rn(0.0f);
                int j0      = __ffs(m) - 1;
                m &= (m - 1u);
                std::uint16_t r0 = ld_nc_u16(w_blk + static_cast<std::int64_t>(j0) * (kLatent / 2));
                bool h1          = (m != 0u);
                int j1           = 0;
                std::uint16_t r1 = 0u;
                if (h1) {
                    j1 = __ffs(m) - 1;
                    m &= (m - 1u);
                    r1 = ld_nc_u16(w_blk + static_cast<std::int64_t>(j1) * (kLatent / 2));
                }
                while (true) {
                    const bool h2    = (m != 0u);
                    int j2           = 0;
                    std::uint16_t r2 = 0u;
                    if (h2) {
                        j2 = __ffs(m) - 1;
                        m &= (m - 1u);
                        r2 = ld_nc_u16(w_blk + static_cast<std::int64_t>(j2) * (kLatent / 2));
                    }
                    std::uint32_t f0, f1;
                    mx::f16x2_from_e2m1x4(r0, f0, f1);
                    const __half2 xh = __half2half2(s_act[kbl * 32 + j0]);
                    bh0              = __hfma2(xh, *reinterpret_cast<const __half2*>(&f0), bh0);
                    bh1              = __hfma2(xh, *reinterpret_cast<const __half2*>(&f1), bh1);
                    if (!h1) break;
                    j0 = j1;
                    r0 = r1;
                    h1 = h2;
                    j1 = j2;
                    r1 = r2;
                }
                const float2 f0 = __half22float2(bh0);
                const float2 f1 = __half22float2(bh1);
                d_acc[0]        = fmaf(f0.x, sc[0], d_acc[0]);
                d_acc[1]        = fmaf(f0.y, sc[1], d_acc[1]);
                d_acc[2]        = fmaf(f1.x, sc[2], d_acc[2]);
                d_acc[3]        = fmaf(f1.y, sc[3], d_acc[3]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (d_acc[i] != 0.0f) y_acc[i] += f32_to_q26_v5(d_acc[i] * wt);
            }
        }
        __syncthreads();
    }

    if (tid < 192) {
        std::int64_t* dst = y_lat_i64 + d0;
#pragma unroll
        for (int i = 0; i < 4; ++i) atomic_add_i64_v5(dst + i, y_acc[i]);
    }
}

// V5 M >= 2 Single-CTA Queue Builder + Pre-Scaled FP16 h_lat Stager:
//   - Entry boundary uses pdl_launch + pdl_wait() to overlap launch with moe_route; omits
//     pdl_trigger() so concurrent Hot-MMA || SIMT kernels do not serialize on CUDA-Graph PDL.
//   - Zeros y_lat_i64 + cursors, converts all M tokens of h_lat -> h_lat_fp16 + h_lat_scale ONCE.
//   - Emits 1 compact MoeWorkTile per expert work-unit (persistent kernels derive chunk from ti).
//   - Splits cnt >= hot_thresh into <= 16-pair Hot-MMA tiles, sorts multi-token SIMT before singletons.
//   - Scatters gp in deterministic ascending pair order via parallel warp-ballot grouping.
__global__ __launch_bounds__(256) void moe_v5_build_queues_kernel(
    const __nv_bfloat16* __restrict__ h_lat, const std::int32_t* __restrict__ idx, std::int32_t M,
    std::int32_t inter_dim, std::int32_t hot_thresh, std::int32_t simt_max_c,
    __half* __restrict__ h_fp16, float* __restrict__ h_scale, std::int32_t* __restrict__ gp,
    MoeWorkTile* __restrict__ qs, std::int32_t* __restrict__ ns, std::int32_t* __restrict__ curs,
    MoeWorkTile* __restrict__ qh, std::int32_t* __restrict__ nh, std::int32_t* __restrict__ curh,
    std::int64_t* __restrict__ y_lat_i64) {
    pdl_wait();

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int tot    = M * kTopK;
    const int num_ch = inter_dim >> 7;  // 16 (TP=2) or 32 (TP=1)

    const __nv_bfloat16* h_coh = pdl_coherent(h_lat);
    const std::int32_t* idx_c  = pdl_coherent(idx);
    __half* h_fp16_c           = pdl_coherent(h_fp16);
    float* h_scale_c           = pdl_coherent(h_scale);
    std::int32_t* gp_c         = pdl_coherent(gp);
    MoeWorkTile* qs_c          = pdl_coherent(qs);
    std::int32_t* ns_c         = pdl_coherent(ns);
    std::int32_t* curs_c       = pdl_coherent(curs);
    MoeWorkTile* qh_c          = pdl_coherent(qh);
    std::int32_t* nh_c         = pdl_coherent(nh);
    std::int32_t* curh_c       = pdl_coherent(curh);
    uint4* y4                  = reinterpret_cast<uint4*>(pdl_coherent(y_lat_i64));

    for (int i = tid; i < (M * kLatent) >> 1; i += 256) {
        y4[i] = make_uint4(0u, 0u, 0u, 0u);
    }

    for (int m = warp; m < M; m += 8) {
        const __nv_bfloat16* hp = h_coh + static_cast<std::int64_t>(m) * kLatent;
        float v[24];
        float amax = 0.0f;
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            const uint4 raw          = *reinterpret_cast<const uint4*>(hp + (b * 32 + lane) * 8);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f       = __bfloat1622float2(x2[i]);
                v[b * 8 + 2 * i]     = f.x;
                v[b * 8 + 2 * i + 1] = f.y;
                amax                 = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const bool rs     = (amax > 256.0f) || (amax > 0.0f && amax < 1e-2f);
        const float scale = rs ? (amax * (1.0f / 256.0f)) : 1.0f;
        const float inv   = rs ? (256.0f / amax) : 1.0f;
        if (lane == 0) h_scale_c[m] = scale;
        uint4* dst_m = reinterpret_cast<uint4*>(h_fp16_c + static_cast<std::int64_t>(m) * kLatent);
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            __half2 h2[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h2[i] = __floats2half2_rn(v[b * 8 + 2 * i] * inv, v[b * 8 + 2 * i + 1] * inv);
            }
            dst_m[b * 32 + lane] = *reinterpret_cast<const uint4*>(h2);
        }
    }

    __shared__ std::uint32_t s_cnt[kE];
    __shared__ std::uint32_t s_cur[kE];
    __shared__ std::uint32_t s_wc[16];
    __shared__ std::uint32_t s_hi_n;
    __shared__ std::uint32_t s_lo_n;
    __shared__ std::uint32_t s_hot_n;
    __shared__ MoeWorkTile s_lo_tmp[kE];
    __shared__ std::int32_t s_idx[kMoeDecodeMaxTokens * kTopK];

    s_cnt[tid]       = 0u;
    s_cnt[tid + 256] = 0u;
    if (tid == 0) {
        s_hi_n  = 0u;
        s_lo_n  = 0u;
        s_hot_n = 0u;
        *curs_c = 0;
        *curh_c = 0;
    }
    __syncthreads();

    for (int i = tid; i < tot; i += 256) {
        const std::int32_t e = idx_c[i];
        s_idx[i]             = e;
        if (e >= 0 && e < kE) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    const std::uint32_t c0 = s_cnt[tid];
    const std::uint32_t c1 = s_cnt[tid + 256];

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

    std::uint32_t wc0, wc1;
    const std::uint32_t ec0 = warp_scan_excl(c0, lane, wc0);
    const std::uint32_t ec1 = warp_scan_excl(c1, lane, wc1);
    if (lane == 0) {
        s_wc[warp]     = wc0;
        s_wc[warp + 8] = wc1;
    }
    __syncthreads();

    if (warp == 0) {
        std::uint32_t tc;
        const std::uint32_t sc = warp_scan_excl(lane < 16 ? s_wc[lane] : 0u, lane, tc);
        if (lane < 16) s_wc[lane] = sc;
    }
    __syncthreads();

    const std::uint32_t max_c = (simt_max_c > 0) ? static_cast<std::uint32_t>(simt_max_c) : 0u;
    auto classify             = [&](int e, std::uint32_t c, std::uint32_t off) {
        if (c == 0u) return;
        s_cur[e] = off;
        if (static_cast<std::int32_t>(c) >= hot_thresh) {
            for (std::uint32_t t0 = 0u; t0 < c; t0 += 16u) {
                const std::uint32_t n16 = (c - t0 >= 16u) ? 16u : (c - t0);
                const std::uint32_t u   = atomicAdd(&s_hot_n, 1u);
                qh_c[u] = {e, static_cast<std::int32_t>(off + t0), static_cast<std::int32_t>(n16),
                           0};
            }
        } else if (c > 1u) {
            if (max_c > 0u && c > max_c) {
                for (std::uint32_t t0 = 0u; t0 < c; t0 += max_c) {
                    const std::uint32_t nc = (c - t0 >= max_c) ? max_c : (c - t0);
                    if (nc > 1u) {
                        const std::uint32_t u = atomicAdd(&s_hi_n, 1u);
                        qs_c[u] = {e, static_cast<std::int32_t>(off + t0),
                                   static_cast<std::int32_t>(nc), 0};
                    } else {
                        const std::uint32_t u = atomicAdd(&s_lo_n, 1u);
                        s_lo_tmp[u]           = {e, static_cast<std::int32_t>(off + t0), 1, 0};
                    }
                }
            } else {
                const std::uint32_t u = atomicAdd(&s_hi_n, 1u);
                qs_c[u] = {e, static_cast<std::int32_t>(off), static_cast<std::int32_t>(c), 0};
            }
        } else {
            const std::uint32_t u = atomicAdd(&s_lo_n, 1u);
            s_lo_tmp[u]           = {e, static_cast<std::int32_t>(off), 1, 0};
        }
    };
    classify(tid, c0, s_wc[warp] + ec0);
    classify(tid + 256, c1, s_wc[warp + 8] + ec1);
    __syncthreads();

    if (warp == 0) {
        if (lane == 0) {
            *ns_c =
                static_cast<std::int32_t>((s_hi_n + s_lo_n) * static_cast<std::uint32_t>(num_ch));
            *nh_c = static_cast<std::int32_t>(s_hot_n * static_cast<std::uint32_t>(num_ch));
        }
        const unsigned below_mask = (1u << lane) - 1u;
        for (int base = 0; base < tot; base += 32) {
            const int i          = base + lane;
            const std::int32_t e = (i < tot) ? s_idx[i] : -1;
            const bool valid     = (e >= 0 && e < kE);
            const unsigned vmask  = __ballot_sync(0xffffffffu, valid);
            const unsigned eq_all = __match_any_sync(0xffffffffu, e);
            const unsigned eq     = valid ? (eq_all & vmask) : 0u;
            const std::uint32_t rank =
                valid ? static_cast<std::uint32_t>(__popc(eq & below_mask)) : 0u;
            const std::uint32_t cur = valid ? s_cur[e] : 0u;
            __syncwarp(0xffffffffu);
            if (valid) {
                gp_c[cur + rank] = i;
                if (rank == 0u) {
                    s_cur[e] = cur + static_cast<std::uint32_t>(__popc(eq));
                }
            }
            __syncwarp(0xffffffffu);
        }
    } else {
        const std::uint32_t wtid = static_cast<std::uint32_t>(tid - 32);
        for (std::uint32_t u = wtid; u < s_lo_n; u += 224u) {
            qs_c[s_hi_n + u] = s_lo_tmp[u];
        }
    }
}

// V5 Small-M (M = 2..5) Cold Persistent Kernel:
//   - Stages ALL M pre-scaled FP16 h_lat tokens into SMEM ONCE at CTA startup (zero per-tile reload!).
//   - Compact 1-descriptor-per-expert queues (chunk derived from ti).
//   - 100% sparse w2_col + associative Q37.26 (1 atomic/tile, early-exit when *ns == 0).
//   - Tight register paths for n == 1, n == 2, and (for M >= 3) n == 3..4.
template <int M, int InterDim, int W1Warps = 6>
__global__ __launch_bounds__(W1Warps * 32, (W1Warps == 6 ? 4 : 3)) void
moe_v5_small_m_cold_pers_kernel(
    const __half* __restrict__ h_fp16, const float* __restrict__ h_scale,
    const float* __restrict__ wts, const std::int32_t* __restrict__ gp,
    const MoeWorkTile* __restrict__ qs, const std::int32_t* __restrict__ ns,
    std::int32_t* __restrict__ curs, Mxfp4Experts exp, std::int64_t* __restrict__ y_lat_i64) {
    constexpr int kChunkRows = 128;
    constexpr int kChunkNT   = 16;
    constexpr int kChunkKB   = 4;
    constexpr int kThreads   = W1Warps * 32;
    constexpr int kMaxN      = (M <= 2) ? 2 : 4;
    constexpr int kNumCh     = (InterDim > 0) ? (InterDim >> 7) : 0;
    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const int k_in_4         = lane >> 3;
    const int r_in_8         = lane & 7;
    const int d0             = tid * 4;

    const std::int32_t total = *ns;
    if (total <= 0) return;

    const std::int32_t inter_dim = (InterDim > 0) ? InterDim : exp.inter_dim;
    const int inter_nt           = inter_dim >> 3;
    const int k_blocks           = inter_dim >> 5;
    const int kg4                = k_blocks >> 2;
    const int num_ch             = (kNumCh > 0) ? kNumCh : (inter_dim >> 7);

    __shared__ uint4 s_x[M][24][5];
    __shared__ float s_xsc[M];
    __shared__ __half s_act[kMaxN][kChunkRows];
    __shared__ float s_dacc[kMaxN >= 3 ? kMaxN : 1][4][kMaxN >= 3 ? 192 : 1];
    __shared__ std::uint32_t s_mask[kChunkKB];
    __shared__ std::int32_t s_tok[kMaxN];
    __shared__ float s_wt[kMaxN];
    __shared__ std::int32_t s_ti;

    for (int idx = tid; idx < M * 96; idx += kThreads) {
        const int m   = idx / 96;
        const int pos = idx % 96;
        s_x[m][pos >> 2][pos & 3] =
            reinterpret_cast<const uint4*>(h_fp16 + static_cast<std::int64_t>(m) * kLatent)[pos];
    }
    if (tid < M) s_xsc[tid] = h_scale[tid];
    __syncthreads();

    while (true) {
        if (tid == 0) s_ti = atomicAdd(curs, 1);
        __syncthreads();
        const int ti = s_ti;
        if (ti >= total) break;

        const int u  = (kNumCh == 16) ? (ti >> 4) : ((kNumCh == 32) ? (ti >> 5) : (ti / num_ch));
        const int ch = (kNumCh == 16) ? (ti & 15) : ((kNumCh == 32) ? (ti & 31) : (ti % num_ch));
        const MoeWorkTile tile = qs[u];
        const int e            = tile.e;
        const int off          = tile.off;
        const int n            = tile.cnt;
        const int nt_start     = ch * kChunkNT;
        const int kb_start     = ch * kChunkKB;

        if (tid < n) {
            const int p = gp[off + tid];
            s_tok[tid]  = p / kTopK;
            s_wt[tid]   = __ldg(wts + p);
        }
        if (tid < kChunkKB) s_mask[tid] = 0u;
        __syncthreads();

        if (n == 1) {
            const int tok0   = s_tok[0];
            const float xsc0 = s_xsc[tok0];
            const float wt0  = s_wt[0];
            for (int nt_loc = warp; nt_loc < kChunkNT; nt_loc += W1Warps) {
                const int nt_glob       = nt_start + nt_loc;
                const int row_base      = nt_glob * 8;
                const std::uint8_t* wnt =
                    exp.w1_blk8 + (static_cast<std::int64_t>(e) * inter_nt + nt_glob) * 24 * 128;
                uint4 w_cur = ld_nc256_u4(wnt + lane * 16);
                std::uint64_t s2w_l =
                    (lane < 8)
                        ? ld_nc_u64(exp.w1_scale_s2 + static_cast<std::int64_t>(e) * inter_dim +
                                    row_base + lane)
                        : 0ULL;
                const std::uint64_t s2w =
                    static_cast<std::uint64_t>(
                        __shfl_sync(0xffffffffu, static_cast<unsigned>(s2w_l), r_in_8)) |
                    (static_cast<std::uint64_t>(
                         __shfl_sync(0xffffffffu, static_cast<unsigned>(s2w_l >> 32), r_in_8))
                     << 32);
                const std::uint8_t* s_row =
                    exp.w1_scale +
                    (static_cast<std::int64_t>(e) * inter_dim + row_base + r_in_8) * 24;
                float dot = 0.0f;
#pragma unroll
                for (int kblk = 0; kblk < 6; ++kblk) {
                    const uint4 w_nx = (kblk + 1 < 6)
                                           ? ld_nc256_u4(wnt + (kblk + 1) * 512 + lane * 16)
                                           : make_uint4(0u, 0u, 0u, 0u);
                    const int kb   = kblk * 4 + k_in_4;
                    const float sc = mx::ue8m0_to_f32(
                        static_cast<std::uint8_t>(decode_w1_s2_byte(s2w, s_row, kb)));
                    dot   = fmaf(dot32_e2m1_h2_blk8_v5(w_cur, s_x[tok0][kb]), sc, dot);
                    w_cur = w_nx;
                }
                dot *= xsc0;
                dot += __shfl_xor_sync(0xffffffffu, dot, 16);
                dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                __half hv = __float2half_rn(0.0f);
                if (lane < 8) {
                    hv = __float2half_rn(mx::clamped_relu2_f32(dot, dims::kClampedRelu2Max));
                    s_act[0][nt_loc * 8 + lane] = hv;
                }
                const unsigned b = __ballot_sync(
                    0xffffffffu, (lane < 8) && ((__half_as_ushort(hv) & 0x7FFFu) != 0u));
                if (lane == 0 && b != 0u) {
                    atomicOr(&s_mask[nt_loc >> 2], (b & 0xFFu) << ((nt_loc & 3) * 8));
                }
            }
            __syncthreads();

            if (tid < 192) {
                const std::uint32_t m0 =
                    s_mask[0] & exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start];
                const std::uint32_t m1 =
                    s_mask[1] &
                    exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 1];
                const std::uint32_t m2 =
                    s_mask[2] &
                    exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 2];
                const std::uint32_t m3 =
                    s_mask[3] &
                    exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 3];
                if ((m0 | m1 | m2 | m3) != 0u) {
                    std::uint8_t base_b[4], del_b[4];
                    load_u8_vec<4>(exp.w2_col_s2_base + static_cast<std::int64_t>(e) * kLatent + d0,
                                   base_b);
                    load_u8_vec<4>(exp.w2_col_s2_deltas +
                                       (static_cast<std::int64_t>(e) * kg4 + ch) * kLatent + d0,
                                   del_b);
                    const std::uint8_t* w2_exp =
                        exp.w2_col + static_cast<std::int64_t>(e) * inter_dim * (kLatent / 2) +
                        (d0 >> 1);
                    const std::uint8_t* w2s_exp =
                        exp.w2_scale + static_cast<std::int64_t>(e) * kLatent * k_blocks;
                    const std::uint32_t masks[4] = {m0, m1, m2, m3};
                    float d_acc[4]               = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int kbl = 0; kbl < 4; ++kbl) {
                        std::uint32_t m = masks[kbl];
                        if (m == 0u) continue;
                        const int kb_glob = kb_start + kbl;
                        float sc[4];
                        decode_s2_scales_f32<4>(base_b, del_b, kbl, w2s_exp, d0, k_blocks, kb_glob,
                                                sc);
                        const std::uint8_t* w_blk =
                            w2_exp + static_cast<std::int64_t>(kb_glob * 32) * (kLatent / 2);
                        __half2 bh0 = __float2half2_rn(0.0f);
                        __half2 bh1 = __float2half2_rn(0.0f);
                        int j0      = __ffs(m) - 1;
                        m &= (m - 1u);
                        std::uint16_t r0 =
                            ld_nc_u16(w_blk + static_cast<std::int64_t>(j0) * (kLatent / 2));
                        bool h1          = (m != 0u);
                        int j1           = 0;
                        std::uint16_t r1 = 0u;
                        if (h1) {
                            j1 = __ffs(m) - 1;
                            m &= (m - 1u);
                            r1 = ld_nc_u16(w_blk + static_cast<std::int64_t>(j1) * (kLatent / 2));
                        }
                        while (true) {
                            const bool h2    = (m != 0u);
                            int j2           = 0;
                            std::uint16_t r2 = 0u;
                            if (h2) {
                                j2 = __ffs(m) - 1;
                                m &= (m - 1u);
                                r2 = ld_nc_u16(w_blk + static_cast<std::int64_t>(j2) * (kLatent / 2));
                            }
                            std::uint32_t f0, f1;
                            mx::f16x2_from_e2m1x4(r0, f0, f1);
                            const __half2 xh = __half2half2(s_act[0][kbl * 32 + j0]);
                            bh0 = __hfma2(xh, *reinterpret_cast<const __half2*>(&f0), bh0);
                            bh1 = __hfma2(xh, *reinterpret_cast<const __half2*>(&f1), bh1);
                            if (!h1) break;
                            j0 = j1;
                            r0 = r1;
                            h1 = h2;
                            j1 = j2;
                            r1 = r2;
                        }
                        const float2 f0 = __half22float2(bh0);
                        const float2 f1 = __half22float2(bh1);
                        d_acc[0]        = fmaf(f0.x, sc[0], d_acc[0]);
                        d_acc[1]        = fmaf(f0.y, sc[1], d_acc[1]);
                        d_acc[2]        = fmaf(f1.x, sc[2], d_acc[2]);
                        d_acc[3]        = fmaf(f1.y, sc[3], d_acc[3]);
                    }
                    std::int64_t* dst =
                        y_lat_i64 + static_cast<std::int64_t>(tok0) * kLatent + d0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) atomic_add_q26_v5(dst + i, d_acc[i] * wt0);
                }
            }
        } else if (n == 2) {
            const int tok0   = s_tok[0];
            const int tok1   = s_tok[1];
            const float xsc0 = s_xsc[tok0];
            const float xsc1 = s_xsc[tok1];
            for (int nt_loc = warp; nt_loc < kChunkNT; nt_loc += W1Warps) {
                const int nt_glob       = nt_start + nt_loc;
                const int row_base      = nt_glob * 8;
                const std::uint8_t* wnt =
                    exp.w1_blk8 + (static_cast<std::int64_t>(e) * inter_nt + nt_glob) * 24 * 128;
                uint4 w_cur = ld_nc256_u4(wnt + lane * 16);
                std::uint64_t s2w_l =
                    (lane < 8)
                        ? ld_nc_u64(exp.w1_scale_s2 + static_cast<std::int64_t>(e) * inter_dim +
                                    row_base + lane)
                        : 0ULL;
                const std::uint64_t s2w =
                    static_cast<std::uint64_t>(
                        __shfl_sync(0xffffffffu, static_cast<unsigned>(s2w_l), r_in_8)) |
                    (static_cast<std::uint64_t>(
                         __shfl_sync(0xffffffffu, static_cast<unsigned>(s2w_l >> 32), r_in_8))
                     << 32);
                const std::uint8_t* s_row =
                    exp.w1_scale +
                    (static_cast<std::int64_t>(e) * inter_dim + row_base + r_in_8) * 24;
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (int kblk = 0; kblk < 6; ++kblk) {
                    const uint4 w_nx = (kblk + 1 < 6)
                                           ? ld_nc256_u4(wnt + (kblk + 1) * 512 + lane * 16)
                                           : make_uint4(0u, 0u, 0u, 0u);
                    const int kb   = kblk * 4 + k_in_4;
                    const float sc = mx::ue8m0_to_f32(
                        static_cast<std::uint8_t>(decode_w1_s2_byte(s2w, s_row, kb)));
                    const std::uint32_t w[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
                    __half2 bh0              = __float2half2_rn(0.0f);
                    __half2 bh1              = __float2half2_rn(0.0f);
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        std::uint32_t f16x2[4];
                        mx::f16x2_from_e2m1x8(w[g], f16x2);
                        const __half2* w2 = reinterpret_cast<const __half2*>(f16x2);
                        const uint4 xv0   = s_x[tok0][kb][g];
                        const uint4 xv1   = s_x[tok1][kb][g];
                        const __half2* x0 = reinterpret_cast<const __half2*>(&xv0);
                        const __half2* x1 = reinterpret_cast<const __half2*>(&xv1);
                        bh0 = __hfma2(x0[0], w2[0], bh0);
                        bh0 = __hfma2(x0[1], w2[1], bh0);
                        bh0 = __hfma2(x0[2], w2[2], bh0);
                        bh0 = __hfma2(x0[3], w2[3], bh0);
                        bh1 = __hfma2(x1[0], w2[0], bh1);
                        bh1 = __hfma2(x1[1], w2[1], bh1);
                        bh1 = __hfma2(x1[2], w2[2], bh1);
                        bh1 = __hfma2(x1[3], w2[3], bh1);
                    }
                    const float2 f0 = __half22float2(bh0);
                    const float2 f1 = __half22float2(bh1);
                    a0              = fmaf(f0.x + f0.y, sc, a0);
                    a1              = fmaf(f1.x + f1.y, sc, a1);
                    w_cur           = w_nx;
                }
                a0 *= xsc0;
                a0 += __shfl_xor_sync(0xffffffffu, a0, 16);
                a0 += __shfl_xor_sync(0xffffffffu, a0, 8);
                a1 *= xsc1;
                a1 += __shfl_xor_sync(0xffffffffu, a1, 16);
                a1 += __shfl_xor_sync(0xffffffffu, a1, 8);
                bool any_nz = false;
                if (lane < 8) {
                    const __half h0 =
                        __float2half_rn(mx::clamped_relu2_f32(a0, dims::kClampedRelu2Max));
                    const __half h1 =
                        __float2half_rn(mx::clamped_relu2_f32(a1, dims::kClampedRelu2Max));
                    s_act[0][nt_loc * 8 + lane] = h0;
                    s_act[1][nt_loc * 8 + lane] = h1;
                    any_nz = ((__half_as_ushort(h0) | __half_as_ushort(h1)) & 0x7FFFu) != 0u;
                }
                const unsigned b = __ballot_sync(0xffffffffu, (lane < 8) && any_nz);
                if (lane == 0 && b != 0u) {
                    atomicOr(&s_mask[nt_loc >> 2], (b & 0xFFu) << ((nt_loc & 3) * 8));
                }
            }
            __syncthreads();

            if (tid < 192) {
                const std::uint32_t m0 =
                    s_mask[0] & exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start];
                const std::uint32_t m1 =
                    s_mask[1] &
                    exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 1];
                const std::uint32_t m2 =
                    s_mask[2] &
                    exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 2];
                const std::uint32_t m3 =
                    s_mask[3] &
                    exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 3];
                if ((m0 | m1 | m2 | m3) != 0u) {
                    std::uint8_t base_b[4], del_b[4];
                    load_u8_vec<4>(exp.w2_col_s2_base + static_cast<std::int64_t>(e) * kLatent + d0,
                                   base_b);
                    load_u8_vec<4>(exp.w2_col_s2_deltas +
                                       (static_cast<std::int64_t>(e) * kg4 + ch) * kLatent + d0,
                                   del_b);
                    const std::uint8_t* w2_exp =
                        exp.w2_col + static_cast<std::int64_t>(e) * inter_dim * (kLatent / 2) +
                        (d0 >> 1);
                    const std::uint8_t* w2s_exp =
                        exp.w2_scale + static_cast<std::int64_t>(e) * kLatent * k_blocks;
                    const std::uint32_t masks[4] = {m0, m1, m2, m3};
                    float d0a[4]                 = {0.0f, 0.0f, 0.0f, 0.0f};
                    float d1a[4]                 = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int kbl = 0; kbl < 4; ++kbl) {
                        std::uint32_t m = masks[kbl];
                        if (m == 0u) continue;
                        const int kb_glob = kb_start + kbl;
                        float sc[4];
                        decode_s2_scales_f32<4>(base_b, del_b, kbl, w2s_exp, d0, k_blocks, kb_glob,
                                                sc);
                        const std::uint8_t* w_blk =
                            w2_exp + static_cast<std::int64_t>(kb_glob * 32) * (kLatent / 2);
                        __half2 bh00 = __float2half2_rn(0.0f), bh01 = __float2half2_rn(0.0f);
                        __half2 bh10 = __float2half2_rn(0.0f), bh11 = __float2half2_rn(0.0f);
                        int j0 = __ffs(m) - 1;
                        m &= (m - 1u);
                        std::uint16_t r0 =
                            ld_nc_u16(w_blk + static_cast<std::int64_t>(j0) * (kLatent / 2));
                        bool h1          = (m != 0u);
                        int j1           = 0;
                        std::uint16_t r1 = 0u;
                        if (h1) {
                            j1 = __ffs(m) - 1;
                            m &= (m - 1u);
                            r1 = ld_nc_u16(w_blk + static_cast<std::int64_t>(j1) * (kLatent / 2));
                        }
                        while (true) {
                            const bool h2    = (m != 0u);
                            int j2           = 0;
                            std::uint16_t r2 = 0u;
                            if (h2) {
                                j2 = __ffs(m) - 1;
                                m &= (m - 1u);
                                r2 = ld_nc_u16(w_blk + static_cast<std::int64_t>(j2) * (kLatent / 2));
                            }
                            std::uint32_t f0, f1;
                            mx::f16x2_from_e2m1x4(r0, f0, f1);
                            const __half2 w0 = *reinterpret_cast<const __half2*>(&f0);
                            const __half2 w1 = *reinterpret_cast<const __half2*>(&f1);
                            const int r_loc  = kbl * 32 + j0;
                            const __half2 x0 = __half2half2(s_act[0][r_loc]);
                            const __half2 x1 = __half2half2(s_act[1][r_loc]);
                            bh00             = __hfma2(x0, w0, bh00);
                            bh01             = __hfma2(x0, w1, bh01);
                            bh10             = __hfma2(x1, w0, bh10);
                            bh11             = __hfma2(x1, w1, bh11);
                            if (!h1) break;
                            j0 = j1;
                            r0 = r1;
                            h1 = h2;
                            j1 = j2;
                            r1 = r2;
                        }
                        const float2 f00 = __half22float2(bh00), f01 = __half22float2(bh01);
                        const float2 f10 = __half22float2(bh10), f11 = __half22float2(bh11);
                        d0a[0] = fmaf(f00.x, sc[0], d0a[0]);
                        d0a[1] = fmaf(f00.y, sc[1], d0a[1]);
                        d0a[2] = fmaf(f01.x, sc[2], d0a[2]);
                        d0a[3] = fmaf(f01.y, sc[3], d0a[3]);
                        d1a[0] = fmaf(f10.x, sc[0], d1a[0]);
                        d1a[1] = fmaf(f10.y, sc[1], d1a[1]);
                        d1a[2] = fmaf(f11.x, sc[2], d1a[2]);
                        d1a[3] = fmaf(f11.y, sc[3], d1a[3]);
                    }
                    const float wt0    = s_wt[0];
                    const float wt1    = s_wt[1];
                    std::int64_t* dst0 = y_lat_i64 + static_cast<std::int64_t>(tok0) * kLatent + d0;
                    std::int64_t* dst1 = y_lat_i64 + static_cast<std::int64_t>(tok1) * kLatent + d0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        atomic_add_q26_v5(dst0 + i, d0a[i] * wt0);
                        atomic_add_q26_v5(dst1 + i, d1a[i] * wt1);
                    }
                }
            }
        } else if constexpr (kMaxN >= 3) {
            for (int nt_loc = warp; nt_loc < kChunkNT; nt_loc += W1Warps) {
                const int nt_glob       = nt_start + nt_loc;
                const int row_base      = nt_glob * 8;
                const std::uint8_t* wnt =
                    exp.w1_blk8 + (static_cast<std::int64_t>(e) * inter_nt + nt_glob) * 24 * 128;
                uint4 w_cur = ld_nc256_u4(wnt + lane * 16);
                std::uint64_t s2w_l =
                    (lane < 8)
                        ? ld_nc_u64(exp.w1_scale_s2 + static_cast<std::int64_t>(e) * inter_dim +
                                    row_base + lane)
                        : 0ULL;
                const std::uint64_t s2w =
                    static_cast<std::uint64_t>(
                        __shfl_sync(0xffffffffu, static_cast<unsigned>(s2w_l), r_in_8)) |
                    (static_cast<std::uint64_t>(
                         __shfl_sync(0xffffffffu, static_cast<unsigned>(s2w_l >> 32), r_in_8))
                     << 32);
                const std::uint8_t* s_row =
                    exp.w1_scale +
                    (static_cast<std::int64_t>(e) * inter_dim + row_base + r_in_8) * 24;
                float acc[kMaxN];
#pragma unroll
                for (int t = 0; t < kMaxN; ++t) acc[t] = 0.0f;
#pragma unroll
                for (int kblk = 0; kblk < 6; ++kblk) {
                    const uint4 w_nx = (kblk + 1 < 6)
                                           ? ld_nc256_u4(wnt + (kblk + 1) * 512 + lane * 16)
                                           : make_uint4(0u, 0u, 0u, 0u);
                    const int kb   = kblk * 4 + k_in_4;
                    const float sc = mx::ue8m0_to_f32(
                        static_cast<std::uint8_t>(decode_w1_s2_byte(s2w, s_row, kb)));
                    const std::uint32_t w[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
                    __half2 bh[kMaxN];
#pragma unroll
                    for (int t = 0; t < kMaxN; ++t) bh[t] = __float2half2_rn(0.0f);
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        std::uint32_t f16x2[4];
                        mx::f16x2_from_e2m1x8(w[g], f16x2);
                        const __half2* w2 = reinterpret_cast<const __half2*>(f16x2);
#pragma unroll
                        for (int t = 0; t < kMaxN; ++t) {
                            if (t < n) {
                                const uint4 xvt   = s_x[s_tok[t]][kb][g];
                                const __half2* xt = reinterpret_cast<const __half2*>(&xvt);
                                bh[t]             = __hfma2(xt[0], w2[0], bh[t]);
                                bh[t]             = __hfma2(xt[1], w2[1], bh[t]);
                                bh[t]             = __hfma2(xt[2], w2[2], bh[t]);
                                bh[t]             = __hfma2(xt[3], w2[3], bh[t]);
                            }
                        }
                    }
#pragma unroll
                    for (int t = 0; t < kMaxN; ++t) {
                        if (t < n) {
                            const float2 f = __half22float2(bh[t]);
                            acc[t]         = fmaf(f.x + f.y, sc, acc[t]);
                        }
                    }
                    w_cur = w_nx;
                }
                bool any_nz = false;
#pragma unroll
                for (int t = 0; t < kMaxN; ++t) {
                    if (t < n) {
                        acc[t] *= s_xsc[s_tok[t]];
                        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 16);
                        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 8);
                        if (lane < 8) {
                            const __half hv = __float2half_rn(
                                mx::clamped_relu2_f32(acc[t], dims::kClampedRelu2Max));
                            s_act[t][nt_loc * 8 + lane] = hv;
                            if ((__half_as_ushort(hv) & 0x7FFFu) != 0u) any_nz = true;
                        }
                    }
                }
                const unsigned b = __ballot_sync(0xffffffffu, (lane < 8) && any_nz);
                if (lane == 0 && b != 0u) {
                    atomicOr(&s_mask[nt_loc >> 2], (b & 0xFFu) << ((nt_loc & 3) * 8));
                }
            }
            __syncthreads();

            if (tid < 192) {
                const std::uint32_t m0 =
                    s_mask[0] & exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start];
                const std::uint32_t m1 =
                    s_mask[1] &
                    exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 1];
                const std::uint32_t m2 =
                    s_mask[2] &
                    exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 2];
                const std::uint32_t m3 =
                    s_mask[3] &
                    exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 3];
                if ((m0 | m1 | m2 | m3) != 0u) {
                    std::uint8_t base_b[4], del_b[4];
                    load_u8_vec<4>(exp.w2_col_s2_base + static_cast<std::int64_t>(e) * kLatent + d0,
                                   base_b);
                    load_u8_vec<4>(exp.w2_col_s2_deltas +
                                       (static_cast<std::int64_t>(e) * kg4 + ch) * kLatent + d0,
                                   del_b);
                    const std::uint8_t* w2_exp =
                        exp.w2_col + static_cast<std::int64_t>(e) * inter_dim * (kLatent / 2) +
                        (d0 >> 1);
                    const std::uint8_t* w2s_exp =
                        exp.w2_scale + static_cast<std::int64_t>(e) * kLatent * k_blocks;
                    const std::uint32_t masks[4] = {m0, m1, m2, m3};
#pragma unroll
                    for (int t = 0; t < kMaxN; ++t) {
                        if (t < n) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) s_dacc[t][i][tid] = 0.0f;
                        }
                    }
#pragma unroll
                    for (int kbl = 0; kbl < 4; ++kbl) {
                        std::uint32_t m = masks[kbl];
                        if (m == 0u) continue;
                        const int kb_glob = kb_start + kbl;
                        float sc[4];
                        decode_s2_scales_f32<4>(base_b, del_b, kbl, w2s_exp, d0, k_blocks, kb_glob,
                                                sc);
                        const std::uint8_t* w_blk =
                            w2_exp + static_cast<std::int64_t>(kb_glob * 32) * (kLatent / 2);
                        __half2 bh[kMaxN][2];
#pragma unroll
                        for (int t = 0; t < kMaxN; ++t) {
                            bh[t][0] = __float2half2_rn(0.0f);
                            bh[t][1] = __float2half2_rn(0.0f);
                        }
                        int j0 = __ffs(m) - 1;
                        m &= (m - 1u);
                        std::uint16_t r0 =
                            ld_nc_u16(w_blk + static_cast<std::int64_t>(j0) * (kLatent / 2));
                        bool h1          = (m != 0u);
                        int j1           = 0;
                        std::uint16_t r1 = 0u;
                        if (h1) {
                            j1 = __ffs(m) - 1;
                            m &= (m - 1u);
                            r1 = ld_nc_u16(w_blk + static_cast<std::int64_t>(j1) * (kLatent / 2));
                        }
                        while (true) {
                            const bool h2    = (m != 0u);
                            int j2           = 0;
                            std::uint16_t r2 = 0u;
                            if (h2) {
                                j2 = __ffs(m) - 1;
                                m &= (m - 1u);
                                r2 = ld_nc_u16(w_blk + static_cast<std::int64_t>(j2) * (kLatent / 2));
                            }
                            std::uint32_t f0, f1;
                            mx::f16x2_from_e2m1x4(r0, f0, f1);
                            const __half2 w0 = *reinterpret_cast<const __half2*>(&f0);
                            const __half2 w1 = *reinterpret_cast<const __half2*>(&f1);
                            const int r_loc  = kbl * 32 + j0;
#pragma unroll
                            for (int t = 0; t < kMaxN; ++t) {
                                if (t < n) {
                                    const __half2 xt = __half2half2(s_act[t][r_loc]);
                                    bh[t][0]         = __hfma2(xt, w0, bh[t][0]);
                                    bh[t][1]         = __hfma2(xt, w1, bh[t][1]);
                                }
                            }
                            if (!h1) break;
                            j0 = j1;
                            r0 = r1;
                            h1 = h2;
                            j1 = j2;
                            r1 = r2;
                        }
#pragma unroll
                        for (int t = 0; t < kMaxN; ++t) {
                            if (t < n) {
                                const float2 f0   = __half22float2(bh[t][0]);
                                const float2 f1   = __half22float2(bh[t][1]);
                                s_dacc[t][0][tid] = fmaf(f0.x, sc[0], s_dacc[t][0][tid]);
                                s_dacc[t][1][tid] = fmaf(f0.y, sc[1], s_dacc[t][1][tid]);
                                s_dacc[t][2][tid] = fmaf(f1.x, sc[2], s_dacc[t][2][tid]);
                                s_dacc[t][3][tid] = fmaf(f1.y, sc[3], s_dacc[t][3][tid]);
                            }
                        }
                    }
#pragma unroll
                    for (int t = 0; t < kMaxN; ++t) {
                        if (t < n) {
                            const float wt = s_wt[t];
                            std::int64_t* dst =
                                y_lat_i64 + static_cast<std::int64_t>(s_tok[t]) * kLatent + d0;
                            atomic_add_q26_v5(dst + 0, s_dacc[t][0][tid] * wt);
                            atomic_add_q26_v5(dst + 1, s_dacc[t][1][tid] * wt);
                            atomic_add_q26_v5(dst + 2, s_dacc[t][2][tid] * wt);
                            atomic_add_q26_v5(dst + 3, s_dacc[t][3][tid] * wt);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// V5 General Persistent Fused Sparse SIMT Kernel (pre-staged h_fp16, compact queue, Q37.26):
//   - Dedicated n==1 and n==2 register-accumulated paths.
//   - n>=3 uses bank-conflict-free SMEM union s_dacc[MaxPass][4][192] (reusing s_x after W1).
//   - Defers w2_col_s2_base/deltas loads until after W1 when W2 mask is non-zero.
template <int MaxPass, int InterDim, int W1Warps = 6>
__global__ __launch_bounds__(W1Warps * 32, (W1Warps == 6 ? 4 : 3)) void
moe_v5_simt_u16_pers_kernel(
    const __half* __restrict__ h_fp16, const float* __restrict__ h_scale,
    const float* __restrict__ wts, const std::int32_t* __restrict__ gp,
    const MoeWorkTile* __restrict__ qs, const std::int32_t* __restrict__ ns,
    std::int32_t* __restrict__ curs, Mxfp4Experts exp, std::int64_t* __restrict__ y_lat_i64) {
    constexpr int kChunkRows = 128;
    constexpr int kChunkNT   = 16;
    constexpr int kChunkKB   = 4;
    constexpr int kThreads   = W1Warps * 32;
    constexpr int kNumCh     = (InterDim > 0) ? (InterDim >> 7) : 0;
    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const int k_in_4         = lane >> 3;
    const int r_in_8         = lane & 7;
    const int d0             = tid * 4;

    const std::int32_t total = *ns;
    if (total <= 0) return;

    const std::int32_t inter_dim = (InterDim > 0) ? InterDim : exp.inter_dim;
    const int inter_nt           = inter_dim >> 3;
    const int k_blocks           = inter_dim >> 5;
    const int kg4                = k_blocks >> 2;
    const int num_ch             = (kNumCh > 0) ? kNumCh : (inter_dim >> 7);

    const __half* h_fp16_c   = h_fp16;
    const float* h_scale_c   = h_scale;
    const float* wts_c       = wts;
    const std::int32_t* gp_c = gp;
    const MoeWorkTile* qs_c  = qs;
    std::int32_t* curs_c     = curs;
    std::int64_t* y_coh      = y_lat_i64;

    union SmemXAcc {
        uint4 s_x[MaxPass][24][5];
        float s_dacc[MaxPass][4][192];
    };
    __shared__ SmemXAcc sm;
    __shared__ float s_xsc[MaxPass];
    __shared__ float s_wt[MaxPass];
    __shared__ std::int32_t s_tok[MaxPass];
    __shared__ __half s_act[MaxPass][kChunkRows];
    __shared__ std::uint32_t s_mask[kChunkKB];
    __shared__ std::int32_t s_ti;

    while (true) {
        if (tid == 0) s_ti = atomicAdd(curs_c, 1);
        __syncthreads();
        const int ti = s_ti;
        if (ti >= total) break;

        const int u  = (kNumCh == 16) ? (ti >> 4) : ((kNumCh == 32) ? (ti >> 5) : (ti / num_ch));
        const int ch = (kNumCh == 16) ? (ti & 15) : ((kNumCh == 32) ? (ti & 31) : (ti % num_ch));
        const MoeWorkTile tile = qs_c[u];
        const int e            = tile.e;
        const int off          = tile.off;
        const int cnt          = tile.cnt;
        const int nt_start     = ch * kChunkNT;
        const int kb_start     = ch * kChunkKB;

        const std::uint8_t* w2_exp =
            exp.w2_col + static_cast<std::int64_t>(e) * inter_dim * (kLatent / 2) + (d0 >> 1);
        const std::uint8_t* w2s_exp =
            exp.w2_scale + static_cast<std::int64_t>(e) * kLatent * k_blocks;

        for (int t0 = 0; t0 < cnt; t0 += MaxPass) {
            const int n = (cnt - t0 >= MaxPass) ? MaxPass : (cnt - t0);
            if (tid < n) {
                const int p  = gp_c[off + t0 + tid];
                const int tk = p / kTopK;
                s_tok[tid]   = tk;
                s_xsc[tid]   = h_scale_c[tk];
                s_wt[tid]    = wts_c[p];
            }
            if (tid < kChunkKB) s_mask[tid] = 0u;
            __syncthreads();

            for (int idx = tid; idx < n * 96; idx += kThreads) {
                const int t   = idx / 96;
                const int pos = idx % 96;
                sm.s_x[t][pos >> 2][pos & 3] = reinterpret_cast<const uint4*>(
                    h_fp16_c + static_cast<std::int64_t>(s_tok[t]) * kLatent)[pos];
            }
            __syncthreads();

            if (n == 1) {
                const float xsc0 = s_xsc[0];
                for (int nt_loc = warp; nt_loc < kChunkNT; nt_loc += W1Warps) {
                    const int nt_glob       = nt_start + nt_loc;
                    const int row_base      = nt_glob * 8;
                    const std::uint8_t* wnt =
                        exp.w1_blk8 + (static_cast<std::int64_t>(e) * inter_nt + nt_glob) * 24 * 128;
                    uint4 w_cur = ld_nc256_u4(wnt + lane * 16);
                    std::uint64_t s2w_l =
                        (lane < 8)
                            ? ld_nc_u64(exp.w1_scale_s2 + static_cast<std::int64_t>(e) * inter_dim +
                                        row_base + lane)
                            : 0ULL;
                    const std::uint64_t s2w =
                        static_cast<std::uint64_t>(
                            __shfl_sync(0xffffffffu, static_cast<unsigned>(s2w_l), r_in_8)) |
                        (static_cast<std::uint64_t>(__shfl_sync(
                             0xffffffffu, static_cast<unsigned>(s2w_l >> 32), r_in_8))
                         << 32);
                    const std::uint8_t* s_row =
                        exp.w1_scale +
                        (static_cast<std::int64_t>(e) * inter_dim + row_base + r_in_8) * 24;
                    float dot = 0.0f;
#pragma unroll
                    for (int kblk = 0; kblk < 6; ++kblk) {
                        const uint4 w_nx = (kblk + 1 < 6)
                                               ? ld_nc256_u4(wnt + (kblk + 1) * 512 + lane * 16)
                                               : make_uint4(0u, 0u, 0u, 0u);
                        const int kb   = kblk * 4 + k_in_4;
                        const float sc = mx::ue8m0_to_f32(
                            static_cast<std::uint8_t>(decode_w1_s2_byte(s2w, s_row, kb)));
                        dot   = fmaf(dot32_e2m1_h2_blk8_v5(w_cur, sm.s_x[0][kb]), sc, dot);
                        w_cur = w_nx;
                    }
                    dot *= xsc0;
                    dot += __shfl_xor_sync(0xffffffffu, dot, 16);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                    __half hv = __float2half_rn(0.0f);
                    if (lane < 8) {
                        hv = __float2half_rn(mx::clamped_relu2_f32(dot, dims::kClampedRelu2Max));
                        s_act[0][nt_loc * 8 + lane] = hv;
                    }
                    const unsigned b = __ballot_sync(
                        0xffffffffu, (lane < 8) && ((__half_as_ushort(hv) & 0x7FFFu) != 0u));
                    if (lane == 0 && b != 0u) {
                        atomicOr(&s_mask[nt_loc >> 2], (b & 0xFFu) << ((nt_loc & 3) * 8));
                    }
                }
                __syncthreads();

                if (tid < 192) {
                    const std::uint32_t m0 =
                        s_mask[0] &
                        exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start];
                    const std::uint32_t m1 =
                        s_mask[1] &
                        exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 1];
                    const std::uint32_t m2 =
                        s_mask[2] &
                        exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 2];
                    const std::uint32_t m3 =
                        s_mask[3] &
                        exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 3];
                    if ((m0 | m1 | m2 | m3) != 0u) {
                        std::uint8_t base_b[4], del_b[4];
                        load_u8_vec<4>(
                            exp.w2_col_s2_base + static_cast<std::int64_t>(e) * kLatent + d0,
                            base_b);
                        load_u8_vec<4>(exp.w2_col_s2_deltas +
                                           (static_cast<std::int64_t>(e) * kg4 + ch) * kLatent + d0,
                                       del_b);
                        const std::uint32_t masks[4] = {m0, m1, m2, m3};
                        float d_acc[4]               = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                        for (int kbl = 0; kbl < 4; ++kbl) {
                            std::uint32_t m = masks[kbl];
                            if (m == 0u) continue;
                            const int kb_glob = kb_start + kbl;
                            float sc[4];
                            decode_s2_scales_f32<4>(base_b, del_b, kbl, w2s_exp, d0, k_blocks,
                                                    kb_glob, sc);
                            const std::uint8_t* w_blk =
                                w2_exp + static_cast<std::int64_t>(kb_glob * 32) * (kLatent / 2);
                            __half2 bh0 = __float2half2_rn(0.0f);
                            __half2 bh1 = __float2half2_rn(0.0f);
                            int j0      = __ffs(m) - 1;
                            m &= (m - 1u);
                            std::uint16_t r0 =
                                ld_nc_u16(w_blk + static_cast<std::int64_t>(j0) * (kLatent / 2));
                            bool h1          = (m != 0u);
                            int j1           = 0;
                            std::uint16_t r1 = 0u;
                            if (h1) {
                                j1 = __ffs(m) - 1;
                                m &= (m - 1u);
                                r1 = ld_nc_u16(w_blk + static_cast<std::int64_t>(j1) * (kLatent / 2));
                            }
                            while (true) {
                                const bool h2    = (m != 0u);
                                int j2           = 0;
                                std::uint16_t r2 = 0u;
                                if (h2) {
                                    j2 = __ffs(m) - 1;
                                    m &= (m - 1u);
                                    r2 = ld_nc_u16(w_blk +
                                                   static_cast<std::int64_t>(j2) * (kLatent / 2));
                                }
                                std::uint32_t f0, f1;
                                mx::f16x2_from_e2m1x4(r0, f0, f1);
                                const __half2 xh = __half2half2(s_act[0][kbl * 32 + j0]);
                                bh0 = __hfma2(xh, *reinterpret_cast<const __half2*>(&f0), bh0);
                                bh1 = __hfma2(xh, *reinterpret_cast<const __half2*>(&f1), bh1);
                                if (!h1) break;
                                j0 = j1;
                                r0 = r1;
                                h1 = h2;
                                j1 = j2;
                                r1 = r2;
                            }
                            const float2 f0 = __half22float2(bh0);
                            const float2 f1 = __half22float2(bh1);
                            d_acc[0]        = fmaf(f0.x, sc[0], d_acc[0]);
                            d_acc[1]        = fmaf(f0.y, sc[1], d_acc[1]);
                            d_acc[2]        = fmaf(f1.x, sc[2], d_acc[2]);
                            d_acc[3]        = fmaf(f1.y, sc[3], d_acc[3]);
                        }
                        const float wt0 = s_wt[0];
                        std::int64_t* dst =
                            y_coh + static_cast<std::int64_t>(s_tok[0]) * kLatent + d0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) atomic_add_q26_v5(dst + i, d_acc[i] * wt0);
                    }
                }
            } else if (n == 2) {
                const float xsc0 = s_xsc[0];
                const float xsc1 = s_xsc[1];
                for (int nt_loc = warp; nt_loc < kChunkNT; nt_loc += W1Warps) {
                    const int nt_glob       = nt_start + nt_loc;
                    const int row_base      = nt_glob * 8;
                    const std::uint8_t* wnt =
                        exp.w1_blk8 + (static_cast<std::int64_t>(e) * inter_nt + nt_glob) * 24 * 128;
                    uint4 w_cur = ld_nc256_u4(wnt + lane * 16);
                    std::uint64_t s2w_l =
                        (lane < 8)
                            ? ld_nc_u64(exp.w1_scale_s2 + static_cast<std::int64_t>(e) * inter_dim +
                                        row_base + lane)
                            : 0ULL;
                    const std::uint64_t s2w =
                        static_cast<std::uint64_t>(
                            __shfl_sync(0xffffffffu, static_cast<unsigned>(s2w_l), r_in_8)) |
                        (static_cast<std::uint64_t>(__shfl_sync(
                             0xffffffffu, static_cast<unsigned>(s2w_l >> 32), r_in_8))
                         << 32);
                    const std::uint8_t* s_row =
                        exp.w1_scale +
                        (static_cast<std::int64_t>(e) * inter_dim + row_base + r_in_8) * 24;
                    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                    for (int kblk = 0; kblk < 6; ++kblk) {
                        const uint4 w_nx = (kblk + 1 < 6)
                                               ? ld_nc256_u4(wnt + (kblk + 1) * 512 + lane * 16)
                                               : make_uint4(0u, 0u, 0u, 0u);
                        const int kb   = kblk * 4 + k_in_4;
                        const float sc = mx::ue8m0_to_f32(
                            static_cast<std::uint8_t>(decode_w1_s2_byte(s2w, s_row, kb)));
                        const std::uint32_t w[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
                        __half2 bh0              = __float2half2_rn(0.0f);
                        __half2 bh1              = __float2half2_rn(0.0f);
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            std::uint32_t f16x2[4];
                            mx::f16x2_from_e2m1x8(w[g], f16x2);
                            const __half2* w2 = reinterpret_cast<const __half2*>(f16x2);
                            const uint4 xv0   = sm.s_x[0][kb][g];
                            const uint4 xv1   = sm.s_x[1][kb][g];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xv0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xv1);
                            bh0 = __hfma2(x0[0], w2[0], bh0);
                            bh0 = __hfma2(x0[1], w2[1], bh0);
                            bh0 = __hfma2(x0[2], w2[2], bh0);
                            bh0 = __hfma2(x0[3], w2[3], bh0);
                            bh1 = __hfma2(x1[0], w2[0], bh1);
                            bh1 = __hfma2(x1[1], w2[1], bh1);
                            bh1 = __hfma2(x1[2], w2[2], bh1);
                            bh1 = __hfma2(x1[3], w2[3], bh1);
                        }
                        const float2 f0 = __half22float2(bh0);
                        const float2 f1 = __half22float2(bh1);
                        a0              = fmaf(f0.x + f0.y, sc, a0);
                        a1              = fmaf(f1.x + f1.y, sc, a1);
                        w_cur           = w_nx;
                    }
                    a0 *= xsc0;
                    a0 += __shfl_xor_sync(0xffffffffu, a0, 16);
                    a0 += __shfl_xor_sync(0xffffffffu, a0, 8);
                    a1 *= xsc1;
                    a1 += __shfl_xor_sync(0xffffffffu, a1, 16);
                    a1 += __shfl_xor_sync(0xffffffffu, a1, 8);
                    bool any_nz = false;
                    if (lane < 8) {
                        const __half h0 =
                            __float2half_rn(mx::clamped_relu2_f32(a0, dims::kClampedRelu2Max));
                        const __half h1 =
                            __float2half_rn(mx::clamped_relu2_f32(a1, dims::kClampedRelu2Max));
                        s_act[0][nt_loc * 8 + lane] = h0;
                        s_act[1][nt_loc * 8 + lane] = h1;
                        any_nz = ((__half_as_ushort(h0) | __half_as_ushort(h1)) & 0x7FFFu) != 0u;
                    }
                    const unsigned b = __ballot_sync(0xffffffffu, (lane < 8) && any_nz);
                    if (lane == 0 && b != 0u) {
                        atomicOr(&s_mask[nt_loc >> 2], (b & 0xFFu) << ((nt_loc & 3) * 8));
                    }
                }
                __syncthreads();

                if (tid < 192) {
                    const std::uint32_t m0 =
                        s_mask[0] &
                        exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start];
                    const std::uint32_t m1 =
                        s_mask[1] &
                        exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 1];
                    const std::uint32_t m2 =
                        s_mask[2] &
                        exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 2];
                    const std::uint32_t m3 =
                        s_mask[3] &
                        exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 3];
                    if ((m0 | m1 | m2 | m3) != 0u) {
                        std::uint8_t base_b[4], del_b[4];
                        load_u8_vec<4>(
                            exp.w2_col_s2_base + static_cast<std::int64_t>(e) * kLatent + d0,
                            base_b);
                        load_u8_vec<4>(exp.w2_col_s2_deltas +
                                           (static_cast<std::int64_t>(e) * kg4 + ch) * kLatent + d0,
                                       del_b);
                        const std::uint32_t masks[4] = {m0, m1, m2, m3};
                        float d0a[4]                 = {0.0f, 0.0f, 0.0f, 0.0f};
                        float d1a[4]                 = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                        for (int kbl = 0; kbl < 4; ++kbl) {
                            std::uint32_t m = masks[kbl];
                            if (m == 0u) continue;
                            const int kb_glob = kb_start + kbl;
                            float sc[4];
                            decode_s2_scales_f32<4>(base_b, del_b, kbl, w2s_exp, d0, k_blocks,
                                                    kb_glob, sc);
                            const std::uint8_t* w_blk =
                                w2_exp + static_cast<std::int64_t>(kb_glob * 32) * (kLatent / 2);
                            __half2 bh00 = __float2half2_rn(0.0f), bh01 = __float2half2_rn(0.0f);
                            __half2 bh10 = __float2half2_rn(0.0f), bh11 = __float2half2_rn(0.0f);
                            int j0 = __ffs(m) - 1;
                            m &= (m - 1u);
                            std::uint16_t r0 =
                                ld_nc_u16(w_blk + static_cast<std::int64_t>(j0) * (kLatent / 2));
                            bool h1          = (m != 0u);
                            int j1           = 0;
                            std::uint16_t r1 = 0u;
                            if (h1) {
                                j1 = __ffs(m) - 1;
                                m &= (m - 1u);
                                r1 = ld_nc_u16(w_blk + static_cast<std::int64_t>(j1) * (kLatent / 2));
                            }
                            while (true) {
                                const bool h2    = (m != 0u);
                                int j2           = 0;
                                std::uint16_t r2 = 0u;
                                if (h2) {
                                    j2 = __ffs(m) - 1;
                                    m &= (m - 1u);
                                    r2 = ld_nc_u16(w_blk +
                                                   static_cast<std::int64_t>(j2) * (kLatent / 2));
                                }
                                std::uint32_t f0, f1;
                                mx::f16x2_from_e2m1x4(r0, f0, f1);
                                const __half2 w0 = *reinterpret_cast<const __half2*>(&f0);
                                const __half2 w1 = *reinterpret_cast<const __half2*>(&f1);
                                const int r_loc  = kbl * 32 + j0;
                                const __half2 x0 = __half2half2(s_act[0][r_loc]);
                                const __half2 x1 = __half2half2(s_act[1][r_loc]);
                                bh00             = __hfma2(x0, w0, bh00);
                                bh01             = __hfma2(x0, w1, bh01);
                                bh10             = __hfma2(x1, w0, bh10);
                                bh11             = __hfma2(x1, w1, bh11);
                                if (!h1) break;
                                j0 = j1;
                                r0 = r1;
                                h1 = h2;
                                j1 = j2;
                                r1 = r2;
                            }
                            const float2 f00 = __half22float2(bh00), f01 = __half22float2(bh01);
                            const float2 f10 = __half22float2(bh10), f11 = __half22float2(bh11);
                            d0a[0] = fmaf(f00.x, sc[0], d0a[0]);
                            d0a[1] = fmaf(f00.y, sc[1], d0a[1]);
                            d0a[2] = fmaf(f01.x, sc[2], d0a[2]);
                            d0a[3] = fmaf(f01.y, sc[3], d0a[3]);
                            d1a[0] = fmaf(f10.x, sc[0], d1a[0]);
                            d1a[1] = fmaf(f10.y, sc[1], d1a[1]);
                            d1a[2] = fmaf(f11.x, sc[2], d1a[2]);
                            d1a[3] = fmaf(f11.y, sc[3], d1a[3]);
                        }
                        const float wt0 = s_wt[0];
                        const float wt1 = s_wt[1];
                        std::int64_t* dst0 =
                            y_coh + static_cast<std::int64_t>(s_tok[0]) * kLatent + d0;
                        std::int64_t* dst1 =
                            y_coh + static_cast<std::int64_t>(s_tok[1]) * kLatent + d0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            atomic_add_q26_v5(dst0 + i, d0a[i] * wt0);
                            atomic_add_q26_v5(dst1 + i, d1a[i] * wt1);
                        }
                    }
                }
            } else if constexpr (MaxPass >= 3) {
                for (int nt_loc = warp; nt_loc < kChunkNT; nt_loc += W1Warps) {
                    const int nt_glob       = nt_start + nt_loc;
                    const int row_base      = nt_glob * 8;
                    const std::uint8_t* wnt =
                        exp.w1_blk8 + (static_cast<std::int64_t>(e) * inter_nt + nt_glob) * 24 * 128;
                    uint4 w_cur = ld_nc256_u4(wnt + lane * 16);
                    std::uint64_t s2w_l =
                        (lane < 8)
                            ? ld_nc_u64(exp.w1_scale_s2 + static_cast<std::int64_t>(e) * inter_dim +
                                        row_base + lane)
                            : 0ULL;
                    const std::uint64_t s2w =
                        static_cast<std::uint64_t>(
                            __shfl_sync(0xffffffffu, static_cast<unsigned>(s2w_l), r_in_8)) |
                        (static_cast<std::uint64_t>(__shfl_sync(
                             0xffffffffu, static_cast<unsigned>(s2w_l >> 32), r_in_8))
                         << 32);
                    const std::uint8_t* s_row =
                        exp.w1_scale +
                        (static_cast<std::int64_t>(e) * inter_dim + row_base + r_in_8) * 24;
                    float acc[MaxPass];
#pragma unroll
                    for (int t = 0; t < MaxPass; ++t) acc[t] = 0.0f;
#pragma unroll
                    for (int kblk = 0; kblk < 6; ++kblk) {
                        const uint4 w_nx = (kblk + 1 < 6)
                                               ? ld_nc256_u4(wnt + (kblk + 1) * 512 + lane * 16)
                                               : make_uint4(0u, 0u, 0u, 0u);
                        const int kb   = kblk * 4 + k_in_4;
                        const float sc = mx::ue8m0_to_f32(
                            static_cast<std::uint8_t>(decode_w1_s2_byte(s2w, s_row, kb)));
                        const std::uint32_t w[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
                        __half2 bh[MaxPass];
#pragma unroll
                        for (int t = 0; t < MaxPass; ++t) bh[t] = __float2half2_rn(0.0f);
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            std::uint32_t f16x2[4];
                            mx::f16x2_from_e2m1x8(w[g], f16x2);
                            const __half2* w2 = reinterpret_cast<const __half2*>(f16x2);
#pragma unroll
                            for (int t = 0; t < MaxPass; ++t) {
                                if (t < n) {
                                    const uint4 xvt   = sm.s_x[t][kb][g];
                                    const __half2* xt = reinterpret_cast<const __half2*>(&xvt);
                                    bh[t] = __hfma2(xt[0], w2[0], bh[t]);
                                    bh[t] = __hfma2(xt[1], w2[1], bh[t]);
                                    bh[t] = __hfma2(xt[2], w2[2], bh[t]);
                                    bh[t] = __hfma2(xt[3], w2[3], bh[t]);
                                }
                            }
                        }
#pragma unroll
                        for (int t = 0; t < MaxPass; ++t) {
                            if (t < n) {
                                const float2 f = __half22float2(bh[t]);
                                acc[t]         = fmaf(f.x + f.y, sc, acc[t]);
                            }
                        }
                        w_cur = w_nx;
                    }
                    bool any_nz = false;
#pragma unroll
                    for (int t = 0; t < MaxPass; ++t) {
                        if (t < n) {
                            acc[t] *= s_xsc[t];
                            acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 16);
                            acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 8);
                            if (lane < 8) {
                                const __half hv = __float2half_rn(
                                    mx::clamped_relu2_f32(acc[t], dims::kClampedRelu2Max));
                                s_act[t][nt_loc * 8 + lane] = hv;
                                if ((__half_as_ushort(hv) & 0x7FFFu) != 0u) any_nz = true;
                            }
                        }
                    }
                    const unsigned b = __ballot_sync(0xffffffffu, (lane < 8) && any_nz);
                    if (lane == 0 && b != 0u) {
                        atomicOr(&s_mask[nt_loc >> 2], (b & 0xFFu) << ((nt_loc & 3) * 8));
                    }
                }
                __syncthreads();

                if (tid < 192) {
                    const std::uint32_t m0 =
                        s_mask[0] &
                        exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start];
                    const std::uint32_t m1 =
                        s_mask[1] &
                        exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 1];
                    const std::uint32_t m2 =
                        s_mask[2] &
                        exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 2];
                    const std::uint32_t m3 =
                        s_mask[3] &
                        exp.w2_live_mask[static_cast<std::int64_t>(e) * k_blocks + kb_start + 3];
                    if ((m0 | m1 | m2 | m3) != 0u) {
                        std::uint8_t base_b[4], del_b[4];
                        load_u8_vec<4>(
                            exp.w2_col_s2_base + static_cast<std::int64_t>(e) * kLatent + d0,
                            base_b);
                        load_u8_vec<4>(exp.w2_col_s2_deltas +
                                           (static_cast<std::int64_t>(e) * kg4 + ch) * kLatent + d0,
                                       del_b);
                        const std::uint32_t masks[4] = {m0, m1, m2, m3};
#pragma unroll
                        for (int t = 0; t < MaxPass; ++t) {
                            if (t < n) {
#pragma unroll
                                for (int i = 0; i < 4; ++i) sm.s_dacc[t][i][tid] = 0.0f;
                            }
                        }
#pragma unroll
                        for (int kbl = 0; kbl < 4; ++kbl) {
                            std::uint32_t m = masks[kbl];
                            if (m == 0u) continue;
                            const int kb_glob = kb_start + kbl;
                            float sc[4];
                            decode_s2_scales_f32<4>(base_b, del_b, kbl, w2s_exp, d0, k_blocks,
                                                    kb_glob, sc);
                            const std::uint8_t* w_blk =
                                w2_exp + static_cast<std::int64_t>(kb_glob * 32) * (kLatent / 2);
                            __half2 bh[MaxPass][2];
#pragma unroll
                            for (int t = 0; t < MaxPass; ++t) {
                                bh[t][0] = __float2half2_rn(0.0f);
                                bh[t][1] = __float2half2_rn(0.0f);
                            }
                            int j0 = __ffs(m) - 1;
                            m &= (m - 1u);
                            std::uint16_t r0 =
                                ld_nc_u16(w_blk + static_cast<std::int64_t>(j0) * (kLatent / 2));
                            bool h1          = (m != 0u);
                            int j1           = 0;
                            std::uint16_t r1 = 0u;
                            if (h1) {
                                j1 = __ffs(m) - 1;
                                m &= (m - 1u);
                                r1 = ld_nc_u16(w_blk + static_cast<std::int64_t>(j1) * (kLatent / 2));
                            }
                            while (true) {
                                const bool h2    = (m != 0u);
                                int j2           = 0;
                                std::uint16_t r2 = 0u;
                                if (h2) {
                                    j2 = __ffs(m) - 1;
                                    m &= (m - 1u);
                                    r2 = ld_nc_u16(w_blk +
                                                   static_cast<std::int64_t>(j2) * (kLatent / 2));
                                }
                                std::uint32_t f0, f1;
                                mx::f16x2_from_e2m1x4(r0, f0, f1);
                                const __half2 w0 = *reinterpret_cast<const __half2*>(&f0);
                                const __half2 w1 = *reinterpret_cast<const __half2*>(&f1);
                                const int r_loc  = kbl * 32 + j0;
#pragma unroll
                                for (int t = 0; t < MaxPass; ++t) {
                                    if (t < n) {
                                        const __half2 xt = __half2half2(s_act[t][r_loc]);
                                        bh[t][0]         = __hfma2(xt, w0, bh[t][0]);
                                        bh[t][1]         = __hfma2(xt, w1, bh[t][1]);
                                    }
                                }
                                if (!h1) break;
                                j0 = j1;
                                r0 = r1;
                                h1 = h2;
                                j1 = j2;
                                r1 = r2;
                            }
#pragma unroll
                            for (int t = 0; t < MaxPass; ++t) {
                                if (t < n) {
                                    const float2 f0      = __half22float2(bh[t][0]);
                                    const float2 f1      = __half22float2(bh[t][1]);
                                    sm.s_dacc[t][0][tid] = fmaf(f0.x, sc[0], sm.s_dacc[t][0][tid]);
                                    sm.s_dacc[t][1][tid] = fmaf(f0.y, sc[1], sm.s_dacc[t][1][tid]);
                                    sm.s_dacc[t][2][tid] = fmaf(f1.x, sc[2], sm.s_dacc[t][2][tid]);
                                    sm.s_dacc[t][3][tid] = fmaf(f1.y, sc[3], sm.s_dacc[t][3][tid]);
                                }
                            }
                        }
#pragma unroll
                        for (int t = 0; t < MaxPass; ++t) {
                            if (t < n) {
                                const float wt = s_wt[t];
                                std::int64_t* dst =
                                    y_coh + static_cast<std::int64_t>(s_tok[t]) * kLatent + d0;
                                atomic_add_q26_v5(dst + 0, sm.s_dacc[t][0][tid] * wt);
                                atomic_add_q26_v5(dst + 1, sm.s_dacc[t][1][tid] * wt);
                                atomic_add_q26_v5(dst + 2, sm.s_dacc[t][2][tid] * wt);
                                atomic_add_q26_v5(dst + 3, sm.s_dacc[t][3][tid] * wt);
                            }
                        }
                    }
                }
            }
            if (t0 + MaxPass < cnt) __syncthreads();
        }
        __syncthreads();
    }
}

// V5 Persistent Hot-Expert Exact FP16-MMA W1+W2 Kernel (256t, pre-staged h_fp16, Q37.26, 0 spills).
template <int InterDim>
__global__ __launch_bounds__(256, 3) void moe_v5_hot_mma_both_pers_kernel(
    const __half* __restrict__ h_fp16, const float* __restrict__ h_scale,
    const float* __restrict__ wts, const std::int32_t* __restrict__ gp,
    const MoeWorkTile* __restrict__ qh, const std::int32_t* __restrict__ nh,
    std::int32_t* __restrict__ curh, Mxfp4Experts exp, std::int64_t* __restrict__ y_lat_i64) {
    const std::int32_t total = *nh;
    if (total <= 0) return;

    constexpr int kNumCh = (InterDim > 0) ? (InterDim >> 7) : 0;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;
    const int thr_in_g   = lane & 3;
    const int a_r        = lane & 15;
    const int a_c0       = (lane >> 4) * 16;
    const int a_c1       = 32 + a_c0;

    const std::int32_t inter_dim = (InterDim > 0) ? InterDim : exp.inter_dim;
    const int inter_nt           = inter_dim >> 3;
    const int k_blocks           = inter_dim >> 5;
    const int kg4                = k_blocks >> 2;
    const int num_ch             = (kNumCh > 0) ? kNumCh : (inter_dim >> 7);

    const __half* h_fp16_c   = h_fp16;
    const float* h_scale_c   = h_scale;
    const float* wts_c       = wts;
    const std::int32_t* gp_c = gp;
    const MoeWorkTile* qh_c  = qh;
    std::int32_t* curh_c     = curh;
    std::int64_t* y_coh      = y_lat_i64;

    union SmemUnion {
        alignas(16) std::uint8_t sA[24][16][64];
        alignas(16) std::uint8_t sAct[4][16][64];
    };
    __shared__ SmemUnion sm;
    __shared__ float s_xsc[16];
    __shared__ float s_wt[16];
    __shared__ std::int32_t s_tok[16];
    __shared__ std::uint32_t s_mask[4];
    __shared__ std::int32_t s_ti;

    while (true) {
        if (tid == 0) s_ti = atomicAdd(curh_c, 1);
        __syncthreads();
        const int ti = s_ti;
        if (ti >= total) break;

        const int u  = (kNumCh == 16) ? (ti >> 4) : ((kNumCh == 32) ? (ti >> 5) : (ti / num_ch));
        const int ch = (kNumCh == 16) ? (ti & 15) : ((kNumCh == 32) ? (ti & 31) : (ti % num_ch));
        const MoeWorkTile tile = qh_c[u];
        const int e            = tile.e;
        const int off          = tile.off;
        const int n            = (tile.cnt <= 16) ? tile.cnt : 16;
        const int nt_start     = ch * 16;
        const int kb_start     = ch * 4;

        if (tid < 16) {
            const int p  = (tid < n) ? gp_c[off + tid] : -1;
            const int tk = (p >= 0) ? (p / kTopK) : -1;
            s_tok[tid]   = tk;
            s_wt[tid]    = (p >= 0) ? wts_c[p] : 0.0f;
            s_xsc[tid]   = (tk >= 0) ? h_scale_c[tk] : 1.0f;
        }
        if (tid < 4) s_mask[tid] = 0u;
        __syncthreads();

        for (int idx4 = tid; idx4 < 24 * 16 * 4; idx4 += 256) {
            const int c4 = idx4 & 3;
            const int r  = (idx4 >> 2) & 15;
            const int kb = idx4 >> 6;
            const uint4 v =
                (r < n) ? *reinterpret_cast<const uint4*>(
                              h_fp16_c + static_cast<std::int64_t>(s_tok[r]) * kLatent + kb * 32 +
                              c4 * 8)
                        : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.sA[kb][r][mx_swiz16_v5(r, c4 * 16)]) = v;
        }
        __syncthreads();

        const int nt0            = nt_start + warp * 2;
        const int nt1            = nt0 + 1;
        const std::uint8_t* w1_p0 =
            exp.w1_blk8 + (static_cast<std::int64_t>(e) * inter_nt + nt0) * 24 * 128;
        const std::uint8_t* w1_p1 = w1_p0 + 24 * 128;

        std::uint32_t w0_cur = ld_nc256_u32(w1_p0 + lane * 4);
        std::uint32_t w1_cur = ld_nc256_u32(w1_p1 + lane * 4);
        const std::uint64_t s2_0l =
            (lane < 8)
                ? ld_nc_u64(exp.w1_scale_s2 + static_cast<std::int64_t>(e) * inter_dim + nt0 * 8 +
                            lane)
                : 0ULL;
        const std::uint64_t s2_1l =
            (lane < 8)
                ? ld_nc_u64(exp.w1_scale_s2 + static_cast<std::int64_t>(e) * inter_dim + nt1 * 8 +
                            lane)
                : 0ULL;
        auto bcast64 = [](std::uint64_t v, int src) {
            return static_cast<std::uint64_t>(
                       __shfl_sync(0xffffffffu, static_cast<unsigned>(v), src)) |
                   (static_cast<std::uint64_t>(
                        __shfl_sync(0xffffffffu, static_cast<unsigned>(v >> 32), src))
                    << 32);
        };
        const std::uint64_t s2_0a = bcast64(s2_0l, thr_in_g * 2);
        const std::uint64_t s2_0b = bcast64(s2_0l, thr_in_g * 2 + 1);
        const std::uint64_t s2_1a = bcast64(s2_1l, thr_in_g * 2);
        const std::uint64_t s2_1b = bcast64(s2_1l, thr_in_g * 2 + 1);
        const std::uint8_t* srow0a =
            exp.w1_scale + (static_cast<std::int64_t>(e) * inter_dim + nt0 * 8 + thr_in_g * 2) * 24;
        const std::uint8_t* srow1a =
            exp.w1_scale + (static_cast<std::int64_t>(e) * inter_dim + nt1 * 8 + thr_in_g * 2) * 24;

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
        for (int kb = 0; kb < 24; ++kb) {
            std::uint32_t w0_nx = 0u, w1_nx = 0u;
            if (kb + 1 < 24) {
                w0_nx = ld_nc256_u32(w1_p0 + (kb + 1) * 128 + lane * 4);
                w1_nx = ld_nc256_u32(w1_p1 + (kb + 1) * 128 + lane * 4);
            }
            unsigned a0_k0, a1_k0, a2_k0, a3_k0, a0_k1, a1_k1, a2_k1, a3_k1;
            ldmatrix_x4(a0_k0, a1_k0, a2_k0, a3_k0,
                        smem_addr(&sm.sA[kb][a_r][mx_swiz16_v5(a_r, a_c0)]));
            ldmatrix_x4(a0_k1, a1_k1, a2_k1, a3_k1,
                        smem_addr(&sm.sA[kb][a_r][mx_swiz16_v5(a_r, a_c1)]));
            {
                std::uint32_t f[4];
                mx::f16x2_from_e2m1x8(w0_cur, f);
                std::uint32_t b0_k0, b1_k0, b0_k1, b1_k1;
                mx_transpose_4x4_u32_v5(f[0], f[1], f[2], f[3], thr_in_g, b0_k0, b1_k0, b0_k1,
                                        b1_k1);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_f16(d0, d1, d2, d3, a0_k0, a1_k0, a2_k0, a3_k0, b0_k0, b1_k0);
                mma_f16(d0, d1, d2, d3, a0_k1, a1_k1, a2_k1, a3_k1, b0_k1, b1_k1);
                const float sc0 = mx::ue8m0_to_f32(
                    static_cast<std::uint8_t>(decode_w1_s2_byte(s2_0a, srow0a, kb)));
                const float sc1 = mx::ue8m0_to_f32(
                    static_cast<std::uint8_t>(decode_w1_s2_byte(s2_0b, srow0a + 24, kb)));
                acc0[0] = fmaf(d0, sc0, acc0[0]);
                acc0[1] = fmaf(d1, sc1, acc0[1]);
                acc0[2] = fmaf(d2, sc0, acc0[2]);
                acc0[3] = fmaf(d3, sc1, acc0[3]);
            }
            {
                std::uint32_t f[4];
                mx::f16x2_from_e2m1x8(w1_cur, f);
                std::uint32_t b0_k0, b1_k0, b0_k1, b1_k1;
                mx_transpose_4x4_u32_v5(f[0], f[1], f[2], f[3], thr_in_g, b0_k0, b1_k0, b0_k1,
                                        b1_k1);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_f16(d0, d1, d2, d3, a0_k0, a1_k0, a2_k0, a3_k0, b0_k0, b1_k0);
                mma_f16(d0, d1, d2, d3, a0_k1, a1_k1, a2_k1, a3_k1, b0_k1, b1_k1);
                const float sc0 = mx::ue8m0_to_f32(
                    static_cast<std::uint8_t>(decode_w1_s2_byte(s2_1a, srow1a, kb)));
                const float sc1 = mx::ue8m0_to_f32(
                    static_cast<std::uint8_t>(decode_w1_s2_byte(s2_1b, srow1a + 24, kb)));
                acc1[0] = fmaf(d0, sc0, acc1[0]);
                acc1[1] = fmaf(d1, sc1, acc1[1]);
                acc1[2] = fmaf(d2, sc0, acc1[2]);
                acc1[3] = fmaf(d3, sc1, acc1[3]);
            }
            w0_cur = w0_nx;
            w1_cur = w1_nx;
        }
        __syncthreads();

        {
            const int c4    = tid & 3;
            const int r     = (tid >> 2) & 15;
            const int kbl_z = tid >> 6;
            if (r >= n) {
                *reinterpret_cast<uint4*>(&sm.sAct[kbl_z][r][mx_swiz16_v5(r, c4 * 16)]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
            const int kbl     = warp >> 1;
            const int m0      = group_id;
            const int m1      = group_id + 8;
            const float xs0   = (m0 < n) ? s_xsc[m0] : 0.0f;
            const float xs1   = (m1 < n) ? s_xsc[m1] : 0.0f;
            const int c0_in32 = (warp & 1) * 16 + thr_in_g * 2;
            const int c1_in32 = c0_in32 + 8;
            std::uint32_t nz  = 0u;
            if (m0 < n) {
                const __half h0a = __float2half_rn(mx::clamped_relu2_f32(acc0[0] * xs0, dims::kClampedRelu2Max));
                const __half h0b = __float2half_rn(mx::clamped_relu2_f32(acc0[1] * xs0, dims::kClampedRelu2Max));
                const __half h1a = __float2half_rn(mx::clamped_relu2_f32(acc1[0] * xs0, dims::kClampedRelu2Max));
                const __half h1b = __float2half_rn(mx::clamped_relu2_f32(acc1[1] * xs0, dims::kClampedRelu2Max));
                *reinterpret_cast<__half2*>(&sm.sAct[kbl][m0][mx_swiz16_v5(m0, c0_in32 * 2)]) =
                    __halves2half2(h0a, h0b);
                *reinterpret_cast<__half2*>(&sm.sAct[kbl][m0][mx_swiz16_v5(m0, c1_in32 * 2)]) =
                    __halves2half2(h1a, h1b);
                if ((__half_as_ushort(h0a) | __half_as_ushort(h0b) | __half_as_ushort(h1a) |
                     __half_as_ushort(h1b)) &
                    0x7FFFu) {
                    nz = 1u;
                }
            }
            if (m1 < n) {
                const __half h0a = __float2half_rn(mx::clamped_relu2_f32(acc0[2] * xs1, dims::kClampedRelu2Max));
                const __half h0b = __float2half_rn(mx::clamped_relu2_f32(acc0[3] * xs1, dims::kClampedRelu2Max));
                const __half h1a = __float2half_rn(mx::clamped_relu2_f32(acc1[2] * xs1, dims::kClampedRelu2Max));
                const __half h1b = __float2half_rn(mx::clamped_relu2_f32(acc1[3] * xs1, dims::kClampedRelu2Max));
                *reinterpret_cast<__half2*>(&sm.sAct[kbl][m1][mx_swiz16_v5(m1, c0_in32 * 2)]) =
                    __halves2half2(h0a, h0b);
                *reinterpret_cast<__half2*>(&sm.sAct[kbl][m1][mx_swiz16_v5(m1, c1_in32 * 2)]) =
                    __halves2half2(h1a, h1b);
                if ((__half_as_ushort(h0a) | __half_as_ushort(h0b) | __half_as_ushort(h1a) |
                     __half_as_ushort(h1b)) &
                    0x7FFFu) {
                    nz = 1u;
                }
            }
            if (__any_sync(0xffffffffu, nz) && lane == 0) atomicOr(&s_mask[kbl], 1u);
        }
        __syncthreads();

        const int m0                 = group_id;
        const int m1                 = group_id + 8;
        const int tok0               = s_tok[m0];
        const int tok1               = s_tok[m1];
        const float wt0              = s_wt[m0];
        const float wt1              = s_wt[m1];
        const std::uint8_t* w2_base_e = exp.w2_col_s2_base + static_cast<std::int64_t>(e) * kLatent;
        const std::uint8_t* w2_del_eg =
            exp.w2_col_s2_deltas + (static_cast<std::int64_t>(e) * kg4 + ch) * kLatent;
        const std::uint8_t* w2_scale_e =
            exp.w2_scale + static_cast<std::int64_t>(e) * kLatent * k_blocks;
        const std::uint32_t m0123 =
            s_mask[0] | (s_mask[1] << 1) | (s_mask[2] << 2) | (s_mask[3] << 3);

        if (m0123 != 0u) {
            for (int pass = 0; pass < 6; ++pass) {
                const int d_nt0   = warp * 12 + pass * 2;
                const int d_nt1   = d_nt0 + 1;
                const int d0_base = d_nt0 * 8;
                const int d1_base = d_nt1 * 8;
                const std::uint8_t* w2_p0 =
                    exp.w2_blk8 +
                    ((static_cast<std::int64_t>(e) * 96 + d_nt0) * k_blocks + kb_start) * 128;
                const std::uint8_t* w2_p1 =
                    exp.w2_blk8 +
                    ((static_cast<std::int64_t>(e) * 96 + d_nt1) * k_blocks + kb_start) * 128;

                std::uint32_t w2_0c = (m0123 & 1u) ? ld_nc256_u32(w2_p0 + lane * 4) : 0u;
                std::uint32_t w2_1c = (m0123 & 1u) ? ld_nc256_u32(w2_p1 + lane * 4) : 0u;

                const std::uint32_t b0_l = (lane < 8) ? w2_base_e[d0_base + lane] : 0u;
                const std::uint32_t d0_l = (lane < 8) ? w2_del_eg[d0_base + lane] : 0u;
                const std::uint32_t b1_l = (lane < 8) ? w2_base_e[d1_base + lane] : 0u;
                const std::uint32_t d1_l = (lane < 8) ? w2_del_eg[d1_base + lane] : 0u;
                const std::uint32_t b0a  = __shfl_sync(0xffffffffu, b0_l, thr_in_g * 2);
                const std::uint32_t b0b  = __shfl_sync(0xffffffffu, b0_l, thr_in_g * 2 + 1);
                const std::uint32_t x0a  = __shfl_sync(0xffffffffu, d0_l, thr_in_g * 2);
                const std::uint32_t x0b  = __shfl_sync(0xffffffffu, d0_l, thr_in_g * 2 + 1);
                const std::uint32_t b1a  = __shfl_sync(0xffffffffu, b1_l, thr_in_g * 2);
                const std::uint32_t b1b  = __shfl_sync(0xffffffffu, b1_l, thr_in_g * 2 + 1);
                const std::uint32_t x1a  = __shfl_sync(0xffffffffu, d1_l, thr_in_g * 2);
                const std::uint32_t x1b  = __shfl_sync(0xffffffffu, d1_l, thr_in_g * 2 + 1);

                float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kbl = 0; kbl < 4; ++kbl) {
                    std::uint32_t w2_0n = 0u, w2_1n = 0u;
                    if (kbl + 1 < 4 && (m0123 & (1u << (kbl + 1)))) {
                        w2_0n = ld_nc256_u32(w2_p0 + (kbl + 1) * 128 + lane * 4);
                        w2_1n = ld_nc256_u32(w2_p1 + (kbl + 1) * 128 + lane * 4);
                    }
                    if (m0123 & (1u << kbl)) {
                        const int kb_glob = kb_start + kbl;
                        const int sh      = kbl * 2;
                        unsigned a0_k0, a1_k0, a2_k0, a3_k0, a0_k1, a1_k1, a2_k1, a3_k1;
                        ldmatrix_x4(a0_k0, a1_k0, a2_k0, a3_k0,
                                    smem_addr(&sm.sAct[kbl][a_r][mx_swiz16_v5(a_r, a_c0)]));
                        ldmatrix_x4(a0_k1, a1_k1, a2_k1, a3_k1,
                                    smem_addr(&sm.sAct[kbl][a_r][mx_swiz16_v5(a_r, a_c1)]));
                        auto dec_w2s = [&](std::uint32_t b, std::uint32_t dl, int dim) {
                            const std::uint8_t e8 =
                                (b == 255u)
                                    ? w2_scale_e[static_cast<std::int64_t>(dim) * k_blocks + kb_glob]
                                    : static_cast<std::uint8_t>(b + ((dl >> sh) & 3u));
                            return mx::ue8m0_to_f32(e8);
                        };
                        {
                            std::uint32_t f[4];
                            mx::f16x2_from_e2m1x8(w2_0c, f);
                            std::uint32_t b0_k0, b1_k0, b0_k1, b1_k1;
                            mx_transpose_4x4_u32_v5(f[0], f[1], f[2], f[3], thr_in_g, b0_k0, b1_k0,
                                                    b0_k1, b1_k1);
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            mma_f16(d0, d1, d2, d3, a0_k0, a1_k0, a2_k0, a3_k0, b0_k0, b1_k0);
                            mma_f16(d0, d1, d2, d3, a0_k1, a1_k1, a2_k1, a3_k1, b0_k1, b1_k1);
                            const float sc0 = dec_w2s(b0a, x0a, d0_base + thr_in_g * 2);
                            const float sc1 = dec_w2s(b0b, x0b, d0_base + thr_in_g * 2 + 1);
                            o0[0]           = fmaf(d0, sc0, o0[0]);
                            o0[1]           = fmaf(d1, sc1, o0[1]);
                            o0[2]           = fmaf(d2, sc0, o0[2]);
                            o0[3]           = fmaf(d3, sc1, o0[3]);
                        }
                        {
                            std::uint32_t f[4];
                            mx::f16x2_from_e2m1x8(w2_1c, f);
                            std::uint32_t b0_k0, b1_k0, b0_k1, b1_k1;
                            mx_transpose_4x4_u32_v5(f[0], f[1], f[2], f[3], thr_in_g, b0_k0, b1_k0,
                                                    b0_k1, b1_k1);
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            mma_f16(d0, d1, d2, d3, a0_k0, a1_k0, a2_k0, a3_k0, b0_k0, b1_k0);
                            mma_f16(d0, d1, d2, d3, a0_k1, a1_k1, a2_k1, a3_k1, b0_k1, b1_k1);
                            const float sc0 = dec_w2s(b1a, x1a, d1_base + thr_in_g * 2);
                            const float sc1 = dec_w2s(b1b, x1b, d1_base + thr_in_g * 2 + 1);
                            o1[0]           = fmaf(d0, sc0, o1[0]);
                            o1[1]           = fmaf(d1, sc1, o1[1]);
                            o1[2]           = fmaf(d2, sc0, o1[2]);
                            o1[3]           = fmaf(d3, sc1, o1[3]);
                        }
                    }
                    w2_0c = w2_0n;
                    w2_1c = w2_1n;
                }
                if (tok0 >= 0) {
                    std::int64_t* dst0 = y_coh + static_cast<std::int64_t>(tok0) * kLatent;
                    atomic_add_q26_v5(dst0 + d0_base + thr_in_g * 2, o0[0] * wt0);
                    atomic_add_q26_v5(dst0 + d0_base + thr_in_g * 2 + 1, o0[1] * wt0);
                    atomic_add_q26_v5(dst0 + d1_base + thr_in_g * 2, o1[0] * wt0);
                    atomic_add_q26_v5(dst0 + d1_base + thr_in_g * 2 + 1, o1[1] * wt0);
                }
                if (tok1 >= 0) {
                    std::int64_t* dst1 = y_coh + static_cast<std::int64_t>(tok1) * kLatent;
                    atomic_add_q26_v5(dst1 + d0_base + thr_in_g * 2, o0[2] * wt1);
                    atomic_add_q26_v5(dst1 + d0_base + thr_in_g * 2 + 1, o0[3] * wt1);
                    atomic_add_q26_v5(dst1 + d1_base + thr_in_g * 2, o1[2] * wt1);
                    atomic_add_q26_v5(dst1 + d1_base + thr_in_g * 2 + 1, o1[3] * wt1);
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

void moe_pack_w1_blk8(const std::uint8_t* w1, std::int32_t inter_dim,
                      std::uint8_t* w1_blk8, cudaStream_t stream) {
    if ((inter_dim & 7) != 0) throw std::invalid_argument("moe_pack_w1_blk8: inter_dim % 8 != 0");
    const unsigned int tiles = static_cast<unsigned int>(kE * (inter_dim >> 3));
    moe_pack_w1_blk8_kernel<<<tiles, 192, 0, stream>>>(w1, w1_blk8);
    CUDA_CHECK(cudaGetLastError());
}

void moe_pack_w2_blk8(const std::uint8_t* w2, std::int32_t inter_dim,
                      std::uint8_t* w2_blk8, cudaStream_t stream) {
    if ((inter_dim & 31) != 0) throw std::invalid_argument("moe_pack_w2_blk8: inter_dim % 32 != 0");
    const std::int32_t k_blocks = inter_dim >> 5;
    const unsigned int tiles    = static_cast<unsigned int>(kE * (kLatent >> 3));
    const std::size_t smem_b    = static_cast<std::size_t>(k_blocks) * 8u * sizeof(uint4);
    moe_pack_w2_blk8_kernel<<<tiles, 256, smem_b, stream>>>(w2, k_blocks, w2_blk8);
    CUDA_CHECK(cudaGetLastError());
}


std::size_t moe_decode_workspace_bytes(std::int32_t max_m, std::int32_t tp_size) {
    const std::int32_t inter   = dims::kExpertInter / tp_size;
    const std::size_t pairs    = static_cast<std::size_t>(max_m) * kTopK;
    const std::size_t max_uniq = (pairs < static_cast<std::size_t>(kE)) ? pairs : static_cast<std::size_t>(kE);
    const std::size_t num_ch   = static_cast<std::size_t>(inter >> 7);
    return align256(pairs * sizeof(std::int32_t)) +
           align256(pairs * sizeof(float)) +
           align256(pairs * inter * sizeof(__half)) +
           align256(pairs * kLatent * sizeof(float)) +
           align256(pairs * sizeof(std::int32_t)) * 4u +
           align256(sizeof(std::int32_t)) +
           align256(pairs * static_cast<std::size_t>(inter >> 5) * sizeof(std::uint32_t)) +
           align256(static_cast<std::size_t>(max_m) * kLatent * sizeof(std::int64_t)) +
           align256(max_uniq * num_ch * sizeof(MoeWorkTile)) +
           align256(pairs * num_ch * sizeof(MoeWorkTile)) +
           align256(sizeof(std::int32_t)) * 4u +
           align256(static_cast<std::size_t>(max_m) * kLatent * sizeof(__half)) +
           align256(static_cast<std::size_t>(max_m) * sizeof(float));
}

MoeDecodeWorkspace make_moe_decode_workspace(void* base, std::int32_t max_m,
                                             std::int32_t tp_size) {
    const std::int32_t inter   = dims::kExpertInter / tp_size;
    const std::size_t pairs    = static_cast<std::size_t>(max_m) * kTopK;
    const std::size_t max_uniq = (pairs < static_cast<std::size_t>(kE)) ? pairs : static_cast<std::size_t>(kE);
    const std::size_t num_ch   = static_cast<std::size_t>(inter >> 7);
    auto* p                    = static_cast<std::uint8_t*>(base);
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
    p += align256(pairs * static_cast<std::size_t>(inter >> 5) * sizeof(std::uint32_t));
    ws.y_lat_i64 = reinterpret_cast<std::int64_t*>(p);
    p += align256(static_cast<std::size_t>(max_m) * kLatent * sizeof(std::int64_t));
    ws.simt_queue = reinterpret_cast<MoeWorkTile*>(p);
    p += align256(max_uniq * num_ch * sizeof(MoeWorkTile));
    ws.hot_queue = reinterpret_cast<MoeWorkTile*>(p);
    p += align256(pairs * num_ch * sizeof(MoeWorkTile));
    ws.simt_count = reinterpret_cast<std::int32_t*>(p);
    p += align256(sizeof(std::int32_t));
    ws.simt_cursor = reinterpret_cast<std::int32_t*>(p);
    p += align256(sizeof(std::int32_t));
    ws.hot_count = reinterpret_cast<std::int32_t*>(p);
    p += align256(sizeof(std::int32_t));
    ws.hot_cursor = reinterpret_cast<std::int32_t*>(p);
    p += align256(sizeof(std::int32_t));
    ws.h_lat_fp16 = reinterpret_cast<__half*>(p);
    p += align256(static_cast<std::size_t>(max_m) * kLatent * sizeof(__half));
    ws.h_lat_scale = reinterpret_cast<float*>(p);
    return ws;
}

void moe_route(const float* router_logits, const float* router_biases, std::int32_t M,
               std::int32_t* idx, float* wts, cudaStream_t stream,
               const std::int32_t* row_positions) {
    if (M <= 0) return;
    const int blocks = div_up(M, 4);
    CUDA_CHECK(pdl_launch(moe_route_kernel, dim3(blocks), dim3(128), 0, stream, router_logits,
                          router_biases, M, idx, wts, row_positions));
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

namespace {
int moe_v5_cold_warps() {
    static const int v = [] {
        const char* env = std::getenv("CHONKENGINE_MOE_V5_COLD_WARPS");
        if (env != nullptr && env[0] != '\0') {
            const int parsed = std::atoi(env);
            if (parsed == 6 || parsed == 8) return parsed;
        }
        return 8;
    }();
    return v;
}

int moe_v5_hot_min_m() {
    static const int v = [] {
        const char* env = std::getenv("CHONKENGINE_MOE_V5_HOT_MIN_M");
        if (env != nullptr && env[0] != '\0') {
            const int parsed = std::atoi(env);
            if (parsed >= 2 && parsed <= kMoeDecodeMaxTokens + 1) return parsed;
        }
        return 6;
    }();
    return v;
}

int moe_v5_hot_thresh_override() {
    static const int v = [] {
        const char* env = std::getenv("CHONKENGINE_MOE_V5_HOT_THRESH");
        if (env != nullptr && env[0] != '\0') {
            const int parsed = std::atoi(env);
            if (parsed >= 2 && parsed <= 64) return parsed;
        }
        return 0;
    }();
    return v;
}
}  // namespace

template <int InterDim, int W1Warps>
void dispatch_moe_v5_for_inter_warps(const __nv_bfloat16* h_lat, std::int32_t M,
                                     const Mxfp4Experts& experts, __nv_bfloat16* y_lat,
                                     const MoeDecodeWorkspace& ws, cudaStream_t stream) {
    constexpr unsigned int kColdThreads = static_cast<unsigned int>(W1Warps * 32);
    if (M == 1) {
        CUDA_CHECK(pdl_launch(moe_v5_prep_t1_kernel, dim3(1), dim3(256), 0, stream, h_lat,
                              ws.h_lat_fp16, ws.h_lat_scale, ws.y_lat_i64, ws.simt_cursor));
        moe_v5_t1_pers_kernel<64, InterDim, W1Warps><<<dim3(96), dim3(kColdThreads), 0, stream>>>(
            ws.h_lat_fp16, ws.h_lat_scale, ws.idx, ws.wts, experts, ws.simt_cursor, ws.y_lat_i64);
        CUDA_CHECK(cudaGetLastError());
        moe_v5_cast_i64_to_bf16_kernel<<<dim3(1), dim3(96), 0, stream>>>(ws.y_lat_i64, y_lat);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int hot_min_m      = moe_v5_hot_min_m();
    const bool use_hot_mma   = experts.has_v5_hot_mma() && M >= hot_min_m;
    const int thresh_ovr     = moe_v5_hot_thresh_override();
    const std::int32_t hot_thresh =
        !use_hot_mma ? 999999 : ((thresh_ovr > 0) ? thresh_ovr : ((M <= 4) ? 3 : 5));
    const bool use_small_m   = (M >= 2 && M <= 5);
    const std::int32_t simt_max_c = (M == 2) ? 2 : (use_small_m ? 4 : 0);
    const unsigned int simt_ctas  = ((M == 3 || M == 4) && use_hot_mma) ? 144u : 192u;
    const unsigned int hot_ctas   = (M == 3) ? 48u : ((M == 4) ? 96u : 144u);

    CUDA_CHECK(pdl_launch(moe_v5_build_queues_kernel, dim3(1), dim3(256), 0, stream, h_lat, ws.idx,
                          M, experts.inter_dim, hot_thresh, simt_max_c, ws.h_lat_fp16,
                          ws.h_lat_scale, ws.group_pairs, ws.simt_queue, ws.simt_count,
                          ws.simt_cursor, ws.hot_queue, ws.hot_count, ws.hot_cursor, ws.y_lat_i64));

    auto launch_simt = [&]() {
        if (M == 2) {
            moe_v5_small_m_cold_pers_kernel<2, InterDim, W1Warps>
                <<<dim3(simt_ctas), dim3(kColdThreads), 0, stream>>>(
                    ws.h_lat_fp16, ws.h_lat_scale, ws.wts, ws.group_pairs, ws.simt_queue,
                    ws.simt_count, ws.simt_cursor, experts, ws.y_lat_i64);
        } else if (M == 3) {
            moe_v5_small_m_cold_pers_kernel<3, InterDim, W1Warps>
                <<<dim3(simt_ctas), dim3(kColdThreads), 0, stream>>>(
                    ws.h_lat_fp16, ws.h_lat_scale, ws.wts, ws.group_pairs, ws.simt_queue,
                    ws.simt_count, ws.simt_cursor, experts, ws.y_lat_i64);
        } else if (M == 4) {
            moe_v5_small_m_cold_pers_kernel<4, InterDim, W1Warps>
                <<<dim3(simt_ctas), dim3(kColdThreads), 0, stream>>>(
                    ws.h_lat_fp16, ws.h_lat_scale, ws.wts, ws.group_pairs, ws.simt_queue,
                    ws.simt_count, ws.simt_cursor, experts, ws.y_lat_i64);
        } else if (M == 5) {
            moe_v5_small_m_cold_pers_kernel<5, InterDim, W1Warps>
                <<<dim3(simt_ctas), dim3(kColdThreads), 0, stream>>>(
                    ws.h_lat_fp16, ws.h_lat_scale, ws.wts, ws.group_pairs, ws.simt_queue,
                    ws.simt_count, ws.simt_cursor, experts, ws.y_lat_i64);
        } else {
            moe_v5_simt_u16_pers_kernel<4, InterDim, W1Warps>
                <<<dim3(simt_ctas), dim3(kColdThreads), 0, stream>>>(
                    ws.h_lat_fp16, ws.h_lat_scale, ws.wts, ws.group_pairs, ws.simt_queue,
                    ws.simt_count, ws.simt_cursor, experts, ws.y_lat_i64);
        }
        CUDA_CHECK(cudaGetLastError());
    };

    if (use_hot_mma) {
        const bool concurrent = (ws.hot_stream != nullptr && ws.hot_stream != stream &&
                                 ws.ev_fork != nullptr && ws.ev_join != nullptr);
        if (concurrent) {
            CUDA_CHECK(cudaEventRecord(ws.ev_fork, stream));
            CUDA_CHECK(cudaStreamWaitEvent(ws.hot_stream, ws.ev_fork, 0));
            moe_v5_hot_mma_both_pers_kernel<InterDim><<<dim3(hot_ctas), dim3(256), 0, ws.hot_stream>>>(
                ws.h_lat_fp16, ws.h_lat_scale, ws.wts, ws.group_pairs, ws.hot_queue, ws.hot_count,
                ws.hot_cursor, experts, ws.y_lat_i64);
            CUDA_CHECK(cudaGetLastError());
            launch_simt();
            CUDA_CHECK(cudaEventRecord(ws.ev_join, ws.hot_stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, ws.ev_join, 0));
        } else {
            moe_v5_hot_mma_both_pers_kernel<InterDim><<<dim3(hot_ctas), dim3(256), 0, stream>>>(
                ws.h_lat_fp16, ws.h_lat_scale, ws.wts, ws.group_pairs, ws.hot_queue, ws.hot_count,
                ws.hot_cursor, experts, ws.y_lat_i64);
            CUDA_CHECK(cudaGetLastError());
            launch_simt();
        }
    } else {
        launch_simt();
    }

    moe_v5_cast_i64_to_bf16_kernel<<<dim3(static_cast<unsigned int>(M)), dim3(96), 0, stream>>>(
        ws.y_lat_i64, y_lat);
    CUDA_CHECK(cudaGetLastError());
}

template <int InterDim>
void dispatch_moe_v5_for_inter(const __nv_bfloat16* h_lat, std::int32_t M,
                               const Mxfp4Experts& experts, __nv_bfloat16* y_lat,
                               const MoeDecodeWorkspace& ws, cudaStream_t stream) {
    if (moe_v5_cold_warps() == 6) {
        dispatch_moe_v5_for_inter_warps<InterDim, 6>(h_lat, M, experts, y_lat, ws, stream);
    } else {
        dispatch_moe_v5_for_inter_warps<InterDim, 8>(h_lat, M, experts, y_lat, ws, stream);
    }
}

void moe_decode_fused_v5(const __nv_bfloat16* h_lat, std::int32_t M,
                         const Mxfp4Experts& experts, __nv_bfloat16* y_lat,
                         const MoeDecodeWorkspace& ws, cudaStream_t stream) {
    if (M <= 0) return;
    if (M > kMoeDecodeMaxTokens || !experts.has_v5_decode() || ws.y_lat_i64 == nullptr ||
        ws.h_lat_fp16 == nullptr || ws.h_lat_scale == nullptr || ws.simt_queue == nullptr ||
        ws.hot_queue == nullptr) {
        if (M >= 2) moe_group_decode(ws.idx, M, ws, stream);
        moe_up_decode(h_lat, M, ws.idx, experts, ws.act, stream, &ws);
        moe_down_combine_decode(ws.act, M, ws.idx, ws.wts, experts, y_lat, stream, &ws);
        return;
    }

    if (experts.inter_dim == 2048) {
        dispatch_moe_v5_for_inter<2048>(h_lat, M, experts, y_lat, ws, stream);
    } else if (experts.inter_dim == 4096) {
        dispatch_moe_v5_for_inter<4096>(h_lat, M, experts, y_lat, ws, stream);
    } else {
        dispatch_moe_v5_for_inter<0>(h_lat, M, experts, y_lat, ws, stream);
    }
}

void moe_latent_rms_norm(const __nv_bfloat16* x, const float* norm_w, std::int32_t T,
                         __nv_bfloat16* out, cudaStream_t stream, std::int32_t tp_size,
                         std::int32_t tp_rank) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(moe_latent_rms_norm_kernel, dim3(static_cast<unsigned int>(T)), dim3(96),
                          0, stream, x, norm_w, out, tp_size, tp_rank));
}

}  // namespace chonkengine::kernels
