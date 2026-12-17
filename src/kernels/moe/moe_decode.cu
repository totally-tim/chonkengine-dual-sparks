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

// -----------------------------------------------------------------------------
// 1. Sigmoid + score-space bias Top-10 routing (exact match to moe.py).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128) void moe_route_kernel(
    const float* __restrict__ logits, const float* __restrict__ biases, std::int32_t M,
    std::int32_t* __restrict__ idx_out, float* __restrict__ wts_out) {
    pdl_wait();
    pdl_trigger();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int m    = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + warp;
    if (m >= M) return;

    const float* row = pdl_coherent(logits) + static_cast<std::int64_t>(m) * kE;

    std::uint64_t keys[16];
    float scores[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e              = i * 32 + lane;
        const float lg           = row[e];
        const float sc           = 1.0f / (1.0f + expf(-lg));
        scores[i]                = sc;
        const float k            = sc + biases[e];
        const std::uint32_t bits = __float_as_uint(k);
        const std::uint32_t ord  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        keys[i] = (static_cast<std::uint64_t>(ord) << 32) | static_cast<std::uint64_t>(kE - 1 - e);
    }

    int top_ids[kTopK];
    float top_scores[kTopK];
    float score_sum = 0.0f;

#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        std::uint64_t best_local = 0ull;
        int best_i               = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (keys[i] > best_local) {
                best_local = keys[i];
                best_i     = i;
            }
        }
        std::uint64_t best = best_local;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const std::uint64_t o = __shfl_xor_sync(0xffffffffu, best, off);
            if (o > best) best = o;
        }
        const int win_e = kE - 1 - static_cast<int>(best & 0xFFFFFFFFu);
        float win_score = 0.0f;
        if (best_local == best) {
            win_score    = scores[best_i];
            keys[best_i] = 0ull;
        }
        win_score     = __shfl_sync(0xffffffffu, win_score, win_e & 31);
        top_ids[k]    = win_e;
        top_scores[k] = win_score;
        score_sum += win_score;
    }

    if (lane < kTopK) {
        const float inv = (score_sum > 0.0f) ? (kScale / score_sum) : 0.0f;
        idx_out[static_cast<std::int64_t>(m) * kTopK + lane] = top_ids[lane];
        wts_out[static_cast<std::int64_t>(m) * kTopK + lane] = top_scores[lane] * inv;
    }
}

// -----------------------------------------------------------------------------
// 2. Single-CTA GPU expert deduplication for M >= 2 (<= 240 pairs across E=512).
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
    if (tid < total_pairs) {
        const int e = idx_p[tid];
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

    if (tid < total_pairs) {
        const int e = idx_p[tid];
        if (e >= 0 && e < kE) {
            const std::uint32_t dst = atomicAdd(&s_cur[e], 1u);
            group_pairs[dst]        = tid;
        }
    }
}

// -----------------------------------------------------------------------------
// 3A. Zero-SMEM, 0-sync, 100%-lane-utilized MXFP4 Up + ClampedRelu2 (M == 1).
//     16 rows/CTA (8 lanes/row), 3 exact 128B coalesced weight bursts/row, L1-cached uint4 h_lat!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void moe_up_decode_m1_kernel(
    const __nv_bfloat16* __restrict__ h_lat, const std::int32_t* __restrict__ idx,
    const std::uint8_t* __restrict__ w1, const std::uint8_t* __restrict__ w1_scale,
    std::int32_t inter_dim, __nv_bfloat16* __restrict__ act_out) {
    pdl_wait();
    pdl_trigger();

    const int pair   = static_cast<int>(blockIdx.y);
    const int tid    = static_cast<int>(threadIdx.x);
    const int row_in = tid >> 3;  // 0..31 (32 rows/CTA, 8 lanes/row)
    const int sub    = tid & 7;   // 0..7
    const int row    = static_cast<int>(blockIdx.x) * 32 + row_in;
    if (row >= inter_dim) return;

    const int e             = pdl_coherent(idx)[pair];
    const std::uint64_t pol = l2::policy<l2::Evict::first>();
    const __nv_bfloat16* hp =
        pdl_coherent(h_lat) + static_cast<std::int64_t>(pair / kTopK) * kLatent;

    const std::int64_t row_idx = static_cast<std::int64_t>(e) * inter_dim + row;
    const std::uint8_t* w_base = w1 + row_idx * 384;
    const std::uint8_t* s_base = w1_scale + row_idx * 24;

    float dot = 0.0f;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int kb             = p * 8 + sub;
        const float sc           = mx::ue8m0_to_f32(s_base[kb]);
        const uint4 w_raw        = ld_stream_u4(w_base + kb * 16, pol);
        const std::uint32_t w[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
        const __nv_bfloat16* xp  = hp + kb * 32;
        float blk_dot            = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint4 x_raw        = *reinterpret_cast<const uint4*>(xp + g * 8);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
            std::uint32_t f16x2[4];
            mx::f16x2_from_e2m1x8(w[g], f16x2);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(x2[j]);
                const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&f16x2[j]));
                blk_dot         = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, blk_dot));
            }
        }
        dot = fmaf(blk_dot, sc, dot);
    }

    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
    if (sub == 0) {
        act_out[static_cast<std::int64_t>(pair) * inter_dim + row] =
            __float2bfloat16_rn(mx::clamped_relu2_f32(dot, dims::kClampedRelu2Max));
    }
}

// -----------------------------------------------------------------------------
// 3B. Zero-SMEM, 0-sync, 0-bank-conflict Expert-Deduplicated MXFP4 Up (M >= 2).
//     32 rows/CTA (256 threads), loads w1 ONCE from DRAM for up to 4 tokens simultaneously,
//     reading h_lat[tok] directly from L1 cache via vectorized uint4 loads!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void moe_up_decode_grouped_kernel(
    const __nv_bfloat16* __restrict__ h_lat, const std::int32_t* __restrict__ unique_e,
    const std::int32_t* __restrict__ group_off, const std::int32_t* __restrict__ group_cnt,
    const std::int32_t* __restrict__ group_pairs, const std::int32_t* __restrict__ num_unique,
    const std::uint8_t* __restrict__ w1, const std::uint8_t* __restrict__ w1_scale,
    std::int32_t inter_dim, __nv_bfloat16* __restrict__ act_out) {
    pdl_wait();
    pdl_trigger();

    const int u = static_cast<int>(blockIdx.y);
    if (u >= *pdl_coherent(num_unique)) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int row_in = tid >> 3;  // 0..31 (32 rows/CTA)
    const int sub    = tid & 7;   // 0..7
    const int row    = static_cast<int>(blockIdx.x) * 32 + row_in;
    if (row >= inter_dim) return;

    const int e              = pdl_coherent(unique_e)[u];
    const int off            = pdl_coherent(group_off)[u];
    const int cnt            = pdl_coherent(group_cnt)[u];
    const std::int32_t* gp   = pdl_coherent(group_pairs);
    const std::uint64_t pol  = l2::policy<l2::Evict::first>();
    const __nv_bfloat16* h_p = pdl_coherent(h_lat);

    const std::int64_t row_idx = static_cast<std::int64_t>(e) * inter_dim + row;
    const std::uint8_t* w_base = w1 + row_idx * 384;
    const std::uint8_t* s_base = w1_scale + row_idx * 24;

    // Fast branchless singleton path (~80-90% of unique experts at T=2..8!): 1 acc, 1 ptr, 0 branches!
    if (cnt == 1) {
        const int pair          = gp[off];
        const __nv_bfloat16* hp = h_p + static_cast<std::int64_t>(pair / kTopK) * kLatent;
        float dot               = 0.0f;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int kb             = p * 8 + sub;
            const float sc           = mx::ue8m0_to_f32(s_base[kb]);
            const uint4 w_raw        = ld_stream_u4(w_base + kb * 16, pol);
            const std::uint32_t w[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
            const __nv_bfloat16* xp  = hp + kb * 32;
            float blk_dot            = 0.0f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 x_raw        = *reinterpret_cast<const uint4*>(xp + g * 8);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
                std::uint32_t f16x2[4];
                mx::f16x2_from_e2m1x8(w[g], f16x2);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(x2[j]);
                    const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&f16x2[j]));
                    blk_dot         = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, blk_dot));
                }
            }
            dot = fmaf(blk_dot, sc, dot);
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        if (sub == 0) {
            act_out[static_cast<std::int64_t>(pair) * inter_dim + row] =
                __float2bfloat16_rn(mx::clamped_relu2_f32(dot, dims::kClampedRelu2Max));
        }
        return;
    }

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int chunk = min(4, cnt - t0);
        int pairs[4];
        const __nv_bfloat16* h_rows[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            pairs[c]  = (c < chunk) ? gp[off + t0 + c] : 0;
            h_rows[c] = h_p + static_cast<std::int64_t>(pairs[c] / kTopK) * kLatent;
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int kb             = p * 8 + sub;
            const float sc           = mx::ue8m0_to_f32(s_base[kb]);
            const uint4 w_raw        = ld_stream_u4(w_base + kb * 16, pol);
            const std::uint32_t w[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};

            float bdot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                std::uint32_t f16x2[4];
                mx::f16x2_from_e2m1x8(w[g], f16x2);
                const int col = kb * 32 + g * 8;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < chunk) {
                        const uint4 x_raw        = *reinterpret_cast<const uint4*>(h_rows[c] + col);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 xf = __bfloat1622float2(x2[j]);
                            const float2 wf =
                                __half22float2(*reinterpret_cast<const __half2*>(&f16x2[j]));
                            bdot[c] = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, bdot[c]));
                        }
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < chunk) acc[c] = fmaf(bdot[c], sc, acc[c]);
            }
        }

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < chunk) {
                acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], 4);
                acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], 2);
                acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], 1);
                if (sub == 0) {
                    act_out[static_cast<std::int64_t>(pairs[c]) * inter_dim + row] =
                        __float2bfloat16_rn(mx::clamped_relu2_f32(acc[c], dims::kClampedRelu2Max));
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 4A. Single-token MXFP4 Down + Weighted Combine (M == 1).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void moe_down_combine_decode_m1_kernel(
    const __nv_bfloat16* __restrict__ act, const std::int32_t* __restrict__ idx,
    const float* __restrict__ wts, const std::uint8_t* __restrict__ w2,
    const std::uint8_t* __restrict__ w2_scale, std::int32_t inter_dim,
    __nv_bfloat16* __restrict__ y_lat_out) {
    pdl_wait();
    pdl_trigger();

    const int m    = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d    = static_cast<int>(blockIdx.x) * 8 + warp;
    if (d >= kLatent) return;

    const std::int32_t k_blocks  = inter_dim >> 5;  // 64 (TP=2) or 128 (TP=1)
    const std::int32_t row_bytes = inter_dim >> 1;  // 1024 (TP=2) or 2048 (TP=1)
    const std::uint64_t pol      = l2::policy<l2::Evict::first>();
    const __nv_bfloat16* act_m   = pdl_coherent(act) + static_cast<std::int64_t>(m) * kTopK * inter_dim;
    const std::int32_t* idx_m    = pdl_coherent(idx) + static_cast<std::int64_t>(m) * kTopK;
    const float* wts_m           = pdl_coherent(wts) + static_cast<std::int64_t>(m) * kTopK;

    float total_acc = 0.0f;
    for (int slot = 0; slot < kTopK; ++slot) {
        const int e                = idx_m[slot];
        const float wt             = wts_m[slot];
        const __nv_bfloat16* a_row = act_m + static_cast<std::int64_t>(slot) * inter_dim;
        const std::int64_t w_row   = static_cast<std::int64_t>(e) * kLatent + d;

        float slot_acc = 0.0f;
        for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
            const float sc               = mx::ue8m0_to_f32(w2_scale[w_row * k_blocks + kb]);
            const uint4 w_raw            = ld_stream_u4(w2 + w_row * row_bytes + kb * 16, pol);
            const std::uint32_t words[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
            const __nv_bfloat16* ap      = a_row + kb * 32;

            float blk_dot = 0.0f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 a_raw        = *reinterpret_cast<const uint4*>(ap + g * 8);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a_raw);
                std::uint32_t f16x2[4];
                mx::f16x2_from_e2m1x8(words[g], f16x2);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 af = __bfloat1622float2(a2[j]);
                    const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&f16x2[j]));
                    blk_dot         = fmaf(af.x, wf.x, fmaf(af.y, wf.y, blk_dot));
                }
            }
            slot_acc = fmaf(blk_dot, sc, slot_acc);
        }
        total_acc = fmaf(slot_acc, wt, total_acc);
    }

    total_acc = warp_sum(total_acc);
    if (lane == 0) {
        y_lat_out[static_cast<std::int64_t>(m) * kLatent + d] = __float2bfloat16_rn(total_acc);
    }
}

// -----------------------------------------------------------------------------
// 4B. Expert-Deduplicated MXFP4 Down (M >= 2) + fast L2 weighted combine!
//     Loads each unique expert's w2 ONCE from DRAM for up to 4 tokens simultaneously!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void moe_down_decode_grouped_kernel(
    const __nv_bfloat16* __restrict__ act, const std::int32_t* __restrict__ unique_e,
    const std::int32_t* __restrict__ group_off, const std::int32_t* __restrict__ group_cnt,
    const std::int32_t* __restrict__ group_pairs, const std::int32_t* __restrict__ num_unique,
    const std::uint8_t* __restrict__ w2, const std::uint8_t* __restrict__ w2_scale,
    std::int32_t inter_dim, float* __restrict__ down_tmp) {
    pdl_wait();
    pdl_trigger();

    const int u = static_cast<int>(blockIdx.y);
    if (u >= *pdl_coherent(num_unique)) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d    = static_cast<int>(blockIdx.x) * 8 + warp;
    if (d >= kLatent) return;

    const int e                  = pdl_coherent(unique_e)[u];
    const int off                = pdl_coherent(group_off)[u];
    const int cnt                = pdl_coherent(group_cnt)[u];
    const std::int32_t* gp       = pdl_coherent(group_pairs);
    const std::int32_t k_blocks  = inter_dim >> 5;
    const std::int32_t row_bytes = inter_dim >> 1;
    const std::uint64_t pol      = l2::policy<l2::Evict::first>();
    const std::int64_t w_row     = static_cast<std::int64_t>(e) * kLatent + d;
    const __nv_bfloat16* act_p   = pdl_coherent(act);

    // Fast branchless singleton path (~80-90% of unique experts at T=2..8!): 1 acc, 1 ptr, 0 branches!
    if (cnt == 1) {
        const int pair          = gp[off];
        const __nv_bfloat16* ap = act_p + static_cast<std::int64_t>(pair) * inter_dim;
        float acc               = 0.0f;
        for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
            const float sc               = mx::ue8m0_to_f32(w2_scale[w_row * k_blocks + kb]);
            const uint4 w_raw            = ld_stream_u4(w2 + w_row * row_bytes + kb * 16, pol);
            const std::uint32_t words[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
            const __nv_bfloat16* ab      = ap + kb * 32;
            float blk_dot                = 0.0f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 a_raw        = *reinterpret_cast<const uint4*>(ab + g * 8);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a_raw);
                std::uint32_t f16x2[4];
                mx::f16x2_from_e2m1x8(words[g], f16x2);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 af = __bfloat1622float2(a2[j]);
                    const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&f16x2[j]));
                    blk_dot         = fmaf(af.x, wf.x, fmaf(af.y, wf.y, blk_dot));
                }
            }
            acc = fmaf(blk_dot, sc, acc);
        }
        const float total = warp_sum(acc);
        if (lane == 0) down_tmp[static_cast<std::int64_t>(pair) * kLatent + d] = total;
        return;
    }

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int chunk = min(4, cnt - t0);
        int pairs[4];
        const __nv_bfloat16* a_rows[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            pairs[c]  = (c < chunk) ? gp[off + t0 + c] : 0;
            a_rows[c] = act_p + static_cast<std::int64_t>(pairs[c]) * inter_dim;
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
            const float sc               = mx::ue8m0_to_f32(w2_scale[w_row * k_blocks + kb]);
            const uint4 w_raw            = ld_stream_u4(w2 + w_row * row_bytes + kb * 16, pol);
            const std::uint32_t words[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};

            float bdot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                std::uint32_t f16x2[4];
                mx::f16x2_from_e2m1x8(words[g], f16x2);
                const int col = kb * 32 + g * 8;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < chunk) {
                        const uint4 a_raw        = *reinterpret_cast<const uint4*>(a_rows[c] + col);
                        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a_raw);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 af = __bfloat1622float2(a2[j]);
                            const float2 wf =
                                __half22float2(*reinterpret_cast<const __half2*>(&f16x2[j]));
                            bdot[c] = fmaf(af.x, wf.x, fmaf(af.y, wf.y, bdot[c]));
                        }
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < chunk) acc[c] = fmaf(bdot[c], sc, acc[c]);
            }
        }

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < chunk) {
                const float total = warp_sum(acc[c]);
                if (lane == 0) {
                    down_tmp[static_cast<std::int64_t>(pairs[c]) * kLatent + d] = total;
                }
            }
        }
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

std::size_t moe_decode_workspace_bytes(std::int32_t max_m, std::int32_t tp_size) {
    const std::int32_t inter = dims::kExpertInter / tp_size;
    const std::size_t pairs  = static_cast<std::size_t>(max_m) * kTopK;
    return align256(pairs * sizeof(std::int32_t)) +
           align256(pairs * sizeof(float)) +
           align256(pairs * inter * sizeof(__nv_bfloat16)) +
           align256(pairs * kLatent * sizeof(float)) +
           align256(pairs * sizeof(std::int32_t)) * 4u +
           align256(sizeof(std::int32_t));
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
    ws.act = reinterpret_cast<__nv_bfloat16*>(p);
    p += align256(pairs * inter * sizeof(__nv_bfloat16));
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
                   const Mxfp4Experts& experts, __nv_bfloat16* act, cudaStream_t stream,
                   const MoeDecodeWorkspace* ws) {
    if (M <= 0) return;
    if (M >= 2 && ws != nullptr && ws->unique_e != nullptr) {
        const dim3 grid(static_cast<unsigned int>(div_up(experts.inter_dim, 32)),
                        static_cast<unsigned int>(M * kTopK));
        CUDA_CHECK(pdl_launch(moe_up_decode_grouped_kernel, grid, dim3(256), 0, stream, h_lat,
                              ws->unique_e, ws->group_off, ws->group_cnt, ws->group_pairs,
                              ws->num_unique, experts.w1, experts.w1_scale, experts.inter_dim, act));
        return;
    }
    const dim3 grid(static_cast<unsigned int>(div_up(experts.inter_dim, 32)),
                    static_cast<unsigned int>(M * kTopK));
    CUDA_CHECK(pdl_launch(moe_up_decode_m1_kernel, grid, dim3(256), 0, stream, h_lat, idx,
                          experts.w1, experts.w1_scale, experts.inter_dim, act));
}

void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Mxfp4Experts& experts, __nv_bfloat16* y_lat,
                             cudaStream_t stream, const MoeDecodeWorkspace* ws) {
    if (M <= 0) return;
    if (M >= 2 && ws != nullptr && ws->down_tmp != nullptr) {
        const dim3 grid(static_cast<unsigned int>(kLatent / 8),
                        static_cast<unsigned int>(M * kTopK));
        CUDA_CHECK(pdl_launch(moe_down_decode_grouped_kernel, grid, dim3(256), 0, stream, act,
                              ws->unique_e, ws->group_off, ws->group_cnt, ws->group_pairs,
                              ws->num_unique, experts.w2, experts.w2_scale, experts.inter_dim,
                              ws->down_tmp));
        CUDA_CHECK(pdl_launch(moe_combine_decode_kernel, dim3(static_cast<unsigned int>(M)),
                              dim3(96), 0, stream, ws->down_tmp, wts, y_lat));
        return;
    }
    const dim3 grid(static_cast<unsigned int>(kLatent / 8), static_cast<unsigned int>(M));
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
