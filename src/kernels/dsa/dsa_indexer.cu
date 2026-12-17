// DSA Per-Token FP8 Lightning Indexer kernels for Mistral 5 Nano:
//   - Fused Q FP8 quant + weight scaling + K LayerNorm(128, 1e-6) + FP8 cache write
//   - Fast FP8 MQA scoring + exact top-2048 selection (up to 1M tokens)
//     score(t, s) = k_scale[s] * sum_{h=0..3} w_eff[t, h] * ReLU(dot(q_fp8[t, h], k_fp8[s]))

#include "kernels/dsa/dsa.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

constexpr int kIdxH     = dims::kIndexerHeads;    // 4
constexpr int kIdxD     = dims::kIndexerHeadDim;  // 128
constexpr int kTopK     = dims::kIndexerTopK;     // 2048
constexpr int kKwLd     = dims::kIndexerKwRows;   // 132 (k[128] | w[4])
constexpr float kAmaxFloor    = 1e-10f;
constexpr float kWeightsScale = 0.04419417382415922f;  // 1 / sqrt(128 * 4) = 1 / (16 * sqrt(2))
constexpr int kQueryChunk     = 64;

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

__device__ __forceinline__ float ue8m0_pow2_scale(float amax) {
    amax = fmaxf(amax, kAmaxFloor);
    const float raw          = amax * (1.0f / 448.0f);
    const std::uint32_t bits = (__float_as_uint(raw) + 0x7FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

// -----------------------------------------------------------------------------
// 1. Indexer prepare: 160 threads (5 warps) per token:
//      warps 0..3 -> quantize Q heads 0..3 (128 dims each, 4 elems/lane) + compute w_eff[h]
//      warp 4     -> LayerNorm(128, 1e-6) on K + quantize + write paged cache!
// -----------------------------------------------------------------------------
__device__ __forceinline__ void indexer_prepare_one(
    const __nv_bfloat16* q_row, const __nv_bfloat16* kw_row,
    const float* k_norm_w, const float* k_norm_b, std::int32_t phys_page, std::int32_t page_off,
    const DsaIndexerCache& cache, std::uint8_t* q_fp8_row, float* w_eff_row, int warp, int lane) {
    if (warp < kIdxH) {
        const __nv_bfloat16* qh = q_row + warp * kIdxD + lane * 4;
        float vals[4];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vals[i] = __bfloat162float(qh[i]);
            amax    = fmaxf(amax, fabsf(vals[i]));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float q_sc = ue8m0_pow2_scale(amax);
        const float inv  = (q_sc == 0.0f) ? 0.0f : (1.0f / q_sc);
        std::uint8_t q4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = fminf(fmaxf(vals[i] * inv, -448.0f), 448.0f);
            q4[i]         = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
        }
        *reinterpret_cast<std::uint32_t*>(q_fp8_row + warp * kIdxD + lane * 4) =
            *reinterpret_cast<const std::uint32_t*>(q4);
        if (lane == 0) {
            const float w_raw = __bfloat162float(kw_row[kIdxD + warp]);
            w_eff_row[warp]   = w_raw * q_sc * kWeightsScale;
        }
        return;
    }

    // Warp 4: LayerNorm(128, 1e-6) on K -> BF16 -> FP8 quant -> paged cache.
    if (phys_page < 0) return;
    const __nv_bfloat16* kh = kw_row + lane * 4;
    float v[4];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(kh[i]);
        sum += v[i];
    }
    const float mean = warp_sum(sum) * (1.0f / static_cast<float>(kIdxD));
    float var        = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] -= mean;
        var += v[i] * v[i];
    }
    const float inv_std = rsqrtf(warp_sum(var) * (1.0f / static_cast<float>(kIdxD)) +
                                 dims::kIndexerNormEps);

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d    = lane * 4 + i;
        const float yn = v[i] * inv_std * k_norm_w[d] + k_norm_b[d];
        // Match indexer.py line 255: round through BF16 before FP8 quantization.
        v[i] = __bfloat162float(__float2bfloat16_rn(yn));
        amax = fmaxf(amax, fabsf(v[i]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float k_sc = ue8m0_pow2_scale(amax);
    const float inv  = (k_sc == 0.0f) ? 0.0f : (1.0f / k_sc);
    std::uint8_t k4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float s = fminf(fmaxf(v[i] * inv, -448.0f), 448.0f);
        k4[i]         = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
    }
    if (phys_page < 0) return;
    const std::int64_t slot = static_cast<std::int64_t>(phys_page) * kDsaPageTokens + page_off;
    *reinterpret_cast<std::uint32_t*>(cache.k_fp8 + slot * kIdxD + lane * 4) =
        *reinterpret_cast<const std::uint32_t*>(k4);
    if (lane == 0) {
        cache.k_scale[slot] = k_sc;
    }
}

__global__ __launch_bounds__(160) void dsa_indexer_prepare_kernel(
    const __nv_bfloat16* __restrict__ q_bf16, const __nv_bfloat16* __restrict__ kw_bf16,
    const float* __restrict__ k_norm_w, const float* __restrict__ k_norm_b,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ block_table,
    DsaIndexerCache cache, std::uint8_t* __restrict__ q_fp8_out, float* __restrict__ w_eff_out) {
    pdl_wait();
    pdl_trigger();
    const int t          = static_cast<int>(blockIdx.x);
    const int warp       = (q_bf16 == nullptr) ? kIdxH : (static_cast<int>(threadIdx.x) >> 5);
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t p = pdl_coherent(positions)[t];
    const std::int32_t lp = p >= 0 ? (p / kDsaPageTokens) : -1;
    const std::int32_t po = p >= 0 ? (p % kDsaPageTokens) : 0;
    const std::int32_t pp = (lp >= 0) ? (block_table ? block_table[lp] : lp) : -1;

    indexer_prepare_one(q_bf16 ? (pdl_coherent(q_bf16) + static_cast<std::int64_t>(t) * (kIdxH * kIdxD)) : nullptr,
                        pdl_coherent(kw_bf16) + static_cast<std::int64_t>(t) * kKwLd,
                        k_norm_w, k_norm_b, pp, po, cache,
                        q_fp8_out ? (q_fp8_out + static_cast<std::int64_t>(t) * (kIdxH * kIdxD)) : nullptr,
                        w_eff_out ? (w_eff_out + static_cast<std::int64_t>(t) * kIdxH) : nullptr,
                        warp, lane);
}

__global__ __launch_bounds__(160) void dsa_indexer_prepare_batched_kernel(
    const __nv_bfloat16* __restrict__ q_bf16, const __nv_bfloat16* __restrict__ kw_bf16,
    const float* __restrict__ k_norm_w, const float* __restrict__ k_norm_b,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ block_tables,
    std::int32_t max_pages_per_seq, std::int32_t T_per_seq, DsaIndexerCache cache,
    std::uint8_t* __restrict__ q_fp8_out, float* __restrict__ w_eff_out) {
    pdl_wait();
    pdl_trigger();
    const int t          = static_cast<int>(blockIdx.x);
    const int b          = t / T_per_seq;
    const int warp       = (q_bf16 == nullptr) ? kIdxH : (static_cast<int>(threadIdx.x) >> 5);
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t p = pdl_coherent(positions)[t];
    const std::int32_t lp = p >= 0 ? (p / kDsaPageTokens) : -1;
    const std::int32_t po = p >= 0 ? (p % kDsaPageTokens) : 0;
    const std::int32_t pp =
        (lp >= 0) ? block_tables[static_cast<std::int64_t>(b) * max_pages_per_seq + lp] : -1;

    indexer_prepare_one(q_bf16 ? (pdl_coherent(q_bf16) + static_cast<std::int64_t>(t) * (kIdxH * kIdxD)) : nullptr,
                        pdl_coherent(kw_bf16) + static_cast<std::int64_t>(t) * kKwLd,
                        k_norm_w, k_norm_b, pp, po, cache,
                        q_fp8_out ? (q_fp8_out + static_cast<std::int64_t>(t) * (kIdxH * kIdxD)) : nullptr,
                        w_eff_out ? (w_eff_out + static_cast<std::int64_t>(t) * kIdxH) : nullptr,
                        warp, lane);
}

__global__ __launch_bounds__(160) void dsa_indexer_prepare_packed_kernel(
    const __nv_bfloat16* __restrict__ q_bf16, const __nv_bfloat16* __restrict__ kw_bf16,
    const float* __restrict__ k_norm_w, const float* __restrict__ k_norm_b,
    const std::int32_t* __restrict__ positions, DsaPackedSeqTable table, DsaIndexerCache cache,
    std::uint8_t* __restrict__ q_fp8_out, float* __restrict__ w_eff_out) {
    const int seq = static_cast<int>(blockIdx.y);
    const int i   = static_cast<int>(blockIdx.x);
    if (seq >= table.num_seqs || i >= table.seqs[seq].length) return;
    const DsaPackedSeqDesc d = table.seqs[seq];
    const int t              = d.offset + i;
    const std::int32_t p     = positions[t];
    const std::int32_t lp    = p >= 0 ? (p / kDsaPageTokens) : -1;
    const std::int32_t po    = p >= 0 ? (p % kDsaPageTokens) : 0;
    const std::int32_t pp    = (lp >= 0) ? (d.block_table ? d.block_table[lp] : lp) : -1;
    const int warp           = (q_bf16 == nullptr) ? kIdxH : (static_cast<int>(threadIdx.x) >> 5);

    indexer_prepare_one(q_bf16 ? (q_bf16 + static_cast<std::int64_t>(t) * (kIdxH * kIdxD)) : nullptr,
                        kw_bf16 + static_cast<std::int64_t>(t) * kKwLd,
                        k_norm_w, k_norm_b, pp, po, cache,
                        q_fp8_out ? (q_fp8_out + static_cast<std::int64_t>(t) * (kIdxH * kIdxD)) : nullptr,
                        w_eff_out ? (w_eff_out + static_cast<std::int64_t>(t) * kIdxH) : nullptr,
                        warp, static_cast<int>(threadIdx.x) & 31);
}

// -----------------------------------------------------------------------------
// 2. Indexer scoring kernel: scores every key s in [0, pos] for sparse queries (pos + 1 > 2048).
//    Grid: (ceil(max_keys / 64), T_chunk). Block: 256 threads (8 warps, each warp scores 8 keys!).
// -----------------------------------------------------------------------------
__device__ __forceinline__ std::uint32_t float_to_sortable_u32(float f) {
    const std::uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__global__ __launch_bounds__(256) void dsa_indexer_score_kernel(
    const std::uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
    DsaIndexerCache cache, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ block_tables, std::int32_t max_pages_per_seq,
    std::int32_t T_per_seq, std::int32_t row_base, std::int32_t max_keys,
    float* __restrict__ scores_out, std::int32_t score_stride) {
    const int local_t    = static_cast<int>(blockIdx.y);
    const int t          = row_base + local_t;
    const std::int32_t p = positions[t];
    const std::int32_t n_keys = p + 1;
    if (n_keys <= kTopK) return;  // dense path: no scoring needed!

    const int page_idx   = static_cast<int>(blockIdx.x);
    const std::int32_t key_base = page_idx * kDsaPageTokens;
    if (key_base >= n_keys) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Cache query q_fp8[4][128] decoded to float in SMEM (2 KiB) + w_eff[4].
    __shared__ float s_q[kIdxH][kIdxD];
    __shared__ float s_w[kIdxH];
    if (tid < kIdxH) s_w[tid] = w_eff[static_cast<std::int64_t>(t) * kIdxH + tid];
    {
        const std::uint8_t* qp = q_fp8 + static_cast<std::int64_t>(t) * (kIdxH * kIdxD);
        // 256 threads x 2 bytes = 512 bytes = 4 x 128!
        const int idx0 = tid * 2;
        const std::uint16_t pair = *reinterpret_cast<const std::uint16_t*>(qp + idx0);
        const std::uint32_t f16  = mx::f16x2_from_e4m3x2(pair);
        const float2 f           = __half22float2(*reinterpret_cast<const __half2*>(&f16));
        s_q[idx0 / kIdxD][idx0 % kIdxD]     = f.x;
        s_q[(idx0 + 1) / kIdxD][(idx0 + 1) % kIdxD] = f.y;
    }
    __syncthreads();

    const int seq_id = (T_per_seq > 0) ? (t / T_per_seq) : 0;
    const std::int32_t phys_page =
        block_tables ? block_tables[static_cast<std::int64_t>(seq_id) * max_pages_per_seq + page_idx]
                     : page_idx;
    const std::int64_t page_slot_base = static_cast<std::int64_t>(phys_page) * kDsaPageTokens;

    // 8 warps score the 64 keys in this page (8 keys per warp; 1 lane = 4 dims of 128).
    for (int off = warp; off < kDsaPageTokens; off += 8) {
        const std::int32_t key_pos = key_base + off;
        if (key_pos >= n_keys) break;

        const std::int64_t slot = page_slot_base + off;
        const std::uint32_t k4  =
            *reinterpret_cast<const std::uint32_t*>(cache.k_fp8 + slot * kIdxD + lane * 4);
        const std::uint32_t f0 = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(k4 & 0xFFFFu));
        const std::uint32_t f1 = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(k4 >> 16));
        const float2 a         = __half22float2(*reinterpret_cast<const __half2*>(&f0));
        const float2 b         = __half22float2(*reinterpret_cast<const __half2*>(&f1));

        const int d = lane * 4;
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxH; ++h) {
            float dot = fmaf(s_q[h][d + 0], a.x,
                        fmaf(s_q[h][d + 1], a.y,
                        fmaf(s_q[h][d + 2], b.x, s_q[h][d + 3] * b.y)));
            dot = warp_sum(dot);
            if (lane == 0 && dot > 0.0f) {
                score = fmaf(s_w[h], dot, score);
            }
        }
        if (lane == 0) {
            scores_out[static_cast<std::int64_t>(local_t) * score_stride + key_pos] =
                score * cache.k_scale[slot];
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Exact 4-pass 8-bit MSB radix-select top-2048 kernel (1 CTA of 256 threads per query).
//    Handles up to 1M keys with deterministic lower-pos tie breaking, zero host sync!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dsa_indexer_radix_topk_kernel(
    const float* __restrict__ scores, std::int32_t score_stride,
    const std::int32_t* __restrict__ positions, std::int32_t row_base,
    std::int32_t* __restrict__ selected_out, std::int32_t* __restrict__ counts_out) {
    const int local_t       = static_cast<int>(blockIdx.x);
    const int t             = row_base + local_t;
    const int tid           = static_cast<int>(threadIdx.x);
    const std::int32_t n    = positions[t] + 1;

    if (n <= kTopK) {
        if (tid == 0) counts_out[t] = (n > 0) ? n : 0;
        return;
    }

    const float* row = scores + static_cast<std::int64_t>(local_t) * score_stride;
    __shared__ std::uint32_t s_hist[256];
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_rem;
    __shared__ std::uint32_t s_write_gt;

    if (tid == 0) {
        s_prefix = 0u;
        s_rem    = static_cast<std::uint32_t>(kTopK);
    }
    __syncthreads();

    // 4 passes x 8 bits from MSB (shift 24) to LSB (shift 0) find the exact 2048-th largest score key!
    for (int pass = 0; pass < 4; ++pass) {
        const int shift           = 24 - pass * 8;
        const std::uint32_t mask  = (pass == 0) ? 0u : (~0u << (shift + 8));
        const std::uint32_t pref  = s_prefix;

        s_hist[tid] = 0u;
        __syncthreads();

        for (std::int32_t i = tid; i < n; i += 256) {
            const std::uint32_t key = float_to_sortable_u32(row[i]);
            if ((key & mask) == pref) {
                const std::uint32_t bucket = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            std::uint32_t rem = s_rem;
            for (int b = 255; b >= 0; --b) {
                const std::uint32_t cnt = s_hist[b];
                if (rem <= cnt) {
                    s_prefix = pref | (static_cast<std::uint32_t>(b) << shift);
                    s_rem    = rem;
                    break;
                }
                rem -= cnt;
            }
        }
        __syncthreads();
    }

    const std::uint32_t threshold = s_prefix;
    const std::uint32_t need_eq   = s_rem;  // how many items with key == threshold we take (lowest pos first)

    // Pass 5: emit all items with key > threshold, plus the first `need_eq` items with key == threshold.
    // First count exact number of strictly greater items (`gt_count = kTopK - need_eq`).
    const std::uint32_t gt_cap = static_cast<std::uint32_t>(kTopK) - need_eq;
    if (tid == 0) {
        s_write_gt    = 0u;
        counts_out[t] = kTopK;
    }
    __syncthreads();

    std::int32_t* out = selected_out + static_cast<std::int64_t>(t) * kTopK;
    // Scan in chunks to keep tie-breaking deterministic; emit strictly greater first, then exact ties.
    for (std::int32_t i = tid; i < n; i += 256) {
        const std::uint32_t key = float_to_sortable_u32(row[i]);
        if (key > threshold) {
            const std::uint32_t dst = atomicAdd(&s_write_gt, 1u);
            if (dst < gt_cap) out[dst] = i;
        }
    }
    // Tie-break exact threshold hits in ascending position order (warp/thread 0 scan over matches).
    // In practice ties are tiny (1..few); a single fast scan by tid=0 or parallel compaction suffices.
    __syncthreads();
    if (need_eq > 0 && tid == 0) {
        std::uint32_t emitted = 0;
        for (std::int32_t i = 0; i < n && emitted < need_eq; ++i) {
            if (float_to_sortable_u32(row[i]) == threshold) {
                out[gt_cap + emitted] = i;
                ++emitted;
            }
        }
    }
}

}  // namespace

std::size_t dsa_indexer_workspace_bytes(std::int32_t max_tokens, std::int32_t max_context) {
    const std::int32_t chunk_t = std::min<std::int32_t>(max_tokens, kQueryChunk);
    const std::int32_t stride  = (max_context + 63) & ~63;
    return align256(static_cast<std::size_t>(chunk_t) * stride * sizeof(float));
}

void dsa_indexer_prepare(const __nv_bfloat16* q_bf16, const __nv_bfloat16* kw_bf16,
                         const float* k_norm_w, const float* k_norm_b,
                         const std::int32_t* positions, std::int32_t T,
                         const DsaIndexerCache& cache, std::uint8_t* q_fp8_out,
                         float* w_eff_out, cudaStream_t stream,
                         const std::int32_t* block_table) {
    if (T <= 0) return;
    const unsigned int threads = (q_bf16 == nullptr) ? 32u : 160u;
    CUDA_CHECK(pdl_launch(dsa_indexer_prepare_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(threads), 0, stream, q_bf16, kw_bf16, k_norm_w, k_norm_b, positions,
                          block_table, cache, q_fp8_out, w_eff_out));
}

void dsa_indexer_prepare_batched(const __nv_bfloat16* q_bf16, const __nv_bfloat16* kw_bf16,
                                 const float* k_norm_w, const float* k_norm_b,
                                 const std::int32_t* positions, const std::int32_t* block_tables,
                                 std::int32_t max_pages_per_seq, std::int32_t B,
                                 std::int32_t T_per_seq, const DsaIndexerCache& cache,
                                 std::uint8_t* q_fp8_out, float* w_eff_out, cudaStream_t stream) {
    if (B <= 0 || T_per_seq <= 0) return;
    const unsigned int threads = (q_bf16 == nullptr) ? 32u : 160u;
    CUDA_CHECK(pdl_launch(dsa_indexer_prepare_batched_kernel,
                          dim3(static_cast<unsigned int>(B * T_per_seq)), dim3(threads), 0, stream,
                          q_bf16, kw_bf16, k_norm_w, k_norm_b, positions, block_tables,
                          max_pages_per_seq, T_per_seq, cache, q_fp8_out, w_eff_out));
}

void dsa_indexer_prepare_packed(const __nv_bfloat16* q_bf16, const __nv_bfloat16* kw_bf16,
                                const float* k_norm_w, const float* k_norm_b,
                                const std::int32_t* positions, const DsaPackedSeqTable& table,
                                const DsaIndexerCache& cache, std::uint8_t* q_fp8_out,
                                float* w_eff_out, cudaStream_t stream) {
    if (table.num_seqs <= 0) return;
    std::int32_t max_len = 0;
    for (int i = 0; i < table.num_seqs; ++i) max_len = std::max(max_len, table.seqs[i].length);
    if (max_len <= 0) return;
    const dim3 grid(static_cast<unsigned int>(max_len), static_cast<unsigned int>(table.num_seqs));
    const unsigned int threads = (q_bf16 == nullptr) ? 32u : 160u;
    dsa_indexer_prepare_packed_kernel<<<grid, threads, 0, stream>>>(
        q_bf16, kw_bf16, k_norm_w, k_norm_b, positions, table, cache, q_fp8_out, w_eff_out);
    CUDA_CHECK(cudaGetLastError());
}

void dsa_indexer_score_topk(const std::uint8_t* q_fp8, const float* w_eff,
                            const DsaIndexerCache& cache, const std::int32_t* positions,
                            std::int32_t T, std::int32_t max_keys, void* workspace,
                            std::size_t workspace_bytes, std::int32_t* selected_out,
                            std::int32_t* counts_out, cudaStream_t stream,
                            const std::int32_t* block_table) {
    if (T <= 0) return;
    const std::int32_t stride = (std::max(max_keys, kDsaPageTokens) + 63) & ~63;
    const std::int32_t pages  = div_up(std::max(max_keys, 1), kDsaPageTokens);
    const std::int32_t max_chunk =
        std::max<std::int32_t>(1, static_cast<std::int32_t>(
                                      workspace_bytes / (static_cast<std::size_t>(stride) * sizeof(float))));
    auto* scores = static_cast<float*>(workspace);

    for (std::int32_t base = 0; base < T; base += max_chunk) {
        const std::int32_t chunk = std::min(max_chunk, T - base);
        if (max_keys > kTopK) {
            const dim3 grid_score(static_cast<unsigned int>(pages),
                                  static_cast<unsigned int>(chunk));
            dsa_indexer_score_kernel<<<grid_score, 256, 0, stream>>>(
                q_fp8, w_eff, cache, positions, block_table, 0, 0, base, max_keys, scores, stride);
        }
        dsa_indexer_radix_topk_kernel<<<static_cast<unsigned int>(chunk), 256, 0, stream>>>(
            scores, stride, positions, base, selected_out, counts_out);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dsa_indexer_score_topk_batched(const std::uint8_t* q_fp8, const float* w_eff,
                                    const DsaIndexerCache& cache, const std::int32_t* positions,
                                    const std::int32_t* block_tables, std::int32_t max_pages_per_seq,
                                    std::int32_t B, std::int32_t T_per_seq, std::int32_t max_keys,
                                    void* workspace, std::size_t workspace_bytes,
                                    std::int32_t* selected_out, std::int32_t* counts_out,
                                    cudaStream_t stream) {
    const std::int32_t T = B * T_per_seq;
    if (T <= 0) return;
    const std::int32_t stride = (std::max(max_keys, kDsaPageTokens) + 63) & ~63;
    const std::int32_t pages  = div_up(std::max(max_keys, 1), kDsaPageTokens);
    const std::int32_t max_chunk =
        std::max<std::int32_t>(1, static_cast<std::int32_t>(
                                      workspace_bytes / (static_cast<std::size_t>(stride) * sizeof(float))));
    auto* scores = static_cast<float*>(workspace);

    for (std::int32_t base = 0; base < T; base += max_chunk) {
        const std::int32_t chunk = std::min(max_chunk, T - base);
        if (max_keys > kTopK) {
            const dim3 grid_score(static_cast<unsigned int>(pages),
                                  static_cast<unsigned int>(chunk));
            dsa_indexer_score_kernel<<<grid_score, 256, 0, stream>>>(
                q_fp8, w_eff, cache, positions, block_tables, max_pages_per_seq, T_per_seq, base,
                max_keys, scores, stride);
        }
        dsa_indexer_radix_topk_kernel<<<static_cast<unsigned int>(chunk), 256, 0, stream>>>(
            scores, stride, positions, base, selected_out, counts_out);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dsa_indexer_score_topk_packed(const std::uint8_t* q_fp8, const float* w_eff,
                                   const DsaIndexerCache& cache, const std::int32_t* positions,
                                   const DsaPackedSeqTable& table, std::int32_t max_keys,
                                   void* workspace, std::size_t workspace_bytes,
                                   std::int32_t* selected_out, std::int32_t* counts_out,
                                   cudaStream_t stream) {
    for (int s = 0; s < table.num_seqs; ++s) {
        const DsaPackedSeqDesc& d = table.seqs[s];
        const std::int32_t seq_max = d.start_pos + d.length;
        dsa_indexer_score_topk(
            q_fp8 + static_cast<std::int64_t>(d.offset) * (kIdxH * kIdxD),
            w_eff + static_cast<std::int64_t>(d.offset) * kIdxH, cache, positions + d.offset,
            d.length, std::min(max_keys, seq_max), workspace, workspace_bytes,
            selected_out + static_cast<std::int64_t>(d.offset) * kTopK, counts_out + d.offset,
            stream, d.block_table);
    }
}

}  // namespace chonkengine::kernels
