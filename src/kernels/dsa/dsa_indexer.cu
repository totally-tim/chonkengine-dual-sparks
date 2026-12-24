// DSA Per-Token FP8 Lightning Indexer kernels for Mistral 5 Nano:
//   - Fused Q FP8 quant + weight scaling + K LayerNorm(128, 1e-6) + FP8 cache write
//   - Fast FP8 MQA scoring + exact top-2048 selection (up to 1M tokens)
//     score(t, s) = k_scale[s] * sum_{h=0..3} w_eff[t, h] * ReLU(dot(q_fp8[t, h], k_fp8[s]))

#include "kernels/dsa/dsa.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/dsa/dsa_load.cuh"
#include "kernels/dsa/dsa_plan.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <math_constants.h>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

constexpr int kIdxH     = dims::kIndexerHeads;    // 4
constexpr int kIdxD     = dims::kIndexerHeadDim;  // 128
constexpr int kTopK     = dims::kIndexerTopK;     // 2048
constexpr int kKwLd     = dims::kIndexerKwRows;   // 132 (k[128] | w[4])
constexpr float kAmaxFloor    = 1e-10f;
constexpr float kWeightsScale = 0.04419417382415922f;  // 1 / sqrt(128 * 4) = 1 / (16 * sqrt(2))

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
            pack_dsa_vector<std::uint32_t>(q4);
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
        pack_dsa_vector<std::uint32_t>(k4);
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
    const std::int32_t pp = (lp >= 0) ? (block_table ? pdl_coherent(block_table)[lp] : lp) : -1;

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
        (lp >= 0) ? pdl_coherent(block_tables)[static_cast<std::int64_t>(b) * max_pages_per_seq + lp] : -1;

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
// 2. Indexer scoring kernels:
//    - Scalar (chunk == 1), Tiled SIMT (chunk >= 2, seq-aligned for B > 1 && T_per_seq > 1),
//      Blackwell FP8 Tensor Core MMA (B == 1, flat or 16K outer K-slab).
//    - Streaming K loads (__ldcs) when max_keys > 65536 to preserve L2 score residency.
//    - Optional even/odd logical page sharding (Sharded=true, page_id & 1 == tp_rank).
// -----------------------------------------------------------------------------
__device__ __forceinline__ std::uint32_t float_to_sortable_u32(float f) {
    if (f == 0.0f) f = 0.0f;  // canonicalize -0.0f -> +0.0f for deterministic tie-break
    const std::uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

template <bool Streaming>
__device__ __forceinline__ float4 load_e4m3x4_k(const std::uint8_t* src) {
    if constexpr (Streaming) {
        return decode_e4m3x4(__ldcs(reinterpret_cast<const std::uint32_t*>(src)));
    } else {
        return load_e4m3x4(src);
    }
}

template <bool Streaming>
__device__ __forceinline__ float load_scale_k(const float* src) {
    if constexpr (Streaming) {
        return __ldcs(src);
    } else {
        return *src;
    }
}

__device__ __forceinline__ DsaScorePos load_score_pos_cv(const DsaScorePos* ptr) {
    unsigned long long raw;
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(raw) : "l"(ptr));
    DsaScorePos out;
    memcpy(&out, &raw, sizeof(out));
    return out;
}

template <bool Sharded>
__device__ __forceinline__ int local_key_count(int n, int tp_rank) {
    return Sharded ? dsa_sharded_local_keys(n, tp_rank) : n;
}

template <bool Sharded>
__device__ __forceinline__ int local_idx_to_global(int local_idx, int tp_rank) {
    return Sharded ? dsa_sharded_local_to_global_pos(local_idx, tp_rank) : local_idx;
}

template <bool Streaming, bool Sharded>
__global__ __launch_bounds__(256) void dsa_indexer_score_kernel(
    const std::uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
    DsaIndexerCache cache, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ block_tables, std::int32_t max_pages_per_seq,
    std::int32_t T_per_seq, std::int32_t row_base, int tp_rank,
    const SpecTreeDesc* __restrict__ tree, float* __restrict__ scores_out,
    std::int32_t score_stride) {
    const int local_t         = static_cast<int>(blockIdx.y);
    const int t               = row_base + local_t;
    const std::int32_t p      = positions[t];
    const std::int32_t n_keys = p + 1;
    if (n_keys <= kTopK) return;  // dense path: no scoring needed!

    const int tree_pos0           = tree ? tree->pos0 : 0;
    const int tree_nodes          = tree ? min(max(tree->num_nodes, 0), kSpecTreeMaxNodes) : 0;
    const std::uint32_t tree_mask = tree ? spec_tree_ancestor_mask(*tree, t) : 0u;

    const int local_page            = static_cast<int>(blockIdx.x);
    const int abs_page              = Sharded ? (local_page * 2 + tp_rank) : local_page;
    const std::int32_t key_base     = abs_page * kDsaPageTokens;
    const std::int32_t local_k_base = local_page * kDsaPageTokens;
    if (key_base >= n_keys) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Cache query q_fp8[4][128] decoded to float in SMEM (2 KiB) + w_eff[4].
    __shared__ float s_q[kIdxH][kIdxD];
    __shared__ float s_w[kIdxH];
    if (tid < kIdxH) s_w[tid] = w_eff[static_cast<std::int64_t>(t) * kIdxH + tid];
    {
        const std::uint8_t* qp   = q_fp8 + static_cast<std::int64_t>(t) * (kIdxH * kIdxD);
        const int idx0           = tid * 2;
        const std::uint16_t pair = *reinterpret_cast<const std::uint16_t*>(qp + idx0);
        const std::uint32_t f16  = mx::f16x2_from_e4m3x2(pair);
        const float2 f           = __half22float2(*reinterpret_cast<const __half2*>(&f16));
        s_q[idx0 / kIdxD][idx0 % kIdxD]             = f.x;
        s_q[(idx0 + 1) / kIdxD][(idx0 + 1) % kIdxD] = f.y;
    }
    __syncthreads();

    const int seq_id = t / T_per_seq;
    const std::int32_t phys_page =
        block_tables ? block_tables[static_cast<std::int64_t>(seq_id) * max_pages_per_seq + abs_page]
                     : abs_page;
    const std::int64_t page_slot_base = static_cast<std::int64_t>(phys_page) * kDsaPageTokens;

    // 8 warps score the 64 keys in this page (8 keys per warp; 1 lane = 4 dims of 128).
    for (int off = warp; off < kDsaPageTokens; off += 8) {
        const std::int32_t key_pos = key_base + off;
        if (key_pos >= n_keys) break;

        if (tree != nullptr && key_pos >= tree_pos0) {
            const int j = key_pos - tree_pos0;
            if (j >= tree_nodes || ((tree_mask & (1u << j)) == 0u)) {
                if (lane == 0) {
                    scores_out[static_cast<std::int64_t>(local_t) * score_stride + local_k_base + off] =
                        -CUDART_INF_F;
                }
                continue;
            }
        }

        const std::int64_t slot = page_slot_base + off;
        const float4 key        = load_e4m3x4_k<Streaming>(cache.k_fp8 + slot * kIdxD + lane * 4);
        const int d             = lane * 4;
        float score             = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxH; ++h) {
            float dot = fmaf(s_q[h][d + 0], key.x,
                        fmaf(s_q[h][d + 1], key.y,
                        fmaf(s_q[h][d + 2], key.z, s_q[h][d + 3] * key.w)));
            dot = warp_sum(dot);
            if (lane == 0 && dot > 0.0f) {
                score = fmaf(s_w[h], dot, score);
            }
        }
        if (lane == 0) {
            scores_out[static_cast<std::int64_t>(local_t) * score_stride + local_k_base + off] =
                score * load_scale_k<Streaming>(&cache.k_scale[slot]);
        }
    }
}

static_assert(kIdxD == 32 * 4 && kDsaPageTokens == 8 * 8 && kQueryTile == 8);

__device__ __forceinline__ float dot4(float4 q, float4 k) {
    return fmaf(q.x, k.x, fmaf(q.y, k.y, fmaf(q.z, k.z, q.w * k.w)));
}

// One CTA per (logical page, up to eight queries). Each warp decodes four adjacent
// keys at a time and keeps them in registers across the queries using that page.
// When align_by_seq is true (B > 1 && T_per_seq > 1), tiles align to (seq_id, query_chunk)
// so sequences never split across a tile boundary.
template <bool Streaming, bool Sharded>
__global__ __launch_bounds__(256) void dsa_indexer_score_tiled_kernel(
    const std::uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
    DsaIndexerCache cache, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ block_tables, int max_pages_per_seq,
    int T_per_seq, int row_base, int chunk, bool align_by_seq, int tp_rank,
    const SpecTreeDesc* __restrict__ tree, float* __restrict__ scores_out, int score_stride) {
    int local_t = 0;
    int rows    = 0;
    if (align_by_seq) {
        const int first_seq     = row_base / T_per_seq;
        const int tiles_per_seq = (T_per_seq + kQueryTile - 1) / kQueryTile;
        const int seq_id        = first_seq + static_cast<int>(blockIdx.y) / tiles_per_seq;
        const int sub_tile      = static_cast<int>(blockIdx.y) % tiles_per_seq;
        const int seq_row_begin = seq_id * T_per_seq + sub_tile * kQueryTile;
        const int seq_row_end   = min(seq_row_begin + kQueryTile, (seq_id + 1) * T_per_seq);
        const int clamped_begin = max(seq_row_begin, row_base);
        const int clamped_end   = min(seq_row_end, row_base + chunk);
        if (clamped_begin >= clamped_end) return;
        local_t = clamped_begin - row_base;
        rows    = clamped_end - clamped_begin;
    } else {
        local_t = static_cast<int>(blockIdx.y) * kQueryTile;
        rows    = min(kQueryTile, chunk - local_t);
    }

    const int warp         = threadIdx.x >> 5;
    const int lane         = threadIdx.x & 31;
    const int local_page   = static_cast<int>(blockIdx.x);
    const int abs_page     = Sharded ? (local_page * 2 + tp_rank) : local_page;
    const int key_base     = abs_page * kDsaPageTokens;
    const int local_k_base = local_page * kDsaPageTokens;
    const int t            = row_base + local_t;

    // Lanes 0..7 describe the tile in every warp. Never touch the page table
    // of a padded/dense row or one whose history ends before this page.
    const int n        = lane < rows ? positions[t + lane] + 1 : 0;
    const bool active  = n > kTopK && key_base < n;
    unsigned remaining = __ballot_sync(kFullWarpMask, active);
    if (!remaining) return;

    const int tree_pos0          = tree ? tree->pos0 : 0;
    const int tree_nodes         = tree ? min(max(tree->num_nodes, 0), kSpecTreeMaxNodes) : 0;
    const std::uint32_t my_tmask = (tree && lane < rows) ? spec_tree_ancestor_mask(*tree, t + lane) : 0u;

    __shared__ float4 s_q[kQueryTile][kIdxH][32];
    __shared__ float s_w[kQueryTile][kIdxH];
    if (remaining & (1u << warp)) {
        const auto q_base = static_cast<std::int64_t>(t + warp) * kIdxH;
        if (lane < kIdxH) s_w[warp][lane] = w_eff[q_base + lane];
#pragma unroll
        for (int h = 0; h < kIdxH; ++h) {
            s_q[warp][h][lane] = load_e4m3x4(q_fp8 + (q_base + h) * kIdxD + lane * 4);
        }
    }
    const auto table_offset = static_cast<std::int64_t>((t + lane) / T_per_seq) * max_pages_per_seq;
    const int physical      = active && block_tables ? block_tables[table_offset + abs_page] : abs_page;
    __syncthreads();

    // Prefill and seq-aligned tiles have one group. In B > 1, T_per_seq == 1 decode,
    // sequences sharing a prefix page share one K load.
    while (remaining) {
        const int pp         = __shfl_sync(kFullWarpMask, physical, __ffs(remaining) - 1);
        const unsigned group = remaining & __ballot_sync(kFullWarpMask, physical == pp);
        remaining &= ~group;
        const int max_n = __reduce_max_sync(kFullWarpMask, active && physical == pp ? n : 0);
        const auto slot = static_cast<std::int64_t>(pp) * kDsaPageTokens;
#pragma unroll 1
        for (int off = 4 * warp; off < kDsaPageTokens; off += 32) {
            const int first = key_base + off;
            if (first >= max_n) break;
            float4 keys[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                keys[j] = first + j < max_n
                              ? load_e4m3x4_k<Streaming>(cache.k_fp8 + (slot + off + j) * kIdxD + lane * 4)
                              : float4{};
            }
            // warp_sum4 preserves the scalar XOR reduction tree for each key. Lanes
            // 0, 8, 16 and 24 own consecutive outputs, in the same head/FMA order.
            const int key     = first + (lane >> 3);
            const int loc_key = local_k_base + off + (lane >> 3);
            const bool writer = (lane & 7) == 0 && key < max_n;
            const float scale = writer ? load_scale_k<Streaming>(&cache.k_scale[slot + off + (lane >> 3)]) : 0.0f;
#pragma unroll 1
            for (unsigned todo = group; todo; todo &= todo - 1) {
                const int r     = __ffs(todo) - 1;
                const int count = __shfl_sync(kFullWarpMask, n, r);
                if (first >= count) continue;
                const std::uint32_t tmask = tree ? __shfl_sync(kFullWarpMask, my_tmask, r) : 0u;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < kIdxH; ++h) {
                    const float4 q  = s_q[r][h][lane];
                    const float dot = warp_sum4(dot4(q, keys[0]), dot4(q, keys[1]),
                                                dot4(q, keys[2]), dot4(q, keys[3]), lane);
                    if (dot > 0.0f) score = fmaf(s_w[r][h], dot, score);
                }
                if (writer && key < count) {
                    float out_s = score * scale;
                    if (tree != nullptr && key >= tree_pos0) {
                        const int j = key - tree_pos0;
                        if (j >= tree_nodes || ((tmask & (1u << j)) == 0u)) {
                            out_s = -CUDART_INF_F;
                        }
                    }
                    scores_out[static_cast<std::int64_t>(local_t + r) * score_stride + loc_key] =
                        out_s;
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2B. Blackwell FP8 Tensor Core Indexer Scorer (B == 1, logical chunk >= 16):
//     64 queries x consecutive logical pages per CTA (256 threads = 4x2 warps).
//     Supports both flat scoring (slab_local_page_begin = 0) and 16K outer K-slab
//     tiling, plus optional even/odd logical page sharding for TP=2.
// -----------------------------------------------------------------------------
__device__ __forceinline__ int idx_swiz128(int row, int byte_col) {
    return byte_col ^ ((row & 7) << 4);
}

// A caller-supplied score buffer can start one float past an aligned address.
__device__ __forceinline__ void store_score_pair(float* dst, float a, float b, bool aligned) {
    if (aligned) {
        store_vec(dst, make_float2(a, b));
    } else {
        dst[0] = a;
        dst[1] = b;
    }
}

// Scratch for the row lengths is dead after the Q copy. Reuse its bank
// for the second asynchronous K page so the whole CTA fits in 48 KiB.
union alignas(16) IndexPage {
    std::uint8_t keys[kDsaPageTokens][kIdxD];
    struct {
        int n[kMmaQueryTile];
        int max_n[2];
    } rows;
};

template <bool Streaming, bool Sharded>
__device__ __forceinline__ float stage_index_page(
    IndexPage& dest, const DsaIndexerCache& cache, const std::int32_t* block_table,
    int local_page, int max_n, int tp_rank, int tid) {
    const int abs_page  = Sharded ? (local_page * 2 + tp_rank) : local_page;
    const int pp        = block_table ? block_table[abs_page] : abs_page;
    const auto slot     = static_cast<std::int64_t>(pp) * kDsaPageTokens;
    const int remaining = max_n - abs_page * kDsaPageTokens;
#pragma unroll
    for (int i = tid; i < kDsaPageTokens * 8; i += 256) {
        const int kr = i >> 3;
        const int kc = (i & 7) * 16;
        cp_async_zfill<16, Cache::cg>(&dest.keys[kr][idx_swiz128(kr, kc)],
                                      cache.k_fp8 + (slot + kr) * kIdxD + kc,
                                      kr < remaining ? 16 : 0);
    }
    cp_commit();
    // A warp owns one half-page. Keep one scale per lane and shuffle at store.
    const int key = tid & 63;
    return key < remaining ? load_scale_k<Streaming>(&cache.k_scale[slot + key]) : 0.0f;
}

template <bool Streaming, bool Sharded>
__global__ __launch_bounds__(256, 2) void dsa_indexer_score_mma_kernel(
    const std::uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
    DsaIndexerCache cache, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ block_table, int row_base, int chunk, int pages_per_cta,
    int slab_local_page_begin, int slab_local_pages, int tp_rank,
    float* __restrict__ scores_out, int score_stride) {
    const int first_in_slab    = static_cast<int>(blockIdx.x) * pages_per_cta;
    const int local_page_first = slab_local_page_begin + first_in_slab;
    const int local_t          = static_cast<int>(blockIdx.y) * kMmaQueryTile;
    const int rows             = min(kMmaQueryTile, chunk - local_t);
    const int t0               = row_base + local_t;
    const int tid              = static_cast<int>(threadIdx.x);
    const int warp             = tid >> 5;
    const int lane             = tid & 31;

    static_assert(kMmaQueryTile == 64 && kDsaPageTokens == 64 && kIdxH == 4 && kIdxD == 128);
    __shared__ IndexPage pages[2];
    __shared__ alignas(16) std::uint8_t sQ[kIdxH][kMmaQueryTile][kIdxD];
    static_assert(sizeof(pages) + sizeof(sQ) == 48 * 1024);
    auto& query = pages[1].rows;
    if (tid < kMmaQueryTile) {
        const int n        = (tid < rows) ? positions[t0 + tid] + 1 : 0;
        query.n[tid]       = n;
        const int warp_max = __reduce_max_sync(kFullWarpMask, n);
        if (lane == 0) query.max_n[warp] = warp_max;
    }
    __syncthreads();
    const int max_n          = max(query.max_n[0], query.max_n[1]);
    const int abs_page_first = Sharded ? (local_page_first * 2 + tp_rank) : local_page_first;
    if (max_n <= kTopK || abs_page_first * kDsaPageTokens >= max_n) return;

    const int max_global_pages = (max_n + 63) / 64;
    const int max_local_pages  = Sharded ? dsa_sharded_local_pages(max_global_pages, tp_rank) : max_global_pages;
    const int slab_cap_pages   = min(slab_local_pages, score_stride / kDsaPageTokens);
    const int local_page_last  = min(local_page_first + pages_per_cta,
                                     min(slab_local_page_begin + slab_cap_pages, max_local_pages));
    if (local_page_first >= local_page_last) return;

    // Eight 16-byte Q vectors per thread, committed with the first K page.
#pragma unroll
    for (int i = tid; i < kMmaQueryTile * kIdxH * 8; i += 256) {
        const int qr      = i >> 5;
        const int h       = (i >> 3) & 3;
        const int qc      = (i & 7) * 16;
        const bool valid  = query.n[qr] > kTopK;
        const auto offset = (static_cast<std::int64_t>(t0 + qr) * kIdxH + h) * kIdxD + qc;
        cp_async_zfill<16, Cache::cg>(&sQ[h][qr][idx_swiz128(qr, qc)],
                                      valid ? q_fp8 + offset : q_fp8, valid ? 16 : 0);
    }
    float scale = stage_index_page<Streaming, Sharded>(pages[0], cache, block_table,
                                                       local_page_first, max_n, tp_rank, tid);

    // 4 M-warps (16 queries/warp) x 2 N-warps (32 keys/warp).
    const int warp_m    = warp >> 1;
    const int warp_n    = warp & 1;
    const int group_id  = lane >> 2;
    const int thr_in_g  = lane & 3;
    const int qr0       = warp_m * 16 + group_id;
    const int qr1       = qr0 + 8;
    const int n0        = query.n[qr0];
    const int n1        = query.n[qr1];
    const auto w0       = static_cast<std::int64_t>(t0 + qr0) * kIdxH + thr_in_g;
    const auto w1       = static_cast<std::int64_t>(t0 + qr1) * kIdxH + thr_in_g;
    const float weight0 = n0 > kTopK ? w_eff[w0] : 0.0f;
    const float weight1 = n1 > kTopK ? w_eff[w1] : 0.0f;
    const bool aligned  = (reinterpret_cast<std::uintptr_t>(scores_out) & (alignof(float2) - 1)) == 0 &&
                          (score_stride & 1) == 0;
#pragma unroll 1
    for (int lp = local_page_first; lp < local_page_last; ++lp) {
        cp_wait<0>();
        __syncthreads();
        const int bank         = (lp - local_page_first) & 1;
        const auto& keys       = pages[bank].keys;
        const float next_scale = lp + 1 < local_page_last
            ? stage_index_page<Streaming, Sharded>(pages[bank ^ 1], cache, block_table, lp + 1,
                                                   max_n, tp_rank, tid)
            : 0.0f;
        if (warp_m * 16 >= rows) continue;

        float score[4][4]{};
#pragma unroll
        for (int h = 0; h < kIdxH; ++h) {
            const float wh0 = __shfl_sync(kFullWarpMask, weight0, h, kIdxH);
            const float wh1 = __shfl_sync(kFullWarpMask, weight1, h, kIdxH);
            float dot[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) dot[nt][c] = 0.0f;
            }

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_sub        = ks * 32;
                const int c0           = k_sub + thr_in_g * 4;
                const int c1           = k_sub + 16 + thr_in_g * 4;
                const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sQ[h][qr0][idx_swiz128(qr0, c0)]);
                const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sQ[h][qr1][idx_swiz128(qr1, c0)]);
                const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sQ[h][qr0][idx_swiz128(qr0, c1)]);
                const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sQ[h][qr1][idx_swiz128(qr1, c1)]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int kr           = warp_n * 32 + nt * 8 + group_id;
                    const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&keys[kr][idx_swiz128(kr, c0)]);
                    const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&keys[kr][idx_swiz128(kr, c1)]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(dot[nt][0]), "+f"(dot[nt][1]), "+f"(dot[nt][2]), "+f"(dot[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (dot[nt][0] > 0.0f) score[nt][0] = fmaf(wh0, dot[nt][0], score[nt][0]);
                if (dot[nt][1] > 0.0f) score[nt][1] = fmaf(wh0, dot[nt][1], score[nt][1]);
                if (dot[nt][2] > 0.0f) score[nt][2] = fmaf(wh1, dot[nt][2], score[nt][2]);
                if (dot[nt][3] > 0.0f) score[nt][3] = fmaf(wh1, dot[nt][3], score[nt][3]);
            }
        }

        const int abs_page        = Sharded ? (lp * 2 + tp_rank) : lp;
        const int global_key_base = abs_page * kDsaPageTokens;
        const int slab_key_base   = (lp - slab_local_page_begin) * kDsaPageTokens;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int kc0   = warp_n * 32 + nt * 8 + thr_in_g * 2;
            const int kc1   = kc0 + 1;
            const int kp0   = global_key_base + kc0;
            const int kp1   = global_key_base + kc1;
            const int skp0  = slab_key_base + kc0;
            const float ks0 = __shfl_sync(kFullWarpMask, scale, kc0 & 31);
            const float ks1 = __shfl_sync(kFullWarpMask, scale, kc1 & 31);
            if (n0 > kTopK) {
                float* dst0 = scores_out + static_cast<std::int64_t>(local_t + qr0) * score_stride + skp0;
                if (kp1 < n0) {
                    store_score_pair(dst0, score[nt][0] * ks0, score[nt][1] * ks1, aligned);
                } else if (kp0 < n0) {
                    dst0[0] = score[nt][0] * ks0;
                }
            }
            if (n1 > kTopK) {
                float* dst1 = scores_out + static_cast<std::int64_t>(local_t + qr1) * score_stride + skp0;
                if (kp1 < n1) {
                    store_score_pair(dst1, score[nt][2] * ks0, score[nt][3] * ks1, aligned);
                } else if (kp0 < n1) {
                    dst1[0] = score[nt][2] * ks0;
                }
            }
        }
        scale = next_scale;
    }
}

// -----------------------------------------------------------------------------
// 3. Exact Radix Top-2048 Building Blocks, SMEM 4096->2048 Merge, K-Slab Merge,
//    48-SM Multi-CTA Parallel Radix, TP=2 Exact Merge, and MTP Cross-Depth Reuse.
// -----------------------------------------------------------------------------
constexpr int kRadixWarps   = 8;
constexpr int kRadixThreads = kRadixWarps * 32;
constexpr int kMaskThreads  = 512;
constexpr int kFineBins     = 1 << 10;
constexpr unsigned kSuffixMask = (1u << 20) - 1;
static_assert(kFineBins + kTopK <= kRadixHighBins);

struct RadixScratch {
    int hist[kRadixHighBins];
    int totals[kMaskThreads / 32];
    int3 choice;  // digit, residual rank (1-based), population
    int inserted;
    unsigned min_suffix, max_suffix;
    int2 sizes[kRadixWarps];
};

// XOR the next five bits into the bank index for conflict-free strided
// access to contiguous descending groups of bins or ascending mask words.
__device__ __forceinline__ int radix_slot(int b) { return b ^ (b >> 5); }

__device__ __forceinline__ void radix_add(int* hist, int digit, int lane) {
    const unsigned peers = __match_any_sync(kFullWarpMask, digit);
    if (digit >= 0 && lane == __ffs(peers) - 1) {
        atomicAdd(&hist[radix_slot(digit)], __popc(peers));
    }
}

__device__ __forceinline__ void radix_add_256(int* hist, int digit, int lane) {
    const unsigned peers = __match_any_sync(kFullWarpMask, digit);
    if (digit >= 0 && lane == __ffs(peers) - 1) {
        atomicAdd(&hist[digit], __popc(peers));
    }
}

__device__ __forceinline__ int radix_scan(int count, int lane) {
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int prev = __shfl_up_sync(kFullWarpMask, count, d);
        if (lane >= d) count += prev;
    }
    return count;
}

template <int Threads>
__device__ __forceinline__ void radix_clear_fine(RadixScratch& s, int tid) {
#pragma unroll
    for (int i = tid; i < kFineBins; i += Threads) s.hist[i] = 0;
    __syncthreads();
}

template <int Bins, int Threads>
__device__ __forceinline__ int3 radix_choose(RadixScratch& s, int rank, int tid) {
    constexpr int width = Bins / Threads;
    static_assert(Threads * width == Bins && width <= 32);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int first = Bins - 1 - tid * width;
    __syncthreads();
    int count = 0;
#pragma unroll
    for (int j = 0; j < width; ++j) count += s.hist[radix_slot(first - j)];
    const int through = radix_scan(count, lane);
    if (lane == 31) s.totals[warp] = through;
    __syncthreads();
    const int prior       = __reduce_add_sync(kFullWarpMask, lane < warp ? s.totals[lane] : 0);
    const int before      = prior + through - count;
    const unsigned owners = __ballot_sync(kFullWarpMask, before < rank && rank <= before + count);
    if (owners) {
        const int owner = __ffs(owners) - 1;
        const int bin   = __shfl_sync(kFullWarpMask, first, owner) - lane;
        const int left  = rank - __shfl_sync(kFullWarpMask, before, owner);
        const int hits  = lane < width ? s.hist[radix_slot(bin)] : 0;
        const int above = radix_scan(hits, lane) - hits;
        if (above < left && left <= above + hits) s.choice = make_int3(bin, left - above, hits);
    }
    __syncthreads();
    return s.choice;
}

// -----------------------------------------------------------------------------
// 3A. Exact 1-CTA SMEM 4096->2048 Merge (used by BOTH K-Slab merge and TP=2 merge).
//     Selects exact top-2048 by (score desc, pos asc) using 4-pass 8-bit score radix
//     + optional 4-pass 8-bit ascending pos tie-break. Zero atomics in scatter.
// -----------------------------------------------------------------------------
struct MergeScratch {
    int hist[256];
    int totals[kRadixWarps];
    int3 choice;
    int2 sizes[kRadixWarps];
};

template <bool Desc>
__device__ __forceinline__ int3 radix_choose_256(MergeScratch& ms, int rank, int tid) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bin  = Desc ? (255 - tid) : tid;
    __syncthreads();
    const int count   = ms.hist[bin];
    const int through = radix_scan(count, lane);
    if (lane == 31) ms.totals[warp] = through;
    __syncthreads();
    const int prior  = __reduce_add_sync(kFullWarpMask, lane < warp ? ms.totals[lane] : 0);
    const int before = prior + through - count;
    if (before < rank && rank <= before + count) {
        ms.choice = make_int3(bin, rank - before, count);
    }
    __syncthreads();
    return ms.choice;
}

__device__ __forceinline__ void merge_topk_smem(
    const DsaScorePos* a, int na, const DsaScorePos* b, int nb, MergeScratch& ms,
    DsaScorePos* out_pairs, std::int32_t* out_ids, std::uint32_t* out_thresh_u32, int tid) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int N    = na + nb;
    if (N <= kTopK) {
        for (int i = tid; i < N; i += kRadixThreads) {
            const DsaScorePos it = (i < na) ? a[i] : b[i - na];
            if (out_pairs) out_pairs[i] = it;
            if (out_ids) out_ids[i] = it.pos;
        }
        if (tid == 0 && out_thresh_u32 != nullptr) *out_thresh_u32 = 0u;
        return;
    }

    unsigned score_prefix = 0u;
    unsigned score_mask   = 0u;
    int rank              = kTopK;
    int bucket_hits       = N;
#pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        ms.hist[tid] = 0;
        __syncthreads();
        for (int base = warp * 32; base < N; base += kRadixThreads) {
            const int i = base + lane;
            int digit   = -1;
            if (i < N) {
                const DsaScorePos it = (i < na) ? a[i] : b[i - na];
                const unsigned k     = float_to_sortable_u32(it.score);
                if ((k & score_mask) == score_prefix) {
                    digit = static_cast<int>((k >> shift) & 0xFFu);
                }
            }
            radix_add_256(ms.hist, digit, lane);
        }
        const int3 ch = radix_choose_256<true>(ms, rank, tid);
        score_prefix |= static_cast<unsigned>(ch.x) << shift;
        score_mask   |= 0xFFu << shift;
        rank          = ch.y;
        bucket_hits   = ch.z;
    }

    // Deterministic tie-break: smaller global pos wins! Since `a` and `b` hold disjoint
    // unique positions, selecting the `rank`-th smallest pos identifies exact winners.
    unsigned pos_cutoff = 0x7FFFFFFFu;
    if (bucket_hits > rank) {
        unsigned pos_prefix = 0u;
        unsigned pos_mask   = 0u;
        int tie_rank        = rank;
#pragma unroll
        for (int shift = 24; shift >= 0; shift -= 8) {
            ms.hist[tid] = 0;
            __syncthreads();
            for (int base = warp * 32; base < N; base += kRadixThreads) {
                const int i = base + lane;
                int digit   = -1;
                if (i < N) {
                    const DsaScorePos it = (i < na) ? a[i] : b[i - na];
                    if (float_to_sortable_u32(it.score) == score_prefix) {
                        const unsigned p = static_cast<unsigned>(it.pos);
                        if ((p & pos_mask) == pos_prefix) {
                            digit = static_cast<int>((p >> shift) & 0xFFu);
                        }
                    }
                }
                radix_add_256(ms.hist, digit, lane);
            }
            const int3 ch = radix_choose_256<false>(ms, tie_rank, tid);
            pos_prefix |= static_cast<unsigned>(ch.x) << shift;
            pos_mask   |= 0xFFu << shift;
            tie_rank    = ch.y;
        }
        pos_cutoff = pos_prefix;
    }

    const int groups  = (N + 31) >> 5;
    const int w_begin = min(((warp * groups) / kRadixWarps) * 32, N);
    const int w_end   = min((((warp + 1) * groups) / kRadixWarps) * 32, N);
    int w_gt          = 0;
    int w_eq          = 0;
    for (int i = w_begin + lane; i < w_end; i += 32) {
        const DsaScorePos it = (i < na) ? a[i] : b[i - na];
        const unsigned k     = float_to_sortable_u32(it.score);
        w_gt += (k > score_prefix);
        w_eq += (k == score_prefix && static_cast<unsigned>(it.pos) <= pos_cutoff);
    }
    w_gt = __reduce_add_sync(kFullWarpMask, w_gt);
    w_eq = __reduce_add_sync(kFullWarpMask, w_eq);
    if (lane == 0) ms.sizes[warp] = make_int2(w_gt, w_eq);
    __syncthreads();

    int gt = 0;
    int eq = kTopK - rank;
#pragma unroll
    for (int w = 0; w < kRadixWarps; ++w) {
        if (w < warp) {
            gt += ms.sizes[w].x;
            eq += ms.sizes[w].y;
        }
    }
    const unsigned lower = (1u << lane) - 1u;
    for (int base = w_begin; base < w_end; base += 32) {
        const int i          = base + lane;
        const bool ok        = i < w_end;
        const DsaScorePos it = ok ? ((i < na) ? a[i] : b[i - na]) : DsaScorePos{0.0f, 0};
        const unsigned k     = ok ? float_to_sortable_u32(it.score) : 0u;
        const bool is_gt     = ok && (k > score_prefix);
        const bool is_eq     = ok && (k == score_prefix && static_cast<unsigned>(it.pos) <= pos_cutoff);
        const unsigned m_gt  = __ballot_sync(kFullWarpMask, is_gt);
        const unsigned m_eq  = __ballot_sync(kFullWarpMask, is_eq);
        if (is_gt) {
            const int dst = gt + __popc(m_gt & lower);
            if (out_pairs) out_pairs[dst] = it;
            if (out_ids) out_ids[dst] = it.pos;
        }
        if (is_eq) {
            const int dst = eq + __popc(m_eq & lower);
            if (dst < kTopK) {
                if (out_pairs) out_pairs[dst] = it;
                if (out_ids) out_ids[dst] = it.pos;
            }
        }
        gt += __popc(m_gt);
        eq += __popc(m_eq);
    }
    if (tid == 0 && out_thresh_u32 != nullptr) {
        *out_thresh_u32 = score_prefix;
    }
}

__global__ __launch_bounds__(kRadixThreads, 2) void dsa_indexer_merge_topk_pairs_kernel(
    const DsaScorePos* __restrict__ even_pairs, const DsaScorePos* __restrict__ odd_pairs,
    const std::int32_t* __restrict__ positions, std::int32_t* __restrict__ selected_out,
    std::int32_t* __restrict__ counts_out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int n   = positions[t] + 1;
    if (tid == 0) counts_out[t] = min(max(n, 0), kTopK);
    if (n <= kTopK) return;

    const int even_n = min(dsa_sharded_local_keys(n, 0), kTopK);
    const int odd_n  = min(dsa_sharded_local_keys(n, 1), kTopK);
    const DsaScorePos* even_row = even_pairs + static_cast<std::int64_t>(t) * kTopK;
    const DsaScorePos* odd_row  = odd_pairs + static_cast<std::int64_t>(t) * kTopK;

    __shared__ DsaScorePos s_even[kTopK];
    __shared__ DsaScorePos s_odd[kTopK];
    __shared__ MergeScratch ms;
    static_assert(sizeof(s_even) + sizeof(s_odd) + sizeof(ms) <= 48 * 1024);

    // Use cache-volatile 64-bit loads so peer RDMA RX buffers can be read zero-copy.
    for (int i = tid; i < even_n; i += kRadixThreads) s_even[i] = load_score_pos_cv(even_row + i);
    for (int i = tid; i < odd_n; i += kRadixThreads) s_odd[i] = load_score_pos_cv(odd_row + i);
    __syncthreads();

    merge_topk_smem(s_even, even_n, s_odd, odd_n, ms, nullptr,
                    selected_out + static_cast<std::int64_t>(t) * kTopK, nullptr, tid);
}

// -----------------------------------------------------------------------------
// 3B. K-Slab Bitmap Radix + Threshold Pruning + In-CTA SMEM Running Merge.
//     Slab width <= kSlabKeys (16384): 512-word bitmaps (4 KiB) + RadixScratch
//     + 2048-pair staging all fit inside 44.5 KiB static SMEM (2 CTAs/SM).
// -----------------------------------------------------------------------------
constexpr int kSlabMaskWords = kSlabKeys / 32;  // 512

struct SlabRadixPhase {
    RadixScratch radix;
    unsigned above[kSlabMaskWords];
    unsigned equal[kSlabMaskWords];
    int position[kTopK];
    int beat_count;
};

struct SlabMergePhase {
    DsaScorePos running[kTopK];
    MergeScratch ms;
};

struct SlabShared {
    DsaScorePos slab[kTopK];
    union {
        SlabRadixPhase a;
        SlabMergePhase b;
    } u;
};
static_assert(sizeof(SlabShared) <= 48 * 1024);

// Scatter 2048 winning local indices from 512-word bitmaps into s.hist[0..2047].
__device__ __forceinline__ void slab_scatter_masks_to_hist(
    RadixScratch& s, const unsigned* above, const unsigned* equal, int groups, int rank, int tid) {
    constexpr int words = kSlabMaskWords / kRadixThreads;  // 2
    static_assert(words * 32 * kRadixThreads == kSlabKeys);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __syncthreads();
    unsigned gt_bits[words], eq_bits[words];
    int count = 0;
#pragma unroll
    for (int j = 0; j < words; ++j) {
        const int word = tid * words + j;
        const int b    = radix_slot(word);
        gt_bits[j]     = word < groups ? above[b] : 0u;
        eq_bits[j]     = word < groups ? equal[b] : 0u;
        count += __popc(gt_bits[j]) + kTopK * __popc(eq_bits[j]);
    }
    const int through = radix_scan(count, lane);
    if (lane == 31) s.totals[warp] = through;
    __syncthreads();
    const int prior       = __reduce_add_sync(kFullWarpMask, lane < warp ? s.totals[lane] : 0);
    const unsigned before = prior + through - count;
    int gt                = before % kTopK;
    int eq                = kTopK - rank + before / kTopK;
#pragma unroll
    for (int j = 0; j < words; ++j) {
        const int pos = (tid * words + j) * 32;
        for (unsigned bits = gt_bits[j]; bits; bits &= bits - 1) {
            s.hist[gt++] = pos + __ffs(bits) - 1;
        }
        for (unsigned bits = eq_bits[j]; bits && eq < kTopK; bits &= bits - 1) {
            s.hist[eq++] = pos + __ffs(bits) - 1;
        }
    }
    __syncthreads();
}

// Run exact bitmap radix top-2048 on row[0..slab_n-1] (given s.hist already holds the
// 12-bit high histogram of eligible keys). When FilterThresh is true, only keys with
// sortable_u32(row[i]) > thresh are eligible. Writes 2048 local indices into s.hist[0..2047]
// and returns the exact 32-bit cutoff prefix.
template <bool FilterThresh>
__device__ __forceinline__ unsigned slab_radix_extract_from_hist(
    const float* row, int slab_n, unsigned thresh, SlabRadixPhase& a, int tid) {
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const unsigned lower = (1u << lane) - 1u;

    const int3 high    = radix_choose<kRadixHighBins, kRadixThreads>(a.radix, kTopK, tid);
    unsigned prefix    = static_cast<unsigned>(high.x) << 20;
    int rank           = high.y;
    const bool compact = high.z <= kTopK;
    const int groups   = (slab_n + 31) >> 5;
    const int begin    = min(((warp * groups) / kRadixWarps) * 32, slab_n);
    const int end      = min((((warp + 1) * groups) / kRadixWarps) * 32, slab_n);
    int* candidates    = a.radix.hist + kFineBins;

    if (tid == 0) {
        a.radix.inserted   = 0;
        a.radix.min_suffix = kSuffixMask;
        a.radix.max_suffix = 0u;
    }
    if (!compact) {
        radix_clear_fine<kRadixThreads>(a.radix, tid);
    } else {
        __syncthreads();
    }

    unsigned lo = kSuffixMask, hi = 0u;
    int zeros = 0;
    for (int base = begin; base < end; base += 32) {
        const int i          = base + lane;
        const unsigned key   = (i < end) ? float_to_sortable_u32(row[i]) : 0u;
        const bool valid     = (i < end) && (!FilterThresh || key > thresh);
        const unsigned upper = key & ~kSuffixMask;
        const bool is_above  = valid && (upper > prefix);
        const bool hit       = valid && (upper == prefix);
        const unsigned suf   = key & kSuffixMask;
        const unsigned act   = __ballot_sync(kFullWarpMask, hit);
        const unsigned abv   = __ballot_sync(kFullWarpMask, is_above);
        if (lane == 0) {
            const int b = radix_slot(base >> 5);
            a.above[b]  = abv;
            a.equal[b]  = compact ? 0u : act;
        }
        if (compact) {
            if (act) {
                int start = (lane == 0) ? atomicAdd(&a.radix.inserted, __popc(act)) : 0;
                start     = __shfl_sync(kFullWarpMask, start, 0);
                if (hit) {
                    const int idx   = start + __popc(act & lower);
                    candidates[idx] = static_cast<int>(suf);
                    a.position[idx] = i;
                }
            }
        } else {
            if (hit) {
                lo = min(lo, suf);
                hi = max(hi, suf);
            }
            const int digit = hit ? static_cast<int>(suf >> 10) : -1;
            zeros += (digit == 0);
            radix_add(a.radix.hist, digit == 0 ? -1 : digit, lane);
        }
    }
    if (!compact) {
        lo    = __reduce_min_sync(kFullWarpMask, lo);
        hi    = __reduce_max_sync(kFullWarpMask, hi);
        zeros = __reduce_add_sync(kFullWarpMask, zeros);
        if (lane == 0) {
            if (zeros) atomicAdd(&a.radix.hist[0], zeros);
            atomicMin(&a.radix.min_suffix, lo);
            atomicMax(&a.radix.max_suffix, hi);
        }
    }
    __syncthreads();

    if (!compact && a.radix.min_suffix == a.radix.max_suffix) {
        prefix |= a.radix.min_suffix;
    } else {
#pragma unroll
        for (int shift = 10; shift >= 0; shift -= 10) {
            if (compact || shift == 0) {
                radix_clear_fine<kRadixThreads>(a.radix, tid);
                const int limit = compact ? high.z : slab_n;
                for (int base = warp * 32; base < limit; base += kRadixThreads) {
                    const int i = base + lane;
                    int digit   = -1;
                    if (i < limit) {
                        const unsigned key = compact ? static_cast<unsigned>(candidates[i])
                                                     : float_to_sortable_u32(row[i]);
                        const bool ok      = compact || !FilterThresh || (key > thresh);
                        const unsigned mat = compact ? (prefix & kSuffixMask) : prefix;
                        if (ok && (key >> (shift + 10)) == (mat >> (shift + 10))) {
                            digit = static_cast<int>((key >> shift) & (kFineBins - 1));
                        }
                    }
                    radix_add(a.radix.hist, digit, lane);
                }
            }
            const int3 part = radix_choose<kFineBins, kRadixThreads>(a.radix, rank, tid);
            prefix |= static_cast<unsigned>(part.x) << shift;
            rank = part.y;
        }

        if (compact) {
            const unsigned cutoff = prefix & kSuffixMask;
            for (int j = tid; j < high.z; j += kRadixThreads) {
                const unsigned c = static_cast<unsigned>(candidates[j]);
                if (c < cutoff) continue;
                const int pos = a.position[j];
                const int b   = radix_slot(pos >> 5);
                atomicOr(c > cutoff ? &a.above[b] : &a.equal[b], 1u << (pos & 31));
            }
        } else {
            for (int base = begin; base < end; base += 32) {
                const int i        = base + lane;
                const unsigned key = (i < end) ? float_to_sortable_u32(row[i]) : 0u;
                const bool valid   = (i < end) && (!FilterThresh || key > thresh);
                const unsigned gt  = __ballot_sync(kFullWarpMask, valid && key > prefix);
                const unsigned eq  = __ballot_sync(kFullWarpMask, valid && key == prefix);
                if (lane == 0) {
                    const int b = radix_slot(base >> 5);
                    a.above[b]  = gt;
                    a.equal[b]  = eq;
                }
            }
        }
    }

    slab_scatter_masks_to_hist(a.radix, a.above, a.equal, groups, rank, tid);
    return prefix;
}

template <bool Sharded>
__device__ __forceinline__ void slab_emit_running(
    const DsaScorePos* run_row, int emit_n, int t, std::int32_t* selected_out,
    DsaScorePos* final_pairs_out, int tid) {
    if constexpr (Sharded) {
        DsaScorePos* dst = final_pairs_out + static_cast<std::int64_t>(t) * kTopK;
        for (int i = tid; i < emit_n; i += kRadixThreads) dst[i] = run_row[i];
    } else {
        std::int32_t* dst = selected_out + static_cast<std::int64_t>(t) * kTopK;
        for (int i = tid; i < emit_n; i += kRadixThreads) dst[i] = run_row[i].pos;
    }
}

template <bool FirstSlab, bool Sharded>
__global__ __launch_bounds__(kRadixThreads, 2) void dsa_indexer_slab_topk_merge_kernel(
    const float* __restrict__ scores, int slab_stride, int slab_local_key_begin,
    const std::int32_t* __restrict__ positions, int row_base, int tp_rank, bool is_last_slab,
    DsaScorePos* __restrict__ running_pairs, std::uint32_t* __restrict__ running_thresh,
    std::int32_t* __restrict__ selected_out, std::int32_t* __restrict__ counts_out,
    DsaScorePos* __restrict__ final_pairs_out) {
    const int local_t = static_cast<int>(blockIdx.x);
    const int t       = row_base + local_t;
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid & 31;
    const int n       = positions[t] + 1;

    if constexpr (FirstSlab && !Sharded) {
        if (tid == 0 && counts_out != nullptr) counts_out[t] = min(max(n, 0), kTopK);
    }
    if (n <= kTopK) return;

    const int total_local_n = local_key_count<Sharded>(n, tp_rank);
    const int slab_n        = min(max(total_local_n - slab_local_key_begin, 0), slab_stride);
    const float* row        = scores + static_cast<std::int64_t>(local_t) * slab_stride;
    DsaScorePos* run_row    = running_pairs + static_cast<std::int64_t>(local_t) * kTopK;

    __shared__ SlabShared sh;

    if constexpr (FirstSlab) {
        // Sharded rows with 2049 <= n <= 4096 have total_local_n <= 2048: keep every local key.
        if (slab_n <= kTopK) {
            for (int i = tid; i < slab_n; i += kRadixThreads) {
                const int gpos = local_idx_to_global<Sharded>(i, tp_rank);
                if (is_last_slab) {
                    if constexpr (Sharded) {
                        final_pairs_out[static_cast<std::int64_t>(t) * kTopK + i] = DsaScorePos{row[i], gpos};
                    } else {
                        selected_out[static_cast<std::int64_t>(t) * kTopK + i] = gpos;
                    }
                } else {
                    run_row[i] = DsaScorePos{row[i], gpos};
                }
            }
            if (tid == 0) running_thresh[local_t] = 0u;
            return;
        }

        // Build 12-bit high histogram for slab 0.
        constexpr int hot = 0x800;
#pragma unroll
        for (int i = tid; i < kRadixHighBins; i += kRadixThreads) sh.u.a.radix.hist[i] = 0;
        __syncthreads();
        int plateau = 0;
        for (int base = (tid & ~31); base < slab_n; base += kRadixThreads) {
            const int i   = base + lane;
            const int bin = (i < slab_n) ? static_cast<int>(float_to_sortable_u32(row[i]) >> 20) : -1;
            plateau += (bin == hot);
            radix_add(sh.u.a.radix.hist, bin == hot ? -1 : bin, lane);
        }
        plateau = __reduce_add_sync(kFullWarpMask, plateau);
        if (lane == 0 && plateau) atomicAdd(&sh.u.a.radix.hist[radix_slot(hot)], plateau);

        const unsigned prefix = slab_radix_extract_from_hist<false>(row, slab_n, 0u, sh.u.a, tid);
        for (int i = tid; i < kTopK; i += kRadixThreads) {
            const int local_i = sh.u.a.radix.hist[i];
            const int gpos    = local_idx_to_global<Sharded>(local_i, tp_rank);
            if (is_last_slab) {
                if constexpr (Sharded) {
                    final_pairs_out[static_cast<std::int64_t>(t) * kTopK + i] = DsaScorePos{row[local_i], gpos};
                } else {
                    selected_out[static_cast<std::int64_t>(t) * kTopK + i] = gpos;
                }
            } else {
                run_row[i] = DsaScorePos{row[local_i], gpos};
            }
        }
        if (tid == 0) running_thresh[local_t] = prefix;
    } else {
        // Subsequent slabs (s >= 1):
        if (slab_n == 0) {
            if (is_last_slab) {
                slab_emit_running<Sharded>(run_row, min(total_local_n, kTopK), t, selected_out,
                                           final_pairs_out, tid);
            }
            return;
        }

        // Every key in slab s >= 1 has strictly larger global pos than every key in running_pairs,
        // so only keys with sortable score STRICTLY > running_thresh can enter the global top-2048.
        const unsigned thresh = running_thresh[local_t];
        constexpr int hot     = 0x800;
#pragma unroll
        for (int i = tid; i < kRadixHighBins; i += kRadixThreads) sh.u.a.radix.hist[i] = 0;
        if (tid == 0) sh.u.a.beat_count = 0;
        __syncthreads();

        int plateau          = 0;
        const unsigned lower = (1u << lane) - 1u;
        for (int base = (tid & ~31); base < slab_n; base += kRadixThreads) {
            const int i        = base + lane;
            const float val    = (i < slab_n) ? row[i] : 0.0f;
            const unsigned key = (i < slab_n) ? float_to_sortable_u32(val) : 0u;
            const bool beats   = (i < slab_n) && (key > thresh);
            const unsigned act = __ballot_sync(kFullWarpMask, beats);
            if (act) {
                int start = (lane == 0) ? atomicAdd(&sh.u.a.beat_count, __popc(act)) : 0;
                start     = __shfl_sync(kFullWarpMask, start, 0);
                if (beats) {
                    const int dst = start + __popc(act & lower);
                    if (dst < kTopK) {
                        sh.slab[dst] = DsaScorePos{val, local_idx_to_global<Sharded>(slab_local_key_begin + i, tp_rank)};
                    }
                }
            }
            const int bin = beats ? static_cast<int>(key >> 20) : -1;
            plateau += (bin == hot);
            radix_add(sh.u.a.radix.hist, bin == hot ? -1 : bin, lane);
        }
        plateau = __reduce_add_sync(kFullWarpMask, plateau);
        if (lane == 0 && plateau) atomicAdd(&sh.u.a.radix.hist[radix_slot(hot)], plateau);
        __syncthreads();

        const int beat_count = sh.u.a.beat_count;
        if (beat_count == 0) {
            if (is_last_slab) {
                slab_emit_running<Sharded>(run_row, min(total_local_n, kTopK), t, selected_out,
                                           final_pairs_out, tid);
            }
            return;
        }

        int slab_emit = beat_count;
        if (beat_count > kTopK) {
            (void)slab_radix_extract_from_hist<true>(row, slab_n, thresh, sh.u.a, tid);
            for (int i = tid; i < kTopK; i += kRadixThreads) {
                const int local_i = sh.u.a.radix.hist[i];
                sh.slab[i] = DsaScorePos{row[local_i], local_idx_to_global<Sharded>(slab_local_key_begin + local_i, tp_rank)};
            }
            slab_emit = kTopK;
        }

        // Retire Phase A reads before reusing union storage for Phase B SMEM merge.
        __syncthreads();
        for (int i = tid; i < kTopK; i += kRadixThreads) sh.u.b.running[i] = run_row[i];
        __syncthreads();

        DsaScorePos* out_pairs = is_last_slab ? (Sharded ? (final_pairs_out + static_cast<std::int64_t>(t) * kTopK) : nullptr) : run_row;
        std::int32_t* out_ids  = (is_last_slab && !Sharded) ? (selected_out + static_cast<std::int64_t>(t) * kTopK) : nullptr;
        std::uint32_t* out_th  = is_last_slab ? nullptr : &running_thresh[local_t];
        merge_topk_smem(sh.u.b.running, kTopK, sh.slab, slab_emit, sh.u.b.ms, out_pairs, out_ids, out_th, tid);
    }
}

// -----------------------------------------------------------------------------
// 3C. 48-SM Multi-CTA Parallel Radix Top-K (for decode / verify / batched).
//     Launches S = max(1, 48 / chunk) contiguous shards per row across all 48 SMs.
//     Preserves exact bit-for-bit order: strict winners ascending pos, then ties ascending pos.
// -----------------------------------------------------------------------------
struct alignas(32) ParallelRadixRowState {
    std::uint32_t prefix_hi;
    std::int32_t rank_hi;
    std::int32_t pop_hi;
    std::uint32_t min_suffix;
    std::uint32_t max_suffix;
    std::uint32_t prefix_32;
    std::int32_t rank_32;
    std::int32_t pad;
};
static_assert(sizeof(ParallelRadixRowState) == 32);

struct ParallelRadixShardMeta {
    std::int32_t gt_hi;
    std::int32_t eq_hi;
    std::int32_t eq_off;
    std::int32_t gt_off;
    std::int32_t gt_cnt;
    std::int32_t eq_cnt;
};
static_assert(sizeof(ParallelRadixShardMeta) == 24);

__device__ __forceinline__ void dsa_shard_range(int n, int shard, int S, int& begin, int& end) {
    const int groups = (n + 31) >> 5;
    const int g0     = static_cast<int>((static_cast<std::int64_t>(shard) * groups) / S);
    const int g1     = static_cast<int>((static_cast<std::int64_t>(shard + 1) * groups) / S);
    begin            = min(g0 << 5, n);
    end              = min(g1 << 5, n);
}

template <bool Sharded>
__global__ __launch_bounds__(kRadixThreads) void dsa_radix_par_phase1_kernel(
    const float* __restrict__ scores, int score_stride,
    const std::int32_t* __restrict__ positions, int row_base, int S, int tp_rank,
    std::int32_t* __restrict__ high_partials, std::int32_t* __restrict__ counts_out,
    DsaScorePos* __restrict__ pairs_out) {
    const int shard = static_cast<int>(blockIdx.x);
    const int row   = static_cast<int>(blockIdx.y);
    const int t     = row_base + row;
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int n     = positions[t] + 1;

    if constexpr (!Sharded) {
        if (shard == 0 && tid == 0 && counts_out != nullptr) counts_out[t] = min(max(n, 0), kTopK);
    }
    if (n <= kTopK) return;

    const int local_n    = local_key_count<Sharded>(n, tp_rank);
    const float* row_ptr = scores + static_cast<std::int64_t>(row) * score_stride;
    if constexpr (Sharded) {
        if (local_n <= kTopK) {
            if (shard == 0) {
                DsaScorePos* dst = pairs_out + static_cast<std::int64_t>(t) * kTopK;
                for (int i = tid; i < local_n; i += kRadixThreads) {
                    dst[i] = DsaScorePos{row_ptr[i], dsa_sharded_local_to_global_pos(i, tp_rank)};
                }
            }
            return;
        }
    }

    int begin = 0, end = 0;
    dsa_shard_range(local_n, shard, S, begin, end);

    __shared__ int s_hist[kRadixHighBins];
#pragma unroll
    for (int i = tid; i < kRadixHighBins; i += kRadixThreads) s_hist[i] = 0;
    __syncthreads();

    constexpr int hot = 0x800;
    int plateau       = 0;
#pragma unroll 4
    for (int base = begin + (tid & ~31); base < end; base += kRadixThreads) {
        const int i   = base + lane;
        const int bin = (i < end) ? static_cast<int>(float_to_sortable_u32(row_ptr[i]) >> 20) : -1;
        plateau += (bin == hot);
        radix_add(s_hist, bin == hot ? -1 : bin, lane);
    }
    plateau = __reduce_add_sync(kFullWarpMask, plateau);
    if (lane == 0 && plateau) atomicAdd(&s_hist[radix_slot(hot)], plateau);
    __syncthreads();

    // Store un-swizzled bin counts so Phase 2 can both choose the cutoff digit and sum gt_hi.
    std::int32_t* out =
        high_partials + (static_cast<std::int64_t>(row) * S + shard) * kRadixHighBins;
#pragma unroll
    for (int b = tid; b < kRadixHighBins; b += kRadixThreads) {
        out[b] = s_hist[radix_slot(b)];
    }
}

template <bool Sharded>
__global__ __launch_bounds__(kRadixThreads) void dsa_radix_par_phase2_kernel(
    const std::int32_t* __restrict__ positions, int row_base, int S, int tp_rank,
    const std::int32_t* __restrict__ high_partials, ParallelRadixRowState* __restrict__ row_state,
    ParallelRadixShardMeta* __restrict__ shard_meta) {
    const int row     = static_cast<int>(blockIdx.x);
    const int t       = row_base + row;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int n       = positions[t] + 1;
    const int local_n = local_key_count<Sharded>(n, tp_rank);
    if (n <= kTopK || local_n <= kTopK) return;

    __shared__ RadixScratch s;
    __shared__ int s_eq_hi[kParallelRadixMaxShards];

    const std::int32_t* row_hp =
        high_partials + static_cast<std::int64_t>(row) * S * kRadixHighBins;
#pragma unroll
    for (int b = tid; b < kRadixHighBins; b += kRadixThreads) {
        int sum = 0;
        for (int sh = 0; sh < S; ++sh) sum += row_hp[static_cast<std::int64_t>(sh) * kRadixHighBins + b];
        s.hist[radix_slot(b)] = sum;
    }
    const int3 high = radix_choose<kRadixHighBins, kRadixThreads>(s, kTopK, tid);

    ParallelRadixShardMeta* meta = shard_meta + static_cast<std::int64_t>(row) * S;
    for (int sh = warp; sh < S; sh += kRadixWarps) {
        const std::int32_t* shp = row_hp + static_cast<std::int64_t>(sh) * kRadixHighBins;
        int gt                  = 0;
        for (int b = high.x + 1 + lane; b < kRadixHighBins; b += 32) gt += shp[b];
        gt = warp_sum(gt);
        if (lane == 0) {
            const int eq    = shp[high.x];
            meta[sh].gt_hi  = gt;
            meta[sh].eq_hi  = eq;
            s_eq_hi[sh]     = eq;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        for (int sh = 0; sh < S; ++sh) {
            meta[sh].eq_off = off;
            off += s_eq_hi[sh];
        }
        row_state[row].prefix_hi  = static_cast<std::uint32_t>(high.x) << 20;
        row_state[row].rank_hi    = high.y;
        row_state[row].pop_hi     = high.z;
        row_state[row].min_suffix = kSuffixMask;
        row_state[row].max_suffix = 0u;
    }
}

template <bool Sharded>
__global__ __launch_bounds__(kRadixThreads) void dsa_radix_par_phase3_kernel(
    const float* __restrict__ scores, int score_stride,
    const std::int32_t* __restrict__ positions, int row_base, int S, int tp_rank,
    ParallelRadixRowState* __restrict__ row_state,
    const ParallelRadixShardMeta* __restrict__ shard_meta,
    std::uint32_t* __restrict__ compact_buf, std::int32_t* __restrict__ mid_partials) {
    const int shard   = static_cast<int>(blockIdx.x);
    const int row     = static_cast<int>(blockIdx.y);
    const int t       = row_base + row;
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid & 31;
    const int n       = positions[t] + 1;
    const int local_n = local_key_count<Sharded>(n, tp_rank);
    if (n <= kTopK || local_n <= kTopK) return;

    const ParallelRadixShardMeta m = shard_meta[static_cast<std::int64_t>(row) * S + shard];
    if (m.eq_hi == 0) return;  // Skip shards with zero high-bin hits.

    const ParallelRadixRowState st = row_state[row];
    const unsigned prefix_hi       = st.prefix_hi;
    const bool compact             = st.pop_hi <= kParallelRadixCompactCap;
    const float* row_ptr           = scores + static_cast<std::int64_t>(row) * score_stride;

    int begin = 0, end = 0;
    dsa_shard_range(local_n, shard, S, begin, end);

    if (compact) {
        __shared__ int s_inserted;
        if (tid == 0) s_inserted = 0;
        __syncthreads();
        std::uint32_t* dst =
            compact_buf + static_cast<std::int64_t>(row) * kParallelRadixCompactCap + m.eq_off;
        const unsigned shard_tag = static_cast<unsigned>(shard) << 20;
        const unsigned lower     = (1u << lane) - 1u;
        for (int base = begin + (tid & ~31); base < end; base += kRadixThreads) {
            const int i        = base + lane;
            const unsigned key = (i < end) ? float_to_sortable_u32(row_ptr[i]) : 0u;
            const bool hit     = (i < end) && ((key & ~kSuffixMask) == prefix_hi);
            const unsigned act = __ballot_sync(kFullWarpMask, hit);
            if (act) {
                int start = (lane == 0) ? atomicAdd(&s_inserted, __popc(act)) : 0;
                start     = __shfl_sync(kFullWarpMask, start, 0);
                if (hit) dst[start + __popc(act & lower)] = shard_tag | (key & kSuffixMask);
            }
        }
        return;
    }

    // Overflow (> 4096 hits in high bin): build 10-bit middle histogram + suffix min/max.
    __shared__ int s_mid[kFineBins];
#pragma unroll
    for (int i = tid; i < kFineBins; i += kRadixThreads) s_mid[i] = 0;
    __syncthreads();

    unsigned lo = kSuffixMask, hi = 0u;
    int zeros = 0;
    for (int base = begin + (tid & ~31); base < end; base += kRadixThreads) {
        const int i        = base + lane;
        const unsigned key = (i < end) ? float_to_sortable_u32(row_ptr[i]) : 0u;
        const bool hit     = (i < end) && ((key & ~kSuffixMask) == prefix_hi);
        const unsigned suf = key & kSuffixMask;
        if (hit) {
            lo = min(lo, suf);
            hi = max(hi, suf);
        }
        const int digit = hit ? static_cast<int>(suf >> 10) : -1;
        zeros += (digit == 0);
        radix_add(s_mid, digit == 0 ? -1 : digit, lane);
    }
    lo    = __reduce_min_sync(kFullWarpMask, lo);
    hi    = __reduce_max_sync(kFullWarpMask, hi);
    zeros = __reduce_add_sync(kFullWarpMask, zeros);
    if (lane == 0) {
        if (zeros) atomicAdd(&s_mid[0], zeros);
        if (lo <= hi) {
            atomicMin(&row_state[row].min_suffix, lo);
            atomicMax(&row_state[row].max_suffix, hi);
        }
    }
    __syncthreads();

    std::int32_t* out = mid_partials + (static_cast<std::int64_t>(row) * S + shard) * kFineBins;
#pragma unroll
    for (int b = tid; b < kFineBins; b += kRadixThreads) out[b] = s_mid[radix_slot(b)];
}

template <bool Sharded>
__global__ __launch_bounds__(kRadixThreads) void dsa_radix_par_phase4_kernel(
    const float* __restrict__ scores, int score_stride,
    const std::int32_t* __restrict__ positions, int row_base, int S, int tp_rank,
    ParallelRadixRowState* __restrict__ row_state,
    ParallelRadixShardMeta* __restrict__ shard_meta,
    const std::uint32_t* __restrict__ compact_buf, const std::int32_t* __restrict__ mid_partials) {
    const int row     = static_cast<int>(blockIdx.x);
    const int t       = row_base + row;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int n       = positions[t] + 1;
    const int local_n = local_key_count<Sharded>(n, tp_rank);
    if (n <= kTopK || local_n <= kTopK) return;

    __shared__ RadixScratch s;
    __shared__ int s_gt[kParallelRadixMaxShards];
    __shared__ int s_eq[kParallelRadixMaxShards];

    const ParallelRadixRowState st = row_state[row];
    ParallelRadixShardMeta* meta   = shard_meta + static_cast<std::int64_t>(row) * S;
    unsigned prefix                = st.prefix_hi;
    int rank                       = st.rank_hi;
    const int pop_hi               = st.pop_hi;

    if (tid < S) {
        s_gt[tid] = 0;
        s_eq[tid] = 0;
    }
    __syncthreads();

    if (pop_hi <= kParallelRadixCompactCap) {
        const std::uint32_t* comp =
            compact_buf + static_cast<std::int64_t>(row) * kParallelRadixCompactCap;
#pragma unroll
        for (int shift = 10; shift >= 0; shift -= 10) {
            radix_clear_fine<kRadixThreads>(s, tid);
            for (int base = warp * 32; base < pop_hi; base += kRadixThreads) {
                const int i = base + lane;
                int digit   = -1;
                if (i < pop_hi) {
                    const unsigned suf = comp[i] & kSuffixMask;
                    const unsigned mat = prefix & kSuffixMask;
                    if ((suf >> (shift + 10)) == (mat >> (shift + 10))) {
                        digit = static_cast<int>((suf >> shift) & (kFineBins - 1));
                    }
                }
                radix_add(s.hist, digit, lane);
            }
            const int3 part = radix_choose<kFineBins, kRadixThreads>(s, rank, tid);
            prefix |= static_cast<unsigned>(part.x) << shift;
            rank = part.y;
        }
        const unsigned cutoff_suf = prefix & kSuffixMask;
        for (int i = tid; i < pop_hi; i += kRadixThreads) {
            const unsigned item = comp[i];
            const int sh        = static_cast<int>(item >> 20);
            const unsigned suf  = item & kSuffixMask;
            if (suf > cutoff_suf) {
                atomicAdd(&s_gt[sh], 1);
            } else if (suf == cutoff_suf) {
                atomicAdd(&s_eq[sh], 1);
            }
        }
        __syncthreads();
        if (tid < S) s_gt[tid] += meta[tid].gt_hi;
    } else if (st.min_suffix == st.max_suffix) {
        // Exact tie plateau across the entire high bin: zero refinement needed!
        prefix |= st.min_suffix;
        if (tid < S) {
            s_gt[tid] = meta[tid].gt_hi;
            s_eq[tid] = meta[tid].eq_hi;
        }
    } else {
        // Rare mixed overflow bin: sum mid_partials (skipping eq_hi == 0 shards), refine low 10 bits.
        const std::int32_t* row_mp = mid_partials + static_cast<std::int64_t>(row) * S * kFineBins;
        for (int b = tid; b < kFineBins; b += kRadixThreads) {
            int sum = 0;
            for (int sh = 0; sh < S; ++sh) {
                if (meta[sh].eq_hi > 0) sum += row_mp[static_cast<std::int64_t>(sh) * kFineBins + b];
            }
            s.hist[radix_slot(b)] = sum;
        }
        const int3 part_mid = radix_choose<kFineBins, kRadixThreads>(s, rank, tid);
        prefix |= static_cast<unsigned>(part_mid.x) << 10;
        rank = part_mid.y;

        const float* row_ptr = scores + static_cast<std::int64_t>(row) * score_stride;
        radix_clear_fine<kRadixThreads>(s, tid);
        for (int base = warp * 32; base < local_n; base += kRadixThreads) {
            const int i = base + lane;
            int digit   = -1;
            if (i < local_n) {
                const unsigned key = float_to_sortable_u32(row_ptr[i]);
                if ((key >> 10) == (prefix >> 10)) digit = static_cast<int>(key & (kFineBins - 1));
            }
            radix_add(s.hist, digit, lane);
        }
        const int3 part_low = radix_choose<kFineBins, kRadixThreads>(s, rank, tid);
        prefix |= static_cast<unsigned>(part_low.x);
        rank = part_low.y;

        // Per-shard strict/tie counts within the high bin.
        for (int sh = 0; sh < S; ++sh) {
            if (meta[sh].eq_hi == 0) {
                if (tid == 0) {
                    s_gt[sh] = meta[sh].gt_hi;
                    s_eq[sh] = 0;
                }
                continue;
            }
            int begin = 0, end = 0;
            dsa_shard_range(local_n, sh, S, begin, end);
            int g = 0, e = 0;
            for (int i = begin + tid; i < end; i += kRadixThreads) {
                const unsigned key = float_to_sortable_u32(row_ptr[i]);
                g += ((key & ~kSuffixMask) == st.prefix_hi && key > prefix);
                e += (key == prefix);
            }
            g = __reduce_add_sync(kFullWarpMask, g);
            e = __reduce_add_sync(kFullWarpMask, e);
            if (lane == 0) s.sizes[warp] = make_int2(g, e);
            __syncthreads();
            if (tid == 0) {
                int tot_g = meta[sh].gt_hi;
                int tot_e = 0;
                for (int w = 0; w < kRadixWarps; ++w) {
                    tot_g += s.sizes[w].x;
                    tot_e += s.sizes[w].y;
                }
                s_gt[sh] = tot_g;
                s_eq[sh] = tot_e;
            }
            __syncthreads();
        }
    }

    __syncthreads();
    if (tid == 0) {
        int gt_off = 0;
        int eq_off = kTopK - rank;
        for (int sh = 0; sh < S; ++sh) {
            meta[sh].gt_off = gt_off;
            meta[sh].gt_cnt = s_gt[sh];
            meta[sh].eq_off = eq_off;
            meta[sh].eq_cnt = s_eq[sh];
            gt_off += s_gt[sh];
            eq_off += s_eq[sh];
        }
        row_state[row].prefix_32 = prefix;
        row_state[row].rank_32   = rank;
    }
}

template <bool Sharded>
__global__ __launch_bounds__(kRadixThreads) void dsa_radix_par_phase5_kernel(
    const float* __restrict__ scores, int score_stride,
    const std::int32_t* __restrict__ positions, int row_base, int S, int tp_rank,
    const ParallelRadixRowState* __restrict__ row_state,
    const ParallelRadixShardMeta* __restrict__ shard_meta,
    std::int32_t* __restrict__ selected_out, DsaScorePos* __restrict__ pairs_out) {
    const int shard   = static_cast<int>(blockIdx.x);
    const int row     = static_cast<int>(blockIdx.y);
    const int t       = row_base + row;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int n       = positions[t] + 1;
    const int local_n = local_key_count<Sharded>(n, tp_rank);
    if (n <= kTopK || local_n <= kTopK) return;

    const ParallelRadixShardMeta m = shard_meta[static_cast<std::int64_t>(row) * S + shard];
    if (m.gt_cnt == 0 && (m.eq_cnt == 0 || m.eq_off >= kTopK)) return;

    const unsigned prefix = row_state[row].prefix_32;
    const float* row_ptr  = scores + static_cast<std::int64_t>(row) * score_stride;

    int begin = 0, end = 0;
    dsa_shard_range(local_n, shard, S, begin, end);
    const int shard_groups = ((end - begin) + 31) >> 5;
    const int w_begin      = min(begin + ((warp * shard_groups) / kRadixWarps) * 32, end);
    const int w_end        = min(begin + (((warp + 1) * shard_groups) / kRadixWarps) * 32, end);

    int w_gt = 0, w_eq = 0;
    for (int i = w_begin + lane; i < w_end; i += 32) {
        const unsigned key = float_to_sortable_u32(row_ptr[i]);
        w_gt += (key > prefix);
        w_eq += (key == prefix);
    }
    w_gt = __reduce_add_sync(kFullWarpMask, w_gt);
    w_eq = __reduce_add_sync(kFullWarpMask, w_eq);
    __shared__ int2 s_sizes[kRadixWarps];
    if (lane == 0) s_sizes[warp] = make_int2(w_gt, w_eq);
    __syncthreads();

    int gt = m.gt_off;
    int eq = m.eq_off;
#pragma unroll
    for (int w = 0; w < kRadixWarps; ++w) {
        if (w < warp) {
            gt += s_sizes[w].x;
            eq += s_sizes[w].y;
        }
    }
    const int gt_end     = gt + w_gt;
    const unsigned lower = (1u << lane) - 1u;
    std::int32_t* out_id = Sharded ? nullptr : (selected_out + static_cast<std::int64_t>(t) * kTopK);
    DsaScorePos* out_sp  = Sharded ? (pairs_out + static_cast<std::int64_t>(t) * kTopK) : nullptr;

    for (int base = w_begin; base < w_end && (gt < gt_end || eq < kTopK); base += 32) {
        const int i           = base + lane;
        const float val       = (i < w_end) ? row_ptr[i] : 0.0f;
        const unsigned key    = (i < w_end) ? float_to_sortable_u32(val) : 0u;
        const unsigned strict = __ballot_sync(kFullWarpMask, i < w_end && key > prefix);
        const unsigned ties   = __ballot_sync(kFullWarpMask, i < w_end && key == prefix);
        if (i < w_end && key > prefix) {
            const int dst = gt + __popc(strict & lower);
            if constexpr (Sharded) {
                out_sp[dst] = DsaScorePos{val, dsa_sharded_local_to_global_pos(i, tp_rank)};
            } else {
                out_id[dst] = i;
            }
        }
        const int dst_eq = eq + __popc(ties & lower);
        if (i < w_end && key == prefix && dst_eq < kTopK) {
            if constexpr (Sharded) {
                out_sp[dst_eq] = DsaScorePos{val, dsa_sharded_local_to_global_pos(i, tp_rank)};
            } else {
                out_id[dst_eq] = i;
            }
        }
        gt += __popc(strict);
        eq += __popc(ties);
    }
}

// -----------------------------------------------------------------------------
// 3D. Existing Split-Radix (for flat MMA <= 65536) and 1-CTA Radix Fallback.
// -----------------------------------------------------------------------------
template <int Shards>
__device__ __forceinline__ void radix_high(const float* row, int n, int shard, int* hist, int tid) {
    constexpr int hot = 0x800;
    const int lane    = tid & 31;
#pragma unroll
    for (int i = tid; i < kRadixHighBins; i += kRadixThreads) hist[i] = 0;
    __syncthreads();
    int plateau = 0;
#pragma unroll 4
    for (int base = shard * kRadixThreads + (tid & ~31); base < n; base += Shards * kRadixThreads) {
        const int i   = base + lane;
        const int bin = i < n ? static_cast<int>(float_to_sortable_u32(row[i]) >> 20) : -1;
        plateau += bin == hot;
        radix_add(hist, bin == hot ? -1 : bin, lane);
    }
    plateau = __reduce_add_sync(kFullWarpMask, plateau);
    if (lane == 0 && plateau) atomicAdd(&hist[radix_slot(hot)], plateau);
}

template <bool Sharded>
__global__ __launch_bounds__(kRadixThreads) void dsa_indexer_high_hist_kernel(
    const float* __restrict__ scores, int stride, const std::int32_t* __restrict__ positions,
    int row_base, int tp_rank, std::uint16_t* __restrict__ partials) {
    const int row     = blockIdx.x;
    const int shard   = blockIdx.y;
    const int n       = positions[row_base + row] + 1;
    const int local_n = local_key_count<Sharded>(n, tp_rank);
    if (n <= kTopK || local_n <= kTopK) return;
    static_assert(((kRadixMaskKeys + kRadixThreads * kRadixShards - 1) /
                   (kRadixThreads * kRadixShards)) * kRadixThreads < 65536);
    __shared__ int hist[kRadixHighBins];
    const int tid = threadIdx.x;
    radix_high<kRadixShards>(scores + static_cast<std::int64_t>(row) * stride, local_n, shard, hist, tid);
    __syncthreads();
    auto* out = partials + (row * kRadixShards + shard) * kRadixHighBins;
#pragma unroll
    for (int i = tid; i < kRadixHighBins; i += kRadixThreads) out[i] = static_cast<std::uint16_t>(hist[i]);
}

// One bit per position replaces the final full row read. A compacted suffix
// retains its position so refinement can set exactly one of the two bitmaps.
struct RadixMasks {
    unsigned above[kRadixMaskKeys / 32];
    unsigned equal[kRadixMaskKeys / 32];
    int position[kTopK];
};

template <bool Sharded>
__device__ __forceinline__ void radix_scatter_masks(
    RadixScratch& s, const RadixMasks& masks, const float* row, int groups, int rank, int tp_rank,
    int* out_ids, DsaScorePos* out_pairs, int tid) {
    constexpr int words = kRadixMaskKeys / (32 * kMaskThreads);
    static_assert(words * 32 * kMaskThreads == kRadixMaskKeys);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __syncthreads();
    unsigned gt_bits[words], eq_bits[words];
    int count = 0;
#pragma unroll
    for (int j = 0; j < words; ++j) {
        const int word = tid * words + j;
        const int b    = radix_slot(word);
        gt_bits[j]     = word < groups ? masks.above[b] : 0;
        eq_bits[j]     = word < groups ? masks.equal[b] : 0;
        count += __popc(gt_bits[j]) + kTopK * __popc(eq_bits[j]);
    }
    const int through = radix_scan(count, lane);
    if (lane == 31) s.totals[warp] = through;
    __syncthreads();
    const int prior       = __reduce_add_sync(kFullWarpMask, lane < warp ? s.totals[lane] : 0);
    const unsigned before = prior + through - count;
    int gt                = before % kTopK;
    int eq                = kTopK - rank + before / kTopK;
#pragma unroll
    for (int j = 0; j < words; ++j) {
        const int pos = (tid * words + j) * 32;
        for (unsigned bits = gt_bits[j]; bits; bits &= bits - 1) {
            s.hist[gt++] = pos + __ffs(bits) - 1;
        }
        for (unsigned bits = eq_bits[j]; bits && eq < kTopK; bits &= bits - 1) {
            s.hist[eq++] = pos + __ffs(bits) - 1;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < kTopK; i += kMaskThreads) {
        const int idx = s.hist[i];
        if constexpr (Sharded) {
            out_pairs[i] = DsaScorePos{row[idx], dsa_sharded_local_to_global_pos(idx, tp_rank)};
        } else {
            out_ids[i] = idx;
        }
    }
}

template <bool Split, bool Sharded>
__global__ __launch_bounds__(Split ? kMaskThreads : kRadixThreads) void dsa_indexer_radix_topk_kernel(
    const float* __restrict__ scores, std::int32_t score_stride,
    const std::int32_t* __restrict__ positions, std::int32_t row_base, int tp_rank,
    std::int32_t* __restrict__ selected_out, std::int32_t* __restrict__ counts_out,
    DsaScorePos* __restrict__ pairs_out, const std::uint16_t* __restrict__ partials) {
    constexpr int threads = Split ? kMaskThreads : kRadixThreads;
    constexpr int warps   = threads / 32;
    const int local_t     = blockIdx.x;
    const int t           = row_base + local_t;
    const int tid         = threadIdx.x;
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int n           = positions[t] + 1;
    if constexpr (!Sharded) {
        if (tid == 0 && counts_out != nullptr) counts_out[t] = min(max(n, 0), kTopK);
    }
    if (n <= kTopK) return;

    const int local_n = local_key_count<Sharded>(n, tp_rank);
    const float* row  = scores + static_cast<std::int64_t>(local_t) * score_stride;
    if constexpr (Sharded) {
        if (local_n <= kTopK) {
            DsaScorePos* out_sp = pairs_out + static_cast<std::int64_t>(t) * kTopK;
            for (int i = tid; i < local_n; i += threads) {
                out_sp[i] = DsaScorePos{row[i], dsa_sharded_local_to_global_pos(i, tp_rank)};
            }
            return;
        }
    }

    __shared__ RadixScratch s;
    __shared__ RadixMasks masks;
    if (tid == 0) {
        s.inserted   = 0;
        s.min_suffix = kSuffixMask;
        s.max_suffix = 0;
    }
    if constexpr (Split) {
        const auto* hist = partials + local_t * kRadixShards * kRadixHighBins;
#pragma unroll
        for (int i = tid; i < kRadixHighBins; i += threads) {
            int count = 0;
#pragma unroll
            for (int j = 0; j < kRadixShards; ++j) count += hist[j * kRadixHighBins + i];
            s.hist[i] = count;
        }
    } else {
        radix_high<1>(row, local_n, 0, s.hist, tid);
    }
    const int3 high = radix_choose<kRadixHighBins, threads>(s, kTopK, tid);
    unsigned prefix = static_cast<unsigned>(high.x) << 20;
    int rank        = high.y;

    const int groups     = (local_n + 31) / 32;
    const int begin      = min((warp * groups / warps) * 32, local_n);
    const int end        = min(((warp + 1) * groups / warps) * 32, local_n);
    const unsigned lower = (1u << lane) - 1u;
    const bool compact   = high.z <= kTopK;
    int* candidates      = s.hist + kFineBins;
    int greater = 0, equal = 0;
    unsigned lo = kSuffixMask, hi = 0;
    if (!compact) radix_clear_fine<threads>(s, tid);
    int zeros = 0;
    for (int base = begin; base < end; base += 32) {
        const int i           = base + lane;
        const auto key        = i < end ? float_to_sortable_u32(row[i]) : 0u;
        const unsigned upper  = key & ~kSuffixMask;
        const bool hit        = i < end && upper == prefix;
        greater += upper > prefix;
        const unsigned suffix = key & kSuffixMask;
        const unsigned active = __ballot_sync(kFullWarpMask, hit);
        if constexpr (Split) {
            const unsigned above = __ballot_sync(kFullWarpMask, upper > prefix);
            if (lane == 0) {
                const int b    = radix_slot(base >> 5);
                masks.above[b] = above;
                masks.equal[b] = compact ? 0u : active;
            }
        }
        if (compact) {
            if (active) {
                int start = lane == 0 ? atomicAdd(&s.inserted, __popc(active)) : 0;
                start     = __shfl_sync(kFullWarpMask, start, 0);
                if (hit) {
                    const int index = start + __popc(active & lower);
                    if constexpr (Split) {
                        candidates[index]     = suffix;
                        masks.position[index] = i;
                    } else {
                        candidates[index] = (warp << 20) | suffix;
                    }
                }
            }
        } else {
            if (hit) {
                ++equal;
                lo = min(lo, suffix);
                hi = max(hi, suffix);
            }
            const int digit = hit ? static_cast<int>(suffix >> 10) : -1;
            zeros += digit == 0;
            radix_add(s.hist, digit == 0 ? -1 : digit, lane);
        }
    }
    if (!compact) {
        lo    = __reduce_min_sync(kFullWarpMask, lo);
        hi    = __reduce_max_sync(kFullWarpMask, hi);
        zeros = __reduce_add_sync(kFullWarpMask, zeros);
        if (lane == 0) {
            if (zeros) atomicAdd(&s.hist[0], zeros);
            atomicMin(&s.min_suffix, lo);
            atomicMax(&s.max_suffix, hi);
        }
    }
    __syncthreads();

    if (!compact && s.min_suffix == s.max_suffix) {
        prefix |= s.min_suffix;
    } else {
#pragma unroll
        for (int shift = 10; shift >= 0; shift -= 10) {
            if (compact || shift == 0) {
                radix_clear_fine<threads>(s, tid);
                const int limit = compact ? high.z : local_n;
                for (int base = warp * 32; base < limit; base += threads) {
                    const int i = base + lane;
                    int digit   = -1;
                    if (i < limit) {
                        const unsigned key   = compact ? (candidates[i] & kSuffixMask)
                                                       : float_to_sortable_u32(row[i]);
                        const unsigned match = compact ? prefix & kSuffixMask : prefix;
                        if ((key >> (shift + 10)) == (match >> (shift + 10))) {
                            digit = (key >> shift) & (kFineBins - 1);
                        }
                    }
                    radix_add(s.hist, digit, lane);
                }
            }
            const int3 part = radix_choose<kFineBins, threads>(s, rank, tid);
            prefix |= static_cast<unsigned>(part.x) << shift;
            rank = part.y;
        }

        if constexpr (Split) {
            if (compact) {
                const unsigned cutoff = prefix & kSuffixMask;
                for (int j = tid; j < high.z; j += threads) {
                    const unsigned c = candidates[j];
                    if (c < cutoff) continue;
                    const int pos = masks.position[j];
                    const int b   = radix_slot(pos >> 5);
                    atomicOr(c > cutoff ? &masks.above[b] : &masks.equal[b], 1u << (pos & 31));
                }
            } else {
                for (int base = begin; base < end; base += 32) {
                    const int i       = base + lane;
                    const auto key    = i < end ? float_to_sortable_u32(row[i]) : 0u;
                    const unsigned gt = __ballot_sync(kFullWarpMask, i < end && key > prefix);
                    const unsigned eq = __ballot_sync(kFullWarpMask, i < end && key == prefix);
                    if (lane == 0) {
                        const int b    = radix_slot(base >> 5);
                        masks.above[b] = gt;
                        masks.equal[b] = eq;
                    }
                }
            }
        } else {
            equal = 0;
            if (compact) {
                const unsigned cutoff = prefix & kSuffixMask;
                for (int i = lane; i < high.z; i += 32) {
                    const unsigned item = candidates[i];
                    if (static_cast<int>(item >> 20) == warp) {
                        greater += (item & kSuffixMask) > cutoff;
                        equal += (item & kSuffixMask) == cutoff;
                    }
                }
            } else {
                greater = 0;
                for (int i = begin + lane; i < end; i += 32) {
                    const auto key = float_to_sortable_u32(row[i]);
                    greater += key > prefix;
                    equal += key == prefix;
                }
            }
        }
    }
    auto* out_ids   = Sharded ? nullptr : (selected_out + static_cast<std::int64_t>(t) * kTopK);
    auto* out_pairs = Sharded ? (pairs_out + static_cast<std::int64_t>(t) * kTopK) : nullptr;
    if constexpr (Split) {
        radix_scatter_masks<Sharded>(s, masks, row, groups, rank, tp_rank, out_ids, out_pairs, tid);
    } else {
        greater = __reduce_add_sync(kFullWarpMask, greater);
        equal   = __reduce_add_sync(kFullWarpMask, equal);
        if (lane == 0) s.sizes[warp] = make_int2(greater, equal);
        __syncthreads();

        int gt = 0;
        int eq = kTopK - rank;
#pragma unroll
        for (int w = 0; w < warps; ++w) {
            if (w < warp) {
                gt += s.sizes[w].x;
                eq += s.sizes[w].y;
            }
        }
        const int gt_end = gt + greater;
        for (int base = begin; base < end && (gt < gt_end || eq < kTopK); base += 32) {
            const int i           = base + lane;
            const float val       = i < end ? row[i] : 0.0f;
            const auto key        = i < end ? float_to_sortable_u32(val) : 0u;
            const unsigned strict = __ballot_sync(kFullWarpMask, i < end && key > prefix);
            const unsigned ties   = __ballot_sync(kFullWarpMask, i < end && key == prefix);
            if (i < end && key > prefix) {
                const int dst = gt + __popc(strict & lower);
                if constexpr (Sharded) {
                    out_pairs[dst] = DsaScorePos{val, dsa_sharded_local_to_global_pos(i, tp_rank)};
                } else {
                    out_ids[dst] = i;
                }
            }
            const int dst = eq + __popc(ties & lower);
            if (i < end && key == prefix && dst < kTopK) {
                if constexpr (Sharded) {
                    out_pairs[dst] = DsaScorePos{val, dsa_sharded_local_to_global_pos(i, tp_rank)};
                } else {
                    out_ids[dst] = i;
                }
            }
            gt += __popc(strict);
            eq += __popc(ties);
        }
    }
}

// -----------------------------------------------------------------------------
// 3E. MTP Cross-Depth Selected-Index Reuse Update Kernel.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dsa_indexer_reuse_update_kernel(
    const std::int32_t* __restrict__ positions, std::int32_t* __restrict__ selected_inout,
    std::int32_t* __restrict__ counts_out) {
    pdl_wait();
    pdl_trigger();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int pos = pdl_coherent(positions)[t];
    const int n   = pos + 1;
    if (tid == 0) counts_out[t] = min(max(n, 0), kTopK);
    if (n <= kTopK) return;

    std::int32_t* sel = pdl_coherent(selected_inout) + static_cast<std::int64_t>(t) * kTopK;
    // Boundary safety: if d=0 was dense (n_0 <= 2048), selected_inout was never populated.
    if (n <= kTopK + 8) {
        const int base = n - kTopK;
#pragma unroll
        for (int i = tid; i < kTopK; i += 256) sel[i] = base + i;
        return;
    }

    constexpr int kLocalWin = 4;
    const int win_lo        = pos - (kLocalWin - 1);
    __shared__ unsigned s_present;
    if (tid == 0) s_present = 0u;
    __syncthreads();

    unsigned local_mask = 0u;
#pragma unroll
    for (int i = tid; i < kTopK; i += 256) {
        const int v = sel[i];
        if (v >= win_lo && v <= pos) local_mask |= 1u << (v - win_lo);
    }
    local_mask = __reduce_or_sync(kFullWarpMask, local_mask);
    if ((tid & 31) == 0 && local_mask) atomicOr(&s_present, local_mask);
    __syncthreads();

    if (tid == 0) {
        const unsigned present = s_present;
        int cursor             = kTopK - 1;
#pragma unroll
        for (int d = 0; d < kLocalWin; ++d) {
            if (present & (1u << d)) continue;
            const int target = win_lo + d;
            while (cursor >= 0) {
                const int cur = sel[cursor];
                if (cur < win_lo || cur > pos) {
                    sel[cursor] = target;
                    --cursor;
                    break;
                }
                --cursor;
            }
        }
    }
}

__global__ __launch_bounds__(256) void dsa_indexer_reuse_update_tree_kernel(
    const std::int32_t* __restrict__ positions, const SpecTreeDesc* __restrict__ tree,
    std::int32_t* __restrict__ selected_inout, std::int32_t* __restrict__ counts_out) {
    pdl_wait();
    pdl_trigger();
    const int t               = static_cast<int>(blockIdx.x);
    const int tid             = static_cast<int>(threadIdx.x);
    const SpecTreeDesc* t_ptr = pdl_coherent(tree);
    const int pos             = pdl_coherent(positions)[t];
    const int n               = pos + 1;
    if (tid == 0) counts_out[t] = min(max(n, 0), kTopK);
    if (n <= kTopK || t_ptr == nullptr) return;

    const int tree_pos0           = t_ptr->pos0;
    const int tree_nodes          = min(max(t_ptr->num_nodes, 0), kSpecTreeMaxNodes);
    const std::uint32_t tree_mask = spec_tree_ancestor_mask(*t_ptr, t);
    std::int32_t* sel             = pdl_coherent(selected_inout) + static_cast<std::int64_t>(t) * kTopK;

    int anc_pos[kSpecTreeMaxDepth];
    int n_anc = 0;
    if (t < tree_nodes) {
        const int d = min(max(t_ptr->depth[t], 0), kSpecTreeMaxDepth - 1);
        for (int a = 0; a <= d; ++a) {
            const int node = static_cast<int>(t_ptr->ancestors[t][a]);
            if (node >= 0 && node < tree_nodes) {
                const int ap = tree_pos0 + node;
                if (ap >= 0 && ap <= pos) anc_pos[n_anc++] = ap;
            }
        }
    }

    if (n <= kTopK + kSpecTreeMaxNodes) {
        const int hist_n    = max(0, tree_pos0);
        const int take_hist = min(hist_n, kTopK - n_anc);
        const int hist_base = hist_n - take_hist;
        const int total_out = take_hist + n_anc;
        if (tid == 0) counts_out[t] = total_out;
        for (int i = tid; i < kTopK; i += 256) {
            if (i < take_hist) {
                sel[i] = hist_base + i;
            } else if (i < total_out) {
                sel[i] = anc_pos[i - take_hist];
            } else {
                sel[i] = -1;
            }
        }
        return;
    }

    constexpr int kHistLocal = 3;
    int req[kHistLocal + kSpecTreeMaxDepth];
    int n_req = 0;
    for (int h = kHistLocal; h >= 1; --h) {
        const int hp = tree_pos0 - h;
        if (hp >= 0) req[n_req++] = hp;
    }
    for (int a = 0; a < n_anc; ++a) req[n_req++] = anc_pos[a];

    __shared__ unsigned s_present;
    if (tid == 0) s_present = 0u;
    __syncthreads();

    unsigned local_mask = 0u;
    for (int i = tid; i < kTopK; i += 256) {
        int v = sel[i];
        if (v >= tree_pos0) {
            const int j = v - tree_pos0;
            if (j >= tree_nodes || ((tree_mask & (1u << j)) == 0u)) {
                sel[i] = -1;
                v      = -1;
            }
        }
        if (v >= 0) {
            for (int r = 0; r < n_req; ++r) {
                if (v == req[r]) {
                    local_mask |= (1u << r);
                    break;
                }
            }
        }
    }
    local_mask = __reduce_or_sync(kFullWarpMask, local_mask);
    if ((tid & 31) == 0 && local_mask) atomicOr(&s_present, local_mask);
    __syncthreads();

    if (tid == 0) {
        const unsigned present = s_present;
        int empty_cursor       = 0;
        int tail_cursor        = kTopK - 1;
        for (int r = 0; r < n_req; ++r) {
            if (present & (1u << r)) continue;
            const int target = req[r];
            int dst          = -1;
            while (empty_cursor < kTopK) {
                if (sel[empty_cursor] < 0) {
                    dst = empty_cursor++;
                    break;
                }
                ++empty_cursor;
            }
            if (dst < 0) {
                while (tail_cursor >= 0) {
                    const int cur = sel[tail_cursor];
                    bool is_req   = false;
                    for (int q = 0; q < n_req; ++q) {
                        if (cur == req[q]) {
                            is_req = true;
                            break;
                        }
                    }
                    if (!is_req) {
                        dst = tail_cursor--;
                        break;
                    }
                    --tail_cursor;
                }
            }
            if (dst >= 0) sel[dst] = target;
        }
    }
}

// -----------------------------------------------------------------------------
// Unified host launcher for unsharded (Sharded=false) and TP=2 sharded (Sharded=true).
// -----------------------------------------------------------------------------
template <bool Sharded>
void launch_score_and_topk(const std::uint8_t* q_fp8, const float* w_eff,
                           const DsaIndexerCache& cache, const std::int32_t* positions,
                           const std::int32_t* block_tables, std::int32_t max_pages_per_seq,
                           std::int32_t B, std::int32_t T_per_seq, std::int32_t max_keys,
                           int tp_rank, void* workspace, std::size_t workspace_bytes,
                           std::int32_t* selected_out, std::int32_t* counts_out,
                           DsaScorePos* pairs_out, cudaStream_t stream,
                           const SpecTreeDesc* tree = nullptr) {
    if (B <= 0 || T_per_seq <= 0) return;
    if constexpr (Sharded) {
        if (max_keys <= kTopK) return;  // Dense rows skipped; merge writes counts_out directly.
    }

    const int T            = B * T_per_seq;
    const int global_pages = div_up(std::max(max_keys, 1), kDsaPageTokens);
    const int local_pages  = Sharded ? dsa_sharded_local_pages(global_pages, tp_rank) : global_pages;
    const int stride       = std::max(local_pages, 1) * kDsaPageTokens;
    const bool streaming   = (max_keys > kStreamingKeysThreshold);

    const auto raw_addr      = reinterpret_cast<std::uintptr_t>(workspace);
    const auto aligned_addr  = (raw_addr + 255u) & ~std::uintptr_t{255u};
    const std::size_t pad    = workspace ? static_cast<std::size_t>(aligned_addr - raw_addr) : 0u;
    const std::size_t usable = (workspace_bytes > pad) ? (workspace_bytes - pad) : 0u;
    auto* aligned_ws         = reinterpret_cast<std::uint8_t*>(aligned_addr);

    // Note: in Sharded mode, stride is per-rank (half of global), and K-slab still triggers
    // whenever single-sequence prefill has local stride > kSlabKeys!
    // Force SIMT path when tree != nullptr so non-ancestor tree masking applies to all M <= 16.
    const bool allow_mma = (B == 1) && (tree == nullptr);
    DsaScorePlan plan    = dsa_score_plan(T, stride, workspace_bytes, allow_mma);
    if (plan.k_slab_keys > 0 && dsa_k_slab_workspace_bytes(plan.k_slab_q_chunk) > usable) {
        // Unaligned workspace reduced usable bytes slightly; recompute plan on aligned bytes.
        plan = dsa_score_plan(T, stride, usable, allow_mma);
    }

    auto* scores = static_cast<float*>(workspace);
    const bool need_flat_rows = (plan.k_slab_keys == 0) || (plan.mma_rows < T);
    if (max_keys > kTopK && (!scores || (need_flat_rows && plan.capacity == 0 && plan.k_slab_keys == 0))) {
        throw std::invalid_argument("DSA score workspace too small");
    }

    int base = 0;

    // Path 1: Outer 16K K-Slab Tiling for single-sequence prefill [0, plan.mma_rows).
    if (max_keys > kTopK && plan.k_slab_keys > 0 && plan.mma_rows > 0) {
        const auto mma_kernel = streaming
            ? dsa_indexer_score_mma_kernel<true, Sharded>
            : dsa_indexer_score_mma_kernel<false, Sharded>;
        while (base < plan.mma_rows) {
            const int chunk = std::min(plan.k_slab_q_chunk, plan.mma_rows - base);
            const std::size_t sc_bytes =
                align256(static_cast<std::size_t>(chunk) * kSlabKeys * sizeof(float));
            const std::size_t pr_bytes =
                align256(static_cast<std::size_t>(chunk) * kTopK * sizeof(DsaScorePos));
            auto* slab_scores = reinterpret_cast<float*>(aligned_ws);
            auto* run_pairs   = reinterpret_cast<DsaScorePos*>(aligned_ws + sc_bytes);
            auto* run_thresh  = reinterpret_cast<std::uint32_t*>(aligned_ws + sc_bytes + pr_bytes);

            const int tiles = div_up(chunk, kMmaQueryTile);
            for (int slab_page = 0; slab_page < local_pages; slab_page += kSlabPages) {
                const int slab_pages    = std::min(kSlabPages, local_pages - slab_page);
                const int slab_stride   = slab_pages * kDsaPageTokens;
                const int pages_per_cta = dsa_score_pages_per_cta(slab_pages, tiles);
                const dim3 grid(div_up(slab_pages, pages_per_cta), tiles);
                const bool first_slab = (slab_page == 0);
                const bool last_slab  = (slab_page + slab_pages >= local_pages);

                mma_kernel<<<grid, 256, 0, stream>>>(
                    q_fp8, w_eff, cache, positions, block_tables, base, chunk, pages_per_cta,
                    slab_page, slab_pages, tp_rank, slab_scores, slab_stride);

                if (first_slab) {
                    dsa_indexer_slab_topk_merge_kernel<true, Sharded><<<chunk, kRadixThreads, 0, stream>>>(
                        slab_scores, slab_stride, slab_page * kDsaPageTokens, positions, base,
                        tp_rank, last_slab, run_pairs, run_thresh, selected_out, counts_out,
                        pairs_out);
                } else {
                    dsa_indexer_slab_topk_merge_kernel<false, Sharded><<<chunk, kRadixThreads, 0, stream>>>(
                        slab_scores, slab_stride, slab_page * kDsaPageTokens, positions, base,
                        tp_rank, last_slab, run_pairs, run_thresh, selected_out, counts_out,
                        pairs_out);
                }
            }
            base += chunk;
        }
    }

    // Path 2: Flat scoring (decode, verify, batched, short prefill, or short SIMT tail).
    while (base < T) {
        const bool mma  = (plan.k_slab_keys == 0) && (base < plan.mma_rows);
        const int cap   = std::max(plan.capacity, 1);
        const int limit = mma ? plan.mma_rows : T;
        const int chunk = std::min(cap, limit - base);
        if (max_keys > kTopK) {
            if (plan.capacity == 0) throw std::invalid_argument("DSA score workspace too small");
            if (mma) {
                const int tiles         = div_up(chunk, kMmaQueryTile);
                const int pages_per_cta = dsa_score_pages_per_cta(local_pages, tiles);
                const dim3 grid(div_up(local_pages, pages_per_cta), tiles);
                const auto mma_kernel = streaming
                    ? dsa_indexer_score_mma_kernel<true, Sharded>
                    : dsa_indexer_score_mma_kernel<false, Sharded>;
                mma_kernel<<<grid, 256, 0, stream>>>(
                    q_fp8, w_eff, cache, positions, block_tables, base, chunk, pages_per_cta,
                    0, local_pages, tp_rank, scores, stride);
            } else if (chunk >= 2) {
                const bool align_by_seq = (B > 1 && T_per_seq > 1);
                int grid_y              = 0;
                if (align_by_seq) {
                    const int first_seq     = base / T_per_seq;
                    const int last_seq      = (base + chunk - 1) / T_per_seq;
                    const int tiles_per_seq = div_up(T_per_seq, kQueryTile);
                    grid_y                  = (last_seq - first_seq + 1) * tiles_per_seq;
                } else {
                    grid_y = div_up(chunk, kQueryTile);
                }
                const dim3 grid(local_pages, grid_y);
                const auto tiled_kernel = streaming
                    ? dsa_indexer_score_tiled_kernel<true, Sharded>
                    : dsa_indexer_score_tiled_kernel<false, Sharded>;
                tiled_kernel<<<grid, 256, 0, stream>>>(
                    q_fp8, w_eff, cache, positions, block_tables, max_pages_per_seq, T_per_seq,
                    base, chunk, align_by_seq, tp_rank, tree, scores, stride);
            } else {
                const auto scalar_kernel = streaming
                    ? dsa_indexer_score_kernel<true, Sharded>
                    : dsa_indexer_score_kernel<false, Sharded>;
                scalar_kernel<<<dim3(local_pages, chunk), 256, 0, stream>>>(
                    q_fp8, w_eff, cache, positions, block_tables, max_pages_per_seq, T_per_seq,
                    base, tp_rank, tree, scores, stride);
            }
        }

        // Top-K selection on the scored flat chunk:
        //   - MMA <= 65536 fitting split-radix -> 3-shard bitmap split-radix.
        //   - Small chunk (< 48) with workspace headroom -> 48-SM multi-CTA parallel radix.
        //   - Fallback (dense, tight workspace, or chunk >= 48) -> 1-CTA radix.
        if (max_keys > kTopK && mma && dsa_split_radix_fits(chunk, stride, workspace_bytes)) {
            auto* partials = reinterpret_cast<std::uint16_t*>(
                scores + static_cast<std::size_t>(chunk) * stride);
            dsa_indexer_high_hist_kernel<Sharded><<<dim3(chunk, kRadixShards), kRadixThreads, 0, stream>>>(
                scores, stride, positions, base, tp_rank, partials);
            dsa_indexer_radix_topk_kernel<true, Sharded><<<chunk, kMaskThreads, 0, stream>>>(
                scores, stride, positions, base, tp_rank, selected_out, counts_out, pairs_out,
                partials);
        } else {
            const std::size_t score_end_addr =
                raw_addr + static_cast<std::size_t>(chunk) * static_cast<std::size_t>(stride) * sizeof(float);
            const std::size_t scratch_addr = (score_end_addr + 255u) & ~std::uintptr_t{255u};
            const std::size_t scratch_off  = scratch_addr - raw_addr;
            const std::size_t avail_after  = (workspace_bytes > scratch_off) ? (workspace_bytes - scratch_off) : 0u;

            int S = (max_keys > kTopK) ? dsa_parallel_radix_shards(chunk, stride, workspace_bytes) : 1;
            while (S > 1 && dsa_parallel_radix_scratch_bytes(chunk, S) > avail_after) --S;

            if (S >= 2) {
                auto* sb = reinterpret_cast<std::uint8_t*>(scratch_addr);
                const std::size_t hp_bytes =
                    align256(static_cast<std::size_t>(chunk) * S * kRadixHighBins * sizeof(std::int32_t));
                const std::size_t cp_bytes =
                    align256(static_cast<std::size_t>(chunk) * kParallelRadixCompactCap * sizeof(std::uint32_t));
                const std::size_t rs_bytes =
                    align256(static_cast<std::size_t>(chunk) * sizeof(ParallelRadixRowState));
                auto* high_partials = reinterpret_cast<std::int32_t*>(sb);
                auto* compact_buf   = reinterpret_cast<std::uint32_t*>(sb + hp_bytes);
                auto* row_state     = reinterpret_cast<ParallelRadixRowState*>(sb + hp_bytes + cp_bytes);
                auto* shard_meta    = reinterpret_cast<ParallelRadixShardMeta*>(sb + hp_bytes + cp_bytes + rs_bytes);

                dsa_radix_par_phase1_kernel<Sharded><<<dim3(S, chunk), kRadixThreads, 0, stream>>>(
                    scores, stride, positions, base, S, tp_rank, high_partials, counts_out, pairs_out);
                dsa_radix_par_phase2_kernel<Sharded><<<chunk, kRadixThreads, 0, stream>>>(
                    positions, base, S, tp_rank, high_partials, row_state, shard_meta);
                dsa_radix_par_phase3_kernel<Sharded><<<dim3(S, chunk), kRadixThreads, 0, stream>>>(
                    scores, stride, positions, base, S, tp_rank, row_state, shard_meta, compact_buf,
                    high_partials);
                dsa_radix_par_phase4_kernel<Sharded><<<chunk, kRadixThreads, 0, stream>>>(
                    scores, stride, positions, base, S, tp_rank, row_state, shard_meta, compact_buf,
                    high_partials);
                dsa_radix_par_phase5_kernel<Sharded><<<dim3(S, chunk), kRadixThreads, 0, stream>>>(
                    scores, stride, positions, base, S, tp_rank, row_state, shard_meta,
                    selected_out, pairs_out);
            } else {
                dsa_indexer_radix_topk_kernel<false, Sharded><<<chunk, kRadixThreads, 0, stream>>>(
                    scores, stride, positions, base, tp_rank, selected_out, counts_out, pairs_out,
                    nullptr);
            }
        }
        base += chunk;
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::size_t dsa_indexer_workspace_bytes(std::int32_t max_tokens, std::int32_t max_context) {
    const std::int32_t chunk_t = std::min<std::int32_t>(max_tokens, kMmaQueryTile);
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
                            const std::int32_t* block_table, const SpecTreeDesc* tree) {
    launch_score_and_topk<false>(q_fp8, w_eff, cache, positions, block_table, 0, 1, T, max_keys, 0,
                                 workspace, workspace_bytes, selected_out, counts_out, nullptr,
                                 stream, tree);
}

void dsa_indexer_score_topk_batched(const std::uint8_t* q_fp8, const float* w_eff,
                                    const DsaIndexerCache& cache, const std::int32_t* positions,
                                    const std::int32_t* block_tables, std::int32_t max_pages_per_seq,
                                    std::int32_t B, std::int32_t T_per_seq, std::int32_t max_keys,
                                    void* workspace, std::size_t workspace_bytes,
                                    std::int32_t* selected_out, std::int32_t* counts_out,
                                    cudaStream_t stream) {
    launch_score_and_topk<false>(q_fp8, w_eff, cache, positions, block_tables, max_pages_per_seq,
                                 B, T_per_seq, max_keys, 0, workspace, workspace_bytes,
                                 selected_out, counts_out, nullptr, stream);
}

void dsa_indexer_score_topk_packed(const std::uint8_t* q_fp8, const float* w_eff,
                                   const DsaIndexerCache& cache, const std::int32_t* positions,
                                   const DsaPackedSeqTable& table, std::int32_t max_keys,
                                   void* workspace, std::size_t workspace_bytes,
                                   std::int32_t* selected_out, std::int32_t* counts_out,
                                   cudaStream_t stream) {
    for (int s = 0; s < table.num_seqs; ++s) {
        const DsaPackedSeqDesc& d  = table.seqs[s];
        const std::int32_t seq_max = d.start_pos + d.length;
        dsa_indexer_score_topk(
            q_fp8 + static_cast<std::int64_t>(d.offset) * (kIdxH * kIdxD),
            w_eff + static_cast<std::int64_t>(d.offset) * kIdxH, cache, positions + d.offset,
            d.length, std::min(max_keys, seq_max), workspace, workspace_bytes,
            selected_out + static_cast<std::int64_t>(d.offset) * kTopK, counts_out + d.offset,
            stream, d.block_table);
    }
}

void dsa_indexer_score_topk_sharded(const std::uint8_t* q_fp8, const float* w_eff,
                                    const DsaIndexerCache& cache, const std::int32_t* positions,
                                    std::int32_t T, std::int32_t max_keys, int tp_rank,
                                    void* workspace, std::size_t workspace_bytes,
                                    DsaScorePos* local_pairs_out, cudaStream_t stream,
                                    const std::int32_t* block_table, const SpecTreeDesc* tree) {
    if (tp_rank != 0 && tp_rank != 1) {
        throw std::invalid_argument("dsa_indexer_score_topk_sharded: tp_rank must be 0 or 1");
    }
    launch_score_and_topk<true>(q_fp8, w_eff, cache, positions, block_table, 0, 1, T, max_keys,
                                tp_rank, workspace, workspace_bytes, nullptr, nullptr,
                                local_pairs_out, stream, tree);
}

void dsa_indexer_score_topk_sharded_batched(const std::uint8_t* q_fp8, const float* w_eff,
                                            const DsaIndexerCache& cache,
                                            const std::int32_t* positions,
                                            const std::int32_t* block_tables,
                                            std::int32_t max_pages_per_seq, std::int32_t B,
                                            std::int32_t T_per_seq, std::int32_t max_keys,
                                            int tp_rank, void* workspace,
                                            std::size_t workspace_bytes,
                                            DsaScorePos* local_pairs_out, cudaStream_t stream) {
    if (tp_rank != 0 && tp_rank != 1) {
        throw std::invalid_argument("dsa_indexer_score_topk_sharded: tp_rank must be 0 or 1");
    }
    launch_score_and_topk<true>(q_fp8, w_eff, cache, positions, block_tables, max_pages_per_seq,
                                B, T_per_seq, max_keys, tp_rank, workspace, workspace_bytes,
                                nullptr, nullptr, local_pairs_out, stream);
}

void dsa_indexer_merge_topk_pairs(const DsaScorePos* even_pairs, const DsaScorePos* odd_pairs,
                                  const std::int32_t* positions, std::int32_t T,
                                  std::int32_t* selected_out, std::int32_t* counts_out,
                                  cudaStream_t stream) {
    if (T <= 0) return;
    dsa_indexer_merge_topk_pairs_kernel<<<static_cast<unsigned int>(T), kRadixThreads, 0, stream>>>(
        even_pairs, odd_pairs, positions, selected_out, counts_out);
    CUDA_CHECK(cudaGetLastError());
}

void dsa_indexer_reuse_update(const std::int32_t* positions, std::int32_t T,
                              std::int32_t* selected_inout, std::int32_t* counts_out,
                              cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(dsa_indexer_reuse_update_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(256), 0, stream, positions, selected_inout, counts_out));
}

void dsa_indexer_reuse_update_tree(const std::int32_t* positions, std::int32_t T,
                                   const SpecTreeDesc* tree, std::int32_t* selected_inout,
                                   std::int32_t* counts_out, cudaStream_t stream) {
    if (T <= 0) return;
    if (tree == nullptr) {
        dsa_indexer_reuse_update(positions, T, selected_inout, counts_out, stream);
        return;
    }
    CUDA_CHECK(pdl_launch(dsa_indexer_reuse_update_tree_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(256), 0, stream, positions, tree, selected_inout, counts_out));
}

}  // namespace chonkengine::kernels
