// DSA Per-Token FP8 Lightning Indexer kernels for Mistral 5 Nano:
//   - Fused Q FP8 quant + weight scaling + K LayerNorm(128, 1e-6) + FP8 cache write
//   - Fast FP8 MQA scoring + exact top-2048 selection (up to 1M tokens)
//     score(t, s) = k_scale[s] * sum_{h=0..3} w_eff[t, h] * ReLU(dot(q_fp8[t, h], k_fp8[s]))

#include "kernels/dsa/dsa.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/mma.cuh"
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

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

// -----------------------------------------------------------------------------
// 1. Indexer prepare: 160 threads (5 warps) per token (shared helper in dsa_load.cuh).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(160) void dsa_indexer_prepare_kernel(
    const __nv_bfloat16* __restrict__ q_bf16, const __nv_bfloat16* __restrict__ kw_bf16,
    const float* __restrict__ k_norm_w, const float* __restrict__ k_norm_b,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ block_table,
    DsaIndexerCache cache, std::uint8_t* __restrict__ q_fp8_out, float* __restrict__ w_eff_out) {
    pdl_wait();
    pdl_trigger();
    const int t           = static_cast<int>(blockIdx.x);
    const int warp        = (q_bf16 == nullptr) ? kIdxH : (static_cast<int>(threadIdx.x) >> 5);
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t p  = pdl_coherent(positions)[t];
    const std::int32_t lp = p >= 0 ? (p / kDsaPageTokens) : -1;
    const std::int32_t po = p >= 0 ? (p % kDsaPageTokens) : 0;
    const std::int32_t pp = (lp >= 0) ? (block_table ? pdl_coherent(block_table)[lp] : lp) : -1;

    dsa_indexer_prepare_one(
        q_bf16 ? (pdl_coherent(q_bf16) + static_cast<std::int64_t>(t) * (kIdxH * kIdxD)) : nullptr,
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
    const int t           = static_cast<int>(blockIdx.x);
    const int b           = t / T_per_seq;
    const int warp        = (q_bf16 == nullptr) ? kIdxH : (static_cast<int>(threadIdx.x) >> 5);
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t p  = pdl_coherent(positions)[t];
    const std::int32_t lp = p >= 0 ? (p / kDsaPageTokens) : -1;
    const std::int32_t po = p >= 0 ? (p % kDsaPageTokens) : 0;
    const std::int32_t pp =
        (lp >= 0) ? pdl_coherent(block_tables)[static_cast<std::int64_t>(b) * max_pages_per_seq + lp] : -1;

    dsa_indexer_prepare_one(
        q_bf16 ? (pdl_coherent(q_bf16) + static_cast<std::int64_t>(t) * (kIdxH * kIdxD)) : nullptr,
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

    dsa_indexer_prepare_one(
        q_bf16 ? (q_bf16 + static_cast<std::int64_t>(t) * (kIdxH * kIdxD)) : nullptr,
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
                const int k_sub     = ks * 32;
                const int ld_q_row  = warp_m * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ld_q_col  = k_sub + (lane >> 4) * 16;
                unsigned a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&sQ[h][ld_q_row][idx_swiz128(ld_q_row, ld_q_col)]));
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int ld_k_row = warp_n * 32 + nt * 8 + (lane & 7);
                    const int ld_k_col = k_sub + ((lane >> 3) & 1) * 16;
                    unsigned b0, b1;
                    ldmatrix_x2(b0, b1,
                                smem_addr(&keys[ld_k_row][idx_swiz128(ld_k_row, ld_k_col)]));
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

struct alignas(16) SlabRowState {
    std::uint32_t thresh;
    std::int32_t count;
    std::int32_t cutoff_max_pos;
    std::int32_t pad;
};
static_assert(sizeof(SlabRowState) == 16);

__device__ __forceinline__ int seed_page_of(int seed_lp, int seed_step, int seed_tail_page) {
    if (seed_lp < kSeedEndPages) return seed_lp;
    if (seed_lp < kSeedEndPages + kSeedMidPages) {
        return kSeedEndPages + (seed_lp - kSeedEndPages) * seed_step;
    }
    return seed_tail_page + (seed_lp - (kSeedEndPages + kSeedMidPages));
}

__device__ __forceinline__ int seed_idx_to_local_key(int seed_idx, int seed_step,
                                                     int seed_tail_page) {
    const int seed_lp = seed_idx / kDsaPageTokens;
    const int off     = seed_idx % kDsaPageTokens;
    return seed_page_of(seed_lp, seed_step, seed_tail_page) * kDsaPageTokens + off;
}

__device__ __forceinline__ bool is_seeded_mid_page(int lp, int seed_step) {
    const int d = lp - kSeedEndPages;
    return (d >= 0) && (d < kSeedMidPages * seed_step) && ((d % seed_step) == 0);
}

__device__ __forceinline__ int count_seed_valid_keys(int total_local_n, int seed_step,
                                                     int seed_tail_page) {
    if (total_local_n <= 0) return 0;
    const int p_end  = total_local_n / kDsaPageTokens;
    const int rem    = total_local_n % kDsaPageTokens;
    const int full_h = min(p_end, kSeedEndPages);
    const int part_h = (p_end < kSeedEndPages) ? rem : 0;
    int full_m = 0, part_m = 0;
    if (p_end >= kSeedEndPages) {
        const int d = p_end - kSeedEndPages;
        full_m      = min(kSeedMidPages, (d + seed_step - 1) / seed_step);
        if (d < kSeedMidPages * seed_step && (d % seed_step) == 0) part_m = rem;
    }
    int full_t = 0, part_t = 0;
    if (p_end >= seed_tail_page) {
        const int dt = p_end - seed_tail_page;
        full_t       = min(kSeedEndPages, dt);
        if (dt < kSeedEndPages) part_t = rem;
    }
    return (full_h + full_m + full_t) * kDsaPageTokens + part_h + part_m + part_t;
}

// Stratified Global Seed FP8 Tensor Core MMA Scorer: scores 32 sink pages [0..31] + 64 uniformly
// strided middle pages [32 + j * seed_step] + 32 recency pages [seed_tail_page..local_pages) =
// 128 pages (8192 keys) into L2-resident `seed_scores[sub_chunk][8192]`. Pins the true global
// score distribution even under non-uniform middle scale shifts or needle clusters!
template <bool Sharded>
__global__ __launch_bounds__(256, 2) void dsa_indexer_score_mma_seed_kernel(
    const std::uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
    DsaIndexerCache cache, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ block_table, int row_base, int sub_chunk, int pages_per_cta,
    int seed_step, int seed_tail_page, int tp_rank, float* __restrict__ seed_scores) {
    const int local_t       = static_cast<int>(blockIdx.x) * kMmaQueryTile;
    const int seed_lp_first = static_cast<int>(blockIdx.y) * pages_per_cta;
    const int rows          = min(kMmaQueryTile, sub_chunk - local_t);
    const int t0            = row_base + local_t;
    const int tid           = static_cast<int>(threadIdx.x);
    const int warp          = tid >> 5;
    const int lane          = tid & 31;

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
    const int max_n = max(query.max_n[0], query.max_n[1]);
    if (max_n <= kTopK) return;

    const int max_global_pages = (max_n + 63) / 64;
    const int max_local_pages =
        Sharded ? dsa_sharded_local_pages(max_global_pages, tp_rank) : max_global_pages;
    int seed_lp_last = min(seed_lp_first + pages_per_cta, kSeedPages);
    while (seed_lp_last > seed_lp_first &&
           seed_page_of(seed_lp_last - 1, seed_step, seed_tail_page) >= max_local_pages) {
        --seed_lp_last;
    }
    if (seed_lp_first >= seed_lp_last) return;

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
    const int first_lp = seed_page_of(seed_lp_first, seed_step, seed_tail_page);
    float scale = stage_index_page<false, Sharded>(pages[0], cache, block_table, first_lp, max_n,
                                                   tp_rank, tid);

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

#pragma unroll 1
    for (int slp = seed_lp_first; slp < seed_lp_last; ++slp) {
        cp_wait<0>();
        __syncthreads();
        const int bank         = (slp - seed_lp_first) & 1;
        const auto& keys       = pages[bank].keys;
        const float next_scale = slp + 1 < seed_lp_last
            ? stage_index_page<false, Sharded>(
                  pages[bank ^ 1], cache, block_table,
                  seed_page_of(slp + 1, seed_step, seed_tail_page), max_n, tp_rank, tid)
            : 0.0f;
        if (warp_m * 16 >= rows) {
            scale = next_scale;
            continue;
        }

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
                const int k_sub    = ks * 32;
                const int ld_q_row = warp_m * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ld_q_col = k_sub + (lane >> 4) * 16;
                unsigned a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&sQ[h][ld_q_row][idx_swiz128(ld_q_row, ld_q_col)]));
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int ld_k_row = warp_n * 32 + nt * 8 + (lane & 7);
                    const int ld_k_col = k_sub + ((lane >> 3) & 1) * 16;
                    unsigned b0, b1;
                    ldmatrix_x2(b0, b1,
                                smem_addr(&keys[ld_k_row][idx_swiz128(ld_k_row, ld_k_col)]));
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

        const int lp              = seed_page_of(slp, seed_step, seed_tail_page);
        const int abs_page        = Sharded ? (lp * 2 + tp_rank) : lp;
        const int global_key_base = abs_page * kDsaPageTokens;
        const int seed_key_base   = slp * kDsaPageTokens;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int kc0   = warp_n * 32 + nt * 8 + thr_in_g * 2;
            const int kc1   = kc0 + 1;
            const int kp0   = global_key_base + kc0;
            const int kp1   = global_key_base + kc1;
            const int skp0  = seed_key_base + kc0;
            const float ks0 = __shfl_sync(kFullWarpMask, scale, kc0 & 31);
            const float ks1 = __shfl_sync(kFullWarpMask, scale, kc1 & 31);
            if (n0 > kTopK) {
                float* dst0 = seed_scores + static_cast<std::int64_t>(local_t + qr0) * kSeedKeys + skp0;
                if (kp1 < n0) {
                    store_vec(dst0, make_float2(score[nt][0] * ks0, score[nt][1] * ks1));
                } else if (kp0 < n0) {
                    dst0[0] = score[nt][0] * ks0;
                }
            }
            if (n1 > kTopK) {
                float* dst1 = seed_scores + static_cast<std::int64_t>(local_t + qr1) * kSeedKeys + skp0;
                if (kp1 < n1) {
                    store_vec(dst1, make_float2(score[nt][2] * ks0, score[nt][3] * ks1));
                } else if (kp0 < n1) {
                    dst1[0] = score[nt][2] * ks0;
                }
            }
        }
        scale = next_scale;
    }
}

// Streaming Exact Threshold-Filtered FP8 Tensor Core MMA Scorer:
//   Computes 0-ULP identical FP8 MMA scores over [slab_local_page_begin, slab_local_page_begin +
//   slab_local_pages) with grid(q_tiles, k_blocks) for 16x L2 K reuse across up to 1024 queries!
//   Fuses exact (score desc, global_pos asc) threshold filtering directly in registers: ONLY keys
//   strictly beating each query's running 2048th cutoff are emitted into `cand_buf[q][cand_cap]`,
//   eliminating >98% of FP32 score DRAM writes & reads with ZERO approximation!
template <bool Sharded>
__global__ __launch_bounds__(256, 2) void dsa_indexer_score_mma_filtered_kernel(
    const std::uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
    DsaIndexerCache cache, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ block_table, int row_base, int chunk, int pages_per_cta,
    int slab_local_page_begin, int slab_local_pages, int seed_step, int tp_rank,
    const SlabRowState* __restrict__ row_state, DsaScorePos* __restrict__ cand_buf,
    std::int32_t* __restrict__ cand_count, int cand_cap, std::int32_t* __restrict__ overflow_count) {
    const int tid = static_cast<int>(threadIdx.x);
    if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) *overflow_count = 0;

    const int local_t          = static_cast<int>(blockIdx.x) * kMmaQueryTile;
    const int first_in_slab    = static_cast<int>(blockIdx.y) * pages_per_cta;
    const int local_page_first = slab_local_page_begin + first_in_slab;
    const int rows             = min(kMmaQueryTile, chunk - local_t);
    const int t0               = row_base + local_t;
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
    const int max_local_pages =
        Sharded ? dsa_sharded_local_pages(max_global_pages, tp_rank) : max_global_pages;
    const int local_page_last = min(local_page_first + pages_per_cta,
                                    min(slab_local_page_begin + slab_local_pages, max_local_pages));
    auto next_unseeded = [&](int p) -> int {
        while (p < local_page_last && is_seeded_mid_page(p, seed_step)) ++p;
        return p;
    };
    int cur_lp = next_unseeded(local_page_first);
    if (cur_lp >= local_page_last) return;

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
    float scale = stage_index_page<false, Sharded>(pages[0], cache, block_table, cur_lp, max_n,
                                                   tp_rank, tid);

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
    unsigned ovf_flags  = 0u;  // bit 0 = qr0 overflowed, bit 1 = qr1 overflowed

    int bank = 0;
#pragma unroll 1
    while (cur_lp < local_page_last) {
        cp_wait<0>();
        __syncthreads();
        const int nxt_lp       = next_unseeded(cur_lp + 1);
        const auto& keys       = pages[bank].keys;
        const float next_scale = nxt_lp < local_page_last
            ? stage_index_page<false, Sharded>(pages[bank ^ 1], cache, block_table, nxt_lp, max_n,
                                               tp_rank, tid)
            : 0.0f;
        if (warp_m * 16 >= rows) {
            scale  = next_scale;
            cur_lp = nxt_lp;
            bank ^= 1;
            continue;
        }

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
                const int k_sub    = ks * 32;
                const int ld_q_row = warp_m * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ld_q_col = k_sub + (lane >> 4) * 16;
                unsigned a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&sQ[h][ld_q_row][idx_swiz128(ld_q_row, ld_q_col)]));
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int ld_k_row = warp_n * 32 + nt * 8 + (lane & 7);
                    const int ld_k_col = k_sub + ((lane >> 3) & 1) * 16;
                    unsigned b0, b1;
                    ldmatrix_x2(b0, b1,
                                smem_addr(&keys[ld_k_row][idx_swiz128(ld_k_row, ld_k_col)]));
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

        // Load immutable per-slab cutoffs in the epilogue (L1-cached 1 KiB) to avoid holding
        // 6 extra live registers across the FP8 MMA inner loop (0 bytes spill!).
        // Note: unfilled rows (count < kTopK) carry {thresh=0u, cutoff_max_pos=0x7FFFFFFF},
        // which accepts every valid key automatically (k > 0u || (k == 0u && kp < 0x7FFFFFFF)).
        const unsigned th0        = (n0 > kTopK) ? __ldg(&row_state[local_t + qr0].thresh) : 0xFFFFFFFFu;
        const int mp0             = (n0 > kTopK) ? __ldg(&row_state[local_t + qr0].cutoff_max_pos) : -1;
        const unsigned th1        = (n1 > kTopK) ? __ldg(&row_state[local_t + qr1].thresh) : 0xFFFFFFFFu;
        const int mp1             = (n1 > kTopK) ? __ldg(&row_state[local_t + qr1].cutoff_max_pos) : -1;
        const int abs_page        = Sharded ? (cur_lp * 2 + tp_rank) : cur_lp;
        const int global_key_base = abs_page * kDsaPageTokens;
        unsigned mask0            = 0u;
        unsigned mask1            = 0u;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int kc0   = warp_n * 32 + nt * 8 + thr_in_g * 2;
            const int kc1   = kc0 + 1;
            const int kp0   = global_key_base + kc0;
            const int kp1   = global_key_base + kc1;
            const float ks0 = __shfl_sync(kFullWarpMask, scale, kc0 & 31);
            const float ks1 = __shfl_sync(kFullWarpMask, scale, kc1 & 31);
            score[nt][0] *= ks0;
            score[nt][1] *= ks1;
            score[nt][2] *= ks0;
            score[nt][3] *= ks1;
            if (n0 > kTopK && (ovf_flags & 1u) == 0u) {
                if (kp0 < n0) {
                    const unsigned k0 = float_to_sortable_u32(score[nt][0]);
                    if (k0 > th0 || (k0 == th0 && kp0 < mp0)) mask0 |= (1u << (2 * nt));
                }
                if (kp1 < n0) {
                    const unsigned k1 = float_to_sortable_u32(score[nt][1]);
                    if (k1 > th0 || (k1 == th0 && kp1 < mp0)) mask0 |= (1u << (2 * nt + 1));
                }
            }
            if (n1 > kTopK && (ovf_flags & 2u) == 0u) {
                if (kp0 < n1) {
                    const unsigned k0 = float_to_sortable_u32(score[nt][2]);
                    if (k0 > th1 || (k0 == th1 && kp0 < mp1)) mask1 |= (1u << (2 * nt));
                }
                if (kp1 < n1) {
                    const unsigned k1 = float_to_sortable_u32(score[nt][3]);
                    if (k1 > th1 || (k1 == th1 && kp1 < mp1)) mask1 |= (1u << (2 * nt + 1));
                }
            }
        }

        // Emit survivors for qr0 (zero global traffic whenever all 8 queries in warp have 0 hits!).
        {
            const int cnt0 = __popc(mask0);
            int p0         = cnt0;
            const int s1   = __shfl_up_sync(kFullWarpMask, p0, 1, 4);
            if (thr_in_g >= 1) p0 += s1;
            const int s2   = __shfl_up_sync(kFullWarpMask, p0, 2, 4);
            if (thr_in_g >= 2) p0 += s2;
            const int grp_tot0 = __shfl_sync(kFullWarpMask, p0, 3, 4);
            if (__any_sync(kFullWarpMask, grp_tot0 > 0)) {
                int base_dst = 0;
                if (grp_tot0 > 0 && thr_in_g == 3) {
                    base_dst = atomicAdd(&cand_count[local_t + qr0], grp_tot0);
                }
                base_dst = __shfl_sync(kFullWarpMask, base_dst, 3, 4);
                if (grp_tot0 > 0) {
                    if (base_dst + grp_tot0 > cand_cap) ovf_flags |= 1u;
                    if (mask0 && base_dst < cand_cap) {
                        int dst = base_dst + (p0 - cnt0);
                        DsaScorePos* row_cand =
                            cand_buf + static_cast<std::int64_t>(local_t + qr0) * cand_cap;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int kp0 = global_key_base + warp_n * 32 + nt * 8 + thr_in_g * 2;
                            if (mask0 & (1u << (2 * nt))) {
                                if (dst < cand_cap) row_cand[dst] = DsaScorePos{score[nt][0], kp0};
                                ++dst;
                            }
                            if (mask0 & (1u << (2 * nt + 1))) {
                                if (dst < cand_cap) row_cand[dst] = DsaScorePos{score[nt][1], kp0 + 1};
                                ++dst;
                            }
                        }
                    }
                }
            }
        }

        // Emit survivors for qr1.
        {
            const int cnt1 = __popc(mask1);
            int p1         = cnt1;
            const int s1   = __shfl_up_sync(kFullWarpMask, p1, 1, 4);
            if (thr_in_g >= 1) p1 += s1;
            const int s2   = __shfl_up_sync(kFullWarpMask, p1, 2, 4);
            if (thr_in_g >= 2) p1 += s2;
            const int grp_tot1 = __shfl_sync(kFullWarpMask, p1, 3, 4);
            if (__any_sync(kFullWarpMask, grp_tot1 > 0)) {
                int base_dst = 0;
                if (grp_tot1 > 0 && thr_in_g == 3) {
                    base_dst = atomicAdd(&cand_count[local_t + qr1], grp_tot1);
                }
                base_dst = __shfl_sync(kFullWarpMask, base_dst, 3, 4);
                if (grp_tot1 > 0) {
                    if (base_dst + grp_tot1 > cand_cap) ovf_flags |= 2u;
                    if (mask1 && base_dst < cand_cap) {
                        int dst = base_dst + (p1 - cnt1);
                        DsaScorePos* row_cand =
                            cand_buf + static_cast<std::int64_t>(local_t + qr1) * cand_cap;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int kp0 = global_key_base + warp_n * 32 + nt * 8 + thr_in_g * 2;
                            if (mask1 & (1u << (2 * nt))) {
                                if (dst < cand_cap) row_cand[dst] = DsaScorePos{score[nt][2], kp0};
                                ++dst;
                            }
                            if (mask1 & (1u << (2 * nt + 1))) {
                                if (dst < cand_cap) row_cand[dst] = DsaScorePos{score[nt][3], kp0 + 1};
                                ++dst;
                            }
                        }
                    }
                }
            }
        }

        scale  = next_scale;
        cur_lp = nxt_lp;
        bank ^= 1;
    }
}

// Multi-Query Single-K-Load Head-Packed FP8 MMA Scorer (B == 1, 5 <= chunk <= 16, e.g. T=16 @ 215K):
//   Holds all `chunk <= 16` queries in 8.25 KiB padded SMEM and loads each 32-key half-page `sK`
//   STRICTLY ONCE from DRAM across all 16 queries (48 CTAs = 1 CTA/SM -> 4x fewer K reads!).
//   Uses exact same `m16n8k32` + h=0..3 FMA order (0-ULP bit-exact with T=1!).
template <bool Sharded>
__global__ __launch_bounds__(128, 2) void dsa_indexer_headpacked_mma_multiq_kernel(
    const std::uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
    DsaIndexerCache cache, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ block_table, int row_base, int chunk, int S, int tp_rank,
    float* __restrict__ scores_out, int score_stride) {
    pdl_wait();
    pdl_trigger();

    const int shard    = static_cast<int>(blockIdx.x);
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;   // 0..3 (8 keys/warp = 32 keys/half-page)
    const int lane     = tid & 31;
    const int group_id = lane >> 2;  // 0..7
    const int thr_in_g = lane & 3;   // 0..3

    __shared__ alignas(16) std::uint8_t sK[2][32][kIdxD];
    __shared__ alignas(16) std::uint8_t sQ[16][kIdxH][kIdxD + 16];  // 36 words -> 0 bank conflicts!
    __shared__ float sW[16][kIdxH];
    __shared__ int sN[16];
    __shared__ int sMaxN;
    __shared__ int sMaxLocalN;

    const std::int32_t* pos_ptr = pdl_coherent(positions);
    const std::uint8_t* q_in    = pdl_coherent(q_fp8);
    const float* w_in           = pdl_coherent(w_eff);

    if (tid == 0) {
        int mn  = 0;
        int mln = 0;
        for (int r = 0; r < 16; ++r) {
            const int n = (r < chunk) ? (pos_ptr[row_base + r] + 1) : 0;
            sN[r]       = n;
            if (n > kTopK) {
                mn  = max(mn, n);
                mln = max(mln, local_key_count<Sharded>(n, tp_rank));
            }
        }
        sMaxN      = mn;
        sMaxLocalN = mln;
    }
    if (tid < chunk * kIdxH) {
        const int r = tid >> 2;
        const int h = tid & 3;
        sW[r][h]    = w_in[static_cast<std::int64_t>(row_base + r) * kIdxH + h];
    }
    for (int i = tid; i < chunk * kIdxH * 32; i += 128) {
        const int r  = i >> 7;
        const int h  = (i >> 5) & 3;
        const int c4 = (i & 31) * 4;
        *reinterpret_cast<unsigned*>(&sQ[r][h][c4]) = load_vec<unsigned>(
            q_in + (static_cast<std::int64_t>(row_base + r) * kIdxH + h) * kIdxD + c4);
    }
    __syncthreads();

    const int max_n       = sMaxN;
    const int max_local_n = sMaxLocalN;
    if (max_n <= kTopK) return;

    const int total_hp = (score_stride + 31) >> 5;
    const int g0       = static_cast<int>((static_cast<std::int64_t>(shard) * total_hp) / S);
    const int g1       = static_cast<int>((static_cast<std::int64_t>(shard + 1) * total_hp) / S);
    const int hp_end   = min(g1, (max_local_n + 31) >> 5);
    if (g0 >= hp_end) return;

    const std::int32_t* bt_in = block_table ? pdl_coherent(block_table) : nullptr;
    cache.k_fp8               = pdl_coherent(cache.k_fp8);
    cache.k_scale             = pdl_coherent(cache.k_scale);
    const bool aligned =
        (reinterpret_cast<std::uintptr_t>(scores_out) & (alignof(float2) - 1)) == 0 &&
        (score_stride & 1) == 0;
    const int num_groups = (chunk + 3) >> 2;
    const bool is_writer = ((group_id & 2) == 0);
    const int rel_r      = (group_id >> 2) + ((group_id & 1) << 1);
    const int h0_lane    = (group_id & 4) * 4 + thr_in_g;
    const bool use_hi    = (group_id & 1) != 0;

    auto lookup_pp = [&](int hp) -> int {
        const int lp = hp >> 1;
        const int ap = Sharded ? (lp * 2 + tp_rank) : lp;
        return bt_in ? bt_in[ap] : ap;
    };
    auto stage_hp = [&](int bank, int hp) -> float {
        const int lp            = hp >> 1;
        const int half          = hp & 1;
        const int ap            = Sharded ? (lp * 2 + tp_rank) : lp;
        const int pp            = lookup_pp(hp);
        const std::int64_t slot = static_cast<std::int64_t>(pp) * kDsaPageTokens + half * 32;
        const int rem           = max_n - (ap * kDsaPageTokens + half * 32);
#pragma unroll
        for (int i = tid; i < 32 * 8; i += 128) {
            const int kr = i >> 3;
            const int kc = (i & 7) * 16;
            cp_async_zfill<16, Cache::cg>(&sK[bank][kr][idx_swiz128(kr, kc)],
                                          cache.k_fp8 + (slot + kr) * kIdxD + kc,
                                          kr < rem ? 16 : 0);
        }
        cp_commit();
        const int k_lane = warp * 8 + lane;
        return (lane < 8 && k_lane < rem) ? cache.k_scale[slot + k_lane] : 0.0f;
    };

    float cur_ks = stage_hp(0, g0);
#pragma unroll 1
    for (int hp = g0; hp < hp_end; ++hp) {
        cp_wait<0>();
        __syncthreads();
        const int bank      = (hp - g0) & 1;
        const float next_ks = (hp + 1 < hp_end) ? stage_hp(bank ^ 1, hp + 1) : 0.0f;

        const int lp       = hp >> 1;
        const int half     = hp & 1;
        const int abs_page = Sharded ? (lp * 2 + tp_rank) : lp;
        const int lk0      = hp * 32 + warp * 8 + thr_in_g * 2;
        const int gk0      = abs_page * kDsaPageTokens + half * 32 + warp * 8 + thr_in_g * 2;
        const int gk1      = gk0 + 1;
        const float ks0    = __shfl_sync(kFullWarpMask, cur_ks, thr_in_g * 2);
        const float ks1    = __shfl_sync(kFullWarpMask, cur_ks, thr_in_g * 2 + 1);
        const int ld_k_row = warp * 8 + (lane & 7);

        // Preload K fragments ONCE in registers for all 4 query groups (16 queries)!
        unsigned kb0[4], kb1[4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ld_k_col = ks * 32 + ((lane >> 3) & 1) * 16;
            ldmatrix_x2(kb0[ks], kb1[ks],
                        smem_addr(&sK[bank][ld_k_row][idx_swiz128(ld_k_row, ld_k_col)]));
        }

        for (int g = 0; g < num_groups; ++g) {
            const int r_lo   = g * 4 + (group_id >> 2);
            const int r_hi   = r_lo + 2;
            const int h_lane = group_id & 3;
            const bool v_lo  = (r_lo < chunk) && (sN[r_lo] > kTopK);
            const bool v_hi  = (r_hi < chunk) && (sN[r_hi] > kTopK);

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c0      = ks * 32 + thr_in_g * 4;
                const int c1      = c0 + 16;
                const unsigned a0 = v_lo ? *reinterpret_cast<const unsigned*>(&sQ[r_lo][h_lane][c0]) : 0u;
                const unsigned a1 = v_hi ? *reinterpret_cast<const unsigned*>(&sQ[r_hi][h_lane][c0]) : 0u;
                const unsigned a2 = v_lo ? *reinterpret_cast<const unsigned*>(&sQ[r_lo][h_lane][c1]) : 0u;
                const unsigned a3 = v_hi ? *reinterpret_cast<const unsigned*>(&sQ[r_hi][h_lane][c1]) : 0u;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(kb0[ks]), "r"(kb1[ks]));
            }

            const int my_r       = g * 4 + rel_r;
            const int my_n       = (is_writer && my_r < chunk) ? sN[my_r] : 0;
            const bool my_active = is_writer && (my_n > kTopK);
            float sc0 = 0.0f, sc1 = 0.0f;
#pragma unroll
            for (int h = 0; h < kIdxH; ++h) {
                const int src   = h0_lane + h * 4;
                const float lo0 = __shfl_sync(kFullWarpMask, d0, src);
                const float lo1 = __shfl_sync(kFullWarpMask, d1, src);
                const float hi0 = __shfl_sync(kFullWarpMask, d2, src);
                const float hi1 = __shfl_sync(kFullWarpMask, d3, src);
                const float dh0 = use_hi ? hi0 : lo0;
                const float dh1 = use_hi ? hi1 : lo1;
                if (my_active) {
                    const float wh = sW[my_r][h];
                    if (dh0 > 0.0f) sc0 = fmaf(wh, dh0, sc0);
                    if (dh1 > 0.0f) sc1 = fmaf(wh, dh1, sc1);
                }
            }
            if (my_active) {
                float* dst = scores_out + static_cast<std::int64_t>(my_r) * score_stride + lk0;
                if (gk1 < my_n) {
                    store_score_pair(dst, sc0 * ks0, sc1 * ks1, aligned);
                } else if (gk0 < my_n) {
                    dst[0] = sc0 * ks0;
                }
            }
        }
        cur_ks = next_ks;
    }
}

// -----------------------------------------------------------------------------
// 2C. Persistent Head-Packed FP8 Tensor Core MMA Scorer (+ Optional Fused 12-bit Histogram):
//     Packs (query r in 0..3, head h in 0..3) -> m = r*4 + h (16 MMA rows = 100% m16n8k32!).
//     Holds all 128 bytes of Q permanently in registers `a_reg[4][4]` (0 Q SMEM, 0 Q reloads!),
//     double-buffers 32-key half-pages in 8 KiB sK[2][32][128] via cp.async + ldmatrix_x2,
//     groups B > 1 sequences sharing physical prefix pages to load k_fp8 ONCE, and when
//     FusedHist == true accumulates the exact 12-bit high histogram in 32 KiB packed SMEM
//     (40 KiB static SMEM -> 2 CTAs/SM!), deleting par_phase1 & its full scores DRAM re-read!
// -----------------------------------------------------------------------------
__device__ __forceinline__ void dsa_stride_shard_range(
    int stride, int local_n, int shard, int S, int& begin, int& end) {
    const int groups = (stride + 31) >> 5;
    const int g0     = static_cast<int>((static_cast<std::int64_t>(shard) * groups) / S);
    const int g1     = static_cast<int>((static_cast<std::int64_t>(shard + 1) * groups) / S);
    begin            = min(g0 << 5, local_n);
    end              = min(g1 << 5, local_n);
}

template <bool Streaming, bool Sharded, bool FusedHist>
__global__ __launch_bounds__(128, 2) void dsa_indexer_headpacked_mma_kernel(
    const std::uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
    DsaIndexerCache cache, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ block_tables, int max_pages_per_seq,
    int T_per_seq, int row_base, int chunk, int S, int tp_rank,
    float* __restrict__ scores_out, int score_stride,
    std::int32_t* __restrict__ high_partials, std::int32_t* __restrict__ counts_out) {
    pdl_wait();
    pdl_trigger();

    // Grid is (m_tiles, S) so all query tiles sharing a K-shard launch together and reuse K in L2.
    const int local_t0  = static_cast<int>(blockIdx.x) * 4;
    const int shard     = static_cast<int>(blockIdx.y);
    const int tile_rows = min(4, chunk - local_t0);
    if (tile_rows <= 0) return;

    const int t0       = row_base + local_t0;
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;   // 0..3 (8 keys/warp = 32 keys/half-page)
    const int lane     = tid & 31;
    const int group_id = lane >> 2;  // 0..7
    const int thr_in_g = lane & 3;   // 0..3

    const std::int32_t* pos_ptr = pdl_coherent(positions);
    int n_arr[4]                = {0, 0, 0, 0};
    int local_n_arr[4]          = {0, 0, 0, 0};
    int seq_arr[4]              = {0, 0, 0, 0};
    int max_local_n             = 0;
    bool any_sparse             = false;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < tile_rows) {
            const int n = pos_ptr[t0 + r] + 1;
            n_arr[r]    = n;
            seq_arr[r]  = (t0 + r) / T_per_seq;
            if (n > kTopK) {
                any_sparse     = true;
                local_n_arr[r] = local_key_count<Sharded>(n, tp_rank);
                max_local_n    = max(max_local_n, local_n_arr[r]);
            }
            if constexpr (FusedHist && !Sharded) {
                if (shard == 0 && tid == 0 && counts_out != nullptr) {
                    counts_out[t0 + r] = min(max(n, 0), kTopK);
                }
            }
        }
    }
    if (!any_sparse) return;

    __shared__ alignas(16) std::uint8_t sK[2][32][kIdxD];
    __shared__ std::uint32_t s_hist[FusedHist ? 4 : 1][FusedHist ? (kRadixHighBins / 2) : 1];
    if constexpr (FusedHist) {
#pragma unroll 4
        for (int i = tid; i < 4 * (kRadixHighBins / 2); i += 128) {
            (&s_hist[0][0])[i] = 0u;
        }
        __syncthreads();
    }

    const int total_hp = (score_stride + 31) >> 5;
    const int g0       = static_cast<int>((static_cast<std::int64_t>(shard) * total_hp) / S);
    const int g1       = static_cast<int>((static_cast<std::int64_t>(shard + 1) * total_hp) / S);
    const int max_hp   = (max_local_n + 31) >> 5;
    const int hp_end   = min(g1, max_hp);

    // Preload Q_fp8[16, 128] permanently in registers a_reg[4][4] (zero SMEM Q traffic in loop!).
    const std::uint8_t* q_in = pdl_coherent(q_fp8);
    const float* w_in        = pdl_coherent(w_eff);
    const int r_lo           = group_id >> 2;  // 0 or 1
    const int r_hi           = r_lo + 2;       // 2 or 3
    const int h_lane         = group_id & 3;   // 0..3
    const bool valid_lo      = (r_lo < tile_rows) && (n_arr[r_lo] > kTopK);
    const bool valid_hi      = (r_hi < tile_rows) && (n_arr[r_hi] > kTopK);
    const std::uint8_t* qp_lo =
        valid_lo ? (q_in + (static_cast<std::int64_t>(t0 + r_lo) * kIdxH + h_lane) * kIdxD) : nullptr;
    const std::uint8_t* qp_hi =
        valid_hi ? (q_in + (static_cast<std::int64_t>(t0 + r_hi) * kIdxH + h_lane) * kIdxD) : nullptr;

    unsigned a_reg[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int c0   = ks * 32 + thr_in_g * 4;
        const int c1   = c0 + 16;
        a_reg[ks][0]   = valid_lo ? load_vec<unsigned>(qp_lo + c0) : 0u;
        a_reg[ks][1]   = valid_hi ? load_vec<unsigned>(qp_hi + c0) : 0u;
        a_reg[ks][2]   = valid_lo ? load_vec<unsigned>(qp_lo + c1) : 0u;
        a_reg[ks][3]   = valid_hi ? load_vec<unsigned>(qp_hi + c1) : 0u;
    }

    // Assign 4 writer lanes per query (group_id 0->r0, 4->r1, 1->r2, 5->r3) = 16 writers/warp.
    const bool is_writer = ((group_id & 2) == 0);
    const int my_r       = (group_id >> 2) + ((group_id & 1) << 1);
    const bool my_active = is_writer && (my_r < tile_rows) && (n_arr[my_r] > kTopK);
    const int my_n       = my_active ? n_arr[my_r] : 0;
    const int my_local_n = my_active ? local_n_arr[my_r] : 0;
    float my_w[4]        = {0.0f, 0.0f, 0.0f, 0.0f};
    if (my_active) {
        const float* wp = w_in + static_cast<std::int64_t>(t0 + my_r) * kIdxH;
        my_w[0]         = wp[0];
        my_w[1]         = wp[1];
        my_w[2]         = wp[2];
        my_w[3]         = wp[3];
    }

    const std::int32_t* bt_in = block_tables ? pdl_coherent(block_tables) : nullptr;
    cache.k_fp8               = pdl_coherent(cache.k_fp8);
    cache.k_scale             = pdl_coherent(cache.k_scale);
    const bool aligned =
        (reinterpret_cast<std::uintptr_t>(scores_out) & (alignof(float2) - 1)) == 0 &&
        (score_stride & 1) == 0;
    const bool single_seq_tile = (bt_in == nullptr) || (seq_arr[0] == seq_arr[tile_rows - 1]);
    const int h0_lane          = (group_id & 4) * 4 + thr_in_g;
    const bool use_hi          = (group_id & 1) != 0;
    int my_plateau             = 0;

    auto stage_hp = [&](int bank, int pp, int abs_page, int half, int grp_max_n) -> float {
        const std::int64_t slot = static_cast<std::int64_t>(pp) * kDsaPageTokens + half * 32;
        const int key_base      = abs_page * kDsaPageTokens + half * 32;
        const int rem           = grp_max_n - key_base;
#pragma unroll
        for (int i = tid; i < 32 * 8; i += 128) {
            const int kr = i >> 3;
            const int kc = (i & 7) * 16;
            cp_async_zfill<16, Cache::cg>(&sK[bank][kr][idx_swiz128(kr, kc)],
                                          cache.k_fp8 + (slot + kr) * kIdxD + kc,
                                          kr < rem ? 16 : 0);
        }
        cp_commit();
        const int k_lane = warp * 8 + lane;
        if (lane >= 8 || k_lane >= rem) return 0.0f;
        return (gridDim.x > 1u) ? cache.k_scale[slot + k_lane]
                                : load_scale_k<Streaming>(&cache.k_scale[slot + k_lane]);
    };

    auto score_and_store_hp = [&](int bank, int hp, int abs_page, int half, float cur_ks,
                                  unsigned grp_mask) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int ld_k_row = warp * 8 + (lane & 7);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ld_k_col = ks * 32 + ((lane >> 3) & 1) * 16;
            unsigned b0, b1;
            ldmatrix_x2(b0, b1,
                        smem_addr(&sK[bank][ld_k_row][idx_swiz128(ld_k_row, ld_k_col)]));
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a_reg[ks][0]), "r"(a_reg[ks][1]), "r"(a_reg[ks][2]), "r"(a_reg[ks][3]),
                  "r"(b0), "r"(b1));
        }

        // Strict deterministic h = 0..3 FMA order (0-ULP consistent across T = 1..32!).
        float sc0 = 0.0f, sc1 = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxH; ++h) {
            const int src   = h0_lane + h * 4;
            const float lo0 = __shfl_sync(kFullWarpMask, d0, src);
            const float lo1 = __shfl_sync(kFullWarpMask, d1, src);
            const float hi0 = __shfl_sync(kFullWarpMask, d2, src);
            const float hi1 = __shfl_sync(kFullWarpMask, d3, src);
            const float dh0 = use_hi ? hi0 : lo0;
            const float dh1 = use_hi ? hi1 : lo1;
            if (is_writer) {
                if (dh0 > 0.0f) sc0 = fmaf(my_w[h], dh0, sc0);
                if (dh1 > 0.0f) sc1 = fmaf(my_w[h], dh1, sc1);
            }
        }

        const float ks0 = __shfl_sync(kFullWarpMask, cur_ks, thr_in_g * 2);
        const float ks1 = __shfl_sync(kFullWarpMask, cur_ks, thr_in_g * 2 + 1);
        if (my_active && (grp_mask & (1u << my_r))) {
            const int lk0  = hp * 32 + warp * 8 + thr_in_g * 2;
            const int gk0  = abs_page * kDsaPageTokens + half * 32 + warp * 8 + thr_in_g * 2;
            const int gk1  = gk0 + 1;
            const float v0 = sc0 * ks0;
            const float v1 = sc1 * ks1;
            float* dst =
                scores_out + static_cast<std::int64_t>(local_t0 + my_r) * score_stride + lk0;
            if (gk1 < my_n) {
                store_score_pair(dst, v0, v1, aligned);
                if constexpr (FusedHist) {
                    if (my_local_n > kTopK) {
                        const int b0 = static_cast<int>(float_to_sortable_u32(v0) >> 20);
                        const int b1 = static_cast<int>(float_to_sortable_u32(v1) >> 20);
                        if (b0 == 0x800) ++my_plateau;
                        else atomicAdd(&s_hist[my_r][b0 >> 1], (b0 & 1) ? 0x10000u : 1u);
                        if (b1 == 0x800) ++my_plateau;
                        else atomicAdd(&s_hist[my_r][b1 >> 1], (b1 & 1) ? 0x10000u : 1u);
                    }
                }
            } else if (gk0 < my_n) {
                dst[0] = v0;
                if constexpr (FusedHist) {
                    if (my_local_n > kTopK) {
                        const int b0 = static_cast<int>(float_to_sortable_u32(v0) >> 20);
                        if (b0 == 0x800) ++my_plateau;
                        else atomicAdd(&s_hist[my_r][b0 >> 1], (b0 & 1) ? 0x10000u : 1u);
                    }
                }
            }
        }
    };

    if (single_seq_tile && g0 < hp_end) {
        // Fast double-buffered cp.async pipeline (100% of B == 1 + same-seq B > 1 tiles).
        const int seq0    = seq_arr[0];
        int max_n_tile    = 0;
        unsigned all_mask = 0u;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < tile_rows && n_arr[r] > kTopK) {
                max_n_tile = max(max_n_tile, n_arr[r]);
                all_mask |= (1u << r);
            }
        }
        auto lookup_pp = [&](int hp) -> int {
            const int lp = hp >> 1;
            const int ap = Sharded ? (lp * 2 + tp_rank) : lp;
            return bt_in ? bt_in[static_cast<std::int64_t>(seq0) * max_pages_per_seq + ap] : ap;
        };

        const int lp0  = g0 >> 1;
        const int ap0  = Sharded ? (lp0 * 2 + tp_rank) : lp0;
        float cur_ks   = stage_hp(0, lookup_pp(g0), ap0, g0 & 1, max_n_tile);

#pragma unroll 1
        for (int hp = g0; hp < hp_end; ++hp) {
            cp_wait<0>();
            __syncthreads();
            const int bank = (hp - g0) & 1;
            float next_ks  = 0.0f;
            if (hp + 1 < hp_end) {
                const int nhp = hp + 1;
                const int nlp = nhp >> 1;
                const int nap = Sharded ? (nlp * 2 + tp_rank) : nlp;
                next_ks       = stage_hp(bank ^ 1, lookup_pp(nhp), nap, nhp & 1, max_n_tile);
            }
            const int lp = hp >> 1;
            const int ap = Sharded ? (lp * 2 + tp_rank) : lp;
            score_and_store_hp(bank, hp, ap, hp & 1, cur_ks, all_mask);
            cur_ks = next_ks;
        }
    } else if (g0 < hp_end) {
        // Multi-sequence tile (B > 1): group sequences sharing a physical prefix page so k_fp8
        // is loaded ONCE across all sequences sharing that prefix!
        int bank = 0;
#pragma unroll 1
        for (int hp = g0; hp < hp_end; ++hp) {
            const int lp     = hp >> 1;
            const int half   = hp & 1;
            const int ap     = Sharded ? (lp * 2 + tp_rank) : lp;
            const int k_base = ap * kDsaPageTokens + half * 32;

            int pp_arr[4] = {-1, -1, -1, -1};
            unsigned rem  = 0u;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < tile_rows && n_arr[r] > kTopK && k_base < n_arr[r]) {
                    pp_arr[r] = bt_in[static_cast<std::int64_t>(seq_arr[r]) * max_pages_per_seq + ap];
                    rem |= (1u << r);
                }
            }
            while (rem) {
                const int lead    = __ffs(rem) - 1;
                const int pp      = pp_arr[lead];
                unsigned grp_mask = 0u;
                int grp_max_n     = 0;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if ((rem & (1u << r)) && pp_arr[r] == pp) {
                        grp_mask |= (1u << r);
                        grp_max_n = max(grp_max_n, n_arr[r]);
                    }
                }
                rem &= ~grp_mask;
                const float cur_ks = stage_hp(bank, pp, ap, half, grp_max_n);
                cp_wait<0>();
                __syncthreads();
                score_and_store_hp(bank, hp, ap, half, cur_ks, grp_mask);
                bank ^= 1;
            }
        }
    }

    if constexpr (FusedHist) {
        if (my_active && my_plateau > 0) {
            // 0x800 is even -> low 16 bits of s_hist[my_r][0x800 >> 1].
            atomicAdd(&s_hist[my_r][0x800 >> 1], static_cast<std::uint32_t>(my_plateau));
        }
        __syncthreads();
        for (int r = 0; r < tile_rows; ++r) {
            if (n_arr[r] <= kTopK || local_n_arr[r] <= kTopK) continue;
            std::int32_t* out = high_partials +
                                (static_cast<std::int64_t>(local_t0 + r) * S + shard) * kRadixHighBins;
#pragma unroll 4
            for (int idx = tid; idx < kRadixHighBins / 2; idx += 128) {
                const std::uint32_t packed = s_hist[r][idx];
                out[idx * 2 + 0]           = static_cast<std::int32_t>(packed & 0xFFFFu);
                out[idx * 2 + 1]           = static_cast<std::int32_t>(packed >> 16);
            }
        }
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
    int eq_max_pos[kRadixWarps];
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
    DsaScorePos* out_pairs, std::int32_t* out_ids, std::uint32_t* out_thresh_u32, int tid,
    std::int32_t* out_cutoff_max_pos = nullptr) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int N    = na + nb;
    if (N <= kTopK) {
        for (int i = tid; i < N; i += kRadixThreads) {
            const DsaScorePos it = (i < na) ? a[i] : b[i - na];
            if (out_pairs) out_pairs[i] = it;
            if (out_ids) out_ids[i] = it.pos;
        }
        if (tid == 0) {
            if (out_thresh_u32 != nullptr) *out_thresh_u32 = 0u;
            if (out_cutoff_max_pos != nullptr) *out_cutoff_max_pos = 0x7FFFFFFF;
        }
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
    int w_eq_max_pos  = -1;
    for (int i = w_begin + lane; i < w_end; i += 32) {
        const DsaScorePos it = (i < na) ? a[i] : b[i - na];
        const unsigned k     = float_to_sortable_u32(it.score);
        w_gt += (k > score_prefix);
        const bool hit_eq = (k == score_prefix && static_cast<unsigned>(it.pos) <= pos_cutoff);
        w_eq += hit_eq;
        if (hit_eq) w_eq_max_pos = max(w_eq_max_pos, it.pos);
    }
    w_gt         = __reduce_add_sync(kFullWarpMask, w_gt);
    w_eq         = __reduce_add_sync(kFullWarpMask, w_eq);
    w_eq_max_pos = __reduce_max_sync(kFullWarpMask, w_eq_max_pos);
    if (lane == 0) {
        ms.sizes[warp]      = make_int2(w_gt, w_eq);
        ms.eq_max_pos[warp] = w_eq_max_pos;
    }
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
    if (tid == 0) {
        if (out_thresh_u32 != nullptr) *out_thresh_u32 = score_prefix;
        if (out_cutoff_max_pos != nullptr) {
            int g_max = -1;
#pragma unroll
            for (int w = 0; w < kRadixWarps; ++w) g_max = max(g_max, ms.eq_max_pos[w]);
            *out_cutoff_max_pos = g_max;
        }
    }
}

__global__ __launch_bounds__(kRadixThreads, 2) void dsa_indexer_merge_topk_pairs_kernel(
    const DsaScorePos* __restrict__ even_pairs, const DsaScorePos* __restrict__ odd_pairs,
    const std::int32_t* __restrict__ positions, std::int32_t* __restrict__ selected_out,
    std::int32_t* __restrict__ counts_out) {
    pdl_wait();
    pdl_trigger();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int n   = pdl_coherent(positions)[t] + 1;
    if (tid == 0) counts_out[t] = min(max(n, 0), kTopK);
    if (n <= kTopK) return;

    const int even_n = min(dsa_sharded_local_keys(n, 0), kTopK);
    const int odd_n  = min(dsa_sharded_local_keys(n, 1), kTopK);
    const DsaScorePos* even_row = pdl_coherent(even_pairs) + static_cast<std::int64_t>(t) * kTopK;
    const DsaScorePos* odd_row  = pdl_coherent(odd_pairs) + static_cast<std::int64_t>(t) * kTopK;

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
// 3B. Streaming Exact Seed Top-K, Compact Survivor Merge, and GPU-Predicated
//     Exact Overflow Fallback (zero score materialization on filtered slabs!).
// -----------------------------------------------------------------------------
constexpr int kSeedMaskWords = kSeedKeys / 32;  // 256

struct SeedRadixShared {
    RadixScratch radix;
    unsigned above[kSeedMaskWords];
    unsigned equal[kSeedMaskWords];
    int position[kTopK];
};
static_assert(sizeof(SeedRadixShared) <= 40 * 1024);

// Scatter 2048 winning seed indices from 256-word bitmaps into s.hist[0..2047].
__device__ __forceinline__ void seed_scatter_masks_to_hist(
    RadixScratch& s, const unsigned* above, const unsigned* equal, int groups, int rank, int tid) {
    static_assert(kSeedMaskWords == kRadixThreads);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __syncthreads();
    const int b         = radix_slot(tid);
    const unsigned gt_b = (tid < groups) ? above[b] : 0u;
    const unsigned eq_b = (tid < groups) ? equal[b] : 0u;
    const int count     = __popc(gt_b) + kTopK * __popc(eq_b);
    const int through   = radix_scan(count, lane);
    if (lane == 31) s.totals[warp] = through;
    __syncthreads();
    const int prior       = __reduce_add_sync(kFullWarpMask, lane < warp ? s.totals[lane] : 0);
    const unsigned before = prior + through - count;
    int gt                = before % kTopK;
    int eq                = kTopK - rank + before / kTopK;
    const int pos         = tid * 32;
    for (unsigned bits = gt_b; bits; bits &= bits - 1) {
        s.hist[gt++] = pos + __ffs(bits) - 1;
    }
    for (unsigned bits = eq_b; bits && eq < kTopK; bits &= bits - 1) {
        s.hist[eq++] = pos + __ffs(bits) - 1;
    }
    __syncthreads();
}

// Run exact bitmap radix top-2048 on row[0..seed_n-1] (seed_n in (2048, 8192]).
// Writes 2048 winning seed indices into s.hist[0..2047] and returns the exact 32-bit cutoff prefix.
__device__ __forceinline__ unsigned seed_radix_extract_from_hist(
    const float* row, int seed_n, SeedRadixShared& a, int tid) {
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const unsigned lower = (1u << lane) - 1u;

    const int3 high    = radix_choose<kRadixHighBins, kRadixThreads>(a.radix, kTopK, tid);
    unsigned prefix    = static_cast<unsigned>(high.x) << 20;
    int rank           = high.y;
    const bool compact = high.z <= kTopK;
    const int groups   = (seed_n + 31) >> 5;
    const int begin    = min(((warp * groups) / kRadixWarps) * 32, seed_n);
    const int end      = min((((warp + 1) * groups) / kRadixWarps) * 32, seed_n);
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
        const bool valid     = (i < end);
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
                const int limit = compact ? high.z : seed_n;
                for (int base = warp * 32; base < limit; base += kRadixThreads) {
                    const int i = base + lane;
                    int digit   = -1;
                    if (i < limit) {
                        const unsigned key = compact ? static_cast<unsigned>(candidates[i])
                                                     : float_to_sortable_u32(row[i]);
                        const unsigned mat = compact ? (prefix & kSuffixMask) : prefix;
                        if ((key >> (shift + 10)) == (mat >> (shift + 10))) {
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
                const bool valid   = (i < end);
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

    seed_scatter_masks_to_hist(a.radix, a.above, a.equal, groups, rank, tid);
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

// Extract exact initial top-2048 from the 8192-key stratified seed slab (32 sink + 64 strided
// middle + 32 recency pages) into `running_pairs`, setting exact initial
// `SlabRowState{thresh, count, cutoff_max_pos, 0}` and zeroing `cand_count`.
template <bool Sharded>
__global__ __launch_bounds__(kRadixThreads, 2) void dsa_indexer_seed_topk_kernel(
    const float* __restrict__ seed_scores, int seed_step, int seed_tail_page,
    const std::int32_t* __restrict__ positions, int row_base, int sub_base, int tp_rank,
    DsaScorePos* __restrict__ running_pairs, SlabRowState* __restrict__ row_state,
    std::int32_t* __restrict__ cand_count, std::int32_t* __restrict__ counts_out) {
    const int sub_t   = static_cast<int>(blockIdx.x);
    const int local_t = sub_base + sub_t;
    const int t       = row_base + local_t;
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid & 31;
    const int n       = positions[t] + 1;

    if (tid == 0) {
        cand_count[local_t] = 0;
        if constexpr (!Sharded) {
            if (counts_out != nullptr) counts_out[t] = min(max(n, 0), kTopK);
        }
    }
    if (n <= kTopK) {
        if (tid == 0) row_state[local_t] = SlabRowState{0xFFFFFFFFu, kTopK, -1, 0};
        return;
    }

    const int total_local_n = local_key_count<Sharded>(n, tp_rank);
    const int seed_valid_n  = count_seed_valid_keys(total_local_n, seed_step, seed_tail_page);
    const float* row        = seed_scores + static_cast<std::int64_t>(sub_t) * kSeedKeys;
    DsaScorePos* run_row    = running_pairs + static_cast<std::int64_t>(local_t) * kTopK;

    if (seed_valid_n <= kTopK) {
        for (int i = tid; i < seed_valid_n; i += kRadixThreads) {
            const int lk   = seed_idx_to_local_key(i, seed_step, seed_tail_page);
            const int gpos = local_idx_to_global<Sharded>(lk, tp_rank);
            run_row[i]     = DsaScorePos{row[i], gpos};
        }
        if (tid == 0) row_state[local_t] = SlabRowState{0u, seed_valid_n, 0x7FFFFFFF, 0};
        return;
    }

    __shared__ SeedRadixShared sh;
    constexpr int hot = 0x800;
#pragma unroll
    for (int i = tid; i < kRadixHighBins; i += kRadixThreads) sh.radix.hist[i] = 0;
    __syncthreads();
    int plateau = 0;
    for (int base = (tid & ~31); base < seed_valid_n; base += kRadixThreads) {
        const int i = base + lane;
        const int bin =
            (i < seed_valid_n) ? static_cast<int>(float_to_sortable_u32(row[i]) >> 20) : -1;
        plateau += (bin == hot);
        radix_add(sh.radix.hist, bin == hot ? -1 : bin, lane);
    }
    plateau = __reduce_add_sync(kFullWarpMask, plateau);
    if (lane == 0 && plateau) atomicAdd(&sh.radix.hist[radix_slot(hot)], plateau);

    const unsigned prefix = seed_radix_extract_from_hist(row, seed_valid_n, sh, tid);
    for (int i = tid; i < kTopK; i += kRadixThreads) {
        const int seed_i = sh.radix.hist[i];
        const int lk     = seed_idx_to_local_key(seed_i, seed_step, seed_tail_page);
        const int gpos   = local_idx_to_global<Sharded>(lk, tp_rank);
        run_row[i]       = DsaScorePos{row[seed_i], gpos};
    }
    if (tid == 0) {
        const int last_lk =
            seed_idx_to_local_key(sh.radix.hist[kTopK - 1], seed_step, seed_tail_page);
        const int max_tie_pos = local_idx_to_global<Sharded>(last_lk, tp_rank);
        row_state[local_t]    = SlabRowState{prefix, kTopK, max_tie_pos, 0};
    }
}

struct CompactMergeShared {
    DsaScorePos running[kTopK];
    DsaScorePos slab[kTopK];
    MergeScratch ms;
    int cand_n;
};
static_assert(sizeof(CompactMergeShared) <= 40 * 1024);

// Merge ONLY the retained survivors in `cand_buf[local_t][0..cnt)` into `running_pairs[local_t]`.
// Handles `cnt == 0` (instant skip), `0 < cnt <= kTopK` (1 SMEM merge), `kTopK < cnt <= cand_cap`
// (2 SMEM merges, zero overflow!), and records `cnt > cand_cap` rows for the exact overflow kernel.
template <bool Sharded>
__global__ __launch_bounds__(kRadixThreads, 2) void dsa_indexer_compact_merge_kernel(
    const std::int32_t* __restrict__ positions, int row_base, bool is_last_launch, int cand_cap,
    DsaScorePos* __restrict__ cand_buf, std::int32_t* __restrict__ cand_count,
    DsaScorePos* __restrict__ running_pairs, SlabRowState* __restrict__ row_state,
    std::int32_t* __restrict__ overflow_count, std::int32_t* __restrict__ overflow_list,
    std::int32_t* __restrict__ selected_out, DsaScorePos* __restrict__ final_pairs_out) {
    const int local_t = static_cast<int>(blockIdx.x);
    const int t       = row_base + local_t;
    const int tid     = static_cast<int>(threadIdx.x);

    __shared__ CompactMergeShared sh;
    if (tid == 0) {
        sh.cand_n           = cand_count[local_t];
        cand_count[local_t] = 0;
    }
    __syncthreads();

    const int n = positions[t] + 1;
    if (n <= kTopK) return;

    const int cnt         = sh.cand_n;
    const SlabRowState st = row_state[local_t];
    const int cur_count   = st.count;
    DsaScorePos* run_row  = running_pairs + static_cast<std::int64_t>(local_t) * kTopK;

    if (cnt == 0) {
        if (is_last_launch && cur_count > 0) {
            slab_emit_running<Sharded>(run_row, cur_count, t, selected_out, final_pairs_out, tid);
        }
        return;
    }

    if (cnt > cand_cap) {
        if (tid == 0) {
            const int oi      = atomicAdd(overflow_count, 1);
            overflow_list[oi] = local_t;
        }
        return;
    }

    DsaScorePos* cand_row = cand_buf + static_cast<std::int64_t>(local_t) * cand_cap;
    int slab_emit         = cnt;
    if (cnt > kTopK) {
        // Reduce cand_row[0..cnt) -> exact top-2048 in cand_row[0..2048) in SMEM first.
        for (int i = tid; i < kTopK; i += kRadixThreads) sh.running[i] = cand_row[i];
        const int tail_n = cnt - kTopK;
        for (int i = tid; i < tail_n; i += kRadixThreads) sh.slab[i] = cand_row[kTopK + i];
        __syncthreads();
        merge_topk_smem(sh.running, kTopK, sh.slab, tail_n, sh.ms, cand_row, nullptr, nullptr, tid);
        __syncthreads();
        slab_emit = kTopK;
    }

    for (int i = tid; i < cur_count; i += kRadixThreads) sh.running[i] = run_row[i];
    for (int i = tid; i < slab_emit; i += kRadixThreads) sh.slab[i] = cand_row[i];
    __syncthreads();

    DsaScorePos* out_pairs =
        is_last_launch ? (Sharded ? (final_pairs_out + static_cast<std::int64_t>(t) * kTopK) : nullptr)
                       : run_row;
    std::int32_t* out_ids =
        (is_last_launch && !Sharded) ? (selected_out + static_cast<std::int64_t>(t) * kTopK) : nullptr;
    std::uint32_t* out_th = is_last_launch ? nullptr : &row_state[local_t].thresh;
    std::int32_t* out_mp  = is_last_launch ? nullptr : &row_state[local_t].cutoff_max_pos;
    merge_topk_smem(sh.running, cur_count, sh.slab, slab_emit, sh.ms, out_pairs, out_ids, out_th,
                    tid, out_mp);
    if (tid == 0 && !is_last_launch) {
        row_state[local_t].count = min(cur_count + slab_emit, kTopK);
    }
}

struct OverflowFallbackShared {
    alignas(16) std::uint8_t sK[kDsaPageTokens][kIdxD];  // 8 KiB (1 full 64-key page)
    DsaScorePos running[kTopK];                          // 16 KiB
    DsaScorePos slab[kTopK];                             // 16 KiB
    MergeScratch ms;                                     // ~1.2 KiB
    int warp_hits[4][kRadixWarps];
    int buf_n[4];
    int cur_count[4];
    std::uint32_t thresh[4];
    std::int32_t mp[4];
};
static_assert(sizeof(OverflowFallbackShared) <= 44 * 1024);

// 100% GPU-Predicated 4-Query Head-Packed Exact Overflow Fallback:
//   - Instant ~1.5 us exit whenever *overflow_count == 0 (stratified seed avoids overflow!).
//   - On pathological tie plateaus or adversarial >4096-beater slabs, packs 4 overflowing queries
//     per CTA (100% m16n8k32 utilization, 4x K-reuse!), stages per-query hits in free `cand_buf`,
//     and flushes exact SMEM merges into `running_pairs` whenever a query reaches 2048 hits!
template <bool Sharded>
__global__ __launch_bounds__(kRadixThreads) void dsa_indexer_overflow_fallback_kernel(
    const std::uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
    DsaIndexerCache cache, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ block_table, int row_base, int slab_local_page_begin,
    int slab_local_pages, int seed_step, int tp_rank, bool is_last_launch, int cand_cap,
    DsaScorePos* __restrict__ cand_buf, const std::int32_t* __restrict__ overflow_count,
    const std::int32_t* __restrict__ overflow_list, DsaScorePos* __restrict__ running_pairs,
    SlabRowState* __restrict__ row_state, std::int32_t* __restrict__ selected_out,
    DsaScorePos* __restrict__ final_pairs_out) {
    const int ovf_cnt = *overflow_count;
    if (ovf_cnt <= 0) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;   // 0..7 (8 keys/warp = 64 keys/page)
    const int lane     = tid & 31;
    const int group_id = lane >> 2;  // 0..7
    const int thr_in_g = lane & 3;   // 0..3
    const bool is_writer = ((group_id & 2) == 0);
    const int my_r       = (group_id >> 2) + ((group_id & 1) << 1);  // 0..3
    const int h0_lane    = (group_id & 4) * 4 + thr_in_g;
    const bool use_hi    = (group_id & 1) != 0;

    __shared__ OverflowFallbackShared sh;
    const int slab_local_page_end = slab_local_page_begin + slab_local_pages;

    for (int oi0 = static_cast<int>(blockIdx.x) * 4; oi0 < ovf_cnt;
         oi0 += static_cast<int>(gridDim.x) * 4) {
        const int q_cnt = min(4, ovf_cnt - oi0);
        int local_t_arr[4] = {0, 0, 0, 0};
        int t_arr[4]       = {0, 0, 0, 0};
        int n_arr[4]       = {0, 0, 0, 0};
        int max_n          = 0;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < q_cnt) {
                const int lt   = overflow_list[oi0 + r];
                local_t_arr[r] = lt;
                t_arr[r]       = row_base + lt;
                n_arr[r]       = positions[t_arr[r]] + 1;
                if (n_arr[r] > kTopK) max_n = max(max_n, n_arr[r]);
            }
        }
        if (max_n <= kTopK) continue;

        if (tid < q_cnt) {
            const SlabRowState st = row_state[local_t_arr[tid]];
            sh.thresh[tid]        = st.thresh;
            sh.mp[tid]            = st.cutoff_max_pos;
            sh.cur_count[tid]     = st.count;
            sh.buf_n[tid]         = 0;
        }
        __syncthreads();

        // Pack up to 4 overflowing queries x 4 heads -> 16 MMA rows (100% m16n8k32!).
        const int r_lo     = group_id >> 2;
        const int r_hi     = r_lo + 2;
        const int h_lane   = group_id & 3;
        const bool v_lo    = (r_lo < q_cnt) && (n_arr[r_lo] > kTopK);
        const bool v_hi    = (r_hi < q_cnt) && (n_arr[r_hi] > kTopK);
        const std::uint8_t* qp_lo =
            v_lo ? (q_fp8 + (static_cast<std::int64_t>(t_arr[r_lo]) * kIdxH + h_lane) * kIdxD)
                 : nullptr;
        const std::uint8_t* qp_hi =
            v_hi ? (q_fp8 + (static_cast<std::int64_t>(t_arr[r_hi]) * kIdxH + h_lane) * kIdxD)
                 : nullptr;
        unsigned a_reg[4][4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c0 = ks * 32 + thr_in_g * 4;
            const int c1 = c0 + 16;
            a_reg[ks][0] = v_lo ? load_vec<unsigned>(qp_lo + c0) : 0u;
            a_reg[ks][1] = v_hi ? load_vec<unsigned>(qp_hi + c0) : 0u;
            a_reg[ks][2] = v_lo ? load_vec<unsigned>(qp_lo + c1) : 0u;
            a_reg[ks][3] = v_hi ? load_vec<unsigned>(qp_hi + c1) : 0u;
        }
        const bool my_active = is_writer && (my_r < q_cnt) && (n_arr[my_r] > kTopK);
        const int my_n       = my_active ? n_arr[my_r] : 0;
        float my_w[kIdxH]    = {0.0f, 0.0f, 0.0f, 0.0f};
        if (my_active) {
            const float* wp = w_eff + static_cast<std::int64_t>(t_arr[my_r]) * kIdxH;
            my_w[0]         = wp[0];
            my_w[1]         = wp[1];
            my_w[2]         = wp[2];
            my_w[3]         = wp[3];
        }

        for (int lp = slab_local_page_begin; lp < slab_local_page_end; ++lp) {
            if (is_seeded_mid_page(lp, seed_step)) continue;
            const int abs_page        = Sharded ? (lp * 2 + tp_rank) : lp;
            const int global_key_base = abs_page * kDsaPageTokens;
            if (global_key_base >= max_n) break;

            const int pp            = block_table ? block_table[abs_page] : abs_page;
            const std::int64_t slot = static_cast<std::int64_t>(pp) * kDsaPageTokens;
            const int rem           = max_n - global_key_base;

#pragma unroll
            for (int i = tid; i < kDsaPageTokens * 8; i += kRadixThreads) {
                const int kr = i >> 3;
                const int kc = (i & 7) * 16;
                cp_async_zfill<16, Cache::cg>(&sh.sK[kr][idx_swiz128(kr, kc)],
                                              cache.k_fp8 + (slot + kr) * kIdxD + kc,
                                              kr < rem ? 16 : 0);
            }
            cp_commit();
            const int k_lane  = warp * 8 + lane;
            const float my_ks = (lane < 8 && k_lane < rem) ? cache.k_scale[slot + k_lane] : 0.0f;
            cp_wait<0>();
            __syncthreads();

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int ld_k_row = warp * 8 + (lane & 7);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ld_k_col = ks * 32 + ((lane >> 3) & 1) * 16;
                unsigned b0, b1;
                ldmatrix_x2(b0, b1,
                            smem_addr(&sh.sK[ld_k_row][idx_swiz128(ld_k_row, ld_k_col)]));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a_reg[ks][0]), "r"(a_reg[ks][1]), "r"(a_reg[ks][2]), "r"(a_reg[ks][3]),
                      "r"(b0), "r"(b1));
            }

            float sc0 = 0.0f, sc1 = 0.0f;
#pragma unroll
            for (int h = 0; h < kIdxH; ++h) {
                const int src   = h0_lane + h * 4;
                const float lo0 = __shfl_sync(kFullWarpMask, d0, src);
                const float lo1 = __shfl_sync(kFullWarpMask, d1, src);
                const float hi0 = __shfl_sync(kFullWarpMask, d2, src);
                const float hi1 = __shfl_sync(kFullWarpMask, d3, src);
                const float dh0 = use_hi ? hi0 : lo0;
                const float dh1 = use_hi ? hi1 : lo1;
                if (my_active) {
                    if (dh0 > 0.0f) sc0 = fmaf(my_w[h], dh0, sc0);
                    if (dh1 > 0.0f) sc1 = fmaf(my_w[h], dh1, sc1);
                }
            }

            const float ks0 = __shfl_sync(kFullWarpMask, my_ks, thr_in_g * 2);
            const float ks1 = __shfl_sync(kFullWarpMask, my_ks, thr_in_g * 2 + 1);
            const float v0  = sc0 * ks0;
            const float v1  = sc1 * ks1;
            const int kp0   = global_key_base + warp * 8 + thr_in_g * 2;
            const int kp1   = kp0 + 1;

            bool b0 = false, b1 = false;
            if (my_active) {
                const unsigned th = sh.thresh[my_r];
                const int mp      = sh.mp[my_r];
                if (kp0 < my_n) {
                    const unsigned k0 = float_to_sortable_u32(v0);
                    b0                = (k0 > th) || (k0 == th && kp0 < mp);
                }
                if (kp1 < my_n) {
                    const unsigned k1 = float_to_sortable_u32(v1);
                    b1                = (k1 > th) || (k1 == th && kp1 < mp);
                }
            }

            const int my_hits = (b0 ? 1 : 0) + (b1 ? 1 : 0);
            int p             = my_hits;
            const int s1      = __shfl_up_sync(kFullWarpMask, p, 1, 4);
            if (thr_in_g >= 1) p += s1;
            const int s2      = __shfl_up_sync(kFullWarpMask, p, 2, 4);
            if (thr_in_g >= 2) p += s2;
            if (is_writer && thr_in_g == 3) sh.warp_hits[my_r][warp] = p;
            __syncthreads();

            if (my_active && my_hits > 0) {
                int w_base = 0;
#pragma unroll
                for (int ww = 0; ww < kRadixWarps; ++ww) {
                    if (ww < warp) w_base += sh.warp_hits[my_r][ww];
                }
                int dst = sh.buf_n[my_r] + w_base + (p - my_hits);
                DsaScorePos* crow =
                    cand_buf + static_cast<std::int64_t>(local_t_arr[my_r]) * cand_cap;
                if (b0) crow[dst++] = DsaScorePos{v0, kp0};
                if (b1) crow[dst++] = DsaScorePos{v1, kp1};
            }
            __syncthreads();

            if (tid < q_cnt) {
                int ph = 0;
#pragma unroll
                for (int ww = 0; ww < kRadixWarps; ++ww) ph += sh.warp_hits[tid][ww];
                sh.buf_n[tid] += ph;
            }
            __syncthreads();

            for (int r = 0; r < q_cnt; ++r) {
                if (sh.buf_n[r] < kTopK) continue;
                DsaScorePos* rrow =
                    running_pairs + static_cast<std::int64_t>(local_t_arr[r]) * kTopK;
                DsaScorePos* crow =
                    cand_buf + static_cast<std::int64_t>(local_t_arr[r]) * cand_cap;
                const int cc = sh.cur_count[r];
                for (int i = tid; i < cc; i += kRadixThreads) sh.running[i] = rrow[i];
                for (int i = tid; i < kTopK; i += kRadixThreads) sh.slab[i] = crow[i];
                __syncthreads();
                merge_topk_smem(sh.running, cc, sh.slab, kTopK, sh.ms, rrow, nullptr,
                                &sh.thresh[r], tid, &sh.mp[r]);
                __syncthreads();
                const int tail = sh.buf_n[r] - kTopK;
                if (tid < tail) crow[tid] = crow[kTopK + tid];
                __syncthreads();
                if (tid == 0) {
                    sh.cur_count[r] = kTopK;
                    sh.buf_n[r]     = tail;
                }
                __syncthreads();
            }
        }

        for (int r = 0; r < q_cnt; ++r) {
            if (n_arr[r] <= kTopK) continue;
            const int lt      = local_t_arr[r];
            const int t       = t_arr[r];
            const int cc      = sh.cur_count[r];
            const int bn      = sh.buf_n[r];
            DsaScorePos* rrow = running_pairs + static_cast<std::int64_t>(lt) * kTopK;
            if (bn > 0) {
                DsaScorePos* crow = cand_buf + static_cast<std::int64_t>(lt) * cand_cap;
                for (int i = tid; i < cc; i += kRadixThreads) sh.running[i] = rrow[i];
                for (int i = tid; i < bn; i += kRadixThreads) sh.slab[i] = crow[i];
                __syncthreads();
                DsaScorePos* out_pairs =
                    is_last_launch
                        ? (Sharded ? (final_pairs_out + static_cast<std::int64_t>(t) * kTopK)
                                   : nullptr)
                        : rrow;
                std::int32_t* out_ids =
                    (is_last_launch && !Sharded)
                        ? (selected_out + static_cast<std::int64_t>(t) * kTopK)
                        : nullptr;
                std::uint32_t* out_th = is_last_launch ? nullptr : &row_state[lt].thresh;
                std::int32_t* out_mp  = is_last_launch ? nullptr : &row_state[lt].cutoff_max_pos;
                merge_topk_smem(sh.running, cc, sh.slab, bn, sh.ms, out_pairs, out_ids, out_th, tid,
                                out_mp);
                if (tid == 0 && !is_last_launch) {
                    row_state[lt].count = min(cc + bn, kTopK);
                }
            } else if (is_last_launch) {
                slab_emit_running<Sharded>(rrow, cc, t, selected_out, final_pairs_out, tid);
            } else {
                if (tid == 0) row_state[lt] = SlabRowState{sh.thresh[r], cc, sh.mp[r], 0};
            }
            __syncthreads();
        }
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
    dsa_stride_shard_range(score_stride, local_n, shard, S, begin, end);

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
    pdl_wait();
    pdl_trigger();
    const int row     = static_cast<int>(blockIdx.x);
    const int t       = row_base + row;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int n       = pdl_coherent(positions)[t] + 1;
    const int local_n = local_key_count<Sharded>(n, tp_rank);
    if (n <= kTopK || local_n <= kTopK) {
        if (tid == 0) {
            row_state[row].pop_hi = 0;
            row_state[row].pad    = 0;
        }
        return;
    }

    __shared__ RadixScratch s;
    __shared__ int s_gt_hi[kParallelRadixMaxShards];
    __shared__ int s_eq_hi[kParallelRadixMaxShards];

    const std::int32_t* row_hp =
        pdl_coherent(high_partials) + static_cast<std::int64_t>(row) * S * kRadixHighBins;
#pragma unroll
    for (int b = tid; b < kRadixHighBins; b += kRadixThreads) {
        int sum = 0;
        for (int sh = 0; sh < S; ++sh) {
            sum += row_hp[static_cast<std::int64_t>(sh) * kRadixHighBins + b];
        }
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
            const int eq   = shp[high.x];
            meta[sh].gt_hi = gt;
            meta[sh].eq_hi = eq;
            s_gt_hi[sh]    = gt;
            s_eq_hi[sh]    = eq;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int gt_off = 0;
        int eq_off = 0;
        for (int sh = 0; sh < S; ++sh) {
            meta[sh].gt_off = gt_off;
            meta[sh].eq_off = eq_off;
            gt_off += s_gt_hi[sh];
            eq_off += s_eq_hi[sh];
        }
        row_state[row].prefix_hi  = static_cast<std::uint32_t>(high.x) << 20;
        row_state[row].rank_hi    = high.y;
        row_state[row].pop_hi     = high.z;
        row_state[row].min_suffix = kSuffixMask;
        row_state[row].max_suffix = 0u;
        row_state[row].pad        = gt_off;  // total gt_hi count across all S shards (== kTopK - rank_hi)
    }
}

// 1-Read Collect Kernel:
//   - Fast path (pop_hi <= compact_cap, 99.99% of queries): collects ALL strict high-bin winners
//     into `gt_buf` (<= 2,047 pairs, carved from dead high_partials) AND ALL cutoff-bin candidates
//     into `eq_cand` (<= compact_cap pairs) in strict ascending global_pos order — ZERO phase5 read!
//   - Overflow path (pop_hi > compact_cap): builds 10-bit mid_partials + suffix min/max.
template <bool Sharded>
__global__ __launch_bounds__(kRadixThreads) void dsa_radix_par_collect_kernel(
    const float* __restrict__ scores, int score_stride,
    const std::int32_t* __restrict__ positions, int row_base, int S, int tp_rank, int compact_cap,
    ParallelRadixRowState* __restrict__ row_state,
    const ParallelRadixShardMeta* __restrict__ shard_meta,
    DsaScorePos* __restrict__ eq_cand, std::int32_t* __restrict__ high_partials,
    DsaScorePos* __restrict__ pairs_out) {
    pdl_wait();
    pdl_trigger();
    const int shard   = static_cast<int>(blockIdx.x);
    const int row     = static_cast<int>(blockIdx.y);
    const int t       = row_base + row;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int n       = pdl_coherent(positions)[t] + 1;
    if (n <= kTopK) return;

    const int local_n    = local_key_count<Sharded>(n, tp_rank);
    const float* row_ptr = pdl_coherent(scores) + static_cast<std::int64_t>(row) * score_stride;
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

    const ParallelRadixShardMeta m =
        pdl_coherent(shard_meta)[static_cast<std::int64_t>(row) * S + shard];
    const ParallelRadixRowState st = pdl_coherent(row_state)[row];
    const unsigned prefix_hi       = st.prefix_hi;
    const bool compact             = (st.pop_hi <= compact_cap);

    if (compact && m.gt_hi == 0 && m.eq_hi == 0) return;
    if (!compact && m.eq_hi == 0) return;

    int begin = 0, end = 0;
    dsa_stride_shard_range(score_stride, local_n, shard, S, begin, end);
    if (begin >= end) return;

    if (compact) {
        // Partition [begin, end) across 8 warps so BOTH gt_buf and eq_cand stay strictly
        // sorted in ascending global_pos across all warps and all S shards!
        const int shard_groups = ((end - begin) + 31) >> 5;
        const int w_begin      = min(begin + ((warp * shard_groups) / kRadixWarps) * 32, end);
        const int w_end        = min(begin + (((warp + 1) * shard_groups) / kRadixWarps) * 32, end);

        int w_gt = 0, w_eq = 0;
        for (int i = w_begin + lane; i < w_end; i += 32) {
            const unsigned upper = float_to_sortable_u32(row_ptr[i]) & ~kSuffixMask;
            w_gt += (upper > prefix_hi);
            w_eq += (upper == prefix_hi);
        }
        w_gt = __reduce_add_sync(kFullWarpMask, w_gt);
        w_eq = __reduce_add_sync(kFullWarpMask, w_eq);
        __shared__ int2 s_sizes[kRadixWarps];
        if (lane == 0) s_sizes[warp] = make_int2(w_gt, w_eq);
        __syncthreads();

        if (w_gt == 0 && w_eq == 0) return;

        int gt_pos = m.gt_off;
        int eq_pos = m.eq_off;
#pragma unroll
        for (int w = 0; w < kRadixWarps; ++w) {
            if (w < warp) {
                gt_pos += s_sizes[w].x;
                eq_pos += s_sizes[w].y;
            }
        }
        DsaScorePos* gt_dst = reinterpret_cast<DsaScorePos*>(
            high_partials + static_cast<std::int64_t>(row) * S * kRadixHighBins);
        DsaScorePos* eq_dst  = eq_cand + static_cast<std::int64_t>(row) * compact_cap;
        const unsigned lower = (1u << lane) - 1u;

        for (int base = w_begin; base < w_end; base += 32) {
            const int i          = base + lane;
            const bool ok        = (i < w_end);
            const float val      = ok ? row_ptr[i] : 0.0f;
            const unsigned upper = ok ? (float_to_sortable_u32(val) & ~kSuffixMask) : 0u;
            const bool is_gt     = ok && (upper > prefix_hi);
            const bool is_eq     = ok && (upper == prefix_hi);
            const unsigned m_gt  = __ballot_sync(kFullWarpMask, is_gt);
            const unsigned m_eq  = __ballot_sync(kFullWarpMask, is_eq);
            if (is_gt) {
                gt_dst[gt_pos + __popc(m_gt & lower)] =
                    DsaScorePos{val, local_idx_to_global<Sharded>(i, tp_rank)};
            }
            if (is_eq) {
                eq_dst[eq_pos + __popc(m_eq & lower)] =
                    DsaScorePos{val, local_idx_to_global<Sharded>(i, tp_rank)};
            }
            gt_pos += __popc(m_gt);
            eq_pos += __popc(m_eq);
        }
        return;
    }

    // Rare overflow (> compact_cap hits in one 12-bit bin): build 10-bit middle histogram.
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

    std::int32_t* out = high_partials +
                        static_cast<std::int64_t>(row) * S * kRadixHighBins +
                        static_cast<std::int64_t>(shard) * kFineBins;
#pragma unroll
    for (int b = tid; b < kFineBins; b += kRadixThreads) out[b] = s_mid[radix_slot(b)];
}

__device__ __forceinline__ int lower_bound_pos(const DsaScorePos* arr, int n, int target_pos) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid].pos < target_pos) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Fast SMEM Finish Kernel:
//   - Fast path (pop_hi <= compact_cap): refines 20-bit suffix on L2-resident eq_cand,
//     parallel binary-search merges sorted gt_buf + eq_gt in SMEM, and emits bit-exact
//     [strict winners ascending pos | cutoff ties ascending pos] directly (0 phase5 read!).
//   - Rare overflow path (pop_hi > compact_cap): resolves exact prefix_32 & shard offsets
//     for dsa_radix_par_overflow_emit_kernel.
template <bool Sharded>
__global__ __launch_bounds__(kRadixThreads) void dsa_radix_par_finish_kernel(
    const float* __restrict__ scores, int score_stride,
    const std::int32_t* __restrict__ positions, int row_base, int S, int tp_rank, int compact_cap,
    ParallelRadixRowState* __restrict__ row_state,
    ParallelRadixShardMeta* __restrict__ shard_meta,
    const DsaScorePos* __restrict__ eq_cand, const std::int32_t* __restrict__ high_partials,
    std::int32_t* __restrict__ selected_out, DsaScorePos* __restrict__ pairs_out) {
    pdl_wait();
    pdl_trigger();
    const int row     = static_cast<int>(blockIdx.x);
    const int t       = row_base + row;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int n       = pdl_coherent(positions)[t] + 1;
    const int local_n = local_key_count<Sharded>(n, tp_rank);
    if (n <= kTopK || local_n <= kTopK) return;

    const ParallelRadixRowState st = pdl_coherent(row_state)[row];
    unsigned prefix                = st.prefix_hi;
    int rank                       = st.rank_hi;
    const int pop_hi               = st.pop_hi;

    __shared__ union {
        struct {
            RadixScratch r;
            int s_gt[kParallelRadixMaxShards];
            int s_eq[kParallelRadixMaxShards];
        } a;
        struct {
            DsaScorePos gt_hi[kTopK];
            DsaScorePos eq_gt[kTopK];
            int2 sizes[kRadixWarps];
        } b;
    } u;
    static_assert(sizeof(u) <= 40 * 1024);

    if (pop_hi <= compact_cap) {
        const DsaScorePos* comp =
            pdl_coherent(eq_cand) + static_cast<std::int64_t>(row) * compact_cap;
#pragma unroll
        for (int shift = 10; shift >= 0; shift -= 10) {
            radix_clear_fine<kRadixThreads>(u.a.r, tid);
            for (int base = warp * 32; base < pop_hi; base += kRadixThreads) {
                const int i = base + lane;
                int digit   = -1;
                if (i < pop_hi) {
                    const unsigned suf = float_to_sortable_u32(comp[i].score) & kSuffixMask;
                    const unsigned mat = prefix & kSuffixMask;
                    if ((suf >> (shift + 10)) == (mat >> (shift + 10))) {
                        digit = static_cast<int>((suf >> shift) & (kFineBins - 1));
                    }
                }
                radix_add(u.a.r.hist, digit, lane);
            }
            const int3 part = radix_choose<kFineBins, kRadixThreads>(u.a.r, rank, tid);
            prefix |= static_cast<unsigned>(part.x) << shift;
            rank = part.y;
        }
        const unsigned cutoff_suf = prefix & kSuffixMask;
        const int n_gt_hi         = st.pad;
        const int n_eq_gt         = (kTopK - rank) - n_gt_hi;

        // Retire Phase A RadixScratch before using Phase B SMEM arrays.
        __syncthreads();

        const int groups  = (pop_hi + 31) >> 5;
        const int w_begin = min(((warp * groups) / kRadixWarps) * 32, pop_hi);
        const int w_end   = min((((warp + 1) * groups) / kRadixWarps) * 32, pop_hi);
        int w_gt = 0, w_eq = 0;
        for (int i = w_begin + lane; i < w_end; i += 32) {
            const unsigned suf = float_to_sortable_u32(comp[i].score) & kSuffixMask;
            w_gt += (suf > cutoff_suf);
            w_eq += (suf == cutoff_suf);
        }
        w_gt = __reduce_add_sync(kFullWarpMask, w_gt);
        w_eq = __reduce_add_sync(kFullWarpMask, w_eq);
        if (lane == 0) u.b.sizes[warp] = make_int2(w_gt, w_eq);
        __syncthreads();

        int gt = 0;
        int eq = kTopK - rank;
#pragma unroll
        for (int w = 0; w < kRadixWarps; ++w) {
            if (w < warp) {
                gt += u.b.sizes[w].x;
                eq += u.b.sizes[w].y;
            }
        }
        const unsigned lower = (1u << lane) - 1u;
        std::int32_t* out_id =
            Sharded ? nullptr : (selected_out + static_cast<std::int64_t>(t) * kTopK);
        DsaScorePos* out_sp =
            Sharded ? (pairs_out + static_cast<std::int64_t>(t) * kTopK) : nullptr;

        for (int base = w_begin; base < w_end; base += 32) {
            const int i          = base + lane;
            const bool ok        = (i < w_end);
            const DsaScorePos it = ok ? comp[i] : DsaScorePos{0.0f, 0};
            const unsigned suf   = ok ? (float_to_sortable_u32(it.score) & kSuffixMask) : 0u;
            const bool is_gt     = ok && (suf > cutoff_suf);
            const bool is_eq     = ok && (suf == cutoff_suf);
            const unsigned m_gt  = __ballot_sync(kFullWarpMask, is_gt);
            const unsigned m_eq  = __ballot_sync(kFullWarpMask, is_eq);
            if (is_gt) {
                u.b.eq_gt[gt + __popc(m_gt & lower)] = it;
            }
            const int dst_eq = eq + __popc(m_eq & lower);
            if (is_eq && dst_eq < kTopK) {
                if constexpr (Sharded) out_sp[dst_eq] = it;
                else out_id[dst_eq] = it.pos;
            }
            gt += __popc(m_gt);
            eq += __popc(m_eq);
        }

        const DsaScorePos* gt_src = reinterpret_cast<const DsaScorePos*>(
            pdl_coherent(high_partials) + static_cast<std::int64_t>(row) * S * kRadixHighBins);
        for (int i = tid; i < n_gt_hi; i += kRadixThreads) {
            u.b.gt_hi[i] = gt_src[i];
        }
        __syncthreads();

        // Parallel binary-search merge of sorted u.b.gt_hi[0..n_gt_hi) and u.b.eq_gt[0..n_eq_gt)
        // by ascending global_pos -> bit-exact [strict winners ascending pos | ties ascending pos]!
        for (int i = tid; i < n_gt_hi; i += kRadixThreads) {
            const DsaScorePos it = u.b.gt_hi[i];
            const int dst        = i + lower_bound_pos(u.b.eq_gt, n_eq_gt, it.pos);
            if constexpr (Sharded) out_sp[dst] = it;
            else out_id[dst] = it.pos;
        }
        for (int j = tid; j < n_eq_gt; j += kRadixThreads) {
            const DsaScorePos it = u.b.eq_gt[j];
            const int dst        = j + lower_bound_pos(u.b.gt_hi, n_gt_hi, it.pos);
            if constexpr (Sharded) out_sp[dst] = it;
            else out_id[dst] = it.pos;
        }
        return;
    }

    // Rare overflow path (pop_hi > compact_cap): resolve prefix_32 & shard offsets for overflow_emit.
    ParallelRadixShardMeta* meta = shard_meta + static_cast<std::int64_t>(row) * S;
    if (tid < S) {
        u.a.s_gt[tid] = 0;
        u.a.s_eq[tid] = 0;
    }
    __syncthreads();

    if (st.min_suffix == st.max_suffix) {
        prefix |= st.min_suffix;
        if (tid < S) {
            u.a.s_gt[tid] = meta[tid].gt_hi;
            u.a.s_eq[tid] = meta[tid].eq_hi;
        }
    } else {
        const std::int32_t* row_mp =
            pdl_coherent(high_partials) + static_cast<std::int64_t>(row) * S * kRadixHighBins;
        for (int b = tid; b < kFineBins; b += kRadixThreads) {
            int sum = 0;
            for (int sh = 0; sh < S; ++sh) {
                if (meta[sh].eq_hi > 0) sum += row_mp[static_cast<std::int64_t>(sh) * kFineBins + b];
            }
            u.a.r.hist[radix_slot(b)] = sum;
        }
        const int3 part_mid = radix_choose<kFineBins, kRadixThreads>(u.a.r, rank, tid);
        prefix |= static_cast<unsigned>(part_mid.x) << 10;
        rank = part_mid.y;

        const float* row_ptr = pdl_coherent(scores) + static_cast<std::int64_t>(row) * score_stride;
        radix_clear_fine<kRadixThreads>(u.a.r, tid);
        for (int base = warp * 32; base < local_n; base += kRadixThreads) {
            const int i = base + lane;
            int digit   = -1;
            if (i < local_n) {
                const unsigned key = float_to_sortable_u32(row_ptr[i]);
                if ((key >> 10) == (prefix >> 10)) digit = static_cast<int>(key & (kFineBins - 1));
            }
            radix_add(u.a.r.hist, digit, lane);
        }
        const int3 part_low = radix_choose<kFineBins, kRadixThreads>(u.a.r, rank, tid);
        prefix |= static_cast<unsigned>(part_low.x);
        rank = part_low.y;

        for (int sh = 0; sh < S; ++sh) {
            if (meta[sh].eq_hi == 0) {
                if (tid == 0) {
                    u.a.s_gt[sh] = meta[sh].gt_hi;
                    u.a.s_eq[sh] = 0;
                }
                continue;
            }
            int begin = 0, end = 0;
            dsa_stride_shard_range(score_stride, local_n, sh, S, begin, end);
            int g = 0, e = 0;
            for (int i = begin + tid; i < end; i += kRadixThreads) {
                const unsigned key = float_to_sortable_u32(row_ptr[i]);
                g += ((key & ~kSuffixMask) == st.prefix_hi && key > prefix);
                e += (key == prefix);
            }
            g = __reduce_add_sync(kFullWarpMask, g);
            e = __reduce_add_sync(kFullWarpMask, e);
            if (lane == 0) u.a.r.sizes[warp] = make_int2(g, e);
            __syncthreads();
            if (tid == 0) {
                int tot_g = meta[sh].gt_hi;
                int tot_e = 0;
                for (int w = 0; w < kRadixWarps; ++w) {
                    tot_g += u.a.r.sizes[w].x;
                    tot_e += u.a.r.sizes[w].y;
                }
                u.a.s_gt[sh] = tot_g;
                u.a.s_eq[sh] = tot_e;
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
            meta[sh].gt_cnt = u.a.s_gt[sh];
            meta[sh].eq_off = eq_off;
            meta[sh].eq_cnt = u.a.s_eq[sh];
            gt_off += u.a.s_gt[sh];
            eq_off += u.a.s_eq[sh];
        }
        row_state[row].prefix_32 = prefix;
        row_state[row].rank_32   = rank;
    }
}

// GPU-predicated overflow emitter: instant ~2 us no-op whenever pop_hi <= compact_cap!
template <bool Sharded>
__global__ __launch_bounds__(kRadixThreads) void dsa_radix_par_overflow_emit_kernel(
    const float* __restrict__ scores, int score_stride,
    const std::int32_t* __restrict__ positions, int row_base, int S, int tp_rank, int compact_cap,
    const ParallelRadixRowState* __restrict__ row_state,
    const ParallelRadixShardMeta* __restrict__ shard_meta,
    std::int32_t* __restrict__ selected_out, DsaScorePos* __restrict__ pairs_out) {
    pdl_wait();
    pdl_trigger();
    const int row                  = static_cast<int>(blockIdx.y);
    const ParallelRadixRowState st = pdl_coherent(row_state)[row];
    if (st.pop_hi <= compact_cap) return;

    const int shard   = static_cast<int>(blockIdx.x);
    const int t       = row_base + row;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int n       = pdl_coherent(positions)[t] + 1;
    const int local_n = local_key_count<Sharded>(n, tp_rank);
    if (n <= kTopK || local_n <= kTopK) return;

    const ParallelRadixShardMeta m =
        pdl_coherent(shard_meta)[static_cast<std::int64_t>(row) * S + shard];
    if (m.gt_cnt == 0 && (m.eq_cnt == 0 || m.eq_off >= kTopK)) return;

    const unsigned prefix = st.prefix_32;
    const float* row_ptr  = pdl_coherent(scores) + static_cast<std::int64_t>(row) * score_stride;

    int begin = 0, end = 0;
    dsa_stride_shard_range(score_stride, local_n, shard, S, begin, end);
    if (begin >= end) return;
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
    std::int32_t* out_id =
        Sharded ? nullptr : (selected_out + static_cast<std::int64_t>(t) * kTopK);
    DsaScorePos* out_sp =
        Sharded ? (pairs_out + static_cast<std::int64_t>(t) * kTopK) : nullptr;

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
// 3E. MTP Cross-Depth Selected-Index Reuse Update Kernels (Wave D0 argmin eviction!).
//     When `q_fp8`, `w_eff`, and `cache` are provided, re-scores all 2,048 cached keys
//     against d=0's query in ~3-5 us (L2-resident) and evicts the exact lowest-scoring
//     (argmin) non-required entries (tie-breaking larger pos first so attention sinks stay!)
//     instead of blind tail eviction that clobbered recent high-scoring strict winners!
// -----------------------------------------------------------------------------
__device__ __forceinline__ void reuse_score_cached_2048(
    const std::int32_t* sel, int max_valid_pos, const std::uint8_t* q_fp8, const float* w_eff,
    int q_row, const DsaIndexerCache& cache, const std::int32_t* bt, float (&s_q)[kIdxH][kIdxD],
    float (&s_w)[kIdxH], float (&s_scores)[kTopK], int tid) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < kIdxH) s_w[tid] = w_eff[static_cast<std::int64_t>(q_row) * kIdxH + tid];
    {
        const std::uint8_t* qp   = q_fp8 + static_cast<std::int64_t>(q_row) * (kIdxH * kIdxD);
        const int idx0           = tid * 2;
        const std::uint16_t pair = *reinterpret_cast<const std::uint16_t*>(qp + idx0);
        const std::uint32_t f16  = mx::f16x2_from_e4m3x2(pair);
        const float2 f           = __half22float2(*reinterpret_cast<const __half2*>(&f16));
        s_q[idx0 / kIdxD][idx0 % kIdxD]             = f.x;
        s_q[(idx0 + 1) / kIdxD][(idx0 + 1) % kIdxD] = f.y;
    }
    __syncthreads();

    for (int i = warp; i < kTopK; i += 8) {
        const int kp = sel[i];
        if (kp < 0 || kp > max_valid_pos) {
            if (lane == 0) s_scores[i] = -CUDART_INF_F;
            continue;
        }
        const int lp = kp / kDsaPageTokens;
        const int po = kp % kDsaPageTokens;
        const int pp = bt ? bt[lp] : lp;
        if (pp < 0 || pp >= cache.num_pages) {
            if (lane == 0) s_scores[i] = -CUDART_INF_F;
            continue;
        }
        const std::int64_t slot = static_cast<std::int64_t>(pp) * kDsaPageTokens + po;
        const float4 key        = load_e4m3x4(cache.k_fp8 + slot * kIdxD + lane * 4);
        const int d             = lane * 4;
        float score             = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxH; ++h) {
            float dot = fmaf(s_q[h][d + 0], key.x,
                        fmaf(s_q[h][d + 1], key.y,
                        fmaf(s_q[h][d + 2], key.z, s_q[h][d + 3] * key.w)));
            dot = warp_sum(dot);
            if (lane == 0 && dot > 0.0f) score = fmaf(s_w[h], dot, score);
        }
        if (lane == 0) s_scores[i] = score * cache.k_scale[slot];
    }
    __syncthreads();
}

__device__ __forceinline__ int reuse_find_argmin_slot(
    const float* s_scores, const std::int32_t* sel, float (&w_min_s)[8], int (&w_min_p)[8],
    int (&w_min_i)[8], int tid) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float best_s   = CUDART_INF_F;
    int best_p     = -1;
    int best_i     = -1;
    for (int i = tid; i < kTopK; i += 256) {
        const float sc = s_scores[i];
        const int kp   = sel[i];
        // Lower score is worse; on equal score, larger pos is worse (preserves earlier sinks).
        if (sc < best_s || (sc == best_s && kp > best_p)) {
            best_s = sc;
            best_p = kp;
            best_i = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float os = __shfl_xor_sync(kFullWarpMask, best_s, off);
        const int op   = __shfl_xor_sync(kFullWarpMask, best_p, off);
        const int oi   = __shfl_xor_sync(kFullWarpMask, best_i, off);
        if (os < best_s || (os == best_s && op > best_p)) {
            best_s = os;
            best_p = op;
            best_i = oi;
        }
    }
    if (lane == 0) {
        w_min_s[warp] = best_s;
        w_min_p[warp] = best_p;
        w_min_i[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float gs = w_min_s[0];
        int gp   = w_min_p[0];
        int gi   = w_min_i[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (w_min_s[w] < gs || (w_min_s[w] == gs && w_min_p[w] > gp)) {
                gs = w_min_s[w];
                gp = w_min_p[w];
                gi = w_min_i[w];
            }
        }
        w_min_i[0] = gi;
    }
    __syncthreads();
    return w_min_i[0];
}

__global__ __launch_bounds__(256) void dsa_indexer_reuse_update_kernel(
    const std::int32_t* __restrict__ positions, std::int32_t* __restrict__ selected_inout,
    std::int32_t* __restrict__ counts_out, const std::uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_eff, DsaIndexerCache cache,
    const std::int32_t* __restrict__ block_tables, std::int32_t max_pages_per_seq,
    std::int32_t T_per_seq, std::int32_t q_rows) {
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

    const unsigned present = s_present;
    if (present == ((1u << kLocalWin) - 1u)) return;

    // Exact argmin eviction whenever live query + indexer cache are supplied.
    if (q_fp8 != nullptr && w_eff != nullptr && cache.k_fp8 != nullptr && cache.k_scale != nullptr) {
        __shared__ float s_q[kIdxH][kIdxD];
        __shared__ float s_w[kIdxH];
        __shared__ float s_scores[kTopK];
        __shared__ float w_min_s[8];
        __shared__ int w_min_p[8];
        __shared__ int w_min_i[8];

        const int seq_id = (T_per_seq > 0) ? (t / T_per_seq) : 0;
        const std::int32_t* bt =
            block_tables ? (pdl_coherent(block_tables) +
                            static_cast<std::int64_t>(seq_id) * max_pages_per_seq)
                         : nullptr;
        const int q_row = min(seq_id, max(0, q_rows - 1));
        reuse_score_cached_2048(sel, pos, pdl_coherent(q_fp8), pdl_coherent(w_eff), q_row, cache,
                                bt, s_q, s_w, s_scores, tid);
        // Protect local-window entries from eviction.
        for (int i = tid; i < kTopK; i += 256) {
            const int v = sel[i];
            if (v >= win_lo && v <= pos) s_scores[i] = CUDART_INF_F;
        }
        __syncthreads();

        for (int d = 0; d < kLocalWin; ++d) {
            if (present & (1u << d)) continue;
            const int victim = reuse_find_argmin_slot(s_scores, sel, w_min_s, w_min_p, w_min_i, tid);
            if (tid == 0 && victim >= 0) {
                sel[victim]      = win_lo + d;
                s_scores[victim] = CUDART_INF_F;
            }
            __syncthreads();
        }
        return;
    }

    if (tid == 0) {
        int cursor = kTopK - 1;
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
    std::int32_t* __restrict__ selected_inout, std::int32_t* __restrict__ counts_out,
    const std::uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
    DsaIndexerCache cache, const std::int32_t* __restrict__ block_table, std::int32_t q_rows) {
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

    const unsigned present = s_present;
    if (n_req == 0 || present == ((1u << n_req) - 1u)) return;
    if (q_fp8 != nullptr && w_eff != nullptr && cache.k_fp8 != nullptr && cache.k_scale != nullptr) {
        __shared__ float s_q[kIdxH][kIdxD];
        __shared__ float s_w[kIdxH];
        __shared__ float s_scores[kTopK];
        __shared__ float w_min_s[8];
        __shared__ int w_min_p[8];
        __shared__ int w_min_i[8];

        const std::int32_t* bt = block_table ? pdl_coherent(block_table) : nullptr;
        const int q_row        = min(t, max(0, q_rows - 1));
        reuse_score_cached_2048(sel, pos, pdl_coherent(q_fp8), pdl_coherent(w_eff), q_row, cache,
                                bt, s_q, s_w, s_scores, tid);
        // Empty scrubbed slots (< 0) got -INF so they are ALWAYS filled first; protect req[].
        for (int i = tid; i < kTopK; i += 256) {
            const int v = sel[i];
            if (v >= 0) {
                for (int r = 0; r < n_req; ++r) {
                    if (v == req[r]) {
                        s_scores[i] = CUDART_INF_F;
                        break;
                    }
                }
            }
        }
        __syncthreads();

        for (int r = 0; r < n_req; ++r) {
            if (present & (1u << r)) continue;
            const int victim = reuse_find_argmin_slot(s_scores, sel, w_min_s, w_min_p, w_min_i, tid);
            if (tid == 0 && victim >= 0) {
                sel[victim]      = req[r];
                s_scores[victim] = CUDART_INF_F;
            }
            __syncthreads();
        }
        return;
    }

    if (tid == 0) {
        int empty_cursor = 0;
        int tail_cursor  = kTopK - 1;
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

    const bool allow_mma = (B == 1) && (tree == nullptr);
    DsaScorePlan plan    = dsa_score_plan(T, stride, workspace_bytes, allow_mma);
    if (plan.k_slab_keys > 0 && dsa_k_slab_workspace_bytes(plan.k_slab_q_chunk) > usable) {
        plan = dsa_score_plan(T, stride, usable, allow_mma);
    }

    auto* scores = static_cast<float*>(workspace);
    const bool need_flat_rows = (plan.k_slab_keys == 0) || (plan.mma_rows < T);
    if (max_keys > kTopK && (!scores || (need_flat_rows && plan.capacity == 0 && plan.k_slab_keys == 0))) {
        throw std::invalid_argument("DSA score workspace too small");
    }

    int base = 0;

    // Path 1: Streaming Exact Threshold-Filtered Top-K for single-sequence prefill [0, plan.mma_rows):
    //   Step 0 (Stratified Global Seed): scores 32 sink pages [0..31] + 64 uniformly strided middle
    //          pages + 32 recency pages [local_pages-32..local_pages) = 8K keys in <= 256-row
    //          L2-resident sub-chunks, pinning the true global score distribution immediately!
    //   Steps 1..K (Filtered): scans remaining unseeded middle pages [32 .. local_pages - 32)
    //          backwards in doubling geometric slabs with exact threshold filtering fused directly
    //          into the FP8 MMA epilogue, with a 4-query head-packed exact overflow fallback!
    if (max_keys > kTopK && plan.k_slab_keys > 0 && plan.mma_rows > 0 && local_pages > kSeedPages) {
        const int seed_tail_page = local_pages - kSeedEndPages;
        const int mid_lo         = kSeedEndPages;
        const int mid_hi         = seed_tail_page;
        const int seed_step      = (mid_hi - mid_lo) / kSeedMidPages;

        while (base < plan.mma_rows) {
            const int chunk = std::min(plan.k_slab_q_chunk, plan.mma_rows - base);
            const std::size_t run_bytes =
                align256(static_cast<std::size_t>(chunk) * kTopK * sizeof(DsaScorePos));
            const std::size_t cand_bytes =
                align256(static_cast<std::size_t>(chunk) * kStreamCandCap * sizeof(DsaScorePos));
            const std::size_t rs_bytes =
                align256(static_cast<std::size_t>(chunk) * sizeof(SlabRowState));
            const std::size_t cc_bytes =
                align256(static_cast<std::size_t>(chunk) * sizeof(std::int32_t));

            auto* run_pairs   = reinterpret_cast<DsaScorePos*>(aligned_ws);
            auto* cand_buf    = reinterpret_cast<DsaScorePos*>(aligned_ws + run_bytes);
            auto* seed_scores = reinterpret_cast<float*>(cand_buf);  // aliased (dead after seed!)
            auto* row_st      = reinterpret_cast<SlabRowState*>(aligned_ws + run_bytes + cand_bytes);
            auto* cand_cnt    = reinterpret_cast<std::int32_t*>(aligned_ws + run_bytes + cand_bytes + rs_bytes);
            auto* ovf_buf     = reinterpret_cast<std::int32_t*>(aligned_ws + run_bytes + cand_bytes + rs_bytes + cc_bytes);
            auto* ovf_count   = ovf_buf;
            auto* ovf_list    = ovf_buf + 1;

            // Step 0: Stratified seed (128 pages = 8K keys) in <= 256-row L2-resident sub-chunks.
            for (int sub_base = 0; sub_base < chunk; sub_base += kStreamSeedSubQ) {
                const int sub_chunk     = std::min(kStreamSeedSubQ, chunk - sub_base);
                const int seed_tiles    = div_up(sub_chunk, kMmaQueryTile);
                const int pages_per_cta = dsa_score_pages_per_cta(kSeedPages, seed_tiles);
                const dim3 seed_grid(seed_tiles, div_up(kSeedPages, pages_per_cta));
                dsa_indexer_score_mma_seed_kernel<Sharded><<<seed_grid, 256, 0, stream>>>(
                    q_fp8, w_eff, cache, positions, block_tables, base + sub_base, sub_chunk,
                    pages_per_cta, seed_step, seed_tail_page, tp_rank, seed_scores);
                dsa_indexer_seed_topk_kernel<Sharded><<<sub_chunk, kRadixThreads, 0, stream>>>(
                    seed_scores, seed_step, seed_tail_page, positions, base, sub_base, tp_rank,
                    run_pairs, row_st, cand_cnt, counts_out);
            }

            // Steps 1..K: Doubling geometric filtered slabs scanning backwards [mid_hi -> mid_lo).
            const int tiles    = div_up(chunk, kMmaQueryTile);
            const int ovf_ctas = std::min(div_up(chunk, 4), 48);
            int cur_hi          = mid_hi;
            int processed_pages = kSeedPages;
            while (cur_hi > mid_lo) {
                const int cur_lo        = std::max(mid_lo, cur_hi - processed_pages);
                const int slab_pages    = cur_hi - cur_lo;
                const bool is_last      = (cur_lo == mid_lo);
                const int pages_per_cta = dsa_filtered_pages_per_cta(slab_pages, tiles);
                const dim3 filt_grid(tiles, div_up(slab_pages, pages_per_cta));

                dsa_indexer_score_mma_filtered_kernel<Sharded><<<filt_grid, 256, 0, stream>>>(
                    q_fp8, w_eff, cache, positions, block_tables, base, chunk, pages_per_cta,
                    cur_lo, slab_pages, seed_step, tp_rank, row_st, cand_buf, cand_cnt,
                    kStreamCandCap, ovf_count);

                dsa_indexer_compact_merge_kernel<Sharded><<<chunk, kRadixThreads, 0, stream>>>(
                    positions, base, is_last, kStreamCandCap, cand_buf, cand_cnt, run_pairs,
                    row_st, ovf_count, ovf_list, selected_out, pairs_out);

                dsa_indexer_overflow_fallback_kernel<Sharded><<<ovf_ctas, kRadixThreads, 0, stream>>>(
                    q_fp8, w_eff, cache, positions, block_tables, base, cur_lo, slab_pages,
                    seed_step, tp_rank, is_last, kStreamCandCap, cand_buf, ovf_count, ovf_list,
                    run_pairs, row_st, selected_out, pairs_out);

                processed_pages += slab_pages;
                cur_hi = cur_lo;
            }
            base += chunk;
        }
    }

    // Path 2: Flat scoring (decode, verify, batched, short prefill, or short tail).
    while (base < T) {
        const bool mma  = (plan.k_slab_keys == 0) && (base < plan.mma_rows);
        const int cap   = std::max(plan.capacity, 1);
        const int limit = mma ? plan.mma_rows : T;
        const int chunk = std::min(cap, limit - base);

        // Compute parallel-radix shard count & compact cap up front so Head-Packed FP8 MMA can
        // fuse the 12-bit high histogram right into the scoring kernel when S >= 2!
        const std::size_t score_end_addr =
            raw_addr + static_cast<std::size_t>(chunk) * static_cast<std::size_t>(stride) * sizeof(float);
        const std::size_t scratch_addr = (score_end_addr + 255u) & ~std::uintptr_t{255u};
        const std::size_t scratch_off  = scratch_addr - raw_addr;
        const std::size_t avail_after  = (workspace_bytes > scratch_off) ? (workspace_bytes - scratch_off) : 0u;

        const bool use_split_radix =
            (max_keys > kTopK && mma && dsa_split_radix_fits(chunk, stride, workspace_bytes));
        int S = (!use_split_radix && max_keys > kTopK)
                    ? dsa_parallel_radix_shards(chunk, stride, workspace_bytes)
                    : 1;
        while (S > 1 && dsa_parallel_radix_scratch_bytes(chunk, S, kParallelRadixCompactCap) > avail_after) {
            --S;
        }
        int compact_cap = kParallelRadixCompactCap;
        if (S >= 2 &&
            dsa_parallel_radix_scratch_bytes(chunk, S, kParallelRadixCompactCapMax) <= avail_after) {
            compact_cap = kParallelRadixCompactCapMax;
        }

        // Use Head-Packed FP8 Tensor Core MMA for all decode/verify/batched sparse workloads
        // with max_keys > kHeadPackedMmaMinKeys (4096) and tree == nullptr (both S == 1 and S >= 2
        // share the exact same m16n8k32 + h=0..3 FMA order for 0-ULP consistency!).
        // For single-sequence 5 <= chunk <= 16 (e.g. T=16 @ 215K), load K strictly ONCE across all
        // queries in 48 CTAs (`use_multiq_mma`) so scores stay L2-resident and K bandwidth drops 4x!
        const bool use_headpacked_mma =
            (max_keys > kHeadPackedMmaMinKeys && !mma && tree == nullptr);
        const bool use_multiq_mma =
            use_headpacked_mma && (B == 1) && (chunk >= 5) && (chunk <= 16);
        const bool fused_hist =
            use_headpacked_mma && !use_multiq_mma && (S >= 2) &&
            (div_up((stride + 31) >> 5, S) * 32 <= 65535);

        std::int32_t* high_partials      = nullptr;
        DsaScorePos* eq_cand             = nullptr;
        ParallelRadixRowState* row_state = nullptr;
        ParallelRadixShardMeta* shard_meta = nullptr;
        if (S >= 2) {
            auto* sb = reinterpret_cast<std::uint8_t*>(scratch_addr);
            const std::size_t hp_bytes =
                align256(static_cast<std::size_t>(chunk) * S * kRadixHighBins * sizeof(std::int32_t));
            const std::size_t cp_bytes =
                align256(static_cast<std::size_t>(chunk) * compact_cap * sizeof(DsaScorePos));
            const std::size_t rs_bytes =
                align256(static_cast<std::size_t>(chunk) * sizeof(ParallelRadixRowState));
            high_partials = reinterpret_cast<std::int32_t*>(sb);
            eq_cand       = reinterpret_cast<DsaScorePos*>(sb + hp_bytes);
            row_state     = reinterpret_cast<ParallelRadixRowState*>(sb + hp_bytes + cp_bytes);
            shard_meta    = reinterpret_cast<ParallelRadixShardMeta*>(sb + hp_bytes + cp_bytes + rs_bytes);
        }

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
            } else if (use_multiq_mma) {
                const int score_s = std::min(48, std::max(1, (stride + 31) >> 5));
                CUDA_CHECK(pdl_launch(dsa_indexer_headpacked_mma_multiq_kernel<Sharded>,
                                      dim3(static_cast<unsigned int>(score_s)), dim3(128), 0,
                                      stream, q_fp8, w_eff, cache, positions, block_tables, base,
                                      chunk, score_s, tp_rank, scores, stride));
            } else if (use_headpacked_mma) {
                const int m_tiles = div_up(chunk, 4);
                if (fused_hist) {
                    const dim3 grid(static_cast<unsigned int>(m_tiles), static_cast<unsigned int>(S));
                    const auto hp_kernel = streaming
                        ? dsa_indexer_headpacked_mma_kernel<true, Sharded, true>
                        : dsa_indexer_headpacked_mma_kernel<false, Sharded, true>;
                    CUDA_CHECK(pdl_launch(hp_kernel, grid, dim3(128), 0, stream,
                                          q_fp8, w_eff, cache, positions, block_tables,
                                          max_pages_per_seq, T_per_seq, base, chunk, S, tp_rank,
                                          scores, stride, high_partials, counts_out));
                } else {
                    const int score_s = std::min(std::max(S, 48 / std::max(m_tiles, 1)),
                                                 std::max(1, (stride + 31) >> 5));
                    const dim3 grid(static_cast<unsigned int>(m_tiles),
                                    static_cast<unsigned int>(score_s));
                    const auto hp_kernel = streaming
                        ? dsa_indexer_headpacked_mma_kernel<true, Sharded, false>
                        : dsa_indexer_headpacked_mma_kernel<false, Sharded, false>;
                    CUDA_CHECK(pdl_launch(hp_kernel, grid, dim3(128), 0, stream,
                                          q_fp8, w_eff, cache, positions, block_tables,
                                          max_pages_per_seq, T_per_seq, base, chunk, score_s,
                                          tp_rank, scores, stride, nullptr, nullptr));
                }
            } else if (chunk >= 2) {
                // P1.2: Never isolate sequences into separate tiles (align_by_seq = false);
                // score_tiled's physical-page ballot loop shares prefix K loads across sequences!
                const dim3 grid(local_pages, div_up(chunk, kQueryTile));
                const auto tiled_kernel = streaming
                    ? dsa_indexer_score_tiled_kernel<true, Sharded>
                    : dsa_indexer_score_tiled_kernel<false, Sharded>;
                tiled_kernel<<<grid, 256, 0, stream>>>(
                    q_fp8, w_eff, cache, positions, block_tables, max_pages_per_seq, T_per_seq,
                    base, chunk, /*align_by_seq=*/false, tp_rank, tree, scores, stride);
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
        if (use_split_radix) {
            auto* partials = reinterpret_cast<std::uint16_t*>(
                scores + static_cast<std::size_t>(chunk) * stride);
            dsa_indexer_high_hist_kernel<Sharded><<<dim3(chunk, kRadixShards), kRadixThreads, 0, stream>>>(
                scores, stride, positions, base, tp_rank, partials);
            dsa_indexer_radix_topk_kernel<true, Sharded><<<chunk, kMaskThreads, 0, stream>>>(
                scores, stride, positions, base, tp_rank, selected_out, counts_out, pairs_out,
                partials);
        } else if (S >= 2) {
            if (!fused_hist) {
                dsa_radix_par_phase1_kernel<Sharded><<<dim3(S, chunk), kRadixThreads, 0, stream>>>(
                    scores, stride, positions, base, S, tp_rank, high_partials, counts_out,
                    pairs_out);
            }
            CUDA_CHECK(pdl_launch(dsa_radix_par_phase2_kernel<Sharded>, dim3(chunk),
                                  dim3(kRadixThreads), 0, stream,
                                  positions, base, S, tp_rank, high_partials, row_state,
                                  shard_meta));
            CUDA_CHECK(pdl_launch(dsa_radix_par_collect_kernel<Sharded>, dim3(S, chunk),
                                  dim3(kRadixThreads), 0, stream,
                                  scores, stride, positions, base, S, tp_rank, compact_cap,
                                  row_state, shard_meta, eq_cand, high_partials, pairs_out));
            CUDA_CHECK(pdl_launch(dsa_radix_par_finish_kernel<Sharded>, dim3(chunk),
                                  dim3(kRadixThreads), 0, stream,
                                  scores, stride, positions, base, S, tp_rank, compact_cap,
                                  row_state, shard_meta, eq_cand, high_partials, selected_out,
                                  pairs_out));
            CUDA_CHECK(pdl_launch(dsa_radix_par_overflow_emit_kernel<Sharded>, dim3(S, chunk),
                                  dim3(kRadixThreads), 0, stream,
                                  scores, stride, positions, base, S, tp_rank, compact_cap,
                                  row_state, shard_meta, selected_out, pairs_out));
        } else {
            dsa_indexer_radix_topk_kernel<false, Sharded><<<chunk, kRadixThreads, 0, stream>>>(
                scores, stride, positions, base, tp_rank, selected_out, counts_out, pairs_out,
                nullptr);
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
    CUDA_CHECK(pdl_launch(dsa_indexer_merge_topk_pairs_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(kRadixThreads), 0, stream, even_pairs, odd_pairs, positions,
                          selected_out, counts_out));
}

void dsa_indexer_reuse_update(const std::int32_t* positions, std::int32_t T,
                              std::int32_t* selected_inout, std::int32_t* counts_out,
                              cudaStream_t stream, const std::uint8_t* q_fp8, const float* w_eff,
                              const DsaIndexerCache* cache, const std::int32_t* block_tables,
                              std::int32_t max_pages_per_seq, std::int32_t T_per_seq,
                              std::int32_t q_rows) {
    if (T <= 0) return;
    const DsaIndexerCache c = cache ? *cache : DsaIndexerCache{};
    CUDA_CHECK(pdl_launch(dsa_indexer_reuse_update_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(256), 0, stream, positions, selected_inout, counts_out, q_fp8, w_eff,
                          c, block_tables, max_pages_per_seq, T_per_seq, q_rows));
}

void dsa_indexer_reuse_update_tree(const std::int32_t* positions, std::int32_t T,
                                   const SpecTreeDesc* tree, std::int32_t* selected_inout,
                                   std::int32_t* counts_out, cudaStream_t stream,
                                   const std::uint8_t* q_fp8, const float* w_eff,
                                   const DsaIndexerCache* cache, const std::int32_t* block_table,
                                   std::int32_t q_rows) {
    if (T <= 0) return;
    if (tree == nullptr) {
        dsa_indexer_reuse_update(positions, T, selected_inout, counts_out, stream, q_fp8, w_eff,
                                 cache, block_table, 0, T, q_rows);
        return;
    }
    const DsaIndexerCache c = cache ? *cache : DsaIndexerCache{};
    CUDA_CHECK(pdl_launch(dsa_indexer_reuse_update_tree_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(256), 0, stream, positions, tree, selected_inout, counts_out, q_fp8,
                          w_eff, c, block_table, q_rows));
}

}  // namespace chonkengine::kernels
