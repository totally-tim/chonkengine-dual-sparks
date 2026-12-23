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
    std::int32_t T_per_seq, std::int32_t row_base,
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

    const int seq_id = t / T_per_seq;
    const std::int32_t phys_page =
        block_tables ? block_tables[static_cast<std::int64_t>(seq_id) * max_pages_per_seq + page_idx]
                     : page_idx;
    const std::int64_t page_slot_base = static_cast<std::int64_t>(phys_page) * kDsaPageTokens;

    // 8 warps score the 64 keys in this page (8 keys per warp; 1 lane = 4 dims of 128).
    for (int off = warp; off < kDsaPageTokens; off += 8) {
        const std::int32_t key_pos = key_base + off;
        if (key_pos >= n_keys) break;

        const std::int64_t slot = page_slot_base + off;
        const float4 key = load_e4m3x4(cache.k_fp8 + slot * kIdxD + lane * 4);
        const int d = lane * 4;
        float score = 0.0f;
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
            scores_out[static_cast<std::int64_t>(local_t) * score_stride + key_pos] =
                score * cache.k_scale[slot];
        }
    }
}

static_assert(kIdxD == 32 * 4 && kDsaPageTokens == 8 * 8 && kQueryTile == 8);

__device__ __forceinline__ float dot4(float4 q, float4 k) {
    return fmaf(q.x, k.x, fmaf(q.y, k.y, fmaf(q.z, k.z, q.w * k.w)));
}

// One CTA per (logical page, eight queries). Each warp decodes four adjacent
// keys at a time and keeps them in registers across the queries using that page.
__global__ __launch_bounds__(256) void dsa_indexer_score_tiled_kernel(
    const std::uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
    DsaIndexerCache cache, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ block_tables, int max_pages_per_seq,
    int T_per_seq, int row_base, int chunk, float* __restrict__ scores_out, int score_stride) {
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int page     = blockIdx.x;
    const int key_base = page * kDsaPageTokens;
    const int local_t  = blockIdx.y * kQueryTile;
    const int rows     = min(kQueryTile, chunk - local_t);
    const int t        = row_base + local_t;

    // Lanes 0..7 describe the tile in every warp. Never touch the page table
    // of a padded/dense row or one whose history ends before this page.
    const int n = lane < rows ? positions[t + lane] + 1 : 0;
    const bool active = n > kTopK && key_base < n;
    unsigned remaining = __ballot_sync(kFullWarpMask, active);
    if (!remaining) return;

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
    const int physical = active && block_tables ? block_tables[table_offset + page] : page;
    __syncthreads();

    // Prefill has one group. In batched decode, even two different sequences
    // can share a prefix page. A different physical ID always starts a new group.
    while (remaining) {
        const int pp = __shfl_sync(kFullWarpMask, physical, __ffs(remaining) - 1);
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
                              ? load_e4m3x4(cache.k_fp8 + (slot + off + j) * kIdxD + lane * 4)
                              : float4{};
            }
            // warp_sum4 preserves the scalar XOR reduction tree for each key. Lanes
            // 0, 8, 16 and 24 own consecutive outputs, in the same head/FMA order.
            const int key = first + (lane >> 3);
            const bool writer = (lane & 7) == 0 && key < max_n;
            const float scale = writer ? cache.k_scale[slot + off + (lane >> 3)] : 0.0f;
#pragma unroll 1
            for (unsigned todo = group; todo; todo &= todo - 1) {
                const int r = __ffs(todo) - 1;
                const int count = __shfl_sync(kFullWarpMask, n, r);
                if (first >= count) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < kIdxH; ++h) {
                    const float4 q = s_q[r][h][lane];
                    const float dot = warp_sum4(dot4(q, keys[0]), dot4(q, keys[1]),
                                                dot4(q, keys[2]), dot4(q, keys[3]), lane);
                    if (dot > 0.0f) score = fmaf(s_w[r][h], dot, score);
                }
                if (writer && key < count) {
                    scores_out[static_cast<std::int64_t>(local_t + r) * score_stride + key] =
                        score * scale;
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2B. Blackwell FP8 Tensor Core Indexer Scorer (B == 1, logical chunk >= 16):
//     64 queries x consecutive logical pages per CTA (256 threads = 4x2 warps).
//     Uses mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 across all 4 heads
//     with resident Q and two alternating, independently mapped K pages.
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

__device__ __forceinline__ float stage_index_page(
    IndexPage& dest, const DsaIndexerCache& cache, const std::int32_t* block_table,
    int page, int max_n, int tid) {
    const int pp = block_table ? block_table[page] : page;
    const auto slot = static_cast<std::int64_t>(pp) * kDsaPageTokens;
    const int remaining = max_n - page * kDsaPageTokens;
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
    return key < remaining ? cache.k_scale[slot + key] : 0.0f;
}

__global__ __launch_bounds__(256, 2) void dsa_indexer_score_mma_kernel(
    const std::uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
    DsaIndexerCache cache, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ block_table, int row_base, int chunk, int pages_per_cta,
    float* __restrict__ scores_out, int score_stride) {
    const int first   = static_cast<int>(blockIdx.x) * pages_per_cta;
    const int local_t = static_cast<int>(blockIdx.y) * kMmaQueryTile;
    const int rows    = min(kMmaQueryTile, chunk - local_t);
    const int t0      = row_base + local_t;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    static_assert(kMmaQueryTile == 64 && kDsaPageTokens == 64 && kIdxH == 4 && kIdxD == 128);
    __shared__ IndexPage pages[2];
    __shared__ alignas(16) std::uint8_t sQ[kIdxH][kMmaQueryTile][kIdxD];
    static_assert(sizeof(pages) + sizeof(sQ) == 48 * 1024);
    auto& query = pages[1].rows;
    if (tid < kMmaQueryTile) {
        const int n = (tid < rows) ? positions[t0 + tid] + 1 : 0;
        query.n[tid] = n;
        const int warp_max = __reduce_max_sync(kFullWarpMask, n);
        if (lane == 0) query.max_n[warp] = warp_max;
    }
    __syncthreads();
    const int max_n = max(query.max_n[0], query.max_n[1]);
    if (max_n <= kTopK || first * kDsaPageTokens >= max_n) return;
    const int last = min(first + pages_per_cta, (min(max_n, score_stride) + 63) / 64);

    // Eight 16-byte Q vectors per thread, committed with the first K page.
#pragma unroll
    for (int i = tid; i < kMmaQueryTile * kIdxH * 8; i += 256) {
        const int qr = i >> 5;
        const int h  = (i >> 3) & 3;
        const int qc = (i & 7) * 16;
        const bool valid = query.n[qr] > kTopK;
        const auto offset = (static_cast<std::int64_t>(t0 + qr) * kIdxH + h) * kIdxD + qc;
        cp_async_zfill<16, Cache::cg>(&sQ[h][qr][idx_swiz128(qr, qc)],
                                      valid ? q_fp8 + offset : q_fp8, valid ? 16 : 0);
    }
    float scale = stage_index_page(pages[0], cache, block_table, first, max_n, tid);

    // 4 M-warps (16 queries/warp) x 2 N-warps (32 keys/warp).
    const int warp_m   = warp >> 1;
    const int warp_n   = warp & 1;
    const int group_id = lane >> 2;
    const int thr_in_g = lane & 3;
    const int qr0      = warp_m * 16 + group_id;
    const int qr1      = qr0 + 8;
    const int n0       = query.n[qr0];
    const int n1       = query.n[qr1];
    // Each group of four lanes owns one query pair and one weight per head.
    const auto w0 = static_cast<std::int64_t>(t0 + qr0) * kIdxH + thr_in_g;
    const auto w1 = static_cast<std::int64_t>(t0 + qr1) * kIdxH + thr_in_g;
    const float weight0 = n0 > kTopK ? w_eff[w0] : 0.0f;
    const float weight1 = n1 > kTopK ? w_eff[w1] : 0.0f;
    const bool aligned = (reinterpret_cast<std::uintptr_t>(scores_out) & (alignof(float2) - 1)) == 0;
#pragma unroll 1
    for (int page = first; page < last; ++page) {
        // Publish this bank and retire all readers of the opposite one
        // (including query.n on the first iteration) before restaging.
        cp_wait<0>();
        __syncthreads();
        const int bank = (page - first) & 1;
        const auto& keys = pages[bank].keys;
        const float next_scale = page + 1 < last
            ? stage_index_page(pages[bank ^ 1], cache, block_table, page + 1, max_n, tid)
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
                const int k_sub = ks * 32;
                const int c0    = k_sub + thr_in_g * 4;
                const int c1    = k_sub + 16 + thr_in_g * 4;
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

        const int key_base = page * kDsaPageTokens;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int kc0 = warp_n * 32 + nt * 8 + thr_in_g * 2;
            const int kc1 = kc0 + 1;
            const int kp0 = key_base + kc0;
            const int kp1 = key_base + kc1;
            const float ks0 = __shfl_sync(kFullWarpMask, scale, kc0 & 31);
            const float ks1 = __shfl_sync(kFullWarpMask, scale, kc1 & 31);
            if (n0 > kTopK) {
                float* dst0 = scores_out + static_cast<std::int64_t>(local_t + qr0) * score_stride + kp0;
                if (kp1 < n0) {
                    store_score_pair(dst0, score[nt][0] * ks0, score[nt][1] * ks1, aligned);
                } else if (kp0 < n0) {
                    dst0[0] = score[nt][0] * ks0;
                }
            }
            if (n1 > kTopK) {
                float* dst1 = scores_out + static_cast<std::int64_t>(local_t + qr1) * score_stride + kp0;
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

// The upper digit uses 16 KiB. Once selected, the first 1024 words are the
// next histogram and the following 2048 hold the compacted candidates.
constexpr int kRadixWarps = 8;
constexpr int kRadixThreads = kRadixWarps * 32;
constexpr int kMaskThreads = 512;
constexpr int kFineBins = 1 << 10;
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int first = Bins - 1 - tid * width;
    __syncthreads();
    int count = 0;
#pragma unroll
    for (int j = 0; j < width; ++j) count += s.hist[radix_slot(first - j)];
    const int through = radix_scan(count, lane);
    if (lane == 31) s.totals[warp] = through;
    __syncthreads();
    const int prior = __reduce_add_sync(kFullWarpMask, lane < warp ? s.totals[lane] : 0);
    const int before = prior + through - count;
    const unsigned owners = __ballot_sync(kFullWarpMask, before < rank && rank <= before + count);
    if (owners) {
        // Only the owning warp visits the individual bins in its winning group.
        const int owner = __ffs(owners) - 1;
        const int bin = __shfl_sync(kFullWarpMask, first, owner) - lane;
        const int left = rank - __shfl_sync(kFullWarpMask, before, owner);
        const int hits = lane < width ? s.hist[radix_slot(bin)] : 0;
        const int above = radix_scan(hits, lane) - hits;
        if (above < left && left <= above + hits) s.choice = make_int3(bin, left - above, hits);
    }
    __syncthreads();
    return s.choice;
}

// Count disjoint stripes of 256 keys. Positive zero and its neighboring
// subnormals cost one shared atomic per warp. Negative zero stays distinct.
template <int Shards>
__device__ __forceinline__ void radix_high(const float* row, int n, int shard, int* hist, int tid) {
    constexpr int hot = 0x800;
    const int lane = tid & 31;
#pragma unroll
    for (int i = tid; i < kRadixHighBins; i += kRadixThreads) hist[i] = 0;
    __syncthreads();
    int plateau = 0;
#pragma unroll 4
    for (int base = shard * kRadixThreads + (tid & ~31); base < n; base += Shards * kRadixThreads) {
        const int i = base + lane;
        const int bin = i < n ? static_cast<int>(float_to_sortable_u32(row[i]) >> 20) : -1;
        plateau += bin == hot;
        radix_add(hist, bin == hot ? -1 : bin, lane);
    }
    plateau = __reduce_add_sync(kFullWarpMask, plateau);
    if (lane == 0 && plateau) atomicAdd(&hist[radix_slot(hot)], plateau);
}

__global__ __launch_bounds__(kRadixThreads) void dsa_indexer_high_hist_kernel(
    const float* __restrict__ scores, int stride, const std::int32_t* __restrict__ positions,
    int row_base, std::uint16_t* __restrict__ partials) {
    const int row = blockIdx.x;
    const int shard = blockIdx.y;
    const int n = positions[row_base + row] + 1;
    if (n <= kTopK) return;
    // Each partial fits in 16 bits, including a constant row of 65,536 keys.
    // The merge below always accumulates the three counts in 32 bits.
    static_assert(((kRadixMaskKeys + kRadixThreads * kRadixShards - 1) /
                   (kRadixThreads * kRadixShards)) * kRadixThreads < 65536);
    __shared__ int hist[kRadixHighBins];
    const int tid = threadIdx.x;
    radix_high<kRadixShards>(scores + static_cast<std::int64_t>(row) * stride, n, shard, hist, tid);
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

__device__ __forceinline__ void radix_scatter_masks(
    RadixScratch& s, const RadixMasks& masks, int groups, int rank, int* out, int tid) {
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
        const int b = radix_slot(word);
        gt_bits[j] = word < groups ? masks.above[b] : 0;
        eq_bits[j] = word < groups ? masks.equal[b] : 0;
        // Fewer than kTopK strict winners exist, so the two prefix sums
        // fit in one integer and cannot carry into each other.
        count += __popc(gt_bits[j]) + kTopK * __popc(eq_bits[j]);
    }
    const int through = radix_scan(count, lane);
    if (lane == 31) s.totals[warp] = through;
    __syncthreads();
    const int prior = __reduce_add_sync(kFullWarpMask, lane < warp ? s.totals[lane] : 0);
    const unsigned before = prior + through - count;
    int gt = before % kTopK;
    int eq = kTopK - rank + before / kTopK;
    // The histogram and candidates are dead. Stage IDs here for contiguous
    // stores even when strict winners are sparse and widely separated.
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
    for (int i = tid; i < kTopK; i += kMaskThreads) out[i] = s.hist[i];
}

template <bool Split>
__global__ __launch_bounds__(Split ? kMaskThreads : kRadixThreads) void dsa_indexer_radix_topk_kernel(
    const float* __restrict__ scores, std::int32_t score_stride,
    const std::int32_t* __restrict__ positions, std::int32_t row_base,
    std::int32_t* __restrict__ selected_out, std::int32_t* __restrict__ counts_out,
    const std::uint16_t* __restrict__ partials) {
    constexpr int threads = Split ? kMaskThreads : kRadixThreads;
    constexpr int warps = threads / 32;
    const int local_t = blockIdx.x;
    const int t       = row_base + local_t;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int n       = positions[t] + 1;
    if (tid == 0) counts_out[t] = min(max(n, 0), kTopK);
    if (n <= kTopK) return;

    const float* row = scores + static_cast<std::int64_t>(local_t) * score_stride;
    __shared__ RadixScratch s;
    __shared__ RadixMasks masks;
    if (tid == 0) {
        s.inserted = 0;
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
        radix_high<1>(row, n, 0, s.hist, tid);
    }
    const int3 high = radix_choose<kRadixHighBins, threads>(s, kTopK, tid);
    unsigned prefix = static_cast<unsigned>(high.x) << 20;
    int rank = high.y;

    // A candidate keeps its original position (or source warp on the
    // rescan path). Atomic compaction order never determines output order.
    const int groups = (n + 31) / 32;
    const int begin  = (warp * groups / warps) * 32;
    const int end    = min(((warp + 1) * groups / warps) * 32, n);
    const unsigned lower = (1u << lane) - 1u;
    const bool compact = high.z <= kTopK;
    int* candidates = s.hist + kFineBins;
    int greater = 0, equal = 0;
    unsigned lo = kSuffixMask, hi = 0;
    // On overflow, collect the middle histogram during this scan. Delay
    // counting digit zero until the warp exits to avoid serializing on +0.
    if (!compact) radix_clear_fine<threads>(s, tid);
    int zeros = 0;
    for (int base = begin; base < end; base += 32) {
        const int i = base + lane;
        const auto key = i < end ? float_to_sortable_u32(row[i]) : 0u;
        const unsigned upper = key & ~kSuffixMask;
        const bool hit = i < end && upper == prefix;
        greater += upper > prefix;
        const unsigned suffix = key & kSuffixMask;
        const unsigned active = __ballot_sync(kFullWarpMask, hit);
        if constexpr (Split) {
            const unsigned above = __ballot_sync(kFullWarpMask, upper > prefix);
            if (lane == 0) {
                const int b = radix_slot(base >> 5);
                masks.above[b] = above;
                masks.equal[b] = compact ? 0u : active;
            }
        }
        if (compact) {
            if (active) {
                int start = lane == 0 ? atomicAdd(&s.inserted, __popc(active)) : 0;
                start = __shfl_sync(kFullWarpMask, start, 0);
                if (hit) {
                    const int index = start + __popc(active & lower);
                    if constexpr (Split) {
                        candidates[index] = suffix;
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
        lo = __reduce_min_sync(kFullWarpMask, lo);
        hi = __reduce_max_sync(kFullWarpMask, hi);
        zeros = __reduce_add_sync(kFullWarpMask, zeros);
        if (lane == 0) {
            if (zeros) atomicAdd(&s.hist[0], zeros);
            atomicMin(&s.min_suffix, lo);
            atomicMax(&s.max_suffix, hi);
        }
    }
    __syncthreads();

    if (!compact && s.min_suffix == s.max_suffix) {
        // An oversized exact tie needs no further digits. Retain the high
        // pass counts and let the ordered scatter truncate the plateau.
        prefix |= s.min_suffix;
    } else {
        // All threads agree on the source. Only overflow can read the
        // original row here, and its middle histogram is already complete.
#pragma unroll
        for (int shift = 10; shift >= 0; shift -= 10) {
            if (compact || shift == 0) {
                radix_clear_fine<threads>(s, tid);
                const int limit = compact ? high.z : n;
                for (int base = warp * 32; base < limit; base += threads) {
                    const int i = base + lane;
                    int digit = -1;
                    if (i < limit) {
                        const unsigned key = compact ? (candidates[i] & kSuffixMask)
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
                    const int b = radix_slot(pos >> 5);
                    atomicOr(c > cutoff ? &masks.above[b] : &masks.equal[b], 1u << (pos & 31));
                }
            } else {
                // A mixed overflow bin needs a fresh pair of masks after refinement.
                for (int base = begin; base < end; base += 32) {
                    const int i = base + lane;
                    const auto key = i < end ? float_to_sortable_u32(row[i]) : 0u;
                    const unsigned gt = __ballot_sync(kFullWarpMask, i < end && key > prefix);
                    const unsigned eq = __ballot_sync(kFullWarpMask, i < end && key == prefix);
                    if (lane == 0) {
                        const int b = radix_slot(base >> 5);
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
    auto* out = selected_out + static_cast<std::int64_t>(t) * kTopK;
    if constexpr (Split) {
        radix_scatter_masks(s, masks, groups, rank, out, tid);
    } else {
        greater = __reduce_add_sync(kFullWarpMask, greater);
        equal = __reduce_add_sync(kFullWarpMask, equal);
        if (lane == 0) s.sizes[warp] = make_int2(greater, equal);
        __syncthreads();

        // Strict winners first, then the earliest 'rank' ties. Each ballot consumes
        // 32 consecutive positions, so no atomics or cross-warp barriers are needed.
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
            const int i = base + lane;
            const auto key = i < end ? float_to_sortable_u32(row[i]) : 0u;
            const unsigned strict = __ballot_sync(kFullWarpMask, i < end && key > prefix);
            const unsigned ties   = __ballot_sync(kFullWarpMask, i < end && key == prefix);
            if (i < end && key > prefix) out[gt + __popc(strict & lower)] = i;
            const int dst = eq + __popc(ties & lower);
            if (i < end && key == prefix && dst < kTopK) out[dst] = i;
            gt += __popc(strict);
            eq += __popc(ties);
        }
    }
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
                            const std::int32_t* block_table) {
    dsa_indexer_score_topk_batched(q_fp8, w_eff, cache, positions, block_table, 0, 1, T, max_keys,
                                   workspace, workspace_bytes, selected_out, counts_out, stream);
}

void dsa_indexer_score_topk_batched(const std::uint8_t* q_fp8, const float* w_eff,
                                    const DsaIndexerCache& cache, const std::int32_t* positions,
                                    const std::int32_t* block_tables, std::int32_t max_pages_per_seq,
                                    std::int32_t B, std::int32_t T_per_seq, std::int32_t max_keys,
                                    void* workspace, std::size_t workspace_bytes,
                                    std::int32_t* selected_out, std::int32_t* counts_out,
                                    cudaStream_t stream) {
    if (B <= 0 || T_per_seq <= 0) return;
    const int T = B * T_per_seq;
    const int pages = div_up(std::max(max_keys, 1), kDsaPageTokens);
    const int stride = pages * kDsaPageTokens;
    const auto plan = dsa_score_plan(T, stride, workspace_bytes, B == 1);
    auto* scores = static_cast<float*>(workspace);
    if (max_keys > kTopK && (!scores || plan.capacity == 0)) {
        throw std::invalid_argument("DSA score workspace too small");
    }
    for (int base = 0; base < T;) {
        const bool mma = base < plan.mma_rows;
        const int chunk = std::min(plan.capacity, (mma ? plan.mma_rows : T) - base);
        if (max_keys > kTopK) {
            if (mma) {
                const int tiles = div_up(chunk, kMmaQueryTile);
                const int pages_per_cta = dsa_score_pages_per_cta(pages, tiles);
                const dim3 grid(div_up(pages, pages_per_cta), tiles);
                dsa_indexer_score_mma_kernel<<<grid, 256, 0, stream>>>(
                    q_fp8, w_eff, cache, positions, block_tables, base, chunk, pages_per_cta,
                    scores, stride);
            } else if (chunk >= 4) {
                const dim3 grid(pages, div_up(chunk, kQueryTile));
                dsa_indexer_score_tiled_kernel<<<grid, 256, 0, stream>>>(
                    q_fp8, w_eff, cache, positions, block_tables, max_pages_per_seq, T_per_seq,
                    base, chunk, scores, stride);
            } else {
                dsa_indexer_score_kernel<<<dim3(pages, chunk), 256, 0, stream>>>(
                    q_fp8, w_eff, cache, positions, block_tables, max_pages_per_seq, T_per_seq,
                    base, scores, stride);
            }
        }
        if (mma && dsa_split_radix_fits(chunk, stride, workspace_bytes)) {
            auto* partials = reinterpret_cast<std::uint16_t*>(
                scores + static_cast<std::size_t>(chunk) * stride);
            dsa_indexer_high_hist_kernel<<<dim3(chunk, kRadixShards), kRadixThreads, 0, stream>>>(
                scores, stride, positions, base, partials);
            dsa_indexer_radix_topk_kernel<true><<<chunk, kMaskThreads, 0, stream>>>(
                scores, stride, positions, base, selected_out, counts_out, partials);
        } else {
            dsa_indexer_radix_topk_kernel<false><<<chunk, kRadixThreads, 0, stream>>>(
                scores, stride, positions, base, selected_out, counts_out, nullptr);
        }
        base += chunk;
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
