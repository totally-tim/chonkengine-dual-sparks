// TP=2 col-parallel lm_head local Top-K extraction (up to K=128 target / K=32 draft),
// exact full-shard online softmax (max_logit, sum_exp), optional FR-Spec id_map[],
// and bit-identical merged Top-K sampling. Zero-host-sync, deterministic, CUDA-graph capturable.

#include "core/device.h"
#include "kernels/common/pdl.cuh"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <math_constants.h>
#include <stdexcept>
#include <string>

namespace chonkengine::kernels {
namespace {

constexpr int kLocalTopKThreads = 256;
constexpr int kLocalTopKWarps   = kLocalTopKThreads / 32;

inline std::int32_t choose_local_topk_splits(std::int32_t T, std::int32_t V_local,
                                             const unsigned long long* split_ws) noexcept {
    if (split_ws == nullptr || T <= 0 || T > 24 || V_local < 4096) return 1;
    std::int32_t splits = 1;
    if (T == 1) splits = 32;
    else if (T <= 3) splits = 16;
    else if (T <= 8) splits = 8;
    else if (T <= 16) splits = 4;
    else splits = 2;
    // Keep at least 1024 elements per split so every CTA does useful work.
    while (splits > 1 && V_local / splits < 1024) splits >>= 1;
    return splits;
}

__device__ __forceinline__ unsigned long long entry_to_key(LocalTopKEntry e) {
    if (e.token_id < 0 || e.token_id == INT_MAX || ::isnan(e.logit)) return 0ull;
    return sampling_sort_key(e.logit, e.token_id);
}

// Bit-exact fast online softmax update: skips __expf whenever exp((x - max_logit) / T)
// strictly underflows to 0.0f in IEEE FP32 (e^-110 < 1.7e-48 << 1.4e-45 min subnormal),
// avoiding >99% of __expf calls on screened -1e30f logits with zero numerical delta.
__device__ __forceinline__ void fast_lse_add(LocalTopKStats& st, float x, float inv_t) {
    if (st.sum_exp > 0.0f && (x - st.max_logit) * inv_t <= -110.0f) return;
    sampling_lse_add(st, x, inv_t);
}

// -----------------------------------------------------------------------------
// General head_local_topk kernel (supports K <= 32 fast 1-reg/lane and K <= 128 4-reg/lane,
// optional id_map[], optional masks in linear & tree modes, and exact online softmax stats_out).
// -----------------------------------------------------------------------------
template <bool Batched, bool SplitOut, bool TreeMode, bool UseTop128>
__global__ __launch_bounds__(kLocalTopKThreads) void head_local_topk_kernel(
    const float* __restrict__ logits, std::int32_t V_local, std::int32_t vocab_offset,
    std::int32_t K, std::int32_t num_splits, const SamplingConfig* __restrict__ cfgs,
    const std::uint32_t* __restrict__ token_counts_single,
    const std::uint32_t* const* __restrict__ token_counts_per_row,
    LocalTopKEntry* __restrict__ out_topk, unsigned long long* __restrict__ split_ws,
    const std::int32_t* __restrict__ drafts, std::int32_t verify_width,
    const std::uint32_t* __restrict__ logit_masks,
    const std::int32_t* __restrict__ mask_row_indices, std::int32_t mask_stride_words,
    const SpecTreeDesc* __restrict__ tree, const std::int32_t* __restrict__ id_map,
    LocalTopKStats* __restrict__ stats_out, LocalTopKStats* __restrict__ split_stats_ws) {
    constexpr int kCapStride = UseTop128 ? kSamplerCandidateCap : 32;
    const int split_id       = SplitOut ? static_cast<int>(blockIdx.x) : 0;
    const int t              = SplitOut ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int warp           = static_cast<int>(threadIdx.x) >> 5;
    const int lane           = static_cast<int>(threadIdx.x) & 31;

    pdl_trigger();
    pdl_wait();
    logits               = pdl_coherent(logits);
    cfgs                 = pdl_coherent(cfgs);
    token_counts_single  = pdl_coherent(token_counts_single);
    token_counts_per_row = pdl_coherent(token_counts_per_row);
    drafts               = pdl_coherent(drafts);
    logit_masks          = pdl_coherent(logit_masks);
    mask_row_indices     = pdl_coherent(mask_row_indices);
    id_map               = pdl_coherent(id_map);
    if constexpr (TreeMode) {
        tree = pdl_coherent(tree);
    }

    const SamplingConfig* cfg_ptr = (cfgs == nullptr) ? nullptr : (Batched ? (cfgs + t) : cfgs);
    const float pres              = cfg_ptr != nullptr ? cfg_ptr->presence_penalty : 0.0f;
    const float freq              = cfg_ptr != nullptr ? cfg_ptr->frequency_penalty : 0.0f;
    const float temp              = cfg_ptr != nullptr ? cfg_ptr->temperature : 0.0f;
    const bool penalties          = cfg_ptr && cfg_ptr->uses_token_counts();
    const bool want_stats =
        ((SplitOut ? (split_stats_ws != nullptr) : (stats_out != nullptr)) && (temp > 0.0f));
    const float inv_t = want_stats ? (1.0f / temp) : 0.0f;

    const std::uint32_t* counts_u32 = nullptr;
    const std::int32_t* counts_i32  = nullptr;
    if (penalties) {
        if constexpr (Batched) {
            counts_u32 = token_counts_per_row != nullptr ? token_counts_per_row[t] : nullptr;
        } else {
            counts_u32 = token_counts_single;
        }
        if (counts_u32 == nullptr && cfg_ptr != nullptr) {
            counts_i32 = cfg_ptr->token_counts;
        }
    }

    const std::int32_t mask_idx =
        (logit_masks == nullptr) ? -1 : (mask_row_indices != nullptr ? mask_row_indices[t] : t);
    const std::uint32_t* row_mask =
        (mask_idx >= 0 && mask_stride_words > 0)
            ? (logit_masks + static_cast<std::size_t>(mask_idx) * mask_stride_words)
            : nullptr;

    int col = 0;
    std::int32_t tree_overlay[kSpecTreeMaxDepth];
    if constexpr (TreeMode) {
        if (penalties && tree != nullptr && t < tree->num_nodes) {
            const int d = tree->depth[t];
            col         = (d > 0 && d < kSpecTreeMaxDepth) ? d : 0;
            for (int dd = 1; dd <= col; ++dd) {
                tree_overlay[dd - 1] = tree->tokens[tree->ancestors[t][dd]];
            }
        }
    } else {
        col = drafts && penalties ? t % verify_width : 0;
    }
    const int cap              = V_local < K ? V_local : K;
    const float* const row_ptr = logits + static_cast<std::int64_t>(t) * V_local;

    const int split_len =
        SplitOut ? ((((V_local + num_splits - 1) / num_splits) + 31) & ~31) : V_local;
    const int v_begin = SplitOut ? (split_id * split_len) : 0;
    const int v_end   = SplitOut ? min(V_local, v_begin + split_len) : V_local;

    auto adjust_penalty = [&](float x, int global_id) -> float {
        if (::isnan(x)) return -CUDART_INF_F;
        std::uint32_t cnt = 0u;
        if (counts_u32 != nullptr) {
            cnt = counts_u32[global_id];
        } else if (counts_i32 != nullptr) {
            cnt = static_cast<std::uint32_t>(counts_i32[global_id]);
        }
        if constexpr (TreeMode) {
            for (int j = 0; j < col; ++j) cnt += tree_overlay[j] == global_id;
        } else {
            for (int j = 0; j < col; ++j) cnt += drafts[t - col + j] == global_id;
        }
        return apply_token_penalties(x, *cfg_ptr, static_cast<int>(cnt));
    };

    const bool vec_ok =
        ((V_local & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(row_ptr) & 15u) == 0u);
    const bool has_filter = (cfg_ptr != nullptr && cfg_ptr->target_filter.size != 0);
    // When stats are needed with penalties, every token's penalized logit contributes to Z_full,
    // so skip the raw-logit threshold pre-filter (zero cost when penalties are off!).
    const bool prefilter_ok =
        (!penalties || (!want_stats && pres >= 0.0f && freq >= 0.0f &&
                        cfg_ptr->repetition_penalty >= 1.0f));

    unsigned long long top32  = 0ull;
    WarpTop128 top128         = warp_top128_zero();
    unsigned long long thresh = 0ull;
    float thresh_f            = -CUDART_INF_F;
    LocalTopKStats lse        = sampling_lse_zero();

    auto ingest_key = [&](unsigned long long key) {
        if (__any_sync(0xffffffffu, key > thresh)) {
            if constexpr (UseTop128) {
                top128 = warp_top128_merge_from32(top128, key, cap, lane);
                thresh = warp_top128_get(top128, cap - 1, lane);
            } else {
                top32  = sampling_warp_merge_top32_from32(top32, key, cap, lane);
                thresh = __shfl_sync(0xffffffffu, top32, cap - 1);
            }
            thresh_f = (thresh == 0ull) ? -CUDART_INF_F : sampling_key_float(thresh);
        }
    };

    if (vec_ok && prefilter_ok && row_mask == nullptr && !has_filter && id_map == nullptr) {
        constexpr int kWarpFloats  = 128;                          // 32 lanes * 4 floats
        constexpr int kBlockFloats = kLocalTopKWarps * kWarpFloats; // 1024 floats
        for (int base = v_begin + warp * kWarpFloats; base < v_end; base += kBlockFloats) {
            const int v0      = base + lane * 4;
            const bool active = (v0 < v_end);
            const float4 fv   = active ? *reinterpret_cast<const float4*>(row_ptr + v0)
                                       : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F,
                                                     -CUDART_INF_F);
            if (want_stats && active) {
                fast_lse_add(lse, fv.x, inv_t);
                fast_lse_add(lse, fv.y, inv_t);
                fast_lse_add(lse, fv.z, inv_t);
                fast_lse_add(lse, fv.w, inv_t);
            }
            const float max4 = fmaxf(fmaxf(fv.x, fv.y), fmaxf(fv.z, fv.w));
            const bool hit   = active && ((thresh == 0ull) || (thresh_f == -CUDART_INF_F) ||
                                        (max4 >= thresh_f));
            if (__any_sync(0xffffffffu, hit)) {
                const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    unsigned long long key = 0ull;
                    if (active) {
                        const int gid = vocab_offset + v0 + c;
                        const float x = penalties
                                            ? adjust_penalty(vals[c], gid)
                                            : (::isnan(vals[c]) ? -CUDART_INF_F : vals[c]);
                        key           = sampling_sort_key(x, gid);
                    }
                    ingest_key(key);
                }
            }
        }
    } else {
        for (int chunk = v_begin + warp * 32; chunk < v_end; chunk += kLocalTopKThreads) {
            const std::uint32_t word_mask =
                (row_mask != nullptr) ? row_mask[chunk >> 5] : 0xFFFFFFFFu;
            if (word_mask == 0u) continue;
            const int v            = chunk + lane;
            unsigned long long key = 0ull;
            if (v < v_end && ((word_mask >> lane) & 1u) != 0u) {
                const int global_id = id_map != nullptr ? id_map[v] : (vocab_offset + v);
                if (!has_filter || target_token_allowed(cfg_ptr->target_filter, global_id)) {
                    const float raw = row_ptr[v];
                    const float x   = penalties ? adjust_penalty(raw, global_id)
                                                : (::isnan(raw) ? -CUDART_INF_F : raw);
                    if (want_stats) sampling_lse_add(lse, x, inv_t);
                    key = sampling_sort_key(x, global_id);
                }
            }
            ingest_key(key);
        }
    }

    __shared__ unsigned long long smem[kLocalTopKWarps][kCapStride];
    __shared__ LocalTopKStats lse_warp[kLocalTopKWarps];
    if constexpr (UseTop128) {
#pragma unroll
        for (int r = 0; r < 4; ++r) smem[warp][r * 32 + lane] = top128.k[r];
    } else {
        smem[warp][lane] = top32;
    }
    const LocalTopKStats block_lse =
        want_stats ? sampling_lse_block_reduce(lse, inv_t, lse_warp) : sampling_lse_zero();
    __syncthreads();

    if (warp == 0) {
        if constexpr (UseTop128) {
            WarpTop128 merged;
#pragma unroll
            for (int r = 0; r < 4; ++r) merged.k[r] = smem[0][r * 32 + lane];
#pragma unroll
            for (int w = 1; w < kLocalTopKWarps; ++w) {
                WarpTop128 cand;
#pragma unroll
                for (int r = 0; r < 4; ++r) cand.k[r] = smem[w][r * 32 + lane];
                merged = warp_top128_merge(merged, cand, lane);
            }
            if constexpr (SplitOut) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    split_ws[(static_cast<std::size_t>(t) * num_splits + split_id) * kCapStride +
                             r * 32 + lane] = merged.k[r];
                }
            } else {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int idx = r * 32 + lane;
                    if (idx < K) {
                        LocalTopKEntry entry;
                        if (idx < V_local && merged.k[r] != 0ull) {
                            entry.logit    = sampling_key_float(merged.k[r]);
                            entry.token_id = sampling_key_index(merged.k[r]);
                        } else {
                            entry.logit    = -CUDART_INF_F;
                            entry.token_id = INT_MAX;
                        }
                        out_topk[static_cast<std::size_t>(t) * K + idx] = entry;
                    }
                }
            }
        } else {
            unsigned long long merged = smem[0][lane];
#pragma unroll
            for (int w = 1; w < kLocalTopKWarps; ++w) {
                merged = sampling_warp_merge_top32(merged, smem[w][lane], lane);
            }
            if constexpr (SplitOut) {
                split_ws[(static_cast<std::size_t>(t) * num_splits + split_id) * kCapStride +
                         lane] = merged;
            } else {
                if (lane < K) {
                    LocalTopKEntry entry;
                    if (lane < V_local && merged != 0ull) {
                        entry.logit    = sampling_key_float(merged);
                        entry.token_id = sampling_key_index(merged);
                    } else {
                        entry.logit    = -CUDART_INF_F;
                        entry.token_id = INT_MAX;
                    }
                    out_topk[static_cast<std::size_t>(t) * K + lane] = entry;
                }
            }
        }
        if (lane == 0) {
            if constexpr (SplitOut) {
                if (split_stats_ws != nullptr) {
                    split_stats_ws[static_cast<std::size_t>(t) * num_splits + split_id] = block_lse;
                }
            } else {
                if (stats_out != nullptr) stats_out[t] = block_lse;
            }
        }
    }
}

template <bool Batched, bool UseTop128>
__global__ __launch_bounds__(256) void head_local_topk_merge_kernel(
    const unsigned long long* __restrict__ split_ws,
    const LocalTopKStats* __restrict__ split_stats_ws, std::int32_t V_local, std::int32_t K,
    std::int32_t num_splits, const SamplingConfig* __restrict__ cfgs,
    LocalTopKEntry* __restrict__ out_topk, LocalTopKStats* __restrict__ stats_out) {
    constexpr int kCapStride = UseTop128 ? kSamplerCandidateCap : 32;
    const int t              = static_cast<int>(blockIdx.x);
    const int warp           = static_cast<int>(threadIdx.x) >> 5;
    const int lane           = static_cast<int>(threadIdx.x) & 31;

    pdl_trigger();
    pdl_wait();
    split_ws       = pdl_coherent(split_ws);
    split_stats_ws = pdl_coherent(split_stats_ws);
    cfgs           = pdl_coherent(cfgs);

    const unsigned long long* row_splits =
        split_ws + static_cast<std::size_t>(t) * num_splits * kCapStride;

    __shared__ unsigned long long smem[8][kCapStride];
    if constexpr (UseTop128) {
        WarpTop128 top128 = warp_top128_zero();
        for (int s = warp; s < num_splits; s += 8) {
            WarpTop128 cand;
#pragma unroll
            for (int r = 0; r < 4; ++r) cand.k[r] = row_splits[s * kCapStride + r * 32 + lane];
            top128 = warp_top128_merge(top128, cand, lane);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) smem[warp][r * 32 + lane] = top128.k[r];
    } else {
        unsigned long long top32 = 0ull;
        for (int s = warp; s < num_splits; s += 8) {
            top32 = sampling_warp_merge_top32(top32, row_splits[s * kCapStride + lane], lane);
        }
        smem[warp][lane] = top32;
    }
    __syncthreads();

    if (warp == 0) {
        if constexpr (UseTop128) {
            WarpTop128 merged;
#pragma unroll
            for (int r = 0; r < 4; ++r) merged.k[r] = smem[0][r * 32 + lane];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                WarpTop128 cand;
#pragma unroll
                for (int r = 0; r < 4; ++r) cand.k[r] = smem[w][r * 32 + lane];
                merged = warp_top128_merge(merged, cand, lane);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int idx = r * 32 + lane;
                if (idx < K) {
                    LocalTopKEntry entry;
                    if (idx < V_local && merged.k[r] != 0ull) {
                        entry.logit    = sampling_key_float(merged.k[r]);
                        entry.token_id = sampling_key_index(merged.k[r]);
                    } else {
                        entry.logit    = -CUDART_INF_F;
                        entry.token_id = INT_MAX;
                    }
                    out_topk[static_cast<std::size_t>(t) * K + idx] = entry;
                }
            }
        } else {
            unsigned long long merged = smem[0][lane];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                merged = sampling_warp_merge_top32(merged, smem[w][lane], lane);
            }
            if (lane < K) {
                LocalTopKEntry entry;
                if (lane < V_local && merged != 0ull) {
                    entry.logit    = sampling_key_float(merged);
                    entry.token_id = sampling_key_index(merged);
                } else {
                    entry.logit    = -CUDART_INF_F;
                    entry.token_id = INT_MAX;
                }
                out_topk[static_cast<std::size_t>(t) * K + lane] = entry;
            }
        }

        if (stats_out != nullptr) {
            const SamplingConfig* cfg_ptr =
                (cfgs == nullptr) ? nullptr : (Batched ? (cfgs + t) : cfgs);
            const float temp = cfg_ptr != nullptr ? cfg_ptr->temperature : 0.0f;
            LocalTopKStats st = sampling_lse_zero();
            if (split_stats_ws != nullptr && temp > 0.0f) {
                const float inv_t = 1.0f / temp;
                const LocalTopKStats* row_st =
                    split_stats_ws + static_cast<std::size_t>(t) * num_splits;
                for (int s = lane; s < num_splits; s += 32) {
                    st = sampling_lse_merge(st, row_st[s], inv_t);
                }
                st = sampling_lse_warp_reduce(st, inv_t);
            }
            if (lane == 0) stats_out[t] = st;
        }
    }
}

template <bool Batched>
__global__ __launch_bounds__(32) void head_sample_from_merged_topk_kernel(
    const LocalTopKEntry* __restrict__ local_topk, const LocalTopKEntry* __restrict__ peer_topk,
    const LocalTopKStats* __restrict__ local_stats, const LocalTopKStats* __restrict__ peer_stats,
    std::int32_t K, const SamplingConfig* __restrict__ cfgs, std::uint64_t seed_single,
    const std::uint64_t* __restrict__ seeds_per_row,
    const std::uint64_t* __restrict__ step_counters, std::int32_t* __restrict__ sampled_tokens,
    float* __restrict__ sampled_probs) {
    const int t            = static_cast<int>(blockIdx.x);
    const int lane         = static_cast<int>(threadIdx.x);
    const std::size_t base = static_cast<std::size_t>(t) * K;

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];

    if (K <= 32) {
        const unsigned long long k_local =
            (lane < K) ? entry_to_key(local_topk[base + lane]) : 0ull;
        unsigned long long merged = sampling_warp_sort32_desc(k_local, lane);
        if (peer_topk != nullptr) {
            const unsigned long long k_peer =
                (lane < K) ? entry_to_key(peer_topk[base + lane]) : 0ull;
            merged = sampling_warp_merge_top32(merged, sampling_warp_sort32_desc(k_peer, lane), lane);
        }
        if (lane < K) {
            if (merged != 0ull) {
                cand_val[lane] = sampling_key_float(merged);
                cand_idx[lane] = sampling_key_index(merged);
            } else {
                cand_val[lane] = -CUDART_INF_F;
                cand_idx[lane] = -1;
            }
        }
    } else {
        WarpTop128 merged = warp_top128_zero();
        for (int off = 0; off < K; off += 32) {
            const int idx            = off + lane;
            const unsigned long long kl = (idx < K) ? entry_to_key(local_topk[base + idx]) : 0ull;
            merged = warp_top128_merge_sorted32(merged, sampling_warp_sort32_desc(kl, lane), lane);
        }
        if (peer_topk != nullptr) {
            for (int off = 0; off < K; off += 32) {
                const int idx = off + lane;
                const unsigned long long kp =
                    (idx < K) ? entry_to_key(peer_topk[base + idx]) : 0ull;
                merged =
                    warp_top128_merge_sorted32(merged, sampling_warp_sort32_desc(kp, lane), lane);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = r * 32 + lane;
            if (idx < K) {
                if (merged.k[r] != 0ull) {
                    cand_val[idx] = sampling_key_float(merged.k[r]);
                    cand_idx[idx] = sampling_key_index(merged.k[r]);
                } else {
                    cand_val[idx] = -CUDART_INF_F;
                    cand_idx[idx] = -1;
                }
            }
        }
    }
    __syncwarp();

    if (lane != 0) return;

    SamplingConfig cfg{};
    if (cfgs != nullptr) {
        cfg = Batched ? cfgs[t] : *cfgs;
    }

    int n = K;
    if (cfg.top_k > 0 && cfg.top_k < n) n = cfg.top_k;
    while (n > 1 && cand_idx[n - 1] < 0) --n;

    if (!(cfg.temperature > 0.0f) || n <= 1 || !::isfinite(cand_val[0])) {
        sampled_tokens[t] = cand_idx[0];
        if (sampled_probs != nullptr) sampled_probs[t] = 1.0f;
        return;
    }

    const float full_z = sampling_full_z_for_row(cfg, cand_val[0], local_stats, peer_stats, t);
    const int support  = sampling_support(cfg, cand_val, n, prob, full_z);

    std::uint64_t row_seed = seed_single;
    std::uint64_t row_step = 0ull;
    if constexpr (Batched) {
        row_seed = seeds_per_row != nullptr ? seeds_per_row[t] : static_cast<std::uint64_t>(cfg.seed);
        row_step = step_counters != nullptr ? step_counters[t] : 0ull;
    } else {
        row_step = step_counters != nullptr ? *step_counters : 0ull;
    }

    const int picked_j = sampling_pick_row(cfg, row_seed, static_cast<int>(row_step),
                                           kSamplePurposePrefill, 0u, prob, support);
    sampled_tokens[t] = cand_idx[picked_j];
    if (sampled_probs != nullptr) sampled_probs[t] = prob[picked_j];
}

// -----------------------------------------------------------------------------
// Fast generalized verify_split_kernel / verify_merge_kernel (all CUDA architectures!).
// Supports KVal in {32, 128}, runtime local_vocab % 32 == 0, optional id_map[],
// optional tree + masks, and exact online softmax (max_logit, sum_exp) in Pass 1.
// -----------------------------------------------------------------------------
using VerifyKey = unsigned long long;
static_assert(kLocalTopKWarps == 8);

__device__ __forceinline__ VerifyKey reduce_verify_warps32(VerifyKey x, VerifyKey* shared) {
    const int tid = static_cast<int>(threadIdx.x), w = tid >> 5, lane = tid & 31;
    shared[tid] = x;
    __syncthreads();
#pragma unroll
    for (int step = kLocalTopKWarps / 2; step; step >>= 1) {
        if (w < step) {
            x           = sampling_warp_merge_top32(x, shared[tid + step * 32], lane);
            shared[tid] = x;
        }
        __syncthreads();
    }
    return x;
}

struct LoadedLogit {
    VerifyKey key;
    float x;
    bool valid;
};

struct VerifyRow {
    const float* p;
    const SamplingConfig* cfg;
    const SpecTreeDesc* tree;
    const int* drafts;
    const std::uint32_t* mask;
    const std::int32_t* id_map;
    int row, col, off;
    bool penalties;

    __device__ __forceinline__ LoadedLogit load(int v) const {
        if (mask && !(mask[v >> 5] & (1u << (v & 31)))) {
            return LoadedLogit{0ull, -CUDART_INF_F, false};
        }
        const int id = id_map ? id_map[v] : (off + v);
        if (cfg->target_filter.size && !target_token_allowed(cfg->target_filter, id)) {
            return LoadedLogit{0ull, -CUDART_INF_F, false};
        }
        float x = p[v];
        if (::isnan(x)) {
            x = -CUDART_INF_F;
        } else if (penalties) {
            std::uint32_t c = cfg->token_counts ? std::uint32_t(cfg->token_counts[id]) : 0u;
            for (int j = 0; j < col; ++j)
                c += (tree ? tree->tokens[tree->ancestors[row][j + 1]] : drafts[row - col + j]) ==
                     id;
            x = apply_token_penalties(x, *cfg, static_cast<int>(c));
            if (::isnan(x)) x = -CUDART_INF_F;
        }
        return LoadedLogit{sampling_sort_key(x, id), x, ::isfinite(x)};
    }
};

template <int KVal>
__global__ __launch_bounds__(kLocalTopKThreads) void verify_split_kernel(
    const float* logits, int local_vocab, const SamplingConfig* cfgs, const SpecTreeDesc* tree,
    const int* drafts, int width, const std::uint32_t* masks, const int* mask_rows, int off,
    const std::int32_t* id_map, VerifyKey* partial, LocalTopKStats* partial_stats) {
    static_assert(KVal == 32 || KVal == 128);
    pdl_trigger();
    pdl_wait();
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int t     = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.x);
    const int len   = ((local_vocab + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x) + 31) & ~31;
    const int begin = split * len;
    const int end   = min(local_vocab, begin + len);

    cfgs          = pdl_coherent(cfgs);
    tree          = pdl_coherent(tree);
    id_map        = pdl_coherent(id_map);
    const auto* c = cfgs + (tree ? 0 : t);
    const int mi  = masks ? (mask_rows ? pdl_coherent(mask_rows)[t] : t) : -1;
    int col       = drafts ? t % width : 0;
    if (tree) {
        const int depth = t < tree->num_nodes ? tree->depth[t] : 0;
        col             = (depth > 0 && depth < kSpecTreeMaxDepth) ? depth : 0;
    }
    const int mask_stride = (local_vocab + 31) >> 5;
    VerifyRow reader{pdl_coherent(logits) + static_cast<std::int64_t>(t) * local_vocab,
                     c,
                     tree,
                     pdl_coherent(drafts),
                     mi >= 0 ? pdl_coherent(masks) + static_cast<std::size_t>(mi) * mask_stride
                             : nullptr,
                     id_map,
                     t,
                     col,
                     off,
                     c->uses_token_counts()};

    VerifyKey* dst = partial + (static_cast<std::size_t>(t) * gridDim.x + split) * KVal;

    union SmemUnion {
        VerifyKey buf[kLocalTopKThreads];
        VerifyKey rem_buf[kLocalTopKWarps][KVal];
    };
    __shared__ SmemUnion su;
    __shared__ VerifyKey extra[KVal];
    __shared__ VerifyKey threshold;
    __shared__ int n;
    __shared__ LocalTopKStats lse_warp[kLocalTopKWarps];

    const bool fast_vec =
        (reader.mask == nullptr && reader.id_map == nullptr && !reader.penalties &&
         c->target_filter.size == 0 && (begin & 3) == 0 && (end & 3) == 0 &&
         (reinterpret_cast<std::uintptr_t>(reader.p) & 15u) == 0u);

    VerifyKey first = 0, second = 0, third = 0;
    if (!(c->temperature > 0.f)) {
        if (fast_vec) {
            float best_x = -CUDART_INF_F;
            int best_id  = INT_MAX;
#pragma unroll 2
            for (int v = begin + tid * 4; v < end; v += kLocalTopKThreads * 4) {
                const float4 fv     = *reinterpret_cast<const float4*>(reader.p + v);
                const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x = ::isnan(vals[j]) ? -CUDART_INF_F : vals[j];
                    const int id  = off + v + j;
                    if (x > best_x || (x == best_x && id < best_id)) {
                        best_x  = x;
                        best_id = id;
                    }
                }
            }
            first = (best_id != INT_MAX) ? sampling_sort_key(best_x, best_id) : 0ull;
        } else {
#pragma unroll 4
            for (int v = begin + tid; v < end; v += kLocalTopKThreads) {
                const VerifyKey a = reader.load(v).key;
                first             = a > first ? a : first;
            }
        }
        first = sampling_block_max_key(first, su.buf);
        if (tid < KVal) dst[tid] = tid == 0 ? first : 0ull;
        if (tid == 0 && partial_stats != nullptr) {
            partial_stats[static_cast<std::size_t>(t) * gridDim.x + split] = sampling_lse_zero();
        }
        return;
    }

    const bool want_stats = (partial_stats != nullptr);
    const float inv_t     = 1.0f / c->temperature;
    LocalTopKStats lse    = sampling_lse_zero();

    if (fast_vec) {
        float third_f = -CUDART_INF_F;
#pragma unroll 2
        for (int v = begin + tid * 4; v < end; v += kLocalTopKThreads * 4) {
            const float4 fv = *reinterpret_cast<const float4*>(reader.p + v);
            if (want_stats) {
                fast_lse_add(lse, fv.x, inv_t);
                fast_lse_add(lse, fv.y, inv_t);
                fast_lse_add(lse, fv.z, inv_t);
                fast_lse_add(lse, fv.w, inv_t);
            }
            const float max4 = fmaxf(fmaxf(fv.x, fv.y), fmaxf(fv.z, fv.w));
            if (third == 0ull || !(max4 < third_f)) {
                const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float xv    = ::isnan(vals[j]) ? -CUDART_INF_F : vals[j];
                    const VerifyKey x = sampling_sort_key(xv, off + v + j);
                    const VerifyKey a = x > first ? first : x;
                    first             = x > first ? x : first;
                    const VerifyKey b = a > second ? second : a;
                    second            = a > second ? a : second;
                    third             = b > third ? b : third;
                }
                third_f = (third == 0ull) ? -CUDART_INF_F : sampling_key_float(third);
            }
        }
    } else {
#pragma unroll 4
        for (int v = begin + tid; v < end; v += kLocalTopKThreads) {
            const LoadedLogit ld = reader.load(v);
            if (want_stats && ld.valid) fast_lse_add(lse, ld.x, inv_t);
            const VerifyKey x = ld.key;
            const VerifyKey a = x > first ? first : x;
            first             = x > first ? x : first;
            const VerifyKey b = a > second ? second : a;
            second            = a > second ? a : second;
            third             = b > third ? b : third;
        }
    }

    if (want_stats) {
        const LocalTopKStats block_lse = sampling_lse_block_reduce(lse, inv_t, lse_warp);
        if (tid == 0) {
            partial_stats[static_cast<std::size_t>(t) * gridDim.x + split] = block_lse;
        }
        __syncthreads();
    }

    if constexpr (KVal == 32) {
        // Exact K=32 path: Kth stripe winner is an exact lower bound on the Kth key in this split.
        VerifyKey base = reduce_verify_warps32(sampling_warp_sort32_desc(first, lane), su.buf);
        if (tid == 31) threshold = base;
        if (tid == 0) n = 0;
        __syncthreads();
        if (second > threshold) extra[atomicAdd(&n, 1)] = second;
        const bool overflow = __syncthreads_or(third > threshold);
        if (tid < 32 && n) {
            const VerifyKey cand = lane < n ? extra[lane] : 0ull;
            base = sampling_warp_merge_top32(base, sampling_warp_sort32_desc(cand, lane), lane);
        }
        if (overflow) {
            VerifyKey rem = 0ull;
            if (__any_sync(0xffffffffu, third > threshold)) {
                if (fast_vec) {
                    for (int k = begin; k < end; k += kLocalTopKThreads * 4) {
                        const int v0 = k + tid * 4;
                        float4 fv    = (third > threshold && v0 < end)
                                           ? *reinterpret_cast<const float4*>(reader.p + v0)
                                           : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F,
                                                         -CUDART_INF_F);
                        const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            VerifyKey x =
                                (third > threshold && v0 < end)
                                    ? sampling_sort_key(::isnan(vals[j]) ? -CUDART_INF_F : vals[j],
                                                        off + v0 + j)
                                    : 0ull;
                            x = (x > threshold && x < second) ? x : 0ull;
                            if (__any_sync(0xffffffffu, x != 0ull)) {
                                rem = sampling_warp_merge_top32(rem, sampling_warp_sort32_desc(x, lane),
                                                                lane);
                            }
                        }
                    }
                } else {
                    for (int k = begin; k < end; k += kLocalTopKThreads) {
                        const int v = k + tid;
                        VerifyKey x = (third > threshold && v < end) ? reader.load(v).key : 0ull;
                        x           = (x > threshold && x < second) ? x : 0ull;
                        if (__any_sync(0xffffffffu, x != 0ull))
                            rem = sampling_warp_merge_top32(rem, sampling_warp_sort32_desc(x, lane),
                                                            lane);
                    }
                }
            }
            rem = reduce_verify_warps32(rem, su.buf);
            if (tid < 32) base = sampling_warp_merge_top32(base, rem, lane);
        }
        if (tid < 32) dst[tid] = base;
    } else {
        // Exact K=128 path: 128th of 256 distinct stripe winners is an exact lower bound;
        // at most 127 threads can have second > threshold (extra[128] cannot overflow).
        su.buf[tid] = sampling_warp_sort32_desc(first, lane);
        __syncthreads();

        WarpTop128 base = warp_top128_zero();
        if (warp == 0) {
#pragma unroll
            for (int w = 0; w < kLocalTopKWarps; ++w) {
                base = warp_top128_merge_sorted32(base, su.buf[w * 32 + lane], lane);
            }
            if (lane == 31) threshold = base.k[3];
            if (lane == 0) n = 0;
        }
        __syncthreads();

        if (second > threshold) extra[atomicAdd(&n, 1)] = second;
        const bool overflow = __syncthreads_or(third > threshold);

        if (warp == 0 && n > 0) {
            for (int c0 = 0; c0 < n; c0 += 32) {
                const VerifyKey cand = (c0 + lane < n) ? extra[c0 + lane] : 0ull;
                base = warp_top128_merge_sorted32(base, sampling_warp_sort32_desc(cand, lane), lane);
            }
        }
        if (overflow) {
            WarpTop128 rem = warp_top128_zero();
            if (__any_sync(0xffffffffu, third > threshold)) {
                if (fast_vec) {
                    for (int k = begin; k < end; k += kLocalTopKThreads * 4) {
                        const int v0 = k + tid * 4;
                        float4 fv    = (third > threshold && v0 < end)
                                           ? *reinterpret_cast<const float4*>(reader.p + v0)
                                           : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F,
                                                         -CUDART_INF_F);
                        const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            VerifyKey x =
                                (third > threshold && v0 < end)
                                    ? sampling_sort_key(::isnan(vals[j]) ? -CUDART_INF_F : vals[j],
                                                        off + v0 + j)
                                    : 0ull;
                            x = (x > threshold && x < second) ? x : 0ull;
                            if (__any_sync(0xffffffffu, x != 0ull)) {
                                rem = warp_top128_merge_sorted32(
                                    rem, sampling_warp_sort32_desc(x, lane), lane);
                            }
                        }
                    }
                } else {
                    for (int k = begin; k < end; k += kLocalTopKThreads) {
                        const int v = k + tid;
                        VerifyKey x = (third > threshold && v < end) ? reader.load(v).key : 0ull;
                        x           = (x > threshold && x < second) ? x : 0ull;
                        if (__any_sync(0xffffffffu, x != 0ull)) {
                            rem = warp_top128_merge_sorted32(rem, sampling_warp_sort32_desc(x, lane),
                                                             lane);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) su.rem_buf[warp][r * 32 + lane] = rem.k[r];
            __syncthreads();
            if (warp == 0) {
#pragma unroll
                for (int w = 0; w < kLocalTopKWarps; ++w) {
                    WarpTop128 cand;
#pragma unroll
                    for (int r = 0; r < 4; ++r) cand.k[r] = su.rem_buf[w][r * 32 + lane];
                    base = warp_top128_merge(base, cand, lane);
                }
            }
        }
        if (warp == 0) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                dst[r * 32 + lane] = base.k[r];
            }
        }
    }
}

template <int KVal>
__global__ __launch_bounds__(kLocalTopKThreads) void verify_merge_kernel(
    const VerifyKey* partial, const LocalTopKStats* partial_stats, int splits, int K,
    LocalTopKEntry* out, LocalTopKStats* stats_out, const SamplingConfig* cfgs, bool tree) {
    static_assert(KVal == 32 || KVal == 128);
    pdl_trigger();
    pdl_wait();
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int t    = static_cast<int>(blockIdx.x);

    partial       = pdl_coherent(partial) + static_cast<std::size_t>(t) * splits * KVal;
    partial_stats = pdl_coherent(partial_stats);
    const SamplingConfig c = pdl_coherent(cfgs)[tree ? 0 : t];

    if (!(c.temperature > 0.f)) {
        if (warp == 0) {
            VerifyKey winner = (lane < splits) ? partial[lane * KVal] : 0ull;
#pragma unroll
            for (int d = 16; d; d >>= 1) {
                const VerifyKey other = __shfl_xor_sync(0xffffffffu, winner, d);
                winner                = winner > other ? winner : other;
            }
            for (int idx = lane; idx < K; idx += 32) {
                out[static_cast<std::size_t>(t) * K + idx] =
                    (idx == 0 && winner)
                        ? LocalTopKEntry{sampling_key_float(winner), sampling_key_index(winner)}
                        : LocalTopKEntry{-CUDART_INF_F, INT_MAX};
            }
            if (lane == 0 && stats_out != nullptr) {
                stats_out[t] = sampling_lse_zero();
            }
        }
        return;
    }

    if constexpr (KVal == 32) {
        VerifyKey x = 0ull;
        for (int i = warp; i < splits; i += kLocalTopKWarps) {
            const VerifyKey y = partial[i * 32 + lane];
            x                 = (i == warp) ? y : sampling_warp_merge_top32(x, y, lane);
        }
        __shared__ VerifyKey buf[kLocalTopKThreads];
        x = reduce_verify_warps32(x, buf);
        if (warp == 0 && lane < K) {
            out[static_cast<std::size_t>(t) * K + lane] =
                x ? LocalTopKEntry{sampling_key_float(x), sampling_key_index(x)}
                  : LocalTopKEntry{-CUDART_INF_F, INT_MAX};
        }
    } else {
        WarpTop128 x = warp_top128_zero();
        for (int i = warp; i < splits; i += kLocalTopKWarps) {
            WarpTop128 y;
#pragma unroll
            for (int r = 0; r < 4; ++r) y.k[r] = partial[i * 128 + r * 32 + lane];
            x = (i == warp) ? y : warp_top128_merge(x, y, lane);
        }
        __shared__ VerifyKey smem[kLocalTopKWarps][128];
#pragma unroll
        for (int r = 0; r < 4; ++r) smem[warp][r * 32 + lane] = x.k[r];
        __syncthreads();
        if (warp == 0) {
            WarpTop128 merged;
#pragma unroll
            for (int r = 0; r < 4; ++r) merged.k[r] = smem[0][r * 32 + lane];
#pragma unroll
            for (int w = 1; w < kLocalTopKWarps; ++w) {
                WarpTop128 cand;
#pragma unroll
                for (int r = 0; r < 4; ++r) cand.k[r] = smem[w][r * 32 + lane];
                merged = warp_top128_merge(merged, cand, lane);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int idx = r * 32 + lane;
                if (idx < K) {
                    out[static_cast<std::size_t>(t) * K + idx] =
                        merged.k[r]
                            ? LocalTopKEntry{sampling_key_float(merged.k[r]),
                                             sampling_key_index(merged.k[r])}
                            : LocalTopKEntry{-CUDART_INF_F, INT_MAX};
                }
            }
        }
    }

    if (warp == 0 && stats_out != nullptr) {
        LocalTopKStats st = sampling_lse_zero();
        if (partial_stats != nullptr) {
            const float inv_t = 1.0f / c.temperature;
            const LocalTopKStats* row_st =
                partial_stats + static_cast<std::size_t>(t) * splits;
            for (int s = lane; s < splits; s += 32) {
                st = sampling_lse_merge(st, row_st[s], inv_t);
            }
            st = sampling_lse_warp_reduce(st, inv_t);
        }
        if (lane == 0) stats_out[t] = st;
    }
}

void validate_topk_args(const float* logits, std::int32_t T, std::int32_t V_local,
                        std::int32_t vocab_offset, std::int32_t K, const LocalTopKEntry* out_topk,
                        const char* what) {
    if (T < 0) throw std::invalid_argument(std::string(what) + ": T < 0");
    if (V_local <= 0 || vocab_offset < 0) {
        throw std::invalid_argument(std::string(what) + ": invalid V_local or vocab_offset");
    }
    if (K <= 0 || K > kSamplerCandidateCap) {
        throw std::invalid_argument(std::string(what) + ": K must be in [1, " +
                                    std::to_string(kSamplerCandidateCap) + "]");
    }
    if (T > 0 && (logits == nullptr || out_topk == nullptr)) {
        throw std::invalid_argument(std::string(what) + ": null logits or out_topk");
    }
}

void validate_merge_args(const LocalTopKEntry* local_topk, const LocalTopKEntry* peer_topk,
                         std::int32_t T, std::int32_t K, const std::int32_t* sampled_tokens,
                         const char* what) {
    if (T < 0) throw std::invalid_argument(std::string(what) + ": T < 0");
    if (K <= 0 || K > kSamplerCandidateCap) {
        throw std::invalid_argument(std::string(what) + ": K must be in [1, " +
                                    std::to_string(kSamplerCandidateCap) + "]");
    }
    if (T > 0 && (local_topk == nullptr || sampled_tokens == nullptr)) {
        throw std::invalid_argument(std::string(what) + ": null input or output pointer");
    }
}

template <int KVal>
bool try_launch_verify_split(const float* logits, std::int32_t rows, std::int32_t local_vocab,
                             std::int32_t offset, std::int32_t k, const SamplingConfig* cfgs,
                             LocalTopKEntry* out, void* workspace, std::size_t workspace_bytes,
                             cudaStream_t stream, const SpecTreeDesc* tree,
                             const std::int32_t* drafts, std::int32_t width,
                             const std::uint32_t* masks, const std::int32_t* mask_rows,
                             const std::int32_t* id_map, LocalTopKStats* stats_out) {
    if (workspace == nullptr || local_vocab < 32 || (local_vocab & 31) != 0) return false;
    auto needed_bytes = [&](int sp) -> std::size_t {
        const std::size_t key_bytes =
            align_up<256>(static_cast<std::size_t>(rows) * sp * KVal * sizeof(VerifyKey));
        const std::size_t st_bytes =
            stats_out ? align_up<256>(static_cast<std::size_t>(rows) * sp * sizeof(LocalTopKStats))
                      : 0u;
        return key_bytes + st_bytes;
    };
    int splits = 32;
    while (splits > 1 && local_vocab / splits < 1024) splits >>= 1;
    while (splits > 1 && needed_bytes(splits) > workspace_bytes) splits >>= 1;
    if (needed_bytes(splits) > workspace_bytes) return false;

    auto* base           = static_cast<unsigned char*>(workspace);
    auto* partial        = reinterpret_cast<VerifyKey*>(base);
    const std::size_t kb = align_up<256>(static_cast<std::size_t>(rows) * splits * KVal * sizeof(VerifyKey));
    LocalTopKStats* p_st = stats_out ? reinterpret_cast<LocalTopKStats*>(base + kb) : nullptr;

    CUDA_CHECK(pdl_launch(verify_split_kernel<KVal>,
                          dim3(static_cast<unsigned>(splits), static_cast<unsigned>(rows)),
                          dim3(kLocalTopKThreads), 0, stream, logits, local_vocab, cfgs, tree,
                          drafts, width, masks, mask_rows, offset, id_map, partial, p_st));
    CUDA_CHECK(pdl_launch(verify_merge_kernel<KVal>, dim3(static_cast<unsigned>(rows)),
                          dim3(kLocalTopKThreads), 0, stream,
                          static_cast<const VerifyKey*>(partial),
                          static_cast<const LocalTopKStats*>(p_st), splits, k, out, stats_out, cfgs,
                          tree != nullptr));
    return true;
}

template <bool Batched>
void dispatch_head_local_topk(const float* logits, std::int32_t T, std::int32_t V_local,
                              std::int32_t vocab_offset, std::int32_t K,
                              const SamplingConfig* cfgs, const std::uint32_t* token_counts_single,
                              const std::uint32_t* const* token_counts_per_row,
                              LocalTopKEntry* out_topk, cudaStream_t stream,
                              const std::int32_t* drafts, std::int32_t verify_width,
                              unsigned long long* split_ws, const std::uint32_t* logit_masks,
                              const std::int32_t* mask_row_indices,
                              std::int32_t mask_stride_words, const std::int32_t* id_map,
                              LocalTopKStats* stats_out) {
    const std::int32_t splits =
        (stats_out != nullptr) ? 1 : choose_local_topk_splits(T, V_local, split_ws);
    auto launch_typed = [&]<bool UseTop128>() {
        if (splits > 1) {
            CUDA_CHECK(pdl_launch(
                head_local_topk_kernel<Batched, true, false, UseTop128>,
                dim3(static_cast<unsigned>(splits), static_cast<unsigned>(T)),
                dim3(kLocalTopKThreads), 0, stream, logits, V_local, vocab_offset, K, splits, cfgs,
                token_counts_single, token_counts_per_row, static_cast<LocalTopKEntry*>(nullptr),
                split_ws, drafts, verify_width, logit_masks, mask_row_indices, mask_stride_words,
                static_cast<const SpecTreeDesc*>(nullptr), id_map,
                static_cast<LocalTopKStats*>(nullptr), static_cast<LocalTopKStats*>(nullptr)));
            CUDA_CHECK(pdl_launch(
                head_local_topk_merge_kernel<Batched, UseTop128>, dim3(static_cast<unsigned>(T)),
                dim3(256), 0, stream, static_cast<const unsigned long long*>(split_ws),
                static_cast<const LocalTopKStats*>(nullptr), V_local, K, splits, cfgs, out_topk,
                stats_out));
        } else {
            CUDA_CHECK(pdl_launch(
                head_local_topk_kernel<Batched, false, false, UseTop128>,
                dim3(static_cast<unsigned>(T)), dim3(kLocalTopKThreads), 0, stream, logits, V_local,
                vocab_offset, K, 1, cfgs, token_counts_single, token_counts_per_row, out_topk,
                static_cast<unsigned long long*>(nullptr), drafts, verify_width, logit_masks,
                mask_row_indices, mask_stride_words, static_cast<const SpecTreeDesc*>(nullptr),
                id_map, stats_out, static_cast<LocalTopKStats*>(nullptr)));
        }
    };
    if (K <= 32) {
        launch_typed.template operator()<false>();
    } else {
        launch_typed.template operator()<true>();
    }
}

} // namespace

void head_verify_topk(const float* logits, std::int32_t rows, std::int32_t local_vocab,
                      std::int32_t offset, std::int32_t k, const SamplingConfig* cfgs,
                      LocalTopKEntry* out, void* workspace, std::size_t workspace_bytes,
                      cudaStream_t stream, const SpecTreeDesc* tree, const std::int32_t* drafts,
                      std::int32_t width, const std::uint32_t* masks, const std::int32_t* mask_rows,
                      const std::int32_t* id_map, LocalTopKStats* stats_out) {
    validate_topk_args(logits, rows, local_vocab, offset, k, out, "head_verify_topk");
    if (rows == 0) return;
    if (!cfgs || width <= 0 || rows % width != 0)
        throw std::invalid_argument("head_verify_topk: invalid configuration or width");

    const bool dispatched =
        (k <= 32)
            ? try_launch_verify_split<32>(logits, rows, local_vocab, offset, k, cfgs, out,
                                          workspace, workspace_bytes, stream, tree, drafts, width,
                                          masks, mask_rows, id_map, stats_out)
            : try_launch_verify_split<128>(logits, rows, local_vocab, offset, k, cfgs, out,
                                           workspace, workspace_bytes, stream, tree, drafts, width,
                                           masks, mask_rows, id_map, stats_out);
    if (dispatched) return;

    const std::int32_t mask_stride = div_up(local_vocab, 32);
    if (tree) {
        head_local_topk_tree(logits, rows, local_vocab, offset, k, cfgs, tree, out, stream, masks,
                             mask_rows, mask_stride, id_map, stats_out);
    } else {
        auto* partial           = static_cast<unsigned long long*>(workspace);
        const std::size_t kcap  = (k <= 32) ? 32u : static_cast<std::size_t>(kSamplerCandidateCap);
        const std::size_t need  = static_cast<std::size_t>(rows) * 32u * kcap * sizeof(*partial);
        if (workspace_bytes < need || stats_out != nullptr) partial = nullptr;
        head_local_topk_batched(logits, rows, local_vocab, offset, k, cfgs, nullptr, out, stream,
                                drafts, width, partial, masks, mask_rows, mask_stride, id_map,
                                stats_out);
    }
}

void head_local_topk(const float* logits, std::int32_t T, std::int32_t V_local,
                     std::int32_t vocab_offset, std::int32_t K, const SamplingConfig* cfg_dev,
                     const std::uint32_t* token_counts, LocalTopKEntry* out_topk,
                     cudaStream_t stream, const std::int32_t* drafts,
                     unsigned long long* split_ws, const std::uint32_t* logit_masks,
                     const std::int32_t* mask_row_indices, std::int32_t mask_stride_words,
                     const std::int32_t* id_map, LocalTopKStats* stats_out) {
    validate_topk_args(logits, T, V_local, vocab_offset, K, out_topk, "head_local_topk");
    if (T == 0) return;
    dispatch_head_local_topk<false>(logits, T, V_local, vocab_offset, K, cfg_dev, token_counts,
                                    nullptr, out_topk, stream, drafts, T, split_ws, logit_masks,
                                    mask_row_indices, mask_stride_words, id_map, stats_out);
}

void head_local_topk_batched(const float* logits, std::int32_t T, std::int32_t V_local,
                             std::int32_t vocab_offset, std::int32_t K,
                             const SamplingConfig* cfgs_per_row,
                             const std::uint32_t* const* token_counts_per_row,
                             LocalTopKEntry* out_topk, cudaStream_t stream,
                             const std::int32_t* drafts, std::int32_t verify_width,
                             unsigned long long* split_ws, const std::uint32_t* logit_masks,
                             const std::int32_t* mask_row_indices, std::int32_t mask_stride_words,
                             const std::int32_t* id_map, LocalTopKStats* stats_out) {
    validate_topk_args(logits, T, V_local, vocab_offset, K, out_topk, "head_local_topk_batched");
    if (verify_width < 1 || T % verify_width != 0)
        throw std::invalid_argument("invalid top-k row layout");
    if (T == 0) return;
    dispatch_head_local_topk<true>(logits, T, V_local, vocab_offset, K, cfgs_per_row, nullptr,
                                   token_counts_per_row, out_topk, stream, drafts, verify_width,
                                   split_ws, logit_masks, mask_row_indices, mask_stride_words,
                                   id_map, stats_out);
}

void head_local_topk_tree(const float* logits, std::int32_t M, std::int32_t V_local,
                          std::int32_t vocab_offset, std::int32_t K, const SamplingConfig* cfg_dev,
                          const SpecTreeDesc* tree_dev, LocalTopKEntry* out_topk,
                          cudaStream_t stream, const std::uint32_t* logit_masks,
                          const std::int32_t* mask_row_indices, std::int32_t mask_stride_words,
                          const std::int32_t* id_map, LocalTopKStats* stats_out) {
    validate_topk_args(logits, M, V_local, vocab_offset, K, out_topk, "head_local_topk_tree");
    if (M == 0) return;
    const std::int32_t stride =
        (logit_masks != nullptr && mask_stride_words <= 0) ? div_up(V_local, 32) : mask_stride_words;
    if (K <= 32) {
        CUDA_CHECK(pdl_launch(
            head_local_topk_kernel<false, false, true, false>, dim3(static_cast<unsigned>(M)),
            dim3(kLocalTopKThreads), 0, stream, logits, V_local, vocab_offset, K, 1, cfg_dev,
            static_cast<const std::uint32_t*>(nullptr),
            static_cast<const std::uint32_t* const*>(nullptr), out_topk,
            static_cast<unsigned long long*>(nullptr), static_cast<const std::int32_t*>(nullptr), 1,
            logit_masks, mask_row_indices, stride, tree_dev, id_map, stats_out,
            static_cast<LocalTopKStats*>(nullptr)));
    } else {
        CUDA_CHECK(pdl_launch(
            head_local_topk_kernel<false, false, true, true>, dim3(static_cast<unsigned>(M)),
            dim3(kLocalTopKThreads), 0, stream, logits, V_local, vocab_offset, K, 1, cfg_dev,
            static_cast<const std::uint32_t*>(nullptr),
            static_cast<const std::uint32_t* const*>(nullptr), out_topk,
            static_cast<unsigned long long*>(nullptr), static_cast<const std::int32_t*>(nullptr), 1,
            logit_masks, mask_row_indices, stride, tree_dev, id_map, stats_out,
            static_cast<LocalTopKStats*>(nullptr)));
    }
}

void head_sample_from_merged_topk(const LocalTopKEntry* local_topk,
                                  const LocalTopKEntry* peer_topk, std::int32_t T,
                                  std::int32_t K, const SamplingConfig* cfg_dev,
                                  std::uint64_t seed, const std::uint64_t* step_counter_dev,
                                  std::int32_t* sampled_tokens, float* sampled_probs,
                                  cudaStream_t stream, const LocalTopKStats* local_stats,
                                  const LocalTopKStats* peer_stats) {
    validate_merge_args(local_topk, peer_topk, T, K, sampled_tokens,
                        "head_sample_from_merged_topk");
    if (T == 0) return;
    head_sample_from_merged_topk_kernel<false><<<static_cast<unsigned>(T), 32, 0, stream>>>(
        local_topk, peer_topk, local_stats, peer_stats, K, cfg_dev, seed, nullptr, step_counter_dev,
        sampled_tokens, sampled_probs);
    CUDA_CHECK(cudaGetLastError());
}

void head_sample_from_merged_topk_batched(
    const LocalTopKEntry* local_topk, const LocalTopKEntry* peer_topk, std::int32_t T,
    std::int32_t K, const SamplingConfig* cfgs_per_row, const std::uint64_t* seeds_per_row,
    const std::uint64_t* step_counters_per_row, std::int32_t* sampled_tokens,
    float* sampled_probs, cudaStream_t stream, const LocalTopKStats* local_stats,
    const LocalTopKStats* peer_stats) {
    validate_merge_args(local_topk, peer_topk, T, K, sampled_tokens,
                        "head_sample_from_merged_topk_batched");
    if (T == 0) return;
    head_sample_from_merged_topk_kernel<true><<<static_cast<unsigned>(T), 32, 0, stream>>>(
        local_topk, peer_topk, local_stats, peer_stats, K, cfgs_per_row, 0ull, seeds_per_row,
        step_counters_per_row, sampled_tokens, sampled_probs);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace chonkengine::kernels
