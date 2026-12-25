// Modified for chonkengine from cinference:src/ops/kernel/speculative_round.cuh @ 383e5db. See NOTICE.
// (Also merges cinference:src/ops/launcher/speculative_round.cu.)
//
// Single-request chain verification over FP32 logits [k+1][dims::kVocab]. Uses exact top-128
// target support with full-vocab online softmax (max_logit, sum_exp) while keeping DraftDistribution
// decoupled at kDraftSupport = 32 (100% exact under Leviathan speculative sampling).

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <stdexcept>
#include <string>

namespace chonkengine::kernels {
namespace {

__global__ void speculative_prepare_verify_inputs_kernel(const std::int32_t* anchor,
                                                         const std::int32_t* drafts,
                                                         const std::int32_t* base_position,
                                                         const std::int32_t* current_extent,
                                                         std::int32_t* verify_ids,
                                                         std::int32_t* positions, std::int32_t k) {
    const int T = k + 1;
    int extent  = *current_extent;
    extent      = extent < 0 ? 0 : (extent > k ? k : extent);
    for (int j = static_cast<int>(threadIdx.x); j < T; j += blockDim.x) {
        verify_ids[j] = j == 0 ? *anchor : (j <= extent ? drafts[j - 1] : *anchor);
        if (positions != nullptr) { positions[j] = *base_position + (j <= extent ? j : extent); }
    }
}

__device__ __forceinline__ void
speculative_store_accept_result(const std::int32_t* drafts, std::int32_t k,
                                std::int32_t accepted_count, std::int32_t terminal_token,
                                std::int32_t* length, std::int32_t* anchor,
                                std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                                std::int32_t* accepted, const SamplingConfig& config) {
    for (int i = 0; i <= k; ++i) { licensed_tokens[i] = 0; }
    for (int i = 0; i < accepted_count; ++i) { licensed_tokens[i] = drafts[i]; }
    licensed_tokens[accepted_count] = terminal_token;

    const int produced = accepted_count + 1;
    *licensed_count    = produced;
    *accepted          = accepted_count;
    *anchor            = terminal_token;
    *length += produced;
    if (config.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) { atomicAdd(&config.token_counts[licensed_tokens[i]], 1); }
    }
}

// Per (tile, column): threshold-filtered exact warp-bitonic top-`cap` (cap <= 128) over
// penalty-adjusted column logits plus exact tile (max_logit, sum_exp).
__launch_bounds__(kSamplerBlock) __global__ void speculative_sampling_partial_topk_kernel(
    const float* logits, const std::int32_t* drafts, const std::int32_t* current_extent,
    const SamplingConfig* config, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t k, std::int32_t num_tiles, SamplingWorkspace workspace) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    int extent     = *current_extent;
    extent         = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.uses_token_counts();
    if (greedy && !penalties) { return; }
    if (tile == 0 && threadIdx.x == 0) {
        workspace.group_done[col] = 0;
        if (col == 0) { *workspace.speculative_finalize_count = 0; }
    }

    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int cap           = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_len      = (token_domain + num_tiles - 1) / num_tiles;
    const int t_begin       = tile * tile_len;
    const int t_end         = min(token_domain, t_begin + tile_len);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            const float raw = logits[base + v];
            float adjusted  = sampling_adjusted_logit(raw, v, cfg, drafts, col);
            if (::isnan(adjusted)) adjusted = -CUDART_INF_F;
            const unsigned long long key = sampling_sort_key(adjusted, v);
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
            const int soff                  = sampling_partial_stat_offset(workspace, col, tile);
            workspace.partial_max[soff]     = -CUDART_INF_F;
            workspace.partial_sum_exp[soff] = 0.0f;
        }
        return;
    }

    const float inv_t  = 1.0f / cfg.temperature;
    LocalTopKStats lse = sampling_lse_zero();
    WarpTop128 top128  = warp_top128_zero();
    for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int v            = chunk + lane;
        unsigned long long key = 0ull;
        if (v < t_end) {
            const float raw = logits[base + v];
            float adjusted =
                penalties ? sampling_adjusted_logit(raw, v, cfg, drafts, col) : raw;
            if (::isnan(adjusted)) adjusted = -CUDART_INF_F;
            sampling_lse_add(lse, adjusted, inv_t);
            key = sampling_sort_key(adjusted, v);
        }
        top128 = warp_top128_merge_from32(top128, key, cap, lane);
    }

    __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
    __shared__ LocalTopKStats lse_warp[kSamplerBlock / 32];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        smem[warp][r * 32 + lane] = top128.k[r];
    }
    const LocalTopKStats block_lse = sampling_lse_block_reduce(lse, inv_t, lse_warp);
    __syncthreads();

    if (warp == 0) {
        WarpTop128 merged;
#pragma unroll
        for (int r = 0; r < 4; ++r) merged.k[r] = smem[0][r * 32 + lane];
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            WarpTop128 cand;
#pragma unroll
            for (int r = 0; r < 4; ++r) cand.k[r] = smem[w][r * 32 + lane];
            merged = warp_top128_merge(merged, cand, lane);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = r * 32 + lane;
            if (idx < cap) {
                workspace.partial_keys[sampling_partial_offset(workspace, col, tile, idx)] =
                    merged.k[r];
            }
        }
        if (lane == 0) {
            const int soff                  = sampling_partial_stat_offset(workspace, col, tile);
            workspace.partial_max[soff]     = block_lse.max_logit;
            workspace.partial_sum_exp[soff] = block_lse.sum_exp;
        }
    }
}

// One CTA per column merges all `num_tiles` (<= 64) tile top-128 lists via warp bitonic sort,
// normalizes the truncated target distribution (using exact full-vocab Z for top_p when min_p=0),
// and the last column to finish runs sequential accept/commit.
__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_sampling_group_finalize_kernel(
    const std::int32_t* target_tokens, const std::int32_t* drafts,
    const std::int32_t* current_extent, std::int32_t* length, std::int32_t* anchor,
    std::int32_t* licensed_tokens, std::int32_t* licensed_count, std::int32_t* accepted,
    const SamplingConfig* config, std::int32_t token_domain, std::int32_t k,
    std::int32_t num_tiles, SamplingWorkspace workspace,
    const DraftDistribution* draft_dist, const std::int32_t* draft_kind) {
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    int extent    = *current_extent;
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.uses_token_counts();

    if (greedy && !penalties) {
        if (tid == 0 && col == 0) {
            int a = 0;
            while (a < extent && target_tokens[a] == drafts[a]) { ++a; }
            speculative_store_accept_result(drafts, k, a, target_tokens[a], length, anchor,
                                            licensed_tokens, licensed_count, accepted, cfg);
        }
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ float s_full_z;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cap  = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
        unsigned long long best = 0ull;
        for (int t = tid; t < num_tiles; t += kSamplerGroupBlock) {
            const unsigned long long key =
                workspace.partial_keys[sampling_partial_offset(workspace, col, t, 0)];
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            cand_val[0] = sampling_key_float(best);
            cand_idx[0] = sampling_key_index(best);
        }
        __syncthreads();
    } else {
        const float inv_t = 1.0f / cfg.temperature;
        WarpTop128 top128 = warp_top128_zero();
        for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
            WarpTop128 cand;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int idx = r * 32 + lane;
                cand.k[r] =
                    (idx < cap)
                        ? workspace.partial_keys[sampling_partial_offset(workspace, col, t, idx)]
                        : 0ull;
            }
            top128 = warp_top128_merge(top128, cand, lane);
        }
        __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            smem[warp][r * 32 + lane] = top128.k[r];
        }
        __syncthreads();
        if (warp == 0) {
            WarpTop128 merged;
#pragma unroll
            for (int r = 0; r < 4; ++r) merged.k[r] = smem[0][r * 32 + lane];
#pragma unroll
            for (int w = 1; w < kSamplerGroupBlock / 32; ++w) {
                WarpTop128 cand;
#pragma unroll
                for (int r = 0; r < 4; ++r) cand.k[r] = smem[w][r * 32 + lane];
                merged = warp_top128_merge(merged, cand, lane);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int idx = r * 32 + lane;
                if (idx < cap) {
                    if (merged.k[r] != 0ull) {
                        cand_val[idx] = sampling_key_float(merged.k[r]);
                        cand_idx[idx] = sampling_key_index(merged.k[r]);
                    } else {
                        cand_val[idx] = -CUDART_INF_F;
                        cand_idx[idx] = -1;
                    }
                }
            }
            LocalTopKStats st = sampling_lse_zero();
            for (int t = lane; t < num_tiles; t += 32) {
                const int soff = sampling_partial_stat_offset(workspace, col, t);
                st             = sampling_lse_merge(
                    st, LocalTopKStats{workspace.partial_max[soff], workspace.partial_sum_exp[soff]},
                    inv_t);
            }
            st = sampling_lse_warp_reduce(st, inv_t);
            if (lane == 0) {
                s_full_z = (st.sum_exp > 0.0f && ::isfinite(st.max_logit) && ::isfinite(cand_val[0]))
                               ? (st.sum_exp * __expf((st.max_logit - cand_val[0]) * inv_t))
                               : 0.0f;
            }
        }
        __syncthreads();
    }

    if (greedy) {
        if (tid == 0) {
            workspace.dist_idx[sampling_dist_offset(col, 0)] = cand_idx[0];
            workspace.group_done[col]                        = 0;
            __threadfence();
            const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
            if (done_cols == extent + 1) {
                __threadfence();
                int a     = 0;
                int tstar = 0;
                for (int i = 0; i <= extent; ++i) {
                    const int selected = workspace.dist_idx[sampling_dist_offset(i, 0)];
                    if (i < extent && selected == drafts[i]) {
                        a = i + 1;
                        continue;
                    }
                    tstar = selected;
                    break;
                }
                speculative_store_accept_result(drafts, k, a, tstar, length, anchor,
                                                licensed_tokens, licensed_count, accepted, cfg);
                *workspace.speculative_finalize_count = 0;
            }
        }
        return;
    }

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap, s_full_z);

    if (tid == 0) {
        workspace.dist_support[col] = n_support;
        for (int j = 0; j < n_support; ++j) {
            const int off            = sampling_dist_offset(col, j);
            workspace.dist_idx[off]  = cand_idx[j];
            workspace.dist_prob[off] = prob[j];
        }
        workspace.group_done[col] = 0;
        __threadfence();
        const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
        if (done_cols == extent + 1) {
            __threadfence();
            const int L        = *length;
            const bool coupled = draft_dist != nullptr && draft_kind != nullptr && *draft_kind != 0;
            int a              = 0;
            int tstar          = 0;
            for (int i = 0; i <= extent; ++i) {
                const int n            = workspace.dist_support[i];
                const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
                const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
                if (cfg.replay_seed) {
                    const float u = sampling_uniform(cfg.seed, L + i, kSamplePurposeDecode, 0u);
                    float sum     = 0.0f;
                    tstar         = dist_idx[n - 1];
                    for (int j = 0; j < n; ++j) {
                        sum += dist_prob[j];
                        if (u < sum) { tstar = dist_idx[j]; break; }
                    }
                    if (i == extent || tstar != drafts[i]) break;
                    ++a;
                    continue;
                }
                if (i < extent) {
                    const int d = drafts[i];
                    float pd    = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        if (dist_idx[j] == d) {
                            pd = dist_prob[j];
                            break;
                        }
                    }
                    // q(d) of the distribution the draft was drawn from; one-hot (q(d) = 1) for a
                    // fixed draft, or when the stored distribution does not hold the draft.
                    const DraftDistribution* q = nullptr;
                    float qd                   = 1.0f;
                    if (coupled) {
                        const DraftDistribution& dd = draft_dist[i];
                        const int q_n = dd.n < kDraftSupport ? dd.n : kDraftSupport;
                        for (int j = 0; j < q_n; ++j) {
                            if (dd.ids[j] == d && dd.probs[j] > 0.0f) {
                                q  = &dd;
                                qd = dd.probs[j];
                                break;
                            }
                        }
                    }
                    const float u =
                        sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
                    if (u * qd < pd) {
                        a = i + 1;
                        continue;
                    }
                    const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                      kSamplePurposeSpeculativeCorrection, 0u);
                    tstar = q != nullptr
                                ? sampling_pick_residual(dist_idx, dist_prob, n, q->ids, q->probs,
                                                         q->n < kDraftSupport ? q->n : kDraftSupport,
                                                         ur)
                                : sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
                    break;
                }
                const float u =
                    sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
                tstar = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
            }
            speculative_store_accept_result(drafts, k, a, tstar, length, anchor, licensed_tokens,
                                            licensed_count, accepted, cfg);
            *workspace.speculative_finalize_count = 0;
        }
    }
}

void check_drafts(std::int32_t token_domain, std::int32_t k, const char* what) {
    if (k < 1 || token_domain > dims::kVocab || !sampler_route_ok(token_domain, k + 1)) {
        throw std::invalid_argument(std::string(what) +
                                    ": token_domain must be in (256, kVocab] and k in [1, 31]");
    }
}

} // namespace

void speculative_prepare_verify_inputs(const std::int32_t* anchor, const std::int32_t* drafts,
                                       const std::int32_t* base_position,
                                       const std::int32_t* current_extent, std::int32_t k,
                                       std::int32_t* verify_ids, std::int32_t* positions,
                                       cudaStream_t stream) {
    if (k < 1 || k + 1 > 32) {
        throw std::invalid_argument("speculative_prepare_verify_inputs: k must be in [1, 31]");
    }
    speculative_prepare_verify_inputs_kernel<<<1, 32, 0, stream>>>(
        anchor, drafts, base_position, current_extent, verify_ids, positions, k);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t speculative_accept_workspace_bytes(std::int32_t token_domain,
                                               std::int32_t max_drafts) {
    check_drafts(token_domain, max_drafts, "speculative_accept_workspace_bytes");
    return make_sampling_workspace_layout(token_domain, max_drafts + 1).bytes;
}

void speculative_accept(const std::int32_t* target_tokens, const float* logits,
                        const std::int32_t* drafts, const std::int32_t* current_extent,
                        std::int32_t k, std::int32_t token_domain, const SamplingConfig* config,
                        std::int32_t* length, std::int32_t* anchor,
                        std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                        std::int32_t* accepted, void* workspace, std::size_t workspace_bytes,
                        cudaStream_t stream, const DraftDistribution* draft_dist,
                        const std::int32_t* draft_kind) {
    check_drafts(token_domain, k, "speculative_accept");
    const std::int32_t cols              = k + 1;
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, cols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_accept: workspace too small");
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles      = partial_blocks < kSamplerMaxTiles ? partial_blocks : kSamplerMaxTiles;
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles),
                            static_cast<unsigned int>(cols));
    speculative_sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits, drafts, current_extent, config, token_domain, dims::kVocab, k, num_tiles, scratch);
    CUDA_CHECK(cudaGetLastError());
    const dim3 final_grid(1u, static_cast<unsigned int>(cols));
    speculative_sampling_group_finalize_kernel<<<final_grid, kSamplerGroupBlock, 0, stream>>>(
        target_tokens, drafts, current_extent, length, anchor, licensed_tokens, licensed_count,
        accepted, config, token_domain, k, num_tiles, scratch, draft_dist, draft_kind);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace chonkengine::kernels
