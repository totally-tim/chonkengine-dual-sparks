// Modified for chonkengine from cinference:src/ops/kernel/sampling.cuh @ 383e5db. See NOTICE.
// (Also merges cinference:src/ops/launcher/sampling.cu.)
//
// Zero-CUB two-launch route: <= 64 tiles per column run threshold-filtered exact warp-bitonic
// top-128 over penalty-adjusted logits plus exact online softmax (max_logit, sum_exp), then 1 CTA
// per column merges all tile lists, normalizes support (with exact full-vocab Z for top_p when
// min_p == 0), and draws the token (plus optional DraftDistribution capped to kDraftSupport = 32).

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <stdexcept>
#include <string>

namespace chonkengine::kernels {
namespace {

struct DraftArgs {
    const std::int32_t* id_map      = nullptr;
    const std::int32_t* overlay     = nullptr;
    std::int32_t overlay_len        = 0;
    std::int32_t position_offset    = 0;
    const std::uint32_t* draw       = nullptr;
    DraftDistribution* dist         = nullptr;
    std::int32_t count_tokens       = 1;
    const std::uint32_t* logit_mask = nullptr;
};

__launch_bounds__(kSamplerBlock) __global__
    void sampling_partial_topk_kernel(const float* logits, const SamplingConfig* cfg_ptr,
                                      std::int32_t token_domain, std::int32_t physical_rows,
                                      std::int32_t num_tiles, SamplingWorkspace workspace,
                                      DraftArgs draft) {
    const int col            = static_cast<int>(blockIdx.y);
    const int tile           = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = *cfg_ptr;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.uses_token_counts();
    int cap                  = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    if (draft.dist != nullptr && cap > kDraftSupport) cap = kDraftSupport;
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_len      = (token_domain + num_tiles - 1) / num_tiles;
    const int t_begin       = tile * tile_len;
    const int t_end         = min(token_domain, t_begin + tile_len);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            if (draft.logit_mask != nullptr &&
                (((draft.logit_mask[v >> 5] >> (v & 31)) & 1u) == 0u)) {
                continue;
            }
            const float raw = logits[base + v];
            float x         = penalties
                                  ? sampling_adjusted_logit(raw, draft.id_map ? draft.id_map[v] : v, cfg,
                                                            draft.overlay, draft.overlay_len)
                                  : raw;
            if (::isnan(x)) x = -CUDART_INF_F;
            const unsigned long long key = (draft.dist || target_token_allowed(cfg.target_filter, v))
                                               ? sampling_sort_key(x, v)
                                               : 0ull;
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
            const int soff = sampling_partial_stat_offset(workspace, col, tile);
            workspace.partial_max[soff]     = -CUDART_INF_F;
            workspace.partial_sum_exp[soff] = 0.0f;
        }
        return;
    }

    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const float inv_t = 1.0f / cfg.temperature;
    LocalTopKStats lse = sampling_lse_zero();

    WarpTop128 top128 = warp_top128_zero();
    for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int v            = chunk + lane;
        unsigned long long key = 0ull;
        if (v < t_end) {
            const bool allowed = (draft.logit_mask == nullptr ||
                                  (((draft.logit_mask[v >> 5] >> (v & 31)) & 1u) != 0u)) &&
                                 (draft.dist != nullptr ||
                                  target_token_allowed(cfg.target_filter, v));
            if (allowed) {
                const float raw = logits[base + v];
                float x =
                    penalties ? sampling_adjusted_logit(raw, draft.id_map ? draft.id_map[v] : v,
                                                        cfg, draft.overlay, draft.overlay_len)
                              : raw;
                if (::isnan(x)) x = -CUDART_INF_F;
                if (draft.dist == nullptr) sampling_lse_add(lse, x, inv_t);
                key = sampling_sort_key(x, v);
            }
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

__launch_bounds__(kSamplerGroupBlock) __global__ void sampling_finalize_sample_kernel(
    std::int32_t* out, const SamplingConfig* cfg_ptr, const std::int32_t* logical_positions,
    std::int32_t purpose, std::int32_t token_domain, std::int32_t num_tiles,
    SamplingWorkspace workspace, DraftArgs draft) {
    const int col            = static_cast<int>(blockIdx.y);
    const int tid            = static_cast<int>(threadIdx.x);
    const SamplingConfig cfg = *cfg_ptr;
    const bool greedy        = !(cfg.temperature > 0.0f);
    int cap                  = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    if (draft.dist != nullptr && cap > kDraftSupport) cap = kDraftSupport;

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
            const int row    = sampling_key_index(best);
            const int picked = draft.id_map ? draft.id_map[row] : row;
            out[col]         = picked;
            if (draft.count_tokens && cfg.token_counts != nullptr) {
                atomicAdd(&cfg.token_counts[picked], 1);
            }
            if (draft.dist != nullptr) { draft.dist[col].n = 0; }
        }
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ float s_full_z;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const float inv_t = 1.0f / cfg.temperature;

    WarpTop128 top128 = warp_top128_zero();
    for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
        WarpTop128 cand;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = r * 32 + lane;
            cand.k[r]     = (idx < cap)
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
        // Merge tile LSE stats across warp 0 (num_tiles <= 64).
        LocalTopKStats st = sampling_lse_zero();
        if (draft.dist == nullptr) {
            for (int t = lane; t < num_tiles; t += 32) {
                const int soff = sampling_partial_stat_offset(workspace, col, t);
                st             = sampling_lse_merge(
                    st, LocalTopKStats{workspace.partial_max[soff], workspace.partial_sum_exp[soff]},
                    inv_t);
            }
            st = sampling_lse_warp_reduce(st, inv_t);
        }
        if (lane == 0) {
            s_full_z = (draft.dist == nullptr && st.sum_exp > 0.0f && ::isfinite(st.max_logit) &&
                        ::isfinite(cand_val[0]))
                           ? (st.sum_exp * __expf((st.max_logit - cand_val[0]) * inv_t))
                           : 0.0f;
        }
    }
    __syncthreads();

    int valid_cap = cap;
    while (valid_cap > 1 && cand_idx[valid_cap - 1] < 0) --valid_cap;
    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, valid_cap, s_full_z);
    if (tid == 0) {
        const int support = n_support;
        const int row = cand_idx[sampling_pick_row(
            cfg, cfg.seed, logical_positions[col] + draft.position_offset, purpose,
            draft.draw != nullptr ? *draft.draw : 0u, prob, support)];
        const int picked = draft.id_map ? draft.id_map[row] : row;
        out[col]         = picked;
        if (draft.count_tokens && cfg.token_counts != nullptr) {
            atomicAdd(&cfg.token_counts[picked], 1);
        }
        if (draft.dist != nullptr) {
            DraftDistribution& q = draft.dist[col];
            const int q_n        = support < kDraftSupport ? support : kDraftSupport;
            q.n                  = q_n;
            for (int j = 0; j < q_n; ++j) {
                q.ids[j]   = draft.id_map ? draft.id_map[cand_idx[j]] : cand_idx[j];
                q.probs[j] = prob[j];
            }
        }
    }
}

__global__ void increment_token_counts_kernel(const std::int32_t* token_ids, std::int32_t count,
                                              std::int32_t* token_counts) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) { atomicAdd(&token_counts[token_ids[index]], 1); }
}

void check_route(std::int32_t token_domain, std::int32_t columns, const char* what) {
    if (token_domain > dims::kVocab || !sampler_route_ok(token_domain, columns)) {
        throw std::invalid_argument(std::string(what) +
                                    ": token_domain must be in (256, kVocab] and columns in "
                                    "[1, 32]");
    }
}

void launch_sample(const float* logits, std::int32_t T, std::int32_t token_domain,
                   std::int32_t row_stride, const SamplingConfig* config,
                   const std::int32_t* positions, std::int32_t purpose, std::int32_t* out,
                   const DraftArgs& draft, void* workspace, std::size_t workspace_bytes,
                   cudaStream_t stream, const char* what) {
    check_route(token_domain, T, what);
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, T);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument(std::string(what) + ": workspace too small");
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles      = partial_blocks < kSamplerMaxTiles ? partial_blocks : kSamplerMaxTiles;
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles), static_cast<unsigned int>(T));
    sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits, config, token_domain, row_stride, num_tiles, scratch, draft);
    CUDA_CHECK(cudaGetLastError());
    const dim3 final_grid(1u, static_cast<unsigned int>(T));
    sampling_finalize_sample_kernel<<<final_grid, kSamplerGroupBlock, 0, stream>>>(
        out, config, positions, purpose, token_domain, num_tiles, scratch, draft);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

std::size_t sampling_workspace_bytes(std::int32_t token_domain, std::int32_t max_columns) {
    check_route(token_domain, max_columns, "sampling_workspace_bytes");
    return make_sampling_workspace_layout(token_domain, max_columns).bytes;
}

void sample(const float* logits, std::int32_t T, std::int32_t token_domain,
            const SamplingConfig* config, const std::int32_t* positions, std::int32_t purpose,
            std::int32_t* out, void* workspace, std::size_t workspace_bytes,
            cudaStream_t stream, bool count_token, const std::uint32_t* logit_mask) {
    if (T == 0) { return; }
    DraftArgs args{};
    args.count_tokens = count_token ? 1 : 0;
    args.logit_mask   = logit_mask;
    launch_sample(logits, T, token_domain, dims::kVocab, config, positions, purpose, out, args,
                  workspace, workspace_bytes, stream, "sample");
}

void sample_drafts(const float* logits, std::int32_t rows, std::int32_t token_domain,
                   std::int32_t row_stride, const std::int32_t* id_map, const SamplingConfig* config,
                   const std::int32_t* positions, std::int32_t position_offset,
                   const std::uint32_t* draw, const std::int32_t* overlay,
                   std::int32_t overlay_len, std::int32_t* out, DraftDistribution* dist,
                   void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    if (rows == 0) { return; }
    if (row_stride < token_domain || overlay_len < 0 || (overlay_len > 0 && overlay == nullptr)) {
        throw std::invalid_argument("sample_drafts: bad row stride or overlay");
    }
    DraftArgs draft;
    draft.id_map          = id_map;
    draft.overlay         = overlay;
    draft.overlay_len     = overlay_len;
    draft.position_offset = position_offset;
    draft.draw            = draw;
    draft.dist            = dist;
    draft.count_tokens    = 0;
    launch_sample(logits, rows, token_domain, row_stride, config, positions, kSamplePurposeDraft, out,
                  draft, workspace, workspace_bytes, stream, "sample_drafts");
}

void increment_token_counts(const std::int32_t* token_ids, std::int32_t count,
                            std::int32_t* token_counts, cudaStream_t stream) {
    if (count <= 0) { return; }
    constexpr int kBlock = 256;
    increment_token_counts_kernel<<<div_up(count, kBlock), kBlock, 0, stream>>>(
        token_ids, count, token_counts);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace chonkengine::kernels
