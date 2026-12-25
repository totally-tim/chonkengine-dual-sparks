#pragma once

// Model head and token-selection kernels: embedding gather, FP32-logit argmax, sampling,
// speculative verification/acceptance, and the MTP round transition.
//
// Logits are FP32 [T][dims::kVocab]. Only vocabulary ids in [0, token_domain) participate;
// token_domain must lie in (256, dims::kVocab]. All launchers are CUDA-graph capturable: dynamic
// per-step values (positions, lengths, extents, counts) are read from device memory.
#include <cuda_bf16.h>
#include "kernels/common/spec_tree.h"

#include <cuda_runtime.h>

#include "core/model_dims.h"

#include <cstddef>
#include <cstdint>

namespace chonkengine::kernels {

// ---------------------------------------------------------------- embedding

// X[t][s][d] = float(table[tokens[t]][d]) for all streams s; emb[t][d] = table[tokens[t]][d]
// when emb is non-null. `table` is BF16 [vocab][hidden] and may be a host-mapped pointer
// (zero-copy gather); it must be 16-byte aligned.
void embed_gather(const __nv_bfloat16* table, const std::int32_t* tokens, std::int32_t T,
                  float* X, __nv_bfloat16* emb, cudaStream_t stream);

// ---------------------------------------------------------------- argmax

// out[t] = min argmax_{v < token_domain} logits[t][v] over FP32 [T][dims::kVocab] logits (ties go
// to the lower id).
void argmax(const float* logits, std::int32_t T, std::int32_t token_domain, std::int32_t* out,
            cudaStream_t stream);

// ---------------------------------------------------------------- sampling

// Counter-based RNG subkey. Distinct purposes keep draws at the same logical position separate.
enum SamplePurpose : std::int32_t {
    kSamplePurposePrefill               = 0,
    kSamplePurposeDecode                = 1,
    kSamplePurposeSpeculativeAccept     = 2,
    kSamplePurposeSpeculativeCorrection = 3,
    kSamplePurposeSpeculativeBonus      = 4,
    kSamplePurposeDraft                 = 5,
};

// Use the sign bit for prompt membership. Generated counts fit the signed context limit, so
// multiplicative repetition sees the prompt while additive penalties count only generated IDs.
inline constexpr std::int32_t kPromptSeen = INT32_MIN;

struct SamplingTokenFilter {
    // Up to four IDs (including the usual EOS deny list) travel inline in the graph input.
    int ids_inline[4]{};
    const int* ids_device = nullptr;
    int size = 0;
    bool exclude = false;
};

// Device-resident sampling parameters. token_counts is an optional device I32 [vocab]
// occurrence-count array of committed generated tokens with prompt membership in the sign bit; the
// sampling and acceptance kernels increment it for every token they emit.
struct SamplingConfig {
    float temperature          = 0.0f; // <= 0 => greedy argmax
    std::int32_t top_k         = 0;    // contract [1,128]; <=0 or >=128 keeps 128 candidates
    float top_p                = 1.0f; // >= 1 => disabled
    float min_p                = 0.0f; // <= 0 => disabled
    float presence_penalty     = 0.0f;
    float frequency_penalty    = 0.0f;
    unsigned long long seed    = 0;
    std::int32_t* token_counts = nullptr;
    float repetition_penalty   = 1.0f;
    bool replay_seed           = false;
    bool resumes_decode        = false;
    // Verify sampled drafts as one block instead of token by token. Same output distribution.
    bool block_verify          = false;
    SamplingTokenFilter target_filter{};
    // drafter proposal shaping per draft slot (0 = first draft). The block drafters
    // sample slot j from softmax(score / (temperature * draft_temp_scale[j])) cut to the shortest
    // highest-probability set reaching draft_cut[j], and record that distribution for verification
    // (so outputs stay exact). Defaults (1, 1) keep the unshaped proposal.
    float draft_temp_scale[8]  = {1, 1, 1, 1, 1, 1, 1, 1};
    float draft_cut[8]         = {1, 1, 1, 1, 1, 1, 1, 1};

    __host__ __device__ bool uses_token_counts() const noexcept {
        return repetition_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f;
    }

    // Matches sampling_full_z_for_row(): true iff top_p < 1 uses exact full-vocab Z (not clipped
    // at screened top-2048). Official Mistral default (min_p=0.005, top_p=1.0) returns false.
    __host__ __device__ bool uses_full_vocab_z(int candidate_cap) const noexcept {
        return temperature > 0.0f && min_p <= 0.0f && top_p < 1.0f &&
               (top_k <= 0 || top_k >= candidate_cap);
    }

    // True iff screened Q6Split top-2048 head would miscompute logits/Z for this row:
    // penalties, allowlist target_filter (exclusion filters only drop 1-2 IDs), or full-vocab Z.
    __host__ __device__ bool needs_exact_logits(int candidate_cap) const noexcept {
        return uses_token_counts() || (target_filter.size > 0 && !target_filter.exclude) ||
               uses_full_vocab_z(candidate_cap);
    }
};

// Workspace for sample() over at most `max_columns` (<= 32) columns.
[[nodiscard]] std::size_t sampling_workspace_bytes(std::int32_t token_domain,
                                                   std::int32_t max_columns);

/**
 * One token per logit column t < T, all columns sharing the device-resident `config`.
 * adjusted_v = logits[t][v] - presence_penalty*(c_v>0) - frequency_penalty*c_v with
 * c_v = token_counts[v] (0 when null). temperature <= 0: out[t] = min argmax adjusted_v.
 * Otherwise candidates are sorted by adjusted_v descending (lower id breaks ties); top_k keeps
 * min(top_k, 128) of them (<=0 keeps 128); weights exp((adjusted_v - max)/temperature); min_p
 * drops the suffix below min_p*max_weight; top_p keeps the shortest prefix whose cumulative weight
 * reaches top_p times the exact full-vocab surviving weight (when min_p <= 0) or surviving top-K
 * weight; at least one candidate remains; the support is renormalized and one id is drawn with the
 * counter RNG keyed by (seed, positions[t], purpose). Every selected token increments token_counts
 * when non-null. positions is device I32 [T]; out is device I32 [T].
 */
void sample(const float* logits, std::int32_t T, std::int32_t token_domain,
            const SamplingConfig* config, const std::int32_t* positions, std::int32_t purpose,
            std::int32_t* out, void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
            bool count_token = true, const std::uint32_t* logit_mask = nullptr);

// The truncated distribution a draft token was drawn from (token ids, descending probability).
// Decoupled from target kSamplerCandidateCap (128): keeping draft support at 32 is 100% exact
// under Leviathan and Sun et al. block_verify (q(x) = 0 outside top-32) while keeping MTP RDMA
// and DraftDistribution storage compact.
// n == 0: the draft is a fixed choice (an argmax or a looked-up token), a one-hot proposal.
inline constexpr std::int32_t kDraftSupport = 32;
struct alignas(16) DraftDistribution {
    std::int32_t n = 0;
    std::int32_t ids[kDraftSupport] = {};
    float probs[kDraftSupport]      = {};
};

/**
 * Draft tokens from draft-head logits FP32 [rows][row_stride] over `token_domain` draft rows;
 * `id_map` (device I32 [token_domain], or null for the identity) gives the token of each row,
 * which is what token_counts and the penalty overlay refer to. Row r's overlay is
 * overlay[0..overlay_len): tokens that precede the draft and are not yet in token_counts.
 *   temperature <= 0: out[r] = token of the penalty-adjusted row argmax; dist[r].n = 0.
 *   Otherwise: row r's truncated distribution q_r (capped to kDraftSupport = 32) is stored in
 *     dist[r] and out[r] is drawn from it with the counter RNG keyed by
 *     (seed, positions[r] + position_offset, kSamplePurposeDraft, *draw). `draw` (device U32,
 *     or null for 0) separates repeated draws for one position: a draft redrawn after a
 *     rejection is then independent of the discarded one.
 * token_counts are read, never incremented. positions is device I32 [rows]; out is device I32
 * [rows]; dist is device [rows]. The workspace is sample()'s.
 */
void sample_drafts(const float* logits, std::int32_t rows, std::int32_t token_domain,
                   std::int32_t row_stride, const std::int32_t* id_map, const SamplingConfig* config,
                   const std::int32_t* positions, std::int32_t position_offset,
                   const std::uint32_t* draw, const std::int32_t* overlay,
                   std::int32_t overlay_len, std::int32_t* out, DraftDistribution* dist,
                   void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

// token_counts[token_ids[i]] += 1 for i < count (device arrays).
void increment_token_counts(const std::int32_t* token_ids, std::int32_t count,
                            std::int32_t* token_counts, cudaStream_t stream);

// ---------------------------------------------------------------- speculative round

/**
 * Verification inputs for k drafts (current extent P = clamp(*current_extent, 0, k)):
 *   verify_ids[j] = *anchor for j == 0, drafts[j-1] for 0 < j <= P, *anchor otherwise;
 *   positions[j]  = *base_position + min(j, P)   (skipped when positions is null).
 * verify_ids/positions are device I32 [k+1].
 */
void speculative_prepare_verify_inputs(const std::int32_t* anchor, const std::int32_t* drafts,
                                       const std::int32_t* base_position,
                                       const std::int32_t* current_extent, std::int32_t k,
                                       std::int32_t* verify_ids, std::int32_t* positions,
                                       cudaStream_t stream);

// Workspace for speculative_accept() with up to `max_drafts` (<= 31) drafts.
[[nodiscard]] std::size_t speculative_accept_workspace_bytes(std::int32_t token_domain,
                                                             std::int32_t max_drafts);

/**
 * Accepts a prefix of the k drafts against the verification logits FP32 [k+1][dims::kVocab] and
 * emits one correction/bonus token. P = clamp(*current_extent, 0, k) drafts are live.
 *   Greedy (temperature <= 0): A = longest prefix with drafts[i] == argmax of column i
 *     (penalty-adjusted; without penalties target_tokens[i], the raw argmax, is used), terminal
 *     = argmax of column A.
 *   Sampling: column i's truncated distribution p_i (sample() rules, penalty overlay =
 *     drafts[0..i)) accepts drafts[i] when u q_i(drafts[i]) < p_i(drafts[i]) with
 *     u = rng(seed, L+i+1, SpeculativeAccept), where q_i is the distribution the draft was drawn
 *     from: draft_dist[i] when `draft_dist` is set, *draft_kind != 0 and its n > 0 and it
 *     holds the draft; otherwise one-hot (q_i(drafts[i]) = 1). On the first rejection the
 *     terminal is drawn from max(0, p_i - q_i) normalized (one-hot: p_i with drafts[i] removed;
 *     rng purpose SpeculativeCorrection); when all P drafts are accepted the terminal is drawn
 *     from p_P (purpose SpeculativeBonus, position L+P+1). Every emitted token is then
 *     distributed as its p_i: speculative sampling (Leviathan et al.), with acceptance
 *     probability sum_x min(p_i(x), q_i(x)). The one-hot rule is valid for any draft chosen
 *     independently of this call's random numbers.
 * With replay_seed, each column uses its plain decode draw at L+i and accepts equality.
 * L = *length before the call. Effects: licensed_tokens[0..A) = accepted drafts,
 * licensed_tokens[A] = terminal, rest 0 (device I32 [k+1]); *licensed_count = A+1;
 * *accepted = A; *anchor = terminal; *length += A+1; token_counts (if any) += emitted tokens.
 * target_tokens is device I32 [k+1] (argmax() of the logits; read only on the raw-greedy path).
 * draft_dist (device [k]) and draft_kind (device I32) may both be null.
 */
void speculative_accept(const std::int32_t* target_tokens, const float* logits,
                        const std::int32_t* drafts, const std::int32_t* current_extent,
                        std::int32_t k, std::int32_t token_domain, const SamplingConfig* config,
                        std::int32_t* length, std::int32_t* anchor,
                        std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                        std::int32_t* accepted, void* workspace, std::size_t workspace_bytes,
                        cudaStream_t stream, const DraftDistribution* draft_dist = nullptr,
                        const std::int32_t* draft_kind = nullptr);

/**
 * MTP round transition after acceptance (k = verify width - 1, A = clamp(*accepted, 0, k)):
 *   alignment_ids[j] = verify_ids[j+1] for j < A, else *next_anchor   (device I32 [k+1]; the
 *     MTP bridge input tokens);
 *   *next_extent = clamp(min(*remaining_budget - *licensed_count - 1,
 *                            max_context - *updated_frontier - 1), 0, k);
 *   for s < max(k-1, 1): ar_positions[s] = *updated_frontier + s,
 *     ar_valid[s] = (s + 1 < *next_extent)   (the extra autoregressive draft steps).
 */
void mtp_prepare_next_round(const std::int32_t* verify_ids, std::int32_t k,
                            const std::int32_t* next_anchor, const std::int32_t* accepted,
                            const std::int32_t* updated_frontier,
                            const std::int32_t* remaining_budget,
                            const std::int32_t* licensed_count, std::int32_t max_context,
                            std::int32_t* alignment_ids, std::int32_t* next_extent,
                            std::int32_t* ar_positions, std::int32_t* ar_valid,
                            cudaStream_t stream);

// ---------------------------------------------------------------- TP=2 col-parallel top-K sampling

// Binary-compatible with comm::TopKPair (4B float logit + 4B int32 global token_id).
struct alignas(8) LocalTopKEntry {
    float logit;
    std::int32_t token_id;
};
static_assert(sizeof(LocalTopKEntry) == 8);
static_assert(offsetof(LocalTopKEntry, logit) == 0);
static_assert(offsetof(LocalTopKEntry, token_id) == 4);

// Binary-compatible with comm::TopKRowStats (4B float max_logit + 4B float sum_exp).
// Holds per-rank exact online softmax summary over all finite allowed logits at cfg.temperature:
//   sum_exp = sum_v exp((adjusted_logit[v] - max_logit) / cfg.temperature).
// Merging local + peer via canonical max_logit order yields exact full-vocab Z bit-identically on
// both TP=2 ranks.
struct alignas(8) LocalTopKStats {
    float max_logit;
    float sum_exp;
};
static_assert(sizeof(LocalTopKStats) == sizeof(LocalTopKEntry));
static_assert(alignof(LocalTopKStats) == alignof(LocalTopKEntry));
static_assert(offsetof(LocalTopKStats, max_logit) == 0);
static_assert(offsetof(LocalTopKStats, sum_exp) == 4);

// Contiguous packed-tail pointer helper for [rows * K LocalTopKEntry | rows LocalTopKStats]
// buffers (exchanged in 1 single RDMA op via comm::launch_tp2_exchange_topk_with_stats).
inline LocalTopKStats* topk_packed_stats(LocalTopKEntry* base, std::int32_t rows,
                                         std::int32_t K) noexcept {
    return base ? reinterpret_cast<LocalTopKStats*>(
                      base + static_cast<std::size_t>(rows) * static_cast<std::size_t>(K))
                : nullptr;
}
inline const LocalTopKStats* topk_packed_stats(const LocalTopKEntry* base, std::int32_t rows,
                                               std::int32_t K) noexcept {
    return base ? reinterpret_cast<const LocalTopKStats*>(
                      base + static_cast<std::size_t>(rows) * static_cast<std::size_t>(K))
                : nullptr;
}

// Extracts the exact top-K (1 <= K <= 128) (adjusted_logit, global_id) entries per row
// t in [0, T) from local col-parallel logits FP32 [T][V_local]. Global id is `id_map[v]` when
// `id_map != nullptr`, else `vocab_offset + v`. Applies penalties when `cfg_dev` is non-null.
// When `stats_out != nullptr` and `cfg.temperature > 0`, also records exact local (max_logit,
// sum_exp) per row. CUDA-graph capturable.
void head_local_topk(const float* logits, std::int32_t T, std::int32_t V_local,
                     std::int32_t vocab_offset, std::int32_t K, const SamplingConfig* cfg_dev,
                     const std::uint32_t* token_counts, LocalTopKEntry* out_topk,
                     cudaStream_t stream, const std::int32_t* drafts = nullptr,
                     unsigned long long* split_ws = nullptr,
                     const std::uint32_t* logit_masks = nullptr,
                     const std::int32_t* mask_row_indices = nullptr,
                     std::int32_t mask_stride_words = 0,
                     const std::int32_t* id_map = nullptr,
                     LocalTopKStats* stats_out = nullptr);

// Batched multi-concurrency (B > 1) variant: row t uses `cfgs_per_row[t]` (if non-null) and
// `token_counts_per_row[t]` (if non-null, else falls back to `cfgs_per_row[t].token_counts`).
void head_local_topk_batched(const float* logits, std::int32_t T, std::int32_t V_local,
                             std::int32_t vocab_offset, std::int32_t K,
                             const SamplingConfig* cfgs_per_row,
                             const std::uint32_t* const* token_counts_per_row,
                             LocalTopKEntry* out_topk, cudaStream_t stream,
                             const std::int32_t* drafts = nullptr, std::int32_t verify_width = 1,
                             unsigned long long* split_ws = nullptr,
                             const std::uint32_t* logit_masks = nullptr,
                             const std::int32_t* mask_row_indices = nullptr,
                             std::int32_t mask_stride_words = 0,
                             const std::int32_t* id_map = nullptr,
                             LocalTopKStats* stats_out = nullptr);

// Speculative tree variant: node u's penalty overlay walks its exact ancestor tokens
// `tree->tokens[tree->ancestors[u][1..depth[u]]]` (bit-exact under presence/frequency penalties).
void head_local_topk_tree(const float* logits, std::int32_t M, std::int32_t V_local,
                          std::int32_t vocab_offset, std::int32_t K, const SamplingConfig* cfg_dev,
                          const SpecTreeDesc* tree_dev, LocalTopKEntry* out_topk,
                          cudaStream_t stream, const std::uint32_t* logit_masks = nullptr,
                          const std::int32_t* mask_row_indices = nullptr,
                          std::int32_t mask_stride_words = 0,
                          const std::int32_t* id_map = nullptr,
                          LocalTopKStats* stats_out = nullptr);

// Fast split-V top-K extractor for speculative verification and MTP drafting.
// Greedy rows emit one winner and K-1 sentinels; sampling rows retain all K entries.
// Supports runtime `local_vocab % 32 == 0`, optional `id_map` (FR-Spec sharded shortlist),
// optional `stats_out` (exact per-row full-shard online softmax `(max_logit, sum_exp)`), and
// tree/linear masks on all architectures.
void head_verify_topk(const float* logits, std::int32_t rows, std::int32_t local_vocab,
                      std::int32_t offset, std::int32_t k, const SamplingConfig* cfgs,
                      LocalTopKEntry* out, void* workspace, std::size_t workspace_bytes,
                      cudaStream_t stream, const SpecTreeDesc* tree,
                      const std::int32_t* drafts = nullptr, std::int32_t width = 1,
                      const std::uint32_t* masks = nullptr, const std::int32_t* mask_rows = nullptr,
                      const std::int32_t* id_map = nullptr,
                      LocalTopKStats* stats_out = nullptr);

// Merges `local_topk[t]` (K) + `peer_topk[t]` (K) into a bit-identical globally sorted Top-K
// (ties broken deterministically by lower token_id, independent of rank ordering), then applies
// temperature / top_k / min_p / top_p (using exact full-vocab Z from `local_stats` + `peer_stats`
// when provided and `min_p <= 0`) / greedy argmax with counter-based SplitMix64 RNG.
// Pure (does not mutate token_counts); CUDA-graph capturable.
void head_sample_from_merged_topk(const LocalTopKEntry* local_topk,
                                  const LocalTopKEntry* peer_topk, std::int32_t T,
                                  std::int32_t K, const SamplingConfig* cfg_dev,
                                  std::uint64_t seed, const std::uint64_t* step_counter_dev,
                                  std::int32_t* sampled_tokens, float* sampled_probs,
                                  cudaStream_t stream,
                                  const LocalTopKStats* local_stats = nullptr,
                                  const LocalTopKStats* peer_stats = nullptr);

// Batched multi-concurrency (B > 1) variant: row t uses `cfgs_per_row[t]` (nullable -> greedy),
// `seeds_per_row[t]` (nullable -> cfgs_per_row[t].seed or 0), and `step_counters_per_row[t]`
// (nullable -> 0).
void head_sample_from_merged_topk_batched(
    const LocalTopKEntry* local_topk, const LocalTopKEntry* peer_topk, std::int32_t T,
    std::int32_t K, const SamplingConfig* cfgs_per_row, const std::uint64_t* seeds_per_row,
    const std::uint64_t* step_counters_per_row, std::int32_t* sampled_tokens,
    float* sampled_probs, cudaStream_t stream,
    const LocalTopKStats* local_stats = nullptr,
    const LocalTopKStats* peer_stats = nullptr);

} // namespace chonkengine::kernels
