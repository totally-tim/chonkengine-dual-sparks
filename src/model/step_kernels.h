#pragma once

// Device-side glue kernels for Mistral 5 Nano continuous-batching decode, verify, and multi-token MTP.
#include "core/model_dims.h"
#include "kernels/common/spec_tree.h"
#include "kernels/head/head.h"
#include "kernels/head/head_tiles.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace chonkengine::model {

inline constexpr int32_t kStepMaxTokens  = dims::kMaxStepTokens;  // 8
inline constexpr int32_t kMtpDrafts      = 5;  // up to 5 autoregressive MTP drafts (<= kStepMaxTokens - 1)
inline constexpr int32_t kMaxBatchSeqs   = 32;
inline constexpr int32_t kMaxBatchTokens = kMaxBatchSeqs * kStepMaxTokens;  // 256

static_assert(kMtpDrafts >= dims::kMtpDepth && kMtpDrafts < kStepMaxTokens,
              "kMtpDrafts must fit verify width");

// Matches block_verify gating in batched_verify_accept_kernel: disable constrained speculation
// under seeded stochastic replay (replay_seed && temperature > 0) for bit-exact determinism.
__host__ __device__ inline constexpr bool allow_constrained_spec(
    const kernels::SamplingConfig& cfg) noexcept {
    return !(cfg.replay_seed && cfg.temperature > 0.0f);
}

struct alignas(16) BatchStepInDev {
    int32_t tokens[kMaxBatchTokens];        // [B * T], 0 for padded seqs
    int32_t positions[kMaxBatchTokens];     // [B * T], -1 for padded seqs
    int32_t drafts[kMaxBatchTokens];        // [B * T], drafts[b*T + 0..draft_counts[b]-1]
    kernels::HeadTiles head_tiles;          // compact 32-token tile skip mask + exact_row_mask
    int32_t mask_row_idx[kMaxBatchTokens];  // [B * T], -1 unconstrained, >= 0 mask slot
    int32_t active_slots[kMaxBatchSeqs];    // [B], -1 for padded seqs
    int32_t pos0[kMaxBatchSeqs];            // [B], -1 for padded seqs
    int32_t forced_tokens[kMaxBatchSeqs];   // [B], -1 for ordinary sampling
    int32_t forced_count[kMaxBatchSeqs];    // [B], 0..T-1 deterministic fast-forward drafts
    int32_t draft_counts[kMaxBatchSeqs];    // [B], 0..T-1
    int32_t draft_kind[kMaxBatchSeqs];      // [B], 0 = one-hot (lookup/greedy), 1 = MTP DraftDistribution
    int32_t enable_mtp[kMaxBatchSeqs];      // [B], 1 if slot drafts next 1..kMtpDrafts MTP tokens
    uint32_t seq_steps[kMaxBatchSeqs];      // [B], RNG counter
    int32_t remaining_tokens[kMaxBatchSeqs];  // [B], 0 = unbounded (used by conditional bridge)
    int32_t seq_eos_tokens[kMaxBatchSeqs];    // [B], per-seq EOS when has_seq_eos != 0
    int32_t has_seq_eos;                      // 0 => use eos_token kernel arg; non-zero => seq_eos_tokens[b]
    int32_t pad_eos[3];
    kernels::SamplingConfig cfgs[kMaxBatchSeqs];  // [B]
};

struct alignas(16) BatchStepOutDev {
    int32_t licensed[kMaxBatchTokens];         // [B * T]
    int32_t licensed_count[kMaxBatchSeqs];     // [B], 0 for padded seqs, 1..T for active
    int32_t accepted[kMaxBatchSeqs];           // [B], 0..T-1
    int32_t anchor[kMaxBatchSeqs];             // [B], -1 for padded seqs
};

// Nanosecond GPU timestamps recorded inside a fused verify+MTP CUDA graph (zero event overhead).
struct alignas(16) FusedStepTimingDev {
    uint64_t t_start_ns;
    uint64_t t_mid_ns;
    uint64_t t_end_ns;
    uint64_t pad;
};

static_assert(sizeof(BatchStepInDev) % 16 == 0, "BatchStepInDev must be 16B-aligned");
static_assert(sizeof(BatchStepOutDev) % 16 == 0, "BatchStepOutDev must be 16B-aligned");
static_assert(sizeof(FusedStepTimingDev) % 16 == 0, "FusedStepTimingDev must be 16B-aligned");

// Compact copies between device-mapped host memory and device memory.
void step_copy_batch_in(BatchStepInDev* dst, const BatchStepInDev* src, int32_t B,
                        int32_t T_per_seq, cudaStream_t s,
                        FusedStepTimingDev* timing_mapped = nullptr);
void step_copy_batch_out(BatchStepOutDev* dst, const BatchStepOutDev* src, int32_t B,
                         int32_t T_per_seq, cudaStream_t s);

// Expands per-sequence SamplingConfigs into per-row configs (binding per-slot token_counts)
// and gathers each active sequence's physical KV block table from state_block_tables[slot].
void step_batch_prep(const BatchStepInDev* in, int32_t B, int32_t T_per_seq,
                     int32_t* slot_token_counts, const int32_t* state_block_tables,
                     int32_t max_pages_per_seq, kernels::SamplingConfig* seq_cfgs_out,
                     kernels::SamplingConfig* row_cfgs_out, int32_t* batch_block_tables_out,
                     cudaStream_t s);

// Batched exact Top-K merge + greedy / lossless Leviathan / Sun et al. block_verify across B seqs.
// Works for both TP=1 (peer_topk == nullptr) and TP=2 (peer_topk != nullptr), with decoupled
// target K <= kSamplerCandidateCap (128) + optional full-vocab stats and draft support <= 32.
// Updates per-slot token_counts and writes out->{licensed, licensed_count, accepted, anchor}.
void step_batched_verify_accept(const kernels::LocalTopKEntry* local_topk,
                                const kernels::LocalTopKEntry* peer_topk, int32_t B,
                                int32_t T_per_seq, int32_t K, const BatchStepInDev* in,
                                const kernels::SamplingConfig* seq_cfgs, BatchStepOutDev* out,
                                const kernels::DraftDistribution* slot_draft_dists,
                                int32_t eos_token, cudaStream_t s,
                                const kernels::LocalTopKStats* local_stats = nullptr,
                                const kernels::LocalTopKStats* peer_stats = nullptr);

// Samples one MTP draft per row (B rows) from local (+ optional TP=2 peer) Top-K entries,
// writing `out_tokens[b]` and `out_dists[b]` (n=0 for greedy, truncated q capped to 32 for
// sampled), using per-sequence SamplingConfig + draft slot index `draft_idx` + step counter.
void step_mtp_sample_from_topk(const kernels::LocalTopKEntry* local_topk,
                               const kernels::LocalTopKEntry* peer_topk, int32_t B, int32_t K,
                               const kernels::SamplingConfig* seq_cfgs,
                               const int32_t* positions, int32_t draft_idx,
                               const uint32_t* draw_counters, int32_t* out_tokens,
                               kernels::DraftDistribution* out_dists, cudaStream_t s);

// Gather `num_rows` arbitrary BF16 rows of width `cols` from `src` into contiguous `dst`.
struct PackedRowGatherTable {
    int32_t row_indices[kMaxBatchSeqs];
    int32_t num_rows = 0;
};

void step_gather_rows_bf16(const __nv_bfloat16* src, const PackedRowGatherTable& table,
                           int32_t cols, __nv_bfloat16* dst, cudaStream_t s);

// Gather committed trunk hidden states `ws.hidden[b * T_per_seq .. +licensed_count[b])` into
// per-slot contiguous buffer `slot_hidden_pool[slot * kStepMaxTokens * kHidden]` for MTP step 0.
void step_save_committed_hidden(const __nv_bfloat16* trunk_hidden, int32_t B, int32_t T_per_seq,
                                const int32_t* active_slots, const int32_t* licensed_count,
                                __nv_bfloat16* slot_hidden_pool, cudaStream_t s);

// -----------------------------------------------------------------------------
// CUDA-graphed multi-token MTP drafting device I/O (captures up to kMtpDrafts in 1 graph!).
// -----------------------------------------------------------------------------
struct alignas(16) MtpStepInDev {
    int32_t slot;
    int32_t commit_count;
    int32_t commit_toks[kStepMaxTokens];
    int32_t pos0[kStepMaxTokens];
    int32_t dpos[kMtpDrafts];
    uint32_t draw_ctr;
    kernels::SamplingConfig cfg;
};

struct alignas(16) MtpStepOutDev {
    int32_t drafts[kMtpDrafts];
    int32_t actual_depth;  // drafted depth written by conditional early-exit (0 if unused)
    int32_t choose_tree4;  // 0=linear, 1=Tree-3/4 (depth 1/2), 5/6/7=Tree-5/6/7
    int32_t b1;            // Pass-0 without-replacement second token (-1 if unavailable)
};

static_assert(sizeof(MtpStepInDev) % 16 == 0, "MtpStepInDev must be 16B-aligned");
static_assert(sizeof(MtpStepOutDev) % 16 == 0, "MtpStepOutDev must be 16B-aligned");
static_assert(sizeof(MtpStepOutDev) == 32, "MtpStepOutDev stays 32 bytes");

void step_mtp_prep(const MtpStepInDev* in_mapped, MtpStepInDev* in_dev,
                   int32_t* slot_token_counts, const int32_t* state_block_tables,
                   int32_t max_pages_per_seq, const __nv_bfloat16* slot_hidden_pool,
                   int32_t* mtp_btable_out, __nv_bfloat16* mtp_commit_h_out,
                   kernels::SamplingConfig* mtp_cfg_out, cudaStream_t s,
                   int32_t cfg_copies = 1);

struct MtpTreeTailOutDev;

void step_mtp_finish(const int32_t* drafts_dev, const kernels::DraftDistribution* tmp_dists,
                     const MtpStepInDev* in_dev, kernels::DraftDistribution* slot_dists_pool,
                     MtpStepOutDev* out_mapped, cudaStream_t s,
                     FusedStepTimingDev* timing_mapped = nullptr,
                     const int32_t* actual_depth_dev = nullptr,
                     const int32_t* choose_tree4_dev = nullptr,
                     const int32_t* b1_dev = nullptr,
                     kernels::DraftDistribution* slot_tree_dists_pool = nullptr,
                     const int32_t* tail_p1_toks = nullptr,
                     const int32_t* tail_p2_toks = nullptr,
                     const kernels::DraftDistribution* tail_p1_dists = nullptr,
                     const kernels::DraftDistribution* tail_p2_dists = nullptr,
                     MtpTreeTailOutDev* tail_out_mapped = nullptr);

// Single-CTA GPU bridge from B=1 trunk verify-accept output directly into MTP draft inputs
// inside a unified CUDA graph (eliminating the inter-graph host sync and CPU round-trip).
// Populates `mtp_in_dev`, `mtp_btable_out`, right-aligned `mtp_commit_h_out` [W][kHidden]
// (left padding slots [0..W-cnt) get pos0=-1 and zeroed hidden so dsa_kv_append /
// dsa_indexer_prepare skip them and row W-1 always holds the terminal committed token),
// and `mtp_cfg_out`. Optionally records `timing_mapped->t_mid_ns`.
void step_verify_to_mtp_bridge(
    const BatchStepInDev* batch_in_dev, const BatchStepOutDev* batch_out_dev,
    const kernels::SamplingConfig* seq_cfgs, const __nv_bfloat16* trunk_hidden,
    const int32_t* state_block_tables, int32_t max_pages_per_seq, int32_t W, int32_t depth,
    const uint32_t* draw_ctr_mapped, MtpStepInDev* mtp_in_dev, int32_t* mtp_btable_out,
    __nv_bfloat16* mtp_commit_h_out, kernels::SamplingConfig* mtp_cfg_out,
    FusedStepTimingDev* timing_mapped, cudaStream_t s);

// -----------------------------------------------------------------------------
// CUDA-graphed batched MTP drafting device I/O (captures B in {2,3,4,6,8,12,16,24,32}!).
// -----------------------------------------------------------------------------
struct alignas(16) MtpBatchInDev {
    int32_t B_active;
    int32_t nt_w;
    int32_t max_depth;
    int32_t pad;
    int32_t slots[kMaxBatchSeqs];
    int32_t commit_count[kMaxBatchSeqs];
    int32_t depth[kMaxBatchSeqs];
    int32_t copy_pages[kMaxBatchSeqs];
    int32_t nt_toks[kMaxBatchTokens];
    int32_t nt_pos[kMaxBatchTokens];
    int32_t term_toks[kMaxBatchSeqs];
    int32_t dpos[kMtpDrafts][kMaxBatchSeqs];
    uint32_t draw_ctr[kMaxBatchSeqs];
    kernels::SamplingConfig cfgs[kMaxBatchSeqs];
};

struct alignas(16) MtpBatchOutDev {
    int32_t drafts[kMtpDrafts][kMaxBatchSeqs];
    int32_t actual_depth[kMaxBatchSeqs];
};

static_assert(sizeof(MtpBatchInDev) % 16 == 0, "MtpBatchInDev must be 16B-aligned");
static_assert(sizeof(MtpBatchOutDev) % 16 == 0, "MtpBatchOutDev must be 16B-aligned");

// When `fused_stage0 == false`: copies `nt_w` non-terminal tokens/hiddens into `mtp_commit_h_out`
// and terminal hidden into `mtp_prev_h_out` (2-stage batched Depth-0).
// When `fused_stage0 == true`: `nt_w = W_c` (1..kStepMaxTokens); `nt_toks/nt_pos` hold right-aligned
// committed tokens (`pos = -1` on left pad, terminal at `b*W_c + W_c - 1`), and `mtp_commit_h_out`
// receives right-aligned `slot_hidden_pool[slot][0..cnt)` with zeroed left padding (drives BOTH
// batched `d=0` `cache_only` AND fused batched Depth-0 Stage A+B via `last_row_only=true`).
void step_mtp_batch_prep(const MtpBatchInDev* in_mapped, MtpBatchInDev* in_dev, int32_t B_bucket,
                         int32_t nt_w, int32_t* slot_token_counts,
                         const int32_t* state_block_tables, int32_t max_pages_per_seq,
                         const __nv_bfloat16* slot_hidden_pool, int32_t* mtp_btable_out,
                         __nv_bfloat16* mtp_commit_h_out, __nv_bfloat16* mtp_prev_h_out,
                         kernels::SamplingConfig* mtp_cfg_out, cudaStream_t s,
                         bool fused_stage0 = false);

void step_mtp_batch_finish(const int32_t* drafts_dev, const kernels::DraftDistribution* tmp_dists,
                           const MtpBatchInDev* in_dev, int32_t B_bucket, int32_t max_depth,
                           kernels::DraftDistribution* slot_dists_pool, MtpBatchOutDev* out_mapped,
                           cudaStream_t s, FusedStepTimingDev* timing_mapped = nullptr,
                           const int32_t* actual_depth_dev = nullptr);

// Batched device-side bridge from B >= 2 trunk verify-accept output directly into batched MTP
// inputs inside a single CUDA graph (eliminates mid-step host sync and overlaps gdp_fold_batched).
// Reads requested per-slot `depth[b]`, `copy_pages[b]` (valid KV pages), and `draw_ctr[b]` from
// `mtp_batch_in_mapped`, handles EOS / remaining-token / page-bound / padded-slot masking on GPU,
// and copies right-aligned committed hidden rows directly from `trunk_hidden` into
// `mtp_commit_h_out` (T_bucket > 1) or `mtp_prev_h_out` (T_bucket == 1).
void step_batched_verify_to_mtp_bridge(
    const BatchStepInDev* batch_in_dev, const BatchStepOutDev* batch_out_dev,
    const kernels::SamplingConfig* seq_cfgs, const __nv_bfloat16* trunk_hidden,
    const int32_t* state_block_tables, int32_t max_pages_per_seq, int32_t B_bucket,
    int32_t T_bucket, int32_t max_depth, int32_t eos_token, int32_t capacity,
    const MtpBatchInDev* mtp_batch_in_mapped, MtpBatchInDev* mtp_batch_in_dev,
    int32_t* mtp_btable_out, __nv_bfloat16* mtp_commit_h_out, __nv_bfloat16* mtp_prev_h_out,
    kernels::SamplingConfig* mtp_cfg_out, FusedStepTimingDev* timing_mapped, cudaStream_t s,
    float* batch_cum_reach_dev = nullptr, int32_t* batch_actual_depth_dev = nullptr);

// -----------------------------------------------------------------------------
// Lossless B=1 Speculative Tree Verification & Parallel T=2 MTP Tree Drafting.
// -----------------------------------------------------------------------------
struct alignas(16) TreeStepInDev {
    kernels::SpecTreeDesc tree;
    int32_t positions[kernels::kSpecTreeMaxNodes];
    kernels::SamplingConfig cfg;
    uint32_t seq_step;
    int32_t eos_token;
    int32_t force_exact;       // non-zero => force exact full-vocab lm_head (penalties/allowlist/full-Z)
    int32_t remaining_tokens;  // 0 = unbounded (used by conditional 1-graph tree bridge)
};
static_assert(sizeof(TreeStepInDev) % 16 == 0, "TreeStepInDev must be 16B-aligned");

struct alignas(16) MtpPass0OutDev {
    int32_t a1;
    int32_t b1;
    int32_t top1_id;
    int32_t top2_id;
    float top1_prob;
    float top2_prob;
    int32_t pad[2];
};
static_assert(sizeof(MtpPass0OutDev) % 16 == 0, "MtpPass0OutDev must be 16B-aligned");

struct alignas(16) MtpTreeTailInDev {
    int32_t slot;
    int32_t tree_nodes;  // M in {4, 5, 6, 7}
    int32_t a1;
    int32_t b1;
    int32_t pos_pass1[2];
    int32_t pos_pass2[2];
    uint32_t draw_ctr_1[2];
    uint32_t draw_ctr_2[2];
    kernels::SpecTreeDesc tree_pass1;
    kernels::SpecTreeDesc tree_pass2;
};
static_assert(sizeof(MtpTreeTailInDev) % 16 == 0, "MtpTreeTailInDev must be 16B-aligned");

struct alignas(16) MtpTreeTailOutDev {
    int32_t a2;
    int32_t b2;
    int32_t a3;
    int32_t b3;
};
static_assert(sizeof(MtpTreeTailOutDev) % 16 == 0, "MtpTreeTailOutDev must be 16B-aligned");

void step_copy_tree_in(TreeStepInDev* dst, const TreeStepInDev* src, cudaStream_t s,
                       FusedStepTimingDev* timing_mapped = nullptr);

void step_tree_prep(const TreeStepInDev* in, int32_t* slot_token_counts,
                    const int32_t* state_block_tables, int32_t max_pages_per_seq,
                    kernels::SamplingConfig* seq_cfg_out, int32_t* block_table_out,
                    cudaStream_t s);

// 100% lossless B=1 tree verify-accept (greedy, replay_seed, and exact SpecInfer/Sequoia
// without-replacement residual verification). Emits BatchStepOutDev (slot 0) and SpecTreeCommit.
// Works for both TP=1 (peer_topk == nullptr) and TP=2 (peer_topk != nullptr), with decoupled
// target K <= kSamplerCandidateCap (128) + optional full-vocab stats and draft support <= 32.
void step_tree_verify_accept(const kernels::LocalTopKEntry* local_topk,
                             const kernels::LocalTopKEntry* peer_topk, int32_t M, int32_t K,
                             const TreeStepInDev* in, const kernels::SamplingConfig* seq_cfg,
                             const kernels::DraftDistribution* slot_tree_dists,
                             BatchStepOutDev* out, kernels::SpecTreeCommit* commit_out,
                             cudaStream_t s,
                             const kernels::LocalTopKStats* local_stats = nullptr,
                             const kernels::LocalTopKStats* peer_stats = nullptr);

// Gather winning-path trunk hidden states `trunk_hidden[commit->path[k]]` into
// `slot_hidden_pool[commit->active_slot * kStepMaxTokens + k]` for k = 0..commit->count - 1.
void step_save_committed_hidden_tree(const __nv_bfloat16* trunk_hidden,
                                     const kernels::SpecTreeCommit* commit,
                                     __nv_bfloat16* slot_hidden_pool, cudaStream_t s);

// Pass 0 top-2 MTP sampler: draws `a1` from q_0 and without-replacement `b1` from q_0 \ {a1}
// (or top-1 / top-2 with calibrated softmax(temp=1) confidence on greedy), saves q_0 to both
// linear and tree distribution pools, and writes MtpPass0OutDev to mapped host memory.
void step_mtp_sample_top2_from_topk(const kernels::LocalTopKEntry* local_topk,
                                    const kernels::LocalTopKEntry* peer_topk, int32_t K,
                                    const kernels::SamplingConfig* seq_cfg,
                                    const int32_t* pos_dev, const uint32_t* draw_ctr_dev,
                                    const MtpStepInDev* in_dev, int32_t* out_a1_dev,
                                    kernels::DraftDistribution* out_dist_tmp_dev,
                                    kernels::DraftDistribution* slot_linear_dists_pool,
                                    kernels::DraftDistribution* slot_tree_dists_pool,
                                    MtpPass0OutDev* out_mapped, cudaStream_t s);

void step_copy_mtp_tree_tail_in(MtpTreeTailInDev* dst, const MtpTreeTailInDev* src,
                                int32_t* toks_pass1_out, cudaStream_t s);

void step_mtp_tree_tail_finish(const MtpTreeTailInDev* in_dev, const int32_t* pass1_toks,
                               const int32_t* pass2_toks,
                               const kernels::DraftDistribution* pass1_dists,
                               const kernels::DraftDistribution* pass2_dists,
                               kernels::DraftDistribution* slot_linear_dists_pool,
                               kernels::DraftDistribution* slot_tree_dists_pool,
                               MtpTreeTailOutDev* out_mapped, cudaStream_t s);

// -----------------------------------------------------------------------------
// CUDA 12.4+ / 13.0 Conditional Graph helpers (device-side cudaGraphSetConditional).
// 0-KL invariant: early-exit & Tree-4(2+1) selection depend strictly on proposal
// distribution `q_d` stats (`top1_prob`, `top2_prob`), NEVER on realized `q_d(X_d)`.
// -----------------------------------------------------------------------------
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
struct CondMtpEarlyExitParams {
    cudaGraphConditionalHandle cont_handle  = 0;        // IF/SWITCH handle gating depth d+1 (0 = unused)
    cudaGraphConditionalHandle tree4_handle = 0;        // optional IF handle for Tree-4(2+1) flag
    float* cum_reach_dev                    = nullptr;  // device [1] running R_d (init 1.0f at bridge)
    float* top2_prob_dev                    = nullptr;  // device [1] q_0 top2_prob for Tree-7 reach_b
    int32_t* actual_depth_dev               = nullptr;  // device [1] drafted depth (0..max_depth)
    int32_t* choose_tree4_dev               = nullptr;  // device [1] 0=lin, 3=Tree3, 4=Tree4, 5..7=Tree5..7
    int32_t* out_b1_dev                     = nullptr;  // device [1] without-replacement b1 from d=0
    const int32_t* eos_token_dev            = nullptr;  // optional device [1] per-request EOS token
    float min_reach_prob                    = 0.21f;    // continue d->d+1 iff R_d * top1_prob >= thresh
    float tree4_min_top2_prob               = 0.16f;    // Tree-4(2+1) iff top2 >= min && top1 < max
    float tree4_max_top1_prob               = 0.65f;
    float tree56_min_top2_prob              = 0.22f;    // Tree-5/6/7 Pass-1 T=2 dual-branch gate
    float tree56_max_top1_prob              = 0.78f;
    float tree_draft_temp_scale             = 0.0f;     // >0: Pass-0 scale override on T>0.35 tree steps (1.0=unsharpened)
    int32_t allow_tree4                     = 0;        // 1 if Tree-4(2+1) / Tree-3(1+1) is legal this step
    int32_t allow_tree3                     = 0;        // 1: Tree-3 on top1<min_reach; 2: force Tree-3 (depth==2)
    int32_t tree_max_m                      = 4;        // max dynamic tree width (4 or 5..7)
    int32_t max_depth                       = 1;        // configured max depth (1..kMtpDrafts)
};

// Device-side prep inside CUDA 13.0 conditional Pass-1 T=2 dual-branch node (Tree-5/6/7):
// replicates h_0 into mtp_prev_h_out[0..1], replicates dsa_selected[0..2048) if needed,
// and populates mtp_tail_in_dev + p1_in_toks directly from device state (zero host sync).
void step_cond_tree_prep_pass1(const MtpStepInDev* mtp_in_dev, const int32_t* a1_dev,
                               const int32_t* b1_dev, const __nv_bfloat16* mtp_hid_in,
                               __nv_bfloat16* mtp_prev_h_out, int32_t* dsa_selected,
                               int32_t max_keys, MtpTreeTailInDev* tail_in_dev,
                               int32_t* p1_in_toks_out, cudaStream_t s);

// Conditional T=2 Pass-1 dual-branch sampler inside 1-graph cond_graph/cond_tree_graph:
// samples a2 & b2, stores distributions into p1_dists[0..1], and sets pass2_switch_handle
// (0=Tree-5, 1=Tree-6 [a2], 2=Tree-7 [a2,b2]) strictly from q_0/q_1 stats (0.0000 KL).
void step_mtp_sample_tree_pass1_cond(
    const kernels::LocalTopKEntry* local_topk, const kernels::LocalTopKEntry* peer_topk, int32_t K,
    const kernels::SamplingConfig* seq_cfgs, const MtpTreeTailInDev* tail_in_dev,
    int32_t* p1_out_toks, kernels::DraftDistribution* p1_out_dists, int32_t* lin_a2_dev,
    kernels::DraftDistribution* lin_d1_dev, const CondMtpEarlyExitParams& cond, cudaStream_t s);

// Batched (B >= 2) conditional early-exit MTP sampler for Pass d (0..max_depth-1):
// runs in 1 single CTA (8 warps, 3 KiB SMEM) over B_bucket <= 32 slots, updates per-slot
// cum_reach_dev[b] & actual_depth_dev[b], masks out dpos[d+1..max_depth-1][b] = -1 for
// early-exiting slots (skipping their MoE!), and sets cont_handle = 1 iff >= 1 slot continues
// to Pass d+1 (strictly 0.0000 KL, bit-identical across TP=2 ranks!).
void step_mtp_sample_from_topk_cond_batched(
    const kernels::LocalTopKEntry* local_topk, const kernels::LocalTopKEntry* peer_topk,
    int32_t B_bucket, int32_t K, const kernels::SamplingConfig* seq_cfgs,
    MtpBatchInDev* in_dev, int32_t draft_idx, int32_t max_depth, float min_reach_prob,
    int32_t eos_token, int32_t* out_tokens, kernels::DraftDistribution* out_dists,
    float* batch_cum_reach_dev, int32_t* batch_actual_depth_dev,
    cudaGraphConditionalHandle cont_handle, cudaStream_t s);

// Left-aligns committed `[0..cnt)` tokens, positions, and hidden states into `mtp_in_dev` and
// `mtp_commit_h_out` for a CUDA 13.0 SWITCH(0..W) Pass-0 node, setting `switch_commit_handle`
// to `0` on EOS / budget exhaustion / context limit (else `cnt` in `1..W`) and `run_mtp_handle`
// to `1` iff `switch_val > 0`. Also resets `cum_reach_dev = 1.0f`, `actual_depth_dev = 0`,
// `choose_tree4_dev = 0`, `out_b1_dev = -1` when non-null.
void step_verify_to_mtp_bridge_cond(
    const BatchStepInDev* batch_in_dev, const BatchStepOutDev* batch_out_dev,
    const kernels::SamplingConfig* seq_cfgs, const __nv_bfloat16* trunk_hidden,
    const int32_t* state_block_tables, int32_t max_pages_per_seq, int32_t W, int32_t depth,
    int32_t eos_token, int32_t max_context, const uint32_t* draw_ctr_mapped,
    MtpStepInDev* mtp_in_dev, int32_t* mtp_btable_out, __nv_bfloat16* mtp_commit_h_out,
    kernels::SamplingConfig* mtp_cfg_out,
    cudaGraphConditionalHandle switch_commit_handle,
    cudaGraphConditionalHandle run_mtp_handle,
    float* cum_reach_dev, int32_t* actual_depth_dev, int32_t* choose_tree4_dev,
    int32_t* out_b1_dev, FusedStepTimingDev* timing_mapped, cudaStream_t s);

// Tree-verify equivalent of step_verify_to_mtp_bridge_cond: gathers winning-path hidden states
// `trunk_hidden[commit->path[0..cnt)]` into BOTH `slot_hidden_pool` (even on EOS for page-boundary
// checkpoints) and left-aligned `mtp_commit_h_out`, populates `mtp_in_dev` + `mtp_btable_out`,
// records `timing_mapped->t_mid_ns`, and sets `switch_commit_handle` (`0` or `cnt` in
// `1..max_commit`) + `run_mtp_handle` inside a single CUDA 13.0 conditional tree graph.
void step_tree_verify_to_mtp_bridge_cond(
    const TreeStepInDev* tree_in_dev, const BatchStepOutDev* batch_out_dev,
    const kernels::SpecTreeCommit* commit, const kernels::SamplingConfig* seq_cfg,
    const __nv_bfloat16* trunk_hidden, const int32_t* state_block_tables,
    int32_t max_pages_per_seq, int32_t max_commit, int32_t depth, int32_t max_context,
    const uint32_t* draw_ctr_mapped, MtpStepInDev* mtp_in_dev, int32_t* mtp_btable_out,
    __nv_bfloat16* mtp_commit_h_out, __nv_bfloat16* slot_hidden_pool,
    kernels::SamplingConfig* mtp_cfg_out,
    cudaGraphConditionalHandle switch_commit_handle,
    cudaGraphConditionalHandle run_mtp_handle,
    float* cum_reach_dev, int32_t* actual_depth_dev, int32_t* choose_tree4_dev,
    int32_t* out_b1_dev, FusedStepTimingDev* timing_mapped, cudaStream_t s);

// Conditional Pass-0 top-2 MTP sampler: writes a1/b1 + q_0 distribution and sets `cond.cont_handle`
// (and optional `cond.tree4_handle`) strictly from q_0 stats (`top1_prob`, `top2_prob`, 0.0000 KL).
void step_mtp_sample_top2_from_topk_cond(
    const kernels::LocalTopKEntry* local_topk, const kernels::LocalTopKEntry* peer_topk, int32_t K,
    const kernels::SamplingConfig* seq_cfg, const int32_t* pos_dev, const uint32_t* draw_ctr_dev,
    const MtpStepInDev* in_dev, int32_t* out_a1_dev,
    kernels::DraftDistribution* out_dist_tmp_dev,
    kernels::DraftDistribution* slot_linear_dists_pool,
    kernels::DraftDistribution* slot_tree_dists_pool, MtpPass0OutDev* out_mapped,
    const CondMtpEarlyExitParams& cond, cudaStream_t s);

// Conditional depth `draft_idx >= 1` MTP sampler: updates `R_{d+1} = R_d * top1_prob(q_d)`,
// sets `cond.cont_handle = 0` when `Tree-4(2+1)` finishes Pass 1 (`draft_idx == 1`) or when
// `R_{d+1} < cond.min_reach_prob` or `draft_idx + 1 >= cond.max_depth` (0.0000 KL).
void step_mtp_sample_from_topk_cond(
    const kernels::LocalTopKEntry* local_topk, const kernels::LocalTopKEntry* peer_topk, int32_t B,
    int32_t K, const kernels::SamplingConfig* seq_cfgs, const int32_t* positions,
    int32_t draft_idx, const uint32_t* draw_counters, int32_t* out_tokens,
    kernels::DraftDistribution* out_dists, const CondMtpEarlyExitParams& cond, cudaStream_t s);
#endif

}  // namespace chonkengine::model
