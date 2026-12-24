#pragma once

// Unified continuous-batching decode/verify/MTP step runner for Mistral 5 Nano (B = 1..32).
// Runs bucketed CUDA graphs over (B_bucket, T_bucket) with zero-copy mapped host I/O,
// TP=1 & TP=2 col-parallel Top-K exchange, lossless Leviathan speculative verification,
// batched GDP fold, per-slot penalty counts, StructuredOutputMatcher logit masking,
// and built-in 3-token MTP drafting.
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/host_memory.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/step_kernels.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <tuple>
#include <vector>

namespace chonkengine::model {

struct BatchDecodeEntry {
    int32_t active_slot = -1;
    int32_t anchor      = 0;
    int32_t pos0        = 0;
    int32_t forced_token = -1;  // >= 0 forces exact token output (e.g. thinking budget </THINK>)
    std::span<const int32_t> override_drafts;  // non-empty => prompt lookup / forced prefix drafts
    int32_t forced_count = 0;                  // draft prefix accepted unconditionally
    int32_t max_valid_drafts = -1;             // Current verify cap. -1 accepts all cached drafts.
    kernels::SamplingConfig sampling{};
    uint64_t seed = 0;
    bool enable_mtp = false;  // Maintain the MTP cache, including on temporarily forced rows.
    std::span<const uint32_t* const> local_logit_masks;  // per verify column; null = unmasked
    int32_t eos_token = dims::kTokEos;
    int32_t next_mtp_drafts = -1;  // 0 appends cache only. -1 follows the caller's verify cap.
    int32_t remaining_output_tokens = -1;  // Before this step, or -1 if unbounded.
};

struct BatchDecodeOutput {
    std::array<int32_t, kStepMaxTokens> licensed{};
    int32_t licensed_count = 0;
    int32_t accepted       = 0;
    int32_t offered        = 0;
    int32_t forced         = 0;  // drafts accepted unconditionally, part of offered
    int32_t anchor         = -1;
    bool used_mtp          = false;
    bool used_override     = false;
    bool allow_gen_end_checkpoint = true;
    double seconds         = 0.0;

    [[nodiscard]] std::span<const int32_t> tokens() const noexcept {
        return {licensed.data(), static_cast<std::size_t>(licensed_count)};
    }
};

class BatchStepRunner {
public:
    explicit BatchStepRunner(ModelRuntime& rt, bool use_graphs = true);
    ~BatchStepRunner();
    BatchStepRunner(const BatchStepRunner&)            = delete;
    BatchStepRunner& operator=(const BatchStepRunner&) = delete;

    // Resets per-slot penalty counts (marking prompt membership and optional resumed generated
    // history) and clears cached MTP drafts/state.
    void reset_slot(int32_t active_slot, std::span<const int32_t> prompt = {},
                    std::span<const int32_t> generated = {});

    // Device pointer to per-slot [kVocab] token counts (for prefill first-token penalties).
    [[nodiscard]] int32_t* slot_token_counts_dev(int32_t active_slot) noexcept {
        if (active_slot < 0 || active_slot >= max_running_) return nullptr;
        return slot_token_counts_dev_ + static_cast<std::size_t>(active_slot) * dims::kVocab;
    }

    // Notes newly emitted tokens into a slot's penalty table (after prefill or restore).
    void note_slot_tokens(int32_t active_slot, std::span<const int32_t> tokens);

    // Peek currently cached MTP drafts for `active_slot` (0..3 tokens).
    [[nodiscard]] std::span<const int32_t> peek_slot_drafts(int32_t active_slot) const noexcept;

    // Invalidate cached MTP drafts for `active_slot` (e.g. when constrained output changes state).
    void clear_slot_drafts(int32_t active_slot) noexcept;

    // Notes `first_token` in penalty table and immediately runs initial 0..3-token MTP draft from
    // `rt_.slot_last_hidden(active_slot)` so decode step 1 verifies at width 2..4.
    void draft_after_prefill(int32_t active_slot, int32_t first_token, int32_t prompt_len,
                             const kernels::SamplingConfig& sampling, uint64_t seed,
                             bool enable_mtp, int32_t max_drafts = kMtpDrafts);

    struct PrefillDraftItem {
        int32_t active_slot = -1;
        int32_t first_token = 0;
        int32_t prompt_len  = 0;
        kernels::SamplingConfig sampling{};
        uint64_t seed = 0;
        bool enable_mtp = false;
        int32_t max_drafts = kMtpDrafts;
    };

    void draft_after_prefill_batch(std::span<const PrefillDraftItem> items);

    // Runs one continuous-batching decode/verify step across `entries` (1..max_running),
    // commits GDP state, saves committed trunk hidden states, and refreshes 3-token MTP drafts
    // for all MTP-enabled slots.
    std::vector<BatchDecodeOutput> step(std::span<const BatchDecodeEntry> entries);

    // Drops all captured CUDA graphs.
    void reset_graphs();

    // Pre-captures hot (B, T) CUDA graphs so the first request pays zero capture overhead.
    void warmup_graphs();

    [[nodiscard]] bool has_mtp() const noexcept { return rt_.has_mtp(); }

private:
    using GraphKey         = std::tuple<int32_t, int32_t, int32_t, bool>;     // (B, T, max_keys, compute_logits)
    using MtpGraphKey      = std::tuple<int32_t, int32_t, int32_t>;           // (commit_count, depth, max_keys_bucket)
    using MtpBatchGraphKey = std::tuple<int32_t, int32_t, int32_t, int32_t>;  // (B_bucket, nt_w, depth, max_keys_bucket)

    static int32_t select_batch_bucket(int32_t actual_b) noexcept;
    DecodeGraphExecutable& get_or_capture_graph(int32_t B_bucket, int32_t T_bucket,
                                                int32_t max_keys, bool compute_logits = true);
    void enqueue_step_graph(int32_t B_bucket, int32_t T_bucket, int32_t max_keys,
                            bool compute_logits, cudaStream_t s);
    DecodeGraphExecutable& get_or_capture_mtp_graph(int32_t commit_count, int32_t depth,
                                                    int32_t max_keys);
    void enqueue_mtp_graph(int32_t commit_count, int32_t depth, int32_t max_keys, cudaStream_t s);
    DecodeGraphExecutable& get_or_capture_mtp_batch_graph(int32_t B_bucket, int32_t nt_w,
                                                          int32_t depth, int32_t max_keys);
    void enqueue_mtp_batch_graph(int32_t B_bucket, int32_t nt_w, int32_t depth, int32_t max_keys,
                                 cudaStream_t s);

    // Runs 1..3-token MTP drafting for a single active slot using its committed hidden states
    // (`commit_count` rows at `slot_mtp_hidden_dev_[slot]`) and committed tokens `commit_toks`.
    void run_mtp_draft_slot(int32_t slot, int32_t mtp_start_pos, int32_t commit_count,
                            std::span<const int32_t> commit_toks,
                            const kernels::SamplingConfig& sampling, uint64_t seed,
                            int32_t requested_depth = kMtpDrafts);

    struct MtpBatchJob {
        int32_t slot = -1;
        int32_t mtp_start_pos = 0;
        int32_t commit_count = 0;
        std::array<int32_t, kStepMaxTokens> commit_toks{};
        kernels::SamplingConfig sampling{};
        uint64_t seed = 0;
        int32_t depth = kMtpDrafts;
    };

    // Batched 1..3-token MTP drafting for K >= 2 concurrent slots: reads lm_head & mtp_layers.0
    // ONCE per depth across all K slots (3x-8x faster than serial drafting at B=2..16!).
    void run_mtp_draft_batch(std::span<const MtpBatchJob> jobs);

    ModelRuntime& rt_;
    bool use_graphs_     = true;
    int32_t max_running_ = 1;

    // Device & mapped host I/O for CUDA-graphed trunk steps.
    DeviceBuffer dev_buf_;
    MappedHostBuffer host_io_;
    BatchStepInDev* in_dev_                = nullptr;
    BatchStepOutDev* out_dev_              = nullptr;
    kernels::SamplingConfig* seq_cfgs_dev_ = nullptr;
    kernels::SamplingConfig* row_cfgs_dev_ = nullptr;
    int32_t* batch_block_tables_dev_       = nullptr;
    int32_t* slot_token_counts_dev_        = nullptr;  // [max_running][kVocab]
    kernels::DraftDistribution* slot_mtp_dists_dev_ = nullptr;  // [max_running][kMtpDrafts]
    __nv_bfloat16* slot_mtp_hidden_dev_    = nullptr;  // [max_running][kStepMaxTokens][kHidden]

    // Dedicated device + mapped host I/O for CUDA-graphed 3-token MTP drafting.
    DeviceBuffer mtp_scratch_dev_;
    MappedHostBuffer mtp_host_io_;
    MtpStepInDev* mtp_in_dev_               = nullptr;
    MtpStepInDev* mtp_in_host_              = nullptr;
    const MtpStepInDev* mtp_in_mapped_      = nullptr;
    MtpStepOutDev* mtp_out_host_            = nullptr;
    MtpStepOutDev* mtp_out_mapped_          = nullptr;
    MtpBatchInDev* mtp_batch_in_dev_        = nullptr;
    MtpBatchInDev* mtp_batch_in_host_       = nullptr;
    const MtpBatchInDev* mtp_batch_in_mapped_ = nullptr;
    MtpBatchOutDev* mtp_batch_out_host_     = nullptr;
    MtpBatchOutDev* mtp_batch_out_mapped_   = nullptr;
    int32_t* mtp_btable_dev_                = nullptr;  // [kMaxBatchSeqs * max_pages_per_seq]
    __nv_bfloat16* mtp_commit_h_dev_        = nullptr;  // [kStepMaxTokens][kHidden]
    __nv_bfloat16* mtp_prev_h_dev_          = nullptr;  // [kMaxBatchSeqs][kHidden]
    kernels::SamplingConfig* mtp_cfg_dev_   = nullptr;  // [kMaxBatchSeqs]
    int32_t* mtp_drafts_dev_                = nullptr;  // [kMtpDrafts * kMaxBatchSeqs]
    kernels::DraftDistribution* mtp_tmp_dists_dev_ = nullptr;  // [kMtpDrafts * kMaxBatchSeqs]
    kernels::LocalTopKEntry* mtp_local_topk_dev_   = nullptr;  // [kMaxBatchSeqs * kDraftSupport]
    kernels::LocalTopKEntry* mtp_peer_topk_dev_    = nullptr;  // [kMaxBatchSeqs * kDraftSupport]
    int32_t* mtp_toks_dev_                  = nullptr;  // [kStepMaxTokens] (for note_slot_tokens)

    // Logit mask buffers (optional structured output / forced tool_choice).
    DeviceBuffer mask_dev_;
    std::unique_ptr<PinnedHostBuffer> mask_stage_;
    std::size_t mask_words_ = 0;

    BatchStepInDev* in_host_        = nullptr;
    BatchStepOutDev* out_host_      = nullptr;
    const BatchStepInDev* in_mapped_ = nullptr;
    BatchStepOutDev* out_mapped_    = nullptr;

    // Per-slot host-mirrored MTP draft cache.
    std::vector<std::array<int32_t, kMtpDrafts>> slot_mtp_drafts_;
    std::vector<int32_t> slot_mtp_count_;

    std::map<GraphKey, std::unique_ptr<DecodeGraphExecutable>> graphs_;
    std::map<MtpGraphKey, std::unique_ptr<DecodeGraphExecutable>> mtp_graphs_;
    std::map<MtpBatchGraphKey, std::unique_ptr<DecodeGraphExecutable>> mtp_batch_graphs_;
};

}  // namespace chonkengine::model
