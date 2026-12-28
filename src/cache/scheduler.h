#pragma once

#include "cache/gdn_pool_allocator.h"
#include "cache/kv_allocator.h"
#include "cache/radix_tree.h"
#include "core/model_dims.h"
#include "chonkengine/types.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace chonkengine::cache {

enum class RequestPriority : std::uint8_t {
    Interactive = 0,
    Normal = 1,
    Batch = 2,
};

struct SchedulerConfig {
    int max_running = 32;
    int max_pending = 128;
    int prefill_chunk_size = 1024;
    // Optional wider chunk cap when decoding_ is completely empty (0 = use prefill_chunk_size).
    int cold_prefill_chunk_size = 0;
    // Adaptive chunk cap for multi-chunk long prefills while decoding_ is active (0 = disabled).
    int mixed_prefill_chunk_size = 0;
    // Optional tighter mixed chunk cap when decoding_.size() >= high_load_decode_threshold (0 = use mixed_prefill_chunk_size).
    int high_load_mixed_prefill_chunk_size = 0;
    int high_load_decode_threshold = 8;
    int checkpoint_interval = 4096;
    int decode_priority_ratio = 2;
    // Optional dynamic decode_priority_ratio ceiling for heavy/long-context prefills
    // (0 = fixed decode_priority_ratio).
    int max_decode_priority_ratio = 0;
    int short_prefill_threshold = 256;
    int reserve_pages_per_running = 4;
    int default_spec_width = 8;
    int high_batch_spec_width = 4;
    int high_batch_threshold = 2;
    int min_prompt_split_tokens = 512;
    // Minimum uncached tokens required before splitting at aligned prompt-end (A-64 / A).
    // Skipping splits on tiny warm tails (< 2 pages) eliminates double-pass TTFT stalls and enables
    // PrefillBatch packing while preserving multi-turn checkpoints on >= 128-tok continuations.
    int min_uncached_prompt_split_tokens = 128;
    // Block-boundary interruptible / layer-sliced prefill while decoding_ is active:
    // 0 = disabled (full 0..kLayers pass). > 0 = initial/fallback blocks per slice.
    int layer_sliced_prefill_blocks = 0;
    // Online ms/block target slice budget when layer_sliced_prefill_blocks > 0 (0 = fixed block count).
    float layer_slice_budget_ms = 0.0f;
    // Optional ITL-deadline target (ms) for adaptive prefill slice budgeting while decoding_ is
    // active (0 = fixed layer_slice_budget_ms). Keeps solo prefill (decoding_.empty()) untouched.
    float target_p95_itl_ms = 0.0f;
    // Optional continuous ms-credit decode share in (0, 0.95] when layer-sliced prefill is active
    // alongside decoders (0 = legacy integer decode_priority_ratio).
    float mixed_decode_share = 0.0f;
    // Mixed prefill chunk size when layer-sliced prefill is active (0 = fall back to mixed/prefill).
    // Keeping 1024-2048 tokens preserves MoE expert amortization while block slicing caps decode stalls.
    int sliced_mixed_prefill_chunk_size = 0;
    std::uint32_t max_context = 0;  // 0 = unbounded in unit tests
};

// Rank 0 -> Rank 1 broadcastable execution plan for a single engine step.
struct StepPlan {
    enum class Kind : std::uint8_t {
        Idle = 0,
        PrefillChunk = 1,
        DecodeBatch = 2,
        Shutdown = 3,
        PrefillBatch = 4,
        VisionSlice = 5,
        DiscardVision = 6,
    };

    struct CheckpointOp {
        enum class Type : std::uint8_t {
            Restore = 0,
            Save = 1,
        };
        using enum Type;

        Type type = Restore;
        std::int32_t active_slot = -1;
        std::int32_t ckpt_slot = -1;
        std::int32_t dflash_tip_slot = -1;

        [[nodiscard]] bool operator==(const CheckpointOp&) const noexcept = default;
    };

    struct PrefillChunkPlan {
        std::int32_t active_slot = -1;
        std::uint64_t request_id = 0;
        std::uint32_t start_pos = 0;
        std::vector<TokenId> tokens;
        // Generated history needed to rebuild penalty counts on resumed final prefill.
        std::vector<TokenId> repetition_prompt;
        std::vector<TokenId> penalty_history;
        // Physical KV pages covering [start_pos .. start_pos + tokens.size()).
        std::vector<std::int32_t> kv_pages_for_chunk;
        // Delta (or initial full) update to the request's physical block table starting at
        // `block_table_offset` pages so Rank 1 stays bit-identical without resending all pages.
        std::uint32_t block_table_offset = 0;
        std::vector<std::int32_t> block_table_delta;
        bool is_final_chunk = false;
        // This final chunk ends in a generated token, even when penalty_history is empty.
        bool resumes_decode = false;
        // True on cold start (start_pos == 0 with no Restore op) to zero active GDN/PLE state.
        bool reset_active_slot = false;
        // Exact PLE n-gram history immediately preceding `start_pos` for bit-identical TP=2.
        TokenId history_prev1 = dims::kEosToken;
        TokenId history_prev2 = dims::kEosToken;
        std::int32_t rope_delta = 0;
        bool enable_dflash = false;
        ResolvedSamplingParameters sampling;
        TokenId forced_token = -1;
        TokenFilter token_filter;
        bool has_logit_mask = false;
        // Optional in-pass GDP checkpoint inside this chunk (0 = disabled; multiple of kPageSize
        // strictly in (0, tokens.size())). Saves bit-identical (rec_state, conv_state, last_hidden)
        // at start_pos + in_pass_ckpt_offset directly into in_pass_ckpt_slot without splitting!
        std::uint32_t in_pass_ckpt_offset = 0;
        std::int32_t in_pass_ckpt_slot = -1;
        // Resumable block range [block_begin, block_end) within [0, kLayers).
        std::int32_t block_begin = 0;
        std::int32_t block_end = dims::kLayers;

        [[nodiscard]] bool is_first_slice() const noexcept { return block_begin == 0; }
        [[nodiscard]] bool is_last_slice() const noexcept { return block_end >= dims::kLayers; }
        [[nodiscard]] bool operator==(const PrefillChunkPlan& other) const noexcept;
    };

    struct DecodeEntry {
        std::int32_t active_slot = -1;
        std::uint64_t request_id = 0;
        std::uint32_t pos = 0;
        TokenId last_token = 0;
        std::int32_t spec_width = 1;
        std::uint32_t block_table_offset = 0;
        std::vector<std::int32_t> kv_pages_delta;
        ResolvedSamplingParameters sampling;
        bool enable_dflash = false;
        std::uint32_t seq_step = 0;
        std::int32_t rope_delta = 0;
        TokenId forced_token = -1;
        TokenFilter token_filter;
        bool has_logit_mask = false;
        std::int32_t forced_count = 0;
        std::int32_t max_valid_drafts = -1;
        bool has_override_drafts = false;
        bool override_keep_dflash_dists = false;
        std::vector<TokenId> override_drafts;
        // Optional rank-0 PromptLookup proposal, shared by linear and tree verification.
        std::vector<TokenId> lookup_drafts;
        float lookup_log_prob = 0.0f;
        bool lookup_confident = false;

        [[nodiscard]] bool operator==(const DecodeEntry& other) const noexcept;
    };

    Kind kind = Kind::Idle;
    std::uint64_t step_id = 0;
    std::vector<CheckpointOp> pre_ops;
    std::vector<CheckpointOp> post_ops;
    PrefillChunkPlan prefill;
    std::vector<PrefillChunkPlan> prefill_batch;
    std::vector<DecodeEntry> decode_entries;

    [[nodiscard]] bool operator==(const StepPlan& other) const noexcept;

    // Exact little-endian binary serialization for Rank 0 -> Rank 1 OOB broadcast.
    [[nodiscard]] std::vector<std::uint8_t> serialize() const;
    [[nodiscard]] static StepPlan deserialize(std::span<const std::uint8_t> bytes);
    [[nodiscard]] static std::vector<std::uint8_t> serialize_ops(
        std::span<const CheckpointOp> ops);
    [[nodiscard]] static std::vector<CheckpointOp> deserialize_ops(
        std::span<const std::uint8_t> bytes);
};

struct RequestSpec {
    std::uint64_t request_id = 0;  // 0 = scheduler assigns monotonic ID
    std::vector<TokenId> prompt_tokens;
    // Optional per-page vision hashes (empty for text-only requests).
    std::vector<std::uint64_t> page_vision_hashes;
    std::uint32_t max_new_tokens = 256;
    ResolvedSamplingParameters sampling;
    std::vector<TokenId> stop_tokens{dims::kEosToken};
    bool allow_prefix_reuse = true;
    bool enable_dflash = true;
    std::int32_t rope_delta = 0;
    bool has_vision = false;
    bool enable_lookup = false;  // Can verify proposals without a draft model or its checkpoint.
    RequestPriority priority = RequestPriority::Normal;
};

struct PrefillChunkResult {
    std::uint64_t request_id = 0;
    // Sampled first token produced when `is_final_chunk == true`.
    std::optional<TokenId> first_generated_token;
    bool finished = false;
    FinishReason finish_reason = FinishReason::None;
    int next_max_spec_width = 0;
    // The encoder still holds a partial image or rows needed by a later chunk.
    bool retains_vision = false;
    // Measured wall time of this prefill slice/chunk (ms) for online ms/block budgeting.
    double slice_elapsed_ms = 0.0;
};

struct DecodeStepResult {
    std::uint64_t request_id = 0;
    // Newly accepted tokens (1..spec_width). The final element becomes the next step's last_token.
    std::vector<TokenId> accepted_tokens;
    bool finished = false;
    FinishReason finish_reason = FinishReason::None;
    bool allow_gen_end_checkpoint = true;
    int next_max_spec_width = 0;
};

struct CompletedRequestInfo {
    std::uint64_t request_id = 0;
    FinishReason finish_reason = FinishReason::None;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t matched_prefix_tokens = 0;
    std::vector<TokenId> generated_tokens;
};

struct SchedulerMetrics {
    std::uint64_t submitted_requests = 0;
    std::uint64_t completed_requests = 0;
    std::uint64_t cancelled_requests = 0;
    std::uint64_t preemptions_total = 0;
    std::uint64_t context_capacity_aborts = 0;
    std::uint64_t prefill_steps = 0;
    std::uint64_t decode_steps = 0;
    std::uint64_t idle_steps = 0;
    std::size_t waiting_requests = 0;
    std::size_t prefilling_requests = 0;
    std::size_t decoding_requests = 0;
};

// Continuous batching chunked-prefill scheduler with decode-priority interleaving, Level-3 GDN
// checkpointing, instant cancellation, and KV-pressure preemption safety.
class Scheduler {
public:
    Scheduler(SchedulerConfig config, KvBlockAllocator& kv_alloc, ActiveSlotPool& active_pool,
              GdnCheckpointPool& gdn_pool, DFlashTipCache& dflash_tips, RadixTree& radix_tree);

    // Enqueues a new request. Throws RequestError(InvalidRequest) on empty prompt or
    // RequestError(Overloaded) when waiting queue is at `max_pending`. Returns assigned request_id.
    std::uint64_t submit_request(RequestSpec spec);

    // Immediately removes a waiting request, or marks a running request cancelled to be reaped at
    // the top of `next_step()` (or upon completion of its in-flight step). Returns true if found.
    bool cancel_request(std::uint64_t request_id);

    // Produces the next Rank-0/Rank-1 executable StepPlan (Idle, PrefillChunk, PrefillBatch,
    // or DecodeBatch).
    // A vision slice uses no KV pages or active model state. There is no finish
    // call. The same chunk is eligible again after the next decode turn.
    using NeedsVisionSlice = std::function<bool(const StepPlan::PrefillChunkPlan&)>;
    [[nodiscard]] StepPlan next_step(const NeedsVisionSlice& vision = {});

    // Commits completed prefill chunk progress, aligned 64-tok Radix prefix segments + checkpoints,
    // and transitions final chunks into the decoding set.
    void finish_prefill_chunk(const PrefillChunkResult& result);

    // Commits a completed packed multi-request short prefill batch (StepPlan::Kind::PrefillBatch).
    void finish_prefill_batch(std::span<const PrefillChunkResult> results);

    // Commits decode step tokens, triggers stop/max_new_tokens retirement, saves aligned gen-end
    // checkpoints (returned so caller can enqueue final D2D copies on the current stream before
    // the next step reuses freed active slots), and releases finished/cancelled requests.
    std::vector<StepPlan::CheckpointOp> finish_decode_step(
        std::span<const DecodeStepResult> results);

    // Retire a complete verified terminal batch without advancing KV/GDN or saving a checkpoint.
    void finish_host_terminal(std::span<const DecodeStepResult> results);

    // Request history through the current anchor. Borrow only until the
    // in-flight decode finishes. A restored KV checkpoint excludes the anchor.
    [[nodiscard]] std::span<const TokenId> decode_context(const StepPlan::DecodeEntry& entry) const {
        const auto& tokens = running_.at(entry.request_id).all_tokens;
        if (tokens.empty() || tokens.size() != std::size_t(entry.pos) + 1 ||
            tokens.back() != entry.last_token) {
            return {};
        }
        return tokens;
    }

    // Drains recently completed/cancelled request summaries.
    [[nodiscard]] std::vector<CompletedRequestInfo> take_completed();

    [[nodiscard]] bool empty() const noexcept {
        return waiting_.empty() && prefilling_.empty() && decoding_.empty();
    }
    [[nodiscard]] bool step_in_flight() const noexcept { return step_in_flight_; }
    [[nodiscard]] std::size_t waiting_count() const noexcept { return waiting_.size(); }
    [[nodiscard]] std::size_t running_count() const noexcept {
        return prefilling_.size() + decoding_.size();
    }
    [[nodiscard]] std::size_t prefilling_count() const noexcept { return prefilling_.size(); }
    [[nodiscard]] std::size_t decoding_count() const noexcept { return decoding_.size(); }
    [[nodiscard]] const SchedulerConfig& config() const noexcept { return config_; }
    [[nodiscard]] int batch_spec_width_for(int active_dec,
                                           std::uint32_t max_ctx_pos = 0u) const noexcept;
    // Feeds live decode step wall time (ms) into ITL-deadline slice budgeting and continuous
    // ms-credit duty-cycle pacing. Safe to call after every DecodeBatch step.
    void observe_decode_timing(double decode_step_ms) noexcept;
    [[nodiscard]] SchedulerMetrics metrics() const noexcept;

    // Verifies scheduler + allocator + radix invariants when idle or between steps.
    void validate_invariants() const;

private:
    struct PendingRequest {
        std::uint64_t request_id = 0;
        std::vector<TokenId> prompt_tokens;
        std::vector<std::uint64_t> page_vision_hashes;
        std::uint32_t original_prompt_tokens = 0;
        std::uint32_t max_new_tokens = 0;
        ResolvedSamplingParameters sampling;
        std::vector<TokenId> stop_tokens;
        bool allow_prefix_reuse = true;
        bool enable_dflash = true;
        bool enable_lookup = false;
        std::int32_t rope_delta = 0;
        bool has_vision = false;
        // Preserved across preemption so metrics and completion info remain accurate.
        std::vector<TokenId> generated_tokens;
        bool resumed_from_preemption = false;
        std::uint32_t initial_matched_tokens = 0;
        RequestPriority priority = RequestPriority::Normal;
        std::uint32_t hol_skip_count = 0;
    };

    enum class PrefillClass { Regular, Short, Warm };
    struct RunningRequest {
        std::uint64_t request_id = 0;
        std::int32_t active_slot = -1;
        RadixNodeId locked_node_id = kInvalidNodeId;

        std::vector<TokenId> prompt_tokens;
        std::vector<std::uint64_t> page_vision_hashes;
        std::uint32_t original_prompt_tokens = 0;
        std::uint32_t max_new_tokens = 0;
        ResolvedSamplingParameters sampling;
        std::vector<TokenId> stop_tokens;
        bool allow_prefix_reuse = true;
        bool enable_dflash = true;
        bool enable_lookup = false;
        std::int32_t rope_delta = 0;
        bool has_vision = false;
        RequestPriority priority = RequestPriority::Normal;
        int max_spec_width_override = 0;

        // Full token stream: prompt_tokens + generated_tokens.
        // Tokens [0 .. pos) have been processed through KV/GDN.
        std::vector<TokenId> all_tokens;
        std::vector<TokenId> generated_tokens;
        std::uint32_t matched_tokens = 0;
        std::uint32_t initial_matched_tokens = 0;
        std::uint32_t prefill_pos = 0;
        std::uint32_t pos = 0;
        std::uint32_t committed_tokens = 0;
        std::uint32_t last_ckpt_pos = 0;
        std::uint32_t common_tokens = 0;
        TokenId last_token = 0;

        // Physical KV block table: matched pages (pinned by locked_node_id) + allocated_pages.
        std::vector<std::int32_t> block_table;
        // Pages allocated directly for this request (must be decref'd on release/preempt).
        std::vector<std::int32_t> allocated_pages;

        std::int32_t pending_restore_ckpt = -1;
        bool needs_full_block_table_sync = true;
        PrefillClass prefill_class = PrefillClass::Regular;
        bool has_run_any_step = false;
        bool resumed_from_preemption = false;
        bool cancelled = false;
        bool is_decoding = false;
        std::uint64_t admit_seq = 0;

        void start_at(RadixNodeId node, std::uint32_t tokens, std::int32_t checkpoint) {
            locked_node_id = node;
            pending_restore_ckpt = checkpoint;
            matched_tokens = prefill_pos = pos = committed_tokens = last_ckpt_pos = tokens;
            if (!resumed_from_preemption) initial_matched_tokens = tokens;
        }

        bool can_follow(const RunningRequest& /*owner*/, RadixNodeId base) const {
            return !has_run_any_step && !resumed_from_preemption && allocated_pages.empty() &&
                   !cancelled && allow_prefix_reuse && !has_vision && rope_delta == 0 &&
                   locked_node_id == base;
        }

        // In-flight prefill chunk tracking.
        std::uint32_t in_flight_end_pos = 0;
        bool in_flight_final_chunk = false;
        std::int32_t in_flight_mid_save_ckpt = -1;
        std::uint32_t in_flight_mid_save_pos = 0;
        std::int32_t in_flight_save_ckpt = -1;
        std::uint32_t in_flight_save_pos = 0;
        std::int32_t in_flight_block_begin = 0;
        std::int32_t in_flight_block_end = dims::kLayers;

        // Resumable mid-chunk slice cursor (valid iff slice_next_block > 0).
        std::int32_t slice_next_block = 0;
        std::uint32_t slice_start_pos = 0;
        std::uint32_t slice_end_pos = 0;
        bool slice_is_final_chunk = false;
        bool slice_should_save_ckpt = false;
        std::uint32_t slice_save_pos = 0;

        // Reusable per-active-slot rolling 64-tok page-boundary checkpoint saved mid-decode
        // and committed into RadixTree at gen_end so off-page turns retain floor(pos/64)*64.
        std::int32_t rolling_ckpt_slot = -1;
        std::uint32_t rolling_ckpt_pos = 0;
    };

    void reap_cancelled();
    void admit_waiting();
    StepPlan build_prefill_step(const NeedsVisionSlice& vision);
    StepPlan build_decode_step();
    // On failure the requester has been requeued or completed. Its reference is invalid.
    bool ensure_kv_pages_for_request(RunningRequest& requester, std::size_t needed,
                                     StepPlan* active_decode_plan);
    bool preempt_victim(std::uint64_t protected_request_id, StepPlan* active_decode_plan);
    void preempt_request(std::uint64_t victim_id, StepPlan* active_decode_plan);
    bool commit_segment_to_radix(RunningRequest& req, std::uint32_t end_pos,
                                 std::int32_t ckpt_slot, bool attach_dflash_tip,
                                 std::int32_t* out_tip_slot);
    std::uint32_t shared_prefill_end(const RunningRequest& owner, std::uint32_t end,
                                     bool& out_shared_boundary) const;
    void share_prefill_checkpoint(const RunningRequest& owner, RadixNodeId base);
    void commit_single_prefill_result(const PrefillChunkResult& result);
    void release_running_request(std::uint64_t request_id, FinishReason reason);
    void release_waiting_request(std::deque<PendingRequest>::iterator it, FinishReason reason);
    [[nodiscard]] bool is_stop_token(const RunningRequest& req, TokenId tok) const noexcept;
    [[nodiscard]] std::uint32_t effective_long_prefill_chunk_size() const noexcept;
    [[nodiscard]] int effective_decode_priority_ratio() const noexcept;
    [[nodiscard]] std::int32_t choose_slice_end(std::int32_t block_begin, std::uint32_t chunk_len,
                                                std::uint32_t end_pos,
                                                bool is_final_chunk) const noexcept;
    void observe_slice_timing(std::int32_t block_begin, std::int32_t block_end,
                              std::uint32_t chunk_len, std::uint32_t end_pos,
                              bool is_final_chunk, double elapsed_ms) noexcept;
    [[nodiscard]] std::int32_t alloc_ckpt_slot_with_eviction();
    void erase_from_phase_list(std::uint64_t request_id);

    SchedulerConfig config_;
    KvBlockAllocator& kv_alloc_;
    ActiveSlotPool& active_pool_;
    GdnCheckpointPool& gdn_pool_;
    DFlashTipCache& dflash_tips_;
    RadixTree& radix_;

    std::uint64_t next_request_id_ = 1;
    std::uint64_t step_id_ = 0;
    std::uint32_t decode_seq_counter_ = 0;
    std::uint64_t admit_clock_ = 0;
    int consecutive_decode_steps_ = 0;
    bool decode_due_ = false;
    std::uint64_t deferred_prefill_ = 0;
    bool step_in_flight_ = false;
    StepPlan::Kind in_flight_kind_ = StepPlan::Kind::Idle;
    std::uint64_t in_flight_prefill_req_ = 0;
    std::vector<std::uint64_t> in_flight_prefill_batch_reqs_;
    std::vector<std::uint64_t> in_flight_decode_reqs_;

    std::deque<PendingRequest> waiting_;
    std::unordered_map<std::uint64_t, RunningRequest> running_;
    std::deque<std::uint64_t> prefilling_;
    std::uint64_t vision_owner_ = 0;
    std::uint64_t slice_owner_ = 0;
    double slice_ms_per_unit_ = 1.8;      // calibrated ms per non-DSA block weight unit at T=1024
    double slice_dsa_ms_per_unit_ = 1.8;  // calibrated ms per DSA block weight unit at T=1024
    bool slice_ms_observed_ = false;
    bool slice_dsa_ms_observed_ = false;
    double ema_decode_step_ms_ = 12.5;
    bool decode_ms_observed_ = false;
    double prefill_debt_ms_ = 0.0;
    std::vector<std::uint64_t> decoding_;
    std::vector<CompletedRequestInfo> completed_;

    SchedulerMetrics metrics_{};
};

}  // namespace chonkengine::cache
