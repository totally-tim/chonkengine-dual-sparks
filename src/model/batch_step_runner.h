#pragma once

// Unified continuous-batching decode/verify/MTP step runner for Mistral 5 Nano (B = 1..32).
// Runs bucketed CUDA graphs over (B_bucket, T_bucket) with zero-copy mapped host I/O,
// TP=1 & TP=2 col-parallel Top-K exchange (decoupled target K=128+stats vs draft K=32+id_map),
// lossless Leviathan / block_verify / SpecInfer tree verification (including Tree-4 (2+1) and
// hybrid SAM+MTP grafted trees), CUDA-graphed batched d=0 cache-only & fused Depth-0 MTP,
// 0-KL q_d-stat early exit, per-row exact_row_mask, and CUDA 13.0 Conditional 1-Graph
// (SWITCH(0..W) + IF + parallel gdp_fold_stream).
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/host_memory.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/step_kernels.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <span>
#include <tuple>
#include <utility>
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
    bool has_any_logit_mask = false;  // True if ANY TP shard has a non-null logit mask this step.
    std::span<const uint32_t* const> local_logit_masks;  // per verify column; null = unmasked
    int32_t eos_token = dims::kTokEos;
    int32_t next_mtp_drafts = -1;  // 0 appends cache only. -1 follows the caller's verify cap.
    int32_t remaining_output_tokens = -1;  // Before this step, or -1 if unbounded.
    // Optional B=1 medium-confidence SAM/PromptLookup continuation (e.g., match_len in [3..7])
    // grafted onto the slot's neural MTP tree via spec_tree_graft_lookup() with 0.0000 KL.
    std::span<const int32_t> lookup_graft_drafts{};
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
    double verify_ms       = 0.0;  // trunk verify/decode wall time in ms
    double draft_ms        = 0.0;  // MTP drafting wall time in ms (0 if no MTP draft ran)
    int32_t verified_drafts        = 0;   // unified batch verify width - 1 (T_bucket - 1)
    int32_t active_verified_drafts = -1;  // sum of non-filler verified draft rows across batch (-1 = full)
    int32_t drafted_depth          = 0;   // max MTP depth drafted after this step (0 if cache-only/none)
    int32_t max_keys_bucket        = 0;   // DSA context bucket (max_keys) used for this step

    [[nodiscard]] std::span<const int32_t> tokens() const noexcept {
        return {licensed.data(), static_cast<std::size_t>(licensed_count)};
    }
};

class BatchStepRunner {
public:
    static constexpr std::size_t kMaxCachedGraphs = 96;

    explicit BatchStepRunner(ModelRuntime& rt, bool use_graphs = true);
    ~BatchStepRunner();
    BatchStepRunner(const BatchStepRunner&)            = delete;
    BatchStepRunner& operator=(const BatchStepRunner&) = delete;

    // Resets per-slot penalty counts (marking prompt membership and optional resumed generated
    // history) and clears cached MTP drafts/state. When `uses_penalties` is false, skips
    // allocating the 512 KiB pageable host counts buffer and H2D transfer completely.
    void reset_slot(int32_t active_slot, std::span<const int32_t> prompt = {},
                    std::span<const int32_t> generated = {}, bool uses_penalties = true);

    // Device pointer to per-slot [kVocab] token counts (for prefill first-token penalties).
    [[nodiscard]] int32_t* slot_token_counts_dev(int32_t active_slot) noexcept {
        if (active_slot < 0 || active_slot >= max_running_) return nullptr;
        return slot_token_counts_dev_ + static_cast<std::size_t>(active_slot) * dims::kVocab;
    }

    // Notes newly emitted tokens into a slot's penalty table (after prefill or restore).
    void note_slot_tokens(int32_t active_slot, std::span<const int32_t> tokens);

    // Peek currently cached MTP drafts for `active_slot` (0..kMtpDrafts tokens).
    [[nodiscard]] std::span<const int32_t> peek_slot_drafts(int32_t active_slot) const noexcept;

    // Invalidate cached MTP drafts for `active_slot` (e.g. when constrained output changes state).
    void clear_slot_drafts(int32_t active_slot) noexcept;

    // Notes `first_token` in penalty table and immediately runs initial 0..kMtpDrafts MTP draft
    // from `rt_.slot_last_hidden(active_slot)` so decode step 1 verifies immediately.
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
    // commits GDP state, saves committed trunk hidden states, and refreshes multi-token MTP drafts
    // for all MTP-enabled slots. For eligible B=1 steps, dispatches tree verify, CUDA 13.0
    // conditional 1-graph (CHONKENGINE_COND_GRAPH), or static fused 1-graph before falling back
    // to the 2-graph step path.
    std::vector<BatchDecodeOutput> step(std::span<const BatchDecodeEntry> entries);

    // Single-sequence verify + accept + MTP draft fast path (tree -> conditional 1-graph ->
    // fused 1-graph -> 2-graph fallback).
    BatchDecodeOutput run_single_verify_and_mtp_draft(const BatchDecodeEntry& entry);

    // Drops all captured CUDA graphs.
    void reset_graphs();

    // Pre-captures hot (B, T, max_keys) CUDA graphs across short and long context buckets so
    // first requests pay minimal capture overhead without exceeding the LRU graph cache cap.
    void warmup_graphs();

    [[nodiscard]] bool has_mtp() const noexcept { return rt_.has_mtp(); }
    [[nodiscard]] bool fused_verify_draft_enabled() const noexcept { return fused_verify_draft_; }
    void set_fused_verify_draft(bool enabled) noexcept { fused_verify_draft_ = enabled; }
    [[nodiscard]] bool cond_graph_enabled() const noexcept { return cond_graph_; }
    void set_cond_graph(bool enabled) noexcept { cond_graph_ = enabled; }
    [[nodiscard]] float early_exit_threshold() const noexcept { return early_exit_min_reach_; }
    void set_early_exit_threshold(float thresh) noexcept { early_exit_min_reach_ = thresh; }
    [[nodiscard]] kernels::SpecTreeMode spec_tree_mode() const noexcept { return spec_tree_mode_; }
    void set_spec_tree_mode(kernels::SpecTreeMode mode) noexcept { spec_tree_mode_ = mode; }
    [[nodiscard]] std::size_t cached_step_graphs() const noexcept { return graphs_.size(); }
    [[nodiscard]] std::size_t cached_mtp_graphs() const noexcept { return mtp_graphs_.size(); }
    [[nodiscard]] std::size_t cached_mtp_batch_graphs() const noexcept {
        return mtp_batch_graphs_.size();
    }
    [[nodiscard]] std::size_t cached_fused_graphs() const noexcept { return fused_graphs_.size(); }
    [[nodiscard]] std::size_t cached_batched_fused_graphs() const noexcept {
        return batched_fused_graphs_.size();
    }
    [[nodiscard]] std::size_t cached_cond_graphs() const noexcept { return cond_graphs_.size(); }
    [[nodiscard]] std::size_t cached_cond_tree_graphs() const noexcept {
        return cond_tree_graphs_.size();
    }
    [[nodiscard]] std::size_t cached_tree_graphs() const noexcept { return tree_graphs_.size(); }

private:
    static constexpr std::size_t kMaxCachedTreeGraphs = 32;
    static constexpr std::size_t kMaxCachedCondGraphs = 256;

    // Self-contained RAII wrapper for manually composed CUDA 13.0 conditional graphs
    // (SWITCH(0..W) + IF early-exit + parallel gdp_fold_stream) without modifying DecodeGraph.
    struct CondGraphExecutable {
        cudaGraph_t graph    = nullptr;
        cudaGraphExec_t exec = nullptr;

        CondGraphExecutable() = default;
        ~CondGraphExecutable();
        CondGraphExecutable(const CondGraphExecutable&)            = delete;
        CondGraphExecutable& operator=(const CondGraphExecutable&) = delete;
        CondGraphExecutable(CondGraphExecutable&& other) noexcept;
        CondGraphExecutable& operator=(CondGraphExecutable&& other) noexcept;

        void launch(cudaStream_t s);
        void reset() noexcept;
    };

    using GraphKey            = std::tuple<int32_t, int32_t, int32_t, bool>;     // (B, T, max_keys, compute_logits)
    using MtpGraphKey         = std::tuple<int32_t, int32_t, int32_t, bool>;     // (commit_count, depth, max_keys_bucket, fused_head)
    using MtpBatchGraphKey    = std::tuple<int32_t, int32_t, int32_t, int32_t, bool>;  // (B_bucket, W_c, depth, max_keys_bucket, fused_head)
    using FusedGraphKey       = std::tuple<int32_t, int32_t, int32_t, bool>;     // (verify_width, depth, max_keys_bucket, fused_head)
    using BatchedFusedGraphKey = std::tuple<int32_t, int32_t, int32_t, int32_t, bool>;  // (B_bucket, T_bucket, depth, max_keys_bucket, fused_head)
    using CondGraphKey        = std::tuple<int32_t, int32_t, int32_t, int32_t, bool>;  // (verify_width, depth, max_keys_bucket, tree_max_m, fused_head)
    using CondTreeGraphKey    = std::tuple<int32_t, int32_t, int32_t, int32_t, bool>;  // (M, depth, max_keys_bucket, tree_max_m, fused_head)
    using TreeGraphKey        = std::tuple<int32_t, int32_t>;                    // (M, max_keys_bucket)
    using MtpPass0GraphKey    = std::tuple<int32_t, int32_t, bool>;              // (commit_count, max_keys_bucket, fused_head)
    using MtpTailLinGraphKey  = std::tuple<int32_t, int32_t, bool>;              // (depth, max_keys_bucket, fused_head)
    using MtpTailTreeGraphKey = std::tuple<int32_t, int32_t, bool>;              // (M, max_keys_bucket, fused_head)

    static int32_t select_batch_bucket(int32_t actual_b) noexcept;
    [[nodiscard]] bool can_fuse_mtp_head(const kernels::SamplingConfig& cfg) const noexcept;
    [[nodiscard]] bool can_fuse_mtp_head_t(int32_t T,
                                           const kernels::SamplingConfig& cfg) const noexcept;
    [[nodiscard]] bool can_fuse_mtp_head_batched(int32_t B_bucket,
                                                 std::span<const BatchDecodeEntry> entries) const noexcept;
    void enqueue_mtp_head_topk1(bool fused_mtp_head, bool force_full_topk, cudaStream_t s);
    void enqueue_mtp_head_topk_batched(int32_t B_bucket, bool fused_mtp_head, cudaStream_t s);
    DecodeGraphExecutable& get_or_capture_graph(int32_t B_bucket, int32_t T_bucket,
                                                int32_t max_keys, bool compute_logits = true);
    void enqueue_step_graph(int32_t B_bucket, int32_t T_bucket, int32_t max_keys,
                            bool compute_logits, cudaStream_t s);
    DecodeGraphExecutable& get_or_capture_fused_graph(int32_t W, int32_t depth, int32_t max_keys,
                                                      bool fused_mtp_head);
    void enqueue_fused_verify_mtp_graph(int32_t W, int32_t depth, int32_t max_keys,
                                        bool fused_mtp_head, cudaStream_t s);
    DecodeGraphExecutable& get_or_capture_batched_fused_graph(int32_t B_bucket, int32_t T_bucket,
                                                              int32_t depth, int32_t max_keys,
                                                              bool fused_mtp_head);
    void enqueue_batched_fused_verify_mtp_graph(int32_t B_bucket, int32_t T_bucket, int32_t depth,
                                                int32_t max_keys, bool fused_mtp_head,
                                                cudaStream_t s);
    CondGraphExecutable& get_or_build_batched_cond_graph(int32_t B_bucket, int32_t T_bucket,
                                                         int32_t depth, int32_t max_keys,
                                                         bool fused_mtp_head);
    CondGraphExecutable& get_or_build_cond_graph(int32_t W, int32_t depth, int32_t max_keys,
                                                 int32_t tree_max_m, bool fused_mtp_head);
    CondGraphExecutable& get_or_build_cond_tree_graph(int32_t M, int32_t depth, int32_t max_keys,
                                                      int32_t tree_max_m, bool fused_mtp_head);
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    void append_cond_mtp_tail(
        cudaGraph_t root, cudaGraphNode_t verify_node, int32_t max_commit, int32_t depth,
        int32_t max_keys, int32_t tree_max_m, bool fused_mtp_head, const int32_t* eos_token_dev,
        cudaGraphConditionalHandle switch_commit_h, cudaGraphConditionalHandle run_mtp_h,
        const std::array<cudaGraphConditionalHandle, kMtpDrafts>& cont_h);
#endif
    DecodeGraphExecutable& get_or_capture_tree_graph(int32_t M, int32_t max_keys);
    void enqueue_tree_step_graph(int32_t M, int32_t max_keys, cudaStream_t s);
    DecodeGraphExecutable& get_or_capture_mtp_pass0_graph(int32_t commit_count, int32_t max_keys,
                                                          bool fused_mtp_head);
    void enqueue_mtp_pass0_graph(int32_t commit_count, int32_t max_keys, bool fused_mtp_head,
                                 cudaStream_t s);
    DecodeGraphExecutable& get_or_capture_mtp_tail_lin_graph(int32_t depth, int32_t max_keys,
                                                             bool fused_mtp_head);
    void enqueue_mtp_tail_lin_graph(int32_t depth, int32_t max_keys, bool fused_mtp_head,
                                    cudaStream_t s);
    DecodeGraphExecutable& get_or_capture_mtp_tail_tree_graph(int32_t M, int32_t max_keys,
                                                              bool fused_mtp_head);
    void enqueue_mtp_tail_tree_graph(int32_t M, int32_t max_keys, bool fused_mtp_head,
                                     cudaStream_t s);
    bool try_run_single_tree_verify_and_draft(const BatchDecodeEntry& entry, BatchDecodeOutput& out);
    bool try_run_single_cond_verify_and_mtp_draft(const BatchDecodeEntry& entry,
                                                  BatchDecodeOutput& out);
    bool try_run_single_verify_and_mtp_draft(const BatchDecodeEntry& entry, BatchDecodeOutput& out);
    bool try_run_batched_verify_and_mtp_draft(std::span<const BatchDecodeEntry> entries,
                                              std::vector<BatchDecodeOutput>& results);
    std::vector<BatchDecodeOutput> step_two_graph(std::span<const BatchDecodeEntry> entries);
    DecodeGraphExecutable& get_or_capture_mtp_graph(int32_t commit_count, int32_t depth,
                                                    int32_t max_keys, bool fused_mtp_head);
    void enqueue_mtp_graph(int32_t commit_count, int32_t depth, int32_t max_keys,
                           bool fused_mtp_head, cudaStream_t s);
    DecodeGraphExecutable& get_or_capture_mtp_batch_graph(int32_t B_bucket, int32_t W_c,
                                                          int32_t depth, int32_t max_keys,
                                                          bool fused_mtp_head);
    void enqueue_mtp_batch_graph(int32_t B_bucket, int32_t W_c, int32_t depth, int32_t max_keys,
                                 bool fused_mtp_head, cudaStream_t s);

    // Runs 0..kMtpDrafts MTP drafting for a single active slot using its committed hidden states
    // (`commit_count` rows at `slot_mtp_hidden_dev_[slot]`) and committed tokens `commit_toks`.
    // Supports confidence-gated Tree-4 (2+1) (M=4, skipping Pass 2) and Tree-5/6/7 alongside
    // 0-KL q_0 distribution-stat early exit on the linear path.
    void run_mtp_draft_slot(int32_t slot, int32_t mtp_start_pos, int32_t commit_count,
                            std::span<const int32_t> commit_toks,
                            const kernels::SamplingConfig& sampling, uint64_t seed,
                            int32_t requested_depth = kMtpDrafts, bool allow_tree = false,
                            int32_t eos_token = dims::kTokEos);

    struct MtpBatchJob {
        int32_t slot = -1;
        int32_t mtp_start_pos = 0;
        int32_t commit_count = 0;
        std::array<int32_t, kStepMaxTokens> commit_toks{};
        kernels::SamplingConfig sampling{};
        uint64_t seed = 0;
        int32_t depth = kMtpDrafts;
        bool allow_tree = false;
        int32_t eos_token = dims::kTokEos;
    };

    // Batched 0..kMtpDrafts MTP drafting across concurrent slots:
    // - Compacts all depth == 0 jobs into ONE CUDA-graphed batched cache_only pass (slot 120),
    //   eliminating serial per-slot syncs on B=8 d=0.
    // - Fuses Depth-0 Stage A+B into ONE batched run_mtp_step(..., last_row_only=true) pass.
    // Returns the max MTP depth executed (0 if cache-only).
    int32_t run_mtp_draft_batch(std::span<const MtpBatchJob> jobs);

    // Bounded LRU cache for instantiated CUDA graphs so long server uptime never leaks graph
    // allocations into GB10 memory headroom.
    template <typename Key, typename Exec = DecodeGraphExecutable>
    class LruGraphCache {
    public:
        explicit LruGraphCache(std::size_t cap = kMaxCachedGraphs) noexcept : cap_(cap) {}

        Exec* find(const Key& key) {
            auto it = index_.find(key);
            if (it == index_.end()) return nullptr;
            order_.splice(order_.begin(), order_, it->second);
            return it->second->second.get();
        }

        [[nodiscard]] bool needs_eviction() const noexcept {
            return cap_ > 0 && order_.size() >= cap_;
        }

        void evict_lru() {
            if (order_.empty()) return;
            index_.erase(order_.back().first);
            order_.pop_back();
        }

        Exec& insert(const Key& key, std::unique_ptr<Exec> exec) {
            auto it = index_.find(key);
            if (it != index_.end()) {
                it->second->second = std::move(exec);
                order_.splice(order_.begin(), order_, it->second);
                return *it->second->second;
            }
            while (cap_ > 0 && order_.size() >= cap_) evict_lru();
            order_.emplace_front(key, std::move(exec));
            index_.emplace(order_.front().first, order_.begin());
            return *order_.front().second;
        }

        void clear() noexcept {
            index_.clear();
            order_.clear();
        }

        [[nodiscard]] std::size_t size() const noexcept { return order_.size(); }

    private:
        using Entry = std::pair<Key, std::unique_ptr<Exec>>;
        std::size_t cap_ = kMaxCachedGraphs;
        std::list<Entry> order_;
        std::map<Key, typename std::list<Entry>::iterator> index_;
    };

    ModelRuntime& rt_;
    bool use_graphs_                      = true;
    bool fused_verify_draft_              = false;
    bool fused_batch_verify_draft_        = false;
    bool cond_graph_                      = false;
    bool lookup_graft_enabled_            = true;
    float early_exit_min_reach_           = 0.22f;
    float spec_tree_auto_max_temp_        = kernels::kSpecTreeAutoMaxTemp;
    float tree_draft_temp_scale_          = 1.0f;  // unsharpened Pass-0 draft on T>0.35 tree steps
    int32_t spec_tree_max_m_              = 7;
    kernels::SpecTreeMode spec_tree_mode_ = kernels::SpecTreeMode::Auto;
    int32_t max_running_                  = 1;
    cudaStream_t gdp_fold_stream_         = nullptr;
    cudaEvent_t gdp_fold_fork_ev_         = nullptr;
    cudaEvent_t gdp_fold_join_ev_         = nullptr;

    // Device & mapped host I/O for CUDA-graphed trunk steps.
    DeviceBuffer dev_buf_;
    MappedHostBuffer host_io_;
    BatchStepInDev* in_dev_                   = nullptr;
    BatchStepOutDev* out_dev_                 = nullptr;
    TreeStepInDev* tree_in_dev_               = nullptr;
    kernels::SpecTreeCommit* tree_commit_dev_ = nullptr;
    kernels::SamplingConfig* seq_cfgs_dev_    = nullptr;
    kernels::SamplingConfig* row_cfgs_dev_    = nullptr;
    int32_t* batch_block_tables_dev_          = nullptr;
    int32_t* slot_token_counts_dev_           = nullptr;  // [max_running][kVocab]
    kernels::DraftDistribution* slot_mtp_dists_dev_  = nullptr;  // [max_running][kMtpDrafts]
    kernels::DraftDistribution* slot_tree_dists_dev_ = nullptr;  // [max_running][kSpecTreeMaxNodes]
    __nv_bfloat16* slot_mtp_hidden_dev_       = nullptr;  // [max_running][kStepMaxTokens][kHidden]

    // Dedicated device + mapped host I/O for CUDA-graphed multi-token MTP drafting.
    DeviceBuffer mtp_scratch_dev_;
    MappedHostBuffer mtp_host_io_;
    MtpStepInDev* mtp_in_dev_                     = nullptr;
    MtpStepInDev* mtp_in_host_                    = nullptr;
    const MtpStepInDev* mtp_in_mapped_            = nullptr;
    MtpStepOutDev* mtp_out_host_                  = nullptr;
    MtpStepOutDev* mtp_out_mapped_                = nullptr;
    MtpPass0OutDev* mtp_pass0_out_host_           = nullptr;
    MtpPass0OutDev* mtp_pass0_out_mapped_         = nullptr;
    MtpTreeTailInDev* mtp_tail_in_dev_            = nullptr;
    MtpTreeTailInDev* mtp_tail_in_host_           = nullptr;
    const MtpTreeTailInDev* mtp_tail_in_mapped_   = nullptr;
    MtpTreeTailOutDev* mtp_tail_out_host_         = nullptr;
    MtpTreeTailOutDev* mtp_tail_out_mapped_       = nullptr;
    MtpBatchInDev* mtp_batch_in_dev_              = nullptr;
    MtpBatchInDev* mtp_batch_in_host_             = nullptr;
    const MtpBatchInDev* mtp_batch_in_mapped_     = nullptr;
    MtpBatchOutDev* mtp_batch_out_host_           = nullptr;
    MtpBatchOutDev* mtp_batch_out_mapped_         = nullptr;
    FusedStepTimingDev* fused_timing_host_        = nullptr;
    FusedStepTimingDev* fused_timing_mapped_      = nullptr;
    int32_t* mtp_btable_dev_                      = nullptr;  // [kMaxBatchSeqs * max_pages_per_seq]
    __nv_bfloat16* mtp_commit_h_dev_              = nullptr;  // [kMaxBatchTokens][kHidden]
    __nv_bfloat16* mtp_prev_h_dev_                = nullptr;  // [kMaxBatchSeqs][kHidden]
    kernels::SamplingConfig* mtp_cfg_dev_         = nullptr;  // [kMaxBatchSeqs]
    int32_t* mtp_drafts_dev_                      = nullptr;  // [kMtpDrafts * kMaxBatchSeqs]
    kernels::DraftDistribution* mtp_tmp_dists_dev_ = nullptr;  // [kMtpDrafts * kMaxBatchSeqs]
    int32_t* mtp_tail_toks_dev_                   = nullptr;  // [6]: pass1_in[2], pass1_out[2], pass2_out[2]
    kernels::DraftDistribution* mtp_tail_dists_dev_ = nullptr;  // [4]: pass1[2], pass2[2]
    kernels::LocalTopKEntry* mtp_local_topk_dev_  = nullptr;  // [kMaxBatchSeqs * kDraftSupport]
    kernels::LocalTopKEntry* mtp_peer_topk_dev_   = nullptr;  // [kMaxBatchSeqs * kDraftSupport]
    int32_t* mtp_toks_dev_                        = nullptr;  // [kStepMaxTokens] (for note_slot_tokens)
    float* mtp_cum_reach_dev_                     = nullptr;  // [1] 0-KL q_d-stat early-exit accumulator
    float* mtp_top2_prob_dev_                     = nullptr;  // [1] q_0 top2_prob for Tree-7 reach_b
    int32_t* mtp_actual_depth_dev_                = nullptr;  // [1] drafted depth in conditional graph
    int32_t* mtp_choose_tree4_dev_                = nullptr;  // [1] chosen tree M (0/3/4/5/6/7) in cond graph
    int32_t* mtp_b1_dev_                          = nullptr;  // [1] without-replacement b1 token in cond graph
    float* mtp_batch_cum_reach_dev_               = nullptr;  // [kMaxBatchSeqs] B>=2 conditional early-exit reach
    int32_t* mtp_batch_actual_depth_dev_          = nullptr;  // [kMaxBatchSeqs] B>=2 conditional drafted depth

    // Logit mask buffers (optional structured output / forced tool_choice).
    DeviceBuffer mask_dev_;
    std::unique_ptr<PinnedHostBuffer> mask_stage_;
    std::size_t mask_words_ = 0;

    BatchStepInDev* in_host_             = nullptr;
    BatchStepOutDev* out_host_           = nullptr;
    const BatchStepInDev* in_mapped_     = nullptr;
    BatchStepOutDev* out_mapped_         = nullptr;
    TreeStepInDev* tree_in_host_         = nullptr;
    const TreeStepInDev* tree_in_mapped_ = nullptr;

    // Per-slot host-mirrored MTP draft & tree caches.
    std::vector<std::array<int32_t, kMtpDrafts>> slot_mtp_drafts_;
    std::vector<int32_t> slot_mtp_count_;
    std::vector<kernels::SpecTreeDesc> slot_mtp_tree_;
    std::vector<uint8_t> slot_has_tree_;

    LruGraphCache<GraphKey> graphs_{kMaxCachedGraphs};
    LruGraphCache<MtpGraphKey> mtp_graphs_{kMaxCachedGraphs};
    LruGraphCache<MtpBatchGraphKey> mtp_batch_graphs_{kMaxCachedGraphs};
    LruGraphCache<FusedGraphKey> fused_graphs_{kMaxCachedGraphs};
    LruGraphCache<BatchedFusedGraphKey> batched_fused_graphs_{kMaxCachedGraphs};
    LruGraphCache<BatchedFusedGraphKey, CondGraphExecutable> batched_cond_graphs_{kMaxCachedCondGraphs};
    LruGraphCache<CondGraphKey, CondGraphExecutable> cond_graphs_{kMaxCachedCondGraphs};
    LruGraphCache<CondTreeGraphKey, CondGraphExecutable> cond_tree_graphs_{kMaxCachedCondGraphs};
    LruGraphCache<TreeGraphKey> tree_graphs_{kMaxCachedTreeGraphs};
    LruGraphCache<MtpPass0GraphKey> mtp_pass0_graphs_{kMaxCachedTreeGraphs};
    LruGraphCache<MtpTailLinGraphKey> mtp_tail_lin_graphs_{kMaxCachedTreeGraphs};
    LruGraphCache<MtpTailTreeGraphKey> mtp_tail_tree_graphs_{kMaxCachedTreeGraphs};
};

}  // namespace chonkengine::model
