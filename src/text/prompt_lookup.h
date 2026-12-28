// Modified for chonkengine from cinference:src/models/qwen3_5/program/speculative/prompt_lookup.h @ 383e5db. See NOTICE.
#pragma once

#include "chonkengine/types.h"
#include "text/suffix_automaton.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace chonkengine::text {

// Immutable finalized 256K-token SAM shard safe for lock-free concurrent reads and zero-copy
// sharing across multi-turn warm requests via `SamSnapshotCache`.
struct SamShard {
    std::size_t global_start = 0;
    std::size_t global_end   = 0;  // exclusive
    SuffixAutomaton sam;

    explicit SamShard(std::size_t max_tokens = SuffixAutomaton::kDefaultMaxTokens + 1024)
        : sam(max_tokens) {}
};

// Zero-copy immutable snapshot of sealed SAM shards covering `[0 .. covered_tokens)`.
struct SamSnapshot {
    std::vector<std::shared_ptr<const SamShard>> shards;
    std::size_t covered_tokens = 0;
    std::array<TokenId, 5> fingerprint{};  // {0, 1/4, 1/2, 3/4, end-1} for fast rejection
};

// Bounded LRU cache of immutable 1M-capable SAM snapshots keyed by exact prefix tokens.
// Enables sub-0.3 ms warm 1M multi-turn SAM attachment with zero shard copies.
class SamSnapshotCache {
public:
    static constexpr std::size_t kDefaultMaxEntries = 4;

    explicit SamSnapshotCache(std::size_t max_entries = kDefaultMaxEntries) noexcept
        : max_entries_(max_entries > 0 ? max_entries : 1) {}

    // Returns the longest cached snapshot whose shards exactly match a prefix of `tokens`
    // (verified by memcmp against shard token buffers). Thread-safe.
    [[nodiscard]] std::shared_ptr<const SamSnapshot> find_best_prefix(
        std::span<const TokenId> tokens) const;

    // Inserts or promotes a sealed snapshot in the LRU cache. Thread-safe.
    void insert(std::shared_ptr<const SamSnapshot> snapshot);

    void clear();
    [[nodiscard]] std::size_t size() const;

private:
    mutable std::mutex mu_;
    std::size_t max_entries_ = kDefaultMaxEntries;
    mutable std::vector<std::shared_ptr<const SamSnapshot>> entries_;  // MRU at back
};

// Lightweight cross-request ring-buffer SAM corpus for lossless fallback drafting when a request's
// own prompt has no strong match (e.g. shared boilerplate, tool schemas, system prompts).
class CrossRequestSamCorpus {
public:
    static constexpr std::size_t kMaxTokens     = 262144;
    static constexpr std::size_t kMinMatchFloor = 6;

    CrossRequestSamCorpus() = default;

    // Appends tokens from a completed request into the ring buffer and refreshes the read-only
    // snapshot asynchronously/safely (call off the decode hot path).
    void ingest(std::span<const TokenId> tokens);

    // Lock-free read-only query against the current published corpus snapshot.
    [[nodiscard]] SamMatch query(std::span<const TokenId> recent_tail, std::span<TokenId> out,
                                 std::size_t min_match_len = kMinMatchFloor) const;

private:
    mutable std::mutex write_mu_;
    std::vector<TokenId> ring_;
    std::size_t pending_since_rebuild_ = 0;

    mutable std::mutex snap_mu_;
    std::shared_ptr<const SuffixAutomaton> published_;
};

// Prompt-lookup proposals for speculative verify rounds backed by a Full-1M 4x256K Sharded
// Online Suffix Automaton (with 256-token inter-shard overlap and immutable CoW snapshots).
// - Prompts <= 256K run directly on one active SuffixAutomaton (< 2 us/step, 0 shard overhead).
// - Prompts 256K..1M+ shard across up to 4 parallel-built 256K immutable shards + active tail,
//   covering the entire 1,000,000-token context without truncating [0..738K).
// - Warm multi-turn requests attach cached immutable shards in O(1) and only index the delta.
class PromptLookup {
public:
    // Preserved for SpeculationController compatibility ({8, 4, 2}).
    static constexpr std::array<std::uint32_t, 3> kWindows{8, 4, 2};
    // Calibration length buckets ({16, 8, 4, 2}); SAM itself matches arbitrary suffix lengths.
    static constexpr std::array<std::uint32_t, 4> kSearchWindows{16, 8, 4, 2};

    static constexpr std::size_t kShardStride     = SuffixAutomaton::kDefaultMaxTokens;  // 262,144
    static constexpr std::size_t kShardOverlap    = 256;
    static constexpr std::size_t kMaxFrozenShards = 4;  // 4 x 256K = 1,048,576 tokens + active tail
    static constexpr std::size_t kMinSnapshotLen  = 32768;

    // Calibrated confidence floors (replaces the old deadlocked 0.96 threshold).
    static constexpr std::size_t kMinConfidentMatchGreedy  = 6;
    static constexpr std::size_t kMinConfidentMatchSampled = 8;
    static constexpr float kConfidentGreedy                = 0.78F;
    static constexpr float kConfidentSampled               = 0.84F;
    static constexpr float kConfident                      = kConfidentGreedy;

    // Pre-indexes a complete prompt (optionally reusing/populating `cache`, parallelizing 4x256K
    // shards on >256K prompts, and checking `cancel` between shards). Leaves `proposal_window_`
    // clean so decode step 1 queries immediately with 0 rebuild overhead.
    void index_prompt(std::span<const TokenId> prompt_tokens, SamSnapshotCache* cache = nullptr,
                      const std::atomic<bool>* cancel = nullptr);

    // Exports an immutable snapshot of sealed shards covering `[0 .. covered_tokens)` when
    // available (empty/null if prompt was below snapshot threshold).
    [[nodiscard]] std::shared_ptr<const SamSnapshot> export_snapshot() const;

    // Incrementally indexes one request. Extend the context or rewind to a shorter prefix.
    // Use a fresh instance (or call reset()) when changing requests.
    // Writes up to out.size() tokens and returns how many.
    std::uint32_t propose(std::span<const TokenId> context, std::span<TokenId> out,
                          const CrossRequestSamCorpus* fallback_corpus = nullptr);

    // Scores the last proposal against the round's committed tokens.
    void observe(std::span<const TokenId> committed);

    // Clears all indexed state and empirical acceptance history.
    void reset() noexcept;

    // Calibrated per-token expected acceptance probability in [0.01, 0.98], combining the
    // empirical decayed hit rate of `match_len`'s window bucket with a length-aware prior.
    [[nodiscard]] double expected_accept_rate(std::size_t match_len) const noexcept;

    // Expected per-token acceptance probability of the current active proposal (0.0 when none).
    [[nodiscard]] double expected_accept_rate() const noexcept;

    // Log-probability of each token of the last proposal (0 when there is none).
    [[nodiscard]] float log_probability() const noexcept;

    // Exact suffix match length (tokens) of the active proposal (0 when there is none).
    [[nodiscard]] std::size_t proposal_match_length() const noexcept { return proposal_match_; }

    // Window size (16, 8, 4, or 2) bucket assigned to the active proposal (0 when there is none).
    [[nodiscard]] std::uint32_t proposal_window_size() const noexcept;

    // True when the active proposal satisfies the calibrated minimum suffix match floor
    // (>= 6 greedy, >= 8 sampled) or has strong sustained empirical confirmation.
    [[nodiscard]] bool meets_match_floor(bool sampled = false) const noexcept;

    // True when the active proposal is calibrated to beat typical MTP acceptance (fires cleanly
    // from match_len >= 6 greedy / >= 8 sampled and never deadlocks at steady state).
    [[nodiscard]] bool confident(bool sampled = false) const noexcept;

    // Read-only access to the active tail Suffix Automaton & shard diagnostics.
    [[nodiscard]] const SuffixAutomaton& automaton() const noexcept { return sam_; }
    [[nodiscard]] std::size_t frozen_shard_count() const noexcept { return sealed_shards_.size(); }
    [[nodiscard]] std::size_t covered_token_count() const noexcept {
        return indexed_end_ > coverage_start_ ? (indexed_end_ - coverage_start_) : 0;
    }

private:
    struct Estimate {
        double hits   = 0.0;
        double misses = 0.0;
    };

    static constexpr std::size_t window_for_match(std::size_t match_len) noexcept {
        for (std::size_t w = 0; w < kSearchWindows.size(); ++w) {
            if (match_len >= kSearchWindows[w]) return w;
        }
        return kSearchWindows.size() - 1;
    }

    void index_until(std::span<const TokenId> context, std::size_t end,
                     const std::atomic<bool>* cancel = nullptr);
    void build_sharded_range(std::span<const TokenId> context, std::size_t start_off,
                             std::size_t end, bool seal_all,
                             const std::atomic<bool>* cancel = nullptr);
    void update_fingerprints(std::span<const TokenId> context) noexcept;

    std::vector<std::shared_ptr<const SamShard>> sealed_shards_;
    SuffixAutomaton sam_{};
    std::size_t coverage_start_ = 0;
    std::size_t window_start_   = 0;
    std::size_t indexed_end_    = 0;
    TokenId indexed_first_      = 0;
    TokenId indexed_mid_        = 0;
    TokenId indexed_last_       = 0;

    std::array<Estimate, kSearchWindows.size()> estimates_{};
    std::vector<TokenId> proposal_;
    int proposal_window_        = -1;
    std::size_t proposal_match_ = 0;  // exact longest suffix match length in tokens
};

}  // namespace chonkengine::text
