#pragma once

#include "cache/gdn_pool_allocator.h"
#include "cache/kv_allocator.h"
#include "chonkengine/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace chonkengine::cache {

// 64-token page key with 64-bit hash + exact 64-token, vision-hash & loop-key comparison.
struct PageKey {
    std::array<TokenId, kPageSize> tokens{};
    std::uint64_t vision_hash = 0;
    std::uint64_t loop_key = 0;
    std::uint64_t hash = 0;

    // Builds a PageKey from exactly kPageSize (64) tokens and optional vision/loop discriminators.
    [[nodiscard]] static PageKey make(std::span<const TokenId> page_tokens,
                                      std::uint64_t vision_hash = 0,
                                      std::uint64_t loop_key = 0);

    // Builds a PageKey from 64 canonical (token_id, image_hash) pairs (image_hash == 0 for text
    // tokens, non-zero content hash for vision sentinel tokens).
    [[nodiscard]] static PageKey make_with_vision_spans(
        std::span<const std::pair<TokenId, std::uint64_t>> token_image_pairs,
        std::uint64_t loop_key = 0);

    [[nodiscard]] bool operator==(const PageKey& other) const noexcept {
        return hash == other.hash && vision_hash == other.vision_hash &&
               loop_key == other.loop_key && tokens == other.tokens;
    }
};

struct PageKeyHash {
    [[nodiscard]] std::size_t operator()(const PageKey& key) const noexcept {
        return static_cast<std::size_t>(key.hash);
    }
};

struct RadixNode {
    RadixNodeId id = kInvalidNodeId;
    RadixNodeId parent = kInvalidNodeId;
    // Edge tokens (always a multiple of kPageSize = 64; empty for root).
    std::vector<TokenId> tokens;
    // Per-page vision hashes (size == tokens.size() / kPageSize; empty for root).
    std::vector<std::uint64_t> page_vision_hashes;
    // Loop configuration key (0 = non-looped T=1; non-zero = specific looped depth/LoopCD mode).
    std::uint64_t loop_key = 0;
    // Physical KV page IDs owned by this node (size == tokens.size() / kPageSize).
    std::vector<std::int32_t> kv_pages;
    // Parked GDN checkpoint slot at the end of this node (-1 if none).
    std::int32_t gdn_ckpt_slot = -1;
    // Active path lock count (direct locks on this node + locks on all descendants).
    std::uint32_t lock_ref = 0;
    std::uint32_t direct_locks = 0;
    std::uint64_t last_access_seq = 0;
    std::uint64_t last_hit_epoch = 0;
    std::uint64_t prefix_signature = 0;
    std::uint32_t hit_count = 0;
    // Distance in tokens from root to the end of this node.
    std::uint32_t depth_tokens = 0;
    // Number of nodes in this subtree (including self) holding a GDN checkpoint.
    std::uint32_t subtree_ckpts = 0;
    // Children keyed by the first 64-token page of each outgoing edge.
    std::unordered_map<PageKey, RadixNodeId, PageKeyHash> children;

    [[nodiscard]] bool is_leaf() const noexcept { return children.empty(); }
    [[nodiscard]] std::size_t num_pages() const noexcept { return kv_pages.size(); }
    [[nodiscard]] bool has_checkpoint() const noexcept { return gdn_ckpt_slot >= 0; }
    [[nodiscard]] bool has_descendant_checkpoint() const noexcept {
        return subtree_ckpts > (gdn_ckpt_slot >= 0 ? 1u : 0u);
    }
};

struct MatchResult {
    // All matching pages, including those past the last restorable checkpoint.
    // Only matched_tokens and matched_kv_pages are a cache hit.
    std::uint32_t common_tokens = 0;
    std::uint32_t matched_tokens = 0;
    std::vector<std::int32_t> matched_kv_pages;
    std::int32_t gdn_ckpt_slot = -1;
    RadixNodeId locked_node_id = kInvalidNodeId;
};

struct RadixMetrics {
    std::uint64_t cached_tokens_total = 0;
    std::uint64_t prompt_tokens_total = 0;
    std::uint64_t evicted_tokens_total = 0;
    std::uint64_t evicted_gdn_slots_total = 0;
    std::size_t used_kv_pages = 0;
    std::size_t capacity_kv_pages = 0;
    std::size_t used_gdn_slots = 0;
    std::size_t capacity_gdn_slots = 0;

    [[nodiscard]] double cache_hit_rate() const noexcept {
        if (prompt_tokens_total == 0) {
            return 0.0;
        }
        return static_cast<double>(cached_tokens_total) /
               static_cast<double>(prompt_tokens_total);
    }
};

// Multi-Session Radix Prefix Tree with 64-token PageKey edges, Level-3 periodic GDN checkpoints,
// leaf-only DFlash2 tip cache integration, and state_cost eviction.
class RadixTree {
public:
    RadixTree(KvBlockAllocator& kv_alloc, GdnCheckpointPool& gdn_pool,
              DFlashTipCache* dflash_tips = nullptr,
              std::uint32_t checkpoint_interval_tokens = 1024);

    // Releases all KV pages, GDN checkpoint slots, and DFlash tip slots owned by the tree.
    ~RadixTree();

    RadixTree(const RadixTree&) = delete;
    RadixTree& operator=(const RadixTree&) = delete;

    [[nodiscard]] RadixNodeId root_id() const noexcept { return kRootNodeId; }
    [[nodiscard]] std::uint32_t checkpoint_interval_tokens() const noexcept {
        return checkpoint_interval_tokens_;
    }

    // Walks the longest matching 64-token-aligned prefix, backtracks to the deepest node with
    // `gdn_ckpt_slot >= 0`, locks the path from root to that node, updates last_access_seq &
    // hit_count, and returns the matched KV pages + checkpoint slot (+ warm DFlash2 tip slot if
    // the matched node is a leaf).
    // If `reserve_last_token` is true, caps matching at `prompt_tokens.size() - 1` so at least one
    // prompt token remains to be prefilled for first-token logits.
    [[nodiscard]] MatchResult match_prefix(std::span<const TokenId> prompt_tokens,
                                           std::span<const std::uint64_t> page_vision_hashes = {},
                                           bool reserve_last_token = false,
                                           bool record_metrics = true,
                                           std::uint64_t loop_key = 0);

    void record_match_metrics(std::size_t prompt_tokens, std::size_t matched_tokens) noexcept;

    // Move one request's lock to a newly saved descendant, after checking
    // the suffix. Append the tree's physical pages, including any split edges.
    void extend_match(RadixNodeId locked, RadixNodeId descendant, std::vector<std::int32_t>& pages);

    // Inserts a 64-token-aligned token segment + physical KV pages under `parent_or_root` and
    // attaches `gdn_ckpt_slot` (transferring ownership of `gdn_ckpt_slot` to the tree; if the
    // target node already holds a checkpoint, the duplicate slot is freed).
    // Splits existing edges cleanly if the new branch diverges mid-edge, preserving kv_pages,
    // gdn_ckpt_slot, and lock_ref invariants. Calls kv_alloc_.incref() on pages newly stored in
    // the tree.
    RadixNodeId insert_or_attach(RadixNodeId parent_or_root,
                                 std::span<const TokenId> new_tokens_aligned64,
                                 std::span<const std::int32_t> new_kv_pages,
                                 std::int32_t gdn_ckpt_slot,
                                 std::span<const std::uint64_t> page_vision_hashes = {},
                                 std::uint64_t loop_key = 0);

    // Increments/decrements lock_ref along the path from `node_id` up to root.
    void lock_path(RadixNodeId node_id);
    void unlock_path(RadixNodeId node_id);

    // state_cost GDN checkpoint eviction: evicts unlocked checkpoints until
    // `gdn_pool_.free_slots() >= target_free` (or no evictable checkpoints remain).
    // Interior checkpoints keep their KV pages; leaf checkpoints cascade-evict unshared KV pages
    // and any checkpointless unlocked ancestor leaves. Returns number of GDN slots freed.
    std::size_t evict_gdn_checkpoints(std::size_t target_free);

    // state_cost KV page eviction: evicts unlocked leaf nodes ordered by `age / depth_tokens`
    // until `kv_alloc_.free_pages() >= target_free` (or no unlocked leaves remain), cascading up
    // through unlocked checkpointless parents. Returns net free KV pages gained.
    std::size_t evict_kv_pages(std::size_t target_free);

    // Evicts all unlocked nodes in the tree. Returns number of nodes removed.
    std::size_t evict_all_unlocked();

    [[nodiscard]] const RadixNode* find_node(RadixNodeId node_id) const noexcept;
    [[nodiscard]] std::size_t total_node_count() const noexcept { return nodes_.size(); }
    [[nodiscard]] std::size_t cached_node_count() const noexcept {
        return nodes_.size() > 0 ? nodes_.size() - 1 : 0;
    }
    [[nodiscard]] bool all_locks_released() const noexcept;
    [[nodiscard]] std::uint64_t access_clock() const noexcept { return access_clock_; }

    [[nodiscard]] RadixMetrics metrics() const noexcept;
    void reset_metrics() noexcept;

    // Verifies tree structure, parent/child linkage, depth_tokens, subtree_ckpts, lock_ref, and
    // PageKey consistency. Throws std::logic_error on violation.
    void validate_invariants() const;

    [[nodiscard]] std::uint64_t request_epoch() const noexcept { return request_epoch_; }

private:
    // Compact 2 KiB 4-row x 1024-col 4-bit Count-Min Sketch (TinyLFU) with periodic halving so
    // frequently reused prefixes survive one-shot scan floods while stale prefixes decay naturally.
    class TinyLfuSketch {
    public:
        static constexpr std::size_t kRows = 4;
        static constexpr std::size_t kCols = 1024;
        static constexpr std::size_t kBytesPerRow = kCols / 2;
        static constexpr std::uint32_t kDecayThreshold = 2048;

        void increment(std::uint64_t key) noexcept;
        [[nodiscard]] std::uint8_t estimate(std::uint64_t key) const noexcept;
        void reset() noexcept;

    private:
        std::array<std::uint8_t, kRows * kBytesPerRow> table_{};
        std::uint32_t samples_ = 0;
    };

    struct ReuseProfile {
        bool is_hot = false;
        double freq_weight = 1.0;
    };

    RadixNode* get_node_mut(RadixNodeId node_id, const char* op);
    const RadixNode* get_node_const(RadixNodeId node_id, const char* op) const;
    PageKey make_node_page_key(const RadixNode& node, std::size_t page_idx) const;
    std::uint64_t compute_node_signature(std::uint64_t parent_sig, const RadixNode& node) const;
    ReuseProfile reuse_profile(const RadixNode* node) const noexcept;
    void record_hit(RadixNode& node, std::uint64_t epoch) noexcept;
    void touch_path(RadixNodeId node_id, std::uint64_t seq);
    void adjust_subtree_ckpts(RadixNodeId node_id, std::int32_t delta);
    void attach_checkpoint(RadixNode* node, std::int32_t gdn_ckpt_slot);
    std::uint32_t nearest_ancestor_ckpt_depth(const RadixNode* node) const noexcept;
    RadixNodeId remove_leaf_and_cascade(RadixNodeId leaf_id);
    void erase_leaf_node(RadixNode* leaf);

    KvBlockAllocator& kv_alloc_;
    GdnCheckpointPool& gdn_pool_;
    DFlashTipCache* dflash_tips_ = nullptr;
    std::uint32_t checkpoint_interval_tokens_ = 1024;

    RadixNodeId next_node_id_ = kRootNodeId + 1;
    std::uint64_t access_clock_ = 0;
    std::uint64_t request_epoch_ = 0;
    TinyLfuSketch lfu_sketch_{};
    std::unordered_map<RadixNodeId, std::unique_ptr<RadixNode>> nodes_;

    std::uint64_t cached_tokens_total_ = 0;
    std::uint64_t prompt_tokens_total_ = 0;
    std::uint64_t evicted_tokens_total_ = 0;
    std::uint64_t evicted_gdn_slots_total_ = 0;
};

}  // namespace chonkengine::cache
