#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

namespace chonkengine::cache {

using RadixNodeId = std::uint64_t;
inline constexpr RadixNodeId kInvalidNodeId = 0;
inline constexpr RadixNodeId kRootNodeId = 1;

// Active FP32 GDN + PLE + DFlash2 slots for concurrently executing sequences (0..max_running-1).
// CPU-side metadata only; backing device buffers live in ModelState.
class ActiveSlotPool {
public:
    explicit ActiveSlotPool(std::size_t max_running = 32);

    // O(1) slot allocation. Returns -1 when all active slots are busy.
    [[nodiscard]] std::int32_t alloc();

    // O(1) slot release. Throws std::logic_error on invalid ID or double-free.
    void free(std::int32_t slot);

    [[nodiscard]] bool is_allocated(std::int32_t slot) const;
    [[nodiscard]] std::size_t free_slots() const noexcept { return free_stack_.size(); }
    [[nodiscard]] std::size_t used_slots() const noexcept {
        return capacity_ - free_stack_.size();
    }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

    void validate_invariants() const;

private:
    std::size_t capacity_ = 0;
    std::vector<std::int32_t> free_stack_;
    std::vector<std::uint8_t> allocated_;
};

// Parked BF16 GDN + PLE + indexer checkpoint slots in device memory (~15.88 MiB/slot/rank).
// CPU-side metadata only; backing device buffers live in ModelState.
class GdnCheckpointPool {
public:
    static constexpr double kMiBPerSlotPerRank = 15.88;

    explicit GdnCheckpointPool(std::size_t num_ckpt_slots = 1934);

    // O(1) checkpoint slot allocation. Returns -1 when pool is full.
    [[nodiscard]] std::int32_t alloc();

    // O(1) checkpoint slot release. Throws std::logic_error on invalid ID or double-free.
    void free(std::int32_t slot);

    [[nodiscard]] bool is_allocated(std::int32_t slot) const;
    [[nodiscard]] std::size_t free_slots() const noexcept { return free_stack_.size(); }
    [[nodiscard]] std::size_t used_slots() const noexcept {
        return capacity_ - free_stack_.size();
    }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

    void validate_invariants() const;

private:
    std::size_t capacity_ = 0;
    std::vector<std::int32_t> free_stack_;
    std::vector<std::uint8_t> allocated_;
};

// Small LRU cache of DFlash2 2048-token KV rings keyed strictly by *leaf* RadixNodeId so warm
// continuing sessions resume with a warm DFlash2 window while interior checkpoints stay ring-free
// (zero cross-session leak).
class DFlashTipCache {
public:
    explicit DFlashTipCache(std::size_t num_tip_slots = 64);

    // Returns the cached tip slot (>= 0) for `node_id` and promotes it to MRU, or -1 on miss.
    [[nodiscard]] std::int32_t lookup(RadixNodeId node_id);

    // Non-mutating lookup; returns tip slot (>= 0) or -1 on miss.
    [[nodiscard]] std::int32_t peek(RadixNodeId node_id) const noexcept;

    // Returns existing tip slot (promoting to MRU) or assigns a free/LRU-evicted tip slot to
    // `node_id`. Skips pinned entries during LRU eviction; returns -1 if capacity == 0 or all
    // entries are currently pinned. If an entry was evicted, writes its node ID to `evicted_node`.
    [[nodiscard]] std::int32_t allocate_or_replace(RadixNodeId node_id,
                                                   RadixNodeId* evicted_node = nullptr);

    // Removes `node_id` from the cache (e.g. when a leaf becomes an interior node or is evicted)
    // and returns its slot to the free stack. Returns true if an entry was removed.
    bool invalidate(RadixNodeId node_id);

    // Optional pin/unpin to protect a tip slot from LRU eviction while an async restore is active.
    void pin(RadixNodeId node_id);
    void unpin(RadixNodeId node_id);

    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t used_slots() const noexcept { return map_.size(); }
    [[nodiscard]] std::size_t free_slots() const noexcept { return free_stack_.size(); }

    void validate_invariants() const;

private:
    struct Entry {
        RadixNodeId node_id = kInvalidNodeId;
        std::int32_t slot = -1;
        std::uint32_t pins = 0;
    };

    std::size_t capacity_ = 0;
    std::vector<std::int32_t> free_stack_;
    // Front = MRU, Back = LRU.
    std::list<Entry> lru_;
    std::unordered_map<RadixNodeId, std::list<Entry>::iterator> map_;
};

}  // namespace chonkengine::cache
