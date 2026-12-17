#include "cache/gdn_pool_allocator.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace chonkengine::cache {

namespace {

void init_free_stack(std::size_t capacity, std::vector<std::int32_t>& free_stack,
                     const char* pool_name) {
    if (capacity > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string(pool_name) + ": capacity exceeds int32_t range");
    }
    free_stack.reserve(capacity);
    for (std::size_t i = capacity; i > 0; --i) {
        free_stack.push_back(static_cast<std::int32_t>(i - 1));
    }
}

void validate_slot_pool(std::size_t capacity, const std::vector<std::int32_t>& free_stack,
                        const std::vector<std::uint8_t>& allocated, const char* pool_name) {
    if (allocated.size() != capacity) {
        throw std::logic_error(std::string(pool_name) + ": allocated bitmap size mismatch");
    }
    if (free_stack.size() > capacity) {
        throw std::logic_error(std::string(pool_name) + ": free_stack exceeds capacity");
    }
    std::vector<std::uint8_t> seen_free(capacity, 0);
    for (std::int32_t slot : free_stack) {
        if (slot < 0 || static_cast<std::size_t>(slot) >= capacity) {
            throw std::logic_error(std::string(pool_name) + ": invalid free slot");
        }
        const auto idx = static_cast<std::size_t>(slot);
        if (seen_free[idx]) {
            throw std::logic_error(std::string(pool_name) + ": duplicate free slot");
        }
        if (allocated[idx]) {
            throw std::logic_error(std::string(pool_name) + ": free slot marked allocated");
        }
        seen_free[idx] = 1;
    }
    std::size_t used = 0;
    for (std::size_t i = 0; i < capacity; ++i) {
        if (allocated[i]) {
            ++used;
        } else if (!seen_free[i]) {
            throw std::logic_error(std::string(pool_name) + ": leaked unallocated slot");
        }
    }
    if (used + free_stack.size() != capacity) {
        throw std::logic_error(std::string(pool_name) + ": used + free != capacity");
    }
}

}  // namespace

// ---- ActiveSlotPool ----

ActiveSlotPool::ActiveSlotPool(std::size_t max_running)
    : capacity_(max_running), allocated_(max_running, 0) {
    init_free_stack(max_running, free_stack_, "ActiveSlotPool");
}

std::int32_t ActiveSlotPool::alloc() {
    if (free_stack_.empty()) {
        return -1;
    }
    const std::int32_t slot = free_stack_.back();
    free_stack_.pop_back();
    auto& flag = allocated_[static_cast<std::size_t>(slot)];
    if (flag != 0) {
        throw std::logic_error("ActiveSlotPool::alloc: corrupt free slot " + std::to_string(slot));
    }
    flag = 1;
    return slot;
}

void ActiveSlotPool::free(std::int32_t slot) {
    if (slot < 0 || static_cast<std::size_t>(slot) >= capacity_) {
        throw std::logic_error("ActiveSlotPool::free: slot " + std::to_string(slot) +
                               " out of range");
    }
    auto& flag = allocated_[static_cast<std::size_t>(slot)];
    if (flag == 0) {
        throw std::logic_error("ActiveSlotPool::free: double-free on slot " + std::to_string(slot));
    }
    flag = 0;
    free_stack_.push_back(slot);
}

bool ActiveSlotPool::is_allocated(std::int32_t slot) const {
    if (slot < 0 || static_cast<std::size_t>(slot) >= capacity_) {
        return false;
    }
    return allocated_[static_cast<std::size_t>(slot)] != 0;
}

void ActiveSlotPool::validate_invariants() const {
    validate_slot_pool(capacity_, free_stack_, allocated_, "ActiveSlotPool");
}

// ---- GdnCheckpointPool ----

GdnCheckpointPool::GdnCheckpointPool(std::size_t num_ckpt_slots)
    : capacity_(num_ckpt_slots), allocated_(num_ckpt_slots, 0) {
    init_free_stack(num_ckpt_slots, free_stack_, "GdnCheckpointPool");
}

std::int32_t GdnCheckpointPool::alloc() {
    if (free_stack_.empty()) {
        return -1;
    }
    const std::int32_t slot = free_stack_.back();
    free_stack_.pop_back();
    auto& flag = allocated_[static_cast<std::size_t>(slot)];
    if (flag != 0) {
        throw std::logic_error("GdnCheckpointPool::alloc: corrupt free slot " +
                               std::to_string(slot));
    }
    flag = 1;
    return slot;
}

void GdnCheckpointPool::free(std::int32_t slot) {
    if (slot < 0 || static_cast<std::size_t>(slot) >= capacity_) {
        throw std::logic_error("GdnCheckpointPool::free: slot " + std::to_string(slot) +
                               " out of range");
    }
    auto& flag = allocated_[static_cast<std::size_t>(slot)];
    if (flag == 0) {
        throw std::logic_error("GdnCheckpointPool::free: double-free on slot " +
                               std::to_string(slot));
    }
    flag = 0;
    free_stack_.push_back(slot);
}

bool GdnCheckpointPool::is_allocated(std::int32_t slot) const {
    if (slot < 0 || static_cast<std::size_t>(slot) >= capacity_) {
        return false;
    }
    return allocated_[static_cast<std::size_t>(slot)] != 0;
}

void GdnCheckpointPool::validate_invariants() const {
    validate_slot_pool(capacity_, free_stack_, allocated_, "GdnCheckpointPool");
}

// ---- DFlashTipCache ----

DFlashTipCache::DFlashTipCache(std::size_t num_tip_slots) : capacity_(num_tip_slots) {
    init_free_stack(num_tip_slots, free_stack_, "DFlashTipCache");
}

std::int32_t DFlashTipCache::lookup(RadixNodeId node_id) {
    const auto it = map_.find(node_id);
    if (it == map_.end()) {
        return -1;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->slot;
}

std::int32_t DFlashTipCache::peek(RadixNodeId node_id) const noexcept {
    const auto it = map_.find(node_id);
    if (it == map_.end()) {
        return -1;
    }
    return it->second->slot;
}

std::int32_t DFlashTipCache::allocate_or_replace(RadixNodeId node_id, RadixNodeId* evicted_node) {
    if (evicted_node != nullptr) {
        *evicted_node = kInvalidNodeId;
    }
    if (node_id == kInvalidNodeId || capacity_ == 0) {
        return -1;
    }
    if (const auto it = map_.find(node_id); it != map_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->slot;
    }

    std::int32_t slot = -1;
    if (!free_stack_.empty()) {
        slot = free_stack_.back();
        free_stack_.pop_back();
    } else {
        // Scan from LRU tail for the oldest unpinned entry.
        auto victim = lru_.end();
        for (auto rit = lru_.rbegin(); rit != lru_.rend(); ++rit) {
            if (rit->pins == 0) {
                victim = std::next(rit).base();
                break;
            }
        }
        if (victim == lru_.end()) {
            return -1;
        }
        if (evicted_node != nullptr) {
            *evicted_node = victim->node_id;
        }
        slot = victim->slot;
        map_.erase(victim->node_id);
        lru_.erase(victim);
    }

    lru_.push_front(Entry{node_id, slot, 0});
    map_.emplace(node_id, lru_.begin());
    return slot;
}

bool DFlashTipCache::invalidate(RadixNodeId node_id) {
    const auto it = map_.find(node_id);
    if (it == map_.end()) {
        return false;
    }
    const std::int32_t slot = it->second->slot;
    lru_.erase(it->second);
    map_.erase(it);
    free_stack_.push_back(slot);
    return true;
}

void DFlashTipCache::pin(RadixNodeId node_id) {
    const auto it = map_.find(node_id);
    if (it != map_.end()) {
        ++it->second->pins;
    }
}

void DFlashTipCache::unpin(RadixNodeId node_id) {
    const auto it = map_.find(node_id);
    if (it == map_.end()) {
        return;
    }
    if (it->second->pins == 0) {
        throw std::logic_error("DFlashTipCache::unpin: pin underflow");
    }
    --it->second->pins;
}

void DFlashTipCache::validate_invariants() const {
    if (lru_.size() != map_.size()) {
        throw std::logic_error("DFlashTipCache invariant: lru size != map size");
    }
    if (lru_.size() + free_stack_.size() != capacity_) {
        throw std::logic_error("DFlashTipCache invariant: used + free != capacity");
    }
    std::vector<std::uint8_t> seen(capacity_, 0);
    for (std::int32_t slot : free_stack_) {
        if (slot < 0 || static_cast<std::size_t>(slot) >= capacity_) {
            throw std::logic_error("DFlashTipCache invariant: invalid free slot");
        }
        if (seen[static_cast<std::size_t>(slot)]++) {
            throw std::logic_error("DFlashTipCache invariant: duplicate slot");
        }
    }
    for (const auto& entry : lru_) {
        if (entry.slot < 0 || static_cast<std::size_t>(entry.slot) >= capacity_) {
            throw std::logic_error("DFlashTipCache invariant: invalid used slot");
        }
        if (seen[static_cast<std::size_t>(entry.slot)]++) {
            throw std::logic_error("DFlashTipCache invariant: duplicate slot across used/free");
        }
        const auto it = map_.find(entry.node_id);
        if (it == map_.end() || it->second->slot != entry.slot) {
            throw std::logic_error("DFlashTipCache invariant: map/list mismatch");
        }
    }
}

}  // namespace chonkengine::cache
