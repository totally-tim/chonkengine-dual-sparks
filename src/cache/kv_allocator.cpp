#include "cache/kv_allocator.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace chonkengine::cache {

KvBlockAllocator::KvBlockAllocator(std::size_t num_pages)
    : capacity_(num_pages), ref_count_(num_pages, 0) {
    if (num_pages > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("KvBlockAllocator: num_pages exceeds int32_t range");
    }
    free_stack_.reserve(num_pages);
    // Push in reverse so initial sequential allocations pop 0, 1, 2, ...
    for (std::size_t i = num_pages; i > 0; --i) {
        free_stack_.push_back(static_cast<std::int32_t>(i - 1));
    }
}

void KvBlockAllocator::check_page_id(std::int32_t page, const char* op) const {
    if (page < 0 || static_cast<std::size_t>(page) >= capacity_) {
        throw std::logic_error(std::string("KvBlockAllocator::") + op + ": page id " +
                               std::to_string(page) + " out of range [0, " +
                               std::to_string(capacity_) + ")");
    }
}

std::int32_t KvBlockAllocator::alloc_one() {
    if (free_stack_.empty()) {
        return -1;
    }
    const std::int32_t page = free_stack_.back();
    free_stack_.pop_back();
    auto& rc = ref_count_[static_cast<std::size_t>(page)];
    if (rc != 0) {
        throw std::logic_error("KvBlockAllocator::alloc_one: corrupt free stack entry " +
                               std::to_string(page) + " with ref_count=" + std::to_string(rc));
    }
    rc = 1;
    return page;
}

bool KvBlockAllocator::alloc_n(std::size_t n, std::vector<std::int32_t>& out) {
    if (n == 0) {
        return true;
    }
    if (free_stack_.size() < n) {
        return false;
    }
    out.reserve(out.size() + n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::int32_t page = free_stack_.back();
        free_stack_.pop_back();
        auto& rc = ref_count_[static_cast<std::size_t>(page)];
        if (rc != 0) {
            throw std::logic_error("KvBlockAllocator::alloc_n: corrupt free stack entry " +
                                   std::to_string(page));
        }
        rc = 1;
        out.push_back(page);
    }
    return true;
}

void KvBlockAllocator::incref(std::int32_t page) {
    check_page_id(page, "incref");
    auto& rc = ref_count_[static_cast<std::size_t>(page)];
    if (rc == 0) {
        throw std::logic_error("KvBlockAllocator::incref: page " + std::to_string(page) +
                               " is free (ref_count == 0)");
    }
    if (rc == std::numeric_limits<std::uint32_t>::max()) {
        throw std::logic_error("KvBlockAllocator::incref: ref_count overflow on page " +
                               std::to_string(page));
    }
    ++rc;
}

void KvBlockAllocator::incref_many(std::span<const std::int32_t> pages) {
    for (std::int32_t page : pages) {
        incref(page);
    }
}

bool KvBlockAllocator::decref(std::int32_t page) {
    check_page_id(page, "decref");
    auto& rc = ref_count_[static_cast<std::size_t>(page)];
    if (rc == 0) {
        throw std::logic_error("KvBlockAllocator::decref: double-free on page " +
                               std::to_string(page));
    }
    --rc;
    if (rc == 0) {
        free_stack_.push_back(page);
        return true;
    }
    return false;
}

std::size_t KvBlockAllocator::decref_many(std::span<const std::int32_t> pages) {
    std::size_t freed = 0;
    for (std::int32_t page : pages) {
        if (decref(page)) {
            ++freed;
        }
    }
    return freed;
}

std::uint32_t KvBlockAllocator::ref_count(std::int32_t page) const {
    check_page_id(page, "ref_count");
    return ref_count_[static_cast<std::size_t>(page)];
}

void KvBlockAllocator::validate_invariants() const {
    if (free_stack_.size() > capacity_) {
        throw std::logic_error("KvBlockAllocator invariant: free_stack exceeds capacity");
    }
    std::vector<std::uint8_t> seen_free(capacity_, 0);
    for (std::int32_t page : free_stack_) {
        check_page_id(page, "validate_invariants");
        const auto idx = static_cast<std::size_t>(page);
        if (seen_free[idx]) {
            throw std::logic_error("KvBlockAllocator invariant: duplicate free page " +
                                   std::to_string(page));
        }
        if (ref_count_[idx] != 0) {
            throw std::logic_error("KvBlockAllocator invariant: free page " +
                                   std::to_string(page) + " has non-zero ref_count");
        }
        seen_free[idx] = 1;
    }
    std::size_t live = 0;
    for (std::size_t i = 0; i < capacity_; ++i) {
        if (ref_count_[i] > 0) {
            ++live;
            if (seen_free[i]) {
                throw std::logic_error("KvBlockAllocator invariant: live page on free stack");
            }
        } else if (!seen_free[i]) {
            throw std::logic_error("KvBlockAllocator invariant: leaked zero-ref page " +
                                   std::to_string(i));
        }
    }
    if (live + free_stack_.size() != capacity_) {
        throw std::logic_error("KvBlockAllocator invariant: live + free != capacity");
    }
}

}  // namespace chonkengine::cache
