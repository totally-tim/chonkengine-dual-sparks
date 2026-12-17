#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace chonkengine::cache {

// Matches chonkengine PageMajor KV layout [page][kv_head][64][D] + 16 indexer block_keys per page.
inline constexpr int kPageSize = 64;

// Manages physical KV page IDs in [0, capacity_pages) with O(1) free-stack allocation and strict
// reference counting. Every page has ref_count == 0 iff it is present on the free stack.
class KvBlockAllocator {
public:
    static constexpr int kPageSize = chonkengine::cache::kPageSize;

    explicit KvBlockAllocator(std::size_t num_pages);

    // Allocates one physical page with ref_count = 1. Returns -1 when exhausted.
    [[nodiscard]] std::int32_t alloc_one();

    // Atomically allocates `n` physical pages (each with ref_count = 1) and appends them to `out`.
    // Returns false without modifying `out` or allocator state if fewer than `n` pages are free.
    [[nodiscard]] bool alloc_n(std::size_t n, std::vector<std::int32_t>& out);

    // Increments ref_count of an already-allocated page. Throws std::logic_error on invalid ID,
    // zero refcount (use-after-free), or overflow.
    void incref(std::int32_t page);
    void incref_many(std::span<const std::int32_t> pages);

    // Decrements ref_count of an allocated page, returning it to the free stack when ref_count
    // hits 0. Returns true iff the page was returned to the free stack. Throws std::logic_error on
    // invalid ID or double-free (ref_count == 0).
    bool decref(std::int32_t page);
    std::size_t decref_many(std::span<const std::int32_t> pages);

    [[nodiscard]] std::uint32_t ref_count(std::int32_t page) const;
    [[nodiscard]] std::size_t free_pages() const noexcept { return free_stack_.size(); }
    [[nodiscard]] std::size_t used_pages() const noexcept {
        return capacity_ - free_stack_.size();
    }
    [[nodiscard]] std::size_t capacity_pages() const noexcept { return capacity_; }

    // Verifies all internal invariants (no duplicate free entries, ref_count == 0 iff free,
    // free_pages() + used_pages() == capacity_pages()). Throws std::logic_error on violation.
    void validate_invariants() const;

private:
    void check_page_id(std::int32_t page, const char* op) const;

    std::size_t capacity_ = 0;
    std::vector<std::int32_t> free_stack_;
    std::vector<std::uint32_t> ref_count_;
};

}  // namespace chonkengine::cache
