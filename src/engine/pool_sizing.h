#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace chonkengine::engine {

inline constexpr std::uint64_t kGiB = 1ull << 30;
inline constexpr std::uint64_t kLargeDevice = 96 * kGiB;

constexpr std::uint64_t pool_headroom(std::uint64_t total_bytes) {
    return (total_bytes >= kLargeDevice ? 24 : 8) * kGiB;
}

struct PoolLayout {
    std::uint64_t context_pages;
    std::uint64_t fixed_bytes;
    std::uint64_t page_bytes;
    std::uint64_t checkpoint_bytes;
    std::uint64_t requested_pages;
    std::uint64_t requested_checkpoints;

    bool operator==(const PoolLayout&) const = default;
};

// Exchange once over the TP control socket before allocating any physical IDs.
struct PoolOffer {
    PoolLayout layout;
    std::uint64_t free_bytes;
    std::uint64_t total_bytes;

    std::uint64_t budget() const {
        // Allow another GiB for the step runner, CUDA graphs and allocation rounding.
        const auto reserved = pool_headroom(total_bytes) + kGiB + layout.fixed_bytes;
        return free_bytes > reserved ? free_bytes - reserved : 0;
    }
};

struct PoolPlan {
    std::int32_t pages;
    std::int32_t checkpoints;
};

inline PoolPlan plan_pools(const PoolOffer& local, const PoolOffer& peer) {
    const auto& l = local.layout;
    if (l != peer.layout) throw std::invalid_argument("TP ranks disagree on cache layout or overrides");
    if (!l.context_pages || !l.page_bytes || !l.checkpoint_bytes) {
        throw std::invalid_argument("Invalid cache layout");
    }

    auto pages = l.requested_pages;
    auto slots = l.requested_checkpoints;
    const auto budget = std::min(local.budget(), peer.budget());
    // Enforce the headroom budget on all explicit overrides, including when both pools are set.
    if (pages > budget / l.page_bytes || slots > budget / l.checkpoint_bytes ||
        (pages > 0 && slots > 0 && pages * l.page_bytes > budget - slots * l.checkpoint_bytes)) {
        throw std::runtime_error("Explicit cache pool exceeds the auto-sizing memory budget");
    }
    if (!pages || !slots) {
        const bool large = std::min(local.total_bytes, peer.total_bytes) >= kLargeDevice;
        const auto page_cap = l.context_pages * (large ? 4 : 2);
        // 2048 GDP slots (~15.1 GiB/rank at TP=2) double reachable multi-agent turn history while
        // coexisting with 65,536 FP8 trunk + BF16 MTP KV pages (~31.5 GiB free > 24 GiB floor).
        const std::uint64_t slot_cap = large ? 2048 : 1024;
        // Reserve either explicit pool in full before sizing the other. The
        // all-auto split retains 60% for KV until the page cap is reached.
        if (!pages) {
            const auto kv_budget = slots ? budget - slots * l.checkpoint_bytes : budget * 3 / 5;
            pages = std::min(page_cap, kv_budget / l.page_bytes);
            if (!pages) throw std::runtime_error("Insufficient headroom for one KV page");
        }
        if (!slots) {
            slots = std::min(slot_cap, (budget - pages * l.page_bytes) / l.checkpoint_bytes);
        }
    }
    return {static_cast<std::int32_t>(pages), static_cast<std::int32_t>(slots)};
}

}  // namespace chonkengine::engine
