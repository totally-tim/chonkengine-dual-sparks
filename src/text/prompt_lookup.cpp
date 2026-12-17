// Modified for chonkengine from cinference:src/models/qwen3_5/program/speculative/prompt_lookup.cpp @ 383e5db. See NOTICE.
#include "text/prompt_lookup.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <utility>

namespace chonkengine::text {
namespace {

// Per observed round, older evidence decays so the estimate follows the output's current mode
// (free reasoning text vs. copied code).
constexpr double kDecay       = 0.9;
constexpr double kPriorHits   = 1.0;
constexpr double kPriorMisses = 3.0;
constexpr double kMinimum     = 0.01;
constexpr double kMaximum     = 0.97;
// A proposal whose context suffix matches its earlier occurrence beyond the longest window is
// likely copied text: each further matched token counts as kMatchWeight prior hits, up to
// kMatchLimit matched tokens, so a long match is trusted from its first round.
constexpr std::size_t kMatchFloor = 8;
constexpr std::size_t kMatchLimit = 128;
constexpr double kMatchWeight     = 1.0;
// Cap work on the decode thread. A miss can still use a shorter window or DFlash.
constexpr std::size_t kMaxProbes = 64;

// Mix each pair once for the 8-, 4- and 2-token windows. The caller
// checks candidate tokens for equality before accepting a match.
std::array<std::uint32_t, 3> suffix_hashes(const TokenId* end) {
    auto pair = [](const TokenId* p) {
        const auto key = (std::uint64_t(std::uint32_t(p[-2])) << 32) | std::uint32_t(p[-1]);
        return static_cast<std::uint32_t>((key * 0x9e3779b97f4a7c15ULL) >> 32);
    };
    const auto h2 = pair(end);
    const auto h4 = h2 ^ std::rotl(pair(end - 2), 13);
    const auto h8 = h4 ^ std::rotl(pair(end - 4), 19) ^ std::rotl(pair(end - 6), 7);
    return {h8, h4, h2};
}

std::array<std::uint32_t, 3> short_hashes(std::span<const TokenId> context) {
    TokenId pad[8]{};
    std::copy(context.begin(), context.end(), pad + 8 - context.size());
    return suffix_hashes(pad + 8);
}

} // namespace

void PromptLookup::index_until(std::span<const TokenId> context, std::size_t end) {
    constexpr std::size_t kMaxBuckets = 65536;
    if (heads_.empty() || (heads_.size() < kMaxBuckets && end > heads_.size() * 8)) {
        const auto buckets = std::clamp(std::bit_ceil(end) / 4, std::size_t{64}, kMaxBuckets);
        heads_.assign(buckets, {});
        previous_.clear();
    }
    if (end > previous_.capacity()) {
        previous_.reserve(end + std::max<std::size_t>(128, end / 8));
    }
    for (std::size_t i = previous_.size(); i < end; ++i) {
        const auto n = static_cast<std::uint32_t>(i + 1);
        Links links{};
        auto insert = [&](std::size_t w, std::uint32_t hash) {
            links[w] = std::exchange(heads_[hash & (heads_.size() - 1)][w], n);
        };
        if (n >= kWindows.front()) {
            const auto hashes = suffix_hashes(context.data() + n);
            for (std::size_t w = 0; w < hashes.size(); ++w) insert(w, hashes[w]);
        } else {
            const auto hashes = short_hashes(context.first(n));
            for (std::size_t w = 0; w < hashes.size(); ++w) {
                if (n >= kWindows[w]) insert(w, hashes[w]);
            }
        }
        previous_.push_back(links);
    }
    indexed_last_ = context[end - 1];
}

std::uint32_t PromptLookup::propose(std::span<const TokenId> context, std::span<TokenId> out) {
    proposal_.clear();
    proposal_window_         = -1;
    const std::size_t length = context.size();
    const auto indexed       = previous_.size();
    if (indexed >= length || (indexed && context[indexed - 1] != indexed_last_)) {
        heads_.clear();
        previous_.clear();
        estimates_ = {};
    }
    // Never index the anchor itself, even when the caller rewinds one token.
    if (length <= kWindows.back() || out.empty()) { return 0; }
    index_until(context, length - 1);
    const auto hashes = length >= kWindows.front() ? suffix_hashes(context.data() + length)
                                                    : short_hashes(context);
    for (std::size_t window = 0; window < kWindows.size(); ++window) {
        const std::uint32_t size = kWindows[window];
        if (length < size + 1) { continue; }
        const TokenId* suffix    = context.data() + length - size;
        auto end1 = heads_[hashes[window] & (heads_.size() - 1)][window];
        std::size_t probes = 0;
        while (end1 && probes < kMaxProbes) {
            if (std::equal(suffix, suffix + size, context.data() + end1 - size)) break;
            end1 = previous_[end1 - 1][window];
            ++probes;
        }
        if (!end1 || probes == kMaxProbes) continue;
        const std::size_t end = end1 - 1;
        std::size_t match = size;
        while (match < kMatchLimit && match <= end &&
               context[end - match] == context[length - 1 - match]) {
            ++match;
        }
        // The continuation after the occurrence; past the anchor it repeats with the period.
        const std::size_t period = length - 1 - end;
        for (std::size_t j = 0; j < out.size(); ++j) {
            const std::size_t source = end + 1 + j;
            out[j]                   = source < length ? context[source] : out[j - period];
        }
        proposal_.assign(out.begin(), out.end());
        proposal_window_ = static_cast<int>(window);
        proposal_match_  = match;
        return static_cast<std::uint32_t>(out.size());
    }
    return 0;
}

void PromptLookup::observe(std::span<const TokenId> committed) {
    if (proposal_window_ < 0) { return; }
    const std::size_t limit = std::min(proposal_.size(), committed.size());
    std::size_t hits        = 0;
    while (hits < limit && proposal_[hits] == committed[hits]) { ++hits; }
    Estimate& estimate = estimates_[static_cast<std::size_t>(proposal_window_)];
    estimate.hits      = kDecay * estimate.hits + static_cast<double>(hits);
    estimate.misses    = kDecay * estimate.misses + (hits < limit ? 1.0 : 0.0);
    proposal_window_   = -1;
}

float PromptLookup::log_probability() const noexcept {
    if (proposal_window_ < 0) { return 0.0F; }
    const Estimate& estimate = estimates_[static_cast<std::size_t>(proposal_window_)];
    const double matched =
        kMatchWeight *
        static_cast<double>(proposal_match_ > kMatchFloor ? proposal_match_ - kMatchFloor : 0);
    const double probability =
        (estimate.hits + kPriorHits + matched) /
        (estimate.hits + estimate.misses + kPriorHits + kPriorMisses + matched);
    return static_cast<float>(std::log(std::clamp(probability, kMinimum, kMaximum)));
}

bool PromptLookup::confident() const noexcept {
    return proposal_window_ >= 0 && log_probability() >= std::log(kConfident);
}

} // namespace chonkengine::text
