// Modified for chonkengine from cinference:src/models/qwen3_5/program/speculative/prompt_lookup.cpp @ 383e5db. See NOTICE.
#include "text/prompt_lookup.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <utility>

namespace chonkengine::text {
namespace {

// Per observed round, older evidence decays so the estimate follows the output's current mode
// (free reasoning text vs. copied code). On a complete 0-hit miss, hits decay faster so mode
// switches (leaving a copied block or hitting a rename mismatch) yield promptly back to MTP.
constexpr double kDecay         = 0.9;
constexpr double kZeroHitDecay  = 0.6;
constexpr double kMinimum       = 0.01;
constexpr double kMaximum       = 0.98;
constexpr std::size_t kMatchLimit = 128;
// High-coverage hash table & bounded probe budget (keeps incremental propose() < 50 us at 200K+).
constexpr std::size_t kMaxBuckets = 262144;
constexpr std::size_t kMaxProbes  = 128;

// Length-aware cold prior probability: short accidental n-gram hits (2..5 tokens) stay conservative
// while verbatim code/text suffixes (>= 6 greedy, >= 8 sampled, >= 16 long copy) start calibrated.
double length_prior_rate(std::size_t match_len) noexcept {
    switch (match_len) {
    case 0:
    case 1:
        return 0.15;
    case 2:
        return 0.35;
    case 3:
        return 0.48;
    case 4:
        return 0.60;
    case 5:
        return 0.70;
    case 6:
        return 0.80;
    case 7:
        return 0.83;
    case 8:
        return 0.86;
    default: {
        const double extra = static_cast<double>(std::min(match_len, kMatchLimit) - 8);
        return 0.86 + (0.975 - 0.86) * (1.0 - std::exp(-0.08 * extra));
    }
    }
}

// Prior pseudo-count weight: stays small (4.0) for short/medium matches so empirical evidence
// dominates within a few rounds and steady-state 100% copying reaches kMaximum without deadlocking,
// while longer verbatim matches carry extra prior confidence on cold rounds.
double length_prior_weight(std::size_t match_len) noexcept {
    if (match_len <= 8) return 4.0;
    const double extra = static_cast<double>(std::min<std::size_t>(match_len - 8, 48));
    return 4.0 + 0.25 * extra;
}

// Mix each pair once for the 16-, 8-, 4-, and 2-token windows. The caller checks candidate tokens
// for exact equality before accepting a match.
std::array<std::uint32_t, 4> suffix_hashes(const TokenId* end) noexcept {
    auto pair = [](const TokenId* p) noexcept {
        const auto key = (std::uint64_t(std::uint32_t(p[-2])) << 32) | std::uint32_t(p[-1]);
        return static_cast<std::uint32_t>((key * 0x9e3779b97f4a7c15ULL) >> 32);
    };
    const auto h2  = pair(end);
    const auto h4  = h2 ^ std::rotl(pair(end - 2), 13);
    const auto h8  = h4 ^ std::rotl(pair(end - 4), 19) ^ std::rotl(pair(end - 6), 7);
    const auto h16 = h8 ^ std::rotl(pair(end - 8), 23) ^ std::rotl(pair(end - 10), 11) ^
                     std::rotl(pair(end - 12), 29) ^ std::rotl(pair(end - 14), 5);
    return {h16, h8, h4, h2};
}

std::array<std::uint32_t, 4> short_hashes(std::span<const TokenId> context) noexcept {
    TokenId pad[16]{};
    const std::size_t n = std::min<std::size_t>(context.size(), 16);
    std::copy(context.end() - static_cast<std::ptrdiff_t>(n), context.end(), pad + 16 - n);
    return suffix_hashes(pad + 16);
}

}  // namespace

void PromptLookup::reset() noexcept {
    heads_.clear();
    previous_.clear();
    estimates_       = {};
    indexed_last_    = 0;
    proposal_.clear();
    proposal_window_ = -1;
    proposal_match_  = 0;
}

void PromptLookup::index_until(std::span<const TokenId> context, std::size_t end) {
    if (heads_.empty() || (heads_.size() < kMaxBuckets && end > heads_.size() * 4)) {
        const auto buckets = std::clamp(std::bit_ceil(end), std::size_t{64}, kMaxBuckets);
        heads_.assign(buckets, {});
        previous_.clear();
    }
    if (end > previous_.capacity()) {
        previous_.reserve(end + std::max<std::size_t>(128, end / 8));
    }
    const std::size_t mask = heads_.size() - 1;
    for (std::size_t i = previous_.size(); i < end; ++i) {
        const auto n = static_cast<std::uint32_t>(i + 1);
        Links links{};
        auto insert = [&](std::size_t w, std::uint32_t hash) {
            links[w] = std::exchange(heads_[hash & mask][w], n);
        };
        if (n >= kSearchWindows.front()) {
            const auto hashes = suffix_hashes(context.data() + n);
            for (std::size_t w = 0; w < hashes.size(); ++w) insert(w, hashes[w]);
        } else {
            const auto hashes = short_hashes(context.first(n));
            for (std::size_t w = 0; w < hashes.size(); ++w) {
                if (n >= kSearchWindows[w]) insert(w, hashes[w]);
            }
        }
        previous_.push_back(links);
    }
    indexed_last_ = context[end - 1];
}

std::uint32_t PromptLookup::propose(std::span<const TokenId> context, std::span<TokenId> out) {
    proposal_.clear();
    proposal_window_         = -1;
    proposal_match_          = 0;
    const std::size_t length = context.size();
    const auto indexed       = previous_.size();
    if (indexed >= length || (indexed && context[indexed - 1] != indexed_last_)) {
        heads_.clear();
        previous_.clear();
        estimates_ = {};
    }
    // Never index the anchor itself, even when the caller rewinds one token.
    if (length <= kSearchWindows.back() || out.empty()) { return 0; }
    index_until(context, length - 1);

    const auto hashes = length >= kSearchWindows.front() ? suffix_hashes(context.data() + length)
                                                         : short_hashes(context);
    const std::size_t mask = heads_.size() - 1;
    std::size_t best_end   = 0;
    std::size_t best_match = 0;

    for (std::size_t window = 0; window < kSearchWindows.size(); ++window) {
        const std::uint32_t size = kSearchWindows[window];
        if (length < size + 1) { continue; }
        const TokenId* suffix         = context.data() + length - size;
        auto end1                     = heads_[hashes[window] & mask][window];
        std::size_t probes            = 0;
        std::size_t window_best_match = 0;
        while (end1 && probes < kMaxProbes) {
            const std::size_t cand_end = static_cast<std::size_t>(end1) - 1;
            if (end1 >= size &&
                std::equal(suffix, suffix + size, context.data() + end1 - size)) {
                std::size_t match = size;
                while (match < kMatchLimit && match <= cand_end &&
                       context[cand_end - match] == context[length - 1 - match]) {
                    ++match;
                }
                if (match > best_match) {
                    best_match = match;
                    best_end   = cand_end;
                }
                if (match > window_best_match) { window_best_match = match; }
                if (best_match >= kMatchLimit) { break; }
            }
            end1 = previous_[cand_end][window];
            ++probes;
        }
        if (best_match >= kMatchLimit) { break; }
        // If this window found a match and traversed its full chain without hitting the probe cap,
        // no shorter window can produce a strictly longer match.
        if (window_best_match >= size && probes < kMaxProbes) { break; }
    }

    if (best_match == 0) { return 0; }

    // The continuation after the occurrence; past the anchor it repeats with the period.
    const std::size_t period = length - 1 - best_end;
    for (std::size_t j = 0; j < out.size(); ++j) {
        const std::size_t source = best_end + 1 + j;
        out[j]                   = source < length ? context[source] : out[j - period];
    }
    proposal_.assign(out.begin(), out.end());
    proposal_window_ = static_cast<int>(window_for_match(best_match));
    proposal_match_  = best_match;
    return static_cast<std::uint32_t>(out.size());
}

void PromptLookup::observe(std::span<const TokenId> committed) {
    if (proposal_window_ < 0) { return; }
    const std::size_t limit = std::min(proposal_.size(), committed.size());
    if (limit == 0) {
        proposal_window_ = -1;
        return;
    }
    std::size_t hits = 0;
    while (hits < limit && proposal_[hits] == committed[hits]) { ++hits; }
    Estimate& estimate = estimates_[static_cast<std::size_t>(proposal_window_)];
    const double hit_decay = (hits == 0) ? kZeroHitDecay : kDecay;
    estimate.hits          = hit_decay * estimate.hits + static_cast<double>(hits);
    estimate.misses        = kDecay * estimate.misses + (hits < limit ? 1.0 : 0.0);
    proposal_window_       = -1;
}

double PromptLookup::expected_accept_rate(std::size_t match_len) const noexcept {
    if (match_len == 0) { return 0.0; }
    const std::size_t w      = window_for_match(match_len);
    const Estimate& estimate = estimates_[w];
    const double prior_w     = length_prior_weight(match_len);
    const double prior_hits  = prior_w * length_prior_rate(match_len);
    const double probability =
        (estimate.hits + prior_hits) / (estimate.hits + estimate.misses + prior_w);
    return std::clamp(probability, kMinimum, kMaximum);
}

double PromptLookup::expected_accept_rate() const noexcept {
    if (proposal_window_ < 0 || proposal_match_ == 0) { return 0.0; }
    return expected_accept_rate(proposal_match_);
}

float PromptLookup::log_probability() const noexcept {
    if (proposal_window_ < 0 || proposal_match_ == 0) { return 0.0F; }
    return static_cast<float>(std::log(expected_accept_rate(proposal_match_)));
}

std::uint32_t PromptLookup::proposal_window_size() const noexcept {
    if (proposal_window_ < 0 ||
        static_cast<std::size_t>(proposal_window_) >= kSearchWindows.size()) {
        return 0;
    }
    return kSearchWindows[static_cast<std::size_t>(proposal_window_)];
}

bool PromptLookup::meets_match_floor(bool sampled) const noexcept {
    if (proposal_window_ < 0 || proposal_match_ == 0) { return false; }
    const std::size_t min_match = sampled ? kMinConfidentMatchSampled : kMinConfidentMatchGreedy;
    if (proposal_match_ >= min_match) { return true; }
    // Allow shorter matches only after sustained empirical hits confirm verbatim copying.
    const Estimate& estimate = estimates_[static_cast<std::size_t>(proposal_window_)];
    return estimate.hits >= 8.0 && expected_accept_rate(proposal_match_) >= 0.90;
}

bool PromptLookup::confident(bool sampled) const noexcept {
    if (!meets_match_floor(sampled)) { return false; }
    const double threshold = sampled ? static_cast<double>(kConfidentSampled)
                                     : static_cast<double>(kConfidentGreedy);
    return expected_accept_rate(proposal_match_) >= threshold;
}

}  // namespace chonkengine::text
