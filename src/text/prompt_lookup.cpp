// Modified for chonkengine from cinference:src/models/qwen3_5/program/speculative/prompt_lookup.cpp @ 383e5db. See NOTICE.
#include "text/prompt_lookup.h"

#include <algorithm>
#include <cmath>

namespace chonkengine::text {
namespace {

// Per observed round, older evidence decays so the estimate follows the output's current mode
// (free reasoning text vs. copied code). On a complete 0-hit miss, hits decay faster so mode
// switches (leaving a copied block or hitting a rename mismatch) yield promptly back to MTP.
constexpr double kDecay           = 0.9;
constexpr double kZeroHitDecay    = 0.6;
constexpr double kMinimum         = 0.01;
constexpr double kMaximum         = 0.98;
constexpr std::size_t kMatchLimit = 128;

// Bounded rolling SAM window keeps memory <= ~12-18 MB even on 512K-1M token contexts while
// avoiding per-step rebuilds via a 32K token hysteresis slack.
constexpr std::size_t kSamSoftCap = SuffixAutomaton::kDefaultMaxTokens;  // 262,144
constexpr std::size_t kSamHardCap = kSamSoftCap + 32768;                 // 294,912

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

}  // namespace

void PromptLookup::reset() noexcept {
    sam_.reset();
    window_start_    = 0;
    indexed_end_     = 0;
    indexed_first_   = 0;
    indexed_mid_     = 0;
    indexed_last_    = 0;
    estimates_       = {};
    proposal_.clear();
    proposal_window_ = -1;
    proposal_match_  = 0;
}

void PromptLookup::index_until(std::span<const TokenId> context, std::size_t end) {
    if (indexed_end_ == 0 || end > window_start_ + kSamHardCap) {
        window_start_ = (end > kSamSoftCap) ? (end - kSamSoftCap) : 0;
        const std::size_t count = end - window_start_;
        sam_.reset();
        sam_.reserve(count);
        sam_.extend_batch(context.subspan(window_start_, count));
        indexed_end_   = end;
        indexed_first_ = context[window_start_];
        indexed_mid_   = context[window_start_ + count / 2];
        indexed_last_  = context[end - 1];
        return;
    }

    if (end > indexed_end_) {
        const std::size_t delta = end - indexed_end_;
        if (delta == 1) {
            sam_.extend(context[indexed_end_]);
        } else {
            sam_.extend_batch(context.subspan(indexed_end_, delta));
        }
        indexed_end_  = end;
        indexed_mid_  = context[window_start_ + (indexed_end_ - window_start_) / 2];
        indexed_last_ = context[end - 1];
    }
}

std::uint32_t PromptLookup::propose(std::span<const TokenId> context, std::span<TokenId> out) {
    proposal_.clear();
    proposal_window_         = -1;
    proposal_match_          = 0;
    const std::size_t length = context.size();

    if (indexed_end_ >= length ||
        (indexed_end_ > 0 &&
         (context[indexed_end_ - 1] != indexed_last_ ||
          context[window_start_] != indexed_first_ ||
          context[window_start_ + (indexed_end_ - window_start_) / 2] != indexed_mid_))) {
        sam_.reset();
        window_start_  = 0;
        indexed_end_   = 0;
        indexed_first_ = 0;
        indexed_mid_   = 0;
        indexed_last_  = 0;
        estimates_     = {};
    }

    // Never index the anchor itself, even when the caller rewinds one token.
    if (length <= kSearchWindows.back() || out.empty()) { return 0; }
    index_until(context, length - 1);

    const SamMatch match =
        sam_.match_anchor_and_draft(context[length - 1], out, kSearchWindows.back());
    if (match.drafted == 0 || match.match_len < kSearchWindows.back()) { return 0; }

    proposal_.assign(out.begin(), out.begin() + match.drafted);
    proposal_window_ = static_cast<int>(window_for_match(match.match_len));
    proposal_match_  = match.match_len;
    return match.drafted;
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
    Estimate& estimate     = estimates_[static_cast<std::size_t>(proposal_window_)];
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
