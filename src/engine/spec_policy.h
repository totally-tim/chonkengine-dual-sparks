#pragma once

// Per-request choices for speculative decoding: how many MTP tokens to draft, and whether a prompt
// lookup proposal is worth more than the MTP round it would replace. Both use only past acceptance
// counts and the lookup estimate, never the value of a pending draft, so they cannot bias output.

#include <algorithm>
#include <array>
#include <cstdint>

namespace chonkengine::engine {

// Single-user round costs in ms, measured on the Spark pair for widths 1 to 4 and 8 and
// interpolated for 5 to 7. Only their ratios matter.
inline constexpr std::array<double, 8> kVerifyMs{14.24, 15.4, 16.6, 17.73, 19.0, 20.3, 21.5, 22.8};
inline constexpr double kDraftMs = 2.0;  // each MTP pass; the first one also refreshes the cache

[[nodiscard]] inline double round_ms(int verified, int next_drafts) noexcept {
    return kVerifyMs[static_cast<std::size_t>(verified)] + kDraftMs * std::max(1, next_drafts);
}

// Expected tokens from a round that verifies n drafts, each accepted with probability p.
[[nodiscard]] inline double expected_tokens(double p, int n) noexcept {
    double tokens = 1.0, reach = 1.0;
    for (int i = 0; i < n; ++i) tokens += reach *= p;
    return tokens;
}

// MTP drafts per round, 1 to 3: the depth with the best expected tokens per ms at the acceptance
// seen in the last 32 rounds. Break-even is near 0.53 from one to two drafts and 0.69 from two to
// three.
class DraftDepthPolicy {
public:
    static constexpr int kMaxDepth = 3;

    explicit DraftDepthPolicy(int start = 2) noexcept : depth_(start) {}

    [[nodiscard]] int depth() const noexcept { return depth_; }

    // Estimated probability that a draft is accepted when all drafts before it were. Drafts after
    // the first rejection were never tested, so they do not count as failures.
    [[nodiscard]] double acceptance() const noexcept {
        // Four trials at the typical rate keep the first rounds from swinging it.
        double hits = 0.6 * 4, trials = 4;
        for (int i = 0; i < count_; ++i) {
            hits += window_[i].accepted;
            trials += std::min(window_[i].accepted + 1, window_[i].offered);
        }
        return hits / trials;
    }

    void observe(int accepted, int offered) noexcept {
        if (offered <= 0) return;
        window_[next_] = {accepted, offered};
        next_          = (next_ + 1) % kWindow;
        count_         = std::min(count_ + 1, kWindow);
        if (++since_change_ < kMinRounds) return;

        // Move one step, and only for a clear gain, so noise near break-even does not flip it.
        const double p     = acceptance();
        const double floor = 1.01 * tokens_per_ms(p, depth_);
        if (depth_ < kMaxDepth && tokens_per_ms(p, depth_ + 1) > floor) {
            ++depth_;
            since_change_ = 0;
        } else if (depth_ > 1 && tokens_per_ms(p, depth_ - 1) > floor) {
            --depth_;
            since_change_ = 0;
        }
    }

private:
    [[nodiscard]] static double tokens_per_ms(double p, int depth) noexcept {
        return expected_tokens(p, depth) / round_ms(depth, depth);
    }

    static constexpr int kWindow    = 32;
    static constexpr int kMinRounds = 8;
    struct Round {
        int accepted = 0;
        int offered  = 0;
    };
    std::array<Round, kWindow> window_{};
    int depth_        = 2;
    int next_         = 0;
    int count_        = 0;
    int since_change_ = 0;
};

struct LookupChoice {
    int tokens     = 0;     // proposal tokens to verify; 0 keeps the MTP round
    bool draft_mtp = true;  // draft MTP tokens for the next round, or only refresh the cache
};

// Compares lookup with the MTP round it replaces. Time is priced at the steady MTP rate, so a
// longer round must earn the tokens MTP would have produced meanwhile.
//   available, lookup_p: length of the lookup proposal and its per-token acceptance estimate
//   ready, mtp_p:        MTP drafts already waiting for this round, and their acceptance
//   depth:               MTP drafts to make for the next round
[[nodiscard]] inline LookupChoice choose_lookup(int available, double lookup_p, int ready,
                                                double mtp_p, int depth) noexcept {
    available          = std::min(available, static_cast<int>(kVerifyMs.size()) - 1);
    const double rate  = expected_tokens(mtp_p, depth) / round_ms(depth, depth);
    const auto surplus = [&](double p, int n, int next) {
        return expected_tokens(p, n) - rate * round_ms(n, next);
    };
    // Entering a round with no MTP drafts costs this much, unless lookup fires again. A fully
    // accepted proposal is taken as the sign that it will.
    const double no_drafts = surplus(mtp_p, depth, depth) - surplus(mtp_p, 0, depth);

    LookupChoice best;
    double best_surplus = surplus(mtp_p, ready, depth);
    double full         = 1.0;
    for (int n = 1; n <= available; ++n) {
        full *= lookup_p;
        const double with_mtp = surplus(lookup_p, n, depth);
        const double refresh  = surplus(lookup_p, n, 0) - (1.0 - full) * no_drafts;
        if (std::max(with_mtp, refresh) > best_surplus) {
            best_surplus = std::max(with_mtp, refresh);
            best         = {n, with_mtp >= refresh};
        }
    }
    return best;
}

}  // namespace chonkengine::engine
