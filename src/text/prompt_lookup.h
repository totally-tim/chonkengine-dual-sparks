// Modified for chonkengine from cinference:src/models/qwen3_5/program/speculative/prompt_lookup.h @ 383e5db. See NOTICE.
#pragma once

#include "chonkengine/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace chonkengine::text {

// Prompt-lookup proposals for speculative verify rounds. A proposal continues the context (whose
// last token is the round's anchor) after the longest matching suffix found across bounded hash
// probes of the indexed suffix windows ({16, 8, 4, 2} tokens, breaking ties in favor of the newest
// occurrence). Each length bucket keeps its own decayed empirical hit/miss estimate combined with a
// calibrated length-aware prior, avoiding cold/steady-state threshold deadlocks while keeping
// per-step lookup latency well under 50 us even at 200K+ context.
class PromptLookup {
public:
    // Preserved for SpeculationController compatibility ({8, 4, 2}).
    static constexpr std::array<std::uint32_t, 3> kWindows{8, 4, 2};
    // Full multi-scale suffix windows indexed and probed (longest match wins across all windows).
    static constexpr std::array<std::uint32_t, 4> kSearchWindows{16, 8, 4, 2};

    // Calibrated confidence floors (replaces the old deadlocked 0.96 threshold).
    static constexpr std::size_t kMinConfidentMatchGreedy  = 6;
    static constexpr std::size_t kMinConfidentMatchSampled = 8;
    static constexpr float kConfidentGreedy                = 0.78F;
    static constexpr float kConfidentSampled               = 0.84F;
    static constexpr float kConfident                      = kConfidentGreedy;

    // Incrementally indexes one request. Extend the context or rewind to a shorter prefix.
    // Use a fresh instance (or call reset()) when changing requests.
    // Writes up to out.size() tokens and returns how many.
    std::uint32_t propose(std::span<const TokenId> context, std::span<TokenId> out);

    // Scores the last proposal against the round's committed tokens.
    void observe(std::span<const TokenId> committed);

    // Clears all indexed state and empirical acceptance history.
    void reset() noexcept;

    // Calibrated per-token expected acceptance probability in [0.01, 0.98], combining the
    // empirical decayed hit rate of `match_len`'s window bucket with a length-aware prior.
    [[nodiscard]] double expected_accept_rate(std::size_t match_len) const noexcept;

    // Expected per-token acceptance probability of the current active proposal (0.0 when none).
    [[nodiscard]] double expected_accept_rate() const noexcept;

    // Log-probability of each token of the last proposal (0 when there is none).
    [[nodiscard]] float log_probability() const noexcept;

    // Exact suffix match length (tokens) of the active proposal (0 when there is none).
    [[nodiscard]] std::size_t proposal_match_length() const noexcept { return proposal_match_; }

    // Window size (16, 8, 4, or 2) bucket assigned to the active proposal (0 when there is none).
    [[nodiscard]] std::uint32_t proposal_window_size() const noexcept;

    // True when the active proposal satisfies the calibrated minimum suffix match floor
    // (>= 6 greedy, >= 8 sampled) or has strong sustained empirical confirmation.
    [[nodiscard]] bool meets_match_floor(bool sampled = false) const noexcept;

    // True when the active proposal is calibrated to beat typical MTP acceptance (fires cleanly
    // from match_len >= 6 greedy / >= 8 sampled and never deadlocks at steady state).
    [[nodiscard]] bool confident(bool sampled = false) const noexcept;

private:
    using Links = std::array<std::uint32_t, kSearchWindows.size()>;
    // Each bucket points to the newest end position plus one. Follow earlier
    // positions to resolve collisions against the original token IDs.
    std::vector<Links> heads_;
    std::vector<Links> previous_;

    struct Estimate {
        double hits   = 0.0;
        double misses = 0.0;
    };

    static constexpr std::size_t window_for_match(std::size_t match_len) noexcept {
        for (std::size_t w = 0; w < kSearchWindows.size(); ++w) {
            if (match_len >= kSearchWindows[w]) return w;
        }
        return kSearchWindows.size() - 1;
    }

    void index_until(std::span<const TokenId> context, std::size_t end);

    std::array<Estimate, kSearchWindows.size()> estimates_{};
    TokenId indexed_last_ = 0;
    std::vector<TokenId> proposal_;
    int proposal_window_        = -1;
    std::size_t proposal_match_ = 0;  // tokens of the context suffix equal to the occurrence's
};

}  // namespace chonkengine::text
