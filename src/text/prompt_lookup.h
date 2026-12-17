// Modified for chonkengine from cinference:src/models/qwen3_5/program/speculative/prompt_lookup.h @ 383e5db. See NOTICE.
#pragma once

#include "chonkengine/types.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace chonkengine::text {

// Prompt-lookup proposals for DFlash2 verify trees. A proposal continues the context (whose last
// token is the round's anchor) after the newest match found in a bounded search of the longest
// indexed suffix window (8, 4 or 2 tokens). Each window length keeps its own estimate
// of the probability that a proposed token is committed given that the previous one was, learned
// from how far earlier proposals matched the committed tokens; a suffix that matches its earlier
// occurrence well beyond the longest window raises the estimate of that proposal.
class PromptLookup {
public:
    static constexpr std::array<std::uint32_t, 3> kWindows{8, 4, 2};

    // Incrementally indexes one request. Extend the context or rewind to a
    // shorter prefix. Use a fresh instance when changing requests.
    // Writes up to out.size() tokens and returns how many.
    std::uint32_t propose(std::span<const TokenId> context, std::span<TokenId> out);

    // Scores the last proposal against the round's committed tokens.
    void observe(std::span<const TokenId> committed);

    // Log-probability of each token of the last proposal (0 when there is none).
    [[nodiscard]] float log_probability() const noexcept;

    // Whether the last proposal is trusted enough to be verified alone, without drafting: its
    // per-token estimate is at least kConfident (0.97 is the estimate's ceiling).
    [[nodiscard]] bool confident() const noexcept;
    static constexpr float kConfident = 0.96F;

private:
    using Links = std::array<std::uint32_t, kWindows.size()>;
    // Each bucket points to the newest end position plus one. Follow earlier
    // positions to resolve collisions against the original token IDs.
    std::vector<Links> heads_;
    std::vector<Links> previous_;

    struct Estimate {
        double hits   = 0.0;
        double misses = 0.0;
    };

    void index_until(std::span<const TokenId> context, std::size_t end);

    std::array<Estimate, kWindows.size()> estimates_;
    TokenId indexed_last_ = 0;
    std::vector<TokenId> proposal_;
    int proposal_window_        = -1;
    std::size_t proposal_match_ = 0; // tokens of the context suffix equal to the occurrence's
};

} // namespace chonkengine::text
