#pragma once

// Decode rounds under an output constraint: a JSON grammar, a required tool call or the forced end
// of a thinking budget. Rank 0 decides here what a round may verify; rank 1 receives the result.
//
// A round must emit what one-token steps would. Each verify column therefore carries the mask of
// the state after the drafts before it, computed on a copy of the request's state. The state itself
// advances only over accepted tokens, so a rejected draft needs no rollback.

#include "chonkengine/types.h"
#include "text/output_session.h"
#include "text/structured_output.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace chonkengine::engine {

struct ConstraintState {
    const text::OutputSession& session;
    const text::StructuredOutputMatcher& matcher;
    std::size_t control_cursor = 0;  // tokens of the pending control span already emitted

    [[nodiscard]] std::span<const TokenId> control() const;
    // True when the next token is forced or masked.
    [[nodiscard]] bool active() const;
};

// Up to max_tokens tokens that must come next, whatever the model says.
[[nodiscard]] std::vector<TokenId> forced_run(const ConstraintState& state, std::size_t max_tokens);

struct RoundConstraints {
    std::size_t drafts = 0;  // how many of the proposed drafts to verify
    TokenFilter filter;      // applies to every column; at most four ids
    std::vector<std::vector<std::uint32_t>> masks;  // full-vocabulary mask per column; empty = none
};

inline constexpr std::size_t kInlineFilterIds = 4;

// Constraints for verifying `drafts`, of which the first `forced` come from forced_run().
// allow_filter = false returns masks only.
[[nodiscard]] RoundConstraints constrain_round(const ConstraintState& state,
                                               std::span<const TokenId> drafts, std::size_t forced,
                                               const ResolvedSamplingParameters& sampling,
                                               bool allow_filter = true);

// Feeds one round's tokens to the session. A control span is published once it is complete.
text::OutputDecision publish_round(text::OutputSession& session, std::size_t& control_cursor,
                                   std::span<const TokenId> tokens, std::uint32_t remaining,
                                   FinishReason limit, text::PublishedOutput& published);

}  // namespace chonkengine::engine
