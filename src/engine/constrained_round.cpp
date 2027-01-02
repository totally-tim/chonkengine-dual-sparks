#include "engine/constrained_round.h"

#include "core/model_dims.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace chonkengine::engine {
namespace {

constexpr std::size_t kMaskWords = (dims::kVocab + 31u) / 32u;

std::vector<std::uint32_t> filter_mask(const TokenFilter& filter) {
    std::vector<std::uint32_t> mask(kMaskWords, filter.exclude ? 0xFFFFFFFFu : 0u);
    if constexpr (dims::kVocab % 32 != 0) mask.back() &= (1u << (dims::kVocab % 32)) - 1u;
    for (const TokenId id : filter.ids) {
        if (id < 0 || id >= dims::kVocab) continue;
        const std::uint32_t bit = 1u << (id & 31);
        auto& word = mask[static_cast<std::size_t>(id) >> 5];
        word = filter.exclude ? word & ~bit : word | bit;
    }
    return mask;
}

}  // namespace

std::span<const TokenId> ConstraintState::control() const {
    const auto pending = session.pending_control_tokens();
    return pending.empty() ? pending : pending.subspan(control_cursor);
}

bool ConstraintState::active() const {
    if (!control().empty()) return true;
    if (matcher.valid()) return matcher.is_active() || matcher.needs_token_mask();
    return !session.next_token_filter().ids.empty();
}

bool ConstraintState::has_request_constraint() const {
    return active() || matcher.valid() || session.has_constraints();
}

std::vector<TokenId> forced_run(const ConstraintState& state, std::size_t max_tokens) {
    if (const auto control = state.control(); !control.empty()) {
        const auto run = control.first(std::min(max_tokens, control.size()));
        return {run.begin(), run.end()};
    }
    if (state.matcher.valid()) return state.matcher.compute_forced_tokens(max_tokens);
    std::vector<TokenId> run;
    while (run.size() < max_tokens) {
        const auto filters = state.session.verify_filters(run);
        if (filters.empty()) break;
        const auto& next = filters.back();
        if (next.exclude || next.ids.size() != 1) break;
        run.push_back(next.ids.front());
    }
    return run;
}

RoundConstraints constrain_round(const ConstraintState& state, std::span<const TokenId> drafts,
                                 std::size_t forced, const ResolvedSamplingParameters& sampling,
                                 bool allow_filter) {
    (void)check_forced_draft_invariant(forced, drafts.size());

    RoundConstraints out;
    out.drafts = drafts.size();
    const auto set_mask = [&](std::size_t col, std::vector<std::uint32_t> mask) {
        out.masks.resize(col + 1);
        out.masks[col] = std::move(mask);
    };

    if (const auto control = state.control(); !control.empty()) {
        // The span is a transaction of its own, so its round may not sample past the end.
        if (forced != drafts.size() || forced >= control.size()) {
            throw std::logic_error("a control round must stay inside the control span");
        }
        set_mask(forced, filter_mask({{control[forced]}, false}));
        return out;
    }

    if (state.matcher.valid()) {
        std::vector<std::uint32_t> mask(kMaskWords);
        out.drafts = state.matcher.prepare_verification(
            drafts, forced, sampling, mask,
            [&](std::size_t col, const text::StructuredOutputMatcher&) { set_mask(col, mask); });
        (void)check_forced_draft_invariant(forced, out.drafts);
        return out;
    }

    const auto filters = state.session.verify_filters(drafts);
    if (filters.empty()) return out;
    // A draft outside the filter is never accepted, and nothing after it is reachable. Sampled
    // verification still needs it, because the correction draws from (p - q)+.
    const bool residual = sampling.temperature > 0.0f && !sampling.replay_seed;
    out.drafts          = std::min(drafts.size(), filters.size() - 1 + (residual ? 1 : 0));
    // Under replay_seed (residual == false), never allow filter trimming to drop forced tokens
    // whose columns have no logit mask.
    (void)check_forced_draft_invariant(forced, out.drafts);

    const auto& first = filters.front();
    if (allow_filter && first.exclude && first.ids.size() <= kInlineFilterIds &&
        std::all_of(filters.begin(), filters.end(), [&](const auto& f) { return f == first; })) {
        out.filter = first;
        return out;
    }
    for (std::size_t col = forced; col < filters.size(); ++col) {
        if (!filters[col].ids.empty()) set_mask(col, filter_mask(filters[col]));
    }
    return out;
}

text::OutputDecision publish_round(text::OutputSession& session, std::size_t& control_cursor,
                                   std::span<const TokenId> tokens, std::uint32_t remaining,
                                   FinishReason limit, text::PublishedOutput& published) {
    const auto control = session.pending_control_tokens();
    if (control.empty()) {
        const auto decision = session.preview_model(tokens, remaining, limit);
        published           = session.commit_preview();
        return decision;
    }
    const auto expected = control.subspan(control_cursor);
    if (tokens.empty() || tokens.size() > expected.size() ||
        !std::equal(tokens.begin(), tokens.end(), expected.begin())) {
        throw std::logic_error("unexpected forced thinking token");
    }
    text::OutputDecision decision{.accepted_tokens = static_cast<std::uint32_t>(tokens.size())};
    if (tokens.size() == expected.size()) {
        (void)session.preview_control(control,
                                      remaining + static_cast<std::uint32_t>(control_cursor));
        published      = session.commit_preview();
        control_cursor = 0;
    } else {
        control_cursor += tokens.size();
        decision.continuation = text::ContinuationAction::ApplyTargetControl;
    }
    return decision;
}

}  // namespace chonkengine::engine
