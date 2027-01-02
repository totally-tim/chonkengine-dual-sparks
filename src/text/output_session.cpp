// Modified for chonkengine from cinference:src/models/qwen3_5/frontend/output_session.cpp @ 383e5db. See NOTICE.
#include "text/output_session.h"
#include "core/model_dims.h"
#include "text/chat_template.h"
#include "text/reasoning.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"
#include "text/unicode.h"
#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace chonkengine::text {
namespace {
constexpr std::string_view kToolCallsMarker = "[TOOL_CALLS]";
constexpr std::string_view kCallIdMarker    = "[CALL_ID]";
constexpr std::string_view kArgsMarker      = "[ARGS]";
constexpr std::string_view kUtf8Replacement = "\xef\xbf\xbd";

std::size_t channel_index(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? 0 : 1;
}

void append_delta(PublishedOutput& output, OutputChannel channel, std::string text) {
    if (text.empty()) { return; }
    if (!output.empty() && output.back().channel == channel) {
        output.back().text += text;
    } else {
        output.push_back(OutputDelta{.channel = channel, .text = std::move(text)});
    }
}

std::string consume_generated_utf8(std::string& pending) {
    std::string decoded;
    decoded.reserve(pending.size());
    std::size_t offset = 0;
    while (offset < pending.size()) {
        const auto lead    = static_cast<unsigned char>(pending[offset]);
        std::size_t length = 0;
        if (lead <= 0x7fU) {
            decoded.push_back(pending[offset]);
            ++offset;
            continue;
        } else if (lead >= 0xc2U && lead <= 0xdfU) {
            length = 2;
        } else if (lead >= 0xe0U && lead <= 0xefU) {
            length = 3;
        } else if (lead >= 0xf0U && lead <= 0xf4U) {
            length = 4;
        } else {
            decoded.append(kUtf8Replacement);
            ++offset;
            continue;
        }

        bool malformed = false;
        for (std::size_t index = 1; index < length; ++index) {
            if (offset + index >= pending.size()) {
                pending.erase(0, offset);
                return decoded;
            }
            const auto byte      = static_cast<unsigned char>(pending[offset + index]);
            unsigned int minimum = 0x80U;
            unsigned int maximum = 0xbfU;
            if (index == 1) {
                if (lead == 0xe0U) {
                    minimum = 0xa0U;
                } else if (lead == 0xedU) {
                    maximum = 0x9fU;
                } else if (lead == 0xf0U) {
                    minimum = 0x90U;
                } else if (lead == 0xf4U) {
                    maximum = 0x8fU;
                }
            }
            if (byte < minimum || byte > maximum) {
                // Replace one maximal subpart. The first byte that cannot continue this sequence
                // is deliberately left for the next iteration, so valid following text is kept.
                decoded.append(kUtf8Replacement);
                offset += index;
                malformed = true;
                break;
            }
        }
        if (malformed) { continue; }

        decoded.append(pending, offset, length);
        offset += length;
    }
    pending.clear();
    return decoded;
}

std::size_t longest_suffix_prefix(std::string_view text, std::string_view marker,
                                  bool allow_complete = false) {
    const std::size_t maximum = std::min(text.size(), marker.size());
    for (std::size_t size = maximum; size != 0; --size) {
        if (!allow_complete && size == marker.size()) { continue; }
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

struct DecoderState {
    std::string utf8_pending;
    std::string think_marker_pending;
    std::array<std::string, 2> stop_pending;
    bool awaiting_think_open       = false;
    bool in_reasoning              = false;
    bool strip_content_leading     = false;
    bool saw_tool_call             = false;
    bool terminal                  = false;
    bool model_eos                 = false;
    std::uint64_t decoded_bytes    = 0;
    std::uint32_t reasoning_tokens = 0;
    std::optional<std::uint32_t> matched_stop_order;
};

struct SemanticThinkingState {
    std::optional<std::uint32_t> budget;
    std::string close_pending;
    std::uint32_t model_thinking_tokens = 0;
    std::uint32_t injected_tokens       = 0;
    bool in_reasoning                   = false;
    bool control_pending                = false;
    bool applied                        = false;
};

void feed_semantic_thinking(SemanticThinkingState& state, std::string_view bytes) {
    if (!state.in_reasoning) return;
    if (bytes.empty()) {
        state.close_pending.clear();
        return;
    }
    state.close_pending.append(bytes);
    if (state.close_pending.find(kThinkClose) != std::string::npos) {
        state.close_pending.clear();
        state.in_reasoning    = false;
        state.control_pending = false;
        return;
    }
    const std::size_t hold = longest_suffix_prefix(state.close_pending, kThinkClose, true);
    state.close_pending.erase(0, state.close_pending.size() - hold);
}

struct StopMatch {
    bool found                      = false;
    std::uint32_t committed_tokens  = 0;
    std::uint64_t byte_cut          = 0;
    std::uint32_t declaration_order = 0;
    PublishedOutput output;
};

bool stop_match_precedes(std::uint32_t committed_tokens, std::uint64_t byte_cut,
                         std::uint32_t declaration_order, const StopMatch& current) noexcept {
    if (!current.found) { return true; }
    if (committed_tokens != current.committed_tokens) {
        return committed_tokens < current.committed_tokens;
    }
    if (byte_cut != current.byte_cut) { return byte_cut < current.byte_cut; }
    return declaration_order < current.declaration_order;
}

std::size_t stop_hold_size(std::string_view text, OutputChannel channel, const StopPolicy& policy) {
    std::size_t hold = 0;
    for (const StopString& stop : policy.strings) {
        if (stop.channel != channel) { continue; }
        hold = std::max(hold, longest_suffix_prefix(text, stop.text));
    }
    return hold;
}

void feed_channel(DecoderState& state, OutputChannel channel, std::string_view text,
                  const StopPolicy& policy, PublishedOutput& emitted,
                  std::uint32_t committed_tokens, StopMatch* best_match) {
    if (text.empty()) { return; }
    std::string combined          = state.stop_pending[channel_index(channel)];
    const std::size_t old_pending = combined.size();
    combined.append(text);
    const std::uint64_t combined_start = state.decoded_bytes - old_pending;

    if (best_match != nullptr) {
        for (std::size_t declaration = 0; declaration < policy.strings.size(); ++declaration) {
            const StopString& stop = policy.strings[declaration];
            if (stop.channel != channel) { continue; }
            const std::size_t found = combined.find(stop.text);
            if (found == std::string::npos) { continue; }
            const std::uint64_t byte_cut = combined_start + found;
            const auto order             = static_cast<std::uint32_t>(declaration);
            if (!stop_match_precedes(committed_tokens, byte_cut, order, *best_match)) { continue; }

            PublishedOutput candidate = emitted;
            append_delta(candidate, channel, combined.substr(0, found));
            if (stop.include_in_output) { append_delta(candidate, channel, stop.text); }
            *best_match = StopMatch{.found             = true,
                                    .committed_tokens  = committed_tokens,
                                    .byte_cut          = byte_cut,
                                    .declaration_order = order,
                                    .output            = std::move(candidate)};
        }
    }

    const std::size_t hold = stop_hold_size(combined, channel, policy);
    append_delta(emitted, channel, combined.substr(0, combined.size() - hold));
    state.stop_pending[channel_index(channel)] = combined.substr(combined.size() - hold);
    state.decoded_bytes += text.size();
}

void close_channel(DecoderState& state, OutputChannel channel, PublishedOutput& emitted) {
    std::string& pending = state.stop_pending[channel_index(channel)];
    append_delta(emitted, channel, std::move(pending));
    pending.clear();
}

void feed_content(DecoderState& state, std::string text, const StopPolicy& policy,
                  PublishedOutput& emitted, std::uint32_t committed_tokens, StopMatch* best_match) {
    if (state.strip_content_leading) {
        std::size_t begin = 0;
        while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
            ++begin;
        }
        text.erase(0, begin);
        if (!text.empty()) { state.strip_content_leading = false; }
    }
    feed_channel(state, OutputChannel::Content, text, policy, emitted, committed_tokens,
                 best_match);
}

void feed_decoded_text(DecoderState& state, std::string_view text, const StopPolicy& policy,
                       PublishedOutput& emitted, std::uint32_t committed_tokens,
                       StopMatch* best_match) {
    if (!state.in_reasoning) {
        feed_content(state, std::string(text), policy, emitted, committed_tokens, best_match);
        return;
    }

    state.think_marker_pending.append(text);
    const std::size_t marker = state.think_marker_pending.find(kThinkClose);
    if (marker != std::string::npos) {
        feed_channel(state, OutputChannel::Reasoning,
                     std::string_view(state.think_marker_pending).substr(0, marker), policy,
                     emitted, committed_tokens, best_match);
        close_channel(state, OutputChannel::Reasoning, emitted);
        std::string content = state.think_marker_pending.substr(marker + kThinkClose.size());
        state.think_marker_pending.clear();
        state.in_reasoning          = false;
        state.strip_content_leading = true;
        feed_content(state, std::move(content), policy, emitted, committed_tokens, best_match);
        return;
    }

    const std::size_t hold = longest_suffix_prefix(state.think_marker_pending, kThinkClose, true);
    const std::size_t safe = state.think_marker_pending.size() - hold;
    feed_channel(state, OutputChannel::Reasoning,
                 std::string_view(state.think_marker_pending).substr(0, safe), policy, emitted,
                 committed_tokens, best_match);
    state.think_marker_pending.erase(0, safe);
}

void feed_token_bytes(DecoderState& state, std::string_view bytes, const StopPolicy& policy,
                      PublishedOutput& emitted, std::uint32_t committed_tokens,
                      StopMatch* best_match) {
    if (state.in_reasoning && bytes.empty()) {
        feed_channel(state, OutputChannel::Reasoning, state.think_marker_pending, policy,
                     emitted, committed_tokens, best_match);
        state.think_marker_pending.clear();
        return;
    }
    state.utf8_pending.append(bytes);
    const std::string text = consume_generated_utf8(state.utf8_pending);
    feed_decoded_text(state, text, policy, emitted, committed_tokens, best_match);
}

void terminalize(DecoderState& state, const StopPolicy& policy, PublishedOutput& emitted,
                 std::uint32_t committed_tokens) {
    if (!state.utf8_pending.empty()) {
        // A token budget can end between byte-level tokens of one code point.
        // Publish the standard replacement character rather than an invalid
        // UTF-8 suffix; the logical token prefix remains exact.
        state.utf8_pending.clear();
        feed_decoded_text(state, kUtf8Replacement, policy, emitted, committed_tokens, nullptr);
    }
    if (state.in_reasoning) {
        feed_channel(state, OutputChannel::Reasoning, state.think_marker_pending, policy, emitted,
                     committed_tokens, nullptr);
        state.think_marker_pending.clear();
        close_channel(state, OutputChannel::Reasoning, emitted);
    } else {
        close_channel(state, OutputChannel::Content, emitted);
    }
    state.stop_pending = {};
    state.terminal     = true;
}

DecoderState terminal_state(DecoderState state) {
    state.utf8_pending.clear();
    state.think_marker_pending.clear();
    state.stop_pending = {};
    state.terminal     = true;
    return state;
}

} // namespace

class OutputSession::Impl {
public:
    static std::shared_ptr<const ToolCallOutputContract>
    filter_tool_contract(std::shared_ptr<const ToolCallOutputContract> base,
                         const OutputOptions& output) {
        if (!base) return nullptr;
        if (output.forced_tool_name.empty() && output.allowed_tool_names.empty()) {
            return base;
        }
        auto filtered                    = std::make_shared<ToolCallOutputContract>();
        filtered->enforce_declared_names = base->enforce_declared_names;
        for (const auto& tool : base->tools) {
            if (!output.forced_tool_name.empty() && tool.name != output.forced_tool_name) {
                continue;
            }
            if (!output.allowed_tool_names.empty() &&
                std::find(output.allowed_tool_names.begin(), output.allowed_tool_names.end(),
                          tool.name) == output.allowed_tool_names.end()) {
                continue;
            }
            filtered->tools.push_back(tool);
        }
        return filtered;
    }

    Impl(std::shared_ptr<const Tokenizer> tokenizer_, StopPolicy policy_, OutputOptions output,
         bool starts_in_reasoning, ThinkingControlOptions thinking,
         std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens_,
         std::shared_ptr<const ToolCallOutputContract> tool_call_output_)
        : tokenizer(std::move(tokenizer_)), policy(std::move(policy_)),
          thinking_control_tokens(std::move(thinking_control_tokens_)),
          preserve_special(preserve_specials(output)),
          require_tool_call(output.require_tool_call),
          split_reasoning(!output.raw),
          parse_tools(!output.raw && output.parse_tool_calls && tool_call_output_ != nullptr),
          disallow_thinking(!output.raw && output.disallow_thinking),
          disallow_tool_calls(!output.raw && output.disallow_tool_calls),
          allow_parallel_tool_calls(output.allow_parallel_tool_calls),
          effective_contract(parse_tools ? filter_tool_contract(std::move(tool_call_output_), output)
                                         : nullptr),
          tool_call_output(effective_contract, output.tool_name_max_length) {
        if (thinking.budget && *thinking.budget == 0) {
            throw std::invalid_argument("thinking budget must be positive");
        }
        const auto build_headers = [&](const ToolCallOutputContract& contract) {
            std::vector<std::vector<TokenId>> hdrs;
            for (const auto& tool : contract.tools) {
                std::vector<TokenId> hdr;
                hdr.push_back(dims::kTokToolCalls);
                const auto name_ids =
                    tokenizer->encode(tool.name, EncodeOptions{.parse_added_tokens = false});
                hdr.insert(hdr.end(), name_ids.begin(), name_ids.end());
                hdr.push_back(dims::kTokArgs);
                hdrs.push_back(std::move(hdr));
            }
            return hdrs;
        };
        if (output.require_tool_call) {
            if (!parse_tools || !effective_contract || effective_contract->tools.empty()) {
                throw std::invalid_argument(
                    output.forced_tool_name.empty()
                        ? "required tool choice needs declared tools"
                        : "forced tool name was not declared in tools");
            }
            tool_headers = build_headers(*effective_contract);
        }
        if (parse_tools && effective_contract && !disallow_tool_calls) {
            if (effective_contract->tools.empty()) {
                if (!output.allowed_tool_names.empty()) {
                    disallow_tool_calls = true;
                }
            } else {
                // Constrain any [TOOL_CALLS] token in auto mode to a declared tool header
                // (<name>[ARGS]), preventing hallucinated tool names and raw [TOOL_CALLS] prose
                // leakage (e.g. under disallow_thinking / reasoning_effort="none"). Zero overhead
                // during normal text generation because verify_filters only activates on kTokToolCalls.
                allowed_auto_headers = build_headers(*effective_contract);
            }
        }
        state.in_reasoning        = starts_in_reasoning && !output.raw;
        state.awaiting_think_open = !starts_in_reasoning && !output.raw;
        semantic.budget           = thinking.budget;
        semantic.in_reasoning     = starts_in_reasoning && thinking.budget.has_value();
    }

    std::shared_ptr<const Tokenizer> tokenizer;
    StopPolicy policy;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    bool preserve_special          = false;
    bool require_tool_call         = false;
    bool split_reasoning           = false;
    bool parse_tools               = false;
    bool disallow_thinking         = false;
    bool disallow_tool_calls       = false;
    bool allow_parallel_tool_calls = true;
    std::shared_ptr<const ToolCallOutputContract> effective_contract;
    std::vector<std::vector<TokenId>> tool_headers;
    std::size_t header_position = 0;
    std::vector<TokenId> preview_header_tokens;
    // Allowed tool headers for auto-mode `allowed_tools` (constrained once [TOOL_CALLS] begins).
    std::vector<std::vector<TokenId>> allowed_auto_headers;
    std::vector<std::vector<TokenId>> active_auto_headers;
    std::size_t auto_header_position = 0;
    std::vector<std::vector<TokenId>> preview_active_auto_headers;
    std::size_t preview_auto_header_position = 0;

    std::string_view visible_bytes(const DecodedTokenView& token, bool reasoning) const {
        if (reasoning) return reasoning_bytes(token, preserve_special);
        if (preserve_special || !token.special ||
            (parse_tools && (token.bytes == kToolCallsMarker || token.bytes == kArgsMarker ||
                             token.bytes == kCallIdMarker))) {
            return token.bytes;
        }
        return {};
    }

    DecoderState state;
    DecoderState preview_state;
    SemanticThinkingState semantic;
    SemanticThinkingState preview_semantic;
    PublishedOutput preview_output;
    ToolCallOutputDecoder tool_call_output;
    std::uint32_t committed_streamed_tool_calls = 0;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    bool preview_ready = false;
};

PublishedOutput::PublishedOutput(PublishedOutput&& other) noexcept
    : values_(std::move(other.values_)), size_(std::exchange(other.size_, 0)) {}

PublishedOutput& PublishedOutput::operator=(PublishedOutput&& other) noexcept {
    if (this != &other) {
        values_ = std::move(other.values_);
        size_   = std::exchange(other.size_, 0);
    }
    return *this;
}

void PublishedOutput::clear() noexcept {
    for (std::size_t index = 0; index < size_; ++index) { values_[index] = {}; }
    size_ = 0;
}

void PublishedOutput::push_back(OutputDelta value) {
    if (size_ == values_.size()) {
        throw std::logic_error("output decoder produced more than two channel transitions");
    }
    values_[size_++] = std::move(value);
}

OutputSession::OutputSession() noexcept                           = default;
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

OutputSession::OutputSession(
    std::shared_ptr<const Tokenizer> tokenizer, StopPolicy policy, OutputOptions output,
    bool starts_in_reasoning, ThinkingControlOptions thinking,
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens,
    std::shared_ptr<const ToolCallOutputContract> tool_call_output)
    : impl_(std::make_unique<Impl>(
          std::move(tokenizer), std::move(policy), output, starts_in_reasoning, thinking,
          std::move(thinking_control_tokens), std::move(tool_call_output))) {}

std::vector<TokenFilter> OutputSession::verify_filters(std::span<const TokenId> drafts) const {
    std::vector<TokenFilter> filters;
    if (!impl_) return filters;

    const bool has_tool_call_draft =
        !drafts.empty() &&
        std::find(drafts.begin(), drafts.end(), dims::kTokToolCalls) != drafts.end();
    const bool may_constrain =
        !impl_->tool_headers.empty() || !impl_->active_auto_headers.empty() ||
        (impl_->disallow_thinking && impl_->state.awaiting_think_open) ||
        impl_->disallow_tool_calls ||
        (!impl_->allow_parallel_tool_calls && (impl_->state.saw_tool_call || has_tool_call_draft)) ||
        (!impl_->allowed_auto_headers.empty() && has_tool_call_draft);
    if (!may_constrain) return filters;

    auto scratch      = impl_->state;
    PublishedOutput ignored;
    auto headers      = impl_->tool_headers;
    auto pos          = impl_->header_position;
    auto auto_headers = impl_->active_auto_headers;
    auto auto_pos     = impl_->auto_header_position;
    bool any_active   = false;

    while (true) {
        TokenFilter filter;
        if (scratch.in_reasoning) {
            if (!headers.empty()) {
                filter = {impl_->policy.token_ids, true};
            }
        } else if (!headers.empty()) {
            for (const auto& header : headers) filter.ids.push_back(header.at(pos));
            if (scratch.awaiting_think_open && !impl_->disallow_thinking) {
                filter.ids.push_back(dims::kTokBeginThink);
            }
            std::sort(filter.ids.begin(), filter.ids.end());
            filter.ids.erase(std::unique(filter.ids.begin(), filter.ids.end()), filter.ids.end());
        } else if (!auto_headers.empty()) {
            for (const auto& header : auto_headers) filter.ids.push_back(header.at(auto_pos));
            std::sort(filter.ids.begin(), filter.ids.end());
            filter.ids.erase(std::unique(filter.ids.begin(), filter.ids.end()), filter.ids.end());
        } else {
            std::vector<TokenId> banned;
            if (scratch.awaiting_think_open && impl_->disallow_thinking) {
                banned.push_back(dims::kTokBeginThink);
            }
            if (impl_->disallow_tool_calls ||
                (!impl_->allow_parallel_tool_calls && scratch.saw_tool_call)) {
                banned.push_back(dims::kTokToolCalls);
            }
            if (!banned.empty()) {
                std::sort(banned.begin(), banned.end());
                banned.erase(std::unique(banned.begin(), banned.end()), banned.end());
                filter = {std::move(banned), true};
            }
        }
        if (!filter.ids.empty()) any_active = true;
        const auto col = filters.size();
        filters.push_back(std::move(filter));
        if (col == drafts.size() || !filters.back().allows(drafts[col])) {
            if (!any_active) filters.clear();
            return filters;
        }

        const TokenId token = drafts[col];
        const auto decoded  = impl_->tokenizer->decoded_token(token);
        if (scratch.awaiting_think_open) {
            scratch.awaiting_think_open = false;
            if (!impl_->disallow_thinking &&
                (token == dims::kTokBeginThink || decoded.bytes == kThinkOpen)) {
                scratch.in_reasoning = true;
                continue;
            }
        }
        if (scratch.in_reasoning) {
            feed_token_bytes(scratch, impl_->visible_bytes(decoded, true), {}, ignored,
                             static_cast<std::uint32_t>(col + 1), nullptr);
        } else {
            if (token == dims::kTokToolCalls) {
                scratch.saw_tool_call = true;
            }
            if (!headers.empty()) {
                std::erase_if(headers, [&](const auto& header) { return header.at(pos) != token; });
                // A header ends with [ARGS], so none is a prefix of another.
                if (!headers.empty() && headers.front().size() == ++pos) headers.clear();
            }
            // Advance allowed_tools headers in lockstep with preview_model(), which tracks them
            // independently of required headers. A named tool_choice sets both, and a stale
            // auto-header position would otherwise re-force the header after it completes.
            if (!auto_headers.empty()) {
                const std::size_t ap = auto_pos++;
                std::erase_if(auto_headers,
                              [&](const auto& header) { return ap >= header.size() || header[ap] != token; });
                if (!auto_headers.empty() && auto_headers.front().size() == auto_pos) {
                    auto_headers.clear();
                    auto_pos = 0;
                }
            } else if (token == dims::kTokToolCalls && !impl_->allowed_auto_headers.empty()) {
                auto_headers = impl_->allowed_auto_headers;
                auto_pos     = 1;
                if (auto_headers.front().size() <= auto_pos) {
                    auto_headers.clear();
                    auto_pos = 0;
                }
            }
        }
    }
}

TokenFilter OutputSession::next_token_filter() const {
    auto filters = verify_filters({});
    return filters.empty() ? TokenFilter{} : std::move(filters.front());
}

bool OutputSession::has_constraints() const noexcept {
    if (!impl_) return false;
    return impl_->require_tool_call || !impl_->tool_headers.empty() ||
           !impl_->allowed_auto_headers.empty() || !impl_->active_auto_headers.empty() ||
           impl_->disallow_thinking || impl_->disallow_tool_calls ||
           !impl_->allow_parallel_tool_calls || impl_->semantic.budget.has_value();
}

OutputDecision OutputSession::preview_model(std::span<const TokenId> tokens,
                                                     std::uint32_t total_budget_remaining,
                                                     FinishReason limit_reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (impl_->semantic.control_pending) {
        throw std::logic_error("model output cannot advance while thinking control is pending");
    }
    if (tokens.empty()) {
        throw std::invalid_argument("cannot preview an empty generated-token round");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (limit_reason != FinishReason::OutputLimit &&
        limit_reason != FinishReason::ContextCapacity) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }

    impl_->preview_header_tokens.clear();
    impl_->preview_active_auto_headers  = impl_->active_auto_headers;
    impl_->preview_auto_header_position = impl_->auto_header_position;
    impl_->preview_state                = impl_->state;
    impl_->preview_semantic             = impl_->semantic;
    impl_->preview_output.clear();

    const auto complete = [&](std::uint32_t count, FinishReason reason,
                              ContinuationAction continuation = ContinuationAction::Decode) {
        if (reason != FinishReason::None) { impl_->preview_semantic.control_pending = false; }
        impl_->preview_ready = true;
        return OutputDecision{
            .accepted_tokens = count,
            .finish_reason   = reason,
            .continuation    = continuation,
        };
    };

    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const std::uint32_t count      = static_cast<std::uint32_t>(index + 1);
        const TokenId token            = tokens[index];
        const DecodedTokenView decoded = impl_->tokenizer->decoded_token(token);

        if (impl_->preview_state.awaiting_think_open) {
            impl_->preview_state.awaiting_think_open = false;
            if (!impl_->disallow_thinking &&
                (token == dims::kTokBeginThink || decoded.bytes == kThinkOpen)) {
                impl_->preview_state.in_reasoning = true;
                ++impl_->preview_state.reasoning_tokens;
                if (impl_->preview_semantic.budget.has_value()) {
                    impl_->preview_semantic.in_reasoning = true;
                }
                continue;
            }
        }

        // Belt-and-suspenders guard for parallel_tool_calls=false: if a second [TOOL_CALLS]
        // ever appeared within the same speculative round as the first [TOOL_CALLS], terminate
        // cleanly right before it without slicing post-commit.
        if (!impl_->allow_parallel_tool_calls && !impl_->preview_state.in_reasoning &&
            token == dims::kTokToolCalls) {
            if (!impl_->preview_state.saw_tool_call) {
                impl_->preview_state.saw_tool_call = true;
            } else {
                impl_->preview_state.model_eos = true;
                terminalize(impl_->preview_state, impl_->policy, impl_->preview_output,
                            static_cast<std::uint32_t>(index));
                return complete(static_cast<std::uint32_t>(index), FinishReason::StopToken);
            }
        } else if (!impl_->preview_state.in_reasoning && token == dims::kTokToolCalls) {
            impl_->preview_state.saw_tool_call = true;
        }

        if (!impl_->preview_state.in_reasoning) {
            if (!impl_->preview_active_auto_headers.empty()) {
                const std::size_t ap = impl_->preview_auto_header_position++;
                std::erase_if(impl_->preview_active_auto_headers,
                              [&](const auto& h) { return ap >= h.size() || h[ap] != token; });
                if (!impl_->preview_active_auto_headers.empty() &&
                    impl_->preview_active_auto_headers.front().size() ==
                        impl_->preview_auto_header_position) {
                    impl_->preview_active_auto_headers.clear();
                    impl_->preview_auto_header_position = 0;
                }
            } else if (token == dims::kTokToolCalls && !impl_->allowed_auto_headers.empty()) {
                impl_->preview_active_auto_headers  = impl_->allowed_auto_headers;
                impl_->preview_auto_header_position = 1;
                if (impl_->preview_active_auto_headers.front().size() <= 1) {
                    impl_->preview_active_auto_headers.clear();
                    impl_->preview_auto_header_position = 0;
                }
            }
        }

        if (impl_->preview_state.in_reasoning) { ++impl_->preview_state.reasoning_tokens; }
        if (impl_->preview_semantic.in_reasoning) {
            ++impl_->preview_semantic.model_thinking_tokens;
            if (impl_->preview_semantic.budget &&
                impl_->preview_semantic.model_thinking_tokens > *impl_->preview_semantic.budget) {
                throw std::logic_error("model output exceeded the licensed thinking budget");
            }
            feed_semantic_thinking(impl_->preview_semantic, impl_->visible_bytes(decoded, true));
        }

        const bool stop_token =
            std::find(impl_->policy.token_ids.begin(), impl_->policy.token_ids.end(), token) !=
            impl_->policy.token_ids.end();
        DecoderState before_state;
        PublishedOutput before_output;
        if (stop_token && !impl_->policy.publish_stop_token) {
            before_state  = impl_->preview_state;
            before_output = impl_->preview_output;
        }

        StopMatch match;
        if (!impl_->tool_headers.empty() && !impl_->preview_state.in_reasoning) {
            impl_->preview_header_tokens.push_back(token);
        }
        const auto bytes = impl_->visible_bytes(decoded, impl_->preview_state.in_reasoning);
        feed_token_bytes(impl_->preview_state, bytes, impl_->policy, impl_->preview_output, count,
                         &match);

        if (match.found) {
            impl_->preview_state = terminal_state(std::move(impl_->preview_state));
            impl_->preview_state.matched_stop_order = match.declaration_order;
            impl_->preview_output                   = std::move(match.output);
            return complete(match.committed_tokens, FinishReason::StopString);
        }

        if (stop_token) {
            if (!impl_->policy.publish_stop_token) {
                impl_->preview_state  = std::move(before_state);
                impl_->preview_output = std::move(before_output);
                const auto& eos = impl_->tokenizer->default_stop_token_ids();
                impl_->preview_state.model_eos = impl_->policy.include_model_defaults &&
                    std::find(eos.begin(), eos.end(), token) != eos.end();
            }
            terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, count);
            return complete(count, FinishReason::StopToken);
        }
    }

    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == total_budget_remaining) {
        terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, count);
        return complete(count, limit_reason);
    }
    if (impl_->preview_semantic.in_reasoning && impl_->preview_semantic.budget &&
        impl_->preview_semantic.model_thinking_tokens == *impl_->preview_semantic.budget) {
        impl_->preview_semantic.control_pending = true;
        return complete(count, FinishReason::None, ContinuationAction::ApplyTargetControl);
    }
    return complete(count, FinishReason::None);
}

std::uint32_t
OutputSession::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    if (impl_ == nullptr || !impl_->semantic.budget || impl_->semantic.applied) {
        return total_budget_remaining;
    }
    if (!impl_->semantic.in_reasoning) {
        // Mistral 5 enters reasoning dynamically when token 0 is [THINK]. Cap round-0 width to
        // (budget + 1) so a single speculative round cannot verify [THINK] + (>budget) thinking
        // tokens and overshoot the licensed thinking budget.
        if (impl_->state.awaiting_think_open && !impl_->disallow_thinking) {
            const std::uint64_t cap = static_cast<std::uint64_t>(*impl_->semantic.budget) + 1ULL;
            return static_cast<std::uint32_t>(
                std::min<std::uint64_t>(total_budget_remaining, cap));
        }
        return total_budget_remaining;
    }
    if (impl_->semantic.control_pending ||
        impl_->semantic.model_thinking_tokens >= *impl_->semantic.budget) {
        return 0;
    }
    return std::min(total_budget_remaining,
                    *impl_->semantic.budget - impl_->semantic.model_thinking_tokens);
}

std::span<const TokenId> OutputSession::pending_control_tokens() const noexcept {
    if (impl_ == nullptr || !impl_->semantic.control_pending || !impl_->thinking_control_tokens) {
        return {};
    }
    return *impl_->thinking_control_tokens;
}

OutputDecision OutputSession::preview_control(std::span<const TokenId> tokens,
                                                       std::uint32_t total_budget_remaining) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    const std::span<const TokenId> expected = pending_control_tokens();
    if (expected.empty() || tokens.size() != expected.size() ||
        !std::equal(tokens.begin(), tokens.end(), expected.begin())) {
        throw std::invalid_argument("thinking control preview requires the exact pending span");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("thinking control span exceeds the remaining output budget");
    }

    impl_->preview_active_auto_headers  = impl_->active_auto_headers;
    impl_->preview_auto_header_position = impl_->auto_header_position;
    impl_->preview_state                = impl_->state;
    impl_->preview_semantic             = impl_->semantic;
    impl_->preview_output.clear();
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const TokenId token                = tokens[index];
        const DecodedTokenView decoded = impl_->tokenizer->decoded_token(token);
        if (impl_->preview_state.in_reasoning) { ++impl_->preview_state.reasoning_tokens; }
        feed_semantic_thinking(impl_->preview_semantic, impl_->visible_bytes(decoded, true));
        const auto presentation_bytes = impl_->visible_bytes(decoded, impl_->preview_state.in_reasoning);
        feed_token_bytes(impl_->preview_state, presentation_bytes, impl_->policy,
                         impl_->preview_output, static_cast<std::uint32_t>(index + 1), nullptr);
    }
    if (impl_->preview_semantic.in_reasoning) {
        throw std::logic_error("canonical thinking control did not close the thinking phase");
    }
    if (impl_->split_reasoning && impl_->preview_state.in_reasoning) {
        throw std::logic_error("canonical thinking control did not close the reasoning channel");
    }
    impl_->preview_semantic.control_pending = false;
    impl_->preview_semantic.applied         = true;
    impl_->preview_semantic.injected_tokens = static_cast<std::uint32_t>(tokens.size());
    impl_->preview_ready                    = true;
    return OutputDecision{.accepted_tokens = static_cast<std::uint32_t>(tokens.size())};
}

void OutputSession::validate_generation_capacity(std::uint32_t effective_output_tokens) const {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (!impl_->semantic.budget) { return; }
    const bool can_enter_reasoning =
        impl_->semantic.in_reasoning ||
        (impl_->state.awaiting_think_open && !impl_->disallow_thinking);
    if (!can_enter_reasoning) { return; }
    const std::uint64_t think_open_overhead =
        (!impl_->semantic.in_reasoning && impl_->state.awaiting_think_open) ? 1ULL : 0ULL;
    const std::uint64_t threshold =
        static_cast<std::uint64_t>(*impl_->semantic.budget) + think_open_overhead;
    if (effective_output_tokens <= threshold) { return; }
    const std::uint64_t remaining =
        static_cast<std::uint64_t>(effective_output_tokens) - threshold;
    const std::uint64_t required =
        static_cast<std::uint64_t>(impl_->thinking_control_tokens->size()) + 1ULL;
    if (remaining < required) {
        throw std::invalid_argument(
            "effective output capacity after the thinking budget must fit the complete control "
            "suffix and one post-close model token");
    }
}

OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString ||
        reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    impl_->preview_active_auto_headers  = impl_->active_auto_headers;
    impl_->preview_auto_header_position = impl_->auto_header_position;
    impl_->preview_state                = impl_->state;
    impl_->preview_semantic             = impl_->semantic;
    impl_->preview_semantic.control_pending = false;
    impl_->preview_output.clear();
    terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, 0);
    impl_->preview_ready = true;
    return OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() {
    if (impl_ == nullptr || !impl_->preview_ready) { std::terminate(); }
    for (const auto token : impl_->preview_header_tokens) {
        if (impl_->tool_headers.empty()) break;
        const auto pos = impl_->header_position++;
        std::erase_if(impl_->tool_headers, [=](const auto& header) { return header.at(pos) != token; });
        if (impl_->tool_headers.empty()) throw std::logic_error("sample violated required tool header");
        if (impl_->tool_headers.front().size() == impl_->header_position) impl_->tool_headers.clear();
    }
    impl_->preview_header_tokens.clear();
    using std::swap;
    swap(impl_->state, impl_->preview_state);
    swap(impl_->semantic, impl_->preview_semantic);
    swap(impl_->active_auto_headers, impl_->preview_active_auto_headers);
    swap(impl_->auto_header_position, impl_->preview_auto_header_position);
    PublishedOutput output = std::move(impl_->preview_output);
    impl_->preview_output.clear();
    impl_->preview_ready = false;

    const std::uint32_t prev_streamed_calls = impl_->committed_streamed_tool_calls;
    std::uint32_t max_seen_calls            = prev_streamed_calls;
    for (OutputDelta& delta : output) {
        if (delta.channel == OutputChannel::Content) {
            auto res   = impl_->tool_call_output.feed_incremental(delta.text);
            delta.text = std::move(res.content);
            if (!res.tool_call_deltas.empty()) {
                for (const ToolCallDelta& tc : res.tool_call_deltas) {
                    max_seen_calls = std::max(max_seen_calls, tc.index + 1u);
                }
                delta.tool_call_deltas.insert(
                    delta.tool_call_deltas.end(),
                    std::make_move_iterator(res.tool_call_deltas.begin()),
                    std::make_move_iterator(res.tool_call_deltas.end()));
            }
        }
    }
    if (impl_->state.terminal) {
        auto terminal          = impl_->tool_call_output.finish(impl_->state.model_eos);
        impl_->tool_calls      = std::move(terminal.tool_calls);
        impl_->tool_call_parse = terminal.diagnostics;
        // On a terminal round, drop any tool-call deltas for calls that had not begun streaming
        // in an earlier round and failed final validation (e.g. a single-round truncated call or
        // a trailing parallel call that both opened and truncated on the final round).
        const auto valid_count = static_cast<std::uint32_t>(impl_->tool_calls.size());
        for (OutputDelta& delta : output) {
            if (delta.channel == OutputChannel::Content && !delta.tool_call_deltas.empty()) {
                std::erase_if(delta.tool_call_deltas, [&](const ToolCallDelta& tc) {
                    return tc.index >= prev_streamed_calls && tc.index >= valid_count;
                });
            }
        }
        if (!terminal.content.empty() && !impl_->require_tool_call) {
            OutputDelta* content = nullptr;
            for (OutputDelta& delta : output) {
                if (delta.channel == OutputChannel::Content) { content = &delta; }
            }
            if (content != nullptr) {
                content->text += terminal.content;
            } else {
                output.push_back(OutputDelta{.channel = OutputChannel::Content,
                                             .text    = std::move(terminal.content)});
            }
        }
    }
    impl_->committed_streamed_tool_calls = max_seen_calls;
    return output;
}

std::vector<GeneratedToolCall> OutputSession::take_tool_calls() noexcept {
    return impl_ != nullptr ? std::move(impl_->tool_calls) : std::vector<GeneratedToolCall>{};
}

ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const noexcept {
    return impl_ != nullptr ? impl_->tool_call_parse : ToolCallParseDiagnostics{};
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->state.reasoning_tokens : 0;
}

ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return ThinkingBudgetStats{
        .configured_budget     = impl_->semantic.budget,
        .model_thinking_tokens = impl_->semantic.model_thinking_tokens,
        .injected_tokens       = impl_->semantic.injected_tokens,
        .applied               = impl_->semantic.applied,
    };
}

std::optional<std::string> OutputSession::matched_stop_string() const {
    if (impl_ == nullptr || !impl_->state.matched_stop_order) { return std::nullopt; }
    const std::size_t index = *impl_->state.matched_stop_order;
    if (index >= impl_->policy.strings.size()) {
        throw std::logic_error("matched stop declaration is outside the stop policy");
    }
    return impl_->policy.strings[index].text;
}

} // namespace chonkengine::text
