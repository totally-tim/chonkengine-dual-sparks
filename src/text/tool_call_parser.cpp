#include "text/tool_call_parser.h"

#include "text/json_depth.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace chonkengine::text {
namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view kToolCallsMarker = "[TOOL_CALLS]";
constexpr std::string_view kCallIdMarker    = "[CALL_ID]";
constexpr std::string_view kArgsMarker      = "[ARGS]";

std::size_t longest_marker_suffix_prefix(std::string_view text, std::string_view marker) noexcept {
    const std::size_t limit = std::min(text.size(), marker.size() - 1u);
    for (std::size_t len = limit; len > 0; --len) {
        if (text.substr(text.size() - len) == marker.substr(0, len)) return len;
    }
    return 0;
}

std::string_view trim_ascii_ws(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return sv;
}

bool is_declared_tool(const ToolCallOutputContract& contract, std::string_view name) noexcept {
    if (!contract.enforce_declared_names) return true;
    for (const auto& t : contract.tools) {
        if (t.name == name) return true;
    }
    return false;
}

// Scans a balanced JSON object/value starting at `pos` in `text`, returning the end offset (or npos).
std::size_t scan_json_object_end(std::string_view text, std::size_t pos) noexcept {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
    if (pos >= text.size() || text[pos] != '{') return std::string_view::npos;
    int depth     = 0;
    bool in_str   = false;
    bool escaped  = false;
    for (std::size_t i = pos; i < text.size(); ++i) {
        const char ch = text[i];
        if (in_str) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_str = false;
            }
            continue;
        }
        if (ch == '"') {
            in_str = true;
        } else if (ch == '{') {
            ++depth;
        } else if (ch == '}') {
            --depth;
            if (depth == 0) return i + 1u;
        }
    }
    return std::string_view::npos;
}

}  // namespace

std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const std::string> tool_jsons, bool enabled) {
    if (!enabled || tool_jsons.empty()) return nullptr;
    auto contract                   = std::make_shared<ToolCallOutputContract>();
    contract->enforce_declared_names = true;
    for (const std::string& raw : tool_jsons) {
        try {
            const Json j = Json::parse(raw);
            std::string name;
            if (j.is_object() && j.contains("function") && j["function"].is_object()) {
                name = j["function"].value("name", std::string{});
            } else if (j.is_object()) {
                name = j.value("name", std::string{});
            }
            if (!name.empty()) {
                contract->tools.push_back(ToolCallOutputContract::Tool{.name = std::move(name)});
            }
        } catch (...) {
            // Validation of tool JSON happens during request translation.
        }
    }
    return contract;
}

ParsedToolCallOutput parse_mistral_tool_call_output(const std::string& text,
                                                    std::size_t max_tool_name_length,
                                                    const ToolCallOutputContract& contract,
                                                    bool model_eos) {
    ParsedToolCallOutput out;
    const std::size_t first = text.find(kToolCallsMarker);
    if (first == std::string::npos) {
        out.content = text;
        return out;
    }

    out.diagnostics.marker_seen = true;
    std::string prefix          = text.substr(0, first);
    std::size_t pos             = first;
    std::vector<GeneratedToolCall> calls;

    const auto recover_partial_if_truncated = [&](ToolCallParseFallbackReason reason) -> bool {
        if (!model_eos && !calls.empty()) {
            out.is_tool_call_response             = true;
            out.content                           = std::move(prefix);
            out.diagnostics.structured_call_count = static_cast<std::uint32_t>(calls.size());
            out.diagnostics.fallback_reason       = reason;
            out.tool_calls                        = std::move(calls);
            return true;
        }
        return false;
    };

    while (pos < text.size()) {
        while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
        if (pos >= text.size()) break;

        if (!std::string_view(text).substr(pos).starts_with(kToolCallsMarker)) {
            // If non-EOS truncation cut inside the "[TOOL_CALLS]" marker prefix after valid calls,
            // salvage the completed calls.
            const std::string_view rem = std::string_view(text).substr(pos);
            if (!model_eos && !calls.empty() && kToolCallsMarker.starts_with(rem)) {
                (void)recover_partial_if_truncated(ToolCallParseFallbackReason::MalformedStructure);
                return out;
            }
            out.diagnostics.fallback_reason = ToolCallParseFallbackReason::TrailingContent;
            out.content                     = text;
            return out;
        }
        pos += kToolCallsMarker.size();

        const std::size_t args_pos = text.find(kArgsMarker, pos);
        if (args_pos == std::string::npos) {
            if (recover_partial_if_truncated(ToolCallParseFallbackReason::MalformedStructure)) {
                return out;
            }
            out.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
            out.content                     = text;
            return out;
        }

        // Extract tool name (strip optional [CALL_ID]... suffix between name and [ARGS]).
        std::string_view name_segment(text.data() + pos, args_pos - pos);
        if (const std::size_t cid_pos = name_segment.find(kCallIdMarker);
            cid_pos != std::string_view::npos) {
            name_segment = name_segment.substr(0, cid_pos);
        }
        const std::string_view name = trim_ascii_ws(name_segment);
        if (name.empty() || (max_tool_name_length > 0 && name.size() > max_tool_name_length)) {
            out.diagnostics.fallback_reason = ToolCallParseFallbackReason::InvalidToolName;
            out.content                     = text;
            return out;
        }
        if (!is_declared_tool(contract, name)) {
            out.diagnostics.fallback_reason = ToolCallParseFallbackReason::UndeclaredTool;
            out.content                     = text;
            return out;
        }

        pos = args_pos + kArgsMarker.size();
        const std::size_t obj_end = scan_json_object_end(text, pos);
        if (obj_end == std::string_view::npos) {
            if (recover_partial_if_truncated(ToolCallParseFallbackReason::MalformedStructure)) {
                return out;
            }
            out.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
            out.content                     = text;
            return out;
        }

        const std::string_view raw_json =
            trim_ascii_ws(std::string_view(text).substr(pos, obj_end - pos));
        try {
            if (json_exceeds_depth(raw_json)) throw std::invalid_argument("JSON nested too deeply");
            const Json parsed = Json::parse(raw_json);
            if (!parsed.is_object()) {
                out.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
                out.content                     = text;
                return out;
            }
            // Preserve the validated verbatim raw JSON slice emitted by the model so:
            //   1. Concatenated incremental SSE arguments deltas match outcome.tool_calls identically.
            //   2. Turn N+1 history echoes preserve exact spacing/floats/escapes for KV prefix cache.
            calls.push_back(GeneratedToolCall{
                .name           = std::string(name),
                .arguments_json = std::string(raw_json),
            });
        } catch (...) {
            out.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
            out.content                     = text;
            return out;
        }
        pos = obj_end;
    }

    if (calls.empty()) {
        out.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
        out.content                     = text;
        return out;
    }

    out.is_tool_call_response             = true;
    out.content                           = std::move(prefix);
    out.diagnostics.structured_call_count = static_cast<std::uint32_t>(calls.size());
    out.tool_calls                        = std::move(calls);
    return out;
}

ToolCallOutputDecoder::ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                                             std::size_t max_tool_name_length)
    : contract_(std::move(contract)), max_tool_name_length_(max_tool_name_length) {}

void ToolCallOutputDecoder::advance_stream_parser(std::size_t /*from_offset*/,
                                                  std::vector<ToolCallDelta>& deltas_out) {
    if (!contract_ || stream_state_ == StreamState::Aborted) return;

    while (scan_pos_ < tool_region_.size()) {
        if (stream_state_ == StreamState::BetweenCalls) {
            while (scan_pos_ < tool_region_.size() &&
                   std::isspace(static_cast<unsigned char>(tool_region_[scan_pos_]))) {
                ++scan_pos_;
            }
            if (scan_pos_ >= tool_region_.size()) return;
            const std::string_view rem = std::string_view(tool_region_).substr(scan_pos_);
            if (rem.starts_with(kToolCallsMarker)) {
                scan_pos_ += kToolCallsMarker.size();
                stream_state_ = StreamState::InHeader;
                continue;
            }
            if (kToolCallsMarker.starts_with(rem)) {
                return;  // wait for more bytes to complete [TOOL_CALLS]
            }
            stream_state_ = StreamState::Aborted;
            return;
        }

        if (stream_state_ == StreamState::InHeader) {
            const std::size_t args_pos = tool_region_.find(kArgsMarker, scan_pos_);
            if (args_pos == std::string::npos) {
                return;  // wait for [ARGS]
            }
            std::string_view name_segment(tool_region_.data() + scan_pos_, args_pos - scan_pos_);
            if (const std::size_t cid_pos = name_segment.find(kCallIdMarker);
                cid_pos != std::string_view::npos) {
                name_segment = name_segment.substr(0, cid_pos);
            }
            const std::string_view name = trim_ascii_ws(name_segment);
            if (name.empty() || (max_tool_name_length_ > 0 && name.size() > max_tool_name_length_) ||
                !is_declared_tool(*contract_, name)) {
                stream_state_ = StreamState::Aborted;
                return;
            }
            cur_call_name_           = std::string(name);
            cur_call_header_emitted_ = false;
            scan_pos_                = args_pos + kArgsMarker.size();
            stream_state_            = StreamState::AwaitObjectOpen;
            continue;
        }

        if (stream_state_ == StreamState::AwaitObjectOpen) {
            while (scan_pos_ < tool_region_.size() &&
                   std::isspace(static_cast<unsigned char>(tool_region_[scan_pos_]))) {
                ++scan_pos_;
            }
            if (scan_pos_ >= tool_region_.size()) return;
            if (tool_region_[scan_pos_] != '{') {
                stream_state_ = StreamState::Aborted;
                return;
            }
            cur_args_start_ = scan_pos_;
            cur_json_depth_ = 0;
            cur_in_string_  = false;
            cur_escaped_    = false;
            stream_state_   = StreamState::InArgsObject;
            continue;
        }

        if (stream_state_ == StreamState::InArgsObject) {
            const std::size_t chunk_start = scan_pos_;
            bool closed                   = false;
            while (scan_pos_ < tool_region_.size()) {
                const char ch = tool_region_[scan_pos_++];
                if (cur_in_string_) {
                    if (cur_escaped_) {
                        cur_escaped_ = false;
                    } else if (ch == '\\') {
                        cur_escaped_ = true;
                    } else if (ch == '"') {
                        cur_in_string_ = false;
                    }
                    continue;
                }
                if (ch == '"') {
                    cur_in_string_ = true;
                } else if (ch == '{') {
                    ++cur_json_depth_;
                } else if (ch == '}') {
                    --cur_json_depth_;
                    if (cur_json_depth_ == 0) {
                        closed = true;
                        break;
                    }
                }
            }
            if (scan_pos_ > chunk_start) {
                ToolCallDelta delta;
                delta.index = next_call_idx_;
                if (!cur_call_header_emitted_) {
                    delta.name               = cur_call_name_;
                    cur_call_header_emitted_ = true;
                }
                delta.arguments_delta = tool_region_.substr(chunk_start, scan_pos_ - chunk_start);
                deltas_out.push_back(std::move(delta));
            }
            if (closed) {
                ++next_call_idx_;
                cur_call_name_.clear();
                cur_call_header_emitted_ = false;
                stream_state_            = StreamState::BetweenCalls;
                continue;
            }
            return;  // consumed all newly arrived bytes
        }

        return;
    }
}

ToolCallOutputDecoder::FeedResult ToolCallOutputDecoder::feed_incremental(std::string_view text) {
    FeedResult out;
    if (finished_ || text.empty()) return out;
    if (!contract_) {
        out.content = std::string(text);
        return out;
    }

    if (saw_tool_marker_) {
        const std::size_t prev = tool_region_.size();
        tool_region_.append(text);
        advance_stream_parser(prev, out.tool_call_deltas);
        return out;
    }

    pending_text_.append(text);
    const std::size_t marker = pending_text_.find(kToolCallsMarker);
    if (marker != std::string::npos) {
        out.content      = pending_text_.substr(0, marker);
        tool_region_     = pending_text_.substr(marker);
        pending_text_.clear();
        saw_tool_marker_ = true;
        stream_state_    = StreamState::BetweenCalls;
        scan_pos_        = 0;
        advance_stream_parser(0, out.tool_call_deltas);
        return out;
    }

    const std::size_t hold = longest_marker_suffix_prefix(pending_text_, kToolCallsMarker);
    const std::size_t safe = pending_text_.size() - hold;
    if (safe == 0) return out;
    out.content = pending_text_.substr(0, safe);
    pending_text_.erase(0, safe);
    return out;
}

std::string ToolCallOutputDecoder::feed(std::string_view text) {
    return feed_incremental(text).content;
}

ToolCallOutputDecoder::Terminal ToolCallOutputDecoder::finish(bool model_eos) {
    if (finished_) return {};
    finished_ = true;

    if (!contract_) {
        Terminal t;
        t.content = std::move(pending_text_);
        pending_text_.clear();
        return t;
    }

    if (!saw_tool_marker_) {
        Terminal t;
        t.content = std::move(pending_text_);
        pending_text_.clear();
        return t;
    }

    auto parsed =
        parse_mistral_tool_call_output(tool_region_, max_tool_name_length_, *contract_, model_eos);
    tool_region_.clear();
    if (parsed.is_tool_call_response) {
        return Terminal{
            .content     = std::move(parsed.content),
            .tool_calls  = std::move(parsed.tool_calls),
            .diagnostics = parsed.diagnostics,
        };
    }
    return Terminal{
        .content     = std::move(parsed.content),
        .tool_calls  = {},
        .diagnostics = parsed.diagnostics,
    };
}

}  // namespace chonkengine::text
