#include "text/chat_template.h"

#include "core/model_dims.h"
#include "text/json_depth.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace chonkengine::text {
namespace {

using OrderedJson = nlohmann::ordered_json;

// Exact Python json.dumps(obj, ensure_ascii=False) serializer:
//   - preserves object key insertion order
//   - uses ", " and ": " separators
//   - escapes only control chars, '"', '\\' (keeps UTF-8 characters unescaped)
void write_python_json(const OrderedJson& val, std::string& out) {
    if (val.is_null()) {
        out.append("null");
    } else if (val.is_boolean()) {
        out.append(val.get<bool>() ? "true" : "false");
    } else if (val.is_number_integer()) {
        out.append(std::to_string(val.get<std::int64_t>()));
    } else if (val.is_number_unsigned()) {
        out.append(std::to_string(val.get<std::uint64_t>()));
    } else if (val.is_number_float()) {
        out.append(val.dump());
    } else if (val.is_string()) {
        out.append(val.dump(-1, ' ', /*ensure_ascii=*/false));
    } else if (val.is_array()) {
        out.push_back('[');
        for (std::size_t i = 0; i < val.size(); ++i) {
            if (i > 0) out.append(", ");
            write_python_json(val[i], out);
        }
        out.push_back(']');
    } else if (val.is_object()) {
        out.push_back('{');
        bool first = true;
        for (auto it = val.begin(); it != val.end(); ++it) {
            if (!first) out.append(", ");
            first = false;
            out.append(OrderedJson(it.key()).dump(-1, ' ', /*ensure_ascii=*/false));
            out.append(": ");
            write_python_json(it.value(), out);
        }
        out.push_back('}');
    }
}

std::string serialize_python_json(const OrderedJson& val) {
    std::string out;
    write_python_json(val, out);
    return out;
}

void append_text_tokens(const Tokenizer& tokenizer, std::string_view text,
                        std::vector<TokenId>& out) {
    if (text.empty()) return;
    tokenizer.encode_into(text, out, EncodeOptions{.parse_added_tokens = false});
}

void encode_available_tools(const Tokenizer& tokenizer, std::span<const std::string> tool_jsons,
                            std::vector<TokenId>& out) {
    if (tool_jsons.empty()) return;
    OrderedJson arr = OrderedJson::array();
    for (const std::string& raw : tool_jsons) {
        OrderedJson parsed;
        try {
            parsed = OrderedJson::parse(raw);
        } catch (const nlohmann::json::exception& e) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               std::string("invalid tool JSON: ") + e.what());
        }
        arr.push_back(std::move(parsed));
    }
    out.push_back(dims::kTokBeginTools);
    append_text_tokens(tokenizer, serialize_python_json(arr), out);
    out.push_back(dims::kTokEndTools);
}

void encode_model_settings(const Tokenizer& tokenizer, const std::string& effort,
                           const ResponseFormat& response_format, std::vector<TokenId>& out) {
    // Top-level keys sorted alphabetically (matching InstructTokenizerV15._encode_settings):
    //   "json_schema" (optional) comes before "reasoning_effort".
    OrderedJson settings = OrderedJson::object();
    if (response_format.type == ResponseFormatType::JsonObject) {
        // Align [MODEL_SETTINGS] with CompiledSchema::from_json_object() and OpenAI json_object
        // semantics (root must be a JSON object, not an array).
        settings["json_schema"] = OrderedJson{{"type", "object"}};
    } else if (response_format.type == ResponseFormatType::JsonSchema) {
        OrderedJson schema;
        try {
            schema = OrderedJson::parse(response_format.schema_json);
        } catch (const nlohmann::json::exception& e) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               std::string("invalid response_format json_schema: ") + e.what());
        }
        settings["json_schema"] = std::move(schema);
    }
    settings["reasoning_effort"] = effort;

    out.push_back(dims::kTokBeginModelSettings);
    append_text_tokens(tokenizer, serialize_python_json(settings), out);
    out.push_back(dims::kTokEndModelSettings);
}

void append_encoded_image(std::string_view image_url, std::vector<TokenId>& out,
                          std::vector<EncodedImagePlacement>& images_out,
                          std::uint32_t& image_tokens_out) {
    ProcessedImage img = process_image_url(image_url);
    const int32_t w    = img.token_cols();
    const int32_t h    = img.token_rows();
    const int32_t off  = static_cast<int32_t>(out.size());
    const int32_t ntok = img.num_image_tokens();
    for (int32_t row = 0; row < h; ++row) {
        for (int32_t col = 0; col < w; ++col) {
            out.push_back(dims::kTokImg);
        }
        out.push_back((row + 1 == h) ? dims::kTokImgEnd : dims::kTokImgBreak);
    }
    image_tokens_out += static_cast<std::uint32_t>(ntok);
    images_out.push_back(EncodedImagePlacement{
        .image        = std::move(img),
        .token_offset = off,
        .token_count  = ntok,
    });
}

void encode_text_parts(const Tokenizer& tokenizer, const ChatMessage& msg, bool reject_images,
                       std::vector<TokenId>& out) {
    if (msg.parts.empty()) {
        append_text_tokens(tokenizer, msg.content, out);
        return;
    }
    if (msg.parts.size() == 1) {
        if (msg.parts[0].kind == MessagePart::Kind::Text) {
            append_text_tokens(tokenizer, msg.parts[0].text, out);
        } else if (reject_images) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "images are not supported in system messages");
        }
        return;
    }
    std::string text;
    std::size_t total = 0;
    for (const MessagePart& p : msg.parts) {
        if (p.kind == MessagePart::Kind::Text) {
            total += p.text.size();
        } else if (reject_images) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "images are not supported in system messages");
        }
    }
    text.reserve(total);
    for (const MessagePart& p : msg.parts) {
        if (p.kind == MessagePart::Kind::Text) {
            text.append(p.text);
        }
    }
    append_text_tokens(tokenizer, text, out);
}

std::string flatten_text_parts(const ChatMessage& msg, bool reject_images) {
    if (msg.parts.empty()) return msg.content;
    std::string text;
    for (const MessagePart& p : msg.parts) {
        if (p.kind == MessagePart::Kind::Text) {
            text.append(p.text);
        } else if (reject_images) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "images are not supported in system messages");
        }
    }
    return text;
}

void encode_message_content(const Tokenizer& tokenizer, const ChatMessage& msg,
                            std::vector<TokenId>& out,
                            std::vector<EncodedImagePlacement>& images_out,
                            std::uint32_t& image_tokens_out,
                            const PreparationControl& control) {
    if (msg.parts.empty()) {
        append_text_tokens(tokenizer, msg.content, out);
        return;
    }
    if (msg.parts.size() == 1) {
        check_preparation_control(control, "encode_message_content");
        if (msg.parts[0].kind == MessagePart::Kind::ImageUrl) {
            append_encoded_image(msg.parts[0].image_url, out, images_out, image_tokens_out);
        } else if (msg.parts[0].kind == MessagePart::Kind::Text) {
            append_text_tokens(tokenizer, msg.parts[0].text, out);
        }
        return;
    }
    // Mistral v15 (InstructTokenizerV15._encode_content_chunks, force_img_first=True for both
    // UserMessage and ToolMessage): emit all image chunks first in order, then coalesce all text
    // chunks without artificial BPE split boundaries.
    std::size_t text_parts = 0;
    std::size_t single_text_idx = 0;
    std::size_t total_text_bytes = 0;
    for (std::size_t idx = 0; idx < msg.parts.size(); ++idx) {
        check_preparation_control(control, "encode_message_content");
        const MessagePart& part = msg.parts[idx];
        if (part.kind == MessagePart::Kind::ImageUrl) {
            append_encoded_image(part.image_url, out, images_out, image_tokens_out);
        } else if (part.kind == MessagePart::Kind::Text) {
            ++text_parts;
            single_text_idx = idx;
            total_text_bytes += part.text.size();
        }
    }
    if (text_parts == 1) {
        append_text_tokens(tokenizer, msg.parts[single_text_idx].text, out);
        return;
    }
    if (text_parts > 1) {
        std::string merged_text;
        merged_text.reserve(total_text_bytes);
        for (const MessagePart& part : msg.parts) {
            if (part.kind == MessagePart::Kind::Text) {
                merged_text.append(part.text);
            }
        }
        append_text_tokens(tokenizer, merged_text, out);
    }
}

bool needs_v15_normalization(const std::vector<ChatMessage>& messages) noexcept {
    const std::vector<ToolCall>* latest_calls = nullptr;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const ChatRole role = messages[i].role;
        if (role == ChatRole::User || role == ChatRole::Assistant) {
            if (i + 1 < messages.size() && messages[i + 1].role == role) return true;
            if (role == ChatRole::Assistant) {
                latest_calls = messages[i].tool_calls.empty() ? nullptr : &messages[i].tool_calls;
            }
        } else if (role == ChatRole::Tool) {
            std::size_t j = i + 1;
            while (j < messages.size() && messages[j].role == ChatRole::Tool) ++j;
            if (j - i > 1 && latest_calls != nullptr) {
                auto call_rank = [&](const std::string& id) noexcept -> std::size_t {
                    if (id.empty()) return std::numeric_limits<std::size_t>::max();
                    for (std::size_t idx = 0; idx < latest_calls->size(); ++idx) {
                        if ((*latest_calls)[idx].id == id) return idx;
                    }
                    return std::numeric_limits<std::size_t>::max();
                };
                std::size_t prev_rank = call_rank(messages[i].tool_call_id);
                for (std::size_t k = i + 1; k < j; ++k) {
                    const std::size_t cur_rank = call_rank(messages[k].tool_call_id);
                    if (cur_rank < prev_rank) return true;
                    prev_rank = cur_rank;
                }
            }
            latest_calls = nullptr;
            i = j - 1;
        }
    }
    return false;
}

// Coalesces consecutive User/Assistant messages (joining text across messages with "\n\n" and
// adjacent chunks within a message with "") and reorders consecutive Tool results to match the
// preceding Assistant message's tool_calls order, matching mistral-common InstructRequestNormalizerV15.
std::vector<ChatMessage> normalize_v15_messages(const std::vector<ChatMessage>& messages) {
    std::vector<ChatMessage> normalized;
    normalized.reserve(messages.size());
    std::vector<std::string> latest_call_ids;

    std::size_t i = 0;
    while (i < messages.size()) {
        const ChatRole role = messages[i].role;
        if (role == ChatRole::System || role == ChatRole::Developer) {
            normalized.push_back(messages[i]);
            ++i;
            continue;
        }
        if (role == ChatRole::User) {
            std::size_t j = i + 1;
            while (j < messages.size() && messages[j].role == ChatRole::User) ++j;
            if (j == i + 1) {
                normalized.push_back(messages[i]);
            } else {
                ChatMessage merged;
                merged.role = ChatRole::User;
                std::string merged_text;
                std::vector<MessagePart> images;
                for (std::size_t k = i; k < j; ++k) {
                    const ChatMessage& m = messages[k];
                    std::string msg_text;
                    if (m.parts.empty()) {
                        msg_text = m.content;
                    } else {
                        for (const MessagePart& p : m.parts) {
                            if (p.kind == MessagePart::Kind::ImageUrl) {
                                images.push_back(p);
                            } else {
                                msg_text.append(p.text);
                            }
                        }
                    }
                    if (!msg_text.empty()) {
                        if (!merged_text.empty()) merged_text.append("\n\n");
                        merged_text.append(msg_text);
                    }
                }
                if (images.empty()) {
                    merged.content = std::move(merged_text);
                } else {
                    merged.parts = std::move(images);
                    if (!merged_text.empty()) {
                        merged.parts.push_back(MessagePart{
                            .kind = MessagePart::Kind::Text,
                            .text = std::move(merged_text),
                        });
                    }
                }
                normalized.push_back(std::move(merged));
            }
            i = j;
            continue;
        }
        if (role == ChatRole::Assistant) {
            std::size_t j = i + 1;
            while (j < messages.size() && messages[j].role == ChatRole::Assistant) ++j;
            ChatMessage merged;
            if (j == i + 1) {
                merged = messages[i];
            } else {
                merged.role = ChatRole::Assistant;
                for (std::size_t k = i; k < j; ++k) {
                    const ChatMessage& m = messages[k];
                    if (!m.reasoning_content.empty()) {
                        if (!merged.reasoning_content.empty()) merged.reasoning_content.append("\n\n");
                        merged.reasoning_content.append(m.reasoning_content);
                    }
                    const std::string t = flatten_text_parts(m, /*reject_images=*/false);
                    if (!t.empty()) {
                        if (!merged.content.empty()) merged.content.append("\n\n");
                        merged.content.append(t);
                    }
                    for (const ToolCall& tc : m.tool_calls) {
                        merged.tool_calls.push_back(tc);
                    }
                }
            }
            latest_call_ids.clear();
            for (const ToolCall& tc : merged.tool_calls) {
                latest_call_ids.push_back(tc.id);
            }
            normalized.push_back(std::move(merged));
            i = j;
            continue;
        }
        if (role == ChatRole::Tool) {
            std::size_t j = i + 1;
            while (j < messages.size() && messages[j].role == ChatRole::Tool) ++j;
            std::vector<ChatMessage> run(messages.begin() + static_cast<std::ptrdiff_t>(i),
                                         messages.begin() + static_cast<std::ptrdiff_t>(j));
            if (run.size() > 1 && !latest_call_ids.empty()) {
                auto call_rank = [&](const std::string& id) -> std::size_t {
                    if (id.empty()) return std::numeric_limits<std::size_t>::max();
                    for (std::size_t idx = 0; idx < latest_call_ids.size(); ++idx) {
                        if (latest_call_ids[idx] == id) return idx;
                    }
                    return std::numeric_limits<std::size_t>::max();
                };
                std::stable_sort(run.begin(), run.end(),
                                 [&](const ChatMessage& a, const ChatMessage& b) {
                                     return call_rank(a.tool_call_id) < call_rank(b.tool_call_id);
                                 });
            }
            latest_call_ids.clear();
            for (auto& tm : run) normalized.push_back(std::move(tm));
            i = j;
            continue;
        }
        normalized.push_back(messages[i]);
        ++i;
    }
    return normalized;
}

}  // namespace

void check_preparation_control(const PreparationControl& control, std::string_view stage) {
    if (control.cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled,
                           "request cancelled during " + std::string(stage));
    }
    if (control.deadline != std::chrono::steady_clock::time_point{} &&
        std::chrono::steady_clock::now() >= control.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "request deadline expired during " + std::string(stage));
    }
}

std::string dump_python_json(std::string_view raw_json) {
    if (json_exceeds_depth(raw_json)) throw std::invalid_argument("JSON nested too deeply");
    OrderedJson parsed = OrderedJson::parse(raw_json);
    return serialize_python_json(parsed);
}

std::string resolve_mistral5_reasoning_effort(const std::optional<ReasoningEffort>& effort,
                                              const Tokenizer& tokenizer, bool strict) {
    const std::string fallback =
        tokenizer.default_reasoning_effort().empty() ? "high" : tokenizer.default_reasoning_effort();
    if (!effort.has_value()) {
        return fallback;
    }
    const std::string_view name = reasoning_effort_name(*effort);
    const auto& valid           = tokenizer.valid_reasoning_efforts();
    const auto is_valid         = [&](std::string_view candidate) {
        return std::find(valid.begin(), valid.end(), candidate) != valid.end();
    };
    if (is_valid(name)) {
        return std::string(name);
    }
    if (!strict) {
        std::string_view mapped;
        switch (*effort) {
        case ReasoningEffort::None:
        case ReasoningEffort::Minimal:
            mapped = "low";
            break;
        case ReasoningEffort::Medium:
            mapped = "high";
            break;
        case ReasoningEffort::XHigh:
            mapped = "max";
            break;
        case ReasoningEffort::Low:
        case ReasoningEffort::High:
        case ReasoningEffort::Max:
            mapped = name;
            break;
        }
        if (is_valid(mapped)) return std::string(mapped);
        return fallback;
    }
    throw RequestError(RequestErrorKind::InvalidRequest,
                       "reasoning_effort '" + std::string(name) +
                           "' is not supported by Mistral 5 Nano (supported: low, high, max)");
}

EncodedChat encode_mistral_v15_chat(const Tokenizer& tokenizer,
                                    const std::vector<ChatMessage>& messages,
                                    const ChatEncodeOptions& options,
                                    const PreparationControl& control) {
    check_preparation_control(control, "chat_encode");
    if (messages.empty()) {
        throw RequestError(RequestErrorKind::InvalidRequest, "messages must not be empty");
    }

    const std::string effort = resolve_mistral5_reasoning_effort(
        options.reasoning_effort, tokenizer, options.strict_reasoning_effort);

    std::vector<ChatMessage> normalized_storage;
    const std::vector<ChatMessage>& normalized =
        needs_v15_normalization(messages) ? (normalized_storage = normalize_v15_messages(messages))
                                          : messages;

    std::optional<std::size_t> last_user_idx;
    std::size_t approx_bytes = 0;
    for (std::size_t i = 0; i < normalized.size(); ++i) {
        const ChatMessage& m = normalized[i];
        if (m.role == ChatRole::User) last_user_idx = i;
        approx_bytes += m.content.size() + m.reasoning_content.size();
        for (const MessagePart& p : m.parts) {
            if (p.kind == MessagePart::Kind::Text) approx_bytes += p.text.size();
        }
    }

    EncodedChat out;
    out.token_ids.reserve(approx_bytes / 3u + 256u);
    out.token_ids.push_back(dims::kTokBos);

    // Emit [AVAILABLE_TOOLS] and [MODEL_SETTINGS] right before the first User message
    // (or before the first non-system message if no User message exists).
    bool emitted_first_user_preamble = false;
    const auto emit_preamble_once    = [&]() {
        if (emitted_first_user_preamble) return;
        emitted_first_user_preamble = true;
        encode_available_tools(tokenizer, options.tool_jsons, out.token_ids);
        encode_model_settings(tokenizer, effort, options.response_format, out.token_ids);
    };

    for (std::size_t i = 0; i < normalized.size(); ++i) {
        check_preparation_control(control, "chat_encode_message");
        const ChatMessage& msg = normalized[i];
        switch (msg.role) {
        case ChatRole::System:
        case ChatRole::Developer: {
            out.token_ids.push_back(dims::kTokBeginSystem);
            encode_text_parts(tokenizer, msg, /*reject_images=*/true, out.token_ids);
            out.token_ids.push_back(dims::kTokEndSystem);
            break;
        }
        case ChatRole::User: {
            emit_preamble_once();
            out.token_ids.push_back(dims::kTokBeginInst);
            encode_message_content(tokenizer, msg, out.token_ids, out.images, out.image_tokens,
                                   control);
            out.token_ids.push_back(dims::kTokEndInst);
            break;
        }
        case ChatRole::Assistant: {
            emit_preamble_once();
            const bool keep_thinking =
                options.preserve_thinking || !last_user_idx.has_value() || i > *last_user_idx;
            if (keep_thinking && !msg.reasoning_content.empty()) {
                out.token_ids.push_back(dims::kTokBeginThink);
                append_text_tokens(tokenizer, msg.reasoning_content, out.token_ids);
                out.token_ids.push_back(dims::kTokEndThink);
            }
            encode_text_parts(tokenizer, msg, /*reject_images=*/false, out.token_ids);
            for (const ToolCall& tc : msg.tool_calls) {
                out.token_ids.push_back(dims::kTokToolCalls);
                append_text_tokens(tokenizer, tc.name, out.token_ids);
                out.token_ids.push_back(dims::kTokArgs);
                std::string args_str = tc.arguments_json.empty() ? "{}" : tc.arguments_json;
                try {
                    args_str = dump_python_json(args_str);
                } catch (...) {
                    // Preserve raw arguments string if not valid JSON.
                }
                append_text_tokens(tokenizer, args_str, out.token_ids);
            }
            const bool is_continuation =
                options.continue_final_message && (i + 1 == normalized.size());
            if (!is_continuation) {
                // Terminate completed assistant turns with </s>.
                out.token_ids.push_back(dims::kTokEos);
            }
            break;
        }
        case ChatRole::Tool: {
            emit_preamble_once();
            out.token_ids.push_back(dims::kTokBeginToolResults);
            encode_message_content(tokenizer, msg, out.token_ids, out.images, out.image_tokens,
                                   control);
            out.token_ids.push_back(dims::kTokEndToolResults);
            break;
        }
        }
    }

    emit_preamble_once();
    out.starts_in_reasoning = false;
    return out;
}

}  // namespace chonkengine::text
