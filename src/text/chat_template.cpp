#include "text/chat_template.h"

#include "core/model_dims.h"
#include "text/json_depth.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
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
    const auto ids = tokenizer.encode(text, EncodeOptions{.parse_added_tokens = false});
    out.insert(out.end(), ids.begin(), ids.end());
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
        OrderedJson any_of = OrderedJson::array();
        any_of.push_back(OrderedJson{{"type", "object"}});
        any_of.push_back(OrderedJson{{"type", "array"}});
        settings["json_schema"] = OrderedJson{{"anyOf", std::move(any_of)}};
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

void encode_message_content(const Tokenizer& tokenizer, const ChatMessage& msg,
                            std::vector<TokenId>& out,
                            std::vector<EncodedImagePlacement>& images_out,
                            std::uint32_t& image_tokens_out,
                            const PreparationControl& control) {
    if (msg.parts.empty()) {
        append_text_tokens(tokenizer, msg.content, out);
        return;
    }
    // Mistral v15 (_encode_content_chunks): images come in order (or force_img_first for tool msgs).
    for (const MessagePart& part : msg.parts) {
        check_preparation_control(control, "encode_message_content");
        if (part.kind == MessagePart::Kind::Text) {
            append_text_tokens(tokenizer, part.text, out);
        } else if (part.kind == MessagePart::Kind::ImageUrl) {
            ProcessedImage img = process_image_url(part.image_url);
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
    }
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
                                              const Tokenizer& tokenizer) {
    if (!effort.has_value()) {
        return tokenizer.default_reasoning_effort().empty() ? "high"
                                                            : tokenizer.default_reasoning_effort();
    }
    const std::string_view name = reasoning_effort_name(*effort);
    const auto& valid           = tokenizer.valid_reasoning_efforts();
    if (std::find(valid.begin(), valid.end(), name) != valid.end()) {
        return std::string(name);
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

    const std::string effort = resolve_mistral5_reasoning_effort(options.reasoning_effort, tokenizer);

    EncodedChat out;
    out.token_ids.reserve(256);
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

    for (std::size_t i = 0; i < messages.size(); ++i) {
        check_preparation_control(control, "chat_encode_message");
        const ChatMessage& msg = messages[i];
        switch (msg.role) {
        case ChatRole::System:
        case ChatRole::Developer: {
            out.token_ids.push_back(dims::kTokBeginSystem);
            if (!msg.parts.empty()) {
                for (const MessagePart& p : msg.parts) {
                    if (p.kind == MessagePart::Kind::Text) {
                        append_text_tokens(tokenizer, p.text, out.token_ids);
                    } else {
                        throw RequestError(RequestErrorKind::InvalidRequest,
                                           "images are not supported in system messages");
                    }
                }
            } else {
                append_text_tokens(tokenizer, msg.content, out.token_ids);
            }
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
            if (!msg.reasoning_content.empty()) {
                out.token_ids.push_back(dims::kTokBeginThink);
                append_text_tokens(tokenizer, msg.reasoning_content, out.token_ids);
                out.token_ids.push_back(dims::kTokEndThink);
            }
            if (!msg.parts.empty()) {
                for (const MessagePart& p : msg.parts) {
                    if (p.kind == MessagePart::Kind::Text) {
                        append_text_tokens(tokenizer, p.text, out.token_ids);
                    }
                }
            } else if (!msg.content.empty()) {
                append_text_tokens(tokenizer, msg.content, out.token_ids);
            }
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
            // Terminate completed assistant turns with </s>.
            out.token_ids.push_back(dims::kTokEos);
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
