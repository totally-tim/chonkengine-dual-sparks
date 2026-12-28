// Modified for chonkengine from cinference:src/serve/openai_chat_request.cpp @ 383e5db. See NOTICE.
// chonkengine changes: text-only content (media parts rejected), prompt-cache hints ignored.
#include "serve/openai_chat.h"
#include "serve/openai_common.h"
#include "serve/request_validation.h"
#include "text/json_depth.h"
#include "text/structured_output.h"

#if defined(__aarch64__) || defined(_M_ARM64)
#    include <arm_neon.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace chonkengine::serve {
namespace {

using Json = RequestJson;

void require_object(const Json& value, const char* message, const char* param = nullptr) {
    if (!value.is_object()) { bad_request(message, param == nullptr ? "" : param); }
}

bool get_bool(const Json& object, const char* key, bool fallback) {
    if (!object.contains(key) || object.at(key).is_null()) { return fallback; }
    if (!object.at(key).is_boolean()) { bad_request(std::string(key) + " must be a boolean", key); }
    return object.at(key).get<bool>();
}

std::optional<bool> get_optional_bool(const Json& object, const char* key) {
    if (!object.contains(key) || object.at(key).is_null()) { return std::nullopt; }
    if (!object.at(key).is_boolean()) {
        bad_request(std::string(key) + " must be a boolean or null", key);
    }
    return object.at(key).get<bool>();
}

std::optional<double> get_number(const Json& object, const char* key) {
    if (!object.contains(key) || object.at(key).is_null()) { return std::nullopt; }
    if (!object.at(key).is_number()) { bad_request(std::string(key) + " must be a number", key); }
    return object.at(key).get<double>();
}

std::optional<std::uint64_t> get_seed(const Json& object) {
    if (!object.contains("seed") || object.at("seed").is_null()) { return std::nullopt; }
    const Json& value = object.at("seed");
    if (!value.is_number_integer()) { bad_request("seed must be an integer", "seed"); }
    if (value.is_number_unsigned()) { return value.get<std::uint64_t>(); }
    return static_cast<std::uint64_t>(value.get<std::int64_t>());
}

ChatRole parse_message_role(const std::string& role) {
    if (role == "system") { return ChatRole::System; }
    if (role == "developer") { return ChatRole::Developer; }
    if (role == "user") { return ChatRole::User; }
    if (role == "assistant") { return ChatRole::Assistant; }
    if (role == "tool") { return ChatRole::Tool; }
    bad_request("unsupported role: " + role, "messages", "unsupported_role");
}

std::string require_function_name(const Json& object, const char* param) {
    if (!object.contains("name") || !object.at("name").is_string()) {
        bad_request("function name must be a string", param);
    }
    std::string name = object.at("name").get<std::string>();
    if (!valid_tool_name(name, 64)) {
        bad_request("function name must match [A-Za-z0-9_-]{1,64}", param);
    }
    return name;
}

void validate_standard_output_controls(const Json& body) {
    if (body.contains("functions") && !body.at("functions").is_null()) {
        const Json& functions = body.at("functions");
        if (!functions.is_array()) { bad_request("functions must be an array", "functions"); }
        if (!functions.empty()) {
            bad_request(
                "non-empty legacy functions require the legacy prompt and single-function-call "
                "response contract, which chonkengine does not expose; use tools instead",
                "functions", "legacy_tools_not_supported");
        }
    }
    if (body.contains("function_call") && !body.at("function_call").is_null()) {
        const Json& choice = body.at("function_call");
        if (choice.is_string()) {
            const std::string value = choice.get<std::string>();
            if (value != "none" && value != "auto") {
                bad_request("function_call must be 'none', 'auto', or a named function choice",
                            "function_call");
            }
        } else if (choice.is_object()) {
            bad_request(
                "a named legacy function_call requires forced tool invocation, which chonkengine "
                "cannot guarantee",
                "function_call", "legacy_tools_not_supported");
        } else {
            bad_request("function_call must be 'none', 'auto', or an object", "function_call");
        }
    }

    if (body.contains("logit_bias") && !body.at("logit_bias").is_null()) {
        const Json& biases = body.at("logit_bias");
        if (!biases.is_object()) { bad_request("logit_bias must be an object", "logit_bias"); }
        for (auto iterator = biases.begin(); iterator != biases.end(); ++iterator) {
            if (!iterator.value().is_number()) {
                bad_request("logit_bias values must be numbers", "logit_bias");
            }
            const double value = iterator.value().get<double>();
            if (!std::isfinite(value) || value != 0.0) {
                bad_request(
                    "nonzero logit_bias requires per-token logit modification, which chonkengine "
                    "does not provide",
                    "logit_bias", "logit_bias_not_supported");
            }
        }
    }
    if (body.contains("logprobs") && !body.at("logprobs").is_null()) {
        if (!body.at("logprobs").is_boolean()) {
            bad_request("logprobs must be a boolean", "logprobs");
        }
        if (body.at("logprobs").get<bool>()) {
            bad_request("logprobs=true requires per-token log probabilities in the response, which "
                        "chonkengine does not provide",
                        "logprobs", "logprobs_not_supported");
        }
    }
    if (const std::optional<int> top_logprobs = optional_int(body, "top_logprobs")) {
        if (*top_logprobs != 0) {
            bad_request(
                "nonzero top_logprobs requires alternative-token probabilities in the response, "
                "which chonkengine does not provide",
                "top_logprobs", "logprobs_not_supported");
        }
    }

    if (body.contains("response_format") && !body.at("response_format").is_null()) {
        const Json& format = body.at("response_format");
        if (!format.is_object() || !format.contains("type") || !format.at("type").is_string()) {
            bad_request("response_format must contain a string type", "response_format");
        }
        const std::string type = format.at("type").get<std::string>();
        if (type != "text" && type != "json_object" && type != "json_schema") {
            bad_request(
                "unsupported response_format type '" + type +
                    "'; supported types are 'text', 'json_object', and 'json_schema'",
                "response_format", "response_format_not_supported");
        }
    }

    if (body.contains("modalities") && !body.at("modalities").is_null()) {
        const Json& modalities = body.at("modalities");
        if (!modalities.is_array() || modalities.empty()) {
            bad_request("modalities must be a non-empty array", "modalities");
        }
        for (const Json& modality : modalities) {
            if (!modality.is_string()) {
                bad_request("modalities entries must be strings", "modalities");
            }
            if (modality.get<std::string>() != "text") {
                bad_request(
                    "the requested output modality requires non-text generation, while chonkengine "
                    "produces text only",
                    "modalities", "modality_not_supported");
            }
        }
    }

    if (body.contains("web_search_options") && !body.at("web_search_options").is_null()) {
        bad_request(
            "web_search_options requests hosted web search and citations, which chonkengine does not "
            "provide",
            "web_search_options", "web_search_not_supported");
    }
    if (body.contains("moderation") && !body.at("moderation").is_null()) {
        bad_request(
            "moderation requests input/output moderation behavior, which chonkengine does not provide",
            "moderation", "moderation_not_supported");
    }
    if (body.contains("verbosity") && !body.at("verbosity").is_null()) {
        if (!body.at("verbosity").is_string()) {
            bad_request("verbosity must be 'low', 'medium', or 'high'", "verbosity");
        }
        const std::string value = body.at("verbosity").get<std::string>();
        if (value != "low" && value != "medium" && value != "high") {
            bad_request("verbosity must be 'low', 'medium', or 'high'", "verbosity");
        }
        if (value != "medium") {
            bad_request(
                "verbosity='" + value +
                    "' requires an output-length style constraint that chonkengine cannot guarantee; "
                    "the default 'medium' value is accepted",
                "verbosity", "verbosity_not_supported");
        }
    }

    if (body.contains("store") && !body.at("store").is_null()) {
        if (!body.at("store").is_boolean()) { bad_request("store must be a boolean", "store"); }
        if (body.at("store").get<bool>()) {
            bad_request(
                "store=true requires a retrievable stored Chat Completion, which chonkengine does not "
                "provide",
                "store", "store_not_supported");
        }
    }
}

void validate_constrained_decoding_extensions(const Json& body) {
    // llama.cpp exposes grammar; vLLM uses structured_outputs and previously exposed the
    // guided_* spellings. Each promises constrained generation rather than an advisory hint.
    static constexpr const char* fields[] = {
        "grammar",      "structured_outputs", "guided_json",
        "guided_regex", "guided_choice",      "guided_grammar",
    };
    for (const char* field : fields) {
        if (!body.contains(field) || body.at(field).is_null()) { continue; }
        const Json& value = body.at(field);
        if (std::string_view(field) == "grammar" && value.is_string() &&
            value.get_ref<const std::string&>().empty()) {
            continue;
        }
        bad_request(std::string(field) +
                        " requests constrained decoding, which chonkengine does not provide",
                    field, "constrained_decoding_not_supported");
    }
}

void validate_compatibility_hints(const Json& body) {
    // vLLM/SGLang expose processor-specific kwargs. They cannot be honored by chonkengine's fixed
    // Vision frontend, so only omitted/null-valued overrides are semantically neutral.
    if (body.contains("mm_processor_kwargs") && !body.at("mm_processor_kwargs").is_null()) {
        if (!body.at("mm_processor_kwargs").is_object()) {
            bad_request("mm_processor_kwargs must be an object", "mm_processor_kwargs");
        }
        for (auto iterator = body.at("mm_processor_kwargs").begin();
             iterator != body.at("mm_processor_kwargs").end(); ++iterator) {
            if (!iterator.value().is_null()) {
                bad_request(
                    "mm_processor_kwargs contains a non-null preprocessing override that chonkengine's "
                    "fixed Vision frontend cannot apply",
                    "mm_processor_kwargs", "mm_processor_kwargs_not_supported");
            }
        }
    }
}

void parse_content_parts(const Json& content, ChatTurn& turn, std::size_t index) {
    if (content.is_string()) {
        turn.content.push_back(
            ContentPart{.text = content.get<std::string>(), .type_raw = "text"});
        return;
    }
    if (!content.is_array()) {
        bad_request("message " + std::to_string(index) + " content must be a string or array",
                    "messages");
    }
    for (const Json& part : content) {
        if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) {
            bad_request("message content parts must contain a string type", "messages");
        }
        const std::string type = part.at("type").get<std::string>();
        ContentPart parsed;
        parsed.type_raw = type;
        if (type == "text") {
            if (!part.contains("text") || !part.at("text").is_string()) {
                bad_request("text content part must contain a string text", "messages");
            }
            parsed.text = part.at("text").get<std::string>();
        } else if (type == "refusal") {
            if (turn.role != ChatRole::Assistant) {
                bad_request("refusal content is only valid on assistant messages", "messages");
            }
            if (!part.contains("refusal") || !part.at("refusal").is_string()) {
                bad_request("refusal content part must contain a string refusal", "messages");
            }
            parsed.text = part.at("refusal").get<std::string>();
        } else if (type == "image_url" || type == "image") {
            std::string url;
            if (part.contains("image_url")) {
                const Json& img = part.at("image_url");
                if (img.is_string()) {
                    url = img.get<std::string>();
                } else if (img.is_object() && img.contains("url") && img.at("url").is_string()) {
                    url = img.at("url").get<std::string>();
                } else {
                    bad_request("image_url content part must contain a string image_url.url",
                                "messages");
                }
            } else if (part.contains("url") && part.at("url").is_string()) {
                url = part.at("url").get<std::string>();
            } else if (part.contains("image") && part.at("image").is_string()) {
                url = part.at("image").get<std::string>();
            } else if (part.contains("base64") && part.at("base64").is_string()) {
                url = "data:image/png;base64," + part.at("base64").get<std::string>();
            } else {
                bad_request("image content part must contain image_url.url, url, image, or base64",
                            "messages");
            }
            if (url.empty()) {
                bad_request("image_url must not be empty", "messages");
            }
            parsed.is_image  = true;
            parsed.image_url = std::move(url);
        } else if (type == "video_url" || type == "input_audio") {
            bad_request("content type '" + type +
                            "' is not supported by chonkengine (supported: text, image_url)",
                        "messages", "modality_not_supported");
        } else {
            bad_request("content type '" + type + "' is not supported", "messages",
                        "modality_not_supported");
        }
        turn.content.push_back(std::move(parsed));
    }
}

std::vector<ToolCall> parse_assistant_tool_calls(const Json& message, std::size_t index) {
    std::vector<ToolCall> calls;
    if (!message.contains("tool_calls") || message.at("tool_calls").is_null()) { return calls; }
    const Json& values = message.at("tool_calls");
    if (!values.is_array()) {
        bad_request("assistant message " + std::to_string(index) + " tool_calls must be an array",
                    "messages");
    }
    calls.reserve(values.size());
    for (const Json& value : values) {
        if (!value.is_object() || !value.contains("id") || !value.at("id").is_string()) {
            bad_request("tool_calls entries must contain a string id", "messages");
        }
        if (!value.contains("type") || !value.at("type").is_string() ||
            value.at("type").get<std::string>() != "function") {
            bad_request("only function tool_calls are supported", "messages",
                        "tool_type_not_supported");
        }
        if (!value.contains("function") || !value.at("function").is_object()) {
            bad_request("tool_calls entries must contain a function object", "messages");
        }
        const Json& function = value.at("function");
        if (!function.contains("arguments") || !function.at("arguments").is_string()) {
            bad_request("function tool_calls must contain string arguments", "messages");
        }
        calls.push_back(ToolCall{.id             = value.at("id").get<std::string>(),
                                 .name           = require_function_name(function, "messages"),
                                 .arguments_json = function.at("arguments").get<std::string>()});
    }
    return calls;
}

std::optional<ToolCall> parse_legacy_assistant_function_call(const Json& message,
                                                             std::size_t index) {
    if (!message.contains("function_call") || message.at("function_call").is_null()) {
        return std::nullopt;
    }
    const Json& call = message.at("function_call");
    if (!call.is_object()) {
        bad_request("assistant message " + std::to_string(index) +
                        " function_call must be an object",
                    "messages");
    }
    if (!call.contains("arguments") || !call.at("arguments").is_string()) {
        bad_request("assistant function_call must contain string arguments", "messages");
    }
    return ToolCall{.id             = {},
                    .name           = require_function_name(call, "messages"),
                    .arguments_json = call.at("arguments").get<std::string>()};
}

std::optional<std::string> parse_assistant_reasoning(const Json& message, std::size_t index) {
    auto parse = [&](const char* key) -> std::optional<std::string> {
        if (!message.contains(key) || message.at(key).is_null()) { return std::nullopt; }
        if (!message.at(key).is_string()) {
            bad_request("assistant message " + std::to_string(index) + " " + key +
                            " must be a string",
                        "messages");
        }
        return message.at(key).get<std::string>();
    };
    // vLLM historically used reasoning_content and now also accepts reasoning. They carry the
    // same assistant-history semantics, so equal aliases normalize to one Engine field.
    std::optional<std::string> content   = parse("reasoning_content");
    std::optional<std::string> reasoning = parse("reasoning");
    if (content && content->empty()) { content.reset(); }
    if (reasoning && reasoning->empty()) { reasoning.reset(); }
    if (content && reasoning && *content != *reasoning) {
        bad_request("conflicting assistant reasoning and reasoning_content values", "messages",
                    "conflicting_template_option");
    }
    return reasoning ? reasoning : content;
}

void validate_message_name(const Json& item, ChatRole role) {
    if (!item.contains("name") || item.at("name").is_null()) { return; }
    if (!item.at("name").is_string()) { bad_request("message name must be a string", "messages"); }
    const std::string& name = item.at("name").get_ref<const std::string&>();
    // Some OpenAI-compatible clients mirror the function name onto role=tool messages. Accept
    // that non-standard field as an ignored compatibility hint; it never reaches the Engine or
    // prompt renderer.
    if (!name.empty() && role != ChatRole::Tool) {
        bad_request("a non-empty message name changes participant identity, which chonkengine's chat "
                    "template cannot represent",
                    "messages", "message_name_not_supported");
    }
}

void validate_non_assistant_fields(const Json& item, ChatRole role) {
    if (role != ChatRole::Assistant && item.contains("function_call") &&
        !item.at("function_call").is_null()) {
        bad_request("function_call is only valid on assistant messages", "messages");
    }
    if (role == ChatRole::Assistant) { return; }
    for (const char* key : {"reasoning", "reasoning_content"}) {
        if (!item.contains(key) || item.at(key).is_null()) { continue; }
        if (!item.at(key).is_string()) {
            bad_request(std::string(key) + " must be a string", "messages");
        }
        if (!item.at(key).get<std::string>().empty()) {
            bad_request(std::string(key) + " is only valid on assistant messages", "messages");
        }
    }
}

void validate_non_tool_call_id(const Json& item) {
    if (!item.contains("tool_call_id") || item.at("tool_call_id").is_null()) { return; }
    if (!item.at("tool_call_id").is_string()) {
        bad_request("tool_call_id must be a string", "messages");
    }
    if (!item.at("tool_call_id").get<std::string>().empty()) {
        bad_request("a non-empty tool_call_id is only valid on tool messages", "messages");
    }
}

ChatTurn parse_tool_message(const Json& item, std::size_t index, bool legacy_function) {
    if (item.contains("tool_calls") && !item.at("tool_calls").is_null()) {
        if (!item.at("tool_calls").is_array()) {
            bad_request("tool_calls must be an array", "messages");
        }
        if (!item.at("tool_calls").empty()) {
            bad_request("tool messages cannot contain tool_calls", "messages");
        }
    }
    if (!legacy_function &&
        (!item.contains("tool_call_id") || !item.at("tool_call_id").is_string())) {
        bad_request("tool messages must contain a string tool_call_id", "messages");
    }
    if (item.contains("tool_call_id") && !item.at("tool_call_id").is_null() &&
        !item.at("tool_call_id").is_string()) {
        bad_request("tool_call_id must be a string", "messages");
    }
    if (!item.contains("content") || item.at("content").is_null()) {
        bad_request("tool messages must contain content", "messages");
    }

    ChatTurn turn;
    turn.role = ChatRole::Tool;
    if (item.contains("tool_call_id") && item.at("tool_call_id").is_string()) {
        turn.tool_call_id = item.at("tool_call_id").get<std::string>();
    }
    parse_content_parts(item.at("content"), turn, index);
    return turn;
}

ChatTurn parse_assistant_message(const Json& item, std::size_t index) {
    if (item.contains("audio") && !item.at("audio").is_null()) {
        bad_request("assistant audio history requires resolving a previous audio response, which "
                    "chonkengine cannot provide",
                    "messages", "assistant_history_not_supported");
    }

    ChatTurn turn;
    turn.role       = ChatRole::Assistant;
    turn.tool_calls = parse_assistant_tool_calls(item, index);
    if (std::optional<ToolCall> legacy_call = parse_legacy_assistant_function_call(item, index)) {
        turn.tool_calls.insert(turn.tool_calls.begin(), std::move(*legacy_call));
    }
    const std::optional<std::string> reasoning = parse_assistant_reasoning(item, index);
    if (item.contains("content") && !item.at("content").is_null()) {
        parse_content_parts(item.at("content"), turn, index);
    }
    if (item.contains("refusal") && !item.at("refusal").is_null()) {
        if (!item.at("refusal").is_string()) {
            bad_request("assistant refusal must be a string", "messages");
        }
        std::string refusal = item.at("refusal").get<std::string>();
        if (!refusal.empty()) {
            turn.content.push_back(
                ContentPart{.text = std::move(refusal), .type_raw = "refusal"});
        }
    }
    if (reasoning) { turn.reasoning_content = *reasoning; }
    return turn;
}

ChatTurn parse_regular_message(const Json& item, std::size_t index, ChatRole role) {
    if (item.contains("tool_calls") && !item.at("tool_calls").is_null()) {
        if (!item.at("tool_calls").is_array()) {
            bad_request("tool_calls must be an array", "messages");
        }
        if (!item.at("tool_calls").empty()) {
            bad_request("non-empty tool_calls are only valid on assistant messages", "messages");
        }
    }
    if (!item.contains("content") || item.at("content").is_null()) {
        bad_request("message " + std::to_string(index) + " must have content", "messages");
    }

    ChatTurn turn;
    turn.role = role;
    parse_content_parts(item.at("content"), turn, index);
    return turn;
}

ChatTurn parse_message(const Json& item, std::size_t index) {
    if (!item.is_object() || !item.contains("role") || !item.at("role").is_string()) {
        bad_request("message " + std::to_string(index) + " must be an object with a string role",
                    "messages");
    }
    const std::string role_name = item.at("role").get<std::string>();
    const bool legacy_function  = role_name == "function";
    const ChatRole role         = legacy_function ? ChatRole::Tool : parse_message_role(role_name);

    validate_message_name(item, role);
    if (legacy_function) { (void)require_function_name(item, "messages"); }
    validate_non_assistant_fields(item, role);

    if (role == ChatRole::Tool) { return parse_tool_message(item, index, legacy_function); }
    validate_non_tool_call_id(item);
    if (role == ChatRole::Assistant) { return parse_assistant_message(item, index); }
    return parse_regular_message(item, index, role);
}

void parse_messages(const Json& body, GenerationRequest& output) {
    if (!body.contains("messages")) { bad_request("missing required field: messages", "messages"); }
    const Json& messages = body.at("messages");
    if (!messages.is_array() || messages.empty()) {
        bad_request("messages must be a non-empty array", "messages");
    }
    output.messages.reserve(messages.size());
    for (std::size_t index = 0; index < messages.size(); ++index) {
        const Json& item = messages.at(index);
        ChatTurn turn    = parse_message(item, index);
        // Support Mistral/vLLM per-message `prefix: true` on the final assistant message.
        if (item.is_object() && item.contains("prefix") && !item.at("prefix").is_null()) {
            if (!item.at("prefix").is_boolean()) {
                bad_request("message prefix must be a boolean", "messages");
            }
            if (item.at("prefix").get<bool>()) {
                if (turn.role != ChatRole::Assistant || index + 1 != messages.size()) {
                    bad_request("prefix=true is only valid on the final assistant message",
                                "messages");
                }
                output.continue_final_message = true;
            }
        }
        output.messages.push_back(std::move(turn));
    }
}

void parse_tools(const Json& body, GenerationRequest& output) {
    if (!body.contains("tools") || body.at("tools").is_null()) { return; }
    const Json& tools = body.at("tools");
    if (!tools.is_array()) { bad_request("tools must be an array", "tools"); }
    output.tools.reserve(tools.size());
    for (const Json& item : tools) {
        if (!item.is_object() || !item.contains("type") || !item.at("type").is_string()) {
            bad_request("tools entries must contain a string type", "tools");
        }
        const std::string type = item.at("type").get<std::string>();
        if (type != "function") {
            bad_request(
                "tool type '" + type +
                    "' requires a non-function output contract that chonkengine does not provide",
                "tools", "tool_type_not_supported");
        }
        if (!item.contains("function") || !item.at("function").is_object()) {
            bad_request("function tools must contain a function object", "tools");
        }
        const Json& function = item.at("function");
        ToolDefinition tool;
        tool.name = require_function_name(function, "tools");
        if (function.contains("description") && !function.at("description").is_null()) {
            if (!function.at("description").is_string()) {
                bad_request("function description must be a string", "tools");
            }
            tool.description = function.at("description").get<std::string>();
        }
        if (!function.contains("parameters") || function.at("parameters").is_null()) {
            tool.input_schema_json =
                Json{{"type", "object"}, {"properties", Json::object()}}.dump();
        } else if (!function.at("parameters").is_object()) {
            bad_request("function parameters must be a JSON object", "tools");
        } else {
            tool.input_schema_json = function.at("parameters").dump();
        }
        if (function.contains("strict") && !function.at("strict").is_null()) {
            if (!function.at("strict").is_boolean()) {
                bad_request("function strict must be a boolean", "tools");
            }
            if (function.at("strict").get<bool>()) {
                bad_request(
                    "strict=true requires generated function arguments to satisfy the declared "
                    "JSON Schema, which chonkengine cannot guarantee",
                    "tools", "strict_tools_not_supported");
            }
        }
        output.tools.push_back(std::move(tool));
    }
}

void apply_allowed_tools(const Json& config, GenerationRequest& output) {
    if (!config.is_object()) {
        bad_request("tool_choice.allowed_tools must be an object", "tool_choice");
    }
    if (!config.contains("mode") || !config.at("mode").is_string()) {
        bad_request("tool_choice.allowed_tools.mode must be 'auto' or 'required'", "tool_choice");
    }
    const std::string mode = config.at("mode").get<std::string>();
    if (mode != "auto" && mode != "required") {
        bad_request("tool_choice.allowed_tools.mode must be 'auto' or 'required'", "tool_choice");
    }
    if (!config.contains("tools") || !config.at("tools").is_array()) {
        bad_request("tool_choice.allowed_tools.tools must be an array", "tool_choice");
    }

    std::vector<std::string> allowed_names;
    allowed_names.reserve(config.at("tools").size());
    for (const Json& item : config.at("tools")) {
        if (!item.is_object() || !item.contains("type") || !item.at("type").is_string()) {
            bad_request("allowed tool entries must contain a string type", "tool_choice");
        }
        if (item.at("type").get<std::string>() != "function") {
            bad_request(
                "allowed_tools can select only function tools because chonkengine does not provide "
                "custom tool output",
                "tool_choice", "tool_type_not_supported");
        }
        const std::string name = require_function_name(item, "tool_choice");
        const bool declared =
            std::any_of(output.tools.begin(), output.tools.end(),
                        [&](const ToolDefinition& tool) { return tool.name == name; });
        if (!declared) {
            bad_request("allowed tool '" + name + "' is not present in tools", "tool_choice");
        }
        if (std::find(allowed_names.begin(), allowed_names.end(), name) == allowed_names.end()) {
            allowed_names.push_back(name);
        }
    }

    // Preserve output.tools intact so [AVAILABLE_TOOLS] stays byte-identical across turns and
    // never invalidates the KV/GDP prefix cache. OutputSession enforces allowed_tool_names.
    if (mode == "required") {
        if (allowed_names.empty()) {
            bad_request("required tool choice needs at least one allowed function", "tool_choice");
        }
        output.tool_choice.mode               = ToolChoiceMode::Required;
        output.tool_choice.allowed_tool_names = std::move(allowed_names);
    } else if (allowed_names.empty()) {
        output.tool_choice.mode = ToolChoiceMode::None;
    } else {
        output.tool_choice.mode               = ToolChoiceMode::Auto;
        output.tool_choice.allowed_tool_names = std::move(allowed_names);
    }
}

void parse_tool_choice(const Json& body, GenerationRequest& output) {
    if (!body.contains("tool_choice") || body.at("tool_choice").is_null()) { return; }
    const Json& choice = body.at("tool_choice");
    if (choice.is_string()) {
        const std::string value = choice.get<std::string>();
        if (value == "required" || value == "any") {
            output.tool_choice.mode = ToolChoiceMode::Required;
        } else if (value == "auto") {
            output.tool_choice.mode = ToolChoiceMode::Auto;
        } else if (value == "none") {
            output.tool_choice.mode = ToolChoiceMode::None;
        } else {
            bad_request("tool_choice must be 'auto', 'none', 'required', 'any', or a function choice",
                        "tool_choice");
        }
    } else if (choice.is_object()) {
        if (!choice.contains("type") || !choice.at("type").is_string()) {
            bad_request("tool_choice objects must contain a string type", "tool_choice");
        }
        const std::string type = choice.at("type").get<std::string>();
        if (type == "allowed_tools") {
            apply_allowed_tools(
                choice.contains("allowed_tools") ? choice.at("allowed_tools") : choice, output);
        } else if (type == "function") {
            if (!choice.contains("function") || !choice.at("function").is_object()) {
                bad_request("function tool_choice must contain a function object", "tool_choice");
            }
            const std::string name = require_function_name(choice.at("function"), "tool_choice");
            const bool found       = std::any_of(
                output.tools.begin(), output.tools.end(),
                [&](const ToolDefinition& tool) { return tool.name == name; });
            if (!found) {
                bad_request("tool_choice function '" + name + "' is not declared in tools",
                            "tool_choice");
            }
            // Keep output.tools intact so [AVAILABLE_TOOLS] matches other turns in the prefix cache;
            // OutputSession enforces forced_function_name + allowed_tool_names during decode.
            output.tool_choice.mode                 = ToolChoiceMode::Required;
            output.tool_choice.forced_function_name = name;
            output.tool_choice.allowed_tool_names   = {name};
        } else if (type == "custom") {
            bad_request(
                "custom tool_choice requires custom tool output, which chonkengine does not provide",
                "tool_choice", "tool_type_not_supported");
        } else {
            bad_request("unsupported tool_choice type: " + type, "tool_choice");
        }
    } else {
        bad_request("tool_choice must be a string or object", "tool_choice");
    }
    if (output.tool_choice.mode == ToolChoiceMode::Required && output.tools.empty()) {
        bad_request("required tool choice needs at least one allowed function", "tool_choice");
    }
}

bool parse_parallel_tool_calls(const Json& body) {
    if (!body.contains("parallel_tool_calls") || body.at("parallel_tool_calls").is_null()) {
        return true;
    }
    if (!body.at("parallel_tool_calls").is_boolean()) {
        bad_request("parallel_tool_calls must be a boolean", "parallel_tool_calls");
    }
    return body.at("parallel_tool_calls").get<bool>();
}

void parse_stop(const Json& body, GenerationRequest& output) {
    if (!body.contains("stop") || body.at("stop").is_null()) { return; }
    // OpenAI stop sequences match generated Content only, never aborting inside [THINK] reasoning.
    output.stop_strings_apply_to_reasoning = false;
    const Json& stop                       = body.at("stop");
    auto append                            = [&](const Json& value) {
        if (!value.is_string()) { bad_request("stop entries must be strings", "stop"); }
        std::string text = value.get<std::string>();
        if (text.empty()) { bad_request("stop strings must not be empty", "stop"); }
        output.stop_strings.push_back(std::move(text));
    };
    if (stop.is_string()) {
        append(stop);
    } else if (stop.is_array()) {
        if (stop.size() > 4) { bad_request("stop supports at most four strings", "stop"); }
        for (const Json& value : stop) { append(value); }
    } else {
        bad_request("stop must be a string or array of strings", "stop");
    }
}

void parse_sampling(const Json& body, GenerationRequest& output) {
    SamplingParams& sampling   = output.sampling;
    sampling.temperature       = get_number(body, "temperature");
    sampling.top_p             = get_number(body, "top_p");
    sampling.repetition_penalty = get_number(body, "repetition_penalty");
    sampling.presence_penalty  = get_number(body, "presence_penalty");
    sampling.frequency_penalty = get_number(body, "frequency_penalty");
    sampling.seed              = get_seed(body);

    // vLLM and SGLang expose top_k/min_p on their OpenAI-compatible endpoints; both map directly
    // to chonkengine's native sampler and are useful for Qwen's published sampling presets.
    sampling.top_k = optional_int(body, "top_k");
    sampling.min_p = get_number(body, "min_p");

    if (const std::optional<int> count = optional_int(body, "n")) {
        if (*count != 1) {
            bad_request("n requests multiple completions, while chonkengine produces one completion per "
                        "request; only n=1 is supported",
                        "n", "n_not_supported");
        }
    }
}

struct TemplateOptions {
    std::string kwargs_json;
    std::optional<bool> enable_thinking;
    std::optional<bool> preserve_thinking;
    std::optional<std::uint32_t> thinking_budget;
};

std::optional<std::uint32_t> parse_optional_thinking_budget(const Json& object, const char* param) {
    if (!object.contains("thinking_budget") || object.at("thinking_budget").is_null()) {
        return std::nullopt;
    }
    const Json& value = object.at("thinking_budget");
    if (!value.is_number_integer()) {
        bad_request("thinking_budget must be a positive integer", param);
    }
    if (value.is_number_unsigned()) {
        const std::uint64_t u = value.get<std::uint64_t>();
        if (u == 0 || u > std::numeric_limits<std::uint32_t>::max()) {
            bad_request("thinking_budget must be a positive 32-bit integer", param);
        }
        return static_cast<std::uint32_t>(u);
    }
    const std::int64_t s = value.get<std::int64_t>();
    if (s <= 0 || s > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
        bad_request("thinking_budget must be a positive 32-bit integer", param);
    }
    return static_cast<std::uint32_t>(s);
}

void parse_response_format(const Json& body, GenerationRequest& output) {
    if (!body.contains("response_format") || body.at("response_format").is_null()) { return; }
    const Json& format     = body.at("response_format");
    const std::string type = format.at("type").get<std::string>();
    if (type == "text") {
        output.response_format.type = chonkengine::ResponseFormatType::Text;
        return;
    }
    if (type == "json_object") {
        output.response_format.type = chonkengine::ResponseFormatType::JsonObject;
        return;
    }
    if (type == "json_schema") {
        if (!format.contains("json_schema") || !format.at("json_schema").is_object()) {
            bad_request("response_format.json_schema must be an object", "response_format",
                        "invalid_json_schema");
        }
        const Json& js = format.at("json_schema");
        if (js.contains("name") && !js.at("name").is_null()) {
            if (!js.at("name").is_string() || js.at("name").get_ref<const std::string&>().empty()) {
                bad_request("response_format.json_schema.name must be a non-empty string",
                            "response_format", "invalid_json_schema");
            }
            output.response_format.name = js.at("name").get<std::string>();
        }
        if (js.contains("strict") && !js.at("strict").is_null()) {
            if (!js.at("strict").is_boolean()) {
                bad_request("response_format.json_schema.strict must be a boolean",
                            "response_format", "invalid_json_schema");
            }
            output.response_format.strict = js.at("strict").get<bool>();
        }
        if (!js.contains("schema") || !js.at("schema").is_object()) {
            bad_request("response_format.json_schema.schema must be a JSON object",
                        "response_format", "invalid_json_schema");
        }
        output.response_format.type        = chonkengine::ResponseFormatType::JsonSchema;
        output.response_format.schema_json = js.at("schema").dump();
        try {
            chonkengine::text::CompiledSchema::validate_response_format(output.response_format);
        } catch (const std::invalid_argument& error) {
            bad_request(std::string("invalid response_format.json_schema.schema: ") + error.what(),
                        "response_format", "invalid_json_schema");
        }
        return;
    }
}

TemplateOptions parse_template_options(const Json& body) {
    // Qwen's deployment examples use both top-level aliases and
    // chat_template_kwargs. vLLM/SGLang expose the kwargs form. They are normalized here so the
    // Engine sees one value and conflicting aliases fail before execution.
    TemplateOptions output;
    output.enable_thinking   = get_optional_bool(body, "enable_thinking");
    output.preserve_thinking = get_optional_bool(body, "preserve_thinking");
    output.thinking_budget   = parse_optional_thinking_budget(body, "thinking_budget");

    if (!body.contains("chat_template_kwargs") || body.at("chat_template_kwargs").is_null()) {
        return output;
    }
    const Json& kwargs = body.at("chat_template_kwargs");
    if (!kwargs.is_object()) {
        bad_request("chat_template_kwargs must be an object", "chat_template_kwargs");
    }
    Json cleaned_kwargs = kwargs;
    auto merge          = [&](const char* key, std::optional<bool>& top_level) {
        const std::optional<bool> nested = get_optional_bool(kwargs, key);
        if (top_level && nested && *top_level != *nested) {
            bad_request(std::string("conflicting ") + key + " values", key,
                                 "conflicting_template_option");
        }
        if (nested) { top_level = nested; }
    };
    merge("enable_thinking", output.enable_thinking);
    merge("preserve_thinking", output.preserve_thinking);
    if (const auto nested_budget =
            parse_optional_thinking_budget(kwargs, "chat_template_kwargs.thinking_budget")) {
        if (output.thinking_budget && *output.thinking_budget != *nested_budget) {
            bad_request("conflicting thinking_budget values", "thinking_budget",
                        "conflicting_template_option");
        }
        output.thinking_budget = nested_budget;
        cleaned_kwargs.erase("thinking_budget");
    }
    output.kwargs_json = cleaned_kwargs.dump();
    return output;
}

void parse_reasoning_effort(const Json& body, GenerationRequest& output) {
    if (!body.contains("reasoning_effort") || body.at("reasoning_effort").is_null()) { return; }
    if (!body.at("reasoning_effort").is_string()) {
        bad_request("reasoning_effort must be a string or null", "reasoning_effort");
    }
    const std::string value = body.at("reasoning_effort").get<std::string>();
    const std::optional<ReasoningEffort> parsed = chonkengine::parse_reasoning_effort(value);
    if (!parsed) {
        bad_request("reasoning_effort must be one of off, none, minimal, low, medium, high, "
                    "xhigh, or max",
                    "reasoning_effort");
    }
    output.reasoning_effort = *parsed;
}

void parse_stream_options(const Json& body, OpenAIChatRequest& output) {
    output.stream = get_bool(body, "stream", false);
    if (!body.contains("stream_options") || body.at("stream_options").is_null()) { return; }
    const Json& options = body.at("stream_options");
    if (!options.is_object()) { bad_request("stream_options must be an object", "stream_options"); }
    output.include_usage = get_bool(options, "include_usage", false);
    if (options.contains("include_obfuscation") && !options.at("include_obfuscation").is_null() &&
        !options.at("include_obfuscation").is_boolean()) {
        bad_request("include_obfuscation must be a boolean", "stream_options");
    }
}

void parse_response_observations(const Json& body, OpenAIChatRequest& output) {
    output.timings_per_token = get_bool(body, "timings_per_token", false);
    output.return_progress   = get_bool(body, "return_progress", false);
}

void parse_output_limit(const Json& body, const RequestLimits& limits, OpenAIChatRequest& output) {
    std::optional<int> limit = optional_int(body, "max_completion_tokens");
    const char* param        = "max_completion_tokens";
    if (!limit) {
        limit = optional_int(body, "max_tokens");
        param = "max_tokens";
    }
    if (limit) {
        if (*limit < 0) { bad_request(std::string(param) + " must be nonnegative", param); }
        output.generation.max_tokens  = *limit;
        output.output_tokens_explicit = true;
    } else {
        output.generation.max_tokens = limits.default_max_tokens;
    }
}

struct StreamParsedMessages {
    bool present = false;
    bool not_array = false;
    bool prefix_continue = false;
    std::vector<ChatTurn> turns;
    std::optional<ApiError> deferred_error;
};

// Strict RFC-8259 streaming JSON scanner with NEON/SWAR string extraction for multi-MB chat
// payloads. Eliminates nlohmann::ordered_json DOM allocation on `messages` while preserving exact
// RFC-8259 syntax/UTF-8 validation, depth limits, duplicate-key semantics, and schema errors.
class FastJsonScanner {
public:
    explicit FastJsonScanner(std::string_view input) : data_(input.data()), len_(input.size()) {
        // Match nlohmann::json: ignore optional UTF-8 BOM at byte 0.
        if (len_ >= 3u && static_cast<unsigned char>(data_[0]) == 0xEFu &&
            static_cast<unsigned char>(data_[1]) == 0xBBu &&
            static_cast<unsigned char>(data_[2]) == 0xBFu) {
            pos_ = 3u;
        }
    }

    [[noreturn]] static void throw_invalid_json() {
        bad_request("request body is not valid JSON");
    }

    [[noreturn]] static void throw_too_deep() {
        bad_request("request body is nested deeper than " +
                    std::to_string(text::kMaxJsonDepth) + " levels");
    }

    std::size_t pos() const noexcept { return pos_; }
    std::size_t size() const noexcept { return len_; }
    std::string_view slice(std::size_t start, std::size_t end) const noexcept {
        return std::string_view(data_ + start, end - start);
    }

    void skip_ws() noexcept {
        while (pos_ < len_) {
            const char c = data_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool eof() const noexcept { return pos_ >= len_; }

    char peek() const {
        if (pos_ >= len_) throw_invalid_json();
        return data_[pos_];
    }

    void expect(char ch) {
        if (pos_ >= len_ || data_[pos_] != ch) throw_invalid_json();
        ++pos_;
    }

    static std::size_t validate_utf8_seq(const char* p, std::size_t rem) {
        const auto b0 = static_cast<unsigned char>(p[0]);
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (rem < 2u) throw_invalid_json();
            const auto b1 = static_cast<unsigned char>(p[1]);
            if ((b1 & 0xC0u) != 0x80u) throw_invalid_json();
            return 2u;
        }
        if (b0 == 0xE0u) {
            if (rem < 3u) throw_invalid_json();
            const auto b1 = static_cast<unsigned char>(p[1]);
            const auto b2 = static_cast<unsigned char>(p[2]);
            if (b1 < 0xA0u || b1 > 0xBFu || (b2 & 0xC0u) != 0x80u) throw_invalid_json();
            return 3u;
        }
        if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
            if (rem < 3u) throw_invalid_json();
            const auto b1 = static_cast<unsigned char>(p[1]);
            const auto b2 = static_cast<unsigned char>(p[2]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) throw_invalid_json();
            return 3u;
        }
        if (b0 == 0xEDu) {
            if (rem < 3u) throw_invalid_json();
            const auto b1 = static_cast<unsigned char>(p[1]);
            const auto b2 = static_cast<unsigned char>(p[2]);
            if (b1 < 0x80u || b1 > 0x9Fu || (b2 & 0xC0u) != 0x80u) throw_invalid_json();
            return 3u;
        }
        if (b0 == 0xF0u) {
            if (rem < 4u) throw_invalid_json();
            const auto b1 = static_cast<unsigned char>(p[1]);
            const auto b2 = static_cast<unsigned char>(p[2]);
            const auto b3 = static_cast<unsigned char>(p[3]);
            if (b1 < 0x90u || b1 > 0xBFu || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                throw_invalid_json();
            }
            return 4u;
        }
        if (b0 >= 0xF1u && b0 <= 0xF3u) {
            if (rem < 4u) throw_invalid_json();
            const auto b1 = static_cast<unsigned char>(p[1]);
            const auto b2 = static_cast<unsigned char>(p[2]);
            const auto b3 = static_cast<unsigned char>(p[3]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                throw_invalid_json();
            }
            return 4u;
        }
        if (b0 == 0xF4u) {
            if (rem < 4u) throw_invalid_json();
            const auto b1 = static_cast<unsigned char>(p[1]);
            const auto b2 = static_cast<unsigned char>(p[2]);
            const auto b3 = static_cast<unsigned char>(p[3]);
            if (b1 < 0x80u || b1 > 0x8Fu || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                throw_invalid_json();
            }
            return 4u;
        }
        throw_invalid_json();
    }

    static std::uint32_t parse_hex4(const char* p) {
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const auto c = static_cast<unsigned char>(p[i]);
            v <<= 4u;
            if (c >= '0' && c <= '9') v |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<std::uint32_t>(c - 'A' + 10);
            else throw_invalid_json();
        }
        return v;
    }

    static void append_utf8_cp(std::string& out, std::uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    // Fast SIMD/SWAR scan past printable ASCII string bytes (`0x20..0x7F` excluding `"` and `\`).
    void advance_plain_ascii_string_run() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
        const uint8x16_t v_quote = vdupq_n_u8(static_cast<std::uint8_t>('"'));
        const uint8x16_t v_bs    = vdupq_n_u8(static_cast<std::uint8_t>('\\'));
        const uint8x16_t v_ctrl  = vdupq_n_u8(0x20u);
        const uint8x16_t v_hi    = vdupq_n_u8(0x80u);
        while (pos_ + 16u <= len_) {
            const uint8x16_t v = vld1q_u8(reinterpret_cast<const std::uint8_t*>(data_ + pos_));
            const uint8x16_t hit =
                vorrq_u8(vorrq_u8(vceqq_u8(v, v_quote), vceqq_u8(v, v_bs)),
                         vorrq_u8(vcltq_u8(v, v_ctrl), vcgeq_u8(v, v_hi)));
            if (vmaxvq_u8(hit) != 0u) break;
            pos_ += 16u;
        }
#else
        while (pos_ + 8u <= len_) {
            std::uint64_t w = 0;
            std::memcpy(&w, data_ + pos_, 8u);
            if ((w & 0x8080808080808080ULL) != 0ULL) break;
            // Check for any byte < 0x20, == '"', or == '\\' via SWAR has_zero.
            const std::uint64_t q = w ^ 0x2222222222222222ULL;
            const std::uint64_t b = w ^ 0x5C5C5C5C5C5C5C5CULL;
            const std::uint64_t has_q = (q - 0x0101010101010101ULL) & ~q & 0x8080808080808080ULL;
            const std::uint64_t has_b = (b - 0x0101010101010101ULL) & ~b & 0x8080808080808080ULL;
            const std::uint64_t has_c = (w - 0x2020202020202020ULL) & ~w & 0x8080808080808080ULL;
            if ((has_q | has_b | has_c) != 0ULL) break;
            pos_ += 8u;
        }
#endif
        while (pos_ < len_) {
            const auto c = static_cast<unsigned char>(data_[pos_]);
            if (c < 0x20u || c >= 0x80u || c == '"' || c == '\\') break;
            ++pos_;
        }
    }

    template <bool Capture>
    void scan_string_impl(std::string* out) {
        expect('"');
        std::size_t run_start = pos_;
        while (pos_ < len_) {
            advance_plain_ascii_string_run();
            if (pos_ >= len_) throw_invalid_json();
            const auto c = static_cast<unsigned char>(data_[pos_]);
            if (c == '"') {
                if constexpr (Capture) {
                    out->append(data_ + run_start, pos_ - run_start);
                }
                ++pos_;
                return;
            }
            if (c >= 0x80u) {
                const std::size_t seq = validate_utf8_seq(data_ + pos_, len_ - pos_);
                pos_ += seq;
                continue;
            }
            if (c < 0x20u) throw_invalid_json();
            // Backslash escape.
            if constexpr (Capture) {
                out->append(data_ + run_start, pos_ - run_start);
            }
            ++pos_;
            if (pos_ >= len_) throw_invalid_json();
            const char esc = data_[pos_++];
            switch (esc) {
            case '"':  if constexpr (Capture) out->push_back('"'); break;
            case '\\': if constexpr (Capture) out->push_back('\\'); break;
            case '/':  if constexpr (Capture) out->push_back('/'); break;
            case 'b':  if constexpr (Capture) out->push_back('\b'); break;
            case 'f':  if constexpr (Capture) out->push_back('\f'); break;
            case 'n':  if constexpr (Capture) out->push_back('\n'); break;
            case 'r':  if constexpr (Capture) out->push_back('\r'); break;
            case 't':  if constexpr (Capture) out->push_back('\t'); break;
            case 'u': {
                if (len_ - pos_ < 4u) throw_invalid_json();
                std::uint32_t cp = parse_hex4(data_ + pos_);
                pos_ += 4u;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (len_ - pos_ < 6u || data_[pos_] != '\\' || data_[pos_ + 1u] != 'u') {
                        throw_invalid_json();
                    }
                    const std::uint32_t lo = parse_hex4(data_ + pos_ + 2u);
                    if (lo < 0xDC00u || lo > 0xDFFFu) throw_invalid_json();
                    pos_ += 6u;
                    cp = 0x10000u + ((cp - 0xD800u) << 10u) + (lo - 0xDC00u);
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    throw_invalid_json();
                }
                if constexpr (Capture) append_utf8_cp(*out, cp);
                break;
            }
            default:
                throw_invalid_json();
            }
            run_start = pos_;
        }
        throw_invalid_json();
    }

    std::string read_string() {
        std::string out;
        scan_string_impl<true>(&out);
        return out;
    }

    void skip_string() { scan_string_impl<false>(nullptr); }

    bool consume_literal(std::string_view lit) {
        if (len_ - pos_ < lit.size() || std::memcmp(data_ + pos_, lit.data(), lit.size()) != 0) {
            return false;
        }
        pos_ += lit.size();
        return true;
    }

    void skip_number() {
        if (pos_ < len_ && data_[pos_] == '-') ++pos_;
        if (pos_ >= len_) throw_invalid_json();
        if (data_[pos_] == '0') {
            ++pos_;
        } else if (data_[pos_] >= '1' && data_[pos_] <= '9') {
            ++pos_;
            while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        } else {
            throw_invalid_json();
        }
        if (pos_ < len_ && data_[pos_] == '.') {
            ++pos_;
            if (pos_ >= len_ || data_[pos_] < '0' || data_[pos_] > '9') throw_invalid_json();
            while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        }
        if (pos_ < len_ && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < len_ && (data_[pos_] == '+' || data_[pos_] == '-')) ++pos_;
            if (pos_ >= len_ || data_[pos_] < '0' || data_[pos_] > '9') throw_invalid_json();
            while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        }
    }

    void skip_value(std::size_t depth) {
        skip_ws();
        const char c = peek();
        if (c == '"') {
            skip_string();
        } else if (c == '{') {
            if (depth + 1u > text::kMaxJsonDepth) throw_too_deep();
            ++pos_;
            skip_ws();
            if (peek() == '}') {
                ++pos_;
                return;
            }
            while (true) {
                skip_ws();
                skip_string();
                skip_ws();
                expect(':');
                skip_value(depth + 1u);
                skip_ws();
                const char sep = peek();
                if (sep == ',') {
                    ++pos_;
                    continue;
                }
                if (sep == '}') {
                    ++pos_;
                    return;
                }
                throw_invalid_json();
            }
        } else if (c == '[') {
            if (depth + 1u > text::kMaxJsonDepth) throw_too_deep();
            ++pos_;
            skip_ws();
            if (peek() == ']') {
                ++pos_;
                return;
            }
            while (true) {
                skip_value(depth + 1u);
                skip_ws();
                const char sep = peek();
                if (sep == ',') {
                    ++pos_;
                    continue;
                }
                if (sep == ']') {
                    ++pos_;
                    return;
                }
                throw_invalid_json();
            }
        } else if (c == 't') {
            if (!consume_literal("true")) throw_invalid_json();
        } else if (c == 'f') {
            if (!consume_literal("false")) throw_invalid_json();
        } else if (c == 'n') {
            if (!consume_literal("null")) throw_invalid_json();
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            skip_number();
        } else {
            throw_invalid_json();
        }
    }

    Json read_small_json_value(std::size_t depth) {
        skip_ws();
        const std::size_t start = pos_;
        skip_value(depth);
        const std::size_t end = pos_;
        try {
            return Json::parse(slice(start, end));
        } catch (const std::exception&) {
            throw_invalid_json();
        }
    }

private:
    const char* data_ = nullptr;
    std::size_t len_  = 0;
    std::size_t pos_  = 0;
};

enum class RawValKind : std::uint8_t { Missing, Null, Valid, WrongType };

struct RawContentPart {
    bool is_object = false;
    RawValKind type_kind = RawValKind::Missing;
    std::string type;
    RawValKind text_kind = RawValKind::Missing;
    std::string text;
    RawValKind refusal_kind = RawValKind::Missing;
    std::string refusal;
    RawValKind image_url_kind = RawValKind::Missing;  // Valid if string or object w/ string url
    std::string image_url;
    RawValKind url_kind = RawValKind::Missing;
    std::string url;
    RawValKind image_kind = RawValKind::Missing;
    std::string image;
    RawValKind base64_kind = RawValKind::Missing;
    std::string base64;
};

struct RawMessage {
    bool is_object = false;
    RawValKind role_kind = RawValKind::Missing;
    std::string role;
    RawValKind name_kind = RawValKind::Missing;
    std::string name;
    RawValKind content_kind = RawValKind::Missing;
    bool content_is_array = false;
    std::string content_str;
    std::vector<RawContentPart> content_parts;
    RawValKind tool_call_id_kind = RawValKind::Missing;
    std::string tool_call_id;
    RawValKind reasoning_kind = RawValKind::Missing;
    std::string reasoning;
    RawValKind reasoning_content_kind = RawValKind::Missing;
    std::string reasoning_content;
    RawValKind refusal_kind = RawValKind::Missing;
    std::string refusal;
    RawValKind prefix_kind = RawValKind::Missing;
    bool prefix = false;
    // Small auxiliary sub-objects (tool_calls / function_call / audio) delegated to RequestJson.
    Json aux_fields = Json::object();
};

void read_optional_string_field(FastJsonScanner& s, std::size_t depth, RawValKind& kind,
                                std::string& dst) {
    s.skip_ws();
    const char c = s.peek();
    if (c == '"') {
        dst  = s.read_string();
        kind = RawValKind::Valid;
    } else if (c == 'n') {
        if (!s.consume_literal("null")) FastJsonScanner::throw_invalid_json();
        dst.clear();
        kind = RawValKind::Null;
    } else {
        s.skip_value(depth);
        dst.clear();
        kind = RawValKind::WrongType;
    }
}

RawContentPart parse_raw_content_part(FastJsonScanner& s, std::size_t depth) {
    s.skip_ws();
    RawContentPart part;
    if (s.peek() != '{') {
        s.skip_value(depth);
        return part;
    }
    if (depth + 1u > text::kMaxJsonDepth) FastJsonScanner::throw_too_deep();
    part.is_object = true;
    s.expect('{');
    s.skip_ws();
    if (s.peek() == '}') {
        s.expect('}');
        return part;
    }
    while (true) {
        s.skip_ws();
        const std::string key = s.read_string();
        s.skip_ws();
        s.expect(':');
        s.skip_ws();
        if (key == "type") {
            read_optional_string_field(s, depth + 1u, part.type_kind, part.type);
        } else if (key == "text") {
            read_optional_string_field(s, depth + 1u, part.text_kind, part.text);
        } else if (key == "refusal") {
            read_optional_string_field(s, depth + 1u, part.refusal_kind, part.refusal);
        } else if (key == "url") {
            read_optional_string_field(s, depth + 1u, part.url_kind, part.url);
        } else if (key == "image") {
            read_optional_string_field(s, depth + 1u, part.image_kind, part.image);
        } else if (key == "base64") {
            read_optional_string_field(s, depth + 1u, part.base64_kind, part.base64);
        } else if (key == "image_url") {
            const char c = s.peek();
            if (c == '"') {
                part.image_url      = s.read_string();
                part.image_url_kind = RawValKind::Valid;
            } else if (c == '{') {
                if (depth + 2u > text::kMaxJsonDepth) FastJsonScanner::throw_too_deep();
                s.expect('{');
                s.skip_ws();
                RawValKind inner_url_kind = RawValKind::Missing;
                std::string inner_url;
                if (s.peek() != '}') {
                    while (true) {
                        s.skip_ws();
                        const std::string ik = s.read_string();
                        s.skip_ws();
                        s.expect(':');
                        s.skip_ws();
                        if (ik == "url") {
                            read_optional_string_field(s, depth + 2u, inner_url_kind, inner_url);
                        } else {
                            s.skip_value(depth + 2u);
                        }
                        s.skip_ws();
                        if (s.peek() == ',') {
                            s.expect(',');
                            continue;
                        }
                        break;
                    }
                }
                s.expect('}');
                if (inner_url_kind == RawValKind::Valid) {
                    part.image_url      = std::move(inner_url);
                    part.image_url_kind = RawValKind::Valid;
                } else {
                    part.image_url.clear();
                    part.image_url_kind = RawValKind::WrongType;
                }
            } else {
                s.skip_value(depth + 1u);
                part.image_url.clear();
                part.image_url_kind = RawValKind::WrongType;
            }
        } else {
            s.skip_value(depth + 1u);
        }
        s.skip_ws();
        if (s.peek() == ',') {
            s.expect(',');
            continue;
        }
        s.expect('}');
        break;
    }
    return part;
}

RawMessage parse_raw_message(FastJsonScanner& s, std::size_t depth) {
    s.skip_ws();
    RawMessage m;
    if (s.peek() != '{') {
        s.skip_value(depth);
        return m;
    }
    if (depth + 1u > text::kMaxJsonDepth) FastJsonScanner::throw_too_deep();
    m.is_object = true;
    s.expect('{');
    s.skip_ws();
    if (s.peek() == '}') {
        s.expect('}');
        return m;
    }
    while (true) {
        s.skip_ws();
        const std::string key = s.read_string();
        s.skip_ws();
        s.expect(':');
        s.skip_ws();
        if (key == "role") {
            read_optional_string_field(s, depth + 1u, m.role_kind, m.role);
        } else if (key == "name") {
            read_optional_string_field(s, depth + 1u, m.name_kind, m.name);
        } else if (key == "tool_call_id") {
            read_optional_string_field(s, depth + 1u, m.tool_call_id_kind, m.tool_call_id);
        } else if (key == "reasoning") {
            read_optional_string_field(s, depth + 1u, m.reasoning_kind, m.reasoning);
        } else if (key == "reasoning_content") {
            read_optional_string_field(s, depth + 1u, m.reasoning_content_kind, m.reasoning_content);
        } else if (key == "refusal") {
            read_optional_string_field(s, depth + 1u, m.refusal_kind, m.refusal);
        } else if (key == "prefix") {
            const char c = s.peek();
            if (c == 't') {
                if (!s.consume_literal("true")) FastJsonScanner::throw_invalid_json();
                m.prefix      = true;
                m.prefix_kind = RawValKind::Valid;
            } else if (c == 'f') {
                if (!s.consume_literal("false")) FastJsonScanner::throw_invalid_json();
                m.prefix      = false;
                m.prefix_kind = RawValKind::Valid;
            } else if (c == 'n') {
                if (!s.consume_literal("null")) FastJsonScanner::throw_invalid_json();
                m.prefix      = false;
                m.prefix_kind = RawValKind::Null;
            } else {
                s.skip_value(depth + 1u);
                m.prefix      = false;
                m.prefix_kind = RawValKind::WrongType;
            }
        } else if (key == "content") {
            m.content_str.clear();
            m.content_parts.clear();
            m.content_is_array = false;
            const char c       = s.peek();
            if (c == '"') {
                m.content_str  = s.read_string();
                m.content_kind = RawValKind::Valid;
            } else if (c == '[') {
                if (depth + 2u > text::kMaxJsonDepth) FastJsonScanner::throw_too_deep();
                m.content_is_array = true;
                m.content_kind     = RawValKind::Valid;
                s.expect('[');
                s.skip_ws();
                if (s.peek() != ']') {
                    while (true) {
                        m.content_parts.push_back(parse_raw_content_part(s, depth + 2u));
                        s.skip_ws();
                        if (s.peek() == ',') {
                            s.expect(',');
                            continue;
                        }
                        break;
                    }
                }
                s.expect(']');
            } else if (c == 'n') {
                if (!s.consume_literal("null")) FastJsonScanner::throw_invalid_json();
                m.content_kind = RawValKind::Null;
            } else {
                s.skip_value(depth + 1u);
                m.content_kind = RawValKind::WrongType;
            }
        } else if (key == "tool_calls" || key == "function_call" || key == "audio") {
            m.aux_fields[key] = s.read_small_json_value(depth + 1u);
        } else {
            s.skip_value(depth + 1u);
        }
        s.skip_ws();
        if (s.peek() == ',') {
            s.expect(',');
            continue;
        }
        s.expect('}');
        break;
    }
    return m;
}

void materialize_raw_content(RawMessage& m, ChatTurn& turn, std::size_t index) {
    if (m.content_kind != RawValKind::Valid) {
        bad_request("message " + std::to_string(index) + " content must be a string or array",
                    "messages");
    }
    if (!m.content_is_array) {
        turn.content.push_back(
            ContentPart{.text = std::move(m.content_str), .type_raw = "text"});
        return;
    }
    for (RawContentPart& part : m.content_parts) {
        if (!part.is_object || part.type_kind != RawValKind::Valid) {
            bad_request("message content parts must contain a string type", "messages");
        }
        ContentPart parsed;
        parsed.type_raw = part.type;
        if (part.type == "text") {
            if (part.text_kind != RawValKind::Valid) {
                bad_request("text content part must contain a string text", "messages");
            }
            parsed.text = std::move(part.text);
        } else if (part.type == "refusal") {
            if (turn.role != ChatRole::Assistant) {
                bad_request("refusal content is only valid on assistant messages", "messages");
            }
            if (part.refusal_kind != RawValKind::Valid) {
                bad_request("refusal content part must contain a string refusal", "messages");
            }
            parsed.text = std::move(part.refusal);
        } else if (part.type == "image_url" || part.type == "image") {
            std::string url;
            if (part.image_url_kind != RawValKind::Missing) {
                if (part.image_url_kind != RawValKind::Valid) {
                    bad_request("image_url content part must contain a string image_url.url",
                                "messages");
                }
                url = std::move(part.image_url);
            } else if (part.url_kind == RawValKind::Valid) {
                url = std::move(part.url);
            } else if (part.image_kind == RawValKind::Valid) {
                url = std::move(part.image);
            } else if (part.base64_kind == RawValKind::Valid) {
                url = "data:image/png;base64," + part.base64;
            } else {
                bad_request("image content part must contain image_url.url, url, image, or base64",
                            "messages");
            }
            if (url.empty()) {
                bad_request("image_url must not be empty", "messages");
            }
            parsed.is_image  = true;
            parsed.image_url = std::move(url);
        } else if (part.type == "video_url" || part.type == "input_audio") {
            bad_request("content type '" + part.type +
                            "' is not supported by chonkengine (supported: text, image_url)",
                        "messages", "modality_not_supported");
        } else {
            bad_request("content type '" + part.type + "' is not supported", "messages",
                        "modality_not_supported");
        }
        turn.content.push_back(std::move(parsed));
    }
}

ChatTurn materialize_raw_message(RawMessage& m, std::size_t index) {
    if (!m.is_object || m.role_kind != RawValKind::Valid) {
        bad_request("message " + std::to_string(index) + " must be an object with a string role",
                    "messages");
    }
    const bool legacy_function = (m.role == "function");
    const ChatRole role        = legacy_function ? ChatRole::Tool : parse_message_role(m.role);

    // validate_message_name
    if (m.name_kind != RawValKind::Missing && m.name_kind != RawValKind::Null) {
        if (m.name_kind != RawValKind::Valid) {
            bad_request("message name must be a string", "messages");
        }
        if (!m.name.empty() && role != ChatRole::Tool) {
            bad_request("a non-empty message name changes participant identity, which chonkengine's chat "
                        "template cannot represent",
                        "messages", "message_name_not_supported");
        }
    }
    if (legacy_function) {
        if (m.name_kind != RawValKind::Valid) {
            bad_request("function name must be a string", "messages");
        }
        if (!valid_tool_name(m.name, 64)) {
            bad_request("function name must match [A-Za-z0-9_-]{1,64}", "messages");
        }
    }

    // validate_non_assistant_fields
    if (role != ChatRole::Assistant) {
        if (m.aux_fields.contains("function_call") && !m.aux_fields.at("function_call").is_null()) {
            bad_request("function_call is only valid on assistant messages", "messages");
        }
        auto check_non_asst_reason = [&](RawValKind k, const std::string& v, const char* key) {
            if (k == RawValKind::Missing || k == RawValKind::Null) return;
            if (k != RawValKind::Valid) bad_request(std::string(key) + " must be a string", "messages");
            if (!v.empty()) {
                bad_request(std::string(key) + " is only valid on assistant messages", "messages");
            }
        };
        check_non_asst_reason(m.reasoning_kind, m.reasoning, "reasoning");
        check_non_asst_reason(m.reasoning_content_kind, m.reasoning_content, "reasoning_content");
    }

    if (role == ChatRole::Tool) {
        if (m.aux_fields.contains("tool_calls") && !m.aux_fields.at("tool_calls").is_null()) {
            if (!m.aux_fields.at("tool_calls").is_array()) {
                bad_request("tool_calls must be an array", "messages");
            }
            if (!m.aux_fields.at("tool_calls").empty()) {
                bad_request("tool messages cannot contain tool_calls", "messages");
            }
        }
        if (!legacy_function && m.tool_call_id_kind != RawValKind::Valid) {
            bad_request("tool messages must contain a string tool_call_id", "messages");
        }
        if (m.tool_call_id_kind == RawValKind::WrongType) {
            bad_request("tool_call_id must be a string", "messages");
        }
        if (m.content_kind == RawValKind::Missing || m.content_kind == RawValKind::Null) {
            bad_request("tool messages must contain content", "messages");
        }
        ChatTurn turn;
        turn.role = ChatRole::Tool;
        if (m.tool_call_id_kind == RawValKind::Valid) {
            turn.tool_call_id = std::move(m.tool_call_id);
        }
        materialize_raw_content(m, turn, index);
        return turn;
    }

    // validate_non_tool_call_id
    if (m.tool_call_id_kind != RawValKind::Missing && m.tool_call_id_kind != RawValKind::Null) {
        if (m.tool_call_id_kind != RawValKind::Valid) {
            bad_request("tool_call_id must be a string", "messages");
        }
        if (!m.tool_call_id.empty()) {
            bad_request("a non-empty tool_call_id is only valid on tool messages", "messages");
        }
    }

    if (role == ChatRole::Assistant) {
        if (m.aux_fields.contains("audio") && !m.aux_fields.at("audio").is_null()) {
            bad_request("assistant audio history requires resolving a previous audio response, which "
                        "chonkengine cannot provide",
                        "messages", "assistant_history_not_supported");
        }
        ChatTurn turn;
        turn.role       = ChatRole::Assistant;
        turn.tool_calls = parse_assistant_tool_calls(m.aux_fields, index);
        if (std::optional<ToolCall> legacy_call =
                parse_legacy_assistant_function_call(m.aux_fields, index)) {
            turn.tool_calls.insert(turn.tool_calls.begin(), std::move(*legacy_call));
        }
        auto check_asst_reason = [&](RawValKind k, std::string& v,
                                     const char* key) -> std::optional<std::string> {
            if (k == RawValKind::Missing || k == RawValKind::Null) return std::nullopt;
            if (k != RawValKind::Valid) {
                bad_request("assistant message " + std::to_string(index) + " " + key +
                                " must be a string",
                            "messages");
            }
            if (v.empty()) return std::nullopt;
            return std::move(v);
        };
        std::optional<std::string> r_content =
            check_asst_reason(m.reasoning_content_kind, m.reasoning_content, "reasoning_content");
        std::optional<std::string> r_plain =
            check_asst_reason(m.reasoning_kind, m.reasoning, "reasoning");
        if (r_content && r_plain && *r_content != *r_plain) {
            bad_request("conflicting assistant reasoning and reasoning_content values", "messages",
                        "conflicting_template_option");
        }
        if (m.content_kind != RawValKind::Missing && m.content_kind != RawValKind::Null) {
            materialize_raw_content(m, turn, index);
        }
        if (m.refusal_kind != RawValKind::Missing && m.refusal_kind != RawValKind::Null) {
            if (m.refusal_kind != RawValKind::Valid) {
                bad_request("assistant refusal must be a string", "messages");
            }
            if (!m.refusal.empty()) {
                turn.content.push_back(
                    ContentPart{.text = std::move(m.refusal), .type_raw = "refusal"});
            }
        }
        if (r_plain) turn.reasoning_content = std::move(*r_plain);
        else if (r_content) turn.reasoning_content = std::move(*r_content);
        return turn;
    }

    // Regular message (System / Developer / User).
    if (m.aux_fields.contains("tool_calls") && !m.aux_fields.at("tool_calls").is_null()) {
        if (!m.aux_fields.at("tool_calls").is_array()) {
            bad_request("tool_calls must be an array", "messages");
        }
        if (!m.aux_fields.at("tool_calls").empty()) {
            bad_request("non-empty tool_calls are only valid on assistant messages", "messages");
        }
    }
    if (m.content_kind == RawValKind::Missing || m.content_kind == RawValKind::Null) {
        bad_request("message " + std::to_string(index) + " must have content", "messages");
    }
    ChatTurn turn;
    turn.role = role;
    materialize_raw_content(m, turn, index);
    return turn;
}

StreamParsedMessages parse_messages_streaming(FastJsonScanner& s, std::size_t depth) {
    StreamParsedMessages res;
    res.present = true;
    s.skip_ws();
    if (s.peek() != '[') {
        s.skip_value(depth);
        res.not_array = true;
        return res;
    }
    if (depth + 1u > text::kMaxJsonDepth) FastJsonScanner::throw_too_deep();
    s.expect('[');
    s.skip_ws();
    std::vector<RawMessage> raw_msgs;
    if (s.peek() != ']') {
        while (true) {
            raw_msgs.push_back(parse_raw_message(s, depth + 1u));
            s.skip_ws();
            if (s.peek() == ',') {
                s.expect(',');
                continue;
            }
            break;
        }
    }
    s.expect(']');

    if (raw_msgs.empty()) {
        res.not_array = true;
        return res;
    }

    try {
        res.turns.reserve(raw_msgs.size());
        for (std::size_t idx = 0; idx < raw_msgs.size(); ++idx) {
            RawMessage& m = raw_msgs[idx];
            ChatTurn turn = materialize_raw_message(m, idx);
            if (m.prefix_kind != RawValKind::Missing && m.prefix_kind != RawValKind::Null) {
                if (m.prefix_kind != RawValKind::Valid) {
                    bad_request("message prefix must be a boolean", "messages");
                }
                if (m.prefix) {
                    if (turn.role != ChatRole::Assistant || idx + 1u != raw_msgs.size()) {
                        bad_request("prefix=true is only valid on the final assistant message",
                                    "messages");
                    }
                    res.prefix_continue = true;
                }
            }
            res.turns.push_back(std::move(turn));
        }
    } catch (const ApiException& ex) {
        res.deferred_error = ex.error();
    }
    return res;
}

OpenAIChatRequest parse_chat_completion_envelope(const Json& body, const RequestLimits& limits,
                                                 StreamParsedMessages* streamed_messages) {
    require_object(body, "request body must be a JSON object");
    validate_standard_output_controls(body);
    validate_constrained_decoding_extensions(body);
    validate_compatibility_hints(body);

    OpenAIChatRequest output;
    if (!body.contains("model") || !body.at("model").is_string() ||
        body.at("model").get<std::string>().empty()) {
        bad_request("missing required field: model", "model");
    }
    output.model = body.at("model").get<std::string>();

    parse_tools(body, output.generation);
    parse_tool_choice(body, output.generation);
    const bool allow_parallel_tool_calls = parse_parallel_tool_calls(body);
    if (streamed_messages != nullptr) {
        if (!streamed_messages->present) {
            bad_request("missing required field: messages", "messages");
        }
        if (streamed_messages->not_array) {
            bad_request("messages must be a non-empty array", "messages");
        }
        if (streamed_messages->deferred_error.has_value()) {
            throw ApiException(*streamed_messages->deferred_error);
        }
        output.generation.messages = std::move(streamed_messages->turns);
        if (streamed_messages->prefix_continue) {
            output.generation.continue_final_message = true;
        }
    } else {
        parse_messages(body, output.generation);
    }
    if (get_bool(body, "continue_final_message", false)) {
        if (output.generation.messages.empty() ||
            output.generation.messages.back().role != ChatRole::Assistant) {
            bad_request("continue_final_message=true requires the final message to be an assistant",
                        "continue_final_message");
        }
        output.generation.continue_final_message = true;
    }
    parse_stop(body, output.generation);
    parse_sampling(body, output.generation);
    parse_stream_options(body, output);
    parse_response_observations(body, output);
    parse_output_limit(body, limits, output);
    parse_response_format(body, output.generation);
    try {
        text::validate_output_constraints(output.generation.tool_choice.mode == ToolChoiceMode::Required,
                                          output.generation.response_format);
    } catch (const RequestError& error) {
        bad_request(error.what(), "response_format", "invalid_request");
    }
    parse_reasoning_effort(body, output.generation);
    const TemplateOptions template_options      = parse_template_options(body);
    output.generation.enable_thinking           = template_options.enable_thinking;
    output.generation.preserve_thinking         = template_options.preserve_thinking;
    output.generation.thinking_budget           = template_options.thinking_budget;
    if (!allow_parallel_tool_calls && output.generation.uses_tools()) {
        Json kwargs = template_options.kwargs_json.empty()
                          ? Json::object()
                          : Json::parse(template_options.kwargs_json);
        kwargs["parallel_tool_calls"] = false;
        output.generation.chat_template_kwargs_json = kwargs.dump();
    } else {
        output.generation.chat_template_kwargs_json = template_options.kwargs_json;
    }
    return output;
}

} // namespace

OpenAIChatRequest parse_chat_completion_request(const Json& body, const RequestLimits& limits) {
    return parse_chat_completion_envelope(body, limits, nullptr);
}

OpenAIChatRequest parse_chat_completion_request_raw(std::string_view raw_json,
                                                    const RequestLimits& limits) {
    FastJsonScanner scanner(raw_json);
    scanner.skip_ws();
    if (scanner.eof()) FastJsonScanner::throw_invalid_json();
    if (scanner.peek() != '{') {
        // Validate strict JSON + depth first so invalid JSON reports "not valid JSON" and valid
        // non-objects report "request body must be a JSON object" (exact parity with DOM path).
        scanner.skip_value(0u);
        scanner.skip_ws();
        if (!scanner.eof()) FastJsonScanner::throw_invalid_json();
        bad_request("request body must be a JSON object");
    }

    scanner.expect('{');
    scanner.skip_ws();

    Json envelope = Json::object();
    StreamParsedMessages streamed_messages;
    if (scanner.peek() != '}') {
        while (true) {
            scanner.skip_ws();
            const std::string key = scanner.read_string();
            scanner.skip_ws();
            scanner.expect(':');
            scanner.skip_ws();
            if (key == "messages") {
                streamed_messages = parse_messages_streaming(scanner, 1u);
            } else {
                envelope[key] = scanner.read_small_json_value(1u);
            }
            scanner.skip_ws();
            if (scanner.peek() == ',') {
                scanner.expect(',');
                continue;
            }
            break;
        }
    }
    scanner.expect('}');
    scanner.skip_ws();
    if (!scanner.eof()) FastJsonScanner::throw_invalid_json();

    return parse_chat_completion_envelope(envelope, limits, &streamed_messages);
}

} // namespace chonkengine::serve
