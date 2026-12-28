// Modified for chonkengine from cinference:src/serve/translate.cpp @ 383e5db. See NOTICE.
// chonkengine changes: text-only message lowering, no cache markers/media/continuation.
#include "serve/translate.h"
#include "serve/request_json.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace chonkengine::serve {
namespace {

[[noreturn]] void invalid_sampling(std::string message, std::string param) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    throw ApiException(std::move(error));
}

[[noreturn]] void invalid_prompt_option(std::string message, std::string param, std::string code) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    throw ApiException(std::move(error));
}

chonkengine::SamplingOverrides resolve_sampling_overrides(const SamplingParams& request,
                                                     const ServeOptions& server) {
    chonkengine::SamplingOverrides sampling = server.sampling_overrides;
    if (request.temperature) { sampling.temperature = static_cast<float>(*request.temperature); }
    if (request.top_p) { sampling.top_p = static_cast<float>(*request.top_p); }
    if (request.min_p) { sampling.min_p = static_cast<float>(*request.min_p); }
    if (request.top_k) { sampling.top_k = static_cast<std::int32_t>(*request.top_k); }
    if (request.repetition_penalty) sampling.repetition_penalty = static_cast<float>(*request.repetition_penalty);
    if (request.presence_penalty) {
        sampling.presence_penalty = static_cast<float>(*request.presence_penalty);
    }
    if (request.frequency_penalty) {
        sampling.frequency_penalty = static_cast<float>(*request.frequency_penalty);
    }
    if (request.seed) sampling.seed = *request.seed;

    const auto finite = [](const std::optional<float>& value) {
        return !value || std::isfinite(*value);
    };
    if (!finite(sampling.temperature) || !finite(sampling.top_p) || !finite(sampling.min_p) ||
        !finite(sampling.presence_penalty) || !finite(sampling.frequency_penalty)) {
        invalid_sampling("sampling parameters must be finite", "sampling");
    }
    if (sampling.temperature && (*sampling.temperature < 0.0F || *sampling.temperature > 2.0F)) {
        invalid_sampling("temperature must be in [0,2]", "temperature");
    }
    if (sampling.top_p && (*sampling.top_p < 0.0F || *sampling.top_p > 1.0F)) {
        invalid_sampling("top_p must be in [0,1]", "top_p");
    }
    if (sampling.top_k) {
        if (*sampling.top_k == -1) {
            sampling.top_k = 0;  // vLLM/SGLang convention: -1 disables top_k filtering
        } else if (*sampling.top_k < 0 || *sampling.top_k > 128) {
            invalid_sampling("top_k must be in [0,128] or -1", "top_k");
        }
    }
    if (sampling.min_p && (*sampling.min_p < 0.0F || *sampling.min_p > 1.0F)) {
        invalid_sampling("min_p must be in [0,1]", "min_p");
    }
    if (sampling.presence_penalty &&
        (*sampling.presence_penalty < -2.0F || *sampling.presence_penalty > 2.0F)) {
        invalid_sampling("presence_penalty must be in [-2,2]", "presence_penalty");
    }
    if (sampling.repetition_penalty && (!std::isfinite(*sampling.repetition_penalty) || *sampling.repetition_penalty <= 0.0F)) {
        invalid_sampling("repetition_penalty must be finite and positive", "repetition_penalty");
    }
    if (sampling.frequency_penalty &&
        (*sampling.frequency_penalty < -2.0F || *sampling.frequency_penalty > 2.0F)) {
        invalid_sampling("frequency_penalty must be in [-2,2]", "frequency_penalty");
    }
    if (server.greedy) { sampling.temperature = 0.0F; }
    return sampling;
}

std::string render_tool_definition(const ToolDefinition& tool) {
    using Json  = RequestJson;
    Json schema = Json::parse(tool.input_schema_json);
    // Match official mistral-common InstructTokenizerV15._encode_available_tools:
    //   tool.model_dump(exclude={"function": {"strict": True}})
    // Pydantic Function field order is name, description, parameters (and strict is excluded).
    Json function = Json::object();
    function["name"]        = tool.name;
    function["description"] = tool.description;
    function["parameters"]  = std::move(schema);
    return Json{{"type", "function"}, {"function", std::move(function)}}.dump();
}

} // namespace

ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& request,
                                                 const ServeOptions& server) {
    using Json  = RequestJson;
    Json kwargs = request.chat_template_kwargs_json.empty()
                      ? Json::object()
                      : Json::parse(request.chat_template_kwargs_json);
    if (!kwargs.is_object())
        invalid_prompt_option("chat_template_kwargs must be an object", "chat_template_kwargs",
                              "invalid_template_option");
    auto merge_boolean = [&](const char* key, std::optional<bool> typed) {
        if (!kwargs.contains(key) || kwargs[key].is_null()) {
            kwargs.erase(key);
            return typed;
        }
        if (!kwargs[key].is_boolean())
            invalid_prompt_option(std::string(key) + " must be a boolean", key,
                                  "invalid_template_option");
        const bool nested = kwargs[key].get<bool>();
        if (typed && *typed != nested)
            invalid_prompt_option(std::string("conflicting ") + key + " values", key,
                                  "conflicting_template_option");
        kwargs.erase(key);
        return std::optional<bool>(nested);
    };
    auto thinking = merge_boolean("enable_thinking", request.enable_thinking);
    auto preserve = merge_boolean("preserve_thinking", request.preserve_thinking);
    auto effort   = request.reasoning_effort;
    if (kwargs.contains("reasoning_effort") && !kwargs["reasoning_effort"].is_null()) {
        if (!kwargs["reasoning_effort"].is_string())
            invalid_prompt_option("reasoning_effort must be a string", "reasoning_effort",
                                  "invalid_template_option");
        const auto nested =
            parse_reasoning_effort(kwargs["reasoning_effort"].get<std::string>());
        if (!nested)
            invalid_prompt_option("invalid reasoning_effort", "reasoning_effort",
                                  "invalid_template_option");
        if (effort && effort != nested)
            invalid_prompt_option("conflicting reasoning_effort values", "reasoning_effort",
                                  "conflicting_template_option");
        effort = nested;
    }
    kwargs.erase("reasoning_effort");
    ResolvedPromptSemantics result{
        .enable_thinking           = thinking ? thinking : server.enable_thinking,
        .reasoning_effort          = server.default_reasoning_effort,
        .preserve_thinking         = preserve ? preserve : server.preserve_thinking,
        .strict_reasoning_effort   = server.strict_reasoning_effort,
        .disallow_thinking         = false,
        .chat_template_kwargs_json = kwargs.dump(),
    };
    if (effort) {
        const bool enables = *effort != chonkengine::ReasoningEffort::None;
        if (thinking && *thinking != enables)
            invalid_prompt_option("reasoning effort conflicts with enable_thinking",
                                  "reasoning_effort", "conflicting_template_option");
        // A request effort overrides the server's thinking default.
        result.enable_thinking   = enables;
        result.reasoning_effort  = *effort;
        result.disallow_thinking = !enables;
    } else if (result.enable_thinking == false) {
        // --no-thinking or enable_thinking=false: suppress opening [THINK] on step 0 while
        // encoding valid "low" reasoning_effort into [MODEL_SETTINGS] so server warmup and
        // non-thinking calls never fail with HTTP 400.
        result.disallow_thinking = true;
        result.reasoning_effort  = chonkengine::ReasoningEffort::Low;
    }
    return result;
}

chonkengine::PromptInput to_prompt_input(const GenerationRequest& request,
                                    const ResolvedPromptSemantics& semantics) {
    chonkengine::PromptInput input;
    input.messages.reserve(request.messages.size());
    for (std::size_t turn_index = 0; turn_index < request.messages.size(); ++turn_index) {
        const ChatTurn& turn = request.messages[turn_index];
        chonkengine::ChatMessage message;
        message.role              = turn.role;
        message.reasoning_content = turn.reasoning_content;
        message.tool_call_id      = turn.tool_call_id;
        message.tool_calls.reserve(turn.tool_calls.size());
        for (const ToolCall& call : turn.tool_calls) {
            message.tool_calls.push_back(chonkengine::ToolCall{call.id, call.name, call.arguments_json});
        }

        bool has_images = false;
        for (const ContentPart& part : turn.content) {
            if (part.is_image) {
                has_images = true;
                break;
            }
        }
        if (has_images) {
            message.parts.reserve(turn.content.size());
            for (const ContentPart& part : turn.content) {
                if (part.is_image) {
                    message.parts.push_back(chonkengine::MessagePart{
                        .kind      = chonkengine::MessagePart::Kind::ImageUrl,
                        .image_url = part.image_url,
                    });
                } else {
                    message.parts.push_back(chonkengine::MessagePart{
                        .kind = chonkengine::MessagePart::Kind::Text,
                        .text = part.text,
                    });
                }
            }
        } else {
            // Text parts concatenate in order (OpenAI content arrays carry no separators).
            if (turn.content.size() == 1u) {
                message.content = turn.content[0].text;
            } else {
                std::size_t total = 0;
                for (const ContentPart& part : turn.content) total += part.text.size();
                message.content.reserve(total);
                for (const ContentPart& part : turn.content) message.content.append(part.text);
            }
        }
        input.messages.push_back(std::move(message));
    }

    input.options.reasoning_effort        = semantics.reasoning_effort;
    input.options.strict_reasoning_effort = semantics.strict_reasoning_effort;
    input.options.preserve_thinking       = semantics.preserve_thinking.value_or(true);
    input.options.continue_final_message  = request.continue_final_message;
    input.options.response_format         = request.response_format;
    // Tools are rendered for tool_choice "none" too, so the prompt prefix matches the tool rounds.
    input.options.tool_jsons.reserve(request.tools.size());
    for (const ToolDefinition& tool : request.tools) {
        input.options.tool_jsons.push_back(render_tool_definition(tool));
    }
    return input;
}

chonkengine::PromptInput to_prompt_input(GenerationRequest&& request,
                                         const ResolvedPromptSemantics& semantics) {
    chonkengine::PromptInput input;
    input.messages.reserve(request.messages.size());
    for (ChatTurn& turn : request.messages) {
        chonkengine::ChatMessage message;
        message.role              = turn.role;
        message.reasoning_content = std::move(turn.reasoning_content);
        message.tool_call_id      = std::move(turn.tool_call_id);
        message.tool_calls.reserve(turn.tool_calls.size());
        for (ToolCall& call : turn.tool_calls) {
            message.tool_calls.push_back(chonkengine::ToolCall{
                std::move(call.id), std::move(call.name), std::move(call.arguments_json)});
        }

        bool has_images = false;
        for (const ContentPart& part : turn.content) {
            if (part.is_image) {
                has_images = true;
                break;
            }
        }
        if (has_images) {
            message.parts.reserve(turn.content.size());
            for (ContentPart& part : turn.content) {
                if (part.is_image) {
                    message.parts.push_back(chonkengine::MessagePart{
                        .kind      = chonkengine::MessagePart::Kind::ImageUrl,
                        .image_url = std::move(part.image_url),
                    });
                } else {
                    message.parts.push_back(chonkengine::MessagePart{
                        .kind = chonkengine::MessagePart::Kind::Text,
                        .text = std::move(part.text),
                    });
                }
            }
        } else if (turn.content.size() == 1u) {
            // Single text part (99.9% of OpenAI chat requests): zero-copy move of multi-MB prompt!
            message.content = std::move(turn.content[0].text);
        } else if (!turn.content.empty()) {
            std::size_t total = 0;
            for (const ContentPart& part : turn.content) total += part.text.size();
            message.content.reserve(total);
            for (const ContentPart& part : turn.content) message.content.append(part.text);
        }
        input.messages.push_back(std::move(message));
    }

    input.options.reasoning_effort        = semantics.reasoning_effort;
    input.options.strict_reasoning_effort = semantics.strict_reasoning_effort;
    input.options.preserve_thinking       = semantics.preserve_thinking.value_or(true);
    input.options.continue_final_message  = request.continue_final_message;
    input.options.response_format         = std::move(request.response_format);
    input.options.tool_jsons.reserve(request.tools.size());
    for (const ToolDefinition& tool : request.tools) {
        input.options.tool_jsons.push_back(render_tool_definition(tool));
    }
    return input;
}

chonkengine::RequestOptions to_request_options(const GenerationRequest& request,
                                          const ServeOptions& server,
                                          const ResolvedPromptSemantics& semantics) {
    chonkengine::RequestOptions options;
    options.execution.requested_output_tokens = static_cast<std::uint32_t>(request.max_tokens);
    options.execution.allow_prefix_reuse      = true;
    if (request.thinking_budget && semantics.disallow_thinking) {
        invalid_prompt_option("thinking_budget requires thinking to be enabled", "thinking_budget",
                              "conflicting_template_option");
    }
    if (!semantics.disallow_thinking) {
        options.execution.thinking.budget =
            request.thinking_budget ? request.thinking_budget : server.default_thinking_budget;
    }
    options.execution.response_format      = request.response_format;
    options.execution.sampling             = resolve_sampling_overrides(request.sampling, server);
    options.output.require_tool_call       = request.tool_choice.mode == ToolChoiceMode::Required;
    options.output.parse_tool_calls        = request.tool_choice.mode != ToolChoiceMode::None;
    options.output.disallow_thinking       = semantics.disallow_thinking;
    options.output.disallow_tool_calls     =
        (request.tool_choice.mode == ToolChoiceMode::None) &&
        (!request.tools.empty() || request.has_tool_history());
    options.output.forced_tool_name        = request.tool_choice.forced_function_name;
    options.output.allowed_tool_names      = request.tool_choice.allowed_tool_names;
    options.output.raw                     = false;
    // OutputSession whitelists [TOOL_CALLS]/[ARGS]/[CALL_ID] automatically when parse_tool_calls
    // is true; setting preserve_special_tokens=true would leak stray control tokens into output.
    options.output.preserve_special_tokens = false;
    options.output.tool_name_max_length = static_cast<std::uint32_t>(request.tool_name_max_length);
    options.stop.strings.reserve(request.stop_strings.size() *
                                 (request.stop_strings_apply_to_reasoning ? 2U : 1U));
    for (const std::string& stop : request.stop_strings) {
        if (!stop.empty()) {
            options.stop.strings.push_back(
                chonkengine::StopString{.text              = stop,
                                   .channel           = chonkengine::OutputChannel::Content,
                                   .include_in_output = false});
            if (request.stop_strings_apply_to_reasoning) {
                options.stop.strings.push_back(
                    chonkengine::StopString{.text              = stop,
                                       .channel           = chonkengine::OutputChannel::Reasoning,
                                       .include_in_output = false});
            }
        }
    }
    return options;
}

} // namespace chonkengine::serve
