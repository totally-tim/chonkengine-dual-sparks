// Limits on untrusted JSON nesting, plus request translation and prompt rendering for tool_choice. tool_choice "none" must render the
// same prompt as "auto" (so the KV prefix cache matches the earlier tool rounds) while returning
// no tool calls.
#include "core/model_dims.h"
#include "serve/http_transport.h"
#include "serve/openai_chat.h"
#include "serve/serve_options.h"
#include "serve/translate.h"
#include "text/chat_template.h"
#include "text/frontend.h"
#include "text/json_depth.h"
#include "text/structured_output.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace chonkengine;
using namespace chonkengine::serve;
using Json = RequestJson;

#define REQUIRE(cond)                                                                           \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << "FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n";     \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

// The final round of a tool loop: the call and its result are in the history.
Json final_round_body(const char* tool_choice) {
    Json body = {
        {"model", "mistral-5-nano"},
        {"messages",
         Json::array({
             {{"role", "system"}, {"content", "Be brief."}},
             {{"role", "user"}, {"content", "Weather in Paris?"}},
             {{"role", "assistant"},
              {"content", ""},
              {"tool_calls",
               Json::array({{{"id", "call00001"},
                             {"type", "function"},
                             {"function",
                              {{"name", "get_weather"}, {"arguments", R"({"city":"Paris"})"}}}}})}},
             {{"role", "tool"}, {"tool_call_id", "call00001"}, {"content", "18 C, sunny"}},
         })},
    };
    if (tool_choice != nullptr) {
        body["tools"] = Json::array({{{"type", "function"},
                                      {"function",
                                       {{"name", "get_weather"},
                                        {"description", "Current weather for a city."},
                                        {"parameters",
                                         {{"type", "object"},
                                          {"properties", {{"city", {{"type", "string"}}}}},
                                          {"required", Json::array({"city"})}}}}}}});
        body["tool_choice"] = tool_choice;
    }
    return body;
}

struct Translated {
    PromptInput input;
    RequestOptions options;
};

Translated translate(const Json& body) {
    const OpenAIChatRequest request = parse_chat_completion_request(body, RequestLimits{});
    const ServeOptions server;
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request.generation, server);
    return Translated{
        .input   = to_prompt_input(request.generation, semantics),
        .options = to_request_options(request.generation, server, semantics),
    };
}

void test_tool_choice_none_translation(const Translated& with_auto, const Translated& with_none,
                                       const Translated& without_tools) {
    REQUIRE(with_auto.input.options.tool_jsons.size() == 1);
    REQUIRE(with_none.input.options.tool_jsons == with_auto.input.options.tool_jsons);
    REQUIRE(without_tools.input.options.tool_jsons.empty());

    REQUIRE(with_auto.options.output.parse_tool_calls);
    REQUIRE(!with_none.options.output.parse_tool_calls);
    REQUIRE(!with_none.options.output.require_tool_call);
    // Tool history keeps special tokens visible in both modes.
    REQUIRE(with_auto.options.output.preserve_special_tokens);
    REQUIRE(with_none.options.output.preserve_special_tokens);
}

struct Generated {
    std::string content;
    std::vector<GeneratedToolCall> tool_calls;
};

// Feeds a model turn that emits a tool call through the request's output session.
Generated generate_tool_call(const text::Frontend& frontend, const Translated& request) {
    const text::PreparedText prompt = frontend.prepare(request.input);
    text::OutputSession session     = frontend.make_output_session(
        prompt, request.options.stop, request.options.output, request.options.execution.thinking);
    std::vector<TokenId> tokens{dims::kTokToolCalls};
    for (const TokenId id : frontend.tokenize_text("get_weather")) tokens.push_back(id);
    tokens.push_back(dims::kTokArgs);
    for (const TokenId id : frontend.tokenize_text(R"({"city": "Lyon"})")) tokens.push_back(id);
    tokens.push_back(dims::kTokEos);

    const auto decision = session.preview_model(tokens, 128, FinishReason::OutputLimit);
    REQUIRE(decision.finish_reason == FinishReason::StopToken);
    Generated out;
    for (const OutputDelta& delta : session.commit_preview()) {
        if (delta.channel == OutputChannel::Content) out.content += delta.text;
    }
    out.tool_calls = session.take_tool_calls();
    return out;
}

void test_tool_choice_none_rendering(const std::filesystem::path& tekken_path,
                                     const Translated& with_auto, const Translated& with_none,
                                     const Translated& without_tools) {
    const auto frontend = text::Frontend::load(tekken_path);

    const std::string rendered_auto = frontend.render(with_auto.input);
    REQUIRE(rendered_auto.find("[AVAILABLE_TOOLS]") != std::string::npos);
    REQUIRE(frontend.render(with_none.input) == rendered_auto);
    REQUIRE(frontend.render(without_tools.input).find("[AVAILABLE_TOOLS]") == std::string::npos);

    const auto tokens_auto = frontend.prepare(with_auto.input).token_ids;
    REQUIRE(frontend.prepare(with_none.input).token_ids == tokens_auto);
    REQUIRE(frontend.prepare(without_tools.input).token_ids.size() < tokens_auto.size());

    const Generated parsed = generate_tool_call(frontend, with_auto);
    REQUIRE(parsed.tool_calls.size() == 1);
    REQUIRE(parsed.tool_calls[0].name == "get_weather");
    REQUIRE(parsed.content.empty());

    // tool_choice "none" returns the emitted text and no tool call.
    const Generated unparsed = generate_tool_call(frontend, with_none);
    REQUIRE(unparsed.tool_calls.empty());
    REQUIRE(unparsed.content == R"([TOOL_CALLS]get_weather[ARGS]{"city": "Lyon"})");
}

std::string nested_arrays(std::size_t depth) {
    return std::string(depth, '[') + std::string(depth, ']');
}

int body_status(const std::string& body) {
    httplib::Request request;
    request.body = body;
    try {
        (void)parse_json_body(request);
        return 200;
    } catch (const ApiException& e) { return e.error().status; }
}

void test_json_depth_limit() {
    constexpr std::size_t kOverflow = 100'000; // enough to overflow the stack in dump()
    REQUIRE(body_status(nested_arrays(text::kMaxJsonDepth)) == 200);
    REQUIRE(body_status(nested_arrays(text::kMaxJsonDepth + 1)) == 400);
    REQUIRE(body_status(R"({"tools":[{"function":{"parameters":)" + nested_arrays(kOverflow) + "}}]}") == 400);
    // Brackets inside strings are text, also behind escaped quotes and backslashes.
    REQUIRE(body_status(R"({"content":"\\\")" + std::string(kOverflow, '[') + R"("})") == 200);
    REQUIRE(body_status(R"({"content":"\\","x":)" + nested_arrays(kOverflow) + "}") == 400);

    // Merging repeated constraints must not build a deep schema from a shallow one.
    std::string branches = "{}";
    for (int i = 1; i < 20'000; ++i) branches += R"(,{"items":{},"properties":{"p":{}}})";
    ResponseFormat format;
    format.type        = ResponseFormatType::JsonSchema;
    format.schema_json = R"({"type":"object","allOf":[)" + branches + "]}";
    text::CompiledSchema::validate_response_format(format);

    // Arguments from the history arrive as a string; the template then keeps them verbatim.
    const std::string deep_args = R"({"x":)" + nested_arrays(kOverflow) + "}";
    bool rejected = false;
    try {
        (void)text::dump_python_json(deep_args);
    } catch (const std::invalid_argument&) { rejected = true; }
    REQUIRE(rejected);

    const std::string output = "[TOOL_CALLS]get_weather[ARGS]" + deep_args;
    const auto parsed = text::parse_mistral_tool_call_output(output, 64, text::ToolCallOutputContract{});
    REQUIRE(parsed.tool_calls.empty());
    REQUIRE(parsed.content == output);
}

void test_strict_tools_and_parallel_tool_calls() {
    // 1. tools[].function.strict: true stays rejected with strict_tools_not_supported until
    //    tool-call argument decoding is grammar-constrained to the declared JSON Schema.
    {
        Json body = final_round_body("auto");
        body["tools"][0]["function"]["strict"] = true;
        body["tools"][0]["function"]["parameters"]["additionalProperties"] = false;
        bool rejected = false;
        try {
            (void)parse_chat_completion_request(body, RequestLimits{});
        } catch (const ApiException& e) {
            rejected = (e.error().status == 400 && e.error().code == "strict_tools_not_supported" &&
                        e.error().param == "tools");
        }
        REQUIRE(rejected);
    }

    // 2. tools[].function.strict: false is accepted cleanly.
    {
        Json body = final_round_body("auto");
        body["tools"][0]["function"]["strict"] = false;
        const Translated translated = translate(body);
        REQUIRE(translated.input.options.tool_jsons.size() == 1);
        REQUIRE(translated.options.output.parse_tool_calls);
    }

    // 3. tools[].function.strict with non-boolean rejected with 400.
    {
        Json body = final_round_body("auto");
        body["tools"][0]["function"]["strict"] = "yes";
        bool rejected = false;
        try {
            (void)parse_chat_completion_request(body, RequestLimits{});
        } catch (const ApiException& e) {
            rejected = (e.error().status == 400 && e.error().param == "tools");
        }
        REQUIRE(rejected);
    }

    // 4. parallel_tool_calls: false accepted with tools enabled and propagated via
    // chat_template_kwargs_json through resolve_prompt_semantics without changing prompt tools.
    {
        Json body = final_round_body("auto");
        body["parallel_tool_calls"] = false;
        const OpenAIChatRequest req = parse_chat_completion_request(body, RequestLimits{});
        REQUIRE(!req.generation.chat_template_kwargs_json.empty());
        const Json kwargs = Json::parse(req.generation.chat_template_kwargs_json);
        REQUIRE(kwargs.is_object() && kwargs.contains("parallel_tool_calls") &&
                kwargs.at("parallel_tool_calls").is_boolean() &&
                !kwargs.at("parallel_tool_calls").get<bool>());

        const ServeOptions server;
        const ResolvedPromptSemantics sem = resolve_prompt_semantics(req.generation, server);
        const Json sem_kwargs = Json::parse(sem.chat_template_kwargs_json);
        REQUIRE(sem_kwargs.contains("parallel_tool_calls") &&
                !sem_kwargs.at("parallel_tool_calls").get<bool>());

        const Translated baseline = translate(final_round_body("auto"));
        const Translated single   = translate(body);
        REQUIRE(single.input.options.tool_jsons == baseline.input.options.tool_jsons);
        REQUIRE(single.options.output.parse_tool_calls);
    }

    // 5. parallel_tool_calls: false preserves existing chat_template_kwargs fields cleanly.
    {
        Json body = final_round_body("auto");
        body["parallel_tool_calls"] = false;
        body["chat_template_kwargs"] = {{"enable_thinking", false}, {"custom_flag", 7}};
        const OpenAIChatRequest req = parse_chat_completion_request(body, RequestLimits{});
        const Json kwargs = Json::parse(req.generation.chat_template_kwargs_json);
        REQUIRE(!kwargs.at("parallel_tool_calls").get<bool>());
        REQUIRE(kwargs.at("custom_flag").get<int>() == 7);
    }

    // 6. parallel_tool_calls: false accepted when tools disabled, and non-boolean rejected.
    {
        Json body = final_round_body("none");
        body["parallel_tool_calls"] = false;
        const OpenAIChatRequest req = parse_chat_completion_request(body, RequestLimits{});
        REQUIRE(req.generation.chat_template_kwargs_json.empty());

        body["parallel_tool_calls"] = "false";
        bool rejected = false;
        try {
            (void)parse_chat_completion_request(body, RequestLimits{});
        } catch (const ApiException& e) {
            rejected = (e.error().status == 400 && e.error().param == "parallel_tool_calls");
        }
        REQUIRE(rejected);
    }
}

void test_mtp_overlay_cli_flag() {
    auto parse_vec = [](std::vector<std::string> args) {
        std::vector<char*> argv;
        argv.reserve(args.size());
        for (auto& s : args) argv.push_back(s.data());
        return parse_serve_options(static_cast<int>(argv.size()), argv.data());
    };

    const ServeOptions opts =
        parse_vec({"chonkengine-serve", "--model-dir", "/tmp/m5", "--mtp-overlay",
                   "/tmp/eagle3_ttt.safetensors"});
    REQUIRE(opts.engine.mtp_overlay == "/tmp/eagle3_ttt.safetensors");

    bool rejected_empty = false;
    try {
        (void)parse_vec({"chonkengine-serve", "--model-dir", "/tmp/m5", "--mtp-overlay", ""});
    } catch (const std::invalid_argument&) {
        rejected_empty = true;
    }
    REQUIRE(rejected_empty);

    bool rejected_missing = false;
    try {
        (void)parse_vec({"chonkengine-serve", "--model-dir", "/tmp/m5", "--mtp-overlay"});
    } catch (const std::invalid_argument&) {
        rejected_missing = true;
    }
    REQUIRE(rejected_missing);
}

} // namespace

int main() {
    test_json_depth_limit();
    test_strict_tools_and_parallel_tool_calls();
    test_mtp_overlay_cli_flag();
    const Translated with_auto     = translate(final_round_body("auto"));
    const Translated with_none     = translate(final_round_body("none"));
    const Translated without_tools = translate(final_round_body(nullptr));
    test_tool_choice_none_translation(with_auto, with_none, without_tools);

    const char* tekken_env = std::getenv("CHONKENGINE_TEST_TEKKEN");
    if (tekken_env && tekken_env[0] != '\0' && std::filesystem::exists(tekken_env)) {
        test_tool_choice_none_rendering(tekken_env, with_auto, with_none, without_tools);
        std::cout << "PASS: tool_choice translation + rendering and output against real tekken.json\n";
    } else {
        std::cout << "PASS: tool_choice translation (set CHONKENGINE_TEST_TEKKEN to check rendering)\n";
    }
    return 0;
}
