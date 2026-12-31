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

#include <chrono>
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
    REQUIRE(!with_auto.options.output.disallow_tool_calls);
    REQUIRE(with_none.options.output.disallow_tool_calls);
    // Special tokens are never blindly preserved (OutputSession whitelists tool markers when parsing).
    REQUIRE(!with_auto.options.output.preserve_special_tokens);
    REQUIRE(!with_none.options.output.preserve_special_tokens);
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

    // tool_choice "none" masks [TOOL_CALLS] at decode time and never leaks special markers.
    {
        const text::PreparedText prompt = frontend.prepare(with_none.input);
        text::OutputSession session     = frontend.make_output_session(
            prompt, with_none.options.stop, with_none.options.output,
            with_none.options.execution.thinking);
        const TokenFilter filter = session.next_token_filter();
        REQUIRE(filter.exclude);
        REQUIRE(!filter.allows(dims::kTokToolCalls));
        REQUIRE(filter.allows(dims::kTokBeginThink));
    }
    const Generated unparsed = generate_tool_call(frontend, with_none);
    REQUIRE(unparsed.tool_calls.empty());
    REQUIRE(unparsed.content == R"(get_weather{"city": "Lyon"})");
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

void test_wave_d0_text_api_fixes() {
    auto parse_vec = [](std::vector<std::string> args) {
        std::vector<char*> argv;
        argv.reserve(args.size());
        for (auto& s : args) argv.push_back(s.data());
        return parse_serve_options(static_cast<int>(argv.size()), argv.data());
    };

    // F3: [AVAILABLE_TOOLS] omits "strict" and puts name, description, parameters in V15 order.
    {
        const Translated t = translate(final_round_body("auto"));
        REQUIRE(t.input.options.tool_jsons.size() == 1);
        const std::string& raw = t.input.options.tool_jsons[0];
        REQUIRE(raw.find("\"strict\"") == std::string::npos);
        const auto pos_name = raw.find("\"name\"");
        const auto pos_desc = raw.find("\"description\"");
        const auto pos_parm = raw.find("\"parameters\"");
        REQUIRE(pos_name != std::string::npos && pos_desc != std::string::npos &&
                pos_parm != std::string::npos);
        REQUIRE(pos_name < pos_desc && pos_desc < pos_parm);
    }

    // F2: OpenAI stop strings apply to Content only, never aborting inside [THINK] reasoning.
    {
        Json body = final_round_body("auto");
        body["stop"] = Json::array({"\n\n", "Observation:"});
        const Translated t = translate(body);
        REQUIRE(t.options.stop.strings.size() == 2);
        for (const auto& s : t.options.stop.strings) {
            REQUIRE(s.channel == OutputChannel::Content);
        }
    }

    // F5: Forced function and allowed_tools preserve output.tools identically for prefix caching.
    {
        Json body = final_round_body("auto");
        body["tools"].push_back(
            {{"type", "function"},
             {"function",
              {{"name", "get_time"},
               {"description", "Current local time."},
               {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}});
        const Translated t_auto = translate(body);
        REQUIRE(t_auto.input.options.tool_jsons.size() == 2);

        Json forced_body = body;
        forced_body["tool_choice"] = {{"type", "function"}, {"function", {{"name", "get_weather"}}}};
        const Translated t_forced = translate(forced_body);
        REQUIRE(t_forced.input.options.tool_jsons == t_auto.input.options.tool_jsons);
        REQUIRE(t_forced.options.output.require_tool_call);
        REQUIRE(t_forced.options.output.forced_tool_name == "get_weather");
        REQUIRE(t_forced.options.output.allowed_tool_names == std::vector<std::string>{"get_weather"});

        Json allowed_auto = body;
        allowed_auto["tool_choice"] = {
            {"type", "allowed_tools"},
            {"mode", "auto"},
            {"tools", Json::array({{{"type", "function"}, {"name", "get_time"}}})},
        };
        const Translated t_allowed_auto = translate(allowed_auto);
        REQUIRE(t_allowed_auto.input.options.tool_jsons == t_auto.input.options.tool_jsons);
        REQUIRE(!t_allowed_auto.options.output.require_tool_call);
        REQUIRE(t_allowed_auto.options.output.allowed_tool_names == std::vector<std::string>{"get_time"});

        Json allowed_empty = body;
        allowed_empty["tool_choice"] = {
            {"type", "allowed_tools"}, {"mode", "auto"}, {"tools", Json::array()}};
        const Translated t_allowed_empty = translate(allowed_empty);
        REQUIRE(t_allowed_empty.input.options.tool_jsons == t_auto.input.options.tool_jsons);
        REQUIRE(!t_allowed_empty.options.output.parse_tool_calls);
        REQUIRE(t_allowed_empty.options.output.disallow_tool_calls);
    }

    // F6 & F1: --no-thinking, --default-reasoning-effort, --strict-reasoning-effort, thinking_budget.
    {
        const ServeOptions srv = parse_vec({"chonkengine-serve", "--model-dir", "/tmp/m5",
                                            "--default-reasoning-effort", "low",
                                            "--strict-reasoning-effort", "--top-k", "128"});
        REQUIRE(srv.default_reasoning_effort == ReasoningEffort::Low);
        REQUIRE(srv.strict_reasoning_effort);
        REQUIRE(srv.sampling_overrides.top_k == 128);

        const ServeOptions no_think =
            parse_vec({"chonkengine-serve", "--model-dir", "/tmp/m5", "--no-thinking",
                       "--default-thinking-budget", "64"});
        Json body = {{"model", "mistral-5-nano"},
                     {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}};
        const OpenAIChatRequest req = parse_chat_completion_request(body, RequestLimits{});
        const ResolvedPromptSemantics sem = resolve_prompt_semantics(req.generation, no_think);
        REQUIRE(sem.disallow_thinking);
        REQUIRE(sem.reasoning_effort == ReasoningEffort::Low);
        const RequestOptions opts = to_request_options(req.generation, no_think, sem);
        REQUIRE(opts.output.disallow_thinking);
        REQUIRE(!opts.execution.thinking.budget.has_value());

        // Per-request thinking_budget preserved when thinking is enabled.
        Json budget_body = body;
        budget_body["thinking_budget"] = 32;
        const Translated t_budget = translate(budget_body);
        REQUIRE(t_budget.options.execution.thinking.budget == 32u);
        REQUIRE(!t_budget.options.output.disallow_thinking);

        // reasoning_effort="none" sets disallow_thinking=true.
        Json none_body = body;
        none_body["reasoning_effort"] = "none";
        const Translated t_none_eff = translate(none_body);
        REQUIRE(t_none_eff.options.output.disallow_thinking);
        REQUIRE(t_none_eff.input.options.reasoning_effort == ReasoningEffort::None);

        // Invalid --default-reasoning-effort rejected.
        bool bad_eff = false;
        try {
            (void)parse_vec({"chonkengine-serve", "--model-dir", "/tmp/m5",
                             "--default-reasoning-effort", "medium"});
        } catch (const std::invalid_argument&) { bad_eff = true; }
        REQUIRE(bad_eff);

        // --top-k > 128 rejected.
        bool bad_topk = false;
        try {
            (void)parse_vec({"chonkengine-serve", "--model-dir", "/tmp/m5", "--top-k", "129"});
        } catch (const std::invalid_argument&) { bad_topk = true; }
        REQUIRE(bad_topk);

        // --tp-gid defaults to auto (-1), accepts "auto" and 0..255, and rejects invalid inputs.
        REQUIRE(srv.engine.tp_gid_index == -1);
        const ServeOptions gid_auto =
            parse_vec({"chonkengine-serve", "--model-dir", "/tmp/m5", "--tp-gid", "auto"});
        REQUIRE(gid_auto.engine.tp_gid_index == -1);
        const ServeOptions gid_explicit =
            parse_vec({"chonkengine-serve", "--model-dir", "/tmp/m5", "--tp-gid", "5"});
        REQUIRE(gid_explicit.engine.tp_gid_index == 5);
        for (const char* bad : {"-1", "256", "abc"}) {
            bool threw = false;
            try {
                (void)parse_vec({"chonkengine-serve", "--model-dir", "/tmp/m5", "--tp-gid", bad});
            } catch (const std::invalid_argument&) { threw = true; }
            REQUIRE(threw);
        }
    }

    // F9: continue_final_message, assistant prefix: true, and preserve_thinking: false.
    {
        Json body = {
            {"model", "mistral-5-nano"},
            {"messages",
             Json::array({{{"role", "user"}, {"content", "Start"}},
                          {{"role", "assistant"}, {"content", "Once upon"}}})},
            {"continue_final_message", true},
            {"preserve_thinking", false},
        };
        const Translated t = translate(body);
        REQUIRE(t.input.options.continue_final_message);
        REQUIRE(!t.input.options.preserve_thinking);

        Json prefix_body = {
            {"model", "mistral-5-nano"},
            {"messages",
             Json::array({{{"role", "user"}, {"content", "Start"}},
                          {{"role", "assistant"}, {"content", "Once upon"}, {"prefix", true}}})},
        };
        const Translated t_pref = translate(prefix_body);
        REQUIRE(t_pref.input.options.continue_final_message);

        // continue_final_message on trailing user message -> 400.
        Json bad_cont = {
            {"model", "mistral-5-nano"},
            {"messages", Json::array({{{"role", "user"}, {"content", "Hi"}}})},
            {"continue_final_message", true},
        };
        bool rejected = false;
        try {
            (void)parse_chat_completion_request(bad_cont, RequestLimits{});
        } catch (const ApiException& e) { rejected = (e.error().status == 400); }
        REQUIRE(rejected);
    }

    // F13: API top_k in [0, 128] and -1 -> 0; > 128 rejected.
    {
        Json body = {{"model", "mistral-5-nano"},
                     {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
                     {"top_k", -1}};
        REQUIRE(translate(body).options.execution.sampling.top_k == 0);
        body["top_k"] = 128;
        REQUIRE(translate(body).options.execution.sampling.top_k == 128);
        body["top_k"] = 129;
        bool rejected = false;
        try {
            (void)translate(body);
        } catch (const ApiException& e) { rejected = (e.error().status == 400); }
        REQUIRE(rejected);
    }

    // F10 & F14: OpenAIChatStream timings_per_token without prior timing doesn't throw,
    // and incremental tool_call_delta streams without duplicating at finish().
    {
        OpenAIChatStream stream(make_openai_chat_response_identity("mistral-5-nano"),
                                /*include_usage=*/true, /*timings_per_token=*/true);
        (void)stream.start();
        // Delta before note_timing() must not throw std::logic_error (F14).
        const std::string c0 = stream.content_delta("Checking.");
        REQUIRE(c0.find("\"content\":\"Checking.\"") != std::string::npos);

        // Stream 2 parallel tool calls incrementally.
        const std::string d0a = stream.tool_call_delta(
            ToolCallDelta{.index = 0, .name = "get_weather", .arguments_delta = "{\"city\": "});
        const std::string d0b = stream.tool_call_delta(
            ToolCallDelta{.index = 0, .name = "", .arguments_delta = "\"Paris\"}"});
        const std::string d1a = stream.tool_call_delta(
            ToolCallDelta{.index = 1, .name = "get_time", .arguments_delta = "{}"});
        REQUIRE(d0a.find("\"name\":\"get_weather\"") != std::string::npos);
        REQUIRE(d0b.find("\"name\"") == std::string::npos);
        REQUIRE(d1a.find("\"index\":1") != std::string::npos);

        GenerationOutcome outcome;
        outcome.text          = "Checking.";
        outcome.finish_reason = FinishReason::StopToken;
        outcome.tool_calls    = {
            GeneratedToolCall{.name = "get_weather", .arguments_json = R"({"city": "Paris"})"},
            GeneratedToolCall{.name = "get_time", .arguments_json = "{}"},
        };
        const auto tail = stream.finish(outcome);
        // Must NOT re-emit already streamed tool calls!
        for (const std::string& ev : tail) {
            REQUIRE(ev.find("\"get_weather\"") == std::string::npos);
            REQUIRE(ev.find("\"get_time\"") == std::string::npos);
        }
        bool saw_tc_finish = false;
        for (const std::string& ev : tail) {
            if (ev.find("\"finish_reason\":\"tool_calls\"") != std::string::npos) {
                saw_tc_finish = true;
            }
        }
        REQUIRE(saw_tc_finish);
    }

    // Cross-review P1 & P2-1:
    //  (a) Parallel second tool call truncated at OutputLimit after already starting to stream:
    //      OpenAIChatStream::finish() MUST emit finish_reason "length" (NOT "tool_calls").
    {
        OpenAIChatStream stream(make_openai_chat_response_identity("mistral-5-nano"),
                                /*include_usage=*/true, /*timings_per_token=*/false);
        (void)stream.start();
        (void)stream.tool_call_delta(
            ToolCallDelta{.index = 0, .name = "get_weather", .arguments_delta = R"({"city": "Paris"})"});
        (void)stream.tool_call_delta(
            ToolCallDelta{.index = 1, .name = "get_time", .arguments_delta = R"({"city": "Ber)"});
        // Even if a terminal fallback content string arrived after streaming tool calls began,
        // content_delta() must suppress it cleanly without emitting raw markup.
        REQUIRE(stream.content_delta(R"([TOOL_CALLS]get_time[ARGS]{"city": "Ber)").empty());

        GenerationOutcome outcome;
        outcome.text          = "";
        outcome.finish_reason = FinishReason::OutputLimit;
        outcome.tool_calls    = {
            GeneratedToolCall{.name = "get_weather", .arguments_json = R"({"city": "Paris"})"},
        };
        const auto tail = stream.finish(outcome);
        bool saw_length = false;
        for (const std::string& ev : tail) {
            REQUIRE(ev.find("\"finish_reason\":\"tool_calls\"") == std::string::npos);
            REQUIRE(ev.find("[TOOL_CALLS]") == std::string::npos);
            if (ev.find("\"finish_reason\":\"length\"") != std::string::npos) {
                saw_length = true;
            }
        }
        REQUIRE(saw_length);
    }

    //  (b) Single truncated streaming tool call (multi-round OutputLimit after streaming started):
    //      Zero raw [TOOL_CALLS] leaks into content_delta() OR finish(), finish_reason is "length",
    //      while non-streaming make_chat_completion_response() still preserves full fallback text.
    {
        OpenAIChatStream stream(make_openai_chat_response_identity("mistral-5-nano"),
                                /*include_usage=*/false, /*timings_per_token=*/false);
        (void)stream.start();
        const std::string pre = stream.content_delta("Sure! ");
        REQUIRE(pre.find("\"content\":\"Sure! \"") != std::string::npos);
        const std::string td0 = stream.tool_call_delta(
            ToolCallDelta{.index = 0, .name = "get_weather", .arguments_delta = R"({"city": )"});
        REQUIRE(td0.find("\"name\":\"get_weather\"") != std::string::npos);
        // Terminal round produces both the final partial arg delta and fallback content (for
        // non-streaming). Streaming must suppress the raw fallback content and emit "length".
        const std::string suppressed =
            stream.content_delta(R"([TOOL_CALLS]get_weather[ARGS]{"city": "Par)");
        REQUIRE(suppressed.empty());
        const std::string td1 = stream.tool_call_delta(
            ToolCallDelta{.index = 0, .name = "", .arguments_delta = R"("Par)"});
        REQUIRE(td1.find("Par") != std::string::npos);

        GenerationOutcome outcome;
        outcome.text          = R"(Sure! [TOOL_CALLS]get_weather[ARGS]{"city": "Par)";
        outcome.finish_reason = FinishReason::OutputLimit;
        const auto tail       = stream.finish(outcome);
        bool saw_length       = false;
        for (const std::string& ev : tail) {
            REQUIRE(ev.find("[TOOL_CALLS]") == std::string::npos);
            REQUIRE(ev.find("\"finish_reason\":\"tool_calls\"") == std::string::npos);
            if (ev.find("\"finish_reason\":\"length\"") != std::string::npos) {
                saw_length = true;
            }
        }
        REQUIRE(saw_length);

        // Non-streaming response for the same outcome preserves the full fallback text.
        const std::string agg = make_chat_completion_response(
            make_openai_chat_response_identity("mistral-5-nano"), outcome);
        REQUIRE(agg.find("[TOOL_CALLS]get_weather[ARGS]") != std::string::npos);
        REQUIRE(agg.find("\"finish_reason\":\"length\"") != std::string::npos);
    }
}

void test_fast_raw_chat_json_parity_and_4mb_speed() {
    const RequestLimits limits{};

    auto check_valid_parity = [&](std::string_view raw) {
        const RequestJson dom       = RequestJson::parse(raw);
        const OpenAIChatRequest ref = parse_chat_completion_request(dom, limits);
        const OpenAIChatRequest got = parse_chat_completion_request_raw(raw, limits);
        REQUIRE(got.model == ref.model);
        REQUIRE(got.stream == ref.stream);
        REQUIRE(got.include_usage == ref.include_usage);
        REQUIRE(got.generation.max_tokens == ref.generation.max_tokens);
        REQUIRE(got.generation.continue_final_message == ref.generation.continue_final_message);
        REQUIRE(got.generation.messages.size() == ref.generation.messages.size());
        for (std::size_t i = 0; i < ref.generation.messages.size(); ++i) {
            const auto& a = ref.generation.messages[i];
            const auto& b = got.generation.messages[i];
            REQUIRE(a.role == b.role);
            REQUIRE(a.tool_call_id == b.tool_call_id);
            REQUIRE(a.reasoning_content == b.reasoning_content);
            REQUIRE(a.tool_calls.size() == b.tool_calls.size());
            REQUIRE(a.content.size() == b.content.size());
            for (std::size_t j = 0; j < a.content.size(); ++j) {
                REQUIRE(a.content[j].text == b.content[j].text);
                REQUIRE(a.content[j].is_image == b.content[j].is_image);
                REQUIRE(a.content[j].image_url == b.content[j].image_url);
                REQUIRE(a.content[j].type_raw == b.content[j].type_raw);
            }
        }
        // Also verify move-overload to_prompt_input produces identical PromptInput.
        const ServeOptions srv{};
        const auto sem  = resolve_prompt_semantics(got.generation, srv);
        const auto p_cp = to_prompt_input(got.generation, sem);
        GenerationRequest movable = got.generation;
        const auto p_mv = to_prompt_input(std::move(movable), sem);
        REQUIRE(p_cp.messages.size() == p_mv.messages.size());
        for (std::size_t i = 0; i < p_cp.messages.size(); ++i) {
            REQUIRE(p_cp.messages[i].content == p_mv.messages[i].content);
            REQUIRE(p_cp.messages[i].reasoning_content == p_mv.messages[i].reasoning_content);
        }
    };

    // 1. Escapes, UTF-8, surrogate pair emoji (\uD83D\uDE80), multi-part content, reversed key order,
    //    duplicate keys (last wins), tools, assistant reasoning, prefix=true.
    check_valid_parity(
        R"({"model":"m5","messages":[{"content":"caf\u00E9 \uD83D\uDE80 \"hi\"\n\t\\end","role":"user"},)"
        R"({"role":"assistant","reasoning_content":"step 1","content":[{"type":"text","text":"ans"}],"prefix":true}],)"
        R"("stream":true,"max_tokens":64})");
    check_valid_parity(
        R"({"model":"m5","messages":[{"role":"user","content":"old","content":"new"},)"
        R"({"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},)"
        R"({"role":"tool","tool_call_id":"c1","content":[{"type":"text","text":"ok"}]}],)"
        R"("tools":[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object"}}}],)"
        R"("temperature":0.7})");

    // 2. Error parity (syntax, depth, non-object, invalid UTF-8, lone surrogate, schema errors).
    auto check_rejected = [&](std::string_view raw, int want_status, std::string_view want_substr) {
        bool threw = false;
        try {
            (void)parse_chat_completion_request_raw(raw, limits);
        } catch (const ApiException& ex) {
            threw = true;
            REQUIRE(ex.error().status == want_status);
            if (!want_substr.empty()) {
                REQUIRE(ex.error().message.find(want_substr) != std::string::npos);
            }
        }
        REQUIRE(threw);
    };
    check_rejected("", 400, "not valid JSON");
    check_rejected("{bad", 400, "not valid JSON");
    check_rejected("[]", 400, "JSON object");
    check_rejected(R"({"model":"m5","messages":[{"role":"user","content":"\uD83D"}]})", 400, "not valid JSON");
    check_rejected("{\"model\":\"m5\",\"messages\":[{\"role\":\"user\",\"content\":\"a\xFFz\"}]}", 400, "not valid JSON");
    check_rejected(R"({"messages":[]})", 400, "model");  // model error precedes messages error!
    check_rejected(R"({"model":"m5","messages":[]})", 400, "non-empty array");
    check_rejected(R"({"model":"m5","messages":[{"content":[{"type":"refusal","refusal":"no"}],"role":"user"}]})",
                   400, "refusal");
    {
        std::string deep;
        for (int i = 0; i < 300; ++i) deep.push_back('[');
        for (int i = 0; i < 300; ++i) deep.push_back(']');
        check_rejected(deep, 400, "nested deeper");
    }

    // 3. 4 MB mixed-UTF8 JSON parse microbenchmark (fast raw vs nlohmann::ordered_json)!
    std::string body_4mb;
    body_4mb.reserve(4300000);
    body_4mb.append(R"({"model":"m5","max_tokens":16,"stream":true,"messages":[{"role":"user","content":")");
    const std::string line =
        "The quick brown fox jumps over 1234567 lazy dogs \xE2\x80\x94 café \xF0\x9F\x9A\x80.\\n";
    while (body_4mb.size() < 4100000u) body_4mb.append(line);
    body_4mb.append(R"("}]})");

    const auto t0 = std::chrono::steady_clock::now();
    const OpenAIChatRequest fast_req = parse_chat_completion_request_raw(body_4mb, limits);
    const auto t1 = std::chrono::steady_clock::now();
    const double raw_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    REQUIRE(fast_req.generation.messages.size() == 1u);
    REQUIRE(fast_req.generation.messages[0].content.size() == 1u);
    REQUIRE(fast_req.generation.messages[0].content[0].text.size() > 4000000u);

    const auto t2 = std::chrono::steady_clock::now();
    const OpenAIChatRequest dom_req =
        parse_chat_completion_request(RequestJson::parse(body_4mb), limits);
    const auto t3 = std::chrono::steady_clock::now();
    const double dom_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    REQUIRE(fast_req.generation.messages[0].content[0].text ==
            dom_req.generation.messages[0].content[0].text);
    std::cout << "  [BENCH] 4 MB JSON parse: fast_raw=" << raw_ms << " ms vs ordered_json="
              << dom_ms << " ms (" << (dom_ms / std::max(raw_ms, 0.01)) << "x speedup)\n";
}

void test_direct_answer_multiturn_prefix_cache(const std::filesystem::path& tekken_path) {
    const auto frontend = text::Frontend::load(tekken_path);

    auto make_turn1 = [&](bool use_effort_none) {
        Json body = {
            {"model", "m5"},
            {"messages", Json::array({{{"role", "system"}, {"content", "Be concise."}},
                                      {{"role", "user"}, {"content", "Capital of France?"}}})},
        };
        if (use_effort_none) {
            body["reasoning_effort"] = "none";
        } else {
            body["chat_template_kwargs"] = {{"enable_thinking", false}};
        }
        return translate(body);
    };
    auto make_turn2 = [&](bool use_effort_none) {
        Json body = {
            {"model", "m5"},
            {"messages", Json::array({{{"role", "system"}, {"content", "Be concise."}},
                                      {{"role", "user"}, {"content", "Capital of France?"}},
                                      {{"role", "assistant"}, {"content", "Paris."}},
                                      {{"role", "user"}, {"content", "And Germany?"}}})},
        };
        if (use_effort_none) {
            body["reasoning_effort"] = "none";
        } else {
            body["chat_template_kwargs"] = {{"enable_thinking", false}};
        }
        return translate(body);
    };

    const Translated t1_none  = make_turn1(true);
    const Translated t1_false = make_turn1(false);
    const Translated t2_none  = make_turn2(true);
    const Translated t2_false = make_turn2(false);

    REQUIRE(t1_none.options.output.disallow_thinking);
    REQUIRE(t1_false.options.output.disallow_thinking);

    const text::PreparedText p1_none  = frontend.prepare(t1_none.input);
    const text::PreparedText p1_false = frontend.prepare(t1_false.input);
    const text::PreparedText p2_none  = frontend.prepare(t2_none.input);
    const text::PreparedText p2_false = frontend.prepare(t2_false.input);

    // reasoning_effort="none" and enable_thinking=false must render byte-identical prefixes.
    REQUIRE(p1_none.token_ids == p1_false.token_ids);
    REQUIRE(p2_none.token_ids == p2_false.token_ids);

    // Zero transient [THINK]/[/THINK] markers injected at the end of turn 1.
    REQUIRE(!p1_none.token_ids.empty());
    REQUIRE(p1_none.token_ids.back() != dims::kTokBeginThink);
    REQUIRE(p1_none.token_ids.back() != dims::kTokEndThink);

    // Turn 1 prompt + generated assistant reply + EOS must be an exact prefix of Turn 2 so
    // Radix prefix cache achieves 100% reuse across multi-turn direct-answer chats.
    std::vector<TokenId> expected_prefix = p1_none.token_ids;
    for (const TokenId id : frontend.tokenize_text("Paris.")) expected_prefix.push_back(id);
    expected_prefix.push_back(dims::kTokEos);
    REQUIRE(p2_none.token_ids.size() > expected_prefix.size());
    for (std::size_t i = 0; i < expected_prefix.size(); ++i) {
        REQUIRE(p2_none.token_ids[i] == expected_prefix[i]);
    }
}

} // namespace

int main() {
    test_json_depth_limit();
    test_strict_tools_and_parallel_tool_calls();
    test_mtp_overlay_cli_flag();
    test_wave_d0_text_api_fixes();
    test_fast_raw_chat_json_parity_and_4mb_speed();
    const Translated with_auto     = translate(final_round_body("auto"));
    const Translated with_none     = translate(final_round_body("none"));
    const Translated without_tools = translate(final_round_body(nullptr));
    test_tool_choice_none_translation(with_auto, with_none, without_tools);

    const char* tekken_env = std::getenv("CHONKENGINE_TEST_TEKKEN");
    if (tekken_env && tekken_env[0] != '\0' && std::filesystem::exists(tekken_env)) {
        test_tool_choice_none_rendering(tekken_env, with_auto, with_none, without_tools);
        test_direct_answer_multiturn_prefix_cache(tekken_env);
        std::cout << "PASS: tool_choice + direct-answer prefix cache rendering against real tekken.json\n";
    } else {
        std::cout << "PASS: tool_choice translation (set CHONKENGINE_TEST_TEKKEN to check rendering)\n";
    }
    return 0;
}
