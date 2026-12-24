#include "core/model_dims.h"
#include "model/config.h"
#include "text/chat_template.h"
#include "text/frontend.h"
#include "text/image_processor.h"
#include "text/output_session.h"
#include "text/structured_output.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace chonkengine;
using namespace chonkengine::text;

#define REQUIRE(cond)                                                                           \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << "FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n";     \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

void test_pixtral_geometry() {
    // Exact mistral-common ImageEncoder._image_to_num_tokens test cases.
    auto g1 = pixtral_image_grid(200, 300);
    REQUIRE(g1.width_tokens == 11 && g1.height_tokens == 8);
    REQUIRE(g1.resized_w == 308 && g1.resized_h == 224);

    auto g2 = pixtral_image_grid(3080, 1540);
    REQUIRE(g2.height_tokens == 55 && g2.width_tokens == 28);
    REQUIRE(g2.resized_h == 1540 && g2.resized_w == 784);

    auto g3 = pixtral_image_grid(28, 28);
    REQUIRE(g3.width_tokens == 1 && g3.height_tokens == 1);
    REQUIRE(g3.resized_w == 28 && g3.resized_h == 28);
}

void test_tool_call_parser() {
    std::vector<std::string> tools = {
        R"({"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})",
        R"({"type":"function","function":{"name":"add","description":"Add","parameters":{"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"}}}}})",
    };
    auto contract = build_tool_call_output_contract(tools, true);
    REQUIRE(contract != nullptr);

    // Parallel tool calls (Mistral v13/v15 wire format).
    auto parsed = parse_mistral_tool_call_output(
        R"([TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]add[ARGS]{"x": 1, "y": 2})",
        128, *contract, true);
    REQUIRE(parsed.is_tool_call_response);
    REQUIRE(parsed.content.empty());
    REQUIRE(parsed.tool_calls.size() == 2);
    REQUIRE(parsed.tool_calls[0].name == "get_weather");
    REQUIRE(parsed.tool_calls[1].name == "add");

    // Prefix text + optional [CALL_ID] tolerance.
    auto parsed2 = parse_mistral_tool_call_output(
        R"(Let me check.[TOOL_CALLS]get_weather[CALL_ID]abc123456[ARGS]{"city": "Berlin"})",
        128, *contract, true);
    REQUIRE(parsed2.is_tool_call_response);
    REQUIRE(parsed2.content == "Let me check.");
    REQUIRE(parsed2.tool_calls.size() == 1);
    REQUIRE(parsed2.tool_calls[0].name == "get_weather");

    // Streaming decoder holds partial marker cleanly.
    ToolCallOutputDecoder dec(contract, 128);
    std::string streamed;
    streamed += dec.feed("Hello [TOOL_");
    REQUIRE(streamed == "Hello ");
    streamed += dec.feed(R"(CALLS]get_weather[ARGS]{"city":"Rome"})");
    REQUIRE(streamed == "Hello ");
    auto term = dec.finish(true);
    REQUIRE(term.content.empty());
    REQUIRE(term.tool_calls.size() == 1);
    REQUIRE(term.tool_calls[0].name == "get_weather");

    // Non-alphabetical JSON keys (e.g. OpenCode `edit`: filePath/oldString/newString + nested keys)
    // must preserve exact emission key order via ordered_json so Turn N+1 echoes match the
    // 200K KV prefix cache token-for-token.
    std::vector<std::string> edit_tools = {
        R"({"type":"function","function":{"name":"edit","description":"Edit","parameters":{"type":"object","properties":{"filePath":{"type":"string"},"oldString":{"type":"string"},"newString":{"type":"string"}}}}})",
    };
    auto edit_contract = build_tool_call_output_contract(edit_tools, true);
    REQUIRE(edit_contract != nullptr);
    const std::string raw_edit =
        R"([TOOL_CALLS]edit[ARGS]{"filePath": "src/a.cpp", "oldString": "foo", "newString": "bar", "meta": {"zeta": 1, "alpha": 2}})";
    auto parsed_edit = parse_mistral_tool_call_output(raw_edit, 128, *edit_contract, true);
    REQUIRE(parsed_edit.is_tool_call_response);
    REQUIRE(parsed_edit.tool_calls.size() == 1);
    REQUIRE(parsed_edit.tool_calls[0].name == "edit");
    REQUIRE(parsed_edit.tool_calls[0].arguments_json ==
            R"({"filePath":"src/a.cpp","oldString":"foo","newString":"bar","meta":{"zeta":1,"alpha":2}})");

    // Streaming decoder also preserves exact key order.
    ToolCallOutputDecoder edit_dec(edit_contract, 128);
    REQUIRE(edit_dec.feed(raw_edit).empty());
    auto edit_term = edit_dec.finish(true);
    REQUIRE(edit_term.tool_calls.size() == 1);
    REQUIRE(edit_term.tool_calls[0].arguments_json ==
            R"({"filePath":"src/a.cpp","oldString":"foo","newString":"bar","meta":{"zeta":1,"alpha":2}})");
}

void test_tekken_and_chat_with_real_file(const std::filesystem::path& tekken_path) {
    auto frontend = Frontend::load(tekken_path);
    const Tokenizer& tok = frontend.tokenizer();
    REQUIRE(tok.vocab_size() == dims::kVocab);
    REQUIRE(tok.num_special_tokens() == 1000);

    // Exact token vectors measured from mistral-common==2.0.0rc1 on NemoChonk-Nano-95B-A7B-Preview.
    const auto check_eq = [&](std::string_view text, const std::vector<int>& want) {
        const auto got = tok.encode(text, EncodeOptions{.parse_added_tokens = false});
        if (got != want) {
            std::cerr << "Token mismatch for '" << text << "':\n  got :";
            for (int id : got) std::cerr << " " << id;
            std::cerr << "\n  want:";
            for (int id : want) std::cerr << " " << id;
            std::cerr << "\n";
            std::exit(1);
        }
    };

    check_eq("\xc3\xa9", {1346});                               // NFC e-acute
    check_eq("e\xcc\x81", {1101, 6872});                        // NFD e + combining acute (no NFC!)
    check_eq("[INST]hello[/INST]", {1091, 213975, 1093, 35909, 40002, 213975, 1093});
    check_eq("Hello, world! 1234567 12 123 1234",
             {21424, 1044, 7451, 1033, 1032, 1049, 16557, 28299, 1032, 1690, 1032, 9768, 1032,
              1049, 16557});
    check_eq("   foo   bar\n\n  baz\r\n/",
             {1256, 54714, 1256, 4754, 1266, 1032, 18895, 1013, 1010, 1047});
    check_eq("camelCase PascalCase ALLCAPS ALLCAPSLower",
             {14088, 1314, 11723, 86731, 11723, 8644, 20674, 145048, 8644, 20674, 4610, 17190, 3787});
    check_eq("https://example.com/a/b/c\n", {3740, 2487, 14296, 2368, 13948, 7102, 5554, 1010});
    check_eq("{\"a\": 12345, \"b\": \"hello\\nworld\"}",
             {3745, 1097, 1557, 1032, 1690, 20500, 1044, 1418, 1098, 1557, 1418, 35909, 2246, 51482,
              23665});
    check_eq("{\"a\": 12345, \"b\": \"hello\nworld\"}",
             {3745, 1097, 1557, 1032, 1690, 20500, 1044, 1418, 1098, 1557, 1418, 35909, 1010, 51482,
              23665});

    // Basic chat encoding matches mistral-common==2.0.0rc1 token-for-token!
    PromptInput p1;
    p1.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "Hello!"});
    p1.options.reasoning_effort = ReasoningEffort::High;
    auto prep1 = frontend.prepare(p1);
    const std::vector<int> want_p1 = {1,    36,   3745, 69242, 1322, 7435,  1719, 1449, 1557,
                                      1418, 34037, 23665, 37,  3,    21424, 1033, 4};
    REQUIRE(prep1.token_ids == want_p1);

    // System + Tools + ModelSettings + multi-turn thinking + tool calls + tool results!
    PromptInput p2;
    p2.messages.push_back(ChatMessage{.role = ChatRole::System, .content = "Be brief."});
    p2.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "First?"});
    p2.messages.push_back(ChatMessage{.role = ChatRole::Assistant, .content = "One."});
    p2.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "Second?"});
    p2.options.reasoning_effort = ReasoningEffort::Max;
    p2.options.tool_jsons       = {
        R"({"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{}}}})"};
    const std::string rendered = frontend.render(p2);
    REQUIRE(rendered ==
            R"(<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]First?[/INST]One.</s>[INST]Second?[/INST])");

    // OutputSession: detects [THINK]...[/THINK] and splits reasoning vs content!
    auto session = frontend.make_output_session(prep1, StopPolicy{}, OutputOptions{});
    std::vector<TokenId> gen;
    gen.push_back(dims::kTokBeginThink);
    for (int id : tok.encode("2+2=4")) gen.push_back(id);
    gen.push_back(dims::kTokEndThink);
    for (int id : tok.encode("The answer is 4.")) gen.push_back(id);
    gen.push_back(dims::kTokEos);
    auto dec = session.preview_model(gen, 128, FinishReason::OutputLimit);
    REQUIRE(dec.finish_reason == FinishReason::StopToken);
    auto out = session.commit_preview();
    std::string reasoning, content;
    for (const auto& d : out) {
        if (d.channel == OutputChannel::Reasoning) reasoning += d.text;
        else content += d.text;
    }
    REQUIRE(reasoning == "2+2=4");
    REQUIRE(content == "The answer is 4.");

    // Thinking-safe StructuredOutputMatcher: accepts BOTH [THINK]...[/THINK]{"x":42} AND direct {"x":42}!
    ResponseFormat rf;
    rf.type        = ResponseFormatType::JsonSchema;
    rf.name        = "ans";
    rf.schema_json = R"({"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false})";
    auto m1 = frontend.make_structured_matcher(rf, false, OutputOptions{});
    REQUIRE(m1.is_token_allowed(dims::kTokBeginThink));
    REQUIRE(m1.advance_token(dims::kTokBeginThink));
    REQUIRE(m1.is_waiting_for_think_close());
    for (int id : tok.encode("Let me think about x.")) REQUIRE(m1.advance_token(id));
    REQUIRE(m1.advance_token(dims::kTokEndThink));
    REQUIRE(!m1.is_waiting_for_think_close());
    for (int id : tok.encode(R"({"x": 42})")) REQUIRE(m1.advance_token(id));
    REQUIRE(m1.advance_token(dims::kTokEos));
    REQUIRE(m1.phase() == StructuredOutputMatcher::Phase::Finished);

    // Direct JSON without [THINK]
    auto m2 = frontend.make_structured_matcher(rf, false, OutputOptions{});
    for (int id : tok.encode(R"({"x": 7})")) REQUIRE(m2.advance_token(id));
    REQUIRE(m2.advance_token(dims::kTokEos));
    REQUIRE(m2.phase() == StructuredOutputMatcher::Phase::Finished);

    // Differential check of fast indexed bitmask vs brute force in BeforeOutput and Active!
    auto m3 = frontend.make_structured_matcher(rf, false, OutputOptions{});
    std::vector<std::uint32_t> fast_mask(frontend.vocab_index()->mask_words());
    std::vector<std::uint32_t> ref_mask(frontend.vocab_index()->mask_words());
    m3.fill_token_mask(fast_mask.data(), fast_mask.size());
    m3.fill_token_mask_bruteforce(ref_mask.data(), ref_mask.size());
    REQUIRE(fast_mask == ref_mask);

    std::cout << "PASS: tekken v15 + chat + output_session + structured_output verified against real tekken.json!\n";
}

}  // namespace

int main() {
    test_pixtral_geometry();
    test_tool_call_parser();

    const char* tekken_env = std::getenv("CHONKENGINE_TEST_TEKKEN");
    if (tekken_env && tekken_env[0] != '\0' && std::filesystem::exists(tekken_env)) {
        test_tekken_and_chat_with_real_file(tekken_env);
    } else {
        std::cout << "PASS: pixtral geometry + mistral tool parser (set CHONKENGINE_TEST_TEKKEN to run full Tekken v15 suite)\n";
    }
    return 0;
}
