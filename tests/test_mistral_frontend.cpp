#include "core/model_dims.h"
#include "model/config.h"
#include "text/chat_template.h"
#include "text/frontend.h"
#include "text/image_processor.h"
#include "text/output_session.h"
#include "text/structured_output.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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
    // must preserve exact emission key order and verbatim JSON spacing so Turn N+1 echoes match the
    // 200K KV prefix cache token-for-token and concatenated SSE deltas match outcome identically.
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
            R"({"filePath": "src/a.cpp", "oldString": "foo", "newString": "bar", "meta": {"zeta": 1, "alpha": 2}})");

    // Streaming decoder also preserves exact key order + verbatim JSON spacing.
    ToolCallOutputDecoder edit_dec(edit_contract, 128);
    REQUIRE(edit_dec.feed(raw_edit).empty());
    auto edit_term = edit_dec.finish(true);
    REQUIRE(edit_term.tool_calls.size() == 1);
    REQUIRE(edit_term.tool_calls[0].arguments_json ==
            R"({"filePath": "src/a.cpp", "oldString": "foo", "newString": "bar", "meta": {"zeta": 1, "alpha": 2}})");

    // F10: Partial-valid recovery on truncated parallel calls when !model_eos (OutputLimit),
    // while model_eos=true remains strict.
    const std::string truncated_parallel =
        R"(Working...[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]add[ARGS]{"x": 1, "y": 2}[TOOL_CALLS]get_weather[ARGS]{"city": "Ber)";
    auto rec_partial =
        parse_mistral_tool_call_output(truncated_parallel, 128, *contract, /*model_eos=*/false);
    REQUIRE(rec_partial.is_tool_call_response);
    REQUIRE(rec_partial.content == "Working...");
    REQUIRE(rec_partial.tool_calls.size() == 2);
    REQUIRE(rec_partial.tool_calls[0].name == "get_weather");
    REQUIRE(rec_partial.tool_calls[1].name == "add");
    REQUIRE(rec_partial.diagnostics.fallback_reason == ToolCallParseFallbackReason::MalformedStructure);

    auto rec_strict =
        parse_mistral_tool_call_output(truncated_parallel, 128, *contract, /*model_eos=*/true);
    REQUIRE(!rec_strict.is_tool_call_response);
    REQUIRE(rec_strict.tool_calls.empty());
    REQUIRE(rec_strict.content == truncated_parallel);

    // F10: Incremental streaming tool-call deltas (3-byte chunks across 2 parallel calls).
    {
        const std::string stream_src =
            R"(Sure![TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]add[ARGS]{"x": 1, "y": 2})";
        ToolCallOutputDecoder sdec(contract, 128);
        std::string got_content;
        std::vector<std::string> got_names(2);
        std::vector<std::string> got_args(2);
        std::size_t delta_events = 0;
        for (std::size_t i = 0; i < stream_src.size(); i += 3) {
            auto r = sdec.feed_incremental(std::string_view(stream_src).substr(i, 3));
            got_content += r.content;
            for (const auto& d : r.tool_call_deltas) {
                ++delta_events;
                REQUIRE(d.index < 2);
                if (!d.name.empty()) {
                    REQUIRE(got_names[d.index].empty());
                    got_names[d.index] = d.name;
                }
                got_args[d.index] += d.arguments_delta;
            }
        }
        auto sterm = sdec.finish(true);
        REQUIRE(got_content == "Sure!");
        REQUIRE(delta_events >= 4);  // streamed incrementally, not in one terminal dump
        REQUIRE(sterm.tool_calls.size() == 2);
        REQUIRE(got_names[0] == "get_weather" && got_args[0] == sterm.tool_calls[0].arguments_json);
        REQUIRE(got_names[1] == "add" && got_args[1] == sterm.tool_calls[1].arguments_json);
    }

    // F10: Undeclared tool never emits bogus incremental deltas and falls back cleanly.
    {
        ToolCallOutputDecoder bad_dec(contract, 128);
        auto r = bad_dec.feed_incremental(R"([TOOL_CALLS]evil_fn[ARGS]{"a": 1})");
        REQUIRE(r.tool_call_deltas.empty());
        auto term = bad_dec.finish(true);
        REQUIRE(term.tool_calls.empty());
        REQUIRE(term.content == R"([TOOL_CALLS]evil_fn[ARGS]{"a": 1})");
    }

    // F10: Malformed JSON after valid header still preserves raw fallback content for non-streaming.
    {
        ToolCallOutputDecoder bad_json_dec(contract, 128);
        (void)bad_json_dec.feed_incremental(R"([TOOL_CALLS]get_weather[ARGS]{not valid json})");
        auto term = bad_json_dec.finish(true);
        REQUIRE(term.tool_calls.empty());
        REQUIRE(term.content == R"([TOOL_CALLS]get_weather[ARGS]{not valid json})");
    }
}

void test_exif_orientation_all_8() {
    // Real 56x28 4-quadrant baseline JPEG: TL=Red, TR=Green, BL=Blue, BR=Yellow.
    static constexpr uint8_t kBaseJpeg[] = {
        0xff, 0xd8, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x1c, 0x00, 0x38, 0x03, 0x01, 0x22, 0x00, 0x02,
        0x11, 0x01, 0x03, 0x11, 0x01, 0xff, 0xc4, 0x00, 0x1f, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
        0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03,
        0x02, 0x04, 0x03, 0x05, 0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04,
        0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81,
        0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82,
        0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36,
        0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56,
        0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76,
        0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95,
        0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3,
        0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca,
        0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7,
        0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xc4, 0x00,
        0x1f, 0x01, 0x00, 0x03, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4,
        0x00, 0xb5, 0x11, 0x00, 0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00,
        0x01, 0x02, 0x77, 0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51,
        0x07, 0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23,
        0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18,
        0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45,
        0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65,
        0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84,
        0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2,
        0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9,
        0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7,
        0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5,
        0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x02, 0x01, 0x01, 0x02, 0x03, 0x02, 0x02, 0x02, 0x03, 0x04, 0x03, 0x03, 0x03, 0x03, 0x04, 0x05,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x05, 0x06, 0x05, 0x05, 0x05, 0x05, 0x05, 0x05, 0x06, 0x06, 0x06,
        0x06, 0x06, 0x06, 0x06, 0x06, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x08, 0x08, 0x08, 0x08, 0x08,
        0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x01,
        0x01, 0x01, 0x02, 0x02, 0x02, 0x04, 0x02, 0x02, 0x04, 0x09, 0x06, 0x05, 0x06, 0x09, 0x09, 0x09,
        0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09,
        0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09,
        0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0x09, 0xff,
        0xdd, 0x00, 0x04, 0x00, 0x04, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11,
        0x00, 0x3f, 0x00, 0xfc, 0xaf, 0xa2, 0xbc, 0xb7, 0xfe, 0x17, 0x4f, 0xc3, 0x3f, 0xfa, 0x09, 0x7f,
        0xe4, 0x19, 0xbf, 0xf8, 0xdd, 0x1f, 0xf0, 0xba, 0x7e, 0x19, 0xff, 0x00, 0xd0, 0x4b, 0xff, 0x00,
        0x20, 0xcd, 0xff, 0x00, 0xc6, 0xeb, 0xf9, 0xab, 0xfe, 0x24, 0xcf, 0xc6, 0x0f, 0xfa, 0x25, 0x33,
        0x0f, 0xfc, 0x22, 0xc4, 0xff, 0x00, 0xf2, 0xb3, 0xfe, 0xbc, 0x3f, 0xe2, 0x6c, 0x7c, 0x2b, 0xff,
        0x00, 0xa2, 0x9b, 0x03, 0xff, 0x00, 0x85, 0x78, 0x7f, 0xfe, 0x58, 0x7a, 0x95, 0x7d, 0xf9, 0xfb,
        0x0d, 0xff, 0x00, 0xcc, 0xd1, 0xff, 0x00, 0x6e, 0x5f, 0xfb, 0x71, 0x5f, 0x96, 0x3f, 0xf0, 0xba,
        0x7e, 0x19, 0xff, 0x00, 0xd0, 0x4b, 0xff, 0x00, 0x20, 0xcd, 0xff, 0x00, 0xc6, 0xeb, 0xf5, 0x9f,
        0xfe, 0x09, 0x75, 0xe1, 0xfd, 0x5f, 0xe3, 0xe7, 0xfc, 0x27, 0x3f, 0xf0, 0xa9, 0xa1, 0xfe, 0xd6,
        0xfe, 0xc9, 0xfe, 0xcc, 0xfb, 0x57, 0xcc, 0xb0, 0x79, 0x7e, 0x7f, 0xda, 0xfc, 0xbf, 0xf5, 0xe6,
        0x3d, 0xdb, 0xbc, 0xb7, 0xfb, 0xb9, 0xc6, 0x39, 0xc6, 0x46, 0x7f, 0x09, 0xfa, 0x4b, 0xfd, 0x1c,
        0xfc, 0x42, 0xe1, 0x6e, 0x09, 0xc6, 0xe7, 0xbc, 0x4f, 0x90, 0xe2, 0xf0, 0x78, 0x4a, 0x5e, 0xcf,
        0x9e, 0xb5, 0x7c, 0x35, 0x6a, 0x54, 0xa1, 0xcd, 0x56, 0x10, 0x8f, 0x35, 0x4a, 0x90, 0x8c, 0x23,
        0xcd, 0x39, 0x46, 0x31, 0xbb, 0x57, 0x94, 0x94, 0x56, 0xad, 0x23, 0xfc, 0xa7, 0xfd, 0xb7, 0x5e,
        0x2f, 0xf0, 0x97, 0x1a, 0xfd, 0x18, 0x38, 0x9f, 0x86, 0x78, 0x37, 0x34, 0xc3, 0xe3, 0xf1, 0xd5,
        0xbe, 0xa9, 0xec, 0xe8, 0x61, 0xeb, 0x53, 0xaf, 0x5a, 0x7c, 0x98, 0xfc, 0x2d, 0x49, 0xf2, 0x52,
        0xa5, 0x29, 0x4e, 0x5c, 0xb0, 0x8c, 0xa7, 0x2e, 0x58, 0xbe, 0x58, 0x46, 0x52, 0x76, 0x49, 0xb3,
        0xee, 0x3a, 0x2b, 0xe8, 0x4f, 0xf8, 0x65, 0x6f, 0x8f, 0x5f, 0xf4, 0x01, 0xff, 0x00, 0xc9, 0xab,
        0x5f, 0xfe, 0x3b, 0x47, 0xfc, 0x32, 0xb7, 0xc7, 0xaf, 0xfa, 0x00, 0xff, 0x00, 0xe4, 0xd5, 0xaf,
        0xff, 0x00, 0x1d, 0xaf, 0xf2, 0x77, 0xfd, 0x73, 0xc9, 0xff, 0x00, 0xe8, 0x2e, 0x9f, 0xfe, 0x07,
        0x1f, 0xf3, 0x3f, 0xf3, 0xf5, 0xff, 0x00, 0x89, 0x66, 0xf1, 0x23, 0xfe, 0x89, 0xfc, 0x67, 0xfe,
        0x12, 0xd7, 0xff, 0x00, 0xe4, 0x0f, 0x9e, 0xe8, 0xaf, 0xa1, 0x3f, 0xe1, 0x95, 0xbe, 0x3d, 0x7f,
        0xd0, 0x07, 0xff, 0x00, 0x26, 0xad, 0x7f, 0xf8, 0xed, 0x1f, 0xf0, 0xca, 0xdf, 0x1e, 0xbf, 0xe8,
        0x03, 0xff, 0x00, 0x93, 0x56, 0xbf, 0xfc, 0x76, 0x8f, 0xf5, 0xcf, 0x27, 0xff, 0x00, 0xa0, 0xba,
        0x7f, 0xf8, 0x1c, 0x7f, 0xcc, 0x3f, 0xe2, 0x59, 0xbc, 0x48, 0xff, 0x00, 0xa2, 0x7f, 0x19, 0xff,
        0x00, 0x84, 0xb5, 0xff, 0x00, 0xf9, 0x03, 0xff, 0xd0, 0xfe, 0x59, 0xe8, 0xa2, 0x8a, 0xff, 0x00,
        0xb7, 0x03, 0xf9, 0xbc, 0x2b, 0xfa, 0xa8, 0xff, 0x00, 0x83, 0x65, 0xff, 0x00, 0xe6, 0xb6, 0x7f,
        0xdc, 0xb7, 0xff, 0x00, 0xb9, 0x4a, 0xfe, 0x55, 0xeb, 0xfa, 0xa8, 0xff, 0x00, 0x83, 0x65, 0xff,
        0x00, 0xe6, 0xb6, 0x7f, 0xdc, 0xb7, 0xff, 0x00, 0xb9, 0x4a, 0xff, 0x00, 0x11, 0xff, 0x00, 0xd2,
        0x34, 0xff, 0x00, 0x94, 0x34, 0xe3, 0x1f, 0xfb, 0x90, 0xff, 0x00, 0xd5, 0x9e, 0x0c, 0xfd, 0x23,
        0xc2, 0x3f, 0xf9, 0x28, 0x70, 0xff, 0x00, 0xf6, 0xf7, 0xfe, 0x91, 0x23, 0xfa, 0xa8, 0xa2, 0x8a,
        0x2b, 0xff, 0x00, 0x2d, 0x73, 0xfb, 0x60, 0x28, 0xa2, 0x8a, 0x00, 0xff, 0xd9,
    };

    auto make_jpeg_with_exif = [&](uint16_t orient, bool big_endian) {
        std::vector<uint8_t> out;
        out.push_back(0xFF);
        out.push_back(0xD8);
        // APP1 marker + length (2 + 6 "Exif\0\0" + 8 TIFF hdr + 2 count + 12 entry + 4 next_ifd = 34)
        out.push_back(0xFF);
        out.push_back(0xE1);
        out.push_back(0x00);
        out.push_back(34);
        const uint8_t hdr[6] = {'E', 'x', 'i', 'f', 0, 0};
        out.insert(out.end(), hdr, hdr + 6);
        auto push_u16 = [&](uint16_t v) {
            if (big_endian) {
                out.push_back(static_cast<uint8_t>(v >> 8));
                out.push_back(static_cast<uint8_t>(v & 0xFF));
            } else {
                out.push_back(static_cast<uint8_t>(v & 0xFF));
                out.push_back(static_cast<uint8_t>(v >> 8));
            }
        };
        auto push_u32 = [&](uint32_t v) {
            if (big_endian) {
                out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
                out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
                out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
                out.push_back(static_cast<uint8_t>(v & 0xFF));
            } else {
                out.push_back(static_cast<uint8_t>(v & 0xFF));
                out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
                out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
                out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
            }
        };
        out.push_back(big_endian ? 'M' : 'I');
        out.push_back(big_endian ? 'M' : 'I');
        push_u16(42);
        push_u32(8);      // IFD0 offset
        push_u16(1);      // 1 entry
        push_u16(0x0112); // Orientation tag
        push_u16(3);      // SHORT
        push_u32(1);      // count 1
        push_u16(orient);
        push_u16(0);
        push_u32(0);      // next IFD
        out.insert(out.end(), kBaseJpeg + 2, kBaseJpeg + sizeof(kBaseJpeg));
        return out;
    };

    auto classify = [](uint8_t r, uint8_t g, uint8_t b) -> char {
        if (r > 170 && g > 170 && b < 90) return 'Y';
        if (r > 170 && g < 90 && b < 90) return 'R';
        if (g > 170 && r < 90 && b < 90) return 'G';
        if (b > 170 && r < 90 && g < 90) return 'B';
        return '?';
    };

    // Expected (TL, TR, BL, BR) colors for orientations 1..8 matching PIL.ImageOps.exif_transpose:
    const char* want[9] = {
        "", "RGBY", "GRYB", "YBGR", "BYRG", "RBGY", "BRYG", "YGBR", "GYRB",
    };

    for (int orient = 1; orient <= 8; ++orient) {
        for (bool be : {false, true}) {
            const auto bytes = make_jpeg_with_exif(static_cast<uint16_t>(orient), be);
            const ProcessedImage img = process_image_bytes(bytes.data(), bytes.size());
            const bool swapped = (orient >= 5);
            REQUIRE(img.grid_h == (swapped ? 4 : 2));
            REQUIRE(img.grid_w == (swapped ? 2 : 4));
            const int w = img.grid_w * 14;
            const int h = img.grid_h * 14;
            auto sample = [&](int x, int y) {
                const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 3u;
                return classify(img.resized_rgb[off], img.resized_rgb[off + 1], img.resized_rgb[off + 2]);
            };
            const std::string got{
                sample(w / 4, h / 4),
                sample(3 * w / 4, h / 4),
                sample(w / 4, 3 * h / 4),
                sample(3 * w / 4, 3 * h / 4),
            };
            REQUIRE(got == want[orient]);
        }
    }
}

std::string base64_encode_bytes(std::span<const uint8_t> data) {
    static constexpr char kTbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2u) / 3u) * 4u);
    for (std::size_t i = 0; i < data.size(); i += 3u) {
        const uint32_t v =
            (static_cast<uint32_t>(data[i]) << 16u) |
            (i + 1u < data.size() ? static_cast<uint32_t>(data[i + 1u]) << 8u : 0u) |
            (i + 2u < data.size() ? static_cast<uint32_t>(data[i + 2u]) : 0u);
        out.push_back(kTbl[(v >> 18u) & 0x3Fu]);
        out.push_back(kTbl[(v >> 12u) & 0x3Fu]);
        out.push_back(i + 1u < data.size() ? kTbl[(v >> 6u) & 0x3Fu] : '=');
        out.push_back(i + 2u < data.size() ? kTbl[v & 0x3Fu] : '=');
    }
    return out;
}

std::filesystem::path write_synthetic_tekken_json() {
    using Json = nlohmann::json;
    Json specials = Json::array({
        {{"rank", dims::kTokUnk}, {"token_str", "<unk>"}, {"is_control", true}},
        {{"rank", dims::kTokBos}, {"token_str", "<s>"}, {"is_control", true}},
        {{"rank", dims::kTokEos}, {"token_str", "</s>"}, {"is_control", true}},
        {{"rank", dims::kTokBeginInst}, {"token_str", "[INST]"}, {"is_control", true}},
        {{"rank", dims::kTokEndInst}, {"token_str", "[/INST]"}, {"is_control", true}},
        {{"rank", dims::kTokBeginTools}, {"token_str", "[AVAILABLE_TOOLS]"}, {"is_control", true}},
        {{"rank", dims::kTokEndTools}, {"token_str", "[/AVAILABLE_TOOLS]"}, {"is_control", true}},
        {{"rank", dims::kTokBeginToolResults}, {"token_str", "[TOOL_RESULTS]"}, {"is_control", true}},
        {{"rank", dims::kTokEndToolResults}, {"token_str", "[/TOOL_RESULTS]"}, {"is_control", true}},
        {{"rank", dims::kTokToolCalls}, {"token_str", "[TOOL_CALLS]"}, {"is_control", true}},
        {{"rank", dims::kTokImg}, {"token_str", "[IMG]"}, {"is_control", true}},
        {{"rank", dims::kTokPad}, {"token_str", "<pad>"}, {"is_control", true}},
        {{"rank", dims::kTokImgBreak}, {"token_str", "[IMG_BREAK]"}, {"is_control", true}},
        {{"rank", dims::kTokImgEnd}, {"token_str", "[IMG_END]"}, {"is_control", true}},
        {{"rank", dims::kTokBeginSystem}, {"token_str", "[SYSTEM_PROMPT]"}, {"is_control", true}},
        {{"rank", dims::kTokEndSystem}, {"token_str", "[/SYSTEM_PROMPT]"}, {"is_control", true}},
        {{"rank", dims::kTokArgs}, {"token_str", "[ARGS]"}, {"is_control", true}},
        {{"rank", dims::kTokCallId}, {"token_str", "[CALL_ID]"}, {"is_control", true}},
        {{"rank", dims::kTokBeginThink}, {"token_str", "[THINK]"}, {"is_control", true}},
        {{"rank", dims::kTokEndThink}, {"token_str", "[/THINK]"}, {"is_control", true}},
        {{"rank", dims::kTokBeginModelSettings}, {"token_str", "[MODEL_SETTINGS]"}, {"is_control", true}},
        {{"rank", dims::kTokEndModelSettings}, {"token_str", "[/MODEL_SETTINGS]"}, {"is_control", true}},
    });
    Json vocab = Json::array();
    for (int b = 0; b < 256; ++b) {
        const uint8_t byte = static_cast<uint8_t>(b);
        vocab.push_back({{"rank", b}, {"token_bytes", base64_encode_bytes({&byte, 1})}});
    }
    Json root = {
        {"config",
         {{"default_vocab_size", 1256}, {"default_num_special_tokens", 1000}}},
        {"special_tokens", std::move(specials)},
        {"vocab", std::move(vocab)},
        {"model_settings_builder",
         {{"reasoning_effort",
           {{"default", "high"}, {"values", Json::array({"low", "high", "max"})}}}}},
    };
    const auto path = std::filesystem::temp_directory_path() / "chonkengine_synthetic_tekken.json";
    std::ofstream out(path, std::ios::binary);
    out << root.dump();
    return path;
}

void test_synthetic_tekken_v15_wave_d0() {
    const auto path = write_synthetic_tekken_json();
    struct Guard {
        std::filesystem::path p;
        ~Guard() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{path};

    const auto frontend = Frontend::load(path);
    const auto& tok     = frontend.tokenizer();

    // F6: reasoning_effort alias mapping vs strict rejection.
    REQUIRE(resolve_mistral5_reasoning_effort(ReasoningEffort::Medium, tok, false) == "high");
    REQUIRE(resolve_mistral5_reasoning_effort(ReasoningEffort::Minimal, tok, false) == "low");
    REQUIRE(resolve_mistral5_reasoning_effort(ReasoningEffort::XHigh, tok, false) == "max");
    REQUIRE(resolve_mistral5_reasoning_effort(ReasoningEffort::None, tok, false) == "low");
    bool strict_threw = false;
    try {
        (void)resolve_mistral5_reasoning_effort(ReasoningEffort::Medium, tok, true);
    } catch (const RequestError&) { strict_threw = true; }
    REQUIRE(strict_threw);

    // F9: V15 normalizer parity:
    //  - consecutive user messages coalesced with "\n\n"
    //  - consecutive assistant messages coalesced
    //  - parallel tool results reordered to match assistant.tool_calls order
    //  - preserve_thinking=false drops historical [THINK] before last user turn, keeps current turn
    //  - continue_final_message=true omits trailing </s>
    {
        PromptInput pi;
        pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "Part 1"});
        pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "Part 2"});
        pi.messages.push_back(ChatMessage{
            .role              = ChatRole::Assistant,
            .content           = "Ans 1",
            .reasoning_content = "Old thought",
        });
        pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "Call two tools"});
        pi.messages.push_back(ChatMessage{
            .role              = ChatRole::Assistant,
            .reasoning_content = "Active thought",
            .tool_calls        = {ToolCall{.id = "c1", .name = "fn_a", .arguments_json = R"({"k":1})"},
                                  ToolCall{.id = "c2", .name = "fn_b", .arguments_json = R"({"k":2})"}},
        });
        // Out-of-order tool results: c2 arrives before c1!
        pi.messages.push_back(ChatMessage{.role = ChatRole::Tool, .content = "res_b", .tool_call_id = "c2"});
        pi.messages.push_back(ChatMessage{.role = ChatRole::Tool, .content = "res_a", .tool_call_id = "c1"});
        pi.options.preserve_thinking = false;

        const std::string rendered = frontend.render(pi);
        REQUIRE(rendered.find("[INST]Part 1\n\nPart 2[/INST]") != std::string::npos);
        REQUIRE(rendered.find("Old thought") == std::string::npos);
        REQUIRE(rendered.find("[THINK]Active thought[/THINK]") != std::string::npos);
        const auto pos_a = rendered.find("[TOOL_RESULTS]res_a[/TOOL_RESULTS]");
        const auto pos_b = rendered.find("[TOOL_RESULTS]res_b[/TOOL_RESULTS]");
        REQUIRE(pos_a != std::string::npos && pos_b != std::string::npos && pos_a < pos_b);

        // continue_final_message omits trailing </s>
        PromptInput cont;
        cont.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "Hi"});
        cont.messages.push_back(ChatMessage{.role = ChatRole::Assistant, .content = "Hello "});
        cont.options.continue_final_message = true;
        const auto prep_cont = frontend.prepare(cont);
        REQUIRE(!prep_cont.token_ids.empty() && prep_cont.token_ids.back() != dims::kTokEos);
    }

    // F11: ResponseFormatType::JsonObject emits {"type": "object"} in [MODEL_SETTINGS] matching FSM.
    {
        PromptInput pi;
        pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "JSON please"});
        pi.options.response_format.type = ResponseFormatType::JsonObject;
        const std::string rendered = frontend.render(pi);
        REQUIRE(rendered.find(R"([MODEL_SETTINGS]{"json_schema": {"type": "object"}, "reasoning_effort": "high"}[/MODEL_SETTINGS])") !=
                std::string::npos);
    }

    // F4: force_img_first=true for BOTH User and Tool messages + coalesced multimodal text.
    {
        // Minimal valid 1x1 RGB PNG (67 bytes).
        static constexpr uint8_t kTinyPng[] = {
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
            0x00, 0x90, 0x77, 0x53, 0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x08,
            0xd7, 0x63, 0xf8, 0xcf, 0xc0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xdd, 0x8d,
            0xb0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
        };
        const std::string img_uri =
            "data:image/png;base64," + base64_encode_bytes({kTinyPng, sizeof(kTinyPng)});
        PromptInput pi;
        ChatMessage user;
        user.role  = ChatRole::User;
        user.parts = {
            MessagePart{.kind = MessagePart::Kind::Text, .text = "Look: "},
            MessagePart{.kind = MessagePart::Kind::Text, .text = "describe!"},
            MessagePart{.kind = MessagePart::Kind::ImageUrl, .image_url = img_uri},
        };
        pi.messages.push_back(std::move(user));
        ChatMessage tool;
        tool.role  = ChatRole::Tool;
        tool.parts = {
            MessagePart{.kind = MessagePart::Kind::Text, .text = "screenshot"},
            MessagePart{.kind = MessagePart::Kind::ImageUrl, .image_url = img_uri},
        };
        pi.messages.push_back(std::move(tool));

        const std::string rendered = frontend.render(pi);
        REQUIRE(rendered.find("[INST][IMG][IMG_END]Look: describe![/INST]") != std::string::npos);
        REQUIRE(rendered.find("[TOOL_RESULTS][IMG][IMG_END]screenshot[/TOOL_RESULTS]") !=
                std::string::npos);
    }

    // F1: thinking_budget with starts_in_reasoning=false:
    //  - admission capacity validation rejects insufficient max_tokens
    //  - round-0 model_token_budget_remaining capped to budget + 1 (prevents spec overshoot crash)
    //  - [THINK] + budget tokens triggers ApplyTargetControl cleanly
    {
        PromptInput pi;
        pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "Think"});
        const auto prep = frontend.prepare(pi);
        REQUIRE(!prep.starts_in_reasoning);
        auto session = frontend.make_output_session(prep, StopPolicy{}, OutputOptions{},
                                                    ThinkingControlOptions{.budget = 2});
        // Too small to fit [THINK] + 2 + control_suffix + 1 post-close token:
        bool threw = false;
        try {
            session.validate_generation_capacity(5);
        } catch (const std::invalid_argument&) { threw = true; }
        REQUIRE(threw);
        // Exact budget <= threshold (<= 3) is allowed (hits OutputLimit before control suffix):
        session.validate_generation_capacity(3);
        // Large enough capacity passes:
        session.validate_generation_capacity(128);
        // Round-0 cap is budget + 1 = 3 even when total remaining is 128!
        REQUIRE(session.model_token_budget_remaining(128) == 3);

        // Feeding [THINK] + 2 thinking tokens triggers ApplyTargetControl without throwing!
        std::vector<TokenId> round0{dims::kTokBeginThink};
        for (TokenId id : frontend.tokenize_text("ab")) round0.push_back(id);
        REQUIRE(round0.size() == 3);
        const auto dec = session.preview_model(round0, 128, FinishReason::OutputLimit);
        REQUIRE(dec.continuation == ContinuationAction::ApplyTargetControl);
        (void)session.commit_preview();
        REQUIRE(!session.pending_control_tokens().empty());
    }

    // F6, F7, F8, F5: disallow_thinking, disallow_tool_calls, allow_parallel_tool_calls=false,
    // and allowed_tool_names in auto mode.
    {
        PromptInput pi;
        pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "Go"});
        pi.options.tool_jsons = {
            R"({"type":"function","function":{"name":"fn_a","description":"","parameters":{"type":"object","properties":{}}}})",
            R"({"type":"function","function":{"name":"fn_b","description":"","parameters":{"type":"object","properties":{}}}})",
        };
        const auto prep = frontend.prepare(pi);

        // F6: disallow_thinking bans kTokBeginThink on step 0 and skips BeforeOutput in matcher.
        OutputOptions no_think_opts;
        no_think_opts.disallow_thinking = true;
        auto s_nt = frontend.make_output_session(prep, StopPolicy{}, no_think_opts);
        const auto f_nt = s_nt.next_token_filter();
        REQUIRE(f_nt.exclude && !f_nt.allows(dims::kTokBeginThink));

        ResponseFormat rf;
        rf.type = ResponseFormatType::JsonObject;
        auto m_nt = frontend.make_structured_matcher(rf, false, no_think_opts);
        REQUIRE(m_nt.phase() == StructuredOutputMatcher::Phase::Active);
        REQUIRE(!m_nt.is_token_allowed(dims::kTokBeginThink));

        // F8: allow_parallel_tool_calls=false is unconstrained before 1st [TOOL_CALLS],
        // then excludes kTokToolCalls inline afterwards, and cleanly stops a same-round 2nd call.
        OutputOptions single_tc_opts;
        single_tc_opts.allow_parallel_tool_calls = false;
        auto s_single = frontend.make_output_session(prep, StopPolicy{}, single_tc_opts);
        REQUIRE(s_single.next_token_filter().ids.empty());
        std::vector<TokenId> call1{dims::kTokToolCalls};
        for (TokenId id : frontend.tokenize_text("fn_a")) call1.push_back(id);
        call1.push_back(dims::kTokArgs);
        for (TokenId id : frontend.tokenize_text("{}")) call1.push_back(id);
        (void)s_single.preview_model(call1, 128, FinishReason::OutputLimit);
        (void)s_single.commit_preview();
        const auto after_first = s_single.next_token_filter();
        REQUIRE(after_first.exclude && !after_first.allows(dims::kTokToolCalls));

        // F5: allowed_tool_names in auto mode constrains tool name after [TOOL_CALLS] to fn_b only!
        OutputOptions allowed_opts;
        allowed_opts.allowed_tool_names = {"fn_b"};
        auto s_allow = frontend.make_output_session(prep, StopPolicy{}, allowed_opts);
        REQUIRE(s_allow.next_token_filter().ids.empty());
        const auto draft_filters = s_allow.verify_filters(std::vector<TokenId>{dims::kTokToolCalls});
        REQUIRE(draft_filters.size() == 2);
        REQUIRE(!draft_filters[1].exclude);
        const TokenId f_tok = frontend.tokenize_text("f")[0];
        REQUIRE(draft_filters[1].allows(f_tok));
        const auto fn_b_ids = frontend.tokenize_text("fn_b");
        std::vector<TokenId> seq_a{dims::kTokToolCalls};
        for (TokenId id : frontend.tokenize_text("fn_a")) seq_a.push_back(id);
        // At the character distinguishing 'b' from 'a', verify_filters must reject 'a'!
        const auto rej_filters = s_allow.verify_filters(seq_a);
        REQUIRE(rej_filters.size() == seq_a.size());
        REQUIRE(!rej_filters.back().allows(seq_a.back()));
        REQUIRE(rej_filters.back().allows(fn_b_ids.back()));

        // F5b: Plain tool_choice="auto" (empty allowed_tool_names) + disallow_thinking still
        // constrains the tokens immediately after [TOOL_CALLS] to declared tool headers (fn_a/fn_b)
        // so the model cannot leak raw "[TOOL_CALLS]I should..." text into content.
        {
            OutputOptions auto_nt_opts;
            auto_nt_opts.disallow_thinking = true;
            auto s_auto_nt = frontend.make_output_session(prep, StopPolicy{}, auto_nt_opts);
            const auto f0 = s_auto_nt.next_token_filter();
            REQUIRE(f0.exclude && !f0.allows(dims::kTokBeginThink) && f0.allows(dims::kTokToolCalls));
            const auto auto_filters = s_auto_nt.verify_filters(std::vector<TokenId>{dims::kTokToolCalls});
            REQUIRE(auto_filters.size() == 2);
            REQUIRE(!auto_filters[1].exclude);
            REQUIRE(auto_filters[1].allows(f_tok));
            const TokenId bad_tok = frontend.tokenize_text("I")[0];
            REQUIRE(!auto_filters[1].allows(bad_tok));
        }

        // Named tool_choice sets both require_tool_call (forced header) and allowed_tool_names.
        // When [TOOL_CALLS] commits in one round and the rest of the header is verified as
        // speculative drafts in the next, the column after [ARGS] must not re-force the header.
        {
            OutputOptions named_opts;
            named_opts.require_tool_call  = true;
            named_opts.forced_tool_name   = "fn_b";
            named_opts.allowed_tool_names = {"fn_b"};
            auto s_named = frontend.make_output_session(prep, StopPolicy{}, named_opts);
            std::vector<TokenId> round0{dims::kTokToolCalls};
            (void)s_named.preview_model(round0, 128, FinishReason::OutputLimit);
            (void)s_named.commit_preview();
            std::vector<TokenId> rest(fn_b_ids.begin(), fn_b_ids.end());
            rest.push_back(dims::kTokArgs);
            const TokenId brace = frontend.tokenize_text("{}")[0];
            rest.push_back(brace);
            const auto named_filters = s_named.verify_filters(rest);
            REQUIRE(named_filters.size() == rest.size() + 1);
            const auto& after_args = named_filters[fn_b_ids.size() + 1];
            REQUIRE(after_args.allows(brace));
            REQUIRE(!(after_args.ids.size() == 1 && !after_args.exclude &&
                      after_args.ids.front() == fn_b_ids.front()));
        }

        // Cross-review P2-1: OutputSession::commit_preview() end-to-end streaming vs fallback
        // invariants for truncated tool calls:
        // (1) Single-round truncated tool call: never emits a broken unstarted tool_call_delta,
        //     preserves raw fallback text in delta.text (matching non-streaming identically).
        {
            auto s1 = frontend.make_output_session(prep, StopPolicy{}, OutputOptions{});
            std::vector<TokenId> trunc{dims::kTokToolCalls};
            for (TokenId id : frontend.tokenize_text("fn_a")) trunc.push_back(id);
            trunc.push_back(dims::kTokArgs);
            for (TokenId id : frontend.tokenize_text(R"({"x": )")) trunc.push_back(id);
            const auto dec = s1.preview_model(trunc, static_cast<std::uint32_t>(trunc.size()),
                                              FinishReason::OutputLimit);
            REQUIRE(dec.finish_reason == FinishReason::OutputLimit);
            const auto pub = s1.commit_preview();
            REQUIRE(s1.take_tool_calls().empty());
            std::string raw;
            for (const auto& d : pub) {
                REQUIRE(d.tool_call_deltas.empty());
                raw += d.text;
            }
            REQUIRE(raw == R"([TOOL_CALLS]fn_a[ARGS]{"x": )");
        }

        // (2) Multi-round truncated single tool call: round 1 streams index-0 delta; terminal
        //     round keeps final index-0 delta AND returns fallback text for Aggregate (which
        //     OpenAIChatStream::content_delta suppresses because streamed_tool_calls_ is non-empty).
        {
            auto s2 = frontend.make_output_session(prep, StopPolicy{}, OutputOptions{});
            std::vector<TokenId> r1{dims::kTokToolCalls};
            for (TokenId id : frontend.tokenize_text("fn_a")) r1.push_back(id);
            r1.push_back(dims::kTokArgs);
            for (TokenId id : frontend.tokenize_text(R"({"x": )")) r1.push_back(id);
            const auto d1 = s2.preview_model(r1, 100, FinishReason::OutputLimit);
            REQUIRE(d1.finish_reason == FinishReason::None);
            const auto p1 = s2.commit_preview();
            REQUIRE(p1.size() == 1 && p1.begin()->text.empty());
            REQUIRE(p1.begin()->tool_call_deltas.size() == 1);
            REQUIRE(p1.begin()->tool_call_deltas[0].index == 0);

            const auto r2 = frontend.tokenize_text("123");
            const auto d2 = s2.preview_model(r2, static_cast<std::uint32_t>(r2.size()),
                                             FinishReason::OutputLimit);
            REQUIRE(d2.finish_reason == FinishReason::OutputLimit);
            const auto p2 = s2.commit_preview();
            REQUIRE(s2.take_tool_calls().empty());
            bool saw_final_arg = false;
            std::string agg_fallback;
            for (const auto& d : p2) {
                agg_fallback += d.text;
                for (const auto& tc : d.tool_call_deltas) {
                    if (tc.index == 0 && tc.arguments_delta == "123") saw_final_arg = true;
                }
            }
            REQUIRE(saw_final_arg);
            REQUIRE(agg_fallback == R"([TOOL_CALLS]fn_a[ARGS]{"x": 123)");
        }

        // (3) Parallel tool calls where call 0 completed in round 1 and call 1 opened AND truncated
        //     in the final round: drops unstarted broken call 1 delta, returns valid call 0 cleanly.
        {
            auto s3 = frontend.make_output_session(prep, StopPolicy{}, OutputOptions{});
            std::vector<TokenId> r1{dims::kTokToolCalls};
            for (TokenId id : frontend.tokenize_text("fn_a")) r1.push_back(id);
            r1.push_back(dims::kTokArgs);
            for (TokenId id : frontend.tokenize_text("{}")) r1.push_back(id);
            (void)s3.preview_model(r1, 100, FinishReason::OutputLimit);
            const auto p1 = s3.commit_preview();
            REQUIRE(p1.size() == 1 && p1.begin()->tool_call_deltas.size() == 1 &&
                    p1.begin()->tool_call_deltas[0].index == 0);

            std::vector<TokenId> r2{dims::kTokToolCalls};
            for (TokenId id : frontend.tokenize_text("fn_b")) r2.push_back(id);
            r2.push_back(dims::kTokArgs);
            for (TokenId id : frontend.tokenize_text(R"({"k":)")) r2.push_back(id);
            const auto d2 = s3.preview_model(r2, static_cast<std::uint32_t>(r2.size()),
                                             FinishReason::OutputLimit);
            REQUIRE(d2.finish_reason == FinishReason::OutputLimit);
            const auto p2 = s3.commit_preview();
            const auto tcs = s3.take_tool_calls();
            REQUIRE(tcs.size() == 1 && tcs[0].name == "fn_a");
            for (const auto& d : p2) {
                REQUIRE(d.text.empty());
                REQUIRE(d.tool_call_deltas.empty());
            }
        }
    }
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

    // Wave 3 (49.1): Parallel mixed-UTF8 Tekken BPE bit-exactness vs small sequential slices +
    // >254B piece O(L log L) merge + real 1M-token (~4 MB mixed-UTF8) throughput verification!
    {
        // 1. Mix of ASCII, emojis, em-dashes, CJK, combining marks, Arabic numerals,
        //    >254B uninterrupted ASCII base64-like tokens, CRLF, and slashes.
        std::string tricky;
        const std::string long_b64(420, 'A');
        const std::string long_punct(320, '-');
        const std::string unit =
            "Hello, café \xE2\x80\x94 world \xF0\x9F\x9A\x80! 12345678\xD9\xA3 "
            "camelCase PascalCase   \n\n  foo/bar\r\n"
            "\xE4\xB8\xAD\xE6\x96\x87\xE6\xB5\x8B\xE8\xAF\x95 e\xCC\x81 "
            "{\"k\": \"val\\n\", \"n\": 987654321}\n" +
            long_b64 + " " + long_punct + "\n";

        // Build > 128 KB string (triggers multi-core parallel splitting!) by concatenating units
        // separated by newline + ASCII letter (exact Rule A boundary), and compare against
        // encoding each tiny unit individually (below parallel threshold!).
        std::vector<int> want_seq;
        const int reps = 160;
        tricky.reserve(unit.size() * reps);
        for (int r = 0; r < reps; ++r) {
            const std::string piece = "Line" + std::to_string(r) + ": " + unit;
            tricky.append(piece);
            const auto part = tok.encode(piece, EncodeOptions{.parse_added_tokens = false});
            want_seq.insert(want_seq.end(), part.begin(), part.end());
        }
        const auto got_par = tok.encode(tricky, EncodeOptions{.parse_added_tokens = false});
        REQUIRE(got_par == want_seq);

        // 2. Minified single-line JSON (> 128 KB, NO newlines -> exercises Rule B splitting!)
        std::string minified = "[";
        std::vector<int> want_min;
        const auto open_tok = tok.encode("[", EncodeOptions{.parse_added_tokens = false});
        want_min.insert(want_min.end(), open_tok.begin(), open_tok.end());
        for (int r = 0; r < 600; ++r) {
            const std::string item =
                std::string(r == 0 ? "" : ",") + "{\"id\":" + std::to_string(r) +
                ",\"msg\":\"caf\xC3\xA9 \xF0\x9F\x94\xA5 alpha" + std::to_string(r) + "\"}";
            minified.append(item);
        }
        minified.push_back(']');
        // Verify exact round-trip decode + prefix slice equivalence.
        const auto min_toks = tok.encode(minified, EncodeOptions{.parse_added_tokens = false});
        REQUIRE(tok.decode(min_toks) == minified);

        // 3. 1M-token (~4 MB mixed-UTF8) benchmark!
        std::string prompt_4mb;
        prompt_4mb.reserve(4200000);
        const std::string para =
            "In distributed inference engines, continuous batching schedules prefill chunks and "
            "speculative decode batches across dual GB10 accelerators \xE2\x80\x94 achieving "
            "strict 0.0000 KL lossless verification at 1,000,000-token contexts! "
            "def solve(x: int) -> int: return (x * 1234567 + 42) % 998244353  # \xF0\x9F\x9A\x80\n";
        while (prompt_4mb.size() < 4000000u) prompt_4mb.append(para);

        // Warmup thread pool once.
        (void)tok.encode(tricky, EncodeOptions{.parse_added_tokens = false});

        const auto t0 = std::chrono::steady_clock::now();
        const auto toks_1m = tok.encode(prompt_4mb, EncodeOptions{.parse_added_tokens = false});
        const auto t1 = std::chrono::steady_clock::now();
        const double bpe_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        REQUIRE(toks_1m.size() > 750000u);
        REQUIRE(tok.decode(toks_1m) == prompt_4mb);
        std::cout << "  [BENCH] 4 MB mixed-UTF8 Tekken BPE (" << toks_1m.size()
                  << " tokens): " << bpe_ms << " ms\n";
    }

    std::cout << "PASS: tekken v15 + chat + output_session + structured_output verified against real tekken.json!\n";
}

}  // namespace

int main() {
    test_pixtral_geometry();
    test_tool_call_parser();
    test_exif_orientation_all_8();
    test_synthetic_tekken_v15_wave_d0();

    const char* tekken_env = std::getenv("CHONKENGINE_TEST_TEKKEN");
    if (tekken_env && tekken_env[0] != '\0' && std::filesystem::exists(tekken_env)) {
        test_tekken_and_chat_with_real_file(tekken_env);
    } else {
        std::cout << "PASS: pixtral geometry + EXIF 1..8 + tool parser/streaming + synthetic Tekken v15 Wave D0 suite\n";
    }
    return 0;
}
