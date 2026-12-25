// Mistral v15 (Tekken v15 / InstructTokenizerV15) chat encoder for Mistral 5 Nano.
// Emits token IDs matching mistral-common >= 2.0.0rc1 directly:
//   <s>
//   [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
//   [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]            (at first user message if tools present)
//   [MODEL_SETTINGS]{"json_schema": ..., "reasoning_effort": "..."}[/MODEL_SETTINGS]
//   [INST]...[/INST]                                     (with [IMG]/[IMG_BREAK]/[IMG_END] for images)
//   [THINK]...[/THINK]...([TOOL_CALLS]name[ARGS]{...})</s>
//   [TOOL_RESULTS]...[/TOOL_RESULTS]
#pragma once

#include "chonkengine/types.h"
#include "text/image_processor.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace chonkengine::text {

inline constexpr std::string_view kCanonicalReasoningCloseSerialization = "[/THINK]";

struct ChatEncodeOptions {
    std::optional<ReasoningEffort> reasoning_effort;
    bool strict_reasoning_effort = false;
    bool preserve_thinking       = true;
    bool continue_final_message  = false;
    ResponseFormat response_format;
    std::vector<std::string> tool_jsons;
};

struct EncodedImagePlacement {
    ProcessedImage image;
    std::int32_t token_offset = 0;  // index of first [IMG] token in token_ids
    std::int32_t token_count  = 0;  // number of [IMG] tokens (token_rows * token_cols)
};

struct EncodedChat {
    std::vector<TokenId> token_ids;
    std::vector<EncodedImagePlacement> images;
    std::uint32_t image_tokens = 0;
    std::string rendered;  // human-readable debug decoding (special tokens preserved)
    bool starts_in_reasoning = false;
};

void check_preparation_control(const PreparationControl& control, std::string_view stage);

// Serializes a JSON value with Python's default json.dumps(obj, ensure_ascii=False) spacing
// (", " between items, ": " between key and value) while preserving object key order.
[[nodiscard]] std::string dump_python_json(std::string_view raw_json);

// Resolves and validates reasoning_effort for Mistral 5 Nano ("low", "high", "max"; default "high").
// When strict == false, maps OpenAI/agent aliases (none|off|minimal -> low, medium -> high, xhigh -> max).
[[nodiscard]] std::string resolve_mistral5_reasoning_effort(
    const std::optional<ReasoningEffort>& effort, const Tokenizer& tokenizer,
    bool strict = false);

// Encodes a full Mistral v15 chat completion prompt into Tekken v15 token IDs + processed images.
[[nodiscard]] EncodedChat encode_mistral_v15_chat(const Tokenizer& tokenizer,
                                                  const std::vector<ChatMessage>& messages,
                                                  const ChatEncodeOptions& options = {},
                                                  const PreparationControl& control = {});

}  // namespace chonkengine::text
