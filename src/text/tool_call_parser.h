// Mistral v13/v15 native tool call parser:
//   [TOOL_CALLS]<name>[ARGS]<json_object>[TOOL_CALLS]<name2>[ARGS]<json_object2>...
// Also tolerates optional [CALL_ID]<id> before [ARGS].
#pragma once

#include "chonkengine/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace chonkengine::text {

struct ToolCallOutputContract {
    struct Tool {
        std::string name;
    };

    std::vector<Tool> tools;
    bool enforce_declared_names = false;
};

struct ParsedToolCallOutput {
    bool is_tool_call_response = false;
    std::string content;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics diagnostics;
};

[[nodiscard]] std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const std::string> tool_jsons, bool enabled);

[[nodiscard]] ParsedToolCallOutput
parse_mistral_tool_call_output(const std::string& text, std::size_t max_tool_name_length,
                               const ToolCallOutputContract& contract, bool model_eos = false);

// Incrementally publishes content bytes before the first [TOOL_CALLS] marker.
// Once [TOOL_CALLS] begins, buffers the tool-call region and parses structured calls at finish().
class ToolCallOutputDecoder {
public:
    struct Terminal {
        std::string content;
        std::vector<GeneratedToolCall> tool_calls;
        ToolCallParseDiagnostics diagnostics;
    };

    ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                          std::size_t max_tool_name_length);

    [[nodiscard]] std::string feed(std::string_view text);
    [[nodiscard]] Terminal finish(bool model_eos = false);

private:
    std::shared_ptr<const ToolCallOutputContract> contract_;
    std::string pending_text_;
    std::string tool_region_;
    std::size_t max_tool_name_length_ = 128;
    bool saw_tool_marker_             = false;
    bool finished_                    = false;
};

}  // namespace chonkengine::text
