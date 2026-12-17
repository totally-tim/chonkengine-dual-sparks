#pragma once

#include "chonkengine/types.h"
#include "text/tokenizer.h"

#include <string_view>

namespace chonkengine::text {

inline constexpr std::string_view kThinkOpen  = "[THINK]";
inline constexpr std::string_view kThinkClose = "[/THINK]";

inline bool preserve_specials(const OutputOptions& output) noexcept {
    return output.raw || output.preserve_special_tokens;
}

// [THINK] and [/THINK] are reasoning delimiters; hidden control tokens do not contribute bytes.
inline std::string_view reasoning_bytes(DecodedTokenView token, bool preserve) noexcept {
    if (preserve || !token.special || token.bytes == kThinkClose || token.bytes == kThinkOpen) {
        return token.bytes;
    }
    return {};
}

}  // namespace chonkengine::text
