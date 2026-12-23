// Nesting guard for untrusted JSON. nlohmann::json parses and destroys iteratively but dump() and our
// own walkers recurse, so a few hundred KB of "[[[[..." overflows the stack.
#pragma once

#include <cstddef>
#include <string_view>

namespace chonkengine::text {

inline constexpr std::size_t kMaxJsonDepth = 256;

// Exact for valid JSON. Invalid text may be misjudged, but the parser rejects it anyway.
[[nodiscard]] inline bool json_exceeds_depth(std::string_view raw,
                                             std::size_t limit = kMaxJsonDepth) noexcept {
    std::size_t depth = 0;
    bool in_string    = false;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        if (in_string) {
            if (c == '\\') ++i;
            else if (c == '"') in_string = false;
        } else if (c == '"') {
            in_string = true;
        } else if (c == '[' || c == '{') {
            if (++depth > limit) return true;
        } else if ((c == ']' || c == '}') && depth > 0) {
            --depth;
        }
    }
    return false;
}

} // namespace chonkengine::text
