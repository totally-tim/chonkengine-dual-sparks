// Modified for chonkengine-dual-sparks from qwengine-dual-sparks/src/text/unicode.h. See NOTICE.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace chonkengine::text::unicode_internal {

struct CodepointSpan {
    std::int32_t value = 0;
    std::size_t offset = 0;
    std::size_t length = 0;
};

std::string normalize_nfc(std::string_view text);
CodepointSpan utf8_codepoint_at(std::string_view text, std::size_t offset,
                                std::string_view context);
std::vector<CodepointSpan> utf8_codepoints(std::string_view text, std::string_view context);
std::string codepoint_to_utf8(std::int32_t codepoint);

enum class WordClass { LetterOrMark, Number, Whitespace, Other };

WordClass non_ascii_word_class(std::int32_t cp) noexcept;

inline WordClass word_class(std::int32_t cp) noexcept {
    if (cp >= 128) return non_ascii_word_class(cp);
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return WordClass::LetterOrMark;
    if (cp >= '0' && cp <= '9') return WordClass::Number;
    if (cp == ' ' || (cp >= '\t' && cp <= '\r')) return WordClass::Whitespace;
    return WordClass::Other;
}

inline bool is_whitespace(std::int32_t cp) noexcept {
    return word_class(cp) == WordClass::Whitespace;
}

// Fine-grained Unicode category bitmask for Tekken v15 pre-tokenization regex:
//   U = \p{Lu} | \p{Lt} | \p{Lm} | \p{Lo} | \p{M}
//   L = \p{Ll} | \p{Lm} | \p{Lo} | \p{M}
//   Letter = \p{L}  (Lu | Ll | Lt | Lm | Lo)
//   Number = \p{N}  (Nd | Nl | No)
//   Space  = \s     (White_Space: ASCII \t\n\v\f\r ' ' + U+0085 + Zs/Zl/Zp)
enum TekkenFlags : std::uint8_t {
    kTkNone   = 0,
    kTkUpper  = 1u << 0u,  // Lu | Lt | Lm | Lo | M
    kTkLower  = 1u << 1u,  // Ll | Lm | Lo | M
    kTkLetter = 1u << 2u,  // \p{L}
    kTkNumber = 1u << 3u,  // \p{N}
    kTkSpace  = 1u << 4u,  // \s
};

std::uint8_t non_ascii_tekken_flags(std::int32_t cp) noexcept;

inline std::uint8_t tekken_flags(std::int32_t cp) noexcept {
    if (cp >= 128) return non_ascii_tekken_flags(cp);
    if (cp >= 'A' && cp <= 'Z') return kTkUpper | kTkLetter;
    if (cp >= 'a' && cp <= 'z') return kTkLower | kTkLetter;
    if (cp >= '0' && cp <= '9') return kTkNumber;
    if (cp == ' ' || (cp >= '\t' && cp <= '\r')) return kTkSpace;
    return kTkNone;
}

}  // namespace chonkengine::text::unicode_internal
