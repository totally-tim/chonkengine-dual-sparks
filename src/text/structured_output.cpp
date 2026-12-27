#include "text/structured_output.h"

#ifdef CHONKENGINE_HAVE_BLOOD_HOST
#include "chonk_blood_runtime.h"
#endif

#include "text/reasoning.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace chonkengine::text {
namespace {

using Json        = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

constexpr std::size_t kMaxStackDepth       = 64;
constexpr std::size_t kMaxActiveThreads    = 128;
constexpr std::uint8_t kMaxWsBytes         = 32;
constexpr std::uint8_t kMaxIntDigits       = 22;
constexpr std::uint8_t kMaxFracDigits      = 24;
constexpr std::uint8_t kMaxExpDigits       = 3;

constexpr std::uint32_t kNodeAnyJson    = 0;
constexpr std::uint32_t kNodeOpenObject = 1;
constexpr std::uint32_t kNodeAnyArray   = 2;
constexpr std::uint32_t kNodeAnyString  = 3;
constexpr std::uint32_t kNodeAnyNumber  = 4;
constexpr std::uint32_t kNodeBoolean    = 5;
constexpr std::uint32_t kNodeNull       = 6;
constexpr std::uint32_t kBuiltinNodes   = 7;

constexpr bool is_json_ws(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

constexpr bool is_digit(unsigned char c) noexcept { return c >= '0' && c <= '9'; }

constexpr bool is_hex(unsigned char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

constexpr bool is_simple_escape(unsigned char c) noexcept {
    return c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' ||
           c == 't';
}

constexpr bool is_json_post_value_byte(unsigned char c) noexcept {
    return is_json_ws(c) || c == ',' || c == '}' || c == ']';
}

inline void set_bit(std::uint32_t* mask, std::size_t id) noexcept {
    mask[id >> 5] |= (1u << (id & 31u));
}

inline void or_masks(std::uint32_t* dst, const std::uint32_t* src, std::size_t words) noexcept {
#ifdef CHONKENGINE_HAVE_BLOOD_HOST
    if (words >= 64 && dst != src && chonkengine::blood_host::ensure_thread_registered()) {
        (void)chonk_blood_or_and_popcount(dst, words, src, words);
        if (chonk_host_last_trap_code() == 0) {
            return;
        }
    }
#endif
    for (std::size_t i = 0; i < words; ++i) { dst[i] |= src[i]; }
}

inline std::size_t count_mask_bits(const std::uint32_t* mask, std::size_t words) noexcept {
#ifdef CHONKENGINE_HAVE_BLOOD_HOST
    if (words >= 32 && chonkengine::blood_host::ensure_thread_registered()) {
        const std::uint64_t total = chonk_blood_count_mask_bits(mask, words);
        if (chonk_host_last_trap_code() == 0) {
            return static_cast<std::size_t>(total);
        }
    }
#endif
    std::size_t total = 0;
    for (std::size_t i = 0; i < words; ++i) { total += static_cast<std::size_t>(std::popcount(mask[i])); }
    return total;
}

// Classifies a UTF-8 lead byte; returns false if invalid or continuation byte.
bool utf8_lead_info(unsigned char b, std::uint8_t& rem, std::uint8_t& min1,
                    std::uint8_t& max1) noexcept {
    if (b >= 0xC2 && b <= 0xDF) {
        rem  = 1;
        min1 = 0x80;
        max1 = 0xBF;
        return true;
    }
    if (b == 0xE0) {
        rem  = 2;
        min1 = 0xA0;
        max1 = 0xBF;
        return true;
    }
    if ((b >= 0xE1 && b <= 0xEC) || (b >= 0xEE && b <= 0xEF)) {
        rem  = 2;
        min1 = 0x80;
        max1 = 0xBF;
        return true;
    }
    if (b == 0xED) {
        rem  = 2;
        min1 = 0x80;
        max1 = 0x9F;
        return true;
    }
    if (b == 0xF0) {
        rem  = 3;
        min1 = 0x90;
        max1 = 0xBF;
        return true;
    }
    if (b >= 0xF1 && b <= 0xF3) {
        rem  = 3;
        min1 = 0x80;
        max1 = 0xBF;
        return true;
    }
    if (b == 0xF4) {
        rem  = 3;
        min1 = 0x80;
        max1 = 0x8F;
        return true;
    }
    return false;
}

// -----------------------------------------------------------------------------------------------
// Integer range feasibility helpers using __int128 (zero overflow for full int64 range).

bool parse_int128(std::string_view s, __int128& out) noexcept {
    if (s.empty()) return false;
    std::size_t i = 0;
    bool neg      = false;
    if (s[0] == '-') {
        neg = true;
        i   = 1;
        if (i == s.size()) return false;
    }
    __int128 val = 0;
    for (; i < s.size(); ++i) {
        if (!is_digit(static_cast<unsigned char>(s[i]))) return false;
        val = val * 10 + (s[i] - '0');
        if (val > (__int128(1) << 100)) return false;
    }
    out = neg ? -val : val;
    return true;
}

bool int_value_in_range(std::string_view s, std::optional<std::int64_t> lo,
                        std::optional<std::int64_t> hi) noexcept {
    if (!lo && !hi) return true;
    __int128 val = 0;
    if (!parse_int128(s, val)) return false;
    if (lo && val < static_cast<__int128>(*lo)) return false;
    if (hi && val > static_cast<__int128>(*hi)) return false;
    return true;
}

// Returns true iff `prefix` (one of "-", "0", "-0", "d...", "-d...") can be extended by 0 or more
// digits (respecting RFC 8259 no-leading-zero rules) to reach an integer in [lo, hi].
bool int_prefix_can_reach(std::string_view prefix, std::optional<std::int64_t> lo,
                          std::optional<std::int64_t> hi) noexcept {
    if (!lo && !hi) return true;
    const __int128 min_v = lo ? static_cast<__int128>(*lo) : static_cast<__int128>(std::numeric_limits<std::int64_t>::min());
    const __int128 max_v = hi ? static_cast<__int128>(*hi) : static_cast<__int128>(std::numeric_limits<std::int64_t>::max());
    if (min_v > max_v) return false;

    if (prefix == "-") {
        // Can produce any integer <= 0 (RFC 8259 allows -0, which equals 0).
        return min_v <= 0;
    }
    if (prefix == "0" || prefix == "-0") {
        // Cannot append digits to leading 0; value is exactly 0.
        return min_v <= 0 && 0 <= max_v;
    }

    __int128 base = 0;
    if (!parse_int128(prefix, base)) return false;

    // Check k = 0 (terminating right now) and k >= 1 additional digits.
    const bool neg     = prefix[0] == '-';
    __int128 pow10     = 1;
    const std::size_t max_add = (prefix.size() < kMaxIntDigits) ? (kMaxIntDigits - prefix.size()) : 0;
    for (std::size_t k = 0; k <= max_add; ++k) {
        __int128 r_lo, r_hi;
        if (!neg) {
            r_lo = base * pow10;
            r_hi = r_lo + (pow10 - 1);
            if (r_lo > max_v) return false;
        } else {
            r_hi = base * pow10;
            r_lo = r_hi - (pow10 - 1);
            if (r_hi < min_v) return false;
        }
        if (r_lo <= max_v && r_hi >= min_v) return true;
        if (pow10 > (__int128(1) << 90)) break;
        pow10 *= 10;
    }
    return false;
}

// -----------------------------------------------------------------------------------------------
// Permissive string/number analyzers for VocabIndex startup classification.

enum class StrTokenOutcome : std::uint8_t {
    Invalid,
    StayNormal,   // stays in normal string state, utf8_rem == 0, never closed
    EndEscape,    // ends in Escape or UnicodeHex
    EndUtf8,      // ends with utf8_rem > 0
    CloseOnly,    // closes '"' at the very last byte
    CloseSuffix,  // closes '"' before the last byte
};

struct StrTokenAnalysis {
    StrTokenOutcome outcome = StrTokenOutcome::Invalid;
    std::uint16_t cp_len    = 0;
};

// Count an escape when its first backslash is consumed. In particular a pair
// of UTF-16 surrogate escapes is one scalar, just like the same UTF-8 bytes.
using StringMode = StructuredOutputMatcher::Frame::StringMode;

bool advance_escape(StringMode& mode, std::uint8_t& rem, unsigned char b) noexcept {
    using M = StringMode;
    const auto lower = b | 0x20;
    switch (mode) {
    case M::Escape:
        if (is_simple_escape(b)) {
            mode = M::Normal;
            return true;
        }
        if (b != 'u') return false;
        mode = M::UnicodeHex;
        rem = 4;
        return true;
    case M::UnicodeHex:
        if (!is_hex(b)) return false;
        if (rem == 4 && lower == 'd') mode = M::UnicodeD;
        if (--rem == 0) mode = M::Normal;
        return true;
    case M::UnicodeD:
        if (!is_hex(b) || lower >= 'c') return false;  // DC00–DFFF without a high surrogate
        mode = (b == '8' || b == '9' || lower == 'a' || lower == 'b')
                   ? M::HighSurrogate : M::UnicodeHex;
        rem = 2;
        return true;
    case M::HighSurrogate:
        if (!is_hex(b)) return false;
        if (--rem == 0) mode = M::LowSurrogateBackslash;
        return true;
    case M::LowSurrogateBackslash:
        if (b != '\\') return false;
        mode = M::LowSurrogateU;
        return true;
    case M::LowSurrogateU:
        if (b != 'u') return false;
        mode = M::LowSurrogateD;
        return true;
    case M::LowSurrogateD:
        if (lower != 'd') return false;
        mode = M::LowSurrogateRange;
        return true;
    case M::LowSurrogateRange:
        if (lower < 'c' || lower > 'f') return false;
        mode = M::UnicodeHex;
        rem = 2;
        return true;
    case M::Normal: return false;
    }
    return false;
}

StrTokenAnalysis simulate_string_from(std::string_view bytes,
                                      StructuredOutputMatcher::Frame::StringMode mode,
                                      std::uint8_t hex_rem) noexcept {
    using Mode = StructuredOutputMatcher::Frame::StringMode;
    std::uint8_t utf8_rem = 0;
    std::uint8_t utf8_min = 0x80;
    std::uint8_t utf8_max = 0xBF;
    std::uint16_t cp      = 0;

    for (std::size_t i = 0; i < bytes.size(); ++i) {
        const auto b = static_cast<unsigned char>(bytes[i]);
        if (b < 0x20) return {};

        if (utf8_rem > 0) {
            if (b < utf8_min || b > utf8_max) return {};
            --utf8_rem;
            utf8_min = 0x80;
            utf8_max = 0xBF;
            continue;
        }

        if (mode != Mode::Normal) {
            if (!advance_escape(mode, hex_rem, b)) return {};
            continue;
        }

        // Mode::Normal, utf8_rem == 0
        if (b == '"') {
            if (i + 1 == bytes.size()) {
                return {StrTokenOutcome::CloseOnly, cp};
            }
            return {StrTokenOutcome::CloseSuffix, cp};
        }
        if (b == '\\') {
            mode = Mode::Escape;
            ++cp;
            continue;
        }
        if (b < 0x80) {
            ++cp;
            continue;
        }
        if (!utf8_lead_info(b, utf8_rem, utf8_min, utf8_max)) return {};
        ++cp;
    }

    if (utf8_rem > 0) return {StrTokenOutcome::EndUtf8, cp};
    if (mode != Mode::Normal) return {StrTokenOutcome::EndEscape, cp};
    return {StrTokenOutcome::StayNormal, cp};
}

using NumState = StructuredOutputMatcher::Frame::NumState;

bool number_complete(NumState state) noexcept {
    return state == NumState::Zero || state == NumState::IntDigits ||
           state == NumState::FracDigits || state == NumState::ExpDigits;
}

std::optional<NumState> advance_number(NumState state, unsigned char c) noexcept {
    switch (state) {
    case NumState::Start:
        if (c == '-') return NumState::AfterMinus;
        [[fallthrough]];
    case NumState::AfterMinus:
        if (c == '0') return NumState::Zero;
        if (is_digit(c)) return NumState::IntDigits;
        break;
    case NumState::IntDigits:
        if (is_digit(c)) return NumState::IntDigits;
        [[fallthrough]];
    case NumState::Zero:
        if (c == '.') return NumState::AfterDot;
        if (c == 'e' || c == 'E') return NumState::AfterExp;
        break;
    case NumState::FracDigits:
        if (c == 'e' || c == 'E') return NumState::AfterExp;
        [[fallthrough]];
    case NumState::AfterDot:
        if (is_digit(c)) return NumState::FracDigits;
        break;
    case NumState::AfterExp:
        if (c == '+' || c == '-') return NumState::AfterExpSign;
        [[fallthrough]];
    case NumState::AfterExpSign:
    case NumState::ExpDigits:
        if (is_digit(c)) return NumState::ExpDigits;
        break;
    }
    return std::nullopt;
}

bool number_dfa_can_consume(std::string_view bytes, NumState state) noexcept {
    for (const unsigned char c : bytes) {
        const auto next = advance_number(state, c);
        if (!next) return number_complete(state) && is_json_post_value_byte(c);
        state = *next;
    }
    return true;
}

bool matches_keyword_token(std::string_view tail, std::string_view kw) noexcept {
    if (tail.size() <= kw.size()) {
        return kw.starts_with(tail);
    }
    return tail.starts_with(kw) && is_json_post_value_byte(static_cast<unsigned char>(tail[kw.size()]));
}

// -----------------------------------------------------------------------------------------------
// Schema compilation helpers

std::string unescape_json_pointer_segment(std::string_view seg) {
    std::string out;
    out.reserve(seg.size());
    for (std::size_t i = 0; i < seg.size(); ++i) {
        if (seg[i] == '~' && i + 1 < seg.size()) {
            if (seg[i + 1] == '1') {
                out.push_back('/');
                ++i;
                continue;
            }
            if (seg[i + 1] == '0') {
                out.push_back('~');
                ++i;
                continue;
            }
        }
        out.push_back(seg[i]);
    }
    return out;
}

const OrderedJson* resolve_json_pointer(const OrderedJson& root, std::string_view ref) {
    if (ref == "#") return &root;
    if (!ref.starts_with("#/")) return nullptr;
    const OrderedJson* cur = &root;
    std::size_t pos        = 2;
    while (pos <= ref.size()) {
        const std::size_t slash = ref.find('/', pos);
        const std::string_view raw_seg =
            (slash == std::string_view::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
        const std::string seg = unescape_json_pointer_segment(raw_seg);
        if (cur->is_object()) {
            auto it = cur->find(seg);
            if (it == cur->end()) return nullptr;
            cur = &(*it);
        } else if (cur->is_array()) {
            std::size_t idx = 0;
            try {
                idx = std::stoull(seg);
            } catch (...) {
                return nullptr;
            }
            if (idx >= cur->size()) return nullptr;
            cur = &(*cur)[idx];
        } else {
            return nullptr;
        }
        if (slash == std::string_view::npos) break;
        pos = slash + 1;
    }
    return cur;
}

bool json_matches_declared_type(const OrderedJson& v, std::string_view type_name) noexcept {
    if (type_name == "null") return v.is_null();
    if (type_name == "boolean") return v.is_boolean();
    if (type_name == "integer") {
        if (v.is_number_integer()) return true;
        if (v.is_number_float()) {
            const double d = v.get<double>();
            return std::isfinite(d) && std::trunc(d) == d;
        }
        return false;
    }
    if (type_name == "number") return v.is_number();
    if (type_name == "string") return v.is_string();
    if (type_name == "array") return v.is_array();
    if (type_name == "object") return v.is_object();
    return false;
}

std::string canonical_json_literal(const OrderedJson& v) {
    return v.dump(-1, ' ', false, OrderedJson::error_handler_t::replace);
}

std::uint32_t parse_nonneg_u32(const OrderedJson& v, const char* name) {
    if (!v.is_number_integer()) {
        throw std::invalid_argument(std::string("JSON schema '") + name + "' must be an integer");
    }
    if (v.is_number_unsigned()) {
        const auto u = v.get<std::uint64_t>();
        if (u > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument(std::string("JSON schema '") + name + "' out of range");
        }
        return static_cast<std::uint32_t>(u);
    }
    const auto s = v.get<std::int64_t>();
    if (s < 0 || s > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument(std::string("JSON schema '") + name + "' must be nonnegative");
    }
    return static_cast<std::uint32_t>(s);
}

double parse_finite_number(const OrderedJson& v, const char* name) {
    if (!v.is_number()) {
        throw std::invalid_argument(std::string("JSON schema '") + name + "' must be a number");
    }
    const double d = v.get<double>();
    if (!std::isfinite(d)) {
        throw std::invalid_argument(std::string("JSON schema '") + name + "' must be finite");
    }
    return d;
}

// A double loses integer precision above 2^53. Keep integer JSON literals
// exact and apply exclusive offsets in a wider type before narrowing.
std::int64_t integer_bound(const OrderedJson& v, const char* name, bool lower, bool exclusive) {
    __int128 bound;
    if (v.is_number_unsigned()) {
        bound = v.get<std::uint64_t>();
    } else if (v.is_number_integer()) {
        bound = v.get<std::int64_t>();
    } else {
        const double value = std::clamp(parse_finite_number(v, name), -0x1p64, 0x1p64);
        const double rounded = lower ? std::ceil(value) : std::floor(value);
        bound = static_cast<__int128>(rounded);
        exclusive = exclusive && rounded == value;
    }
    if (exclusive) bound += lower ? 1 : -1;
    constexpr __int128 lo = std::numeric_limits<std::int64_t>::min();
    constexpr __int128 hi = std::numeric_limits<std::int64_t>::max();
    if ((lower && bound > hi) || (!lower && bound < lo)) {
        throw std::invalid_argument("JSON schema integer bounds contain no int64 value");
    }
    return static_cast<std::int64_t>(std::clamp(bound, lo, hi));
}

} // namespace

// Compare decimal spellings without rounding them to double. A nonzero
// magnitude is a power of ten and a zero-padded sequence of significant digits.
class CompiledSchema::NumberRange {
    using Digits = std::array<std::uint8_t, kMaxIntDigits + kMaxFracDigits>;

    struct Decimal {
        Digits digits{};
        int order = 0;
        int sign = 1;
        std::size_t used = 0;
        std::string_view exponent;
        int power = 0;
        bool has_exponent = false;

        // The number DFA has already validated the syntax, including partial prefixes.
        explicit Decimal(std::string_view text) noexcept {
            if (text.starts_with('-')) {
                sign = -1;
                text.remove_prefix(1);
            }
            const auto e = text.find_first_of("eE");
            const auto mantissa = text.substr(0, e);
            order = static_cast<int>(std::min(mantissa.size(), mantissa.find('.'))) - 1;
            for (const char c : mantissa) {
                if (c == '.') continue;
                if (!used && c == '0') --order;
                else digits[used++] = static_cast<std::uint8_t>(c - '0');
            }
            if (e == std::string_view::npos) return;
            has_exponent = true;
            exponent = text.substr(e + 1);
            for (const char c : exponent) {
                if (is_digit(c)) power = power * 10 + c - '0';
            }
            if (exponent.starts_with('-')) power = -power;
        }
    };

    struct Bound {
        Digits digits;
        int order;
        int sign;
        bool exclusive;

        Bound(const Decimal& d, bool strict)
            : digits(d.digits), order(d.order + d.power), sign(d.used ? d.sign : 0), exclusive(strict) {}

        static Bound parse(const OrderedJson& value, const char* name, bool exclusive) {
            if (value.is_number_integer()) return Bound(Decimal(value.dump()), exclusive);
            // The request parser stores fractional bounds as doubles. Use the
            // shortest round-trip decimal, so e.g. 0.45751 stays 0.45751.
            std::array<char, 32> spelling;
            const auto [end, error] = std::to_chars(spelling.data(), spelling.data() + spelling.size(),
                                                    parse_finite_number(value, name),
                                                    std::chars_format::general);
            if (error != std::errc{}) throw std::invalid_argument("invalid numeric bound");
            return Bound(Decimal(std::string_view(spelling.data(), end - spelling.data())), exclusive);
        }

        int compare(const Bound& other) const noexcept {
            if (sign != other.sign) return sign - other.sign;
            if (order != other.order) return sign * (order - other.order);
            if (digits == other.digits) return 0;
            return digits < other.digits ? -sign : sign;
        }
    };

    std::optional<Bound> lower_, upper_;
    bool zero_allowed_ = true;

    static bool exponent_possible(const Decimal& d, int lo, int hi, bool final) noexcept {
        if (lo > hi) return false;
        if (final) return lo <= d.power && d.power <= hi;
        if (d.exponent.empty()) return true;
        const bool neg = d.exponent.front() == '-';
        const auto start = neg || d.exponent.front() == '+' ? 1u : 0u;
        int first = std::abs(d.power);
        int last = first;
        for (auto size = d.exponent.size() - start; size <= kMaxExpDigits; ++size) {
            if ((neg ? -last : first) <= hi && (neg ? -first : last) >= lo) return true;
            first *= 10;
            last = last * 10 + 9;
        }
        return false;
    }

    // At a fixed precision, a narrow open interval can lie strictly between
    // adjacent representable values. Round its lower endpoint inward to check.
    static bool fits_precision(const Bound& lo, const Bound& hi, std::size_t precision) noexcept {
        auto first = lo.digits;
        std::fill(first.begin() + precision, first.end(), 0);
        if (first < lo.digits || lo.exclusive) {
            while (precision && first[precision - 1] == 9) first[--precision] = 0;
            if (!precision) return false;
            ++first[precision - 1];
        }
        return first < hi.digits || (!hi.exclusive && first == hi.digits);
    }

public:
    static int compare(const OrderedJson& a, const OrderedJson& b, const char* name) {
        return Bound::parse(a, name, false).compare(Bound::parse(b, name, false));
    }

    explicit NumberRange(const OrderedJson& schema) {
        auto tighten = [&](const char* name, bool lower, bool exclusive) {
            if (!schema.contains(name)) return;
            const auto bound = Bound::parse(schema.at(name), name, exclusive);
            auto& current = lower ? lower_ : upper_;
            if (!current) {
                current = bound;
            } else {
                const int cmp = bound.compare(*current);
                if ((lower ? cmp > 0 : cmp < 0) || (cmp == 0 && exclusive)) current = bound;
            }
        };
        tighten("minimum", true, false);
        tighten("maximum", false, false);
        tighten("exclusiveMinimum", true, true);
        tighten("exclusiveMaximum", false, true);
        if (lower_ && upper_) {
            const int cmp = lower_->compare(*upper_);
            if (cmp > 0 || (cmp == 0 && (lower_->exclusive || upper_->exclusive))) {
                throw std::invalid_argument("JSON schema numeric bounds are unsatisfiable");
            }
        }
        zero_allowed_ = (!lower_ || lower_->sign < 0 || (!lower_->sign && !lower_->exclusive)) &&
                        (!upper_ || upper_->sign > 0 || (!upper_->sign && !upper_->exclusive));
    }

    bool allows(std::string_view text, bool final) const noexcept {
        const Decimal d(text);
        if (!d.used && zero_allowed_) return true;
        const auto& lo = d.sign > 0 ? lower_ : upper_;
        const auto& hi = d.sign > 0 ? upper_ : lower_;
        if (hi && hi->sign != d.sign) return false;

        // Before the exponent, extend the significant prefix with zeros and
        // nines. The three-digit exponent can reach any finite schema endpoint.
        auto first = d.digits, last = first;
        if (!final && !d.has_exponent) {
            const auto dot = text.find('.');
            std::size_t spare = kMaxFracDigits;
            if (dot != std::string_view::npos) {
                spare -= text.size() - dot - 1;
            } else if (d.used || text == "-") {
                spare += kMaxIntDigits - text.size();
            }
            if (!d.used) {
                if (!spare) return false;
                first[0] = 1;
            }
            std::fill(last.begin() + d.used, last.begin() + d.used + spare, 9);
            if (lo && lo->sign == d.sign && hi && lo->order == hi->order &&
                !fits_precision(*lo, *hi, d.used + spare)) return false;
        } else if (!d.used) {
            return false;
        }

        // If a mantissa misses an endpoint at the same order, shift it
        // one decade toward the valid interval.
        int min_power = -std::numeric_limits<int>::max();
        int max_power = std::numeric_limits<int>::max();
        if (lo && lo->sign == d.sign) {
            min_power = lo->order - d.order;
            if (last < lo->digits || (lo->exclusive && last == lo->digits)) ++min_power;
        }
        if (hi) {
            max_power = hi->order - d.order;
            if (first > hi->digits || (hi->exclusive && first == hi->digits)) --max_power;
        }
        return exponent_possible(d, min_power, max_power, final);
    }
};

namespace {

class SchemaCompiler {
public:
    explicit SchemaCompiler(const OrderedJson& root) : root_(root) {
        nodes_.resize(kBuiltinNodes);
        nodes_[kNodeAnyJson].kind = CompiledSchema::NodeKind::AnyJson;

        nodes_[kNodeOpenObject].kind                 = CompiledSchema::NodeKind::Object;
        nodes_[kNodeOpenObject].allow_additional     = true;
        nodes_[kNodeOpenObject].additional_schema_id = kNodeAnyJson;

        nodes_[kNodeAnyArray].kind           = CompiledSchema::NodeKind::Array;
        nodes_[kNodeAnyArray].item_schema_id = kNodeAnyJson;

        nodes_[kNodeAnyString].kind = CompiledSchema::NodeKind::String;
        nodes_[kNodeAnyNumber].kind = CompiledSchema::NodeKind::Number;

        nodes_[kNodeBoolean].kind     = CompiledSchema::NodeKind::LiteralSet;
        nodes_[kNodeBoolean].literals = {"false", "true"};

        nodes_[kNodeNull].kind     = CompiledSchema::NodeKind::LiteralSet;
        nodes_[kNodeNull].literals = {"null"};
    }

    void filter_literals(const CompiledSchema& schema, std::vector<CompiledSchema::Node>& nodes) const;

    std::uint32_t compile(const OrderedJson& schema) {
        const std::uint32_t root_id = compile_node(schema, 0);
        // Verify no unguarded direct cycle (a node that reaches itself without consuming a token).
        std::vector<std::uint8_t> state(nodes_.size(), 0);  // 0=unvisited, 1=visiting, 2=done
        check_nonguarded_cycles(root_id, state);
        return root_id;
    }

    std::vector<CompiledSchema::Node> take_nodes() { return std::move(nodes_); }

private:
    std::uint32_t alloc_node() {
        const auto id = static_cast<std::uint32_t>(nodes_.size());
        nodes_.emplace_back();
        return id;
    }

    void check_nonguarded_cycles(std::uint32_t id, std::vector<std::uint8_t>& state) const {
        if (state[id] == 2) return;
        if (state[id] == 1) {
            throw std::invalid_argument("JSON schema contains an unguarded direct $ref/anyOf cycle");
        }
        state[id] = 1;
        const auto& n = nodes_[id];
        if (n.kind == CompiledSchema::NodeKind::AnyOf) {
            for (std::uint32_t b : n.branches) check_nonguarded_cycles(b, state);
        }
        state[id] = 2;
    }

    // Keep the object layout used by Pydantic/OpenAPI clients while combining
    // repeated constraints on the same property.
    void merge_constraints(OrderedJson& out, const OrderedJson& schema, int depth,
                           std::unordered_set<const OrderedJson*>& seen) {
        if (seen.contains(&schema)) return;
        if (depth > 128) throw std::invalid_argument("JSON schema allOf nesting too deep");
        if (schema.is_boolean() && schema.get<bool>()) return;
        if (!schema.is_object()) throw std::invalid_argument("invalid allOf branch");
        if (schema.contains("$ref")) {
            const auto& ref = schema.at("$ref");
            const auto* target = ref.is_string()
                ? resolve_json_pointer(root_, ref.get_ref<const std::string&>()) : nullptr;
            if (!target) throw std::invalid_argument("JSON schema unresolved $ref inside allOf");
            merge_constraints(out, *target, depth + 1, seen);
        }
        if (schema.contains("allOf")) {
            const auto& branches = schema.at("allOf");
            if (!branches.is_array() || branches.empty()) {
                throw std::invalid_argument("JSON schema 'allOf' must be a non-empty array");
            }
            for (const auto& sub : branches) merge_constraints(out, sub, depth + 1, seen);
        }
        for (const auto& [key, val] : schema.items()) {
            if (key == "allOf" || key == "$ref") continue;
            if (!out.contains(key)) {
                out[key] = val;
                continue;
            }
            auto& prev = out[key];
            if (key == "required") {
                if (!val.is_array() || !prev.is_array())
                    throw std::invalid_argument("JSON schema required must be an array");
                for (const auto& k : val) prev.push_back(k);
            } else if (key == "properties") {
                if (!val.is_object() || !prev.is_object())
                    throw std::invalid_argument("JSON schema properties must be an object");
                for (const auto& [name, prop] : val.items()) {
                    if (prev.contains(name)) {
                        combine_into(prev[name], prop);
                    } else {
                        prev[name] = prop;
                    }
                }
            } else if (key == "additionalProperties" || key == "items") {
                combine_into(prev, val);
            } else if (key == "minimum" || key == "exclusiveMinimum" ||
                       key == "maximum" || key == "exclusiveMaximum") {
                const auto cmp = CompiledSchema::NumberRange::compare(val, prev, key.c_str());
                const bool lower = key == "minimum" || key == "exclusiveMinimum";
                if (lower ? cmp > 0 : cmp < 0) prev = val;
            } else if (key == "minItems" || key == "minProperties" || key == "minLength") {
                prev = std::max(parse_nonneg_u32(prev, key.c_str()), parse_nonneg_u32(val, key.c_str()));
            } else if (key == "maxItems" || key == "maxProperties" || key == "maxLength") {
                prev = std::min(parse_nonneg_u32(prev, key.c_str()), parse_nonneg_u32(val, key.c_str()));
            } else if (key == "type" && prev != val) {
                auto overlap = OrderedJson::array();
                for (const auto& a : prev) {
                    for (const auto& b : val) {
                        if (a == b) overlap.push_back(a);
                        if ((a == "number" && b == "integer") || (a == "integer" && b == "number"))
                            overlap.push_back("integer");
                    }
                }
                if (overlap.empty()) throw std::invalid_argument("incompatible allOf types");
                prev = std::move(overlap);
            } else if (key == "enum") {
                if (!val.is_array() || !prev.is_array())
                    throw std::invalid_argument("JSON schema enum must be an array");
                std::unordered_set<std::string> keep;
                for (const auto& x : val) keep.insert(canonical_json_literal(x));
                OrderedJson common = OrderedJson::array();
                for (const auto& x : prev) if (keep.contains(canonical_json_literal(x))) common.push_back(x);
                prev = std::move(common);
            } else if ((key == "const" || key == "anyOf" || key == "oneOf" || key == "prefixItems") &&
                       canonical_json_literal(prev) != canonical_json_literal(val)) {
                throw std::invalid_argument("incompatible allOf constraints on " + key);
            }
        }
        seen.insert(&schema);
    }

    // Extends one flat allOf. Wrapping the previous result each time nests two levels per branch, and
    // a shallow schema with thousands of branches then overflows the stack.
    static void combine_into(OrderedJson& a, const OrderedJson& b) {
        if (a.is_boolean()) {
            if (a.get<bool>()) a = b;
        } else if (b.is_boolean()) {
            if (!b.get<bool>()) a = b;
        } else if (a.is_object() && a.size() == 1 && a.contains("allOf") && a.at("allOf").is_array()) {
            a.at("allOf").push_back(b);
        } else {
            OrderedJson branches = OrderedJson::array();
            branches.push_back(std::move(a));
            branches.push_back(b);
            a = OrderedJson::object();
            a["allOf"] = std::move(branches);
        }
    }

    static bool is_constraint(std::string_view key) {
        return key == "type" || key == "enum" || key == "const" || key == "anyOf" ||
               key == "oneOf" || key == "minimum" || key == "maximum" || key == "exclusiveMinimum" ||
               key == "exclusiveMaximum" || key == "minLength" || key == "maxLength" ||
               key == "properties" || key == "required" || key == "additionalProperties" ||
               key == "minProperties" || key == "maxProperties" || key == "items" ||
               key == "prefixItems" || key == "minItems" || key == "maxItems";
    }

    std::uint32_t literal_constraint(const OrderedJson& schema, int depth) {
        OrderedJson rest = OrderedJson::object();
        for (const auto& [key, val] : schema.items()) {
            if (key != "enum" && key != "const" && key != "type" && is_constraint(key)) rest[key] = val;
        }
        if (rest.empty()) return kNodeAnyJson;
        // A bound only affects values of its own type. An untyped enum can
        // still contain other JSON kinds, even if a numeric minimum is set.
        if (schema.contains("type")) {
            rest["type"] = schema.at("type");
        } else {
            rest["type"] = {"number", "string", "array", "object", "boolean", "null"};
        }
        return compile_node(rest, depth + 1);
    }

    std::uint32_t compile_node(const OrderedJson& schema, int depth) {
        if (depth > 128) {
            throw std::invalid_argument("JSON schema exceeds maximum compilation nesting depth");
        }
        if (schema.is_boolean()) {
            if (schema.get<bool>()) return kNodeAnyJson;
            throw std::invalid_argument("JSON schema 'false' is unsatisfiable");
        }
        if (!schema.is_object()) {
            throw std::invalid_argument("JSON schema must be an object or boolean");
        }

        bool merge = schema.contains("allOf");
        if (schema.contains("$ref")) {
            for (const auto& entry : schema.items()) merge |= is_constraint(entry.key());
        }
        if (merge) {
            OrderedJson merged = OrderedJson::object();
            std::unordered_set<const OrderedJson*> seen;
            merge_constraints(merged, schema, depth, seen);
            return compile_node(merged, depth + 1);
        }

        // Handle $ref
        if (schema.contains("$ref")) {
            if (!schema.at("$ref").is_string()) {
                throw std::invalid_argument("JSON schema '$ref' must be a string");
            }
            const std::string ref = schema.at("$ref").get<std::string>();
            if (auto act_it = active_ref_container_depth_.find(ref);
                act_it != active_ref_container_depth_.end()) {
                if (act_it->second == container_depth_) {
                    throw std::invalid_argument(
                        "JSON schema contains an unguarded direct $ref cycle: " + ref);
                }
                return ref_ids_.at(ref);
            }
            if (auto it = ref_ids_.find(ref); it != ref_ids_.end()) {
                return it->second;
            }
            const OrderedJson* target = resolve_json_pointer(root_, ref);
            if (target == nullptr) {
                throw std::invalid_argument("JSON schema unresolved $ref: " + ref);
            }
            // Pre-allocate slot before recursing so mutually/self-recursive object/array schemas
            // resolve cleanly to a fixed node ID.
            const std::uint32_t slot = alloc_node();
            ref_ids_.emplace(ref, slot);
            active_ref_container_depth_.emplace(ref, container_depth_);
            const std::uint32_t compiled = compile_node(*target, depth + 1);
            active_ref_container_depth_.erase(ref);
            if (compiled == slot) {
                throw std::invalid_argument("JSON schema has unguarded direct $ref cycle: " + ref);
            }
            nodes_[slot] = nodes_[compiled];
            if (nodes_[slot].kind == CompiledSchema::NodeKind::LiteralSet) {
                if (const auto it = literal_checks_.find(compiled); it != literal_checks_.end()) {
                    literal_checks_.emplace(slot, it->second);
                }
            }
            return slot;
        }

        // Validate optional declared type list up front so const/enum/branches check against it.
        std::vector<std::string> declared_types;
        if (schema.contains("type")) {
            const auto& tv = schema.at("type");
            auto check_type_name = [](const std::string& t) {
                if (t != "object" && t != "array" && t != "string" && t != "integer" &&
                    t != "number" && t != "boolean" && t != "null") {
                    throw std::invalid_argument("JSON schema unsupported type: " + t);
                }
            };
            if (tv.is_string()) {
                const std::string t = tv.get<std::string>();
                check_type_name(t);
                declared_types.push_back(t);
            } else if (tv.is_array()) {
                if (tv.empty()) {
                    throw std::invalid_argument("JSON schema 'type' array must not be empty");
                }
                for (const auto& item : tv) {
                    if (!item.is_string()) {
                        throw std::invalid_argument("JSON schema 'type' array entries must be strings");
                    }
                    const std::string t = item.get<std::string>();
                    check_type_name(t);
                    if (std::find(declared_types.begin(), declared_types.end(), t) ==
                        declared_types.end()) {
                        declared_types.push_back(t);
                    }
                }
            } else {
                throw std::invalid_argument("JSON schema 'type' must be a string or array of strings");
            }
        }

        auto matches_any_declared_type = [&](const OrderedJson& val) {
            if (declared_types.empty()) return true;
            for (const auto& t : declared_types) {
                if (json_matches_declared_type(val, t)) return true;
            }
            return false;
        };

        if (schema.contains("const") || schema.contains("enum")) {
            const auto constraint = literal_constraint(schema, depth);
            const auto fixed = schema.find("const");
            std::vector<std::string> lits;
            if (schema.contains("enum")) {
                const auto& arr = schema.at("enum");
                if (!arr.is_array() || arr.empty()) {
                    throw std::invalid_argument("JSON schema 'enum' must be a non-empty array");
                }
                lits.reserve(arr.size());
                const auto target = fixed == schema.end() ? std::string{} : canonical_json_literal(*fixed);
                for (const auto& item : arr) {
                    if (!matches_any_declared_type(item)) continue;
                    auto text = canonical_json_literal(item);
                    if (fixed == schema.end() || text == target) lits.push_back(std::move(text));
                }
                std::sort(lits.begin(), lits.end());
                lits.erase(std::unique(lits.begin(), lits.end()), lits.end());
            } else if (matches_any_declared_type(*fixed)) {
                lits.push_back(canonical_json_literal(*fixed));
            }
            if (lits.empty()) throw std::invalid_argument("JSON schema has no compatible literals");
            const auto id = alloc_node();
            nodes_[id].kind     = CompiledSchema::NodeKind::LiteralSet;
            nodes_[id].literals = std::move(lits);
            if (constraint != kNodeAnyJson) literal_checks_.emplace(id, constraint);
            return id;
        }

        // Handle anyOf / oneOf
        const bool has_any_of = schema.contains("anyOf");
        const bool has_one_of = schema.contains("oneOf");
        if (has_any_of || has_one_of) {
            const char* key = has_any_of ? "anyOf" : "oneOf";
            const auto& arr = schema.at(key);
            if (!arr.is_array() || arr.empty()) {
                throw std::invalid_argument(std::string("JSON schema '") + key +
                                            "' must be a non-empty array");
            }
            std::vector<std::uint32_t> branches;
            branches.reserve(arr.size());
            for (const auto& b : arr) {
                branches.push_back(compile_node(b, depth + 1));
            }
            if (branches.size() == 1) return branches[0];
            const std::uint32_t id = alloc_node();
            nodes_[id].kind        = CompiledSchema::NodeKind::AnyOf;
            nodes_[id].branches    = std::move(branches);
            return id;
        }

        // Handle multi-type array (e.g. ["string", "null"])
        if (declared_types.size() > 1) {
            std::vector<std::uint32_t> branches;
            branches.reserve(declared_types.size());
            for (const auto& t : declared_types) {
                branches.push_back(compile_typed(schema, t, depth + 1));
            }
            const std::uint32_t id = alloc_node();
            nodes_[id].kind        = CompiledSchema::NodeKind::AnyOf;
            nodes_[id].branches    = std::move(branches);
            return id;
        }

        if (declared_types.size() == 1) {
            return compile_typed(schema, declared_types[0], depth + 1);
        }

        // Type omitted: infer from structural keywords if present.
        if (schema.contains("properties") || schema.contains("required") ||
            schema.contains("additionalProperties") || schema.contains("minProperties") ||
            schema.contains("maxProperties")) {
            return compile_object(schema, depth + 1);
        }
        if (schema.contains("items") || schema.contains("prefixItems") ||
            schema.contains("minItems") || schema.contains("maxItems")) {
            return compile_array(schema, depth + 1);
        }
        if (schema.contains("minLength") || schema.contains("maxLength")) {
            return compile_string(schema);
        }
        if (schema.contains("minimum") || schema.contains("maximum") ||
            schema.contains("exclusiveMinimum") || schema.contains("exclusiveMaximum")) {
            return compile_number(schema, /*is_integer=*/false);
        }
        return kNodeAnyJson;
    }

    std::uint32_t compile_typed(const OrderedJson& schema, std::string_view type_name, int depth) {
        if (type_name == "object") return compile_object(schema, depth);
        if (type_name == "array") return compile_array(schema, depth);
        if (type_name == "string") return compile_string(schema);
        if (type_name == "integer") return compile_number(schema, /*is_integer=*/true);
        if (type_name == "number") return compile_number(schema, /*is_integer=*/false);
        if (type_name == "boolean") return kNodeBoolean;
        if (type_name == "null") return kNodeNull;
        throw std::invalid_argument("JSON schema unsupported type: " + std::string(type_name));
    }

    std::uint32_t compile_string(const OrderedJson& schema) {
        std::uint32_t min_len = 0;
        std::optional<std::uint32_t> max_len;
        if (schema.contains("minLength")) {
            min_len = parse_nonneg_u32(schema.at("minLength"), "minLength");
        }
        if (schema.contains("maxLength")) {
            max_len = parse_nonneg_u32(schema.at("maxLength"), "maxLength");
        }
        if (max_len && *max_len < min_len) {
            throw std::invalid_argument("JSON schema maxLength < minLength");
        }
        if (min_len == 0 && !max_len) return kNodeAnyString;
        const std::uint32_t id = alloc_node();
        nodes_[id].kind        = CompiledSchema::NodeKind::String;
        nodes_[id].min_length  = min_len;
        nodes_[id].max_length  = max_len;
        return id;
    }

    std::uint32_t compile_number(const OrderedJson& schema, bool is_integer) {
        const std::uint32_t id = alloc_node();
        auto& node = nodes_[id];
        if (is_integer) {
            node.kind = CompiledSchema::NodeKind::Integer;
            auto tighten = [&](const char* key, bool lower, bool exclusive) {
                if (!schema.contains(key)) return;
                const auto bound = integer_bound(schema.at(key), key, lower, exclusive);
                auto& end = lower ? node.min_int : node.max_int;
                if (!end || (lower ? bound > *end : bound < *end)) end = bound;
            };
            tighten("minimum", true, false);
            tighten("maximum", false, false);
            tighten("exclusiveMinimum", true, true);
            tighten("exclusiveMaximum", false, true);
            if (node.min_int && node.max_int && *node.min_int > *node.max_int) {
                throw std::invalid_argument("JSON schema integer bounds contain no integers");
            }
            return id;
        }

        node.kind = CompiledSchema::NodeKind::Number;
        if (schema.contains("minimum") || schema.contains("maximum") ||
            schema.contains("exclusiveMinimum") || schema.contains("exclusiveMaximum")) {
            node.number_range = std::make_shared<CompiledSchema::NumberRange>(schema);
        }
        return id;
    }

    std::uint32_t compile_array(const OrderedJson& schema, int depth) {
        struct DepthGuard {
            int& d;
            explicit DepthGuard(int& v) : d(v) { ++d; }
            ~DepthGuard() { --d; }
        } guard(container_depth_);
        std::uint32_t min_items = 0;
        std::optional<std::uint32_t> max_items;
        if (schema.contains("minItems")) {
            min_items = parse_nonneg_u32(schema.at("minItems"), "minItems");
        }
        if (schema.contains("maxItems")) {
            max_items = parse_nonneg_u32(schema.at("maxItems"), "maxItems");
        }
        if (max_items && *max_items < min_items) {
            throw std::invalid_argument("JSON schema maxItems < minItems");
        }

        std::uint32_t item_id = kNodeAnyJson;
        if (schema.contains("items")) {
            const auto& items = schema.at("items");
            if (items.is_boolean()) {
                if (items.get<bool>()) {
                    item_id = kNodeAnyJson;
                } else {
                    // items: false -> no items beyond prefixItems.
                    std::uint32_t prefix_count = 0;
                    if (schema.contains("prefixItems") && schema.at("prefixItems").is_array()) {
                        prefix_count = static_cast<std::uint32_t>(schema.at("prefixItems").size());
                    }
                    if (min_items > prefix_count) {
                        throw std::invalid_argument("JSON schema items=false conflicts with minItems");
                    }
                    max_items = max_items ? std::min(*max_items, prefix_count) : prefix_count;
                }
            } else if (items.is_object()) {
                item_id = compile_node(items, depth + 1);
            } else {
                throw std::invalid_argument("JSON schema 'items' must be an object or boolean");
            }
        }

        std::vector<std::uint32_t> prefix_ids;
        if (schema.contains("prefixItems")) {
            const auto& pi = schema.at("prefixItems");
            if (!pi.is_array()) {
                throw std::invalid_argument("JSON schema 'prefixItems' must be an array");
            }
            prefix_ids.reserve(pi.size());
            for (const auto& entry : pi) {
                prefix_ids.push_back(compile_node(entry, depth + 1));
            }
        }

        const std::uint32_t id            = alloc_node();
        nodes_[id].kind                   = CompiledSchema::NodeKind::Array;
        nodes_[id].item_schema_id         = item_id;
        nodes_[id].prefix_item_schema_ids = std::move(prefix_ids);
        nodes_[id].min_items              = min_items;
        nodes_[id].max_items              = max_items;
        return id;
    }

    std::uint32_t compile_object(const OrderedJson& schema, int depth) {
        struct DepthGuard {
            int& d;
            explicit DepthGuard(int& v) : d(v) { ++d; }
            ~DepthGuard() { --d; }
        } guard(container_depth_);
        std::uint32_t min_props = 0;
        std::optional<std::uint32_t> max_props;
        if (schema.contains("minProperties")) {
            min_props = parse_nonneg_u32(schema.at("minProperties"), "minProperties");
        }
        if (schema.contains("maxProperties")) {
            max_props = parse_nonneg_u32(schema.at("maxProperties"), "maxProperties");
        }
        if (max_props && *max_props < min_props) {
            throw std::invalid_argument("JSON schema maxProperties < minProperties");
        }

        bool allow_additional       = true;
        std::uint32_t additional_id = kNodeAnyJson;
        if (schema.contains("additionalProperties")) {
            const auto& ap = schema.at("additionalProperties");
            if (ap.is_boolean()) {
                allow_additional = ap.get<bool>();
                additional_id    = kNodeAnyJson;
            } else if (ap.is_object()) {
                allow_additional = true;
                additional_id    = compile_node(ap, depth + 1);
            } else {
                throw std::invalid_argument(
                    "JSON schema 'additionalProperties' must be a boolean or object");
            }
        }

        std::unordered_set<std::string> required_set;
        std::vector<std::string> required_order;
        if (schema.contains("required")) {
            const auto& req = schema.at("required");
            if (!req.is_array()) {
                throw std::invalid_argument("JSON schema 'required' must be an array");
            }
            for (const auto& item : req) {
                if (!item.is_string()) {
                    throw std::invalid_argument("JSON schema 'required' entries must be strings");
                }
                const std::string k = item.get<std::string>();
                if (required_set.insert(k).second) required_order.push_back(k);
            }
        }

        std::vector<CompiledSchema::Property> props;
        std::unordered_set<std::string> declared_names;
        if (schema.contains("properties")) {
            const auto& ps = schema.at("properties");
            if (!ps.is_object()) {
                throw std::invalid_argument("JSON schema 'properties' must be an object");
            }
            props.reserve(ps.size());
            for (const auto& [name, prop_schema] : ps.items()) {
                CompiledSchema::Property prop;
                prop.name      = name;
                prop.json_key  = canonical_json_literal(OrderedJson(name));
                prop.schema_id = compile_node(prop_schema, depth + 1);
                prop.required  = required_set.count(name) > 0;
                declared_names.insert(name);
                props.push_back(std::move(prop));
            }
        }

        // Check required keys missing from properties.
        for (const auto& req_name : required_order) {
            if (declared_names.count(req_name) > 0) continue;
            if (!allow_additional) {
                throw std::invalid_argument("JSON schema required property '" + req_name +
                                            "' is absent from properties while "
                                            "additionalProperties=false");
            }
            CompiledSchema::Property prop;
            prop.name      = req_name;
            prop.json_key  = canonical_json_literal(OrderedJson(req_name));
            prop.schema_id = additional_id;
            prop.required  = true;
            props.push_back(std::move(prop));
        }

        if (max_props && required_order.size() > *max_props) {
            throw std::invalid_argument("JSON schema required count exceeds maxProperties");
        }
        if (!allow_additional && props.size() < min_props) {
            throw std::invalid_argument(
                "JSON schema minProperties exceeds declared properties with "
                "additionalProperties=false");
        }

        const std::uint32_t id          = alloc_node();
        nodes_[id].kind                 = CompiledSchema::NodeKind::Object;
        nodes_[id].properties           = std::move(props);
        nodes_[id].allow_additional     = allow_additional;
        nodes_[id].additional_schema_id = additional_id;
        nodes_[id].min_properties       = min_props;
        nodes_[id].max_properties       = max_props;
        return id;
    }

    std::unordered_map<std::uint32_t, std::uint32_t> literal_checks_;
    const OrderedJson& root_;
    std::vector<CompiledSchema::Node> nodes_;
    std::unordered_map<std::string, std::uint32_t> ref_ids_;
    std::unordered_map<std::string, int> active_ref_container_depth_;
    int container_depth_ = 0;
};

// -----------------------------------------------------------------------------------------------
// ParserThread byte-level PDA transitions

using Frame = StructuredOutputMatcher::Frame;
using Thread = StructuredOutputMatcher::Thread;

bool frame_can_accept_eos(const Thread& th, const CompiledSchema& schema) noexcept {
    const auto& f = th.stack.back();
    if (f.kind == Frame::Kind::RootDone) return true;
    if (f.kind == Frame::Kind::NumberBody) {
        if (!number_complete(static_cast<NumState>(f.sub_state))) return false;
        const auto& node = schema.node(f.schema_id);
        if (node.number_range) return node.number_range->allows(th.pending_text, true);
        return int_value_in_range(th.pending_text, node.min_int, node.max_int);
    }
    if (f.kind == Frame::Kind::LiteralBody && !f.flag) {
        const auto& lits = schema.node(f.schema_id).literals;
        return f.prop_idx < f.hi_idx && f.count == lits[f.prop_idx].size();
    }
    return false;
}

bool thread_can_accept_eos(const Thread& th, const CompiledSchema& schema) noexcept {
    if (th.stack.empty()) return false;
    if (th.stack.size() == 1) return th.stack[0].kind == Frame::Kind::RootDone;
    if (th.stack.size() == 2 && th.stack[0].kind == Frame::Kind::RootDone) {
        return frame_can_accept_eos(th, schema);
    }
    return false;
}

struct ObjectChoices {
    std::uint32_t min_pick       = 0;
    std::uint32_t max_pick       = 0;  // exclusive; eligible declared props are [min_pick, max_pick)
    bool can_close               = false;
    bool can_take_additional     = false;
    bool can_emit_any_prop       = false;
};

ObjectChoices object_choices(const CompiledSchema::Node& obj, std::uint32_t prop_idx,
                             std::uint32_t emitted) noexcept {
    ObjectChoices c;
    const auto n = static_cast<std::uint32_t>(obj.properties.size());
    c.min_pick   = prop_idx;
    auto first_req = prop_idx;
    while (first_req < n && !obj.properties[first_req].required) ++first_req;
    const bool at_max = obj.max_properties.has_value() && emitted >= *obj.max_properties;
    c.can_close       = (first_req == n) && (emitted >= obj.min_properties);
    if (at_max) {
        c.max_pick            = prop_idx;
        c.can_take_additional = false;
        c.can_emit_any_prop   = false;
        return c;
    }
    if (obj.max_properties && first_req > prop_idx && first_req < n) {
        // Skipping ahead is irreversible. Reserve enough slots to finish the object.
        const auto required = std::count_if(obj.properties.begin() + first_req, obj.properties.end(),
                                            [](const auto& p) { return p.required; });
        if (*obj.max_properties - emitted == required) c.min_pick = first_req;
    }
    const std::uint32_t still_needed =
        (emitted < obj.min_properties) ? (obj.min_properties - emitted) : 0u;
    if (!obj.allow_additional) {
        if (prop_idx >= n || (n - prop_idx) < still_needed) {
            c.max_pick = prop_idx;
        } else {
            const std::uint32_t max_by_min = (still_needed > 0) ? (n - still_needed) : (n - 1u);
            const std::uint32_t max_incl   = std::min(first_req, max_by_min);
            c.max_pick                     = std::min(n, max_incl + 1u);
        }
        c.can_take_additional = false;
    } else {
        // Must emit required declared properties before entering additionalProperties.
        if (first_req < n) {
            c.max_pick            = first_req + 1u;
            c.can_take_additional = false;
        } else {
            c.max_pick            = n;
            c.can_take_additional = true;
        }
    }
    c.can_emit_any_prop = (c.max_pick > c.min_pick) || c.can_take_additional;
    return c;
}

void push_unique_thread(std::vector<Thread>& out, Thread th) {
    if (out.size() >= kMaxActiveThreads) return;
    for (const auto& existing : out) {
        if (existing == th) return;
    }
    out.push_back(std::move(th));
}

void step_byte_thread(const Thread& th, unsigned char b, const CompiledSchema& schema,
                      std::vector<Thread>& out, int depth = 0);

void step_number_byte(const Thread& th, unsigned char b, const CompiledSchema& schema,
                      std::vector<Thread>& out, int depth) {
    const Frame& f = th.stack.back();
    const auto& node = schema.node(f.schema_id);
    const auto next = advance_number(static_cast<NumState>(f.sub_state), b);
    if (!next) {
        if (!is_json_post_value_byte(b) || !frame_can_accept_eos(th, schema)) return;
        Thread nt = th;
        nt.pending_text.clear();
        nt.stack.pop_back();
        if (!nt.stack.empty()) step_byte_thread(nt, b, schema, out, depth + 1);
        return;
    }
    if (node.kind == CompiledSchema::NodeKind::Integer &&
        (*next == NumState::AfterDot || *next == NumState::AfterExp)) return;

    std::uint32_t count = f.count + 1;
    if (*next == NumState::AfterDot || *next == NumState::AfterExp || *next == NumState::AfterExpSign) {
        count = 0;
    } else {
        const auto limit = *next == NumState::FracDigits ? kMaxFracDigits :
                           *next == NumState::ExpDigits ? kMaxExpDigits : kMaxIntDigits;
        if (count > limit) return;
    }

    Thread nt = th;
    if (node.number_range || node.min_int || node.max_int) {
        nt.pending_text.push_back(static_cast<char>(b));
        if (node.number_range) {
            if (!node.number_range->allows(nt.pending_text, false)) return;
        } else if (!int_prefix_can_reach(nt.pending_text, node.min_int, node.max_int)) {
            return;
        }
    }
    nt.stack.back().sub_state = static_cast<std::uint8_t>(*next);
    nt.stack.back().count = count;
    push_unique_thread(out, std::move(nt));
}

void step_literal_byte(const Thread& th, unsigned char b, const CompiledSchema& schema,
                       std::vector<Thread>& out, int depth) {
    const Frame& f = th.stack.back();
    if (f.flag) {
        // Declared object property key literal (schema.node(f.schema_id).properties[f.prop_idx].json_key)
        const std::string& key = schema.node(f.schema_id).properties[f.prop_idx].json_key;
        if (f.count < key.size() && static_cast<unsigned char>(key[f.count]) == b) {
            Thread nt = th;
            ++nt.stack.back().count;
            if (nt.stack.back().count == key.size()) {
                nt.stack.pop_back();  // reveals ObjectAfterKey
            }
            push_unique_thread(out, std::move(nt));
        }
        return;
    }

    const auto& lits       = schema.node(f.schema_id).literals;
    const std::uint32_t pos = f.count;
    const std::uint32_t lo  = f.prop_idx;
    const std::uint32_t hi  = f.hi_idx;

    // 1. Check if the shortest literal in [lo, hi) already completed at `pos`: can pop and re-dispatch.
    if (lo < hi && lits[lo].size() == pos) {
        Thread nt = th;
        nt.stack.pop_back();
        if (!nt.stack.empty()) {
            step_byte_thread(nt, b, schema, out, depth + 1);
        }
    }

    // A sorted range with a common prefix is also sorted by the next
    // unsigned byte. A complete shorter literal precedes every extension.
    const auto [first, last] = std::ranges::equal_range(
        lits.begin() + lo, lits.begin() + hi, static_cast<int>(b), {},
        [pos](const std::string& lit) {
            return pos == lit.size() ? -1 : static_cast<unsigned char>(lit[pos]);
        });
    if (first != last) {
        const auto new_lo = static_cast<std::uint32_t>(first - lits.begin());
        const auto new_hi = static_cast<std::uint32_t>(last - lits.begin());
        Thread nt            = th;
        Frame& nf            = nt.stack.back();
        nf.prop_idx          = new_lo;
        nf.hi_idx            = new_hi;
        nf.count             = pos + 1;
        if (new_lo + 1 == new_hi && nf.count == lits[new_lo].size()) {
            nt.stack.pop_back();
        }
        push_unique_thread(out, std::move(nt));
    }
}

void step_string_byte(const Thread& th, unsigned char b, const CompiledSchema& schema,
                      std::vector<Thread>& out) {
    if (b < 0x20) return;  // unescaped control chars are strictly illegal in RFC 8259
    const Frame& f        = th.stack.back();
    const bool is_obj_key = f.flag;
    const auto& node      = schema.node(f.schema_id);

    const std::uint32_t min_len = is_obj_key ? 0u : node.min_length;
    const std::optional<std::uint32_t> max_len = is_obj_key ? std::optional<std::uint32_t>(512u) : node.max_length;

    auto track_key = [&](Thread& nt) {
        if (!nt.pending_text.empty()) nt.pending_text.push_back(static_cast<char>(b));
    };

    if (f.utf8_rem > 0) {
        if (b < f.utf8_min || b > f.utf8_max) return;
        Thread nt  = th;
        Frame& nf  = nt.stack.back();
        --nf.utf8_rem;
        nf.utf8_min = 0x80;
        nf.utf8_max = 0xBF;
        track_key(nt);
        push_unique_thread(out, std::move(nt));
        return;
    }

    auto mode = static_cast<StringMode>(f.sub_state);
    if (mode != StringMode::Normal) {
        auto rem = f.hex_rem;
        if (!advance_escape(mode, rem, b)) return;
        Thread nt = th;
        auto& next = nt.stack.back();
        next.sub_state = static_cast<std::uint8_t>(mode);
        next.hex_rem = rem;
        track_key(nt);
        push_unique_thread(out, std::move(nt));
        return;
    }

    // StringMode::Normal, utf8_rem == 0
    if (b == '"') {
        if (f.count < min_len) return;
        Thread nt = th;
        if (!nt.pending_text.empty()) {
            nt.pending_text.push_back('"');
            const auto key = OrderedJson::parse(nt.pending_text, nullptr, false);
            if (!key.is_string()) return;
            const auto& name = key.get_ref<const std::string&>();
            for (const auto& property : node.properties) {
                if (name == property.name) return;
            }
            nt.pending_text.clear();
        }
        nt.stack.pop_back();
        push_unique_thread(out, std::move(nt));
        return;
    }

    if (max_len && f.count >= *max_len) return;

    if (b == '\\') {
        Thread nt    = th;
        Frame& nf    = nt.stack.back();
        nf.sub_state = static_cast<std::uint8_t>(Frame::StringMode::Escape);
        ++nf.count;
        track_key(nt);
        push_unique_thread(out, std::move(nt));
        return;
    }

    if (b < 0x80) {
        Thread nt = th;
        Frame& nf = nt.stack.back();
        ++nf.count;
        track_key(nt);
        push_unique_thread(out, std::move(nt));
        return;
    }

    std::uint8_t rem = 0, min1 = 0x80, max1 = 0xBF;
    if (!utf8_lead_info(b, rem, min1, max1)) return;
    Thread nt   = th;
    Frame& nf   = nt.stack.back();
    nf.utf8_rem = rem;
    nf.utf8_min = min1;
    nf.utf8_max = max1;
    ++nf.count;
    track_key(nt);
    push_unique_thread(out, std::move(nt));
}

void step_expect_value_node(const Thread& th, std::uint32_t node_id, unsigned char b,
                            const CompiledSchema& schema, std::vector<Thread>& out, int depth) {
    if (depth > 32 || th.stack.size() > kMaxStackDepth) return;
    const auto& node = schema.node(node_id);

    switch (node.kind) {
    case CompiledSchema::NodeKind::AnyOf:
        for (std::uint32_t branch : node.branches) {
            step_expect_value_node(th, branch, b, schema, out, depth + 1);
        }
        return;
    case CompiledSchema::NodeKind::AnyJson:
        if (b == '{') {
            if (th.stack.size() < kMaxStackDepth) {
                step_expect_value_node(th, kNodeOpenObject, b, schema, out, depth + 1);
            }
        } else if (b == '[') {
            if (th.stack.size() < kMaxStackDepth) {
                step_expect_value_node(th, kNodeAnyArray, b, schema, out, depth + 1);
            }
        } else if (b == '"') {
            step_expect_value_node(th, kNodeAnyString, b, schema, out, depth + 1);
        } else if (b == '-' || is_digit(b)) {
            step_expect_value_node(th, kNodeAnyNumber, b, schema, out, depth + 1);
        } else if (b == 't' || b == 'f') {
            step_expect_value_node(th, kNodeBoolean, b, schema, out, depth + 1);
        } else if (b == 'n') {
            step_expect_value_node(th, kNodeNull, b, schema, out, depth + 1);
        }
        return;
    case CompiledSchema::NodeKind::Object:
        if (b == '{') {
            if (th.stack.size() >= kMaxStackDepth) return;
            Thread nt             = th;
            Frame& nf             = nt.stack.back();
            nf                    = Frame{};
            nf.kind               = Frame::Kind::ObjectStart;
            nf.schema_id          = node_id;
            nf.prop_idx           = 0;
            nf.count              = 0;
            push_unique_thread(out, std::move(nt));
        }
        return;
    case CompiledSchema::NodeKind::Array:
        if (b == '[') {
            if (th.stack.size() >= kMaxStackDepth) return;
            Thread nt             = th;
            Frame& nf             = nt.stack.back();
            nf                    = Frame{};
            nf.kind               = Frame::Kind::ArrayStart;
            nf.schema_id          = node_id;
            nf.count              = 0;
            push_unique_thread(out, std::move(nt));
        }
        return;
    case CompiledSchema::NodeKind::String:
        if (b == '"') {
            Thread nt             = th;
            Frame& nf             = nt.stack.back();
            nf                    = Frame{};
            nf.kind               = Frame::Kind::StringBody;
            nf.schema_id          = node_id;
            nf.flag               = false;
            push_unique_thread(out, std::move(nt));
        }
        return;
    case CompiledSchema::NodeKind::Integer:
    case CompiledSchema::NodeKind::Number:
        if (b == '-' || is_digit(b)) {
            Thread nt             = th;
            Frame& nf             = nt.stack.back();
            nf                    = Frame{};
            nf.kind               = Frame::Kind::NumberBody;
            nf.schema_id          = node_id;
            nf.sub_state          = static_cast<std::uint8_t>(Frame::NumState::Start);
            step_number_byte(nt, b, schema, out, depth + 1);
        }
        return;
    case CompiledSchema::NodeKind::LiteralSet: {
        Thread nt             = th;
        Frame& nf             = nt.stack.back();
        nf                    = Frame{};
        nf.kind               = Frame::Kind::LiteralBody;
        nf.schema_id          = node_id;
        nf.prop_idx           = 0;
        nf.hi_idx             = static_cast<std::uint32_t>(node.literals.size());
        nf.count              = 0;
        nf.flag               = false;
        step_literal_byte(nt, b, schema, out, depth + 1);
        return;
    }
    }
}

// Eligible properties stay in declaration order. The first matching key
// carries the consumed prefix so unrelated keys between matches stay excluded.
template <typename Visit>
void matching_keys(const Frame& f, const CompiledSchema::Node& obj, Visit visit) {
    const auto prefix = std::string_view(obj.properties[f.prop_idx].json_key).substr(0, f.count);
    for (auto k = f.prop_idx; k < f.hi_idx; ++k) {
        const std::string_view key = obj.properties[k].json_key;
        if (key.starts_with(prefix)) visit(k, key.substr(f.count));
    }
}

void resolve_declared_key(Thread& th, const CompiledSchema::Node& obj) {
    Frame& key = th.stack.back();
    if (key.prop_idx + 1 != key.hi_idx) return;
    Frame& parent = th.stack[th.stack.size() - 2];
    const auto& prop = obj.properties[key.prop_idx];
    parent.prop_idx = key.prop_idx + 1;
    parent.aux_schema_id = prop.schema_id;
    if (key.count == prop.json_key.size()) {
        th.stack.pop_back();
    } else {
        key.kind = Frame::Kind::LiteralBody;
        key.flag = true;
        key.hi_idx = 0;
    }
}

void step_key_choice(const Thread& th, unsigned char b, const CompiledSchema& schema,
                     std::vector<Thread>& out) {
    const Frame& f = th.stack.back();
    const auto& obj = schema.node(f.schema_id);
    auto lo = f.hi_idx;
    auto hi = f.prop_idx;
    matching_keys(f, obj, [&](std::uint32_t k, std::string_view tail) {
        if (!tail.empty() && static_cast<unsigned char>(tail.front()) == b) {
            lo = std::min(lo, k);
            hi = k + 1;
        }
    });
    if (lo >= hi) return;
    Thread nt = th;
    auto& key = nt.stack.back();
    key.prop_idx = lo;
    key.hi_idx = hi;
    ++key.count;
    resolve_declared_key(nt, obj);
    push_unique_thread(out, std::move(nt));
}

void step_object_key_open(const Thread& th, const CompiledSchema& schema, std::vector<Thread>& out) {
    const Frame& f   = th.stack.back();
    const auto& obj  = schema.node(f.schema_id);
    const auto ch    = object_choices(obj, f.prop_idx, f.count);

    // One choice frame per object prevents wide schemas from exhausting
    // the active-thread limit before the selected key has been read.
    if (ch.min_pick < ch.max_pick) {
        Thread nt        = th;
        Frame& parent    = nt.stack.back();
        parent.kind      = Frame::Kind::ObjectAfterKey;
        parent.count     = f.count + 1;
        parent.ws_count  = 0;

        Frame key{};
        key.kind      = Frame::Kind::ObjectKeyChoice;
        key.schema_id = f.schema_id;
        key.prop_idx  = ch.min_pick;
        key.hi_idx    = ch.max_pick;
        key.count     = 1;  // consumed opening '"'
        nt.stack.push_back(key);
        resolve_declared_key(nt, obj);
        push_unique_thread(out, std::move(nt));
    }

    // Additional property (any JSON string not colliding with declared properties)
    if (ch.can_take_additional) {
        Thread nt            = th;
        Frame& parent        = nt.stack.back();
        parent.kind          = Frame::Kind::ObjectAfterKey;
        parent.prop_idx      = static_cast<std::uint32_t>(obj.properties.size());
        parent.aux_schema_id = obj.additional_schema_id;
        parent.count         = f.count + 1;
        parent.ws_count      = 0;

        Frame key_f{};
        key_f.kind      = Frame::Kind::StringBody;
        key_f.schema_id = f.schema_id;
        key_f.flag      = true;  // is_object_key
        if (!obj.properties.empty()) nt.pending_text.push_back('"');
        nt.stack.push_back(key_f);
        push_unique_thread(out, std::move(nt));
    }
}

void step_byte_thread(const Thread& th, unsigned char b, const CompiledSchema& schema,
                      std::vector<Thread>& out, int depth) {
    if (th.stack.empty() || depth > 32) return;
    const Frame& f = th.stack.back();

    switch (f.kind) {
    case Frame::Kind::RootDone:
        // Allow trailing JSON whitespace only within the same closing token (before advance_token
        // sets f.flag = true); after that, only EOS is allowed.
        if (!f.flag && is_json_ws(b) && f.ws_count < kMaxWsBytes) {
            Thread nt = th;
            ++nt.stack.back().ws_count;
            push_unique_thread(out, std::move(nt));
        }
        return;

    case Frame::Kind::ExpectValue:
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        step_expect_value_node(th, f.schema_id, b, schema, out, depth + 1);
        return;

    case Frame::Kind::ObjectStart:
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        if (b == '}') {
            const auto& obj = schema.node(f.schema_id);
            const auto ch   = object_choices(obj, f.prop_idx, f.count);
            if (ch.can_close) {
                Thread nt = th;
                nt.stack.pop_back();
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        if (b == '"') {
            step_object_key_open(th, schema, out);
        }
        return;

    case Frame::Kind::ObjectAfterKey:
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        if (b == ':') {
            Thread nt             = th;
            Frame& obj_f          = nt.stack.back();
            const std::uint32_t v = obj_f.aux_schema_id;
            obj_f.kind            = Frame::Kind::ObjectAfterValue;
            obj_f.ws_count        = 0;

            Frame val_f{};
            val_f.kind      = Frame::Kind::ExpectValue;
            val_f.schema_id = v;
            nt.stack.push_back(val_f);
            push_unique_thread(out, std::move(nt));
        }
        return;

    case Frame::Kind::ObjectAfterValue: {
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        const auto& obj = schema.node(f.schema_id);
        const auto ch   = object_choices(obj, f.prop_idx, f.count);
        if (b == '}' && ch.can_close) {
            Thread nt = th;
            nt.stack.pop_back();
            push_unique_thread(out, std::move(nt));
        } else if (b == ',' && ch.can_emit_any_prop) {
            Thread nt            = th;
            nt.stack.back().kind = Frame::Kind::ObjectAfterComma;
            nt.stack.back().ws_count = 0;
            push_unique_thread(out, std::move(nt));
        }
        return;
    }

    case Frame::Kind::ObjectAfterComma:
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        if (b == '"') {
            step_object_key_open(th, schema, out);
        }
        return;

    case Frame::Kind::ArrayStart: {
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        const auto& arr = schema.node(f.schema_id);
        if (b == ']') {
            if (f.count >= arr.min_items) {
                Thread nt = th;
                nt.stack.pop_back();
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        if (!arr.max_items || f.count < *arr.max_items) {
            const std::uint32_t item_schema =
                (f.count < arr.prefix_item_schema_ids.size())
                    ? arr.prefix_item_schema_ids[f.count]
                    : arr.item_schema_id;
            Thread nt                = th;
            Frame& af                = nt.stack.back();
            af.kind                  = Frame::Kind::ArrayAfterItem;
            af.count                 = f.count + 1;
            af.ws_count              = 0;
            Frame val_f{};
            val_f.kind      = Frame::Kind::ExpectValue;
            val_f.schema_id = item_schema;
            nt.stack.push_back(val_f);
            step_byte_thread(nt, b, schema, out, depth + 1);
        }
        return;
    }

    case Frame::Kind::ArrayAfterItem: {
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        const auto& arr = schema.node(f.schema_id);
        if (b == ']' && f.count >= arr.min_items) {
            Thread nt = th;
            nt.stack.pop_back();
            push_unique_thread(out, std::move(nt));
        } else if (b == ',' && (!arr.max_items || f.count < *arr.max_items)) {
            Thread nt                = th;
            nt.stack.back().kind     = Frame::Kind::ArrayAfterComma;
            nt.stack.back().ws_count = 0;
            push_unique_thread(out, std::move(nt));
        }
        return;
    }

    case Frame::Kind::ArrayAfterComma: {
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        const auto& arr = schema.node(f.schema_id);
        const std::uint32_t item_schema =
            (f.count < arr.prefix_item_schema_ids.size())
                ? arr.prefix_item_schema_ids[f.count]
                : arr.item_schema_id;
        Thread nt                = th;
        Frame& af                = nt.stack.back();
        af.kind                  = Frame::Kind::ArrayAfterItem;
        af.count                 = f.count + 1;
        af.ws_count              = 0;
        Frame val_f{};
        val_f.kind      = Frame::Kind::ExpectValue;
        val_f.schema_id = item_schema;
        nt.stack.push_back(val_f);
        step_byte_thread(nt, b, schema, out, depth + 1);
        return;
    }

    case Frame::Kind::StringBody:
        step_string_byte(th, b, schema, out);
        return;

    case Frame::Kind::NumberBody:
        step_number_byte(th, b, schema, out, depth + 1);
        return;

    case Frame::Kind::LiteralBody:
        step_literal_byte(th, b, schema, out, depth + 1);
        return;

    case Frame::Kind::ObjectKeyChoice:
        step_key_choice(th, b, schema, out);
        return;
    }
}

// Collect the set of allowed first non-WS bytes for an ExpectValue(node_id) state so we can index
// straight into VocabIndex's tiny structural / keyword / number buckets.
struct ExpectedStarts {
    bool brace   = false;  // '{'
    bool bracket = false;  // '['
    bool quote   = false;  // '"'
    bool kw_true = false;
    bool kw_false = false;
    bool kw_null = false;
    bool number  = false;
    bool other_bytes[256]{};
    bool has_other = false;
};

void collect_expected_starts(std::uint32_t node_id, const CompiledSchema& schema,
                             ExpectedStarts& es, int depth = 0) {
    if (depth > 32) return;
    const auto& node = schema.node(node_id);
    switch (node.kind) {
    case CompiledSchema::NodeKind::AnyJson:
        es.brace = es.bracket = es.quote = es.kw_true = es.kw_false = es.kw_null = es.number = true;
        return;
    case CompiledSchema::NodeKind::Object:
        es.brace = true;
        return;
    case CompiledSchema::NodeKind::Array:
        es.bracket = true;
        return;
    case CompiledSchema::NodeKind::String:
        es.quote = true;
        return;
    case CompiledSchema::NodeKind::Integer:
    case CompiledSchema::NodeKind::Number:
        es.number = true;
        return;
    case CompiledSchema::NodeKind::LiteralSet:
        for (const auto& lit : node.literals) {
            if (lit.empty()) continue;
            const auto c = static_cast<unsigned char>(lit[0]);
            if (c == '"') es.quote = true;
            else if (c == '{') es.brace = true;
            else if (c == '[') es.bracket = true;
            else if (lit == "true") es.kw_true = true;
            else if (lit == "false") es.kw_false = true;
            else if (lit == "null") es.kw_null = true;
            else if (c == '-' || is_digit(c)) es.number = true;
            else {
                es.other_bytes[c] = true;
                es.has_other      = true;
            }
        }
        return;
    case CompiledSchema::NodeKind::AnyOf:
        for (std::uint32_t b : node.branches) {
            collect_expected_starts(b, schema, es, depth + 1);
        }
        return;
    }
}

Thread start_value(std::uint32_t id) {
    Thread init;
    Frame root{};
    root.kind = Frame::Kind::RootDone;
    init.stack.push_back(root);
    Frame top{};
    top.kind      = Frame::Kind::ExpectValue;
    top.schema_id = id;
    init.stack.push_back(top);
    return init;
}

bool step_bytes(std::vector<Thread>& threads, std::string_view bytes, const CompiledSchema& schema) {
    if (bytes.empty()) return !threads.empty();
    std::vector<Thread> cur = std::move(threads);
    std::vector<Thread> next;
    next.reserve(cur.size() * 2 + 4);
    for (char ch : bytes) {
        next.clear();
        const auto b = static_cast<unsigned char>(ch);
        for (const auto& th : cur) {
            step_byte_thread(th, b, schema, next);
        }
        if (next.empty()) return false;
        cur.swap(next);
    }
    threads = std::move(cur);
    return true;
}

void SchemaCompiler::filter_literals(const CompiledSchema& schema,
                                     std::vector<CompiledSchema::Node>& nodes) const {
    // Use the same byte transitions as generation, including nested containers.
    // A reference can point to another constrained set. Repeat until no sets shrink.
    bool changed;
    do {
        changed = false;
        for (auto [id, filter] : literal_checks_) {
            auto& literals = nodes[id].literals;
            std::vector<std::string> keep;
            for (const auto& text : literals) {
                std::vector<Thread> threads{start_value(filter)};
                if (step_bytes(threads, text, schema) &&
                    std::any_of(threads.begin(), threads.end(), [&](const Thread& th) {
                        return thread_can_accept_eos(th, schema);
                    })) keep.push_back(text);
            }
            if (keep.empty()) throw std::invalid_argument("No literal satisfies the JSON schema");
            if (keep.size() != literals.size()) {
                literals = std::move(keep);
                changed = true;
            }
        }
    } while (changed);
}

}  // namespace

// -----------------------------------------------------------------------------------------------
// VocabIndex

std::shared_ptr<const VocabIndex>
VocabIndex::build(std::shared_ptr<const Tokenizer> tokenizer,
                  std::span<const TokenId> eos_token_ids) {
    auto idx        = std::make_shared<VocabIndex>();
    idx->tokenizer_ = std::move(tokenizer);
    idx->vocab_size_ = idx->tokenizer_->vocab_size();
    idx->mask_words_ = (idx->vocab_size_ + 31u) / 32u;
    idx->eos_token_ids_.assign(eos_token_ids.begin(), eos_token_ids.end());

    idx->mask_string_stay_.assign(idx->mask_words_, 0u);
    idx->mask_string_stay_and_close_.assign(idx->mask_words_, 0u);
    for (auto& m : idx->mask_string_stay_upto_cp_) m.assign(idx->mask_words_, 0u);
    idx->mask_after_bs_stay_.assign(idx->mask_words_, 0u);
    for (auto& m : idx->mask_hex_stay_) m.assign(idx->mask_words_, 0u);

    idx->sorted_tokens_.reserve(idx->vocab_size_);
    idx->mask_valid_.assign(idx->mask_words_, 0u);
    idx->think_crossings_.resize(kThinkClose.size());

    using Mode = StructuredOutputMatcher::Frame::StringMode;
    using NS   = StructuredOutputMatcher::Frame::NumState;

    for (std::size_t raw_id = 0; raw_id < idx->vocab_size_; ++raw_id) {
        const auto id = static_cast<TokenId>(raw_id);
        if (!idx->tokenizer_->is_valid_token(id)) continue;
        const DecodedTokenView tok = idx->tokenizer_->decoded_token(id);
        set_bit(idx->mask_valid_.data(), raw_id);
        if (tok.bytes == kThinkOpen) {
            if (idx->think_open_token_id_ < 0 || tok.special) {
                idx->think_open_token_id_ = id;
            }
        }
        if (tok.bytes == kThinkClose) {
            if (idx->think_close_token_id_ < 0 || tok.special) {
                idx->think_close_token_id_ = id;
            }
        }
        const std::string_view b = tok.bytes;
        if (b.empty()) continue;

        // Only tokens with at least one byte after </think> can introduce an
        // invalid answer prefix through a normally unmasked reasoning step.
        const auto head = b.substr(0, b.size() - 1);
        if (head.find(kThinkClose) != std::string_view::npos) {
            for (auto& ids : idx->think_crossings_) ids.push_back(id);
        } else {
            for (std::size_t n = 1; n < kThinkClose.size(); ++n) {
                if (head.starts_with(kThinkClose.substr(n))) idx->think_crossings_[n].push_back(id);
            }
        }
        if (!tok.special) idx->sorted_tokens_.push_back(SortedToken{b, id});
    }
    std::sort(idx->sorted_tokens_.begin(), idx->sorted_tokens_.end(),
              [](const SortedToken& a, const SortedToken& b) {
                  if (a.bytes != b.bytes) return a.bytes < b.bytes;
                  return a.id < b.id;
              });

    for (const auto& entry : idx->sorted_tokens_) {
        const auto id = entry.id;
        const auto raw_id = static_cast<std::size_t>(id);
        const auto b = entry.bytes;
        // 1. Leading whitespace & first non-WS classification
        std::size_t first_non_ws = 0;
        while (first_non_ws < b.size() && is_json_ws(static_cast<unsigned char>(b[first_non_ws]))) {
            ++first_non_ws;
        }
        if (first_non_ws == b.size()) {
            idx->ws_only_.push_back(id);
        } else {
            const auto ch         = static_cast<unsigned char>(b[first_non_ws]);
            const auto tail       = b.substr(first_non_ws);
            if (ch == '{' || ch == '}' || ch == '[' || ch == ']' || ch == ':' || ch == ',' ||
                ch == '"') {
                idx->by_first_non_ws_[ch].push_back(id);
            } else if (ch == 't') {
                if (matches_keyword_token(tail, "true")) idx->true_tokens_.push_back(id);
            } else if (ch == 'f') {
                if (matches_keyword_token(tail, "false")) idx->false_tokens_.push_back(id);
            } else if (ch == 'n') {
                if (matches_keyword_token(tail, "null")) idx->null_tokens_.push_back(id);
            } else if (ch == '-' || is_digit(ch)) {
                if (number_dfa_can_consume(tail, NS::Start)) {
                    idx->number_start_tokens_.push_back(id);
                }
            }
        }

        // 2. Number continuation tokens (no leading whitespace; first byte in [0-9.eE+-])
        {
            const auto b0 = static_cast<unsigned char>(b[0]);
            if (is_digit(b0) || b0 == '.' || b0 == 'e' || b0 == 'E' || b0 == '+' || b0 == '-') {
                constexpr NS kMidStates[] = {NS::AfterMinus, NS::Zero,       NS::IntDigits,
                                             NS::AfterDot,   NS::FracDigits, NS::AfterExp,
                                             NS::AfterExpSign, NS::ExpDigits};
                for (NS st : kMidStates) {
                    if (number_dfa_can_consume(b, st)) {
                        idx->number_cont_tokens_.push_back(id);
                        break;
                    }
                }
            }
        }

        // 3. String body & escape & partial UTF-8 classification.
        // Note: simulate_string_from rejects unescaped control chars (< 0x20) before '"',
        // while properly allowing post-quote JSON whitespace like '",\n  "' as CloseSuffix.
        const auto b0 = static_cast<unsigned char>(b[0]);
        if (b0 >= 0x80 && b0 <= 0xBF) {
            // Starts with UTF-8 continuation byte: valid iff no control char appears before '"'.
            bool ctrl_before_quote = false;
            for (char ch : b) {
                if (ch == '"') break;
                if (static_cast<unsigned char>(ch) < 0x20) {
                    ctrl_before_quote = true;
                    break;
                }
            }
            if (!ctrl_before_quote) idx->str_partial_utf8_cont_.push_back(id);
        } else {
            const StrTokenAnalysis a = simulate_string_from(b, Mode::Normal, 0);
            switch (a.outcome) {
            case StrTokenOutcome::StayNormal:
            case StrTokenOutcome::EndEscape:
            case StrTokenOutcome::EndUtf8:
                set_bit(idx->mask_string_stay_.data(), raw_id);
                set_bit(idx->mask_string_stay_and_close_.data(), raw_id);
                if (a.cp_len > idx->max_stay_cp_) idx->max_stay_cp_ = a.cp_len;
                if (a.cp_len <= kMaxFastCpLen) {
                    for (std::size_t k = a.cp_len; k <= kMaxFastCpLen; ++k) {
                        set_bit(idx->mask_string_stay_upto_cp_[k].data(), raw_id);
                    }
                } else {
                    idx->str_stay_long_.push_back(TokenWithCp{id, a.cp_len});
                }
                if (a.outcome == StrTokenOutcome::EndEscape) {
                    idx->str_end_esc_.push_back(TokenWithCp{id, a.cp_len});
                } else if (a.outcome == StrTokenOutcome::EndUtf8) {
                    idx->str_partial_utf8_lead_.push_back(id);
                }
                break;
            case StrTokenOutcome::CloseOnly:
                set_bit(idx->mask_string_stay_and_close_.data(), raw_id);
                idx->str_close_only_.push_back(TokenWithCp{id, a.cp_len});
                break;
            case StrTokenOutcome::CloseSuffix:
                idx->str_close_suffix_.push_back(id);
                break;
            case StrTokenOutcome::Invalid:
                break;
            }
        }

        // 4. After-backslash ('\') classification
        if (is_simple_escape(b0) || b0 == 'u') {
            const StrTokenAnalysis a = simulate_string_from(b, Mode::Escape, 0);
            if (a.outcome == StrTokenOutcome::StayNormal) {
                set_bit(idx->mask_after_bs_stay_.data(), raw_id);
                idx->after_bs_stay_list_.push_back(TokenWithCp{id, a.cp_len});
            } else if (a.outcome != StrTokenOutcome::Invalid) {
                idx->after_bs_special_.push_back(id);
            }
        }

        // 5. After-\u hex classification (hex_rem in 1..4)
        if (is_hex(b0)) {
            for (std::uint8_t rem = 1; rem <= 4; ++rem) {
                const StrTokenAnalysis a = simulate_string_from(b, Mode::UnicodeHex, rem);
                if (a.outcome == StrTokenOutcome::StayNormal) {
                    set_bit(idx->mask_hex_stay_[rem].data(), raw_id);
                    idx->hex_stay_list_[rem].push_back(TokenWithCp{id, a.cp_len});
                } else if (a.outcome != StrTokenOutcome::Invalid) {
                    idx->hex_special_[rem].push_back(id);
                }
            }
        }
    }

    return idx;
}

// -----------------------------------------------------------------------------------------------
// CompiledSchema

std::shared_ptr<const CompiledSchema> CompiledSchema::from_json_object() {
    auto cs = std::make_shared<CompiledSchema>();
    OrderedJson empty_obj = OrderedJson::object();
    SchemaCompiler compiler(empty_obj);
    cs->root_id_ = kNodeOpenObject;
    cs->nodes_   = compiler.take_nodes();
    return cs;
}

std::shared_ptr<const CompiledSchema> CompiledSchema::from_json_schema(std::string_view schema_json) {
    if (schema_json.empty()) {
        throw std::invalid_argument("JSON schema must not be empty");
    }
    OrderedJson parsed;
    try {
        parsed = OrderedJson::parse(schema_json);
    } catch (const nlohmann::json::exception& e) {
        throw std::invalid_argument(std::string("malformed JSON schema: ") + e.what());
    }
    if (!parsed.is_object()) {
        throw std::invalid_argument("JSON schema root must be a JSON object");
    }
    SchemaCompiler compiler(parsed);
    auto cs      = std::make_shared<CompiledSchema>();
    cs->root_id_ = compiler.compile(parsed);
    cs->nodes_   = compiler.take_nodes();
    compiler.filter_literals(*cs, cs->nodes_);
    return cs;
}

std::shared_ptr<const CompiledSchema>
CompiledSchema::from_response_format(const ResponseFormat& format) {
    switch (format.type) {
    case ResponseFormatType::Text:
        return nullptr;
    case ResponseFormatType::JsonObject:
        return from_json_object();
    case ResponseFormatType::JsonSchema:
        return from_json_schema(format.schema_json);
    }
    throw std::invalid_argument("unsupported response_format type");
}

void CompiledSchema::validate_response_format(const ResponseFormat& format) {
    if (!format.is_constrained()) return;
    (void)from_response_format(format);
}

// -----------------------------------------------------------------------------------------------
// StructuredOutputMatcher

StructuredOutputMatcher::StructuredOutputMatcher(std::shared_ptr<const VocabIndex> vocab,
                                                 std::shared_ptr<const CompiledSchema> schema,
                                                 bool starts_in_reasoning, bool preserve_special,
                                                 bool disallow_thinking)
    : vocab_(std::move(vocab)),
      schema_(std::move(schema)),
      phase_(starts_in_reasoning
                 ? Phase::WaitingForThinkClose
                 : (!disallow_thinking && vocab_ && vocab_->think_open_token_id() >= 0
                        ? Phase::BeforeOutput
                        : Phase::Active)),
      preserve_special_(preserve_special) {
    if ((phase_ == Phase::Active || phase_ == Phase::BeforeOutput) && schema_ != nullptr) {
        init_active();
    }
}

void StructuredOutputMatcher::init_active() {
    threads_.clear();
    threads_.push_back(start_value(schema_->root_id()));
}

bool StructuredOutputMatcher::is_accepting() const noexcept {
    if (phase_ == Phase::Finished) return true;
    if (phase_ != Phase::Active || schema_ == nullptr) return false;
    for (const auto& th : threads_) {
        if (thread_can_accept_eos(th, *schema_)) return true;
    }
    return false;
}

bool StructuredOutputMatcher::is_root_done() const noexcept {
    if (phase_ != Phase::Active || threads_.empty()) return false;
    for (const auto& th : threads_) {
        if (th.stack.size() != 1 || th.stack[0].kind != Frame::Kind::RootDone || !th.stack[0].flag) {
            return false;
        }
    }
    return true;
}

bool StructuredOutputMatcher::advance_token(TokenId token_id) {
    if (!valid()) return false;
    if (phase_ == Phase::Finished) return false;
    if (!vocab_->tokenizer().is_valid_token(token_id)) return false;
    const DecodedTokenView tok = vocab_->tokenizer().decoded_token(token_id);

    if (phase_ == Phase::BeforeOutput) {
        if (token_id == vocab_->think_open_token_id() || tok.bytes == kThinkOpen) {
            threads_.clear();
            think_close_pending_.clear();
            phase_ = Phase::WaitingForThinkClose;
            return true;
        }
        const auto eos = vocab_->eos_token_ids();
        if (std::find(eos.begin(), eos.end(), token_id) != eos.end()) {
            if (!is_accepting()) return false;
            phase_ = Phase::Finished;
            return true;
        }
        if (tok.special || tok.bytes.empty()) return false;
        if (!advance_answer(tok.bytes)) return false;
        phase_ = Phase::Active;
        return true;
    }

    if (phase_ == Phase::WaitingForThinkClose) {
        if (token_id == vocab_->think_close_token_id()) {
            think_close_pending_.clear();
            phase_ = Phase::Active;
            init_active();
            return true;
        }
        const auto bytes = reasoning_bytes(tok, preserve_special_);
        if (bytes.empty()) {
            think_close_pending_.clear();
            return true;
        }
        const auto before = think_close_pending_.size();
        think_close_pending_.append(bytes);
        const std::size_t pos = think_close_pending_.find(kThinkClose);
        if (pos != std::string::npos) {
            const auto trailing = std::string_view(think_close_pending_).substr(pos + kThinkClose.size());
            init_active();
            if (!trailing.empty() && !advance_answer(trailing)) {
                threads_.clear();
                think_close_pending_.resize(before);
                return false;
            }
            think_close_pending_.clear();
            phase_ = Phase::Active;
            return true;
        }
        // Keep only longest proper suffix of think_close_pending_ that is a prefix of "</think>".
        const std::size_t max_k = std::min(think_close_pending_.size(), kThinkClose.size() - 1);
        std::size_t hold        = 0;
        for (std::size_t k = max_k; k > 0; --k) {
            if (think_close_pending_.substr(think_close_pending_.size() - k) ==
                kThinkClose.substr(0, k)) {
                hold = k;
                break;
            }
        }
        think_close_pending_.erase(0, think_close_pending_.size() - hold);
        return true;
    }

    // Phase::Active
    const auto eos = vocab_->eos_token_ids();
    if (std::find(eos.begin(), eos.end(), token_id) != eos.end()) {
        if (!is_accepting()) return false;
        phase_ = Phase::Finished;
        return true;
    }
    if (tok.special || tok.bytes.empty()) return false;

    return advance_answer(tok.bytes);
}

bool StructuredOutputMatcher::advance_answer(std::string_view bytes) {
    std::vector<Thread> next_threads = threads_;
    if (!step_bytes(next_threads, bytes, *schema_)) return false;

    // Mark any thread now at [RootDone] as finished_prev_token so next step forces EOS.
    for (auto& th : next_threads) {
        if (th.stack.size() == 1 && th.stack[0].kind == Frame::Kind::RootDone) {
            th.stack[0].flag = true;
        }
    }
    threads_ = std::move(next_threads);
    return true;
}

bool StructuredOutputMatcher::test_token_on_threads(TokenId /*id*/, std::string_view bytes,
                                                    bool is_eos) const {
    if (is_eos) return is_accepting();
    if (bytes.empty()) return false;
    std::vector<Thread> scratch = threads_;
    return step_bytes(scratch, bytes, *schema_);
}

bool StructuredOutputMatcher::is_token_allowed(TokenId token_id) const {
    if (!valid()) return true;
    if (phase_ == Phase::BeforeOutput) {
        if (token_id == vocab_->think_open_token_id()) return true;
        if (!vocab_->tokenizer().is_valid_token(token_id)) return false;
        const DecodedTokenView tok = vocab_->tokenizer().decoded_token(token_id);
        if (tok.bytes == kThinkOpen) return true;
        if (tok.special || tok.bytes.empty()) return false;
        return test_token_on_threads(token_id, tok.bytes, false);
    }
    if (phase_ == Phase::WaitingForThinkClose) {
        auto scratch = *this;
        return scratch.advance_token(token_id);
    }
    if (phase_ == Phase::Finished) return false;
    if (!vocab_->tokenizer().is_valid_token(token_id)) return false;

    const auto eos = vocab_->eos_token_ids();
    if (std::find(eos.begin(), eos.end(), token_id) != eos.end()) {
        return is_accepting();
    }
    const DecodedTokenView tok = vocab_->tokenizer().decoded_token(token_id);
    if (tok.special || tok.bytes.empty()) return false;
    return test_token_on_threads(token_id, tok.bytes, false);
}

std::string_view StructuredOutputMatcher::add_literal_candidates(
    std::string_view remaining, std::vector<TokenId>& out) const {
    const auto sorted = vocab_->sorted_tokens();
    if (sorted.empty() || remaining.empty()) return {};

    // 1. Tokens whose bytes are a proper prefix of `remaining` (lengths 1 .. remaining.size() - 1).
    for (std::size_t len = 1; len < remaining.size(); ++len) {
        const std::string_view pref = remaining.substr(0, len);
        auto it = std::lower_bound(
            sorted.begin(), sorted.end(), pref,
            [](const VocabIndex::SortedToken& entry, std::string_view key) {
                return entry.bytes < key;
            });
        while (it != sorted.end() && it->bytes == pref) {
            out.push_back(it->id);
            ++it;
        }
        // A longer match must share every byte of this prefix.
        if (it == sorted.end() || !it->bytes.starts_with(pref)) return pref;
    }

    // 2. Tokens whose bytes start with `remaining` (complete the literal + optional suffix).
    auto it = std::lower_bound(
        sorted.begin(), sorted.end(), remaining,
        [](const VocabIndex::SortedToken& entry, std::string_view key) {
            return entry.bytes < key;
        });
    while (it != sorted.end() && it->bytes.starts_with(remaining)) {
        out.push_back(it->id);
        ++it;
    }
    return remaining;
}

std::size_t StructuredOutputMatcher::fill_token_mask(std::uint32_t* mask_out,
                                                     std::size_t mask_words) const {
    if (!valid() || mask_words < vocab_->mask_words()) {
        throw std::invalid_argument("fill_token_mask: invalid vocab or output buffer size");
    }
    std::memset(mask_out, 0, mask_words * sizeof(std::uint32_t));
    if (is_waiting_for_think_close()) {
        const auto valid = vocab_->mask_valid();
        std::copy(valid.begin(), valid.end(), mask_out);
        for (TokenId id : vocab_->think_crossings(think_close_pending_.size())) {
            if (!is_token_allowed(id)) mask_out[id >> 5] &= ~(1u << (id & 31));
        }
        return count_mask_bits(mask_out, mask_words);
    }
    if ((phase_ != Phase::Active && phase_ != Phase::BeforeOutput) || threads_.empty()) {
        for (TokenId eos : vocab_->eos_token_ids()) {
            if (eos >= 0 && static_cast<std::size_t>(eos) < vocab_->vocab_size()) {
                set_bit(mask_out, static_cast<std::size_t>(eos));
            }
        }
        return count_mask_bits(mask_out, mask_words);
    }
    if (phase_ == Phase::BeforeOutput && vocab_->think_open_token_id() >= 0 &&
        static_cast<std::size_t>(vocab_->think_open_token_id()) < vocab_->vocab_size()) {
        set_bit(mask_out, static_cast<std::size_t>(vocab_->think_open_token_id()));
    }

    // Fast path: all threads already finished at RootDone -> only EOS tokens are allowed.
    if (is_root_done()) {
        for (TokenId eos : vocab_->eos_token_ids()) {
            if (eos >= 0 && static_cast<std::size_t>(eos) < vocab_->vocab_size()) {
                set_bit(mask_out, static_cast<std::size_t>(eos));
            }
        }
        return count_mask_bits(mask_out, mask_words);
    }

    if (is_accepting()) {
        for (TokenId eos : vocab_->eos_token_ids()) {
            if (eos >= 0 && static_cast<std::size_t>(eos) < vocab_->vocab_size()) {
                set_bit(mask_out, static_cast<std::size_t>(eos));
            }
        }
    }

    std::vector<TokenId> candidates;
    candidates.reserve(2048);

    std::size_t ws_room = 0;
    auto allow_ws = [&](const Frame& frame) {
        ws_room = std::max<std::size_t>(ws_room, kMaxWsBytes - frame.ws_count);
    };
    bool need_non_ws[256]     = {};
    bool need_true            = false;
    bool need_false           = false;
    bool need_null            = false;
    bool need_num_start       = false;
    bool need_num_cont        = false;
    bool need_str_close_sfx   = false;
    bool need_str_utf8_lead   = false;
    bool need_str_utf8_cont   = false;
    bool need_after_bs_spec   = false;
    bool need_hex_spec[5]     = {};
    bool need_fallback_full   = false;

    const std::size_t mw = vocab_->mask_words();

    // Helper: add candidate tokens for a structural/delimiter parent frame (after popping a leaf
    // like NumberBody or completed LiteralBody).
    auto add_structural_for_frame = [&](const Frame& pf) {
        switch (pf.kind) {
        case Frame::Kind::RootDone:
            if (!pf.flag) allow_ws(pf);
            break;
        case Frame::Kind::ObjectAfterKey:
            allow_ws(pf);
            need_non_ws[':'] = true;
            break;
        case Frame::Kind::ObjectAfterValue: {
            allow_ws(pf);
            const auto ch = object_choices(schema_->node(pf.schema_id), pf.prop_idx, pf.count);
            if (ch.can_close) need_non_ws['}'] = true;
            if (ch.can_emit_any_prop) need_non_ws[','] = true;
            break;
        }
        case Frame::Kind::ArrayAfterItem: {
            allow_ws(pf);
            const auto& arr = schema_->node(pf.schema_id);
            if (pf.count >= arr.min_items) need_non_ws[']'] = true;
            if (!arr.max_items || pf.count < *arr.max_items) need_non_ws[','] = true;
            break;
        }
        default:
            break;
        }
    };

    for (const auto& th : threads_) {
        if (th.stack.empty()) continue;
        const Frame& f = th.stack.back();

        switch (f.kind) {
        case Frame::Kind::RootDone:
            if (!f.flag) allow_ws(f);
            break;

        case Frame::Kind::ExpectValue: {
            allow_ws(f);
            ExpectedStarts es{};
            collect_expected_starts(f.schema_id, *schema_, es);
            if (es.brace) need_non_ws['{'] = true;
            if (es.bracket) need_non_ws['['] = true;
            if (es.quote) need_non_ws['"'] = true;
            if (es.kw_true) need_true = true;
            if (es.kw_false) need_false = true;
            if (es.kw_null) need_null = true;
            if (es.number) need_num_start = true;
            if (es.has_other) need_fallback_full = true;
            break;
        }

        case Frame::Kind::ObjectStart: {
            allow_ws(f);
            const auto ch = object_choices(schema_->node(f.schema_id), f.prop_idx, f.count);
            if (ch.can_close) need_non_ws['}'] = true;
            if (ch.can_emit_any_prop) need_non_ws['"'] = true;
            break;
        }

        case Frame::Kind::ObjectAfterKey:
            allow_ws(f);
            need_non_ws[':'] = true;
            break;

        case Frame::Kind::ObjectAfterValue:
            add_structural_for_frame(f);
            break;

        case Frame::Kind::ObjectAfterComma:
            allow_ws(f);
            need_non_ws['"'] = true;
            break;

        case Frame::Kind::ArrayStart: {
            allow_ws(f);
            const auto& arr = schema_->node(f.schema_id);
            if (f.count >= arr.min_items) need_non_ws[']'] = true;
            if (!arr.max_items || f.count < *arr.max_items) {
                const std::uint32_t item_schema =
                    (f.count < arr.prefix_item_schema_ids.size())
                        ? arr.prefix_item_schema_ids[f.count]
                        : arr.item_schema_id;
                ExpectedStarts es{};
                collect_expected_starts(item_schema, *schema_, es);
                if (es.brace) need_non_ws['{'] = true;
                if (es.bracket) need_non_ws['['] = true;
                if (es.quote) need_non_ws['"'] = true;
                if (es.kw_true) need_true = true;
                if (es.kw_false) need_false = true;
                if (es.kw_null) need_null = true;
                if (es.number) need_num_start = true;
                if (es.has_other) need_fallback_full = true;
            }
            break;
        }

        case Frame::Kind::ArrayAfterItem:
            add_structural_for_frame(f);
            break;

        case Frame::Kind::ArrayAfterComma: {
            allow_ws(f);
            const auto& arr = schema_->node(f.schema_id);
            const std::uint32_t item_schema =
                (f.count < arr.prefix_item_schema_ids.size())
                    ? arr.prefix_item_schema_ids[f.count]
                    : arr.item_schema_id;
            ExpectedStarts es{};
            collect_expected_starts(item_schema, *schema_, es);
            if (es.brace) need_non_ws['{'] = true;
            if (es.bracket) need_non_ws['['] = true;
            if (es.quote) need_non_ws['"'] = true;
            if (es.kw_true) need_true = true;
            if (es.kw_false) need_false = true;
            if (es.kw_null) need_null = true;
            if (es.number) need_num_start = true;
            if (es.has_other) need_fallback_full = true;
            break;
        }

        case Frame::Kind::StringBody: {
            const bool is_obj_key       = f.flag;
            const auto& node            = schema_->node(f.schema_id);
            const std::uint32_t min_len = is_obj_key ? 0u : node.min_length;
            const std::optional<std::uint32_t> max_len =
                is_obj_key ? std::optional<std::uint32_t>(512u) : node.max_length;
            const bool has_key_collision_guard = !th.pending_text.empty();

            if (f.utf8_rem > 0) {
                need_str_utf8_cont = true;
                break;
            }

            const auto mode = static_cast<Frame::StringMode>(f.sub_state);
            if (mode == Frame::StringMode::Escape) {
                const bool unbounded_body =
                    !max_len || (*max_len >= f.count && (*max_len - f.count) >= vocab_->max_stay_cp());
                if (unbounded_body) {
                    or_masks(mask_out, vocab_->mask_after_bs_stay().data(), mw);
                } else {
                    const std::uint32_t rem = (*max_len >= f.count) ? (*max_len - f.count) : 0u;
                    for (const auto& t : vocab_->after_bs_stay_list()) {
                        if (t.cp <= rem) set_bit(mask_out, static_cast<std::size_t>(t.id));
                    }
                }
                need_after_bs_spec = true;
                break;
            }

            if (mode == Frame::StringMode::UnicodeHex) {
                const std::size_t hrem = f.hex_rem;
                const bool unbounded_body =
                    !max_len || (*max_len >= f.count && (*max_len - f.count) >= vocab_->max_stay_cp());
                if (unbounded_body) {
                    or_masks(mask_out, vocab_->mask_hex_stay(hrem).data(), mw);
                } else {
                    const std::uint32_t rem = (*max_len >= f.count) ? (*max_len - f.count) : 0u;
                    for (const auto& t : vocab_->hex_stay_list(hrem)) {
                        if (t.cp <= rem) set_bit(mask_out, static_cast<std::size_t>(t.id));
                    }
                }
                need_hex_spec[hrem] = true;
                break;
            }

            if (mode != StringMode::Normal) {
                // In the middle of a surrogate pair the next character is
                // restricted. Recheck full tokens in just the matching buckets.
                for (char c : std::string_view("0123456789ABCDEFabcdef\\u")) {
                    auto next = mode;
                    auto rem = f.hex_rem;
                    if (advance_escape(next, rem, static_cast<unsigned char>(c))) {
                        add_literal_candidates(std::string_view(&c, 1), candidates);
                    }
                }
                break;
            }

            // StringMode::Normal, utf8_rem == 0
            const bool can_close_now  = (f.count >= min_len);
            const std::uint32_t rem_cp =
                max_len ? ((*max_len >= f.count) ? (*max_len - f.count) : 0u)
                        : std::numeric_limits<std::uint32_t>::max();

            if (rem_cp == 0u) {
                // Must close immediately: only tokens starting with '"' can succeed.
                need_non_ws['"'] = true;
                break;
            }

            // Bulk-enable stay-in-string tokens in ~1.5 us via precomputed 31 KiB bitsets.
            if (rem_cp >= vocab_->max_stay_cp()) {
                if (can_close_now && !has_key_collision_guard) {
                    or_masks(mask_out, vocab_->mask_string_stay_and_close().data(), mw);
                } else {
                    or_masks(mask_out, vocab_->mask_string_stay().data(), mw);
                    for (const auto& t : vocab_->str_close_only()) {
                        if (f.count + t.cp >= min_len) {
                            if (has_key_collision_guard) {
                                candidates.push_back(t.id);
                            } else {
                                set_bit(mask_out, static_cast<std::size_t>(t.id));
                            }
                        }
                    }
                }
            } else if (rem_cp <= VocabIndex::kMaxFastCpLen) {
                or_masks(mask_out, vocab_->mask_string_stay_upto_cp(rem_cp).data(), mw);
                for (const auto& t : vocab_->str_close_only()) {
                    if (t.cp <= rem_cp && f.count + t.cp >= min_len) {
                        if (has_key_collision_guard) {
                            candidates.push_back(t.id);
                        } else {
                            set_bit(mask_out, static_cast<std::size_t>(t.id));
                        }
                    }
                }
            } else {
                or_masks(mask_out, vocab_->mask_string_stay_upto_cp(VocabIndex::kMaxFastCpLen).data(), mw);
                for (const auto& t : vocab_->str_stay_long()) {
                    if (t.cp <= rem_cp) set_bit(mask_out, static_cast<std::size_t>(t.id));
                }
                for (const auto& t : vocab_->str_close_only()) {
                    if (t.cp <= rem_cp && f.count + t.cp >= min_len) {
                        if (has_key_collision_guard) {
                            candidates.push_back(t.id);
                        } else {
                            set_bit(mask_out, static_cast<std::size_t>(t.id));
                        }
                    }
                }
            }

            // StayNormal + EndEscape + EndUtf8 are already folded into mask_string_stay_* above.
            need_str_close_sfx = true;
            break;
        }

        case Frame::Kind::NumberBody: {
            const auto ns = static_cast<Frame::NumState>(f.sub_state);
            if (ns == Frame::NumState::Start) {
                need_num_start = true;
            } else {
                need_num_cont = true;
                if (frame_can_accept_eos(th, *schema_) && th.stack.size() >= 2) {
                    add_structural_for_frame(th.stack[th.stack.size() - 2]);
                }
            }
            break;
        }

        case Frame::Kind::LiteralBody: {
            if (f.flag) {
                const std::string& key = schema_->node(f.schema_id).properties[f.prop_idx].json_key;
                if (f.count < key.size()) {
                    add_literal_candidates(std::string_view(key).substr(f.count), candidates);
                }
            } else {
                const auto& lits = schema_->node(f.schema_id).literals;
                if (f.prop_idx < f.hi_idx && lits[f.prop_idx].size() == f.count &&
                    th.stack.size() >= 2) {
                    add_structural_for_frame(th.stack[th.stack.size() - 2]);
                }
                // A covered prefix yields the same candidate tokens for every
                // longer literal in its sorted run. Token validation still
                // considers the full set of alternatives.
                auto lit = lits.begin() + f.prop_idx;
                const auto end = lits.begin() + f.hi_idx;
                if (lit != end && lit->size() == f.count) ++lit;
                while (lit != end) {
                    const auto tail = std::string_view(*lit).substr(f.count);
                    const auto covered = add_literal_candidates(tail, candidates);
                    lit = std::partition_point(lit + 1, end, [&](const std::string& value) {
                        return std::string_view(value).substr(f.count).starts_with(covered);
                    });
                }
            }
            break;
        }

        case Frame::Kind::ObjectKeyChoice: {
            std::string_view covered;
            matching_keys(f, schema_->node(f.schema_id), [&](auto, std::string_view tail) {
                if (covered.empty() || !tail.starts_with(covered)) {
                    covered = add_literal_candidates(tail, candidates);
                }
            });
            break;
        }
        }
    }

    if (need_fallback_full) {
        return fill_token_mask_bruteforce(mask_out, mask_words);
    }

    // Vocab buckets are lexicographic. Reuse the parser state up to the
    // common prefix, including a rejected prefix (an empty frontier).
    std::vector<std::vector<Thread>> levels;
    std::string_view previous;
    auto test_span = [&](std::span<const TokenId> span) {
        const auto& tok = vocab_->tokenizer();
        for (TokenId id : span) {
            const auto uid = static_cast<std::size_t>(id);
            if ((mask_out[uid >> 5] & (1u << (uid & 31u))) != 0u) continue;
            const auto bytes = tok.decoded_token(id).bytes;
            std::size_t n = 0;
            while (n < bytes.size() && n < previous.size() && bytes[n] == previous[n]) ++n;
            while (n < bytes.size() && (!n || !levels[n - 1].empty())) {
                if (levels.size() == n) levels.emplace_back();
                auto& next = levels[n];
                next.clear();
                for (const auto& th : n ? levels[n - 1] : threads_) {
                    step_byte_thread(th, static_cast<unsigned char>(bytes[n]), *schema_, next);
                }
                ++n;
            }
            previous = bytes.substr(0, n);
            if (n && !levels[n - 1].empty()) set_bit(mask_out, uid);
        }
    };

    // A whitespace-only token stays in the same gap. The union of the
    // accepting threads is the largest remaining whitespace allowance.
    if (ws_room) {
        const auto& tok = vocab_->tokenizer();
        for (const TokenId id : vocab_->ws_only()) {
            if (tok.decoded_token(id).bytes.size() <= ws_room) set_bit(mask_out, id);
        }
    }
    for (unsigned char ch : {'{', '}', '[', ']', ':', ',', '"'}) {
        if (need_non_ws[ch]) test_span(vocab_->first_non_ws(ch));
    }
    if (need_true) test_span(vocab_->true_tokens());
    if (need_false) test_span(vocab_->false_tokens());
    if (need_null) test_span(vocab_->null_tokens());
    if (need_num_start) test_span(vocab_->number_start_tokens());
    if (need_num_cont) test_span(vocab_->number_cont_tokens());
    if (need_str_close_sfx) test_span(vocab_->str_close_suffix());
    if (need_str_utf8_lead) test_span(vocab_->str_partial_utf8_lead());
    if (need_str_utf8_cont) test_span(vocab_->str_partial_utf8_cont());
    if (need_after_bs_spec) test_span(vocab_->after_bs_special());
    for (std::size_t h = 1; h <= 4; ++h) {
        if (need_hex_spec[h]) test_span(vocab_->hex_special(h));
    }
    if (!candidates.empty()) test_span(candidates);

    std::size_t count = count_mask_bits(mask_out, mask_words);
    if (count == 0) {
        // Defensive fallback: never leave an all-zero mask on GPU.
        for (TokenId eos : vocab_->eos_token_ids()) {
            if (eos >= 0 && static_cast<std::size_t>(eos) < vocab_->vocab_size()) {
                set_bit(mask_out, static_cast<std::size_t>(eos));
            }
        }
        count = count_mask_bits(mask_out, mask_words);
    }
    return count;
}

std::size_t StructuredOutputMatcher::fill_token_mask_bruteforce(std::uint32_t* mask_out,
                                                                std::size_t mask_words) const {
    if (!valid() || mask_words < vocab_->mask_words()) {
        throw std::invalid_argument("fill_token_mask_bruteforce: invalid buffer");
    }
    std::memset(mask_out, 0, mask_words * sizeof(std::uint32_t));
    if (is_waiting_for_think_close()) {
        for (std::size_t id = 0; id < vocab_->vocab_size(); ++id) {
            if (is_token_allowed(static_cast<TokenId>(id))) set_bit(mask_out, id);
        }
        return count_mask_bits(mask_out, mask_words);
    }
    if ((phase_ != Phase::Active && phase_ != Phase::BeforeOutput) || threads_.empty()) return 0;

    if (phase_ == Phase::BeforeOutput && vocab_->think_open_token_id() >= 0 &&
        static_cast<std::size_t>(vocab_->think_open_token_id()) < vocab_->vocab_size()) {
        set_bit(mask_out, static_cast<std::size_t>(vocab_->think_open_token_id()));
    }

    const auto& tok = vocab_->tokenizer();
    const auto eos  = vocab_->eos_token_ids();
    const bool acc  = is_accepting();
    for (std::size_t raw_id = 0; raw_id < vocab_->vocab_size(); ++raw_id) {
        const auto id = static_cast<TokenId>(raw_id);
        if (!tok.is_valid_token(id)) continue;
        if (std::find(eos.begin(), eos.end(), id) != eos.end()) {
            if (acc) set_bit(mask_out, raw_id);
            continue;
        }
        const DecodedTokenView dv = tok.decoded_token(id);
        if (dv.special || dv.bytes.empty()) continue;
        if (test_token_on_threads(id, dv.bytes, false)) {
            set_bit(mask_out, raw_id);
        }
    }
    return count_mask_bits(mask_out, mask_words);
}

std::vector<TokenId>
StructuredOutputMatcher::compute_forced_tokens(std::size_t max_tokens) const {
    std::vector<TokenId> out;
    if (!valid() || phase_ != Phase::Active || max_tokens == 0 || threads_.empty()) return out;

    // Case 1: Root finished -> deterministically force primary EOS token.
    if (is_root_done()) {
        if (!vocab_->eos_token_ids().empty()) {
            out.push_back(vocab_->eos_token_ids().front());
        }
        return out;
    }

    // Retokenize from the same boundary as plain decoding after each step.
    // The byte cap, a split scalar and the tokenizer's word boundaries can all
    // change the next ID even when the emitted JSON bytes are identical.
    auto next = next_forced_token();
    if (!next) return out;
    StructuredOutputMatcher scratch = *this;
    while (next && scratch.advance_token(*next)) {
        out.push_back(*next);
        if (out.size() == max_tokens || scratch.is_root_done()) break;
        next = scratch.next_forced_token();
    }
    return out;
}

std::optional<TokenId> StructuredOutputMatcher::next_forced_token() const {
    if (threads_.size() != 1) return std::nullopt;

    constexpr std::size_t kMaxForcedBytes = 64;
    std::string forced_bytes;
    forced_bytes.reserve(kMaxForcedBytes);

    Thread cur = threads_[0];
    std::vector<Thread> next_threads;
    auto advance_forced_byte = [&](unsigned char b) -> bool {
        next_threads.clear();
        step_byte_thread(cur, b, *schema_, next_threads);
        if (next_threads.size() != 1) return false;
        forced_bytes.push_back(static_cast<char>(b));
        cur = std::move(next_threads[0]);
        return true;
    };
    auto try_expect_value = [&](std::uint32_t schema_id) -> bool {
        const auto& node = schema_->node(schema_id);
        switch (node.kind) {
        case CompiledSchema::NodeKind::Object:
            // An open object has no fixed key. The first token can also include
            // the quote, a newline, or the closing brace of an empty object.
            if (node.allow_additional && node.properties.empty()) return false;
            return advance_forced_byte('{');
        case CompiledSchema::NodeKind::Array:
            return advance_forced_byte('[');
        case CompiledSchema::NodeKind::String:
            return advance_forced_byte('"');
        case CompiledSchema::NodeKind::LiteralSet: {
            const auto& lits = node.literals;
            if (lits.empty() || lits.front().empty() || lits.back().empty() ||
                lits.front().front() != lits.back().front()) return false;
            return advance_forced_byte(static_cast<unsigned char>(lits.front().front()));
        }
        default:
            return false;
        }
    };

    for (int iter = 0; iter < 64 && forced_bytes.size() < kMaxForcedBytes; ++iter) {
        if (cur.stack.empty()) break;
        const Frame f = cur.stack.back();
        bool progressed = false;

        switch (f.kind) {
        case Frame::Kind::RootDone:
            break;

        case Frame::Kind::ExpectValue:
            progressed = try_expect_value(f.schema_id);
            break;

        case Frame::Kind::ObjectStart: {
            const auto& obj = schema_->node(f.schema_id);
            const auto ch   = object_choices(obj, f.prop_idx, f.count);
            if (ch.can_close && !ch.can_emit_any_prop) {
                progressed = advance_forced_byte('}');
            } else if (!ch.can_close && !ch.can_take_additional &&
                       ch.max_pick == ch.min_pick + 1u) {
                progressed = advance_forced_byte('"');
            }
            break;
        }

        case Frame::Kind::ObjectAfterKey:
            progressed = advance_forced_byte(':');
            break;

        case Frame::Kind::ObjectAfterValue: {
            const auto& obj = schema_->node(f.schema_id);
            const auto ch   = object_choices(obj, f.prop_idx, f.count);
            if (ch.can_close && !ch.can_emit_any_prop) {
                progressed = advance_forced_byte('}');
            } else if (!ch.can_close && ch.can_emit_any_prop) {
                progressed = advance_forced_byte(',');
            }
            break;
        }

        case Frame::Kind::ObjectAfterComma: {
            const auto& obj = schema_->node(f.schema_id);
            const auto ch   = object_choices(obj, f.prop_idx, f.count);
            if (!ch.can_take_additional && ch.max_pick == ch.min_pick + 1u) {
                progressed = advance_forced_byte('"');
            }
            break;
        }

        case Frame::Kind::ArrayStart: {
            const auto& arr = schema_->node(f.schema_id);
            if (arr.max_items && f.count >= *arr.max_items && f.count >= arr.min_items) {
                progressed = advance_forced_byte(']');
            } else if (f.count < arr.min_items) {
                const std::uint32_t item_schema =
                    (f.count < arr.prefix_item_schema_ids.size())
                        ? arr.prefix_item_schema_ids[f.count]
                        : arr.item_schema_id;
                progressed = try_expect_value(item_schema);
            }
            break;
        }

        case Frame::Kind::ArrayAfterItem: {
            const auto& arr = schema_->node(f.schema_id);
            if (arr.max_items && f.count >= *arr.max_items && f.count >= arr.min_items) {
                progressed = advance_forced_byte(']');
            } else if (f.count < arr.min_items) {
                progressed = advance_forced_byte(',');
            }
            break;
        }

        case Frame::Kind::ArrayAfterComma: {
            const auto& arr = schema_->node(f.schema_id);
            const std::uint32_t item_schema =
                (f.count < arr.prefix_item_schema_ids.size())
                    ? arr.prefix_item_schema_ids[f.count]
                    : arr.item_schema_id;
            progressed = try_expect_value(item_schema);
            break;
        }

        case Frame::Kind::LiteralBody: {
            // Every literal in the sorted interval shares the prefix of its two
            // endpoints. Consuming that span changes only the byte position.
            const auto& node = schema_->node(f.schema_id);
            if (!f.flag && f.prop_idx >= f.hi_idx) break;
            const auto& first = f.flag ? node.properties[f.prop_idx].json_key
                                       : node.literals[f.prop_idx];
            const bool single = f.flag || f.prop_idx + 1 == f.hi_idx;
            const auto& last = single ? first : node.literals[f.hi_idx - 1];
            const auto limit = std::min({first.size(), last.size(),
                                         f.count + kMaxForcedBytes - forced_bytes.size()});
            std::size_t end = f.count;
            while (end < limit && first[end] == last[end]) ++end;
            if (end == f.count) break;
            forced_bytes.append(first, f.count, end - f.count);
            if (single && end == first.size()) cur.stack.pop_back();
            else cur.stack.back().count = static_cast<std::uint32_t>(end);
            progressed = true;
            break;
        }

        case Frame::Kind::StringBody: {
            const auto& node = schema_->node(f.schema_id);
            const bool is_obj_key = f.flag;
            const std::optional<std::uint32_t> max_len =
                is_obj_key ? std::nullopt : node.max_length;
            if (max_len && f.count >= *max_len && f.utf8_rem == 0 &&
                static_cast<Frame::StringMode>(f.sub_state) == Frame::StringMode::Normal) {
                progressed = advance_forced_byte('"');
            }
            break;
        }

        case Frame::Kind::NumberBody:
        case Frame::Kind::ObjectKeyChoice:
            break;
        }

        if (!progressed) break;
    }

    // A byte-level token may end inside a scalar. Leave its continuation to
    // the mask. A shared literal prefix or the byte cap can also cut the
    // final scalar short, so only re-encode complete UTF-8.
    std::size_t complete = 0;
    while (complete < forced_bytes.size()) {
        const auto lead = static_cast<unsigned char>(forced_bytes[complete]);
        std::uint8_t rem = 0, lo, hi;
        if (lead >= 0x80 && !utf8_lead_info(lead, rem, lo, hi)) return std::nullopt;
        if (complete + rem >= forced_bytes.size()) break;
        complete += rem + 1;
    }
    if (complete == 0) return std::nullopt;

    const auto encoded = vocab_->tokenizer().encode(
        std::string_view(forced_bytes).substr(0, complete),
        EncodeOptions{.parse_added_tokens = false, .max_tokens = 1});
    if (encoded.empty()) return std::nullopt;
    return static_cast<TokenId>(encoded.front());
}

// -----------------------------------------------------------------------------------------------
// CompactBitmask (TP=2 Rank 0 -> Rank 1 wire encoding)

CompactBitmask CompactBitmask::encode_shard(const std::uint32_t* full_mask,
                                            std::size_t vocab_offset, std::size_t v_local) {
    CompactBitmask cb;
    if (full_mask == nullptr || v_local == 0) {
        cb.mode = Mode::Unconstrained;
        return cb;
    }

    const std::size_t local_words = (v_local + 31u) / 32u;
#ifdef CHONKENGINE_HAVE_BLOOD_HOST
    if (local_words >= 32 && chonkengine::blood_host::ensure_thread_registered()) {
        thread_local std::vector<std::uint32_t> blood_scratch;
        if (blood_scratch.size() < local_words) {
            blood_scratch.resize(local_words);
        }
        const std::size_t full_words = (vocab_offset + v_local + 31u) / 32u;
        std::uint64_t out_len        = 0;
        const std::uint8_t mode      = chonk_blood_encode_shard(
            full_mask, full_words, static_cast<std::uint64_t>(vocab_offset),
            static_cast<std::uint64_t>(v_local), blood_scratch.data(), local_words, &out_len);
        if (chonk_host_last_trap_code() == 0 && out_len <= local_words) {
            cb.mode = static_cast<Mode>(mode);
            cb.data.assign(blood_scratch.data(), blood_scratch.data() + out_len);
            return cb;
        }
    }
#endif
    std::vector<std::uint32_t> shard(local_words, 0u);
    if ((vocab_offset & 31u) == 0u) {
        const std::size_t word_off = vocab_offset >> 5;
        std::memcpy(shard.data(), full_mask + word_off, local_words * sizeof(std::uint32_t));
    } else {
        for (std::size_t i = 0; i < v_local; ++i) {
            const std::size_t g = vocab_offset + i;
            if ((full_mask[g >> 5] & (1u << (g & 31u))) != 0u) {
                shard[i >> 5] |= (1u << (i & 31u));
            }
        }
    }
    const std::size_t tail_bits = v_local & 31u;
    if (tail_bits != 0u) {
        shard.back() &= ((1u << tail_bits) - 1u);
    }

    const std::size_t allowed    = count_mask_bits(shard.data(), local_words);
    const std::size_t disallowed = v_local - allowed;
    // Choose whichever representation uses the fewest uint32_t words.
    if (allowed < local_words && allowed <= disallowed) {
        cb.mode = Mode::AllowList;
        cb.data.reserve(allowed);
        for (std::size_t w = 0; w < local_words; ++w) {
            std::uint32_t bits = shard[w];
            while (bits != 0u) {
                const auto tz = static_cast<std::size_t>(std::countr_zero(bits));
                cb.data.push_back(static_cast<std::uint32_t>((w << 5) + tz));
                bits &= (bits - 1u);
            }
        }
    } else if (disallowed < local_words) {
        cb.mode = Mode::DenyList;
        cb.data.reserve(disallowed);
        for (std::size_t w = 0; w < local_words; ++w) {
            std::uint32_t inv = ~shard[w];
            if (w + 1 == local_words && tail_bits != 0u) {
                inv &= ((1u << tail_bits) - 1u);
            }
            while (inv != 0u) {
                const auto tz = static_cast<std::size_t>(std::countr_zero(inv));
                cb.data.push_back(static_cast<std::uint32_t>((w << 5) + tz));
                inv &= (inv - 1u);
            }
        }
    } else {
        cb.mode = Mode::RawBitset;
        cb.data = std::move(shard);
    }
    return cb;
}

void CompactBitmask::decode_into(std::uint32_t* local_mask_out, std::size_t v_local) const {
    const std::size_t local_words = (v_local + 31u) / 32u;
#ifdef CHONKENGINE_HAVE_BLOOD_HOST
    if (local_words >= 64 && local_mask_out != nullptr &&
        chonkengine::blood_host::ensure_thread_registered()) {
        chonk_blood_decode_shard(static_cast<std::uint8_t>(mode), data.data(), data.size(),
                                 static_cast<std::uint64_t>(v_local), local_mask_out, local_words);
        if (chonk_host_last_trap_code() == 0) {
            return;
        }
    }
#endif
    switch (mode) {
    case Mode::Unconstrained:
        std::memset(local_mask_out, 0xFF, local_words * sizeof(std::uint32_t));
        break;
    case Mode::AllowList:
        std::memset(local_mask_out, 0, local_words * sizeof(std::uint32_t));
        for (std::uint32_t idx : data) {
            if (idx < v_local) set_bit(local_mask_out, idx);
        }
        break;
    case Mode::DenyList:
        std::memset(local_mask_out, 0xFF, local_words * sizeof(std::uint32_t));
        for (std::uint32_t idx : data) {
            if (idx < v_local) local_mask_out[idx >> 5] &= ~(1u << (idx & 31u));
        }
        break;
    case Mode::RawBitset: {
        const std::size_t n = std::min(local_words, data.size());
        if (n > 0) std::memcpy(local_mask_out, data.data(), n * sizeof(std::uint32_t));
        if (n < local_words) {
            std::memset(local_mask_out + n, 0, (local_words - n) * sizeof(std::uint32_t));
        }
        break;
    }
    }
    const std::size_t tail_bits = v_local & 31u;
    if (tail_bits != 0u && local_words > 0) {
        local_mask_out[local_words - 1] &= ((1u << tail_bits) - 1u);
    }
}

}  // namespace chonkengine::text
