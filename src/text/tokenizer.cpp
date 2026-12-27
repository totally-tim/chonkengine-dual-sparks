// Tekken v15 (n4-v6) byte-level BPE tokenizer for Mistral 5 Nano.
#include "text/tokenizer.h"

#ifdef CHONKENGINE_HAVE_BLOOD_HOST
#include "chonk_blood_runtime.h"
#endif

#include "core/model_dims.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace chonkengine::text {
namespace {

using Json    = nlohmann::json;
namespace uni = chonkengine::text::unicode_internal;

// Exact base64 decoder for Tekken vocab token_bytes entries.
std::string decode_base64(std::string_view encoded) {
    static constexpr std::array<std::int8_t, 256> kTable = [] {
        std::array<std::int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<std::size_t>(c)] = static_cast<std::int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<std::size_t>(c)] = static_cast<std::int8_t>(26 + c - 'a');
        for (int c = '0'; c <= '9'; ++c) t[static_cast<std::size_t>(c)] = static_cast<std::int8_t>(52 + c - '0');
        t[static_cast<std::size_t>('+')] = 62;
        t[static_cast<std::size_t>('/')] = 63;
        return t;
    }();

    std::string out;
    out.reserve((encoded.size() * 3u) / 4u + 1u);
    std::uint32_t acc = 0;
    int bits          = 0;
    for (const char ch : encoded) {
        if (ch == '=' || ch == '\r' || ch == '\n' || ch == ' ') continue;
        const std::int8_t v = kTable[static_cast<unsigned char>(ch)];
        if (v < 0) throw std::invalid_argument("tekken.json: invalid base64 in token_bytes");
        acc = (acc << 6) | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

// Pre-tokenized span in byte offsets [begin, end).
struct PieceSpan {
    std::size_t begin = 0;
    std::size_t end   = 0;
};

// Exact hand-coded Unicode scanner for Tekken v15 pat_str:
//   1. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//   2. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//   3. \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
//   4. \p{N}{1,2}
//   5.  ?[^\s\p{L}\p{N}]+[\r\n/]*
//   6. \s*[\r\n]+
//   7. \s+(?!\S)
//   8. \s+
std::vector<PieceSpan> split_tekken_v15(std::string_view text) {
    std::vector<PieceSpan> pieces;
    if (text.empty()) return pieces;

    // Decode UTF-8 codepoints with graceful single-byte fallback for any invalid UTF-8 bytes
    // (preserving raw bytes exactly without throwing on arbitrary byte strings).
    struct CpInfo {
        std::int32_t cp   = 0;
        std::size_t off   = 0;
        std::size_t len   = 0;
        std::uint8_t flag = 0;
    };

    std::vector<CpInfo> cps;
    cps.reserve(text.size());
    for (std::size_t off = 0; off < text.size();) {
        const auto lead = static_cast<unsigned char>(text[off]);
        if (lead < 0x80u) {
            cps.push_back(CpInfo{static_cast<std::int32_t>(lead), off, 1u,
                                 uni::tekken_flags(static_cast<std::int32_t>(lead))});
            ++off;
            continue;
        }
        try {
            const uni::CodepointSpan sp = uni::utf8_codepoint_at(text, off, "tekken");
            cps.push_back(CpInfo{sp.value, sp.offset, sp.length, uni::tekken_flags(sp.value)});
            off += sp.length;
        } catch (...) {
            // Invalid UTF-8 byte: treat as opaque non-letter/non-number/non-space byte.
            cps.push_back(CpInfo{-1, off, 1u, uni::kTkNone});
            ++off;
        }
    }

    const std::size_t n = cps.size();
    const auto is_prefix = [&](std::size_t idx) noexcept -> bool {
        const auto& c = cps[idx];
        return c.cp != '\r' && c.cp != '\n' && ((c.flag & (uni::kTkLetter | uni::kTkNumber)) == 0);
    };
    const auto is_u = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & uni::kTkUpper) != 0;
    };
    const auto is_l = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & uni::kTkLower) != 0;
    };
    const auto is_num = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & uni::kTkNumber) != 0;
    };
    const auto is_ws = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & uni::kTkSpace) != 0;
    };
    const auto is_punct_other = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & (uni::kTkSpace | uni::kTkLetter | uni::kTkNumber)) == 0;
    };
    const auto is_nl = [&](std::size_t idx) noexcept -> bool {
        return cps[idx].cp == '\r' || cps[idx].cp == '\n';
    };

    // Helper for branch 1: starting at `start` (after optional prefix), greedily match U* then L+
    // with exact NFA backtracking across overlapping U & L sets (Lm, Lo, M).
    const auto match_u_star_l_plus = [&](std::size_t start) noexcept -> std::size_t {
        std::size_t u_end = start;
        while (u_end < n && is_u(u_end)) ++u_end;
        // Backtrack j from u_end down to start looking for the largest j where cps[j] is in L.
        for (std::size_t j = u_end;; --j) {
            if (j < n && is_l(j)) {
                std::size_t end = j + 1;
                while (end < n && is_l(end)) ++end;
                return end;
            }
            if (j == start) break;
        }
        return 0;
    };

    // Helper for branch 2: starting at `start`, greedily match U+ then L*.
    const auto match_u_plus_l_star = [&](std::size_t start) noexcept -> std::size_t {
        if (start >= n || !is_u(start)) return 0;
        std::size_t end = start + 1;
        while (end < n && is_u(end)) ++end;
        while (end < n && is_l(end)) ++end;
        return end;
    };

    pieces.reserve(n / 3 + 4);
    for (std::size_t i = 0; i < n;) {
        std::size_t end = 0;

        // Branch 1: [^\r\n\p{L}\p{N}]? U* L+
        if (is_prefix(i)) {
            end = match_u_star_l_plus(i + 1);
        }
        if (end == 0) {
            end = match_u_star_l_plus(i);
        }

        // Branch 2: [^\r\n\p{L}\p{N}]? U+ L*
        if (end == 0) {
            if (is_prefix(i)) {
                end = match_u_plus_l_star(i + 1);
            }
            if (end == 0) {
                end = match_u_plus_l_star(i);
            }
        }

        // Branch 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
        if (end == 0 && is_num(i)) {
            std::size_t run_end = i + 1;
            while (run_end < n && is_num(run_end)) ++run_end;
            const std::size_t run_len = run_end - i;
            const std::size_t take    = (run_len % 3u == 0u) ? 3u : (run_len % 3u);
            end                       = i + take;
        }

        // Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        if (end == 0) {
            std::size_t p_start = i;
            if (cps[i].cp == ' ' && i + 1 < n && is_punct_other(i + 1)) {
                p_start = i + 1;
            }
            if (p_start < n && is_punct_other(p_start)) {
                end = p_start + 1;
                while (end < n && is_punct_other(end)) ++end;
                while (end < n && (is_nl(end) || cps[end].cp == '/')) ++end;
            }
        }

        // Branch 6, 7, 8: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (end == 0 && is_ws(i)) {
            std::size_t ws_end = i + 1;
            while (ws_end < n && is_ws(ws_end)) ++ws_end;
            // Branch 6: find last \r or \n in [i, ws_end)
            std::size_t last_nl = n;
            for (std::size_t j = ws_end; j > i; --j) {
                if (is_nl(j - 1)) {
                    last_nl = j - 1;
                    break;
                }
            }
            if (last_nl != n) {
                end = last_nl + 1;
            } else if (ws_end == n) {
                // Branch 7 at EOF: matches all trailing whitespace.
                end = ws_end;
            } else if (ws_end - i >= 2) {
                // Branch 7 before non-whitespace: leave final whitespace char for next token.
                end = ws_end - 1;
            } else {
                // Branch 8: single whitespace char.
                end = ws_end;
            }
        }

        // Safety net (should be unreachable because every char is either \s or [^\s\p{L}\p{N}] or L/N).
        if (end <= i) end = i + 1;

        const std::size_t byte_begin = cps[i].off;
        const std::size_t byte_end   = cps[end - 1].off + cps[end - 1].len;
        pieces.push_back(PieceSpan{byte_begin, byte_end});
        i = end;
    }
    return pieces;
}

#ifdef CHONKENGINE_HAVE_BLOOD_HOST

}  // namespace

struct BloodBpeTable {
    std::vector<chonk_host_BpeRankSlot> slots;
    std::vector<std::uint8_t> arena;
};

namespace {

std::shared_ptr<const BloodBpeTable> build_blood_bpe_table(
    const std::vector<std::string>& decoded, std::size_t num_special) {
    if (decoded.size() <= num_special) return nullptr;
    if (!chonkengine::blood_host::ensure_thread_registered()) return nullptr;

    const std::size_t inner = decoded.size() - num_special;
    std::size_t total_bytes = 0;
    for (std::size_t r = 0; r < inner; ++r) {
        total_bytes += decoded[num_special + r].size();
    }
    // Blood long-key arena offset packs into 22 bits (4 MiB max) and length into 9 bits (<= 511 B).
    if (total_bytes >= (1u << 22)) return nullptr;

    auto tbl = std::make_shared<BloodBpeTable>();
    tbl->arena.reserve(total_bytes + 8);
    std::vector<std::uint32_t> offsets(inner);
    std::vector<std::uint16_t> lengths(inner);
    for (std::size_t r = 0; r < inner; ++r) {
        const std::string& s = decoded[num_special + r];
        if (s.size() > 511u) return nullptr;
        offsets[r] = static_cast<std::uint32_t>(tbl->arena.size());
        lengths[r] = static_cast<std::uint16_t>(s.size());
        tbl->arena.insert(tbl->arena.end(), reinterpret_cast<const std::uint8_t*>(s.data()),
                          reinterpret_cast<const std::uint8_t*>(s.data() + s.size()));
    }
    std::size_t cap = 64;
    while (cap < inner * 2u) cap <<= 1u;
    tbl->slots.resize(cap);
    chonk_blood_bpe_table_build(tbl->slots.data(), tbl->slots.size(),
                                tbl->arena.data(), tbl->arena.size(),
                                offsets.data(), offsets.size(),
                                lengths.data(), lengths.size());
    if (chonk_host_last_trap_code() != 0) return nullptr;
    return tbl;
}

#endif  // CHONKENGINE_HAVE_BLOOD_HOST

}  // namespace

std::uint64_t TekkenRankTable::hash_bytes(std::string_view s) noexcept {
    // 64-bit FNV-1a with final Murmur3 avalanche mix.
    std::uint64_t h = 14695981039346656037ULL;
    for (const char ch : s) {
        h ^= static_cast<unsigned char>(ch);
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

void TekkenRankTable::build(const std::vector<std::string>& token_bytes_by_rank) {
    const std::size_t count = token_bytes_by_rank.size();
    std::size_t total_bytes = 0;
    for (const auto& s : token_bytes_by_rank) total_bytes += s.size();

    arena_.clear();
    arena_.reserve(total_bytes);
    std::size_t cap = 1;
    while (cap < count * 2u) cap <<= 1u;
    slots_.assign(cap, Slot{});
    mask_ = cap - 1u;

    for (std::size_t rank = 0; rank < count; ++rank) {
        const std::string& s = token_bytes_by_rank[rank];
        if (s.size() > std::numeric_limits<std::uint16_t>::max()) {
            throw std::invalid_argument("tekken.json: token byte length exceeds 65535");
        }
        const std::uint32_t offset = static_cast<std::uint32_t>(arena_.size());
        arena_.append(s);
        const std::uint64_t h = hash_bytes(s);
        std::size_t idx       = static_cast<std::size_t>(h) & mask_;
        while (slots_[idx].rank >= 0) {
            idx = (idx + 1u) & mask_;
        }
        slots_[idx] = Slot{
            .hash   = h,
            .offset = offset,
            .len    = static_cast<std::uint16_t>(s.size()),
            .rank   = static_cast<std::int32_t>(rank),
        };
    }
}

int TekkenRankTable::find_rank(std::string_view bytes) const noexcept {
    if (slots_.empty()) return -1;
    const std::uint64_t h = hash_bytes(bytes);
    std::size_t idx       = static_cast<std::size_t>(h) & mask_;
    while (true) {
        const Slot& s = slots_[idx];
        if (s.rank < 0) return -1;
        if (s.hash == h && s.len == bytes.size() &&
            std::string_view(arena_.data() + s.offset, s.len) == bytes) {
            return s.rank;
        }
        idx = (idx + 1u) & mask_;
    }
}

Tokenizer Tokenizer::from_file(const std::filesystem::path& tekken_json_path) {
    std::ifstream in(tekken_json_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open tekken tokenizer: " + tekken_json_path.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string contents = ss.str();
    return Tokenizer(TokenizerResources{.tekken_json = contents});
}

Tokenizer::Tokenizer(TokenizerResources resources) {
    Json root;
    try {
        root = Json::parse(resources.tekken_json);
    } catch (const Json::exception& e) {
        throw std::invalid_argument(std::string("malformed tekken.json: ") + e.what());
    }
    if (!root.is_object() || !root.contains("config") || !root.contains("vocab")) {
        throw std::invalid_argument("tekken.json missing required 'config' or 'vocab'");
    }

    const Json& cfg            = root.at("config");
    const std::size_t v_size   = cfg.at("default_vocab_size").get<std::size_t>();
    num_special_tokens_        = cfg.at("default_num_special_tokens").get<std::size_t>();
    const std::size_t inner_sz = v_size - num_special_tokens_;

    decoded_token_bytes_.assign(v_size, {});
    valid_token_ids_.assign(v_size, true);
    special_token_ids_.assign(v_size, false);
    control_token_ids_.assign(v_size, false);

    // 1. Parse special tokens (IDs 0 .. num_special_tokens_ - 1).
    if (root.contains("special_tokens") && root.at("special_tokens").is_array()) {
        for (const Json& st : root.at("special_tokens")) {
            const int rank = st.at("rank").get<int>();
            if (rank < 0 || static_cast<std::size_t>(rank) >= num_special_tokens_) {
                throw std::invalid_argument("tekken.json: special token rank out of range");
            }
            const std::string tok_str = st.at("token_str").get<std::string>();
            const bool is_ctrl        = st.value("is_control", true);
            decoded_token_bytes_[static_cast<std::size_t>(rank)] = tok_str;
            special_token_ids_[static_cast<std::size_t>(rank)]   = true;
            control_token_ids_[static_cast<std::size_t>(rank)]   = is_ctrl;
            if (!tok_str.empty()) {
                special_tokens_.push_back(SpecialTokenEntry{rank, tok_str, is_ctrl});
            }
        }
    }
    // Fill any undefined special token slots up to num_special_tokens_ with <SPECIAL_i>.
    for (std::size_t i = 0; i < num_special_tokens_; ++i) {
        if (!special_token_ids_[i]) {
            const std::string filler = "<SPECIAL_" + std::to_string(i) + ">";
            decoded_token_bytes_[i]  = filler;
            special_token_ids_[i]    = true;
            control_token_ids_[i]    = true;
            special_tokens_.push_back(SpecialTokenEntry{static_cast<int>(i), filler, true});
        }
    }

    // Sort special tokens longest-first for greedy matching when parse_added_tokens=true.
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const SpecialTokenEntry& a, const SpecialTokenEntry& b) {
                  return a.content.size() != b.content.size() ? a.content.size() > b.content.size()
                                                              : a.id < b.id;
              });
    for (std::size_t i = 0; i < special_tokens_.size(); ++i) {
        if (!special_tokens_[i].content.empty()) {
            special_candidates_[static_cast<unsigned char>(special_tokens_[i].content[0])].push_back(i);
        }
    }

    // 2. Parse BPE vocab (ranks 0 .. inner_sz - 1 -> token IDs num_special_tokens_ + rank).
    const Json& vocab = root.at("vocab");
    if (!vocab.is_array() || vocab.size() < inner_sz) {
        throw std::invalid_argument("tekken.json: vocab shorter than vocab_size - num_special_tokens");
    }
    std::vector<std::string> by_rank(inner_sz);
    for (std::size_t i = 0; i < inner_sz; ++i) {
        const Json& entry = vocab[i];
        const int rank    = entry.at("rank").get<int>();
        if (rank < 0 || static_cast<std::size_t>(rank) >= inner_sz) {
            throw std::invalid_argument("tekken.json: vocab rank out of range");
        }
        std::string raw_bytes = decode_base64(entry.at("token_bytes").get<std::string>());
        by_rank[static_cast<std::size_t>(rank)]                             = raw_bytes;
        decoded_token_bytes_[num_special_tokens_ + static_cast<std::size_t>(rank)] = std::move(raw_bytes);
    }
    rank_table_.build(by_rank);
#ifdef CHONKENGINE_HAVE_BLOOD_HOST
    blood_bpe_table_ = build_blood_bpe_table(decoded_token_bytes_, num_special_tokens_);
#endif

    // 3. Parse model_settings_builder if present.
    if (root.contains("model_settings_builder") && root.at("model_settings_builder").is_object()) {
        const Json& msb = root.at("model_settings_builder");
        if (msb.contains("reasoning_effort") && msb.at("reasoning_effort").is_object()) {
            const Json& re = msb.at("reasoning_effort");
            if (re.contains("default") && re.at("default").is_string()) {
                default_reasoning_effort_ = re.at("default").get<std::string>();
            }
            if (re.contains("values") && re.at("values").is_array()) {
                valid_reasoning_efforts_.clear();
                for (const Json& v : re.at("values")) {
                    if (v.is_string()) valid_reasoning_efforts_.push_back(v.get<std::string>());
                }
            }
        }
    }

    const int eos = special_token_id("</s>");
    default_stop_token_ids_ = {eos >= 0 ? eos : dims::kTokEos};
}

int Tokenizer::special_token_id(std::string_view token_str) const noexcept {
    for (const SpecialTokenEntry& e : special_tokens_) {
        if (e.content == token_str) return e.id;
    }
    return -1;
}

bool Tokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < special_token_ids_.size() &&
           special_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_control_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < control_token_ids_.size() &&
           control_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < valid_token_ids_.size() &&
           valid_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return decoded_token_bytes_.size() == size;
}

void Tokenizer::encode_piece_bpe(std::string_view piece, std::vector<int>& out,
                                 std::size_t max_tokens) const {
    if (piece.empty() || out.size() >= max_tokens) return;

    // Fast path: whole piece is directly in vocab!
    const int direct = rank_table_.find_rank(piece);
    if (direct >= 0) {
        out.push_back(static_cast<int>(num_special_tokens_) + direct);
        return;
    }
    if (piece.size() == 1) {
        out.push_back(static_cast<int>(num_special_tokens_) +
                      static_cast<unsigned char>(piece[0]));
        return;
    }

    // Exact tiktoken byte_pair_merge:
    // parts[k] = {start_byte_offset, merge_rank_with_next_part}
    constexpr int kInf = std::numeric_limits<int>::max();
    struct Part {
        std::size_t start = 0;
        int rank          = kInf;
    };

    const std::size_t len = piece.size();
    std::vector<Part> parts(len + 1u);
    for (std::size_t i = 0; i <= len; ++i) {
        parts[i].start = i;
        parts[i].rank  = kInf;
    }

    const auto get_rank = [&](std::size_t idx) noexcept -> int {
        if (idx + 2u >= parts.size()) return kInf;
        const std::size_t b = parts[idx].start;
        const std::size_t e = parts[idx + 2u].start;
        const int r         = rank_table_.find_rank(piece.substr(b, e - b));
        return r >= 0 ? r : kInf;
    };

    for (std::size_t i = 0; i + 2u < parts.size(); ++i) {
        parts[i].rank = get_rank(i);
    }

    while (parts.size() > 2u) {
        int best_rank       = kInf;
        std::size_t best_i  = 0;
        const std::size_t m = parts.size() - 2u;
        for (std::size_t i = 0; i < m; ++i) {
            if (parts[i].rank < best_rank) {
                best_rank = parts[i].rank;
                best_i    = i;
            }
        }
        if (best_rank == kInf) break;

        // Remove parts[best_i + 1], merging parts[best_i] with parts[best_i + 1].
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_i + 1u));
        parts[best_i].rank = get_rank(best_i);
        if (best_i > 0) {
            parts[best_i - 1u].rank = get_rank(best_i - 1u);
        }
    }

    for (std::size_t i = 0; i + 1u < parts.size() && out.size() < max_tokens; ++i) {
        const std::size_t b = parts[i].start;
        const std::size_t e = parts[i + 1u].start;
        const int r         = rank_table_.find_rank(piece.substr(b, e - b));
        if (r < 0) {
            // Fallback byte-by-byte (should never trigger since ranks 0..255 cover all bytes).
            for (std::size_t k = b; k < e && out.size() < max_tokens; ++k) {
                out.push_back(static_cast<int>(num_special_tokens_) +
                              static_cast<unsigned char>(piece[k]));
            }
        } else {
            out.push_back(static_cast<int>(num_special_tokens_) + r);
        }
    }
}

void Tokenizer::encode_plain(std::string_view text, std::vector<int>& out,
                             std::size_t max_tokens) const {
    if (text.empty() || out.size() >= max_tokens) return;
#ifdef CHONKENGINE_HAVE_BLOOD_HOST
    if (blood_bpe_table_ && chonkengine::blood_host::ensure_thread_registered()) {
        const BloodBpeTable& tbl = *blood_bpe_table_;
        const std::size_t rem    = max_tokens - out.size();
        const std::size_t need   = std::min(text.size(), rem);
        thread_local std::vector<std::int32_t> blood_out;
        if (blood_out.size() < need) blood_out.resize(need);
        const std::int64_t written = chonk_blood_bpe_encode_ascii(
            tbl.slots.data(), tbl.slots.size(),
            tbl.arena.data(), tbl.arena.size(),
            static_cast<std::int32_t>(num_special_tokens_),
            reinterpret_cast<const std::uint8_t*>(text.data()), text.size(),
            blood_out.data(), need, static_cast<std::uint64_t>(rem));
        if (written >= 0 && chonk_host_last_trap_code() == 0) {
            out.insert(out.end(), blood_out.data(),
                       blood_out.data() + static_cast<std::size_t>(written));
            return;
        }
    }
#endif
    const auto pieces = split_tekken_v15(text);
    for (const PieceSpan& sp : pieces) {
        if (out.size() >= max_tokens) break;
        encode_piece_bpe(text.substr(sp.begin, sp.end - sp.begin), out, max_tokens);
    }
}

std::vector<int> Tokenizer::encode(std::string_view text, EncodeOptions options) const {
    std::vector<int> out;
    if (text.empty() || options.max_tokens == 0) return out;
    out.reserve(std::min<std::size_t>(text.size() / 3u + 8u, options.max_tokens));

    if (!options.parse_added_tokens) {
        encode_plain(text, out, options.max_tokens);
        return out;
    }

    std::size_t plain_start = 0;
    std::size_t pos         = 0;
    while (pos < text.size() && out.size() < options.max_tokens) {
        const auto& cands = special_candidates_[static_cast<unsigned char>(text[pos])];
        int matched_id    = -1;
        std::size_t matched_len = 0;
        for (const std::size_t idx : cands) {
            const SpecialTokenEntry& st = special_tokens_[idx];
            if (text.substr(pos).starts_with(st.content)) {
                matched_id  = st.id;
                matched_len = st.content.size();
                break;
            }
        }
        if (matched_id >= 0) {
            if (pos > plain_start) {
                encode_plain(text.substr(plain_start, pos - plain_start), out, options.max_tokens);
            }
            if (out.size() < options.max_tokens) {
                out.push_back(matched_id);
            }
            pos += matched_len;
            plain_start = pos;
        } else {
            ++pos;
        }
    }
    if (plain_start < text.size() && out.size() < options.max_tokens) {
        encode_plain(text.substr(plain_start), out, options.max_tokens);
    }
    return out;
}

DecodedTokenView Tokenizer::decoded_token(int id) const {
    if (!is_valid_token(id)) {
        throw std::out_of_range("token id out of range: " + std::to_string(id));
    }
    return DecodedTokenView{
        .bytes   = decoded_token_bytes_[static_cast<std::size_t>(id)],
        .special = special_token_ids_[static_cast<std::size_t>(id)],
    };
}

std::string_view Tokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    const DecodedTokenView v = decoded_token(id);
    if (skip_special_tokens && v.special) return {};
    return v.bytes;
}

std::string Tokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string out;
    for (const int id : ids) {
        if (!options.stop_token_ids.empty() &&
            std::find(options.stop_token_ids.begin(), options.stop_token_ids.end(), id) !=
                options.stop_token_ids.end()) {
            break;
        }
        const std::string_view bytes = decode_token_bytes(id, options.skip_special_tokens);
        out.append(bytes);
    }
    return out;
}

}  // namespace chonkengine::text
