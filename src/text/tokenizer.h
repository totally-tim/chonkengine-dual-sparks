// Tekken v15 (n4-v6) byte-level BPE tokenizer for Mistral 5 Nano.
// Implements exact tiktoken rank-based BPE over raw UTF-8 bytes with Tekken v15 Unicode
// pre-tokenization and 1,000 control/special tokens matching mistral-common >= 2.0.0rc1.
#pragma once

#include "text/byte_span.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace chonkengine::text {

struct EncodeOptions {
    bool parse_added_tokens = false;
    std::size_t max_tokens  = std::numeric_limits<std::size_t>::max();
};

struct DecodeOptions {
    bool skip_special_tokens = false;
    std::vector<int> stop_token_ids;
};

struct SpecialTokenEntry {
    int id = -1;
    std::string content;
    bool is_control = true;
};

struct DecodedTokenView {
    std::string_view bytes;
    bool special = false;
};

struct TokenizerResources {
    std::string_view tekken_json;
};

// Compact open-addressed hash table mapping raw token byte slices -> BPE rank (0 .. inner_vocab - 1).
// Stores all token bytes contiguously in one arena for cache-friendly probing during BPE merge.
class TekkenRankTable {
public:
    void build(const std::vector<std::string>& token_bytes_by_rank);
    [[nodiscard]] int find_rank(std::string_view bytes) const noexcept;

private:
    struct Slot {
        std::uint64_t hash   = 0;
        std::uint32_t offset = 0;
        std::uint16_t len    = 0;
        std::int32_t rank    = -1;
    };

    static std::uint64_t hash_bytes(std::string_view s) noexcept;

    std::string arena_;
    std::vector<Slot> slots_;
    std::size_t mask_ = 0;
};

struct BloodBpeTable;

class Tokenizer {
public:
    explicit Tokenizer(TokenizerResources resources);
    static Tokenizer from_file(const std::filesystem::path& tekken_json_path);

    [[nodiscard]] std::vector<int> encode(std::string_view text, EncodeOptions options = {}) const;
    [[nodiscard]] std::string decode(std::span<const int> ids, DecodeOptions options = {}) const;
    [[nodiscard]] DecodedTokenView decoded_token(int id) const;
    [[nodiscard]] std::string_view decode_token_bytes(int id,
                                                      bool skip_special_tokens = false) const;

    [[nodiscard]] const std::vector<int>& default_stop_token_ids() const noexcept {
        return default_stop_token_ids_;
    }

    [[nodiscard]] std::size_t vocab_size() const noexcept { return decoded_token_bytes_.size(); }
    [[nodiscard]] std::size_t num_special_tokens() const noexcept { return num_special_tokens_; }

    [[nodiscard]] int special_token_id(std::string_view token_str) const noexcept;
    [[nodiscard]] bool is_special_token(int id) const noexcept;
    [[nodiscard]] bool is_control_token(int id) const noexcept;
    [[nodiscard]] bool is_valid_token(int id) const noexcept;
    [[nodiscard]] bool has_exact_token_domain(std::size_t size) const noexcept;

    // Model settings metadata parsed from tekken.json ("model_settings_builder").
    [[nodiscard]] const std::string& default_reasoning_effort() const noexcept {
        return default_reasoning_effort_;
    }
    [[nodiscard]] const std::vector<std::string>& valid_reasoning_efforts() const noexcept {
        return valid_reasoning_efforts_;
    }

private:
    void encode_plain(std::string_view text, std::vector<int>& out, std::size_t max_tokens) const;
    void encode_piece_bpe(std::string_view piece, std::vector<int>& out,
                          std::size_t max_tokens) const;

    std::size_t num_special_tokens_ = 1000;
    std::vector<std::string> decoded_token_bytes_;
    std::vector<bool> valid_token_ids_;
    std::vector<bool> special_token_ids_;
    std::vector<bool> control_token_ids_;
    std::vector<SpecialTokenEntry> special_tokens_;
    std::array<std::vector<std::size_t>, 256> special_candidates_;
    TekkenRankTable rank_table_;
    std::shared_ptr<const BloodBpeTable> blood_bpe_table_;
    std::vector<int> default_stop_token_ids_;
    std::string default_reasoning_effort_ = "high";
    std::vector<std::string> valid_reasoning_efforts_{"low", "high", "max"};
};

}  // namespace chonkengine::text
