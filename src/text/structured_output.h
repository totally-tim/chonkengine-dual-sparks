#pragma once

#include "chonkengine/types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace chonkengine::text {

class Tokenizer;

inline void validate_output_constraints(bool require_tool_call, const ResponseFormat& format) {
    if (require_tool_call && format.is_constrained()) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "a tool_choice that requires a function call cannot be combined "
                           "with a JSON response_format");
    }
}

// Precomputed vocabulary classification index for sub-50us JSON / JSON-Schema token bitmask
// generation over Qwen4's 248,320-token vocabulary. Built once at Frontend::load() and shared
// read-only across all concurrent requests.
class VocabIndex {
public:
    static constexpr std::size_t kMaxFastCpLen = 8;

    VocabIndex() = default;

    [[nodiscard]] static std::shared_ptr<const VocabIndex>
    build(std::shared_ptr<const Tokenizer> tokenizer,
          std::span<const TokenId> eos_token_ids);

    [[nodiscard]] std::size_t vocab_size() const noexcept { return vocab_size_; }
    [[nodiscard]] std::size_t mask_words() const noexcept { return mask_words_; }
    [[nodiscard]] std::span<const TokenId> eos_token_ids() const noexcept {
        return eos_token_ids_;
    }
    [[nodiscard]] TokenId think_open_token_id() const noexcept { return think_open_token_id_; }
    [[nodiscard]] TokenId think_close_token_id() const noexcept { return think_close_token_id_; }
    [[nodiscard]] std::span<const TokenId> think_crossings(std::size_t prefix) const noexcept {
        return think_crossings_[prefix];
    }
    [[nodiscard]] std::span<const std::uint32_t> mask_valid() const noexcept { return mask_valid_; }
    [[nodiscard]] const Tokenizer& tokenizer() const noexcept { return *tokenizer_; }
    [[nodiscard]] std::shared_ptr<const Tokenizer> shared_tokenizer() const noexcept {
        return tokenizer_;
    }

    struct TokenWithCp {
        TokenId id         = -1;
        std::uint16_t cp   = 0;
    };

    struct SortedToken {
        std::string_view bytes;
        TokenId id = -1;
    };

    [[nodiscard]] std::span<const std::uint32_t> mask_string_stay() const noexcept {
        return mask_string_stay_;
    }
    [[nodiscard]] std::span<const std::uint32_t> mask_string_stay_and_close() const noexcept {
        return mask_string_stay_and_close_;
    }
    [[nodiscard]] std::span<const std::uint32_t> mask_string_stay_upto_cp(std::size_t k) const noexcept {
        return mask_string_stay_upto_cp_[k];
    }
    [[nodiscard]] std::span<const std::uint32_t> mask_after_bs_stay() const noexcept {
        return mask_after_bs_stay_;
    }
    [[nodiscard]] std::span<const std::uint32_t> mask_hex_stay(std::size_t rem) const noexcept {
        return mask_hex_stay_[rem];
    }
    [[nodiscard]] std::span<const TokenWithCp> str_stay_long() const noexcept {
        return str_stay_long_;
    }
    [[nodiscard]] std::span<const TokenWithCp> str_close_only() const noexcept {
        return str_close_only_;
    }
    [[nodiscard]] std::span<const TokenWithCp> str_end_esc() const noexcept {
        return str_end_esc_;
    }
    [[nodiscard]] std::span<const TokenId> str_close_suffix() const noexcept {
        return str_close_suffix_;
    }
    [[nodiscard]] std::span<const TokenId> str_partial_utf8_lead() const noexcept {
        return str_partial_utf8_lead_;
    }
    [[nodiscard]] std::span<const TokenId> str_partial_utf8_cont() const noexcept {
        return str_partial_utf8_cont_;
    }
    [[nodiscard]] std::span<const TokenWithCp> after_bs_stay_list() const noexcept {
        return after_bs_stay_list_;
    }
    [[nodiscard]] std::span<const TokenId> after_bs_special() const noexcept {
        return after_bs_special_;
    }
    [[nodiscard]] std::span<const TokenId> hex_special(std::size_t rem) const noexcept {
        return hex_special_[rem];
    }
    [[nodiscard]] std::span<const TokenWithCp> hex_stay_list(std::size_t rem) const noexcept {
        return hex_stay_list_[rem];
    }
    [[nodiscard]] std::span<const TokenId> ws_only() const noexcept { return ws_only_; }
    [[nodiscard]] std::span<const TokenId> first_non_ws(unsigned char ch) const noexcept {
        return by_first_non_ws_[ch];
    }
    [[nodiscard]] std::span<const TokenId> true_tokens() const noexcept { return true_tokens_; }
    [[nodiscard]] std::span<const TokenId> false_tokens() const noexcept { return false_tokens_; }
    [[nodiscard]] std::span<const TokenId> null_tokens() const noexcept { return null_tokens_; }
    [[nodiscard]] std::span<const TokenId> number_start_tokens() const noexcept {
        return number_start_tokens_;
    }
    [[nodiscard]] std::span<const TokenId> number_cont_tokens() const noexcept {
        return number_cont_tokens_;
    }
    [[nodiscard]] std::span<const SortedToken> sorted_tokens() const noexcept {
        return sorted_tokens_;
    }
    [[nodiscard]] std::uint16_t max_stay_cp() const noexcept { return max_stay_cp_; }

private:
    std::shared_ptr<const Tokenizer> tokenizer_;
    std::size_t vocab_size_ = 0;
    std::size_t mask_words_ = 0;
    std::vector<TokenId> eos_token_ids_;
    TokenId think_open_token_id_  = -1;
    TokenId think_close_token_id_ = -1;
    std::uint16_t max_stay_cp_    = 0;

    // Bitsets (each sized to mask_words_).
    std::vector<std::uint32_t> mask_string_stay_;
    std::vector<std::uint32_t> mask_string_stay_and_close_;
    std::array<std::vector<std::uint32_t>, kMaxFastCpLen + 1> mask_string_stay_upto_cp_;
    std::vector<std::uint32_t> mask_after_bs_stay_;
    std::array<std::vector<std::uint32_t>, 5> mask_hex_stay_;  // indexed by hex_rem in 1..4

    // Compact candidate token lists.
    std::vector<TokenWithCp> str_stay_long_;
    std::vector<TokenWithCp> str_close_only_;
    std::vector<TokenWithCp> str_end_esc_;
    std::vector<TokenId> str_close_suffix_;
    std::vector<TokenId> str_partial_utf8_lead_;
    std::vector<TokenId> str_partial_utf8_cont_;
    std::vector<TokenWithCp> after_bs_stay_list_;
    std::vector<TokenId> after_bs_special_;
    std::array<std::vector<TokenId>, 5> hex_special_;
    std::array<std::vector<TokenWithCp>, 5> hex_stay_list_;

    std::vector<TokenId> ws_only_;
    std::array<std::vector<TokenId>, 256> by_first_non_ws_;
    std::vector<TokenId> true_tokens_;
    std::vector<TokenId> false_tokens_;
    std::vector<TokenId> null_tokens_;
    std::vector<TokenId> number_start_tokens_;
    std::vector<TokenId> number_cont_tokens_;

    std::vector<SortedToken> sorted_tokens_;
    std::vector<std::vector<TokenId>> think_crossings_;
    std::vector<std::uint32_t> mask_valid_;
};

// Compiled JSON Schema / JSON Object intermediate representation. Immutable and shareable.
class CompiledSchema {
public:
    struct Property {
        std::string name;
        std::string json_key;  // exact JSON-encoded string literal, e.g. "\"city\""
        std::uint32_t schema_id = 0;
        bool required           = false;
    };

    enum class NodeKind : std::uint8_t {
        AnyJson,
        Object,
        Array,
        String,
        Integer,
        Number,
        LiteralSet,  // sorted canonical JSON literals (boolean, null, const, enum)
        AnyOf,
    };

    class NumberRange;

    struct Node {
        NodeKind kind = NodeKind::AnyJson;

        // Object
        std::vector<Property> properties;
        bool allow_additional              = true;
        std::uint32_t additional_schema_id = 0;
        std::uint32_t min_properties       = 0;
        std::optional<std::uint32_t> max_properties;

        // Array
        std::uint32_t item_schema_id = 0;
        std::vector<std::uint32_t> prefix_item_schema_ids;
        std::uint32_t min_items = 0;
        std::optional<std::uint32_t> max_items;

        // String
        std::uint32_t min_length = 0;
        std::optional<std::uint32_t> max_length;

        // Integer / Number
        std::optional<std::int64_t> min_int;
        std::optional<std::int64_t> max_int;
        std::shared_ptr<const NumberRange> number_range;

        // LiteralSet (sorted, deduplicated, non-empty)
        std::vector<std::string> literals;

        // AnyOf
        std::vector<std::uint32_t> branches;
    };

    [[nodiscard]] static std::shared_ptr<const CompiledSchema> from_json_object();
    [[nodiscard]] static std::shared_ptr<const CompiledSchema>
    from_json_schema(std::string_view schema_json);
    [[nodiscard]] static std::shared_ptr<const CompiledSchema>
    from_response_format(const ResponseFormat& format);

    // Validates a response_format without requiring a tokenizer (throws std::invalid_argument).
    static void validate_response_format(const ResponseFormat& format);

    [[nodiscard]] std::uint32_t root_id() const noexcept { return root_id_; }
    [[nodiscard]] const Node& node(std::uint32_t id) const noexcept { return nodes_[id]; }
    [[nodiscard]] std::size_t node_count() const noexcept { return nodes_.size(); }

private:
    std::vector<Node> nodes_;
    std::uint32_t root_id_ = 0;
};

// Per-request thinking-safe JSON / JSON-Schema pushdown matcher.
// Lightweight copyable value type so speculative draft lookahead can branch cleanly without
// heap-thrashing or mutating committed request state.
class StructuredOutputMatcher {
public:
    enum class Phase : std::uint8_t {
        BeforeOutput,          // Mistral 5: may start with [THINK] or directly with JSON
        WaitingForThinkClose,  // dormant during [THINK]...[/THINK]
        Active,                // constraining JSON output
        Finished,              // EOS committed or root terminal reached
    };

    StructuredOutputMatcher() = default;
    StructuredOutputMatcher(std::shared_ptr<const VocabIndex> vocab,
                            std::shared_ptr<const CompiledSchema> schema,
                            bool starts_in_reasoning, bool preserve_special = true,
                            bool disallow_thinking = false);

    [[nodiscard]] bool valid() const noexcept { return vocab_ != nullptr && schema_ != nullptr; }
    [[nodiscard]] Phase phase() const noexcept { return phase_; }
    [[nodiscard]] bool is_active() const noexcept {
        return phase_ == Phase::Active || phase_ == Phase::BeforeOutput;
    }
    [[nodiscard]] bool is_waiting_for_think_close() const noexcept {
        return phase_ == Phase::WaitingForThinkClose;
    }
    [[nodiscard]] bool needs_token_mask() const noexcept {
        return !is_waiting_for_think_close() ||
               !vocab_->think_crossings(think_close_pending_.size()).empty();
    }
    [[nodiscard]] bool is_accepting() const noexcept;
    [[nodiscard]] bool is_root_done() const noexcept;

    // Advance one committed token. An illegal answer or answer suffix leaves state unchanged.
    bool advance_token(TokenId token_id);

    // Non-mutating check: returns true iff `token_id` is allowed in the current state.
    [[nodiscard]] bool is_token_allowed(TokenId token_id) const;

    // Fast indexed bitmask generation (<50 us for 248K vocab). Writes `mask_out[0..mask_words)`
    // where bit (id & 31) of mask_out[id >> 5] is 1 iff `id` is allowed. Returns count of
    // allowed tokens. Also handles a token spanning the end of reasoning and the answer.
    std::size_t fill_token_mask(std::uint32_t* mask_out, std::size_t mask_words) const;

    // Reference brute-force bitmask across all vocab tokens (used for differential verification
    // in unit tests).
    std::size_t fill_token_mask_bruteforce(std::uint32_t* mask_out, std::size_t mask_words) const;

    // Deterministic structural fast-forward: when every valid continuation from the current
    // active state must begin with a unique token sequence (required key body, const, unique
    // enum/boolean/null suffix, or RootDone -> EOS), returns up to `max_tokens` forced token IDs.
    [[nodiscard]] std::vector<TokenId> compute_forced_tokens(std::size_t max_tokens = 7) const;

    // Emit target masks along the exact draft prefix that will be verified.
    // The returned count includes a sampled proposal outside the grammar.
    // It must reach rejection sampling so that the correction uses (p - q)+.
    // Truncating before that draw would instead sample an uncorrected bonus from p.
    template <typename Emit>
    [[nodiscard]] std::size_t prepare_verification(std::span<const TokenId> drafts,
                                                   std::size_t forced,
                                                   const ResolvedSamplingParameters& sampling,
                                                   std::span<std::uint32_t> mask,
                                                   Emit emit) const {
        if (!valid() || mask.size() < vocab_->mask_words()) {
            throw std::invalid_argument("prepare_verification: invalid vocab or mask size");
        }
        const bool residual = sampling.temperature > 0 && !sampling.replay_seed;
        StructuredOutputMatcher scratch = *this;
        for (std::size_t col = 0;; ++col) {
            if (col >= forced && scratch.needs_token_mask()) {
                // A verified prefix can enter a new fast-forward region. Plain
                // decode would force its first token, even if whitespace, another
                // tokenization or a second EOS is also legal in the grammar.
                const auto next = col > 0 ? scratch.compute_forced_tokens(1) : std::vector<TokenId>{};
                if (next.empty()) {
                    scratch.fill_token_mask(mask.data(), mask.size());
                } else {
                    std::fill(mask.begin(), mask.end(), 0u);
                    const auto id = next.front();
                    mask[id >> 5] = 1u << (id & 31);
                }
                emit(col, scratch);
                if (scratch.is_root_done() || scratch.phase() == Phase::Finished) return col;
                if (!next.empty() && col < drafts.size() && drafts[col] != next.front()) {
                    return col + residual;
                }
            }
            if (col == drafts.size()) return col;
            if (!scratch.advance_token(drafts[col])) {
                if (col < forced) throw std::logic_error("illegal forced schema token");
                return col + residual;
            }
        }
    }

    struct Frame {
        enum class Kind : std::uint8_t {
            RootDone,
            ExpectValue,
            ObjectStart,
            ObjectKeyChoice,
            ObjectAfterKey,
            ObjectAfterValue,
            ObjectAfterComma,
            ArrayStart,
            ArrayAfterItem,
            ArrayAfterComma,
            StringBody,
            NumberBody,
            LiteralBody,
        };

        enum class StringMode : std::uint8_t {
            Normal,
            Escape,
            UnicodeHex,
            UnicodeD,
            HighSurrogate,
            LowSurrogateBackslash,
            LowSurrogateU,
            LowSurrogateD,
            LowSurrogateRange,
        };

        enum class NumState : std::uint8_t {
            Start,
            AfterMinus,
            Zero,
            IntDigits,
            AfterDot,
            FracDigits,
            AfterExp,
            AfterExpSign,
            ExpDigits,
        };

        Kind kind                     = Kind::RootDone;
        std::uint32_t schema_id       = 0;
        std::uint32_t aux_schema_id   = 0;  // Object: active value schema
        std::uint32_t count           = 0;  // Object: emitted props; Array: emitted items; String: cp_count; Literal or key choice: byte_pos
        std::uint32_t prop_idx        = 0;  // Object: next property; Literal or key choice: lo
        std::uint32_t hi_idx          = 0;  // Literal or key choice: hi
        std::uint8_t ws_count         = 0;
        std::uint8_t sub_state        = 0;  // StringMode or NumState
        std::uint8_t hex_rem          = 0;  // remaining \uXXXX hex digits (1..4)
        std::uint8_t utf8_rem         = 0;  // remaining UTF-8 continuation bytes (0..3)
        std::uint8_t utf8_min         = 0x80;
        std::uint8_t utf8_max         = 0xBF;
        bool flag                     = false;  // RootDone: finished_prev_token; StringBody or LiteralBody: object key

        [[nodiscard]] bool operator==(const Frame&) const noexcept = default;
    };

    struct Thread {
        std::vector<Frame> stack;

        // Only the top frame can have an unfinished key or number. Keep
        // its original spelling when the schema needs to check the value.
        std::string pending_text;

        [[nodiscard]] bool operator==(const Thread&) const noexcept = default;
    };

private:
    void init_active();
    [[nodiscard]] std::optional<TokenId> next_forced_token() const;
    [[nodiscard]] bool advance_answer(std::string_view bytes);
    [[nodiscard]] bool test_token_on_threads(TokenId id, std::string_view bytes, bool is_eos) const;
    std::string_view add_literal_candidates(std::string_view remaining,
                                            std::vector<TokenId>& out) const;

    std::shared_ptr<const VocabIndex> vocab_;
    std::shared_ptr<const CompiledSchema> schema_;
    Phase phase_ = Phase::Active;
    bool preserve_special_ = true;
    std::string think_close_pending_;
    std::vector<Thread> threads_;
};

// Compact TP=2 wire encoding for one local vocab-shard bitmask (e.g. Rank 1's [V/2, V) shard).
struct CompactBitmask {
    enum class Mode : std::uint8_t {
        Unconstrained = 0,
        AllowList     = 1,  // local indices in [0, V_local)
        DenyList      = 2,  // local indices in [0, V_local)
        RawBitset     = 3,  // raw uint32_t words
    };

    Mode mode = Mode::Unconstrained;
    std::vector<std::uint32_t> data;

    static CompactBitmask encode_shard(const std::uint32_t* full_mask, std::size_t vocab_offset,
                                       std::size_t v_local);
    void decode_into(std::uint32_t* local_mask_out, std::size_t v_local) const;
};

}  // namespace chonkengine::text
