#pragma once

#include "chonkengine/types.h"

#ifdef CHONKENGINE_HAVE_BLOOD_HOST
#include "chonk_blood.h"
#endif

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace chonkengine::text {

struct SamMatch {
    std::size_t match_len   = 0;  // exact longest suffix match length (0 if no match >= min_match)
    std::size_t last_endpos = 0;  // 0-based index in the automaton's token buffer where match ends
    std::uint32_t drafted   = 0;  // number of continuation tokens written into `out`
};

// Cache-friendly, arena-allocated Online Suffix Automaton (Blumer/Ukkonen) for lossless 0-KL
// speculative drafting on arbitrary-length contexts.
//
// Memory layout (~36-50 B/token, ~10-15 MB at 256K tokens):
//   - State (24 B): inline first transition covers >85% of SAM states with zero indirection;
//     packed (len:24 | deg_tag:8), suffix link, exact most-recent endpos, extra edge list head.
//   - EdgeNode (12 B): flat arena for states with >= 2 outgoing transitions.
//   - HotSlot (12 B): open-addressed flat hash table only for high-degree states (> 8 extra edges),
//     giving O(1) lookup even on the root state across 131K+ vocabularies while preserving O(deg)
//     iteration on state cloning.
class SuffixAutomaton {
public:
    static constexpr std::size_t kDefaultMaxTokens = 262144;
    static constexpr std::size_t kDefaultMinMatch  = 2;

    explicit SuffixAutomaton(std::size_t max_tokens = kDefaultMaxTokens) noexcept;

    void reset() noexcept;
    void reserve(std::size_t expected_tokens);

    // Appends one token in amortized O(1) time and updates most-recent endpos online.
    void extend(TokenId tok);

    // Appends a contiguous span of tokens. Large spans use a single O(states) bottom-up endpos
    // sweep so building a 200K-token automaton completes in well under 50 ms even on repetitive
    // inputs.
    void extend_batch(std::span<const TokenId> tokens);

    // Exact longest-suffix query for `(tokens_ + next_anchor)` against `tokens_[0 .. size()-1]`.
    // Runs in amortized O(1) time by walking suffix links from the active `last_` state, breaking
    // ties in favor of the largest (most recent) endpos, and drafts `out.size()` tokens using
    // periodic continuation past the anchor (matching PromptLookup::propose semantics).
    [[nodiscard]] SamMatch match_anchor_and_draft(TokenId next_anchor, std::span<TokenId> out,
                                                  std::size_t min_match_len = kDefaultMinMatch);

    // General longest-suffix query for an arbitrary `recent_tail` against `tokens_[0 .. size()-1]`.
    // Prefers the most recent `last_endpos` and drafts up to `out.size()` continuation tokens from
    // `tokens_[last_endpos + 1 ..]` (capped by available tokens after `last_endpos`).
    [[nodiscard]] SamMatch match_and_draft(std::span<const TokenId> recent_tail,
                                           std::span<TokenId> out,
                                           std::size_t min_match_len = kDefaultMinMatch);

    // Flushes any deferred endpos propagation so the automaton is safe for lock-free concurrent
    // read-only queries (`match_and_draft_readonly`).
    void finalize_endpos();

    // Thread-safe read-only longest-suffix query on a finalized (immutable) automaton.
    // If `out` is non-empty, writes up to `out.size()` continuation tokens from this automaton's
    // internal token buffer; if `out` is empty, returns exact `{match_len, last_endpos, 0}` only.
    [[nodiscard]] SamMatch match_and_draft_readonly(std::span<const TokenId> recent_tail,
                                                    std::span<TokenId> out,
                                                    std::size_t min_match_len = kDefaultMinMatch) const noexcept;

    // Convenience overload returning up to `max_drafts` drafted tokens in a vector.
    [[nodiscard]] std::vector<TokenId> match_and_draft(std::span<const TokenId> recent_tail,
                                                       int max_drafts,
                                                       SamMatch* out_meta = nullptr,
                                                       std::size_t min_match_len = kDefaultMinMatch);

#ifdef CHONKENGINE_HAVE_BLOOD_HOST
    [[nodiscard]] std::size_t size() const noexcept {
        return static_cast<std::size_t>(blood_meta_.num_tokens);
    }
    [[nodiscard]] bool empty() const noexcept { return blood_meta_.num_tokens == 0; }
    [[nodiscard]] std::size_t num_states() const noexcept {
        return static_cast<std::size_t>(blood_meta_.num_states);
    }
    [[nodiscard]] std::size_t max_tokens() const noexcept { return max_tokens_; }
    [[nodiscard]] std::size_t memory_bytes() const noexcept;
    [[nodiscard]] std::span<const TokenId> tokens() const noexcept {
        return std::span<const TokenId>(blood_tokens_.data(),
                                        static_cast<std::size_t>(blood_meta_.num_tokens));
    }
#else
    [[nodiscard]] std::size_t size() const noexcept { return tokens_.size(); }
    [[nodiscard]] bool empty() const noexcept { return tokens_.empty(); }
    [[nodiscard]] std::size_t num_states() const noexcept { return states_.size(); }
    [[nodiscard]] std::size_t max_tokens() const noexcept { return max_tokens_; }
    [[nodiscard]] std::size_t memory_bytes() const noexcept;
    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return tokens_; }
#endif

private:
    static constexpr std::uint32_t kLenMask      = 0x00FFFFFFu;
    static constexpr std::uint32_t kDegShift     = 24u;
    static constexpr std::uint32_t kSmallExtraCap = 8u;
    static constexpr std::uint32_t kHotTag       = 0xFFu;
    static constexpr int kMaxOnlinePropagate     = 128;
    static constexpr std::size_t kBulkThreshold  = 64;

    struct State {
        std::uint32_t len_and_deg = 0;
        std::int32_t link         = -1;
        std::int32_t last_endpos  = -1;
        TokenId first_tok         = 0;
        std::int32_t first_to     = -1;
        std::int32_t extra_head   = -1;
    };
    static_assert(sizeof(State) == 24);

    struct EdgeNode {
        TokenId tok       = 0;
        std::int32_t to   = -1;
        std::int32_t next = -1;
    };
    static_assert(sizeof(EdgeNode) == 12);

    struct HotSlot {
        std::int32_t state = -1;
        TokenId tok        = 0;
        std::int32_t to    = -1;
    };
    static_assert(sizeof(HotSlot) == 12);

    static constexpr std::int32_t state_len(const State& s) noexcept {
        return static_cast<std::int32_t>(s.len_and_deg & kLenMask);
    }
    static constexpr std::uint32_t state_deg(const State& s) noexcept {
        return s.len_and_deg >> kDegShift;
    }
    static constexpr void set_state_deg(State& s, std::uint32_t deg) noexcept {
        s.len_and_deg = (s.len_and_deg & kLenMask) | (deg << kDegShift);
    }

    void init_root() noexcept;
    void extend_one(TokenId tok, bool propagate_online);
    std::int32_t clone_state(std::int32_t q, std::int32_t new_len);

    [[nodiscard]] std::int32_t get_trans(std::int32_t state, TokenId tok) const noexcept;
    void add_new_trans(std::int32_t state, TokenId tok, std::int32_t to);
    bool replace_trans_if(std::int32_t state, TokenId tok, std::int32_t expected_to,
                          std::int32_t new_to) noexcept;

    [[nodiscard]] std::int32_t hot_find(std::int32_t state, TokenId tok) const noexcept;
    bool hot_replace_if(std::int32_t state, TokenId tok, std::int32_t expected_to,
                        std::int32_t new_to) noexcept;
    void hot_insert_new(std::int32_t state, TokenId tok, std::int32_t to);
    void hot_grow(std::size_t min_capacity);

    void ensure_endpos_valid(std::int32_t state);
    void propagate_all_endpos();

    std::size_t max_tokens_     = kDefaultMaxTokens;
#ifdef CHONKENGINE_HAVE_BLOOD_HOST
    static constexpr std::size_t kBloodRootVocab   = 262144;
    static constexpr std::size_t kBloodRootTouched = 65536;

    void blood_ensure_initialized(std::size_t expected_tokens);
    void blood_rehash_hot(std::size_t new_cap);
    [[nodiscard]] std::int32_t blood_get_trans(std::int32_t state, TokenId tok) const noexcept;
    void blood_ensure_endpos_valid(std::int32_t state);
    void blood_propagate_all_endpos();

    chonk_host_SamMeta blood_meta_{};
    std::vector<TokenId> blood_tokens_;
    std::vector<chonk_host_SamState> blood_states_;
    std::vector<chonk_host_SamEdge> blood_edges_;
    std::vector<std::int32_t> blood_root_trans_;
    std::vector<std::int32_t> blood_root_touched_;
    std::vector<std::uint64_t> blood_hot_keys_;
    std::vector<std::int32_t> blood_hot_vals_;
    std::vector<std::uint32_t> blood_hot_touched_;
#else
    std::int32_t last_          = 0;
    std::int32_t dirty_max_len_ = 0;  // states with len > dirty_max_len_ have exact last_endpos
    std::size_t hot_size_       = 0;
    unsigned hot_shift_         = 64;

    std::vector<TokenId> tokens_;
    std::vector<State> states_;
    std::vector<EdgeNode> edges_;
    std::vector<HotSlot> hot_table_;
#endif
};

}  // namespace chonkengine::text
