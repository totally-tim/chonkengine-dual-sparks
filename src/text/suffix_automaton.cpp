#include "text/suffix_automaton.h"

#ifdef CHONKENGINE_HAVE_BLOOD_HOST
#include "chonk_blood_runtime.h"
#endif

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace chonkengine::text {

#ifdef CHONKENGINE_HAVE_BLOOD_HOST

namespace {

inline std::int32_t blood_state_len(const chonk_host_SamState& s) noexcept {
    return static_cast<std::int32_t>(s.len_and_deg & 0x00FFFFFFu);
}

inline std::uint32_t blood_state_deg(const chonk_host_SamState& s) noexcept {
    return s.len_and_deg >> 24u;
}

inline std::uint64_t blood_pack_hot_key(std::int32_t state, TokenId tok) noexcept {
    return ((static_cast<std::uint64_t>(state) + 1ull) << 32) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(tok));
}

inline std::size_t blood_hash_hot_key(std::uint64_t key, std::uint32_t shift) noexcept {
    return static_cast<std::size_t>((key * 0x9e3779b97f4a7c15ull) >> shift);
}

struct BloodSamScratch {
    std::vector<std::uint32_t> counts;
    std::vector<std::int32_t> order;
};

inline BloodSamScratch& blood_sam_scratch() noexcept {
    thread_local BloodSamScratch scratch;
    return scratch;
}

}  // namespace

SuffixAutomaton::SuffixAutomaton(std::size_t max_tokens) noexcept
    : max_tokens_(max_tokens > 0 ? max_tokens : kDefaultMaxTokens) {
    init_root();
}

void SuffixAutomaton::init_root() noexcept {
    if (blood_meta_.root_initialized != 0 && !blood_states_.empty() &&
        !blood_root_trans_.empty() && !blood_hot_keys_.empty() &&
        chonkengine::blood_host::ensure_thread_registered()) {
        chonk_blood_sam_reset(&blood_meta_,
                              blood_states_.data(), blood_states_.size(),
                              blood_root_trans_.data(), blood_root_trans_.size(),
                              blood_root_touched_.data(), blood_root_touched_.size(),
                              blood_hot_keys_.data(), blood_hot_keys_.size(),
                              blood_hot_touched_.data(), blood_hot_touched_.size());
        if (chonk_host_last_trap_code() == 0) {
            return;
        }
    }
    std::memset(&blood_meta_, 0, sizeof(blood_meta_));
    blood_meta_.num_states = 1;
    blood_meta_.hot_shift  = 64;
}

void SuffixAutomaton::reset() noexcept { init_root(); }

void SuffixAutomaton::blood_ensure_initialized(std::size_t expected_tokens) {
    if (blood_meta_.root_initialized != 0) return;
    const std::size_t cap =
        std::max<std::size_t>(std::min(expected_tokens, max_tokens_ + 32768), 256);
    if (blood_tokens_.size() < cap) blood_tokens_.resize(cap);
    const std::size_t st_cap = cap + (cap >> 2) + 256;
    if (blood_states_.size() < st_cap) blood_states_.resize(st_cap);
    const std::size_t ed_cap = std::max<std::size_t>((cap >> 2) + 256, 4096);
    if (blood_edges_.size() < ed_cap) blood_edges_.resize(ed_cap);
    if (blood_root_trans_.size() < kBloodRootVocab) {
        blood_root_trans_.assign(kBloodRootVocab, -1);
    }
    if (blood_root_touched_.size() < kBloodRootTouched) {
        blood_root_touched_.assign(kBloodRootTouched, 0);
    }
    const std::size_t hcap =
        std::max<std::size_t>(4096, std::bit_ceil(std::min<std::size_t>(cap / 4 + 1, 65536)));
    if (blood_hot_keys_.size() < hcap) {
        blood_hot_keys_.assign(hcap, 0);
        blood_hot_vals_.assign(hcap, -1);
        blood_hot_touched_.assign(hcap / 2, 0);
    }
    std::memset(&blood_meta_, 0, sizeof(blood_meta_));
    if (!chonkengine::blood_host::ensure_thread_registered()) {
        throw std::runtime_error("chonk_host_thread_enter failed");
    }
    chonk_blood_sam_reset(&blood_meta_,
                          blood_states_.data(), blood_states_.size(),
                          blood_root_trans_.data(), blood_root_trans_.size(),
                          blood_root_touched_.data(), blood_root_touched_.size(),
                          blood_hot_keys_.data(), blood_hot_keys_.size(),
                          blood_hot_touched_.data(), blood_hot_touched_.size());
    if (chonk_host_last_trap_code() != 0) {
        throw std::runtime_error("chonk_blood_sam_reset trapped");
    }
}

void SuffixAutomaton::blood_rehash_hot(std::size_t min_cap) {
    const std::size_t new_cap =
        std::max<std::size_t>(4096, std::bit_ceil(std::max<std::size_t>(min_cap, 1)));
    const std::uint32_t new_shift = static_cast<std::uint32_t>(64 - std::countr_zero(new_cap));
    const std::size_t mask        = new_cap - 1;

    std::vector<std::uint64_t> next_keys(new_cap, 0);
    std::vector<std::int32_t> next_vals(new_cap, -1);
    std::vector<std::uint32_t> next_touched(new_cap / 2, 0);

    std::uint64_t count = 0;
    for (std::size_t i = 0; i < blood_meta_.hot_cap; ++i) {
        const std::uint64_t k = blood_hot_keys_[i];
        if (k == 0) continue;
        std::size_t idx = blood_hash_hot_key(k, new_shift) & mask;
        while (next_keys[idx] != 0) {
            idx = (idx + 1) & mask;
        }
        next_keys[idx] = k;
        next_vals[idx] = blood_hot_vals_[i];
        if (count < next_touched.size()) {
            next_touched[static_cast<std::size_t>(count)] = static_cast<std::uint32_t>(idx);
        }
        ++count;
    }

    blood_hot_keys_.swap(next_keys);
    blood_hot_vals_.swap(next_vals);
    blood_hot_touched_.swap(next_touched);
    blood_meta_.hot_cap   = new_cap;
    blood_meta_.hot_shift = new_shift;
    blood_meta_.hot_size  = count;
}

void SuffixAutomaton::reserve(std::size_t expected_tokens) {
    const std::size_t cap = std::min(expected_tokens, max_tokens_ + 32768);
    if (blood_meta_.root_initialized == 0) {
        blood_ensure_initialized(cap);
        return;
    }
    if (blood_tokens_.size() < cap) blood_tokens_.resize(cap);
    const std::size_t st_need = cap + (cap >> 2) + 256;
    if (blood_states_.size() < st_need) blood_states_.resize(st_need);
    const std::size_t ed_need = std::max<std::size_t>((cap >> 2) + 256, 4096);
    if (blood_edges_.size() < ed_need) blood_edges_.resize(ed_need);
}

std::size_t SuffixAutomaton::memory_bytes() const noexcept {
    return blood_tokens_.capacity() * sizeof(TokenId) +
           blood_states_.capacity() * sizeof(chonk_host_SamState) +
           blood_edges_.capacity() * sizeof(chonk_host_SamEdge) +
           blood_root_trans_.capacity() * sizeof(std::int32_t) +
           blood_root_touched_.capacity() * sizeof(std::int32_t) +
           blood_hot_keys_.capacity() * sizeof(std::uint64_t) +
           blood_hot_vals_.capacity() * sizeof(std::int32_t) +
           blood_hot_touched_.capacity() * sizeof(std::uint32_t);
}

void SuffixAutomaton::extend(TokenId tok) {
    const TokenId arr[1] = {tok};
    extend_batch(std::span<const TokenId>(arr, 1));
}

void SuffixAutomaton::extend_batch(std::span<const TokenId> tokens) {
    if (tokens.empty()) return;
    const std::size_t final_tokens = static_cast<std::size_t>(blood_meta_.num_tokens) + tokens.size();
    blood_ensure_initialized(final_tokens);
    if (!chonkengine::blood_host::ensure_thread_registered()) {
        throw std::runtime_error("chonk_host_thread_enter failed");
    }

    if (blood_tokens_.size() < final_tokens) {
        const std::size_t slack = std::max<std::size_t>(4096, blood_tokens_.size() / 4);
        blood_tokens_.resize(std::max(final_tokens, blood_tokens_.size() + slack));
    }

    auto& scratch   = blood_sam_scratch();
    std::size_t off = 0;
    while (off < tokens.size()) {
        const std::size_t rem = tokens.size() - off;
        const std::size_t need_counts =
            static_cast<std::size_t>(blood_meta_.num_tokens) + rem + 2;
        if (scratch.counts.size() < need_counts) scratch.counts.resize(need_counts);
        if (scratch.order.size() < blood_states_.size()) {
            scratch.order.resize(blood_states_.size());
        }

        std::uint64_t need_edges = 0;
        std::uint64_t need_hot   = 0;
        const std::uint64_t consumed = chonk_blood_sam_extend_batch(
            &blood_meta_,
            tokens.data() + off, rem,
            blood_tokens_.data(), blood_tokens_.size(),
            blood_states_.data(), blood_states_.size(),
            blood_edges_.data(), blood_edges_.size(),
            blood_root_trans_.data(), blood_root_trans_.size(),
            blood_root_touched_.data(), blood_root_touched_.size(),
            blood_hot_keys_.data(), blood_hot_keys_.size(),
            blood_hot_vals_.data(), blood_hot_vals_.size(),
            blood_hot_touched_.data(), blood_hot_touched_.size(),
            scratch.counts.data(), scratch.counts.size(),
            scratch.order.data(), scratch.order.size(),
            &need_edges, &need_hot);

        if (chonk_host_last_trap_code() != 0) {
            throw std::runtime_error(std::string("chonk_blood_sam_extend_batch trapped: ") +
                                     (chonk_host_last_trap_msg() ? chonk_host_last_trap_msg() : ""));
        }

        off += static_cast<std::size_t>(consumed);
        if (off >= tokens.size()) break;

        // Blood stopped transactionally BEFORE mutating state for token `off`.
        // Grow whichever buffer lacked exact headroom and resume seamlessly.
        bool grew = false;
        if (blood_meta_.num_tokens + 1 > blood_tokens_.size()) {
            blood_tokens_.resize(std::max(final_tokens, blood_tokens_.size() + 4096));
            grew = true;
        }
        if (blood_meta_.num_states + 2 > blood_states_.size()) {
            const std::size_t add = std::max<std::size_t>(4096, blood_states_.size() / 4);
            blood_states_.resize(blood_states_.size() + add);
            grew = true;
        }
        if (need_edges > blood_edges_.size()) {
            const std::size_t target = std::max(
                static_cast<std::size_t>(need_edges) + 4096,
                blood_edges_.size() * 2);
            blood_edges_.resize(target);
            grew = true;
        }
        if (need_hot * 2 >= blood_meta_.hot_cap) {
            const std::size_t target = std::max(
                static_cast<std::size_t>(blood_meta_.hot_cap) * 2,
                (static_cast<std::size_t>(need_hot) + 1) * 2);
            blood_rehash_hot(target);
            grew = true;
        }
        if (consumed == 0 && !grew) {
            throw std::runtime_error("chonk_blood_sam_extend_batch made no progress");
        }
    }
    if (tokens.size() >= kBulkThreshold && blood_meta_.dirty_max_len > 0) {
        blood_propagate_all_endpos();
    }
}

// Inline C++ transition lookup directly over Blood's cache-aligned arrays (ZERO FFI _setjmp overhead!).
std::int32_t SuffixAutomaton::blood_get_trans(std::int32_t state, TokenId tok) const noexcept {
    if (state == 0) {
        if (tok >= 0 && static_cast<std::size_t>(tok) < blood_root_trans_.size()) {
            return blood_root_trans_[static_cast<std::size_t>(tok)];
        }
    } else {
        const chonk_host_SamState& st = blood_states_[static_cast<std::size_t>(state)];
        if (st.t0_to < 0) return -1;
        if (st.t0_tok == tok) return st.t0_to;
        if (st.t1_to < 0) return -1;
        if (st.t1_tok == tok) return st.t1_to;
        const std::uint32_t deg = blood_state_deg(st);
        if (deg == 0) return -1;
        if (deg != 0xFFu) {
            for (std::int32_t idx = st.extra_head; idx >= 0;) {
                const chonk_host_SamEdge& e = blood_edges_[static_cast<std::size_t>(idx)];
                if (e.tok == tok) return e.to;
                idx = e.next;
            }
            return -1;
        }
    }
    if (blood_meta_.hot_cap == 0) return -1;
    const std::size_t mask  = static_cast<std::size_t>(blood_meta_.hot_cap - 1);
    const std::uint64_t key = blood_pack_hot_key(state, tok);
    std::size_t idx         = blood_hash_hot_key(key, blood_meta_.hot_shift) & mask;
    while (true) {
        const std::uint64_t k = blood_hot_keys_[idx];
        if (k == 0) return -1;
        if (k == key) return blood_hot_vals_[idx];
        idx = (idx + 1) & mask;
    }
}

void SuffixAutomaton::blood_ensure_endpos_valid(std::int32_t state) {
    if (blood_meta_.dirty_max_len <= 0 || state <= 0) return;
    if (blood_state_len(blood_states_[static_cast<std::size_t>(state)]) <= blood_meta_.dirty_max_len) {
        blood_propagate_all_endpos();
    }
}

void SuffixAutomaton::blood_propagate_all_endpos() {
    if (blood_meta_.dirty_max_len <= 0 || blood_meta_.num_states <= 1) {
        blood_meta_.dirty_max_len = 0;
        return;
    }
    const std::size_t n_states = static_cast<std::size_t>(blood_meta_.num_states);
    const std::size_t max_len  = static_cast<std::size_t>(blood_meta_.num_tokens);
    auto& scratch              = blood_sam_scratch();
    if (scratch.counts.size() < max_len + 1) scratch.counts.resize(max_len + 1);
    if (scratch.order.size() < n_states) scratch.order.resize(n_states);
    std::fill_n(scratch.counts.data(), max_len + 1, 0u);
    for (std::size_t s = 1; s < n_states; ++s) {
        ++scratch.counts[static_cast<std::size_t>(blood_state_len(blood_states_[s]))];
    }
    for (std::size_t l = 1; l <= max_len; ++l) {
        scratch.counts[l] += scratch.counts[l - 1];
    }
    for (std::size_t s = 1; s < n_states; ++s) {
        const auto l                 = static_cast<std::size_t>(blood_state_len(blood_states_[s]));
        scratch.order[--scratch.counts[l]] = static_cast<std::int32_t>(s);
    }
    for (std::size_t i = n_states - 1; i > 0; --i) {
        const std::int32_t u = scratch.order[i - 1];
        const std::int32_t p = blood_states_[static_cast<std::size_t>(u)].link;
        if (p > 0) {
            const std::int32_t ep = blood_states_[static_cast<std::size_t>(u)].last_endpos;
            auto& pst             = blood_states_[static_cast<std::size_t>(p)];
            if (ep > pst.last_endpos) pst.last_endpos = ep;
        }
    }
    blood_meta_.dirty_max_len = 0;
}

SamMatch SuffixAutomaton::match_anchor_and_draft(TokenId next_anchor, std::span<TokenId> out,
                                                 std::size_t min_match_len) {
    if (blood_meta_.num_tokens == 0 || out.empty()) return {};

    std::int32_t p = blood_meta_.last_state;
    std::int32_t v = -1;
    while (p >= 0) {
        v = blood_get_trans(p, next_anchor);
        if (v >= 0) break;
        p = blood_states_[static_cast<std::size_t>(p)].link;
    }
    if (p < 0 || v < 0) return {};

    const std::size_t match_len =
        static_cast<std::size_t>(blood_state_len(blood_states_[static_cast<std::size_t>(p)])) + 1;
    if (match_len < min_match_len) return {};

    blood_ensure_endpos_valid(v);
    const std::size_t endpos =
        static_cast<std::size_t>(blood_states_[static_cast<std::size_t>(v)].last_endpos);
    const std::size_t indexed_len = static_cast<std::size_t>(blood_meta_.num_tokens);
    const std::size_t period      = indexed_len - endpos;

    for (std::size_t j = 0; j < out.size(); ++j) {
        const std::size_t source = endpos + 1 + j;
        if (source < indexed_len) {
            out[j] = blood_tokens_[source];
        } else if (source == indexed_len) {
            out[j] = next_anchor;
        } else {
            out[j] = out[j - period];
        }
    }
    return SamMatch{
        .match_len   = match_len,
        .last_endpos = endpos,
        .drafted     = static_cast<std::uint32_t>(out.size()),
    };
}

SamMatch SuffixAutomaton::match_and_draft(std::span<const TokenId> recent_tail,
                                          std::span<TokenId> out, std::size_t min_match_len) {
    if (blood_meta_.num_tokens == 0 || recent_tail.empty() || out.empty()) return {};

    std::int32_t state  = 0;
    std::size_t cur_len = 0;
    for (TokenId tok : recent_tail) {
        while (state > 0 && blood_get_trans(state, tok) < 0) {
            state   = blood_states_[static_cast<std::size_t>(state)].link;
            cur_len = static_cast<std::size_t>(
                blood_state_len(blood_states_[static_cast<std::size_t>(state)]));
        }
        const std::int32_t next = blood_get_trans(state, tok);
        if (next >= 0) {
            state = next;
            ++cur_len;
        } else {
            state   = 0;
            cur_len = 0;
        }
    }

    if (cur_len < min_match_len || state <= 0) return {};

    blood_ensure_endpos_valid(state);
    const std::size_t endpos =
        static_cast<std::size_t>(blood_states_[static_cast<std::size_t>(state)].last_endpos);
    const std::size_t indexed_len = static_cast<std::size_t>(blood_meta_.num_tokens);
    if (endpos + 1 >= indexed_len) {
        return SamMatch{
            .match_len   = cur_len,
            .last_endpos = endpos,
            .drafted     = 0,
        };
    }

    const std::size_t avail = std::min(out.size(), indexed_len - (endpos + 1));
    for (std::size_t j = 0; j < avail; ++j) {
        out[j] = blood_tokens_[endpos + 1 + j];
    }
    return SamMatch{
        .match_len   = cur_len,
        .last_endpos = endpos,
        .drafted     = static_cast<std::uint32_t>(avail),
    };
}

void SuffixAutomaton::finalize_endpos() {
    if (blood_meta_.dirty_max_len > 0) {
        blood_propagate_all_endpos();
    }
}

SamMatch SuffixAutomaton::match_and_draft_readonly(std::span<const TokenId> recent_tail,
                                                   std::span<TokenId> out,
                                                   std::size_t min_match_len) const noexcept {
    if (blood_meta_.num_tokens == 0 || recent_tail.empty()) return {};

    std::int32_t state  = 0;
    std::size_t cur_len = 0;
    for (TokenId tok : recent_tail) {
        while (state > 0 && blood_get_trans(state, tok) < 0) {
            state   = blood_states_[static_cast<std::size_t>(state)].link;
            cur_len = static_cast<std::size_t>(
                blood_state_len(blood_states_[static_cast<std::size_t>(state)]));
        }
        const std::int32_t next = blood_get_trans(state, tok);
        if (next >= 0) {
            state = next;
            ++cur_len;
        } else {
            state   = 0;
            cur_len = 0;
        }
    }

    if (cur_len < min_match_len || state <= 0) return {};

    const std::size_t endpos =
        static_cast<std::size_t>(blood_states_[static_cast<std::size_t>(state)].last_endpos);
    const std::size_t indexed_len = static_cast<std::size_t>(blood_meta_.num_tokens);
    if (out.empty() || endpos + 1 >= indexed_len) {
        return SamMatch{
            .match_len   = cur_len,
            .last_endpos = endpos,
            .drafted     = 0,
        };
    }

    const std::size_t avail = std::min(out.size(), indexed_len - (endpos + 1));
    for (std::size_t j = 0; j < avail; ++j) {
        out[j] = blood_tokens_[endpos + 1 + j];
    }
    return SamMatch{
        .match_len   = cur_len,
        .last_endpos = endpos,
        .drafted     = static_cast<std::uint32_t>(avail),
    };
}

std::vector<TokenId> SuffixAutomaton::match_and_draft(std::span<const TokenId> recent_tail,
                                                      int max_drafts, SamMatch* out_meta,
                                                      std::size_t min_match_len) {
    if (max_drafts <= 0) {
        if (out_meta) *out_meta = {};
        return {};
    }
    std::vector<TokenId> drafts(static_cast<std::size_t>(max_drafts));
    const SamMatch m = match_and_draft(recent_tail, drafts, min_match_len);
    drafts.resize(m.drafted);
    if (out_meta) *out_meta = m;
    return drafts;
}

#else  // !CHONKENGINE_HAVE_BLOOD_HOST

namespace {

inline std::size_t hash_edge_slot(std::int32_t state, TokenId tok, unsigned shift) noexcept {
    const std::uint64_t key =
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(state)) << 32) |
        static_cast<std::uint32_t>(tok);
    return static_cast<std::size_t>((key * 0x9e3779b97f4a7c15ULL) >> shift);
}

}  // namespace

SuffixAutomaton::SuffixAutomaton(std::size_t max_tokens) noexcept
    : max_tokens_(max_tokens > 0 ? max_tokens : kDefaultMaxTokens) {
    init_root();
}

void SuffixAutomaton::init_root() noexcept {
    tokens_.clear();
    states_.clear();
    edges_.clear();
    hot_table_.clear();
    hot_size_      = 0;
    hot_shift_     = 64;
    last_          = 0;
    dirty_max_len_ = 0;
    // Root (state 0) is never cloned and accumulates up to |vocab| outgoing edges; start it in
    // hot mode so its transitions go straight into hot_table_ without occupying edges_.
    State root{};
    set_state_deg(root, kHotTag);
    states_.push_back(root);
}

void SuffixAutomaton::reset() noexcept { init_root(); }

void SuffixAutomaton::reserve(std::size_t expected_tokens) {
    const std::size_t cap = std::min(expected_tokens, max_tokens_ + 32768);
    auto grow = [](auto& vec, std::size_t need) {
        if (need > vec.capacity()) {
            const std::size_t slack = std::max<std::size_t>(4096, vec.capacity() / 4);
            vec.reserve(std::max(need, vec.capacity() + slack));
        }
    };
    grow(tokens_, cap);
    grow(states_, cap + (cap >> 2) + 64);
    grow(edges_, (cap >> 2) + 64);
    if (hot_table_.empty() && cap >= 2048) {
        // Pre-size hot_table_ once to avoid repeated rehashes during large prompt ingestion.
        const std::size_t est_hot = std::min<std::size_t>(cap, 131072);
        hot_grow(est_hot);
    }
}

std::size_t SuffixAutomaton::memory_bytes() const noexcept {
    return tokens_.capacity() * sizeof(TokenId) + states_.capacity() * sizeof(State) +
           edges_.capacity() * sizeof(EdgeNode) + hot_table_.capacity() * sizeof(HotSlot);
}

std::int32_t SuffixAutomaton::hot_find(std::int32_t state, TokenId tok) const noexcept {
    const std::size_t cap = hot_table_.size();
    if (cap == 0) return -1;
    const std::size_t mask = cap - 1;
    std::size_t idx        = hash_edge_slot(state, tok, hot_shift_);
    while (true) {
        const HotSlot& slot = hot_table_[idx];
        if (slot.state < 0) return -1;
        if (slot.state == state && slot.tok == tok) return slot.to;
        idx = (idx + 1) & mask;
    }
}

bool SuffixAutomaton::hot_replace_if(std::int32_t state, TokenId tok, std::int32_t expected_to,
                                     std::int32_t new_to) noexcept {
    const std::size_t cap = hot_table_.size();
    if (cap == 0) return false;
    const std::size_t mask = cap - 1;
    std::size_t idx        = hash_edge_slot(state, tok, hot_shift_);
    while (true) {
        HotSlot& slot = hot_table_[idx];
        if (slot.state < 0) return false;
        if (slot.state == state && slot.tok == tok) {
            if (slot.to != expected_to) return false;
            slot.to = new_to;
            return true;
        }
        idx = (idx + 1) & mask;
    }
}

void SuffixAutomaton::hot_grow(std::size_t min_capacity) {
    const std::size_t new_cap =
        std::max<std::size_t>(1024, std::bit_ceil(std::max<std::size_t>(min_capacity, 1)));
    const unsigned new_shift = static_cast<unsigned>(64 - std::countr_zero(new_cap));
    std::vector<HotSlot> next(new_cap);
    const std::size_t mask = new_cap - 1;
    for (const HotSlot& slot : hot_table_) {
        if (slot.state < 0) continue;
        std::size_t idx = hash_edge_slot(slot.state, slot.tok, new_shift);
        while (next[idx].state >= 0) {
            idx = (idx + 1) & mask;
        }
        next[idx] = slot;
    }
    hot_table_.swap(next);
    hot_shift_ = new_shift;
}

void SuffixAutomaton::hot_insert_new(std::int32_t state, TokenId tok, std::int32_t to) {
    if (hot_table_.empty() || (hot_size_ + 1) * 10 >= hot_table_.size() * 6) {
        hot_grow(hot_table_.empty() ? 1024 : hot_table_.size() * 2);
    }
    const std::size_t mask = hot_table_.size() - 1;
    std::size_t idx        = hash_edge_slot(state, tok, hot_shift_);
    while (hot_table_[idx].state >= 0) {
        idx = (idx + 1) & mask;
    }
    hot_table_[idx] = HotSlot{state, tok, to};
    ++hot_size_;
}

std::int32_t SuffixAutomaton::get_trans(std::int32_t state, TokenId tok) const noexcept {
    const State& st = states_[static_cast<std::size_t>(state)];
    if (st.first_to < 0) return -1;
    if (st.first_tok == tok) return st.first_to;
    const std::uint32_t deg = state_deg(st);
    if (deg == 0) return -1;
    if (deg == kHotTag) return hot_find(state, tok);
    for (std::int32_t idx = st.extra_head; idx >= 0;
         idx              = edges_[static_cast<std::size_t>(idx)].next) {
        const EdgeNode& e = edges_[static_cast<std::size_t>(idx)];
        if (e.tok == tok) return e.to;
    }
    return -1;
}

void SuffixAutomaton::add_new_trans(std::int32_t state, TokenId tok, std::int32_t to) {
    State& st = states_[static_cast<std::size_t>(state)];
    if (st.first_to < 0) {
        st.first_tok = tok;
        st.first_to  = to;
        return;
    }
    const std::uint32_t deg = state_deg(st);
    if (deg == kHotTag) {
        // Root (state 0) is never cloned, so skip edges_ to save ~1+ MB on large vocabularies.
        if (state != 0) {
            const auto new_idx = static_cast<std::int32_t>(edges_.size());
            edges_.push_back(EdgeNode{tok, to, st.extra_head});
            st.extra_head = new_idx;
        }
        hot_insert_new(state, tok, to);
        return;
    }
    const auto new_idx = static_cast<std::int32_t>(edges_.size());
    edges_.push_back(EdgeNode{tok, to, st.extra_head});
    st.extra_head = new_idx;
    if (deg + 1 > kSmallExtraCap) {
        set_state_deg(st, kHotTag);
        for (std::int32_t idx = st.extra_head; idx >= 0;
             idx              = edges_[static_cast<std::size_t>(idx)].next) {
            const EdgeNode& e = edges_[static_cast<std::size_t>(idx)];
            hot_insert_new(state, e.tok, e.to);
        }
    } else {
        set_state_deg(st, deg + 1);
    }
}

bool SuffixAutomaton::replace_trans_if(std::int32_t state, TokenId tok, std::int32_t expected_to,
                                       std::int32_t new_to) noexcept {
    State& st = states_[static_cast<std::size_t>(state)];
    if (st.first_to < 0) return false;
    if (st.first_tok == tok) {
        if (st.first_to != expected_to) return false;
        st.first_to = new_to;
        return true;
    }
    const std::uint32_t deg = state_deg(st);
    if (deg == 0) return false;
    if (deg == kHotTag) return hot_replace_if(state, tok, expected_to, new_to);
    for (std::int32_t idx = st.extra_head; idx >= 0;
         idx              = edges_[static_cast<std::size_t>(idx)].next) {
        EdgeNode& e = edges_[static_cast<std::size_t>(idx)];
        if (e.tok == tok) {
            if (e.to != expected_to) return false;
            e.to = new_to;
            return true;
        }
    }
    return false;
}

std::int32_t SuffixAutomaton::clone_state(std::int32_t q, std::int32_t new_len) {
    const auto clone_id = static_cast<std::int32_t>(states_.size());
    states_.push_back(State{});
    const State q_copy        = states_[static_cast<std::size_t>(q)];
    const std::uint32_t q_deg = state_deg(q_copy);
    const bool q_hot          = (q_deg == kHotTag);

    State& cl      = states_[static_cast<std::size_t>(clone_id)];
    cl.len_and_deg = (static_cast<std::uint32_t>(new_len) & kLenMask) | (q_deg << kDegShift);
    cl.link        = q_copy.link;
    cl.last_endpos = q_copy.last_endpos;
    cl.first_tok   = q_copy.first_tok;
    cl.first_to    = q_copy.first_to;
    cl.extra_head  = -1;

    std::int32_t src_idx = q_copy.extra_head;
    while (src_idx >= 0) {
        const TokenId etok       = edges_[static_cast<std::size_t>(src_idx)].tok;
        const std::int32_t enext = edges_[static_cast<std::size_t>(src_idx)].next;
        const std::int32_t eto   = q_hot ? hot_find(q, etok)
                                         : edges_[static_cast<std::size_t>(src_idx)].to;
        const auto new_idx       = static_cast<std::int32_t>(edges_.size());
        edges_.push_back(EdgeNode{etok, eto, cl.extra_head});
        cl.extra_head = new_idx;
        if (q_hot) {
            hot_insert_new(clone_id, etok, eto);
        }
        src_idx = enext;
    }
    return clone_id;
}

void SuffixAutomaton::extend_one(TokenId tok, bool propagate_online) {
    const auto pos = static_cast<std::int32_t>(tokens_.size());
    tokens_.push_back(tok);

    const std::int32_t cur_len = state_len(states_[static_cast<std::size_t>(last_)]) + 1;
    const auto cur             = static_cast<std::int32_t>(states_.size());
    State cur_st{};
    cur_st.len_and_deg = static_cast<std::uint32_t>(cur_len) & kLenMask;
    cur_st.last_endpos = pos;
    states_.push_back(cur_st);

    std::int32_t p = last_;
    std::int32_t q = -1;
    while (p >= 0) {
        q = get_trans(p, tok);
        if (q >= 0) break;
        add_new_trans(p, tok, cur);
        p = states_[static_cast<std::size_t>(p)].link;
    }

    if (p < 0) {
        states_[static_cast<std::size_t>(cur)].link = 0;
    } else {
        const std::int32_t p_len = state_len(states_[static_cast<std::size_t>(p)]);
        if (p_len + 1 == state_len(states_[static_cast<std::size_t>(q)])) {
            states_[static_cast<std::size_t>(cur)].link = q;
        } else {
            const std::int32_t clone = clone_state(q, p_len + 1);
            while (p >= 0 && replace_trans_if(p, tok, q, clone)) {
                p = states_[static_cast<std::size_t>(p)].link;
            }
            states_[static_cast<std::size_t>(q)].link   = clone;
            states_[static_cast<std::size_t>(cur)].link = clone;
        }
    }
    last_ = cur;

    if (propagate_online) {
        std::int32_t u = states_[static_cast<std::size_t>(cur)].link;
        int hops       = 0;
        while (u > 0) {
            const std::int32_t u_len = state_len(states_[static_cast<std::size_t>(u)]);
            if (u_len <= dirty_max_len_) break;
            if (hops >= kMaxOnlinePropagate) {
                dirty_max_len_ = u_len;
                break;
            }
            states_[static_cast<std::size_t>(u)].last_endpos = pos;
            u = states_[static_cast<std::size_t>(u)].link;
            ++hops;
        }
    } else {
        const std::int32_t link_u = states_[static_cast<std::size_t>(cur)].link;
        if (link_u > 0) {
            dirty_max_len_ = std::max(dirty_max_len_,
                                      state_len(states_[static_cast<std::size_t>(link_u)]));
        }
    }
}

void SuffixAutomaton::extend(TokenId tok) { extend_one(tok, /*propagate_online=*/true); }

void SuffixAutomaton::extend_batch(std::span<const TokenId> tokens) {
    if (tokens.empty()) return;
    const bool bulk = tokens.size() >= kBulkThreshold;
    if (bulk) {
        reserve(tokens_.size() + tokens.size());
    }
    for (TokenId tok : tokens) {
        extend_one(tok, /*propagate_online=*/!bulk);
    }
    if (bulk && dirty_max_len_ > 0) {
        propagate_all_endpos();
    }
}

void SuffixAutomaton::ensure_endpos_valid(std::int32_t state) {
    if (dirty_max_len_ <= 0 || state <= 0) return;
    if (state_len(states_[static_cast<std::size_t>(state)]) <= dirty_max_len_) {
        propagate_all_endpos();
    }
}

void SuffixAutomaton::propagate_all_endpos() {
    if (dirty_max_len_ <= 0 || states_.size() <= 1) {
        dirty_max_len_ = 0;
        return;
    }
    const std::size_t n_states = states_.size();
    const std::size_t max_len  = tokens_.size();
    std::vector<std::uint32_t> counts(max_len + 1, 0);
    for (std::size_t s = 1; s < n_states; ++s) {
        ++counts[static_cast<std::size_t>(state_len(states_[s]))];
    }
    for (std::size_t l = 1; l <= max_len; ++l) {
        counts[l] += counts[l - 1];
    }
    std::vector<std::int32_t> order(n_states - 1);
    for (std::size_t s = 1; s < n_states; ++s) {
        const auto l       = static_cast<std::size_t>(state_len(states_[s]));
        order[--counts[l]] = static_cast<std::int32_t>(s);
    }
    for (std::size_t i = order.size(); i > 0; --i) {
        const std::int32_t u = order[i - 1];
        const std::int32_t p = states_[static_cast<std::size_t>(u)].link;
        if (p > 0) {
            const std::int32_t ep = states_[static_cast<std::size_t>(u)].last_endpos;
            if (ep > states_[static_cast<std::size_t>(p)].last_endpos) {
                states_[static_cast<std::size_t>(p)].last_endpos = ep;
            }
        }
    }
    dirty_max_len_ = 0;
}

SamMatch SuffixAutomaton::match_anchor_and_draft(TokenId next_anchor, std::span<TokenId> out,
                                                 std::size_t min_match_len) {
    if (tokens_.empty() || out.empty()) return {};

    std::int32_t p = last_;
    std::int32_t v = -1;
    while (p >= 0) {
        v = get_trans(p, next_anchor);
        if (v >= 0) break;
        p = states_[static_cast<std::size_t>(p)].link;
    }
    if (p < 0 || v < 0) return {};

    const std::size_t match_len =
        static_cast<std::size_t>(state_len(states_[static_cast<std::size_t>(p)])) + 1;
    if (match_len < min_match_len) return {};

    ensure_endpos_valid(v);
    const std::size_t endpos =
        static_cast<std::size_t>(states_[static_cast<std::size_t>(v)].last_endpos);
    const std::size_t indexed_len = tokens_.size();
    const std::size_t period      = indexed_len - endpos;  // >= 1 since endpos < indexed_len

    for (std::size_t j = 0; j < out.size(); ++j) {
        const std::size_t source = endpos + 1 + j;
        if (source < indexed_len) {
            out[j] = tokens_[source];
        } else if (source == indexed_len) {
            out[j] = next_anchor;
        } else {
            out[j] = out[j - period];
        }
    }

    return SamMatch{
        .match_len   = match_len,
        .last_endpos = endpos,
        .drafted     = static_cast<std::uint32_t>(out.size()),
    };
}

SamMatch SuffixAutomaton::match_and_draft(std::span<const TokenId> recent_tail,
                                          std::span<TokenId> out, std::size_t min_match_len) {
    if (tokens_.empty() || recent_tail.empty() || out.empty()) return {};

    std::int32_t state  = 0;
    std::size_t cur_len = 0;
    for (TokenId tok : recent_tail) {
        while (state > 0 && get_trans(state, tok) < 0) {
            state   = states_[static_cast<std::size_t>(state)].link;
            cur_len = static_cast<std::size_t>(state_len(states_[static_cast<std::size_t>(state)]));
        }
        const std::int32_t next = get_trans(state, tok);
        if (next >= 0) {
            state = next;
            ++cur_len;
        } else {
            state   = 0;
            cur_len = 0;
        }
    }

    if (cur_len < min_match_len || state <= 0) return {};

    ensure_endpos_valid(state);
    const std::size_t endpos =
        static_cast<std::size_t>(states_[static_cast<std::size_t>(state)].last_endpos);
    if (endpos + 1 >= tokens_.size()) {
        return SamMatch{
            .match_len   = cur_len,
            .last_endpos = endpos,
            .drafted     = 0,
        };
    }

    const std::size_t avail = std::min(out.size(), tokens_.size() - (endpos + 1));
    for (std::size_t j = 0; j < avail; ++j) {
        out[j] = tokens_[endpos + 1 + j];
    }
    return SamMatch{
        .match_len   = cur_len,
        .last_endpos = endpos,
        .drafted     = static_cast<std::uint32_t>(avail),
    };
}

void SuffixAutomaton::finalize_endpos() {
    if (dirty_max_len_ > 0) {
        propagate_all_endpos();
    }
}

SamMatch SuffixAutomaton::match_and_draft_readonly(std::span<const TokenId> recent_tail,
                                                   std::span<TokenId> out,
                                                   std::size_t min_match_len) const noexcept {
    if (tokens_.empty() || recent_tail.empty()) return {};

    std::int32_t state  = 0;
    std::size_t cur_len = 0;
    for (TokenId tok : recent_tail) {
        while (state > 0 && get_trans(state, tok) < 0) {
            state   = states_[static_cast<std::size_t>(state)].link;
            cur_len = static_cast<std::size_t>(state_len(states_[static_cast<std::size_t>(state)]));
        }
        const std::int32_t next = get_trans(state, tok);
        if (next >= 0) {
            state = next;
            ++cur_len;
        } else {
            state   = 0;
            cur_len = 0;
        }
    }

    if (cur_len < min_match_len || state <= 0) return {};

    const std::size_t endpos =
        static_cast<std::size_t>(states_[static_cast<std::size_t>(state)].last_endpos);
    if (out.empty() || endpos + 1 >= tokens_.size()) {
        return SamMatch{
            .match_len   = cur_len,
            .last_endpos = endpos,
            .drafted     = 0,
        };
    }

    const std::size_t avail = std::min(out.size(), tokens_.size() - (endpos + 1));
    for (std::size_t j = 0; j < avail; ++j) {
        out[j] = tokens_[endpos + 1 + j];
    }
    return SamMatch{
        .match_len   = cur_len,
        .last_endpos = endpos,
        .drafted     = static_cast<std::uint32_t>(avail),
    };
}

std::vector<TokenId> SuffixAutomaton::match_and_draft(std::span<const TokenId> recent_tail,
                                                      int max_drafts, SamMatch* out_meta,
                                                      std::size_t min_match_len) {
    if (max_drafts <= 0) {
        if (out_meta) *out_meta = {};
        return {};
    }
    std::vector<TokenId> drafts(static_cast<std::size_t>(max_drafts));
    const SamMatch m = match_and_draft(recent_tail, drafts, min_match_len);
    drafts.resize(m.drafted);
    if (out_meta) *out_meta = m;
    return drafts;
}

#endif  // CHONKENGINE_HAVE_BLOOD_HOST

}  // namespace chonkengine::text
