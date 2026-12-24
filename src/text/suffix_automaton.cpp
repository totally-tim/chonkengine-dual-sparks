#include "text/suffix_automaton.h"

#include <algorithm>
#include <bit>

namespace chonkengine::text {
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

}  // namespace chonkengine::text
