// CPU unit tests for PromptLookup (unblocked calibrated EV, longest-match {16,8,4,2} search,
// 200K long-context <50us latency, rename recovery) and constrained_round seeded invariants.
#include "engine/constrained_round.h"
#include "engine/spec_policy.h"
#include "kernels/common/spec_tree.h"
#include "text/prompt_lookup.h"
#include "text/suffix_automaton.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

using namespace chonkengine;
using namespace chonkengine::text;
using namespace chonkengine::engine;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

namespace {

// Helper to build a context containing an earlier block of tokens followed by a separator and a
// suffix that repeats the first `match_len` tokens of the block.
std::vector<TokenId> make_repeat_context(std::size_t prefix_noise, std::size_t block_len,
                                         std::size_t match_len, TokenId base_tok = 5000) {
    std::vector<TokenId> ctx;
    ctx.reserve(prefix_noise + block_len + 32 + match_len);
    for (std::size_t i = 0; i < prefix_noise; ++i) {
        ctx.push_back(static_cast<TokenId>(100000 + i));
    }
    for (std::size_t i = 0; i < block_len; ++i) {
        ctx.push_back(static_cast<TokenId>(base_tok + i));
    }
    for (std::size_t i = 0; i < 32; ++i) {
        ctx.push_back(static_cast<TokenId>(200000 + i));
    }
    for (std::size_t i = 0; i < match_len; ++i) {
        ctx.push_back(static_cast<TokenId>(base_tok + i));
    }
    return ctx;
}

void test_deadlock_removed_cold_and_steady_state() {
    // Verify SpeculationController compatibility: kWindows remains {8, 4, 2}.
    static_assert(PromptLookup::kWindows.size() == 3);
    static_assert(PromptLookup::kWindows[0] == 8 && PromptLookup::kWindows[1] == 4 &&
                  PromptLookup::kWindows[2] == 2);
    static_assert(PromptLookup::kSearchWindows[0] == 16);

    SpecPolicy policy;
    std::array<TokenId, 7> out{};

    // Cold short matches (2, 3, 4, 5 tokens): must NOT fire greedily against healthy MTP.
    for (std::size_t m : {2u, 3u, 4u, 5u}) {
        PromptLookup pl;
        const auto ctx   = make_repeat_context(20, 40, m);
        const auto found = pl.propose(ctx, out);
        CHECK(found == out.size());
        CHECK(pl.proposal_match_length() == m);
        CHECK(!pl.confident(/*sampled=*/false));
        CHECK(!pl.confident(/*sampled=*/true));
        const auto ev = policy.choose_lookup_for_batch(
            1, 4096, static_cast<int>(found), pl.expected_accept_rate(), /*ready=*/2,
            /*mtp_p=*/0.65, /*depth=*/2, -1, static_cast<int>(pl.proposal_match_length()), false);
        CHECK(ev.tokens == 0);
    }

    // Cold match_len = 6: fires cleanly GREEDY (previously required >= 79 tokens!), holds off SAMPLED.
    {
        PromptLookup pl;
        const auto ctx   = make_repeat_context(20, 40, 6);
        const auto found = pl.propose(ctx, out);
        CHECK(found == 7);
        CHECK(pl.proposal_match_length() == 6);
        CHECK(pl.expected_accept_rate() >= 0.78);
        CHECK(pl.confident(/*sampled=*/false));
        CHECK(!pl.confident(/*sampled=*/true));
        const auto ev_greedy = policy.choose_lookup_for_batch(
            1, 4096, static_cast<int>(found), pl.expected_accept_rate(), 2, 0.65, 2, -1,
            static_cast<int>(pl.proposal_match_length()), /*sampled=*/false);
        CHECK(ev_greedy.tokens >= 4);
        const auto ev_sampled = policy.choose_lookup_for_batch(
            1, 4096, static_cast<int>(found), pl.expected_accept_rate(), 2, 0.65, 2, -1,
            static_cast<int>(pl.proposal_match_length()), /*sampled=*/true);
        CHECK(ev_sampled.tokens == 0);
    }

    // Cold match_len = 8: fires cleanly for BOTH greedy and sampled!
    {
        PromptLookup pl;
        const auto ctx   = make_repeat_context(20, 40, 8);
        const auto found = pl.propose(ctx, out);
        CHECK(found == 7);
        CHECK(pl.proposal_match_length() == 8);
        CHECK(pl.expected_accept_rate() >= 0.84);
        CHECK(pl.confident(/*sampled=*/false));
        CHECK(pl.confident(/*sampled=*/true));
        // Works for B = 1, 2, 4!
        for (int B : {1, 2, 4}) {
            const auto ev = policy.choose_lookup_for_batch(
                B, 4096, static_cast<int>(found), pl.expected_accept_rate(), 2, 0.65, 2, 2,
                static_cast<int>(pl.proposal_match_length()), /*sampled=*/true);
            CHECK(ev.tokens >= 2);
        }
    }

    // Warm steady-state proof: old PromptLookup was mathematically capped at p_max < 0.96 even
    // after infinite 100%-accepted 4-token or 7-token rounds. Verify we cleanly surpass 0.96!
    for (std::size_t prop_len : {4u, 7u}) {
        PromptLookup pl;
        auto ctx = make_repeat_context(10, 500, 6);
        std::vector<TokenId> prop(prop_len);
        for (int round = 0; round < 50; ++round) {
            const auto found = pl.propose(ctx, prop);
            CHECK(found == prop_len);
            // Simulate 100% verbatim acceptance of proposed tokens.
            pl.observe(prop);
            ctx.insert(ctx.end(), prop.begin(), prop.end());
        }
        const auto found = pl.propose(ctx, prop);
        CHECK(found == prop_len);
        CHECK(pl.expected_accept_rate() >= 0.97);
        CHECK(std::exp(pl.log_probability()) >= 0.97);
        CHECK(pl.confident(false));
        CHECK(pl.confident(true));
    }
}

void test_longest_match_preference_across_windows() {
    // Prompt has:
    //   1) An OLDER 24-token match followed by continuation [70001..70007]
    //   2) A NEWER 4-token match sharing the exact same 4-token suffix, followed by [80001..80007]
    // PromptLookup MUST prefer the older 24-token match over the newer 4-token match!
    std::vector<TokenId> ctx;
    for (int i = 0; i < 24; ++i) ctx.push_back(1000 + i);  // older long match
    for (int i = 0; i < 7; ++i) ctx.push_back(70001 + i);  // continuation A (desired)
    for (int i = 0; i < 20; ++i) ctx.push_back(50000 + i); // separator
    // Newer 4-token match (only matches last 4 tokens: 1020..1023)
    for (int i = 20; i < 24; ++i) ctx.push_back(1000 + i);
    for (int i = 0; i < 7; ++i) ctx.push_back(80001 + i);  // continuation B (wrong/short)
    for (int i = 0; i < 20; ++i) ctx.push_back(60000 + i); // separator
    // Query suffix: matches all 24 tokens (1000..1023)
    for (int i = 0; i < 24; ++i) ctx.push_back(1000 + i);

    PromptLookup pl;
    std::array<TokenId, 7> out{};
    const auto found = pl.propose(ctx, out);
    CHECK(found == 7);
    CHECK(pl.proposal_match_length() == 24);
    CHECK(pl.proposal_window_size() == 16);
    for (int i = 0; i < 7; ++i) CHECK(out[static_cast<std::size_t>(i)] == 70001 + i);

    // Same test inside a SINGLE window bucket (4-token window): older 7-token match vs newer
    // 4-token match — must still pick the 7-token match!
    std::vector<TokenId> ctx2;
    for (int i = 0; i < 7; ++i) ctx2.push_back(2000 + i);   // older 7-token match
    for (int i = 0; i < 4; ++i) ctx2.push_back(71001 + i);  // continuation A (desired)
    for (int i = 0; i < 10; ++i) ctx2.push_back(51000 + i);
    for (int i = 3; i < 7; ++i) ctx2.push_back(2000 + i);   // newer 4-token match
    for (int i = 0; i < 4; ++i) ctx2.push_back(81001 + i);  // continuation B
    for (int i = 0; i < 10; ++i) ctx2.push_back(61000 + i);
    for (int i = 0; i < 7; ++i) ctx2.push_back(2000 + i);   // query suffix (7 tokens)

    PromptLookup pl2;
    std::array<TokenId, 4> out2{};
    CHECK(pl2.propose(ctx2, out2) == 4);
    CHECK(pl2.proposal_match_length() == 7);
    for (int i = 0; i < 4; ++i) CHECK(out2[static_cast<std::size_t>(i)] == 71001 + i);

    // Equal-length tie: prefers the NEWER occurrence!
    std::vector<TokenId> ctx3;
    for (int i = 0; i < 10; ++i) ctx3.push_back(3000 + i);  // older 10-token match
    for (int i = 0; i < 4; ++i) ctx3.push_back(72001 + i);
    for (int i = 0; i < 10; ++i) ctx3.push_back(52000 + i);
    for (int i = 0; i < 10; ++i) ctx3.push_back(3000 + i);  // newer 10-token match
    for (int i = 0; i < 4; ++i) ctx3.push_back(82001 + i);  // desired (newer!)
    for (int i = 0; i < 10; ++i) ctx3.push_back(62000 + i);
    for (int i = 0; i < 10; ++i) ctx3.push_back(3000 + i);

    PromptLookup pl3;
    std::array<TokenId, 4> out3{};
    CHECK(pl3.propose(ctx3, out3) == 4);
    CHECK(pl3.proposal_match_length() == 10);
    for (int i = 0; i < 4; ++i) CHECK(out3[static_cast<std::size_t>(i)] == 82001 + i);
}

void test_rename_and_mode_switch_recovery() {
    // 1. Rename workload: 5 verbatim tokens + 1 renamed identifier per round.
    {
        PromptLookup pl;
        auto ctx = make_repeat_context(10, 400, 10, 9000);
        std::array<TokenId, 6> prop{};
        for (int r = 0; r < 25; ++r) {
            CHECK(pl.propose(ctx, prop) == 6);
            std::array<TokenId, 6> committed = prop;
            committed[5]                     = 999999 - r;  // renamed token at index 5
            pl.observe(committed);
            // Advance context past the rename and re-enter copied code (10 tokens).
            ctx.insert(ctx.end(), committed.begin(), committed.end());
            const TokenId next_base = static_cast<TokenId>(9000 + 10 + (r + 1) * 12);
            for (int k = 0; k < 10; ++k) ctx.push_back(next_base + k);
        }
        CHECK(pl.propose(ctx, prop) == 6);
        const double rate = pl.expected_accept_rate();
        // True rate is 5 / 6 = 0.833; estimate should track cleanly near [0.78, 0.90].
        CHECK(rate >= 0.78 && rate <= 0.90);
        CHECK(pl.confident(false));
    }

    // 2. Mode switch: warm 100% verbatim copying -> sudden divergence (0 hits per round).
    //    Must back off within <= 5 rounds instead of sticking at 0.96+!
    {
        PromptLookup pl;
        auto ctx = make_repeat_context(10, 300, 8, 12000);
        std::array<TokenId, 7> prop{};
        for (int r = 0; r < 30; ++r) {
            CHECK(pl.propose(ctx, prop) == 7);
            pl.observe(prop);
            ctx.insert(ctx.end(), prop.begin(), prop.end());
        }
        CHECK(pl.propose(ctx, prop) == 7);
        CHECK(pl.expected_accept_rate() >= 0.96);

        // Now feed 5 consecutive 0-hit rounds at match_len = 8.
        for (int r = 0; r < 5; ++r) {
            auto miss_ctx = make_repeat_context(10, 300, 8, 12000);
            // Append fresh suffix matching the same window (without resetting pl by extending ctx).
            for (int k = 0; k < 8; ++k) ctx.push_back(12000 + k);
            CHECK(pl.propose(ctx, prop) == 7);
            std::array<TokenId, 7> wrong{400001 + r, 400002, 400003, 400004, 400005, 400006, 400007};
            pl.observe(wrong);
            ctx.push_back(wrong[0]);
        }
        for (int k = 0; k < 8; ++k) ctx.push_back(12000 + k);
        CHECK(pl.propose(ctx, prop) == 7);
        CHECK(!pl.confident(false));
        CHECK(!pl.confident(true));
        CHECK(pl.expected_accept_rate() < 0.75);
    }

    // 3. Rewind / context change cleanly resets index without stale hits.
    {
        PromptLookup pl;
        auto ctx = make_repeat_context(10, 40, 8, 15000);
        std::array<TokenId, 4> prop{};
        CHECK(pl.propose(ctx, prop) == 4);
        std::vector<TokenId> unrelated{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        CHECK(pl.propose(unrelated, prop) == 0);
        CHECK(pl.proposal_match_length() == 0);
        CHECK(pl.expected_accept_rate() == 0.0);
        CHECK(!pl.confident());
    }
}

void test_long_context_200k_latency_and_coverage() {
    constexpr std::size_t kCtxLen = 200000;
    std::vector<TokenId> ctx;
    ctx.reserve(kCtxLen + 4096);

    // Pseudo-random realistic 200K token context with a repeated 600-token code file near pos 4000.
    std::uint32_t rng = 0x12345678u;
    for (std::size_t i = 0; i < kCtxLen; ++i) {
        rng = rng * 1664525u + 1013904223u;
        ctx.push_back(static_cast<TokenId>(1000 + (rng % 50000u)));
    }
    constexpr std::size_t kFileStart = 4000;
    constexpr std::size_t kFileLen   = 600;
    for (std::size_t i = 0; i < kFileLen; ++i) {
        ctx[kFileStart + i] = static_cast<TokenId>(150000 + i);
    }
    // Start copying from the file at the end of the 200K prompt (16-token anchor suffix).
    for (std::size_t i = 0; i < 16; ++i) {
        ctx.push_back(ctx[kFileStart + i]);
    }

    PromptLookup pl;
    std::array<TokenId, 7> prop{};
    // First call indexes the 200K prompt once.
    CHECK(pl.propose(ctx, prop) == 7);
    CHECK(pl.proposal_match_length() == 16);
    CHECK(prop[0] == ctx[kFileStart + 16]);
    CHECK(pl.confident(false));
    CHECK(pl.confident(true));

    // Measure 80 incremental decode rounds copying through the file (each step appends 7 tokens).
    constexpr int kSteps = 80;
    const auto t0        = std::chrono::steady_clock::now();
    for (int step = 0; step < kSteps; ++step) {
        const auto found = pl.propose(ctx, prop);
        CHECK(found == 7);
        const std::size_t expected_off = 16 + static_cast<std::size_t>(step) * 7;
        for (std::size_t j = 0; j < 7; ++j) {
            CHECK(prop[j] == ctx[kFileStart + expected_off + j]);
        }
        pl.observe(prop);
        ctx.insert(ctx.end(), prop.begin(), prop.end());
    }
    const double elapsed_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    const double avg_us = elapsed_us / static_cast<double>(kSteps);
    std::printf("PromptLookup 200K incremental propose+observe: %.2f us/step\n", avg_us);
    CHECK(avg_us < 50.0);

    // Also measure worst-case high-collision probe latency at 200K context (miss path).
    // Inject 300 identical 2-grams to exercise kMaxProbes = 128 on a miss.
    std::vector<TokenId> miss_ctx = ctx;
    for (int i = 0; i < 300; ++i) {
        miss_ctx[10000 + static_cast<std::size_t>(i) * 5]     = 250001;
        miss_ctx[10000 + static_cast<std::size_t>(i) * 5 + 1] = 250002;
    }
    PromptLookup pl_miss;
    miss_ctx.push_back(250001);
    miss_ctx.push_back(250002);
    (void)pl_miss.propose(miss_ctx, prop);  // initial index

    const auto tm0 = std::chrono::steady_clock::now();
    constexpr int kProbeSteps = 100;
    for (int i = 0; i < kProbeSteps; ++i) {
        miss_ctx.push_back(250001);
        miss_ctx.push_back(250002);
        (void)pl_miss.propose(miss_ctx, prop);
    }
    const double miss_avg_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tm0).count() /
        static_cast<double>(kProbeSteps);
    std::printf("PromptLookup 200K collision-chain propose: %.2f us/step\n", miss_avg_us);
    CHECK(miss_avg_us < 50.0);
}

void test_seeded_constrained_spec_invariants() {
    // 1. allow_constrained_spec on ResolvedSamplingParameters: disabled for ANY replay_seed
    //    (both greedy and stochastic), enabled for all unseeded requests.
    ResolvedSamplingParameters greedy_unseeded{.temperature = 0.0f, .replay_seed = false};
    ResolvedSamplingParameters greedy_seeded{.temperature = 0.0f, .replay_seed = true};
    ResolvedSamplingParameters sampled_unseeded{.temperature = 1.0f, .replay_seed = false};
    ResolvedSamplingParameters sampled_seeded{.temperature = 1.0f, .replay_seed = true};
    CHECK(allow_constrained_spec(greedy_unseeded));
    CHECK(!allow_constrained_spec(greedy_seeded));
    CHECK(allow_constrained_spec(sampled_unseeded));
    CHECK(!allow_constrained_spec(sampled_seeded));

    // 2. Duck-typed SamplingConfig overload (matches kernels::SamplingConfig).
    struct MockSamplingConfig {
        float temperature = 0.0f;
        bool replay_seed  = false;
    };
    CHECK(allow_constrained_spec(MockSamplingConfig{0.0f, false}));
    CHECK(!allow_constrained_spec(MockSamplingConfig{0.0f, true}));
    CHECK(allow_constrained_spec(MockSamplingConfig{0.7f, false}));
    CHECK(!allow_constrained_spec(MockSamplingConfig{0.7f, true}));

    // 3. allow_round_speculation: under CHONKENGINE_CONSTRAINED_SPEC=1, seeded requests with
    //    output constraints (active or request-level, e.g. forced tool call after [ARGS]) never
    //    speculate, while unseeded requests keep full constrained speculation speed.
    CHECK(allow_round_speculation(/*constrained_spec=*/true, greedy_unseeded, true, true));
    CHECK(allow_round_speculation(/*constrained_spec=*/true, sampled_unseeded, true, true));
    CHECK(!allow_round_speculation(/*constrained_spec=*/false, greedy_unseeded, true, true));
    CHECK(allow_round_speculation(/*constrained_spec=*/false, greedy_unseeded, false, true));
    CHECK(!allow_round_speculation(/*constrained_spec=*/true, greedy_seeded, true, true));
    CHECK(!allow_round_speculation(/*constrained_spec=*/true, greedy_seeded, false, true));
    CHECK(!allow_round_speculation(/*constrained_spec=*/true, sampled_seeded, true, true));
    CHECK(!allow_round_speculation(/*constrained_spec=*/true, sampled_seeded, false, true));
    CHECK(allow_round_speculation(/*constrained_spec=*/true, greedy_seeded, false, false));
    CHECK(allow_round_speculation(/*constrained_spec=*/true, sampled_seeded, false, false));

    // 4. forced_count <= max_valid_drafts invariant helper.
    CHECK(check_forced_draft_invariant(0, 0) == 0);
    CHECK(check_forced_draft_invariant(2, 2) == 2);
    CHECK(check_forced_draft_invariant(2, 5) == 5);
    bool threw = false;
    try {
        (void)check_forced_draft_invariant(3, 2);
    } catch (const std::logic_error&) {
        threw = true;
    }
    CHECK(threw);

    // 5. constrain_round directly rejects forced > drafts.size() even with empty OutputSession.
    OutputSession empty_session;
    StructuredOutputMatcher empty_matcher;
    ConstraintState st{empty_session, empty_matcher, 0};
    CHECK(!st.has_request_constraint());
    const std::array<TokenId, 2> drafts{100, 101};
    bool threw_round = false;
    try {
        (void)constrain_round(st, drafts, /*forced=*/3, sampled_seeded);
    } catch (const std::logic_error&) {
        threw_round = true;
    }
    CHECK(threw_round);

    // Valid unconstrained call succeeds with forced <= drafts.size().
    const auto ok = constrain_round(st, drafts, /*forced=*/2, sampled_seeded);
    CHECK(ok.drafts == 2);
}

void test_sam_oracle_exactness_and_most_recent_endpos() {
    // 1. Brute-force oracle check over diverse small-alphabet & multi-degree strings, exercising
    //    both incremental extend(), extend_batch(), state cloning, hot-state promotion (> 8 extra
    //    edges), and exact most-recent endpos tie-breaking.
    auto check_against_oracle = [](const std::vector<TokenId>& seq, bool batch_first) {
        SuffixAutomaton sam;
        if (batch_first && seq.size() > 8) {
            sam.extend_batch(std::span<const TokenId>(seq.data(), seq.size() - 8));
        }
        const std::size_t start = (batch_first && seq.size() > 8) ? (seq.size() - 8) : 0;
        if (!batch_first) {
            for (std::size_t i = 0; i < start; ++i) sam.extend(seq[i]);
        }

        for (std::size_t len = std::max<std::size_t>(start + 1, 3); len <= seq.size(); ++len) {
            while (sam.size() < len - 1) {
                sam.extend(seq[sam.size()]);
            }
            const TokenId anchor = seq[len - 1];

            // Exact O(N^2) oracle: longest suffix of seq[0..len-1] occurring in seq[0..len-2],
            // breaking ties by largest endpos.
            std::size_t exp_len = 0;
            std::size_t exp_end = 0;
            for (std::size_t cand = 0; cand + 1 < len; ++cand) {
                std::size_t m = 0;
                while (m <= cand && seq[cand - m] == seq[len - 1 - m]) ++m;
                if (m >= 2 && (m > exp_len || (m == exp_len && cand > exp_end))) {
                    exp_len = m;
                    exp_end = cand;
                }
            }

            std::array<TokenId, 5> got_anchor{};
            const SamMatch ma = sam.match_anchor_and_draft(anchor, got_anchor, 2);
            CHECK(ma.match_len == exp_len);
            if (exp_len >= 2) {
                CHECK(ma.last_endpos == exp_end);
                CHECK(ma.drafted == got_anchor.size());
                const std::size_t period = (len - 1) - exp_end;
                for (std::size_t j = 0; j < got_anchor.size(); ++j) {
                    const std::size_t src = exp_end + 1 + j;
                    const TokenId expected = src < len ? seq[src] : got_anchor[j - period];
                    CHECK(got_anchor[j] == expected);
                }
            } else {
                CHECK(ma.drafted == 0);
            }

            // Also verify general match_and_draft(recent_tail, max_drafts) on the full suffix!
            const std::size_t tail_len = std::min<std::size_t>(len, 64);
            const auto tail =
                std::span<const TokenId>(seq.data() + (len - tail_len), tail_len);
            SamMatch mg{};
            const auto drafted = sam.match_and_draft(tail, 5, &mg, 2);
            if (exp_len <= tail_len) {
                CHECK(mg.match_len == exp_len);
                if (exp_len >= 2) {
                    CHECK(mg.last_endpos == exp_end);
                    const std::size_t avail = std::min<std::size_t>(5, (len - 1) - (exp_end + 1));
                    CHECK(drafted.size() == avail);
                    for (std::size_t j = 0; j < avail; ++j) {
                        CHECK(drafted[j] == seq[exp_end + 1 + j]);
                    }
                }
            }
        }
    };

    // Tiny alphabet (heavy cloning & suffix-link chains).
    {
        std::vector<TokenId> s;
        std::uint32_t rng = 0xCAFEBABEu;
        for (int i = 0; i < 180; ++i) {
            rng = rng * 1664525u + 1013904223u;
            s.push_back(static_cast<TokenId>(rng % 3u));
        }
        check_against_oracle(s, false);
        check_against_oracle(s, true);
    }

    // High-branching state (> 12 outgoing transitions on same token -> exercises hot_table_ &
    // cloning hot states!).
    {
        std::vector<TokenId> s;
        for (int k = 0; k < 20; ++k) {
            s.push_back(42);
            s.push_back(100 + k);
        }
        for (int k = 0; k < 20; ++k) {
            s.push_back(7);
            s.push_back(42);
            s.push_back(200 + (k % 5));
        }
        check_against_oracle(s, false);
        check_against_oracle(s, true);
    }

    // 2. Multi-turn code editing: v1 of a 48-token function followed later by v2 with the same
    //    48-token prefix and an updated continuation -> SAM MUST prefer v2!
    //    Then a 64-token prefix from v1 -> SAM MUST prefer v1 (longer 64 > 48)!
    {
        std::vector<TokenId> doc;
        // v1: header(16) + shared_body(48) + old_return(8)
        for (int i = 0; i < 16; ++i) doc.push_back(10000 + i);
        for (int i = 0; i < 48; ++i) doc.push_back(20000 + i);
        for (int i = 0; i < 8; ++i) doc.push_back(30000 + i);
        for (int i = 0; i < 20; ++i) doc.push_back(40000 + i);  // turn separator
        // v2: different_header(16) + shared_body(48) + new_return(8)
        for (int i = 0; i < 16; ++i) doc.push_back(50000 + i);
        for (int i = 0; i < 48; ++i) doc.push_back(20000 + i);
        for (int i = 0; i < 8; ++i) doc.push_back(60000 + i);

        SuffixAutomaton sam;
        sam.extend_batch(doc);

        // Query shared_body(48) -> must pick v2's new_return (60000..60007)!
        std::vector<TokenId> q_v2(48);
        for (int i = 0; i < 48; ++i) q_v2[static_cast<std::size_t>(i)] = 20000 + i;
        SamMatch m2{};
        const auto d2 = sam.match_and_draft(q_v2, 8, &m2, 2);
        CHECK(m2.match_len == 48);
        CHECK(d2.size() == 8);
        for (int i = 0; i < 8; ++i) CHECK(d2[static_cast<std::size_t>(i)] == 60000 + i);

        // Query header(16) + shared_body(48) = 64 tokens -> must pick v1's old_return (30000..30007)!
        std::vector<TokenId> q_v1;
        for (int i = 0; i < 16; ++i) q_v1.push_back(10000 + i);
        for (int i = 0; i < 48; ++i) q_v1.push_back(20000 + i);
        SamMatch m1{};
        const auto d1 = sam.match_and_draft(q_v1, 8, &m1, 2);
        CHECK(m1.match_len == 64);
        CHECK(d1.size() == 8);
        for (int i = 0; i < 8; ++i) CHECK(d1[static_cast<std::size_t>(i)] == 30000 + i);
    }

    // 3. Pathological repetitive run A^4096 + B + noise + A + A -> verifies online dirty_max_len_
    //    lazily propagates exact last_endpos (4095 -> continuation B, NOT 1 -> continuation A)!
    {
        SuffixAutomaton sam;
        for (int i = 0; i < 4096; ++i) sam.extend(77);
        sam.extend(888);  // pos 4096: continuation after the LAST '77' at pos 4095!
        for (int i = 0; i < 10; ++i) sam.extend(900 + i);

        std::array<TokenId, 2> tail{77, 77};
        SamMatch meta{};
        const auto d = sam.match_and_draft(tail, 2, &meta, 2);
        CHECK(meta.match_len == 2);
        CHECK(meta.last_endpos == 4095);
        CHECK(d.size() == 2 && d[0] == 888 && d[1] == 900);
    }
}

void test_sam_200k_build_query_speed_and_memory() {
    constexpr std::size_t kPromptLen = 200000;
    std::vector<TokenId> prompt;
    prompt.reserve(kPromptLen + 1024);

    // Realistic synthetic 200K code/text prompt (vocab ~50K + embedded repeated code blocks).
    std::uint32_t rng = 0x87654321u;
    for (std::size_t i = 0; i < kPromptLen; ++i) {
        rng = rng * 1664525u + 1013904223u;
        prompt.push_back(static_cast<TokenId>(100 + (rng % 50000u)));
    }
    // Embed an earlier version at pos 20000 and an updated version at pos 150000 (400 tokens each).
    constexpr std::size_t kOldPos = 20000;
    constexpr std::size_t kNewPos = 150000;
    for (std::size_t i = 0; i < 400; ++i) {
        prompt[kOldPos + i] = static_cast<TokenId>(160000 + i);
        prompt[kNewPos + i] = static_cast<TokenId>(160000 + i);
    }
    // Diverge at offset 300 so v2 supersedes v1!
    for (std::size_t i = 300; i < 400; ++i) {
        prompt[kNewPos + i] = static_cast<TokenId>(170000 + i);
    }

    SuffixAutomaton sam;
    const auto tb0 = std::chrono::steady_clock::now();
    sam.extend_batch(prompt);
    const double build_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
    const double bytes_per_tok =
        static_cast<double>(sam.memory_bytes()) / static_cast<double>(kPromptLen);
    std::printf("SuffixAutomaton 200K build: %.2f ms, states=%zu, mem=%.2f MB (%.1f B/tok)\n",
                build_ms, sam.num_states(),
                static_cast<double>(sam.memory_bytes()) / (1024.0 * 1024.0), bytes_per_tok);
    CHECK(build_ms < 50.0);
    CHECK(sam.memory_bytes() <= 20u * 1024u * 1024u);

    // Seed 32-token tail matching offset 268..299 (shared prefix right before v2 divergence at 300).
    for (std::size_t i = 268; i < 299; ++i) {
        sam.extend(prompt[kNewPos + i]);
    }
    std::array<TokenId, 7> out{};
    const SamMatch m0 = sam.match_anchor_and_draft(prompt[kNewPos + 299], out, 2);
    CHECK(m0.match_len == 32);
    CHECK(m0.last_endpos == kNewPos + 299);  // MUST pick v2 at 150299, NOT v1 at 20299!
    CHECK(m0.drafted == 7);
    for (std::size_t j = 0; j < 7; ++j) {
        CHECK(out[j] == static_cast<TokenId>(170000 + 300 + j));
    }

    // Benchmark 2000 incremental extend + match_anchor_and_draft steps on the 200K SAM.
    constexpr int kSteps = 2000;
    const auto tq0       = std::chrono::steady_clock::now();
    std::uint64_t sink   = 0;
    for (int step = 0; step < kSteps; ++step) {
        const TokenId next_tok = prompt[kNewPos + 299 + static_cast<std::size_t>(step % 90)];
        const SamMatch m       = sam.match_anchor_and_draft(next_tok, out, 2);
        sink += m.match_len + m.drafted;
        sam.extend(next_tok);
    }
    const double query_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tq0).count() /
        static_cast<double>(kSteps);
    std::printf("SuffixAutomaton 200K incremental query+extend: %.3f us/step (sink=%llu)\n",
                query_us, static_cast<unsigned long long>(sink));
    CHECK(query_us < 5.0);

    // Bounded rolling cap test (> 300K tokens in PromptLookup stays bounded & accurate).
    {
        std::vector<TokenId> huge(310000);
        for (std::size_t i = 0; i < huge.size(); ++i) {
            rng     = rng * 1664525u + 1013904223u;
            huge[i] = static_cast<TokenId>(100 + (rng % 50000u));
        }
        // Put a 20-token match inside the latest 262K window (at offset 200000) and repeat at end.
        for (int i = 0; i < 20; ++i) huge[200000 + static_cast<std::size_t>(i)] = 190000 + i;
        for (int i = 0; i < 7; ++i) huge[200020 + static_cast<std::size_t>(i)] = 195000 + i;
        for (int i = 0; i < 20; ++i) huge.push_back(190000 + i);

        PromptLookup pl;
        const auto found = pl.propose(huge, out);
        CHECK(found == 7);
        CHECK(pl.proposal_match_length() == 20);
        for (int i = 0; i < 7; ++i) CHECK(out[static_cast<std::size_t>(i)] == 195000 + i);
        CHECK(pl.automaton().size() <= SuffixAutomaton::kDefaultMaxTokens + 32768);
        CHECK(pl.automaton().memory_bytes() <= 24u * 1024u * 1024u);
    }
}

void test_hybrid_sam_mtp_tree_grafting() {
    using namespace chonkengine::kernels;

    // Medium-confidence SAM match (match_len = 4, below binary override floor = 6/8) grafts
    // cleanly onto a neural MTP linear chain or Tree-4(2+1) with zero downside if SAM misses!
    PromptLookup pl;
    const auto ctx = make_repeat_context(20, 40, /*match_len=*/4, /*base_tok=*/7000);
    std::array<TokenId, 4> sam_prop{};
    const auto found = pl.propose(ctx, sam_prop);
    CHECK(found == 4);
    CHECK(pl.proposal_match_length() == 4);
    CHECK(sam_prop[0] == 7004 && sam_prop[1] == 7005);

    // 1a. Saturated stochastic tree at max_nodes = 4 MUST NOT evict stochastic children (0-KL!).
    const std::int32_t mtp_drafts[3] = {90001, 90002, 90003};
    SpecTreeDesc stoch_m4 = spec_tree_make_linear(ctx.back(), mtp_drafts, 3, /*point_mass=*/false);
    spec_tree_graft_lookup(stoch_m4, sam_prop.data(), 2, /*max_nodes=*/4,
                           /*protect_primary_child0=*/true);
    CHECK(stoch_m4.num_nodes == 4);
    CHECK(stoch_m4.num_children[0] == 1);
    CHECK(stoch_m4.tokens[1] == 90001 && stoch_m4.tokens[2] == 90002 &&
          stoch_m4.tokens[3] == 90003);

    // 1b. Disjoint SAM vs greedy (point_mass=true) MTP at max_nodes = 4 -> [root, a1, s0->s1]!
    SpecTreeDesc tree = spec_tree_make_linear(ctx.back(), mtp_drafts, 3, /*point_mass=*/true);
    spec_tree_graft_lookup(tree, sam_prop.data(), 2, /*max_nodes=*/4,
                           /*protect_primary_child0=*/true);
    CHECK(tree.num_nodes == 4);
    CHECK(tree.num_children[0] == 2);
    CHECK(tree.tokens[tree.children[0][0]] == 90001);
    CHECK(tree.child_is_point_mass[0][0] == 1);
    CHECK(tree.tokens[tree.children[0][1]] == 7004);
    CHECK(tree.child_is_point_mass[0][1] == 1);
    const int s0_node = tree.children[0][1];
    CHECK(tree.num_children[s0_node] == 1);
    CHECK(tree.tokens[tree.children[s0_node][0]] == 7005);
    CHECK(tree.child_is_point_mass[s0_node][0] == 1);
    CHECK(spec_tree_finalize(tree) <= kSpecTreeMaxCheckpoints);

    // 2. Disjoint SAM vs MTP at max_nodes = 7 (Wave D1 T <= 8 screened head) -> keeps full
    //    depth-3 MTP spine [a1->a2->a3] AND full depth-3 SAM chain [s0->s1->s2]!
    SpecTreeDesc wide = spec_tree_make_linear(ctx.back(), mtp_drafts, 3, /*point_mass=*/false);
    spec_tree_graft_lookup(wide, sam_prop.data(), 3, /*max_nodes=*/7, true);
    CHECK(wide.num_nodes == 7);
    CHECK(wide.max_depth == 3);
    CHECK(wide.linear_depth == 3);
    CHECK(wide.num_children[0] == 2);
    CHECK(wide.dist_slot[0] == 0 && wide.dist_slot[1] == 1 && wide.dist_slot[2] == 2);
    CHECK(spec_tree_finalize(wide) <= kSpecTreeMaxCheckpoints);
}

void test_lookup_graft_policy_and_tree_wiring() {
    using namespace chonkengine::kernels;

    const std::array<TokenId, 3> mtp_ready{90001, 90002, 90003};
    const std::array<TokenId, 4> sam_div0{7004, 7005, 7006, 7007};
    const std::array<TokenId, 4> sam_div1{90001, 7005, 7006, 7007};
    const std::array<TokenId, 4> sam_same{90001, 90002, 90003, 7007};

    // 1. Greedy B=1 divergent SAM with match_len in {3, 4, 5} -> grafts up to 3 tokens!
    for (int m : {3, 4, 5}) {
        PromptLookup pl;
        const auto ctx = make_repeat_context(20, 40, static_cast<std::size_t>(m), 7000);
        std::array<TokenId, 6> prop{};
        const auto found = pl.propose(ctx, prop);
        CHECK(found == 6);
        CHECK(static_cast<int>(pl.proposal_match_length()) == m);
        const int g = choose_lookup_graft(
            /*batch_size=*/1, /*temperature=*/0.0f, static_cast<int>(pl.proposal_match_length()),
            pl.expected_accept_rate(), std::span<const TokenId>(prop.data(), found), mtp_ready,
            /*max_valid_drafts=*/3, /*constrained=*/false);
        CHECK(g == 3);

        // Graft into linear MTP SpecTreeDesc and verify valid finalized tree preserving MTP primary child.
        SpecTreeDesc tree = spec_tree_make_linear(ctx.back(), mtp_ready.data(), 3, true);
        spec_tree_graft_lookup(tree, prop.data(), g, /*max_nodes=*/7, true);
        CHECK(tree.num_nodes == 7);
        CHECK(tree.tokens[tree.children[0][0]] == mtp_ready[0]);
        CHECK(tree.tokens[tree.children[0][1]] == prop[0]);
        CHECK(spec_tree_finalize(tree) <= kSpecTreeMaxCheckpoints);
    }

    // 2. Low-temperature (<= 0.35) divergent SAM grafts; high-temperature (> 0.35) does NOT.
    CHECK(choose_lookup_graft(1, 0.20f, 4, 0.60, sam_div0, mtp_ready, 3, false) == 3);
    CHECK(choose_lookup_graft(1, 0.35f, 4, 0.60, sam_div1, mtp_ready, 3, false) == 3);
    CHECK(choose_lookup_graft(1, 0.36f, 4, 0.60, sam_div0, mtp_ready, 3, false) == 0);
    CHECK(choose_lookup_graft(1, 1.00f, 6, 0.85, sam_div0, mtp_ready, 3, false) == 0);

    // 3. Non-divergent SAM (exact match with MTP prefix) returns 0 to stay on fast linear cond graph.
    CHECK(choose_lookup_graft(1, 0.0f, 5, 0.70, sam_same, mtp_ready, 3, false) == 0);
    // Extending a shorter MTP chain (depth 2 -> 3) IS divergent and grafts cleanly.
    CHECK(choose_lookup_graft(1, 0.0f, 5, 0.70, sam_same,
                              std::span<const TokenId>(mtp_ready.data(), 2), 3, false) == 3);

    // 4. Guards: B > 1, constrained, match_len < 3, low accept rate, max_valid_drafts clamping.
    CHECK(choose_lookup_graft(2, 0.0f, 5, 0.75, sam_div0, mtp_ready, 3, false) == 0);
    CHECK(choose_lookup_graft(1, 0.0f, 5, 0.75, sam_div0, mtp_ready, 3, /*constrained=*/true) == 0);
    CHECK(choose_lookup_graft(1, 0.0f, 2, 0.35, sam_div0, mtp_ready, 3, false) == 0);
    CHECK(choose_lookup_graft(1, 0.0f, 4, 0.30, sam_div0, mtp_ready, 3, false) == 0);
    CHECK(choose_lookup_graft(1, 0.0f, 4, 0.60, sam_div0, mtp_ready, /*max_valid_drafts=*/2, false) == 2);
    CHECK(choose_lookup_graft(1, 0.0f, 4, 0.60, sam_div0, {}, 3, false) == 0);

    // 5. StepCostModel EV gate: high-confidence divergent SAM clears EV gate; weak match at
    //    high MTP acceptance (0.88) is gated off to stay on linear 1-graph cond path!
    StepCostModel cost{};
    CHECK(choose_lookup_graft(1, 0.0f, 7, 0.85, sam_div0, mtp_ready, 3, false,
                              LookupGraftPolicy{}, &cost, 0.60) == 3);
    CHECK(choose_lookup_graft(1, 0.0f, 3, 0.46, sam_div0, mtp_ready, 3, false,
                              LookupGraftPolicy{}, &cost, 0.88) == 0);
}

void test_full_1m_sharded_sam_snapshots_and_corpus() {
    // 1. Build a 1,000,000-token context with 3 unique 12-token needles placed at:
    //    - Early prompt (pos 500 -> previously DROPPED by 262K soft cap!)
    //    - Exact 256K shard boundary (pos 262138..262150 -> tests 256-tok overlap!)
    //    - Late prompt (pos 900000 -> shard 3)
    constexpr std::size_t kLen = 1000000;
    std::vector<TokenId> ctx(kLen);
    std::uint64_t rng = 0x123456789ABCDEF0ULL;
    for (std::size_t i = 0; i < kLen; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        ctx[i] = static_cast<TokenId>(2000 + (rng >> 48) % 60000);
    }

    auto plant = [&](std::size_t pos, TokenId base) {
        for (std::size_t i = 0; i < 20; ++i) ctx[pos + i] = base + static_cast<TokenId>(i);
    };
    plant(500, 110000);       // early shard 0
    plant(262138, 111000);    // straddles 262,144 boundary!
    plant(900000, 112000);    // late shard 3

    SamSnapshotCache cache(4);
    PromptLookup pl;

    const auto t0 = std::chrono::steady_clock::now();
    pl.index_prompt(ctx, &cache);
    const auto t1 = std::chrono::steady_clock::now();
    const double cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CHECK(pl.frozen_shard_count() == 4);
    CHECK(pl.covered_token_count() == kLen);
    CHECK(cache.size() == 1);

    // Verify all 3 needles (including pos 500 AND exact 256K boundary!) match accurately!
    auto check_needle = [&](TokenId base) {
        std::vector<TokenId> q = ctx;
        for (int i = 0; i < 12; ++i) q.push_back(base + i);
        std::array<TokenId, 6> out{};
        const auto found = pl.propose(q, out);
        CHECK(found == 6);
        CHECK(pl.proposal_match_length() == 12);
        for (int i = 0; i < 6; ++i) CHECK(out[static_cast<std::size_t>(i)] == base + 12 + i);
        pl.observe({});
    };
    check_needle(110000);
    check_needle(111000);
    check_needle(112000);

    // 2. Warm Turn-2 request: same 1,000,000-token prefix + 256 new tokens -> sub-millisecond attach!
    std::vector<TokenId> turn2 = ctx;
    for (int i = 0; i < 256; ++i) turn2.push_back(120000 + i);
    PromptLookup pl2;
    const auto t2 = std::chrono::steady_clock::now();
    pl2.index_prompt(turn2, &cache);
    const auto t3 = std::chrono::steady_clock::now();
    const double warm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    CHECK(pl2.frozen_shard_count() == 4);
    CHECK(pl2.covered_token_count() == turn2.size());

    // Early pos-500 needle STILL hits on warm Turn-2!
    std::vector<TokenId> q2 = turn2;
    for (int i = 0; i < 12; ++i) q2.push_back(110000 + i);
    std::array<TokenId, 4> out2{};
    const auto f2 = pl2.propose(q2, out2);
    CHECK(f2 == 4);
    CHECK(pl2.proposal_match_length() == 12);
    CHECK(out2[0] == 110012 && out2[3] == 110015);

    // 3. CrossRequestSamCorpus fallback drafts boilerplate absent from the current request!
    CrossRequestSamCorpus corpus;
    std::vector<TokenId> prev_req;
    for (int i = 0; i < 128; ++i) prev_req.push_back(125000 + i);
    corpus.ingest(prev_req);

    PromptLookup fresh;
    std::vector<TokenId> cur_ctx{1, 2, 3, 4, 5, 6, 7, 8};
    for (int i = 40; i < 48; ++i) cur_ctx.push_back(125000 + i);
    std::array<TokenId, 4> c_out{};
    const auto cf = fresh.propose(cur_ctx, c_out, &corpus);
    CHECK(cf == 4);
    CHECK(fresh.proposal_match_length() == 8);
    CHECK(c_out[0] == 125048 && c_out[3] == 125051);

    std::printf("  [BENCH] 1M 4x256K Sharded SAM: cold_parallel=%.1f ms, warm_snapshot_attach=%.2f ms\n",
                cold_ms, warm_ms);
}

}  // namespace

int main() {
    test_deadlock_removed_cold_and_steady_state();
    test_longest_match_preference_across_windows();
    test_rename_and_mode_switch_recovery();
    test_long_context_200k_latency_and_coverage();
    test_seeded_constrained_spec_invariants();
    test_sam_oracle_exactness_and_most_recent_endpos();
    test_sam_200k_build_query_speed_and_memory();
    test_hybrid_sam_mtp_tree_grafting();
    test_lookup_graft_policy_and_tree_wiring();
    test_full_1m_sharded_sam_snapshots_and_corpus();
    std::puts("[PASS] Online SAM + PromptLookup (deadlock-free EV, arbitrary longest-match, 200K <50ms build & <5us/step, hybrid SAM+MTP tree grafting + graft policy) + constrained_round invariants");
    return 0;
}
