// CPU unit tests for PromptLookup (unblocked calibrated EV, longest-match {16,8,4,2} search,
// 200K long-context <50us latency, rename recovery) and constrained_round seeded invariants.
#include "engine/constrained_round.h"
#include "engine/spec_policy.h"
#include "text/prompt_lookup.h"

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
    // 1. allow_constrained_spec on ResolvedSamplingParameters.
    ResolvedSamplingParameters greedy_unseeded{.temperature = 0.0f, .replay_seed = false};
    ResolvedSamplingParameters greedy_seeded{.temperature = 0.0f, .replay_seed = true};
    ResolvedSamplingParameters sampled_unseeded{.temperature = 1.0f, .replay_seed = false};
    ResolvedSamplingParameters sampled_seeded{.temperature = 1.0f, .replay_seed = true};
    CHECK(allow_constrained_spec(greedy_unseeded));
    CHECK(allow_constrained_spec(greedy_seeded));
    CHECK(allow_constrained_spec(sampled_unseeded));
    CHECK(!allow_constrained_spec(sampled_seeded));

    // 2. Duck-typed SamplingConfig overload (matches kernels::SamplingConfig).
    struct MockSamplingConfig {
        float temperature = 0.0f;
        bool replay_seed  = false;
    };
    CHECK(allow_constrained_spec(MockSamplingConfig{0.0f, false}));
    CHECK(allow_constrained_spec(MockSamplingConfig{0.0f, true}));
    CHECK(allow_constrained_spec(MockSamplingConfig{0.7f, false}));
    CHECK(!allow_constrained_spec(MockSamplingConfig{0.7f, true}));

    // 3. forced_count <= max_valid_drafts invariant helper.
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

    // 4. constrain_round directly rejects forced > drafts.size() even with empty OutputSession.
    OutputSession empty_session;
    StructuredOutputMatcher empty_matcher;
    ConstraintState st{empty_session, empty_matcher, 0};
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

}  // namespace

int main() {
    test_deadlock_removed_cold_and_steady_state();
    test_longest_match_preference_across_windows();
    test_rename_and_mode_switch_recovery();
    test_long_context_200k_latency_and_coverage();
    test_seeded_constrained_spec_invariants();
    std::puts("[PASS] PromptLookup (deadlock-free EV, longest-match, 200K <50us) + constrained_round invariants");
    return 0;
}
