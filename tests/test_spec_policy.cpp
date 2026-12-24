// Host checks for the dynamic MTP draft depth policy, live EMA SpecPolicy cost model,
// and batch-aware PromptLookup EV gate.
#include "engine/spec_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace chonkengine::engine;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

int main() {
    static_assert(DraftDepthPolicy::kMaxDepth == 5);
    static_assert(SpecPolicy::kMaxDepth == 5);

    // 1. DraftDepthPolicy: holds for eight rounds, steps one at a time up to kMaxDepth = 5,
    // and respects caller-provided max_depth caps.
    {
        DraftDepthPolicy good(2);
        for (int i = 0; i < 7; ++i) good.observe(2, 2);
        CHECK(good.depth() == 2);
        good.observe(2, 2);
        CHECK(good.depth() == 3);
        for (int i = 0; i < 80; ++i) good.observe(good.depth(), good.depth());
        CHECK(good.depth() == 5);
        CHECK(good.acceptance() > 0.9);

        // Explicit max_depth cap (e.g. legacy 3-draft limit).
        DraftDepthPolicy capped(2, 3);
        for (int i = 0; i < 60; ++i) capped.observe(capped.depth(), capped.depth());
        CHECK(capped.depth() == 3);

        DraftDepthPolicy bad(5);
        for (int i = 0; i < 8; ++i) bad.observe(0, 5);
        CHECK(bad.depth() == 4);
        for (int i = 0; i < 60; ++i) bad.observe(0, bad.depth());
        CHECK(bad.depth() == 1);
        CHECK(bad.acceptance() < 0.1);
        // The sliding window forgets, so a request that turns predictable climbs all the way to 5.
        for (int i = 0; i < 120; ++i) bad.observe(bad.depth(), bad.depth());
        CHECK(bad.depth() == 5);

        // Rounds without drafts carry no information.
        DraftDepthPolicy idle(2);
        for (int i = 0; i < 100; ++i) idle.observe(0, 0);
        CHECK(idle.depth() == 2);
    }

    // 2. Calibrated post-PR#7 NVFP4 break-evens (V0=11.2, slope=1.15, draft=0.55):
    //    1->2 ~ 0.435, 2->3 ~ 0.614, 3->4 ~ 0.723, 4->5 ~ 0.793.
    {
        const auto settle = [](double p, int start) {
            DraftDepthPolicy policy(start);
            unsigned x = 12345;
            std::array<int, 6> rounds{};
            for (int i = 0; i < 25000; ++i) {
                int accepted = 0;
                while (accepted < policy.depth()) {
                    x = x * 1664525u + 1013904223u;
                    if (x / 4294967296.0 >= p) break;
                    ++accepted;
                }
                policy.observe(accepted, policy.depth());
                ++rounds[static_cast<std::size_t>(policy.depth())];
            }
            return static_cast<int>(std::max_element(rounds.begin(), rounds.end()) - rounds.begin());
        };
        for (int start = 1; start <= 5; ++start) {
            CHECK(settle(0.30, start) == 1);
            CHECK(settle(0.52, start) == 2);
            CHECK(settle(0.67, start) == 3);
            CHECK(settle(0.76, start) == 4);
            CHECK(settle(0.90, start) == 5);
        }
    }

    // 3. SpecPolicy live EMA cost model across 4K, 215K, 512K and B = 1..4.
    {
        SpecPolicy policy;

        // Default 4K B=1 cost matches post-PR#7 NVFP4 calibration.
        const auto c4k = policy.cost(1, 4096);
        CHECK(std::abs(c4k.verify_base_ms - 11.2) < 1e-6);
        CHECK(std::abs(c4k.verify_slope_ms - 1.15) < 1e-6);
        CHECK(std::abs(c4k.draft_ms - 0.55) < 1e-6);

        // Long-context priors naturally favor deeper speculation than 4K at the same acceptance.
        const int d_4k   = policy.choose_depth(1, 4096, 0.68, 5);
        const int d_215k = policy.choose_depth(1, 215000, 0.68, 5);
        const int d_512k = policy.choose_depth(1, 524288, 0.68, 5);
        CHECK(d_4k == 3);
        CHECK(d_215k >= 4);
        CHECK(d_512k >= 4);

        // B = 2, 3, 4 are NEVER artificially clamped to depth = 1 when acceptance is healthy.
        CHECK(policy.choose_depth(2, 4096, 0.82, 5) >= 3);
        CHECK(policy.choose_depth(3, 4096, 0.85, 5) >= 3);
        CHECK(policy.choose_depth(4, 4096, 0.85, 5) >= 3);
        CHECK(policy.choose_depth(4, 215000, 0.75, 5) >= 3);

        // Caller max_depth cap is always honored (including 0 and < kMaxDepth).
        CHECK(policy.choose_depth(1, 524288, 0.99, 0) == 0);
        CHECK(policy.choose_depth(1, 524288, 0.99, 1) == 1);
        CHECK(policy.choose_depth(1, 524288, 0.99, 3) == 3);
        CHECK(policy.choose_depth(1, 524288, 0.99, 5) == 5);
        CHECK(policy.choose_depth(1, 524288, 0.99, 7) == 5);

        // Live EMA convergence from measured 215K timings: V0 = 42.0, slope = 1.8, draft = 1.1.
        for (int i = 0; i < 60; ++i) {
            const int v            = (i % 2 == 0) ? 2 : 5;
            const int drafted      = (i % 3 == 0) ? 3 : 5;
            const double verify_ms = 42.0 + 1.8 * v;
            const double draft_ms  = 1.1 * drafted;
            policy.observe_timing(1, 215000, verify_ms, draft_ms, drafted, v);
        }
        const auto learned_215k = policy.cost(1, 215000);
        CHECK(std::abs(learned_215k.verify_base_ms - 42.0) < 1.5);
        CHECK(std::abs(learned_215k.verify_slope_ms - 1.8) < 0.35);
        CHECK(std::abs(learned_215k.draft_ms - 1.1) < 0.05);
        // 4K bucket remained completely isolated from 215K updates.
        CHECK(std::abs(policy.cost(1, 4096).verify_base_ms - 11.2) < 1e-6);
        // With high measured V0=42ms and low marginal=2.9ms, p=0.72 jumps to depth 5!
        CHECK(policy.choose_depth(1, 215000, 0.72, 5) == 5);

        // Live EMA convergence for B = 4 at 512K: V0 = 78.0, slope = 4.0, draft = 2.5.
        for (int i = 0; i < 60; ++i) {
            const int v            = (i % 2 == 0) ? 1 : 4;
            const double verify_ms = 78.0 + 4.0 * v;
            const double draft_ms  = 2.5 * v;
            policy.observe_timing(4, 524288, verify_ms, draft_ms, v, v);
        }
        const auto learned_b4 = policy.cost(4, 524288);
        CHECK(std::abs(learned_b4.verify_base_ms - 78.0) < 2.5);
        CHECK(std::abs(learned_b4.verify_slope_ms - 4.0) < 0.6);
        CHECK(std::abs(learned_b4.draft_ms - 2.5) < 0.1);
        CHECK(policy.choose_depth(4, 524288, 0.75, 5) >= 4);

        // Fast GPU scale-down (e.g. single RTX 5090 where verify_ms = 3.5ms) stays well-conditioned.
        SpecPolicy fast_gpu;
        fast_gpu.observe_timing(1, 4096, 3.5, 0.8, 3, 3);
        const auto fg = fast_gpu.cost(1, 4096);
        CHECK(fg.verify_base_ms > 1.0 && fg.verify_base_ms < 4.0);
        CHECK(fg.verify_slope_ms > 0.05 && fg.verify_slope_ms < 1.0);
        CHECK(fg.draft_ms > 0.1 && fg.draft_ms < 0.6);

        // Bad / NaN / non-positive timings are safely ignored.
        const auto before_nan = policy.cost(2, 4096);
        const double nan_val  = std::numeric_limits<double>::quiet_NaN();
        const double inf_val  = std::numeric_limits<double>::infinity();
        policy.observe_timing(2, 4096, nan_val, inf_val, 3, 3);
        policy.observe_timing(2, 4096, -5.0, 0.0, 3, 3);
        const auto after_nan = policy.cost(2, 4096);
        CHECK(after_nan.verify_base_ms == before_nan.verify_base_ms);
        CHECK(after_nan.verify_slope_ms == before_nan.verify_slope_ms);
        CHECK(after_nan.draft_ms == before_nan.draft_ms);

        // SpecPolicy standalone observe_acceptance + 3-arg choose_depth(batch, ctx, max_depth).
        SpecPolicy standalone;
        for (int i = 0; i < 40; ++i) standalone.observe_acceptance(4, 4);
        CHECK(standalone.choose_depth(1, 4096, 5) == 5);
        CHECK(standalone.choose_depth(2, 4096, 5) >= 4);
        CHECK(standalone.choose_depth(4, 4096, 5) >= 3);
    }

    // 4. Lookup EV gate: single-user (B=1) and batch-aware (B=2, 4, 8).
    {
        CHECK(choose_lookup(7, 0.30, 2, 0.6, 2).tokens == 0);
        CHECK(choose_lookup(7, 0.80, 2, 0.6, 2).tokens >= 4);
        CHECK(choose_lookup(7, 0.97, 2, 0.6, 2).tokens == 7);
        CHECK(choose_lookup(0, 0.97, 2, 0.6, 2).tokens == 0);
        // Better MTP acceptance raises the bar.
        CHECK(choose_lookup(7, 0.75, 3, 0.95, 3).tokens == 0);
        // With no MTP draft waiting, a weak proposal can still beat a plain step.
        CHECK(choose_lookup(7, 0.45, 0, 0.6, 2).tokens > 0);
        // Keep MTP drafts ready when the proposal will probably break off; skip at high p & deep
        // MTP where saving multiple draft passes outweighs next-round miss risk.
        CHECK(choose_lookup(7, 0.80, 2, 0.6, 2).draft_mtp);
        CHECK(!choose_lookup(7, 0.97, 4, 0.75, 4).draft_mtp);

        // Batch-aware choose_lookup_for_batch works cleanly for B > 1!
        SpecPolicy policy;
        // At B=4, 4K, depth=2, peers already run width 2: a strong lookup (p=0.90) fires without
        // stalling the other 3 users with a wasteful width-7 verify, and keeps MTP drafting on.
        const auto b4_4k = policy.choose_lookup_for_batch(
            4, 4096, /*available=*/7, /*lookup_p=*/0.90, /*ready=*/2, /*mtp_p=*/0.65,
            /*depth=*/2, /*other_drafts=*/2, /*match_len=*/10, /*sampled=*/false);
        CHECK(b4_4k.tokens >= 2 && b4_4k.tokens <= 4);
        CHECK(b4_4k.draft_mtp);

        // Weak lookup at B=4 loses cleanly to MTP.
        const auto b4_weak = policy.choose_lookup_for_batch(
            4, 4096, 7, 0.50, 2, 0.65, 2, 2, 8, false);
        CHECK(b4_weak.tokens == 0);

        // At B=2, 215K long context (where V0 dominates), strong lookup fires wide!
        const auto b2_215k = policy.choose_lookup_for_batch(
            2, 215000, 7, 0.95, 3, 0.65, 3, 3, 16, false);
        CHECK(b2_215k.tokens >= 5);

        // Match floor guard: short cold matches (<6 greedy, <8 sampled) don't displace ready MTP.
        CHECK(policy.choose_lookup_for_batch(1, 4096, 7, 0.70, 2, 0.60, 2, -1, 5, false).tokens == 0);
        CHECK(policy.choose_lookup_for_batch(1, 4096, 7, 0.80, 2, 0.60, 2, -1, 6, false).tokens >= 4);
        CHECK(policy.choose_lookup_for_batch(1, 4096, 7, 0.83, 2, 0.60, 2, -1, 7, true).tokens == 0);
        CHECK(policy.choose_lookup_for_batch(1, 4096, 7, 0.86, 2, 0.60, 2, -1, 8, true).tokens >= 5);
    }

    double first = 1.0;
    for (double p = 0.0; p < 1.0; p += 0.01) {
        const auto c = choose_lookup(7, p, 2, 0.6, 2);
        if (c.tokens > 0) {
            first = p;
            break;
        }
    }
    std::printf("[PASS] spec policy (kMaxDepth=5, EMA cost model, B>=1 lookup EV; lookup beats MTP-2 at 0.60 from p=%.2f)\n",
                first);
}
