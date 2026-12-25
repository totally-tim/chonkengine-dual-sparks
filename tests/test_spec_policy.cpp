// Host checks for the dynamic MTP draft depth policy, live EMA SpecPolicy cost model,
// batch-aware PromptLookup EV gate, and lossless SpecTree / Tree-4 (2+1) / SAM grafting helpers.
#include "engine/spec_policy.h"
#include "kernels/common/spec_tree.h"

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

    // 5. SpecPolicy v2: 10 fine batch buckets, d=0 at B>=8, cache_only EMA isolation,
    //    screened_head T=4->5 cliff, per-position acceptance decay, hysteresis, and slope probes.
    {
        static_assert(SpecPolicy::kBatchBuckets == 10);
        CHECK(SpecPolicy::batch_bucket_size(SpecPolicy::batch_bucket_index(3)) == 3);
        CHECK(SpecPolicy::batch_bucket_size(SpecPolicy::batch_bucket_index(6)) == 6);
        CHECK(SpecPolicy::batch_bucket_size(SpecPolicy::batch_bucket_index(12)) == 12);
        CHECK(SpecPolicy::batch_bucket_size(SpecPolicy::batch_bucket_index(24)) == 24);

        SpecPolicy policy;
        // At B = 8, low prose acceptance picks d = 0 (M=8, avoiding M=16 MoE/Q6 cliff!),
        // whereas high repetitive acceptance picks d >= 1.
        CHECK(policy.choose_depth(8, 4096, 0.35, 5) == 0);
        CHECK(policy.choose_depth(8, 4096, 0.78, 5) >= 1);
        CHECK(policy.choose_depth(16, 4096, 0.25, 5) == 0);
        // Explicit allow_zero on B=1 chooses d=0 only at near-zero acceptance.
        CHECK(policy.choose_depth(1, 4096, 0.05, 5, /*allow_zero=*/true) == 0);
        CHECK(policy.choose_depth(1, 4096, 0.40, 5, /*allow_zero=*/true) >= 1);

        // Observing drafted_depth == 0 updates cache_only_draft_ms WITHOUT polluting draft_ms!
        const double draft_before = policy.cost(8, 4096).draft_ms;
        for (int i = 0; i < 20; ++i) {
            policy.observe_timing(8, 4096, 18.5, 0.16, /*drafted_depth=*/0, /*verified_drafts=*/0);
        }
        CHECK(std::abs(policy.cost(8, 4096).draft_ms - draft_before) < 1e-9);
        CHECK(std::abs(policy.cost(8, 4096).cache_only_draft_ms - 0.16) < 0.03);

        // Legacy T=4->5 screened-head cliff penalizes M > 4 when screened_head_max_t == 4.
        SpecPolicy legacy_screen;
        legacy_screen.set_screened_head_max_t(4);
        CHECK(std::abs(legacy_screen.cost(1, 4096).cliff_ms(3) - 0.0) < 1e-9);
        CHECK(std::abs(legacy_screen.cost(1, 4096).cliff_ms(4) - kDefaultScreenedCliffMs) < 1e-9);
        // Right at the 3->4 boundary, the +0.61ms cliff keeps depth at 3 instead of jumping to 4.
        CHECK(policy.choose_depth(1, 4096, 0.74, 5) == 4);
        CHECK(legacy_screen.choose_depth(1, 4096, 0.74, 5) == 3);

        // Per-position acceptance decay: stream where pos 0 hits ~75% but pos 1/2 always miss
        // (simulating steep prose decay) -> a[0] > a[1] and expected_tokens_for(3) stays below
        // naive geometric p^k overestimate!
        DraftDepthPolicy steep(3);
        for (int i = 0; i < 32; ++i) {
            steep.observe((i % 4 == 0) ? 0 : 1, 3);  // pos 0: 24/32=0.75, pos 1: 0/24=0.0
        }
        CHECK(steep.acceptance_at(0) > 0.65);
        CHECK(steep.acceptance_at(1) < 0.20);
        CHECK(steep.optimal_depth(StepCostModel{}, 5) == 1);

        // Per-position tracker catches hard depth-2 cliff (pos 0 & 1 = 100%, pos 2 = 0%):
        // pooled p = 40/60 = 0.67 would falsely stay at d=3, while per-position drops to d=2!
        DraftDepthPolicy hard_cliff(3);
        for (int i = 0; i < 20; ++i) hard_cliff.observe(2, 3);
        CHECK(hard_cliff.acceptance_at(0) > 0.90);
        CHECK(hard_cliff.acceptance_at(1) > 0.90);
        CHECK(hard_cliff.acceptance_at(2) < 0.15);
        CHECK(policy.choose_depth(1, 4096, hard_cliff, 5) == 2);

        // Hysteresis holds current depth inside the 1% boundary band around the 2<->3 break-even
        // (p ~ 0.614), while switching immediately on a large batch jump (B=1 -> B=8).
        DraftDepthPolicy hold_2(2);
        DraftDepthPolicy hold_3(3);
        // Balanced 8-round pattern {0, 3, 0, 1, 3, 0, 1, 2} (pos0=20/32=0.625, pos1=12/20=0.60,
        // pos2=8/12=0.667) never spikes past the 1% hysteresis band around the 2<->3 break-even:
        // hold_2 stays at 2 AND hold_3 stays at 3 (zero boundary thrashing)!
        constexpr std::array<int, 8> kBoundaryPattern{0, 3, 0, 1, 3, 0, 1, 2};
        for (int i = 0; i < 32; ++i) {
            const int acc = kBoundaryPattern[static_cast<std::size_t>(i % 8)];
            hold_2.observe(std::min(acc, 2), 2);
            hold_3.observe(acc, 3);
        }
        CHECK(policy.choose_depth(1, 4096, hold_2, 5) == 2);
        CHECK(policy.choose_depth(1, 4096, hold_3, 5) == 3);
        DraftDepthPolicy weak_prose(2);
        for (int i = 0; i < 32; ++i) weak_prose.observe((i % 3 == 0) ? 1 : 0, 2);  // ~0.33
        CHECK(policy.choose_depth(8, 4096, weak_prose, 5) == 0);

        // Periodic width probe fires after 64 flat rounds so verify_slope_ms stays identifiable.
        SpecPolicy prober;
        for (int i = 0; i < 65; ++i) {
            prober.observe_timing(1, 4096, 14.65, 1.65, 3, 3);
        }
        const int probed = prober.maybe_probe_depth(1, 4096, 3, 5);
        CHECK(probed == 2 || probed == 4);
        // Immediately after probing, counter resets so next round stays on chosen depth.
        CHECK(prober.maybe_probe_depth(1, 4096, 3, 5) == 3);
    }

    // 6. SpecTree: Tree-4 (2+1), 0-KL q_0 topology selector, linear dist_slot, and SAM grafting.
    {
        using namespace chonkengine::kernels;

        // Tree-4 (2+1): [0:root, 1:a1, 2:a2, 3:b1], M=4, dist_slot=[0, 1, -1, -1].
        const std::int32_t br_a[2] = {101, 102};
        const std::int32_t br_b[1] = {201};
        const SpecTreeDesc t4 =
            spec_tree_make_depth1_top2(42, br_a, 2, br_b, 1, /*point_mass=*/false);
        CHECK(t4.num_nodes == 4);
        CHECK(t4.max_depth == 2);
        CHECK(t4.linear_depth == 2);
        CHECK(t4.num_children[0] == 2 && t4.children[0][0] == 1 && t4.children[0][1] == 3);
        CHECK(t4.num_children[1] == 1 && t4.children[1][0] == 2);
        CHECK(t4.dist_slot[0] == 0 && t4.dist_slot[1] == 1 && t4.dist_slot[2] == -1 &&
              t4.dist_slot[3] == -1);
        CHECK(t4.child_is_point_mass[0][0] == 0 && t4.child_is_point_mass[0][1] == 0);

        // 0-KL q_0 topology selector:
        CHECK(spec_tree_select_width_from_q0(SpecTreeMode::Off, 0.48f, 0.30f, 3, 7, true, true) == 0);
        // High-confidence token stays linear!
        CHECK(spec_tree_select_width_from_q0(SpecTreeMode::Auto, 0.85f, 0.08f, 3, 7, true, true) == 0);
        // Split-2 without T>=5 screened head selects Tree-4 (2+1) (M=4)!
        CHECK(spec_tree_select_width_from_q0(SpecTreeMode::Auto, 0.48f, 0.24f, 3, 7, true, false) == 4);
        // Flat prose (p1=0.35, p2=0.18) selects Tree-4 (2+1) even with T>=5 screened head!
        CHECK(spec_tree_select_width_from_q0(SpecTreeMode::Auto, 0.35f, 0.18f, 3, 7, true, true) == 4);
        // Strong split-2 with T>=5 screened head selects Tree-6 or Tree-7!
        CHECK(spec_tree_select_width_from_q0(SpecTreeMode::Auto, 0.48f, 0.23f, 3, 7, true, true) == 6);
        CHECK(spec_tree_select_width_from_q0(SpecTreeMode::Auto, 0.46f, 0.28f, 3, 7, true, true) == 7);
        // Respects max_nodes_allowed == 4 clamp!
        CHECK(spec_tree_select_width_from_q0(SpecTreeMode::Auto, 0.46f, 0.28f, 3, 4, true, true) == 4);

        // spec_tree_make_linear preserves dist_slot[i] = i for stochastic trees!
        const std::int32_t lin_drafts[3] = {10, 20, 30};
        SpecTreeDesc lin = spec_tree_make_linear(5, lin_drafts, 3, /*point_mass=*/false);
        CHECK(lin.num_nodes == 4);
        CHECK(lin.dist_slot[0] == 0 && lin.dist_slot[1] == 1 && lin.dist_slot[2] == 2 &&
              lin.dist_slot[3] == -1);

        // Hybrid SAM+MTP graft onto linear MTP chain at max_nodes=4:
        // Evicts lowest-priority leaf (30), keeps primary a1 (10) protected, grafts SAM [99]!
        const std::int32_t sam_diff[2] = {99, 100};
        SpecTreeDesc grafted_m4        = lin;
        spec_tree_graft_lookup(grafted_m4, sam_diff, 2, /*max_nodes=*/4,
                               /*protect_primary_child0=*/true);
        CHECK(grafted_m4.num_nodes == 4);
        CHECK(grafted_m4.num_children[0] == 2);
        CHECK(grafted_m4.tokens[grafted_m4.children[0][0]] == 10);   // primary MTP a1 preserved!
        CHECK(grafted_m4.child_is_point_mass[0][0] == 0);
        CHECK(grafted_m4.tokens[grafted_m4.children[0][1]] == 99);   // SAM branch grafted!
        CHECK(grafted_m4.child_is_point_mass[0][1] == 1);
        CHECK(grafted_m4.dist_slot[0] == 0);
        CHECK(grafted_m4.dist_slot[grafted_m4.children[0][1]] == -1);

        // Hybrid SAM+MTP graft when SAM agrees on prefix token 10 -> extends under node 1 (10)!
        const std::int32_t sam_agree[3] = {10, 88, 89};
        SpecTreeDesc grafted_agree      = lin;
        spec_tree_graft_lookup(grafted_agree, sam_agree, 3, /*max_nodes=*/6, true);
        CHECK(grafted_agree.num_nodes == 6);
        CHECK(grafted_agree.num_children[0] == 1);  // shared a1=10!
        const int a1_node = grafted_agree.children[0][0];
        CHECK(grafted_agree.num_children[a1_node] == 2);  // branches to MTP 20 and SAM 88->89!
        CHECK(grafted_agree.child_is_point_mass[a1_node][0] == 0);
        CHECK(grafted_agree.child_is_point_mass[a1_node][1] == 1);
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
