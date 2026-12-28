// Standalone CPU unit test suite for chonkengine::cache:
// - KvBlockAllocator (refcounts, O(1) free stack, atomic alloc_n, double-free guards)
// - ActiveSlotPool, GdnCheckpointPool, DFlashTipCache (leaf-only LRU, pinning, zero leak)
// - Multi-Session RadixTree (64-tok PageKey + vision hashes, Level-3 GDN checkpoints, mid-edge
//   split under active locks, state_cost eviction)
// - Continuous Batching Chunked-Prefill Scheduler (decode-priority interleaving, instant
//   cancellation, KV-pressure preemption safety, StepPlan binary round-trip)
//
// Validates all Scorecard Section 5.2 & 5.3 invariants on CPU with zero GPU dependency.

#include "cache/gdn_pool_allocator.h"
#include "cache/kv_allocator.h"
#include "cache/radix_tree.h"
#include "cache/scheduler.h"
#include "engine/pool_sizing.h"
#include "engine/vision_sideband.h"
#include "kernels/dsa/dsa_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace chonkengine;
using namespace chonkengine::cache;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

template <typename Fn>
void require_throws(Fn&& fn, const std::string& msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, "expected exception: " + msg);
}

// Deterministic synthetic token generator with distinct namespaces per session/turn.
std::vector<TokenId> make_tokens(std::uint32_t seed, std::size_t count) {
    std::vector<TokenId> out;
    out.reserve(count);
    std::uint64_t state = 0x9e3779b97f4a7c15ULL ^ (static_cast<std::uint64_t>(seed) * 0xbf58476dULL);
    for (std::size_t i = 0; i < count; ++i) {
        state += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= (z >> 31);
        // Keep away from EOS token (248044) so simulated tokens don't prematurely stop.
        out.push_back(static_cast<TokenId>(1 + (z % 200000ULL)));
    }
    return out;
}

// Helper: drives a single request through Scheduler from submission to completion, returning its
// CompletedRequestInfo and verifying StepPlan invariants on every step.
CompletedRequestInfo run_single_request_to_completion(Scheduler& sched, RequestSpec spec,
                                                      std::uint32_t tok_seed = 1000) {
    const std::uint64_t req_id = sched.submit_request(std::move(spec));
    std::uint32_t step_gen = 0;

    while (true) {
        StepPlan plan = sched.next_step();
        if (plan.kind == StepPlan::Kind::Idle) {
            break;
        }
        if (plan.kind == StepPlan::Kind::PrefillChunk) {
            PrefillChunkResult res;
            res.request_id = plan.prefill.request_id;
            if (plan.prefill.is_final_chunk) {
                res.first_generated_token = static_cast<TokenId>(10 + ((tok_seed + step_gen++) % 50000));
            }
            sched.finish_prefill_chunk(res);
        } else if (plan.kind == StepPlan::Kind::DecodeBatch) {
            std::vector<DecodeStepResult> results;
            results.reserve(plan.decode_entries.size());
            for (const auto& entry : plan.decode_entries) {
                DecodeStepResult r;
                r.request_id = entry.request_id;
                const int accept = std::min(entry.spec_width, 4);
                for (int k = 0; k < accept; ++k) {
                    r.accepted_tokens.push_back(
                        static_cast<TokenId>(10 + ((tok_seed + step_gen++) % 50000)));
                }
                results.push_back(std::move(r));
            }
            (void)sched.finish_decode_step(results);
        }
    }

    sched.validate_invariants();
    auto completed = sched.take_completed();
    for (auto& info : completed) {
        if (info.request_id == req_id) {
            return info;
        }
    }
    require(false, "request did not appear in take_completed()");
    return CompletedRequestInfo{};
}

// ---- Test 0: Allocator, Vision PageKey, and DFlashTipCache unit checks ----
void test_allocators_and_vision_keys() {
    KvBlockAllocator kv(16);
    kv.validate_invariants();
    require(kv.capacity_pages() == 16 && kv.free_pages() == 16 && kv.used_pages() == 0,
            "initial kv capacity");

    const std::int32_t p0 = kv.alloc_one();
    require(p0 == 0 && kv.ref_count(p0) == 1 && kv.used_pages() == 1, "alloc_one");
    kv.incref(p0);
    require(kv.ref_count(p0) == 2, "incref -> 2");
    require(!kv.decref(p0) && kv.ref_count(p0) == 1, "decref 2->1 does not free");
    require(kv.decref(p0) && kv.ref_count(p0) == 0 && kv.free_pages() == 16, "decref 1->0 frees");

    // Double-free & incref-of-free guards.
    require_throws([&] { kv.decref(p0); }, "double-free guard");
    require_throws([&] { kv.incref(p0); }, "incref on free page guard");
    require_throws([&] { kv.decref(-1); }, "negative page guard");
    require_throws([&] { kv.decref(16); }, "out-of-range page guard");

    // Atomic alloc_n failure leaves state untouched.
    std::vector<std::int32_t> pages;
    require(kv.alloc_n(10, pages) && pages.size() == 10 && kv.free_pages() == 6, "alloc_n(10)");
    require(!kv.alloc_n(7, pages) && pages.size() == 10 && kv.free_pages() == 6,
            "atomic alloc_n failure preserves out and free_pages");
    kv.decref_many(pages);
    require(kv.free_pages() == 16 && kv.used_pages() == 0, "decref_many frees all");
    kv.validate_invariants();

    // ActiveSlotPool & GdnCheckpointPool guards.
    ActiveSlotPool active(2);
    const std::int32_t s0 = active.alloc();
    const std::int32_t s1 = active.alloc();
    require(s0 >= 0 && s1 >= 0 && s0 != s1 && active.alloc() == -1, "active pool exhaustion");
    active.free(s0);
    require_throws([&] { active.free(s0); }, "active double-free");
    active.free(s1);
    active.validate_invariants();

    GdnCheckpointPool gdn(3);
    const std::int32_t c0 = gdn.alloc();
    gdn.free(c0);
    require_throws([&] { gdn.free(c0); }, "gdn double-free");
    gdn.validate_invariants();

    // DFlashTipCache LRU + pin + invalidate.
    DFlashTipCache tips(2);
    const std::int32_t t1 = tips.allocate_or_replace(100);
    const std::int32_t t2 = tips.allocate_or_replace(200);
    require(t1 >= 0 && t2 >= 0 && t1 != t2, "tip alloc 2");
    require(tips.lookup(100) == t1, "tip touch 100 -> 200 is now LRU");
    RadixNodeId evicted = kInvalidNodeId;
    const std::int32_t t3 = tips.allocate_or_replace(300, &evicted);
    require(evicted == 200 && t3 == t2, "tip LRU evicted 200");
    tips.pin(100);
    tips.pin(300);
    require(tips.allocate_or_replace(400) == -1, "all pinned returns -1");
    tips.unpin(100);
    tips.unpin(300);
    require(tips.invalidate(100) && tips.free_slots() == 1, "invalidate frees slot");
    require(tips.invalidate(300) && tips.used_slots() == 0, "invalidate remaining");
    tips.validate_invariants();

    // Vision-span PageKey disambiguation: identical 64 sentinel tokens with different image hashes
    // must not collide in RadixTree.
    KvBlockAllocator vkv(64);
    GdnCheckpointPool vgdn(16);
    RadixTree vtree(vkv, vgdn);

    std::vector<TokenId> vision_toks(64, 151655);  // image pad sentinel tokens
    std::vector<std::pair<TokenId, std::uint64_t>> img_a_pairs, img_b_pairs;
    for (int i = 0; i < 64; ++i) {
        img_a_pairs.emplace_back(151655, 0xAAAA111122223333ULL);
        img_b_pairs.emplace_back(151655, 0xBBBB444455556666ULL);
    }
    const PageKey ka = PageKey::make_with_vision_spans(img_a_pairs);
    const PageKey kb = PageKey::make_with_vision_spans(img_b_pairs);
    require(!(ka == kb) && ka.vision_hash != kb.vision_hash,
            "vision PageKeys with different image hashes must differ");

    std::vector<std::int32_t> pa, pb;
    require(vkv.alloc_n(1, pa) && vkv.alloc_n(1, pb), "alloc vision kv pages");
    const std::uint64_t vh_a[1] = {ka.vision_hash};
    const std::uint64_t vh_b[1] = {kb.vision_hash};
    const RadixNodeId na = vtree.insert_or_attach(vtree.root_id(), vision_toks, pa, vgdn.alloc(), vh_a);
    const RadixNodeId nb = vtree.insert_or_attach(vtree.root_id(), vision_toks, pb, vgdn.alloc(), vh_b);
    require(na != nb, "distinct vision images create distinct Radix branches");

    auto ma = vtree.match_prefix(vision_toks, vh_a);
    require(ma.locked_node_id == na && ma.matched_tokens == 64, "vision image A matches A");
    vtree.unlock_path(ma.locked_node_id);

    auto mb = vtree.match_prefix(vision_toks, vh_b);
    require(mb.locked_node_id == nb && mb.matched_tokens == 64, "vision image B matches B");
    vtree.unlock_path(mb.locked_node_id);

    auto mtext = vtree.match_prefix(vision_toks);  // vision_hash = 0
    require(mtext.matched_tokens == 0, "text-only query must not match vision node");

    vkv.decref_many(pa);
    vkv.decref_many(pb);
    vtree.validate_invariants();
    std::cout << "  [PASS] Test 0: Allocators, DFlashTipCache, and Vision PageKeys\n";
}

// ---- Test 1: 8 alternating agent sessions (16K-32K tokens, 4 turns with diverging tails) ----
void test_1_eight_alternating_agent_sessions() {
    // 8 sessions * ~32K tokens = ~256K tokens = 4,096 pages; give comfortable capacity (8192 pages,
    // 1024 GDN checkpoint slots) like a TP=2 DGX Spark pool.
    constexpr std::size_t kKvPages = 8192;
    constexpr std::size_t kGdnSlots = 1024;
    KvBlockAllocator kv(kKvPages);
    ActiveSlotPool active(32);
    GdnCheckpointPool gdn(kGdnSlots);
    DFlashTipCache tips(64);
    RadixTree tree(kv, gdn, &tips, /*checkpoint_interval_tokens=*/1024);

    SchedulerConfig cfg;
    cfg.prefill_chunk_size = 1024;
    cfg.checkpoint_interval = 1024;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);

    // Subtest 1A: 8 completely independent sessions (16K..32K distinct contexts, zero shared prefix)
    // seeded on Turn 0, then 4 alternating multi-turn exchanges (S0..S7 x 4 = 32 turns) with
    // diverging tails. Assert aggregate follow-up cache hit rate > 95% and zero thrashing.
    std::vector<std::vector<TokenId>> sessions(8);
    for (std::size_t s = 0; s < 8; ++s) {
        // 16K, 18K, 20K, 22K, 24K, 26K, 28K, 30K tokens (non-aligned tails too)
        const std::size_t base_len = 16384 + s * 2048 + 37;
        sessions[s] = make_tokens(static_cast<std::uint32_t>(100 + s), base_len);

        RequestSpec seed;
        seed.prompt_tokens = sessions[s];
        seed.max_new_tokens = 64;  // Generates 64 tokens per turn
        auto done = run_single_request_to_completion(sched, std::move(seed),
                                                     static_cast<std::uint32_t>(500 + s));
        // Append generated reply to session history.
        sessions[s].insert(sessions[s].end(), done.generated_tokens.begin(),
                           done.generated_tokens.end());
    }

    // Reset metrics after initial Turn-0 seeding to measure steady-state 4-turn alternating traffic.
    tree.reset_metrics();

    for (int turn = 1; turn <= 4; ++turn) {
        for (std::size_t s = 0; s < 8; ++s) {
            // Add a diverging user follow-up (~200 tokens) to this session's transcript.
            auto user_msg =
                make_tokens(static_cast<std::uint32_t>(2000 + turn * 100 + s), 200);
            sessions[s].insert(sessions[s].end(), user_msg.begin(), user_msg.end());

            RequestSpec req;
            req.prompt_tokens = sessions[s];
            req.max_new_tokens = 64;
            auto done = run_single_request_to_completion(
                sched, std::move(req), static_cast<std::uint32_t>(3000 + turn * 100 + s));

            const double turn_hit = static_cast<double>(done.matched_prefix_tokens) /
                                    static_cast<double>(done.prompt_tokens);
            require(turn_hit > 0.95,
                    "Session " + std::to_string(s) + " turn " + std::to_string(turn) +
                        " hit rate too low: " + std::to_string(turn_hit));

            sessions[s].insert(sessions[s].end(), done.generated_tokens.begin(),
                               done.generated_tokens.end());
        }
    }

    const RadixMetrics m1a = tree.metrics();
    require(m1a.cache_hit_rate() > 0.95,
            "Test 1A aggregate hit rate expected > 0.95, got " +
                std::to_string(m1a.cache_hit_rate()));
    require(m1a.evicted_tokens_total == 0 && m1a.evicted_gdn_slots_total == 0,
            "Test 1A expected zero thrashing / zero evictions");
    require(active.used_slots() == 0 && tree.all_locks_released(),
            "Test 1A clean drain");
    sched.validate_invariants();

    // Subtest 1B: 8 sessions sharing a 16K system prompt + diverging 2K..16K tails over 4
    // alternating turns, including cold start in aggregate hit rate -> still > 95%.
    KvBlockAllocator kv2(kKvPages);
    ActiveSlotPool active2(32);
    GdnCheckpointPool gdn2(kGdnSlots);
    DFlashTipCache tips2(64);
    RadixTree tree2(kv2, gdn2, &tips2, 1024);
    Scheduler sched2(cfg, kv2, active2, gdn2, tips2, tree2);

    const auto shared_sys = make_tokens(9999, 16384);
    std::vector<std::vector<TokenId>> shared_sessions(8);
    for (std::size_t s = 0; s < 8; ++s) {
        shared_sessions[s] = shared_sys;
        auto tail = make_tokens(static_cast<std::uint32_t>(7000 + s), 192);
        shared_sessions[s].insert(shared_sessions[s].end(), tail.begin(), tail.end());
    }
    for (int turn = 0; turn < 4; ++turn) {
        for (std::size_t s = 0; s < 8; ++s) {
            if (turn > 0) {
                auto delta = make_tokens(static_cast<std::uint32_t>(8000 + turn * 16 + s), 160);
                shared_sessions[s].insert(shared_sessions[s].end(), delta.begin(), delta.end());
            }
            RequestSpec req;
            req.prompt_tokens = shared_sessions[s];
            req.max_new_tokens = 32;
            auto done = run_single_request_to_completion(
                sched2, std::move(req), static_cast<std::uint32_t>(9000 + turn * 16 + s));
            shared_sessions[s].insert(shared_sessions[s].end(), done.generated_tokens.begin(),
                                      done.generated_tokens.end());
        }
    }
    const RadixMetrics m1b = tree2.metrics();
    require(m1b.cache_hit_rate() > 0.95,
            "Test 1B (cold-start included) hit rate expected > 0.95, got " +
                std::to_string(m1b.cache_hit_rate()));
    require(m1b.evicted_tokens_total == 0 && m1b.evicted_gdn_slots_total == 0,
            "Test 1B zero thrashing");
    sched2.validate_invariants();

    std::cout << std::fixed << std::setprecision(2)
              << "  [PASS] Test 1: 8 alternating agent sessions (16K-32K, 4 turns) -> "
              << "1A hit=" << (m1a.cache_hit_rate() * 100.0) << "%, "
              << "1B hit=" << (m1b.cache_hit_rate() * 100.0) << "%, evictions=0\n";
}

// ---- Test 2: Branching probe (12,840-token seed -> 1st branching call > 99% hit) ----
void test_2_branching_probe() {
    KvBlockAllocator kv(1024);
    ActiveSlotPool active(8);
    GdnCheckpointPool gdn(128);
    DFlashTipCache tips(16);
    RadixTree tree(kv, gdn, &tips, /*checkpoint_interval_tokens=*/1024);

    SchedulerConfig cfg;
    cfg.prefill_chunk_size = 1024;
    cfg.checkpoint_interval = 1024;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);

    // Seed with 12,840 tokens (200 * 64 + 40). Scheduler must split the tail at 12,800 so a
    // prompt-end aligned GDN checkpoint exists at 12,800.
    const auto seed_prompt = make_tokens(4242, 12840);
    {
        RequestSpec seed;
        seed.prompt_tokens = seed_prompt;
        seed.max_new_tokens = 16;
        auto done = run_single_request_to_completion(sched, std::move(seed), 10);
        require(done.matched_prefix_tokens == 0, "seed should be cold");
    }

    // 1st branching call: same 12,800-token prefix + diverging last 40 tokens (total 12,840).
    auto branch_prompt = seed_prompt;
    auto branch_tail = make_tokens(99999, 40);
    std::copy(branch_tail.begin(), branch_tail.end(), branch_prompt.begin() + 12800);

    RequestSpec branch;
    branch.prompt_tokens = branch_prompt;
    branch.max_new_tokens = 16;
    auto branch_done = run_single_request_to_completion(sched, std::move(branch), 20);

    const double hit_rate = static_cast<double>(branch_done.matched_prefix_tokens) /
                            static_cast<double>(branch_done.prompt_tokens);
    require(branch_done.matched_prefix_tokens == 12800,
            "expected exact 12800 matched tokens, got " +
                std::to_string(branch_done.matched_prefix_tokens));
    require(hit_rate > 0.99,
            "expected branching hit rate > 99%, got " + std::to_string(hit_rate));

    // 2nd branching call: diverges 30 tokens before aligned_prompt_end (replacing final 70 tokens).
    // Without the phantom A-64 split on L % 64 != 0, it hits the nearest interval checkpoint
    // (12288 = 95.7%) cleanly without extra prefill splits on non-aligned prompts.
    auto branch2_prompt = seed_prompt;
    auto branch2_tail = make_tokens(88888, 70);
    std::copy(branch2_tail.begin(), branch2_tail.end(), branch2_prompt.begin() + 12770);
    RequestSpec branch2;
    branch2.prompt_tokens = branch2_prompt;
    branch2.max_new_tokens = 16;
    auto branch2_done = run_single_request_to_completion(sched, std::move(branch2), 21);
    require(branch2_done.matched_prefix_tokens == 12288,
            "expected interval checkpoint 12288 on divergent probe (no phantom A-64 split), got " +
                std::to_string(branch2_done.matched_prefix_tokens));

    sched.validate_invariants();
    std::cout << std::fixed << std::setprecision(2)
              << "  [PASS] Test 2: Branching probe (12,840 seed) -> matched="
              << branch_done.matched_prefix_tokens << "/12840 (" << (hit_rate * 100.0)
              << "%), A-64 matched=" << branch2_done.matched_prefix_tokens << "/12840 ("
              << (100.0 * double(branch2_done.matched_prefix_tokens) / 12840.0) << "%)\n";
}

// ---- Test 3: Mid-prompt divergence (12,564 tokens: 50% and 90% divergence) ----
void test_3_mid_prompt_divergence() {
    auto run_for_interval = [](int ckpt_interval) {
        KvBlockAllocator kv(2048);
        ActiveSlotPool active(8);
        GdnCheckpointPool gdn(256);
        DFlashTipCache tips(16);
        RadixTree tree(kv, gdn, &tips, static_cast<std::uint32_t>(ckpt_interval));

        SchedulerConfig cfg;
        cfg.prefill_chunk_size = 1024;
        cfg.checkpoint_interval = ckpt_interval;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        constexpr std::size_t kPromptLen = 12564;
        const auto seed_prompt = make_tokens(31415, kPromptLen);
        {
            RequestSpec seed;
            seed.prompt_tokens = seed_prompt;
            seed.max_new_tokens = 8;
            (void)run_single_request_to_completion(sched, std::move(seed), 1);
        }

        // 50% divergence (diverge at token 6282).
        auto p50 = seed_prompt;
        const std::size_t div50 = kPromptLen / 2;  // 6282
        auto tail50 = make_tokens(50505, kPromptLen - div50);
        std::copy(tail50.begin(), tail50.end(), p50.begin() + static_cast<std::ptrdiff_t>(div50));
        RequestSpec req50;
        req50.prompt_tokens = p50;
        req50.max_new_tokens = 8;
        auto done50 = run_single_request_to_completion(sched, std::move(req50), 2);
        const double hit50 = static_cast<double>(done50.matched_prefix_tokens) /
                             static_cast<double>(kPromptLen);
        require(hit50 >= 0.489,
                "50% divergence (interval=" + std::to_string(ckpt_interval) +
                    ") expected >= 48.9%, got " + std::to_string(hit50 * 100.0) + "%");

        // 90% divergence (diverge at token 11307).
        auto p90 = seed_prompt;
        const std::size_t div90 = (kPromptLen * 9) / 10;  // 11307
        auto tail90 = make_tokens(90909, kPromptLen - div90);
        std::copy(tail90.begin(), tail90.end(), p90.begin() + static_cast<std::ptrdiff_t>(div90));
        RequestSpec req90;
        req90.prompt_tokens = p90;
        req90.max_new_tokens = 8;
        auto done90 = run_single_request_to_completion(sched, std::move(req90), 3);
        const double hit90 = static_cast<double>(done90.matched_prefix_tokens) /
                             static_cast<double>(kPromptLen);
        require(hit90 >= 0.815,
                "90% divergence (interval=" + std::to_string(ckpt_interval) +
                    ") expected >= 81.5%, got " + std::to_string(hit90 * 100.0) + "%");

        sched.validate_invariants();
        return std::pair<double, double>{hit50, hit90};
    };

    const auto [h50_1024, h90_1024] = run_for_interval(1024);
    const auto [h50_2048, h90_2048] = run_for_interval(2048);

    // Also test mid-edge split while the original branch is still actively locked.
    {
        KvBlockAllocator kv(128);
        GdnCheckpointPool gdn(16);
        RadixTree tree(kv, gdn, nullptr, 1024);

        const auto toks_a = make_tokens(111, 256);  // 4 pages on one compressed edge
        std::vector<std::int32_t> pages_a;
        require(kv.alloc_n(4, pages_a), "alloc pages_a");
        const std::int32_t ckpt_a = gdn.alloc();
        const RadixNodeId node_a =
            tree.insert_or_attach(tree.root_id(), toks_a, pages_a, ckpt_a);
        kv.decref_many(pages_a);

        // Lock node_a via match_prefix.
        auto match_a = tree.match_prefix(toks_a);
        require(match_a.locked_node_id == node_a && match_a.matched_tokens == 256,
                "match_a locked");

        // Insert branch B diverging after page 2 (128 tokens) -> triggers mid-edge split while
        // node_a is locked.
        auto toks_b = toks_a;
        auto diff = make_tokens(222, 128);
        std::copy(diff.begin(), diff.end(), toks_b.begin() + 128);
        std::vector<std::int32_t> pages_b;
        require(kv.alloc_n(4, pages_b), "alloc pages_b");
        const std::int32_t ckpt_b = gdn.alloc();
        const RadixNodeId node_b =
            tree.insert_or_attach(tree.root_id(), toks_b, pages_b, ckpt_b);
        kv.decref_many(pages_b);

        require(node_b != node_a, "split created distinct branch");
        tree.validate_invariants();  // Verifies split inherited lock_ref == 1.

        // Unlock node_a cleanly -> all locks must return to 0.
        tree.unlock_path(match_a.locked_node_id);
        require(tree.all_locks_released(), "all locks released after split + unlock");
        tree.validate_invariants();

        // Both branch A and branch B must still match 256 tokens with their original checkpoints.
        auto m_a2 = tree.match_prefix(toks_a);
        require(m_a2.matched_tokens == 256 && m_a2.gdn_ckpt_slot == ckpt_a,
                "branch A intact after split");
        tree.unlock_path(m_a2.locked_node_id);

        auto m_b2 = tree.match_prefix(toks_b);
        require(m_b2.matched_tokens == 256 && m_b2.gdn_ckpt_slot == ckpt_b,
                "branch B intact after split");
        tree.unlock_path(m_b2.locked_node_id);
        tree.validate_invariants();
    }

    std::cout << std::fixed << std::setprecision(2)
              << "  [PASS] Test 3: Mid-prompt divergence (12,564 toks) -> "
              << "interval=1024: 50%=" << (h50_1024 * 100.0) << "%, 90%=" << (h90_1024 * 100.0)
              << "%; interval=2048: 50%=" << (h50_2048 * 100.0) << "%, 90%=" << (h90_2048 * 100.0)
              << "% (+ locked mid-edge split ok)\n";
}

// ---- Test 4: state_cost eviction (deep 32K tips vs cheap interior checkpoints + locked nodes) ----
void test_4_state_cost_eviction() {
    // 2 sessions * 32 chunks (32,768 tokens each at 1024 interval) = 64 checkpoints total.
    // Set GDN checkpoint pool capacity to exactly 64 so pool is 100% full.
    constexpr std::size_t kChunksPerSession = 32;  // 32 * 1024 = 32,768 tokens
    constexpr std::size_t kSessions = 2;
    constexpr std::size_t kTotalCkpts = kSessions * kChunksPerSession;  // 64
    constexpr std::size_t kTotalPages = kSessions * kChunksPerSession * (1024 / kPageSize);  // 1024

    KvBlockAllocator kv(kTotalPages + 64);
    GdnCheckpointPool gdn(kTotalCkpts);
    DFlashTipCache tips(8);
    RadixTree tree(kv, gdn, &tips, 1024);

    std::vector<std::vector<TokenId>> sess_tokens(kSessions);
    std::vector<RadixNodeId> tip_nodes(kSessions, kInvalidNodeId);
    std::vector<std::vector<RadixNodeId>> interior_nodes(kSessions);

    for (std::size_t s = 0; s < kSessions; ++s) {
        sess_tokens[s] = make_tokens(static_cast<std::uint32_t>(5000 + s),
                                     kChunksPerSession * 1024);
        RadixNodeId parent = tree.root_id();
        for (std::size_t c = 0; c < kChunksPerSession; ++c) {
            std::vector<std::int32_t> pages;
            require(kv.alloc_n(1024 / kPageSize, pages), "alloc chunk pages");
            const std::int32_t ckpt = gdn.alloc();
            require(ckpt >= 0, "alloc gdn slot");
            const auto seg = std::span<const TokenId>(sess_tokens[s]).subspan(c * 1024, 1024);
            parent = tree.insert_or_attach(parent, seg, pages, ckpt);
            kv.decref_many(pages);
            if (c + 1 < kChunksPerSession) {
                interior_nodes[s].push_back(parent);
            } else {
                tip_nodes[s] = parent;
            }
        }
    }

    require(gdn.free_slots() == 0 && gdn.used_slots() == kTotalCkpts, "GDN pool 100% full");
    const std::size_t kv_used_before = kv.used_pages();

    // Lock session 0's oldest interior node (depth 1024) so eviction must not touch it.
    const RadixNodeId locked_interior = interior_nodes[0][0];
    tree.lock_path(locked_interior);

    // Evict 20 GDN checkpoints: must drop cheap interior checkpoints first, keep both deep 32K
    // tips intact, keep all interior KV pages intact, and never evict the locked node.
    const std::size_t freed = tree.evict_gdn_checkpoints(20);
    require(freed == 20 && gdn.free_slots() == 20, "evicted exactly 20 GDN slots");
    require(tree.find_node(locked_interior) != nullptr &&
                tree.find_node(locked_interior)->has_checkpoint(),
            "locked interior checkpoint must NEVER be evicted");

    // Both deep 32K tips must survive and remain 100% matchable at full 32,768 depth.
    for (std::size_t s = 0; s < kSessions; ++s) {
        const RadixNode* tip = tree.find_node(tip_nodes[s]);
        require(tip != nullptr && tip->has_checkpoint() && tip->depth_tokens == 32768,
                "deep 32K tip must survive interior eviction");
    }
    // Interior checkpoint eviction must keep KV pages intact so 32K descendants remain reachable.
    require(kv.used_pages() == kv_used_before,
            "interior GDN eviction must preserve KV pages for descendants");

    // Verify both 32K sessions still match 100% (32,768 tokens) after interior eviction.
    for (std::size_t s = 0; s < kSessions; ++s) {
        auto m = tree.match_prefix(sess_tokens[s]);
        require(m.matched_tokens == 32768 && m.matched_kv_pages.size() == 512,
                "32K session must still match completely after interior checkpoint eviction");
        tree.unlock_path(m.locked_node_id);
    }

    // Unlock the locked interior node, then evict all checkpoints -> leaf checkpoint eviction must
    // cascade-evict unshared KV pages and unlocked checkpointless ancestor chains.
    tree.unlock_path(locked_interior);
    tree.evict_gdn_checkpoints(kTotalCkpts);
    require(gdn.used_slots() == 0, "all GDN slots evicted");
    require(kv.used_pages() == 0, "leaf GDN eviction cascaded to free all unreachable KV pages");
    require(tree.cached_node_count() == 0, "cascade removed all unreachable nodes");
    tree.validate_invariants();
    kv.validate_invariants();
    gdn.validate_invariants();

    // Also test evict_kv_pages ordering: shallow old leaf evicted before deep fresh leaf.
    {
        auto shallow = make_tokens(777, 1024);   // 16 pages, depth 1024 (older)
        auto deep = make_tokens(888, 4096);      // 64 pages, depth 4096 (newer)
        std::vector<std::int32_t> ps, pd;
        require(kv.alloc_n(16, ps) && kv.alloc_n(64, pd), "alloc kv eviction test");
        const RadixNodeId ns = tree.insert_or_attach(tree.root_id(), shallow, ps, gdn.alloc());
        const RadixNodeId nd = tree.insert_or_attach(tree.root_id(), deep, pd, gdn.alloc());
        kv.decref_many(ps);
        kv.decref_many(pd);

        const std::size_t target = kv.free_pages() + 16;
        const std::size_t gained = tree.evict_kv_pages(target);
        require(gained == 16, "evicted 16 pages");
        require(tree.find_node(ns) == nullptr, "old shallow leaf evicted first");
        require(tree.find_node(nd) != nullptr, "fresh deep leaf preserved");
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0, "clean teardown");
        tree.validate_invariants();
    }

    std::cout << "  [PASS] Test 4: state_cost eviction (interior thinned before 32K tips, "
                 "KV preserved for descendants, locked protected, leaf cascade clean)\n";
}

// ---- Test 5: Mixed 128K cold prefill + 6 concurrent decode streams ----
void test_5_mixed_128k_prefill_and_6_decodes() {
    // 128K prompt = 2048 pages + 6 decode streams (~500 tokens each) -> 4096 pages comfortable.
    KvBlockAllocator kv(4096);
    ActiveSlotPool active(32);
    GdnCheckpointPool gdn(512);
    DFlashTipCache tips(64);
    RadixTree tree(kv, gdn, &tips, 1024);

    SchedulerConfig cfg;
    cfg.prefill_chunk_size = 1024;
    cfg.checkpoint_interval = 1024;
    cfg.decode_priority_ratio = 2;
    cfg.default_spec_width = 8;
    cfg.high_batch_spec_width = 4;
    cfg.high_batch_threshold = 12;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);

    // Launch 6 concurrent decode streams with short prompts (256 tokens) and long outputs (2000).
    for (int i = 0; i < 6; ++i) {
        RequestSpec r;
        r.prompt_tokens = make_tokens(static_cast<std::uint32_t>(100 + i), 256);
        r.max_new_tokens = 2000;
        sched.submit_request(std::move(r));
    }

    // Finish short prefills so all 6 streams are actively decoding.
    std::uint32_t tok_ctr = 1;
    while (sched.decoding_count() < 6) {
        StepPlan plan = sched.next_step();
        if (plan.kind == StepPlan::Kind::PrefillChunk) {
            PrefillChunkResult res;
            res.request_id = plan.prefill.request_id;
            if (plan.prefill.is_final_chunk) {
                res.first_generated_token = static_cast<TokenId>(100 + (tok_ctr++ % 10000));
            }
            sched.finish_prefill_chunk(res);
        } else if (plan.kind == StepPlan::Kind::PrefillBatch) {
            std::vector<PrefillChunkResult> pcrs;
            pcrs.reserve(plan.prefill_batch.size());
            for (const auto& pf : plan.prefill_batch) {
                PrefillChunkResult res;
                res.request_id = pf.request_id;
                if (pf.is_final_chunk) {
                    res.first_generated_token = static_cast<TokenId>(100 + (tok_ctr++ % 10000));
                }
                pcrs.push_back(std::move(res));
            }
            sched.finish_prefill_batch(pcrs);
        } else if (plan.kind == StepPlan::Kind::DecodeBatch) {
            std::vector<DecodeStepResult> dr;
            for (const auto& e : plan.decode_entries) {
                dr.push_back(DecodeStepResult{e.request_id, {static_cast<TokenId>(100 + tok_ctr++)},
                                              false});
            }
            (void)sched.finish_decode_step(dr);
        }
    }
    require(sched.decoding_count() == 6 && sched.prefilling_count() == 0,
            "all 6 decode streams active");

    // Now submit a 128K (131,072-token) cold prompt.
    RequestSpec cold128k;
    cold128k.prompt_tokens = make_tokens(128000, 131072);
    cold128k.max_new_tokens = 16;
    const std::uint64_t cold_id = sched.submit_request(std::move(cold128k));

    int prefill_chunks = 0;
    int decode_batches_during_prefill = 0;
    int consecutive_prefills = 0;
    int max_consecutive_prefills = 0;
    int decodes_since_last_prefill = 0;
    std::unordered_map<std::uint64_t, int> decode_progress;
    bool cold_prefill_done = false;

    while (!cold_prefill_done) {
        StepPlan plan = sched.next_step();
        require(plan.kind != StepPlan::Kind::Idle, "must not idle during active mixed workload");

        if (plan.kind == StepPlan::Kind::PrefillChunk) {
            require(plan.prefill.request_id == cold_id, "prefill should be the 128K request");
            require(plan.prefill.tokens.size() <= 1024,
                    "prefill chunk size must be <= 1024, got " +
                        std::to_string(plan.prefill.tokens.size()));
            if (prefill_chunks > 0) {
                require(decodes_since_last_prefill == cfg.decode_priority_ratio,
                        "expected exactly decode_priority_ratio=2 decode batches between every "
                        "prefill chunk, got " +
                            std::to_string(decodes_since_last_prefill));
            }
            ++prefill_chunks;
            ++consecutive_prefills;
            max_consecutive_prefills = std::max(max_consecutive_prefills, consecutive_prefills);
            decodes_since_last_prefill = 0;

            PrefillChunkResult res;
            res.request_id = plan.prefill.request_id;
            if (plan.prefill.is_final_chunk) {
                res.first_generated_token = static_cast<TokenId>(555);
                cold_prefill_done = true;
            }
            sched.finish_prefill_chunk(res);
        } else if (plan.kind == StepPlan::Kind::DecodeBatch) {
            require(plan.decode_entries.size() == 6, "all 6 decode streams should step together");
            for (const auto& e : plan.decode_entries) {
                require(e.spec_width <= cfg.default_spec_width && e.spec_width >= 1,
                        "spec width in valid range for batch=6");
                ++decode_progress[e.request_id];
            }
            ++decode_batches_during_prefill;
            ++decodes_since_last_prefill;
            consecutive_prefills = 0;

            std::vector<DecodeStepResult> dr;
            for (const auto& e : plan.decode_entries) {
                dr.push_back(
                    DecodeStepResult{e.request_id, {static_cast<TokenId>(200 + (tok_ctr++ % 5000))},
                                     false});
            }
            (void)sched.finish_decode_step(dr);
        }
    }

    require(prefill_chunks == 128,
            "128K / 1024 with in-pass A-64 checkpoint expected 128 chunks, got " +
                std::to_string(prefill_chunks));
    require(max_consecutive_prefills == 1, "zero decode starvation: never >1 consecutive prefill");
    require(decode_batches_during_prefill == 256,
            "expected 256 decode batches interleaved across 128 prefill chunks, got " +
                std::to_string(decode_batches_during_prefill));
    for (const auto& [id, count] : decode_progress) {
        require(count == 256, "every decode stream must make equal progress (256 steps)");
    }

    // Verify Short-Prompt Fast Admission (<= 256 tokens): while 7 decode streams are active,
    // submit 6 short 64-token prompts -> all 6 must pack into one PrefillBatch immediately before
    // any decode step.
    for (int i = 0; i < 6; ++i) {
        RequestSpec r;
        r.prompt_tokens = make_tokens(static_cast<std::uint32_t>(900 + i), 64);
        r.max_new_tokens = 100;
        sched.submit_request(std::move(r));
    }
    {
        StepPlan plan = sched.next_step();
        require(plan.kind == StepPlan::Kind::PrefillBatch && plan.prefill_batch.size() == 6,
                "6 short 64-token prompts must pack into ONE PrefillBatch immediately before decode");
        std::vector<PrefillChunkResult> pcrs;
        pcrs.reserve(plan.prefill_batch.size());
        for (const auto& pf : plan.prefill_batch) {
            require(pf.is_final_chunk, "packed short prompt must be final chunk");
            pcrs.push_back(PrefillChunkResult{pf.request_id, 777});
        }
        sched.finish_prefill_batch(pcrs);
    }
    require(sched.decoding_count() == 13,
            "all 6 short prompts joined decode batch immediately in 1 step (total 13)");

    // Verify adaptive speculative width drop at high_batch_threshold (12) on the very next decode.
    bool observed_high_batch_width = false;
    {
        StepPlan plan = sched.next_step();
        require(plan.kind == StepPlan::Kind::DecodeBatch &&
                    plan.decode_entries.size() >= static_cast<std::size_t>(cfg.high_batch_threshold),
                "expected high-batch decode step with >= 12 active streams");
        for (const auto& e : plan.decode_entries) {
            require(e.spec_width <= cfg.high_batch_spec_width,
                    "high-batch spec_width must drop to <= 4");
        }
        observed_high_batch_width = true;
        std::vector<DecodeStepResult> dr;
        for (const auto& e : plan.decode_entries) {
            dr.push_back(DecodeStepResult{e.request_id, {static_cast<TokenId>(333)}, false});
        }
        (void)sched.finish_decode_step(dr);
    }
    require(observed_high_batch_width, "must observe adaptive spec_width drop at batch >= 12");

    // Cancel all remaining streams and drain cleanly.
    for (std::uint64_t id = 1; id <= 20; ++id) {
        (void)sched.cancel_request(id);
    }
    StepPlan drain_plan = sched.next_step();
    require(drain_plan.kind == StepPlan::Kind::Idle, "drained cleanly after cancel");
    sched.validate_invariants();

    std::cout << "  [PASS] Test 5: Mixed 128K cold prefill (128x1024 chunks) + 6 decode streams -> "
              << decode_batches_during_prefill
              << " interleaved decode batches, max_consec_prefill=1, adaptive spec_width=8->4\n";
}

// ---- Test 6: Cancellation (waiting / prefill / decode) & Preemption leak check ----
void test_6_cancellation_and_preemption_leak_check() {
    // Part A: Cancellation mid-waiting, mid-prefill (preserving committed chunks), mid-decode.
    {
        KvBlockAllocator kv(512);
        ActiveSlotPool active(8);
        GdnCheckpointPool gdn(64);
        DFlashTipCache tips(16);
        RadixTree tree(kv, gdn, &tips, 1024);

        SchedulerConfig cfg;
        cfg.max_running = 2;
        cfg.prefill_chunk_size = 1024;
        cfg.checkpoint_interval = 1024;
        cfg.short_prefill_threshold = 0;  // Strict FIFO order for mid-prefill R1 cancellation test.
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        // R1: 4096-tok prompt (will cancel mid-prefill after 2 chunks = 2048 committed tokens).
        const auto p1 = make_tokens(601, 4096);
        RequestSpec spec1;
        spec1.prompt_tokens = p1;
        spec1.max_new_tokens = 32;
        const std::uint64_t r1 = sched.submit_request(std::move(spec1));
        // R2: 128-tok prompt (will enter decode, then cancel mid-decode).
        const auto p2 = make_tokens(602, 128);
        RequestSpec spec2;
        spec2.prompt_tokens = p2;
        spec2.max_new_tokens = 64;
        const std::uint64_t r2 = sched.submit_request(std::move(spec2));
        // R3: waiting (max_running = 2, will cancel while still waiting).
        const auto p3 = make_tokens(603, 128);
        RequestSpec spec3;
        spec3.prompt_tokens = p3;
        spec3.max_new_tokens = 32;
        const std::uint64_t r3 = sched.submit_request(std::move(spec3));

        // Step 1: admits R1 & R2; R3 stays waiting. Cancel R3 immediately while waiting.
        StepPlan s1 = sched.next_step();  // R1 chunk 0 [0..1024)
        require(sched.waiting_count() == 1, "R3 waiting");
        require(sched.cancel_request(r3), "cancel waiting R3");
        require(sched.waiting_count() == 0, "R3 immediately removed from waiting_");
        sched.finish_prefill_chunk(PrefillChunkResult{s1.prefill.request_id, std::nullopt});

        // Step 2: R1 chunk 1 [1024..2048) -> cancel R1 while in-flight.
        StepPlan s2 = sched.next_step();
        require(s2.kind == StepPlan::Kind::PrefillChunk && s2.prefill.request_id == r1,
                "R1 chunk 1");
        require(sched.cancel_request(r1), "cancel R1 mid-prefill");
        // Finish in-flight chunk -> should commit [1024..2048) and reap R1 immediately.
        sched.finish_prefill_chunk(PrefillChunkResult{r1, std::nullopt});
        require(sched.running_count() == 1, "R1 reaped after in-flight chunk finished");

        // Verify R1's committed 2048 tokens survived in RadixTree and are reusable.
        auto probe_r1 = tree.match_prefix(p1);
        require(probe_r1.matched_tokens == 2048,
                "R1's 2048 completed prefill tokens must remain cached after cancel");
        tree.unlock_path(probe_r1.locked_node_id);

        // Step 3: R2 finishes prefill (64 + 64 with A-64 split) -> enters decode.
        bool r2_finished_prefill = false;
        while (!r2_finished_prefill) {
            StepPlan s3 = sched.next_step();
            require(s3.kind == StepPlan::Kind::PrefillChunk && s3.prefill.request_id == r2,
                    "R2 prefill chunk");
            r2_finished_prefill = s3.prefill.is_final_chunk;
            sched.finish_prefill_chunk(PrefillChunkResult{
                r2, r2_finished_prefill ? std::optional<TokenId>(42) : std::nullopt});
        }

        // Step 4: R2 runs 1 decode step, then cancel R2 between steps.
        StepPlan s4 = sched.next_step();
        require(s4.kind == StepPlan::Kind::DecodeBatch, "R2 decode");
        std::vector<DecodeStepResult> dr4{DecodeStepResult{r2, {43, 44}, false}};
        (void)sched.finish_decode_step(dr4);
        require(sched.cancel_request(r2), "cancel R2 mid-decode");

        // Next step reaps R2 and returns Idle.
        StepPlan s5 = sched.next_step();
        require(s5.kind == StepPlan::Kind::Idle, "Idle after all cancelled");
        require(active.used_slots() == 0, "active slots == 0");
        require(tree.all_locks_released(), "all Radix lock_refs == 0");
        require(kv.used_pages() + kv.free_pages() == kv.capacity_pages(), "kv conservation");
        sched.validate_invariants();

        // Evict entire Radix tree and assert zero leaked KV pages / GDN slots / DFlash tips.
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && kv.free_pages() == kv.capacity_pages(),
                "zero leaked KV pages after cancel drain");
        require(gdn.used_slots() == 0 && tips.used_slots() == 0,
                "zero leaked GDN/DFlash slots after cancel drain");
    }

    // Part B: Forced tiny-KV-pool preemption.
    for (bool penalties : {true, false}) {
        // Only 20 KV pages total (1,280 tokens). Submit 3 requests, each 256-tok prompt (4 pages)
        // + 320 generated tokens (5 pages) = 9 pages each (27 pages total > 20 capacity).
        // All 3 can start (12 pages), then decode growth must trigger preemption.
        KvBlockAllocator kv(20);
        ActiveSlotPool active(4);
        GdnCheckpointPool gdn(32);
        DFlashTipCache tips(8);
        RadixTree tree(kv, gdn, &tips, 256);

        SchedulerConfig cfg;
        cfg.max_running = 3;
        cfg.prefill_chunk_size = 256;
        cfg.checkpoint_interval = 256;
        cfg.reserve_pages_per_running = 0;  // Allow all 3 to admit into the tiny 20-page pool
        cfg.default_spec_width = 4;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        std::unordered_map<std::uint64_t, std::vector<TokenId>> histories;
        for (int i = 0; i < 3; ++i) {
            RequestSpec r;
            r.prompt_tokens = make_tokens(static_cast<std::uint32_t>(700 + i), 256);
            r.sampling.presence_penalty = penalties ? 1.5F : 0.0F;
            r.sampling.replay_seed = true;
            r.sampling.temperature = 1.0F;
            r.page_vision_hashes.assign(4, i + 1);
            r.max_new_tokens = 320;
            auto prompt = r.prompt_tokens;
            histories.emplace(sched.submit_request(std::move(r)), std::move(prompt));
        }

        std::uint32_t tok_gen = 1;
        bool saw_penalty_history = false;
        bool saw_resume = false;
        int guard = 0;
        while (!sched.empty()) {
            require(++guard < 5000, "preemption loop must terminate cleanly");
            StepPlan plan = sched.next_step();
            if (plan.kind == StepPlan::Kind::Idle) {
                break;
            }
            if (plan.kind == StepPlan::Kind::PrefillChunk) {
                const auto& pf = plan.prefill;
                const bool resume = pf.is_final_chunk && pf.start_pos + pf.tokens.size() > 256;
                require(pf.resumes_decode == resume, "distinguish initial and resumed prefill");
                if (resume) {
                    const auto peer = StepPlan::deserialize(plan.serialize());
                    require(peer.prefill.resumes_decode && peer.prefill.sampling.replay_seed,
                            "both ranks must resume the decode RNG stream");
                    saw_resume = true;
                }
                if (!plan.prefill.penalty_history.empty()) {
                    require(plan.prefill.is_final_chunk, "penalty counts restored at final prefill");
                    require(plan.prefill.penalty_history.size() == plan.prefill.start_pos +
                            plan.prefill.tokens.size() - 256, "complete generated history on resume");
                    saw_penalty_history = true;
                }
                std::optional<TokenId> first;
                if (pf.is_final_chunk) {
                    first = static_cast<TokenId>(10 + (tok_gen++ % 5000));
                    histories.at(pf.request_id).push_back(*first);
                }
                sched.finish_prefill_chunk(PrefillChunkResult{pf.request_id, first});
            } else if (plan.kind == StepPlan::Kind::DecodeBatch) {
                std::vector<DecodeStepResult> dr;
                for (const auto& e : plan.decode_entries) {
                    const auto context = sched.decode_context(e);
                    auto& history = histories.at(e.request_id);
                    require(std::ranges::equal(context, history),
                            "restore must neither duplicate nor omit the current lookup anchor");
                    auto stale = e;
                    --stale.pos;
                    require(sched.decode_context(stale).empty(), "reject stale decode position");
                    stale = e;
                    ++stale.last_token;
                    require(sched.decode_context(stale).empty(), "reject mismatched lookup anchor");
                    std::vector<TokenId> acc;
                    for (int k = 0; k < e.spec_width; ++k) {
                        acc.push_back(static_cast<TokenId>(10 + (tok_gen++ % 5000)));
                    }
                    history.insert(history.end(), acc.begin(), acc.end());
                    dr.push_back(DecodeStepResult{e.request_id, std::move(acc), false});
                }
                (void)sched.finish_decode_step(dr);
            }
            sched.validate_invariants();
        }

        const SchedulerMetrics sm = sched.metrics();
        require(saw_resume, "preemption must exercise resumed generation");
        require(saw_penalty_history == penalties, "only active penalties need generated history");
        require(sm.preemptions_total >= 1,
                "tiny KV pool must trigger >= 1 preemption, got " +
                    std::to_string(sm.preemptions_total));
        require(sm.completed_requests == 3 && sm.context_capacity_aborts == 0,
                "all 3 requests must finish cleanly after preemption & resume");

        auto completed = sched.take_completed();
        require(completed.size() == 3, "3 completed summaries");
        for (const auto& c : completed) {
            require(c.finish_reason == FinishReason::OutputLimit,
                    "each request must hit OutputLimit");
            require(c.generated_tokens.size() == 320,
                    "preempted & resumed request must generate exact 320 tokens, got " +
                        std::to_string(c.generated_tokens.size()));
        }

        require(kv.used_pages() + kv.free_pages() == kv.capacity_pages(), "kv conservation");
        require(active.used_slots() == 0, "active_slots_used == 0 after drain");
        require(tree.all_locks_released(), "all lock_refs == 0 after drain");
        sched.validate_invariants();

        // Full tree eviction proves zero leaks of any resource.
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && kv.free_pages() == kv.capacity_pages(),
                "zero leaked KV pages after preemption drain");
        require(gdn.used_slots() == 0 && tips.used_slots() == 0,
                "zero leaked GDN/DFlash slots after preemption drain");

        std::cout << "  [PASS] Test 6: Cancellation (waiting/prefill/decode) & Preemption ("
                  << sm.preemptions_total
                  << " preemptions) -> 0 leaked pages/slots/locks\n";
    }

    // Part C: Warm DFlashTipCache restore on continuing leaf + invalidation on interior transition
    // + concurrent duplicate cold prefix deduplication (zero GDN/KV leaks).
    {
        KvBlockAllocator kv(256);
        ActiveSlotPool active(8);
        GdnCheckpointPool gdn(32);
        DFlashTipCache tips(8);
        RadixTree tree(kv, gdn, &tips, 256);

        SchedulerConfig cfg;
        cfg.prefill_chunk_size = 256;
        cfg.checkpoint_interval = 256;
        cfg.min_prompt_split_tokens = 256;
        cfg.default_spec_width = 4;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        // Turn 1: 256-tok prompt + 65 generated tokens -> processed pos = 256 + 64 = 320 (aligned
        // to 64) so gen-end saves a GDN checkpoint and attaches a DFlash2 tip slot to that leaf.
        const auto p_base = make_tokens(9100, 256);
        RequestSpec t1;
        t1.prompt_tokens = p_base;
        t1.max_new_tokens = 65;
        const std::uint64_t t1_id = sched.submit_request(std::move(t1));

        std::vector<StepPlan::CheckpointOp> gen_end_ops;
        std::uint32_t gtok = 1;
        while (!sched.empty()) {
            StepPlan plan = sched.next_step();
            if (plan.kind == StepPlan::Kind::PrefillChunk) {
                sched.finish_prefill_chunk(PrefillChunkResult{
                    plan.prefill.request_id,
                    plan.prefill.is_final_chunk
                        ? std::optional<TokenId>(static_cast<TokenId>(500 + gtok++))
                        : std::nullopt});
            } else if (plan.kind == StepPlan::Kind::DecodeBatch) {
                std::vector<DecodeStepResult> dr;
                for (const auto& e : plan.decode_entries) {
                    std::vector<TokenId> acc;
                    for (int k = 0; k < e.spec_width; ++k) {
                        acc.push_back(static_cast<TokenId>(500 + gtok++));
                    }
                    dr.push_back(DecodeStepResult{e.request_id, std::move(acc), false});
                }
                auto saves = sched.finish_decode_step(dr);
                gen_end_ops.insert(gen_end_ops.end(), saves.begin(), saves.end());
            }
        }
        auto comp = sched.take_completed();
        require(comp.size() == 1 && comp[0].request_id == t1_id, "Turn 1 completed");
        require(gen_end_ops.size() == 1 && gen_end_ops[0].dflash_tip_slot >= 0,
                "aligned gen-end must save checkpoint + warm DFlash2 tip slot");
        require(tips.used_slots() == 1, "1 warm leaf tip cached");

        // Turn 2 continues the session -> must observe Restore op with that warm dflash_tip_slot.
        auto p_turn2 = p_base;
        p_turn2.insert(p_turn2.end(), comp[0].generated_tokens.begin(),
                       comp[0].generated_tokens.end());
        auto followup = make_tokens(9101, 128);
        p_turn2.insert(p_turn2.end(), followup.begin(), followup.end());

        RequestSpec t2;
        t2.prompt_tokens = p_turn2;
        t2.max_new_tokens = 1;
        (void)sched.submit_request(std::move(t2));
        bool saw_warm_tip_restore = false;
        while (!sched.empty()) {
            StepPlan plan = sched.next_step();
            for (const auto& op : plan.pre_ops) {
                if (op.type == StepPlan::CheckpointOp::Restore && op.dflash_tip_slot >= 0) {
                    saw_warm_tip_restore = true;
                }
            }
            if (plan.kind == StepPlan::Kind::PrefillChunk) {
                sched.finish_prefill_chunk(PrefillChunkResult{
                    plan.prefill.request_id,
                    plan.prefill.is_final_chunk ? std::optional<TokenId>(dims::kEosToken)
                                                : std::nullopt});
            }
        }
        require(saw_warm_tip_restore, "continuing warm leaf must restore warm DFlash2 tip ring");
        // Extending Turn 1's leaf turned it into an interior node -> its tip must be invalidated.
        require(tips.used_slots() == 0,
                "interior node DFlash2 tip must be invalidated (zero cross-session leak)");

        // Concurrent duplicate cold requests sharing the exact same 512-tok prompt -> zero leaks.
        // With in-pass checkpoints, d1 runs [0..256) then [256..512) (saving 448 in-pass + 512
        // post-op), sharing 448 with d2 so d2 runs only [448..512) with a single restore.
        const auto dup_prompt = make_tokens(9200, 512);
        RequestSpec d1, d2;
        d1.prompt_tokens = dup_prompt;
        d1.max_new_tokens = 2;
        d2.prompt_tokens = dup_prompt;
        d2.max_new_tokens = 2;
        const std::uint64_t d1_id = sched.submit_request(std::move(d1));
        const std::uint64_t d2_id = sched.submit_request(std::move(d2));
        bool saw_d1_in_pass = false;
        bool saw_duplicate = false;
        while (!sched.empty()) {
            StepPlan plan = sched.next_step();
            if (plan.kind == StepPlan::Kind::PrefillChunk) {
                if (plan.prefill.request_id == d1_id && plan.prefill.start_pos == 256u) {
                    require(plan.prefill.tokens.size() == 256u && plan.prefill.is_final_chunk &&
                                plan.prefill.in_pass_ckpt_offset == 192u &&
                                plan.prefill.in_pass_ckpt_slot >= 0,
                            "d1 completes [256..512) in one chunk with in-pass 448 checkpoint");
                    saw_d1_in_pass = true;
                } else if (plan.prefill.request_id == d2_id) {
                    require(plan.pre_ops.size() == 1u && plan.prefill.start_pos == 448u &&
                                plan.prefill.tokens.size() == 64u && plan.prefill.is_final_chunk,
                            "d2 reuses d1's in-pass 448 checkpoint and runs only [448..512)");
                    saw_duplicate = true;
                }
                sched.finish_prefill_chunk(PrefillChunkResult{
                    plan.prefill.request_id,
                    plan.prefill.is_final_chunk ? std::optional<TokenId>(77) : std::nullopt});
            } else if (plan.kind == StepPlan::Kind::PrefillBatch) {
                require(false, "d1 finished in 2 chunks; d2 runs its 64-tok tail alone");
            } else if (plan.kind == StepPlan::Kind::DecodeBatch) {
                std::vector<DecodeStepResult> dr;
                for (const auto& e : plan.decode_entries) {
                    dr.push_back(DecodeStepResult{e.request_id, {dims::kEosToken}, false});
                }
                (void)sched.finish_decode_step(dr);
            }
        }
        require(saw_d1_in_pass && saw_duplicate,
                "the second 512-token prompt reused the first 448 tokens");
        sched.validate_invariants();
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0 && tips.used_slots() == 0 &&
                    active.used_slots() == 0,
                "zero leaks after warm tip + concurrent duplicate prompts");
    }
}

// ---- Test 7: StepPlan binary serialization round-trip (Rank 0 -> Rank 1 broadcast) ----
void test_7_step_plan_serialization_round_trip() {
    auto verify_round_trip = [](const StepPlan& original, const std::string& label) {
        const auto bytes = original.serialize();
        const StepPlan decoded = StepPlan::deserialize(bytes);
        require(original == decoded, "StepPlan mismatch after round-trip: " + label);
        const auto rebytes = decoded.serialize();
        require(bytes == rebytes, "StepPlan re-serialized bytes not bit-identical: " + label);
    };

    // 1. Control plans.
    {
        StepPlan idle;
        idle.kind = StepPlan::Kind::Idle;
        idle.step_id = 42;
        verify_round_trip(idle, "Idle");

        StepPlan discard;
        discard.kind = StepPlan::Kind::DiscardVision;
        verify_round_trip(discard, "DiscardVision");
        require(discard.serialize() != StepPlan{}.serialize(), "discard must differ from idle");

        StepPlan shutdown;
        shutdown.kind = StepPlan::Kind::Shutdown;
        shutdown.step_id = 43;
        verify_round_trip(shutdown, "Shutdown");
    }

    // 2. PrefillChunk plan with Restore + Save ops, tokens, KV pages, and non-default sampling.
    {
        StepPlan p;
        p.kind = StepPlan::Kind::PrefillChunk;
        p.step_id = 123456789ULL;
        p.pre_ops.push_back(StepPlan::CheckpointOp{StepPlan::CheckpointOp::Restore, 3, 1933, 17});
        p.post_ops.push_back(StepPlan::CheckpointOp{StepPlan::CheckpointOp::Save, 3, 1934, -1});
        p.prefill.active_slot = 3;
        p.prefill.request_id = 987654321ULL;
        p.prefill.start_pos = 12288;
        p.prefill.tokens = {101, 202, 303, 248044, -1, 0, 99999};
        p.prefill.repetition_prompt = {102, 102, 202};
        p.prefill.token_filter = {{21, 22}, true};
        p.prefill.penalty_history = {202, 202, 303};
        p.prefill.kv_pages_for_chunk = {10, 11, 12, 13};
        p.prefill.block_table_offset = 192;
        p.prefill.block_table_delta = {12, 13};
        p.prefill.is_final_chunk = true;
        p.prefill.reset_active_slot = false;
        p.prefill.history_prev1 = 12345;
        p.prefill.history_prev2 = 67890;
        p.prefill.rope_delta = -48;
        p.prefill.forced_token = 42;
        p.prefill.has_logit_mask = true;
        p.prefill.enable_dflash = true;
        p.prefill.sampling = ResolvedSamplingParameters{0.85F, 40, 0.92F, 0.05F, 1.25F, 0.33F,
                                                        0xDEADBEEFCAFEBABEULL};
        p.prefill.sampling.repetition_penalty = 1.2F;
        p.prefill.sampling.replay_seed = true;
        p.prefill.resumes_decode = true;
        verify_round_trip(p, "PrefillChunk");
    }

    // 3. DecodeBatch plan with multiple entries and pre_ops checkpoint save + ops round-trip.
    {
        StepPlan d;
        d.kind = StepPlan::Kind::DecodeBatch;
        d.step_id = 999999ULL;
        d.pre_ops.push_back(StepPlan::CheckpointOp{StepPlan::CheckpointOp::Save, 1, 512, -1});
        for (int i = 0; i < 4; ++i) {
            StepPlan::DecodeEntry e;
            e.active_slot = i;
            e.request_id = 1000ULL + static_cast<std::uint64_t>(i);
            e.pos = 2048u + static_cast<std::uint32_t>(i * 77);
            e.last_token = 500 + i;
            e.spec_width = (i % 2 == 0) ? 8 : 4;
            e.block_table_offset = 32u + static_cast<std::uint32_t>(i);
            if (i % 2 == 0) {
                e.kv_pages_delta = {100 + i, 200 + i};
            }
            e.sampling = ResolvedSamplingParameters{
                i == 0 ? -0.0F : 0.7F,  // Exercise signed-zero bit exactness.
                20 + i,
                0.95F,
                0.01F * static_cast<float>(i),
                1.5F,
                0.0F,
                static_cast<std::uint64_t>(i + 1) * 1234567ULL};
            e.enable_dflash = (i != 3);
            e.seq_step = static_cast<std::uint32_t>(100 + i);
            e.rope_delta = (i == 1) ? -32 : 0;
            e.forced_token = (i == 1) ? 92 : -1;
            e.has_logit_mask = (i == 0 || i == 2);
            e.forced_count = (i == 2) ? 3 : 0;
            e.max_valid_drafts = (i == 0) ? 5 : (i == 2 ? 4 : -1);
            e.has_override_drafts = (i == 2);
            e.override_keep_dflash_dists = (i == 2);
            if (i == 2) e.override_drafts = {4754, 1234, 763, 888};
            d.decode_entries.push_back(std::move(e));
        }
        verify_round_trip(d, "DecodeBatch");

        const auto ops_bytes = StepPlan::serialize_ops(d.pre_ops);
        const auto ops_dec = StepPlan::deserialize_ops(ops_bytes);
        require(ops_dec == d.pre_ops, "serialize_ops/deserialize_ops round-trip");
    }

    // 4. Corruption / truncation guards.
    {
        StepPlan p;
        p.kind = StepPlan::Kind::Idle;
        p.step_id = 7;
        auto bytes = p.serialize();

        // Truncated buffer must throw.
        require_throws(
            [&] {
                (void)StepPlan::deserialize(
                    std::span<const std::uint8_t>(bytes).subspan(0, bytes.size() - 1));
            },
            "truncated StepPlan buffer");

        // Trailing garbage must throw.
        auto extra = bytes;
        extra.push_back(0xAA);
        require_throws([&] { (void)StepPlan::deserialize(extra); }, "trailing bytes");

        // Bad magic must throw.
        auto bad_magic = bytes;
        bad_magic[0] ^= 0xFF;
        require_throws([&] { (void)StepPlan::deserialize(bad_magic); }, "bad magic");
    }

    std::cout << "  [PASS] Test 7: StepPlan binary serialization round-trip (bit-exact + "
                 "corruption guards)\n";
}

// ---- Test 8: Packed Multi-Request Short Prefill (24 short prompts -> 1 PrefillBatch + round-trip) ----
void test_8_packed_short_prefill_batch() {
    KvBlockAllocator kv(2048);
    ActiveSlotPool active(32);
    GdnCheckpointPool gdn(256);
    DFlashTipCache tips(64);
    RadixTree tree(kv, gdn, &tips, 1024);

    SchedulerConfig cfg;
    cfg.max_running = 32;
    cfg.prefill_chunk_size = 2048;
    cfg.checkpoint_interval = 1024;
    cfg.default_spec_width = 8;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);

    // 1. Submit 24 distinct short prompts (64..87 tokens, total ~1,812 <= 2048).
    std::vector<std::uint64_t> ids;
    ids.reserve(24);
    for (int i = 0; i < 24; ++i) {
        RequestSpec r;
        r.prompt_tokens = make_tokens(static_cast<std::uint32_t>(10000 + i),
                                      static_cast<std::size_t>(64 + (i % 24)));
        r.max_new_tokens = 16;
        r.sampling = ResolvedSamplingParameters{
            0.7F, 20, 0.95F, 0.0F, 0.0F, 0.0F, static_cast<std::uint64_t>(100 + i)};
        ids.push_back(sched.submit_request(std::move(r)));
    }

    StepPlan batch_plan = sched.next_step();
    require(batch_plan.kind == StepPlan::Kind::PrefillBatch,
            "24 short prompts must pack into StepPlan::Kind::PrefillBatch");
    require(batch_plan.prefill_batch.size() == 24,
            "expected all 24 short prompts packed into 1 step, got " +
                std::to_string(batch_plan.prefill_batch.size()));

    // Verify bit-for-bit binary serialization round-trip of the 24-request PrefillBatch plan.
    const auto bytes = batch_plan.serialize();
    const StepPlan decoded = StepPlan::deserialize(bytes);
    require(batch_plan == decoded, "PrefillBatch StepPlan mismatch after deserialize");
    require(bytes == decoded.serialize(), "PrefillBatch re-serialized bytes not bit-identical");

    std::vector<PrefillChunkResult> pcrs;
    pcrs.reserve(24);
    for (std::size_t i = 0; i < batch_plan.prefill_batch.size(); ++i) {
        const auto& pf = batch_plan.prefill_batch[i];
        require(pf.is_final_chunk && pf.reset_active_slot,
                "each cold short prompt in PrefillBatch must be final + reset_active_slot");
        pcrs.push_back(PrefillChunkResult{pf.request_id, static_cast<TokenId>(500 + i)});
    }
    sched.finish_prefill_batch(pcrs);
    require(sched.decoding_count() == 24 && sched.prefilling_count() == 0,
            "all 24 requests transitioned to decoding after 1 PrefillBatch step");

    // Next step decodes all 24 streams together.
    StepPlan dec_plan = sched.next_step();
    require(dec_plan.kind == StepPlan::Kind::DecodeBatch && dec_plan.decode_entries.size() == 24,
            "all 24 streams decode together");
    std::vector<DecodeStepResult> dr;
    for (const auto& e : dec_plan.decode_entries) {
        dr.push_back(DecodeStepResult{e.request_id, {dims::kEosToken}, false});
    }
    (void)sched.finish_decode_step(dr);
    require(sched.empty(), "all 24 completed on EOS");
    (void)sched.take_completed();
    sched.validate_invariants();

    // 2. Verify multimodal and long (> 512) prompts stay on single-request PrefillChunk.
    {
        RequestSpec vis;
        vis.prompt_tokens = make_tokens(20001, 64);
        vis.page_vision_hashes = {0x123456789ABCDEF0ULL};
        vis.has_vision = true;
        vis.max_new_tokens = 2;
        (void)sched.submit_request(std::move(vis));

        RequestSpec short_txt;
        short_txt.prompt_tokens = make_tokens(20002, 64);
        short_txt.max_new_tokens = 2;
        (void)sched.submit_request(std::move(short_txt));

        StepPlan p1 = sched.next_step();
        require(p1.kind == StepPlan::Kind::PrefillChunk,
                "multimodal prompt must stay on PrefillChunk");
        sched.finish_prefill_chunk(PrefillChunkResult{p1.prefill.request_id, dims::kEosToken});

        StepPlan p2 = sched.next_step();
        require(p2.kind == StepPlan::Kind::PrefillChunk,
                "single remaining text prompt must use PrefillChunk");
        sched.finish_prefill_chunk(PrefillChunkResult{p2.prefill.request_id, dims::kEosToken});
        (void)sched.take_completed();
    }
    {
        RequestSpec long1, long2;
        long1.prompt_tokens = make_tokens(20003, 600);
        long1.max_new_tokens = 2;
        long2.prompt_tokens = make_tokens(20004, 600);
        long2.max_new_tokens = 2;
        (void)sched.submit_request(std::move(long1));
        (void)sched.submit_request(std::move(long2));

        StepPlan lp = sched.next_step();
        require(lp.kind == StepPlan::Kind::PrefillChunk,
                "prompts > 512 remaining tokens must stay on PrefillChunk");
        sched.finish_prefill_chunk(PrefillChunkResult{
            lp.prefill.request_id,
            lp.prefill.is_final_chunk ? std::optional<TokenId>(dims::kEosToken) : std::nullopt});
        while (!sched.empty()) {
            StepPlan sp = sched.next_step();
            if (sp.kind == StepPlan::Kind::PrefillChunk) {
                sched.finish_prefill_chunk(PrefillChunkResult{
                    sp.prefill.request_id,
                    sp.prefill.is_final_chunk ? std::optional<TokenId>(dims::kEosToken)
                                              : std::nullopt});
            } else if (sp.kind == StepPlan::Kind::PrefillBatch) {
                std::vector<PrefillChunkResult> r;
                for (const auto& pf : sp.prefill_batch) {
                    r.push_back(PrefillChunkResult{pf.request_id, dims::kEosToken});
                }
                sched.finish_prefill_batch(r);
            } else if (sp.kind == StepPlan::Kind::DecodeBatch) {
                std::vector<DecodeStepResult> d;
                for (const auto& e : sp.decode_entries) {
                    d.push_back(DecodeStepResult{e.request_id, {dims::kEosToken}, false});
                }
                (void)sched.finish_decode_step(d);
            }
        }
        (void)sched.take_completed();
    }

    // Also verify short prompts arriving mid-long-prefill (while decoding_ is still empty)
    // immediately preempt the long prefill and pack into a single PrefillBatch on the next step.
    {
        RequestSpec long_spec;
        long_spec.prompt_tokens = make_tokens(9601, 8192);
        long_spec.max_new_tokens = 2;
        const std::uint64_t r_long = sched.submit_request(std::move(long_spec));

        StepPlan s0 = sched.next_step();
        require(s0.kind == StepPlan::Kind::PrefillChunk && s0.prefill.request_id == r_long,
                "long prompt runs chunk 0");
        sched.finish_prefill_chunk(PrefillChunkResult{r_long, std::nullopt});

        for (int i = 0; i < 4; ++i) {
            RequestSpec ss;
            ss.prompt_tokens = make_tokens(9700u + static_cast<std::uint32_t>(i), 64);
            ss.max_new_tokens = 2;
            (void)sched.submit_request(std::move(ss));
        }

        StepPlan s1 = sched.next_step();
        require(s1.kind == StepPlan::Kind::PrefillBatch && s1.prefill_batch.size() == 4u,
                "short prompts must preempt active long prefill and pack into PrefillBatch");
        std::vector<PrefillChunkResult> r;
        for (const auto& pf : s1.prefill_batch) {
            r.push_back(PrefillChunkResult{pf.request_id, dims::kEosToken});
        }
        sched.finish_prefill_batch(r);

        while (!sched.empty()) {
            StepPlan sp = sched.next_step();
            if (sp.kind == StepPlan::Kind::PrefillChunk) {
                sched.finish_prefill_chunk(PrefillChunkResult{
                    sp.prefill.request_id,
                    sp.prefill.is_final_chunk ? std::optional<TokenId>(dims::kEosToken)
                                              : std::nullopt});
            } else if (sp.kind == StepPlan::Kind::DecodeBatch) {
                std::vector<DecodeStepResult> d;
                for (const auto& e : sp.decode_entries) {
                    d.push_back(DecodeStepResult{e.request_id, {dims::kEosToken}, false});
                }
                (void)sched.finish_decode_step(d);
            }
        }
        (void)sched.take_completed();
    }

    sched.validate_invariants();
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && tips.used_slots() == 0 &&
                active.used_slots() == 0,
            "zero leaks after PrefillBatch test");
    std::cout << "  [PASS] Test 8: Packed short prefill batch (24 prompts -> 1 PrefillBatch, "
                 "bit-exact round-trip, vision/long fallback, 0 leaks)\n";
}

void test_vision_turns() {
    KvBlockAllocator kv(2048);
    ActiveSlotPool active(32);
    GdnCheckpointPool gdn(256);
    DFlashTipCache tips(64);
    RadixTree tree(kv, gdn, &tips, 2048);
    SchedulerConfig cfg;
    cfg.decode_priority_ratio = 1;
    cfg.prefill_chunk_size = 512;
    cfg.mixed_prefill_chunk_size = 256;
    cfg.short_prefill_threshold = 512;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);
    auto submit = [&](int seed, int prompt, int limit, bool image) {
        RequestSpec r;
        r.prompt_tokens = make_tokens(seed, prompt);
        r.max_new_tokens = limit;
        r.has_vision = image;
        return sched.submit_request(std::move(r));
    };

    const auto stream = submit(100, 32, 99, false);
    require(sched.next_step().prefill.request_id == stream, "start text stream");
    sched.finish_prefill_chunk({stream, 100});
    const auto large = submit(200, 4096, 1, true);
    int slices = 0;
    auto next = [&] {
        auto plan = sched.next_step([&](const StepPlan::PrefillChunkPlan& pf) {
            require(pf.request_id == large && pf.start_pos == 0 && pf.tokens.size() == 256,
                    "vision preview must cover the next mixed prefill without moving it");
            return ++slices <= 2;
        });
        require(StepPlan::deserialize(plan.serialize()) == plan, "interleaved vision plan round trip");
        return plan;
    };
    auto decode = [&] {
        const auto d = next();
        require(d.kind == StepPlan::Kind::DecodeBatch && d.decode_entries.size() == 1 &&
                    d.decode_entries[0].request_id == stream, "decoder blocked by image");
        std::vector<DecodeStepResult> results{{stream, {101}, false}};
        (void)sched.finish_decode_step(results);
    };
    auto slice = [&] {
        const auto pages = kv.used_pages();
        const auto p = next();
        require(p.kind == StepPlan::Kind::VisionSlice && p.prefill.request_id == large &&
                    p.pre_ops.empty() && p.post_ops.empty() && kv.used_pages() == pages,
                "partial vision turn allocated prompt pages or checkpointed unfinished state");
        sched.validate_invariants();
    };
    decode();
    slice();
    const auto small_img = submit(300, 128, 1, true);
    const auto small_txt = submit(400, 48, 1, false);
    const auto p = next();
    require(p.kind == StepPlan::Kind::PrefillChunk && p.prefill.request_id == small_txt,
            "short text can interrupt but images must not overwrite live residuals");
    sched.finish_prefill_chunk({small_txt, 102});
    decode();
    slice();
    decode();
    const auto full = next();
    require(full.kind == StepPlan::Kind::PrefillChunk && full.prefill.request_id == large &&
                full.prefill.start_pos == 0 && full.prefill.reset_active_slot && slices == 3,
            "only the first real chunk may reset the active slot");
    sched.finish_prefill_chunk({.request_id = large, .retains_vision = true});
    for (unsigned offset : {256u, 512u}) {
        require(sched.next_step().kind == StepPlan::Kind::DecodeBatch,
                "queued image cannot spend an active stream's turn");
        (void)sched.finish_decode_step(std::vector<DecodeStepResult>{{stream, {101}}});
        const auto more = sched.next_step([](const auto&) { return false; });
        require(more.kind == StepPlan::Kind::PrefillChunk && more.prefill.request_id == large &&
                    more.prefill.start_pos == offset,
                "a short image must not replace retained rows after the last encoder slice");
        sched.finish_prefill_chunk({.request_id = large, .retains_vision = true});
    }
    require(sched.cancel_request(large) && sched.cancel_request(stream), "cancel after slice");
    require(sched.next_step().prefill.request_id == small_img, "queued small image must progress");
    sched.finish_prefill_chunk({small_img, 104});
    const auto cancelled = submit(500, 8192, 1, true);
    const auto c = sched.next_step([](const auto&) { return true; });
    require(c.kind == StepPlan::Kind::VisionSlice && c.prefill.request_id == cancelled,
            "begin cancel probe");
    require(sched.cancel_request(cancelled), "cancel between vision slices");
    require(sched.next_step().kind == StepPlan::Kind::Idle && sched.empty(),
            "cancelled image must not re-enter the encoder");

    const auto older = submit(610, 4096, 8, true);
    const auto promoted = submit(620, 256, 8, true);
    for (int i = 0; i < 3; ++i) {
        const auto v = sched.next_step([](const auto&) { return true; });
        require(v.kind == StepPlan::Kind::VisionSlice && v.prefill.request_id == promoted,
                "a deferred image cannot overwrite an interrupted short image");
    }
    require(sched.cancel_request(promoted), "cancel promoted image");
    const auto v = sched.next_step([](const auto&) { return true; });
    require(v.prefill.request_id == older, "release the encoder after cancellation");
    require(sched.cancel_request(older) && sched.next_step().kind == StepPlan::Kind::Idle,
            "release older image");

    // A cached image tail counts as short even if the full encoder is needed.
    RequestSpec replay;
    replay.prompt_tokens = make_tokens(630, 16461);
    replay.page_vision_hashes.assign(258, 81);
    replay.has_vision = true;
    replay.max_new_tokens = 1;
    (void)run_single_request_to_completion(sched, replay);
    ++replay.prompt_tokens[16416];
    const auto warm = sched.submit_request(std::move(replay));
    auto still_encoding = [](const auto&) { return true; };
    const auto begin = sched.next_step(still_encoding);
    require(begin.kind == StepPlan::Kind::VisionSlice && begin.prefill.request_id == warm &&
                begin.prefill.start_pos == 16384 && begin.prefill.tokens.size() == 77,
            "warm image tail must exercise short-request priority");
    const auto quick = submit(640, 24, 1, false);
    const auto interrupt = sched.next_step(still_encoding);
    require(interrupt.kind == StepPlan::Kind::PrefillChunk && interrupt.prefill.request_id == quick,
            "an interrupted warm image must not block new short text");
    sched.finish_prefill_chunk({quick, 105});
    require(sched.next_step(still_encoding).prefill.request_id == warm,
            "short text must leave the next turn to the warm image");
    require(sched.cancel_request(warm) && sched.next_step().kind == StepPlan::Kind::Idle,
            "cancel warm image");
    sched.validate_invariants();
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && active.used_slots() == 0,
            "released vision request resources");
}

// A short stream alternates the next vision preview between 1024 and 256
// tokens. Selecting the largest visible image used to restart both images.
void test_vision_preview_resize(int image_offset) {
    KvBlockAllocator kv(128);
    ActiveSlotPool active(4);
    GdnCheckpointPool gdn(16);
    DFlashTipCache tips(4);
    RadixTree tree(kv, gdn, &tips, 1024);
    SchedulerConfig cfg;
    cfg.prefill_chunk_size = 4096;
    cfg.checkpoint_interval = 1024;
    cfg.mixed_prefill_chunk_size = 256;
    cfg.default_spec_width = 1;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);
    RequestSpec image;
    image.prompt_tokens = make_tokens(711, 2054);
    image.has_vision = true;
    image.max_new_tokens = 1;
    const auto id = sched.submit_request(std::move(image));

    engine::VisionProgress progress;
    engine::VisionChunkSideband sb;
    auto needs = [&](const auto& pf) {
        require(pf.request_id == id, "another image replaced a live encoder cursor");
        sb.images.clear();
        const auto end = pf.start_pos + pf.tokens.size();
        if (end > static_cast<unsigned>(image_offset)) {
            sb.images.push_back({60, 64, nullptr, image_offset, 960});
        }
        if (end > 983 && image_offset == 20) sb.images.push_back({64, 64, nullptr, 983, 1024});
        return progress.needs_slice(pf, sb);
    };
    const auto first = sched.next_step(needs);
    require(first.kind == StepPlan::Kind::VisionSlice && first.prefill.tokens.size() == 1024,
            "first preview must start the encoder");
    const auto slice = progress.next(first.prefill, sb);
    require(!slice.final(), "first image is large enough to interrupt");
    progress.advance(first.prefill, sb, slice);

    RequestSpec text;
    text.prompt_tokens = make_tokens(712, 23);
    text.max_new_tokens = 8;
    const auto stream = sched.submit_request(std::move(text));
    require(sched.next_step(needs).prefill.request_id == stream, "admit the short stream");
    sched.finish_prefill_chunk({stream, 42});
    for (int i = 0; i < cfg.decode_priority_ratio; ++i) {
        require(sched.next_step(needs).kind == StepPlan::Kind::DecodeBatch, "interleave text decode");
        const std::vector<DecodeStepResult> results{{stream, {43}}};
        (void)sched.finish_decode_step(results);
    }
    auto resumed = sched.next_step(needs);
    if (image_offset >= 256) {
        require(resumed.kind == StepPlan::Kind::PrefillChunk && sb.images.empty() &&
                    resumed.prefill.tokens.size() == 256 && progress.cursor == slice.end,
                "a narrower preview can end before the interrupted image");
        engine::VisionTail tail;
        sched.finish_prefill_chunk({.request_id = id, .retains_vision = progress.owner(tail) == id});
        RequestSpec short_image;
        short_image.prompt_tokens = make_tokens(713, 48);
        short_image.has_vision = true;
        const auto competitor = sched.submit_request(std::move(short_image));
        for (int i = 0; i < cfg.decode_priority_ratio; ++i) {
            require(sched.next_step(needs).kind == StepPlan::Kind::DecodeBatch,
                    "an arriving image must leave a turn for the stream");
            (void)sched.finish_decode_step(std::vector<DecodeStepResult>{{stream, {44}}});
        }
        resumed = sched.next_step(needs);
        require(resumed.prefill.start_pos == 256, "resume from the text-only chunk boundary");
        require(sched.cancel_request(competitor), "cancel image waiting on encoder");
    }
    require(resumed.kind == StepPlan::Kind::PrefillChunk && resumed.prefill.request_id == id &&
                resumed.prefill.tokens.size() == 256 && progress.next(resumed.prefill, sb).begin == slice.end,
            "a narrower preview must finish the interrupted image without restarting it");
    sched.finish_prefill_chunk({id, std::nullopt});
    require(sched.cancel_request(id) && sched.cancel_request(stream), "cancel resize probe");
    require(sched.next_step(needs).kind == StepPlan::Kind::Idle && sched.empty(), "drain resize probe");
    sched.validate_invariants();
}

void test_bounded_short_prefill() {
    KvBlockAllocator kv(2048);
    ActiveSlotPool active(32);
    GdnCheckpointPool gdn(256);
    DFlashTipCache tips(64);
    RadixTree tree(kv, gdn, &tips, 2048);
    SchedulerConfig cfg;
    cfg.prefill_chunk_size = 512;
    cfg.checkpoint_interval = 2048;
    cfg.short_prefill_threshold = 512;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);
    auto submit = [&](int seed, int prompt, int limit) {
        RequestSpec r;
        r.prompt_tokens = make_tokens(seed, prompt);
        r.max_new_tokens = limit;
        return sched.submit_request(std::move(r));
    };

    const auto stream = submit(100, 64, 9);
    const auto first = sched.next_step();
    require(first.kind == StepPlan::Kind::PrefillChunk && first.prefill.request_id == stream,
            "start a stream before the short burst");
    sched.finish_prefill_chunk({stream, 100});

    // Each burst fills one batch and ends on the first token. Arrivals never drain.
    for (int i = 0; i < 16; ++i) submit(200 + i, 240, 1);
    for (int i = 0; i < 8; ++i) {
        const auto batch = sched.next_step();
        require(batch.kind == StepPlan::Kind::PrefillBatch && batch.prefill_batch.size() == 2,
                "admit a short burst in one batch");
        const std::vector<PrefillChunkResult> results{
            {batch.prefill_batch[0].request_id, 111}, {batch.prefill_batch[1].request_id, 112}};
        sched.finish_prefill_batch(results);
        const auto decode = sched.next_step();
        require(decode.kind == StepPlan::Kind::DecodeBatch && decode.decode_entries.size() == 1 &&
                    decode.decode_entries[0].request_id == stream,
                "an uninterrupted stream of short prompts must yield to the active decoder");
        const std::vector<DecodeStepResult> tokens{{stream, {101}, false}};
        (void)sched.finish_decode_step(tokens);
    }
    require(sched.empty(), "stream and 16 short prompts completed");

    const auto long_id = submit(500, 8192, 1);
    // With in-pass checkpoints, the 512-tok aligned prompt completes in 1 pass (saving 448 in-pass)
    // and still yields to the oldest long prompt before the second short arrival runs.
    const auto aligned_short = submit(600, 512, 1);
    const auto short_id = submit(601, 480, 1);
    for (int i = 0; i < 2; ++i) {
        const auto quick = sched.next_step();
        require(quick.kind == StepPlan::Kind::PrefillChunk &&
                    quick.prefill.request_id == (i == 0 ? aligned_short : short_id) &&
                    quick.prefill.is_final_chunk &&
                    quick.prefill.in_pass_ckpt_offset == (i == 0 ? 448u : 0u) &&
                    (i == 0 ? (quick.prefill.in_pass_ckpt_slot >= 0)
                            : (quick.prefill.in_pass_ckpt_slot < 0)),
                "a short arrival can bypass a cold long prompt in one pass with in-pass checkpoint");
        sched.finish_prefill_chunk({quick.prefill.request_id, std::optional<TokenId>(111)});
        const auto cold = sched.next_step();
        require(cold.kind == StepPlan::Kind::PrefillChunk && cold.prefill.request_id == long_id &&
                    cold.prefill.start_pos == static_cast<std::uint32_t>(i * 512),
                "one bypass must leave the oldest prefill a turn even without a decoder");
        sched.finish_prefill_chunk({long_id, std::nullopt});
    }
    require(sched.cancel_request(long_id), "cancel long prompt");
    require(sched.next_step().kind == StepPlan::Kind::Idle && sched.empty(), "drain burst test");
    sched.validate_invariants();
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && active.used_slots() == 0,
            "no resources held after burst cancellation");
}

void test_short_bypass_during_scan() {
    KvBlockAllocator kv(512);
    ActiveSlotPool active(4);
    GdnCheckpointPool gdn(64);
    DFlashTipCache tips(4);
    RadixTree tree(kv, gdn, &tips, 2048);
    SchedulerConfig cfg;
    cfg.max_running = 4;
    cfg.prefill_chunk_size = cfg.checkpoint_interval = 2048;
    cfg.mixed_prefill_chunk_size = 256;
    cfg.short_prefill_threshold = 512;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);
    auto request = [](int seed, int n, int limit = 1) {
        RequestSpec r;
        r.prompt_tokens = make_tokens(seed, n);
        r.max_new_tokens = limit;
        return r;
    };
    (void)run_single_request_to_completion(sched, request(4901, 3904 + 5));
    const auto stream = sched.submit_request(request(4902, 69, 64));
    const auto first = sched.next_step();
    require(first.kind == StepPlan::Kind::PrefillChunk && first.prefill.request_id == stream,
            "start the stream");
    sched.finish_prefill_chunk({stream, 123});
    auto decode = [&] {
        const auto step = sched.next_step();
        require(step.kind == StepPlan::Kind::DecodeBatch && step.decode_entries.size() == 1 &&
                    step.decode_entries.front().request_id == stream,
                "a short bypass must leave a decode between consecutive prefills");
        const std::vector<DecodeStepResult> tokens{{stream, {124}, false}};
        (void)sched.finish_decode_step(tokens);
    };
    const auto scan = sched.submit_request(request(4903, 12288));
    auto advance_scan = [&] {
        const auto step = sched.next_step();
        require(step.kind == StepPlan::Kind::PrefillChunk && step.prefill.request_id == scan &&
                    step.prefill.tokens.size() == 256,
                "the ongoing scan must keep its turn after two decodes");
        sched.finish_prefill_chunk({scan, std::nullopt});
    };
    decode();
    decode();
    advance_scan();
    const auto hit = sched.submit_request(request(4901, 3904 + 512));
    unsigned pos = 3904;
    while (pos < 3904 + 512) {
        decode();
        const auto step = sched.next_step();
        const auto& pf = step.prefill;
        require(step.kind == StepPlan::Kind::PrefillChunk && pf.request_id == hit &&
                    pf.start_pos == pos && !pf.tokens.empty(),
                "the short continuation must get the next prefill turn");
        pos += static_cast<unsigned>(pf.tokens.size());
        require(pf.is_final_chunk == (pos == 3904 + 512), "complete the short continuation");
        sched.finish_prefill_chunk({hit, pf.is_final_chunk ? std::optional<TokenId>(125)
                                                          : std::nullopt});
        decode();
        advance_scan();
    }
    require(sched.cancel_request(scan) && sched.cancel_request(stream), "cancel mixed load");
    require(sched.next_step().kind == StepPlan::Kind::Idle && sched.empty(), "drain mixed load");
    sched.validate_invariants();
}

void test_warm_prefill_fairness() {
    for (bool enabled : {false, true}) {
        KvBlockAllocator kv(4096);
        ActiveSlotPool active(8);
        GdnCheckpointPool gdn(128);
        DFlashTipCache tips(8);
        RadixTree tree(kv, gdn, &tips, 2048);
        SchedulerConfig cfg;
        cfg.max_running = 8;
        cfg.prefill_chunk_size = cfg.checkpoint_interval = 2048;
        cfg.mixed_prefill_chunk_size = 256;
        cfg.short_prefill_threshold = enabled ? 512 : 0;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);
        auto request = [](int seed, int n) {
            RequestSpec r;
            r.prompt_tokens = make_tokens(seed, n);
            r.max_new_tokens = 1;
            return r;
        };
        auto tail = [&](int n) {
            auto r = request(4801, 4096);
            const auto extra = make_tokens(4802 + n, n);
            r.prompt_tokens.insert(r.prompt_tokens.end(), extra.begin(), extra.end());
            return r;
        };
        (void)run_single_request_to_completion(sched, tail(5));
        auto stream = request(4803, 69);
        stream.max_new_tokens = 200;
        const auto streaming = sched.submit_request(std::move(stream));
        const auto first = sched.next_step();
        require(first.kind == StepPlan::Kind::PrefillChunk &&
                    first.prefill.request_id == streaming && first.prefill.is_final_chunk,
                "start stream before warm continuation");
        sched.finish_prefill_chunk({streaming, 121});

        const auto scan = sched.submit_request(request(4804, 65536));
        const auto warm = sched.submit_request(tail(513));
        int decodes = 0, cold_chunks = 0, warm_chunks = 0, new_tokens = 0;
        int last_prefill = -1;
        for (int i = 0; i < 16; ++i) {
            const auto step = sched.next_step();
            if (step.kind == StepPlan::Kind::DecodeBatch) {
                require(step.decode_entries.size() == 1 &&
                            step.decode_entries.front().request_id == streaming,
                        "unexpected stream in mixed schedule");
                const std::vector<DecodeStepResult> tokens{{streaming, {122}, false}};
                (void)sched.finish_decode_step(tokens);
                ++decodes;
                continue;
            }
            require(step.kind == StepPlan::Kind::PrefillChunk && step.prefill.tokens.size() <= 256,
                    "warm bypass must respect the mixed chunk cap");
            require(decodes > last_prefill,
                    "an active decoder must run between a scan and a promoted continuation");
            last_prefill = decodes;
            const auto& pf = step.prefill;
            if (pf.request_id == scan) {
                require(!enabled || cold_chunks < warm_chunks,
                        "an unrelated warm continuation must not wait for a long scan");
                ++cold_chunks;
                sched.finish_prefill_chunk({scan, std::nullopt});
                if (!enabled) break;
            } else {
                require(enabled && pf.request_id == warm && warm_chunks == cold_chunks &&
                            decodes >= warm_chunks &&
                            pf.start_pos == static_cast<std::uint32_t>(4096 + new_tokens),
                        "warm promotion must yield to the scan and the active stream");
                ++warm_chunks;
                new_tokens += static_cast<int>(pf.tokens.size());
                sched.finish_prefill_chunk({warm, pf.is_final_chunk ? std::optional<TokenId>(123)
                                                                    : std::nullopt});
                if (pf.is_final_chunk) break;
            }
        }
        require(cold_chunks > 0 && decodes > 0 && new_tokens == (enabled ? 513 : 0),
                "warm continuation did not complete within its turn bound");
        require(sched.cancel_request(scan) && sched.cancel_request(streaming),
                "finish the scan and stream");
        if (!enabled) require(sched.cancel_request(warm), "disabled priority preserves queue order");
        require(sched.next_step().kind == StepPlan::Kind::Idle && sched.empty(),
                "drain mixed prefill queue");
        sched.validate_invariants();
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0 && active.used_slots() == 0,
                "no resources held after mixed prefill cancellation");
    }
}

void test_admission_without_reclaimable_pages() {
    KvBlockAllocator kv(2);
    ActiveSlotPool active(1);
    GdnCheckpointPool gdn(4);
    DFlashTipCache tips(1);
    RadixTree tree(kv, gdn, &tips, 256);
    SchedulerConfig cfg;
    cfg.max_running = 1;
    cfg.prefill_chunk_size = cfg.checkpoint_interval = 256;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);
    RequestSpec spec;
    spec.prompt_tokens = make_tokens(44, 192);
    spec.max_new_tokens = 1;
    const auto large = sched.submit_request(spec);
    spec.prompt_tokens.resize(32);
    const auto small = sched.submit_request(spec);
    const auto plan = sched.next_step();
    require(plan.kind == StepPlan::Kind::PrefillChunk && plan.prefill.request_id == small,
            "a request larger than the pool cannot block the next admission");
    const auto completed = sched.take_completed();
    require(completed.size() == 1 && completed[0].request_id == large &&
            completed[0].finish_reason == FinishReason::ContextCapacity, "terminal capacity result");
    sched.finish_prefill_chunk({small, 90});
    require(sched.empty() && active.used_slots() == 0, "drained after capacity rejection");
    sched.validate_invariants();
    cfg.prefill_chunk_size = 24;
    Scheduler subpage(cfg, kv, active, gdn, tips, tree);
    spec.prompt_tokens = make_tokens(45, 80);
    subpage.submit_request(spec);
    std::size_t pos = 0;
    while (!subpage.empty()) {
        const auto chunk = subpage.next_step();
        require(chunk.kind == StepPlan::Kind::PrefillChunk && chunk.prefill.start_pos == pos &&
                !chunk.prefill.tokens.empty() && chunk.prefill.tokens.size() <= 24,
                "scheduler honors sub-page runtime capacity");
        pos += chunk.prefill.tokens.size();
        subpage.finish_prefill_chunk({chunk.prefill.request_id,
            chunk.prefill.is_final_chunk ? std::optional<TokenId>(90) : std::nullopt});
    }
    require(pos == 80, "sub-page chunks cross page boundary");
    subpage.validate_invariants();
}

void test_split_under_pressure() {
    // A previous branch covers seven common pages, with its first state
    // checkpoint on page eight. The new branch has to compute its own page
    // eight but should never need to keep two copies of pages one through seven.
    for (bool decode : {false, true}) {
        KvBlockAllocator kv(16);
        ActiveSlotPool active(2);
        GdnCheckpointPool gdn(16);
        DFlashTipCache tips(2);
        RadixTree tree(kv, gdn, &tips, 512);
        SchedulerConfig cfg;
        cfg.max_running = 2;
        cfg.prefill_chunk_size = cfg.checkpoint_interval = 512;
        cfg.min_prompt_split_tokens = 4096;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);
        RequestSpec branch;
        branch.prompt_tokens = make_tokens(8888, decode ? 560 : 704);
        branch.max_new_tokens = decode ? 64 : 1;
        RequestSpec seed = branch;
        seed.prompt_tokens.resize(512);
        ++seed.prompt_tokens[480];
        seed.max_new_tokens = 1;
        run_single_request_to_completion(sched, seed);
        require(kv.used_pages() == 8, "one cache entry with no intermediate checkpoint");
        const auto id = sched.submit_request(branch);
        auto plan = sched.next_step();
        require(plan.kind == StepPlan::Kind::PrefillChunk && plan.prefill.request_id == id &&
                    plan.prefill.start_pos == 0 && plan.prefill.tokens.size() == 512 &&
                    plan.post_ops.size() == 1, "compute through first available checkpoint");
        sched.finish_prefill_chunk({id, std::nullopt});
        TokenId next_token = 100;
        int turns = 0;
        while (!sched.empty()) {
            require(++turns < 120, "bounded recovery from KV pressure");
            plan = sched.next_step();
            if (plan.kind == StepPlan::Kind::PrefillChunk) {
                const auto& pf = plan.prefill;
                require(pf.request_id == id && pf.start_pos >= 512, "do not replay a saved prefix");
                PrefillChunkResult r{id, std::nullopt};
                if (pf.is_final_chunk) r.first_generated_token = next_token++;
                sched.finish_prefill_chunk(r);
            } else if (plan.kind == StepPlan::Kind::DecodeBatch) {
                require(plan.decode_entries.size() == 1 && plan.decode_entries[0].request_id == id,
                        "the same branch continues decoding");
                DecodeStepResult r;
                r.request_id = id;
                r.accepted_tokens.push_back(next_token++);
                (void)sched.finish_decode_step({&r, 1});
            }
            sched.validate_invariants();
        }
        const auto done = sched.take_completed();
        require(done.size() == 1 && done[0].finish_reason == FinishReason::OutputLimit &&
                    done[0].matched_prefix_tokens == 0 &&
                    done[0].generated_tokens.size() == branch.max_new_tokens,
                "a fitting prompt must survive duplicated pages at a radix split");
        for (std::size_t i = 0; i < done[0].generated_tokens.size(); ++i) {
            require(done[0].generated_tokens[i] == 100 + static_cast<TokenId>(i),
                    "preserve accepted tokens on resume");
        }
        require(sched.metrics().preemptions_total == 1, "resume from one newer checkpoint");
        tree.evict_all_unlocked();

        RequestSpec oversized;
        oversized.prompt_tokens = make_tokens(105, kv.capacity_pages() * kPageSize + 1);
        oversized.max_new_tokens = 1;
        const auto rejected = run_single_request_to_completion(sched, oversized);
        require(rejected.finish_reason == FinishReason::ContextCapacity &&
                    sched.metrics().preemptions_total == 1 && sched.empty(),
                "an oversized request still terminates without retry");
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0 && active.used_slots() == 0,
                "release split pages exactly once");
    }
}

void test_pack_medium_tails() {
    KvBlockAllocator kv(512);
    ActiveSlotPool active(4);
    GdnCheckpointPool gdn(64);
    DFlashTipCache tips(4);
    RadixTree tree(kv, gdn, &tips, 2048);
    SchedulerConfig cfg;
    cfg.max_running = 4;
    cfg.prefill_chunk_size = cfg.checkpoint_interval = 2048;
    cfg.short_prefill_threshold = 512;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);
    const auto prefix = make_tokens(644, 16384);
    auto tail = [&](std::size_t n) {
        RequestSpec r;
        r.prompt_tokens = prefix;
        const auto tokens = make_tokens(static_cast<std::uint32_t>(n), n);
        r.prompt_tokens.insert(r.prompt_tokens.end(), tokens.begin(), tokens.end());
        r.max_new_tokens = 1;
        return r;
    };
    (void)run_single_request_to_completion(sched, tail(5));
    // With in-pass aligned-end checkpoints, medium warm tails never split off a small remainder:
    // 753 + 869 = 1622 pack into pass 1 (both final, saving checkpoints at offsets 704 & 832),
    // and 557 runs in pass 2 (final, saving checkpoint at offset 512).
    for (int n : {753, 869, 557}) sched.submit_request(tail(n));
    {
        const auto plan = sched.next_step();
        require(plan.kind == StepPlan::Kind::PrefillBatch && plan.prefill_batch.size() == 2,
                "pack first two medium warm tails within one chunk without raising their priority");
        require(StepPlan::deserialize(plan.serialize()) == plan, "packed medium tails round-trip");
        const std::size_t expected_lens[2] = {753, 869};
        const std::uint32_t expected_ckpts[2] = {704, 832};
        std::vector<PrefillChunkResult> results;
        for (std::size_t i = 0; i < 2; ++i) {
            const auto& row = plan.prefill_batch[i];
            require(row.tokens.size() == expected_lens[i] && row.is_final_chunk &&
                        row.in_pass_ckpt_offset == expected_ckpts[i] && row.in_pass_ckpt_slot >= 0,
                    "medium warm tails save aligned-end checkpoint in-pass without tail split");
            results.push_back({row.request_id, std::optional<TokenId>(123)});
        }
        sched.finish_prefill_batch(results);
        sched.validate_invariants();
    }
    {
        const auto plan = sched.next_step();
        require(plan.kind == StepPlan::Kind::PrefillChunk && plan.prefill.tokens.size() == 557 &&
                    plan.prefill.is_final_chunk && plan.prefill.in_pass_ckpt_offset == 512 &&
                    plan.prefill.in_pass_ckpt_slot >= 0,
                "third medium warm tail completes in one chunk with in-pass checkpoint");
        require(StepPlan::deserialize(plan.serialize()) == plan, "third medium tail round-trip");
        sched.finish_prefill_chunk({plan.prefill.request_id, std::optional<TokenId>(123)});
        sched.validate_invariants();
    }
    const auto done = sched.take_completed();
    require(done.size() == 3, "all three warm tails finished");
    for (const auto& r : done) require(r.matched_prefix_tokens == 16384, "warm tail retained prefix");
    for (const auto& [n, aligned] : std::vector<std::pair<std::size_t, std::size_t>>{
             {753, 16384 + 704}, {869, 16384 + 832}, {557, 16384 + 512}}) {
        require(run_single_request_to_completion(sched, tail(n)).matched_prefix_tokens == aligned,
                "in-pass aligned-end checkpoint on medium warm tail is reusable");
    }
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && active.used_slots() == 0,
            "release all warm tails");
}

void test_serial_branch_boundary() {
    KvBlockAllocator kv(256);
    ActiveSlotPool active(1);
    GdnCheckpointPool gdn(16);
    DFlashTipCache tips(4);
    RadixTree tree(kv, gdn, &tips, 2048);
    SchedulerConfig cfg;
    cfg.max_running = 1;
    cfg.prefill_chunk_size = cfg.checkpoint_interval = 2048;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);
    RequestSpec r;
    r.prompt_tokens = make_tokens(644, 3904);
    r.max_new_tokens = 1;
    const auto run = [&] { return run_single_request_to_completion(sched, r).matched_prefix_tokens; };
    require(run() == 0, "first request is cold");
    // All three requests diverge inside a previously compressed edge. Only
    // a completed replay through page 47 can supply its recurrent checkpoint.
    ++r.prompt_tokens[3033];
    require(run() == 2048, "common pages alone do not count as a cache hit");
    ++r.prompt_tokens[3033];
    require(run() == 3008, "reuse the last complete page of a previously seen branch");
    r.prompt_tokens.push_back(4);
    r.prompt_tokens[3670] += 1;
    const auto id = sched.submit_request(r);
    const auto branch = sched.next_step();
    require(branch.kind == StepPlan::Kind::PrefillChunk &&
                branch.prefill.request_id == id && branch.prefill.start_pos == 3008 &&
                branch.prefill.tokens.size() == 640,
            "pick a near-end branch before the guessed penultimate page");
    sched.finish_prefill_chunk(PrefillChunkResult{.request_id = id});
    const auto tail = sched.next_step();
    require(tail.kind == StepPlan::Kind::PrefillChunk && tail.prefill.start_pos == 3648 &&
                tail.prefill.tokens.size() == 257 && tail.prefill.is_final_chunk &&
                tail.prefill.in_pass_ckpt_offset == 256 && tail.prefill.in_pass_ckpt_slot >= 0,
            "finish observed branch tail in one pass while saving aligned-end checkpoint in-pass");
    sched.finish_prefill_chunk(PrefillChunkResult{.request_id = id, .first_generated_token = 11});
    require(sched.take_completed().size() == 1, "branch reaches completion");
    ++r.prompt_tokens[3670];
    require(run() == 3648, "branch checkpoint is usable on a later serial turn");
    require(run() == 3904, "aligned end is reusable");
    r.prompt_tokens.pop_back();
    ++r.prompt_tokens[3007];
    require(run() == 2048, "a one-token change before the new boundary invalidates it");
    ++r.prompt_tokens[3700];
    require(run() == 2944, "branch from a different predecessor");
    require(run() == 3840, "retain the penultimate checkpoint on exactly aligned replays");
    r.allow_prefix_reuse = false;
    require(run() == 0, "an opt-out bypasses serial checkpoints");
    sched.validate_invariants();
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && active.used_slots() == 0,
            "release serial checkpoints");
}

void test_shared_branch_boundary() {
    KvBlockAllocator kv(1024);
    ActiveSlotPool active(8);
    GdnCheckpointPool gdn(128);
    DFlashTipCache tips(8);
    RadixTree tree(kv, gdn, &tips, 2048);
    SchedulerConfig cfg;
    cfg.max_running = 8;
    cfg.prefill_chunk_size = cfg.checkpoint_interval = 2048;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);
    RequestSpec base;
    base.prompt_tokens = make_tokens(644, 3904);
    base.max_new_tokens = 1;
    const auto owner = sched.submit_request(base);
    // Shared through 3033 tokens. The final incomplete common page cannot be reused.
    ++base.prompt_tokens[3033];
    const auto other = sched.submit_request(base);
    int expected_start = 0;
    for (int n : {2048, 960}) {
        const auto plan = sched.next_step();
        require(plan.kind == StepPlan::Kind::PrefillChunk && plan.prefill.request_id == owner &&
                    plan.prefill.start_pos == static_cast<unsigned>(expected_start) &&
                    plan.prefill.tokens.size() == static_cast<std::size_t>(n) &&
                    plan.post_ops.size() == 1, "save at the last full common page");
        sched.finish_prefill_chunk({owner, std::nullopt});
        sched.validate_invariants();
        expected_start += n;
    }
    require(sched.cancel_request(owner), "release first branch");
    const auto next = sched.next_step();
    require(next.prefill.request_id == other && next.prefill.start_pos == 3008 &&
                next.pre_ops.size() == 1 && next.prefill.tokens.at(25) == base.prompt_tokens[3033],
            "restore at the branch and keep the first differing token private");
    require(sched.cancel_request(other), "cancel second branch in flight");
    sched.finish_prefill_chunk({other, std::nullopt});
    sched.validate_invariants();
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && active.used_slots() == 0,
            "release both branches");

    // A small common prefix is not worth cutting a long chunk in two.
    // A sibling that can already take the full checkpoint needs no extra save.
    for (bool full_sibling : {false, true}) {
        auto leader = sched.submit_request(base);
        auto sibling = base;
        ++sibling.prompt_tokens[full_sibling ? 1800 : 490];
        auto follower = sched.submit_request(sibling);
        auto last = full_sibling ? sched.submit_request(base) : 0;
        const auto step = sched.next_step();
        require(step.prefill.request_id == leader && step.prefill.tokens.size() == 2048 &&
                    step.post_ops.size() == 1, "keep full chunks when an early save is unnecessary");
        sched.finish_prefill_chunk({leader, std::nullopt});
        sched.cancel_request(leader);
        sched.cancel_request(follower);
        if (full_sibling) sched.cancel_request(last);
        require(sched.next_step().kind == StepPlan::Kind::Idle && sched.empty(),
                "release cancelled siblings before the next admission");
        sched.validate_invariants();
        tree.evict_all_unlocked();
    }
}

void test_concurrent_split_prefix() {
    KvBlockAllocator kv(512);
    ActiveSlotPool active(8);
    GdnCheckpointPool gdn(128);
    DFlashTipCache tips(8);
    RadixTree tree(kv, gdn, &tips, 2048);
    SchedulerConfig cfg;
    cfg.max_running = 8;
    cfg.prefill_chunk_size = cfg.checkpoint_interval = 2048;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);
    RequestSpec base;
    base.prompt_tokens = make_tokens(7021, 2374);
    base.max_new_tokens = 1;

    // This older branch splits the next prompt's first insertion into two
    // edges. There is no checkpoint at the split itself.
    RequestSpec older = base;
    ++older.prompt_tokens[1300];
    run_single_request_to_completion(sched, older);
    const auto old_prefix = tree.match_prefix(older.prompt_tokens, {}, true, false);
    require(old_prefix.matched_kv_pages.size() >= 20, "seed 20 common physical pages");
    tree.unlock_path(old_prefix.locked_node_id);

    const auto owner = sched.submit_request(base);
    ++base.prompt_tokens[2176];
    const auto follower = sched.submit_request(base);
    const auto first = sched.next_step();
    require(first.kind == StepPlan::Kind::PrefillChunk && first.prefill.request_id == owner &&
                first.prefill.tokens.size() == 2048 && first.prefill.start_pos == 0,
            "no GDN state at the earlier divergence");
    sched.finish_prefill_chunk({owner, std::nullopt});
    require(sched.cancel_request(owner), "release producer after saving new edge");
    const auto next = sched.next_step();
    require(next.kind == StepPlan::Kind::PrefillChunk && next.prefill.request_id == follower &&
                next.prefill.start_pos == 2048 && next.pre_ops.size() == 1,
            "reuse a checkpoint spanning a split without an intermediate checkpoint");
    const auto& pages = next.prefill.block_table_delta;
    require(pages.size() >= 32 &&
                std::equal(pages.begin(), pages.begin() + 20, old_prefix.matched_kv_pages.begin()) &&
                std::equal(pages.begin() + 20, pages.begin() + 32,
                           first.prefill.block_table_delta.begin() + 20),
            "use the canonical radix pages on both sides of the split");
    require(sched.cancel_request(follower), "cancel after split restore");
    sched.finish_prefill_chunk({follower, std::nullopt});
    sched.validate_invariants();
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && active.used_slots() == 0,
            "release split path and all private pages");
}

void test_concurrent_prefix_reuse() {
    // All callers arrive before a single page has reached the tree.
    KvBlockAllocator kv(512);
    ActiveSlotPool active(16);
    GdnCheckpointPool gdn(128);
    DFlashTipCache tips(16);
    RadixTree tree(kv, gdn, &tips, 2048);
    SchedulerConfig cfg;
    cfg.max_running = 16;
    cfg.prefill_chunk_size = cfg.checkpoint_interval = 2048;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);
    RequestSpec base;
    base.prompt_tokens = make_tokens(3333, 4096 + 97);
    base.max_new_tokens = 1;
    const auto owner = sched.submit_request(base);
    RequestSpec copy = base;
    copy.prompt_tokens[4096] += 1;
    const auto first = sched.submit_request(copy);
    copy.prompt_tokens.resize(4096 + 39);
    const auto second = sched.submit_request(copy);
    const auto cancelled = sched.submit_request(copy);

    // Divergence within a single page, a different loop, vision, no reuse, and
    // an exact page-end prompt (still needs a final logit).
    copy = base;
    copy.prompt_tokens[4095] += 1;
    const auto partial = sched.submit_request(copy);
    copy = base;
    copy.page_vision_hashes.assign(copy.prompt_tokens.size() / kPageSize, 123u);
    const auto image = sched.submit_request(copy);
    copy = base;
    copy.allow_prefix_reuse = false;
    const auto no_reuse = sched.submit_request(copy);
    copy = base;
    copy.prompt_tokens.resize(4096);
    const auto aligned = sched.submit_request(copy);

    std::vector<std::int32_t> prefix_pages;
    int checkpoint = -1;
    for (int step = 0; step < 2; ++step) {
        const auto plan = sched.next_step();
        const auto& pf = plan.prefill;
        require(plan.kind == StepPlan::Kind::PrefillChunk && pf.request_id == owner &&
                    pf.tokens.size() == 2048 && plan.post_ops.size() == 1,
                "one cold owner fills both checkpoint intervals");
        prefix_pages.insert(prefix_pages.end(), pf.block_table_delta.begin(),
                            pf.block_table_delta.end());
        checkpoint = plan.post_ops[0].ckpt_slot;
        if (step == 1) require(sched.cancel_request(owner), "cancel owner while saving");
        sched.finish_prefill_chunk({owner, std::nullopt});
        sched.validate_invariants();
    }
    const auto metrics = tree.metrics();
    require(metrics.cached_tokens_total == 3 * 4096 + 2 * 2048,
            "count the shared prefix once per eligible admission");
    require(metrics.prompt_tokens_total == 8 * 4096 + 5 * 97 + 2 * 39,
            "checkpoint sharing must not duplicate prompt accounting");
    require(sched.cancel_request(cancelled), "cancel a follower before restore");
    sched.validate_invariants();
    const auto pack = sched.next_step();
    require(pack.kind == StepPlan::Kind::PrefillBatch && pack.prefill_batch.size() == 2 &&
                pack.pre_ops.size() == 2, "both branches can finish in a single packed forward");
    for (std::size_t i = 0; i < 2; ++i) {
        const auto& pf = pack.prefill_batch[i];
        require(pf.request_id == (i == 0 ? first : second) && pf.start_pos == 4096 &&
                    pf.tokens.size() == (i == 0 ? 97 : 39) && pf.is_final_chunk &&
                    !pf.reset_active_slot && pf.block_table_offset == 0 &&
                    pf.block_table_delta.size() > prefix_pages.size() &&
                    std::equal(prefix_pages.begin(), prefix_pages.end(), pf.block_table_delta.begin()),
                "the first step installs the full shared table and each private tail");
        require(pack.pre_ops[i].ckpt_slot == checkpoint, "restore the last common checkpoint");
    }
    const std::vector<PrefillChunkResult> results{{first, 17}, {second, 18}};
    sched.finish_prefill_batch(results);
    const auto completed = sched.take_completed();
    require(completed.size() == 4, "producer, cancelled follower and two completed tails");
    for (const auto& done : completed) {
        require(done.matched_prefix_tokens == (done.request_id == owner ? 0u : 4096u),
                "completion retains actual prefix reuse");
    }
    for (auto id : {partial, image, no_reuse, aligned}) {
        require(sched.cancel_request(id), "cancel remaining branch");
    }
    require(sched.next_step().kind == StepPlan::Kind::Idle, "drain remaining branches");
    const auto rest = sched.take_completed();
    require(rest.size() == 4, "all remaining branches released");
    for (const auto& done : rest) {
        const bool shared = done.request_id == partial || done.request_id == aligned;
        require(done.matched_prefix_tokens == (shared ? 2048u : 0u),
                "respect the last token, page contents, loop, vision and reuse policy");
    }
    sched.validate_invariants();
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && active.used_slots() == 0,
            "release all shared locks, KV pages and checkpoint slots");
}

void test_tip_lookup_at_restore() {
    KvBlockAllocator kv(16);
    ActiveSlotPool active(2);
    GdnCheckpointPool gdn(4);
    DFlashTipCache tips(1);
    RadixTree tree(kv, gdn, &tips, 64);
    SchedulerConfig cfg;
    cfg.max_running = 2;
    cfg.checkpoint_interval = 64;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);

    auto cache_page = [&](const std::vector<TokenId>& tokens) {
        const auto page = kv.alloc_one();
        const auto id = tree.insert_or_attach(tree.root_id(), tokens, std::span(&page, 1), gdn.alloc());
        kv.decref(page);
        return id;
    };
    RequestSpec spec;
    spec.prompt_tokens = make_tokens(42, 64);
    const auto first_leaf = cache_page(spec.prompt_tokens);
    const auto other_leaf = cache_page(make_tokens(43, 64));
    const auto tip = tips.allocate_or_replace(first_leaf);
    spec.prompt_tokens.push_back(90);
    spec.max_new_tokens = 1;
    spec.has_vision = true; // exercise independent prefill chunks for the two admitted requests
    sched.submit_request(spec);
    sched.submit_request(spec);
    auto first = sched.next_step();
    require(first.pre_ops.size() == 1 && first.pre_ops[0].dflash_tip_slot == tip, "warm tip restore");
    sched.finish_prefill_chunk({first.prefill.request_id, 91});
    require(tips.allocate_or_replace(other_leaf) == tip, "tip slot reassigned");
    auto second = sched.next_step();
    require(second.pre_ops.size() == 1 && second.pre_ops[0].dflash_tip_slot == -1, "cold tip restore after eviction");
    sched.finish_prefill_chunk({second.prefill.request_id, 92});
    require(sched.empty() && active.used_slots() == 0, "both active slots released");
    sched.validate_invariants();
}

// ---- Test 9: Adaptive Load-Aware Prefill Chunking & Warm-Tail PrefillBatch Packing ----
void test_9_adaptive_mixed_chunking_and_warm_batch() {
    KvBlockAllocator kv(8192);
    ActiveSlotPool active(32);
    GdnCheckpointPool gdn(512);
    DFlashTipCache tips(64);
    RadixTree tree(kv, gdn, &tips, 2048);

    SchedulerConfig cfg;
    cfg.max_running = 32;
    cfg.prefill_chunk_size = 2048;
    cfg.mixed_prefill_chunk_size = 384;
    cfg.high_load_mixed_prefill_chunk_size = 256;
    cfg.high_load_decode_threshold = 8;
    cfg.checkpoint_interval = 2048;
    cfg.decode_priority_ratio = 2;
    cfg.short_prefill_threshold = 512;
    cfg.min_uncached_prompt_split_tokens = 128;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);

    // 9A: Standalone 16K cold prefill (decoding_ == 0) must use full 2048-token chunks (0% loss).
    {
        RequestSpec standalone;
        standalone.prompt_tokens = make_tokens(9010, 16384);
        standalone.max_new_tokens = 2;
        (void)sched.submit_request(std::move(standalone));
        int full_2048_chunks = 0;
        while (!sched.empty()) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::PrefillChunk) {
                if (p.prefill.tokens.size() == 2048u) {
                    ++full_2048_chunks;
                }
                sched.finish_prefill_chunk(PrefillChunkResult{
                    p.prefill.request_id,
                    p.prefill.is_final_chunk ? std::optional<TokenId>(dims::kEosToken) : std::nullopt});
            } else if (p.kind == StepPlan::Kind::DecodeBatch) {
                std::vector<DecodeStepResult> dr;
                for (const auto& e : p.decode_entries) {
                    dr.push_back(DecodeStepResult{e.request_id, {dims::kEosToken}, false});
                }
                (void)sched.finish_decode_step(dr);
            }
        }
        require(full_2048_chunks == 8,
                "standalone 16K prefill must run 8 full 2048 chunks (in-pass A-64 checkpoint), got " +
                    std::to_string(full_2048_chunks));
        (void)sched.take_completed();
    }

    // 9B: Mixed 16K cold prefill + 4 active decode streams -> dynamically shrinks to 384-tok chunks
    // while decodes run, then immediately expands back to full 2048-tok chunks once decodes end.
    {
        std::uint32_t tok = 100;
        for (int i = 0; i < 4; ++i) {
            RequestSpec r;
            r.prompt_tokens = make_tokens(static_cast<std::uint32_t>(9100 + i), 100);
            r.max_new_tokens = 20;  // Finishes mid-prefill so we verify recovery back to 2048.
            (void)sched.submit_request(std::move(r));
        }
        // Pack all 4 short prompts into 1 PrefillBatch.
        StepPlan pb = sched.next_step();
        require(pb.kind == StepPlan::Kind::PrefillBatch && pb.prefill_batch.size() == 4u,
                "4 short prompts pack into 1 PrefillBatch");
        std::vector<PrefillChunkResult> pcrs;
        for (const auto& pf : pb.prefill_batch) {
            pcrs.push_back(PrefillChunkResult{pf.request_id, static_cast<TokenId>(tok++)});
        }
        sched.finish_prefill_batch(pcrs);
        require(sched.decoding_count() == 4u, "4 streams actively decoding");

        RequestSpec long_req;
        long_req.prompt_tokens = make_tokens(9200, 16384);
        long_req.max_new_tokens = 2;
        const std::uint64_t long_id = sched.submit_request(std::move(long_req));

        int mixed_chunks_seen = 0;
        int recovered_2048_chunks = 0;
        std::size_t max_chunk_while_decoding = 0;
        while (!sched.empty()) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::PrefillChunk) {
                require(p.prefill.request_id == long_id, "prefill belongs to long_req");
                const std::size_t len = p.prefill.tokens.size();
                if (sched.decoding_count() > 0) {
                    max_chunk_while_decoding = std::max(max_chunk_while_decoding, len);
                    ++mixed_chunks_seen;
                } else if (len == 2048u) {
                    ++recovered_2048_chunks;
                }
                sched.finish_prefill_chunk(PrefillChunkResult{
                    p.prefill.request_id,
                    p.prefill.is_final_chunk ? std::optional<TokenId>(dims::kEosToken) : std::nullopt});
            } else if (p.kind == StepPlan::Kind::DecodeBatch) {
                std::vector<DecodeStepResult> dr;
                for (const auto& e : p.decode_entries) {
                    dr.push_back(DecodeStepResult{e.request_id, {static_cast<TokenId>(tok++)}, false});
                }
                (void)sched.finish_decode_step(dr);
            }
        }
        require(mixed_chunks_seen >= 6, "must run multiple adaptive mixed chunks while decoding");
        require(max_chunk_while_decoding == 384u,
                "mixed chunk while 4 streams decode must be capped at 384, got " +
                    std::to_string(max_chunk_while_decoding));
        require(recovered_2048_chunks >= 4,
                "after decode streams finish, remaining long prefill must recover to 2048 chunks, got " +
                    std::to_string(recovered_2048_chunks));
        (void)sched.take_completed();
    }

    // 9C: High-load (>= 8 active decode streams) steps down further to 256-tok chunks.
    {
        std::uint32_t tok = 500;
        for (int i = 0; i < 8; ++i) {
            RequestSpec r;
            r.prompt_tokens = make_tokens(static_cast<std::uint32_t>(9300 + i), 80);
            r.max_new_tokens = 200;
            (void)sched.submit_request(std::move(r));
        }
        StepPlan pb = sched.next_step();
        require(pb.kind == StepPlan::Kind::PrefillBatch && pb.prefill_batch.size() == 8u,
                "8 short prompts pack into 1 PrefillBatch");
        std::vector<PrefillChunkResult> pcrs;
        for (const auto& pf : pb.prefill_batch) {
            pcrs.push_back(PrefillChunkResult{pf.request_id, static_cast<TokenId>(tok++)});
        }
        sched.finish_prefill_batch(pcrs);
        require(sched.decoding_count() == 8u, "8 streams actively decoding");

        RequestSpec long_req;
        long_req.prompt_tokens = make_tokens(9400, 4096);
        long_req.max_new_tokens = 2;
        const std::uint64_t long_id = sched.submit_request(std::move(long_req));

        bool saw_256 = false;
        while (true) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::PrefillChunk) {
                require(p.prefill.request_id == long_id, "long_id prefill");
                require(p.prefill.tokens.size() == 256u,
                        "high-load (B=8) mixed chunk must be 256, got " +
                            std::to_string(p.prefill.tokens.size()));
                saw_256 = true;
                sched.finish_prefill_chunk(PrefillChunkResult{p.prefill.request_id, std::nullopt});
                break;
            } else if (p.kind == StepPlan::Kind::DecodeBatch) {
                std::vector<DecodeStepResult> dr;
                for (const auto& e : p.decode_entries) {
                    dr.push_back(DecodeStepResult{e.request_id, {static_cast<TokenId>(tok++)}, false});
                }
                (void)sched.finish_decode_step(dr);
            }
        }
        require(saw_256, "observed 256-tok high-load adaptive chunk");
        for (std::uint64_t id = 1; id <= 30; ++id) (void)sched.cancel_request(id);
        require(sched.next_step().kind == StepPlan::Kind::Idle, "9C drained cleanly");
        (void)sched.take_completed();
    }

    // 9D: Warm-tail single-pass & concurrent warm PrefillBatch packing.
    // Seed a 16,000-token prefix (aligned_prompt_end = 15,936), then send 4 concurrent warm
    // follow-up requests each with 74 uncached tokens (total 16,010, < 192 uncached threshold):
    // all 4 must skip the redundant 64+10 split and pack into one single PrefillBatch.
    {
        const auto base_prefix = make_tokens(9500, 15980);
        RequestSpec seed;
        seed.prompt_tokens = base_prefix;
        seed.max_new_tokens = 1;
        auto seed_done = run_single_request_to_completion(sched, std::move(seed), 9501);
        require(seed_done.matched_prefix_tokens == 0, "warm-batch seed cold");

        for (int i = 0; i < 4; ++i) {
            auto warm = base_prefix;
            warm.resize(15936);
            auto tail = make_tokens(static_cast<std::uint32_t>(9600 + i), 74);
            warm.insert(warm.end(), tail.begin(), tail.end());
            RequestSpec wr;
            wr.prompt_tokens = std::move(warm);
            wr.max_new_tokens = 2;
            (void)sched.submit_request(std::move(wr));
        }

        StepPlan wp = sched.next_step();
        require(wp.kind == StepPlan::Kind::PrefillBatch && wp.prefill_batch.size() == 4u,
                "4 concurrent warm follow-ups (74 uncached tok each) must pack into ONE PrefillBatch");
        std::vector<PrefillChunkResult> pcrs;
        for (const auto& pf : wp.prefill_batch) {
            require(pf.start_pos == 15936u && pf.tokens.size() == 74u && pf.is_final_chunk,
                    "each warm follow-up must run in 1 unsplit 74-tok pass");
            pcrs.push_back(PrefillChunkResult{pf.request_id, dims::kEosToken});
        }
        sched.finish_prefill_batch(pcrs);
        require(sched.empty(), "all 4 warm follow-ups finished in 1 step");
        (void)sched.take_completed();
    }

    // Mixed final and partial warm tails. A checkpoint split must not serialize the entire wave.
    {
        const auto prefix = make_tokens(9500, 15936);
        auto continuation = [&](std::uint32_t seed, std::size_t n) {
            RequestSpec request;
            request.prompt_tokens = prefix;
            const auto tail = make_tokens(seed, n);
            request.prompt_tokens.insert(request.prompt_tokens.end(), tail.begin(), tail.end());
            request.max_new_tokens = 1;
            return request;
        };
        for (auto seed : {9700, 9701, 9702}) {
            sched.submit_request(continuation(seed, 209));
        }
        const auto short_id = sched.submit_request(continuation(9703, 74));
        // With in-pass aligned-end checkpoints, all 4 warm tails (3x209 + 74 = 701 <= 2048)
        // finish in ONE single PrefillBatch without splitting off a separate 17-token tail pass.
        {
            const auto plan = sched.next_step();
            require(plan.kind == StepPlan::Kind::PrefillBatch && plan.prefill_batch.size() == 4u,
                    "all 4 warm tails must pack into ONE single PrefillBatch");
            require(StepPlan::deserialize(plan.serialize()) == plan, "in-pass batch round-trip");
            require(plan.pre_ops.size() == 4u && plan.post_ops.empty(),
                    "restore once per row; aligned-end checkpoints saved in-pass");
            std::vector<PrefillChunkResult> results;
            for (const auto& pf : plan.prefill_batch) {
                const bool short_tail = pf.request_id == short_id;
                require(!pf.reset_active_slot && pf.start_pos == 15936u &&
                            pf.tokens.size() == (short_tail ? 74u : 209u) && pf.is_final_chunk &&
                            pf.in_pass_ckpt_offset == (short_tail ? 0u : 192u) &&
                            (short_tail ? (pf.in_pass_ckpt_slot < 0) : (pf.in_pass_ckpt_slot >= 0)),
                        "each row runs in one pass with in-pass checkpoint on >=192-tok tails");
                results.push_back({pf.request_id, std::optional<TokenId>(123)});
            }
            sched.finish_prefill_batch(results);
            const auto done = sched.take_completed();
            require(done.size() == 4u, "all 4 warm tails complete in 1 pass");
            sched.validate_invariants();
        }
        for (auto seed : {9700, 9701, 9702}) {
            const auto hit = run_single_request_to_completion(sched, continuation(seed, 209));
            require(hit.matched_prefix_tokens == 16128u,
                    "a packed aligned-end checkpoint must restore the correct branch");
        }
    }

    // 9E: Short PrefillBatch waves arriving while decoding_ > 0 must respect mixed_prefill_chunk_size
    // (384) so packed prefills never stall active decoders, and expand back to full 2048 when idle.
    {
        for (int i = 0; i < 2; ++i) {
            RequestSpec r;
            r.prompt_tokens = make_tokens(static_cast<std::uint32_t>(9800 + i), 84);
            r.max_new_tokens = 8;
            (void)sched.submit_request(std::move(r));
        }
        StepPlan p0 = sched.next_step();
        require(p0.kind == StepPlan::Kind::PrefillBatch && p0.prefill_batch.size() == 2u,
                "9E initial 2 requests pack into 1 PrefillBatch");
        std::vector<PrefillChunkResult> r0;
        for (const auto& pf : p0.prefill_batch) {
            r0.push_back(PrefillChunkResult{pf.request_id, 500});
        }
        sched.finish_prefill_batch(r0);
        require(sched.decoding_count() == 2u, "9E 2 requests actively decoding");

        for (int i = 0; i < 22; ++i) {
            RequestSpec r;
            r.prompt_tokens = make_tokens(static_cast<std::uint32_t>(9820 + i), 84);
            r.max_new_tokens = 2;
            (void)sched.submit_request(std::move(r));
        }
        StepPlan p1 = sched.next_step();
        std::size_t packed_toks = 0;
        for (const auto& pf : p1.prefill_batch) packed_toks += pf.tokens.size();
        require(p1.kind == StepPlan::Kind::PrefillBatch && p1.prefill_batch.size() == 4u &&
                    packed_toks == 336u && packed_toks <= 384u,
                "9E short PrefillBatch while decoding_>0 must respect mixed_prefill_chunk_size (384), got batch=" +
                    std::to_string(p1.prefill_batch.size()) + " toks=" + std::to_string(packed_toks));
        std::vector<PrefillChunkResult> r1;
        for (const auto& pf : p1.prefill_batch) {
            r1.push_back(PrefillChunkResult{pf.request_id, dims::kEosToken});
        }
        sched.finish_prefill_batch(r1);
        while (!sched.empty()) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::PrefillBatch) {
                std::vector<PrefillChunkResult> rb;
                for (const auto& pf : p.prefill_batch) {
                    rb.push_back(PrefillChunkResult{pf.request_id, dims::kEosToken});
                }
                sched.finish_prefill_batch(rb);
            } else if (p.kind == StepPlan::Kind::PrefillChunk) {
                sched.finish_prefill_chunk(PrefillChunkResult{p.prefill.request_id, dims::kEosToken});
            } else if (p.kind == StepPlan::Kind::DecodeBatch) {
                std::vector<DecodeStepResult> dr;
                for (const auto& e : p.decode_entries) {
                    dr.push_back(DecodeStepResult{e.request_id, {dims::kEosToken}, false});
                }
                (void)sched.finish_decode_step(dr);
            }
        }
        (void)sched.take_completed();
    }

    sched.validate_invariants();
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && tips.used_slots() == 0,
            "Test 9 zero leaks");
    std::cout << "  [PASS] Test 9: Adaptive mixed chunking (2048 -> 384 -> 256 -> 2048), "
                 "warm-tail 1-pass & full-2048 short PrefillBatch packing\n";
}

// ---- Test 10: Anti-Thrash Multi-Tenant Cache Churn & TinyLFU Scan Resistance ----
void test_10_anti_thrash_churn_and_tinylfu() {
    // Tight KV & GDN pool replicating bounded multi-tenant eviction pressure:
    //   8 hot 16K sessions = 8 * 256 = 2,048 KV pages (~72 GDN checkpoints at 2048 stride + A-64/A)
    //   1 in-flight 128K cold scan = 2,048 KV pages (64 GDN checkpoints)
    //   Total pool: 4,608 KV pages (294,912 tokens) and 150 GDN checkpoint slots.
    //   When a 2nd one-shot 128K cold scan arrives, eviction must purge Scan #1 (cold tier) and
    //   retain 100% (8/8) of the hot multi-turn agentic sessions.
    constexpr std::size_t kKvPages = 4608;
    constexpr std::size_t kGdnSlots = 150;
    KvBlockAllocator kv(kKvPages);
    ActiveSlotPool active(32);
    GdnCheckpointPool gdn(kGdnSlots);
    DFlashTipCache tips(64);
    RadixTree tree(kv, gdn, &tips, 2048);

    SchedulerConfig cfg;
    cfg.max_running = 32;
    cfg.prefill_chunk_size = 2048;
    cfg.checkpoint_interval = 2048;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);

    // 1. Prime 8 distinct 16K agentic sessions (Turn 1 cold) and warm them (Turn 2 hit -> hot).
    std::vector<std::vector<TokenId>> hot_prefixes(8);
    for (std::size_t s = 0; s < 8; ++s) {
        hot_prefixes[s] = make_tokens(static_cast<std::uint32_t>(1000 + s), 16000);
        RequestSpec t1;
        t1.prompt_tokens = hot_prefixes[s];
        t1.max_new_tokens = 4;
        (void)run_single_request_to_completion(sched, std::move(t1), static_cast<std::uint32_t>(s + 1));
    }
    for (std::size_t s = 0; s < 8; ++s) {
        auto t2_prompt = hot_prefixes[s];
        auto q2 = make_tokens(static_cast<std::uint32_t>(2000 + s), 40);
        t2_prompt.insert(t2_prompt.end(), q2.begin(), q2.end());
        RequestSpec t2;
        t2.prompt_tokens = std::move(t2_prompt);
        t2.max_new_tokens = 4;
        auto done = run_single_request_to_completion(sched, std::move(t2), static_cast<std::uint32_t>(s + 10));
        const double hit = static_cast<double>(done.matched_prefix_tokens) /
                           static_cast<double>(done.prompt_tokens);
        require(hit > 0.99, "Turn 2 hot session warmup hit expected >99%, got " + std::to_string(hit));
    }

    // 2. Interleave 2 giant one-shot 128K (131,072-token) cold scans.
    //    Scan #1 fills the remaining capacity; Scan #2 forces heavy KV + GDN eviction.
    for (int scan = 0; scan < 2; ++scan) {
        RequestSpec cold_scan;
        cold_scan.prompt_tokens = make_tokens(static_cast<std::uint32_t>(50000 + scan), 131072);
        cold_scan.max_new_tokens = 2;
        auto done = run_single_request_to_completion(sched, std::move(cold_scan),
                                                     static_cast<std::uint32_t>(51000 + scan));
        require(done.matched_prefix_tokens == 0, "one-shot 128K scan must be cold");
    }

    const RadixMetrics post_scan = tree.metrics();
    require(post_scan.evicted_tokens_total > 0 && post_scan.evicted_gdn_slots_total > 0,
            "2x128K scans in bounded pool must actually exercise KV + GDN eviction");

    // 3. Turn 3 across all 8 hot agentic sessions -> must retain 8/8 (>99% hit rate).
    std::size_t hot_retained = 0;
    std::size_t total_t3_prompt = 0;
    std::size_t total_t3_cached = 0;
    for (std::size_t s = 0; s < 8; ++s) {
        auto t3_prompt = hot_prefixes[s];
        auto q3 = make_tokens(static_cast<std::uint32_t>(3000 + s), 48);
        t3_prompt.insert(t3_prompt.end(), q3.begin(), q3.end());
        RequestSpec t3;
        t3.prompt_tokens = std::move(t3_prompt);
        t3.max_new_tokens = 4;
        auto done = run_single_request_to_completion(sched, std::move(t3), static_cast<std::uint32_t>(s + 20));
        total_t3_prompt += done.prompt_tokens;
        total_t3_cached += done.matched_prefix_tokens;
        const double hit = static_cast<double>(done.matched_prefix_tokens) /
                           static_cast<double>(done.prompt_tokens);
        if (hit > 0.99) {
            ++hot_retained;
        }
    }
    const double t3_hit_pct = 100.0 * static_cast<double>(total_t3_cached) /
                              static_cast<double>(total_t3_prompt);
    require(hot_retained == 8u && t3_hit_pct > 99.0,
            "All 8 hot agentic sessions must survive 2x128K cold scans (retained=" +
                std::to_string(hot_retained) + "/8, hit=" + std::to_string(t3_hit_pct) + "%)");

    // 4. Verify stale hot sessions DO eventually demote after >256 idle requests (no immortal leak).
    {
        KvBlockAllocator skv(128);
        GdnCheckpointPool sgdn(16);
        RadixTree stree(skv, sgdn, nullptr, 1024);

        const auto old_hot = make_tokens(60001, 1024);
        std::vector<std::int32_t> p_old;
        require(skv.alloc_n(16, p_old), "alloc old_hot");
        const RadixNodeId n_old = stree.insert_or_attach(stree.root_id(), old_hot, p_old, sgdn.alloc());
        skv.decref_many(p_old);
        // Hit old_hot once so it becomes hot.
        auto m1 = stree.match_prefix(old_hot);
        require(m1.matched_tokens == 1024, "old_hot hit");
        stree.unlock_path(m1.locked_node_id);

        // Advance request_epoch_ past kHotIdleRequestWindow (256) with unrelated misses.
        for (int i = 0; i < 270; ++i) {
            stree.record_match_metrics(64, 0);
        }

        // Insert a fresh deeper cold node; old_hot has demoted to cold & is older + shallower -> evicted first.
        const auto fresh_deep = make_tokens(60002, 2048);
        std::vector<std::int32_t> p_fresh;
        require(skv.alloc_n(32, p_fresh), "alloc fresh_deep");
        const RadixNodeId n_fresh = stree.insert_or_attach(stree.root_id(), fresh_deep, p_fresh, sgdn.alloc());
        skv.decref_many(p_fresh);

        (void)stree.evict_kv_pages(skv.free_pages() + 16);
        require(stree.find_node(n_old) == nullptr, "ancient idle hot node must demote and evict cleanly");
        require(stree.find_node(n_fresh) != nullptr, "fresh deep node survives");
        stree.evict_all_unlocked();
        require(skv.used_pages() == 0 && sgdn.used_slots() == 0, "stale test zero leaks");
        stree.validate_invariants();
    }

    sched.validate_invariants();
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && tips.used_slots() == 0 &&
                active.used_slots() == 0,
            "Test 10 zero leaks");
    std::cout << std::fixed << std::setprecision(2)
              << "  [PASS] Test 10: Anti-thrash cache churn (8 hot 16K + 2x128K cold scans in "
              << kKvPages << " KV pages / " << kGdnSlots << " GDN slots) -> "
              << hot_retained << "/8 retained (" << t3_hit_pct
              << "% hit), evicted_toks=" << post_scan.evicted_tokens_total
              << ", stale demotion ok, 0 leaks\n";
}


void test_host_terminal_batch() {
    KvBlockAllocator kv(64);
    ActiveSlotPool active(2);
    GdnCheckpointPool gdn(16);
    DFlashTipCache tips(2);
    RadixTree tree(kv, gdn, &tips, 1024);
    SchedulerConfig cfg;
    cfg.max_running = 2;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);
    for (const std::size_t length : {64, 62}) {
        for (int i = 0; i < 2; ++i) {
            RequestSpec spec;
            spec.prompt_tokens = make_tokens(90 + i, length);
            sched.submit_request(std::move(spec));
        }
        auto p = sched.next_step();
        require(p.kind == StepPlan::Kind::PrefillBatch && p.prefill_batch.size() == 2,
                "pack two independent short prompts");
        std::vector<PrefillChunkResult> first;
        for (const auto& pf : p.prefill_batch) first.push_back({pf.request_id, 31});
        sched.finish_prefill_batch(first);
        p = sched.next_step();
        require(p.kind == StepPlan::Kind::DecodeBatch && p.decode_entries.size() == 2,
                "both rows need decode");
        std::vector<DecodeStepResult> rows;
        for (const auto& e : p.decode_entries) {
            rows.push_back({e.request_id, {32, dims::kEosToken}, true,
                            FinishReason::StopToken, false});
        }
        auto bad = rows;
        bad.back().allow_gen_end_checkpoint = true;
        require_throws([&] { sched.finish_host_terminal(bad); }, "uncomputed checkpoint");
        require_throws([&] { sched.finish_host_terminal({rows.data(), 1}); }, "partial batch");
        bad = rows;
        bad.back().request_id = rows.front().request_id;
        require_throws([&] { sched.finish_host_terminal(bad); }, "duplicate request");
        require(sched.step_in_flight() && sched.take_completed().empty(), "batch remains atomic");

        if (length == 62) {
            require_throws([&] { sched.finish_host_terminal(rows); }, "aligned page end");
            for (auto& row : rows) row.allow_gen_end_checkpoint = true;
            const auto saves = sched.finish_decode_step(rows);
            require(saves.size() == 2, "aligned pages need actual forward checkpoints");
        } else {
            require(sched.cancel_request(rows.back().request_id), "cancel in-flight row");
            const auto cached = tree.cached_node_count();
            sched.finish_host_terminal(rows);
            require(tree.cached_node_count() == cached, "no terminal-only states in radix");
        }
        const auto completed = sched.take_completed();
        require(completed.size() == 2 && sched.empty() && active.used_slots() == 0, "slot release");
        for (std::size_t i = 0; i < completed.size(); ++i) {
            const auto reason = length == 64 && i == 1 ? FinishReason::Cancelled
                                                        : FinishReason::StopToken;
            require(completed[i].finish_reason == reason &&
                        completed[i].generated_tokens == std::vector<TokenId>{31, 32, dims::kEosToken},
                    "terminal token accounting and cancellation");
        }
        sched.validate_invariants();
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0, "no held uncomputed pages");
    }
}

void test_dsa_launch_plan() {
    using kernels::select_mtp_keys_bucket;
    int previous = 0;
    for (int limit : {2048, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576}) {
        require(select_mtp_keys_bucket(previous + 1, dims::kMaxPos) == limit &&
                    select_mtp_keys_bucket(limit, dims::kMaxPos) == limit,
                "DSA graph bucket boundaries");
        previous = limit;
    }
    require(select_mtp_keys_bucket(49000, dims::kMaxPos) == 65536 &&
                select_mtp_keys_bucket(49000, 50176) == 50176 &&
                select_mtp_keys_bucket(1, 1024) == 1024,
            "DSA graph bucket respects capacity");

    using kernels::dsa_score_capacity;
    require(dsa_score_capacity(2048, 2048, 0) == 2048, "dense rows need no score scratch");
    for (int stride : {2112, 65536, 81024, 1048576}) {
        const auto bytes = stride * sizeof(float);
        require(dsa_score_capacity(4, stride, bytes - 1) == 0, "reject a partial score row");
        require(dsa_score_capacity(7, stride, bytes * 7) == 7, "small batches stay together");
        for (int total : {1, 2, 4, 9, 17, 256, 2048}) {
            for (int rows : {1, 3, 4, 8, 11, 64, 67, 256, 4096}) {
                const int cap = dsa_score_capacity(total, stride, bytes * rows);
                require(cap > 0 && cap <= std::min(rows, total), "DSA chunk bounds and progress");
                if (rows >= 8 && rows < total) {
                    require(cap % 8 == 0 && cap + 8 > rows, "DSA workspace tile packing");
                }
            }
        }
    }
}

void test_pool_sizing() {
    using engine::kGiB;
    using engine::plan_pools;
    // Per-rank TP=2 fixture with native FP8 trunk KV and BF16 MTP.
    constexpr std::uint64_t page = (8 * (528 + 132) + 1024 + 132) * 64;
    constexpr std::uint64_t slot = 32 * (12 * 64 * 128 + 8448 * 3) * 2;
    const engine::PoolOffer spark{{16384, kGiB, page, slot, 0, 0}, 84 * kGiB, 121 * kGiB};
    auto plan = plan_pools(spark, spark);
    require(plan.pages == 65536 && plan.checkpoints == 2048, "large host cache caps (slot_cap=2048)");
    require(engine::pool_headroom(96 * kGiB - 1) == 8 * kGiB &&
                engine::pool_headroom(96 * kGiB) == 24 * kGiB,
            "headroom threshold uses total memory");
    auto peer = spark;
    peer.total_bytes = 95 * kGiB;
    plan = plan_pools(spark, peer);
    require(plan.pages == 32768 && plan.checkpoints == 1024, "smaller rank limits page and slot caps");
    peer.total_bytes = 96 * kGiB;
    plan = plan_pools(spark, peer);
    require(plan.pages == 65536 && plan.checkpoints == 2048, "96 GiB is inclusive with slot_cap=2048");

    for (const int total : {48, 96, 121}) {
        for (int free = 1; free < total; ++free) {
            peer.total_bytes = total * kGiB;
            peer.free_bytes = free * kGiB;
            if (free <= (total < 96 ? 10 : 26)) {
                require_throws([&] { plan_pools(spark, peer); }, "insufficient rank headroom");
                continue;
            }
            const auto a = plan_pools(spark, peer);
            const auto b = plan_pools(peer, spark);
            const auto used = a.pages * page + a.checkpoints * slot;
            require(a.pages > 0 && a.pages == b.pages && a.checkpoints == b.checkpoints,
                    "both TP ranks agree on physical ranges");
            require(used <= std::min(peer.budget(), spark.budget()) &&
                        used + peer.layout.fixed_bytes + engine::pool_headroom(peer.total_bytes) <=
                            peer.free_bytes,
                    "auto pools leave headroom on both ranks");
        }
    }

    auto manual = spark;
    manual.layout.requested_pages = 70000;
    manual.layout.requested_checkpoints = 3500;
    plan = plan_pools(manual, manual);
    require(plan.pages == 70000 && plan.checkpoints == 3500,
            "explicit overrides within headroom budget bypass caps");
    auto over_budget = spark;
    over_budget.layout.requested_pages = 70000;
    over_budget.layout.requested_checkpoints = 4500;
    require_throws([&] { plan_pools(over_budget, over_budget); },
                   "explicit dual overrides exceeding headroom budget must throw");
    require_throws([&] { plan_pools(spark, manual); }, "TP override mismatch");
    manual.layout.requested_pages = 0;
    manual.layout.requested_checkpoints = 4500;
    plan = plan_pools(manual, manual);
    require(plan.checkpoints == 4500 && plan.pages == (manual.budget() - 4500 * slot) / page,
            "reserve explicit GDP slots before allocating KV");
    manual.layout.requested_pages = 80000;
    manual.layout.requested_checkpoints = 0;
    plan = plan_pools(manual, manual);
    require(plan.pages == 80000 && plan.checkpoints == 2048,
            "auto GDP slots respect slot_cap=2048 after reserving explicit KV pages");
    manual.layout.requested_pages = 135000;
    plan = plan_pools(manual, manual);
    require(plan.pages == 135000 && plan.checkpoints == (manual.budget() - 135000 * page) / slot,
            "reserve explicit KV pages before allocating GDP");
    manual.free_bytes = 32 * kGiB;
    require_throws([&] { plan_pools(manual, manual); }, "unaffordable mixed override");
    peer = spark;
    peer.layout.page_bytes += 64;
    require_throws([&] { plan_pools(spark, peer); }, "TP layout mismatch");
    peer.layout.page_bytes = 0;
    require_throws([&] { plan_pools(peer, peer); }, "missing page footprint");

    KvBlockAllocator kv(65536);
    GdnCheckpointPool gdp(4096);
    for (int i = 0; i < 65536; ++i) require(kv.alloc_one() == i, "full KV page id range");
    for (int i = 0; i < 4096; ++i) require(gdp.alloc() == i, "full GDP slot id range");
    require(kv.alloc_one() == -1 && gdp.alloc() == -1, "expanded pool bounds");
    kv.validate_invariants();
    gdp.validate_invariants();
}

// ---- Test 11: Rolling 64-tok gen_end GDP checkpointing (off-page retention + 0 leaks) ----
void test_11_rolling_gen_end_checkpoint() {
    KvBlockAllocator kv(1024);
    ActiveSlotPool active(8);
    GdnCheckpointPool gdn(64);
    DFlashTipCache tips(8);
    RadixTree tree(kv, gdn, &tips, 4096);

    SchedulerConfig cfg;
    cfg.max_running = 8;
    cfg.prefill_chunk_size = 2048;
    cfg.checkpoint_interval = 4096;
    cfg.default_spec_width = 4;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);

    // 11A: Off-page turn (512-tok prompt + 173 generated tokens -> pos = 512 + 172 = 684).
    // Rolling checkpoint must snapshot at 576 and 640 into ONE reused slot, then commit 640
    // directly into RadixTree on gen_end with zero extra GPU Save op.
    const auto base_prompt = make_tokens(11001, 512);
    RequestSpec t1;
    t1.prompt_tokens = base_prompt;
    t1.max_new_tokens = 173;
    const std::uint64_t r1 = sched.submit_request(std::move(t1));

    std::vector<std::int32_t> mid_decode_save_slots;
    std::size_t gen_end_step_saves = 999;
    std::uint32_t gtok = 1;
    while (!sched.empty()) {
        StepPlan p = sched.next_step();
        if (p.kind == StepPlan::Kind::PrefillChunk) {
            sched.finish_prefill_chunk(PrefillChunkResult{
                p.prefill.request_id,
                p.prefill.is_final_chunk ? std::optional<TokenId>(1000 + gtok++) : std::nullopt});
        } else if (p.kind == StepPlan::Kind::DecodeBatch) {
            std::vector<DecodeStepResult> dr;
            for (const auto& e : p.decode_entries) {
                std::vector<TokenId> acc;
                for (int k = 0; k < e.spec_width; ++k) {
                    acc.push_back(static_cast<TokenId>(1000 + gtok++));
                }
                dr.push_back(DecodeStepResult{e.request_id, std::move(acc), false});
            }
            const auto saves = sched.finish_decode_step(dr);
            if (sched.empty()) {
                gen_end_step_saves = saves.size();
            } else {
                for (const auto& op : saves) {
                    require(op.type == StepPlan::CheckpointOp::Save, "rolling op is Save");
                    mid_decode_save_slots.push_back(op.ckpt_slot);
                }
            }
        }
    }
    const auto comp1 = sched.take_completed();
    require(comp1.size() == 1 && comp1[0].request_id == r1 && comp1[0].generated_tokens.size() == 173,
            "11A turn 1 generated 173 tokens");
    require(mid_decode_save_slots.size() == 2u,
            "11A expected 2 rolling page-boundary saves (576 & 640), got " +
                std::to_string(mid_decode_save_slots.size()));
    require(mid_decode_save_slots[0] == mid_decode_save_slots[1],
            "11A rolling saves must reuse the SAME single per-request checkpoint slot");
    require(gen_end_step_saves == 0u,
            "11A off-page gen_end must commit already-saved rolling slot with 0 extra GPU saves");

    // Turn 2 appends user follow-up after Turn 1's 173 generated tokens -> must cache-hit exact 640!
    auto p2 = base_prompt;
    p2.insert(p2.end(), comp1[0].generated_tokens.begin(), comp1[0].generated_tokens.end());
    const auto q2 = make_tokens(11002, 50);
    p2.insert(p2.end(), q2.begin(), q2.end());
    RequestSpec t2;
    t2.prompt_tokens = std::move(p2);
    t2.max_new_tokens = 1;
    const auto comp2 = run_single_request_to_completion(sched, std::move(t2), 2000);
    require(comp2.matched_prefix_tokens == 640u,
            "11A Turn 2 must hit exact floor(684/64)*64 = 640 tokens from rolling gen_end checkpoint, got " +
                std::to_string(comp2.matched_prefix_tokens));

    // 11B: Truncated final EOS step (allow_gen_end_checkpoint = false) STILL commits the previous
    // rolling 64-tok checkpoint cleanly.
    {
        const auto p3 = make_tokens(11003, 256);
        RequestSpec r3;
        r3.prompt_tokens = p3;
        r3.max_new_tokens = 200;
        const std::uint64_t id3 = sched.submit_request(std::move(r3));
        std::vector<TokenId> gen3;
        std::uint32_t step = 0;
        while (!sched.empty()) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::PrefillChunk) {
                TokenId tok = 3000;
                if (p.prefill.is_final_chunk) gen3.push_back(tok);
                sched.finish_prefill_chunk(PrefillChunkResult{
                    p.prefill.request_id,
                    p.prefill.is_final_chunk ? std::optional<TokenId>(tok) : std::nullopt});
            } else if (p.kind == StepPlan::Kind::DecodeBatch) {
                ++step;
                const auto& e = p.decode_entries[0];
                DecodeStepResult res;
                res.request_id = id3;
                if (step == 35) {
                    // Finish at pos ~ 256 + 138 with allow_gen_end_checkpoint = false (e.g. multi-tok EOS).
                    res.accepted_tokens = {3001, dims::kEosToken};
                    res.finished = true;
                    res.finish_reason = FinishReason::StopToken;
                    res.allow_gen_end_checkpoint = false;
                } else {
                    for (int k = 0; k < e.spec_width; ++k) {
                        res.accepted_tokens.push_back(static_cast<TokenId>(3100 + step * 10 + k));
                    }
                }
                for (TokenId t : res.accepted_tokens) gen3.push_back(t);
                (void)sched.finish_decode_step({&res, 1});
            }
        }
        (void)sched.take_completed();
        auto probe = p3;
        probe.insert(probe.end(), gen3.begin(), gen3.end());
        auto m = tree.match_prefix(probe, {}, true, false);
        require(m.matched_tokens == 384u,
                "11B truncated final step must still preserve previous rolling checkpoint (384), got " +
                    std::to_string(m.matched_tokens));
        tree.unlock_path(m.locked_node_id);
    }

    // 11C: Cancellation mid-decode while holding an uncommitted rolling checkpoint slot -> 0 leaks.
    {
        RequestSpec rc;
        rc.prompt_tokens = make_tokens(11004, 256);
        rc.max_new_tokens = 256;
        const std::uint64_t cid = sched.submit_request(std::move(rc));
        while (sched.decoding_count() == 0) {
            StepPlan p = sched.next_step();
            sched.finish_prefill_chunk(PrefillChunkResult{
                cid, p.prefill.is_final_chunk ? std::optional<TokenId>(4000) : std::nullopt});
        }
        // Advance past pos 320 (allocating rolling_ckpt_slot) and then cancel.
        bool saw_rolling = false;
        for (int s = 0; s < 20; ++s) {
            StepPlan p = sched.next_step();
            const auto& e = p.decode_entries[0];
            std::vector<TokenId> acc(static_cast<std::size_t>(e.spec_width), 4001 + s);
            DecodeStepResult res{cid, std::move(acc), false};
            const auto saves = sched.finish_decode_step({&res, 1});
            if (!saves.empty()) {
                saw_rolling = true;
                break;
            }
        }
        require(saw_rolling, "11C allocated rolling checkpoint slot before cancel");
        require(sched.cancel_request(cid), "11C cancel request");
        require(sched.next_step().kind == StepPlan::Kind::Idle, "11C reaped cancelled request");
        (void)sched.take_completed();
    }

    sched.validate_invariants();
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && tips.used_slots() == 0 &&
                active.used_slots() == 0,
            "Test 11 zero leaks");
    std::cout << "  [PASS] Test 11: Rolling 64-tok gen_end checkpoint (reused slot, 640/684 cached, "
                 "truncated-EOS retention, cancel 0 leaks)\n";
}

// ---- Test 12: 4K Stride Default, No Phantom A-64 Tail Split, & next_ckpt_boundary Warm Chunks ----
void test_12_4k_stride_and_no_phantom_splits() {
    // 12A: SchedulerConfig default checkpoint_interval is 4096.
    SchedulerConfig default_cfg;
    require(default_cfg.checkpoint_interval == 4096,
            "SchedulerConfig default checkpoint_interval must be 4096");

    KvBlockAllocator kv(4096);
    ActiveSlotPool active(8);
    GdnCheckpointPool gdn(256);
    DFlashTipCache tips(8);
    RadixTree tree(kv, gdn, &tips, 4096);

    SchedulerConfig cfg;
    cfg.prefill_chunk_size = 2048;
    cfg.checkpoint_interval = 4096;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);

    // 12B: Cold 16,384 + 17 = 16,401 prompt (L % 64 != 0) runs 8 full 2048 chunks + 17-tok tail
    // (9 chunks total, saving checkpoints at 4096, 8192, 12288, 16384 = 4 checkpoints; NO A-64 split!).
    {
        RequestSpec cold;
        cold.prompt_tokens = make_tokens(12001, 16401);
        cold.max_new_tokens = 1;
        const std::uint64_t id = sched.submit_request(std::move(cold));
        std::vector<std::size_t> chunk_sizes;
        std::vector<std::uint32_t> save_positions;
        while (!sched.empty()) {
            StepPlan p = sched.next_step();
            require(p.kind == StepPlan::Kind::PrefillChunk, "12B prefill chunk");
            chunk_sizes.push_back(p.prefill.tokens.size());
            if (!p.post_ops.empty()) {
                save_positions.push_back(p.prefill.start_pos +
                                         static_cast<std::uint32_t>(p.prefill.tokens.size()));
            }
            sched.finish_prefill_chunk(PrefillChunkResult{
                id, p.prefill.is_final_chunk ? std::optional<TokenId>(dims::kEosToken)
                                             : std::nullopt});
        }
        (void)sched.take_completed();
        require(chunk_sizes == std::vector<std::size_t>({2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 17}),
                "12B 4K stride + L%64!=0 must run 8x2048 + 17 (zero phantom A-64 split)");
        require(save_positions == std::vector<std::uint32_t>({4096, 8192, 12288, 16384}),
                "12B checkpoints saved strictly at 4K multiples");
    }

    // 12C: Warm chunk starting off-2048-modulus (start_pos = 15,360 where 15360 % 2048 == 1024)
    // with interval = 2048 must run a FULL 2048-token idle chunk [15360..17408), NEVER sliced at 16384!
    {
        KvBlockAllocator kv2(4096);
        ActiveSlotPool active2(4);
        GdnCheckpointPool gdn2(256);
        DFlashTipCache tips2(4);
        RadixTree tree2(kv2, gdn2, &tips2, 2048);
        SchedulerConfig cfg2;
        cfg2.prefill_chunk_size = 2048;
        cfg2.checkpoint_interval = 2048;
        Scheduler sched2(cfg2, kv2, active2, gdn2, tips2, tree2);

        const auto seed_toks = make_tokens(12002, 15380);  // aligned_prompt_end = 15360 (15360 % 2048 == 1024)
        RequestSpec seed;
        seed.prompt_tokens = seed_toks;
        seed.max_new_tokens = 1;
        (void)run_single_request_to_completion(sched2, std::move(seed), 12003);

        // Follow-up appends 2500 uncached tokens after 15360 -> chunk 1 MUST be full 2048 [15360..17408)!
        auto warm_toks = seed_toks;
        warm_toks.resize(15360);
        const auto ext = make_tokens(12004, 2500);
        warm_toks.insert(warm_toks.end(), ext.begin(), ext.end());
        RequestSpec warm;
        warm.prompt_tokens = std::move(warm_toks);
        warm.max_new_tokens = 1;
        const std::uint64_t wid = sched2.submit_request(std::move(warm));

        StepPlan first = sched2.next_step();
        require(first.kind == StepPlan::Kind::PrefillChunk &&
                    first.prefill.start_pos == 15360u &&
                    first.prefill.tokens.size() == 2048u &&
                    first.post_ops.size() == 1u,
                "12C warm idle chunk at start_pos=15360 must run full 2048 tokens (not sliced at 1024), got " +
                    std::to_string(first.prefill.tokens.size()));
        sched2.finish_prefill_chunk(PrefillChunkResult{wid, std::nullopt});
        while (!sched2.empty()) {
            StepPlan p = sched2.next_step();
            sched2.finish_prefill_chunk(PrefillChunkResult{
                wid, p.prefill.is_final_chunk ? std::optional<TokenId>(dims::kEosToken)
                                              : std::nullopt});
        }
        (void)sched2.take_completed();
        sched2.validate_invariants();
        tree2.evict_all_unlocked();
        require(kv2.used_pages() == 0 && gdn2.used_slots() == 0, "12C zero leaks");
    }

    sched.validate_invariants();
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && active.used_slots() == 0,
            "Test 12 zero leaks");
    std::cout << "  [PASS] Test 12: 4K stride default, no phantom A-64 split on L%64!=0, "
                 "warm idle 2048 chunk unsliced at 1024\n";
}

// ---- Test 13: Mixed-Load C=512 Cap (All Paths) & Dynamic decode_priority_ratio (2 -> 4 -> 6) ----
void test_13_mixed_512_cap_and_dynamic_dpr() {
    KvBlockAllocator kv(8192);
    ActiveSlotPool active(32);
    GdnCheckpointPool gdn(512);
    DFlashTipCache tips(8);
    RadixTree tree(kv, gdn, &tips, 4096);

    SchedulerConfig cfg;
    cfg.max_running = 32;
    cfg.prefill_chunk_size = 2048;
    cfg.mixed_prefill_chunk_size = 512;
    cfg.checkpoint_interval = 4096;
    cfg.decode_priority_ratio = 2;
    cfg.max_decode_priority_ratio = 6;
    cfg.short_prefill_threshold = 512;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);

    // 13A: Seed a 4096-tok prefix while idle (decoding_.empty() -> full 2048-tok chunks!).
    const auto warm_base = make_tokens(13001, 4096);
    {
        RequestSpec seed;
        seed.prompt_tokens = warm_base;
        seed.max_new_tokens = 1;
        const std::uint64_t sid = sched.submit_request(std::move(seed));
        StepPlan s0 = sched.next_step();
        require(s0.kind == StepPlan::Kind::PrefillChunk && s0.prefill.tokens.size() == 2048u,
                "13A idle prefill must keep full C=2048");
        sched.finish_prefill_chunk(PrefillChunkResult{sid, std::nullopt});
        while (!sched.empty()) {
            StepPlan p = sched.next_step();
            sched.finish_prefill_chunk(PrefillChunkResult{
                sid, p.prefill.is_final_chunk ? std::optional<TokenId>(dims::kEosToken)
                                              : std::nullopt});
        }
        (void)sched.take_completed();
    }

    // 13B: Start 2 active decoders; submit a 70K cold scan, a Warm bypass (900 uncached tok), and
    // 10 short prompts (100 tok each) -> EVERY prefill step while decoding_ is non-empty MUST be
    // capped <= 512 tokens, AND dynamic DPR must reach 6 on the 70K scan!
    for (int i = 0; i < 2; ++i) {
        RequestSpec d;
        d.prompt_tokens = make_tokens(13100 + static_cast<std::uint32_t>(i), 64);
        d.max_new_tokens = 2000;
        (void)sched.submit_request(std::move(d));
    }
    {
        StepPlan pb = sched.next_step();
        require(pb.kind == StepPlan::Kind::PrefillBatch && pb.prefill_batch.size() == 2u,
                "13B start 2 decoders");
        const std::vector<PrefillChunkResult> init_res{{pb.prefill_batch[0].request_id, 501},
                                                       {pb.prefill_batch[1].request_id, 502}};
        sched.finish_prefill_batch(init_res);
    }
    require(sched.decoding_count() == 2u, "13B 2 active decoders");

    // Submit 10 short prompts (100 tok each = 1000 total) -> PrefillBatch while decoding must be <= 512!
    for (int i = 0; i < 10; ++i) {
        RequestSpec s;
        s.prompt_tokens = make_tokens(13200 + static_cast<std::uint32_t>(i), 100);
        s.max_new_tokens = 1;
        (void)sched.submit_request(std::move(s));
    }
    {
        StepPlan pb = sched.next_step();
        require(pb.kind == StepPlan::Kind::PrefillBatch, "13B short wave uses PrefillBatch");
        std::size_t toks = 0;
        for (const auto& pf : pb.prefill_batch) toks += pf.tokens.size();
        require(toks <= 512u && pb.prefill_batch.size() == 5u,
                "13B mixed PrefillBatch must cap total tokens <= 512 (got " +
                    std::to_string(toks) + ")");
        std::vector<PrefillChunkResult> r;
        for (const auto& pf : pb.prefill_batch) r.push_back({pf.request_id, dims::kEosToken});
        sched.finish_prefill_batch(r);
    }
    // Drain the remaining 5 short prompts cleanly while decoders run.
    while (sched.prefilling_count() > 0) {
        StepPlan p = sched.next_step();
        if (p.kind == StepPlan::Kind::PrefillBatch) {
            std::size_t toks = 0;
            std::vector<PrefillChunkResult> r;
            for (const auto& pf : p.prefill_batch) {
                toks += pf.tokens.size();
                r.push_back({pf.request_id, dims::kEosToken});
            }
            require(toks <= 512u, "13B mixed PrefillBatch <= 512");
            sched.finish_prefill_batch(r);
        } else if (p.kind == StepPlan::Kind::PrefillChunk) {
            require(p.prefill.tokens.size() <= 512u, "13B mixed PrefillChunk <= 512");
            sched.finish_prefill_chunk({p.prefill.request_id, dims::kEosToken});
        } else if (p.kind == StepPlan::Kind::DecodeBatch) {
            std::vector<DecodeStepResult> dr;
            for (const auto& e : p.decode_entries) dr.push_back({e.request_id, {600}, false});
            (void)sched.finish_decode_step(dr);
        }
    }

    // Now submit a 70K cold scan + a Warm continuation (900 uncached tokens) while decoders run.
    RequestSpec scan70k;
    scan70k.prompt_tokens = make_tokens(13300, 70000);
    scan70k.max_new_tokens = 1;
    const std::uint64_t scan_id = sched.submit_request(std::move(scan70k));

    RequestSpec warm_req;
    warm_req.prompt_tokens = warm_base;
    const auto wtail = make_tokens(13301, 900);
    warm_req.prompt_tokens.insert(warm_req.prompt_tokens.end(), wtail.begin(), wtail.end());
    warm_req.max_new_tokens = 1;
    const std::uint64_t warm_id = sched.submit_request(std::move(warm_req));

    int decodes_before_scan = 0;
    int max_decodes_between_scan_chunks = 0;
    bool saw_warm_chunk = false;
    int scan_chunks = 0;
    for (int iter = 0; iter < 60 && scan_chunks < 5; ++iter) {
        StepPlan p = sched.next_step();
        if (p.kind == StepPlan::Kind::DecodeBatch) {
            ++decodes_before_scan;
            std::vector<DecodeStepResult> dr;
            for (const auto& e : p.decode_entries) dr.push_back({e.request_id, {601}, false});
            (void)sched.finish_decode_step(dr);
        } else if (p.kind == StepPlan::Kind::PrefillChunk) {
            require(p.prefill.tokens.size() <= 512u,
                    "13B every mixed PrefillChunk (scan & warm) must be <= 512, got " +
                        std::to_string(p.prefill.tokens.size()));
            if (p.prefill.request_id == warm_id) {
                saw_warm_chunk = true;
            } else if (p.prefill.request_id == scan_id) {
                max_decodes_between_scan_chunks =
                    std::max(max_decodes_between_scan_chunks, decodes_before_scan);
                ++scan_chunks;
            }
            decodes_before_scan = 0;
            sched.finish_prefill_chunk({p.prefill.request_id,
                                        p.prefill.is_final_chunk ? std::optional<TokenId>(dims::kEosToken)
                                                                 : std::nullopt});
        }
    }
    require(saw_warm_chunk, "13B observed capped Warm bypass chunk");
    require(max_decodes_between_scan_chunks == 6,
            "13B dynamic DPR must scale to 6 on heavy 70K scan, got " +
                std::to_string(max_decodes_between_scan_chunks));

    for (std::uint64_t id = 1; id <= 30; ++id) (void)sched.cancel_request(id);
    require(sched.next_step().kind == StepPlan::Kind::Idle, "13B drain");
    (void)sched.take_completed();
    sched.validate_invariants();
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && active.used_slots() == 0,
            "Test 13 zero leaks");
    std::cout << "  [PASS] Test 13: Mixed C=512 cap across PrefillChunk/PrefillBatch/Warm "
                 "& dynamic DPR=6 on 70K scan\n";
}

// ---- Test 14: RadixTree Zero-Copy Interior Page memcmp & Eviction/Preemption Metrics ----
void test_14_radix_memcmp_and_metrics() {
    KvBlockAllocator kv(512);
    GdnCheckpointPool gdn(32);
    RadixTree tree(kv, gdn, nullptr, 4096);

    // Insert a single compressed 64-page (4096-token) edge with distinct per-page vision hashes.
    const auto base = make_tokens(14001, 4096);
    std::vector<std::uint64_t> vhashes(64);
    for (std::size_t i = 0; i < 64; ++i) vhashes[i] = 0x1000ULL + i;
    std::vector<std::int32_t> pages;
    require(kv.alloc_n(64, pages), "alloc 64 pages");
    const RadixNodeId n0 = tree.insert_or_attach(tree.root_id(), base, pages, gdn.alloc(), vhashes);
    kv.decref_many(pages);

    // Exact match across all 64 interior pages.
    {
        auto m = tree.match_prefix(base, vhashes);
        require(m.matched_tokens == 4096u && m.locked_node_id == n0, "14 exact 64-page match");
        tree.unlock_path(m.locked_node_id);
    }

    // Interior token mismatch on page 37 (token 37*64 + 19) -> common_tokens must stop at 37*64 = 2368.
    {
        auto mod_tok = base;
        mod_tok[37 * 64 + 19] += 1;
        auto m = tree.match_prefix(mod_tok, vhashes);
        require(m.common_tokens == 37u * 64u && m.matched_tokens == 0u,
                "14 interior token memcmp stops at page 37 (2368), got " +
                    std::to_string(m.common_tokens));
    }

    // Interior vision-hash mismatch on page 29 -> common_tokens must stop at 29*64 = 1856,
    // and insert_or_attach must split cleanly at page 29.
    {
        auto mod_vh = vhashes;
        mod_vh[29] ^= 0xFFFFULL;
        auto m = tree.match_prefix(base, mod_vh);
        require(m.common_tokens == 29u * 64u && m.matched_tokens == 0u,
                "14 interior vision_hash check stops at page 29 (1856), got " +
                    std::to_string(m.common_tokens));

        std::vector<std::int32_t> pages2;
        require(kv.alloc_n(64, pages2), "alloc 64 pages for vision split");
        const RadixNodeId n1 =
            tree.insert_or_attach(tree.root_id(), base, pages2, gdn.alloc(), mod_vh);
        kv.decref_many(pages2);
        require(n1 != n0, "14 vision divergence created distinct branch");
        const RadixNode* node1 = tree.find_node(n1);
        require(node1 != nullptr && node1->num_pages() == (64u - 29u),
                "14 split occurred at exact interior page 29");
    }

    // Verify evicted_tokens_total counter increments accurately on eviction.
    const std::uint64_t before_evict = tree.metrics().evicted_tokens_total;
    require(before_evict == 0u, "14 zero evictions initially");
    tree.evict_all_unlocked();
    const RadixMetrics post = tree.metrics();
    require(post.evicted_tokens_total == (4096u + 35u * 64u),
            "14 evicted_tokens_total must match exact evicted tokens, got " +
                std::to_string(post.evicted_tokens_total));
    tree.validate_invariants();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0, "Test 14 zero leaks");
    std::cout << "  [PASS] Test 14: RadixTree interior memcmp (token + vision divergence) & "
                 "evicted_tokens_total=" << post.evicted_tokens_total << "\n";
}

// ---- Test 15: <4K Shared Prefix Branch Checkpointing & Fork-Weighted GDN Eviction ----
void test_15_branch_checkpoint_and_fork_eviction() {
    // 15A: Sequential coding-agent sessions sharing a 3,800-token system+tools prefix (<4K)
    // followed by completely different 10K-16K repo contexts. Session 2 must checkpoint 3,776
    // (floor(3800/64)*64) even though aligned_prompt_end - 3776 >> 512, and Session 3 must hit
    // exact 3,776 tokens! Also verify exact-chunk-boundary common_tokens == 2048.
    {
        KvBlockAllocator kv(4096);
        ActiveSlotPool active(8);
        GdnCheckpointPool gdn(256);
        DFlashTipCache tips(8);
        RadixTree tree(kv, gdn, &tips, 4096);

        SchedulerConfig cfg;
        cfg.max_running = 8;
        cfg.prefill_chunk_size = 2048;
        cfg.checkpoint_interval = 4096;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        const auto sys_tools = make_tokens(15001, 3800);
        auto make_session = [&](std::uint32_t repo_seed, std::size_t repo_len) {
            RequestSpec r;
            r.prompt_tokens = sys_tools;
            const auto repo = make_tokens(repo_seed, repo_len);
            r.prompt_tokens.insert(r.prompt_tokens.end(), repo.begin(), repo.end());
            r.max_new_tokens = 1;
            return r;
        };

        const auto c1 = run_single_request_to_completion(sched, make_session(15101, 16200), 15201);
        require(c1.matched_prefix_tokens == 0u, "15A session 1 is cold");

        const auto c2 = run_single_request_to_completion(sched, make_session(15102, 10000), 15202);
        require(c2.matched_prefix_tokens == 0u,
                "15A session 2 runs cold across uncheckpointed 4K edge but must save 3776");

        const auto c3 = run_single_request_to_completion(sched, make_session(15103, 6000), 15203);
        require(c3.matched_prefix_tokens == 3776u,
                "15A session 3 must cache-hit exact 3776 shared system+tools tokens, got " +
                    std::to_string(c3.matched_prefix_tokens));

        // Exact chunk-boundary branch (common_tokens == 2048 under 4096 stride & 2048 chunks).
        const auto sys_2k = make_tokens(15301, 2048);
        auto make_2k_session = [&](std::uint32_t repo_seed) {
            RequestSpec r;
            r.prompt_tokens = sys_2k;
            const auto repo = make_tokens(repo_seed, 6000);
            r.prompt_tokens.insert(r.prompt_tokens.end(), repo.begin(), repo.end());
            r.max_new_tokens = 1;
            return r;
        };
        (void)run_single_request_to_completion(sched, make_2k_session(15302), 15310);
        (void)run_single_request_to_completion(sched, make_2k_session(15303), 15311);
        const auto c2k3 =
            run_single_request_to_completion(sched, make_2k_session(15304), 15312);
        require(c2k3.matched_prefix_tokens == 2048u,
                "15A exact chunk-boundary common_tokens=2048 must be checkpointed, got " +
                    std::to_string(c2k3.matched_prefix_tokens));

        sched.validate_invariants();
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0, "15A zero leaks");
    }

    // 15B: Fork-weighted GDN checkpoint eviction preserves a high-fanout shared fork node
    // (6 children) while auto-thinning dense sub-4K linear interior checkpoints first.
    {
        KvBlockAllocator kv(1024);
        GdnCheckpointPool gdn(32);
        RadixTree tree(kv, gdn, nullptr, 4096);

        // Shared 1024-tok fork root with 6 distinct 1024-tok child branches.
        const auto fork_toks = make_tokens(15400, 1024);
        std::vector<std::int32_t> fp;
        require(kv.alloc_n(16, fp), "15B fork pages");
        const RadixNodeId fork_id =
            tree.insert_or_attach(tree.root_id(), fork_toks, fp, gdn.alloc());
        kv.decref_many(fp);
        for (int b = 0; b < 6; ++b) {
            std::vector<std::int32_t> cp;
            require(kv.alloc_n(16, cp), "15B child pages");
            (void)tree.insert_or_attach(fork_id, make_tokens(15410 + b, 1024), cp, gdn.alloc());
            kv.decref_many(cp);
        }

        // Linear multi-turn chain with 4 dense 1024-tok interior checkpoints (< 4096 stride).
        RadixNodeId linear_parent = tree.root_id();
        std::vector<RadixNodeId> linear_interiors;
        for (int t = 0; t < 5; ++t) {
            std::vector<std::int32_t> lp;
            require(kv.alloc_n(16, lp), "15B linear pages");
            linear_parent =
                tree.insert_or_attach(linear_parent, make_tokens(15500 + t, 1024), lp, gdn.alloc());
            kv.decref_many(lp);
            if (t < 4) linear_interiors.push_back(linear_parent);
        }

        // Evict 4 checkpoints: all 4 dense linear interior checkpoints must be thinned before the
        // 6-way fork node!
        const std::size_t target_free = gdn.free_slots() + 4;
        const std::size_t freed = tree.evict_gdn_checkpoints(target_free);
        require(freed == 4u, "15B evicted 4 checkpoints");
        const RadixNode* fork_node = tree.find_node(fork_id);
        require(fork_node != nullptr && fork_node->has_checkpoint(),
                "15B 6-way shared fork checkpoint must survive ahead of linear interior thinning");
        int remaining_linear_interiors = 0;
        for (RadixNodeId id : linear_interiors) {
            const RadixNode* n = tree.find_node(id);
            if (n != nullptr && n->has_checkpoint()) ++remaining_linear_interiors;
        }
        require(remaining_linear_interiors == 0,
                "15B all 4 dense linear interior checkpoints should thin before the fork node");

        tree.evict_all_unlocked();
        tree.validate_invariants();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0, "15B zero leaks");
    }

    std::cout << "  [PASS] Test 15: <4K shared system+tools branch checkpointing (3776 & 2048 hits) "
                 "& fork-weighted GDN checkpoint thinning\n";
}

// ---- Test 16: Non-Clamping Decode Spec Width, Non-HoL Priority Lanes, & Cold T=4096 ----
void test_16_non_clamping_decode_and_priority_lanes() {
    // 16A: B=4 staggered decoders near 64-tok page boundaries must NOT clamp spec_width at
    // non-interval 64-tok pages, while still clamping cleanly at checkpoint_interval (4096).
    {
        KvBlockAllocator kv(4096);
        ActiveSlotPool active(16);
        GdnCheckpointPool gdn(128);
        DFlashTipCache tips(8);
        RadixTree tree(kv, gdn, &tips, 4096);

        SchedulerConfig cfg;
        cfg.max_running = 16;
        cfg.prefill_chunk_size = 2048;
        cfg.checkpoint_interval = 4096;
        cfg.default_spec_width = 8;
        cfg.high_batch_spec_width = 4;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);
        require(sched.batch_spec_width_for(1) == 8, "16A B=1 batch_spec_width_for");
        require(sched.batch_spec_width_for(2) == 4, "16A B=2 batch_spec_width_for");
        require(sched.batch_spec_width_for(4) == 4, "16A B=4 batch_spec_width_for");
        require(sched.batch_spec_width_for(5) == 2, "16A B=5 batch_spec_width_for");
        require(sched.batch_spec_width_for(8) == 2, "16A B=8 batch_spec_width_for");

        // Submit 4 requests whose prompt lengths end at 61..63 mod 64 (1..3 toks before page edge).
        for (int i = 0; i < 4; ++i) {
            RequestSpec r;
            r.prompt_tokens = make_tokens(16000 + static_cast<std::uint32_t>(i),
                                          125u + static_cast<std::size_t>(i % 3));
            r.max_new_tokens = 32;
            (void)sched.submit_request(std::move(r));
        }
        while (sched.decoding_count() < 4u) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::PrefillBatch) {
                std::vector<PrefillChunkResult> res;
                for (const auto& pf : p.prefill_batch) res.push_back({pf.request_id, 701});
                sched.finish_prefill_batch(res);
            } else if (p.kind == StepPlan::Kind::PrefillChunk) {
                sched.finish_prefill_chunk({p.prefill.request_id,
                                            p.prefill.is_final_chunk ? std::optional<TokenId>(701)
                                                                     : std::nullopt});
            }
        }

        StepPlan dec = sched.next_step();
        require(dec.kind == StepPlan::Kind::DecodeBatch && dec.decode_entries.size() == 4u,
                "16A 4-way decode batch");
        for (const auto& e : dec.decode_entries) {
            require(e.spec_width == 4,
                    "16A staggered 64-tok page edge must NOT clamp spec_width, got " +
                        std::to_string(e.spec_width));
        }
        std::vector<DecodeStepResult> dr;
        for (const auto& e : dec.decode_entries) dr.push_back({e.request_id, {702, 703}, false});
        (void)sched.finish_decode_step(dr);

        for (std::uint64_t id = 1; id <= 4; ++id) (void)sched.cancel_request(id);
        require(sched.next_step().kind == StepPlan::Kind::Idle, "16A drain");
        (void)sched.take_completed();

        // Now verify a request right before 4096 (pos = 4094) STILL clamps to 2 at the 4K interval.
        RequestSpec r4k;
        r4k.prompt_tokens = make_tokens(16099, 4094);
        r4k.max_new_tokens = 16;
        const std::uint64_t id4k = sched.submit_request(std::move(r4k));
        while (sched.decoding_count() == 0) {
            StepPlan p = sched.next_step();
            sched.finish_prefill_chunk({p.prefill.request_id,
                                        p.prefill.is_final_chunk ? std::optional<TokenId>(704)
                                                                 : std::nullopt});
        }
        StepPlan d4k = sched.next_step();
        require(d4k.kind == StepPlan::Kind::DecodeBatch && d4k.decode_entries.size() == 1u &&
                    d4k.decode_entries[0].spec_width == 2,
                "16A 4K interval boundary must still clamp spec_width to 2, got " +
                    std::to_string(d4k.decode_entries[0].spec_width));
        std::vector<DecodeStepResult> dr4k{{id4k, {705, 706}, false}};
        (void)sched.finish_decode_step(dr4k);
        (void)sched.cancel_request(id4k);
        require(sched.next_step().kind == StepPlan::Kind::Idle, "16A drain 4k");
        (void)sched.take_completed();
        sched.validate_invariants();
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0, "16A zero leaks");
    }

    // 16B: Non-HoL waiting_ admission + Interactive vs Batch priority + Cold T=4096 prefill.
    {
        // Tight 40-page KV pool (2,560 tokens): 1 running request uses 20 pages, leaving 20 free.
        // A waiting Batch request needs 32 pages (2048-tok chunk) + 4 reserve = 36 > 20 free,
        // while an Interactive request behind it needs 2 pages + 4 reserve = 6 <= 20 free.
        KvBlockAllocator kv(40);
        ActiveSlotPool active(8);
        GdnCheckpointPool gdn(32);
        DFlashTipCache tips(8);
        RadixTree tree(kv, gdn, &tips, 4096);

        SchedulerConfig cfg;
        cfg.max_running = 8;
        cfg.prefill_chunk_size = 2048;
        cfg.cold_prefill_chunk_size = 4096;
        cfg.mixed_prefill_chunk_size = 512;
        cfg.high_load_mixed_prefill_chunk_size = 256;
        cfg.checkpoint_interval = 4096;
        cfg.decode_priority_ratio = 2;
        cfg.max_decode_priority_ratio = 6;
        cfg.reserve_pages_per_running = 4;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        // First, verify cold_prefill_chunk_size=4096 kicks in when decoding_.empty() on a larger pool.
        {
            KvBlockAllocator kv_big(512);
            ActiveSlotPool act_big(4);
            GdnCheckpointPool gdn_big(32);
            DFlashTipCache tip_big(4);
            RadixTree tree_big(kv_big, gdn_big, &tip_big, 4096);
            Scheduler sched_big(cfg, kv_big, act_big, gdn_big, tip_big, tree_big);
            RequestSpec big;
            big.prompt_tokens = make_tokens(16200, 8192);
            big.max_new_tokens = 1;
            const std::uint64_t bid = sched_big.submit_request(std::move(big));
            StepPlan p0 = sched_big.next_step();
            require(p0.kind == StepPlan::Kind::PrefillChunk && p0.prefill.tokens.size() == 4096u,
                    "16B cold_prefill_chunk_size=4096 active when decoding_.empty(), got " +
                        std::to_string(p0.prefill.tokens.size()));
            sched_big.finish_prefill_chunk({bid, std::nullopt});
            (void)sched_big.cancel_request(bid);
            require(sched_big.next_step().kind == StepPlan::Kind::Idle, "16B big drain");
            (void)sched_big.take_completed();
            tree_big.evict_all_unlocked();
        }

        // Start 1 running decoder holding 20 pages (1,280 tokens).
        RequestSpec holder;
        holder.prompt_tokens = make_tokens(16300, 1270);
        holder.max_new_tokens = 100;
        holder.priority = RequestPriority::Interactive;
        const std::uint64_t holder_id = sched.submit_request(std::move(holder));
        while (sched.decoding_count() == 0) {
            StepPlan p = sched.next_step();
            sched.finish_prefill_chunk({p.prefill.request_id,
                                        p.prefill.is_final_chunk ? std::optional<TokenId>(801)
                                                                 : std::nullopt});
        }
        require(kv.free_pages() == 20u, "16B 20 free pages remaining");

        // Enqueue a big Normal request (needs 22 pages + 4 reserve = 26 > 20 -> cannot fit yet)
        // followed by a small Interactive request (needs 2 pages + 4 reserve = 6 <= 20 -> must admit!).
        RequestSpec blocked_bulk;
        blocked_bulk.prompt_tokens = make_tokens(16301, 2048);
        blocked_bulk.max_new_tokens = 4;
        blocked_bulk.priority = RequestPriority::Batch;
        // Disable mixed chunk shrink just for the admission size check? No: with holder decoding,
        // mixed_prefill_chunk_size=512 -> 8 pages + 4 = 12 <= 20! So use a Normal request with
        // 1600 tokens & smaller free pool OR set mixed_prefill_chunk_size=0 in a sub-scheduler.
        (void)sched.cancel_request(holder_id);
        require(sched.next_step().kind == StepPlan::Kind::Idle, "16B reset");
        (void)sched.take_completed();
        tree.evict_all_unlocked();

        // Tight non-HoL admission test: 18-page pool, 1 running decoder takes 10 pages (8 free).
        // Head waiting Batch job needs 8 pages (512-tok mixed chunk) + 4 reserve = 12 > 8 free.
        // Trailing Interactive job needs 2 pages (100 toks) + 4 reserve = 6 <= 8 free -> admitted!
        KvBlockAllocator kv_hol(18);
        ActiveSlotPool act_hol(4);
        GdnCheckpointPool gdn_hol(16);
        DFlashTipCache tip_hol(4);
        RadixTree tree_hol(kv_hol, gdn_hol, &tip_hol, 4096);
        Scheduler sched_hol(cfg, kv_hol, act_hol, gdn_hol, tip_hol, tree_hol);

        RequestSpec dec_req;
        dec_req.prompt_tokens = make_tokens(16400, 620);  // 10 pages
        dec_req.max_new_tokens = 20;
        dec_req.priority = RequestPriority::Interactive;
        const std::uint64_t dec_id = sched_hol.submit_request(std::move(dec_req));
        while (sched_hol.decoding_count() == 0) {
            StepPlan p = sched_hol.next_step();
            sched_hol.finish_prefill_chunk({p.prefill.request_id,
                                            p.prefill.is_final_chunk ? std::optional<TokenId>(810)
                                                                     : std::nullopt});
        }
        require(kv_hol.free_pages() == 8u, "16B 8 free pages left");

        // Enqueue Batch bulk first (512-tok first chunk = 8 pages + 4 reserve = 12 > 8),
        // then Interactive short behind it (100 toks = 2 pages + 4 reserve = 6 <= 8).
        RequestSpec bulk;
        bulk.prompt_tokens = make_tokens(16401, 4096);
        bulk.max_new_tokens = 1;
        bulk.priority = RequestPriority::Batch;
        const std::uint64_t bulk_id = sched_hol.submit_request(std::move(bulk));

        RequestSpec fast;
        fast.prompt_tokens = make_tokens(16402, 100);
        fast.max_new_tokens = 1;
        fast.priority = RequestPriority::Interactive;
        const std::uint64_t fast_id = sched_hol.submit_request(std::move(fast));

        StepPlan p = sched_hol.next_step();
        require(p.kind == StepPlan::Kind::PrefillChunk && p.prefill.request_id == fast_id,
                "16B Interactive short request must bypass KV-blocked Batch head");
        sched_hol.finish_prefill_chunk({fast_id, dims::kEosToken});
        require(sched_hol.waiting_count() == 1u, "16B bulk still waiting safely");

        // Also test Interactive decoder vs Batch prefiller chunk cap (<= 256) & DPR=6!
        (void)sched_hol.cancel_request(dec_id);
        (void)sched_hol.cancel_request(bulk_id);
        require(sched_hol.next_step().kind == StepPlan::Kind::Idle, "16B hol drain");
        (void)sched_hol.take_completed();
        sched_hol.validate_invariants();
        tree_hol.evict_all_unlocked();
        require(kv_hol.used_pages() == 0 && gdn_hol.used_slots() == 0, "16B hol zero leaks");
    }

    // 16B-starvation: continuous Interactive arrivals cannot starve an older waiting Batch request
    // beyond kMaxWaitingHolSkips admissions, and failed bypass probes do not evict cached leaves.
    {
        KvBlockAllocator kv_st(256);
        ActiveSlotPool act_st(1);
        GdnCheckpointPool gdn_st(32);
        DFlashTipCache tip_st(8);
        RadixTree tree_st(kv_st, gdn_st, &tip_st, 64);

        SchedulerConfig cfg;
        cfg.max_running = 1;
        cfg.prefill_chunk_size = 512;
        cfg.short_prefill_threshold = 256;
        Scheduler sched_st(cfg, kv_st, act_st, gdn_st, tip_st, tree_st);

        // Occupy the single running slot with a short request.
        RequestSpec holder;
        holder.prompt_tokens = make_tokens(16450, 32);
        holder.max_new_tokens = 1;
        holder.priority = RequestPriority::Interactive;
        const std::uint64_t h_id = sched_st.submit_request(std::move(holder));
        StepPlan p0 = sched_st.next_step();
        require(p0.kind == StepPlan::Kind::PrefillChunk && p0.prefill.request_id == h_id,
                "16B-starv holder admitted");

        // Enqueue one Batch request while the slot is busy, then feed Interactive requests on every
        // completion. The Batch request must be promoted and admitted after at most
        // kMaxWaitingHolSkips (8) Interactive admissions.
        RequestSpec batch;
        batch.prompt_tokens = make_tokens(16451, 128);
        batch.max_new_tokens = 1;
        batch.priority = RequestPriority::Batch;
        const std::uint64_t batch_id = sched_st.submit_request(std::move(batch));

        sched_st.finish_prefill_chunk({h_id, dims::kEosToken});
        (void)sched_st.take_completed();

        bool batch_admitted = false;
        int interactive_admitted = 0;
        for (int round = 0; round < 12; ++round) {
            RequestSpec inter;
            inter.prompt_tokens = make_tokens(16500 + round, 32);
            inter.max_new_tokens = 1;
            inter.priority = RequestPriority::Interactive;
            (void)sched_st.submit_request(std::move(inter));

            StepPlan p = sched_st.next_step();
            require(p.kind == StepPlan::Kind::PrefillChunk, "16B-starv prefill step");
            const std::uint64_t rid = p.prefill.request_id;
            sched_st.finish_prefill_chunk({rid, dims::kEosToken});
            (void)sched_st.take_completed();
            if (rid == batch_id) {
                batch_admitted = true;
                break;
            }
            ++interactive_admitted;
        }
        require(batch_admitted, "16B-starv Batch request must not starve under Interactive stream");
        require(interactive_admitted <= 8,
                "16B-starv Batch request admitted within kMaxWaitingHolSkips (8) skips");
        // Drain remaining Interactive requests.
        while (true) {
            StepPlan p = sched_st.next_step();
            if (p.kind == StepPlan::Kind::Idle) break;
            sched_st.finish_prefill_chunk({p.prefill.request_id, dims::kEosToken});
            (void)sched_st.take_completed();
        }
        sched_st.validate_invariants();
        tree_st.evict_all_unlocked();
        require(kv_st.used_pages() == 0 && gdn_st.used_slots() == 0, "16B-starv zero leaks");
    }

    // 16C: Interactive decoder + Batch prefiller forces tighter mixed chunk (<= 256) & max DPR=6.
    {
        KvBlockAllocator kv(1024);
        ActiveSlotPool active(8);
        GdnCheckpointPool gdn(64);
        DFlashTipCache tips(8);
        RadixTree tree(kv, gdn, &tips, 4096);

        SchedulerConfig cfg;
        cfg.max_running = 8;
        cfg.prefill_chunk_size = 2048;
        cfg.mixed_prefill_chunk_size = 512;
        cfg.high_load_mixed_prefill_chunk_size = 256;
        cfg.high_load_decode_threshold = 8;
        cfg.checkpoint_interval = 4096;
        cfg.decode_priority_ratio = 2;
        cfg.max_decode_priority_ratio = 6;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        RequestSpec id_req;
        id_req.prompt_tokens = make_tokens(16500, 128);
        id_req.max_new_tokens = 200;
        id_req.priority = RequestPriority::Interactive;
        (void)sched.submit_request(std::move(id_req));
        while (sched.decoding_count() == 0) {
            StepPlan p = sched.next_step();
            sched.finish_prefill_chunk({p.prefill.request_id,
                                        p.prefill.is_final_chunk ? std::optional<TokenId>(820)
                                                                 : std::nullopt});
        }

        RequestSpec batch_pf;
        batch_pf.prompt_tokens = make_tokens(16501, 2048);
        batch_pf.max_new_tokens = 1;
        batch_pf.priority = RequestPriority::Batch;
        (void)sched.submit_request(std::move(batch_pf));

        int decodes_before_batch = 0;
        std::size_t batch_chunk_len = 0;
        for (int i = 0; i < 16; ++i) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::DecodeBatch) {
                ++decodes_before_batch;
                std::vector<DecodeStepResult> dr{{p.decode_entries[0].request_id, {821}, false}};
                (void)sched.finish_decode_step(dr);
            } else if (p.kind == StepPlan::Kind::PrefillChunk) {
                batch_chunk_len = p.prefill.tokens.size();
                sched.finish_prefill_chunk({p.prefill.request_id, std::nullopt});
                break;
            }
        }
        require(decodes_before_batch == 6,
                "16C Interactive decoder vs Batch prefill must boost DPR to 6, got " +
                    std::to_string(decodes_before_batch));
        require(batch_chunk_len == 256u,
                "16C Interactive decoder vs Batch prefill must cap chunk at 256, got " +
                    std::to_string(batch_chunk_len));

        for (std::uint64_t id = 1; id <= 4; ++id) (void)sched.cancel_request(id);
        require(sched.next_step().kind == StepPlan::Kind::Idle, "16C drain");
        (void)sched.take_completed();
        sched.validate_invariants();
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0, "16C zero leaks");
    }

    // 16D: Deep-context mixed prefill chunk scaling across all tiers (<16384 -> 512,
    // >=16384 -> 256, >=65536 -> 128), plus mixed shallow+deep packing cap guard.
    {
        auto check_tier = [](std::size_t seed_len, std::size_t want_chunk, std::uint32_t base_tok) {
            KvBlockAllocator kv(2048);
            ActiveSlotPool active(4);
            GdnCheckpointPool gdn(64);
            DFlashTipCache tips(8);
            RadixTree tree(kv, gdn, &tips, 4096);

            SchedulerConfig cfg;
            cfg.max_running = 4;
            cfg.prefill_chunk_size = 2048;
            cfg.cold_prefill_chunk_size = 4096;
            cfg.mixed_prefill_chunk_size = 512;
            cfg.high_load_mixed_prefill_chunk_size = 256;
            cfg.high_load_decode_threshold = 4;
            cfg.checkpoint_interval = 4096;
            cfg.decode_priority_ratio = 2;
            cfg.max_decode_priority_ratio = 6;
            Scheduler sched(cfg, kv, active, gdn, tips, tree);

            const auto base_doc = make_tokens(base_tok, seed_len);
            RequestSpec seed;
            seed.prompt_tokens = base_doc;
            seed.max_new_tokens = 1;
            const std::uint64_t sid = sched.submit_request(std::move(seed));
            while (true) {
                StepPlan p = sched.next_step();
                if (p.kind == StepPlan::Kind::PrefillChunk) {
                    sched.finish_prefill_chunk({p.prefill.request_id,
                                                p.prefill.is_final_chunk ? std::optional<TokenId>(901)
                                                                         : std::nullopt});
                    if (p.prefill.is_final_chunk) break;
                }
            }
            (void)sched.take_completed();

            RequestSpec dec;
            dec.prompt_tokens = make_tokens(base_tok + 1, 128);
            dec.max_new_tokens = 32;
            const std::uint64_t did = sched.submit_request(std::move(dec));
            while (sched.decoding_count() == 0) {
                StepPlan p = sched.next_step();
                if (p.kind == StepPlan::Kind::PrefillChunk) {
                    sched.finish_prefill_chunk({p.prefill.request_id,
                                                p.prefill.is_final_chunk ? std::optional<TokenId>(902)
                                                                         : std::nullopt});
                }
            }

            RequestSpec deep;
            deep.prompt_tokens = base_doc;
            auto tail = make_tokens(base_tok + 2, 1024);
            deep.prompt_tokens.insert(deep.prompt_tokens.end(), tail.begin(), tail.end());
            deep.max_new_tokens = 4;
            const std::uint64_t pid = sched.submit_request(std::move(deep));

            std::size_t got_chunk = 0;
            for (int s = 0; s < 16 && got_chunk == 0; ++s) {
                StepPlan p = sched.next_step();
                if (p.kind == StepPlan::Kind::DecodeBatch) {
                    std::vector<DecodeStepResult> dr{{p.decode_entries[0].request_id, {903}, false}};
                    (void)sched.finish_decode_step(dr);
                } else if (p.kind == StepPlan::Kind::PrefillChunk) {
                    got_chunk = p.prefill.tokens.size();
                    sched.finish_prefill_chunk({p.prefill.request_id, std::nullopt});
                }
            }
            require(got_chunk == want_chunk,
                    "16D mixed prefill cap at pos=" + std::to_string(seed_len) + " expected " +
                        std::to_string(want_chunk) + ", got " + std::to_string(got_chunk));

            // When at >=65536, verify a shallow prompt at head cannot pack a deep tail past 128 tokens.
            if (seed_len == 65536u) {
                (void)sched.cancel_request(pid);
                RequestSpec shallow;
                shallow.prompt_tokens = make_tokens(base_tok + 10, 200);
                shallow.max_new_tokens = 4;
                const std::uint64_t shid = sched.submit_request(std::move(shallow));

                RequestSpec deep_short;
                deep_short.prompt_tokens = base_doc;
                auto tail2 = make_tokens(base_tok + 11, 100);
                deep_short.prompt_tokens.insert(deep_short.prompt_tokens.end(), tail2.begin(), tail2.end());
                deep_short.max_new_tokens = 4;
                const std::uint64_t dsid = sched.submit_request(std::move(deep_short));

                bool saw_prefill = false;
                for (int s = 0; s < 16 && !saw_prefill; ++s) {
                    StepPlan p = sched.next_step();
                    if (p.kind == StepPlan::Kind::DecodeBatch) {
                        std::vector<DecodeStepResult> dr{{p.decode_entries[0].request_id, {904}, false}};
                        (void)sched.finish_decode_step(dr);
                    } else if (p.kind == StepPlan::Kind::PrefillBatch) {
                        std::size_t sum = 0;
                        bool has_deep = false;
                        for (const auto& cp : p.prefill_batch) {
                            sum += cp.tokens.size();
                            if (cp.request_id == dsid) has_deep = true;
                        }
                        require(!has_deep || sum <= 128u,
                                "16D shallow+deep PrefillBatch bypassed 128-token deep cap: " +
                                    std::to_string(sum));
                        std::vector<PrefillChunkResult> res;
                        for (const auto& cp : p.prefill_batch) res.push_back({cp.request_id, std::nullopt});
                        sched.finish_prefill_batch(res);
                        saw_prefill = true;
                    } else if (p.kind == StepPlan::Kind::PrefillChunk) {
                        sched.finish_prefill_chunk({p.prefill.request_id, std::nullopt});
                        saw_prefill = true;
                    }
                }
                require(saw_prefill, "16D shallow+deep scheduled prefill");
                (void)sched.cancel_request(shid);
                (void)sched.cancel_request(dsid);
            } else {
                (void)sched.cancel_request(pid);
            }

            (void)sched.cancel_request(did);
            (void)sid;
            require(sched.next_step().kind == StepPlan::Kind::Idle, "16D drain");
            (void)sched.take_completed();
            sched.validate_invariants();
            tree.evict_all_unlocked();
            require(kv.used_pages() == 0 && gdn.used_slots() == 0, "16D zero leaks");
        };
        check_tier(12288u, 512u, 16400u);
        check_tier(16384u, 256u, 16420u);
        check_tier(65536u, 128u, 16440u);
    }

    std::cout << "  [PASS] Test 16: Non-clamping rolling decode width (B=4), non-HoL waiting_ "
                 "admission, Interactive/Batch priority lanes & cold T=4096\n";
}

// ---- Test 17: In-Pass GDP Checkpoints (Zero Tail Split, Replay/Append Reuse, Cancel/Preempt) ----
void test_17_in_pass_gdp_checkpoint() {
    KvBlockAllocator kv(1024);
    ActiveSlotPool active(8);
    GdnCheckpointPool gdn(64);
    DFlashTipCache tips(8);
    RadixTree tree(kv, gdn, &tips, 4096);

    SchedulerConfig cfg;
    cfg.prefill_chunk_size = 4096;
    cfg.checkpoint_interval = 4096;
    cfg.max_running = 4;
    Scheduler sched(cfg, kv, active, gdn, tips, tree);

    // 17A: Exact 4096-token prompt (L % 64 == 0) finishes in ONE 4096-token chunk while saving
    // both the in-pass A-64 checkpoint (offset 4032) AND post_ops end checkpoint (4096).
    const auto p4096 = make_tokens(17001, 4096);
    {
        RequestSpec r;
        r.prompt_tokens = p4096;
        r.max_new_tokens = 1;
        const std::uint64_t id = sched.submit_request(std::move(r));
        StepPlan plan = sched.next_step();
        require(plan.kind == StepPlan::Kind::PrefillChunk &&
                    plan.prefill.request_id == id &&
                    plan.prefill.start_pos == 0u &&
                    plan.prefill.tokens.size() == 4096u &&
                    plan.prefill.is_final_chunk &&
                    plan.prefill.in_pass_ckpt_offset == 4032u &&
                    plan.prefill.in_pass_ckpt_slot >= 0 &&
                    plan.post_ops.size() == 1u &&
                    plan.post_ops[0].type == StepPlan::CheckpointOp::Save,
                "17A L=4096 must run in 1 chunk with in_pass_ckpt_offset=4032 + post_ops Save@4096");
        require(StepPlan::deserialize(plan.serialize()) == plan,
                "17A StepPlan serialization round-trip preserves in_pass_ckpt fields");
        sched.finish_prefill_chunk({id, dims::kEosToken});
        require(sched.take_completed().size() == 1u, "17A completed in 1 step");
        sched.validate_invariants();
    }

    // Exact replay (reserve_last_token=true) hits the in-pass 4032 checkpoint!
    {
        RequestSpec replay;
        replay.prompt_tokens = p4096;
        replay.max_new_tokens = 1;
        const auto done = run_single_request_to_completion(sched, std::move(replay), 17002);
        require(done.matched_prefix_tokens == 4032u,
                "17A exact replay must hit in-pass 4032 checkpoint, got " +
                    std::to_string(done.matched_prefix_tokens));
    }

    // Follow-up turn extending p4096 hits the post_ops 4096 checkpoint!
    {
        RequestSpec ext;
        ext.prompt_tokens = p4096;
        const auto suffix = make_tokens(17003, 50);
        ext.prompt_tokens.insert(ext.prompt_tokens.end(), suffix.begin(), suffix.end());
        ext.max_new_tokens = 1;
        const auto done = run_single_request_to_completion(sched, std::move(ext), 17004);
        require(done.matched_prefix_tokens == 4096u,
                "17A follow-up turn must hit 4096 checkpoint, got " +
                    std::to_string(done.matched_prefix_tokens));
    }

    // 17B: Unaligned 4050-token prompt (L % 64 == 18) runs in ONE 4050-token chunk with
    // in_pass_ckpt_offset=4032 and NO post_ops Save; follow-up hits 4032.
    const auto p4050 = make_tokens(17010, 4050);
    {
        RequestSpec r;
        r.prompt_tokens = p4050;
        r.max_new_tokens = 1;
        const std::uint64_t id = sched.submit_request(std::move(r));
        StepPlan plan = sched.next_step();
        require(plan.kind == StepPlan::Kind::PrefillChunk &&
                    plan.prefill.tokens.size() == 4050u &&
                    plan.prefill.is_final_chunk &&
                    plan.prefill.in_pass_ckpt_offset == 4032u &&
                    plan.prefill.in_pass_ckpt_slot >= 0 &&
                    plan.post_ops.empty(),
                "17B L=4050 must run in 1 chunk with in_pass_ckpt_offset=4032 and empty post_ops");
        sched.finish_prefill_chunk({id, dims::kEosToken});
        require(sched.take_completed().size() == 1u, "17B completed in 1 step");

        RequestSpec branch;
        branch.prompt_tokens.assign(p4050.begin(), p4050.begin() + 4032);
        const auto alt = make_tokens(17011, 30);
        branch.prompt_tokens.insert(branch.prompt_tokens.end(), alt.begin(), alt.end());
        branch.max_new_tokens = 1;
        const auto done = run_single_request_to_completion(sched, std::move(branch), 17012);
        require(done.matched_prefix_tokens == 4032u,
                "17B follow-up branch must hit in-pass 4032 checkpoint");
    }

    // 17C: Cancel while in-flight with in_pass_ckpt_slot allocated commits cleanly with 0 leaks.
    {
        RequestSpec r;
        r.prompt_tokens = make_tokens(17020, 4050);
        r.max_new_tokens = 10;
        const std::uint64_t id = sched.submit_request(std::move(r));
        StepPlan plan = sched.next_step();
        require(plan.kind == StepPlan::Kind::PrefillChunk &&
                    plan.prefill.in_pass_ckpt_offset == 4032u &&
                    plan.prefill.in_pass_ckpt_slot >= 0,
                "17C in-flight in-pass checkpoint allocated");
        require(sched.cancel_request(id), "17C cancel in-flight request");
        sched.finish_prefill_chunk({id, 999});
        require(sched.next_step().kind == StepPlan::Kind::Idle, "17C idle after cancel");
        sched.validate_invariants();
    }

    // 17D: Preemption leak check when a prefill request is preempted (zero leaked GDN slots).
    tree.evict_all_unlocked();
    require(kv.used_pages() == 0 && gdn.used_slots() == 0 && active.used_slots() == 0 &&
                tips.used_slots() == 0,
            "Test 17 zero leaks after eviction");
    std::cout << "  [PASS] Test 17: In-pass GDP checkpoints (1-pass L=4096 & L=4050, replay/branch "
                 "reuse, serialization, cancel 0 leaks)\n";
}

// ---- Test 18: Block-boundary interruptible / layer-sliced prefill ----
void test_18_layer_sliced_prefill() {
    // 17A: Full lifecycle — zero overhead [0,40) when idle; sliced [b_begin,b_end) interleaved
    // with active decode; Restore only on slice 0; Save only on final slice b_end == 40;
    // StepPlan serialization round-trip; immediate completion [b_begin,40) when decoder exits.
    {
        KvBlockAllocator kv(1024);
        ActiveSlotPool active(4);
        GdnCheckpointPool gdn(32);
        DFlashTipCache tips(8);
        RadixTree tree(kv, gdn, &tips, 1024);

        SchedulerConfig cfg;
        cfg.max_running = 4;
        cfg.prefill_chunk_size = 2048;
        cfg.cold_prefill_chunk_size = 4096;
        cfg.mixed_prefill_chunk_size = 512;
        cfg.sliced_mixed_prefill_chunk_size = 1024;
        cfg.layer_sliced_prefill_blocks = 8;  // fixed 8-block slices (5 slices per chunk)
        cfg.layer_slice_budget_ms = 0.0f;
        cfg.checkpoint_interval = 1024;
        cfg.decode_priority_ratio = 2;
        cfg.max_decode_priority_ratio = 6;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        // Seed a 1024-tok prefix while decoding_ is EMPTY -> MUST run un-sliced [0, 40)!
        const auto shared_prefix = make_tokens(17000, 1024);
        RequestSpec seed;
        seed.prompt_tokens = shared_prefix;
        seed.max_new_tokens = 1;
        (void)sched.submit_request(std::move(seed));
        int seed_prefill_steps = 0;
        while (true) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::Idle) break;
            require(p.kind == StepPlan::Kind::PrefillChunk, "17A seed prefill chunk");
            require(p.prefill.block_begin == 0 && p.prefill.block_end == dims::kLayers,
                    "17A idle prefill must run full un-sliced [0, kLayers)");
            ++seed_prefill_steps;
            sched.finish_prefill_chunk({p.prefill.request_id,
                                        p.prefill.is_final_chunk ? std::optional<TokenId>(701)
                                                                 : std::nullopt});
        }
        require(seed_prefill_steps >= 1, "17A seed ran");
        (void)sched.take_completed();

        // Start an active decoder (max_new_tokens = 14 so it finishes mid-chunk!).
        RequestSpec dec;
        dec.prompt_tokens = make_tokens(17010, 128);
        dec.max_new_tokens = 14;
        const std::uint64_t dec_id = sched.submit_request(std::move(dec));
        while (sched.decoding_count() == 0) {
            StepPlan p = sched.next_step();
            require(p.kind == StepPlan::Kind::PrefillChunk, "17A dec prefill");
            require(p.prefill.block_begin == 0 && p.prefill.block_end == dims::kLayers,
                    "17A solo dec prefill is un-sliced");
            sched.finish_prefill_chunk({p.prefill.request_id,
                                        p.prefill.is_final_chunk ? std::optional<TokenId>(702)
                                                                 : std::nullopt});
        }

        // Submit a 2048-tok request sharing the first 1024-tok cached prefix + 1024 uncached tokens.
        RequestSpec sliced;
        sliced.prompt_tokens = shared_prefix;
        auto ext = make_tokens(17020, 1024);
        sliced.prompt_tokens.insert(sliced.prompt_tokens.end(), ext.begin(), ext.end());
        sliced.max_new_tokens = 2;
        const std::uint64_t sl_id = sched.submit_request(std::move(sliced));

        std::int32_t expected_b = 0;
        int restore_ops = 0;
        int save_ops = 0;
        int interleaved_decodes = 0;
        int slice_count = 0;
        bool saw_non_final_slice = false;
        bool saw_mid_chunk_fast_finish = false;

        while (true) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::Idle) break;

            // Verify binary serialization round-trip on every sliced plan!
            const auto wire = p.serialize();
            const StepPlan round = StepPlan::deserialize(wire);
            require(round == p, "17A StepPlan round-trip");

            if (p.kind == StepPlan::Kind::DecodeBatch) {
                ++interleaved_decodes;
                std::vector<DecodeStepResult> dr;
                for (const auto& e : p.decode_entries) {
                    dr.push_back({e.request_id, {710}, false});
                }
                (void)sched.finish_decode_step(dr);
            } else if (p.kind == StepPlan::Kind::PrefillChunk) {
                require(p.prefill.request_id == sl_id, "17A slice belongs to sl_id");
                // Chunk size must be kept at 1024 (not shrunk to 512/128)!
                if (expected_b == 0 && p.prefill.start_pos == 1024u) {
                    require(p.prefill.tokens.size() == 960u || p.prefill.tokens.size() == 1024u,
                            "17A sliced mixed chunk kept efficient size, got " +
                                std::to_string(p.prefill.tokens.size()));
                }
                require(p.prefill.block_begin == expected_b,
                        "17A block_begin continuity: expected " + std::to_string(expected_b) +
                            " got " + std::to_string(p.prefill.block_begin));
                if (p.prefill.block_begin == 0) {
                    if (!p.pre_ops.empty()) ++restore_ops;
                } else {
                    require(p.pre_ops.empty(), "17A resumed slice must NOT re-run Restore pre_ops");
                    require(!p.prefill.reset_active_slot,
                            "17A resumed slice must NOT reset_active_slot");
                    require(p.prefill.block_table_delta.empty(),
                            "17A resumed slice must NOT re-upload block_table_delta");
                }
                if (p.prefill.block_end < dims::kLayers) {
                    saw_non_final_slice = true;
                    require(p.post_ops.empty(),
                            "17A intermediate slice must NOT emit CheckpointOp::Save post_ops");
                    expected_b = p.prefill.block_end;
                } else {
                    if (p.prefill.block_begin > 0 &&
                        p.prefill.block_end - p.prefill.block_begin > cfg.layer_sliced_prefill_blocks) {
                        saw_mid_chunk_fast_finish = true;
                    }
                    if (!p.post_ops.empty()) ++save_ops;
                    expected_b = 0;
                }
                ++slice_count;
                const bool emit_tok = p.prefill.is_final_chunk && p.prefill.is_last_slice();
                sched.finish_prefill_chunk(
                    {p.prefill.request_id, emit_tok ? std::optional<TokenId>(720) : std::nullopt});
                sched.validate_invariants();
            }
        }
        require(saw_non_final_slice, "17A must have executed partial block slices while decoding");
        require(saw_mid_chunk_fast_finish,
                "17A once decoder exited mid-chunk, resumed slice should finish directly to kLayers");
        require(restore_ops == 1, "17A Restore must fire exactly once on slice 0");
        require(save_ops >= 1, "17A Save must fire on final slice");
        require(interleaved_decodes >= 6, "17A decode interleaved between slices");
        (void)dec_id;
        (void)slice_count;
        auto done = sched.take_completed();
        require(done.size() == 2, "17A both requests completed");
        sched.validate_invariants();
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0, "17A zero leaks");
    }

    // 17B: Cancellation mid-chunk (both while paused between slices AND during in-flight slice)
    // must cleanly discard slice cursor without corrupting KV, GDP, or RadixTree.
    {
        KvBlockAllocator kv(512);
        ActiveSlotPool active(4);
        GdnCheckpointPool gdn(16);
        DFlashTipCache tips(4);
        RadixTree tree(kv, gdn, &tips, 1024);

        SchedulerConfig cfg;
        cfg.max_running = 4;
        cfg.prefill_chunk_size = 1024;
        cfg.sliced_mixed_prefill_chunk_size = 1024;
        cfg.layer_sliced_prefill_blocks = 4;
        cfg.checkpoint_interval = 1024;
        cfg.decode_priority_ratio = 2;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        // Start an active decoder.
        RequestSpec dec;
        dec.prompt_tokens = make_tokens(17100, 128);
        dec.max_new_tokens = 100;
        const std::uint64_t dec_id = sched.submit_request(std::move(dec));
        while (sched.decoding_count() == 0) {
            StepPlan p = sched.next_step();
            sched.finish_prefill_chunk({p.prefill.request_id,
                                        p.prefill.is_final_chunk ? std::optional<TokenId>(730)
                                                                 : std::nullopt});
        }

        // Case 1: Cancel while PAUSED at block 4 (during interleaved decode).
        RequestSpec c1;
        c1.prompt_tokens = make_tokens(17110, 1024);
        c1.max_new_tokens = 8;
        const std::uint64_t c1_id = sched.submit_request(std::move(c1));
        while (true) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::DecodeBatch) {
                (void)sched.finish_decode_step(std::vector<DecodeStepResult>{{dec_id, {731}, false}});
            } else if (p.kind == StepPlan::Kind::PrefillChunk) {
                require(p.prefill.request_id == c1_id && p.prefill.block_begin == 0 &&
                            p.prefill.block_end == 4,
                        "17B case1 slice 0 [0,4)");
                sched.finish_prefill_chunk({c1_id, std::nullopt});
                break;
            }
        }
        require(sched.cancel_request(c1_id), "17B cancel paused slice owner");
        // Next step reaps c1 cleanly and runs DecodeBatch!
        {
            StepPlan p = sched.next_step();
            require(p.kind == StepPlan::Kind::DecodeBatch, "17B reaped paused slice owner");
            (void)sched.finish_decode_step(std::vector<DecodeStepResult>{{dec_id, {732}, false}});
            sched.validate_invariants();
        }
        // RadixTree must NOT contain any uncommitted c1 tokens!
        require(tree.match_prefix(make_tokens(17110, 1024)).matched_tokens == 0,
                "17B cancelled uncommitted chunk must not pollute RadixTree");

        // Case 2: Cancel WHILE an intermediate slice is IN FLIGHT.
        RequestSpec c2;
        c2.prompt_tokens = make_tokens(17120, 1024);
        c2.max_new_tokens = 8;
        const std::uint64_t c2_id = sched.submit_request(std::move(c2));
        while (true) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::DecodeBatch) {
                (void)sched.finish_decode_step(std::vector<DecodeStepResult>{{dec_id, {733}, false}});
            } else if (p.kind == StepPlan::Kind::PrefillChunk) {
                require(p.prefill.request_id == c2_id && p.prefill.block_begin == 0 &&
                            p.prefill.block_end == 4,
                        "17B case2 in-flight slice [0,4)");
                require(sched.cancel_request(c2_id), "17B cancel in-flight slice");
                sched.finish_prefill_chunk({c2_id, std::nullopt});
                break;
            }
        }
        sched.validate_invariants();
        require(sched.prefilling_count() == 0, "17B in-flight cancelled slice immediately released");
        require(tree.match_prefix(make_tokens(17120, 1024)).matched_tokens == 0,
                "17B in-flight cancelled chunk must not pollute RadixTree");

        (void)sched.cancel_request(dec_id);
        require(sched.next_step().kind == StepPlan::Kind::Idle, "17B drain");
        (void)sched.take_completed();
        sched.validate_invariants();
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0 && active.used_slots() == 0,
                "17B zero leaks");
    }

    // 17C: Preemption mid-chunk under KV pressure.
    {
        // Exact tight KV pool: 18 pages = 1152 tokens.
        // Decoder starts at 110 tokens (2 pages = 128 cap, plenty of room for first 2 decode steps),
        // then sliced prefill runs slice 0 and allocates all 16 remaining pages (1024 toks -> 0 free).
        // When decoder grows past pos 120 (pos + spec_width > 128), it needs page 3 and MUST preempt
        // the paused mid-chunk prefill cleanly without leaking pages/slots or corrupting slice_owner_.
        KvBlockAllocator kv(18);
        ActiveSlotPool active(4);
        GdnCheckpointPool gdn(16);
        DFlashTipCache tips(4);
        RadixTree tree(kv, gdn, &tips, 512);

        SchedulerConfig cfg;
        cfg.max_running = 4;
        cfg.prefill_chunk_size = 1024;
        cfg.sliced_mixed_prefill_chunk_size = 1024;
        cfg.layer_sliced_prefill_blocks = 8;
        cfg.checkpoint_interval = 1024;
        cfg.decode_priority_ratio = 2;
        cfg.reserve_pages_per_running = 0;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        RequestSpec dec;
        dec.prompt_tokens = make_tokens(17200, 110);  // 2 pages (128 tok capacity)
        dec.max_new_tokens = 32;
        const std::uint64_t dec_id = sched.submit_request(std::move(dec));
        while (sched.decoding_count() == 0) {
            StepPlan p = sched.next_step();
            sched.finish_prefill_chunk({p.prefill.request_id,
                                        p.prefill.is_final_chunk ? std::optional<TokenId>(740)
                                                                 : std::nullopt});
        }

        RequestSpec pre;
        pre.prompt_tokens = make_tokens(17210, 1024);  // 16 pages -> 2 + 16 = 18 pages (0 free!)
        pre.allow_prefix_reuse = false;                // no A-64 split -> full 16-page chunk
        pre.max_new_tokens = 2;
        const std::uint64_t pre_id = sched.submit_request(std::move(pre));

        bool saw_slice_start = false;
        bool saw_preemption = false;
        while (true) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::Idle) break;
            if (p.kind == StepPlan::Kind::PrefillChunk) {
                if (p.prefill.request_id == pre_id && p.prefill.block_end < dims::kLayers) {
                    saw_slice_start = true;
                }
                const bool emit_tok = p.prefill.is_final_chunk && p.prefill.is_last_slice();
                sched.finish_prefill_chunk(
                    {p.prefill.request_id, emit_tok ? std::optional<TokenId>(741) : std::nullopt});
            } else if (p.kind == StepPlan::Kind::DecodeBatch) {
                if (sched.metrics().preemptions_total > 0) saw_preemption = true;
                std::vector<DecodeStepResult> dr;
                for (const auto& e : p.decode_entries) {
                    dr.push_back({e.request_id, {742, 743}, false});
                }
                (void)sched.finish_decode_step(dr);
            }
            sched.validate_invariants();
        }
        require(saw_slice_start, "17C prefill entered mid-chunk slice");
        require(saw_preemption, "17C paused sliced prefill was cleanly preempted under KV pressure");
        auto done = sched.take_completed();
        require(done.size() == 2, "17C both decoder and resumed prefill completed cleanly");
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0, "17C zero leaks");
        (void)dec_id;
    }

    // 17D: Prefix sharing across two concurrent requests during sliced prefill.
    {
        KvBlockAllocator kv(512);
        ActiveSlotPool active(4);
        GdnCheckpointPool gdn(16);
        DFlashTipCache tips(4);
        RadixTree tree(kv, gdn, &tips, 1024);

        SchedulerConfig cfg;
        cfg.max_running = 4;
        cfg.prefill_chunk_size = 1024;
        cfg.sliced_mixed_prefill_chunk_size = 1024;
        cfg.layer_sliced_prefill_blocks = 10;
        cfg.checkpoint_interval = 1024;
        cfg.decode_priority_ratio = 1;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        RequestSpec dec;
        dec.prompt_tokens = make_tokens(17300, 128);
        dec.max_new_tokens = 40;
        const std::uint64_t dec_id = sched.submit_request(std::move(dec));
        while (sched.decoding_count() == 0) {
            StepPlan p = sched.next_step();
            sched.finish_prefill_chunk({p.prefill.request_id,
                                        p.prefill.is_final_chunk ? std::optional<TokenId>(750)
                                                                 : std::nullopt});
        }

        const auto common = make_tokens(17310, 1024);
        RequestSpec r1, r2;
        r1.prompt_tokens = common;
        auto t1 = make_tokens(17311, 128);
        r1.prompt_tokens.insert(r1.prompt_tokens.end(), t1.begin(), t1.end());
        r1.max_new_tokens = 2;

        r2.prompt_tokens = common;
        auto t2 = make_tokens(17312, 128);
        r2.prompt_tokens.insert(r2.prompt_tokens.end(), t2.begin(), t2.end());
        r2.max_new_tokens = 2;

        const std::uint64_t r1_id = sched.submit_request(std::move(r1));
        const std::uint64_t r2_id = sched.submit_request(std::move(r2));

        std::uint32_t r2_first_start_pos = 999999u;
        while (true) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::Idle) break;
            if (p.kind == StepPlan::Kind::DecodeBatch) {
                std::vector<DecodeStepResult> dr;
                for (const auto& e : p.decode_entries) dr.push_back({e.request_id, {751}, false});
                (void)sched.finish_decode_step(dr);
            } else if (p.kind == StepPlan::Kind::PrefillChunk) {
                if (p.prefill.request_id == r2_id && r2_first_start_pos == 999999u) {
                    r2_first_start_pos = p.prefill.start_pos;
                }
                const bool emit_tok = p.prefill.is_final_chunk && p.prefill.is_last_slice();
                sched.finish_prefill_chunk(
                    {p.prefill.request_id, emit_tok ? std::optional<TokenId>(752) : std::nullopt});
            }
            sched.validate_invariants();
        }
        require(r2_first_start_pos == 1024u,
                "17D sibling r2 must share r1's sliced checkpoint at pos 1024, got " +
                    std::to_string(r2_first_start_pos));
        (void)r1_id;
        (void)dec_id;
        (void)sched.take_completed();
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0, "17D zero leaks");
    }

    // 17E: Online block-type-aware ms/block budgeting adapts to measured slice times and isolates
    // heavy deep-context DSA blocks.
    {
        KvBlockAllocator kv(4096);
        ActiveSlotPool active(4);
        GdnCheckpointPool gdn(32);
        DFlashTipCache tips(4);
        RadixTree tree(kv, gdn, &tips, 4096);

        SchedulerConfig cfg;
        cfg.max_running = 4;
        cfg.prefill_chunk_size = 2048;
        cfg.sliced_mixed_prefill_chunk_size = 1024;
        cfg.layer_sliced_prefill_blocks = 3;
        cfg.layer_slice_budget_ms = 16.0f;
        cfg.checkpoint_interval = 4096;
        cfg.decode_priority_ratio = 2;
        cfg.max_decode_priority_ratio = 6;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        // Start a decoder that stays active across both prefill chunks.
        RequestSpec dec;
        dec.prompt_tokens = make_tokens(17400, 128);
        dec.max_new_tokens = 1000;
        const std::uint64_t dec_id = sched.submit_request(std::move(dec));
        while (sched.decoding_count() == 0) {
            StepPlan p = sched.next_step();
            sched.finish_prefill_chunk({p.prefill.request_id,
                                        p.prefill.is_final_chunk ? std::optional<TokenId>(760)
                                                                 : std::nullopt});
        }

        // Submit a 2048-tok prefill: report fast (2.0 ms/block) on chunk 1, then slow (12.0 ms/block)
        // on chunk 2 -> online EMA must widen on chunk 1 and tighten slice size on chunk 2!
        RequestSpec r;
        r.prompt_tokens = make_tokens(17410, 2048);
        r.max_new_tokens = 2;
        const std::uint64_t rid = sched.submit_request(std::move(r));

        int chunk1_slices = 0;
        int chunk2_slices = 0;
        while (true) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::Idle) break;
            if (p.kind == StepPlan::Kind::DecodeBatch) {
                std::vector<DecodeStepResult> dr;
                for (const auto& e : p.decode_entries) dr.push_back({e.request_id, {761}, false});
                (void)sched.finish_decode_step(dr);
            } else if (p.kind == StepPlan::Kind::PrefillChunk) {
                const int n_blocks = p.prefill.block_end - p.prefill.block_begin;
                if (p.prefill.start_pos == 0) {
                    ++chunk1_slices;
                    sched.finish_prefill_chunk({rid, std::nullopt, false, FinishReason::None, 0,
                                                false, static_cast<double>(n_blocks) * 2.0});
                } else {
                    ++chunk2_slices;
                    const bool emit = p.prefill.is_final_chunk && p.prefill.is_last_slice();
                    sched.finish_prefill_chunk({rid, emit ? std::optional<TokenId>(762)
                                                          : std::nullopt,
                                                false, FinishReason::None, 0, false,
                                                static_cast<double>(n_blocks) * 12.0});
                    if (emit) break;
                }
            }
        }
        require(chunk2_slices > chunk1_slices * 2,
                "17E slow measured ms/block must tighten slice size on chunk 2 (" +
                    std::to_string(chunk1_slices) + " -> " + std::to_string(chunk2_slices) + ")");
        (void)sched.cancel_request(rid);
        (void)sched.cancel_request(dec_id);
        require(sched.next_step().kind == StepPlan::Kind::Idle, "17E drain");
        (void)sched.take_completed();
        sched.validate_invariants();
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0, "17E zero leaks");
    }

    std::cout << "  [PASS] Test 18: Block-boundary interruptible/layer-sliced prefill "
                 "(interleave, Restore/Save gating, cancel, preemption, prefix sharing, online budget)\n";
}

// ---- Test 19: ITL-deadline adaptive prefill slicing, ms-credit pacing & long-ctx B>=5 lift ----
void test_19_itl_deadline_slicing_and_longctx_spec_lift() {
    // 19A: ITL-deadline adaptive slicing + deep-context 512/256 chunk cap + ms-credit pacing
    // while keeping solo prefill (decoding_.empty()) 100% untouched at full 4096 chunks.
    {
        KvBlockAllocator kv(16384);
        ActiveSlotPool active(16);
        GdnCheckpointPool gdn(64);
        DFlashTipCache tips(8);
        RadixTree tree(kv, gdn, &tips, 4096);

        SchedulerConfig cfg;
        cfg.max_running = 16;
        cfg.prefill_chunk_size = 2048;
        cfg.cold_prefill_chunk_size = 4096;
        cfg.mixed_prefill_chunk_size = 512;
        cfg.sliced_mixed_prefill_chunk_size = 1024;
        cfg.layer_sliced_prefill_blocks = 2;
        cfg.layer_slice_budget_ms = 10.0f;
        cfg.target_p95_itl_ms = 17.5f;
        cfg.mixed_decode_share = 0.90f;
        cfg.checkpoint_interval = 4096;
        cfg.decode_priority_ratio = 2;
        cfg.max_decode_priority_ratio = 6;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        // 1) Verify solo prefill (decoding_.empty()) STILL uses full 4096-tok un-sliced chunks!
        RequestSpec solo;
        solo.prompt_tokens = make_tokens(19000, 8192);
        solo.max_new_tokens = 1;
        const std::uint64_t solo_id = sched.submit_request(std::move(solo));
        int solo_chunks = 0;
        while (true) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::Idle) break;
            require(p.kind == StepPlan::Kind::PrefillChunk && p.prefill.request_id == solo_id,
                    "19A solo prefill");
            require(p.prefill.block_begin == 0 && p.prefill.block_end == dims::kLayers,
                    "19A solo prefill must stay un-sliced [0, kLayers)");
            require(p.prefill.tokens.size() == 4096u,
                    "19A solo prefill must stay at full cold_prefill_chunk_size=4096, got " +
                        std::to_string(p.prefill.tokens.size()));
            ++solo_chunks;
            sched.finish_prefill_chunk({solo_id,
                                        p.prefill.is_final_chunk ? std::optional<TokenId>(1901)
                                                                 : std::nullopt});
        }
        require(solo_chunks == 2, "19A 8192 solo prompt ran in 2x4096 chunks");
        (void)sched.take_completed();

        // 2) Seed a 65536-tok prefix so a deep-context prefill starts at pos = 65536 (>= 64K).
        const auto deep_prefix = make_tokens(19100, 65536);
        {
            RequestSpec seed;
            seed.prompt_tokens = deep_prefix;
            seed.max_new_tokens = 1;
            (void)sched.submit_request(std::move(seed));
            while (!sched.empty()) {
                StepPlan p = sched.next_step();
                if (p.kind == StepPlan::Kind::PrefillChunk) {
                    sched.finish_prefill_chunk({p.prefill.request_id,
                                                p.prefill.is_final_chunk ? std::optional<TokenId>(1902)
                                                                         : std::nullopt});
                }
            }
            (void)sched.take_completed();
        }

        // 3) Start an active decoder with observed 12.7 ms decode steps -> deadline budget = 4.3 ms.
        RequestSpec dec;
        dec.prompt_tokens = make_tokens(19200, 256);
        dec.max_new_tokens = 200;
        const std::uint64_t dec_id = sched.submit_request(std::move(dec));
        while (sched.decoding_count() == 0) {
            StepPlan p = sched.next_step();
            sched.finish_prefill_chunk({p.prefill.request_id,
                                        p.prefill.is_final_chunk ? std::optional<TokenId>(1903)
                                                                 : std::nullopt});
        }
        sched.observe_decode_timing(12.7);

        // 4) Submit a 65536 + 2048 deep-context prefill while decoder is active.
        RequestSpec deep_pf;
        deep_pf.prompt_tokens = deep_prefix;
        auto tail = make_tokens(19300, 2048);
        deep_pf.prompt_tokens.insert(deep_pf.prompt_tokens.end(), tail.begin(), tail.end());
        deep_pf.max_new_tokens = 2;
        const std::uint64_t pf_id = sched.submit_request(std::move(deep_pf));

        bool checked_chunk_size = false;
        int decode_steps_between_slices = 0;
        int max_decode_burst = 0;
        int dsa_isolated_slices = 0;
        int slices_seen = 0;
        while (slices_seen < 12) {
            StepPlan p = sched.next_step();
            if (p.kind == StepPlan::Kind::DecodeBatch) {
                ++decode_steps_between_slices;
                std::vector<DecodeStepResult> dr;
                for (const auto& e : p.decode_entries) dr.push_back({e.request_id, {1910}, false});
                (void)sched.finish_decode_step(dr);
                sched.observe_decode_timing(12.7);
            } else if (p.kind == StepPlan::Kind::PrefillChunk) {
                require(p.prefill.request_id == pf_id, "19A prefill chunk belongs to deep_pf");
                if (!checked_chunk_size) {
                    // Deep-context (>=64K) sliced chunk must scale down to <= 512!
                    require(p.prefill.tokens.size() <= 512u,
                            "19A >=64K sliced mixed chunk must scale to <=512, got " +
                                std::to_string(p.prefill.tokens.size()));
                    checked_chunk_size = true;
                }
                if (slices_seen > 0) {
                    max_decode_burst = std::max(max_decode_burst, decode_steps_between_slices);
                }
                decode_steps_between_slices = 0;
                const int n_blocks = p.prefill.block_end - p.prefill.block_begin;
                if (n_blocks == 1 && dims::block_spec(p.prefill.block_begin).is_dsa) {
                    ++dsa_isolated_slices;
                }
                // Simulate realistic 215K T=512 timings: 4.1 ms for a DSA block, 1.5 ms per GDP block.
                double sim_ms = 0.0;
                for (std::int32_t b = p.prefill.block_begin; b < p.prefill.block_end; ++b) {
                    sim_ms += dims::block_spec(b).is_dsa ? 4.1 : 1.5;
                }
                const bool emit = p.prefill.is_final_chunk && p.prefill.is_last_slice();
                sched.finish_prefill_chunk(
                    {pf_id, emit ? std::optional<TokenId>(1911) : std::nullopt, false,
                     FinishReason::None, 0, false, sim_ms});
                ++slices_seen;
            }
        }
        require(checked_chunk_size, "19A verified deep-context sliced chunk <= 512");
        require(dsa_isolated_slices >= 1, "19A heavy DSA block isolated into 1-block slice");
        require(max_decode_burst >= 4, "19A L2-amortized decode burst >= 4 steps between slices");

        // 5) Verify long-context B>=5 spec width lift (Angle 45.2):
        // Short ctx (<64K): B=8 -> 2 (unchanged); Long ctx (>=64K): B=8 -> 4, B=12 -> 3!
        require(sched.batch_spec_width_for(8, 4096u) == 2,
                "19A short-ctx B=8 stays at V2Agg width=2");
        require(sched.batch_spec_width_for(8, 65536u) == 4,
                "19A long-ctx (>=64K) B=8 lifts to width=4");
        require(sched.batch_spec_width_for(12, 65536u) == 3,
                "19A long-ctx (>=64K) B=12 lifts to width=3");
        require(sched.batch_spec_width_for(4, 4096u) == 4,
                "19A B=4 stays at width=4");

        (void)sched.cancel_request(pf_id);
        (void)sched.cancel_request(dec_id);
        require(sched.next_step().kind == StepPlan::Kind::Idle, "19A drain");
        (void)sched.take_completed();
        sched.validate_invariants();
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0, "19A zero leaks");
    }

    // 19B: Short multi-user burst (8 concurrent 32-tok prompts) admits into 1 packed PrefillBatch
    // without per-prompt layer slicing or ms-credit starvation under target_p95_itl_ms + 90% share.
    {
        KvBlockAllocator kv(2048);
        ActiveSlotPool active(16);
        GdnCheckpointPool gdn(32);
        DFlashTipCache tips(8);
        RadixTree tree(kv, gdn, &tips, 1024);

        SchedulerConfig cfg;
        cfg.max_running = 16;
        cfg.prefill_chunk_size = 2048;
        cfg.cold_prefill_chunk_size = 4096;
        cfg.mixed_prefill_chunk_size = 512;
        cfg.sliced_mixed_prefill_chunk_size = 1024;
        cfg.layer_sliced_prefill_blocks = 2;
        cfg.layer_slice_budget_ms = 10.0f;
        cfg.target_p95_itl_ms = 17.5f;
        cfg.mixed_decode_share = 0.90f;
        cfg.short_prefill_threshold = 512;
        cfg.decode_priority_ratio = 1;
        cfg.max_decode_priority_ratio = 6;
        Scheduler sched(cfg, kv, active, gdn, tips, tree);

        // First prompt enters decoding_, then 7 short prompts arrive concurrently.
        std::vector<std::uint64_t> ids;
        {
            RequestSpec r0;
            r0.prompt_tokens = make_tokens(19500, 32);
            r0.max_new_tokens = 20;
            ids.push_back(sched.submit_request(std::move(r0)));
            StepPlan p0 = sched.next_step();
            require(p0.kind == StepPlan::Kind::PrefillChunk, "19B r0 prefill");
            sched.finish_prefill_chunk({p0.prefill.request_id, std::optional<TokenId>(900)});
        }
        sched.observe_decode_timing(12.5);
        for (int i = 1; i < 8; ++i) {
            RequestSpec ri;
            ri.prompt_tokens = make_tokens(19600 + i * 100, 32);
            ri.max_new_tokens = 20;
            ids.push_back(sched.submit_request(std::move(ri)));
        }
        int steps_until_all_decoding = 0;
        bool saw_packed_batch = false;
        while (sched.decoding_count() < 8u && steps_until_all_decoding < 10) {
            StepPlan p = sched.next_step();
            ++steps_until_all_decoding;
            if (p.kind == StepPlan::Kind::DecodeBatch) {
                std::vector<DecodeStepResult> dr;
                for (const auto& e : p.decode_entries) dr.push_back({e.request_id, {901}, false});
                (void)sched.finish_decode_step(dr);
                sched.observe_decode_timing(12.5);
            } else if (p.kind == StepPlan::Kind::PrefillBatch) {
                saw_packed_batch = true;
                std::vector<PrefillChunkResult> pr;
                for (const auto& c : p.prefill_batch) {
                    require(c.block_begin == 0 && c.block_end == dims::kLayers,
                            "19B packed short batch must run un-sliced");
                    pr.push_back({c.request_id, std::optional<TokenId>(902)});
                }
                sched.finish_prefill_batch(pr);
            } else if (p.kind == StepPlan::Kind::PrefillChunk) {
                require(p.prefill.block_begin == 0 && p.prefill.block_end == dims::kLayers,
                        "19B tiny short prompt must not be layer-sliced");
                sched.finish_prefill_chunk({p.prefill.request_id, std::optional<TokenId>(902)});
            }
        }
        require(sched.decoding_count() == 8u, "19B all 8 short prompts must admit promptly");
        require(saw_packed_batch, "19B 7 concurrent short prompts must pack into PrefillBatch");
        require(steps_until_all_decoding <= 3,
                "19B admission must finish in <=3 steps (got " +
                    std::to_string(steps_until_all_decoding) + ")");
        for (auto id : ids) (void)sched.cancel_request(id);
        require(sched.next_step().kind == StepPlan::Kind::Idle, "19B drain");
        (void)sched.take_completed();
        sched.validate_invariants();
        tree.evict_all_unlocked();
        require(kv.used_pages() == 0 && gdn.used_slots() == 0, "19B zero leaks");
    }

    std::cout << "  [PASS] Test 19: ITL-deadline adaptive slicing, ms-credit pacing, short-burst "
                 "packing, solo-prefill isolation & long-ctx B>=5 spec lift\n";
}

}  // namespace

int main() {
    std::cout << "Running chonkengine::cache Radix + Continuous Batching Scheduler tests...\n";
    test_dsa_launch_plan();
    test_pool_sizing();
    test_allocators_and_vision_keys();
    test_host_terminal_batch();
    test_1_eight_alternating_agent_sessions();
    test_2_branching_probe();
    test_3_mid_prompt_divergence();
    test_4_state_cost_eviction();
    test_5_mixed_128k_prefill_and_6_decodes();
    test_6_cancellation_and_preemption_leak_check();
    test_7_step_plan_serialization_round_trip();
    test_8_packed_short_prefill_batch();
    test_vision_turns();
    test_vision_preview_resize(20);
    test_vision_preview_resize(320);
    test_bounded_short_prefill();
    test_short_bypass_during_scan();
    test_warm_prefill_fairness();
    test_split_under_pressure();
    test_pack_medium_tails();
    test_serial_branch_boundary();
    test_shared_branch_boundary();
    test_concurrent_split_prefix();
    test_concurrent_prefix_reuse();
    test_tip_lookup_at_restore();
    test_admission_without_reclaimable_pages();
    test_9_adaptive_mixed_chunking_and_warm_batch();
    test_10_anti_thrash_churn_and_tinylfu();
    test_11_rolling_gen_end_checkpoint();
    test_12_4k_stride_and_no_phantom_splits();
    test_13_mixed_512_cap_and_dynamic_dpr();
    test_14_radix_memcmp_and_metrics();
    test_15_branch_checkpoint_and_fork_eviction();
    test_16_non_clamping_decode_and_priority_lanes();
    test_17_in_pass_gdp_checkpoint();
    test_18_layer_sliced_prefill();
    test_19_itl_deadline_slicing_and_longctx_spec_lift();
    std::cout << "ALL RADIX & SCHEDULER TESTS PASSED!\n";
    return 0;
}
