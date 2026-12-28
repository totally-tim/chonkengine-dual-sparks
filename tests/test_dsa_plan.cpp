// Host unit tests for DSA long-context planning:
//   - Outer 16K K-slab sizing & Q-chunk alignment
//   - 48-SM multi-CTA parallel radix shard selection & workspace bounds
//   - TP=2 even/odd logical page sharding bijectivity, monotonicity, and causal balance
#include "kernels/dsa/dsa_plan.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace chonkengine::kernels;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

namespace {

void test_k_slab_plan() {
    constexpr std::size_t kMiB = std::size_t{1} << 20;

    // Ample workspace & real 215K workspace (52.5 MiB) at 215K..1M prefill (T=2048):
    // full 1024-row Q-chunks (16 MMA tiles -> 16x L2 K reuse), 8K seed + streaming filtered slabs.
    for (int stride : {215040, 262144, 512000, 1048576}) {
        const auto plan = dsa_score_plan(2048, stride, 256 * kMiB, /*single_sequence=*/true);
        CHECK(plan.k_slab_keys == kSeedKeys);
        CHECK(plan.k_slab_q_chunk == kStreamMaxQChunk);
        CHECK(plan.mma_rows == 2048);
        CHECK(dsa_k_slab_workspace_bytes(plan.k_slab_q_chunk) <= 256 * kMiB);
    }
    {
        const std::size_t ws_215k = static_cast<std::size_t>(64) * 215040 * sizeof(float);  // 52.5 MiB
        const auto plan = dsa_score_plan(2048, 215040, ws_215k, /*single_sequence=*/true);
        CHECK(plan.k_slab_keys == kSeedKeys);
        CHECK(plan.k_slab_q_chunk == kStreamMaxQChunk);
        CHECK(plan.mma_rows == 2048);
        CHECK(dsa_k_slab_workspace_bytes(plan.k_slab_q_chunk) <= ws_215k);
    }

    // Tight 16 MiB workspace at 215K prefill (T=2048): Q_chunk = 320 (5 x Q=64 tiles).
    {
        const auto plan = dsa_score_plan(2048, 215040, 16 * kMiB, /*single_sequence=*/true);
        CHECK(plan.k_slab_keys == kSeedKeys);
        CHECK(plan.k_slab_q_chunk == 320);
        CHECK(plan.k_slab_q_chunk % kMmaQueryTile == 0);
        CHECK(dsa_k_slab_workspace_bytes(plan.k_slab_q_chunk) <= 16 * kMiB);
        CHECK(plan.mma_rows == 2048);
    }

    // 32K prefill with real 8 MiB workspace: activates streaming K-slab with Q_chunk = 128.
    {
        const auto plan = dsa_score_plan(2048, 32768, 8 * kMiB, /*single_sequence=*/true);
        CHECK(plan.k_slab_keys == kSeedKeys);
        CHECK(plan.k_slab_q_chunk == 128);
        CHECK(dsa_k_slab_workspace_bytes(plan.k_slab_q_chunk) <= 8 * kMiB);
        CHECK(plan.mma_rows == 2048);
    }

    // Short tail (< 16 rows) after streaming Q-chunk stays SIMT when flat capacity fits.
    {
        const auto plan = dsa_score_plan(520, 215040, 256 * kMiB, /*single_sequence=*/true);
        CHECK(plan.k_slab_keys == kSeedKeys);
        CHECK(plan.k_slab_q_chunk == kStreamMaxQChunk);
        CHECK(plan.mma_rows == 512);
        CHECK(plan.capacity >= 8);
    }

    // Small workspace that cannot fit even 1 flat 1M row or decode-filtered still runs K-slab.
    {
        const auto plan = dsa_score_plan(24, 1048576, 3 * kMiB, /*single_sequence=*/true);
        CHECK(plan.k_slab_keys == kSeedKeys);
        CHECK(plan.k_slab_q_chunk == 24);
        CHECK(plan.mma_rows == 24);
        CHECK(dsa_k_slab_workspace_bytes(plan.k_slab_q_chunk) <= 3 * kMiB);
    }

    // Decode/verify:
    //   - T=1..16 @ 215K & 1M stay on headpacked/multiq decode (L2-hot flat or zero-copy filtered,
    //     never splitting T=9..15 into 2 flat chunks!).
    //   - T=24, 32 @ 215K stay on L2-hot flat multiq (flat_cap >= total); at 1M they route cleanly
    //     to the Q=64 256-thread Q-in-regs K-slab path (faster than 8-group multiq!).
    {
        const std::size_t ws_215k = static_cast<std::size_t>(64) * 215040 * sizeof(float);
        const std::size_t ws_1m   = static_cast<std::size_t>(64) * 1048576 * sizeof(float);
        for (int total : {1, 2, 3, 4, 8, 9, 12, 15, 16}) {
            for (int stride : {107520, 215040}) {
                const auto plan = dsa_score_plan(total, stride, ws_215k, /*single_sequence=*/true);
                CHECK(plan.k_slab_keys == 0);
                CHECK(plan.mma_rows == 0);
                CHECK(plan.capacity >= total);
            }
            for (int stride : {524288, 1048576}) {
                const auto plan = dsa_score_plan(total, stride, ws_1m, /*single_sequence=*/true);
                CHECK(plan.k_slab_keys == 0);
                CHECK(plan.mma_rows == 0);
                CHECK(plan.capacity >= total);
                CHECK(dsa_decode_filtered_workspace_bytes(total) <= ws_1m);
            }
        }
        for (int total : {24, 32}) {
            const auto p215 = dsa_score_plan(total, 107520, ws_215k, /*single_sequence=*/true);
            CHECK(p215.k_slab_keys == 0 && p215.capacity >= total);
            // 16 MiB L2-capped live slab (always enforced on GB10; pass explicit 16 MiB on CPU builds)
            const auto p1m_l2 = dsa_score_plan(total, 524288, 16 * kMiB, /*single_sequence=*/true);
            CHECK(p1m_l2.k_slab_keys == kSeedKeys && p1m_l2.mma_rows == total);
#ifdef CHONKENGINE_GB10
            const auto p1m = dsa_score_plan(total, 524288, ws_1m, /*single_sequence=*/true);
            CHECK(p1m.k_slab_keys == kSeedKeys && p1m.mma_rows == total);
#endif
        }
    }

    // Batched (single_sequence=false) NEVER triggers K-slab.
    for (int total : {4, 16, 64, 256}) {
        const auto plan = dsa_score_plan(total, 215040, 256 * kMiB, /*single_sequence=*/false);
        CHECK(plan.k_slab_keys == 0);
        CHECK(plan.mma_rows == 0);
    }

    // Short context (stride <= kSeedKeys = 8192) stays flat even for T=2048.
    for (int stride : {2048, 2112, 4096, 8192}) {
        const auto plan = dsa_score_plan(2048, stride, 256 * kMiB, /*single_sequence=*/true);
        CHECK(plan.k_slab_keys == 0);
    }

    // 32K prefill ALWAYS uses streaming exact K-slab (4x fewer score writes than flat!).
    {
        const auto plan = dsa_score_plan(2048, 32768, 256 * kMiB, /*single_sequence=*/true);
        CHECK(plan.k_slab_keys == kSeedKeys);
        CHECK(plan.k_slab_q_chunk == kStreamMaxQChunk);
    }

    // Lowered P3.2 query-owned split-Q threshold covers 4K..215K.
    CHECK(kDsaSplitQMinKeys == 4096);
    CHECK(kSlabMaxQChunk == 1024);
    CHECK(kStreamMaxQChunk == 512);
    CHECK(dsa_seed_eff_span(1616, 192) == 1615);
    CHECK(dsa_seed_eff_span(449, 192) == 449);
    CHECK(dsa_seed_eff_span(192, 192) == 192);
    // 48-CTA full-wave alignment (1 CTA/SM 512t Q=64 on GB10) & 96-CTA alignment:
    CHECK(dsa_wave_aligned_k_blocks(128, 8, 8, 48) == 18);   // 8 * 18 = 144 CTAs (3 exact waves!)
    CHECK(dsa_wave_aligned_k_blocks(256, 8, 32, 48) == 12);  // 8 * 12 = 96 CTAs (2 exact waves!)
    CHECK(dsa_wave_aligned_k_blocks(512, 8, 32, 48) == 18);  // 8 * 18 = 144 CTAs (3 exact waves!)
    CHECK(dsa_wave_aligned_k_blocks(1600, 8, 32, 48) == 54); // 8 * 54 = 432 CTAs (9 exact waves!)
    CHECK(dsa_wave_aligned_k_blocks(128, 4, 8, 96) == 24);   // 4 * 24 = 96 CTAs (1 exact wave!)
    CHECK(dsa_wave_aligned_k_blocks(512, 8, 32, 96) == 24);  // 8 * 24 = 192 CTAs (2 exact waves!)
}

void test_parallel_radix_plan() {
    constexpr std::size_t kMiB = std::size_t{1} << 20;

    // With ample workspace at 215K, shard count caps 12-bit high_partials <= 1.5-3.0 MiB:
    // T=1..2 -> 48, T=3 -> 32, T=4 -> 24 (<= 96 CTAs / 1.5 MiB), T=5..32 -> 48 / m_tiles.
    CHECK(dsa_parallel_radix_shards(1, 215040, 64 * kMiB) == 48);
    CHECK(dsa_parallel_radix_shards(2, 215040, 64 * kMiB) == 48);
    CHECK(dsa_parallel_radix_shards(3, 215040, 64 * kMiB) == 32);
    CHECK(dsa_parallel_radix_shards(4, 215040, 64 * kMiB) == 24);
    CHECK(dsa_parallel_radix_shards(6, 215040, 64 * kMiB) == 24);
    CHECK(dsa_parallel_radix_shards(8, 215040, 64 * kMiB) == 24);
    CHECK(dsa_parallel_radix_shards(12, 215040, 64 * kMiB) == 16);
    CHECK(dsa_parallel_radix_shards(16, 215040, 64 * kMiB) == 12);
    CHECK(dsa_parallel_radix_shards(24, 215040, 64 * kMiB) == 8);
    CHECK(dsa_parallel_radix_shards(32, 215040, 64 * kMiB) == 6);
    CHECK(dsa_parallel_radix_shards(33, 215040, 64 * kMiB) == 1);
    CHECK(dsa_parallel_radix_shards(48, 215040, 64 * kMiB) == 1);
    CHECK(dsa_parallel_radix_shards(64, 215040, 64 * kMiB) == 1);
    for (int chunk = 1; chunk <= 64; ++chunk) {
        const int mt = (chunk + 3) / 4;
        const int want =
            (chunk <= 32) ? (mt == 1 ? ((chunk <= 2) ? 48 : (96 / chunk)) : (48 / mt)) : 1;
        CHECK(dsa_parallel_radix_shards(chunk, 215040, 64 * kMiB) == want);
    }

    // Tight workspace with zero headroom beyond score rows falls back cleanly to S = 1.
    for (int chunk : {1, 2, 4, 8, 16, 32}) {
        const std::size_t exact = static_cast<std::size_t>(chunk) * 215040 * sizeof(float);
        CHECK(dsa_parallel_radix_shards(chunk, 215040, exact) == 1);
    }

    // Short contexts cap shards so every shard owns >= kParallelRadixMinKeysPerShard keys.
    CHECK(dsa_parallel_radix_shards(1, 2048, 64 * kMiB) == 2);
    CHECK(dsa_parallel_radix_shards(1, 1024, 64 * kMiB) == 1);
    CHECK(dsa_parallel_radix_shards(1, 40960, 64 * kMiB) == 40);

    // Every selected shard count fits strictly inside workspace_bytes after aligned score rows.
    for (int stride : {4096, 16384, 65536, 215040, 512000}) {
        for (int chunk : {1, 2, 3, 4, 8, 12, 16, 24, 32, 48, 64}) {
            for (std::size_t extra : {std::size_t{0}, std::size_t{256} << 10, std::size_t{1} << 20, std::size_t{8} << 20}) {
                const std::size_t sc = dsa_plan_align256(static_cast<std::size_t>(chunk) * stride * sizeof(float));
                const std::size_t ws = sc + extra;
                const int S = dsa_parallel_radix_shards(chunk, stride, ws);
                CHECK(S >= 1 && S <= kParallelRadixMaxShards);
                if (S > 1) {
                    CHECK(sc + dsa_parallel_radix_scratch_bytes(chunk, S) <= ws);
                }
            }
        }
    }
}

void test_tp2_even_odd_sharding() {
    // Gate check.
    CHECK(!dsa_use_tp2_shard(1, 215040, true));
    CHECK(!dsa_use_tp2_shard(2, 16384, true));
    CHECK(dsa_use_tp2_shard(2, 16385, true));
    CHECK(dsa_use_tp2_shard(2, 215040, true));
    CHECK(!dsa_use_tp2_shard(2, 215040, false));

    // Exhaustive bijective, monotonic, parity, and causal balance verification for n in [0, 4500].
    std::vector<int> seen;
    for (int n = 0; n <= 4500; ++n) {
        const int n0 = dsa_sharded_local_keys(n, 0);
        const int n1 = dsa_sharded_local_keys(n, 1);
        CHECK(n0 + n1 == n);
        // Causal balance: ranks never differ by more than 1 page (64 tokens), even for small n!
        CHECK(n0 >= n1 && (n0 - n1) <= 64);

        const int pages = (n + 63) / 64;
        const int p0 = dsa_sharded_local_pages(pages, 0);
        const int p1 = dsa_sharded_local_pages(pages, 1);
        CHECK(p0 + p1 == pages);
        CHECK(n0 <= p0 * 64 && n1 <= p1 * 64);

        seen.assign(static_cast<std::size_t>(n), 0);
        for (int rank = 0; rank < 2; ++rank) {
            const int nr = (rank == 0) ? n0 : n1;
            int prev = -1;
            for (int i = 0; i < nr; ++i) {
                const int gpos = dsa_sharded_local_to_global_pos(i, rank);
                CHECK(gpos > prev);  // Strictly monotonic -> local tie-break == global tie-break!
                CHECK(gpos >= 0 && gpos < n);
                CHECK(((gpos / 64) & 1) == rank);
                ++seen[static_cast<std::size_t>(gpos)];
                prev = gpos;
            }
        }
        for (int g = 0; g < n; ++g) CHECK(seen[static_cast<std::size_t>(g)] == 1);
    }

    // Large long-context spot checks (215K, 512K, 1M).
    for (int n : {16385, 65535, 65536, 65537, 215039, 215040, 215041, 512000, 1048575, 1048576}) {
        const int n0 = dsa_sharded_local_keys(n, 0);
        const int n1 = dsa_sharded_local_keys(n, 1);
        CHECK(n0 + n1 == n);
        CHECK(n0 >= n1 && (n0 - n1) <= 64);
        if (n0 > 0) CHECK(dsa_sharded_local_to_global_pos(n0 - 1, 0) < n);
        if (n1 > 0) CHECK(dsa_sharded_local_to_global_pos(n1 - 1, 1) < n);
    }
}

}  // namespace

int main() {
    test_k_slab_plan();
    test_parallel_radix_plan();
    test_tp2_even_odd_sharding();
    std::printf("[PASS] DSA long-context plan (K-slab, 48-SM parallel radix, TP=2 even/odd sharding)\n");
    return 0;
}
