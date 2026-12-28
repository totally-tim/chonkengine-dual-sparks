#pragma once

#include "core/model_dims.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define CHONKENGINE_DSA_PLAN_HD __host__ __device__
#else
#define CHONKENGINE_DSA_PLAN_HD
#endif

namespace chonkengine::kernels {

// Trunk verification and MTP key their graphs on position + 1.
// Keep the dense bucket separate.
constexpr std::int32_t select_mtp_keys_bucket(std::int32_t end_pos, std::int32_t capacity) noexcept {
    for (int limit : {dims::kIndexerTopK, 8192, 16384, 32768, 65536, 131072, 262144, 524288}) {
        if (end_pos <= limit) return std::min(limit, capacity);
    }
    return capacity;
}

inline constexpr int kQueryTile = 8;
inline constexpr int kMmaQueryTile = 64;

// Outer streaming exact K-slab constants for long-context prefill:
//   - Stratified global seed pass scores 32 sink + 64/192 coprime-strided middle + 32 recency
//     pages in 256-row L2-resident sub-chunks to pin every sparse query's exact initial top-2048
//     and exact (thresh_u32, cutoff_max_pos) cutoff across the entire context immediately.
//   - Remaining unseeded middle pages scan backwards in geometric slabs with 48 KiB static-SMEM
//     Q=64 128-thread 2-CTA/SM FP8 MMA (96 CTAs/wave, branchless ReLU+FMA, 0 weight shuffles,
//     dynamic chunk-32 candidate reservation, 0 spills!) and exact threshold filtering.
//   - kStreamMaxQChunk = 512 (8 Q=64 tiles -> 8x L2 reuse of K pages, 96-CTA exact full waves).
inline constexpr int kSlabKeys           = 16384;
inline constexpr int kSlabPages          = kSlabKeys / 64;
inline constexpr int kSlabMaxQChunk      = 1024;  // 1024 rows = 16 MiB <= comm::kLargeSlotBytes (32 MiB)
inline constexpr int kSeedEndPages       = 32;  // 32 sink pages [0..31] + 32 recency pages [L-32..L-1]
inline constexpr int kSeedMidPages       = 64;  // 64 uniformly strided pages across [32 .. L-32)
inline constexpr int kSeedPages          = kSeedEndPages * 2 + kSeedMidPages;  // 128 pages = 8192 keys
inline constexpr int kSeedKeys           = kSeedPages * 64;                    // 8192
inline constexpr int kStreamCandCap      = 4096;
inline constexpr int kStreamCandCapWide  = 8192;  // Wide candidate cap when workspace allows (extra overflow headroom)
inline constexpr int kStreamMaxQChunk    = 512;
inline constexpr int kStreamSeedSubQ     = 256;
inline constexpr int kDsaSplitQMinKeys   = 4096;
inline constexpr std::size_t kScorePosBytes = 8;  // sizeof(DsaScorePos) == sizeof(comm::TopKPair)

// Zero-copy exact stratified-seed threshold-filtered decode/verify (T <= 16, scores > 10 MiB L2):
//   - When T * stride * 4 <= 10 MiB (215K T=1..24, 1M T=1..4), non-L2-polluting headpacked MMA
//     keeps scores_out 100% L2-resident for 48-SM parallel radix (fastest!).
//   - When T * stride * 4 > 10 MiB (1M T=5..16), zero-copy 16K-seed threshold-filtered headpacked/
//     multiq MMA eliminates 16-128 MB/step FP32 scores_out DRAM traffic and all par_radix launches!
//   - Larger decode/verify batches (T=17..32 @ 1M) route to the Q=64 256-thread Q-in-regs K-slab.
inline constexpr int kDecodeSeedEndPages     = 32;
inline constexpr int kDecodeSeedMidPages     = 192;
inline constexpr int kDecodeSeedPages        = kDecodeSeedEndPages * 2 + kDecodeSeedMidPages;  // 256
inline constexpr int kDecodeSeedKeys         = kDecodeSeedPages * 64;                          // 16384
inline constexpr int kDecodeCandCap          = 24576;
inline constexpr int kDecodeFilteredMaxT     = 16;
inline constexpr int kDecodeFilteredMinPages = 512;  // N_local >= 32,768 keys
inline constexpr std::size_t kDecodeL2FlatMaxBytes = std::size_t{10} << 20;  // 10 MiB L2-hot flat cap

// Thresholds for streaming K loads, TP=2 even/odd page sharding, and 96-CTA parallel radix.
inline constexpr int kStreamingKeysThreshold = 65536;
inline constexpr int kTpShardMinKeys = 16384;
inline constexpr int kHeadPackedMmaMinKeys = 4096;
inline constexpr int kParallelRadixMaxShards = 48;    // caps 12-bit high_partials <= 1.5-3.0 MiB
inline constexpr int kParallelRadixCompactCap = 16384;
inline constexpr int kParallelRadixCompactCapMax = 32768;
inline constexpr int kParallelRadixMinKeysPerShard = 1024;

CHONKENGINE_DSA_PLAN_HD constexpr std::size_t dsa_plan_align256(std::size_t v) noexcept {
    return (v + 255u) & ~std::size_t{255u};
}

// Amortize the Q tile over consecutive logical pages without starving short grids.
constexpr int dsa_score_pages_per_cta(int pages, int query_tiles) noexcept {
    constexpr int target = 2 * 48;  // Two CTAs per SM on GB10.
    const int tiles = pages * query_tiles;
    return tiles >= 8 * target ? 8 : tiles >= 4 * target ? 4 : tiles >= 2 * target ? 2 : 1;
}

// Exact odd coprime Bresenham span for stratified middle-page seeding (`span >= seed_mid`).
// Ensuring `eff_span` is odd whenever `span > seed_mid` makes `gcd(eff_span, 64) == 1`, so
// `mid_lo + (m * eff_span) / seed_mid` hits every residue mod 2, 4, 8, 16, 32, 64 uniformly
// and is immune to periodic cache aliasing (e.g. 512/2048-token blocks!).
CHONKENGINE_DSA_PLAN_HD constexpr int dsa_seed_eff_span(int span, int seed_mid) noexcept {
    if (span <= seed_mid) return span;
    return ((span & 1) == 0) ? (span - 1) : span;
}

CHONKENGINE_DSA_PLAN_HD constexpr int dsa_plan_gcd(int a, int b) noexcept {
    while (b != 0) {
        const int t = a % b;
        a           = b;
        b           = t;
    }
    return a > 0 ? a : 1;
}

// Choose K-block grid dimension `k_blocks` so `query_tiles * k_blocks` hits exact full
// waves (`wave_ctas = 48` for 1 CTA/SM, `96` for 2 CTAs/SM Q=64 128t on GB10).
constexpr int dsa_wave_aligned_k_blocks(int pages, int query_tiles, int max_pages_per_cta,
                                        int wave_ctas = 48) noexcept {
    if (pages <= 1 || query_tiles <= 0) return 1;
    const int k_wave = wave_ctas / dsa_plan_gcd(wave_ctas, query_tiles);
    const int min_k  = (pages + max_pages_per_cta - 1) / max_pages_per_cta;
    int k_blocks     = ((min_k + k_wave - 1) / k_wave) * k_wave;
    if (k_blocks > pages) {
        const int fit = (pages / k_wave) * k_wave;
        k_blocks      = (fit >= min_k && fit > 0) ? fit : pages;
    }
    return k_blocks > 0 ? k_blocks : 1;
}

// Amortize sQ loads over up to 32 consecutive pages (2048 keys) in threshold-filtered slabs.
constexpr int dsa_filtered_pages_per_cta(int pages, int query_tiles) noexcept {
    const int k_blocks = dsa_wave_aligned_k_blocks(pages, query_tiles, 32);
    return (pages + k_blocks - 1) / k_blocks;
}

constexpr std::size_t dsa_live_score_bytes(std::size_t workspace_bytes) noexcept {
#ifdef CHONKENGINE_GB10
    return std::min(workspace_bytes, std::size_t{16} << 20);
#else
    return workspace_bytes;
#endif
}

// Three high-digit histograms fill the 1.5 MiB left after 64 x 43,008 scores
// in the 12 MiB profile workspace. Never shrink a slab just to fit scratch.
inline constexpr int kRadixShards = 3;
inline constexpr int kRadixHighBins = 1 << 12;
inline constexpr int kRadixMaskKeys = 65536;
constexpr bool dsa_split_radix_fits(int rows, int stride, std::size_t workspace_bytes) noexcept {
    const std::size_t per_row = stride * sizeof(float) +
                                kRadixShards * kRadixHighBins * sizeof(std::uint16_t);
    return rows > 0 && rows <= 2 * 48 && stride >= 16384 && stride <= kRadixMaskKeys &&
           rows * per_row <= dsa_live_score_bytes(workspace_bytes);
}

// Dense rows only need counts. A sparse workspace must fit a complete padded
// row, and intermediate chunks should end on a query tile when possible.
constexpr int dsa_score_capacity(int total, int stride, std::size_t workspace_bytes) noexcept {
    if (stride <= dims::kIndexerTopK) return total;
    const auto rows = workspace_bytes / (stride * sizeof(float));
    if (rows >= static_cast<std::size_t>(total)) return total;
    const int fit = static_cast<int>(rows);
    return fit >= kQueryTile ? fit - fit % kQueryTile : fit;
}

// Total workspace bytes required for one streaming exact K-slab Q-chunk of `q_chunk` rows:
//   running_pairs [q_chunk][kIndexerTopK] DsaScorePos (16 KiB/row)
//   + cand_buf    [q_chunk][kStreamCandCap] DsaScorePos (32 KiB/row; aliased with seed_scores
//                 [min(q_chunk, kStreamSeedSubQ)][kSeedKeys] FP32 since 4096*8 == 8192*4 == 32 KiB!)
//   + row_state   [q_chunk] 16 B ({thresh_u32, count, cutoff_max_pos, pad})
//   + cand_count  [q_chunk] int32_t
//   + overflow    [q_chunk + 1] int32_t ({overflow_count, overflow_list[q_chunk]})
constexpr std::size_t dsa_k_slab_workspace_bytes(int q_chunk) noexcept {
    if (q_chunk <= 0) return 0;
    const std::size_t q = static_cast<std::size_t>(q_chunk);
    return dsa_plan_align256(q * static_cast<std::size_t>(dims::kIndexerTopK) * kScorePosBytes) +
           dsa_plan_align256(q * static_cast<std::size_t>(kStreamCandCap) * kScorePosBytes) +
           dsa_plan_align256(q * 16u) +
           dsa_plan_align256(q * sizeof(std::int32_t)) +
           dsa_plan_align256((q + 1u) * sizeof(std::int32_t));
}

// Workspace bytes for wide-cand-cap streaming prefill (cand_cap = 8192 when workspace allows).
constexpr std::size_t dsa_k_slab_wide_workspace_bytes(int q_chunk) noexcept {
    if (q_chunk <= 0) return 0;
    const std::size_t q    = static_cast<std::size_t>(q_chunk);
    const std::size_t sub  = static_cast<std::size_t>(q_chunk < kStreamSeedSubQ ? q_chunk : kStreamSeedSubQ);
    const std::size_t cand = dsa_plan_align256(q * static_cast<std::size_t>(kStreamCandCapWide) * kScorePosBytes);
    const std::size_t seed = dsa_plan_align256(sub * static_cast<std::size_t>(kDecodeSeedKeys) * sizeof(float));
    return dsa_plan_align256(q * static_cast<std::size_t>(dims::kIndexerTopK) * kScorePosBytes) +
           (cand > seed ? cand : seed) +
           dsa_plan_align256(q * 16u) +
           dsa_plan_align256(q * sizeof(std::int32_t)) +
           dsa_plan_align256((q + 1u) * sizeof(std::int32_t));
}

// Workspace bytes for zero-copy exact threshold-filtered decode/verify (T <= 32).
// seed_scores[chunk][16384] (64 KiB/row) aliases cand_buf[chunk][24576] (192 KiB/row).
constexpr std::size_t dsa_decode_filtered_workspace_bytes(int chunk) noexcept {
    if (chunk <= 0) return 0;
    const std::size_t q = static_cast<std::size_t>(chunk);
    return dsa_plan_align256(q * static_cast<std::size_t>(dims::kIndexerTopK) * kScorePosBytes) +
           dsa_plan_align256(q * static_cast<std::size_t>(kDecodeCandCap) * kScorePosBytes) +
           dsa_plan_align256(q * 16u) +
           dsa_plan_align256(q * sizeof(std::int32_t)) +
           dsa_plan_align256((q + 1u) * sizeof(std::int32_t));
}

// Choose Q-chunk size (up to kStreamMaxQChunk = 512) for streaming exact K-slab prefill so that:
//   1. running_pairs + cand_buf/seed_scores + metadata fit strictly inside `workspace_bytes`,
//   2. Intermediate chunks align to kMmaQueryTile (64) for 100% Q=64 tile utilization.
constexpr int dsa_k_slab_q_chunk(int total, std::size_t workspace_bytes) noexcept {
    if (total <= 0) return 0;
    int q = total;
    if (q > kStreamMaxQChunk) q = kStreamMaxQChunk;

    constexpr std::size_t kPerRowApprox =
        static_cast<std::size_t>(dims::kIndexerTopK) * kScorePosBytes +
        static_cast<std::size_t>(kStreamCandCap) * kScorePosBytes + 24u;
    const std::size_t ws_fit_sz = workspace_bytes / kPerRowApprox;
    if (static_cast<std::size_t>(q) > ws_fit_sz) q = static_cast<int>(ws_fit_sz);
    while (q > 0 && dsa_k_slab_workspace_bytes(q) > workspace_bytes) --q;
    if (q < total) {
        if (q >= kMmaQueryTile) {
            q -= q % kMmaQueryTile;
        } else if (q >= kQueryTile) {
            q -= q % kQueryTile;
        }
    }
    return q;
}

// Exact scratch bytes beyond the score buffer for S-shard 12-bit parallel radix top-K.
// Layout after align256(chunk * stride * sizeof(float)):
//   - high_partials: chunk * S * 4096 * sizeof(int32_t) (reused for gt_buf & 1024-bin mid on ovf)
//   - eq_cand:       chunk * compact_cap * sizeof(DsaScorePos) (8 B/pair for 1-read collect+emit!)
//   - row_state:     chunk * 32 B
//   - shard_meta:    chunk * S * 24 B (6 x int32_t)
constexpr std::size_t dsa_parallel_radix_scratch_bytes(
    int chunk, int shards, int compact_cap = kParallelRadixCompactCap) noexcept {
    if (chunk <= 0 || shards <= 1) return 0;
    const std::size_t c = static_cast<std::size_t>(chunk);
    const std::size_t s = static_cast<std::size_t>(shards);
    return dsa_plan_align256(c * s * static_cast<std::size_t>(kRadixHighBins) * sizeof(std::int32_t)) +
           dsa_plan_align256(c * static_cast<std::size_t>(compact_cap) * kScorePosBytes) +
           dsa_plan_align256(c * 32u) +
           dsa_plan_align256(c * s * 6u * sizeof(std::int32_t));
}

// Choose shard count S for 12-bit parallel radix so high_partials stays <= 1.5-3.0 MiB:
//   - T = 1..2: S = 48 (high_partials = 0.75-1.50 MiB, 48-96 CTAs in phase1/collect)
//   - T = 3..4: S = 96 / chunk (T=3 -> 32, T=4 -> 24; 96 CTAs & 1.50 MiB high_partials!)
//   - T = 5..32: S = 48 / m_tiles (keeps high_partials <= 3.00 MiB & <= 192 collect CTAs!)
constexpr int dsa_parallel_radix_shards(int chunk, int stride,
                                        std::size_t workspace_bytes) noexcept {
    if (chunk <= 0 || chunk > 32) return 1;
    if (stride < 2 * kParallelRadixMinKeysPerShard) return 1;
    const int m_tiles = (chunk + 3) / 4;
    int shards        = (m_tiles == 1) ? ((chunk <= 2) ? 48 : (96 / chunk)) : (48 / m_tiles);
    if (shards > kParallelRadixMaxShards) shards = kParallelRadixMaxShards;
    const int max_by_keys = stride / kParallelRadixMinKeysPerShard;
    if (shards > max_by_keys) shards = max_by_keys;
    if (shards <= 1) return 1;
    const std::size_t score_bytes =
        dsa_plan_align256(static_cast<std::size_t>(chunk) * static_cast<std::size_t>(stride) * sizeof(float));
    if (workspace_bytes <= score_bytes) return 1;
    const std::size_t avail = workspace_bytes - score_bytes;
    while (shards > 1 && dsa_parallel_radix_scratch_bytes(chunk, shards) > avail) {
        --shards;
    }
    return shards;
}

// Even/odd logical 64-token page sharding helpers for TP=2 distributed DSA indexing.
CHONKENGINE_DSA_PLAN_HD constexpr int dsa_sharded_local_pages(int total_pages, int tp_rank) noexcept {
    if (total_pages <= 0) return 0;
    return (tp_rank == 0) ? ((total_pages + 1) / 2) : (total_pages / 2);
}

CHONKENGINE_DSA_PLAN_HD constexpr int dsa_sharded_local_keys(int n, int tp_rank) noexcept {
    if (n <= 0) return 0;
    const int full_pages = n / 64;
    const int rem        = n % 64;
    const int my_full    = (tp_rank == 0) ? ((full_pages + 1) / 2) : (full_pages / 2);
    const int my_rem     = ((full_pages & 1) == tp_rank) ? rem : 0;
    return my_full * 64 + my_rem;
}

CHONKENGINE_DSA_PLAN_HD constexpr int dsa_sharded_local_to_global_pos(int local_idx,
                                                                      int tp_rank) noexcept {
    const int lp_local = local_idx / 64;
    const int off      = local_idx % 64;
    return (lp_local * 2 + tp_rank) * 64 + off;
}

constexpr bool dsa_use_tp2_shard(int tp_size, int max_keys, bool enabled = true) noexcept {
    return enabled && tp_size == 2 && max_keys > kTpShardMinKeys;
}

struct DsaScorePlan {
    int capacity       = 0;
    int mma_rows       = 0;
    int k_slab_keys    = 0;
    int k_slab_q_chunk = 0;
};

constexpr DsaScorePlan dsa_score_plan(int total, int stride, std::size_t workspace_bytes,
                                      bool single_sequence) noexcept {
    int capacity = dsa_score_capacity(total, stride, workspace_bytes);
    if (!single_sequence || stride <= dims::kIndexerTopK) return {capacity, 0, 0, 0};

    // Bound the live score slab, leaving 8 MiB of L2 for keys, scales and IDs.
    // Keep the reservation intact: it determines the scorer below and is shared with B > 1.
    int flat_cap = dsa_score_capacity(total, stride, dsa_live_score_bytes(workspace_bytes));
    if (flat_cap < total && flat_cap >= kMmaQueryTile) flat_cap -= flat_cap % kMmaQueryTile;

    // Small decode/verify chunks (total <= 32, e.g. T=1..32 @ 215K..1M) stay on the decode path:
    //   - At stride >= kDecodeFilteredMinPages * 64 (32K+): zero-copy stratified-seed threshold-
    //     filtered headpacked/multiq MMA handles all T=1..16 in ONE chunk (fixing 1M flat_cap=8
    //     2-chunk double-reads at T=9..15 and keeping T=1..16 off the Q=64 prefill k_slab!).
    //   - At shorter contexts (4K < stride < 32K): head-packed MMA + 12-bit parallel radix.
    if (total <= kDecodeFilteredMaxT && stride >= kDecodeFilteredMinPages * 64 &&
        workspace_bytes >= dsa_decode_filtered_workspace_bytes(total)) {
        return {std::max(flat_cap, std::min(total, capacity)), 0, 0, 0};
    }
    if (total <= 32 && flat_cap >= total && stride > kHeadPackedMmaMinKeys &&
        dsa_parallel_radix_shards(total, stride, workspace_bytes) >= 2) {
        return {flat_cap, 0, 0, 0};
    }

    // Streaming exact threshold-filtered K-slab tiling for single-sequence prefill
    // (total >= 16, stride > kSeedKeys = 8192): eliminates >95% of FP32 score DRAM traffic
    // for all stride > kSlabKeys (16384), and also activates at 16K when it widens Q-chunk.
    if (total >= 16 && stride > kSeedKeys) {
        const int slab_q = dsa_k_slab_q_chunk(total, workspace_bytes);
        if (slab_q >= 16 && (stride > kSlabKeys || slab_q > flat_cap)) {
            int mma_rows = total;
            if (flat_cap > 0) {
                const int tail = total % slab_q;
                mma_rows = (tail < 16) ? (total - tail) : total;
            }
            return {flat_cap, mma_rows, kSeedKeys, slab_q};
        }
    }

    // Choose the reduction tree before retiling. A short physical slab can
    // still belong to an MMA chunk, and a short original tail must stay SIMT.
    int mma_rows = 0;
    if (capacity >= 16) {
        const int tail = total % capacity;
        mma_rows = tail < 16 ? total - tail : total;
    }
    return {flat_cap, mma_rows, 0, 0};
}

}  // namespace chonkengine::kernels

#undef CHONKENGINE_DSA_PLAN_HD
