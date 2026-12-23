#pragma once

#include "core/model_dims.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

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

// Amortize the Q tile over consecutive logical pages without starving short grids.
constexpr int dsa_score_pages_per_cta(int pages, int query_tiles) noexcept {
    constexpr int target = 2 * 48;  // Two CTAs per SM on GB10.
    const int tiles = pages * query_tiles;
    return tiles >= 8 * target ? 8 : tiles >= 4 * target ? 4 : tiles >= 2 * target ? 2 : 1;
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

struct DsaScorePlan {
    int capacity;
    int mma_rows;
};

constexpr DsaScorePlan dsa_score_plan(int total, int stride, std::size_t workspace_bytes,
                                      bool single_sequence) noexcept {
    int capacity = dsa_score_capacity(total, stride, workspace_bytes);
    if (!single_sequence || stride <= dims::kIndexerTopK) return {capacity, 0};

    // Choose the reduction tree before retiling. A short physical slab can
    // still belong to an MMA chunk, and a short original tail must stay SIMT.
    int mma_rows = 0;
    if (capacity >= 16) {
        const int tail = total % capacity;
        mma_rows = tail < 16 ? total - tail : total;
    }
    // Bound the live score slab, leaving 8 MiB of L2 for keys, scales and IDs.
    // Keep the reservation intact: it determines the scorer above and is shared with B > 1.
    capacity = dsa_score_capacity(total, stride, dsa_live_score_bytes(workspace_bytes));
    if (capacity < total && capacity >= kMmaQueryTile) capacity -= capacity % kMmaQueryTile;
    return {capacity, mma_rows};
}

}  // namespace chonkengine::kernels
