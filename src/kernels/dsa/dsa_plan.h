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

// Dense rows only need counts. A sparse workspace must fit a complete padded
// row, and intermediate chunks should end on a query tile when possible.
inline constexpr int kQueryTile = 8;
constexpr int dsa_score_capacity(int total, int stride, std::size_t workspace_bytes) noexcept {
    if (stride <= dims::kIndexerTopK) return total;
    const auto rows = workspace_bytes / (stride * sizeof(float));
    if (rows >= static_cast<std::size_t>(total)) return total;
    const int fit = static_cast<int>(rows);
    return fit >= kQueryTile ? fit - fit % kQueryTile : fit;
}

}  // namespace chonkengine::kernels
