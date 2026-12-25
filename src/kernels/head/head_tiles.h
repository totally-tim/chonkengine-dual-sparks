#pragma once

#define CHONKENGINE_HEAD_TILES_EXACT_ROW_MASK 1

#include "core/model_dims.h"

#include <algorithm>
#include <cstdint>

namespace chonkengine::kernels {

// One bit covers one 32-token word of a rank's local sampler mask.
// A tile can be skipped only when no live row will inspect a token in it.
struct HeadTiles {
    static constexpr int kRows = 32;
    static constexpr int kTiles = dims::kVocab / 2 / kRows;
    static constexpr int kWords = (kTiles + 31) / 32;
    static_assert(dims::kVocab % (2 * kRows) == 0);
    std::int32_t bits[kWords];
    // Non-zero whenever ALL live rows must run exact full-vocab lm_head (even if all 32-token tile
    // bits are 1 or TP=1 passes tiles=nullptr).
    std::int32_t force_exact = 0;
    // Per-row exact override bitmask: bit t == 1 => row t (0 <= t < 32) requires exact full-vocab
    // lm_head (e.g., masked, penalized, or allowlist-filtered row), while unconstrained rows in
    // the same batch may remain screened.
    std::uint32_t exact_row_mask = 0u;

    void set_all_exact() noexcept {
        std::fill_n(bits, kWords, -1);
        force_exact    = 1;
        exact_row_mask = 0xFFFFFFFFu;
    }

    void set_row_exact(int row) noexcept {
        if (row >= 0 && row < 32) {
            exact_row_mask |= (1u << row);
        }
    }

    void select(const std::uint32_t* masks, int count) noexcept {
        std::fill_n(bits, kWords, masks ? 0 : -1);
        force_exact    = masks ? 1 : 0;
        exact_row_mask = masks ? 0xFFFFFFFFu : 0u;
        if (!masks) return;
        for (int i = 0; i < count; ++i, masks += kTiles) {
            for (int w = 0; w < kWords; ++w) {
                std::uint32_t active = 0;
                for (int j = 0; j < std::min(32, kTiles - w * 32); ++j) {
                    active |= std::uint32_t(masks[w * 32 + j] != 0u) << j;
                }
                bits[w] |= static_cast<std::int32_t>(active);
            }
        }
    }
};

}  // namespace chonkengine::kernels
