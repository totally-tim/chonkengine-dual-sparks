#pragma once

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

    void select(const std::uint32_t* masks, int count) noexcept {
        std::fill_n(bits, kWords, masks ? 0 : -1);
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
