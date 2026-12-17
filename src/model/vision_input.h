#pragma once

#include "kernels/vision/vision_dims.h"

#include <cstdint>

namespace chonkengine::model {

struct VisionImageInput {
    int32_t grid_h          = 0;
    int32_t grid_w          = 0;
    const uint16_t* patches = nullptr;  // rank 0 host BF16 [grid_h * grid_w * 588]
    int32_t token_offset    = 0;        // prompt token offset of first [IMG]
    int32_t token_count     = 0;        // (grid_h / 2) * (grid_w / 2)
};

// Units are consecutive, disjoint ranges of Pixtral ViT layers (0..30).
struct VisionSlice {
    int32_t begin = 0;
    int32_t end   = vision_dims::kVisionDepth;
    int32_t parts = 1;

    [[nodiscard]] bool final() const { return end == vision_dims::kVisionDepth * parts; }
};

}  // namespace chonkengine::model
