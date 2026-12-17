#pragma once

// Fixed dimensions of the Mistral 5 Nano Pixtral 30-layer ViT vision encoder.
#include "core/model_dims.h"

#include <cstdint>

namespace chonkengine::vision_dims {

inline constexpr int32_t kVisionHidden          = dims::kVisionHidden;        // 2048
inline constexpr int32_t kVisionInter           = dims::kVisionInter;         // 6144 (SwiGLU w1, w3, w2)
inline constexpr int32_t kVisionHeads           = dims::kVisionHeads;         // 16
inline constexpr int32_t kVisionHeadDim         = dims::kVisionHeadDim;       // 128
inline constexpr int32_t kVisionLayers          = dims::kVisionLayers;        // 30
inline constexpr int32_t kVisionDepth           = kVisionLayers;              // 30
inline constexpr int32_t kVisionPatchSize       = dims::kVisionPatchSize;     // 14
inline constexpr int32_t kVisionSpatialMerge    = dims::kVisionSpatialMerge;  // 2
inline constexpr int32_t kVisionMergeUnit       = kVisionSpatialMerge * kVisionSpatialMerge;  // 4
inline constexpr int32_t kVisionMergedPatchSize = kVisionPatchSize * kVisionSpatialMerge;  // 28
inline constexpr int32_t kVisionMaxImageSize    = dims::kVisionMaxImageSize;  // 1540
inline constexpr int32_t kVisionMaxGridSide     = kVisionMaxImageSize / kVisionPatchSize;  // 110
inline constexpr int32_t kVisionMaxPatches      = kVisionMaxGridSide * kVisionMaxGridSide;  // 12100
inline constexpr int32_t kVisionPatchDim        = dims::kVisionPatchDim;      // 3 * 14 * 14 = 588
inline constexpr int32_t kVisionMergeDim        = dims::kVisionMergeDim;      // 2048 * 4 = 8192
inline constexpr int32_t kVisionOutHidden       = dims::kHidden;              // 3072
inline constexpr float kVisionRopeTheta         = dims::kVisionRopeTheta;     // 10000.0
inline constexpr float kVisionRmsEps            = dims::kRmsEps;              // 1e-5

// CLIP normalization constants used by mistral-common ImageEncoder.transform_image.
inline constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
inline constexpr float kClipStd[3]  = {0.26862954f, 0.26130258f, 0.27577711f};

inline constexpr int32_t kVisionTokenId      = dims::kTokImg;       // 10 ([IMG])
inline constexpr int32_t kVisionBreakTokenId = dims::kTokImgBreak;  // 12 ([IMG_BREAK])
inline constexpr int32_t kVisionEndTokenId   = dims::kTokImgEnd;    // 13 ([IMG_END])

}  // namespace chonkengine::vision_dims
