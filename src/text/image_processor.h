#pragma once

// Pixtral image decoding and preprocessing matching mistral-common ImageEncoder (Tekken v15).
// Decodes base64 data URIs (PNG/JPEG/BMP/GIF/TGA via stb_image, WebP via optional libwebp.so.7),
// composites alpha onto white RGB, clamps longest edge to 1540 px, computes merged token grid
// (w_tok, h_tok), resizes with exact box/INTER_AREA resampling to (w_tok*28, h_tok*28), applies
// CLIP mean/std normalization, and packs row-major BF16 patches [grid_h * grid_w, 588].

#include "kernels/vision/vision_dims.h"

#include <cstdint>
#include <string_view>
#include <vector>

namespace chonkengine::text {

struct ProcessedImage {
    int32_t grid_h = 0;  // patches along height (multiple of spatial_merge_size=2)
    int32_t grid_w = 0;  // patches along width  (multiple of spatial_merge_size=2)
    // Raw IEEE-754 BF16 bits, shape [grid_h * grid_w, 588] in (C, ph, pw) patch layout.
    std::vector<uint16_t> patches_bf16;
    // Retained only when a paged request can be preempted and replayed.
    std::vector<uint8_t> resized_rgb;
    // 64-bit content hash of the encoded image bytes (for prefix-cache safety).
    uint64_t content_hash = 0;

    [[nodiscard]] int32_t num_patches() const noexcept { return grid_h * grid_w; }
    [[nodiscard]] int32_t token_rows() const noexcept {
        return grid_h / vision_dims::kVisionSpatialMerge;
    }
    [[nodiscard]] int32_t token_cols() const noexcept {
        return grid_w / vision_dims::kVisionSpatialMerge;
    }
    [[nodiscard]] int32_t num_image_tokens() const noexcept {
        return token_rows() * token_cols();
    }
    // Total placeholder tokens in prompt: (token_cols + 1) * token_rows (includes [IMG_BREAK]/[IMG_END]).
    [[nodiscard]] int32_t total_placeholder_tokens() const noexcept {
        return (token_cols() + 1) * token_rows();
    }
};

struct ImageProcessOptions {
    int32_t max_image_size        = vision_dims::kVisionMaxImageSize;  // 1540
    int32_t patch_size            = vision_dims::kVisionPatchSize;     // 14
    int32_t merge_size            = vision_dims::kVisionSpatialMerge;  // 2
    std::size_t max_encoded_bytes = 32ULL << 20;                       // 32 MiB encoded limit
};

struct PixtralGrid {
    int32_t width_tokens  = 0;  // merged token columns
    int32_t height_tokens = 0;  // merged token rows
    int32_t resized_w     = 0;  // width_tokens * patch_size * merge_size
    int32_t resized_h     = 0;  // height_tokens * patch_size * merge_size
};

// Exact mistral-common ImageEncoder._image_to_num_tokens geometry.
[[nodiscard]] PixtralGrid pixtral_image_grid(int32_t height, int32_t width,
                                             int32_t max_image_size = vision_dims::kVisionMaxImageSize,
                                             int32_t patch_size     = vision_dims::kVisionPatchSize,
                                             int32_t merge_size     = vision_dims::kVisionSpatialMerge);

// Recreate BF16 patches from retained resized_rgb on preemption replay.
[[nodiscard]] std::vector<uint16_t> replay_image_patches(const ProcessedImage& image);

// Decode a data URI ("data:image/...;base64,...") into Pixtral BF16 patches.
[[nodiscard]] ProcessedImage process_image_url(std::string_view url,
                                               const ImageProcessOptions& options = {});

// Decode raw encoded image bytes into Pixtral BF16 patches.
[[nodiscard]] ProcessedImage process_image_bytes(const uint8_t* data, std::size_t size,
                                                 const ImageProcessOptions& options = {});

}  // namespace chonkengine::text
