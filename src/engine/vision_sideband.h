#pragma once

#include "cache/scheduler.h"
#include "kernels/vision/vision_dims.h"
#include "model/vision_input.h"
#include "text/frontend.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace chonkengine::engine {

// Total prompt tokens occupied by a Pixtral image: (w_tok + 1) * h_tok (includes [IMG_BREAK]/[IMG_END]).
inline std::int64_t pixtral_placeholder_span(std::int32_t grid_h, std::int32_t grid_w) noexcept {
    const auto h_tok = std::int64_t(grid_h / vision_dims::kVisionSpatialMerge);
    const auto w_tok = std::int64_t(grid_w / vision_dims::kVisionSpatialMerge);
    return (w_tok + 1) * h_tok;
}

struct VisionImageKey {
    std::int32_t offset = 0;
    std::int32_t grid_h = 0;
    std::int32_t grid_w = 0;

    static VisionImageKey of(const model::VisionImageInput& im) {
        return {im.token_offset, im.grid_h, im.grid_w};
    }
    bool operator==(const VisionImageKey&) const = default;
};

struct VisionTail {
    using Chunk = cache::StepPlan::PrefillChunkPlan;

    std::uint64_t request = 0;
    std::uint32_t next    = 0;
    std::vector<VisionImageKey> ready;

    [[nodiscard]] std::size_t reused(const Chunk& pf,
                                     std::span<const model::VisionImageInput> images) const {
        if (request != pf.request_id || next != pf.start_pos) return 0;
        const auto count = std::min(ready.size(), images.size());
        for (std::size_t i = 0; i < count; ++i) {
            if (ready[i] != VisionImageKey::of(images[i])) return 0;
        }
        return count;
    }

    void append(const Chunk& pf, const model::VisionImageInput& image) {
        request = pf.request_id;
        next    = pf.start_pos;
        ready.push_back(VisionImageKey::of(image));
    }

    void consume(const Chunk& pf) {
        if (request != pf.request_id || next != pf.start_pos) return;
        next += static_cast<std::uint32_t>(pf.tokens.size());
        std::erase_if(ready, [&](const auto& im) {
            return im.offset + pixtral_placeholder_span(im.grid_h, im.grid_w) <=
                   static_cast<std::int64_t>(next);
        });
    }
};

// Control frame carrying Pixtral image metadata across ranks (NoPE: no mRoPE arrays needed).
struct VisionChunkSideband {
    using Chunk = cache::StepPlan::PrefillChunkPlan;

    std::vector<model::VisionImageInput> images;
    std::size_t reused                 = 0;
    const text::ProcessedImage* replay = nullptr;

    [[nodiscard]] std::span<const model::VisionImageInput> fresh() const {
        return std::span(images).subspan(reused);
    }

    static VisionChunkSideband build(const text::PreparedText& prompt, const Chunk& pf,
                                     const VisionTail& previous);
    [[nodiscard]] std::vector<std::uint8_t> serialize() const;
    static VisionChunkSideband read(std::span<const std::uint8_t> bytes, const Chunk& pf,
                                    const VisionTail& previous);

private:
    void validate(const Chunk& pf) const {
        using namespace vision_dims;
        const auto end        = std::int64_t(pf.start_pos) + std::int64_t(pf.tokens.size());
        std::int64_t last_end = 0;
        std::int64_t total    = 0;
        for (const auto& im : images) {
            const auto patches = std::int64_t(im.grid_h) * im.grid_w;
            const auto span    = pixtral_placeholder_span(im.grid_h, im.grid_w);
            const auto hi      = std::int64_t(im.token_offset) + span;
            if (im.grid_h <= 0 || im.grid_w <= 0 || im.grid_h % kVisionSpatialMerge ||
                im.grid_w % kVisionSpatialMerge || patches > kVisionMaxPatches - total ||
                patches != std::int64_t(im.token_count) * kVisionMergeUnit ||
                im.token_offset < last_end || im.token_offset >= end || hi <= pf.start_pos ||
                hi > std::numeric_limits<std::int32_t>::max()) {
                throw std::runtime_error("invalid vision patch dimensions or span");
            }
            total += patches;
            last_end = hi;
        }
    }
};

struct VisionProgress {
    std::uint64_t request = 0;
    VisionImageKey current;
    int cursor = 0;

    using Chunk = VisionChunkSideband::Chunk;

    [[nodiscard]] std::uint64_t owner(const VisionTail& tail) const {
        if (cursor && tail.request && tail.request != request) {
            throw std::logic_error("inconsistent vision owners");
        }
        return cursor ? request : tail.request;
    }

    [[nodiscard]] model::VisionSlice next(const Chunk& pf, const VisionChunkSideband& sb) const {
        using namespace vision_dims;
        if (sb.fresh().empty()) return {};
        const auto& image     = sb.fresh().front();
        const auto patches    = std::int64_t(image.token_count) * kVisionMergeUnit;
        const auto work       = patches * (patches + 2 * kVisionHidden + kVisionInter);
        constexpr auto budget = std::int64_t{1} << 30;
        const int parts       = static_cast<int>((work + budget - 1) / budget);
        const int count       = std::max(1, static_cast<int>(budget / work));
        const int start = request == pf.request_id && current == VisionImageKey::of(image) ? cursor : 0;
        return {start, std::min(kVisionDepth * parts, start + count), parts};
    }

    [[nodiscard]] bool needs_slice(const Chunk& pf, const VisionChunkSideband& sb) const {
        return sb.fresh().size() > 1 || !next(pf, sb).final();
    }

    void advance(const Chunk& pf, const VisionChunkSideband& sb, model::VisionSlice slice) {
        if (slice.final()) {
            *this = {};
            return;
        }
        request = pf.request_id;
        current = VisionImageKey::of(sb.fresh().front());
        cursor  = slice.end;
    }
};

inline VisionChunkSideband VisionChunkSideband::build(const text::PreparedText& prompt,
                                                      const Chunk& pf, const VisionTail& previous) {
    const auto start_pos = pf.start_pos;
    const auto T         = static_cast<std::uint32_t>(pf.tokens.size());
    VisionChunkSideband sb;

    const auto sources = prompt.image_sources();
    for (const auto& pi : sources) {
        const auto span = pixtral_placeholder_span(pi.image.grid_h, pi.image.grid_w);
        if (std::int64_t(pi.token_offset) + span <= start_pos ||
            pi.token_offset >= std::int64_t(start_pos) + T) {
            continue;
        }
        const auto& im      = pi.image;
        const auto elements = std::size_t(pi.token_count) * vision_dims::kVisionMergeUnit *
                              vision_dims::kVisionPatchDim;
        const bool replay   = im.patches_bf16.empty();
        if (pi.token_count <= 0 ||
            (replay ? im.resized_rgb.size() != elements : im.patches_bf16.size() != elements)) {
            throw std::runtime_error("wrong number of image patches");
        }
        sb.images.push_back({im.grid_h, im.grid_w, replay ? nullptr : im.patches_bf16.data(),
                             pi.token_offset, pi.token_count});
    }
    sb.validate(pf);
    sb.reused = previous.reused(pf, sb.images);
    if (!sb.fresh().empty() && !sb.fresh().front().patches) {
        const auto offset = sb.fresh().front().token_offset;
        sb.replay = &std::ranges::find(sources, offset, &text::PreparedImage::token_offset)->image;
    }
    return sb;
}

inline std::vector<std::uint8_t> VisionChunkSideband::serialize() const {
    std::vector<std::uint8_t> buf;
    buf.reserve((2 + 4 * images.size()) * sizeof(std::int32_t));
    auto append = [&](const void* src, std::size_t n) {
        const auto* p = static_cast<const std::uint8_t*>(src);
        buf.insert(buf.end(), p, p + n);
    };
    auto word = [&](std::int32_t v) { append(&v, sizeof(v)); };
    word(static_cast<std::int32_t>(images.size()));
    word(static_cast<std::int32_t>(reused));
    for (const auto& img : images) {
        word(img.grid_h);
        word(img.grid_w);
        word(img.token_offset);
        word(img.token_count);
    }
    return buf;
}

inline VisionChunkSideband VisionChunkSideband::read(std::span<const std::uint8_t> bytes,
                                                     const Chunk& pf, const VisionTail& previous) {
    auto take = [&](void* dst, std::size_t n) {
        if (n > bytes.size()) throw std::runtime_error("truncated vision metadata");
        std::memcpy(dst, bytes.data(), n);
        bytes = bytes.subspan(n);
    };
    auto word = [&] {
        std::int32_t v;
        take(&v, sizeof(v));
        return v;
    };

    VisionChunkSideband sb;
    const auto count = static_cast<std::size_t>(word());
    const auto reuse = word();
    if (count > pf.tokens.size() || bytes.size() != count * 4 * sizeof(std::int32_t)) {
        throw std::runtime_error("invalid vision image count or trailing bytes");
    }
    sb.images.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        sb.images.push_back({word(), word(), nullptr, word(), word()});
    }
    sb.validate(pf);
    sb.reused = previous.reused(pf, sb.images);
    if (reuse != int(sb.reused)) throw std::runtime_error("inconsistent image continuation");
    return sb;
}

}  // namespace chonkengine::engine
