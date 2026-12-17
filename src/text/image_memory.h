#pragma once

#include "kernels/vision/vision_dims.h"

#include <chonkengine/types.h>

#include <atomic>
#include <cassert>
#include <cstddef>
#include <utility>

namespace chonkengine::text {

// Process-wide admission. Count an entire preparation before decoding its first
// image, then charge only the backing storage retained by the prepared prompt.
class ImageMemory {
public:
    // At most 240 MiB of earlier patches + RGB, 32 MiB of encoded data,
    // 512 MiB of decoder scratch and 192 MiB of decoded RGB. The 384 MiB
    // resize intermediate and patch packing run after decoder scratch is freed.
    static constexpr std::size_t kPreparation = 1ULL << 30;
    static constexpr std::size_t kReplay = std::size_t(vision_dims::kVisionMaxPatches) *
                                            vision_dims::kVisionPatchDim * sizeof(uint16_t);
    static constexpr std::size_t kLimit = 4 * kPreparation + kReplay;

    ImageMemory() = default;
    ImageMemory(const ImageMemory&) = delete;
    ImageMemory& operator=(const ImageMemory&) = delete;
    ImageMemory(ImageMemory&& other) noexcept : bytes_(std::exchange(other.bytes_, 0)) {}
    ImageMemory& operator=(ImageMemory&& other) noexcept {
        if (this != &other) {
            shrink(0);
            bytes_ = std::exchange(other.bytes_, 0);
        }
        return *this;
    }
    ~ImageMemory() { shrink(0); }

    void acquire(std::size_t bytes) {
        assert(!bytes_);
        auto current = used_.load(std::memory_order_relaxed);
        do {
            if (bytes > kLimit - current) {
                throw RequestError(RequestErrorKind::Overloaded, "host image memory budget exhausted");
            }
        } while (!used_.compare_exchange_weak(current, current + bytes, std::memory_order_relaxed));
        bytes_ = bytes;
    }

    void shrink(std::size_t bytes) noexcept {
        assert(bytes <= bytes_);
        if (bytes >= bytes_) return;
        used_.fetch_sub(bytes_ - bytes, std::memory_order_relaxed);
        bytes_ = bytes;
    }

private:
    inline static std::atomic<std::size_t> used_{0};
    std::size_t bytes_ = 0;
};

}  // namespace chonkengine::text
