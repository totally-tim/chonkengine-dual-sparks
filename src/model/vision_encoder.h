#pragma once

// Native CUDA Pixtral 30-layer ViT vision encoder for Mistral 5 Nano:
//   - TP=2 sharded attention (8 heads/rank) and SwiGLU FFN (3072 inter/rank) (~1.67 GB/rank!)
//   - Encodes [grid_h * grid_w, 588] BF16 patches -> [(grid_h/2)*(grid_w/2), 3072] BF16 embeddings
//   - Supports sliced execution for interleaved text/image serving.

#include "core/arena.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "kernels/vision/vision.h"
#include "kernels/vision/vision_dims.h"
#include "model/vision_input.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace chonkengine::comm {
struct DeviceCommHandle;
class RdmaTransport;
}

namespace chonkengine::model {

struct PixtralBlockWeights {
    const float* attn_norm_w        = nullptr;  // [2048] FP32
    const __nv_bfloat16* qkv_w      = nullptr;  // [3 * 2048 / tp, 2048]
    const __nv_bfloat16* wo_w       = nullptr;  // [2048, 2048 / tp]
    const float* ffn_norm_w         = nullptr;  // [2048] FP32
    const __nv_bfloat16* gate_up_w  = nullptr;  // [2 * 6144 / tp, 2048] = w1 | w3
    const __nv_bfloat16* down_w     = nullptr;  // [2048, 6144 / tp]     = w2
};

class VisionEncoder {
public:
    static std::unique_ptr<VisionEncoder> try_load(const SafetensorsModel& sf, cudaStream_t stream,
                                                   int tp_size = 1, int tp_rank = 0);

    VisionEncoder(const VisionEncoder&)            = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Encodes rank 0's host BF16 patches [grid_h * grid_w, 588] into device BF16
    // embeddings [(grid_h/2)*(grid_w/2), 3072] at `out_dev`.
    void encode_image(const uint16_t* patches_bf16_host, int32_t grid_h, int32_t grid_w,
                      __nv_bfloat16* out_dev, cudaStream_t stream,
                      const comm::DeviceCommHandle& handle, VisionSlice slice = {},
                      comm::RdmaTransport* comm = nullptr);

    // Bind the shared TP=2 transport so vision and trunk collectives share one 128/129
    // large-slot toggle (eliminating back-to-back slot reuse across interleaved calls).
    void set_comm(comm::RdmaTransport* comm) noexcept { comm_ = comm; }

    void discard_image() { scratch_buf_ = DeviceBuffer{}; }

    [[nodiscard]] std::size_t vram_bytes() const noexcept { return weights_buf_.bytes; }
    [[nodiscard]] std::size_t scratch_bytes() const noexcept { return scratch_buf_.bytes; }

private:
    VisionEncoder() = default;

    int tp_size_ = 1;
    int tp_rank_ = 0;
    DeviceBuffer weights_buf_;

    const __nv_bfloat16* patch_conv_w_    = nullptr;  // [2048, 588]
    const float* ln_pre_w_                = nullptr;  // [2048] FP32
    std::array<PixtralBlockWeights, vision_dims::kVisionDepth> blocks_{};
    const float* pre_proj_norm_w_         = nullptr;  // [2048] FP32
    const __nv_bfloat16* patch_merger_w_  = nullptr;  // [2048, 8192]
    const __nv_bfloat16* adapter_w_in_    = nullptr;  // [3072, 2048]
    const __nv_bfloat16* adapter_w_out_   = nullptr;  // [3072, 3072]

    [[nodiscard]] std::uint32_t alloc_large_ar_slot(comm::RdmaTransport* comm) noexcept;

    kernels::VisionCublas cublas_;
    DeviceBuffer cublas_ws_;
    DeviceBuffer scratch_buf_;
    comm::RdmaTransport* comm_     = nullptr;
    std::uint32_t large_ar_toggle_ = 0;
};

}  // namespace chonkengine::model
