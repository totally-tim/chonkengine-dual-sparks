#pragma once

// 3-stream Wide Residual superkernels for Mistral 5 Nano (dim = 3072, streams = 3, max_forget = 0.1).
// Fuses write(update [+ extra_update]) + up to 2 read+RMSNorms (+ optional OCP MXFP8 block-32 UE8M0
// activation quantization) into a single bandwidth-optimal CTA-per-token launch.
#include "core/model_dims.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace chonkengine::kernels {

struct WideResWriteParams {
    const __nv_bfloat16* update       = nullptr;  // [T][3072] (null => read-only, no write)
    const __nv_bfloat16* extra_update = nullptr;  // optional [T][3072] summed with update
    const float* write_logit          = nullptr;  // [3] FP32
    const float* retention_logit      = nullptr;  // [3] FP32
    float max_forget                  = dims::kWideResMaxForget;
};

struct WideResReadParams {
    const float* read_logit         = nullptr;  // [3] FP32 (null => inactive read slot)
    const float* norm_weight        = nullptr;  // [3072] FP32 (plain w)
    __nv_bfloat16* out_bf16         = nullptr;  // [T][3072] BF16 (may be null if only q_codes wanted)
    std::uint8_t* out_mx_codes      = nullptr;  // optional [T][3072] E4M3FN
    std::uint8_t* out_mx_scales     = nullptr;  // optional [T][96] UE8M0 (linear [T][K/32])
    float rms_eps                   = dims::kRmsEps;
};

// Fused Wide Residual Write (optional) + Read1 (optional) + Read2 (optional).
// X is BF16 [T][3][3072], updated in place when write.update != nullptr.
// Zero host syncs; CUDA-graph capturable; PDL-capable.
void wide_res_write_read_norm(__nv_bfloat16* X, std::int32_t T, const WideResWriteParams& write,
                              const WideResReadParams& read1, const WideResReadParams& read2,
                              cudaStream_t stream);

// Convenience: write-only (no reads).
inline void wide_res_write(__nv_bfloat16* X, std::int32_t T, const __nv_bfloat16* update,
                           const __nv_bfloat16* extra_update, const float* write_logit,
                           const float* retention_logit, cudaStream_t stream) {
    WideResWriteParams w{update, extra_update, write_logit, retention_logit, dims::kWideResMaxForget};
    wide_res_write_read_norm(X, T, w, {}, {}, stream);
}

// Convenience: read-only (1 or 2 reads, e.g., layer 0 entry or final readout).
inline void wide_res_read_norm(const __nv_bfloat16* X, std::int32_t T,
                               const WideResReadParams& read1, const WideResReadParams& read2,
                               cudaStream_t stream) {
    wide_res_write_read_norm(const_cast<__nv_bfloat16*>(X), T, {}, read1, read2, stream);
}

// Replicate BF16 embeddings [T][3072] -> 3-stream BF16 X[T][3][3072] (and optional BF16 emb copy).
void wide_res_embed_gather(const __nv_bfloat16* table, const std::int32_t* tokens, std::int32_t T,
                           __nv_bfloat16* X, __nv_bfloat16* emb, cudaStream_t stream);

// Scatter vision embeddings BF16 [count][3072] into all 3 streams of X[chunk_tokens][3][3072]
// at chunk-local indices chunk_pos[0..count).
void wide_res_vision_scatter(const __nv_bfloat16* embeds, const std::int32_t* chunk_pos,
                             std::int32_t count, __nv_bfloat16* X, cudaStream_t stream);

}  // namespace chonkengine::kernels
