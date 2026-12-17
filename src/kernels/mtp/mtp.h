#pragma once

// Built-in 3-token MTP glue kernels for Mistral 5 Nano (dim = 3072, norm_eps = 1e-5):
//   - mtp_norm_concat: RMSNorm(embed) + RMSNorm(hidden) -> [T][6144] (TP=1) or rank slice [T][3072] (TP=2)
//   - mtp_rms_norm:    RMSNorm(3072, 1e-5)
//   - mtp_add_rms_norm: residual += update (+ optional extra_update); out = RMSNorm(residual)

#include "core/model_dims.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace chonkengine::kernels {

// Standard RMSNorm(3072, eps=1e-5): out[t] = bf16(rmsnorm(x[t]) * w).
void mtp_rms_norm(const __nv_bfloat16* x, const float* weight, std::int32_t T,
                  __nv_bfloat16* out, cudaStream_t stream);

// Fused residual add + RMSNorm(3072, eps=1e-5):
//   residual[t] = bf16(residual[t] + update[t] + (extra_update ? extra_update[t] : 0))
//   out[t]      = bf16(rmsnorm(residual[t]) * weight)
void mtp_add_rms_norm(__nv_bfloat16* residual, const __nv_bfloat16* update,
                      const __nv_bfloat16* extra_update, const float* weight, std::int32_t T,
                      __nv_bfloat16* out, cudaStream_t stream);

// TP=1: out[t][0..3071] = RMSNorm(embed[t], norm_e), out[t][3072..6143] = RMSNorm(hidden[t], norm_h).
// TP=2: rank 0 writes RMSNorm(embed, norm_e) into out[t][0..3071];
//       rank 1 writes RMSNorm(hidden, norm_h) into out[t][0..3071].
void mtp_prepare_input(const __nv_bfloat16* embed, const __nv_bfloat16* hidden,
                       const float* norm_e, const float* norm_h, std::int32_t T,
                       std::int32_t tp_size, std::int32_t tp_rank, __nv_bfloat16* out,
                       cudaStream_t stream);

}  // namespace chonkengine::kernels
