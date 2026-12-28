#pragma once

// Built-in 3-token MTP glue kernels for Mistral 5 Nano (dim = 3072, norm_eps = 1e-5):
//   - mtp_norm_concat: RMSNorm(embed) + RMSNorm(hidden) -> [T][6144] (TP=1) or rank slice [T][3072] (TP=2)
//   - mtp_rms_norm:    RMSNorm(3072, 1e-5)
//   - mtp_add_rms_norm: residual += update (+ optional extra_update); out = RMSNorm(residual)

#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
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

// Fused embedding gather + mtp_prepare_input in 1 launch (zero ws.mtp_emb intermediate!):
//   - TP=2 rank 0: gathers emb_table[tokens[t]] and RMSNorms into out[t][0..3071].
//   - TP=2 rank 1: SKIPS emb_table gather completely and RMSNorms hidden[t] into out[t][0..3071].
//   - TP=1:        gathers + RMSNorms emb_table[tokens[t]] into out[t][0..3071] and RMSNorms
//                  hidden[t] into out[t][3072..6143].
void mtp_embed_gather_prepare_input(const __nv_bfloat16* emb_table, const std::int32_t* tokens,
                                    const __nv_bfloat16* hidden, const float* norm_e,
                                    const float* norm_h, std::int32_t T, std::int32_t tp_size,
                                    std::int32_t tp_rank, __nv_bfloat16* out, cudaStream_t stream);

// Free L2 reuse NVFP4 GEMV/MMA for hot reused MTP weights (<= 18.1 MB total across d=0..2):
// uses plain ld.global.nc.L2::256B (no L1::no_allocate, no L2::cache_hint) so weights stay
// resident in GB10's 24 MiB L2 while cold lm_head/experts/LBF12 stream with L1::no_allocate!
// Supports T in [1, 16] (SIMT GEMV for T <= 8, BF16 Tensor Core MMA for 9 <= T <= 16),
// epilogue StoreBf16 or ClampedRelu2.
void mtp_nvfp4_cached_gemv(const __nv_bfloat16* x, std::int32_t tokens, const Nvfp4Weight& weight,
                           const LinearEpilogueParams& epilogue, cudaStream_t stream);

// Fused MTP shared_w2 (NVFP4, L2-cached) + routed up_proj (LBF12/BF16, L1::no_allocate streaming,
// 100% lane util on K=384, full ebase==255 BF16 fallback) in 1 launch (zero RMW). T in [1, 8].
void mtp_nvfp4_plus_bf16_gemv(const __nv_bfloat16* x_fp4, const Nvfp4Weight& w_fp4,
                              const __nv_bfloat16* x_bf16, const Bf16Weight& w_bf16,
                              std::int32_t tokens, __nv_bfloat16* out, cudaStream_t stream);

// Workspace bytes required by mtp_lm_head_nvfp4_local_topk32 (96 CTAs x 32 u64 keys per row).
[[nodiscard]] std::size_t mtp_lm_head_topk32_workspace_bytes(std::int32_t tokens = 1) noexcept;

// Fused NVFP4 MTP lm_head + exact Top-32 LocalTopKEntry extraction for T in [1, 16]:
//   - T == 1: 96-CTA x 8-warp contiguous-row strided streaming L1::no_allocate + 1-CTA merge.
//   - 2 <= T <= 16: 96-CTA x 8-warp BF16 Tensor Core MMA streaming codes with L1::no_allocate +
//     per-CTA SMEM top-32 + T-CTA bitonic merge into out_topk32[t * 32 .. t * 32 + 31].
// Eliminates ws.logits write/read and head_verify_topk launch while preserving hot MTP layer
// weights in GB10's 24 MiB L2. Caller should use when penalties, masks, and target_filter are off.
void mtp_lm_head_nvfp4_local_topk32(const __nv_bfloat16* x, const Nvfp4Weight& lm_head,
                                    std::int32_t vocab_offset, const std::int32_t* id_map,
                                    LocalTopKEntry* out_topk32, void* workspace,
                                    std::size_t workspace_bytes, cudaStream_t stream,
                                    std::int32_t tokens = 1);

// Fused 3x RMSNorm(3072, eps=1e-5) + concat -> [T][9216] BF16 for EAGLE-3 trunk feature fusion:
//   out_cat[t][0..3071]    = bf16(rmsnorm(tap0[t]) * norm0)
//   out_cat[t][3072..6143] = bf16(rmsnorm(tap1[t]) * norm1)
//   out_cat[t][6144..9215] = bf16(rmsnorm(tap2[t]) * norm2)
void mtp_eagle3_concat_rms_norm(const __nv_bfloat16* tap0, const __nv_bfloat16* tap1,
                                const __nv_bfloat16* tap2, const float* norm0, const float* norm1,
                                const float* norm2, std::int32_t T, __nv_bfloat16* out_cat,
                                cudaStream_t stream);

// Elementwise BF16 add: out[i] = bf16(fp32(a[i]) + fp32(b[i])) for i in [0, elems).
// Supports aliasing (out == a or out == b); elems must be a multiple of 8.
void mtp_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out,
                  std::int64_t elems, cudaStream_t stream);

}  // namespace chonkengine::kernels
