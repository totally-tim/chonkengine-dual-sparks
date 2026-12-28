#pragma once

// 128B-coalesced Blackwell Tensor Core MMA kernels for T in [9, 32] (batch verify / decode):
//   - linear_mxfp8_coalesced_mma:           MXFP8 x MXFP8 m16n8k32 (BK=128, 8 lanes/row contiguous)
//                                           supporting StoreBf16 and fused ClampedRelu2 -> MXFP8.
//   - linear_mxfp8_plus_bf16_coalesced_mma: Fused shared_w2 (MXFP8 m16n8k32) + up_proj (LBF12/BF16
//                                           m16n8k16, 16 lanes/row contiguous) in a single launch.
//   - linear_bf16_gate_down_coalesced_mma:  Fused LBF12/BF16 router (FP32!) + down_proj (BF16) MMA
//                                           (BK=128, 16 lanes/row contiguous, 0 stack spills).
// All kernels use plain ld.global.nc.L1::no_allocate.L2::256B (zero L2::cache_hint overhead) and
// PDL (griddepcontrol) for CUDA Graph overlap.

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace chonkengine::kernels {

[[nodiscard]] bool can_dispatch_coalesced_mma_mxfp8(std::int32_t tokens, const Mxfp8Weight& w,
                                                    const LinearEpilogueParams& epilogue) noexcept;

void linear_mxfp8_coalesced_mma(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                                std::int32_t tokens, const Mxfp8Weight& weight,
                                const LinearEpilogueParams& epilogue, cudaStream_t stream);

[[nodiscard]] bool can_dispatch_coalesced_w2_plus_up(std::int32_t tokens, const Mxfp8Weight& w_mx,
                                                     const Bf16Weight& w_bf) noexcept;

void linear_mxfp8_plus_bf16_coalesced_mma(const std::uint8_t* a_mx_codes,
                                          const std::uint8_t* a_mx_scales, const Mxfp8Weight& w_mx,
                                          const __nv_bfloat16* x_bf16, const Bf16Weight& w_bf,
                                          std::int32_t tokens, __nv_bfloat16* out,
                                          cudaStream_t stream);

[[nodiscard]] bool can_dispatch_coalesced_gate_down(std::int32_t tokens, const Bf16Weight& gate,
                                                    const Bf16Weight& down_proj,
                                                    bool allow_q8_small_t = false) noexcept;

// Exact linear_bf16_gate_down contract: router is ALWAYS stored in FP32 (`float*`),
// h_lat is stored in BF16 (`__nv_bfloat16*`). Dispatches fused LBF12/BF16 gate + Q8 down_proj
// automatically when down_proj.has_q8() is true.
void linear_bf16_gate_down_coalesced_mma(const __nv_bfloat16* x, std::int32_t tokens,
                                         const Bf16Weight& gate, const Bf16Weight& down_proj,
                                         float* router, __nv_bfloat16* h_lat, cudaStream_t stream,
                                         bool allow_q8_small_t = false);

[[nodiscard]] bool can_dispatch_coalesced_mma_nvfp4(std::int32_t tokens, const Nvfp4Weight& w,
                                                    const LinearEpilogueParams& epilogue) noexcept;

// Zero-workspace 64B/row-coalesced NVFP4 x BF16 Tensor Core MMA for T in [9, 32]
// (StoreBf16 and ClampedRelu2 -> BF16, optional in-register Hadamard D*H_b for b in {32, 64, 128}).
void linear_nvfp4_coalesced_mma(const __nv_bfloat16* x, std::int32_t tokens,
                                const Nvfp4Weight& weight, const LinearEpilogueParams& epilogue,
                                cudaStream_t stream);

}  // namespace chonkengine::kernels
