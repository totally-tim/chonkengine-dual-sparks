#pragma once

// CUDA kernels for the Mistral 5 Nano Pixtral 30-layer ViT vision encoder:
//   - hidden = 2048, inter = 6144 (SwiGLU), 16 heads (8/rank at TP=2) x head_dim = 128
//   - RMSNorm(2048, eps=1e-5) everywhere (no biases!)
//   - Complex interleaved 2D RoPE (theta = 10000.0)
//   - Bidirectional FlashAttention (head_dim = 128, scale = 1/sqrt(128))
//   - Channel-major 2x2 patch merger unfold (8192 -> 2048) + GeLU-tanh VL adapter (2048 -> 3072 -> 3072)

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace chonkengine::kernels {

class VisionCublas {
public:
    VisionCublas();
    ~VisionCublas();
    VisionCublas(const VisionCublas&)            = delete;
    VisionCublas& operator=(const VisionCublas&) = delete;

    void gemm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                   std::int32_t m, std::int32_t n, std::int32_t k, void* workspace,
                   std::size_t workspace_bytes, cudaStream_t stream);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

inline constexpr std::size_t kVisionCublasWorkspaceBytes = 32ULL << 20;

// RMSNorm(2048, eps=1e-5) over [rows, 2048] BF16 -> BF16.
void pixtral_rms_norm(const __nv_bfloat16* x, const float* weight, __nv_bfloat16* out,
                      std::int32_t rows, cudaStream_t stream);

// Splits packed qkv [N, 3 * H_local * 128] into head-major Q/K/V [H_local, N, 128]
// and applies exact Pixtral interleaved complex 2D RoPE (theta=10000) to Q and K.
void pixtral_qkv_rope_split(const __nv_bfloat16* qkv, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                            __nv_bfloat16* v_out, std::int32_t grid_h, std::int32_t grid_w,
                            std::int32_t local_heads, cudaStream_t stream);

// Bidirectional BF16 FlashAttention (head_dim = 128, scale = 1/sqrt(128), FP32 online softmax).
// Evaluates queries [first, first + rows) against all N keys/values.
// Q, K, V: [local_heads, N, 128] BF16 -> out: [N, local_heads * 128] BF16 (writes rows [first, first+rows)).
void pixtral_flash_attention_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k,
                                  const __nv_bfloat16* v, __nv_bfloat16* out,
                                  std::int32_t n_patches, std::int32_t local_heads,
                                  std::int32_t first, std::int32_t rows, cudaStream_t stream);

// residual[i] = bf16(float(residual[i]) + float(x[i])).
void pixtral_residual_add(__nv_bfloat16* residual, const __nv_bfloat16* x, std::int64_t count,
                          cudaStream_t stream);

// Fused SwiGLU: input [rows, 2 * inter_local] (gate | up) -> out [rows, inter_local] = silu(gate) * up.
void pixtral_swiglu(const __nv_bfloat16* gate_up, __nv_bfloat16* out, std::int32_t rows,
                    std::int32_t inter_local, cudaStream_t stream);

// Channel-major 2x2 unfold matching Pixtral PatchMerger.permute / _merge_patches_by_index:
//   in  BF16 [grid_h * grid_w, 2048]
//   out BF16 [(grid_h/2) * (grid_w/2), 8192], where channel d's 4 sub-patches sit at [d*4 .. d*4+3].
void pixtral_patch_merge_unfold(const __nv_bfloat16* in, __nv_bfloat16* out,
                                std::int32_t grid_h, std::int32_t grid_w, cudaStream_t stream);

// Tanh-approximated GeLU matching VisionLanguageAdapter (projector_gelu_tanh_approximate = true).
void pixtral_gelu_tanh(__nv_bfloat16* x, std::int64_t count, cudaStream_t stream);

}  // namespace chonkengine::kernels
