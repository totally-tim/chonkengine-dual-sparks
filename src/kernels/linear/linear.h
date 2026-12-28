#pragma once

// Dense linear projections for Mistral 5 Nano:
//   - OCP MXFP8 (E4M3FN codes [N][K] + block-32 UE8M0 scales [N][K/32])
//   - BF16 weights [N][K]
// Fused epilogues: StoreBf16, StoreF32, ClampedRelu2 (relu(16 * tanh(x / 16))^2).
// All shapes with K % 32 == 0 are supported directly without a closed shape table.

#include "kernels/head/head_tiles.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace chonkengine::kernels {

struct Mxfp8Weight {
    const std::uint8_t* codes         = nullptr;  // E4M3FN [n][k], 16-byte aligned
    const std::uint8_t* scales        = nullptr;  // UE8M0  [n][k/32], 4-byte aligned
    std::int32_t n                    = 0;
    std::int32_t k                    = 0;
    const std::uint8_t* scales_kpanel = nullptr;  // optional coalesced UE8M0 [k/64][align8(n)][2]
};

struct Bf16Weight {
    const __nv_bfloat16* data       = nullptr;  // BF16 [n][k], 16-byte aligned
    std::int32_t n                  = 0;
    std::int32_t k                  = 0;
    const std::uint8_t* lbf12_sm    = nullptr;  // optional bit-exact LBF12 (sign<<7|mant7) [n][k]
    const std::uint8_t* lbf12_ec    = nullptr;  // optional bit-exact LBF12 4-bit exp delta [n][k/2]
    const std::uint8_t* lbf12_ebase = nullptr;  // optional bit-exact LBF12 blk-32 exp [n][k/32]
    const std::int8_t* q8_codes     = nullptr;  // optional block-32 symmetric INT8 [-127..127] [n][k]
    const std::uint8_t* q8_scales   = nullptr;  // optional block-32 FP8 E4M3FN scales [n][k/32]
    const float* q8_row_scales      = nullptr;  // optional FP32 per-row global scale [n]
    [[nodiscard]] bool has_lbf12() const noexcept { return lbf12_sm != nullptr; }
    [[nodiscard]] bool has_q8() const noexcept {
        return q8_codes != nullptr && q8_scales != nullptr && q8_row_scales != nullptr;
    }
};

enum class LinearEpilogue : std::uint8_t {
    StoreBf16,
    StoreF32,
    ClampedRelu2,
    AddBf16,
};

const char* linear_epilogue_name(LinearEpilogue epilogue);

struct LinearEpilogueParams {
    LinearEpilogue kind          = LinearEpilogue::StoreBf16;
    void* out                    = nullptr;  // StoreBf16 / AddBf16 / ClampedRelu2: __nv_bfloat16*; StoreF32: float*
    float clamp_scale            = 16.0f;    // ClampedRelu2 tanh clamp scale
    const HeadTiles* head_tiles  = nullptr;  // Optional TP=2 sampler mask for StoreF32
    std::uint8_t* out_mx_codes   = nullptr;  // Optional fused ClampedRelu2 -> MXFP8 E4M3FN codes [T][N]
    std::uint8_t* out_mx_scales  = nullptr;  // Optional fused ClampedRelu2 -> MXFP8 UE8M0 scales [T][N/32]
};

inline LinearEpilogueParams linear_store_bf16(__nv_bfloat16* out) {
    return {LinearEpilogue::StoreBf16, out};
}
inline LinearEpilogueParams linear_add_bf16(__nv_bfloat16* out) {
    return {LinearEpilogue::AddBf16, out};
}
inline LinearEpilogueParams linear_store_f32(float* out, const HeadTiles* tiles = nullptr) {
    return {LinearEpilogue::StoreF32, out, 16.0f, tiles};
}
inline LinearEpilogueParams linear_clamped_relu2(__nv_bfloat16* out, float clamp_scale = 16.0f) {
    return {LinearEpilogue::ClampedRelu2, out, clamp_scale};
}
inline LinearEpilogueParams linear_clamped_relu2_mxfp8(std::uint8_t* mx_codes,
                                                       std::uint8_t* mx_scales,
                                                       float clamp_scale = 16.0f,
                                                       __nv_bfloat16* bf16_out = nullptr) {
    return {LinearEpilogue::ClampedRelu2, bf16_out, clamp_scale, nullptr, mx_codes, mx_scales};
}

// -----------------------------------------------------------------------------
// OCP MXFP8 linear projections.
// -----------------------------------------------------------------------------

enum class Mxfp8LinearPath : std::uint8_t {
    Auto,            // GEMV A16 for T <= 16, native MXFP8xMXFP8 MMA for T > 16
    A16,             // force A16 dequant path
    A8,              // force MXFP8 activation quantization + native MMA
    A8Prequantized,  // use pre-quantized codes/scales already sitting at workspace base
};

std::size_t linear_mxfp8_workspace_bytes(std::int32_t k, std::int32_t max_tokens);

void quantize_activations_mxfp8(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t k,
                                std::uint8_t* codes_out, std::uint8_t* scales_out,
                                cudaStream_t stream);

void linear_mxfp8(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp8Weight& weight,
                  const LinearEpilogueParams& epilogue, void* workspace,
                  std::size_t workspace_bytes, cudaStream_t stream,
                  Mxfp8LinearPath path = Mxfp8LinearPath::Auto);

// -----------------------------------------------------------------------------
// BF16 linear projections (GEMV for T <= 16, cuBLASLt for T > 16).
// -----------------------------------------------------------------------------

class CublasLtContext {
public:
    CublasLtContext();
    ~CublasLtContext();
    CublasLtContext(const CublasLtContext&)            = delete;
    CublasLtContext& operator=(const CublasLtContext&) = delete;

    struct Impl;
    Impl* impl() const { return impl_; }

private:
    Impl* impl_;
};

inline constexpr std::int32_t kLinearBf16GemvMaxTokens = 32;

std::size_t linear_bf16_workspace_bytes(std::int32_t n, std::int32_t k, LinearEpilogue epilogue,
                                        std::int32_t max_tokens);

void linear_bf16(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& weight,
                 const LinearEpilogueParams& epilogue, CublasLtContext* cublas, void* workspace,
                 std::size_t workspace_bytes, cudaStream_t stream);

// Shared input [T,3072] -> router [T,512] and h_lat [T,768] in one GEMV/MMA for T <= 32
// (LBF12-backed when both weights carry LBF12). Other shapes fall back to two linear_bf16 calls.
void linear_bf16_gate_down(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& gate,
                           const Bf16Weight& down_proj, float* router, __nv_bfloat16* h_lat,
                           CublasLtContext* cublas, void* workspace, std::size_t workspace_bytes,
                           cudaStream_t stream);

// Fused GDP decay/beta projection + gating: x[T, K] @ w_decay_beta[4*H, K]^T ->
//   g_out[T, H]      = -exp(A_log[h]) * softplus(decay[t, h] + dt_bias[h])
//   beta_out[T, 3*H] = sigmoid(beta_raw[t, 3*h + u])
// Single LBF12/BF16 GEMV/MMA launch with zero workspace for T <= 32; cuBLASLt + gating for T > 32.
void linear_bf16_gdp_decay_beta_gating(const __nv_bfloat16* x, std::int32_t tokens,
                                       const Bf16Weight& w_decay_beta,
                                       const float* A_log, const float* dt_bias,
                                       float* g_out, float* beta_out,
                                       CublasLtContext* cublas, void* workspace,
                                       std::size_t workspace_bytes, cudaStream_t stream);

// Fused out = x_mxfp8 @ w_mxfp8^T + x_bf16 @ w_bf16^T (e.g. shared_w2 + routed up_proj).
// Single GEMV launch (zero intermediate out roundtrip) for T <= 8; falls back to
// linear_mxfp8(StoreBf16) + linear_bf16(AddBf16) otherwise.
void linear_mxfp8_plus_bf16(const __nv_bfloat16* x_mxfp8, const Mxfp8Weight& w_mxfp8,
                            const __nv_bfloat16* x_bf16, const Bf16Weight& w_bf16,
                            std::int32_t tokens, __nv_bfloat16* out,
                            CublasLtContext* cublas, void* workspace,
                            std::size_t workspace_bytes, cudaStream_t stream,
                            Mxfp8LinearPath path = Mxfp8LinearPath::Auto);

// -----------------------------------------------------------------------------
// Startup GPU weight quantizers (exact Mistral 5 OCP MXFP8).
// -----------------------------------------------------------------------------

// Quantize BF16 weight [n][k] using checkpoint FP32 power-of-two qscale_weight [n][k/32]
// into OCP MXFP8 codes [n][k] (E4M3FN) + UE8M0 scales [n][k/32].
void quantize_bf16_with_qscale_to_mxfp8(const __nv_bfloat16* src, const float* qscale_f32,
                                        std::int32_t n, std::int32_t k, std::uint8_t* codes_out,
                                        std::uint8_t* scales_out, cudaStream_t stream);

void linear_mxfp8_prequantized(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                               std::int32_t tokens, const Mxfp8Weight& weight,
                               const LinearEpilogueParams& epilogue, cudaStream_t stream);

// Quantize unscaled BF16 weight [n][k] into OCP MXFP8 (block-32 UE8M0) on GPU (for --fp8-gdp / --fp8-lm-head).
void quantize_bf16_to_mxfp8_auto(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                                 std::uint8_t* codes_out, std::uint8_t* scales_out,
                                 cudaStream_t stream);

// Quantize unscaled BF16 weight [n][k] into block-32 symmetric INT8 + FP8 E4M3FN scales + FP32 row_scales (8.25 bpw).
void quantize_bf16_to_q8(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                         std::int8_t* codes_out, std::uint8_t* scales_out,
                         float* row_scales_out, cudaStream_t stream);

// Byte size and load-time permutation of MXFP8 weight scales [n][k/32] -> [k/64][align8(n)][2]
// so prefill MXFP8 GEMMs stream B scales with 100% coalesced 16B cp.async bursts (16x fewer sectors).
[[nodiscard]] std::size_t mxfp8_scales_kpanel_bytes(std::int32_t n, std::int32_t k) noexcept;
void pack_mxfp8_scales_kpanel(const std::uint8_t* scales_rowmajor, std::int32_t n, std::int32_t k,
                              std::uint8_t* scales_kpanel_out, cudaStream_t stream);


struct Nvfp4Weight {
    const std::uint8_t* codes   = nullptr;  // [n][k/2] packed E2M1x2 (low nibble = even col)
    const std::uint8_t* scales  = nullptr;  // [n][k/16] FP8 E4M3FN block-16 scales
    const float* row_scales     = nullptr;  // [n] FP32 per-row global scale
    std::int32_t n              = 0;
    std::int32_t k              = 0;
    std::uint8_t hadamard_block = 0;        // 0 = none, 32/64/128 = block-diagonal D*H_b rotation
};

void linear_nvfp4(const __nv_bfloat16* x, std::int32_t tokens, const Nvfp4Weight& weight,
                  const LinearEpilogueParams& epilogue, cudaStream_t stream);

void quantize_bf16_to_nvfp4_auto(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                                 std::uint8_t* codes_out, std::uint8_t* scales_out,
                                 float* row_scales_out, cudaStream_t stream,
                                 bool use_four_over_six = false, std::uint8_t hadamard_block = 0);

// Block-32 symmetric INT6, 6.25 bits per weight: w = (code - 32) * scale * row_scale.
struct Q6Weight {
    const std::uint8_t* lo4    = nullptr;  // [n][k/2] low 4 bits of the code (low nibble = even col)
    const std::uint8_t* hi2    = nullptr;  // [n][k/4] high 2 bits of the code
    const std::uint8_t* scales = nullptr;  // [n][k/32] FP8 E4M3FN block-32 scales
    const float* row_scales    = nullptr;  // [n] FP32 per-row global scale
    std::int32_t n             = 0;
    std::int32_t k             = 0;
};

void linear_q6(const __nv_bfloat16* x, std::int32_t tokens, const Q6Weight& weight,
               const LinearEpilogueParams& epilogue, cudaStream_t stream);

void quantize_bf16_to_q6(const __nv_bfloat16* src, const Q6Weight& dst, cudaStream_t stream);

// Block-32 symmetric INT5, 5.25 bits per weight: w = (code - 16) * scale * row_scale.
struct Q5Weight {
    const std::uint8_t* lo4    = nullptr;  // [n][k/2] low 4 bits of the code (low nibble = even col)
    const std::uint8_t* hi1    = nullptr;  // [n][k/8] high 1 bit of the code (bit i = col i)
    const std::uint8_t* scales = nullptr;  // [n][k/32] FP8 E4M3FN block-32 scales
    const float* row_scales    = nullptr;  // [n] FP32 per-row global scale
    std::int32_t n             = 0;
    std::int32_t k             = 0;
};

void linear_q5(const __nv_bfloat16* x, std::int32_t tokens, const Q5Weight& weight,
               const LinearEpilogueParams& epilogue, cudaStream_t stream);

void quantize_bf16_to_q5(const __nv_bfloat16* src, const Q5Weight& dst, cudaStream_t stream);

// OCP MXFP6 E2M3 (6.25 bpw, block-32 UE8M0 with 2-candidate MSE scale search {E_ceil, E_ceil-1}).
// Planar 16-element half-block layout (zero padding for any K % 32 == 0):
//   lo4:    [n][k/2]  u32 pairs {loA, loB}: byte j = lo(j) | (lo(j+4) << 4)
//   hi2:    [n][k/4]  u32: byte j = (hi(j+8)<<0) | (hi(j+12)<<2) | (hi(j)<<4) | (hi(j+4)<<6)
//   scales: [n][k/32] UE8M0 block-32 scales
struct E2m3Weight {
    const std::uint8_t* lo4    = nullptr;
    const std::uint8_t* hi2    = nullptr;
    const std::uint8_t* scales = nullptr;
    std::int32_t n             = 0;
    std::int32_t k             = 0;
    [[nodiscard]] bool valid() const noexcept {
        return lo4 != nullptr && hi2 != nullptr && scales != nullptr;
    }
};

void quantize_bf16_to_e2m3(const __nv_bfloat16* src, const E2m3Weight& dst, cudaStream_t stream);

void linear_e2m3(const __nv_bfloat16* x, std::int32_t tokens, const E2m3Weight& weight,
                 const LinearEpilogueParams& epilogue, void* workspace,
                 std::size_t workspace_bytes, cudaStream_t stream);

void linear_e2m3_plus_bf16(const __nv_bfloat16* x_e2m3, const E2m3Weight& w_e2m3,
                           const __nv_bfloat16* x_bf16, const Bf16Weight& w_bf16,
                           std::int32_t tokens, __nv_bfloat16* out, CublasLtContext* cublas,
                           void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

bool can_dispatch_e2m3_prequantized(std::int32_t tokens, const E2m3Weight& weight,
                                    const LinearEpilogueParams& epilogue) noexcept;

void linear_e2m3_prequantized(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                              std::int32_t tokens, const E2m3Weight& weight,
                              const LinearEpilogueParams& epilogue, cudaStream_t stream);

bool can_dispatch_e2m3_plus_bf16_prequantized(std::int32_t tokens, const E2m3Weight& w_e2m3,
                                              const Bf16Weight& w_bf16) noexcept;

void linear_e2m3_plus_bf16_prequantized(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                                        const E2m3Weight& w_e2m3, const __nv_bfloat16* x_bf16,
                                        const Bf16Weight& w_bf16, std::int32_t tokens,
                                        __nv_bfloat16* out, cudaStream_t stream);

// Zero-extra-VRAM split-plane block-32 Q6 (6.25 bits/wt, signed E4M3 block-32 scales).
// Uses additive separable 64-level encoding [-28..+35] (sign-flipped via E4M3 bit 7 when the
// block's dominant extreme is negative):
//   coarse(h3) = 8*h3 - 24.5,  res(l3) = l3 - 3.5,  exact(h3, l3) = coarse(h3) + res(l3) = 8*h3 + l3 - 28.
// Stage 1 scores all rows from `hi3` + `scales` (3.25 bits/wt); Stage 2 adds ONLY the `lo3` + `scales`
// residual onto surviving candidates for exact 6-bit reconstruction.
struct Q6SplitWeight {
    const std::uint8_t* hi3_lo2 = nullptr;  // [n][k/4] bits [1:0] of hi3 (2 bits/wt, 8B/blk32)
    const std::uint8_t* hi3_b2  = nullptr;  // [n][k/8] bit  [2]   of hi3 (1 bit/wt,  4B/blk32)
    const std::uint8_t* lo3_lo2 = nullptr;  // [n][k/4] bits [1:0] of lo3 (2 bits/wt, 8B/blk32)
    const std::uint8_t* lo3_b2  = nullptr;  // [n][k/8] bit  [2]   of lo3 (1 bit/wt,  4B/blk32)
    const std::uint8_t* scales  = nullptr;  // [n][k/32] signed FP8 E4M3FN block-32 scales
    const float* row_scales     = nullptr;  // [n] FP32 per-row global scale
    std::int32_t n              = 0;
    std::int32_t k              = 0;
    [[nodiscard]] bool valid() const noexcept { return hi3_lo2 != nullptr; }
};

// 32x oversampling for K=128 target sampler cap (>5 sigma even on flat IID Gaussian logits);
// lo3-only Stage 2 reads 3.25 bits/wt (-48% vs full Q6Split), keeping Stage 2 DRAM <= old k_cand=2048.
inline constexpr std::int32_t kQ6ScreenDefaultCand = 4096;
inline constexpr std::int32_t kQ6ScreenMaxTokens   = 32;

void quantize_bf16_to_q6_split(const __nv_bfloat16* src, const Q6SplitWeight& dst,
                               cudaStream_t stream);

void linear_q6_split(const __nv_bfloat16* x, std::int32_t tokens, const Q6SplitWeight& weight,
                     const LinearEpilogueParams& epilogue, cudaStream_t stream);

std::size_t linear_q6_split_screened_workspace_bytes(std::int32_t n, std::int32_t max_tokens);

// 2-stage coarse-to-fine screened Q6Split lm_head (StoreF32, 1 <= tokens <= 32).
// Stage 1 scores unconstrained rows from the 3-bit coarse plane; radix-select keeps top `k_cand`
// rows per token deterministically, preserves coarse logits on selected (row, token) pairs, and
// prunes unselected pairs to -1e30f; Stage 2 adds ONLY the `lo3` residual for active tokens.
// `exact_row_mask_dev`: optional device uint32_t mask (bit t == 1 => token t runs exact full Q6Split
// while remaining tokens stay screened). `force_exact_dev != 0` forces all tokens exact.
void linear_q6_split_screened(const __nv_bfloat16* x, std::int32_t tokens,
                              const Q6SplitWeight& weight, float* logits,
                              const HeadTiles* tiles, void* workspace,
                              std::size_t workspace_bytes, cudaStream_t stream,
                              std::int32_t k_cand = kQ6ScreenDefaultCand,
                              const std::int32_t* force_exact_dev = nullptr,
                              const std::uint32_t* exact_row_mask_dev = nullptr);

// Bit-exact (0-ULP, memcmp == 0) LBF12 packer for BF16 weights [n][k] (k % 32 == 0).
// Cuts BF16 DRAM reads by 23.4% (16 -> 12.25 bits/wt) on >99.5% of blocks with exact raw fallback.
void pack_bf16_to_lbf12(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                        std::uint8_t* sm_out, std::uint8_t* ec_out, std::uint8_t* ebase_out,
                        cudaStream_t stream);

}  // namespace chonkengine::kernels
