#pragma once

// V5 128B-aligned superblock layouts and Blackwell sm_121a kernels for:
//   1. Q5Aligned8x16 (`02a_gdp_qkvg`): ONE 0%-extra-VRAM layout ([N/8][K/512][2688 B]) serving
//      BOTH Blood PTX GEMV (T=1..4/8) and BF16->FP32 Tensor Core MMA (T=5..32), eliminating the
//      T>8 MXFP8 fallback cliff on B=4/8.
//   2. Q6Split V3 (`07_lm_head`): ONE 128B-aligned coarse plane (`hi3_sb8x16`: [N/8][K/512][1664 B])
//      serving Stage 1 GEMV (T=1..4) and small-SMEM BF16-MMA (T=5..32), plus 16-split float4
//      hist1/hist2/select_emit and contiguous `lo3_row_std` Stage 2 (T<=4) / baseline 3-stream
//      Stage 2 (T>4).

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace chonkengine::kernels {

// -----------------------------------------------------------------------------
// 1. Unified 128B-aligned Q5Aligned8x16 layout (exact 5.25 bpw, 0% extra VRAM).
//    Tile [n8][k16] = 2688 B = 21 x 128B cache lines (8 rows x 512 cols = 16 k-blocks):
//      [0..2047]    4 x 512B pre-interleaved lo4 (sub=0..3, lane = r8*4 + kb4)
//      [2048..2559] 512B     pre-interleaved hi1 (uint4: .x..w = sub=0..3)
//      [2560..2687] 128B     packed 4x E4M3 scales (uint32_t: byte sub = sub=0..3)
// -----------------------------------------------------------------------------
struct Q5Aligned8x16Weight {
    const std::uint8_t* data = nullptr;  // [n/8][k/512][2688 B]
    const float* row_scales  = nullptr;  // [n] FP32 per-row global scale
    std::int32_t n           = 0;
    std::int32_t k           = 0;

    [[nodiscard]] bool valid() const noexcept {
        return data != nullptr && row_scales != nullptr && n > 0 && k > 0 &&
               (n & 7) == 0 && (k & 511) == 0;
    }
};

inline constexpr std::size_t q5_aligned8x16_bytes(std::int32_t n, std::int32_t k) noexcept {
    return static_cast<std::size_t>(n >> 3) * static_cast<std::size_t>(k >> 9) * 2688u;
}

// Pack 3-stream Q5Weight -> contiguous 128B-aligned Q5Aligned8x16 buffer (implemented in quantize.cu).
void pack_q5_aligned8x16(const Q5Weight& src, std::uint8_t* dst, cudaStream_t stream);

// Unified Q5Aligned8x16 projection (any tokens >= 1, all LinearEpilogue modes):
//   - T=1..3: 100% FP32-exact GEMV fallback on Q5Aligned8x16 (Blood PTX dispatches T=1..4 directly
//             on this exact same buffer when enabled).
//   - T>=4:   BF16->FP32 Tensor Core MMA (`0x4300` magic-bias `sub.rn.bf16x2` + `mma.m16n8k16`,
//             0 spills, 99.98–99.99% BF16 exact vs Q5 GEMV).
void linear_q5_aligned8x16(const __nv_bfloat16* x, std::int32_t tokens,
                           const Q5Aligned8x16Weight& weight,
                           const LinearEpilogueParams& epilogue, cudaStream_t stream);

// -----------------------------------------------------------------------------
// 2. Unified 128B-aligned Q6Split V3 screened lm_head layout.
//    hi3_sb8x16:  [n/8][k/512][1664 B] (13 x 128B, exact 3.25 bpw, 4 LDGs per 8 rows x 512 cols)
//    lo3_row_std: [n][k/1024][416 B]   (optional contiguous FP32 row layout for T<=4 Stage 2)
//    lo3_row_int: [n][k/1024][416 B]   (optional interleaved half2 row layout for T<=4 Stage 2)
// -----------------------------------------------------------------------------
struct Q6SplitPackedV3Weight {
    Q6SplitWeight base{};                       // raw 3-stream Q6SplitWeight (T>4 Stage 2 & exact-row fallback)
    const std::uint8_t* hi3_sb8x16  = nullptr;  // [n/8][k/512][1664 B] unified Stage 1 (T=1..32)
    const std::uint8_t* lo3_row_std = nullptr;  // optional [n][k/1024][416 B] contiguous FP32 Stage 2 (T<=4)
    const std::uint8_t* lo3_row_int = nullptr;  // optional [n][k/1024][416 B] interleaved half2 Stage 2

    [[nodiscard]] bool valid() const noexcept {
        return base.valid() && hi3_sb8x16 != nullptr && base.n > 0 && base.k > 0 &&
               (base.n & 7) == 0 && (base.k & 511) == 0;
    }
};

inline constexpr std::size_t q6_split_hi3_sb8x16_bytes(std::int32_t n, std::int32_t k) noexcept {
    return static_cast<std::size_t>(n >> 3) * static_cast<std::size_t>(k >> 9) * 1664u;
}

inline constexpr std::size_t q6_split_lo3_row_bytes(std::int32_t n, std::int32_t k) noexcept {
    return static_cast<std::size_t>(n) * static_cast<std::size_t>(k >> 10) * 416u;
}

// Pack Q6SplitWeight -> hi3_sb8x16 + optional lo3_row_std / lo3_row_int (implemented in quantize.cu).
// Pass nullptr for lo3_row_std_dst or lo3_row_int_dst to skip packing that optional plane.
void pack_q6_split_sb8x16(const Q6SplitWeight& src, std::uint8_t* hi3_sb8x16_dst,
                          std::uint8_t* lo3_row_std_dst, std::uint8_t* lo3_row_int_dst,
                          cudaStream_t stream);

// Screened Q6Split V3 lm_head (1 <= tokens <= 32, StoreF32, reuses linear_q6_split_screened_workspace_bytes):
//   - Stage 1: unified `hi3_sb8x16` GEMV (T=1..4) or small-SMEM BF16-MMA (T=5..32)
//   - Select:  16-split float4 hist1/hist2 + float4 deterministic select_emit (with exact tie fallback)
//   - Stage 2: contiguous FP32 `lo3_row_std` (T<=4, NO .L2::256B) / 3-stream `lo3` (T>4, NO .L2::256B)
//   - Exact:   full Q6Split exact-row kernel for HeadTiles / force_exact_dev / exact_row_mask_dev
void linear_q6_split_screened_v3(const __nv_bfloat16* x, std::int32_t tokens,
                                 const Q6SplitPackedV3Weight& weight, float* logits,
                                 const HeadTiles* tiles, void* workspace,
                                 std::size_t workspace_bytes, cudaStream_t stream,
                                 std::int32_t k_cand = kQ6ScreenDefaultCand,
                                 const std::int32_t* force_exact_dev = nullptr,
                                 const std::uint32_t* exact_row_mask_dev = nullptr);

}  // namespace chonkengine::kernels
