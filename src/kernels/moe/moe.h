#pragma once

// GPU-resident OCP MXFP4 Shortcut Latent MoE kernels for Mistral 5 Nano:
//   E = 512 routed experts, top_k = 10, latent_dim = 768, inter_dim = 4096 (TP=1) or 2048 (TP=2).
//   Activation: non-gated Clamped Squared-ReLU: relu(bf16(16 * tanh(x / 16)))^2.
//   Routing: normalized sigmoid with score-space load-balancing bias (routed_scale = 3.16).
//   Weights (loaded verbatim from consolidated safetensors):
//     w1       u8 [512][inter_dim][384]         packed E2M1x2 (low nibble = even col)
//     w1_scale u8 [512][inter_dim][24]          UE8M0 block-32 scales
//     w2       u8 [512][768][inter_dim/2]       packed E2M1x2
//     w2_scale u8 [512][768][inter_dim/32]      UE8M0 block-32 scales

#include "core/model_dims.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace chonkengine::kernels {

struct Mxfp4Experts {
    const std::uint8_t* w1            = nullptr;  // [512][inter_dim][384]
    const std::uint8_t* w1_scale      = nullptr;  // [512][inter_dim][24]
    const std::uint8_t* w2            = nullptr;  // [512][768][inter_dim/2]
    const std::uint8_t* w2_scale      = nullptr;  // [512][768][inter_dim/32]
    std::int32_t inter_dim            = dims::kExpertInter;  // 4096 (TP=1) or 2048 (TP=2)
    // Optional column-major copy of W2 for activation-sparse decode:
    const std::uint8_t* w2_col        = nullptr;  // [512][inter_dim][384] (E2M1x2 along latent d=0..767)
    const std::uint8_t* w2_col_scale     = nullptr;  // [512][inter_dim/32][768] (UE8M0 scales)
    const std::uint8_t* w2_col_s2_base   = nullptr;  // [512][768] bit-exact min_exp (255 = w2_scale fallback)
    const std::uint8_t* w2_col_s2_deltas = nullptr;  // [512][inter_dim/128][768] 4x 2-bit deltas/byte
    const std::uint32_t* w2_live_mask    = nullptr;  // [512][inter_dim/32] (1 bit/col: 0 iff exact-zero W2 col)
    const std::uint64_t* w1_scale_s2     = nullptr;  // optional bit-exact 2-bit relative UE8M0 [512][inter_dim]
    // Optional 128B-aligned 8-row block layouts for V5 fused persistent decode (same size as w1/w2):
    //   w1_blk8: [512][inter_dim/8][24][8][16B]
    //   w2_blk8: [512][96][inter_dim/32][8][16B]
    const std::uint8_t* w1_blk8          = nullptr;
    const std::uint8_t* w2_blk8          = nullptr;
    bool has_sparse_w2() const noexcept {
        return w2_col != nullptr && (w2_col_scale != nullptr || w2_col_s2_base != nullptr);
    }
    bool has_v5_decode() const noexcept {
        return w1_blk8 != nullptr && w1_scale_s2 != nullptr && w2_col != nullptr &&
               w2_col_s2_base != nullptr && w2_col_s2_deltas != nullptr &&
               w2_live_mask != nullptr && (inter_dim & 127) == 0;
    }
    bool has_v5_hot_mma() const noexcept { return has_v5_decode() && w2_blk8 != nullptr; }
};

struct MoeWorkTile {
    std::int32_t e   = 0;
    std::int32_t off = 0;
    std::int32_t cnt = 0;
    std::int32_t ch  = 0;
};

inline constexpr std::int32_t kMoeDecodeMaxTokens = 64;

struct MoeDecodeWorkspace {
    std::int32_t* idx          = nullptr;  // [max_m][10]
    float* wts                 = nullptr;  // [max_m][10]
    __half* act                = nullptr;  // [max_m][10][inter_dim] FP16 in [0, 256] (zero overflow, 10-bit mantissa)
    float* down_tmp            = nullptr;  // [max_m][10][768] (FP32 in L2 -> exact M==1 parity!)
    std::int32_t* unique_e     = nullptr;  // [max_m * 10]
    std::int32_t* group_off    = nullptr;  // [max_m * 10]
    std::int32_t* group_cnt    = nullptr;  // [max_m * 10]
    std::int32_t* group_pairs  = nullptr;  // [max_m * 10]
    std::int32_t* num_unique   = nullptr;  // [1]
    std::uint32_t* act_mask    = nullptr;  // [max_m * 10][inter_dim / 32] (bit j = act!=0 && w2 col live)
    // V5 fused persistent decode buffers (populated automatically by make_moe_decode_workspace):
    std::int64_t* y_lat_i64    = nullptr;  // [max_m][768] associative Q37.26 signed fixed-point accumulator
    MoeWorkTile* simt_queue    = nullptr;  // [min(max_m*10, 512) * (inter_dim/128)]
    MoeWorkTile* hot_queue     = nullptr;  // [max_m * 10 * (inter_dim/128)]
    std::int32_t* simt_count   = nullptr;  // [1]
    std::int32_t* simt_cursor  = nullptr;  // [1]
    std::int32_t* hot_count    = nullptr;  // [1]
    std::int32_t* hot_cursor   = nullptr;  // [1]
    __half* h_lat_fp16         = nullptr;  // [max_m][768] pre-scaled FP16 h_lat staged once/layer
    float* h_lat_scale         = nullptr;  // [max_m] per-token FP16 rescale factor
    float* t1_partial          = nullptr;  // [96][768] L2-resident partial buffer for M==1
    std::uint8_t* t1_chunk_nz  = nullptr;  // [96] nonzero CTA flags for M==1 reduce
    // Legacy secondary stream + events kept for workspace ABI compatibility (V6 is single-stream).
    cudaStream_t hot_stream    = nullptr;
    cudaEvent_t ev_fork        = nullptr;
    cudaEvent_t ev_join        = nullptr;
};

// Bit-exact load-time packing of w1_scale [512][inter_dim][24] into 1 uint64_t/row (MXFP4-S2).
// bits[0..7]=min_exp, bits[8..55]=24x2-bit deltas, bit 56=exact fallback sentinel (span > 3).
void moe_pack_w1_scale_s2(const std::uint8_t* w1_scale, std::int32_t inter_dim,
                          std::uint64_t* w1_scale_s2, cudaStream_t stream);

// Bit-exact load-time transpose of row-major w2 [512][768][inter/2] + w2_scale [512][768][inter/32]
// into column-major w2_col [512][inter][384] + w2_col_scale [512][inter/32][768] + w2_live_mask [512][inter/32].
void moe_pack_w2_col(const std::uint8_t* w2, const std::uint8_t* w2_scale,
                     std::int32_t inter_dim, std::uint8_t* w2_col,
                     std::uint8_t* w2_col_scale, std::uint32_t* w2_live_mask,
                     cudaStream_t stream);

void moe_pack_w2_col_s2(const std::uint8_t* w2_scale, std::int32_t inter_dim,
                        std::uint8_t* w2_col_s2_base, std::uint8_t* w2_col_s2_deltas,
                        cudaStream_t stream);

// Bit-exact load-time 128B-aligned 8-row block packers for V5 fused decode AND moe_prefill:
//   w1 [512][inter_dim][384]   -> w1_blk8 [512][inter_dim/8][24][8][16B]
//   w2 [512][768][inter_dim/2] -> w2_blk8 [512][96][inter_dim/32][8][16B]
// Both packers are 100% IN-PLACE SAFE (`dst == src`, 0 B extra VRAM, 0 B scratch!): call
// `moe_pack_w2_col` FIRST (needs row-major w2), then pack `w1`/`w2` in-place and alias
// `experts.w1_blk8 = experts.w1; experts.w2_blk8 = experts.w2;`.
void moe_pack_w1_blk8(const std::uint8_t* w1, std::int32_t inter_dim,
                      std::uint8_t* w1_blk8, cudaStream_t stream);
void moe_pack_w2_blk8(const std::uint8_t* w2, std::int32_t inter_dim,
                      std::uint8_t* w2_blk8, cudaStream_t stream);

std::size_t moe_decode_workspace_bytes(std::int32_t max_m = kMoeDecodeMaxTokens,
                                       std::int32_t tp_size = 1);
MoeDecodeWorkspace make_moe_decode_workspace(void* base, std::int32_t max_m = kMoeDecodeMaxTokens,
                                             std::int32_t tp_size = 1);

// Sigmoid + score-space bias top-10 + renormalized * 3.16f routing.
// router_logits: FP32 [M][512], router_biases: FP32 [512] -> idx: I32 [M][10], wts: FP32 [M][10].
// When `row_positions != nullptr`, any filler/inactive row with `row_positions[m] < 0` emits
// `idx = -1, wts = 0.0f` so downstream MoE kernels skip all 10 expert weight loads for that row.
void moe_route(const float* router_logits, const float* router_biases, std::int32_t M,
               std::int32_t* idx, float* wts, cudaStream_t stream,
               const std::int32_t* row_positions = nullptr);

// Groups [M * 10] routed pairs by unique expert ID on GPU (1 CTA, CUDA-graph capturable).
void moe_group_decode(const std::int32_t* idx, std::int32_t M, const MoeDecodeWorkspace& ws,
                      cudaStream_t stream);

// Decode/verify Up + ClampedRelu2: h_lat BF16 [M][768] -> act FP16 [M][10][inter_dim].
// When `ws != nullptr && M >= 2`, uses expert-deduplicated multi-token kernel (call moe_group_decode first).
void moe_up_decode(const __nv_bfloat16* h_lat, std::int32_t M, const std::int32_t* idx,
                   const Mxfp4Experts& experts, __half* act, cudaStream_t stream,
                   const MoeDecodeWorkspace* ws = nullptr);

// Decode/verify Down + weighted combine: act FP16 [M][10][inter_dim] -> y_lat BF16 [M][768].
// When `ws != nullptr && M >= 2`, uses expert-deduplicated multi-token kernel (call moe_group_decode first).
void moe_down_combine_decode(const __half* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Mxfp4Experts& experts, __nv_bfloat16* y_lat,
                             cudaStream_t stream, const MoeDecodeWorkspace* ws = nullptr);

// V6 fused persistent MXFP4 MoE decode (1 <= M <= kMoeDecodeMaxTokens, strict 0.0000 KL):
//   - Bit-exact deterministic via L2-hot static FP32 reduce (M==1) and associative 64-bit signed
//     fixed-point Q37.26 (`y_lat_i64`) with deterministic ascending pair grouping (M>=2).
//   - M == 1: 96-CTA (2 CTAs/SM) static K-split=2 3-deep W1 + sparse W2 + 48-CTA float4 L2 reduce
//     (zero prep kernel, zero global atomics, zero PDL spin-wait).
//   - M == 2..4: 96-CTA (2 CTAs/SM) SMEM-resident `h_lat_fp16` cold kernel (`n=1..4`, 6-LDG.128
//     unrolled W1, 1x sparse W2, 2-barrier Warps-6&7 overlapped preload).
//   - M >= 5: single-launch 96-CTA (2 CTAs/SM) 2-loop unified persistent kernel (Hot cnt>=5 exact
//     FP16-MMA W1 + cp.async double-buffered sparse w2_col MMA -> Cold n=1..4 with L2 prefetch;
//     eliminates hot_stream fork-join overhead completely).
// Caller must run `moe_route` first so `ws.idx` and `ws.wts` are populated.
void moe_decode_fused_v5(const __nv_bfloat16* h_lat, std::int32_t M,
                         const Mxfp4Experts& experts, __nv_bfloat16* y_lat,
                         const MoeDecodeWorkspace& ws, cudaStream_t stream);

// RMSNorm(768, eps=1e-5) applied to latent MoE output after TP=2 AllReduce before up_proj.
// When tp_size == 2, computes full 768-dim RMSNorm and stores only this rank's contiguous
// [T][384] slice directly for column-sharded up_proj!
void moe_latent_rms_norm(const __nv_bfloat16* x, const float* norm_w, std::int32_t T,
                         __nv_bfloat16* out, cudaStream_t stream, std::int32_t tp_size = 1,
                         std::int32_t tp_rank = 0);

// -----------------------------------------------------------------------------
// Prefill / batched MoE (any T >= 1): expert-grouped native W4A8 MXFP8 x MXFP4 MMA.
// -----------------------------------------------------------------------------

struct MoePrefillWorkspace {
    std::int32_t* idx            = nullptr;  // [T * 10]
    float* wts                   = nullptr;  // [T * 10]
    std::int32_t* counts         = nullptr;  // [512]
    std::int32_t* offsets        = nullptr;  // [513]
    std::int32_t* cursors        = nullptr;  // [512]
    std::int32_t* batch_base     = nullptr;  // [32] starting tile index per tier/batch
    std::int32_t* batch_tiles    = nullptr;  // [32] number of tiles per tier/batch
    int4* tiles                  = nullptr;  // [max_tiles]: {expert, pair_begin, count, act_begin}
    std::int32_t* pair_token     = nullptr;  // [T * 10] -> original token index
    std::int32_t* token_to_pair  = nullptr;  // [T * 10] -> grouped pair position
    std::uint8_t* x_q            = nullptr;  // [T][768] E4M3FN
    std::uint8_t* x_s            = nullptr;  // [T][24]  UE8M0
    std::uint8_t* act_q          = nullptr;  // L2-hot batched E4M3FN activations
    std::uint8_t* act_s          = nullptr;  // L2-hot batched UE8M0 scales
    __nv_bfloat16* down          = nullptr;  // [T * 10][768] BF16 down output (sequential st.cs)
    std::int32_t* tile_dn_done   = nullptr;  // [max_tiles] Down completion counter for act_q L2 discard
    std::uint32_t* cold_nz_mask  = nullptr;  // [512][128] Cold Up -> SparseDown precomputed NZ bitmask
};

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens, std::int32_t tp_size = 1);
MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens,
                                               std::int32_t tp_size = 1);

// Full routed latent MoE prefill: h_lat BF16 [T][768] -> y_lat BF16 [T][768].
// Zero host syncs; CUDA-graph capturable.
void moe_prefill(const __nv_bfloat16* h_lat, const float* router_logits, const float* router_biases,
                 std::int32_t T, const Mxfp4Experts& experts, __nv_bfloat16* y_lat,
                 const MoePrefillWorkspace& ws, cudaStream_t stream);

// Prefill MoE when ws.idx [T][10] and ws.wts [T][10] are already populated (e.g., TP=2 SP prefill).
void moe_prefill_prerouted(const __nv_bfloat16* h_lat, std::int32_t T,
                           const Mxfp4Experts& experts, __nv_bfloat16* y_lat,
                           const MoePrefillWorkspace& ws, cudaStream_t stream);

}  // namespace chonkengine::kernels
