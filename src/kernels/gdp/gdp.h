#pragma once

// Gated DeltaProduct (GDP) linear-attention superkernels for the 32 M-blocks of Mistral 5 Nano:
//   n_qk_heads = n_v_heads = 24 (TP=1) / 12 (TP=2), qk_head_dim = 128, v_head_dim = 64,
//   num_householder = 3, conv_kernel_size = 4, output_gate = mamba2 (RMSNormGated,
//   group_size = 64, norm_before_gate = false, activation = silu).
//
// Register-resident state design: each head's FP32 state S[64][128] = 8192 floats fits in
// 32 registers/thread across a 256-thread CTA (64 v-rows x 4 k-lanes), giving zero intermediate
// DRAM traffic and 100% bit-exact FP32 recurrence across decode, verify, fold, and prefill!

#include "core/model_dims.h"
#include "kernels/common/spec_tree.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace chonkengine::kernels {

namespace gdp_dims {
inline constexpr std::int32_t kLayers          = dims::kGdpLayers;         // 32
inline constexpr std::int32_t kHeads           = dims::kGdpQkHeads;        // 24
inline constexpr std::int32_t kKeyDimHead      = dims::kGdpQkHeadDim;      // 128
inline constexpr std::int32_t kValDimHead      = dims::kGdpValueHeadDim;   // 64
inline constexpr std::int32_t kHouseholder     = dims::kGdpHouseholder;    // 3
inline constexpr std::int32_t kConvWidth       = dims::kGdpConvWidth;      // 4
inline constexpr std::int32_t kConvHistory     = dims::kGdpConvHistory;    // 3
inline constexpr std::int32_t kMaxRecordWidth  = 16;

inline constexpr std::int32_t heads(std::int32_t tp) { return kHeads / tp; }
inline constexpr std::int32_t q_dim(std::int32_t tp) { return dims::kGdpQDim / tp; }
inline constexpr std::int32_t k_dim(std::int32_t tp) { return dims::kGdpKDim / tp; }
inline constexpr std::int32_t v_dim(std::int32_t tp) { return dims::kGdpVDim / tp; }
inline constexpr std::int32_t conv_channels(std::int32_t tp) { return dims::kGdpConvChannels / tp; }
inline constexpr std::int32_t out_dim(std::int32_t tp) { return dims::kGdpOutDim / tp; }
inline constexpr std::int32_t qkv_gate_ld(std::int32_t tp) { return dims::kGdpQkvGateRows / tp; }
inline constexpr std::int32_t decay_beta_ld(std::int32_t tp) { return dims::kGdpDecayBetaRows / tp; }

inline constexpr std::size_t recurrent_layer_elems(std::int32_t tp) {
    return static_cast<std::size_t>(heads(tp)) * kValDimHead * kKeyDimHead;
}
inline constexpr std::size_t conv_layer_elems(std::int32_t tp) {
    return static_cast<std::size_t>(kConvHistory) * conv_channels(tp);
}
}  // namespace gdp_dims

// -----------------------------------------------------------------------------
// Active State Pool:
//   recurrent FP32 [slots][32][heads][64][128]   (TP=2: 12.0 MiB/slot, TP=1: 24.0 MiB/slot)
//   conv      BF16 [slots][32][3][conv_channels] (TP=2: 1.55 MiB/slot, TP=1:  3.10 MiB/slot)
// -----------------------------------------------------------------------------
struct GdpStatePool {
    float* recurrent    = nullptr;
    __nv_bfloat16* conv = nullptr;
    std::int32_t slots  = 0;
    std::int32_t tp     = 1;
};

std::size_t gdp_state_slot_recurrent_bytes(std::int32_t tp = 1);
std::size_t gdp_state_slot_conv_bytes(std::int32_t tp = 1);
std::size_t gdp_state_pool_bytes(std::int32_t slots, std::int32_t tp = 1);
GdpStatePool gdp_state_pool_bind(void* backing, std::size_t bytes, std::int32_t slots,
                                 std::int32_t tp = 1);
float* gdp_recurrent_state(const GdpStatePool& pool, std::int32_t slot, std::int32_t layer);
__nv_bfloat16* gdp_conv_state(const GdpStatePool& pool, std::int32_t slot, std::int32_t layer);

// -----------------------------------------------------------------------------
// BF16 Radix Checkpoint Pool (TP=2: 6.0 MiB recurrent + 1.55 MiB conv per slot!).
// -----------------------------------------------------------------------------
struct GdpCheckpointPool {
    __nv_bfloat16* recurrent_bf16 = nullptr;
    __nv_bfloat16* conv_bf16      = nullptr;
    std::int32_t num_slots        = 0;
    std::int32_t tp               = 1;
};

std::size_t gdp_checkpoint_pool_bytes(std::int32_t num_slots, std::int32_t tp = 1);
GdpCheckpointPool gdp_checkpoint_pool_bind(void* backing, std::size_t bytes, std::int32_t num_slots,
                                           std::int32_t tp = 1);
__nv_bfloat16* gdp_ckpt_recurrent_state(const GdpCheckpointPool& pool, std::int32_t ckpt_slot,
                                        std::int32_t layer);
__nv_bfloat16* gdp_ckpt_conv_state(const GdpCheckpointPool& pool, std::int32_t ckpt_slot,
                                   std::int32_t layer);

void gdp_checkpoint_save_bf16(const GdpStatePool& active_pool, std::int32_t active_slot,
                              const GdpCheckpointPool& ckpt_pool, std::int32_t ckpt_slot,
                              cudaStream_t stream);
void gdp_checkpoint_restore_bf16(const GdpCheckpointPool& ckpt_pool, std::int32_t ckpt_slot,
                                 const GdpStatePool& active_pool, std::int32_t active_slot,
                                 cudaStream_t stream);

// Device-resident per-step control (CUDA-graph capturable).
struct alignas(16) GdpStepControl {
    std::int32_t source_slot      = 0;
    std::int32_t destination_slot = 0;
    std::int32_t commit           = 0;
    std::int32_t reserved         = 0;
};

// Verify records for speculative rollback across all 32 GDP layers, width <= 16:
//   conv  BF16 [batch][32][16][conv_channels]   raw pre-conv inputs
//   k     BF16 [batch][32][16][heads*3*128]     post-conv+SiLU keys
//   v     BF16 [batch][32][16][heads*3*64]      post-conv+SiLU values
//   gate  FP32 [batch][32][16][heads][4]        {g, beta0, beta1, beta2}
struct GdpRecords {
    __nv_bfloat16* conv    = nullptr;
    __nv_bfloat16* key     = nullptr;
    __nv_bfloat16* value   = nullptr;
    float* gate            = nullptr;
    std::int32_t tp        = 1;
    std::int32_t batch     = 1;
};

std::size_t gdp_records_bytes(std::int32_t tp = 1, std::int32_t batch = 1);
GdpRecords gdp_records_bind(void* backing, std::size_t bytes, std::int32_t tp = 1,
                            std::int32_t batch = 1);

// -----------------------------------------------------------------------------
// Packed multi-sequence descriptor for prefill.
// -----------------------------------------------------------------------------
inline constexpr std::int32_t kGdpMaxPackedSeqs = 32;

struct GdpPackedSeqDesc {
    std::int32_t offset           = 0;
    std::int32_t length           = 0;
    std::int32_t active_slot      = 0;
    std::int32_t cold_start       = 0;
    std::int32_t ckpt_save_offset = 0;   // 0 = disabled; multiple of 16 in (0, length)
    std::int32_t ckpt_save_slot   = -1;  // checkpoint pool slot for mid-pass save
};

// Optional fused Cluster(4) DSMEM gated output norm (+ MXFP8 quant) for GDP prefill,
// eliminating ws.gdp_core and ws.gdp_normed DRAM round-trips + separate out_norm launch.
struct GdpPrefillFusedNorm {
    const float* o_norm_w       = nullptr;  // [H * 64] FP32
    __nv_bfloat16* out_bf16     = nullptr;  // optional [T, H * 64] BF16 (null when MXFP8-only)
    std::uint8_t* out_mx_codes  = nullptr;  // optional [T, H * 64] E4M3FN
    std::uint8_t* out_mx_scales = nullptr;  // optional [T, H * 2] UE8M0
    [[nodiscard]] bool enabled() const noexcept {
        return o_norm_w != nullptr &&
               (out_bf16 != nullptr || (out_mx_codes != nullptr && out_mx_scales != nullptr));
    }
};

// Optional mid-pass bit-identical BF16 checkpoint snapshot saved inside a single prefill pass
// at token offset `save_offset` (multiple of 16, strictly in (0, T)) directly into checkpoint pool.
struct GdpMidPassCheckpoint {
    std::int32_t save_offset     = 0;
    __nv_bfloat16* rec_bf16_out  = nullptr;  // [H][64][128] BF16 for this layer
    __nv_bfloat16* conv_bf16_out = nullptr;  // [3][conv_channels] BF16 for this layer
    [[nodiscard]] bool enabled() const noexcept {
        return save_offset > 0 && (rec_bf16_out != nullptr || conv_bf16_out != nullptr);
    }
};

struct GdpPackedSeqTable {
    GdpPackedSeqDesc seqs[kGdpMaxPackedSeqs];
    std::int32_t num_seqs = 0;
};

// -----------------------------------------------------------------------------
// Kernels: conv1d, gating, recurrence, out_norm, verify record & fold.
// -----------------------------------------------------------------------------

// Gating: decay_beta FP32 [T][4*heads] -> g FP32 [T][heads], beta FP32 [T][3*heads].
void gdp_gating(const float* decay_beta, const float* A_log, const float* dt_bias,
                float* g_out, float* beta_out, std::int32_t T, cudaStream_t stream,
                std::int32_t tp = 1);

// Fused BF16 decay_beta projection + gating for prefill (T > 32, K % 64 == 0):
//   g_out[T, H]      = -exp(A_log[h]) * softplus((x @ w_decay_beta^T)[t, h] + dt_bias[h])
//   beta_out[T, 3*H] = sigmoid((x @ w_decay_beta^T)[t, H + 3*h + u])
// Eliminates cuBLASLt tiny-N=48/96 GEMM, ws.gdp_decay_beta DRAM roundtrip, and gdp_gating launch.
void gdp_decay_beta_gating_prefill(const __nv_bfloat16* x, const __nv_bfloat16* w_decay_beta,
                                   const float* A_log, const float* dt_bias, float* g_out,
                                   float* beta_out, std::int32_t T, std::int32_t K,
                                   cudaStream_t stream, std::int32_t tp = 1);

// Gated output norm (Mamba2 style: norm_before_gate=False):
//   out[t, h, d] = bf16(rmsnorm_64(core[t, h] * silu(z[t, h])) * o_norm_w[h*64 + d]).
void gdp_out_norm(const __nv_bfloat16* core, const __nv_bfloat16* qkv_gate, std::int32_t T,
                  const float* o_norm_w, __nv_bfloat16* out, cudaStream_t stream,
                  std::int32_t tp = 1);

// Fused gated output norm + OCP MXFP8 block-32 activation quantization (0-ULP bit-exact with
// gdp_out_norm + quantize_activations_mxfp8, eliminating ws.gdp_normed DRAM round-trips!).
void gdp_out_norm_mxfp8(const __nv_bfloat16* core, const __nv_bfloat16* qkv_gate, std::int32_t T,
                        const float* o_norm_w, std::uint8_t* codes_out, std::uint8_t* scales_out,
                        cudaStream_t stream, std::int32_t tp = 1);

// Single-sequence Prefill (any T >= 1):
void gdp_conv_prefill(const __nv_bfloat16* qkv_gate, const float* conv_w,
                      const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
                      __nv_bfloat16* conv_out, std::int32_t T, cudaStream_t stream,
                      std::int32_t tp = 1);

void gdp_recurrent_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                           const float* state_in, float* state_out, __nv_bfloat16* core_out,
                           std::int32_t T, cudaStream_t stream, std::int32_t tp = 1,
                           void* workspace = nullptr, std::size_t workspace_bytes = 0);

// Fused single-sequence Prefill (causal conv1d + SiLU fused directly into double-buffered chunked
// WY prep + optional Cluster(4) DSMEM out_norm/MXFP8 + optional bit-identical mid-pass checkpoint,
// eliminating ws.gdp_conv_out / ws.gdp_core / ws.gdp_normed DRAM traffic for T >= 32; falls back
// to conv+recurrent when T < 32 and fallback_conv_out != nullptr).
void gdp_prefill_fused(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                       const float* beta, const __nv_bfloat16* conv_state_in,
                       __nv_bfloat16* conv_state_out, const float* rec_state_in,
                       float* rec_state_out, __nv_bfloat16* core_out, std::int32_t T,
                       cudaStream_t stream, std::int32_t tp = 1, void* workspace = nullptr,
                       std::size_t workspace_bytes = 0,
                       __nv_bfloat16* fallback_conv_out = nullptr,
                       const GdpPrefillFusedNorm* fused_norm = nullptr,
                       const GdpMidPassCheckpoint* mid_ckpt = nullptr);

// Packed multi-sequence Prefill:
void gdp_conv_prefill_packed(const __nv_bfloat16* qkv_gate, const float* conv_w,
                             const GdpStatePool& pool, std::int32_t layer,
                             const GdpPackedSeqTable& table, __nv_bfloat16* conv_out,
                             cudaStream_t stream);

void gdp_recurrent_prefill_packed(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdpStatePool& pool, std::int32_t layer,
                                  const GdpPackedSeqTable& table, __nv_bfloat16* core_out,
                                  cudaStream_t stream, void* workspace = nullptr,
                                  std::size_t workspace_bytes = 0);

// Fused packed multi-sequence Prefill (single-launch batched WY + fused conv1d + optional
// Cluster(4) DSMEM out_norm/MXFP8 + optional per-sequence mid-pass checkpoints).
void gdp_prefill_fused_packed(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                              const float* beta, const GdpStatePool& pool, std::int32_t layer,
                              const GdpPackedSeqTable& table, __nv_bfloat16* core_out,
                              cudaStream_t stream, void* workspace = nullptr,
                              std::size_t workspace_bytes = 0,
                              __nv_bfloat16* fallback_conv_out = nullptr,
                              const GdpPrefillFusedNorm* fused_norm = nullptr,
                              const GdpCheckpointPool* ckpt_pool = nullptr);

// Decode (T = 1, in place) — single & batched:
void gdp_conv_decode(const __nv_bfloat16* qkv_gate, const float* conv_w, const GdpStatePool& pool,
                     std::int32_t layer, const GdpStepControl* control, __nv_bfloat16* conv_out,
                     cudaStream_t stream);

void gdp_conv_decode_batched(const __nv_bfloat16* qkv_gate, const float* conv_w,
                             const GdpStatePool& pool, std::int32_t layer, std::int32_t B,
                             const std::int32_t* active_slots, __nv_bfloat16* conv_out,
                             cudaStream_t stream);

void gdp_recurrent_decode(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdpStatePool& pool, std::int32_t layer,
                          const GdpStepControl* control, __nv_bfloat16* core_out,
                          cudaStream_t stream);

void gdp_recurrent_decode_batched(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdpStatePool& pool, std::int32_t layer, std::int32_t B,
                                  const std::int32_t* active_slots, __nv_bfloat16* core_out,
                                  cudaStream_t stream);

// Speculative verify record (leaves state pool untouched unless anchor0_in_place == true,
// in which case token 0 / tree root 0 is committed in-place and fold replays only [1, commit)):
void gdp_conv_record(const __nv_bfloat16* qkv_gate, const float* conv_w, const GdpStatePool& pool,
                     std::int32_t layer, const GdpStepControl* control, const GdpRecords& records,
                     std::int32_t T, __nv_bfloat16* conv_out, cudaStream_t stream);

void gdp_conv_record_batched(const __nv_bfloat16* qkv_gate, const float* conv_w,
                             const GdpStatePool& pool, std::int32_t layer, std::int32_t B,
                             std::int32_t T_per_seq, const std::int32_t* active_slots,
                             const GdpRecords& records, __nv_bfloat16* conv_out,
                             cudaStream_t stream, bool anchor0_in_place = false);

void gdp_recurrent_record(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdpStatePool& pool, std::int32_t layer,
                          const GdpStepControl* control, const GdpRecords& records,
                          std::int32_t T, __nv_bfloat16* core_out, cudaStream_t stream);

void gdp_recurrent_record_batched(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdpStatePool& pool, std::int32_t layer, std::int32_t B,
                                  std::int32_t T_per_seq, const std::int32_t* active_slots,
                                  const GdpRecords& records, __nv_bfloat16* core_out,
                                  cudaStream_t stream, bool anchor0_in_place = false);

// Super-fused GDP mixer (conv1d + SiLU + FP32 recurrence + gated RMSNorm [+ optional MXFP8 quant])
// in a single launch (zero ws.gdp_conv_out / ws.gdp_core DRAM traffic, -64 launches/step).
// When out_mx_codes && out_mx_scales are non-null, emits block-32 OCP MXFP8 directly (and skips
// out_bf16 if null); otherwise emits BF16 into out_bf16.
// For B == 1, T_per_seq <= 16 (specifically T_per_seq >= 9), !anchor0_in_place, and workspace >=
// gdp_record_wy16_workspace_bytes(tp) on SM >= 9.0, dispatches the 2-stage Chunked WY-16 Tensor
// Core path (FusedConv + all 4 GdpRecords + Cluster(4) DSMEM out_norm/MXFP8, 2.25x faster at T=16).
[[nodiscard]] std::size_t gdp_record_wy16_workspace_bytes(std::int32_t tp = 1);

void gdp_decode_fused(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                      const float* beta, const float* o_norm_w, const GdpStatePool& pool,
                      std::int32_t layer, const GdpStepControl* control,
                      __nv_bfloat16* out_bf16, std::uint8_t* out_mx_codes,
                      std::uint8_t* out_mx_scales, cudaStream_t stream,
                      void* workspace = nullptr, std::size_t workspace_bytes = 0);

void gdp_decode_fused_batched(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                              const float* beta, const float* o_norm_w, const GdpStatePool& pool,
                              std::int32_t layer, std::int32_t B, const std::int32_t* active_slots,
                              __nv_bfloat16* out_bf16, std::uint8_t* out_mx_codes,
                              std::uint8_t* out_mx_scales, cudaStream_t stream,
                              void* workspace = nullptr, std::size_t workspace_bytes = 0);

void gdp_record_fused(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                      const float* beta, const float* o_norm_w, const GdpStatePool& pool,
                      std::int32_t layer, const GdpStepControl* control, const GdpRecords& records,
                      std::int32_t T, __nv_bfloat16* out_bf16, std::uint8_t* out_mx_codes,
                      std::uint8_t* out_mx_scales, cudaStream_t stream,
                      void* workspace = nullptr, std::size_t workspace_bytes = 0);

void gdp_record_fused_batched(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                              const float* beta, const float* o_norm_w, const GdpStatePool& pool,
                              std::int32_t layer, std::int32_t B, std::int32_t T_per_seq,
                              const std::int32_t* active_slots, const GdpRecords& records,
                              __nv_bfloat16* out_bf16, std::uint8_t* out_mx_codes,
                              std::uint8_t* out_mx_scales, cudaStream_t stream,
                              bool anchor0_in_place = false, void* workspace = nullptr,
                              std::size_t workspace_bytes = 0);

// Speculative fold: replays accepted [0, commit) (or [1, commit) when anchor0_in_place == true)
// records across all 32 layers in one fused launch (recurrent + conv state together)!
void gdp_fold(const GdpStatePool& pool, const GdpRecords& records, const GdpStepControl* control,
              std::int32_t width, cudaStream_t stream);

void gdp_fold_batched(const GdpStatePool& pool, const GdpRecords& records, std::int32_t B,
                      std::int32_t T_per_seq, const std::int32_t* active_slots,
                      const std::int32_t* commit_counts, cudaStream_t stream,
                      const std::int32_t* dst_slots = nullptr, bool anchor0_in_place = false);

// Speculative tree verify & fold (M <= kSpecTreeMaxNodes = 16, bit-exact FP32 recurrence with
// 1 DRAM state load using <= 3 SMEM checkpoints via spec_tree_finalize()'s Heavy-Child-Last DFS):
//   - `tree` and `commit` are device pointers (100% CUDA-graph capturable).
//   - When `control` is nullptr, slot indices are read from `tree->active_slot` / `commit->active_slot`.
//   - When `anchor0_in_place == true`, tree root 0 is committed in-place and fold replays [1, count).
void gdp_conv_tree_verify(const __nv_bfloat16* qkv_gate, const float* conv_w,
                          const GdpStatePool& pool, std::int32_t layer,
                          const SpecTreeDesc* tree, const GdpRecords& records,
                          __nv_bfloat16* conv_out, cudaStream_t stream,
                          const GdpStepControl* control = nullptr, bool anchor0_in_place = false);

void gdp_tree_verify(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                     const GdpStatePool& pool, std::int32_t layer,
                     const SpecTreeDesc* tree, const GdpRecords& records,
                     __nv_bfloat16* core_out, cudaStream_t stream,
                     const GdpStepControl* control = nullptr, bool anchor0_in_place = false);

// Super-fused tree verify (conv4 + SiLU + L2-norm + FP32 Heavy-Child-Last DFS recurrence +
// gated RMSNorm [+ optional MXFP8 quant]). Eliminates ws.gdp_conv_out round-trips & 32 launches/step.
void gdp_tree_verify_fused(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                           const float* beta, const float* o_norm_w, const GdpStatePool& pool,
                           std::int32_t layer, const SpecTreeDesc* tree, const GdpRecords& records,
                           std::int32_t T, __nv_bfloat16* out_bf16, std::uint8_t* out_mx_codes,
                           std::uint8_t* out_mx_scales, cudaStream_t stream,
                           const GdpStepControl* control = nullptr, bool anchor0_in_place = false,
                           void* workspace = nullptr, std::size_t workspace_bytes = 0);

void gdp_tree_fold(const GdpStatePool& pool, const GdpRecords& records,
                   const SpecTreeCommit* commit, cudaStream_t stream,
                   const GdpStepControl* control = nullptr, bool anchor0_in_place = false);

void gdp_swap_slots(GdpStepControl* control, cudaStream_t stream);

}  // namespace chonkengine::kernels
