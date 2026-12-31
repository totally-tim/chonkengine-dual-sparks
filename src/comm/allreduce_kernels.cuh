#pragma once

#include "comm/comm_protocol.h"
#include "comm/rdma_transport.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace chonkengine::comm {

// TP=2 BF16 AllReduce (sum) over coherent dual-rail RDMA.
// - 100% CUDA-Graph-native (zero host callbacks, zero parameter updates across replays).
// - Zero-copy TX when partial_in == handle.tx_buf(slot).
// - Uses a single fused CTA for bytes <= kFusedSingleCtaMaxBytes (64 KiB, T <= 16 @ H=2048),
//   and a deadlock-free 2/3-kernel multi-CTA pipeline for larger prefill payloads up to 16 MiB.
// - In world_size <= 1 mode, copies partial_in -> reduced_out if pointers differ, else no-op.
void launch_tp2_allreduce_bf16(cudaStream_t stream,
                               const DeviceCommHandle& handle,
                               std::uint32_t slot,
                               const __nv_bfloat16* partial_in,
                               __nv_bfloat16* reduced_out,
                               std::size_t num_elems);

// Optional fused TP=2 BF16 AllReduce + scale + residual add:
//   reduced_out[i] = bf16(scale * (float(partial_in[i]) + float(peer_in[i]))
//                         + (residual_in ? float(residual_in[i]) : 0.0f))
// In world_size <= 1 mode, computes bf16(scale * float(partial_in[i]) + residual).
void launch_tp2_allreduce_bf16_add_scale(cudaStream_t stream,
                                         const DeviceCommHandle& handle,
                                         std::uint32_t slot,
                                         const __nv_bfloat16* partial_in,
                                         const __nv_bfloat16* residual_in,
                                         __nv_bfloat16* reduced_out,
                                         float scale,
                                         std::size_t num_elems);

// Copy both directions through one RDMA slot. Buffers and sizes must
// be aligned to 8 bytes. The two ranks must agree on the byte count.
void launch_tp2_exchange_bytes(cudaStream_t stream,
                               const DeviceCommHandle& handle,
                               std::uint32_t slot,
                               const void* local,
                               void* peer,
                               std::size_t bytes);

// Two-phase asynchronous TP=2 byte exchange (for overlapping local compute such as P3.2 local
// dsa_attention behind an 8-16 MiB RoCEv2 exchange on dedicated slot 130).
// - Caller MUST issue both publish and wait on the SAME stream with NO intervening RDMA ops
//   between them (so handle.d_seq->ar_seq stays strictly matched across ranks).
// - Zero-copy TX when local == handle.tx_buf(slot); zero-copy RX when peer == handle.rx_buf(slot).
void launch_tp2_exchange_publish(cudaStream_t stream,
                                 const DeviceCommHandle& handle,
                                 std::uint32_t slot,
                                 const void* local,
                                 std::size_t bytes);

void launch_tp2_exchange_wait(cudaStream_t stream,
                              const DeviceCommHandle& handle,
                              std::uint32_t slot,
                              void* peer,
                              std::size_t bytes);

// TP=2 exchange of T * K TopKPair entries via RDMA so both ranks hold local_topk and peer_topk
// in GPU memory. 100% CUDA-Graph-native. No-op when world_size <= 1 or T * K == 0.
inline void launch_tp2_exchange_topk(cudaStream_t stream,
                                     const DeviceCommHandle& handle,
                                     std::uint32_t slot,
                                     const TopKPair* local_topk,
                                     TopKPair* peer_topk,
                                     int T,
                                     int K) {
    if (T <= 0 || K <= 0 || handle.world_size <= 1) return;
    launch_tp2_exchange_bytes(stream, handle, slot, local_topk, peer_topk,
                              collective_bytes(std::size_t(T) * K, sizeof(TopKPair)));
}

// TP=2 exchange of T rows carrying K TopKPair entries + 1 TopKRowStats (8 B) per row in a single
// contiguous RDMA collective (compatible with both per-row interleaved and planar layouts).
inline void launch_tp2_exchange_topk_with_stats(cudaStream_t stream,
                                                const DeviceCommHandle& handle,
                                                std::uint32_t slot,
                                                const void* local_buf,
                                                void* peer_buf,
                                                int T,
                                                int K) {
    if (T <= 0 || K <= 0 || handle.world_size <= 1) return;
    const std::size_t row_bytes =
        collective_bytes(static_cast<std::size_t>(K), sizeof(TopKPair)) + sizeof(TopKRowStats);
    launch_tp2_exchange_bytes(stream, handle, slot, local_buf, peer_buf,
                              collective_bytes(static_cast<std::size_t>(T), row_bytes));
}

// Fused TP=2 BF16 AllReduce + 4-stream GR residual write:
//   y[t, d] = float(tx[t, d]) + float(rx[t, d])
//   X[(t * 4 + s) * 2048 + d] += inj[t * 4 + s] * y[t, d]   for s in 0..3, d in [0, 2048).
// Payload is T * 2048 BF16 elements (T * 4096 bytes). Skips TX copy when partial_in == tx_buf(slot).
// For direct writes up to 64 KiB the consumer blocks overlap loading X with waiting for
// the peer. Larger and copied inputs use the bulk path. Both support CUDA graph capture.
void launch_tp2_allreduce_gr_write(cudaStream_t stream,
                                   const DeviceCommHandle& handle,
                                   std::uint32_t slot,
                                   const __nv_bfloat16* partial_in,
                                   const float* inj,
                                   float* X,
                                   std::int32_t T);

// Parameters for fusing the next layer's gr_norm into launch_tp2_allreduce_gr_write_norm.
struct GrNormNextParams {
    const float* hc_norm        = nullptr;  // [8192] effective (1+w)
    const __nv_bfloat16* inject = nullptr;  // [4][8192] or null (final mixer)
    __nv_bfloat16* Xn           = nullptr;  // [T][8192]
    float* inj_out              = nullptr;  // [T][4] or null when inject == null (may alias inj)
};

// Fused TP=2 BF16 AllReduce + 4-stream GR residual write + next-layer gr_norm:
// Eliminates the full DRAM re-read of FP32 X [T][4][2048] between AllReduce+GrWrite and gr_norm.
// Bit-accurate with gr_norm (rms_eps = 1e-6f, BF16-rounded Xn used for inject dot products).
// 100% CUDA-Graph-native. Supports both TP=2 and world_size <= 1.
void launch_tp2_allreduce_gr_write_norm(cudaStream_t stream,
                                        const DeviceCommHandle& handle,
                                        std::uint32_t slot,
                                        const __nv_bfloat16* partial_in,
                                        const float* inj,
                                        float* X,
                                        std::int32_t T,
                                        const GrNormNextParams& next_norm);

// Parameters for fusing next-layer gr_norm + optional block-64 E4M3 activation quantization
// into launch_tp2_sum_gr_write_norm_stripe.
struct GrNormNextQuantParams {
    const float* hc_norm        = nullptr;  // [8192]
    const __nv_bfloat16* inject = nullptr;  // [4][8192] or null
    __nv_bfloat16* Xn           = nullptr;  // [T_stripe][8192]
    float* inj_out              = nullptr;  // [T_stripe][4] (may alias inj)
    std::uint8_t* Xn_q_codes    = nullptr;  // [T_stripe][8192] E4M3FN (optional; if non-null, scales must be non-null)
    float* Xn_q_scales          = nullptr;  // [128][T_stripe] FP32 block-64 scales (column-major [kb][t])
};

// Optional in-kernel sub-stripe RDMA completion wait fused into the Phase 2 consumer kernel,
// eliminating the standalone 1-CTA wait kernel launch and GPU stream-drain barrier per stripe.
struct StripeWaitParams {
    std::uint32_t trailer_slot    = 0;
    std::uint32_t seq_back_offset = 0;
    std::uint32_t stripe_bytes    = 0;
};

// Enqueues `num_stripes` contiguous sub-stripe RDMA_WRITE commands (each `stripe_bytes` wide)
// from `slot` into the proxy ring in FIFO order, signaling distinct trailers
// `[trailer_slot_base, trailer_slot_base + num_stripes)`.
void launch_tp2_signal_stripes(cudaStream_t stream,
                               const DeviceCommHandle& handle,
                               std::uint32_t slot,
                               std::uint32_t num_stripes,
                               std::uint32_t stripe_bytes,
                               std::uint32_t trailer_slot_base);

// Enqueues `num_stripes` contiguous sub-stripe RDMA_WRITE commands starting at `base_byte_offset`
// and `trailer_slot_base` with a single __threadfence_system() and one kernel launch.
// Stripes `0..num_stripes-2` carry `stripe_bytes`; the final stripe carries `last_stripe_bytes`.
void launch_tp2_signal_stripes_range(cudaStream_t stream,
                                     const DeviceCommHandle& handle,
                                     std::uint32_t slot,
                                     std::uint32_t base_byte_offset,
                                     std::uint32_t num_stripes,
                                     std::uint32_t stripe_bytes,
                                     std::uint32_t last_stripe_bytes,
                                     std::uint32_t trailer_slot_base);

// Waits for a single sub-stripe RDMA completion at `trailer_slot` with
// `expected_seq = (*handle.d_ar_seq) - seq_back_offset`.
void launch_tp2_wait_stripe(cudaStream_t stream,
                            const DeviceCommHandle& handle,
                            std::uint32_t trailer_slot,
                            std::uint32_t seq_back_offset,
                            std::uint32_t stripe_bytes);

// After the peer has consumed our partials, replace their rows in TX
// with its mixed activations. The matching notification also releases TX.
void launch_tp2_receive_mix(cudaStream_t stream, const DeviceCommHandle& handle,
                            std::uint32_t slot, std::uint32_t byte_offset,
                            const StripeWaitParams& wait);

// Fused TP=2 BF16 sum + 4-stream GR residual write + next-layer gr_norm + optional block-64 A8
// quantization for one prefill stripe `[token_offset, token_offset + T_stripe)`.
// `inj` and `X` are pre-offset by the caller to stripe start; `next_norm.Xn` and optional
// `Xn_q_codes`/`Xn_q_scales` are stripe-sized at offset 0.
// When `wait != nullptr`, waits for the stripe RDMA trailer(s) inside the kernel before reading RX.
void launch_tp2_sum_gr_write_norm_stripe(cudaStream_t stream,
                                         const DeviceCommHandle& handle,
                                         std::uint32_t slot,
                                         std::int32_t token_offset,
                                         std::int32_t T_stripe,
                                         const float* inj,
                                         float* X,
                                         const GrNormNextQuantParams& next_norm,
                                         bool stream_x = true,
                                         const StripeWaitParams* wait = nullptr);

// Fused TP=2 BF16 sum + 4-stream GR residual write for one prefill stripe (without next-layer
// gr_norm, used on layers before PLE / final_mixer / ablation).
void launch_tp2_sum_gr_write_stripe(cudaStream_t stream,
                                    const DeviceCommHandle& handle,
                                    std::uint32_t slot,
                                    std::int32_t token_offset,
                                    std::int32_t T_stripe,
                                    const float* inj,
                                    float* X,
                                    const StripeWaitParams* wait = nullptr);

struct WideResReadSpec {
    const float* read_logit  = nullptr;  // [3] (if null, this read is skipped)
    const float* norm_w      = nullptr;  // [3072]
    __nv_bfloat16* out_bf16  = nullptr;  // [T][3072]
    std::uint8_t* out_q      = nullptr;  // optional [T][3072] E4M3FN
    std::uint8_t* out_s      = nullptr;  // optional [T][96] UE8M0
    float eps                = 1e-5f;
};

struct WideResWriteSpec {
    const float* write_logit     = nullptr;  // [3]
    const float* retention_logit = nullptr;  // [3]
    float max_forget             = 0.5f;
};

// Prefill AllReduce wire format for T >= 512 large-slot hidden collectives (H = 3072).
enum class PrefillArWireMode : std::uint8_t {
    Bf16 = 0,  // 0.0000 KL exact BF16 (6144 B/row, default)
    Fp8  = 1,  // Opt-in block-32 E4M3FN + FP16 scale (3264 B/row, -46.9% wire)
};

// Descriptor tracking producer-published row tiles in a large AR slot (128 or 129).
struct PrefillArTilePlan {
    static constexpr std::uint32_t kMaxStripes = 14u;
    std::uint32_t slot                         = 0u;
    std::uint32_t trailer_base                 = 0u;
    std::uint32_t num_stripes                  = 0u;
    PrefillArWireMode wire_mode                = PrefillArWireMode::Bf16;
    std::uint32_t row_off[kMaxStripes]{};
    std::uint32_t rows[kMaxStripes]{};
    std::uint32_t wire_bytes[kMaxStripes]{};
};

PrefillArTilePlan make_prefill_ar_tile_plan(std::uint32_t slot,
                                            PrefillArWireMode wire_mode) noexcept;

// Append a tile's stripe layout to `plan` without launching kernels (matches the exact
// sub-stripe decomposition of `launch_tp2_publish_prefill_tile`).
void append_prefill_ar_tile(PrefillArTilePlan& plan,
                            std::uint32_t row_off,
                            std::uint32_t tile_rows,
                            std::uint32_t sub_stripes = 1u);

// Publish a producer-ready row tile `[row_off, row_off + tile_rows)` in `plan`.
// - Bf16 mode: `bf16_src` MUST equal `handle.tx_buf_as<__nv_bfloat16>(plan.slot) + row_off * 3072`.
// - Fp8 mode: quantizes `bf16_src` (`[tile_rows][3072]` BF16) into `handle.tx_buf(plan.slot)` at
//   compressed row offset `row_off`, then signals `sub_stripes` contiguous RDMA stripes.
void launch_tp2_publish_prefill_tile(cudaStream_t stream,
                                     const DeviceCommHandle& handle,
                                     PrefillArTilePlan& plan,
                                     const __nv_bfloat16* bf16_src,
                                     std::uint32_t row_off,
                                     std::uint32_t tile_rows,
                                     std::uint32_t sub_stripes = 1u);

// Consume all published tiles in `plan` with PDL-chained fused WideRes write + read + norm
// (+ optional MXFP8 pre-quantization + FP8 wire dequantization when wire_mode != Bf16).
void launch_tp2_consume_prefill_tiles_wide_res(cudaStream_t stream,
                                               const DeviceCommHandle& handle,
                                               const PrefillArTilePlan& plan,
                                               __nv_bfloat16* X,
                                               std::int32_t T,
                                               const WideResWriteSpec& write_spec,
                                               const WideResReadSpec& r1,
                                               const WideResReadSpec& r2 = {});

// Fused TP=2 BF16 AllReduce + 3-stream WideRes write + 1-or-2 reads + RMSNorm (+ optional MXFP8 quant).
// Payload in partial_in / slot TX buffer is:
//   - When y_lat_out == nullptr: T * 3072 BF16 elements (mixer or FFN partial).
//   - When y_lat_out != nullptr && y_lat_norm_w == nullptr: packed [T * 3072 | T * 768] BF16,
//     writing the reduced [T * 768] BF16 vector into y_lat_out.
//   - When y_lat_out != nullptr && y_lat_norm_w != nullptr: fuses bit-exact moe_latent_rms_norm
//     directly in registers and writes this rank's [T * (768 / world_size)] BF16 slice into
//     y_lat_out (pass ws.y_lat_norm + L.moe.latent_norm.data to eliminate standalone norm + events).
// Zero-copy TX when partial_in == handle.tx_buf(slot) (in Bf16 mode).
// Uses PDL-enabled fused low-latency wait (with dual-rail 1-WQE 64B BF) for T <= 32, and
// 14-stripe minimax-optimal row-pipelined prefill AllReduce + WideRes for T >= 512 (large slots).
// 100% CUDA-Graph-native. Supports both TP=2 and world_size <= 1.
void launch_tp2_allreduce_wide_res(cudaStream_t stream,
                                   const DeviceCommHandle& handle,
                                   std::uint32_t slot,
                                   const __nv_bfloat16* partial_in,
                                   __nv_bfloat16* X,
                                   std::int32_t T,
                                   const WideResWriteSpec& write_spec,
                                   const WideResReadSpec& r1,
                                   const WideResReadSpec& r2 = {},
                                   __nv_bfloat16* y_lat_out = nullptr,
                                   const float* y_lat_norm_w = nullptr,
                                   PrefillArWireMode wire_mode = PrefillArWireMode::Bf16);

// R1 pipelined MoE mixer consume (0.0000 KL):
// Caller has already signaled [0, T*3072*2) on r1_trailer_mixer(slot) (seq_back=1) BEFORE routed
// MoE prefill and [T*3072*2, T*3840*2) on r1_trailer_latent(slot) (seq_back=0) AFTER routed MoE
// prefill. Runs streaming WideRes (fused wait on already-ready tr_mix) while y_lat finishes in
// flight over RoCEv2, then overlaps a PDL-chained 96-thread/CTA y_lat reduce+norm kernel (fused
// wait on tr_lat) with WideRes's tail wave!
void launch_tp2_wide_res_r1_pipelined(cudaStream_t stream,
                                      const DeviceCommHandle& handle,
                                      std::uint32_t slot,
                                      __nv_bfloat16* X,
                                      std::int32_t T,
                                      const WideResWriteSpec& write_spec,
                                      const WideResReadSpec& r1,
                                      const WideResReadSpec& r2,
                                      __nv_bfloat16* y_lat_out,
                                      const float* y_lat_norm_w);

// Fused 3-stream WideRes write + dual read + RMSNorm + optional y_lat reduction (and optional
// fused moe_latent_rms_norm when y_lat_norm_w != nullptr) for a slot whose TX/RX ranges have
// ALREADY been exchanged via launch_tp2_signal_stripes_range + wait_stripe.
void launch_tp2_wide_res_reduce_ready(cudaStream_t stream,
                                      const DeviceCommHandle& handle,
                                      std::uint32_t slot,
                                      __nv_bfloat16* X,
                                      std::int32_t T,
                                      const WideResWriteSpec& write_spec,
                                      const WideResReadSpec& r1,
                                      const WideResReadSpec& r2 = {},
                                      __nv_bfloat16* y_lat_out = nullptr,
                                      const float* y_lat_norm_w = nullptr);

// TP=2 only. Reduce [T][3072] to BF16 residual and normalize it with one or two
// weights. Both MTP launches accept the slot's TX base or an input outside
// the slot. Weights and outputs must be 16-byte aligned. The residual and
// norm/latent outputs must be disjoint and outside both TX and RX.
void launch_tp2_allreduce_mtp_rms_norm(cudaStream_t stream, const DeviceCommHandle& handle,
                                       std::uint32_t slot, const __nv_bfloat16* partial_in,
                                       __nv_bfloat16* residual, std::int32_t T,
                                       const float* norm_w1, __nv_bfloat16* out1,
                                       const float* norm_w2 = nullptr, __nv_bfloat16* out2 = nullptr);

// TP=2 only. Add the BF16 reduction to residual in place, round to BF16, then
// normalize. A non-null y_lat_out also reduces the packed [T][768] suffix; when
// y_lat_norm_w is also non-null, fuses bit-exact moe_latent_rms_norm and writes
// this rank's [T][768 / world_size] slice directly into y_lat_out.
void launch_tp2_allreduce_mtp_add_rms_norm(cudaStream_t stream, const DeviceCommHandle& handle,
                                           std::uint32_t slot, const __nv_bfloat16* partial_in,
                                           __nv_bfloat16* residual, std::int32_t T,
                                           const float* norm_w, __nv_bfloat16* out,
                                           __nv_bfloat16* y_lat_out = nullptr,
                                           const float* y_lat_norm_w = nullptr);

// ---------------------------------------------------------------------------
// Sequence-Parallel Owned-Row Prefill Primitives (TP=2, T >= 512, 0.0000 KL)
// ---------------------------------------------------------------------------

// RS stripe completion waited in-kernel by `launch_tp2_sp_owner_wide_res` (up to 2 stripes).
struct SpWaitStripe {
    std::uint32_t trailer_slot = 0u;
    std::uint32_t seq_back     = 0u;
    std::uint32_t bytes        = 0u;
};

enum class SpWideResMode : std::uint8_t {
    ReadOnly      = 0,  // Slice entry: read owned X[my_row0..] only (no RS wait, no X write)
    StandardWrite = 1,  // FfnKind::None: wait RS, write X[my_row0..], read + pack AG_MX8
    DeferWrite    = 2,  // Mixer exit (w/ FFN): wait RS, save upd_m_own to defer_upd, skip X_mid write
    ApplyDeferred = 3,  // FFN exit: wait RS, apply deferred mixer + FFN BF16 writes to X_next once
};

// Shared layout for owned-row GDP decay_beta exchange inside a 1 MiB small slot (`db_slot`):
//   [0, g_bytes)               = g_peer    FP32 [T_own][12]
//   [beta_off, beta_off+b_b)   = beta_peer FP32 [T_own][36]
inline void sp_db_exchange_layout(std::int32_t T_own,
                                  std::uint32_t& beta_off_out,
                                  std::uint32_t& total_bytes_out) noexcept {
    const std::uint32_t g_bytes    = static_cast<std::uint32_t>(T_own) * 12u * sizeof(float);
    const std::uint32_t beta_bytes = static_cast<std::uint32_t>(T_own) * 36u * sizeof(float);
    beta_off_out                   = align_up_u32(g_bytes, 256u);
    total_bytes_out                = beta_off_out + beta_bytes;
}

// Owned-row 3-stream WideRes (T_own CTAs on X[my_row0..my_row0+T_own)):
// - `r1` and `r2` output pointers are full-T base pointers (offset by `my_row0` internally).
// - When `ag_trailer_slot != 0` and `handle.world_size > 1`, packs r1 MXFP8 into slot 130
//   [0, T_own * kSpMx8RowBytes) and signals `ag_trailer_slot` (bumps d_ar_seq by 1).
// - Supports `handle.world_size <= 1` with `local_upd_override` / `ag_tx_override` for unit tests.
void launch_tp2_sp_owner_wide_res(cudaStream_t stream,
                                  const DeviceCommHandle& handle,
                                  SpWideResMode mode,
                                  std::uint32_t slot,
                                  __nv_bfloat16* X,
                                  std::int32_t my_row0,
                                  std::int32_t T_own,
                                  const WideResWriteSpec& write_spec,
                                  const WideResReadSpec& r1,
                                  const WideResReadSpec& r2 = {},
                                  __nv_bfloat16* defer_upd = nullptr,
                                  const WideResWriteSpec* defer_write_spec = nullptr,
                                  const SpWaitStripe* wait_stripes = nullptr,
                                  std::uint32_t num_wait_stripes = 0u,
                                  std::uint32_t ag_trailer_slot = 0u,
                                  const __nv_bfloat16* local_upd_override = nullptr,
                                  std::uint8_t* ag_tx_override = nullptr);

// Waits on `ag_trailer_slot` (`seq_back`, `T_own * kSpMx8RowBytes`) and unpacks peer's MXFP8
// codes+scales from slot 130 [0..) into `norm_a_q + peer_row0 * 3072` & `norm_a_s + peer_row0 * 96`.
void launch_tp2_sp_ag_mx8_wait_unpack(cudaStream_t stream,
                                      const DeviceCommHandle& handle,
                                      std::uint32_t ag_trailer_slot,
                                      std::uint32_t seq_back,
                                      std::int32_t peer_row0,
                                      std::int32_t T_own,
                                      std::uint8_t* norm_a_q,
                                      std::uint8_t* norm_a_s);

// Single-GPU helper unpacking `T_own` packed AG_MX8 rows (`kSpMx8RowBytes`/row) into q_out/s_out.
void launch_sp_ag_mx8_unpack_local(cudaStream_t stream,
                                   const std::uint8_t* packed_in,
                                   std::int32_t T_own,
                                   std::uint8_t* q_out,
                                   std::uint8_t* s_out);

// Standalone y_lat reduce + exact RMSNorm for SP R1 MoE mixers (overlapped behind AG_MX8_m):
// waits on `r1_trailer_latent(slot)` with explicit `seq_back`.
void launch_tp2_sp_y_lat_reduce_norm(cudaStream_t stream,
                                     const DeviceCommHandle& handle,
                                     std::uint32_t slot,
                                     std::int32_t T,
                                     std::uint32_t seq_back,
                                     __nv_bfloat16* y_lat_out,
                                     const float* y_lat_norm_w);

// Waits on `db_slot` (`seq_back`) and unpacks peer's owned [g | beta] into
// `g_out + peer_row0 * 12` and `beta_out + peer_row0 * 36`.
void launch_tp2_sp_db_wait_unpack(cudaStream_t stream,
                                  const DeviceCommHandle& handle,
                                  std::uint32_t db_slot,
                                  std::uint32_t seq_back,
                                  std::int32_t peer_row0,
                                  std::int32_t T_own,
                                  float* g_out,
                                  float* beta_out);

// Planar multi-segment AuxExchange in slot 130 Region B ([kSpAuxSlotOffset, 16 MiB)).
struct SpAuxSegment {
    const void* own_ptr = nullptr;
    void* peer_ptr      = nullptr;
    std::uint32_t bytes = 0u;  // must be a multiple of 8 bytes
};

struct SpAuxPlan {
    static constexpr int kMaxSegs = 5;
    SpAuxSegment segs[kMaxSegs]{};
    std::uint32_t off[kMaxSegs]{};
    int count                 = 0;
    std::uint32_t total_bytes = 0u;

    void add(const void* own_ptr, void* peer_ptr, std::uint32_t bytes) {
        if (bytes == 0u) return;
        if (count >= kMaxSegs) {
            throw std::invalid_argument("SpAuxPlan: exceeded kMaxSegs");
        }
        if ((bytes & 7u) != 0u) {
            throw std::invalid_argument("SpAuxPlan: segment bytes must be 8-byte aligned");
        }
        const std::uint32_t aligned_off = align_up_u32(total_bytes, 256u);
        segs[count]                     = SpAuxSegment{own_ptr, peer_ptr, bytes};
        off[count]                      = aligned_off;
        ++count;
        total_bytes = aligned_off + bytes;
    }
};

void launch_tp2_sp_aux_pack(cudaStream_t stream,
                            const DeviceCommHandle& handle,
                            const SpAuxPlan& plan);

void launch_tp2_sp_aux_publish(cudaStream_t stream,
                               const DeviceCommHandle& handle,
                               const SpAuxPlan& plan,
                               std::uint32_t aux_trailer_slot);

void launch_tp2_sp_aux_wait_unpack(cudaStream_t stream,
                                   const DeviceCommHandle& handle,
                                   const SpAuxPlan& plan,
                                   std::uint32_t aux_trailer_slot,
                                   std::uint32_t seq_back);

} // namespace chonkengine::comm
