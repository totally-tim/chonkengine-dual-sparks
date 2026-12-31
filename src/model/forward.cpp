#include "model/forward.h"

#include "comm/allreduce_kernels.cuh"
#include "core/device.h"
#include "kernels/dsa/dsa.h"
#include "kernels/dsa/dsa_plan.h"
#include "kernels/gdp/gdp.h"
#include "kernels/linear/blood_ptx_kernels.h"
#include "kernels/linear/coalesced_mma.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/q5_q6_v5.h"
#include "kernels/moe/moe.h"
#include "kernels/mtp/mtp.h"
#include "kernels/wide_res/wide_res.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace chonkengine::model {
namespace {

using namespace chonkengine::dims;
namespace k = chonkengine::kernels;

static_assert(sizeof(k::DsaScorePos) == sizeof(comm::TopKPair));
static_assert(alignof(k::DsaScorePos) == alignof(comm::TopKPair));
static_assert(offsetof(k::DsaScorePos, score) == offsetof(comm::TopKPair, logit));
static_assert(offsetof(k::DsaScorePos, pos) == offsetof(comm::TopKPair, token_id));

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

// Carve 256B-aligned MXFP8 codes [T][K] + UE8M0 scales [T][K/32] out of ws.linear_ws.
bool split_mxfp8_scratch(void* ws_base, std::size_t ws_bytes, std::int32_t T, std::int32_t K,
                         std::uint8_t*& codes, std::uint8_t*& scales) noexcept {
    if (!ws_base || T <= 0 || K <= 0 || (K & 31) != 0) return false;
    const std::size_t c_bytes = align256(static_cast<std::size_t>(T) * static_cast<std::size_t>(K));
    const std::size_t s_bytes =
        align256(static_cast<std::size_t>(T) * static_cast<std::size_t>(K >> 5));
    if (c_bytes + s_bytes > ws_bytes) return false;
    auto* base = static_cast<std::uint8_t*>(ws_base);
    codes      = base;
    scales     = base + c_bytes;
    return true;
}

// Whether `w` can take norm_a as MXFP8 activations. E2M3 reads pre-quantized MXFP8 activations
// for T in [9, 32] via native Blackwell W6A8 Tensor Core MMA; other low-bit formats need BF16.
bool reads_prequantized_e2m3(const DenseWeight& w, std::int32_t T) noexcept {
    return w.is_e2m3() && w.reads_lowbit(T) && ((w.n & 31) == 0) &&
           k::can_dispatch_e2m3_prequantized(T, w.e2m3, k::linear_store_bf16(nullptr));
}

bool reads_prequantized(const DenseWeight& w, std::int32_t T) noexcept {
    return (w.is_mxfp8() && !w.reads_lowbit(T)) || reads_prequantized_e2m3(w, T);
}

bool parse_env_bool(const char* name, bool default_val) noexcept {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return default_val;
    const std::string_view v(raw);
    if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF") return false;
    if (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON") return true;
    return default_val;
}

bool blood_ptx_enabled() noexcept {
    static const bool enabled = parse_env_bool("CHONKENGINE_BLOOD_PTX", true);
    return enabled;
}

std::int32_t q5_blood_ptx_max_t() noexcept {
    static const std::int32_t max_t = []() {
        const char* raw = std::getenv("CHONKENGINE_Q5_BLOOD_MAX_T");
        if (!raw || !*raw) return std::int32_t{4};
        return std::clamp<std::int32_t>(static_cast<std::int32_t>(std::atoi(raw)), 0, 8);
    }();
    return max_t;
}

bool coalesced_mma_enabled() noexcept {
    static const bool enabled = parse_env_bool("CHONKENGINE_COALESCED_MMA", true);
    return enabled;
}

bool gdp_super_fused_enabled() noexcept {
    static const bool enabled = parse_env_bool("CHONKENGINE_GDP_SUPER_FUSED", true);
    return enabled;
}

bool mtp_cached_nvfp4_enabled() noexcept {
    static const bool enabled = parse_env_bool("CHONKENGINE_MTP_L2_CACHE", true);
    return enabled;
}

bool moe_filler_mask_enabled() noexcept {
    static const bool enabled = parse_env_bool("CHONKENGINE_MOE_FILLER_MASK", true);
    return enabled;
}

comm::PrefillArWireMode prefill_ar_wire_mode() noexcept {
    static const comm::PrefillArWireMode mode = []() {
        return parse_env_bool("CHONKENGINE_PREFILL_AR_FP8", false) ? comm::PrefillArWireMode::Fp8
                                                                   : comm::PrefillArWireMode::Bf16;
    }();
    return mode;
}

// Deterministic 4-tile split [T/8, T/4, 5T/16, 5T/16] for TP=2 non-MoE GDP w.wo producer-tiled
// AllReduce (starts Tile 0 wire at t=0.035ms so Tile 0 arrives BEFORE w.wo finishes!).
bool can_tile_non_moe_gdp_wo(const BlockWeights& L, std::int32_t T, std::int32_t tp,
                             bool prequant_a, const Workspace& ws) noexcept {
    if (tp <= 1 || L.spec.is_dsa || L.spec.ffn_kind == FfnKind::Moe || T < 1024 || (T % 256) != 0 ||
        !prequant_a || !L.gdp.wo.is_mxfp8() || L.gdp.wo.reads_lowbit(T)) {
        return false;
    }
    std::uint8_t* c = nullptr;
    std::uint8_t* s = nullptr;
    return split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, T, kGdpOutDim / tp, c, s);
}

void gdp_wo_tile_rows(std::int32_t T, std::int32_t (&rows)[4]) noexcept {
    rows[0] = T / 8;
    rows[1] = T / 4;
    rows[2] = (T * 5) / 16;
    rows[3] = T - rows[0] - rows[1] - rows[2];
}

// Dedicated small RDMA slots (<= 1 MiB) for TP=2 sharded DSA top-2048 exchanges:
//   - Trunk DSA layers 0..7 -> slots 2, 5, 8, 11, 14, 17, 20, 23 (% 3 == 2 and < 110,
//     strictly disjoint from trunk b*3 / b*3+1, trailers 110/113/116/119, MTP 120..124, TopK 126..127).
//   - MTP layer (kMtpCache = 8) -> slot 125 (strictly disjoint from all other collectives).
constexpr std::int32_t dsa_exchange_small_slot(std::int32_t cache_idx) noexcept {
    return static_cast<std::int32_t>(
        comm::dsa_exchange_small_slot(static_cast<std::uint32_t>(cache_idx),
                                      static_cast<std::uint32_t>(kMtpCache)));
}

}  // namespace

// Choose dedicated non-conflicting RDMA slot for AllReduce.
// Small slots 0..127 hold up to kSmallSlotBytes (1 MiB). Large slots 128..129 hold up to
// kLargeSlotBytes (32 MiB) and strictly alternate on EVERY large collective so consecutive large
// ops never reuse a live slot. Slot 130 (16 MiB) is reserved for TP=2 prefill indexer sharding.
std::uint32_t Forward::pick_ar_slot(std::int32_t slot_id, std::size_t elems) {
    return pick_exchange_slot(slot_id, comm::collective_bytes(elems, sizeof(__nv_bfloat16)));
}

std::uint32_t Forward::pick_exchange_slot(std::int32_t small_slot, std::size_t bytes,
                                          bool force_large) {
    comm::check_large_slot_bytes(bytes);
    if (!force_large && bytes <= comm::kSmallSlotBytes) {
        return static_cast<std::uint32_t>(small_slot & 127);
    }
    if (ctx_.comm != nullptr) {
        return ctx_.comm->alloc_large_ar_slot();
    }
    return 128u + (large_ar_toggle_++ & 1u);
}

Forward::Forward(const ForwardContext& ctx) : ctx_(ctx) {
    if (!ctx_.weights || !ctx_.state || !ctx_.ws || !ctx_.cublas) {
        throw std::invalid_argument("Forward: weights, state, workspace, and cublas are required");
    }
    if (ctx_.tp_size > 1 && !ctx_.comm) {
        throw std::invalid_argument("Forward: TP=2 requires RdmaTransport");
    }
    if (ctx_.weights->has_eagle3_fusion()) {
        const Workspace& ws = *ctx_.ws;
        if (!ws.eagle_taps[0] || !ws.eagle_taps[1] || !ws.eagle_taps[2] || !ws.eagle_cat ||
            !ws.mtp_fused_hidden) {
            throw std::invalid_argument(
                "Forward: EAGLE-3 fusion weights require WorkspaceOptions::has_eagle3_fusion");
        }
    }
    if (ctx_.aux_stream != nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&join_ev_, cudaEventDisableTiming));
    }
    dsa_tp_shard_ = parse_env_bool("CHONKENGINE_DSA_TP_SHARD", true);
    sp_prefill_   = parse_env_bool("CHONKENGINE_SP_PREFILL", true);

    if (ctx_.tp_size == 2) {
        bool ready = true;
        for (int b = 0; b < kLayers && ready; ++b) {
            const auto& L = ctx_.weights->layer(b);
            if (!L.spec.is_dsa) {
                ready = ready && L.gdp.wqkv_gate.is_mxfp8() && L.gdp.wo.is_mxfp8() &&
                        L.gdp.w_decay_beta_peer.data != nullptr &&
                        L.gdp.A_log_peer.data != nullptr && L.gdp.dt_bias_peer.data != nullptr;
            } else {
                ready = ready && L.dsa.qkv.is_mxfp8() && L.dsa.wo.is_mxfp8() &&
                        L.dsa.idx_wq_b.is_mxfp8();
            }
            if (L.spec.ffn_kind == FfnKind::Dense) {
                ready = ready && L.dense_ffn.w1.is_mxfp8() && L.dense_ffn.w2.is_mxfp8();
            } else if (L.spec.ffn_kind == FfnKind::Moe) {
                ready = ready && L.moe.shared_w1.is_mxfp8() && L.moe.shared_w2.is_mxfp8();
            }
        }
        sp_weights_ready_ = ready;
    }

    if (ctx_.tp_size > 1 && ctx_.comm != nullptr) {
        struct StartupFlags {
            std::uint8_t dsa_tp_shard;
            std::uint8_t eagle3_fusion;
            std::uint8_t prefill_ar_fp8;
            std::uint8_t sp_prefill;
        };
        const StartupFlags local{
            dsa_tp_shard_ ? std::uint8_t{1} : std::uint8_t{0},
            ctx_.weights->has_eagle3_fusion() ? std::uint8_t{1} : std::uint8_t{0},
            static_cast<std::uint8_t>(prefill_ar_wire_mode()),
            (sp_prefill_ && sp_weights_ready_) ? std::uint8_t{1} : std::uint8_t{0},
        };
        StartupFlags peer = local;
        if (ctx_.tp_rank == 0) ctx_.comm->send_control(&local, sizeof(local));
        ctx_.comm->recv_control(&peer, sizeof(peer));
        if (ctx_.tp_rank != 0) ctx_.comm->send_control(&local, sizeof(local));
        if (peer.dsa_tp_shard != local.dsa_tp_shard) {
            throw std::runtime_error(
                "CHONKENGINE_DSA_TP_SHARD differs between TP ranks (rank " +
                std::to_string(ctx_.tp_rank) + "=" + std::to_string(local.dsa_tp_shard) +
                ", peer=" + std::to_string(peer.dsa_tp_shard) + ")");
        }
        if (peer.eagle3_fusion != local.eagle3_fusion) {
            throw std::runtime_error(
                "EAGLE-3 fusion state differs between TP ranks (rank " +
                std::to_string(ctx_.tp_rank) + "=" + std::to_string(local.eagle3_fusion) +
                ", peer=" + std::to_string(peer.eagle3_fusion) +
                "); ensure both ranks load the same --mtp-overlay");
        }
        if (peer.prefill_ar_fp8 != local.prefill_ar_fp8) {
            throw std::runtime_error(
                "CHONKENGINE_PREFILL_AR_FP8 differs between TP ranks (rank " +
                std::to_string(ctx_.tp_rank) + "=" + std::to_string(local.prefill_ar_fp8) +
                ", peer=" + std::to_string(peer.prefill_ar_fp8) + ")");
        }
        if (peer.sp_prefill != local.sp_prefill) {
            throw std::runtime_error(
                "CHONKENGINE_SP_PREFILL differs between TP ranks (rank " +
                std::to_string(ctx_.tp_rank) + "=" + std::to_string(local.sp_prefill) +
                ", peer=" + std::to_string(peer.sp_prefill) + ")");
        }
    }
}

Forward::~Forward() {
    if (fork_ev_) cudaEventDestroy(fork_ev_);
    if (join_ev_) cudaEventDestroy(join_ev_);
}

void Forward::dense(const __nv_bfloat16* x, std::int32_t T, const DenseWeight& w,
                    const k::LinearEpilogueParams& ep, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    if (w.reads_lowbit(T)) {
        if (w.is_q6_split()) {
            ++paths_.dense_q6;
            k::linear_q6_split(x, T, w.q6_split, ep, s);
        } else if (w.is_q6()) {
            ++paths_.dense_q6;
            k::linear_q6(x, T, w.q6, ep, s);
        } else if (w.is_q5_aligned8x16()) {
            ++paths_.dense_q5;
            if (blood_ptx_enabled() && ep.kind == k::LinearEpilogue::StoreBf16 &&
                ep.head_tiles == nullptr && T <= q5_blood_ptx_max_t() &&
                blood_ptx::can_dispatch_q5_aligned8x16(T, w.q5_aligned8x16.n, w.q5_aligned8x16.k)) {
                CUDA_CHECK(blood_ptx::launch_q5_aligned8x16(
                    x, w.q5_aligned8x16.data, w.q5_aligned8x16.row_scales, ep.out, T,
                    w.q5_aligned8x16.n, w.q5_aligned8x16.k, /*use_half2=*/false, s, /*pdl=*/true));
            } else {
                k::linear_q5_aligned8x16(x, T, w.q5_aligned8x16, ep, s);
            }
        } else if (w.is_q5()) {
            ++paths_.dense_q5;
            k::linear_q5(x, T, w.q5, ep, s);
        } else if (w.is_e2m3()) {
            ++paths_.dense_e2m3;
            k::linear_e2m3(x, T, w.e2m3, ep, ws.linear_ws, ws.linear_ws_bytes, s);
        } else {
            ++paths_.dense_nvfp4;
            k::linear_nvfp4(x, T, w.nvfp4, ep, s);
        }
    } else if (w.is_mxfp8()) {
        ++paths_.dense_mxfp8;
        k::linear_mxfp8(x, T, w.mxfp8, ep, ws.linear_ws, ws.linear_ws_bytes, s, ctx_.mxfp8_path);
    } else {
        ++paths_.dense_bf16;
        k::linear_bf16(x, T, w.bf16, ep, ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s);
    }
}

void Forward::dense_norm_a(std::int32_t T, const DenseWeight& w, const k::LinearEpilogueParams& ep,
                           bool prequant_a, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    if (prequant_a && reads_prequantized_e2m3(w, T) &&
        k::can_dispatch_e2m3_prequantized(T, w.e2m3, ep)) {
        ++paths_.dense_e2m3;
        k::linear_e2m3_prequantized(ws.norm_a_q, ws.norm_a_s, T, w.e2m3, ep, s);
    } else if (prequant_a && w.is_mxfp8() && !w.reads_lowbit(T)) {
        ++paths_.dense_mxfp8;
        k::linear_mxfp8_prequantized(ws.norm_a_q, ws.norm_a_s, T, w.mxfp8, ep, s);
    } else {
        dense(ws.norm_a, T, w, ep, s);
    }
}

void Forward::dense_bf16(const __nv_bfloat16* x, std::int32_t T, const k::Bf16Weight& w,
                         const k::LinearEpilogueParams& ep, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    k::linear_bf16(x, T, w, ep, ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s);
}

void Forward::allreduce_bf16(std::uint32_t slot, const __nv_bfloat16* in, __nv_bfloat16* out,
                             std::size_t elems, cudaStream_t s) {
    if (ctx_.tp_size <= 1) {
        if (in != out) {
            CUDA_CHECK(cudaMemcpyAsync(out, in, elems * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, s));
        }
        return;
    }
    comm::launch_tp2_allreduce_bf16(s, ctx_.comm->device_handle(), slot, in, out, elems);
}

void Forward::run_gdp(std::int32_t block_idx, const StepIo& io, cudaStream_t s,
                      __nv_bfloat16* defer_ar_dst, bool prequant_a) {
    Workspace& ws         = *ctx_.ws;
    ModelState& st        = *ctx_.state;
    const auto& L         = ctx_.weights->layer(block_idx);
    const auto& w         = L.gdp;
    const std::int32_t gi = L.spec.gdp_idx;
    const std::int32_t T  = io.T;
    const std::int32_t tp = ctx_.tp_size;

    if (T <= k::kLinearBf16GemvMaxTokens) {
        dense_norm_a(T, w.wqkv_gate, k::linear_store_bf16(ws.gdp_qkv_gate), prequant_a, s);
        k::linear_bf16_gdp_decay_beta_gating(ws.norm_a, T, w.w_decay_beta, w.A_log.data,
                                             w.dt_bias.data, ws.gdp_g, ws.gdp_beta, ctx_.cublas,
                                             ws.linear_ws, ws.linear_ws_bytes, s);
    } else {
        // Run fused BF16 decay_beta + gating BEFORE wqkv_gate so ws.norm_a stays L2-warm after
        // wide_res AND ws.gdp_qkv_gate stays L2-warm entering gdp_prefill_fused!
        k::gdp_decay_beta_gating_prefill(ws.norm_a, w.w_decay_beta.data, w.A_log.data,
                                         w.dt_bias.data, ws.gdp_g, ws.gdp_beta, T, w.w_decay_beta.k,
                                         s, tp);
        dense_norm_a(T, w.wqkv_gate, k::linear_store_bf16(ws.gdp_qkv_gate), prequant_a, s);
    }

    std::uint32_t ar_slot   = 0u;
    __nv_bfloat16* proj_dst = defer_ar_dst;
    if (proj_dst == nullptr) {
        if (tp > 1) {
            ar_slot  = pick_ar_slot(block_idx * 3, static_cast<std::size_t>(T) * kHidden);
            proj_dst = ctx_.comm->device_handle().tx_buf_as<__nv_bfloat16>(ar_slot);
        } else {
            proj_dst = ws.out_a;
        }
    }

    std::uint8_t* wo_codes  = nullptr;
    std::uint8_t* wo_scales = nullptr;
    const bool wo_prequant =
        prequant_a && reads_prequantized(w.wo, T) &&
        split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, T, kGdpOutDim / tp, wo_codes,
                            wo_scales);

    const bool use_super_fused =
        gdp_super_fused_enabled() && (io.pass == Pass::Decode || io.pass == Pass::Verify);

    // Keep GDP workspace (TURBO-3k / Tree-2k / WY-16 / Prefill WY ring) strictly after
    // wo_codes/wo_scales in ws.linear_ws.
    void* wy_ws             = ws.linear_ws;
    std::size_t wy_ws_bytes = ws.linear_ws_bytes;
    if (wo_prequant) {
        const std::size_t wo_used =
            align256(static_cast<std::size_t>(T) * static_cast<std::size_t>(kGdpOutDim / tp)) +
            align256(static_cast<std::size_t>(T) * static_cast<std::size_t>((kGdpOutDim / tp) >> 5));
        if (ws.linear_ws_bytes > wo_used) {
            wy_ws       = static_cast<std::uint8_t*>(ws.linear_ws) + wo_used;
            wy_ws_bytes = ws.linear_ws_bytes - wo_used;
        } else {
            wy_ws       = nullptr;
            wy_ws_bytes = 0u;
        }
    }

    if (use_super_fused) {
        __nv_bfloat16* out_bf16 = wo_prequant ? nullptr : ws.gdp_normed;
        std::uint8_t* out_c     = wo_prequant ? wo_codes : nullptr;
        std::uint8_t* out_s     = wo_prequant ? wo_scales : nullptr;

        if (io.pass == Pass::Decode) {
            if (io.batched) {
                k::gdp_decode_fused_batched(ws.gdp_qkv_gate, w.conv.data, ws.gdp_g, ws.gdp_beta,
                                            w.o_norm.data, st.gdp_pool(), gi, io.B, io.active_slots,
                                            out_bf16, out_c, out_s, s, wy_ws, wy_ws_bytes);
            } else {
                k::gdp_decode_fused(ws.gdp_qkv_gate, w.conv.data, ws.gdp_g, ws.gdp_beta,
                                    w.o_norm.data, st.gdp_pool(), gi, st.gdp_control(), out_bf16,
                                    out_c, out_s, s, wy_ws, wy_ws_bytes);
            }
        } else {
            if (io.tree != nullptr) {
                k::gdp_tree_verify_fused(ws.gdp_qkv_gate, w.conv.data, ws.gdp_g, ws.gdp_beta,
                                         w.o_norm.data, st.gdp_pool(), gi, io.tree,
                                         st.gdp_records(), T, out_bf16, out_c, out_s, s, nullptr,
                                         io.gdp_anchor0_in_place, wy_ws, wy_ws_bytes);
            } else if (io.batched) {
                k::gdp_record_fused_batched(ws.gdp_qkv_gate, w.conv.data, ws.gdp_g, ws.gdp_beta,
                                            w.o_norm.data, st.gdp_pool(), gi, io.B, io.T_per_seq,
                                            io.active_slots, st.gdp_records(), out_bf16, out_c,
                                            out_s, s, io.gdp_anchor0_in_place, wy_ws, wy_ws_bytes);
            } else {
                k::gdp_record_fused(ws.gdp_qkv_gate, w.conv.data, ws.gdp_g, ws.gdp_beta,
                                    w.o_norm.data, st.gdp_pool(), gi, st.gdp_control(),
                                    st.gdp_records(), T, out_bf16, out_c, out_s, s, wy_ws,
                                    wy_ws_bytes);
            }
        }
    } else if (io.pass == Pass::Prefill) {
        k::GdpPrefillFusedNorm fused_norm{};
        fused_norm.o_norm_w      = w.o_norm.data;
        fused_norm.out_bf16      = wo_prequant ? nullptr : ws.gdp_normed;
        fused_norm.out_mx_codes  = wo_prequant ? wo_codes : nullptr;
        fused_norm.out_mx_scales = wo_prequant ? wo_scales : nullptr;

        if (io.packed) {
            const k::GdpCheckpointPool* ckpt_pool_ptr =
                (st.gdp_ckpt_slots() > 0) ? &st.gdp_ckpt_pool() : nullptr;
            k::gdp_prefill_fused_packed(ws.gdp_qkv_gate, w.conv.data, ws.gdp_g, ws.gdp_beta,
                                        st.gdp_pool(), gi, io.gdp_packed, ws.gdp_core, s, wy_ws,
                                        wy_ws_bytes, ws.gdp_conv_out, &fused_norm, ckpt_pool_ptr);
        } else {
            __nv_bfloat16* conv_dst = st.gdp_conv(gi, io.active_slot);
            float* rec_dst          = st.gdp_recurrent(gi, io.active_slot);
            k::GdpMidPassCheckpoint mid_ckpt{};
            if (io.gdp_ckpt_save_offset > 0 && io.gdp_ckpt_save_slot >= 0 &&
                st.gdp_ckpt_slots() > 0) {
                mid_ckpt.save_offset = io.gdp_ckpt_save_offset;
                mid_ckpt.rec_bf16_out =
                    k::gdp_ckpt_recurrent_state(st.gdp_ckpt_pool(), io.gdp_ckpt_save_slot, gi);
                mid_ckpt.conv_bf16_out =
                    k::gdp_ckpt_conv_state(st.gdp_ckpt_pool(), io.gdp_ckpt_save_slot, gi);
            }
            k::gdp_prefill_fused(ws.gdp_qkv_gate, w.conv.data, ws.gdp_g, ws.gdp_beta,
                                 io.cold_start ? nullptr : conv_dst, conv_dst,
                                 io.cold_start ? nullptr : rec_dst, rec_dst, ws.gdp_core, T, s, tp,
                                 wy_ws, wy_ws_bytes, ws.gdp_conv_out, &fused_norm,
                                 mid_ckpt.enabled() ? &mid_ckpt : nullptr);
        }
    } else {
        if (io.pass == Pass::Decode) {
            if (io.batched) {
                k::gdp_conv_decode_batched(ws.gdp_qkv_gate, w.conv.data, st.gdp_pool(), gi, io.B,
                                           io.active_slots, ws.gdp_conv_out, s);
                k::gdp_recurrent_decode_batched(ws.gdp_conv_out, ws.gdp_g, ws.gdp_beta, st.gdp_pool(),
                                                gi, io.B, io.active_slots, ws.gdp_core, s);
            } else {
                k::gdp_conv_decode(ws.gdp_qkv_gate, w.conv.data, st.gdp_pool(), gi, st.gdp_control(),
                                   ws.gdp_conv_out, s);
                k::gdp_recurrent_decode(ws.gdp_conv_out, ws.gdp_g, ws.gdp_beta, st.gdp_pool(), gi,
                                        st.gdp_control(), ws.gdp_core, s);
            }
        } else {
            // Verify: non-mutating record (or anchor-0 in-place commit when io.gdp_anchor0_in_place).
            if (io.tree != nullptr) {
                k::gdp_conv_tree_verify(ws.gdp_qkv_gate, w.conv.data, st.gdp_pool(), gi, io.tree,
                                        st.gdp_records(), ws.gdp_conv_out, s, nullptr,
                                        io.gdp_anchor0_in_place);
                k::gdp_tree_verify(ws.gdp_conv_out, ws.gdp_g, ws.gdp_beta, st.gdp_pool(), gi, io.tree,
                                   st.gdp_records(), ws.gdp_core, s, nullptr, io.gdp_anchor0_in_place);
            } else if (io.batched) {
                k::gdp_conv_record_batched(ws.gdp_qkv_gate, w.conv.data, st.gdp_pool(), gi, io.B,
                                           io.T_per_seq, io.active_slots, st.gdp_records(),
                                           ws.gdp_conv_out, s, io.gdp_anchor0_in_place);
                k::gdp_recurrent_record_batched(ws.gdp_conv_out, ws.gdp_g, ws.gdp_beta, st.gdp_pool(),
                                                gi, io.B, io.T_per_seq, io.active_slots,
                                                st.gdp_records(), ws.gdp_core, s,
                                                io.gdp_anchor0_in_place);
            } else {
                k::gdp_conv_record(ws.gdp_qkv_gate, w.conv.data, st.gdp_pool(), gi, st.gdp_control(),
                                   st.gdp_records(), T, ws.gdp_conv_out, s);
                k::gdp_recurrent_record(ws.gdp_conv_out, ws.gdp_g, ws.gdp_beta, st.gdp_pool(), gi,
                                        st.gdp_control(), st.gdp_records(), T, ws.gdp_core, s);
            }
        }
        if (wo_prequant) {
            k::gdp_out_norm_mxfp8(ws.gdp_core, ws.gdp_qkv_gate, T, w.o_norm.data, wo_codes,
                                  wo_scales, s, tp);
        } else {
            k::gdp_out_norm(ws.gdp_core, ws.gdp_qkv_gate, T, w.o_norm.data, ws.gdp_normed, s, tp);
        }
    }

    if (wo_prequant) {
        std::uint32_t tiled_slot = 0u;
        if (defer_ar_dst != nullptr && can_tile_non_moe_gdp_wo(L, T, tp, prequant_a, ws)) {
            const auto& handle = ctx_.comm->device_handle();
            if (static_cast<const void*>(proj_dst) == handle.tx_buf(comm::kSmallSlots)) {
                tiled_slot = comm::kSmallSlots;
            } else if (static_cast<const void*>(proj_dst) ==
                       handle.tx_buf(comm::kSmallSlots + 1u)) {
                tiled_slot = comm::kSmallSlots + 1u;
            }
        }
        if (tiled_slot != 0u) {
            const auto& handle = ctx_.comm->device_handle();
            auto tile_plan = comm::make_prefill_ar_tile_plan(tiled_slot, comm::PrefillArWireMode::Bf16);
            std::int32_t q_rows[4];
            gdp_wo_tile_rows(T, q_rows);
            const std::size_t wo_k = static_cast<std::size_t>(kGdpOutDim / tp);
            std::int32_t row0 = 0;
            for (int q = 0; q < 4; ++q) {
                ++paths_.dense_mxfp8;
                __nv_bfloat16* tile_dst = proj_dst + static_cast<std::size_t>(row0) * kHidden;
                k::linear_mxfp8_prequantized(
                    wo_codes + static_cast<std::size_t>(row0) * wo_k,
                    wo_scales + static_cast<std::size_t>(row0) * (wo_k >> 5), q_rows[q],
                    w.wo.mxfp8, k::linear_store_bf16(tile_dst), s);
                comm::launch_tp2_publish_prefill_tile(
                    s, handle, tile_plan, tile_dst, static_cast<std::uint32_t>(row0),
                    static_cast<std::uint32_t>(q_rows[q]), (q == 3) ? 4u : 1u);
                row0 += q_rows[q];
            }
        } else {
            const auto wo_ep = k::linear_store_bf16(proj_dst);
            if (reads_prequantized_e2m3(w.wo, T)) {
                ++paths_.dense_e2m3;
                k::linear_e2m3_prequantized(wo_codes, wo_scales, T, w.wo.e2m3, wo_ep, s);
            } else {
                ++paths_.dense_mxfp8;
                if (coalesced_mma_enabled() &&
                    k::can_dispatch_coalesced_mma_mxfp8(T, w.wo.mxfp8, wo_ep)) {
                    k::linear_mxfp8_coalesced_mma(wo_codes, wo_scales, T, w.wo.mxfp8, wo_ep, s);
                } else {
                    k::linear_mxfp8_prequantized(wo_codes, wo_scales, T, w.wo.mxfp8, wo_ep, s);
                }
            }
        }
    } else {
        dense(ws.gdp_normed, T, w.wo, k::linear_store_bf16(proj_dst), s);
    }

    if (defer_ar_dst == nullptr) {
        allreduce_bf16(ar_slot, proj_dst, ws.out_a, static_cast<std::size_t>(T) * kHidden, s);
    }
}

void Forward::run_dsa_score_topk(std::int32_t cache_idx, const k::DsaIndexerCache& idx_cache,
                                 const std::int32_t* positions, std::int32_t T, std::int32_t max_k,
                                 const std::int32_t* block_table, bool batched, std::int32_t B,
                                 std::int32_t T_per_seq, const std::int32_t* block_tables,
                                 std::int32_t max_pages_per_seq, bool packed,
                                 const k::DsaPackedSeqTable& dsa_packed, cudaStream_t s,
                                 const k::SpecTreeDesc* tree) {
    Workspace& ws              = *ctx_.ws;
    const std::int32_t tp      = ctx_.tp_size;
    const std::int32_t tp_rank = ctx_.tp_rank;
    const std::int32_t small_slot = dsa_exchange_small_slot(cache_idx);
    constexpr std::size_t kRowPairBytes =
        static_cast<std::size_t>(kIndexerTopK) * sizeof(k::DsaScorePos);
    // Match kStreamMaxQChunk (512 rows = 8 MiB <= 16 MiB slot 130) so multi-chunk prefill
    // pipelines 7/8 chunks (87.5%) of RDMA top-2048 exchanges behind next-chunk FP8 scoring
    // across a 3-slot ring {s0, 130, s2} (100% TX & RX race-free across NIC latency skew!).
    constexpr std::int32_t kLargeChunkRows = k::kStreamMaxQChunk;  // 512 rows = 8 MiB
    static_assert(static_cast<std::size_t>(kLargeChunkRows) * kRowPairBytes <= comm::kDsaPrefillSlotBytes);
    static_assert(static_cast<std::size_t>(kLargeChunkRows) * kRowPairBytes <= comm::kLargeSlotBytes);

    auto run_sharded_single = [&](const std::uint8_t* q_fp8, const float* w_eff,
                                  const std::int32_t* pos_ptr, std::int32_t rows,
                                  std::int32_t seq_max_k, const std::int32_t* bt,
                                  std::int32_t* sel_out, std::int32_t* cnt_out,
                                  bool force_large = false,
                                  const k::SpecTreeDesc* seq_tree = nullptr) {
        if (rows <= 0) return;
        const auto handle      = ctx_.comm->device_handle();
        const bool multi_chunk = force_large || (rows > kLargeChunkRows);
        if (rows <= kLargeChunkRows) {
            const std::size_t bytes  = static_cast<std::size_t>(rows) * kRowPairBytes;
            const std::uint32_t slot = pick_exchange_slot(small_slot, bytes, multi_chunk);
            auto* tx_pairs           = handle.tx_buf_as<k::DsaScorePos>(slot);
            auto* rx_pairs           = handle.rx_buf_as<k::DsaScorePos>(slot);

            k::dsa_indexer_score_topk_sharded(q_fp8, w_eff, idx_cache, pos_ptr, rows, seq_max_k,
                                              tp_rank, ws.score_ws, ws.score_ws_bytes, tx_pairs, s,
                                              bt, seq_tree);
            comm::launch_tp2_exchange_bytes(s, handle, slot, tx_pairs, rx_pairs, bytes);

            const k::DsaScorePos* even_pairs = (tp_rank == 0) ? tx_pairs : rx_pairs;
            const k::DsaScorePos* odd_pairs  = (tp_rank == 0) ? rx_pairs : tx_pairs;
            k::dsa_indexer_merge_topk_pairs(even_pairs, odd_pairs, pos_ptr, rows, sel_out, cnt_out,
                                            s);
            return;
        }

        // Single-stream 3-slot ping-pong {s0, 130, s2}:
        // publish(c) -> score(c+1) [overlaps 100% with c's RDMA wire!] -> wait(c) -> merge(c).
        // Slot s_c is reused only at c+3, strictly after wait(c+1) proves peer completed wait(c)
        // & merge(c), guaranteeing BOTH local TX DMA and remote RX merge are done!
        const std::uint32_t s0      = pick_exchange_slot(small_slot, kRowPairBytes, true);
        const std::uint32_t s2      = pick_exchange_slot(small_slot, kRowPairBytes, true);
        const std::uint32_t ring[3] = {s0, comm::kDsaPrefillExchangeSlot, s2};

        std::int32_t prev_base  = 0;
        std::int32_t prev_chunk = std::min<std::int32_t>(rows, kLargeChunkRows);
        std::size_t prev_bytes  = static_cast<std::size_t>(prev_chunk) * kRowPairBytes;
        std::uint32_t prev_slot = ring[0];
        auto* prev_tx           = handle.tx_buf_as<k::DsaScorePos>(prev_slot);
        auto* prev_rx           = handle.rx_buf_as<k::DsaScorePos>(prev_slot);

        k::dsa_indexer_score_topk_sharded(q_fp8, w_eff, idx_cache, pos_ptr, prev_chunk, seq_max_k,
                                          tp_rank, ws.score_ws, ws.score_ws_bytes, prev_tx, s, bt,
                                          seq_tree);
        comm::launch_tp2_exchange_publish(s, handle, prev_slot, prev_tx, prev_bytes);

        int ring_idx = 1;
        for (std::int32_t base = prev_chunk; base < rows;) {
            const std::int32_t chunk = std::min<std::int32_t>(rows - base, kLargeChunkRows);
            const std::size_t bytes  = static_cast<std::size_t>(chunk) * kRowPairBytes;
            const std::uint32_t slot = ring[ring_idx];
            ring_idx                 = (ring_idx == 2) ? 0 : (ring_idx + 1);
            auto* tx_pairs           = handle.tx_buf_as<k::DsaScorePos>(slot);
            auto* rx_pairs           = handle.rx_buf_as<k::DsaScorePos>(slot);

            k::dsa_indexer_score_topk_sharded(
                q_fp8 + static_cast<std::int64_t>(base) * kIndexerQRows,
                w_eff + static_cast<std::int64_t>(base) * kIndexerHeads, idx_cache,
                pos_ptr + base, chunk, seq_max_k, tp_rank, ws.score_ws, ws.score_ws_bytes,
                tx_pairs, s, bt, seq_tree);

            comm::launch_tp2_exchange_wait(s, handle, prev_slot, prev_rx, prev_bytes);
            const k::DsaScorePos* even_pairs = (tp_rank == 0) ? prev_tx : prev_rx;
            const k::DsaScorePos* odd_pairs  = (tp_rank == 0) ? prev_rx : prev_tx;
            k::dsa_indexer_merge_topk_pairs(
                even_pairs, odd_pairs, pos_ptr + prev_base, prev_chunk,
                sel_out + static_cast<std::int64_t>(prev_base) * kIndexerTopK,
                cnt_out + prev_base, s);

            comm::launch_tp2_exchange_publish(s, handle, slot, tx_pairs, bytes);
            prev_base  = base;
            prev_chunk = chunk;
            prev_bytes = bytes;
            prev_slot  = slot;
            prev_tx    = tx_pairs;
            prev_rx    = rx_pairs;
            base += chunk;
        }

        comm::launch_tp2_exchange_wait(s, handle, prev_slot, prev_rx, prev_bytes);
        const k::DsaScorePos* even_pairs = (tp_rank == 0) ? prev_tx : prev_rx;
        const k::DsaScorePos* odd_pairs  = (tp_rank == 0) ? prev_rx : prev_tx;
        k::dsa_indexer_merge_topk_pairs(
            even_pairs, odd_pairs, pos_ptr + prev_base, prev_chunk,
            sel_out + static_cast<std::int64_t>(prev_base) * kIndexerTopK,
            cnt_out + prev_base, s);
        if (prev_slot == s0) {
            (void)pick_exchange_slot(small_slot, kRowPairBytes, true);
        }
    };

    if (packed) {
        if (!k::dsa_use_tp2_shard(tp, max_k, dsa_tp_shard_)) {
            k::dsa_indexer_score_topk_packed(ws.idx_q_fp8, ws.idx_w_eff, idx_cache, positions,
                                             dsa_packed, max_k, ws.score_ws, ws.score_ws_bytes,
                                             ws.dsa_selected, ws.dsa_counts, s);
            return;
        }
        // Back-to-back sharded exchanges across >1 packed sequences have no intervening AllReduce,
        // so force alternating large slots (128/129) even for short <=64-row tails.
        int sharded_seqs = 0;
        for (int i = 0; i < dsa_packed.num_seqs; ++i) {
            const k::DsaPackedSeqDesc& d = dsa_packed.seqs[i];
            if (d.length > 0 &&
                k::dsa_use_tp2_shard(tp, std::min(max_k, d.start_pos + d.length), dsa_tp_shard_)) {
                ++sharded_seqs;
            }
        }
        const bool packed_force_large = (sharded_seqs > 1);
        for (int i = 0; i < dsa_packed.num_seqs; ++i) {
            const k::DsaPackedSeqDesc& d = dsa_packed.seqs[i];
            if (d.length <= 0) continue;
            const std::int32_t seq_max = std::min(max_k, d.start_pos + d.length);
            const auto* q_ptr  = ws.idx_q_fp8 + static_cast<std::int64_t>(d.offset) * kIndexerQRows;
            const auto* w_ptr  = ws.idx_w_eff + static_cast<std::int64_t>(d.offset) * kIndexerHeads;
            auto* sel_ptr      = ws.dsa_selected + static_cast<std::int64_t>(d.offset) * kIndexerTopK;
            auto* cnt_ptr      = ws.dsa_counts + d.offset;
            if (k::dsa_use_tp2_shard(tp, seq_max, dsa_tp_shard_)) {
                run_sharded_single(q_ptr, w_ptr, positions + d.offset, d.length, seq_max,
                                   d.block_table, sel_ptr, cnt_ptr, packed_force_large);
            } else {
                k::dsa_indexer_score_topk(q_ptr, w_ptr, idx_cache, positions + d.offset, d.length,
                                          seq_max, ws.score_ws, ws.score_ws_bytes, sel_ptr, cnt_ptr,
                                          s, d.block_table);
            }
        }
        return;
    }

    if (batched) {
        constexpr std::int32_t kMaxLargeRows =
            static_cast<std::int32_t>(comm::kLargeSlotBytes / kRowPairBytes);
        if (!k::dsa_use_tp2_shard(tp, max_k, dsa_tp_shard_) || T_per_seq > kMaxLargeRows) {
            k::dsa_indexer_score_topk_batched(ws.idx_q_fp8, ws.idx_w_eff, idx_cache, positions,
                                              block_tables, max_pages_per_seq, B, T_per_seq, max_k,
                                              ws.score_ws, ws.score_ws_bytes, ws.dsa_selected,
                                              ws.dsa_counts, s);
            return;
        }
        const auto handle       = ctx_.comm->device_handle();
        const std::int32_t max_b = std::max<std::int32_t>(1, kLargeChunkRows / T_per_seq);
        const bool batch_multi  = (B > max_b);
        if (!batch_multi) {
            const std::int32_t rows  = B * T_per_seq;
            const std::size_t bytes  = static_cast<std::size_t>(rows) * kRowPairBytes;
            const std::uint32_t slot = pick_exchange_slot(small_slot, bytes, false);
            auto* tx_pairs           = handle.tx_buf_as<k::DsaScorePos>(slot);
            auto* rx_pairs           = handle.rx_buf_as<k::DsaScorePos>(slot);

            k::dsa_indexer_score_topk_sharded_batched(
                ws.idx_q_fp8, ws.idx_w_eff, idx_cache, positions, block_tables, max_pages_per_seq,
                B, T_per_seq, max_k, tp_rank, ws.score_ws, ws.score_ws_bytes, tx_pairs, s);
            comm::launch_tp2_exchange_bytes(s, handle, slot, tx_pairs, rx_pairs, bytes);

            const k::DsaScorePos* even_pairs = (tp_rank == 0) ? tx_pairs : rx_pairs;
            const k::DsaScorePos* odd_pairs  = (tp_rank == 0) ? rx_pairs : tx_pairs;
            k::dsa_indexer_merge_topk_pairs(even_pairs, odd_pairs, positions, rows,
                                            ws.dsa_selected, ws.dsa_counts, s);
            return;
        }

        const std::uint32_t s0      = pick_exchange_slot(small_slot, kRowPairBytes, true);
        const std::uint32_t s2      = pick_exchange_slot(small_slot, kRowPairBytes, true);
        const std::uint32_t ring[3] = {s0, comm::kDsaPrefillExchangeSlot, s2};

        std::int32_t prev_b_cnt = std::min<std::int32_t>(B, max_b);
        std::int32_t prev_row0  = 0;
        std::int32_t prev_rows  = prev_b_cnt * T_per_seq;
        std::size_t prev_bytes  = static_cast<std::size_t>(prev_rows) * kRowPairBytes;
        std::uint32_t prev_slot = ring[0];
        auto* prev_tx           = handle.tx_buf_as<k::DsaScorePos>(prev_slot);
        auto* prev_rx           = handle.rx_buf_as<k::DsaScorePos>(prev_slot);

        k::dsa_indexer_score_topk_sharded_batched(
            ws.idx_q_fp8, ws.idx_w_eff, idx_cache, positions, block_tables, max_pages_per_seq,
            prev_b_cnt, T_per_seq, max_k, tp_rank, ws.score_ws, ws.score_ws_bytes, prev_tx, s);
        comm::launch_tp2_exchange_publish(s, handle, prev_slot, prev_tx, prev_bytes);

        int ring_idx = 1;
        for (std::int32_t b0 = prev_b_cnt; b0 < B;) {
            const std::int32_t b_cnt = std::min<std::int32_t>(B - b0, max_b);
            const std::int32_t row0  = b0 * T_per_seq;
            const std::int32_t rows  = b_cnt * T_per_seq;
            const std::size_t bytes  = static_cast<std::size_t>(rows) * kRowPairBytes;
            const std::uint32_t slot = ring[ring_idx];
            ring_idx                 = (ring_idx == 2) ? 0 : (ring_idx + 1);
            auto* tx_pairs           = handle.tx_buf_as<k::DsaScorePos>(slot);
            auto* rx_pairs           = handle.rx_buf_as<k::DsaScorePos>(slot);

            k::dsa_indexer_score_topk_sharded_batched(
                ws.idx_q_fp8 + static_cast<std::int64_t>(row0) * kIndexerQRows,
                ws.idx_w_eff + static_cast<std::int64_t>(row0) * kIndexerHeads, idx_cache,
                positions + row0,
                block_tables + static_cast<std::int64_t>(b0) * max_pages_per_seq,
                max_pages_per_seq, b_cnt, T_per_seq, max_k, tp_rank, ws.score_ws,
                ws.score_ws_bytes, tx_pairs, s);

            comm::launch_tp2_exchange_wait(s, handle, prev_slot, prev_rx, prev_bytes);
            const k::DsaScorePos* even_pairs = (tp_rank == 0) ? prev_tx : prev_rx;
            const k::DsaScorePos* odd_pairs  = (tp_rank == 0) ? prev_rx : prev_tx;
            k::dsa_indexer_merge_topk_pairs(
                even_pairs, odd_pairs, positions + prev_row0, prev_rows,
                ws.dsa_selected + static_cast<std::int64_t>(prev_row0) * kIndexerTopK,
                ws.dsa_counts + prev_row0, s);

            comm::launch_tp2_exchange_publish(s, handle, slot, tx_pairs, bytes);
            prev_row0  = row0;
            prev_rows  = rows;
            prev_bytes = bytes;
            prev_slot  = slot;
            prev_tx    = tx_pairs;
            prev_rx    = rx_pairs;
            b0 += b_cnt;
        }

        comm::launch_tp2_exchange_wait(s, handle, prev_slot, prev_rx, prev_bytes);
        const k::DsaScorePos* even_pairs = (tp_rank == 0) ? prev_tx : prev_rx;
        const k::DsaScorePos* odd_pairs  = (tp_rank == 0) ? prev_rx : prev_tx;
        k::dsa_indexer_merge_topk_pairs(
            even_pairs, odd_pairs, positions + prev_row0, prev_rows,
            ws.dsa_selected + static_cast<std::int64_t>(prev_row0) * kIndexerTopK,
            ws.dsa_counts + prev_row0, s);
        if (prev_slot == s0) {
            (void)pick_exchange_slot(small_slot, kRowPairBytes, true);
        }
        return;
    }

    if (k::dsa_use_tp2_shard(tp, max_k, dsa_tp_shard_)) {
        run_sharded_single(ws.idx_q_fp8, ws.idx_w_eff, positions, T, max_k, block_table,
                           ws.dsa_selected, ws.dsa_counts, false, tree);
    } else {
        k::dsa_indexer_score_topk(ws.idx_q_fp8, ws.idx_w_eff, idx_cache, positions, T, max_k,
                                  ws.score_ws, ws.score_ws_bytes, ws.dsa_selected, ws.dsa_counts, s,
                                  block_table, tree);
    }
}

void Forward::run_dsa(const DsaWeights& w, std::int32_t cache_idx, std::int32_t slot_id,
                      const __nv_bfloat16* x_in, __nv_bfloat16* out_buf, const StepIo& io,
                      cudaStream_t s, __nv_bfloat16* defer_ar_dst, bool prequant_a,
                      bool reuse_selected_from_prev, std::uint32_t* defer_ar_slot_out,
                      std::size_t defer_ar_elems, bool use_mtp_cached_nvfp4,
                      bool sp_precomputed_qkv_idx) {
    Workspace& ws              = *ctx_.ws;
    const auto& st             = ctx_.state->dsa(cache_idx);
    const std::int32_t T       = io.T;
    const std::int32_t tp      = ctx_.tp_size;
    const std::int32_t q_heads = kDsaHeads / tp;
    const std::int32_t q_dim   = q_heads * kDsaHeadDim;
    const std::int32_t max_k   = (io.last_position >= 0)
                                     ? std::min<std::int32_t>(ctx_.state->capacity(),
                                                              std::max<std::int32_t>(1, io.last_position + 1))
                                     : ctx_.state->capacity();
    const bool need_sparse     = (max_k > kIndexerTopK);
    const bool run_indexer     = need_sparse && !reuse_selected_from_prev;
    ++(need_sparse ? paths_.dsa_sparse : paths_.dsa_dense);

    auto dsa_dense = [&](const __nv_bfloat16* x, const DenseWeight& dw,
                         const k::LinearEpilogueParams& ep) {
        if (use_mtp_cached_nvfp4 && mtp_cached_nvfp4_enabled() && dw.is_nvfp4() &&
            dw.reads_lowbit(T) && T <= kDraftLowbitMaxT && ep.head_tiles == nullptr &&
            (ep.kind == k::LinearEpilogue::StoreBf16 ||
             ep.kind == k::LinearEpilogue::ClampedRelu2)) {
            ++paths_.dense_nvfp4;
            k::mtp_nvfp4_cached_gemv(x, T, dw.nvfp4, ep, s);
            return;
        }
        dense(x, T, dw, ep, s);
    };

    // 1. QKV projection + Lightning indexer projections (reordered before append so KV append +
    //    indexer prepare fuse into a single kernel launch!). In SP prefill these are precomputed
    //    and overlapped with AG_MX8/AuxExchange prior to entering run_dsa.
    if (!sp_precomputed_qkv_idx) {
        if (prequant_a && x_in == ws.norm_a && reads_prequantized(w.qkv, T)) {
            const auto qkv_ep = k::linear_store_bf16(ws.dsa_qkv);
            if (reads_prequantized_e2m3(w.qkv, T)) {
                ++paths_.dense_e2m3;
                k::linear_e2m3_prequantized(ws.norm_a_q, ws.norm_a_s, T, w.qkv.e2m3, qkv_ep, s);
            } else {
                ++paths_.dense_mxfp8;
                if (coalesced_mma_enabled() &&
                    k::can_dispatch_coalesced_mma_mxfp8(T, w.qkv.mxfp8, qkv_ep)) {
                    k::linear_mxfp8_coalesced_mma(ws.norm_a_q, ws.norm_a_s, T, w.qkv.mxfp8, qkv_ep, s);
                } else {
                    k::linear_mxfp8_prequantized(ws.norm_a_q, ws.norm_a_s, T, w.qkv.mxfp8, qkv_ep, s);
                }
            }
        } else {
            dsa_dense(x_in, w.qkv, k::linear_store_bf16(ws.dsa_qkv));
        }

        dense_bf16(x_in, T, w.idx_kw, k::linear_store_bf16(ws.idx_kw), s);
        if (run_indexer) {
            std::uint8_t* q_codes  = nullptr;
            std::uint8_t* q_scales = nullptr;
            if (prequant_a && reads_prequantized(w.idx_wq_b, T) &&
                split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, T, kHidden, q_codes, q_scales)) {
                k::dsa_layernorm_3072_mxfp8(x_in, w.idx_q_norm_w.data, w.idx_q_norm_b.data, T, q_codes,
                                            q_scales, s);
                const auto idx_ep = k::linear_store_bf16(ws.idx_q);
                if (reads_prequantized_e2m3(w.idx_wq_b, T)) {
                    ++paths_.dense_e2m3;
                    k::linear_e2m3_prequantized(q_codes, q_scales, T, w.idx_wq_b.e2m3, idx_ep, s);
                } else {
                    ++paths_.dense_mxfp8;
                    if (coalesced_mma_enabled() &&
                        k::can_dispatch_coalesced_mma_mxfp8(T, w.idx_wq_b.mxfp8, idx_ep)) {
                        k::linear_mxfp8_coalesced_mma(q_codes, q_scales, T, w.idx_wq_b.mxfp8, idx_ep, s);
                    } else {
                        k::linear_mxfp8_prequantized(q_codes, q_scales, T, w.idx_wq_b.mxfp8, idx_ep, s);
                    }
                }
            } else {
                k::dsa_layernorm_3072(x_in, w.idx_q_norm_w.data, w.idx_q_norm_b.data, T, ws.idx_q_in, s);
                dense(ws.idx_q_in, T, w.idx_wq_b, k::linear_store_bf16(ws.idx_q), s);
            }
        }
    }

    const __nv_bfloat16* idx_q_ptr = run_indexer ? ws.idx_q : nullptr;
    std::uint8_t* idx_qfp8_ptr     = run_indexer ? ws.idx_q_fp8 : nullptr;
    float* idx_weff_ptr            = run_indexer ? ws.idx_w_eff : nullptr;

    if (io.packed) {
        k::dsa_kv_and_indexer_prepare_packed(st.kv, ws.dsa_qkv, q_dim, idx_q_ptr, ws.idx_kw,
                                             w.idx_k_norm_w.data, w.idx_k_norm_b.data,
                                             io.positions, io.dsa_packed, st.indexer, idx_qfp8_ptr,
                                             idx_weff_ptr, s);
    } else if (io.batched) {
        k::dsa_kv_and_indexer_prepare_batched(st.kv, ws.dsa_qkv, q_dim, idx_q_ptr, ws.idx_kw,
                                              w.idx_k_norm_w.data, w.idx_k_norm_b.data,
                                              io.positions, io.block_tables, io.max_pages_per_seq,
                                              io.B, io.T_per_seq, st.indexer, idx_qfp8_ptr,
                                              idx_weff_ptr, s);
    } else {
        k::dsa_kv_and_indexer_prepare(st.kv, ws.dsa_qkv, q_dim, idx_q_ptr, ws.idx_kw,
                                      w.idx_k_norm_w.data, w.idx_k_norm_b.data, io.positions, T,
                                      st.indexer, idx_qfp8_ptr, idx_weff_ptr, s, io.block_table);
    }

    // 2 + 3. Sparse Indexer Top-K + Sparse MQA Attention.
    // P3.2 (Query-Owned 16-Head Split-Q): TP=2 query-row sharded prefill on slot 130 (16 MiB split
    // into two disjoint <= 8 MiB halves: [0, half_q_bytes) for Q-heads on trailer 130, and
    // [half_q_bytes, 2 * half_q_bytes) for O-heads on trailer dsa_exchange_small_slot(cache_idx)):
    //   1. Pack peer's half of local 8 Q heads into tx(130)[0] & publish (hidden behind T/2 indexer!)
    //   2. Run streaming exact indexer on my T/2 rows -> ws.dsa_selected[my_row0]
    //   3. Wait Q-head trailer 130 (zero-copy RX via ld.global.cv in split-Q attention!)
    //   4. Run 16-head tc::attend<2> on my T/2 rows (HALF the KV traffic!), writing local 8 O heads
    //      to ws.dsa_attn_out[my_row0] and peer 8 O heads directly to tx(130)[half_q_bytes]
    //   5. Publish O-head sub-stripe, overlap w.wo on my T/2 rows, wait O-head trailer, CV-copy
    //      peer O-heads into ws.dsa_attn_out[peer_row0], and finish w.wo on peer T/2 rows!
    if (run_indexer && tp == 2 && q_heads == 8 && dsa_tp_shard_ && !io.packed && !io.batched &&
        io.tree == nullptr && T >= 256 && (T & 1) == 0 && max_k >= k::kDsaSplitQMinKeys) {
        const bool exact_prefill_pos  = (io.pass == Pass::Prefill && io.last_position >= 0);
        const std::int32_t pos0_est   = exact_prefill_pos ? (io.last_position + 1 - T) : -1;
        const std::int32_t dense_rows =
            (max_k >= T + kIndexerTopK)
                ? 0
                : ((exact_prefill_pos && pos0_est >= 0)
                       ? (std::clamp<std::int32_t>(kIndexerTopK - pos0_est, 0, T) & ~1)
                       : -1);
        const std::int32_t sparse_rows = (dense_rows >= 0) ? (T - dense_rows) : 0;
        const std::int32_t half_t      = sparse_rows >> 1;
        const std::size_t half_q_bytes = static_cast<std::size_t>(half_t) *
                                         static_cast<std::size_t>(q_dim) * sizeof(__nv_bfloat16);
        if (dense_rows >= 0 && sparse_rows >= 256 && (sparse_rows & 1) == 0 &&
            2u * half_q_bytes <= comm::kDsaPrefillSlotBytes &&
            (!sp_precomputed_qkv_idx || half_q_bytes <= comm::kSpAuxSlotOffset)) {
            const auto handle            = ctx_.comm->device_handle();
            const std::int32_t my_row0   = dense_rows + ((ctx_.tp_rank == 0) ? 0 : half_t);
            const std::int32_t peer_row0 = dense_rows + ((ctx_.tp_rank == 0) ? half_t : 0);
            const std::int32_t qkv_ld    = q_dim + 2 * kDsaKvDim;
            const std::uint32_t o_tr =
                static_cast<std::uint32_t>(dsa_exchange_small_slot(cache_idx));

            auto* tx_q = handle.tx_buf_as<__nv_bfloat16>(comm::kDsaPrefillExchangeSlot);
            auto* rx_q = handle.rx_buf_as<__nv_bfloat16>(comm::kDsaPrefillExchangeSlot);
            auto* tx_o = reinterpret_cast<__nv_bfloat16*>(
                handle.tx_buf_as<std::uint8_t>(comm::kDsaPrefillExchangeSlot) + half_q_bytes);
            auto* rx_o = reinterpret_cast<const __nv_bfloat16*>(
                handle.rx_buf_as<const std::uint8_t>(comm::kDsaPrefillExchangeSlot) + half_q_bytes);
            auto* my_sel = ws.dsa_selected + static_cast<std::int64_t>(my_row0) * kIndexerTopK;

            k::dsa_pack_q_heads(ws.dsa_qkv + static_cast<std::int64_t>(peer_row0) * qkv_ld,
                                q_heads, half_t, tx_q, s);
            comm::launch_tp2_exchange_publish(s, handle, comm::kDsaPrefillExchangeSlot, tx_q,
                                              half_q_bytes);

            if (dense_rows > 0) {
                k::dsa_attention(st.kv, ws.dsa_qkv, q_heads, io.positions, nullptr, nullptr,
                                 dense_rows, ws.attn_ws, ws.attn_ws_bytes, ws.dsa_attn_out, s,
                                 io.block_table);
            }
            k::dsa_indexer_score_topk(
                ws.idx_q_fp8 + static_cast<std::int64_t>(my_row0) * kIndexerQRows,
                ws.idx_w_eff + static_cast<std::int64_t>(my_row0) * kIndexerHeads, st.indexer,
                io.positions + my_row0, half_t, max_k, ws.score_ws, ws.score_ws_bytes, my_sel,
                ws.dsa_counts + my_row0, s, io.block_table);

            comm::launch_tp2_exchange_wait(s, handle, comm::kDsaPrefillExchangeSlot, rx_q,
                                           half_q_bytes);

            k::dsa_attention_prefill_splitq_16h(
                st.kv, ws.dsa_qkv + static_cast<std::int64_t>(my_row0) * qkv_ld, rx_q,
                io.positions + my_row0, my_sel, ws.dsa_counts + my_row0, half_t,
                ws.dsa_attn_out + static_cast<std::int64_t>(my_row0) * q_dim, tx_o, s,
                io.block_table, /*peer_q_cv=*/true);

            comm::launch_tp2_signal_stripes_range(
                s, handle, comm::kDsaPrefillExchangeSlot,
                static_cast<std::uint32_t>(half_q_bytes), 1u,
                static_cast<std::uint32_t>(half_q_bytes),
                static_cast<std::uint32_t>(half_q_bytes), o_tr);

            std::uint32_t ar_slot   = 0u;
            __nv_bfloat16* proj_dst = nullptr;
            bool do_ar              = false;
            if (defer_ar_slot_out != nullptr) {
                ar_slot            = pick_ar_slot(slot_id, defer_ar_elems);
                *defer_ar_slot_out = ar_slot;
                proj_dst           = handle.tx_buf_as<__nv_bfloat16>(ar_slot);
            } else if (defer_ar_dst != nullptr) {
                proj_dst = defer_ar_dst;
            } else {
                ar_slot  = pick_ar_slot(slot_id, static_cast<std::size_t>(T) * kHidden);
                proj_dst = handle.tx_buf_as<__nv_bfloat16>(ar_slot);
                do_ar    = true;
            }

            if (dense_rows > 0 && my_row0 == dense_rows) {
                dense(ws.dsa_attn_out, dense_rows + half_t, w.wo, k::linear_store_bf16(proj_dst), s);
            } else {
                if (dense_rows > 0) {
                    dense(ws.dsa_attn_out, dense_rows, w.wo, k::linear_store_bf16(proj_dst), s);
                }
                dense(ws.dsa_attn_out + static_cast<std::int64_t>(my_row0) * q_dim, half_t, w.wo,
                      k::linear_store_bf16(proj_dst + static_cast<std::int64_t>(my_row0) * kHidden),
                      s);
            }

            comm::launch_tp2_wait_stripe(s, handle, o_tr, /*seq_back_offset=*/0u,
                                         static_cast<std::uint32_t>(half_q_bytes));
            k::dsa_copy_rx_cv(rx_o,
                              ws.dsa_attn_out + static_cast<std::int64_t>(peer_row0) * q_dim,
                              half_q_bytes, s);

            dense(ws.dsa_attn_out + static_cast<std::int64_t>(peer_row0) * q_dim, half_t, w.wo,
                  k::linear_store_bf16(proj_dst + static_cast<std::int64_t>(peer_row0) * kHidden),
                  s);

            if (do_ar) {
                allreduce_bf16(ar_slot, proj_dst, out_buf, static_cast<std::size_t>(T) * kHidden, s);
            }
            return;
        }
    }

    if (run_indexer) {
        run_dsa_score_topk(cache_idx, st.indexer, io.positions, T, max_k, io.block_table,
                           io.batched, io.B, io.T_per_seq, io.block_tables,
                           io.max_pages_per_seq, io.packed, io.dsa_packed, s, io.tree);
    } else if (need_sparse && reuse_selected_from_prev) {
        if (io.tree != nullptr) {
            k::dsa_indexer_reuse_update_tree(io.positions, T, io.tree, ws.dsa_selected,
                                             ws.dsa_counts, s, ws.idx_q_fp8, ws.idx_w_eff,
                                             &st.indexer, io.block_table, 1);
        } else {
            k::dsa_indexer_reuse_update(io.positions, T, ws.dsa_selected, ws.dsa_counts, s,
                                        ws.idx_q_fp8, ws.idx_w_eff, &st.indexer,
                                        io.batched ? io.block_tables : io.block_table,
                                        io.batched ? io.max_pages_per_seq : 0,
                                        io.batched ? io.T_per_seq : 1, io.batched ? io.B : 1);
        }
    }

    if (io.packed) {
        k::dsa_attention_packed(st.kv, ws.dsa_qkv, q_heads, io.positions, ws.dsa_selected,
                                ws.dsa_counts, io.dsa_packed, ws.attn_ws, ws.attn_ws_bytes,
                                ws.dsa_attn_out, s);
    } else if (io.batched) {
        k::dsa_attention_batched(st.kv, ws.dsa_qkv, q_heads, io.positions, ws.dsa_selected,
                                 ws.dsa_counts, io.block_tables, io.max_pages_per_seq, io.B,
                                 io.T_per_seq, ws.attn_ws, ws.attn_ws_bytes, ws.dsa_attn_out, s);
    } else if (io.tree != nullptr) {
        k::dsa_attention_tree(st.kv, ws.dsa_qkv, q_heads, io.positions, ws.dsa_selected,
                              ws.dsa_counts, T, io.tree, ws.attn_ws, ws.attn_ws_bytes,
                              ws.dsa_attn_out, s, io.block_table);
    } else {
        k::dsa_attention(st.kv, ws.dsa_qkv, q_heads, io.positions, ws.dsa_selected, ws.dsa_counts,
                         T, ws.attn_ws, ws.attn_ws_bytes, ws.dsa_attn_out, s, io.block_table);
    }

    if (defer_ar_slot_out != nullptr && tp > 1) {
        // Allocate the mixer AllReduce slot AFTER any TP=2 sharded DSA top-K exchanges so
        // large-slot alternation (128/129) strictly matches GPU stream execution order!
        const std::uint32_t ar_slot = pick_ar_slot(slot_id, defer_ar_elems);
        *defer_ar_slot_out          = ar_slot;
        __nv_bfloat16* proj_dst     = ctx_.comm->device_handle().tx_buf_as<__nv_bfloat16>(ar_slot);
        dsa_dense(ws.dsa_attn_out, w.wo, k::linear_store_bf16(proj_dst));
        return;
    }
    if (defer_ar_dst != nullptr) {
        dsa_dense(ws.dsa_attn_out, w.wo, k::linear_store_bf16(defer_ar_dst));
        return;
    }
    const std::uint32_t ar_slot =
        (tp > 1) ? pick_ar_slot(slot_id, static_cast<std::size_t>(T) * kHidden) : 0u;
    __nv_bfloat16* proj_dst =
        (tp > 1) ? ctx_.comm->device_handle().tx_buf_as<__nv_bfloat16>(ar_slot) : out_buf;
    dsa_dense(ws.dsa_attn_out, w.wo, k::linear_store_bf16(proj_dst));
    allreduce_bf16(ar_slot, proj_dst, out_buf, static_cast<std::size_t>(T) * kHidden, s);
}

void Forward::run_moe_routed_partial(const MoeWeights& w, const __nv_bfloat16* shortcut_in,
                                     __nv_bfloat16* lat_partial_dst, std::int32_t T, Pass pass,
                                     cudaStream_t s, const std::int32_t* row_positions) {
    Workspace& ws = *ctx_.ws;
    if (coalesced_mma_enabled() && k::can_dispatch_coalesced_gate_down(T, w.gate, w.down_proj)) {
        k::linear_bf16_gate_down_coalesced_mma(shortcut_in, T, w.gate, w.down_proj, ws.router,
                                               ws.h_lat, s);
    } else {
        k::linear_bf16_gate_down(shortcut_in, T, w.gate, w.down_proj, ws.router, ws.h_lat,
                                 ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s);
    }

    (void)pass;
    const bool use_decode = (T <= k::kMoeDecodeMaxTokens);
    if (use_decode) {
        ++paths_.moe_decode;
        const std::int32_t* mask_pos = moe_filler_mask_enabled() ? row_positions : nullptr;
        k::moe_route(ws.router, w.router_biases.data, T, ws.moe_decode.idx, ws.moe_decode.wts, s,
                     mask_pos);
        if (w.experts.has_v5_decode()) {
            k::moe_decode_fused_v5(ws.h_lat, T, w.experts, lat_partial_dst, ws.moe_decode, s);
        } else {
            if (T >= 2) k::moe_group_decode(ws.moe_decode.idx, T, ws.moe_decode, s);
            k::moe_up_decode(ws.h_lat, T, ws.moe_decode.idx, w.experts, ws.moe_decode.act, s,
                             &ws.moe_decode);
            k::moe_down_combine_decode(ws.moe_decode.act, T, ws.moe_decode.idx, ws.moe_decode.wts,
                                       w.experts, lat_partial_dst, s, &ws.moe_decode);
        }
    } else {
        ++paths_.moe_prefill;
        k::moe_prefill(ws.h_lat, ws.router, w.router_biases.data, T, w.experts, lat_partial_dst,
                       ws.moe_prefill, s);
    }
}

void Forward::run_moe_finish(const MoeWeights& w, std::int32_t slot_id,
                             const __nv_bfloat16* ffn_in, const __nv_bfloat16* y_lat,
                             __nv_bfloat16* combined_out, std::int32_t T, bool overlap,
                             cudaStream_t s, bool prequant_a, __nv_bfloat16* defer_ar_dst,
                             bool y_lat_already_normed, bool is_mtp) {
    Workspace& ws         = *ctx_.ws;
    const std::int32_t tp = ctx_.tp_size;

    std::uint32_t sh_slot     = 0;
    __nv_bfloat16* sh_partial = combined_out;
    if (defer_ar_dst != nullptr) {
        sh_partial = defer_ar_dst;
    } else if (tp > 1) {
        sh_slot    = pick_ar_slot(slot_id + 1, static_cast<std::size_t>(T) * kHidden);
        sh_partial = ctx_.comm->device_handle().tx_buf_as<__nv_bfloat16>(sh_slot);
    }

    std::uint8_t* h_codes  = nullptr;
    std::uint8_t* h_scales = nullptr;
    const bool fuse_shared_mx =
        prequant_a && ffn_in == ws.norm_a && reads_prequantized(w.shared_w1, T) &&
        reads_prequantized(w.shared_w2, T) &&
        split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, T, w.shared_w1.n, h_codes, h_scales);
    const bool fuse_w2_up =
        !fuse_shared_mx && T <= 8 && w.shared_w2.is_mxfp8() && !w.shared_w2.reads_lowbit(T);
    const bool fuse_e2m3_w2_up =
        !fuse_shared_mx && T <= 8 && w.shared_w2.is_e2m3() && w.shared_w2.reads_lowbit(T);
    const bool fuse_mtp_nvfp4_w2_up =
        is_mtp && mtp_cached_nvfp4_enabled() && T <= 8 && w.shared_w2.is_nvfp4() &&
        w.shared_w2.reads_lowbit(T) && w.shared_w2.n == w.up_proj.n &&
        (w.shared_w2.k & 31) == 0 && (w.up_proj.k & 31) == 0;

    auto run_shared_w1 = [&]() {
        if (fuse_shared_mx) {
            const auto ep1 = k::linear_clamped_relu2_mxfp8(h_codes, h_scales, kClampedRelu2Max);
            if (reads_prequantized_e2m3(w.shared_w1, T)) {
                ++paths_.dense_e2m3;
                k::linear_e2m3_prequantized(ws.norm_a_q, ws.norm_a_s, T, w.shared_w1.e2m3, ep1, s);
            } else {
                ++paths_.dense_mxfp8;
                if (coalesced_mma_enabled() &&
                    k::can_dispatch_coalesced_mma_mxfp8(T, w.shared_w1.mxfp8, ep1)) {
                    k::linear_mxfp8_coalesced_mma(ws.norm_a_q, ws.norm_a_s, T, w.shared_w1.mxfp8,
                                                  ep1, s);
                } else {
                    k::linear_mxfp8_prequantized(ws.norm_a_q, ws.norm_a_s, T, w.shared_w1.mxfp8,
                                                 ep1, s);
                }
            }
        } else if (prequant_a && ffn_in == ws.norm_a && reads_prequantized(w.shared_w1, T)) {
            const auto ep1 = k::linear_clamped_relu2(ws.ffn_h, kClampedRelu2Max);
            if (reads_prequantized_e2m3(w.shared_w1, T)) {
                ++paths_.dense_e2m3;
                k::linear_e2m3_prequantized(ws.norm_a_q, ws.norm_a_s, T, w.shared_w1.e2m3, ep1, s);
            } else {
                ++paths_.dense_mxfp8;
                k::linear_mxfp8_prequantized(ws.norm_a_q, ws.norm_a_s, T, w.shared_w1.mxfp8, ep1, s);
            }
        } else if (is_mtp && mtp_cached_nvfp4_enabled() && T <= kDraftLowbitMaxT &&
                   w.shared_w1.is_nvfp4() && w.shared_w1.reads_lowbit(T)) {
            ++paths_.dense_nvfp4;
            k::mtp_nvfp4_cached_gemv(ffn_in, T, w.shared_w1.nvfp4,
                                     k::linear_clamped_relu2(ws.ffn_h, kClampedRelu2Max), s);
        } else {
            dense(ffn_in, T, w.shared_w1, k::linear_clamped_relu2(ws.ffn_h, kClampedRelu2Max), s);
        }
    };

    auto run_shared_w2_and_up = [&](bool wait_join) {
        if (fuse_mtp_nvfp4_w2_up) {
            if (wait_join) CUDA_CHECK(cudaStreamWaitEvent(s, join_ev_, 0));
            ++paths_.dense_nvfp4;
            k::mtp_nvfp4_plus_bf16_gemv(ws.ffn_h, w.shared_w2.nvfp4, ws.y_lat_norm, w.up_proj, T,
                                        sh_partial, s);
            return;
        }
        if (fuse_e2m3_w2_up) {
            if (wait_join) CUDA_CHECK(cudaStreamWaitEvent(s, join_ev_, 0));
            ++paths_.dense_e2m3;
            k::linear_e2m3_plus_bf16(ws.ffn_h, w.shared_w2.e2m3, ws.y_lat_norm, w.up_proj, T,
                                     sh_partial, ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s);
            return;
        }
        if (fuse_w2_up) {
            if (wait_join) CUDA_CHECK(cudaStreamWaitEvent(s, join_ev_, 0));
            ++paths_.dense_mxfp8;
            k::linear_mxfp8_plus_bf16(ws.ffn_h, w.shared_w2.mxfp8, ws.y_lat_norm, w.up_proj, T,
                                      sh_partial, ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s,
                                      ctx_.mxfp8_path);
            return;
        }
        if (fuse_shared_mx) {
            if (reads_prequantized_e2m3(w.shared_w2, T)) {
                if (k::can_dispatch_e2m3_plus_bf16_prequantized(T, w.shared_w2.e2m3, w.up_proj)) {
                    if (wait_join) CUDA_CHECK(cudaStreamWaitEvent(s, join_ev_, 0));
                    ++paths_.dense_e2m3;
                    k::linear_e2m3_plus_bf16_prequantized(h_codes, h_scales, w.shared_w2.e2m3,
                                                          ws.y_lat_norm, w.up_proj, T, sh_partial,
                                                          s);
                    return;
                }
                ++paths_.dense_e2m3;
                k::linear_e2m3_prequantized(h_codes, h_scales, T, w.shared_w2.e2m3,
                                            k::linear_store_bf16(sh_partial), s);
            } else {
                if (coalesced_mma_enabled() &&
                    k::can_dispatch_coalesced_w2_plus_up(T, w.shared_w2.mxfp8, w.up_proj)) {
                    if (wait_join) CUDA_CHECK(cudaStreamWaitEvent(s, join_ev_, 0));
                    ++paths_.dense_mxfp8;
                    k::linear_mxfp8_plus_bf16_coalesced_mma(h_codes, h_scales, w.shared_w2.mxfp8,
                                                            ws.y_lat_norm, w.up_proj, T, sh_partial,
                                                            s);
                    return;
                }
                ++paths_.dense_mxfp8;
                const auto ep2 = k::linear_store_bf16(sh_partial);
                if (coalesced_mma_enabled() &&
                    k::can_dispatch_coalesced_mma_mxfp8(T, w.shared_w2.mxfp8, ep2)) {
                    k::linear_mxfp8_coalesced_mma(h_codes, h_scales, T, w.shared_w2.mxfp8, ep2, s);
                } else {
                    k::linear_mxfp8_prequantized(h_codes, h_scales, T, w.shared_w2.mxfp8, ep2, s);
                }
            }
        } else {
            dense(ws.ffn_h, T, w.shared_w2, k::linear_store_bf16(sh_partial), s);
        }
        if (wait_join) CUDA_CHECK(cudaStreamWaitEvent(s, join_ev_, 0));
        // Column-sharded up_proj [3072, 768/tp] adds directly into sh_partial before AllReduce!
        dense_bf16(ws.y_lat_norm, T, w.up_proj, k::linear_add_bf16(sh_partial), s);
    };

    if (!y_lat_already_normed && overlap && ctx_.aux_stream != nullptr && fork_ev_ != nullptr &&
        join_ev_ != nullptr) {
        // Overlap latent RMSNorm (writes this rank's contiguous 768/tp slice) with shared_w1!
        CUDA_CHECK(cudaEventRecord(fork_ev_, s));
        CUDA_CHECK(cudaStreamWaitEvent(ctx_.aux_stream, fork_ev_, 0));
        k::moe_latent_rms_norm(y_lat, w.latent_norm.data, T, ws.y_lat_norm, ctx_.aux_stream, tp,
                               ctx_.tp_rank);
        CUDA_CHECK(cudaEventRecord(join_ev_, ctx_.aux_stream));

        run_shared_w1();
        run_shared_w2_and_up(/*wait_join=*/true);
        if (defer_ar_dst == nullptr) {
            allreduce_bf16(sh_slot, sh_partial, combined_out, static_cast<std::size_t>(T) * kHidden,
                           s);
        }
        return;
    }

    if (!y_lat_already_normed) {
        k::moe_latent_rms_norm(y_lat, w.latent_norm.data, T, ws.y_lat_norm, s, tp, ctx_.tp_rank);
    }
    run_shared_w1();
    run_shared_w2_and_up(/*wait_join=*/false);
    if (defer_ar_dst == nullptr) {
        allreduce_bf16(sh_slot, sh_partial, combined_out, static_cast<std::size_t>(T) * kHidden, s);
    }
}

bool Forward::can_sp_prefill(const StepIo& io, bool prequant_a) const noexcept {
    if (!sp_prefill_ || !sp_weights_ready_ || ctx_.tp_size != 2 || ctx_.comm == nullptr) {
        return false;
    }
    if (io.pass != Pass::Prefill || !prequant_a || io.tree != nullptr || io.batched) return false;
    if (prefill_ar_wire_mode() != comm::PrefillArWireMode::Bf16) return false;
    if (!ctx_.weights->has_eagle3_fusion() && io.slice_eagle_taps != nullptr) return false;

    const std::int32_t T = io.T;
    if (T < 512 || (T & 1) != 0) return false;
    const std::int32_t T_own = T >> 1;

    // Verify all SP slot 130 / small-slot / large-slot capacities.
    if (static_cast<std::size_t>(T_own) * comm::kSpMx8RowBytes > comm::kSpAuxSlotOffset) {
        return false;
    }
    std::uint32_t db_beta_off = 0u;
    std::uint32_t db_bytes    = 0u;
    comm::sp_db_exchange_layout(T_own, db_beta_off, db_bytes);
    if (db_bytes > comm::kSmallSlotBytes) return false;

    // Worst-case Region B AuxExchange: DSA [idx_kw | idx_q] + MoE [h_lat | idx | wts] + 5x 256B align.
    const std::size_t max_aux_bytes =
        static_cast<std::size_t>(T_own) *
            (static_cast<std::size_t>(kIndexerKwRows + kIndexerQRows + kExpertLatent) *
                 sizeof(__nv_bfloat16) +
             static_cast<std::size_t>(kTopK) * (sizeof(std::int32_t) + sizeof(float))) +
        5u * 256u;
    if (max_aux_bytes > comm::kDsaPrefillSlotBytes - comm::kSpAuxSlotOffset) return false;

    const std::size_t packed_ar_bytes =
        static_cast<std::size_t>(T) * (kHidden + kExpertLatent) * sizeof(__nv_bfloat16);
    if (packed_ar_bytes > comm::kLargeSlotBytes) return false;

    // Verify MXFP8 scratch fits for GDP wo, Dense FFN tile, MoE shared_w1 tile, and DSA idx_wq_b.
    const Workspace& ws         = *ctx_.ws;
    std::uint8_t* c             = nullptr;
    std::uint8_t* s_ptr         = nullptr;
    const std::int32_t ffn_tile = T_own - (T_own >> 1);
    if (!split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, T, kGdpOutDim / 2, c, s_ptr) ||
        !split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, ffn_tile, kDenseFfnInter / 2, c,
                             s_ptr) ||
        !split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, ffn_tile, kSharedInter / 2, c,
                             s_ptr) ||
        !split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, T_own, kHidden, c, s_ptr)) {
        return false;
    }

    // Ensure no trunk weight routes to lowbit decode copy at any SP tile width (including floor half).
    const std::int32_t min_tile = T_own >> 1;
    for (int b = 0; b < kLayers; ++b) {
        const auto& L = ctx_.weights->layer(b);
        if (!L.spec.is_dsa) {
            if (L.gdp.wqkv_gate.reads_lowbit(T_own) || L.gdp.wo.reads_lowbit(min_tile)) return false;
        } else {
            if (L.dsa.qkv.reads_lowbit(T_own) || L.dsa.wo.reads_lowbit(T) ||
                L.dsa.idx_wq_b.reads_lowbit(T_own)) {
                return false;
            }
        }
        if (L.spec.ffn_kind == FfnKind::Dense &&
            (L.dense_ffn.w1.reads_lowbit(min_tile) || L.dense_ffn.w2.reads_lowbit(min_tile))) {
            return false;
        }
        if (L.spec.ffn_kind == FfnKind::Moe &&
            (L.moe.shared_w1.reads_lowbit(min_tile) || L.moe.shared_w2.reads_lowbit(min_tile))) {
            return false;
        }
    }
    return true;
}

void Forward::run_trunk_sp_prefill(const StepIo& io, cudaStream_t s, const k::HeadTiles* tiles) {
    Workspace& ws                = *ctx_.ws;
    ModelState& st               = *ctx_.state;
    const std::int32_t T         = io.T;
    const std::int32_t T_own     = T >> 1;
    constexpr std::int32_t tp    = 2;
    const std::int32_t my_row0   = (ctx_.tp_rank == 0) ? 0 : T_own;
    const std::int32_t peer_row0 = (ctx_.tp_rank == 0) ? T_own : 0;
    const auto& handle           = ctx_.comm->device_handle();
    const std::int32_t b_begin   = io.block_begin;
    const std::int32_t b_end     = io.block_end;
    __nv_bfloat16* const X_buf   = io.slice_X ? io.slice_X : ws.X;

    constexpr std::uint32_t kRowBf16Bytes =
        static_cast<std::uint32_t>(kHidden * sizeof(__nv_bfloat16));
    const std::size_t mixer_elems   = static_cast<std::size_t>(T) * kHidden;
    const std::uint32_t mixer_bytes = static_cast<std::uint32_t>(mixer_elems * sizeof(__nv_bfloat16));
    const std::uint32_t own_rs_bytes = static_cast<std::uint32_t>(T_own) * kRowBf16Bytes;
    const std::uint32_t lat_bytes =
        static_cast<std::uint32_t>(static_cast<std::size_t>(T) * kExpertLatent * sizeof(__nv_bfloat16));

    // Monotonic host mirror of GPU d_ar_seq increments within SP collectives so seq_back is exact.
    std::uint64_t sp_seq = 0ull;
    bool ag_alt          = false;
    auto next_ag_pair    = [&]() noexcept -> std::pair<std::uint32_t, std::uint32_t> {
        const bool cur = ag_alt;
        ag_alt         = !ag_alt;
        return {comm::sp_ag_trailer_slot(cur), comm::sp_aux_trailer_slot(cur)};
    };

    const bool eagle3       = ctx_.weights->has_eagle3_fusion();
    const bool capture_taps = eagle3 || (io.slice_eagle_taps != nullptr);
    auto eagle_tap_ptr      = [&](int ti) noexcept -> __nv_bfloat16* {
        if (io.slice_eagle_taps != nullptr && io.slice_eagle_taps[ti] != nullptr) {
            return io.slice_eagle_taps[ti];
        }
        return ws.eagle_taps[static_cast<std::size_t>(ti)];
    };

    auto sp_block_entry_reads = [&](std::int32_t b, comm::WideResReadSpec& r1,
                                    comm::WideResReadSpec& r2) {
        const auto& B = ctx_.weights->layer(b);
        // Owned BF16 norm_a feeds owned GDP decay_beta, owned DSA idx_kw/idx_q, and EAGLE-3 taps.
        r1 = comm::WideResReadSpec{B.attn_conn.read_logit.data, B.attn_norm.data, ws.norm_a,
                                   ws.norm_a_q, ws.norm_a_s, kRmsEps};
        if (B.spec.ffn_kind == FfnKind::Moe) {
            r2 = comm::WideResReadSpec{B.moe.shortcut_read_logit.data, B.moe.shortcut_norm.data,
                                       ws.norm_b, nullptr, nullptr, kRmsEps};
        } else {
            r2 = {};
        }
    };

    auto run_mxfp8_preq = [&](const std::uint8_t* codes, const std::uint8_t* scales,
                              std::int32_t rows, const DenseWeight& dw,
                              const k::LinearEpilogueParams& ep) {
        ++paths_.dense_mxfp8;
        if (coalesced_mma_enabled() && k::can_dispatch_coalesced_mma_mxfp8(rows, dw.mxfp8, ep)) {
            k::linear_mxfp8_coalesced_mma(codes, scales, rows, dw.mxfp8, ep, s);
        } else {
            k::linear_mxfp8_prequantized(codes, scales, rows, dw.mxfp8, ep, s);
        }
    };

    auto run_owned_moe_prep = [&](const MoeWeights& mw, comm::SpAuxPlan& aux_plan) {
        const __nv_bfloat16* nb_own = ws.norm_b + static_cast<std::size_t>(my_row0) * kHidden;
        __nv_bfloat16* h_lat_own    = ws.h_lat + static_cast<std::size_t>(my_row0) * kExpertLatent;
        __nv_bfloat16* h_lat_peer   = ws.h_lat + static_cast<std::size_t>(peer_row0) * kExpertLatent;
        std::int32_t* idx_own       = ws.moe_prefill.idx + static_cast<std::size_t>(my_row0) * kTopK;
        std::int32_t* idx_peer      = ws.moe_prefill.idx + static_cast<std::size_t>(peer_row0) * kTopK;
        float* wts_own              = ws.moe_prefill.wts + static_cast<std::size_t>(my_row0) * kTopK;
        float* wts_peer             = ws.moe_prefill.wts + static_cast<std::size_t>(peer_row0) * kTopK;

        if (coalesced_mma_enabled() &&
            k::can_dispatch_coalesced_gate_down(T_own, mw.gate, mw.down_proj)) {
            k::linear_bf16_gate_down_coalesced_mma(nb_own, T_own, mw.gate, mw.down_proj, ws.router,
                                                   h_lat_own, s);
        } else {
            k::linear_bf16_gate_down(nb_own, T_own, mw.gate, mw.down_proj, ws.router, h_lat_own,
                                     ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s);
        }
        k::moe_route(ws.router, mw.router_biases.data, T_own, idx_own, wts_own, s);

        aux_plan.add(h_lat_own, h_lat_peer,
                     static_cast<std::uint32_t>(T_own) * kExpertLatent * sizeof(__nv_bfloat16));
        aux_plan.add(idx_own, idx_peer,
                     static_cast<std::uint32_t>(T_own) * kTopK * sizeof(std::int32_t));
        aux_plan.add(wts_own, wts_peer,
                     static_cast<std::uint32_t>(T_own) * kTopK * sizeof(float));
    };

    // 1. Block 0 entry: owned-row embed gather (+ vision scatter if present).
    if (b_begin == 0) {
        k::wide_res_embed_gather(
            ctx_.weights->embedding().device, io.tokens + my_row0, T_own,
            X_buf + static_cast<std::size_t>(my_row0) * kStreams * kHidden, nullptr, s);
        if (io.vision_count > 0 && io.vision_embeds && io.vision_chunk_pos) {
            k::wide_res_vision_scatter(io.vision_embeds, io.vision_chunk_pos, io.vision_count,
                                       X_buf, s);
        }
    }

    // Initial owned read for b_begin + publish AG_MX8 in slot 130 Region A.
    comm::WideResReadSpec entry_r1{}, entry_r2{};
    sp_block_entry_reads(b_begin, entry_r1, entry_r2);
    auto [cur_ag_tr, cur_aux_tr] = next_ag_pair();
    comm::launch_tp2_sp_owner_wide_res(s, handle, comm::SpWideResMode::ReadOnly, 0u, X_buf, my_row0,
                                       T_own, {}, entry_r1, entry_r2, nullptr, nullptr, nullptr, 0u,
                                       cur_ag_tr);
    ++sp_seq;
    std::uint64_t ag_pub_seq = sp_seq;

    std::uint32_t db_beta_off = 0u;
    std::uint32_t db_bytes    = 0u;
    comm::sp_db_exchange_layout(T_own, db_beta_off, db_bytes);

    // 2. Decoder blocks [b_begin, b_end).
    for (std::int32_t b = b_begin; b < b_end; ++b) {
        const auto& L             = ctx_.weights->layer(b);
        const bool is_slice_pause = (b + 1 == b_end && b_end < kLayers);
        const bool is_moe         = (L.spec.ffn_kind == FfnKind::Moe);
        const std::size_t ar_elems =
            is_moe ? (static_cast<std::size_t>(T) * (kHidden + kExpertLatent)) : mixer_elems;
        const std::int32_t mixer_small_slot =
            static_cast<std::int32_t>(comm::trunk_mixer_slot(static_cast<std::uint32_t>(b)));
        const comm::WideResWriteSpec attn_ws{L.attn_conn.write_logit.data,
                                             L.attn_conn.retention_logit.data, kWideResMaxForget};

        if (capture_taps) {
            for (int ti = 0; ti < kEagle3Taps; ++ti) {
                if (b == kEagle3TapLayers[static_cast<std::size_t>(ti)]) {
                    __nv_bfloat16* dst = eagle_tap_ptr(ti);
                    if (dst != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            dst + static_cast<std::size_t>(my_row0) * kHidden,
                            ws.norm_a + static_cast<std::size_t>(my_row0) * kHidden,
                            static_cast<std::size_t>(T_own) * kHidden * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, s));
                    }
                }
            }
        }

        std::uint32_t mixer_slot       = 0u;
        comm::SpWaitStripe mix_waits[2]{};
        std::uint32_t num_mix_waits    = 0u;
        std::uint64_t ylat_pub_seq     = 0ull;

        if (!L.spec.is_dsa) {
            const auto& w          = L.gdp;
            const std::int32_t gi  = L.spec.gdp_idx;
            const std::uint32_t db_slot =
                comm::trunk_mixer_slot(static_cast<std::uint32_t>(b));

            // Overlap owned decay_beta (self + peer) and optional owned MoE prep behind AG_MX8.
            const __nv_bfloat16* na_own = ws.norm_a + static_cast<std::size_t>(my_row0) * kHidden;
            auto* db_tx_u8              = handle.tx_buf_as<std::uint8_t>(db_slot);
            auto* tx_g                  = reinterpret_cast<float*>(db_tx_u8);
            auto* tx_beta               = reinterpret_cast<float*>(db_tx_u8 + db_beta_off);

            k::gdp_decay_beta_gating_prefill(
                na_own, w.w_decay_beta.data, w.A_log.data, w.dt_bias.data,
                ws.gdp_g + static_cast<std::size_t>(my_row0) * 12u,
                ws.gdp_beta + static_cast<std::size_t>(my_row0) * 36u, T_own, w.w_decay_beta.k, s,
                tp);
            k::gdp_decay_beta_gating_prefill(
                na_own, w.w_decay_beta_peer.data, w.A_log_peer.data, w.dt_bias_peer.data, tx_g,
                tx_beta, T_own, w.w_decay_beta_peer.k, s, tp);
            comm::launch_tp2_signal_stripes_range(s, handle, db_slot, 0u, 1u, db_bytes, db_bytes,
                                                  db_slot);
            ++sp_seq;
            const std::uint64_t db_pub_seq = sp_seq;

            comm::SpAuxPlan aux_plan{};
            std::uint64_t aux_pub_seq = 0ull;
            if (is_moe) {
                run_owned_moe_prep(L.moe, aux_plan);
                comm::launch_tp2_sp_aux_pack(s, handle, aux_plan);
                comm::launch_tp2_sp_aux_publish(s, handle, aux_plan, cur_aux_tr);
                ++sp_seq;
                aux_pub_seq = sp_seq;
            }

            // Sandwich wqkv_gate around AG_MX8: compute My half FIRST (0.79 ms hides AG_MX8 +
            // db_slot + AuxExchange 100% even with rank jitter!), then unpack AG_MX8 -> Peer half!
            const std::size_t qkvg_ld = static_cast<std::size_t>(kGdpQkvGateRows / tp);
            const auto mo             = static_cast<std::size_t>(my_row0);
            const auto po             = static_cast<std::size_t>(peer_row0);
            run_mxfp8_preq(ws.norm_a_q + mo * kHidden, ws.norm_a_s + mo * (kHidden >> 5), T_own,
                           w.wqkv_gate, k::linear_store_bf16(ws.gdp_qkv_gate + mo * qkvg_ld));

            comm::launch_tp2_sp_ag_mx8_wait_unpack(
                s, handle, cur_ag_tr, static_cast<std::uint32_t>(sp_seq - ag_pub_seq), peer_row0,
                T_own, ws.norm_a_q, ws.norm_a_s);

            run_mxfp8_preq(ws.norm_a_q + po * kHidden, ws.norm_a_s + po * (kHidden >> 5), T_own,
                           w.wqkv_gate, k::linear_store_bf16(ws.gdp_qkv_gate + po * qkvg_ld));

            comm::launch_tp2_sp_db_wait_unpack(
                s, handle, db_slot, static_cast<std::uint32_t>(sp_seq - db_pub_seq), peer_row0,
                T_own, ws.gdp_g, ws.gdp_beta);
            if (is_moe) {
                comm::launch_tp2_sp_aux_wait_unpack(
                    s, handle, aux_plan, cur_aux_tr,
                    static_cast<std::uint32_t>(sp_seq - aux_pub_seq));
            }

            // GDP fused conv + chunked WY + fused output norm -> MXFP8 wo_codes/wo_scales.
            std::uint8_t* wo_codes  = nullptr;
            std::uint8_t* wo_scales = nullptr;
            split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, T, kGdpOutDim / tp, wo_codes,
                                wo_scales);
            const std::size_t wo_used =
                align256(static_cast<std::size_t>(T) * static_cast<std::size_t>(kGdpOutDim / tp)) +
                align256(static_cast<std::size_t>(T) *
                         static_cast<std::size_t>((kGdpOutDim / tp) >> 5));
            void* wy_ws = (ws.linear_ws_bytes > wo_used)
                              ? static_cast<void*>(static_cast<std::uint8_t*>(ws.linear_ws) + wo_used)
                              : nullptr;
            const std::size_t wy_ws_bytes =
                (ws.linear_ws_bytes > wo_used) ? (ws.linear_ws_bytes - wo_used) : 0u;

            k::GdpPrefillFusedNorm fused_norm{};
            fused_norm.o_norm_w      = w.o_norm.data;
            fused_norm.out_mx_codes  = wo_codes;
            fused_norm.out_mx_scales = wo_scales;
            if (io.packed) {
                const k::GdpCheckpointPool* ckpt_pool_ptr =
                    (st.gdp_ckpt_slots() > 0) ? &st.gdp_ckpt_pool() : nullptr;
                k::gdp_prefill_fused_packed(ws.gdp_qkv_gate, w.conv.data, ws.gdp_g, ws.gdp_beta,
                                            st.gdp_pool(), gi, io.gdp_packed, ws.gdp_core, s, wy_ws,
                                            wy_ws_bytes, ws.gdp_conv_out, &fused_norm,
                                            ckpt_pool_ptr);
            } else {
                __nv_bfloat16* conv_dst = st.gdp_conv(gi, io.active_slot);
                float* rec_dst          = st.gdp_recurrent(gi, io.active_slot);
                k::GdpMidPassCheckpoint mid_ckpt{};
                if (io.gdp_ckpt_save_offset > 0 && io.gdp_ckpt_save_slot >= 0 &&
                    st.gdp_ckpt_slots() > 0) {
                    mid_ckpt.save_offset = io.gdp_ckpt_save_offset;
                    mid_ckpt.rec_bf16_out =
                        k::gdp_ckpt_recurrent_state(st.gdp_ckpt_pool(), io.gdp_ckpt_save_slot, gi);
                    mid_ckpt.conv_bf16_out =
                        k::gdp_ckpt_conv_state(st.gdp_ckpt_pool(), io.gdp_ckpt_save_slot, gi);
                }
                k::gdp_prefill_fused(ws.gdp_qkv_gate, w.conv.data, ws.gdp_g, ws.gdp_beta,
                                     io.cold_start ? nullptr : conv_dst, conv_dst,
                                     io.cold_start ? nullptr : rec_dst, rec_dst, ws.gdp_core, T, s,
                                     tp, wy_ws, wy_ws_bytes, ws.gdp_conv_out, &fused_norm,
                                     mid_ckpt.enabled() ? &mid_ckpt : nullptr);
            }

            mixer_slot        = pick_ar_slot(mixer_small_slot, ar_elems);
            __nv_bfloat16* tx = handle.tx_buf_as<__nv_bfloat16>(mixer_slot);

            if (is_moe) {
                run_mxfp8_preq(wo_codes, wo_scales, T, w.wo, k::linear_store_bf16(tx));
                const std::uint32_t tr_mix = comm::r1_trailer_mixer(mixer_slot);
                const std::uint32_t tr_lat = comm::r1_trailer_latent(mixer_slot);
                // Publish ONLY peer's owned half (12 MiB @ T=4096) while routed MoE executes.
                comm::launch_tp2_signal_stripes_range(
                    s, handle, mixer_slot, static_cast<std::uint32_t>(peer_row0) * kRowBf16Bytes,
                    1u, own_rs_bytes, own_rs_bytes, tr_mix);
                ++sp_seq;
                const std::uint64_t mix_rs_seq = sp_seq;

                ++paths_.moe_prefill;
                k::moe_prefill_prerouted(ws.h_lat, T, L.moe.experts, tx + mixer_elems,
                                         ws.moe_prefill, s);

                comm::launch_tp2_signal_stripes_range(s, handle, mixer_slot, mixer_bytes, 1u,
                                                      lat_bytes, lat_bytes, tr_lat);
                ++sp_seq;
                ylat_pub_seq = sp_seq;

                mix_waits[0]  = comm::SpWaitStripe{tr_mix,
                                                   static_cast<std::uint32_t>(sp_seq - mix_rs_seq),
                                                   own_rs_bytes};
                num_mix_waits = 1u;
            } else {
                // Non-MoE GDP wo: Peer-First 2-stripe RS on peer_row0, then local My half!
                const std::size_t wo_k     = static_cast<std::size_t>(kGdpOutDim / tp);
                const std::uint32_t tr_b   = comm::r2_geom_trailer_base(mixer_slot);
                const std::int32_t r0      = T_own >> 1;
                const std::int32_t r1      = T_own - r0;
                const std::int32_t p_off[2] = {peer_row0, peer_row0 + r0};
                const std::int32_t p_cnt[2] = {r0, r1};
                std::uint64_t rs_seq[2]{};

                for (int q = 0; q < 2; ++q) {
                    const auto ro = static_cast<std::size_t>(p_off[q]);
                    run_mxfp8_preq(wo_codes + ro * wo_k, wo_scales + ro * (wo_k >> 5), p_cnt[q],
                                   w.wo, k::linear_store_bf16(tx + ro * kHidden));
                    const std::uint32_t b_q =
                        static_cast<std::uint32_t>(p_cnt[q]) * kRowBf16Bytes;
                    comm::launch_tp2_signal_stripes_range(
                        s, handle, mixer_slot, static_cast<std::uint32_t>(p_off[q]) * kRowBf16Bytes,
                        1u, b_q, b_q, tr_b + static_cast<std::uint32_t>(q) * comm::kR2TrailerStride);
                    ++sp_seq;
                    rs_seq[q] = sp_seq;
                }

                // Local My half (no RDMA send; overlaps 100% with peer's RS!).
                const auto mo = static_cast<std::size_t>(my_row0);
                run_mxfp8_preq(wo_codes + mo * wo_k, wo_scales + mo * (wo_k >> 5), T_own, w.wo,
                               k::linear_store_bf16(tx + mo * kHidden));

                for (int q = 0; q < 2; ++q) {
                    mix_waits[q] = comm::SpWaitStripe{
                        tr_b + static_cast<std::uint32_t>(q) * comm::kR2TrailerStride,
                        static_cast<std::uint32_t>(sp_seq - rs_seq[q]),
                        static_cast<std::uint32_t>(p_cnt[q]) * kRowBf16Bytes};
                }
                num_mix_waits = 2u;
            }
        } else {
            // DSA block: compute owned idx_kw + optional idx_q + optional MoE prep behind AG_MX8,
            // wait/unpack AG_MX8 FIRST, THEN publish AuxExchange (two-sided barrier proving Region
            // A rx(130) is consumed before Split-Q Q-heads touch slot 130!), overlapped with dsa.qkv!
            const auto& w            = L.dsa;
            const std::int32_t max_k = (io.last_position >= 0)
                                           ? std::min<std::int32_t>(
                                                 st.capacity(),
                                                 std::max<std::int32_t>(1, io.last_position + 1))
                                           : st.capacity();
            const bool run_indexer   = (max_k > kIndexerTopK);
            const __nv_bfloat16* na_own = ws.norm_a + static_cast<std::size_t>(my_row0) * kHidden;

            comm::SpAuxPlan aux_plan{};
            __nv_bfloat16* kw_own  = ws.idx_kw + static_cast<std::size_t>(my_row0) * kIndexerKwRows;
            __nv_bfloat16* kw_peer = ws.idx_kw + static_cast<std::size_t>(peer_row0) * kIndexerKwRows;
            dense_bf16(na_own, T_own, w.idx_kw, k::linear_store_bf16(kw_own), s);
            aux_plan.add(kw_own, kw_peer,
                         static_cast<std::uint32_t>(T_own) * kIndexerKwRows * sizeof(__nv_bfloat16));

            if (run_indexer) {
                std::uint8_t* q_codes  = nullptr;
                std::uint8_t* q_scales = nullptr;
                split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, T_own, kHidden, q_codes,
                                    q_scales);
                __nv_bfloat16* iq_own =
                    ws.idx_q + static_cast<std::size_t>(my_row0) * kIndexerQRows;
                __nv_bfloat16* iq_peer =
                    ws.idx_q + static_cast<std::size_t>(peer_row0) * kIndexerQRows;
                k::dsa_layernorm_3072_mxfp8(na_own, w.idx_q_norm_w.data, w.idx_q_norm_b.data, T_own,
                                            q_codes, q_scales, s);
                run_mxfp8_preq(q_codes, q_scales, T_own, w.idx_wq_b, k::linear_store_bf16(iq_own));
                aux_plan.add(iq_own, iq_peer,
                             static_cast<std::uint32_t>(T_own) * kIndexerQRows *
                                 sizeof(__nv_bfloat16));
            }
            if (is_moe) {
                run_owned_moe_prep(L.moe, aux_plan);
            }
            comm::launch_tp2_sp_aux_pack(s, handle, aux_plan);

            // Sandwich dsa.qkv around AG_MX8 -> AuxExchange: My half hides AG_MX8 100%, then
            // finish reading Region A before publishing Region B AuxExchange, then Peer half
            // hides AuxExchange 100%!
            const std::size_t dsa_qkv_ld =
                static_cast<std::size_t>(kDsaAttnOut / tp + 2 * kDsaKvDim);
            const auto mo = static_cast<std::size_t>(my_row0);
            const auto po = static_cast<std::size_t>(peer_row0);
            run_mxfp8_preq(ws.norm_a_q + mo * kHidden, ws.norm_a_s + mo * (kHidden >> 5), T_own,
                           w.qkv, k::linear_store_bf16(ws.dsa_qkv + mo * dsa_qkv_ld));

            // Strictly finish reading AG_MX8 from Region A before publishing Region B AuxExchange.
            comm::launch_tp2_sp_ag_mx8_wait_unpack(
                s, handle, cur_ag_tr, static_cast<std::uint32_t>(sp_seq - ag_pub_seq), peer_row0,
                T_own, ws.norm_a_q, ws.norm_a_s);

            comm::launch_tp2_sp_aux_publish(s, handle, aux_plan, cur_aux_tr);
            ++sp_seq;
            const std::uint64_t aux_pub_seq = sp_seq;

            // Peer half dsa.qkv hides AuxExchange (<= 0.13 ms) 100%!
            run_mxfp8_preq(ws.norm_a_q + po * kHidden, ws.norm_a_s + po * (kHidden >> 5), T_own,
                           w.qkv, k::linear_store_bf16(ws.dsa_qkv + po * dsa_qkv_ld));

            comm::launch_tp2_sp_aux_wait_unpack(
                s, handle, aux_plan, cur_aux_tr,
                static_cast<std::uint32_t>(sp_seq - aux_pub_seq));

            // Zero pending SP trailers across run_dsa (Split-Q / score_topk / attention / w.wo).
            run_dsa(w, L.spec.dsa_idx, mixer_small_slot, ws.norm_a, ws.out_a, io, s, nullptr,
                    /*prequant_a=*/true, /*reuse_selected_from_prev=*/false, &mixer_slot, ar_elems,
                    /*use_mtp_cached_nvfp4=*/false, /*sp_precomputed_qkv_idx=*/true);

            __nv_bfloat16* tx          = handle.tx_buf_as<__nv_bfloat16>(mixer_slot);
            const std::uint32_t tr_mix = comm::r1_trailer_mixer(mixer_slot);
            comm::launch_tp2_signal_stripes_range(
                s, handle, mixer_slot, static_cast<std::uint32_t>(peer_row0) * kRowBf16Bytes, 1u,
                own_rs_bytes, own_rs_bytes, tr_mix);
            ++sp_seq;
            const std::uint64_t mix_rs_seq = sp_seq;

            if (is_moe) {
                ++paths_.moe_prefill;
                k::moe_prefill_prerouted(ws.h_lat, T, L.moe.experts, tx + mixer_elems,
                                         ws.moe_prefill, s);
                const std::uint32_t tr_lat = comm::r1_trailer_latent(mixer_slot);
                comm::launch_tp2_signal_stripes_range(s, handle, mixer_slot, mixer_bytes, 1u,
                                                      lat_bytes, lat_bytes, tr_lat);
                ++sp_seq;
                ylat_pub_seq = sp_seq;
            }

            mix_waits[0]  = comm::SpWaitStripe{tr_mix,
                                               static_cast<std::uint32_t>(sp_seq - mix_rs_seq),
                                               own_rs_bytes};
            num_mix_waits = 1u;
        }

        // 2B. Post-Mixer Owner WideRes.
        if (L.spec.ffn_kind == FfnKind::None) {
            comm::WideResReadSpec post_r1{}, post_r2{};
            std::uint32_t post_ag_tr = 0u;
            if (!is_slice_pause && b + 1 < kLayers) {
                sp_block_entry_reads(b + 1, post_r1, post_r2);
                std::tie(cur_ag_tr, cur_aux_tr) = next_ag_pair();
                post_ag_tr                      = cur_ag_tr;
            } else if (!is_slice_pause) {
                post_r1 = comm::WideResReadSpec{ctx_.weights->readout_logit().data,
                                                ctx_.weights->final_norm().data, ws.hidden, nullptr,
                                                nullptr, kRmsEps};
            }
            comm::launch_tp2_sp_owner_wide_res(s, handle, comm::SpWideResMode::StandardWrite,
                                               mixer_slot, X_buf, my_row0, T_own, attn_ws, post_r1,
                                               post_r2, nullptr, nullptr, mix_waits, num_mix_waits,
                                               post_ag_tr);
            if (post_ag_tr != 0u) {
                ++sp_seq;
                ag_pub_seq = sp_seq;
            }
            continue;
        }

        // Deferred Mixer WideRes: saves upd_m_own into ws.out_a, skips X_mid DRAM write,
        // reads owned FFN MXFP8 (suppressing unused BF16 norm_a), and publishes AG_MX8_m.
        const auto [ag_m_tr, unused_m_aux] = next_ag_pair();
        (void)unused_m_aux;
        const comm::WideResReadSpec ffn_r1{L.ffn_conn.read_logit.data, L.ffn_norm.data, nullptr,
                                           ws.norm_a_q, ws.norm_a_s, kRmsEps};
        comm::launch_tp2_sp_owner_wide_res(s, handle, comm::SpWideResMode::DeferWrite, mixer_slot,
                                           X_buf, my_row0, T_own, attn_ws, ffn_r1, {}, ws.out_a,
                                           nullptr, mix_waits, num_mix_waits, ag_m_tr);
        ++sp_seq;
        const std::uint64_t ag_m_seq = sp_seq;

        // Overlap y_lat reduce + exact RMSNorm behind AG_MX8_m.
        if (is_moe) {
            comm::launch_tp2_sp_y_lat_reduce_norm(
                s, handle, mixer_slot, T, static_cast<std::uint32_t>(sp_seq - ylat_pub_seq),
                ws.y_lat_norm, L.moe.latent_norm.data);
        }

        // 2C. Sandwich FFN (My Q0 -> wait AG_MX8_m -> Peer Q0+RS0 -> Peer Q1+RS1 -> My Q1):
        //   - My Q0 runs immediately on L2-hot owned norm_a_q/s -> hides AG_MX8_m 100%!
        //   - Peer Q0+RS0 & Peer Q1+RS1 publish Peer's half FIRST!
        //   - My Q1 runs locally -> hides RS0 & RS1 100%!
        //   - Keeps shared_w1 -> shared_w2 -> up_proj tightly L2-fused per tile!
        const std::uint32_t ffn_slot = pick_ar_slot(
            static_cast<std::int32_t>(comm::trunk_ffn_slot(static_cast<std::uint32_t>(b))),
            mixer_elems);
        __nv_bfloat16* tx_f        = handle.tx_buf_as<__nv_bfloat16>(ffn_slot);
        const std::uint32_t tr_f_b = comm::r2_geom_trailer_base(ffn_slot);
        const std::int32_t t0      = T_own >> 1;
        const std::int32_t t1      = T_own - t0;
        const std::int32_t h_off[2] = {0, t0};
        const std::int32_t h_cnt[2] = {t0, t1};
        std::uint64_t f_rs_seq[2]{};
        comm::SpWaitStripe ffn_waits[2]{};
        const std::uint32_t num_ffn_waits = 2u;

        if (is_moe) {
            std::uint8_t* h_codes  = nullptr;
            std::uint8_t* h_scales = nullptr;
            split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, std::max(t0, t1),
                                L.moe.shared_w1.n, h_codes, h_scales);
            const auto ep1 = k::linear_clamped_relu2_mxfp8(h_codes, h_scales, kClampedRelu2Max);

            auto run_moe_ffn_tile = [&](std::int32_t row0, std::int32_t rows_n) {
                const auto ro           = static_cast<std::size_t>(row0);
                __nv_bfloat16* tile_dst = tx_f + ro * kHidden;
                ++paths_.dense_mxfp8;
                k::linear_mxfp8_prequantized(ws.norm_a_q + ro * kHidden,
                                             ws.norm_a_s + ro * (kHidden >> 5), rows_n,
                                             L.moe.shared_w1.mxfp8, ep1, s);
                ++paths_.dense_mxfp8;
                k::linear_mxfp8_prequantized(h_codes, h_scales, rows_n, L.moe.shared_w2.mxfp8,
                                             k::linear_store_bf16(tile_dst), s);
                dense_bf16(ws.y_lat_norm + ro * (kExpertLatent / tp), rows_n, L.moe.up_proj,
                           k::linear_add_bf16(tile_dst), s);
            };

            // 1. My Q0 FIRST -> hides AG_MX8_m 100%!
            run_moe_ffn_tile(my_row0 + h_off[0], h_cnt[0]);
            comm::launch_tp2_sp_ag_mx8_wait_unpack(
                s, handle, ag_m_tr, static_cast<std::uint32_t>(sp_seq - ag_m_seq), peer_row0, T_own,
                ws.norm_a_q, ws.norm_a_s);

            // 2. Peer Q0 & Q1 -> publish RS0 & RS1!
            for (int q = 0; q < 2; ++q) {
                const std::int32_t row0 = peer_row0 + h_off[q];
                run_moe_ffn_tile(row0, h_cnt[q]);
                const std::uint32_t b_q = static_cast<std::uint32_t>(h_cnt[q]) * kRowBf16Bytes;
                comm::launch_tp2_signal_stripes_range(
                    s, handle, ffn_slot, static_cast<std::uint32_t>(row0) * kRowBf16Bytes, 1u, b_q,
                    b_q, tr_f_b + static_cast<std::uint32_t>(q) * comm::kR2TrailerStride);
                ++sp_seq;
                f_rs_seq[q] = sp_seq;
            }
            // 3. My Q1 LAST -> hides RS0 & RS1 100%!
            run_moe_ffn_tile(my_row0 + h_off[1], h_cnt[1]);
        } else {
            std::uint8_t* h_codes  = nullptr;
            std::uint8_t* h_scales = nullptr;
            split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, std::max(t0, t1),
                                L.dense_ffn.w1.n, h_codes, h_scales);
            const auto ep1 = k::linear_clamped_relu2_mxfp8(h_codes, h_scales, kClampedRelu2Max);

            auto run_dense_ffn_tile = [&](std::int32_t row0, std::int32_t rows_n) {
                const auto ro           = static_cast<std::size_t>(row0);
                __nv_bfloat16* tile_dst = tx_f + ro * kHidden;
                run_mxfp8_preq(ws.norm_a_q + ro * kHidden, ws.norm_a_s + ro * (kHidden >> 5),
                               rows_n, L.dense_ffn.w1, ep1);
                run_mxfp8_preq(h_codes, h_scales, rows_n, L.dense_ffn.w2,
                               k::linear_store_bf16(tile_dst));
            };

            // 1. My Q0 FIRST -> hides AG_MX8_m 100%!
            run_dense_ffn_tile(my_row0 + h_off[0], h_cnt[0]);
            comm::launch_tp2_sp_ag_mx8_wait_unpack(
                s, handle, ag_m_tr, static_cast<std::uint32_t>(sp_seq - ag_m_seq), peer_row0, T_own,
                ws.norm_a_q, ws.norm_a_s);

            // 2. Peer Q0 & Q1 -> publish RS0 & RS1!
            for (int q = 0; q < 2; ++q) {
                const std::int32_t row0 = peer_row0 + h_off[q];
                run_dense_ffn_tile(row0, h_cnt[q]);
                const std::uint32_t b_q = static_cast<std::uint32_t>(h_cnt[q]) * kRowBf16Bytes;
                comm::launch_tp2_signal_stripes_range(
                    s, handle, ffn_slot, static_cast<std::uint32_t>(row0) * kRowBf16Bytes, 1u, b_q,
                    b_q, tr_f_b + static_cast<std::uint32_t>(q) * comm::kR2TrailerStride);
                ++sp_seq;
                f_rs_seq[q] = sp_seq;
            }
            // 3. My Q1 LAST -> hides RS0 & RS1 100%!
            run_dense_ffn_tile(my_row0 + h_off[1], h_cnt[1]);
        }

        for (int q = 0; q < 2; ++q) {
            ffn_waits[q] = comm::SpWaitStripe{
                tr_f_b + static_cast<std::uint32_t>(q) * comm::kR2TrailerStride,
                static_cast<std::uint32_t>(sp_seq - f_rs_seq[q]),
                static_cast<std::uint32_t>(h_cnt[q]) * kRowBf16Bytes};
        }

        // 2D. ApplyDeferred Owner FFN WideRes (writes X_next ONCE with exact mixer+FFN rounding!).
        const comm::WideResWriteSpec ffn_ws{L.ffn_conn.write_logit.data,
                                            L.ffn_conn.retention_logit.data, kWideResMaxForget};
        comm::WideResReadSpec next_r1{}, next_r2{};
        std::uint32_t next_ag_tr = 0u;
        if (is_slice_pause) {
            next_r1 = {};
            next_r2 = {};
        } else if (b + 1 < kLayers) {
            sp_block_entry_reads(b + 1, next_r1, next_r2);
            std::tie(cur_ag_tr, cur_aux_tr) = next_ag_pair();
            next_ag_tr                      = cur_ag_tr;
        } else {
            next_r1 = comm::WideResReadSpec{ctx_.weights->readout_logit().data,
                                            ctx_.weights->final_norm().data, ws.hidden, nullptr,
                                            nullptr, kRmsEps};
        }
        comm::launch_tp2_sp_owner_wide_res(s, handle, comm::SpWideResMode::ApplyDeferred, ffn_slot,
                                           X_buf, my_row0, T_own, ffn_ws, next_r1, next_r2,
                                           ws.out_a, &attn_ws, ffn_waits, num_ffn_waits,
                                           next_ag_tr);
        if (next_ag_tr != 0u) {
            ++sp_seq;
            ag_pub_seq = sp_seq;
        }
    }

    if (b_end < kLayers) return;

    // 3. Final BF16 ws.hidden exchange (once per 40-layer pass, on alternating large slot 128/129).
    const std::size_t own_off   = static_cast<std::size_t>(my_row0) * kHidden;
    const std::size_t peer_off  = static_cast<std::size_t>(peer_row0) * kHidden;
    const std::size_t hid_bytes = static_cast<std::size_t>(T_own) * kRowBf16Bytes;
    const std::uint32_t hid_slot = pick_exchange_slot(118, hid_bytes, /*force_large=*/true);
    comm::launch_tp2_exchange_bytes(s, handle, hid_slot, ws.hidden + own_off, ws.hidden + peer_off,
                                    hid_bytes);

    // 4. Optional EAGLE-3 3-layer trunk feature fusion on owned rows + AllGather.
    if (eagle3) {
        const auto& mw = ctx_.weights->mtp();
        k::mtp_eagle3_concat_rms_norm(
            eagle_tap_ptr(0) + own_off, eagle_tap_ptr(1) + own_off, eagle_tap_ptr(2) + own_off,
            mw.eagle3_tap_norms[0].data, mw.eagle3_tap_norms[1].data, mw.eagle3_tap_norms[2].data,
            T_own, ws.eagle_cat, s);
        dense(ws.eagle_cat, T_own, mw.eagle3_fc_fuse,
              k::linear_store_bf16(ws.mtp_fused_hidden + own_off), s);
        k::mtp_add_bf16(ws.hidden + own_off, ws.mtp_fused_hidden + own_off,
                        ws.mtp_fused_hidden + own_off,
                        static_cast<std::int64_t>(T_own) * kHidden, s);
        const std::uint32_t fuse_slot = pick_exchange_slot(118, hid_bytes, /*force_large=*/true);
        comm::launch_tp2_exchange_bytes(s, handle, fuse_slot, ws.mtp_fused_hidden + own_off,
                                        ws.mtp_fused_hidden + peer_off, hid_bytes);
    }

    // 5. Optional lm_head projection.
    if (io.compute_logits) {
        if (io.last_row_only) {
            lm_head(ws.hidden + static_cast<std::int64_t>(T - 1) * kHidden, 1, ws.logits, s, tiles,
                    io.allow_screened_head, io.force_exact_head_dev, io.exact_row_mask_dev);
        } else {
            lm_head(ws.hidden, T, ws.logits, s, tiles, io.allow_screened_head,
                    io.force_exact_head_dev, io.exact_row_mask_dev);
        }
    }
}

void Forward::run_trunk(const StepIo& io, cudaStream_t s, const k::HeadTiles* tiles) {
    Workspace& ws         = *ctx_.ws;
    const std::int32_t T  = io.T;
    const std::int32_t tp = ctx_.tp_size;
    if (T <= 0) return;

    const std::int32_t b_begin = io.block_begin;
    const std::int32_t b_end   = io.block_end;
    if (b_begin < 0 || b_begin >= b_end || b_end > kLayers) {
        throw std::invalid_argument("Forward::run_trunk: invalid block range [" +
                                    std::to_string(b_begin) + ", " + std::to_string(b_end) + ")");
    }
    __nv_bfloat16* const X_buf = io.slice_X ? io.slice_X : ws.X;

    if (tp > 1) {
        // Validate the largest trunk collective (packed hidden + expert latent) up front so
        // an oversized chunk fails before mutating KV or GDP state.
        comm::check_large_slot_bytes(
            comm::collective_bytes(static_cast<std::size_t>(T) * (kHidden + kExpertLatent),
                                   sizeof(__nv_bfloat16)));
    }

    // Pre-quantize norm_a inside WideRes when T > 8 (A8 Tensor Core GEMM path), saving ~76
    // standalone quantize_activations_mxfp8 launches and ws.norm_a DRAM re-reads per trunk step!
    const bool prequant_a = (T > 8) && (ctx_.mxfp8_path != k::Mxfp8LinearPath::A16);
    if (can_sp_prefill(io, prequant_a)) {
        run_trunk_sp_prefill(io, s, tiles);
        return;
    }

    // 1. On block 0 entry: token embeddings -> 3-stream BF16 X[T][3][3072] (+ Pixtral vision scatter).
    // On resumed slices (b_begin > 0): X_buf already holds the exact post-(b_begin-1) BF16 residual.
    if (b_begin == 0) {
        k::wide_res_embed_gather(ctx_.weights->embedding().device, io.tokens, T, X_buf, nullptr, s);
        if (io.vision_count > 0 && io.vision_embeds && io.vision_chunk_pos) {
            k::wide_res_vision_scatter(io.vision_embeds, io.vision_chunk_pos, io.vision_count,
                                       X_buf, s);
        }
    }
    auto attach_q = [&](k::WideResReadParams& rp) {
        if (prequant_a) {
            rp.out_mx_codes  = ws.norm_a_q;
            rp.out_mx_scales = ws.norm_a_s;
        }
    };

    // Helper: build read params for entering block `b` (attention + optional shortcut MoE).
    auto block_entry_reads = [&](std::int32_t b, k::WideResReadParams& r1,
                                 k::WideResReadParams& r2) {
        const auto& B = ctx_.weights->layer(b);
        r1 = k::WideResReadParams{B.attn_conn.read_logit.data, B.attn_norm.data, ws.norm_a};
        attach_q(r1);
        if (B.spec.ffn_kind == FfnKind::Moe) {
            r2 = k::WideResReadParams{B.moe.shortcut_read_logit.data, B.moe.shortcut_norm.data,
                                      ws.norm_b};
        } else {
            r2 = {};
        }
    };

    auto to_comm_read = [](const k::WideResReadParams& rp) noexcept -> comm::WideResReadSpec {
        return comm::WideResReadSpec{rp.read_logit, rp.norm_weight, rp.out_bf16,
                                     rp.out_mx_codes, rp.out_mx_scales, rp.rms_eps};
    };

    // Initial read for slice entry block `b_begin` (bit-identical to fused post-(b_begin-1) read).
    k::WideResReadParams r1{}, r2{};
    block_entry_reads(b_begin, r1, r2);
    k::wide_res_read_norm(X_buf, T, r1, r2, s);

    // 2. Decoder blocks [b_begin, b_end).
    const bool eagle3         = ctx_.weights->has_eagle3_fusion();
    const bool capture_taps   = eagle3 || (io.slice_eagle_taps != nullptr);
    auto eagle_tap_ptr        = [&](int ti) noexcept -> __nv_bfloat16* {
        if (io.slice_eagle_taps != nullptr && io.slice_eagle_taps[ti] != nullptr) {
            return io.slice_eagle_taps[ti];
        }
        return ws.eagle_taps[static_cast<std::size_t>(ti)];
    };

    for (std::int32_t b = b_begin; b < b_end; ++b) {
        const auto& L = ctx_.weights->layer(b);
        const bool is_slice_pause = (b + 1 == b_end && b_end < kLayers);

        if (capture_taps) {
            for (int ti = 0; ti < kEagle3Taps; ++ti) {
                if (b == kEagle3TapLayers[static_cast<std::size_t>(ti)]) {
                    __nv_bfloat16* dst = eagle_tap_ptr(ti);
                    if (dst != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            dst, ws.norm_a,
                            static_cast<std::size_t>(T) * kHidden * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, s));
                    }
                }
            }
        }

        // On TP=2, fuse ALL 76 RoCEv2 AllReduces directly with 3-stream WideRes write + next
        // read + RMSNorm (+ optional MXFP8 pre-quant + packed y_lat reduction on MoE layers)!
        // For T <= 8 this overlaps loading X/norm_w with the RDMA RTT and cuts 76 kernel launches.
        // On decode/verify (T <= 16), gate/down_proj use BF16 GEMV (0 workspace) and moe_decode/
        // moe_prefill use dedicated workspaces, so aux_stream never conflicts with ws.linear_ws!
        const bool is_moe      = (L.spec.ffn_kind == FfnKind::Moe);
        const bool can_overlap = (is_moe && ctx_.aux_stream != nullptr && fork_ev_ != nullptr &&
                                  join_ev_ != nullptr && io.pass != Pass::Prefill &&
                                  T <= k::kLinearBf16GemvMaxTokens);
        const std::size_t mixer_elems = static_cast<std::size_t>(T) * kHidden;
        const std::size_t ar_elems =
            is_moe ? (static_cast<std::size_t>(T) * (kHidden + kExpertLatent)) : mixer_elems;

        // Determine post-mixer WideRes read params before launching fused AllReduce+WideRes.
        k::WideResReadParams post_mixer_r1{}, post_mixer_r2{};
        if (L.spec.ffn_kind == FfnKind::None) {
            if (is_slice_pause) {
                // Pausing at block boundary: update X_buf only; resume will recompute block b_end reads.
                post_mixer_r1 = {};
                post_mixer_r2 = {};
            } else if (b + 1 < kLayers) {
                block_entry_reads(b + 1, post_mixer_r1, post_mixer_r2);
            } else {
                post_mixer_r1 = k::WideResReadParams{ctx_.weights->readout_logit().data,
                                                     ctx_.weights->final_norm().data, ws.hidden};
            }
        } else {
            // Suppress unused BF16 ws.norm_a store when the sole FFN consumer reads prequantized MXFP8
            // (keeps exact BF16 rounding before MXFP8 quantization; saves 32 * 12 MiB = 384 MiB at T=2048).
            const bool ffn_uses_prequant =
                prequant_a &&
                reads_prequantized(L.spec.ffn_kind == FfnKind::Dense ? L.dense_ffn.w1
                                                                     : L.moe.shared_w1, T);
            post_mixer_r1 = k::WideResReadParams{
                L.ffn_conn.read_logit.data, L.ffn_norm.data,
                ffn_uses_prequant ? nullptr : ws.norm_a};
            attach_q(post_mixer_r1);
        }

        if (tp > 1) {
            const auto& handle = ctx_.comm->device_handle();
            const std::int32_t mixer_small_slot =
                static_cast<std::int32_t>(comm::trunk_mixer_slot(static_cast<std::uint32_t>(b)));
            const comm::WideResWriteSpec attn_ws{L.attn_conn.write_logit.data,
                                                 L.attn_conn.retention_logit.data,
                                                 kWideResMaxForget};
            if (can_overlap) {
                static_assert(
                    static_cast<std::size_t>(k::kLinearBf16GemvMaxTokens) *
                            (kHidden + kExpertLatent) * sizeof(__nv_bfloat16) <=
                        comm::kSmallSlotBytes,
                    "can_overlap early slot allocation must always fit a small slot");
                const std::uint32_t mixer_slot = pick_ar_slot(mixer_small_slot, ar_elems);
                __nv_bfloat16* tx              = handle.tx_buf_as<__nv_bfloat16>(mixer_slot);
                CUDA_CHECK(cudaEventRecord(fork_ev_, s));
                CUDA_CHECK(cudaStreamWaitEvent(ctx_.aux_stream, fork_ev_, 0));
                run_moe_routed_partial(L.moe, ws.norm_b, tx + mixer_elems, T, io.pass,
                                       ctx_.aux_stream, io.positions);
                CUDA_CHECK(cudaEventRecord(join_ev_, ctx_.aux_stream));
                if (L.spec.is_dsa) {
                    run_dsa(L.dsa, L.spec.dsa_idx, mixer_small_slot, ws.norm_a, ws.out_a, io, s, tx,
                            prequant_a);
                } else {
                    run_gdp(b, io, s, tx, prequant_a);
                }
                CUDA_CHECK(cudaStreamWaitEvent(s, join_ev_, 0));
                comm::launch_tp2_allreduce_wide_res(s, handle, mixer_slot, tx, X_buf, T, attn_ws,
                                                    to_comm_read(post_mixer_r1),
                                                    to_comm_read(post_mixer_r2), ws.y_lat_norm,
                                                    L.moe.latent_norm.data);
            } else {
                // Allocate mixer_slot in exact stream execution order: for DSA layers, run_dsa
                // finishes all sharded top-K exchanges FIRST, then allocates mixer_slot and writes
                // w.wo directly into tx so consecutive large ops strictly alternate 128 <-> 129.
                const comm::PrefillArWireMode ar_wire = prefill_ar_wire_mode();
                std::uint32_t mixer_slot              = 0u;
                __nv_bfloat16* tx                     = nullptr;
                __nv_bfloat16* mixer_partial          = nullptr;
                bool use_fp8_mixer                    = false;
                if (L.spec.is_dsa) {
                    run_dsa(L.dsa, L.spec.dsa_idx, mixer_small_slot, ws.norm_a, ws.out_a, io, s,
                            nullptr, prequant_a, false, &mixer_slot, ar_elems);
                    tx            = handle.tx_buf_as<__nv_bfloat16>(mixer_slot);
                    mixer_partial = tx;
                } else {
                    mixer_slot    = pick_ar_slot(mixer_small_slot, ar_elems);
                    tx            = handle.tx_buf_as<__nv_bfloat16>(mixer_slot);
                    use_fp8_mixer = (!is_moe && mixer_slot >= comm::kSmallSlots && T >= 512 &&
                                     ar_wire != comm::PrefillArWireMode::Bf16);
                    mixer_partial = use_fp8_mixer ? ws.out_a : tx;
                    run_gdp(b, io, s, mixer_partial, prequant_a);
                }

                if (is_moe && mixer_slot >= comm::kSmallSlots) {
                    // Early mixer publish (R1): transmit the ready [T][3072] mixer prefix over
                    // dual-rail RoCEv2 WHILE routed MoE prefill executes, then publish the
                    // [T][768] latent suffix and hide its wire transfer behind streaming WideRes!
                    const std::uint32_t mixer_bytes =
                        static_cast<std::uint32_t>(mixer_elems * sizeof(__nv_bfloat16));
                    const std::uint32_t lat_bytes = static_cast<std::uint32_t>(
                        static_cast<std::size_t>(T) * kExpertLatent * sizeof(__nv_bfloat16));
                    const std::uint32_t tr_mix = comm::r1_trailer_mixer(mixer_slot);
                    const std::uint32_t tr_lat = comm::r1_trailer_latent(mixer_slot);

                    comm::launch_tp2_signal_stripes_range(s, handle, mixer_slot, 0u, 1u,
                                                          mixer_bytes, mixer_bytes, tr_mix);
                    run_moe_routed_partial(L.moe, ws.norm_b, tx + mixer_elems, T, io.pass, s,
                                           io.positions);
                    comm::launch_tp2_signal_stripes_range(s, handle, mixer_slot, mixer_bytes, 1u,
                                                          lat_bytes, lat_bytes, tr_lat);
                    comm::launch_tp2_wide_res_r1_pipelined(s, handle, mixer_slot, X_buf, T, attn_ws,
                                                           to_comm_read(post_mixer_r1),
                                                           to_comm_read(post_mixer_r2),
                                                           ws.y_lat_norm, L.moe.latent_norm.data);
                } else if (!use_fp8_mixer && mixer_slot >= comm::kSmallSlots &&
                           mixer_slot < comm::kSmallSlots + comm::kLargeArSlots &&
                           can_tile_non_moe_gdp_wo(L, T, tp, prequant_a, ws)) {
                    auto tile_plan =
                        comm::make_prefill_ar_tile_plan(mixer_slot, comm::PrefillArWireMode::Bf16);
                    std::int32_t q_rows[4];
                    gdp_wo_tile_rows(T, q_rows);
                    std::uint32_t row0 = 0u;
                    for (int q = 0; q < 4; ++q) {
                        comm::append_prefill_ar_tile(tile_plan, row0,
                                                     static_cast<std::uint32_t>(q_rows[q]),
                                                     (q == 3) ? 4u : 1u);
                        row0 += static_cast<std::uint32_t>(q_rows[q]);
                    }
                    comm::launch_tp2_consume_prefill_tiles_wide_res(
                        s, handle, tile_plan, X_buf, T, attn_ws, to_comm_read(post_mixer_r1),
                        to_comm_read(post_mixer_r2));
                } else {
                    if (is_moe) {
                        run_moe_routed_partial(L.moe, ws.norm_b, tx + mixer_elems, T, io.pass, s,
                                               io.positions);
                    }
                    comm::launch_tp2_allreduce_wide_res(
                        s, handle, mixer_slot, mixer_partial, X_buf, T, attn_ws,
                        to_comm_read(post_mixer_r1), to_comm_read(post_mixer_r2),
                        is_moe ? ws.y_lat_norm : nullptr,
                        is_moe ? L.moe.latent_norm.data : nullptr,
                        use_fp8_mixer ? ar_wire : comm::PrefillArWireMode::Bf16);
                }
            }
        } else {
            if (can_overlap) {
                CUDA_CHECK(cudaEventRecord(fork_ev_, s));
                CUDA_CHECK(cudaStreamWaitEvent(ctx_.aux_stream, fork_ev_, 0));
                run_moe_routed_partial(L.moe, ws.norm_b, ws.y_lat, T, io.pass, ctx_.aux_stream,
                                       io.positions);
                CUDA_CHECK(cudaEventRecord(join_ev_, ctx_.aux_stream));
                if (L.spec.is_dsa) {
                    run_dsa(L.dsa, L.spec.dsa_idx, b * 3, ws.norm_a, ws.out_a, io, s, nullptr, prequant_a);
                } else {
                    run_gdp(b, io, s, nullptr, prequant_a);
                }
                CUDA_CHECK(cudaStreamWaitEvent(s, join_ev_, 0));
            } else {
                if (L.spec.is_dsa) {
                    run_dsa(L.dsa, L.spec.dsa_idx, b * 3, ws.norm_a, ws.out_a, io, s, nullptr, prequant_a);
                } else {
                    run_gdp(b, io, s, nullptr, prequant_a);
                }
                if (is_moe) {
                    run_moe_routed_partial(L.moe, ws.norm_b, ws.y_lat, T, io.pass, s,
                                           io.positions);
                }
            }
            k::WideResWriteParams attn_w{ws.out_a, nullptr, L.attn_conn.write_logit.data,
                                         L.attn_conn.retention_logit.data, kWideResMaxForget};
            k::wide_res_write_read_norm(X_buf, T, attn_w, post_mixer_r1, post_mixer_r2, s);
        }

        if (L.spec.ffn_kind == FfnKind::None) continue;

        // Prepare next block's entry reads (or final readout on b=39) for post-FFN WideRes!
        if (is_slice_pause) {
            r1 = {};
            r2 = {};
        } else if (b + 1 < kLayers) {
            block_entry_reads(b + 1, r1, r2);
        } else {
            r1 = k::WideResReadParams{ctx_.weights->readout_logit().data,
                                      ctx_.weights->final_norm().data, ws.hidden};
            r2 = {};
        }

        // FFN (Dense or Shortcut Latent MoE) + fused TP=2 AllReduce & WideRes write+read+norm!
        auto run_dense_ffn = [&](__nv_bfloat16* dst) {
            std::uint8_t* h_codes  = nullptr;
            std::uint8_t* h_scales = nullptr;
            if (prequant_a && reads_prequantized(L.dense_ffn.w1, T) &&
                reads_prequantized(L.dense_ffn.w2, T) &&
                split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, T, L.dense_ffn.w1.n, h_codes,
                                    h_scales)) {
                const auto ep1 = k::linear_clamped_relu2_mxfp8(h_codes, h_scales, kClampedRelu2Max);
                if (reads_prequantized_e2m3(L.dense_ffn.w1, T)) {
                    ++paths_.dense_e2m3;
                    k::linear_e2m3_prequantized(ws.norm_a_q, ws.norm_a_s, T, L.dense_ffn.w1.e2m3,
                                                ep1, s);
                } else {
                    ++paths_.dense_mxfp8;
                    if (coalesced_mma_enabled() &&
                        k::can_dispatch_coalesced_mma_mxfp8(T, L.dense_ffn.w1.mxfp8, ep1)) {
                        k::linear_mxfp8_coalesced_mma(ws.norm_a_q, ws.norm_a_s, T,
                                                      L.dense_ffn.w1.mxfp8, ep1, s);
                    } else {
                        k::linear_mxfp8_prequantized(ws.norm_a_q, ws.norm_a_s, T,
                                                     L.dense_ffn.w1.mxfp8, ep1, s);
                    }
                }
                const auto ep2 = k::linear_store_bf16(dst);
                if (reads_prequantized_e2m3(L.dense_ffn.w2, T)) {
                    ++paths_.dense_e2m3;
                    k::linear_e2m3_prequantized(h_codes, h_scales, T, L.dense_ffn.w2.e2m3, ep2, s);
                } else {
                    ++paths_.dense_mxfp8;
                    if (coalesced_mma_enabled() &&
                        k::can_dispatch_coalesced_mma_mxfp8(T, L.dense_ffn.w2.mxfp8, ep2)) {
                        k::linear_mxfp8_coalesced_mma(h_codes, h_scales, T, L.dense_ffn.w2.mxfp8,
                                                      ep2, s);
                    } else {
                        k::linear_mxfp8_prequantized(h_codes, h_scales, T, L.dense_ffn.w2.mxfp8,
                                                     ep2, s);
                    }
                }
                return;
            }
            dense_norm_a(T, L.dense_ffn.w1, k::linear_clamped_relu2(ws.ffn_h, kClampedRelu2Max),
                         prequant_a, s);
            dense(ws.ffn_h, T, L.dense_ffn.w2, k::linear_store_bf16(dst), s);
        };

        if (tp > 1) {
            const auto& handle           = ctx_.comm->device_handle();
            const std::uint32_t ffn_slot = pick_ar_slot(
                static_cast<std::int32_t>(comm::trunk_ffn_slot(static_cast<std::uint32_t>(b))),
                mixer_elems);
            __nv_bfloat16* tx = handle.tx_buf_as<__nv_bfloat16>(ffn_slot);
            const comm::WideResWriteSpec ffn_ws{L.ffn_conn.write_logit.data,
                                                L.ffn_conn.retention_logit.data,
                                                kWideResMaxForget};
            const comm::PrefillArWireMode ar_wire = prefill_ar_wire_mode();
            const bool can_large_opt = (ffn_slot >= comm::kSmallSlots && T >= 512);
            const comm::PrefillArWireMode eff_wire =
                can_large_opt ? ar_wire : comm::PrefillArWireMode::Bf16;

            bool dispatched_tiled = false;
            if (can_large_opt && T >= 1024 && (T % 256) == 0 && prequant_a) {
                if (L.spec.ffn_kind == FfnKind::Moe && L.moe.shared_w1.is_mxfp8() &&
                    !L.moe.shared_w1.reads_lowbit(T) && L.moe.shared_w2.is_mxfp8() &&
                    !L.moe.shared_w2.reads_lowbit(T)) {
                    // 4-quarter L2-resident MoE FFN tiling (T >= 2048; 2 halves at T = 1024):
                    // keeps shared_w1/w2/up_proj (14.25 MiB) + h_codes (2 MiB) + tile_dst (6 MiB)
                    // resident in GB10's 24 MiB L2 while overlapping 75% of FFN compute with RDMA!
                    const std::int32_t n_tiles = (T >= 2048) ? 4 : 2;
                    const std::int32_t tile_t  = T / n_tiles;
                    std::uint8_t* h_codes      = nullptr;
                    std::uint8_t* h_scales     = nullptr;
                    if (split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, tile_t,
                                            L.moe.shared_w1.n, h_codes, h_scales)) {
                        auto tile_plan = comm::make_prefill_ar_tile_plan(ffn_slot, eff_wire);
                        const auto ep1 =
                            k::linear_clamped_relu2_mxfp8(h_codes, h_scales, kClampedRelu2Max);
                        for (std::int32_t q = 0; q < n_tiles; ++q) {
                            const std::int32_t row0 = q * tile_t;
                            __nv_bfloat16* tile_dst =
                                (eff_wire == comm::PrefillArWireMode::Bf16)
                                    ? (tx + static_cast<std::size_t>(row0) * kHidden)
                                    : ws.out_a;
                            ++paths_.dense_mxfp8;
                            k::linear_mxfp8_prequantized(
                                ws.norm_a_q + static_cast<std::size_t>(row0) * kHidden,
                                ws.norm_a_s + static_cast<std::size_t>(row0) * (kHidden >> 5),
                                tile_t, L.moe.shared_w1.mxfp8, ep1, s);
                            ++paths_.dense_mxfp8;
                            k::linear_mxfp8_prequantized(h_codes, h_scales, tile_t,
                                                         L.moe.shared_w2.mxfp8,
                                                         k::linear_store_bf16(tile_dst), s);
                            dense_bf16(ws.y_lat_norm +
                                           static_cast<std::size_t>(row0) * (kExpertLatent / tp),
                                       tile_t, L.moe.up_proj, k::linear_add_bf16(tile_dst), s);
                            // For 4-quarter tiling, Q0..Q2 WideRes (0.66ms) >> Q3 wire (0.27ms),
                            // so sub_stripes=1 hides Q3 100% with zero extra launches/WQEs!
                            const std::uint32_t subs =
                                (n_tiles == 2 && q + 1 == n_tiles) ? 2u : 1u;
                            comm::launch_tp2_publish_prefill_tile(
                                s, handle, tile_plan, tile_dst, static_cast<std::uint32_t>(row0),
                                static_cast<std::uint32_t>(tile_t), subs);
                        }
                        comm::launch_tp2_consume_prefill_tiles_wide_res(
                            s, handle, tile_plan, X_buf, T, ffn_ws, to_comm_read(r1),
                            to_comm_read(r2));
                        dispatched_tiled = true;
                    }
                } else if (L.spec.ffn_kind == FfnKind::Dense && L.dense_ffn.w1.is_mxfp8() &&
                           !L.dense_ffn.w1.reads_lowbit(T) && L.dense_ffn.w2.is_mxfp8() &&
                           !L.dense_ffn.w2.reads_lowbit(T)) {
                    // 3-tile [T/2, T/4, T/4] Dense FFN w2 overlap: Q0 (12 MiB) hides behind
                    // Q1+Q2 w2, Q1 (6 MiB) hides behind Q2 w2, Q2 (6 MiB) hides behind Q0+Q1 WideRes!
                    std::uint8_t* h_codes  = nullptr;
                    std::uint8_t* h_scales = nullptr;
                    if (split_mxfp8_scratch(ws.linear_ws, ws.linear_ws_bytes, T,
                                            L.dense_ffn.w1.n, h_codes, h_scales)) {
                        ++paths_.dense_mxfp8;
                        k::linear_mxfp8_prequantized(
                            ws.norm_a_q, ws.norm_a_s, T, L.dense_ffn.w1.mxfp8,
                            k::linear_clamped_relu2_mxfp8(h_codes, h_scales, kClampedRelu2Max), s);
                        const std::int32_t q_rows[3] = {T / 2, T / 4, T - T / 2 - T / 4};
                        auto tile_plan = comm::make_prefill_ar_tile_plan(ffn_slot, eff_wire);
                        std::int32_t row0 = 0;
                        for (int q = 0; q < 3; ++q) {
                            __nv_bfloat16* tile_dst =
                                (eff_wire == comm::PrefillArWireMode::Bf16)
                                    ? (tx + static_cast<std::size_t>(row0) * kHidden)
                                    : ws.out_a;
                            ++paths_.dense_mxfp8;
                            k::linear_mxfp8_prequantized(
                                h_codes + static_cast<std::size_t>(row0) * L.dense_ffn.w2.k,
                                h_scales +
                                    static_cast<std::size_t>(row0) * (L.dense_ffn.w2.k >> 5),
                                q_rows[q], L.dense_ffn.w2.mxfp8, k::linear_store_bf16(tile_dst), s);
                            comm::launch_tp2_publish_prefill_tile(
                                s, handle, tile_plan, tile_dst, static_cast<std::uint32_t>(row0),
                                static_cast<std::uint32_t>(q_rows[q]), 1u);
                            row0 += q_rows[q];
                        }
                        comm::launch_tp2_consume_prefill_tiles_wide_res(
                            s, handle, tile_plan, X_buf, T, ffn_ws, to_comm_read(r1),
                            to_comm_read(r2));
                        dispatched_tiled = true;
                    }
                }
            }

            if (!dispatched_tiled) {
                __nv_bfloat16* ffn_partial =
                    (eff_wire == comm::PrefillArWireMode::Bf16) ? tx : ws.out_a;
                if (L.spec.ffn_kind == FfnKind::Dense) {
                    run_dense_ffn(ffn_partial);
                } else {
                    run_moe_finish(L.moe, b * 3 + 1, ws.norm_a, ws.y_lat, ws.out_a, T, can_overlap,
                                   s, prequant_a, ffn_partial, /*latent_norm_fused=*/true);
                }
                comm::launch_tp2_allreduce_wide_res(s, handle, ffn_slot, ffn_partial, X_buf, T,
                                                    ffn_ws, to_comm_read(r1), to_comm_read(r2),
                                                    nullptr, nullptr, eff_wire);
            }
        } else {
            if (L.spec.ffn_kind == FfnKind::Dense) {
                run_dense_ffn(ws.out_a);
            } else {
                run_moe_finish(L.moe, b * 3 + 1, ws.norm_a, ws.y_lat, ws.out_a, T, can_overlap, s,
                               prequant_a);
            }
            k::WideResWriteParams ffn_w{ws.out_a, nullptr, L.ffn_conn.write_logit.data,
                                        L.ffn_conn.retention_logit.data, kWideResMaxForget};
            k::wide_res_write_read_norm(X_buf, T, ffn_w, r1, r2, s);
        }
    }

    // Intermediate slice ends here; final readout, EAGLE-3 fusion, and lm_head run on b_end == kLayers.
    if (b_end < kLayers) return;

    // 2B. Optional EAGLE-3 3-layer trunk feature fusion for MTP (leaves ws.hidden untouched).
    if (eagle3) {
        const auto& mw = ctx_.weights->mtp();
        k::mtp_eagle3_concat_rms_norm(
            eagle_tap_ptr(0), eagle_tap_ptr(1), eagle_tap_ptr(2),
            mw.eagle3_tap_norms[0].data, mw.eagle3_tap_norms[1].data, mw.eagle3_tap_norms[2].data,
            T, ws.eagle_cat, s);
        dense(ws.eagle_cat, T, mw.eagle3_fc_fuse, k::linear_store_bf16(ws.mtp_fused_hidden), s);
        k::mtp_add_bf16(ws.hidden, ws.mtp_fused_hidden, ws.mtp_fused_hidden,
                        static_cast<std::int64_t>(T) * kHidden, s);
    }

    // 3. Optional lm_head projection.
    if (io.compute_logits) {
        if (io.last_row_only) {
            lm_head(ws.hidden + static_cast<std::int64_t>(T - 1) * kHidden, 1, ws.logits, s, tiles,
                    io.allow_screened_head, io.force_exact_head_dev, io.exact_row_mask_dev);
        } else {
            lm_head(ws.hidden, T, ws.logits, s, tiles, io.allow_screened_head,
                    io.force_exact_head_dev, io.exact_row_mask_dev);
        }
    }
}

void Forward::lm_head(const __nv_bfloat16* hidden, std::int32_t rows, float* logits,
                      cudaStream_t s, const k::HeadTiles* tiles, bool allow_screened,
                      const std::int32_t* force_exact_dev,
                      const std::uint32_t* exact_row_mask_dev) {
    if (rows <= 0) return;
    const DenseWeight& head = ctx_.weights->lm_head();
    if (allow_screened && ctx_.weights->screened_head() && head.is_q6_split() &&
        rows <= std::min<std::int32_t>(k::kQ6ScreenMaxTokens, head.lowbit_max_t)) {
        ++paths_.head_screened;
        Workspace& ws = *ctx_.ws;
        if (head.is_q6_split_v3()) {
            k::linear_q6_split_screened_v3(hidden, rows, head.q6_split_v3, logits, tiles,
                                           ws.linear_ws, ws.linear_ws_bytes, s,
                                           k::kQ6ScreenDefaultCand, force_exact_dev,
                                           exact_row_mask_dev);
        } else {
            k::linear_q6_split_screened(hidden, rows, head.q6_split, logits, tiles, ws.linear_ws,
                                        ws.linear_ws_bytes, s, k::kQ6ScreenDefaultCand,
                                        force_exact_dev, exact_row_mask_dev);
        }
        return;
    }
    dense(hidden, rows, head, k::linear_store_f32(logits, tiles), s);
}

void Forward::mtp_lm_head(const __nv_bfloat16* hidden, std::int32_t rows, float* logits,
                          cudaStream_t s) {
    if (rows <= 0) return;
    const DenseWeight& head = ctx_.weights->mtp_lm_head();
    if (head.valid() || head.reads_lowbit(rows)) {
        dense(hidden, rows, head, k::linear_store_f32(logits), s);
    } else {
        lm_head(hidden, rows, logits, s);
    }
}

void Forward::run_mtp_step(const std::int32_t* tokens, const __nv_bfloat16* prev_hidden,
                           const std::int32_t* positions, std::int32_t T,
                           const std::int32_t* block_table, std::int32_t max_keys, bool batched,
                           std::int32_t B, std::int32_t T_per_seq,
                           const std::int32_t* block_tables, std::int32_t max_pages_per_seq,
                           cudaStream_t s, bool cache_only, bool last_row_only,
                           bool reuse_selected_from_prev, const k::SpecTreeDesc* tree,
                           const std::int32_t* moe_row_positions) {
    if (T <= 0 || !ctx_.weights->has_mtp()) return;
    Workspace& ws                   = *ctx_.ws;
    const auto& mw                  = ctx_.weights->mtp();
    const std::int32_t tp           = ctx_.tp_size;
    const auto handle               = tp > 1 ? ctx_.comm->device_handle() : comm::DeviceCommHandle{};
    const bool do_last_only_single  = !cache_only && last_row_only && T > 1 && !batched;
    const bool do_last_only_batched = !cache_only && last_row_only && batched && T_per_seq > 1 && B > 0;
    const bool do_last_only         = do_last_only_single || do_last_only_batched;
    const bool shortcut_all         = !cache_only && !do_last_only;
    const std::int32_t rows =
        do_last_only_single ? 1 : (do_last_only_batched ? B : T);

    const std::size_t lin_elems    = static_cast<std::size_t>(T) * kHidden;
    const std::size_t mixer_elems  = static_cast<std::size_t>(rows) * kHidden;
    const std::size_t packed_elems = static_cast<std::size_t>(rows) * (kHidden + kExpertLatent);

    // Check capacity before any producer writes directly into a slot.
    constexpr auto max_elems = comm::kLargeSlotBytes / sizeof(__nv_bfloat16);
    if (tp > 1 && (lin_elems > max_elems || (!cache_only && packed_elems > max_elems))) {
        throw std::invalid_argument("MTP AllReduce payload exceeds the largest RDMA slot");
    }

    auto mtp_dense = [&](const __nv_bfloat16* x, std::int32_t rows_n, const DenseWeight& dw,
                         const k::LinearEpilogueParams& ep) {
        if (mtp_cached_nvfp4_enabled() && dw.is_nvfp4() && dw.reads_lowbit(rows_n) &&
            rows_n <= kDraftLowbitMaxT && ep.head_tiles == nullptr &&
            (ep.kind == k::LinearEpilogue::StoreBf16 ||
             ep.kind == k::LinearEpilogue::ClampedRelu2)) {
            ++paths_.dense_nvfp4;
            k::mtp_nvfp4_cached_gemv(x, rows_n, dw.nvfp4, ep, s);
            return;
        }
        dense(x, rows_n, dw, ep, s);
    };

    // Project every row, including those needed only for cache append (1-launch fused embed+norm!).
    k::mtp_embed_gather_prepare_input(ctx_.weights->embedding().device, tokens, prev_hidden,
                                      mw.norm_e.data, mw.norm_h.data, T, tp, ctx_.tp_rank,
                                      ws.mtp_in, s);
    if (tp > 1) {
        // Packed prefill issues consecutive cache-only calls. Choose alternating
        // large slots even for short chunks, still sending only T rows. Batched
        // cache append uses its own small slot before the terminal projection.
        const auto slot_elems = cache_only && !batched ? max_elems : lin_elems;
        const auto lin_slot   = pick_ar_slot(cache_only ? 120 : 121, slot_elems);
        auto* tx              = handle.tx_buf_as<__nv_bfloat16>(lin_slot);
        mtp_dense(ws.mtp_in, T, mw.mtp_linear, k::linear_store_bf16(tx));
        comm::launch_tp2_allreduce_mtp_rms_norm(
            s, handle, lin_slot, tx, ws.mtp_res, T, mw.attn_norm.data, ws.norm_a,
            shortcut_all ? mw.moe.shortcut_norm.data : nullptr, shortcut_all ? ws.norm_b : nullptr);
    } else {
        mtp_dense(ws.mtp_in, T, mw.mtp_linear, k::linear_store_bf16(ws.mtp_res));
        k::mtp_rms_norm(ws.mtp_res, mw.attn_norm.data, T, ws.norm_a, s);
        if (shortcut_all) k::mtp_rms_norm(ws.mtp_res, mw.moe.shortcut_norm.data, T, ws.norm_b, s);
    }

    const auto pass = rows > k::kMoeDecodeMaxTokens ? Pass::Prefill : Pass::Decode;
    // Gate and down_proj are workspace-free BF16 GEMVs here. Only DSA can
    // use linear_ws, and routed experts use their own moe_decode allocation.
    const bool overlap = !cache_only && ctx_.aux_stream && fork_ev_ && join_ev_ &&
                         pass != Pass::Prefill && rows <= k::kLinearBf16GemvMaxTokens;

    std::uint32_t pslot     = 0u;
    __nv_bfloat16* attn_dst = ws.out_a;
    __nv_bfloat16* lat_dst  = ws.y_lat;
    __nv_bfloat16* residual = ws.mtp_res;
    bool moe_forked         = false;

    // Early Pass-0 MoE fork on do_last_only_single: ws.mtp_res[T-1] is already ready right after
    // mtp_linear, so overlap shortcut RMSNorm + routed MoE behind ALL T rows of dsa.qkv/kv_append!
    if (do_last_only_single && overlap) {
        residual = ws.mtp_res + (lin_elems - mixer_elems);
        if (tp > 1) {
            pslot    = pick_ar_slot(static_cast<std::int32_t>(comm::kMtpPackedSlot), packed_elems);
            attn_dst = handle.tx_buf_as<__nv_bfloat16>(pslot);
            lat_dst  = attn_dst + mixer_elems;
        }
        CUDA_CHECK(cudaEventRecord(fork_ev_, s));
        CUDA_CHECK(cudaStreamWaitEvent(ctx_.aux_stream, fork_ev_, 0));
        k::mtp_rms_norm(residual, mw.moe.shortcut_norm.data, 1, ws.norm_b, ctx_.aux_stream);
        run_moe_routed_partial(mw.moe, ws.norm_b, lat_dst, 1, pass, ctx_.aux_stream,
                               positions + (T - 1));
        CUDA_CHECK(cudaEventRecord(join_ev_, ctx_.aux_stream));
        moe_forked = true;
    }

    if (!shortcut_all) {
        const auto& st           = ctx_.state->dsa(kMtpCache);
        const std::int32_t q_dim = (kDsaHeads / tp) * kDsaHeadDim;
        // Nonterminal rows only need their KV and indexer K appended (fused single launch!).
        mtp_dense(ws.norm_a, T, mw.dsa.qkv, k::linear_store_bf16(ws.dsa_qkv));
        dense_bf16(ws.norm_a, T, mw.dsa.idx_kw, k::linear_store_bf16(ws.idx_kw), s);
        if (batched) {
            k::dsa_kv_and_indexer_prepare_batched(st.kv, ws.dsa_qkv, q_dim, nullptr, ws.idx_kw,
                                                  mw.dsa.idx_k_norm_w.data,
                                                  mw.dsa.idx_k_norm_b.data, positions, block_tables,
                                                  max_pages_per_seq, B, T_per_seq, st.indexer,
                                                  nullptr, nullptr, s);
        } else {
            k::dsa_kv_and_indexer_prepare(st.kv, ws.dsa_qkv, q_dim, nullptr, ws.idx_kw,
                                          mw.dsa.idx_k_norm_w.data, mw.dsa.idx_k_norm_b.data,
                                          positions, T, st.indexer, nullptr, nullptr, s,
                                          block_table);
        }
        if (cache_only) return;
    }

    if (do_last_only_batched) {
        const std::int32_t q_heads = kDsaHeads / tp;
        const std::int32_t qkv_ld  = (q_heads + 2) * kDsaHeadDim;
        k::dsa_gather_batched_last_rows(ws.mtp_res, ws.norm_a, ws.dsa_qkv, qkv_ld, ws.idx_kw,
                                        positions, ws.vision_chunk_pos, B, T_per_seq, s);
        k::mtp_rms_norm(ws.mtp_res, mw.moe.shortcut_norm.data, B, ws.norm_b, s);
    } else if (do_last_only_single && !moe_forked) {
        residual = ws.mtp_res + (lin_elems - mixer_elems);
        k::mtp_rms_norm(residual, mw.moe.shortcut_norm.data, 1, ws.norm_b, s);
    }

    if (overlap && !moe_forked) {
        if (tp > 1) {
            pslot    = pick_ar_slot(static_cast<std::int32_t>(comm::kMtpPackedSlot), packed_elems);
            attn_dst = handle.tx_buf_as<__nv_bfloat16>(pslot);
            lat_dst  = attn_dst + mixer_elems;
        }
        CUDA_CHECK(cudaEventRecord(fork_ev_, s));
        CUDA_CHECK(cudaStreamWaitEvent(ctx_.aux_stream, fork_ev_, 0));
        const std::int32_t* moe_pos =
            (moe_row_positions != nullptr)
                ? moe_row_positions
                : (do_last_only_batched ? ws.vision_chunk_pos
                                        : (do_last_only_single ? (positions + (T - 1)) : positions));
        run_moe_routed_partial(mw.moe, ws.norm_b, lat_dst, rows, pass, ctx_.aux_stream, moe_pos);
        CUDA_CHECK(cudaEventRecord(join_ev_, ctx_.aux_stream));
        moe_forked = true;
    }

    if (do_last_only_batched) {
        const auto& st               = ctx_.state->dsa(kMtpCache);
        const std::int32_t q_heads   = kDsaHeads / tp;
        const std::int32_t* pos_last = ws.vision_chunk_pos;
        const std::int32_t max_k     = std::min<std::int32_t>(
            ctx_.state->capacity(), std::max<std::int32_t>(1, max_keys));
        if (max_k > kIndexerTopK) {
            if (reuse_selected_from_prev) {
                k::dsa_indexer_reuse_update(pos_last, B, ws.dsa_selected, ws.dsa_counts, s,
                                            nullptr, nullptr, nullptr, block_tables,
                                            max_pages_per_seq, 1, B);
            } else {
                k::dsa_layernorm_3072(ws.norm_a, mw.dsa.idx_q_norm_w.data,
                                      mw.dsa.idx_q_norm_b.data, B, ws.idx_q_in, s);
                dense(ws.idx_q_in, B, mw.dsa.idx_wq_b, k::linear_store_bf16(ws.idx_q), s);
                k::dsa_indexer_prepare_batched(ws.idx_q, ws.idx_kw, mw.dsa.idx_k_norm_w.data,
                                               mw.dsa.idx_k_norm_b.data, pos_last, block_tables,
                                               max_pages_per_seq, B, 1, st.indexer, ws.idx_q_fp8,
                                               ws.idx_w_eff, s);
                run_dsa_score_topk(kMtpCache, st.indexer, pos_last, B, max_k, nullptr, true, B, 1,
                                   block_tables, max_pages_per_seq, false, {}, s);
            }
        }

        k::dsa_attention_batched(st.kv, ws.dsa_qkv, q_heads, pos_last, ws.dsa_selected,
                                 ws.dsa_counts, block_tables, max_pages_per_seq, B, 1, ws.attn_ws,
                                 ws.attn_ws_bytes, ws.dsa_attn_out, s);
        if (!overlap && tp > 1) {
            pslot    = pick_ar_slot(static_cast<std::int32_t>(comm::kMtpPackedSlot), packed_elems);
            attn_dst = handle.tx_buf_as<__nv_bfloat16>(pslot);
            lat_dst  = attn_dst + mixer_elems;
        }
        mtp_dense(ws.dsa_attn_out, B, mw.dsa.wo, k::linear_store_bf16(attn_dst));
    } else if (do_last_only_single) {
        const auto& st                 = ctx_.state->dsa(kMtpCache);
        const std::int32_t q_heads     = kDsaHeads / tp;
        const std::int32_t qkv_ld      = (q_heads + 2) * kDsaHeadDim;
        const std::int32_t last        = T - 1;
        const __nv_bfloat16* x_last    = ws.norm_a + static_cast<std::size_t>(last) * kHidden;
        const __nv_bfloat16* qkv_last  = ws.dsa_qkv + static_cast<std::size_t>(last) * qkv_ld;
        const __nv_bfloat16* kw_last   = ws.idx_kw + static_cast<std::size_t>(last) * kIndexerKwRows;
        const std::int32_t* pos_last   = positions + last;

        const std::int32_t max_k = std::min<std::int32_t>(
            ctx_.state->capacity(), std::max<std::int32_t>(1, max_keys));
        if (max_k > kIndexerTopK) {
            if (reuse_selected_from_prev) {
                k::dsa_indexer_reuse_update(pos_last, 1, ws.dsa_selected, ws.dsa_counts, s,
                                            nullptr, nullptr, nullptr, block_table,
                                            0, 1, 1);
            } else {
                k::dsa_layernorm_3072(x_last, mw.dsa.idx_q_norm_w.data, mw.dsa.idx_q_norm_b.data, 1,
                                      ws.idx_q_in, s);
                dense(ws.idx_q_in, 1, mw.dsa.idx_wq_b, k::linear_store_bf16(ws.idx_q), s);
                k::dsa_indexer_prepare(ws.idx_q, kw_last, mw.dsa.idx_k_norm_w.data,
                                       mw.dsa.idx_k_norm_b.data, pos_last, 1, st.indexer, ws.idx_q_fp8,
                                       ws.idx_w_eff, s, block_table);
                run_dsa_score_topk(kMtpCache, st.indexer, pos_last, 1, max_k, block_table, false,
                                   1, 1, nullptr, 0, false, {}, s);
            }
        }

        k::dsa_attention(st.kv, qkv_last, q_heads, pos_last, ws.dsa_selected, ws.dsa_counts, 1,
                         ws.attn_ws, ws.attn_ws_bytes, ws.dsa_attn_out, s, block_table);
        if (!overlap && tp > 1) {
            pslot    = pick_ar_slot(static_cast<std::int32_t>(comm::kMtpPackedSlot), packed_elems);
            attn_dst = handle.tx_buf_as<__nv_bfloat16>(pslot);
            lat_dst  = attn_dst + mixer_elems;
        }
        mtp_dense(ws.dsa_attn_out, 1, mw.dsa.wo, k::linear_store_bf16(attn_dst));
    } else {
        StepIo dsa_io{};
        dsa_io.pass              = pass;
        dsa_io.T                 = T;
        dsa_io.positions         = positions;
        dsa_io.last_position     = std::max(0, max_keys - 1);
        dsa_io.block_table       = block_table;
        dsa_io.batched           = batched;
        dsa_io.B                 = B;
        dsa_io.T_per_seq         = T_per_seq;
        dsa_io.block_tables      = block_tables;
        dsa_io.max_pages_per_seq = max_pages_per_seq;
        dsa_io.tree              = tree;
        if (!overlap && tp > 1) {
            run_dsa(mw.dsa, kMtpCache, static_cast<std::int32_t>(comm::kMtpPackedSlot), ws.norm_a,
                    ws.out_a, dsa_io, s, nullptr, false, reuse_selected_from_prev, &pslot,
                    packed_elems, /*use_mtp_cached_nvfp4=*/true);
            attn_dst = handle.tx_buf_as<__nv_bfloat16>(pslot);
            lat_dst  = attn_dst + mixer_elems;
        } else {
            run_dsa(mw.dsa, kMtpCache, static_cast<std::int32_t>(comm::kMtpPackedSlot), ws.norm_a,
                    ws.out_a, dsa_io, s, attn_dst, false, reuse_selected_from_prev, nullptr, 0,
                    /*use_mtp_cached_nvfp4=*/true);
        }
    }

    if (moe_forked) {
        CUDA_CHECK(cudaStreamWaitEvent(s, join_ev_, 0));
    } else {
        const std::int32_t* moe_pos =
            (moe_row_positions != nullptr)
                ? moe_row_positions
                : (do_last_only_batched ? ws.vision_chunk_pos
                                        : (do_last_only_single ? (positions + (T - 1)) : positions));
        run_moe_routed_partial(mw.moe, ws.norm_b, lat_dst, rows, pass, s, moe_pos);
    }

    if (tp > 1) {
        comm::launch_tp2_allreduce_mtp_add_rms_norm(
            s, handle, pslot, attn_dst, residual, rows, mw.ffn_norm.data, ws.norm_a, ws.y_lat_norm,
            mw.moe.latent_norm.data);
        // run_moe_finish normally selects slot_id + 1 for the combined partial.
        const auto ffn_slot = pick_ar_slot(124, mixer_elems);
        auto* tx            = handle.tx_buf_as<__nv_bfloat16>(ffn_slot);
        run_moe_finish(mw.moe, 123, ws.norm_a, ws.y_lat, ws.out_a, rows, overlap, s, false, tx,
                       /*latent_norm_fused=*/true, /*is_mtp=*/true);
        comm::launch_tp2_allreduce_mtp_add_rms_norm(
            s, handle, ffn_slot, tx, residual, rows, mw.final_norm.data, ws.mtp_hid);
    } else {
        k::mtp_add_rms_norm(residual, ws.out_a, nullptr, mw.ffn_norm.data, rows, ws.norm_a, s);
        run_moe_finish(mw.moe, 123, ws.norm_a, ws.y_lat, ws.out_a, rows, overlap, s, false, nullptr,
                       false, /*is_mtp=*/true);
        k::mtp_add_rms_norm(residual, ws.out_a, nullptr, mw.final_norm.data, rows, ws.mtp_hid, s);
    }
}

}  // namespace chonkengine::model
