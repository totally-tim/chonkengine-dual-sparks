// CUDA event micro-profiler for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on TP=1 / TP=2.
// Supports both full graphed throughput benchmarking and `--breakdown` per-stage microsecond profiling
// across WideRes, 32 GDP layers, 8 DSA layers, 4 Dense FFNs, 28 Shortcut Latent MXFP4 MoE layers,
// RoCEv2 AllReduce, lm_head, and 3-token MTP!

#include "comm/allreduce_kernels.cuh"
#include "comm/tp_config.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dsa/dsa.h"
#include "kernels/dsa/dsa_plan.h"
#include "kernels/gdp/gdp.h"
#include "kernels/head/head.h"
#include "kernels/linear/blood_ptx_kernels.h"
#include "kernels/linear/coalesced_mma.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/q5_q6_v5.h"
#include "kernels/moe/moe.h"
#include "kernels/mtp/mtp.h"
#include "kernels/wide_res/wide_res.h"
#include "model/batch_step_runner.h"
#include "model/runtime.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace chonkengine;

namespace {

struct EventTimer {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    EventTimer() {
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
    }
    ~EventTimer() {
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
    }
    template <class Fn>
    double measure_us(cudaStream_t s, Fn&& fn) {
        CUDA_CHECK(cudaEventRecord(e0, s));
        fn();
        CUDA_CHECK(cudaEventRecord(e1, s));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return static_cast<double>(ms) * 1000.0;
    }
};

void profile_dsa_score_topk(model::ModelRuntime& rt,
                            int32_t dsa_idx,
                            const kernels::DsaIndexerCache& idx_cache,
                            int32_t T,
                            int32_t max_k,
                            cudaStream_t s) {
    using namespace dims;
    namespace k = chonkengine::kernels;
    auto& ws        = rt.ws();
    auto& st        = rt.state();
    const int tp    = rt.tp_size();
    const int rank  = rt.tp_rank();
    auto* comm      = rt.comm();
    const int32_t* bt = st.block_table_slot(0);

    if (!k::dsa_use_tp2_shard(tp, max_k) || comm == nullptr) {
        k::dsa_indexer_score_topk(ws.idx_q_fp8, ws.idx_w_eff, idx_cache, ws.positions, T, max_k,
                                  ws.score_ws, ws.score_ws_bytes, ws.dsa_selected, ws.dsa_counts, s,
                                  bt);
        return;
    }

    constexpr std::size_t kRowPairBytes =
        static_cast<std::size_t>(kIndexerTopK) * sizeof(k::DsaScorePos);
    constexpr int32_t kChunkRows = k::kStreamMaxQChunk;
    const auto handle            = comm->device_handle();
    const uint32_t small_slot =
        comm::dsa_exchange_small_slot(static_cast<uint32_t>(dsa_idx));
    if (T <= kChunkRows) {
        const std::size_t bytes = static_cast<std::size_t>(T) * kRowPairBytes;
        const uint32_t slot     = (bytes <= comm::kSmallSlotBytes) ? small_slot
                                                                   : comm->alloc_large_ar_slot();
        auto* tx_pairs          = handle.tx_buf_as<k::DsaScorePos>(slot);
        auto* rx_pairs          = handle.rx_buf_as<k::DsaScorePos>(slot);

        k::dsa_indexer_score_topk_sharded(ws.idx_q_fp8, ws.idx_w_eff, idx_cache, ws.positions, T,
                                          max_k, rank, ws.score_ws, ws.score_ws_bytes, tx_pairs, s,
                                          bt);
        comm::launch_tp2_exchange_bytes(s, handle, slot, tx_pairs, rx_pairs, bytes);

        const k::DsaScorePos* even_pairs = (rank == 0) ? tx_pairs : rx_pairs;
        const k::DsaScorePos* odd_pairs  = (rank == 0) ? rx_pairs : tx_pairs;
        k::dsa_indexer_merge_topk_pairs(even_pairs, odd_pairs, ws.positions, T, ws.dsa_selected,
                                        ws.dsa_counts, s);
        return;
    }

    const uint32_t s0      = comm->alloc_large_ar_slot();
    const uint32_t s2      = comm->alloc_large_ar_slot();
    const uint32_t ring[3] = {s0, comm::kDsaPrefillExchangeSlot, s2};

    int32_t prev_base      = 0;
    int32_t prev_chunk     = std::min<int32_t>(T, kChunkRows);
    std::size_t prev_bytes = static_cast<std::size_t>(prev_chunk) * kRowPairBytes;
    uint32_t prev_slot     = ring[0];
    auto* prev_tx          = handle.tx_buf_as<k::DsaScorePos>(prev_slot);
    auto* prev_rx          = handle.rx_buf_as<k::DsaScorePos>(prev_slot);

    k::dsa_indexer_score_topk_sharded(ws.idx_q_fp8, ws.idx_w_eff, idx_cache, ws.positions,
                                      prev_chunk, max_k, rank, ws.score_ws, ws.score_ws_bytes,
                                      prev_tx, s, bt);
    comm::launch_tp2_exchange_publish(s, handle, prev_slot, prev_tx, prev_bytes);

    int ring_idx = 1;
    for (int32_t base = prev_chunk; base < T;) {
        const int32_t chunk     = std::min<int32_t>(T - base, kChunkRows);
        const std::size_t bytes = static_cast<std::size_t>(chunk) * kRowPairBytes;
        const uint32_t slot     = ring[ring_idx];
        ring_idx                = (ring_idx == 2) ? 0 : (ring_idx + 1);
        auto* tx_pairs          = handle.tx_buf_as<k::DsaScorePos>(slot);
        auto* rx_pairs          = handle.rx_buf_as<k::DsaScorePos>(slot);

        k::dsa_indexer_score_topk_sharded(
            ws.idx_q_fp8 + static_cast<int64_t>(base) * kIndexerQRows,
            ws.idx_w_eff + static_cast<int64_t>(base) * kIndexerHeads, idx_cache,
            ws.positions + base, chunk, max_k, rank, ws.score_ws, ws.score_ws_bytes, tx_pairs, s,
            bt);

        comm::launch_tp2_exchange_wait(s, handle, prev_slot, prev_rx, prev_bytes);
        const k::DsaScorePos* even_pairs = (rank == 0) ? prev_tx : prev_rx;
        const k::DsaScorePos* odd_pairs  = (rank == 0) ? prev_rx : prev_tx;
        k::dsa_indexer_merge_topk_pairs(
            even_pairs, odd_pairs, ws.positions + prev_base, prev_chunk,
            ws.dsa_selected + static_cast<int64_t>(prev_base) * kIndexerTopK,
            ws.dsa_counts + prev_base, s);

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
    const k::DsaScorePos* even_pairs = (rank == 0) ? prev_tx : prev_rx;
    const k::DsaScorePos* odd_pairs  = (rank == 0) ? prev_rx : prev_tx;
    k::dsa_indexer_merge_topk_pairs(
        even_pairs, odd_pairs, ws.positions + prev_base, prev_chunk,
        ws.dsa_selected + static_cast<int64_t>(prev_base) * kIndexerTopK,
        ws.dsa_counts + prev_base, s);
    if (prev_slot == s0) {
        (void)comm->alloc_large_ar_slot();
    }
}

void run_stage_breakdown(model::ModelRuntime& rt, int32_t T, int32_t pos0) {
    using namespace dims;
    namespace k = chonkengine::kernels;

    cudaStream_t s  = rt.stream();
    auto& ws        = rt.ws();
    auto& st        = rt.state();
    const auto& wts = rt.weights();
    const int tp    = rt.tp_size();
    auto* comm      = rt.comm();
    auto* cublas    = &rt.forward();
    (void)cublas;
    k::CublasLtContext cublas_ctx;

    auto dense = [&](const __nv_bfloat16* x, int32_t rows, const model::DenseWeight& w,
                     const k::LinearEpilogueParams& ep) {
        if (w.reads_lowbit(rows)) {
            if (w.is_q6_split()) {
                k::linear_q6_split(x, rows, w.q6_split, ep, s);
            } else if (w.is_q6()) {
                k::linear_q6(x, rows, w.q6, ep, s);
            } else if (w.is_q5_aligned8x16()) {
                static const bool use_blood_ptx = []() {
                    const char* e = std::getenv("CHONKENGINE_BLOOD_PTX");
                    return e == nullptr || std::strcmp(e, "0") != 0;
                }();
                if (use_blood_ptx && ep.kind == k::LinearEpilogue::StoreBf16 && rows <= 4 &&
                    blood_ptx::can_dispatch_q5_aligned8x16(rows, w.q5_aligned8x16.n, w.q5_aligned8x16.k)) {
                    CUDA_CHECK(blood_ptx::launch_q5_aligned8x16(
                        x, w.q5_aligned8x16.data, w.q5_aligned8x16.row_scales, ep.out, rows,
                        w.q5_aligned8x16.n, w.q5_aligned8x16.k, false, s, true));
                } else {
                    k::linear_q5_aligned8x16(x, rows, w.q5_aligned8x16, ep, s);
                }
            } else if (w.is_q5()) {
                k::linear_q5(x, rows, w.q5, ep, s);
            } else if (w.is_e2m3()) {
                k::linear_e2m3(x, rows, w.e2m3, ep, ws.linear_ws, ws.linear_ws_bytes, s);
            } else {
                k::linear_nvfp4(x, rows, w.nvfp4, ep, s);
            }
        } else if (w.is_mxfp8()) {
            k::linear_mxfp8(x, rows, w.mxfp8, ep, ws.linear_ws, ws.linear_ws_bytes, s);
        } else {
            k::linear_bf16(x, rows, w.bf16, ep, &cublas_ctx, ws.linear_ws, ws.linear_ws_bytes, s);
        }
    };
    auto dense_bf16 = [&](const __nv_bfloat16* x, int32_t rows, const k::Bf16Weight& w,
                          const k::LinearEpilogueParams& ep) {
        k::linear_bf16(x, rows, w, ep, &cublas_ctx, ws.linear_ws, ws.linear_ws_bytes, s);
    };
    auto ar = [&](uint32_t slot, const __nv_bfloat16* in, __nv_bfloat16* out, std::size_t elems) {
        if (tp > 1) comm::launch_tp2_allreduce_bf16(s, comm->device_handle(), slot, in, out, elems);
    };

    std::vector<int32_t> h_tok(static_cast<std::size_t>(T));
    std::vector<int32_t> h_pos(static_cast<std::size_t>(T));
    for (int i = 0; i < T; ++i) {
        h_tok[static_cast<std::size_t>(i)] = 1000 + ((i * 137) % 4096);
        h_pos[static_cast<std::size_t>(i)] = pos0 + i;
    }
    CUDA_CHECK(cudaMemcpyAsync(ws.tokens, h_tok.data(), static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(ws.positions, h_pos.data(), static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, s));
    k::GdpStepControl ctrl{0, 0, T, 0};
    CUDA_CHECK(cudaMemcpyAsync(st.gdp_control(), &ctrl, sizeof(ctrl), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));

    EventTimer tm;
    std::map<std::string, double> us;

    // Warmup one full trunk pass first, then time actual fused run_trunk!
    model::StepIo warm{};
    warm.pass           = (T == 1) ? model::Pass::Decode : model::Pass::Verify;
    warm.T              = T;
    warm.tokens         = ws.tokens;
    warm.positions      = ws.positions;
    warm.block_table    = st.block_table_slot(0);
    warm.last_position  = pos0 + T - 1;
    warm.compute_logits = true;
    rt.forward().run_trunk(warm, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    constexpr int kReps = 5;
    if (tp > 1 && comm != nullptr) comm->reset_comm_wait_stats();
    const uint64_t ar_seq_before = (tp > 1 && comm != nullptr) ? comm->device_ar_seq() : 0ull;
    double fused_trunk_us = 0.0;
    for (int rep = 0; rep < kReps; ++rep) {
        fused_trunk_us += tm.measure_us(s, [&] { rt.forward().run_trunk(warm, s); });
    }
    const comm::CommWaitStats fused_wait =
        (tp > 1 && comm != nullptr) ? comm->comm_wait_stats() : comm::CommWaitStats{};
    const uint64_t fused_ar_ops =
        (tp > 1 && comm != nullptr) ? (fused_wait.ar_ops - ar_seq_before) : 0ull;
    for (int rep = 0; rep < kReps; ++rep) {
        us["01_embed_wideres"] += tm.measure_us(s, [&] {
            k::wide_res_embed_gather(wts.embedding().device, ws.tokens, T, ws.X, nullptr, s);
            const auto& L0 = wts.layer(0);
            k::WideResReadParams r1{L0.attn_conn.read_logit.data, L0.attn_norm.data, ws.norm_a};
            k::wide_res_read_norm(ws.X, T, r1, {}, s);
        });

        for (int b = 0; b < kLayers; ++b) {
            const auto& L        = wts.layer(b);
            const bool pack_ar   = (L.spec.ffn_kind == FfnKind::Moe && tp > 1);
            const uint32_t pslot = static_cast<uint32_t>((b * 3) & 127);
            __nv_bfloat16* tx =
                (tp > 1) ? comm->device_handle().tx_buf_as<__nv_bfloat16>(pslot) : ws.out_a;

            if (!L.spec.is_dsa) {
                const auto& w = L.gdp;
                const int gi  = L.spec.gdp_idx;
                us["02a_gdp_qkvg_x32"] += tm.measure_us(s, [&] {
                    dense(ws.norm_a, T, w.wqkv_gate, k::linear_store_bf16(ws.gdp_qkv_gate));
                });
                us["02b_gdp_db_x32"] += tm.measure_us(s, [&] {
                    k::linear_bf16_gdp_decay_beta_gating(ws.norm_a, T, w.w_decay_beta, w.A_log.data,
                                                         w.dt_bias.data, ws.gdp_g, ws.gdp_beta,
                                                         &cublas_ctx, ws.linear_ws,
                                                         ws.linear_ws_bytes, s);
                });
                us["02c_gdp_conv_rec_norm_x32"] += tm.measure_us(s, [&] {
                    if (T == 1) {
                        k::gdp_decode_fused(ws.gdp_qkv_gate, w.conv.data, ws.gdp_g, ws.gdp_beta,
                                            w.o_norm.data, st.gdp_pool(), gi, st.gdp_control(),
                                            ws.gdp_normed, nullptr, nullptr, s, ws.linear_ws,
                                            ws.linear_ws_bytes);
                    } else {
                        k::gdp_record_fused(ws.gdp_qkv_gate, w.conv.data, ws.gdp_g, ws.gdp_beta,
                                            w.o_norm.data, st.gdp_pool(), gi, st.gdp_control(),
                                            st.gdp_records(), T, ws.gdp_normed, nullptr, nullptr, s,
                                            ws.linear_ws, ws.linear_ws_bytes);
                    }
                });
                us["02d_gdp_wo_x32"] += tm.measure_us(s, [&] {
                    dense(ws.gdp_normed, T, w.wo, k::linear_store_bf16(tx));
                });
            } else {
                const auto& w       = L.dsa;
                const auto& dst     = st.dsa(L.spec.dsa_idx);
                const int32_t qh    = kDsaHeads / tp;
                const int32_t q_dim = qh * kDsaHeadDim;
                us["03a_dsa_qkv_idxproj_x8"] += tm.measure_us(s, [&] {
                    dense(ws.norm_a, T, w.qkv, k::linear_store_bf16(ws.dsa_qkv));
                    k::dsa_layernorm_3072(ws.norm_a, w.idx_q_norm_w.data, w.idx_q_norm_b.data, T,
                                          ws.idx_q_in, s);
                    dense(ws.idx_q_in, T, w.idx_wq_b, k::linear_store_bf16(ws.idx_q));
                    dense_bf16(ws.norm_a, T, w.idx_kw, k::linear_store_bf16(ws.idx_kw));
                });
                us["03b_dsa_kv_idx_attn_x8"] += tm.measure_us(s, [&] {
                    k::dsa_kv_append(dst.kv, ws.dsa_qkv, q_dim, ws.positions, T, s,
                                     st.block_table_slot(0));
                    k::dsa_indexer_prepare(ws.idx_q, ws.idx_kw, w.idx_k_norm_w.data,
                                           w.idx_k_norm_b.data, ws.positions, T, dst.indexer,
                                           ws.idx_q_fp8, ws.idx_w_eff, s, st.block_table_slot(0));
                    profile_dsa_score_topk(rt, L.spec.dsa_idx, dst.indexer, T, pos0 + T, s);
                    k::dsa_attention(dst.kv, ws.dsa_qkv, qh, ws.positions, ws.dsa_selected,
                                     ws.dsa_counts, T, ws.attn_ws, ws.attn_ws_bytes,
                                     ws.dsa_attn_out, s, st.block_table_slot(0));
                });
                us["03c_dsa_wo_x8"] += tm.measure_us(s, [&] {
                    dense(ws.dsa_attn_out, T, w.wo, k::linear_store_bf16(tx));
                });
            }

            if (L.spec.ffn_kind == FfnKind::Moe) {
                __nv_bfloat16* lat_dst =
                    pack_ar ? (tx + static_cast<std::size_t>(T) * kHidden) : ws.y_lat;
                us["05a_moe_gate_down_x28"] += tm.measure_us(s, [&] {
                    if (k::can_dispatch_coalesced_gate_down(T, L.moe.gate, L.moe.down_proj)) {
                        k::linear_bf16_gate_down_coalesced_mma(ws.norm_b, T, L.moe.gate,
                                                               L.moe.down_proj, ws.router, ws.h_lat,
                                                               s);
                    } else {
                        k::linear_bf16_gate_down(ws.norm_b, T, L.moe.gate, L.moe.down_proj,
                                                 ws.router, ws.h_lat, &cublas_ctx, ws.linear_ws,
                                                 ws.linear_ws_bytes, s);
                    }
                });
                if (L.moe.experts.has_v5_decode()) {
                    us["05b_moe_fused_v5_x28"] += tm.measure_us(s, [&] {
                        k::moe_route(ws.router, L.moe.router_biases.data, T, ws.moe_decode.idx,
                                     ws.moe_decode.wts, s);
                        k::moe_decode_fused_v5(ws.h_lat, T, L.moe.experts, lat_dst, ws.moe_decode,
                                               s);
                    });
                } else {
                    us["05b_moe_route_up_x28"] += tm.measure_us(s, [&] {
                        k::moe_route(ws.router, L.moe.router_biases.data, T, ws.moe_decode.idx,
                                     ws.moe_decode.wts, s);
                        if (T >= 2) k::moe_group_decode(ws.moe_decode.idx, T, ws.moe_decode, s);
                        k::moe_up_decode(ws.h_lat, T, ws.moe_decode.idx, L.moe.experts,
                                         ws.moe_decode.act, s, &ws.moe_decode);
                    });
                    us["05c_moe_down_comb_x28"] += tm.measure_us(s, [&] {
                        k::moe_down_combine_decode(ws.moe_decode.act, T, ws.moe_decode.idx,
                                                   ws.moe_decode.wts, L.moe.experts, lat_dst, s,
                                                   &ws.moe_decode);
                    });
                }
            }

            if (tp > 1) {
                const std::size_t elems = static_cast<std::size_t>(T) *
                                          (pack_ar ? (kHidden + kExpertLatent) : kHidden);
                us["06_allreduce_all"] += tm.measure_us(
                    s, [&] { ar(pslot, tx, pack_ar ? ws.ar_pack : ws.out_a, elems); });
            }

            const __nv_bfloat16* mixer_out = pack_ar ? ws.ar_pack : ws.out_a;
            const __nv_bfloat16* y_lat     = pack_ar ? (ws.ar_pack + static_cast<std::size_t>(T) * kHidden) : ws.y_lat;

            if (L.spec.ffn_kind == FfnKind::None) {
                us["01_embed_wideres"] += tm.measure_us(s, [&] {
                    k::WideResWriteParams aw{mixer_out, nullptr, L.attn_conn.write_logit.data,
                                             L.attn_conn.retention_logit.data, kWideResMaxForget};
                    const auto& N = wts.layer(b + 1);
                    k::WideResReadParams r1{N.attn_conn.read_logit.data, N.attn_norm.data, ws.norm_a};
                    k::WideResReadParams r2{};
                    if (N.spec.ffn_kind == FfnKind::Moe) {
                        r2 = {N.moe.shortcut_read_logit.data, N.moe.shortcut_norm.data, ws.norm_b};
                    }
                    k::wide_res_write_read_norm(ws.X, T, aw, r1, r2, s);
                });
                continue;
            }

            us["01_embed_wideres"] += tm.measure_us(s, [&] {
                k::WideResWriteParams aw{mixer_out, nullptr, L.attn_conn.write_logit.data,
                                         L.attn_conn.retention_logit.data, kWideResMaxForget};
                k::WideResReadParams fr{L.ffn_conn.read_logit.data, L.ffn_norm.data, ws.norm_a};
                if (T > 8) {
                    fr.out_mx_codes  = ws.norm_a_q;
                    fr.out_mx_scales = ws.norm_a_s;
                }
                k::wide_res_write_read_norm(ws.X, T, aw, fr, {}, s);
            });

            const uint32_t fslot = static_cast<uint32_t>((b * 3 + 1) & 127);
            __nv_bfloat16* ftx =
                (tp > 1) ? comm->device_handle().tx_buf_as<__nv_bfloat16>(fslot) : ws.out_a;

            if (L.spec.ffn_kind == FfnKind::Dense) {
                us["04_dense_ffn_x4"] += tm.measure_us(s, [&] {
                    dense(ws.norm_a, T, L.dense_ffn.w1,
                          k::linear_clamped_relu2(ws.ffn_h, kClampedRelu2Max));
                    dense(ws.ffn_h, T, L.dense_ffn.w2, k::linear_store_bf16(ftx));
                });
                if (tp > 1) {
                    us["06_allreduce_all"] += tm.measure_us(
                        s, [&] { ar(fslot, ftx, ws.out_a, static_cast<std::size_t>(T) * kHidden); });
                }
            } else {
                us["05d_moe_latnorm_up_x28"] += tm.measure_us(s, [&] {
                    k::moe_latent_rms_norm(y_lat, L.moe.latent_norm.data, T, ws.y_lat_norm, s, tp,
                                           rt.tp_rank());
                });
                us["05e_moe_shared_x28"] += tm.measure_us(s, [&] {
                    auto align256 = [](std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; };
                    const std::size_t hc_bytes =
                        align256(static_cast<std::size_t>(T) * static_cast<std::size_t>(L.moe.shared_w1.n));
                    const std::size_t hs_bytes =
                        align256(static_cast<std::size_t>(T) * static_cast<std::size_t>(L.moe.shared_w1.n >> 5));
                    if (T > 8 && L.moe.shared_w1.is_e2m3() && L.moe.shared_w1.reads_lowbit(T) &&
                        L.moe.shared_w2.is_e2m3() && L.moe.shared_w2.reads_lowbit(T) &&
                        hc_bytes + hs_bytes <= ws.linear_ws_bytes &&
                        k::can_dispatch_e2m3_prequantized(
                            T, L.moe.shared_w1.e2m3,
                            k::linear_clamped_relu2_mxfp8(nullptr, nullptr, kClampedRelu2Max))) {
                        auto* h_codes  = static_cast<std::uint8_t*>(ws.linear_ws);
                        auto* h_scales = h_codes + hc_bytes;
                        const auto ep1 = k::linear_clamped_relu2_mxfp8(h_codes, h_scales, kClampedRelu2Max);
                        k::linear_e2m3_prequantized(ws.norm_a_q, ws.norm_a_s, T,
                                                    L.moe.shared_w1.e2m3, ep1, s);
                        if (k::can_dispatch_e2m3_plus_bf16_prequantized(T, L.moe.shared_w2.e2m3,
                                                                        L.moe.up_proj)) {
                            k::linear_e2m3_plus_bf16_prequantized(
                                h_codes, h_scales, L.moe.shared_w2.e2m3, ws.y_lat_norm,
                                L.moe.up_proj, T, ftx, s);
                        } else {
                            k::linear_e2m3_prequantized(h_codes, h_scales, T, L.moe.shared_w2.e2m3,
                                                        k::linear_store_bf16(ftx), s);
                            dense_bf16(ws.y_lat_norm, T, L.moe.up_proj, k::linear_add_bf16(ftx));
                        }
                    } else if (T > 8 && L.moe.shared_w1.is_mxfp8() && !L.moe.shared_w1.reads_lowbit(T) &&
                        L.moe.shared_w2.is_mxfp8() && !L.moe.shared_w2.reads_lowbit(T) &&
                        hc_bytes + hs_bytes <= ws.linear_ws_bytes) {
                        auto* h_codes  = static_cast<std::uint8_t*>(ws.linear_ws);
                        auto* h_scales = h_codes + hc_bytes;
                        const auto ep1 = k::linear_clamped_relu2_mxfp8(h_codes, h_scales, kClampedRelu2Max);
                        if (k::can_dispatch_coalesced_mma_mxfp8(T, L.moe.shared_w1.mxfp8, ep1)) {
                            k::linear_mxfp8_coalesced_mma(ws.norm_a_q, ws.norm_a_s, T,
                                                          L.moe.shared_w1.mxfp8, ep1, s);
                        } else {
                            k::linear_mxfp8_prequantized(ws.norm_a_q, ws.norm_a_s, T,
                                                         L.moe.shared_w1.mxfp8, ep1, s);
                        }
                        if (k::can_dispatch_coalesced_w2_plus_up(T, L.moe.shared_w2.mxfp8, L.moe.up_proj)) {
                            k::linear_mxfp8_plus_bf16_coalesced_mma(
                                h_codes, h_scales, L.moe.shared_w2.mxfp8, ws.y_lat_norm,
                                L.moe.up_proj, T, ftx, s);
                        } else {
                            k::linear_mxfp8_prequantized(h_codes, h_scales, T, L.moe.shared_w2.mxfp8,
                                                         k::linear_store_bf16(ftx), s);
                            dense_bf16(ws.y_lat_norm, T, L.moe.up_proj, k::linear_add_bf16(ftx));
                        }
                    } else {
                        dense(ws.norm_a, T, L.moe.shared_w1,
                              k::linear_clamped_relu2(ws.ffn_h, kClampedRelu2Max));
                        if (T <= 8 && L.moe.shared_w2.is_e2m3() && L.moe.shared_w2.reads_lowbit(T)) {
                            k::linear_e2m3_plus_bf16(ws.ffn_h, L.moe.shared_w2.e2m3, ws.y_lat_norm,
                                                     L.moe.up_proj, T, ftx, &cublas_ctx, ws.linear_ws,
                                                     ws.linear_ws_bytes, s);
                        } else if (T <= 8 && L.moe.shared_w2.is_mxfp8() && !L.moe.shared_w2.reads_lowbit(T)) {
                            k::linear_mxfp8_plus_bf16(ws.ffn_h, L.moe.shared_w2.mxfp8, ws.y_lat_norm,
                                                      L.moe.up_proj, T, ftx, &cublas_ctx, ws.linear_ws,
                                                      ws.linear_ws_bytes, s);
                        } else {
                            dense(ws.ffn_h, T, L.moe.shared_w2, k::linear_store_bf16(ftx));
                            dense_bf16(ws.y_lat_norm, T, L.moe.up_proj, k::linear_add_bf16(ftx));
                        }
                    }
                });
                if (tp > 1) {
                    us["06_allreduce_all"] += tm.measure_us(
                        s, [&] { ar(fslot, ftx, ws.out_a, static_cast<std::size_t>(T) * kHidden); });
                }
            }

            us["01_embed_wideres"] += tm.measure_us(s, [&] {
                k::WideResWriteParams fw{ws.out_a, nullptr,
                                         L.ffn_conn.write_logit.data,
                                         L.ffn_conn.retention_logit.data, kWideResMaxForget};
                k::WideResReadParams r1{}, r2{};
                if (b + 1 < kLayers) {
                    const auto& N = wts.layer(b + 1);
                    r1            = {N.attn_conn.read_logit.data, N.attn_norm.data, ws.norm_a};
                    if (N.spec.ffn_kind == FfnKind::Moe) {
                        r2 = {N.moe.shortcut_read_logit.data, N.moe.shortcut_norm.data, ws.norm_b};
                    }
                } else {
                    r1 = {wts.readout_logit().data, wts.final_norm().data, ws.hidden};
                }
                k::wide_res_write_read_norm(ws.X, T, fw, r1, r2, s);
            });
        }

        us["07_lm_head"] += tm.measure_us(s, [&] {
            rt.forward().lm_head(ws.hidden, T, ws.logits, s);
        });
        if (T > 1) {
            us["08_gdp_fold"] += tm.measure_us(s, [&] {
                k::gdp_fold(st.gdp_pool(), st.gdp_records(), st.gdp_control(), T, s);
            });
        }
    }

    if (rt.tp_rank() == 0) {
        double total = 0.0;
        for (const auto& [k_name, v] : us) total += v / kReps;
        std::cout << std::fixed << std::setprecision(2)
                  << "\n=== STAGE BREAKDOWN (T=" << T << ", tp=" << tp
                  << ", fp8_gdp=" << rt.options().fp8_gdp
                  << ", fp8_head=" << rt.options().fp8_lm_head << ") ===\n";
        for (const auto& [k_name, v] : us) {
            const double ms = (v / kReps) / 1000.0;
            std::cout << "  " << std::left << std::setw(28) << k_name << std::right << std::setw(7)
                      << ms << " ms (" << std::setw(5) << (100.0 * (v / kReps) / total) << "%)\n";
        }
        std::cout << "  " << std::left << std::setw(28) << "TOTAL_SUM" << std::right << std::setw(7)
                  << (total / 1000.0) << " ms\n";
        std::cout << "  " << std::left << std::setw(28) << "FUSED_RUN_TRUNK" << std::right << std::setw(7)
                  << ((fused_trunk_us / kReps) / 1000.0) << " ms\n";
        if (tp > 1) {
            const double wait_ms = (static_cast<double>(fused_wait.wait_ns) / kReps) / 1e6;
            std::cout << "  " << std::left << std::setw(28) << "RDMA_TRAILER_WAIT" << std::right
                      << std::setw(7) << wait_ms << " ms (misses="
                      << (fused_wait.wait_misses / kReps) << "/" << (fused_ar_ops / kReps)
                      << " ops/step)\n";
        }
    }
}

void run_tree_verify_breakdown(model::ModelRuntime& rt, int32_t pos0) {
    using namespace dims;
    namespace k = chonkengine::kernels;

    cudaStream_t s  = rt.stream();
    auto& ws        = rt.ws();
    auto& st        = rt.state();
    const auto& wts = rt.weights();
    const int tp    = rt.tp_size();
    auto* comm      = rt.comm();

    constexpr int32_t T = 4;  // Tree-4(2+1): [root=0, a1=1->a2=2, b1=3]
    const int32_t br_a[2] = {1042, 1088};
    const int32_t br_b[1] = {2077};
    k::SpecTreeDesc h_tree = k::spec_tree_make_depth1_top2(1000, br_a, 2, br_b, 1, /*point_mass=*/true);
    h_tree.active_slot     = 0;
    h_tree.pos0            = pos0;
    k::SpecTreeCommit h_cm{};
    h_cm.count       = 3;
    h_cm.active_slot = 0;
    h_cm.pos0        = pos0;
    h_cm.path[0]     = 0;
    h_cm.path[1]     = 1;
    h_cm.path[2]     = 2;

    DeviceBuffer d_tree(sizeof(h_tree)), d_cm(sizeof(h_cm));
    CUDA_CHECK(cudaMemcpyAsync(d_tree.p, &h_tree, sizeof(h_tree), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_cm.p, &h_cm, sizeof(h_cm), cudaMemcpyHostToDevice, s));

    int32_t h_pos[T] = {pos0, pos0 + 1, pos0 + 2, pos0 + 1};
    CUDA_CHECK(cudaMemcpyAsync(ws.tokens, h_tree.tokens, T * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(ws.positions, h_pos, T * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));

    model::StepIo warm{};
    warm.pass                 = model::Pass::Verify;
    warm.T                    = T;
    warm.tokens               = ws.tokens;
    warm.positions            = ws.positions;
    warm.block_table          = st.block_table_slot(0);
    warm.last_position        = pos0 + T - 1;
    warm.tree                 = static_cast<const k::SpecTreeDesc*>(d_tree.p);
    warm.gdp_anchor0_in_place = true;
    warm.compute_logits       = true;
    rt.forward().run_trunk(warm, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    EventTimer tm;
    constexpr int kReps = 5;
    if (tp > 1 && comm != nullptr) comm->reset_comm_wait_stats();
    const uint64_t ar_seq_before = (tp > 1 && comm != nullptr) ? comm->device_ar_seq() : 0ull;
    double fused_tree_us = 0.0;
    for (int rep = 0; rep < kReps; ++rep) {
        fused_tree_us += tm.measure_us(s, [&] { rt.forward().run_trunk(warm, s); });
    }
    const comm::CommWaitStats fused_wait =
        (tp > 1 && comm != nullptr) ? comm->comm_wait_stats() : comm::CommWaitStats{};
    const uint64_t fused_ar_ops =
        (tp > 1 && comm != nullptr) ? (fused_wait.ar_ops - ar_seq_before) : 0ull;

    double gdp_tree_us = 0.0;
    double gdp_fold_us = 0.0;
    for (int rep = 0; rep < kReps; ++rep) {
        for (int b = 0; b < kLayers; ++b) {
            const auto& L = wts.layer(b);
            if (L.spec.is_dsa) continue;
            const auto& w = L.gdp;
            const int gi  = L.spec.gdp_idx;
            gdp_tree_us += tm.measure_us(s, [&] {
                k::gdp_tree_verify_fused(ws.gdp_qkv_gate, w.conv.data, ws.gdp_g, ws.gdp_beta,
                                         w.o_norm.data, st.gdp_pool(), gi,
                                         static_cast<const k::SpecTreeDesc*>(d_tree.p),
                                         st.gdp_records(), T, ws.gdp_normed, nullptr, nullptr, s,
                                         nullptr, /*anchor0_in_place=*/true, ws.linear_ws,
                                         ws.linear_ws_bytes);
            });
        }
        gdp_fold_us += tm.measure_us(s, [&] {
            k::gdp_tree_fold(st.gdp_pool(), st.gdp_records(),
                             static_cast<const k::SpecTreeCommit*>(d_cm.p), s, nullptr,
                             /*anchor0_in_place=*/true);
        });
    }

    if (rt.tp_rank() == 0) {
        std::cout << std::fixed << std::setprecision(2)
                  << "\n=== TREE_VERIFY BREAKDOWN (Tree-4(2+1), M=4, pos0=" << pos0
                  << ", tp=" << tp << ") ===\n"
                  << "  " << std::left << std::setw(28) << "02c_gdp_tree_fused_x32" << std::right
                  << std::setw(7) << ((gdp_tree_us / kReps) / 1000.0) << " ms\n"
                  << "  " << std::left << std::setw(28) << "08_gdp_tree_fold_a0" << std::right
                  << std::setw(7) << ((gdp_fold_us / kReps) / 1000.0) << " ms\n"
                  << "  " << std::left << std::setw(28) << "FUSED_RUN_TRUNK_TREE4" << std::right
                  << std::setw(7) << ((fused_tree_us / kReps) / 1000.0) << " ms\n";
        if (tp > 1) {
            const double wait_ms = (static_cast<double>(fused_wait.wait_ns) / kReps) / 1e6;
            std::cout << "  " << std::left << std::setw(28) << "RDMA_TRAILER_WAIT" << std::right
                      << std::setw(7) << wait_ms << " ms (misses="
                      << (fused_wait.wait_misses / kReps) << "/" << (fused_ar_ops / kReps)
                      << " ops/step)\n";
        }
    }
}

void run_mtp_breakdown(model::ModelRuntime& rt, int32_t pos0) {
    using namespace dims;
    namespace k = chonkengine::kernels;
    if (!rt.has_mtp()) return;

    cudaStream_t s  = rt.stream();
    auto& ws        = rt.ws();
    auto& st        = rt.state();
    const auto& wts = rt.weights();
    const auto& mw  = wts.mtp();
    const int tp    = rt.tp_size();
    auto* comm      = rt.comm();
    k::CublasLtContext cublas_ctx;

    auto dense = [&](const __nv_bfloat16* x, int32_t rows, const model::DenseWeight& w,
                     const k::LinearEpilogueParams& ep) {
        if (w.reads_lowbit(rows)) {
            if (w.is_q6_split()) {
                k::linear_q6_split(x, rows, w.q6_split, ep, s);
            } else if (w.is_q6()) {
                k::linear_q6(x, rows, w.q6, ep, s);
            } else if (w.is_q5_aligned8x16()) {
                k::linear_q5_aligned8x16(x, rows, w.q5_aligned8x16, ep, s);
            } else if (w.is_q5()) {
                k::linear_q5(x, rows, w.q5, ep, s);
            } else if (w.is_e2m3()) {
                k::linear_e2m3(x, rows, w.e2m3, ep, ws.linear_ws, ws.linear_ws_bytes, s);
            } else if (rows <= 8 &&
                       (ep.kind == k::LinearEpilogue::StoreBf16 ||
                        ep.kind == k::LinearEpilogue::ClampedRelu2)) {
                k::mtp_nvfp4_cached_gemv(x, rows, w.nvfp4, ep, s);
            } else {
                k::linear_nvfp4(x, rows, w.nvfp4, ep, s);
            }
        } else if (w.is_mxfp8()) {
            k::linear_mxfp8(x, rows, w.mxfp8, ep, ws.linear_ws, ws.linear_ws_bytes, s);
        } else {
            k::linear_bf16(x, rows, w.bf16, ep, &cublas_ctx, ws.linear_ws, ws.linear_ws_bytes, s);
        }
    };
    auto dense_bf16 = [&](const __nv_bfloat16* x, int32_t rows, const k::Bf16Weight& w,
                          const k::LinearEpilogueParams& ep) {
        k::linear_bf16(x, rows, w, ep, &cublas_ctx, ws.linear_ws, ws.linear_ws_bytes, s);
    };
    auto ar = [&](uint32_t slot, const __nv_bfloat16* in, __nv_bfloat16* out, std::size_t elems) {
        if (tp > 1) comm::launch_tp2_allreduce_bf16(s, comm->device_handle(), slot, in, out, elems);
    };

    int32_t h_tok = 1042;
    int32_t h_pos = pos0;
    CUDA_CHECK(cudaMemcpyAsync(ws.tokens, &h_tok, 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(ws.positions, &h_pos, 4, cudaMemcpyHostToDevice, s));
    k::SamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.min_p       = 0.005f;
    DeviceBuffer d_cfg(sizeof(cfg));
    CUDA_CHECK(cudaMemcpyAsync(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));

    const int32_t v_local = wts.mtp_vocab_local();
    const int32_t v_off   = rt.tp_rank() * v_local;

    // Warmup (matching production BatchStepRunner::enqueue_mtp_graph).
    rt.forward().run_mtp_step(ws.tokens, ws.mtp_trunk_hidden(), ws.positions, 1,
                              st.block_table_slot(0), pos0 + 1, false, 1, 1, nullptr, 0, s);
    rt.forward().mtp_lm_head(ws.mtp_hid, 1, ws.logits, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    EventTimer tm;
    std::map<std::string, double> us;
    constexpr int kReps = 10;
    double full_step_us = 0.0;
    const bool use_fused_mtp_head =
        wts.mtp_lm_head().is_nvfp4() && wts.mtp_lm_head().reads_lowbit(1) &&
        ws.sample_ws_bytes >= k::mtp_lm_head_topk32_workspace_bytes();
    for (int rep = 0; rep < kReps; ++rep) {
        full_step_us += tm.measure_us(s, [&] {
            rt.forward().run_mtp_step(ws.tokens, ws.mtp_trunk_hidden(), ws.positions, 1,
                                      st.block_table_slot(0), pos0 + 1, false, 1, 1, nullptr, 0, s);
            if (use_fused_mtp_head) {
                k::mtp_lm_head_nvfp4_local_topk32(ws.mtp_hid, wts.mtp_lm_head().nvfp4, v_off,
                                                  wts.mtp_id_map(), ws.local_topk, ws.sample_ws,
                                                  ws.sample_ws_bytes, s);
            } else {
                rt.forward().mtp_lm_head(ws.mtp_hid, 1, ws.logits, s);
                k::head_verify_topk(ws.logits, 1, v_local, v_off, k::kDraftSupport,
                                    static_cast<const k::SamplingConfig*>(d_cfg.p),
                                    ws.local_topk, ws.sample_ws, ws.sample_ws_bytes, s, nullptr);
            }
            if (tp == 2) {
                comm::launch_tp2_exchange_topk(
                    s, comm->device_handle(), 127u,
                    reinterpret_cast<const comm::TopKPair*>(ws.local_topk),
                    reinterpret_cast<comm::TopKPair*>(ws.peer_topk), 1, k::kDraftSupport);
            }
        });
    }

    const int32_t qh    = kDsaHeads / tp;
    const int32_t q_dim = qh * kDsaHeadDim;
    const auto& dst     = st.dsa(model::kMtpCache);
    for (int rep = 0; rep < kReps; ++rep) {
        us["01_embed_prep_linear"] += tm.measure_us(s, [&] {
            k::mtp_embed_gather_prepare_input(wts.embedding().device, ws.tokens,
                                              ws.mtp_trunk_hidden(), mw.norm_e.data, mw.norm_h.data,
                                              1, tp, rt.tp_rank(), ws.mtp_in, s);
            __nv_bfloat16* dst0 =
                (tp > 1) ? comm->device_handle().tx_buf_as<__nv_bfloat16>(121u) : ws.mtp_res;
            dense(ws.mtp_in, 1, mw.mtp_linear, k::linear_store_bf16(dst0));
        });
        us["02_ar1_plus_2norms"] += tm.measure_us(s, [&] {
            if (tp > 1) ar(121u, comm->device_handle().tx_buf_as<__nv_bfloat16>(121u), ws.mtp_res, kHidden);
            k::mtp_rms_norm(ws.mtp_res, mw.attn_norm.data, 1, ws.norm_a, s);
            k::mtp_rms_norm(ws.mtp_res, mw.moe.shortcut_norm.data, 1, ws.norm_b, s);
        });
        __nv_bfloat16* tx2 =
            (tp > 1) ? comm->device_handle().tx_buf_as<__nv_bfloat16>(122u) : ws.out_a;
        us["03_dsa"] += tm.measure_us(s, [&] {
            dense(ws.norm_a, 1, mw.dsa.qkv, k::linear_store_bf16(ws.dsa_qkv));
            k::dsa_kv_append(dst.kv, ws.dsa_qkv, q_dim, ws.positions, 1, s, st.block_table_slot(0));
            dense_bf16(ws.norm_a, 1, mw.dsa.idx_kw, k::linear_store_bf16(ws.idx_kw));
            k::dsa_indexer_prepare(nullptr, ws.idx_kw, mw.dsa.idx_k_norm_w.data,
                                   mw.dsa.idx_k_norm_b.data, ws.positions, 1, dst.indexer, nullptr,
                                   nullptr, s, st.block_table_slot(0));
            k::dsa_attention(dst.kv, ws.dsa_qkv, qh, ws.positions, ws.dsa_selected, ws.dsa_counts,
                             1, ws.attn_ws, ws.attn_ws_bytes, ws.dsa_attn_out, s,
                             st.block_table_slot(0));
            dense(ws.dsa_attn_out, 1, mw.dsa.wo, k::linear_store_bf16(tx2));
        });
        us["04_moe_routed"] += tm.measure_us(s, [&] {
            __nv_bfloat16* lat_dst = (tp > 1) ? (tx2 + kHidden) : ws.y_lat;
            k::linear_bf16_gate_down(ws.norm_b, 1, mw.moe.gate, mw.moe.down_proj, ws.router,
                                     ws.h_lat, &cublas_ctx, ws.linear_ws, ws.linear_ws_bytes, s);
            k::moe_route(ws.router, mw.moe.router_biases.data, 1, ws.moe_decode.idx, ws.moe_decode.wts, s);
            if (mw.moe.experts.has_v5_decode()) {
                k::moe_decode_fused_v5(ws.h_lat, 1, mw.moe.experts, lat_dst, ws.moe_decode, s);
            } else {
                k::moe_up_decode(ws.h_lat, 1, ws.moe_decode.idx, mw.moe.experts, ws.moe_decode.act, s, &ws.moe_decode);
                k::moe_down_combine_decode(ws.moe_decode.act, 1, ws.moe_decode.idx, ws.moe_decode.wts,
                                           mw.moe.experts, lat_dst, s, &ws.moe_decode);
            }
        });
        us["05_ar2_plus_addnorm"] += tm.measure_us(s, [&] {
            if (tp > 1) ar(122u, tx2, ws.ar_pack, kHidden + kExpertLatent);
            k::mtp_add_rms_norm(ws.mtp_res, (tp > 1) ? ws.ar_pack : ws.out_a, nullptr,
                                mw.ffn_norm.data, 1, ws.norm_a, s);
        });
        __nv_bfloat16* tx3 =
            (tp > 1) ? comm->device_handle().tx_buf_as<__nv_bfloat16>(123u) : ws.out_a;
        us["06_moe_finish"] += tm.measure_us(s, [&] {
            const __nv_bfloat16* y_lat = (tp > 1) ? (ws.ar_pack + kHidden) : ws.y_lat;
            k::moe_latent_rms_norm(y_lat, mw.moe.latent_norm.data, 1, ws.y_lat_norm, s, tp, rt.tp_rank());
            dense(ws.norm_a, 1, mw.moe.shared_w1, k::linear_clamped_relu2(ws.ffn_h, kClampedRelu2Max));
            if (mw.moe.shared_w2.is_nvfp4() && mw.moe.shared_w2.reads_lowbit(1)) {
                k::mtp_nvfp4_plus_bf16_gemv(ws.ffn_h, mw.moe.shared_w2.nvfp4, ws.y_lat_norm,
                                            mw.moe.up_proj, 1, tx3, s);
            } else {
                dense(ws.ffn_h, 1, mw.moe.shared_w2, k::linear_store_bf16(tx3));
                dense_bf16(ws.y_lat_norm, 1, mw.moe.up_proj, k::linear_add_bf16(tx3));
            }
        });
        us["07_ar3_plus_finalnorm"] += tm.measure_us(s, [&] {
            if (tp > 1) ar(123u, tx3, ws.out_a, kHidden);
            k::mtp_add_rms_norm(ws.mtp_res, ws.out_a, nullptr, mw.final_norm.data, 1, ws.mtp_hid, s);
        });
        if (use_fused_mtp_head) {
            us["08_lm_head_topk32_fused"] += tm.measure_us(s, [&] {
                k::mtp_lm_head_nvfp4_local_topk32(ws.mtp_hid, wts.mtp_lm_head().nvfp4, v_off,
                                                  wts.mtp_id_map(), ws.local_topk, ws.sample_ws,
                                                  ws.sample_ws_bytes, s);
            });
        } else {
            us["08_lm_head"] += tm.measure_us(s, [&] {
                rt.forward().mtp_lm_head(ws.mtp_hid, 1, ws.logits, s);
            });
            us["09_local_topk"] += tm.measure_us(s, [&] {
                k::head_verify_topk(ws.logits, 1, v_local, v_off, k::kDraftSupport,
                                    static_cast<const k::SamplingConfig*>(d_cfg.p),
                                    ws.local_topk, ws.sample_ws, ws.sample_ws_bytes, s, nullptr);
            });
        }
        if (tp == 2) {
            us["10_exchange_topk"] += tm.measure_us(s, [&] {
                comm::launch_tp2_exchange_topk(
                    s, comm->device_handle(), 127u,
                    reinterpret_cast<const comm::TopKPair*>(ws.local_topk),
                    reinterpret_cast<comm::TopKPair*>(ws.peer_topk), 1, k::kDraftSupport);
            });
        }
    }

    if (rt.tp_rank() == 0) {
        double total = 0.0;
        for (const auto& [k_name, v] : us) total += v / kReps;
        std::cout << std::fixed << std::setprecision(3)
                  << "\n=== MTP DRAFT BREAKDOWN (T=1, pos=" << pos0 << ", tp=" << tp
                  << ", mtp_vlocal=" << v_local << ") ===\n";
        for (const auto& [k_name, v] : us) {
            const double ms = (v / kReps) / 1000.0;
            std::cout << "  " << std::left << std::setw(28) << k_name << std::right << std::setw(7)
                      << ms << " ms (" << std::setw(5) << std::setprecision(1)
                      << (100.0 * (v / kReps) / total) << std::setprecision(3) << "%)\n";
        }
        std::cout << "  " << std::left << std::setw(28) << "TOTAL_SUM" << std::right << std::setw(7)
                  << (total / 1000.0) << " ms\n";
        std::cout << "  " << std::left << std::setw(28) << "FUSED_1TOK_DRAFT" << std::right << std::setw(7)
                  << ((full_step_us / kReps) / 1000.0) << " ms\n";
    }
}

void seed_sparse_cache_from_first_chunk(model::ModelRuntime& rt, int32_t target_pos0,
                                        int32_t seed_T = 2048, int32_t max_chunk_T = 2048) {
    if (target_pos0 <= 0) return;
    cudaStream_t s = rt.stream();
    auto& st       = rt.state();
    const int32_t seed_pages  = std::max<int32_t>(1, seed_T / 64);
    const int32_t total_pages = (target_pos0 + max_chunk_T + 63) / 64;
    std::vector<int32_t> btable(static_cast<std::size_t>(total_pages));
    for (int32_t p = 0; p < total_pages; ++p) btable[static_cast<std::size_t>(p)] = p;
    st.upload_block_table(0, btable, 0, s);

    // Replicate the first `seed_pages` real populated pages into distinct physical pages
    // `seed_pages..total_pages-1` so sparse indexer scoring & attention read realistic non-zero
    // data from distinct DRAM pages across 41K / 215K / 512K contexts.
    const int32_t num_caches = rt.has_mtp() ? model::kDsaCaches : dims::kDsaLayers;
    const std::size_t tot_toks  = static_cast<std::size_t>(total_pages) * 64u;
    const std::size_t slab_toks = static_cast<std::size_t>(seed_pages) * 64u;
    std::vector<float> h_ks(tot_toks);

    for (int32_t c = 0; c < num_caches; ++c) {
        const auto& ds = st.dsa(c);
        for (int32_t p0 = seed_pages; p0 < total_pages; p0 += seed_pages) {
            const int32_t cnt = std::min(seed_pages, total_pages - p0);
            const std::size_t dst_tok0 = static_cast<std::size_t>(p0) * 64u;
            const std::size_t cnt_toks = static_cast<std::size_t>(cnt) * 64u;
            if (ds.kv.format == kernels::DsaKvFormat::Fp8) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(ds.kv.k) + dst_tok0 * 256u,
                                           ds.kv.k, cnt_toks * 256u, cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(ds.kv.v) + dst_tok0 * 256u,
                                           ds.kv.v, cnt_toks * 256u, cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ds.kv.k_scale + dst_tok0 * 2u,
                                           ds.kv.k_scale, cnt_toks * 2u * sizeof(float),
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ds.kv.v_scale + dst_tok0 * 2u,
                                           ds.kv.v_scale, cnt_toks * 2u * sizeof(float),
                                           cudaMemcpyDeviceToDevice, s));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<__nv_bfloat16*>(ds.kv.k) + dst_tok0 * 256u,
                                           ds.kv.k, cnt_toks * 256u * 2u, cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(static_cast<__nv_bfloat16*>(ds.kv.v) + dst_tok0 * 256u,
                                           ds.kv.v, cnt_toks * 256u * 2u, cudaMemcpyDeviceToDevice, s));
            }
            CUDA_CHECK(cudaMemcpyAsync(ds.indexer.k_fp8 + dst_tok0 * 128u,
                                       ds.indexer.k_fp8, cnt_toks * 128u,
                                       cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(ds.indexer.k_scale + dst_tok0,
                                       ds.indexer.k_scale, cnt_toks * sizeof(float),
                                       cudaMemcpyDeviceToDevice, s));
        }
        // Perturb replicated slab k_scales slightly (0.85..1.15) with 251 distinct multipliers
        // so sparse 41K/215K/512K profiling avoids artificial duplicate score plateaus in radix top-K!
        CUDA_CHECK(cudaMemcpyAsync(h_ks.data(), ds.indexer.k_scale, tot_toks * sizeof(float),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (std::size_t sl = 1; sl * slab_toks < tot_toks; ++sl) {
            const float mul = 0.85f + 0.30f * (static_cast<float>((sl * 37u) % 251u) / 250.0f);
            const std::size_t lim = std::min(tot_toks, (sl + 1u) * slab_toks);
            for (std::size_t i = sl * slab_toks; i < lim; ++i) h_ks[i] *= mul;
        }
        CUDA_CHECK(cudaMemcpyAsync(ds.indexer.k_scale, h_ks.data(), tot_toks * sizeof(float),
                                   cudaMemcpyHostToDevice, s));
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
}

void run_prefill_breakdown(model::ModelRuntime& rt, int32_t T, int32_t pos0) {
    using namespace dims;
    namespace k = chonkengine::kernels;

    cudaStream_t s  = rt.stream();
    auto& ws        = rt.ws();
    auto& st        = rt.state();
    const auto& wts = rt.weights();
    const int tp    = rt.tp_size();
    auto* comm      = rt.comm();
    k::CublasLtContext cublas_ctx;

    auto dense = [&](const __nv_bfloat16* x, int32_t rows, const model::DenseWeight& w,
                     const k::LinearEpilogueParams& ep) {
        if (w.is_mxfp8()) {
            k::linear_mxfp8(x, rows, w.mxfp8, ep, ws.linear_ws, ws.linear_ws_bytes, s);
        } else {
            k::linear_bf16(x, rows, w.bf16, ep, &cublas_ctx, ws.linear_ws, ws.linear_ws_bytes, s);
        }
    };
    auto dense_norm_a = [&](int32_t rows, const model::DenseWeight& w,
                            const k::LinearEpilogueParams& ep) {
        if (w.is_mxfp8()) {
            k::linear_mxfp8_prequantized(ws.norm_a_q, ws.norm_a_s, rows, w.mxfp8, ep, s);
        } else {
            dense(ws.norm_a, rows, w, ep);
        }
    };
    auto dense_bf16 = [&](const __nv_bfloat16* x, int32_t rows, const k::Bf16Weight& w,
                          const k::LinearEpilogueParams& ep) {
        k::linear_bf16(x, rows, w, ep, &cublas_ctx, ws.linear_ws, ws.linear_ws_bytes, s);
    };
    uint32_t large_toggle = 0;
    auto pick_slot = [&](int32_t base_id, std::size_t elems) -> uint32_t {
        if (elems * sizeof(__nv_bfloat16) <= comm::kSmallSlotBytes) {
            return static_cast<uint32_t>(base_id & 127);
        }
        return comm ? comm->alloc_large_ar_slot() : (128u + (large_toggle++ & 1u));
    };
    auto ar = [&](uint32_t slot, const __nv_bfloat16* in, __nv_bfloat16* out, std::size_t elems) {
        if (tp > 1) comm::launch_tp2_allreduce_bf16(s, comm->device_handle(), slot, in, out, elems);
    };
    auto attach_q = [&](k::WideResReadParams& rp) {
        rp.out_mx_codes  = ws.norm_a_q;
        rp.out_mx_scales = ws.norm_a_s;
    };

    const int32_t total_pages = (pos0 + T + 63) / 64;
    std::vector<int32_t> btable(static_cast<std::size_t>(total_pages));
    for (int32_t p = 0; p < total_pages; ++p) btable[static_cast<std::size_t>(p)] = p;
    st.upload_block_table(0, btable, 0, s);

    std::vector<int32_t> h_tok(static_cast<std::size_t>(T));
    std::vector<int32_t> h_pos(static_cast<std::size_t>(T));
    for (int i = 0; i < T; ++i) {
        h_tok[static_cast<std::size_t>(i)] = 1000 + ((i * 17) % 8192);
        h_pos[static_cast<std::size_t>(i)] = pos0 + i;
    }
    CUDA_CHECK(cudaMemcpyAsync(ws.tokens, h_tok.data(), static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(ws.positions, h_pos.data(), static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));

    model::StepIo warm{};
    warm.pass           = model::Pass::Prefill;
    warm.T              = T;
    warm.tokens         = ws.tokens;
    warm.positions      = ws.positions;
    warm.block_table    = st.block_table_slot(0);
    warm.last_position  = pos0 + T - 1;
    warm.active_slot    = 0;
    warm.cold_start     = (pos0 == 0);
    warm.compute_logits = true;
    warm.last_row_only  = true;
    rt.forward().run_trunk(warm, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    EventTimer tm;
    constexpr int kReps = 3;
    if (tp > 1 && comm != nullptr) comm->reset_comm_wait_stats();
    const uint64_t ar_seq_before = (tp > 1 && comm != nullptr) ? comm->device_ar_seq() : 0ull;
    double fused_us = 0.0;
    for (int rep = 0; rep < kReps; ++rep) {
        fused_us += tm.measure_us(s, [&] { rt.forward().run_trunk(warm, s); });
    }
    const comm::CommWaitStats fused_wait =
        (tp > 1 && comm != nullptr) ? comm->comm_wait_stats() : comm::CommWaitStats{};
    const uint64_t fused_ar_ops =
        (tp > 1 && comm != nullptr) ? (fused_wait.ar_ops - ar_seq_before) : 0ull;

    const bool need_sparse = (pos0 + T > kIndexerTopK);
    auto align256 = [](std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; };
    std::map<std::string, double> us;
    for (int rep = 0; rep < kReps; ++rep) {
        us["01_embed_wideres"] += tm.measure_us(s, [&] {
            k::wide_res_embed_gather(wts.embedding().device, ws.tokens, T, ws.X, nullptr, s);
            const auto& L0 = wts.layer(0);
            k::WideResReadParams r1{L0.attn_conn.read_logit.data, L0.attn_norm.data, ws.norm_a};
            attach_q(r1);
            k::wide_res_read_norm(ws.X, T, r1, {}, s);
        });

        for (int b = 0; b < kLayers; ++b) {
            const auto& L          = wts.layer(b);
            const bool is_moe      = (L.spec.ffn_kind == FfnKind::Moe);
            const std::size_t mel  = static_cast<std::size_t>(T) * kHidden;
            const std::size_t ael  = is_moe ? (static_cast<std::size_t>(T) * (kHidden + kExpertLatent)) : mel;
            uint32_t pslot         = 0u;
            __nv_bfloat16* tx      = ws.out_a;

            if (!L.spec.is_dsa) {
                pslot = pick_slot(b * 3, ael);
                tx    = (tp > 1) ? comm->device_handle().tx_buf_as<__nv_bfloat16>(pslot) : ws.out_a;
                const auto& w = L.gdp;
                const int gi  = L.spec.gdp_idx;
                __nv_bfloat16* conv_dst = st.gdp_conv(gi, 0);
                float* rec_dst          = st.gdp_recurrent(gi, 0);
                us["02b_gdp_db_gating_x32"] += tm.measure_us(s, [&] {
                    if (T > 32) {
                        k::gdp_decay_beta_gating_prefill(
                            ws.norm_a, w.w_decay_beta.data, w.A_log.data, w.dt_bias.data, ws.gdp_g,
                            ws.gdp_beta, T, w.w_decay_beta.k, s, tp);
                    } else {
                        dense_bf16(ws.norm_a, T, w.w_decay_beta,
                                   k::linear_store_f32(ws.gdp_decay_beta));
                        k::gdp_gating(ws.gdp_decay_beta, w.A_log.data, w.dt_bias.data, ws.gdp_g,
                                      ws.gdp_beta, T, s, tp);
                    }
                });
                us["02a_gdp_qkvg_x32"] += tm.measure_us(s, [&] {
                    dense_norm_a(T, w.wqkv_gate, k::linear_store_bf16(ws.gdp_qkv_gate));
                });
                const std::size_t wo_k    = static_cast<std::size_t>(kGdpOutDim / tp);
                const std::size_t c_bytes = align256(static_cast<std::size_t>(T) * wo_k);
                const std::size_t s_bytes = align256(static_cast<std::size_t>(T) * (wo_k >> 5));
                const bool wo_prequant    = w.wo.is_mxfp8() && !w.wo.reads_lowbit(T) &&
                                            (c_bytes + s_bytes < ws.linear_ws_bytes);
                auto* wo_codes  = wo_prequant ? static_cast<std::uint8_t*>(ws.linear_ws) : nullptr;
                auto* wo_scales = wo_prequant ? (wo_codes + c_bytes) : nullptr;
                void* wy_ws     = wo_prequant ? (wo_scales + s_bytes) : ws.linear_ws;
                const std::size_t wy_ws_bytes =
                    wo_prequant ? (ws.linear_ws_bytes - c_bytes - s_bytes) : ws.linear_ws_bytes;
                k::GdpPrefillFusedNorm fused_norm{};
                fused_norm.o_norm_w      = w.o_norm.data;
                fused_norm.out_bf16      = wo_prequant ? nullptr : ws.gdp_normed;
                fused_norm.out_mx_codes  = wo_codes;
                fused_norm.out_mx_scales = wo_scales;
                us["02c_gdp_prefill_fused_x32"] += tm.measure_us(s, [&] {
                    k::gdp_prefill_fused(ws.gdp_qkv_gate, w.conv.data, ws.gdp_g, ws.gdp_beta,
                                         pos0 == 0 ? nullptr : conv_dst, conv_dst,
                                         pos0 == 0 ? nullptr : rec_dst, rec_dst, ws.gdp_core, T, s,
                                         tp, wy_ws, wy_ws_bytes, ws.gdp_conv_out, &fused_norm);
                });
                us["02f_gdp_wo_x32"] += tm.measure_us(s, [&] {
                    if (wo_prequant) {
                        k::linear_mxfp8_prequantized(wo_codes, wo_scales, T, w.wo.mxfp8,
                                                     k::linear_store_bf16(tx), s);
                    } else {
                        dense(ws.gdp_normed, T, w.wo, k::linear_store_bf16(tx));
                    }
                });
            } else {
                const auto& w       = L.dsa;
                const auto& dst     = st.dsa(L.spec.dsa_idx);
                const int32_t qh    = kDsaHeads / tp;
                const int32_t q_dim = qh * kDsaHeadDim;
                us["03a_dsa_proj_x8"] += tm.measure_us(s, [&] {
                    dense_norm_a(T, w.qkv, k::linear_store_bf16(ws.dsa_qkv));
                    dense_bf16(ws.norm_a, T, w.idx_kw, k::linear_store_bf16(ws.idx_kw));
                    if (need_sparse) {
                        k::dsa_layernorm_3072(ws.norm_a, w.idx_q_norm_w.data, w.idx_q_norm_b.data,
                                              T, ws.idx_q_in, s);
                        dense(ws.idx_q_in, T, w.idx_wq_b, k::linear_store_bf16(ws.idx_q));
                    }
                });
                us["03b_dsa_kv_idxprep_x8"] += tm.measure_us(s, [&] {
                    k::dsa_kv_append(dst.kv, ws.dsa_qkv, q_dim, ws.positions, T, s,
                                     st.block_table_slot(0));
                    k::dsa_indexer_prepare(need_sparse ? ws.idx_q : nullptr, ws.idx_kw,
                                           w.idx_k_norm_w.data, w.idx_k_norm_b.data, ws.positions,
                                           T, dst.indexer, need_sparse ? ws.idx_q_fp8 : nullptr,
                                           need_sparse ? ws.idx_w_eff : nullptr, s,
                                           st.block_table_slot(0));
                });
                if (need_sparse) {
                    us["03c_dsa_idx_score_topk_x8"] += tm.measure_us(s, [&] {
                        profile_dsa_score_topk(rt, L.spec.dsa_idx, dst.indexer, T, pos0 + T, s);
                    });
                }
                pslot = pick_slot(b * 3, ael);
                tx    = (tp > 1) ? comm->device_handle().tx_buf_as<__nv_bfloat16>(pslot) : ws.out_a;
                us["03d_dsa_attn_x8"] += tm.measure_us(s, [&] {
                    k::dsa_attention(dst.kv, ws.dsa_qkv, qh, ws.positions, ws.dsa_selected,
                                     ws.dsa_counts, T, ws.attn_ws, ws.attn_ws_bytes,
                                     ws.dsa_attn_out, s, st.block_table_slot(0));
                });
                us["03e_dsa_wo_x8"] += tm.measure_us(s, [&] {
                    dense(ws.dsa_attn_out, T, w.wo, k::linear_store_bf16(tx));
                });
            }

            if (is_moe) {
                __nv_bfloat16* lat_dst = (tp > 1) ? (tx + mel) : ws.y_lat;
                us["05a_moe_gate_down_x28"] += tm.measure_us(s, [&] {
                    dense_bf16(ws.norm_b, T, L.moe.gate, k::linear_store_f32(ws.router));
                    dense_bf16(ws.norm_b, T, L.moe.down_proj, k::linear_store_bf16(ws.h_lat));
                });
                us["05b_moe_prefill_w4a8_x28"] += tm.measure_us(s, [&] {
                    k::moe_prefill(ws.h_lat, ws.router, L.moe.router_biases.data, T, L.moe.experts,
                                   lat_dst, ws.moe_prefill, s);
                });
            }

            if (tp > 1) {
                us["06_allreduce_all"] += tm.measure_us(s, [&] {
                    ar(pslot, tx, is_moe ? ws.ar_pack : ws.out_a, ael);
                });
            }
            const __nv_bfloat16* mixer_out = (tp > 1 && is_moe) ? ws.ar_pack : ws.out_a;
            const __nv_bfloat16* y_lat = (tp > 1 && is_moe) ? (ws.ar_pack + mel) : ws.y_lat;

            if (L.spec.ffn_kind == FfnKind::None) {
                us["01_embed_wideres"] += tm.measure_us(s, [&] {
                    k::WideResWriteParams aw{mixer_out, nullptr, L.attn_conn.write_logit.data,
                                             L.attn_conn.retention_logit.data, kWideResMaxForget};
                    const auto& N = wts.layer(b + 1);
                    k::WideResReadParams r1{N.attn_conn.read_logit.data, N.attn_norm.data, ws.norm_a};
                    attach_q(r1);
                    k::WideResReadParams r2{};
                    if (N.spec.ffn_kind == FfnKind::Moe) {
                        r2 = {N.moe.shortcut_read_logit.data, N.moe.shortcut_norm.data, ws.norm_b};
                    }
                    k::wide_res_write_read_norm(ws.X, T, aw, r1, r2, s);
                });
                continue;
            }

            us["01_embed_wideres"] += tm.measure_us(s, [&] {
                k::WideResWriteParams aw{mixer_out, nullptr, L.attn_conn.write_logit.data,
                                         L.attn_conn.retention_logit.data, kWideResMaxForget};
                const bool skip_ffn_bf16 =
                    (L.spec.ffn_kind == FfnKind::Dense ? L.dense_ffn.w1 : L.moe.shared_w1)
                        .is_mxfp8();
                k::WideResReadParams fr{L.ffn_conn.read_logit.data, L.ffn_norm.data,
                                        skip_ffn_bf16 ? nullptr : ws.norm_a};
                attach_q(fr);
                k::wide_res_write_read_norm(ws.X, T, aw, fr, {}, s);
            });

            const uint32_t fslot = pick_slot(b * 3 + 1, mel);
            __nv_bfloat16* ftx =
                (tp > 1) ? comm->device_handle().tx_buf_as<__nv_bfloat16>(fslot) : ws.out_a;

            if (L.spec.ffn_kind == FfnKind::Dense) {
                us["04_dense_ffn_x4"] += tm.measure_us(s, [&] {
                    dense_norm_a(T, L.dense_ffn.w1, k::linear_clamped_relu2(ws.ffn_h, kClampedRelu2Max));
                    dense(ws.ffn_h, T, L.dense_ffn.w2, k::linear_store_bf16(ftx));
                });
                if (tp > 1) {
                    us["06_allreduce_all"] += tm.measure_us(s, [&] { ar(fslot, ftx, ws.out_a, mel); });
                }
            } else {
                us["05c_moe_latnorm_x28"] += tm.measure_us(s, [&] {
                    k::moe_latent_rms_norm(y_lat, L.moe.latent_norm.data, T, ws.y_lat_norm, s, tp,
                                           rt.tp_rank());
                });
                us["05d_moe_shared_up_x28"] += tm.measure_us(s, [&] {
                    dense_norm_a(T, L.moe.shared_w1, k::linear_clamped_relu2(ws.ffn_h, kClampedRelu2Max));
                    dense(ws.ffn_h, T, L.moe.shared_w2, k::linear_store_bf16(ftx));
                    dense_bf16(ws.y_lat_norm, T, L.moe.up_proj, k::linear_add_bf16(ftx));
                });
                if (tp > 1) {
                    us["06_allreduce_all"] += tm.measure_us(s, [&] { ar(fslot, ftx, ws.out_a, mel); });
                }
            }

            us["01_embed_wideres"] += tm.measure_us(s, [&] {
                k::WideResWriteParams fw{ws.out_a, nullptr, L.ffn_conn.write_logit.data,
                                         L.ffn_conn.retention_logit.data, kWideResMaxForget};
                k::WideResReadParams r1{}, r2{};
                if (b + 1 < kLayers) {
                    const auto& N = wts.layer(b + 1);
                    r1            = {N.attn_conn.read_logit.data, N.attn_norm.data, ws.norm_a};
                    attach_q(r1);
                    if (N.spec.ffn_kind == FfnKind::Moe) {
                        r2 = {N.moe.shortcut_read_logit.data, N.moe.shortcut_norm.data, ws.norm_b};
                    }
                } else {
                    r1 = {wts.readout_logit().data, wts.final_norm().data, ws.hidden};
                }
                k::wide_res_write_read_norm(ws.X, T, fw, r1, r2, s);
            });
        }

        us["07_lm_head_last"] += tm.measure_us(s, [&] {
            dense(ws.hidden + static_cast<std::int64_t>(T - 1) * kHidden, 1, wts.lm_head(),
                  k::linear_store_f32(ws.logits));
        });
    }

    if (rt.tp_rank() == 0) {
        double total = 0.0;
        for (const auto& [k_name, v] : us) total += v / kReps;
        const double fused_ms = (fused_us / kReps) / 1000.0;
        std::cout << std::fixed << std::setprecision(2)
                  << "\n=== PREFILL BREAKDOWN (T=" << T << ", pos0=" << pos0
                  << ", sparse=" << need_sparse << ", tp=" << tp << ") ===\n";
        for (const auto& [k_name, v] : us) {
            const double ms = (v / kReps) / 1000.0;
            std::cout << "  " << std::left << std::setw(28) << k_name << std::right << std::setw(7)
                      << ms << " ms (" << std::setw(5) << (100.0 * (v / kReps) / total) << "%)\n";
        }
        std::cout << "  " << std::left << std::setw(28) << "TOTAL_SUM" << std::right << std::setw(7)
                  << (total / 1000.0) << " ms (" << (T / (total / 1e6)) << " tok/s)\n";
        std::cout << "  " << std::left << std::setw(28) << "FUSED_RUN_TRUNK" << std::right << std::setw(7)
                  << fused_ms << " ms (" << (T / (fused_ms / 1000.0)) << " tok/s)\n";
        if (tp > 1) {
            const double wait_ms = (static_cast<double>(fused_wait.wait_ns) / kReps) / 1e6;
            std::cout << "  " << std::left << std::setw(28) << "RDMA_TRAILER_WAIT" << std::right
                      << std::setw(7) << wait_ms << " ms (misses="
                      << (fused_wait.wait_misses / kReps) << "/" << (fused_ar_ops / kReps)
                      << " ops/chunk)\n";
        }
    }
}

bool run_fused_step_bench(model::ModelRuntime& rt, model::BatchStepRunner& runner,
                          const std::vector<int32_t>& prompt, int32_t pos0_override,
                          int32_t decode_steps, int32_t mtp_drafts,
                          const kernels::SamplingConfig& sampling) {
    if (!rt.has_mtp()) {
        if (rt.tp_rank() == 0) {
            std::cerr << "--fused-step-bench requires MTP weights (do not pass --no-mtp)\n";
        }
        return false;
    }

    const int32_t prefill_len  = static_cast<int32_t>(prompt.size());
    const int32_t start_pos    = (pos0_override > prefill_len) ? pos0_override : prefill_len;
    const int32_t warmup_steps = 4;
    const int32_t max_step_w   = std::max<int32_t>(1, mtp_drafts + 1);
    const int32_t n_pages =
        (start_pos + (decode_steps + warmup_steps + 2) * max_step_w + 63) / 64;
    std::vector<int32_t> btable(static_cast<std::size_t>(n_pages));
    for (int32_t p = 0; p < n_pages; ++p) btable[static_cast<std::size_t>(p)] = p;

    struct BenchModeResult {
        double total_ms    = 0.0;
        double verify_ms   = 0.0;
        double draft_ms    = 0.0;
        int32_t total_toks = 0;
        int32_t total_acc  = 0;
        int32_t total_off  = 0;
        std::vector<int32_t> emitted;
    };

    const bool saved_fused = runner.fused_verify_draft_enabled();
    const bool saved_cond  = runner.cond_graph_enabled();
    const auto saved_tree  = runner.spec_tree_mode();
    runner.set_spec_tree_mode(kernels::SpecTreeMode::Off);
    auto run_mode = [&](bool fused, bool cond) -> BenchModeResult {
        runner.set_fused_verify_draft(fused);
        runner.set_cond_graph(cond);
        rt.state().clear_active_slot(0, rt.stream());
        runner.reset_slot(0);
        int32_t anchor = 1000;
        rt.prefill_paged_chunk(0, prompt, 0, btable, /*compute_last_logits=*/true, &sampling, 42,
                               &anchor, nullptr, /*cold_start=*/true);
        if (start_pos > prefill_len) {
            seed_sparse_cache_from_first_chunk(
                rt, start_pos, std::min<int32_t>(prefill_len, rt.options().prefill_chunk),
                (decode_steps + warmup_steps + 2) * max_step_w);
            rt.state().upload_block_table(0, btable, 0, rt.stream());
        }
        runner.draft_after_prefill(0, anchor, start_pos, sampling, 42, /*enable_mtp=*/true,
                                   mtp_drafts);
        CUDA_CHECK(cudaStreamSynchronize(rt.stream()));

        int32_t pos = start_pos;
        auto exec_step = [&]() -> model::BatchDecodeOutput {
            model::BatchDecodeEntry e{};
            e.active_slot      = 0;
            e.anchor           = anchor;
            e.pos0             = pos;
            e.sampling         = sampling;
            e.seed             = 42;
            e.enable_mtp       = true;
            e.max_valid_drafts = mtp_drafts;
            e.next_mtp_drafts  = mtp_drafts;
            e.eos_token        = -1;
            auto out           = runner.run_single_verify_and_mtp_draft(e);
            anchor             = out.anchor;
            pos += out.licensed_count;
            return out;
        };

        for (int32_t w = 0; w < warmup_steps; ++w) (void)exec_step();
        CUDA_CHECK(cudaStreamSynchronize(rt.stream()));

        BenchModeResult res{};
        res.emitted.reserve(static_cast<std::size_t>(decode_steps * max_step_w));
        const auto t0 = std::chrono::steady_clock::now();
        for (int32_t s = 0; s < decode_steps; ++s) {
            const auto out = exec_step();
            res.verify_ms += out.verify_ms;
            res.draft_ms += out.draft_ms;
            res.total_toks += out.licensed_count;
            res.total_acc += out.accepted;
            res.total_off += out.offered;
            for (int32_t j = 0; j < out.licensed_count; ++j) {
                res.emitted.push_back(out.licensed[static_cast<std::size_t>(j)]);
            }
        }
        res.total_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    };

    const BenchModeResult two_g = run_mode(false, false);
    const BenchModeResult one_g = run_mode(true, false);
    runner.set_fused_verify_draft(saved_fused);
    runner.set_cond_graph(saved_cond);
    runner.set_spec_tree_mode(saved_tree);

    if (rt.tp_rank() == 0) {
        const double ms_2g    = two_g.total_ms / decode_steps;
        const double ms_1g    = one_g.total_ms / decode_steps;
        const double save_ms  = ms_2g - ms_1g;
        const double tps_2g   = two_g.total_toks / (two_g.total_ms * 1e-3);
        const double tps_1g   = one_g.total_toks / (one_g.total_ms * 1e-3);
        const double pct_gain = (ms_2g > 0.0) ? (100.0 * save_ms / ms_2g) : 0.0;

        std::cout << std::fixed << std::setprecision(3)
                  << "\n=== FUSED B=1 VERIFY+MTP STEP BENCH (tp=" << rt.tp_size()
                  << ", pos0=" << start_pos << ", drafts=" << mtp_drafts
                  << ", steps=" << decode_steps << ", temp=" << sampling.temperature << ") ===\n"
                  << "  2-graph (separate): " << ms_2g << " ms/step"
                  << " (verify=" << (two_g.verify_ms / decode_steps)
                  << " ms, draft=" << (two_g.draft_ms / decode_steps) << " ms), "
                  << std::setprecision(2) << tps_2g << " tok/s ("
                  << (static_cast<double>(two_g.total_toks) / decode_steps) << " tok/step, acc="
                  << (two_g.total_off > 0 ? 100.0 * two_g.total_acc / two_g.total_off : 0.0)
                  << "%)\n"
                  << std::setprecision(3)
                  << "  1-graph (fused)   : " << ms_1g << " ms/step"
                  << " (verify=" << (one_g.verify_ms / decode_steps)
                  << " ms, draft=" << (one_g.draft_ms / decode_steps) << " ms), "
                  << std::setprecision(2) << tps_1g << " tok/s ("
                  << (static_cast<double>(one_g.total_toks) / decode_steps) << " tok/step, acc="
                  << (one_g.total_off > 0 ? 100.0 * one_g.total_acc / one_g.total_off : 0.0)
                  << "%)\n"
                  << std::setprecision(3)
                  << "  Delta             : " << (save_ms >= 0.0 ? "-" : "+")
                  << std::abs(save_ms) << " ms/step (" << std::setprecision(2)
                  << (pct_gain >= 0.0 ? "+" : "") << pct_gain << "% step latency reduction)\n";
        if (sampling.temperature <= 0.0f) {
            const bool exact = (two_g.emitted == one_g.emitted);
            std::cout << "  Greedy parity     : "
                      << (exact ? "BIT-EXACT" : "MISMATCH")
                      << " (" << one_g.emitted.size() << "/" << two_g.emitted.size()
                      << " tokens)\n";
            return exact;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    model::RuntimeOptions opts{};
    opts.max_context   = 16384;
    opts.max_running   = 8;
    opts.prefill_chunk = 2048;
    int prefill_len    = 512;
    bool prefill_len_set = false;
    int ctx_override   = 0;
    int pos0_override  = -1;
    int decode_steps   = 32;
    int batch_size     = 1;
    int mtp_drafts     = 3;
    float temperature  = 0.0f;
    bool breakdown         = false;
    bool prefill_breakdown = false;
    bool fused_step_bench  = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model-dir") opts.model_dir = next();
        else if (a == "--tp-size") opts.tp_size = std::stoi(next());
        else if (a == "--tp-rank") opts.tp_rank = std::stoi(next());
        else if (a == "--tp-master") opts.tp_master_addr = next();
        else if (a == "--tp-port") opts.tp_master_port = std::stoi(next());
        else if (a == "--tp-rail-a") opts.tp_rail_a = next();
        else if (a == "--tp-rail-b") opts.tp_rail_b = next();
        else if (a == "--tp-gid") opts.tp_gid_index = comm::parse_gid_index(next());
        else if (a == "--fp8-gdp") opts.fp8_gdp = true;
        else if (a == "--fp8-lm-head" || a == "--fp8-head") opts.fp8_lm_head = true;
        else if (a == "--dense-bf16") opts.dense_bf16 = true;
        else if (a == "--no-mtp") opts.mtp = false;
        else if (a == "--mtp-overlay") opts.mtp_overlay = next();
        else if (a == "--prefill-len") { prefill_len = std::stoi(next()); prefill_len_set = true; }
        else if (a == "--ctx") ctx_override = std::stoi(next());
        else if (a == "--pos0") pos0_override = std::stoi(next());
        else if (a == "--steps") decode_steps = std::stoi(next());
        else if (a == "--batch") batch_size = std::stoi(next());
        else if (a == "--mtp-drafts") mtp_drafts = std::stoi(next());
        else if (a == "--temp") temperature = std::stof(next());
        else if (a == "--breakdown") breakdown = true;
        else if (a == "--prefill-breakdown") prefill_breakdown = true;
        else if (a == "--fused-step-bench" || a == "--step-bench") fused_step_bench = true;
    }

    if (opts.model_dir.empty()) {
        std::cerr << "usage: chonkengine-profile --model-dir PATH [--tp-size 1|2 --tp-rank 0|1] "
                     "[--fp8-gdp] [--fp8-lm-head] [--no-mtp] [--mtp-overlay PATH] "
                     "[--prefill-len 512] [--ctx N] [--pos0 N] [--steps 32] [--batch 1] "
                     "[--breakdown] [--prefill-breakdown] [--fused-step-bench | --step-bench]\n";
        return 1;
    }

    if (ctx_override > 0) {
        opts.max_context = ctx_override;
    }
    if (prefill_breakdown) {
        const int32_t max_chunk = prefill_len_set ? std::max<int32_t>(prefill_len, 2048) : 2048;
        const int32_t target_p0 = (pos0_override >= 0) ? pos0_override : 40960;
        const int32_t min_ctx   = ((std::max<int32_t>(49152, target_p0 + max_chunk + 2048) + 63) / 64) * 64;
        opts.prefill_chunk      = std::max<int32_t>(opts.prefill_chunk, max_chunk);
        opts.max_context        = std::max<int32_t>(opts.max_context, min_ctx);
        opts.max_running        = 2;
    } else {
        const int32_t max_pos_need  = std::max<int32_t>(prefill_len, std::max<int32_t>(0, pos0_override));
        const int32_t max_step_toks = std::max<int32_t>(4, mtp_drafts + 1);
        const int32_t min_ctx =
            ((max_pos_need + (decode_steps + 8) * max_step_toks + 2048 + 63) / 64) * 64;
        opts.max_context   = std::max<int32_t>(opts.max_context, min_ctx);
        opts.prefill_chunk = std::max<int32_t>(opts.prefill_chunk, prefill_len);
    }

    opts.enable_vision = false;
    model::ModelRuntime rt(opts);

    if (prefill_breakdown) {
        if (pos0_override >= 0) {
            std::vector<int32_t> chunks;
            if (prefill_len_set) {
                chunks.push_back(prefill_len);
            } else {
                chunks = {512, 1024, 2048};
            }
            int32_t max_chunk_T = 0;
            for (int32_t c : chunks) max_chunk_T = std::max(max_chunk_T, c);
            if (pos0_override > 0) {
                const int32_t seed_T = std::min<int32_t>(opts.prefill_chunk, 2048);
                std::vector<int32_t> seed_prompt(static_cast<std::size_t>(seed_T));
                for (int32_t i = 0; i < seed_T; ++i) {
                    seed_prompt[static_cast<std::size_t>(i)] = 1000 + ((i * 17) % 8192);
                }
                const int32_t seed_pages = (seed_T + 63) / 64;
                std::vector<int32_t> btable(static_cast<std::size_t>(seed_pages));
                for (int32_t p = 0; p < seed_pages; ++p) btable[static_cast<std::size_t>(p)] = p;
                rt.state().clear_active_slot(0, rt.stream());
                rt.prefill_paged_chunk(0, seed_prompt, 0, btable, /*compute_last_logits=*/false,
                                       nullptr, 42, nullptr, nullptr, /*cold_start=*/true);
                seed_sparse_cache_from_first_chunk(rt, pos0_override, seed_T, max_chunk_T);
            }
            for (int32_t chunk_T : chunks) {
                run_prefill_breakdown(rt, chunk_T, pos0_override);
            }
        } else {
            const int32_t chunk_T = prefill_len_set ? prefill_len : 2048;
            run_prefill_breakdown(rt, chunk_T, 0);
            seed_sparse_cache_from_first_chunk(rt, 40960, chunk_T, chunk_T);
            run_prefill_breakdown(rt, chunk_T, 40960);
        }
        return 0;
    }

    model::BatchStepRunner runner(rt, /*use_graphs=*/true);
    runner.warmup_graphs();

    std::vector<int32_t> prompt(static_cast<std::size_t>(prefill_len));
    for (int i = 0; i < prefill_len; ++i) prompt[static_cast<std::size_t>(i)] = 1000 + (i % 4096);
    const int32_t n_pages = (prefill_len + decode_steps * 4 + 63) / 64;

    std::vector<int32_t> anchors(static_cast<std::size_t>(batch_size), 1000);
    std::vector<int32_t> positions(static_cast<std::size_t>(batch_size), prefill_len);
    kernels::SamplingConfig greedy{};
    greedy.temperature = temperature;
    greedy.top_p       = 1.0f;
    greedy.min_p       = (temperature > 0.0f) ? 0.005f : 0.0f;
    greedy.top_k       = 0;

    if (fused_step_bench) {
        const bool ok = run_fused_step_bench(rt, runner, prompt, pos0_override, decode_steps,
                                             mtp_drafts, greedy);
        return ok ? 0 : 1;
    }

    const auto tp0 = std::chrono::steady_clock::now();
    for (int b = 0; b < batch_size; ++b) {
        std::vector<int32_t> btable(static_cast<std::size_t>(n_pages));
        for (int p = 0; p < n_pages; ++p) btable[static_cast<std::size_t>(p)] = b * n_pages + p;
        rt.state().clear_active_slot(b, rt.stream());
        runner.reset_slot(b);
        rt.prefill_paged_chunk(b, prompt, 0, btable, /*compute_last_logits=*/true, &greedy, 42,
                               &anchors[static_cast<std::size_t>(b)], nullptr, /*cold_start=*/true);
        runner.draft_after_prefill(b, anchors[static_cast<std::size_t>(b)], prefill_len, greedy, 42,
                                   opts.mtp);
    }
    const double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

    if (breakdown) {
        const int32_t bd_pos0 = (pos0_override >= 0) ? pos0_override : prefill_len;
        if (bd_pos0 > prefill_len) {
            seed_sparse_cache_from_first_chunk(rt, bd_pos0, std::min<int32_t>(prefill_len, opts.prefill_chunk), 64);
        }
        run_stage_breakdown(rt, 1, bd_pos0);
        run_stage_breakdown(rt, 3, bd_pos0);
        run_stage_breakdown(rt, 4, bd_pos0);
        run_tree_verify_breakdown(rt, bd_pos0);
        run_stage_breakdown(rt, 16, bd_pos0);
        run_mtp_breakdown(rt, bd_pos0);
        return 0;
    }

    const auto td_real0 = std::chrono::steady_clock::now();
    int total_toks      = 0;
    int total_acc       = 0;
    int total_off       = 0;
    for (int s = 0; s < decode_steps; ++s) {
        std::vector<model::BatchDecodeEntry> entries(static_cast<std::size_t>(batch_size));
        for (int b = 0; b < batch_size; ++b) {
            entries[static_cast<std::size_t>(b)].active_slot      = b;
            entries[static_cast<std::size_t>(b)].anchor           = anchors[static_cast<std::size_t>(b)];
            entries[static_cast<std::size_t>(b)].pos0             = positions[static_cast<std::size_t>(b)];
            entries[static_cast<std::size_t>(b)].sampling         = greedy;
            entries[static_cast<std::size_t>(b)].seed             = 42;
            entries[static_cast<std::size_t>(b)].enable_mtp       = opts.mtp;
            entries[static_cast<std::size_t>(b)].max_valid_drafts = mtp_drafts;
        }
        auto outs = runner.step(entries);
        for (int b = 0; b < batch_size; ++b) {
            total_toks += outs[static_cast<std::size_t>(b)].licensed_count;
            total_acc += outs[static_cast<std::size_t>(b)].accepted;
            total_off += outs[static_cast<std::size_t>(b)].offered;
            anchors[static_cast<std::size_t>(b)] = outs[static_cast<std::size_t>(b)].anchor;
            positions[static_cast<std::size_t>(b)] += outs[static_cast<std::size_t>(b)].licensed_count;
        }
    }
    const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td_real0).count();

    // Measure pure trunk T=4 AFTER acceptance loop so slot 0 GDP state is never perturbed beforehand!
    double pure_t4_ms = 0.0;
    if (opts.mtp && batch_size == 1 && mtp_drafts == 3) {
        std::vector<int32_t> d3 = {1001, 1002, 1003};
        model::BatchDecodeEntry e{};
        e.active_slot     = 0;
        e.anchor          = anchors[0];
        e.pos0            = prefill_len;
        e.override_drafts = d3;
        e.sampling        = greedy;
        e.seed            = 42;
        e.enable_mtp      = false;
        (void)runner.step(std::span<const model::BatchDecodeEntry>(&e, 1));
        CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
        const auto m0       = std::chrono::steady_clock::now();
        constexpr int kReps = 10;
        for (int r = 0; r < kReps; ++r) {
            (void)runner.step(std::span<const model::BatchDecodeEntry>(&e, 1));
        }
        pure_t4_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m0).count() /
            kReps;
    }

    if (opts.tp_rank == 0) {
        std::cout << std::fixed << std::setprecision(2)
                  << "=== Mistral 5 Nano Profile (tp=" << opts.tp_size << ", B=" << batch_size
                  << ", mtp=" << opts.mtp << ", fp8_gdp=" << opts.fp8_gdp
                  << ", fp8_head=" << opts.fp8_lm_head << ") ===\n"
                  << "Prefill (" << (prefill_len * batch_size) << " toks): "
                  << (pre_s * 1000.0) << " ms (" << (prefill_len * batch_size / pre_s) << " tok/s)\n";
        if (pure_t4_ms > 0.0) {
            const double step_ms = dec_s * 1000.0 / decode_steps;
            std::cout << "Breakdown: trunk T=4 verify=" << pure_t4_ms
                      << " ms, 3-tok MTP draft=" << (step_ms - pure_t4_ms) << " ms\n";
        }
        std::cout << "Decode  (" << total_toks << " toks in " << decode_steps << " steps): "
                  << (dec_s * 1000.0 / decode_steps) << " ms/step, "
                  << (total_toks / dec_s) << " tok/s total ("
                  << (total_toks / dec_s / batch_size) << " tok/s/user)";
        if (total_off > 0) {
            std::cout << ", MTP accept=" << (100.0 * total_acc / total_off) << "% ("
                      << (static_cast<double>(total_toks) / (decode_steps * batch_size))
                      << " tok/step)";
        }
        std::cout << "\n";
    }
    return 0;
}
