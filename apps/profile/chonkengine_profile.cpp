// CUDA event micro-profiler for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on TP=1 / TP=2.
// Supports both full graphed throughput benchmarking and `--breakdown` per-stage microsecond profiling
// across WideRes, 32 GDP layers, 8 DSA layers, 4 Dense FFNs, 28 Shortcut Latent MXFP4 MoE layers,
// RoCEv2 AllReduce, lm_head, and 3-token MTP!

#include "comm/allreduce_kernels.cuh"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dsa/dsa.h"
#include "kernels/gdp/gdp.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "kernels/mtp/mtp.h"
#include "kernels/wide_res/wide_res.h"
#include "model/batch_step_runner.h"
#include "model/runtime.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <chrono>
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
        if (w.is_mxfp8()) {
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

    std::vector<int32_t> h_tok(static_cast<std::size_t>(T), 1000);
    std::vector<int32_t> h_pos(static_cast<std::size_t>(T));
    for (int i = 0; i < T; ++i) h_pos[static_cast<std::size_t>(i)] = pos0 + i;
    CUDA_CHECK(cudaMemcpyAsync(ws.tokens, h_tok.data(), static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(ws.positions, h_pos.data(), static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, s));
    k::GdpStepControl ctrl{0, 0, T, 0};
    CUDA_CHECK(cudaMemcpyAsync(st.gdp_control(), &ctrl, sizeof(ctrl), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));

    EventTimer tm;
    std::map<std::string, double> us;

    // Warmup one full trunk pass first.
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
                    dense_bf16(ws.norm_a, T, w.w_decay_beta, k::linear_store_f32(ws.gdp_decay_beta));
                });
                us["02c_gdp_conv_rec_norm_x32"] += tm.measure_us(s, [&] {
                    k::gdp_gating(ws.gdp_decay_beta, w.A_log.data, w.dt_bias.data, ws.gdp_g,
                                  ws.gdp_beta, T, s, tp);
                    if (T == 1) {
                        k::gdp_conv_decode(ws.gdp_qkv_gate, w.conv.data, st.gdp_pool(), gi,
                                           st.gdp_control(), ws.gdp_conv_out, s);
                        k::gdp_recurrent_decode(ws.gdp_conv_out, ws.gdp_g, ws.gdp_beta,
                                                st.gdp_pool(), gi, st.gdp_control(), ws.gdp_core, s);
                    } else {
                        k::gdp_conv_record(ws.gdp_qkv_gate, w.conv.data, st.gdp_pool(), gi,
                                           st.gdp_control(), st.gdp_records(), T, ws.gdp_conv_out, s);
                        k::gdp_recurrent_record(ws.gdp_conv_out, ws.gdp_g, ws.gdp_beta,
                                                st.gdp_pool(), gi, st.gdp_control(),
                                                st.gdp_records(), T, ws.gdp_core, s);
                    }
                    k::gdp_out_norm(ws.gdp_core, ws.gdp_qkv_gate, T, w.o_norm.data, ws.gdp_normed,
                                    s, tp);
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
                    k::dsa_indexer_score_topk(ws.idx_q_fp8, ws.idx_w_eff, dst.indexer, ws.positions,
                                              T, pos0 + T, ws.score_ws, ws.score_ws_bytes,
                                              ws.dsa_selected, ws.dsa_counts, s,
                                              st.block_table_slot(0));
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
                    dense_bf16(ws.norm_b, T, L.moe.gate, k::linear_store_f32(ws.router));
                    dense_bf16(ws.norm_b, T, L.moe.down_proj, k::linear_store_bf16(ws.h_lat));
                });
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
                k::wide_res_write_read_norm(ws.X, T, aw, fr, {}, s);
            });

            const uint32_t fslot = static_cast<uint32_t>((b * 3 + 2) & 127);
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
                    dense_bf16(ws.y_lat_norm, T, L.moe.up_proj, k::linear_store_bf16(ws.out_b));
                });
                us["05e_moe_shared_x28"] += tm.measure_us(s, [&] {
                    dense(ws.norm_a, T, L.moe.shared_w1,
                          k::linear_clamped_relu2(ws.ffn_h, kClampedRelu2Max));
                    dense(ws.ffn_h, T, L.moe.shared_w2, k::linear_store_bf16(ftx));
                });
                if (tp > 1) {
                    us["06_allreduce_all"] += tm.measure_us(
                        s, [&] { ar(fslot, ftx, ws.out_a, static_cast<std::size_t>(T) * kHidden); });
                }
            }

            us["01_embed_wideres"] += tm.measure_us(s, [&] {
                k::WideResWriteParams fw{ws.out_a,
                                         L.spec.ffn_kind == FfnKind::Moe ? ws.out_b : nullptr,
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
            dense(ws.hidden, T, wts.lm_head(), k::linear_store_f32(ws.logits));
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
    }
}

}  // namespace

int main(int argc, char** argv) {
    model::RuntimeOptions opts{};
    opts.max_context   = 16384;
    opts.max_running   = 8;
    opts.prefill_chunk = 2048;
    int prefill_len    = 512;
    int decode_steps   = 32;
    int batch_size     = 1;
    int mtp_drafts     = 3;
    float temperature  = 0.0f;
    bool breakdown     = false;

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
        else if (a == "--tp-gid") opts.tp_gid_index = std::stoi(next());
        else if (a == "--fp8-gdp") opts.fp8_gdp = true;
        else if (a == "--fp8-lm-head" || a == "--fp8-head") opts.fp8_lm_head = true;
        else if (a == "--dense-bf16") opts.dense_bf16 = true;
        else if (a == "--no-mtp") opts.mtp = false;
        else if (a == "--prefill-len") prefill_len = std::stoi(next());
        else if (a == "--steps") decode_steps = std::stoi(next());
        else if (a == "--batch") batch_size = std::stoi(next());
        else if (a == "--mtp-drafts") mtp_drafts = std::stoi(next());
        else if (a == "--temp") temperature = std::stof(next());
        else if (a == "--breakdown") breakdown = true;
    }

    if (opts.model_dir.empty()) {
        std::cerr << "usage: chonkengine-profile --model-dir PATH [--tp-size 1|2 --tp-rank 0|1] "
                     "[--fp8-gdp] [--fp8-lm-head] [--no-mtp] [--prefill-len 512] [--steps 32] "
                     "[--batch 1] [--breakdown]\n";
        return 1;
    }

    opts.enable_vision = false;
    model::ModelRuntime rt(opts);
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
        run_stage_breakdown(rt, 1, prefill_len);
        run_stage_breakdown(rt, 4, prefill_len);
        return 0;
    }

    double pure_t4_ms = 0.0;
    if (opts.mtp && batch_size == 1) {
        std::vector<int32_t> d3 = {1001, 1002, 1003};
        model::BatchDecodeEntry e{};
        e.active_slot     = 0;
        e.anchor          = anchors[0];
        e.pos0            = positions[0];
        e.override_drafts = d3;
        e.sampling        = greedy;
        e.seed            = 42;
        e.enable_mtp      = false;
        (void)runner.step(std::span<const model::BatchDecodeEntry>(&e, 1));
        CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
        const auto m0       = std::chrono::steady_clock::now();
        constexpr int kReps = 10;
        for (int r = 0; r < kReps; ++r) {
            e.pos0 = prefill_len;
            (void)runner.step(std::span<const model::BatchDecodeEntry>(&e, 1));
        }
        pure_t4_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m0).count() /
            kReps;
        runner.draft_after_prefill(0, anchors[0], prefill_len, greedy, 42, true);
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
