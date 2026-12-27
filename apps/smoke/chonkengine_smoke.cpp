// Standalone end-to-end smoke + parity + benchmark driver for Mistral 5 Nano (TP=1 and TP=2).
// Directly exercises ModelConfig, ModelWeights, ModelState, WorkspaceBuffer, Forward,
// VisionEncoder, built-in 3-token MTP, Tekken v15 Frontend, and RoCEv2 RdmaTransport!

#include "comm/allreduce_kernels.cuh"
#include "comm/rdma_transport.h"
#include "comm/tp_config.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "kernels/head/head.h"
#include "model/config.h"
#include "model/forward.h"
#include "model/state.h"
#include "model/vision_encoder.h"
#include "model/weights.h"
#include "model/workspace.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/tokenizer.h"

#include "decode_score.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace chonkengine;

int main(int argc, char** argv) {
    std::filesystem::path model_dir;
    int tp_size = 1, tp_rank = 0, tp_port = 29550, tp_gid = comm::kAutoGidIndex;
    std::string tp_master = "192.168.100.10";
    std::string rail_a = "rocep1s0f0", rail_b = "roceP2p1s0f0";
    std::string prompt_text = "What is 17 * 23? Answer briefly.";
    std::string effort_str  = "low";
    int max_tokens          = 64;
    bool fp8_gdp            = false;
    bool fp8_head           = false;
    bool dense_bf16         = false;
    bool use_mtp            = false;
    bool bf16_kv            = false;
    int max_ctx             = 8192;
    std::filesystem::path mtp_overlay;
    std::string eval_logits_path;
    std::string ref_logits_path;
    score::Options score_opt;
    int verify_sliced_blocks = 0;
    std::string dump_eagle_manifest;
    std::string dump_eagle_out;
    int dump_eagle_topk = 64;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model-dir") model_dir = next();
        else if (a == "--tp-size") tp_size = std::stoi(next());
        else if (a == "--tp-rank") tp_rank = std::stoi(next());
        else if (a == "--tp-master") tp_master = next();
        else if (a == "--tp-port") tp_port = std::stoi(next());
        else if (a == "--tp-rail-a") rail_a = next();
        else if (a == "--tp-rail-b") rail_b = next();
        else if (a == "--tp-gid") tp_gid = comm::parse_gid_index(next());
        else if (a == "--prompt") prompt_text = next();
        else if (a == "--effort") effort_str = next();
        else if (a == "--max-tokens") max_tokens = std::stoi(next());
        else if (a == "--ctx") max_ctx = std::stoi(next());
        else if (a == "--fp8-gdp") fp8_gdp = true;
        else if (a == "--fp8-head") fp8_head = true;
        else if (a == "--dense-bf16") dense_bf16 = true;
        else if (a == "--mtp") use_mtp = true;
        else if (a == "--mtp-overlay") mtp_overlay = next();
        else if (a == "--kv-bf16") bf16_kv = true;
        else if (a == "--eval-logits") eval_logits_path = next();
        else if (a == "--ref-logits") ref_logits_path = next();
        else if (a == "--score-text") score_opt.texts.push_back(next());
        else if (a == "--score-dir") score_opt.dirs.push_back(next());
        else if (a == "--score-out") score_opt.out = next();
        else if (a == "--dump-full-logprobs") score_opt.dump_full_path = next();
        else if (a == "--full-dtype") score_opt.full_dtype = next();
        else if (a == "--compare-full-ref") score_opt.compare_full_ref = next();
        else if (a == "--compare-full-out") score_opt.compare_full_out = next();
        else if (a == "--score-ref-width") score_opt.ref_width = std::stoi(next());
        else if (a == "--score-tp2") score_opt.require_tp2 = true;
        else if (a == "--score-prefill") score_opt.prefill = std::stoi(next());
        else if (a == "--score-tokens") score_opt.max_tokens = std::stoi(next());
        else if (a == "--score-widths") {
            score_opt.widths.clear();
            for (const auto& w : score::split_commas(next())) score_opt.widths.push_back(std::stoi(w));
        }
        else if (a == "--score-require") score_opt.require = score::split_commas(next());
        else if (a == "--perturb") score_opt.perturb = next();
        else if (a == "--verify-sliced-prefill") verify_sliced_blocks = std::stoi(next());
        else if (a == "--dump-eagle-features") dump_eagle_manifest = next();
        else if (a == "--dump-eagle-out") dump_eagle_out = next();
        else if (a == "--dump-eagle-topk") dump_eagle_topk = std::stoi(next());
        else throw std::invalid_argument("unknown argument " + a);
        score_opt.command += (score_opt.command.empty() ? "" : " ") + a;
        if (a != argv[i]) score_opt.command += std::string(" ") + argv[i];
    }
    const bool has_score_inputs =
        !score_opt.texts.empty() || !score_opt.dirs.empty() || (tp_rank != 0 && score_opt.require_tp2);
    if (tp_rank == 0 && !has_score_inputs &&
        (!score_opt.out.empty() || !score_opt.dump_full_path.empty() ||
         !score_opt.compare_full_ref.empty() || !score_opt.compare_full_out.empty() ||
         !score_opt.perturb.empty() || !score_opt.require.empty() || score_opt.require_tp2)) {
        throw std::invalid_argument(
            "--score-out, --dump-full-logprobs, --compare-full-ref, --score-require, --score-tp2 "
            "and --perturb need --score-text or --score-dir");
    }

    if (model_dir.empty()) {
        std::cerr << "Usage: chonkengine-smoke --model-dir <path> [--tp-size 1|2 --tp-rank 0|1] "
                     "[--prompt ...] [--effort low|high|max] [--max-tokens 64] [--fp8-gdp] "
                     "[--fp8-head] [--mtp] [--mtp-overlay <path.safetensors>]\n";
        return 1;
    }

    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    std::unique_ptr<comm::RdmaTransport> comm_ptr;
    if (tp_size > 1) {
        comm::TpConfig tpc{};
        tpc.world_size  = tp_size;
        tpc.rank        = tp_rank;
        tpc.master_addr = tp_master;
        tpc.master_port = tp_port;
        tpc.rail_a_dev  = rail_a;
        tpc.rail_b_dev  = rail_b;
        tpc.gid_index   = tp_gid;
        comm_ptr        = std::make_unique<comm::RdmaTransport>(tpc);
        comm_ptr->barrier();
    }

    auto cfg = model::ModelConfig::from_model_dir(model_dir);
    auto frontend = text::Frontend::load(model_dir);
    SafetensorsModel sf(model_dir);
    const std::filesystem::path resolved_overlay = model::resolve_mtp_overlay(mtp_overlay);
    if (!resolved_overlay.empty()) {
        static constexpr std::array<std::string_view, 2> kMtpOverlayPrefixes{"mtp_", "eagle3_"};
        sf.apply_overlay(resolved_overlay, kMtpOverlayPrefixes);
    }

    if (tp_rank == 0) {
        std::cout << "Loading Mistral 5 Nano from " << model_dir.string()
                  << " (tp=" << tp_size << ", fp8_gdp=" << fp8_gdp
                  << ", fp8_head=" << fp8_head << ", dense_bf16=" << dense_bf16
                  << (resolved_overlay.empty() ? "" : ", mtp_overlay=" + resolved_overlay.string())
                  << ")..." << std::endl;
    }

    model::WeightsOptions wopt{};
    wopt.fp8_gdp     = fp8_gdp;
    wopt.fp8_lm_head = fp8_head;
    wopt.dense_bf16  = dense_bf16;
    wopt.load_mtp    = use_mtp;
    wopt.mtp_overlay = resolved_overlay;
    wopt.tp_size     = tp_size;
    wopt.tp_rank     = tp_rank;
    auto weights     = model::ModelWeights::load(sf, stream, wopt);
    if (comm_ptr) comm_ptr->barrier();

    if (tp_rank == 0) {
        std::cout << "Loaded in " << weights.stats().load_seconds << " s"
                  << " (dense=" << (weights.dense_vram_bytes() / 1e9) << " GB"
                  << ", experts=" << (weights.experts_vram_bytes() / 1e9) << " GB"
                  << ", embed_host=" << (weights.host_bytes() / 1e9) << " GB"
                  << (weights.has_eagle3_fusion() ? ", eagle3=on" : "") << ")\n";
    }

    model::StateOptions sopt{};
    sopt.max_context = max_ctx;
    sopt.kv_format   = bf16_kv ? kernels::DsaKvFormat::BF16 : kernels::DsaKvFormat::Fp8;
    sopt.has_mtp     = use_mtp;
    sopt.tp_size     = tp_size;
    sopt.max_running = 1;
    model::ModelState state(sopt);
    state.reset(stream);

    model::WorkspaceOptions wsopt{};
    wsopt.max_tokens        = 2048;
    wsopt.logit_rows        = (!eval_logits_path.empty() || !ref_logits_path.empty() ||
                               !dump_eagle_manifest.empty())
                                  ? 512
                                  : 8;
    wsopt.max_context       = max_ctx;
    wsopt.tp_size           = tp_size;
    wsopt.max_running       = 1;
    wsopt.max_decode_tokens = 8;
    wsopt.has_eagle3_fusion = weights.has_eagle3_fusion();
    model::WorkspaceBuffer ws_buf(wsopt);
    kernels::CublasLtContext cublas;

    model::ForwardContext fctx{};
    fctx.weights = &weights;
    fctx.state   = &state;
    fctx.ws      = &ws_buf.get();
    fctx.cublas  = &cublas;
    fctx.comm    = comm_ptr.get();
    fctx.tp_size = tp_size;
    fctx.tp_rank = tp_rank;
    model::Forward fwd(fctx);

    if (verify_sliced_blocks > 0) {
        std::vector<std::int32_t> toks = {dims::kTokBos};
        const std::string body =
            "In computer science, dynamic programming solves complex optimization problems by breaking "
            "them down into overlapping subproblems and memoizing intermediate states. Consider:\n"
            "def fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n"
            "    return a\n" + prompt_text;
        const auto enc = frontend.tokenize_text(body);
        toks.insert(toks.end(), enc.begin(), enc.end());
        while (static_cast<int>(toks.size()) < 256) {
            toks.insert(toks.end(), enc.begin(), enc.end());
        }
        toks.resize(256);
        const int rc = score::verify_sliced_prefill(verify_sliced_blocks, toks, weights, state,
                                                    ws_buf.get(), fwd, stream, comm_ptr.get());
        CUDA_CHECK(cudaStreamDestroy(stream));
        return rc;
    }

    if (!dump_eagle_manifest.empty()) {
        const int rc = score::dump_eagle_features(dump_eagle_manifest, dump_eagle_out,
                                                  dump_eagle_topk, weights, state, ws_buf.get(),
                                                  fwd, stream);
        CUDA_CHECK(cudaStreamDestroy(stream));
        return rc;
    }

    if (has_score_inputs) {
        const int rc = score::run(score_opt, weights, state, ws_buf.get(), fwd, frontend, stream,
                                  comm_ptr.get());
        CUDA_CHECK(cudaStreamDestroy(stream));
        return rc;
    }

    if (!eval_logits_path.empty() || !ref_logits_path.empty()) {
        // Teacher-forced exact logit fidelity, perplexity, KL divergence, and K=20 vs min_p=0.005 tail audit!
        if (tp_size != 1) {
            throw std::runtime_error("--eval-logits / --ref-logits is single-GPU (tp_size=1) only");
        }
        const std::string eval_text =
            "In computer science, dynamic programming solves complex optimization problems by breaking them "
            "down into overlapping subproblems and memoizing intermediate states. Consider the classic "
            "shortest-path recurrence in a weighted directed acyclic graph:\n"
            "```python\n"
            "def shortest_dag(n: int, adj: list[list[tuple[int, int]]], src: int) -> list[float]:\n"
            "    dist = [float('inf')] * n\n"
            "    dist[src] = 0.0\n"
            "    for u in range(n):\n"
            "        if dist[u] == float('inf'):\n"
            "            continue\n"
            "        for v, w in adj[u]:\n"
            "            if dist[u] + w < dist[v]:\n"
            "                dist[v] = dist[u] + w\n"
            "    return dist\n"
            "```\n"
            "Now solve step by step: A reservoir holds 1,440 cubic meters of water. Pipe A fills at "
            "36 m^3/hr, Pipe B fills at 24 m^3/hr, and Drain C removes 12 m^3/hr. The net inflow is "
            "36 + 24 - 12 = 48 m^3/hr, so filling takes 1440 / 48 = 30 hours. In contrast, under OCP "
            "microscaling formats like MXFP8 (E4M3 with shared UE8M0 power-of-two exponents over blocks "
            "of 32 elements) and MXFP4 (E2M1), tensor cores fuse scale multiplication directly into "
            "FP32 accumulation, eliminating dequantization bandwidth bottlenecks while preserving "
            "dynamic range across outlier channels in transformer and gated linear-attention blocks.";
        std::vector<std::int32_t> toks = {dims::kTokBos};
        auto enc = frontend.tokenize_text(eval_text);
        toks.insert(toks.end(), enc.begin(), enc.end());
        const int N = static_cast<int>(std::min<std::size_t>(toks.size(), 300));
        toks.resize(static_cast<std::size_t>(N));
        std::vector<std::int32_t> pos_v(static_cast<std::size_t>(N));
        for (int i = 0; i < N; ++i) pos_v[static_cast<std::size_t>(i)] = i;

        auto& ws = ws_buf.get();
        CUDA_CHECK(cudaMemcpyAsync(ws.tokens, toks.data(), N * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ws.positions, pos_v.data(), N * 4, cudaMemcpyHostToDevice, stream));
        model::StepIo eio{};
        eio.pass                = model::Pass::Prefill;
        eio.T                   = N;
        eio.tokens              = ws.tokens;
        eio.positions           = ws.positions;
        eio.cold_start          = true;
        eio.last_position       = N - 1;
        eio.compute_logits      = true;
        eio.last_row_only       = false;
        eio.allow_screened_head = false;
        fwd.run_trunk(eio, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const int rows = N - 1;
        const int V    = dims::kVocab;
        std::vector<float> logits(static_cast<std::size_t>(rows) * V);
        CUDA_CHECK(cudaMemcpy(logits.data(), ws.logits, logits.size() * sizeof(float), cudaMemcpyDeviceToHost));

        if (!eval_logits_path.empty()) {
            std::ofstream out(eval_logits_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
            out.write(reinterpret_cast<const char*>(&V), sizeof(V));
            out.write(reinterpret_cast<const char*>(logits.data()),
                      static_cast<std::streamsize>(logits.size() * sizeof(float)));
        }

        // Compute exact Perplexity + K=20 vs min_p=0.005 (temp=1.0) tail mass!
        double nll_sum = 0.0;
        double minp_tail_mass_outside_k20 = 0.0;
        double minp_tail_mass_outside_k64 = 0.0;
        int minp_exceeds_k20 = 0, minp_exceeds_k64 = 0;
        int max_minp_support = 0;

        std::vector<float> ref_logits;
        bool has_ref = false;
        if (!ref_logits_path.empty()) {
            std::ifstream in(ref_logits_path, std::ios::binary);
            int r_rows = 0, r_V = 0;
            in.read(reinterpret_cast<char*>(&r_rows), sizeof(r_rows));
            in.read(reinterpret_cast<char*>(&r_V), sizeof(r_V));
            if (r_rows == rows && r_V == V) {
                ref_logits.resize(static_cast<std::size_t>(rows) * V);
                in.read(reinterpret_cast<char*>(ref_logits.data()),
                        static_cast<std::streamsize>(ref_logits.size() * sizeof(float)));
                has_ref = true;
            }
        }

        double kl_sum = 0.0, kl_max = 0.0, l2_sum = 0.0;
        int top1_match = 0, top5_overlap_sum = 0;

        for (int r = 0; r < rows; ++r) {
            const float* row = logits.data() + static_cast<std::size_t>(r) * V;
            float mx = -1e30f;
            int argmax = 0;
            for (int v = 0; v < V; ++v) {
                if (row[v] > mx) { mx = row[v]; argmax = v; }
            }
            double sum_exp = 0.0;
            // Also find all tokens with exp(l - mx) >= 0.005 (min_p=0.005 at temp=1.0)
            const float minp_thresh = mx + std::log(0.005f);
            std::vector<std::pair<float, int>> above_minp;
            for (int v = 0; v < V; ++v) {
                const float lv = row[v];
                sum_exp += std::exp(static_cast<double>(lv - mx));
                if (lv >= minp_thresh) above_minp.emplace_back(lv, v);
            }
            const double lse = static_cast<double>(mx) + std::log(sum_exp);
            const int target = toks[static_cast<std::size_t>(r + 1)];
            nll_sum += lse - static_cast<double>(row[target]);

            std::sort(above_minp.begin(), above_minp.end(),
                      [](auto& a, auto& b) { return a.first > b.first; });
            const int supp = static_cast<int>(above_minp.size());
            if (supp > max_minp_support) max_minp_support = supp;
            if (supp > 20) {
                ++minp_exceeds_k20;
                double tot_m = 0.0, tail_m = 0.0;
                for (int i = 0; i < supp; ++i) {
                    const double p = std::exp(static_cast<double>(above_minp[i].first) - lse);
                    tot_m += p;
                    if (i >= 20) tail_m += p;
                }
                minp_tail_mass_outside_k20 += (tot_m > 0.0 ? tail_m / tot_m : 0.0);
            }
            if (supp > 64) {
                ++minp_exceeds_k64;
                double tot_m = 0.0, tail_m = 0.0;
                for (int i = 0; i < supp; ++i) {
                    const double p = std::exp(static_cast<double>(above_minp[i].first) - lse);
                    tot_m += p;
                    if (i >= 64) tail_m += p;
                }
                minp_tail_mass_outside_k64 += (tot_m > 0.0 ? tail_m / tot_m : 0.0);
            }

            if (has_ref) {
                const float* rrow = ref_logits.data() + static_cast<std::size_t>(r) * V;
                float rmx = -1e30f;
                int rargmax = 0;
                for (int v = 0; v < V; ++v) {
                    if (rrow[v] > rmx) { rmx = rrow[v]; rargmax = v; }
                }
                if (argmax == rargmax) ++top1_match;
                double rsum = 0.0;
                for (int v = 0; v < V; ++v) rsum += std::exp(static_cast<double>(rrow[v] - rmx));
                const double rlse = static_cast<double>(rmx) + std::log(rsum);
                double kl = 0.0, diff_sq = 0.0, ref_sq = 0.0;
                for (int v = 0; v < V; ++v) {
                    const double lp_r = static_cast<double>(rrow[v]) - rlse;
                    const double lp_q = static_cast<double>(row[v]) - lse;
                    const double pr   = std::exp(lp_r);
                    kl += pr * (lp_r - lp_q);
                    const double d = static_cast<double>(row[v]) - static_cast<double>(rrow[v]);
                    diff_sq += d * d;
                    ref_sq += static_cast<double>(rrow[v]) * static_cast<double>(rrow[v]);
                }
                kl_sum += kl;
                kl_max = std::max(kl_max, kl);
                l2_sum += std::sqrt(diff_sq / std::max(1e-12, ref_sq));
                // Top-5 overlap
                std::vector<std::pair<float, int>> top_q(5, {-1e30f, -1}), top_r(5, {-1e30f, -1});
                auto ins5 = [](std::vector<std::pair<float, int>>& top, float val, int id) {
                    if (val <= top[4].first) return;
                    top[4] = {val, id};
                    for (int k = 4; k > 0 && top[k].first > top[k - 1].first; --k) std::swap(top[k], top[k - 1]);
                };
                for (int v = 0; v < V; ++v) {
                    ins5(top_q, row[v], v);
                    ins5(top_r, rrow[v], v);
                }
                for (auto& a : top_q)
                    for (auto& b : top_r)
                        if (a.second == b.second) ++top5_overlap_sum;
            }
        }

        const double ppl = std::exp(nll_sum / rows);
        std::cout << std::fixed << std::setprecision(5)
                  << "=== LOGIT FIDELITY (rows=" << rows << ", dense_bf16=" << dense_bf16
                  << ", fp8_gdp=" << fp8_gdp << ", fp8_head=" << fp8_head
                  << ", kv_bf16=" << bf16_kv << ") ===\n"
                  << "Perplexity: " << ppl << " (mean NLL=" << (nll_sum / rows) << ")\n"
                  << "min_p=0.005 support: max=" << max_minp_support
                  << " | rows>20: " << minp_exceeds_k20 << "/" << rows
                  << " (mean trunc mass=" << (100.0 * minp_tail_mass_outside_k20 / rows) << "%)"
                  << " | rows>64: " << minp_exceeds_k64 << "/" << rows
                  << " (mean trunc mass=" << (100.0 * minp_tail_mass_outside_k64 / rows) << "%)\n";
        if (has_ref) {
            std::cout << "vs Reference: Top1_match=" << top1_match << "/" << rows
                      << " (" << (100.0 * top1_match / rows) << "%)"
                      << " | Top5_overlap=" << (100.0 * top5_overlap_sum / (rows * 5.0)) << "%"
                      << " | Mean_KL=" << (kl_sum / rows) << " | Max_KL=" << kl_max
                      << " | Mean_RelL2=" << (l2_sum / rows) << "\n";
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    }

    // Prepare prompt via Tekken v15 frontend.
    PromptInput pi;
    pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = prompt_text});
    pi.options.reasoning_effort = parse_reasoning_effort(effort_str);
    auto prep = frontend.prepare(pi);
    const std::int32_t P = static_cast<std::int32_t>(prep.token_ids.size());
    std::vector<std::int32_t> h_pos(P);
    for (int i = 0; i < P; ++i) h_pos[i] = i;

    auto& ws = ws_buf.get();
    CUDA_CHECK(cudaMemcpyAsync(ws.tokens, prep.token_ids.data(), P * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.positions, h_pos.data(), P * 4, cudaMemcpyHostToDevice, stream));

    // Prefill!
    const auto t_pre0 = std::chrono::steady_clock::now();
    model::StepIo pre_io{};
    pre_io.pass           = model::Pass::Prefill;
    pre_io.T              = P;
    pre_io.tokens         = ws.tokens;
    pre_io.positions      = ws.positions;
    pre_io.cold_start     = true;
    pre_io.last_position  = P - 1;
    pre_io.compute_logits = true;
    pre_io.last_row_only  = true;
    fwd.run_trunk(pre_io, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();

    const std::int32_t V_local = dims::kVocab / tp_size;
    std::vector<float> h_logits(V_local);

    auto greedy_next_token = [&](int row_idx, bool print_top5) -> std::int32_t {
        const float* row_dev = ws.logits + static_cast<std::size_t>(row_idx) * V_local;
        CUDA_CHECK(cudaMemcpy(h_logits.data(), row_dev, V_local * sizeof(float), cudaMemcpyDeviceToHost));
        int best_local = 0;
        float best_val = -1e30f;
        for (int v = 0; v < V_local; ++v) {
            if (h_logits[v] > best_val) {
                best_val   = h_logits[v];
                best_local = v;
            }
        }
        std::int32_t best_id = tp_rank * V_local + best_local;
        if (tp_size == 2) {
            struct Pair { float v; std::int32_t id; } mine{best_val, best_id}, peer{};
            if (tp_rank == 0) {
                comm_ptr->send_control(&mine, sizeof(mine));
                comm_ptr->recv_control(&peer, sizeof(peer));
            } else {
                comm_ptr->recv_control(&peer, sizeof(peer));
                comm_ptr->send_control(&mine, sizeof(mine));
            }
            if (peer.v > mine.v || (peer.v == mine.v && peer.id < mine.id)) {
                best_val = peer.v;
                best_id  = peer.id;
            }
        }
        if (print_top5 && tp_rank == 0) {
            std::cout << "Prefill " << P << " toks in " << (pre_s * 1000.0) << " ms ("
                      << (P / pre_s) << " tok/s), first greedy token=" << best_id
                      << " ('" << frontend.tokenizer().decode_token_bytes(best_id, false)
                      << "') logit=" << best_val << std::endl;
        }
        return best_id;
    };

    std::vector<std::int32_t> generated;
    std::int32_t cur_tok = greedy_next_token(0, /*print_top5=*/true);
    generated.push_back(cur_tok);

    const auto t_dec0 = std::chrono::steady_clock::now();
    std::int32_t pos  = P;
    int mtp_rounds = 0, mtp_total_accepted = 0, mtp_total_drafted = 0;

    if (use_mtp && weights.has_mtp()) {
        // Warm up MTP KV cache for prompt positions [0 .. P-2] using (tok[1..P-1], hidden[0..P-2]).
        if (P > 1) {
            fwd.run_mtp_step(ws.tokens + 1, ws.mtp_trunk_hidden(), ws.positions, P - 1, nullptr,
                             P - 1, false, 1, P - 1, nullptr, 0, stream);
        }
        DeviceBuffer d_h_saved(static_cast<std::size_t>(dims::kMtpDepth + 1) * dims::kHidden * 2);
        DeviceBuffer d_mtp_tok(16), d_mtp_pos(16);
        auto* h_saved = static_cast<__nv_bfloat16*>(d_h_saved.p);
        auto* mtp_tok = static_cast<std::int32_t*>(d_mtp_tok.p);
        auto* mtp_pos = static_cast<std::int32_t*>(d_mtp_pos.p);

        // Save anchor hidden state ws.mtp_trunk_hidden()[P-1] -> h_saved[0].
        CUDA_CHECK(cudaMemcpyAsync(
            h_saved, ws.mtp_trunk_hidden() + static_cast<std::size_t>(P - 1) * dims::kHidden,
            dims::kHidden * 2, cudaMemcpyDeviceToDevice, stream));
        int prev_commit = 1;
        std::vector<std::int32_t> prev_accepted_toks = {cur_tok};
        std::int32_t prev_mtp_start_pos = P - 1;

        while (static_cast<int>(generated.size()) < max_tokens && cur_tok != dims::kTokEos) {
            constexpr int kDepth = dims::kMtpDepth;  // 3
            std::int32_t drafts[kDepth];

            // Step 0: refresh MTP KV for any newly-accepted tokens + compute draft[0] in ONE call!
            std::vector<std::int32_t> step0_pos(prev_commit);
            for (int i = 0; i < prev_commit; ++i) step0_pos[i] = prev_mtp_start_pos + i;
            CUDA_CHECK(cudaMemcpyAsync(mtp_tok, prev_accepted_toks.data(), prev_commit * 4,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(mtp_pos, step0_pos.data(), prev_commit * 4,
                                       cudaMemcpyHostToDevice, stream));
            fwd.run_mtp_step(mtp_tok, h_saved, mtp_pos, prev_commit, nullptr,
                             prev_mtp_start_pos + prev_commit, false, 1, prev_commit, nullptr, 0,
                             stream);
            fwd.lm_head(ws.mtp_hid + static_cast<std::size_t>(prev_commit - 1) * dims::kHidden, 1,
                        ws.logits, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            drafts[0] = greedy_next_token(0, false);

            // Steps 1..kDepth-1: autoregressive 1-token MTP drafts.
            CUDA_CHECK(cudaMemcpyAsync(
                h_saved, ws.mtp_hid + static_cast<std::size_t>(prev_commit - 1) * dims::kHidden,
                dims::kHidden * 2, cudaMemcpyDeviceToDevice, stream));
            for (int d = 1; d < kDepth; ++d) {
                const std::int32_t dp = pos - 1 + d;
                CUDA_CHECK(cudaMemcpyAsync(mtp_tok, &drafts[d - 1], 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(mtp_pos, &dp, 4, cudaMemcpyHostToDevice, stream));
                fwd.run_mtp_step(mtp_tok, h_saved, mtp_pos, 1, nullptr, dp + 1, false, 1, 1,
                                 nullptr, 0, stream);
                fwd.lm_head(ws.mtp_hid, 1, ws.logits, stream);
                CUDA_CHECK(cudaMemcpyAsync(h_saved, ws.mtp_hid, dims::kHidden * 2,
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                drafts[d] = greedy_next_token(0, false);
            }

            // Trunk Pass::Verify on [cur_tok, drafts[0], drafts[1], drafts[2]] (W = 4)!
            constexpr int W = kDepth + 1;
            std::int32_t vtok[W] = {cur_tok, drafts[0], drafts[1], drafts[2]};
            std::int32_t vpos[W] = {pos, pos + 1, pos + 2, pos + 3};
            CUDA_CHECK(cudaMemcpyAsync(ws.tokens, vtok, W * 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(ws.positions, vpos, W * 4, cudaMemcpyHostToDevice, stream));
            kernels::GdpStepControl ctrl{0, 0, 0, 0};
            CUDA_CHECK(cudaMemcpyAsync(state.gdp_control(), &ctrl, sizeof(ctrl),
                                       cudaMemcpyHostToDevice, stream));

            model::StepIo ver_io{};
            ver_io.pass           = model::Pass::Verify;
            ver_io.T              = W;
            ver_io.tokens         = ws.tokens;
            ver_io.positions      = ws.positions;
            ver_io.last_position  = pos + W - 1;
            ver_io.compute_logits = true;
            ver_io.last_row_only  = false;
            fwd.run_trunk(ver_io, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            int accepted = 0;
            std::int32_t bonus = -1;
            for (int k = 0; k < kDepth; ++k) {
                const std::int32_t pred = greedy_next_token(k, false);
                if (pred == drafts[k]) {
                    accepted = k + 1;
                } else {
                    bonus = pred;
                    break;
                }
            }
            if (accepted == kDepth) {
                bonus = greedy_next_token(kDepth, false);
            }

            const int commit = accepted + 1;  // 1..4 tokens committed to trunk state!
            ctrl.commit      = commit;
            CUDA_CHECK(cudaMemcpyAsync(state.gdp_control(), &ctrl, sizeof(ctrl),
                                       cudaMemcpyHostToDevice, stream));
            kernels::gdp_fold(state.gdp_pool(), state.gdp_records(), state.gdp_control(), W, stream);

            // Save true trunk hidden states for next step's MTP KV refresh!
            CUDA_CHECK(cudaMemcpyAsync(h_saved, ws.mtp_trunk_hidden(),
                                       static_cast<std::size_t>(commit) * dims::kHidden * 2,
                                       cudaMemcpyDeviceToDevice, stream));

            ++mtp_rounds;
            mtp_total_drafted += kDepth;
            mtp_total_accepted += accepted;

            // Append accepted drafts + bonus (stopping at EOS or max_tokens).
            prev_accepted_toks.clear();
            for (int k = 0; k < accepted; ++k) {
                prev_accepted_toks.push_back(drafts[k]);
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(drafts[k]);
                    if (drafts[k] == dims::kTokEos) { cur_tok = dims::kTokEos; break; }
                }
            }
            if (cur_tok != dims::kTokEos && static_cast<int>(generated.size()) < max_tokens) {
                generated.push_back(bonus);
                cur_tok = bonus;
                prev_accepted_toks.push_back(bonus);
            }
            prev_mtp_start_pos = pos;
            prev_commit        = static_cast<int>(prev_accepted_toks.size());
            pos += commit;
        }
    } else {
        for (int step = 1; step < max_tokens && cur_tok != dims::kTokEos; ++step) {
            CUDA_CHECK(cudaMemcpyAsync(ws.tokens, &cur_tok, 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(ws.positions, &pos, 4, cudaMemcpyHostToDevice, stream));
            model::StepIo dec_io{};
            dec_io.pass           = model::Pass::Decode;
            dec_io.T              = 1;
            dec_io.tokens         = ws.tokens;
            dec_io.positions      = ws.positions;
            dec_io.last_position  = pos;
            dec_io.compute_logits = true;
            fwd.run_trunk(dec_io, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cur_tok = greedy_next_token(0, false);
            generated.push_back(cur_tok);
            ++pos;
        }
    }
    const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();

    if (tp_rank == 0) {
        const int dec_n = static_cast<int>(generated.size()) - 1;
        std::cout << "\n--- Generated (" << generated.size() << " toks, decode "
                  << (dec_n > 0 ? dec_n / dec_s : 0.0) << " tok/s";
        if (mtp_rounds > 0) {
            const double accept_pct = 100.0 * mtp_total_accepted / std::max(1, mtp_total_drafted);
            const double mean_tok   = static_cast<double>(mtp_total_accepted + mtp_rounds) / mtp_rounds;
            std::cout << ", MTP rounds=" << mtp_rounds << " accept=" << accept_pct
                      << "% mean_tok/step=" << mean_tok;
        }
        std::cout << ") ---\n"
                  << frontend.decode(generated, /*skip_special_tokens=*/false) << "\n";
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
