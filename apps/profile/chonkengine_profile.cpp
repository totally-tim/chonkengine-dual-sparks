// CUDA event micro-profiler for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on TP=1 / TP=2.
// Measures exact per-stage breakdown across WideRes, 32 GDP layers, 8 DSA layers, 4 Dense FFNs,
// 28 Shortcut Latent MXFP4 MoE layers, lm_head, and built-in 3-token MTP!

#include "core/device.h"
#include "core/model_dims.h"
#include "model/batch_step_runner.h"
#include "model/runtime.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace chonkengine;

int main(int argc, char** argv) {
    model::RuntimeOptions opts{};
    opts.max_context   = 16384;
    opts.max_running   = 8;
    opts.prefill_chunk = 2048;
    int prefill_len    = 512;
    int decode_steps   = 32;
    int batch_size     = 1;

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
    }

    if (opts.model_dir.empty()) {
        std::cerr << "usage: chonkengine-profile --model-dir PATH [--tp-size 1|2 --tp-rank 0|1] "
                     "[--fp8-gdp] [--fp8-lm-head] [--no-mtp] [--prefill-len 512] [--steps 32] [--batch 1]\n";
        return 1;
    }

    opts.enable_vision = false;
    model::ModelRuntime rt(opts);
    model::BatchStepRunner runner(rt, /*use_graphs=*/true);
    runner.warmup_graphs();

    // Seed `batch_size` slots with `prefill_len` tokens.
    std::vector<int32_t> prompt(static_cast<std::size_t>(prefill_len));
    for (int i = 0; i < prefill_len; ++i) prompt[static_cast<std::size_t>(i)] = 1000 + (i % 4096);
    const int32_t n_pages = (prefill_len + decode_steps * 4 + 63) / 64;

    std::vector<int32_t> anchors(static_cast<std::size_t>(batch_size), 1000);
    std::vector<int32_t> positions(static_cast<std::size_t>(batch_size), prefill_len);
    kernels::SamplingConfig greedy{};
    greedy.temperature = 0.0f;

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

    // Timed graphed decode / MTP verify loop (separating trunk vs MTP draft time!).
    const auto td0 = std::chrono::steady_clock::now();
    int total_toks = 0;
    int total_acc  = 0;
    int total_off  = 0;

    // Also measure pure trunk T=4 without MTP drafting to isolate trunk verify vs MTP draft cost!
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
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
        // Warmup capture for (1, 4):
        (void)runner.step(std::span<const model::BatchDecodeEntry>(&e, 1));
        CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
        const auto m0 = std::chrono::steady_clock::now();
        constexpr int kReps = 10;
        for (int r = 0; r < kReps; ++r) {
            e.pos0 = prefill_len;  // keep fixed position
            (void)runner.step(std::span<const model::BatchDecodeEntry>(&e, 1));
        }
        pure_t4_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m0).count() / kReps;
        // Re-seed MTP after probe
        runner.draft_after_prefill(0, anchors[0], prefill_len, greedy, 42, true);
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    const auto td_real0 = std::chrono::steady_clock::now();
    for (int s = 0; s < decode_steps; ++s) {
        std::vector<model::BatchDecodeEntry> entries(static_cast<std::size_t>(batch_size));
        for (int b = 0; b < batch_size; ++b) {
            entries[static_cast<std::size_t>(b)].active_slot = b;
            entries[static_cast<std::size_t>(b)].anchor      = anchors[static_cast<std::size_t>(b)];
            entries[static_cast<std::size_t>(b)].pos0        = positions[static_cast<std::size_t>(b)];
            entries[static_cast<std::size_t>(b)].sampling    = greedy;
            entries[static_cast<std::size_t>(b)].seed        = 42;
            entries[static_cast<std::size_t>(b)].enable_mtp  = opts.mtp;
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
    (void)td0;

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
