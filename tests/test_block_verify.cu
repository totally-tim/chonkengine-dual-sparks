#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "model/step_kernels.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace chonkengine;

struct DeviceBuffer {
    void* p = nullptr; std::size_t bytes = 0;
    explicit DeviceBuffer(std::size_t n) : bytes(n) { CUDA_CHECK(cudaMalloc(&p, n)); }
    ~DeviceBuffer() { if (p) cudaFree(p); }
};

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n";        \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

// The first `forced` drafts are accepted whatever the model says. The rest must stay exact.
static void run_mc_check(int32_t gamma, int num_trials, cudaStream_t s, int32_t forced = 0) {
    // 4-token vocabulary test with intentionally skewed M_b vs M_s where block verification
    // gains ~8-15% accepted tokens over token verification while remaining 100% distribution-exact.
    constexpr int V = 4;
    const double Mb[V] = {0.18, 0.42, 0.27, 0.13};
    const double Ms[V] = {0.42, 0.18, 0.25, 0.15};
    double log_Mb[V];
    for (int v = 0; v < V; ++v) log_Mb[v] = std::log(Mb[v]);

    const int32_t T = gamma + 1;
    const int32_t K = kernels::kDraftSupport;
    const int32_t B = 32;  // run 32 independent sequences per launch!

    DeviceBuffer d_topk(static_cast<std::size_t>(B) * T * K * sizeof(kernels::LocalTopKEntry));
    DeviceBuffer d_in(sizeof(model::BatchStepInDev));
    DeviceBuffer d_out(sizeof(model::BatchStepOutDev));
    DeviceBuffer d_cfgs(static_cast<std::size_t>(B) * sizeof(kernels::SamplingConfig));
    DeviceBuffer d_dd(static_cast<std::size_t>(B) * model::kMtpDrafts * sizeof(kernels::DraftDistribution));

    std::vector<kernels::LocalTopKEntry> h_topk(static_cast<std::size_t>(B) * T * K);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                auto& e = h_topk[(static_cast<std::size_t>(b) * T + t) * K + k];
                if (k < V) {
                    e.token_id = k;
                    e.logit    = static_cast<float>(log_Mb[k]);
                } else {
                    e.token_id = -1;
                    e.logit    = -1e30f;
                }
            }
        }
    }
    CUDA_CHECK(cudaMemcpy(d_topk.p, h_topk.data(), d_topk.bytes, cudaMemcpyHostToDevice));

    std::vector<kernels::DraftDistribution> h_dd(static_cast<std::size_t>(B) * model::kMtpDrafts);
    for (auto& dd : h_dd) {
        dd.n = V;
        for (int v = 0; v < V; ++v) {
            dd.ids[v]   = v;
            dd.probs[v] = static_cast<float>(Ms[v]);
        }
    }
    CUDA_CHECK(cudaMemcpy(d_dd.p, h_dd.data(), d_dd.bytes, cudaMemcpyHostToDevice));

    std::vector<kernels::SamplingConfig> h_cfgs(B);
    for (int b = 0; b < B; ++b) {
        h_cfgs[b].temperature = 1.0f;
        h_cfgs[b].top_p       = 1.0f;
        h_cfgs[b].min_p       = 0.0f;
        h_cfgs[b].top_k       = 0;
        h_cfgs[b].seed        = 1234567ULL + static_cast<uint64_t>(b) * 97ULL;
    }

    double mean_acc[2] = {0.0, 0.0};
    for (int mode = 0; mode < 2; ++mode) {
        for (auto& cfg : h_cfgs) cfg.block_verify = mode != 0;
        CUDA_CHECK(cudaMemcpy(d_cfgs.p, h_cfgs.data(), d_cfgs.bytes, cudaMemcpyHostToDevice));
        std::mt19937_64 rng(777 + gamma * 13 + mode);
        std::discrete_distribution<int> draw_ms(Ms, Ms + V);
        std::discrete_distribution<int> draw_mb(Mb, Mb + V);

        // Track marginal counts at every output position 0..gamma (and pair counts (pos0, pos1))
        std::vector<std::vector<double>> pos_cnt(gamma + 1, std::vector<double>(V, 0.0));
        double pair_cnt[V][V] = {};
        double total_acc = 0.0;
        const int rounds = (num_trials + B - 1) / B;
        const int N      = rounds * B;

        model::BatchStepInDev h_in{};
        model::BatchStepOutDev h_out{};

        for (int r = 0; r < rounds; ++r) {
            for (int b = 0; b < B; ++b) {
                h_in.active_slots[b]  = b;
                h_in.pos0[b]          = 10 + r * 3;
                h_in.forced_tokens[b] = -1;
                h_in.forced_count[b]  = forced;
                h_in.draft_counts[b]  = gamma;
                h_in.draft_kind[b]    = 1;
                h_in.seq_steps[b]     = static_cast<uint32_t>(r * 37 + b + 1);
                for (int j = 0; j < gamma; ++j) {
                    h_in.drafts[b * T + j] = j < forced ? 1000 + j : draw_ms(rng);
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_in.p, &h_in, sizeof(h_in), cudaMemcpyHostToDevice, s));
            model::step_batched_verify_accept(
                static_cast<const kernels::LocalTopKEntry*>(d_topk.p), nullptr, B, T, K,
                static_cast<const model::BatchStepInDev*>(d_in.p),
                static_cast<const kernels::SamplingConfig*>(d_cfgs.p),
                static_cast<model::BatchStepOutDev*>(d_out.p),
                static_cast<const kernels::DraftDistribution*>(d_dd.p), -1, s);
            CUDA_CHECK(cudaMemcpyAsync(&h_out, d_out.p, sizeof(h_out), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));

            for (int b = 0; b < B; ++b) {
                const int acc = h_out.accepted[b];
                const int cnt = h_out.licensed_count[b];
                CHECK(cnt == acc + 1 && acc >= forced && acc <= gamma, "invalid accepted/licensed_count");
                total_acc += acc - forced;
                int seq[8];
                for (int j = 0; j < cnt; ++j) seq[j] = h_out.licensed[b * T + j];
                for (int j = cnt; j <= gamma; ++j) seq[j] = draw_mb(rng);
                for (int j = 0; j < forced; ++j) CHECK(seq[j] == 1000 + j, "forced draft changed");
                for (int j = forced; j <= gamma; ++j) {
                    CHECK(seq[j] >= 0 && seq[j] < V, "out of range token");
                    pos_cnt[j][seq[j]] += 1.0;
                }
                pair_cnt[seq[forced]][seq[forced + 1]] += 1.0;
            }
        }
        mean_acc[mode] = total_acc / N;
        double max_marg_err = 0.0;
        for (int j = forced; j <= gamma; ++j) {
            for (int v = 0; v < V; ++v) {
                max_marg_err = std::max(max_marg_err, std::abs(pos_cnt[j][v] / N - Mb[v]));
            }
        }
        double max_pair_err = 0.0;
        for (int u = 0; u < V; ++u) {
            for (int v = 0; v < V; ++v) {
                max_pair_err = std::max(max_pair_err, std::abs(pair_cnt[u][v] / N - Mb[u] * Mb[v]));
            }
        }
        std::cout << "[gamma=" << gamma << " forced=" << forced << " mode=" << (mode ? "block" : "token")
                  << "] E[acc]=" << mean_acc[mode]
                  << " max_marg_err=" << max_marg_err
                  << " max_pair_err=" << max_pair_err << "\n";
        CHECK(max_marg_err < 0.012, "marginal distribution mismatch!");
        CHECK(max_pair_err < 0.012, "joint pair distribution mismatch!");
    }
    CHECK(mean_acc[1] > mean_acc[0] * 1.03, "block verification did not beat token verification!");
    std::cout << "[PASS] Block Verification gamma=" << gamma << " exactness & +"
              << ((mean_acc[1] / mean_acc[0] - 1.0) * 100.0) << "% E[acc] gain!\n";
}

int main() {
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    run_mc_check(3, 64000, s);
    run_mc_check(2, 64000, s);
    run_mc_check(3, 64000, s, /*forced=*/1);
    CUDA_CHECK(cudaStreamDestroy(s));
    std::cout << "ALL BLOCK VERIFICATION GPU TESTS PASSED!\n";
    return 0;
}
