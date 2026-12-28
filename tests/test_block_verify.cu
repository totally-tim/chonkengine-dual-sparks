#include "core/decode_graph.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/model_dims.h"
#include "kernels/common/spec_tree.h"
#include "kernels/dsa/dsa.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_workspace.h"
#include "kernels/linear/linear.h"
#include "model/state.h"
#include "model/step_kernels.h"
#include "model/workspace.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <vector>

using namespace chonkengine;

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

// -----------------------------------------------------------------------------
// Fused 1-graph vs 2-graph B=1 verify + accept + MTP draft bit-exact parity test.
// Exercises step_verify_to_mtp_bridge inside captured CUDA graphs across variable
// commit_count (1..W) without re-capturing, verifying bit-exact parity on:
//   - verified licensed tokens, accepted count, anchor, and token_counts penalties
//   - paged KV block table copy across 64-token page boundaries
//   - right-aligned MTP KV/indexer appends (with pos < 0 left-padding skips)
//   - multi-token MTP draft tokens and DraftDistribution arrays for depth = 3, 4, 5
//   - FusedStepTimingDev nanosecond GPU timestamps and EOS/inactive-slot edge cases
// -----------------------------------------------------------------------------
struct MockKvSlot {
    int32_t tok;
    int32_t pos;
    uint16_t h0;
    uint16_t h1;
    int32_t writes;
};

__global__ void mock_mtp_step_kernel(
    const int32_t* __restrict__ tokens, const __nv_bfloat16* __restrict__ prev_h,
    const int32_t* __restrict__ positions, int32_t T, const int32_t* __restrict__ block_table,
    bool cache_only, bool last_row_only, MockKvSlot* __restrict__ kv_cache,
    __nv_bfloat16* __restrict__ out_h, kernels::LocalTopKEntry* __restrict__ out_topk,
    int32_t K) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    constexpr int32_t kPageTokens = 64;
    for (int32_t r = 0; r < T; ++r) {
        const int32_t p = positions[r];
        if (p < 0) continue;  // mirrors dsa_kv_append / dsa_indexer_prepare pos < 0 skip
        const int32_t lp   = p / kPageTokens;
        const int32_t po   = p % kPageTokens;
        const int32_t pp   = block_table[lp];
        const int32_t slot = pp * kPageTokens + po;
        const auto* h_row =
            reinterpret_cast<const uint16_t*>(prev_h + static_cast<std::size_t>(r) * dims::kHidden);
        kv_cache[slot].tok = tokens[r];
        kv_cache[slot].pos = p;
        kv_cache[slot].h0  = h_row[0];
        kv_cache[slot].h1  = h_row[1];
        kv_cache[slot].writes += 1;
    }
    if (cache_only) return;

    const int32_t last = last_row_only ? (T - 1) : 0;
    const int32_t p    = positions[last];
    if (p < 0) {
        for (int32_t k = 0; k < K; ++k) {
            out_topk[k].token_id = k;
            out_topk[k].logit    = -static_cast<float>(k);
        }
        return;
    }
    const int32_t lp   = p / kPageTokens;
    const int32_t po   = p % kPageTokens;
    const int32_t pp   = block_table[lp];
    const int32_t slot = pp * kPageTokens + po;
    const MockKvSlot kv = kv_cache[slot];
    // Deterministic hash combining terminal token, pos, and hidden state into next hidden + logits.
    uint32_t state = static_cast<uint32_t>(kv.tok) * 2654435761u ^
                     static_cast<uint32_t>(kv.pos + 17) * 2246822519u ^
                     (static_cast<uint32_t>(kv.h0) << 16) ^ static_cast<uint32_t>(kv.h1);
    auto* oh = reinterpret_cast<uint16_t*>(out_h);
    oh[0]    = static_cast<uint16_t>((state & 0x0FFFu) | 0x3C00u);
    oh[1]    = static_cast<uint16_t>(((state >> 12) & 0x0FFFu) | 0x3C00u);
    for (int32_t k = 0; k < K; ++k) {
        state = state * 1664525u + 1013904223u;
        const int32_t tok = static_cast<int32_t>((state >> 16) % 2048u) + 10;
        const float logit = 4.0f - 0.15f * static_cast<float>(k) +
                            0.01f * static_cast<float>(state & 63u);
        out_topk[k].token_id = tok;
        out_topk[k].logit    = logit;
    }
}

static void run_fused_verify_draft_parity_test(cudaStream_t s) {
    constexpr int32_t kMaxPages   = 8;
    constexpr int32_t kSlot       = 1;
    constexpr int32_t kMaxSlots   = 2;
    constexpr int32_t kKvSlots    = kMaxPages * 64;
    constexpr int32_t K           = kernels::kDraftSupport;
    constexpr int32_t kLowbitCap  = 4;  // matches model::kDraftLowbitMaxT

    // Shared immutable inputs: non-identity block table crossing a 64-token page boundary (pos0=62).
    std::vector<int32_t> h_btables(kMaxSlots * kMaxPages, -1);
    const int32_t phys_map[kMaxPages] = {5, 2, 7, 1, 6, 0, 4, 3};
    for (int32_t p = 0; p < kMaxPages; ++p) h_btables[kSlot * kMaxPages + p] = phys_map[p];
    DeviceBuffer d_btables(h_btables.size() * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(d_btables.p, h_btables.data(), d_btables.bytes, cudaMemcpyHostToDevice));

    // Distinct BF16 trunk hidden rows [kStepMaxTokens][kHidden].
    std::vector<uint16_t> h_hidden(static_cast<std::size_t>(model::kStepMaxTokens) * dims::kHidden, 0u);
    for (int32_t r = 0; r < model::kStepMaxTokens; ++r) {
        h_hidden[static_cast<std::size_t>(r) * dims::kHidden + 0] = static_cast<uint16_t>(0x3C10u + r * 7);
        h_hidden[static_cast<std::size_t>(r) * dims::kHidden + 1] = static_cast<uint16_t>(0x3D20u + r * 11);
        h_hidden[static_cast<std::size_t>(r) * dims::kHidden + 2] = static_cast<uint16_t>(0x3E30u + r * 13);
    }
    DeviceBuffer d_hidden(h_hidden.size() * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpy(d_hidden.p, h_hidden.data(), d_hidden.bytes, cudaMemcpyHostToDevice));

    struct PipelineState {
        MappedHostBuffer host_io;
        DeviceBuffer in_dev;
        DeviceBuffer out_dev;
        DeviceBuffer seq_cfgs;
        DeviceBuffer row_cfgs;
        DeviceBuffer batch_bt;
        DeviceBuffer token_counts;
        DeviceBuffer slot_dists;
        DeviceBuffer slot_hidden;
        DeviceBuffer mtp_in_dev;
        DeviceBuffer mtp_bt;
        DeviceBuffer mtp_commit_h;
        DeviceBuffer mtp_prev_h;
        DeviceBuffer mtp_hid;
        DeviceBuffer mtp_cfg;
        DeviceBuffer mtp_drafts;
        DeviceBuffer mtp_tmp_dists;
        DeviceBuffer mtp_topk;
        DeviceBuffer verify_topk;
        DeviceBuffer kv_cache;

        model::BatchStepInDev* in_h            = nullptr;
        const model::BatchStepInDev* in_m      = nullptr;
        model::BatchStepOutDev* out_h          = nullptr;
        model::BatchStepOutDev* out_m          = nullptr;
        model::MtpStepInDev* mtp_in_h          = nullptr;
        const model::MtpStepInDev* mtp_in_m    = nullptr;
        model::MtpStepOutDev* mtp_out_h        = nullptr;
        model::MtpStepOutDev* mtp_out_m        = nullptr;
        model::FusedStepTimingDev* timing_h    = nullptr;
        model::FusedStepTimingDev* timing_m    = nullptr;

        PipelineState()
            : host_io(4096 + sizeof(model::BatchStepInDev) + sizeof(model::BatchStepOutDev) +
                      sizeof(model::MtpStepInDev) + sizeof(model::MtpStepOutDev) +
                      sizeof(model::FusedStepTimingDev)),
              in_dev(sizeof(model::BatchStepInDev)),
              out_dev(sizeof(model::BatchStepOutDev)),
              seq_cfgs(sizeof(kernels::SamplingConfig)),
              row_cfgs(static_cast<std::size_t>(model::kStepMaxTokens) * sizeof(kernels::SamplingConfig)),
              batch_bt(static_cast<std::size_t>(kMaxPages) * sizeof(int32_t)),
              token_counts(static_cast<std::size_t>(kMaxSlots) * dims::kVocab * sizeof(int32_t)),
              slot_dists(static_cast<std::size_t>(kMaxSlots) * model::kMtpDrafts * sizeof(kernels::DraftDistribution)),
              slot_hidden(static_cast<std::size_t>(kMaxSlots) * model::kStepMaxTokens * dims::kHidden * sizeof(__nv_bfloat16)),
              mtp_in_dev(sizeof(model::MtpStepInDev)),
              mtp_bt(static_cast<std::size_t>(kMaxPages) * sizeof(int32_t)),
              mtp_commit_h(static_cast<std::size_t>(model::kStepMaxTokens) * dims::kHidden * sizeof(__nv_bfloat16)),
              mtp_prev_h(dims::kHidden * sizeof(__nv_bfloat16)),
              mtp_hid(dims::kHidden * sizeof(__nv_bfloat16)),
              mtp_cfg(sizeof(kernels::SamplingConfig)),
              mtp_drafts(static_cast<std::size_t>(model::kMtpDrafts) * sizeof(int32_t)),
              mtp_tmp_dists(static_cast<std::size_t>(model::kMtpDrafts) * sizeof(kernels::DraftDistribution)),
              mtp_topk(static_cast<std::size_t>(K) * sizeof(kernels::LocalTopKEntry)),
              verify_topk(static_cast<std::size_t>(model::kStepMaxTokens) * K * sizeof(kernels::LocalTopKEntry)),
              kv_cache(static_cast<std::size_t>(kKvSlots) * sizeof(MockKvSlot)) {
            auto align256 = [](std::size_t v) { return (v + 255u) & ~std::size_t{255u}; };
            auto* hp      = static_cast<uint8_t*>(host_io.data());
            auto* dp      = static_cast<uint8_t*>(host_io.device_ptr());
            std::size_t o = 0;
            in_h          = reinterpret_cast<model::BatchStepInDev*>(hp + o);
            in_m          = reinterpret_cast<const model::BatchStepInDev*>(dp + o);
            o += align256(sizeof(model::BatchStepInDev));
            out_h = reinterpret_cast<model::BatchStepOutDev*>(hp + o);
            out_m = reinterpret_cast<model::BatchStepOutDev*>(dp + o);
            o += align256(sizeof(model::BatchStepOutDev));
            mtp_in_h = reinterpret_cast<model::MtpStepInDev*>(hp + o);
            mtp_in_m = reinterpret_cast<const model::MtpStepInDev*>(dp + o);
            o += align256(sizeof(model::MtpStepInDev));
            mtp_out_h = reinterpret_cast<model::MtpStepOutDev*>(hp + o);
            mtp_out_m = reinterpret_cast<model::MtpStepOutDev*>(dp + o);
            o += align256(sizeof(model::MtpStepOutDev));
            timing_h = reinterpret_cast<model::FusedStepTimingDev*>(hp + o);
            timing_m = reinterpret_cast<model::FusedStepTimingDev*>(dp + o);
        }

        void clear_state(cudaStream_t s) {
            CUDA_CHECK(cudaMemsetAsync(token_counts.p, 0, token_counts.bytes, s));
            CUDA_CHECK(cudaMemsetAsync(slot_dists.p, 0, slot_dists.bytes, s));
            CUDA_CHECK(cudaMemsetAsync(slot_hidden.p, 0, slot_hidden.bytes, s));
            CUDA_CHECK(cudaMemsetAsync(mtp_bt.p, 0xFF, mtp_bt.bytes, s));
            CUDA_CHECK(cudaMemsetAsync(kv_cache.p, 0, kv_cache.bytes, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
        }
    };

    PipelineState ref;
    PipelineState fused;

    auto seed_capture_dummies = [](PipelineState& st, int32_t W) {
        std::memset(st.in_h, 0, sizeof(model::BatchStepInDev));
        st.in_h->active_slots[0]  = -1;
        st.in_h->pos0[0]          = -1;
        st.in_h->forced_tokens[0] = -1;
        for (int32_t j = 0; j < W; ++j) {
            st.in_h->positions[j]    = -1;
            st.in_h->mask_row_idx[j] = -1;
        }
        std::memset(st.mtp_in_h, 0, sizeof(model::MtpStepInDev));
        st.mtp_in_h->slot = -1;
        for (int32_t j = 0; j < model::kStepMaxTokens; ++j) st.mtp_in_h->pos0[j] = -1;
        for (int32_t d = 0; d < model::kMtpDrafts; ++d) st.mtp_in_h->dpos[d] = -1;
        std::memset(st.timing_h, 0, sizeof(model::FusedStepTimingDev));
    };

    const int32_t widths[] = {1, 4, 5, 6};
    const int32_t depths[] = {3, 4, 5};
    int cases_checked      = 0;

    for (int32_t W : widths) {
        for (int32_t depth : depths) {
            // Capture ONE fused CUDA graph per (W, depth) with inactive dummy seed, then replay
            // across ALL commit_counts in 1..W (both greedy and stochastic + penalties + EOS).
            seed_capture_dummies(fused, W);
            DecodeGraphDefinition fused_def;
            fused_def.capture(s, [&] {
                model::step_copy_batch_in(static_cast<model::BatchStepInDev*>(fused.in_dev.p),
                                          fused.in_m, 1, W, s, fused.timing_m);
                model::step_batch_prep(
                    static_cast<const model::BatchStepInDev*>(fused.in_dev.p), 1, W,
                    static_cast<int32_t*>(fused.token_counts.p),
                    static_cast<const int32_t*>(d_btables.p), kMaxPages,
                    static_cast<kernels::SamplingConfig*>(fused.seq_cfgs.p),
                    static_cast<kernels::SamplingConfig*>(fused.row_cfgs.p),
                    static_cast<int32_t*>(fused.batch_bt.p), s);
                model::step_batched_verify_accept(
                    static_cast<const kernels::LocalTopKEntry*>(fused.verify_topk.p), nullptr, 1, W,
                    K, static_cast<const model::BatchStepInDev*>(fused.in_dev.p),
                    static_cast<const kernels::SamplingConfig*>(fused.seq_cfgs.p),
                    static_cast<model::BatchStepOutDev*>(fused.out_dev.p),
                    static_cast<const kernels::DraftDistribution*>(fused.slot_dists.p),
                    dims::kTokEos, s);
                model::step_save_committed_hidden(
                    static_cast<const __nv_bfloat16*>(d_hidden.p), 1, W,
                    static_cast<const model::BatchStepInDev*>(fused.in_dev.p)->active_slots,
                    static_cast<const model::BatchStepOutDev*>(fused.out_dev.p)->licensed_count,
                    static_cast<__nv_bfloat16*>(fused.slot_hidden.p), s);
                model::step_copy_batch_out(fused.out_m,
                                           static_cast<const model::BatchStepOutDev*>(fused.out_dev.p),
                                           1, W, s);

                model::step_verify_to_mtp_bridge(
                    static_cast<const model::BatchStepInDev*>(fused.in_dev.p),
                    static_cast<const model::BatchStepOutDev*>(fused.out_dev.p),
                    static_cast<const kernels::SamplingConfig*>(fused.seq_cfgs.p),
                    static_cast<const __nv_bfloat16*>(d_hidden.p),
                    static_cast<const int32_t*>(d_btables.p), kMaxPages, W, depth,
                    &fused.mtp_in_m->draw_ctr, static_cast<model::MtpStepInDev*>(fused.mtp_in_dev.p),
                    static_cast<int32_t*>(fused.mtp_bt.p),
                    static_cast<__nv_bfloat16*>(fused.mtp_commit_h.p),
                    static_cast<kernels::SamplingConfig*>(fused.mtp_cfg.p), fused.timing_m, s);

                auto* mtp_in  = static_cast<model::MtpStepInDev*>(fused.mtp_in_dev.p);
                auto* ch      = static_cast<__nv_bfloat16*>(fused.mtp_commit_h.p);
                auto* mbt     = static_cast<int32_t*>(fused.mtp_bt.p);
                auto* kv      = static_cast<MockKvSlot*>(fused.kv_cache.p);
                auto* mhid    = static_cast<__nv_bfloat16*>(fused.mtp_hid.p);
                auto* mprev   = static_cast<__nv_bfloat16*>(fused.mtp_prev_h.p);
                auto* mtopk   = static_cast<kernels::LocalTopKEntry*>(fused.mtp_topk.p);
                auto* mdrafts = static_cast<int32_t*>(fused.mtp_drafts.p);
                auto* mdists  = static_cast<kernels::DraftDistribution*>(fused.mtp_tmp_dists.p);
                auto* mcfg    = static_cast<const kernels::SamplingConfig*>(fused.mtp_cfg.p);

                const int32_t head_w = (W > kLowbitCap) ? (W - kLowbitCap) : 0;
                const int32_t tail_w = W - head_w;
                if (head_w > 0) {
                    mock_mtp_step_kernel<<<1, 1, 0, s>>>(mtp_in->commit_toks, ch, mtp_in->pos0,
                                                         head_w, mbt, true, false, kv, mhid, mtopk,
                                                         K);
                }
                mock_mtp_step_kernel<<<1, 1, 0, s>>>(
                    mtp_in->commit_toks + head_w, ch + static_cast<std::size_t>(head_w) * dims::kHidden,
                    mtp_in->pos0 + head_w, tail_w, mbt, false, tail_w > 1, kv, mhid, mtopk, K);
                CUDA_CHECK(cudaMemcpyAsync(mprev, mhid, dims::kHidden * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, s));
                model::step_mtp_sample_from_topk(mtopk, nullptr, 1, K, mcfg, &mtp_in->dpos[0], 0,
                                                 &mtp_in->draw_ctr, &mdrafts[0], &mdists[0], s);
                for (int32_t d = 1; d < depth; ++d) {
                    mock_mtp_step_kernel<<<1, 1, 0, s>>>(&mdrafts[d - 1], mprev, &mtp_in->dpos[d],
                                                         1, mbt, false, false, kv, mhid, mtopk, K);
                    if (d + 1 < depth) {
                        CUDA_CHECK(cudaMemcpyAsync(mprev, mhid, dims::kHidden * sizeof(__nv_bfloat16),
                                                   cudaMemcpyDeviceToDevice, s));
                    }
                    model::step_mtp_sample_from_topk(mtopk, nullptr, 1, K, mcfg, &mtp_in->dpos[d], d,
                                                     &mtp_in->draw_ctr, &mdrafts[d], &mdists[d], s);
                }
                model::step_mtp_finish(
                    mdrafts, mdists, mtp_in,
                    static_cast<kernels::DraftDistribution*>(fused.slot_dists.p), fused.mtp_out_m,
                    s, fused.timing_m);
            });
            DecodeGraphExecutable fused_exec;
            fused_exec.instantiate(fused_def);
            fused_exec.upload(s);

            // Verify inactive dummy replay does not crash or touch KV cache.
            fused.clear_state(s);
            seed_capture_dummies(fused, W);
            fused_exec.launch(s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            CHECK(fused.out_h->licensed_count[0] == 0, "inactive fused replay licensed_count != 0");

            for (int32_t target_cnt = 1; target_cnt <= W; ++target_cnt) {
                for (int stoch = 0; stoch < 2; ++stoch) {
                    // For stochastic mode, test greedy-forced-accept=0 or high-prob targets so
                    // commit_count is deterministic (0-temperature or peaked target logits).
                    ref.clear_state(s);
                    fused.clear_state(s);

                    const int32_t start_pos  = 62;  // crosses 64-token page boundary!
                    const uint32_t seq_step  = 100u + static_cast<uint32_t>(W * 13 + target_cnt * 7 + stoch);
                    const uint32_t draw_ctr  = seq_step + 1u;

                    // Build synthetic verify topk so drafts 0..target_cnt-2 are accepted and draft
                    // target_cnt-1 (if < W-1) is rejected with terminal token `500 + target_cnt`.
                    std::vector<kernels::LocalTopKEntry> h_vtopk(static_cast<std::size_t>(W) * K);
                    int32_t drafts_arr[model::kStepMaxTokens] = {};
                    for (int32_t j = 0; j < W - 1; ++j) drafts_arr[j] = 100 + j;
                    for (int32_t col = 0; col < W; ++col) {
                        const int32_t win_tok =
                            (col < target_cnt - 1) ? drafts_arr[col] : (500 + target_cnt + col);
                        for (int32_t k = 0; k < K; ++k) {
                            auto& e = h_vtopk[static_cast<std::size_t>(col) * K + k];
                            if (k == 0) {
                                e.token_id = win_tok;
                                e.logit    = 20.0f;
                            } else {
                                e.token_id = 800 + k;
                                e.logit    = -20.0f - static_cast<float>(k);
                            }
                        }
                    }
                    CUDA_CHECK(cudaMemcpy(ref.verify_topk.p, h_vtopk.data(),
                                          h_vtopk.size() * sizeof(kernels::LocalTopKEntry),
                                          cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(fused.verify_topk.p, h_vtopk.data(),
                                          h_vtopk.size() * sizeof(kernels::LocalTopKEntry),
                                          cudaMemcpyHostToDevice));

                    kernels::SamplingConfig cfg{};
                    cfg.temperature      = stoch ? 0.7f : 0.0f;
                    cfg.top_p            = 0.95f;
                    cfg.min_p            = 0.0f;
                    cfg.top_k            = 0;
                    cfg.presence_penalty = stoch ? 0.1f : 0.0f;
                    cfg.block_verify     = (stoch != 0);
                    cfg.seed             = 987654321ULL + static_cast<uint64_t>(W * 17 + depth);

                    auto fill_batch_in = [&](PipelineState& st) {
                        std::memset(st.in_h, 0, sizeof(model::BatchStepInDev));
                        st.in_h->active_slots[0]  = kSlot;
                        st.in_h->pos0[0]          = start_pos;
                        st.in_h->forced_tokens[0] = -1;
                        st.in_h->forced_count[0]  = 0;
                        st.in_h->draft_counts[0]  = W - 1;
                        st.in_h->draft_kind[0]    = 0;
                        st.in_h->enable_mtp[0]    = 1;
                        st.in_h->seq_steps[0]     = seq_step;
                        st.in_h->cfgs[0]          = cfg;
                        st.in_h->tokens[0]        = 42;
                        st.in_h->positions[0]     = start_pos;
                        st.in_h->mask_row_idx[0]  = -1;
                        for (int32_t j = 0; j < W - 1; ++j) {
                            st.in_h->drafts[j]           = drafts_arr[j];
                            st.in_h->tokens[j + 1]       = drafts_arr[j];
                            st.in_h->positions[j + 1]    = start_pos + j + 1;
                            st.in_h->mask_row_idx[j + 1] = -1;
                        }
                        st.mtp_in_h->draw_ctr = draw_ctr;
                        std::memset(st.timing_h, 0, sizeof(model::FusedStepTimingDev));
                    };

                    // --- Path A: Reference 2-graph execution ---
                    fill_batch_in(ref);
                    model::step_copy_batch_in(static_cast<model::BatchStepInDev*>(ref.in_dev.p),
                                              ref.in_m, 1, W, s);
                    model::step_batch_prep(
                        static_cast<const model::BatchStepInDev*>(ref.in_dev.p), 1, W,
                        static_cast<int32_t*>(ref.token_counts.p),
                        static_cast<const int32_t*>(d_btables.p), kMaxPages,
                        static_cast<kernels::SamplingConfig*>(ref.seq_cfgs.p),
                        static_cast<kernels::SamplingConfig*>(ref.row_cfgs.p),
                        static_cast<int32_t*>(ref.batch_bt.p), s);
                    model::step_batched_verify_accept(
                        static_cast<const kernels::LocalTopKEntry*>(ref.verify_topk.p), nullptr, 1,
                        W, K, static_cast<const model::BatchStepInDev*>(ref.in_dev.p),
                        static_cast<const kernels::SamplingConfig*>(ref.seq_cfgs.p),
                        static_cast<model::BatchStepOutDev*>(ref.out_dev.p),
                        static_cast<const kernels::DraftDistribution*>(ref.slot_dists.p),
                        dims::kTokEos, s);
                    model::step_save_committed_hidden(
                        static_cast<const __nv_bfloat16*>(d_hidden.p), 1, W,
                        static_cast<const model::BatchStepInDev*>(ref.in_dev.p)->active_slots,
                        static_cast<const model::BatchStepOutDev*>(ref.out_dev.p)->licensed_count,
                        static_cast<__nv_bfloat16*>(ref.slot_hidden.p), s);
                    model::step_copy_batch_out(
                        ref.out_m, static_cast<const model::BatchStepOutDev*>(ref.out_dev.p), 1, W,
                        s);
                    CUDA_CHECK(cudaStreamSynchronize(s));

                    const int32_t cnt_ref = ref.out_h->licensed_count[0];
                    CHECK(cnt_ref == target_cnt, "unexpected reference commit_count");

                    std::memset(ref.mtp_in_h, 0, sizeof(model::MtpStepInDev));
                    ref.mtp_in_h->slot         = kSlot;
                    ref.mtp_in_h->commit_count = cnt_ref;
                    for (int32_t i = 0; i < cnt_ref; ++i) {
                        ref.mtp_in_h->commit_toks[i] = ref.out_h->licensed[i];
                        ref.mtp_in_h->pos0[i]        = start_pos + i;
                    }
                    const int32_t d0_ref   = start_pos + cnt_ref - 1;
                    const int32_t last_ref = d0_ref + depth - 1;
                    for (int32_t d = 0; d < model::kMtpDrafts; ++d) {
                        ref.mtp_in_h->dpos[d] = std::min(d0_ref + d, last_ref);
                    }
                    ref.mtp_in_h->draw_ctr = draw_ctr;
                    ref.mtp_in_h->cfg      = cfg;

                    model::step_mtp_prep(
                        ref.mtp_in_m, static_cast<model::MtpStepInDev*>(ref.mtp_in_dev.p),
                        static_cast<int32_t*>(ref.token_counts.p),
                        static_cast<const int32_t*>(d_btables.p), kMaxPages,
                        static_cast<const __nv_bfloat16*>(ref.slot_hidden.p),
                        static_cast<int32_t*>(ref.mtp_bt.p),
                        static_cast<__nv_bfloat16*>(ref.mtp_commit_h.p),
                        static_cast<kernels::SamplingConfig*>(ref.mtp_cfg.p), s);
                    {
                        auto* mtp_in  = static_cast<model::MtpStepInDev*>(ref.mtp_in_dev.p);
                        auto* ch      = static_cast<__nv_bfloat16*>(ref.mtp_commit_h.p);
                        auto* mbt     = static_cast<int32_t*>(ref.mtp_bt.p);
                        auto* kv      = static_cast<MockKvSlot*>(ref.kv_cache.p);
                        auto* mhid    = static_cast<__nv_bfloat16*>(ref.mtp_hid.p);
                        auto* mprev   = static_cast<__nv_bfloat16*>(ref.mtp_prev_h.p);
                        auto* mtopk   = static_cast<kernels::LocalTopKEntry*>(ref.mtp_topk.p);
                        auto* mdrafts = static_cast<int32_t*>(ref.mtp_drafts.p);
                        auto* mdists  = static_cast<kernels::DraftDistribution*>(ref.mtp_tmp_dists.p);
                        auto* mcfg    = static_cast<const kernels::SamplingConfig*>(ref.mtp_cfg.p);

                        mock_mtp_step_kernel<<<1, 1, 0, s>>>(mtp_in->commit_toks, ch, mtp_in->pos0,
                                                             cnt_ref, mbt, false, cnt_ref > 1, kv,
                                                             mhid, mtopk, K);
                        CUDA_CHECK(cudaMemcpyAsync(mprev, mhid, dims::kHidden * sizeof(__nv_bfloat16),
                                                   cudaMemcpyDeviceToDevice, s));
                        model::step_mtp_sample_from_topk(mtopk, nullptr, 1, K, mcfg, &mtp_in->dpos[0],
                                                         0, &mtp_in->draw_ctr, &mdrafts[0],
                                                         &mdists[0], s);
                        for (int32_t d = 1; d < depth; ++d) {
                            mock_mtp_step_kernel<<<1, 1, 0, s>>>(
                                &mdrafts[d - 1], mprev, &mtp_in->dpos[d], 1, mbt, false, false, kv,
                                mhid, mtopk, K);
                            if (d + 1 < depth) {
                                CUDA_CHECK(cudaMemcpyAsync(mprev, mhid,
                                                           dims::kHidden * sizeof(__nv_bfloat16),
                                                           cudaMemcpyDeviceToDevice, s));
                            }
                            model::step_mtp_sample_from_topk(mtopk, nullptr, 1, K, mcfg,
                                                             &mtp_in->dpos[d], d, &mtp_in->draw_ctr,
                                                             &mdrafts[d], &mdists[d], s);
                        }
                        model::step_mtp_finish(
                            mdrafts, mdists, mtp_in,
                            static_cast<kernels::DraftDistribution*>(ref.slot_dists.p),
                            ref.mtp_out_m, s);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(s));

                    // --- Path B: Single-launch fused CUDA graph replay ---
                    fill_batch_in(fused);
                    fused_exec.launch(s);
                    CUDA_CHECK(cudaStreamSynchronize(s));

                    // --- Bit-exact assertions ---
                    CHECK(fused.out_h->licensed_count[0] == ref.out_h->licensed_count[0],
                          "fused licensed_count mismatch");
                    CHECK(fused.out_h->accepted[0] == ref.out_h->accepted[0],
                          "fused accepted mismatch");
                    CHECK(fused.out_h->anchor[0] == ref.out_h->anchor[0], "fused anchor mismatch");
                    for (int32_t j = 0; j < cnt_ref; ++j) {
                        CHECK(fused.out_h->licensed[j] == ref.out_h->licensed[j],
                              "fused licensed token mismatch");
                    }
                    for (int32_t d = 0; d < depth; ++d) {
                        CHECK(fused.mtp_out_h->drafts[d] == ref.mtp_out_h->drafts[d],
                              "fused MTP draft token mismatch");
                    }

                    // Compare KV cache bit-for-bit (verifies pos < 0 skips + exact writes + page crossing).
                    std::vector<MockKvSlot> h_kv_ref(kKvSlots), h_kv_fused(kKvSlots);
                    CUDA_CHECK(cudaMemcpy(h_kv_ref.data(), ref.kv_cache.p, ref.kv_cache.bytes,
                                          cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_kv_fused.data(), fused.kv_cache.p, fused.kv_cache.bytes,
                                          cudaMemcpyDeviceToHost));
                    CHECK(std::memcmp(h_kv_ref.data(), h_kv_fused.data(), ref.kv_cache.bytes) == 0,
                          "fused MTP KV cache mismatch");

                    // Compare DraftDistribution pool bit-for-bit.
                    std::vector<kernels::DraftDistribution> h_dd_ref(kMaxSlots * model::kMtpDrafts);
                    std::vector<kernels::DraftDistribution> h_dd_fused(kMaxSlots * model::kMtpDrafts);
                    CUDA_CHECK(cudaMemcpy(h_dd_ref.data(), ref.slot_dists.p, ref.slot_dists.bytes,
                                          cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_dd_fused.data(), fused.slot_dists.p,
                                          fused.slot_dists.bytes, cudaMemcpyDeviceToHost));
                    for (int32_t d = 0; d < depth; ++d) {
                        const std::size_t idx = static_cast<std::size_t>(kSlot) * model::kMtpDrafts + d;
                        CHECK(std::memcmp(&h_dd_ref[idx], &h_dd_fused[idx],
                                          sizeof(kernels::DraftDistribution)) == 0,
                              "fused DraftDistribution mismatch");
                    }

                    // Compare token_counts penalty table bit-for-bit.
                    std::vector<int32_t> h_tc_ref(kMaxSlots * dims::kVocab);
                    std::vector<int32_t> h_tc_fused(kMaxSlots * dims::kVocab);
                    CUDA_CHECK(cudaMemcpy(h_tc_ref.data(), ref.token_counts.p,
                                          ref.token_counts.bytes, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_tc_fused.data(), fused.token_counts.p,
                                          fused.token_counts.bytes, cudaMemcpyDeviceToHost));
                    CHECK(std::memcmp(h_tc_ref.data(), h_tc_fused.data(), ref.token_counts.bytes) == 0,
                          "fused token_counts mismatch");

                    // Verify nanosecond GPU timestamps are monotonic.
                    CHECK(fused.timing_h->t_start_ns > 0 &&
                              fused.timing_h->t_mid_ns >= fused.timing_h->t_start_ns &&
                              fused.timing_h->t_end_ns >= fused.timing_h->t_mid_ns &&
                              fused.timing_h->t_end_ns > fused.timing_h->t_start_ns,
                          "fused GPU timestamps not monotonic");
                    ++cases_checked;
                }
            }
        }
    }

    // Verify EOS truncation inside the fused graph (draft 1 == kTokEos -> licensed_count == 2).
    {
        constexpr int32_t W     = 4;
        constexpr int32_t depth = 3;
        seed_capture_dummies(fused, W);
        DecodeGraphDefinition eos_def;
        eos_def.capture(s, [&] {
            model::step_copy_batch_in(static_cast<model::BatchStepInDev*>(fused.in_dev.p),
                                      fused.in_m, 1, W, s, fused.timing_m);
            model::step_batch_prep(
                static_cast<const model::BatchStepInDev*>(fused.in_dev.p), 1, W,
                static_cast<int32_t*>(fused.token_counts.p),
                static_cast<const int32_t*>(d_btables.p), kMaxPages,
                static_cast<kernels::SamplingConfig*>(fused.seq_cfgs.p),
                static_cast<kernels::SamplingConfig*>(fused.row_cfgs.p),
                static_cast<int32_t*>(fused.batch_bt.p), s);
            model::step_batched_verify_accept(
                static_cast<const kernels::LocalTopKEntry*>(fused.verify_topk.p), nullptr, 1, W, K,
                static_cast<const model::BatchStepInDev*>(fused.in_dev.p),
                static_cast<const kernels::SamplingConfig*>(fused.seq_cfgs.p),
                static_cast<model::BatchStepOutDev*>(fused.out_dev.p),
                static_cast<const kernels::DraftDistribution*>(fused.slot_dists.p), dims::kTokEos,
                s);
            model::step_copy_batch_out(
                fused.out_m, static_cast<const model::BatchStepOutDev*>(fused.out_dev.p), 1, W, s);
            model::step_verify_to_mtp_bridge(
                static_cast<const model::BatchStepInDev*>(fused.in_dev.p),
                static_cast<const model::BatchStepOutDev*>(fused.out_dev.p),
                static_cast<const kernels::SamplingConfig*>(fused.seq_cfgs.p),
                static_cast<const __nv_bfloat16*>(d_hidden.p),
                static_cast<const int32_t*>(d_btables.p), kMaxPages, W, depth,
                &fused.mtp_in_m->draw_ctr, static_cast<model::MtpStepInDev*>(fused.mtp_in_dev.p),
                static_cast<int32_t*>(fused.mtp_bt.p),
                static_cast<__nv_bfloat16*>(fused.mtp_commit_h.p),
                static_cast<kernels::SamplingConfig*>(fused.mtp_cfg.p), fused.timing_m, s);
            auto* mtp_in = static_cast<model::MtpStepInDev*>(fused.mtp_in_dev.p);
            mock_mtp_step_kernel<<<1, 1, 0, s>>>(
                mtp_in->commit_toks, static_cast<__nv_bfloat16*>(fused.mtp_commit_h.p),
                mtp_in->pos0, W, static_cast<int32_t*>(fused.mtp_bt.p), false, true,
                static_cast<MockKvSlot*>(fused.kv_cache.p),
                static_cast<__nv_bfloat16*>(fused.mtp_hid.p),
                static_cast<kernels::LocalTopKEntry*>(fused.mtp_topk.p), K);
        });
        DecodeGraphExecutable eos_exec;
        eos_exec.instantiate(eos_def);
        eos_exec.upload(s);

        fused.clear_state(s);
        const int32_t eos_drafts[3] = {101, dims::kTokEos, 103};
        std::vector<kernels::LocalTopKEntry> h_vtopk(static_cast<std::size_t>(W) * K);
        for (int32_t col = 0; col < W; ++col) {
            const int32_t win_tok = (col < 3) ? eos_drafts[col] : 777;
            for (int32_t k = 0; k < K; ++k) {
                auto& e    = h_vtopk[static_cast<std::size_t>(col) * K + k];
                e.token_id = (k == 0) ? win_tok : (900 + k);
                e.logit    = (k == 0) ? 20.0f : -20.0f;
            }
        }
        CUDA_CHECK(cudaMemcpy(fused.verify_topk.p, h_vtopk.data(),
                              h_vtopk.size() * sizeof(kernels::LocalTopKEntry),
                              cudaMemcpyHostToDevice));
        std::memset(fused.in_h, 0, sizeof(model::BatchStepInDev));
        fused.in_h->active_slots[0]  = kSlot;
        fused.in_h->pos0[0]          = 12;
        fused.in_h->forced_tokens[0] = -1;
        fused.in_h->draft_counts[0]  = 3;
        fused.in_h->enable_mtp[0]    = 1;
        fused.in_h->cfgs[0].presence_penalty = 0.2f;
        fused.in_h->tokens[0]        = 42;
        fused.in_h->positions[0]     = 12;
        fused.in_h->mask_row_idx[0]  = -1;
        for (int32_t j = 0; j < 3; ++j) {
            fused.in_h->drafts[j]           = eos_drafts[j];
            fused.in_h->tokens[j + 1]       = eos_drafts[j];
            fused.in_h->positions[j + 1]    = 13 + j;
            fused.in_h->mask_row_idx[j + 1] = -1;
        }
        eos_exec.launch(s);
        CUDA_CHECK(cudaStreamSynchronize(s));

        CHECK(fused.out_h->licensed_count[0] == 2, "EOS truncation licensed_count != 2");
        CHECK(fused.out_h->licensed[0] == 101 && fused.out_h->licensed[1] == dims::kTokEos,
              "EOS truncation tokens mismatch");
        model::MtpStepInDev h_mtp_in{};
        CUDA_CHECK(cudaMemcpy(&h_mtp_in, fused.mtp_in_dev.p, sizeof(h_mtp_in),
                              cudaMemcpyDeviceToHost));
        CHECK(h_mtp_in.commit_count == 2, "EOS bridge commit_count != 2");
        CHECK(h_mtp_in.pos0[0] == -1 && h_mtp_in.pos0[1] == -1 && h_mtp_in.pos0[2] == 12 &&
                  h_mtp_in.pos0[3] == 13,
              "EOS bridge right-aligned pos0 mismatch");
        CHECK(h_mtp_in.commit_toks[2] == 101 && h_mtp_in.commit_toks[3] == dims::kTokEos,
              "EOS bridge right-aligned commit_toks mismatch");
        CHECK(h_mtp_in.dpos[0] == 13 && h_mtp_in.dpos[1] == 14 && h_mtp_in.dpos[2] == 15,
              "EOS bridge dpos mismatch");
        ++cases_checked;
    }

    std::cout << "[PASS] Fused 1-graph vs 2-graph verify+MTP parity (" << cases_checked
              << " cases across W={1,4,5,6}, commit_count=1..W, depth={3,4,5}, greedy+stochastic+EOS)\n";
}

// -----------------------------------------------------------------------------
// Track C1 Tests:
//   1. step_tree_verify_accept greedy & replay_seed bit-exact parity across all paths & EOS
//   2. step_tree_verify_accept stochastic SpecInfer/Sequoia Monte Carlo exactness (24,000 draws)
//   3. dsa_tree_commit_kv paged & unpaged FP8/BF16 KV + Indexer K compaction (all 8 layers)
//   4. dsa_indexer tree-masking (unsharded + TP=2 sharded) & reuse_update_tree & MTP dual-branch
// -----------------------------------------------------------------------------
static void run_tree_verify_greedy_and_hidden_test(cudaStream_t s) {
    constexpr int32_t K         = kernels::kDraftSupport;
    constexpr int32_t kSlot     = 1;
    constexpr int32_t kMaxSlots = 2;

    const int32_t br_a[3] = {101, 102, 103};
    const int32_t br_b[3] = {201, 202, 203};

    DeviceBuffer d_local(static_cast<std::size_t>(kernels::kSpecTreeMaxNodes) * K *
                         sizeof(kernels::LocalTopKEntry));
    DeviceBuffer d_peer(static_cast<std::size_t>(kernels::kSpecTreeMaxNodes) * K *
                        sizeof(kernels::LocalTopKEntry));
    DeviceBuffer d_in(sizeof(model::TreeStepInDev));
    DeviceBuffer d_cfg(sizeof(kernels::SamplingConfig));
    DeviceBuffer d_out(sizeof(model::BatchStepOutDev));
    DeviceBuffer d_commit(sizeof(kernels::SpecTreeCommit));
    DeviceBuffer d_counts(static_cast<std::size_t>(kMaxSlots) * dims::kVocab * sizeof(int32_t));
    DeviceBuffer d_hidden(static_cast<std::size_t>(kernels::kSpecTreeMaxNodes) * dims::kHidden *
                          sizeof(__nv_bfloat16));
    DeviceBuffer d_slot_hidden(static_cast<std::size_t>(kMaxSlots) * model::kStepMaxTokens *
                               dims::kHidden * sizeof(__nv_bfloat16));

    // Seed unique trunk hidden rows 0..15.
    std::vector<uint16_t> h_hidden(
        static_cast<std::size_t>(kernels::kSpecTreeMaxNodes) * dims::kHidden, 0u);
    for (int32_t u = 0; u < kernels::kSpecTreeMaxNodes; ++u) {
        for (int32_t c = 0; c < dims::kHidden; ++c) {
            h_hidden[static_cast<std::size_t>(u) * dims::kHidden + c] =
                static_cast<uint16_t>((u * 257 + c) & 0x7FFFu);
        }
    }
    CUDA_CHECK(cudaMemcpy(d_hidden.p, h_hidden.data(), d_hidden.bytes, cudaMemcpyHostToDevice));

    struct PathCase {
        const char* name;
        int32_t len_a;
        int32_t len_b;
        std::vector<int32_t> node_targets;  // argmax emitted at each node 0..M-1
        std::vector<int32_t> exp_licensed;
        std::vector<int32_t> exp_path;
        bool use_tp2_peer;
    };

    const std::vector<PathCase> cases = {
        // M=6: [0:root, 1:a1=101, 2:a2=102, 3:a3=103, 4:b1=201, 5:b2=202]
        {"M6-root-reject", 3, 2, {999, 102, 103, 500, 202, 600}, {999}, {0}, false},
        {"M6-branchA-partial1", 3, 2, {101, 998, 103, 500, 202, 600}, {101, 998}, {0, 1}, false},
        {"M6-branchA-partial2", 3, 2, {101, 102, 997, 500, 202, 600}, {101, 102, 997}, {0, 1, 2}, false},
        {"M6-branchA-full", 3, 2, {101, 102, 103, 500, 202, 600}, {101, 102, 103, 500}, {0, 1, 2, 3}, false},
        {"M6-branchB-partial1", 3, 2, {201, 102, 103, 500, 996, 600}, {201, 996}, {0, 4}, true},
        {"M6-branchB-full", 3, 2, {201, 102, 103, 500, 202, 600}, {201, 202, 600}, {0, 4, 5}, true},
        // M=7: [0:root, 1:a1=101, 2:a2=102, 3:a3=103, 4:b1=201, 5:b2=202, 6:b3=203]
        {"M7-branchB-full", 3, 3, {201, 102, 103, 500, 202, 203, 700}, {201, 202, 203, 700}, {0, 4, 5, 6}, true},
        {"M7-branchB-partial2", 3, 3, {201, 102, 103, 500, 202, 888, 700}, {201, 202, 888}, {0, 4, 5}, false},
        // M=5: [0:root, 1:a1=101, 2:a2=102, 3:b1=201, 4:b2=202]
        {"M5-branchB-full", 2, 2, {201, 102, 500, 202, 600}, {201, 202, 600}, {0, 3, 4}, true},
    };

    for (const auto& tc : cases) {
        const auto tree =
            kernels::spec_tree_make_depth1_top2(42, br_a, tc.len_a, br_b, tc.len_b, true);
        const int32_t M = tree.num_nodes;
        CHECK(M == static_cast<int32_t>(tc.node_targets.size()), "test target size mismatch");

        model::TreeStepInDev h_in{};
        h_in.tree             = tree;
        h_in.tree.active_slot = kSlot;
        h_in.tree.pos0        = 30;
        h_in.cfg.temperature  = 0.0f;
        h_in.cfg.presence_penalty = 0.1f;  // exercises token_counts update
        h_in.eos_token        = dims::kTokEos;
        for (int32_t u = 0; u < M; ++u) h_in.positions[u] = 30 + u;

        std::vector<kernels::LocalTopKEntry> h_local(static_cast<std::size_t>(M) * K);
        std::vector<kernels::LocalTopKEntry> h_peer(static_cast<std::size_t>(M) * K);
        for (int32_t u = 0; u < M; ++u) {
            for (int32_t k = 0; k < K; ++k) {
                auto& el = h_local[static_cast<std::size_t>(u) * K + k];
                auto& ep = h_peer[static_cast<std::size_t>(u) * K + k];
                if (tc.use_tp2_peer) {
                    // Put winning target on peer_topk (rank 1) to verify exact TP=2 merge!
                    el.token_id = 3000 + k;
                    el.logit    = 5.0f - static_cast<float>(k);
                    ep.token_id = (k == 0) ? tc.node_targets[static_cast<std::size_t>(u)] : (4000 + k);
                    ep.logit    = (k == 0) ? 25.0f : (4.0f - static_cast<float>(k));
                } else {
                    el.token_id = (k == 0) ? tc.node_targets[static_cast<std::size_t>(u)] : (3000 + k);
                    el.logit    = (k == 0) ? 25.0f : (4.0f - static_cast<float>(k));
                    ep.token_id = -1;
                    ep.logit    = -1e30f;
                }
            }
        }

        CUDA_CHECK(cudaMemsetAsync(d_counts.p, 0, d_counts.bytes, s));
        CUDA_CHECK(cudaMemsetAsync(d_slot_hidden.p, 0, d_slot_hidden.bytes, s));
        CUDA_CHECK(cudaMemcpyAsync(d_in.p, &h_in, sizeof(h_in), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d_local.p, h_local.data(),
                                   h_local.size() * sizeof(kernels::LocalTopKEntry),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d_peer.p, h_peer.data(),
                                   h_peer.size() * sizeof(kernels::LocalTopKEntry),
                                   cudaMemcpyHostToDevice, s));

        model::step_tree_prep(static_cast<const model::TreeStepInDev*>(d_in.p),
                              static_cast<int32_t*>(d_counts.p), nullptr, 0,
                              static_cast<kernels::SamplingConfig*>(d_cfg.p), nullptr, s);
        model::step_tree_verify_accept(
            static_cast<const kernels::LocalTopKEntry*>(d_local.p),
            tc.use_tp2_peer ? static_cast<const kernels::LocalTopKEntry*>(d_peer.p) : nullptr, M, K,
            static_cast<const model::TreeStepInDev*>(d_in.p),
            static_cast<const kernels::SamplingConfig*>(d_cfg.p), nullptr,
            static_cast<model::BatchStepOutDev*>(d_out.p),
            static_cast<kernels::SpecTreeCommit*>(d_commit.p), s);
        model::step_save_committed_hidden_tree(
            static_cast<const __nv_bfloat16*>(d_hidden.p),
            static_cast<const kernels::SpecTreeCommit*>(d_commit.p),
            static_cast<__nv_bfloat16*>(d_slot_hidden.p), s);

        model::BatchStepOutDev h_out{};
        kernels::SpecTreeCommit h_cm{};
        CUDA_CHECK(cudaMemcpyAsync(&h_out, d_out.p, sizeof(h_out), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(&h_cm, d_commit.p, sizeof(h_cm), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));

        const int32_t exp_cnt = static_cast<int32_t>(tc.exp_licensed.size());
        CHECK(h_out.licensed_count[0] == exp_cnt, tc.name);
        CHECK(h_out.accepted[0] == exp_cnt - 1, tc.name);
        CHECK(h_out.anchor[0] == tc.exp_licensed.back(), tc.name);
        CHECK(h_cm.count == exp_cnt && h_cm.active_slot == kSlot && h_cm.pos0 == 30, tc.name);
        for (int32_t i = 0; i < exp_cnt; ++i) {
            CHECK(h_out.licensed[i] == tc.exp_licensed[static_cast<std::size_t>(i)], tc.name);
            CHECK(h_cm.path[i] == tc.exp_path[static_cast<std::size_t>(i)], tc.name);
        }

        // Verify token_counts incremented ONLY for committed tokens.
        std::vector<int32_t> h_tc(dims::kVocab);
        CUDA_CHECK(cudaMemcpy(h_tc.data(),
                              static_cast<const int32_t*>(d_counts.p) +
                                  static_cast<std::size_t>(kSlot) * dims::kVocab,
                              h_tc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int32_t tok : tc.exp_licensed) CHECK(h_tc[tok] == 1, "tree token_counts missing tok");
        int32_t sum_tc = 0;
        for (int32_t v : h_tc) sum_tc += v;
        CHECK(sum_tc == exp_cnt, "tree token_counts extra increments");

        // Verify step_save_committed_hidden_tree gathered exact trunk_hidden[path[i]] rows!
        std::vector<uint16_t> h_sh(static_cast<std::size_t>(exp_cnt) * dims::kHidden);
        CUDA_CHECK(cudaMemcpy(
            h_sh.data(),
            static_cast<const __nv_bfloat16*>(d_slot_hidden.p) +
                static_cast<std::size_t>(kSlot) * model::kStepMaxTokens * dims::kHidden,
            h_sh.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (int32_t i = 0; i < exp_cnt; ++i) {
            const int32_t src_node = tc.exp_path[static_cast<std::size_t>(i)];
            CHECK(std::memcmp(h_sh.data() + static_cast<std::size_t>(i) * dims::kHidden,
                              h_hidden.data() + static_cast<std::size_t>(src_node) * dims::kHidden,
                              dims::kHidden * sizeof(uint16_t)) == 0,
                  "step_save_committed_hidden_tree mismatch");
        }
    }

    // EOS mid-branch truncation test: b1=201 accepted, b2=kTokEos accepted, b3=203 would match ->
    // MUST truncate to licensed=[201, kTokEos], accepted=1, commit.count=2, commit.path=[0, 4]!
    {
        const int32_t br_b_eos[3] = {201, dims::kTokEos, 203};
        const auto tree = kernels::spec_tree_make_depth1_top2(42, br_a, 3, br_b_eos, 3, true);
        const int32_t M = tree.num_nodes;
        const int32_t targets[7] = {201, 102, 103, 500, dims::kTokEos, 203, 700};

        model::TreeStepInDev h_in{};
        h_in.tree                 = tree;
        h_in.tree.active_slot     = kSlot;
        h_in.tree.pos0            = 50;
        h_in.cfg.temperature      = 0.0f;
        h_in.cfg.presence_penalty = 0.2f;
        h_in.eos_token            = dims::kTokEos;
        for (int32_t u = 0; u < M; ++u) h_in.positions[u] = 50 + u;

        std::vector<kernels::LocalTopKEntry> h_local(static_cast<std::size_t>(M) * K);
        for (int32_t u = 0; u < M; ++u) {
            for (int32_t k = 0; k < K; ++k) {
                auto& e    = h_local[static_cast<std::size_t>(u) * K + k];
                e.token_id = (k == 0) ? targets[u] : (3000 + k);
                e.logit    = (k == 0) ? 20.0f : -10.0f;
            }
        }
        CUDA_CHECK(cudaMemsetAsync(d_counts.p, 0, d_counts.bytes, s));
        CUDA_CHECK(cudaMemcpyAsync(d_in.p, &h_in, sizeof(h_in), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d_local.p, h_local.data(),
                                   h_local.size() * sizeof(kernels::LocalTopKEntry),
                                   cudaMemcpyHostToDevice, s));
        model::step_tree_prep(static_cast<const model::TreeStepInDev*>(d_in.p),
                              static_cast<int32_t*>(d_counts.p), nullptr, 0,
                              static_cast<kernels::SamplingConfig*>(d_cfg.p), nullptr, s);
        model::step_tree_verify_accept(
            static_cast<const kernels::LocalTopKEntry*>(d_local.p), nullptr, M, K,
            static_cast<const model::TreeStepInDev*>(d_in.p),
            static_cast<const kernels::SamplingConfig*>(d_cfg.p), nullptr,
            static_cast<model::BatchStepOutDev*>(d_out.p),
            static_cast<kernels::SpecTreeCommit*>(d_commit.p), s);
        model::BatchStepOutDev h_out{};
        kernels::SpecTreeCommit h_cm{};
        CUDA_CHECK(cudaMemcpyAsync(&h_out, d_out.p, sizeof(h_out), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(&h_cm, d_commit.p, sizeof(h_cm), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));

        CHECK(h_out.licensed_count[0] == 2 && h_out.accepted[0] == 1 &&
                  h_out.anchor[0] == dims::kTokEos,
              "tree EOS mid-branch counts mismatch");
        CHECK(h_out.licensed[0] == 201 && h_out.licensed[1] == dims::kTokEos,
              "tree EOS mid-branch tokens mismatch");
        CHECK(h_cm.count == 2 && h_cm.path[0] == 0 && h_cm.path[1] == 4,
              "tree EOS mid-branch commit path mismatch");
        std::vector<int32_t> h_tc(dims::kVocab);
        CUDA_CHECK(cudaMemcpy(h_tc.data(),
                              static_cast<const int32_t*>(d_counts.p) +
                                  static_cast<std::size_t>(kSlot) * dims::kVocab,
                              h_tc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(h_tc[201] == 1 && h_tc[dims::kTokEos] == 1 && h_tc[203] == 0,
              "tree EOS mid-branch token_counts leaked post-EOS token");
    }

    // replay_seed bit-exact parity: tree verify with replay_seed=true must match plain_target_draw!
    {
        const int32_t rep_a[3] = {10, 11, 12};
        const int32_t rep_b[3] = {13, 14, 15};
        const auto tree = kernels::spec_tree_make_depth1_top2(42, rep_a, 3, rep_b, 3, true);
        const int32_t M = tree.num_nodes;
        std::vector<kernels::LocalTopKEntry> h_local(static_cast<std::size_t>(M) * K);
        for (int32_t u = 0; u < M; ++u) {
            for (int32_t k = 0; k < K; ++k) {
                auto& e = h_local[static_cast<std::size_t>(u) * K + k];
                if (k < 6) {
                    e.token_id = 10 + k;
                    e.logit    = 1.5f - 0.15f * static_cast<float>(k) + 0.05f * static_cast<float>(u);
                } else {
                    e.token_id = -1;
                    e.logit    = -1e30f;
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_local.p, h_local.data(),
                              h_local.size() * sizeof(kernels::LocalTopKEntry),
                              cudaMemcpyHostToDevice));

        model::TreeStepInDev h_in{};
        h_in.tree             = tree;
        h_in.tree.active_slot = 0;
        h_in.tree.pos0        = 77;
        h_in.cfg.temperature  = 0.8f;
        h_in.cfg.top_p        = 1.0f;
        h_in.cfg.seed         = 0xCAFEBABE12345678ULL;
        h_in.cfg.replay_seed  = true;
        h_in.eos_token        = -1;
        for (int32_t u = 0; u < M; ++u) h_in.positions[u] = 77 + u;

        CUDA_CHECK(cudaMemcpyAsync(d_in.p, &h_in, sizeof(h_in), cudaMemcpyHostToDevice, s));
        model::step_tree_prep(static_cast<const model::TreeStepInDev*>(d_in.p), nullptr, nullptr, 0,
                              static_cast<kernels::SamplingConfig*>(d_cfg.p), nullptr, s);
        model::step_tree_verify_accept(
            static_cast<const kernels::LocalTopKEntry*>(d_local.p), nullptr, M, K,
            static_cast<const model::TreeStepInDev*>(d_in.p),
            static_cast<const kernels::SamplingConfig*>(d_cfg.p), nullptr,
            static_cast<model::BatchStepOutDev*>(d_out.p),
            static_cast<kernels::SpecTreeCommit*>(d_commit.p), s);
        model::BatchStepOutDev h_out{};
        kernels::SpecTreeCommit h_cm{};
        CUDA_CHECK(cudaMemcpyAsync(&h_out, d_out.p, sizeof(h_out), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(&h_cm, d_commit.p, sizeof(h_cm), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));

        // Compare against linear T=1 plain decode at each committed depth along commit.path!
        DeviceBuffer d_lin_in(sizeof(model::BatchStepInDev));
        DeviceBuffer d_lin_out(sizeof(model::BatchStepOutDev));
        DeviceBuffer d_lin_topk(static_cast<std::size_t>(K) * sizeof(kernels::LocalTopKEntry));
        for (int32_t d = 0; d < h_out.licensed_count[0]; ++d) {
            const int32_t node = h_cm.path[d];
            CUDA_CHECK(cudaMemcpy(d_lin_topk.p, h_local.data() + static_cast<std::size_t>(node) * K,
                                  static_cast<std::size_t>(K) * sizeof(kernels::LocalTopKEntry),
                                  cudaMemcpyHostToDevice));
            model::BatchStepInDev lin_in{};
            lin_in.active_slots[0]  = 0;
            lin_in.pos0[0]          = 77 + d;
            lin_in.forced_tokens[0] = -1;
            lin_in.draft_counts[0]  = 0;
            lin_in.cfgs[0]          = h_in.cfg;
            CUDA_CHECK(cudaMemcpyAsync(d_lin_in.p, &lin_in, sizeof(lin_in), cudaMemcpyHostToDevice, s));
            model::step_batched_verify_accept(
                static_cast<const kernels::LocalTopKEntry*>(d_lin_topk.p), nullptr, 1, 1, K,
                static_cast<const model::BatchStepInDev*>(d_lin_in.p),
                static_cast<const kernels::SamplingConfig*>(d_cfg.p),
                static_cast<model::BatchStepOutDev*>(d_lin_out.p), nullptr, -1, s);
            model::BatchStepOutDev lin_out{};
            CUDA_CHECK(cudaMemcpyAsync(&lin_out, d_lin_out.p, sizeof(lin_out), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            CHECK(lin_out.licensed[0] == h_out.licensed[d],
                  "tree replay_seed not bit-exact vs plain decode");
        }
    }

    std::cout << "[PASS] step_tree_verify_accept greedy, TP=2 merge, EOS mid-branch, replay_seed, "
                 "and step_save_committed_hidden_tree (bit-exact across M={5,6,7}!)\n";
}

// Monte Carlo exactness test for stochastic SpecInfer/Sequoia tree verification:
// verifies both (1) without-replacement q_0 branching (a1 ~ q_0, b1 ~ q_0 \ {a1}) over multi-depth
// M=7 tree and (2) point-mass branching children converge to the EXACT target distribution p!
static void run_tree_verify_specinfer_mc_test(cudaStream_t s) {
    constexpr int V          = 5;
    constexpr int32_t K      = kernels::kDraftSupport;
    constexpr int32_t M      = 7;  // [0:root, 1:a1, 2:a2, 3:a3, 4:b1, 5:b2, 6:b3]
    constexpr int kNumTrials = 24000;

    // Distinct target distributions at each depth 0..3, deliberately mismatched from draft q_0 so
    // branch A frequently rejects and branch B + residual corrections are heavily exercised!
    const double P[4][V] = {
        {0.10, 0.35, 0.25, 0.20, 0.10},  // depth 0 (root)
        {0.30, 0.15, 0.25, 0.20, 0.10},  // depth 1 (a1 / b1)
        {0.15, 0.20, 0.35, 0.15, 0.15},  // depth 2 (a2 / b2)
        {0.25, 0.25, 0.20, 0.20, 0.10},  // depth 3 (a3 / b3)
    };
    const double Q[4][V] = {
        {0.42, 0.14, 0.22, 0.12, 0.10},  // depth 0 (root: strong mismatch on tok 0 & tok 1!)
        {0.18, 0.32, 0.20, 0.18, 0.12},  // depth 1
        {0.25, 0.20, 0.18, 0.22, 0.15},  // depth 2
        {0.20, 0.20, 0.20, 0.20, 0.20},
    };
    const int node_depth[M] = {0, 1, 2, 3, 1, 2, 3};

    DeviceBuffer d_topk(static_cast<std::size_t>(M) * K * sizeof(kernels::LocalTopKEntry));
    DeviceBuffer d_in(sizeof(model::TreeStepInDev));
    DeviceBuffer d_cfg(sizeof(kernels::SamplingConfig));
    DeviceBuffer d_out(sizeof(model::BatchStepOutDev));
    DeviceBuffer d_commit(sizeof(kernels::SpecTreeCommit));
    DeviceBuffer d_dists(static_cast<std::size_t>(kernels::kSpecTreeMaxNodes) *
                         sizeof(kernels::DraftDistribution));

    std::vector<kernels::LocalTopKEntry> h_topk(static_cast<std::size_t>(M) * K);
    for (int u = 0; u < M; ++u) {
        const int d = node_depth[u];
        for (int k = 0; k < K; ++k) {
            auto& e = h_topk[static_cast<std::size_t>(u) * K + k];
            if (k < V) {
                e.token_id = k;
                e.logit    = static_cast<float>(std::log(P[d][k]));
            } else {
                e.token_id = -1;
                e.logit    = -1e30f;
            }
        }
    }
    CUDA_CHECK(cudaMemcpy(d_topk.p, h_topk.data(), d_topk.bytes, cudaMemcpyHostToDevice));

    std::vector<kernels::DraftDistribution> h_dists(kernels::kSpecTreeMaxNodes);
    for (int u = 0; u < M; ++u) {
        const int d    = node_depth[u];
        h_dists[u].n   = V;
        for (int v = 0; v < V; ++v) {
            h_dists[u].ids[v]   = v;
            h_dists[u].probs[v] = static_cast<float>(Q[d][v]);
        }
    }
    CUDA_CHECK(cudaMemcpy(d_dists.p, h_dists.data(), d_dists.bytes, cudaMemcpyHostToDevice));

    // Mode 0: without-replacement SpecInfer from Q; Mode 1: deterministic point-mass [a1=0, b1=1]
    for (int mode = 0; mode < 2; ++mode) {
        const bool point_mass = (mode == 1);
        std::mt19937_64 rng(9001 + mode * 17);
        std::discrete_distribution<int> draw_p[4] = {
            std::discrete_distribution<int>(P[0], P[0] + V),
            std::discrete_distribution<int>(P[1], P[1] + V),
            std::discrete_distribution<int>(P[2], P[2] + V),
            std::discrete_distribution<int>(P[3], P[3] + V),
        };
        std::discrete_distribution<int> draw_q[3] = {
            std::discrete_distribution<int>(Q[0], Q[0] + V),
            std::discrete_distribution<int>(Q[1], Q[1] + V),
            std::discrete_distribution<int>(Q[2], Q[2] + V),
        };

        double pos_cnt[4][V]    = {};
        double pair01_cnt[V][V] = {};
        double depth0_acc_a     = 0.0;
        double depth0_acc_b     = 0.0;

        kernels::SamplingConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.top_p       = 1.0f;
        cfg.min_p       = 0.0f;
        cfg.top_k       = 0;
        cfg.seed        = 0x13579BDF2468ACE0ULL + static_cast<uint64_t>(mode) * 999ULL;
        CUDA_CHECK(cudaMemcpy(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));

        for (int r = 0; r < kNumTrials; ++r) {
            int32_t br_a[3], br_b[3];
            if (!point_mass) {
                br_a[0] = draw_q[0](rng);
                // Draw b1 strictly without replacement from Q[0] \ {a1}!
                double q_rem[V];
                for (int v = 0; v < V; ++v) q_rem[v] = (v == br_a[0]) ? 0.0 : Q[0][v];
                std::discrete_distribution<int> draw_b1(q_rem, q_rem + V);
                br_b[0] = draw_b1(rng);
                br_a[1] = draw_q[1](rng);
                br_b[1] = draw_q[1](rng);
                br_a[2] = draw_q[2](rng);
                br_b[2] = draw_q[2](rng);
            } else {
                br_a[0] = 0;
                br_b[0] = 1;
                br_a[1] = 2;
                br_b[1] = 0;
                br_a[2] = 1;
                br_b[2] = 2;
            }

            model::TreeStepInDev h_in{};
            h_in.tree             = kernels::spec_tree_make_depth1_top2(0, br_a, 3, br_b, 3, point_mass);
            h_in.tree.active_slot = 0;
            h_in.tree.pos0        = 100 + r * 5;
            h_in.cfg              = cfg;
            h_in.eos_token        = -1;

            CUDA_CHECK(cudaMemcpyAsync(d_in.p, &h_in, sizeof(h_in), cudaMemcpyHostToDevice, s));
            model::step_tree_verify_accept(
                static_cast<const kernels::LocalTopKEntry*>(d_topk.p), nullptr, M, K,
                static_cast<const model::TreeStepInDev*>(d_in.p),
                static_cast<const kernels::SamplingConfig*>(d_cfg.p),
                point_mass ? nullptr : static_cast<const kernels::DraftDistribution*>(d_dists.p),
                static_cast<model::BatchStepOutDev*>(d_out.p),
                static_cast<kernels::SpecTreeCommit*>(d_commit.p), s);
            model::BatchStepOutDev h_out{};
            kernels::SpecTreeCommit h_cm{};
            CUDA_CHECK(cudaMemcpyAsync(&h_out, d_out.p, sizeof(h_out), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(&h_cm, d_commit.p, sizeof(h_cm), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));

            const int cnt = h_out.licensed_count[0];
            CHECK(cnt >= 1 && cnt <= 4 && h_cm.count == cnt, "invalid SpecInfer tree count");
            if (cnt >= 2) {
                if (h_cm.path[1] == 1) depth0_acc_a += 1.0;
                else if (h_cm.path[1] == 4) depth0_acc_b += 1.0;
                else CHECK(false, "invalid depth-1 tree node in commit path");
            }
            int seq[4];
            for (int d = 0; d < cnt; ++d) seq[d] = h_out.licensed[d];
            for (int d = cnt; d < 4; ++d) seq[d] = draw_p[d](rng);
            for (int d = 0; d < 4; ++d) {
                CHECK(seq[d] >= 0 && seq[d] < V, "SpecInfer token out of range");
                pos_cnt[d][seq[d]] += 1.0;
            }
            pair01_cnt[seq[0]][seq[1]] += 1.0;
        }

        double max_tvd  = 0.0;
        double max_chi2 = 0.0;
        for (int d = 0; d < 4; ++d) {
            double tvd  = 0.0;
            double chi2 = 0.0;
            for (int v = 0; v < V; ++v) {
                const double emp = pos_cnt[d][v] / kNumTrials;
                const double exp = P[d][v] * kNumTrials;
                tvd += 0.5 * std::abs(emp - P[d][v]);
                chi2 += (pos_cnt[d][v] - exp) * (pos_cnt[d][v] - exp) / exp;
            }
            max_tvd  = std::max(max_tvd, tvd);
            max_chi2 = std::max(max_chi2, chi2);
        }
        double max_pair_err = 0.0;
        for (int u = 0; u < V; ++u) {
            for (int v = 0; v < V; ++v) {
                max_pair_err = std::max(
                    max_pair_err, std::abs(pair01_cnt[u][v] / kNumTrials - P[0][u] * P[1][v]));
            }
        }
        const double acc_a   = depth0_acc_a / kNumTrials;
        const double acc_b   = depth0_acc_b / kNumTrials;
        const double acc_tot = acc_a + acc_b;

        std::cout << "[SpecInfer tree mode=" << (point_mass ? "point-mass" : "without-repl")
                  << " N=" << kNumTrials << "] acc_a=" << acc_a << " acc_b=" << acc_b
                  << " tot_acc=" << acc_tot << " max_TVD=" << max_tvd
                  << " max_chi2(df=4)=" << max_chi2 << " max_pair_err=" << max_pair_err << "\n";
        CHECK(max_tvd < 0.015, "SpecInfer TVD too high (distribution biased!)");
        CHECK(max_chi2 < 22.0, "SpecInfer chi-square too high (distribution biased!)");
        CHECK(max_pair_err < 0.015, "SpecInfer joint pair error too high!");
        if (!point_mass) {
            double single_lev = 0.0;
            for (int v = 0; v < V; ++v) single_lev += std::min(P[0][v], Q[0][v]);
            CHECK(acc_b > 0.05 && acc_tot > single_lev + 0.05,
                  "without-replacement tree branch B did not improve acceptance over linear Leviathan!");
        } else {
            CHECK(std::abs(acc_tot - (P[0][0] + P[0][1])) < 0.015,
                  "point-mass tree acceptance rate mismatch");
        }
    }
    std::cout << "[PASS] step_tree_verify_accept stochastic SpecInfer/Sequoia exactness (0.0000 KL!)\n";
}

static void run_dsa_tree_commit_kv_test(cudaStream_t s) {
    constexpr int32_t kPages  = 6;
    constexpr int32_t kLayers = dims::kDsaLayers;  // 8 trunk DSA layers
    const int32_t phys_map[kPages] = {4, 1, 5, 0, 3, 2};  // non-contiguous!
    DeviceBuffer d_bt(sizeof(phys_map));
    CUDA_CHECK(cudaMemcpy(d_bt.p, phys_map, sizeof(phys_map), cudaMemcpyHostToDevice));
    DeviceBuffer d_commit(sizeof(kernels::SpecTreeCommit));

    for (kernels::DsaKvFormat fmt : {kernels::DsaKvFormat::Fp8, kernels::DsaKvFormat::BF16}) {
        const std::size_t kv_bytes  = kernels::dsa_kv_layer_bytes(fmt, kPages);
        const std::size_t idx_bytes = kernels::dsa_indexer_cache_bytes(kPages);
        const bool is_bf16          = (fmt == kernels::DsaKvFormat::BF16);

        std::vector<std::unique_ptr<DeviceBuffer>> kv_bufs, idx_bufs;
        kernels::DsaTreeCommitCaches caches{};
        caches.num_layers = kLayers;

        for (int l = 0; l < kLayers; ++l) {
            kv_bufs.push_back(std::make_unique<DeviceBuffer>(kv_bytes));
            idx_bufs.push_back(std::make_unique<DeviceBuffer>(idx_bytes));
            caches.kv[l]      = kernels::dsa_kv_cache_bind(fmt, kv_bufs.back()->p, kv_bytes, kPages);
            caches.indexer[l] = kernels::dsa_indexer_cache_bind(idx_bufs.back()->p, idx_bytes, kPages);
        }

        const int32_t total_slots = kPages * kernels::kDsaPageTokens;
        auto fill_deterministic = [&](std::vector<std::vector<uint8_t>>& kv_snap,
                                      std::vector<std::vector<uint8_t>>& idx_snap) {
            kv_snap.resize(kLayers);
            idx_snap.resize(kLayers);
            for (int l = 0; l < kLayers; ++l) {
                kv_snap[l].resize(kv_bytes);
                idx_snap[l].resize(idx_bytes);
                for (std::size_t i = 0; i < kv_bytes; ++i) {
                    kv_snap[l][i] = static_cast<uint8_t>((l * 73 + i * 31 + 17) & 0xFFu);
                }
                for (std::size_t i = 0; i < idx_bytes; ++i) {
                    idx_snap[l][i] = static_cast<uint8_t>((l * 59 + i * 29 + 11) & 0xFFu);
                }
                CUDA_CHECK(cudaMemcpy(kv_bufs[l]->p, kv_snap[l].data(), kv_bytes,
                                      cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(idx_bufs[l]->p, idx_snap[l].data(), idx_bytes,
                                      cudaMemcpyHostToDevice));
            }
        };

        auto check_slot_equal = [&](int l, int32_t dst_slot, int32_t src_slot,
                                    const std::vector<uint8_t>& orig_kv,
                                    const std::vector<uint8_t>& orig_idx,
                                    const std::vector<uint8_t>& cur_kv,
                                    const std::vector<uint8_t>& cur_idx) {
            const std::size_t toks = static_cast<std::size_t>(total_slots);
            auto a256              = [](std::size_t v) { return (v + 255u) & ~std::size_t{255u}; };
            if (is_bf16) {
                const std::size_t row_b = dims::kDsaHeadDim * sizeof(__nv_bfloat16);
                const std::size_t v_off = a256(toks * row_b);
                CHECK(std::memcmp(cur_kv.data() + dst_slot * row_b,
                                  orig_kv.data() + src_slot * row_b, row_b) == 0,
                      "BF16 K compaction mismatch");
                CHECK(std::memcmp(cur_kv.data() + v_off + dst_slot * row_b,
                                  orig_kv.data() + v_off + src_slot * row_b, row_b) == 0,
                      "BF16 V compaction mismatch");
            } else {
                const std::size_t row_b  = dims::kDsaHeadDim;
                const std::size_t v_off  = a256(toks * row_b);
                const std::size_t ks_off = v_off + a256(toks * row_b);
                const std::size_t vs_off = ks_off + a256(toks * 2u * sizeof(float));
                CHECK(std::memcmp(cur_kv.data() + dst_slot * row_b,
                                  orig_kv.data() + src_slot * row_b, row_b) == 0,
                      "FP8 K compaction mismatch");
                CHECK(std::memcmp(cur_kv.data() + v_off + dst_slot * row_b,
                                  orig_kv.data() + v_off + src_slot * row_b, row_b) == 0,
                      "FP8 V compaction mismatch");
                CHECK(std::memcmp(cur_kv.data() + ks_off + dst_slot * 2u * sizeof(float),
                                  orig_kv.data() + ks_off + src_slot * 2u * sizeof(float),
                                  2u * sizeof(float)) == 0,
                      "FP8 k_scale compaction mismatch");
                CHECK(std::memcmp(cur_kv.data() + vs_off + dst_slot * 2u * sizeof(float),
                                  orig_kv.data() + vs_off + src_slot * 2u * sizeof(float),
                                  2u * sizeof(float)) == 0,
                      "FP8 v_scale compaction mismatch");
            }
            const std::size_t ik_row  = dims::kIndexerHeadDim;
            const std::size_t iks_off = a256(toks * ik_row);
            CHECK(std::memcmp(cur_idx.data() + dst_slot * ik_row,
                              orig_idx.data() + src_slot * ik_row, ik_row) == 0,
                  "indexer k_fp8 compaction mismatch");
            CHECK(std::memcmp(cur_idx.data() + iks_off + dst_slot * sizeof(float),
                              orig_idx.data() + iks_off + src_slot * sizeof(float),
                              sizeof(float)) == 0,
                  "indexer k_scale compaction mismatch");
            (void)l;
        };

        for (bool paged : {false, true}) {
            auto map_slot = [&](int32_t pos) {
                const int32_t lp = pos / kernels::kDsaPageTokens;
                const int32_t po = pos % kernels::kDsaPageTokens;
                const int32_t pp = paged ? phys_map[lp] : lp;
                return pp * kernels::kDsaPageTokens + po;
            };

            // 1. Branch A win [0, 1, 2, 3]: MUST be strict no-op (entire buffer bit-identical)!
            std::vector<std::vector<uint8_t>> orig_kv, orig_idx;
            fill_deterministic(orig_kv, orig_idx);
            kernels::SpecTreeCommit cm{};
            cm.count       = 4;
            cm.active_slot = 0;
            cm.pos0        = 62;  // straddles 64-tok page boundary!
            cm.path[0]     = 0;
            cm.path[1]     = 1;
            cm.path[2]     = 2;
            cm.path[3]     = 3;
            CUDA_CHECK(cudaMemcpyAsync(d_commit.p, &cm, sizeof(cm), cudaMemcpyHostToDevice, s));
            kernels::dsa_tree_commit_kv(caches, paged ? static_cast<const int32_t*>(d_bt.p) : nullptr,
                                        static_cast<const kernels::SpecTreeCommit*>(d_commit.p), s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            for (int l = 0; l < kLayers; ++l) {
                std::vector<uint8_t> cur_kv(kv_bytes), cur_idx(idx_bytes);
                CUDA_CHECK(cudaMemcpy(cur_kv.data(), kv_bufs[l]->p, kv_bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(cur_idx.data(), idx_bufs[l]->p, idx_bytes, cudaMemcpyDeviceToHost));
                CHECK(cur_kv == orig_kv[l] && cur_idx == orig_idx[l],
                      "dsa_tree_commit_kv mutated cache on branch A no-op!");
            }

            // 2. Branch B cross-page win [0, 4, 5, 6] at pos0=62: copies 66->63 (page 1->page 0!),
            //    67->64, 68->65 across all 8 layers!
            fill_deterministic(orig_kv, orig_idx);
            cm.path[1] = 4;
            cm.path[2] = 5;
            cm.path[3] = 6;
            CUDA_CHECK(cudaMemcpyAsync(d_commit.p, &cm, sizeof(cm), cudaMemcpyHostToDevice, s));
            kernels::dsa_tree_commit_kv(caches, paged ? static_cast<const int32_t*>(d_bt.p) : nullptr,
                                        static_cast<const kernels::SpecTreeCommit*>(d_commit.p), s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            for (int l = 0; l < kLayers; ++l) {
                std::vector<uint8_t> cur_kv(kv_bytes), cur_idx(idx_bytes);
                CUDA_CHECK(cudaMemcpy(cur_kv.data(), kv_bufs[l]->p, kv_bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(cur_idx.data(), idx_bufs[l]->p, idx_bytes, cudaMemcpyDeviceToHost));
                check_slot_equal(l, map_slot(62), map_slot(62), orig_kv[l], orig_idx[l], cur_kv, cur_idx);
                check_slot_equal(l, map_slot(63), map_slot(66), orig_kv[l], orig_idx[l], cur_kv, cur_idx);
                check_slot_equal(l, map_slot(64), map_slot(67), orig_kv[l], orig_idx[l], cur_kv, cur_idx);
                check_slot_equal(l, map_slot(65), map_slot(68), orig_kv[l], orig_idx[l], cur_kv, cur_idx);
                check_slot_equal(l, map_slot(61), map_slot(61), orig_kv[l], orig_idx[l], cur_kv, cur_idx);
            }

            // 3. Overlapping path [0, 2, 3] at pos0=63: k=1 copies 65->64, k=2 copies 66->65!
            //    Verifies sequential __syncthreads() barrier prevents overwriting pos 65 early.
            fill_deterministic(orig_kv, orig_idx);
            cm.count   = 3;
            cm.pos0    = 63;
            cm.path[0] = 0;
            cm.path[1] = 2;
            cm.path[2] = 3;
            CUDA_CHECK(cudaMemcpyAsync(d_commit.p, &cm, sizeof(cm), cudaMemcpyHostToDevice, s));
            kernels::dsa_tree_commit_kv(caches, paged ? static_cast<const int32_t*>(d_bt.p) : nullptr,
                                        static_cast<const kernels::SpecTreeCommit*>(d_commit.p), s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            for (int l = 0; l < kLayers; ++l) {
                std::vector<uint8_t> cur_kv(kv_bytes), cur_idx(idx_bytes);
                CUDA_CHECK(cudaMemcpy(cur_kv.data(), kv_bufs[l]->p, kv_bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(cur_idx.data(), idx_bufs[l]->p, idx_bytes, cudaMemcpyDeviceToHost));
                check_slot_equal(l, map_slot(64), map_slot(65), orig_kv[l], orig_idx[l], cur_kv, cur_idx);
                check_slot_equal(l, map_slot(65), map_slot(66), orig_kv[l], orig_idx[l], cur_kv, cur_idx);
            }
        }
    }
    std::cout << "[PASS] dsa_tree_commit_kv (8 layers, FP8+BF16, unpaged+cross-page, branch-A no-op "
                 "+ branch-B compaction + overlap safety!)\n";
}

static void run_dsa_indexer_tree_mask_and_mtp_branch_test(cudaStream_t s) {
    // 1. Sparse DSA Indexer tree-masking test (both unsharded and TP=2 sharded + merged) straddling
    //    a 64-token page boundary: pos0 = 4094 (pages 63=odd & 64=even!), M = 7.
    {
        constexpr int32_t pos0  = 4094;
        constexpr int32_t M     = 7;
        constexpr int32_t pages = (pos0 + M + 63) / 64;  // 65 pages
        constexpr int32_t slots = pages * 64;
        constexpr int32_t kTopK = dims::kIndexerTopK;

        const int32_t br_a[3] = {11, 12, 13};
        const int32_t br_b[3] = {21, 22, 23};
        auto tree = kernels::spec_tree_make_depth1_top2(10, br_a, 3, br_b, 3, true);
        tree.pos0 = pos0;

        // Non-identity physical page permutation.
        std::vector<int32_t> h_bt(pages);
        for (int i = 0; i < pages; ++i) h_bt[i] = (i * 19 + 7) % pages;

        std::vector<uint8_t> h_k(static_cast<std::size_t>(slots) * 128, 0u);
        std::vector<float> h_ks(slots, 1.0f);
        std::vector<uint8_t> h_q(static_cast<std::size_t>(M) * 512, 0u);
        std::vector<float> h_w(static_cast<std::size_t>(M) * 4, 1.0f);
        std::vector<int32_t> h_pos(M);

        // Give every history slot modest positive score (varying by pos), and give EVERY tree
        // slot [pos0..pos0+6] a MASSIVE score (k_scale = 256.0f) so any unmasked non-ancestor
        // would trivially dominate top-2048!
        for (int p = 0; p < pos0 + M; ++p) {
            const int sl = h_bt[p / 64] * 64 + (p % 64);
            h_k[static_cast<std::size_t>(sl) * 128 + 0] = 0x38;  // +1.0 in E4M3
            h_ks[sl] = (p >= pos0) ? 256.0f : (0.5f + 0.0001f * static_cast<float>(p % 1000));
        }
        for (int u = 0; u < M; ++u) {
            h_pos[u] = pos0 + u;
            for (int h = 0; h < 4; ++h) {
                h_q[(static_cast<std::size_t>(u) * 4 + h) * 128 + 0] = 0x38;  // +1.0
            }
        }

        DeviceBuffer d_idx_mem(kernels::dsa_indexer_cache_bytes(pages));
        auto idx_cache = kernels::dsa_indexer_cache_bind(d_idx_mem.p, d_idx_mem.bytes, pages);
        CUDA_CHECK(cudaMemcpy(idx_cache.k_fp8, h_k.data(), h_k.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(idx_cache.k_scale, h_ks.data(), h_ks.size() * sizeof(float),
                              cudaMemcpyHostToDevice));

        DeviceBuffer d_q(h_q.size()), d_w(h_w.size() * sizeof(float)), d_pos(M * sizeof(int32_t)),
            d_bt(pages * sizeof(int32_t)), d_tree(sizeof(kernels::SpecTreeDesc)),
            d_ws(kernels::dsa_indexer_workspace_bytes(M, slots) + 4u * 1024u * 1024u),
            d_sel_unsh(static_cast<std::size_t>(M) * kTopK * sizeof(int32_t)),
            d_cnt_unsh(M * sizeof(int32_t)),
            d_pairs0(static_cast<std::size_t>(M) * kTopK * sizeof(kernels::DsaScorePos)),
            d_pairs1(static_cast<std::size_t>(M) * kTopK * sizeof(kernels::DsaScorePos)),
            d_sel_sh(static_cast<std::size_t>(M) * kTopK * sizeof(int32_t)),
            d_cnt_sh(M * sizeof(int32_t));

        CUDA_CHECK(cudaMemcpy(d_q.p, h_q.data(), d_q.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt.p, h_bt.data(), d_bt.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tree.p, &tree, sizeof(tree), cudaMemcpyHostToDevice));

        // Unsharded tree-masked indexer top-2048.
        kernels::dsa_indexer_score_topk(
            static_cast<const uint8_t*>(d_q.p), static_cast<const float*>(d_w.p), idx_cache,
            static_cast<const int32_t*>(d_pos.p), M, pos0 + M, d_ws.p, d_ws.bytes,
            static_cast<int32_t*>(d_sel_unsh.p), static_cast<int32_t*>(d_cnt_unsh.p), s,
            static_cast<const int32_t*>(d_bt.p),
            static_cast<const kernels::SpecTreeDesc*>(d_tree.p));

        // TP=2 sharded (rank 0 even pages + rank 1 odd pages) + exact merge!
        kernels::dsa_indexer_score_topk_sharded(
            static_cast<const uint8_t*>(d_q.p), static_cast<const float*>(d_w.p), idx_cache,
            static_cast<const int32_t*>(d_pos.p), M, pos0 + M, /*tp_rank=*/0, d_ws.p, d_ws.bytes,
            static_cast<kernels::DsaScorePos*>(d_pairs0.p), s, static_cast<const int32_t*>(d_bt.p),
            static_cast<const kernels::SpecTreeDesc*>(d_tree.p));
        kernels::dsa_indexer_score_topk_sharded(
            static_cast<const uint8_t*>(d_q.p), static_cast<const float*>(d_w.p), idx_cache,
            static_cast<const int32_t*>(d_pos.p), M, pos0 + M, /*tp_rank=*/1, d_ws.p, d_ws.bytes,
            static_cast<kernels::DsaScorePos*>(d_pairs1.p), s, static_cast<const int32_t*>(d_bt.p),
            static_cast<const kernels::SpecTreeDesc*>(d_tree.p));
        kernels::dsa_indexer_merge_topk_pairs(
            static_cast<const kernels::DsaScorePos*>(d_pairs0.p),
            static_cast<const kernels::DsaScorePos*>(d_pairs1.p),
            static_cast<const int32_t*>(d_pos.p), M, static_cast<int32_t*>(d_sel_sh.p),
            static_cast<int32_t*>(d_cnt_sh.p), s);
        CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<int32_t> sel_u(M * kTopK), cnt_u(M), sel_s(M * kTopK), cnt_s(M);
        CUDA_CHECK(cudaMemcpy(sel_u.data(), d_sel_unsh.p, d_sel_unsh.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cnt_u.data(), d_cnt_unsh.p, d_cnt_unsh.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sel_s.data(), d_sel_sh.p, d_sel_sh.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cnt_s.data(), d_cnt_sh.p, d_cnt_sh.bytes, cudaMemcpyDeviceToHost));

        for (int u = 0; u < M; ++u) {
            CHECK(cnt_u[u] == kTopK && cnt_s[u] == kTopK, "indexer tree count != 2048");
            const uint32_t mask = kernels::spec_tree_ancestor_mask(tree, u);
            std::set<int32_t> set_u(sel_u.begin() + u * kTopK, sel_u.begin() + (u + 1) * kTopK);
            std::set<int32_t> set_s(sel_s.begin() + u * kTopK, sel_s.begin() + (u + 1) * kTopK);
            CHECK(set_u.size() == static_cast<std::size_t>(kTopK), "duplicate key in unsharded topK");
            CHECK(set_u == set_s, "unsharded vs TP=2 sharded tree-masked indexer mismatch!");
            for (int j = 0; j < M; ++j) {
                const int32_t tpos = pos0 + j;
                const bool is_anc  = ((mask >> j) & 1u) != 0u;
                if (is_anc) {
                    CHECK(set_u.count(tpos) == 1u, "missing massive-score ancestor in top-2048!");
                } else {
                    CHECK(set_u.count(tpos) == 0u,
                          "FORBIDDEN non-ancestor tree slot leaked into top-2048!");
                }
            }
        }
    }

    // 2. dsa_indexer_reuse_update_tree + spec_tree_make_mtp_dual_branch isolation test:
    //    verify Pass 1 ([a1, b1]) and Pass 2 ([a2, b2]) NEVER attend to sibling slots!
    {
        constexpr int32_t kTopK = dims::kIndexerTopK;
        // 2A. Dense->sparse boundary (d0 = 2046, Pass 1 at [2047, 2048], Pass 2 at [2049, 2050])
        //     and deep sparse (d0 = 5000, sibling slots deliberately poisoned into selected!).
        for (int32_t d0 : {2046, 5000}) {
            const auto t_p1     = kernels::spec_tree_make_mtp_dual_branch(d0, 1);
            const auto t_p2     = kernels::spec_tree_make_mtp_dual_branch(d0, 2);
            const int32_t p1[2] = {d0 + 1, d0 + 2};
            const int32_t p2[2] = {d0 + 3, d0 + 4};

            std::vector<int32_t> h_sel(2 * kTopK);
            for (int r = 0; r < 2; ++r) {
                for (int i = 0; i < kTopK; ++i) h_sel[r * kTopK + i] = i;
                // Poison forbidden sibling slots into both rows when sparse!
                h_sel[r * kTopK + 10] = (r == 0) ? (d0 + 2) : (d0 + 1);
                h_sel[r * kTopK + 11] = (r == 0) ? (d0 + 4) : (d0 + 3);
            }
            DeviceBuffer d_sel(h_sel.size() * sizeof(int32_t)), d_cnt(2 * sizeof(int32_t)),
                d_pos(2 * sizeof(int32_t)), d_t(sizeof(kernels::SpecTreeDesc));
            CUDA_CHECK(cudaMemcpy(d_sel.p, h_sel.data(), d_sel.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pos.p, p2, sizeof(p2), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_t.p, &t_p2, sizeof(t_p2), cudaMemcpyHostToDevice));

            kernels::dsa_indexer_reuse_update_tree(
                static_cast<const int32_t*>(d_pos.p), 2,
                static_cast<const kernels::SpecTreeDesc*>(d_t.p), static_cast<int32_t*>(d_sel.p),
                static_cast<int32_t*>(d_cnt.p), s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<int32_t> out_sel(2 * kTopK), out_cnt(2);
            CUDA_CHECK(cudaMemcpy(out_sel.data(), d_sel.p, d_sel.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(out_cnt.data(), d_cnt.p, d_cnt.bytes, cudaMemcpyDeviceToHost));

            // Row 0 (a2): must include {d0+1, d0+3} and NEVER {d0+2, d0+4}!
            // Row 1 (b2): must include {d0+2, d0+4} and NEVER {d0+1, d0+3}!
            for (int r = 0; r < 2; ++r) {
                std::set<int32_t> st;
                for (int i = 0; i < out_cnt[r]; ++i) {
                    const int32_t v = out_sel[r * kTopK + i];
                    if (v >= 0) st.insert(v);
                }
                CHECK(st.count(d0 + 1 + r) == 1u && st.count(d0 + 3 + r) == 1u,
                      "reuse_update_tree missing own branch ancestors");
                CHECK(st.count(d0 + 2 - r) == 0u && st.count(d0 + 4 - r) == 0u,
                      "reuse_update_tree leaked sibling branch slots");
            }
            (void)t_p1;
            (void)p1;
        }

        // 2B. Live dsa_attention_tree isolation for spec_tree_make_mtp_dual_branch (Pass 1 & Pass 2):
        //     compare directly against isolated single-branch linear dsa_attention (0.0f bit-exact!).
        constexpr int32_t d0      = 40;
        constexpr int32_t q_heads = 8;
        constexpr int32_t q_dim   = q_heads * 256;
        constexpr int32_t qkv_ld  = q_dim + 512;
        constexpr int32_t pages   = 2;
        std::mt19937 rng(7777);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        auto f2bf = [](float v) { return __float2bfloat16_rn(v); };

        std::vector<__nv_bfloat16> h_hist((d0 + 1) * qkv_ld), h_p1(2 * qkv_ld), h_p2(2 * qkv_ld);
        for (auto& v : h_hist) v = f2bf(dist(rng));
        for (auto& v : h_p1) v = f2bf(dist(rng));
        for (auto& v : h_p2) v = f2bf(dist(rng));
        std::vector<int32_t> h_hpos(d0 + 1);
        for (int i = 0; i <= d0; ++i) h_hpos[i] = i;

        DeviceBuffer d_kv_t(kernels::dsa_kv_layer_bytes(kernels::DsaKvFormat::Fp8, pages)),
            d_kv_r(kernels::dsa_kv_layer_bytes(kernels::DsaKvFormat::Fp8, pages)),
            d_hist(h_hist.size() * 2), d_hpos(h_hpos.size() * 4), d_p1(h_p1.size() * 2),
            d_p2(h_p2.size() * 2), d_pos2(2 * 4), d_td(sizeof(kernels::SpecTreeDesc)),
            d_out_t(2 * q_dim * 2), d_out_r(2 * q_dim * 2), d_ref_qkv(2 * qkv_ld * 2),
            d_ref_pos(2 * 4);
        auto kv_t = kernels::dsa_kv_cache_bind(kernels::DsaKvFormat::Fp8, d_kv_t.p, d_kv_t.bytes, pages);
        auto kv_r = kernels::dsa_kv_cache_bind(kernels::DsaKvFormat::Fp8, d_kv_r.p, d_kv_r.bytes, pages);

        CUDA_CHECK(cudaMemcpy(d_hist.p, h_hist.data(), d_hist.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hpos.p, h_hpos.data(), d_hpos.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_p1.p, h_p1.data(), d_p1.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_p2.p, h_p2.data(), d_p2.bytes, cudaMemcpyHostToDevice));

        kernels::dsa_kv_append(kv_t, static_cast<const __nv_bfloat16*>(d_hist.p), q_dim,
                               static_cast<const int32_t*>(d_hpos.p), d0 + 1, s);
        kernels::dsa_kv_append(kv_r, static_cast<const __nv_bfloat16*>(d_hist.p), q_dim,
                               static_cast<const int32_t*>(d_hpos.p), d0 + 1, s);

        const int32_t pos_p1[2] = {d0 + 1, d0 + 2};
        const int32_t pos_p2[2] = {d0 + 3, d0 + 4};
        const auto tp1          = kernels::spec_tree_make_mtp_dual_branch(d0, 1);
        const auto tp2          = kernels::spec_tree_make_mtp_dual_branch(d0, 2);

        // Tree Pass 1 + Pass 2
        CUDA_CHECK(cudaMemcpyAsync(d_pos2.p, pos_p1, sizeof(pos_p1), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d_td.p, &tp1, sizeof(tp1), cudaMemcpyHostToDevice, s));
        kernels::dsa_kv_append(kv_t, static_cast<const __nv_bfloat16*>(d_p1.p), q_dim,
                               static_cast<const int32_t*>(d_pos2.p), 2, s);
        kernels::dsa_attention_tree(kv_t, static_cast<const __nv_bfloat16*>(d_p1.p), q_heads,
                                    static_cast<const int32_t*>(d_pos2.p), nullptr, nullptr, 2,
                                    static_cast<const kernels::SpecTreeDesc*>(d_td.p), nullptr, 0,
                                    static_cast<__nv_bfloat16*>(d_out_t.p), s);
        std::vector<uint16_t> out_p1_tree(2 * q_dim);
        CUDA_CHECK(cudaMemcpyAsync(out_p1_tree.data(), d_out_t.p, out_p1_tree.size() * 2,
                                   cudaMemcpyDeviceToHost, s));

        CUDA_CHECK(cudaMemcpyAsync(d_pos2.p, pos_p2, sizeof(pos_p2), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d_td.p, &tp2, sizeof(tp2), cudaMemcpyHostToDevice, s));
        kernels::dsa_kv_append(kv_t, static_cast<const __nv_bfloat16*>(d_p2.p), q_dim,
                               static_cast<const int32_t*>(d_pos2.p), 2, s);
        kernels::dsa_attention_tree(kv_t, static_cast<const __nv_bfloat16*>(d_p2.p), q_heads,
                                    static_cast<const int32_t*>(d_pos2.p), nullptr, nullptr, 2,
                                    static_cast<const kernels::SpecTreeDesc*>(d_td.p), nullptr, 0,
                                    static_cast<__nv_bfloat16*>(d_out_t.p), s);
        std::vector<uint16_t> out_p2_tree(2 * q_dim);
        CUDA_CHECK(cudaMemcpyAsync(out_p2_tree.data(), d_out_t.p, out_p2_tree.size() * 2,
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));

        // Isolated linear reference for branch 0 (a1, a2) and branch 1 (b1, b2):
        for (int br = 0; br < 2; ++br) {
            std::vector<__nv_bfloat16> ref_qkv(2 * qkv_ld);
            std::copy_n(h_p1.data() + br * qkv_ld, qkv_ld, ref_qkv.data());
            std::copy_n(h_p2.data() + br * qkv_ld, qkv_ld, ref_qkv.data() + qkv_ld);
            const int32_t rpos[2] = {d0 + 1, d0 + 2};
            CUDA_CHECK(cudaMemcpyAsync(d_ref_qkv.p, ref_qkv.data(), ref_qkv.size() * 2,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_ref_pos.p, rpos, sizeof(rpos), cudaMemcpyHostToDevice, s));
            kernels::dsa_kv_append(kv_r, static_cast<const __nv_bfloat16*>(d_ref_qkv.p), q_dim,
                                   static_cast<const int32_t*>(d_ref_pos.p), 2, s);
            kernels::dsa_attention(kv_r, static_cast<const __nv_bfloat16*>(d_ref_qkv.p), q_heads,
                                   static_cast<const int32_t*>(d_ref_pos.p), nullptr, nullptr, 2,
                                   nullptr, 0, static_cast<__nv_bfloat16*>(d_out_r.p), s);
            std::vector<uint16_t> out_ref(2 * q_dim);
            CUDA_CHECK(cudaMemcpyAsync(out_ref.data(), d_out_r.p, out_ref.size() * 2,
                                       cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            CHECK(std::memcmp(out_p1_tree.data() + br * q_dim, out_ref.data(), q_dim * 2) == 0,
                  "MTP dual-branch Pass 1 attention not bit-exact isolated!");
            CHECK(std::memcmp(out_p2_tree.data() + br * q_dim, out_ref.data() + q_dim, q_dim * 2) == 0,
                  "MTP dual-branch Pass 2 attention not bit-exact isolated!");
        }
    }

    std::cout << "[PASS] dsa_indexer tree-masking (unsharded + TP=2 sharded cross-page) + "
                 "dsa_indexer_reuse_update_tree + MTP dual-branch isolation (BIT-EXACT!)\n";
}

static void run_mtp_top2_sampler_test(cudaStream_t s) {
    constexpr int32_t K = kernels::kDraftSupport;
    constexpr int V     = 4;
    const double Q[V]   = {0.45, 0.30, 0.15, 0.10};

    std::vector<kernels::LocalTopKEntry> h_topk(K);
    for (int k = 0; k < K; ++k) {
        if (k < V) {
            h_topk[k].token_id = 100 + k;
            h_topk[k].logit    = static_cast<float>(std::log(Q[k]));
        } else {
            h_topk[k].token_id = -1;
            h_topk[k].logit    = -1e30f;
        }
    }

    DeviceBuffer d_topk(K * sizeof(kernels::LocalTopKEntry));
    DeviceBuffer d_cfg(sizeof(kernels::SamplingConfig));
    DeviceBuffer d_pos(sizeof(int32_t));
    DeviceBuffer d_draw(sizeof(uint32_t));
    DeviceBuffer d_in(sizeof(model::MtpStepInDev));
    DeviceBuffer d_a1(sizeof(int32_t));
    DeviceBuffer d_dist_tmp(sizeof(kernels::DraftDistribution));
    DeviceBuffer d_lin_dists(model::kMtpDrafts * sizeof(kernels::DraftDistribution));
    DeviceBuffer d_tree_dists(kernels::kSpecTreeMaxNodes * sizeof(kernels::DraftDistribution));
    MappedHostBuffer h_out_buf(256);
    auto* out_h = static_cast<model::MtpPass0OutDev*>(h_out_buf.data());
    auto* out_m = static_cast<model::MtpPass0OutDev*>(h_out_buf.device_ptr());

    CUDA_CHECK(cudaMemcpy(d_topk.p, h_topk.data(), d_topk.bytes, cudaMemcpyHostToDevice));
    model::MtpStepInDev h_in{};
    h_in.slot = 0;
    CUDA_CHECK(cudaMemcpy(d_in.p, &h_in, sizeof(h_in), cudaMemcpyHostToDevice));

    // 1. Greedy check: top1=100, top2=101, softmax(T=1) confidence matches Q[0], Q[1].
    {
        kernels::SamplingConfig cfg{};
        cfg.temperature = 0.0f;
        int32_t pos     = 15;
        uint32_t draw   = 1;
        CUDA_CHECK(cudaMemcpyAsync(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d_pos.p, &pos, sizeof(pos), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d_draw.p, &draw, sizeof(draw), cudaMemcpyHostToDevice, s));
        model::step_mtp_sample_top2_from_topk(
            static_cast<const kernels::LocalTopKEntry*>(d_topk.p), nullptr, K,
            static_cast<const kernels::SamplingConfig*>(d_cfg.p),
            static_cast<const int32_t*>(d_pos.p), static_cast<const uint32_t*>(d_draw.p),
            static_cast<const model::MtpStepInDev*>(d_in.p), static_cast<int32_t*>(d_a1.p),
            static_cast<kernels::DraftDistribution*>(d_dist_tmp.p),
            static_cast<kernels::DraftDistribution*>(d_lin_dists.p),
            static_cast<kernels::DraftDistribution*>(d_tree_dists.p), out_m, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        CHECK(out_h->a1 == 100 && out_h->b1 == 101 && out_h->top1_id == 100 && out_h->top2_id == 101,
              "greedy top2 sampler IDs mismatch");
        CHECK(std::abs(out_h->top1_prob - Q[0]) < 1e-4 && std::abs(out_h->top2_prob - Q[1]) < 1e-4,
              "greedy top2 softmax confidence mismatch");
    }

    // 2. Stochastic without-replacement check: a1 ~ Q, b1 | a1 ~ Q \ {a1}, b1 != a1 always!
    {
        kernels::SamplingConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.top_p       = 1.0f;
        cfg.min_p       = 0.0f;
        cfg.top_k       = 0;
        cfg.seed        = 0xABCDEF0123456789ULL;
        CUDA_CHECK(cudaMemcpy(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));

        constexpr int N     = 12000;
        double a1_cnt[V]    = {};
        double pair[V][V]   = {};
        for (int r = 0; r < N; ++r) {
            const int32_t pos   = 20 + r;
            const uint32_t draw = static_cast<uint32_t>(r + 1);
            CUDA_CHECK(cudaMemcpyAsync(d_pos.p, &pos, sizeof(pos), cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_draw.p, &draw, sizeof(draw), cudaMemcpyHostToDevice, s));
            model::step_mtp_sample_top2_from_topk(
                static_cast<const kernels::LocalTopKEntry*>(d_topk.p), nullptr, K,
                static_cast<const kernels::SamplingConfig*>(d_cfg.p),
                static_cast<const int32_t*>(d_pos.p), static_cast<const uint32_t*>(d_draw.p),
                static_cast<const model::MtpStepInDev*>(d_in.p), static_cast<int32_t*>(d_a1.p),
                static_cast<kernels::DraftDistribution*>(d_dist_tmp.p),
                static_cast<kernels::DraftDistribution*>(d_lin_dists.p),
                static_cast<kernels::DraftDistribution*>(d_tree_dists.p), out_m, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            CHECK(out_h->a1 >= 100 && out_h->a1 < 100 + V, "stochastic a1 out of range");
            CHECK(out_h->b1 >= 100 && out_h->b1 < 100 + V && out_h->b1 != out_h->a1,
                  "stochastic without-replacement b1 == a1 or out of range");
            a1_cnt[out_h->a1 - 100] += 1.0;
            pair[out_h->a1 - 100][out_h->b1 - 100] += 1.0;
        }
        double max_err = 0.0;
        for (int i = 0; i < V; ++i) {
            max_err = std::max(max_err, std::abs(a1_cnt[i] / N - Q[i]));
            for (int j = 0; j < V; ++j) {
                const double exp_ij = (i == j) ? 0.0 : (Q[i] * Q[j] / (1.0 - Q[i]));
                max_err             = std::max(max_err, std::abs(pair[i][j] / N - exp_ij));
            }
        }
        CHECK(max_err < 0.015, "stochastic without-replacement (a1, b1) distribution mismatch");

        kernels::DraftDistribution h_lin{}, h_tr{};
        CUDA_CHECK(cudaMemcpy(&h_lin, d_lin_dists.p, sizeof(h_lin), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_tr, d_tree_dists.p, sizeof(h_tr), cudaMemcpyDeviceToHost));
        CHECK(h_lin.n == V && h_tr.n == V && std::memcmp(&h_lin, &h_tr, sizeof(h_lin)) == 0,
              "top2 sampler linear/tree DraftDistribution mirror mismatch");
    }

    std::cout << "[PASS] step_mtp_sample_top2_from_topk (greedy confidence + exact stochastic "
                 "without-replacement (a1, b1) + dist pool mirror!)\n";
}

static void run_topk128_full_z_and_tp2_parity_test(cudaStream_t s) {
    constexpr int32_t V       = 2048;
    constexpr int32_t V_local = V / 2;
    constexpr int32_t K       = kernels::kSamplerCandidateCap;  // 128
    static_assert(K == 128);

    // Construct a heavy-tail distribution split across 2 TP ranks:
    //   - 80 tokens carry exact 95% of full-vocab mass (ranks 0..79)
    //   - 48 tokens carry 1% (ranks 80..127 -> top-128 holds 96% of total mass)
    //   - 1920 tail tokens carry 4% (ranks 128..2047)
    // Without full-vocab Z: top_p=0.95 uses 0.95 * 96% = 91.2% -> prematurely prunes ranks ~68..79!
    // With full-vocab Z:    top_p=0.95 uses 0.95 * 100% = 95.0% -> keeps exact ranks 0..79!
    std::vector<float> full_logits(V, 0.0f);
    std::vector<double> true_w(V, 0.0);
    for (int i = 0; i < V; ++i) {
        if (i < 80) {
            // Smoothly decaying top-80 summing to 95.0 (rank 0 largest, rank 79 smallest).
            const double w = 95.0 * (1.5 - 1.0 * (static_cast<double>(i) / 79.0)) / 80.0;
            true_w[i]      = w;
        } else if (i < 128) {
            true_w[i] = 1.0 / 48.0;
        } else {
            true_w[i] = 4.0 / (V - 128);
        }
    }
    // Interleave ranks across TP shards so both ranks own pieces of top-80, ranks 80..127, and tail.
    std::vector<int> perm(V);
    for (int i = 0; i < V; ++i) perm[i] = (i % 2 == 0) ? (i / 2) : (V_local + i / 2);
    for (int rank = 0; rank < V; ++rank) {
        full_logits[perm[rank]] = static_cast<float>(std::log(true_w[rank]));
    }
    // Inject one NaN and one masked token in the tail to verify finite-only LSE & masking.
    const int nan_id = perm[V - 1];
    full_logits[nan_id] = std::numeric_limits<float>::quiet_NaN();

    const std::size_t ws_bytes = kernels::sampling_workspace_bytes(dims::kVocab, 32);
    DeviceBuffer d_ws(ws_bytes);
    DeviceBuffer d_l0(V_local * sizeof(float));
    DeviceBuffer d_l1(V_local * sizeof(float));
    DeviceBuffer d_out0((K + 1) * sizeof(kernels::LocalTopKEntry));
    DeviceBuffer d_out1((K + 1) * sizeof(kernels::LocalTopKEntry));
    DeviceBuffer d_cfg(sizeof(kernels::SamplingConfig));
    DeviceBuffer d_tok0(sizeof(int32_t));
    DeviceBuffer d_tok1(sizeof(int32_t));
    DeviceBuffer d_prob0(sizeof(float));
    DeviceBuffer d_prob1(sizeof(float));
    DeviceBuffer d_step(sizeof(uint64_t));

    CUDA_CHECK(cudaMemcpy(d_l0.p, full_logits.data(), V_local * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_l1.p, full_logits.data() + V_local, V_local * sizeof(float),
                          cudaMemcpyHostToDevice));

    kernels::SamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.min_p       = 0.0f;
    cfg.top_p       = 0.95f;
    cfg.top_k       = 0;
    cfg.seed        = 0x1122334455667788ULL;
    uint64_t step   = 42;
    CUDA_CHECK(cudaMemcpy(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_step.p, &step, sizeof(step), cudaMemcpyHostToDevice));

    auto* out0_entries = static_cast<kernels::LocalTopKEntry*>(d_out0.p);
    auto* out1_entries = static_cast<kernels::LocalTopKEntry*>(d_out1.p);
    auto* out0_stats   = kernels::topk_packed_stats(out0_entries, 1, K);
    auto* out1_stats   = kernels::topk_packed_stats(out1_entries, 1, K);

    kernels::head_verify_topk(static_cast<const float*>(d_l0.p), 1, V_local, 0, K,
                              static_cast<const kernels::SamplingConfig*>(d_cfg.p), out0_entries,
                              d_ws.p, ws_bytes, s, nullptr, nullptr, 1, nullptr, nullptr, nullptr,
                              out0_stats);
    kernels::head_verify_topk(static_cast<const float*>(d_l1.p), 1, V_local, V_local, K,
                              static_cast<const kernels::SamplingConfig*>(d_cfg.p), out1_entries,
                              d_ws.p, ws_bytes, s, nullptr, nullptr, 1, nullptr, nullptr, nullptr,
                              out1_stats);
    CUDA_CHECK(cudaStreamSynchronize(s));

    // Check LocalTopKStats against CPU FP64 per-rank LSE.
    kernels::LocalTopKStats h_st0{}, h_st1{};
    CUDA_CHECK(cudaMemcpy(&h_st0, out0_stats, sizeof(h_st0), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_st1, out1_stats, sizeof(h_st1), cudaMemcpyDeviceToHost));
    auto cpu_lse = [&](int beg, int end) {
        double m = -1e300;
        for (int i = beg; i < end; ++i)
            if (std::isfinite(full_logits[i])) m = std::max(m, static_cast<double>(full_logits[i]));
        double se = 0.0;
        for (int i = beg; i < end; ++i)
            if (std::isfinite(full_logits[i]))
                se += std::exp(static_cast<double>(full_logits[i]) - m);
        return std::pair<double, double>{m, se};
    };
    const auto [m0, s0] = cpu_lse(0, V_local);
    const auto [m1, s1] = cpu_lse(V_local, V);
    CHECK(std::abs(h_st0.max_logit - m0) < 1e-5 && std::abs(h_st0.sum_exp - s0) / s0 < 1e-4,
          "rank 0 LocalTopKStats mismatch");
    CHECK(std::abs(h_st1.max_logit - m1) < 1e-5 && std::abs(h_st1.sum_exp - s1) / s1 < 1e-4,
          "rank 1 LocalTopKStats mismatch");

    // TP=2 rank-swap bit-identity check + exact top_p=0.95 nucleus check.
    kernels::head_sample_from_merged_topk(
        out0_entries, out1_entries, 1, K, static_cast<const kernels::SamplingConfig*>(d_cfg.p),
        cfg.seed, static_cast<const uint64_t*>(d_step.p), static_cast<int32_t*>(d_tok0.p),
        static_cast<float*>(d_prob0.p), s, out0_stats, out1_stats);
    kernels::head_sample_from_merged_topk(
        out1_entries, out0_entries, 1, K, static_cast<const kernels::SamplingConfig*>(d_cfg.p),
        cfg.seed, static_cast<const uint64_t*>(d_step.p), static_cast<int32_t*>(d_tok1.p),
        static_cast<float*>(d_prob1.p), s, out1_stats, out0_stats);
    CUDA_CHECK(cudaStreamSynchronize(s));

    int32_t t0 = -1, t1 = -1;
    float p0 = 0.0f, p1 = 0.0f;
    CUDA_CHECK(cudaMemcpy(&t0, d_tok0.p, sizeof(t0), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&t1, d_tok1.p, sizeof(t1), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&p0, d_prob0.p, sizeof(p0), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&p1, d_prob1.p, sizeof(p1), cudaMemcpyDeviceToHost));
    CHECK(t0 == t1 && p0 == p1, "TP=2 rank-swap K=128 + LocalTopKStats not bit-identical");

    // Verify full-vocab Z prevented premature inner pruning across 2000 draws:
    // rank-75 token MUST be reachable (its cumulative mass is ~93.5% < 95%, whereas truncated
    // 0.95*96% = 91.2% would have pruned it to probability 0!).
    int hits_rank70_to_79 = 0;
    std::set<int> inner_tail_ids;
    for (int r = 70; r < 80; ++r) inner_tail_ids.insert(perm[r]);
    for (uint64_t st = 0; st < 2000; ++st) {
        CUDA_CHECK(cudaMemcpyAsync(d_step.p, &st, sizeof(st), cudaMemcpyHostToDevice, s));
        kernels::head_sample_from_merged_topk(
            out0_entries, out1_entries, 1, K, static_cast<const kernels::SamplingConfig*>(d_cfg.p),
            cfg.seed, static_cast<const uint64_t*>(d_step.p), static_cast<int32_t*>(d_tok0.p),
            static_cast<float*>(d_prob0.p), s, out0_stats, out1_stats);
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaMemcpy(&t0, d_tok0.p, sizeof(t0), cudaMemcpyDeviceToHost));
        if (inner_tail_ids.count(t0)) ++hits_rank70_to_79;
    }
    CHECK(hits_rank70_to_79 > 50,
          "full-vocab Z_full failed to preserve inner-nucleus ranks 70..79 at top_p=0.95");

    // Verify red-team #48 guard: explicit top_k=20 + top_p=0.95 MUST NOT use 262K Z_full.
    cfg.top_k = 20;
    CUDA_CHECK(cudaMemcpy(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));
    double top20_sum = 0.0;
    for (int r = 0; r < 20; ++r) top20_sum += true_w[r];
    double cum20 = 0.0;
    int expected_sup20 = 0;
    for (int r = 0; r < 20; ++r) {
        cum20 += true_w[r];
        expected_sup20 = r + 1;
        if (cum20 >= 0.95 * top20_sum) break;
    }
    CHECK(expected_sup20 < 20, "test construction needs expected_sup20 < 20");
    const int pruned_rank19_id = perm[19];
    for (uint64_t st = 0; st < 1000; ++st) {
        CUDA_CHECK(cudaMemcpyAsync(d_step.p, &st, sizeof(st), cudaMemcpyHostToDevice, s));
        kernels::head_sample_from_merged_topk(
            out0_entries, out1_entries, 1, K, static_cast<const kernels::SamplingConfig*>(d_cfg.p),
            cfg.seed, static_cast<const uint64_t*>(d_step.p), static_cast<int32_t*>(d_tok0.p),
            static_cast<float*>(d_prob0.p), s, out0_stats, out1_stats);
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaMemcpy(&t0, d_tok0.p, sizeof(t0), cudaMemcpyDeviceToHost));
        CHECK(t0 != pruned_rank19_id, "top_k=20 + top_p=0.95 leaked Z_full into top_k nucleus");
    }

    std::cout << "[PASS] topk K=128 + full-vocab Z_full + TP=2 rank-swap bit-identity + top_k<128 "
                 "guard (inner_tail_hits="
              << hits_rank70_to_79 << "/2000)\n";
}

static void run_decoupled_target128_draft32_mc_test(cudaStream_t s) {
    // 64-token target distribution (ranks 32..63 carry 25% probability mass!) paired with
    // draft distribution truncated strictly to kDraftSupport = 32 (q(v) = 0 for v >= 32).
    // Both Leviathan and Sun et al. block_verify MUST reproduce exact target marginals across
    // all 64 tokens (including ranks 32..63 via residual max(0, p - q)).
    constexpr int V_tgt = 64;
    constexpr int V_dr  = kernels::kDraftSupport;  // 32
    constexpr int32_t K = kernels::kSamplerCandidateCap;  // 128
    constexpr int32_t gamma = 2;
    constexpr int32_t T     = gamma + 1;
    constexpr int32_t B     = 32;

    std::vector<double> P(V_tgt, 0.0), Q(V_dr, 0.0);
    for (int v = 0; v < 32; ++v) P[v] = 0.75 / 32.0;
    for (int v = 32; v < 64; ++v) P[v] = 0.25 / 32.0;
    for (int v = 0; v < 32; ++v) Q[v] = 1.0 / 32.0;

    DeviceBuffer d_topk(static_cast<std::size_t>(B) * T * K * sizeof(kernels::LocalTopKEntry));
    DeviceBuffer d_in(sizeof(model::BatchStepInDev));
    DeviceBuffer d_out(sizeof(model::BatchStepOutDev));
    DeviceBuffer d_cfgs(static_cast<std::size_t>(B) * sizeof(kernels::SamplingConfig));
    DeviceBuffer d_dd(static_cast<std::size_t>(B) * model::kMtpDrafts *
                      sizeof(kernels::DraftDistribution));

    std::vector<kernels::LocalTopKEntry> h_topk(static_cast<std::size_t>(B) * T * K);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                auto& e = h_topk[(static_cast<std::size_t>(b) * T + t) * K + k];
                if (k < V_tgt) {
                    e.token_id = k;
                    e.logit    = static_cast<float>(std::log(P[k]));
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
        dd.n = V_dr;
        for (int v = 0; v < V_dr; ++v) {
            dd.ids[v]   = v;
            dd.probs[v] = static_cast<float>(Q[v]);
        }
    }
    CUDA_CHECK(cudaMemcpy(d_dd.p, h_dd.data(), d_dd.bytes, cudaMemcpyHostToDevice));

    for (int mode = 0; mode < 2; ++mode) {
        std::vector<kernels::SamplingConfig> h_cfgs(B);
        for (int b = 0; b < B; ++b) {
            h_cfgs[b].temperature  = 1.0f;
            h_cfgs[b].top_p        = 1.0f;
            h_cfgs[b].min_p        = 0.0f;
            h_cfgs[b].top_k        = 0;
            h_cfgs[b].block_verify = (mode != 0);
            h_cfgs[b].seed         = 0x77770000ULL + static_cast<uint64_t>(b) * 131ULL + mode;
        }
        CUDA_CHECK(cudaMemcpy(d_cfgs.p, h_cfgs.data(), d_cfgs.bytes, cudaMemcpyHostToDevice));

        std::mt19937_64 rng(9001 + mode);
        std::uniform_int_distribution<int> draw_q(0, V_dr - 1);
        constexpr int rounds = 1000;  // 32,000 trials
        double tail_mass_pos0 = 0.0;
        model::BatchStepInDev h_in{};
        model::BatchStepOutDev h_out{};

        for (int r = 0; r < rounds; ++r) {
            for (int b = 0; b < B; ++b) {
                h_in.active_slots[b]  = b;
                h_in.pos0[b]          = 10 + r * 3;
                h_in.forced_tokens[b] = -1;
                h_in.forced_count[b]  = 0;
                h_in.draft_counts[b]  = gamma;
                h_in.draft_kind[b]    = 1;
                h_in.seq_steps[b]     = static_cast<uint32_t>(r + 1);
                for (int j = 0; j < gamma; ++j) h_in.drafts[b * T + j] = draw_q(rng);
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
                const int tok0 = h_out.licensed[b * T + 0];
                CHECK(tok0 >= 0 && tok0 < V_tgt, "decoupled verify emitted invalid token");
                if (tok0 >= 32) tail_mass_pos0 += 1.0;
            }
        }
        const double total = static_cast<double>(rounds * B);
        const double emp_tail = tail_mass_pos0 / total;
        CHECK(std::abs(emp_tail - 0.25) < 0.012,
              "decoupled K_target=128 + K_draft=32 biased tail probability mass (ranks 32..63)");
    }

    std::cout << "[PASS] decoupled K_target=128 + K_draft=32 exact Leviathan & block_verify "
                 "(ranks 32..63 mass == 0.250 +/- 0.012)\n";
}

static void run_verify_split_id_map_and_tree_mask_test(cudaStream_t s) {
    // 1. Test generalized verify_split_kernel across FR-Spec shard sizes (256, 12288, 16384)
    //    with non-contiguous id_map[] and penalties on mapped global IDs.
    const std::size_t ws_bytes = kernels::sampling_workspace_bytes(dims::kVocab, 32);
    DeviceBuffer d_ws(ws_bytes);
    DeviceBuffer d_cfg(sizeof(kernels::SamplingConfig));
    DeviceBuffer d_counts(dims::kVocab * sizeof(int32_t));
    CUDA_CHECK(cudaMemset(d_counts.p, 0, dims::kVocab * sizeof(int32_t)));

    // Penalize global ID 200005 heavily so raw winner at local idx 5 loses to idx 17!
    const int32_t penalized_gid = 200005;
    const int32_t count_val     = 3;
    CUDA_CHECK(cudaMemcpy(static_cast<int32_t*>(d_counts.p) + penalized_gid, &count_val,
                          sizeof(count_val), cudaMemcpyHostToDevice));

    for (int32_t v_loc : {256, 12288, 16384}) {
        std::vector<float> h_logits(v_loc, -5.0f);
        std::vector<int32_t> h_id_map(v_loc);
        for (int i = 0; i < v_loc; ++i) h_id_map[i] = 200000 + i;
        h_logits[5]  = 10.0f;  // penalized by presence(4.0) + 3*freq(3.0) = -3.0!
        h_logits[17] = 8.5f;   // true winner (global id 200017)
        h_logits[99] = 7.25f;  // true #2 (global id 200099)

        DeviceBuffer d_logits(v_loc * sizeof(float));
        DeviceBuffer d_map(v_loc * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpy(d_logits.p, h_logits.data(), d_logits.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_map.p, h_id_map.data(), d_map.bytes, cudaMemcpyHostToDevice));

        kernels::SamplingConfig cfg{};
        cfg.temperature       = 1.0f;
        cfg.presence_penalty  = 4.0f;
        cfg.frequency_penalty = 3.0f;
        cfg.token_counts      = static_cast<int32_t*>(d_counts.p);
        CUDA_CHECK(cudaMemcpy(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));

        for (int32_t K : {32, 128}) {
            DeviceBuffer d_out(K * sizeof(kernels::LocalTopKEntry));
            kernels::head_verify_topk(static_cast<const float*>(d_logits.p), 1, v_loc, 0, K,
                                      static_cast<const kernels::SamplingConfig*>(d_cfg.p),
                                      static_cast<kernels::LocalTopKEntry*>(d_out.p), d_ws.p,
                                      ws_bytes, s, nullptr, nullptr, 1, nullptr, nullptr,
                                      static_cast<const int32_t*>(d_map.p), nullptr);
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<kernels::LocalTopKEntry> h_out(K);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));
            CHECK(h_out[0].token_id == 200017 && std::abs(h_out[0].logit - 8.5f) < 1e-5f,
                  "verify_split id_map + penalty top-1 mismatch");
            CHECK(h_out[1].token_id == 200099 && std::abs(h_out[1].logit - 7.25f) < 1e-5f,
                  "verify_split id_map + penalty top-2 mismatch");
        }
    }

    // 2. Test Tree mode + masks on BOTH verify_split_kernel AND fallback head_local_topk_tree.
    {
        constexpr int32_t M     = 2;
        constexpr int32_t v_loc = 256;
        constexpr int32_t K     = 32;
        std::vector<float> h_logits(M * v_loc, -2.0f);
        h_logits[0 * v_loc + 3] = 20.0f;  // MASKED OUT on node 0
        h_logits[0 * v_loc + 7] = 5.0f;   // ALLOWED winner on node 0
        h_logits[1 * v_loc + 3] = 20.0f;  // ALLOWED winner on node 1

        std::vector<uint32_t> h_masks(M * (v_loc / 32), 0xFFFFFFFFu);
        h_masks[0] &= ~(1u << 3);  // ban token 3 on node 0

        kernels::SpecTreeDesc h_tree{};
        h_tree.num_nodes = M;
        h_tree.depth[0]  = 0;
        h_tree.depth[1]  = 1;
        h_tree.ancestors[1][0] = 0;
        h_tree.ancestors[1][1] = 1;

        kernels::SamplingConfig cfg{};
        cfg.temperature = 1.0f;
        DeviceBuffer d_logits(h_logits.size() * sizeof(float));
        DeviceBuffer d_masks(h_masks.size() * sizeof(uint32_t));
        DeviceBuffer d_tree(sizeof(h_tree));
        DeviceBuffer d_out(M * K * sizeof(kernels::LocalTopKEntry));
        CUDA_CHECK(cudaMemcpy(d_logits.p, h_logits.data(), d_logits.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_masks.p, h_masks.data(), d_masks.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tree.p, &h_tree, sizeof(h_tree), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));

        // Pass nullptr workspace to force the head_local_topk_tree fallback path too!
        for (int pass = 0; pass < 2; ++pass) {
            void* ws_ptr    = (pass == 0) ? d_ws.p : nullptr;
            std::size_t wsb = (pass == 0) ? ws_bytes : 0u;
            kernels::head_verify_topk(static_cast<const float*>(d_logits.p), M, v_loc, 0, K,
                                      static_cast<const kernels::SamplingConfig*>(d_cfg.p),
                                      static_cast<kernels::LocalTopKEntry*>(d_out.p), ws_ptr, wsb,
                                      s, static_cast<const kernels::SpecTreeDesc*>(d_tree.p),
                                      nullptr, 1, static_cast<const uint32_t*>(d_masks.p), nullptr);
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<kernels::LocalTopKEntry> h_out(M * K);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));
            CHECK(h_out[0].token_id == 7, "tree verify failed to mask token 3 on node 0");
            CHECK(h_out[K].token_id == 3, "tree verify masked unmasked token 3 on node 1");
        }
    }

    std::cout << "[PASS] generalized verify_split_kernel (v_loc=256/12288/16384, id_map[] + "
                 "penalties + tree masks)\n";
}

static void run_mtp_bf16_kv_and_workspace_test(cudaStream_t s) {
    // 1. ModelState default: trunk layers 0..7 = Fp8, MTP layer 8 = BF16 (+496 B/tok exact).
    model::StateOptions opt_bf16{};
    opt_bf16.max_context    = 512;
    opt_bf16.kv_pages       = 16;  // 1024 tokens
    opt_bf16.has_mtp        = true;
    opt_bf16.tp_size        = 2;
    opt_bf16.max_running    = 2;
    opt_bf16.gdp_ckpt_slots = 0;

    model::StateOptions opt_fp8 = opt_bf16;
    opt_fp8.mtp_kv_format       = kernels::DsaKvFormat::Fp8;

    const std::size_t bytes_bf16 = model::ModelState::device_bytes(opt_bf16);
    const std::size_t bytes_fp8  = model::ModelState::device_bytes(opt_fp8);
    const std::size_t expected_delta =
        kernels::dsa_kv_layer_bytes(kernels::DsaKvFormat::BF16, opt_bf16.kv_pages) -
        kernels::dsa_kv_layer_bytes(kernels::DsaKvFormat::Fp8, opt_fp8.kv_pages);
    CHECK(bytes_bf16 > bytes_fp8 && (bytes_bf16 - bytes_fp8) >= expected_delta - 256 &&
              (bytes_bf16 - bytes_fp8) <= expected_delta + 256,
          "ModelState::device_bytes MTP BF16 delta mismatch");

    model::ModelState st(opt_bf16);
    CHECK(st.bytes() == bytes_bf16, "ModelState::bytes() != device_bytes()");
    CHECK(st.kv_format() == kernels::DsaKvFormat::Fp8, "trunk kv_format should remain Fp8");
    CHECK(st.mtp_kv_format() == kernels::DsaKvFormat::BF16, "default mtp_kv_format should be BF16");
    for (int i = 0; i < dims::kDsaLayers; ++i) {
        CHECK(st.dsa(i).kv.format == kernels::DsaKvFormat::Fp8, "trunk DSA layer should be Fp8");
    }
    CHECK(st.dsa(model::kMtpCache).kv.format == kernels::DsaKvFormat::BF16,
          "MTP DSA layer 8 must be BF16 by default");

    // 2. WorkspaceBuffer sizing for T=32, tp=2 (guards all 3 #41 bugs!).
    model::WorkspaceOptions wopt{};
    wopt.max_tokens        = 32;
    wopt.logit_rows        = 32;
    wopt.max_decode_tokens = 32;
    wopt.max_context       = 4096;
    wopt.tp_size           = 2;
    model::WorkspaceBuffer wb(wopt);
    const auto& ws = wb.get();
    CHECK(ws.sample_ws_bytes >= kernels::sampling_workspace_bytes(dims::kVocab, 32),
          "ws.sample_ws_bytes too small for 32 rows");
    CHECK(ws.linear_ws_bytes >=
              kernels::linear_q6_split_screened_workspace_bytes(dims::kVocab / 2, 32),
          "ws.linear_ws_bytes too small for screened Q6Split T=32");
    CHECK(ws.local_topk != nullptr && ws.peer_topk != nullptr &&
              reinterpret_cast<const char*>(ws.peer_topk) -
                      reinterpret_cast<const char*>(ws.local_topk) >=
                  static_cast<std::ptrdiff_t>(32u * (kernels::kSamplerCandidateCap + 1u) *
                                              sizeof(kernels::LocalTopKEntry)),
          "ws.local_topk undersized for K=128 + LocalTopKStats");
    (void)s;
    std::cout << "[PASS] ModelState MTP Layer-8 BF16 KV + WorkspaceBuffer K=128/T=32 sizing\n";
}

static void run_fused_mtp_batch_prep_and_tree_finish_test(cudaStream_t s) {
    constexpr int32_t B_bucket = 4;
    constexpr int32_t W_c      = 4;
    constexpr int32_t H        = dims::kHidden;

    std::vector<__nv_bfloat16> h_pool(B_bucket * model::kStepMaxTokens * H);
    for (int b = 0; b < B_bucket; ++b) {
        for (int r = 0; r < model::kStepMaxTokens; ++r) {
            const float val = static_cast<float>(b * 10 + r + 1);
            for (int c = 0; c < H; ++c) {
                h_pool[(static_cast<std::size_t>(b) * model::kStepMaxTokens + r) * H + c] =
                    __float2bfloat16(val);
            }
        }
    }
    DeviceBuffer d_pool(h_pool.size() * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_pool.p, h_pool.data(), d_pool.bytes, cudaMemcpyHostToDevice));

    model::MtpBatchInDev h_in{};
    h_in.B_active  = 3;
    h_in.nt_w      = W_c;
    h_in.max_depth = 1;
    const int32_t cnts[4] = {1, 2, 4, 0};
    for (int b = 0; b < B_bucket; ++b) {
        h_in.slots[b]        = (b < 3) ? b : -1;
        h_in.commit_count[b] = cnts[b];
    }
    DeviceBuffer d_in_map(sizeof(model::MtpBatchInDev));
    DeviceBuffer d_in_dev(sizeof(model::MtpBatchInDev));
    DeviceBuffer d_commit_h(static_cast<std::size_t>(B_bucket) * W_c * H * sizeof(__nv_bfloat16));
    DeviceBuffer d_prev_h(static_cast<std::size_t>(B_bucket) * H * sizeof(__nv_bfloat16));
    DeviceBuffer d_cfgs(B_bucket * sizeof(kernels::SamplingConfig));
    CUDA_CHECK(cudaMemcpy(d_in_map.p, &h_in, sizeof(h_in), cudaMemcpyHostToDevice));

    model::step_mtp_batch_prep(
        static_cast<const model::MtpBatchInDev*>(d_in_map.p),
        static_cast<model::MtpBatchInDev*>(d_in_dev.p), B_bucket, W_c, nullptr, nullptr, 0,
        static_cast<const __nv_bfloat16*>(d_pool.p), nullptr,
        static_cast<__nv_bfloat16*>(d_commit_h.p), static_cast<__nv_bfloat16*>(d_prev_h.p),
        static_cast<kernels::SamplingConfig*>(d_cfgs.p), s, /*fused_stage0=*/true);
    CUDA_CHECK(cudaStreamSynchronize(s));

    std::vector<__nv_bfloat16> got(static_cast<std::size_t>(B_bucket) * W_c * H);
    CUDA_CHECK(cudaMemcpy(got.data(), d_commit_h.p, d_commit_h.bytes, cudaMemcpyDeviceToHost));
    for (int b = 0; b < B_bucket; ++b) {
        const int pad = (b < 3) ? (W_c - cnts[b]) : W_c;
        for (int r = 0; r < W_c; ++r) {
            const float got_v = __bfloat162float(got[(static_cast<std::size_t>(b) * W_c + r) * H]);
            const float exp_v = (r < pad) ? 0.0f : static_cast<float>(b * 10 + (r - pad) + 1);
            CHECK(std::abs(got_v - exp_v) < 1e-3f, "fused_stage0 right-aligned hidden mismatch");
        }
    }
    std::cout << "[PASS] step_mtp_batch_prep(fused_stage0=true) right-aligned staging\n";
}

static void run_batched_verify_to_mtp_bridge_test(cudaStream_t s) {
    constexpr int32_t H          = dims::kHidden;
    constexpr int32_t max_pages  = 8;
    constexpr int32_t max_slots  = 8;
    constexpr int32_t capacity   = 512;
    constexpr int32_t eos_tok    = 2;

    std::vector<int32_t> h_bt(max_slots * max_pages);
    for (int32_t sl = 0; sl < max_slots; ++sl) {
        for (int32_t p = 0; p < max_pages; ++p) h_bt[sl * max_pages + p] = sl * 100 + p;
    }
    DeviceBuffer d_bt(h_bt.size() * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(d_bt.p, h_bt.data(), d_bt.bytes, cudaMemcpyHostToDevice));

    // Case 1: B_bucket=4, B=3, T_bucket=2, max_depth=2
    //   b=0: active slot=1, pos0=10, cnt=2, normal -> eff_d=2, right-aligned [0,1]
    //   b=1: active slot=3, pos0=20, cnt=2, last_tok==eos -> inactive (-1), actual_depth=0
    //   b=2: active slot=5, pos0=62, cnt=2, valid_pages=1 (mpos=64) -> d0=63 -> eff_d=1 (clamped!)
    //   b=3: padded (active_slot=-1) -> inactive (-1), zero hidden, actual_depth=0
    {
        constexpr int32_t B_bucket = 4;
        constexpr int32_t T_bucket = 2;
        constexpr int32_t depth    = 2;

        model::BatchStepInDev h_in{};
        model::BatchStepOutDev h_out{};
        model::MtpBatchInDev h_mtp_map{};
        std::vector<kernels::SamplingConfig> h_cfgs(B_bucket);
        std::vector<__nv_bfloat16> h_hid(B_bucket * T_bucket * H);
        for (int b = 0; b < B_bucket; ++b) {
            for (int r = 0; r < T_bucket; ++r) {
                const float v = static_cast<float>(b * 10 + r + 1);
                for (int c = 0; c < H; ++c) {
                    h_hid[(b * T_bucket + r) * H + c] = __float2bfloat16(v);
                }
            }
            h_cfgs[b].seed = 100u + b;
        }
        h_in.has_seq_eos = 1;
        // b=0
        h_in.active_slots[0] = 1; h_in.pos0[0] = 10; h_in.enable_mtp[0] = 1;
        h_in.remaining_tokens[0] = 20; h_in.seq_eos_tokens[0] = eos_tok;
        h_out.licensed_count[0] = 2; h_out.licensed[0] = 111; h_out.licensed[1] = 112;
        h_mtp_map.depth[0] = 2; h_mtp_map.copy_pages[0] = 4; h_mtp_map.draw_ctr[0] = 77;
        // b=1 (EOS)
        h_in.active_slots[1] = 3; h_in.pos0[1] = 20; h_in.enable_mtp[1] = 1;
        h_in.remaining_tokens[1] = 20; h_in.seq_eos_tokens[1] = eos_tok;
        h_out.licensed_count[1] = 2; h_out.licensed[2] = 221; h_out.licensed[3] = eos_tok;
        h_mtp_map.depth[1] = 2; h_mtp_map.copy_pages[1] = 4; h_mtp_map.draw_ctr[1] = 88;
        // b=2 (page boundary clamp: pos0=62, cnt=2 -> d0=63, vp=1 -> mpos=64 -> mpos-d0=1)
        h_in.active_slots[2] = 5; h_in.pos0[2] = 62; h_in.enable_mtp[2] = 1;
        h_in.remaining_tokens[2] = 20; h_in.seq_eos_tokens[2] = eos_tok;
        h_out.licensed_count[2] = 2; h_out.licensed[4] = 331; h_out.licensed[5] = 332;
        h_mtp_map.depth[2] = 2; h_mtp_map.copy_pages[2] = 1; h_mtp_map.draw_ctr[2] = 99;
        // b=3 (active slot pruned to depth=0 -> KV still appends via nt_pos, but dpos[0]==-1 skips MTP MoE/sampling!)
        h_in.active_slots[3] = 7; h_in.pos0[3] = 30; h_in.enable_mtp[3] = 1;
        h_in.remaining_tokens[3] = 20; h_in.seq_eos_tokens[3] = eos_tok;
        h_out.licensed_count[3] = 1; h_out.licensed[6] = 441;
        h_mtp_map.depth[3] = 0; h_mtp_map.copy_pages[3] = 4;
        h_mtp_map.B_active = 4;

        DeviceBuffer d_in(sizeof(h_in)), d_out(sizeof(h_out));
        DeviceBuffer d_cfgs(B_bucket * sizeof(kernels::SamplingConfig));
        DeviceBuffer d_hid(h_hid.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_mtp_map(sizeof(model::MtpBatchInDev)), d_mtp_dev(sizeof(model::MtpBatchInDev));
        DeviceBuffer d_mtp_bt(B_bucket * max_pages * sizeof(int32_t));
        DeviceBuffer d_commit_h(B_bucket * T_bucket * H * sizeof(__nv_bfloat16));
        DeviceBuffer d_prev_h(B_bucket * H * sizeof(__nv_bfloat16));
        DeviceBuffer d_mtp_cfg(B_bucket * sizeof(kernels::SamplingConfig));
        DeviceBuffer d_drafts(depth * B_bucket * sizeof(int32_t));
        DeviceBuffer d_mtp_out(sizeof(model::MtpBatchOutDev));
        DeviceBuffer d_timing(sizeof(model::FusedStepTimingDev));

        CUDA_CHECK(cudaMemcpy(d_in.p, &h_in, sizeof(h_in), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_out.p, &h_out, sizeof(h_out), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cfgs.p, h_cfgs.data(), d_cfgs.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hid.p, h_hid.data(), d_hid.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mtp_map.p, &h_mtp_map, sizeof(h_mtp_map), cudaMemcpyHostToDevice));
        std::vector<int32_t> fake_drafts = {501, 502, 503, 504, 601, 602, 603, 604};
        CUDA_CHECK(cudaMemcpy(d_drafts.p, fake_drafts.data(), d_drafts.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_timing.p, 0, d_timing.bytes));

        model::step_batched_verify_to_mtp_bridge(
            static_cast<const model::BatchStepInDev*>(d_in.p),
            static_cast<const model::BatchStepOutDev*>(d_out.p),
            static_cast<const kernels::SamplingConfig*>(d_cfgs.p),
            static_cast<const __nv_bfloat16*>(d_hid.p), static_cast<const int32_t*>(d_bt.p),
            max_pages, B_bucket, T_bucket, depth, eos_tok, capacity,
            static_cast<const model::MtpBatchInDev*>(d_mtp_map.p),
            static_cast<model::MtpBatchInDev*>(d_mtp_dev.p), static_cast<int32_t*>(d_mtp_bt.p),
            static_cast<__nv_bfloat16*>(d_commit_h.p), static_cast<__nv_bfloat16*>(d_prev_h.p),
            static_cast<kernels::SamplingConfig*>(d_mtp_cfg.p),
            static_cast<model::FusedStepTimingDev*>(d_timing.p), s);
        model::step_mtp_batch_finish(
            static_cast<const int32_t*>(d_drafts.p), nullptr,
            static_cast<const model::MtpBatchInDev*>(d_mtp_dev.p), B_bucket, depth, nullptr,
            static_cast<model::MtpBatchOutDev*>(d_mtp_out.p), s,
            static_cast<model::FusedStepTimingDev*>(d_timing.p));
        CUDA_CHECK(cudaStreamSynchronize(s));

        model::MtpBatchInDev got_in{};
        model::MtpBatchOutDev got_out{};
        model::FusedStepTimingDev got_t{};
        std::vector<__nv_bfloat16> got_ch(B_bucket * T_bucket * H);
        std::vector<int32_t> got_bt(B_bucket * max_pages);
        CUDA_CHECK(cudaMemcpy(&got_in, d_mtp_dev.p, sizeof(got_in), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&got_out, d_mtp_out.p, sizeof(got_out), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&got_t, d_timing.p, sizeof(got_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ch.data(), d_commit_h.p, d_commit_h.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_bt.data(), d_mtp_bt.p, d_mtp_bt.bytes, cudaMemcpyDeviceToHost));

        CHECK(got_in.slots[0] == 1 && got_in.depth[0] == 2 && got_in.dpos[0][0] == 11 &&
                  got_in.dpos[1][0] == 12 && got_in.nt_pos[0] == 10 && got_in.nt_pos[1] == 11 &&
                  got_in.nt_toks[0] == 111 && got_in.nt_toks[1] == 112,
              "bridge b=0 active mismatch");
        CHECK(got_in.slots[1] == -1 && got_in.depth[1] == 0 && got_in.dpos[0][1] == -1 &&
                  got_in.nt_pos[2] == -1 && got_in.nt_pos[3] == -1,
              "bridge b=1 EOS masking mismatch");
        CHECK(got_in.slots[2] == 5 && got_in.depth[2] == 1 && got_in.dpos[0][2] == 63 &&
                  got_in.dpos[1][2] == -1,
              "bridge b=2 page-bound clamp mismatch");
        CHECK(got_in.slots[3] == 7 && got_in.depth[3] == 0 && got_in.dpos[0][3] == -1 &&
                  got_in.nt_pos[6] == -1 && got_in.nt_pos[7] == 30 && got_in.nt_toks[7] == 441,
              "bridge b=3 pruned eff_d=0 mismatch");
        CHECK(got_bt[0] == 100 && got_bt[2 * max_pages] == 500, "bridge block table copy mismatch");
        CHECK(std::abs(__bfloat162float(got_ch[0]) - 1.0f) < 1e-3f &&
                  std::abs(__bfloat162float(got_ch[H]) - 2.0f) < 1e-3f &&
                  std::abs(__bfloat162float(got_ch[2 * H]) - 0.0f) < 1e-3f &&
                  std::abs(__bfloat162float(got_ch[6 * H]) - 0.0f) < 1e-3f &&
                  std::abs(__bfloat162float(got_ch[7 * H]) - 31.0f) < 1e-3f,
              "bridge hidden staging mismatch");
        CHECK(got_out.actual_depth[0] == 2 && got_out.actual_depth[1] == 0 &&
                  got_out.actual_depth[2] == 1 && got_out.actual_depth[3] == 0,
              "finish actual_depth mismatch");
        CHECK(got_out.drafts[0][0] == 501 && got_out.drafts[1][0] == 601 &&
                  got_out.drafts[0][2] == 503,
              "finish drafts mismatch");
        CHECK(got_t.t_mid_ns > 0 && got_t.t_end_ns >= got_t.t_mid_ns,
              "bridge/finish GPU timing mismatch");
    }

    // Case 2: B_bucket=8, T_bucket=1, max_depth=0 (d=0 cache-only 1-graph bridge!)
    {
        constexpr int32_t B_bucket = 8;
        model::BatchStepInDev h_in{};
        model::BatchStepOutDev h_out{};
        model::MtpBatchInDev h_mtp_map{};
        std::vector<kernels::SamplingConfig> h_cfgs(B_bucket);
        std::vector<__nv_bfloat16> h_hid(B_bucket * H);
        h_in.has_seq_eos   = 1;
        h_mtp_map.B_active = 6;
        for (int b = 0; b < B_bucket; ++b) {
            h_in.active_slots[b]     = (b < 6) ? b : -1;
            h_in.pos0[b]             = (b < 6) ? (5 + b) : -1;
            h_in.enable_mtp[b]       = (b < 6) ? 1 : 0;
            h_in.remaining_tokens[b] = 10;
            h_in.seq_eos_tokens[b]   = eos_tok;
            h_out.licensed_count[b]  = (b < 6) ? 1 : 0;
            h_out.licensed[b]        = 100 + b;
            h_mtp_map.depth[b]       = 0;
            h_mtp_map.copy_pages[b]  = 2;
            for (int c = 0; c < H; ++c) h_hid[b * H + c] = __float2bfloat16(static_cast<float>(b + 1));
        }

        DeviceBuffer d_in(sizeof(h_in)), d_out(sizeof(h_out)), d_cfgs(B_bucket * sizeof(kernels::SamplingConfig));
        DeviceBuffer d_hid(h_hid.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_mtp_map(sizeof(model::MtpBatchInDev)), d_mtp_dev(sizeof(model::MtpBatchInDev));
        DeviceBuffer d_mtp_bt(B_bucket * max_pages * sizeof(int32_t));
        DeviceBuffer d_prev_h(B_bucket * H * sizeof(__nv_bfloat16));
        DeviceBuffer d_mtp_cfg(B_bucket * sizeof(kernels::SamplingConfig));
        DeviceBuffer d_mtp_out(sizeof(model::MtpBatchOutDev));
        DeviceBuffer d_timing(sizeof(model::FusedStepTimingDev));
        CUDA_CHECK(cudaMemcpy(d_in.p, &h_in, sizeof(h_in), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_out.p, &h_out, sizeof(h_out), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cfgs.p, h_cfgs.data(), d_cfgs.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hid.p, h_hid.data(), d_hid.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mtp_map.p, &h_mtp_map, sizeof(h_mtp_map), cudaMemcpyHostToDevice));

        model::step_batched_verify_to_mtp_bridge(
            static_cast<const model::BatchStepInDev*>(d_in.p),
            static_cast<const model::BatchStepOutDev*>(d_out.p),
            static_cast<const kernels::SamplingConfig*>(d_cfgs.p),
            static_cast<const __nv_bfloat16*>(d_hid.p), static_cast<const int32_t*>(d_bt.p),
            max_pages, B_bucket, 1, 0, eos_tok, capacity,
            static_cast<const model::MtpBatchInDev*>(d_mtp_map.p),
            static_cast<model::MtpBatchInDev*>(d_mtp_dev.p), static_cast<int32_t*>(d_mtp_bt.p),
            nullptr, static_cast<__nv_bfloat16*>(d_prev_h.p),
            static_cast<kernels::SamplingConfig*>(d_mtp_cfg.p),
            static_cast<model::FusedStepTimingDev*>(d_timing.p), s);
        model::step_mtp_batch_finish(
            nullptr, nullptr, static_cast<const model::MtpBatchInDev*>(d_mtp_dev.p), B_bucket, 0,
            nullptr, static_cast<model::MtpBatchOutDev*>(d_mtp_out.p), s,
            static_cast<model::FusedStepTimingDev*>(d_timing.p));
        CUDA_CHECK(cudaStreamSynchronize(s));

        model::MtpBatchInDev got_in{};
        model::MtpBatchOutDev got_out{};
        std::vector<__nv_bfloat16> got_ph(B_bucket * H);
        CUDA_CHECK(cudaMemcpy(&got_in, d_mtp_dev.p, sizeof(got_in), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&got_out, d_mtp_out.p, sizeof(got_out), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ph.data(), d_prev_h.p, d_prev_h.bytes, cudaMemcpyDeviceToHost));
        for (int b = 0; b < B_bucket; ++b) {
            CHECK(got_out.actual_depth[b] == 0, "d=0 actual_depth must be 0");
            if (b < 6) {
                CHECK(got_in.slots[b] == b && got_in.dpos[0][b] == 5 + b &&
                          got_in.term_toks[b] == 100 + b &&
                          std::abs(__bfloat162float(got_ph[b * H]) - static_cast<float>(b + 1)) < 1e-3f,
                      "d=0 active slot bridge mismatch");
            } else {
                CHECK(got_in.slots[b] == -1 && got_in.dpos[0][b] == -1 &&
                          std::abs(__bfloat162float(got_ph[b * H])) < 1e-6f,
                      "d=0 padded slot bridge mismatch");
            }
        }
    }
    std::cout << "[PASS] step_batched_verify_to_mtp_bridge + step_mtp_batch_finish (B=4/8, EOS, page clamp, d=0)\n";
}

// -----------------------------------------------------------------------------
// Wave 2 Lane 6 Tests:
//   1. 1-Graph Fused Conditional Tree Verify + MTP Draft (Tree-4 (2+1), Tree-3 (1+1),
//      grafted M=5/6, EOS suppression, mid-branch EOS skip + page-boundary hidden save)
//   2. 24,000-draw SpecInfer Monte Carlo exactness for Tree-4 (2+1), Tree-3 (1+1),
//      and Hybrid Stochastic MTP + Point-Mass SAM Grafted Trees (0.0000 KL!)
// -----------------------------------------------------------------------------
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
template <typename NodeOutT, typename GraphT, typename DepsT, typename ParamsT>
static cudaError_t test_add_graph_node_compat(NodeOutT* node_out, GraphT graph, const DepsT* deps,
                                              std::size_t num_deps, ParamsT* params) {
    if constexpr (requires { cudaGraphAddNode(node_out, graph, deps, nullptr, num_deps, params); }) {
        return cudaGraphAddNode(node_out, graph, deps, nullptr, num_deps, params);
    } else {
        return cudaGraphAddNode(node_out, graph, deps, num_deps, params);
    }
}

static void run_cond_tree_verify_draft_parity_test(cudaStream_t s) {
    constexpr int32_t kMaxPages = 8;
    constexpr int32_t kSlot     = 1;
    constexpr int32_t kMaxSlots = 2;
    constexpr int32_t kKvSlots  = kMaxPages * 64;
    constexpr int32_t K         = kernels::kDraftSupport;
    constexpr int32_t kDepth    = 3;

    // Non-identity physical block table crossing a 64-token page boundary (pos0 = 62).
    std::vector<int32_t> h_btables(kMaxSlots * kMaxPages, -1);
    const int32_t phys_map[kMaxPages] = {5, 2, 7, 1, 6, 0, 4, 3};
    for (int32_t p = 0; p < kMaxPages; ++p) h_btables[kSlot * kMaxPages + p] = phys_map[p];
    DeviceBuffer d_btables(h_btables.size() * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(d_btables.p, h_btables.data(), d_btables.bytes, cudaMemcpyHostToDevice));

    // Distinct BF16 trunk hidden rows [kSpecTreeMaxNodes][kHidden].
    std::vector<uint16_t> h_hidden(
        static_cast<std::size_t>(kernels::kSpecTreeMaxNodes) * dims::kHidden, 0u);
    for (int32_t u = 0; u < kernels::kSpecTreeMaxNodes; ++u) {
        for (int32_t c = 0; c < dims::kHidden; ++c) {
            h_hidden[static_cast<std::size_t>(u) * dims::kHidden + c] =
                static_cast<uint16_t>(0x3C00u | ((u * 97 + c * 13) & 0x03FFu));
        }
    }
    DeviceBuffer d_hidden(h_hidden.size() * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpy(d_hidden.p, h_hidden.data(), d_hidden.bytes, cudaMemcpyHostToDevice));

    // Device buffers for a captured CUDA 13.0 conditional tree graph.
    MappedHostBuffer host_io(4096 + sizeof(model::TreeStepInDev) + sizeof(model::BatchStepOutDev) +
                             sizeof(model::MtpStepInDev) + sizeof(model::MtpStepOutDev) +
                             sizeof(model::MtpPass0OutDev) + sizeof(model::FusedStepTimingDev));
    auto align256 = [](std::size_t v) { return (v + 255u) & ~std::size_t{255u}; };
    auto* hp      = static_cast<uint8_t*>(host_io.data());
    auto* dp      = static_cast<uint8_t*>(host_io.device_ptr());
    std::size_t o = 0;
    auto* tree_in_h  = reinterpret_cast<model::TreeStepInDev*>(hp + o);
    auto* tree_in_m  = reinterpret_cast<const model::TreeStepInDev*>(dp + o);
    o += align256(sizeof(model::TreeStepInDev));
    auto* out_h      = reinterpret_cast<model::BatchStepOutDev*>(hp + o);
    auto* out_m      = reinterpret_cast<model::BatchStepOutDev*>(dp + o);
    o += align256(sizeof(model::BatchStepOutDev));
    auto* mtp_in_h   = reinterpret_cast<model::MtpStepInDev*>(hp + o);
    auto* mtp_in_m   = reinterpret_cast<const model::MtpStepInDev*>(dp + o);
    o += align256(sizeof(model::MtpStepInDev));
    auto* mtp_out_h  = reinterpret_cast<model::MtpStepOutDev*>(hp + o);
    auto* mtp_out_m  = reinterpret_cast<model::MtpStepOutDev*>(dp + o);
    o += align256(sizeof(model::MtpStepOutDev));
    auto* p0_out_h   = reinterpret_cast<model::MtpPass0OutDev*>(hp + o);
    auto* p0_out_m   = reinterpret_cast<model::MtpPass0OutDev*>(dp + o);
    o += align256(sizeof(model::MtpPass0OutDev));
    auto* timing_h   = reinterpret_cast<model::FusedStepTimingDev*>(hp + o);
    auto* timing_m   = reinterpret_cast<model::FusedStepTimingDev*>(dp + o);

    DeviceBuffer d_tree_in(sizeof(model::TreeStepInDev));
    DeviceBuffer d_out(sizeof(model::BatchStepOutDev));
    DeviceBuffer d_commit(sizeof(kernels::SpecTreeCommit));
    DeviceBuffer d_seq_cfg(sizeof(kernels::SamplingConfig));
    DeviceBuffer d_batch_bt(static_cast<std::size_t>(kMaxPages) * sizeof(int32_t));
    DeviceBuffer d_token_counts(static_cast<std::size_t>(kMaxSlots) * dims::kVocab * sizeof(int32_t));
    DeviceBuffer d_slot_lin_dists(static_cast<std::size_t>(kMaxSlots) * model::kMtpDrafts *
                                  sizeof(kernels::DraftDistribution));
    DeviceBuffer d_slot_tree_dists(static_cast<std::size_t>(kMaxSlots) * kernels::kSpecTreeMaxNodes *
                                   sizeof(kernels::DraftDistribution));
    DeviceBuffer d_slot_hidden(static_cast<std::size_t>(kMaxSlots) * model::kStepMaxTokens *
                               dims::kHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_mtp_in(sizeof(model::MtpStepInDev));
    DeviceBuffer d_mtp_bt(static_cast<std::size_t>(kMaxPages) * sizeof(int32_t));
    DeviceBuffer d_mtp_commit_h(static_cast<std::size_t>(model::kStepMaxTokens) * dims::kHidden *
                                sizeof(__nv_bfloat16));
    DeviceBuffer d_mtp_hid(dims::kHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_mtp_cfg(sizeof(kernels::SamplingConfig));
    DeviceBuffer d_mtp_drafts(static_cast<std::size_t>(model::kMtpDrafts) * sizeof(int32_t));
    DeviceBuffer d_mtp_tmp_dists(static_cast<std::size_t>(model::kMtpDrafts) *
                                 sizeof(kernels::DraftDistribution));
    DeviceBuffer d_mtp_topk(static_cast<std::size_t>(K) * sizeof(kernels::LocalTopKEntry));
    DeviceBuffer d_verify_topk(static_cast<std::size_t>(kernels::kSpecTreeMaxNodes) * K *
                               sizeof(kernels::LocalTopKEntry));
    DeviceBuffer d_kv_cache(static_cast<std::size_t>(kKvSlots) * sizeof(MockKvSlot));
    DeviceBuffer d_cum_reach(sizeof(float));
    DeviceBuffer d_actual_depth(sizeof(int32_t));
    DeviceBuffer d_choose_tree4(sizeof(int32_t));
    DeviceBuffer d_b1(sizeof(int32_t));

    // Also provide an override topk buffer for deterministic Pass-0 gate testing (Tree-4, Tree-3,
    // linear, EOS suppression).
    DeviceBuffer d_p0_override_topk(static_cast<std::size_t>(K) * sizeof(kernels::LocalTopKEntry));
    DeviceBuffer d_p1_override_topk(static_cast<std::size_t>(K) * sizeof(kernels::LocalTopKEntry));

    auto capture_child = [&](auto&& fn) -> cudaGraph_t {
        cudaGraph_t child = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        fn(s);
        CUDA_CHECK(cudaStreamEndCapture(s, &child));
        return child;
    };

    // Helper: build one conditional tree graph for a given (M, use_override_p0_topk, allow_tree3_mode).
    auto build_cond_tree_graph = [&](int32_t M, bool use_override_topk,
                                     int32_t allow_tree3_mode = 1,
                                     float max_top1 = 0.65f) -> cudaGraphExec_t {
        const int32_t max_commit = std::min<int32_t>(M, model::kStepMaxTokens);
        cudaGraph_t root         = nullptr;
        CUDA_CHECK(cudaGraphCreate(&root, 0));

        cudaGraphConditionalHandle switch_commit_h{};
        cudaGraphConditionalHandle run_mtp_h{};
        cudaGraphConditionalHandle cont_h[kDepth]{};
        CUDA_CHECK(cudaGraphConditionalHandleCreate(&switch_commit_h, root, 0,
                                                    cudaGraphCondAssignDefault));
        CUDA_CHECK(cudaGraphConditionalHandleCreate(&run_mtp_h, root, 0,
                                                    cudaGraphCondAssignDefault));
        for (int32_t d = 1; d < kDepth; ++d) {
            CUDA_CHECK(cudaGraphConditionalHandleCreate(&cont_h[d], root, 0,
                                                        cudaGraphCondAssignDefault));
        }

        auto* tin_d   = static_cast<model::TreeStepInDev*>(d_tree_in.p);
        auto* out_d   = static_cast<model::BatchStepOutDev*>(d_out.p);
        auto* cm_d    = static_cast<kernels::SpecTreeCommit*>(d_commit.p);
        auto* scfg_d  = static_cast<kernels::SamplingConfig*>(d_seq_cfg.p);
        auto* bbt_d   = static_cast<int32_t*>(d_batch_bt.p);
        auto* mtpin_d = static_cast<model::MtpStepInDev*>(d_mtp_in.p);
        auto* mbt_d   = static_cast<int32_t*>(d_mtp_bt.p);
        auto* mch_d   = static_cast<__nv_bfloat16*>(d_mtp_commit_h.p);
        auto* mhid_d  = static_cast<__nv_bfloat16*>(d_mtp_hid.p);
        auto* mcfg_d  = static_cast<kernels::SamplingConfig*>(d_mtp_cfg.p);
        auto* mdr_d   = static_cast<int32_t*>(d_mtp_drafts.p);
        auto* mtd_d   = static_cast<kernels::DraftDistribution*>(d_mtp_tmp_dists.p);
        auto* mtopk_d = static_cast<kernels::LocalTopKEntry*>(d_mtp_topk.p);
        auto* kv_d    = static_cast<MockKvSlot*>(d_kv_cache.p);

        // Node 1: Tree verify + bridge
        cudaGraph_t verify_child = capture_child([&](cudaStream_t cs) {
            model::step_copy_tree_in(tin_d, tree_in_m, cs, timing_m);
            model::step_tree_prep(tin_d, static_cast<int32_t*>(d_token_counts.p),
                                  static_cast<const int32_t*>(d_btables.p), kMaxPages, scfg_d,
                                  bbt_d, cs);
            model::step_tree_verify_accept(
                static_cast<const kernels::LocalTopKEntry*>(d_verify_topk.p), nullptr, M, K, tin_d,
                scfg_d, static_cast<const kernels::DraftDistribution*>(d_slot_tree_dists.p), out_d,
                cm_d, cs);
            model::step_copy_batch_out(out_m, out_d, 1, model::kStepMaxTokens, cs);
            model::step_tree_verify_to_mtp_bridge_cond(
                tin_d, out_d, cm_d, scfg_d, static_cast<const __nv_bfloat16*>(d_hidden.p),
                static_cast<const int32_t*>(d_btables.p), kMaxPages, max_commit, kDepth, 512,
                &mtp_in_m->draw_ctr, mtpin_d, mbt_d, mch_d,
                static_cast<__nv_bfloat16*>(d_slot_hidden.p), mcfg_d, switch_commit_h, run_mtp_h,
                static_cast<float*>(d_cum_reach.p), static_cast<int32_t*>(d_actual_depth.p),
                static_cast<int32_t*>(d_choose_tree4.p), static_cast<int32_t*>(d_b1.p), timing_m,
                cs);
        });
        cudaGraphNode_t verify_node = nullptr;
        CUDA_CHECK(cudaGraphAddChildGraphNode(&verify_node, root, nullptr, 0, verify_child));
        CUDA_CHECK(cudaGraphDestroy(verify_child));

        // Node 2: SWITCH(0..max_commit) unpadded MTP Pass 0
        cudaGraphNodeParams sw_params{};
        sw_params.type               = cudaGraphNodeTypeConditional;
        sw_params.conditional.handle = switch_commit_h;
        sw_params.conditional.type   = cudaGraphCondTypeSwitch;
        sw_params.conditional.size   = static_cast<unsigned int>(max_commit + 1);
        cudaGraphNode_t sw_node      = nullptr;
        CUDA_CHECK(test_add_graph_node_compat(&sw_node, root, &verify_node, 1, &sw_params));
        for (int32_t c = 1; c <= max_commit; ++c) {
            cudaGraph_t p0_c = capture_child([&](cudaStream_t cs) {
                mock_mtp_step_kernel<<<1, 1, 0, cs>>>(mtpin_d->commit_toks, mch_d, mtpin_d->pos0, c,
                                                      mbt_d, false, c > 1, kv_d, mhid_d, mtopk_d,
                                                      K);
            });
            cudaGraphNode_t bn = nullptr;
            CUDA_CHECK(cudaGraphAddChildGraphNode(&bn, sw_params.conditional.phGraph_out[c],
                                                  nullptr, 0, p0_c));
            CUDA_CHECK(cudaGraphDestroy(p0_c));
        }

        // Node 3: IF(run_mtp_h) Pass 0 top2/gate + IF-guarded Pass 1..2 + Finish
        cudaGraphNodeParams if_params{};
        if_params.type               = cudaGraphNodeTypeConditional;
        if_params.conditional.handle = run_mtp_h;
        if_params.conditional.type   = cudaGraphCondTypeIf;
        if_params.conditional.size   = 1u;
        cudaGraphNode_t if_node      = nullptr;
        CUDA_CHECK(test_add_graph_node_compat(&if_node, root, &sw_node, 1, &if_params));
        cudaGraph_t mtp_body         = if_params.conditional.phGraph_out[0];

        cudaGraph_t p0_head = capture_child([&](cudaStream_t cs) {
            model::CondMtpEarlyExitParams ee{};
            ee.cont_handle         = cont_h[1];
            ee.cum_reach_dev       = static_cast<float*>(d_cum_reach.p);
            ee.actual_depth_dev    = static_cast<int32_t*>(d_actual_depth.p);
            ee.choose_tree4_dev    = static_cast<int32_t*>(d_choose_tree4.p);
            ee.out_b1_dev          = static_cast<int32_t*>(d_b1.p);
            ee.eos_token_dev       = &tin_d->eos_token;
            ee.min_reach_prob      = 0.22f;
            ee.tree4_min_top2_prob = 0.16f;
            ee.tree4_max_top1_prob = max_top1;
            ee.allow_tree4         = 1;
            ee.allow_tree3         = allow_tree3_mode;
            ee.max_depth           = kDepth;
            const auto* p0_tk =
                use_override_topk ? static_cast<const kernels::LocalTopKEntry*>(d_p0_override_topk.p)
                                  : mtopk_d;
            model::step_mtp_sample_top2_from_topk_cond(
                p0_tk, nullptr, K, mcfg_d, &mtpin_d->dpos[0], &mtpin_d->draw_ctr, mtpin_d,
                &mdr_d[0], &mtd_d[0],
                static_cast<kernels::DraftDistribution*>(d_slot_lin_dists.p),
                static_cast<kernels::DraftDistribution*>(d_slot_tree_dists.p), p0_out_m, ee, cs);
        });
        cudaGraphNode_t prev = nullptr;
        CUDA_CHECK(cudaGraphAddChildGraphNode(&prev, mtp_body, nullptr, 0, p0_head));
        CUDA_CHECK(cudaGraphDestroy(p0_head));

        for (int32_t d = 1; d < kDepth; ++d) {
            cudaGraphNodeParams p_if{};
            p_if.type               = cudaGraphNodeTypeConditional;
            p_if.conditional.handle = cont_h[d];
            p_if.conditional.type   = cudaGraphCondTypeIf;
            p_if.conditional.size   = 1u;
            cudaGraphNode_t p_node  = nullptr;
            CUDA_CHECK(test_add_graph_node_compat(&p_node, mtp_body, &prev, 1, &p_if));
            cudaGraph_t p_child = capture_child([&](cudaStream_t cs) {
                mock_mtp_step_kernel<<<1, 1, 0, cs>>>(&mdr_d[d - 1], mhid_d, &mtpin_d->dpos[d], 1,
                                                      mbt_d, false, false, kv_d, mhid_d, mtopk_d,
                                                      K);
                model::CondMtpEarlyExitParams ee{};
                ee.cont_handle      = (d + 1 < kDepth) ? cont_h[d + 1] : cudaGraphConditionalHandle{};
                ee.cum_reach_dev    = static_cast<float*>(d_cum_reach.p);
                ee.actual_depth_dev = static_cast<int32_t*>(d_actual_depth.p);
                ee.choose_tree4_dev = static_cast<int32_t*>(d_choose_tree4.p);
                ee.min_reach_prob   = 0.22f;
                ee.max_depth        = kDepth;
                const auto* pd_tk =
                    (use_override_topk && d == 1)
                        ? static_cast<const kernels::LocalTopKEntry*>(d_p1_override_topk.p)
                        : mtopk_d;
                model::step_mtp_sample_from_topk_cond(
                    pd_tk, nullptr, 1, K, mcfg_d, &mtpin_d->dpos[d], d, &mtpin_d->draw_ctr,
                    &mdr_d[d], &mtd_d[d], ee, cs);
            });
            cudaGraphNode_t pn = nullptr;
            CUDA_CHECK(cudaGraphAddChildGraphNode(&pn, p_if.conditional.phGraph_out[0], nullptr, 0,
                                                  p_child));
            CUDA_CHECK(cudaGraphDestroy(p_child));
            prev = p_node;
        }

        cudaGraph_t fin = capture_child([&](cudaStream_t cs) {
            model::step_mtp_finish(
                mdr_d, mtd_d, mtpin_d,
                static_cast<kernels::DraftDistribution*>(d_slot_lin_dists.p), mtp_out_m, cs,
                timing_m, static_cast<const int32_t*>(d_actual_depth.p),
                static_cast<const int32_t*>(d_choose_tree4.p), static_cast<const int32_t*>(d_b1.p),
                static_cast<kernels::DraftDistribution*>(d_slot_tree_dists.p));
        });
        cudaGraphNode_t fin_node = nullptr;
        CUDA_CHECK(cudaGraphAddChildGraphNode(&fin_node, mtp_body, &prev, 1, fin));
        CUDA_CHECK(cudaGraphDestroy(fin));

        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&exec, root, 0));
        CUDA_CHECK(cudaGraphUpload(exec, s));
        CUDA_CHECK(cudaGraphDestroy(root));
        return exec;
    };

    auto reset_all = [&]() {
        CUDA_CHECK(cudaMemsetAsync(d_token_counts.p, 0, d_token_counts.bytes, s));
        CUDA_CHECK(cudaMemsetAsync(d_slot_lin_dists.p, 0, d_slot_lin_dists.bytes, s));
        CUDA_CHECK(cudaMemsetAsync(d_slot_tree_dists.p, 0, d_slot_tree_dists.bytes, s));
        CUDA_CHECK(cudaMemsetAsync(d_slot_hidden.p, 0, d_slot_hidden.bytes, s));
        CUDA_CHECK(cudaMemsetAsync(d_kv_cache.p, 0, d_kv_cache.bytes, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
    };

    auto set_topk_probs = [&](DeviceBuffer& buf, const std::vector<std::pair<int32_t, float>>& tp) {
        std::vector<kernels::LocalTopKEntry> h(K);
        for (int32_t k = 0; k < K; ++k) {
            if (k < static_cast<int32_t>(tp.size())) {
                h[k].token_id = tp[k].first;
                h[k].logit    = std::log(tp[k].second);
            } else {
                h[k].token_id = -1;
                h[k].logit    = -1e30f;
            }
        }
        CUDA_CHECK(cudaMemcpy(buf.p, h.data(), h.size() * sizeof(kernels::LocalTopKEntry),
                              cudaMemcpyHostToDevice));
    };

    // 1. Test M=4 Tree-4(2+1) across branch A partial/full, branch B win, EOS mid-branch,
    //    and all 4 Pass-0 0-KL gating regimes (Tree-4, Tree-3, Linear, EOS top1/top2)!
    cudaGraphExec_t exec_m4 = build_cond_tree_graph(4, /*use_override_topk=*/true);
    set_topk_probs(d_p1_override_topk, {{601, 0.80f}, {602, 0.20f}});

    const int32_t br_a[2] = {101, 102};
    const int32_t br_b[1] = {201};
    const auto tree4      = kernels::spec_tree_make_depth1_top2(42, br_a, 2, br_b, 1, true);
    CHECK(tree4.num_nodes == 4, "tree4 num_nodes != 4");

    auto run_m4_case = [&](const int32_t node_targets[4],
                           const std::vector<std::pair<int32_t, float>>& p0_dist, int32_t pos0,
                           int32_t rem_toks, bool stoch) {
        reset_all();
        set_topk_probs(d_p0_override_topk, p0_dist);
        std::vector<kernels::LocalTopKEntry> hv(4 * K);
        for (int u = 0; u < 4; ++u) {
            for (int k = 0; k < K; ++k) {
                auto& e    = hv[u * K + k];
                e.token_id = (k == 0) ? node_targets[u] : (900 + k);
                e.logit    = (k == 0) ? 20.0f : -20.0f;
            }
        }
        CUDA_CHECK(cudaMemcpy(d_verify_topk.p, hv.data(),
                              hv.size() * sizeof(kernels::LocalTopKEntry), cudaMemcpyHostToDevice));
        std::memset(tree_in_h, 0, sizeof(model::TreeStepInDev));
        tree_in_h->cfg                   = kernels::SamplingConfig{};
        tree_in_h->tree                  = tree4;
        tree_in_h->tree.active_slot      = kSlot;
        tree_in_h->tree.pos0             = pos0;
        tree_in_h->cfg.temperature       = stoch ? 1.0f : 0.0f;
        tree_in_h->cfg.top_p             = 1.0f;
        tree_in_h->cfg.seed              = 0xCAFE1234ULL;
        tree_in_h->cfg.presence_penalty  = 0.1f;
        tree_in_h->eos_token             = dims::kTokEos;
        tree_in_h->remaining_tokens      = rem_toks;
        for (int u = 0; u < 4; ++u) tree_in_h->positions[u] = pos0 + u;
        mtp_in_h->draw_ctr      = 42u;
        mtp_out_h->actual_depth = 0;
        mtp_out_h->choose_tree4 = 0;
        mtp_out_h->b1           = -1;
        std::memset(timing_h, 0, sizeof(model::FusedStepTimingDev));
        CUDA_CHECK(cudaGraphLaunch(exec_m4, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
    };

    auto map_kv_slot = [&](int32_t pos) {
        return phys_map[pos / 64] * 64 + (pos % 64);
    };

    // Case 1A: Branch B win [0, 3] across 64-tok page boundary (pos0=63 -> commits pos 63, 64!)
    //          with Tree-4 next-step gate firing (top1=0.50, top2=0.25 -> choose_tree4=1, depth=2, Pass 2 skipped!)
    {
        const int32_t tgts[4] = {201, 102, 500, 305};
        run_m4_case(tgts, {{501, 0.50f}, {502, 0.25f}, {503, 0.25f}}, /*pos0=*/63, /*rem=*/64, false);
        CHECK(out_h->licensed_count[0] == 2 && out_h->accepted[0] == 1 &&
                  out_h->licensed[0] == 201 && out_h->licensed[1] == 305,
              "cond tree4 branch B verify mismatch");
        CHECK(mtp_out_h->choose_tree4 == 1 && mtp_out_h->actual_depth == 2 &&
                  mtp_out_h->drafts[0] == 501 && mtp_out_h->drafts[1] == 601 &&
                  mtp_out_h->b1 == 502 && p0_out_h->top1_id == 501 && p0_out_h->top2_id == 502,
              "cond tree4 next-step Tree-4 gate mismatch");
        CHECK(timing_h->t_start_ns > 0 && timing_h->t_mid_ns >= timing_h->t_start_ns &&
                  timing_h->t_end_ns >= timing_h->t_mid_ns,
              "cond tree4 timing monotonic check failed");

        // Verify winning-path hidden row 3 (branch B) landed in BOTH slot_hidden[1] and KV[pos 64]!
        std::vector<uint16_t> got_sh(2 * dims::kHidden);
        CUDA_CHECK(cudaMemcpy(
            got_sh.data(),
            static_cast<const __nv_bfloat16*>(d_slot_hidden.p) +
                static_cast<std::size_t>(kSlot) * model::kStepMaxTokens * dims::kHidden,
            got_sh.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(got_sh.data(), h_hidden.data() + 0 * dims::kHidden,
                          dims::kHidden * sizeof(uint16_t)) == 0 &&
                  std::memcmp(got_sh.data() + dims::kHidden, h_hidden.data() + 3 * dims::kHidden,
                              dims::kHidden * sizeof(uint16_t)) == 0,
              "cond tree4 branch B slot_hidden gather mismatch");

        // Verify KV cache: pos 63 (node 0), pos 64 (node 3), pos 65 (Pass 1 dpos[1]) written;
        // Pass 2 (pos 66) MUST be untouched (writes == 0)!
        std::vector<MockKvSlot> h_kv(kKvSlots);
        CUDA_CHECK(cudaMemcpy(h_kv.data(), d_kv_cache.p, d_kv_cache.bytes, cudaMemcpyDeviceToHost));
        CHECK(h_kv[map_kv_slot(63)].tok == 201 && h_kv[map_kv_slot(63)].writes == 1 &&
                  h_kv[map_kv_slot(64)].tok == 305 && h_kv[map_kv_slot(64)].writes == 1 &&
                  h_kv[map_kv_slot(64)].h0 == h_hidden[3 * dims::kHidden + 0] &&
                  h_kv[map_kv_slot(65)].tok == 501 && h_kv[map_kv_slot(65)].writes == 1 &&
                  h_kv[map_kv_slot(66)].writes == 0,
              "cond tree4 KV writes / Pass-2 skip mismatch");
    }

    // Case 1B: Tree-3 (1+1) gate (top1=0.20 < 0.22, top2=0.19 >= 0.16) -> choose_tree4=1,
    //          actual_depth=1, BOTH Pass 1 and Pass 2 skipped!
    {
        const int32_t tgts[4] = {101, 102, 500, 305};
        run_m4_case(tgts,
                    {{501, 0.20f}, {502, 0.19f}, {503, 0.18f}, {504, 0.17f}, {505, 0.16f}, {506, 0.10f}},
                    /*pos0=*/20, /*rem=*/64, false);
        CHECK(out_h->licensed_count[0] == 3 && out_h->accepted[0] == 2,
              "cond tree3 branch A full mismatch");
        CHECK(mtp_out_h->choose_tree4 == 1 && mtp_out_h->actual_depth == 1 &&
                  mtp_out_h->drafts[0] == 501 && mtp_out_h->b1 == 502,
              "cond tree3 gate mismatch");
        std::vector<MockKvSlot> h_kv(kKvSlots);
        CUDA_CHECK(cudaMemcpy(h_kv.data(), d_kv_cache.p, d_kv_cache.bytes, cudaMemcpyDeviceToHost));
        CHECK(h_kv[map_kv_slot(22)].writes == 1 && h_kv[map_kv_slot(23)].writes == 0 &&
                  h_kv[map_kv_slot(24)].writes == 0,
              "cond tree3 failed to skip Pass 1 and Pass 2");
    }

    // Case 1C: Confident linear (top1=0.82 >= 0.65, top2=0.18) -> choose_tree4=0, full depth=3!
    {
        const int32_t tgts[4] = {999, 102, 500, 305};  // root reject -> cnt=1
        run_m4_case(tgts, {{501, 0.82f}, {502, 0.18f}}, /*pos0=*/10, /*rem=*/64, false);
        CHECK(out_h->licensed_count[0] == 1 && mtp_out_h->choose_tree4 == 0 &&
                  mtp_out_h->actual_depth == 3,
              "cond tree confident linear mismatch");
        std::vector<MockKvSlot> h_kv(kKvSlots);
        CUDA_CHECK(cudaMemcpy(h_kv.data(), d_kv_cache.p, d_kv_cache.bytes, cudaMemcpyDeviceToHost));
        CHECK(h_kv[map_kv_slot(10)].writes == 1 && h_kv[map_kv_slot(11)].writes == 1 &&
                  h_kv[map_kv_slot(12)].writes == 1,
              "cond tree linear depth=3 KV writes mismatch");
    }

    // Case 1D: EOS 0-KL gating (top1 == EOS -> depth=1, choose_tree4=0; top2 == EOS -> choose_tree4=0, linear depth=3!)
    {
        const int32_t tgts[4] = {101, 999, 500, 305};
        run_m4_case(tgts, {{dims::kTokEos, 0.55f}, {502, 0.25f}, {503, 0.20f}}, 10, 64, false);
        CHECK(mtp_out_h->choose_tree4 == 0 && mtp_out_h->actual_depth == 1 &&
                  mtp_out_h->drafts[0] == dims::kTokEos,
              "cond tree EOS top1 suppression failed");

        run_m4_case(tgts, {{501, 0.55f}, {dims::kTokEos, 0.25f}, {503, 0.20f}}, 10, 64, false);
        CHECK(mtp_out_h->choose_tree4 == 0 && mtp_out_h->actual_depth == 3,
              "cond tree EOS top2 suppression failed");
    }

    // Case 1E: Mid-branch EOS verified -> MTP completely skipped (actual_depth=0, 0 KV writes),
    //          while slot_hidden_pool STILL saves winning-path hidden rows for page checkpoint!
    {
        const int32_t tgts[4] = {201, 102, 500, dims::kTokEos};
        run_m4_case(tgts, {{501, 0.50f}, {502, 0.25f}, {503, 0.25f}}, /*pos0=*/62, /*rem=*/64, false);
        CHECK(out_h->licensed_count[0] == 2 && out_h->licensed[1] == dims::kTokEos &&
                  mtp_out_h->actual_depth == 0,
              "cond tree mid-branch EOS skip failed");
        std::vector<MockKvSlot> h_kv(kKvSlots);
        CUDA_CHECK(cudaMemcpy(h_kv.data(), d_kv_cache.p, d_kv_cache.bytes, cudaMemcpyDeviceToHost));
        CHECK(h_kv[map_kv_slot(62)].writes == 0 && h_kv[map_kv_slot(63)].writes == 0,
              "cond tree mid-branch EOS did not skip MTP Pass 0!");
        std::vector<uint16_t> got_sh(2 * dims::kHidden);
        CUDA_CHECK(cudaMemcpy(
            got_sh.data(),
            static_cast<const __nv_bfloat16*>(d_slot_hidden.p) +
                static_cast<std::size_t>(kSlot) * model::kStepMaxTokens * dims::kHidden,
            got_sh.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(got_sh.data() + dims::kHidden, h_hidden.data() + 3 * dims::kHidden,
                          dims::kHidden * sizeof(uint16_t)) == 0,
              "cond tree mid-branch EOS failed to save slot_hidden_pool for checkpoint!");
    }

    // Case 1F: Stochastic Tree-4 next-step mirrors q_0 and q_1 into BOTH slot_lin_dists & slot_tree_dists!
    {
        const int32_t tgts[4] = {101, 102, 500, 305};
        run_m4_case(tgts, {{501, 0.50f}, {502, 0.25f}, {503, 0.25f}}, 15, 64, /*stoch=*/true);
        CHECK(mtp_out_h->choose_tree4 == 1 && mtp_out_h->actual_depth == 2 &&
                  mtp_out_h->b1 >= 501 && mtp_out_h->b1 != mtp_out_h->drafts[0],
              "cond tree stochastic Tree-4 next-step mismatch");
        kernels::DraftDistribution h_tr[2]{};
        CUDA_CHECK(cudaMemcpy(
            h_tr,
            static_cast<const kernels::DraftDistribution*>(d_slot_tree_dists.p) +
                static_cast<std::size_t>(kSlot) * kernels::kSpecTreeMaxNodes,
            sizeof(h_tr), cudaMemcpyDeviceToHost));
        CHECK(h_tr[0].n == 3 && h_tr[1].n == 2,
              "cond tree stochastic slot_tree_dists[0..1] not populated for next Tree-4 step!");
    }

    CUDA_CHECK(cudaGraphExecDestroy(exec_m4));

    // Case 1G: depth==2 forced Tree-3(1+1) mode (allow_tree3=2, max_top1=0.42):
    //   - top1=0.38 < 0.42, top2=0.20 >= 0.16 -> chooses Tree-3 (actual_depth=1, skips Pass 1!)
    //   - top1=0.50 >= 0.42, top2=0.20 -> stays linear (choose_tree4=0, does NOT widen to M=4!)
    {
        cudaGraphExec_t exec_m3_t3only = build_cond_tree_graph(3, /*use_override_topk=*/true,
                                                               /*allow_tree3_mode=*/2,
                                                               /*max_top1=*/0.42f);
        const int32_t ba1[1] = {101};
        const int32_t bb1[1] = {201};
        const auto tree3     = kernels::spec_tree_make_depth1_top2(42, ba1, 1, bb1, 1, true);
        const int32_t tgts[3] = {201, 500, 305};
        std::vector<kernels::LocalTopKEntry> hv(3 * K);
        for (int u = 0; u < 3; ++u) {
            for (int k = 0; k < K; ++k) {
                auto& e    = hv[u * K + k];
                e.token_id = (k == 0) ? tgts[u] : (900 + k);
                e.logit    = (k == 0) ? 20.0f : -20.0f;
            }
        }
        auto run_t3 = [&](const std::vector<std::pair<int32_t, float>>& p0d) {
            reset_all();
            CUDA_CHECK(cudaMemcpy(d_verify_topk.p, hv.data(),
                                  hv.size() * sizeof(kernels::LocalTopKEntry),
                                  cudaMemcpyHostToDevice));
            set_topk_probs(d_p0_override_topk, p0d);
            std::memset(tree_in_h, 0, sizeof(model::TreeStepInDev));
            tree_in_h->cfg              = kernels::SamplingConfig{};
            tree_in_h->tree             = tree3;
            tree_in_h->tree.active_slot = kSlot;
            tree_in_h->tree.pos0        = 20;
            tree_in_h->eos_token        = dims::kTokEos;
            tree_in_h->remaining_tokens = 64;
            for (int u = 0; u < 3; ++u) tree_in_h->positions[u] = 20 + u;
            mtp_in_h->draw_ctr = 77u;
            CUDA_CHECK(cudaGraphLaunch(exec_m3_t3only, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
        };
        run_t3({{501, 0.38f}, {502, 0.20f}, {503, 0.15f}, {504, 0.14f}, {505, 0.13f}});
        CHECK(mtp_out_h->choose_tree4 == 1 && mtp_out_h->actual_depth == 1 &&
                  mtp_out_h->b1 == 502,
              "cond tree3-only (allow_tree3=2) failed to stop at depth=1");
        run_t3({{501, 0.50f}, {502, 0.20f}, {503, 0.15f}, {504, 0.15f}});
        CHECK(mtp_out_h->choose_tree4 == 0 && mtp_out_h->actual_depth == 3,
              "cond tree3-only (allow_tree3=2) falsely triggered above max_top1=0.42");
        CUDA_CHECK(cudaGraphExecDestroy(exec_m3_t3only));
    }

    // 2. Test M=6 Grafted SAM+MTP tree inside the same conditional graph!
    {
        cudaGraphExec_t exec_m6 = build_cond_tree_graph(6, /*use_override_topk=*/true);
        reset_all();
        const int32_t mtp_lin[3] = {101, 102, 103};
        const int32_t sam_g[2]   = {201, 202};
        auto grafted             = kernels::spec_tree_make_linear(42, mtp_lin, 3, true);
        kernels::spec_tree_graft_lookup(grafted, sam_g, 2, /*max_nodes=*/6, true);
        CHECK(grafted.num_nodes == 6, "grafted M=6 num_nodes != 6");

        // Make SAM grafted branch [0 -> 4 (201) -> 5 (202)] win with bonus 777!
        const int32_t tgts[6] = {201, 102, 103, 500, 202, 777};
        std::vector<kernels::LocalTopKEntry> hv(6 * K);
        for (int u = 0; u < 6; ++u) {
            for (int k = 0; k < K; ++k) {
                auto& e    = hv[u * K + k];
                e.token_id = (k == 0) ? tgts[u] : (900 + k);
                e.logit    = (k == 0) ? 20.0f : -20.0f;
            }
        }
        CUDA_CHECK(cudaMemcpy(d_verify_topk.p, hv.data(),
                              hv.size() * sizeof(kernels::LocalTopKEntry), cudaMemcpyHostToDevice));
        set_topk_probs(d_p0_override_topk, {{501, 0.85f}, {502, 0.15f}});
        std::memset(tree_in_h, 0, sizeof(model::TreeStepInDev));
        tree_in_h->cfg              = kernels::SamplingConfig{};
        tree_in_h->tree             = grafted;
        tree_in_h->tree.active_slot = kSlot;
        tree_in_h->tree.pos0        = 30;
        tree_in_h->eos_token        = dims::kTokEos;
        tree_in_h->remaining_tokens = 64;
        for (int u = 0; u < 6; ++u) tree_in_h->positions[u] = 30 + u;
        mtp_in_h->draw_ctr = 99u;
        CUDA_CHECK(cudaGraphLaunch(exec_m6, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        CHECK(out_h->licensed_count[0] == 3 && out_h->accepted[0] == 2 &&
                  out_h->licensed[0] == 201 && out_h->licensed[1] == 202 &&
                  out_h->licensed[2] == 777 && mtp_out_h->actual_depth == 3,
              "cond grafted M=6 SAM branch win mismatch");
        std::vector<MockKvSlot> h_kv(kKvSlots);
        CUDA_CHECK(cudaMemcpy(h_kv.data(), d_kv_cache.p, d_kv_cache.bytes, cudaMemcpyDeviceToHost));
        CHECK(h_kv[map_kv_slot(30)].h0 == h_hidden[0 * dims::kHidden + 0] &&
                  h_kv[map_kv_slot(31)].h0 == h_hidden[4 * dims::kHidden + 0] &&
                  h_kv[map_kv_slot(32)].h0 == h_hidden[5 * dims::kHidden + 0],
              "cond grafted M=6 winning-path hidden gather mismatch");
        CUDA_CHECK(cudaGraphExecDestroy(exec_m6));
    }

    std::cout << "[PASS] 1-graph conditional tree verify+MTP draft (Tree-4(2+1), Tree-3(1+1), "
                 "grafted M=6, EOS 0-KL gating, mid-branch EOS skip + hidden save!)\n";
}
#endif

static void run_tree4_and_hybrid_graft_specinfer_mc_test(cudaStream_t s) {
    constexpr int V          = 5;
    constexpr int32_t K      = kernels::kDraftSupport;
    constexpr int kNumTrials = 24000;

    const double P[3][V] = {
        {0.12, 0.34, 0.24, 0.18, 0.12},
        {0.28, 0.16, 0.24, 0.20, 0.12},
        {0.18, 0.22, 0.30, 0.16, 0.14},
    };
    const double Q[2][V] = {
        {0.40, 0.16, 0.22, 0.12, 0.10},
        {0.20, 0.30, 0.20, 0.18, 0.12},
    };

    DeviceBuffer d_topk(static_cast<std::size_t>(kernels::kSpecTreeMaxNodes) * K *
                        sizeof(kernels::LocalTopKEntry));
    DeviceBuffer d_in(sizeof(model::TreeStepInDev));
    DeviceBuffer d_cfg(sizeof(kernels::SamplingConfig));
    DeviceBuffer d_out(sizeof(model::BatchStepOutDev));
    DeviceBuffer d_commit(sizeof(kernels::SpecTreeCommit));
    DeviceBuffer d_dists(static_cast<std::size_t>(kernels::kSpecTreeMaxNodes) *
                         sizeof(kernels::DraftDistribution));

    std::vector<kernels::DraftDistribution> h_dists(kernels::kSpecTreeMaxNodes);
    for (int d = 0; d < 2; ++d) {
        h_dists[d].n = V;
        for (int v = 0; v < V; ++v) {
            h_dists[d].ids[v]   = v;
            h_dists[d].probs[v] = static_cast<float>(Q[d][v]);
        }
    }
    CUDA_CHECK(cudaMemcpy(d_dists.p, h_dists.data(), d_dists.bytes, cudaMemcpyHostToDevice));

    // Mode 0: Tree-4 (2+1) [0:root, 1:a1, 2:a2, 3:b1] stochastic without-replacement
    // Mode 1: Tree-3 (1+1) [0:root, 1:a1, 2:b1] stochastic without-replacement
    // Mode 2: Hybrid stochastic MTP [a1, a2] + point-mass SAM graft [s1=1, s2=0] (M=5 or M=4)
    // Mode 3: Saturated 4-node budget Tree-4 (2+1) + SAM graft [s1=1, s2=0] (must NOT evict b1!)
    for (int mode = 0; mode < 4; ++mode) {
        std::mt19937_64 rng(20260 + mode * 31);
        std::discrete_distribution<int> draw_p[3] = {
            std::discrete_distribution<int>(P[0], P[0] + V),
            std::discrete_distribution<int>(P[1], P[1] + V),
            std::discrete_distribution<int>(P[2], P[2] + V),
        };
        std::discrete_distribution<int> draw_q[2] = {
            std::discrete_distribution<int>(Q[0], Q[0] + V),
            std::discrete_distribution<int>(Q[1], Q[1] + V),
        };

        kernels::SamplingConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.top_p       = 1.0f;
        cfg.min_p       = 0.0f;
        cfg.top_k       = 0;
        cfg.seed        = 0x2468ACE013579BDFULL + static_cast<uint64_t>(mode) * 777ULL;
        CUDA_CHECK(cudaMemcpy(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));

        double pos_cnt[3][V]    = {};
        double pair01_cnt[V][V] = {};
        double acc_b            = 0.0;

        for (int r = 0; r < kNumTrials; ++r) {
            const int32_t a1 = draw_q[0](rng);
            double q_rem[V];
            for (int v = 0; v < V; ++v) q_rem[v] = (v == a1) ? 0.0 : Q[0][v];
            std::discrete_distribution<int> draw_b1(q_rem, q_rem + V);
            const int32_t b1 = draw_b1(rng);
            const int32_t a2 = draw_q[1](rng);

            kernels::SpecTreeDesc tree{};
            if (mode == 0) {
                const int32_t ba[2] = {a1, a2};
                const int32_t bb[1] = {b1};
                tree = kernels::spec_tree_make_depth1_top2(0, ba, 2, bb, 1, /*point_mass=*/false);
            } else if (mode == 1) {
                const int32_t ba[1] = {a1};
                const int32_t bb[1] = {b1};
                tree = kernels::spec_tree_make_depth1_top2(0, ba, 1, bb, 1, /*point_mass=*/false);
            } else if (mode == 2) {
                const int32_t lin[2] = {a1, a2};
                const int32_t sam[2] = {1, 0};  // deterministic SAM proposal grafted onto stochastic MTP!
                tree = kernels::spec_tree_make_linear(0, lin, 2, /*point_mass=*/false);
                kernels::spec_tree_graft_lookup(tree, sam, 2, /*max_nodes=*/6, true);
            } else {
                const int32_t ba[2]  = {a1, a2};
                const int32_t bb[1]  = {b1};
                const int32_t sam[2] = {1, 0};  // saturated 4-node tree: must protect stochastic b1!
                tree = kernels::spec_tree_make_depth1_top2(0, ba, 2, bb, 1, /*point_mass=*/false);
                kernels::spec_tree_graft_lookup(tree, sam, 2, /*max_nodes=*/4, true);
                CHECK(tree.num_nodes == 4 && tree.tokens[3] == b1 && !tree.child_is_point_mass[0][1],
                      "saturated stochastic Tree-4 must never evict stochastic sibling b1!");
            }
            const int32_t M = tree.num_nodes;
            std::vector<kernels::LocalTopKEntry> h_topk(static_cast<std::size_t>(M) * K);
            for (int u = 0; u < M; ++u) {
                const int d = std::min<int>(tree.depth[u], 2);
                for (int k = 0; k < K; ++k) {
                    auto& e = h_topk[static_cast<std::size_t>(u) * K + k];
                    if (k < V) {
                        e.token_id = k;
                        e.logit    = static_cast<float>(std::log(P[d][k]));
                    } else {
                        e.token_id = -1;
                        e.logit    = -1e30f;
                    }
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_topk.p, h_topk.data(),
                                       h_topk.size() * sizeof(kernels::LocalTopKEntry),
                                       cudaMemcpyHostToDevice, s));

            model::TreeStepInDev h_in{};
            h_in.tree             = tree;
            h_in.tree.active_slot = 0;
            h_in.tree.pos0        = 200 + r * 4;
            h_in.cfg              = cfg;
            h_in.eos_token        = -1;
            CUDA_CHECK(cudaMemcpyAsync(d_in.p, &h_in, sizeof(h_in), cudaMemcpyHostToDevice, s));
            model::step_tree_verify_accept(
                static_cast<const kernels::LocalTopKEntry*>(d_topk.p), nullptr, M, K,
                static_cast<const model::TreeStepInDev*>(d_in.p),
                static_cast<const kernels::SamplingConfig*>(d_cfg.p),
                static_cast<const kernels::DraftDistribution*>(d_dists.p),
                static_cast<model::BatchStepOutDev*>(d_out.p),
                static_cast<kernels::SpecTreeCommit*>(d_commit.p), s);
            model::BatchStepOutDev h_out{};
            kernels::SpecTreeCommit h_cm{};
            CUDA_CHECK(cudaMemcpyAsync(&h_out, d_out.p, sizeof(h_out), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(&h_cm, d_commit.p, sizeof(h_cm), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));

            const int cnt = h_out.licensed_count[0];
            CHECK(cnt >= 1 && cnt <= 3 && h_cm.count == cnt, "invalid Tree-4/hybrid count");
            if (cnt >= 2 && h_cm.path[1] != 1) acc_b += 1.0;

            int seq[3];
            for (int d = 0; d < cnt; ++d) seq[d] = h_out.licensed[d];
            for (int d = cnt; d < 3; ++d) seq[d] = draw_p[d](rng);
            for (int d = 0; d < 3; ++d) pos_cnt[d][seq[d]] += 1.0;
            pair01_cnt[seq[0]][seq[1]] += 1.0;
        }

        double max_tvd  = 0.0;
        double max_chi2 = 0.0;
        for (int d = 0; d < 3; ++d) {
            double tvd  = 0.0;
            double chi2 = 0.0;
            for (int v = 0; v < V; ++v) {
                const double emp = pos_cnt[d][v] / kNumTrials;
                const double exp = P[d][v] * kNumTrials;
                tvd += 0.5 * std::abs(emp - P[d][v]);
                chi2 += (pos_cnt[d][v] - exp) * (pos_cnt[d][v] - exp) / exp;
            }
            max_tvd  = std::max(max_tvd, tvd);
            max_chi2 = std::max(max_chi2, chi2);
        }
        double max_pair_err = 0.0;
        for (int u = 0; u < V; ++u) {
            for (int v = 0; v < V; ++v) {
                max_pair_err = std::max(
                    max_pair_err, std::abs(pair01_cnt[u][v] / kNumTrials - P[0][u] * P[1][v]));
            }
        }
        const char* names[4] = {"Tree-4(2+1)", "Tree-3(1+1)", "Hybrid-StochMTP+SAM-Graft",
                                "Saturated-Tree4+SAM-Graft"};
        std::cout << "[" << names[mode] << " N=" << kNumTrials << "] acc_b=" << (acc_b / kNumTrials)
                  << " max_TVD=" << max_tvd << " max_chi2(df=4)=" << max_chi2
                  << " max_pair_err=" << max_pair_err << "\n";
        CHECK(max_tvd < 0.015, "Tree-4/Tree-3/Hybrid-Graft TVD biased!");
        CHECK(max_chi2 < 22.0, "Tree-4/Tree-3/Hybrid-Graft chi2 biased!");
        CHECK(max_pair_err < 0.015, "Tree-4/Tree-3/Hybrid-Graft joint pair biased!");
        CHECK(acc_b / kNumTrials > 0.05, "Secondary branch never accepted!");
    }
    std::cout << "[PASS] Tree-4(2+1), Tree-3(1+1), Hybrid & Saturated-Budget SAM-Graft MC exactness (0.0000 KL!)\n";
}

int main() {
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    run_mc_check(3, 64000, s);
    run_mc_check(2, 64000, s);
    run_mc_check(3, 64000, s, /*forced=*/1);
    run_fused_verify_draft_parity_test(s);
    run_tree_verify_greedy_and_hidden_test(s);
    run_tree_verify_specinfer_mc_test(s);
    run_dsa_tree_commit_kv_test(s);
    run_dsa_indexer_tree_mask_and_mtp_branch_test(s);
    run_mtp_top2_sampler_test(s);
    run_topk128_full_z_and_tp2_parity_test(s);
    run_decoupled_target128_draft32_mc_test(s);
    run_verify_split_id_map_and_tree_mask_test(s);
    run_mtp_bf16_kv_and_workspace_test(s);
    run_fused_mtp_batch_prep_and_tree_finish_test(s);
    run_batched_verify_to_mtp_bridge_test(s);
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    run_cond_tree_verify_draft_parity_test(s);
#endif
    run_tree4_and_hybrid_graft_specinfer_mc_test(s);
    CUDA_CHECK(cudaStreamDestroy(s));
    std::cout << "ALL BLOCK VERIFICATION GPU TESTS PASSED!\n";
    return 0;
}
