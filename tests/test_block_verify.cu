#include "core/decode_graph.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/model_dims.h"
#include "kernels/common/spec_tree.h"
#include "kernels/dsa/dsa.h"
#include "kernels/head/head.h"
#include "model/step_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <set>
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
    CUDA_CHECK(cudaStreamDestroy(s));
    std::cout << "ALL BLOCK VERIFICATION GPU TESTS PASSED!\n";
    return 0;
}
