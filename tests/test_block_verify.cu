#include "core/decode_graph.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "model/step_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

int main() {
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    run_mc_check(3, 64000, s);
    run_mc_check(2, 64000, s);
    run_mc_check(3, 64000, s, /*forced=*/1);
    run_fused_verify_draft_parity_test(s);
    CUDA_CHECK(cudaStreamDestroy(s));
    std::cout << "ALL BLOCK VERIFICATION GPU TESTS PASSED!\n";
    return 0;
}
