// Wave 3 GDP & Tree-GDP Verification Suite:
//   1. Exact 0-ULP bit-exact parity for gdp_tree_verify_fused (2-kernel 96-CTA),
//      gdp_conv_tree_verify, gdp_tree_verify, and gdp_tree_fold across M=1, Tree-4(2+1),
//      Tree-5(2+2), Tree-6(3+2), Tree-7(3+3), balanced binary M=15 (3 checkpoints!), and
//      asymmetric M=16, TP=2 & TP=1, anchor0_in_place=false/true, BF16 & MXFP8 outputs, plus
//      CUDA Graph capture/replay.
//   2. Exact 0-ULP bit-exact parity for persistent L2-ring (with last-consumer discard.global.L2)
//      v_blk=2 gdp_prefill_fused and gdp_prefill_fused_packed (cold, warm in-place, odd T=33/513,
//      full T=4096, mid-pass rec+conv checkpoints, fused BF16/MXFP8 norm, and CUDA Graph
//      capture/replay) vs unfused WY.
//   3. Optional --bench mode with 64 MiB L2 cold-DRAM flush.

#include "core/device.h"
#include "kernels/common/spec_tree.h"
#include "kernels/gdp/gdp.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace chonkengine;
using namespace chonkengine::kernels;

namespace {

struct DevBuf {
    void* p         = nullptr;
    std::size_t n   = 0;
    DevBuf()        = default;
    explicit DevBuf(std::size_t bytes) : n(bytes) {
        if (bytes > 0) CUDA_CHECK(cudaMalloc(&p, bytes));
    }
    ~DevBuf() {
        if (p) cudaFree(p);
    }
    DevBuf(const DevBuf&)            = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void zero(cudaStream_t s = nullptr) const {
        if (p && n > 0) CUDA_CHECK(cudaMemsetAsync(p, 0, n, s));
    }
    template <class T>
    T* as() const {
        return static_cast<T*>(p);
    }
};

void check_cond(bool ok, const char* msg) {
    if (!ok) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

std::vector<__nv_bfloat16> rand_bf16(std::size_t n, std::mt19937& rng, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<__nv_bfloat16> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(dist(rng));
    return v;
}

std::vector<float> rand_f32(std::size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

bool vec_eq_u16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(__nv_bfloat16)) == 0;
}

bool vec_eq_f32_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

SpecTreeDesc make_binary_15() {
    SpecTreeDesc t;
    spec_tree_init_root(t, 100);
    t.num_nodes = 15;
    for (int u = 1; u < 15; ++u) {
        int p                       = (u - 1) / 2;
        t.tokens[u]                 = 100 + u;
        t.parent[u]                 = p;
        int ci                      = t.num_children[p]++;
        t.children[p][ci]           = u;
        t.child_is_point_mass[p][ci] = 1u;
    }
    spec_tree_finalize(t);
    return t;
}

SpecTreeDesc make_asym_16() {
    SpecTreeDesc t;
    spec_tree_init_root(t, 200);
    // Parent table for 16-node multi-branch tree (depth up to 5, multi-way splits):
    const int parents[16] = {-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 9, 13, 7};
    t.num_nodes           = 16;
    for (int u = 1; u < 16; ++u) {
        int p                        = parents[u];
        t.tokens[u]                  = 200 + u;
        t.parent[u]                  = p;
        int ci                       = t.num_children[p]++;
        t.children[p][ci]            = u;
        t.child_is_point_mass[p][ci] = 1u;
    }
    spec_tree_finalize(t);
    return t;
}

std::vector<SpecTreeDesc> build_test_trees() {
    std::vector<SpecTreeDesc> trees;
    {
        SpecTreeDesc t;
        spec_tree_init_root(t, 1);
        spec_tree_finalize(t);
        trees.push_back(t);  // M=1
    }
    const int32_t ba[3] = {10, 11, 12};
    const int32_t bb[3] = {20, 21, 22};
    trees.push_back(spec_tree_make_depth1_top2(1, ba, 2, bb, 1, true));  // Tree-4(2+1)
    trees.push_back(spec_tree_make_depth1_top2(1, ba, 2, bb, 2, true));  // Tree-5(2+2)
    trees.push_back(spec_tree_make_depth1_top2(1, ba, 3, bb, 2, true));  // Tree-6(3+2)
    trees.push_back(spec_tree_make_depth1_top2(1, ba, 3, bb, 3, true));  // Tree-7(3+3)
    trees.push_back(make_binary_15());                                    // M=15 (3 ckpts!)
    trees.push_back(make_asym_16());                                      // M=16
    return trees;
}

void test_tree_gdp_parity(std::int32_t tp, bool anchor0_in_place, bool out_mxfp8, cudaStream_t s) {
    const std::int32_t H     = gdp_dims::heads(tp);
    const std::int32_t C     = gdp_dims::conv_channels(tp);
    const std::int32_t ld    = gdp_dims::qkv_gate_ld(tp);
    const std::int32_t out_d = gdp_dims::out_dim(tp);
    const std::int32_t layer = 7;

    std::mt19937 rng(12345u + static_cast<unsigned>(tp * 100 + (anchor0_in_place ? 10 : 0) +
                                                    (out_mxfp8 ? 1 : 0)));

    const auto h_qg       = rand_bf16(static_cast<std::size_t>(kSpecTreeMaxNodes) * ld, rng, 0.7f);
    const auto h_conv_w   = rand_f32(static_cast<std::size_t>(C) * 4, rng, -0.5f, 0.5f);
    const auto h_g        = rand_f32(static_cast<std::size_t>(kSpecTreeMaxNodes) * H, rng, -1.5f, -0.05f);
    const auto h_beta     = rand_f32(static_cast<std::size_t>(kSpecTreeMaxNodes) * H * 3, rng, 0.05f, 0.95f);
    const auto h_onorm_w  = rand_f32(static_cast<std::size_t>(out_d), rng, 0.5f, 1.5f);
    const auto h_rec_init = rand_f32(gdp_dims::recurrent_layer_elems(tp), rng, -0.4f, 0.4f);
    const auto h_conv_init = rand_bf16(gdp_dims::conv_layer_elems(tp), rng, 0.5f);

    DevBuf d_qg(h_qg.size() * sizeof(__nv_bfloat16));
    DevBuf d_conv_w(h_conv_w.size() * sizeof(float));
    DevBuf d_g(h_g.size() * sizeof(float));
    DevBuf d_beta(h_beta.size() * sizeof(float));
    DevBuf d_onorm_w(h_onorm_w.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(d_qg.p, h_qg.data(), d_qg.n, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_conv_w.p, h_conv_w.data(), d_conv_w.n, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_g.p, h_g.data(), d_g.n, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_beta.p, h_beta.data(), d_beta.n, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_onorm_w.p, h_onorm_w.data(), d_onorm_w.n, cudaMemcpyHostToDevice, s));

    // Pool with 2 slots: slot 0 = tree under test, slot 1 = sequential reference.
    DevBuf d_pool_buf(gdp_state_pool_bytes(2, tp));
    d_pool_buf.zero(s);
    GdpStatePool pool = gdp_state_pool_bind(d_pool_buf.p, d_pool_buf.n, 2, tp);

    DevBuf d_rec_buf(gdp_records_bytes(tp, 1));
    d_rec_buf.zero(s);
    GdpRecords recs = gdp_records_bind(d_rec_buf.p, d_rec_buf.n, tp, 1);

    DevBuf d_ws(4u * 1024u * 1024u);
    DevBuf d_tree(sizeof(SpecTreeDesc));
    DevBuf d_commit(sizeof(SpecTreeCommit));
    DevBuf d_ctrl(sizeof(GdpStepControl));

    DevBuf d_out_bf16(static_cast<std::size_t>(kSpecTreeMaxNodes) * out_d * sizeof(__nv_bfloat16));
    DevBuf d_out_codes(static_cast<std::size_t>(kSpecTreeMaxNodes) * out_d);
    DevBuf d_out_scales(static_cast<std::size_t>(kSpecTreeMaxNodes) * (out_d / 32));
    DevBuf d_conv_tmp(static_cast<std::size_t>(kSpecTreeMaxNodes) * C * sizeof(__nv_bfloat16));
    DevBuf d_core_tmp(static_cast<std::size_t>(kSpecTreeMaxNodes) * out_d * sizeof(__nv_bfloat16));

    DevBuf d_ref_bf16(static_cast<std::size_t>(kSpecTreeMaxNodes) * out_d * sizeof(__nv_bfloat16));
    DevBuf d_ref_codes(static_cast<std::size_t>(kSpecTreeMaxNodes) * out_d);
    DevBuf d_ref_scales(static_cast<std::size_t>(kSpecTreeMaxNodes) * (out_d / 32));
    DevBuf d_ref_conv1(static_cast<std::size_t>(C) * sizeof(__nv_bfloat16));
    DevBuf d_ref_core1(static_cast<std::size_t>(out_d) * sizeof(__nv_bfloat16));

    auto reset_slot = [&](std::int32_t slot) {
        CUDA_CHECK(cudaMemcpyAsync(gdp_recurrent_state(pool, slot, layer), h_rec_init.data(),
                                   h_rec_init.size() * sizeof(float), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(gdp_conv_state(pool, slot, layer), h_conv_init.data(),
                                   h_conv_init.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, s));
    };

    const auto trees = build_test_trees();
    for (const auto& tree : trees) {
        const std::int32_t M = tree.num_nodes;
        SpecTreeDesc t_host  = tree;
        t_host.active_slot   = 0;
        CUDA_CHECK(cudaMemcpyAsync(d_tree.p, &t_host, sizeof(SpecTreeDesc), cudaMemcpyHostToDevice, s));

        // Build exact sequential reference for EVERY node u in [0, M) by replaying its ancestor path!
        std::vector<__nv_bfloat16> ref_bf16_all(static_cast<std::size_t>(M) * out_d);
        std::vector<std::uint8_t> ref_codes_all(static_cast<std::size_t>(M) * out_d);
        std::vector<std::uint8_t> ref_scales_all(static_cast<std::size_t>(M) * (out_d / 32));
        std::vector<std::vector<float>> ref_rec_after(M, std::vector<float>(h_rec_init.size()));
        std::vector<std::vector<__nv_bfloat16>> ref_conv_after(
            M, std::vector<__nv_bfloat16>(h_conv_init.size()));

        GdpStepControl h_ctrl{1, 1, 1, 0};
        CUDA_CHECK(cudaMemcpyAsync(d_ctrl.p, &h_ctrl, sizeof(h_ctrl), cudaMemcpyHostToDevice, s));
        for (int u = 0; u < M; ++u) {
            reset_slot(1);
            const int d = tree.depth[u];
            for (int k = 0; k <= d; ++k) {
                const int node = tree.ancestors[u][k];
                gdp_conv_decode(d_qg.as<__nv_bfloat16>() + static_cast<std::int64_t>(node) * ld,
                                d_conv_w.as<float>(), pool, layer, d_ctrl.as<GdpStepControl>(),
                                d_ref_conv1.as<__nv_bfloat16>(), s);
                gdp_recurrent_decode(d_ref_conv1.as<__nv_bfloat16>(),
                                     d_g.as<float>() + static_cast<std::int64_t>(node) * H,
                                     d_beta.as<float>() + static_cast<std::int64_t>(node) * H * 3,
                                     pool, layer, d_ctrl.as<GdpStepControl>(),
                                     d_ref_core1.as<__nv_bfloat16>(), s);
                if (k == d) {
                    if (out_mxfp8) {
                        gdp_out_norm_mxfp8(
                            d_ref_core1.as<__nv_bfloat16>(),
                            d_qg.as<__nv_bfloat16>() + static_cast<std::int64_t>(node) * ld, 1,
                            d_onorm_w.as<float>(),
                            d_ref_codes.as<std::uint8_t>() + static_cast<std::int64_t>(u) * out_d,
                            d_ref_scales.as<std::uint8_t>() +
                                static_cast<std::int64_t>(u) * (out_d / 32),
                            s, tp);
                    } else {
                        gdp_out_norm(
                            d_ref_core1.as<__nv_bfloat16>(),
                            d_qg.as<__nv_bfloat16>() + static_cast<std::int64_t>(node) * ld, 1,
                            d_onorm_w.as<float>(),
                            d_ref_bf16.as<__nv_bfloat16>() + static_cast<std::int64_t>(u) * out_d,
                            s, tp);
                    }
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(ref_rec_after[u].data(), gdp_recurrent_state(pool, 1, layer),
                                       h_rec_init.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(ref_conv_after[u].data(), gdp_conv_state(pool, 1, layer),
                                       h_conv_init.size() * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToHost, s));
        }
        if (out_mxfp8) {
            CUDA_CHECK(cudaMemcpyAsync(ref_codes_all.data(), d_ref_codes.p, ref_codes_all.size(),
                                       cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(ref_scales_all.data(), d_ref_scales.p, ref_scales_all.size(),
                                       cudaMemcpyDeviceToHost, s));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(ref_bf16_all.data(), d_ref_bf16.p,
                                       ref_bf16_all.size() * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToHost, s));
        }
        CUDA_CHECK(cudaStreamSynchronize(s));

        // 1A. Test gdp_tree_verify_fused!
        reset_slot(0);
        d_rec_buf.zero(s);
        d_out_bf16.zero(s);
        d_out_codes.zero(s);
        d_out_scales.zero(s);
        gdp_tree_verify_fused(
            d_qg.as<__nv_bfloat16>(), d_conv_w.as<float>(), d_g.as<float>(), d_beta.as<float>(),
            d_onorm_w.as<float>(), pool, layer, d_tree.as<SpecTreeDesc>(), recs, M,
            out_mxfp8 ? nullptr : d_out_bf16.as<__nv_bfloat16>(),
            out_mxfp8 ? d_out_codes.as<std::uint8_t>() : nullptr,
            out_mxfp8 ? d_out_scales.as<std::uint8_t>() : nullptr, s, nullptr, anchor0_in_place,
            d_ws.p, d_ws.n);

        std::vector<float> got_rec(h_rec_init.size());
        std::vector<__nv_bfloat16> got_conv(h_conv_init.size());
        CUDA_CHECK(cudaMemcpyAsync(got_rec.data(), gdp_recurrent_state(pool, 0, layer),
                                   got_rec.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(got_conv.data(), gdp_conv_state(pool, 0, layer),
                                   got_conv.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s));

        if (out_mxfp8) {
            std::vector<std::uint8_t> got_c(ref_codes_all.size());
            std::vector<std::uint8_t> got_s(ref_scales_all.size());
            CUDA_CHECK(cudaMemcpyAsync(got_c.data(), d_out_codes.p, got_c.size(),
                                       cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(got_s.data(), d_out_scales.p, got_s.size(),
                                       cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            check_cond(got_c == ref_codes_all, "gdp_tree_verify_fused MXFP8 codes not 0-ULP exact!");
            check_cond(got_s == ref_scales_all, "gdp_tree_verify_fused MXFP8 scales not 0-ULP exact!");
        } else {
            std::vector<__nv_bfloat16> got_b(ref_bf16_all.size());
            CUDA_CHECK(cudaMemcpyAsync(got_b.data(), d_out_bf16.p,
                                       got_b.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            check_cond(vec_eq_u16(got_b, ref_bf16_all),
                       "gdp_tree_verify_fused BF16 output not 0-ULP exact!");
        }

        if (anchor0_in_place) {
            check_cond(vec_eq_f32_bits(got_rec, ref_rec_after[0]),
                       "gdp_tree_verify_fused(anchor0) rec_state != root 0 state!");
            check_cond(vec_eq_u16(got_conv, ref_conv_after[0]),
                       "gdp_tree_verify_fused(anchor0) conv_state != root 0 state!");
        } else {
            check_cond(vec_eq_f32_bits(got_rec, h_rec_init),
                       "gdp_tree_verify_fused mutated rec_state when !anchor0!");
            check_cond(vec_eq_u16(got_conv, h_conv_init),
                       "gdp_tree_verify_fused mutated conv_state when !anchor0!");
        }

        // 1B. Test gdp_tree_fold for EVERY node u in [0, M) (including count == 1!).
        for (int u = 0; u < M; ++u) {
            if (anchor0_in_place) {
                CUDA_CHECK(cudaMemcpyAsync(gdp_recurrent_state(pool, 0, layer),
                                           ref_rec_after[0].data(),
                                           h_rec_init.size() * sizeof(float), cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(gdp_conv_state(pool, 0, layer),
                                           ref_conv_after[0].data(),
                                           h_conv_init.size() * sizeof(__nv_bfloat16),
                                           cudaMemcpyHostToDevice, s));
            } else {
                reset_slot(0);
            }
            SpecTreeCommit cm{};
            cm.count       = tree.depth[u] + 1;
            cm.active_slot = 0;
            for (int k = 0; k < cm.count; ++k) cm.path[k] = tree.ancestors[u][k];
            CUDA_CHECK(cudaMemcpyAsync(d_commit.p, &cm, sizeof(cm), cudaMemcpyHostToDevice, s));
            gdp_tree_fold(pool, recs, d_commit.as<SpecTreeCommit>(), s, nullptr, anchor0_in_place);
            CUDA_CHECK(cudaMemcpyAsync(got_rec.data(), gdp_recurrent_state(pool, 0, layer),
                                       got_rec.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(got_conv.data(), gdp_conv_state(pool, 0, layer),
                                       got_conv.size() * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            check_cond(vec_eq_f32_bits(got_rec, ref_rec_after[u]),
                       "gdp_tree_fold rec_state not 0-ULP exact!");
            check_cond(vec_eq_u16(got_conv, ref_conv_after[u]),
                       "gdp_tree_fold conv_state not 0-ULP exact!");
        }

        // 1C. Also test standalone gdp_conv_tree_verify + gdp_tree_verify (upgraded vec4 + 128t).
        if (!out_mxfp8) {
            reset_slot(0);
            d_rec_buf.zero(s);
            gdp_conv_tree_verify(d_qg.as<__nv_bfloat16>(), d_conv_w.as<float>(), pool, layer,
                                 d_tree.as<SpecTreeDesc>(), recs, d_conv_tmp.as<__nv_bfloat16>(), s,
                                 nullptr, anchor0_in_place);
            gdp_tree_verify(d_conv_tmp.as<__nv_bfloat16>(), d_g.as<float>(), d_beta.as<float>(),
                            pool, layer, d_tree.as<SpecTreeDesc>(), recs,
                            d_core_tmp.as<__nv_bfloat16>(), s, nullptr, anchor0_in_place);
            gdp_out_norm(d_core_tmp.as<__nv_bfloat16>(), d_qg.as<__nv_bfloat16>(), M,
                         d_onorm_w.as<float>(), d_out_bf16.as<__nv_bfloat16>(), s, tp);
            std::vector<__nv_bfloat16> got_b(ref_bf16_all.size());
            CUDA_CHECK(cudaMemcpyAsync(got_b.data(), d_out_bf16.p,
                                       got_b.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            check_cond(vec_eq_u16(got_b, ref_bf16_all),
                       "standalone gdp_conv_tree_verify + gdp_tree_verify not 0-ULP exact!");
        }
    }

    // 1D. CUDA Graph capture + 3x replay for Tree-7(3+3) with anchor0_in_place!
    if (anchor0_in_place && out_mxfp8) {
        const int32_t ba[3] = {10, 11, 12};
        const int32_t bb[3] = {20, 21, 22};
        SpecTreeDesc t7     = spec_tree_make_depth1_top2(1, ba, 3, bb, 3, true);
        t7.active_slot      = 0;
        CUDA_CHECK(cudaMemcpyAsync(d_tree.p, &t7, sizeof(t7), cudaMemcpyHostToDevice, s));
        SpecTreeCommit cm{};
        cm.count       = 4;
        cm.active_slot = 0;
        for (int k = 0; k < 4; ++k) cm.path[k] = t7.ancestors[3][k];
        CUDA_CHECK(cudaMemcpyAsync(d_commit.p, &cm, sizeof(cm), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaStreamSynchronize(s));

        cudaGraph_t graph      = nullptr;
        cudaGraphExec_t gexec  = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        gdp_tree_verify_fused(d_qg.as<__nv_bfloat16>(), d_conv_w.as<float>(), d_g.as<float>(),
                              d_beta.as<float>(), d_onorm_w.as<float>(), pool, layer,
                              d_tree.as<SpecTreeDesc>(), recs, t7.num_nodes, nullptr,
                              d_out_codes.as<std::uint8_t>(), d_out_scales.as<std::uint8_t>(), s,
                              nullptr, true, d_ws.p, d_ws.n);
        gdp_tree_fold(pool, recs, d_commit.as<SpecTreeCommit>(), s, nullptr, true);
        CUDA_CHECK(cudaStreamEndCapture(s, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

        // Compare 3 back-to-back graph replays vs 3 eager runs from identical initial state.
        reset_slot(0);
        for (int r = 0; r < 3; ++r) CUDA_CHECK(cudaGraphLaunch(gexec, s));
        std::vector<float> rec_graph(h_rec_init.size());
        std::vector<__nv_bfloat16> conv_graph(h_conv_init.size());
        std::vector<std::uint8_t> c_graph(static_cast<std::size_t>(t7.num_nodes) * out_d);
        CUDA_CHECK(cudaMemcpyAsync(rec_graph.data(), gdp_recurrent_state(pool, 0, layer),
                                   rec_graph.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(conv_graph.data(), gdp_conv_state(pool, 0, layer),
                                   conv_graph.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(c_graph.data(), d_out_codes.p, c_graph.size(),
                                   cudaMemcpyDeviceToHost, s));

        reset_slot(0);
        for (int r = 0; r < 3; ++r) {
            gdp_tree_verify_fused(d_qg.as<__nv_bfloat16>(), d_conv_w.as<float>(), d_g.as<float>(),
                                  d_beta.as<float>(), d_onorm_w.as<float>(), pool, layer,
                                  d_tree.as<SpecTreeDesc>(), recs, t7.num_nodes, nullptr,
                                  d_ref_codes.as<std::uint8_t>(), d_ref_scales.as<std::uint8_t>(), s,
                                  nullptr, true, d_ws.p, d_ws.n);
            gdp_tree_fold(pool, recs, d_commit.as<SpecTreeCommit>(), s, nullptr, true);
        }
        std::vector<float> rec_eager(h_rec_init.size());
        std::vector<__nv_bfloat16> conv_eager(h_conv_init.size());
        std::vector<std::uint8_t> c_eager(c_graph.size());
        CUDA_CHECK(cudaMemcpyAsync(rec_eager.data(), gdp_recurrent_state(pool, 0, layer),
                                   rec_eager.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(conv_eager.data(), gdp_conv_state(pool, 0, layer),
                                   conv_eager.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(c_eager.data(), d_ref_codes.p, c_eager.size(),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaGraphExecDestroy(gexec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        check_cond(vec_eq_f32_bits(rec_graph, rec_eager),
                   "Tree-GDP CUDA Graph 3x replay rec_state mismatch!");
        check_cond(vec_eq_u16(conv_graph, conv_eager),
                   "Tree-GDP CUDA Graph 3x replay conv_state mismatch!");
        check_cond(c_graph == c_eager, "Tree-GDP CUDA Graph 3x replay MXFP8 codes mismatch!");
    }

    std::cout << "[PASS] Tree-GDP 0-ULP parity (tp=" << tp
              << " anchor0=" << (anchor0_in_place ? "1" : "0")
              << " mxfp8=" << (out_mxfp8 ? "1" : "0") << ", 7 trees M=1..16 + fold + graph)\n";
}

void test_prefill_ring_and_vblk2(std::int32_t tp, cudaStream_t s) {
    const std::int32_t H     = gdp_dims::heads(tp);
    const std::int32_t C     = gdp_dims::conv_channels(tp);
    const std::int32_t ld    = gdp_dims::qkv_gate_ld(tp);
    const std::int32_t out_d = gdp_dims::out_dim(tp);
    const std::int32_t max_T = 4096;

    std::mt19937 rng(777u + static_cast<unsigned>(tp));
    const auto h_qg       = rand_bf16(static_cast<std::size_t>(max_T) * ld, rng, 0.5f);
    const auto h_conv_w   = rand_f32(static_cast<std::size_t>(C) * 4, rng, -0.4f, 0.4f);
    const auto h_g        = rand_f32(static_cast<std::size_t>(max_T) * H, rng, -1.2f, -0.02f);
    const auto h_beta     = rand_f32(static_cast<std::size_t>(max_T) * H * 3, rng, 0.05f, 0.9f);
    const auto h_onorm_w  = rand_f32(static_cast<std::size_t>(out_d), rng, 0.5f, 1.5f);
    const auto h_rec_init = rand_f32(gdp_dims::recurrent_layer_elems(tp), rng, -0.3f, 0.3f);
    const auto h_conv_init = rand_bf16(gdp_dims::conv_layer_elems(tp), rng, 0.4f);

    DevBuf d_qg(h_qg.size() * sizeof(__nv_bfloat16));
    DevBuf d_conv_w(h_conv_w.size() * sizeof(float));
    DevBuf d_g(h_g.size() * sizeof(float));
    DevBuf d_beta(h_beta.size() * sizeof(float));
    DevBuf d_onorm_w(h_onorm_w.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(d_qg.p, h_qg.data(), d_qg.n, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_conv_w.p, h_conv_w.data(), d_conv_w.n, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_g.p, h_g.data(), d_g.n, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_beta.p, h_beta.data(), d_beta.n, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_onorm_w.p, h_onorm_w.data(), d_onorm_w.n, cudaMemcpyHostToDevice, s));

    DevBuf d_ws(32u * 1024u * 1024u);
    DevBuf d_conv_out(static_cast<std::size_t>(max_T) * C * sizeof(__nv_bfloat16));
    DevBuf d_core_ref(static_cast<std::size_t>(max_T) * out_d * sizeof(__nv_bfloat16));
    DevBuf d_core_got(static_cast<std::size_t>(max_T) * out_d * sizeof(__nv_bfloat16));
    DevBuf d_codes_ref(static_cast<std::size_t>(max_T) * out_d);
    DevBuf d_scales_ref(static_cast<std::size_t>(max_T) * (out_d / 32));
    DevBuf d_codes_got(static_cast<std::size_t>(max_T) * out_d);
    DevBuf d_scales_got(static_cast<std::size_t>(max_T) * (out_d / 32));

    DevBuf d_rec_ref(h_rec_init.size() * sizeof(float));
    DevBuf d_conv_ref(h_conv_init.size() * sizeof(__nv_bfloat16));
    DevBuf d_rec_got(h_rec_init.size() * sizeof(float));
    DevBuf d_conv_got(h_conv_init.size() * sizeof(__nv_bfloat16));
    DevBuf d_mid_rec(h_rec_init.size() * sizeof(__nv_bfloat16));
    DevBuf d_mid_conv(h_conv_init.size() * sizeof(__nv_bfloat16));

    const int lengths[5] = {33, 270, 513, 1024, (tp == 2) ? 4096 : 1024};
    for (int ci = 0; ci < 5; ++ci) {
        const std::int32_t T   = lengths[ci];
        const bool warm_inplace = (ci % 2 == 1);
        const std::int32_t mid = (T >= 128) ? ((T / 2) & ~15) : 0;

        if (warm_inplace) {
            CUDA_CHECK(cudaMemcpyAsync(d_rec_ref.p, h_rec_init.data(), d_rec_ref.n,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_conv_ref.p, h_conv_init.data(), d_conv_ref.n,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_rec_got.p, h_rec_init.data(), d_rec_got.n,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_conv_got.p, h_conv_init.data(), d_conv_got.n,
                                       cudaMemcpyHostToDevice, s));
        } else {
            d_rec_ref.zero(s);
            d_conv_ref.zero(s);
            d_rec_got.zero(s);
            d_conv_got.zero(s);
        }

        // Reference: unfused gdp_conv_prefill + gdp_recurrent_prefill + gdp_out_norm_mxfp8.
        gdp_conv_prefill(d_qg.as<__nv_bfloat16>(), d_conv_w.as<float>(),
                         warm_inplace ? d_conv_ref.as<__nv_bfloat16>() : nullptr,
                         d_conv_ref.as<__nv_bfloat16>(), d_conv_out.as<__nv_bfloat16>(), T, s, tp);
        gdp_recurrent_prefill(d_conv_out.as<__nv_bfloat16>(), d_g.as<float>(), d_beta.as<float>(),
                              warm_inplace ? d_rec_ref.as<float>() : nullptr,
                              d_rec_ref.as<float>(), d_core_ref.as<__nv_bfloat16>(), T, s, tp,
                              d_ws.p, d_ws.n);
        gdp_out_norm_mxfp8(d_core_ref.as<__nv_bfloat16>(), d_qg.as<__nv_bfloat16>(), T,
                           d_onorm_w.as<float>(), d_codes_ref.as<std::uint8_t>(),
                           d_scales_ref.as<std::uint8_t>(), s, tp);

        // Under test: persistent L2 ring v_blk=2 gdp_prefill_fused with fused MXFP8 norm + mid ckpt!
        GdpPrefillFusedNorm fnorm{};
        fnorm.o_norm_w      = d_onorm_w.as<float>();
        fnorm.out_mx_codes  = d_codes_got.as<std::uint8_t>();
        fnorm.out_mx_scales = d_scales_got.as<std::uint8_t>();

        GdpMidPassCheckpoint mckpt{};
        if (mid > 0) {
            mckpt.save_offset   = mid;
            mckpt.rec_bf16_out  = d_mid_rec.as<__nv_bfloat16>();
            mckpt.conv_bf16_out = d_mid_conv.as<__nv_bfloat16>();
        }
        gdp_prefill_fused(d_qg.as<__nv_bfloat16>(), d_conv_w.as<float>(), d_g.as<float>(),
                          d_beta.as<float>(),
                          warm_inplace ? d_conv_got.as<__nv_bfloat16>() : nullptr,
                          d_conv_got.as<__nv_bfloat16>(),
                          warm_inplace ? d_rec_got.as<float>() : nullptr, d_rec_got.as<float>(),
                          d_core_got.as<__nv_bfloat16>(), T, s, tp, d_ws.p, d_ws.n, nullptr, &fnorm,
                          (mid > 0) ? &mckpt : nullptr);

        std::vector<__nv_bfloat16> core_r(static_cast<std::size_t>(T) * out_d);
        std::vector<__nv_bfloat16> core_g(core_r.size());
        std::vector<std::uint8_t> cr(static_cast<std::size_t>(T) * out_d);
        std::vector<std::uint8_t> cg(cr.size());
        std::vector<std::uint8_t> sr(static_cast<std::size_t>(T) * (out_d / 32));
        std::vector<std::uint8_t> sg(sr.size());
        std::vector<float> rr(h_rec_init.size()), rg(h_rec_init.size());
        std::vector<__nv_bfloat16> cvr(h_conv_init.size()), cvg(h_conv_init.size());

        CUDA_CHECK(cudaMemcpyAsync(core_r.data(), d_core_ref.p, core_r.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(core_g.data(), d_core_got.p, core_g.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(cr.data(), d_codes_ref.p, cr.size(), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(cg.data(), d_codes_got.p, cg.size(), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(sr.data(), d_scales_ref.p, sr.size(), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(sg.data(), d_scales_got.p, sg.size(), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(rr.data(), d_rec_ref.p, rr.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(rg.data(), d_rec_got.p, rg.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(cvr.data(), d_conv_ref.p, cvr.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(cvg.data(), d_conv_got.p, cvg.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));

        check_cond(vec_eq_u16(core_r, core_g), "gdp_prefill_fused core_out != unfused WY!");
        check_cond(cr == cg, "gdp_prefill_fused fused MXFP8 codes != unfused!");
        check_cond(sr == sg, "gdp_prefill_fused fused MXFP8 scales != unfused!");
        check_cond(vec_eq_f32_bits(rr, rg), "gdp_prefill_fused rec_state != unfused WY!");
        check_cond(vec_eq_u16(cvr, cvg), "gdp_prefill_fused conv_state != unfused!");

        // Verify mid-pass checkpoint matches stopping prefill at `mid`!
        if (mid > 0) {
            if (warm_inplace) {
                CUDA_CHECK(cudaMemcpyAsync(d_rec_ref.p, h_rec_init.data(), d_rec_ref.n,
                                           cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(d_conv_ref.p, h_conv_init.data(), d_conv_ref.n,
                                           cudaMemcpyHostToDevice, s));
            }
            gdp_conv_prefill(d_qg.as<__nv_bfloat16>(), d_conv_w.as<float>(),
                             warm_inplace ? d_conv_ref.as<__nv_bfloat16>() : nullptr,
                             d_conv_ref.as<__nv_bfloat16>(), d_conv_out.as<__nv_bfloat16>(), mid, s,
                             tp);
            gdp_recurrent_prefill(d_conv_out.as<__nv_bfloat16>(), d_g.as<float>(),
                                  d_beta.as<float>(),
                                  warm_inplace ? d_rec_ref.as<float>() : nullptr,
                                  d_rec_ref.as<float>(), d_core_ref.as<__nv_bfloat16>(), mid, s, tp,
                                  d_ws.p, d_ws.n);
            std::vector<float> mid_rr(h_rec_init.size());
            std::vector<__nv_bfloat16> mid_rr_bf(h_rec_init.size()), mid_rg_bf(h_rec_init.size());
            std::vector<__nv_bfloat16> mid_cr(h_conv_init.size()), mid_cg(h_conv_init.size());
            CUDA_CHECK(cudaMemcpyAsync(mid_rr.data(), d_rec_ref.p, mid_rr.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(mid_rg_bf.data(), d_mid_rec.p,
                                       mid_rg_bf.size() * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(mid_cr.data(), d_conv_ref.p,
                                       mid_cr.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(mid_cg.data(), d_mid_conv.p,
                                       mid_cg.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            for (std::size_t i = 0; i < mid_rr.size(); ++i) {
                mid_rr_bf[i] = __float2bfloat16_rn(mid_rr[i]);
            }
            check_cond(vec_eq_u16(mid_rr_bf, mid_rg_bf),
                       "gdp_prefill_fused mid_ckpt rec_bf16 not 0-ULP exact!");
            check_cond(vec_eq_u16(mid_cr, mid_cg),
                       "gdp_prefill_fused mid_ckpt conv_bf16 not 0-ULP exact!");
        }
    }

    // CUDA Graph capture + 2x replay of 2 consecutive ring prefill calls (TP=2)!
    if (tp == 2) {
        const std::int32_t Tg = 512;
        cudaGraph_t graph     = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        gdp_prefill_fused(d_qg.as<__nv_bfloat16>(), d_conv_w.as<float>(), d_g.as<float>(),
                          d_beta.as<float>(), nullptr, d_conv_got.as<__nv_bfloat16>(), nullptr,
                          d_rec_got.as<float>(), d_core_got.as<__nv_bfloat16>(), Tg, s, tp, d_ws.p,
                          d_ws.n);
        gdp_prefill_fused(d_qg.as<__nv_bfloat16>() + static_cast<std::int64_t>(Tg) * ld,
                          d_conv_w.as<float>(), d_g.as<float>() + static_cast<std::int64_t>(Tg) * H,
                          d_beta.as<float>() + static_cast<std::int64_t>(Tg) * H * 3,
                          d_conv_got.as<__nv_bfloat16>(), d_conv_got.as<__nv_bfloat16>(),
                          d_rec_got.as<float>(), d_rec_got.as<float>(),
                          d_core_got.as<__nv_bfloat16>() + static_cast<std::int64_t>(Tg) * out_d,
                          Tg, s, tp, d_ws.p, d_ws.n);
        CUDA_CHECK(cudaStreamEndCapture(s, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

        CUDA_CHECK(cudaGraphLaunch(gexec, s));
        CUDA_CHECK(cudaGraphLaunch(gexec, s));
        std::vector<__nv_bfloat16> g_core(static_cast<std::size_t>(2 * Tg) * out_d);
        std::vector<float> g_rec(h_rec_init.size());
        CUDA_CHECK(cudaMemcpyAsync(g_core.data(), d_core_got.p,
                                   g_core.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(g_rec.data(), d_rec_got.p, g_rec.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, s));

        gdp_conv_prefill(d_qg.as<__nv_bfloat16>(), d_conv_w.as<float>(), nullptr,
                         d_conv_ref.as<__nv_bfloat16>(), d_conv_out.as<__nv_bfloat16>(), 2 * Tg, s,
                         tp);
        gdp_recurrent_prefill(d_conv_out.as<__nv_bfloat16>(), d_g.as<float>(), d_beta.as<float>(),
                              nullptr, d_rec_ref.as<float>(), d_core_ref.as<__nv_bfloat16>(),
                              2 * Tg, s, tp, d_ws.p, d_ws.n);
        std::vector<__nv_bfloat16> r_core(g_core.size());
        std::vector<float> r_rec(g_rec.size());
        CUDA_CHECK(cudaMemcpyAsync(r_core.data(), d_core_ref.p,
                                   r_core.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(r_rec.data(), d_rec_ref.p, r_rec.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaGraphExecDestroy(gexec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        check_cond(vec_eq_u16(g_core, r_core), "Ring prefill CUDA Graph core_out mismatch!");
        check_cond(vec_eq_f32_bits(g_rec, r_rec), "Ring prefill CUDA Graph rec_state mismatch!");
    }

    // Packed multi-sequence v_blk=2 parity!
    {
        DevBuf d_pool_buf(gdp_state_pool_bytes(3, tp));
        d_pool_buf.zero(s);
        GdpStatePool pool = gdp_state_pool_bind(d_pool_buf.p, d_pool_buf.n, 3, tp);
        CUDA_CHECK(cudaMemcpyAsync(gdp_recurrent_state(pool, 1, 3), h_rec_init.data(),
                                   h_rec_init.size() * sizeof(float), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(gdp_conv_state(pool, 1, 3), h_conv_init.data(),
                                   h_conv_init.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, s));

        GdpPackedSeqTable tbl{};
        tbl.num_seqs = 3;
        tbl.seqs[0]  = {0, 300, 0, 1, 0, -1};
        tbl.seqs[1]  = {300, 145, 1, 0, 0, -1};
        tbl.seqs[2]  = {445, 64, 2, 1, 0, -1};
        const std::int32_t tot = 509;

        gdp_prefill_fused_packed(d_qg.as<__nv_bfloat16>(), d_conv_w.as<float>(), d_g.as<float>(),
                                 d_beta.as<float>(), pool, 3, tbl, d_core_got.as<__nv_bfloat16>(), s,
                                 d_ws.p, d_ws.n);

        // Compare each sequence against single-seq gdp_prefill_fused!
        for (int i = 0; i < 3; ++i) {
            const auto& d = tbl.seqs[i];
            if (!d.cold_start) {
                CUDA_CHECK(cudaMemcpyAsync(d_rec_ref.p, h_rec_init.data(), d_rec_ref.n,
                                           cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(d_conv_ref.p, h_conv_init.data(), d_conv_ref.n,
                                           cudaMemcpyHostToDevice, s));
            }
            gdp_prefill_fused(d_qg.as<__nv_bfloat16>() + static_cast<std::int64_t>(d.offset) * ld,
                              d_conv_w.as<float>(),
                              d_g.as<float>() + static_cast<std::int64_t>(d.offset) * H,
                              d_beta.as<float>() + static_cast<std::int64_t>(d.offset) * H * 3,
                              d.cold_start ? nullptr : d_conv_ref.as<__nv_bfloat16>(),
                              d_conv_ref.as<__nv_bfloat16>(),
                              d.cold_start ? nullptr : d_rec_ref.as<float>(), d_rec_ref.as<float>(),
                              d_core_ref.as<__nv_bfloat16>() +
                                  static_cast<std::int64_t>(d.offset) * out_d,
                              d.length, s, tp, d_ws.p, d_ws.n);
            std::vector<float> rr(h_rec_init.size()), rg(h_rec_init.size());
            std::vector<__nv_bfloat16> cr(h_conv_init.size()), cg(h_conv_init.size());
            CUDA_CHECK(cudaMemcpyAsync(rr.data(), d_rec_ref.p, rr.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(rg.data(), gdp_recurrent_state(pool, d.active_slot, 3),
                                       rg.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(cr.data(), d_conv_ref.p, cr.size() * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(cg.data(), gdp_conv_state(pool, d.active_slot, 3),
                                       cg.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            check_cond(vec_eq_f32_bits(rr, rg), "packed v_blk=2 rec_state mismatch!");
            check_cond(vec_eq_u16(cr, cg), "packed v_blk=2 conv_state mismatch!");
        }
        std::vector<__nv_bfloat16> cr(static_cast<std::size_t>(tot) * out_d), cg(cr.size());
        CUDA_CHECK(cudaMemcpyAsync(cr.data(), d_core_ref.p, cr.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(cg.data(), d_core_got.p, cg.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        check_cond(vec_eq_u16(cr, cg), "packed v_blk=2 core_out mismatch!");
    }

    std::cout << "[PASS] Prefill L2-ring + v_blk=2 0-ULP parity (tp=" << tp
              << ", T=33/270/513/1024" << (tp == 2 ? "/4096" : "")
              << ", mid-ckpt + fused MXFP8 norm + packed + graph)\n";
}

void run_cold_bench(cudaStream_t s) {
    const std::int32_t tp    = 2;
    const std::int32_t H     = gdp_dims::heads(tp);
    const std::int32_t C     = gdp_dims::conv_channels(tp);
    const std::int32_t ld    = gdp_dims::qkv_gate_ld(tp);
    const std::int32_t out_d = gdp_dims::out_dim(tp);
    const std::int32_t T     = 4096;

    DevBuf d_flush(64u * 1024u * 1024u);
    DevBuf d_qg(static_cast<std::size_t>(T) * ld * sizeof(__nv_bfloat16));
    DevBuf d_cw(static_cast<std::size_t>(C) * 4 * sizeof(float));
    DevBuf d_g(static_cast<std::size_t>(T) * H * sizeof(float));
    DevBuf d_b(static_cast<std::size_t>(T) * H * 3 * sizeof(float));
    DevBuf d_onw(static_cast<std::size_t>(out_d) * sizeof(float));
    DevBuf d_core(static_cast<std::size_t>(T) * out_d * sizeof(__nv_bfloat16));
    DevBuf d_codes(static_cast<std::size_t>(T) * out_d);
    DevBuf d_scales(static_cast<std::size_t>(T) * (out_d / 32));
    DevBuf d_ws(32u * 1024u * 1024u);
    DevBuf d_pool_buf(gdp_state_pool_bytes(1, tp));
    DevBuf d_rec_buf(gdp_records_bytes(tp, 1));
    d_qg.zero(s);
    d_cw.zero(s);
    d_g.zero(s);
    d_b.zero(s);
    d_onw.zero(s);
    d_pool_buf.zero(s);
    d_rec_buf.zero(s);
    GdpStatePool pool = gdp_state_pool_bind(d_pool_buf.p, d_pool_buf.n, 1, tp);
    GdpRecords recs   = gdp_records_bind(d_rec_buf.p, d_rec_buf.n, tp, 1);

    auto measure_us = [&](int iters, auto&& fn) {
        for (int i = 0; i < 3; ++i) fn();
        CUDA_CHECK(cudaStreamSynchronize(s));
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        double sum_ms = 0.0;
        for (int i = 0; i < iters; ++i) {
            CUDA_CHECK(cudaMemsetAsync(d_flush.p, i & 255, d_flush.n, s));
            CUDA_CHECK(cudaEventRecord(e0, s));
            fn();
            CUDA_CHECK(cudaEventRecord(e1, s));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            sum_ms += ms;
        }
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        return (sum_ms / iters) * 1000.0;
    };

    // Tree-4(2+1) & Tree-7(3+3) x32 layers (cold L2).
    const int32_t ba[3] = {10, 11, 12};
    const int32_t bb[3] = {20, 21, 22};
    DevBuf d_t4(sizeof(SpecTreeDesc)), d_t7(sizeof(SpecTreeDesc)), d_cm(sizeof(SpecTreeCommit));
    SpecTreeDesc t4 = spec_tree_make_depth1_top2(1, ba, 2, bb, 1, true);
    SpecTreeDesc t7 = spec_tree_make_depth1_top2(1, ba, 3, bb, 3, true);
    SpecTreeCommit cm{};
    cm.count = 3;
    cm.path[0] = 0; cm.path[1] = 1; cm.path[2] = 2;
    CUDA_CHECK(cudaMemcpyAsync(d_t4.p, &t4, sizeof(t4), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_t7.p, &t7, sizeof(t7), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_cm.p, &cm, sizeof(cm), cudaMemcpyHostToDevice, s));

    const double tree4_x32 = measure_us(20, [&] {
        for (int l = 0; l < 32; ++l) {
            gdp_tree_verify_fused(d_qg.as<__nv_bfloat16>(), d_cw.as<float>(), d_g.as<float>(),
                                  d_b.as<float>(), d_onw.as<float>(), pool, l,
                                  d_t4.as<SpecTreeDesc>(), recs, 4, nullptr,
                                  d_codes.as<std::uint8_t>(), d_scales.as<std::uint8_t>(), s,
                                  nullptr, true, d_ws.p, d_ws.n);
        }
    });
    const double tree7_x32 = measure_us(20, [&] {
        for (int l = 0; l < 32; ++l) {
            gdp_tree_verify_fused(d_qg.as<__nv_bfloat16>(), d_cw.as<float>(), d_g.as<float>(),
                                  d_b.as<float>(), d_onw.as<float>(), pool, l,
                                  d_t7.as<SpecTreeDesc>(), recs, 7, nullptr,
                                  d_codes.as<std::uint8_t>(), d_scales.as<std::uint8_t>(), s,
                                  nullptr, true, d_ws.p, d_ws.n);
        }
    });
    const double fold_a0 = measure_us(20, [&] {
        gdp_tree_fold(pool, recs, d_cm.as<SpecTreeCommit>(), s, nullptr, true);
    });

    GdpPrefillFusedNorm fnorm{};
    fnorm.o_norm_w      = d_onw.as<float>();
    fnorm.out_mx_codes  = d_codes.as<std::uint8_t>();
    fnorm.out_mx_scales = d_scales.as<std::uint8_t>();
    const double prefill_4k_x32 = measure_us(5, [&] {
        for (int l = 0; l < 32; ++l) {
            gdp_prefill_fused(d_qg.as<__nv_bfloat16>(), d_cw.as<float>(), d_g.as<float>(),
                              d_b.as<float>(), nullptr, gdp_conv_state(pool, 0, l), nullptr,
                              gdp_recurrent_state(pool, 0, l), d_core.as<__nv_bfloat16>(), T, s, tp,
                              d_ws.p, d_ws.n, nullptr, &fnorm);
        }
    });

    DevBuf d_xbf(static_cast<std::size_t>(T) * dims::kHidden * sizeof(__nv_bfloat16));
    DevBuf d_wdb(static_cast<std::size_t>(4 * H) * dims::kHidden * sizeof(__nv_bfloat16));
    DevBuf d_al(static_cast<std::size_t>(H) * sizeof(float));
    DevBuf d_dt(static_cast<std::size_t>(H) * sizeof(float));
    d_xbf.zero(s); d_wdb.zero(s); d_al.zero(s); d_dt.zero(s);
    const double db_bf16_x32 = measure_us(10, [&] {
        for (int l = 0; l < 32; ++l) {
            gdp_decay_beta_gating_prefill(d_xbf.as<__nv_bfloat16>(), d_wdb.as<__nv_bfloat16>(),
                                          d_al.as<float>(), d_dt.as<float>(), d_g.as<float>(),
                                          d_b.as<float>(), T, dims::kHidden, s, tp);
        }
    });

    std::printf("\n[BENCH Cold-DRAM TP=2 x32 layers]\n");
    std::printf("  Tree-4(2+1) fused x32 : %7.1f us (%5.3f ms)\n", tree4_x32, tree4_x32 * 1e-3);
    std::printf("  Tree-7(3+3) fused x32 : %7.1f us (%5.3f ms)\n", tree7_x32, tree7_x32 * 1e-3);
    std::printf("  Tree-fold(a0, L=3)    : %7.1f us (%5.3f ms)\n", fold_a0, fold_a0 * 1e-3);
    std::printf("  Prefill 4K fused x32  : %7.1f us (%5.3f ms)\n", prefill_4k_x32,
                prefill_4k_x32 * 1e-3);
    std::printf("  02b BF16   4K x32     : %7.1f us (%5.3f ms)\n", db_bf16_x32, db_bf16_x32 * 1e-3);
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") bench = true;
    }

    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));

    for (std::int32_t tp : {2, 1}) {
        for (bool anchor0 : {false, true}) {
            for (bool mxfp8 : {false, true}) {
                test_tree_gdp_parity(tp, anchor0, mxfp8, s);
            }
        }
    }

    test_prefill_ring_and_vblk2(2, s);
    test_prefill_ring_and_vblk2(1, s);

    if (bench) run_cold_bench(s);

    CUDA_CHECK(cudaStreamDestroy(s));
    std::cout << "\nALL WAVE 3 GDP TESTS PASSED!\n";
    return 0;
}
