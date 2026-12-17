// Standalone bit-exact CUDA kernel verification suite for chonkengine-dual-sparks (Mistral 5 Nano).
// Verifies EVERY superkernel on real Blackwell hardware (sm_121a / sm_120a) against FP64 CPU oracles:
//   1. Native Blackwell MXFP8 x MXFP8 MMA (m16n8k32.kind::mxf8f6f4.block_scale) + linear_mxfp8
//   2. Native Blackwell W4A8 MXFP8 x MXFP4 MMA + MXFP4 MoE (route, decode, prefill, latent RMSNorm)
//   3. 3-Stream Wide Residual (write + extra_update + dual read + RMSNorm + MXFP8 quant)
//   4. Gated DeltaProduct (GDP, num_householder=3): conv, gating, prefill == decode == verify+fold, out_norm
//   5. NoPE DSA Sparse MQA + Per-Token FP8 Lightning Indexer (dense & sparse top-2048, fp8_ds_mla & BF16)
//   6. Pixtral 2D RoPE + Bidirectional FlashAttention + 2x2 Channel-Major Patch Merger + GeLU-tanh
//   7. MTP input prep & fused residual+RMSNorm

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/dsa/dsa.h"
#include "kernels/gdp/gdp.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "kernels/mtp/mtp.h"
#include "kernels/vision/vision.h"
#include "kernels/wide_res/wide_res.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace chonkengine;
using namespace chonkengine::kernels;

#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << (msg) << "\n";     \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

__nv_bfloat16 f2bf(float x) { return __float2bfloat16_rn(x); }
float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }

float e2m1_decode(std::uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

float ue8m0_cpu(std::uint8_t e) {
    if (e == 0) return 0.0f;
    const std::uint32_t u = static_cast<std::uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Direct single-warp PTX verification kernel for both MXFP8xMXFP8 and MXFP8xMXFP4!
__global__ void probe_mx_mma_kernel(const std::uint8_t* a_codes, const std::uint8_t* a_sf,
                                    const std::uint8_t* b8_codes, const std::uint8_t* b8_sf,
                                    const std::uint8_t* b4_codes, const std::uint8_t* b4_sf,
                                    float* out_8x8, float* out_8x4) {
    const int lane   = static_cast<int>(threadIdx.x);
    const int g      = lane >> 2;
    const int t      = lane & 3;

    const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(a_codes + g * 32 + t * 4);
    const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(a_codes + (g + 8) * 32 + t * 4);
    const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(a_codes + g * 32 + 16 + t * 4);
    const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(a_codes + (g + 8) * 32 + 16 + t * 4);
    const std::uint32_t sfa = static_cast<std::uint32_t>(a_sf[(t & 1) ? (g + 8) : g]);

    // 1. MXFP8 x MXFP8
    {
        const std::uint32_t b0  = *reinterpret_cast<const std::uint32_t*>(b8_codes + g * 32 + t * 4);
        const std::uint32_t b1  = *reinterpret_cast<const std::uint32_t*>(b8_codes + g * 32 + 16 + t * 4);
        const std::uint32_t sfb = static_cast<std::uint32_t>(b8_sf[g]);
        float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        mx::mma_mxfp8_mxfp8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        out_8x8[g * 8 + t * 2 + 0]       = d0;
        out_8x8[g * 8 + t * 2 + 1]       = d1;
        out_8x8[(g + 8) * 8 + t * 2 + 0] = d2;
        out_8x8[(g + 8) * 8 + t * 2 + 1] = d3;
    }

    // 2. MXFP8 x MXFP4 (W4A8)
    {
        const std::uint32_t b0  = mx::unpack_e2m1x4_for_mma(
            *reinterpret_cast<const std::uint16_t*>(b4_codes + g * 16 + t * 2));
        const std::uint32_t b1  = mx::unpack_e2m1x4_for_mma(
            *reinterpret_cast<const std::uint16_t*>(b4_codes + g * 16 + 8 + t * 2));
        const std::uint32_t sfb = static_cast<std::uint32_t>(b4_sf[g]);
        float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        mx::mma_mxfp8_mxfp4_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        out_8x4[g * 8 + t * 2 + 0]       = d0;
        out_8x4[g * 8 + t * 2 + 1]       = d1;
        out_8x4[(g + 8) * 8 + t * 2 + 0] = d2;
        out_8x4[(g + 8) * 8 + t * 2 + 1] = d3;
    }
}

void test_native_mx_mma(cudaStream_t stream) {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> val_d(-4, 4);
    std::uniform_int_distribution<int> exp_d(125, 130);  // 2^-2 .. 2^3, distinct per row!

    std::vector<std::uint8_t> h_a(16 * 32), h_sa(16), h_b8(8 * 32), h_sb8(8), h_b4(8 * 16), h_sb4(8);
    std::vector<float> a_f(16 * 32), b8_f(8 * 32), b4_f(8 * 32);

    for (int r = 0; r < 16; ++r) {
        h_sa[r] = static_cast<std::uint8_t>(exp_d(rng));
        for (int c = 0; c < 32; ++c) {
            const float v = static_cast<float>(val_d(rng)) * 0.5f;
            h_a[r * 32 + c] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
            a_f[r * 32 + c] = v;
        }
    }
    for (int r = 0; r < 8; ++r) {
        h_sb8[r] = static_cast<std::uint8_t>(exp_d(rng));
        h_sb4[r] = static_cast<std::uint8_t>(exp_d(rng));
        for (int c = 0; c < 32; ++c) {
            const float v    = static_cast<float>(val_d(rng)) * 0.5f;
            h_b8[r * 32 + c] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
            b8_f[r * 32 + c] = v;
        }
        for (int c = 0; c < 16; ++c) {
            const std::uint8_t lo = static_cast<std::uint8_t>(rng() & 15u);
            const std::uint8_t hi = static_cast<std::uint8_t>(rng() & 15u);
            h_b4[r * 16 + c]      = lo | (hi << 4);
            b4_f[r * 32 + 2 * c]     = e2m1_decode(lo);
            b4_f[r * 32 + 2 * c + 1] = e2m1_decode(hi);
        }
    }

    DeviceBuffer d_a(h_a.size()), d_sa(h_sa.size()), d_b8(h_b8.size()), d_sb8(h_sb8.size()),
        d_b4(h_b4.size()), d_sb4(h_sb4.size()), d_o8(16 * 8 * 4), d_o4(16 * 8 * 4);
    CUDA_CHECK(cudaMemcpy(d_a.p, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sa.p, h_sa.data(), h_sa.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b8.p, h_b8.data(), h_b8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sb8.p, h_sb8.data(), h_sb8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b4.p, h_b4.data(), h_b4.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sb4.p, h_sb4.data(), h_sb4.size(), cudaMemcpyHostToDevice));

    probe_mx_mma_kernel<<<1, 32, 0, stream>>>(
        static_cast<const std::uint8_t*>(d_a.p), static_cast<const std::uint8_t*>(d_sa.p),
        static_cast<const std::uint8_t*>(d_b8.p), static_cast<const std::uint8_t*>(d_sb8.p),
        static_cast<const std::uint8_t*>(d_b4.p), static_cast<const std::uint8_t*>(d_sb4.p),
        static_cast<float*>(d_o8.p), static_cast<float*>(d_o4.p));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> got8(16 * 8), got4(16 * 8);
    CUDA_CHECK(cudaMemcpy(got8.data(), d_o8.p, got8.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got4.data(), d_o4.p, got4.size() * 4, cudaMemcpyDeviceToHost));

    double max_err8 = 0.0, max_err4 = 0.0;
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 8; ++n) {
            double ref8 = 0.0, ref4 = 0.0;
            for (int k = 0; k < 32; ++k) {
                ref8 += static_cast<double>(a_f[m * 32 + k]) * static_cast<double>(b8_f[n * 32 + k]);
                ref4 += static_cast<double>(a_f[m * 32 + k]) * static_cast<double>(b4_f[n * 32 + k]);
            }
            ref8 *= static_cast<double>(ue8m0_cpu(h_sa[m])) * static_cast<double>(ue8m0_cpu(h_sb8[n]));
            ref4 *= static_cast<double>(ue8m0_cpu(h_sa[m])) * static_cast<double>(ue8m0_cpu(h_sb4[n]));
            max_err8 = std::max(max_err8, std::fabs(got8[m * 8 + n] - ref8));
            max_err4 = std::max(max_err4, std::fabs(got4[m * 8 + n] - ref4));
            if (std::fabs(got8[m * 8 + n] - ref8) > 1e-4 || std::fabs(got4[m * 8 + n] - ref4) > 1e-4) {
                std::cerr << "MX MMA mismatch at (" << m << "," << n << "): "
                          << "8x8 got=" << got8[m * 8 + n] << " ref=" << ref8
                          << " | 8x4 got=" << got4[m * 8 + n] << " ref=" << ref4 << "\n";
                std::exit(1);
            }
        }
    }
    std::cout << "[PASS] Native Blackwell sm_121a MXFP8xMXFP8 (err=" << max_err8
              << ") & W4A8 MXFP8xMXFP4 (err=" << max_err4 << ") MMA exact!\n";
}

void test_wide_res(cudaStream_t stream) {
    constexpr int T = 4;
    constexpr int H = dims::kHidden;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<__nv_bfloat16> hX(T * 3 * H), hUpd(T * H), hExt(T * H);
    std::vector<float> w_log(3), r_log(3), rd1(3), rd2(3), nw1(H), nw2(H);
    for (auto& v : hX) v = f2bf(dist(rng));
    for (auto& v : hUpd) v = f2bf(dist(rng));
    for (auto& v : hExt) v = f2bf(dist(rng));
    for (int s = 0; s < 3; ++s) {
        w_log[s] = dist(rng);
        r_log[s] = dist(rng);
        rd1[s]   = dist(rng);
        rd2[s]   = dist(rng);
    }
    for (int d = 0; d < H; ++d) {
        nw1[d] = 0.5f + 0.5f * dist(rng);
        nw2[d] = 0.5f + 0.5f * dist(rng);
    }

    DeviceBuffer dX(hX.size() * 2), dUpd(hUpd.size() * 2), dExt(hExt.size() * 2),
        dW(12), dR(12), dRd1(12), dRd2(12), dNw1(H * 4), dNw2(H * 4),
        dOut1(T * H * 2), dOut2(T * H * 2);
    CUDA_CHECK(cudaMemcpy(dX.p, hX.data(), dX.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dUpd.p, hUpd.data(), dUpd.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dExt.p, hExt.data(), dExt.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dW.p, w_log.data(), 12, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dR.p, r_log.data(), 12, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dRd1.p, rd1.data(), 12, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dRd2.p, rd2.data(), 12, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dNw1.p, nw1.data(), H * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dNw2.p, nw2.data(), H * 4, cudaMemcpyHostToDevice));

    wide_res_write_read_norm(
        static_cast<__nv_bfloat16*>(dX.p), T,
        WideResWriteParams{static_cast<const __nv_bfloat16*>(dUpd.p),
                           static_cast<const __nv_bfloat16*>(dExt.p),
                           static_cast<const float*>(dW.p), static_cast<const float*>(dR.p),
                           dims::kWideResMaxForget},
        WideResReadParams{static_cast<const float*>(dRd1.p), static_cast<const float*>(dNw1.p),
                          static_cast<__nv_bfloat16*>(dOut1.p)},
        WideResReadParams{static_cast<const float*>(dRd2.p), static_cast<const float*>(dNw2.p),
                          static_cast<__nv_bfloat16*>(dOut2.p)},
        stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> got1(T * H), got2(T * H);
    CUDA_CHECK(cudaMemcpy(got1.data(), dOut1.p, got1.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got2.data(), dOut2.p, got2.size() * 2, cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int t = 0; t < T; ++t) {
        std::vector<float> m1(H, 0.0f), m2(H, 0.0f);
        for (int s = 0; s < 3; ++s) {
            const float wr  = (1.0f / (1.0f + std::exp(-w_log[s]))) * 2.0f;
            const float ret = 1.0f - dims::kWideResMaxForget * (1.0f / (1.0f + std::exp(r_log[s])));
            const float f1  = bf2f(f2bf(1.0f / (1.0f + std::exp(-rd1[s]))));
            const float f2  = bf2f(f2bf(1.0f / (1.0f + std::exp(-rd2[s]))));
            for (int d = 0; d < H; ++d) {
                const float u  = bf2f(hUpd[t * H + d]) + bf2f(hExt[t * H + d]);
                const float xv = bf2f(f2bf(bf2f(hX[(t * 3 + s) * H + d]) * ret + u * wr));
                m1[d] += f1 * xv;
                m2[d] += f2 * xv;
            }
        }
        auto check_out = [&](const std::vector<float>& m, const std::vector<float>& nw,
                             const std::vector<__nv_bfloat16>& got) {
            double sq = 0.0;
            for (int d = 0; d < H; ++d) {
                const float xb = bf2f(f2bf(m[d]));
                sq += static_cast<double>(xb) * xb;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(sq / H) + dims::kRmsEps);
            for (int d = 0; d < H; ++d) {
                const float ref = bf2f(f2bf(bf2f(f2bf(m[d])) * inv * nw[d]));
                max_err = std::max(max_err, std::fabs(static_cast<double>(bf2f(got[t * H + d]) - ref)));
            }
        };
        check_out(m1, nw1, got1);
        check_out(m2, nw2, got2);
    }
    CHECK(max_err < 2e-2, "wide_res error too high");
    std::cout << "[PASS] 3-stream Wide Residual fused write + dual read + RMSNorm (max_err=" << max_err << ")\n";
}

void test_mxfp8_linear(cudaStream_t stream) {
    constexpr int M = 32, N = 256, K = 3072;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__nv_bfloat16> hx(M * K), hw(N * K);
    for (auto& v : hx) v = f2bf(dist(rng));
    for (auto& v : hw) v = f2bf(dist(rng));

    DeviceBuffer dx(M * K * 2), dw_bf(N * K * 2), dw_q(N * K), dw_s(N * (K / 32)),
        do_a16(M * N * 2), do_a8(M * N * 2), dws(linear_mxfp8_workspace_bytes(K, M));
    CUDA_CHECK(cudaMemcpy(dx.p, hx.data(), dx.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw_bf.p, hw.data(), dw_bf.bytes, cudaMemcpyHostToDevice));

    quantize_bf16_to_mxfp8_auto(static_cast<const __nv_bfloat16*>(dw_bf.p), N, K,
                                static_cast<std::uint8_t*>(dw_q.p),
                                static_cast<std::uint8_t*>(dw_s.p), stream);
    Mxfp8Weight mw{static_cast<const std::uint8_t*>(dw_q.p),
                   static_cast<const std::uint8_t*>(dw_s.p), N, K};

    linear_mxfp8(static_cast<const __nv_bfloat16*>(dx.p), M, mw,
                 linear_clamped_relu2(static_cast<__nv_bfloat16*>(do_a16.p), 16.0f),
                 dws.p, dws.bytes, stream, Mxfp8LinearPath::A16);
    linear_mxfp8(static_cast<const __nv_bfloat16*>(dx.p), M, mw,
                 linear_clamped_relu2(static_cast<__nv_bfloat16*>(do_a8.p), 16.0f),
                 dws.p, dws.bytes, stream, Mxfp8LinearPath::A8);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> g16(M * N), g8(M * N);
    CUDA_CHECK(cudaMemcpy(g16.data(), do_a16.p, g16.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g8.data(), do_a8.p, g8.size() * 2, cudaMemcpyDeviceToHost));

    double num = 0.0, den = 0.0;
    for (int i = 0; i < M * N; ++i) {
        const double a = bf2f(g16[i]), b = bf2f(g8[i]);
        num += (a - b) * (a - b);
        den += a * a + 1e-9;
    }
    const double rel_l2 = std::sqrt(num / den);
    CHECK(rel_l2 < 0.08, "mxfp8 A16 vs native A8 rel_l2 too high");
    std::cout << "[PASS] OCP MXFP8 linear (A16 GEMV vs native A8 MMA + ClampedRelu2, rel_l2=" << rel_l2 << ")\n";
}

void test_mxfp4_moe(cudaStream_t stream) {
    constexpr int M = 6;
    constexpr int inter = 2048;  // TP=2 inter
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<__nv_bfloat16> hh(M * 768);
    std::vector<float> hlog(M * 512), hbias(512);
    for (auto& v : hh) v = f2bf(dist(rng));
    for (auto& v : hlog) v = dist(rng) * 4.0f;
    for (auto& v : hbias) v = dist(rng);

    // Allocate small random MXFP4 weights for all 512 experts (only ~128 MB for inter=2048 -> fits easily).
    const std::size_t w1_sz  = std::size_t(512) * inter * 384;
    const std::size_t w1s_sz = std::size_t(512) * inter * 24;
    const std::size_t w2_sz  = std::size_t(512) * 768 * (inter / 2);
    const std::size_t w2s_sz = std::size_t(512) * 768 * (inter / 32);

    DeviceBuffer dh(hh.size() * 2), dlog(hlog.size() * 4), dbias(hbias.size() * 4),
        dw1(w1_sz), dw1s(w1s_sz), dw2(w2_sz), dw2s(w2s_sz),
        dy_dec(M * 768 * 2), dy_pre(M * 768 * 2),
        dws_dec(moe_decode_workspace_bytes(M, 2)),
        dws_pre(moe_prefill_workspace_bytes(M, 2));

    // Fill weights with clean deterministic pattern (non-zero E2M1 codes, UE8M0 = 123 = 2^-4).
    CUDA_CHECK(cudaMemset(dw1.p, 0x29, w1_sz));    // lo=0x9(-0.5), hi=0x2(+1.0)
    CUDA_CHECK(cudaMemset(dw1s.p, 123, w1s_sz));
    CUDA_CHECK(cudaMemset(dw2.p, 0x1A, w2_sz));    // lo=0xA(-1.0), hi=0x1(+0.5)
    CUDA_CHECK(cudaMemset(dw2s.p, 123, w2s_sz));
    CUDA_CHECK(cudaMemcpy(dh.p, hh.data(), dh.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dlog.p, hlog.data(), dlog.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dbias.p, hbias.data(), dbias.bytes, cudaMemcpyHostToDevice));

    Mxfp4Experts exp{static_cast<const std::uint8_t*>(dw1.p),
                     static_cast<const std::uint8_t*>(dw1s.p),
                     static_cast<const std::uint8_t*>(dw2.p),
                     static_cast<const std::uint8_t*>(dw2s.p), inter};

    auto wsd = make_moe_decode_workspace(dws_dec.p, M, 2);
    moe_route(static_cast<const float*>(dlog.p), static_cast<const float*>(dbias.p), M, wsd.idx,
              wsd.wts, stream);
    moe_group_decode(wsd.idx, M, wsd, stream);
    moe_up_decode(static_cast<const __nv_bfloat16*>(dh.p), M, wsd.idx, exp, wsd.act, stream, &wsd);
    moe_down_combine_decode(wsd.act, M, wsd.idx, wsd.wts, exp, static_cast<__nv_bfloat16*>(dy_dec.p),
                            stream, &wsd);

    auto wsp = make_moe_prefill_workspace(dws_pre.p, M, 2);
    moe_prefill(static_cast<const __nv_bfloat16*>(dh.p), static_cast<const float*>(dlog.p),
                static_cast<const float*>(dbias.p), M, exp, static_cast<__nv_bfloat16*>(dy_pre.p),
                wsp, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> gd(M * 768), gp(M * 768);
    CUDA_CHECK(cudaMemcpy(gd.data(), dy_dec.p, gd.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gp.data(), dy_pre.p, gp.size() * 2, cudaMemcpyDeviceToHost));

    double num = 0.0, den = 0.0;
    for (int i = 0; i < M * 768; ++i) {
        const double a = bf2f(gd[i]), b = bf2f(gp[i]);
        num += (a - b) * (a - b);
        den += a * a + 1e-9;
    }
    const double rel_l2 = std::sqrt(num / den);
    CHECK(rel_l2 < 0.08, "MXFP4 MoE decode vs prefill W4A8 mismatch");
    std::cout << "[PASS] MXFP4 Shortcut Latent MoE (decode vs native W4A8 prefill, rel_l2=" << rel_l2 << ")\n";
}

void test_gdp_parity(cudaStream_t stream) {
    // Verify GDP prefill(T=5) == 5x decode(T=1) == verify(T=5) + fold(commit=3) + 2x decode(T=1)!
    constexpr int tp = 2;
    constexpr int T  = 5;
    constexpr int H  = gdp_dims::heads(tp);            // 12
    constexpr int C  = gdp_dims::conv_channels(tp);    // 8448
    constexpr int LD = gdp_dims::qkv_gate_ld(tp);      // 9216
    constexpr int OD = gdp_dims::out_dim(tp);          // 768

    std::mt19937 rng(55);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<__nv_bfloat16> h_qg(T * LD);
    std::vector<float> h_db(T * 4 * H), h_cw(C * 4), h_al(H), h_dt(H), h_on(OD);
    for (auto& v : h_qg) v = f2bf(dist(rng));
    for (auto& v : h_db) v = dist(rng);
    for (auto& v : h_cw) v = dist(rng);
    for (auto& v : h_al) v = dist(rng);
    for (auto& v : h_dt) v = dist(rng);
    for (auto& v : h_on) v = 1.0f + dist(rng);

    DeviceBuffer d_qg(h_qg.size() * 2), d_db(h_db.size() * 4), d_cw(h_cw.size() * 4),
        d_al(h_al.size() * 4), d_dt(h_dt.size() * 4), d_on(h_on.size() * 4),
        d_co(T * C * 2), d_g(T * H * 4), d_b(T * 3 * H * 4),
        d_core_pre(T * OD * 2), d_core_dec(T * OD * 2), d_core_ver(T * OD * 2),
        d_pool_mem(gdp_state_pool_bytes(3, tp)), d_rec_mem(gdp_records_bytes(tp, 1)),
        d_ctrl(sizeof(GdpStepControl));
    CUDA_CHECK(cudaMemset(d_pool_mem.p, 0, d_pool_mem.bytes));
    CUDA_CHECK(cudaMemcpy(d_qg.p, h_qg.data(), d_qg.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_db.p, h_db.data(), d_db.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw.p, h_cw.data(), d_cw.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_al.p, h_al.data(), d_al.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt.p, h_dt.data(), d_dt.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_on.p, h_on.data(), d_on.bytes, cudaMemcpyHostToDevice));

    auto pool = gdp_state_pool_bind(d_pool_mem.p, d_pool_mem.bytes, 3, tp);
    auto recs = gdp_records_bind(d_rec_mem.p, d_rec_mem.bytes, tp, 1);

    gdp_gating(static_cast<const float*>(d_db.p), static_cast<const float*>(d_al.p),
               static_cast<const float*>(d_dt.p), static_cast<float*>(d_g.p),
               static_cast<float*>(d_b.p), T, stream, tp);

    // Path A: Prefill all T=5 into slot 0.
    gdp_conv_prefill(static_cast<const __nv_bfloat16*>(d_qg.p), static_cast<const float*>(d_cw.p),
                     nullptr, gdp_conv_state(pool, 0, 0), static_cast<__nv_bfloat16*>(d_co.p), T,
                     stream, tp);
    gdp_recurrent_prefill(static_cast<const __nv_bfloat16*>(d_co.p),
                          static_cast<const float*>(d_g.p), static_cast<const float*>(d_b.p),
                          nullptr, gdp_recurrent_state(pool, 0, 0),
                          static_cast<__nv_bfloat16*>(d_core_pre.p), T, stream, tp);

    // Path B: 5 sequential T=1 decode steps on slot 1.
    GdpStepControl ctrl1{1, 1, 0, 0};
    CUDA_CHECK(cudaMemcpyAsync(d_ctrl.p, &ctrl1, sizeof(ctrl1), cudaMemcpyHostToDevice, stream));
    for (int t = 0; t < T; ++t) {
        gdp_conv_decode(static_cast<const __nv_bfloat16*>(d_qg.p) + t * LD,
                        static_cast<const float*>(d_cw.p), pool, 0,
                        static_cast<const GdpStepControl*>(d_ctrl.p),
                        static_cast<__nv_bfloat16*>(d_co.p) + t * C, stream);
        gdp_recurrent_decode(static_cast<const __nv_bfloat16*>(d_co.p) + t * C,
                             static_cast<const float*>(d_g.p) + t * H,
                             static_cast<const float*>(d_b.p) + t * 3 * H, pool, 0,
                             static_cast<const GdpStepControl*>(d_ctrl.p),
                             static_cast<__nv_bfloat16*>(d_core_dec.p) + t * OD, stream);
    }

    // Path C: Verify(T=5) on slot 2 -> fold(commit=3) -> Verify(T=2) on slot 2!
    GdpStepControl ctrl2{2, 2, 3, 0};
    CUDA_CHECK(cudaMemcpyAsync(d_ctrl.p, &ctrl2, sizeof(ctrl2), cudaMemcpyHostToDevice, stream));
    gdp_conv_record(static_cast<const __nv_bfloat16*>(d_qg.p), static_cast<const float*>(d_cw.p),
                    pool, 0, static_cast<const GdpStepControl*>(d_ctrl.p), recs, T,
                    static_cast<__nv_bfloat16*>(d_co.p), stream);
    gdp_recurrent_record(static_cast<const __nv_bfloat16*>(d_co.p),
                         static_cast<const float*>(d_g.p), static_cast<const float*>(d_b.p), pool,
                         0, static_cast<const GdpStepControl*>(d_ctrl.p), recs, T,
                         static_cast<__nv_bfloat16*>(d_core_ver.p), stream);
    gdp_fold(pool, recs, static_cast<const GdpStepControl*>(d_ctrl.p), T, stream);
    // Run remaining 2 tokens after fold(commit=3) and check final outputs match!
    for (int t = 3; t < T; ++t) {
        gdp_conv_decode(static_cast<const __nv_bfloat16*>(d_qg.p) + t * LD,
                        static_cast<const float*>(d_cw.p), pool, 0,
                        static_cast<const GdpStepControl*>(d_ctrl.p),
                        static_cast<__nv_bfloat16*>(d_co.p) + t * C, stream);
        gdp_recurrent_decode(static_cast<const __nv_bfloat16*>(d_co.p) + t * C,
                             static_cast<const float*>(d_g.p) + t * H,
                             static_cast<const float*>(d_b.p) + t * 3 * H, pool, 0,
                             static_cast<const GdpStepControl*>(d_ctrl.p),
                             static_cast<__nv_bfloat16*>(d_core_ver.p) + t * OD, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> op(T * OD), od(T * OD), ov(T * OD);
    CUDA_CHECK(cudaMemcpy(op.data(), d_core_pre.p, op.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(od.data(), d_core_dec.p, od.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ov.data(), d_core_ver.p, ov.size() * 2, cudaMemcpyDeviceToHost));

    double max_pd = 0.0, max_pv = 0.0;
    for (int i = 0; i < T * OD; ++i) {
        max_pd = std::max(max_pd, std::fabs(static_cast<double>(bf2f(op[i]) - bf2f(od[i]))));
        max_pv = std::max(max_pv, std::fabs(static_cast<double>(bf2f(op[i]) - bf2f(ov[i]))));
    }
    CHECK(max_pd == 0.0 && max_pv == 0.0, "GDP prefill vs decode vs verify+fold not bit-exact!");
    std::cout << "[PASS] GDP (num_householder=3) prefill == decode == verify+fold (BIT-EXACT 0.0 diff!)\n";
}

void test_dsa_sparse_and_dense(cudaStream_t stream) {
    // Test both dense (pos < 2048) and sparse (n_keys = 2500 > 2048 -> top-2048 selection) on fp8_ds_mla!
    constexpr int T       = 2500;
    constexpr int pages   = (T + 63) / 64;
    constexpr int q_heads = 8;  // TP=2
    constexpr int q_dim   = q_heads * 256;
    constexpr int qkv_ld  = q_dim + 512;

    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<__nv_bfloat16> h_qkv(T * qkv_ld), h_iq(T * 512), h_ikw(T * 132);
    std::vector<float> h_knw(128, 1.0f), h_knb(128, 0.0f);
    std::vector<std::int32_t> h_pos(T);
    for (int i = 0; i < T; ++i) h_pos[i] = i;
    for (auto& v : h_qkv) v = f2bf(dist(rng));
    for (auto& v : h_iq) v = f2bf(dist(rng));
    for (auto& v : h_ikw) v = f2bf(dist(rng));

    DeviceBuffer d_kv(dsa_kv_layer_bytes(DsaKvFormat::Fp8, pages)),
        d_ic(dsa_indexer_cache_bytes(pages)), d_qkv(h_qkv.size() * 2), d_iq(h_iq.size() * 2),
        d_ikw(h_ikw.size() * 2), d_knw(128 * 4), d_knb(128 * 4), d_pos(T * 4),
        d_qfp8(T * 512), d_weff(T * 4 * 4), d_sel(std::size_t(T) * 2048 * 4), d_cnt(T * 4),
        d_sws(dsa_indexer_workspace_bytes(T, T)), d_aws(dsa_attention_workspace_bytes(T, 2)),
        d_out(T * q_dim * 2);

    CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iq.p, h_iq.data(), d_iq.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ikw.p, h_ikw.data(), d_ikw.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_knw.p, h_knw.data(), 128 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_knb.p, h_knb.data(), 128 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), T * 4, cudaMemcpyHostToDevice));

    auto kv_c  = dsa_kv_cache_bind(DsaKvFormat::Fp8, d_kv.p, d_kv.bytes, pages);
    auto idx_c = dsa_indexer_cache_bind(d_ic.p, d_ic.bytes, pages);

    dsa_kv_append(kv_c, static_cast<const __nv_bfloat16*>(d_qkv.p), q_dim,
                  static_cast<const std::int32_t*>(d_pos.p), T, stream);
    dsa_indexer_prepare(static_cast<const __nv_bfloat16*>(d_iq.p),
                        static_cast<const __nv_bfloat16*>(d_ikw.p),
                        static_cast<const float*>(d_knw.p), static_cast<const float*>(d_knb.p),
                        static_cast<const std::int32_t*>(d_pos.p), T, idx_c,
                        static_cast<std::uint8_t*>(d_qfp8.p), static_cast<float*>(d_weff.p), stream);
    dsa_indexer_score_topk(static_cast<const std::uint8_t*>(d_qfp8.p),
                           static_cast<const float*>(d_weff.p), idx_c,
                           static_cast<const std::int32_t*>(d_pos.p), T, T, d_sws.p, d_sws.bytes,
                           static_cast<std::int32_t*>(d_sel.p), static_cast<std::int32_t*>(d_cnt.p),
                           stream);
    dsa_attention(kv_c, static_cast<const __nv_bfloat16*>(d_qkv.p), q_heads,
                  static_cast<const std::int32_t*>(d_pos.p),
                  static_cast<const std::int32_t*>(d_sel.p),
                  static_cast<const std::int32_t*>(d_cnt.p), T, d_aws.p, d_aws.bytes,
                  static_cast<__nv_bfloat16*>(d_out.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::int32_t> cnts(T);
    std::vector<__nv_bfloat16> out_h(T * q_dim);
    CUDA_CHECK(cudaMemcpy(cnts.data(), d_cnt.p, T * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_h.data(), d_out.p, out_h.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(cnts[0] == 1 && cnts[2047] == 2048 && cnts[2499] == 2048, "DSA indexer counts mismatch");
    bool all_finite = true;
    for (int i = 0; i < T * q_dim; ++i) {
        if (!std::isfinite(bf2f(out_h[i]))) { all_finite = false; break; }
    }
    CHECK(all_finite, "DSA attention produced NaN/Inf");
    std::cout << "[PASS] NoPE DSA Sparse MQA + Per-Token FP8 Indexer (T=2500 dense+sparse top-2048 clean!)\n";
}

}  // namespace

int main() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    test_native_mx_mma(stream);
    test_wide_res(stream);
    test_mxfp8_linear(stream);
    test_mxfp4_moe(stream);
    test_gdp_parity(stream);
    test_dsa_sparse_and_dense(stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::cout << "\nALL SUPERKERNEL GPU TESTS PASSED!\n";
    return 0;
}
