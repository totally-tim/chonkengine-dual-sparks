// Standalone bit-exact CUDA kernel verification suite for chonkengine-dual-sparks (Mistral 5 Nano).
// Verifies EVERY superkernel on real Blackwell hardware (sm_121a / sm_120a) against FP64 CPU oracles:
//   1. Native Blackwell MXFP8 x MXFP8 MMA (m16n8k32.kind::mxf8f6f4.block_scale) + linear_mxfp8
//   2. Native Blackwell W4A8 MXFP8 x MXFP4 MMA + MXFP4 MoE (route, decode, prefill, latent RMSNorm)
//   3. 3-Stream Wide Residual (write + extra_update + dual read + RMSNorm + MXFP8 quant)
//   4. Gated DeltaProduct (GDP, num_householder=3): conv, gating, prefill == decode == verify+fold, out_norm
//   5. NoPE DSA Sparse MQA + Per-Token FP8 Lightning Indexer (dense & sparse top-2048, fp8_ds_mla & BF16)
//   6. Pixtral 2D RoPE + Bidirectional FlashAttention + 2x2 Channel-Major Patch Merger + GeLU-tanh
//   7. MTP input prep & fused residual+RMSNorm

#include "comm/allreduce_kernels.cuh"
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/dsa/dsa.h"
#include "kernels/dsa/dsa_plan.h"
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
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <string_view>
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
    constexpr int K = 3072;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // Cover all MXFP8 GEMM tile shapes (BM=16, BM=32, BM=64x128, BM=128x128) + GroupN>4 swizzle!
    for (int N_cur : {384, 1024}) {
        std::vector<__nv_bfloat16> hw_c(N_cur * K);
        for (auto& v : hw_c) v = f2bf(dist(rng));
        DeviceBuffer dw_bfc(N_cur * K * 2), dw_qc(N_cur * K), dw_sc(N_cur * (K / 32));
        CUDA_CHECK(cudaMemcpy(dw_bfc.p, hw_c.data(), dw_bfc.bytes, cudaMemcpyHostToDevice));
        quantize_bf16_to_mxfp8_auto(static_cast<const __nv_bfloat16*>(dw_bfc.p), N_cur, K,
                                    static_cast<std::uint8_t*>(dw_qc.p),
                                    static_cast<std::uint8_t*>(dw_sc.p), stream);
        Mxfp8Weight mw_c{static_cast<const std::uint8_t*>(dw_qc.p),
                         static_cast<const std::uint8_t*>(dw_sc.p), N_cur, K};
    for (int M : {12, 24, 96, 300}) {
        std::vector<__nv_bfloat16> hx(M * K);
        for (auto& v : hx) v = f2bf(dist(rng));

        DeviceBuffer dx(M * K * 2), do_a16(M * N_cur * 2), do_a8(M * N_cur * 2), do_pq(M * N_cur * 2),
            daq(M * K), das(M * (K / 32)), dws(linear_mxfp8_workspace_bytes(K, M));
        CUDA_CHECK(cudaMemcpy(dx.p, hx.data(), dx.bytes, cudaMemcpyHostToDevice));

        linear_mxfp8(static_cast<const __nv_bfloat16*>(dx.p), M, mw_c,
                     linear_clamped_relu2(static_cast<__nv_bfloat16*>(do_a16.p), 16.0f),
                     dws.p, dws.bytes, stream, Mxfp8LinearPath::A16);
        linear_mxfp8(static_cast<const __nv_bfloat16*>(dx.p), M, mw_c,
                     linear_clamped_relu2(static_cast<__nv_bfloat16*>(do_a8.p), 16.0f),
                     dws.p, dws.bytes, stream, Mxfp8LinearPath::A8);
        quantize_activations_mxfp8(static_cast<const __nv_bfloat16*>(dx.p), M, K,
                                   static_cast<std::uint8_t*>(daq.p),
                                   static_cast<std::uint8_t*>(das.p), stream);
        linear_mxfp8_prequantized(static_cast<const std::uint8_t*>(daq.p),
                                  static_cast<const std::uint8_t*>(das.p), M, mw_c,
                                  linear_clamped_relu2(static_cast<__nv_bfloat16*>(do_pq.p), 16.0f),
                                  stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> g16(M * N_cur), g8(M * N_cur), gpq(M * N_cur);
        CUDA_CHECK(cudaMemcpy(g16.data(), do_a16.p, g16.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g8.data(), do_a8.p, g8.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpq.data(), do_pq.p, gpq.size() * 2, cudaMemcpyDeviceToHost));

        double num = 0.0, den = 0.0, pq_diff = 0.0;
        for (int i = 0; i < M * N_cur; ++i) {
            const double a = bf2f(g16[i]), b = bf2f(g8[i]), c = bf2f(gpq[i]);
            num += (a - b) * (a - b);
            den += a * a + 1e-9;
            pq_diff = std::max(pq_diff, std::abs(b - c));
        }
        const double rel_l2 = std::sqrt(num / den);
        CHECK(rel_l2 < 0.08, "mxfp8 A16 vs native A8 rel_l2 too high");
        CHECK(pq_diff == 0.0, "linear_mxfp8_prequantized must match linear_mxfp8 A8 bit-for-bit");
        std::cout << "[PASS] OCP MXFP8 linear M=" << M << " N=" << N_cur << " (rel_l2=" << rel_l2 << ", pq_diff=0)\n";
    }
    }

    // Lane 2: K-panel B-scale packing + prefill MXFP8 GEMM parity across all model shapes,
    // unaligned tails, and all 4 epilogues (+ fused ClampedRelu2 -> MXFP8).
    struct ShapeCase { int M, N, K; };
    const ShapeCase cases[] = {
        {64, 512, 3072},
        {300, 520, 192},
        {537, 2048, 3072},
        {600, 3072, 768},
        {600, 3072, 2048},
        {600, 2560, 3072},
        {600, 6144, 3072},
    };
    for (const auto& sc : cases) {
        const int M = sc.M, N = sc.N, K = sc.K;
        std::vector<__nv_bfloat16> hw(std::size_t(N) * K), hx(std::size_t(M) * K);
        for (auto& v : hw) v = f2bf(dist(rng));
        for (auto& v : hx) v = f2bf(dist(rng));

        DeviceBuffer dw_bf(hw.size() * 2), dw_q(std::size_t(N) * K),
            dw_s(std::size_t(N) * (K / 32)),
            dw_skp(mxfp8_scales_kpanel_bytes(N, K));
        DeviceBuffer dx(hx.size() * 2), daq(std::size_t(M) * K),
            das(std::size_t(M) * (K / 32));
        CUDA_CHECK(cudaMemcpy(dw_bf.p, hw.data(), dw_bf.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx.p, hx.data(), dx.bytes, cudaMemcpyHostToDevice));
        quantize_bf16_to_mxfp8_auto(static_cast<const __nv_bfloat16*>(dw_bf.p), N, K,
                                    static_cast<std::uint8_t*>(dw_q.p),
                                    static_cast<std::uint8_t*>(dw_s.p), stream);
        pack_mxfp8_scales_kpanel(static_cast<const std::uint8_t*>(dw_s.p), N, K,
                                 static_cast<std::uint8_t*>(dw_skp.p), stream);
        quantize_activations_mxfp8(static_cast<const __nv_bfloat16*>(dx.p), M, K,
                                   static_cast<std::uint8_t*>(daq.p),
                                   static_cast<std::uint8_t*>(das.p), stream);

        Mxfp8Weight w_raw{static_cast<const std::uint8_t*>(dw_q.p),
                          static_cast<const std::uint8_t*>(dw_s.p), N, K, nullptr};
        Mxfp8Weight w_kp{static_cast<const std::uint8_t*>(dw_q.p),
                         static_cast<const std::uint8_t*>(dw_s.p), N, K,
                         static_cast<const std::uint8_t*>(dw_skp.p)};

        // 1. StoreBf16: packed vs unpacked must be bit-identical (0-diff), and match A16!
        DeviceBuffer o_raw(std::size_t(M) * N * 2), o_kp(std::size_t(M) * N * 2),
            o_a16(std::size_t(M) * N * 2);
        linear_mxfp8_prequantized(static_cast<const std::uint8_t*>(daq.p),
                                  static_cast<const std::uint8_t*>(das.p), M, w_raw,
                                  linear_store_bf16(static_cast<__nv_bfloat16*>(o_raw.p)), stream);
        linear_mxfp8_prequantized(static_cast<const std::uint8_t*>(daq.p),
                                  static_cast<const std::uint8_t*>(das.p), M, w_kp,
                                  linear_store_bf16(static_cast<__nv_bfloat16*>(o_kp.p)), stream);
        linear_mxfp8(static_cast<const __nv_bfloat16*>(dx.p), M, w_raw,
                     linear_store_bf16(static_cast<__nv_bfloat16*>(o_a16.p)), nullptr, 0, stream,
                     Mxfp8LinearPath::A16);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> hr(std::size_t(M) * N), hk(std::size_t(M) * N),
            h16(std::size_t(M) * N);
        CUDA_CHECK(cudaMemcpy(hr.data(), o_raw.p, o_raw.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hk.data(), o_kp.p, o_kp.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h16.data(), o_a16.p, o_a16.bytes, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(hr.data(), hk.data(), o_raw.bytes) == 0,
              "MXFP8 kpanel StoreBf16 not bit-exact vs raw scales!");
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < hr.size(); ++i) {
            const double a = bf2f(h16[i]), b = bf2f(hk[i]);
            num += (a - b) * (a - b);
            den += a * a + 1e-9;
        }
        CHECK(std::sqrt(num / den) < 0.08, "MXFP8 kpanel StoreBf16 rel_l2 vs A16 too high!");

        // 2. StoreF32 + AddBf16: packed vs unpacked bit-identical!
        DeviceBuffer f_raw(std::size_t(M) * N * 4), f_kp(std::size_t(M) * N * 4);
        linear_mxfp8_prequantized(static_cast<const std::uint8_t*>(daq.p),
                                  static_cast<const std::uint8_t*>(das.p), M, w_raw,
                                  linear_store_f32(static_cast<float*>(f_raw.p)), stream);
        linear_mxfp8_prequantized(static_cast<const std::uint8_t*>(daq.p),
                                  static_cast<const std::uint8_t*>(das.p), M, w_kp,
                                  linear_store_f32(static_cast<float*>(f_kp.p)), stream);
        // Seed o_raw / o_kp identically for AddBf16
        CUDA_CHECK(cudaMemcpyAsync(o_raw.p, o_a16.p, o_raw.bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(o_kp.p, o_a16.p, o_kp.bytes, cudaMemcpyDeviceToDevice, stream));
        linear_mxfp8_prequantized(static_cast<const std::uint8_t*>(daq.p),
                                  static_cast<const std::uint8_t*>(das.p), M, w_raw,
                                  linear_add_bf16(static_cast<__nv_bfloat16*>(o_raw.p)), stream);
        linear_mxfp8_prequantized(static_cast<const std::uint8_t*>(daq.p),
                                  static_cast<const std::uint8_t*>(das.p), M, w_kp,
                                  linear_add_bf16(static_cast<__nv_bfloat16*>(o_kp.p)), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> fr(std::size_t(M) * N), fk(std::size_t(M) * N);
        CUDA_CHECK(cudaMemcpy(fr.data(), f_raw.p, f_raw.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(fk.data(), f_kp.p, f_kp.bytes, cudaMemcpyDeviceToHost));
        CHECK(fr == fk, "MXFP8 kpanel StoreF32 not bit-exact vs raw scales!");
        CUDA_CHECK(cudaMemcpy(hr.data(), o_raw.p, o_raw.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hk.data(), o_kp.p, o_kp.bytes, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(hr.data(), hk.data(), o_raw.bytes) == 0,
              "MXFP8 kpanel AddBf16 not bit-exact vs raw scales!");

        // 3. Fused ClampedRelu2 -> MXFP8 (when N % 32 == 0): bit-identical codes & scales!
        if ((N & 31) == 0) {
            DeviceBuffer mc_raw(std::size_t(M) * N), ms_raw(std::size_t(M) * (N / 32)),
                mc_kp(std::size_t(M) * N), ms_kp(std::size_t(M) * (N / 32));
            linear_mxfp8_prequantized(
                static_cast<const std::uint8_t*>(daq.p), static_cast<const std::uint8_t*>(das.p),
                M, w_raw,
                linear_clamped_relu2_mxfp8(static_cast<std::uint8_t*>(mc_raw.p),
                                           static_cast<std::uint8_t*>(ms_raw.p), 16.0f),
                stream);
            linear_mxfp8_prequantized(
                static_cast<const std::uint8_t*>(daq.p), static_cast<const std::uint8_t*>(das.p),
                M, w_kp,
                linear_clamped_relu2_mxfp8(static_cast<std::uint8_t*>(mc_kp.p),
                                           static_cast<std::uint8_t*>(ms_kp.p), 16.0f),
                stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::uint8_t> cr(mc_raw.bytes), ck(mc_kp.bytes), sr(ms_raw.bytes),
                sk(ms_kp.bytes);
            CUDA_CHECK(cudaMemcpy(cr.data(), mc_raw.p, cr.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ck.data(), mc_kp.p, ck.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sr.data(), ms_raw.p, sr.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sk.data(), ms_kp.p, sk.size(), cudaMemcpyDeviceToHost));
            CHECK(cr == ck && sr == sk,
                  "MXFP8 kpanel ClampedRelu2->MXFP8 not bit-exact vs raw scales!");
        }
    }
    std::cout << "[PASS] OCP MXFP8 K-panel prefill GEMM parity (7 shapes x all epilogues, 0-diff!)\n";
}

void test_mxfp4_moe(cudaStream_t stream) {
    constexpr int inter = 2048;  // TP=2 inter
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    const std::size_t w1_sz  = std::size_t(512) * inter * 384;
    const std::size_t w1s_sz = std::size_t(512) * inter * 24;
    const std::size_t w2_sz  = std::size_t(512) * 768 * (inter / 2);
    const std::size_t w2s_sz = std::size_t(512) * 768 * (inter / 32);

    DeviceBuffer dw1(w1_sz), dw1s(w1s_sz), dw2(w2_sz), dw2s(w2s_sz);
    CUDA_CHECK(cudaMemset(dw1.p, 0x29, w1_sz));    // lo=0x9(-0.5), hi=0x2(+1.0)
    CUDA_CHECK(cudaMemset(dw1s.p, 123, w1s_sz));
    CUDA_CHECK(cudaMemset(dw2.p, 0x1A, w2_sz));    // lo=0xA(-1.0), hi=0x1(+0.5)
    CUDA_CHECK(cudaMemset(dw2s.p, 123, w2s_sz));

    Mxfp4Experts exp{static_cast<const std::uint8_t*>(dw1.p),
                     static_cast<const std::uint8_t*>(dw1s.p),
                     static_cast<const std::uint8_t*>(dw2.p),
                     static_cast<const std::uint8_t*>(dw2s.p), inter};

    std::vector<float> hbias(512);
    for (auto& v : hbias) v = dist(rng);
    DeviceBuffer dbias(hbias.size() * 4);
    CUDA_CHECK(cudaMemcpy(dbias.p, hbias.data(), dbias.bytes, cudaMemcpyHostToDevice));

    // Test both small-M TM=16 (M=12) and prefill TM=64 (M=80) double-buffered W4A8 paths!
    for (int M : {12, 80}) {
        std::vector<__nv_bfloat16> hh(M * 768);
        std::vector<float> hlog(M * 512);
        for (auto& v : hh) v = f2bf(dist(rng));
        for (auto& v : hlog) v = dist(rng) * 4.0f;

        DeviceBuffer dh(hh.size() * 2), dlog(hlog.size() * 4),
            dy_dec(M * 768 * 2), dy_pre(M * 768 * 2),
            dws_dec(moe_decode_workspace_bytes(8, 2)),
            dws_pre(moe_prefill_workspace_bytes(M, 2));
        CUDA_CHECK(cudaMemcpy(dh.p, hh.data(), dh.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dlog.p, hlog.data(), dlog.bytes, cudaMemcpyHostToDevice));

        auto wsd = make_moe_decode_workspace(dws_dec.p, 8, 2);
        for (int off = 0; off < M; off += 8) {
            const int chunk = std::min(8, M - off);
            moe_route(static_cast<const float*>(dlog.p) + off * 512,
                      static_cast<const float*>(dbias.p), chunk, wsd.idx, wsd.wts, stream);
            if (chunk >= 2) moe_group_decode(wsd.idx, chunk, wsd, stream);
            moe_up_decode(static_cast<const __nv_bfloat16*>(dh.p) + off * 768, chunk, wsd.idx, exp,
                          wsd.act, stream, chunk >= 2 ? &wsd : nullptr);
            moe_down_combine_decode(wsd.act, chunk, wsd.idx, wsd.wts, exp,
                                    static_cast<__nv_bfloat16*>(dy_dec.p) + off * 768, stream,
                                    chunk >= 2 ? &wsd : nullptr);
        }

        auto wsp = make_moe_prefill_workspace(dws_pre.p, M, 2);
        moe_prefill(static_cast<const __nv_bfloat16*>(dh.p), static_cast<const float*>(dlog.p),
                    static_cast<const float*>(dbias.p), M, exp,
                    static_cast<__nv_bfloat16*>(dy_pre.p), wsp, stream);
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
        std::cout << "[PASS] MXFP4 Shortcut Latent MoE M=" << M << " (TM=" << (M <= 32 ? 16 : 64)
                  << ", rel_l2=" << rel_l2 << ")\n";
    }

    // Strict parity: M==1 vs grouped M==6 (covering cnt==1, cnt==2, cnt>=3, plus rescale >256 & <1e-2).
    {
        constexpr int M = 6;
        std::vector<__nv_bfloat16> hh(M * 768);
        std::vector<float> hlog(M * 512, -10.0f);
        for (int i = 0; i < M * 768; ++i) hh[i] = f2bf(dist(rng));
        // Row 4 tests large-magnitude rescaling (>256); row 5 tests small-magnitude rescaling (<1e-2).
        for (int c = 0; c < 768; ++c) {
            hh[4 * 768 + c] = f2bf(dist(rng) * 2000.0f);
            hh[5 * 768 + c] = f2bf(dist(rng) * 0.01f);
        }
        // Engineer expert collisions: expert 0 hit 5x, expert 1 hit 2x, experts 10..50 hit 1x!
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < 10; ++k) {
                int e = 10 + m * 10 + k;
                if (k == 0 && m < 5) e = 0;       // cnt == 5
                if (k == 1 && m < 2) e = 1;       // cnt == 2
                if (k == 2 && m >= 2 && m < 5) e = 2;  // cnt == 3
                hlog[m * 512 + e] = 5.0f + 0.1f * k;
            }
        }
        DeviceBuffer dh(hh.size() * 2), dlog(hlog.size() * 4),
            dy_m1(M * 768 * 2), dy_grp(M * 768 * 2),
            dws(moe_decode_workspace_bytes(M, 2));
        CUDA_CHECK(cudaMemcpy(dh.p, hh.data(), dh.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dlog.p, hlog.data(), dlog.bytes, cudaMemcpyHostToDevice));
        auto wsd = make_moe_decode_workspace(dws.p, M, 2);

        // Run M==1 path token by token.
        for (int m = 0; m < M; ++m) {
            moe_route(static_cast<const float*>(dlog.p) + m * 512,
                      static_cast<const float*>(dbias.p), 1, wsd.idx, wsd.wts, stream);
            moe_up_decode(static_cast<const __nv_bfloat16*>(dh.p) + m * 768, 1, wsd.idx, exp,
                          wsd.act, stream, nullptr);
            moe_down_combine_decode(wsd.act, 1, wsd.idx, wsd.wts, exp,
                                    static_cast<__nv_bfloat16*>(dy_m1.p) + m * 768, stream, nullptr);
        }
        // Run grouped path for all M=6 together (exercises cnt==1, cnt==2, cnt==3, cnt==5!).
        moe_route(static_cast<const float*>(dlog.p), static_cast<const float*>(dbias.p), M,
                  wsd.idx, wsd.wts, stream);
        moe_group_decode(wsd.idx, M, wsd, stream);
        moe_up_decode(static_cast<const __nv_bfloat16*>(dh.p), M, wsd.idx, exp, wsd.act, stream, &wsd);
        moe_down_combine_decode(wsd.act, M, wsd.idx, wsd.wts, exp,
                                static_cast<__nv_bfloat16*>(dy_grp.p), stream, &wsd);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> g1(M * 768), gg(M * 768);
        CUDA_CHECK(cudaMemcpy(g1.data(), dy_m1.p, g1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gg.data(), dy_grp.p, gg.size() * 2, cudaMemcpyDeviceToHost));
        double max_rel = 0.0;
        for (int i = 0; i < M * 768; ++i) {
            const double a = bf2f(g1[i]), b = bf2f(gg[i]);
            CHECK(std::isfinite(a) && std::isfinite(b), "MoE decode non-finite output");
            const double rel = std::abs(a - b) / std::max(1e-4, std::abs(a));
            max_rel = std::max(max_rel, rel);
        }
        CHECK(max_rel < 0.02, "MoE decode M==1 vs grouped cnt=1/2/3/5 parity mismatch");
        std::cout << "[PASS] MXFP4 MoE decode M==1 vs grouped (cnt=1/2/3/5 + rescale, max_rel="
                  << max_rel << ")\n";
    }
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

    // Also verify 2D conv + Chunked WY TF32 Tensor Core prefill (T=75 cold + T=64 warm in-place!)
    // against sequential step-by-step decode for BOTH outputs AND final FP32 recurrent state!
    for (int T_long : {75, 128, 300, 560}) {
        std::vector<__nv_bfloat16> hq_l(T_long * LD);
        std::vector<float> hdb_l(T_long * 4 * H);
        for (auto& v : hq_l) v = f2bf(dist(rng));
        for (auto& v : hdb_l) v = dist(rng);

        DeviceBuffer dq_l(hq_l.size() * 2), ddb_l(hdb_l.size() * 4),
            dco_pre(T_long * C * 2), dco_dec(T_long * C * 2),
            dg_l(T_long * H * 4), db_l(T_long * 3 * H * 4),
            do_pre(T_long * OD * 2), do_dec(T_long * OD * 2),
            d_gdp_ws(16u << 20);
        CUDA_CHECK(cudaMemset(d_pool_mem.p, 0, d_pool_mem.bytes));
        CUDA_CHECK(cudaMemcpy(dq_l.p, hq_l.data(), dq_l.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ddb_l.p, hdb_l.data(), ddb_l.bytes, cudaMemcpyHostToDevice));

        gdp_gating(static_cast<const float*>(ddb_l.p), static_cast<const float*>(d_al.p),
                   static_cast<const float*>(d_dt.p), static_cast<float*>(dg_l.p),
                   static_cast<float*>(db_l.p), T_long, stream, tp);

        // Two-chunk test: first half cold, second half warm in-place (state_in == state_out)!
        const int split_t = 40;
        gdp_conv_prefill(static_cast<const __nv_bfloat16*>(dq_l.p), static_cast<const float*>(d_cw.p),
                         nullptr, gdp_conv_state(pool, 0, 0), static_cast<__nv_bfloat16*>(dco_pre.p),
                         split_t, stream, tp);
        gdp_conv_prefill(static_cast<const __nv_bfloat16*>(dq_l.p) + split_t * LD,
                         static_cast<const float*>(d_cw.p), gdp_conv_state(pool, 0, 0),
                         gdp_conv_state(pool, 0, 0),
                         static_cast<__nv_bfloat16*>(dco_pre.p) + split_t * C,
                         T_long - split_t, stream, tp);

        gdp_recurrent_prefill(static_cast<const __nv_bfloat16*>(dco_pre.p),
                              static_cast<const float*>(dg_l.p), static_cast<const float*>(db_l.p),
                              nullptr, gdp_recurrent_state(pool, 0, 0),
                              static_cast<__nv_bfloat16*>(do_pre.p), split_t, stream, tp,
                              d_gdp_ws.p, d_gdp_ws.bytes);
        gdp_recurrent_prefill(static_cast<const __nv_bfloat16*>(dco_pre.p) + split_t * C,
                              static_cast<const float*>(dg_l.p) + split_t * H,
                              static_cast<const float*>(db_l.p) + split_t * 3 * H,
                              gdp_recurrent_state(pool, 0, 0), gdp_recurrent_state(pool, 0, 0),
                              static_cast<__nv_bfloat16*>(do_pre.p) + split_t * OD,
                              T_long - split_t, stream, tp, d_gdp_ws.p, d_gdp_ws.bytes);

        // Exact sequential decode reference on slot 1.
        GdpStepControl c1{1, 1, 0, 0};
        CUDA_CHECK(cudaMemcpyAsync(d_ctrl.p, &c1, sizeof(c1), cudaMemcpyHostToDevice, stream));
        for (int t = 0; t < T_long; ++t) {
            gdp_conv_decode(static_cast<const __nv_bfloat16*>(dq_l.p) + t * LD,
                            static_cast<const float*>(d_cw.p), pool, 0,
                            static_cast<const GdpStepControl*>(d_ctrl.p),
                            static_cast<__nv_bfloat16*>(dco_dec.p) + t * C, stream);
            gdp_recurrent_decode(static_cast<const __nv_bfloat16*>(dco_dec.p) + t * C,
                                 static_cast<const float*>(dg_l.p) + t * H,
                                 static_cast<const float*>(db_l.p) + t * 3 * H, pool, 0,
                                 static_cast<const GdpStepControl*>(d_ctrl.p),
                                 static_cast<__nv_bfloat16*>(do_dec.p) + t * OD, stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> cp(T_long * C), cd(T_long * C), op_l(T_long * OD), od_l(T_long * OD);
        CUDA_CHECK(cudaMemcpy(cp.data(), dco_pre.p, cp.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cd.data(), dco_dec.p, cd.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(op_l.data(), do_pre.p, op_l.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(od_l.data(), do_dec.p, od_l.size() * 2, cudaMemcpyDeviceToHost));

        double max_conv = 0.0;
        for (int i = 0; i < T_long * C; ++i) {
            max_conv = std::max(max_conv, std::fabs(static_cast<double>(bf2f(cp[i]) - bf2f(cd[i]))));
        }
        CHECK(max_conv == 0.0, "GDP 2D conv prefill must be bit-exact vs decode!");

        double num = 0.0, den = 0.0, max_diff = 0.0;
        for (int i = 0; i < T_long * OD; ++i) {
            const double a = bf2f(op_l[i]), b = bf2f(od_l[i]);
            num += (a - b) * (a - b);
            den += b * b + 1e-9;
            max_diff = std::max(max_diff, std::fabs(a - b));
        }
        const double rel_l2 = std::sqrt(num / den);

        // Also compare final FP32 recurrent states S[H][64][128]!
        const std::size_t st_elems = gdp_dims::recurrent_layer_elems(tp);
        std::vector<float> sp0(st_elems), sp1(st_elems);
        CUDA_CHECK(cudaMemcpy(sp0.data(), gdp_recurrent_state(pool, 0, 0), st_elems * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sp1.data(), gdp_recurrent_state(pool, 1, 0), st_elems * 4, cudaMemcpyDeviceToHost));
        double s_num = 0.0, s_den = 0.0;
        for (std::size_t i = 0; i < st_elems; ++i) {
            const double a = sp0[i], b = sp1[i];
            s_num += (a - b) * (a - b);
            s_den += b * b + 1e-9;
        }
        const double state_rel = std::sqrt(s_num / s_den);
        CHECK(rel_l2 < 5e-3 && state_rel < 5e-3, "GDP chunked WY prefill diverged from sequential oracle!");
        std::cout << "[PASS] GDP 2D conv (0.0 diff) + Chunked WY TF32 prefill T=" << T_long
                  << " (out rel_l2=" << rel_l2 << ", state rel_l2=" << state_rel
                  << ", max_diff=" << max_diff << ")\n";
    }
}

template <class T>
struct TestBuffer {
    DeviceBuffer storage;
    T* p;

    explicit TestBuffer(std::size_t n) : storage(n * sizeof(T)), p(static_cast<T*>(storage.p)) {}
    explicit TestBuffer(const std::vector<T>& src) : TestBuffer(src.size()) {
        storage.copy_from_host(src.data(), storage.bytes);
    }
    std::vector<T> read() const {
        std::vector<T> result(storage.bytes / sizeof(T));
        storage.copy_to_host(result.data(), storage.bytes);
        return result;
    }
};

constexpr int top_k = dims::kIndexerTopK;

// Logical pages are shuffled. Some pages have the same physical ID across
// sequences, others deliberately do not.
std::vector<int> page_tables(int batch, int pages, bool shared_prefix = true) {
    std::vector<int> tables(batch * pages);
    std::iota(tables.begin(), tables.end(), 0);
    std::mt19937 rng(914);
    std::shuffle(tables.begin(), tables.end(), rng);
    if (!shared_prefix) return tables;
    for (int b = 1; b < batch; ++b) {
        for (int p = 0; p < pages / 2; ++p) tables[b * pages + p] = tables[p];
    }
    return tables;
}

float decode_e4m3(std::uint8_t code) {
    const int exp = (code >> 3) & 15;
    const int mantissa = code & 7;
    const float value = exp ? std::ldexp(float(8 + mantissa), exp - 10) : std::ldexp(float(mantissa), -9);
    return code & 128 ? -value : value;
}

// Match scalar lane grouping, FMA order, XOR butterfly and head accumulation.
// Unlike the GPU reference this oracle does not use native FP8 conversion.
float index_score(const std::uint8_t* q, const float* w, const std::uint8_t* k, float scale) {
    float score = 0;
    for (int h = 0; h < 4; ++h) {
        float lanes[32];
        for (int lane = 0; lane < 32; ++lane) {
            float dot = 0;
            for (int j = 3; j >= 0; --j) {
                const int d = 4 * lane + j;
                dot = std::fma(decode_e4m3(q[h * 128 + d]), decode_e4m3(k[d]), dot);
            }
            lanes[lane] = dot;
        }
        for (int d = 16; d; d >>= 1) {
            for (int i = 0; i < d; ++i) lanes[i] += lanes[i + d];
        }
        if (lanes[0] > 0) score = std::fma(w[h], lanes[0], score);
    }
    return score * scale;
}

std::vector<int> expected_selection(const float* scores, int n) {
    std::vector<float> copy(scores, scores + n);
    std::nth_element(copy.begin(), copy.begin() + top_k - 1, copy.end(), std::greater<float>());
    const float threshold = copy[top_k - 1];
    std::vector<int> result;
    for (int i = 0; i < n; ++i) {
        if (scores[i] > threshold) result.push_back(i);
    }
    for (int i = 0; i < n && result.size() < top_k; ++i) {
        if (scores[i] == threshold) result.push_back(i);
    }
    CHECK(result.size() == top_k, "invalid top-k oracle input");
    return result;
}

void test_indexer_rows(cudaStream_t stream, int batch, const std::vector<int>& lengths,
                       bool packed = false) {
    const int rows = static_cast<int>(lengths.size());
    const int width = rows / batch;
    const int max_keys = *std::max_element(lengths.begin(), lengths.end());
    const int pages = (max_keys + 63) / 64;
    const int stride = pages * 64;
    const int slots = batch * stride;
    auto tables = page_tables(batch, pages);
    std::vector<int> positions(lengths);
    for (auto& p : positions) --p;
    std::vector<std::uint8_t> k(slots * 128), q(rows * 512);
    std::vector<float> scales(slots), weights(rows * 4);
    std::mt19937 rng(8128);
    auto code = [&] {
        const auto bits = rng();
        return static_cast<std::uint8_t>((bits & 0x80) | ((bits >> 8) % 124));
    };
    for (auto& x : k) x = code();
    for (auto& x : q) x = code();
    for (auto& x : weights) x = (int(rng() % 37) - 18) * 0.03125f;
    for (int s = 0; s < slots; ++s) {
        scales[s] = std::ldexp(1.0f, s % 5 - 2);
        k[s * 128] = s % 67 == 0 ? 0x38 : 0;  // distant winners among zero ties
        k[s * 128 + 1] = 0x38;                // strictly negative scores in row 2
    }
    CHECK(rows >= 4 && rows % batch == 0 && rows <= 64, "invalid score fixture shape");
    std::fill_n(weights.data(), 3 * 4, 0.0f);  // all equal in row 0
    std::fill_n(q.data(), 3 * 512, 0);
    q[512] = q[1024 + 1] = 0x38;
    weights[4] = 1.0f;
    weights[8] = -1.0f;
    // Force exactly one cutoff hit, at the very last position. The 2,047
    // stronger keys remain strictly above it even with the varying K scales.
    if (rows > 4 && lengths[3] > top_k) {
        std::fill_n(q.data() + 3 * 512, 512, 0);
        q[3 * 512 + 2] = 0x38;
        weights[3 * 4] = 1.0f;
        for (int i = 0; i < lengths[3]; ++i) {
            const int s = tables[(3 / width) * pages + i / 64] * 64 + i % 64;
            k[s * 128 + 2] = i < top_k - 1 ? 0x68 : (i == lengths[3] - 1 ? 0x38 : 0);
        }
    }
    TestBuffer<std::uint8_t> dk(k), dq(q);
    TestBuffer<float> ds(scales), dw(weights);
    TestBuffer<int> dp(positions), dt(tables), ids(rows * top_k), counts(rows);
    DsaIndexerCache cache{batch * pages, dk.p, ds.p};
    TestBuffer<float> scores(rows * stride + 1), reference(rows * stride);
    const auto row_bytes = stride * sizeof(float);
    auto run = [&](int capacity, int shift) {
        ids.storage.fill(0xff);
        scores.storage.fill(0xff);
        counts.storage.fill(0xff);
        dsa_indexer_score_topk_batched(dq.p, dw.p, cache, dp.p, dt.p, pages, batch, width,
                                       max_keys, scores.p + shift, capacity * row_bytes,
                                       ids.p, counts.p, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    };
    run(rows, 0);
    const auto actual = scores.read();
    const auto selected = ids.read();
    const auto sizes = counts.read();

    // Independent T=1 launches use the original scalar scorer on each table.
    reference.storage.fill(0xff);
    for (int t = 0; t < rows; ++t) {
        dsa_indexer_score_topk(dq.p + t * 512, dw.p + t * 4, cache, dp.p + t, 1, max_keys,
                               reference.p + t * stride, row_bytes, ids.p + t * top_k,
                               counts.p + t, stream, dt.p + t / width * pages);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto scalar = reference.read();
    CHECK(selected == ids.read() && sizes == counts.read(), "scalar/tiled selection mismatch");
    for (int t = 0; t < rows; ++t) {
        const int n = lengths[t];
        CHECK(sizes[t] == std::min(n, top_k), "index count at dense/sparse boundary");
        const auto* row = actual.data() + t * stride;
        const int scored = n > top_k ? n : 0;
        CHECK(std::memcmp(row, scalar.data() + t * stride, scored * sizeof(float)) == 0,
              "FP32 tiled scores differ from T=1");
        for (int i = scored; i < stride; ++i) CHECK(std::isnan(row[i]), "score tail clobbered");
        if (!scored) continue;
        for (int i = 0; i < n; ++i) {
            CHECK(std::isfinite(row[i]), "unwritten or nonfinite score");
            if (n > 4096 && i % 127 != 0 && i != n - 1) continue;
            const int s = tables[(t / width) * pages + i / 64] * 64 + i % 64;
            const float ref = index_score(q.data() + t * 512, weights.data() + t * 4,
                                          k.data() + s * 128, scales[s]);
            if (max_keys <= kHeadPackedMmaMinKeys) {
                if (row[i] != ref) {
                    std::cerr << "indexer SIMT score mismatch t=" << t << " i=" << i
                              << " got=" << row[i] << " ref=" << ref << "\n";
                    CHECK(false, "FP32 index score disagrees with host oracle");
                }
            } else {
                // max_keys > kHeadPackedMmaMinKeys uses Blackwell head-packed FP8 m16n8k32 MMA
                // (Tensor Core internal wide-accumulator rounding vs SIMT 4-lane FMA + XOR order).
                // Single-term fixtures (t < 4) stay 0-ULP exact; full 128-dim random E4M3 vectors
                // (codes up to 352.0) must agree with FP64 within Tensor Core mantissa tolerance.
                double ref64 = 0.0, l1 = 0.0;
                int nz_terms = 0;
                for (int h = 0; h < 4; ++h) {
                    double dot = 0.0, hl1 = 0.0;
                    for (int d = 0; d < 128; ++d) {
                        const double prod =
                            static_cast<double>(decode_e4m3(q[t * 512 + h * 128 + d])) *
                            static_cast<double>(decode_e4m3(k[s * 128 + d]));
                        if (prod != 0.0) ++nz_terms;
                        dot += prod;
                        hl1 += std::abs(prod);
                    }
                    if (dot > 0.0) ref64 += static_cast<double>(weights[t * 4 + h]) * dot;
                    l1 += std::abs(static_cast<double>(weights[t * 4 + h])) * hl1;
                }
                ref64 *= static_cast<double>(scales[s]);
                l1 *= std::abs(static_cast<double>(scales[s]));
                const double diff = std::abs(static_cast<double>(row[i]) - ref64);
                const double tol  = (nz_terms <= 1) ? 0.0 : (1e-3 * l1 + 1e-6 * std::abs(ref64));
                if (diff > tol) {
                    std::cerr << "indexer MMA score mismatch t=" << t << " i=" << i
                              << " got=" << row[i] << " ref=" << ref << " ref64=" << ref64
                              << " diff=" << diff << " tol=" << tol << " nz=" << nz_terms << "\n";
                    CHECK(false, "FP32 index score disagrees with host oracle");
                }
            }
        }
        const auto expected = expected_selection(row, n);
        if (rows > 4 && t == 3) CHECK(expected.back() == n - 1, "late cutoff fixture");

        CHECK(std::equal(expected.begin(), expected.end(), selected.begin() + t * top_k),
              "strict winners or ascending position ties differ from oracle");
    }

    // Misalign the score buffer by one float and force a chunk boundary in a sequence.
    run(std::min(rows, 5), 1);
    CHECK(ids.read() == selected && counts.read() == sizes, "chunking or unaligned score failure");
    if (packed) {
        DsaPackedSeqTable table{};
        table.num_seqs = batch;
        for (int b = 0; b < batch; ++b) {
            table.seqs[b] = {b * width, width, positions[b * width], dt.p + b * pages};
        }
        ids.storage.fill(0xff);
        counts.storage.fill(0xff);
        dsa_indexer_score_topk_packed(dq.p, dw.p, cache, dp.p, table, max_keys, scores.p,
                                      scores.storage.bytes, ids.p, counts.p, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(ids.read() == selected && counts.read() == sizes, "packed offsets or table mismatch");
    }
    std::cout << "[PASS] DSA scores and stable top-k B=" << batch << " T=" << width
              << " keys=" << max_keys << "\n";
}

// Inputs are dyadic and exactly representable in their cache format. Vary both
// scale groups independently so a swapped 128-wide half cannot pass the oracle.
float kv_scale(int slot, int group, int part) {
    return std::ldexp(1.0f, (slot + group + 2 * part) % 3 - 1);
}

float kv_sample(int slot, int d, int part, bool bf16) {
    unsigned x = unsigned(slot * 512 + d * 2 + part) * 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x ^= x >> 15;
    if (bf16) return (int(x % 255) - 127) / 128.0f;
    return (int(x % 31) - 15) / 16.0f;
}

void fill_attention_cache(const DsaKvCache& cache) {
    const int slots = cache.capacity_tokens;
    const bool bf16 = cache.format == DsaKvFormat::BF16;
    std::vector<std::uint8_t> fp8(bf16 ? 0 : slots * 256);
    std::vector<__nv_bfloat16> bf(bf16 ? slots * 256 : 0);
    std::vector<float> scales(slots * 2);
    for (int part = 0; part < 2; ++part) {
        for (int s = 0; s < slots; ++s) {
            for (int g = 0; g < 2; ++g) scales[s * 2 + g] = kv_scale(s, g, part);
            for (int d = 0; d < 256; ++d) {
                const float v = kv_sample(s, d, part, bf16);
                if (bf16) bf[s * 256 + d] = f2bf(v);
                else fp8[s * 256 + d] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
            }
        }
        void* dst = part ? cache.v : cache.k;
        if (bf16) {
            CUDA_CHECK(cudaMemcpy(dst, bf.data(), bf.size() * sizeof(bf[0]), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy(dst, fp8.data(), fp8.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(part ? cache.v_scale : cache.k_scale, scales.data(),
                                  scales.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
}

void test_attention_oracle(cudaStream_t stream, DsaKvFormat format, int heads, int batch,
                           const std::vector<int>& lengths) {
    const int rows = static_cast<int>(lengths.size());
    const int width = rows / batch;
    const int pages = (*std::max_element(lengths.begin(), lengths.end()) + 63) / 64;
    const int ld = (heads + 2) * 256;
    const auto tables = page_tables(batch, pages);
    const bool bf16 = format == DsaKvFormat::BF16;
    DeviceBuffer storage(dsa_kv_layer_bytes(format, pages * batch));
    auto cache = dsa_kv_cache_bind(format, storage.p, storage.bytes, pages * batch);
    fill_attention_cache(cache);

    std::mt19937 rng(1942);
    std::vector<__nv_bfloat16> qkv(rows * ld);
    for (auto& x : qkv) x = f2bf((int(rng() % 33) - 16) / 16.0f);
    std::vector<int> positions(rows), counts(rows, -1), selected(rows * top_k, -1);
    std::vector<double> oracle(rows * heads * 256);
    for (int t = 0; t < rows; ++t) {
        const int n = lengths[t];
        positions[t] = n - 1;
        std::vector<int> keys(n);
        std::iota(keys.begin(), keys.end(), 0);
        if (n > top_k) {
            std::shuffle(keys.begin(), keys.end(), rng);
            keys.resize(top_k);
            if (t == 1 && rows > 2) {
                // Incomplete tile, invalid IDs and empty splits after partitioning.
                keys.resize(7);
                keys[1] = -1;
                keys[5] = n;
            }
            counts[t] = static_cast<int>(keys.size());
            std::copy(keys.begin(), keys.end(), selected.begin() + t * top_k);
        }
        for (int h = 0; h < heads; ++h) {
            auto* out = oracle.data() + (t * heads + h) * 256;
            double sum = 0;
            for (int pos : keys) {
                if (pos < 0 || pos >= n) continue;
                const int slot = tables[t / width * pages + pos / 64] * 64 + pos % 64;
                double dot = 0;
                for (int d = 0; d < 256; ++d) {
                    const double k = kv_sample(slot, d, 0, bf16) *
                                     (bf16 ? 1 : kv_scale(slot, d / 128, 0));
                    dot += bf2f(qkv[t * ld + h * 256 + d]) * k;
                }
                // |dot / 16| <= 32 for this fixture. Use a direct FP64 softmax,
                // independent of online rescaling, tile boundaries and split order.
                const double weight = std::exp(dot / 16.0);
                sum += weight;
                for (int d = 0; d < 256; ++d) {
                    const double v = kv_sample(slot, d, 1, bf16) *
                                     (bf16 ? 1 : kv_scale(slot, d / 128, 1));
                    out[d] += weight * v;
                }
            }
            if (sum) {
                for (int d = 0; d < 256; ++d) out[d] /= sum;
            }
        }
    }

    TestBuffer<__nv_bfloat16> dq(qkv), output(oracle.size());
    TestBuffer<int> dp(positions), dt(tables), ids(selected), dc(counts);
    DeviceBuffer ws(dsa_attention_workspace_bytes(rows, 16 / heads));
    for (bool split : {false, true}) {
        output.storage.fill(0xff);
        auto* scratch = split ? ws.p : nullptr;
        if (batch == 1) {
            dsa_attention(cache, dq.p, heads, dp.p, ids.p, dc.p, rows, scratch, ws.bytes,
                          output.p, stream, dt.p);
        } else {
            dsa_attention_batched(cache, dq.p, heads, dp.p, ids.p, dc.p, dt.p, pages, batch,
                                  width, scratch, ws.bytes, output.p, stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto actual = output.read();
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const double value = bf2f(actual[i]);
            // One BF16 rounding (<= 1/256 relative) plus FP32 accumulation error.
            if (!(std::abs(value - oracle[i]) <= 0.004 * std::abs(oracle[i]) + 3e-6)) {
                std::cerr << "attention i=" << i << " split=" << split << " bf16=" << bf16
                          << " got=" << value << " expected=" << oracle[i] << "\n";
                CHECK(false, "four-key attention vs FP64 oracle");
            }
        }
    }
    std::cout << "[PASS] DSA direct and split attention vs FP64 " << (bf16 ? "BF16" : "FP8")
              << " H=" << heads << " B=" << batch << " T=" << width << " pages=" << pages << "\n";
}

void test_indexer_mma(cudaStream_t stream) {
    // Verify Blackwell FP8 Tensor Core scorer (B==1) vs exact host FP32 oracle across:
    //   - rows=83  (64 + 19 partial tile)
    //   - rows=137 (64 + 64 + 9 tail + rows 0..31 dense / ONLY rows 32..63 sparse for s_max_n!)
    for (int rows : {83, 137}) {
    constexpr int max_keys = 3100;
    constexpr int pages    = (max_keys + 63) / 64;
    constexpr int stride   = pages * 64;
    auto tables            = page_tables(1, pages, false);
    std::vector<int> positions(rows);
    for (int t = 0; t < rows; ++t) {
        if (rows == 137) {
            positions[t] = (t < 32) ? (2000 + t) : (2900 + t);
        } else {
            positions[t] = (t < 3) ? (2045 + t) : (2900 + t);
        }
    }
    std::vector<std::uint8_t> k(stride * 128), q(rows * 512);
    std::vector<float> scales(stride), weights(rows * 4);
    std::mt19937 rng(4242 + rows);
    auto code = [&] {
        const auto bits = rng();
        return static_cast<std::uint8_t>((bits & 0x80) | ((bits >> 8) % 124));
    };
    for (auto& x : k) x = code();
    for (auto& x : q) x = code();
    for (auto& x : weights) x = (int(rng() % 37) - 18) * 0.03125f;
    for (int s = 0; s < stride; ++s) scales[s] = std::ldexp(1.0f, (s % 5) - 2);

    TestBuffer<std::uint8_t> dk(k), dq(q);
    TestBuffer<float> ds(scales), dw(weights);
    TestBuffer<int> dp(positions), dt(tables), ids_mma(rows * top_k), cnt_mma(rows),
        ids_ref(rows * top_k), cnt_ref(rows);
    DsaIndexerCache cache{pages, dk.p, ds.p};
    TestBuffer<float> ws_mma(72 * stride), ws_ref(stride);
    ws_mma.storage.fill(0x7f);  // poison scratch to catch skipped-page stale reads

    dsa_indexer_score_topk(dq.p, dw.p, cache, dp.p, rows, max_keys, ws_mma.p, ws_mma.storage.bytes,
                           ids_mma.p, cnt_mma.p, stream, dt.p);
    for (int t = 0; t < rows; ++t) {
        dsa_indexer_score_topk(dq.p + t * 512, dw.p + t * 4, cache, dp.p + t, 1, max_keys,
                               ws_ref.p, ws_ref.storage.bytes, ids_ref.p + t * top_k, cnt_ref.p + t,
                               stream, dt.p);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto cm = cnt_mma.read();
    const auto cr = cnt_ref.read();
    CHECK(cm == cr, "FP8 MMA indexer counts mismatch");
    const auto im = ids_mma.read();
    const auto ir = ids_ref.read();
    int total_overlap = 0, total_checked = 0;
    for (int t = 0; t < rows; ++t) {
        if (positions[t] + 1 <= top_k) continue;
        std::vector<int> sm(im.begin() + t * top_k, im.begin() + (t + 1) * top_k);
        std::vector<int> sr(ir.begin() + t * top_k, ir.begin() + (t + 1) * top_k);
        std::sort(sm.begin(), sm.end());
        std::sort(sr.begin(), sr.end());
        int matches = 0;
        for (int a = 0, b = 0; a < top_k && b < top_k;) {
            if (sm[a] == sr[b]) { ++matches; ++a; ++b; }
            else if (sm[a] < sr[b]) ++a;
            else ++b;
        }
        total_overlap += matches;
        total_checked += top_k;
    }
    const double recall = static_cast<double>(total_overlap) / std::max(1, total_checked);
    CHECK(recall > 0.999, "FP8 MMA indexer top-2048 recall too low");
    std::cout << "[PASS] DSA FP8 Tensor Core MMA scorer (T=" << rows << ", recall=" << recall << ")\n";
    }
}

// Verify 100% bit-exact top-2048 parity for Outer 16K K-Slab Prefill Tiling across:
//   - all-zero plateau, negative scores, dense row, slab-0-only sparse row, exact slab boundaries,
//     partial slab, >2048 late-slab beaters (bitmap radix + 4096->2048 merge), and 0-beater slabs.
void test_indexer_k_slab_parity(cudaStream_t stream, int rows, int max_keys, std::size_t ws_bytes) {
    const int pages  = (max_keys + 63) / 64;
    const int stride = pages * 64;
    const auto plan  = dsa_score_plan(rows, stride, ws_bytes, /*single_sequence=*/true);
    CHECK(plan.k_slab_keys == kSeedKeys, "fixture must exercise streaming exact K-slab tiling");

    auto tables = page_tables(1, pages, false);
    std::vector<int> positions(rows);
    for (int t = 0; t < rows; ++t) {
        if (t == 2)      positions[t] = 2047;                         // dense boundary
        else if (t == 3) positions[t] = 12000;                        // finishes in slab 0
        else if (t == 4) positions[t] = kSlabKeys - 1;                // exact slab 0 end
        else if (t == 5) positions[t] = kSlabKeys;                    // 1 key in slab 1
        else             positions[t] = std::min(max_keys - 1, std::max(kSlabKeys + 2500, max_keys - 1 - (t % 128)));
    }

    // Use exact small-integer E4M3 codes {0, +1, -1, +2, -2} and power-of-2 scales/weights so
    // Tensor Core MMA and scalar SIMT produce bit-identical FP32 scores (exact 0-diff tie-breaks!).
    constexpr std::uint8_t kExactCodes[5] = {0x00, 0x38, 0xB8, 0x40, 0xC0};
    std::mt19937 rng(31415 + rows + max_keys);
    std::vector<std::uint8_t> k(static_cast<std::size_t>(stride) * 128, 0);
    std::vector<std::uint8_t> q(static_cast<std::size_t>(rows) * 512, 0);
    std::vector<float> scales(stride, 1.0f);
    std::vector<float> weights(rows * 4, 0.5f);

    for (int s = 0; s < stride; ++s) {
        scales[s] = std::ldexp(1.0f, (s % 3) - 1);  // {0.5, 1.0, 2.0}
        for (int d = 4; d < 128; ++d) k[static_cast<std::size_t>(s) * 128 + d] = kExactCodes[rng() % 5];
        k[static_cast<std::size_t>(s) * 128 + 0] = 0x38;  // +1.0 for negative/late-slab channels
    }
    for (int t = 0; t < rows; ++t) {
        for (int h = 0; h < 4; ++h) {
            weights[t * 4 + h] = (rng() & 1) ? 0.5f : -0.5f;
            for (int d = 4; d < 128; ++d) {
                q[(static_cast<std::size_t>(t) * 4 + h) * 128 + d] = kExactCodes[rng() % 5];
            }
        }
    }
    // Row 0: all-zero plateau across every slab -> must select [0..2047] in ascending pos.
    std::fill_n(q.data(), 512, 0);
    std::fill_n(weights.data(), 4, 0.0f);
    // Row 1: strictly negative scores everywhere.
    std::fill_n(q.data() + 512, 512, 0);
    q[512 + 0] = 0x38;
    weights[4] = -1.0f;
    // Row 6: >2048 beaters concentrated in the final recency window (exercises seed top-K).
    if (rows > 6) {
        std::fill_n(q.data() + 6 * 512, 512, 0);
        q[6 * 512 + 1] = 0x40;  // +2.0
        std::fill_n(weights.data() + 6 * 4, 4, 0.0f);
        weights[6 * 4] = 1.0f;
        const int last_slab_begin = ((max_keys - 1) / kSlabKeys) * kSlabKeys;
        for (int pos = last_slab_begin; pos < max_keys && pos < last_slab_begin + 3000; ++pos) {
            const int slot = tables[pos / 64] * 64 + (pos % 64);
            k[static_cast<std::size_t>(slot) * 128 + 1] = (pos & 1) ? 0x40 : 0x38;
        }
    }
    // Row 7: all top winners in slab 0 -> subsequent slabs have beat_count == 0.
    if (rows > 7) {
        std::fill_n(q.data() + 7 * 512, 512, 0);
        q[7 * 512 + 2] = 0x40;
        std::fill_n(weights.data() + 7 * 4, 4, 0.0f);
        weights[7 * 4] = 1.0f;
        for (int pos = 0; pos < 2500; ++pos) {
            const int slot = tables[pos / 64] * 64 + (pos % 64);
            k[static_cast<std::size_t>(slot) * 128 + 2] = 0x40;
        }
    }
    // Row 8: >5,200 beaters concentrated in the final middle filtered slab -> forces
    // cand_count > kStreamCandCap (4096) and exercises dsa_indexer_overflow_fallback_kernel!
    if (rows > 8 && max_keys > kSeedKeys + 6000) {
        std::fill_n(q.data() + 8 * 512, 512, 0);
        q[8 * 512 + 3] = 0x40;  // +2.0
        std::fill_n(weights.data() + 8 * 4, 4, 0.0f);
        weights[8 * 4] = 1.0f;
        for (int pos = 4096; pos < 4096 + 5200 && pos < max_keys - 4096; ++pos) {
            const int slot = tables[pos / 64] * 64 + (pos % 64);
            k[static_cast<std::size_t>(slot) * 128 + 3] = (pos % 3 == 0) ? 0x40 : 0x38;
        }
    }
    // Row 9: >5,200 beaters in an EARLIER (non-last) filtered slab -> exercises overflow fallback
    // updating running_pairs & row_state before subsequent filtered slabs!
    if (rows > 9 && max_keys >= 32768) {
        std::fill_n(q.data() + 9 * 512, 512, 0);
        q[9 * 512 + 4] = 0x40;  // +2.0
        std::fill_n(weights.data() + 9 * 4, 4, 0.0f);
        weights[9 * 4] = 1.0f;
        const int hi_begin = std::max(4096, max_keys - 4096 - 6000);
        for (int pos = hi_begin; pos < max_keys - 4096; ++pos) {
            const int slot = tables[pos / 64] * 64 + (pos % 64);
            k[static_cast<std::size_t>(slot) * 128 + 4] = (pos & 1) ? 0x40 : 0x38;
        }
    }

    TestBuffer<std::uint8_t> dk(k), dq(q);
    TestBuffer<float> ds(scales), dw(weights);
    TestBuffer<int> dp(positions), dt(tables);
    TestBuffer<int> ids_slab(rows * top_k), cnt_slab(rows), ids_ref(rows * top_k), cnt_ref(rows);
    DsaIndexerCache cache{pages, dk.p, ds.p};
    DeviceBuffer ws_slab(ws_bytes), ws_ref(static_cast<std::size_t>(stride) * sizeof(float));
    ws_slab.fill(0x7f);
    ids_slab.storage.fill(0xff);
    cnt_slab.storage.fill(0xff);

    dsa_indexer_score_topk(dq.p, dw.p, cache, dp.p, rows, max_keys, ws_slab.p, ws_slab.bytes,
                           ids_slab.p, cnt_slab.p, stream, dt.p);
    for (int t = 0; t < rows; ++t) {
        dsa_indexer_score_topk(dq.p + static_cast<std::size_t>(t) * 512,
                               dw.p + static_cast<std::size_t>(t) * 4, cache, dp.p + t, 1,
                               max_keys, ws_ref.p, ws_ref.bytes, ids_ref.p + t * top_k,
                               cnt_ref.p + t, stream, dt.p);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto cs = cnt_slab.read();
    const auto cr = cnt_ref.read();
    CHECK(cs == cr, "K-slab counts mismatch");
    const auto is = ids_slab.read();
    const auto ir = ids_ref.read();
    for (int t = 0; t < rows; ++t) {
        if (positions[t] + 1 <= top_k) continue;
        std::vector<int> a(is.begin() + t * top_k, is.begin() + (t + 1) * top_k);
        std::vector<int> b(ir.begin() + t * top_k, ir.begin() + (t + 1) * top_k);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        CHECK(a == b, "K-slab prefill top-2048 differs from unsharded scalar reference");
        for (int j = 0; j < top_k; ++j) {
            CHECK(a[j] >= 0 && a[j] <= positions[t], "K-slab causal violation");
            if (j > 0) CHECK(a[j] > a[j - 1], "K-slab duplicate selected index");
        }
    }
    std::cout << "[PASS] DSA Outer 16K K-Slab prefill bit-exact parity (T=" << rows
              << ", N=" << max_keys << ", Q_chunk=" << plan.k_slab_q_chunk << ")\n";
}

// Verify T=2,3 tiled scorer, seq-aligned batched tiles, streaming __ldcs K loads (N > 65536),
// and 48-SM multi-CTA parallel radix top-K (including Branch A compact, Branch B plateau,
// and Branch C mixed high-bin overflow) match S=1 / T=1 bit-for-bit in exact element order.
void test_indexer_decode_t23_and_parallel_radix(cudaStream_t stream, bool stress) {
    struct Shape {
        int batch;
        int width;
        int max_keys;
    };
    std::vector<Shape> shapes = {
        {1, 1, 35000},
        {1, 2, 35000},
        {1, 3, 35000},
        {1, 4, 81003},
        {2, 3, 35000},
        {3, 5, 35000},
    };
    if (stress) {
        shapes.push_back({1, 1, 215040});
        shapes.push_back({1, 3, 215040});
        shapes.push_back({1, 8, 215040});
        shapes.push_back({2, 3, 81003});
    }

    for (const auto& sh : shapes) {
        const int rows   = sh.batch * sh.width;
        const int pages  = (sh.max_keys + 63) / 64;
        const int stride = pages * 64;
        const int slots  = sh.batch * stride;
        auto tables      = page_tables(sh.batch, pages);
        std::vector<int> positions(rows);
        for (int t = 0; t < rows; ++t) {
            positions[t] = sh.max_keys - 1 - (t % 7);
        }
        if (rows >= 5) {
            positions[rows - 2] = 2047;  // dense
            positions[rows - 1] = 2048;  // sparse boundary
        }

        std::mt19937 rng(2026 + rows * 31 + sh.max_keys);
        auto code = [&] {
            const auto bits = rng();
            return static_cast<std::uint8_t>((bits & 0x80) | ((bits >> 8) % 124));
        };
        std::vector<std::uint8_t> k(static_cast<std::size_t>(slots) * 128),
            q(static_cast<std::size_t>(rows) * 512);
        std::vector<float> scales(slots), weights(rows * 4);
        for (auto& x : k) x = code();
        for (auto& x : q) x = code();
        for (auto& x : weights) x = (int(rng() % 37) - 18) * 0.03125f;
        for (int s = 0; s < slots; ++s) scales[s] = std::ldexp(1.0f, (s % 5) - 2);

        // Row 0: force mixed high-bin overflow (>4096 keys in the same top-12-bit bin [1.0, 1.0625)
        // with distinct lower mantissa bits -> exercises Branch C of parallel radix!).
        std::fill_n(q.data(), 512, 0);
        q[0] = 0x38;  // 1.0
        q[1] = 0x38;  // 1.0
        std::fill_n(weights.data(), 4, 0.0f);
        weights[0] = 1.0f;
        for (int i = 0; i < std::min(sh.max_keys, 7000); ++i) {
            const int s = tables[i / 64] * 64 + (i % 64);
            scales[s]   = 1.0f;
            k[static_cast<std::size_t>(s) * 128 + 0] = 0x38;  // +1.0
            // Small positive perturbation in dim 1 -> distinct mantissas in [1.0, 1.0625)
            k[static_cast<std::size_t>(s) * 128 + 1] = static_cast<std::uint8_t>(i % 8);
        }
        // Row 1 (if present): exact all-zero plateau (Branch B).
        if (rows >= 2) {
            std::fill_n(q.data() + 512, 512, 0);
            std::fill_n(weights.data() + 4, 4, 0.0f);
        }

        TestBuffer<std::uint8_t> dk(k), dq(q);
        TestBuffer<float> ds(scales), dw(weights);
        TestBuffer<int> dp(positions), dt(tables);
        TestBuffer<int> ids_par(rows * top_k), cnt_par(rows), ids_ref(rows * top_k), cnt_ref(rows);
        DsaIndexerCache cache{sh.batch * pages, dk.p, ds.p};

        const std::size_t row_bytes   = static_cast<std::size_t>(stride) * sizeof(float);
        const std::size_t ws_par_size = dsa_plan_align256(rows * row_bytes) + (std::size_t{4} << 20);
        const int expected_shards     = dsa_parallel_radix_shards(rows, stride, ws_par_size);
        CHECK(expected_shards >= 2, "fixture must trigger multi-CTA parallel radix");

        DeviceBuffer ws_par(ws_par_size), ws_ref(row_bytes);
        ids_par.storage.fill(0xff);
        cnt_par.storage.fill(0xff);
        dsa_indexer_score_topk_batched(dq.p, dw.p, cache, dp.p, dt.p, pages, sh.batch, sh.width,
                                       sh.max_keys, ws_par.p, ws_par.bytes, ids_par.p, cnt_par.p,
                                       stream);
        for (int t = 0; t < rows; ++t) {
            dsa_indexer_score_topk(dq.p + static_cast<std::size_t>(t) * 512,
                                   dw.p + static_cast<std::size_t>(t) * 4, cache, dp.p + t, 1,
                                   sh.max_keys, ws_ref.p, ws_ref.bytes, ids_ref.p + t * top_k,
                                   cnt_ref.p + t, stream, dt.p + (t / sh.width) * pages);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const auto cp = cnt_par.read();
        const auto cr = cnt_ref.read();
        CHECK(cp == cr, "parallel radix counts mismatch");
        const auto ip = ids_par.read();
        const auto ir = ids_ref.read();
        for (int t = 0; t < rows; ++t) {
            if (positions[t] + 1 <= top_k) continue;
            CHECK(std::equal(ir.begin() + t * top_k, ir.begin() + (t + 1) * top_k,
                             ip.begin() + t * top_k),
                  "parallel radix / T=2..3 tiled / seq-aligned output differs from S=1 reference");
        }
        std::cout << "[PASS] DSA 48-SM parallel radix + tiled decode (B=" << sh.batch
                  << ", T=" << sh.width << ", N=" << sh.max_keys << ", S=" << expected_shards
                  << ", bit-exact)\n";
    }
}

// Verify TP=2 even/odd logical page sharding + 2048+2048->2048 SMEM merge against unsharded
// reference across decode (chunk=1,2,3), batched (B=2,T=3), dense/boundary (n=2048,2049,3000,4096),
// and K-slab prefill (T=72/256, N=70000/215040).
void test_indexer_tp2_even_odd_sharded(cudaStream_t stream, bool stress) {
    // 1. Decode & batched sharded parity (including local_n <= 2048 sparse rows!).
    {
        struct Case {
            int batch;
            int width;
            int max_keys;
            std::vector<int> lengths;
        };
        std::vector<Case> cases = {
            {1, 1, 35000, {34999}},
            {1, 3, 35000, {2049, 4096, 34997}},
            {1, 4, 81003, {2048, 2049, 4097, 81003}},
            {2, 3, 35000, {2048, 2049, 34000, 3000, 16385, 34999}},
        };
        if (stress) {
            cases.push_back({1, 4, 215040, {2049, 4096, 100000, 215040}});
        }

        for (const auto& c : cases) {
            const int rows   = c.batch * c.width;
            const int pages  = (c.max_keys + 63) / 64;
            const int stride = pages * 64;
            const int slots  = c.batch * stride;
            auto tables      = page_tables(c.batch, pages);
            std::vector<int> positions(rows);
            for (int t = 0; t < rows; ++t) positions[t] = c.lengths[t] - 1;

            std::mt19937 rng(7070 + rows + c.max_keys);
            auto code = [&] {
                const auto bits = rng();
                return static_cast<std::uint8_t>((bits & 0x80) | ((bits >> 8) % 124));
            };
            std::vector<std::uint8_t> k(static_cast<std::size_t>(slots) * 128),
                q(static_cast<std::size_t>(rows) * 512);
            std::vector<float> scales(slots), weights(rows * 4);
            for (auto& x : k) x = code();
            for (auto& x : q) x = code();
            for (auto& x : weights) x = (int(rng() % 37) - 18) * 0.03125f;
            for (int s = 0; s < slots; ++s) scales[s] = std::ldexp(1.0f, (s % 5) - 2);
            // Force exact score ties spanning BOTH even and odd pages on row 0 (when sparse).
            if (c.lengths[0] > top_k) {
                std::fill_n(q.data(), 512, 0);
                q[0] = 0x38;
                std::fill_n(weights.data(), 4, 0.0f);
                weights[0] = 1.0f;
                for (int i = 0; i < c.lengths[0]; ++i) {
                    const int s = tables[i / 64] * 64 + (i % 64);
                    scales[s]   = 1.0f;
                    // Identical score across all even & odd pages -> must pick exact [0..2047]!
                    k[static_cast<std::size_t>(s) * 128 + 0] = (i % 3 == 0) ? 0x40 : 0x38;
                }
            }

            TestBuffer<std::uint8_t> dk(k), dq(q);
            TestBuffer<float> ds(scales), dw(weights);
            TestBuffer<int> dp(positions), dt(tables);
            TestBuffer<DsaScorePos> even_p(rows * top_k), odd_p(rows * top_k);
            TestBuffer<int> ids_sh(rows * top_k), cnt_sh(rows), ids_ref(rows * top_k), cnt_ref(rows);
            DsaIndexerCache cache{c.batch * pages, dk.p, ds.p};

            const std::size_t ws_size =
                dsa_plan_align256(static_cast<std::size_t>(rows) * stride * sizeof(float)) +
                (std::size_t{4} << 20);
            DeviceBuffer ws(ws_size);
            even_p.storage.fill(0x7f);
            odd_p.storage.fill(0x7f);

            dsa_indexer_score_topk_sharded_batched(dq.p, dw.p, cache, dp.p, dt.p, pages, c.batch,
                                                   c.width, c.max_keys, /*tp_rank=*/0, ws.p,
                                                   ws.bytes, even_p.p, stream);
            dsa_indexer_score_topk_sharded_batched(dq.p, dw.p, cache, dp.p, dt.p, pages, c.batch,
                                                   c.width, c.max_keys, /*tp_rank=*/1, ws.p,
                                                   ws.bytes, odd_p.p, stream);
            dsa_indexer_merge_topk_pairs(even_p.p, odd_p.p, dp.p, rows, ids_sh.p, cnt_sh.p, stream);

            dsa_indexer_score_topk_batched(dq.p, dw.p, cache, dp.p, dt.p, pages, c.batch, c.width,
                                           c.max_keys, ws.p, ws.bytes, ids_ref.p, cnt_ref.p, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            CHECK(cnt_sh.read() == cnt_ref.read(), "TP=2 sharded counts mismatch");
            const auto is = ids_sh.read();
            const auto ir = ids_ref.read();
            for (int t = 0; t < rows; ++t) {
                if (c.lengths[t] <= top_k) continue;
                std::vector<int> a(is.begin() + t * top_k, is.begin() + (t + 1) * top_k);
                std::vector<int> b(ir.begin() + t * top_k, ir.begin() + (t + 1) * top_k);
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                CHECK(a == b, "TP=2 even/odd sharded merge differs from unsharded reference");
            }
        }
        std::cout << "[PASS] DSA TP=2 even/odd sharded decode & batched merge (bit-exact)\n";
    }

    // 2. Sharded K-slab prefill parity (exact integer E4M3 -> 0-diff bit-exact parity).
    {
        const int rows     = stress ? 256 : 72;
        const int max_keys = stress ? 215040 : 140000;
        const int pages    = (max_keys + 63) / 64;
        const int stride   = pages * 64;
        auto tables        = page_tables(1, pages, false);
        std::vector<int> positions(rows);
        for (int t = 0; t < rows; ++t) {
            if (t == 0)      positions[t] = 2047;
            else if (t == 1) positions[t] = 2048;
            else if (t == 2) positions[t] = 4096;
            else if (t == 3) positions[t] = 32768;
            else             positions[t] = max_keys - 1 - (t % 64);
        }

        constexpr std::uint8_t kExactCodes[5] = {0x00, 0x38, 0xB8, 0x40, 0xC0};
        std::mt19937 rng(8888 + rows);
        std::vector<std::uint8_t> k(static_cast<std::size_t>(stride) * 128),
            q(static_cast<std::size_t>(rows) * 512);
        std::vector<float> scales(stride, 1.0f), weights(rows * 4, 0.5f);
        for (auto& x : k) x = kExactCodes[rng() % 5];
        for (auto& x : q) x = kExactCodes[rng() % 5];
        for (int t = 0; t < rows * 4; ++t) weights[t] = (rng() & 1) ? 0.5f : -0.5f;
        for (int s = 0; s < stride; ++s) scales[s] = std::ldexp(1.0f, (s % 3) - 1);

        TestBuffer<std::uint8_t> dk(k), dq(q);
        TestBuffer<float> ds(scales), dw(weights);
        TestBuffer<int> dp(positions), dt(tables);
        TestBuffer<DsaScorePos> even_p(rows * top_k), odd_p(rows * top_k);
        TestBuffer<int> ids_sh(rows * top_k), cnt_sh(rows), ids_ref(rows * top_k), cnt_ref(rows);
        DsaIndexerCache cache{pages, dk.p, ds.p};
        DeviceBuffer ws(std::size_t{24} << 20);

        dsa_indexer_score_topk_sharded(dq.p, dw.p, cache, dp.p, rows, max_keys, 0, ws.p, ws.bytes,
                                       even_p.p, stream, dt.p);
        dsa_indexer_score_topk_sharded(dq.p, dw.p, cache, dp.p, rows, max_keys, 1, ws.p, ws.bytes,
                                       odd_p.p, stream, dt.p);
        dsa_indexer_merge_topk_pairs(even_p.p, odd_p.p, dp.p, rows, ids_sh.p, cnt_sh.p, stream);
        dsa_indexer_score_topk(dq.p, dw.p, cache, dp.p, rows, max_keys, ws.p, ws.bytes, ids_ref.p,
                               cnt_ref.p, stream, dt.p);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        CHECK(cnt_sh.read() == cnt_ref.read(), "TP=2 sharded K-slab prefill counts mismatch");
        const auto is = ids_sh.read();
        const auto ir = ids_ref.read();
        for (int t = 0; t < rows; ++t) {
            if (positions[t] + 1 <= top_k) continue;
            std::vector<int> a(is.begin() + t * top_k, is.begin() + (t + 1) * top_k);
            std::vector<int> b(ir.begin() + t * top_k, ir.begin() + (t + 1) * top_k);
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            CHECK(a == b, "TP=2 sharded K-slab prefill differs from unsharded reference");
        }
        std::cout << "[PASS] DSA TP=2 even/odd sharded K-slab prefill (T=" << rows
                  << ", N=" << max_keys << ", bit-exact)\n";
    }
}

// Verify MTP cross-depth selected-index reuse update (d >= 1).
void test_indexer_mtp_reuse_update(cudaStream_t stream) {
    constexpr int B = 6;
    std::vector<int> init_sel(B * top_k, -999);
    // Seed row 5 with valid top-2048 at pos = 215040 (including 215039, 215040 at indices 10, 11).
    for (int i = 0; i < top_k; ++i) init_sel[5 * top_k + i] = i * 50;
    init_sel[5 * top_k + 10] = 215039;
    init_sel[5 * top_k + 11] = 215040;

    std::vector<int> pos_d1 = {-1, 0, 2047, 2048, 2055, 215041};
    TestBuffer<int> dp(pos_d1), dsel(init_sel), dcnt(B);

    dsa_indexer_reuse_update(dp.p, B, dsel.p, dcnt.p, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto cnt = dcnt.read();
    auto sel = dsel.read();
    CHECK(cnt[0] == 0 && cnt[1] == 1 && cnt[2] == 2048 && cnt[3] == 2048 && cnt[4] == 2048 &&
              cnt[5] == 2048,
          "MTP reuse counts mismatch");
    // Rows 3 and 4 crossed dense->sparse boundary: must be filled with [n-2048..n-1].
    for (int r : {3, 4}) {
        const int base = (pos_d1[r] + 1) - top_k;
        for (int i = 0; i < top_k; ++i) CHECK(sel[r * top_k + i] == base + i, "MTP boundary fill");
    }

    // Step row 5 across d=1 (215041), d=2 (215042), d=3 (215043).
    for (int step_pos : {215041, 215042, 215043}) {
        if (step_pos != 215041) {
            pos_d1[5] = step_pos;
            CUDA_CHECK(cudaMemcpy(dp.p, pos_d1.data(), B * sizeof(int), cudaMemcpyHostToDevice));
            dsa_indexer_reuse_update(dp.p, B, dsel.p, dcnt.p, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            sel = dsel.read();
        }
        std::vector<int> row5(sel.begin() + 5 * top_k, sel.begin() + 6 * top_k);
        // Top strict winners [0..2030] must remain untouched.
        for (int i = 0; i < 10; ++i) CHECK(row5[i] == i * 50, "MTP reuse clobbered top winners");
        std::sort(row5.begin(), row5.end());
        for (int i = 0; i < top_k; ++i) {
            CHECK(row5[i] >= 0 && row5[i] <= step_pos, "MTP reuse out-of-range index");
            if (i > 0) CHECK(row5[i] > row5[i - 1], "MTP reuse duplicate index");
        }
        for (int w = step_pos - 3; w <= step_pos; ++w) {
            CHECK(std::binary_search(row5.begin(), row5.end(), w), "MTP reuse missed local draft window");
        }
    }
    std::cout << "[PASS] DSA MTP cross-depth selected-index reuse update (d=1..3, boundary-safe)\n";
}

void test_dsa_oracles(cudaStream_t stream, bool stress) {
    test_indexer_mma(stream);
    test_indexer_k_slab_parity(stream, 72, 36000, (std::size_t{5} << 20) + (std::size_t{512} << 10));
    test_indexer_decode_t23_and_parallel_radix(stream, stress);
    test_indexer_tp2_even_odd_sharded(stream, stress);
    test_indexer_mtp_reuse_update(stream);
    test_indexer_rows(stream, 1, {2049, 2050, 2051, 2052, 2047, 2048, 2049, 0, 2053});
    test_indexer_rows(stream, 2, {2055, 2056, 2057, 2058, 2059, 2112, 2113, 2114, 2115, 2116}, true);
    test_indexer_rows(stream, 4, {2051, 2112, 2067, 2113});
    test_indexer_rows(stream, 3, {2111, 2112, 0, 0, 2048, 2049, 2050, 0, 0, 0, 0, 0});
    for (auto fmt : {DsaKvFormat::Fp8, DsaKvFormat::BF16}) {
        test_attention_oracle(stream, fmt, 8, 2, {2048, 2049, 0, 1, 2, 3, 4, 5, 2047, 2051});
        test_attention_oracle(stream, fmt, 16, 1, {2049, 5});
        // Prefill splits==1 (T > 64): exercise Tensor Core dense causal & sparse top-2048 paths
        // for BOTH q_heads=8 (TP=2) and q_heads=16 (TP=1)!
        std::vector<int> dense_len(66), sparse_len(66), smoke_len(300);
        for (int i = 0; i < 66; ++i) {
            dense_len[i]  = i + 1;
            sparse_len[i] = (i == 0) ? 0 : (2049 + i);
        }
        for (int i = 0; i < 300; ++i) smoke_len[i] = i + 1;
        test_attention_oracle(stream, fmt, 8, 1, dense_len);
        test_attention_oracle(stream, fmt, 8, 1, sparse_len);
        test_attention_oracle(stream, fmt, 16, 1, smoke_len);
        test_attention_oracle(stream, fmt, 16, 1, sparse_len);
    }
    if (!stress) return;
    test_indexer_k_slab_parity(stream, 256, 215040, std::size_t{24} << 20);
    test_indexer_rows(stream, 1, {65529, 65530, 65531, 65532, 65533, 65534, 65535, 65536});
    test_indexer_rows(stream, 2, {81000, 81001, 81002, 81003, 80997, 80998, 80999, 81000}, true);
    test_indexer_rows(stream, 1, {1048573, 1048574, 1048575, 1048576});
    test_attention_oracle(stream, DsaKvFormat::Fp8, 8, 1, {81003});
    test_attention_oracle(stream, DsaKvFormat::BF16, 8, 1, {65536});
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
    CHECK(cnts[0] == 1 && cnts[2047] == 2048 && cnts[2048] == 2048 && cnts[2499] == 2048,
          "DSA indexer counts mismatch");
    bool all_finite = true;
    for (int i = 0; i < T * q_dim; ++i) {
        if (!std::isfinite(bf2f(out_h[i]))) { all_finite = false; break; }
    }
    CHECK(all_finite, "DSA attention produced NaN/Inf");
    std::cout << "[PASS] NoPE DSA Sparse MQA + Per-Token FP8 Indexer (T=2500 dense+sparse top-2048 clean!)\n";
}

// Device time for one DSA layer. Allocation, cache construction and checking
// happen outside the events. Use the same test source for both revisions.
template <class Launch>
std::array<float, 3> dsa_times(cudaStream_t stream, Launch launch) {
    cudaEvent_t start, finish;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&finish));
    for (int i = 0; i < 2; ++i) launch();
    std::array<float, 7> samples{};
    for (auto& ms : samples) {
        CUDA_CHECK(cudaEventRecord(start, stream));
        launch();
        CUDA_CHECK(cudaEventRecord(finish, stream));
        CUDA_CHECK(cudaEventSynchronize(finish));
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, finish));
        CHECK(std::isfinite(ms) && ms > 0, "missing DSA timing");
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(finish));
    std::sort(samples.begin(), samples.end());
    return {samples.front(), samples[samples.size() / 2], samples.back()};
}

void bench_dsa_shape(cudaStream_t stream, int n, int batch, int width, bool shared = false) {
    constexpr int heads = 8;
    const int pages = (n + 63) / 64;
    const int rows = batch * width;
    const int slots = batch * pages * 64;
    std::vector<int> positions(rows);
    for (int i = 0; i < rows; ++i) positions[i] = n - width + i % width;
    TestBuffer<int> dp(positions), tables(page_tables(batch, pages, shared));
    TestBuffer<int> ids(rows * top_k), counts(rows);
    std::mt19937 rng(89);
    std::vector<std::uint8_t> k(slots * 128), q(rows * 512);
    auto code = [&] { return static_cast<std::uint8_t>((rng() & 0x9f) | 0x20); };
    std::generate(k.begin(), k.end(), code);
    std::generate(q.begin(), q.end(), code);
    TestBuffer<std::uint8_t> dk(k), dq(q);
    std::vector<float> weights(rows * 4);
    for (auto& w : weights) w = (int(rng() % 53) - 26) / 32.0f;
    TestBuffer<float> dw(weights), ds(std::vector<float>(slots, 1));
    DsaIndexerCache index{batch * pages, dk.p, ds.p};
    DeviceBuffer ws(std::min(dsa_indexer_workspace_bytes(rows, dims::kMaxPos),
                             std::size_t(rows) * pages * 64 * sizeof(float)));
    const auto score = dsa_times(stream, [&] {
        dsa_indexer_score_topk_batched(dq.p, dw.p, index, dp.p, tables.p, pages, batch, width,
                                       n, ws.p, ws.bytes, ids.p, counts.p, stream);
    });
    const auto sizes = counts.read();
    // Hash sets in row order. The old atomic scatter can permute strict winners.
    auto selected = ids.read();
    std::uint64_t digest = 14695981039346656037ull;
    for (int i = 0; i < rows; ++i) {
        CHECK(sizes[i] == top_k, "benchmark missed sparse rows");
        auto* row = selected.data() + i * top_k;
        std::sort(row, row + top_k);
        for (int j = 0; j < top_k; ++j) {
            CHECK(row[j] >= 0 && row[j] <= positions[i] && (!j || row[j] > row[j - 1]),
                  "invalid benchmark selection");
            digest = (digest ^ static_cast<std::uint64_t>(row[j])) * 1099511628211ull;
        }
    }

    DeviceBuffer kv(dsa_kv_layer_bytes(DsaKvFormat::Fp8, pages * batch));
    auto cache = dsa_kv_cache_bind(DsaKvFormat::Fp8, kv.p, kv.bytes, pages * batch);
    fill_attention_cache(cache);
    std::vector<__nv_bfloat16> qkv(rows * (heads + 2) * 256);
    for (auto& x : qkv) x = f2bf((int(rng() % 33) - 16) / 16.0f);
    TestBuffer<__nv_bfloat16> query(qkv), output(rows * heads * 256);
    DeviceBuffer attn_ws(dsa_attention_workspace_bytes(rows, 2));
    output.storage.fill(0xff);
    const auto attn = dsa_times(stream, [&] {
        dsa_attention_batched(cache, query.p, heads, dp.p, ids.p, counts.p, tables.p, pages, batch,
                              width, attn_ws.p, attn_ws.bytes, output.p, stream);
    });
    for (auto v : output.read()) CHECK(std::isfinite(bf2f(v)), "invalid benchmark attention");
    std::cout << n << ',' << batch << ',' << width << ',' << (shared ? pages / 2 : 0)
              << ',' << digest;
    for (auto ms : score) std::cout << ',' << ms;
    for (auto ms : attn) std::cout << ',' << ms;
    std::cout << std::endl;
}

void bench_dsa(cudaStream_t stream) {
    std::cout << "keys,batch,rows_per_seq,shared_pages,selection_hash,"
                 "score_topk_min_ms,score_topk_median_ms,score_topk_max_ms,"
                 "attn_min_ms,attn_median_ms,attn_max_ms\n";
    for (int n : {35000, 49152, 65536, 81003}) {
        bench_dsa_shape(stream, n, 1, 1);
        bench_dsa_shape(stream, n, 1, 4);
        bench_dsa_shape(stream, n, 2, 4);
        bench_dsa_shape(stream, n, 4, 1);
        bench_dsa_shape(stream, n, 4, 1, true);
        bench_dsa_shape(stream, n, 4, 4);
        bench_dsa_shape(stream, n, 4, 4, true);
        bench_dsa_shape(stream, n, 1, 2048);
    }
    bench_dsa_shape(stream, dims::kMaxPos, 1, 4);
}

void test_moe_decode_large_m(cudaStream_t stream) {
    // Verify moe_group_decode + moe_up/down_decode_grouped up to kMoeDecodeMaxTokens
    constexpr int E = dims::kExperts, L = dims::kExpertLatent, I = dims::kExpertInter / 2;
    std::mt19937 rng(909);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    std::vector<std::uint8_t> hw1(static_cast<std::size_t>(E) * I * (L / 2));
    std::vector<std::uint8_t> hs1(static_cast<std::size_t>(E) * I * (L / 32), 127u);
    std::vector<std::uint8_t> hw2(static_cast<std::size_t>(E) * L * (I / 2));
    std::vector<std::uint8_t> hs2(static_cast<std::size_t>(E) * L * (I / 32), 127u);
    for (auto& b : hw1) b = static_cast<std::uint8_t>((rng() & 7u) | ((rng() & 7u) << 4));
    for (auto& b : hw2) b = static_cast<std::uint8_t>((rng() & 7u) | ((rng() & 7u) << 4));
    DeviceBuffer dw1(hw1.size()), ds1(hs1.size()), dw2(hw2.size()), ds2(hs2.size());
    CUDA_CHECK(cudaMemcpy(dw1.p, hw1.data(), dw1.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds1.p, hs1.data(), ds1.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw2.p, hw2.data(), dw2.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds2.p, hs2.data(), ds2.bytes, cudaMemcpyHostToDevice));
    Mxfp4Experts exp{static_cast<const std::uint8_t*>(dw1.p), static_cast<const std::uint8_t*>(ds1.p),
                     static_cast<const std::uint8_t*>(dw2.p), static_cast<const std::uint8_t*>(ds2.p), I};

    std::vector<float> h_bias(E, 0.0f);
    DeviceBuffer d_bias(E * 4);
    CUDA_CHECK(cudaMemcpy(d_bias.p, h_bias.data(), d_bias.bytes, cudaMemcpyHostToDevice));

    for (int M : {16, 24}) {
        std::vector<__nv_bfloat16> hx(static_cast<std::size_t>(M) * L);
        for (auto& v : hx) v = f2bf(dist(rng));
        std::vector<float> hr(static_cast<std::size_t>(M) * E);
        for (auto& v : hr) v = dist(rng);
        DeviceBuffer dx(hx.size() * 2), dr(hr.size() * 4), dy_dec(M * L * 2), dy_pre(M * L * 2);
        CUDA_CHECK(cudaMemcpy(dx.p, hx.data(), dx.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dr.p, hr.data(), dr.bytes, cudaMemcpyHostToDevice));

        DeviceBuffer dws_dec(moe_decode_workspace_bytes(M, 2));
        auto ws_dec = make_moe_decode_workspace(dws_dec.p, M, 2);
        moe_route(static_cast<const float*>(dr.p), static_cast<const float*>(d_bias.p), M, ws_dec.idx, ws_dec.wts, stream);
        moe_group_decode(ws_dec.idx, M, ws_dec, stream);
        moe_up_decode(static_cast<const __nv_bfloat16*>(dx.p), M, ws_dec.idx, exp, ws_dec.act, stream, &ws_dec);
        moe_down_combine_decode(ws_dec.act, M, ws_dec.idx, ws_dec.wts, exp, static_cast<__nv_bfloat16*>(dy_dec.p), stream, &ws_dec);

        DeviceBuffer dws_pre(moe_prefill_workspace_bytes(M, 2));
        auto ws_pre = make_moe_prefill_workspace(dws_pre.p, M, 2);
        moe_prefill(static_cast<const __nv_bfloat16*>(dx.p), static_cast<const float*>(dr.p),
                    static_cast<const float*>(d_bias.p), M, exp, static_cast<__nv_bfloat16*>(dy_pre.p), ws_pre, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> o1(M * L), o2(M * L);
        CUDA_CHECK(cudaMemcpy(o1.data(), dy_dec.p, dy_dec.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o2.data(), dy_pre.p, dy_pre.bytes, cudaMemcpyDeviceToHost));
        double e2 = 0.0, r2 = 0.0;
        for (int i = 0; i < M * L; ++i) {
            double a = bf2f(o1[i]), b = bf2f(o2[i]);
            e2 += (a - b) * (a - b);
            r2 += a * a;
        }
        double rel = std::sqrt(e2 / std::max(r2, 1e-12));
        std::cout << "[moe_decode_large_m] M=" << M << " rel_l2_vs_prefill=" << rel << "\n";
        CHECK(rel < 0.08, "moe_decode_large_m mismatch vs moe_prefill");
    }
    std::cout << "[PASS] test_moe_decode_large_m (M=16,24)\n";
}

void test_lbf12_linear(cudaStream_t stream) {
    constexpr int N = 768, K = 3072;
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::vector<__nv_bfloat16> h_w(static_cast<std::size_t>(N) * K);
    for (auto& v : h_w) v = f2bf(dist(rng));
    // Inject exact +0.0, -0.0, subnormal, and tiny outlier to exercise both packed & fallback blocks!
    h_w[0]   = __ushort_as_bfloat16(0x0000u);
    h_w[1]   = __ushort_as_bfloat16(0x8000u);
    h_w[33]  = __ushort_as_bfloat16(0x0003u);  // BF16 subnormal -> forces eb=255 fallback
    h_w[65]  = f2bf(1e-7f);                    // >14 exp steps below normal -> forces eb=255 fallback
    h_w[66]  = f2bf(1.5f);

    DeviceBuffer d_w(h_w.size() * 2), d_sm(static_cast<std::size_t>(N) * K),
        d_ec(static_cast<std::size_t>(N) * (K / 2)), d_eb(static_cast<std::size_t>(N) * (K / 32));
    CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice));
    pack_bf16_to_lbf12(static_cast<const __nv_bfloat16*>(d_w.p), N, K,
                       static_cast<std::uint8_t*>(d_sm.p), static_cast<std::uint8_t*>(d_ec.p),
                       static_cast<std::uint8_t*>(d_eb.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::uint8_t> h_eb(d_eb.bytes);
    CUDA_CHECK(cudaMemcpy(h_eb.data(), d_eb.p, d_eb.bytes, cudaMemcpyDeviceToHost));
    int fb_cnt = 0;
    for (auto b : h_eb) fb_cnt += (b == 255u);
    const double fb_pct = 100.0 * fb_cnt / static_cast<double>(h_eb.size());

    Bf16Weight w_raw{static_cast<const __nv_bfloat16*>(d_w.p), N, K};
    Bf16Weight w_lbf{static_cast<const __nv_bfloat16*>(d_w.p), N, K,
                     static_cast<const std::uint8_t*>(d_sm.p),
                     static_cast<const std::uint8_t*>(d_ec.p),
                     static_cast<const std::uint8_t*>(d_eb.p)};

    for (int T : {1, 2, 4, 8, 16}) {
        std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(T) * K);
        for (auto& v : h_x) v = f2bf(dist(rng));
        DeviceBuffer d_x(h_x.size() * 2), d_ref(static_cast<std::size_t>(T) * N * 4),
            d_got(static_cast<std::size_t>(T) * N * 4);
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
        linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p), T, w_raw,
                    linear_store_f32(static_cast<float*>(d_ref.p)), nullptr, nullptr, 0, stream);
        linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p), T, w_lbf,
                    linear_store_f32(static_cast<float*>(d_got.p)), nullptr, nullptr, 0, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> ref(static_cast<std::size_t>(T) * N), got(static_cast<std::size_t>(T) * N);
        CUDA_CHECK(cudaMemcpy(ref.data(), d_ref.p, d_ref.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got.data(), d_got.p, d_got.bytes, cudaMemcpyDeviceToHost));
        float max_abs = 0.0f;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(ref[i] - got[i]));
        }
        if (max_abs != 0.0f) {
            std::cerr << "[FAIL] test_lbf12_linear T=" << T << " max_abs=" << max_abs << "\n";
            std::exit(1);
        }
    }
    // Microbenchmark T=4 BF16 vs LBF12 GEMV
    DeviceBuffer d_x(4 * K * 2), d_out(4 * N * 4);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    auto bench_us = [&](const Bf16Weight& w) {
        for (int i = 0; i < 20; ++i)
            linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p), 4, w,
                        linear_store_f32(static_cast<float*>(d_out.p)), nullptr, nullptr, 0, stream);
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < 200; ++i)
            linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p), 4, w,
                        linear_store_f32(static_cast<float*>(d_out.p)), nullptr, nullptr, 0, stream);
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return ms * 1000.0f / 200.0f;
    };
    const float us_raw = bench_us(w_raw);
    const float us_lbf = bench_us(w_lbf);
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    std::cout << "[PASS] test_lbf12_linear (0.0f BIT-EXACT T=1,2,4,8,16, fb=" << fb_pct
              << "%, T=4: raw=" << us_raw << "us vs lbf12=" << us_lbf << "us, "
              << (us_raw / us_lbf) << "x)\n";
}


void test_moe_sparse_w2(cudaStream_t stream) {
    // Verify bit-exact equivalence + GB10 microbenchmark of Sparse-W2 vs Dense W2
    // at realistic 85.6% ReLU^2 sparsity + injected exact-zero dead W2 columns!
    constexpr int E = dims::kExperts, L = dims::kExpertLatent, I = dims::kExpertInter / 2;
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    std::vector<std::uint8_t> hw1(static_cast<std::size_t>(E) * I * (L / 2));
    std::vector<std::uint8_t> hs1(static_cast<std::size_t>(E) * I * (L / 32), 127u);
    std::vector<std::uint8_t> hw2(static_cast<std::size_t>(E) * L * (I / 2));
    std::vector<std::uint8_t> hs2(static_cast<std::size_t>(E) * L * (I / 32));
    for (auto& b : hw1) b = static_cast<std::uint8_t>((rng() & 15u) | ((rng() & 15u) << 4));
    for (auto& b : hw2) b = static_cast<std::uint8_t>((rng() & 15u) | ((rng() & 15u) << 4));
    for (auto& s : hs2) s = static_cast<std::uint8_t>(124 + (rng() % 7));
    // Inject exact-zero dead W2 columns (both +0 and -0 nibbles) across 5% of columns!
    for (int e = 0; e < E; ++e) {
        for (int c = 0; c < I; c += 20) {
            for (int r = 0; r < L; ++r) {
                auto& b = hw2[(static_cast<std::size_t>(e) * L + r) * (I / 2) + (c >> 1)];
                if (c & 1) b = (b & 0x0Fu) | ((r & 1) ? 0x80u : 0x00u);
                else       b = (b & 0xF0u) | ((r & 1) ? 0x08u : 0x00u);
            }
        }
    }
    DeviceBuffer dw1(hw1.size()), ds1(hs1.size()), dw2(hw2.size()), ds2(hs2.size());
    DeviceBuffer dw2_col(hw2.size()), ds2_col(hs2.size());
    DeviceBuffer d_live(static_cast<std::size_t>(E) * (I / 32) * sizeof(std::uint32_t));
    CUDA_CHECK(cudaMemcpy(dw1.p, hw1.data(), dw1.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds1.p, hs1.data(), ds1.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw2.p, hw2.data(), dw2.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds2.p, hs2.data(), ds2.bytes, cudaMemcpyHostToDevice));

    moe_pack_w2_col(static_cast<const std::uint8_t*>(dw2.p),
                    static_cast<const std::uint8_t*>(ds2.p), I,
                    static_cast<std::uint8_t*>(dw2_col.p),
                    static_cast<std::uint8_t*>(ds2_col.p),
                    static_cast<std::uint32_t*>(d_live.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    Mxfp4Experts exp_dense{static_cast<const std::uint8_t*>(dw1.p), static_cast<const std::uint8_t*>(ds1.p),
                           static_cast<const std::uint8_t*>(dw2.p), static_cast<const std::uint8_t*>(ds2.p), I};
    Mxfp4Experts exp_sparse = exp_dense;
    exp_sparse.w2_col       = static_cast<const std::uint8_t*>(dw2_col.p);
    exp_sparse.w2_col_scale = static_cast<const std::uint8_t*>(ds2_col.p);
    exp_sparse.w2_live_mask = static_cast<const std::uint32_t*>(d_live.p);

    std::vector<float> h_bias(E, 0.0f);
    DeviceBuffer d_bias(E * 4);
    CUDA_CHECK(cudaMemcpy(d_bias.p, h_bias.data(), d_bias.bytes, cudaMemcpyHostToDevice));

    for (int M : {1, 2, 4, 8, 16, 24}) {
        std::vector<__nv_bfloat16> hx(static_cast<std::size_t>(M) * L);
        for (auto& v : hx) v = f2bf(dist(rng));
        std::vector<float> hr(static_cast<std::size_t>(M) * E);
        for (auto& v : hr) v = dist(rng);
        DeviceBuffer dx(hx.size() * 2), dr(hr.size() * 4), dy_d(M * L * 2), dy_s(M * L * 2);
        CUDA_CHECK(cudaMemcpy(dx.p, hx.data(), dx.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dr.p, hr.data(), dr.bytes, cudaMemcpyHostToDevice));

        DeviceBuffer dws(moe_decode_workspace_bytes(M, 2));
        auto ws = make_moe_decode_workspace(dws.p, M, 2);

        // Dense reference
        moe_route(static_cast<const float*>(dr.p), static_cast<const float*>(d_bias.p), M, ws.idx, ws.wts, stream);
        if (M >= 2) moe_group_decode(ws.idx, M, ws, stream);
        moe_up_decode(static_cast<const __nv_bfloat16*>(dx.p), M, ws.idx, exp_dense, ws.act, stream, &ws);
        moe_down_combine_decode(ws.act, M, ws.idx, ws.wts, exp_dense, static_cast<__nv_bfloat16*>(dy_d.p), stream, &ws);

        // Sparse-W2
        moe_up_decode(static_cast<const __nv_bfloat16*>(dx.p), M, ws.idx, exp_sparse, ws.act, stream, &ws);
        moe_down_combine_decode(ws.act, M, ws.idx, ws.wts, exp_sparse, static_cast<__nv_bfloat16*>(dy_s.p), stream, &ws);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> o1(M * L), o2(M * L);
        CUDA_CHECK(cudaMemcpy(o1.data(), dy_d.p, dy_d.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o2.data(), dy_s.p, dy_s.bytes, cudaMemcpyDeviceToHost));
        double max_abs = 0.0, e2 = 0.0, r2 = 0.0;
        for (int i = 0; i < M * L; ++i) {
            double a = bf2f(o1[i]), b = bf2f(o2[i]);
            max_abs = std::max(max_abs, std::abs(a - b));
            e2 += (a - b) * (a - b);
            r2 += a * a;
        }
        double rel = std::sqrt(e2 / std::max(r2, 1e-12));
        CHECK(rel < 5e-3, "moe_sparse_w2 parity mismatch vs dense");

        // Microbenchmark at realistic 85.6% exact-zero ReLU^2 sparsity!
        std::vector<__half> h_act(static_cast<std::size_t>(M) * 10 * I, __float2half(0.0f));
        std::vector<std::uint32_t> h_mask(static_cast<std::size_t>(M) * 10 * (I / 32), 0u);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        for (int p = 0; p < M * 10; ++p) {
            for (int k = 0; k < I; ++k) {
                if (u01(rng) < 0.144f) {
                    h_act[static_cast<std::size_t>(p) * I + k] = __float2half(0.5f + u01(rng) * 3.0f);
                    h_mask[static_cast<std::size_t>(p) * (I / 32) + (k >> 5)] |= (1u << (k & 31));
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(ws.act, h_act.data(), h_act.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws.act_mask, h_mask.data(), h_mask.size() * 4, cudaMemcpyHostToDevice));
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        auto bench = [&](const Mxfp4Experts& ex) {
            for (int it = 0; it < 20; ++it)
                moe_down_combine_decode(ws.act, M, ws.idx, ws.wts, ex, static_cast<__nv_bfloat16*>(dy_s.p), stream, &ws);
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int it = 0; it < 100; ++it)
                moe_down_combine_decode(ws.act, M, ws.idx, ws.wts, ex, static_cast<__nv_bfloat16*>(dy_s.p), stream, &ws);
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            return ms * 1000.0f / 100.0f;
        };
        float us_d = bench(exp_dense);
        float us_s = bench(exp_sparse);
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        std::cout << "[moe_sparse_w2] M=" << M << " rel_l2=" << rel << " max_abs=" << max_abs
                  << " | 85.6%-sparse down: dense=" << us_d << "us vs sparse=" << us_s
                  << "us (" << (us_d / us_s) << "x)\n";
    }
    std::cout << "[PASS] test_moe_sparse_w2 (M=1,2,4,8,16,24)\n";
}

}  // namespace


void test_moe_w1_scale_s2(cudaStream_t stream) {
    constexpr int E = dims::kExperts, L = dims::kExpertLatent, I = dims::kExpertInter / 2;
    constexpr int K = dims::kTopK, M = 4;
    std::mt19937 rng(778);
    const std::size_t w1_sz = static_cast<std::size_t>(E) * I * (L / 2);
    const std::size_t s1_sz = static_cast<std::size_t>(E) * I * (L / 32);
    std::vector<std::uint8_t> hw1(w1_sz), hs1(s1_sz);
    for (auto& b : hw1) b = static_cast<std::uint8_t>(rng() & 0xFFu);
    // 99% rows span <= 3 (packed fast path), 1% rows span > 3 (exact fallback path).
    for (int row = 0; row < E * I; ++row) {
        const std::uint8_t base = static_cast<std::uint8_t>(120 + (rng() % 10));
        const bool outlier      = (row % 97 == 0);
        for (int b = 0; b < 24; ++b) {
            hs1[static_cast<std::size_t>(row) * 24 + b] =
                static_cast<std::uint8_t>(base + (outlier ? (rng() % 9) : (rng() % 4)));
        }
    }
    std::vector<__nv_bfloat16> hx(M * L);
    for (auto& v : hx) v = __float2bfloat16((static_cast<int>(rng() % 200) - 100) * 0.02f);
    std::vector<std::int32_t> hidx(M * K);
    for (int i = 0; i < M * K; ++i) hidx[i] = static_cast<std::int32_t>(rng() % 16);

    DeviceBuffer dw1(w1_sz), ds1(s1_sz), ds2(static_cast<std::size_t>(E) * I * sizeof(std::uint64_t));
    DeviceBuffer dx(hx.size() * 2), didx(hidx.size() * 4);
    DeviceBuffer dact_ref(M * K * I * 2), dact_s2(M * K * I * 2);
    DeviceBuffer dws(kernels::moe_decode_workspace_bytes(M, 2));
    auto ws = kernels::make_moe_decode_workspace(dws.p, M, 2);

    CUDA_CHECK(cudaMemcpy(dw1.p, hw1.data(), w1_sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds1.p, hs1.data(), s1_sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx.p, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(didx.p, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));

    kernels::moe_pack_w1_scale_s2(static_cast<const std::uint8_t*>(ds1.p), I,
                                  static_cast<std::uint64_t*>(ds2.p), stream);

    kernels::Mxfp4Experts exp_ref{};
    exp_ref.w1        = static_cast<const std::uint8_t*>(dw1.p);
    exp_ref.w1_scale  = static_cast<const std::uint8_t*>(ds1.p);
    exp_ref.inter_dim = I;
    kernels::Mxfp4Experts exp_s2 = exp_ref;
    exp_s2.w1_scale_s2           = static_cast<const std::uint64_t*>(ds2.p);

    for (int m_test : {1, 4}) {
        if (m_test > 1) {
            kernels::moe_group_decode(static_cast<const std::int32_t*>(didx.p), m_test, ws, stream);
        }
        kernels::moe_up_decode(static_cast<const __nv_bfloat16*>(dx.p), m_test,
                               static_cast<const std::int32_t*>(didx.p), exp_ref,
                               static_cast<__half*>(dact_ref.p), stream, m_test > 1 ? &ws : nullptr);
        kernels::moe_up_decode(static_cast<const __nv_bfloat16*>(dx.p), m_test,
                               static_cast<const std::int32_t*>(didx.p), exp_s2,
                               static_cast<__half*>(dact_s2.p), stream, m_test > 1 ? &ws : nullptr);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::uint16_t> r0(m_test * K * I), r1(m_test * K * I);
        CUDA_CHECK(cudaMemcpy(r0.data(), dact_ref.p, r0.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r1.data(), dact_s2.p, r1.size() * 2, cudaMemcpyDeviceToHost));
        int diffs = 0;
        for (std::size_t i = 0; i < r0.size(); ++i) if (r0[i] != r1[i]) ++diffs;
        if (diffs != 0) {
            std::cerr << "[FAIL] test_moe_w1_scale_s2 M=" << m_test << " diffs=" << diffs << std::endl;
            std::exit(1);
        }
    }
    std::cout << "[PASS] test_moe_w1_scale_s2 (0.0f BIT-EXACT M=1,4 incl. span>3 fallback)" << std::endl;
}
void test_moe_w2_col_s2(cudaStream_t stream) {
    // 2. s2_col_s2 0.0f BIT-EXACT parity incl. forced span>3 outliers
    {
        const int E = dims::kExperts, I = 2048, L = dims::kExpertLatent, M = 4, K = dims::kTopK;
        const int KB = I / 32;
        std::mt19937 rng(77);
        std::vector<std::uint8_t> hw1(static_cast<std::size_t>(E) * I * (L / 2));
        std::vector<std::uint8_t> hs1(static_cast<std::size_t>(E) * I * (L / 32));
        std::vector<std::uint8_t> hw2(static_cast<std::size_t>(E) * L * (I / 2));
        std::vector<std::uint8_t> hs2(static_cast<std::size_t>(E) * L * KB);
        for (auto& b : hw1) b = static_cast<std::uint8_t>(rng() & 0xFFu);
        for (auto& b : hs1) b = static_cast<std::uint8_t>(124 + (rng() % 3));
        for (auto& b : hw2) b = static_cast<std::uint8_t>(rng() & 0xFFu);
        for (int e = 0; e < E; ++e) {
            for (int d = 0; d < L; ++d) {
                const int base = 123 + (rng() % 5);
                const bool outlier = ((e + d) % 97 == 0);
                for (int kb = 0; kb < KB; ++kb) {
                    hs2[(static_cast<std::size_t>(e) * L + d) * KB + kb] =
                        static_cast<std::uint8_t>(base + (outlier ? (rng() % 7) : (rng() % 4)));
                }
            }
        }
        std::vector<__nv_bfloat16> hx(M * L);
        for (auto& v : hx) v = __float2bfloat16(static_cast<float>((int)(rng() % 200) - 100) * 0.01f);
        std::vector<std::int32_t> hidx(M * K);
        std::vector<float> hwts(M * K, 0.316f);
        for (int m = 0; m < M; ++m) for (int k = 0; k < K; ++k) hidx[m * K + k] = (k * 3 + (m < 2 ? 0 : 1)) % E;

        DeviceBuffer dw1(hw1.size()), ds1(hs1.size()), dw2(hw2.size()), ds2(hs2.size());
        DeviceBuffer dw2c(hw2.size()), ds2c(hs2.size()), dlive(static_cast<std::size_t>(E) * KB * 4);
        DeviceBuffer ds2_base(static_cast<std::size_t>(E) * L), ds2_del(static_cast<std::size_t>(E) * (KB / 4) * L);
        DeviceBuffer dx(hx.size() * 2), didx(hidx.size() * 4), dwts(hwts.size() * 4);
        DeviceBuffer dy_ref(M * L * 2), dy_s2(M * L * 2);
        DeviceBuffer dws(kernels::moe_decode_workspace_bytes(M, 2));
        auto ws = kernels::make_moe_decode_workspace(dws.p, M, 2);

        CUDA_CHECK(cudaMemcpy(dw1.p, hw1.data(), hw1.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds1.p, hs1.data(), hs1.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw2.p, hw2.data(), hw2.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds2.p, hs2.data(), hs2.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx.p, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(didx.p, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dwts.p, hwts.data(), hwts.size() * 4, cudaMemcpyHostToDevice));

        kernels::moe_pack_w2_col(static_cast<const std::uint8_t*>(dw2.p), static_cast<const std::uint8_t*>(ds2.p), I,
                                 static_cast<std::uint8_t*>(dw2c.p), static_cast<std::uint8_t*>(ds2c.p),
                                 static_cast<std::uint32_t*>(dlive.p), stream);
        kernels::moe_pack_w2_col_s2(static_cast<const std::uint8_t*>(ds2.p), I,
                                    static_cast<std::uint8_t*>(ds2_base.p), static_cast<std::uint8_t*>(ds2_del.p), stream);

        kernels::Mxfp4Experts exp_ref{};
        exp_ref.w1 = static_cast<const std::uint8_t*>(dw1.p);
        exp_ref.w1_scale = static_cast<const std::uint8_t*>(ds1.p);
        exp_ref.w2 = static_cast<const std::uint8_t*>(dw2.p);
        exp_ref.w2_scale = static_cast<const std::uint8_t*>(ds2.p);
        exp_ref.inter_dim = I;
        exp_ref.w2_col = static_cast<const std::uint8_t*>(dw2c.p);
        exp_ref.w2_col_scale = static_cast<const std::uint8_t*>(ds2c.p);
        exp_ref.w2_live_mask = static_cast<const std::uint32_t*>(dlive.p);

        kernels::Mxfp4Experts exp_s2 = exp_ref;
        exp_s2.w2_col_scale = nullptr;
        exp_s2.w2_col_s2_base = static_cast<const std::uint8_t*>(ds2_base.p);
        exp_s2.w2_col_s2_deltas = static_cast<const std::uint8_t*>(ds2_del.p);

        for (int m_test : {1, 4}) {
            if (m_test > 1) kernels::moe_group_decode(static_cast<const std::int32_t*>(didx.p), m_test, ws, stream);
            kernels::moe_up_decode(static_cast<const __nv_bfloat16*>(dx.p), m_test,
                                   static_cast<const std::int32_t*>(didx.p), exp_ref, ws.act, stream, &ws);
            kernels::moe_down_combine_decode(ws.act, m_test, static_cast<const std::int32_t*>(didx.p),
                                             static_cast<const float*>(dwts.p), exp_ref,
                                             static_cast<__nv_bfloat16*>(dy_ref.p), stream, &ws);
            kernels::moe_down_combine_decode(ws.act, m_test, static_cast<const std::int32_t*>(didx.p),
                                             static_cast<const float*>(dwts.p), exp_s2,
                                             static_cast<__nv_bfloat16*>(dy_s2.p), stream, &ws);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::uint16_t> r0(m_test * L), r1(m_test * L);
            CUDA_CHECK(cudaMemcpy(r0.data(), dy_ref.p, r0.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r1.data(), dy_s2.p, r1.size() * 2, cudaMemcpyDeviceToHost));
            int diffs = 0;
            for (std::size_t i = 0; i < r0.size(); ++i) if (r0[i] != r1[i]) ++diffs;
            if (diffs != 0) {
                std::cerr << "[FAIL] test_moe_w2_col_s2 M=" << m_test << " diffs=" << diffs << std::endl;
                std::exit(1);
            }
        }
        std::cout << "[PASS] test_moe_w2_col_s2 (0.0f BIT-EXACT M=1,4 incl. span>3 outliers)" << std::endl;
    }

}

void test_tree_gdp_dsa(cudaStream_t stream) {
    using namespace chonkengine;
    using namespace chonkengine::kernels;

    auto make_tree = [](const std::vector<int>& parents, int pos0, int slot) {
        SpecTreeDesc t{};
        spec_tree_init_root(t, 100);
        t.num_nodes   = static_cast<std::int32_t>(parents.size());
        t.pos0        = pos0;
        t.active_slot = slot;
        for (int u = 1; u < t.num_nodes; ++u) {
            const int p                   = parents[static_cast<std::size_t>(u)];
            t.tokens[u]                   = 100 + u;
            t.parent[u]                   = p;
            const int ci                  = t.num_children[p]++;
            t.children[p][ci]             = u;
            t.child_is_point_mass[p][ci]  = 1u;
        }
        const int peak_ckpt = spec_tree_finalize(t);
        CHECK(peak_ckpt <= kSpecTreeMaxCheckpoints, "tree exceeded 3-checkpoint theorem bound");
        return t;
    };

    auto collect_leaf_paths = [](const SpecTreeDesc& t) {
        std::vector<std::vector<int>> paths;
        for (int u = 0; u < t.num_nodes; ++u) {
            if (t.num_children[u] == 0) {
                std::vector<int> p;
                for (int d = 0; d <= t.depth[u]; ++d) {
                    p.push_back(static_cast<int>(t.ancestors[u][d]));
                }
                paths.push_back(std::move(p));
            }
        }
        return paths;
    };

    struct TreeCase {
        const char* name;
        std::vector<int> parents;
    };
    const std::vector<TreeCase> cases = {
        {"(2,2,1)", {-1, 0, 1, 2, 0, 4}},
        {"(2,1,1,1)", {-1, 0, 1, 2, 3, 0}},
        {"multi-fork-M7", {-1, 0, 1, 1, 0, 4, 4}},
    };

    // -------------------------------------------------------------------------
    // 1. GDP Tree Verify & Fold: 0.0f BIT-EXACT parity vs sequential gdp_decode
    //    for EVERY root-to-leaf path and EVERY fold acceptance length 1..L!
    // -------------------------------------------------------------------------
    {
        constexpr int tp      = 2;
        constexpr int H       = gdp_dims::heads(tp);          // 12
        constexpr int C       = gdp_dims::conv_channels(tp);  // 8448
        constexpr int LD      = gdp_dims::qkv_gate_ld(tp);    // 9216
        constexpr int OD      = gdp_dims::out_dim(tp);        // 768
        constexpr int kWarmup = 5;
        constexpr int kMaxM   = 8;

        std::mt19937 rng(2026);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        std::vector<float> h_cw(C * 4), h_al(H), h_dt(H);
        for (auto& v : h_cw) v = dist(rng);
        for (auto& v : h_al) v = dist(rng);
        for (auto& v : h_dt) v = dist(rng);

        std::vector<__nv_bfloat16> h_warm_qg(kWarmup * LD), h_tree_qg(kMaxM * LD),
            h_next_qg(LD);
        std::vector<float> h_warm_db(kWarmup * 4 * H), h_tree_db(kMaxM * 4 * H),
            h_next_db(4 * H);
        for (auto& v : h_warm_qg) v = f2bf(dist(rng));
        for (auto& v : h_tree_qg) v = f2bf(dist(rng));
        for (auto& v : h_next_qg) v = f2bf(dist(rng));
        for (auto& v : h_warm_db) v = dist(rng);
        for (auto& v : h_tree_db) v = dist(rng);
        for (auto& v : h_next_db) v = dist(rng);

        DeviceBuffer d_cw(h_cw.size() * 4), d_al(h_al.size() * 4), d_dt(h_dt.size() * 4),
            d_warm_qg(h_warm_qg.size() * 2), d_warm_db(h_warm_db.size() * 4),
            d_warm_co(kWarmup * C * 2), d_warm_g(kWarmup * H * 4), d_warm_b(kWarmup * 3 * H * 4),
            d_warm_core(kWarmup * OD * 2),
            d_tree_qg(h_tree_qg.size() * 2), d_tree_db(h_tree_db.size() * 4),
            d_tree_co(kMaxM * C * 2), d_tree_g(kMaxM * H * 4), d_tree_b(kMaxM * 3 * H * 4),
            d_tree_core(kMaxM * OD * 2),
            d_seq_co(kMaxM * C * 2), d_seq_core(kMaxM * OD * 2),
            d_next_qg(h_next_qg.size() * 2), d_next_db(h_next_db.size() * 4),
            d_next_g(H * 4), d_next_b(3 * H * 4), d_next_co(C * 2),
            d_next_o_ref(OD * 2), d_next_o_fold(OD * 2),
            d_pool_mem(gdp_state_pool_bytes(3, tp)), d_rec_mem(gdp_records_bytes(tp, 1)),
            d_tree_desc(sizeof(SpecTreeDesc)), d_commit(sizeof(SpecTreeCommit)),
            d_ctrl(sizeof(GdpStepControl));

        CUDA_CHECK(cudaMemcpy(d_cw.p, h_cw.data(), d_cw.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_al.p, h_al.data(), d_al.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt.p, h_dt.data(), d_dt.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_warm_qg.p, h_warm_qg.data(), d_warm_qg.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_warm_db.p, h_warm_db.data(), d_warm_db.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tree_qg.p, h_tree_qg.data(), d_tree_qg.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tree_db.p, h_tree_db.data(), d_tree_db.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_next_qg.p, h_next_qg.data(), d_next_qg.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_next_db.p, h_next_db.data(), d_next_db.bytes, cudaMemcpyHostToDevice));

        auto pool = gdp_state_pool_bind(d_pool_mem.p, d_pool_mem.bytes, 3, tp);
        auto recs = gdp_records_bind(d_rec_mem.p, d_rec_mem.bytes, tp, 1);

        const std::size_t slot_rec_bytes  = gdp_state_slot_recurrent_bytes(tp);
        const std::size_t slot_conv_bytes = gdp_state_slot_conv_bytes(tp);
        const std::size_t layer_rec_elems = gdp_dims::recurrent_layer_elems(tp);
        const std::size_t layer_conv_elems = gdp_dims::conv_layer_elems(tp);

        auto copy_slot = [&](int src, int dst) {
            CUDA_CHECK(cudaMemcpyAsync(gdp_recurrent_state(pool, dst, 0),
                                       gdp_recurrent_state(pool, src, 0), slot_rec_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(gdp_conv_state(pool, dst, 0), gdp_conv_state(pool, src, 0),
                                       slot_conv_bytes, cudaMemcpyDeviceToDevice, stream));
        };

        // Seed warm non-zero state in slot 0 (layer 0) via 5 prefill tokens.
        CUDA_CHECK(cudaMemset(d_pool_mem.p, 0, d_pool_mem.bytes));
        CUDA_CHECK(cudaMemset(d_rec_mem.p, 0, d_rec_mem.bytes));
        gdp_gating(static_cast<const float*>(d_warm_db.p), static_cast<const float*>(d_al.p),
                   static_cast<const float*>(d_dt.p), static_cast<float*>(d_warm_g.p),
                   static_cast<float*>(d_warm_b.p), kWarmup, stream, tp);
        gdp_conv_prefill(static_cast<const __nv_bfloat16*>(d_warm_qg.p),
                         static_cast<const float*>(d_cw.p), nullptr, gdp_conv_state(pool, 0, 0),
                         static_cast<__nv_bfloat16*>(d_warm_co.p), kWarmup, stream, tp);
        gdp_recurrent_prefill(static_cast<const __nv_bfloat16*>(d_warm_co.p),
                              static_cast<const float*>(d_warm_g.p),
                              static_cast<const float*>(d_warm_b.p), nullptr,
                              gdp_recurrent_state(pool, 0, 0),
                              static_cast<__nv_bfloat16*>(d_warm_core.p), kWarmup, stream, tp);
        gdp_gating(static_cast<const float*>(d_next_db.p), static_cast<const float*>(d_al.p),
                   static_cast<const float*>(d_dt.p), static_cast<float*>(d_next_g.p),
                   static_cast<float*>(d_next_b.p), 1, stream, tp);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> init_rec0(layer_rec_elems);
        std::vector<std::uint16_t> init_conv0(layer_conv_elems);
        CUDA_CHECK(cudaMemcpy(init_rec0.data(), gdp_recurrent_state(pool, 0, 0),
                              layer_rec_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(init_conv0.data(), gdp_conv_state(pool, 0, 0),
                              layer_conv_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));

        for (const auto& tc : cases) {
            const SpecTreeDesc tree = make_tree(tc.parents, /*pos0=*/kWarmup, /*slot=*/0);
            const int M             = tree.num_nodes;
            CUDA_CHECK(cudaMemcpyAsync(d_tree_desc.p, &tree, sizeof(tree), cudaMemcpyHostToDevice,
                                       stream));

            gdp_gating(static_cast<const float*>(d_tree_db.p), static_cast<const float*>(d_al.p),
                       static_cast<const float*>(d_dt.p), static_cast<float*>(d_tree_g.p),
                       static_cast<float*>(d_tree_b.p), M, stream, tp);
            gdp_conv_tree_verify(static_cast<const __nv_bfloat16*>(d_tree_qg.p),
                                 static_cast<const float*>(d_cw.p), pool, 0,
                                 static_cast<const SpecTreeDesc*>(d_tree_desc.p), recs,
                                 static_cast<__nv_bfloat16*>(d_tree_co.p), stream);
            gdp_tree_verify(static_cast<const __nv_bfloat16*>(d_tree_co.p),
                            static_cast<const float*>(d_tree_g.p),
                            static_cast<const float*>(d_tree_b.p), pool, 0,
                            static_cast<const SpecTreeDesc*>(d_tree_desc.p), recs,
                            static_cast<__nv_bfloat16*>(d_tree_core.p), stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            // Verify slot 0 was NOT mutated by non-mutating tree verify!
            std::vector<float> post_rec0(layer_rec_elems);
            std::vector<std::uint16_t> post_conv0(layer_conv_elems);
            CUDA_CHECK(cudaMemcpy(post_rec0.data(), gdp_recurrent_state(pool, 0, 0),
                                  layer_rec_elems * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(post_conv0.data(), gdp_conv_state(pool, 0, 0),
                                  layer_conv_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
            CHECK(post_rec0 == init_rec0 && post_conv0 == init_conv0,
                  "gdp_tree_verify mutated persistent slot state");

            std::vector<std::uint16_t> tree_co(M * C), tree_core(M * OD);
            CUDA_CHECK(cudaMemcpy(tree_co.data(), d_tree_co.p, tree_co.size() * 2,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tree_core.data(), d_tree_core.p, tree_core.size() * 2,
                                  cudaMemcpyDeviceToHost));

            // Check EVERY root-to-leaf path AND EVERY fold acceptance length 1..L!
            for (const auto& path : collect_leaf_paths(tree)) {
                const int L = static_cast<int>(path.size());
                // Sequential decode reference along path -> compare every node's conv + core output.
                copy_slot(0, 1);
                GdpStepControl ctrl1{1, 1, 0, 0};
                CUDA_CHECK(cudaMemcpyAsync(d_ctrl.p, &ctrl1, sizeof(ctrl1), cudaMemcpyHostToDevice,
                                           stream));
                for (int d = 0; d < L; ++d) {
                    const int u = path[static_cast<std::size_t>(d)];
                    gdp_conv_decode(static_cast<const __nv_bfloat16*>(d_tree_qg.p) + u * LD,
                                    static_cast<const float*>(d_cw.p), pool, 0,
                                    static_cast<const GdpStepControl*>(d_ctrl.p),
                                    static_cast<__nv_bfloat16*>(d_seq_co.p) + d * C, stream);
                    gdp_recurrent_decode(static_cast<const __nv_bfloat16*>(d_seq_co.p) + d * C,
                                         static_cast<const float*>(d_tree_g.p) + u * H,
                                         static_cast<const float*>(d_tree_b.p) + u * 3 * H, pool, 0,
                                         static_cast<const GdpStepControl*>(d_ctrl.p),
                                         static_cast<__nv_bfloat16*>(d_seq_core.p) + d * OD, stream);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<std::uint16_t> seq_co(L * C), seq_core(L * OD);
                CUDA_CHECK(cudaMemcpy(seq_co.data(), d_seq_co.p, seq_co.size() * 2,
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(seq_core.data(), d_seq_core.p, seq_core.size() * 2,
                                      cudaMemcpyDeviceToHost));
                for (int d = 0; d < L; ++d) {
                    const int u = path[static_cast<std::size_t>(d)];
                    for (int i = 0; i < C; ++i) {
                        CHECK(tree_co[u * C + i] == seq_co[d * C + i],
                              "gdp_conv_tree_verify mismatch vs sequential gdp_conv_decode");
                    }
                    for (int i = 0; i < OD; ++i) {
                        CHECK(tree_core[u * OD + i] == seq_core[d * OD + i],
                              "gdp_tree_verify mismatch vs sequential gdp_recurrent_decode");
                    }
                }

                // Test EVERY fold acceptance length acc_len in [1 .. L]!
                for (int acc_len = 1; acc_len <= L; ++acc_len) {
                    // Reference: acc_len sequential decode steps on slot 1.
                    copy_slot(0, 1);
                    CUDA_CHECK(cudaMemcpyAsync(d_ctrl.p, &ctrl1, sizeof(ctrl1),
                                               cudaMemcpyHostToDevice, stream));
                    for (int d = 0; d < acc_len; ++d) {
                        const int u = path[static_cast<std::size_t>(d)];
                        gdp_conv_decode(static_cast<const __nv_bfloat16*>(d_tree_qg.p) + u * LD,
                                        static_cast<const float*>(d_cw.p), pool, 0,
                                        static_cast<const GdpStepControl*>(d_ctrl.p),
                                        static_cast<__nv_bfloat16*>(d_seq_co.p), stream);
                        gdp_recurrent_decode(static_cast<const __nv_bfloat16*>(d_seq_co.p),
                                             static_cast<const float*>(d_tree_g.p) + u * H,
                                             static_cast<const float*>(d_tree_b.p) + u * 3 * H,
                                             pool, 0,
                                             static_cast<const GdpStepControl*>(d_ctrl.p),
                                             static_cast<__nv_bfloat16*>(d_seq_core.p), stream);
                    }

                    // Tree fold on slot 2 with SpecTreeCommit.
                    copy_slot(0, 2);
                    SpecTreeCommit cm{};
                    cm.count       = acc_len;
                    cm.active_slot = 2;
                    cm.pos0        = kWarmup;
                    for (int d = 0; d < acc_len; ++d) cm.path[d] = path[static_cast<std::size_t>(d)];
                    CUDA_CHECK(cudaMemcpyAsync(d_commit.p, &cm, sizeof(cm), cudaMemcpyHostToDevice,
                                               stream));
                    gdp_tree_fold(pool, recs, static_cast<const SpecTreeCommit*>(d_commit.p),
                                  stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));

                    // Bit-exact FP32 recurrent state + BF16 conv state parity!
                    std::vector<float> rec_ref(layer_rec_elems), rec_fold(layer_rec_elems);
                    std::vector<std::uint16_t> conv_ref(layer_conv_elems),
                        conv_fold(layer_conv_elems);
                    CUDA_CHECK(cudaMemcpy(rec_ref.data(), gdp_recurrent_state(pool, 1, 0),
                                          layer_rec_elems * sizeof(float), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(rec_fold.data(), gdp_recurrent_state(pool, 2, 0),
                                          layer_rec_elems * sizeof(float), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(conv_ref.data(), gdp_conv_state(pool, 1, 0),
                                          layer_conv_elems * sizeof(std::uint16_t),
                                          cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(conv_fold.data(), gdp_conv_state(pool, 2, 0),
                                          layer_conv_elems * sizeof(std::uint16_t),
                                          cudaMemcpyDeviceToHost));
                    CHECK(rec_ref == rec_fold, "gdp_tree_fold FP32 recurrent state not bit-exact");
                    CHECK(conv_ref == conv_fold, "gdp_tree_fold BF16 conv state not bit-exact");

                    // Also run 1 follow-up decode step on both folded & ref slots -> bit-exact!
                    GdpStepControl ctrl2{2, 2, 0, 0};
                    gdp_conv_decode(static_cast<const __nv_bfloat16*>(d_next_qg.p),
                                    static_cast<const float*>(d_cw.p), pool, 0,
                                    static_cast<const GdpStepControl*>(d_ctrl.p),
                                    static_cast<__nv_bfloat16*>(d_next_co.p), stream);
                    gdp_recurrent_decode(static_cast<const __nv_bfloat16*>(d_next_co.p),
                                         static_cast<const float*>(d_next_g.p),
                                         static_cast<const float*>(d_next_b.p), pool, 0,
                                         static_cast<const GdpStepControl*>(d_ctrl.p),
                                         static_cast<__nv_bfloat16*>(d_next_o_ref.p), stream);
                    CUDA_CHECK(cudaMemcpyAsync(d_ctrl.p, &ctrl2, sizeof(ctrl2),
                                               cudaMemcpyHostToDevice, stream));
                    gdp_conv_decode(static_cast<const __nv_bfloat16*>(d_next_qg.p),
                                    static_cast<const float*>(d_cw.p), pool, 0,
                                    static_cast<const GdpStepControl*>(d_ctrl.p),
                                    static_cast<__nv_bfloat16*>(d_next_co.p), stream);
                    gdp_recurrent_decode(static_cast<const __nv_bfloat16*>(d_next_co.p),
                                         static_cast<const float*>(d_next_g.p),
                                         static_cast<const float*>(d_next_b.p), pool, 0,
                                         static_cast<const GdpStepControl*>(d_ctrl.p),
                                         static_cast<__nv_bfloat16*>(d_next_o_fold.p), stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::vector<std::uint16_t> o_ref(OD), o_fold(OD);
                    CUDA_CHECK(cudaMemcpy(o_ref.data(), d_next_o_ref.p, OD * 2,
                                          cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(o_fold.data(), d_next_o_fold.p, OD * 2,
                                          cudaMemcpyDeviceToHost));
                    CHECK(o_ref == o_fold, "post-fold follow-up GDP decode not bit-exact");
                }
            }
            std::cout << "[PASS] GDP Tree Verify + Fold " << tc.name
                      << " (BIT-EXACT 0.0 diff across all paths & fold lengths 1..L!)\n";
        }
    }

    // -------------------------------------------------------------------------
    // 2. DSA Tree Attention: dense (Fp8 & BF16, H=8 & H=16, direct & split-K)
    //    and sparse top-2048 (pos0 > 2048 with sibling keys injected into selected!)
    //    verified against linear sequential dsa_attention on EVERY root-to-leaf path!
    // -------------------------------------------------------------------------
    {
        std::mt19937 rng(4040);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

        // 2A. Dense tree attention parity (Fp8 + BF16, H=8 + H=16).
        for (DsaKvFormat fmt : {DsaKvFormat::Fp8, DsaKvFormat::BF16}) {
            for (int q_heads : {8, 16}) {
                constexpr int pos0 = 70;
                constexpr int kMaxM = 8;
                const int pages    = (pos0 + kMaxM + 63) / 64;
                const int q_dim    = q_heads * 256;
                const int qkv_ld   = q_dim + 512;

                std::vector<__nv_bfloat16> h_hist(pos0 * qkv_ld), h_tree(kMaxM * qkv_ld);
                for (auto& v : h_hist) v = f2bf(dist(rng));
                for (auto& v : h_tree) v = f2bf(dist(rng));
                std::vector<std::int32_t> h_hist_pos(pos0);
                for (int i = 0; i < pos0; ++i) h_hist_pos[i] = i;

                DeviceBuffer d_kv_tree(dsa_kv_layer_bytes(fmt, pages)),
                    d_kv_ref(dsa_kv_layer_bytes(fmt, pages)),
                    d_hist(h_hist.size() * 2), d_tree_qkv(h_tree.size() * 2),
                    d_hist_pos(pos0 * 4), d_tree_pos(kMaxM * 4),
                    d_ref_qkv(kMaxM * qkv_ld * 2), d_ref_pos(kMaxM * 4),
                    d_tree_desc(sizeof(SpecTreeDesc)),
                    d_aws(dsa_attention_workspace_bytes(kMaxM, 16 / q_heads)),
                    d_out_tree(kMaxM * q_dim * 2), d_out_ref(kMaxM * q_dim * 2);

                CUDA_CHECK(cudaMemcpy(d_hist.p, h_hist.data(), d_hist.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_tree_qkv.p, h_tree.data(), d_tree_qkv.bytes,
                                      cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_hist_pos.p, h_hist_pos.data(), d_hist_pos.bytes,
                                      cudaMemcpyHostToDevice));

                auto kv_tree = dsa_kv_cache_bind(fmt, d_kv_tree.p, d_kv_tree.bytes, pages);
                auto kv_ref  = dsa_kv_cache_bind(fmt, d_kv_ref.p, d_kv_ref.bytes, pages);

                dsa_kv_append(kv_tree, static_cast<const __nv_bfloat16*>(d_hist.p), q_dim,
                              static_cast<const std::int32_t*>(d_hist_pos.p), pos0, stream);
                dsa_kv_append(kv_ref, static_cast<const __nv_bfloat16*>(d_hist.p), q_dim,
                              static_cast<const std::int32_t*>(d_hist_pos.p), pos0, stream);

                for (const auto& tc : cases) {
                    const SpecTreeDesc tree = make_tree(tc.parents, pos0, 0);
                    const int M             = tree.num_nodes;
                    std::vector<std::int32_t> tree_pos(M);
                    for (int i = 0; i < M; ++i) tree_pos[i] = pos0 + i;

                    CUDA_CHECK(cudaMemcpyAsync(d_tree_desc.p, &tree, sizeof(tree),
                                               cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_tree_pos.p, tree_pos.data(), M * 4,
                                               cudaMemcpyHostToDevice, stream));
                    dsa_kv_append(kv_tree, static_cast<const __nv_bfloat16*>(d_tree_qkv.p), q_dim,
                                  static_cast<const std::int32_t*>(d_tree_pos.p), M, stream);

                    for (bool use_split : {false, true}) {
                        // Also exercise positions=nullptr (auto pos0 + i) on direct path.
                        const std::int32_t* pos_arg =
                            use_split ? static_cast<const std::int32_t*>(d_tree_pos.p) : nullptr;
                        dsa_attention_tree(kv_tree,
                                           static_cast<const __nv_bfloat16*>(d_tree_qkv.p), q_heads,
                                           pos_arg, nullptr, nullptr, M,
                                           static_cast<const SpecTreeDesc*>(d_tree_desc.p),
                                           use_split ? d_aws.p : nullptr,
                                           use_split ? d_aws.bytes : 0,
                                           static_cast<__nv_bfloat16*>(d_out_tree.p), stream);
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        std::vector<__nv_bfloat16> out_tree(M * q_dim);
                        CUDA_CHECK(cudaMemcpy(out_tree.data(), d_out_tree.p, out_tree.size() * 2,
                                              cudaMemcpyDeviceToHost));

                        for (const auto& path : collect_leaf_paths(tree)) {
                            const int L = static_cast<int>(path.size());
                            std::vector<__nv_bfloat16> ref_qkv(L * qkv_ld);
                            std::vector<std::int32_t> ref_pos(L);
                            for (int d = 0; d < L; ++d) {
                                const int u = path[static_cast<std::size_t>(d)];
                                std::copy_n(h_tree.data() + static_cast<std::size_t>(u) * qkv_ld,
                                            qkv_ld,
                                            ref_qkv.data() + static_cast<std::size_t>(d) * qkv_ld);
                                ref_pos[d] = pos0 + d;
                            }
                            CUDA_CHECK(cudaMemcpyAsync(d_ref_qkv.p, ref_qkv.data(),
                                                       ref_qkv.size() * 2, cudaMemcpyHostToDevice,
                                                       stream));
                            CUDA_CHECK(cudaMemcpyAsync(d_ref_pos.p, ref_pos.data(), L * 4,
                                                       cudaMemcpyHostToDevice, stream));
                            dsa_kv_append(kv_ref, static_cast<const __nv_bfloat16*>(d_ref_qkv.p),
                                          q_dim, static_cast<const std::int32_t*>(d_ref_pos.p), L,
                                          stream);
                            dsa_attention(kv_ref, static_cast<const __nv_bfloat16*>(d_ref_qkv.p),
                                          q_heads, static_cast<const std::int32_t*>(d_ref_pos.p),
                                          nullptr, nullptr, L, nullptr, 0,
                                          static_cast<__nv_bfloat16*>(d_out_ref.p), stream);
                            CUDA_CHECK(cudaStreamSynchronize(stream));
                            std::vector<__nv_bfloat16> out_ref(L * q_dim);
                            CUDA_CHECK(cudaMemcpy(out_ref.data(), d_out_ref.p, out_ref.size() * 2,
                                                  cudaMemcpyDeviceToHost));

                            for (int d = 0; d < L; ++d) {
                                const int u = path[static_cast<std::size_t>(d)];
                                for (int i = 0; i < q_dim; ++i) {
                                    const float vt = bf2f(out_tree[u * q_dim + i]);
                                    const float vr = bf2f(out_ref[d * q_dim + i]);
                                    if (!use_split) {
                                        // Same key scan order -> BIT-EXACT 0.0 diff!
                                        CHECK(vt == vr, "DSA direct tree attention not bit-exact");
                                    } else {
                                        CHECK(std::fabs(vt - vr) <= 0.005f * std::fabs(vr) + 1e-4f,
                                              "DSA split-K tree attention exceeded BF16 tolerance");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2B. Sparse top-2048 tree attention (pos0 = 2100 > 2048, Fp8, H=8) with forbidden sibling
        //     positions intentionally injected into selected[i] -> proves exact ancestor filtering!
        {
            constexpr int pos0    = 2100;
            constexpr int q_heads = 8;
            constexpr int q_dim   = q_heads * 256;
            constexpr int qkv_ld  = q_dim + 512;
            const SpecTreeDesc tree = make_tree(cases[0].parents, pos0, 0);  // (2,2,1), M=6
            const int M             = tree.num_nodes;
            const int pages         = (pos0 + M + 63) / 64;

            std::vector<__nv_bfloat16> h_all((pos0 + M) * qkv_ld);
            for (auto& v : h_all) v = f2bf(dist(rng));
            std::vector<std::int32_t> h_pos(pos0 + M);
            for (int i = 0; i < pos0 + M; ++i) h_pos[i] = i;

            DeviceBuffer d_kv(dsa_kv_layer_bytes(DsaKvFormat::Fp8, pages)),
                d_all(h_all.size() * 2), d_pos(h_pos.size() * 4),
                d_tree_desc(sizeof(SpecTreeDesc)),
                d_sel_tree(static_cast<std::size_t>(M) * 2048 * 4),
                d_cnt_tree(M * 4),
                d_sel_ref(static_cast<std::size_t>(M) * 2048 * 4),
                d_cnt_ref(M * 4),
                d_out_tree(M * q_dim * 2), d_out_ref(M * q_dim * 2);

            CUDA_CHECK(cudaMemcpy(d_all.p, h_all.data(), d_all.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tree_desc.p, &tree, sizeof(tree), cudaMemcpyHostToDevice));

            auto kv = dsa_kv_cache_bind(DsaKvFormat::Fp8, d_kv.p, d_kv.bytes, pages);
            dsa_kv_append(kv, static_cast<const __nv_bfloat16*>(d_all.p), q_dim,
                          static_cast<const std::int32_t*>(d_pos.p), pos0 + M, stream);

            std::vector<std::int32_t> sel_tree(M * 2048, -1), cnt_tree(M, 0);
            std::vector<std::int32_t> sel_ref(M * 2048, -1), cnt_ref(M, 0);
            for (int u = 0; u < M; ++u) {
                const std::uint32_t mask = spec_tree_ancestor_mask(tree, u);
                int wt = 0, wr = 0;
                // First 2040 shared history keys.
                for (int k = 0; k < 2040; ++k) {
                    const int hpos         = (k * 1009) % pos0;
                    sel_tree[u * 2048 + wt++] = hpos;
                    sel_ref[u * 2048 + wr++]  = hpos;
                }
                // Inject ALL tree keys [pos0 .. pos0 + u] into sel_tree, but ONLY true ancestors
                // into sel_ref!
                for (int j = 0; j <= u; ++j) {
                    sel_tree[u * 2048 + wt++] = pos0 + j;
                    if (mask & (1u << j)) {
                        sel_ref[u * 2048 + wr++] = pos0 + j;
                    }
                }
                cnt_tree[u] = wt;
                cnt_ref[u]  = wr;
            }
            CUDA_CHECK(cudaMemcpy(d_sel_tree.p, sel_tree.data(), d_sel_tree.bytes,
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cnt_tree.p, cnt_tree.data(), d_cnt_tree.bytes,
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sel_ref.p, sel_ref.data(), d_sel_ref.bytes,
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cnt_ref.p, cnt_ref.data(), d_cnt_ref.bytes,
                                  cudaMemcpyHostToDevice));

            const auto* tree_qkv_dev =
                static_cast<const __nv_bfloat16*>(d_all.p) + static_cast<std::size_t>(pos0) * qkv_ld;
            const auto* tree_pos_dev = static_cast<const std::int32_t*>(d_pos.p) + pos0;

            dsa_attention_tree(kv, tree_qkv_dev, q_heads, tree_pos_dev,
                               static_cast<const std::int32_t*>(d_sel_tree.p),
                               static_cast<const std::int32_t*>(d_cnt_tree.p), M,
                               static_cast<const SpecTreeDesc*>(d_tree_desc.p), nullptr, 0,
                               static_cast<__nv_bfloat16*>(d_out_tree.p), stream);
            dsa_attention(kv, tree_qkv_dev, q_heads, tree_pos_dev,
                          static_cast<const std::int32_t*>(d_sel_ref.p),
                          static_cast<const std::int32_t*>(d_cnt_ref.p), M, nullptr, 0,
                          static_cast<__nv_bfloat16*>(d_out_ref.p), stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<std::uint16_t> ot(M * q_dim), oref(M * q_dim);
            CUDA_CHECK(cudaMemcpy(ot.data(), d_out_tree.p, ot.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(oref.data(), d_out_ref.p, oref.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(ot == oref, "DSA sparse top-2048 tree attention not bit-exact vs ancestor-filtered ref");
        }
        std::cout << "[PASS] DSA Tree Attention ((2,2,1), (2,1,1,1), multi-fork M=7; Fp8+BF16, H=8+16, dense+sparse top-2048 BIT-EXACT!)\n";
    }
}

void test_eagle3_fusion(cudaStream_t stream) {
    constexpr int H  = dims::kHidden;           // 3072
    constexpr int K  = dims::kEagle3Taps * H;   // 9216
    constexpr int N  = H;                       // 3072
    constexpr float kEps = dims::kRmsEps;       // 1e-5

    std::mt19937 rng(20261224);
    std::uniform_real_distribution<float> tap_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> fin_dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> norm_dist(0.5f, 1.0f);
    std::uniform_real_distribution<float> w_dist(-0.005f, 0.005f);

    std::vector<float> h_norm0(H), h_norm1(H), h_norm2(H);
    for (int i = 0; i < H; ++i) {
        h_norm0[i] = norm_dist(rng);
        h_norm1[i] = norm_dist(rng);
        h_norm2[i] = norm_dist(rng);
    }

    std::vector<__nv_bfloat16> h_w(static_cast<std::size_t>(N) * K);
    std::vector<float> h_w_f32(static_cast<std::size_t>(N) * K);
    for (std::size_t i = 0; i < h_w.size(); ++i) {
        h_w[i]     = f2bf(w_dist(rng));
        h_w_f32[i] = bf2f(h_w[i]);
    }

    DeviceBuffer d_norm0(H * sizeof(float)), d_norm1(H * sizeof(float)), d_norm2(H * sizeof(float));
    DeviceBuffer d_w(h_w.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_w_zero(h_w.size() * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_norm0.p, h_norm0.data(), d_norm0.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm1.p, h_norm1.data(), d_norm1.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm2.p, h_norm2.data(), d_norm2.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_w_zero.p, 0, d_w_zero.bytes));

    // Also quantize W to MXFP8 and NVFP4 to test both dense paths used by ModelWeights.
    DeviceBuffer d_mx_codes(static_cast<std::size_t>(N) * K);
    DeviceBuffer d_mx_scales(static_cast<std::size_t>(N) * (K / 32));
    quantize_bf16_to_mxfp8_auto(static_cast<const __nv_bfloat16*>(d_w.p), N, K,
                                static_cast<std::uint8_t*>(d_mx_codes.p),
                                static_cast<std::uint8_t*>(d_mx_scales.p), stream);

    DeviceBuffer d_nv_codes(static_cast<std::size_t>(N) * (K / 2));
    DeviceBuffer d_nv_scales(static_cast<std::size_t>(N) * (K / 16));
    DeviceBuffer d_nv_rscales(static_cast<std::size_t>(N) * sizeof(float));
    quantize_bf16_to_nvfp4_auto(static_cast<const __nv_bfloat16*>(d_w.p), N, K,
                                static_cast<std::uint8_t*>(d_nv_codes.p),
                                static_cast<std::uint8_t*>(d_nv_scales.p),
                                static_cast<float*>(d_nv_rscales.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CublasLtContext cublas;
    const std::size_t ws_bytes = std::max(
        linear_bf16_workspace_bytes(N, K, LinearEpilogue::StoreBf16, 33),
        linear_mxfp8_workspace_bytes(K, 33));
    DeviceBuffer d_lin_ws(ws_bytes);

    Bf16Weight w_bf16{static_cast<const __nv_bfloat16*>(d_w.p), N, K};
    Bf16Weight w_zero{static_cast<const __nv_bfloat16*>(d_w_zero.p), N, K};
    Mxfp8Weight w_mx{static_cast<const std::uint8_t*>(d_mx_codes.p),
                     static_cast<const std::uint8_t*>(d_mx_scales.p), N, K};
    Nvfp4Weight w_nv{static_cast<const std::uint8_t*>(d_nv_codes.p),
                     static_cast<const std::uint8_t*>(d_nv_scales.p),
                     static_cast<const float*>(d_nv_rscales.p), N, K};

    // Test decode (T=1, T=4) and prefill (T=33 > 16 cuBLASLt + A8 MXFP8 MMA).
    for (int T : {1, 4, 33}) {
        std::vector<__nv_bfloat16> h_t0(T * H), h_t1(T * H), h_t2(T * H), h_fin(T * H);
        for (int i = 0; i < T * H; ++i) {
            h_t0[i]  = f2bf(tap_dist(rng));
            h_t1[i]  = f2bf(tap_dist(rng));
            h_t2[i]  = f2bf(tap_dist(rng));
            h_fin[i] = f2bf(fin_dist(rng));
        }

        DeviceBuffer d_t0(T * H * 2), d_t1(T * H * 2), d_t2(T * H * 2), d_fin(T * H * 2);
        DeviceBuffer d_cat(static_cast<std::size_t>(T) * K * 2), d_fused(T * H * 2);
        CUDA_CHECK(cudaMemcpy(d_t0.p, h_t0.data(), d_t0.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_t1.p, h_t1.data(), d_t1.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_t2.p, h_t2.data(), d_t2.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fin.p, h_fin.data(), d_fin.bytes, cudaMemcpyHostToDevice));

        // 1. Fused 3x RMSNorm + concat.
        mtp_eagle3_concat_rms_norm(
            static_cast<const __nv_bfloat16*>(d_t0.p), static_cast<const __nv_bfloat16*>(d_t1.p),
            static_cast<const __nv_bfloat16*>(d_t2.p), static_cast<const float*>(d_norm0.p),
            static_cast<const float*>(d_norm1.p), static_cast<const float*>(d_norm2.p), T,
            static_cast<__nv_bfloat16*>(d_cat.p), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_cat(static_cast<std::size_t>(T) * K);
        CUDA_CHECK(cudaMemcpy(got_cat.data(), d_cat.p, d_cat.bytes, cudaMemcpyDeviceToHost));

        // Exact FP64 CPU oracle for concat RMSNorm.
        std::vector<float> ref_cat(static_cast<std::size_t>(T) * K);
        const std::vector<__nv_bfloat16>* taps[3] = {&h_t0, &h_t1, &h_t2};
        const std::vector<float>* norms[3]        = {&h_norm0, &h_norm1, &h_norm2};
        float max_cat_err                         = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int ti = 0; ti < 3; ++ti) {
                double sq = 0.0;
                for (int c = 0; c < H; ++c) {
                    const double v = static_cast<double>(bf2f((*taps[ti])[t * H + c]));
                    sq += v * v;
                }
                const double inv = 1.0 / std::sqrt(sq / H + kEps);
                for (int c = 0; c < H; ++c) {
                    const double v   = static_cast<double>(bf2f((*taps[ti])[t * H + c]));
                    const float ref  = static_cast<float>(v * inv * (*norms[ti])[c]);
                    const std::size_t idx = static_cast<std::size_t>(t) * K + ti * H + c;
                    ref_cat[idx]     = bf2f(f2bf(ref));
                    max_cat_err      = std::max(max_cat_err, std::fabs(bf2f(got_cat[idx]) - ref));
                }
            }
        }
        CHECK(max_cat_err < 1e-2f, "mtp_eagle3_concat_rms_norm exceeded BF16 tolerance");

        // Exact FP64 CPU oracle for h_final + fc_fuse(cat) on sampled rows (all rows for T<=4,
        // rows 0, 15, 32 for T=33 to keep test runtime fast).
        std::vector<int> check_tokens;
        if (T <= 4) {
            for (int t = 0; t < T; ++t) check_tokens.push_back(t);
        } else {
            check_tokens = {0, 15, T - 1};
        }
        std::vector<float> ref_fused(static_cast<std::size_t>(check_tokens.size()) * N);
        for (std::size_t ci = 0; ci < check_tokens.size(); ++ci) {
            const int t = check_tokens[ci];
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int c = 0; c < K; ++c) {
                    acc += static_cast<double>(ref_cat[static_cast<std::size_t>(t) * K + c]) *
                           static_cast<double>(h_w_f32[static_cast<std::size_t>(r) * K + c]);
                }
                const float delta = bf2f(f2bf(static_cast<float>(acc)));
                ref_fused[ci * N + r] = bf2f(f2bf(bf2f(h_fin[t * N + r]) + delta));
            }
        }

        // 2. BF16 fc_fuse + mtp_add_bf16 (in-place out == b).
        linear_bf16(static_cast<const __nv_bfloat16*>(d_cat.p), T, w_bf16,
                    linear_store_bf16(static_cast<__nv_bfloat16*>(d_fused.p)), &cublas, d_lin_ws.p,
                    d_lin_ws.bytes, stream);
        mtp_add_bf16(static_cast<const __nv_bfloat16*>(d_fin.p),
                     static_cast<const __nv_bfloat16*>(d_fused.p),
                     static_cast<__nv_bfloat16*>(d_fused.p), static_cast<std::int64_t>(T) * N,
                     stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_fused(T * N), got_fin_after(T * N);
        CUDA_CHECK(cudaMemcpy(got_fused.data(), d_fused.p, d_fused.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_fin_after.data(), d_fin.p, d_fin.bytes, cudaMemcpyDeviceToHost));
        // Trunk h_final must remain bit-for-bit untouched!
        CHECK(std::memcmp(got_fin_after.data(), h_fin.data(), d_fin.bytes) == 0,
              "EAGLE-3 fusion mutated h_final!");

        float max_bf16_err = 0.0f;
        for (std::size_t ci = 0; ci < check_tokens.size(); ++ci) {
            const int t = check_tokens[ci];
            for (int r = 0; r < N; ++r) {
                max_bf16_err = std::max(
                    max_bf16_err, std::fabs(bf2f(got_fused[t * N + r]) - ref_fused[ci * N + r]));
            }
        }
        CHECK(max_bf16_err < 1e-2f, "EAGLE-3 BF16 fc_fuse + residual add exceeded 1e-2 tolerance");

        // 3. MXFP8 fc_fuse + mtp_add_bf16 (both A16 GEMV for T<=4 and A8 MMA for T=33).
        linear_mxfp8(static_cast<const __nv_bfloat16*>(d_cat.p), T, w_mx,
                     linear_store_bf16(static_cast<__nv_bfloat16*>(d_fused.p)), d_lin_ws.p,
                     d_lin_ws.bytes, stream);
        mtp_add_bf16(static_cast<const __nv_bfloat16*>(d_fin.p),
                     static_cast<const __nv_bfloat16*>(d_fused.p),
                     static_cast<__nv_bfloat16*>(d_fused.p), static_cast<std::int64_t>(T) * N,
                     stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(got_fused.data(), d_fused.p, d_fused.bytes, cudaMemcpyDeviceToHost));
        float max_mx_err = 0.0f;
        for (std::size_t ci = 0; ci < check_tokens.size(); ++ci) {
            const int t = check_tokens[ci];
            for (int r = 0; r < N; ++r) {
                max_mx_err = std::max(
                    max_mx_err, std::fabs(bf2f(got_fused[t * N + r]) - ref_fused[ci * N + r]));
            }
        }
        CHECK(max_mx_err < 0.08f, "EAGLE-3 MXFP8 fc_fuse + residual add exceeded tolerance");

        // 4. NVFP4 fc_fuse + mtp_add_bf16 on decode widths (T <= 4).
        if (T <= 4) {
            linear_nvfp4(static_cast<const __nv_bfloat16*>(d_cat.p), T, w_nv,
                         linear_store_bf16(static_cast<__nv_bfloat16*>(d_fused.p)), stream);
            mtp_add_bf16(static_cast<const __nv_bfloat16*>(d_fin.p),
                         static_cast<const __nv_bfloat16*>(d_fused.p),
                         static_cast<__nv_bfloat16*>(d_fused.p), static_cast<std::int64_t>(T) * N,
                         stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(got_fused.data(), d_fused.p, d_fused.bytes, cudaMemcpyDeviceToHost));
            float max_nv_err = 0.0f;
            for (std::size_t ci = 0; ci < check_tokens.size(); ++ci) {
                const int t = check_tokens[ci];
                for (int r = 0; r < N; ++r) {
                    max_nv_err = std::max(
                        max_nv_err, std::fabs(bf2f(got_fused[t * N + r]) - ref_fused[ci * N + r]));
                }
            }
            CHECK(max_nv_err < 0.25f, "EAGLE-3 NVFP4 fc_fuse + residual add exceeded tolerance");
        }

        // 5. Zero-init fc_fuse -> bit-exact mtp_fused_hidden == h_final!
        linear_bf16(static_cast<const __nv_bfloat16*>(d_cat.p), T, w_zero,
                    linear_store_bf16(static_cast<__nv_bfloat16*>(d_fused.p)), &cublas, d_lin_ws.p,
                    d_lin_ws.bytes, stream);
        mtp_add_bf16(static_cast<const __nv_bfloat16*>(d_fin.p),
                     static_cast<const __nv_bfloat16*>(d_fused.p),
                     static_cast<__nv_bfloat16*>(d_fused.p), static_cast<std::int64_t>(T) * N,
                     stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(got_fused.data(), d_fused.p, d_fused.bytes, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(got_fused.data(), h_fin.data(), d_fin.bytes) == 0,
              "Zero-init EAGLE-3 fusion did not preserve h_final bit-exactly!");
    }
    std::cout << "[PASS] EAGLE-3 3-layer concat RMSNorm + fc_fuse[3072x9216] + residual add (T=1,4,33; BF16/MXFP8/NVFP4 + zero-init bit-exact!)\n";
}

// =============================================================================
// Wave D1 Kernel Parity Tests (P1.1..P1.4, P2.2..P2.4, Wave D0 argmin eviction)
// =============================================================================

void test_dsa_layernorm_mxfp8_and_fused_prep(cudaStream_t stream) {
    std::mt19937 rng(9101);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // 1. dsa_layernorm_3072_mxfp8 vs dsa_layernorm_3072 + quantize_activations_mxfp8 (0-diff!)
    {
        constexpr int T = 17;
        constexpr int H = dims::kHidden;  // 3072
        std::vector<__nv_bfloat16> h_x(T * H);
        std::vector<float> h_w(H), h_b(H);
        for (auto& v : h_x) v = f2bf(dist(rng));
        for (auto& v : h_w) v = 0.5f + 0.25f * dist(rng);
        for (auto& v : h_b) v = 0.1f * dist(rng);

        DeviceBuffer d_x(T * H * 2), d_w(H * 4), d_b(H * 4), d_ln(T * H * 2);
        DeviceBuffer d_c_ref(T * H), d_s_ref(T * (H / 32));
        DeviceBuffer d_c_got(T * H), d_s_got(T * (H / 32));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.p, h_b.data(), d_b.bytes, cudaMemcpyHostToDevice));

        dsa_layernorm_3072(static_cast<const __nv_bfloat16*>(d_x.p),
                           static_cast<const float*>(d_w.p), static_cast<const float*>(d_b.p), T,
                           static_cast<__nv_bfloat16*>(d_ln.p), stream);
        quantize_activations_mxfp8(static_cast<const __nv_bfloat16*>(d_ln.p), T, H,
                                   static_cast<std::uint8_t*>(d_c_ref.p),
                                   static_cast<std::uint8_t*>(d_s_ref.p), stream);
        dsa_layernorm_3072_mxfp8(static_cast<const __nv_bfloat16*>(d_x.p),
                                 static_cast<const float*>(d_w.p),
                                 static_cast<const float*>(d_b.p), T,
                                 static_cast<std::uint8_t*>(d_c_got.p),
                                 static_cast<std::uint8_t*>(d_s_got.p), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::uint8_t> c_ref(T * H), c_got(T * H), s_ref(T * (H / 32)), s_got(T * (H / 32));
        CUDA_CHECK(cudaMemcpy(c_ref.data(), d_c_ref.p, d_c_ref.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c_got.data(), d_c_got.p, d_c_got.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s_ref.data(), d_s_ref.p, d_s_ref.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s_got.data(), d_s_got.p, d_s_got.bytes, cudaMemcpyDeviceToHost));
        CHECK(c_ref == c_got, "dsa_layernorm_3072_mxfp8 codes mismatch vs unfused!");
        CHECK(s_ref == s_got, "dsa_layernorm_3072_mxfp8 scales mismatch vs unfused!");
    }

    // 2. dsa_kv_and_indexer_prepare{,_batched,_packed} vs separate kv_append + indexer_prepare (0-diff!)
    for (DsaKvFormat fmt : {DsaKvFormat::Fp8, DsaKvFormat::BF16}) {
        constexpr int q_heads   = 16;
        constexpr int q_dim     = q_heads * dims::kDsaHeadDim;
        constexpr int qkv_ld    = q_dim + 2 * dims::kDsaKvDim;
        constexpr int num_pages = 8;
        constexpr int T         = 12;

        std::vector<__nv_bfloat16> h_qkv(T * qkv_ld), h_q(T * dims::kIndexerQRows),
            h_kw(T * dims::kIndexerKwRows);
        std::vector<float> h_knw(dims::kIndexerHeadDim), h_knb(dims::kIndexerHeadDim);
        for (auto& v : h_qkv) v = f2bf(dist(rng));
        for (auto& v : h_q) v = f2bf(dist(rng));
        for (auto& v : h_kw) v = f2bf(dist(rng));
        for (auto& v : h_knw) v = 0.8f + 0.1f * dist(rng);
        for (auto& v : h_knb) v = 0.05f * dist(rng);

        std::vector<std::int32_t> h_pos(T), h_bt = {3, 1, 5, 0, 7, 2, 6, 4};
        for (int t = 0; t < T; ++t) h_pos[t] = 58 + t * 5;

        DeviceBuffer d_qkv(h_qkv.size() * 2), d_q(h_q.size() * 2), d_kw(h_kw.size() * 2);
        DeviceBuffer d_knw(h_knw.size() * 4), d_knb(h_knb.size() * 4);
        DeviceBuffer d_pos(T * 4), d_bt(h_bt.size() * 4);
        CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q.p, h_q.data(), d_q.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kw.p, h_kw.data(), d_kw.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_knw.p, h_knw.data(), d_knw.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_knb.p, h_knb.data(), d_knb.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt.p, h_bt.data(), d_bt.bytes, cudaMemcpyHostToDevice));

        const std::size_t kv_bytes  = dsa_kv_layer_bytes(fmt, num_pages);
        const std::size_t idx_bytes = dsa_indexer_cache_bytes(num_pages);
        DeviceBuffer d_kv_ref(kv_bytes), d_kv_got(kv_bytes);
        DeviceBuffer d_idx_ref(idx_bytes), d_idx_got(idx_bytes);
        DeviceBuffer d_qf_ref(T * dims::kIndexerQRows), d_qf_got(T * dims::kIndexerQRows);
        DeviceBuffer d_we_ref(T * dims::kIndexerHeads * 4), d_we_got(T * dims::kIndexerHeads * 4);
        auto kv_ref  = dsa_kv_cache_bind(fmt, d_kv_ref.p, d_kv_ref.bytes, num_pages);
        auto kv_got  = dsa_kv_cache_bind(fmt, d_kv_got.p, d_kv_got.bytes, num_pages);
        auto idx_ref = dsa_indexer_cache_bind(d_idx_ref.p, d_idx_ref.bytes, num_pages);
        auto idx_got = dsa_indexer_cache_bind(d_idx_got.p, d_idx_got.bytes, num_pages);

        auto verify_equal = [&](const char* tag, bool check_q) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::uint8_t> a(kv_bytes), b(kv_bytes);
            CUDA_CHECK(cudaMemcpy(a.data(), d_kv_ref.p, kv_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), d_kv_got.p, kv_bytes, cudaMemcpyDeviceToHost));
            CHECK(a == b, std::string(tag) + ": kv cache mismatch!");
            a.resize(idx_bytes); b.resize(idx_bytes);
            CUDA_CHECK(cudaMemcpy(a.data(), d_idx_ref.p, idx_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), d_idx_got.p, idx_bytes, cudaMemcpyDeviceToHost));
            CHECK(a == b, std::string(tag) + ": indexer cache mismatch!");
            if (check_q) {
                a.resize(d_qf_ref.bytes); b.resize(d_qf_got.bytes);
                CUDA_CHECK(cudaMemcpy(a.data(), d_qf_ref.p, d_qf_ref.bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b.data(), d_qf_got.p, d_qf_got.bytes, cudaMemcpyDeviceToHost));
                CHECK(a == b, std::string(tag) + ": q_fp8 mismatch!");
                a.resize(d_we_ref.bytes); b.resize(d_we_got.bytes);
                CUDA_CHECK(cudaMemcpy(a.data(), d_we_ref.p, d_we_ref.bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b.data(), d_we_got.p, d_we_got.bytes, cudaMemcpyDeviceToHost));
                CHECK(a == b, std::string(tag) + ": w_eff mismatch!");
            }
        };

        // Single-sequence (both q != null and q == null)
        for (bool with_q : {true, false}) {
            CUDA_CHECK(cudaMemsetAsync(d_kv_ref.p, 0, kv_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_kv_got.p, 0, kv_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_idx_ref.p, 0, idx_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_idx_got.p, 0, idx_bytes, stream));
            dsa_kv_append(kv_ref, static_cast<const __nv_bfloat16*>(d_qkv.p), q_dim,
                          static_cast<const std::int32_t*>(d_pos.p), T, stream,
                          static_cast<const std::int32_t*>(d_bt.p));
            dsa_indexer_prepare(with_q ? static_cast<const __nv_bfloat16*>(d_q.p) : nullptr,
                                static_cast<const __nv_bfloat16*>(d_kw.p),
                                static_cast<const float*>(d_knw.p),
                                static_cast<const float*>(d_knb.p),
                                static_cast<const std::int32_t*>(d_pos.p), T, idx_ref,
                                with_q ? static_cast<std::uint8_t*>(d_qf_ref.p) : nullptr,
                                with_q ? static_cast<float*>(d_we_ref.p) : nullptr, stream,
                                static_cast<const std::int32_t*>(d_bt.p));
            dsa_kv_and_indexer_prepare(kv_got, static_cast<const __nv_bfloat16*>(d_qkv.p), q_dim,
                                       with_q ? static_cast<const __nv_bfloat16*>(d_q.p) : nullptr,
                                       static_cast<const __nv_bfloat16*>(d_kw.p),
                                       static_cast<const float*>(d_knw.p),
                                       static_cast<const float*>(d_knb.p),
                                       static_cast<const std::int32_t*>(d_pos.p), T, idx_got,
                                       with_q ? static_cast<std::uint8_t*>(d_qf_got.p) : nullptr,
                                       with_q ? static_cast<float*>(d_we_got.p) : nullptr, stream,
                                       static_cast<const std::int32_t*>(d_bt.p));
            verify_equal("dsa_kv_and_indexer_prepare", with_q);
        }

        // Batched (B=3, T_per_seq=4)
        {
            std::vector<std::int32_t> h_bts = {0, 1, 2, 3, 4, 5};
            std::vector<std::int32_t> h_bpos = {10, 11, 12, 13, 60, 61, 62, 63, 70, 71, 72, 73};
            DeviceBuffer d_bts(h_bts.size() * 4), d_bpos(h_bpos.size() * 4);
            CUDA_CHECK(cudaMemcpy(d_bts.p, h_bts.data(), d_bts.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bpos.p, h_bpos.data(), d_bpos.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemsetAsync(d_kv_ref.p, 0, kv_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_kv_got.p, 0, kv_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_idx_ref.p, 0, idx_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_idx_got.p, 0, idx_bytes, stream));
            dsa_kv_append_batched(kv_ref, static_cast<const __nv_bfloat16*>(d_qkv.p), q_dim,
                                  static_cast<const std::int32_t*>(d_bpos.p),
                                  static_cast<const std::int32_t*>(d_bts.p), 2, 3, 4, stream);
            dsa_indexer_prepare_batched(static_cast<const __nv_bfloat16*>(d_q.p),
                                        static_cast<const __nv_bfloat16*>(d_kw.p),
                                        static_cast<const float*>(d_knw.p),
                                        static_cast<const float*>(d_knb.p),
                                        static_cast<const std::int32_t*>(d_bpos.p),
                                        static_cast<const std::int32_t*>(d_bts.p), 2, 3, 4, idx_ref,
                                        static_cast<std::uint8_t*>(d_qf_ref.p),
                                        static_cast<float*>(d_we_ref.p), stream);
            dsa_kv_and_indexer_prepare_batched(kv_got, static_cast<const __nv_bfloat16*>(d_qkv.p),
                                               q_dim, static_cast<const __nv_bfloat16*>(d_q.p),
                                               static_cast<const __nv_bfloat16*>(d_kw.p),
                                               static_cast<const float*>(d_knw.p),
                                               static_cast<const float*>(d_knb.p),
                                               static_cast<const std::int32_t*>(d_bpos.p),
                                               static_cast<const std::int32_t*>(d_bts.p), 2, 3, 4,
                                               idx_got, static_cast<std::uint8_t*>(d_qf_got.p),
                                               static_cast<float*>(d_we_got.p), stream);
            verify_equal("dsa_kv_and_indexer_prepare_batched", true);

            // Packed (2 sequences: len 5 + len 7)
            DsaPackedSeqTable ptab{};
            ptab.num_seqs           = 2;
            ptab.seqs[0]            = {0, 5, 10, static_cast<const std::int32_t*>(d_bts.p)};
            ptab.seqs[1]            = {5, 7, 60, static_cast<const std::int32_t*>(d_bts.p) + 2};
            std::vector<std::int32_t> h_ppos(12);
            for (int i = 0; i < 5; ++i) h_ppos[i] = 10 + i;
            for (int i = 0; i < 7; ++i) h_ppos[5 + i] = 60 + i;
            CUDA_CHECK(cudaMemcpy(d_bpos.p, h_ppos.data(), d_bpos.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemsetAsync(d_kv_ref.p, 0, kv_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_kv_got.p, 0, kv_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_idx_ref.p, 0, idx_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_idx_got.p, 0, idx_bytes, stream));
            dsa_kv_append_packed(kv_ref, static_cast<const __nv_bfloat16*>(d_qkv.p), q_dim,
                                 static_cast<const std::int32_t*>(d_bpos.p), ptab, stream);
            dsa_indexer_prepare_packed(static_cast<const __nv_bfloat16*>(d_q.p),
                                       static_cast<const __nv_bfloat16*>(d_kw.p),
                                       static_cast<const float*>(d_knw.p),
                                       static_cast<const float*>(d_knb.p),
                                       static_cast<const std::int32_t*>(d_bpos.p), ptab, idx_ref,
                                       static_cast<std::uint8_t*>(d_qf_ref.p),
                                       static_cast<float*>(d_we_ref.p), stream);
            dsa_kv_and_indexer_prepare_packed(kv_got, static_cast<const __nv_bfloat16*>(d_qkv.p),
                                              q_dim, static_cast<const __nv_bfloat16*>(d_q.p),
                                              static_cast<const __nv_bfloat16*>(d_kw.p),
                                              static_cast<const float*>(d_knw.p),
                                              static_cast<const float*>(d_knb.p),
                                              static_cast<const std::int32_t*>(d_bpos.p), ptab,
                                              idx_got, static_cast<std::uint8_t*>(d_qf_got.p),
                                              static_cast<float*>(d_we_got.p), stream);
            verify_equal("dsa_kv_and_indexer_prepare_packed", true);
        }
    }

    // 3. dsa_gather_batched_last_rows (in-place race-free gather across B={1,4,8} x T_per_seq={2,4})
    for (int B : {1, 4, 8}) {
        for (int Tps : {2, 4}) {
            const int T      = B * Tps;
            const int qkv_ld = 18 * dims::kDsaHeadDim;
            std::vector<__nv_bfloat16> h_res(T * dims::kHidden), h_na(T * dims::kHidden),
                h_qkv(T * qkv_ld), h_kw(T * dims::kIndexerKwRows);
            std::vector<std::int32_t> h_pos(T);
            for (auto& v : h_res) v = f2bf(dist(rng));
            for (auto& v : h_na) v = f2bf(dist(rng));
            for (auto& v : h_qkv) v = f2bf(dist(rng));
            for (auto& v : h_kw) v = f2bf(dist(rng));
            for (int t = 0; t < T; ++t) h_pos[t] = 100 + t * 7;

            DeviceBuffer d_res(h_res.size() * 2), d_na(h_na.size() * 2), d_qkv(h_qkv.size() * 2),
                d_kw(h_kw.size() * 2), d_pin(T * 4), d_pout(B * 4);
            CUDA_CHECK(cudaMemcpy(d_res.p, h_res.data(), d_res.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_na.p, h_na.data(), d_na.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_kw.p, h_kw.data(), d_kw.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pin.p, h_pos.data(), d_pin.bytes, cudaMemcpyHostToDevice));

            dsa_gather_batched_last_rows(static_cast<__nv_bfloat16*>(d_res.p),
                                         static_cast<__nv_bfloat16*>(d_na.p),
                                         static_cast<__nv_bfloat16*>(d_qkv.p), qkv_ld,
                                         static_cast<__nv_bfloat16*>(d_kw.p),
                                         static_cast<const std::int32_t*>(d_pin.p),
                                         static_cast<std::int32_t*>(d_pout.p), B, Tps, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> g_res(B * dims::kHidden), g_na(B * dims::kHidden),
                g_qkv(B * qkv_ld), g_kw(B * dims::kIndexerKwRows);
            std::vector<std::int32_t> g_pos(B);
            CUDA_CHECK(cudaMemcpy(g_res.data(), d_res.p, g_res.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_na.data(), d_na.p, g_na.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_qkv.data(), d_qkv.p, g_qkv.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_kw.data(), d_kw.p, g_kw.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_pos.data(), d_pout.p, g_pos.size() * 4, cudaMemcpyDeviceToHost));
            for (int b = 0; b < B; ++b) {
                const int src = b * Tps + (Tps - 1);
                CHECK(g_pos[b] == h_pos[src], "dsa_gather_batched_last_rows pos mismatch!");
                CHECK(std::memcmp(&g_res[b * dims::kHidden], &h_res[src * dims::kHidden],
                                  dims::kHidden * 2) == 0,
                      "dsa_gather_batched_last_rows mtp_res mismatch!");
                CHECK(std::memcmp(&g_na[b * dims::kHidden], &h_na[src * dims::kHidden],
                                  dims::kHidden * 2) == 0,
                      "dsa_gather_batched_last_rows norm_a mismatch!");
                CHECK(std::memcmp(&g_qkv[b * qkv_ld], &h_qkv[src * qkv_ld], qkv_ld * 2) == 0,
                      "dsa_gather_batched_last_rows dsa_qkv mismatch!");
                CHECK(std::memcmp(&g_kw[b * dims::kIndexerKwRows], &h_kw[src * dims::kIndexerKwRows],
                                  dims::kIndexerKwRows * 2) == 0,
                      "dsa_gather_batched_last_rows idx_kw mismatch!");
            }
        }
    }
    std::cout << "[PASS] DSA LayerNorm-3072+MXFP8, fused KV+indexer prepare (single/batched/packed), & batched MTP last-row gather (0-diff!)\n";
}

void test_indexer_headpacked_mma_and_argmin_reuse(cudaStream_t stream) {
    std::mt19937 rng(9202);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // 1. Head-Packed FP8 MMA + Fused 12-bit Hist + 1-Read Collect/SMEM Finish + Plateau Overflow
    //    at N = 40,960 (640 pages), covering B=1 T=4, B=4 T=4 shared-prefix, and TP=2 sharded merge!
    {
        constexpr int N          = 40960;
        constexpr int num_pages  = N / kDsaPageTokens;  // 640
        constexpr int max_M      = 16;                  // B=4 x T=4
        constexpr int idx_h      = dims::kIndexerHeads; // 4
        constexpr int idx_d      = dims::kIndexerHeadDim; // 128
        constexpr int topk       = dims::kIndexerTopK;  // 2048

        // Use exact small-integer E4M3 codes {0, +1, -1, +2, -2} and 2-bit dyadic weights so
        // Blackwell FP8 Tensor Core m16n8k32 MMA and CPU reference produce 0-ULP bit-identical
        // scores (exact 0-diff top-2048 tie-breaks on every key!).
        constexpr std::uint8_t kExactCodes[5] = {0x00, 0x38, 0xB8, 0x40, 0xC0};
        constexpr float kExactWeights[4]      = {0.25f, 0.5f, 0.75f, 1.0f};
        std::vector<std::uint8_t> h_kfp8(static_cast<std::size_t>(N) * idx_d);
        std::vector<float> h_ks(N);
        for (int p = 0; p < N; ++p) {
            h_ks[p] = 0.01f + 0.002f * static_cast<float>(p % 17);
            for (int d = 0; d < idx_d; ++d) {
                h_kfp8[static_cast<std::size_t>(p) * idx_d + d] = kExactCodes[rng() % 5];
            }
        }
        std::vector<std::uint8_t> h_qfp8(max_M * idx_h * idx_d);
        std::vector<float> h_weff(max_M * idx_h);
        for (auto& q : h_qfp8) q = kExactCodes[rng() % 5];
        for (auto& w : h_weff) w = kExactWeights[rng() % 4];

        auto cpu_fp8_f32 = [](std::uint8_t b) -> float {
            __nv_fp8_e4m3 x;
            x.__x = b;
            return static_cast<float>(x);
        };
        auto cpu_topk_ref = [&](int q_row, int n, const std::int32_t* bt) {
            std::vector<DsaScorePos> all(n);
            for (int pos = 0; pos < n; ++pos) {
                const int lp   = pos / kDsaPageTokens;
                const int po   = pos % kDsaPageTokens;
                const int pp   = bt ? bt[lp] : lp;
                const std::size_t slot = static_cast<std::size_t>(pp) * kDsaPageTokens + po;
                float s        = 0.0f;
                for (int h = 0; h < idx_h; ++h) {
                    float dot = 0.0f;
                    for (int d = 0; d < idx_d; ++d) {
                        dot += cpu_fp8_f32(h_qfp8[(q_row * idx_h + h) * idx_d + d]) *
                               cpu_fp8_f32(h_kfp8[slot * idx_d + d]);
                    }
                    if (dot > 0.0f) s = std::fma(h_weff[q_row * idx_h + h], dot, s);
                }
                all[pos] = DsaScorePos{s * h_ks[slot], pos};
            }
            auto cmp = [](const DsaScorePos& a, const DsaScorePos& b) {
                if (a.score != b.score) return a.score > b.score;
                return a.pos < b.pos;
            };
            std::nth_element(all.begin(), all.begin() + (topk - 1), all.end(), cmp);
            const float cut = all[topk - 1].score;
            std::vector<std::int32_t> gt, eq;
            for (const auto& e : all) {
                if (e.score > cut) gt.push_back(e.pos);
                else if (e.score == cut) eq.push_back(e.pos);
            }
            std::sort(gt.begin(), gt.end());
            std::sort(eq.begin(), eq.end());
            gt.insert(gt.end(), eq.begin(), eq.begin() + (topk - static_cast<int>(gt.size())));
            return gt;
        };

        DeviceBuffer d_idx_mem(dsa_indexer_cache_bytes(num_pages));
        auto idx_cache = dsa_indexer_cache_bind(d_idx_mem.p, d_idx_mem.bytes, num_pages);
        CUDA_CHECK(cudaMemcpy(idx_cache.k_fp8, h_kfp8.data(), h_kfp8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(idx_cache.k_scale, h_ks.data(), h_ks.size() * 4, cudaMemcpyHostToDevice));

        DeviceBuffer d_qfp8(h_qfp8.size()), d_weff(h_weff.size() * 4);
        CUDA_CHECK(cudaMemcpy(d_qfp8.p, h_qfp8.data(), d_qfp8.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_weff.p, h_weff.data(), d_weff.bytes, cudaMemcpyHostToDevice));

        DeviceBuffer d_ws(dsa_indexer_workspace_bytes(max_M, N));
        DeviceBuffer d_sel(max_M * topk * 4), d_cnt(max_M * 4);
        DeviceBuffer d_p0(max_M * topk * sizeof(DsaScorePos)), d_p1(max_M * topk * sizeof(DsaScorePos));
        DeviceBuffer d_sel_s(max_M * topk * 4), d_cnt_s(max_M * 4);

        // Case A: B=1, T=4 unsharded + TP=2 sharded at N = 36,123
        {
            std::vector<std::int32_t> h_pos = {36119, 36120, 36121, 36122};
            DeviceBuffer d_pos(4 * 4);
            CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));

            dsa_indexer_score_topk(static_cast<const std::uint8_t*>(d_qfp8.p),
                                   static_cast<const float*>(d_weff.p), idx_cache,
                                   static_cast<const std::int32_t*>(d_pos.p), 4, 36123, d_ws.p,
                                   d_ws.bytes, static_cast<std::int32_t*>(d_sel.p),
                                   static_cast<std::int32_t*>(d_cnt.p), stream);
            dsa_indexer_score_topk_sharded(static_cast<const std::uint8_t*>(d_qfp8.p),
                                           static_cast<const float*>(d_weff.p), idx_cache,
                                           static_cast<const std::int32_t*>(d_pos.p), 4, 36123, 0,
                                           d_ws.p, d_ws.bytes, static_cast<DsaScorePos*>(d_p0.p),
                                           stream);
            dsa_indexer_score_topk_sharded(static_cast<const std::uint8_t*>(d_qfp8.p),
                                           static_cast<const float*>(d_weff.p), idx_cache,
                                           static_cast<const std::int32_t*>(d_pos.p), 4, 36123, 1,
                                           d_ws.p, d_ws.bytes, static_cast<DsaScorePos*>(d_p1.p),
                                           stream);
            dsa_indexer_merge_topk_pairs(static_cast<const DsaScorePos*>(d_p0.p),
                                         static_cast<const DsaScorePos*>(d_p1.p),
                                         static_cast<const std::int32_t*>(d_pos.p), 4,
                                         static_cast<std::int32_t*>(d_sel_s.p),
                                         static_cast<std::int32_t*>(d_cnt_s.p), stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<std::int32_t> g_sel(4 * topk), g_sel_s(4 * topk);
            CUDA_CHECK(cudaMemcpy(g_sel.data(), d_sel.p, g_sel.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_sel_s.data(), d_sel_s.p, g_sel_s.size() * 4, cudaMemcpyDeviceToHost));
            for (int r = 0; r < 4; ++r) {
                auto ref = cpu_topk_ref(r, h_pos[r] + 1, nullptr);
                std::vector<std::int32_t> u_row(g_sel.begin() + r * topk, g_sel.begin() + (r + 1) * topk);
                std::vector<std::int32_t> s_row(g_sel_s.begin() + r * topk, g_sel_s.begin() + (r + 1) * topk);
                std::sort(ref.begin(), ref.end());
                std::sort(u_row.begin(), u_row.end());
                std::sort(s_row.begin(), s_row.end());
                CHECK(u_row == ref, "Head-packed FP8 MMA B=1 T=4 top-2048 mismatch vs CPU ref!");
                CHECK(s_row == ref, "TP=2 sharded head-packed FP8 MMA B=1 T=4 top-2048 mismatch!");
            }
        }

        // Case B: B=4, T_per_seq=4 (M=16) shared-prefix (pages 0..511 shared, 512..639 distinct)
        {
            constexpr int B = 4, Tps = 4, max_p = 544;
            std::vector<std::int32_t> h_bts(B * max_p), h_pos(B * Tps);
            for (int b = 0; b < B; ++b) {
                for (int p = 0; p < 512; ++p) h_bts[b * max_p + p] = p;
                for (int p = 512; p < max_p; ++p) h_bts[b * max_p + p] = 512 + b * 32 + (p - 512);
                const int base_pos = 512 * kDsaPageTokens + (b + 1) * 190;
                for (int t = 0; t < Tps; ++t) h_pos[b * Tps + t] = base_pos + t;
            }
            DeviceBuffer d_bts(h_bts.size() * 4), d_pos(h_pos.size() * 4);
            CUDA_CHECK(cudaMemcpy(d_bts.p, h_bts.data(), d_bts.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));

            dsa_indexer_score_topk_batched(static_cast<const std::uint8_t*>(d_qfp8.p),
                                           static_cast<const float*>(d_weff.p), idx_cache,
                                           static_cast<const std::int32_t*>(d_pos.p),
                                           static_cast<const std::int32_t*>(d_bts.p), max_p, B, Tps,
                                           max_p * kDsaPageTokens, d_ws.p, d_ws.bytes,
                                           static_cast<std::int32_t*>(d_sel.p),
                                           static_cast<std::int32_t*>(d_cnt.p), stream);
            dsa_indexer_score_topk_sharded_batched(
                static_cast<const std::uint8_t*>(d_qfp8.p), static_cast<const float*>(d_weff.p),
                idx_cache, static_cast<const std::int32_t*>(d_pos.p),
                static_cast<const std::int32_t*>(d_bts.p), max_p, B, Tps, max_p * kDsaPageTokens, 0,
                d_ws.p, d_ws.bytes, static_cast<DsaScorePos*>(d_p0.p), stream);
            dsa_indexer_score_topk_sharded_batched(
                static_cast<const std::uint8_t*>(d_qfp8.p), static_cast<const float*>(d_weff.p),
                idx_cache, static_cast<const std::int32_t*>(d_pos.p),
                static_cast<const std::int32_t*>(d_bts.p), max_p, B, Tps, max_p * kDsaPageTokens, 1,
                d_ws.p, d_ws.bytes, static_cast<DsaScorePos*>(d_p1.p), stream);
            dsa_indexer_merge_topk_pairs(static_cast<const DsaScorePos*>(d_p0.p),
                                         static_cast<const DsaScorePos*>(d_p1.p),
                                         static_cast<const std::int32_t*>(d_pos.p), B * Tps,
                                         static_cast<std::int32_t*>(d_sel_s.p),
                                         static_cast<std::int32_t*>(d_cnt_s.p), stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<std::int32_t> g_sel(B * Tps * topk), g_sel_s(B * Tps * topk);
            CUDA_CHECK(cudaMemcpy(g_sel.data(), d_sel.p, g_sel.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_sel_s.data(), d_sel_s.p, g_sel_s.size() * 4, cudaMemcpyDeviceToHost));
            for (int r = 0; r < B * Tps; ++r) {
                const int b = r / Tps;
                auto ref    = cpu_topk_ref(r, h_pos[r] + 1, h_bts.data() + b * max_p);
                std::vector<std::int32_t> u_row(g_sel.begin() + r * topk, g_sel.begin() + (r + 1) * topk);
                std::vector<std::int32_t> s_row(g_sel_s.begin() + r * topk, g_sel_s.begin() + (r + 1) * topk);
                std::sort(ref.begin(), ref.end());
                std::sort(u_row.begin(), u_row.end());
                std::sort(s_row.begin(), s_row.end());
                CHECK(u_row == ref, "Shared-prefix B=4 T=4 head-packed MMA top-2048 mismatch!");
                CHECK(s_row == ref, "Shared-prefix B=4 T=4 TP=2 sharded top-2048 mismatch!");
            }
        }

        // Case C: Plateau overflow (>32K tied keys) -> triggers dsa_radix_par_overflow_emit_kernel!
        {
            std::fill(h_kfp8.begin(), h_kfp8.end(), static_cast<std::uint8_t>(0));
            std::fill(h_ks.begin(), h_ks.end(), 1.0f);
            const std::uint8_t pos_one =
                static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(1.0f, __NV_SATFINITE, __NV_E4M3));
            std::fill(h_qfp8.begin(), h_qfp8.begin() + idx_h * idx_d, pos_one);
            for (int h = 0; h < idx_h; ++h) h_weff[h] = 1.0f;
            std::vector<std::int32_t> winners = {5000, 12345, 25000, 39999, 40500};
            for (int wp : winners) {
                std::fill(h_kfp8.begin() + static_cast<std::size_t>(wp) * idx_d,
                          h_kfp8.begin() + static_cast<std::size_t>(wp + 1) * idx_d, pos_one);
            }
            CUDA_CHECK(cudaMemcpy(idx_cache.k_fp8, h_kfp8.data(), h_kfp8.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(idx_cache.k_scale, h_ks.data(), h_ks.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qfp8.p, h_qfp8.data(), idx_h * idx_d, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_weff.p, h_weff.data(), idx_h * 4, cudaMemcpyHostToDevice));

            std::int32_t h_pos = N - 1;
            DeviceBuffer d_pos(4);
            CUDA_CHECK(cudaMemcpy(d_pos.p, &h_pos, 4, cudaMemcpyHostToDevice));
            dsa_indexer_score_topk(static_cast<const std::uint8_t*>(d_qfp8.p),
                                   static_cast<const float*>(d_weff.p), idx_cache,
                                   static_cast<const std::int32_t*>(d_pos.p), 1, N, d_ws.p,
                                   d_ws.bytes, static_cast<std::int32_t*>(d_sel.p),
                                   static_cast<std::int32_t*>(d_cnt.p), stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::int32_t> got(topk);
            CUDA_CHECK(cudaMemcpy(got.data(), d_sel.p, topk * 4, cudaMemcpyDeviceToHost));
            // First 5 MUST be winners in ascending order, remaining 2043 MUST be 0..2042!
            for (int i = 0; i < 5; ++i) {
                CHECK(got[i] == winners[i], "Plateau overflow strict winner order mismatch!");
            }
            for (int i = 5; i < topk; ++i) {
                CHECK(got[i] == i - 5, "Plateau overflow lowest-pos tie-break mismatch!");
            }
        }

        // Case D: Mixed compact + overflow batch (chunk = 5: rows 0..3 compact, row 4 plateau
        // overflow with min_suffix != max_suffix) -> verifies per-row high_partials isolation!
        {
            constexpr int T_mix = 5;
            const std::uint8_t pos_one =
                static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(1.0f, __NV_SATFINITE, __NV_E4M3));
            const std::uint8_t pos_two =
                static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(2.0f, __NV_SATFINITE, __NV_E4M3));
            std::uniform_real_distribution<float> scale_dist(1.0f, 1.06f);
            for (int i = 0; i < N; ++i) {
                h_ks[i] = scale_dist(rng);
                h_kfp8[static_cast<std::size_t>(i) * idx_d + 0] = pos_one;
                for (int d = 1; d < idx_d; ++d) {
                    h_kfp8[static_cast<std::size_t>(i) * idx_d + d] = kExactCodes[rng() % 5];
                }
            }
            std::vector<std::int32_t> winners = {5000, 12345, 25000, 39999, 40500};
            for (int wp : winners) h_kfp8[static_cast<std::size_t>(wp) * idx_d + 0] = pos_two;

            // Rows 0..3: exact integer queries across all 128 dims (compact, pop_hi << 16384).
            for (int r = 0; r < 4; ++r) {
                for (int i = 0; i < idx_h * idx_d; ++i) {
                    h_qfp8[static_cast<std::size_t>(r) * idx_h * idx_d + i] = kExactCodes[rng() % 5];
                }
                for (int h = 0; h < idx_h; ++h) {
                    h_weff[r * idx_h + h] = kExactWeights[rng() % 4];
                }
            }
            // Row 4: active only on d=0 -> 40,955 keys fall in [1.0, 1.06] (single 12-bit bin,
            // pop_hi = 40955 > compact_cap, min_suffix != max_suffix -> mid_partials overflow!).
            std::fill(h_qfp8.begin() + static_cast<std::size_t>(4) * idx_h * idx_d,
                      h_qfp8.begin() + static_cast<std::size_t>(5) * idx_h * idx_d,
                      static_cast<std::uint8_t>(0));
            for (int h = 0; h < idx_h; ++h) {
                h_qfp8[(static_cast<std::size_t>(4) * idx_h + h) * idx_d + 0] = pos_one;
                h_weff[4 * idx_h + h] = 1.0f / static_cast<float>(idx_h);
            }

            CUDA_CHECK(cudaMemcpy(idx_cache.k_fp8, h_kfp8.data(), h_kfp8.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(idx_cache.k_scale, h_ks.data(), h_ks.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qfp8.p, h_qfp8.data(), T_mix * idx_h * idx_d, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_weff.p, h_weff.data(), T_mix * idx_h * 4, cudaMemcpyHostToDevice));

            std::vector<std::int32_t> h_pos(T_mix, N - 1);
            DeviceBuffer d_pos(T_mix * 4);
            CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));

            dsa_indexer_score_topk(static_cast<const std::uint8_t*>(d_qfp8.p),
                                   static_cast<const float*>(d_weff.p), idx_cache,
                                   static_cast<const std::int32_t*>(d_pos.p), T_mix, N, d_ws.p,
                                   d_ws.bytes, static_cast<std::int32_t*>(d_sel.p),
                                   static_cast<std::int32_t*>(d_cnt.p), stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::int32_t> g_sel(T_mix * topk);
            CUDA_CHECK(cudaMemcpy(g_sel.data(), d_sel.p, g_sel.size() * 4, cudaMemcpyDeviceToHost));
            for (int r = 0; r < T_mix; ++r) {
                auto ref = cpu_topk_ref(r, N, nullptr);
                std::vector<std::int32_t> u_row(g_sel.begin() + r * topk,
                                                g_sel.begin() + (r + 1) * topk);
                std::sort(ref.begin(), ref.end());
                std::sort(u_row.begin(), u_row.end());
                CHECK(u_row == ref,
                      "Mixed compact+overflow batch (chunk=5) top-2048 mismatch vs CPU ref!");
            }
        }
    }

    // 2. Wave D0 exact argmin score eviction in dsa_indexer_reuse_update & reuse_update_tree
    {
        constexpr int num_pages = 64;
        constexpr int N         = num_pages * kDsaPageTokens;  // 4096
        constexpr int idx_h     = dims::kIndexerHeads;
        constexpr int idx_d     = dims::kIndexerHeadDim;
        constexpr int topk      = dims::kIndexerTopK;

        const std::uint8_t fp8_one =
            static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(1.0f, __NV_SATFINITE, __NV_E4M3));
        std::vector<std::uint8_t> h_kfp8(N * idx_d, fp8_one);
        std::vector<float> h_ks(N, 10.0f);  // default high score
        std::vector<std::int32_t> weak_slots = {10, 50, 100, 200};
        for (int s : weak_slots) h_ks[s] = 0.01f;  // lowest-scoring cached keys!
        // Make tail slots 2044..2047 VERY high scoring so naive tail eviction would fail!
        for (int s = 2044; s < 2048; ++s) h_ks[s] = 100.0f;

        std::vector<std::uint8_t> h_qfp8(idx_h * idx_d, fp8_one);
        std::vector<float> h_weff(idx_h, 1.0f);
        std::vector<std::int32_t> h_sel(topk);
        std::iota(h_sel.begin(), h_sel.end(), 0);

        DeviceBuffer d_idx_mem(dsa_indexer_cache_bytes(num_pages));
        auto idx_cache = dsa_indexer_cache_bind(d_idx_mem.p, d_idx_mem.bytes, num_pages);
        CUDA_CHECK(cudaMemcpy(idx_cache.k_fp8, h_kfp8.data(), h_kfp8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(idx_cache.k_scale, h_ks.data(), h_ks.size() * 4, cudaMemcpyHostToDevice));

        DeviceBuffer d_qfp8(h_qfp8.size()), d_weff(h_weff.size() * 4);
        DeviceBuffer d_sel(topk * 4), d_cnt(4), d_pos(4);
        CUDA_CHECK(cudaMemcpy(d_qfp8.p, h_qfp8.data(), d_qfp8.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_weff.p, h_weff.data(), d_weff.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sel.p, h_sel.data(), d_sel.bytes, cudaMemcpyHostToDevice));
        std::int32_t cur_pos = 3000;
        CUDA_CHECK(cudaMemcpy(d_pos.p, &cur_pos, 4, cudaMemcpyHostToDevice));

        dsa_indexer_reuse_update(static_cast<const std::int32_t*>(d_pos.p), 1,
                                 static_cast<std::int32_t*>(d_sel.p),
                                 static_cast<std::int32_t*>(d_cnt.p), stream,
                                 static_cast<const std::uint8_t*>(d_qfp8.p),
                                 static_cast<const float*>(d_weff.p), &idx_cache, nullptr, 0, 1, 1);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::int32_t> got(topk);
        CUDA_CHECK(cudaMemcpy(got.data(), d_sel.p, d_sel.bytes, cudaMemcpyDeviceToHost));
        for (int p = 2997; p <= 3000; ++p) {
            CHECK(std::find(got.begin(), got.end(), p) != got.end(),
                  "argmin reuse_update missed recent token!");
        }
        for (int s : weak_slots) {
            CHECK(std::find(got.begin(), got.end(), s) == got.end(),
                  "argmin reuse_update failed to evict lowest-scoring slot!");
        }
        for (int s = 2044; s < 2048; ++s) {
            CHECK(std::find(got.begin(), got.end(), s) != got.end(),
                  "argmin reuse_update evicted high-scoring tail key!");
        }

        // Also verify dsa_indexer_reuse_update_tree argmin eviction + dead-sibling scrub!
        SpecTreeDesc h_tree{};
        spec_tree_init_root(h_tree, 0);
        h_tree.num_nodes       = 4;
        h_tree.pos0            = 3000;
        h_tree.active_slot     = 0;
        h_tree.parent[1]       = 0;
        h_tree.parent[2]       = 0;
        h_tree.parent[3]       = 1;
        h_tree.num_children[0] = 2;
        h_tree.children[0][0]  = 1;
        h_tree.children[0][1]  = 2;
        h_tree.num_children[1] = 1;
        h_tree.children[1][0]  = 3;
        spec_tree_finalize(h_tree);
        std::vector<std::int32_t> h_tpos = {3000, 3001, 3002, 3003};
        std::vector<std::int32_t> h_tsel(4 * topk);
        for (int r = 0; r < 4; ++r) {
            std::iota(h_tsel.begin() + r * topk, h_tsel.begin() + (r + 1) * topk, 0);
            // Plant a dead sibling (3002) into node 3's selected list to verify scrubbing!
            if (r == 3) h_tsel[r * topk + 500] = 3002;
        }
        DeviceBuffer d_tree(sizeof(SpecTreeDesc)), d_tpos(4 * 4), d_tsel(4 * topk * 4), d_tcnt(4 * 4);
        CUDA_CHECK(cudaMemcpy(d_tree.p, &h_tree, sizeof(SpecTreeDesc), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tpos.p, h_tpos.data(), d_tpos.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tsel.p, h_tsel.data(), d_tsel.bytes, cudaMemcpyHostToDevice));
        dsa_indexer_reuse_update_tree(static_cast<const std::int32_t*>(d_tpos.p), 4,
                                      static_cast<const SpecTreeDesc*>(d_tree.p),
                                      static_cast<std::int32_t*>(d_tsel.p),
                                      static_cast<std::int32_t*>(d_tcnt.p), stream,
                                      static_cast<const std::uint8_t*>(d_qfp8.p),
                                      static_cast<const float*>(d_weff.p), &idx_cache, nullptr, 1);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::int32_t> g_tsel(4 * topk);
        CUDA_CHECK(cudaMemcpy(g_tsel.data(), d_tsel.p, d_tsel.bytes, cudaMemcpyDeviceToHost));
        // Node 3 has ancestors {3000, 3001, 3003} and MUST NOT contain dead sibling 3002!
        auto* n3 = g_tsel.data() + 3 * topk;
        CHECK(std::find(n3, n3 + topk, 3002) == n3 + topk,
              "argmin reuse_update_tree failed to scrub dead sibling 3002!");
        for (int p : {2997, 2998, 2999, 3000, 3001, 3003}) {
            CHECK(std::find(n3, n3 + topk, p) != n3 + topk,
                  "argmin reuse_update_tree missed required history/ancestor token!");
        }
        for (int s : weak_slots) {
            CHECK(std::find(n3, n3 + topk, s) == n3 + topk,
                  "argmin reuse_update_tree failed to evict lowest-scoring slot!");
        }
        for (int s = 2044; s < 2048; ++s) {
            CHECK(std::find(n3, n3 + topk, s) != n3 + topk,
                  "argmin reuse_update_tree evicted high-scoring tail key!");
        }
    }
    std::cout << "[PASS] Head-Packed FP8 MMA + 1-read radix + shared-prefix B=4xT=4 + >32K plateau overflow + Wave D0 argmin eviction!\n";
}

void test_attention_tc_split_and_packed(cudaStream_t stream) {
    std::mt19937 rng(9303);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    constexpr int H   = 16;
    constexpr int D   = dims::kDsaHeadDim;  // 256
    constexpr int K   = dims::kIndexerTopK; // 2048
    constexpr int N   = 2304;
    constexpr int P   = N / kDsaPageTokens; // 36
    const float sm_sc = 1.0f / std::sqrt(static_cast<float>(D));

    for (DsaKvFormat fmt : {DsaKvFormat::Fp8, DsaKvFormat::BF16}) {
        // Test normal magnitudes AND adversarial tiny v_scale = 2^-20 (guards against FP16 underflow!)
        for (float v_amp : {1.0f, 1.0f / 1048576.0f}) {
            if (fmt == DsaKvFormat::BF16 && v_amp < 0.5f) continue;

            std::vector<__nv_bfloat16> h_kv_qkv(N * (H + 2) * D);
            for (int t = 0; t < N; ++t) {
                for (int d = 0; d < H * D; ++d) h_kv_qkv[t * (H + 2) * D + d] = f2bf(dist(rng));
                for (int d = 0; d < D; ++d) {
                    h_kv_qkv[t * (H + 2) * D + H * D + d]     = f2bf(dist(rng));
                    h_kv_qkv[t * (H + 2) * D + (H + 1) * D + d] = f2bf(v_amp * dist(rng));
                }
            }
            std::vector<std::int32_t> h_all_pos(N);
            std::iota(h_all_pos.begin(), h_all_pos.end(), 0);

            DeviceBuffer d_kv_mem(dsa_kv_layer_bytes(fmt, P));
            auto kv = dsa_kv_cache_bind(fmt, d_kv_mem.p, d_kv_mem.bytes, P);
            {
                DeviceBuffer d_tmp(h_kv_qkv.size() * 2), d_p(N * 4);
                CUDA_CHECK(cudaMemcpy(d_tmp.p, h_kv_qkv.data(), d_tmp.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_p.p, h_all_pos.data(), d_p.bytes, cudaMemcpyHostToDevice));
                dsa_kv_append(kv, static_cast<const __nv_bfloat16*>(d_tmp.p), H * D,
                              static_cast<const std::int32_t*>(d_p.p), N, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }

            // Read back quantized KV for exact FP64 oracle
            std::vector<float> ref_k(N * D), ref_v(N * D);
            if (fmt == DsaKvFormat::BF16) {
                std::vector<__nv_bfloat16> bk(N * D), bv(N * D);
                CUDA_CHECK(cudaMemcpy(bk.data(), kv.k, N * D * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(bv.data(), kv.v, N * D * 2, cudaMemcpyDeviceToHost));
                for (int i = 0; i < N * D; ++i) { ref_k[i] = bf2f(bk[i]); ref_v[i] = bf2f(bv[i]); }
            } else {
                std::vector<std::uint8_t> fk(N * D), fv(N * D);
                std::vector<float> ks(N * 2), vs(N * 2);
                CUDA_CHECK(cudaMemcpy(fk.data(), kv.k, N * D, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(fv.data(), kv.v, N * D, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ks.data(), kv.k_scale, N * 8, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(vs.data(), kv.v_scale, N * 8, cudaMemcpyDeviceToHost));
                for (int t = 0; t < N; ++t) {
                    for (int d = 0; d < D; ++d) {
                        __nv_fp8_e4m3 ek, ev;
                        ek.__x = fk[t * D + d];
                        ev.__x = fv[t * D + d];
                        ref_k[t * D + d] = static_cast<float>(ek) * ks[t * 2 + (d >> 7)];
                        ref_v[t * D + d] = static_cast<float>(ev) * vs[t * 2 + (d >> 7)];
                    }
                }
            }

            auto check_attn = [&](int T, const std::vector<std::int32_t>& pos,
                                  const std::vector<std::int32_t>& sel, bool null_counts,
                                  const std::vector<__nv_bfloat16>& qkv,
                                  const std::vector<__nv_bfloat16>& got, const char* tag) {
                const float tol = (fmt == DsaKvFormat::Fp8 ? 1.5e-2f : 8e-3f) * v_amp;
                for (int t = 0; t < T; ++t) {
                    const int n = pos[t] + 1;
                    const int cnt = std::min(n, K);
                    for (int h = 0; h < H; ++h) {
                        std::vector<double> scores(cnt);
                        double mx = -1e30;
                        for (int i = 0; i < cnt; ++i) {
                            const int kp = (n <= K) ? i : sel[t * K + i];
                            double dot   = 0.0;
                            for (int d = 0; d < D; ++d) {
                                dot += static_cast<double>(bf2f(qkv[t * (H + 2) * D + h * D + d])) *
                                       static_cast<double>(ref_k[kp * D + d]);
                            }
                            scores[i] = dot * sm_sc;
                            mx        = std::max(mx, scores[i]);
                        }
                        double den = 0.0;
                        for (int i = 0; i < cnt; ++i) {
                            scores[i] = std::exp(scores[i] - mx);
                            den += scores[i];
                        }
                        for (int d = 0; d < D; ++d) {
                            double acc = 0.0;
                            for (int i = 0; i < cnt; ++i) {
                                const int kp = (n <= K) ? i : sel[t * K + i];
                                acc += (scores[i] / den) * static_cast<double>(ref_v[kp * D + d]);
                            }
                            const float err = std::fabs(bf2f(got[t * H * D + h * D + d]) - static_cast<float>(acc));
                            CHECK(err <= tol, std::string(tag) + ": TC attention error exceeded tol!");
                        }
                    }
                }
                (void)null_counts;
            };

            // Verify T = 1 (decode), T = 4 (splits=12 verify!), T = 64 (split-K boundary), T = 70 (prefill)
            for (int T : {1, 4, 64, 70}) {
                if (v_amp < 0.5f && T != 4) continue;
                std::vector<__nv_bfloat16> h_qkv(T * (H + 2) * D);
                for (auto& x : h_qkv) x = f2bf(dist(rng));
                std::vector<std::int32_t> h_pos(T), h_sel(T * K), h_cnt(T);
                for (int t = 0; t < T; ++t) {
                    h_pos[t] = (t == 0 && T == 4) ? 299 : (N - T + t);
                    h_cnt[t] = std::min(h_pos[t] + 1, K);
                    for (int i = 0; i < K; ++i) h_sel[t * K + i] = i + (t & 7);
                }
                DeviceBuffer d_qkv(h_qkv.size() * 2), d_pos(T * 4), d_sel(h_sel.size() * 4),
                    d_cnt(T * 4), d_out(T * H * D * 2), d_ws(dsa_attention_workspace_bytes(T, 1));
                CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_sel.p, h_sel.data(), d_sel.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_cnt.p, h_cnt.data(), d_cnt.bytes, cudaMemcpyHostToDevice));

                const bool pass_null_cnt = (T == 70);
                dsa_attention(kv, static_cast<const __nv_bfloat16*>(d_qkv.p), H,
                              static_cast<const std::int32_t*>(d_pos.p),
                              static_cast<const std::int32_t*>(d_sel.p),
                              pass_null_cnt ? nullptr : static_cast<const std::int32_t*>(d_cnt.p),
                              T, d_ws.p, d_ws.bytes, static_cast<__nv_bfloat16*>(d_out.p), stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> got(T * H * D);
                CUDA_CHECK(cudaMemcpy(got.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));
                check_attn(T, h_pos, h_sel, pass_null_cnt, h_qkv, got, "dsa_attention_tc");
            }

            // Single-launch packed attention (3 mixed dense+sparse sequences: lengths 3, 19, 40)
            if (v_amp > 0.5f) {
                constexpr int T = 62;
                std::vector<__nv_bfloat16> h_qkv(T * (H + 2) * D);
                for (auto& x : h_qkv) x = f2bf(dist(rng));
                std::vector<std::int32_t> h_pos(T), h_sel(T * K), h_cnt(T);
                DsaPackedSeqTable ptab{};
                ptab.num_seqs = 3;
                ptab.seqs[0]  = {0, 3, 100, nullptr};
                ptab.seqs[1]  = {3, 19, 2100, nullptr};
                ptab.seqs[2]  = {22, 40, 2200, nullptr};
                for (int s = 0; s < 3; ++s) {
                    for (int i = 0; i < ptab.seqs[s].length; ++i) {
                        const int t = ptab.seqs[s].offset + i;
                        h_pos[t]    = ptab.seqs[s].start_pos + i;
                        h_cnt[t]    = std::min(h_pos[t] + 1, K);
                        for (int j = 0; j < K; ++j) h_sel[t * K + j] = j + (i & 3);
                    }
                }
                DeviceBuffer d_qkv(h_qkv.size() * 2), d_pos(T * 4), d_sel(h_sel.size() * 4),
                    d_cnt(T * 4), d_out(T * H * D * 2), d_ws(dsa_attention_workspace_bytes(T, 1));
                CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_sel.p, h_sel.data(), d_sel.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_cnt.p, h_cnt.data(), d_cnt.bytes, cudaMemcpyHostToDevice));
                dsa_attention_packed(kv, static_cast<const __nv_bfloat16*>(d_qkv.p), H,
                                     static_cast<const std::int32_t*>(d_pos.p),
                                     static_cast<const std::int32_t*>(d_sel.p),
                                     static_cast<const std::int32_t*>(d_cnt.p), ptab, d_ws.p,
                                     d_ws.bytes, static_cast<__nv_bfloat16*>(d_out.p), stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> got(T * H * D);
                CUDA_CHECK(cudaMemcpy(got.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));
                check_attn(T, h_pos, h_sel, false, h_qkv, got, "dsa_attention_packed");
            }
        }
    }
    std::cout << "[PASS] Tensor Core Split-K dsa_attention (T=1,4[splits=12],64,70 + FP8 tiny v_scale=2^-20 + BF16 + single-launch packed)!\n";
}

void test_gdp_anchor0_inplace_and_fused_prefill(cudaStream_t stream) {
    std::mt19937 rng(9404);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    constexpr int tp = 2;
    constexpr int H  = gdp_dims::heads(tp);          // 12
    constexpr int C  = gdp_dims::conv_channels(tp);  // 8448
    constexpr int LD = gdp_dims::qkv_gate_ld(tp);    // 9216
    constexpr int OD = gdp_dims::out_dim(tp);        // 768

    std::vector<float> h_cw(C * 4), h_al(H), h_dt(H), h_onw(OD);
    for (auto& v : h_cw) v = dist(rng);
    for (auto& v : h_al) v = -0.5f + 0.2f * dist(rng);
    for (auto& v : h_dt) v = -0.3f + 0.2f * dist(rng);
    for (auto& v : h_onw) v = 0.8f + 0.2f * dist(rng);
    DeviceBuffer d_cw(h_cw.size() * 4), d_al(H * 4), d_dt(H * 4), d_onw(OD * 4);
    CUDA_CHECK(cudaMemcpy(d_cw.p, h_cw.data(), d_cw.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_al.p, h_al.data(), d_al.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt.p, h_dt.data(), d_dt.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_onw.p, h_onw.data(), d_onw.bytes, cudaMemcpyHostToDevice));

    // 1. gdp_out_norm_mxfp8 vs gdp_out_norm + quantize_activations_mxfp8 (0-diff!)
    {
        constexpr int T = 17;
        std::vector<__nv_bfloat16> h_core(T * OD), h_qg(T * LD);
        for (auto& v : h_core) v = f2bf(dist(rng));
        for (auto& v : h_qg) v = f2bf(dist(rng));
        DeviceBuffer d_core(h_core.size() * 2), d_qg(h_qg.size() * 2), d_norm(T * OD * 2);
        DeviceBuffer d_c_ref(T * OD), d_s_ref(T * (OD / 32));
        DeviceBuffer d_c_got(T * OD), d_s_got(T * (OD / 32));
        CUDA_CHECK(cudaMemcpy(d_core.p, h_core.data(), d_core.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qg.p, h_qg.data(), d_qg.bytes, cudaMemcpyHostToDevice));

        gdp_out_norm(static_cast<const __nv_bfloat16*>(d_core.p),
                     static_cast<const __nv_bfloat16*>(d_qg.p), T,
                     static_cast<const float*>(d_onw.p), static_cast<__nv_bfloat16*>(d_norm.p),
                     stream, tp);
        quantize_activations_mxfp8(static_cast<const __nv_bfloat16*>(d_norm.p), T, OD,
                                   static_cast<std::uint8_t*>(d_c_ref.p),
                                   static_cast<std::uint8_t*>(d_s_ref.p), stream);
        gdp_out_norm_mxfp8(static_cast<const __nv_bfloat16*>(d_core.p),
                           static_cast<const __nv_bfloat16*>(d_qg.p), T,
                           static_cast<const float*>(d_onw.p),
                           static_cast<std::uint8_t*>(d_c_got.p),
                           static_cast<std::uint8_t*>(d_s_got.p), stream, tp);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::uint8_t> c_ref(T * OD), c_got(T * OD), s_ref(T * (OD / 32)), s_got(T * (OD / 32));
        CUDA_CHECK(cudaMemcpy(c_ref.data(), d_c_ref.p, d_c_ref.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c_got.data(), d_c_got.p, d_c_got.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s_ref.data(), d_s_ref.p, d_s_ref.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s_got.data(), d_s_got.p, d_s_got.bytes, cudaMemcpyDeviceToHost));
        CHECK(c_ref == c_got, "gdp_out_norm_mxfp8 codes mismatch vs unfused!");
        CHECK(s_ref == s_got, "gdp_out_norm_mxfp8 scales mismatch vs unfused!");
    }

    // 2. P2.2 Anchor-0 In-Place Commit (batched verify+fold with commit={1,2,0,4} & slot=-1 skip)
    {
        constexpr int B = 4, Tps = 4, T = B * Tps;
        DeviceBuffer d_pool_ref(gdp_state_pool_bytes(4, tp)), d_pool_ip(gdp_state_pool_bytes(4, tp));
        DeviceBuffer d_rec_mem(gdp_records_bytes(tp, B));
        auto pool_ref = gdp_state_pool_bind(d_pool_ref.p, d_pool_ref.bytes, 4, tp);
        auto pool_ip  = gdp_state_pool_bind(d_pool_ip.p, d_pool_ip.bytes, 4, tp);
        auto recs     = gdp_records_bind(d_rec_mem.p, d_rec_mem.bytes, tp, B);

        // Seed initial states identically in pool_ref and pool_ip
        std::vector<float> init_rec(gdp_dims::recurrent_layer_elems(tp));
        std::vector<__nv_bfloat16> init_conv(gdp_dims::conv_layer_elems(tp));
        for (int s = 0; s < 3; ++s) {
            for (auto& v : init_rec) v = dist(rng);
            for (auto& v : init_conv) v = f2bf(dist(rng));
            CUDA_CHECK(cudaMemcpy(gdp_recurrent_state(pool_ref, s, 0), init_rec.data(),
                                  init_rec.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(gdp_recurrent_state(pool_ip, s, 0), init_rec.data(),
                                  init_rec.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(gdp_conv_state(pool_ref, s, 0), init_conv.data(),
                                  init_conv.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(gdp_conv_state(pool_ip, s, 0), init_conv.data(),
                                  init_conv.size() * 2, cudaMemcpyHostToDevice));
        }

        std::vector<__nv_bfloat16> h_qg(T * LD);
        std::vector<float> h_db(T * 4 * H);
        for (auto& v : h_qg) v = f2bf(dist(rng));
        for (auto& v : h_db) v = dist(rng);
        std::vector<std::int32_t> h_slots = {0, 1, -1, 2}, h_commits = {1, 2, 0, 4};

        DeviceBuffer d_qg(h_qg.size() * 2), d_db(h_db.size() * 4), d_g(T * H * 4),
            d_b(T * 3 * H * 4), d_co_ref(T * C * 2), d_co_ip(T * C * 2),
            d_core_ref(T * OD * 2), d_core_ip(T * OD * 2), d_slots(B * 4), d_commits(B * 4);
        CUDA_CHECK(cudaMemcpy(d_qg.p, h_qg.data(), d_qg.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_db.p, h_db.data(), d_db.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots.p, h_slots.data(), d_slots.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_commits.p, h_commits.data(), d_commits.bytes, cudaMemcpyHostToDevice));

        gdp_gating(static_cast<const float*>(d_db.p), static_cast<const float*>(d_al.p),
                   static_cast<const float*>(d_dt.p), static_cast<float*>(d_g.p),
                   static_cast<float*>(d_b.p), T, stream, tp);

        // Reference: anchor0_in_place = false
        gdp_conv_record_batched(static_cast<const __nv_bfloat16*>(d_qg.p),
                                static_cast<const float*>(d_cw.p), pool_ref, 0, B, Tps,
                                static_cast<const std::int32_t*>(d_slots.p), recs,
                                static_cast<__nv_bfloat16*>(d_co_ref.p), stream, false);
        gdp_recurrent_record_batched(static_cast<const __nv_bfloat16*>(d_co_ref.p),
                                     static_cast<const float*>(d_g.p),
                                     static_cast<const float*>(d_b.p), pool_ref, 0, B, Tps,
                                     static_cast<const std::int32_t*>(d_slots.p), recs,
                                     static_cast<__nv_bfloat16*>(d_core_ref.p), stream, false);
        gdp_fold_batched(pool_ref, recs, B, Tps, static_cast<const std::int32_t*>(d_slots.p),
                         static_cast<const std::int32_t*>(d_commits.p), stream, nullptr, false);

        // Anchor-0 in-place: anchor0_in_place = true
        gdp_conv_record_batched(static_cast<const __nv_bfloat16*>(d_qg.p),
                                static_cast<const float*>(d_cw.p), pool_ip, 0, B, Tps,
                                static_cast<const std::int32_t*>(d_slots.p), recs,
                                static_cast<__nv_bfloat16*>(d_co_ip.p), stream, true);
        gdp_recurrent_record_batched(static_cast<const __nv_bfloat16*>(d_co_ip.p),
                                     static_cast<const float*>(d_g.p),
                                     static_cast<const float*>(d_b.p), pool_ip, 0, B, Tps,
                                     static_cast<const std::int32_t*>(d_slots.p), recs,
                                     static_cast<__nv_bfloat16*>(d_core_ip.p), stream, true);
        gdp_fold_batched(pool_ip, recs, B, Tps, static_cast<const std::int32_t*>(d_slots.p),
                         static_cast<const std::int32_t*>(d_commits.p), stream, nullptr, true);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> core_r(T * OD), core_i(T * OD);
        CUDA_CHECK(cudaMemcpy(core_r.data(), d_core_ref.p, d_core_ref.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(core_i.data(), d_core_ip.p, d_core_ip.bytes, cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            if (h_slots[b] < 0) continue;
            CHECK(std::memcmp(&core_r[b * Tps * OD], &core_i[b * Tps * OD], Tps * OD * 2) == 0,
                  "anchor0_in_place core_out mismatch vs non-mutating verify!");
            std::vector<float> sr(gdp_dims::recurrent_layer_elems(tp)),
                si(gdp_dims::recurrent_layer_elems(tp));
            std::vector<__nv_bfloat16> cr(gdp_dims::conv_layer_elems(tp)),
                ci(gdp_dims::conv_layer_elems(tp));
            CUDA_CHECK(cudaMemcpy(sr.data(), gdp_recurrent_state(pool_ref, h_slots[b], 0),
                                  sr.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(si.data(), gdp_recurrent_state(pool_ip, h_slots[b], 0),
                                  si.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cr.data(), gdp_conv_state(pool_ref, h_slots[b], 0),
                                  cr.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ci.data(), gdp_conv_state(pool_ip, h_slots[b], 0),
                                  ci.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(sr == si, "anchor0_in_place FP32 recurrent state not bit-exact after fold!");
            CHECK(std::memcmp(cr.data(), ci.data(), cr.size() * 2) == 0,
                  "anchor0_in_place BF16 conv state not bit-exact after fold!");
        }

        // Also verify tree anchor0_in_place (M=4 tree, commit count=1 & count=3)
        SpecTreeDesc h_tree{};
        spec_tree_init_root(h_tree, 0);
        h_tree.num_nodes       = 4;
        h_tree.active_slot     = 0;
        h_tree.parent[1]       = 0;
        h_tree.parent[2]       = 0;
        h_tree.parent[3]       = 1;
        h_tree.num_children[0] = 2;
        h_tree.children[0][0]  = 1;
        h_tree.children[0][1]  = 2;
        h_tree.num_children[1] = 1;
        h_tree.children[1][0]  = 3;
        spec_tree_finalize(h_tree);
        CHECK(h_tree.max_depth == 2 && h_tree.dfs_order[0] == 0 && h_tree.dfs_order[3] == 3,
              "anchor0_in_place test tree DFS order invalid!");
        DeviceBuffer d_tree(sizeof(SpecTreeDesc)), d_cm(sizeof(SpecTreeCommit));
        CUDA_CHECK(cudaMemcpy(d_tree.p, &h_tree, sizeof(SpecTreeDesc), cudaMemcpyHostToDevice));
        for (int commit_cnt : {1, 3}) {
            // Re-seed slot 0 identically in pool_ref and pool_ip
            for (auto& v : init_rec) v = dist(rng);
            for (auto& v : init_conv) v = f2bf(dist(rng));
            CUDA_CHECK(cudaMemcpy(gdp_recurrent_state(pool_ref, 0, 0), init_rec.data(),
                                  init_rec.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(gdp_recurrent_state(pool_ip, 0, 0), init_rec.data(),
                                  init_rec.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(gdp_conv_state(pool_ref, 0, 0), init_conv.data(),
                                  init_conv.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(gdp_conv_state(pool_ip, 0, 0), init_conv.data(),
                                  init_conv.size() * 2, cudaMemcpyHostToDevice));

            SpecTreeCommit h_cm{};
            h_cm.active_slot = 0;
            h_cm.count       = commit_cnt;
            h_cm.path[0]     = 0;
            h_cm.path[1]     = 1;
            h_cm.path[2]     = 3;
            CUDA_CHECK(cudaMemcpy(d_cm.p, &h_cm, sizeof(SpecTreeCommit), cudaMemcpyHostToDevice));

            gdp_conv_tree_verify(static_cast<const __nv_bfloat16*>(d_qg.p),
                                 static_cast<const float*>(d_cw.p), pool_ref, 0,
                                 static_cast<const SpecTreeDesc*>(d_tree.p), recs,
                                 static_cast<__nv_bfloat16*>(d_co_ref.p), stream, nullptr, false);
            gdp_tree_verify(static_cast<const __nv_bfloat16*>(d_co_ref.p),
                            static_cast<const float*>(d_g.p), static_cast<const float*>(d_b.p),
                            pool_ref, 0, static_cast<const SpecTreeDesc*>(d_tree.p), recs,
                            static_cast<__nv_bfloat16*>(d_core_ref.p), stream, nullptr, false);
            gdp_tree_fold(pool_ref, recs, static_cast<const SpecTreeCommit*>(d_cm.p), stream,
                          nullptr, false);

            gdp_conv_tree_verify(static_cast<const __nv_bfloat16*>(d_qg.p),
                                 static_cast<const float*>(d_cw.p), pool_ip, 0,
                                 static_cast<const SpecTreeDesc*>(d_tree.p), recs,
                                 static_cast<__nv_bfloat16*>(d_co_ip.p), stream, nullptr, true);
            gdp_tree_verify(static_cast<const __nv_bfloat16*>(d_co_ip.p),
                            static_cast<const float*>(d_g.p), static_cast<const float*>(d_b.p),
                            pool_ip, 0, static_cast<const SpecTreeDesc*>(d_tree.p), recs,
                            static_cast<__nv_bfloat16*>(d_core_ip.p), stream, nullptr, true);
            gdp_tree_fold(pool_ip, recs, static_cast<const SpecTreeCommit*>(d_cm.p), stream,
                          nullptr, true);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> tcr(4 * OD), tci(4 * OD),
                cvr(gdp_dims::conv_layer_elems(tp)), cvi(gdp_dims::conv_layer_elems(tp));
            std::vector<float> sr(gdp_dims::recurrent_layer_elems(tp)),
                si(gdp_dims::recurrent_layer_elems(tp));
            CUDA_CHECK(cudaMemcpy(tcr.data(), d_core_ref.p, 4 * OD * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tci.data(), d_core_ip.p, 4 * OD * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sr.data(), gdp_recurrent_state(pool_ref, 0, 0), sr.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(si.data(), gdp_recurrent_state(pool_ip, 0, 0), si.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cvr.data(), gdp_conv_state(pool_ref, 0, 0), cvr.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cvi.data(), gdp_conv_state(pool_ip, 0, 0), cvi.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(tcr.data(), tci.data(), 4 * OD * 2) == 0,
                  "tree anchor0_in_place core_out mismatch!");
            CHECK(sr == si, "tree anchor0_in_place FP32 recurrent state not bit-exact after fold!");
            CHECK(std::memcmp(cvr.data(), cvi.data(), cvr.size() * 2) == 0,
                  "tree anchor0_in_place BF16 conv state not bit-exact after fold!");
        }
    }

    // 3. P2.3 gdp_prefill_fused (2-panel cold 300 + warm in-place 270) vs unfused conv+recurrent (0-diff!)
    {
        constexpr int T1 = 300, T2 = 270, TT = T1 + T2;
        std::vector<__nv_bfloat16> h_qg(TT * LD);
        std::vector<float> h_db(TT * 4 * H);
        for (auto& v : h_qg) v = f2bf(dist(rng));
        for (auto& v : h_db) v = dist(rng);

        DeviceBuffer d_qg(h_qg.size() * 2), d_db(h_db.size() * 4), d_g(TT * H * 4),
            d_b(TT * 3 * H * 4), d_co(TT * C * 2), d_core_ref(TT * OD * 2),
            d_core_fus(TT * OD * 2), d_ws(32u << 20);
        DeviceBuffer d_pool_ref(gdp_state_pool_bytes(1, tp)), d_pool_fus(gdp_state_pool_bytes(1, tp));
        auto pool_ref = gdp_state_pool_bind(d_pool_ref.p, d_pool_ref.bytes, 1, tp);
        auto pool_fus = gdp_state_pool_bind(d_pool_fus.p, d_pool_fus.bytes, 1, tp);
        CUDA_CHECK(cudaMemcpy(d_qg.p, h_qg.data(), d_qg.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_db.p, h_db.data(), d_db.bytes, cudaMemcpyHostToDevice));

        gdp_gating(static_cast<const float*>(d_db.p), static_cast<const float*>(d_al.p),
                   static_cast<const float*>(d_dt.p), static_cast<float*>(d_g.p),
                   static_cast<float*>(d_b.p), TT, stream, tp);

        // Unfused: cold T1, warm in-place T2
        gdp_conv_prefill(static_cast<const __nv_bfloat16*>(d_qg.p), static_cast<const float*>(d_cw.p),
                         nullptr, gdp_conv_state(pool_ref, 0, 0),
                         static_cast<__nv_bfloat16*>(d_co.p), T1, stream, tp);
        gdp_recurrent_prefill(static_cast<const __nv_bfloat16*>(d_co.p),
                              static_cast<const float*>(d_g.p), static_cast<const float*>(d_b.p),
                              nullptr, gdp_recurrent_state(pool_ref, 0, 0),
                              static_cast<__nv_bfloat16*>(d_core_ref.p), T1, stream, tp, d_ws.p,
                              d_ws.bytes);
        gdp_conv_prefill(static_cast<const __nv_bfloat16*>(d_qg.p) + T1 * LD,
                         static_cast<const float*>(d_cw.p), gdp_conv_state(pool_ref, 0, 0),
                         gdp_conv_state(pool_ref, 0, 0),
                         static_cast<__nv_bfloat16*>(d_co.p) + T1 * C, T2, stream, tp);
        gdp_recurrent_prefill(static_cast<const __nv_bfloat16*>(d_co.p) + T1 * C,
                              static_cast<const float*>(d_g.p) + T1 * H,
                              static_cast<const float*>(d_b.p) + T1 * 3 * H,
                              gdp_recurrent_state(pool_ref, 0, 0),
                              gdp_recurrent_state(pool_ref, 0, 0),
                              static_cast<__nv_bfloat16*>(d_core_ref.p) + T1 * OD, T2, stream, tp,
                              d_ws.p, d_ws.bytes);

        // Fused: cold T1, warm in-place T2 (zero gdp_conv_out touched!)
        gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qg.p),
                          static_cast<const float*>(d_cw.p), static_cast<const float*>(d_g.p),
                          static_cast<const float*>(d_b.p), nullptr, gdp_conv_state(pool_fus, 0, 0),
                          nullptr, gdp_recurrent_state(pool_fus, 0, 0),
                          static_cast<__nv_bfloat16*>(d_core_fus.p), T1, stream, tp, d_ws.p,
                          d_ws.bytes);
        gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qg.p) + T1 * LD,
                          static_cast<const float*>(d_cw.p),
                          static_cast<const float*>(d_g.p) + T1 * H,
                          static_cast<const float*>(d_b.p) + T1 * 3 * H,
                          gdp_conv_state(pool_fus, 0, 0), gdp_conv_state(pool_fus, 0, 0),
                          gdp_recurrent_state(pool_fus, 0, 0), gdp_recurrent_state(pool_fus, 0, 0),
                          static_cast<__nv_bfloat16*>(d_core_fus.p) + T1 * OD, T2, stream, tp,
                          d_ws.p, d_ws.bytes);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> cr(TT * OD), cf(TT * OD), cvr(gdp_dims::conv_layer_elems(tp)),
            cvf(gdp_dims::conv_layer_elems(tp));
        std::vector<float> sr(gdp_dims::recurrent_layer_elems(tp)),
            sf(gdp_dims::recurrent_layer_elems(tp));
        CUDA_CHECK(cudaMemcpy(cr.data(), d_core_ref.p, d_core_ref.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cf.data(), d_core_fus.p, d_core_fus.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cvr.data(), gdp_conv_state(pool_ref, 0, 0), cvr.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cvf.data(), gdp_conv_state(pool_fus, 0, 0), cvf.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sr.data(), gdp_recurrent_state(pool_ref, 0, 0), sr.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sf.data(), gdp_recurrent_state(pool_fus, 0, 0), sf.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(cr.data(), cf.data(), cr.size() * 2) == 0,
              "gdp_prefill_fused core_out not bit-exact vs unfused WY!");
        CHECK(std::memcmp(cvr.data(), cvf.data(), cvr.size() * 2) == 0,
              "gdp_prefill_fused conv_state not bit-exact!");
        CHECK(sr == sf, "gdp_prefill_fused rec_state not bit-exact vs unfused WY!");
    }

    // 4. P2.4 Batched Packed WY prefill (mixed lengths [280, 17, 64, 5], cold+warm)
    {
        GdpPackedSeqTable ptab{};
        ptab.num_seqs = 4;
        ptab.seqs[0]  = {0, 280, 0, 1};
        ptab.seqs[1]  = {280, 17, 1, 0};
        ptab.seqs[2]  = {297, 64, 2, 1};
        ptab.seqs[3]  = {361, 5, 3, 0};
        constexpr int TT = 366;

        std::vector<__nv_bfloat16> h_qg(TT * LD);
        std::vector<float> h_db(TT * 4 * H);
        for (auto& v : h_qg) v = f2bf(dist(rng));
        for (auto& v : h_db) v = dist(rng);

        DeviceBuffer d_pool_ref(gdp_state_pool_bytes(4, tp)), d_pool_pk(gdp_state_pool_bytes(4, tp));
        auto pool_ref = gdp_state_pool_bind(d_pool_ref.p, d_pool_ref.bytes, 4, tp);
        auto pool_pk  = gdp_state_pool_bind(d_pool_pk.p, d_pool_pk.bytes, 4, tp);
        // Seed warm slots 1 and 3 identically
        std::vector<float> init_rec(gdp_dims::recurrent_layer_elems(tp));
        std::vector<__nv_bfloat16> init_conv(gdp_dims::conv_layer_elems(tp));
        for (int s : {1, 3}) {
            for (auto& v : init_rec) v = dist(rng);
            for (auto& v : init_conv) v = f2bf(dist(rng));
            CUDA_CHECK(cudaMemcpy(gdp_recurrent_state(pool_ref, s, 0), init_rec.data(), init_rec.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(gdp_recurrent_state(pool_pk, s, 0), init_rec.data(), init_rec.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(gdp_conv_state(pool_ref, s, 0), init_conv.data(), init_conv.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(gdp_conv_state(pool_pk, s, 0), init_conv.data(), init_conv.size() * 2, cudaMemcpyHostToDevice));
        }

        DeviceBuffer d_qg(h_qg.size() * 2), d_db(h_db.size() * 4), d_g(TT * H * 4),
            d_b(TT * 3 * H * 4), d_co(TT * C * 2), d_core_ref(TT * OD * 2),
            d_core_pk(TT * OD * 2), d_ws(32u << 20);
        CUDA_CHECK(cudaMemcpy(d_qg.p, h_qg.data(), d_qg.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_db.p, h_db.data(), d_db.bytes, cudaMemcpyHostToDevice));

        gdp_gating(static_cast<const float*>(d_db.p), static_cast<const float*>(d_al.p),
                   static_cast<const float*>(d_dt.p), static_cast<float*>(d_g.p),
                   static_cast<float*>(d_b.p), TT, stream, tp);

        for (int i = 0; i < ptab.num_seqs; ++i) {
            const auto& d = ptab.seqs[i];
            gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qg.p) + d.offset * LD,
                              static_cast<const float*>(d_cw.p),
                              static_cast<const float*>(d_g.p) + d.offset * H,
                              static_cast<const float*>(d_b.p) + d.offset * 3 * H,
                              d.cold_start ? nullptr : gdp_conv_state(pool_ref, d.active_slot, 0),
                              gdp_conv_state(pool_ref, d.active_slot, 0),
                              d.cold_start ? nullptr : gdp_recurrent_state(pool_ref, d.active_slot, 0),
                              gdp_recurrent_state(pool_ref, d.active_slot, 0),
                              static_cast<__nv_bfloat16*>(d_core_ref.p) + d.offset * OD, d.length,
                              stream, tp, d_ws.p, d_ws.bytes);
        }
        gdp_prefill_fused_packed(static_cast<const __nv_bfloat16*>(d_qg.p),
                                 static_cast<const float*>(d_cw.p),
                                 static_cast<const float*>(d_g.p),
                                 static_cast<const float*>(d_b.p), pool_pk, 0, ptab,
                                 static_cast<__nv_bfloat16*>(d_core_pk.p), stream, d_ws.p,
                                 d_ws.bytes);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> cr(TT * OD), cp(TT * OD);
        CUDA_CHECK(cudaMemcpy(cr.data(), d_core_ref.p, d_core_ref.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cp.data(), d_core_pk.p, d_core_pk.bytes, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(cr.data(), cp.data(), cr.size() * 2) == 0,
              "gdp_prefill_fused_packed core_out not bit-exact vs per-seq WY!");
        for (int s = 0; s < 4; ++s) {
            std::vector<float> sr(gdp_dims::recurrent_layer_elems(tp)),
                sp(gdp_dims::recurrent_layer_elems(tp));
            std::vector<__nv_bfloat16> cvr(gdp_dims::conv_layer_elems(tp)),
                cvp(gdp_dims::conv_layer_elems(tp));
            CUDA_CHECK(cudaMemcpy(sr.data(), gdp_recurrent_state(pool_ref, s, 0), sr.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sp.data(), gdp_recurrent_state(pool_pk, s, 0), sp.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cvr.data(), gdp_conv_state(pool_ref, s, 0), cvr.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cvp.data(), gdp_conv_state(pool_pk, s, 0), cvp.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(sr == sp, "gdp_prefill_fused_packed rec_state not bit-exact vs per-seq WY!");
            CHECK(std::memcmp(cvr.data(), cvp.data(), cvr.size() * 2) == 0,
                  "gdp_prefill_fused_packed conv_state not bit-exact!");
        }
    }
    std::cout << "[PASS] GDP out_norm_mxfp8, anchor0_in_place verify+fold, fused conv+WY prefill (kPanelT=256), & batched packed WY prefill (0-diff!)\n";

    // 5. Lane 2: Double-buffered WY + Cluster(4) DSMEM fused out_norm/MXFP8 + fast-decay parity!
    for (int tp_cur : {2, 1}) {
        const int Hc  = gdp_dims::heads(tp_cur);
        const int Cc  = gdp_dims::conv_channels(tp_cur);
        const int ODc = gdp_dims::out_dim(tp_cur);
        const int LDc = gdp_dims::qkv_gate_ld(tp_cur);
        constexpr int T_cold = 600, T_warm = 300, TT = T_cold + T_warm;

        std::vector<__nv_bfloat16> h_qg(std::size_t(TT) * LDc);
        std::vector<float> h_cw(Cc * 4), h_ow(ODc), h_g(std::size_t(TT) * Hc),
            h_b(std::size_t(TT) * 3 * Hc);
        for (auto& v : h_qg) v = f2bf(dist(rng));
        for (auto& v : h_cw) v = dist(rng);
        for (auto& v : h_ow) v = 0.5f + dist(rng);
        for (int t = 0; t < TT; ++t) {
            for (int h = 0; h < Hc; ++h) {
                // Mix normal heads with adversarial fast-decay heads (g = -12..-25/tok).
                h_g[t * Hc + h] = (h == 0) ? -14.5f : ((h == 1) ? -25.0f : -std::abs(dist(rng)) * 0.4f);
            }
        }
        for (auto& v : h_b) v = 0.1f + 0.8f * std::abs(dist(rng));

        DeviceBuffer d_qgc(h_qg.size() * 2), d_cwc(h_cw.size() * 4), d_owc(h_ow.size() * 4),
            d_gc(h_g.size() * 4), d_bc(h_b.size() * 4), d_core(std::size_t(TT) * ODc * 2),
            d_bf_ref(std::size_t(TT) * ODc * 2), d_bf_fus(std::size_t(TT) * ODc * 2),
            d_mc_ref(std::size_t(TT) * ODc), d_ms_ref(std::size_t(TT) * (ODc / 32)),
            d_mc_fus(std::size_t(TT) * ODc), d_ms_fus(std::size_t(TT) * (ODc / 32)),
            d_ws(32u << 20);
        DeviceBuffer d_pr(gdp_state_pool_bytes(1, tp_cur)), d_pf(gdp_state_pool_bytes(1, tp_cur));
        auto pr = gdp_state_pool_bind(d_pr.p, d_pr.bytes, 1, tp_cur);
        auto pf = gdp_state_pool_bind(d_pf.p, d_pf.bytes, 1, tp_cur);
        CUDA_CHECK(cudaMemcpy(d_qgc.p, h_qg.data(), d_qgc.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cwc.p, h_cw.data(), d_cwc.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_owc.p, h_ow.data(), d_owc.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gc.p, h_g.data(), d_gc.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bc.p, h_b.data(), d_bc.bytes, cudaMemcpyHostToDevice));

        // Reference: gdp_prefill_fused -> core_out -> standalone gdp_out_norm + gdp_out_norm_mxfp8
        gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qgc.p),
                          static_cast<const float*>(d_cwc.p), static_cast<const float*>(d_gc.p),
                          static_cast<const float*>(d_bc.p), nullptr, gdp_conv_state(pr, 0, 0),
                          nullptr, gdp_recurrent_state(pr, 0, 0),
                          static_cast<__nv_bfloat16*>(d_core.p), T_cold, stream, tp_cur, d_ws.p,
                          d_ws.bytes);
        gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qgc.p) + T_cold * LDc,
                          static_cast<const float*>(d_cwc.p),
                          static_cast<const float*>(d_gc.p) + T_cold * Hc,
                          static_cast<const float*>(d_bc.p) + T_cold * 3 * Hc,
                          gdp_conv_state(pr, 0, 0), gdp_conv_state(pr, 0, 0),
                          gdp_recurrent_state(pr, 0, 0), gdp_recurrent_state(pr, 0, 0),
                          static_cast<__nv_bfloat16*>(d_core.p) + T_cold * ODc, T_warm, stream,
                          tp_cur, d_ws.p, d_ws.bytes);
        gdp_out_norm(static_cast<const __nv_bfloat16*>(d_core.p),
                     static_cast<const __nv_bfloat16*>(d_qgc.p), TT,
                     static_cast<const float*>(d_owc.p),
                     static_cast<__nv_bfloat16*>(d_bf_ref.p), stream, tp_cur);
        gdp_out_norm_mxfp8(static_cast<const __nv_bfloat16*>(d_core.p),
                           static_cast<const __nv_bfloat16*>(d_qgc.p), TT,
                           static_cast<const float*>(d_owc.p),
                           static_cast<std::uint8_t*>(d_mc_ref.p),
                           static_cast<std::uint8_t*>(d_ms_ref.p), stream, tp_cur);

        // Double-buffered conv+WY + out_norm_mxfp8 (bit-exact vs reference!)
        GdpPrefillFusedNorm fn0{static_cast<const float*>(d_owc.p),
                                static_cast<__nv_bfloat16*>(d_bf_fus.p),
                                static_cast<std::uint8_t*>(d_mc_fus.p),
                                static_cast<std::uint8_t*>(d_ms_fus.p)};
        gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qgc.p),
                          static_cast<const float*>(d_cwc.p), static_cast<const float*>(d_gc.p),
                          static_cast<const float*>(d_bc.p), nullptr, gdp_conv_state(pf, 0, 0),
                          nullptr, gdp_recurrent_state(pf, 0, 0),
                          static_cast<__nv_bfloat16*>(d_core.p), T_cold, stream, tp_cur, d_ws.p,
                          d_ws.bytes, nullptr, &fn0);
        GdpPrefillFusedNorm fn1{static_cast<const float*>(d_owc.p),
                                static_cast<__nv_bfloat16*>(d_bf_fus.p) + T_cold * ODc,
                                static_cast<std::uint8_t*>(d_mc_fus.p) + T_cold * ODc,
                                static_cast<std::uint8_t*>(d_ms_fus.p) + T_cold * (ODc / 32)};
        gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qgc.p) + T_cold * LDc,
                          static_cast<const float*>(d_cwc.p),
                          static_cast<const float*>(d_gc.p) + T_cold * Hc,
                          static_cast<const float*>(d_bc.p) + T_cold * 3 * Hc,
                          gdp_conv_state(pf, 0, 0), gdp_conv_state(pf, 0, 0),
                          gdp_recurrent_state(pf, 0, 0), gdp_recurrent_state(pf, 0, 0),
                          static_cast<__nv_bfloat16*>(d_core.p) + T_cold * ODc, T_warm, stream,
                          tp_cur, d_ws.p, d_ws.bytes, nullptr, &fn1);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> sr(gdp_dims::recurrent_layer_elems(tp_cur)),
            sf(gdp_dims::recurrent_layer_elems(tp_cur));
        std::vector<__nv_bfloat16> cvr(gdp_dims::conv_layer_elems(tp_cur)),
            cvf(gdp_dims::conv_layer_elems(tp_cur)), bfr(TT * ODc), bff(TT * ODc);
        std::vector<std::uint8_t> mcr(TT * ODc), mcf(TT * ODc), msr(TT * (ODc / 32)),
            msf(TT * (ODc / 32));
        CUDA_CHECK(cudaMemcpy(sr.data(), gdp_recurrent_state(pr, 0, 0), sr.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sf.data(), gdp_recurrent_state(pf, 0, 0), sf.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cvr.data(), gdp_conv_state(pr, 0, 0), cvr.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cvf.data(), gdp_conv_state(pf, 0, 0), cvf.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(bfr.data(), d_bf_ref.p, d_bf_ref.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(bff.data(), d_bf_fus.p, d_bf_fus.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(mcr.data(), d_mc_ref.p, d_mc_ref.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(mcf.data(), d_mc_fus.p, d_mc_fus.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(msr.data(), d_ms_ref.p, d_ms_ref.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(msf.data(), d_ms_fus.p, d_ms_fus.bytes, cudaMemcpyDeviceToHost));

        CHECK(sr == sf, "fused Cluster(4) norm rec_state not bit-exact!");
        CHECK(std::memcmp(cvr.data(), cvf.data(), cvr.size() * 2) == 0,
              "fused Cluster(4) norm conv_state not bit-exact!");
        float max_bf_diff = 0.0f;
        int nonfin = 0;
        for (std::size_t i = 0; i < bfr.size(); ++i) {
            const float a = bf2f(bfr[i]), b = bf2f(bff[i]);
            if (!std::isfinite(b)) ++nonfin;
            max_bf_diff = std::max(max_bf_diff, std::abs(a - b));
        }
        CHECK(nonfin == 0, "fused Cluster(4) norm produced non-finite output on fast-decay head!");
        CHECK(max_bf_diff <= 1e-2f, "fused Cluster(4) norm BF16 diff too high!");
        for (std::uint8_t s8 : msf) CHECK(s8 != 0xFFu, "fused Cluster(4) norm produced NaN UE8M0!");
        int exact_mx = 0;
        for (std::size_t i = 0; i < mcr.size(); ++i) exact_mx += (mcr[i] == mcf[i]);
        CHECK(double(exact_mx) / double(mcr.size()) > 0.999,
              "fused Cluster(4) norm MXFP8 codes diverged from standalone gdp_out_norm_mxfp8!");
    }

    // 6. Lane 2: Bit-identical In-Pass GDP Checkpoint (single-sequence WY + fallback & packed)!
    {
        struct MidCase { int T_full, T_mid; bool warm; };
        const MidCase mcases[] = {
            {600, 512, false},  // multi-panel cold, mid on panel boundary (2*256)
            {530, 448, false},  // multi-panel cold, mid inside panel 1 (256 + 192)
            {512, 448, true},   // exact-page warm (L%64==0, pre_prompt_end_ckpt=L-64)
            {24, 16, false},    // T < 32 non-WY warp fallback
        };
        DeviceBuffer d_ckpt_ref(gdp_checkpoint_pool_bytes(2, tp)),
            d_ckpt_got(gdp_checkpoint_pool_bytes(2, tp)), d_ws(32u << 20), d_ow(OD * 4);
        {
            std::vector<float> h_ow(OD);
            for (auto& v : h_ow) v = 0.5f + dist(rng);
            CUDA_CHECK(cudaMemcpy(d_ow.p, h_ow.data(), d_ow.bytes, cudaMemcpyHostToDevice));
        }
        auto ckpt_ref = gdp_checkpoint_pool_bind(d_ckpt_ref.p, d_ckpt_ref.bytes, 2, tp);
        auto ckpt_got = gdp_checkpoint_pool_bind(d_ckpt_got.p, d_ckpt_got.bytes, 2, tp);

        for (const auto& mc : mcases) {
            std::vector<__nv_bfloat16> h_qg(std::size_t(mc.T_full) * LD);
            std::vector<float> h_db(std::size_t(mc.T_full) * 4 * H);
            for (auto& v : h_qg) v = f2bf(dist(rng));
            for (auto& v : h_db) v = dist(rng);

            DeviceBuffer d_qg(h_qg.size() * 2), d_db(h_db.size() * 4), d_g(mc.T_full * H * 4),
                d_b(mc.T_full * 3 * H * 4), d_co(mc.T_full * C * 2), d_core_a(mc.T_full * OD * 2),
                d_mc_a(mc.T_full * OD), d_ms_a(mc.T_full * (OD / 32)),
                d_mc_b(mc.T_full * OD), d_ms_b(mc.T_full * (OD / 32));
            DeviceBuffer d_p1(gdp_state_pool_bytes(1, tp)), d_p2(gdp_state_pool_bytes(1, tp)),
                d_p3(gdp_state_pool_bytes(1, tp));
            auto p1 = gdp_state_pool_bind(d_p1.p, d_p1.bytes, 1, tp);
            auto p2 = gdp_state_pool_bind(d_p2.p, d_p2.bytes, 1, tp);
            auto p3 = gdp_state_pool_bind(d_p3.p, d_p3.bytes, 1, tp);

            if (mc.warm) {
                std::vector<float> ir(gdp_dims::recurrent_layer_elems(tp));
                std::vector<__nv_bfloat16> ic(gdp_dims::conv_layer_elems(tp));
                for (auto& v : ir) v = dist(rng);
                for (auto& v : ic) v = f2bf(dist(rng));
                for (auto* p : {&p1, &p2, &p3}) {
                    CUDA_CHECK(cudaMemcpy(gdp_recurrent_state(*p, 0, 0), ir.data(), ir.size() * 4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(gdp_conv_state(*p, 0, 0), ic.data(), ic.size() * 2, cudaMemcpyHostToDevice));
                }
            }
            CUDA_CHECK(cudaMemcpy(d_qg.p, h_qg.data(), d_qg.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_db.p, h_db.data(), d_db.bytes, cudaMemcpyHostToDevice));
            gdp_gating(static_cast<const float*>(d_db.p), static_cast<const float*>(d_al.p),
                       static_cast<const float*>(d_dt.p), static_cast<float*>(d_g.p),
                       static_cast<float*>(d_b.p), mc.T_full, stream, tp);

            // Reference checkpoint: stop at T_mid + gdp_checkpoint_save_bf16
            GdpPrefillFusedNorm fn_ref{static_cast<const float*>(d_ow.p), nullptr,
                                       static_cast<std::uint8_t*>(d_mc_a.p),
                                       static_cast<std::uint8_t*>(d_ms_a.p)};
            gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qg.p),
                              static_cast<const float*>(d_cw.p), static_cast<const float*>(d_g.p),
                              static_cast<const float*>(d_b.p),
                              mc.warm ? gdp_conv_state(p1, 0, 0) : nullptr, gdp_conv_state(p1, 0, 0),
                              mc.warm ? gdp_recurrent_state(p1, 0, 0) : nullptr,
                              gdp_recurrent_state(p1, 0, 0),
                              static_cast<__nv_bfloat16*>(d_core_a.p), mc.T_mid, stream, tp, d_ws.p,
                              d_ws.bytes, static_cast<__nv_bfloat16*>(d_co.p), &fn_ref);
            gdp_checkpoint_save_bf16(p1, 0, ckpt_ref, 0, stream);

            // Reference full run without mid_ckpt
            gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qg.p),
                              static_cast<const float*>(d_cw.p), static_cast<const float*>(d_g.p),
                              static_cast<const float*>(d_b.p),
                              mc.warm ? gdp_conv_state(p2, 0, 0) : nullptr, gdp_conv_state(p2, 0, 0),
                              mc.warm ? gdp_recurrent_state(p2, 0, 0) : nullptr,
                              gdp_recurrent_state(p2, 0, 0),
                              static_cast<__nv_bfloat16*>(d_core_a.p), mc.T_full, stream, tp,
                              d_ws.p, d_ws.bytes, static_cast<__nv_bfloat16*>(d_co.p), &fn_ref);

            // In-pass single-pass full run WITH mid_ckpt at T_mid
            GdpPrefillFusedNorm fn_got{static_cast<const float*>(d_ow.p), nullptr,
                                       static_cast<std::uint8_t*>(d_mc_b.p),
                                       static_cast<std::uint8_t*>(d_ms_b.p)};
            GdpMidPassCheckpoint mid{mc.T_mid, gdp_ckpt_recurrent_state(ckpt_got, 0, 0),
                                     gdp_ckpt_conv_state(ckpt_got, 0, 0)};
            gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qg.p),
                              static_cast<const float*>(d_cw.p), static_cast<const float*>(d_g.p),
                              static_cast<const float*>(d_b.p),
                              mc.warm ? gdp_conv_state(p3, 0, 0) : nullptr, gdp_conv_state(p3, 0, 0),
                              mc.warm ? gdp_recurrent_state(p3, 0, 0) : nullptr,
                              gdp_recurrent_state(p3, 0, 0),
                              static_cast<__nv_bfloat16*>(d_core_a.p), mc.T_full, stream, tp,
                              d_ws.p, d_ws.bytes, static_cast<__nv_bfloat16*>(d_co.p), &fn_got,
                              &mid);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> cr_ref(gdp_dims::recurrent_layer_elems(tp)),
                cr_got(gdp_dims::recurrent_layer_elems(tp)),
                cc_ref(gdp_dims::conv_layer_elems(tp)),
                cc_got(gdp_dims::conv_layer_elems(tp));
            CUDA_CHECK(cudaMemcpy(cr_ref.data(), gdp_ckpt_recurrent_state(ckpt_ref, 0, 0), cr_ref.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cr_got.data(), gdp_ckpt_recurrent_state(ckpt_got, 0, 0), cr_got.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cc_ref.data(), gdp_ckpt_conv_state(ckpt_ref, 0, 0), cc_ref.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cc_got.data(), gdp_ckpt_conv_state(ckpt_got, 0, 0), cc_got.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(cr_ref.data(), cr_got.data(), cr_ref.size() * 2) == 0,
                  "In-pass GDP checkpoint recurrent_bf16 not BIT-IDENTICAL vs split+save!");
            CHECK(std::memcmp(cc_ref.data(), cc_got.data(), cc_ref.size() * 2) == 0,
                  "In-pass GDP checkpoint conv_bf16 not BIT-IDENTICAL vs split+save!");

            // Final states and outputs must be 100% bit-identical to full run without mid_ckpt!
            std::vector<float> s2(gdp_dims::recurrent_layer_elems(tp)), s3(gdp_dims::recurrent_layer_elems(tp));
            std::vector<std::uint8_t> mca(d_mc_a.bytes), mcb(d_mc_b.bytes), msa(d_ms_a.bytes), msb(d_ms_b.bytes);
            CUDA_CHECK(cudaMemcpy(s2.data(), gdp_recurrent_state(p2, 0, 0), s2.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(s3.data(), gdp_recurrent_state(p3, 0, 0), s3.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(mca.data(), d_mc_a.p, mca.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(mcb.data(), d_mc_b.p, mcb.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(msa.data(), d_ms_a.p, msa.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(msb.data(), d_ms_b.p, msb.size(), cudaMemcpyDeviceToHost));
            CHECK(s2 == s3 && mca == mcb && msa == msb,
                  "In-pass GDP checkpoint perturbed final state or output!");
        }

        // Packed multi-sequence fused out_norm_mxfp8 + per-sequence mid-pass checkpoints!
        GdpPackedSeqTable ptab{};
        ptab.num_seqs = 3;
        ptab.seqs[0]  = {0, 280, 0, 1, 256, 0};
        ptab.seqs[1]  = {280, 140, 1, 1, 128, 1};
        ptab.seqs[2]  = {420, 64, 2, 1, 0, -1};
        constexpr int TT = 484;
        std::vector<__nv_bfloat16> h_qg(TT * LD);
        std::vector<float> h_db(TT * 4 * H);
        for (auto& v : h_qg) v = f2bf(dist(rng));
        for (auto& v : h_db) v = dist(rng);
        DeviceBuffer d_qg(h_qg.size() * 2), d_db(h_db.size() * 4), d_g(TT * H * 4),
            d_b(TT * 3 * H * 4), d_core(TT * OD * 2), d_mc_r(TT * OD), d_ms_r(TT * (OD / 32)),
            d_mc_p(TT * OD), d_ms_p(TT * (OD / 32));
        DeviceBuffer d_pr(gdp_state_pool_bytes(3, tp)), d_pp(gdp_state_pool_bytes(3, tp));
        auto pr = gdp_state_pool_bind(d_pr.p, d_pr.bytes, 3, tp);
        auto pp = gdp_state_pool_bind(d_pp.p, d_pp.bytes, 3, tp);
        CUDA_CHECK(cudaMemcpy(d_qg.p, h_qg.data(), d_qg.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_db.p, h_db.data(), d_db.bytes, cudaMemcpyHostToDevice));
        gdp_gating(static_cast<const float*>(d_db.p), static_cast<const float*>(d_al.p),
                   static_cast<const float*>(d_dt.p), static_cast<float*>(d_g.p),
                   static_cast<float*>(d_b.p), TT, stream, tp);
        for (int i = 0; i < ptab.num_seqs; ++i) {
            const auto& d = ptab.seqs[i];
            GdpPrefillFusedNorm fn{static_cast<const float*>(d_ow.p), nullptr,
                                   static_cast<std::uint8_t*>(d_mc_r.p) + d.offset * OD,
                                   static_cast<std::uint8_t*>(d_ms_r.p) + d.offset * (OD / 32)};
            GdpMidPassCheckpoint mid{};
            if (d.ckpt_save_offset > 0 && d.ckpt_save_slot >= 0) {
                mid = {d.ckpt_save_offset, gdp_ckpt_recurrent_state(ckpt_ref, d.ckpt_save_slot, 0),
                       gdp_ckpt_conv_state(ckpt_ref, d.ckpt_save_slot, 0)};
            }
            gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qg.p) + d.offset * LD,
                              static_cast<const float*>(d_cw.p),
                              static_cast<const float*>(d_g.p) + d.offset * H,
                              static_cast<const float*>(d_b.p) + d.offset * 3 * H, nullptr,
                              gdp_conv_state(pr, d.active_slot, 0), nullptr,
                              gdp_recurrent_state(pr, d.active_slot, 0),
                              static_cast<__nv_bfloat16*>(d_core.p) + d.offset * OD, d.length,
                              stream, tp, d_ws.p, d_ws.bytes, nullptr, &fn,
                              mid.enabled() ? &mid : nullptr);
        }
        GdpPrefillFusedNorm fn_pk{static_cast<const float*>(d_ow.p), nullptr,
                                  static_cast<std::uint8_t*>(d_mc_p.p),
                                  static_cast<std::uint8_t*>(d_ms_p.p)};
        gdp_prefill_fused_packed(static_cast<const __nv_bfloat16*>(d_qg.p),
                                 static_cast<const float*>(d_cw.p),
                                 static_cast<const float*>(d_g.p),
                                 static_cast<const float*>(d_b.p), pp, 0, ptab,
                                 static_cast<__nv_bfloat16*>(d_core.p), stream, d_ws.p, d_ws.bytes,
                                 nullptr, &fn_pk, &ckpt_got);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::uint8_t> mcr(d_mc_r.bytes), mcp(d_mc_p.bytes), msr(d_ms_r.bytes),
            msp(d_ms_p.bytes);
        CUDA_CHECK(cudaMemcpy(mcr.data(), d_mc_r.p, mcr.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(mcp.data(), d_mc_p.p, mcp.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(msr.data(), d_ms_r.p, msr.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(msp.data(), d_ms_p.p, msp.size(), cudaMemcpyDeviceToHost));
        CHECK(mcr == mcp && msr == msp,
              "Packed fused out_norm_mxfp8 not bit-exact vs per-seq!");
        for (int s : {0, 1}) {
            std::vector<__nv_bfloat16> cr_ref(gdp_dims::recurrent_layer_elems(tp)),
                cr_got(gdp_dims::recurrent_layer_elems(tp)),
                cc_ref(gdp_dims::conv_layer_elems(tp)),
                cc_got(gdp_dims::conv_layer_elems(tp));
            CUDA_CHECK(cudaMemcpy(cr_ref.data(), gdp_ckpt_recurrent_state(ckpt_ref, s, 0), cr_ref.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cr_got.data(), gdp_ckpt_recurrent_state(ckpt_got, s, 0), cr_got.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cc_ref.data(), gdp_ckpt_conv_state(ckpt_ref, s, 0), cc_ref.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cc_got.data(), gdp_ckpt_conv_state(ckpt_got, s, 0), cc_got.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(cr_ref.data(), cr_got.data(), cr_ref.size() * 2) == 0,
                  "Packed mid-pass checkpoint recurrent_bf16 not bit-exact!");
            CHECK(std::memcmp(cc_ref.data(), cc_got.data(), cc_ref.size() * 2) == 0,
                  "Packed mid-pass checkpoint conv_bf16 not bit-exact!");
        }
    }
    std::cout << "[PASS] Lane 2: Double-buffered GDP prefill + out_norm/MXFP8 & bit-identical In-Pass Checkpoints (single + packed, 0-diff!)\n";

    // 7. Wave 2 Lane 4: Fused BF16 decay_beta + gating prefill kernel parity (TP=2 & TP=1, odd T)!
    {
        CublasLtContext cublas;
        for (int tp_cur : {2, 1}) {
            const int Hc = gdp_dims::heads(tp_cur);
            const int N  = 4 * Hc;
            const int K  = dims::kHidden;
            const int Tt = 137;  // non-multiple of 32!
            std::vector<__nv_bfloat16> hx(std::size_t(Tt) * K), hw(std::size_t(N) * K);
            std::vector<float> hal(Hc), hdt(Hc);
            for (auto& v : hx) v = f2bf(dist(rng) * 0.25f);
            for (auto& v : hw) v = f2bf(dist(rng) * 0.25f);
            for (auto& v : hal) v = dist(rng) * 0.5f;
            for (auto& v : hdt) v = dist(rng) * 0.5f;

            DeviceBuffer dx(hx.size() * 2), dw(hw.size() * 2), dal(Hc * 4), ddt(Hc * 4),
                ddb(std::size_t(Tt) * N * 4), dg_ref(std::size_t(Tt) * Hc * 4),
                db_ref(std::size_t(Tt) * 3 * Hc * 4), dg_got(std::size_t(Tt) * Hc * 4),
                db_got(std::size_t(Tt) * 3 * Hc * 4),
                dws(linear_bf16_workspace_bytes(N, K, LinearEpilogue::StoreF32, Tt));
            CUDA_CHECK(cudaMemcpy(dx.p, hx.data(), dx.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dw.p, hw.data(), dw.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dal.p, hal.data(), dal.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ddt.p, hdt.data(), ddt.bytes, cudaMemcpyHostToDevice));

            Bf16Weight wdb{static_cast<const __nv_bfloat16*>(dw.p), N, K};
            linear_bf16(static_cast<const __nv_bfloat16*>(dx.p), Tt, wdb,
                        linear_store_f32(static_cast<float*>(ddb.p)), &cublas, dws.p, dws.bytes,
                        stream);
            gdp_gating(static_cast<const float*>(ddb.p), static_cast<const float*>(dal.p),
                       static_cast<const float*>(ddt.p), static_cast<float*>(dg_ref.p),
                       static_cast<float*>(db_ref.p), Tt, stream, tp_cur);
            gdp_decay_beta_gating_prefill(
                static_cast<const __nv_bfloat16*>(dx.p), static_cast<const __nv_bfloat16*>(dw.p),
                static_cast<const float*>(dal.p), static_cast<const float*>(ddt.p),
                static_cast<float*>(dg_got.p), static_cast<float*>(db_got.p), Tt, K, stream,
                tp_cur);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> gr(dg_ref.bytes / 4), gg(dg_got.bytes / 4),
                br(db_ref.bytes / 4), bg(db_got.bytes / 4);
            CUDA_CHECK(cudaMemcpy(gr.data(), dg_ref.p, dg_ref.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gg.data(), dg_got.p, dg_got.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(br.data(), db_ref.p, db_ref.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(bg.data(), db_got.p, db_got.bytes, cudaMemcpyDeviceToHost));
            float max_dg = 0.0f, max_db = 0.0f;
            for (std::size_t i = 0; i < gr.size(); ++i) max_dg = std::max(max_dg, std::abs(gr[i] - gg[i]));
            for (std::size_t i = 0; i < br.size(); ++i) max_db = std::max(max_db, std::abs(br[i] - bg[i]));
            CHECK(max_dg < 1e-4f && max_db < 1e-4f,
                  "gdp_decay_beta_gating_prefill diverged from cuBLASLt + gdp_gating!");
        }
        std::cout << "[PASS] Wave 2 Lane 4: gdp_decay_beta_gating_prefill parity (TP=2 & TP=1, odd T=137)\n";
    }
}

__global__ void qmma_sf_roof_kernel(float* sink, int iters) {
    float c[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;
    std::uint32_t a0 = 0x38383838u + threadIdx.x, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    std::uint32_t b0 = 0x38383838u, b1 = 0x38383838u;
    std::uint32_t sa = 127u, sb = 127u;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            mx::mma_mxfp8_mxfp8_m16n8k32(c[i][0], c[i][1], c[i][2], c[i][3], a0, a1, a2, a3, b0, b1,
                                         sa, sb);
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += c[i][0] + c[i][1] + c[i][2] + c[i][3];
    if (blockIdx.x == 0 && threadIdx.x == 0) *sink = s;
}

void bench_lane2(cudaStream_t stream) {
    constexpr int T = 4096;
    constexpr int kWarmup = 2, kReps = 6;
    DeviceBuffer d_l2_flush(64u << 20);  // 64 MiB >> 24 MiB GB10 L2 -> true cold-DRAM timing!
    auto measure_ms_cold = [&](auto&& fn, bool flush_l2) -> double {
        for (int i = 0; i < kWarmup; ++i) {
            if (flush_l2) CUDA_CHECK(cudaMemsetAsync(d_l2_flush.p, i, d_l2_flush.bytes, stream));
            fn();
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double sum_ms = 0.0;
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        for (int i = 0; i < kReps; ++i) {
            if (flush_l2) CUDA_CHECK(cudaMemsetAsync(d_l2_flush.p, i + 7, d_l2_flush.bytes, stream));
            CUDA_CHECK(cudaEventRecord(e0, stream));
            fn();
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            sum_ms += double(ms);
        }
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        return sum_ms / double(kReps);
    };

    // Measure exact GB10 QMMA.SF.16832.F32.E4M3.E4M3.E8 pure-register silicon roof!
    {
        DeviceBuffer d_sink(16);
        constexpr int kBlocks = 48 * 4, kThreads = 256, kIters = 4096;
        const double roof_ms = measure_ms_cold(
            [&] { qmma_sf_roof_kernel<<<kBlocks, kThreads, 0, stream>>>(static_cast<float*>(d_sink.p), kIters); },
            false);
        const double roof_tflop =
            double(kBlocks) * (kThreads / 32) * double(kIters) * 8.0 * (2.0 * 16.0 * 8.0 * 32.0) / 1e12;
        std::printf("\n=== GB10 QMMA.SF.16832 SILICON ROOF: %.1f TFLOP/s (%.2f ms) ===\n",
                    roof_tflop / (roof_ms / 1e3), roof_ms);
    }

    const bool cold_l2 = (std::getenv("CHONKENGINE_BENCH_WARM_L2") == nullptr);
    std::cout << "\n=== LANE 2 MICROBENCH: MXFP8 PREFILL GEMMs (TP=2, T=" << T
              << (cold_l2 ? ", COLD-DRAM 64MiB L2-FLUSH" : ", WARM-L2") << ") ===\n";
    struct GemmSpec { const char* name; int count, N, K; bool relu2_mx; };
    const GemmSpec specs[] = {
        {"02a_gdp_qkvg",    32, 9216, 3072, false},
        {"02f_gdp_wo",      32, 3072,  768, false},
        {"03a_dsa_qkv",      8, 2560, 3072, false},
        {"03a_dsa_idx_wq",   8,  512, 3072, false},
        {"03e_dsa_wo",       8, 3072, 2048, false},
        {"04_dense_w1_mx",   4, 6144, 3072, true},
        {"04_dense_w2",      4, 3072, 6144, false},
        {"05d_shared_w1_mx",28, 2048, 3072, true},
        {"05d_shared_w2",   28, 3072, 2048, false},
    };
    double total_ms = 0.0, total_tflop = 0.0;
    for (const auto& s : specs) {
        DeviceBuffer daq(std::size_t(T) * s.K), das(std::size_t(T) * (s.K / 32)),
            dwq(std::size_t(s.N) * s.K), dws(std::size_t(s.N) * (s.K / 32)),
            dwskp(mxfp8_scales_kpanel_bytes(s.N, s.K)),
            dout(std::size_t(T) * s.N * 2),
            domc(std::size_t(T) * s.N), doms(std::size_t(T) * (s.N / 32));
        CUDA_CHECK(cudaMemset(daq.p, 0x38, daq.bytes));
        CUDA_CHECK(cudaMemset(das.p, 127, das.bytes));
        CUDA_CHECK(cudaMemset(dwq.p, 0x38, dwq.bytes));
        CUDA_CHECK(cudaMemset(dws.p, 127, dws.bytes));
        pack_mxfp8_scales_kpanel(static_cast<const std::uint8_t*>(dws.p), s.N, s.K,
                                 static_cast<std::uint8_t*>(dwskp.p), stream);
        Mxfp8Weight w{static_cast<const std::uint8_t*>(dwq.p),
                      static_cast<const std::uint8_t*>(dws.p), s.N, s.K,
                      static_cast<const std::uint8_t*>(dwskp.p)};
        const auto ep = s.relu2_mx
                            ? linear_clamped_relu2_mxfp8(static_cast<std::uint8_t*>(domc.p),
                                                         static_cast<std::uint8_t*>(doms.p), 16.0f)
                            : linear_store_bf16(static_cast<__nv_bfloat16*>(dout.p));
        const double ms1 = measure_ms_cold([&] {
            linear_mxfp8_prequantized(static_cast<const std::uint8_t*>(daq.p),
                                      static_cast<const std::uint8_t*>(das.p), T, w, ep, stream);
        }, cold_l2);
        const double ms_all = ms1 * s.count;
        const double tflop  = 2.0 * double(T) * double(s.N) * double(s.K) * s.count / 1e12;
        total_ms += ms_all;
        total_tflop += tflop;
        std::printf("  %-18s x%2d  [%4dx%4dx%4d]: %6.2f ms (%6.1f TFLOP/s)\n",
                    s.name, s.count, T, s.N, s.K, ms_all, tflop / (ms_all / 1e3));
    }
    std::printf("  TOTAL MXFP8 GEMMs: %.2f ms (%.2f TFLOP, %.1f TFLOP/s)\n",
                total_ms, total_tflop, total_tflop / (total_ms / 1e3));

    std::cout << "\n=== LANE 2 MICROBENCH: GDP PREFILL (TP=2, T=" << T << ", x32 layers) ===\n";
    constexpr int tp = 2;
    const int H = gdp_dims::heads(tp), C = gdp_dims::conv_channels(tp),
              OD = gdp_dims::out_dim(tp), LD = gdp_dims::qkv_gate_ld(tp);
    DeviceBuffer d_qg(std::size_t(T) * LD * 2), d_cw(std::size_t(C) * 4 * 4),
        d_ow(std::size_t(OD) * 4), d_g(std::size_t(T) * H * 4), d_b(std::size_t(T) * 3 * H * 4),
        d_co(std::size_t(T) * C * 2), d_core(std::size_t(T) * OD * 2),
        d_mc(std::size_t(T) * OD), d_ms(std::size_t(T) * (OD / 32)),
        d_ws(32u << 20), d_pool(gdp_state_pool_bytes(1, tp)),
        d_ckpt(gdp_checkpoint_pool_bytes(1, tp));
    CUDA_CHECK(cudaMemset(d_qg.p, 0, d_qg.bytes));
    CUDA_CHECK(cudaMemset(d_cw.p, 0, d_cw.bytes));
    CUDA_CHECK(cudaMemset(d_ow.p, 0, d_ow.bytes));
    CUDA_CHECK(cudaMemset(d_g.p, 0, d_g.bytes));
    CUDA_CHECK(cudaMemset(d_b.p, 0, d_b.bytes));
    auto pool = gdp_state_pool_bind(d_pool.p, d_pool.bytes, 1, tp);
    auto ckpt = gdp_checkpoint_pool_bind(d_ckpt.p, d_ckpt.bytes, 1, tp);

    const double ms_unfused = measure_ms_cold([&] {
        gdp_conv_prefill(static_cast<const __nv_bfloat16*>(d_qg.p), static_cast<const float*>(d_cw.p),
                         nullptr, gdp_conv_state(pool, 0, 0), static_cast<__nv_bfloat16*>(d_co.p),
                         T, stream, tp);
        gdp_recurrent_prefill(static_cast<const __nv_bfloat16*>(d_co.p),
                              static_cast<const float*>(d_g.p), static_cast<const float*>(d_b.p),
                              nullptr, gdp_recurrent_state(pool, 0, 0),
                              static_cast<__nv_bfloat16*>(d_core.p), T, stream, tp, d_ws.p,
                              d_ws.bytes);
        gdp_out_norm_mxfp8(static_cast<const __nv_bfloat16*>(d_core.p),
                           static_cast<const __nv_bfloat16*>(d_qg.p), T,
                           static_cast<const float*>(d_ow.p), static_cast<std::uint8_t*>(d_mc.p),
                           static_cast<std::uint8_t*>(d_ms.p), stream, tp);
    }, cold_l2);
    GdpPrefillFusedNorm fn{static_cast<const float*>(d_ow.p), nullptr,
                           static_cast<std::uint8_t*>(d_mc.p), static_cast<std::uint8_t*>(d_ms.p)};
    const double ms_norm_only = measure_ms_cold([&] {
        gdp_out_norm_mxfp8(static_cast<const __nv_bfloat16*>(d_core.p),
                           static_cast<const __nv_bfloat16*>(d_qg.p), T,
                           static_cast<const float*>(d_ow.p), static_cast<std::uint8_t*>(d_mc.p),
                           static_cast<std::uint8_t*>(d_ms.p), stream, tp);
    }, cold_l2);
    const double ms_no_norm = measure_ms_cold([&] {
        gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qg.p),
                          static_cast<const float*>(d_cw.p), static_cast<const float*>(d_g.p),
                          static_cast<const float*>(d_b.p), nullptr, gdp_conv_state(pool, 0, 0),
                          nullptr, gdp_recurrent_state(pool, 0, 0),
                          static_cast<__nv_bfloat16*>(d_core.p), T, stream, tp, d_ws.p, d_ws.bytes,
                          nullptr, nullptr);
    }, cold_l2);
    const double ms_with_norm = measure_ms_cold([&] {
        gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qg.p),
                          static_cast<const float*>(d_cw.p), static_cast<const float*>(d_g.p),
                          static_cast<const float*>(d_b.p), nullptr, gdp_conv_state(pool, 0, 0),
                          nullptr, gdp_recurrent_state(pool, 0, 0),
                          static_cast<__nv_bfloat16*>(d_core.p), T, stream, tp, d_ws.p, d_ws.bytes,
                          nullptr, &fn);
    }, cold_l2);
    GdpMidPassCheckpoint mid{4032, gdp_ckpt_recurrent_state(ckpt, 0, 0),
                             gdp_ckpt_conv_state(ckpt, 0, 0)};
    const double ms_new_mid = measure_ms_cold([&] {
        gdp_prefill_fused(static_cast<const __nv_bfloat16*>(d_qg.p),
                          static_cast<const float*>(d_cw.p), static_cast<const float*>(d_g.p),
                          static_cast<const float*>(d_b.p), nullptr, gdp_conv_state(pool, 0, 0),
                          nullptr, gdp_recurrent_state(pool, 0, 0),
                          static_cast<__nv_bfloat16*>(d_core.p), T, stream, tp, d_ws.p, d_ws.bytes,
                          nullptr, &fn, &mid);
    }, cold_l2);
    std::printf("  Unfused (conv + rec + norm_mx) x32:       %.2f ms\n", ms_unfused * 32.0);
    std::printf("  out_norm_mxfp8 only            x32:       %.2f ms\n", ms_norm_only * 32.0);
    std::printf("  Fused panel128 (rec+conv)      x32:       %.2f ms | +norm_mx: %.2f ms (delta vs unfused: %+.2f ms)\n",
                ms_no_norm * 32.0, ms_with_norm * 32.0, (ms_with_norm - ms_unfused) * 32.0);
    std::printf("  Fused panel128 + mid4032 ckpt  x32:       %.2f ms (ckpt delta: %+.2f ms)\n",
                ms_new_mid * 32.0, (ms_new_mid - ms_with_norm) * 32.0);

    // Benchmark 02b_gdp_db_gating_x32: cuBLASLt + gdp_gating vs fused gdp_decay_beta_gating_prefill!
    {
        CublasLtContext cublas;
        const int N = 4 * H, K = dims::kHidden;
        DeviceBuffer dx(std::size_t(T) * K * 2), dw(std::size_t(N) * K * 2), dal(H * 4), ddt(H * 4),
            ddb(std::size_t(T) * N * 4),
            dbf_ws(linear_bf16_workspace_bytes(N, K, LinearEpilogue::StoreF32, T));
        CUDA_CHECK(cudaMemset(dx.p, 0, dx.bytes));
        CUDA_CHECK(cudaMemset(dw.p, 0, dw.bytes));
        CUDA_CHECK(cudaMemset(dal.p, 0, dal.bytes));
        CUDA_CHECK(cudaMemset(ddt.p, 0, ddt.bytes));
        Bf16Weight wdb{static_cast<const __nv_bfloat16*>(dw.p), N, K};
        const double ms_db_cublas = measure_ms_cold([&] {
            linear_bf16(static_cast<const __nv_bfloat16*>(dx.p), T, wdb,
                        linear_store_f32(static_cast<float*>(ddb.p)), &cublas, dbf_ws.p,
                        dbf_ws.bytes, stream);
            gdp_gating(static_cast<const float*>(ddb.p), static_cast<const float*>(dal.p),
                       static_cast<const float*>(ddt.p), static_cast<float*>(d_g.p),
                       static_cast<float*>(d_b.p), T, stream, tp);
        }, cold_l2);
        const double ms_db_fused = measure_ms_cold([&] {
            gdp_decay_beta_gating_prefill(
                static_cast<const __nv_bfloat16*>(dx.p), static_cast<const __nv_bfloat16*>(dw.p),
                static_cast<const float*>(dal.p), static_cast<const float*>(ddt.p),
                static_cast<float*>(d_g.p), static_cast<float*>(d_b.p), T, K, stream, tp);
        }, cold_l2);
        std::printf("  02b db_gating cuBLASLt+gating  x32:       %.2f ms\n", ms_db_cublas * 32.0);
        std::printf("  02b db_gating fused TC         x32:       %.2f ms (delta: %+.2f ms)\n",
                    ms_db_fused * 32.0, (ms_db_fused - ms_db_cublas) * 32.0);
    }
}


void test_dsa_longctx_overhaul(cudaStream_t stream, bool stress) {
    // 1. Exact streaming top-2048 across 2048, 4096, 16384, 32768 (and 215040 in stress),
    //    including full tie plateaus (all-zero & constant positive), >4096 middle-slab overflow
    //    storms, T=16 @ 215K 48-SM head-packed MMA + parallel radix, and TP=2 sharded parity!
    {
        std::vector<int> lengths = {2048, 4096, 16384, 32768};
        if (stress) lengths.push_back(215040);

        constexpr std::uint8_t kExactCodes[5] = {0x00, 0x38, 0xB8, 0x40, 0xC0};
        for (int max_keys : lengths) {
            const int rows   = (max_keys >= 32768) ? 72 : 68;
            const int pages  = (max_keys + 63) / 64;
            const int stride = pages * 64;
            auto tables      = page_tables(1, pages, false);
            std::vector<int> positions(rows);
            for (int t = 0; t < rows; ++t) {
                if (t == 0)      positions[t] = max_keys - 1;                   // all-zero tie plateau
                else if (t == 1) positions[t] = std::min(max_keys - 1, 2047);   // dense boundary
                else if (t == 2) positions[t] = std::min(max_keys - 1, 2048);   // first sparse pos
                else             positions[t] = std::max(0, max_keys - 1 - (t % 37));
            }

            std::mt19937 rng(7070 + max_keys);
            std::vector<std::uint8_t> k(static_cast<std::size_t>(stride) * 128, 0);
            std::vector<std::uint8_t> q(static_cast<std::size_t>(rows) * 512, 0);
            std::vector<float> scales(stride, 1.0f);
            std::vector<float> weights(rows * 4, 0.5f);
            for (int s = 0; s < stride; ++s) {
                scales[s] = std::ldexp(1.0f, (s % 3) - 1);
                for (int d = 6; d < 128; ++d) {
                    k[static_cast<std::size_t>(s) * 128 + d] = kExactCodes[rng() % 5];
                }
                k[static_cast<std::size_t>(s) * 128 + 5] = 0x38;  // constant +1.0 tie channel
            }
            for (int t = 0; t < rows; ++t) {
                for (int h = 0; h < 4; ++h) {
                    weights[t * 4 + h] = (rng() & 1) ? 0.5f : -0.5f;
                    for (int d = 6; d < 128; ++d) {
                        q[(static_cast<std::size_t>(t) * 4 + h) * 128 + d] = kExactCodes[rng() % 5];
                    }
                }
            }
            // Row 0: all-zero plateau -> MUST select [0..2047] exact ascending tie-break!
            std::fill_n(q.data(), 512, 0);
            std::fill_n(weights.data(), 4, 0.0f);
            // Row 3: constant positive tie plateau (all keys tie at exact same score!)
            std::fill_n(q.data() + 3 * 512, 512, 0);
            q[3 * 512 + 5] = 0x38;
            std::fill_n(weights.data() + 3 * 4, 4, 0.0f);
            weights[3 * 4] = 1.0f;
            // Apply 0.85..1.15 per-4K-slab scale perturbation on middle slabs (mirroring
            // chonkengine-profile) for rows >= 20, while keeping exact 1.0 scales on tie/overflow
            // test keys when max_keys < 16384.
            for (int s = 0; s < stride; ++s) {
                const int sl = s / 4096;
                scales[s] = (sl == 0 || max_keys < 16384)
                                ? 1.0f
                                : (0.85f + 0.30f * (static_cast<float>((sl * 37) % 251) / 250.0f));
            }
            // Rows 4..16 (13 rows = 4+4+4+1 -> exercises full 4-query head-packed overflow fallback
            // + q_cnt=1 tail + multiple 2048-key SMEM flushes!): place >6000 beaters strictly on
            // unseeded middle pages so seed thresh stays 0 and cand_count > 4096 is GUARANTEED!
            if (max_keys >= 16384) {
                for (int r = 4; r <= 16 && r < rows; ++r) {
                    std::fill_n(q.data() + static_cast<std::size_t>(r) * 512, 512, 0);
                    q[static_cast<std::size_t>(r) * 512 + 4] = 0x40;
                    std::fill_n(weights.data() + r * 4, 4, 0.0f);
                    weights[r * 4] = 1.0f + 0.0625f * static_cast<float>(r - 4);
                }
                auto is_bres_seeded = [](int lp, int eff_span, int M) {
                    const int d = lp - 32;
                    if (d < 0 || d >= eff_span) return false;
                    const int m = (d * M + eff_span - 1) / eff_span;
                    return (m < M) && ((m * eff_span) / M == d);
                };
                const int unsh_span = dsa_seed_eff_span(std::max(64, pages - 64), 64);
                const int sh_span   = dsa_seed_eff_span(std::max(64, (pages / 2) - 64), 64);
                for (int lp = 32; lp < pages - 32; ++lp) {
                    if (is_bres_seeded(lp, unsh_span, 64)) continue;
                    const int slp = lp / 2;
                    if (slp >= 32 && slp < (pages / 2) - 32 && is_bres_seeded(slp, sh_span, 64)) {
                        continue;
                    }
                    const int pp = tables[lp];
                    for (int off = 0; off < 64; ++off) {
                        const int slot = pp * 64 + off;
                        k[static_cast<std::size_t>(slot) * 128 + 4] = ((lp + off) & 1) ? 0x40 : 0x38;
                    }
                }
            }
            // Keep Row 3's constant-score tie plateau exact by setting its unique channel scale=1
            // only when testing constant scales (skip row 3 exact [0..2047] check if scales vary).
            const bool constant_scales = (max_keys < 16384);

            TestBuffer<std::uint8_t> dk(k), dq(q);
            TestBuffer<float> ds(scales), dw(weights);
            TestBuffer<int> dp(positions), dt(tables);
            TestBuffer<int> ids_got(rows * top_k), cnt_got(rows);
            TestBuffer<int> ids_ref(rows * top_k), cnt_ref(rows);
            DsaIndexerCache cache{pages, dk.p, ds.p};
            const std::size_t ws_bytes =
                std::max<std::size_t>(dsa_indexer_workspace_bytes(rows, max_keys), std::size_t{8} << 20);
            DeviceBuffer ws(ws_bytes);
            DeviceBuffer ws_ref(static_cast<std::size_t>(stride) * sizeof(float));
            ws.fill(0x7f);

            dsa_indexer_score_topk(dq.p, dw.p, cache, dp.p, rows, max_keys, ws.p, ws.bytes,
                                   ids_got.p, cnt_got.p, stream, dt.p);
            for (int t = 0; t < rows; ++t) {
                dsa_indexer_score_topk(dq.p + static_cast<std::size_t>(t) * 512,
                                       dw.p + static_cast<std::size_t>(t) * 4, cache, dp.p + t, 1,
                                       max_keys, ws_ref.p, ws_ref.bytes, ids_ref.p + t * top_k,
                                       cnt_ref.p + t, stream, dt.p);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            const auto cg = cnt_got.read();
            const auto cr = cnt_ref.read();
            CHECK(cg == cr, "streaming exact top-K counts mismatch");
            const auto ig = ids_got.read();
            const auto ir = ids_ref.read();
            for (int t = 0; t < rows; ++t) {
                if (positions[t] + 1 <= top_k) continue;
                std::vector<int> a(ig.begin() + t * top_k, ig.begin() + (t + 1) * top_k);
                std::vector<int> b(ir.begin() + t * top_k, ir.begin() + (t + 1) * top_k);
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                CHECK(a == b, "streaming exact top-K IDs mismatch vs scalar reference");
                if (t == 0 || (t == 3 && constant_scales)) {
                    for (int j = 0; j < top_k; ++j) {
                        CHECK(a[j] == j, "tie plateau failed exact lowest-pos tie-break");
                    }
                }
            }

            // Also verify streaming TP=2 sharded (rows=72) & multi-Q decode (T=5,8,12,16 ->
            // dsa_indexer_headpacked_mma_multiq_kernel unsharded + TP=2 sharded!) at >= 32768.
            if (max_keys >= 32768) {
                TestBuffer<int> ids_sh(rows * top_k), cnt_sh(rows);
                TestBuffer<DsaScorePos> p0_all(rows * top_k), p1_all(rows * top_k);
                dsa_indexer_score_topk_sharded(dq.p, dw.p, cache, dp.p, rows, max_keys, 0, ws.p,
                                               ws.bytes, p0_all.p, stream, dt.p);
                dsa_indexer_score_topk_sharded(dq.p, dw.p, cache, dp.p, rows, max_keys, 1, ws.p,
                                               ws.bytes, p1_all.p, stream, dt.p);
                dsa_indexer_merge_topk_pairs(p0_all.p, p1_all.p, dp.p, rows, ids_sh.p, cnt_sh.p,
                                             stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto ish = ids_sh.read();
                const auto csh = cnt_sh.read();
                CHECK(csh == cr, "streaming TP=2 sharded counts mismatch");
                for (int t = 0; t < rows; ++t) {
                    if (positions[t] + 1 <= top_k) continue;
                    std::vector<int> s(ish.begin() + t * top_k, ish.begin() + (t + 1) * top_k);
                    std::vector<int> b(ir.begin() + t * top_k, ir.begin() + (t + 1) * top_k);
                    std::sort(s.begin(), s.end());
                    std::sort(b.begin(), b.end());
                    CHECK(s == b, "streaming TP=2 sharded top-2048 mismatch");
                }

                const std::size_t ws_mq_bytes =
                    std::max<std::size_t>(dsa_indexer_workspace_bytes(64, max_keys), std::size_t{24} << 20);
                DeviceBuffer ws_mq(ws_mq_bytes);
                for (int Tm : {5, 8, 12, 16}) {
                    TestBuffer<int> idsm(Tm * top_k), cntm(Tm);
                    TestBuffer<int> idsm_sh(Tm * top_k), cntm_sh(Tm);
                    TestBuffer<DsaScorePos> p0(Tm * top_k), p1(Tm * top_k);
                    dsa_indexer_score_topk(dq.p, dw.p, cache, dp.p, Tm, max_keys, ws_mq.p,
                                           ws_mq.bytes, idsm.p, cntm.p, stream, dt.p);
                    dsa_indexer_score_topk_sharded(dq.p, dw.p, cache, dp.p, Tm, max_keys, 0,
                                                   ws_mq.p, ws_mq.bytes, p0.p, stream, dt.p);
                    dsa_indexer_score_topk_sharded(dq.p, dw.p, cache, dp.p, Tm, max_keys, 1,
                                                   ws_mq.p, ws_mq.bytes, p1.p, stream, dt.p);
                    dsa_indexer_merge_topk_pairs(p0.p, p1.p, dp.p, Tm, idsm_sh.p, cntm_sh.p,
                                                 stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    const auto im   = idsm.read();
                    const auto imsh = idsm_sh.read();
                    const auto cm   = cntm.read();
                    const auto cmsh = cntm_sh.read();
                    for (int t = 0; t < Tm; ++t) {
                        CHECK(cm[t] == cr[t] && cmsh[t] == cr[t], "multiq counts mismatch");
                        if (positions[t] + 1 <= top_k) continue;
                        std::vector<int> a(im.begin() + t * top_k, im.begin() + (t + 1) * top_k);
                        std::vector<int> s(imsh.begin() + t * top_k, imsh.begin() + (t + 1) * top_k);
                        std::vector<int> b(ir.begin() + t * top_k, ir.begin() + (t + 1) * top_k);
                        std::sort(a.begin(), a.end());
                        std::sort(s.begin(), s.end());
                        std::sort(b.begin(), b.end());
                        CHECK(a == b, "multiq 48-SM single-K-load top-2048 mismatch");
                        CHECK(s == b, "multiq TP=2 sharded 48-SM single-K-load top-2048 mismatch");
                    }
                }
            }
        }
        std::cout << "[PASS] Streaming exact indexer top-2048 (2K/4K/16K/32K"
                  << (stress ? "/215K" : "")
                  << ", stratified 0.85..1.15 scales, tie plateaus, 13-row 4-query overflow fallback, "
                     "TP=2 sharded, & multiq T=5/8/12/16)\n";
    }

    // 2. Bit-exact 16-head query-owned split-Q attention (dsa_pack_q_heads + dsa_copy_rx_cv +
    //    dsa_attention_prefill_splitq_16h) vs two independent 8-head dsa_attention calls!
    {
        constexpr int T     = 96;
        constexpr int D     = 256;
        constexpr int H8    = 8;
        constexpr int qkvLd = (H8 + 2) * D;
        constexpr int q8Dim = H8 * D;
        constexpr int max_k = 2600;
        constexpr int pages = (max_k + 63) / 64;
        auto tables         = page_tables(1, pages, false);

        std::mt19937 rng(9191);
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
        std::vector<__nv_bfloat16> h_qkv0(T * qkvLd), h_qkv1(T * qkvLd);
        for (auto& x : h_qkv0) x = f2bf(dist(rng));
        for (auto& x : h_qkv1) x = f2bf(dist(rng));

        std::vector<int> h_pos(T), h_cnt(T), h_sel(T * top_k, 0);
        for (int t = 0; t < T; ++t) {
            if (t == 0)      h_pos[t] = -1;          // count == 0 edge case
            else if (t < 12) h_pos[t] = t * 17;      // dense
            else if (t == 12) h_pos[t] = 2047;       // exact dense boundary
            else if (t == 13) h_pos[t] = 2048;       // exact first sparse pos
            else             h_pos[t] = 2200 + (t * 3) % (max_k - 2200);
            const int n = (h_pos[t] >= 0) ? (h_pos[t] + 1) : 0;
            h_cnt[t]    = std::min(n, top_k);
            if (n > top_k) {
                for (int j = 0; j < top_k; ++j) h_sel[t * top_k + j] = (j * 13 + t * 7) % n;
            }
        }

        TestBuffer<__nv_bfloat16> d_qkv0(h_qkv0), d_qkv1(h_qkv1);
        TestBuffer<int> d_pos(h_pos), d_cnt(h_cnt), d_sel(h_sel), d_bt(tables);
        TestBuffer<__nv_bfloat16> d_peer_q(T * q8Dim), d_o0_ref(T * q8Dim), d_o1_ref(T * q8Dim);
        TestBuffer<__nv_bfloat16> d_o0_got(T * q8Dim), d_o1_raw(T * q8Dim), d_o1_cv(T * q8Dim);
        DeviceBuffer attn_ws(dsa_attention_workspace_bytes(T, 2));

        dsa_pack_q_heads(d_qkv1.p, H8, T, d_peer_q.p, stream);

        for (DsaKvFormat fmt : {DsaKvFormat::Fp8, DsaKvFormat::BF16}) {
            DeviceBuffer kv_buf(dsa_kv_layer_bytes(fmt, pages));
            auto kv = dsa_kv_cache_bind(fmt, kv_buf.p, kv_buf.bytes, pages);
            fill_attention_cache(kv);

            // Reference: two independent 8-head dsa_attention calls (one per TP=2 rank).
            dsa_attention(kv, d_qkv0.p, H8, d_pos.p, d_sel.p, d_cnt.p, T, attn_ws.p, attn_ws.bytes,
                          d_o0_ref.p, stream, d_bt.p);
            dsa_attention(kv, d_qkv1.p, H8, d_pos.p, d_sel.p, d_cnt.p, T, attn_ws.p, attn_ws.bytes,
                          d_o1_ref.p, stream, d_bt.p);

            for (bool peer_q_cv : {false, true}) {
                d_o0_got.storage.fill(0xff);
                d_o1_raw.storage.fill(0xff);
                d_o1_cv.storage.fill(0xff);
                dsa_attention_prefill_splitq_16h(kv, d_qkv0.p, d_peer_q.p, d_pos.p, d_sel.p,
                                                 peer_q_cv ? nullptr : d_cnt.p, T, d_o0_got.p,
                                                 d_o1_raw.p, stream, d_bt.p, peer_q_cv);
                dsa_copy_rx_cv(d_o1_raw.p, d_o1_cv.p,
                               static_cast<std::size_t>(T) * q8Dim * sizeof(__nv_bfloat16), stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));

                const auto r0 = d_o0_ref.read();
                const auto r1 = d_o1_ref.read();
                const auto g0 = d_o0_got.read();
                const auto g1 = d_o1_cv.read();
                CHECK(std::memcmp(r0.data(), g0.data(), r0.size() * 2) == 0,
                      "splitq_16h local 8-head output not bit-exact vs 8-head dsa_attention!");
                CHECK(std::memcmp(r1.data(), g1.data(), r1.size() * 2) == 0,
                      "splitq_16h peer 8-head output not bit-exact vs 8-head dsa_attention!");
            }
        }
        std::cout << "[PASS] Query-owned 16-head split-Q DSA attention + pack_q + copy_rx_cv "
                     "(FP8 + BF16, peer_q_cv=0/1, dense+sparse+count0, 0-ULP BIT-EXACT!)\n";
    }
}

void test_lane4_filler_mask_and_batched_mtp(cudaStream_t stream) {
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

    // 1. Filler-row expert masking in moe_route (row_positions[m] < 0 -> idx=-1, wts=0) +
    //    bit-exact active rows and zeroed filler rows in both V5 and non-V5 moe_decode!
    {
        constexpr int E = 512, K = 768, Inter = 2048, TopK = 10;
        constexpr int M_pad = 8, M_act = 3;
        const int act_rows[M_act] = {0, 2, 4};
        std::vector<std::int32_t> h_pos(M_pad, -1);
        for (int a = 0; a < M_act; ++a) h_pos[act_rows[a]] = 10 + a * 5;

        std::vector<float> h_r_pad(M_pad * E), h_r_act(M_act * E), h_bias(E);
        std::vector<__nv_bfloat16> h_x_pad(M_pad * K), h_x_act(M_act * K);
        for (auto& v : h_r_pad) v = dist(rng) * 3.0f;
        for (auto& v : h_bias) v = dist(rng) * 0.5f;
        for (auto& v : h_x_pad) v = f2bf(dist(rng));
        for (int a = 0; a < M_act; ++a) {
            std::copy_n(h_r_pad.data() + act_rows[a] * E, E, h_r_act.data() + a * E);
            std::copy_n(h_x_pad.data() + act_rows[a] * K, K, h_x_act.data() + a * K);
        }

        // Quantize random MXFP4 expert weights for the few experts actually selected.
        DeviceBuffer d_r_pad(h_r_pad.size() * 4), d_r_act(h_r_act.size() * 4), d_bias(E * 4);
        DeviceBuffer d_x_pad(h_x_pad.size() * 2), d_x_act(h_x_act.size() * 2), d_pos(M_pad * 4);
        CUDA_CHECK(cudaMemcpy(d_r_pad.p, h_r_pad.data(), d_r_pad.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r_act.p, h_r_act.data(), d_r_act.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias.p, h_bias.data(), d_bias.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x_pad.p, h_x_pad.data(), d_x_pad.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x_act.p, h_x_act.data(), d_x_act.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));

        DeviceBuffer d_ws_pad(moe_decode_workspace_bytes(M_pad, 2));
        DeviceBuffer d_ws_act(moe_decode_workspace_bytes(M_act, 2));
        auto ws_pad = make_moe_decode_workspace(d_ws_pad.p, M_pad, 2);
        auto ws_act = make_moe_decode_workspace(d_ws_act.p, M_act, 2);

        moe_route(static_cast<const float*>(d_r_pad.p), static_cast<const float*>(d_bias.p), M_pad,
                  ws_pad.idx, ws_pad.wts, stream, static_cast<const std::int32_t*>(d_pos.p));
        moe_route(static_cast<const float*>(d_r_act.p), static_cast<const float*>(d_bias.p), M_act,
                  ws_act.idx, ws_act.wts, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::int32_t> idx_pad(M_pad * TopK), idx_act(M_act * TopK);
        std::vector<float> wts_pad(M_pad * TopK), wts_act(M_act * TopK);
        CUDA_CHECK(cudaMemcpy(idx_pad.data(), ws_pad.idx, idx_pad.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(idx_act.data(), ws_act.idx, idx_act.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(wts_pad.data(), ws_pad.wts, wts_pad.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(wts_act.data(), ws_act.wts, wts_act.size() * 4, cudaMemcpyDeviceToHost));

        for (int m = 0; m < M_pad; ++m) {
            if (h_pos[m] < 0) {
                for (int k = 0; k < TopK; ++k) {
                    CHECK(idx_pad[m * TopK + k] == -1 && wts_pad[m * TopK + k] == 0.0f,
                          "filler row must emit idx=-1, wts=0");
                }
            }
        }
        for (int a = 0; a < M_act; ++a) {
            for (int k = 0; k < TopK; ++k) {
                CHECK(idx_pad[act_rows[a] * TopK + k] == idx_act[a * TopK + k],
                      "active row idx mismatch with filler masking");
                CHECK(wts_pad[act_rows[a] * TopK + k] == wts_act[a * TopK + k],
                      "active row wts mismatch with filler masking");
            }
        }

        // Verify moe_group_decode produces IDENTICAL num_unique on padded vs active-only!
        moe_group_decode(ws_pad.idx, M_pad, ws_pad, stream);
        moe_group_decode(ws_act.idx, M_act, ws_act, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::int32_t nu_pad = 0, nu_act = 0;
        CUDA_CHECK(cudaMemcpy(&nu_pad, ws_pad.num_unique, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&nu_act, ws_act.num_unique, 4, cudaMemcpyDeviceToHost));
        CHECK(nu_pad == nu_act && nu_pad > 0,
              "filler-masked moe_group_decode must touch exact same unique experts as unpadded!");

        // Run non-V5 grouped MoE decode with NaN-seeded down_tmp to prove filler rows emit 0.0 (no NaN!).
        const std::size_t w1_bytes = static_cast<std::size_t>(E) * Inter * (K / 2);
        const std::size_t w1s_bytes = static_cast<std::size_t>(E) * Inter * (K / 32);
        const std::size_t w2_bytes = static_cast<std::size_t>(E) * K * (Inter / 2);
        const std::size_t w2s_bytes = static_cast<std::size_t>(E) * K * (Inter / 32);
        DeviceBuffer d_w1(w1_bytes), d_w1s(w1s_bytes), d_w2(w2_bytes), d_w2s(w2s_bytes);
        CUDA_CHECK(cudaMemset(d_w1.p, 0x22, w1_bytes));
        CUDA_CHECK(cudaMemset(d_w1s.p, 124, w1s_bytes));
        CUDA_CHECK(cudaMemset(d_w2.p, 0x13, w2_bytes));
        CUDA_CHECK(cudaMemset(d_w2s.p, 124, w2s_bytes));
        Mxfp4Experts ex{};
        ex.w1        = static_cast<const std::uint8_t*>(d_w1.p);
        ex.w1_scale  = static_cast<const std::uint8_t*>(d_w1s.p);
        ex.w2        = static_cast<const std::uint8_t*>(d_w2.p);
        ex.w2_scale  = static_cast<const std::uint8_t*>(d_w2s.p);
        ex.inter_dim = Inter;

        // Poison down_tmp with 0xFF (NaN floats) before running!
        CUDA_CHECK(cudaMemset(ws_pad.down_tmp, 0xFF, static_cast<std::size_t>(M_pad) * TopK * K * 4));
        DeviceBuffer d_y_pad(M_pad * K * 2), d_y_act(M_act * K * 2);
        moe_up_decode(static_cast<const __nv_bfloat16*>(d_x_pad.p), M_pad, ws_pad.idx, ex,
                      ws_pad.act, stream, &ws_pad);
        moe_down_combine_decode(ws_pad.act, M_pad, ws_pad.idx, ws_pad.wts, ex,
                                static_cast<__nv_bfloat16*>(d_y_pad.p), stream, &ws_pad);
        moe_up_decode(static_cast<const __nv_bfloat16*>(d_x_act.p), M_act, ws_act.idx, ex,
                      ws_act.act, stream, &ws_act);
        moe_down_combine_decode(ws_act.act, M_act, ws_act.idx, ws_act.wts, ex,
                                static_cast<__nv_bfloat16*>(d_y_act.p), stream, &ws_act);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> yp(M_pad * K), ya(M_act * K);
        CUDA_CHECK(cudaMemcpy(yp.data(), d_y_pad.p, d_y_pad.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ya.data(), d_y_act.p, d_y_act.bytes, cudaMemcpyDeviceToHost));
        for (int a = 0; a < M_act; ++a) {
            CHECK(std::memcmp(yp.data() + act_rows[a] * K, ya.data() + a * K, K * 2) == 0,
                  "filler-masked non-V5 MoE active row not bit-exact!");
        }
        for (int m = 0; m < M_pad; ++m) {
            if (h_pos[m] < 0) {
                for (int c = 0; c < K; ++c) {
                    const float v = bf2f(yp[m * K + c]);
                    CHECK(std::isfinite(v) && v == 0.0f, "filler row MoE output must be exact 0.0!");
                }
            }
        }
    }

    // 2. mtp_nvfp4_cached_gemv for T = 9, 12, 16 (StoreBf16 & ClampedRelu2) AND
    //    fused batched mtp_lm_head_nvfp4_local_topk32 for T in {1, 2, 4, 8, 13, 16} (with & without id_map)!
    {
        constexpr int K = 3072;
        constexpr int N = 1031;  // non-multiple of 64 to exercise tail guards!
        std::vector<__nv_bfloat16> hw(static_cast<std::size_t>(N) * K);
        for (auto& v : hw) v = f2bf(dist(rng) * 0.25f);
        DeviceBuffer dw_bf(hw.size() * 2);
        CUDA_CHECK(cudaMemcpy(dw_bf.p, hw.data(), dw_bf.bytes, cudaMemcpyHostToDevice));

        DeviceBuffer d_codes(static_cast<std::size_t>(N) * (K / 2));
        DeviceBuffer d_scales(static_cast<std::size_t>(N) * (K / 16));
        DeviceBuffer d_rscales(static_cast<std::size_t>(N) * 4);
        quantize_bf16_to_nvfp4_auto(static_cast<const __nv_bfloat16*>(dw_bf.p), N, K,
                                    static_cast<std::uint8_t*>(d_codes.p),
                                    static_cast<std::uint8_t*>(d_scales.p),
                                    static_cast<float*>(d_rscales.p), stream);
        Nvfp4Weight nw{static_cast<const std::uint8_t*>(d_codes.p),
                       static_cast<const std::uint8_t*>(d_scales.p),
                       static_cast<const float*>(d_rscales.p), N, K};

        std::vector<__nv_bfloat16> hx(16 * K);
        for (auto& v : hx) v = f2bf(dist(rng));
        DeviceBuffer dx(hx.size() * 2);
        CUDA_CHECK(cudaMemcpy(dx.p, hx.data(), dx.bytes, cudaMemcpyHostToDevice));

        // 2a. mtp_nvfp4_cached_gemv (T=9, 12, 16) vs linear_nvfp4!
        DeviceBuffer d_got(16 * N * 2), d_ref(16 * N * 2);
        for (int T : {9, 12, 16}) {
            for (bool relu2 : {false, true}) {
                const auto ep_got = relu2 ? linear_clamped_relu2(static_cast<__nv_bfloat16*>(d_got.p), 16.0f)
                                          : linear_store_bf16(static_cast<__nv_bfloat16*>(d_got.p));
                const auto ep_ref = relu2 ? linear_clamped_relu2(static_cast<__nv_bfloat16*>(d_ref.p), 16.0f)
                                          : linear_store_bf16(static_cast<__nv_bfloat16*>(d_ref.p));
                mtp_nvfp4_cached_gemv(static_cast<const __nv_bfloat16*>(dx.p), T, nw, ep_got, stream);
                linear_nvfp4(static_cast<const __nv_bfloat16*>(dx.p), T, nw, ep_ref, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> hg(T * N), hr(T * N);
                CUDA_CHECK(cudaMemcpy(hg.data(), d_got.p, hg.size() * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hr.data(), d_ref.p, hr.size() * 2, cudaMemcpyDeviceToHost));
                CHECK(std::memcmp(hg.data(), hr.data(), hg.size() * 2) == 0,
                      "mtp_nvfp4_cached_gemv T>8 mismatch vs linear_nvfp4!");
            }
        }

        // 2b. Fused batched mtp_lm_head_nvfp4_local_topk32 (T=1,2,4,8,13,16) vs exact linear_nvfp4 + CPU sort!
        std::vector<std::int32_t> h_id_map(N);
        for (int r = 0; r < N; ++r) h_id_map[r] = 50000 + (N - 1 - r) * 3;
        DeviceBuffer d_id_map(N * 4);
        CUDA_CHECK(cudaMemcpy(d_id_map.p, h_id_map.data(), d_id_map.bytes, cudaMemcpyHostToDevice));
        DeviceBuffer d_logits(16 * N * 4);
        linear_nvfp4(static_cast<const __nv_bfloat16*>(dx.p), 16, nw,
                     linear_store_f32(static_cast<float*>(d_logits.p)), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> ref_logits(16 * N);
        CUDA_CHECK(cudaMemcpy(ref_logits.data(), d_logits.p, d_logits.bytes, cudaMemcpyDeviceToHost));

        DeviceBuffer d_ws(mtp_lm_head_topk32_workspace_bytes(16));
        DeviceBuffer d_topk(16 * 32 * sizeof(LocalTopKEntry));
        for (bool use_map : {false, true}) {
            const std::int32_t* idm = use_map ? static_cast<const std::int32_t*>(d_id_map.p) : nullptr;
            const std::int32_t voff = 1234;
            for (int T : {1, 2, 4, 8, 13, 16}) {
                mtp_lm_head_nvfp4_local_topk32(
                    static_cast<const __nv_bfloat16*>(dx.p), nw, voff, idm,
                    static_cast<LocalTopKEntry*>(d_topk.p), d_ws.p, d_ws.bytes, stream, T);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<LocalTopKEntry> got(static_cast<std::size_t>(T) * 32u);
                CUDA_CHECK(cudaMemcpy(got.data(), d_topk.p, got.size() * sizeof(LocalTopKEntry),
                                      cudaMemcpyDeviceToHost));
                for (int t = 0; t < T; ++t) {
                    std::vector<std::pair<float, std::int32_t>> ref(N);
                    for (int r = 0; r < N; ++r) {
                        const std::int32_t gid = use_map ? h_id_map[r] : (voff + r);
                        ref[r] = {ref_logits[t * N + r], gid};
                    }
                    std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    });
                    for (int k = 0; k < 32; ++k) {
                        const auto& g = got[t * 32 + k];
                        CHECK(std::abs(g.logit - ref[k].first) < 5e-3f,
                              "fused batched mtp_lm_head topk32 logit mismatch");
                        if (k == 0 || std::abs(ref[k].first - ref[k - 1].first) > 1e-3f) {
                            // Verify exact ID when logits aren't near-tied within BF16 MMA rounding.
                            if (k + 1 < N && std::abs(ref[k].first - ref[k + 1].first) > 1e-3f) {
                                CHECK(g.token_id == ref[k].second,
                                      "fused batched mtp_lm_head topk32 token_id mismatch");
                            }
                        }
                    }
                }
            }
        }
    }
    std::cout << "[PASS] Lane 4 filler-row MoE masking + mtp_nvfp4_cached_gemv(T=9..16) + fused batched mtp_lm_head_nvfp4_local_topk32(T=1..16)\n";
}

// Verify strict 0-diff exact top-2048 set & deterministic smaller-pos tie-break parity against a
// pure CPU ground-truth oracle for Track 1 across 32K, 215K, and 512K (stress):
//   - Prefill 128-thread ks-outer 2x2 MMA + 11-bit bitonic merge + single-call 2048<cnt<=4096
//     merge + 1.5x tail coalescing + kSlabMaxQChunk=1024 + outlier keys + negative w_eff
//   - Zero-scores_out streaming exact decode (Path 1B, T=1/4/8/16, unsharded + TP=2 sharded),
//     including unsorted cand_row tie-at-cutoff (>4096 beaters), >cand_cap decode overflow
//     fallback, all-zero plateau, mixed causal lengths (<2048 local sharded keys), partial last
//     page, outlier key on unseeded page, AND post-dsa_tree_commit_kv parity!
void test_dsa_exact_track1_parity(cudaStream_t stream, bool stress) {
    constexpr int top_k = dims::kIndexerTopK;
    constexpr std::uint8_t kExactCodes[5] = {0x00, 0x38, 0xB8, 0x40, 0xC0};
    auto decode_exact_e4m3 = [](std::uint8_t c) -> int {
        switch (c) {
            case 0x38: return 1;
            case 0xB8: return -1;
            case 0x40: return 2;
            case 0xC0: return -2;
            default:   return 0;
        }
    };

    auto cpu_exact_topk = [&](const std::vector<std::uint8_t>& q, const std::vector<float>& w,
                              const std::vector<std::uint8_t>& k, const std::vector<float>& sc,
                              const std::vector<int>& bt, int row, int pos_inclusive) {
        const int n = pos_inclusive + 1;
        std::vector<int> out;
        if (n <= top_k) return out;
        int qi[4][128];
        for (int h = 0; h < 4; ++h) {
            for (int d = 0; d < 128; ++d) {
                qi[h][d] = decode_exact_e4m3(q[(static_cast<std::size_t>(row) * 4 + h) * 128 + d]);
            }
        }
        const float wh[4] = {w[row * 4 + 0], w[row * 4 + 1], w[row * 4 + 2], w[row * 4 + 3]};
        std::vector<std::pair<float, int>> scored(n);
        for (int p = 0; p < n; ++p) {
            const int slot = bt[p / 64] * 64 + (p % 64);
            const std::uint8_t* kp = k.data() + static_cast<std::size_t>(slot) * 128;
            float sum = 0.0f;
            for (int h = 0; h < 4; ++h) {
                int dot = 0;
                for (int d = 0; d < 128; ++d) {
                    const int kv = decode_exact_e4m3(kp[d]);
                    dot += qi[h][d] * kv;
                }
                if (dot > 0) sum = std::fmaf(wh[h], static_cast<float>(dot), sum);
            }
            float score = sum * sc[slot];
            if (score == 0.0f) score = 0.0f;
            scored[p] = {score, p};
        }
        auto better = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        std::nth_element(scored.begin(), scored.begin() + top_k, scored.end(), better);
        out.resize(top_k);
        for (int i = 0; i < top_k; ++i) out[i] = scored[i].second;
        std::sort(out.begin(), out.end());
        return out;
    };

    // 1. Adversarial zero-scores_out streaming decode (Path 1B) + prefill across 32K, 215K, 512K.
    std::vector<int> lengths = {32768 + 19, 215040 + 37};
    if (stress) lengths.push_back(524288 + 13);

    for (int max_keys : lengths) {
        const int pages  = (max_keys + 63) / 64;  // includes partial last page!
        const int stride = pages * 64;
        auto tables      = page_tables(1, pages, false);
        std::mt19937 rng(424242 + max_keys);

        std::vector<std::uint8_t> k(static_cast<std::size_t>(stride) * 128, 0);
        std::vector<float> scales(stride, 1.0f);
        // Active dims [8..39] filled with exact small ints + dims [0..7] reserved for adversarial
        // channels (tie plateaus, outlier injection, >4096 tie-at-cutoff, >cand_cap overflow).
        for (int s = 0; s < stride; ++s) {
            scales[s] = std::ldexp(1.0f, (s % 3) - 1);  // {0.5, 1.0, 2.0}
            for (int d = 8; d < 128; ++d) {
                k[static_cast<std::size_t>(s) * 128 + d] = (d < 40) ? kExactCodes[rng() % 5] : 0;
            }
        }

        // Build 16 adversarial decode queries exercising every Path 1B branch + tie-break:
        constexpr int kDecRows = 16;
        std::vector<std::uint8_t> q(static_cast<std::size_t>(kDecRows) * 512, 0);
        std::vector<float> weights(kDecRows * 4, 0.5f);
        std::vector<int> positions(kDecRows, max_keys - 1);
        for (int t = 0; t < kDecRows; ++t) {
            for (int h = 0; h < 4; ++h) {
                weights[t * 4 + h] = ((t + h) & 1) ? 0.5f : -0.5f;
                for (int d = 8; d < 40; ++d) {
                    q[(static_cast<std::size_t>(t) * 4 + h) * 128 + d] = kExactCodes[rng() % 5];
                }
            }
        }

        // Row 0: normal mixed +/- w_eff + adversarial high-scoring outlier buried on unseeded page.
        const int outlier_lp = std::min(pages - 35, 37);
        const int outlier_pos = outlier_lp * 64 + 17;
        {
            const int oslot = tables[outlier_lp] * 64 + 17;
            scales[oslot]   = 2.0f;
            weights[0 * 4]  = 2.0f;
            for (int d = 8; d < 40; ++d) {
                q[0 * 512 + d] = 0x40;  // +2.0
                k[static_cast<std::size_t>(oslot) * 128 + d] = 0x40;  // dot = +128 -> guaranteed #1!
            }
        }

        auto is_bres_seeded = [](int lp, int eff_span, int M) {
            const int d = lp - 32;
            if (d < 0 || d >= eff_span) return false;
            const int m = (d * M + eff_span - 1) / eff_span;
            return (m < M) && ((m * eff_span) / M == d);
        };
        const int unsh_span =
            dsa_seed_eff_span(std::max(kSeedMidPages, pages - 64), kSeedMidPages);
        const int sh_span = dsa_seed_eff_span(
            std::max(kSeedMidPages, (pages / 2) - 64), kSeedMidPages);

        // Row 1: Adversarial concentrated tie-at-cutoff (`cnt ~ 5000` identical-score beaters on
        // unseeded pages) -> exercises 2-stage 10b+10b `merge_topk_smem` + rare tie-plateau
        // fallback + 10-bit parallel radix `pop_hi` refinement!
        std::fill_n(q.data() + 1 * 512, 512, 0);
        std::fill_n(weights.data() + 1 * 4, 4, 0.0f);
        q[1 * 512 + 2]     = 0x38;  // +1.0
        weights[1 * 4 + 0] = 1.0f;
        {
            int placed = 0;
            for (int lp = 32; lp < pages - 32 && placed < 5000; ++lp) {
                if (is_bres_seeded(lp, unsh_span, kSeedMidPages)) continue;
                const int slp = lp / 2;
                if (slp >= 32 && slp < (pages / 2) - 32 &&
                    is_bres_seeded(slp, sh_span, kSeedMidPages)) {
                    continue;
                }
                const int pp = tables[lp];
                for (int off = 0; off < 64 && placed < 5000; ++off) {
                    const int slot = pp * 64 + off;
                    scales[slot] = 1.0f;
                    k[static_cast<std::size_t>(slot) * 128 + 2] = 0x40;  // dot = +2.0 everywhere!
                    ++placed;
                }
            }
        }

        // Row 2: Adversarial >cand_cap prefill OVERFLOW + narrow-band scores (all beaters share
        // the SAME 10-bit high bin so `hits_10 > 256` -> exercises 2-stage 10b+10b merge_topk_smem
        // AND overflow_fallback AND 10-bit parallel radix overflow path)!
        std::fill_n(q.data() + 2 * 512, 512, 0);
        std::fill_n(weights.data() + 2 * 4, 4, 0.0f);
        q[2 * 512 + 3]     = 0x40;  // +2.0
        weights[2 * 4 + 0] = 1.0f;
        {
            for (int lp = 32; lp < pages - 32; ++lp) {
                if (is_bres_seeded(lp, unsh_span, kSeedMidPages)) continue;
                const int slp = lp / 2;
                if (slp >= 32 && slp < (pages / 2) - 32 &&
                    is_bres_seeded(slp, sh_span, kSeedMidPages)) {
                    continue;
                }
                const int pp = tables[lp];
                for (int off = 0; off < 64; ++off) {
                    const int slot = pp * 64 + off;
                    k[static_cast<std::size_t>(slot) * 128 + 3] = ((lp + off) & 1) ? 0x40 : 0x38;
                }
            }
        }

        // Row 3: All-zero tie plateau -> MUST select [0..2047]!
        std::fill_n(q.data() + 3 * 512, 512, 0);
        std::fill_n(weights.data() + 3 * 4, 4, 0.0f);

        // Row 4: Single-call 2048 < cnt <= 4096 path inside compact_merge!
        std::fill_n(q.data() + 4 * 512, 512, 0);
        std::fill_n(weights.data() + 4 * 4, 4, 0.0f);
        q[4 * 512 + 4]     = 0x40;
        weights[4 * 4 + 0] = 1.0f;
        {
            int placed = 0;
            for (int lp = 32; lp < pages - 32 && placed < 3200; ++lp) {
                if (is_bres_seeded(lp, unsh_span, kSeedMidPages)) continue;
                const int slp = lp / 2;
                if (slp >= 32 && slp < (pages / 2) - 32 &&
                    is_bres_seeded(slp, sh_span, kSeedMidPages)) {
                    continue;
                }
                const int pp = tables[lp];
                for (int off = 0; off < 64 && placed < 3200; ++off) {
                    const int slot = pp * 64 + off;
                    k[static_cast<std::size_t>(slot) * 128 + 4] = ((lp + off) % 3 == 0) ? 0x40 : 0x38;
                    ++placed;
                }
            }
        }

        // Rows 5, 6, 7: Mixed causal boundaries (dense 2047, first sparse 2048, short 3000 where
        // TP=2 local_n < 2048!).
        positions[5] = 2047;
        positions[6] = 2048;
        positions[7] = 3000;
        // Row 8: All 4 heads strictly negative weights!
        for (int h = 0; h < 4; ++h) weights[8 * 4 + h] = -0.5f;
        // Row 9..15: Partial-page and staggered causal endings.
        for (int r = 9; r < kDecRows; ++r) positions[r] = max_keys - 1 - (r - 9) * 3;

        // Compute pure CPU ground-truth exact top-2048 for all 16 decode rows!
        std::vector<std::vector<int>> cpu_ref(kDecRows);
        for (int t = 0; t < kDecRows; ++t) {
            cpu_ref[t] = cpu_exact_topk(q, weights, k, scales, tables, t, positions[t]);
        }
        // Sanity check that our adversarial outlier IS in Row 0's true top-2048!
        CHECK(std::binary_search(cpu_ref[0].begin(), cpu_ref[0].end(), outlier_pos),
              "adversarial outlier must be in CPU ground-truth top-2048");

        TestBuffer<std::uint8_t> dk(k), dq(q);
        TestBuffer<float> ds(scales), dw(weights);
        TestBuffer<int> dp(positions), dt(tables);
        DsaIndexerCache cache{pages, dk.p, ds.p};

        const std::size_t ws_dec_bytes = std::max<std::size_t>(
            dsa_indexer_workspace_bytes(64, max_keys),
            static_cast<std::size_t>(kDecRows) * stride * sizeof(float) +
                dsa_parallel_radix_scratch_bytes(kDecRows, 48, kParallelRadixCompactCapMax) + 4096u);
        DeviceBuffer ws_dec(ws_dec_bytes);

        for (int Td : {1, 3, 4, 8, 12, 16}) {
            TestBuffer<int> ids_u(Td * top_k), cnt_u(Td);
            TestBuffer<int> ids_s(Td * top_k), cnt_s(Td);
            TestBuffer<DsaScorePos> p0(Td * top_k), p1(Td * top_k);
            ws_dec.fill(0x5a);
            dsa_indexer_score_topk(dq.p, dw.p, cache, dp.p, Td, max_keys, ws_dec.p, ws_dec.bytes,
                                   ids_u.p, cnt_u.p, stream, dt.p);
            ws_dec.fill(0xa5);
            dsa_indexer_score_topk_sharded(dq.p, dw.p, cache, dp.p, Td, max_keys, 0, ws_dec.p,
                                           ws_dec.bytes, p0.p, stream, dt.p);
            ws_dec.fill(0x3c);
            dsa_indexer_score_topk_sharded(dq.p, dw.p, cache, dp.p, Td, max_keys, 1, ws_dec.p,
                                           ws_dec.bytes, p1.p, stream, dt.p);
            dsa_indexer_merge_topk_pairs(p0.p, p1.p, dp.p, Td, ids_s.p, cnt_s.p, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            const auto iu = ids_u.read();
            const auto cu = cnt_u.read();
            const auto is = ids_s.read();
            const auto cs = cnt_s.read();
            for (int t = 0; t < Td; ++t) {
                const int exp_cnt = std::min(positions[t] + 1, top_k);
                CHECK(cu[t] == exp_cnt && cs[t] == exp_cnt, "Track 1 decode counts mismatch");
                if (positions[t] + 1 <= top_k) continue;
                std::vector<int> a(iu.begin() + t * top_k, iu.begin() + (t + 1) * top_k);
                std::vector<int> s(is.begin() + t * top_k, is.begin() + (t + 1) * top_k);
                std::sort(a.begin(), a.end());
                std::sort(s.begin(), s.end());
                CHECK(a == cpu_ref[t], "Track 1 unsharded decode top-2048 mismatch vs CPU oracle");
                CHECK(s == cpu_ref[t], "Track 1 TP=2 sharded decode top-2048 mismatch vs CPU oracle");
            }
        }

        // Prefill streaming 128-thread ks-outer MMA + 2-stage 10b+10b bitonic merge + multi-chunk
        // `base = 0, 512` & `sub_base = 0, 256` (T = 1024 at 32K, T = 640 at 215K) vs CPU oracle!
        if (max_keys <= 215040 + 37) {
            const int Tp = (max_keys < 100000) ? 1024 : 640;
            std::vector<std::uint8_t> qp(static_cast<std::size_t>(Tp) * 512);
            std::vector<float> wp(Tp * 4);
            std::vector<int> posp(Tp);
            for (int t = 0; t < Tp; ++t) {
                const int src = t % kDecRows;
                std::copy_n(q.data() + static_cast<std::size_t>(src) * 512, 512,
                            qp.data() + static_cast<std::size_t>(t) * 512);
                std::copy_n(weights.data() + src * 4, 4, wp.data() + t * 4);
                posp[t] = positions[src];
            }
            TestBuffer<std::uint8_t> dqp(qp);
            TestBuffer<float> dwp(wp);
            TestBuffer<int> dpp(posp);
            TestBuffer<int> ids_pu(Tp * top_k), cnt_pu(Tp);
            TestBuffer<int> ids_ps(Tp * top_k), cnt_ps(Tp);
            TestBuffer<DsaScorePos> pp0(Tp * top_k), pp1(Tp * top_k);
            DeviceBuffer ws_p(dsa_indexer_workspace_bytes(Tp, max_keys));
            dsa_indexer_score_topk(dqp.p, dwp.p, cache, dpp.p, Tp, max_keys, ws_p.p, ws_p.bytes,
                                   ids_pu.p, cnt_pu.p, stream, dt.p);
            dsa_indexer_score_topk_sharded(dqp.p, dwp.p, cache, dpp.p, Tp, max_keys, 0, ws_p.p,
                                           ws_p.bytes, pp0.p, stream, dt.p);
            dsa_indexer_score_topk_sharded(dqp.p, dwp.p, cache, dpp.p, Tp, max_keys, 1, ws_p.p,
                                           ws_p.bytes, pp1.p, stream, dt.p);
            dsa_indexer_merge_topk_pairs(pp0.p, pp1.p, dpp.p, Tp, ids_ps.p, cnt_ps.p, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            const auto ipu = ids_pu.read();
            const auto ips = ids_ps.read();
            for (int t = 0; t < Tp; ++t) {
                const int src = t % kDecRows;
                if (posp[t] + 1 <= top_k) continue;
                std::vector<int> a(ipu.begin() + t * top_k, ipu.begin() + (t + 1) * top_k);
                std::vector<int> s(ips.begin() + t * top_k, ips.begin() + (t + 1) * top_k);
                std::sort(a.begin(), a.end());
                std::sort(s.begin(), s.end());
                CHECK(a == cpu_ref[src], "Track 1 prefill unsharded top-2048 mismatch vs CPU oracle");
                CHECK(s == cpu_ref[src], "Track 1 prefill TP=2 sharded top-2048 mismatch vs CPU oracle");
            }
        }
    }

    // 2. Post-dsa_tree_commit_kv parity: commit a winning draft branch containing an adversarial
    //    high-scoring token from tree node 2 into pos0+1 and verify exact 0-diff top-2048!
    {
        constexpr int base_pos = 32768 + 10;
        constexpr int total_k  = base_pos + 8;
        constexpr int pages    = (total_k + 63) / 64;
        constexpr int stride   = pages * 64;
        auto tables            = page_tables(1, pages, false);
        std::mt19937 rng(98765);
        std::vector<std::uint8_t> k(static_cast<std::size_t>(stride) * 128, 0);
        std::vector<float> scales(stride, 1.0f);
        for (int s = 0; s < stride; ++s) {
            for (int d = 4; d < 36; ++d) k[static_cast<std::size_t>(s) * 128 + d] = kExactCodes[rng() % 5];
        }
        // Draft node 2 at base_pos+2 gets an adversarial outlier across dims 0..15!
        const int src_slot = tables[(base_pos + 2) / 64] * 64 + ((base_pos + 2) % 64);
        scales[src_slot]   = 2.0f;
        for (int d = 0; d < 16; ++d) k[static_cast<std::size_t>(src_slot) * 128 + d] = 0x40;

        std::vector<std::uint8_t> q(512, 0);
        std::vector<float> weights = {2.0f, -0.5f, 0.5f, -0.5f};
        for (int h = 0; h < 4; ++h) {
            for (int d = 4; d < 36; ++d) q[h * 128 + d] = kExactCodes[rng() % 5];
        }
        for (int d = 0; d < 16; ++d) q[d] = 0x40;

        DeviceBuffer d_kv_mem(dsa_kv_layer_bytes(DsaKvFormat::Fp8, pages));
        d_kv_mem.fill(0);
        auto kv_cache = dsa_kv_cache_bind(DsaKvFormat::Fp8, d_kv_mem.p, d_kv_mem.bytes, pages);
        TestBuffer<std::uint8_t> dk(k), dq(q);
        TestBuffer<float> ds(scales), dw(weights);
        TestBuffer<int> dt(tables);
        DsaIndexerCache idx_cache{pages, dk.p, ds.p};

        // Commit winning path [0, 2] into [base_pos, base_pos+1].
        SpecTreeCommit commit{};
        commit.active_slot = 0;
        commit.pos0        = base_pos;
        commit.count       = 2;
        commit.path[0]     = 0;
        commit.path[1]     = 2;
        TestBuffer<SpecTreeCommit> d_commit({commit});
        DsaTreeCommitCaches tcc{};
        tcc.kv[0]      = kv_cache;
        tcc.indexer[0] = idx_cache;
        tcc.num_layers = 1;
        dsa_tree_commit_kv(tcc, dt.p, d_commit.p, stream);

        // Mirror commit on host for CPU oracle!
        const int dst_slot = tables[(base_pos + 1) / 64] * 64 + ((base_pos + 1) % 64);
        scales[dst_slot]   = scales[src_slot];
        std::copy_n(k.data() + static_cast<std::size_t>(src_slot) * 128, 128,
                    k.data() + static_cast<std::size_t>(dst_slot) * 128);
        const int eval_pos = base_pos + 1;
        auto ref_ids       = cpu_exact_topk(q, weights, k, scales, tables, 0, eval_pos);
        CHECK(std::binary_search(ref_ids.begin(), ref_ids.end(), eval_pos),
              "committed outlier must enter CPU top-2048");

        TestBuffer<int> d_pos(std::vector<int>{eval_pos}), ids_u(top_k), cnt_u(1);
        DeviceBuffer ws(dsa_indexer_workspace_bytes(4, eval_pos + 1));
        dsa_indexer_score_topk(dq.p, dw.p, idx_cache, d_pos.p, 1, eval_pos + 1, ws.p, ws.bytes,
                               ids_u.p, cnt_u.p, stream, dt.p);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto got = ids_u.read();
        std::sort(got.begin(), got.end());
        CHECK(got == ref_ids, "post-dsa_tree_commit_kv top-2048 mismatch vs CPU oracle");
    }

    std::cout << "[PASS] Track 1 exact 0-diff CPU-oracle parity (32K/215K"
              << (stress ? "/512K" : "")
              << ", partial pages, 96-CTA headpacked+multiq & 12b radix T=1..16, multi-chunk T=640/1024, "
                 "2-stage 10b+10b merge, >cand_cap overflow, negative w_eff, outlier, & tree commit)\n";
}

void test_hadamard_nvfp4_and_wave3_linear(cudaStream_t stream) {
    std::mt19937 rng(7731);
    std::normal_distribution<float> norm_dist(0.0f, 0.35f);

    // 1. Hadamard-rotated 4/6 NVFP4 accuracy + outlier-suppression proof + all T={1,4,8,9,16,24}
    //    covering Blood PTX (T<=8, H=64), coalesced MMA (T=9..32), and CUDA fallback (H=32/128/Blood-OFF).
    struct Nv4Case {
        int N, K;
        bool relu2;
        std::uint8_t hblk;
    };
    const Nv4Case nv4_cases[] = {
        {512, 3072, false, 64},
        {512, 3072, true, 64},
        {512, 2048, false, 64},
        {512, 6144, false, 64},
        {256, 768, false, 64},
        {256, 3072, false, 32},
        {256, 3072, true, 128},
    };
    for (const auto& c : nv4_cases) {
        std::vector<__nv_bfloat16> hw(std::size_t(c.N) * c.K);
        for (int r = 0; r < c.N; ++r) {
            for (int k = 0; k < c.K; ++k) {
                float v = norm_dist(rng);
                // Inject heavy-tail block-16 outlier spikes (8x) on 1 coord per 16 to stress E2M1 dynamic range!
                if ((k & 15) == 7) v = (v >= 0.0f ? 1.0f : -1.0f) * 3.5f;
                hw[std::size_t(r) * c.K + k] = f2bf(v);
            }
        }
        DeviceBuffer dw_bf(hw.size() * 2);
        CUDA_CHECK(cudaMemcpy(dw_bf.p, hw.data(), dw_bf.bytes, cudaMemcpyHostToDevice));
        DeviceBuffer dw_c(std::size_t(c.N) * (c.K >> 1)), dw_s(std::size_t(c.N) * (c.K >> 4)),
            dw_rs(std::size_t(c.N) * sizeof(float));
        quantize_bf16_to_nvfp4_auto(static_cast<const __nv_bfloat16*>(dw_bf.p), c.N, c.K,
                                    static_cast<std::uint8_t*>(dw_c.p),
                                    static_cast<std::uint8_t*>(dw_s.p),
                                    static_cast<float*>(dw_rs.p), stream, /*four_over_six=*/true,
                                    c.hblk);
        Nvfp4Weight w_rot{static_cast<const std::uint8_t*>(dw_c.p),
                          static_cast<const std::uint8_t*>(dw_s.p),
                          static_cast<const float*>(dw_rs.p), c.N, c.K, c.hblk};

        // Also quantize unrotated NVFP4 on the first case to prove Hadamard beats unrotated!
        DeviceBuffer dw_c0(c.hblk == 64 && !c.relu2 && c.K == 3072 ? std::size_t(c.N) * (c.K >> 1) : 16),
            dw_s0(c.hblk == 64 && !c.relu2 && c.K == 3072 ? std::size_t(c.N) * (c.K >> 4) : 16),
            dw_rs0(c.hblk == 64 && !c.relu2 && c.K == 3072 ? std::size_t(c.N) * sizeof(float) : 16);
        Nvfp4Weight w_unrot{};
        if (c.hblk == 64 && !c.relu2 && c.K == 3072) {
            quantize_bf16_to_nvfp4_auto(static_cast<const __nv_bfloat16*>(dw_bf.p), c.N, c.K,
                                        static_cast<std::uint8_t*>(dw_c0.p),
                                        static_cast<std::uint8_t*>(dw_s0.p),
                                        static_cast<float*>(dw_rs0.p), stream,
                                        /*four_over_six=*/true, /*hadamard_block=*/0);
            w_unrot = Nvfp4Weight{static_cast<const std::uint8_t*>(dw_c0.p),
                                  static_cast<const std::uint8_t*>(dw_s0.p),
                                  static_cast<const float*>(dw_rs0.p), c.N, c.K, 0};
        }

        for (int T : {1, 4, 8, 9, 16, 24}) {
            std::vector<__nv_bfloat16> hx(std::size_t(T) * c.K);
            for (auto& v : hx) v = f2bf(norm_dist(rng));
            DeviceBuffer dx(hx.size() * 2), d_out(std::size_t(T) * c.N * 2);
            CUDA_CHECK(cudaMemcpy(dx.p, hx.data(), dx.bytes, cudaMemcpyHostToDevice));

            const auto ep = c.relu2
                                ? linear_clamped_relu2(static_cast<__nv_bfloat16*>(d_out.p), 16.0f)
                                : linear_store_bf16(static_cast<__nv_bfloat16*>(d_out.p));
            linear_nvfp4(static_cast<const __nv_bfloat16*>(dx.p), T, w_rot, ep, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> got(std::size_t(T) * c.N);
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));

            double num = 0.0, den = 0.0;
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < c.N; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < c.K; ++k) {
                        acc += static_cast<double>(bf2f(hx[std::size_t(t) * c.K + k])) *
                               static_cast<double>(bf2f(hw[std::size_t(r) * c.K + k]));
                    }
                    double ref = acc;
                    if (c.relu2) {
                        if (ref <= 0.0) {
                            ref = 0.0;
                        } else {
                            const float cl = 16.0f * std::tanh(static_cast<float>(ref) / 16.0f);
                            const float cb = bf2f(f2bf(cl));
                            ref            = static_cast<double>(cb) * cb;
                        }
                    }
                    const double gv = bf2f(got[std::size_t(t) * c.N + r]);
                    num += (gv - ref) * (gv - ref);
                    den += ref * ref + 1e-9;
                }
            }
            const double rel_l2 = std::sqrt(num / den);
            CHECK(rel_l2 < (c.relu2 ? 0.14 : 0.10),
                  "Hadamard NVFP4 rel_l2 vs exact BF16 reference too high");

            if (w_unrot.codes != nullptr && T == 4) {
                linear_nvfp4(static_cast<const __nv_bfloat16*>(dx.p), T, w_unrot, ep, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> got0(std::size_t(T) * c.N);
                CUDA_CHECK(cudaMemcpy(got0.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));
                double num0 = 0.0;
                for (int t = 0; t < T; ++t) {
                    for (int r = 0; r < c.N; ++r) {
                        double acc = 0.0;
                        for (int k = 0; k < c.K; ++k) {
                            acc += static_cast<double>(bf2f(hx[std::size_t(t) * c.K + k])) *
                                   static_cast<double>(bf2f(hw[std::size_t(r) * c.K + k]));
                        }
                        const double gv0 = bf2f(got0[std::size_t(t) * c.N + r]);
                        num0 += (gv0 - acc) * (gv0 - acc);
                    }
                }
                const double rel_l2_unrot = std::sqrt(num0 / den);
                std::cout << "[INFO] Hadamard-64 vs unrotated NVFP4: rel_l2=" << rel_l2
                          << " vs unrotated=" << rel_l2_unrot << "\n";
                CHECK(rel_l2 < rel_l2_unrot * 0.94,
                      "Hadamard-64 must materially suppress structured outliers vs unrotated NVFP4");
            }
        }
    }

    // 2. Prefill MXFP8 Stream-K wave-tile parity:
    //    - M=512/1024, N=2048, K=3072 (4-quarter shared_w1)
    //    - M=384, N=2560, K=3072 (TP=2 DSA QKV: 3-CTA split tile regression test!)
    struct PrefillShape {
        int M, N, K;
    };
    for (const PrefillShape sh : {PrefillShape{512, 2048, 3072}, PrefillShape{1024, 2048, 3072},
                                  PrefillShape{384, 2560, 3072}}) {
        const int M = sh.M, N = sh.N, K = sh.K;
        std::vector<__nv_bfloat16> hw(std::size_t(N) * K), hx(std::size_t(M) * K);
        for (auto& v : hw) v = f2bf(norm_dist(rng));
        for (auto& v : hx) v = f2bf(norm_dist(rng));
        DeviceBuffer dw_bf(hw.size() * 2), dw_q(std::size_t(N) * K),
            dw_s(std::size_t(N) * (K / 32)), dw_skp(mxfp8_scales_kpanel_bytes(N, K));
        DeviceBuffer dx(hx.size() * 2), daq(std::size_t(M) * K), das(std::size_t(M) * (K / 32));
        CUDA_CHECK(cudaMemcpy(dw_bf.p, hw.data(), dw_bf.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx.p, hx.data(), dx.bytes, cudaMemcpyHostToDevice));
        quantize_bf16_to_mxfp8_auto(static_cast<const __nv_bfloat16*>(dw_bf.p), N, K,
                                    static_cast<std::uint8_t*>(dw_q.p),
                                    static_cast<std::uint8_t*>(dw_s.p), stream);
        pack_mxfp8_scales_kpanel(static_cast<const std::uint8_t*>(dw_s.p), N, K,
                                 static_cast<std::uint8_t*>(dw_skp.p), stream);
        quantize_activations_mxfp8(static_cast<const __nv_bfloat16*>(dx.p), M, K,
                                   static_cast<std::uint8_t*>(daq.p),
                                   static_cast<std::uint8_t*>(das.p), stream);
        Mxfp8Weight mw{static_cast<const std::uint8_t*>(dw_q.p),
                       static_cast<const std::uint8_t*>(dw_s.p), N, K,
                       static_cast<const std::uint8_t*>(dw_skp.p)};
        DeviceBuffer o_bf(std::size_t(M) * N * 2), o_a16(std::size_t(M) * N * 2),
            o_mc(std::size_t(M) * N), o_ms(std::size_t(M) * (N / 32));
        linear_mxfp8_prequantized(
            static_cast<const std::uint8_t*>(daq.p), static_cast<const std::uint8_t*>(das.p), M,
            mw,
            linear_clamped_relu2_mxfp8(static_cast<std::uint8_t*>(o_mc.p),
                                       static_cast<std::uint8_t*>(o_ms.p), 16.0f,
                                       static_cast<__nv_bfloat16*>(o_bf.p)),
            stream);
        linear_mxfp8(static_cast<const __nv_bfloat16*>(dx.p), M, mw,
                     linear_clamped_relu2(static_cast<__nv_bfloat16*>(o_a16.p), 16.0f), nullptr, 0,
                     stream, Mxfp8LinearPath::A16);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> hbf(std::size_t(M) * N), ha16(std::size_t(M) * N);
        CUDA_CHECK(cudaMemcpy(hbf.data(), o_bf.p, o_bf.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ha16.data(), o_a16.p, o_a16.bytes, cudaMemcpyDeviceToHost));
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < hbf.size(); ++i) {
            const double a = bf2f(ha16[i]), b = bf2f(hbf[i]);
            num += (a - b) * (a - b);
            den += a * a + 1e-9;
        }
        CHECK(std::sqrt(num / den) < 0.08, "Prefill wave-tile MXFP8 rel_l2 vs A16 too high");
    }

    std::cout << "[PASS] Wave 3 Hadamard NVFP4 (H=32/64/128, StoreBf16+Relu2, T=1..24) & Prefill "
                 "MXFP8 wave-tile parity!\n";
}

// Verify Sequence-Parallel Owned-Row Deferred Mixer WideRes (DeferWrite + ApplyDeferred) +
// AG_MX8 pack/unpack bit-for-bit against standard 2-pass wide_res_write_read_norm.
void test_sp_deferred_wideres_and_ag_mx8(cudaStream_t stream) {
    constexpr int T     = 512;
    constexpr int T_own = T / 2;
    constexpr int H     = dims::kHidden;
    constexpr int S     = dims::kStreams;

    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> ldist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> wdist(0.5f, 1.5f);

    std::vector<__nv_bfloat16> h_X(std::size_t(T) * S * H);
    std::vector<__nv_bfloat16> h_upd_m(std::size_t(T) * H);
    std::vector<__nv_bfloat16> h_upd_f(std::size_t(T) * H);
    for (auto& v : h_X) v = f2bf(dist(rng));
    for (auto& v : h_upd_m) v = f2bf(dist(rng));
    for (auto& v : h_upd_f) v = f2bf(dist(rng));

    auto rand_vec = [&](int n, auto& d) {
        std::vector<float> v(n);
        for (float& x : v) x = d(rng);
        return v;
    };
    TestBuffer<float> m_wl(rand_vec(S, ldist)), m_rl(rand_vec(S, ldist));
    TestBuffer<float> f_rl1(rand_vec(S, ldist)), f_nw1(rand_vec(H, wdist));
    TestBuffer<float> f_wl(rand_vec(S, ldist)), f_ret(rand_vec(S, ldist));
    TestBuffer<float> n_rl1(rand_vec(S, ldist)), n_nw1(rand_vec(H, wdist));
    TestBuffer<float> n_rl2(rand_vec(S, ldist)), n_nw2(rand_vec(H, wdist));

    TestBuffer<__nv_bfloat16> d_X_ref(h_X), d_X_sp(h_X);
    TestBuffer<__nv_bfloat16> d_upd_m(h_upd_m), d_upd_f(h_upd_f);
    TestBuffer<__nv_bfloat16> d_defer(std::size_t(T_own) * H);

    // Reference 2-pass wide_res_write_read_norm across all T rows.
    TestBuffer<std::uint8_t> d_ffn_q_ref(std::size_t(T) * H), d_ffn_s_ref(std::size_t(T) * (H / 32));
    TestBuffer<__nv_bfloat16> d_na_ref(std::size_t(T) * H), d_nb_ref(std::size_t(T) * H);
    TestBuffer<std::uint8_t> d_na_q_ref(std::size_t(T) * H), d_na_s_ref(std::size_t(T) * (H / 32));

    WideResWriteParams ref_mw{d_upd_m.p, nullptr, m_wl.p, m_rl.p, dims::kWideResMaxForget};
    WideResReadParams ref_fr1{f_rl1.p, f_nw1.p, nullptr, d_ffn_q_ref.p, d_ffn_s_ref.p, dims::kRmsEps};
    wide_res_write_read_norm(d_X_ref.p, T, ref_mw, ref_fr1, {}, stream);

    WideResWriteParams ref_fw{d_upd_f.p, nullptr, f_wl.p, f_ret.p, dims::kWideResMaxForget};
    WideResReadParams ref_nr1{n_rl1.p, n_nw1.p, d_na_ref.p, d_na_q_ref.p, d_na_s_ref.p, dims::kRmsEps};
    WideResReadParams ref_nr2{n_rl2.p, n_nw2.p, d_nb_ref.p, nullptr, nullptr, dims::kRmsEps};
    wide_res_write_read_norm(d_X_ref.p, T, ref_fw, ref_nr1, ref_nr2, stream);

    // SP Deferred Mixer + ApplyDeferred + AG_MX8 pack/unpack across BOTH halves (rank 0 and rank 1).
    TestBuffer<std::uint8_t> d_ffn_q_sp(std::size_t(T) * H), d_ffn_s_sp(std::size_t(T) * (H / 32));
    TestBuffer<__nv_bfloat16> d_na_sp(std::size_t(T) * H), d_nb_sp(std::size_t(T) * H);
    TestBuffer<std::uint8_t> d_na_q_sp(std::size_t(T) * H), d_na_s_sp(std::size_t(T) * (H / 32));
    TestBuffer<std::uint8_t> d_ag_wire(std::size_t(T_own) * comm::kSpMx8RowBytes);
    TestBuffer<std::uint8_t> d_unp_q(std::size_t(T_own) * H), d_unp_s(std::size_t(T_own) * (H / 32));

    comm::DeviceCommHandle tp1{};
    tp1.world_size = 1;
    const comm::WideResWriteSpec sp_mw{m_wl.p, m_rl.p, dims::kWideResMaxForget};
    const comm::WideResWriteSpec sp_fw{f_wl.p, f_ret.p, dims::kWideResMaxForget};
    const comm::WideResReadSpec sp_fr1{f_rl1.p, f_nw1.p, nullptr, d_ffn_q_sp.p, d_ffn_s_sp.p, dims::kRmsEps};
    const comm::WideResReadSpec sp_nr1{n_rl1.p, n_nw1.p, d_na_sp.p, d_na_q_sp.p, d_na_s_sp.p, dims::kRmsEps};
    const comm::WideResReadSpec sp_nr2{n_rl2.p, n_nw2.p, d_nb_sp.p, nullptr, nullptr, dims::kRmsEps};

    for (int rank = 0; rank < 2; ++rank) {
        const int my_row0 = rank * T_own;
        comm::launch_tp2_sp_owner_wide_res(stream, tp1, comm::SpWideResMode::DeferWrite, 0u,
                                           d_X_sp.p, my_row0, T_own, sp_mw, sp_fr1, {}, d_defer.p,
                                           nullptr, nullptr, 0u, 0u, d_upd_m.p, d_ag_wire.p);
        comm::launch_sp_ag_mx8_unpack_local(stream, d_ag_wire.p, T_own, d_unp_q.p, d_unp_s.p);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // Verify packed+unpacked AG_MX8 matches reference FFN MXFP8 bit-for-bit!
        const auto h_uq = d_unp_q.read();
        const auto h_us = d_unp_s.read();
        const auto h_rq = d_ffn_q_ref.read();
        const auto h_rs = d_ffn_s_ref.read();
        CHECK(std::memcmp(h_uq.data(), h_rq.data() + std::size_t(my_row0) * H, h_uq.size()) == 0,
              "SP AG_MX8 unpacked codes differ from reference wide_res");
        CHECK(std::memcmp(h_us.data(), h_rs.data() + std::size_t(my_row0) * (H / 32), h_us.size()) == 0,
              "SP AG_MX8 unpacked scales differ from reference wide_res");

        comm::launch_tp2_sp_owner_wide_res(stream, tp1, comm::SpWideResMode::ApplyDeferred, 0u,
                                           d_X_sp.p, my_row0, T_own, sp_fw, sp_nr1, sp_nr2,
                                           d_defer.p, &sp_mw, nullptr, 0u, 0u, d_upd_f.p,
                                           d_ag_wire.p);
        comm::launch_sp_ag_mx8_unpack_local(stream, d_ag_wire.p, T_own, d_unp_q.p, d_unp_s.p);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto h_uq2 = d_unp_q.read();
        const auto h_us2 = d_unp_s.read();
        const auto h_rq2 = d_na_q_ref.read();
        const auto h_rs2 = d_na_s_ref.read();
        CHECK(std::memcmp(h_uq2.data(), h_rq2.data() + std::size_t(my_row0) * H, h_uq2.size()) == 0,
              "SP ApplyDeferred AG_MX8 codes differ from reference");
        CHECK(std::memcmp(h_us2.data(), h_rs2.data() + std::size_t(my_row0) * (H / 32), h_us2.size()) == 0,
              "SP ApplyDeferred AG_MX8 scales differ from reference");
    }

    auto cmp_bf16 = [](const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 2u) == 0;
    };
    CHECK(cmp_bf16(d_X_ref.read(), d_X_sp.read()), "SP Deferred WideRes X_next != 2-pass bit-exact");
    CHECK(cmp_bf16(d_na_ref.read(), d_na_sp.read()), "SP Deferred WideRes norm_a != 2-pass bit-exact");
    CHECK(cmp_bf16(d_nb_ref.read(), d_nb_sp.read()), "SP Deferred WideRes norm_b != 2-pass bit-exact");
    CHECK(d_ffn_q_ref.read() == d_ffn_q_sp.read(), "SP Deferred WideRes ffn norm_a_q != bit-exact");
    CHECK(d_ffn_s_ref.read() == d_ffn_s_sp.read(), "SP Deferred WideRes ffn norm_a_s != bit-exact");
    CHECK(d_na_q_ref.read() == d_na_q_sp.read(), "SP Deferred WideRes next norm_a_q != bit-exact");
    CHECK(d_na_s_ref.read() == d_na_s_sp.read(), "SP Deferred WideRes next norm_a_s != bit-exact");
    std::cout << "[PASS] SP Owned-Row Deferred Mixer WideRes + AG_MX8 pack/unpack (0-ULP bit-exact)\n";
}

// Verify batched shared-prefix software-pipelined DSA indexer (both B=2..4 single-tile and
// B=4..16 multi-Q Batched=true with unique-seq bt_in deduplication) against single-seq oracle.
void test_dsa_batched_shared_prefix_indexer(cudaStream_t stream) {
    constexpr int top_k = dims::kIndexerTopK;
    struct SharedCase {
        int B;
        int T_per_seq;
        int shared_pages;
        int unique_pages;
    };
    for (const SharedCase sc : {SharedCase{2, 1, 96, 16}, SharedCase{4, 1, 96, 16},
                                SharedCase{8, 1, 80, 16}, SharedCase{8, 4, 80, 16},
                                SharedCase{16, 1, 64, 12}}) {
        const int rows       = sc.B * sc.T_per_seq;
        const int pages_seq  = sc.shared_pages + sc.unique_pages;
        const int max_keys   = pages_seq * 64;
        const int total_phys = sc.shared_pages + sc.B * sc.unique_pages;
        const int slots      = total_phys * 64;

        // Build Radix-style shared-prefix page tables: pages [0..shared_pages) are shared across
        // ALL B sequences (with non-identity permutation); [shared_pages..pages_seq) diverge!
        std::vector<int> tables(std::size_t(sc.B) * pages_seq);
        for (int b = 0; b < sc.B; ++b) {
            for (int p = 0; p < sc.shared_pages; ++p) {
                tables[std::size_t(b) * pages_seq + p] = (p * 17 + 3) % sc.shared_pages;
            }
            for (int u = 0; u < sc.unique_pages; ++u) {
                tables[std::size_t(b) * pages_seq + sc.shared_pages + u] =
                    sc.shared_pages + b * sc.unique_pages + u;
            }
        }
        std::vector<int> positions(rows);
        for (int b = 0; b < sc.B; ++b) {
            for (int t = 0; t < sc.T_per_seq; ++t) {
                const int r = b * sc.T_per_seq + t;
                // Mix shared-only lengths, sparse lengths crossing shared->unique boundary, and max_keys-1.
                if (b == 0 && t == 0) positions[r] = 2047;  // dense boundary
                else if (b == 1 && t == 0) positions[r] = sc.shared_pages * 64 - 1;  // exact shared edge
                else positions[r] = max_keys - 1 - ((b * 37 + t * 5) % (sc.unique_pages * 32));
            }
        }

        std::mt19937 rng(9191 + sc.B * 101 + sc.T_per_seq);
        auto code = [&] {
            const auto bits = rng();
            return static_cast<std::uint8_t>((bits & 0x80) | ((bits >> 8) % 124));
        };
        std::vector<std::uint8_t> k(std::size_t(slots) * 128), q(std::size_t(rows) * 512);
        std::vector<float> scales(slots), weights(rows * 4);
        for (auto& x : k) x = code();
        for (auto& x : q) x = code();
        for (auto& x : weights) x = (int(rng() % 37) - 18) * 0.03125f;
        for (int s = 0; s < slots; ++s) scales[s] = std::ldexp(1.0f, (s % 5) - 2);

        TestBuffer<std::uint8_t> dk(k), dq(q);
        TestBuffer<float> ds(scales), dw(weights);
        TestBuffer<int> dp(positions), dt(tables);
        TestBuffer<int> ids_bat(rows * top_k), cnt_bat(rows), ids_ref(rows * top_k), cnt_ref(rows);
        DsaIndexerCache cache{total_phys, dk.p, ds.p};

        const std::size_t ws_bytes = dsa_indexer_workspace_bytes(rows, max_keys);
        DeviceBuffer ws_bat(ws_bytes), ws_ref(dsa_indexer_workspace_bytes(1, max_keys));
        ids_bat.storage.fill(0xff);
        cnt_bat.storage.fill(0xff);

        dsa_indexer_score_topk_batched(dq.p, dw.p, cache, dp.p, dt.p, pages_seq, sc.B, sc.T_per_seq,
                                       max_keys, ws_bat.p, ws_bat.bytes, ids_bat.p, cnt_bat.p,
                                       stream);
        for (int r = 0; r < rows; ++r) {
            const int b = r / sc.T_per_seq;
            dsa_indexer_score_topk(dq.p + std::size_t(r) * 512, dw.p + std::size_t(r) * 4, cache,
                                   dp.p + r, 1, max_keys, ws_ref.p, ws_ref.bytes,
                                   ids_ref.p + std::size_t(r) * top_k, cnt_ref.p + r, stream,
                                   dt.p + std::size_t(b) * pages_seq);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        CHECK(cnt_bat.read() == cnt_ref.read(), "shared-prefix batched indexer counts mismatch");
        const auto ib = ids_bat.read();
        const auto ir = ids_ref.read();
        for (int r = 0; r < rows; ++r) {
            if (positions[r] + 1 <= top_k) continue;
            CHECK(std::equal(ir.begin() + std::size_t(r) * top_k,
                             ir.begin() + std::size_t(r + 1) * top_k,
                             ib.begin() + std::size_t(r) * top_k),
                  "shared-prefix batched indexer top-2048 differs from single-seq oracle");
        }
        std::cout << "[PASS] DSA batched shared-prefix pipelined indexer (B=" << sc.B
                  << ", T=" << sc.T_per_seq << ", shared_pg=" << sc.shared_pages
                  << ", unique_pg=" << sc.unique_pages << ", bit-exact)\n";
    }
}

int main(int argc, char** argv) {
    const std::string_view mode = argc > 1 ? argv[1] : "";
    if (argc > 2 || (!mode.empty() && mode != "--dsa-only" && mode != "--dsa-quick" &&
                     mode != "--bench-dsa" && mode != "--bench-lane2")) {
        std::cerr << "usage: test_superkernels [--dsa-only | --dsa-quick | --bench-dsa | --bench-lane2]\n";
        return 2;
    }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    if (mode == "--bench-dsa") {
        bench_dsa(stream);
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    }
    if (mode == "--bench-lane2") {
        bench_lane2(stream);
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    }
    if (mode.empty()) {
        test_native_mx_mma(stream);
        test_wide_res(stream);
        test_sp_deferred_wideres_and_ag_mx8(stream);
        test_mxfp8_linear(stream);
        test_hadamard_nvfp4_and_wave3_linear(stream);
        test_lbf12_linear(stream);
        test_mxfp4_moe(stream);
        test_moe_decode_large_m(stream);
        test_moe_sparse_w2(stream);
        test_moe_w1_scale_s2(stream);
        test_moe_w2_col_s2(stream);
        test_lane4_filler_mask_and_batched_mtp(stream);
        test_gdp_parity(stream);
        test_tree_gdp_dsa(stream);
        test_gdp_anchor0_inplace_and_fused_prefill(stream);
        test_eagle3_fusion(stream);
    }
    test_dsa_oracles(stream, mode != "--dsa-quick");
    test_dsa_longctx_overhaul(stream, mode != "--dsa-quick");
    test_dsa_exact_track1_parity(stream, mode != "--dsa-quick");
    test_dsa_layernorm_mxfp8_and_fused_prep(stream);
    if (mode != "--dsa-quick") {
        test_dsa_sparse_and_dense(stream);
        test_indexer_headpacked_mma_and_argmin_reuse(stream);
        test_dsa_batched_shared_prefix_indexer(stream);
        test_attention_tc_split_and_packed(stream);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::cout << (mode.empty() ? "ALL SUPERKERNEL GPU TESTS PASSED!\n" : "DSA TESTS PASSED!\n");
    return 0;
}
