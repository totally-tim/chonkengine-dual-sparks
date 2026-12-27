// Unit tests & live GB10 benchmarks for Lane 5:
//   - Part B: OCP MXFP6 E2M3 hardware conversion, 2-candidate MSE quantizer, Blood PTX GEMV,
//     CUDA GEMV fallback, Fused E2M3 + LBF12 (with ebase==255 fallback), and Blackwell native
//     W6A8 Tensor Core MMA (StoreBf16, ClampedRelu2, ClampedRelu2->MXFP8, Fused +LBF12).
//   - Part A: Tile-aware Blood Q6 hi3_sb8x16 (`tiles != nullptr`), Blood Q5Aligned8x16 T=5..8,
//     `gdp_record_fused_batched` + `gdp_fold_batched` (`anchor0_in_place=true`), and MoE V5
//     compact queue / parallel scatter / 8-warp / expert ID -1 parity.
//
// Usage:
//   test_e2m3           run all correctness & parity checks
//   test_e2m3 --bench   run GB10 bandwidth benchmarks for E2M3, Q5 T=5..8, Q6 tile-aware, MoE V5

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/gdp/gdp.h"
#include "kernels/head/head_tiles.h"
#include "kernels/linear/blood_ptx_kernels.h"
#include "kernels/linear/coalesced_mma.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/q5_q6_v5.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace chonkengine;
using namespace chonkengine::kernels;
using Bf16 = __nv_bfloat16;

void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("FAIL: " + msg);
}

float bf2f(Bf16 v) { return __bfloat162float(v); }
Bf16 f2bf(float v) { return __float2bfloat16_rn(v); }

float host_e2m3_decode(std::uint8_t code) {
    const int sign = (code >> 5) & 1;
    const int exp  = (code >> 3) & 3;
    const int mant = code & 7;
    const float mag = (exp == 0) ? (static_cast<float>(mant) * 0.125f)
                                 : std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 1);
    return sign ? -mag : mag;
}

std::uint8_t host_e2m3_encode(float v) {
    const std::uint8_t sign = (std::signbit(v) ? 0x20u : 0u);
    const float a           = std::fabs(v);
    std::uint8_t best       = 0u;
    float best_d            = 1e30f;
    for (std::uint8_t c = 0; c < 32u; ++c) {
        const float q = host_e2m3_decode(c);
        const float d = std::fabs(a - q);
        if (d < best_d || (d == best_d && ((c & 1u) == 0u))) {
            best_d = d;
            best   = c;
        }
    }
    return static_cast<std::uint8_t>(sign | best);
}

float host_ue8m0(std::uint8_t e) {
    return (e == 0u) ? std::ldexp(1.0f, -127) : std::ldexp(1.0f, static_cast<int>(e) - 127);
}

float host_clamped_relu2(float x, float scale = 16.0f) {
    if (x <= 0.0f) return 0.0f;
    const float c = bf2f(f2bf(scale * std::tanh(x / scale)));
    return c * c;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& want) {
    double e = 0.0, r = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
        e += d * d;
        r += static_cast<double>(want[i]) * static_cast<double>(want[i]);
    }
    return (r > 0.0) ? std::sqrt(e / r) : std::sqrt(e);
}

template <class T>
DeviceBuffer upload(const std::vector<T>& h) {
    DeviceBuffer d(h.size() * sizeof(T));
    CUDA_CHECK(cudaMemcpy(d.p, h.data(), d.bytes, cudaMemcpyHostToDevice));
    return d;
}

template <class T>
std::vector<T> download(const void* p, std::size_t n) {
    std::vector<T> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

__global__ void probe_e2m3_codes_kernel(float* dec_out, std::uint8_t* enc_out,
                                        const float* test_vals, int n_vals) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < 64) {
        const std::uint16_t pk = static_cast<std::uint16_t>(i | (i << 8));
        const std::uint32_t f2 = mx::f16x2_from_e2m3x2(pk);
        const float2 h         = __half22float2(*reinterpret_cast<const __half2*>(&f2));
        dec_out[i]             = h.x;
        dec_out[64 + i]        = h.y;
    }
    if (i * 2 + 1 < n_vals) {
        const std::uint16_t pk = mx::e2m3x2_from_f32x2(test_vals[2 * i], test_vals[2 * i + 1]);
        enc_out[2 * i]         = static_cast<std::uint8_t>(pk & 0xFFu);
        enc_out[2 * i + 1]     = static_cast<std::uint8_t>((pk >> 8) & 0xFFu);
    }
}

struct HostE2m3 {
    int n = 0, k = 0;
    DeviceBuffer lo4_d, hi2_d, sc_d;

    HostE2m3(int n_, int k_)
        : n(n_),
          k(k_),
          lo4_d(static_cast<std::size_t>(n_) * (k_ >> 1)),
          hi2_d(static_cast<std::size_t>(n_) * (k_ >> 2)),
          sc_d(static_cast<std::size_t>(n_) * (k_ >> 5)) {}

    E2m3Weight weight() const {
        return {static_cast<const std::uint8_t*>(lo4_d.p),
                static_cast<const std::uint8_t*>(hi2_d.p),
                static_cast<const std::uint8_t*>(sc_d.p), n, k};
    }

    std::vector<float> dequantize() const {
        const auto lo4 = download<std::uint32_t>(lo4_d.p, static_cast<std::size_t>(n) * (k >> 3));
        const auto hi2 = download<std::uint32_t>(hi2_d.p, static_cast<std::size_t>(n) * (k >> 4));
        const auto sc  = download<std::uint8_t>(sc_d.p, static_cast<std::size_t>(n) * (k >> 5));
        std::vector<float> out(static_cast<std::size_t>(n) * k);
        for (int r = 0; r < n; ++r) {
            for (int hb = 0; hb < (k >> 4); ++hb) {
                const std::uint32_t loA = lo4[static_cast<std::size_t>(r) * (k >> 3) + hb * 2];
                const std::uint32_t loB = lo4[static_cast<std::size_t>(r) * (k >> 3) + hb * 2 + 1];
                const std::uint32_t hi  = hi2[static_cast<std::size_t>(r) * (k >> 4) + hb];
                const std::uint32_t u[4] = {
                    (loA & 0x0F0F0F0Fu) | (hi & 0x30303030u),
                    ((loA >> 4) & 0x0F0F0F0Fu) | ((hi >> 2) & 0x30303030u),
                    (loB & 0x0F0F0F0Fu) | ((hi << 4) & 0x30303030u),
                    ((loB >> 4) & 0x0F0F0F0Fu) | ((hi << 2) & 0x30303030u),
                };
                const float s = host_ue8m0(sc[static_cast<std::size_t>(r) * (k >> 5) + (hb >> 1)]);
                for (int g = 0; g < 4; ++g) {
                    for (int j = 0; j < 4; ++j) {
                        const std::uint8_t c = static_cast<std::uint8_t>((u[g] >> (j * 8)) & 0x3Fu);
                        out[static_cast<std::size_t>(r) * k + hb * 16 + g * 4 + j] =
                            host_e2m3_decode(c) * s;
                    }
                }
            }
        }
        return out;
    }
};

void test_e2m3_hardware_isa() {
    std::vector<float> probes;
    for (int i = -80; i <= 80; ++i) probes.push_back(static_cast<float>(i) * 0.1f);
    // Exact half-way tie-to-even values
    const float ties[] = {0.0625f, 0.1875f, 0.3125f, 0.4375f, 0.9375f, 1.0625f, 1.9375f,
                          2.125f,  3.875f,  4.25f,   7.25f,   7.75f,   100.0f,  -100.0f};
    for (float v : ties) {
        probes.push_back(v);
        probes.push_back(-v);
    }
    if (probes.size() & 1u) probes.push_back(0.0f);

    DeviceBuffer dec_d(128 * sizeof(float));
    DeviceBuffer enc_d(probes.size());
    DeviceBuffer val_d = upload(probes);
    probe_e2m3_codes_kernel<<<1, 256>>>(static_cast<float*>(dec_d.p),
                                        static_cast<std::uint8_t*>(enc_d.p),
                                        static_cast<const float*>(val_d.p),
                                        static_cast<int>(probes.size()));
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto dec = download<float>(dec_d.p, 128);
    for (int c = 0; c < 64; ++c) {
        const float want = host_e2m3_decode(static_cast<std::uint8_t>(c));
        check(dec[c] == want && dec[64 + c] == want,
              "cvt.rn.f16x2.e2m3x2 mismatch at code " + std::to_string(c));
    }
    const auto enc = download<std::uint8_t>(enc_d.p, probes.size());
    for (std::size_t i = 0; i < probes.size(); ++i) {
        const std::uint8_t want = host_e2m3_encode(probes[i]);
        // Compare decoded values (to allow +0 vs -0 if any) AND upper bits == 0.
        check((enc[i] & 0xC0u) == 0u, "cvt.e2m3x2 upper 2 bits non-zero");
        check(host_e2m3_decode(enc[i]) == host_e2m3_decode(want),
              "cvt.rn.satfinite.e2m3x2.f32 mismatch at val=" + std::to_string(probes[i]) +
                  " got=" + std::to_string(enc[i]) + " want=" + std::to_string(want));
    }
    std::printf("[PASS] e2m3_hardware_isa (64 decode + %zu encode round-to-even)\n", probes.size());
}

void test_e2m3_quantizer_and_linear() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.15f);

    struct Shape {
        int n;
        int k;
        bool relu2;
    };
    const Shape shapes[] = {
        {64, 96, false},      // non-Blood, non-MMA fallback shape (K % 32 == 0)
        {512, 3072, false},   // dsa.idx_wq_b
        {2560, 3072, false},  // dsa.qkv
        {3072, 768, false},   // gdp.wo
        {3072, 2048, false},  // dsa.wo / shared_w2
        {2048, 3072, true},   // shared_w1 (ClampedRelu2)
        {3072, 6144, false},  // dense_w2
    };
    const int token_list[] = {1, 2, 3, 4, 5, 6, 7, 8, 16, 32};

    DeviceBuffer ws(32u << 20);
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));

    for (const auto& sh : shapes) {
        std::vector<Bf16> h_w(static_cast<std::size_t>(sh.n) * sh.k);
        for (auto& v : h_w) v = f2bf(dist(rng));
        // Edge rows: all zeros, single large outlier triggering E_ceil-1 MSE scale, negative values
        for (int c = 0; c < sh.k; ++c) h_w[c] = f2bf(0.0f);
        h_w[sh.k + 0] = f2bf(7.6f);  // outlier > 7.5 while rest are ±0.375 (exact at s=1, half-step at s=2) -> E_ceil-1 wins MSE!
        for (int c = 1; c < 32; ++c) h_w[sh.k + c] = f2bf(0.375f * ((c & 1) ? 1.0f : -1.0f));

        DeviceBuffer w_d = upload(h_w);
        HostE2m3 q(sh.n, sh.k);
        quantize_bf16_to_e2m3(static_cast<const Bf16*>(w_d.p), q.weight(), s);
        CUDA_CHECK(cudaStreamSynchronize(s));

        const auto dq = q.dequantize();
        // Verify MSE outlier row actually picked E_ceil - 1 (scale = 1.0 -> e8 = 127, not 128)!
        const auto sc_h = download<std::uint8_t>(q.sc_d.p, static_cast<std::size_t>(sh.n) * (sh.k >> 5));
        check(sc_h[0] == 0u, "all-zero block must produce scale 0");
        check(sc_h[sh.k >> 5] == 127u,
              "2-candidate MSE must pick E_ceil-1=127 on single 7.6 outlier (got " +
                  std::to_string(sc_h[sh.k >> 5]) + ")");

        // Check quantization rel_l2 vs original BF16 (OCP E2M3 should be ~0.025 on Gaussian)
        std::vector<float> orig_f(h_w.size());
        for (std::size_t i = 0; i < h_w.size(); ++i) orig_f[i] = bf2f(h_w[i]);
        const double q_err = rel_l2(dq, orig_f);
        check(q_err < 0.035, "E2M3 quantization rel_l2 too high: " + std::to_string(q_err));

        // Test across T = 1,2,3,4,5,6,7,8,16,32!
        const int max_t = 32;
        std::vector<Bf16> h_x(static_cast<std::size_t>(max_t) * sh.k);
        for (auto& v : h_x) v = f2bf(dist(rng));
        DeviceBuffer x_d   = upload(h_x);
        DeviceBuffer out_d(static_cast<std::size_t>(max_t) * sh.n * sizeof(Bf16));
        DeviceBuffer out_f32_d(static_cast<std::size_t>(max_t) * sh.n * sizeof(float));

        // Precompute exact host FP32 reference for all 32 tokens (only on first 64 rows to stay fast!)
        const int check_rows = std::min(sh.n, 64);
        std::vector<float> ref_all(static_cast<std::size_t>(max_t) * check_rows, 0.0f);
        for (int t = 0; t < max_t; ++t) {
            for (int r = 0; r < check_rows; ++r) {
                double acc = 0.0;
                for (int c = 0; c < sh.k; ++c) {
                    acc += static_cast<double>(bf2f(h_x[static_cast<std::size_t>(t) * sh.k + c])) *
                           static_cast<double>(dq[static_cast<std::size_t>(r) * sh.k + c]);
                }
                const float v = static_cast<float>(acc);
                ref_all[static_cast<std::size_t>(t) * check_rows + r] =
                    sh.relu2 ? host_clamped_relu2(v) : v;
            }
        }

        for (int T : token_list) {
            const auto ep = sh.relu2 ? linear_clamped_relu2(static_cast<Bf16*>(out_d.p), 16.0f)
                                     : linear_store_bf16(static_cast<Bf16*>(out_d.p));
            linear_e2m3(static_cast<const Bf16*>(x_d.p), T, q.weight(), ep, ws.p, ws.bytes, s);
            CUDA_CHECK(cudaStreamSynchronize(s));

            const auto got_bf = download<Bf16>(out_d.p, static_cast<std::size_t>(T) * sh.n);
            std::vector<float> got_sub(static_cast<std::size_t>(T) * check_rows);
            std::vector<float> ref_sub(static_cast<std::size_t>(T) * check_rows);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < check_rows; ++r) {
                    got_sub[static_cast<std::size_t>(t) * check_rows + r] =
                        bf2f(got_bf[static_cast<std::size_t>(t) * sh.n + r]);
                    ref_sub[static_cast<std::size_t>(t) * check_rows + r] =
                        ref_all[static_cast<std::size_t>(t) * check_rows + r];
                }
            }
            const double err = rel_l2(got_sub, ref_sub);
            const int mma_min_t = []() {
                const char* v = std::getenv("CHONKENGINE_E2M3_MMA_MIN_T");
                const int x   = (v && *v) ? std::atoi(v) : 9;
                return std::max(5, std::min(33, x));
            }();
            const bool uses_mma = (T >= mma_min_t) && ((sh.n & 31) == 0) && ((sh.k & 255) == 0);
            // BF16-x * E2M3-w FP32 GEMV has rel_l2 < 3e-3; dynamic MXFP8-x * E2M3-w W6A8 MMA < 0.035.
            const double tol = uses_mma ? 0.035 : 3.5e-3;
            check(err < tol, "linear_e2m3 mismatch N=" + std::to_string(sh.n) +
                                 " K=" + std::to_string(sh.k) + " T=" + std::to_string(T) +
                                 " relu2=" + std::to_string(sh.relu2) +
                                 " err=" + std::to_string(err));
        }

        // Also test fused ClampedRelu2 -> MXFP8 prequantized MMA on sh.relu2 shape!
        if (sh.relu2 && (sh.n & 31) == 0 && (sh.k & 255) == 0) {
            const int T = 16;
            DeviceBuffer a_c(static_cast<std::size_t>(T) * sh.k);
            DeviceBuffer a_s(static_cast<std::size_t>(T) * (sh.k >> 5));
            DeviceBuffer o_c(static_cast<std::size_t>(T) * sh.n);
            DeviceBuffer o_s(static_cast<std::size_t>(T) * (sh.n >> 5));
            quantize_activations_mxfp8(static_cast<const Bf16*>(x_d.p), T, sh.k,
                                       static_cast<std::uint8_t*>(a_c.p),
                                       static_cast<std::uint8_t*>(a_s.p), s);
            const auto ep_mx = linear_clamped_relu2_mxfp8(
                static_cast<std::uint8_t*>(o_c.p), static_cast<std::uint8_t*>(o_s.p), 16.0f,
                static_cast<Bf16*>(out_d.p));
            linear_e2m3_prequantized(static_cast<const std::uint8_t*>(a_c.p),
                                     static_cast<const std::uint8_t*>(a_s.p), T, q.weight(), ep_mx,
                                     s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto got_bf = download<Bf16>(out_d.p, static_cast<std::size_t>(T) * sh.n);
            const auto got_oc = download<std::uint8_t>(o_c.p, static_cast<std::size_t>(T) * sh.n);
            const auto got_os =
                download<std::uint8_t>(o_s.p, static_cast<std::size_t>(T) * (sh.n >> 5));
            // Verify MXFP8 codes/scales match BF16 output
            std::vector<float> dq_out(static_cast<std::size_t>(T) * check_rows);
            std::vector<float> bf_out(static_cast<std::size_t>(T) * check_rows);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < check_rows; ++r) {
                    const std::uint8_t b = got_oc[static_cast<std::size_t>(t) * sh.n + r];
                    const int e = (b >> 3) & 15, m = b & 7;
                    const float mv =
                        (e == 0) ? std::ldexp(float(m), -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
                    const float v = ((b & 0x80u) ? -mv : mv) *
                                    host_ue8m0(got_os[static_cast<std::size_t>(t) * (sh.n >> 5) +
                                                      (r >> 5)]);
                    dq_out[static_cast<std::size_t>(t) * check_rows + r] = v;
                    bf_out[static_cast<std::size_t>(t) * check_rows + r] =
                        bf2f(got_bf[static_cast<std::size_t>(t) * sh.n + r]);
                }
            }
            const double mx_err = rel_l2(dq_out, bf_out);
            check(mx_err < 0.035, "E2M3 ClampedRelu2->MXFP8 mismatch err=" + std::to_string(mx_err));

            // Guard check: requesting MXFP8 epilogue when MMA cannot run (e.g. null workspace at
            // T=16) must throw std::invalid_argument instead of silently leaving outputs unwritten.
            bool threw = false;
            try {
                linear_e2m3(static_cast<const Bf16*>(x_d.p), T, q.weight(), ep_mx, nullptr, 0, s);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "linear_e2m3 must reject MXFP8 epilogue when scalar fallback is used");
        }
    }

    // Test fused E2M3 (K=2048) + LBF12 (K=384) across T=1..8 (Blood PTX) AND T=16,32 (Coalesced MMA)
    // WITH injected ebase == 255 fallback rows!
    {
        const int N = 3072, K_e2 = 2048, K_bf = 384;
        std::vector<Bf16> h_we2(static_cast<std::size_t>(N) * K_e2);
        std::vector<Bf16> h_wbf(static_cast<std::size_t>(N) * K_bf);
        for (auto& v : h_we2) v = f2bf(dist(rng));
        for (auto& v : h_wbf) v = f2bf(dist(rng));
        // Inject huge dynamic range in row 0..3 blk 0 so LBF12 emits ebase == 255 raw BF16 fallback!
        for (int r = 0; r < 4; ++r) {
            h_wbf[static_cast<std::size_t>(r) * K_bf + 0] = f2bf(1e-20f);
            h_wbf[static_cast<std::size_t>(r) * K_bf + 1] = f2bf(1e+10f);
            // Keep reasonable so output doesn't swamp everything: actually 1e-8 vs 1.0 -> exp diff > 14 -> ebase==255!
            h_wbf[static_cast<std::size_t>(r) * K_bf + 0] = f2bf(1e-8f);
            h_wbf[static_cast<std::size_t>(r) * K_bf + 1] = f2bf(1.5f);
        }

        DeviceBuffer we2_d = upload(h_we2);
        DeviceBuffer wbf_d = upload(h_wbf);
        HostE2m3 qe2(N, K_e2);
        quantize_bf16_to_e2m3(static_cast<const Bf16*>(we2_d.p), qe2.weight(), s);

        DeviceBuffer sm_d(static_cast<std::size_t>(N) * K_bf);
        DeviceBuffer ec_d(static_cast<std::size_t>(N) * (K_bf >> 1));
        DeviceBuffer eb_d(static_cast<std::size_t>(N) * (K_bf >> 5));
        pack_bf16_to_lbf12(static_cast<const Bf16*>(wbf_d.p), N, K_bf,
                           static_cast<std::uint8_t*>(sm_d.p), static_cast<std::uint8_t*>(ec_d.p),
                           static_cast<std::uint8_t*>(eb_d.p), s);
        CUDA_CHECK(cudaStreamSynchronize(s));

        const auto eb_h = download<std::uint8_t>(eb_d.p, static_cast<std::size_t>(N) * (K_bf >> 5));
        check(eb_h[0] == 255u, "expected injected LBF12 fallback block eb==255");

        Bf16Weight w_bf{};
        w_bf.data        = static_cast<const Bf16*>(wbf_d.p);
        w_bf.n           = N;
        w_bf.k           = K_bf;
        w_bf.lbf12_sm    = static_cast<const std::uint8_t*>(sm_d.p);
        w_bf.lbf12_ec    = static_cast<const std::uint8_t*>(ec_d.p);
        w_bf.lbf12_ebase = static_cast<const std::uint8_t*>(eb_d.p);

        const auto dq_e2 = qe2.dequantize();
        std::vector<Bf16> h_xe2(static_cast<std::size_t>(32) * K_e2);
        std::vector<Bf16> h_xbf(static_cast<std::size_t>(32) * K_bf);
        for (auto& v : h_xe2) v = f2bf(dist(rng));
        for (auto& v : h_xbf) v = f2bf(dist(rng));
        DeviceBuffer xe2_d = upload(h_xe2);
        DeviceBuffer xbf_d = upload(h_xbf);
        DeviceBuffer out_d(static_cast<std::size_t>(32) * N * sizeof(Bf16));
        CublasLtContext cublas;

        const int check_rows = 32;
        std::vector<float> ref(static_cast<std::size_t>(32) * check_rows, 0.0f);
        for (int t = 0; t < 32; ++t) {
            for (int r = 0; r < check_rows; ++r) {
                double acc = 0.0;
                for (int c = 0; c < K_e2; ++c) {
                    acc += static_cast<double>(bf2f(h_xe2[static_cast<std::size_t>(t) * K_e2 + c])) *
                           static_cast<double>(dq_e2[static_cast<std::size_t>(r) * K_e2 + c]);
                }
                for (int c = 0; c < K_bf; ++c) {
                    acc += static_cast<double>(bf2f(h_xbf[static_cast<std::size_t>(t) * K_bf + c])) *
                           static_cast<double>(bf2f(h_wbf[static_cast<std::size_t>(r) * K_bf + c]));
                }
                ref[static_cast<std::size_t>(t) * check_rows + r] = static_cast<float>(acc);
            }
        }

        for (int T : token_list) {
            linear_e2m3_plus_bf16(static_cast<const Bf16*>(xe2_d.p), qe2.weight(),
                                  static_cast<const Bf16*>(xbf_d.p), w_bf, T,
                                  static_cast<Bf16*>(out_d.p), &cublas, ws.p, ws.bytes, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto got = download<Bf16>(out_d.p, static_cast<std::size_t>(T) * N);
            std::vector<float> g(static_cast<std::size_t>(T) * check_rows);
            std::vector<float> w(static_cast<std::size_t>(T) * check_rows);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < check_rows; ++r) {
                    g[static_cast<std::size_t>(t) * check_rows + r] =
                        bf2f(got[static_cast<std::size_t>(t) * N + r]);
                    w[static_cast<std::size_t>(t) * check_rows + r] =
                        ref[static_cast<std::size_t>(t) * check_rows + r];
                }
            }
            const double err = rel_l2(g, w);
            const double tol = (T <= 8) ? 3.5e-3 : 0.035;
            check(err < tol, "linear_e2m3_plus_bf16 mismatch T=" + std::to_string(T) +
                                 " err=" + std::to_string(err));
        }
    }

    CUDA_CHECK(cudaStreamDestroy(s));
    std::printf("[PASS] e2m3_quantizer_and_linear (7 shapes + fused E2M3+LBF12 w/ eb=255, T=1..32)\n");
}

void test_part_a_blood_q5_q6_and_gdp_and_moe() {
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.1f);
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));

    // 1. Blood Q5Aligned8x16 T=5..8 parity vs CUDA q5_mma_aligned8x16!
    {
        const int N = 1024, K = 3072;
        std::vector<Bf16> h_w(static_cast<std::size_t>(N) * K);
        for (auto& v : h_w) v = f2bf(dist(rng));
        DeviceBuffer w_d   = upload(h_w);
        DeviceBuffer lo4_d(static_cast<std::size_t>(N) * (K >> 1));
        DeviceBuffer hi1_d(static_cast<std::size_t>(N) * (K >> 3));
        DeviceBuffer sc_d(static_cast<std::size_t>(N) * (K >> 5));
        DeviceBuffer rs_d(static_cast<std::size_t>(N) * sizeof(float));
        Q5Weight q5{static_cast<const std::uint8_t*>(lo4_d.p),
                    static_cast<const std::uint8_t*>(hi1_d.p),
                    static_cast<const std::uint8_t*>(sc_d.p),
                    static_cast<const float*>(rs_d.p), N, K};
        quantize_bf16_to_q5(static_cast<const Bf16*>(w_d.p), q5, s);
        DeviceBuffer a8_d(q5_aligned8x16_bytes(N, K));
        pack_q5_aligned8x16(q5, static_cast<std::uint8_t*>(a8_d.p), s);
        Q5Aligned8x16Weight w8{static_cast<const std::uint8_t*>(a8_d.p),
                               static_cast<const float*>(rs_d.p), N, K};

        std::vector<Bf16> h_x(static_cast<std::size_t>(8) * K);
        for (auto& v : h_x) v = f2bf(dist(rng));
        DeviceBuffer x_d = upload(h_x);
        DeviceBuffer out_blood(static_cast<std::size_t>(8) * N * sizeof(Bf16));
        DeviceBuffer out_cuda(static_cast<std::size_t>(8) * N * sizeof(Bf16));

        for (int T = 5; T <= 8; ++T) {
            check(blood_ptx::can_dispatch_q5_aligned8x16(T, N, K),
                  "blood_ptx::can_dispatch_q5_aligned8x16 must return true for T=" +
                      std::to_string(T));
            CUDA_CHECK(blood_ptx::launch_q5_aligned8x16(
                x_d.p, w8.data, w8.row_scales, out_blood.p, T, N, K, false, s, true));
            linear_q5_aligned8x16(static_cast<const Bf16*>(x_d.p), T, w8,
                                  linear_store_bf16(static_cast<Bf16*>(out_cuda.p)), s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto gb = download<Bf16>(out_blood.p, static_cast<std::size_t>(T) * N);
            const auto gc = download<Bf16>(out_cuda.p, static_cast<std::size_t>(T) * N);
            std::vector<float> fb(gb.size()), fc(gc.size());
            for (std::size_t i = 0; i < gb.size(); ++i) {
                fb[i] = bf2f(gb[i]);
                fc[i] = bf2f(gc[i]);
            }
            const double err = rel_l2(fb, fc);
            check(err < 2e-3, "Blood Q5Aligned8x16 T=" + std::to_string(T) +
                                  " mismatch err=" + std::to_string(err));
        }
        std::printf("[PASS] blood_q5_aligned8x16 (T=5..8 parity vs CUDA)\n");
    }

    // 2. Tile-aware Blood Q6 hi3_sb8x16 (`tiles != nullptr`: all-active, exact_row_mask, sparse tiles!)
    {
        const int N = 131072, K = 3072;  // exact TP=2 lm_head shape (4096 tiles of 32 rows)
        // Use N=16384 (512 tiles) so unit test runs in < 50ms while testing multi-word HeadTiles!
        const int Nt = 16384;
        std::vector<Bf16> h_w(static_cast<std::size_t>(Nt) * K);
        for (auto& v : h_w) v = f2bf(dist(rng));
        DeviceBuffer w_d = upload(h_w);
        DeviceBuffer h_lo2(static_cast<std::size_t>(Nt) * (K >> 2));
        DeviceBuffer h_b2(static_cast<std::size_t>(Nt) * (K >> 3));
        DeviceBuffer l_lo2(static_cast<std::size_t>(Nt) * (K >> 2));
        DeviceBuffer l_b2(static_cast<std::size_t>(Nt) * (K >> 3));
        DeviceBuffer sc_d(static_cast<std::size_t>(Nt) * (K >> 5));
        DeviceBuffer rs_d(static_cast<std::size_t>(Nt) * sizeof(float));
        Q6SplitWeight q6s{static_cast<const std::uint8_t*>(h_lo2.p),
                          static_cast<const std::uint8_t*>(h_b2.p),
                          static_cast<const std::uint8_t*>(l_lo2.p),
                          static_cast<const std::uint8_t*>(l_b2.p),
                          static_cast<const std::uint8_t*>(sc_d.p),
                          static_cast<const float*>(rs_d.p), Nt, K};
        quantize_bf16_to_q6_split(static_cast<const Bf16*>(w_d.p), q6s, s);
        DeviceBuffer sb_d(q6_split_hi3_sb8x16_bytes(Nt, K));
        DeviceBuffer lo_d(q6_split_lo3_row_bytes(Nt, K));
        pack_q6_split_sb8x16(q6s, static_cast<std::uint8_t*>(sb_d.p),
                             static_cast<std::uint8_t*>(lo_d.p), nullptr, s);
        Q6SplitPackedV3Weight v3{q6s, static_cast<const std::uint8_t*>(sb_d.p),
                                 static_cast<const std::uint8_t*>(lo_d.p), nullptr};

        std::vector<Bf16> h_x(static_cast<std::size_t>(4) * K);
        for (auto& v : h_x) v = f2bf(dist(rng));
        DeviceBuffer x_d = upload(h_x);
        DeviceBuffer ws(linear_q6_split_screened_workspace_bytes(Nt, 4));
        DeviceBuffer out_null(static_cast<std::size_t>(4) * Nt * sizeof(float));
        DeviceBuffer out_tiles(static_cast<std::size_t>(4) * Nt * sizeof(float));
        DeviceBuffer out_exact(static_cast<std::size_t>(4) * Nt * sizeof(float));
        DeviceBuffer tiles_d(sizeof(HeadTiles));

        // Case A: all-active HeadTiles (normal unconstrained TP=2 path!) -> bit-exact vs tiles == nullptr!
        HeadTiles ht{};
        for (int i = 0; i < HeadTiles::kWords; ++i) ht.bits[i] = 0xFFFFFFFFu;
        ht.force_exact    = 0;
        ht.exact_row_mask = 0u;
        CUDA_CHECK(cudaMemcpy(tiles_d.p, &ht, sizeof(ht), cudaMemcpyHostToDevice));

        for (int T = 1; T <= 4; ++T) {
            linear_q6_split_screened_v3(static_cast<const Bf16*>(x_d.p), T, v3,
                                        static_cast<float*>(out_null.p), nullptr, ws.p, ws.bytes,
                                        s);
            linear_q6_split_screened_v3(static_cast<const Bf16*>(x_d.p), T, v3,
                                        static_cast<float*>(out_tiles.p),
                                        static_cast<const HeadTiles*>(tiles_d.p), ws.p, ws.bytes,
                                        s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto a = download<float>(out_null.p, static_cast<std::size_t>(T) * Nt);
            const auto b = download<float>(out_tiles.p, static_cast<std::size_t>(T) * Nt);
            check(a == b, "Blood Q6 all-active HeadTiles must be bit-exact vs nullptr at T=" +
                              std::to_string(T));
        }

        // Case B: per-row exact_row_mask = 0x5 (rows 0 and 2 exact, rows 1 and 3 screened)
        ht.exact_row_mask = 0x5u;
        CUDA_CHECK(cudaMemcpy(tiles_d.p, &ht, sizeof(ht), cudaMemcpyHostToDevice));
        linear_q6_split_screened_v3(static_cast<const Bf16*>(x_d.p), 4, v3,
                                    static_cast<float*>(out_tiles.p),
                                    static_cast<const HeadTiles*>(tiles_d.p), ws.p, ws.bytes, s);
        linear_q6_split(static_cast<const Bf16*>(x_d.p), 4, q6s,
                        linear_store_f32(static_cast<float*>(out_exact.p)), s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        const auto got_m = download<float>(out_tiles.p, static_cast<std::size_t>(4) * Nt);
        const auto ref_e = download<float>(out_exact.p, static_cast<std::size_t>(4) * Nt);
        for (int row_t : {0, 2}) {
            std::vector<float> gm(got_m.begin() + row_t * Nt, got_m.begin() + (row_t + 1) * Nt);
            std::vector<float> re(ref_e.begin() + row_t * Nt, ref_e.begin() + (row_t + 1) * Nt);
            const double err = rel_l2(gm, re);
            check(err < 1e-5, "Blood Q6 exact_row_mask row " + std::to_string(row_t) +
                                  " must match exact Q6Split (err=" + std::to_string(err) + ")");
        }

        // Case C: sparse tiles (only even tiles active!) -> active tiles match exact, inactive untouched!
        for (int i = 0; i < HeadTiles::kWords; ++i) ht.bits[i] = 0x55555555u;
        ht.exact_row_mask = 0u;
        CUDA_CHECK(cudaMemcpy(tiles_d.p, &ht, sizeof(ht), cudaMemcpyHostToDevice));
        std::vector<float> sentinel(Nt, -777.0f);
        CUDA_CHECK(cudaMemcpy(out_tiles.p, sentinel.data(), Nt * sizeof(float),
                              cudaMemcpyHostToDevice));
        linear_q6_split_screened_v3(static_cast<const Bf16*>(x_d.p), 1, v3,
                                    static_cast<float*>(out_tiles.p),
                                    static_cast<const HeadTiles*>(tiles_d.p), ws.p, ws.bytes, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        const auto got_sp = download<float>(out_tiles.p, Nt);
        for (int tile = 0; tile < Nt / HeadTiles::kRows; ++tile) {
            const bool active = ((tile & 1) == 0);
            for (int r = 0; r < HeadTiles::kRows; ++r) {
                const int idx = tile * HeadTiles::kRows + r;
                if (!active) {
                    check(got_sp[idx] == -777.0f, "inactive HeadTile row was overwritten!");
                } else {
                    const float diff = std::fabs(got_sp[idx] - ref_e[idx]);
                    check(diff < 1e-3f, "active HeadTile row mismatch!");
                }
            }
        }
        (void)N;
        std::printf("[PASS] blood_q6_hi3_sb8x16 tile-aware (all-active, exact_row_mask, sparse tiles)\n");
    }

    // 3. `gdp_record_fused_batched` + `gdp_fold_batched` (`anchor0_in_place = true` vs `false`, incl. slot = -1)
    {
        const int tp = 2, B = 4, W = 4, slots = 6;
        const int T        = B * W;
        const int qkv_cols = dims::kGdpQkvGateRows / tp;
        const int conv_ch  = dims::kGdpConvChannels / tp;
        const int heads    = dims::kGdpValueHeads / tp;
        const int out_dim  = dims::kGdpOutDim / tp;

        DeviceBuffer pool_ref_b(gdp_state_pool_bytes(slots, tp));
        DeviceBuffer pool_inp_b(gdp_state_pool_bytes(slots, tp));
        DeviceBuffer rec_ref_b(gdp_records_bytes(tp, B));
        DeviceBuffer rec_inp_b(gdp_records_bytes(tp, B));
        auto pool_ref = gdp_state_pool_bind(pool_ref_b.p, pool_ref_b.bytes, slots, tp);
        auto pool_inp = gdp_state_pool_bind(pool_inp_b.p, pool_inp_b.bytes, slots, tp);
        auto rec_ref  = gdp_records_bind(rec_ref_b.p, rec_ref_b.bytes, tp, B);
        auto rec_inp  = gdp_records_bind(rec_inp_b.p, rec_inp_b.bytes, tp, B);

        // Seed identical non-zero initial state in both pools!
        std::vector<std::uint8_t> seed_pool(pool_ref_b.bytes);
        for (std::size_t i = 0; i < seed_pool.size(); i += 4) {
            const float fv = dist(rng) * 0.25f;
            std::memcpy(seed_pool.data() + i, &fv, 4);
        }
        CUDA_CHECK(cudaMemcpy(pool_ref_b.p, seed_pool.data(), seed_pool.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(pool_inp_b.p, seed_pool.data(), seed_pool.size(), cudaMemcpyHostToDevice));

        std::vector<Bf16> h_qkv(static_cast<std::size_t>(T) * qkv_cols);
        for (auto& v : h_qkv) v = f2bf(dist(rng));
        std::vector<float> h_conv(static_cast<std::size_t>(conv_ch) * 4);
        for (auto& v : h_conv) v = dist(rng);
        std::vector<float> h_g(static_cast<std::size_t>(T) * heads);
        for (auto& v : h_g) v = -0.1f - std::fabs(dist(rng));
        std::vector<float> h_beta(static_cast<std::size_t>(T) * heads * 3);
        for (auto& v : h_beta) v = 0.25f;
        std::vector<float> h_onorm(out_dim, 1.0f);

        DeviceBuffer qkv_d   = upload(h_qkv);
        DeviceBuffer conv_d  = upload(h_conv);
        DeviceBuffer g_d     = upload(h_g);
        DeviceBuffer beta_d  = upload(h_beta);
        DeviceBuffer onorm_d = upload(h_onorm);
        DeviceBuffer out_ref(static_cast<std::size_t>(T) * out_dim * sizeof(Bf16));
        DeviceBuffer out_inp(static_cast<std::size_t>(T) * out_dim * sizeof(Bf16));

        // Slot -1 on batch element 2 (inactive filler) + commit counts {1, 2, 1, 4}!
        const std::vector<std::int32_t> h_slots   = {0, 3, -1, 5};
        const std::vector<std::int32_t> h_commits = {1, 2, 1, 4};
        DeviceBuffer slots_d   = upload(h_slots);
        DeviceBuffer commits_d = upload(h_commits);

        for (int layer = 0; layer < dims::kGdpLayers; ++layer) {
            gdp_record_fused_batched(static_cast<const Bf16*>(qkv_d.p),
                                     static_cast<const float*>(conv_d.p),
                                     static_cast<const float*>(g_d.p),
                                     static_cast<const float*>(beta_d.p),
                                     static_cast<const float*>(onorm_d.p), pool_ref, layer, B, W,
                                     static_cast<const std::int32_t*>(slots_d.p), rec_ref,
                                     static_cast<Bf16*>(out_ref.p), nullptr, nullptr, s, false);
            gdp_record_fused_batched(static_cast<const Bf16*>(qkv_d.p),
                                     static_cast<const float*>(conv_d.p),
                                     static_cast<const float*>(g_d.p),
                                     static_cast<const float*>(beta_d.p),
                                     static_cast<const float*>(onorm_d.p), pool_inp, layer, B, W,
                                     static_cast<const std::int32_t*>(slots_d.p), rec_inp,
                                     static_cast<Bf16*>(out_inp.p), nullptr, nullptr, s, true);
        }
        gdp_fold_batched(pool_ref, rec_ref, B, W, static_cast<const std::int32_t*>(slots_d.p),
                         static_cast<const std::int32_t*>(commits_d.p), s, nullptr, false);
        gdp_fold_batched(pool_inp, rec_inp, B, W, static_cast<const std::int32_t*>(slots_d.p),
                         static_cast<const std::int32_t*>(commits_d.p), s, nullptr, true);
        CUDA_CHECK(cudaStreamSynchronize(s));

        const auto o1 = download<std::uint16_t>(out_ref.p, static_cast<std::size_t>(T) * out_dim);
        const auto o2 = download<std::uint16_t>(out_inp.p, static_cast<std::size_t>(T) * out_dim);
        check(o1 == o2, "gdp_record_fused_batched anchor0_in_place output mismatch!");
        const auto p1 = download<std::uint8_t>(pool_ref_b.p, pool_ref_b.bytes);
        const auto p2 = download<std::uint8_t>(pool_inp_b.p, pool_inp_b.bytes);
        check(p1 == p2, "gdp_record_fused_batched + gdp_fold_batched anchor0_in_place state mismatch!");
        std::printf("[PASS] gdp_anchor0_in_place (32 layers, B=4 W=4, commits={1,2,1,4}, slot=-1 bit-exact)\n");
    }

    // 4. MoE V5 compact queue + parallel scatter + 8-warp + expert ID -1 parity across M=1,2,3,4,5,8,16
    {
        const int tp = 2, inter = dims::kExpertInter / tp;  // 2048
        const int E = dims::kExperts, L = dims::kExpertLatent;
        DeviceBuffer w1_d(static_cast<std::size_t>(E) * inter * (L / 2));
        DeviceBuffer w1s_d(static_cast<std::size_t>(E) * inter * (L / 32));
        DeviceBuffer w2_d(static_cast<std::size_t>(E) * L * (inter / 2));
        DeviceBuffer w2s_d(static_cast<std::size_t>(E) * L * (inter / 32));
        DeviceBuffer w1s2_d(static_cast<std::size_t>(E) * inter * sizeof(std::uint64_t));
        DeviceBuffer w2c_d(static_cast<std::size_t>(E) * inter * (L / 2));
        DeviceBuffer w2cb_d(static_cast<std::size_t>(E) * L);
        DeviceBuffer w2cd_d(static_cast<std::size_t>(E) * (inter / 128) * L);
        DeviceBuffer w2lm_d(static_cast<std::size_t>(E) * (inter / 32) * sizeof(std::uint32_t));
        DeviceBuffer w1b8_d(static_cast<std::size_t>(E) * inter * (L / 2));
        DeviceBuffer w2b8_d(static_cast<std::size_t>(E) * L * (inter / 2));

        // Seed sparse MXFP4 weights on first 32 experts (fast fill) and zero rest
        std::vector<std::uint8_t> h_w1(static_cast<std::size_t>(32) * inter * (L / 2));
        std::vector<std::uint8_t> h_w2(static_cast<std::size_t>(32) * L * (inter / 2));
        for (auto& b : h_w1) b = static_cast<std::uint8_t>(rng() & 0xFFu);
        for (auto& b : h_w2) b = static_cast<std::uint8_t>(rng() & 0xFFu);
        CUDA_CHECK(cudaMemset(w1_d.p, 0, w1_d.bytes));
        CUDA_CHECK(cudaMemset(w2_d.p, 0, w2_d.bytes));
        CUDA_CHECK(cudaMemcpy(w1_d.p, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(w2_d.p, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(w1s_d.p, 124, w1s_d.bytes));  // 2^-3
        CUDA_CHECK(cudaMemset(w2s_d.p, 124, w2s_d.bytes));

        moe_pack_w1_scale_s2(static_cast<const std::uint8_t*>(w1s_d.p), inter,
                             static_cast<std::uint64_t*>(w1s2_d.p), s);
        moe_pack_w2_col(static_cast<const std::uint8_t*>(w2_d.p),
                        static_cast<const std::uint8_t*>(w2s_d.p), inter,
                        static_cast<std::uint8_t*>(w2c_d.p), nullptr,
                        static_cast<std::uint32_t*>(w2lm_d.p), s);
        moe_pack_w2_col_s2(static_cast<const std::uint8_t*>(w2s_d.p), inter,
                           static_cast<std::uint8_t*>(w2cb_d.p),
                           static_cast<std::uint8_t*>(w2cd_d.p), s);
        moe_pack_w1_blk8(static_cast<const std::uint8_t*>(w1_d.p), inter,
                         static_cast<std::uint8_t*>(w1b8_d.p), s);
        moe_pack_w2_blk8(static_cast<const std::uint8_t*>(w2_d.p), inter,
                         static_cast<std::uint8_t*>(w2b8_d.p), s);

        Mxfp4Experts exp_v5{};
        exp_v5.w1               = static_cast<const std::uint8_t*>(w1_d.p);
        exp_v5.w1_scale         = static_cast<const std::uint8_t*>(w1s_d.p);
        exp_v5.w2               = static_cast<const std::uint8_t*>(w2_d.p);
        exp_v5.w2_scale         = static_cast<const std::uint8_t*>(w2s_d.p);
        exp_v5.inter_dim        = inter;
        exp_v5.w2_col           = static_cast<const std::uint8_t*>(w2c_d.p);
        exp_v5.w2_col_s2_base   = static_cast<const std::uint8_t*>(w2cb_d.p);
        exp_v5.w2_col_s2_deltas = static_cast<const std::uint8_t*>(w2cd_d.p);
        exp_v5.w2_live_mask     = static_cast<const std::uint32_t*>(w2lm_d.p);
        exp_v5.w1_scale_s2      = static_cast<const std::uint64_t*>(w1s2_d.p);
        exp_v5.w1_blk8          = static_cast<const std::uint8_t*>(w1b8_d.p);
        exp_v5.w2_blk8          = static_cast<const std::uint8_t*>(w2b8_d.p);

        Mxfp4Experts exp_ref = exp_v5;
        exp_ref.w1_blk8      = nullptr;  // forces non-V5 fallback path!
        exp_ref.w2_blk8      = nullptr;

        DeviceBuffer ws_b(moe_decode_workspace_bytes(16, tp));
        MoeDecodeWorkspace ws = make_moe_decode_workspace(ws_b.p, 16, tp);
        cudaStream_t hot_s    = nullptr;
        cudaEvent_t ev_f = nullptr, ev_j = nullptr;
        CUDA_CHECK(cudaStreamCreate(&hot_s));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_f, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_j, cudaEventDisableTiming));
        ws.hot_stream = hot_s;
        ws.ev_fork    = ev_f;
        ws.ev_join    = ev_j;

        std::vector<Bf16> h_lat(static_cast<std::size_t>(16) * L);
        for (auto& v : h_lat) v = f2bf(dist(rng));
        DeviceBuffer h_lat_d = upload(h_lat);
        DeviceBuffer y_v5(static_cast<std::size_t>(16) * L * sizeof(Bf16));
        DeviceBuffer y_ref(static_cast<std::size_t>(16) * L * sizeof(Bf16));

        for (int M : {1, 2, 3, 4, 5, 8, 16}) {
            std::vector<std::int32_t> idx(static_cast<std::size_t>(M) * dims::kTopK);
            std::vector<float> wts(static_cast<std::size_t>(M) * dims::kTopK);
            for (int m = 0; m < M; ++m) {
                const bool filler = (M >= 3 && m == M - 1);  // test expert ID -1 on last token!
                for (int k = 0; k < dims::kTopK; ++k) {
                    if (filler) {
                        idx[static_cast<std::size_t>(m) * dims::kTopK + k] = -1;
                        wts[static_cast<std::size_t>(m) * dims::kTopK + k] = 0.0f;
                    } else {
                        // Cluster into experts 0..15 so we exercise n=1, n=2, n=3..4, AND hot MMA!
                        idx[static_cast<std::size_t>(m) * dims::kTopK + k] =
                            (k < 3) ? k : ((m * 3 + k) % 16);
                        wts[static_cast<std::size_t>(m) * dims::kTopK + k] = 0.316f;
                    }
                }
            }
            CUDA_CHECK(cudaMemcpy(ws.idx, idx.data(), idx.size() * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ws.wts, wts.data(), wts.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));

            moe_decode_fused_v5(static_cast<const Bf16*>(h_lat_d.p), M, exp_v5,
                                static_cast<Bf16*>(y_v5.p), ws, s);
            moe_decode_fused_v5(static_cast<const Bf16*>(h_lat_d.p), M, exp_ref,
                                static_cast<Bf16*>(y_ref.p), ws, s);
            CUDA_CHECK(cudaStreamSynchronize(s));

            const auto gv = download<Bf16>(y_v5.p, static_cast<std::size_t>(M) * L);
            const auto gr = download<Bf16>(y_ref.p, static_cast<std::size_t>(M) * L);
            std::vector<float> fv(gv.size()), fr(gr.size());
            for (std::size_t i = 0; i < gv.size(); ++i) {
                fv[i] = bf2f(gv[i]);
                fr[i] = bf2f(gr[i]);
            }
            if (M >= 3) {
                for (int d = 0; d < L; ++d) {
                    check(fv[(M - 1) * L + d] == 0.0f && fr[(M - 1) * L + d] == 0.0f,
                          "MoE expert ID -1 filler row must output exact 0.0f at M=" +
                              std::to_string(M));
                }
            }
            const double err = rel_l2(fv, fr);
            check(err < 2e-2, "MoE V5 mismatch vs fallback at M=" + std::to_string(M) +
                                  " err=" + std::to_string(err));
        }

        CUDA_CHECK(cudaEventDestroy(ev_f));
        CUDA_CHECK(cudaEventDestroy(ev_j));
        CUDA_CHECK(cudaStreamDestroy(hot_s));
        std::printf("[PASS] moe_v5_polish (M=1,2,3,4,5,8,16 + expert ID -1 filler parity)\n");
    }

    CUDA_CHECK(cudaStreamDestroy(s));
}

template <class Fn>
double bench_us(Fn&& fn, int warmup, int iters, cudaStream_t s) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0, s));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(t1, s));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
}

void run_benchmarks() {
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    DeviceBuffer ws(32u << 20);
    CublasLtContext cublas;

    // Cold-DRAM multi-copy ring (>= 64 MB per shape to exceed GB10's 24 MB L2!)
    struct BenchShape {
        const char* label;
        int n;
        int k;
        bool relu2;
        int layers;
    };
    const BenchShape shapes[] = {
        {"gdp.wo", 3072, 768, false, 32},
        {"dsa.wo", 3072, 2048, false, 8},
        {"dsa.qkv", 2560, 3072, false, 8},
        {"shared.w1", 2048, 3072, true, 28},
        {"dense.w1", 6144, 3072, true, 4},
        {"dense.w2", 3072, 6144, false, 4},
    };

    std::printf("\n=== E2M3 vs MXFP8 Cold-DRAM Bandwidth (GB10 peak = 273 GB/s) ===\n");
    std::printf("%-10s %3s | %8s %7s | %8s %7s %6s | %7s\n", "shape", "T", "fp8_us", "fp8_GBs",
                "e2m3_us", "e2_GBs", "%peak", "speedup");

    DeviceBuffer x_d(static_cast<std::size_t>(32) * 6144 * sizeof(Bf16));
    DeviceBuffer out_d(static_cast<std::size_t>(32) * 6144 * sizeof(Bf16));
    CUDA_CHECK(cudaMemset(x_d.p, 0x3C, x_d.bytes));

    for (const auto& sh : shapes) {
        const std::size_t elems   = static_cast<std::size_t>(sh.n) * sh.k;
        const std::size_t fp8_b   = elems + (elems >> 5);
        const std::size_t e2_b    = (elems >> 1) + (elems >> 2) + (elems >> 5);
        const int copies          = std::max(8, static_cast<int>((80ull << 20) / e2_b));

        DeviceBuffer fp8_c(elems * copies);
        DeviceBuffer fp8_s((elems >> 5) * copies);
        DeviceBuffer e2_lo((elems >> 1) * copies);
        DeviceBuffer e2_hi((elems >> 2) * copies);
        DeviceBuffer e2_sc((elems >> 5) * copies);
        CUDA_CHECK(cudaMemset(fp8_c.p, 0x20, fp8_c.bytes));
        CUDA_CHECK(cudaMemset(fp8_s.p, 125, fp8_s.bytes));
        CUDA_CHECK(cudaMemset(e2_lo.p, 0x22, e2_lo.bytes));
        CUDA_CHECK(cudaMemset(e2_hi.p, 0x11, e2_hi.bytes));
        CUDA_CHECK(cudaMemset(e2_sc.p, 125, e2_sc.bytes));

        const auto ep = sh.relu2 ? linear_clamped_relu2(static_cast<Bf16*>(out_d.p), 16.0f)
                                 : linear_store_bf16(static_cast<Bf16*>(out_d.p));

        for (int T : {1, 3, 4, 8, 16}) {
            int ci = 0;
            const double us_fp8 = bench_us(
                [&]() {
                    const int c = ci++ % copies;
                    Mxfp8Weight w{static_cast<const std::uint8_t*>(fp8_c.p) + elems * c,
                                  static_cast<const std::uint8_t*>(fp8_s.p) + (elems >> 5) * c,
                                  sh.n, sh.k};
                    linear_mxfp8(static_cast<const Bf16*>(x_d.p), T, w, ep, ws.p, ws.bytes, s);
                },
                copies, copies * 4, s);
            ci = 0;
            const double us_e2 = bench_us(
                [&]() {
                    const int c = ci++ % copies;
                    E2m3Weight w{static_cast<const std::uint8_t*>(e2_lo.p) + (elems >> 1) * c,
                                 static_cast<const std::uint8_t*>(e2_hi.p) + (elems >> 2) * c,
                                 static_cast<const std::uint8_t*>(e2_sc.p) + (elems >> 5) * c,
                                 sh.n, sh.k};
                    linear_e2m3(static_cast<const Bf16*>(x_d.p), T, w, ep, ws.p, ws.bytes, s);
                },
                copies, copies * 4, s);
            const double gbs_fp8 = static_cast<double>(fp8_b) / (us_fp8 * 1e3);
            const double gbs_e2  = static_cast<double>(e2_b) / (us_e2 * 1e3);
            std::printf("%-10s %3d | %8.2f %7.1f | %8.2f %7.1f %5.1f%% | %6.2fx\n", sh.label, T,
                        us_fp8, gbs_fp8, us_e2, gbs_e2, (gbs_e2 / 273.0) * 100.0, us_fp8 / us_e2);
        }
    }

    // Fused shared_w2 (2048) + up_proj (384) benchmark
    {
        const int N = 3072, K1 = 2048, K2 = 384;
        const std::size_t e1 = static_cast<std::size_t>(N) * K1;
        const std::size_t e2 = static_cast<std::size_t>(N) * K2;
        const int copies     = 16;
        DeviceBuffer fp8_c(e1 * copies), fp8_s((e1 >> 5) * copies);
        DeviceBuffer e2_lo((e1 >> 1) * copies), e2_hi((e1 >> 2) * copies), e2_sc((e1 >> 5) * copies);
        DeviceBuffer bf_raw(e2 * 2 * copies), bf_sm(e2 * copies), bf_ec((e2 >> 1) * copies),
            bf_eb((e2 >> 5) * copies);
        CUDA_CHECK(cudaMemset(fp8_c.p, 0x20, fp8_c.bytes));
        CUDA_CHECK(cudaMemset(fp8_s.p, 125, fp8_s.bytes));
        CUDA_CHECK(cudaMemset(e2_lo.p, 0x22, e2_lo.bytes));
        CUDA_CHECK(cudaMemset(e2_hi.p, 0x11, e2_hi.bytes));
        CUDA_CHECK(cudaMemset(e2_sc.p, 125, e2_sc.bytes));
        CUDA_CHECK(cudaMemset(bf_raw.p, 0x3C, bf_raw.bytes));
        CUDA_CHECK(cudaMemset(bf_sm.p, 0x10, bf_sm.bytes));
        CUDA_CHECK(cudaMemset(bf_ec.p, 0x11, bf_ec.bytes));
        CUDA_CHECK(cudaMemset(bf_eb.p, 125, bf_eb.bytes));
        const std::size_t b_fp8 = e1 + (e1 >> 5) + e2 + (e2 >> 1) + (e2 >> 5);
        const std::size_t b_e2  = (e1 >> 1) + (e1 >> 2) + (e1 >> 5) + e2 + (e2 >> 1) + (e2 >> 5);

        std::printf("\n=== Fused shared_w2 (2048) + up_proj (384 LBF12) ===\n");
        for (int T : {1, 3, 4, 8, 16}) {
            int ci = 0;
            const double us_fp8 = bench_us(
                [&]() {
                    const int c = ci++ % copies;
                    Mxfp8Weight wm{static_cast<const std::uint8_t*>(fp8_c.p) + e1 * c,
                                   static_cast<const std::uint8_t*>(fp8_s.p) + (e1 >> 5) * c, N, K1};
                    Bf16Weight wb{static_cast<const Bf16*>(bf_raw.p) + e2 * c, N, K2,
                                  static_cast<const std::uint8_t*>(bf_sm.p) + e2 * c,
                                  static_cast<const std::uint8_t*>(bf_ec.p) + (e2 >> 1) * c,
                                  static_cast<const std::uint8_t*>(bf_eb.p) + (e2 >> 5) * c};
                    linear_mxfp8_plus_bf16(static_cast<const Bf16*>(x_d.p), wm,
                                           static_cast<const Bf16*>(x_d.p), wb, T,
                                           static_cast<Bf16*>(out_d.p), &cublas, ws.p, ws.bytes, s);
                },
                copies, copies * 4, s);
            ci = 0;
            const double us_e2 = bench_us(
                [&]() {
                    const int c = ci++ % copies;
                    E2m3Weight we{static_cast<const std::uint8_t*>(e2_lo.p) + (e1 >> 1) * c,
                                  static_cast<const std::uint8_t*>(e2_hi.p) + (e1 >> 2) * c,
                                  static_cast<const std::uint8_t*>(e2_sc.p) + (e1 >> 5) * c, N, K1};
                    Bf16Weight wb{static_cast<const Bf16*>(bf_raw.p) + e2 * c, N, K2,
                                  static_cast<const std::uint8_t*>(bf_sm.p) + e2 * c,
                                  static_cast<const std::uint8_t*>(bf_ec.p) + (e2 >> 1) * c,
                                  static_cast<const std::uint8_t*>(bf_eb.p) + (e2 >> 5) * c};
                    linear_e2m3_plus_bf16(static_cast<const Bf16*>(x_d.p), we,
                                          static_cast<const Bf16*>(x_d.p), wb, T,
                                          static_cast<Bf16*>(out_d.p), &cublas, ws.p, ws.bytes, s);
                },
                copies, copies * 4, s);
            const double gbs_fp8 = static_cast<double>(b_fp8) / (us_fp8 * 1e3);
            const double gbs_e2  = static_cast<double>(b_e2) / (us_e2 * 1e3);
            std::printf("w2+up      %3d | %8.2f %7.1f | %8.2f %7.1f %5.1f%% | %6.2fx\n", T, us_fp8,
                        gbs_fp8, us_e2, gbs_e2, (gbs_e2 / 273.0) * 100.0, us_fp8 / us_e2);
        }
    }

    // Q5Aligned8x16 Blood PTX vs CUDA MMA crossover for T=5..8 (GDP QKV TP=2 shape: N=9216, K=3072)
    {
        const int N = 9216, K = 3072, copies = 6;
        const std::size_t q5_b = q5_aligned8x16_bytes(N, K);
        DeviceBuffer a8_d(q5_b * copies);
        DeviceBuffer rs_d(static_cast<std::size_t>(N) * sizeof(float) * copies);
        DeviceBuffer q5_out(static_cast<std::size_t>(8) * N * sizeof(Bf16));
        CUDA_CHECK(cudaMemset(a8_d.p, 0x22, a8_d.bytes));
        CUDA_CHECK(cudaMemset(rs_d.p, 0x3F, rs_d.bytes));
        std::printf("\n=== Q5Aligned8x16 Blood PTX vs CUDA MMA (N=9216 K=3072, T=4..8) ===\n");
        for (int T : {4, 5, 6, 7, 8}) {
            int ci = 0;
            const double us_blood = bench_us(
                [&]() {
                    const int c = ci++ % copies;
                    CUDA_CHECK(blood_ptx::launch_q5_aligned8x16(
                        x_d.p, static_cast<const std::uint8_t*>(a8_d.p) + q5_b * c,
                        static_cast<const float*>(rs_d.p) + static_cast<std::size_t>(N) * c,
                        q5_out.p, T, N, K, false, s, true));
                },
                copies, copies * 4, s);
            ci = 0;
            const double us_cuda = bench_us(
                [&]() {
                    const int c = ci++ % copies;
                    Q5Aligned8x16Weight w8{
                        static_cast<const std::uint8_t*>(a8_d.p) + q5_b * c,
                        static_cast<const float*>(rs_d.p) + static_cast<std::size_t>(N) * c, N, K};
                    linear_q5_aligned8x16(static_cast<const Bf16*>(x_d.p), T, w8,
                                          linear_store_bf16(static_cast<Bf16*>(q5_out.p)), s);
                },
                copies, copies * 4, s);
            std::printf("q5_8x16 T=%d | blood=%7.2f us (%.1f GB/s) | cuda=%7.2f us (%.1f GB/s) | %s\n",
                        T, us_blood, static_cast<double>(q5_b) / (us_blood * 1e3), us_cuda,
                        static_cast<double>(q5_b) / (us_cuda * 1e3),
                        (us_blood < us_cuda) ? "BLOOD WINS" : "CUDA WINS");
        }
    }

    CUDA_CHECK(cudaStreamDestroy(s));
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
    }
    try {
        test_e2m3_hardware_isa();
        test_e2m3_quantizer_and_linear();
        test_part_a_blood_q5_q6_and_gdp_and_moe();
        if (do_bench) run_benchmarks();
        std::printf("ALL TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
