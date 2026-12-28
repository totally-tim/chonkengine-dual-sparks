// NVFP4 and Q6 decode projections: format round trip and kernel vs exact host dequantization.
//   test_lowbit                    run the checks
//   test_lowbit --bench            time per trunk matrix shape for MXFP8, Q6 and NVFP4
//   test_lowbit --error MODEL_DIR  quantization error per matrix group of a real checkpoint
#include "core/arena.h"
#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace chonkengine;
using namespace chonkengine::kernels;
using Bf16 = __nv_bfloat16;

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

float bf(Bf16 v) { return __bfloat162float(v); }
Bf16 bf(float v) { return __float2bfloat16_rn(v); }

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

float e4m3(std::uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
    return (b & 0x80) ? -v : v;
}

enum class Format { Fp8, Q6, Nvfp4, Q6Split, Q5 };
constexpr Format kFormats[]   = {Format::Fp8, Format::Q6, Format::Q5, Format::Nvfp4};
constexpr const char* kName[] = {"fp8", "q6", "nvfp4", "q6s", "q5"};

// `copies` consecutive matrices in one buffer, as the layers of the trunk are.
struct Quantized {
    Format format;
    int n, k, copies;
    std::size_t bytes;  // per copy
    DeviceBuffer buf;

    Quantized(Format f, int n_, int k_, int copies_ = 1) : format(f), n(n_), k(k_), copies(copies_) {
        const std::size_t e = std::size_t(n) * k;
        bytes = align(f == Format::Fp8                              ? e + e / 32
                      : (f == Format::Q6 || f == Format::Q6Split)   ? codes_offset() + e / 2 + e / 4 + e / 32
                      : (f == Format::Q5)                           ? codes_offset() + e / 2 + e / 8 + e / 32
                                                                    : codes_offset() + e / 2 + e / 16);
        buf   = DeviceBuffer(bytes * copies);
    }
    static std::size_t align(std::size_t v) { return (v + 255) / 256 * 256; }
    std::size_t codes_offset() const { return align(std::size_t(n) * 4); }  // after the row scales
    std::uint8_t* base(int c) const { return static_cast<std::uint8_t*>(buf.p) + bytes * c; }
    Mxfp8Weight fp8(int c = 0) const { return {base(c), base(c) + std::size_t(n) * k, n, k}; }
    Q5Weight q5(int c = 0) const {
        const std::size_t e = std::size_t(n) * k;
        const auto* p       = base(c) + codes_offset();
        return {p, p + e / 2, p + e / 2 + e / 8, reinterpret_cast<const float*>(base(c)), n, k};
    }
    Q6Weight q6(int c = 0) const {
        const std::size_t e = std::size_t(n) * k;
        const auto* p       = base(c) + codes_offset();
        return {p, p + e / 2, p + e / 2 + e / 4, reinterpret_cast<const float*>(base(c)), n, k};
    }
    Q6SplitWeight q6_split(int c = 0) const {
        const std::size_t e = std::size_t(n) * k;
        const auto* p       = base(c) + codes_offset();
        const auto* hi_lo2  = p;
        const auto* hi_b2   = hi_lo2 + e / 4;
        const auto* lo_lo2  = hi_b2 + e / 8;
        const auto* lo_b2   = lo_lo2 + e / 4;
        const auto* scales  = lo_b2 + e / 8;
        return {hi_lo2, hi_b2, lo_lo2, lo_b2, scales, reinterpret_cast<const float*>(base(c)), n, k};
    }
    Nvfp4Weight nvfp4(int c = 0) const {
        const auto* p = base(c) + codes_offset();
        return {p, p + std::size_t(n) * k / 2, reinterpret_cast<const float*>(base(c)), n, k};
    }

    void quantize(const void* src, const float* qscale, cudaStream_t s) {
        const auto* w = static_cast<const Bf16*>(src);
        auto mut      = [](const auto* p) { return const_cast<std::remove_const_t<std::remove_pointer_t<decltype(p)>>*>(p); };
        if (format == Format::Fp8) {
            const auto q = fp8();
            if (qscale) quantize_bf16_with_qscale_to_mxfp8(w, qscale, n, k, mut(q.codes), mut(q.scales), s);
            else quantize_bf16_to_mxfp8_auto(w, n, k, mut(q.codes), mut(q.scales), s);
        } else if (format == Format::Q5) {
            quantize_bf16_to_q5(w, q5(), s);
        } else if (format == Format::Q6) {
            quantize_bf16_to_q6(w, q6(), s);
        } else if (format == Format::Q6Split) {
            quantize_bf16_to_q6_split(w, q6_split(), s);
        } else {
            const auto q = nvfp4();
            quantize_bf16_to_nvfp4_auto(w, n, k, mut(q.codes), mut(q.scales), mut(q.row_scales), s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (int c = 1; c < copies; ++c) {
            CUDA_CHECK(cudaMemcpy(base(c), base(0), bytes, cudaMemcpyDeviceToDevice));
        }
    }

    void run(const Bf16* x, int T, const LinearEpilogueParams& ep, const DeviceBuffer& ws,
             cudaStream_t s, int c = 0) const {
        if (format == Format::Fp8) linear_mxfp8(x, T, fp8(c), ep, ws.p, ws.bytes, s);
        else if (format == Format::Q5) linear_q5(x, T, q5(c), ep, s);
        else if (format == Format::Q6) linear_q6(x, T, q6(c), ep, s);
        else if (format == Format::Q6Split) linear_q6_split(x, T, q6_split(c), ep, s);
        else linear_nvfp4(x, T, nvfp4(c), ep, s);
    }

    std::vector<float> dequantize() const {
        const auto h      = download<std::uint8_t>(buf.p, bytes);
        const auto offset = [&](const void* p) { return static_cast<const std::uint8_t*>(p) - base(0); };
        std::vector<float> w(std::size_t(n) * k);
        std::vector<float> rows(n, 1.0f);
        if (format != Format::Fp8) std::memcpy(rows.data(), h.data(), n * 4);
        for (std::size_t i = 0; i < w.size(); ++i) {
            const std::size_t blk = i / 32;
            if (format == Format::Fp8) {
                const int e = h[offset(fp8().scales) + blk];
                w[i]        = e4m3(h[i]) * std::ldexp(1.0f, e - 127);
            } else if (format == Format::Q5) {
                const auto q = q5();
                const int lo = (h[offset(q.lo4) + i / 2] >> (i % 2 * 4)) & 15;
                const int hi = (h[offset(q.hi1) + i / 8] >> (i % 8)) & 1;
                w[i] = float((hi << 4 | lo) - 16) * e4m3(h[offset(q.scales) + blk]) * rows[i / k];
            } else if (format == Format::Q6) {
                const auto q = q6();
                const int lo = (h[offset(q.lo4) + i / 2] >> (i % 2 * 4)) & 15;
                const int hi = (h[offset(q.hi2) + i / 4] >> (i % 4 * 2)) & 3;
                w[i] = float((hi << 4 | lo) - 32) * e4m3(h[offset(q.scales) + blk]) * rows[i / k];
            } else if (format == Format::Q6Split) {
                static constexpr int kBase[8] = {-28, -20, -12, -4, 4, 12, 20, 28};
                const auto q                  = q6_split();
                const std::size_t r           = i / k;
                const std::size_t col         = i % k;
                const std::size_t b           = col / 32;
                const std::size_t in_b        = col % 32;
                const std::size_t off2        = r * (k / 4) + b * 8 + (in_b / 4);
                const std::size_t off1        = r * (k / 8) + b * 4 + (in_b / 8);
                const int h_lo2               = (h[offset(q.hi3_lo2) + off2] >> ((in_b % 4) * 2)) & 3;
                const int h_b2                = (h[offset(q.hi3_b2) + off1] >> (in_b % 8)) & 1;
                const int l_lo2               = (h[offset(q.lo3_lo2) + off2] >> ((in_b % 4) * 2)) & 3;
                const int l_b2                = (h[offset(q.lo3_b2) + off1] >> (in_b % 8)) & 1;
                const int h3                  = h_lo2 | (h_b2 << 2);
                const int l3                  = l_lo2 | (l_b2 << 2);
                const float sc                = e4m3(h[offset(q.scales) + r * (k / 32) + b]);
                w[i]                          = float(kBase[h3] + l3) * sc * rows[r];
            } else {
                static constexpr float kMag[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
                const auto q  = nvfp4();
                const int nib = (h[offset(q.codes) + i / 2] >> (i % 2 * 4)) & 15;
                w[i] = (nib & 8 ? -1.f : 1.f) * kMag[nib & 7] * e4m3(h[offset(q.scales) + i / 16]) *
                       rows[i / k];
            }
        }
        return w;
    }
};

double rel_l2(const float* got, const float* want, std::size_t n) {
    double e = 0, r = 0;
    for (std::size_t i = 0; i < n; ++i) {
        e += std::pow(double(got[i]) - want[i], 2);
        r += std::pow(double(want[i]), 2);
    }
    return r > 0 ? std::sqrt(e / r) : (e > 0 ? INFINITY : 0.0);
}

// Rows 0..5 are the edge cases, the rest is Gaussian.
constexpr int kEdgeRows = 6;
std::vector<Bf16> edge_matrix(int n, int k, std::mt19937& rng) {
    std::normal_distribution<float> gauss(0.0f, 0.05f);
    std::vector<Bf16> w(std::size_t(n) * k);
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < k; ++c) {
            float v = gauss(rng);
            if (r == 0) v = 0.0f;                                  // zero row
            if (r == 1) v *= 1e12f;                                // huge
            if (r == 2) v *= 1e-22f;                               // tiny
            if (r == 3) v *= 1e-37f;                               // subnormal products: flushed to zero
            if (r == 4 && c != 37) v *= 1e-3f;                     // one outlier in the row
            if (r == 4 && c == 37) v = -1000.0f;
            if (r == 5) v = (c / 32) % 2 ? 0.0f : ((c & 1) ? -0.25f : 0.25f);  // zero blocks
            w[std::size_t(r) * k + c] = bf(v);
        }
    }
    return w;
}

float relu2(float x) {
    if (x <= 0) return 0;
    const float c = bf(bf(16.0f * std::tanh(x / 16.0f)));
    return c * c;
}

// Largest violation, in tolerances, of the kernel output against the dequantized weights.
double compare(const Quantized& q, const std::vector<float>& deq, const std::vector<Bf16>& hx,
               const Bf16* x, int T, LinearEpilogue kind, cudaStream_t s) {
    const int n = q.n, k = q.k;
    const bool f32 = kind == LinearEpilogue::StoreF32;
    // The guard rows catch writes past the requested tokens.
    std::vector<float> init_f(std::size_t(T + 1) * n, 0.5f);
    std::vector<Bf16> init_b(init_f.size(), bf(0.5f));
    DeviceBuffer out = f32 ? upload(init_f) : upload(init_b);
    LinearEpilogueParams ep{kind, out.p};
    DeviceBuffer ws(256);
    q.run(x, T, ep, ws, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<float> got(init_f.size());
    if (f32) got = download<float>(out.p, got.size());
    else {
        const auto b = download<Bf16>(out.p, got.size());
        std::transform(b.begin(), b.end(), got.begin(), [](Bf16 v) { return bf(v); });
    }
    double worst = 0;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < n; ++r) {
            double ref = 0, mag = 0;
            for (int c = 0; c < k; ++c) {
                const double p = double(bf(hx[std::size_t(t) * k + c])) * deq[std::size_t(r) * k + c];
                ref += p;
                mag += std::abs(p);
            }
            const double g = got[std::size_t(t) * n + r];
            double tol     = 1e-6 * mag + 1e-37;
            if (kind == LinearEpilogue::AddBf16) ref += 0.5;
            if (kind == LinearEpilogue::ClampedRelu2) {
                const double dot_tol = tol + 4e-6 * std::abs(ref) + 1e-6;
                const double r_lo    = bf(relu2(float(ref - dot_tol)));
                const double r_hi    = bf(relu2(float(ref + dot_tol)));
                const double lo      = std::min(r_lo, r_hi);
                const double hi      = std::max(r_lo, r_hi);
                const double dist    = (g < lo) ? (lo - g) : ((g > hi) ? (g - hi) : 0.0);
                const double rtol    = std::ldexp(std::max(std::abs(lo), std::abs(hi)), -7) + 1e-6;
                check(std::isfinite(g), "non-finite output");
                worst = std::max(worst, dist / rtol);
                continue;
            } else if (!f32) {
                tol += std::ldexp(std::abs(ref), -8);
            }
            check(std::isfinite(g), "non-finite output");
            worst = std::max(worst, std::abs(g - ref) / tol);
        }
    }
    for (int r = 0; r < n; ++r) check(got[std::size_t(T) * n + r] == 0.5f, "write past the last token");
    return worst;
}

void test_format(Format f, int n, int k, cudaStream_t s) {
    std::mt19937 rng(42);
    const auto hw = edge_matrix(n, k, rng);
    std::vector<float> want(hw.size());
    std::transform(hw.begin(), hw.end(), want.begin(), [](Bf16 v) { return bf(v); });
    Quantized q(f, n, k);
    const DeviceBuffer dw = upload(hw);
    q.quantize(dw.p, nullptr, s);
    auto deq = q.dequantize();

    const double limit = (f == Format::Q6 || f == Format::Q6Split) ? 0.025
                         : (f == Format::Q5)                       ? 0.05
                                                                   : 0.11;
    const auto row     = [&](const std::vector<float>& m, int r) { return m.data() + std::size_t(r) * k; };
    const double gauss = rel_l2(row(deq, kEdgeRows), row(want, kEdgeRows), std::size_t(n - kEdgeRows) * k);
    check(gauss < limit, "round-trip error too high");
    for (int r : {1, 2, 5}) check(rel_l2(row(deq, r), row(want, r), k) < limit, "edge row " + std::to_string(r));
    for (int c = 0; c < k; ++c) {
        check(row(deq, 0)[c] == 0.0f && row(deq, 3)[c] == 0.0f, "zero row is not zero");
        if ((c / 32) % 2) check(row(deq, 5)[c] == 0.0f, "zero block is not zero");
    }
    check(std::abs(row(deq, 4)[37] / -1000.0f - 1.0f) < 0.07f, "outlier clipped");

    constexpr int kMaxT = 32;
    std::normal_distribution<float> gx(0.0f, 1.0f);
    std::vector<Bf16> hx(std::size_t(kMaxT) * k);
    for (auto& v : hx) v = bf(gx(rng));
    const DeviceBuffer dx = upload(hx);
    const auto* x         = static_cast<const Bf16*>(dx.p);
    double worst          = 0;
    for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 17, 32}) {
        for (auto kind : {LinearEpilogue::StoreF32, LinearEpilogue::StoreBf16,
                          LinearEpilogue::ClampedRelu2, LinearEpilogue::AddBf16}) {
            const double v = compare(q, deq, hx, x, T, kind, s);
            check(v <= 1.0, std::string("kernel mismatch, epilogue ") + linear_epilogue_name(kind) +
                                " T=" + std::to_string(T) + ": " + std::to_string(v) + " tolerances");
            worst = std::max(worst, v);
        }
    }
    // Known-bad control: one wrong weight must fail the comparison.
    deq[std::size_t(7) * k + 5] += 0.05f;
    check(compare(q, deq, hx, x, 1, LinearEpilogue::StoreF32, s) > 1.0, "comparison cannot fail");
    std::printf("[PASS] %-5s %5dx%d rel_l2=%.4f worst=%.2f tolerances\n", kName[int(f)], n, k, gauss, worst);
}

struct Shape {
    const char* name;
    int n, k, layers;
    LinearEpilogue kind;
};
// Per-rank shapes at TP=2 and how many of them one decode step reads.
constexpr Shape kShapes[] = {
    {"gdp_qkv", 9216, 3072, 32, LinearEpilogue::StoreBf16},
    {"gdp_wo", 3072, 768, 32, LinearEpilogue::StoreBf16},
    {"shared_w1", 2048, 3072, 28, LinearEpilogue::ClampedRelu2},
    {"shared_w2", 3072, 2048, 28, LinearEpilogue::StoreBf16},
    {"dense_w1", 6144, 3072, 4, LinearEpilogue::ClampedRelu2},
    {"dense_w2", 3072, 6144, 4, LinearEpilogue::StoreBf16},
    {"dsa_qkv", 2560, 3072, 8, LinearEpilogue::StoreBf16},
    {"dsa_wo", 3072, 2048, 8, LinearEpilogue::StoreBf16},
    {"dsa_idx_q", 512, 3072, 8, LinearEpilogue::StoreBf16},
    {"head", 131072, 3072, 1, LinearEpilogue::StoreF32},
};

void bench(cudaStream_t s) {
    std::printf("shape,rows,cols,layers,format,mib,T,min_us,median_us,step_us\n");
    std::mt19937 rng(7);
    std::normal_distribution<float> gauss(0.0f, 0.05f);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (const auto& sh : kShapes) {
        std::vector<Bf16> hw(std::size_t(sh.n) * sh.k), hx(std::size_t(4) * sh.k);
        for (auto& v : hw) v = bf(gauss(rng));
        for (auto& v : hx) v = bf(gauss(rng) * 20.0f);
        // Enough distinct copies that no copy is still in the L2 when its turn comes again.
        const int copies = std::max<int>(1, (std::size_t(160) << 20) / hw.size());
        std::vector<Quantized> q;
        {
            const DeviceBuffer dw = upload(hw);
            for (auto f : kFormats) {
                q.emplace_back(f, sh.n, sh.k, copies);
                q.back().quantize(dw.p, nullptr, s);
            }
        }
        const DeviceBuffer dx = upload(hx), out(std::size_t(4) * sh.n * 4),
                           ws(linear_mxfp8_workspace_bytes(sh.k, 4));
        constexpr std::size_t kNumFormats = std::size(kFormats);
        for (int T = 1; T <= 4; ++T) {
            std::vector<float> us[kNumFormats];
            for (int rep = 0; rep < 41; ++rep) {
                for (std::size_t f = 0; f < kNumFormats; ++f) {  // interleaved, so other GPU load hits all formats alike
                    const int chain = std::max(copies, 4);
                    CUDA_CHECK(cudaEventRecord(e0, s));
                    for (int i = 0; i < chain; ++i) {
                        q[f].run(static_cast<const Bf16*>(dx.p), T, {sh.kind, out.p}, ws, s, i % copies);
                    }
                    CUDA_CHECK(cudaEventRecord(e1, s));
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                    if (rep > 0) us[f].push_back(ms * 1000 / chain);
                }
            }
            for (std::size_t f = 0; f < kNumFormats; ++f) {
                std::sort(us[f].begin(), us[f].end());
                const float med = us[f][us[f].size() / 2];
                std::printf("%s,%d,%d,%d,%s,%.1f,%d,%.1f,%.1f,%.0f\n", sh.name, sh.n, sh.k, sh.layers,
                            kName[int(kFormats[f])], q[f].bytes / 1048576.0, T, us[f][0], med, med * sh.layers);
            }
            std::fflush(stdout);
        }
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
}

void checkpoint_error(const char* dir, cudaStream_t s) {
    const SafetensorsModel model(dir);
    struct Tensor {
        std::string group, name;
    };
    std::vector<Tensor> tensors{{"head", "output.weight"}};
    const auto names = model.names();
    // Three layers per group: first, middle and last of those that have the tensor.
    const auto pick = [&](const char* group, std::string_view suffix, bool scaled, std::string_view also = "") {
        std::vector<std::string> hits;
        for (const auto& name : names) {
            if (!name.starts_with("layers.") || !name.ends_with(suffix)) continue;
            const std::string stem = name.substr(0, name.size() - 7);
            const bool has_scale   = model.contains(stem + ".qscale_weight");
            if (has_scale != scaled) continue;
            if (!also.empty() && !model.contains(name.substr(0, name.size() - suffix.size()) + std::string(also))) continue;
            hits.push_back(name);
        }
        check(!hits.empty(), std::string("no tensor for ") + group);
        for (std::size_t i : {std::size_t(0), hits.size() / 2, hits.size() - 1}) tensors.push_back({group, hits[i]});
    };
    for (const char* t : {".attention.wq.weight", ".attention.wk.weight", ".attention.wv.weight", ".attention.wo_gate.weight"})
        pick("gdp_qkv", t, false);
    pick("gdp_wo", ".attention.wo.weight", false);
    pick("shared_w1", ".shared_experts.w1.weight", true);
    pick("shared_w2", ".shared_experts.w2.weight", true);
    pick("dense_w1", ".ffn.ffn.w1.weight", true);
    pick("dense_w2", ".ffn.ffn.w2.weight", true);
    pick("dsa_qkv", ".attention.wq.weight", true);
    pick("dsa_wo", ".attention.wo.weight", true);
    pick("dsa_idx_q", ".attention.indexer.wq_b.weight", true);

    // rel_l2 against the BF16 checkpoint, and against its own FP8 form where the checkpoint has scales.
    std::printf("group,tensor,rows,cols,fp8,q6,q5,nvfp4,q6_vs_fp8,q5_vs_fp8,nvfp4_vs_fp8\n");
    for (const auto& t : tensors) {
        const auto ref = model.at(t.name);
        check(ref->dtype == "BF16" && ref->shape.size() == 2, "expected 2D BF16 " + t.name);
        const int n = int(std::min<std::int64_t>(ref->shape[0], 8192)), k = int(ref->shape[1]);
        std::vector<Bf16> hw(std::size_t(n) * k);
        ref.file->read_range(ref->offset, hw.size() * 2, hw.data());
        std::vector<float> want(hw.size());
        std::transform(hw.begin(), hw.end(), want.begin(), [](Bf16 v) { return bf(v); });
        const std::string scale = t.name.substr(0, t.name.size() - 7) + ".qscale_weight";
        DeviceBuffer dq;
        const bool scaled = model.contains(scale);
        if (scaled) {
            const auto sr = model.at(scale);
            check(sr->dtype == "F32", "expected F32 " + scale);
            std::vector<float> hq(std::size_t(n) * (k / 32));
            sr.file->read_range(sr->offset, hq.size() * 4, hq.data());
            dq = upload(hq);
        }
        const DeviceBuffer dw = upload(hw);
        constexpr std::size_t kNumFormats = std::size(kFormats);
        std::vector<float> deq[kNumFormats];
        for (std::size_t f = 0; f < kNumFormats; ++f) {
            Quantized q(kFormats[f], n, k);
            q.quantize(dw.p, scaled ? static_cast<const float*>(dq.p) : nullptr, s);
            deq[f] = q.dequantize();
        }
        const auto err = [&](std::size_t f, const std::vector<float>& to) {
            return rel_l2(deq[f].data(), to.data(), to.size());
        };
        std::printf("%s,%s,%d,%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n", t.group.c_str(),
                    t.name.c_str(), n, k, err(0, want), err(1, want), err(2, want), err(3, want),
                    err(1, deq[0]), err(2, deq[0]), err(3, deq[0]));
        std::fflush(stdout);
    }
}

// Compare top-K exactness between screened and full Q6Split logits:
//  1) Every token in `ref`'s top-K must be selected by `got` (not pruned) and match `ref`
//     within `tol * max(1, |ref|)` (handles 1-ULP FP32 rounding between BF16-MMA+lo3 and SIMT).
//  2) Every token in `got`'s top-K must match `ref` within `tol * max(1, |ref|)` and be within
//     the tolerance band of `ref`'s K-th cutoff (so adjacent near-tied ranks may swap by 1 ULP,
//     while any missed top-K candidate or wrong logit fails loudly).
int check_topk_exact(const float* ref, const float* got, int n, int T, int k_top = 128,
                     float tol = 1e-4f) {
    int mismatches = 0;
    std::vector<int> r_idx(n), g_idx(n);
    for (int t = 0; t < T; ++t) {
        const float* rp = ref + std::size_t(t) * n;
        const float* gp = got + std::size_t(t) * n;
        for (int i = 0; i < n; ++i) {
            r_idx[i] = i;
            g_idx[i] = i;
        }
        auto cmp_r = [&](int a, int b) {
            return rp[a] != rp[b] ? (rp[a] > rp[b]) : (a < b);
        };
        auto cmp_g = [&](int a, int b) {
            return gp[a] != gp[b] ? (gp[a] > gp[b]) : (a < b);
        };
        const int topk = std::min(k_top, n);
        std::partial_sort(r_idx.begin(), r_idx.begin() + topk, r_idx.end(), cmp_r);
        std::partial_sort(g_idx.begin(), g_idx.begin() + topk, g_idx.end(), cmp_g);
        const float r_cut     = rp[r_idx[topk - 1]];
        const float cut_slack = 2.0f * tol * std::max(1.0f, std::fabs(r_cut));
        for (int j = 0; j < topk; ++j) {
            const int rid  = r_idx[j];
            const float rv = rp[rid];
            const float gv = gp[rid];
            if (!std::isfinite(gv) ||
                std::fabs(rv - gv) > tol * std::max(1.0f, std::fabs(rv))) {
                ++mismatches;
            }
            const int gid  = g_idx[j];
            const float gr = rp[gid];
            const float gg = gp[gid];
            if (!std::isfinite(gg) ||
                std::fabs(gr - gg) > tol * std::max(1.0f, std::fabs(gr)) ||
                gr + cut_slack < r_cut) {
                ++mismatches;
            }
        }
    }
    return mismatches;
}

void test_screened_head(cudaStream_t s, bool run_100k_stress) {
    constexpr int N = 131072;
    constexpr int K = 3072;
    std::mt19937 rng(2026);
    std::normal_distribution<float> gauss(0.0f, 0.05f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    // Realistic heavy-tailed + block-outlier lm_head weight matrix (N=131072, K=3072).
    std::vector<Bf16> hw(std::size_t(N) * K);
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < K; ++c) {
            float v = gauss(rng);
            if ((c & 31) == 0 && uni(rng) < 0.05f) v = (rng() & 1 ? 0.6f : -0.6f);
            hw[std::size_t(r) * K + c] = bf(v);
        }
    }

    Quantized q6s(Format::Q6Split, N, K);
    Quantized q6(Format::Q6, N, K);
    {
        const DeviceBuffer dw = upload(hw);
        q6s.quantize(dw.p, nullptr, s);
        q6.quantize(dw.p, nullptr, s);
    }

    const std::size_t ws_bytes = linear_q6_split_screened_workspace_bytes(N, kQ6ScreenMaxTokens);
    DeviceBuffer ws(ws_bytes);
    DeviceBuffer out_ref(std::size_t(kQ6ScreenMaxTokens) * N * sizeof(float));
    DeviceBuffer out_scr(std::size_t(kQ6ScreenMaxTokens) * N * sizeof(float));

    auto make_activations = [&](int T, int mode, int seed_off) {
        std::mt19937 xrng(9001u + std::uint32_t(seed_off) * 313u);
        std::normal_distribution<float> xg(0.0f, 1.0f);
        std::vector<Bf16> hx(std::size_t(T) * K);
        for (int t = 0; t < T; ++t) {
            std::vector<float> xf(K, 0.0f);
            if (mode == 0) {
                for (int c = 0; c < K; ++c) xf[c] = xg(xrng);
            } else if (mode == 1) {
                // LLM-sharp activation aligned with 12 vocab rows + noise.
                for (int c = 0; c < K; ++c) xf[c] = xg(xrng) * 0.5f;
                for (int m = 0; m < 12; ++m) {
                    const int row   = static_cast<int>(xrng() % N);
                    const float wgt = 5.0f * std::exp(-0.15f * m);
                    for (int c = 0; c < K; ++c) xf[c] += wgt * bf(hw[std::size_t(row) * K + c]);
                }
            } else if (mode == 2) {
                // Outlier activation channels (8 channels at 20x RMS).
                for (int c = 0; c < K; ++c) xf[c] = xg(xrng);
                for (int j = 0; j < 8; ++j) {
                    xf[(j * 373 + seed_off * 17 + t * 29) % K] = (j & 1) ? 20.0f : -20.0f;
                }
            } else {
                // Degenerate all-zero activation (tests deterministic lower-ID tie breaking!).
                std::fill(xf.begin(), xf.end(), 0.0f);
            }
            if (mode != 3) {
                double ss = 0.0;
                for (float v : xf) ss += double(v) * v;
                const float inv = 1.0f / float(std::sqrt(ss / K));
                for (float& v : xf) v *= inv;
            }
            for (int c = 0; c < K; ++c) hx[std::size_t(t) * K + c] = bf(xf[c]);
        }
        return hx;
    };

    // 1. Exact Top-128 parity across T = 1..5 (SIMT) and T = 6..32 (BF16-MMA) and all 4 regimes.
    for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 24, 32}) {
        const int num_modes = (T <= 8 || T == 16 || T == 32) ? 4 : 2;
        for (int mode = 0; mode < num_modes; ++mode) {
            const auto hx         = make_activations(T, mode, T * 10 + mode);
            const DeviceBuffer dx = upload(hx);
            const auto* xp        = static_cast<const Bf16*>(dx.p);
            linear_q6_split(xp, T, q6s.q6_split(), linear_store_f32(static_cast<float*>(out_ref.p)), s);
            linear_q6_split_screened(xp, T, q6s.q6_split(), static_cast<float*>(out_scr.p), nullptr,
                                     ws.p, ws.bytes, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto ref = download<float>(out_ref.p, std::size_t(T) * N);
            const auto got = download<float>(out_scr.p, std::size_t(T) * N);
            const int mm   = check_topk_exact(ref.data(), got.data(), N, T, 128);
            check(mm == 0, "screened top-128 mismatch at T=" + std::to_string(T) +
                               " mode=" + std::to_string(mode) + " mm=" + std::to_string(mm));
            if (T == 1 && mode == 0) {
                // Known-bad control: corrupting a top-128 logit must fail check_topk_exact.
                auto bad          = got;
                const int argmax0 = static_cast<int>(
                    std::max_element(ref.begin(), ref.begin() + N) - ref.begin());
                bad[argmax0] -= 100.0f;
                check(check_topk_exact(ref.data(), bad.data(), N, 1, 128) > 0,
                      "check_topk_exact cannot fail");
            }
            if (T == 8 && mode == 3) {
                // Deterministic tie-breaking: repeated run must be 100% bit-identical!
                linear_q6_split_screened(xp, T, q6s.q6_split(), static_cast<float*>(out_scr.p),
                                         nullptr, ws.p, ws.bytes, s);
                CUDA_CHECK(cudaStreamSynchronize(s));
                const auto got2 = download<float>(out_scr.p, std::size_t(T) * N);
                check(std::memcmp(got.data(), got2.data(), got.size() * sizeof(float)) == 0,
                      "screened tie-breaking non-deterministic");
            }
        }
    }

    // 1B. Mixed-batch per-row `exact_row_mask_dev` (rows 2 & 5 exact, others screened) + `force_exact_dev`.
    {
        constexpr int T       = 8;
        const auto hx         = make_activations(T, 1, 4242);
        const DeviceBuffer dx = upload(hx);
        const auto* xp        = static_cast<const Bf16*>(dx.p);
        const std::uint32_t h_mask = (1u << 2) | (1u << 5);
        DeviceBuffer d_mask   = upload(std::vector<std::uint32_t>{h_mask});

        linear_q6_split(xp, T, q6s.q6_split(), linear_store_f32(static_cast<float*>(out_ref.p)), s);
        linear_q6_split_screened(xp, T, q6s.q6_split(), static_cast<float*>(out_scr.p), nullptr,
                                 ws.p, ws.bytes, s, kQ6ScreenDefaultCand, nullptr,
                                 static_cast<const std::uint32_t*>(d_mask.p));
        CUDA_CHECK(cudaStreamSynchronize(s));
        const auto ref = download<float>(out_ref.p, std::size_t(T) * N);
        const auto got = download<float>(out_scr.p, std::size_t(T) * N);
        check(check_topk_exact(ref.data(), got.data(), N, T, 128) == 0,
              "mixed exact_row_mask top-128 mismatch");
        for (int t : {2, 5}) {
            for (int r = 0; r < N; ++r) {
                const float rv = ref[std::size_t(t) * N + r];
                const float gv = got[std::size_t(t) * N + r];
                check(std::fabs(rv - gv) <= 1e-5f * std::max(1.0f, std::fabs(rv)),
                      "exact_row_mask row not exact across full vocab");
            }
        }
        // Unconstrained row 0 must still have pruned entries (-1e30f).
        int pruned_cnt = 0;
        for (int r = 0; r < N; ++r) pruned_cnt += (got[r] <= -1e29f);
        check(pruned_cnt > N / 2, "unconstrained row in mixed batch was not screened");

        // force_exact_dev = 1 at T = 16 -> every row exact across full vocab.
        const auto hx16        = make_activations(16, 1, 5353);
        const DeviceBuffer dx16 = upload(hx16);
        const DeviceBuffer d_fe = upload(std::vector<std::int32_t>{1});
        linear_q6_split(static_cast<const Bf16*>(dx16.p), 16, q6s.q6_split(),
                        linear_store_f32(static_cast<float*>(out_ref.p)), s);
        linear_q6_split_screened(static_cast<const Bf16*>(dx16.p), 16, q6s.q6_split(),
                                 static_cast<float*>(out_scr.p), nullptr, ws.p, ws.bytes, s,
                                 kQ6ScreenDefaultCand, static_cast<const std::int32_t*>(d_fe.p));
        CUDA_CHECK(cudaStreamSynchronize(s));
        const auto ref16 = download<float>(out_ref.p, std::size_t(16) * N);
        const auto got16 = download<float>(out_scr.p, std::size_t(16) * N);
        for (std::size_t i = 0; i < ref16.size(); ++i) {
            check(std::fabs(ref16[i] - got16[i]) <= 1e-5f * std::max(1.0f, std::fabs(ref16[i])),
                  "force_exact_dev=1 T=16 full-vocab mismatch");
        }
    }

    // 2. All-ones HeadTiles (TP=2 unconstrained BatchStepRunner path) + Sparse HeadTiles (grammar),
    //    covering both SIMT (T=4) and BF16-MMA HasTiles=true (T=6, 8) instantiations.
    for (int T : {4, 6, 8}) {
        const auto hx         = make_activations(T, 1, 777 + T);
        const DeviceBuffer dx = upload(hx);
        const auto* xp        = static_cast<const Bf16*>(dx.p);

        HeadTiles all_ones{};
        all_ones.select(nullptr, 0);
        DeviceBuffer d_all(sizeof(HeadTiles));
        CUDA_CHECK(cudaMemcpy(d_all.p, &all_ones, sizeof(HeadTiles), cudaMemcpyHostToDevice));
        linear_q6_split(xp, T, q6s.q6_split(), linear_store_f32(static_cast<float*>(out_ref.p)), s);
        linear_q6_split_screened(xp, T, q6s.q6_split(), static_cast<float*>(out_scr.p),
                                 static_cast<const HeadTiles*>(d_all.p), ws.p, ws.bytes, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        const auto ref = download<float>(out_ref.p, std::size_t(T) * N);
        const auto got = download<float>(out_scr.p, std::size_t(T) * N);
        check(check_topk_exact(ref.data(), got.data(), N, T, 128) == 0,
              "all-ones HeadTiles mismatch at T=" + std::to_string(T));

        // Sparse grammar mask: only 9 scattered tiles active (including low-logit rows!).
        HeadTiles sparse{};
        std::memset(&sparse, 0, sizeof(sparse));
        std::vector<int> active_tiles = {0, 3, 17, 128, 511, 1024, 2047, 3000, 4095};
        for (int tl : active_tiles) {
            sparse.bits[tl >> 5] |= static_cast<std::int32_t>(1u << (tl & 31));
        }
        DeviceBuffer d_sparse(sizeof(HeadTiles));
        CUDA_CHECK(cudaMemcpy(d_sparse.p, &sparse, sizeof(HeadTiles), cudaMemcpyHostToDevice));

        std::vector<float> sentinel(std::size_t(T) * N, 1234.5f);
        CUDA_CHECK(cudaMemcpy(out_scr.p, sentinel.data(), sentinel.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
        linear_q6_split_screened(xp, T, q6s.q6_split(), static_cast<float*>(out_scr.p),
                                 static_cast<const HeadTiles*>(d_sparse.p), ws.p, ws.bytes, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        const auto got_sp = download<float>(out_scr.p, std::size_t(T) * N);
        for (int t = 0; t < T; ++t) {
            for (int tl : active_tiles) {
                for (int r = tl * HeadTiles::kRows; r < (tl + 1) * HeadTiles::kRows; ++r) {
                    const std::size_t idx = std::size_t(t) * N + r;
                    check(std::fabs(ref[idx] - got_sp[idx]) <=
                              1e-5f * std::max(1.0f, std::fabs(ref[idx])),
                          "sparse HeadTiles active tile exact mismatch");
                }
            }
            // Inactive tile must remain untouched.
            check(got_sp[std::size_t(t) * N + 2 * HeadTiles::kRows] == 1234.5f,
                  "sparse HeadTiles wrote inactive tile");
        }
    }

    // 3. CUDA Graph capture & replay with two distinct activations (SIMT T=4 and BF16-MMA T=8).
    for (int T : {4, 8}) {
        const auto hx1        = make_activations(T, 0, 1111 + T);
        const auto hx2        = make_activations(T, 2, 2222 + T);
        DeviceBuffer dx       = upload(hx1);
        HeadTiles all_ones{};
        all_ones.select(nullptr, 0);
        DeviceBuffer d_tiles(sizeof(HeadTiles));
        CUDA_CHECK(cudaMemcpy(d_tiles.p, &all_ones, sizeof(HeadTiles), cudaMemcpyHostToDevice));

        cudaGraph_t graph    = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
        linear_q6_split_screened(static_cast<const Bf16*>(dx.p), T, q6s.q6_split(),
                                 static_cast<float*>(out_scr.p),
                                 static_cast<const HeadTiles*>(d_tiles.p), ws.p, ws.bytes, s);
        CUDA_CHECK(cudaStreamEndCapture(s, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay 1 (hx1)
        CUDA_CHECK(cudaGraphLaunch(exec, s));
        linear_q6_split(static_cast<const Bf16*>(dx.p), T, q6s.q6_split(),
                        linear_store_f32(static_cast<float*>(out_ref.p)), s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        check(check_topk_exact(download<float>(out_ref.p, std::size_t(T) * N).data(),
                               download<float>(out_scr.p, std::size_t(T) * N).data(), N, T, 128) == 0,
              "CUDA graph replay 1 mismatch at T=" + std::to_string(T));

        // Replay 2 (overwrite dx with hx2, no re-capture)
        CUDA_CHECK(cudaMemcpyAsync(dx.p, hx2.data(), hx2.size() * sizeof(Bf16),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaGraphLaunch(exec, s));
        linear_q6_split(static_cast<const Bf16*>(dx.p), T, q6s.q6_split(),
                        linear_store_f32(static_cast<float*>(out_ref.p)), s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        check(check_topk_exact(download<float>(out_ref.p, std::size_t(T) * N).data(),
                               download<float>(out_scr.p, std::size_t(T) * N).data(), N, T, 128) == 0,
              "CUDA graph replay 2 mismatch at T=" + std::to_string(T));

        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    // 4. 100K-top-64-token stress test (1,568 tokens x 64 = 100,352 top-64 checks on N=131072).
    if (run_100k_stress) {
        constexpr int kBatches = 196;  // 196 * 8 = 1,568 tokens -> 100,352 top-64 checks!
        int total_mm           = 0;
        DeviceBuffer dx(std::size_t(8) * K * sizeof(Bf16));
        for (int b = 0; b < kBatches; ++b) {
            const auto hx = make_activations(8, b % 3, 5000 + b);
            CUDA_CHECK(cudaMemcpyAsync(dx.p, hx.data(), hx.size() * sizeof(Bf16),
                                       cudaMemcpyHostToDevice, s));
            linear_q6_split(static_cast<const Bf16*>(dx.p), 8, q6s.q6_split(),
                            linear_store_f32(static_cast<float*>(out_ref.p)), s);
            linear_q6_split_screened(static_cast<const Bf16*>(dx.p), 8, q6s.q6_split(),
                                     static_cast<float*>(out_scr.p), nullptr, ws.p, ws.bytes, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto ref = download<float>(out_ref.p, std::size_t(8) * N);
            const auto got = download<float>(out_scr.p, std::size_t(8) * N);
            total_mm += check_topk_exact(ref.data(), got.data(), N, 8, 64);
        }
        check(total_mm == 0, "100K-top-64 stress mismatches: " + std::to_string(total_mm));
        std::printf("[PASS] screened_head 100K stress: 0 / %d top-64 mismatches (N=%d, K=%d)\n",
                    kBatches * 8 * 64, N, K);
    }

    // 5. Latency A/B: full Q6 vs full Q6Split vs screened Q6Split for T = 1, 2, 4, 5, 8, 16, 32.
    {
        const auto hx         = make_activations(32, 1, 9999);
        const DeviceBuffer dx = upload(hx);
        const auto* xp        = static_cast<const Bf16*>(dx.p);
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        std::printf("lm_head_ab,N,K,T,q6_us,q6s_full_us,q6s_screened_us,speedup_vs_q6\n");
        for (int T : {1, 2, 4, 5, 8, 16, 32}) {
            auto time_fn = [&](auto&& fn) {
                for (int w = 0; w < 5; ++w) fn();
                CUDA_CHECK(cudaStreamSynchronize(s));
                std::vector<float> us;
                for (int r = 0; r < 25; ++r) {
                    CUDA_CHECK(cudaEventRecord(e0, s));
                    fn();
                    CUDA_CHECK(cudaEventRecord(e1, s));
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                    us.push_back(ms * 1000.0f);
                }
                std::sort(us.begin(), us.end());
                return us[us.size() / 2];
            };
            const float t_q6  = time_fn([&] {
                linear_q6(xp, T, q6.q6(), linear_store_f32(static_cast<float*>(out_ref.p)), s);
            });
            const float t_q6s = time_fn([&] {
                linear_q6_split(xp, T, q6s.q6_split(),
                                linear_store_f32(static_cast<float*>(out_ref.p)), s);
            });
            const float t_scr = time_fn([&] {
                linear_q6_split_screened(xp, T, q6s.q6_split(), static_cast<float*>(out_scr.p),
                                         nullptr, ws.p, ws.bytes, s);
            });
            std::printf("lm_head_ab,%d,%d,%d,%.1f,%.1f,%.1f,%.2fx\n", N, K, T, t_q6, t_q6s, t_scr,
                        t_q6 / std::max(t_scr, 1e-3f));
        }
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
    }
    std::printf("[PASS] screened_head N=%d K=%d (T=1..32, exact_row_mask, HeadTiles, CUDA graph, top-128)\n",
                N, K);
}

void test_nvfp4_four_over_six(cudaStream_t s) {
    constexpr int N = 1024, K = 3072;
    std::mt19937 rng(31415);
    std::normal_distribution<float> gauss(0.0f, 0.05f);
    std::vector<Bf16> hw(std::size_t(N) * K);
    std::vector<float> want(hw.size());
    for (std::size_t i = 0; i < hw.size(); ++i) {
        hw[i]   = bf(gauss(rng));
        want[i] = bf(hw[i]);
    }
    const DeviceBuffer dw = upload(hw);
    Quantized q_std(Format::Nvfp4, N, K), q_46(Format::Nvfp4, N, K);
    auto mut = [](const auto* p) {
        return const_cast<std::remove_const_t<std::remove_pointer_t<decltype(p)>>*>(p);
    };
    {
        const auto q = q_std.nvfp4();
        quantize_bf16_to_nvfp4_auto(static_cast<const Bf16*>(dw.p), N, K, mut(q.codes),
                                    mut(q.scales), mut(q.row_scales), s, false);
    }
    {
        const auto q = q_46.nvfp4();
        quantize_bf16_to_nvfp4_auto(static_cast<const Bf16*>(dw.p), N, K, mut(q.codes),
                                    mut(q.scales), mut(q.row_scales), s, true);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const auto deq_std = q_std.dequantize();
    const auto deq_46  = q_46.dequantize();
    const double e_std = rel_l2(deq_std.data(), want.data(), want.size());
    const double e_46  = rel_l2(deq_46.data(), want.data(), want.size());
    check(e_46 < e_std, "NVFP4 4/6 must strictly reduce rel_l2 vs standard NVFP4");

    std::normal_distribution<float> gx(0.0f, 1.0f);
    std::vector<Bf16> hx(std::size_t(8) * K);
    for (auto& v : hx) v = bf(gx(rng));
    const DeviceBuffer dx = upload(hx);
    for (int T : {1, 4, 8}) {
        const double v = compare(q_46, deq_46, hx, static_cast<const Bf16*>(dx.p), T,
                                 LinearEpilogue::StoreF32, s);
        check(v <= 1.0, "NVFP4 4/6 kernel mismatch at T=" + std::to_string(T));
    }
    std::printf("[PASS] nvfp4_46 %dx%d rel_l2: std=%.5f -> 4/6=%.5f\n", N, K, e_std, e_46);
}

void test_lbf12_and_fused_linears(cudaStream_t s) {
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    CublasLtContext cublas;

    auto make_lbf12 = [&](const std::vector<Bf16>& hw, int N, int K, DeviceBuffer& dw,
                          DeviceBuffer& dsm, DeviceBuffer& dec, DeviceBuffer& deb,
                          Bf16Weight& w_raw, Bf16Weight& w_lbf) {
        dw  = upload(hw);
        dsm = DeviceBuffer(std::size_t(N) * K);
        dec = DeviceBuffer(std::size_t(N) * (K / 2));
        deb = DeviceBuffer(std::size_t(N) * (K / 32));
        pack_bf16_to_lbf12(static_cast<const Bf16*>(dw.p), N, K,
                           static_cast<std::uint8_t*>(dsm.p), static_cast<std::uint8_t*>(dec.p),
                           static_cast<std::uint8_t*>(deb.p), s);
        w_raw = {static_cast<const Bf16*>(dw.p), N, K};
        w_lbf = {static_cast<const Bf16*>(dw.p), N, K,
                 static_cast<const std::uint8_t*>(dsm.p),
                 static_cast<const std::uint8_t*>(dec.p),
                 static_cast<const std::uint8_t*>(deb.p)};
    };

    // 1. LBF12 vs raw BF16 0-ULP bit-exact across T=1..32 on both K=384 (up_proj 16-lane) & K=3072 (MMA)!
    for (auto [N, K] : {std::pair<int, int>{3072, 384}, std::pair<int, int>{768, 3072}}) {
        std::vector<Bf16> hw(std::size_t(N) * K);
        for (auto& v : hw) v = bf(dist(rng));
        hw[33] = __ushort_as_bfloat16(0x0003u);  // subnormal -> forces eb=255 fallback
        DeviceBuffer dw, dsm, dec, deb;
        Bf16Weight w_raw{}, w_lbf{};
        make_lbf12(hw, N, K, dw, dsm, dec, deb, w_raw, w_lbf);
        for (int T : {1, 4, 5, 8, 9, 16, 24, 32}) {
            std::vector<Bf16> hx(std::size_t(T) * K);
            for (auto& v : hx) v = bf(dist(rng));
            DeviceBuffer dx = upload(hx);
            DeviceBuffer d_ref(std::size_t(T) * N * 4), d_got(std::size_t(T) * N * 4);
            linear_bf16(static_cast<const Bf16*>(dx.p), T, w_raw,
                        linear_store_f32(static_cast<float*>(d_ref.p)), nullptr, nullptr, 0, s);
            linear_bf16(static_cast<const Bf16*>(dx.p), T, w_lbf,
                        linear_store_f32(static_cast<float*>(d_got.p)), nullptr, nullptr, 0, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto ref = download<float>(d_ref.p, std::size_t(T) * N);
            const auto got = download<float>(d_got.p, std::size_t(T) * N);
            check(std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0,
                  "LBF12 vs raw BF16 not bit-exact for " + std::to_string(N) + "x" +
                      std::to_string(K) + " T=" + std::to_string(T));
            // Spot-check row 0 & row 1 against host FP64 reference.
            for (int r : {0, 1}) {
                double acc = 0.0, mag = 0.0;
                for (int c = 0; c < K; ++c) {
                    const double p = double(bf(hx[c])) * double(bf(hw[std::size_t(r) * K + c]));
                    acc += p;
                    mag += std::abs(p);
                }
                check(std::abs(double(got[r]) - acc) <= 1e-4 * mag + 1e-5,
                      "LBF12/BF16 MMA value mismatch vs host FP64");
            }
        }
    }

    // 2. Fused LBF12 `linear_bf16_gate_down` (T = 1, 4, 8, 16, 32).
    {
        constexpr int G = 512, D = 768, K = 3072;
        std::vector<Bf16> hg(std::size_t(G) * K), hd(std::size_t(D) * K);
        for (auto& v : hg) v = bf(dist(rng));
        for (auto& v : hd) v = bf(dist(rng));
        DeviceBuffer dwg, dsmg, decg, debg, dwd, dsmd, decd, debd;
        Bf16Weight wg_raw{}, wg_lbf{}, wd_raw{}, wd_lbf{};
        make_lbf12(hg, G, K, dwg, dsmg, decg, debg, wg_raw, wg_lbf);
        make_lbf12(hd, D, K, dwd, dsmd, decd, debd, wd_raw, wd_lbf);
        for (int T : {1, 4, 8, 16, 32}) {
            std::vector<Bf16> hx(std::size_t(T) * K);
            for (auto& v : hx) v = bf(dist(rng));
            DeviceBuffer dx = upload(hx);
            DeviceBuffer r_ref(std::size_t(T) * G * 4), r_got(std::size_t(T) * G * 4);
            DeviceBuffer h_ref(std::size_t(T) * D * 2), h_got(std::size_t(T) * D * 2);
            linear_bf16(static_cast<const Bf16*>(dx.p), T, wg_lbf,
                        linear_store_f32(static_cast<float*>(r_ref.p)), nullptr, nullptr, 0, s);
            linear_bf16(static_cast<const Bf16*>(dx.p), T, wd_lbf,
                        linear_store_bf16(static_cast<Bf16*>(h_ref.p)), nullptr, nullptr, 0, s);
            linear_bf16_gate_down(static_cast<const Bf16*>(dx.p), T, wg_lbf, wd_lbf,
                                  static_cast<float*>(r_got.p), static_cast<Bf16*>(h_got.p),
                                  nullptr, nullptr, 0, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto rr = download<float>(r_ref.p, std::size_t(T) * G);
            const auto rg = download<float>(r_got.p, std::size_t(T) * G);
            const auto hr = download<Bf16>(h_ref.p, std::size_t(T) * D);
            const auto hg2 = download<Bf16>(h_got.p, std::size_t(T) * D);
            for (std::size_t i = 0; i < rr.size(); ++i) {
                check(std::fabs(rr[i] - rg[i]) <= 1e-4f * std::max(1.0f, std::fabs(rr[i])),
                      "linear_bf16_gate_down router mismatch");
            }
            for (std::size_t i = 0; i < hr.size(); ++i) {
                check(std::fabs(bf(hr[i]) - bf(hg2[i])) <= 2e-2f * std::max(1.0f, std::fabs(bf(hr[i]))),
                      "linear_bf16_gate_down h_lat mismatch");
            }
        }
    }

    // 3. Fused `linear_bf16_gdp_decay_beta_gating` across T = 1, 4, 8, 16, 32, 64 (GEMV, MMA, cuBLASLt!).
    {
        constexpr int H = 12, N = 4 * H, K = 3072;
        std::vector<Bf16> hw(std::size_t(N) * K);
        std::vector<float> h_alog(H), h_dt(H);
        for (auto& v : hw) v = bf(dist(rng) * 0.1f);
        for (int i = 0; i < H; ++i) {
            h_alog[i] = -1.5f + 0.2f * i;
            h_dt[i]   = -0.5f + 0.1f * i;
        }
        DeviceBuffer dw, dsm, dec, deb;
        Bf16Weight w_raw{}, w_lbf{};
        make_lbf12(hw, N, K, dw, dsm, dec, deb, w_raw, w_lbf);
        DeviceBuffer d_alog = upload(h_alog), d_dt = upload(h_dt);
        DeviceBuffer ws(linear_bf16_workspace_bytes(N, K, LinearEpilogue::ClampedRelu2, 64));

        for (int T : {1, 4, 8, 16, 32, 64}) {
            std::vector<Bf16> hx(std::size_t(T) * K);
            for (auto& v : hx) v = bf(dist(rng));
            DeviceBuffer dx = upload(hx);
            DeviceBuffer d_g(std::size_t(T) * H * 4), d_b(std::size_t(T) * 3 * H * 4);
            linear_bf16_gdp_decay_beta_gating(static_cast<const Bf16*>(dx.p), T, w_lbf,
                                              static_cast<const float*>(d_alog.p),
                                              static_cast<const float*>(d_dt.p),
                                              static_cast<float*>(d_g.p),
                                              static_cast<float*>(d_b.p), &cublas, ws.p, ws.bytes, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto gg = download<float>(d_g.p, std::size_t(T) * H);
            const auto gb = download<float>(d_b.p, std::size_t(T) * 3 * H);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < N; ++r) {
                    double dot = 0.0;
                    for (int c = 0; c < K; ++c) {
                        dot += double(bf(hx[std::size_t(t) * K + c])) *
                               double(bf(hw[std::size_t(r) * K + c]));
                    }
                    if (r < H) {
                        const double x  = dot + h_dt[r];
                        const double sp = (x <= 20.0) ? std::log1p(std::exp(x)) : x;
                        const double ref = -std::exp(double(h_alog[r])) * sp;
                        check(std::abs(double(gg[t * H + r]) - ref) <=
                                  2e-3 * std::max(1.0, std::abs(ref)),
                              "gdp_decay_beta_gating g mismatch at T=" + std::to_string(T));
                    } else {
                        const double ref = 1.0 / (1.0 + std::exp(-dot));
                        check(std::abs(double(gb[t * 3 * H + (r - H)]) - ref) <= 2e-3,
                              "gdp_decay_beta_gating beta mismatch at T=" + std::to_string(T));
                    }
                }
            }
        }
    }

    // 4. Fused `linear_mxfp8_plus_bf16` (shared_w2 + up_proj) across T = 1, 2, 4, 5, 8, 16.
    {
        constexpr int N = 3072, K_mx = 2048, K_bf = 384;
        std::vector<Bf16> h_mx(std::size_t(N) * K_mx), h_bf(std::size_t(N) * K_bf);
        for (auto& v : h_mx) v = bf(dist(rng) * 0.2f);
        for (auto& v : h_bf) v = bf(dist(rng) * 0.2f);
        Quantized qmx(Format::Fp8, N, K_mx);
        {
            const DeviceBuffer dwm = upload(h_mx);
            qmx.quantize(dwm.p, nullptr, s);
        }
        DeviceBuffer dwb, dsm, dec, deb;
        Bf16Weight w_raw{}, w_lbf{};
        make_lbf12(h_bf, N, K_bf, dwb, dsm, dec, deb, w_raw, w_lbf);
        DeviceBuffer ws(linear_mxfp8_workspace_bytes(K_mx, 16));
        for (int T : {1, 2, 4, 5, 8, 16}) {
            std::vector<Bf16> hx_mx(std::size_t(T) * K_mx), hx_bf(std::size_t(T) * K_bf);
            for (auto& v : hx_mx) v = bf(dist(rng));
            for (auto& v : hx_bf) v = bf(dist(rng));
            DeviceBuffer dxm = upload(hx_mx), dxb = upload(hx_bf);
            DeviceBuffer d_ref(std::size_t(T) * N * 2), d_got(std::size_t(T) * N * 2);
            linear_mxfp8(static_cast<const Bf16*>(dxm.p), T, qmx.fp8(),
                         linear_store_bf16(static_cast<Bf16*>(d_ref.p)), ws.p, ws.bytes, s);
            linear_bf16(static_cast<const Bf16*>(dxb.p), T, w_lbf,
                        linear_add_bf16(static_cast<Bf16*>(d_ref.p)), &cublas, ws.p, ws.bytes, s);
            linear_mxfp8_plus_bf16(static_cast<const Bf16*>(dxm.p), qmx.fp8(),
                                   static_cast<const Bf16*>(dxb.p), w_lbf, T,
                                   static_cast<Bf16*>(d_got.p), &cublas, ws.p, ws.bytes, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto r_h = download<Bf16>(d_ref.p, std::size_t(T) * N);
            const auto g_h = download<Bf16>(d_got.p, std::size_t(T) * N);
            double num = 0.0, den = 0.0;
            for (std::size_t i = 0; i < r_h.size(); ++i) {
                const double a = bf(r_h[i]), b = bf(g_h[i]);
                num += (a - b) * (a - b);
                den += a * a + 1e-9;
            }
            check(std::sqrt(num / den) < 1e-2,
                  "linear_mxfp8_plus_bf16 mismatch at T=" + std::to_string(T));
        }
    }

    // 5. Fused `linear_clamped_relu2_mxfp8` across T = 4, 16, 32, 128, 512, 1024 (all 4 GEMM paths!).
    {
        constexpr int N = 2048, K = 3072;
        std::vector<Bf16> hw(std::size_t(N) * K);
        for (auto& v : hw) v = bf(dist(rng) * 0.1f);
        Quantized qmx(Format::Fp8, N, K);
        {
            const DeviceBuffer dw = upload(hw);
            qmx.quantize(dw.p, nullptr, s);
        }
        DeviceBuffer ws(linear_mxfp8_workspace_bytes(K, 1024));
        for (int T : {4, 16, 32, 128, 512, 1024}) {
            std::vector<Bf16> hx(std::size_t(T) * K);
            for (auto& v : hx) v = bf(dist(rng));
            DeviceBuffer dx = upload(hx);
            DeviceBuffer d_bf(std::size_t(T) * N * 2);
            DeviceBuffer d_c_ref(std::size_t(T) * N), d_s_ref(std::size_t(T) * (N / 32));
            DeviceBuffer d_c_got(std::size_t(T) * N), d_s_got(std::size_t(T) * (N / 32));

            linear_mxfp8(static_cast<const Bf16*>(dx.p), T, qmx.fp8(),
                         linear_clamped_relu2(static_cast<Bf16*>(d_bf.p)), ws.p, ws.bytes, s,
                         Mxfp8LinearPath::A8);
            quantize_activations_mxfp8(static_cast<const Bf16*>(d_bf.p), T, N,
                                       static_cast<std::uint8_t*>(d_c_ref.p),
                                       static_cast<std::uint8_t*>(d_s_ref.p), s);
            linear_mxfp8(static_cast<const Bf16*>(dx.p), T, qmx.fp8(),
                         linear_clamped_relu2_mxfp8(static_cast<std::uint8_t*>(d_c_got.p),
                                                    static_cast<std::uint8_t*>(d_s_got.p)),
                         ws.p, ws.bytes, s, Mxfp8LinearPath::A8);
            CUDA_CHECK(cudaStreamSynchronize(s));

            const auto cr = download<std::uint8_t>(d_c_ref.p, std::size_t(T) * N);
            const auto sr = download<std::uint8_t>(d_s_ref.p, std::size_t(T) * (N / 32));
            const auto cg = download<std::uint8_t>(d_c_got.p, std::size_t(T) * N);
            const auto sg = download<std::uint8_t>(d_s_got.p, std::size_t(T) * (N / 32));
            double num = 0.0, den = 0.0;
            for (std::size_t i = 0; i < cr.size(); ++i) {
                const double a = e4m3(cr[i]) * std::ldexp(1.0, int(sr[i / 32]) - 127);
                const double b = e4m3(cg[i]) * std::ldexp(1.0, int(sg[i / 32]) - 127);
                num += (a - b) * (a - b);
                den += a * a + 1e-9;
            }
            const double rl2 = std::sqrt(num / den);
            check(rl2 < 0.02, "fused linear_clamped_relu2_mxfp8 mismatch at T=" +
                                  std::to_string(T) + " rel_l2=" + std::to_string(rl2));
        }
    }
    std::printf("[PASS] lbf12_and_fused_linears (LBF12 T=1..32, gate_down, gdp_gating, mxfp8+bf16, relu2->mxfp8)\n");
}

void test_bf16_non3072_k_guards(cudaStream_t s) {
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    CublasLtContext cublas;

    auto make_lbf12 = [&](const std::vector<Bf16>& hw, int N, int K, DeviceBuffer& dw,
                          DeviceBuffer& dsm, DeviceBuffer& dec, DeviceBuffer& deb,
                          Bf16Weight& w_raw, Bf16Weight& w_lbf) {
        dw  = upload(hw);
        dsm = DeviceBuffer(std::size_t(N) * K);
        dec = DeviceBuffer(std::size_t(N) * (K / 2));
        deb = DeviceBuffer(std::size_t(N) * (K / 32));
        pack_bf16_to_lbf12(static_cast<const Bf16*>(dw.p), N, K,
                           static_cast<std::uint8_t*>(dsm.p), static_cast<std::uint8_t*>(dec.p),
                           static_cast<std::uint8_t*>(deb.p), s);
        w_raw = {static_cast<const Bf16*>(dw.p), N, K};
        w_lbf = {static_cast<const Bf16*>(dw.p), N, K,
                 static_cast<const std::uint8_t*>(dsm.p),
                 static_cast<const std::uint8_t*>(dec.p),
                 static_cast<const std::uint8_t*>(deb.p)};
    };

    auto verify_vs_host = [&](const std::vector<Bf16>& hx, const std::vector<Bf16>& hw,
                              const std::vector<float>& got, int T, int N, int K,
                              const std::string& tag) {
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < N; ++r) {
                double acc = 0.0, mag = 0.0;
                for (int c = 0; c < K; ++c) {
                    const double p = double(bf(hx[std::size_t(t) * K + c])) *
                                     double(bf(hw[std::size_t(r) * K + c]));
                    acc += p;
                    mag += std::abs(p);
                }
                const double err = std::abs(double(got[std::size_t(t) * N + r]) - acc);
                check(err <= 1e-4 * mag + 1e-5,
                      tag + " mismatch at t=" + std::to_string(t) + " r=" + std::to_string(r) +
                          " got=" + std::to_string(got[std::size_t(t) * N + r]) +
                          " ref=" + std::to_string(acc));
            }
        }
    };

    // 1. K = 5632 (5632 % 48 == 16 != 0, 5632 % 32 == 0) with narrow N <= 64 and N <= 768.
    //    Must bypass TwoPacks (K=3072) and KS=6 (K % 48 == 0), falling back cleanly to KS=4.
    for (int N : {48, 512, 768}) {
        constexpr int K = 5632;
        std::vector<Bf16> hw(std::size_t(N) * K);
        for (auto& v : hw) v = bf(dist(rng));
        DeviceBuffer dw, dsm, dec, deb;
        Bf16Weight w_raw{}, w_lbf{};
        make_lbf12(hw, N, K, dw, dsm, dec, deb, w_raw, w_lbf);
        for (int T : {1, 4, 16, 24}) {
            std::vector<Bf16> hx(std::size_t(T) * K);
            for (auto& v : hx) v = bf(dist(rng));
            DeviceBuffer dx = upload(hx);
            DeviceBuffer d_raw(std::size_t(T) * N * 4), d_lbf(std::size_t(T) * N * 4);
            linear_bf16(static_cast<const Bf16*>(dx.p), T, w_raw,
                        linear_store_f32(static_cast<float*>(d_raw.p)), nullptr, nullptr, 0, s);
            linear_bf16(static_cast<const Bf16*>(dx.p), T, w_lbf,
                        linear_store_f32(static_cast<float*>(d_lbf.p)), nullptr, nullptr, 0, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto ref = download<float>(d_raw.p, std::size_t(T) * N);
            const auto got = download<float>(d_lbf.p, std::size_t(T) * N);
            check(std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0,
                  "K=5632 LBF12 vs raw BF16 not bit-exact for N=" + std::to_string(N) +
                      " T=" + std::to_string(T));
            // Verify first/last rows and tail tokens against host FP64 (catches any dropped K tail).
            for (int t : {0, T - 1}) {
                for (int r : {0, N / 2, N - 1}) {
                    double acc = 0.0, mag = 0.0;
                    for (int c = 0; c < K; ++c) {
                        const double p = double(bf(hx[std::size_t(t) * K + c])) *
                                         double(bf(hw[std::size_t(r) * K + c]));
                        acc += p;
                        mag += std::abs(p);
                    }
                    check(std::abs(double(got[std::size_t(t) * N + r]) - acc) <= 1e-4 * mag + 1e-5,
                          "K=5632 value mismatch vs FP64 for N=" + std::to_string(N) +
                              " T=" + std::to_string(T));
                }
            }
        }
    }

    // 2. K % 32 != 0 shapes: K=560 (%16==0 -> KS=2), K=520 (%8==0 -> KS=1), across T=1, 4, 20
    //    (T=20 exercises the 17..32 chunked GEMV fallback too!).
    for (int K : {560, 520}) {
        constexpr int N = 64;
        std::vector<Bf16> hw(std::size_t(N) * K);
        for (auto& v : hw) v = bf(dist(rng));
        DeviceBuffer dw = upload(hw);
        const Bf16Weight w{static_cast<const Bf16*>(dw.p), N, K};
        for (int T : {1, 4, 20}) {
            std::vector<Bf16> hx(std::size_t(T) * K);
            for (auto& v : hx) v = bf(dist(rng));
            DeviceBuffer dx = upload(hx);
            DeviceBuffer d_out(std::size_t(T) * N * 4);
            linear_bf16(static_cast<const Bf16*>(dx.p), T, w,
                        linear_store_f32(static_cast<float*>(d_out.p)), nullptr, nullptr, 0, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            verify_vs_host(hx, hw, download<float>(d_out.p, std::size_t(T) * N), T, N, K,
                           "K=" + std::to_string(K) + " T=" + std::to_string(T));
        }
    }

    // 3. K % 8 != 0 (K = 100): falls back to cuBLASLt when provided, throws clearly when nullptr.
    {
        constexpr int N = 32, K = 100, T = 4;
        std::vector<Bf16> hw(std::size_t(N) * K), hx(std::size_t(T) * K);
        for (auto& v : hw) v = bf(dist(rng));
        for (auto& v : hx) v = bf(dist(rng));
        DeviceBuffer dw = upload(hw), dx = upload(hx), d_out(std::size_t(T) * N * 4);
        const Bf16Weight w{static_cast<const Bf16*>(dw.p), N, K};
        bool threw = false;
        try {
            linear_bf16(static_cast<const Bf16*>(dx.p), T, w,
                        linear_store_f32(static_cast<float*>(d_out.p)), nullptr, nullptr, 0, s);
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "K % 8 != 0 without cublas must throw");
        const std::size_t ws_bytes =
            linear_bf16_workspace_bytes(N, K, LinearEpilogue::StoreF32, T);
        check(ws_bytes > 0, "K % 8 != 0 workspace bytes must be non-zero");
        DeviceBuffer ws(ws_bytes);
        linear_bf16(static_cast<const Bf16*>(dx.p), T, w,
                    linear_store_f32(static_cast<float*>(d_out.p)), &cublas, ws.p, ws.bytes, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        verify_vs_host(hx, hw, download<float>(d_out.p, std::size_t(T) * N), T, N, K, "K=100");
    }

    // 4. Fused GDP decay/beta gating with non-3072 K = 5632 (MMA at T=20) and K = 520 (chunked
    //    zero-workspace GEMV at T=20!).
    for (int K : {5632, 520}) {
        constexpr int H = 12, N = 4 * H;
        std::vector<Bf16> hw(std::size_t(N) * K);
        std::vector<float> h_alog(H), h_dt(H);
        for (auto& v : hw) v = bf(dist(rng) * 0.1f);
        for (int i = 0; i < H; ++i) {
            h_alog[i] = -1.5f + 0.2f * i;
            h_dt[i]   = -0.5f + 0.1f * i;
        }
        DeviceBuffer dw = upload(hw), d_alog = upload(h_alog), d_dt = upload(h_dt);
        const Bf16Weight w{static_cast<const Bf16*>(dw.p), N, K};
        for (int T : {1, 4, 20}) {
            std::vector<Bf16> hx(std::size_t(T) * K);
            for (auto& v : hx) v = bf(dist(rng));
            DeviceBuffer dx = upload(hx);
            DeviceBuffer d_g(std::size_t(T) * H * 4), d_b(std::size_t(T) * 3 * H * 4);
            linear_bf16_gdp_decay_beta_gating(static_cast<const Bf16*>(dx.p), T, w,
                                              static_cast<const float*>(d_alog.p),
                                              static_cast<const float*>(d_dt.p),
                                              static_cast<float*>(d_g.p),
                                              static_cast<float*>(d_b.p), nullptr, nullptr, 0, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto gg = download<float>(d_g.p, std::size_t(T) * H);
            const auto gb = download<float>(d_b.p, std::size_t(T) * 3 * H);
            for (int t : {0, T - 1}) {
                for (int r = 0; r < N; ++r) {
                    double dot = 0.0;
                    for (int c = 0; c < K; ++c) {
                        dot += double(bf(hx[std::size_t(t) * K + c])) *
                               double(bf(hw[std::size_t(r) * K + c]));
                    }
                    if (r < H) {
                        const double x   = dot + h_dt[r];
                        const double sp  = (x <= 20.0) ? std::log1p(std::exp(x)) : x;
                        const double ref = -std::exp(double(h_alog[r])) * sp;
                        check(std::abs(double(gg[t * H + r]) - ref) <=
                                  2e-3 * std::max(1.0, std::abs(ref)),
                              "K=" + std::to_string(K) + " gdp_decay_beta_gating g mismatch");
                    } else {
                        const double ref = 1.0 / (1.0 + std::exp(-dot));
                        check(std::abs(double(gb[t * 3 * H + (r - H)]) - ref) <= 2e-3,
                              "K=" + std::to_string(K) + " gdp_decay_beta_gating beta mismatch");
                    }
                }
            }
        }
    }

    {
        constexpr int G = 512, D = 768, K = 5632, T = 4;
        std::vector<Bf16> hg(std::size_t(G) * K), hd(std::size_t(D) * K), hx(std::size_t(T) * K);
        for (auto& v : hg) v = bf(dist(rng));
        for (auto& v : hd) v = bf(dist(rng));
        for (auto& v : hx) v = bf(dist(rng));
        DeviceBuffer dwg = upload(hg), dwd = upload(hd), dx = upload(hx);
        const Bf16Weight wg{static_cast<const Bf16*>(dwg.p), G, K};
        const Bf16Weight wd{static_cast<const Bf16*>(dwd.p), D, K};
        DeviceBuffer r_out(std::size_t(T) * G * 4), h_out(std::size_t(T) * D * 2);
        linear_bf16_gate_down(static_cast<const Bf16*>(dx.p), T, wg, wd,
                              static_cast<float*>(r_out.p), static_cast<Bf16*>(h_out.p),
                              nullptr, nullptr, 0, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        const auto ro = download<float>(r_out.p, std::size_t(T) * G);
        const auto ho = download<Bf16>(h_out.p, std::size_t(T) * D);
        double dot_g = 0.0, mag_g = 0.0, dot_d = 0.0, mag_d = 0.0;
        for (int c = 0; c < K; ++c) {
            const double xv = double(bf(hx[c]));
            const double pg = xv * double(bf(hg[c]));
            const double pd = xv * double(bf(hd[c]));
            dot_g += pg; mag_g += std::abs(pg);
            dot_d += pd; mag_d += std::abs(pd);
        }
        check(std::abs(double(ro[0]) - dot_g) <= 1e-4 * mag_g + 1e-5,
              "K=5632 gate_down router mismatch");
        check(std::abs(double(bf(ho[0])) - dot_d) <= 2e-2 * std::max(1.0, std::abs(dot_d)),
              "K=5632 gate_down h_lat mismatch");
    }

    std::printf("[PASS] bf16_non3072_k_guards (K=5632, K=560, K=520, K=100, gdp_gating, gate_down)\n");
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string_view mode = argc > 1 ? argv[1] : "";
    cudaStream_t s              = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    if (mode == "--bench" && argc == 2) {
        bench(s);
    } else if (mode == "--error" && argc == 3) {
        checkpoint_error(argv[2], s);
    } else if (mode == "--screen-stress" && argc == 2) {
        test_screened_head(s, /*run_100k_stress=*/true);
    } else if (argc == 1) {
        for (auto f : {Format::Q5, Format::Q6, Format::Q6Split, Format::Nvfp4}) {
            test_format(f, 1031, 3072, s);  // a row count no launch shape divides
            test_format(f, 515, 768, s);    // fewer blocks per row than lanes in a warp
        }
        test_nvfp4_four_over_six(s);
        test_lbf12_and_fused_linears(s);
        test_bf16_non3072_k_guards(s);
        test_screened_head(s, /*run_100k_stress=*/true);
    } else {
        std::fprintf(stderr, "usage: test_lowbit [--bench | --screen-stress | --error MODEL_DIR]\n");
        return 2;
    }
    CUDA_CHECK(cudaStreamDestroy(s));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
