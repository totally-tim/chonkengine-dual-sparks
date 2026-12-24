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

enum class Format { Fp8, Q6, Nvfp4, Q6Split };
constexpr Format kFormats[]   = {Format::Fp8, Format::Q6, Format::Nvfp4};
constexpr const char* kName[] = {"fp8", "q6", "nvfp4", "q6s"};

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
                                                                    : codes_offset() + e / 2 + e / 16);
        buf   = DeviceBuffer(bytes * copies);
    }
    static std::size_t align(std::size_t v) { return (v + 255) / 256 * 256; }
    std::size_t codes_offset() const { return align(std::size_t(n) * 4); }  // after the row scales
    std::uint8_t* base(int c) const { return static_cast<std::uint8_t*>(buf.p) + bytes * c; }
    Mxfp8Weight fp8(int c = 0) const { return {base(c), base(c) + std::size_t(n) * k, n, k}; }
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
            } else if (format == Format::Q6) {
                const auto q = q6();
                const int lo = (h[offset(q.lo4) + i / 2] >> (i % 2 * 4)) & 15;
                const int hi = (h[offset(q.hi2) + i / 4] >> (i % 4 * 2)) & 3;
                w[i] = float((hi << 4 | lo) - 32) * e4m3(h[offset(q.scales) + blk]) * rows[i / k];
            } else if (format == Format::Q6Split) {
                static constexpr int kBase[8] = {-3, 4, 12, 20, 28, -11, -19, -27};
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
                ref = relu2(float(ref));
                tol = 1e-2 * ref + 1e-4;  // BF16 rounding before and after the square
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

    const double limit = (f == Format::Q6 || f == Format::Q6Split) ? 0.025 : 0.11;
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
    for (int T : {1, 2, 3, 4, 5, 8, 9, 13, 32}) {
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
        for (int T = 1; T <= 4; ++T) {
            std::vector<float> us[3];
            for (int rep = 0; rep < 41; ++rep) {
                for (int f = 0; f < 3; ++f) {  // interleaved, so other GPU load hits all formats alike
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
            for (int f = 0; f < 3; ++f) {
                std::sort(us[f].begin(), us[f].end());
                const float med = us[f][us[f].size() / 2];
                std::printf("%s,%d,%d,%d,%s,%.1f,%d,%.1f,%.1f,%.0f\n", sh.name, sh.n, sh.k, sh.layers,
                            kName[f], q[f].bytes / 1048576.0, T, us[f][0], med, med * sh.layers);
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
    std::printf("group,tensor,rows,cols,fp8,q6,nvfp4,q6_vs_fp8,nvfp4_vs_fp8\n");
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
        std::vector<float> deq[3];
        for (int f = 0; f < 3; ++f) {
            Quantized q(kFormats[f], n, k);
            q.quantize(dw.p, scaled ? static_cast<const float*>(dq.p) : nullptr, s);
            deq[f] = q.dequantize();
        }
        const auto err = [&](int f, const std::vector<float>& to) { return rel_l2(deq[f].data(), to.data(), to.size()); };
        std::printf("%s,%s,%d,%d,%.5f,%.5f,%.5f,%.5f,%.5f\n", t.group.c_str(), t.name.c_str(), n, k, err(0, want),
                    err(1, want), err(2, want), err(1, deq[0]), err(2, deq[0]));
        std::fflush(stdout);
    }
}

// Compare top-64 exactness between screened and full Q6Split logits (0-ULP bit-exact on both
// token_id and FP32 logit, lower id breaks ties). Returns number of mismatched top-64 slots.
int check_top64_exact(const float* ref, const float* got, int n, int T) {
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
        const int topk = std::min(64, n);
        std::partial_sort(r_idx.begin(), r_idx.begin() + topk, r_idx.end(), cmp_r);
        std::partial_sort(g_idx.begin(), g_idx.begin() + topk, g_idx.end(), cmp_g);
        for (int j = 0; j < topk; ++j) {
            if (r_idx[j] != g_idx[j]) {
                ++mismatches;
                continue;
            }
            std::uint32_t rb = 0, gb = 0;
            std::memcpy(&rb, &rp[r_idx[j]], 4);
            std::memcpy(&gb, &gp[g_idx[j]], 4);
            if (rb != gb) ++mismatches;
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

    const std::size_t ws_bytes = linear_q6_split_screened_workspace_bytes(N, 8);
    DeviceBuffer ws(ws_bytes);
    DeviceBuffer out_ref(std::size_t(8) * N * sizeof(float));
    DeviceBuffer out_scr(std::size_t(8) * N * sizeof(float));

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
                // Degenerate all-zero activation (tests lower-ID tie breaking!).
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

    // 1. Exact Top-64 parity across T = 1, 2, 3, 4, 5, 8 and all 4 activation regimes.
    for (int T : {1, 2, 3, 4, 5, 8}) {
        for (int mode = 0; mode < 4; ++mode) {
            const auto hx        = make_activations(T, mode, T * 10 + mode);
            const DeviceBuffer dx = upload(hx);
            const auto* xp        = static_cast<const Bf16*>(dx.p);
            linear_q6_split(xp, T, q6s.q6_split(), linear_store_f32(static_cast<float*>(out_ref.p)), s);
            linear_q6_split_screened(xp, T, q6s.q6_split(), static_cast<float*>(out_scr.p), nullptr,
                                     ws.p, ws.bytes, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto ref = download<float>(out_ref.p, std::size_t(T) * N);
            const auto got = download<float>(out_scr.p, std::size_t(T) * N);
            const int mm   = check_top64_exact(ref.data(), got.data(), N, T);
            check(mm == 0, "screened top-64 mismatch at T=" + std::to_string(T) +
                               " mode=" + std::to_string(mode) + " mm=" + std::to_string(mm));
            if (T == 1 && mode == 0) {
                // Known-bad control: corrupting a top-64 logit must fail check_top64_exact.
                auto bad = got;
                const int argmax0 = static_cast<int>(
                    std::max_element(ref.begin(), ref.begin() + N) - ref.begin());
                bad[argmax0] -= 100.0f;
                check(check_top64_exact(ref.data(), bad.data(), N, 1) > 0,
                      "check_top64_exact cannot fail");
            }
        }
    }

    // 2. All-ones HeadTiles (TP=2 unconstrained BatchStepRunner path) + Sparse HeadTiles (grammar).
    {
        const auto hx         = make_activations(4, 1, 777);
        const DeviceBuffer dx = upload(hx);
        const auto* xp        = static_cast<const Bf16*>(dx.p);

        HeadTiles all_ones{};
        all_ones.select(nullptr, 0);
        DeviceBuffer d_all(sizeof(HeadTiles));
        CUDA_CHECK(cudaMemcpy(d_all.p, &all_ones, sizeof(HeadTiles), cudaMemcpyHostToDevice));
        linear_q6_split(xp, 4, q6s.q6_split(), linear_store_f32(static_cast<float*>(out_ref.p)), s);
        linear_q6_split_screened(xp, 4, q6s.q6_split(), static_cast<float*>(out_scr.p),
                                 static_cast<const HeadTiles*>(d_all.p), ws.p, ws.bytes, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        const auto ref = download<float>(out_ref.p, std::size_t(4) * N);
        const auto got = download<float>(out_scr.p, std::size_t(4) * N);
        check(check_top64_exact(ref.data(), got.data(), N, 4) == 0, "all-ones HeadTiles mismatch");

        // Sparse grammar mask: only 19 scattered tiles active (including low-logit rows!).
        HeadTiles sparse{};
        std::memset(&sparse, 0, sizeof(sparse));
        std::vector<int> active_tiles = {0, 3, 17, 128, 511, 1024, 2047, 3000, 4095};
        for (int tl : active_tiles) {
            sparse.bits[tl >> 5] |= static_cast<std::int32_t>(1u << (tl & 31));
        }
        DeviceBuffer d_sparse(sizeof(HeadTiles));
        CUDA_CHECK(cudaMemcpy(d_sparse.p, &sparse, sizeof(HeadTiles), cudaMemcpyHostToDevice));

        std::vector<float> sentinel(std::size_t(4) * N, 1234.5f);
        CUDA_CHECK(cudaMemcpy(out_scr.p, sentinel.data(), sentinel.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
        linear_q6_split_screened(xp, 4, q6s.q6_split(), static_cast<float*>(out_scr.p),
                                 static_cast<const HeadTiles*>(d_sparse.p), ws.p, ws.bytes, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        const auto got_sp = download<float>(out_scr.p, std::size_t(4) * N);
        for (int t = 0; t < 4; ++t) {
            for (int tl : active_tiles) {
                for (int r = tl * HeadTiles::kRows; r < (tl + 1) * HeadTiles::kRows; ++r) {
                    const std::size_t idx = std::size_t(t) * N + r;
                    std::uint32_t rb = 0, gb = 0;
                    std::memcpy(&rb, &ref[idx], 4);
                    std::memcpy(&gb, &got_sp[idx], 4);
                    check(rb == gb, "sparse HeadTiles active tile exact mismatch");
                }
            }
            // Inactive tile must remain untouched.
            check(got_sp[std::size_t(t) * N + 2 * HeadTiles::kRows] == 1234.5f,
                  "sparse HeadTiles wrote inactive tile");
        }
    }

    // 3. CUDA Graph capture & replay with two distinct activations (zero re-capture).
    {
        const auto hx1        = make_activations(4, 0, 1111);
        const auto hx2        = make_activations(4, 2, 2222);
        DeviceBuffer dx       = upload(hx1);
        HeadTiles all_ones{};
        all_ones.select(nullptr, 0);
        DeviceBuffer d_tiles(sizeof(HeadTiles));
        CUDA_CHECK(cudaMemcpy(d_tiles.p, &all_ones, sizeof(HeadTiles), cudaMemcpyHostToDevice));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
        linear_q6_split_screened(static_cast<const Bf16*>(dx.p), 4, q6s.q6_split(),
                                 static_cast<float*>(out_scr.p),
                                 static_cast<const HeadTiles*>(d_tiles.p), ws.p, ws.bytes, s);
        CUDA_CHECK(cudaStreamEndCapture(s, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay 1 (hx1)
        CUDA_CHECK(cudaGraphLaunch(exec, s));
        linear_q6_split(static_cast<const Bf16*>(dx.p), 4, q6s.q6_split(),
                        linear_store_f32(static_cast<float*>(out_ref.p)), s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        check(check_top64_exact(download<float>(out_ref.p, std::size_t(4) * N).data(),
                                download<float>(out_scr.p, std::size_t(4) * N).data(), N, 4) == 0,
              "CUDA graph replay 1 mismatch");

        // Replay 2 (overwrite dx with hx2, no re-capture)
        CUDA_CHECK(cudaMemcpyAsync(dx.p, hx2.data(), hx2.size() * sizeof(Bf16),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaGraphLaunch(exec, s));
        linear_q6_split(static_cast<const Bf16*>(dx.p), 4, q6s.q6_split(),
                        linear_store_f32(static_cast<float*>(out_ref.p)), s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        check(check_top64_exact(download<float>(out_ref.p, std::size_t(4) * N).data(),
                                download<float>(out_scr.p, std::size_t(4) * N).data(), N, 4) == 0,
              "CUDA graph replay 2 mismatch");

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
            total_mm += check_top64_exact(ref.data(), got.data(), N, 8);
        }
        check(total_mm == 0, "100K-top-64 stress mismatches: " + std::to_string(total_mm));
        std::printf("[PASS] screened_head 100K stress: 0 / %d top-64 mismatches (N=%d, K=%d)\n",
                    kBatches * 8 * 64, N, K);
    }

    // 5. Latency A/B: full Q6 vs full Q6Split vs screened Q6Split for T = 1, 2, 4, 8.
    {
        const auto hx         = make_activations(8, 1, 9999);
        const DeviceBuffer dx = upload(hx);
        const auto* xp        = static_cast<const Bf16*>(dx.p);
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        std::printf("lm_head_ab,N,K,T,q6_us,q6s_full_us,q6s_screened_us,speedup_vs_q6\n");
        for (int T : {1, 2, 4, 8}) {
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
    std::printf("[PASS] screened_head N=%d K=%d (T=1..8, HeadTiles, CUDA graph, 0-ULP top-64)\n", N, K);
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
        for (auto f : {Format::Q6, Format::Q6Split, Format::Nvfp4}) {
            test_format(f, 1031, 3072, s);  // a row count no launch shape divides
            test_format(f, 515, 768, s);    // fewer blocks per row than lanes in a warp
        }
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
