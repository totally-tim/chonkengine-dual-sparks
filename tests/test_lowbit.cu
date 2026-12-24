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

enum class Format { Fp8, Q6, Nvfp4 };
constexpr Format kFormats[]   = {Format::Fp8, Format::Q6, Format::Nvfp4};
constexpr const char* kName[] = {"fp8", "q6", "nvfp4"};

// `copies` consecutive matrices in one buffer, as the layers of the trunk are.
struct Quantized {
    Format format;
    int n, k, copies;
    std::size_t bytes;  // per copy
    DeviceBuffer buf;

    Quantized(Format f, int n_, int k_, int copies_ = 1) : format(f), n(n_), k(k_), copies(copies_) {
        const std::size_t e = std::size_t(n) * k;
        bytes = align(f == Format::Fp8  ? e + e / 32
                      : f == Format::Q6 ? codes_offset() + e / 2 + e / 4 + e / 32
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

    const double limit = f == Format::Q6 ? 0.025 : 0.11;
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

}  // namespace

int main(int argc, char** argv) try {
    const std::string_view mode = argc > 1 ? argv[1] : "";
    cudaStream_t s              = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    if (mode == "--bench" && argc == 2) {
        bench(s);
    } else if (mode == "--error" && argc == 3) {
        checkpoint_error(argv[2], s);
    } else if (argc == 1) {
        for (auto f : {Format::Q6, Format::Nvfp4}) {
            test_format(f, 1031, 3072, s);  // a row count no launch shape divides
            test_format(f, 515, 768, s);    // fewer blocks per row than lanes in a warp
        }
    } else {
        std::fprintf(stderr, "usage: test_lowbit [--bench | --error MODEL_DIR]\n");
        return 2;
    }
    CUDA_CHECK(cudaStreamDestroy(s));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
