// Teacher-forced decode-path scorer. Prefills the head of each text, then forces the remaining
// tokens through the trunk's real Pass::Decode (width 1) or Pass::Verify + GDP fold (width 2..8),
// so the T-dependent kernels and formats that serve decode are what gets scored. Read the output
// with scripts/compare_decode_score.py.
#pragma once

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdp/gdp.h"
#include "model/forward.h"
#include "model/state.h"
#include "model/weights.h"
#include "model/workspace.h"
#include "text/frontend.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

extern char** environ;

namespace chonkengine::score {

inline constexpr int kTop             = 256;
inline constexpr int kMaxWidth        = 8;  // workspace max_decode_tokens
inline constexpr int kPrefillChunk    = 2048;
inline constexpr int kMinPrefillChunk = 64;
inline constexpr char kMagic[8]       = {'C', 'H', 'N', 'K', 'D', 'P', 'S', '1'};

struct Options {
    std::vector<std::string> texts;
    std::string out;
    int prefill    = 512;
    int max_tokens = 0;  // scored tokens per text; 0 = whole file
    std::vector<int> widths{1, 4};
    std::string perturb;                // "" | gdp-scale:F | expert-zero:ID
    std::vector<std::string> require;   // PathCounts names that must be non-zero at every width
    std::string command;
};

// On-disk row, little-endian, no padding.
struct Row {
    std::int32_t text;
    std::int32_t width;
    std::int32_t position;  // position of the input token; the row predicts position + 1
    std::int32_t target;
    float nll;
    float tail_logprob;     // log of the mass outside the top 256
    std::int32_t ids[kTop];
    float logprobs[kTop];   // descending
};
static_assert(sizeof(Row) == 24 + 8 * kTop);

inline std::vector<std::string> split_commas(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream in(s);
    for (std::string item; std::getline(in, item, ',');) {
        if (item.empty()) throw std::invalid_argument("empty item in list: " + s);
        out.push_back(item);
    }
    if (out.empty()) throw std::invalid_argument("empty list");
    return out;
}

inline std::string json_str(const std::string& s) {
    static const char* hex = "0123456789abcdef";
    std::string o = "\"";
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        if (c == '"' || c == '\\') {
            o += '\\';
            o += ch;
        } else if (c < 0x20) {
            o += "\\u00";
            o += hex[c >> 4];
            o += hex[c & 15];
        } else {
            o += ch;
        }
    }
    return o + "\"";
}

using NamedCounts = std::vector<std::pair<std::string, std::uint64_t>>;

inline NamedCounts named(const model::PathCounts& p) {
    return {{"dense_nvfp4", p.dense_nvfp4}, {"dense_q5", p.dense_q5},
            {"dense_e2m3", p.dense_e2m3},   {"dense_q6", p.dense_q6},
            {"dense_mxfp8", p.dense_mxfp8}, {"dense_bf16", p.dense_bf16},
            {"head_q2", p.head_q2},         {"moe_decode", p.moe_decode},
            {"moe_prefill", p.moe_prefill}, {"dsa_sparse", p.dsa_sparse},
            {"dsa_dense", p.dsa_dense}};
}

template <class T>
std::vector<T> read_device(const T* src, std::size_t n) {
    std::vector<T> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// Known-bad controls. Both edit a buffer that exists once in every build, so no quantized shadow
// copy can hide the damage.
inline void perturb(const model::ModelWeights& weights, const std::string& spec) {
    const auto colon = spec.find(':');
    if (colon == std::string::npos) throw std::invalid_argument("--perturb needs NAME:VALUE");
    const std::string name = spec.substr(0, colon), value = spec.substr(colon + 1);
    int touched = 0;
    if (name == "gdp-scale") {
        const float f = std::stof(value);
        if (!(f > 0.0f) || f == 1.0f) throw std::invalid_argument("gdp-scale must be > 0 and != 1");
        for (int b = 0; b < dims::kLayers; ++b) {
            const auto& L = weights.layer(b);
            if (L.spec.is_dsa) continue;
            const auto& w = L.gdp.o_norm;
            auto h = read_device(w.data, static_cast<std::size_t>(w.count));
            for (float& v : h) v *= f;
            CUDA_CHECK(cudaMemcpy(const_cast<float*>(w.data), h.data(), h.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
            ++touched;
        }
    } else if (name == "expert-zero") {
        const int e = std::stoi(value);
        if (e < 0 || e >= dims::kExperts) throw std::invalid_argument("expert-zero: bad expert id");
        for (int b = 0; b < dims::kLayers; ++b) {
            const auto& L = weights.layer(b);
            if (L.spec.ffn_kind != dims::FfnKind::Moe) continue;
            const auto& x = L.moe.experts;
            const std::size_t bytes =
                static_cast<std::size_t>(x.inter_dim) * (dims::kExpertLatent / 2);
            CUDA_CHECK(cudaMemset(const_cast<std::uint8_t*>(x.w1) + e * bytes, 0, bytes));
            ++touched;
        }
    } else {
        throw std::invalid_argument("unknown --perturb target: " + name);
    }
    if (touched == 0) throw std::runtime_error("--perturb changed nothing");
    std::cout << "KNOWN-BAD CONTROL: " << spec << " applied to " << touched << " layers\n";
}

inline void fill_row(const float* logits, std::vector<std::int32_t>& order, Row& r) {
    constexpr int V = dims::kVocab;
    float best = logits[0];
    for (int v = 0; v < V; ++v) {
        if (!std::isfinite(logits[v])) throw std::runtime_error("non-finite logit");
        best = std::max(best, logits[v]);
    }
    double sum = 0.0;
    for (int v = 0; v < V; ++v) sum += std::exp(static_cast<double>(logits[v] - best));
    const double lse = best + std::log(sum);

    std::iota(order.begin(), order.end(), 0);
    const auto higher = [&](std::int32_t a, std::int32_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    };
    std::nth_element(order.begin(), order.begin() + kTop, order.end(), higher);
    std::sort(order.begin(), order.begin() + kTop, higher);
    double tail = 0.0;
    for (int i = kTop; i < V; ++i) tail += std::exp(static_cast<double>(logits[order[i]] - best));
    for (int i = 0; i < kTop; ++i) {
        r.ids[i]      = order[i];
        r.logprobs[i] = static_cast<float>(logits[order[i]] - lse);
    }
    r.tail_logprob = static_cast<float>(best + std::log(tail) - lse);
    r.nll          = static_cast<float>(lse - logits[r.target]);
}

inline void run_step(model::Forward& fwd, model::Workspace& ws, const std::vector<std::int32_t>& toks,
                     int begin, int T, model::Pass pass, cudaStream_t stream) {
    std::vector<std::int32_t> pos(static_cast<std::size_t>(T));
    std::iota(pos.begin(), pos.end(), begin);
    CUDA_CHECK(cudaMemcpyAsync(ws.tokens, toks.data() + begin, static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.positions, pos.data(), static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, stream));
    model::StepIo io{};
    io.pass                = pass;
    io.T                   = T;
    io.tokens              = ws.tokens;
    io.positions           = ws.positions;
    io.cold_start          = (begin == 0);
    io.last_position       = begin + T - 1;
    io.compute_logits      = (pass != model::Pass::Prefill);
    io.last_row_only       = false;
    // Full-vocab NLL + tail_logprob require dense logits across all 262K vocab rows; screened
    // top-2048 logits overwrite pruned rows with -1e30f (top-64 parity is checked separately).
    io.allow_screened_head = false;
    fwd.run_trunk(io, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

inline int run(const Options& opt, const model::ModelWeights& weights, model::ModelState& state,
               model::Workspace& ws, model::Forward& fwd, const text::Frontend& frontend,
               cudaStream_t stream) {
    // Validate every input before spending GPU time.
    if (weights.tp_size() != 1) throw std::invalid_argument("--score-text needs --tp-size 1");
    if (opt.out.empty()) throw std::invalid_argument("--score-text needs --score-out FILE");
    if (opt.prefill < 1 || (opt.prefill % kPrefillChunk != 0 &&
                            opt.prefill % kPrefillChunk < kMinPrefillChunk)) {
        throw std::invalid_argument("--score-prefill must leave no prefill chunk under 64 tokens");
    }
    if (opt.max_tokens < 0) throw std::invalid_argument("--score-tokens must be >= 0");
    int step = 1;
    for (std::size_t i = 0; i < opt.widths.size(); ++i) {
        const int w = opt.widths[i];
        if (w < 1 || w > kMaxWidth) throw std::invalid_argument("--score-widths must be in 1..8");
        if (std::count(opt.widths.begin(), opt.widths.end(), w) != 1) {
            throw std::invalid_argument("--score-widths has a duplicate");
        }
        step = std::lcm(step, w);
    }
    for (const auto& need : opt.require) {
        const auto all = named({});
        if (std::none_of(all.begin(), all.end(), [&](const auto& p) { return p.first == need; })) {
            throw std::invalid_argument("--score-require: unknown path " + need);
        }
    }

    struct Text {
        std::string name;
        std::vector<std::int32_t> toks;
        int scored = 0;
    };
    std::vector<Text> texts;
    std::size_t total = 0;
    for (const auto& path : opt.texts) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read --score-text " + path);
        const std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        Text t;
        t.name = std::filesystem::path(path).filename().string();
        t.toks = {dims::kTokBos};
        const auto enc = frontend.tokenize_text(body);
        t.toks.insert(t.toks.end(), enc.begin(), enc.end());
        int avail = static_cast<int>(t.toks.size()) - 1 - opt.prefill;
        if (opt.max_tokens > 0) avail = std::min(avail, opt.max_tokens);
        t.scored = avail > 0 ? (avail / step) * step : 0;
        if (t.scored == 0) throw std::runtime_error(path + " is too short for --score-prefill");
        t.toks.resize(static_cast<std::size_t>(opt.prefill + t.scored + 1));
        if (static_cast<int>(t.toks.size()) > state.capacity()) {
            throw std::runtime_error(path + " needs --ctx >= " + std::to_string(t.toks.size()));
        }
        total += static_cast<std::size_t>(t.scored);
        std::cout << "text " << t.name << ": prefill " << opt.prefill << ", scored " << t.scored << "\n";
        texts.push_back(std::move(t));
    }
    const std::string partial = opt.out + ".partial";
    std::ofstream out(partial, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + partial);

    if (!opt.perturb.empty()) perturb(weights, opt.perturb);

    std::vector<Row> rows;
    rows.reserve(total * opt.widths.size());
    std::vector<float> logits(static_cast<std::size_t>(kMaxWidth) * dims::kVocab);
    std::vector<std::int32_t> order(static_cast<std::size_t>(dims::kVocab));
    std::string paths_json;
    bool missing_path = false;

    for (const int W : opt.widths) {
        NamedCounts ran = named({});
        double nll_sum = 0.0, trunk_s = 0.0;
        for (std::size_t ti = 0; ti < texts.size(); ++ti) {
            const auto& t = texts[ti];
            state.reset(stream);
            for (int b = 0; b < opt.prefill; b += kPrefillChunk) {
                run_step(fwd, ws, t.toks, b, std::min(kPrefillChunk, opt.prefill - b),
                         model::Pass::Prefill, stream);
            }
            const NamedCounts before = named(fwd.path_counts());
            for (int b = opt.prefill; b < opt.prefill + t.scored; b += W) {
                const auto t0 = std::chrono::steady_clock::now();
                run_step(fwd, ws, t.toks, b, W, W == 1 ? model::Pass::Decode : model::Pass::Verify,
                         stream);
                trunk_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                CUDA_CHECK(cudaMemcpy(logits.data(), ws.logits,
                                      static_cast<std::size_t>(W) * dims::kVocab * sizeof(float),
                                      cudaMemcpyDeviceToHost));
                if (W > 1) {
                    // Verify leaves the GDP state untouched; commit all W forced tokens.
                    const kernels::GdpStepControl ctrl{0, 0, W, 0};
                    CUDA_CHECK(cudaMemcpyAsync(state.gdp_control(), &ctrl, sizeof(ctrl),
                                               cudaMemcpyHostToDevice, stream));
                    kernels::gdp_fold(state.gdp_pool(), state.gdp_records(), state.gdp_control(), W,
                                      stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                for (int i = 0; i < W; ++i) {
                    Row& r     = rows.emplace_back();
                    r.text     = static_cast<std::int32_t>(ti);
                    r.width    = W;
                    r.position = b + i;
                    r.target   = t.toks[static_cast<std::size_t>(b + i + 1)];
                    fill_row(logits.data() + static_cast<std::size_t>(i) * dims::kVocab, order, r);
                    nll_sum += r.nll;
                }
            }
            const NamedCounts after = named(fwd.path_counts());
            for (std::size_t i = 0; i < ran.size(); ++i) ran[i].second += after[i].second - before[i].second;
        }
        std::cout << "width " << W << ": rows " << total << ", mean NLL "
                  << nll_sum / static_cast<double>(total) << ", trunk "
                  << 1000.0 * trunk_s / (static_cast<double>(total) / W) << " ms/step\n  paths ran:";
        paths_json += (paths_json.empty() ? "\"" : ",\"") + std::to_string(W) + "\":{";
        for (std::size_t i = 0; i < ran.size(); ++i) {
            std::cout << " " << ran[i].first << "=" << ran[i].second;
            paths_json += (i ? ",\"" : "\"") + ran[i].first + "\":" + std::to_string(ran[i].second);
        }
        paths_json += "}";
        std::cout << std::endl;
        for (const auto& need : opt.require) {
            for (const auto& [name, n] : ran) {
                if (name == need && n == 0) {
                    std::cerr << "FAIL: required path " << need << " did not run at width " << W << "\n";
                    missing_path = true;
                }
            }
        }
    }
    if (missing_path) {
        out.close();
        std::filesystem::remove(partial);
        return 3;
    }

    std::string js = "{\"rows\":" + std::to_string(rows.size()) + ",\"top\":" + std::to_string(kTop) +
                     ",\"vocab\":" + std::to_string(dims::kVocab) +
                     ",\"prefill\":" + std::to_string(opt.prefill) +
                     ",\"perturb\":" + json_str(opt.perturb) + ",\"command\":" + json_str(opt.command) +
                     ",\"paths\":{" + paths_json + "},\"env\":[";
    bool first = true;
    for (char** e = environ; *e; ++e) {
        if (std::strncmp(*e, "CHONKENGINE_", 12) != 0) continue;
        js += (first ? "" : ",") + json_str(*e);
        first = false;
    }
    js += "],\"texts\":[";
    for (std::size_t i = 0; i < texts.size(); ++i) {
        js += (i ? ",{\"name\":" : "{\"name\":") + json_str(texts[i].name) + ",\"tokens\":[";
        for (std::size_t j = 0; j < texts[i].toks.size(); ++j) {
            js += (j ? "," : "") + std::to_string(texts[i].toks[j]);
        }
        js += "]}";
    }
    js += "]}";
    const auto len = static_cast<std::uint32_t>(js.size());
    out.write(kMagic, sizeof(kMagic));
    out.write(reinterpret_cast<const char*>(&len), sizeof(len));
    out.write(js.data(), static_cast<std::streamsize>(js.size()));
    out.write(reinterpret_cast<const char*>(rows.data()),
              static_cast<std::streamsize>(rows.size() * sizeof(Row)));
    out.close();
    if (!out) throw std::runtime_error("write failed: " + partial);
    std::filesystem::rename(partial, opt.out);
    std::cout << "wrote " << rows.size() << " rows to " << opt.out << std::endl;
    return 0;
}

}  // namespace chonkengine::score
