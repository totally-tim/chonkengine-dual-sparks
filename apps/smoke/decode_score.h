// Teacher-forced decode-path scorer (TP=1 and TP=2), full-vocabulary streaming KL & Perplexity
// harness, bit-exact layer-sliced prefill parity verifier, and EAGLE-3 feature dumper.
//
// Formats (all little-endian):
//   - CHNKDPS1 (--score-out): compact top-256 + tail logprob rows (backward compatible).
//   - CHNKFUL1 (--dump-full-logprobs): streaming exact full-262K vocab logprobs (fp32 or fp16)
//     + per-row lse/nll/top1/max_logit, with optional CHNKEND1 trailing paths metadata footer.
//   - CHNKEXK1 (--compare-full-ref + --compare-full-out): streaming exact full-262K KL, top-256 KL,
//     Perplexity/NLL, top-1, max raw logit diff, and max logprob diff per row.
//
// Analyze any format with scripts/compare_decode_score.py.
#pragma once

#include "comm/rdma_transport.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdp/gdp.h"
#include "model/forward.h"
#include "model/state.h"
#include "model/weights.h"
#include "model/workspace.h"
#include "text/frontend.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

extern char** environ;

namespace chonkengine::score {

inline constexpr int kTop                 = 256;
inline constexpr int kMaxWidth            = 8;  // workspace max_decode_tokens
inline constexpr int kPrefillChunk        = 2048;
inline constexpr int kMinPrefillChunk     = 64;
inline constexpr char kMagic[8]           = {'C', 'H', 'N', 'K', 'D', 'P', 'S', '1'};
inline constexpr char kFullMagic[8]       = {'C', 'H', 'N', 'K', 'F', 'U', 'L', '1'};
inline constexpr char kFullEndMagic[8]    = {'C', 'H', 'N', 'K', 'E', 'N', 'D', '1'};
inline constexpr char kExactMagic[8]      = {'C', 'H', 'N', 'K', 'E', 'X', 'K', '1'};

struct Options {
    std::vector<std::string> texts;
    std::vector<std::string> dirs;          // --score-dir DIR (sorted *.txt)
    std::string out;                        // --score-out FILE (CHNKDPS1)
    std::string dump_full_path;             // --dump-full-logprobs FILE (CHNKFUL1)
    std::string full_dtype = "fp32";        // --full-dtype fp32|fp16
    std::string compare_full_ref;           // --compare-full-ref FILE (CHNKFUL1)
    std::string compare_full_out;           // --compare-full-out FILE (CHNKEXK1)
    int ref_width  = 0;                     // --score-ref-width W (0 = auto match)
    int prefill    = 512;
    int max_tokens = 0;                     // scored tokens per text; 0 = whole file
    std::vector<int> widths{1, 4};
    std::string perturb;                    // "" | gdp-scale:F | expert-zero:ID
    std::vector<std::string> require;       // PathCounts names that must be non-zero at every width
    bool require_tp2 = false;               // --score-tp2 sanity guard
    std::string command;
};

// On-disk CHNKDPS1 row, little-endian, no padding.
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

// On-disk CHNKFUL1 per-row header (32 bytes), immediately followed by kVocab logprobs (fp32/fp16).
struct FullRowHeader {
    std::int32_t text;
    std::int32_t width;
    std::int32_t position;
    std::int32_t target;
    std::int32_t top1_id;
    float nll;
    float lse;
    float max_logit;
};
static_assert(sizeof(FullRowHeader) == 32);

// On-disk CHNKEXK1 per-row exact comparison record (48 bytes).
struct ExactCompareRow {
    std::int32_t text;
    std::int32_t width;
    std::int32_t ref_width;
    std::int32_t position;
    std::int32_t target;
    std::int32_t top1_match;
    float ref_nll;
    float test_nll;
    float exact_kl;
    float top256_kl;
    float max_logit_diff;
    float max_logprob_diff;
};
static_assert(sizeof(ExactCompareRow) == 48);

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

// IEEE-754 binary16 conversion helpers (round-to-nearest-even, host-safe with no CUDA device deps).
inline std::uint16_t f32_to_fp16(float x) noexcept {
    const std::uint32_t b    = std::bit_cast<std::uint32_t>(x);
    const std::uint32_t sign = (b >> 16) & 0x8000u;
    const std::int32_t exp   = static_cast<std::int32_t>((b >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant       = b & 0x7FFFFFu;
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<std::uint16_t>(sign | 0x7E00u | (mant >> 13));  // NaN
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);  // Inf / overflow
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x800000u;
        const int shift       = 14 - exp;
        const std::uint32_t m = mant >> shift;
        const std::uint32_t r = mant & ((1u << shift) - 1u);
        const std::uint32_t h = 1u << (shift - 1);
        return static_cast<std::uint16_t>(sign | (m + ((r > h || (r == h && (m & 1u))) ? 1u : 0u)));
    }
    const std::uint32_t m = mant >> 13;
    const std::uint32_t r = mant & 0x1FFFu;
    const std::uint32_t round_up = (r > 0x1000u || (r == 0x1000u && (m & 1u))) ? 1u : 0u;
    return static_cast<std::uint16_t>(sign | ((static_cast<std::uint32_t>(exp) << 10) + m + round_up));
}

inline float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        std::uint32_t m = mant;
        std::int32_t e  = -14;
        while ((m & 0x400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x3FFu;
        return std::bit_cast<float>(sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline float bf16_to_f32(std::uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
}

// Host FP32 -> OCP E4M3FN byte (saturation to +/-448, round-to-nearest-even), matching GPU MXFP8.
inline std::uint8_t f32_to_e4m3fn(float x) noexcept {
    const float clamped     = std::clamp(x, -448.0f, 448.0f);
    const std::uint32_t b   = std::bit_cast<std::uint32_t>(clamped);
    const std::uint8_t sign = static_cast<std::uint8_t>((b >> 24) & 0x80u);
    const std::uint32_t mag = b & 0x7FFFFFFFu;
    if (mag == 0u) return sign;
    const std::int32_t exp  = static_cast<std::int32_t>((mag >> 23) & 0xFFu) - 127;
    const std::uint32_t m23 = mag & 0x7FFFFFu;
    // E4M3FN bias = 7; min normal exp = -6; max finite exp = +8, mantissa <= 6 (448.0).
    if (exp < -6) {
        const int shift = (-6 - exp) + 20;
        if (shift >= 25) return sign;
        const std::uint32_t full = 0x800000u | m23;
        const std::uint32_t q    = full >> shift;
        const std::uint32_t rem  = full & ((1u << shift) - 1u);
        const std::uint32_t half = 1u << (shift - 1);
        const std::uint32_t res  = q + ((rem > half || (rem == half && (q & 1u))) ? 1u : 0u);
        return static_cast<std::uint8_t>(sign | std::min<std::uint32_t>(res, 0x7Eu));
    }
    const std::uint32_t e4  = static_cast<std::uint32_t>(exp + 7);
    const std::uint32_t q   = m23 >> 20;
    const std::uint32_t rem = m23 & 0xFFFFFu;
    std::uint32_t code      = (e4 << 3) | q;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) ++code;
    if (code > 0x7Eu) code = 0x7Eu;
    return static_cast<std::uint8_t>(sign | code);
}

// Quantize one [hidden] BF16 row to MXFP8 block-32 (codes[hidden] + UE8M0 scales[hidden/32]),
// matching wide_res.cu::quantize_block32_mxfp8 and train_eagle3_mtp.py::dequant_mxfp8_block32.
inline void quantize_bf16_row_mxfp8(const std::uint16_t* bf16_row, int hidden,
                                    std::uint8_t* codes_out, std::uint8_t* scales_out) noexcept {
    const int n_blocks = hidden / 32;
    for (int blk = 0; blk < n_blocks; ++blk) {
        float vals[32];
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            vals[i] = bf16_to_f32(bf16_row[blk * 32 + i]);
            amax    = std::max(amax, std::fabs(vals[i]));
        }
        const float raw_scale  = amax * (1.0f / 448.0f);
        const std::uint32_t b  = std::bit_cast<std::uint32_t>(raw_scale);
        const std::uint32_t e  = (b >> 23) & 0xFFu;
        const std::uint32_t m  = b & 0x7FFFFFu;
        const std::uint32_t up = (m != 0u) && ((e != 0u) || (m > 0x400000u)) ? 1u : 0u;
        const std::uint32_t e8 = std::min<std::uint32_t>(e + up, 254u);
        const float inv_scale =
            (e8 == 0u) ? 0.0f : std::bit_cast<float>((254u - e8) << 23);
        scales_out[blk] = static_cast<std::uint8_t>(e8);
        for (int i = 0; i < 32; ++i) {
            codes_out[blk * 32 + i] = f32_to_e4m3fn(vals[i] * inv_scale);
        }
    }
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
    if (weights.tp_rank() == 0) {
        std::cout << "KNOWN-BAD CONTROL: " << spec << " applied to " << touched << " layers\n";
    }
}

struct ComputedLogprobs {
    int top1_id     = 0;
    float max_logit = 0.0f;
    double lse      = 0.0;
    float nll       = 0.0f;
};

// Computes exact FP64 logsumexp, full-vocab logprobs[0..V), argmax, and target NLL.
inline ComputedLogprobs compute_full_logprobs(const float* logits, std::int32_t target,
                                              std::vector<float>& lp_out) {
    constexpr int V = dims::kVocab;
    lp_out.resize(static_cast<std::size_t>(V));
    float best = logits[0];
    int argmax = 0;
    for (int v = 0; v < V; ++v) {
        const float lv = logits[v];
        if (!std::isfinite(lv)) throw std::runtime_error("non-finite logit");
        if (lv > best) {
            best   = lv;
            argmax = v;
        }
    }
    double sum = 0.0;
    for (int v = 0; v < V; ++v) sum += std::exp(static_cast<double>(logits[v] - best));
    const double lse = static_cast<double>(best) + std::log(sum);
    for (int v = 0; v < V; ++v) {
        lp_out[static_cast<std::size_t>(v)] = static_cast<float>(static_cast<double>(logits[v]) - lse);
    }
    ComputedLogprobs out{};
    out.top1_id   = argmax;
    out.max_logit = best;
    out.lse       = lse;
    out.nll       = static_cast<float>(lse - static_cast<double>(logits[target]));
    return out;
}

inline void fill_row_from_logprobs(const float* logits, const ComputedLogprobs& info,
                                   std::vector<std::int32_t>& order, Row& r) {
    constexpr int V = dims::kVocab;
    std::iota(order.begin(), order.end(), 0);
    const auto higher = [&](std::int32_t a, std::int32_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    };
    std::nth_element(order.begin(), order.begin() + kTop, order.end(), higher);
    std::sort(order.begin(), order.begin() + kTop, higher);
    double tail = 0.0;
    for (int i = kTop; i < V; ++i) {
        tail += std::exp(static_cast<double>(logits[order[i]] - info.max_logit));
    }
    for (int i = 0; i < kTop; ++i) {
        r.ids[i]      = order[i];
        r.logprobs[i] = static_cast<float>(static_cast<double>(logits[order[i]]) - info.lse);
    }
    r.tail_logprob = static_cast<float>(static_cast<double>(info.max_logit) + std::log(tail) - info.lse);
    r.nll          = info.nll;
}

// Compute top-256 intersection + merged-tail lower-bound KL matching compare_decode_score.py.
inline double compute_top256_kl(const float* lp_ref, const float* lp_test,
                                std::vector<std::int32_t>& order_ref,
                                std::vector<std::int32_t>& order_test) {
    constexpr int V = dims::kVocab;
    auto top_k = [&](const float* lp, std::vector<std::int32_t>& ord) {
        std::iota(ord.begin(), ord.end(), 0);
        auto cmp = [&](std::int32_t a, std::int32_t b) {
            return lp[a] != lp[b] ? lp[a] > lp[b] : a < b;
        };
        std::nth_element(ord.begin(), ord.begin() + kTop, ord.end(), cmp);
        std::sort(ord.begin(), ord.begin() + kTop, cmp);
    };
    top_k(lp_ref, order_ref);
    top_k(lp_test, order_test);

    std::unordered_map<std::int32_t, float> qmap;
    qmap.reserve(kTop * 2);
    double sum_q_top = 0.0;
    for (int i = 0; i < kTop; ++i) {
        const std::int32_t id = order_test[i];
        qmap.emplace(id, lp_test[id]);
        sum_q_top += std::exp(static_cast<double>(lp_test[id]));
    }
    double sum_p_top = 0.0;
    for (int i = 0; i < kTop; ++i) sum_p_top += std::exp(static_cast<double>(lp_ref[order_ref[i]]));

    double kl     = 0.0;
    double rest_p = std::max(0.0, 1.0 - sum_p_top);
    double rest_q = std::max(0.0, 1.0 - sum_q_top);
    for (int i = 0; i < kTop; ++i) {
        const std::int32_t id = order_ref[i];
        const double lp       = static_cast<double>(lp_ref[id]);
        auto it               = qmap.find(id);
        if (it == qmap.end()) {
            rest_p += std::exp(lp);
        } else {
            kl += std::exp(lp) * (lp - static_cast<double>(it->second));
            qmap.erase(it);
        }
    }
    for (const auto& [_, lq] : qmap) rest_q += std::exp(static_cast<double>(lq));
    if (rest_p > 0.0) {
        kl += rest_p * std::log(rest_p / std::max(rest_q, 1e-30));
    }
    return kl;
}

// Tiny self-contained JSON scalar extractor for CHNKFUL1 header metadata.
inline std::string json_extract_string(const std::string& js, const std::string& key) {
    const std::string needle = "\"" + key + "\":\"";
    const auto pos           = js.find(needle);
    if (pos == std::string::npos) return {};
    std::string out;
    for (std::size_t i = pos + needle.size(); i < js.size(); ++i) {
        if (js[i] == '\\' && i + 1 < js.size()) {
            out += js[++i];
        } else if (js[i] == '"') {
            break;
        } else {
            out += js[i];
        }
    }
    return out;
}

inline std::int64_t json_extract_int(const std::string& js, const std::string& key,
                                     std::int64_t def = -1) {
    const std::string needle = "\"" + key + "\":";
    const auto pos           = js.find(needle);
    if (pos == std::string::npos) return def;
    const char* start = js.c_str() + pos + needle.size();
    char* end         = nullptr;
    const long long v = std::strtoll(start, &end, 10);
    return (end == start) ? def : static_cast<std::int64_t>(v);
}

// Streaming index & reader for CHNKFUL1 full-vocabulary reference files (O(V) RAM).
class FullRefReader {
public:
    struct Entry {
        std::uint64_t data_offset = 0;
        FullRowHeader hdr{};
    };

    explicit FullRefReader(const std::string& path) : path_(path), in_(path, std::ios::binary) {
        if (!in_) throw std::runtime_error("cannot read --compare-full-ref " + path);
        char magic[8]{};
        in_.read(magic, 8);
        if (!in_ || std::memcmp(magic, kFullMagic, 8) != 0) {
            throw std::runtime_error(path + " is not a CHNKFUL1 full-vocab score file");
        }
        std::uint32_t jlen = 0;
        in_.read(reinterpret_cast<char*>(&jlen), sizeof(jlen));
        head_json_.resize(jlen);
        in_.read(head_json_.data(), static_cast<std::streamsize>(jlen));
        if (!in_) throw std::runtime_error(path + ": truncated CHNKFUL1 header");

        rows_       = static_cast<std::size_t>(json_extract_int(head_json_, "rows", 0));
        vocab_      = static_cast<int>(json_extract_int(head_json_, "vocab", 0));
        prefill_    = static_cast<int>(json_extract_int(head_json_, "prefill", -1));
        tp_size_    = static_cast<int>(json_extract_int(head_json_, "tp_size", 1));
        dtype_      = json_extract_string(head_json_, "dtype");
        command_    = json_extract_string(head_json_, "command");
        perturb_    = json_extract_string(head_json_, "perturb");
        if (vocab_ != dims::kVocab) {
            throw std::runtime_error(path + ": vocab mismatch (" + std::to_string(vocab_) + ")");
        }
        if (dtype_ != "fp32" && dtype_ != "fp16") {
            throw std::runtime_error(path + ": unsupported dtype " + dtype_);
        }
        if (!perturb_.empty()) {
            throw std::runtime_error(path + ": reference file is a known-bad --perturb run");
        }
        if (rows_ == 0) throw std::runtime_error(path + ": reference has 0 rows");

        elem_bytes_   = (dtype_ == "fp16") ? 2u : 4u;
        record_bytes_ = sizeof(FullRowHeader) + static_cast<std::size_t>(vocab_) * elem_bytes_;

        in_.seekg(0, std::ios::end);
        const std::uint64_t file_size = static_cast<std::uint64_t>(in_.tellg());
        const std::uint64_t data_base = 12ull + static_cast<std::uint64_t>(jlen);
        const std::uint64_t data_end  = data_base + static_cast<std::uint64_t>(rows_) * record_bytes_;
        if (file_size < data_end) {
            throw std::runtime_error(path + ": truncated CHNKFUL1 payload");
        }
        // Optional trailing CHNKEND1 paths metadata footer.
        if (file_size >= data_end + 12ull) {
            in_.seekg(static_cast<std::streamoff>(file_size - 12ull), std::ios::beg);
            std::uint32_t flen = 0;
            char emagic[8]{};
            in_.read(reinterpret_cast<char*>(&flen), sizeof(flen));
            in_.read(emagic, 8);
            if (in_ && std::memcmp(emagic, kFullEndMagic, 8) == 0 &&
                data_end + static_cast<std::uint64_t>(flen) + 12ull == file_size) {
                paths_json_.resize(flen);
                in_.seekg(static_cast<std::streamoff>(data_end), std::ios::beg);
                in_.read(paths_json_.data(), static_cast<std::streamsize>(flen));
            }
        }
        if (paths_json_.empty()) paths_json_ = "{}";

        // Index all row headers in one fast seek sweep.
        index_.reserve(rows_ * 2);
        for (std::size_t i = 0; i < rows_; ++i) {
            const std::uint64_t off = data_base + static_cast<std::uint64_t>(i) * record_bytes_;
            in_.seekg(static_cast<std::streamoff>(off), std::ios::beg);
            FullRowHeader h{};
            in_.read(reinterpret_cast<char*>(&h), sizeof(h));
            if (!in_) throw std::runtime_error(path + ": failed reading row header");
            if (std::find(widths_.begin(), widths_.end(), h.width) == widths_.end()) {
                widths_.push_back(h.width);
            }
            index_.emplace(make_key(h.width, h.text, h.position),
                           Entry{off + sizeof(FullRowHeader), h});
        }
        std::sort(widths_.begin(), widths_.end());
        fp16_buf_.resize(dtype_ == "fp16" ? static_cast<std::size_t>(vocab_) : 0u);
    }

    int resolve_ref_width(int test_width, int explicit_ref_width) const {
        if (explicit_ref_width > 0) {
            if (std::find(widths_.begin(), widths_.end(), explicit_ref_width) == widths_.end()) {
                throw std::runtime_error(path_ + ": has no rows at --score-ref-width " +
                                         std::to_string(explicit_ref_width));
            }
            return explicit_ref_width;
        }
        if (std::find(widths_.begin(), widths_.end(), test_width) != widths_.end()) {
            return test_width;
        }
        if (widths_.size() == 1) return widths_[0];
        throw std::runtime_error(path_ + ": has no rows at width " + std::to_string(test_width) +
                                 " (specify --score-ref-width)");
    }

    const FullRowHeader& load_row(int ref_w, int text, int pos, std::vector<float>& lp_out) {
        auto it = index_.find(make_key(ref_w, text, pos));
        if (it == index_.end()) {
            throw std::runtime_error(path_ + ": missing reference row (w=" + std::to_string(ref_w) +
                                     ", text=" + std::to_string(text) + ", pos=" +
                                     std::to_string(pos) + ")");
        }
        lp_out.resize(static_cast<std::size_t>(vocab_));
        in_.seekg(static_cast<std::streamoff>(it->second.data_offset), std::ios::beg);
        if (dtype_ == "fp32") {
            in_.read(reinterpret_cast<char*>(lp_out.data()),
                     static_cast<std::streamsize>(lp_out.size() * sizeof(float)));
        } else {
            in_.read(reinterpret_cast<char*>(fp16_buf_.data()),
                     static_cast<std::streamsize>(fp16_buf_.size() * sizeof(std::uint16_t)));
            for (int v = 0; v < vocab_; ++v) {
                lp_out[static_cast<std::size_t>(v)] = fp16_to_f32(fp16_buf_[static_cast<std::size_t>(v)]);
            }
        }
        if (!in_) throw std::runtime_error(path_ + ": failed reading full-vocab row payload");
        return it->second.hdr;
    }

    [[nodiscard]] int prefill() const noexcept { return prefill_; }
    [[nodiscard]] int tp_size() const noexcept { return tp_size_; }
    [[nodiscard]] const std::string& dtype() const noexcept { return dtype_; }
    [[nodiscard]] const std::string& command() const noexcept { return command_; }
    [[nodiscard]] const std::string& paths_json() const noexcept { return paths_json_; }
    [[nodiscard]] std::string texts_json_slice() const {
        const std::string needle = "\"texts\":[";
        const auto pos           = head_json_.find(needle);
        if (pos == std::string::npos) return {};
        const auto start = pos + std::string("\"texts\":").size();
        int depth        = 0;
        bool in_str      = false;
        for (std::size_t i = start; i < head_json_.size(); ++i) {
            const char c = head_json_[i];
            if (in_str) {
                if (c == '\\' && i + 1 < head_json_.size()) {
                    ++i;
                } else if (c == '"') {
                    in_str = false;
                }
                continue;
            }
            if (c == '"') {
                in_str = true;
            } else if (c == '[') {
                ++depth;
            } else if (c == ']') {
                if (--depth == 0) return head_json_.substr(start, i - start + 1);
            }
        }
        return {};
    }

private:
    static std::uint64_t make_key(int w, int t, int pos) noexcept {
        return (static_cast<std::uint64_t>(static_cast<std::uint16_t>(w)) << 48) |
               (static_cast<std::uint64_t>(static_cast<std::uint16_t>(t)) << 32) |
               static_cast<std::uint32_t>(pos);
    }

    std::string path_;
    std::ifstream in_;
    std::string head_json_;
    std::string paths_json_;
    std::string dtype_;
    std::string command_;
    std::string perturb_;
    std::size_t rows_         = 0;
    int vocab_                = 0;
    int prefill_              = -1;
    int tp_size_              = 1;
    std::size_t elem_bytes_   = 4;
    std::size_t record_bytes_ = 0;
    std::vector<int> widths_;
    std::unordered_map<std::uint64_t, Entry> index_;
    std::vector<std::uint16_t> fp16_buf_;
};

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
    // Full-vocab NLL + exact KL require dense logits across all 262K vocab rows; screened
    // top-2048 logits overwrite pruned rows with -1e30f (top-64 parity is checked separately).
    io.allow_screened_head = false;
    fwd.run_trunk(io, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// Gathers [W][kVocab] FP32 logits onto Rank 0 for both TP=1 and TP=2.
inline void gather_full_logits(const model::Workspace& ws, int W, int tp_size, int tp_rank,
                               comm::RdmaTransport* comm, std::vector<float>& local_buf,
                               std::vector<float>& peer_buf, std::vector<float>& full_out) {
    constexpr int V   = dims::kVocab;
    const int V_local = V / tp_size;
    const std::size_t local_elems = static_cast<std::size_t>(W) * static_cast<std::size_t>(V_local);
    if (tp_size == 1) {
        full_out.resize(local_elems);
        CUDA_CHECK(cudaMemcpy(full_out.data(), ws.logits, local_elems * sizeof(float),
                              cudaMemcpyDeviceToHost));
        return;
    }
    local_buf.resize(local_elems);
    CUDA_CHECK(cudaMemcpy(local_buf.data(), ws.logits, local_elems * sizeof(float),
                          cudaMemcpyDeviceToHost));
    if (tp_rank == 0) {
        peer_buf.resize(local_elems);
        comm->recv_control(peer_buf.data(), local_elems * sizeof(float));
        full_out.resize(static_cast<std::size_t>(W) * static_cast<std::size_t>(V));
        for (int i = 0; i < W; ++i) {
            float* dst = full_out.data() + static_cast<std::size_t>(i) * V;
            std::memcpy(dst, local_buf.data() + static_cast<std::size_t>(i) * V_local,
                        static_cast<std::size_t>(V_local) * sizeof(float));
            std::memcpy(dst + V_local, peer_buf.data() + static_cast<std::size_t>(i) * V_local,
                        static_cast<std::size_t>(V_local) * sizeof(float));
        }
    } else {
        comm->send_control(local_buf.data(), local_elems * sizeof(float));
    }
}

inline std::string env_json_array() {
    std::string js = "[";
    bool first     = true;
    for (char** e = environ; *e; ++e) {
        if (std::strncmp(*e, "CHONKENGINE_", 12) != 0) continue;
        js += (first ? "" : ",") + json_str(*e);
        first = false;
    }
    js += "]";
    return js;
}

inline int run(const Options& opt_in, const model::ModelWeights& weights, model::ModelState& state,
               model::Workspace& ws, model::Forward& fwd, const text::Frontend& frontend,
               cudaStream_t stream, comm::RdmaTransport* comm = nullptr) {
    Options opt      = opt_in;
    const int tp     = weights.tp_size();
    const int rank   = weights.tp_rank();
    const bool is_r0 = (rank == 0);

    // Validate every input before spending GPU time.
    if (opt.require_tp2 && tp != 2) throw std::invalid_argument("--score-tp2 requires --tp-size 2");
    if (tp > 1 && comm == nullptr) throw std::invalid_argument("TP=2 scoring requires RdmaTransport");

    struct Text {
        std::string name;
        std::vector<std::int32_t> toks;
        int scored = 0;
    };
    std::vector<Text> texts;
    std::size_t total = 0;

    if (is_r0) {
        // Expand --score-dir entries into sorted *.txt paths on Rank 0.
        for (const auto& dir : opt.dirs) {
            std::vector<std::string> found;
            for (const auto& entry : std::filesystem::directory_iterator(dir)) {
                if (entry.is_regular_file() && entry.path().extension() == ".txt") {
                    found.push_back(entry.path().string());
                }
            }
            std::sort(found.begin(), found.end());
            if (found.empty()) throw std::runtime_error("--score-dir has no *.txt files: " + dir);
            opt.texts.insert(opt.texts.end(), found.begin(), found.end());
        }

        if (opt.texts.empty()) throw std::invalid_argument("scoring requires --score-text or --score-dir");
        if (opt.out.empty() && opt.dump_full_path.empty() && opt.compare_full_ref.empty()) {
            throw std::invalid_argument(
                "--score-text/--score-dir needs at least one of --score-out, --dump-full-logprobs, or --compare-full-ref");
        }
        if (opt.full_dtype != "fp32" && opt.full_dtype != "fp16") {
            throw std::invalid_argument("--full-dtype must be fp32 or fp16");
        }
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

        if (tp > 1) {
            const std::int32_t hdr[4] = {
                opt.prefill,
                static_cast<std::int32_t>(opt.widths.size()),
                static_cast<std::int32_t>(texts.size()),
                static_cast<std::int32_t>(opt.perturb.size()),
            };
            comm->send_control(hdr, sizeof(hdr));
            if (!opt.perturb.empty()) {
                comm->send_control(opt.perturb.data(), opt.perturb.size());
            }
            comm->send_control(opt.widths.data(), opt.widths.size() * sizeof(int));
            for (const auto& t : texts) {
                const std::int32_t thdr[2] = {t.scored, static_cast<std::int32_t>(t.toks.size())};
                comm->send_control(thdr, sizeof(thdr));
                comm->send_control(t.toks.data(), t.toks.size() * sizeof(std::int32_t));
            }
        }
    } else {
        // TP=2 Rank 1 receives exact tokenized eval inputs & perturb spec from Rank 0.
        std::int32_t hdr[4] = {0, 0, 0, 0};
        comm->recv_control(hdr, sizeof(hdr));
        opt.prefill = hdr[0];
        opt.perturb.resize(static_cast<std::size_t>(hdr[3]));
        if (!opt.perturb.empty()) {
            comm->recv_control(opt.perturb.data(), opt.perturb.size());
        }
        opt.widths.resize(static_cast<std::size_t>(hdr[1]));
        if (!opt.widths.empty()) {
            comm->recv_control(opt.widths.data(), opt.widths.size() * sizeof(int));
        }
        texts.resize(static_cast<std::size_t>(hdr[2]));
        for (auto& t : texts) {
            std::int32_t thdr[2] = {0, 0};
            comm->recv_control(thdr, sizeof(thdr));
            t.scored = thdr[0];
            t.toks.resize(static_cast<std::size_t>(thdr[1]));
            if (!t.toks.empty()) {
                comm->recv_control(t.toks.data(), t.toks.size() * sizeof(std::int32_t));
            }
            if (static_cast<int>(t.toks.size()) > state.capacity()) {
                throw std::runtime_error("rank 1 needs --ctx >= " + std::to_string(t.toks.size()));
            }
            total += static_cast<std::size_t>(t.scored);
        }
    }

    const std::size_t total_rows = total * opt.widths.size();

    auto texts_json = [&]() {
        std::string js = "[";
        for (std::size_t i = 0; i < texts.size(); ++i) {
            js += (i ? ",{\"name\":" : "{\"name\":") + json_str(texts[i].name) + ",\"tokens\":[";
            for (std::size_t j = 0; j < texts[i].toks.size(); ++j) {
                js += (j ? "," : "") + std::to_string(texts[i].toks[j]);
            }
            js += "]}";
        }
        js += "]";
        return js;
    };

    // Rank 0 opens output/reference files up front so bad paths fail before GPU work.
    std::unique_ptr<FullRefReader> ref_reader;
    if (is_r0 && !opt.compare_full_ref.empty()) {
        ref_reader = std::make_unique<FullRefReader>(opt.compare_full_ref);
        if (ref_reader->prefill() != opt.prefill) {
            throw std::runtime_error("--compare-full-ref prefill (" +
                                     std::to_string(ref_reader->prefill()) + ") != --score-prefill (" +
                                     std::to_string(opt.prefill) + ")");
        }
        const std::string ref_texts = ref_reader->texts_json_slice();
        if (ref_texts.empty() || ref_texts != texts_json()) {
            throw std::runtime_error(
                "--compare-full-ref texts/token histories do not match current --score-text inputs");
        }
        for (int W : opt.widths) (void)ref_reader->resolve_ref_width(W, opt.ref_width);
    }

    const std::string out_partial  = opt.out.empty() ? "" : (opt.out + ".partial");
    const std::string full_partial = opt.dump_full_path.empty() ? "" : (opt.dump_full_path + ".partial");
    const std::string exk_partial  = opt.compare_full_out.empty() ? "" : (opt.compare_full_out + ".partial");
    std::ofstream out_stream;
    std::ofstream full_stream;
    std::ofstream exk_stream;

    if (is_r0 && !out_partial.empty()) {
        out_stream.open(out_partial, std::ios::binary | std::ios::trunc);
        if (!out_stream) throw std::runtime_error("cannot write " + out_partial);
    }
    if (is_r0 && !full_partial.empty()) {
        full_stream.open(full_partial, std::ios::binary | std::ios::trunc);
        if (!full_stream) throw std::runtime_error("cannot write " + full_partial);
        const std::string fjs =
            "{\"rows\":" + std::to_string(total_rows) +
            ",\"vocab\":" + std::to_string(dims::kVocab) +
            ",\"dtype\":" + json_str(opt.full_dtype) +
            ",\"prefill\":" + std::to_string(opt.prefill) +
            ",\"tp_size\":" + std::to_string(tp) +
            ",\"perturb\":" + json_str(opt.perturb) +
            ",\"command\":" + json_str(opt.command) +
            ",\"env\":" + env_json_array() +
            ",\"texts\":" + texts_json() + "}";
        const auto flen = static_cast<std::uint32_t>(fjs.size());
        full_stream.write(kFullMagic, sizeof(kFullMagic));
        full_stream.write(reinterpret_cast<const char*>(&flen), sizeof(flen));
        full_stream.write(fjs.data(), static_cast<std::streamsize>(fjs.size()));
    }
    if (is_r0 && !exk_partial.empty()) {
        if (!ref_reader) throw std::invalid_argument("--compare-full-out requires --compare-full-ref");
        exk_stream.open(exk_partial, std::ios::binary | std::ios::trunc);
        if (!exk_stream) throw std::runtime_error("cannot write " + exk_partial);
    }

    if (!opt.perturb.empty()) perturb(weights, opt.perturb);
    if (comm) comm->barrier();

    std::vector<Row> rows;
    if (is_r0 && !opt.out.empty()) rows.reserve(total_rows);
    std::vector<ExactCompareRow> exact_rows;
    if (is_r0 && ref_reader) exact_rows.reserve(total_rows);

    std::vector<float> local_logits;
    std::vector<float> peer_logits;
    std::vector<float> logits;
    std::vector<float> lp_test;
    std::vector<float> lp_ref;
    std::vector<std::uint16_t> fp16_row(opt.full_dtype == "fp16" ? static_cast<std::size_t>(dims::kVocab) : 0u);
    std::vector<std::int32_t> order(static_cast<std::size_t>(dims::kVocab));
    std::vector<std::int32_t> order_ref(ref_reader ? static_cast<std::size_t>(dims::kVocab) : 0u);
    std::string paths_json;
    bool missing_path = false;

    for (const int W : opt.widths) {
        const int ref_w = (is_r0 && ref_reader) ? ref_reader->resolve_ref_width(W, opt.ref_width) : 0;
        NamedCounts ran = named({});
        double nll_sum = 0.0, ref_nll_sum = 0.0, exact_kl_sum = 0.0, top256_kl_sum = 0.0;
        double top1_sum = 0.0, max_ldiff_worst = 0.0, max_ldiff_sum = 0.0, max_lpdiff_worst = 0.0;
        double trunk_s = 0.0;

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
                gather_full_logits(ws, W, tp, rank, comm, local_logits, peer_logits, logits);
                if (W > 1) {
                    const kernels::GdpStepControl ctrl{0, 0, W, 0};
                    CUDA_CHECK(cudaMemcpyAsync(state.gdp_control(), &ctrl, sizeof(ctrl),
                                               cudaMemcpyHostToDevice, stream));
                    kernels::gdp_fold(state.gdp_pool(), state.gdp_records(), state.gdp_control(), W,
                                      stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                if (!is_r0) continue;

                for (int i = 0; i < W; ++i) {
                    const float* row_logits = logits.data() + static_cast<std::size_t>(i) * dims::kVocab;
                    const std::int32_t pos    = b + i;
                    const std::int32_t target = t.toks[static_cast<std::size_t>(pos + 1)];
                    const auto info           = compute_full_logprobs(row_logits, target, lp_test);
                    nll_sum += static_cast<double>(info.nll);

                    if (!opt.out.empty()) {
                        Row& r     = rows.emplace_back();
                        r.text     = static_cast<std::int32_t>(ti);
                        r.width    = W;
                        r.position = pos;
                        r.target   = target;
                        fill_row_from_logprobs(row_logits, info, order, r);
                    }

                    if (full_stream.is_open()) {
                        FullRowHeader fh{};
                        fh.text      = static_cast<std::int32_t>(ti);
                        fh.width     = W;
                        fh.position  = pos;
                        fh.target    = target;
                        fh.top1_id   = info.top1_id;
                        fh.nll       = info.nll;
                        fh.lse       = static_cast<float>(info.lse);
                        fh.max_logit = info.max_logit;
                        full_stream.write(reinterpret_cast<const char*>(&fh), sizeof(fh));
                        if (opt.full_dtype == "fp32") {
                            full_stream.write(reinterpret_cast<const char*>(lp_test.data()),
                                              static_cast<std::streamsize>(lp_test.size() * sizeof(float)));
                        } else {
                            for (int v = 0; v < dims::kVocab; ++v) {
                                fp16_row[static_cast<std::size_t>(v)] =
                                    f32_to_fp16(lp_test[static_cast<std::size_t>(v)]);
                            }
                            full_stream.write(reinterpret_cast<const char*>(fp16_row.data()),
                                              static_cast<std::streamsize>(fp16_row.size() *
                                                                           sizeof(std::uint16_t)));
                        }
                    }

                    if (ref_reader) {
                        const auto& rh = ref_reader->load_row(ref_w, static_cast<int>(ti), pos, lp_ref);
                        if (rh.target != target) {
                            throw std::runtime_error("forced target token mismatch vs --compare-full-ref");
                        }
                        // Renormalize both logprob vectors in FP64 so FP16 reference quantization
                        // rounding cannot bias exact KL negative (e.g. -0.0002 on flat distributions).
                        double max_r = -1e300, max_q = -1e300;
                        for (int v = 0; v < dims::kVocab; ++v) {
                            const double r_v = static_cast<double>(lp_ref[static_cast<std::size_t>(v)]);
                            const double q_v = static_cast<double>(lp_test[static_cast<std::size_t>(v)]);
                            if (r_v > max_r) max_r = r_v;
                            if (q_v > max_q) max_q = q_v;
                        }
                        double sum_r = 0.0, sum_q = 0.0;
                        for (int v = 0; v < dims::kVocab; ++v) {
                            sum_r += std::exp(static_cast<double>(lp_ref[static_cast<std::size_t>(v)]) - max_r);
                            sum_q += std::exp(static_cast<double>(lp_test[static_cast<std::size_t>(v)]) - max_q);
                        }
                        const double norm_r = max_r + std::log(sum_r);
                        const double norm_q = max_q + std::log(sum_q);
                        for (int v = 0; v < dims::kVocab; ++v) {
                            lp_ref[static_cast<std::size_t>(v)] =
                                static_cast<float>(static_cast<double>(lp_ref[static_cast<std::size_t>(v)]) - norm_r);
                        }

                        double kl_exact = 0.0;
                        double max_ld   = 0.0;
                        double max_lpd  = 0.0;
                        const double rlse = static_cast<double>(rh.lse);
                        for (int v = 0; v < dims::kVocab; ++v) {
                            const double lpr = static_cast<double>(lp_ref[static_cast<std::size_t>(v)]);
                            const double lpq = static_cast<double>(lp_test[static_cast<std::size_t>(v)]) - norm_q;
                            kl_exact += std::exp(lpr) * (lpr - lpq);
                            const double ref_logit = lpr + rlse;
                            const double ld        = std::fabs(static_cast<double>(row_logits[v]) - ref_logit);
                            const double lpd       = std::fabs(lpq - lpr);
                            if (ld > max_ld) max_ld = ld;
                            if (lpd > max_lpd) max_lpd = lpd;
                        }
                        if (kl_exact < 0.0 && kl_exact > -1e-9) kl_exact = 0.0;
                        const double kl_t256 =
                            compute_top256_kl(lp_ref.data(), lp_test.data(), order_ref, order);
                        const int top1_eq = (info.top1_id == rh.top1_id) ? 1 : 0;

                        ref_nll_sum += static_cast<double>(rh.nll);
                        exact_kl_sum += kl_exact;
                        top256_kl_sum += kl_t256;
                        top1_sum += static_cast<double>(top1_eq);
                        max_ldiff_sum += max_ld;
                        if (max_ld > max_ldiff_worst) max_ldiff_worst = max_ld;
                        if (max_lpd > max_lpdiff_worst) max_lpdiff_worst = max_lpd;

                        ExactCompareRow& er = exact_rows.emplace_back();
                        er.text             = static_cast<std::int32_t>(ti);
                        er.width            = W;
                        er.ref_width        = ref_w;
                        er.position         = pos;
                        er.target           = target;
                        er.top1_match       = top1_eq;
                        er.ref_nll          = rh.nll;
                        er.test_nll         = info.nll;
                        er.exact_kl         = static_cast<float>(kl_exact);
                        er.top256_kl        = static_cast<float>(kl_t256);
                        er.max_logit_diff   = static_cast<float>(max_ld);
                        er.max_logprob_diff = static_cast<float>(max_lpd);
                    }
                }
            }
            const NamedCounts after = named(fwd.path_counts());
            for (std::size_t i = 0; i < ran.size(); ++i) ran[i].second += after[i].second - before[i].second;
        }

        if (is_r0) {
            const double mean_nll = nll_sum / static_cast<double>(total);
            const double ppl      = std::exp(mean_nll);
            std::cout << "width " << W << ": rows " << total << ", mean NLL " << mean_nll
                      << ", PPL " << ppl << ", trunk "
                      << 1000.0 * trunk_s / (static_cast<double>(total) / W) << " ms/step\n";
            if (ref_reader) {
                const double ref_nll = ref_nll_sum / static_cast<double>(total);
                const double ref_ppl = std::exp(ref_nll);
                const double ex_kl   = exact_kl_sum / static_cast<double>(total);
                const double t2_kl   = top256_kl_sum / static_cast<double>(total);
                std::cout << std::fixed << std::setprecision(6)
                          << "  EXACT FULL-262K vs ref T=" << ref_w << ": KL=" << ex_kl
                          << " (top256=" << t2_kl << ", tail=" << (ex_kl - t2_kl) << ")"
                          << " | top1=" << std::setprecision(4)
                          << (top1_sum / static_cast<double>(total))
                          << " | dNLL=" << std::showpos << std::setprecision(6)
                          << (mean_nll - ref_nll) << std::noshowpos
                          << " | PPL=" << std::setprecision(4) << ppl << " vs ref " << ref_ppl
                          << " | max_logit_diff(mean=" << std::setprecision(4)
                          << (max_ldiff_sum / static_cast<double>(total))
                          << ", worst=" << max_ldiff_worst
                          << ") | worst_lp_diff=" << max_lpdiff_worst << "\n"
                          << std::defaultfloat;
            }
            std::cout << "  paths ran:";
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
    }

    if (tp > 1) {
        std::uint8_t flag = missing_path ? 1u : 0u;
        if (is_r0) comm->send_control(&flag, sizeof(flag));
        else comm->recv_control(&flag, sizeof(flag));
        missing_path = (flag != 0u);
    }

    if (missing_path) {
        if (is_r0) {
            if (out_stream.is_open()) { out_stream.close(); std::filesystem::remove(out_partial); }
            if (full_stream.is_open()) { full_stream.close(); std::filesystem::remove(full_partial); }
            if (exk_stream.is_open()) { exk_stream.close(); std::filesystem::remove(exk_partial); }
        }
        return 3;
    }

    if (is_r0) {
        const std::string env_js   = env_json_array();
        const std::string texts_js = texts_json();

        if (out_stream.is_open()) {
            const std::string js =
                "{\"rows\":" + std::to_string(rows.size()) +
                ",\"top\":" + std::to_string(kTop) +
                ",\"vocab\":" + std::to_string(dims::kVocab) +
                ",\"prefill\":" + std::to_string(opt.prefill) +
                ",\"tp_size\":" + std::to_string(tp) +
                ",\"perturb\":" + json_str(opt.perturb) +
                ",\"command\":" + json_str(opt.command) +
                ",\"paths\":{" + paths_json + "},\"env\":" + env_js +
                ",\"texts\":" + texts_js + "}";
            const auto len = static_cast<std::uint32_t>(js.size());
            out_stream.write(kMagic, sizeof(kMagic));
            out_stream.write(reinterpret_cast<const char*>(&len), sizeof(len));
            out_stream.write(js.data(), static_cast<std::streamsize>(js.size()));
            out_stream.write(reinterpret_cast<const char*>(rows.data()),
                             static_cast<std::streamsize>(rows.size() * sizeof(Row)));
            out_stream.close();
            if (!out_stream) throw std::runtime_error("write failed: " + out_partial);
            std::filesystem::rename(out_partial, opt.out);
            std::cout << "wrote " << rows.size() << " CHNKDPS1 rows to " << opt.out << std::endl;
        }

        if (full_stream.is_open()) {
            const std::string pjs = "{" + paths_json + "}";
            const auto plen       = static_cast<std::uint32_t>(pjs.size());
            full_stream.write(pjs.data(), static_cast<std::streamsize>(pjs.size()));
            full_stream.write(reinterpret_cast<const char*>(&plen), sizeof(plen));
            full_stream.write(kFullEndMagic, sizeof(kFullEndMagic));
            full_stream.close();
            if (!full_stream) throw std::runtime_error("write failed: " + full_partial);
            std::filesystem::rename(full_partial, opt.dump_full_path);
            std::cout << "wrote " << total_rows << " CHNKFUL1 (" << opt.full_dtype
                      << ") full-vocab rows to " << opt.dump_full_path << std::endl;
        }

        if (exk_stream.is_open()) {
            const std::string ejs =
                "{\"rows\":" + std::to_string(exact_rows.size()) +
                ",\"vocab\":" + std::to_string(dims::kVocab) +
                ",\"prefill\":" + std::to_string(opt.prefill) +
                ",\"ref_dtype\":" + json_str(ref_reader->dtype()) +
                ",\"ref_tp_size\":" + std::to_string(ref_reader->tp_size()) +
                ",\"ref_command\":" + json_str(ref_reader->command()) +
                ",\"ref_paths\":" + ref_reader->paths_json() +
                ",\"test_tp_size\":" + std::to_string(tp) +
                ",\"test_command\":" + json_str(opt.command) +
                ",\"test_paths\":{" + paths_json + "}" +
                ",\"perturb\":" + json_str(opt.perturb) +
                ",\"env\":" + env_js +
                ",\"texts\":" + texts_js + "}";
            const auto elen = static_cast<std::uint32_t>(ejs.size());
            exk_stream.write(kExactMagic, sizeof(kExactMagic));
            exk_stream.write(reinterpret_cast<const char*>(&elen), sizeof(elen));
            exk_stream.write(ejs.data(), static_cast<std::streamsize>(ejs.size()));
            exk_stream.write(reinterpret_cast<const char*>(exact_rows.data()),
                             static_cast<std::streamsize>(exact_rows.size() * sizeof(ExactCompareRow)));
            exk_stream.close();
            if (!exk_stream) throw std::runtime_error("write failed: " + exk_partial);
            std::filesystem::rename(exk_partial, opt.compare_full_out);
            std::cout << "wrote " << exact_rows.size() << " CHNKEXK1 exact full-vocab rows to "
                      << opt.compare_full_out << std::endl;
        }
    }

    if (comm) comm->barrier();
    return 0;
}

// Bit-exact GPU parity verifier: un-sliced [0, kLayers) prefill vs layer-sliced [0, K), [K, 2K)...
// using PrefillSliceBuffer with aggressive ws.* clobber between EVERY slice (works on TP=1 & TP=2).
inline int verify_sliced_prefill(int slice_blocks, const std::vector<std::int32_t>& toks,
                                 const model::ModelWeights& weights, model::ModelState& state,
                                 model::Workspace& ws, model::Forward& fwd, cudaStream_t stream,
                                 comm::RdmaTransport* comm = nullptr) {
    const int T = static_cast<int>(toks.size());
    if (T <= 0) throw std::invalid_argument("--verify-sliced-prefill needs >= 1 token");
    if (T > state.capacity()) {
        throw std::invalid_argument("--verify-sliced-prefill requires --ctx >= " +
                                    std::to_string(T) + " (got " +
                                    std::to_string(state.capacity()) + ")");
    }
    if (slice_blocks < 1 || slice_blocks >= dims::kLayers) {
        throw std::invalid_argument("--verify-sliced-prefill blocks must be in 1..39");
    }
    const int tp       = weights.tp_size();
    const int rank     = weights.tp_rank();
    const int V_local  = dims::kVocab / tp;
    const bool eagle3  = weights.has_eagle3_fusion();

    std::vector<std::int32_t> pos(static_cast<std::size_t>(T));
    std::iota(pos.begin(), pos.end(), 0);

    // 1. Reference un-sliced [0, kLayers) pass.
    state.reset(stream);
    CUDA_CHECK(cudaMemcpyAsync(ws.tokens, toks.data(), static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.positions, pos.data(), static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, stream));
    model::StepIo ref_io{};
    ref_io.pass                = model::Pass::Prefill;
    ref_io.T                   = T;
    ref_io.tokens              = ws.tokens;
    ref_io.positions           = ws.positions;
    ref_io.cold_start          = true;
    ref_io.last_position       = T - 1;
    ref_io.compute_logits      = true;
    ref_io.last_row_only       = true;
    ref_io.allow_screened_head = false;
    fwd.run_trunk(ref_io, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto ref_hidden = read_device(reinterpret_cast<const std::uint16_t*>(ws.hidden),
                                        static_cast<std::size_t>(T) * dims::kHidden);
    const auto ref_logits = read_device(ws.logits, static_cast<std::size_t>(V_local));
    std::vector<std::uint16_t> ref_eagle;
    if (eagle3) {
        ref_eagle = read_device(reinterpret_cast<const std::uint16_t*>(ws.mtp_trunk_hidden()),
                                static_cast<std::size_t>(T) * dims::kHidden);
    }

    // 2. Layer-sliced pass using PrefillSliceBuffer with full ws clobber between EVERY slice!
    model::PrefillSliceOptions psopt{};
    psopt.max_tokens        = T;
    psopt.has_eagle3_fusion = eagle3;
    model::PrefillSliceBuffer slice_buf(psopt);
    auto& sl = slice_buf.get();

    state.reset(stream);
    CUDA_CHECK(cudaMemcpyAsync(sl.tokens, toks.data(), static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(sl.positions, pos.data(), static_cast<std::size_t>(T) * 4,
                               cudaMemcpyHostToDevice, stream));

    int num_slices = 0;
    for (int b = 0; b < dims::kLayers; b += slice_blocks) {
        const int b_end  = std::min(dims::kLayers, b + slice_blocks);
        const bool last  = (b_end == dims::kLayers);
        model::StepIo sio{};
        sio.pass                = model::Pass::Prefill;
        sio.T                   = T;
        sio.tokens              = sl.tokens;
        sio.positions           = sl.positions;
        sio.cold_start          = true;
        sio.last_position       = T - 1;
        sio.compute_logits      = last;
        sio.last_row_only       = true;
        sio.allow_screened_head = false;
        sio.block_begin         = b;
        sio.block_end           = b_end;
        sio.slice_X             = sl.X;
        sio.slice_eagle_taps    = eagle3 ? sl.eagle_taps.data() : nullptr;
        fwd.run_trunk(sio, stream);

        if (!last) {
            // Aggressively clobber decode workspace scratch to prove 100% isolation!
            CUDA_CHECK(cudaMemsetAsync(ws.X, 0x5A,
                                       static_cast<std::size_t>(T) * dims::kStreams * dims::kHidden * 2,
                                       stream));
            CUDA_CHECK(cudaMemsetAsync(ws.norm_a, 0x5A,
                                       static_cast<std::size_t>(T) * dims::kHidden * 2, stream));
            CUDA_CHECK(cudaMemsetAsync(ws.norm_b, 0x5A,
                                       static_cast<std::size_t>(T) * dims::kHidden * 2, stream));
            CUDA_CHECK(cudaMemsetAsync(ws.norm_a_q, 0x5A,
                                       static_cast<std::size_t>(T) * dims::kHidden, stream));
            CUDA_CHECK(cudaMemsetAsync(ws.norm_a_s, 0x5A,
                                       static_cast<std::size_t>(T) * (dims::kHidden >> 5), stream));
            CUDA_CHECK(cudaMemsetAsync(ws.tokens, 0x5A, static_cast<std::size_t>(T) * 4, stream));
            CUDA_CHECK(cudaMemsetAsync(ws.positions, 0x5A, static_cast<std::size_t>(T) * 4, stream));
        }
        ++num_slices;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto got_hidden = read_device(reinterpret_cast<const std::uint16_t*>(ws.hidden),
                                        static_cast<std::size_t>(T) * dims::kHidden);
    const auto got_logits = read_device(ws.logits, static_cast<std::size_t>(V_local));

    std::size_t hid_diffs = 0;
    for (std::size_t i = 0; i < ref_hidden.size(); ++i) {
        if (ref_hidden[i] != got_hidden[i]) ++hid_diffs;
    }
    std::size_t logit_diffs = 0;
    double max_abs_diff     = 0.0;
    for (std::size_t i = 0; i < ref_logits.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(ref_logits[i]) !=
            std::bit_cast<std::uint32_t>(got_logits[i])) {
            ++logit_diffs;
        }
        max_abs_diff = std::max(max_abs_diff,
                                std::fabs(static_cast<double>(ref_logits[i]) -
                                          static_cast<double>(got_logits[i])));
    }
    std::size_t eagle_diffs = 0;
    if (eagle3) {
        const auto got_eagle = read_device(reinterpret_cast<const std::uint16_t*>(ws.mtp_trunk_hidden()),
                                           static_cast<std::size_t>(T) * dims::kHidden);
        for (std::size_t i = 0; i < ref_eagle.size(); ++i) {
            if (ref_eagle[i] != got_eagle[i]) ++eagle_diffs;
        }
    }

    // Also verify warm continuation (start_pos > 0, cold_start = false): run [0..T/2) un-sliced,
    // then compare [T/2..T) un-sliced vs sliced to verify live GDP + DSA KV continuation parity!
    std::size_t warm_hid_diffs   = 0;
    std::size_t warm_logit_diffs = 0;
    double warm_max_abs          = 0.0;
    if (T >= 128) {
        const int half = T / 2;
        auto run_prefix = [&]() {
            state.reset(stream);
            CUDA_CHECK(cudaMemcpyAsync(ws.tokens, toks.data(), static_cast<std::size_t>(half) * 4,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(ws.positions, pos.data(), static_cast<std::size_t>(half) * 4,
                                       cudaMemcpyHostToDevice, stream));
            model::StepIo pio{};
            pio.pass           = model::Pass::Prefill;
            pio.T              = half;
            pio.tokens         = ws.tokens;
            pio.positions      = ws.positions;
            pio.cold_start     = true;
            pio.last_position  = half - 1;
            pio.compute_logits = false;
            fwd.run_trunk(pio, stream);
        };
        // Warm reference.
        run_prefix();
        CUDA_CHECK(cudaMemcpyAsync(ws.tokens, toks.data() + half,
                                   static_cast<std::size_t>(T - half) * 4, cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(ws.positions, pos.data() + half,
                                   static_cast<std::size_t>(T - half) * 4, cudaMemcpyHostToDevice,
                                   stream));
        model::StepIo wref{};
        wref.pass                = model::Pass::Prefill;
        wref.T                   = T - half;
        wref.tokens              = ws.tokens;
        wref.positions           = ws.positions;
        wref.cold_start          = false;
        wref.last_position       = T - 1;
        wref.compute_logits      = true;
        wref.last_row_only       = true;
        wref.allow_screened_head = false;
        fwd.run_trunk(wref, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto wref_hid = read_device(reinterpret_cast<const std::uint16_t*>(ws.hidden),
                                          static_cast<std::size_t>(T - half) * dims::kHidden);
        const auto wref_log = read_device(ws.logits, static_cast<std::size_t>(V_local));

        // Warm sliced with ws clobber between slices.
        run_prefix();
        CUDA_CHECK(cudaMemcpyAsync(sl.tokens, toks.data() + half,
                                   static_cast<std::size_t>(T - half) * 4, cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(sl.positions, pos.data() + half,
                                   static_cast<std::size_t>(T - half) * 4, cudaMemcpyHostToDevice,
                                   stream));
        for (int b = 0; b < dims::kLayers; b += slice_blocks) {
            const int b_end = std::min(dims::kLayers, b + slice_blocks);
            const bool last = (b_end == dims::kLayers);
            model::StepIo wsio{};
            wsio.pass                = model::Pass::Prefill;
            wsio.T                   = T - half;
            wsio.tokens              = sl.tokens;
            wsio.positions           = sl.positions;
            wsio.cold_start          = false;
            wsio.last_position       = T - 1;
            wsio.compute_logits      = last;
            wsio.last_row_only       = true;
            wsio.allow_screened_head = false;
            wsio.block_begin         = b;
            wsio.block_end           = b_end;
            wsio.slice_X             = sl.X;
            wsio.slice_eagle_taps    = eagle3 ? sl.eagle_taps.data() : nullptr;
            fwd.run_trunk(wsio, stream);
            if (!last) {
                CUDA_CHECK(cudaMemsetAsync(ws.X, 0xA5,
                                           static_cast<std::size_t>(T - half) * dims::kStreams *
                                               dims::kHidden * 2,
                                           stream));
                CUDA_CHECK(cudaMemsetAsync(ws.norm_a, 0xA5,
                                           static_cast<std::size_t>(T - half) * dims::kHidden * 2,
                                           stream));
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto wgot_hid = read_device(reinterpret_cast<const std::uint16_t*>(ws.hidden),
                                          static_cast<std::size_t>(T - half) * dims::kHidden);
        const auto wgot_log = read_device(ws.logits, static_cast<std::size_t>(V_local));
        for (std::size_t i = 0; i < wref_hid.size(); ++i) {
            if (wref_hid[i] != wgot_hid[i]) ++warm_hid_diffs;
        }
        for (std::size_t i = 0; i < wref_log.size(); ++i) {
            if (std::bit_cast<std::uint32_t>(wref_log[i]) !=
                std::bit_cast<std::uint32_t>(wgot_log[i])) {
                ++warm_logit_diffs;
            }
            warm_max_abs = std::max(warm_max_abs,
                                    std::fabs(static_cast<double>(wref_log[i]) -
                                              static_cast<double>(wgot_log[i])));
        }
    }

    int local_ok = (hid_diffs == 0 && logit_diffs == 0 && eagle_diffs == 0 &&
                    warm_hid_diffs == 0 && warm_logit_diffs == 0)
                       ? 1
                       : 0;
    int all_ok   = local_ok;
    if (tp > 1 && comm != nullptr) {
        int peer_ok = 1;
        if (rank == 0) {
            comm->recv_control(&peer_ok, sizeof(peer_ok));
            all_ok = (local_ok && peer_ok) ? 1 : 0;
            comm->send_control(&all_ok, sizeof(all_ok));
        } else {
            comm->send_control(&local_ok, sizeof(local_ok));
            comm->recv_control(&all_ok, sizeof(all_ok));
        }
    }
    if (rank == 0) {
        std::cout << (all_ok ? "PASS" : "FAIL") << " --verify-sliced-prefill (T=" << T
                  << ", blocks/slice=" << slice_blocks << ", slices=" << num_slices
                  << ", tp=" << tp << "): cold(hidden_diffs=" << hid_diffs << "/" << ref_hidden.size()
                  << ", logit_diffs=" << logit_diffs << "/" << ref_logits.size()
                  << ", max_abs=" << max_abs_diff
                  << "), warm(hidden_diffs=" << warm_hid_diffs
                  << ", logit_diffs=" << warm_logit_diffs << ", max_abs=" << warm_max_abs << ")";
        if (eagle3) std::cout << ", eagle3_diffs=" << eagle_diffs << "/" << ref_eagle.size();
        std::cout << std::endl;
    }
    return all_ok ? 0 : 1;
}

// EAGLE-3 / MTP teacher feature dumper matching scripts/train_eagle3_mtp.py (EAGMNF01 -> EAGFEA01).
inline int dump_eagle_features(const std::string& manifest_path, const std::string& out_path,
                               int topk, const model::ModelWeights& weights,
                               model::ModelState& state, model::Workspace& ws,
                               model::Forward& fwd, cudaStream_t stream) {
    if (weights.tp_size() != 1) {
        throw std::invalid_argument("--dump-eagle-features requires --tp-size 1");
    }
    if (out_path.empty()) throw std::invalid_argument("--dump-eagle-features needs --dump-eagle-out");
    if (topk < 1 || topk > 512) throw std::invalid_argument("--dump-eagle-topk must be in 1..512");

    std::ifstream in(manifest_path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read manifest: " + manifest_path);
    struct ManifestHdr {
        char magic[8];
        std::uint32_t ver, num_seqs, max_seq_len, total_dump_tokens, pad0, pad1;
    } mhdr{};
    static_assert(sizeof(ManifestHdr) == 32);
    in.read(reinterpret_cast<char*>(&mhdr), sizeof(mhdr));
    if (!in || std::memcmp(mhdr.magic, "EAGMNF01", 8) != 0 || mhdr.ver != 1u) {
        throw std::runtime_error("invalid EAGMNF01 manifest: " + manifest_path);
    }

    struct SeqEntry {
        std::uint32_t hdr[10];  // seq_id, split, cls_id, samp, orig, turn, flen, plen, dstart, D
        std::vector<std::int32_t> tokens;
    };
    std::vector<SeqEntry> seqs(mhdr.num_seqs);
    std::uint32_t split_counts[2] = {0, 0};
    for (std::uint32_t i = 0; i < mhdr.num_seqs; ++i) {
        in.read(reinterpret_cast<char*>(seqs[i].hdr), sizeof(seqs[i].hdr));
        const std::uint32_t flen = seqs[i].hdr[6];
        seqs[i].tokens.resize(flen);
        in.read(reinterpret_cast<char*>(seqs[i].tokens.data()),
                static_cast<std::streamsize>(flen * sizeof(std::int32_t)));
        if (!in) throw std::runtime_error("truncated EAGMNF01 sequence");
        if (static_cast<int>(flen) > state.capacity()) {
            throw std::runtime_error("manifest sequence needs --ctx >= " + std::to_string(flen));
        }
        split_counts[seqs[i].hdr[1] == 0 ? 0 : 1] += 1;
    }

    const bool single_file = (out_path.size() >= 4 && out_path.substr(out_path.size() - 4) == ".eag");
    std::ofstream outs[2];
    auto write_feat_hdr = [&](std::ofstream& f, std::uint32_t nseq) {
        struct FeatHdr {
            char magic[8];
            std::uint32_t ver, num_seqs, hidden, num_taps;
            std::uint32_t taps[4];
            std::uint32_t topk_v, fmt, pad[4];
        } fh{{'E', 'A', 'G', 'F', 'E', 'A', '0', '1'},
             1u,
             nseq,
             static_cast<std::uint32_t>(dims::kHidden),
             4u,
             {static_cast<std::uint32_t>(dims::kEagle3TapLayers[0]),
              static_cast<std::uint32_t>(dims::kEagle3TapLayers[1]),
              static_cast<std::uint32_t>(dims::kEagle3TapLayers[2]),
              static_cast<std::uint32_t>(dims::kLayers)},
             static_cast<std::uint32_t>(topk),
             1u,
             {0u, 0u, 0u, 0u}};
        static_assert(sizeof(FeatHdr) == 64);
        f.write(reinterpret_cast<const char*>(&fh), sizeof(fh));
    };

    if (single_file) {
        outs[0].open(out_path, std::ios::binary | std::ios::trunc);
        if (!outs[0]) throw std::runtime_error("cannot write " + out_path);
        write_feat_hdr(outs[0], mhdr.num_seqs);
    } else {
        std::filesystem::create_directories(out_path);
        const auto train_p = (std::filesystem::path(out_path) / "train.eag").string();
        const auto eval_p  = (std::filesystem::path(out_path) / "eval.eag").string();
        outs[0].open(train_p, std::ios::binary | std::ios::trunc);
        outs[1].open(eval_p, std::ios::binary | std::ios::trunc);
        if (!outs[0] || !outs[1]) throw std::runtime_error("cannot write train.eag/eval.eag in " + out_path);
        write_feat_hdr(outs[0], split_counts[0]);
        write_feat_hdr(outs[1], split_counts[1]);
    }

    // Allocate 3 temporary tap buffers sized to ws.options.max_tokens so we capture L12/L26/L39
    // even when no EAGLE-3 overlay weights are loaded.
    const int chunk_cap = std::min<int>(ws.options.max_tokens, ws.options.logit_rows);
    DeviceBuffer tap_buf(static_cast<std::size_t>(dims::kEagle3Taps) *
                         static_cast<std::size_t>(chunk_cap) * dims::kHidden * sizeof(__nv_bfloat16));
    std::array<__nv_bfloat16*, dims::kEagle3Taps> tap_ptrs{};
    for (int ti = 0; ti < dims::kEagle3Taps; ++ti) {
        tap_ptrs[static_cast<std::size_t>(ti)] =
            static_cast<__nv_bfloat16*>(tap_buf.p) +
            static_cast<std::size_t>(ti) * static_cast<std::size_t>(chunk_cap) * dims::kHidden;
    }

    constexpr int H          = dims::kHidden;
    constexpr int S_COLS     = H / 32;
    constexpr int V          = dims::kVocab;
    std::vector<std::int32_t> order(static_cast<std::size_t>(V));

    for (std::uint32_t si = 0; si < mhdr.num_seqs; ++si) {
        const auto& seq           = seqs[si];
        const std::uint32_t flen  = seq.hdr[6];
        const std::uint32_t dstart = seq.hdr[8];
        const std::uint32_t D     = seq.hdr[9];
        const std::uint32_t dend  = dstart + D;
        if (dend > flen) throw std::runtime_error("EAGMNF01 dump range exceeds flen");

        std::vector<std::int32_t> d_toks(D), d_next(D);
        for (std::uint32_t i = 0; i < D; ++i) {
            d_toks[i] = seq.tokens[dstart + i];
            d_next[i] = (dstart + i + 1 < flen) ? seq.tokens[dstart + i + 1] : dims::kTokEos;
        }
        std::array<std::vector<std::uint8_t>, 4> codes;
        std::array<std::vector<std::uint8_t>, 4> scales;
        for (int ti = 0; ti < 4; ++ti) {
            codes[static_cast<std::size_t>(ti)].resize(static_cast<std::size_t>(D) * H);
            scales[static_cast<std::size_t>(ti)].resize(static_cast<std::size_t>(D) * S_COLS);
        }
        std::vector<std::int32_t> top_ids(static_cast<std::size_t>(D) * topk);
        std::vector<std::uint16_t> top_p16(static_cast<std::size_t>(D) * topk);
        std::vector<float> top_mass(D, 0.0f);

        state.reset(stream);
        for (std::uint32_t pos = 0; pos < dend;) {
            const int T = static_cast<int>(std::min<std::uint32_t>(
                static_cast<std::uint32_t>(chunk_cap), dend - pos));
            const bool overlaps_dump = (pos + static_cast<std::uint32_t>(T) > dstart);
            std::vector<std::int32_t> hpos(static_cast<std::size_t>(T));
            std::iota(hpos.begin(), hpos.end(), static_cast<int>(pos));
            CUDA_CHECK(cudaMemcpyAsync(ws.tokens, seq.tokens.data() + pos,
                                       static_cast<std::size_t>(T) * 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(ws.positions, hpos.data(),
                                       static_cast<std::size_t>(T) * 4, cudaMemcpyHostToDevice, stream));
            model::StepIo io{};
            io.pass                = model::Pass::Prefill;
            io.T                   = T;
            io.tokens              = ws.tokens;
            io.positions           = ws.positions;
            io.cold_start          = (pos == 0);
            io.last_position       = static_cast<int>(pos) + T - 1;
            io.compute_logits      = overlaps_dump;
            io.last_row_only       = false;
            io.allow_screened_head = false;
            io.slice_eagle_taps    = overlaps_dump ? tap_ptrs.data() : nullptr;
            fwd.run_trunk(io, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            if (overlaps_dump) {
                const std::uint32_t r0  = (dstart > pos) ? (dstart - pos) : 0u;
                const std::uint32_t r1  = std::min<std::uint32_t>(static_cast<std::uint32_t>(T), dend - pos);
                const std::uint32_t cnt = r1 - r0;
                const std::uint32_t dst_off = pos + r0 - dstart;

                for (int ti = 0; ti < 4; ++ti) {
                    const __nv_bfloat16* src =
                        (ti < 3) ? tap_ptrs[static_cast<std::size_t>(ti)] : ws.hidden;
                    const auto h_bf16 = read_device(
                        reinterpret_cast<const std::uint16_t*>(src + static_cast<std::size_t>(r0) * H),
                        static_cast<std::size_t>(cnt) * H);
                    for (std::uint32_t j = 0; j < cnt; ++j) {
                        quantize_bf16_row_mxfp8(
                            h_bf16.data() + static_cast<std::size_t>(j) * H, H,
                            codes[static_cast<std::size_t>(ti)].data() +
                                static_cast<std::size_t>(dst_off + j) * H,
                            scales[static_cast<std::size_t>(ti)].data() +
                                static_cast<std::size_t>(dst_off + j) * S_COLS);
                    }
                }
                const auto h_logits = read_device(
                    ws.logits + static_cast<std::size_t>(r0) * V, static_cast<std::size_t>(cnt) * V);
                for (std::uint32_t j = 0; j < cnt; ++j) {
                    const float* row = h_logits.data() + static_cast<std::size_t>(j) * V;
                    float best       = row[0];
                    for (int v = 0; v < V; ++v) best = std::max(best, row[v]);
                    double sum = 0.0;
                    for (int v = 0; v < V; ++v) sum += std::exp(static_cast<double>(row[v] - best));
                    const double lse = static_cast<double>(best) + std::log(sum);
                    std::iota(order.begin(), order.end(), 0);
                    auto higher = [&](std::int32_t a, std::int32_t b) {
                        return row[a] != row[b] ? row[a] > row[b] : a < b;
                    };
                    std::nth_element(order.begin(), order.begin() + topk, order.end(), higher);
                    std::sort(order.begin(), order.begin() + topk, higher);
                    double mass = 0.0;
                    for (int k = 0; k < topk; ++k) {
                        const double p = std::exp(static_cast<double>(row[order[k]]) - lse);
                        mass += p;
                        top_ids[static_cast<std::size_t>(dst_off + j) * topk + k] = order[k];
                        top_p16[static_cast<std::size_t>(dst_off + j) * topk + k] =
                            f32_to_fp16(static_cast<float>(p));
                    }
                    top_mass[dst_off + j] = static_cast<float>(mass);
                }
            }
            pos += static_cast<std::uint32_t>(T);
        }

        std::ofstream& dst = single_file ? outs[0] : outs[seq.hdr[1] == 0 ? 0 : 1];
        dst.write(reinterpret_cast<const char*>(seq.hdr), sizeof(seq.hdr));
        dst.write(reinterpret_cast<const char*>(d_toks.data()),
                  static_cast<std::streamsize>(d_toks.size() * sizeof(std::int32_t)));
        dst.write(reinterpret_cast<const char*>(d_next.data()),
                  static_cast<std::streamsize>(d_next.size() * sizeof(std::int32_t)));
        for (int ti = 0; ti < 4; ++ti) {
            dst.write(reinterpret_cast<const char*>(codes[static_cast<std::size_t>(ti)].data()),
                      static_cast<std::streamsize>(codes[static_cast<std::size_t>(ti)].size()));
            dst.write(reinterpret_cast<const char*>(scales[static_cast<std::size_t>(ti)].data()),
                      static_cast<std::streamsize>(scales[static_cast<std::size_t>(ti)].size()));
        }
        dst.write(reinterpret_cast<const char*>(top_ids.data()),
                  static_cast<std::streamsize>(top_ids.size() * sizeof(std::int32_t)));
        dst.write(reinterpret_cast<const char*>(top_p16.data()),
                  static_cast<std::streamsize>(top_p16.size() * sizeof(std::uint16_t)));
        dst.write(reinterpret_cast<const char*>(top_mass.data()),
                  static_cast<std::streamsize>(top_mass.size() * sizeof(float)));
        if ((si + 1) % 25 == 0 || si + 1 == mhdr.num_seqs) {
            std::cout << "dumped eagle features " << (si + 1) << "/" << mhdr.num_seqs << std::endl;
        }
    }
    for (auto& o : outs) {
        if (o.is_open()) {
            o.flush();
            if (!o.good()) throw std::runtime_error("failed writing EAGLE-3 features to " + out_path);
            o.close();
        }
    }
    std::cout << "wrote EAGLE-3 features (" << mhdr.num_seqs << " seqs) to " << out_path << std::endl;
    return 0;
}

}  // namespace chonkengine::score
