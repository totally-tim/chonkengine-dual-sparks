// Modified for chonkengine from cinference:src/ops/kernel/sampling_device.cuh @ 383e5db. See NOTICE.
#pragma once

// Shared implementation primitives for sampling and speculative acceptance over FP32 logits.
// The ordering key is exact for finite logits (including numeric-zero ties); candidate storage is
// bounded by kSamplerCandidateCap (128) and all global staging is supplied by the caller.

#include "kernels/common/score_id_order.cuh"
#include "kernels/head/head.h"
#include "kernels/head/sampling_workspace.h"

#include <climits>
#include <cstdint>
#include <math_constants.h>

namespace chonkengine::kernels {

// Fast exact descending 32-lane bitonic warp sort and top-32 merge (zero CUB overhead).
__device__ __forceinline__ unsigned long long sampling_warp_sort32_desc(unsigned long long v,
                                                                        int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, stride);
            const bool lo_lane         = ((lane & stride) == 0);
            const bool take_max        = (lo_lane != asc);
            v                          = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}

__device__ __forceinline__ unsigned long long sampling_warp_merge_top32(unsigned long long top32,
                                                                        unsigned long long cand32,
                                                                        int lane) {
    // Exact 32-lane bitonic merge of two descending sorted warp lists -> top 32 descending.
    cand32 = __shfl_xor_sync(0xffffffffu, cand32, 31);
    top32  = (top32 > cand32) ? top32 : cand32;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const unsigned long long o = __shfl_xor_sync(0xffffffffu, top32, d);
        if ((top32 < o) != ((lane & d) != 0)) top32 = o;
    }
    return top32;
}

// Backwards-compatible alias kept for any internal caller.
__device__ __forceinline__ unsigned long long sampling_warp_merge_top20(unsigned long long top32,
                                                                        unsigned long long cand32,
                                                                        int lane) {
    return sampling_warp_merge_top32(top32, cand32, lane);
}

__device__ __forceinline__ unsigned long long
sampling_warp_merge_top32_from32(unsigned long long top32, unsigned long long in_key, int cap,
                                 int lane) {
    const unsigned long long thresh = __shfl_sync(0xffffffffu, top32, cap - 1);
    const unsigned int mask         = __ballot_sync(0xffffffffu, in_key > thresh);
    if (mask == 0u) return top32;
    const unsigned long long sorted_in = sampling_warp_sort32_desc(in_key, lane);
    return sampling_warp_merge_top32(top32, sorted_in, lane);
}

__device__ __forceinline__ unsigned long long
sampling_warp_merge_top20_from32(unsigned long long top32, unsigned long long in_key, int cap,
                                 int lane) {
    return sampling_warp_merge_top32_from32(top32, in_key, cap, lane);
}

// -----------------------------------------------------------------------------
// Exact 128-element warp bitonic merge (4 keys/lane x 32 lanes, striped layout idx = r * 32 + lane).
// Mathematically exact by Batcher's Bitonic Split & Merge theorem.
// -----------------------------------------------------------------------------
struct WarpTop128 {
    unsigned long long k[4];
};

__device__ __forceinline__ WarpTop128 warp_top128_zero() {
    return WarpTop128{{0ull, 0ull, 0ull, 0ull}};
}

__device__ __forceinline__ unsigned long long warp_top128_get(const WarpTop128& a, int idx,
                                                              int lane) {
    const int r                = idx >> 5;
    const int l                = idx & 31;
    const unsigned long long v = (r == 0) ? a.k[0]
                                          : ((r == 1) ? a.k[1] : ((r == 2) ? a.k[2] : a.k[3]));
    return __shfl_sync(0xffffffffu, v, l);
}

__device__ __forceinline__ void warp_top128_bitonic_sort_desc(WarpTop128& a, int lane) {
    // Stride 64: pair (0, 2) and (1, 3) within each lane (0 shuffles).
    if (a.k[0] < a.k[2]) {
        const unsigned long long tmp = a.k[0];
        a.k[0]                       = a.k[2];
        a.k[2]                       = tmp;
    }
    if (a.k[1] < a.k[3]) {
        const unsigned long long tmp = a.k[1];
        a.k[1]                       = a.k[3];
        a.k[3]                       = tmp;
    }
    // Stride 32: pair (0, 1) and (2, 3) within each lane (0 shuffles).
    if (a.k[0] < a.k[1]) {
        const unsigned long long tmp = a.k[0];
        a.k[0]                       = a.k[1];
        a.k[1]                       = tmp;
    }
    if (a.k[2] < a.k[3]) {
        const unsigned long long tmp = a.k[2];
        a.k[2]                       = a.k[3];
        a.k[3]                       = tmp;
    }
    // Strides 16, 8, 4, 2, 1 independently across each 32-lane row.
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, a.k[r], d);
            if ((a.k[r] < o) != ((lane & d) != 0)) a.k[r] = o;
        }
    }
}

// Merge two descending 128-element warp lists -> exact top 128 descending.
__device__ __forceinline__ WarpTop128 warp_top128_merge(WarpTop128 a, WarpTop128 b, int lane) {
    const unsigned long long b3 = __shfl_xor_sync(0xffffffffu, b.k[3], 31);
    const unsigned long long b2 = __shfl_xor_sync(0xffffffffu, b.k[2], 31);
    const unsigned long long b1 = __shfl_xor_sync(0xffffffffu, b.k[1], 31);
    const unsigned long long b0 = __shfl_xor_sync(0xffffffffu, b.k[0], 31);
    a.k[0]                      = (a.k[0] > b3) ? a.k[0] : b3;
    a.k[1]                      = (a.k[1] > b2) ? a.k[1] : b2;
    a.k[2]                      = (a.k[2] > b1) ? a.k[2] : b1;
    a.k[3]                      = (a.k[3] > b0) ? a.k[3] : b0;
    warp_top128_bitonic_sort_desc(a, lane);
    return a;
}

// Merge one descending 32-element warp list into a descending 128-element warp list.
__device__ __forceinline__ WarpTop128 warp_top128_merge_sorted32(WarpTop128 a,
                                                                 unsigned long long sorted32,
                                                                 int lane) {
    const unsigned long long rev = __shfl_xor_sync(0xffffffffu, sorted32, 31);
    a.k[3]                       = (a.k[3] > rev) ? a.k[3] : rev;
    warp_top128_bitonic_sort_desc(a, lane);
    return a;
}

// Threshold-filtered ingest of 32 unsorted lane keys into top-`cap` (1 <= cap <= 128).
__device__ __forceinline__ WarpTop128 warp_top128_merge_from32(WarpTop128 a,
                                                               unsigned long long in_key, int cap,
                                                               int lane) {
    const unsigned long long thresh = warp_top128_get(a, cap - 1, lane);
    if (__ballot_sync(0xffffffffu, in_key > thresh) == 0u) return a;
    const unsigned long long sorted_in = sampling_warp_sort32_desc(in_key, lane);
    return warp_top128_merge_sorted32(a, sorted_in, lane);
}

// -----------------------------------------------------------------------------
// Exact online softmax (max_logit, sum_exp) primitives (bit-identical under TP=2 rank swap).
// -----------------------------------------------------------------------------
__device__ __forceinline__ LocalTopKStats sampling_lse_zero() {
    return LocalTopKStats{-CUDART_INF_F, 0.0f};
}

__device__ __forceinline__ void sampling_lse_add(LocalTopKStats& st, float x, float inv_t) {
    if (!::isfinite(x)) return;
    if (!(st.sum_exp > 0.0f)) {
        st.max_logit = x;
        st.sum_exp   = 1.0f;
    } else if (x <= st.max_logit) {
        st.sum_exp += __expf((x - st.max_logit) * inv_t);
    } else {
        st.sum_exp   = st.sum_exp * __expf((st.max_logit - x) * inv_t) + 1.0f;
        st.max_logit = x;
    }
}

__device__ __forceinline__ LocalTopKStats sampling_lse_merge(LocalTopKStats a, LocalTopKStats b,
                                                             float inv_t) {
    if (!(a.sum_exp > 0.0f)) return b;
    if (!(b.sum_exp > 0.0f)) return a;
    if (a.max_logit > b.max_logit) {
        return LocalTopKStats{a.max_logit,
                              a.sum_exp + b.sum_exp * __expf((b.max_logit - a.max_logit) * inv_t)};
    }
    if (b.max_logit > a.max_logit) {
        return LocalTopKStats{b.max_logit,
                              b.sum_exp + a.sum_exp * __expf((a.max_logit - b.max_logit) * inv_t)};
    }
    return LocalTopKStats{a.max_logit, a.sum_exp + b.sum_exp};
}

__device__ __forceinline__ LocalTopKStats sampling_lse_warp_reduce(LocalTopKStats st, float inv_t) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        LocalTopKStats other;
        other.max_logit = __shfl_down_sync(0xffffffffu, st.max_logit, offset);
        other.sum_exp   = __shfl_down_sync(0xffffffffu, st.sum_exp, offset);
        st              = sampling_lse_merge(st, other, inv_t);
    }
    return st;
}

__device__ __forceinline__ LocalTopKStats sampling_lse_block_reduce(LocalTopKStats st, float inv_t,
                                                                    LocalTopKStats* warp_buf) {
    st             = sampling_lse_warp_reduce(st, inv_t);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) warp_buf[warp] = st;
    __syncthreads();
    if (warp == 0) {
        const int nwarps = static_cast<int>(blockDim.x) >> 5;
        st               = (lane < nwarps) ? warp_buf[lane] : sampling_lse_zero();
        st               = sampling_lse_warp_reduce(st, inv_t);
    }
    return st;
}

// Computes exact full-vocab Z in `exp((x - m_top) / T)` units when top_p < 1, min_p <= 0, and
// top_k does not explicitly truncate below kSamplerCandidateCap (otherwise returns 0.0f).
__device__ __forceinline__ float sampling_full_z_for_row(const SamplingConfig& cfg, float m_top,
                                                         const LocalTopKStats* local_stats,
                                                         const LocalTopKStats* peer_stats,
                                                         std::int64_t row) {
    if (local_stats == nullptr || !(cfg.temperature > 0.0f) || !::isfinite(m_top)) return 0.0f;
    if (cfg.min_p > 0.0f || !(cfg.top_p < 1.0f)) return 0.0f;
    if (cfg.top_k > 0 && cfg.top_k < kSamplerCandidateCap) return 0.0f;
    const float inv_t = 1.0f / cfg.temperature;
    LocalTopKStats st = local_stats[row];
    if (peer_stats != nullptr) {
        st = sampling_lse_merge(st, peer_stats[row], inv_t);
    }
    if (!(st.sum_exp > 0.0f) || !::isfinite(st.max_logit)) return 0.0f;
    return st.sum_exp * __expf((st.max_logit - m_top) * inv_t);
}

__device__ inline unsigned long long sampling_block_max_key(unsigned long long key,
                                                            unsigned long long* warp_keys) {
    constexpr unsigned int kMask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned long long other = __shfl_down_sync(kMask, key, offset);
        if (other > key) { key = other; }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { warp_keys[warp] = key; }
    __syncthreads();
    key = (warp == 0 && lane < static_cast<int>(blockDim.x >> 5)) ? warp_keys[lane] : 0ull;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            const unsigned long long other = __shfl_down_sync(kMask, key, offset);
            if (other > key) { key = other; }
        }
    }
    return key;
}

__host__ __device__ __forceinline__ unsigned long long sampling_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Uniform float in [0,1) from (seed, position, purpose, sub). Pure function of its inputs so it
// is safe under CUDA-graph replay (no mutable RNG state).
__host__ __device__ __forceinline__ float sampling_uniform(unsigned long long seed, int position,
                                                           int purpose, unsigned int sub) {
    unsigned long long key = seed;
    key                    = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
               0xD1B54A32D192ED03ull));
    key = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(purpose)) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1Dull));
    const unsigned int bits = static_cast<unsigned int>(key >> 40); // 24 bits
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

// Prefill, including packed rows, can end at a preempted decode position.
// Seeded replay must then use the same RNG purpose and FP32 CDF as plain_target_draw.
__device__ __forceinline__ int sampling_pick_row(const SamplingConfig& cfg, unsigned long long seed,
                                                  int position, int purpose, unsigned int sub,
                                                  const float* prob, int n) {
    const bool replay = purpose == kSamplePurposePrefill && cfg.replay_seed && cfg.resumes_decode;
    float goal = sampling_uniform(seed, position, replay ? kSamplePurposeDecode : purpose, sub);
    if (replay) {
        float mass = 0.0f;
        for (int j = 0; j < n; ++j) mass += prob[j];
        if (mass <= 0.0f) return 0;
        goal *= mass;
    }
    float acc = 0.0f;
    for (int j = 0; j < n; ++j) {
        acc += prob[j];
        if (goal < acc) return j;
    }
    return n - 1;
}

// chonkengine-fast: drafter proposal for one slot over N candidate scores (single thread).
// probs = softmax(scores / (temperature * scale)), then (cut < 1) only the shortest
// highest-probability set reaching `cut` mass is kept (ties: lower index) and renormalised; the
// others are 0. Returns the candidate index drawn with uniform u; never a zeroed candidate.
template <int N>
__device__ inline int draft_shaped_sample(const float* scores, float temperature, float scale,
                                          float cut, float u, float* probs) {
    float max_s = scores[0];
    for (int c = 1; c < N; ++c) max_s = fmaxf(max_s, scores[c]);
    const float temp = temperature * scale;
    float z          = 0.0f;
    for (int c = 0; c < N; ++c) {
        probs[c] = scores[c] == max_s ? 1.0f : expf((scores[c] - max_s) / temp);
        z += probs[c];
    }
    for (int c = 0; c < N; ++c) probs[c] /= z;
    if (cut < 1.0f) {
        bool keep[N] = {};
        float mass   = 0.0f;
        for (int k = 0; k < N && mass < cut; ++k) {
            int best = -1;
            for (int c = 0; c < N; ++c) {
                if (!keep[c] && (best < 0 || probs[c] > probs[best])) best = c;
            }
            keep[best] = true;
            mass += probs[best];
        }
        for (int c = 0; c < N; ++c) probs[c] = keep[c] ? probs[c] / mass : 0.0f;
    }
    int picked = -1;
    float cdf  = 0.0f;
    for (int c = 0; c < N; ++c) {
        if (!(probs[c] > 0.0f)) continue;
        picked = c;
        cdf += probs[c];
        if (u < cdf) break;
    }
    return picked < 0 ? 0 : picked;
}

__device__ __forceinline__ unsigned long long sampling_sort_key(float v, int idx) {
    return score_id_order_key(v, idx);
}

__device__ __forceinline__ float sampling_key_float(unsigned long long key) {
    return score_from_order_key(key);
}

__device__ __forceinline__ int sampling_key_index(unsigned long long key) {
    return id_from_order_key(key);
}

__device__ __forceinline__ int sampling_candidate_cap(const SamplingConfig& cfg,
                                                      std::int32_t vocab) {
    // top_k is clamped to the pipeline cap: top_k <= 0 (no explicit limit) or a top_k larger
    // than the cap both select the full kSamplerCandidateCap set.
    int cap = kSamplerCandidateCap;
    if (cfg.top_k > 0 && cfg.top_k < cap) { cap = cfg.top_k; }
    if (vocab < cap) { cap = vocab; }
    return cap;
}

__device__ __forceinline__ int sampling_partial_offset(const SamplingWorkspace& workspace, int col,
                                                       int partial, int j) {
    return ((col * workspace.partial_stride + partial) * kSamplerCandidateCap) + j;
}

__device__ __forceinline__ int sampling_partial_stat_offset(const SamplingWorkspace& workspace,
                                                            int col, int partial) {
    return col * workspace.partial_stride + partial;
}

__device__ __forceinline__ int sampling_dist_offset(int col, int j) {
    return col * kSamplerCandidateCap + j;
}

__host__ __device__ inline float apply_token_penalties(float x, const SamplingConfig& cfg, int count) {
    if (count != 0 && cfg.repetition_penalty != 1.0f) {
        x = x < 0.0f ? x * cfg.repetition_penalty : x / cfg.repetition_penalty;
    }
    const int generated = count & ~kPromptSeen;
    if (generated > 0) {
        x -= cfg.frequency_penalty * static_cast<float>(generated);
        x -= cfg.presence_penalty;
    }
    return x;
}

__device__ __forceinline__ bool target_token_allowed(const SamplingTokenFilter& f, int id) {
    if (!f.size) return true;
    const int* ids = f.ids_device ? f.ids_device : f.ids_inline;
    for (int i = 0; i < f.size; ++i) {
        if (ids[i] == id) return !f.exclude;
    }
    return f.exclude;
}

// Applies presence/frequency/repetition penalties to a raw logit with optional speculative overlay.
__device__ __forceinline__ float sampling_adjusted_logit(float raw, int v, const SamplingConfig& c,
                                                         const std::int32_t* overlay = nullptr,
                                                         int overlay_len             = 0) {
    float x = raw;
    if (!c.uses_token_counts()) { return x; }
    int cnt = c.token_counts != nullptr ? c.token_counts[v] : 0;
    for (int j = 0; j < overlay_len; ++j) {
        if (overlay[j] == v) { ++cnt; }
    }
    return apply_token_penalties(x, c, cnt);
}

// Thread-local filtering shared by prefill, plain decode and speculative verification.
// When `full_z > 0.0f` (exact full-vocab partition sum in exp((x - cand_val[0]) / T) units),
// `cfg.min_p <= 0.0f`, `cfg.top_p < 1.0f`, and `cfg.top_k` does not explicitly truncate below
// `kSamplerCandidateCap`, `top_p` compares against `max(full_z, surv_sum)` so truncated tail mass
// never shrinks the nucleus threshold and prematurely prunes tokens inside the top-K support.
__device__ inline int sampling_support(const SamplingConfig& cfg, const float* cand_val,
                                       int n, float* prob, float full_z = 0.0f) {
    const float m     = cand_val[0];
    const float inv_t = 1.0f / cfg.temperature;
    for (int j = 0; j < n; ++j) {
        prob[j] = __expf((cand_val[j] - m) * inv_t);
    }
    // Match Mistral reference sampler.py: apply min_p FIRST, then compute top_p over surviving mass.
    const float e0           = prob[0];
    const float min_p_thresh = (cfg.min_p > 0.0f) ? cfg.min_p * e0 : -1.0f;
    int n_minp               = 0;
    float surv_sum           = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (min_p_thresh >= 0.0f && prob[j] < min_p_thresh) { break; }
        surv_sum += prob[j];
        n_minp = j + 1;
    }
    if (n_minp < 1) {
        n_minp   = 1;
        surv_sum = prob[0];
    }
    int support = n_minp;
    if (cfg.top_p < 1.0f) {
        const bool use_full_z = (cfg.min_p <= 0.0f) &&
                                (cfg.top_k <= 0 || cfg.top_k >= kSamplerCandidateCap) &&
                                (full_z > 0.0f);
        const float top_p_denom  = use_full_z ? fmaxf(full_z, surv_sum) : surv_sum;
        const float top_p_target = cfg.top_p * top_p_denom;
        float cum                = 0.0f;
        support                  = 0;
        for (int j = 0; j < n_minp; ++j) {
            cum += prob[j];
            support = j + 1;
            if (cum >= top_p_target) { break; }
        }
        if (support < 1) { support = 1; }
    }
    float ssum = 0.0f;
    for (int j = 0; j < support; ++j) { ssum += prob[j]; }
    const float inv = 1.0f / ssum;
    for (int j = 0; j < support; ++j) { prob[j] *= inv; }
    // With top_p=1 and min_p=0 the suffix can underflow to zero. A rounded
    // CDF that ends below one must fall back to a positive-weight candidate.
    while (support > 1 && prob[support - 1] == 0.0f) --support;
    return support;
}

// Turns the sorted candidates cand_val[0..n) into the normalized truncated support prob[0..*n).
__device__ inline void sampling_normalize_support(const SamplingConfig& cfg, float* cand_val,
                                                  int* cand_idx, float* prob, int* n_support,
                                                  int n, float full_z = 0.0f) {
    if (threadIdx.x == 0) {
        while (n > 1 && cand_idx[n - 1] < 0) --n;
        *n_support = sampling_support(cfg, cand_val, n, prob, full_z);
    }
    __syncthreads();
}

// thread-0 helper: inverse-CDF pick over a normalized `prob[0..n-1]` support, optionally
// excluding `exclude` (a rejected draft token) and renormalizing over the remainder. `u` is a
// uniform in [0,1). Returns the chosen vocab id.
__device__ __forceinline__ int sampling_pick_from_support(const int* cand_idx, const float* prob,
                                                          int n, int exclude, float u) {
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        mass += prob[j];
    }
    if (mass <= 0.0f) {
        return cand_idx[0];
    }
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = -1;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        acc += prob[j];
        picked = cand_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

// thread-0 helper: inverse-CDF pick from the residual max(0, p - q) of speculative sampling,
// renormalized. p is `prob[0..n)` over cand_idx, q is `q_prob[0..q_n)` over q_idx (ids absent
// from q have q = 0). `u` is a uniform in [0,1). Returns the chosen vocab id.
__device__ __forceinline__ int sampling_pick_residual(const int* cand_idx, const float* prob, int n,
                                                      const std::int32_t* q_idx, const float* q_prob,
                                                      int q_n, float u) {
    float residual[kSamplerCandidateCap];
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        float q = 0.0f;
        for (int t = 0; t < q_n; ++t) {
            if (q_idx[t] == cand_idx[j]) {
                q = q_prob[t];
                break;
            }
        }
        residual[j] = prob[j] > q ? prob[j] - q : 0.0f;
        mass += residual[j];
    }
    if (mass <= 0.0f) {
        return cand_idx[0];
    }
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = cand_idx[0];
    for (int j = 0; j < n; ++j) {
        if (!(residual[j] > 0.0f)) { continue; }
        acc += residual[j];
        picked = cand_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

} // namespace chonkengine::kernels
