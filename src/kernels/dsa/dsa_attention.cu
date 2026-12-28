// NoPE DSA Sparse MQA Attention superkernel for Mistral 5 Nano:
//   H = 16 (TP=1) or 8 (TP=2) Q heads, KV = 1 MQA head, D = 256, scale = 1/16, NoPE.
//   Supports native fp8_ds_mla KV cache (528 B/tok) AND BF16 KV cache (1024 B/tok).
//   100% Tensor Core across ALL batch/decode/tree/prefill sizes (T >= 1):
//     - Fp8 == true : exact cvt.rn.f16x2.e4m3x2 + Q*(1/16) FP16 + tile-max-normalized 2-part FP16
//                     P@V via mma_f16 (FP32 accum; 4x fewer unpack ops, 20-bit prob mantissa, 0 KL)
//     - Fp8 == false: exact BF16 + 2-part BF16 P@V via mma_bf16 (no FP16 overflow on unscaled BF16 KV)
//   K[16, 64] @ Q[8, 64]^T saturates all 16 MMA rows even at T=1, q_heads=8 (TP=2)!
//   Split-K with PDL-launched FP32 LSE merge for small T (splits=12 @ T=4 -> 48/48 GB10 SMs),
//   direct output for prefill, and single-launch batched packed prefill.

#include "kernels/dsa/dsa.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/dsa/dsa_load.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <math_constants.h>
#include <stdexcept>
#include <type_traits>

namespace chonkengine::kernels {
namespace {

constexpr int kD           = dims::kDsaHeadDim;  // 256
constexpr int kTopK        = dims::kIndexerTopK; // 2048
constexpr int kMaxSplit    = 48;
constexpr float kScale     = 0.0625f;            // 1 / sqrt(256)
constexpr float kLog2E     = 1.4426950408889634f;
constexpr float kScaleLog2 = kScale * kLog2E;

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

int choose_splits(std::int32_t T, std::int32_t q_heads) noexcept {
    // Each CTA covers 8 Q heads (100% m16n8k16 utilization via K[16,64] @ Q[8,64]^T).
    const int head_groups = q_heads / 8;
    const int base_ctas   = T * head_groups;
    if (base_ctas == 1) return 48;  // T=1 @ TP=2 -> 48/48 GB10 SMs (100% SM occupancy!)
    if (base_ctas == 2) return 24;  // T=2 @ TP=2 or T=1 @ TP=1 -> 48/48 GB10 SMs!
    if (base_ctas <= 4) return 12;  // T=3..4 @ TP=2 -> 36..48/48 GB10 SMs!
    if (base_ctas <= 8) return 8;
    if (base_ctas <= 24) return 4;
    if (base_ctas <= 64) return 2;
    return 1;
}

__device__ __forceinline__ int attention_length(int pos, int capacity, int table_pages) {
    const int limit = table_pages ? min(capacity, table_pages * kDsaPageTokens) : capacity;
    return static_cast<unsigned>(pos) < static_cast<unsigned>(limit) ? pos + 1 : 0;
}

__device__ __forceinline__ int key_count(int length, const int* counts, int t) {
    return min(kTopK, max(0, (length > kTopK && counts != nullptr) ? counts[t] : length));
}

__global__ __launch_bounds__(256) void dsa_attention_merge_kernel(
    const float* __restrict__ partial_o, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, std::int32_t T, std::int32_t q_heads,
    std::int32_t splits, __nv_bfloat16* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int th = static_cast<int>(blockIdx.x);  // t * q_heads + h
    if (th >= T * q_heads) return;
    const int d = static_cast<int>(threadIdx.x);  // 0..255

    const float* m_row = pdl_coherent(partial_m) + static_cast<std::int64_t>(th) * splits;
    const float* l_row = pdl_coherent(partial_l) + static_cast<std::int64_t>(th) * splits;
    const float* o_all = pdl_coherent(partial_o);

    // Compute per-split weights ONCE in warp 0 (up to 48 splits -> 2 warp ops, 256x fewer exp2f!).
    __shared__ float s_w[kMaxSplit];
    __shared__ float s_inv_l;
    if (d < 32) {
        const int s0   = d;
        const int s1   = d + 32;
        const float m0 = (s0 < splits) ? m_row[s0] : -CUDART_INF_F;
        const float m1 = (s1 < splits) ? m_row[s1] : -CUDART_INF_F;
        const float g_max = warp_max(fmaxf(m0, m1));
        float l_part = 0.0f;
        if (s0 < splits) {
            const float l0 = l_row[s0];
            const float w0 = (g_max > -CUDART_INF_F && l0 > 0.0f) ? exp2f(m0 - g_max) : 0.0f;
            s_w[s0]        = w0;
            l_part         = fmaf(w0, l0, l_part);
        }
        if (s1 < splits) {
            const float l1 = l_row[s1];
            const float w1 = (g_max > -CUDART_INF_F && l1 > 0.0f) ? exp2f(m1 - g_max) : 0.0f;
            s_w[s1]        = w1;
            l_part         = fmaf(w1, l1, l_part);
        }
        const float l_sum = warp_sum(l_part);
        if (d == 0) s_inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    float o_sum       = 0.0f;
    if (inv_l > 0.0f) {
        const float* o_row = o_all + static_cast<std::int64_t>(th) * splits * kD + d;
        for (int s = 0; s < splits; ++s) {
            const float w = s_w[s];
            if (w > 0.0f) o_sum = fmaf(w, o_row[static_cast<std::int64_t>(s) * kD], o_sum);
        }
    }
    out[static_cast<std::int64_t>(th) * kD + d] = __float2bfloat16_rn(o_sum * inv_l);
}

// Four warps own disjoint 64-wide stripes of Q, K, V and O. Only the FP32
// dot products cross warps. A tile covers 16 keys and one or two groups of
// eight heads (one TP=1 query, two dense TP=2 queries, or a single TP=2 row).
namespace tc {

constexpr int kWarps = 4;
constexpr int kKeys  = 16;
constexpr int kCols  = kD / kWarps;
static_assert(kCols == 64);

struct Stripe {
    uint4 data[kKeys][kCols / 8];

    // One 128-bit vector per bank quartet. Both the eight vector stores
    // across a row and the eight row addresses of ldmatrix are permutations.
    __device__ __forceinline__ uint4& at(int row, int vec) {
        return data[row][vec ^ (row & 7)];
    }
};

struct alignas(16) Scores {
    float partial[kWarps][kKeys][8];

    // Write pairs of heads, read even and odd keys separately. Folding
    // bit 2 into bit 0 makes even rows 0,2,4,6 distinct modulo four.
    __device__ __forceinline__ float* row(int warp, int key) {
        return partial[warp][key ^ ((key >> 2) & 1)];
    }
};

struct Tile {
    Stripe v[kWarps];
    Scores scores[2];
};

struct Shared {
    Stripe k[kWarps];
    Tile tiles[2];
};
static_assert(sizeof(Shared) == 32 * 1024);

// Raw-FP8 SMEM bank for cp.async double-buffered FP8 attention:
//   - Half the SMEM of FP16 (4 KiB K + 4 KiB V = 8 KiB/bank -> 20 KiB Groups=1, 24 KiB Groups=2)
//     raising GB10 occupancy from 3 CTAs/SM to 4 CTAs/SM (512 threads/SM)!
//   - Zero bank conflicts on both 16B cp.async and ldmatrix_x4 / ldmatrix_x4_t!
struct StripeFp8 {
    uint4 data[kKeys][kCols / 16];  // 16 keys x 64 E4M3 bytes = 1 KiB/warp

    __device__ __forceinline__ uint4& at(int row, int vec) {
        return data[row][vec ^ ((row >> 1) & 3)];
    }
};

struct BankFp8 {
    StripeFp8 k[kWarps];  // 4 KiB
    StripeFp8 v[kWarps];  // 4 KiB
};

template <int Groups>
struct SharedFp8 {
    BankFp8 banks[2];       // 16 KiB
    Scores scores[2][Groups];  // 4 KiB (Groups=1) or 8 KiB (Groups=2)
};
static_assert(sizeof(SharedFp8<1>) == 20 * 1024);
static_assert(sizeof(SharedFp8<2>) == 24 * 1024);

struct Page {
    int offset, pp;

    __device__ __forceinline__ int slot(int pages) const {
        if (static_cast<unsigned>(pp) >= static_cast<unsigned>(pages)) return -1;
        return pp * kDsaPageTokens + offset;
    }
};

template <bool TreeMask = false>
struct KeyList {
    const int* ids;
    const int* table;
    int length;
    int k_begin;
    int k_end;
    // Tree-only metadata (zero-cost when TreeMask == false):
    int tree_pos0;
    int tree_nodes;
    std::uint32_t tree_mask;
    int hist_len;
    int n_anc;
    const int* anc_pos;

    // Each of the first 16 lanes resolves one key for the whole warp.
    __device__ __forceinline__ int position(int first, int lane) const {
        const int i = first + lane;
        if (lane >= kKeys || i >= k_end) return -1;
        if (ids != nullptr) return ids[i];
        if constexpr (TreeMask) {
            if (i < hist_len) return i;
            const int a = i - hist_len;
            return (a < n_anc) ? anc_pos[a] : -1;
        } else {
            return i;
        }
    }

    __device__ __forceinline__ Page lookup(int pos) const {
        if (pos < 0 || pos >= length) return {0, -1};
        if constexpr (TreeMask) {
            // Dense tree keys were already compacted to visible ancestors in position();
            // sparse ids[] may still hold non-ancestor tree positions that must be masked out.
            if (ids != nullptr && pos >= tree_pos0) {
                const int j = pos - tree_pos0;
                if (j >= tree_nodes || ((tree_mask & (1u << j)) == 0u)) return {0, -1};
            }
        }
        const int lp = pos / kDsaPageTokens;
        return {pos % kDsaPageTokens, table ? table[lp] : lp};
    }
};

// Zero-error 1-instruction E4M3FN -> FP16 unpack (every finite E4M3 is exact in FP16).
__device__ __forceinline__ uint2 expand_fp8_f16(unsigned bits) {
    const std::uint32_t lo = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(bits));
    const std::uint32_t hi = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(bits >> 16));
    return make_uint2(lo, hi);
}

struct Scale {
    float2 k;
    float v;
};

struct PendingBf16 {
    uint4 k[4], v[4];
    unsigned valid;

    __device__ __forceinline__ void fetch(const DsaKvCache& cache, int slot, int warp, int lane) {
        valid = __ballot_sync(kFullWarpMask, slot >= 0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int s = __shfl_sync(kFullWarpMask, slot, 4 * i + lane / 8);
            k[i] = v[i] = {};
            if (s < 0) continue;
            const auto idx = static_cast<std::int64_t>(s) * (kD / 8) + warp * 8 + (lane & 7);
            k[i]           = static_cast<const uint4*>(cache.k)[idx];
            v[i]           = static_cast<const uint4*>(cache.v)[idx];
        }
    }

    __device__ __forceinline__ void stage(Stripe& keys, Stripe& values, int lane) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int key       = i * 4 + lane / 8;
            const int col       = lane & 7;
            keys.at(key, col)   = k[i];
            values.at(key, col) = v[i];
        }
    }
};

template <bool Fp8>
struct Query {
    unsigned b[4][2];

    template <bool Cv = false>
    __device__ __forceinline__ void load(const __nv_bfloat16* q, int warp, int lane) {
        const int head = lane / 4;
        if constexpr (Fp8) {
            // Interleaved 4-col order matches raw-FP8 ldmatrix_x4 + in-register expand_fp8_f16
            // with zero prmt/shuffle and 64-bit contiguous Q loads!
            const int col = warp * kCols + 4 * (lane & 3);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto* p = q + head * kD + col + i * 16;
                unsigned raw0, raw1;
                if constexpr (Cv) {
                    asm volatile("ld.global.cv.v2.u32 {%0,%1}, [%2];"
                                 : "=r"(raw0), "=r"(raw1)
                                 : "l"(p)
                                 : "memory");
                } else {
                    const uint2 v = load_vec<uint2>(p);
                    raw0          = v.x;
                    raw1          = v.y;
                }
                const float2 f0  = __bfloat1622float2(load_vec<__nv_bfloat162>(&raw0));
                const float2 f1  = __bfloat1622float2(load_vec<__nv_bfloat162>(&raw1));
                const __half2 h0 = __floats2half2_rn(f0.x * kScale, f0.y * kScale);
                const __half2 h1 = __floats2half2_rn(f1.x * kScale, f1.y * kScale);
                b[i][0]          = load_vec<unsigned>(&h0);
                b[i][1]          = load_vec<unsigned>(&h1);
            }
        } else {
            const int col = warp * kCols + 2 * (lane & 3);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto* p = q + head * kD + col + i * 16;
                unsigned raw0, raw1;
                if constexpr (Cv) {
                    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(raw0) : "l"(p) : "memory");
                    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(raw1) : "l"(p + 8) : "memory");
                } else {
                    raw0 = load_vec<unsigned>(p);
                    raw1 = load_vec<unsigned>(p + 8);
                }
                b[i][0] = raw0;
                b[i][1] = raw1;
            }
        }
    }
};

// Raw-FP8 async stage directly into SMEM via 16B cp.async (zero register staging arrays!).
template <bool Streaming = false>
__device__ __forceinline__ void stage_fp8_async(
    BankFp8& dst, const DsaKvCache& cache, int slot, int warp, int lane,
    Scale& scale_out, unsigned& valid_out) {
    valid_out = __ballot_sync(kFullWarpMask, slot >= 0);
    scale_out = {};
    if (slot >= 0) {
        const auto group = static_cast<std::int64_t>(slot) * 2;
        if constexpr (Streaming) {
            scale_out.k = load_cs<float2>(cache.k_scale + group);
            scale_out.v = load_cs<float>(cache.v_scale + group + (warp >> 1));
        } else {
            scale_out.k = load_vec<float2>(cache.k_scale + group);
            scale_out.v = cache.v_scale[group + (warp >> 1)];
        }
    }
    const auto* k_base = static_cast<const std::uint8_t*>(cache.k);
    const auto* v_base = static_cast<const std::uint8_t*>(cache.v);
    const int vec      = lane & 3;
    const int col_off  = warp * kCols + vec * 16;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int key = i * 8 + (lane >> 2);
        const int s   = __shfl_sync(kFullWarpMask, slot, key);
        const int len = (s >= 0) ? 16 : 0;
        const std::int64_t byte_off =
            (s >= 0) ? (static_cast<std::int64_t>(s) * kD + col_off) : 0;
        cp_async_zfill<16, Cache::cg>(&dst.k[warp].at(key, vec), k_base + byte_off, len);
        cp_async_zfill<16, Cache::cg>(&dst.v[warp].at(key, vec), v_base + byte_off, len);
    }
    cp_commit();
}

// K_fp8[16, 64] @ Q[8, 64]^T via 2x ldmatrix_x4 + in-register expand_fp8_f16 + 4x mma_f16.
template <int Groups>
__device__ __forceinline__ void score_fp8(StripeFp8& keys, Scores (&scores_out)[Groups],
                                          const Query<true> (&q)[Groups], int warp, int lane) {
    float dot[Groups][4]{};
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        unsigned r0, r1, r2, r3;
        const auto addr = smem_addr(&keys.at(lane & 15, pair * 2 + (lane >> 4)));
        ldmatrix_x4(r0, r1, r2, r3, addr);
        const uint2 e0 = expand_fp8_f16(r0);
        const uint2 e1 = expand_fp8_f16(r1);
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            auto& c = dot[g];
            mma_f16(c[0], c[1], c[2], c[3], e0.x, e1.x, e0.y, e1.y,
                    q[g].b[pair * 2][0], q[g].b[pair * 2][1]);
        }
        const uint2 e2 = expand_fp8_f16(r2);
        const uint2 e3 = expand_fp8_f16(r3);
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            auto& c = dot[g];
            mma_f16(c[0], c[1], c[2], c[3], e2.x, e3.x, e2.y, e3.y,
                    q[g].b[pair * 2 + 1][0], q[g].b[pair * 2 + 1][1]);
        }
    }
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        const int head = 2 * (lane & 3);
        store_vec(scores_out[g].row(warp, lane / 4) + head, make_float2(dot[g][0], dot[g][1]));
        store_vec(scores_out[g].row(warp, lane / 4 + 8) + head, make_float2(dot[g][2], dot[g][3]));
    }
}

// K[16,64] @ Q[8,64]^T (BF16 path).
template <int Groups>
__device__ __forceinline__ void score_bf16(Stripe& keys, Tile& tile, const Query<false> (&q)[Groups],
                                           int warp, int lane) {
    float dot[Groups][4]{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned a0, a1, a2, a3;
        const auto addr = smem_addr(&keys.at(lane & 15, 2 * i + lane / 16));
        ldmatrix_x4(a0, a1, a2, a3, addr);
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            auto& c = dot[g];
            mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, q[g].b[i][0], q[g].b[i][1]);
        }
    }
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        const int head = 2 * (lane & 3);
        store_vec(tile.scores[g].row(warp, lane / 4) + head, make_float2(dot[g][0], dot[g][1]));
        store_vec(tile.scores[g].row(warp, lane / 4 + 8) + head, make_float2(dot[g][2], dot[g][3]));
    }
}

__device__ __forceinline__ int score_key(int lane, int i) {
    return 2 * (lane & 3) + (i & 1) + (i / 2) * 8;
}

template <bool Fp8>
struct Softmax {
    float maximum = -INFINITY;
    float sum     = 0.0f;

    // Four consecutive lanes cover a head. The four keys per lane are
    // laid out as an MMA A fragment, with the low residual part in rows 8..15.
    __device__ __forceinline__ uint4 update(Scores& scores, unsigned mask, int lane, float& alpha,
                                            float& v_tile_scale, const Scale (&scale)[4]) {
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int key  = score_key(lane, i);
            const int h    = lane / 4;
            const float lo = scores.row(0, key)[h] + scores.row(1, key)[h];
            const float hi = scores.row(2, key)[h] + scores.row(3, key)[h];
            if constexpr (Fp8) {
                // Q already absorbed kScale = 1/16 -> multiply only by kLog2E.
                const float dot = lo * scale[i].k.x + hi * scale[i].k.y;
                x[i]            = (mask & (1u << key)) ? dot * kLog2E : -CUDART_INF_F;
            } else {
                const float dot = lo + hi;
                x[i]            = (mask & (1u << key)) ? dot * kScaleLog2 : -CUDART_INF_F;
            }
        }
        // An entirely masked tile must never evaluate -inf - -inf.
        const float local = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
        const float next  = fmaxf(maximum, warp_max<4>(local));
        const float base  = next == -CUDART_INF_F ? 0.0f : next;
        alpha             = exp2f(maximum - base);
        maximum           = next;
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = exp2f(x[i] - base);
        sum = fmaf(sum, alpha, warp_sum<4>((x[0] + x[1]) + (x[2] + x[3])));

        if constexpr (Fp8) {
            // Normalize per-tile V scales into [0, 1] before 2-part FP16 packing so extreme
            // v_scale magnitudes never overflow or underflow FP16 (20-bit effective mantissa!).
            float vmax = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key = score_key(lane, i);
                if (mask & (1u << key)) vmax = fmaxf(vmax, fabsf(scale[i].v));
            }
            vmax = warp_max<4>(vmax);
            const float inv_vmax = (vmax > 0.0f) ? (1.0f / vmax) : 0.0f;
            v_tile_scale         = vmax;
#pragma unroll
            for (int i = 0; i < 4; ++i) x[i] *= scale[i].v * inv_vmax;

            __half2 a[4];
#pragma unroll
            for (int i = 0; i < 4; i += 2) {
                a[i] = __floats2half2_rn(x[i], x[i + 1]);
                const float2 rounded = __half22float2(a[i]);
                a[i + 1] = __floats2half2_rn(x[i] - rounded.x, x[i + 1] - rounded.y);
            }
            return pack_dsa_vector<uint4>(a);
        } else {
            v_tile_scale = 1.0f;
            __nv_bfloat162 a[4];
#pragma unroll
            for (int i = 0; i < 4; i += 2) {
                a[i] = __floats2bfloat162_rn(x[i], x[i + 1]);
                const float2 rounded = __bfloat1622float2(a[i]);
                a[i + 1] = __floats2bfloat162_rn(x[i] - rounded.x, x[i + 1] - rounded.y);
            }
            return pack_dsa_vector<uint4>(a);
        }
    }
};

template <bool Fp8>
struct Output {
    float x[8][2]{};

    __device__ __forceinline__ void accumulate(int j, uint4 a, unsigned b0, unsigned b1,
                                               float alpha, float v_tile_scale) {
        float hi0 = 0, hi1 = 0, lo0 = 0, lo1 = 0;
        if constexpr (Fp8) {
            mma_f16(hi0, hi1, lo0, lo1, a.x, a.y, a.z, a.w, b0, b1);
            x[j][0] = fmaf(x[j][0], alpha, (hi0 + lo0) * v_tile_scale);
            x[j][1] = fmaf(x[j][1], alpha, (hi1 + lo1) * v_tile_scale);
        } else {
            mma_bf16(hi0, hi1, lo0, lo1, a.x, a.y, a.z, a.w, b0, b1);
            x[j][0] = fmaf(x[j][0], alpha, hi0 + lo0);
            x[j][1] = fmaf(x[j][1], alpha, hi1 + lo1);
        }
    }

    __device__ __forceinline__ void store(__nv_bfloat16* out, float sum, int warp, int lane) const {
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        if constexpr (Fp8) {
            // Even/odd column pairs from raw-FP8 ldmatrix_x4_t + __byte_perm coalesce into 4x 64-bit stores!
            const int head = lane >> 2;
            const int col  = warp * kCols + 4 * (lane & 3);
#pragma unroll
            for (int c16 = 0; c16 < 4; ++c16) {
                const int j = c16 * 2;
                const __nv_bfloat162 p[2] = {
                    __floats2bfloat162_rn(x[j][0] * inv, x[j + 1][0] * inv),
                    __floats2bfloat162_rn(x[j][1] * inv, x[j + 1][1] * inv),
                };
                store_vec(out + head * kD + col + c16 * 16, pack_dsa_vector<uint2>(p));
            }
        } else {
            const int col = warp * kCols + 2 * (lane & 3);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                store_vec(out + (lane / 4) * kD + col + 8 * i,
                          __floats2bfloat162_rn(x[i][0] * inv, x[i][1] * inv));
            }
        }
    }

    __device__ __forceinline__ void store_partial(float* partial_o, float* partial_m,
                                                  float* partial_l, std::int64_t th_base,
                                                  int splits, int split_id, float max_val,
                                                  float sum_val, int warp, int lane) const {
        const int head            = lane / 4;
        const std::int64_t sp_idx = (th_base + head) * splits + split_id;
        float* dst_o              = partial_o + sp_idx * kD;
        if constexpr (Fp8) {
            const int col = warp * kCols + 4 * (lane & 3);
#pragma unroll
            for (int c16 = 0; c16 < 4; ++c16) {
                const int j = c16 * 2;
                store_vec(dst_o + col + c16 * 16,
                          make_float4(x[j][0], x[j + 1][0], x[j][1], x[j + 1][1]));
            }
        } else {
            const int col = warp * kCols + 2 * (lane & 3);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                store_vec(dst_o + col + 8 * i, make_float2(x[i][0], x[i][1]));
            }
        }
        if (warp == 0 && (lane & 3) == 0) {
            partial_m[sp_idx] = max_val;
            partial_l[sp_idx] = sum_val;
        }
    }
};

template <int Groups, bool DirectOut, bool TreeMask = false, bool SplitQ = false,
          bool PeerQCv = false, bool Streaming = false>
__device__ __forceinline__ void attend_fp8(
    SharedFp8<Groups>& smem, const DsaKvCache& cache, const __nv_bfloat16* qkv, int group_stride,
    const KeyList<TreeMask>& keys, int end0, int end1, __nv_bfloat16* out,
    float* partial_o = nullptr, float* partial_m = nullptr, float* partial_l = nullptr,
    std::int64_t th_base = 0, int splits = 1, int split_id = 0,
    const __nv_bfloat16* peer_q = nullptr, __nv_bfloat16* peer_out = nullptr) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    Query<true> q[Groups];
    Softmax<true> softmax[Groups];
    Output<true> o[Groups];

    const int first_pos   = keys.position(keys.k_begin, lane);
    const int next_pos    = keys.position(keys.k_begin + kKeys, lane);
    int pos               = keys.position(keys.k_begin + 2 * kKeys, lane);
    const Page first_page = keys.lookup(first_pos);
    Page page             = keys.lookup(next_pos);

    Scale cur_scale, nxt_scale;
    unsigned cur_valid = 0u, nxt_valid = 0u;
    stage_fp8_async<Streaming>(smem.banks[0], cache, first_page.slot(cache.num_pages), warp, lane,
                               cur_scale, cur_valid);

    if constexpr (SplitQ) {
        static_assert(Groups == 2 && DirectOut);
        q[0].template load<false>(qkv, warp, lane);
        q[1].template load<PeerQCv>(peer_q, warp, lane);
    } else {
#pragma unroll
        for (int g = 0; g < Groups; ++g) q[g].template load<false>(qkv + g * group_stride, warp, lane);
    }

    int bank = 0;
    for (int first = keys.k_begin; first < keys.k_end; first += kKeys) {
        const bool more = first + kKeys < keys.k_end;
        if (more) {
            stage_fp8_async<Streaming>(smem.banks[bank ^ 1], cache, page.slot(cache.num_pages),
                                       warp, lane, nxt_scale, nxt_valid);
            page = keys.lookup(pos);
            pos  = keys.position(first + 3 * kKeys, lane);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncwarp();

        score_fp8<Groups>(smem.banks[bank].k[warp], smem.scores[bank], q, warp, lane);
        __syncthreads();

        Scale scale[4]{};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int key = score_key(lane, i);
            scale[i].k.x  = __shfl_sync(kFullWarpMask, cur_scale.k.x, key);
            scale[i].k.y  = __shfl_sync(kFullWarpMask, cur_scale.k.y, key);
            scale[i].v    = __shfl_sync(kFullWarpMask, cur_scale.v, key);
        }
        uint4 prob[Groups];
        float alpha[Groups];
        float vscale[Groups];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int remaining = min(kKeys, max(0, (g == 0 ? end0 : end1) - first));
            const unsigned mask = cur_valid & ((1u << remaining) - 1u);
            prob[g]             = softmax[g].update(smem.scores[bank][g], mask, lane, alpha[g],
                                                    vscale[g], scale);
        }

        // P @ V via 2x ldmatrix_x4_t + __byte_perm even/odd de-interleave + expand_fp8_f16!
        // Unpack one pair at a time to keep Groups=2 <= 128 regs (STACK:0 at 4 CTAs/SM!).
        StripeFp8& vals = smem.banks[bank].v[warp];
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            unsigned r0, r1, r2, r3;
            const auto addr = smem_addr(&vals.at(lane & 15, pair * 2 + (lane >> 4)));
            ldmatrix_x4_t(r0, r1, r2, r3, addr);
            const int j = pair * 4;
            {
                const uint2 be0 = expand_fp8_f16(__byte_perm(r0, r1, 0x6420u));
#pragma unroll
                for (int g = 0; g < Groups; ++g) {
                    o[g].accumulate(j + 0, prob[g], be0.x, be0.y, alpha[g], vscale[g]);
                }
            }
            {
                const uint2 bo0 = expand_fp8_f16(__byte_perm(r0, r1, 0x7531u));
#pragma unroll
                for (int g = 0; g < Groups; ++g) {
                    o[g].accumulate(j + 1, prob[g], bo0.x, bo0.y, alpha[g], vscale[g]);
                }
            }
            {
                const uint2 be1 = expand_fp8_f16(__byte_perm(r2, r3, 0x6420u));
#pragma unroll
                for (int g = 0; g < Groups; ++g) {
                    o[g].accumulate(j + 2, prob[g], be1.x, be1.y, alpha[g], vscale[g]);
                }
            }
            {
                const uint2 bo1 = expand_fp8_f16(__byte_perm(r2, r3, 0x7531u));
#pragma unroll
                for (int g = 0; g < Groups; ++g) {
                    o[g].accumulate(j + 3, prob[g], bo1.x, bo1.y, alpha[g], vscale[g]);
                }
            }
        }

        cur_scale = nxt_scale;
        cur_valid = nxt_valid;
        bank ^= 1;
    }

    if constexpr (DirectOut) {
        if constexpr (SplitQ) {
            o[0].store(out, softmax[0].sum, warp, lane);
            o[1].store(peer_out, softmax[1].sum, warp, lane);
        } else {
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                o[g].store(out + g * 8 * kD, softmax[g].sum, warp, lane);
            }
        }
    } else {
        static_assert(Groups == 1);
        o[0].store_partial(partial_o, partial_m, partial_l, th_base, splits, split_id,
                           softmax[0].maximum, softmax[0].sum, warp, lane);
    }
}

template <int Groups, bool DirectOut, bool TreeMask = false, bool SplitQ = false,
          bool PeerQCv = false>
__device__ __forceinline__ void attend_bf16(
    Shared& smem, const DsaKvCache& cache, const __nv_bfloat16* qkv, int group_stride,
    const KeyList<TreeMask>& keys, int end0, int end1, __nv_bfloat16* out,
    float* partial_o = nullptr, float* partial_m = nullptr, float* partial_l = nullptr,
    std::int64_t th_base = 0, int splits = 1, int split_id = 0,
    const __nv_bfloat16* peer_q = nullptr, __nv_bfloat16* peer_out = nullptr) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    Query<false> q[Groups];
    Softmax<false> softmax[Groups];
    Output<false> o[Groups];
    PendingBf16 pending{};

    const int first_pos   = keys.position(keys.k_begin, lane);
    const int next_pos    = keys.position(keys.k_begin + kKeys, lane);
    int pos               = keys.position(keys.k_begin + 2 * kKeys, lane);
    const Page first_page = keys.lookup(first_pos);
    Page page             = keys.lookup(next_pos);
    pending.fetch(cache, first_page.slot(cache.num_pages), warp, lane);
    if constexpr (SplitQ) {
        static_assert(Groups == 2 && DirectOut);
        q[0].template load<false>(qkv, warp, lane);
        q[1].template load<PeerQCv>(peer_q, warp, lane);
    } else {
#pragma unroll
        for (int g = 0; g < Groups; ++g) q[g].template load<false>(qkv + g * group_stride, warp, lane);
    }
    Stripe& k = smem.k[warp];
    pending.stage(k, smem.tiles[0].v[warp], lane);
    int bank = 0;

    for (int first = keys.k_begin; first < keys.k_end; first += kKeys) {
        Tile& tile           = smem.tiles[bank];
        const unsigned valid = pending.valid;
        const bool more      = first + kKeys < keys.k_end;
        if (more) {
            pending.fetch(cache, page.slot(cache.num_pages), warp, lane);
            page = keys.lookup(pos);
            pos  = keys.position(first + 3 * kKeys, lane);
        }
        __syncwarp();
        score_bf16<Groups>(k, tile, q, warp, lane);
        __syncthreads();

        Scale scale[4]{};
        uint4 prob[Groups];
        float alpha[Groups];
        float vscale[Groups];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int remaining = min(kKeys, max(0, (g == 0 ? end0 : end1) - first));
            const unsigned mask = valid & ((1u << remaining) - 1u);
            prob[g]             = softmax[g].update(tile.scores[g], mask, lane, alpha[g],
                                                    vscale[g], scale);
        }

        bank ^= 1;
        if (more) pending.stage(k, smem.tiles[bank].v[warp], lane);
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            unsigned b0, b1, b2, b3;
            const auto addr = smem_addr(&tile.v[warp].at(lane & 15, j + lane / 16));
            ldmatrix_x4_t(b0, b1, b2, b3, addr);
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                o[g].accumulate(j, prob[g], b0, b1, alpha[g], vscale[g]);
                o[g].accumulate(j + 1, prob[g], b2, b3, alpha[g], vscale[g]);
            }
        }
    }

    if constexpr (DirectOut) {
        if constexpr (SplitQ) {
            o[0].store(out, softmax[0].sum, warp, lane);
            o[1].store(peer_out, softmax[1].sum, warp, lane);
        } else {
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                o[g].store(out + g * 8 * kD, softmax[g].sum, warp, lane);
            }
        }
    } else {
        static_assert(Groups == 1);
        o[0].store_partial(partial_o, partial_m, partial_l, th_base, splits, split_id,
                           softmax[0].maximum, softmax[0].sum, warp, lane);
    }
}

}  // namespace tc

// Split-K Tensor Core Sparse MQA Attention kernel (T >= 1, Batched, DirectOut, TreeMask):
//   Grid: (splits, T, q_heads / 8). Block: 128 threads (4 warps; FP8 20 KiB -> 4 CTAs/SM).
template <bool Fp8, bool Batched, bool DirectOut, bool TreeMask = false>
__global__ __launch_bounds__(128, Fp8 ? 4 : 3) void dsa_attention_tc_split_kernel(
    DsaKvCache cache, const __nv_bfloat16* __restrict__ qkv, std::int32_t q_heads,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ block_tables,
    std::int32_t max_pages_per_seq, std::int32_t T_per_seq, std::int32_t splits,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out, const SpecTreeDesc* __restrict__ tree) {
    pdl_wait();
    pdl_trigger();

    const int split_id = static_cast<int>(blockIdx.x);
    const int t        = static_cast<int>(blockIdx.y);
    const int head_grp = static_cast<int>(blockIdx.z);
    const int tid      = static_cast<int>(threadIdx.x);

    tc::KeyList<TreeMask> keys{};
    int pos_t       = 0;
    bool active_row = true;
    if constexpr (TreeMask) {
        const SpecTreeDesc* t_ptr = pdl_coherent(tree);
        keys.tree_pos0            = t_ptr->pos0;
        keys.tree_nodes           = min(max(t_ptr->num_nodes, 0), kSpecTreeMaxNodes);
        if (t >= keys.tree_nodes) {
            active_row = false;
        } else {
            keys.tree_mask = spec_tree_ancestor_mask(*t_ptr, t);
            pos_t          = positions ? pdl_coherent(positions)[t] : (keys.tree_pos0 + t);
        }
    } else {
        pos_t = pdl_coherent(positions)[t];
    }

    __shared__ int s_anc_pos[TreeMask ? kSpecTreeMaxDepth : 1];
    __shared__ int s_n_anc;
    const int n_keys = active_row
                           ? attention_length(pos_t, cache.capacity_tokens,
                                              Batched ? max_pages_per_seq : 0)
                           : 0;
    const bool is_sparse = active_row && (n_keys > kTopK);
    int total_k          = 0;
    if (active_row && n_keys > 0) {
        if constexpr (TreeMask) {
            if (is_sparse) {
                total_k = key_count(n_keys, pdl_coherent(counts), t);
            } else {
                // Compact visible dense tree keys into [0..hist_len-1, anc_0..anc_{d}] so
                // 16-key MMA tile boundaries match isolated linear attention 0-ULP bit-exact!
                const SpecTreeDesc* t_ptr = pdl_coherent(tree);
                keys.hist_len             = min(n_keys, max(0, keys.tree_pos0));
                if (tid == 0) {
                    const int d = min(max(t_ptr->depth[t], 0), kSpecTreeMaxDepth - 1);
                    int na      = 0;
                    for (int a = 0; a <= d; ++a) {
                        const int anc = static_cast<int>(t_ptr->ancestors[t][a]);
                        if (anc >= 0 && anc < keys.tree_nodes) {
                            const int ap = keys.tree_pos0 + anc;
                            if (ap >= keys.hist_len && ap < n_keys) s_anc_pos[na++] = ap;
                        }
                    }
                    s_n_anc = na;
                }
                __syncthreads();
                keys.anc_pos = s_anc_pos;
                keys.n_anc   = s_n_anc;
                total_k      = keys.hist_len + keys.n_anc;
            }
        } else {
            total_k = key_count(n_keys, pdl_coherent(counts), t);
        }
    }

    const std::int32_t per_split = (total_k + splits - 1) / splits;
    const std::int32_t k_begin   = split_id * per_split;
    const std::int32_t k_end     = min(total_k, k_begin + per_split);
    const std::int64_t th_base   = static_cast<std::int64_t>(t) * q_heads + head_grp * 8;

    if (k_begin >= k_end) {
        if constexpr (DirectOut) {
            __nv_bfloat16* dst = out + th_base * kD;
            for (int i = tid; i < 8 * kD / 8; i += blockDim.x) {
                store_vec(dst + 8 * i, uint4{});
            }
        } else {
            if (tid < 8) {
                const std::int64_t sp_idx = (th_base + tid) * splits + split_id;
                partial_m[sp_idx]         = -CUDART_INF_F;
                partial_l[sp_idx]         = 0.0f;
            }
        }
        return;
    }

    const int seq_id = Batched ? (t / T_per_seq) : 0;
    keys.table       = block_tables ? pdl_coherent(block_tables) +
                                          static_cast<std::int64_t>(seq_id) * max_pages_per_seq
                                    : nullptr;
    keys.ids         = (is_sparse && total_k)
                           ? pdl_coherent(selected) + static_cast<std::int64_t>(t) * kTopK
                           : nullptr;
    keys.length      = n_keys;
    keys.k_begin     = k_begin;
    keys.k_end       = k_end;

    cache.k       = pdl_coherent(cache.k);
    cache.v       = pdl_coherent(cache.v);
    cache.k_scale = pdl_coherent(cache.k_scale);
    cache.v_scale = pdl_coherent(cache.v_scale);

    const int ld              = (q_heads + 2) * kD;
    const __nv_bfloat16* q    = pdl_coherent(qkv) + static_cast<std::int64_t>(t) * ld + head_grp * 8 * kD;
    __nv_bfloat16* dst_direct = DirectOut ? (out + th_base * kD) : nullptr;
    if constexpr (Fp8) {
        __shared__ tc::SharedFp8<1> smem;
        tc::attend_fp8<1, DirectOut, TreeMask, false, false, !DirectOut>(
            smem, cache, q, 0, keys, k_end, 0, dst_direct, partial_o, partial_m, partial_l,
            th_base, splits, split_id);
    } else {
        __shared__ tc::Shared smem;
        tc::attend_bf16<1, DirectOut, TreeMask>(smem, cache, q, 0, keys, k_end, 0, dst_direct,
                                                partial_o, partial_m, partial_l, th_base, splits,
                                                split_id);
    }
}

// Prefill Tensor Core Sparse MQA kernel (splits == 1, T >= 16; pairs dense TP=2 rows & TP=1 16 heads).
// 3 CTAs/SM gives 168 regs/thread (STACK:0 even when pairing Groups=2 + Groups=1 in one kernel).
template <bool Fp8>
__global__ __launch_bounds__(128, 3) void dsa_attention_prefill_kernel(
    DsaKvCache cache, const __nv_bfloat16* __restrict__ qkv, int q_heads,
    const int* __restrict__ positions, const int* __restrict__ selected,
    const int* __restrict__ counts, const int* __restrict__ block_tables,
    int max_pages_per_seq, int T_per_seq, __nv_bfloat16* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int t   = blockIdx.x;
    const int seq = t / T_per_seq;
    const int row = t - seq * T_per_seq;
    positions     = pdl_coherent(positions);
    const int n   = attention_length(positions[t], cache.capacity_tokens, max_pages_per_seq);

    // Decide ownership on device so graph replay can change positions. Never
    // pair across sequences or share a sparse row's selection with its neighbor.
    int neighbor = 0;
    if (q_heads == 8 && n > 0 && n <= kTopK && (row ^ 1) < T_per_seq) {
        const int other = t + ((row & 1) ? -1 : 1);
        const int m     = attention_length(positions[other], cache.capacity_tokens, max_pages_per_seq);
        if (m > 0 && m <= kTopK) {
            if (row & 1) return;
            neighbor = m;
        }
    }

    auto* dst       = out + static_cast<std::int64_t>(t) * q_heads * kD;
    const int count = key_count(n, pdl_coherent(counts), t);
    if (!count) {
        for (int i = threadIdx.x; i < q_heads * kD / 8; i += blockDim.x) {
            store_vec(dst + 8 * i, uint4{});
        }
        return;
    }

    cache.k           = pdl_coherent(cache.k);
    cache.v           = pdl_coherent(cache.v);
    cache.k_scale     = pdl_coherent(cache.k_scale);
    cache.v_scale     = pdl_coherent(cache.v_scale);
    const auto* table = block_tables ? pdl_coherent(block_tables) +
                                           static_cast<std::int64_t>(seq) * max_pages_per_seq
                                     : nullptr;
    const auto* ids   = (n > kTopK && selected != nullptr)
                            ? pdl_coherent(selected) + static_cast<std::int64_t>(t) * kTopK
                            : nullptr;
    tc::KeyList<false> keys{};
    keys.ids     = ids;
    keys.table   = table;
    keys.length  = max(n, neighbor);
    keys.k_begin = 0;
    keys.k_end   = max(count, neighbor);

    const int ld  = (q_heads + 2) * kD;
    const auto* q = pdl_coherent(qkv) + static_cast<std::int64_t>(t) * ld;
    if constexpr (Fp8) {
        __shared__ union {
            tc::SharedFp8<2> s2;
            tc::SharedFp8<1> s1;
        } smem;
        if (q_heads == 16 || neighbor) {
            tc::attend_fp8<2, true, false>(smem.s2, cache, q, neighbor ? ld : 8 * kD, keys,
                                           count, neighbor ? neighbor : count, dst);
        } else {
            tc::attend_fp8<1, true, false>(smem.s1, cache, q, 0, keys, count, 0, dst);
        }
    } else {
        __shared__ tc::Shared smem;
        if (q_heads == 16 || neighbor) {
            tc::attend_bf16<2, true, false>(smem, cache, q, neighbor ? ld : 8 * kD, keys,
                                            count, neighbor ? neighbor : count, dst);
        } else {
            tc::attend_bf16<1, true, false>(smem, cache, q, 0, keys, count, 0, dst);
        }
    }
}

// Pack `q_heads` Q heads out of interleaved `qkv` ([T][(q_heads+2)*256]) into contiguous
// `q_out` ([T][q_heads*256]) — 1 CTA per row, 256 threads x 16 B vectorized copies.
__global__ __launch_bounds__(256) void dsa_pack_q_heads_kernel(
    const __nv_bfloat16* __restrict__ qkv, std::int32_t q_heads, __nv_bfloat16* __restrict__ q_out) {
    const std::int64_t t       = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t q_vecs  = static_cast<std::int64_t>(q_heads) * (kD / 8);
    const std::int64_t ld_vecs = static_cast<std::int64_t>(q_heads + 2) * (kD / 8);
    const auto* src            = reinterpret_cast<const uint4*>(qkv) + t * ld_vecs;
    auto* dst                  = reinterpret_cast<uint4*>(q_out) + t * q_vecs;
    for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < q_vecs;
         i += static_cast<std::int64_t>(blockDim.x)) {
        dst[i] = src[i];
    }
}

__global__ __launch_bounds__(256) void dsa_copy_rx_cv_kernel(const uint4* __restrict__ rx,
                                                             uint4* __restrict__ dst,
                                                             std::size_t vec_n) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < vec_n; i += stride) {
        uint4 v;
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(rx + i)
                     : "memory");
        dst[i] = v;
    }
}

// Query-owned 16-head prefill Sparse MQA Attention (TP=2 split-Q):
//   Group 0: local 8 Q heads from `qkv` (row stride `10 * 256`) -> `local_out` (stride `8 * 256`).
//   Group 1: remote 8 Q heads from `peer_q` (stride `8 * 256`, optional ld.global.cv) -> `peer_out`.
//   Each FP8/BF16 KV block is fetched ONCE for all 16 heads via tc::attend<2>, cutting KV DRAM
//   bandwidth in half with 0-ULP bit-exact parity vs independent 8-head attention!
template <bool Fp8, bool PeerQCv>
__global__ __launch_bounds__(128, 3) void dsa_attention_prefill_splitq_16h_kernel(
    DsaKvCache cache, const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ peer_q, const int* __restrict__ positions,
    const int* __restrict__ selected, const int* __restrict__ counts,
    const int* __restrict__ block_table, __nv_bfloat16* __restrict__ local_out,
    __nv_bfloat16* __restrict__ peer_out) {
    const int t        = static_cast<int>(blockIdx.x);
    const int n        = attention_length(positions[t], cache.capacity_tokens, 0);
    const int count    = key_count(n, counts, t);
    constexpr int kQ8  = 8 * kD;
    constexpr int kLd  = 10 * kD;
    auto* dst_local    = local_out + static_cast<std::int64_t>(t) * kQ8;
    auto* dst_peer     = peer_out + static_cast<std::int64_t>(t) * kQ8;

    if (!count) {
        for (int i = static_cast<int>(threadIdx.x); i < kQ8 / 8; i += blockDim.x) {
            store_vec(dst_local + 8 * i, uint4{});
            store_vec(dst_peer + 8 * i, uint4{});
        }
        return;
    }

    tc::KeyList<false> keys{};
    keys.ids     = (n > kTopK && selected != nullptr)
                       ? selected + static_cast<std::int64_t>(t) * kTopK
                       : nullptr;
    keys.table   = block_table;
    keys.length  = n;
    keys.k_begin = 0;
    keys.k_end   = count;

    const auto* q_local = qkv + static_cast<std::int64_t>(t) * kLd;
    const auto* q_peer  = peer_q + static_cast<std::int64_t>(t) * kQ8;
    if constexpr (Fp8) {
        __shared__ tc::SharedFp8<2> smem;
        tc::attend_fp8<2, true, false, true, PeerQCv>(
            smem, cache, q_local, 0, keys, count, count, dst_local, nullptr, nullptr, nullptr, 0,
            1, 0, q_peer, dst_peer);
    } else {
        __shared__ tc::Shared smem;
        tc::attend_bf16<2, true, false, true, PeerQCv>(
            smem, cache, q_local, 0, keys, count, count, dst_local, nullptr, nullptr, nullptr, 0,
            1, 0, q_peer, dst_peer);
    }
}

// Single-launch batched packed multi-sequence Tensor Core attention (replaces serial host loop!).
template <bool Fp8>
__global__ __launch_bounds__(128, Fp8 ? 4 : 3) void dsa_attention_packed_kernel(
    DsaKvCache cache, const __nv_bfloat16* __restrict__ qkv, int q_heads,
    const int* __restrict__ positions, const int* __restrict__ selected,
    const int* __restrict__ counts, DsaPackedSeqTable table, __nv_bfloat16* __restrict__ out) {
    const int flat_idx = static_cast<int>(blockIdx.x);
    int seq_id         = -1;
    int local_i        = flat_idx;
    for (int s = 0; s < table.num_seqs; ++s) {
        const int len = table.seqs[s].length;
        if (local_i < len) {
            seq_id = s;
            break;
        }
        local_i -= len;
    }
    if (seq_id < 0) return;

    const DsaPackedSeqDesc d = table.seqs[seq_id];
    const int t              = d.offset + local_i;
    const int n              = attention_length(positions[t], cache.capacity_tokens, 0);

    int neighbor = 0;
    if (q_heads == 8 && n > 0 && n <= kTopK && (local_i ^ 1) < d.length) {
        const int other = t + ((local_i & 1) ? -1 : 1);
        const int m     = attention_length(positions[other], cache.capacity_tokens, 0);
        if (m > 0 && m <= kTopK) {
            if (local_i & 1) return;
            neighbor = m;
        }
    }

    auto* dst       = out + static_cast<std::int64_t>(t) * q_heads * kD;
    const int count = key_count(n, counts, t);
    if (!count) {
        for (int i = threadIdx.x; i < q_heads * kD / 8; i += blockDim.x) {
            store_vec(dst + 8 * i, uint4{});
        }
        return;
    }

    tc::KeyList<false> keys{};
    keys.ids     = (n > kTopK && selected != nullptr)
                       ? selected + static_cast<std::int64_t>(t) * kTopK
                       : nullptr;
    keys.table   = d.block_table;
    keys.length  = max(n, neighbor);
    keys.k_begin = 0;
    keys.k_end   = max(count, neighbor);

    const int ld  = (q_heads + 2) * kD;
    const auto* q = qkv + static_cast<std::int64_t>(t) * ld;
    if constexpr (Fp8) {
        __shared__ union {
            tc::SharedFp8<2> s2;
            tc::SharedFp8<1> s1;
        } smem;
        if (q_heads == 16 || neighbor) {
            tc::attend_fp8<2, true, false>(smem.s2, cache, q, neighbor ? ld : 8 * kD, keys,
                                           count, neighbor ? neighbor : count, dst);
        } else {
            tc::attend_fp8<1, true, false>(smem.s1, cache, q, 0, keys, count, 0, dst);
        }
    } else {
        __shared__ tc::Shared smem;
        if (q_heads == 16 || neighbor) {
            tc::attend_bf16<2, true, false>(smem, cache, q, neighbor ? ld : 8 * kD, keys,
                                            count, neighbor ? neighbor : count, dst);
        } else {
            tc::attend_bf16<1, true, false>(smem, cache, q, 0, keys, count, 0, dst);
        }
    }
}

void launch_dsa_attention_impl(
    const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_heads,
    const std::int32_t* positions, const std::int32_t* selected, const std::int32_t* counts,
    const std::int32_t* block_tables, std::int32_t max_pages_per_seq, std::int32_t T,
    std::int32_t T_per_seq, bool batched, void* workspace, std::size_t workspace_bytes,
    __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    const bool fp8             = (cache.format == DsaKvFormat::Fp8);
    int splits                 = choose_splits(T, q_heads);
    const std::size_t th_total = static_cast<std::size_t>(T) * q_heads;
    while (splits > 1) {
        const std::size_t need = align256(th_total * splits * kD * sizeof(float)) +
                                 align256(th_total * splits * sizeof(float)) * 2u;
        if (workspace != nullptr && workspace_bytes >= need) break;
        splits >>= 1;
    }

    if (splits == 1 && T >= 16) {
        const auto kernel = fp8 ? dsa_attention_prefill_kernel<true>
                                : dsa_attention_prefill_kernel<false>;
        CUDA_CHECK(pdl_launch(kernel, dim3(T), dim3(tc::kWarps * 32), 0, stream,
                              cache, qkv, q_heads, positions, selected, counts, block_tables,
                              max_pages_per_seq, batched ? T_per_seq : T, out));
        return;
    }

    const dim3 grid(static_cast<unsigned int>(splits), static_cast<unsigned int>(T),
                    static_cast<unsigned int>(q_heads / 8));
    const SpecTreeDesc* no_tree = nullptr;
    if (splits == 1) {
        if (fp8) {
            const auto kernel = batched ? dsa_attention_tc_split_kernel<true, true, true, false>
                                        : dsa_attention_tc_split_kernel<true, false, true, false>;
            CUDA_CHECK(pdl_launch(kernel, grid, dim3(tc::kWarps * 32), 0, stream,
                                  cache, qkv, q_heads, positions, selected, counts, block_tables,
                                  batched ? max_pages_per_seq : 0, batched ? T_per_seq : 0, 1,
                                  nullptr, nullptr, nullptr, out, no_tree));
        } else {
            const auto kernel = batched ? dsa_attention_tc_split_kernel<false, true, true, false>
                                        : dsa_attention_tc_split_kernel<false, false, true, false>;
            CUDA_CHECK(pdl_launch(kernel, grid, dim3(tc::kWarps * 32), 0, stream,
                                  cache, qkv, q_heads, positions, selected, counts, block_tables,
                                  batched ? max_pages_per_seq : 0, batched ? T_per_seq : 0, 1,
                                  nullptr, nullptr, nullptr, out, no_tree));
        }
        return;
    }

    auto* p      = static_cast<std::uint8_t*>(workspace);
    auto* part_o = reinterpret_cast<float*>(p);
    p += align256(th_total * splits * kD * sizeof(float));
    auto* part_m = reinterpret_cast<float*>(p);
    p += align256(th_total * splits * sizeof(float));
    auto* part_l = reinterpret_cast<float*>(p);

    if (fp8) {
        const auto kernel = batched ? dsa_attention_tc_split_kernel<true, true, false, false>
                                    : dsa_attention_tc_split_kernel<true, false, false, false>;
        CUDA_CHECK(pdl_launch(kernel, grid, dim3(tc::kWarps * 32), 0, stream,
                              cache, qkv, q_heads, positions, selected, counts, block_tables,
                              batched ? max_pages_per_seq : 0, batched ? T_per_seq : 0, splits,
                              part_o, part_m, part_l, out, no_tree));
    } else {
        const auto kernel = batched ? dsa_attention_tc_split_kernel<false, true, false, false>
                                    : dsa_attention_tc_split_kernel<false, false, false, false>;
        CUDA_CHECK(pdl_launch(kernel, grid, dim3(tc::kWarps * 32), 0, stream,
                              cache, qkv, q_heads, positions, selected, counts, block_tables,
                              batched ? max_pages_per_seq : 0, batched ? T_per_seq : 0, splits,
                              part_o, part_m, part_l, out, no_tree));
    }
    CUDA_CHECK(pdl_launch(dsa_attention_merge_kernel, dim3(static_cast<unsigned int>(th_total)),
                          dim3(256), 0, stream, part_o, part_m, part_l, T, q_heads, splits, out));
}

void launch_dsa_attention_tree_impl(
    const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_heads,
    const std::int32_t* positions, const std::int32_t* selected, const std::int32_t* counts,
    const std::int32_t* block_table, std::int32_t T, const SpecTreeDesc* tree, void* workspace,
    std::size_t workspace_bytes, __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0 || tree == nullptr) return;
    const bool fp8             = (cache.format == DsaKvFormat::Fp8);
    int splits                 = choose_splits(T, q_heads);
    const std::size_t th_total = static_cast<std::size_t>(T) * q_heads;
    while (splits > 1) {
        const std::size_t need = align256(th_total * splits * kD * sizeof(float)) +
                                 align256(th_total * splits * sizeof(float)) * 2u;
        if (workspace != nullptr && workspace_bytes >= need) break;
        splits >>= 1;
    }

    const dim3 grid(static_cast<unsigned int>(splits), static_cast<unsigned int>(T),
                    static_cast<unsigned int>(q_heads / 8));
    if (splits == 1) {
        const auto kernel = fp8 ? dsa_attention_tc_split_kernel<true, false, true, true>
                                : dsa_attention_tc_split_kernel<false, false, true, true>;
        CUDA_CHECK(pdl_launch(kernel, grid, dim3(tc::kWarps * 32), 0, stream,
                              cache, qkv, q_heads, positions, selected, counts, block_table,
                              0, 0, 1, nullptr, nullptr, nullptr, out, tree));
        return;
    }

    auto* p      = static_cast<std::uint8_t*>(workspace);
    auto* part_o = reinterpret_cast<float*>(p);
    p += align256(th_total * splits * kD * sizeof(float));
    auto* part_m = reinterpret_cast<float*>(p);
    p += align256(th_total * splits * sizeof(float));
    auto* part_l = reinterpret_cast<float*>(p);

    const auto kernel = fp8 ? dsa_attention_tc_split_kernel<true, false, false, true>
                            : dsa_attention_tc_split_kernel<false, false, false, true>;
    CUDA_CHECK(pdl_launch(kernel, grid, dim3(tc::kWarps * 32), 0, stream,
                          cache, qkv, q_heads, positions, selected, counts, block_table,
                          0, 0, splits, part_o, part_m, part_l, out, tree));
    CUDA_CHECK(pdl_launch(dsa_attention_merge_kernel, dim3(static_cast<unsigned int>(th_total)),
                          dim3(256), 0, stream, part_o, part_m, part_l, T, q_heads, splits, out));
}

}  // namespace

std::size_t dsa_attention_workspace_bytes(std::int32_t max_tokens, std::int32_t tp) {
    const std::int32_t q_heads = dims::kDsaHeads / tp;
    const std::size_t th_max =
        static_cast<std::size_t>(std::min<std::int32_t>(max_tokens, 64)) * q_heads;
    const std::size_t max_slices =
        std::max<std::size_t>(th_max * 16u, static_cast<std::size_t>(kMaxSplit) * q_heads);
    return align256(max_slices * kD * sizeof(float)) +
           align256(max_slices * sizeof(float)) * 2u;
}

void dsa_attention(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_heads,
                   const std::int32_t* positions, const std::int32_t* selected,
                   const std::int32_t* counts, std::int32_t T, void* workspace,
                   std::size_t workspace_bytes, __nv_bfloat16* out, cudaStream_t stream,
                   const std::int32_t* block_table) {
    launch_dsa_attention_impl(cache, qkv, q_heads, positions, selected, counts, block_table, 0, T,
                              0, false, workspace, workspace_bytes, out, stream);
}

void dsa_attention_batched(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_heads,
                           const std::int32_t* positions, const std::int32_t* selected,
                           const std::int32_t* counts, const std::int32_t* block_tables,
                           std::int32_t max_pages_per_seq, std::int32_t B, std::int32_t T_per_seq,
                           void* workspace, std::size_t workspace_bytes, __nv_bfloat16* out,
                           cudaStream_t stream) {
    launch_dsa_attention_impl(cache, qkv, q_heads, positions, selected, counts, block_tables,
                              max_pages_per_seq, B * T_per_seq, T_per_seq, true, workspace,
                              workspace_bytes, out, stream);
}

void dsa_attention_packed(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_heads,
                          const std::int32_t* positions, const std::int32_t* selected,
                          const std::int32_t* counts, const DsaPackedSeqTable& table,
                          void* workspace, std::size_t workspace_bytes, __nv_bfloat16* out,
                          cudaStream_t stream) {
    if (table.num_seqs <= 0) return;
    std::int32_t total_t = 0;
    for (int s = 0; s < table.num_seqs; ++s) {
        if (table.seqs[s].length > 0) total_t += table.seqs[s].length;
    }
    if (total_t <= 0) return;

    // Single-launch packed Tensor Core kernel for >= 16 total rows (all sequences parallel!).
    if (total_t >= 16) {
        const auto kernel = (cache.format == DsaKvFormat::Fp8)
                                ? dsa_attention_packed_kernel<true>
                                : dsa_attention_packed_kernel<false>;
        kernel<<<static_cast<unsigned int>(total_t), tc::kWarps * 32, 0, stream>>>(
            cache, qkv, q_heads, positions, selected, counts, table, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Tiny packed batch (< 16 total rows): split-K per sequence to saturate SMs.
    const std::int32_t qkv_ld = q_heads * kD + 2 * kD;
    for (int s = 0; s < table.num_seqs; ++s) {
        const DsaPackedSeqDesc& d = table.seqs[s];
        if (d.length <= 0) continue;
        dsa_attention(cache, qkv + static_cast<std::int64_t>(d.offset) * qkv_ld, q_heads,
                      positions + d.offset,
                      selected ? selected + static_cast<std::int64_t>(d.offset) * kTopK : nullptr,
                      counts ? counts + d.offset : nullptr, d.length, workspace, workspace_bytes,
                      out + static_cast<std::int64_t>(d.offset) * (q_heads * kD), stream,
                      d.block_table);
    }
}

void dsa_pack_q_heads(const __nv_bfloat16* qkv, std::int32_t q_heads, std::int32_t T,
                      __nv_bfloat16* q_out, cudaStream_t stream) {
    if (T <= 0 || q_heads <= 0) return;
    dsa_pack_q_heads_kernel<<<static_cast<unsigned int>(T), 256, 0, stream>>>(qkv, q_heads, q_out);
    CUDA_CHECK(cudaGetLastError());
}

void dsa_copy_rx_cv(const void* rx_src, void* dst, std::size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return;
    if ((bytes & 15u) != 0u || (reinterpret_cast<std::uintptr_t>(rx_src) & 15u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(dst) & 15u) != 0u) {
        throw std::invalid_argument("dsa_copy_rx_cv requires 16-byte aligned pointers and size");
    }
    const std::size_t vec_n = bytes >> 4;
    const unsigned int grid =
        static_cast<unsigned int>(std::min<std::size_t>(512u, (vec_n + 255u) >> 8));
    dsa_copy_rx_cv_kernel<<<grid, 256, 0, stream>>>(static_cast<const uint4*>(rx_src),
                                                    static_cast<uint4*>(dst), vec_n);
    CUDA_CHECK(cudaGetLastError());
}

void dsa_attention_prefill_splitq_16h(const DsaKvCache& cache, const __nv_bfloat16* qkv,
                                      const __nv_bfloat16* peer_q, const std::int32_t* positions,
                                      const std::int32_t* selected, const std::int32_t* counts,
                                      std::int32_t T, __nv_bfloat16* local_out,
                                      __nv_bfloat16* peer_out, cudaStream_t stream,
                                      const std::int32_t* block_table, bool peer_q_cv) {
    if (T <= 0) return;
    const bool fp8 = (cache.format == DsaKvFormat::Fp8);
    auto launch    = [&](auto kernel) {
        kernel<<<static_cast<unsigned int>(T), tc::kWarps * 32, 0, stream>>>(
            cache, qkv, peer_q, positions, selected, counts, block_table, local_out, peer_out);
    };
    if (fp8) {
        if (peer_q_cv) launch(dsa_attention_prefill_splitq_16h_kernel<true, true>);
        else launch(dsa_attention_prefill_splitq_16h_kernel<true, false>);
    } else {
        if (peer_q_cv) launch(dsa_attention_prefill_splitq_16h_kernel<false, true>);
        else launch(dsa_attention_prefill_splitq_16h_kernel<false, false>);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dsa_attention_tree(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_heads,
                        const std::int32_t* positions, const std::int32_t* selected,
                        const std::int32_t* counts, std::int32_t T, const SpecTreeDesc* tree,
                        void* workspace, std::size_t workspace_bytes, __nv_bfloat16* out,
                        cudaStream_t stream, const std::int32_t* block_table) {
    launch_dsa_attention_tree_impl(cache, qkv, q_heads, positions, selected, counts, block_table, T,
                                   tree, workspace, workspace_bytes, out, stream);
}

}  // namespace chonkengine::kernels
