// NoPE DSA Sparse MQA Attention superkernel for Mistral 5 Nano:
//   H = 16 (TP=1) or 8 (TP=2) Q heads, KV = 1 MQA head, D = 256, scale = 1/16, NoPE.
//   Supports native fp8_ds_mla KV cache (528 B/tok) AND BF16 KV cache (1024 B/tok).
//   Split-K with FP32 LSE merge for small batches, BF16 Tensor Core attention for prefill.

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

constexpr int kD        = dims::kDsaHeadDim;  // 256
constexpr int kTopK     = dims::kIndexerTopK; // 2048
constexpr int kMaxSplit = 16;
constexpr float kScale  = 0.0625f;            // 1 / sqrt(256)
constexpr float kLog2E  = 1.4426950408889634f;
constexpr float kScaleLog2 = kScale * kLog2E;

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

int choose_splits(std::int32_t T, std::int32_t q_heads) noexcept {
    // The split-K kernel handles 8 Q heads per CTA.
    const int head_groups = q_heads / 8;
    const int base_ctas   = T * head_groups;
    if (base_ctas <= 2) return 16;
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
    return min(kTopK, max(0, length > kTopK ? counts[t] : length));
}

constexpr int kKeysPerTile = 4;
constexpr int kVectors = kD / 4;
static_assert(kVectors * kKeysPerTile == 256);

struct AttentionTile {
    float4 k[kKeysPerTile][kVectors];
    float4 v[kKeysPerTile][kVectors];
    int valid[kKeysPerTile];
};

// A loader warp writes consecutive float4s, while a head reads every other
// float4. Swap adjacent vectors in odd 128-byte segments to spread both accesses
// across all banks in each eight-lane transaction.
__device__ __forceinline__ int smem_col(int col) { return col ^ ((col >> 3) & 1); }

// Keep the next tile's raw loads in flight while consuming the current tile.
struct PendingKv {
    uint2 k, v;
    float ks, vs;
    bool valid;
};

__device__ __forceinline__ float4 decode_kv(uint2 raw, float scale, bool bf16) {
    if (bf16) {
        const auto a = __bfloat1622float2(load_vec<__nv_bfloat162>(&raw.x));
        const auto b = __bfloat1622float2(load_vec<__nv_bfloat162>(&raw.y));
        return make_float4(a.x, a.y, b.x, b.y);
    }
    const auto v = decode_e4m3x4(raw.x);
    return make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
}

// Two warps per key, one per 128-element FP8 scale group.
template <bool TreeMask = false>
__device__ __forceinline__ PendingKv fetch_kv(const DsaKvCache& cache, const int* sel,
                                              const int* bt, int n_keys, int first,
                                              int end, int tid, int tree_pos0 = 0,
                                              int tree_nodes = 0, std::uint32_t tree_mask = 0u) {
    const int ki = first + tid / kVectors;
    if (ki >= end) return {};
    const int pos = sel ? sel[ki] : ki;
    if (pos < 0 || pos >= n_keys) return {};
    if constexpr (TreeMask) {
        if (pos >= tree_pos0) {
            const int j = pos - tree_pos0;
            if (j >= tree_nodes || ((tree_mask & (1u << j)) == 0u)) return {};
        }
    }
    const int lp = pos / kDsaPageTokens;
    const int pp = bt ? bt[lp] : lp;
    if (pp < 0 || pp >= cache.num_pages) return {};

    const int col = tid % kVectors;
    const auto slot = static_cast<std::int64_t>(pp) * kDsaPageTokens + pos % kDsaPageTokens;
    const auto offset = slot * kD + col * 4;
    PendingKv raw{};
    raw.valid = true;
    if (cache.format == DsaKvFormat::BF16) {
        raw.k = load_vec<uint2>(static_cast<const __nv_bfloat16*>(cache.k) + offset);
        raw.v = load_vec<uint2>(static_cast<const __nv_bfloat16*>(cache.v) + offset);
    } else {
        const auto group = slot * 2 + col / 32;
        raw.ks  = cache.k_scale[group];
        raw.vs  = cache.v_scale[group];
        raw.k.x = load_vec<unsigned>(static_cast<const std::uint8_t*>(cache.k) + offset);
        raw.v.x = load_vec<unsigned>(static_cast<const std::uint8_t*>(cache.v) + offset);
    }
    return raw;
}

__device__ __forceinline__ void stage_kv(AttentionTile& tile, PendingKv raw, bool bf16, int tid) {
    const int row = tid / kVectors;
    const int col = tid % kVectors;
    if (col == 0) tile.valid[row] = raw.valid;
    if (!raw.valid) return;
    tile.k[row][smem_col(col)] = decode_kv(raw.k, raw.ks, bf16);
    tile.v[row][smem_col(col)] = decode_kv(raw.v, raw.vs, bf16);
}

// -----------------------------------------------------------------------------
// Split-K Sparse MQA Attention kernel:
//   Grid: (splits, T, q_heads / 8). Block: 256 threads (8 warps = 8 Q heads).
//   Each lane holds 8 elements of Q[256] and 8 elements of accumulator O[256].
//   When splits == 1, writes final BF16 directly to `out`; when splits > 1, writes FP32
//   partial O and (m, l) to workspace for the merge kernel.
//   TreeMask == true applies ancestor-only visibility for keys at [tree->pos0 .. tree->pos0 + M - 1]
//   with zero overhead on non-tree paths.
// -----------------------------------------------------------------------------
template <bool Batched, bool DirectOut, bool TreeMask = false>
__global__ __launch_bounds__(256) void dsa_attention_kernel(
    DsaKvCache cache, const __nv_bfloat16* __restrict__ qkv, std::int32_t q_heads,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ block_tables,
    std::int32_t max_pages_per_seq, std::int32_t T_per_seq, std::int32_t splits,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out, const SpecTreeDesc* __restrict__ tree) {
    pdl_wait();
    pdl_trigger();

    const int split_id  = static_cast<int>(blockIdx.x);
    const int t         = static_cast<int>(blockIdx.y);
    const int head_grp  = static_cast<int>(blockIdx.z);
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int h         = head_grp * 8 + warp;

    int tree_pos0           = 0;
    int tree_nodes          = 0;
    std::uint32_t tree_mask = 0u;
    int pos_t               = 0;
    bool active_row         = true;
    if constexpr (TreeMask) {
        const SpecTreeDesc* t_ptr = pdl_coherent(tree);
        tree_pos0                 = t_ptr->pos0;
        tree_nodes                = min(max(t_ptr->num_nodes, 0), kSpecTreeMaxNodes);
        if (t >= tree_nodes) {
            active_row = false;
        } else {
            tree_mask = spec_tree_ancestor_mask(*t_ptr, t);
            pos_t     = positions ? pdl_coherent(positions)[t] : (tree_pos0 + t);
        }
    } else {
        pos_t = pdl_coherent(positions)[t];
    }

    const int n_keys     = active_row
                               ? attention_length(pos_t, cache.capacity_tokens,
                                                  Batched ? max_pages_per_seq : 0)
                               : 0;
    const bool is_sparse = active_row && (n_keys > kTopK);
    const int total_k    = active_row ? key_count(n_keys, pdl_coherent(counts), t) : 0;

    const std::int32_t per_split = (total_k + splits - 1) / splits;
    const std::int32_t k_begin   = split_id * per_split;
    const std::int32_t k_end     = min(total_k, k_begin + per_split);

    // Load Q[h][lane*8 .. lane*8+7] into registers.
    float q_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (active_row) {
        const std::int32_t qkv_ld  = q_heads * kD + 2 * kD;
        const __nv_bfloat16* q_ptr =
            pdl_coherent(qkv) + static_cast<std::int64_t>(t) * qkv_ld + h * kD + lane * 8;
        const uint4 q_raw             = *reinterpret_cast<const uint4*>(q_ptr);
        const __nv_bfloat162* q_pairs = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f   = __bfloat1622float2(q_pairs[i]);
            q_reg[2 * i]     = f.x;
            q_reg[2 * i + 1] = f.y;
        }
    }

    float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_max    = -CUDART_INF_F;
    float l_sum    = 0.0f;

    const int seq_id = Batched ? (t / T_per_seq) : 0;
    const auto* bt = block_tables ? pdl_coherent(block_tables) +
                                       static_cast<std::int64_t>(seq_id) * max_pages_per_seq
                                  : nullptr;
    const auto* sel = is_sparse && total_k ? pdl_coherent(selected) + static_cast<std::int64_t>(t) * kTopK
                                           : nullptr;
    cache.k = pdl_coherent(cache.k);
    cache.v = pdl_coherent(cache.v);
    cache.k_scale = pdl_coherent(cache.k_scale);
    cache.v_scale = pdl_coherent(cache.v_scale);

    __shared__ AttentionTile tiles[2];
    int bank = 0;
    const bool bf16 = cache.format == DsaKvFormat::BF16;
    if (k_begin < k_end) {
        stage_kv(tiles[0],
                 fetch_kv<TreeMask>(cache, sel, bt, n_keys, k_begin, k_end, tid, tree_pos0,
                                    tree_nodes, tree_mask),
                 bf16, tid);
    }
    for (int first = k_begin; first < k_end; first += kKeysPerTile) {
        // All warps have finished reading the opposite bank before it can be
        // reused. This same barrier publishes the current bank to every head.
        __syncthreads();
        const int next = first + kKeysPerTile;
        const auto pending = fetch_kv<TreeMask>(cache, sel, bt, n_keys, next, k_end, tid,
                                                tree_pos0, tree_nodes, tree_mask);

        const AttentionTile& tile = tiles[bank];
#pragma unroll
        for (int j = 0; j < kKeysPerTile; ++j) {
            if (!tile.valid[j]) continue;
            float qk = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float4 k = tile.k[j][smem_col(lane * 2 + i)];
                qk = fmaf(q_reg[4 * i],     k.x, qk);
                qk = fmaf(q_reg[4 * i + 1], k.y, qk);
                qk = fmaf(q_reg[4 * i + 2], k.z, qk);
                qk = fmaf(q_reg[4 * i + 3], k.w, qk);
            }
            qk = warp_sum(qk) * kScaleLog2;
            const float new_m = fmaxf(m_max, qk);
            const float alpha = (m_max == -CUDART_INF_F) ? 0.0f : exp2f(m_max - new_m);
            const float p_wt  = exp2f(qk - new_m);
            l_sum             = l_sum * alpha + p_wt;
            m_max             = new_m;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float4 v = tile.v[j][smem_col(lane * 2 + i)];
                o_acc[4 * i]     = fmaf(p_wt, v.x, o_acc[4 * i] * alpha);
                o_acc[4 * i + 1] = fmaf(p_wt, v.y, o_acc[4 * i + 1] * alpha);
                o_acc[4 * i + 2] = fmaf(p_wt, v.z, o_acc[4 * i + 2] * alpha);
                o_acc[4 * i + 3] = fmaf(p_wt, v.w, o_acc[4 * i + 3] * alpha);
            }
        }
        bank ^= 1;
        if (next < k_end) stage_kv(tiles[bank], pending, bf16, tid);
    }

    if constexpr (DirectOut) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat16 ob[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(o_acc[i] * inv_l);
        *reinterpret_cast<uint4*>(out + (static_cast<std::int64_t>(t) * q_heads + h) * kD + lane * 8) =
            pack_dsa_vector<uint4>(ob);
    } else {
        const std::int64_t th     = static_cast<std::int64_t>(t) * q_heads + h;
        const std::int64_t sp_idx = th * splits + split_id;
        float* dst_o              = partial_o + sp_idx * kD + lane * 8;
        *reinterpret_cast<float4*>(dst_o)     = make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
        *reinterpret_cast<float4*>(dst_o + 4) = make_float4(o_acc[4], o_acc[5], o_acc[6], o_acc[7]);
        if (lane == 0) {
            partial_m[sp_idx] = m_max;
            partial_l[sp_idx] = l_sum;
        }
    }
}

__global__ __launch_bounds__(256) void dsa_attention_merge_kernel(
    const float* __restrict__ partial_o, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, std::int32_t T, std::int32_t q_heads,
    std::int32_t splits, __nv_bfloat16* __restrict__ out) {
    const int th = static_cast<int>(blockIdx.x);  // t * q_heads + h
    if (th >= T * q_heads) return;
    const int d  = static_cast<int>(threadIdx.x);  // 0..255

    const float* m_row = partial_m + static_cast<std::int64_t>(th) * splits;
    const float* l_row = partial_l + static_cast<std::int64_t>(th) * splits;

    float g_max = -CUDART_INF_F;
    for (int s = 0; s < splits; ++s) g_max = fmaxf(g_max, m_row[s]);

    float o_sum = 0.0f;
    float l_sum = 0.0f;
    if (g_max > -CUDART_INF_F) {
        for (int s = 0; s < splits; ++s) {
            if (l_row[s] > 0.0f) {
                const float w = exp2f(m_row[s] - g_max);
                const float o = partial_o[(static_cast<std::int64_t>(th) * splits + s) * kD + d];
                o_sum         = fmaf(w, o, o_sum);
                l_sum         = fmaf(w, l_row[s], l_sum);
            }
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[static_cast<std::int64_t>(th) * kD + d] = __float2bfloat16_rn(o_sum * inv_l);
}

// Four warps own disjoint 64-wide stripes of Q, K, V and O. Only the FP32
// dot products cross warps. A tile covers 16 keys and one or two groups of
// eight heads (one TP=1 query, two dense TP=2 queries, or a single TP=2 row).
namespace prefill {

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

struct Page {
    int offset, pp;

    __device__ __forceinline__ int slot(int pages) const {
        if (static_cast<unsigned>(pp) >= static_cast<unsigned>(pages)) return -1;
        return pp * kDsaPageTokens + offset;
    }
};

struct KeyList {
    const int* ids;
    const int* table;
    int length, count;

    // Each of the first 16 lanes resolves one key for the whole warp.
    __device__ __forceinline__ int position(int first, int lane) const {
        const int i = first + lane;
        if (lane >= kKeys || i >= count) return -1;
        return ids ? ids[i] : i;
    }

    __device__ __forceinline__ Page lookup(int pos) const {
        if (pos < 0 || pos >= length) return {0, -1};
        const int lp = pos / kDsaPageTokens;
        return {pos % kDsaPageTokens, table ? table[lp] : lp};
    }
};

__device__ __forceinline__ uint2 expand_fp8(unsigned bits) {
    const float4 x = decode_e4m3x4(bits);
    const __nv_bfloat162 pairs[] = {__floats2bfloat162_rn(x.x, x.y),
                                    __floats2bfloat162_rn(x.z, x.w)};
    return pack_dsa_vector<uint2>(pairs);
}

__device__ __forceinline__ uint4 expand_fp8(uint2 bits) {
    const uint2 a = expand_fp8(bits.x);
    const uint2 b = expand_fp8(bits.y);
    return make_uint4(a.x, a.y, b.x, b.y);
}

// Unscaled E4M3 is exactly representable in BF16. Each warp needs both
// K scales for the dot product, but just its own 128-wide half's V scale.
struct Scale {
    float2 k;
    float v;
};

template <bool Fp8>
struct Pending {
    using Vec = std::conditional_t<Fp8, uint2, uint4>;
    Vec k[4], v[4];
    Scale scale;
    unsigned valid;

    __device__ __forceinline__ void fetch(const DsaKvCache& cache, int slot, int warp, int lane) {
        valid = __ballot_sync(kFullWarpMask, slot >= 0);
        if constexpr (Fp8) {
            scale = {};
            if (slot >= 0) {
                const auto group = static_cast<std::int64_t>(slot) * 2;
                scale.k = load_vec<float2>(cache.k_scale + group);
                scale.v = cache.v_scale[group + warp / 2];
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int s = __shfl_sync(kFullWarpMask, slot, 4 * i + lane / 8);
            k[i] = v[i] = {};
            if (s < 0) continue;
            const auto idx = static_cast<std::int64_t>(s) * (kD / 8) + warp * 8 + (lane & 7);
            k[i] = static_cast<const Vec*>(cache.k)[idx];
            v[i] = static_cast<const Vec*>(cache.v)[idx];
        }
    }

    __device__ __forceinline__ void stage(Stripe& keys, Stripe& values, int lane) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int key = i * 4 + lane / 8;
            const int col = lane & 7;
            if constexpr (Fp8) {
                keys.at(key, col)   = expand_fp8(k[i]);
                values.at(key, col) = expand_fp8(v[i]);
            } else {
                keys.at(key, col)   = k[i];
                values.at(key, col) = v[i];
            }
        }
    }
};

struct Query {
    unsigned b[4][2];

    __device__ __forceinline__ void load(const __nv_bfloat16* q, int warp, int lane) {
        const int head = lane / 4;
        const int col  = warp * kCols + 2 * (lane & 3);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto* p = q + head * kD + col + i * 16;
            b[i][0] = load_vec<unsigned>(p);
            b[i][1] = load_vec<unsigned>(p + 8);
        }
    }
};

// K[16,64] @ Q[8,64]^T uses all 16 MMA rows even for a single TP=2 query.
// Each lane stores two heads for keys r and r+8.
template <int Groups>
__device__ __forceinline__ void score(Stripe& keys, Tile& tile, const Query (&q)[Groups],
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
    // laid out as an MMA A fragment, with the low part in rows 8..15.
    __device__ __forceinline__ uint4 update(Scores& scores, unsigned mask, int lane, float& alpha,
                                            const Scale (&scale)[4]) {
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int key = score_key(lane, i);
            const int h   = lane / 4;
            const float lo = scores.row(0, key)[h] + scores.row(1, key)[h];
            const float hi = scores.row(2, key)[h] + scores.row(3, key)[h];
            float dot = lo + hi;
            if constexpr (Fp8) dot = lo * scale[i].k.x + hi * scale[i].k.y;
            x[i] = (mask & (1u << key)) ? dot * kScaleLog2 : -CUDART_INF_F;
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

        // Fold the V scale into each weight only after summing the denominator.
        if constexpr (Fp8) {
#pragma unroll
            for (int i = 0; i < 4; ++i) x[i] *= scale[i].v;
        }

        // A single BF16 probability loses too much precision when V cancels.
        // Keep its rounding residual as a second BF16 operand of the same MMA.
        __nv_bfloat162 a[4];
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            a[i] = __floats2bfloat162_rn(x[i], x[i + 1]);
            const float2 rounded = __bfloat1622float2(a[i]);
            a[i + 1] = __floats2bfloat162_rn(x[i] - rounded.x, x[i + 1] - rounded.y);
        }
        return pack_dsa_vector<uint4>(a);
    }
};

struct Output {
    float x[8][2]{};

    __device__ __forceinline__ void accumulate(int j, uint4 a, unsigned b0, unsigned b1, float alpha) {
        float hi0 = 0, hi1 = 0, lo0 = 0, lo1 = 0;
        mma_bf16(hi0, hi1, lo0, lo1, a.x, a.y, a.z, a.w, b0, b1);
        x[j][0] = fmaf(x[j][0], alpha, hi0 + lo0);
        x[j][1] = fmaf(x[j][1], alpha, hi1 + lo1);
    }

    __device__ __forceinline__ void store(__nv_bfloat16* out, float sum, int warp, int lane) const {
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        const int col = warp * kCols + 2 * (lane & 3);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            store_vec(out + (lane / 4) * kD + col + 8 * i,
                      __floats2bfloat162_rn(x[i][0] * inv, x[i][1] * inv));
        }
    }
};

template <int Groups, bool Fp8>
__device__ __forceinline__ void attend(Shared& smem, const DsaKvCache& cache,
                                       const __nv_bfloat16* qkv, int group_stride,
                                       const KeyList& keys, int n0, int n1, __nv_bfloat16* out) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    Query q[Groups];
    Softmax<Fp8> softmax[Groups];
    Output o[Groups];
    Pending<Fp8> pending{};
    const int first_pos = keys.position(0, lane);
    const int next_pos = keys.position(kKeys, lane);
    int pos = keys.position(2 * kKeys, lane);
    const Page first_page = keys.lookup(first_pos);
    Page page = keys.lookup(next_pos);
    pending.fetch(cache, first_page.slot(cache.num_pages), warp, lane);
#pragma unroll
    for (int g = 0; g < Groups; ++g) q[g].load(qkv + g * group_stride, warp, lane);
    Stripe& k = smem.k[warp];
    pending.stage(k, smem.tiles[0].v[warp], lane);
    int bank = 0;

    for (int first = 0; first < keys.count; first += kKeys) {
        Tile& tile = smem.tiles[bank];
        const unsigned valid = pending.valid;
        const Scale current = pending.scale;
        const bool more = first + kKeys < keys.count;
        if (more) {
            // Overlap the three dependent reads across successive tiles.
            pending.fetch(cache, page.slot(cache.num_pages), warp, lane);
            page = keys.lookup(pos);
            pos = keys.position(first + 3 * kKeys, lane);
        }
        __syncwarp();
        score(k, tile, q, warp, lane);
        // Publish all four score stripes and retire every K read before
        // staging the next tile. V and cross-warp scores still alternate.
        __syncthreads();

        Scale scale[4]{};
        if constexpr (Fp8) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key = score_key(lane, i);
                scale[i].k.x = __shfl_sync(kFullWarpMask, current.k.x, key);
                scale[i].k.y = __shfl_sync(kFullWarpMask, current.k.y, key);
                scale[i].v   = __shfl_sync(kFullWarpMask, current.v, key);
            }
        }
        uint4 prob[Groups];
        float alpha[Groups];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int remaining = min(kKeys, max(0, (g == 0 ? n0 : n1) - first));
            const unsigned mask = valid & ((1u << remaining) - 1u);
            prob[g] = softmax[g].update(tile.scores[g], mask, lane, alpha[g], scale);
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
                o[g].accumulate(j, prob[g], b0, b1, alpha[g]);
                o[g].accumulate(j + 1, prob[g], b2, b3, alpha[g]);
            }
        }
    }
#pragma unroll
    for (int g = 0; g < Groups; ++g) o[g].store(out + g * 8 * kD, softmax[g].sum, warp, lane);
}

}  // namespace prefill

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
    positions = pdl_coherent(positions);
    const int n = attention_length(positions[t], cache.capacity_tokens, max_pages_per_seq);

    // Decide ownership on device so graph replay can change positions. Never
    // pair across sequences or share a sparse row's selection with its neighbor.
    int neighbor = 0;
    if (q_heads == 8 && n > 0 && n <= kTopK && (row ^ 1) < T_per_seq) {
        const int other = t + ((row & 1) ? -1 : 1);
        const int m = attention_length(positions[other], cache.capacity_tokens, max_pages_per_seq);
        if (m > 0 && m <= kTopK) {
            if (row & 1) return;
            neighbor = m;
        }
    }

    auto* dst = out + static_cast<std::int64_t>(t) * q_heads * kD;
    const int count = key_count(n, pdl_coherent(counts), t);
    if (!count) {
        for (int i = threadIdx.x; i < q_heads * kD / 8; i += blockDim.x) {
            store_vec(dst + 8 * i, uint4{});
        }
        return;
    }

    cache.k       = pdl_coherent(cache.k);
    cache.v       = pdl_coherent(cache.v);
    cache.k_scale = pdl_coherent(cache.k_scale);
    cache.v_scale = pdl_coherent(cache.v_scale);
    const auto* table = block_tables ? pdl_coherent(block_tables) +
                                           static_cast<std::int64_t>(seq) * max_pages_per_seq
                                     : nullptr;
    const auto* ids = n > kTopK ? pdl_coherent(selected) + static_cast<std::int64_t>(t) * kTopK
                                : nullptr;
    const prefill::KeyList keys{ids, table, max(n, neighbor), max(count, neighbor)};
    const int ld = (q_heads + 2) * kD;
    const auto* q = pdl_coherent(qkv) + static_cast<std::int64_t>(t) * ld;
    __shared__ prefill::Shared smem;
    if (q_heads == 16 || neighbor) {
        prefill::attend<2, Fp8>(smem, cache, q, neighbor ? ld : 8 * kD, keys,
                                count, neighbor ? neighbor : count, dst);
    } else {
        prefill::attend<1, Fp8>(smem, cache, q, 0, keys, count, 0, dst);
    }
}

void launch_dsa_attention_impl(
    const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_heads,
    const std::int32_t* positions, const std::int32_t* selected, const std::int32_t* counts,
    const std::int32_t* block_tables, std::int32_t max_pages_per_seq, std::int32_t T,
    std::int32_t T_per_seq, bool batched, void* workspace, std::size_t workspace_bytes,
    __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    int splits = choose_splits(T, q_heads);
    const std::size_t th_total = static_cast<std::size_t>(T) * q_heads;
    while (splits > 1) {
        const std::size_t need = align256(th_total * splits * kD * sizeof(float)) +
                                 align256(th_total * splits * sizeof(float)) * 2u;
        if (workspace != nullptr && workspace_bytes >= need) break;
        splits >>= 1;
    }

    if (splits == 1 && T >= 16) {
        const auto kernel = cache.format == DsaKvFormat::Fp8 ? dsa_attention_prefill_kernel<true>
                                                             : dsa_attention_prefill_kernel<false>;
        CUDA_CHECK(pdl_launch(kernel, dim3(T), dim3(prefill::kWarps * 32), 0, stream,
                              cache, qkv, q_heads, positions, selected, counts, block_tables,
                              max_pages_per_seq, batched ? T_per_seq : T, out));
        return;
    }

    const dim3 grid(static_cast<unsigned int>(splits), static_cast<unsigned int>(T),
                    static_cast<unsigned int>(q_heads / 8));
    const SpecTreeDesc* no_tree = nullptr;
    if (splits == 1) {
        if (batched) {
            CUDA_CHECK(pdl_launch(dsa_attention_kernel<true, true, false>, grid, dim3(256), 0, stream,
                                  cache, qkv, q_heads, positions, selected, counts, block_tables,
                                  max_pages_per_seq, T_per_seq, 1, nullptr, nullptr, nullptr, out,
                                  no_tree));
        } else {
            CUDA_CHECK(pdl_launch(dsa_attention_kernel<false, true, false>, grid, dim3(256), 0, stream,
                                  cache, qkv, q_heads, positions, selected, counts, block_tables,
                                  0, 0, 1, nullptr, nullptr, nullptr, out, no_tree));
        }
        return;
    }

    auto* p       = static_cast<std::uint8_t*>(workspace);
    auto* part_o  = reinterpret_cast<float*>(p);
    p += align256(th_total * splits * kD * sizeof(float));
    auto* part_m  = reinterpret_cast<float*>(p);
    p += align256(th_total * splits * sizeof(float));
    auto* part_l  = reinterpret_cast<float*>(p);

    if (batched) {
        CUDA_CHECK(pdl_launch(dsa_attention_kernel<true, false, false>, grid, dim3(256), 0, stream,
                              cache, qkv, q_heads, positions, selected, counts, block_tables,
                              max_pages_per_seq, T_per_seq, splits, part_o, part_m, part_l, out,
                              no_tree));
    } else {
        CUDA_CHECK(pdl_launch(dsa_attention_kernel<false, false, false>, grid, dim3(256), 0, stream,
                              cache, qkv, q_heads, positions, selected, counts, block_tables,
                              0, 0, splits, part_o, part_m, part_l, out, no_tree));
    }
    dsa_attention_merge_kernel<<<static_cast<unsigned int>(th_total), 256, 0, stream>>>(
        part_o, part_m, part_l, T, q_heads, splits, out);
    CUDA_CHECK(cudaGetLastError());
}

void launch_dsa_attention_tree_impl(
    const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_heads,
    const std::int32_t* positions, const std::int32_t* selected, const std::int32_t* counts,
    const std::int32_t* block_table, std::int32_t T, const SpecTreeDesc* tree, void* workspace,
    std::size_t workspace_bytes, __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0 || tree == nullptr) return;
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
        CUDA_CHECK(pdl_launch(dsa_attention_kernel<false, true, true>, grid, dim3(256), 0, stream,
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

    CUDA_CHECK(pdl_launch(dsa_attention_kernel<false, false, true>, grid, dim3(256), 0, stream,
                          cache, qkv, q_heads, positions, selected, counts, block_table,
                          0, 0, splits, part_o, part_m, part_l, out, tree));
    dsa_attention_merge_kernel<<<static_cast<unsigned int>(th_total), 256, 0, stream>>>(
        part_o, part_m, part_l, T, q_heads, splits, out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::size_t dsa_attention_workspace_bytes(std::int32_t max_tokens, std::int32_t tp) {
    const std::int32_t q_heads = dims::kDsaHeads / tp;
    const std::size_t th_max   = static_cast<std::size_t>(std::min<std::int32_t>(max_tokens, 64)) * q_heads;
    return align256(th_max * kMaxSplit * kD * sizeof(float)) +
           align256(th_max * kMaxSplit * sizeof(float)) * 2u;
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
    const std::int32_t qkv_ld = q_heads * kD + 2 * kD;
    for (int s = 0; s < table.num_seqs; ++s) {
        const DsaPackedSeqDesc& d = table.seqs[s];
        dsa_attention(cache, qkv + static_cast<std::int64_t>(d.offset) * qkv_ld, q_heads,
                      positions + d.offset,
                      selected ? selected + static_cast<std::int64_t>(d.offset) * kTopK : nullptr,
                      counts ? counts + d.offset : nullptr, d.length, workspace, workspace_bytes,
                      out + static_cast<std::int64_t>(d.offset) * (q_heads * kD), stream,
                      d.block_table);
    }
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
