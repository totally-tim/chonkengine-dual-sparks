// NoPE DSA Sparse MQA Attention superkernel for Mistral 5 Nano:
//   H = 16 (TP=1) or 8 (TP=2) Q heads, KV = 1 MQA head, D = 256, scale = 1/16, NoPE.
//   Supports native fp8_ds_mla KV cache (528 B/tok) AND BF16 KV cache (1024 B/tok).
//   1 CTA = 8 warps = 8 Q heads sharing double-buffered groups of four MQA KV rows,
//   with Split-K + exact FP32 online-softmax LSE merge for high SM occupancy at small T!

#include "kernels/dsa/dsa.h"

#include "core/device.h"
#include "kernels/common/math.h"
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
    // Each CTA handles 8 Q heads (1 group on TP=2, 2 groups on TP=1).
    const int head_groups = q_heads / 8;
    const int base_ctas   = T * head_groups;
    if (base_ctas <= 2) return 16;
    if (base_ctas <= 8) return 8;
    if (base_ctas <= 24) return 4;
    if (base_ctas <= 64) return 2;
    return 1;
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
__device__ __forceinline__ PendingKv fetch_kv(const DsaKvCache& cache, const int* sel,
                                              const int* bt, int n_keys, int first,
                                              int end, int tid) {
    const int ki = first + tid / kVectors;
    if (ki >= end) return {};
    const int pos = sel ? sel[ki] : ki;
    if (pos < 0 || pos >= n_keys) return {};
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
// -----------------------------------------------------------------------------
template <bool Batched, bool DirectOut>
__global__ __launch_bounds__(256) void dsa_attention_kernel(
    DsaKvCache cache, const __nv_bfloat16* __restrict__ qkv, std::int32_t q_heads,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ block_tables,
    std::int32_t max_pages_per_seq, std::int32_t T_per_seq, std::int32_t splits,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out) {
    pdl_wait();
    pdl_trigger();

    const int split_id  = static_cast<int>(blockIdx.x);
    const int t         = static_cast<int>(blockIdx.y);
    const int head_grp  = static_cast<int>(blockIdx.z);
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int h         = head_grp * 8 + warp;

    const std::int32_t p      = pdl_coherent(positions)[t];
    const std::int32_t n_keys = (p >= 0) ? (p + 1) : 0;
    const bool is_sparse      = (n_keys > kTopK);
    const std::int32_t total_k = is_sparse ? pdl_coherent(counts)[t] : n_keys;

    const std::int32_t per_split = (total_k + splits - 1) / splits;
    const std::int32_t k_begin   = split_id * per_split;
    const std::int32_t k_end     = min(total_k, k_begin + per_split);

    // Load Q[h][lane*8 .. lane*8+7] into registers.
    const std::int32_t qkv_ld  = q_heads * kD + 2 * kD;
    const __nv_bfloat16* q_ptr =
        pdl_coherent(qkv) + static_cast<std::int64_t>(t) * qkv_ld + h * kD + lane * 8;
    const uint4 q_raw             = *reinterpret_cast<const uint4*>(q_ptr);
    const __nv_bfloat162* q_pairs = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
    float q_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f   = __bfloat1622float2(q_pairs[i]);
        q_reg[2 * i]     = f.x;
        q_reg[2 * i + 1] = f.y;
    }

    float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_max    = -CUDART_INF_F;
    float l_sum    = 0.0f;

    const int seq_id = Batched ? (t / T_per_seq) : 0;
    const auto* bt = block_tables ? pdl_coherent(block_tables) +
                                       static_cast<std::int64_t>(seq_id) * max_pages_per_seq
                                  : nullptr;
    const auto* sel = is_sparse ? pdl_coherent(selected) + static_cast<std::int64_t>(t) * kTopK
                                : nullptr;
    cache.k = pdl_coherent(cache.k);
    cache.v = pdl_coherent(cache.v);
    cache.k_scale = pdl_coherent(cache.k_scale);
    cache.v_scale = pdl_coherent(cache.v_scale);

    __shared__ AttentionTile tiles[2];
    int bank = 0;
    const bool bf16 = cache.format == DsaKvFormat::BF16;
    if (k_begin < k_end) {
        stage_kv(tiles[0], fetch_kv(cache, sel, bt, n_keys, k_begin, k_end, tid), bf16, tid);
    }
    for (int first = k_begin; first < k_end; first += kKeysPerTile) {
        // All warps have finished reading the opposite bank before it can be
        // reused. This same barrier publishes the current bank to every head.
        __syncthreads();
        const int next = first + kKeysPerTile;
        const auto pending = fetch_kv(cache, sel, bt, n_keys, next, k_end, tid);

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

    const dim3 grid(static_cast<unsigned int>(splits), static_cast<unsigned int>(T),
                    static_cast<unsigned int>(q_heads / 8));
    if (splits == 1) {
        if (batched) {
            CUDA_CHECK(pdl_launch(dsa_attention_kernel<true, true>, grid, dim3(256), 0, stream,
                                  cache, qkv, q_heads, positions, selected, counts, block_tables,
                                  max_pages_per_seq, T_per_seq, 1, nullptr, nullptr, nullptr, out));
        } else {
            CUDA_CHECK(pdl_launch(dsa_attention_kernel<false, true>, grid, dim3(256), 0, stream,
                                  cache, qkv, q_heads, positions, selected, counts, block_tables,
                                  0, 0, 1, nullptr, nullptr, nullptr, out));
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
        CUDA_CHECK(pdl_launch(dsa_attention_kernel<true, false>, grid, dim3(256), 0, stream,
                              cache, qkv, q_heads, positions, selected, counts, block_tables,
                              max_pages_per_seq, T_per_seq, splits, part_o, part_m, part_l, out));
    } else {
        CUDA_CHECK(pdl_launch(dsa_attention_kernel<false, false>, grid, dim3(256), 0, stream,
                              cache, qkv, q_heads, positions, selected, counts, block_tables,
                              0, 0, splits, part_o, part_m, part_l, out));
    }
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
                      selected + static_cast<std::int64_t>(d.offset) * kTopK,
                      counts + d.offset, d.length, workspace, workspace_bytes,
                      out + static_cast<std::int64_t>(d.offset) * (q_heads * kD), stream,
                      d.block_table);
    }
}

}  // namespace chonkengine::kernels
