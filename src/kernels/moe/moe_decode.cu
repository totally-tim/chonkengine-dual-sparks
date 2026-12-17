// GPU-resident MXFP4 Shortcut Latent MoE decode/verify kernels + routing + latent RMSNorm
// for Mistral 5 Nano (E=512, top_k=10, latent=768, inter=4096/2048).

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

constexpr int kE        = dims::kExperts;       // 512
constexpr int kTopK     = dims::kTopK;          // 10
constexpr int kLatent   = dims::kExpertLatent;  // 768
constexpr float kScale  = dims::kRoutedScale;   // 3.16f
constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

__device__ __forceinline__ uint4 ld_stream_u4(const void* p, std::uint64_t pol) {
    uint4 v;
    if constexpr (l2::hinted<l2::Evict::first>) {
        asm volatile(
            "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    }
    return v;
}

// -----------------------------------------------------------------------------
// 1. Sigmoid + score-space bias Top-10 routing (exact match to moe.py).
//    One warp per token (32 lanes x 16 experts/lane = 512 experts).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128) void moe_route_kernel(
    const float* __restrict__ logits, const float* __restrict__ biases, std::int32_t M,
    std::int32_t* __restrict__ idx_out, float* __restrict__ wts_out) {
    pdl_wait();
    pdl_trigger();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int m    = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + warp;
    if (m >= M) return;

    const float* row = pdl_coherent(logits) + static_cast<std::int64_t>(m) * kE;

    // Pack (key_ordered_u32 << 32) | (511 - expert_id) so higher key wins and lower id breaks ties!
    std::uint64_t keys[16];
    float scores[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e  = i * 32 + lane;
        const float lg = row[e];
        const float sc = 1.0f / (1.0f + expf(-lg));
        scores[i]      = sc;
        const float k  = sc + biases[e];
        const std::uint32_t bits = __float_as_uint(k);
        const std::uint32_t ord  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        keys[i]                  = (static_cast<std::uint64_t>(ord) << 32) |
                                   static_cast<std::uint64_t>(kE - 1 - e);
    }

    int top_ids[kTopK];
    float top_scores[kTopK];
    float score_sum = 0.0f;

#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        std::uint64_t best_local = 0ull;
        int best_i               = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (keys[i] > best_local) {
                best_local = keys[i];
                best_i     = i;
            }
        }
        // Warp-wide max reduction on best_local.
        std::uint64_t best = best_local;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const std::uint64_t o = __shfl_xor_sync(0xffffffffu, best, off);
            if (o > best) best = o;
        }
        const int win_e = kE - 1 - static_cast<int>(best & 0xFFFFFFFFu);
        // Clear winning entry in its owner lane and broadcast its score.
        float win_score = 0.0f;
        if (best_local == best) {
            win_score    = scores[best_i];
            keys[best_i] = 0ull;
        }
        win_score = __shfl_sync(0xffffffffu, win_score, win_e & 31);
        top_ids[k]    = win_e;
        top_scores[k] = win_score;
        score_sum += win_score;
    }

    if (lane < kTopK) {
        const float inv = (score_sum > 0.0f) ? (kScale / score_sum) : 0.0f;
        idx_out[static_cast<std::int64_t>(m) * kTopK + lane] = top_ids[lane];
        wts_out[static_cast<std::int64_t>(m) * kTopK + lane] = top_scores[lane] * inv;
    }
}

// -----------------------------------------------------------------------------
// 2. Decode MXFP4 Up + ClampedRelu2: h_lat BF16 [M][768] -> act BF16 [M][10][inter_dim].
//    Grid: (inter_dim / 8, M * 10). Block: 256 threads (8 warps, 1 row per warp).
//    Each lane handles 1 block of 32 K-elements (lanes 0..23 cover all 768 dims = 24 blocks!).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void moe_up_decode_kernel(
    const __nv_bfloat16* __restrict__ h_lat, const std::int32_t* __restrict__ idx,
    const std::uint8_t* __restrict__ w1, const std::uint8_t* __restrict__ w1_scale,
    std::int32_t inter_dim, __nv_bfloat16* __restrict__ act_out) {
    pdl_wait();
    pdl_trigger();

    const int pair      = static_cast<int>(blockIdx.y);  // m * 10 + slot
    const int m         = pair / kTopK;
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int row       = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= inter_dim) return;

    const int e = pdl_coherent(idx)[pair];
    const std::uint64_t pol = l2::policy<l2::Evict::first>();

    // Cache h_lat[m][0..767] in shared memory (1.5 KiB!) once per CTA.
    __shared__ float s_x[kLatent];
    for (int d = static_cast<int>(threadIdx.x); d < kLatent; d += 256) {
        s_x[d] = __bfloat162float(pdl_coherent(h_lat)[static_cast<std::int64_t>(m) * kLatent + d]);
    }
    __syncthreads();

    float dot = 0.0f;
    // 24 blocks of 32 elements = 768 dims; lanes 0..23 each read 16 bytes (uint4) + 1 scale byte!
    if (lane < 24) {
        const std::int64_t row_idx = static_cast<std::int64_t>(e) * inter_dim + row;
        const std::uint8_t s_e8    = w1_scale[row_idx * 24 + lane];
        const float sc             = mx::ue8m0_to_f32(s_e8);
        const uint4 w_raw          = ld_stream_u4(w1 + row_idx * 384 + lane * 16, pol);
        const std::uint32_t words[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
        const float* xp            = s_x + lane * 32;

        float blk_dot = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            std::uint32_t f16x2[4];
            mx::f16x2_from_e2m1x8(words[g], f16x2);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&f16x2[j]));
                blk_dot         = fmaf(xp[g * 8 + j * 2], wf.x, blk_dot);
                blk_dot         = fmaf(xp[g * 8 + j * 2 + 1], wf.y, blk_dot);
            }
        }
        dot = blk_dot * sc;
    }

    dot = warp_sum(dot);
    if (lane == 0) {
        act_out[static_cast<std::int64_t>(pair) * inter_dim + row] =
            __float2bfloat16_rn(mx::clamped_relu2_f32(dot, dims::kClampedRelu2Max));
    }
}

// -----------------------------------------------------------------------------
// 3. Decode MXFP4 Down + Weighted Combine: act BF16 [M][10][inter_dim] -> y_lat BF16 [M][768].
//    Grid: (768 / 8 = 96, M). Block: 256 threads (8 warps = 8 latent rows/CTA).
//    Each warp sums all 10 experts sequentially for its latent row `d` (deterministic, zero atomics!).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void moe_down_combine_decode_kernel(
    const __nv_bfloat16* __restrict__ act, const std::int32_t* __restrict__ idx,
    const float* __restrict__ wts, const std::uint8_t* __restrict__ w2,
    const std::uint8_t* __restrict__ w2_scale, std::int32_t inter_dim,
    __nv_bfloat16* __restrict__ y_lat_out) {
    pdl_wait();
    pdl_trigger();

    const int m    = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d    = static_cast<int>(blockIdx.x) * 8 + warp;
    if (d >= kLatent) return;

    const std::int32_t k_blocks   = inter_dim >> 5;  // 64 (TP=2) or 128 (TP=1)
    const std::int32_t row_bytes  = inter_dim >> 1;  // 1024 (TP=2) or 2048 (TP=1)
    const std::uint64_t pol       = l2::policy<l2::Evict::first>();
    const __nv_bfloat16* act_m    = pdl_coherent(act) + static_cast<std::int64_t>(m) * kTopK * inter_dim;
    const std::int32_t* idx_m     = pdl_coherent(idx) + static_cast<std::int64_t>(m) * kTopK;
    const float* wts_m            = pdl_coherent(wts) + static_cast<std::int64_t>(m) * kTopK;

    float total_acc = 0.0f;

    for (int slot = 0; slot < kTopK; ++slot) {
        const int e                = idx_m[slot];
        const float wt             = wts_m[slot];
        const __nv_bfloat16* a_row = act_m + static_cast<std::int64_t>(slot) * inter_dim;
        const std::int64_t w_row   = static_cast<std::int64_t>(e) * kLatent + d;

        float slot_acc = 0.0f;
        for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
            const std::uint8_t s_e8 = w2_scale[w_row * k_blocks + kb];
            const float sc          = mx::ue8m0_to_f32(s_e8);
            const uint4 w_raw       = ld_stream_u4(w2 + w_row * row_bytes + kb * 16, pol);
            const std::uint32_t words[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
            const __nv_bfloat16* ap = a_row + kb * 32;

            float blk_dot = 0.0f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 a_raw        = *reinterpret_cast<const uint4*>(ap + g * 8);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a_raw);
                std::uint32_t f16x2[4];
                mx::f16x2_from_e2m1x8(words[g], f16x2);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 af = __bfloat1622float2(a2[j]);
                    const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&f16x2[j]));
                    blk_dot         = fmaf(af.x, wf.x, blk_dot);
                    blk_dot         = fmaf(af.y, wf.y, blk_dot);
                }
            }
            slot_acc = fmaf(blk_dot, sc, slot_acc);
        }
        total_acc = fmaf(slot_acc, wt, total_acc);
    }

    total_acc = warp_sum(total_acc);
    if (lane == 0) {
        y_lat_out[static_cast<std::int64_t>(m) * kLatent + d] = __float2bfloat16_rn(total_acc);
    }
}

// -----------------------------------------------------------------------------
// 4. Latent RMSNorm(768, eps=1e-5) after TP=2 AllReduce.
//    96 threads/token (3 warps x 8 BF16/thread = 768).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(96) void moe_latent_rms_norm_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid & 31;
    const int warp       = tid >> 5;
    const int col        = tid * 8;

    const uint4 raw             = *reinterpret_cast<const uint4*>(pdl_coherent(x) + t * kLatent + col);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        v[2 * i]       = f.x;
        v[2 * i + 1]   = f.y;
        sq += f.x * f.x + f.y * f.y;
    }

    __shared__ float smem[3];
    sq = warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    const float total_sq = smem[0] + smem[1] + smem[2];
    const float inv_rms  = rsqrtf(total_sq * (1.0f / static_cast<float>(kLatent)) + dims::kRmsEps);

    const float4 w0 = *reinterpret_cast<const float4*>(norm_w + col);
    const float4 w1 = *reinterpret_cast<const float4*>(norm_w + col + 4);
    const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv_rms * w[i]);
    *reinterpret_cast<uint4*>(out + t * kLatent + col) = *reinterpret_cast<const uint4*>(ob);
}

}  // namespace

std::size_t moe_decode_workspace_bytes(std::int32_t max_m, std::int32_t tp_size) {
    const std::int32_t inter = dims::kExpertInter / tp_size;
    return align256(static_cast<std::size_t>(max_m) * kTopK * sizeof(std::int32_t)) +
           align256(static_cast<std::size_t>(max_m) * kTopK * sizeof(float)) +
           align256(static_cast<std::size_t>(max_m) * kTopK * inter * sizeof(__nv_bfloat16));
}

MoeDecodeWorkspace make_moe_decode_workspace(void* base, std::int32_t max_m, std::int32_t tp_size) {
    const std::int32_t inter = dims::kExpertInter / tp_size;
    auto* p                  = static_cast<std::uint8_t*>(base);
    MoeDecodeWorkspace ws;
    ws.idx = reinterpret_cast<std::int32_t*>(p);
    p += align256(static_cast<std::size_t>(max_m) * kTopK * sizeof(std::int32_t));
    ws.wts = reinterpret_cast<float*>(p);
    p += align256(static_cast<std::size_t>(max_m) * kTopK * sizeof(float));
    ws.act = reinterpret_cast<__nv_bfloat16*>(p);
    (void)inter;
    return ws;
}

void moe_route(const float* router_logits, const float* router_biases, std::int32_t M,
               std::int32_t* idx, float* wts, cudaStream_t stream) {
    if (M <= 0) return;
    // 4 warps/CTA = 4 tokens/CTA.
    const int blocks = div_up(M, 4);
    CUDA_CHECK(pdl_launch(moe_route_kernel, dim3(blocks), dim3(128), 0, stream,
                          router_logits, router_biases, M, idx, wts));
}

void moe_up_decode(const __nv_bfloat16* h_lat, std::int32_t M, const std::int32_t* idx,
                   const Mxfp4Experts& experts, __nv_bfloat16* act, cudaStream_t stream) {
    if (M <= 0) return;
    const dim3 grid(div_up(experts.inter_dim, 8), static_cast<unsigned int>(M * kTopK));
    CUDA_CHECK(pdl_launch(moe_up_decode_kernel, grid, dim3(256), 0, stream,
                          h_lat, idx, experts.w1, experts.w1_scale, experts.inter_dim, act));
}

void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Mxfp4Experts& experts, __nv_bfloat16* y_lat,
                             cudaStream_t stream) {
    if (M <= 0) return;
    const dim3 grid(kLatent / 8, static_cast<unsigned int>(M));
    CUDA_CHECK(pdl_launch(moe_down_combine_decode_kernel, grid, dim3(256), 0, stream,
                          act, idx, wts, experts.w2, experts.w2_scale, experts.inter_dim, y_lat));
}

void moe_latent_rms_norm(const __nv_bfloat16* x, const float* norm_w, std::int32_t T,
                         __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(moe_latent_rms_norm_kernel, dim3(static_cast<unsigned int>(T)), dim3(96),
                          0, stream, x, norm_w, out));
}

}  // namespace chonkengine::kernels
