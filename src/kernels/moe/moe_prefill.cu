// Prefill / batched OCP MXFP4 Shortcut Latent MoE using expert-grouped hardware-native
// W4A8 MXFP8 x MXFP4 Tensor Core GEMMs (sm_120a / sm_121a):
//   1. moe_route -> idx[T*10], wts[T*10]
//   2. Group assignments by expert e in 0..511 -> tiles {expert, pair_begin, count} (TM = 32)
//   3. Quantize h_lat BF16 [T][768] -> MXFP8 (x_q, x_s)
//   4. Grouped Up GEMM (MXFP8 [count, 768] x MXFP4 [inter, 768]^T) -> ClampedRelu2 -> MXFP8 (act_q, act_s)
//   5. Grouped Down GEMM (MXFP8 [count, inter] x MXFP4 [768, inter]^T) -> down BF16 [T*10][768]
//   6. Weighted combine -> y_lat BF16 [T][768]

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

constexpr int kE       = dims::kExperts;       // 512
constexpr int kTopK    = dims::kTopK;          // 10
constexpr int kLatent  = dims::kExpertLatent;  // 768
constexpr int kTileM   = 64;                   // tokens per expert tile (4 warps x 16 -> 1 tile/expert at T=2048!)
constexpr int kTileN   = 64;                   // output rows per CTA (2 warps x 4 x 8)
constexpr int kTileK   = 64;                   // 2 x k32 block-scale steps

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

bool moe_w4a8_use_ref() noexcept {
    static const bool use_ref = [] {
        const char* env = std::getenv("CHONKENGINE_MOE_W4A8_REF");
        return env != nullptr && env[0] == '1';
    }();
    return use_ref;
}

// -----------------------------------------------------------------------------
// Grouping kernels: count -> exclusive scan + tile emit -> scatter pairs.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void moe_count_kernel(
    const std::int32_t* __restrict__ idx, std::int32_t num_pairs,
    std::int32_t* __restrict__ counts) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < num_pairs) atomicAdd(&counts[idx[i]], 1);
}

__global__ __launch_bounds__(512) void moe_scan_tiles_kernel(
    const std::int32_t* __restrict__ counts, std::int32_t* __restrict__ offsets,
    std::int32_t* __restrict__ cursors, int4* __restrict__ tiles,
    std::int32_t* __restrict__ tiles_n) {
    // 512 threads = 1 thread per expert.
    const int e = static_cast<int>(threadIdx.x);
    __shared__ std::int32_t s_cnt[kE];
    __shared__ std::int32_t s_off[kE + 1];
    __shared__ std::int32_t s_tcnt[kE];
    __shared__ std::int32_t s_toff[kE + 1];

    const std::int32_t c = counts[e];
    s_cnt[e]             = c;
    s_tcnt[e]            = (c + kTileM - 1) / kTileM;
    __syncthreads();

    if (e == 0) {
        std::int32_t sum_p = 0;
        std::int32_t sum_t = 0;
        for (int i = 0; i < kE; ++i) {
            s_off[i]  = sum_p;
            s_toff[i] = sum_t;
            sum_p += s_cnt[i];
            sum_t += s_tcnt[i];
        }
        s_off[kE]  = sum_p;
        s_toff[kE] = sum_t;
        *tiles_n   = sum_t;
    }
    __syncthreads();

    offsets[e] = s_off[e];
    cursors[e] = s_off[e];
    if (e == 0) offsets[kE] = s_off[kE];

    const std::int32_t nt = s_tcnt[e];
    for (std::int32_t t = 0; t < nt; ++t) {
        const std::int32_t begin = s_off[e] + t * kTileM;
        const std::int32_t cnt   = min(kTileM, c - t * kTileM);
        tiles[s_toff[e] + t]     = make_int4(e, begin, cnt, 0);
    }
}

__global__ __launch_bounds__(256) void moe_scatter_pairs_kernel(
    const std::int32_t* __restrict__ idx, std::int32_t num_pairs,
    std::int32_t* __restrict__ cursors, std::int32_t* __restrict__ pair_token,
    std::int32_t* __restrict__ token_to_pair) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= num_pairs) return;
    const std::int32_t e   = idx[i];
    const std::int32_t pos = atomicAdd(&cursors[e], 1);
    pair_token[pos]        = i / kTopK;
    token_to_pair[i]       = pos;
}

// -----------------------------------------------------------------------------
// Helper: compute one W4A8 MMA step (A=16x32 E4M3, B=8x32 E2M1, block-32 UE8M0).
// Native path uses hardware Blackwell mma.sync.aligned.m16n8k32.kind::mxf8f6f4.block_scale!
// Reference path widens E2M1->FP16 and E4M3->FP16 -> FP16 MMA + exact UE8M0 scaling in FP32.
// -----------------------------------------------------------------------------
template <bool UseNativeW4A8>
__device__ __forceinline__ void w4a8_mma_step(
    float& d0, float& d1, float& d2, float& d3,
    const std::uint8_t (&sA)[kTileM][kTileK + 16], const std::uint8_t (&sSA)[kTileM][2],
    const std::uint8_t (&sB)[kTileN][kTileK / 2 + 16], const std::uint8_t (&sSB)[kTileN][2],
    int row0, int row1, int nb_row, int nb_base, int ks, int thr_in_g) {
    const int k_sub = ks * 32;
    if constexpr (UseNativeW4A8) {
        const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sA[row0][k_sub + thr_in_g * 4]);
        const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sA[row1][k_sub + thr_in_g * 4]);
        const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sA[row0][k_sub + 16 + thr_in_g * 4]);
        const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sA[row1][k_sub + 16 + thr_in_g * 4]);
        const std::uint32_t b0 = mx::unpack_e2m1x4_for_mma(
            *reinterpret_cast<const std::uint16_t*>(&sB[nb_row][ks * 16 + thr_in_g * 2]));
        const std::uint32_t b1 = mx::unpack_e2m1x4_for_mma(
            *reinterpret_cast<const std::uint16_t*>(&sB[nb_row][ks * 16 + 8 + thr_in_g * 2]));
        const std::uint32_t sf_a =
            static_cast<std::uint32_t>(sSA[(thr_in_g & 1) ? row1 : row0][ks]);
        const std::uint32_t sf_b = static_cast<std::uint32_t>(sSB[nb_row][ks]);
        mx::mma_mxfp8_mxfp4_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sf_a, sf_b);
    } else {
        // Exact reference path: two m16n8k16 FP16 MMAs covering k=0..15 and k=16..31.
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int ko = k_sub + half * 16;
            const std::uint16_t* a0p = reinterpret_cast<const std::uint16_t*>(&sA[row0][ko + thr_in_g * 2]);
            const std::uint16_t* a1p = reinterpret_cast<const std::uint16_t*>(&sA[row1][ko + thr_in_g * 2]);
            const std::uint16_t* a2p = reinterpret_cast<const std::uint16_t*>(&sA[row0][ko + 8 + thr_in_g * 2]);
            const std::uint16_t* a3p = reinterpret_cast<const std::uint16_t*>(&sA[row1][ko + 8 + thr_in_g * 2]);
            const std::uint32_t ra0 = mx::f16x2_from_e4m3x2(*a0p);
            const std::uint32_t ra1 = mx::f16x2_from_e4m3x2(*a1p);
            const std::uint32_t ra2 = mx::f16x2_from_e4m3x2(*a2p);
            const std::uint32_t ra3 = mx::f16x2_from_e4m3x2(*a3p);

            const std::uint8_t bb0 = sB[nb_row][ks * 16 + half * 8 + thr_in_g];
            const std::uint8_t bb1 = sB[nb_row][ks * 16 + half * 8 + 4 + thr_in_g];
            std::uint32_t rb0, rb1;
            mx::f16x2_from_e2m1x4(static_cast<std::uint16_t>(bb0) |
                                      (static_cast<std::uint16_t>(bb1) << 8),
                                  rb0, rb1);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                : "r"(ra0), "r"(ra1), "r"(ra2), "r"(ra3), "r"(rb0), "r"(rb1));
        }
        const float sa0 = mx::ue8m0_to_f32(sSA[row0][ks]);
        const float sa1 = mx::ue8m0_to_f32(sSA[row1][ks]);
        const float sb0 = mx::ue8m0_to_f32(sSB[nb_base + thr_in_g * 2][ks]);
        const float sb1 = mx::ue8m0_to_f32(sSB[nb_base + thr_in_g * 2 + 1][ks]);
        d0 = fmaf(p0, sa0 * sb0, d0);
        d1 = fmaf(p1, sa0 * sb1, d1);
        d2 = fmaf(p2, sa1 * sb0, d2);
        d3 = fmaf(p3, sa1 * sb1, d3);
    }
}

// -----------------------------------------------------------------------------
// Grouped Up GEMM (W4A8) + ClampedRelu2 + direct MXFP8 quantization into (act_q, act_s)!
// Grid: (inter_dim / 64, max_tiles). Block: 256 threads (4 token-warps x 2 row-warps = 64x64 tile).
// Notice each CTA owns 64 consecutive N-columns = 2 exact MXFP8 32-element output blocks!
// So after ClampedRelu2, we quantize directly in SMEM into act_q/act_s with zero extra launch!
// -----------------------------------------------------------------------------
template <bool UseNativeW4A8>
__global__ __launch_bounds__(256, 2) void moe_prefill_up_w4a8_kernel(
    const std::uint8_t* __restrict__ x_q, const std::uint8_t* __restrict__ x_s,
    const std::uint8_t* __restrict__ w1, const std::uint8_t* __restrict__ w1_scale,
    const int4* __restrict__ tiles, const std::int32_t* __restrict__ tiles_n,
    const std::int32_t* __restrict__ pair_token, std::int32_t inter_dim,
    std::uint8_t* __restrict__ act_q, std::uint8_t* __restrict__ act_s) {
    const std::int32_t tile_idx = static_cast<std::int32_t>(blockIdx.y);
    if (tile_idx >= *tiles_n) return;

    const int4 tile       = tiles[tile_idx];
    const int expert      = tile.x;
    const int pair_begin  = tile.y;
    const int count       = tile.z;
    const int block_n     = static_cast<int>(blockIdx.x) * kTileN;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp >> 1;  // 0..3 -> 16 tokens each (64 tokens/CTA)
    const int warp_n   = warp & 1;   // 0..1 -> 32 cols each (4 x m16n8)
    const int group_id = lane >> 2;  // 0..7
    const int thr_in_g = lane & 3;   // 0..3
    const bool active_m = (warp_m * 16 < count);

    __shared__ alignas(16) std::uint8_t sA[kTileM][kTileK + 16];
    __shared__ std::uint8_t sSA[kTileM][2];
    __shared__ alignas(16) std::uint8_t sB[kTileN][kTileK / 2 + 16];
    __shared__ std::uint8_t sSB[kTileN][2];
    __shared__ std::int32_t s_tok[kTileM];
    __shared__ float s_out[kTileM][kTileN];

    if (tid < kTileM) {
        s_tok[tid] = (tid < count) ? pair_token[pair_begin + tid] : -1;
    }
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[nt][c] = 0.0f;
    }

    constexpr int kBlocksK = kLatent >> 5;  // 24
    for (int k0 = 0; k0 < kLatent; k0 += kTileK) {
        const int kb0 = k0 >> 5;
        // Load A: 64x64 bytes = 4096 B -> 256 threads x 16 B each!
        {
            const int lr  = tid >> 2;        // 0..63
            const int lc  = (tid & 3) * 16;  // 0,16,32,48
            const int tok = s_tok[lr];
            if (tok >= 0) {
                *reinterpret_cast<uint4*>(&sA[lr][lc]) =
                    *reinterpret_cast<const uint4*>(x_q + static_cast<std::int64_t>(tok) * kLatent + k0 + lc);
                if ((tid & 3) == 0) {
                    sSA[lr][0] = x_s[static_cast<std::int64_t>(tok) * kBlocksK + kb0];
                    sSA[lr][1] = x_s[static_cast<std::int64_t>(tok) * kBlocksK + kb0 + 1];
                }
            } else {
                *reinterpret_cast<uint4*>(&sA[lr][lc]) = make_uint4(0, 0, 0, 0);
                if ((tid & 3) == 0) { sSA[lr][0] = 0; sSA[lr][1] = 0; }
            }
        }
        // Load B (MXFP4): 64x32 bytes = 2048 B -> first 128 threads x 16 B each!
        if (tid < 128) {
            const int lr  = tid >> 1;        // 0..63
            const int lc  = (tid & 1) * 16;  // 0, 16
            const int gn  = block_n + lr;
            if (gn < inter_dim) {
                const std::int64_t wrow = static_cast<std::int64_t>(expert) * inter_dim + gn;
                *reinterpret_cast<uint4*>(&sB[lr][lc]) =
                    *reinterpret_cast<const uint4*>(w1 + wrow * 384 + (k0 >> 1) + lc);
                if ((tid & 1) == 0) {
                    sSB[lr][0] = w1_scale[wrow * kBlocksK + kb0];
                    sSB[lr][1] = w1_scale[wrow * kBlocksK + kb0 + 1];
                }
            } else {
                *reinterpret_cast<uint4*>(&sB[lr][lc]) = make_uint4(0, 0, 0, 0);
                if ((tid & 1) == 0) { sSB[lr][0] = 0; sSB[lr][1] = 0; }
            }
        }
        __syncthreads();

        if (active_m) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int row0 = warp_m * 16 + group_id;
                const int row1 = row0 + 8;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int nb_base = warp_n * 32 + nt * 8;
                    const int nb_row  = nb_base + group_id;
                    w4a8_mma_step<UseNativeW4A8>(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                                 sA, sSA, sB, sSB, row0, row1, nb_row, nb_base, ks,
                                                 thr_in_g);
                }
            }
        }
        __syncthreads();
    }

    // Stage ClampedRelu2 outputs in s_out[64][64] so we can quantize the 2x 32-wide MXFP8 blocks directly!
    if (active_m) {
        const int om0 = warp_m * 16 + group_id;
        const int om1 = om0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int on0 = warp_n * 32 + nt * 8 + thr_in_g * 2;
            s_out[om0][on0]     = mx::clamped_relu2_f32(acc[nt][0], dims::kClampedRelu2Max);
            s_out[om0][on0 + 1] = mx::clamped_relu2_f32(acc[nt][1], dims::kClampedRelu2Max);
            s_out[om1][on0]     = mx::clamped_relu2_f32(acc[nt][2], dims::kClampedRelu2Max);
            s_out[om1][on0 + 1] = mx::clamped_relu2_f32(acc[nt][3], dims::kClampedRelu2Max);
        }
    }
    __syncthreads();

    // 256 threads quantize 64 rows x 2 blocks (128 blocks of 32 elems -> 2 threads per 32-elem block = 16 elems/thread).
    const int row   = tid >> 2;        // 0..63
    const int blk   = (tid >> 1) & 1;  // 0 or 1 (cols 0..31 or 32..63)
    const int half  = tid & 1;         // 0 or 1 (16 elems each)
    if (row < count) {
        const int col_start = blk * 32 + half * 16;
        float vals[16];
        float local_max = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i]   = s_out[row][col_start + i];
            local_max = fmaxf(local_max, fabsf(vals[i]));
        }
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
        float inv_sc = 0.0f;
        const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_sc);

        std::uint8_t q16[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float s = fminf(fmaxf(vals[i] * inv_sc, -448.0f), 448.0f);
            q16[i]        = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
        }
        const std::int64_t gpair = pair_begin + row;
        *reinterpret_cast<uint4*>(act_q + gpair * inter_dim + block_n + col_start) =
            *reinterpret_cast<const uint4*>(q16);
        if (half == 0) {
            act_s[gpair * (inter_dim >> 5) + (block_n >> 5) + blk] = e8;
        }
    }
}

// -----------------------------------------------------------------------------
// Grouped Down GEMM (W4A8): act_q/act_s [count, inter_dim] x w2[e] [768, inter_dim] -> down BF16.
// Grid: (768 / 64 = 12, max_tiles). Block: 256 threads (64x64 tile).
// -----------------------------------------------------------------------------
template <bool UseNativeW4A8>
__global__ __launch_bounds__(256, 2) void moe_prefill_down_w4a8_kernel(
    const std::uint8_t* __restrict__ act_q, const std::uint8_t* __restrict__ act_s,
    const std::uint8_t* __restrict__ w2, const std::uint8_t* __restrict__ w2_scale,
    const int4* __restrict__ tiles, const std::int32_t* __restrict__ tiles_n,
    std::int32_t inter_dim, __nv_bfloat16* __restrict__ down_out) {
    const std::int32_t tile_idx = static_cast<std::int32_t>(blockIdx.y);
    if (tile_idx >= *tiles_n) return;

    const int4 tile      = tiles[tile_idx];
    const int expert     = tile.x;
    const int pair_begin = tile.y;
    const int count      = tile.z;
    const int block_n    = static_cast<int>(blockIdx.x) * kTileN;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp >> 1;  // 0..3 -> 16 tokens each
    const int warp_n   = warp & 1;   // 0..1 -> 32 cols each
    const int group_id = lane >> 2;
    const int thr_in_g = lane & 3;
    const bool active_m = (warp_m * 16 < count);

    __shared__ alignas(16) std::uint8_t sA[kTileM][kTileK + 16];
    __shared__ std::uint8_t sSA[kTileM][2];
    __shared__ alignas(16) std::uint8_t sB[kTileN][kTileK / 2 + 16];
    __shared__ std::uint8_t sSB[kTileN][2];

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[nt][c] = 0.0f;
    }

    const int k_blocks_total = inter_dim >> 5;
    const int row_bytes      = inter_dim >> 1;

    for (int k0 = 0; k0 < inter_dim; k0 += kTileK) {
        const int kb0 = k0 >> 5;
        {
            const int lr = tid >> 2;
            const int lc = (tid & 3) * 16;
            if (lr < count) {
                const std::int64_t gp = pair_begin + lr;
                *reinterpret_cast<uint4*>(&sA[lr][lc]) =
                    *reinterpret_cast<const uint4*>(act_q + gp * inter_dim + k0 + lc);
                if ((tid & 3) == 0) {
                    sSA[lr][0] = act_s[gp * k_blocks_total + kb0];
                    sSA[lr][1] = act_s[gp * k_blocks_total + kb0 + 1];
                }
            } else {
                *reinterpret_cast<uint4*>(&sA[lr][lc]) = make_uint4(0, 0, 0, 0);
                if ((tid & 3) == 0) { sSA[lr][0] = 0; sSA[lr][1] = 0; }
            }
        }
        if (tid < 128) {
            const int lr = tid >> 1;
            const int lc = (tid & 1) * 16;
            const int gn = block_n + lr;
            if (gn < kLatent) {
                const std::int64_t wrow = static_cast<std::int64_t>(expert) * kLatent + gn;
                *reinterpret_cast<uint4*>(&sB[lr][lc]) =
                    *reinterpret_cast<const uint4*>(w2 + wrow * row_bytes + (k0 >> 1) + lc);
                if ((tid & 1) == 0) {
                    sSB[lr][0] = w2_scale[wrow * k_blocks_total + kb0];
                    sSB[lr][1] = w2_scale[wrow * k_blocks_total + kb0 + 1];
                }
            } else {
                *reinterpret_cast<uint4*>(&sB[lr][lc]) = make_uint4(0, 0, 0, 0);
                if ((tid & 1) == 0) { sSB[lr][0] = 0; sSB[lr][1] = 0; }
            }
        }
        __syncthreads();

        if (active_m) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int row0 = warp_m * 16 + group_id;
                const int row1 = row0 + 8;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int nb_base = warp_n * 32 + nt * 8;
                    const int nb_row  = nb_base + group_id;
                    w4a8_mma_step<UseNativeW4A8>(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                                 sA, sSA, sB, sSB, row0, row1, nb_row, nb_base, ks,
                                                 thr_in_g);
                }
            }
        }
        __syncthreads();
    }

    if (active_m) {
        const int om0 = warp_m * 16 + group_id;
        const int om1 = om0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int on0 = block_n + warp_n * 32 + nt * 8 + thr_in_g * 2;
            if (om0 < count) {
                const std::int64_t dst = static_cast<std::int64_t>(pair_begin + om0) * kLatent + on0;
                down_out[dst]     = __float2bfloat16_rn(acc[nt][0]);
                down_out[dst + 1] = __float2bfloat16_rn(acc[nt][1]);
            }
            if (om1 < count) {
                const std::int64_t dst = static_cast<std::int64_t>(pair_begin + om1) * kLatent + on0;
                down_out[dst]     = __float2bfloat16_rn(acc[nt][2]);
                down_out[dst + 1] = __float2bfloat16_rn(acc[nt][3]);
            }
        }
    }
}

__global__ __launch_bounds__(96) void moe_prefill_combine_kernel(
    const __nv_bfloat16* __restrict__ down, const std::int32_t* __restrict__ token_to_pair,
    const float* __restrict__ wts, __nv_bfloat16* __restrict__ y_lat_out) {
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int col        = static_cast<int>(threadIdx.x) * 8;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const std::int64_t pair = token_to_pair[t * kTopK + k];
        const float wt          = wts[t * kTopK + k];
        const uint4 raw         = *reinterpret_cast<const uint4*>(down + pair * kLatent + col);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(p[i]);
            sum[2 * i]     = fmaf(f.x, wt, sum[2 * i]);
            sum[2 * i + 1] = fmaf(f.y, wt, sum[2 * i + 1]);
        }
    }

    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(sum[i]);
    *reinterpret_cast<uint4*>(y_lat_out + t * kLatent + col) = *reinterpret_cast<const uint4*>(ob);
}

}  // namespace

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens, std::int32_t tp_size) {
    const std::int32_t inter     = dims::kExpertInter / tp_size;
    const std::size_t pairs      = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t max_tiles  = pairs / kTileM + kE + 1;
    return align256(pairs * sizeof(std::int32_t)) +            // idx
           align256(pairs * sizeof(float)) +                   // wts
           align256(kE * sizeof(std::int32_t)) +               // counts
           align256((kE + 1) * sizeof(std::int32_t)) +         // offsets
           align256(kE * sizeof(std::int32_t)) +               // cursors
           align256(sizeof(std::int32_t)) +                    // tiles_n
           align256(max_tiles * sizeof(int4)) +                // tiles
           align256(pairs * sizeof(std::int32_t)) +            // pair_token
           align256(pairs * sizeof(std::int32_t)) +            // token_to_pair
           align256(static_cast<std::size_t>(max_tokens) * kLatent) +       // x_q
           align256(static_cast<std::size_t>(max_tokens) * (kLatent >> 5)) + // x_s
           align256(pairs * static_cast<std::size_t>(inter)) +              // act_q
           align256(pairs * static_cast<std::size_t>(inter >> 5)) +         // act_s
           align256(pairs * kLatent * sizeof(__nv_bfloat16));               // down
}

MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens,
                                               std::int32_t tp_size) {
    const std::int32_t inter    = dims::kExpertInter / tp_size;
    const std::size_t pairs     = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t max_tiles = pairs / kTileM + kE + 1;
    auto* p                     = static_cast<std::uint8_t*>(base);
    MoePrefillWorkspace ws;
    auto take = [&](std::size_t bytes) -> void* {
        void* r = p;
        p += align256(bytes);
        return r;
    };
    ws.idx           = static_cast<std::int32_t*>(take(pairs * sizeof(std::int32_t)));
    ws.wts           = static_cast<float*>(take(pairs * sizeof(float)));
    ws.counts        = static_cast<std::int32_t*>(take(kE * sizeof(std::int32_t)));
    ws.offsets       = static_cast<std::int32_t*>(take((kE + 1) * sizeof(std::int32_t)));
    ws.cursors       = static_cast<std::int32_t*>(take(kE * sizeof(std::int32_t)));
    ws.tiles_n       = static_cast<std::int32_t*>(take(sizeof(std::int32_t)));
    ws.tiles         = static_cast<int4*>(take(max_tiles * sizeof(int4)));
    ws.pair_token    = static_cast<std::int32_t*>(take(pairs * sizeof(std::int32_t)));
    ws.token_to_pair = static_cast<std::int32_t*>(take(pairs * sizeof(std::int32_t)));
    ws.x_q           = static_cast<std::uint8_t*>(take(static_cast<std::size_t>(max_tokens) * kLatent));
    ws.x_s           = static_cast<std::uint8_t*>(take(static_cast<std::size_t>(max_tokens) * (kLatent >> 5)));
    ws.act_q         = static_cast<std::uint8_t*>(take(pairs * static_cast<std::size_t>(inter)));
    ws.act_s         = static_cast<std::uint8_t*>(take(pairs * static_cast<std::size_t>(inter >> 5)));
    ws.down          = static_cast<__nv_bfloat16*>(take(pairs * kLatent * sizeof(__nv_bfloat16)));
    return ws;
}

void moe_prefill(const __nv_bfloat16* h_lat, const float* router_logits, const float* router_biases,
                 std::int32_t T, const Mxfp4Experts& experts, __nv_bfloat16* y_lat,
                 const MoePrefillWorkspace& ws, cudaStream_t stream) {
    if (T <= 0) return;
    const std::int32_t num_pairs = T * kTopK;
    const std::int32_t max_tiles = num_pairs / kTileM + kE;

    moe_route(router_logits, router_biases, T, ws.idx, ws.wts, stream);
    CUDA_CHECK(cudaMemsetAsync(ws.counts, 0, kE * sizeof(std::int32_t), stream));
    moe_count_kernel<<<div_up(num_pairs, 256), 256, 0, stream>>>(ws.idx, num_pairs, ws.counts);
    moe_scan_tiles_kernel<<<1, kE, 0, stream>>>(ws.counts, ws.offsets, ws.cursors, ws.tiles, ws.tiles_n);
    moe_scatter_pairs_kernel<<<div_up(num_pairs, 256), 256, 0, stream>>>(
        ws.idx, num_pairs, ws.cursors, ws.pair_token, ws.token_to_pair);

    quantize_activations_mxfp8(h_lat, T, kLatent, ws.x_q, ws.x_s, stream);

    const dim3 grid_up(div_up(experts.inter_dim, kTileN), static_cast<unsigned int>(max_tiles));
    const dim3 grid_dn(kLatent / kTileN, static_cast<unsigned int>(max_tiles));
    if (moe_w4a8_use_ref()) {
        moe_prefill_up_w4a8_kernel<false><<<grid_up, 256, 0, stream>>>(
            ws.x_q, ws.x_s, experts.w1, experts.w1_scale, ws.tiles, ws.tiles_n, ws.pair_token,
            experts.inter_dim, ws.act_q, ws.act_s);
        moe_prefill_down_w4a8_kernel<false><<<grid_dn, 256, 0, stream>>>(
            ws.act_q, ws.act_s, experts.w2, experts.w2_scale, ws.tiles, ws.tiles_n,
            experts.inter_dim, ws.down);
    } else {
        moe_prefill_up_w4a8_kernel<true><<<grid_up, 256, 0, stream>>>(
            ws.x_q, ws.x_s, experts.w1, experts.w1_scale, ws.tiles, ws.tiles_n, ws.pair_token,
            experts.inter_dim, ws.act_q, ws.act_s);
        moe_prefill_down_w4a8_kernel<true><<<grid_dn, 256, 0, stream>>>(
            ws.act_q, ws.act_s, experts.w2, experts.w2_scale, ws.tiles, ws.tiles_n,
            experts.inter_dim, ws.down);
    }

    moe_prefill_combine_kernel<<<static_cast<unsigned int>(T), 96, 0, stream>>>(
        ws.down, ws.token_to_pair, ws.wts, y_lat);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::kernels
