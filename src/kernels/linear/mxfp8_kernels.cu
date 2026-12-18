// OCP MXFP8 (E4M3FN + block-32 UE8M0) linear kernels for Mistral 5 Nano on Blackwell (sm_121a/sm_120a):
//   - Decode / small batch (T <= 16): bandwidth-saturated A16 GEMV/SIMT with evict-first weight loads
//   - Prefill / large batch (T > 16): dynamic MXFP8 activation quant + native Blackwell
//     mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0
//     Tensor Core GEMM (with exact BF16-widened MMA verification fallback via CHONKENGINE_MXFP8_REF=1).

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.cuh"
#include "kernels/common/math.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/linear/linear.h"
#include "kernels/linear/linear_output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace chonkengine::kernels {

const char* linear_epilogue_name(LinearEpilogue epilogue) {
    switch (epilogue) {
    case LinearEpilogue::StoreBf16:    return "StoreBf16";
    case LinearEpilogue::StoreF32:     return "StoreF32";
    case LinearEpilogue::ClampedRelu2: return "ClampedRelu2";
    }
    return "Unknown";
}

namespace {

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

bool mxfp8_use_ref_mma() noexcept {
    static const bool use_ref = [] {
        const char* env = std::getenv("CHONKENGINE_MXFP8_REF");
        return env != nullptr && env[0] == '1';
    }();
    return use_ref;
}

// -----------------------------------------------------------------------------
// 1. Dynamic BF16 -> OCP MXFP8 activation quantization (block-32 UE8M0).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void quantize_act_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t tokens, std::int32_t k,
    std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales) {
    // Each warp of 32 threads quantizes 8 blocks of 32 elements (4 threads per 32-element block,
    // each thread owns 8 contiguous BF16 values = 1 uint4 load).
    const std::int32_t blocks_per_row = k >> 5;
    const std::int64_t total_blocks   = static_cast<std::int64_t>(tokens) * blocks_per_row;
    const std::int64_t blk_id         = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 2) +
                                        static_cast<std::int64_t>(threadIdx.x >> 2);
    if (blk_id >= total_blocks) return;

    const int sub                     = static_cast<int>(threadIdx.x) & 3;
    const std::int64_t base           = blk_id * 32 + sub * 8;
    const uint4 raw                   = *reinterpret_cast<const uint4*>(x + base);
    const __nv_bfloat162* pairs       = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float vals[8];
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        vals[2 * i]     = f.x;
        vals[2 * i + 1] = f.y;
        local_max       = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

    float inv_scale = 0.0f;
    const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_scale);

    std::uint8_t q8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float s = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        q8[i] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
    }
    *reinterpret_cast<uint2*>(codes + base) = *reinterpret_cast<const uint2*>(q8);
    if (sub == 0) {
        scales[blk_id] = e8;
    }
}

// -----------------------------------------------------------------------------
// 2. Decode / small-batch OCP MXFP8 A16 GEMV (T <= 16).
//    Each warp processes `RowsPerWarp` rows over one K slice. Every lane walks
//    K in 32-element blocks: 2x uint4 E4M3 loads + 1 UE8M0 byte scale.
//    K-split warps reduce in fixed deterministic order in shared memory.
// -----------------------------------------------------------------------------
template <int Tokens, int RowsPerWarp, int RowWarps, int KSplit, class Output, bool FullTokens>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void mxfp8_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::int32_t n, std::int32_t k,
    std::int32_t live_tokens, Output output) {
    if constexpr (FullTokens) live_tokens = Tokens;

    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int row_warp  = warp / KSplit;
    const int k_slice   = warp % KSplit;
    const int row_base  = (static_cast<int>(blockIdx.x) * RowWarps + row_warp) * RowsPerWarp;

    if (detail::head_tile_inactive(output, row_base, RowsPerWarp)) return;

    pdl_wait();
    pdl_trigger();
    x = pdl_coherent(x);

    const std::int32_t k_blocks = k >> 5;  // number of 32-element blocks
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();
    const int blk_in_warp       = lane >> 1;  // 0..15 (2 lanes share one 32-elem MXFP8 block)
    const int half              = lane & 1;   // 0: [0..15], 1: [16..31] -> 100% coalesced 512B/warp!

    float acc[RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
    }

    // 16 blocks (= 512 contiguous bytes) per warp per iteration: fully coalesced 128B bursts,
    // and compact BF16 uint4 register storage keeps register count ~48-56 even at T=4!
    for (std::int32_t kb = k_slice * 16 + blk_in_warp; kb < k_blocks; kb += KSplit * 16) {
        const std::int64_t k_off = static_cast<std::int64_t>(kb) * 32 + half * 16;

        uint4 x_raw[Tokens][2];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (FullTokens || t < live_tokens) {
                const __nv_bfloat16* xp = x + static_cast<std::int64_t>(t) * k + k_off;
                x_raw[t][0]             = *reinterpret_cast<const uint4*>(xp);
                x_raw[t][1]             = *reinterpret_cast<const uint4*>(xp + 8);
            }
        }

#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
            if (row >= n) continue;

            const std::uint8_t s_e8 = scales[static_cast<std::int64_t>(row) * k_blocks + kb];
            const float scale       = mx::ue8m0_to_f32(s_e8);
            const std::uint8_t* wp  = codes + static_cast<std::int64_t>(row) * k + k_off;
            uint4 w_raw;
            if constexpr (l2::hinted<l2::Evict::first>) {
                asm volatile(
                    "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                    : "=r"(w_raw.x), "=r"(w_raw.y), "=r"(w_raw.z), "=r"(w_raw.w)
                    : "l"(wp), "l"(pol));
            } else {
                w_raw = *reinterpret_cast<const uint4*>(wp);
            }

            float dot[Tokens];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) dot[t] = 0.0f;

            const std::uint16_t* h16 = reinterpret_cast<const std::uint16_t*>(&w_raw);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const std::uint32_t f2 = mx::f16x2_from_e4m3x2(h16[j]);
                const float2 wf        = __half22float2(*reinterpret_cast<const __half2*>(&f2));
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (FullTokens || t < live_tokens) {
                        const __nv_bfloat162* xp2 =
                            reinterpret_cast<const __nv_bfloat162*>(&x_raw[t][j >> 2]);
                        const float2 xf = __bfloat1622float2(xp2[j & 3]);
                        dot[t]          = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot[t]));
                    }
                }
            }

#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    acc[r][t] = fmaf(dot[t], scale, acc[r][t]);
                }
            }
        }
    }

    // Warp reduction + deterministic K-split reduction in shared memory (zero SMEM/sync for KSplit==1!).
    if constexpr (KSplit == 1) {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    const float s = warp_sum(acc[r][t]);
                    if (lane == 0 && row < n) output.store(row, t, s);
                }
            }
        }
    } else {
        __shared__ float smem[RowWarps][KSplit][RowsPerWarp][Tokens];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    const float s = warp_sum(acc[r][t]);
                    if (lane == 0) smem[row_warp][k_slice][r][t] = s;
                }
            }
        }
        __syncthreads();

        if (k_slice == 0 && lane < RowsPerWarp) {
            const std::int32_t row = row_base + lane;
            if (row < n) {
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (FullTokens || t < live_tokens) {
                        float total = smem[row_warp][0][lane][t];
#pragma unroll
                        for (int ks = 1; ks < KSplit; ++ks) total += smem[row_warp][ks][lane][t];
                        output.store(row, t, total);
                    }
                }
            }
        }
    }
}

template <int Tokens, int kR, int kRW, int kKS, class Output>
void launch_mxfp8_gemv_cfg(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp8Weight& w,
                           Output output, cudaStream_t stream) {
    const int blocks = div_up(w.n, kR * kRW);
    if (tokens == Tokens) {
        CUDA_CHECK(pdl_launch(mxfp8_gemv_kernel<Tokens, kR, kRW, kKS, Output, true>,
                              dim3(blocks), dim3(kRW * kKS * 32), 0, stream, x, w.codes, w.scales,
                              w.n, w.k, Tokens, output));
    } else {
        CUDA_CHECK(pdl_launch(mxfp8_gemv_kernel<Tokens, kR, kRW, kKS, Output, false>,
                              dim3(blocks), dim3(kRW * kKS * 32), 0, stream, x, w.codes, w.scales,
                              w.n, w.k, tokens, output));
    }
}

template <int Tokens, class Output>
void launch_mxfp8_gemv_t(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp8Weight& w,
                         Output output, cudaStream_t stream) {
    // Choose KSplit for high SM occupancy with zero wasted K-tail:
    //   K <= 1024 or N >= 3072 (>= 192 CTAs on 48 SMs): KSplit=1, RowWarps=8, RowsPerWarp=2 (0 SMEM, 0 sync!)
    //   Small N (N <= 512):                             KSplit=4, RowWarps=2, RowsPerWarp=2 (4 rows/CTA)
    //   Medium N (512 < N < 3072, K > 1024):            KSplit=2, RowWarps=4, RowsPerWarp=2 (8 rows/CTA)
    if (w.k <= 1024 || w.n >= 3072) {
        launch_mxfp8_gemv_cfg<Tokens, 2, 8, 1>(x, tokens, w, output, stream);
    } else if (w.n <= 512) {
        launch_mxfp8_gemv_cfg<Tokens, 2, 2, 4>(x, tokens, w, output, stream);
    } else {
        launch_mxfp8_gemv_cfg<Tokens, 2, 4, 2>(x, tokens, w, output, stream);
    }
}

template <class Output>
void dispatch_mxfp8_gemv(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp8Weight& w,
                         Output output, cudaStream_t stream) {
    if (tokens == 1)      return launch_mxfp8_gemv_t<1>(x, tokens, w, output, stream);
    if (tokens == 2)      return launch_mxfp8_gemv_t<2>(x, tokens, w, output, stream);
    if (tokens == 3)      return launch_mxfp8_gemv_t<3>(x, tokens, w, output, stream);
    if (tokens == 4)      return launch_mxfp8_gemv_t<4>(x, tokens, w, output, stream);
    if (tokens <= 8)      return launch_mxfp8_gemv_t<8>(x, tokens, w, output, stream);
    return launch_mxfp8_gemv_t<16>(x, tokens, w, output, stream);
}

// -----------------------------------------------------------------------------
// 3. Double-buffered Blackwell OCP MXFP8 x MXFP8 Tensor Core GEMM.
//    Instantiated for:
//      - Small-M decode/verify (9..16):  BM=16, BN=64, 1x4 warps (128 threads, 0 idle warps!)
//      - Mid-M verify (17..32):          BM=32, BN=64, 2x4 warps (256 threads, 0 idle warps!)
//      - Prefill / large batch (T > 32): BM=64, BN=128, 4x2 warps (256 threads, 2x A reuse!)
//    Uses 2-stage double-buffered SMEM (1 __syncthreads() per K=64 instead of 2) and native
//    mma.sync.aligned.m16n8k32.kind::mxf8f6f4.block_scale!
// -----------------------------------------------------------------------------
template <int BM, int BN, int WarpsM, int WarpsN, class Output, bool UseNativeMx>
__global__ __launch_bounds__(WarpsM * WarpsN * 32, 2) void mxfp8_gemm_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_codes, const std::uint8_t* __restrict__ b_scales,
    std::int32_t M, std::int32_t N, std::int32_t K, Output output) {
    constexpr int BK       = 64;  // 2 k32 block-scale MMA steps per K-tile
    constexpr int kBlocks  = BK / 32;  // 2
    constexpr int kThreads = WarpsM * WarpsN * 32;
    constexpr int kNTiles  = BN / (WarpsN * 8);

    const int block_m = static_cast<int>(blockIdx.y) * BM;
    const int block_n = static_cast<int>(blockIdx.x) * BN;
    if (detail::head_tile_inactive(output, block_n, BN)) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp / WarpsN;
    const int warp_n   = warp % WarpsN;
    const int group_id = lane >> 2;   // 0..7
    const int thr_in_g = lane & 3;    // 0..3

    __shared__ alignas(16) std::uint8_t sA[2][BM][BK + 16];
    __shared__ alignas(16) std::uint8_t sB[2][BN][BK + 16];
    __shared__ std::uint8_t sSA[2][BM][kBlocks];
    __shared__ std::uint8_t sSB[2][BN][kBlocks];

    float acc[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[nt][c] = 0.0f;
    }

    const std::int32_t k_blocks_total = K >> 5;

    auto load_tile = [&](std::int32_t k0, int st) {
        const std::int32_t kb0 = k0 >> 5;
#pragma unroll
        for (int i = tid; i < BM * 4; i += kThreads) {
            const int lr = i >> 2;
            const int lc = (i & 3) * 16;
            const int gm = block_m + lr;
            if (gm < M) {
                *reinterpret_cast<uint4*>(&sA[st][lr][lc]) =
                    *reinterpret_cast<const uint4*>(a_codes + static_cast<std::int64_t>(gm) * K + k0 + lc);
                if ((i & 3) == 0) {
                    sSA[st][lr][0] = a_scales[static_cast<std::int64_t>(gm) * k_blocks_total + kb0];
                    sSA[st][lr][1] = a_scales[static_cast<std::int64_t>(gm) * k_blocks_total + kb0 + 1];
                }
            } else {
                *reinterpret_cast<uint4*>(&sA[st][lr][lc]) = make_uint4(0, 0, 0, 0);
                if ((i & 3) == 0) {
                    sSA[st][lr][0] = 0;
                    sSA[st][lr][1] = 0;
                }
            }
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += kThreads) {
            const int lr = i >> 2;
            const int lc = (i & 3) * 16;
            const int gn = block_n + lr;
            if (gn < N) {
                *reinterpret_cast<uint4*>(&sB[st][lr][lc]) =
                    *reinterpret_cast<const uint4*>(b_codes + static_cast<std::int64_t>(gn) * K + k0 + lc);
                if ((i & 3) == 0) {
                    sSB[st][lr][0] = b_scales[static_cast<std::int64_t>(gn) * k_blocks_total + kb0];
                    sSB[st][lr][1] = b_scales[static_cast<std::int64_t>(gn) * k_blocks_total + kb0 + 1];
                }
            } else {
                *reinterpret_cast<uint4*>(&sB[st][lr][lc]) = make_uint4(0, 0, 0, 0);
                if ((i & 3) == 0) {
                    sSB[st][lr][0] = 0;
                    sSB[st][lr][1] = 0;
                }
            }
        }
    };

    // Prologue: stage tile k0 = 0 into bank 0.
    load_tile(0, 0);
    __syncthreads();

    int stage = 0;
    for (std::int32_t k0 = 0; k0 < K; k0 += BK) {
        const std::int32_t next_k0 = k0 + BK;
        const int next_stage       = stage ^ 1;
        if (next_k0 < K) {
            load_tile(next_k0, next_stage);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 32;
            const int row0  = warp_m * 16 + group_id;
            const int row1  = row0 + 8;

            const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sA[stage][row0][k_sub + thr_in_g * 4]);
            const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sA[stage][row1][k_sub + thr_in_g * 4]);
            const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sA[stage][row0][k_sub + 16 + thr_in_g * 4]);
            const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sA[stage][row1][k_sub + 16 + thr_in_g * 4]);

            if constexpr (UseNativeMx) {
                const std::uint32_t sf_a =
                    static_cast<std::uint32_t>(sSA[stage][(thr_in_g & 1) ? row1 : row0][ks]);
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    const int nb_row       = warp_n * (kNTiles * 8) + nt * 8 + group_id;
                    const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&sB[stage][nb_row][k_sub + thr_in_g * 4]);
                    const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&sB[stage][nb_row][k_sub + 16 + thr_in_g * 4]);
                    const std::uint32_t sf_b = static_cast<std::uint32_t>(sSB[stage][nb_row][ks]);
                    mx::mma_mxfp8_mxfp8_m16n8k32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                                 a0, a1, a2, a3, b0, b1, sf_a, sf_b);
                }
            } else {
                const float sa0 = mx::ue8m0_to_f32(sSA[stage][row0][ks]);
                const float sa1 = mx::ue8m0_to_f32(sSA[stage][row1][ks]);
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    const int nb_base      = warp_n * (kNTiles * 8) + nt * 8;
                    const int nb_row       = nb_base + group_id;
                    const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&sB[stage][nb_row][k_sub + thr_in_g * 4]);
                    const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&sB[stage][nb_row][k_sub + 16 + thr_in_g * 4]);
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    const float sb0 = mx::ue8m0_to_f32(sSB[stage][nb_base + thr_in_g * 2][ks]);
                    const float sb1 = mx::ue8m0_to_f32(sSB[stage][nb_base + thr_in_g * 2 + 1][ks]);
                    acc[nt][0] = fmaf(d0, sa0 * sb0, acc[nt][0]);
                    acc[nt][1] = fmaf(d1, sa0 * sb1, acc[nt][1]);
                    acc[nt][2] = fmaf(d2, sa1 * sb0, acc[nt][2]);
                    acc[nt][3] = fmaf(d3, sa1 * sb1, acc[nt][3]);
                }
            }
        }

        if (next_k0 < K) {
            __syncthreads();
            stage = next_stage;
        }
    }

    // Store outputs through epilogue.
    const int out_m0 = block_m + warp_m * 16 + group_id;
    const int out_m1 = out_m0 + 8;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        const int out_n0 = block_n + warp_n * (kNTiles * 8) + nt * 8 + thr_in_g * 2;
        const int out_n1 = out_n0 + 1;
        if (out_m0 < M) {
            if (out_n0 < N) output.store(out_n0, out_m0, acc[nt][0]);
            if (out_n1 < N) output.store(out_n1, out_m0, acc[nt][1]);
        }
        if (out_m1 < M) {
            if (out_n0 < N) output.store(out_n0, out_m1, acc[nt][2]);
            if (out_n1 < N) output.store(out_n1, out_m1, acc[nt][3]);
        }
    }
}

template <int BM, int BN, int WarpsM, int WarpsN, class Output>
void launch_mxfp8_gemm_cfg(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                           std::int32_t tokens, const Mxfp8Weight& w, Output output,
                           cudaStream_t stream) {
    const dim3 grid(div_up(w.n, BN), div_up(tokens, BM));
    const dim3 block(WarpsM * WarpsN * 32);
    if (mxfp8_use_ref_mma()) {
        mxfp8_gemm_kernel<BM, BN, WarpsM, WarpsN, Output, false><<<grid, block, 0, stream>>>(
            a_codes, a_scales, w.codes, w.scales, tokens, w.n, w.k, output);
    } else {
        mxfp8_gemm_kernel<BM, BN, WarpsM, WarpsN, Output, true><<<grid, block, 0, stream>>>(
            a_codes, a_scales, w.codes, w.scales, tokens, w.n, w.k, output);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class Output>
void launch_mxfp8_gemm(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                       std::int32_t tokens, const Mxfp8Weight& w, Output output,
                       cudaStream_t stream) {
    if (tokens <= 16) {
        launch_mxfp8_gemm_cfg<16, 64, 1, 4>(a_codes, a_scales, tokens, w, output, stream);
    } else if (tokens <= 32) {
        launch_mxfp8_gemm_cfg<32, 64, 2, 4>(a_codes, a_scales, tokens, w, output, stream);
    } else {
        launch_mxfp8_gemm_cfg<64, 128, 4, 2>(a_codes, a_scales, tokens, w, output, stream);
    }
}

// -----------------------------------------------------------------------------
// 4. Bandwidth-saturated OCP MXFP4 (E2M1FN, block-32 UE8M0) A16 GEMV for lossless
//    MTP draft lm_head (halves draft lm_head DRAM reads from 201 MB to 100 MB/rank!).
//    Zero SMEM, zero __syncthreads(), 100% coalesced 512B/warp weight bursts.
// -----------------------------------------------------------------------------
template <int Tokens, int RowsPerWarp, int RowWarps, class Output, bool FullTokens>
__global__ __launch_bounds__(RowWarps * 32) void mxfp4_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::int32_t n, std::int32_t k,
    std::int32_t live_tokens, Output output) {
    if constexpr (FullTokens) live_tokens = Tokens;

    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int row_base = (static_cast<int>(blockIdx.x) * RowWarps + warp) * RowsPerWarp;
    if (detail::head_tile_inactive(output, row_base, RowsPerWarp)) return;

    pdl_wait();
    pdl_trigger();
    x = pdl_coherent(x);

    const std::int32_t k_blocks  = k >> 5;
    const std::int32_t row_bytes = k >> 1;
    const std::uint64_t pol      = l2::policy<l2::Evict::first>();

    float acc[RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
    }

    // 32 lanes x 16 bytes (32 E2M1 nibbles = 1 block-32) = 512 contiguous bytes/warp!
    for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
        const std::int64_t k_off = static_cast<std::int64_t>(kb) * 32;

        uint4 x_raw[Tokens][4];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (FullTokens || t < live_tokens) {
                const __nv_bfloat16* xp = x + static_cast<std::int64_t>(t) * k + k_off;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    x_raw[t][g] = *reinterpret_cast<const uint4*>(xp + g * 8);
                }
            }
        }

#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
            if (row >= n) continue;

            const float sc         = mx::ue8m0_to_f32(scales[static_cast<std::int64_t>(row) * k_blocks + kb]);
            const std::uint8_t* wp = codes + static_cast<std::int64_t>(row) * row_bytes + static_cast<std::int64_t>(kb) * 16;
            uint4 w_raw;
            if constexpr (l2::hinted<l2::Evict::first>) {
                asm volatile(
                    "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                    : "=r"(w_raw.x), "=r"(w_raw.y), "=r"(w_raw.z), "=r"(w_raw.w)
                    : "l"(wp), "l"(pol));
            } else {
                asm volatile(
                    "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(w_raw.x), "=r"(w_raw.y), "=r"(w_raw.z), "=r"(w_raw.w)
                    : "l"(wp));
            }
            const std::uint32_t ww[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};

            float bdot[Tokens];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) bdot[t] = 0.0f;

#pragma unroll
            for (int g = 0; g < 4; ++g) {
                std::uint32_t f16x2[4];
                mx::f16x2_from_e2m1x8(ww[g], f16x2);
                float2 wf[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wf[j] = __half22float2(*reinterpret_cast<const __half2*>(&f16x2[j]));
                }
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (FullTokens || t < live_tokens) {
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_raw[t][g]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 xf = __bfloat1622float2(x2[j]);
                            bdot[t]         = fmaf(xf.x, wf[j].x, fmaf(xf.y, wf[j].y, bdot[t]));
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    acc[r][t] = fmaf(bdot[t], sc, acc[r][t]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = row_base + r;
        if (row >= n) continue;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (FullTokens || t < live_tokens) {
                const float total = warp_sum(acc[r][t]);
                if (lane == 0) output.store(row, t, total);
            }
        }
    }
}

template <int Tokens, int RowsPerWarp, class Output>
void launch_mxfp4_gemv_cfg(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp4Weight& w,
                           Output output, cudaStream_t stream) {
    constexpr int kRowWarps = 8;
    const int blocks        = div_up(w.n, kRowWarps * RowsPerWarp);
    if (tokens == Tokens) {
        CUDA_CHECK(pdl_launch(mxfp4_gemv_kernel<Tokens, RowsPerWarp, kRowWarps, Output, true>,
                              dim3(blocks), dim3(kRowWarps * 32), 0, stream, x, w.codes, w.scales,
                              w.n, w.k, Tokens, output));
    } else {
        CUDA_CHECK(pdl_launch(mxfp4_gemv_kernel<Tokens, RowsPerWarp, kRowWarps, Output, false>,
                              dim3(blocks), dim3(kRowWarps * 32), 0, stream, x, w.codes, w.scales,
                              w.n, w.k, tokens, output));
    }
}

template <class Output>
void dispatch_mxfp4_gemv(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp4Weight& w,
                         Output output, cudaStream_t stream) {
    if (tokens == 1)      return launch_mxfp4_gemv_cfg<1, 4>(x, tokens, w, output, stream);
    if (tokens == 2)      return launch_mxfp4_gemv_cfg<2, 4>(x, tokens, w, output, stream);
    if (tokens == 3)      return launch_mxfp4_gemv_cfg<3, 2>(x, tokens, w, output, stream);
    if (tokens == 4)      return launch_mxfp4_gemv_cfg<4, 2>(x, tokens, w, output, stream);
    return launch_mxfp4_gemv_cfg<8, 2>(x, tokens, w, output, stream);
}

template <LinearEpilogue Kind>
void dispatch_mxfp4_kind(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp4Weight& w,
                         const LinearEpilogueParams& ep, cudaStream_t stream) {
    using Traits = detail::EpilogueTraits<Kind>;
    for (std::int32_t off = 0; off < tokens; off += 8) {
        const std::int32_t chunk = std::min<std::int32_t>(8, tokens - off);
        auto sub_ep              = ep;
        if constexpr (Kind == LinearEpilogue::StoreF32) {
            sub_ep.out = static_cast<float*>(ep.out) + static_cast<std::int64_t>(off) * w.n;
        } else {
            sub_ep.out = static_cast<__nv_bfloat16*>(ep.out) + static_cast<std::int64_t>(off) * w.n;
        }
        dispatch_mxfp4_gemv(x + static_cast<std::int64_t>(off) * w.k, chunk, w,
                            Traits::make(sub_ep, w.n), stream);
    }
}

template <LinearEpilogue Kind>
void dispatch_mxfp8_kind(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp8Weight& w,
                         const LinearEpilogueParams& ep, void* workspace,
                         std::size_t workspace_bytes, cudaStream_t stream, Mxfp8LinearPath path) {
    using Traits = detail::EpilogueTraits<Kind>;
    auto output  = Traits::make(ep, w.n);

    const bool use_a8 =
        (path == Mxfp8LinearPath::A8Prequantized) ||
        (path == Mxfp8LinearPath::A8) ||
        (path == Mxfp8LinearPath::Auto && tokens > 8);

    if (!use_a8) {
        // Handle arbitrary tokens in A16 mode by chunking in groups of 16 if T > 16.
        for (std::int32_t off = 0; off < tokens; off += 16) {
            const std::int32_t chunk = std::min<std::int32_t>(16, tokens - off);
            auto sub_ep              = ep;
            if constexpr (Kind == LinearEpilogue::StoreF32) {
                sub_ep.out = static_cast<float*>(ep.out) + static_cast<std::int64_t>(off) * w.n;
            } else {
                sub_ep.out =
                    static_cast<__nv_bfloat16*>(ep.out) + static_cast<std::int64_t>(off) * w.n;
            }
            dispatch_mxfp8_gemv(x + static_cast<std::int64_t>(off) * w.k, chunk, w,
                                Traits::make(sub_ep, w.n), stream);
        }
        return;
    }

    const std::size_t codes_bytes  = align256(static_cast<std::size_t>(tokens) * w.k);
    const std::size_t scales_bytes = align256(static_cast<std::size_t>(tokens) * (w.k >> 5));
    if (workspace == nullptr || workspace_bytes < codes_bytes + scales_bytes) {
        throw std::invalid_argument("linear_mxfp8: insufficient workspace for MXFP8 activations");
    }
    auto* a_codes  = static_cast<std::uint8_t*>(workspace);
    auto* a_scales = a_codes + codes_bytes;
    if (path != Mxfp8LinearPath::A8Prequantized) {
        quantize_activations_mxfp8(x, tokens, w.k, a_codes, a_scales, stream);
    }
    launch_mxfp8_gemm(a_codes, a_scales, tokens, w, output, stream);
}

}  // namespace

std::size_t linear_mxfp8_workspace_bytes(std::int32_t k, std::int32_t max_tokens) {
    if (max_tokens <= 0 || k <= 0) return 0;
    return align256(static_cast<std::size_t>(max_tokens) * k) +
           align256(static_cast<std::size_t>(max_tokens) * (k >> 5));
}

void quantize_activations_mxfp8(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t k,
                                std::uint8_t* codes_out, std::uint8_t* scales_out,
                                cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("quantize_activations_mxfp8: k must be multiple of 32");
    const std::int64_t total_blocks = static_cast<std::int64_t>(tokens) * (k >> 5);
    constexpr int kBlocksPerCta     = 256 / 4;  // 64 blocks of 32 elems per CTA
    const auto grid                 = static_cast<unsigned int>((total_blocks + kBlocksPerCta - 1) / kBlocksPerCta);
    quantize_act_mxfp8_kernel<<<grid, 256, 0, stream>>>(x, tokens, k, codes_out, scales_out);
    CUDA_CHECK(cudaGetLastError());
}

void linear_mxfp8(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp8Weight& weight,
                  const LinearEpilogueParams& epilogue, void* workspace,
                  std::size_t workspace_bytes, cudaStream_t stream, Mxfp8LinearPath path) {
    if (tokens <= 0) return;
    if ((weight.k & 63) != 0) {
        throw std::invalid_argument("linear_mxfp8: k must be multiple of 64");
    }
    switch (epilogue.kind) {
    case LinearEpilogue::StoreBf16:
        dispatch_mxfp8_kind<LinearEpilogue::StoreBf16>(x, tokens, weight, epilogue, workspace,
                                                       workspace_bytes, stream, path);
        return;
    case LinearEpilogue::StoreF32:
        dispatch_mxfp8_kind<LinearEpilogue::StoreF32>(x, tokens, weight, epilogue, workspace,
                                                      workspace_bytes, stream, path);
        return;
    case LinearEpilogue::ClampedRelu2:
        dispatch_mxfp8_kind<LinearEpilogue::ClampedRelu2>(x, tokens, weight, epilogue, workspace,
                                                          workspace_bytes, stream, path);
        return;
    case LinearEpilogue::AddBf16:
        dispatch_mxfp8_kind<LinearEpilogue::AddBf16>(x, tokens, weight, epilogue, workspace,
                                                     workspace_bytes, stream, path);
        return;
    }
    throw std::invalid_argument("linear_mxfp8: unknown epilogue");
}

void linear_mxfp8_prequantized(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                               std::int32_t tokens, const Mxfp8Weight& weight,
                               const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((weight.k & 63) != 0) {
        throw std::invalid_argument("linear_mxfp8_prequantized: k must be multiple of 64");
    }
    switch (epilogue.kind) {
    case LinearEpilogue::StoreBf16:
        launch_mxfp8_gemm(a_codes, a_scales, tokens, weight,
                          detail::EpilogueTraits<LinearEpilogue::StoreBf16>::make(epilogue, weight.n),
                          stream);
        return;
    case LinearEpilogue::StoreF32:
        launch_mxfp8_gemm(a_codes, a_scales, tokens, weight,
                          detail::EpilogueTraits<LinearEpilogue::StoreF32>::make(epilogue, weight.n),
                          stream);
        return;
    case LinearEpilogue::ClampedRelu2:
        launch_mxfp8_gemm(a_codes, a_scales, tokens, weight,
                          detail::EpilogueTraits<LinearEpilogue::ClampedRelu2>::make(epilogue, weight.n),
                          stream);
        return;
    case LinearEpilogue::AddBf16:
        launch_mxfp8_gemm(a_codes, a_scales, tokens, weight,
                          detail::EpilogueTraits<LinearEpilogue::AddBf16>::make(epilogue, weight.n),
                          stream);
        return;
    }
    throw std::invalid_argument("linear_mxfp8_prequantized: unknown epilogue");
}

void linear_mxfp4(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp4Weight& weight,
                  const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((weight.k & 31) != 0) {
        throw std::invalid_argument("linear_mxfp4: k must be multiple of 32");
    }
    switch (epilogue.kind) {
    case LinearEpilogue::StoreBf16:
        dispatch_mxfp4_kind<LinearEpilogue::StoreBf16>(x, tokens, weight, epilogue, stream);
        return;
    case LinearEpilogue::StoreF32:
        dispatch_mxfp4_kind<LinearEpilogue::StoreF32>(x, tokens, weight, epilogue, stream);
        return;
    case LinearEpilogue::ClampedRelu2:
        dispatch_mxfp4_kind<LinearEpilogue::ClampedRelu2>(x, tokens, weight, epilogue, stream);
        return;
    case LinearEpilogue::AddBf16:
        dispatch_mxfp4_kind<LinearEpilogue::AddBf16>(x, tokens, weight, epilogue, stream);
        return;
    }
    throw std::invalid_argument("linear_mxfp4: unknown epilogue");
}

}  // namespace chonkengine::kernels
