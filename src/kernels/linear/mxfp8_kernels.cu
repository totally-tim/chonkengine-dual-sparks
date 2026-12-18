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

__device__ __forceinline__ uint4 ld_mxfp8_u4(const void* p, std::uint64_t pol) {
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
// 2. Decode / small-batch OCP MXFP8 A16 GEMV (T <= 8).
//    PDL weight preload (first kb issued before pdl_wait()) + software-pipelined
//    next-kb weight fetch + dual-accumulator FMA ILP + coalesced 512B/warp bursts.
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

    pdl_trigger();

    const std::int32_t k_blocks = k >> 5;  // number of 32-element blocks
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();
    const int blk_in_warp       = lane >> 1;  // 0..15 (2 lanes share one 32-elem MXFP8 block)
    const int half              = lane & 1;   // 0: [0..15], 1: [16..31] -> 100% coalesced 512B/warp!
    const std::int32_t kb_step  = KSplit * 16;

    // Preload first K-tile weights & scales BEFORE pdl_wait() so DRAM fetch overlaps predecessor tail!
    std::int32_t kb_cur = k_slice * 16 + blk_in_warp;
    uint4 w_cur[RowsPerWarp];
    float sc_cur[RowsPerWarp];
    if (kb_cur < k_blocks) {
        const std::int64_t k_off0 = static_cast<std::int64_t>(kb_cur) * 32 + half * 16;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = row_base + r;
            if (row < n) {
                w_cur[r]  = ld_mxfp8_u4(codes + static_cast<std::int64_t>(row) * k + k_off0, pol);
                sc_cur[r] = mx::ue8m0_to_f32(scales[static_cast<std::int64_t>(row) * k_blocks + kb_cur]);
            } else {
                w_cur[r]  = make_uint4(0u, 0u, 0u, 0u);
                sc_cur[r] = 0.0f;
            }
        }
    }

    pdl_wait();
    x = pdl_coherent(x);

    float acc[RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
    }

    // Software-pipelined K-loop: issue next kb's weight loads before computing current kb's dots!
    for (std::int32_t kb = kb_cur; kb < k_blocks; kb += kb_step) {
        const std::int64_t k_off = static_cast<std::int64_t>(kb) * 32 + half * 16;
        const std::int32_t kb_nx = kb + kb_step;

        uint4 w_next[RowsPerWarp];
        float sc_next[RowsPerWarp];
        if (kb_nx < k_blocks) {
            const std::int64_t k_off_nx = static_cast<std::int64_t>(kb_nx) * 32 + half * 16;
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::int32_t row = row_base + r;
                if (row < n) {
                    w_next[r]  = ld_mxfp8_u4(codes + static_cast<std::int64_t>(row) * k + k_off_nx, pol);
                    sc_next[r] = mx::ue8m0_to_f32(scales[static_cast<std::int64_t>(row) * k_blocks + kb_nx]);
                } else {
                    w_next[r]  = make_uint4(0u, 0u, 0u, 0u);
                    sc_next[r] = 0.0f;
                }
            }
        }

        if constexpr (Tokens <= 4) {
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

                float dot0[Tokens], dot1[Tokens];
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    dot0[t] = 0.0f;
                    dot1[t] = 0.0f;
                }

                const std::uint16_t* h16 = reinterpret_cast<const std::uint16_t*>(&w_cur[r]);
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
                            dot0[t]         = fmaf(xf.x, wf.x, dot0[t]);
                            dot1[t]         = fmaf(xf.y, wf.y, dot1[t]);
                        }
                    }
                }

#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (FullTokens || t < live_tokens) {
                        acc[r][t] = fmaf(dot0[t] + dot1[t], sc_cur[r], acc[r][t]);
                    }
                }
            }
        } else {
            // For Tokens > 4 (e.g. T=8), stream x from L1 per token chunk of 4 to avoid register spills!
#pragma unroll
            for (int t0 = 0; t0 < Tokens; t0 += 4) {
                uint4 x_raw[4][2];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int t = t0 + c;
                    if (t < Tokens && (FullTokens || t < live_tokens)) {
                        const __nv_bfloat16* xp = x + static_cast<std::int64_t>(t) * k + k_off;
                        x_raw[c][0]             = *reinterpret_cast<const uint4*>(xp);
                        x_raw[c][1]             = *reinterpret_cast<const uint4*>(xp + 8);
                    }
                }
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    const std::int32_t row = row_base + r;
                    if (row >= n) continue;

                    float dot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float dot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const std::uint16_t* h16 = reinterpret_cast<const std::uint16_t*>(&w_cur[r]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const std::uint32_t f2 = mx::f16x2_from_e4m3x2(h16[j]);
                        const float2 wf        = __half22float2(*reinterpret_cast<const __half2*>(&f2));
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int t = t0 + c;
                            if (t < Tokens && (FullTokens || t < live_tokens)) {
                                const __nv_bfloat162* xp2 =
                                    reinterpret_cast<const __nv_bfloat162*>(&x_raw[c][j >> 2]);
                                const float2 xf = __bfloat1622float2(xp2[j & 3]);
                                dot0[c]         = fmaf(xf.x, wf.x, dot0[c]);
                                dot1[c]         = fmaf(xf.y, wf.y, dot1[c]);
                            }
                        }
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int t = t0 + c;
                        if (t < Tokens && (FullTokens || t < live_tokens)) {
                            acc[r][t] = fmaf(dot0[c] + dot1[c], sc_cur[r], acc[r][t]);
                        }
                    }
                }
            }
        }

        if (kb_nx < k_blocks) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                w_cur[r]  = w_next[r];
                sc_cur[r] = sc_next[r];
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
    // Choose KSplit so (K/32) is evenly divisible by KSplit*16 (zero idle K-tail warps!):
    //   K <= 1024 (e.g. gdp.wo TP=2 K=768):   KSplit=1, RowWarps=8, RowsPerWarp=2 (16 rows/CTA, 0 sync!)
    //   Large K with small N (e.g. N <= 512):  KSplit=4, RowWarps=2, RowsPerWarp=2 (4 rows/CTA)
    //   K == 2048/3072/6144 (exact mult 1024): KSplit=2, RowWarps=4, RowsPerWarp=2 (8 rows/CTA, 0 tail!)
    if (w.k <= 1024) {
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
// 3. Multi-stage cp.async + XOR-swizzled Blackwell OCP MXFP8 x MXFP8 Tensor Core GEMM.
//    - True non-blocking cp.async.cg.shared.global (hardware zero-fill on OOB) overlaps DRAM
//      weight/activation streaming with native mma.sync.aligned.m16n8k32.kind::mxf8f6f4.block_scale!
//    - Bank-conflict-free XOR swizzle on 16B chunks: swiz16(row, col) = col ^ (((row >> 1) & 3) << 4).
//    - Register-pipelined uint16_t scale loads (BM + BN <= kThreads -> <= 1 load/thread, 0 LDG->STS stall).
//    Instantiated for:
//      - T <= 16, N <= 4096:  BM=16,  BN=16,  1x2 warps (64t,  3-stage) -> 128..256 CTAs (0 idle SMs!)
//      - T <= 16, N >  4096:  BM=16,  BN=32,  1x4 warps (128t, 3-stage) -> 2x A reuse
//      - 17 <= T <= 32:       BM=32,  BN=64,  2x4 warps (256t, 3-stage)
//      - 33 <= T <= 256:      BM=64,  BN=128, 4x2 warps (256t, 3-stage)
//      - T > 256 (prefill):   BM=128, BN=128, 4x4 warps (512t, 2-stage) -> 32 warps/SM, 128 FLOPs/B!
// -----------------------------------------------------------------------------
__device__ __forceinline__ int mx_swiz16(int row, int byte_col) {
    return byte_col ^ (((row >> 1) & 3) << 4);
}

__device__ __forceinline__ void mx_cp_async16_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int src_sz   = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 ::"r"(dst), "l"(gmem), "r"(src_sz)
                 : "memory");
}

__device__ __forceinline__ void mx_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void mx_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

template <int BM, int BN, int WarpsM, int WarpsN, int Stages, class Output, bool UseNativeMx>
__global__ __launch_bounds__(WarpsM * WarpsN * 32, 2) void mxfp8_gemm_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_codes, const std::uint8_t* __restrict__ b_scales,
    std::int32_t M, std::int32_t N, std::int32_t K, Output output) {
    constexpr int BK       = 64;  // 2 x k32 block-scale MMA steps per K-tile
    constexpr int kBlocks  = BK / 32;  // 2
    constexpr int kThreads = WarpsM * WarpsN * 32;
    constexpr int kMTiles  = BM / (WarpsM * 16);
    constexpr int kNTiles  = BN / (WarpsN * 8);
    static_assert(BM % (WarpsM * 16) == 0 && BN % (WarpsN * 8) == 0);
    static_assert(BM + BN <= kThreads, "1 scale uint16 per thread requires BM + BN <= kThreads");
    static_assert(Stages == 2 || Stages == 3);

    int tile_n = static_cast<int>(blockIdx.x);
    int tile_m = static_cast<int>(blockIdx.y);
    if constexpr (BM >= 64) {
        // L2-friendly GroupN=4 swizzle: reuse each 512-row B weight slab (~1.57 MB) across ALL M
        // tiles so B is read from DRAM once instead of gridDim.y times on GB10's 24 MiB L2!
        constexpr int kGroupN  = 4;
        const int num_m        = static_cast<int>(gridDim.y);
        const int num_n        = static_cast<int>(gridDim.x);
        const int linear       = tile_m * num_n + tile_n;
        const int group_blocks = num_m * kGroupN;
        const int group_id_n   = linear / group_blocks;
        const int n_start      = group_id_n * kGroupN;
        const int group_w      = min(kGroupN, num_n - n_start);
        const int in_group     = linear - group_id_n * group_blocks;
        tile_m                 = in_group / group_w;
        tile_n                 = n_start + (in_group % group_w);
    }
    const int block_m = tile_m * BM;
    const int block_n = tile_n * BN;
    if (detail::head_tile_inactive(output, block_n, BN)) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp / WarpsN;
    const int warp_n   = warp % WarpsN;
    const int group_id = lane >> 2;   // 0..7
    const int thr_in_g = lane & 3;    // 0..3

    __shared__ alignas(16) std::uint8_t sA[Stages][BM][BK];
    __shared__ alignas(16) std::uint8_t sB[Stages][BN][BK];
    __shared__ alignas(4) std::uint8_t sSA[Stages][BM][kBlocks];
    __shared__ alignas(4) std::uint8_t sSB[Stages][BN][kBlocks];

    float acc[kMTiles][kNTiles][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;
        }
    }

    const std::int32_t k_blocks_total = K >> 5;
    const std::int32_t num_k          = K >> 6;  // K / 64

    auto issue_cp_ab = [&](std::int32_t k0, int st) {
#pragma unroll
        for (int i = tid; i < BM * 4; i += kThreads) {
            const int lr   = i >> 2;
            const int lc   = (i & 3) * 16;
            const int gm   = block_m + lr;
            const bool ok  = (gm < M);
            const void* gp = ok ? (a_codes + static_cast<std::int64_t>(gm) * K + k0 + lc) : a_codes;
            mx_cp_async16_zfill(&sA[st][lr][mx_swiz16(lr, lc)], gp, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += kThreads) {
            const int lr   = i >> 2;
            const int lc   = (i & 3) * 16;
            const int gn   = block_n + lr;
            const bool ok  = (gn < N);
            const void* gp = ok ? (b_codes + static_cast<std::int64_t>(gn) * K + k0 + lc) : b_codes;
            mx_cp_async16_zfill(&sB[st][lr][mx_swiz16(lr, lc)], gp, ok);
        }
        mx_cp_async_commit();
    };

    // Scale ownership: tid in [0, BM) owns row tid of sSA; tid in [BM, BM+BN) owns row (tid-BM) of sSB.
    const bool owns_sa  = (tid < BM);
    const bool owns_sb  = (tid >= BM && tid < BM + BN);
    const int s_row_gm  = block_m + tid;
    const int s_row_gn  = block_n + (tid - BM);
    const bool sa_valid = owns_sa && (s_row_gm < M);
    const bool sb_valid = owns_sb && (s_row_gn < N);

    auto ld_scale_reg = [&](std::int32_t k0) -> std::uint16_t {
        const std::int32_t kb0 = k0 >> 5;
        if (sa_valid) {
            return *reinterpret_cast<const std::uint16_t*>(
                a_scales + static_cast<std::int64_t>(s_row_gm) * k_blocks_total + kb0);
        }
        if (sb_valid) {
            return *reinterpret_cast<const std::uint16_t*>(
                b_scales + static_cast<std::int64_t>(s_row_gn) * k_blocks_total + kb0);
        }
        return 0u;
    };

    auto st_scale_reg = [&](int st, std::uint16_t val) {
        if (owns_sa) {
            *reinterpret_cast<std::uint16_t*>(&sSA[st][tid][0]) = val;
        } else if (owns_sb) {
            *reinterpret_cast<std::uint16_t*>(&sSB[st][tid - BM][0]) = val;
        }
    };

    auto compute_stage = [&](int stage) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 32;
            const int c0    = k_sub + thr_in_g * 4;
            const int c1    = k_sub + 16 + thr_in_g * 4;

            std::uint32_t a_reg[kMTiles][4];
            std::uint32_t sfa_reg[kMTiles];
            float sa0_ref[kMTiles], sa1_ref[kMTiles];
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                const int row0 = (warp_m * kMTiles + mt) * 16 + group_id;
                const int row1 = row0 + 8;
                a_reg[mt][0]   = *reinterpret_cast<const std::uint32_t*>(&sA[stage][row0][mx_swiz16(row0, c0)]);
                a_reg[mt][1]   = *reinterpret_cast<const std::uint32_t*>(&sA[stage][row1][mx_swiz16(row1, c0)]);
                a_reg[mt][2]   = *reinterpret_cast<const std::uint32_t*>(&sA[stage][row0][mx_swiz16(row0, c1)]);
                a_reg[mt][3]   = *reinterpret_cast<const std::uint32_t*>(&sA[stage][row1][mx_swiz16(row1, c1)]);
                if constexpr (UseNativeMx) {
                    sfa_reg[mt] = static_cast<std::uint32_t>(sSA[stage][(thr_in_g & 1) ? row1 : row0][ks]);
                } else {
                    sa0_ref[mt] = mx::ue8m0_to_f32(sSA[stage][row0][ks]);
                    sa1_ref[mt] = mx::ue8m0_to_f32(sSA[stage][row1][ks]);
                }
            }

#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                const int nb_base      = (warp_n * kNTiles + nt) * 8;
                const int nb_row       = nb_base + group_id;
                const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&sB[stage][nb_row][mx_swiz16(nb_row, c0)]);
                const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&sB[stage][nb_row][mx_swiz16(nb_row, c1)]);
                if constexpr (UseNativeMx) {
                    const std::uint32_t sf_b = static_cast<std::uint32_t>(sSB[stage][nb_row][ks]);
#pragma unroll
                    for (int mt = 0; mt < kMTiles; ++mt) {
                        mx::mma_mxfp8_mxfp8_m16n8k32(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3], b0, b1,
                            sfa_reg[mt], sf_b);
                    }
                } else {
                    const float sb0 = mx::ue8m0_to_f32(sSB[stage][nb_base + thr_in_g * 2][ks]);
                    const float sb1 = mx::ue8m0_to_f32(sSB[stage][nb_base + thr_in_g * 2 + 1][ks]);
#pragma unroll
                    for (int mt = 0; mt < kMTiles; ++mt) {
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                            : "r"(a_reg[mt][0]), "r"(a_reg[mt][1]), "r"(a_reg[mt][2]),
                              "r"(a_reg[mt][3]), "r"(b0), "r"(b1));
                        acc[mt][nt][0] = fmaf(d0, sa0_ref[mt] * sb0, acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(d1, sa0_ref[mt] * sb1, acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(d2, sa1_ref[mt] * sb0, acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(d3, sa1_ref[mt] * sb1, acc[mt][nt][3]);
                    }
                }
            }
        }
    };

    if constexpr (Stages == 3) {
        // Prologue: issue stage 0 and stage 1 cp.async, load stage 0 scales into SMEM,
        // and prefetch stage 1 scales into register!
        issue_cp_ab(0, 0);
        const std::uint16_t s0 = ld_scale_reg(0);
        std::uint16_t s_pend   = 0u;
        if (num_k > 1) {
            issue_cp_ab(BK, 1);
            s_pend = ld_scale_reg(BK);
        }
        st_scale_reg(0, s0);
        if (num_k > 1) mx_cp_async_wait<1>();
        else           mx_cp_async_wait<0>();
        __syncthreads();

        int stage = 0;
        for (std::int32_t k_idx = 0; k_idx < num_k; ++k_idx) {
            const std::int32_t fetch_idx = k_idx + 2;
            const int next_stage         = (stage == 2) ? 0 : (stage + 1);
            const int fetch_stage        = (next_stage == 2) ? 0 : (next_stage + 1);
            if (fetch_idx < num_k) {
                issue_cp_ab(fetch_idx * BK, fetch_stage);
            }

            compute_stage(stage);

            if (k_idx + 1 < num_k) {
                st_scale_reg(next_stage, s_pend);
                if (fetch_idx < num_k) {
                    s_pend = ld_scale_reg(fetch_idx * BK);
                    mx_cp_async_wait<1>();
                } else {
                    mx_cp_async_wait<0>();
                }
                __syncthreads();
                stage = next_stage;
            }
        }
    } else {
        // 2-stage pipeline (used for BM=128, BN=128): overlaps next K-tile cp.async + scale load
        // completely behind all 16 QMMA.SF instructions per warp!
        issue_cp_ab(0, 0);
        const std::uint16_t s0 = ld_scale_reg(0);
        st_scale_reg(0, s0);
        mx_cp_async_wait<0>();
        __syncthreads();

        int stage = 0;
        for (std::int32_t k_idx = 0; k_idx < num_k; ++k_idx) {
            const bool has_next    = (k_idx + 1 < num_k);
            const int next_stage   = stage ^ 1;
            std::uint16_t s_next   = 0u;
            if (has_next) {
                issue_cp_ab((k_idx + 1) * BK, next_stage);
                s_next = ld_scale_reg((k_idx + 1) * BK);
            }

            compute_stage(stage);

            if (has_next) {
                st_scale_reg(next_stage, s_next);
                mx_cp_async_wait<0>();
                __syncthreads();
                stage = next_stage;
            }
        }
    }

    // Store outputs through epilogue.
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int out_m0 = block_m + (warp_m * kMTiles + mt) * 16 + group_id;
        const int out_m1 = out_m0 + 8;
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int out_n0 = block_n + (warp_n * kNTiles + nt) * 8 + thr_in_g * 2;
            const int out_n1 = out_n0 + 1;
            if (out_m0 < M) {
                if (out_n0 < N) output.store(out_n0, out_m0, acc[mt][nt][0]);
                if (out_n1 < N) output.store(out_n1, out_m0, acc[mt][nt][1]);
            }
            if (out_m1 < M) {
                if (out_n0 < N) output.store(out_n0, out_m1, acc[mt][nt][2]);
                if (out_n1 < N) output.store(out_n1, out_m1, acc[mt][nt][3]);
            }
        }
    }
}

template <int BM, int BN, int WarpsM, int WarpsN, int Stages, class Output>
void launch_mxfp8_gemm_cfg(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                           std::int32_t tokens, const Mxfp8Weight& w, Output output,
                           cudaStream_t stream) {
    const dim3 grid(div_up(w.n, BN), div_up(tokens, BM));
    const dim3 block(WarpsM * WarpsN * 32);
    if (mxfp8_use_ref_mma()) {
        mxfp8_gemm_kernel<BM, BN, WarpsM, WarpsN, Stages, Output, false><<<grid, block, 0, stream>>>(
            a_codes, a_scales, w.codes, w.scales, tokens, w.n, w.k, output);
    } else {
        mxfp8_gemm_kernel<BM, BN, WarpsM, WarpsN, Stages, Output, true><<<grid, block, 0, stream>>>(
            a_codes, a_scales, w.codes, w.scales, tokens, w.n, w.k, output);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class Output>
void launch_mxfp8_gemm(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                       std::int32_t tokens, const Mxfp8Weight& w, Output output,
                       cudaStream_t stream) {
    if (tokens <= 16) {
        if (w.n <= 4096) {
            launch_mxfp8_gemm_cfg<16, 16, 1, 2, 3>(a_codes, a_scales, tokens, w, output, stream);
        } else {
            launch_mxfp8_gemm_cfg<16, 32, 1, 4, 3>(a_codes, a_scales, tokens, w, output, stream);
        }
    } else if (tokens <= 32) {
        launch_mxfp8_gemm_cfg<32, 64, 2, 4, 3>(a_codes, a_scales, tokens, w, output, stream);
    } else if (tokens <= 256) {
        launch_mxfp8_gemm_cfg<64, 128, 4, 2, 3>(a_codes, a_scales, tokens, w, output, stream);
    } else {
        launch_mxfp8_gemm_cfg<128, 128, 4, 4, 2>(a_codes, a_scales, tokens, w, output, stream);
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

}  // namespace chonkengine::kernels
