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
    case LinearEpilogue::AddBf16:      return "AddBf16";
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
    const int cta_row_base = static_cast<int>(blockIdx.x) * RowWarps * RowsPerWarp;
    if (detail::head_tile_inactive(output, cta_row_base, RowWarps * RowsPerWarp)) return;
    const int row_base = cta_row_base + row_warp * RowsPerWarp;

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

        if constexpr (Tokens == 1) {
            // Unpack x[16] from BF16 -> FP32 ONCE outside the RowsPerWarp loop (2x fewer unpacks!).
            const __nv_bfloat16* xp  = x + k_off;
            const uint4 xr0          = *reinterpret_cast<const uint4*>(xp);
            const uint4 xr1          = *reinterpret_cast<const uint4*>(xp + 8);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xr0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xr1);
            float2 xf[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                xf[j]     = __bfloat1622float2(p0[j]);
                xf[j + 4] = __bfloat1622float2(p1[j]);
            }

#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::int32_t row = row_base + r;
                if (row >= n) continue;

                float dot0 = 0.0f, dot1 = 0.0f;
                const std::uint16_t* h16 = reinterpret_cast<const std::uint16_t*>(&w_cur[r]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const std::uint32_t f2 = mx::f16x2_from_e4m3x2(h16[j]);
                    const float2 wf        = __half22float2(*reinterpret_cast<const __half2*>(&f2));
                    dot0                   = fmaf(xf[j].x, wf.x, dot0);
                    dot1                   = fmaf(xf[j].y, wf.y, dot1);
                }
                acc[r][0] = fmaf(dot0 + dot1, sc_cur[r], acc[r][0]);
            }
        } else if constexpr (Tokens <= 4) {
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
    } else if (w.n <= 4096) {
        // 128 threads (4 rows/CTA, KSplit=2): 512 CTAs for shared_w1 (N=2048) eliminates 67% GB10 wave tail!
        launch_mxfp8_gemv_cfg<Tokens, 2, 2, 2>(x, tokens, w, output, stream);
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

            std::uint32_t a_reg[kMTiles][4];
            std::uint32_t sfa_reg[kMTiles];
            float sa0_ref[kMTiles], sa1_ref[kMTiles];
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                const int m_base = (warp_m * kMTiles + mt) * 16;
                const int row0   = m_base + group_id;
                const int row1   = row0 + 8;
                const int a_r    = m_base + (lane & 15);
                const int a_c    = k_sub + (lane >> 4) * 16;
                ldmatrix_x4(a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                            smem_addr(&sA[stage][a_r][mx_swiz16(a_r, a_c)]));
                if constexpr (UseNativeMx) {
                    sfa_reg[mt] = static_cast<std::uint32_t>(sSA[stage][(thr_in_g & 1) ? row1 : row0][ks]);
                } else {
                    sa0_ref[mt] = mx::ue8m0_to_f32(sSA[stage][row0][ks]);
                    sa1_ref[mt] = mx::ue8m0_to_f32(sSA[stage][row1][ks]);
                }
            }

            if constexpr (kNTiles % 2 == 0) {
#pragma unroll
                for (int nt = 0; nt < kNTiles; nt += 2) {
                    const int nb0 = (warp_n * kNTiles + nt) * 8;
                    const int b_r = nb0 + (lane & 7) + ((lane >> 4) * 8);
                    const int b_c = k_sub + (((lane >> 3) & 1) * 16);
                    std::uint32_t b_reg[2][2];
                    ldmatrix_x4(b_reg[0][0], b_reg[0][1], b_reg[1][0], b_reg[1][1],
                                smem_addr(&sB[stage][b_r][mx_swiz16(b_r, b_c)]));
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int nb_base = nb0 + sub * 8;
                        const int nb_row  = nb_base + group_id;
                        if constexpr (UseNativeMx) {
                            const std::uint32_t sf_b = static_cast<std::uint32_t>(sSB[stage][nb_row][ks]);
#pragma unroll
                            for (int mt = 0; mt < kMTiles; ++mt) {
                                mx::mma_mxfp8_mxfp8_m16n8k32(
                                    acc[mt][nt + sub][0], acc[mt][nt + sub][1],
                                    acc[mt][nt + sub][2], acc[mt][nt + sub][3],
                                    a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                                    b_reg[sub][0], b_reg[sub][1], sfa_reg[mt], sf_b);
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
                                      "r"(a_reg[mt][3]), "r"(b_reg[sub][0]), "r"(b_reg[sub][1]));
                                acc[mt][nt + sub][0] = fmaf(d0, sa0_ref[mt] * sb0, acc[mt][nt + sub][0]);
                                acc[mt][nt + sub][1] = fmaf(d1, sa0_ref[mt] * sb1, acc[mt][nt + sub][1]);
                                acc[mt][nt + sub][2] = fmaf(d2, sa1_ref[mt] * sb0, acc[mt][nt + sub][2]);
                                acc[mt][nt + sub][3] = fmaf(d3, sa1_ref[mt] * sb1, acc[mt][nt + sub][3]);
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    const int nb_base = (warp_n * kNTiles + nt) * 8;
                    const int nb_row  = nb_base + group_id;
                    const int b_r     = nb_base + (lane & 7);
                    const int b_c     = k_sub + (((lane >> 3) & 1) * 16);
                    std::uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, smem_addr(&sB[stage][b_r][mx_swiz16(b_r, b_c)]));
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

// -----------------------------------------------------------------------------
// 3B. Hybrid SMEM-sA + direct-load register-B MXFP8 Tensor Core GEMM (T <= 32):
//     Cooperative double-buffered XOR-swizzled sA (2-4 KiB, 4x less L2 A-traffic,
//     ldmatrix_x4) + zero B-SMEM cp.async (100% coalesced 512B/warp direct weight
//     bursts via 80B bank-conflict-free warp SMEM straight into mma.m16n8k32!).
// -----------------------------------------------------------------------------
template <int MTiles, int RowWarps, int KSplit, class Output>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void mxfp8_gemm_small_m_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_codes, const std::uint8_t* __restrict__ b_scales,
    std::int32_t M, std::int32_t N, std::int32_t K, Output output) {
    constexpr int kWarps   = RowWarps * KSplit;
    constexpr int kBM      = MTiles * 16;
    constexpr int kStrideB = 80;
    static_assert(kBM <= RowWarps * 32, "cooperative sSA load requires kBM <= RowWarps * 32");
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int row_warp     = warp / KSplit;
    const int k_slice      = warp % KSplit;
    const int tid_in_ks    = row_warp * 32 + lane;
    const int group_id     = lane >> 2;
    const int thr_in_g     = lane & 3;

    // Uniform CTA-level HeadTiles skip so __syncthreads() is 100% deadlock-free!
    const int cta_n_base = static_cast<int>(blockIdx.x) * RowWarps * 8;
    if (detail::head_tile_inactive(output, cta_n_base, RowWarps * 8)) return;
    const int n_base = cta_n_base + row_warp * 8;

    pdl_trigger();

    const int b_row             = n_base + group_id;
    const bool b_valid          = (b_row < N);
    const std::int32_t k_blocks = K >> 5;
    const std::int32_t k_step   = KSplit * 64;
    const std::int32_t num_iter = (K + k_step - 1) / k_step;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();

    const std::uint8_t* b_row_ptr = b_valid ? (b_codes + static_cast<std::int64_t>(b_row) * K) : b_codes;
    const std::uint8_t* bs_ptr    = b_valid ? (b_scales + static_cast<std::int64_t>(b_row) * k_blocks) : b_scales;

    const std::int32_t k0_init = k_slice * 64;
    uint4 b_cur                = make_uint4(0u, 0u, 0u, 0u);
    std::uint16_t sb_cur       = 0u;
    if (b_valid && k0_init < K) {
        b_cur = ld_mxfp8_u4(b_row_ptr + k0_init + thr_in_g * 16, pol);
        if (thr_in_g == 0) {
            sb_cur = *reinterpret_cast<const std::uint16_t*>(bs_ptr + (k0_init >> 5));
        }
    }

    pdl_wait();
    a_codes  = pdl_coherent(a_codes);
    a_scales = pdl_coherent(a_scales);

    union SmemSmallM {
        struct {
            alignas(16) std::uint8_t sB[kWarps][8 * kStrideB];
            alignas(16) std::uint8_t sA[2][KSplit][kBM][64];
            alignas(4) std::uint8_t sSA[2][KSplit][kBM][2];
        } k;
        float red[RowWarps][MTiles][16][8];
    };
    __shared__ SmemSmallM smem;
    std::uint8_t* my_sB = &smem.k.sB[warp][0];

    auto load_sa = [&](int buf, std::int32_t k0) {
        const bool k_ok = (k0 < K);
#pragma unroll
        for (int i = tid_in_ks; i < kBM * 4; i += RowWarps * 32) {
            const int r   = i >> 2;
            const int c   = (i & 3) * 16;
            const uint4 v = (k_ok && r < M)
                                ? *reinterpret_cast<const uint4*>(
                                      a_codes + static_cast<std::int64_t>(r) * K + k0 + c)
                                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.k.sA[buf][k_slice][r][mx_swiz16(r, c)]) = v;
        }
        if (tid_in_ks < kBM) {
            const std::uint16_t sv = (k_ok && tid_in_ks < M)
                                         ? *reinterpret_cast<const std::uint16_t*>(
                                               a_scales + static_cast<std::int64_t>(tid_in_ks) * k_blocks + (k0 >> 5))
                                         : 0u;
            *reinterpret_cast<std::uint16_t*>(&smem.k.sSA[buf][k_slice][tid_in_ks][0]) = sv;
        }
    };

    load_sa(0, k0_init);
    __syncthreads();

    float acc[MTiles][4];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }

    int buf = 0;
    for (std::int32_t it = 0; it < num_iter; ++it) {
        const std::int32_t k0   = it * k_step + k0_init;
        const std::int32_t k_nx = k0 + k_step;
        const bool has_next_it  = (it + 1 < num_iter);

        *reinterpret_cast<uint4*>(my_sB + group_id * kStrideB + thr_in_g * 16) = b_cur;
        __syncwarp();

        uint4 b_next          = make_uint4(0u, 0u, 0u, 0u);
        std::uint16_t sb_next = 0u;
        if (b_valid && k_nx < K) {
            b_next = ld_mxfp8_u4(b_row_ptr + k_nx + thr_in_g * 16, pol);
            if (thr_in_g == 0) {
                sb_next = *reinterpret_cast<const std::uint16_t*>(bs_ptr + (k_nx >> 5));
            }
        }
        if (has_next_it) {
            load_sa(buf ^ 1, k_nx);
        }

        if (k0 < K) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_sub = ks * 32;
                const std::uint32_t b0 =
                    *reinterpret_cast<const std::uint32_t*>(my_sB + group_id * kStrideB + k_sub + thr_in_g * 4);
                const std::uint32_t b1 =
                    *reinterpret_cast<const std::uint32_t*>(my_sB + group_id * kStrideB + k_sub + 16 + thr_in_g * 4);
                const std::uint32_t sfb = (ks == 0) ? (sb_cur & 0xFFu) : (sb_cur >> 8);

#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
                    const int m_base = mt * 16;
                    const int a_r    = m_base + (lane & 15);
                    const int a_c    = k_sub + (lane >> 4) * 16;
                    std::uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_addr(&smem.k.sA[buf][k_slice][a_r][mx_swiz16(a_r, a_c)]));
                    const int sf_row        = m_base + group_id + ((thr_in_g & 1) ? 8 : 0);
                    const std::uint32_t sfa = static_cast<std::uint32_t>(smem.k.sSA[buf][k_slice][sf_row][ks]);
                    mx::mma_mxfp8_mxfp8_m16n8k32(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                                 a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        }
        b_cur  = b_next;
        sb_cur = sb_next;
        if (has_next_it) {
            __syncthreads();
            buf ^= 1;
        }
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            const int m0 = mt * 16 + group_id;
            const int m1 = m0 + 8;
            const int n0 = n_base + thr_in_g * 2;
            const int n1 = n0 + 1;
            if (m0 < M) {
                if (n0 < N) output.store(n0, m0, acc[mt][0]);
                if (n1 < N) output.store(n1, m0, acc[mt][1]);
            }
            if (m1 < M) {
                if (n0 < N) output.store(n0, m1, acc[mt][2]);
                if (n1 < N) output.store(n1, m1, acc[mt][3]);
            }
        }
    } else {
        __syncthreads();
        if (k_slice == 1) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                smem.red[row_warp][mt][group_id][thr_in_g * 2]         = acc[mt][0];
                smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1]     = acc[mt][1];
                smem.red[row_warp][mt][group_id + 8][thr_in_g * 2]     = acc[mt][2];
                smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (k_slice == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m0 = mt * 16 + group_id;
                const int m1 = m0 + 8;
                const int n0 = n_base + thr_in_g * 2;
                const int n1 = n0 + 1;
                if (m0 < M) {
                    if (n0 < N) output.store(n0, m0, acc[mt][0] + smem.red[row_warp][mt][group_id][thr_in_g * 2]);
                    if (n1 < N) output.store(n1, m0, acc[mt][1] + smem.red[row_warp][mt][group_id][thr_in_g * 2 + 1]);
                }
                if (m1 < M) {
                    if (n0 < N) output.store(n0, m1, acc[mt][2] + smem.red[row_warp][mt][group_id + 8][thr_in_g * 2]);
                    if (n1 < N) output.store(n1, m1, acc[mt][3] + smem.red[row_warp][mt][group_id + 8][thr_in_g * 2 + 1]);
                }
            }
        }
    }
}

template <int MTiles, class Output>
void launch_mxfp8_small_m(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                          std::int32_t tokens, const Mxfp8Weight& w, Output output,
                          cudaStream_t stream) {
    if (w.k <= 1024) {
        const int blocks = div_up(w.n, 64);
        CUDA_CHECK(pdl_launch(mxfp8_gemm_small_m_kernel<MTiles, 8, 1, Output>, dim3(blocks),
                              dim3(256), 0, stream, a_codes, a_scales, w.codes, w.scales, tokens,
                              w.n, w.k, output));
    } else if (w.n <= 4096) {
        // 128 threads (16 N-rows/CTA, KSplit=2): 128 CTAs for shared_w1, 192 CTAs for shared_w2!
        const int blocks = div_up(w.n, 16);
        CUDA_CHECK(pdl_launch(mxfp8_gemm_small_m_kernel<MTiles, 2, 2, Output>, dim3(blocks),
                              dim3(128), 0, stream, a_codes, a_scales, w.codes, w.scales, tokens,
                              w.n, w.k, output));
    } else {
        const int blocks = div_up(w.n, 32);
        CUDA_CHECK(pdl_launch(mxfp8_gemm_small_m_kernel<MTiles, 4, 2, Output>, dim3(blocks),
                              dim3(256), 0, stream, a_codes, a_scales, w.codes, w.scales, tokens,
                              w.n, w.k, output));
    }
}

template <class Output>
void launch_mxfp8_gemm(const std::uint8_t* a_codes, const std::uint8_t* a_scales,
                       std::int32_t tokens, const Mxfp8Weight& w, Output output,
                       cudaStream_t stream) {
    if (!mxfp8_use_ref_mma() && tokens <= 16) {
        launch_mxfp8_small_m<1>(a_codes, a_scales, tokens, w, output, stream);
        return;
    }
    if (!mxfp8_use_ref_mma() && tokens <= 32 && w.n > 4096) {
        launch_mxfp8_small_m<2>(a_codes, a_scales, tokens, w, output, stream);
        return;
    }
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


// -----------------------------------------------------------------------------
// 4. Low-bit A16 GEMV for narrow decode steps (NVFP4 and Q6 share the kernel).
//    One lane reads 32 consecutive weights, so a warp iteration streams 1024 columns of one row.
//    A format supplies the block load, its two block-16 scales and an exact FP32 decode of 8 weights.
// -----------------------------------------------------------------------------
struct Nvfp4Format {
    using Weight = Nvfp4Weight;
    struct Block {
        uint4 codes;
    };

    __device__ __forceinline__ static Block load(const Weight& w, std::int32_t row, std::int32_t kb,
                                                 std::uint64_t pol) {
        return {ld_mxfp8_u4(w.codes + static_cast<std::int64_t>(row) * (w.k >> 1) + kb * 16, pol)};
    }
    __device__ __forceinline__ static float2 scales(const Weight& w, std::int32_t row,
                                                    std::int32_t kb) {
        const std::uint32_t f = mx::f16x2_from_e4m3x2(__ldg(reinterpret_cast<const std::uint16_t*>(
            w.scales + static_cast<std::int64_t>(row) * (w.k >> 4) + kb * 2)));
        return __half22float2(*reinterpret_cast<const __half2*>(&f));
    }
    __device__ __forceinline__ static void decode8(const Block& b, int g, float2 (&out)[4]) {
        const std::uint32_t words[4] = {b.codes.x, b.codes.y, b.codes.z, b.codes.w};
        std::uint32_t f[4];
        mx::f16x2_from_e2m1x8(words[g], f);
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = __half22float2(*reinterpret_cast<const __half2*>(&f[j]));
    }
};

// Block-32 symmetric INT6. Format from nemochonk-nano-95b-dgx-spark, see NOTICE.
struct Q6Format {
    using Weight = Q6Weight;
    struct Block {
        uint4 lo;
        uint2 hi;
    };

    __device__ __forceinline__ static Block load(const Weight& w, std::int32_t row, std::int32_t kb,
                                                 std::uint64_t pol) {
        Block b;
        b.lo = ld_mxfp8_u4(w.lo4 + static_cast<std::int64_t>(row) * (w.k >> 1) + kb * 16, pol);
        const std::uint8_t* hp = w.hi2 + static_cast<std::int64_t>(row) * (w.k >> 2) + kb * 8;
        if constexpr (l2::hinted<l2::Evict::first>) {
            asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
                         : "=r"(b.hi.x), "=r"(b.hi.y)
                         : "l"(hp), "l"(pol));
        } else {
            asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                         : "=r"(b.hi.x), "=r"(b.hi.y)
                         : "l"(hp));
        }
        return b;
    }
    __device__ __forceinline__ static float2 scales(const Weight& w, std::int32_t row,
                                                    std::int32_t kb) {
        const std::uint32_t f = mx::f16x2_from_e4m3x2(
            __ldg(w.scales + static_cast<std::int64_t>(row) * (w.k >> 5) + kb));
        const float s = __half22float2(*reinterpret_cast<const __half2*>(&f)).x;
        return make_float2(s, s);
    }
    __device__ __forceinline__ static void decode8(const Block& b, int g, float2 (&out)[4]) {
        const std::uint32_t words[4] = {b.lo.x, b.lo.y, b.lo.z, b.lo.w};
        const std::uint32_t lo       = words[g];
        const std::uint32_t hi       = (g < 2 ? b.hi.x : b.hi.y) >> ((g & 1) * 16);
        // OR-ing the 6-bit code into the mantissa of 2^23 converts it exactly with one FP32 add.
        const auto value = [&](int i) {
            const std::uint32_t u = ((lo >> (i * 4)) & 0xFu) | (((hi >> (i * 2)) & 0x3u) << 4);
            return __uint_as_float(0x4B000000u | u) - 8388640.0f;  // 2^23 + 32
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = make_float2(value(2 * j), value(2 * j + 1));
    }
};

__device__ __forceinline__ uint2 ld_evict_first_u2(const void* p, std::uint64_t pol) {
    uint2 v;
    if constexpr (l2::hinted<l2::Evict::first>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(p));
    }
    return v;
}

__device__ __forceinline__ std::uint32_t ld_evict_first_u1(const void* p, std::uint64_t pol) {
    std::uint32_t v;
    if constexpr (l2::hinted<l2::Evict::first>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
                     : "=r"(v)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                     : "=r"(v)
                     : "l"(p));
    }
    return v;
}

// Pure-ALU bijective deadzone hi3+lo3 decoder (zero memory LUT / zero spills):
//   hi3 = 0: [-3..+3]   (coarse  0.0)
//   hi3 = 1: [+4..+11]  (coarse +7.5)
//   hi3 = 2: [+12..+19] (coarse +15.5)
//   hi3 = 3: [+20..+27] (coarse +23.5)
//   hi3 = 4: [+28..+35] (coarse +31.5)
//   hi3 = 5: [-11..-4]  (coarse -7.5)
//   hi3 = 6: [-19..-12] (coarse -15.5)
//   hi3 = 7: [-27..-20] (coarse -23.5)
__device__ __forceinline__ std::uint32_t q6_split_hi3_base_u32(std::uint32_t h3) {
    // Returns (base + 32) in [5..60] so adding l3 in [0..7] stays in [5..67] for mantissa-OR FP32.
    return (h3 == 0u) ? 29u : ((h3 <= 4u) ? (h3 * 8u + 28u) : (61u - h3 * 8u));
}

__device__ __forceinline__ float q6_split_hi3_coarse_2x(std::uint32_t h3) {
    // Returns 2.0f * coarse_val in {-47, -31, -15, 0, +15, +31, +47, +63} with zero I2F/branches.
    const std::uint32_t c = (h3 == 0u) ? 64u : ((h3 <= 4u) ? (h3 * 16u + 63u) : (129u - h3 * 16u));
    return __uint_as_float(0x4B000000u | c) - 8388672.0f;  // 2^23 + 64
}

// Full exact 6-bit split-plane format (reads both hi3 and lo3).
struct Q6SplitFormat {
    using Weight = Q6SplitWeight;
    struct Block {
        uint2 hi_lo2;
        std::uint32_t hi_b2;
        uint2 lo_lo2;
        std::uint32_t lo_b2;
    };

    __device__ __forceinline__ static Block load(const Weight& w, std::int32_t row, std::int32_t kb,
                                                 std::uint64_t pol) {
        const std::int64_t row64 = row;
        const std::int64_t off2  = row64 * (w.k >> 2) + static_cast<std::int64_t>(kb) * 8;
        const std::int64_t off1  = row64 * (w.k >> 3) + static_cast<std::int64_t>(kb) * 4;
        Block b;
        b.hi_lo2 = ld_evict_first_u2(w.hi3_lo2 + off2, pol);
        b.hi_b2  = ld_evict_first_u1(w.hi3_b2 + off1, pol);
        b.lo_lo2 = ld_evict_first_u2(w.lo3_lo2 + off2, pol);
        b.lo_b2  = ld_evict_first_u1(w.lo3_b2 + off1, pol);
        return b;
    }
    __device__ __forceinline__ static float2 scales(const Weight& w, std::int32_t row,
                                                    std::int32_t kb) {
        const std::uint32_t f = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(
            __ldg(w.scales + static_cast<std::int64_t>(row) * (w.k >> 5) + kb)));
        const float s = __half22float2(*reinterpret_cast<const __half2*>(&f)).x;
        return make_float2(s, s);
    }
    __device__ __forceinline__ static void decode8(const Block& b, int g, float2 (&out)[4]) {
        const std::uint32_t h_lo2 = ((g < 2 ? b.hi_lo2.x : b.hi_lo2.y) >> ((g & 1) * 16));
        const std::uint32_t h_b2  = b.hi_b2 >> (g * 8);
        const std::uint32_t l_lo2 = ((g < 2 ? b.lo_lo2.x : b.lo_lo2.y) >> ((g & 1) * 16));
        const std::uint32_t l_b2  = b.lo_b2 >> (g * 8);
        const auto value = [&](int i) {
            const std::uint32_t h3 = ((h_lo2 >> (i * 2)) & 3u) | (((h_b2 >> i) & 1u) << 2);
            const std::uint32_t l3 = ((l_lo2 >> (i * 2)) & 3u) | (((l_b2 >> i) & 1u) << 2);
            const std::uint32_t u  = q6_split_hi3_base_u32(h3) + l3;
            return __uint_as_float(0x4B000000u | u) - 8388640.0f;
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = make_float2(value(2 * j), value(2 * j + 1));
    }
};

// Coarse 3-bit deadzone plane only (Stage 1: zero lo3 reads -> 3.25 bits/wt total!).
struct Q6SplitCoarseFormat {
    using Weight = Q6SplitWeight;
    struct Block {
        uint2 hi_lo2;
        std::uint32_t hi_b2;
    };

    __device__ __forceinline__ static Block load(const Weight& w, std::int32_t row, std::int32_t kb,
                                                 std::uint64_t pol) {
        const std::int64_t row64 = row;
        Block b;
        b.hi_lo2 = ld_evict_first_u2(w.hi3_lo2 + row64 * (w.k >> 2) + static_cast<std::int64_t>(kb) * 8, pol);
        b.hi_b2  = ld_evict_first_u1(w.hi3_b2 + row64 * (w.k >> 3) + static_cast<std::int64_t>(kb) * 4, pol);
        return b;
    }
    __device__ __forceinline__ static float2 scales(const Weight& w, std::int32_t row,
                                                    std::int32_t kb) {
        return Q6SplitFormat::scales(w, row, kb);
    }
    __device__ __forceinline__ static void decode8_2x(const Block& b, int g, float2 (&out)[4]) {
        const std::uint32_t h_lo2 = ((g < 2 ? b.hi_lo2.x : b.hi_lo2.y) >> ((g & 1) * 16));
        const std::uint32_t h_b2  = b.hi_b2 >> (g * 8);
        const auto value = [&](int i) {
            const std::uint32_t h3 = ((h_lo2 >> (i * 2)) & 3u) | (((h_b2 >> i) & 1u) << 2);
            return q6_split_hi3_coarse_2x(h3);
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = make_float2(value(2 * j), value(2 * j + 1));
    }
};

// -----------------------------------------------------------------------------
// 5. 2-Stage Coarse-to-Fine Screened Q6Split lm_head (1 <= T <= 8, StoreF32).
//    Zero extra VRAM, 100% CUDA-graph capturable, exact top-64 parity with full Q6Split.
// -----------------------------------------------------------------------------
constexpr float kQ6ScreenPrunedLogit = -1e30f;
constexpr int kQ6ScreenHistBins      = 2048;  // 11-bit radix pass -> 2 passes = 22-bit precision
constexpr int kQ6ScreenHistSplits    = 16;

}  // namespace

namespace detail {
struct Q6ScreenMeta {
    std::int32_t mode_flag;     // 1 = screened active, 0 = sparse HeadTiles already completed exact Q6
    std::uint32_t cand_count;   // unique surviving candidate rows in cand_rows[]
    std::uint32_t b1[8];        // top 11-bit threshold bin per token
    std::uint32_t need1[8];     // count needed inside bin b1 per token
    std::uint32_t above1[8];    // count strictly above bin b1 per token
    std::uint32_t refine_b1[8]; // 1 if bin b1 needs 2nd 11-bit pass, else 0
    std::uint32_t tie_taken[8]; // atomic ticket counter for exact 22-bit ties
};
static_assert(sizeof(Q6ScreenMeta) <= 256);
}  // namespace detail

namespace {

using detail::Q6ScreenMeta;

struct Q6ScreenWorkspace {
    Q6ScreenMeta* meta;
    std::uint32_t* hist1;  // [max_tokens][2048]
    std::uint32_t* hist2;  // [max_tokens][2048]
    std::int32_t* cand_rows;
};

inline Q6ScreenWorkspace bind_q6_screen_ws(void* workspace, std::int32_t tokens) noexcept {
    auto* base                 = static_cast<std::uint8_t*>(workspace);
    const std::size_t meta_sz  = align256(sizeof(Q6ScreenMeta));
    const std::size_t hist_sz  = align256(static_cast<std::size_t>(tokens) * kQ6ScreenHistBins * sizeof(std::uint32_t));
    Q6ScreenWorkspace sw{};
    sw.meta      = reinterpret_cast<Q6ScreenMeta*>(base);
    sw.hist1     = reinterpret_cast<std::uint32_t*>(base + meta_sz);
    sw.hist2     = reinterpret_cast<std::uint32_t*>(base + meta_sz + hist_sz);
    sw.cand_rows = reinterpret_cast<std::int32_t*>(base + meta_sz + 2u * hist_sz);
    return sw;
}

__device__ __forceinline__ std::uint32_t q6_screen_ord_f32(float v) {
    std::uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) bits = __float_as_uint(kQ6ScreenPrunedLogit);
    if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;  // canonicalize -0.0f -> +0.0f
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Parallel 256-thread descending scan of a 2048-bin histogram in SMEM (~1 us).
// Returns (out_bin, out_above, out_cnt) such that out_above < target <= out_above + out_cnt.
__device__ __forceinline__ void q6_screen_hist_find_bin(
    const std::uint32_t* __restrict__ hist, std::uint32_t target,
    std::uint32_t& out_bin, std::uint32_t& out_above, std::uint32_t& out_cnt) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    std::uint32_t c[8];
    std::uint32_t lsum = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int bin = (kQ6ScreenHistBins - 1) - (tid * 8 + j);
        c[j]          = hist[bin];
        lsum += c[j];
    }

    std::uint32_t w_incl = lsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const std::uint32_t up = __shfl_up_sync(0xffffffffu, w_incl, off);
        if (lane >= off) w_incl += up;
    }

    __shared__ std::uint32_t s_warp[8];
    __shared__ std::uint32_t s_res[3];
    if (lane == 31) s_warp[warp] = w_incl;
    if (tid == 0) {
        s_res[0] = 0u;
        s_res[1] = 0u;
        s_res[2] = 0u;
    }
    __syncthreads();

    std::uint32_t warp_excl = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) warp_excl += s_warp[w];
    }
    std::uint32_t running = warp_excl + (w_incl - lsum);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const std::uint32_t next = running + c[j];
        if (running < target && next >= target) {
            s_res[0] = static_cast<std::uint32_t>((kQ6ScreenHistBins - 1) - (tid * 8 + j));
            s_res[1] = running;
            s_res[2] = c[j];
        }
        running = next;
    }
    __syncthreads();
    out_bin   = s_res[0];
    out_above = s_res[1];
    out_cnt   = s_res[2];
    __syncthreads();
}

// Stage 1: scores all rows using ONLY the 3-bit deadzone coarse plane (`hi3` + `scales`),
// or computes exact full Q6Split on active tiles directly if a sparse `HeadTiles` mask is active.
// Zeroes hist1/hist2/meta inside Stage 1 to preserve unbroken PDL overlap with the final norm.
template <int Tokens, int RowsPerWarp, int RowWarps, bool FullTokens, bool HasTiles>
__global__ __launch_bounds__(RowWarps * 32) void q6_split_screen_stage1_kernel(
    const __nv_bfloat16* x, Q6SplitWeight w, std::int32_t live_tokens, float* logits,
    const HeadTiles* tiles, const std::int32_t* force_exact_dev, Q6ScreenMeta* meta,
    std::uint32_t* hist1, std::uint32_t* hist2) {
    if constexpr (FullTokens) live_tokens = Tokens;
    constexpr int kThreads = RowWarps * 32;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int row_base = (static_cast<int>(blockIdx.x) * RowWarps + warp) * RowsPerWarp;

    pdl_trigger();

    const std::int32_t k_blocks = w.k >> 5;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();

    struct CoarseRowBlocks {
        Q6SplitCoarseFormat::Block codes[RowsPerWarp];
        float2 scales[RowsPerWarp];
    };
    const auto load_coarse = [&](std::int32_t kb) {
        CoarseRowBlocks b;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = min(row_base + r, w.n - 1);
            b.codes[r]             = Q6SplitCoarseFormat::load(w, row, kb, pol);
            b.scales[r]            = Q6SplitCoarseFormat::scales(w, row, kb);
        }
        return b;
    };

    // Preload first K-block of coarse weights before pdl_wait() (immutable weights!).
    CoarseRowBlocks cur;
    if (lane < k_blocks) cur = load_coarse(lane);

    pdl_wait();
    x = pdl_coherent(x);

    bool full_vocab            = true;
    const HeadTiles* tiles_coh = nullptr;
    if (force_exact_dev != nullptr && *pdl_coherent(force_exact_dev) != 0) {
        full_vocab = false;
    }
    if constexpr (HasTiles) {
        tiles_coh = pdl_coherent(tiles);
        if (tiles_coh != nullptr && full_vocab) {
            if (tiles_coh->force_exact != 0) {
                full_vocab = false;
            } else {
                const int num_tiles = div_up(w.n, HeadTiles::kRows);
                const int num_words = min(HeadTiles::kWords, div_up(num_tiles, 32));
                bool my_all         = true;
                for (int wi = tid; wi < num_words; wi += kThreads) {
                    const int rem_bits = num_tiles - wi * 32;
                    const std::uint32_t expected =
                        (rem_bits >= 32) ? 0xFFFFFFFFu : ((1u << rem_bits) - 1u);
                    if ((static_cast<std::uint32_t>(tiles_coh->bits[wi]) & expected) != expected) {
                        my_all = false;
                    }
                }
                full_vocab = (__syncthreads_and(my_all) != 0);
            }
        }
    }

    if (blockIdx.x == 0 && tid == 0) {
        meta->mode_flag  = full_vocab ? 1 : 0;
        meta->cand_count = 0u;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            meta->tie_taken[t] = 0u;
            meta->refine_b1[t] = 0u;
        }
    }
    if (full_vocab) {
        const int init_ctas = min(static_cast<int>(gridDim.x), 32);
        if (static_cast<int>(blockIdx.x) < init_ctas) {
            const std::int32_t total_bins = live_tokens * kQ6ScreenHistBins;
            const int gtid                = static_cast<int>(blockIdx.x) * kThreads + tid;
            const int stride              = init_ctas * kThreads;
            for (std::int32_t i = gtid; i < total_bins; i += stride) {
                hist1[i] = 0u;
                hist2[i] = 0u;
            }
        }
    }

    // Masked / exact fallback: compute exact full Q6Split directly (skipping inactive tiles when
    // TP=2 HeadTiles is provided) so low-logit grammar-allowed tokens are never pruned.
    if (!full_vocab) {
        if (row_base >= w.n) return;
        if constexpr (HasTiles) {
            if (tiles_coh != nullptr) {
                const int first_tile = row_base / HeadTiles::kRows;
                const int last_tile  = min(row_base + RowsPerWarp - 1, w.n - 1) / HeadTiles::kRows;
                bool active          = false;
                for (int tile = first_tile; tile <= last_tile; ++tile) {
                    if (tile < HeadTiles::kTiles &&
                        ((static_cast<std::uint32_t>(tiles_coh->bits[tile >> 5]) >> (tile & 31)) &
                         1u)) {
                        active = true;
                    }
                }
                if (!active) return;
            }
        }

            struct FullRowBlocks {
                Q6SplitFormat::Block codes[RowsPerWarp];
                float2 scales[RowsPerWarp];
            };
            const auto load_full = [&](std::int32_t kb) {
                FullRowBlocks b;
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    const std::int32_t row = min(row_base + r, w.n - 1);
                    b.codes[r]             = Q6SplitFormat::load(w, row, kb, pol);
                    b.scales[r]            = Q6SplitFormat::scales(w, row, kb);
                }
                return b;
            };

            FullRowBlocks fcur;
            if (lane < k_blocks) {
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    const std::int32_t row   = min(row_base + r, w.n - 1);
                    const std::int64_t row64 = row;
                    fcur.codes[r].hi_lo2     = cur.codes[r].hi_lo2;
                    fcur.codes[r].hi_b2      = cur.codes[r].hi_b2;
                    fcur.codes[r].lo_lo2     = ld_evict_first_u2(
                        w.lo3_lo2 + row64 * (w.k >> 2) + static_cast<std::int64_t>(lane) * 8, pol);
                    fcur.codes[r].lo_b2      = ld_evict_first_u1(
                        w.lo3_b2 + row64 * (w.k >> 3) + static_cast<std::int64_t>(lane) * 4, pol);
                    fcur.scales[r]           = cur.scales[r];
                }
            }

            float acc[RowsPerWarp][Tokens];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
                for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
            }
            for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
                FullRowBlocks fnext;
                if (kb + 32 < k_blocks) fnext = load_full(kb + 32);

                float dot[RowsPerWarp][2][Tokens];
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
                    for (int t = 0; t < Tokens; ++t) dot[r][0][t] = dot[r][1][t] = 0.0f;
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float2 wf[RowsPerWarp][4];
#pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) Q6SplitFormat::decode8(fcur.codes[r], g, wf[r]);
#pragma unroll
                    for (int t = 0; t < Tokens; ++t) {
                        if (FullTokens || t < live_tokens) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(
                                x + static_cast<std::int64_t>(t) * w.k + kb * 32 + g * 8);
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float2 xf = __bfloat1622float2(x2[j]);
#pragma unroll
                                for (int r = 0; r < RowsPerWarp; ++r) {
                                    float& d = dot[r][g >> 1][t];
                                    d        = fmaf(xf.x, wf[r][j].x, fmaf(xf.y, wf[r][j].y, d));
                                }
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    const float2 sc = fcur.scales[r];
#pragma unroll
                    for (int t = 0; t < Tokens; ++t) {
                        if (FullTokens || t < live_tokens) {
                            acc[r][t] = fmaf(dot[r][1][t], sc.y, fmaf(dot[r][0][t], sc.x, acc[r][t]));
                        }
                    }
                }
                fcur = fnext;
            }
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::int32_t row = row_base + r;
                if (row >= w.n) continue;
                const float row_scale = __ldg(w.row_scales + row);
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (FullTokens || t < live_tokens) {
                        const float total = warp_sum(acc[r][t]);
                        if (lane == 0) {
                            logits[static_cast<std::int64_t>(t) * w.n + row] = total * row_scale;
                        }
                    }
                }
            }
            return;
    }

    // Fast unconstrained Stage 1: coarse 3-bit deadzone plane only (zero lo3 DRAM traffic!).
    // Single scale per 32-element block -> single dot[r][t] accumulator + branchless mantissa-OR!
    float acc[RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
    }

    for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
        CoarseRowBlocks next;
        if (kb + 32 < k_blocks) next = load_coarse(kb + 32);

        float dot[RowsPerWarp][Tokens];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) dot[r][t] = 0.0f;
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float2 wf[RowsPerWarp][4];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                Q6SplitCoarseFormat::decode8_2x(cur.codes[r], g, wf[r]);
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(
                        x + static_cast<std::int64_t>(t) * w.k + kb * 32 + g * 8);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xf = __bfloat1622float2(x2[j]);
#pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            dot[r][t] = fmaf(xf.x, wf[r][j].x, fmaf(xf.y, wf[r][j].y, dot[r][t]));
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float sc = cur.scales[r].x * 0.5f;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    acc[r][t] = fmaf(dot[r][t], sc, acc[r][t]);
                }
            }
        }
        cur = next;
    }

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = row_base + r;
        if (row >= w.n) continue;
        const float row_scale = __ldg(w.row_scales + row);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (FullTokens || t < live_tokens) {
                const float total = warp_sum(acc[r][t]);
                if (lane == 0) {
                    logits[static_cast<std::int64_t>(t) * w.n + row] = total * row_scale;
                }
            }
        }
    }
}

// Kernel 2a: Top 11-bit ordered-float radix histogram over L2-resident coarse logits.
__global__ __launch_bounds__(256) void q6_screen_hist1_kernel(
    const float* logits, std::int32_t n, const Q6ScreenMeta* meta, std::uint32_t* hist1) {
    pdl_trigger();
    pdl_wait();
    if (pdl_coherent(meta)->mode_flag == 0) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.x);
    const int t     = static_cast<int>(blockIdx.y);

    __shared__ std::uint32_t s_hist[kQ6ScreenHistBins];
#pragma unroll
    for (int i = tid; i < kQ6ScreenHistBins; i += 256) s_hist[i] = 0u;
    __syncthreads();

    const int chunk   = (n + kQ6ScreenHistSplits - 1) / kQ6ScreenHistSplits;
    const int r_begin = split * chunk;
    const int r_end   = min(n, r_begin + chunk);
    const float* rowp = pdl_coherent(logits) + static_cast<std::int64_t>(t) * n;

    for (int r = r_begin + tid; r < r_end; r += 256) {
        const std::uint32_t b1 = q6_screen_ord_f32(rowp[r]) >> 21;
        atomicAdd(&s_hist[b1], 1u);
    }
    __syncthreads();

    std::uint32_t* dst = hist1 + static_cast<std::size_t>(t) * kQ6ScreenHistBins;
#pragma unroll
    for (int i = tid; i < kQ6ScreenHistBins; i += 256) {
        const std::uint32_t v = s_hist[i];
        if (v != 0u) atomicAdd(&dst[i], v);
    }
}

// Kernel 2b: Finds exact 11-bit threshold bin b1 and builds 2nd 11-bit histogram inside bin b1.
__global__ __launch_bounds__(256) void q6_screen_hist2_kernel(
    const float* logits, std::int32_t n, std::int32_t k_cand, Q6ScreenMeta* meta,
    const std::uint32_t* hist1, std::uint32_t* hist2) {
    pdl_trigger();
    pdl_wait();
    Q6ScreenMeta* meta_coh = pdl_coherent(meta);
    if (meta_coh->mode_flag == 0) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.x);
    const int t     = static_cast<int>(blockIdx.y);

    std::uint32_t b1 = 0u, above1 = 0u, cnt1 = 0u;
    q6_screen_hist_find_bin(pdl_coherent(hist1) + static_cast<std::size_t>(t) * kQ6ScreenHistBins,
                            static_cast<std::uint32_t>(k_cand), b1, above1, cnt1);
    const std::uint32_t need1 = static_cast<std::uint32_t>(k_cand) - above1;
    const bool need_refine    = (cnt1 > need1);

    if (split == 0 && tid == 0) {
        meta_coh->b1[t]        = b1;
        meta_coh->need1[t]     = need1;
        meta_coh->above1[t]    = above1;
        meta_coh->refine_b1[t] = need_refine ? 1u : 0u;
    }
    if (!need_refine) return;

    __shared__ std::uint32_t s_hist[kQ6ScreenHistBins];
#pragma unroll
    for (int i = tid; i < kQ6ScreenHistBins; i += 256) s_hist[i] = 0u;
    __syncthreads();

    const int chunk   = (n + kQ6ScreenHistSplits - 1) / kQ6ScreenHistSplits;
    const int r_begin = split * chunk;
    const int r_end   = min(n, r_begin + chunk);
    const float* rowp = pdl_coherent(logits) + static_cast<std::int64_t>(t) * n;

    for (int r = r_begin + tid; r < r_end; r += 256) {
        const std::uint32_t ord = q6_screen_ord_f32(rowp[r]);
        if ((ord >> 21) == b1) {
            atomicAdd(&s_hist[(ord >> 10) & 2047u], 1u);
        }
    }
    __syncthreads();

    std::uint32_t* dst = hist2 + static_cast<std::size_t>(t) * kQ6ScreenHistBins;
#pragma unroll
    for (int i = tid; i < kQ6ScreenHistBins; i += 256) {
        const std::uint32_t v = s_hist[i];
        if (v != 0u) atomicAdd(&dst[i], v);
    }
}

// Kernel 2c: Computes 22-bit per-token thresholds, compacts deduplicated union into cand_rows[],
// and fills every pruned row in `logits` with -1e30f so head_verify_topk never picks a pruned row.
__global__ __launch_bounds__(256) void q6_screen_select_emit_kernel(
    float* logits, std::int32_t n, std::int32_t tokens, Q6ScreenMeta* meta,
    const std::uint32_t* hist2, std::int32_t* cand_rows) {
    pdl_trigger();
    pdl_wait();
    Q6ScreenMeta* meta_coh = pdl_coherent(meta);
    if (meta_coh->mode_flag == 0) return;

    float* logits_coh              = pdl_coherent(logits);
    const std::uint32_t* hist2_coh = pdl_coherent(hist2);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ std::uint32_t s_thresh22[8];
    __shared__ std::uint32_t s_need2[8];
    __shared__ std::uint32_t s_take_all_b2[8];
    __shared__ std::uint32_t s_degen[8];

    for (int t = 0; t < tokens; ++t) {
        if (meta_coh->refine_b1[t] == 0u) {
            if (tid == 0) {
                s_thresh22[t]    = meta_coh->b1[t] << 11;
                s_need2[t]       = 0xFFFFFFFFu;
                s_take_all_b2[t] = 1u;
                s_degen[t]       = 0u;
            }
        } else {
            std::uint32_t b2 = 0u, above2 = 0u, cnt2 = 0u;
            q6_screen_hist_find_bin(hist2_coh + static_cast<std::size_t>(t) * kQ6ScreenHistBins,
                                    meta_coh->need1[t], b2, above2, cnt2);
            if (tid == 0) {
                const std::uint32_t need2 = meta_coh->need1[t] - above2;
                const bool take_all       = (cnt2 <= need2 + 256u);
                s_thresh22[t]             = (meta_coh->b1[t] << 11) | b2;
                s_need2[t]                = need2;
                s_take_all_b2[t]          = take_all ? 1u : 0u;
                s_degen[t] = (!take_all && (meta_coh->above1[t] + above2 < 128u)) ? 1u : 0u;
            }
        }
    }
    __syncthreads();

    bool any_degen = false;
    for (int t = 0; t < tokens; ++t) {
        if (s_degen[t] != 0u) any_degen = true;
    }

    const int n_aligned = (n + 31) & ~31;

    if (!any_degen) {
        const int total_threads = static_cast<int>(gridDim.x) * 256;
        for (int base = static_cast<int>(blockIdx.x) * 256; base < n_aligned;
             base += total_threads) {
            const int r       = base + tid;
            const bool valid  = (r < n);
            bool keep         = false;
            if (valid) {
                for (int t = 0; t < tokens; ++t) {
                    const std::uint32_t k22 =
                        q6_screen_ord_f32(logits_coh[static_cast<std::int64_t>(t) * n + r]) >> 10;
                    const std::uint32_t th = s_thresh22[t];
                    if (k22 > th) {
                        keep = true;
                        break;
                    }
                    if (k22 == th) {
                        if (s_take_all_b2[t] != 0u ||
                            atomicAdd(&meta_coh->tie_taken[t], 1u) < s_need2[t]) {
                            keep = true;
                            break;
                        }
                    }
                }
                if (!keep) {
                    for (int t = 0; t < tokens; ++t) {
                        logits_coh[static_cast<std::int64_t>(t) * n + r] = kQ6ScreenPrunedLogit;
                    }
                }
            }
            const unsigned mask = __ballot_sync(0xffffffffu, keep);
            if (mask != 0u) {
                std::uint32_t out_base = 0u;
                if (lane == 0) {
                    out_base = atomicAdd(&meta_coh->cand_count,
                                         static_cast<std::uint32_t>(__popc(mask)));
                }
                out_base = __shfl_sync(0xffffffffu, out_base, 0);
                if (keep) {
                    const std::uint32_t off =
                        static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                    cand_rows[out_base + off] = r;
                }
            }
        }
        return;
    }

    // Degenerate top-128 exact-tie path (e.g. all-zero input/weights): CTA 0 sweeps in strict
    // ascending row order so lower token IDs deterministically win ties.
    if (blockIdx.x != 0) return;

    __shared__ std::uint32_t s_taken[8];
    __shared__ std::uint32_t s_warp_cnt[8];
    if (tid < 8) s_taken[tid] = 0u;
    __syncthreads();

    for (int base = 0; base < n_aligned; base += 256) {
        const int r      = base + tid;
        const bool valid = (r < n);
        bool keep        = false;

        for (int t = 0; t < tokens; ++t) {
            const std::uint32_t k22 =
                valid ? (q6_screen_ord_f32(logits_coh[static_cast<std::int64_t>(t) * n + r]) >> 10)
                      : 0u;
            const std::uint32_t th = s_thresh22[t];
            if (valid && k22 > th) keep = true;
            const bool is_tie = valid && (k22 == th);
            if (s_take_all_b2[t] != 0u) {
                if (is_tie) keep = true;
            } else {
                const unsigned tmask = __ballot_sync(0xffffffffu, is_tie);
                const std::uint32_t w_rank =
                    static_cast<std::uint32_t>(__popc(tmask & ((1u << lane) - 1u)));
                if (lane == 0) s_warp_cnt[warp] = static_cast<std::uint32_t>(__popc(tmask));
                __syncthreads();
                std::uint32_t before_w = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (w < warp) before_w += s_warp_cnt[w];
                }
                if (is_tie && (s_taken[t] + before_w + w_rank) < s_need2[t]) keep = true;
                __syncthreads();
                if (tid == 0) {
                    std::uint32_t tot = 0u;
#pragma unroll
                    for (int w = 0; w < 8; ++w) tot += s_warp_cnt[w];
                    s_taken[t] += tot;
                }
                __syncthreads();
            }
        }

        if (valid && !keep) {
            for (int t = 0; t < tokens; ++t) {
                logits_coh[static_cast<std::int64_t>(t) * n + r] = kQ6ScreenPrunedLogit;
            }
        }
        const unsigned mask = __ballot_sync(0xffffffffu, keep);
        if (mask != 0u) {
            std::uint32_t out_base = 0u;
            if (lane == 0) {
                out_base =
                    atomicAdd(&meta_coh->cand_count, static_cast<std::uint32_t>(__popc(mask)));
            }
            out_base = __shfl_sync(0xffffffffu, out_base, 0);
            if (keep) {
                const std::uint32_t off =
                    static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                cand_rows[out_base + off] = r;
            }
        }
    }
}

// Stage 2: Persistent grid-stride exact 6-bit (`hi3 + lo3`) refinement for surviving candidate
// rows only. Matches full `linear_q6_split` bit-for-bit (0-ULP) on every surviving row.
template <int Tokens, bool FullTokens>
__global__ __launch_bounds__(128) void q6_split_screen_stage2_kernel(
    const __nv_bfloat16* x, Q6SplitWeight w, std::int32_t live_tokens, const Q6ScreenMeta* meta,
    const std::int32_t* cand_rows, float* logits) {
    if constexpr (FullTokens) live_tokens = Tokens;

    pdl_trigger();
    pdl_wait();

    const std::uint32_t total = pdl_coherent(meta)->cand_count;
    if (total == 0u) return;

    x                          = pdl_coherent(x);
    const std::int32_t* cands  = pdl_coherent(cand_rows);
    const int warp_id          = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int num_warps        = static_cast<int>(gridDim.x) * 4;
    const int lane             = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t k_blocks = w.k >> 5;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();

    for (std::uint32_t idx = static_cast<std::uint32_t>(warp_id); idx < total;
         idx += static_cast<std::uint32_t>(num_warps)) {
        const std::int32_t row = cands[idx];

        Q6SplitFormat::Block cur_c{};
        float2 cur_s = make_float2(0.0f, 0.0f);
        if (lane < k_blocks) {
            cur_c = Q6SplitFormat::load(w, row, lane, pol);
            cur_s = Q6SplitFormat::scales(w, row, lane);
        }

        float acc[Tokens];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[t] = 0.0f;

        for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
            Q6SplitFormat::Block next_c{};
            float2 next_s = make_float2(0.0f, 0.0f);
            if (kb + 32 < k_blocks) {
                next_c = Q6SplitFormat::load(w, row, kb + 32, pol);
                next_s = Q6SplitFormat::scales(w, row, kb + 32);
            }

            float dot[2][Tokens];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) dot[0][t] = dot[1][t] = 0.0f;

#pragma unroll
            for (int g = 0; g < 4; ++g) {
                float2 wf[4];
                Q6SplitFormat::decode8(cur_c, g, wf);
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (FullTokens || t < live_tokens) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(
                            x + static_cast<std::int64_t>(t) * w.k + kb * 32 + g * 8);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 xf = __bfloat1622float2(x2[j]);
                            float& d        = dot[g >> 1][t];
                            d               = fmaf(xf.x, wf[j].x, fmaf(xf.y, wf[j].y, d));
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    acc[t] = fmaf(dot[1][t], cur_s.y, fmaf(dot[0][t], cur_s.x, acc[t]));
                }
            }
            cur_c = next_c;
            cur_s = next_s;
        }

        const float row_scale = __ldg(w.row_scales + row);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (FullTokens || t < live_tokens) {
                const float sum = warp_sum(acc[t]);
                if (lane == 0) {
                    logits[static_cast<std::int64_t>(t) * w.n + row] = sum * row_scale;
                }
            }
        }
    }
}

template <int Tokens, bool FullTokens>
void launch_q6_split_screened_t(const __nv_bfloat16* x, std::int32_t tokens,
                                const Q6SplitWeight& w, float* logits, const HeadTiles* tiles,
                                const std::int32_t* force_exact_dev, const Q6ScreenWorkspace& sw,
                                std::int32_t k_cand, cudaStream_t stream) {
    constexpr int kRowsPerWarp = (Tokens >= 8) ? 1 : 2;
    constexpr int kRowWarps    = (Tokens >= 8) ? 8 : 4;
    const dim3 grid1(div_up(w.n, kRowWarps * kRowsPerWarp));
    const dim3 block1(kRowWarps * 32);
    if (tiles != nullptr) {
        CUDA_CHECK(pdl_launch(
            q6_split_screen_stage1_kernel<Tokens, kRowsPerWarp, kRowWarps, FullTokens, true>, grid1,
            block1, 0, stream, x, w, tokens, logits, tiles, force_exact_dev, sw.meta, sw.hist1,
            sw.hist2));
    } else {
        CUDA_CHECK(pdl_launch(
            q6_split_screen_stage1_kernel<Tokens, kRowsPerWarp, kRowWarps, FullTokens, false>,
            grid1, block1, 0, stream, x, w, tokens, logits, tiles, force_exact_dev, sw.meta,
            sw.hist1, sw.hist2));
    }

    const dim3 hist_grid(kQ6ScreenHistSplits, static_cast<unsigned int>(tokens));
    CUDA_CHECK(pdl_launch(q6_screen_hist1_kernel, hist_grid, dim3(256), 0, stream,
                          static_cast<const float*>(logits), w.n,
                          static_cast<const Q6ScreenMeta*>(sw.meta), sw.hist1));
    CUDA_CHECK(pdl_launch(q6_screen_hist2_kernel, hist_grid, dim3(256), 0, stream,
                          static_cast<const float*>(logits), w.n, k_cand, sw.meta,
                          static_cast<const std::uint32_t*>(sw.hist1), sw.hist2));
    CUDA_CHECK(pdl_launch(q6_screen_select_emit_kernel, dim3(96), dim3(256), 0, stream, logits, w.n,
                          tokens, sw.meta, static_cast<const std::uint32_t*>(sw.hist2),
                          sw.cand_rows));
    CUDA_CHECK(pdl_launch(q6_split_screen_stage2_kernel<Tokens, FullTokens>, dim3(192), dim3(128),
                          0, stream, x, w, tokens, static_cast<const Q6ScreenMeta*>(sw.meta),
                          static_cast<const std::int32_t*>(sw.cand_rows), logits));
}

template <class Format, int Tokens, int RowsPerWarp, int RowWarps, class Output, bool FullTokens>
__global__ __launch_bounds__(RowWarps * 32) void lowbit_gemv_kernel(
    const __nv_bfloat16* x, typename Format::Weight w, std::int32_t live_tokens, Output output) {
    if constexpr (FullTokens) live_tokens = Tokens;

    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int row_base = (static_cast<int>(blockIdx.x) * RowWarps + warp) * RowsPerWarp;
    if (detail::head_tile_inactive(output, row_base, RowsPerWarp)) return;

    pdl_trigger();

    const std::int32_t k_blocks = w.k >> 5;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();

    struct RowBlocks {
        typename Format::Block codes[RowsPerWarp];
        float2 scales[RowsPerWarp];
    };
    const auto load_rows = [&](std::int32_t kb) {
        RowBlocks b;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::int32_t row = min(row_base + r, w.n - 1);  // past the end: read, never stored
            b.codes[r]             = Format::load(w, row, kb, pol);
            b.scales[r]            = Format::scales(w, row, kb);
        }
        return b;
    };

    // Weights are immutable, so the first block streams in while the previous kernel finishes, and
    // each later one while its predecessor is multiplied.
    RowBlocks cur;
    if (lane < k_blocks) cur = load_rows(lane);
    pdl_wait();
    // Ordinary loads: x is written earlier in the step, so it must not become ld.global.nc.
    x = pdl_coherent(x);

    float acc[RowsPerWarp][Tokens];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
    }

    for (std::int32_t kb = lane; kb < k_blocks; kb += 32) {
        RowBlocks next;
        if (kb + 32 < k_blocks) next = load_rows(kb + 32);

        float dot[RowsPerWarp][2][Tokens];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) dot[r][0][t] = dot[r][1][t] = 0.0f;
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float2 wf[RowsPerWarp][4];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) Format::decode8(cur.codes[r], g, wf[r]);
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(
                        x + static_cast<std::int64_t>(t) * w.k + kb * 32 + g * 8);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xf = __bfloat1622float2(x2[j]);
#pragma unroll
                        for (int r = 0; r < RowsPerWarp; ++r) {
                            float& d = dot[r][g >> 1][t];
                            d        = fmaf(xf.x, wf[r][j].x, fmaf(xf.y, wf[r][j].y, d));
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float2 sc = cur.scales[r];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (FullTokens || t < live_tokens) {
                    acc[r][t] = fmaf(dot[r][1][t], sc.y, fmaf(dot[r][0][t], sc.x, acc[r][t]));
                }
            }
        }
        cur = next;
    }

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = row_base + r;
        if (row >= w.n) continue;
        const float row_scale = __ldg(w.row_scales + row);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (FullTokens || t < live_tokens) {
                const float total = warp_sum(acc[r][t]);
                if (lane == 0) output.store(row, t, total * row_scale);
            }
        }
    }
}

template <class Format, int Tokens, class Output>
void launch_lowbit_gemv(const __nv_bfloat16* x, std::int32_t tokens,
                        const typename Format::Weight& w, Output output, cudaStream_t stream) {
    // Fastest or level with the best of 8x2, 4x2, 2x2, 8x1 and 4x1 for every trunk shape at T = 1..4.
    constexpr int kRowWarps = 4, kRowsPerWarp = 2;
    const dim3 grid(div_up(w.n, kRowWarps * kRowsPerWarp));
    const dim3 block(kRowWarps * 32);
    if (tokens == Tokens) {
        CUDA_CHECK(pdl_launch(lowbit_gemv_kernel<Format, Tokens, kRowsPerWarp, kRowWarps, Output, true>,
                              grid, block, 0, stream, x, w, tokens, output));
    } else {
        CUDA_CHECK(pdl_launch(lowbit_gemv_kernel<Format, Tokens, kRowsPerWarp, kRowWarps, Output, false>,
                              grid, block, 0, stream, x, w, tokens, output));
    }
}

template <class Format, class Output>
void dispatch_lowbit_gemv(const __nv_bfloat16* x, std::int32_t tokens,
                          const typename Format::Weight& w, Output output, cudaStream_t stream) {
    for (; tokens > 8; tokens -= 8) {
        launch_lowbit_gemv<Format, 8>(x, 8, w, output, stream);
        x += static_cast<std::int64_t>(8) * w.k;
        output.data += static_cast<std::int64_t>(8) * output.ld;
    }
    if (tokens == 1)      launch_lowbit_gemv<Format, 1>(x, tokens, w, output, stream);
    else if (tokens == 2) launch_lowbit_gemv<Format, 2>(x, tokens, w, output, stream);
    else if (tokens == 3) launch_lowbit_gemv<Format, 3>(x, tokens, w, output, stream);
    else if (tokens == 4) launch_lowbit_gemv<Format, 4>(x, tokens, w, output, stream);
    else                  launch_lowbit_gemv<Format, 8>(x, tokens, w, output, stream);
}

template <class Format>
void linear_lowbit(const __nv_bfloat16* x, std::int32_t tokens, const typename Format::Weight& w,
                   const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((w.k & 31) != 0) throw std::invalid_argument("linear_lowbit: k must be multiple of 32");
    const auto run = [&]<LinearEpilogue Kind>() {
        dispatch_lowbit_gemv<Format>(x, tokens, w, detail::EpilogueTraits<Kind>::make(epilogue, w.n),
                                     stream);
    };
    switch (epilogue.kind) {
    case LinearEpilogue::StoreBf16:    return run.template operator()<LinearEpilogue::StoreBf16>();
    case LinearEpilogue::StoreF32:     return run.template operator()<LinearEpilogue::StoreF32>();
    case LinearEpilogue::ClampedRelu2: return run.template operator()<LinearEpilogue::ClampedRelu2>();
    case LinearEpilogue::AddBf16:      return run.template operator()<LinearEpilogue::AddBf16>();
    }
    throw std::invalid_argument("linear_lowbit: unknown epilogue");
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


void linear_nvfp4(const __nv_bfloat16* x, std::int32_t tokens, const Nvfp4Weight& weight,
                  const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    linear_lowbit<Nvfp4Format>(x, tokens, weight, epilogue, stream);
}

void linear_q6(const __nv_bfloat16* x, std::int32_t tokens, const Q6Weight& weight,
               const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    linear_lowbit<Q6Format>(x, tokens, weight, epilogue, stream);
}

void linear_q6_split(const __nv_bfloat16* x, std::int32_t tokens, const Q6SplitWeight& weight,
                     const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    linear_lowbit<Q6SplitFormat>(x, tokens, weight, epilogue, stream);
}

std::size_t linear_q6_split_screened_workspace_bytes(std::int32_t n, std::int32_t max_tokens) {
    if (n <= 0 || max_tokens <= 0) return 0;
    const std::int32_t t      = std::min<std::int32_t>(max_tokens, 8);
    const std::size_t meta_sz = align256(sizeof(Q6ScreenMeta));
    const std::size_t hist_sz =
        align256(static_cast<std::size_t>(t) * kQ6ScreenHistBins * sizeof(std::uint32_t));
    const std::size_t cand_sz = align256(static_cast<std::size_t>(n) * sizeof(std::int32_t));
    return meta_sz + 2u * hist_sz + cand_sz;
}

void linear_q6_split_screened(const __nv_bfloat16* x, std::int32_t tokens,
                              const Q6SplitWeight& weight, float* logits, const HeadTiles* tiles,
                              void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
                              std::int32_t k_cand, const std::int32_t* force_exact_dev) {
    if (tokens <= 0) return;
    if ((weight.k & 31) != 0) {
        throw std::invalid_argument("linear_q6_split_screened: k must be multiple of 32");
    }
    if (k_cand <= 0) k_cand = kQ6ScreenDefaultCand;

    const std::size_t needed = linear_q6_split_screened_workspace_bytes(weight.n, tokens);
    if (tokens > 8 || weight.n <= k_cand || workspace == nullptr || workspace_bytes < needed) {
        linear_q6_split(x, tokens, weight, linear_store_f32(logits, tiles), stream);
        return;
    }

    const Q6ScreenWorkspace sw = bind_q6_screen_ws(workspace, tokens);
    if (tokens == 1)      launch_q6_split_screened_t<1, true>(x, tokens, weight, logits, tiles, force_exact_dev, sw, k_cand, stream);
    else if (tokens == 2) launch_q6_split_screened_t<2, true>(x, tokens, weight, logits, tiles, force_exact_dev, sw, k_cand, stream);
    else if (tokens == 3) launch_q6_split_screened_t<3, true>(x, tokens, weight, logits, tiles, force_exact_dev, sw, k_cand, stream);
    else if (tokens == 4) launch_q6_split_screened_t<4, true>(x, tokens, weight, logits, tiles, force_exact_dev, sw, k_cand, stream);
    else if (tokens == 8) launch_q6_split_screened_t<8, true>(x, tokens, weight, logits, tiles, force_exact_dev, sw, k_cand, stream);
    else                  launch_q6_split_screened_t<8, false>(x, tokens, weight, logits, tiles, force_exact_dev, sw, k_cand, stream);
}

}  // namespace chonkengine::kernels
