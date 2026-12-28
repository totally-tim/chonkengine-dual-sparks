// Startup GPU quantizers for Mistral 5 Nano OCP MXFP8 weights (block-32 UE8M0).
#include "core/device.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/linear/hadamard.cuh"
#include "kernels/linear/linear.h"
#include "kernels/linear/q5_q6_v5.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

// Exact match to Mistral's quantize_weight_to_mxfp8(bf16_weight, fp32_qscale):
//   e8m0 = (float_as_uint(qscale) >> 23) & 0xFF
//   q    = clamp(w / qscale, -448, 448) -> E4M3FN
__global__ __launch_bounds__(256) void quantize_with_qscale_kernel(
    const __nv_bfloat16* __restrict__ src, const float* __restrict__ qscale_f32,
    std::int32_t n, std::int32_t k, std::uint8_t* __restrict__ codes_out,
    std::uint8_t* __restrict__ scales_out) {
    const std::int32_t blocks_per_row = k >> 5;
    const std::int64_t total_blocks   = static_cast<std::int64_t>(n) * blocks_per_row;
    const std::int64_t blk            = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 2) +
                                        static_cast<std::int64_t>(threadIdx.x >> 2);
    if (blk >= total_blocks) return;

    const int sub            = static_cast<int>(threadIdx.x) & 3;
    const float sc           = qscale_f32[blk];
    const std::uint32_t bits = __float_as_uint(sc);
    const std::uint8_t e8    = static_cast<std::uint8_t>((bits >> 23) & 0xFFu);
    const float inv_sc       = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    const std::int64_t base      = blk * 32 + sub * 8;
    const uint4 raw              = *reinterpret_cast<const uint4*>(src + base);
    const __nv_bfloat162* pairs  = reinterpret_cast<const __nv_bfloat162*>(&raw);
    std::uint8_t q8[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        const float a  = fminf(fmaxf(f.x * inv_sc, -448.0f), 448.0f);
        const float b  = fminf(fmaxf(f.y * inv_sc, -448.0f), 448.0f);
        q8[2 * i]      = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(a, __NV_SATFINITE, __NV_E4M3));
        q8[2 * i + 1]  = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(b, __NV_SATFINITE, __NV_E4M3));
    }
    *reinterpret_cast<uint2*>(codes_out + base) = *reinterpret_cast<const uint2*>(q8);
    if (sub == 0) {
        scales_out[blk] = e8;
    }
}

__global__ __launch_bounds__(256) void quantize_auto_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ src, std::int32_t n, std::int32_t k,
    std::uint8_t* __restrict__ codes_out, std::uint8_t* __restrict__ scales_out) {
    const std::int32_t blocks_per_row = k >> 5;
    const std::int64_t total_blocks   = static_cast<std::int64_t>(n) * blocks_per_row;
    const std::int64_t blk            = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 2) +
                                        static_cast<std::int64_t>(threadIdx.x >> 2);
    if (blk >= total_blocks) return;

    const int sub               = static_cast<int>(threadIdx.x) & 3;
    const std::int64_t base     = blk * 32 + sub * 8;
    const uint4 raw             = *reinterpret_cast<const uint4*>(src + base);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float vals[8];
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f  = __bfloat1622float2(pairs[i]);
        vals[2 * i]     = f.x;
        vals[2 * i + 1] = f.y;
        local_max       = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

    float inv_sc = 0.0f;
    const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_sc);

    std::uint8_t q8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float s = fminf(fmaxf(vals[i] * inv_sc, -448.0f), 448.0f);
        q8[i]         = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
    }
    *reinterpret_cast<uint2*>(codes_out + base) = *reinterpret_cast<const uint2*>(q8);
    if (sub == 0) {
        scales_out[blk] = e8;
    }
}


// Row scale for formats with E4M3 block scales, computed by one 256-thread CTA per row. It maps the
// largest block scale (row absmax / max_code) to 448, the top of the E4M3 range.
__device__ __forceinline__ float row_scale_e4m3(const __nv_bfloat16* row_ptr, std::int32_t k,
                                                float max_code) {
    const int tid = static_cast<int>(threadIdx.x);
    float rmax    = 0.0f;
    for (std::int32_t c = tid * 8; c < k; c += 256 * 8) {
        const uint4 raw             = *reinterpret_cast<const uint4*>(row_ptr + c);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(pairs[i]);
            rmax           = fmaxf(rmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    }
    __shared__ float s_wmax[8];
    if ((tid & 31) == 0) s_wmax[tid >> 5] = rmax;
    __syncthreads();
    float gmax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, s_wmax[w]);
    // Rows this small quantize to zero. Their scale would have an infinite reciprocal.
    return gmax > 1e-30f ? gmax / (448.0f * max_code) : 1.0f;
}

// 1 CTA (256 threads = 8 warps) per row: computes exact per-row FP32 global scale + block-16 FP8 E4M3 scales + E2M1 codes.
// When HBlock > 0 (32, 64, or 128), transforms each row by T(w) = (1/sqrt(HBlock)) * H_b * (D_b * w)
// prior to NVFP4 quantization and folds the second (1/sqrt(HBlock)) into row_scales_out[row] so
// runtime GEMV/MMA kernels only apply unscaled H_b * (D_b * x) in registers.
template <bool FourOverSix, int HBlock = 0>
__global__ __launch_bounds__(256) void quantize_auto_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src, std::int32_t n, std::int32_t k,
    std::uint8_t* __restrict__ codes_out, std::uint8_t* __restrict__ scales_out,
    float* __restrict__ row_scales_out) {
    static_assert(HBlock == 0 || HBlock == 32 || HBlock == 64 || HBlock == 128);
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= n) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    const __nv_bfloat16* row_ptr = src + static_cast<std::int64_t>(row) * k;

    constexpr float kMaxCode = FourOverSix ? 3.0f : 6.0f;
    float row_scale = 1.0f;
    if constexpr (HBlock == 0) {
        row_scale = row_scale_e4m3(row_ptr, k, kMaxCode);
    } else {
        constexpr int kLanesPerH = HBlock / 8;
        constexpr float kInvSqrt = hadamard_inv_sqrt<HBlock>();
        const int sub_h          = lane & (kLanesPerH - 1);
        float rmax               = 0.0f;
        const std::int32_t n_vec = k >> 3;  // number of 8-element vectors in row
        const std::int32_t n_aligned = (n_vec + 255) & ~255;
        for (std::int32_t v = tid; v < n_aligned; v += 256) {
            float vals[8];
            if (v < n_vec) {
                const uint4 raw             = *reinterpret_cast<const uint4*>(row_ptr + v * 8);
                const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f  = __bfloat1622float2(pairs[i]);
                    vals[2 * i]     = f.x;
                    vals[2 * i + 1] = f.y;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) vals[i] = 0.0f;
            }
            hadamard_transform_8_per_lane<HBlock>(vals, sub_h);
            if (v < n_vec) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    rmax = fmaxf(rmax, fabsf(vals[i] * kInvSqrt));
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
        }
        __shared__ float s_wmax[8];
        if ((tid & 31) == 0) s_wmax[tid >> 5] = rmax;
        __syncthreads();
        float gmax = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, s_wmax[w]);
        row_scale = gmax > 1e-30f ? gmax / (448.0f * kMaxCode) : 1.0f;
    }

    if (tid == 0) {
        row_scales_out[row] = row_scale * hadamard_inv_sqrt<HBlock>();
    }
    const float inv_rscale = 1.0f / row_scale;

    // Pass 2: block-16 quantization (2 adjacent threads = 1 block of 16 elements, 8 BF16 each).
    const std::int32_t blocks_per_row = k >> 4;
    const int sub                     = tid & 1;
    std::uint8_t* row_codes           = codes_out + static_cast<std::int64_t>(row) * (k >> 1);
    std::uint8_t* row_scales          = scales_out + static_cast<std::int64_t>(row) * blocks_per_row;
    const std::int32_t blks_aligned   = (HBlock == 0) ? blocks_per_row : ((blocks_per_row + 127) & ~127);

    for (std::int32_t blk = (tid >> 1); blk < blks_aligned; blk += 128) {
        const bool in_bounds = (blk < blocks_per_row);
        const std::int32_t c = blk * 16 + sub * 8;
        float vals[8];
        if (in_bounds) {
            const uint4 raw             = *reinterpret_cast<const uint4*>(row_ptr + c);
            const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f  = __bfloat1622float2(pairs[i]);
                vals[2 * i]     = f.x;
                vals[2 * i + 1] = f.y;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) vals[i] = 0.0f;
        }
        if constexpr (HBlock > 0) {
            constexpr int kLanesPerH = HBlock / 8;
            constexpr float kInvSqrt = hadamard_inv_sqrt<HBlock>();
            hadamard_transform_8_per_lane<HBlock>(vals, lane & (kLanesPerH - 1));
#pragma unroll
            for (int i = 0; i < 8; ++i) vals[i] *= kInvSqrt;
        }
        if (!in_bounds) continue;

        const unsigned pair_mask = 0x3u << (lane & 30);
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            bmax = fmaxf(bmax, fabsf(vals[i]));
        }
        bmax = fmaxf(bmax, __shfl_xor_sync(pair_mask, bmax, 1));

        // MSE-optimal per-block-16 E4M3 scale search:
        //   - FourOverSix: exact consecutive E4M3 codes [nearest-8, nearest+7] (~0.50x..1.85x),
        //     covering both 4/6 expansion and outlier clipping with zero duplicate E4M3 evals.
        //   - Standard: 7-point shrink grid [1.00 .. 0.70].
        static constexpr float kAlphasStd[7] = {1.00f, 0.95f, 0.90f, 0.85f, 0.80f, 0.75f, 0.70f};
        static constexpr float kE2M1Lut[8]   = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        std::uint8_t best_s8 = 0u;
        float best_eff       = 0.0f;
        float best_mse       = INFINITY;
        if (bmax > 0.0f) {
            const auto eval_cand = [&](std::uint8_t s8) {
                const std::uint32_t f2 = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(s8));
                const float s_dec      = __half22float2(*reinterpret_cast<const __half2*>(&f2)).x;
                const float eff        = s_dec * row_scale;
                const float inv_e      = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
                float mse = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const std::uint8_t nib = mx::f32_to_e2m1_nibble(vals[i] * inv_e);
                    const float qv         = ((nib & 8u) ? -kE2M1Lut[nib & 7u] : kE2M1Lut[nib & 7u]) * eff;
                    const float d          = vals[i] - qv;
                    mse                    = fmaf(d, d, mse);
                }
                mse += __shfl_xor_sync(pair_mask, mse, 1);
                if (mse < best_mse) {
                    best_mse = mse;
                    best_s8  = s8;
                    best_eff = eff;
                }
            };
            if constexpr (FourOverSix) {
                const float s_nom = fminf((bmax * (1.0f / 6.0f)) * inv_rscale, 448.0f);
                const int nearest = static_cast<int>(static_cast<std::uint8_t>(
                    __nv_cvt_float_to_fp8(s_nom, __NV_SATFINITE, __NV_E4M3)));
#pragma unroll
                for (int d = -8; d <= 7; ++d) {
                    const std::uint8_t s8 = static_cast<std::uint8_t>(min(max(nearest + d, 1), 0x7E));
                    eval_cand(s8);
                }
            } else {
#pragma unroll
                for (int ai = 0; ai < 7; ++ai) {
                    const float s_raw     = fminf((bmax * kAlphasStd[ai] * (1.0f / 6.0f)) * inv_rscale, 448.0f);
                    const std::uint8_t s8 = static_cast<std::uint8_t>(
                        __nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3));
                    eval_cand(s8);
                }
            }
        }
        const std::uint8_t s8 = best_s8;
        const float inv_eff   = (best_eff > 0.0f) ? (1.0f / best_eff) : 0.0f;

        std::uint8_t packed4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint8_t lo = mx::f32_to_e2m1_nibble(vals[2 * i] * inv_eff);
            const std::uint8_t hi = mx::f32_to_e2m1_nibble(vals[2 * i + 1] * inv_eff);
            packed4[i]            = static_cast<std::uint8_t>(lo | (hi << 4));
        }
        *reinterpret_cast<std::uint32_t*>(row_codes + (c >> 1)) =
            *reinterpret_cast<const std::uint32_t*>(packed4);
        if (sub == 0) {
            row_scales[blk] = s8;
        }
    }
}

// Block-32 symmetric INT6 (see Q6Weight). 1 CTA per row, 4 adjacent threads per block.
__global__ __launch_bounds__(256) void quantize_q6_kernel(const __nv_bfloat16* __restrict__ src,
                                                          Q6Weight dst) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= dst.n) return;
    const int tid                = static_cast<int>(threadIdx.x);
    const int sub                = tid & 3;
    const std::int32_t k_blocks  = dst.k >> 5;
    const std::int64_t row64     = row;
    const __nv_bfloat16* row_ptr = src + row64 * dst.k;

    const float row_scale = row_scale_e4m3(row_ptr, dst.k, 31.0f);
    if (tid == 0) const_cast<float*>(dst.row_scales)[row] = row_scale;

    const unsigned sub_mask = 0xFu << (tid & 28);

    for (std::int32_t blk = tid >> 2; blk < k_blocks; blk += 64) {
        const uint4 raw             = *reinterpret_cast<const uint4*>(row_ptr + blk * 32 + sub * 8);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float vals[8];  // in units of the row scale
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f  = __bfloat1622float2(pairs[i]);
            vals[2 * i]     = f.x / row_scale;
            vals[2 * i + 1] = f.y / row_scale;
            bmax            = fmaxf(bmax, fmaxf(fabsf(vals[2 * i]), fabsf(vals[2 * i + 1])));
        }
        bmax = fmaxf(bmax, __shfl_xor_sync(sub_mask, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(sub_mask, bmax, 2));

        // MSE-optimal per-block-32 E4M3 scale search across [nearest - 5, nearest + 4]:
        // strictly covers the full shrink range {1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76}
        // (max E4M3 drop <= 4 codes) plus upward grid-alignment neighbours (+1..+4), picking
        // the exact minimum L2 error per 32-element block with zero duplicate evaluations.
        int best_s8      = 0;
        std::uint32_t lo = 0u, hi = 0xAAAAu;
        if (bmax > 0.0f) {
            const int nearest = static_cast<int>(static_cast<std::uint8_t>(
                __nv_cvt_float_to_fp8(bmax * (1.0f / 31.0f), __NV_SATFINITE, __NV_E4M3)));
            float best_err = INFINITY;
#pragma unroll
            for (int d = -5; d <= 4; ++d) {
                const int s8 = min(max(nearest + d, 1), 0x7E);  // 0x7E = 448, largest finite E4M3
                const std::uint32_t f2 = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(s8));
                const float scale      = __half22float2(*reinterpret_cast<const __half2*>(&f2)).x;
                float err              = 0.0f;
                std::uint32_t lo_d = 0u, hi_d = 0u;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float code = fmaxf(-31.0f, fminf(31.0f, nearbyintf(vals[i] / scale)));
                    const float e    = fmaf(-code, scale, vals[i]);
                    err              = fmaf(e, e, err);
                    const auto u     = static_cast<std::uint32_t>(static_cast<int>(code) + 32);
                    lo_d |= (u & 0xFu) << (i * 4);
                    hi_d |= (u >> 4) << (i * 2);
                }
                err += __shfl_xor_sync(sub_mask, err, 1);
                err += __shfl_xor_sync(sub_mask, err, 2);
                if (err < best_err) {
                    best_err = err;
                    best_s8  = s8;
                    lo       = lo_d;
                    hi       = hi_d;
                }
            }
        }
        reinterpret_cast<std::uint32_t*>(const_cast<std::uint8_t*>(
            dst.lo4 + row64 * (dst.k >> 1) + blk * 16))[sub] = lo;
        reinterpret_cast<std::uint16_t*>(const_cast<std::uint8_t*>(
            dst.hi2 + row64 * (dst.k >> 2) + blk * 8))[sub] = static_cast<std::uint16_t>(hi);
        if (sub == 0) {
            const_cast<std::uint8_t*>(dst.scales)[row64 * k_blocks + blk] =
                static_cast<std::uint8_t>(best_s8);
        }
    }
}

// Block-32 symmetric INT5 (see Q5Weight, 5.25 bpw). 1 CTA per row, 4 adjacent threads per block.
__global__ __launch_bounds__(256) void quantize_q5_kernel(const __nv_bfloat16* __restrict__ src,
                                                          Q5Weight dst) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= dst.n) return;
    const int tid                = static_cast<int>(threadIdx.x);
    const int sub                = tid & 3;
    const std::int32_t k_blocks  = dst.k >> 5;
    const std::int64_t row64     = row;
    const __nv_bfloat16* row_ptr = src + row64 * dst.k;

    const float row_scale = row_scale_e4m3(row_ptr, dst.k, 15.0f);
    if (tid == 0) const_cast<float*>(dst.row_scales)[row] = row_scale;

    const unsigned sub_mask = 0xFu << (tid & 28);

    for (std::int32_t blk = tid >> 2; blk < k_blocks; blk += 64) {
        const uint4 raw             = *reinterpret_cast<const uint4*>(row_ptr + blk * 32 + sub * 8);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float vals[8];
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f  = __bfloat1622float2(pairs[i]);
            vals[2 * i]     = f.x / row_scale;
            vals[2 * i + 1] = f.y / row_scale;
            bmax            = fmaxf(bmax, fmaxf(fabsf(vals[2 * i]), fabsf(vals[2 * i + 1])));
        }
        bmax = fmaxf(bmax, __shfl_xor_sync(sub_mask, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(sub_mask, bmax, 2));

        // Zero-block default: u = 16 -> code = 0 (lo4 = 0, hi1 = 1), scale = 0.
        int best_s8      = 0;
        std::uint32_t lo = 0u, hi = 0xFFu;
        if (bmax > 0.0f) {
            const int nearest = static_cast<int>(static_cast<std::uint8_t>(
                __nv_cvt_float_to_fp8(bmax * (1.0f / 15.0f), __NV_SATFINITE, __NV_E4M3)));
            float best_err = INFINITY;
#pragma unroll
            for (int d = -6; d <= 4; ++d) {
                const int s8           = min(max(nearest + d, 1), 0x7E);
                const std::uint32_t f2 = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(s8));
                const float scale      = __half22float2(*reinterpret_cast<const __half2*>(&f2)).x;
                const float inv_scale  = 1.0f / scale;
                float err              = 0.0f;
                std::uint32_t lo_d = 0u, hi_d = 0u;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float code = fmaxf(-15.0f, fminf(15.0f, nearbyintf(vals[i] * inv_scale)));
                    const float e    = fmaf(-code, scale, vals[i]);
                    err              = fmaf(e, e, err);
                    const auto u     = static_cast<std::uint32_t>(static_cast<int>(code) + 16);
                    lo_d |= (u & 0xFu) << (i * 4);
                    hi_d |= (u >> 4) << i;
                }
                err += __shfl_xor_sync(sub_mask, err, 1);
                err += __shfl_xor_sync(sub_mask, err, 2);
                if (err < best_err) {
                    best_err = err;
                    best_s8  = s8;
                    lo       = lo_d;
                    hi       = hi_d;
                }
            }
        }
        reinterpret_cast<std::uint32_t*>(const_cast<std::uint8_t*>(
            dst.lo4 + row64 * (dst.k >> 1) + blk * 16))[sub] = lo;
        const_cast<std::uint8_t*>(dst.hi1 + row64 * (dst.k >> 3) + blk * 4)[sub] =
            static_cast<std::uint8_t>(hi);
        if (sub == 0) {
            const_cast<std::uint8_t*>(dst.scales)[row64 * k_blocks + blk] =
                static_cast<std::uint8_t>(best_s8);
        }
    }
}

// Zero-extra-VRAM split-plane block-32 Q6 (see Q6SplitWeight). 1 CTA per row, 4 threads/block.
// Uses additive separable 64-level encoding [-28, +35] with dominant-sign alignment encoded in
// bit 7 of the signed E4M3FN block scale (`neg_dom` cancels the -0.5 midpoint bias in coarse hi3):
//   u = q + 28 in [0..63],  h3 = u >> 3,  l3 = u & 7
//   coarse(h3) = 8*h3 - 24.5,  res(l3) = l3 - 3.5,  exact = coarse(h3) + res(l3) = q.
__global__ __launch_bounds__(256) void quantize_q6_split_kernel(
    const __nv_bfloat16* __restrict__ src, Q6SplitWeight dst) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= dst.n) return;
    const int tid                = static_cast<int>(threadIdx.x);
    const int sub                = tid & 3;
    const std::int32_t k_blocks  = dst.k >> 5;
    const std::int64_t row64     = row;
    const __nv_bfloat16* row_ptr = src + row64 * dst.k;

    // Normalize by max opposite-sign range (28) so req_sc / row_scale <= 448 for every block.
    const float row_scale = row_scale_e4m3(row_ptr, dst.k, 28.0f);
    if (tid == 0) const_cast<float*>(dst.row_scales)[row] = row_scale;

    const unsigned sub_mask = 0xFu << (tid & 28);

    for (std::int32_t blk = tid >> 2; blk < k_blocks; blk += 64) {
        const uint4 raw             = *reinterpret_cast<const uint4*>(row_ptr + blk * 32 + sub * 8);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float vals[8];  // in units of row_scale
        float pmax = 0.0f;
        float nmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f  = __bfloat1622float2(pairs[i]);
            const float v0  = f.x / row_scale;
            const float v1  = f.y / row_scale;
            vals[2 * i]     = v0;
            vals[2 * i + 1] = v1;
            pmax            = fmaxf(pmax, fmaxf(v0, v1));
            nmax            = fmaxf(nmax, fmaxf(-v0, -v1));
        }
        pmax = fmaxf(pmax, __shfl_xor_sync(sub_mask, pmax, 1));
        pmax = fmaxf(pmax, __shfl_xor_sync(sub_mask, pmax, 2));
        nmax = fmaxf(nmax, __shfl_xor_sync(sub_mask, nmax, 1));
        nmax = fmaxf(nmax, __shfl_xor_sync(sub_mask, nmax, 2));

        const float bmax   = fmaxf(pmax, nmax);
        const bool neg_dom = (nmax > pmax);

        // Zero-block default: u = 28 -> h3 = 3 (0b011), l3 = 4 (0b100) -> code = 0, scale = 0.
        std::uint8_t best_sb  = 0u;
        std::uint32_t hi_lo2  = 0xFFFFu;
        std::uint32_t hi_b2   = 0u;
        std::uint32_t lo_lo2  = 0u;
        std::uint32_t lo_b2   = 0xFFu;

        if (bmax > 0.0f) {
            float svals[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                svals[i] = neg_dom ? -vals[i] : vals[i];
            }
            const float opp_max = neg_dom ? pmax : nmax;
            const float req_sc  = fmaxf(bmax * (1.0f / 35.0f), opp_max * (1.0f / 28.0f));
            const int nearest   = static_cast<int>(static_cast<std::uint8_t>(
                __nv_cvt_float_to_fp8(req_sc, __NV_SATFINITE, __NV_E4M3)));
            float best_err = INFINITY;
            int best_s8    = 1;
#pragma unroll
            for (int d = -5; d <= 4; ++d) {
                const int s8           = min(max(nearest + d, 1), 0x7E);
                const std::uint32_t f2 = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(s8));
                const float scale      = __half22float2(*reinterpret_cast<const __half2*>(&f2)).x;
                const float inv_scale  = 1.0f / scale;
                float err              = 0.0f;
                std::uint32_t h_lo2_d = 0u, h_b2_d = 0u, l_lo2_d = 0u, l_b2_d = 0u;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float qf        = fmaxf(-28.0f, fminf(35.0f, nearbyintf(svals[i] * inv_scale)));
                    const float e         = fmaf(-qf, scale, svals[i]);
                    err                   = fmaf(e, e, err);
                    const std::uint32_t u = static_cast<std::uint32_t>(static_cast<int>(qf) + 28);
                    const std::uint32_t h3 = u >> 3;
                    const std::uint32_t l3 = u & 7u;
                    h_lo2_d |= (h3 & 3u) << (i * 2);
                    h_b2_d  |= (h3 >> 2) << i;
                    l_lo2_d |= (l3 & 3u) << (i * 2);
                    l_b2_d  |= (l3 >> 2) << i;
                }
                err += __shfl_xor_sync(sub_mask, err, 1);
                err += __shfl_xor_sync(sub_mask, err, 2);
                if (err < best_err) {
                    best_err = err;
                    best_s8  = s8;
                    hi_lo2   = h_lo2_d;
                    hi_b2    = h_b2_d;
                    lo_lo2   = l_lo2_d;
                    lo_b2    = l_b2_d;
                }
            }
            best_sb = static_cast<std::uint8_t>(best_s8) | (neg_dom ? 0x80u : 0x00u);
        }

        reinterpret_cast<std::uint16_t*>(const_cast<std::uint8_t*>(
            dst.hi3_lo2 + row64 * (dst.k >> 2) + blk * 8))[sub] =
            static_cast<std::uint16_t>(hi_lo2);
        const_cast<std::uint8_t*>(
            dst.hi3_b2 + row64 * (dst.k >> 3) + blk * 4)[sub] =
            static_cast<std::uint8_t>(hi_b2);
        reinterpret_cast<std::uint16_t*>(const_cast<std::uint8_t*>(
            dst.lo3_lo2 + row64 * (dst.k >> 2) + blk * 8))[sub] =
            static_cast<std::uint16_t>(lo_lo2);
        const_cast<std::uint8_t*>(
            dst.lo3_b2 + row64 * (dst.k >> 3) + blk * 4)[sub] =
            static_cast<std::uint8_t>(lo_b2);
        if (sub == 0) {
            const_cast<std::uint8_t*>(dst.scales)[row64 * k_blocks + blk] = best_sb;
        }
    }
}

// Block-32 symmetric INT8 (8.25 bpw): w = int8(code) * e4m3(scale) * row_scale.
// 1 CTA (256 threads) per row, 4 adjacent threads per 32-element block, consecutive E4M3 MSE search.
__global__ __launch_bounds__(256) void quantize_q8_kernel(
    const __nv_bfloat16* __restrict__ src, std::int32_t n, std::int32_t k,
    std::int8_t* __restrict__ codes_out, std::uint8_t* __restrict__ scales_out,
    float* __restrict__ row_scales_out) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= n) return;
    const int tid                = static_cast<int>(threadIdx.x);
    const int sub                = tid & 3;
    const std::int32_t k_blocks  = k >> 5;
    const std::int64_t row64     = row;
    const __nv_bfloat16* row_ptr = src + row64 * k;

    const float row_scale = row_scale_e4m3(row_ptr, k, 127.0f);
    if (tid == 0) row_scales_out[row] = row_scale;
    const float inv_rscale  = 1.0f / row_scale;
    const unsigned sub_mask = 0xFu << (tid & 28);

    for (std::int32_t blk = tid >> 2; blk < k_blocks; blk += 64) {
        const uint4 raw             = *reinterpret_cast<const uint4*>(row_ptr + blk * 32 + sub * 8);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float vals[8];
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f  = __bfloat1622float2(pairs[i]);
            vals[2 * i]     = f.x * inv_rscale;
            vals[2 * i + 1] = f.y * inv_rscale;
            bmax            = fmaxf(bmax, fmaxf(fabsf(vals[2 * i]), fabsf(vals[2 * i + 1])));
        }
        bmax = fmaxf(bmax, __shfl_xor_sync(sub_mask, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(sub_mask, bmax, 2));

        int best_s8 = 0;
        std::int8_t best_q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (bmax > 0.0f) {
            const int nearest = static_cast<int>(static_cast<std::uint8_t>(
                __nv_cvt_float_to_fp8(bmax * (1.0f / 127.0f), __NV_SATFINITE, __NV_E4M3)));
            float best_err = INFINITY;
#pragma unroll
            for (int d = -3; d <= 3; ++d) {
                const int s8           = min(max(nearest + d, 1), 0x7E);
                const std::uint32_t f2 = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(s8));
                const float scale      = __half22float2(*reinterpret_cast<const __half2*>(&f2)).x;
                const float inv_scale  = 1.0f / scale;
                float err              = 0.0f;
                std::int8_t q_d[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float code = fmaxf(-127.0f, fminf(127.0f, nearbyintf(vals[i] * inv_scale)));
                    const float e    = fmaf(-code, scale, vals[i]);
                    err              = fmaf(e, e, err);
                    q_d[i]           = static_cast<std::int8_t>(static_cast<int>(code));
                }
                err += __shfl_xor_sync(sub_mask, err, 1);
                err += __shfl_xor_sync(sub_mask, err, 2);
                if (err < best_err) {
                    best_err = err;
                    best_s8  = s8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) best_q[i] = q_d[i];
                }
            }
        }
        *reinterpret_cast<uint2*>(codes_out + row64 * k + blk * 32 + sub * 8) =
            *reinterpret_cast<const uint2*>(best_q);
        if (sub == 0) {
            scales_out[row64 * k_blocks + blk] = static_cast<std::uint8_t>(best_s8);
        }
    }
}

}  // namespace

void quantize_bf16_to_q8(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                         std::int8_t* codes_out, std::uint8_t* scales_out,
                         float* row_scales_out, cudaStream_t stream) {
    if (n <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("quantize_bf16_to_q8: k % 32 != 0");
    quantize_q8_kernel<<<static_cast<unsigned int>(n), 256, 0, stream>>>(
        src, n, k, codes_out, scales_out, row_scales_out);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_bf16_with_qscale_to_mxfp8(const __nv_bfloat16* src, const float* qscale_f32,
                                        std::int32_t n, std::int32_t k, std::uint8_t* codes_out,
                                        std::uint8_t* scales_out, cudaStream_t stream) {
    if (n <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("quantize_bf16_with_qscale_to_mxfp8: k % 32 != 0");
    const std::int64_t total_blocks = static_cast<std::int64_t>(n) * (k >> 5);
    constexpr int kBlocksPerCta     = 256 / 4;
    const auto grid = static_cast<unsigned int>((total_blocks + kBlocksPerCta - 1) / kBlocksPerCta);
    quantize_with_qscale_kernel<<<grid, 256, 0, stream>>>(src, qscale_f32, n, k, codes_out, scales_out);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_bf16_to_mxfp8_auto(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                                 std::uint8_t* codes_out, std::uint8_t* scales_out,
                                 cudaStream_t stream) {
    if (n <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("quantize_bf16_to_mxfp8_auto: k % 32 != 0");
    const std::int64_t total_blocks = static_cast<std::int64_t>(n) * (k >> 5);
    constexpr int kBlocksPerCta     = 256 / 4;
    const auto grid = static_cast<unsigned int>((total_blocks + kBlocksPerCta - 1) / kBlocksPerCta);
    quantize_auto_mxfp8_kernel<<<grid, 256, 0, stream>>>(src, n, k, codes_out, scales_out);
    CUDA_CHECK(cudaGetLastError());
}


void quantize_bf16_to_nvfp4_auto(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                                 std::uint8_t* codes_out, std::uint8_t* scales_out,
                                 float* row_scales_out, cudaStream_t stream,
                                 bool use_four_over_six, std::uint8_t hadamard_block) {
    if (n <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("quantize_bf16_to_nvfp4_auto: k % 32 != 0");
    if (hadamard_block != 0 && hadamard_block != 32 && hadamard_block != 64 &&
        hadamard_block != 128) {
        throw std::invalid_argument(
            "quantize_bf16_to_nvfp4_auto: hadamard_block must be 0, 32, 64, or 128");
    }
    if (hadamard_block != 0 && (k % hadamard_block) != 0) {
        throw std::invalid_argument(
            "quantize_bf16_to_nvfp4_auto: k must be a multiple of hadamard_block");
    }
    const auto grid = static_cast<unsigned int>(n);
    auto launch     = [&]<bool FourOverSix>() {
        if (hadamard_block == 0) {
            quantize_auto_nvfp4_kernel<FourOverSix, 0><<<grid, 256, 0, stream>>>(
                src, n, k, codes_out, scales_out, row_scales_out);
        } else if (hadamard_block == 32) {
            quantize_auto_nvfp4_kernel<FourOverSix, 32><<<grid, 256, 0, stream>>>(
                src, n, k, codes_out, scales_out, row_scales_out);
        } else if (hadamard_block == 64) {
            quantize_auto_nvfp4_kernel<FourOverSix, 64><<<grid, 256, 0, stream>>>(
                src, n, k, codes_out, scales_out, row_scales_out);
        } else {
            quantize_auto_nvfp4_kernel<FourOverSix, 128><<<grid, 256, 0, stream>>>(
                src, n, k, codes_out, scales_out, row_scales_out);
        }
    };
    if (use_four_over_six) {
        launch.template operator()<true>();
    } else {
        launch.template operator()<false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void quantize_bf16_to_q6(const __nv_bfloat16* src, const Q6Weight& dst, cudaStream_t stream) {
    if (dst.n <= 0 || dst.k <= 0) return;
    if ((dst.k & 31) != 0) throw std::invalid_argument("quantize_bf16_to_q6: k % 32 != 0");
    quantize_q6_kernel<<<static_cast<unsigned int>(dst.n), 256, 0, stream>>>(src, dst);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_bf16_to_q5(const __nv_bfloat16* src, const Q5Weight& dst, cudaStream_t stream) {
    if (dst.n <= 0 || dst.k <= 0) return;
    if ((dst.k & 31) != 0) throw std::invalid_argument("quantize_bf16_to_q5: k % 32 != 0");
    quantize_q5_kernel<<<static_cast<unsigned int>(dst.n), 256, 0, stream>>>(src, dst);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_bf16_to_q6_split(const __nv_bfloat16* src, const Q6SplitWeight& dst,
                               cudaStream_t stream) {
    if (dst.n <= 0 || dst.k <= 0) return;
    if ((dst.k & 31) != 0) throw std::invalid_argument("quantize_bf16_to_q6_split: k % 32 != 0");
    quantize_q6_split_kernel<<<static_cast<unsigned int>(dst.n), 256, 0, stream>>>(src, dst);
    CUDA_CHECK(cudaGetLastError());
}

__global__ __launch_bounds__(256) void pack_bf16_to_lbf12_kernel(
    const __nv_bfloat16* __restrict__ src, std::int32_t n, std::int32_t k,
    std::uint8_t* __restrict__ sm_out, std::uint8_t* __restrict__ ec_out,
    std::uint8_t* __restrict__ ebase_out) {
    const std::int64_t blk   = static_cast<std::int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(n) * (k >> 5);
    if (blk >= total) return;

    const std::uint16_t* row_u =
        reinterpret_cast<const std::uint16_t*>(src) + (blk << 5);
    std::uint32_t e_max = 0u;
    std::uint32_t e_min = 255u;
    bool has_nonzero    = false;
    bool fallback       = false;
    std::uint16_t u[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        u[i] = row_u[i];
        const std::uint32_t e = (u[i] >> 7) & 0xFFu;
        const std::uint32_t m = u[i] & 0x7Fu;
        if (e == 0u) {
            if (m != 0u) fallback = true;  // subnormal -> raw BF16 fallback for 0-ULP parity
        } else if (e == 255u) {
            fallback = true;  // Inf / NaN -> raw BF16 fallback
        } else {
            has_nonzero = true;
            if (e > e_max) e_max = e;
            if (e < e_min) e_min = e;
        }
    }
    if (!fallback && has_nonzero && (e_max - e_min) > 14u) fallback = true;

    if (fallback) {
        ebase_out[blk] = 255u;
        return;
    }

    const std::uint32_t eb = has_nonzero ? e_max : 0u;
    ebase_out[blk]         = static_cast<std::uint8_t>(eb);
    std::uint8_t* sm_dst   = sm_out + (blk << 5);
    std::uint8_t* ec_dst   = ec_out + (blk << 4);
#pragma unroll
    for (int i = 0; i < 32; i += 2) {
        const std::uint16_t u0 = u[i];
        const std::uint16_t u1 = u[i + 1];
        const std::uint32_t e0 = (u0 >> 7) & 0xFFu;
        const std::uint32_t e1 = (u1 >> 7) & 0xFFu;
        sm_dst[i]              = static_cast<std::uint8_t>(((u0 >> 8) & 0x80u) | (u0 & 0x7Fu));
        sm_dst[i + 1]          = static_cast<std::uint8_t>(((u1 >> 8) & 0x80u) | (u1 & 0x7Fu));
        const std::uint32_t d0 = (e0 == 0u) ? 15u : (eb - e0);
        const std::uint32_t d1 = (e1 == 0u) ? 15u : (eb - e1);
        ec_dst[i >> 1]         = static_cast<std::uint8_t>((d0 & 0xFu) | ((d1 & 0xFu) << 4));
    }
}

void pack_bf16_to_lbf12(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                        std::uint8_t* sm_out, std::uint8_t* ec_out, std::uint8_t* ebase_out,
                        cudaStream_t stream) {
    if (n <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("pack_bf16_to_lbf12: k % 32 != 0");
    const std::int64_t total_blocks = static_cast<std::int64_t>(n) * (k >> 5);
    const auto grid = static_cast<unsigned int>((total_blocks + 255) / 256);
    pack_bf16_to_lbf12_kernel<<<grid, 256, 0, stream>>>(src, n, k, sm_out, ec_out, ebase_out);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__device__ __forceinline__ std::uint32_t interleave_lo4_u32(std::uint32_t lo) {
    std::uint32_t out = 0u;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        out |= (((lo >> (p * 8)) & 0xFu) << (p * 4)) |
               (((lo >> (p * 8 + 4)) & 0xFu) << (16 + p * 4));
    }
    return out;
}

__device__ __forceinline__ std::uint32_t interleave_lo2_u32(std::uint32_t v) {
    std::uint32_t out = 0u;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        out |= (((v >> (p * 4)) & 3u) << (p * 2)) |
               (((v >> (p * 4 + 2)) & 3u) << (16 + p * 2));
    }
    return out;
}

__device__ __forceinline__ std::uint32_t interleave_b1_u32(std::uint32_t v) {
    std::uint32_t out = 0u;
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        out |= (((v >> (2 * p)) & 1u) << p) |
               (((v >> (2 * p + 1)) & 1u) << (16 + p));
    }
    return out;
}

__global__ __launch_bounds__(256) void pack_q5_aligned8x16_kernel(Q5Weight src,
                                                                  std::uint8_t* __restrict__ dst) {
    const std::int32_t n8_tot  = src.n >> 3;
    const std::int32_t k16_tot = src.k >> 9;
    const std::int64_t total   = static_cast<std::int64_t>(n8_tot) * k16_tot * 32;
    const std::int64_t idx     = static_cast<std::int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int lane           = static_cast<int>(idx & 31);
    const std::int64_t tid_t = idx >> 5;
    const std::int32_t n8    = static_cast<std::int32_t>(tid_t / k16_tot);
    const std::int32_t k16   = static_cast<std::int32_t>(tid_t % k16_tot);
    const int r8             = lane >> 2;
    const int kb4            = lane & 3;
    const std::int64_t row   = static_cast<std::int64_t>(n8) * 8 + r8;
    const std::int32_t k_blk = src.k >> 5;
    std::uint8_t* base       = dst + tid_t * 2688;

    std::uint32_t hi4[4];
    std::uint8_t sc4[4];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const std::int32_t kb = k16 * 16 + sub * 4 + kb4;
        const uint4 lo        = *reinterpret_cast<const uint4*>(
            src.lo4 + row * (src.k >> 1) + static_cast<std::int64_t>(kb) * 16);
        const std::uint32_t hi = *reinterpret_cast<const std::uint32_t*>(
            src.hi1 + row * (src.k >> 3) + static_cast<std::int64_t>(kb) * 4);
        reinterpret_cast<uint4*>(base + sub * 512)[lane] =
            make_uint4(interleave_lo4_u32(lo.x), interleave_lo4_u32(lo.y),
                       interleave_lo4_u32(lo.z), interleave_lo4_u32(lo.w));
        hi4[sub] = interleave_b1_u32(hi);
        sc4[sub] = src.scales[row * k_blk + kb];
    }
    reinterpret_cast<uint4*>(base + 2048)[lane] = make_uint4(hi4[0], hi4[1], hi4[2], hi4[3]);
    reinterpret_cast<std::uint32_t*>(base + 2560)[lane] =
        static_cast<std::uint32_t>(sc4[0]) | (static_cast<std::uint32_t>(sc4[1]) << 8) |
        (static_cast<std::uint32_t>(sc4[2]) << 16) | (static_cast<std::uint32_t>(sc4[3]) << 24);
}

__global__ __launch_bounds__(256) void pack_q6_split_hi3_sb8x16_kernel(
    Q6SplitWeight src, std::uint8_t* __restrict__ dst) {
    const std::int32_t n8_tot  = src.n >> 3;
    const std::int32_t k16_tot = src.k >> 9;
    const std::int64_t total   = static_cast<std::int64_t>(n8_tot) * k16_tot * 32;
    const std::int64_t idx     = static_cast<std::int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int lane           = static_cast<int>(idx & 31);
    const std::int64_t tid_t = idx >> 5;
    const std::int32_t n8    = static_cast<std::int32_t>(tid_t / k16_tot);
    const std::int32_t k16   = static_cast<std::int32_t>(tid_t % k16_tot);
    const int r8             = lane >> 2;
    const int kb4            = lane & 3;
    const std::int64_t row   = static_cast<std::int64_t>(n8) * 8 + r8;
    const std::int32_t k_blk = src.k >> 5;
    std::uint8_t* base       = dst + tid_t * 1664;

    uint2 lo_s[4];
    std::uint32_t b2_s[4];
    std::uint8_t sc_s[4];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const std::int32_t kb = k16 * 16 + sub * 4 + kb4;
        const uint2 hl        = *reinterpret_cast<const uint2*>(
            src.hi3_lo2 + row * (src.k >> 2) + static_cast<std::int64_t>(kb) * 8);
        const std::uint32_t hb = *reinterpret_cast<const std::uint32_t*>(
            src.hi3_b2 + row * (src.k >> 3) + static_cast<std::int64_t>(kb) * 4);
        lo_s[sub] = make_uint2(interleave_lo2_u32(hl.x), interleave_lo2_u32(hl.y));
        b2_s[sub] = interleave_b1_u32(hb);
        sc_s[sub] = src.scales[row * k_blk + kb];
    }
    reinterpret_cast<uint4*>(base + 0)[lane] =
        make_uint4(lo_s[0].x, lo_s[0].y, lo_s[1].x, lo_s[1].y);
    reinterpret_cast<uint4*>(base + 512)[lane] =
        make_uint4(lo_s[2].x, lo_s[2].y, lo_s[3].x, lo_s[3].y);
    reinterpret_cast<uint4*>(base + 1024)[lane] =
        make_uint4(b2_s[0], b2_s[1], b2_s[2], b2_s[3]);
    reinterpret_cast<std::uint32_t*>(base + 1536)[lane] =
        static_cast<std::uint32_t>(sc_s[0]) | (static_cast<std::uint32_t>(sc_s[1]) << 8) |
        (static_cast<std::uint32_t>(sc_s[2]) << 16) | (static_cast<std::uint32_t>(sc_s[3]) << 24);
}

__global__ __launch_bounds__(256) void pack_q6_split_lo3_rows_kernel(
    Q6SplitWeight src, std::uint8_t* __restrict__ dst_std, std::uint8_t* __restrict__ dst_int) {
    const std::int32_t k32_tot = src.k >> 10;
    const std::int32_t k_blk   = src.k >> 5;
    const std::int64_t total   = static_cast<std::int64_t>(src.n) * k32_tot * 32;
    const std::int64_t idx     = static_cast<std::int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int lane           = static_cast<int>(idx & 31);
    const std::int64_t rc    = idx >> 5;
    const std::int64_t row   = rc / k32_tot;
    const std::int32_t k32   = static_cast<std::int32_t>(rc % k32_tot);
    const std::int32_t kb    = k32 * 32 + lane;

    const uint2 ll        = *reinterpret_cast<const uint2*>(
        src.lo3_lo2 + row * (src.k >> 2) + static_cast<std::int64_t>(kb) * 8);
    const std::uint32_t lb = *reinterpret_cast<const std::uint32_t*>(
        src.lo3_b2 + row * (src.k >> 3) + static_cast<std::int64_t>(kb) * 4);
    const std::uint8_t sc = src.scales[row * k_blk + kb];

    if (dst_std != nullptr) {
        std::uint8_t* ps = dst_std + rc * 416;
        reinterpret_cast<uint2*>(ps)[lane]               = ll;
        reinterpret_cast<std::uint32_t*>(ps + 256)[lane] = lb;
        (ps + 384)[lane]                                 = sc;
    }
    if (dst_int != nullptr) {
        std::uint8_t* pi = dst_int + rc * 416;
        reinterpret_cast<uint2*>(pi)[lane] =
            make_uint2(interleave_lo2_u32(ll.x), interleave_lo2_u32(ll.y));
        reinterpret_cast<std::uint32_t*>(pi + 256)[lane] = interleave_b1_u32(lb);
        (pi + 384)[lane]                                 = sc;
    }
}

}  // namespace

void pack_q5_aligned8x16(const Q5Weight& src, std::uint8_t* dst, cudaStream_t stream) {
    if (src.n <= 0 || src.k <= 0) return;
    if ((src.n & 7) != 0 || (src.k & 511) != 0) {
        throw std::invalid_argument("pack_q5_aligned8x16: requires n % 8 == 0 and k % 512 == 0");
    }
    const std::int64_t total = static_cast<std::int64_t>(src.n >> 3) * (src.k >> 9) * 32;
    const auto grid          = static_cast<unsigned int>((total + 255) / 256);
    pack_q5_aligned8x16_kernel<<<grid, 256, 0, stream>>>(src, dst);
    CUDA_CHECK(cudaGetLastError());
}

void pack_q6_split_sb8x16(const Q6SplitWeight& src, std::uint8_t* hi3_sb8x16_dst,
                          std::uint8_t* lo3_row_std_dst, std::uint8_t* lo3_row_int_dst,
                          cudaStream_t stream) {
    if (src.n <= 0 || src.k <= 0) return;
    if (hi3_sb8x16_dst != nullptr) {
        if ((src.n & 7) != 0 || (src.k & 511) != 0) {
            throw std::invalid_argument(
                "pack_q6_split_sb8x16: hi3_sb8x16 requires n % 8 == 0 and k % 512 == 0");
        }
        const std::int64_t total = static_cast<std::int64_t>(src.n >> 3) * (src.k >> 9) * 32;
        const auto grid          = static_cast<unsigned int>((total + 255) / 256);
        pack_q6_split_hi3_sb8x16_kernel<<<grid, 256, 0, stream>>>(src, hi3_sb8x16_dst);
        CUDA_CHECK(cudaGetLastError());
    }
    if (lo3_row_std_dst != nullptr || lo3_row_int_dst != nullptr) {
        if ((src.k & 1023) != 0) {
            throw std::invalid_argument("pack_q6_split_sb8x16: lo3_row requires k % 1024 == 0");
        }
        const std::int64_t total = static_cast<std::int64_t>(src.n) * (src.k >> 10) * 32;
        const auto grid          = static_cast<unsigned int>((total + 255) / 256);
        pack_q6_split_lo3_rows_kernel<<<grid, 256, 0, stream>>>(src, lo3_row_std_dst,
                                                                lo3_row_int_dst);
        CUDA_CHECK(cudaGetLastError());
    }
}

namespace {

// Transpose [n][k/32] UE8M0 scales into [k/64][align8(n)][2] so every 64-K panel's B scales
// across BN rows are contiguous and 16-byte aligned (zero-padded for n <= row < align8(n)).
__global__ __launch_bounds__(256) void pack_mxfp8_scales_kpanel_kernel(
    const std::uint8_t* __restrict__ src, std::int32_t n, std::int32_t k_panels,
    std::int32_t n_pad, std::uint8_t* __restrict__ dst) {
    const std::int64_t total = static_cast<std::int64_t>(k_panels) * n_pad;
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const std::int32_t kp  = static_cast<std::int32_t>(idx / n_pad);
    const std::int32_t row = static_cast<std::int32_t>(idx - static_cast<std::int64_t>(kp) * n_pad);
    std::uint16_t pair     = 0u;
    if (row < n) {
        const std::int64_t k_blocks = static_cast<std::int64_t>(k_panels) * 2;
        pair = *reinterpret_cast<const std::uint16_t*>(src + static_cast<std::int64_t>(row) * k_blocks +
                                                       static_cast<std::int64_t>(kp) * 2);
    }
    reinterpret_cast<std::uint16_t*>(dst)[idx] = pair;
}

}  // namespace

std::size_t mxfp8_scales_kpanel_bytes(std::int32_t n, std::int32_t k) noexcept {
    if (n <= 0 || k <= 0 || (k & 63) != 0) return 0u;
    const std::size_t n_pad    = (static_cast<std::size_t>(n) + 7u) & ~std::size_t{7u};
    const std::size_t k_panels = static_cast<std::size_t>(k >> 6);
    return k_panels * n_pad * 2u;
}

void pack_mxfp8_scales_kpanel(const std::uint8_t* scales_rowmajor, std::int32_t n, std::int32_t k,
                              std::uint8_t* scales_kpanel_out, cudaStream_t stream) {
    if (n <= 0 || k <= 0 || scales_kpanel_out == nullptr) return;
    if ((k & 63) != 0) {
        throw std::invalid_argument("pack_mxfp8_scales_kpanel: k % 64 != 0");
    }
    const std::int32_t n_pad    = (n + 7) & ~7;
    const std::int32_t k_panels = k >> 6;
    const std::int64_t total    = static_cast<std::int64_t>(k_panels) * n_pad;
    const auto grid             = static_cast<unsigned int>((total + 255) / 256);
    pack_mxfp8_scales_kpanel_kernel<<<grid, 256, 0, stream>>>(
        scales_rowmajor, n, k_panels, n_pad, scales_kpanel_out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::kernels
