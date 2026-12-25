#pragma once

#include "core/model_dims.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/dsa/dsa.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstring>

namespace chonkengine::kernels {

// Local arrays may only have element alignment. Form the packed register
// without dereferencing a more strictly aligned vector pointer.
template <class V, class T, int N>
__device__ __forceinline__ V pack_dsa_vector(const T (&elements)[N]) {
    static_assert(sizeof(V) == sizeof(elements));
    V value;
    memcpy(&value, elements, sizeof(value));
    return value;
}

__device__ __forceinline__ float4 decode_e4m3x4(std::uint32_t bits) {
    const auto lo   = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(bits));
    const auto hi   = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(bits >> 16));
    const float2 a  = __half22float2(load_vec<__half2>(&lo));
    const float2 b  = __half22float2(load_vec<__half2>(&hi));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 load_e4m3x4(const std::uint8_t* src) {
    return decode_e4m3x4(load_vec<std::uint32_t>(src));
}

__device__ __forceinline__ float dsa_ue8m0_pow2_scale(float amax) {
    constexpr float kAmaxFloor = 1e-10f;
    amax = fmaxf(amax, kAmaxFloor);
    const float raw          = amax * (1.0f / 448.0f);
    const std::uint32_t bits = (__float_as_uint(raw) + 0x7FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

// Single shared implementation of indexer Q FP8 quant + K LayerNorm(128, 1e-6) + FP8 cache write,
// used by both standalone `dsa_indexer_prepare*` and fused `dsa_kv_and_indexer_prepare*`.
//   warp 0..3 -> quantize Q heads 0..3 (128 dims each, 4 elems/lane) + compute w_eff[h]
//   warp 4    -> LayerNorm(128, 1e-6) on K + BF16 round + FP8 quant + paged cache write
__device__ __forceinline__ void dsa_indexer_prepare_one(
    const __nv_bfloat16* q_row, const __nv_bfloat16* kw_row,
    const float* k_norm_w, const float* k_norm_b, std::int32_t phys_page, std::int32_t page_off,
    const DsaIndexerCache& cache, std::uint8_t* q_fp8_row, float* w_eff_row, int warp, int lane) {
    constexpr int kH            = dims::kIndexerHeads;    // 4
    constexpr int kD            = dims::kIndexerHeadDim;  // 128
    constexpr float kWScale     = 0.04419417382415922f;   // 1 / sqrt(128 * 4)

    if (warp < kH) {
        const __nv_bfloat16* qh = q_row + warp * kD + lane * 4;
        float vals[4];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vals[i] = __bfloat162float(qh[i]);
            amax    = fmaxf(amax, fabsf(vals[i]));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float q_sc = dsa_ue8m0_pow2_scale(amax);
        const float inv  = (q_sc == 0.0f) ? 0.0f : (1.0f / q_sc);
        std::uint8_t q4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = fminf(fmaxf(vals[i] * inv, -448.0f), 448.0f);
            q4[i]         = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
        }
        *reinterpret_cast<std::uint32_t*>(q_fp8_row + warp * kD + lane * 4) =
            pack_dsa_vector<std::uint32_t>(q4);
        if (lane == 0) {
            const float w_raw = __bfloat162float(kw_row[kD + warp]);
            w_eff_row[warp]   = w_raw * q_sc * kWScale;
        }
        return;
    }

    // Warp 4: LayerNorm(128, 1e-6) on K -> BF16 -> FP8 quant -> paged cache.
    if (phys_page < 0) return;
    const __nv_bfloat16* kh = kw_row + lane * 4;
    float v[4];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(kh[i]);
        sum += v[i];
    }
    const float mean = warp_sum(sum) * (1.0f / static_cast<float>(kD));
    float var        = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] -= mean;
        var += v[i] * v[i];
    }
    const float inv_std = rsqrtf(warp_sum(var) * (1.0f / static_cast<float>(kD)) +
                                 dims::kIndexerNormEps);

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d    = lane * 4 + i;
        const float yn = v[i] * inv_std * k_norm_w[d] + k_norm_b[d];
        v[i]           = __bfloat162float(__float2bfloat16_rn(yn));
        amax           = fmaxf(amax, fabsf(v[i]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float k_sc = dsa_ue8m0_pow2_scale(amax);
    const float inv  = (k_sc == 0.0f) ? 0.0f : (1.0f / k_sc);
    std::uint8_t k4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float s = fminf(fmaxf(v[i] * inv, -448.0f), 448.0f);
        k4[i]         = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
    }
    const std::int64_t slot = static_cast<std::int64_t>(phys_page) * kDsaPageTokens + page_off;
    *reinterpret_cast<std::uint32_t*>(cache.k_fp8 + slot * kD + lane * 4) =
        pack_dsa_vector<std::uint32_t>(k4);
    if (lane == 0) {
        cache.k_scale[slot] = k_sc;
    }
}

}  // namespace chonkengine::kernels
