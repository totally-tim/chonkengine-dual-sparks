// Startup GPU quantizers for Mistral 5 Nano OCP MXFP8 weights (block-32 UE8M0).
#include "core/device.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/linear/linear.h"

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

__global__ __launch_bounds__(256) void quantize_auto_mxfp4_kernel(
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
    const std::uint8_t e8 = mx::amax_to_ue8m0_e2m1(local_max, inv_sc);

    std::uint8_t packed4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t lo = mx::f32_to_e2m1_nibble(vals[2 * i] * inv_sc);
        const std::uint8_t hi = mx::f32_to_e2m1_nibble(vals[2 * i + 1] * inv_sc);
        packed4[i]            = static_cast<std::uint8_t>(lo | (hi << 4));
    }
    *reinterpret_cast<std::uint32_t*>(codes_out + (base >> 1)) =
        *reinterpret_cast<const std::uint32_t*>(packed4);
    if (sub == 0) {
        scales_out[blk] = e8;
    }
}

}  // namespace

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

void quantize_bf16_to_mxfp4_auto(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                                 std::uint8_t* codes_out, std::uint8_t* scales_out,
                                 cudaStream_t stream) {
    if (n <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("quantize_bf16_to_mxfp4_auto: k % 32 != 0");
    const std::int64_t total_blocks = static_cast<std::int64_t>(n) * (k >> 5);
    constexpr int kBlocksPerCta     = 256 / 4;
    const auto grid = static_cast<unsigned int>((total_blocks + kBlocksPerCta - 1) / kBlocksPerCta);
    quantize_auto_mxfp4_kernel<<<grid, 256, 0, stream>>>(src, n, k, codes_out, scales_out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::kernels
