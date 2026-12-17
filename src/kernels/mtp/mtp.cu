#include "kernels/mtp/mtp.h"

#include "core/device.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace chonkengine::kernels {
namespace {

constexpr int kH       = dims::kHidden;  // 3072
constexpr int kThreads = 384;            // 12 warps x 8 elems = 3072
constexpr int kWarps   = 12;

__device__ __forceinline__ float block_sum_12(float v, float* smem) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < kWarps) ? smem[lane] : 0.0f;
        s       = warp_sum(s);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

__global__ __launch_bounds__(kThreads) void mtp_rms_norm_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ out, std::int32_t out_stride, std::int32_t out_col_off) {
    pdl_wait();
    pdl_trigger();
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int col        = static_cast<int>(threadIdx.x) * 8;

    const uint4 raw             = *reinterpret_cast<const uint4*>(pdl_coherent(x) + t * kH + col);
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
    __shared__ float smem[kWarps];
    const float inv = rsqrtf(block_sum_12(sq, smem) * (1.0f / static_cast<float>(kH)) + dims::kRmsEps);

    const float4 w0 = *reinterpret_cast<const float4*>(weight + col);
    const float4 w1 = *reinterpret_cast<const float4*>(weight + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv * wf[i]);
    *reinterpret_cast<uint4*>(out + t * out_stride + out_col_off + col) =
        *reinterpret_cast<const uint4*>(ob);
}

__global__ __launch_bounds__(kThreads) void mtp_add_rms_norm_kernel(
    __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update, const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int col        = static_cast<int>(threadIdx.x) * 8;

    const uint4 r_raw = *reinterpret_cast<const uint4*>(residual + t * kH + col);
    const uint4 u_raw = *reinterpret_cast<const uint4*>(pdl_coherent(update) + t * kH + col);
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&r_raw);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&u_raw);

    float v[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 rf = __bfloat1622float2(rp[i]);
        const float2 uf = __bfloat1622float2(up[i]);
        v[2 * i]        = rf.x + uf.x;
        v[2 * i + 1]    = rf.y + uf.y;
    }
    if (extra_update != nullptr) {
        const uint4 e_raw = *reinterpret_cast<const uint4*>(pdl_coherent(extra_update) + t * kH + col);
        const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&e_raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 ef = __bfloat1622float2(ep[i]);
            v[2 * i] += ef.x;
            v[2 * i + 1] += ef.y;
        }
    }

    __nv_bfloat16 rb[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        rb[i] = __float2bfloat16_rn(v[i]);
        v[i]  = __bfloat162float(rb[i]);
        sq += v[i] * v[i];
    }
    *reinterpret_cast<uint4*>(residual + t * kH + col) = *reinterpret_cast<const uint4*>(rb);

    __shared__ float smem[kWarps];
    const float inv = rsqrtf(block_sum_12(sq, smem) * (1.0f / static_cast<float>(kH)) + dims::kRmsEps);

    const float4 w0 = *reinterpret_cast<const float4*>(weight + col);
    const float4 w1 = *reinterpret_cast<const float4*>(weight + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv * wf[i]);
    *reinterpret_cast<uint4*>(out + t * kH + col) = *reinterpret_cast<const uint4*>(ob);
}

}  // namespace

void mtp_rms_norm(const __nv_bfloat16* x, const float* weight, std::int32_t T,
                  __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(mtp_rms_norm_kernel, dim3(static_cast<unsigned int>(T)), dim3(kThreads),
                          0, stream, x, weight, out, kH, 0));
}

void mtp_add_rms_norm(__nv_bfloat16* residual, const __nv_bfloat16* update,
                      const __nv_bfloat16* extra_update, const float* weight, std::int32_t T,
                      __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(mtp_add_rms_norm_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(kThreads), 0, stream, residual, update, extra_update, weight, out));
}

void mtp_prepare_input(const __nv_bfloat16* embed, const __nv_bfloat16* hidden,
                       const float* norm_e, const float* norm_h, std::int32_t T,
                       std::int32_t tp_size, std::int32_t tp_rank, __nv_bfloat16* out,
                       cudaStream_t stream) {
    if (T <= 0) return;
    if (tp_size == 1) {
        CUDA_CHECK(pdl_launch(mtp_rms_norm_kernel, dim3(static_cast<unsigned int>(T)),
                              dim3(kThreads), 0, stream, embed, norm_e, out, 2 * kH, 0));
        CUDA_CHECK(pdl_launch(mtp_rms_norm_kernel, dim3(static_cast<unsigned int>(T)),
                              dim3(kThreads), 0, stream, hidden, norm_h, out, 2 * kH, kH));
    } else if (tp_rank == 0) {
        CUDA_CHECK(pdl_launch(mtp_rms_norm_kernel, dim3(static_cast<unsigned int>(T)),
                              dim3(kThreads), 0, stream, embed, norm_e, out, kH, 0));
    } else {
        CUDA_CHECK(pdl_launch(mtp_rms_norm_kernel, dim3(static_cast<unsigned int>(T)),
                              dim3(kThreads), 0, stream, hidden, norm_h, out, kH, 0));
    }
}

}  // namespace chonkengine::kernels
