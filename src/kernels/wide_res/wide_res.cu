#include "kernels/wide_res/wide_res.h"

#include "core/device.h"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

constexpr int kH        = dims::kHidden;    // 3072
constexpr int kS        = dims::kStreams;   // 3
constexpr int kThreads  = 384;              // 12 warps; 3072 / 384 = 8 elems/thread (1 uint4 = 8 BF16!)
constexpr int kWarps    = kThreads / 32;    // 12
constexpr int kElemPerT = kH / kThreads;    // 8

static_assert(kH == 3072 && kS == 3 && kH % kThreads == 0 && kElemPerT == 8);

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Exact OCP MXFP8 block-32 UE8M0 quantization across 4 consecutive threads (4 x 8 = 32 elements).
// Matches _rms_norm_store in vllm/models/mistral/mistral_large5/nvidia/wide_residual.py.
__device__ __forceinline__ void quantize_block32_mxfp8(
    const float (&vals)[8], int lane, std::uint8_t* __restrict__ q_row,
    std::uint8_t* __restrict__ s_row, int col_base) {
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        local_max = fmaxf(local_max, fabsf(vals[i]));
    }
    // Reduce across 4-thread sub-group (lanes 4g .. 4g+3 cover 32 contiguous columns!).
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

    const float raw_scale  = local_max * (1.0f / 448.0f);
    const std::uint32_t b  = __float_as_uint(raw_scale);
    const std::uint32_t e  = (b >> 23) & 0xFFu;
    const std::uint32_t m  = b & 0x7FFFFFu;
    const std::uint32_t up = (m != 0u) && ((e != 0u) || (m > 0x400000u)) ? 1u : 0u;
    const std::uint32_t e8 = min(e + up, 254u);
    const float inv_scale  = (e8 == 0u) ? 0.0f : __uint_as_float((254u - e8) << 23);

    std::uint8_t q8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float scaled = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        q8[i]              = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(
            scaled, __NV_SATFINITE, __NV_E4M3));
    }
    *reinterpret_cast<uint2*>(q_row + col_base) = *reinterpret_cast<const uint2*>(q8);
    if ((lane & 3) == 0) {
        s_row[col_base >> 5] = static_cast<std::uint8_t>(e8);
    }
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < kWarps) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, off);
        }
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void finish_read_norm(
    float (&mix)[8], const float* __restrict__ norm_w, float eps,
    __nv_bfloat16* __restrict__ out_bf16, std::uint8_t* __restrict__ out_q,
    std::uint8_t* __restrict__ out_s, int col_base, int lane, float* smem) {
    float sq = 0.0f;
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        // Match wide_residual.py: x = mix.to(bf16).to(f32)
        const __nv_bfloat16 xb = __float2bfloat16_rn(mix[i]);
        x[i]                   = __bfloat162float(xb);
        sq += x[i] * x[i];
    }
    const float total_sq = block_reduce_sum(sq, smem);
    const float inv_rms  = rsqrtf(total_sq * (1.0f / static_cast<float>(kH)) + eps);

    const float4 w0 = *reinterpret_cast<const float4*>(norm_w + col_base);
    const float4 w1 = *reinterpret_cast<const float4*>(norm_w + col_base + 4);
    const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    __nv_bfloat16 out_b[8];
    float out_f[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_b[i] = __float2bfloat16_rn(x[i] * inv_rms * w[i]);
        out_f[i] = __bfloat162float(out_b[i]);
    }
    if (out_bf16 != nullptr) {
        *reinterpret_cast<uint4*>(out_bf16 + col_base) = *reinterpret_cast<const uint4*>(out_b);
    }
    if (out_q != nullptr && out_s != nullptr) {
        quantize_block32_mxfp8(out_f, lane, out_q, out_s, col_base);
    }
}

template <bool DoWrite, bool ExtraUpdate, bool DoRead1, bool DoRead2>
__global__ __launch_bounds__(kThreads) void wide_res_fused_kernel(
    __nv_bfloat16* __restrict__ X, WideResWriteParams w, WideResReadParams r1,
    WideResReadParams r2) {
    pdl_wait();
    pdl_trigger();

    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid & 31;
    const int col_base   = tid * 8;

    __shared__ float smem1[kWarps];
    __shared__ float smem2[kWarps];

    float upd[8];
    if constexpr (DoWrite) {
        const uint4 u_raw = *reinterpret_cast<const uint4*>(
            pdl_coherent(w.update) + t * kH + col_base);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u_raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(u2[i]);
            upd[2 * i]     = f.x;
            upd[2 * i + 1] = f.y;
        }
        if constexpr (ExtraUpdate) {
            const uint4 e_raw = *reinterpret_cast<const uint4*>(
                pdl_coherent(w.extra_update) + t * kH + col_base);
            const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&e_raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(e2[i]);
                upd[2 * i] += f.x;
                upd[2 * i + 1] += f.y;
            }
        }
    }

    float mix1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float mix2[8] = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll
    for (int s = 0; s < kS; ++s) {
        __nv_bfloat16* x_ptr = X + (t * kS + s) * kH + col_base;
        uint4 x_raw          = *reinterpret_cast<const uint4*>(x_ptr);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
        float xv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(x2[i]);
            xv[2 * i]      = f.x;
            xv[2 * i + 1]  = f.y;
        }

        if constexpr (DoWrite) {
            const float wr  = fast_sigmoid(w.write_logit[s]) * 2.0f;
            const float ret = fmaf(fast_sigmoid(-w.retention_logit[s]), -w.max_forget, 1.0f);
            __nv_bfloat16 out_b[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __nv_bfloat16 b = __float2bfloat16_rn(fmaf(upd[i], wr, xv[i] * ret));
                out_b[i]              = b;
                xv[i]                 = __bfloat162float(b);
            }
            *reinterpret_cast<uint4*>(x_ptr) = *reinterpret_cast<const uint4*>(out_b);
        }

        if constexpr (DoRead1) {
            const float fac = __bfloat162float(__float2bfloat16_rn(fast_sigmoid(r1.read_logit[s])));
#pragma unroll
            for (int i = 0; i < 8; ++i) mix1[i] = fmaf(fac, xv[i], mix1[i]);
        }
        if constexpr (DoRead2) {
            const float fac = __bfloat162float(__float2bfloat16_rn(fast_sigmoid(r2.read_logit[s])));
#pragma unroll
            for (int i = 0; i < 8; ++i) mix2[i] = fmaf(fac, xv[i], mix2[i]);
        }
    }

    if constexpr (DoRead1) {
        finish_read_norm(
            mix1, r1.norm_weight, r1.rms_eps,
            r1.out_bf16 ? r1.out_bf16 + t * kH : nullptr,
            r1.out_mx_codes ? r1.out_mx_codes + t * kH : nullptr,
            r1.out_mx_scales ? r1.out_mx_scales + t * (kH / 32) : nullptr,
            col_base, lane, smem1);
    }
    if constexpr (DoRead2) {
        finish_read_norm(
            mix2, r2.norm_weight, r2.rms_eps,
            r2.out_bf16 ? r2.out_bf16 + t * kH : nullptr,
            r2.out_mx_codes ? r2.out_mx_codes + t * kH : nullptr,
            r2.out_mx_scales ? r2.out_mx_scales + t * (kH / 32) : nullptr,
            col_base, lane, smem2);
    }
}

__global__ __launch_bounds__(kThreads) void wide_res_embed_gather_kernel(
    const uint4* __restrict__ table, const std::int32_t* __restrict__ tokens,
    uint4* __restrict__ X, uint4* __restrict__ emb) {
    pdl_wait();
    pdl_trigger();
    const std::int64_t t   = static_cast<std::int64_t>(blockIdx.x);
    const int chunk        = static_cast<int>(threadIdx.x);
    const std::int64_t row = pdl_coherent(tokens)[t];
    const uint4 packed     = table[row * kThreads + chunk];
    if (emb != nullptr) emb[t * kThreads + chunk] = packed;
    if (X != nullptr) {
#pragma unroll
        for (int s = 0; s < kS; ++s) {
            X[(t * kS + s) * kThreads + chunk] = packed;
        }
    }
}

__global__ __launch_bounds__(kThreads) void wide_res_vision_scatter_kernel(
    const uint4* __restrict__ embeds, const std::int32_t* __restrict__ chunk_pos,
    uint4* __restrict__ X) {
    const std::int64_t i   = static_cast<std::int64_t>(blockIdx.x);
    const int chunk        = static_cast<int>(threadIdx.x);
    const std::int64_t pos = chunk_pos[i];
    const uint4 packed     = embeds[i * kThreads + chunk];
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        X[(pos * kS + s) * kThreads + chunk] = packed;
    }
}

}  // namespace

void wide_res_write_read_norm(__nv_bfloat16* X, std::int32_t T, const WideResWriteParams& write,
                              const WideResReadParams& read1, const WideResReadParams& read2,
                              cudaStream_t stream) {
    if (T <= 0) return;
    const bool do_w  = write.update != nullptr;
    const bool do_ex = do_w && write.extra_update != nullptr;
    const bool do_r1 = read1.read_logit != nullptr && read1.norm_weight != nullptr;
    const bool do_r2 = read2.read_logit != nullptr && read2.norm_weight != nullptr;
    if (!do_w && !do_r1 && !do_r2) return;

    auto launch = [&]<bool W, bool EX, bool R1, bool R2>() {
        CUDA_CHECK(pdl_launch(wide_res_fused_kernel<W, EX, R1, R2>,
                              dim3(static_cast<unsigned int>(T)), dim3(kThreads), 0, stream,
                              X, write, read1, read2));
    };

    if (do_w) {
        if (do_ex) {
            if (do_r1 && do_r2)      launch.template operator()<true, true, true, true>();
            else if (do_r1)          launch.template operator()<true, true, true, false>();
            else                     launch.template operator()<true, true, false, false>();
        } else {
            if (do_r1 && do_r2)      launch.template operator()<true, false, true, true>();
            else if (do_r1)          launch.template operator()<true, false, true, false>();
            else                     launch.template operator()<true, false, false, false>();
        }
    } else {
        if (do_r1 && do_r2)          launch.template operator()<false, false, true, true>();
        else if (do_r1)              launch.template operator()<false, false, true, false>();
    }
}

void wide_res_embed_gather(const __nv_bfloat16* table, const std::int32_t* tokens, std::int32_t T,
                           __nv_bfloat16* X, __nv_bfloat16* emb, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(wide_res_embed_gather_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(kThreads), 0, stream, reinterpret_cast<const uint4*>(table), tokens,
                          reinterpret_cast<uint4*>(X), reinterpret_cast<uint4*>(emb)));
}

void wide_res_vision_scatter(const __nv_bfloat16* embeds, const std::int32_t* chunk_pos,
                             std::int32_t count, __nv_bfloat16* X, cudaStream_t stream) {
    if (count <= 0) return;
    wide_res_vision_scatter_kernel<<<static_cast<unsigned int>(count), kThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(embeds), chunk_pos, reinterpret_cast<uint4*>(X));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::kernels
