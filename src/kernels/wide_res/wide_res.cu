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

constexpr int kH            = dims::kHidden;    // 3072
constexpr int kS            = dims::kStreams;   // 3
constexpr int kThreads      = 384;              // 12 warps; 3072 / 384 = 8 elems/thread (1 uint4 = 8 BF16)
constexpr int kWarps        = kThreads / 32;    // 12
constexpr int kElemPerT     = kH / kThreads;    // 8
constexpr std::int32_t kStreamXMinT = 512;      // X >= 9 MiB: bypass L2 on X & r2 to keep r1 hot

static_assert(kH == 3072 && kS == 3 && kH % kThreads == 0 && kElemPerT == 8);

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ float4 ld_nc_f4(const float* ptr) {
    float4 v;
    asm volatile("ld.global.nc.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_nc_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.nc.f32 %0, [%1];"
                 : "=f"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void unpack_u4_to_f32(uint4 v, float (&out)[8]) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
}

// Exact OCP MXFP8 block-32 UE8M0 quantization across 4 consecutive threads (4 x 8 = 32 elements).
// Matches _rms_norm_store in vllm/models/mistral/mistral_large5/nvidia/wide_residual.py.
__device__ __forceinline__ void quantize_block32_mxfp8(
    const float (&vals)[8], int lane, std::uint8_t* __restrict__ q_row,
    std::uint8_t* __restrict__ s_row, int col_base) {
    float local_max = fmaxf(
        fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3]))),
        fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7]))));
    // Reduce across 4-thread sub-group (lanes 4g .. 4g+3 cover 32 contiguous columns).
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

    const float raw_scale  = local_max * (1.0f / 448.0f);
    const std::uint32_t b  = __float_as_uint(raw_scale);
    const std::uint32_t e  = (b >> 23) & 0xFFu;
    const std::uint32_t m  = b & 0x7FFFFFu;
    const std::uint32_t up = (m != 0u) && ((e != 0u) || (m > 0x400000u)) ? 1u : 0u;
    const std::uint32_t e8 = min(e + up, 254u);
    const float inv_scale  = (e8 == 0u) ? 0.0f : __uint_as_float((254u - e8) << 23);

    const std::uint16_t p0 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(vals[0] * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(vals[1] * inv_scale, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p1 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(vals[2] * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(vals[3] * inv_scale, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p2 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(vals[4] * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(vals[5] * inv_scale, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p3 = __nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(vals[6] * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(vals[7] * inv_scale, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint2*>(q_row + col_base) = make_uint2(
        static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16),
        static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16));
    if ((lane & 3) == 0) {
        s_row[col_base >> 5] = static_cast<std::uint8_t>(e8);
    }
}

template <bool StreamOut>
__device__ __forceinline__ void store_read_norm_out(
    const float (&x)[8], float total_sq, const WideResReadParams& r, std::int64_t t,
    int col_base, int lane) {
    const float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(kH)) + r.rms_eps);
    const float4 w0     = ld_nc_f4(r.norm_weight + col_base);
    const float4 w1     = ld_nc_f4(r.norm_weight + col_base + 4);
    const float w[8]    = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(x[0] * inv_rms * w[0], x[1] * inv_rms * w[1]));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(x[2] * inv_rms * w[2], x[3] * inv_rms * w[3]));
    const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(x[4] * inv_rms * w[4], x[5] * inv_rms * w[5]));
    const __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(x[6] * inv_rms * w[6], x[7] * inv_rms * w[7]));
    const uint4 packed = make_uint4(
        *reinterpret_cast<const std::uint32_t*>(&b0),
        *reinterpret_cast<const std::uint32_t*>(&b1),
        *reinterpret_cast<const std::uint32_t*>(&b2),
        *reinterpret_cast<const std::uint32_t*>(&b3));

    if (r.out_bf16 != nullptr) {
        auto* dst = r.out_bf16 + t * kH + col_base;
        if constexpr (StreamOut) {
            st_cs_u4(dst, packed);
        } else {
            *reinterpret_cast<uint4*>(dst) = packed;
        }
    }
    if (r.out_mx_codes != nullptr && r.out_mx_scales != nullptr) {
        float out_f[8];
        unpack_u4_to_f32(packed, out_f);
        quantize_block32_mxfp8(out_f, lane, r.out_mx_codes + t * kH,
                               r.out_mx_scales + t * (kH / 32), col_base);
    }
}

template <bool DoWrite, bool ExtraUpdate, bool DoRead1, bool DoRead2, bool StreamX>
__global__ __launch_bounds__(kThreads, DoRead2 ? 3 : 4) void wide_res_fused_kernel(
    __nv_bfloat16* __restrict__ X, WideResWriteParams w, WideResReadParams r1,
    WideResReadParams r2) {
    pdl_wait();
    X = pdl_coherent(X);
    if constexpr (DoWrite) {
        w.update = pdl_coherent(w.update);
        if constexpr (ExtraUpdate) {
            w.extra_update = pdl_coherent(w.extra_update);
        }
    }
    pdl_trigger();

    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid & 31;
    const int warp       = tid >> 5;
    const int col_base   = tid * 8;

    __shared__ float s_wr[kS];
    __shared__ float s_ret[kS];
    __shared__ float s_f1[DoRead1 ? kS : 1];
    __shared__ float s_f2[DoRead2 ? kS : 1];
    __shared__ float smem1[DoRead1 ? kWarps : 1];
    __shared__ float smem2[DoRead2 ? kWarps : 1];

    if (tid < kS) {
        if constexpr (DoWrite) {
            s_wr[tid]  = fast_sigmoid(ld_nc_f32(w.write_logit + tid)) * 2.0f;
            s_ret[tid] = fmaf(fast_sigmoid(-ld_nc_f32(w.retention_logit + tid)), -w.max_forget, 1.0f);
        }
        if constexpr (DoRead1) {
            s_f1[tid] = __bfloat162float(__float2bfloat16_rn(fast_sigmoid(ld_nc_f32(r1.read_logit + tid))));
        }
        if constexpr (DoRead2) {
            s_f2[tid] = __bfloat162float(__float2bfloat16_rn(fast_sigmoid(ld_nc_f32(r2.read_logit + tid))));
        }
    }
    __syncthreads();

    float upd[8];
    if constexpr (DoWrite) {
        const auto* u_ptr = w.update + t * kH + col_base;
        const uint4 u_raw = StreamX ? ld_cs_u4(u_ptr) : *reinterpret_cast<const uint4*>(u_ptr);
        unpack_u4_to_f32(u_raw, upd);
        if constexpr (ExtraUpdate) {
            const auto* e_ptr = w.extra_update + t * kH + col_base;
            const uint4 e_raw = StreamX ? ld_cs_u4(e_ptr) : *reinterpret_cast<const uint4*>(e_ptr);
            float ext[8];
            unpack_u4_to_f32(e_raw, ext);
#pragma unroll
            for (int i = 0; i < 8; ++i) upd[i] += ext[i];
        }
    }

    float mix1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float mix2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int s = 0; s < kS; ++s) {
        __nv_bfloat16* x_ptr = X + (t * kS + s) * kH + col_base;
        const uint4 x_raw    = StreamX ? ld_cs_u4(x_ptr) : *reinterpret_cast<const uint4*>(x_ptr);
        float xv[8];
        unpack_u4_to_f32(x_raw, xv);

        if constexpr (DoWrite) {
            const float wr  = s_wr[s];
            const float ret = s_ret[s];
            const __nv_bfloat162 b0 = __float22bfloat162_rn(
                make_float2(fmaf(upd[0], wr, xv[0] * ret), fmaf(upd[1], wr, xv[1] * ret)));
            const __nv_bfloat162 b1 = __float22bfloat162_rn(
                make_float2(fmaf(upd[2], wr, xv[2] * ret), fmaf(upd[3], wr, xv[3] * ret)));
            const __nv_bfloat162 b2 = __float22bfloat162_rn(
                make_float2(fmaf(upd[4], wr, xv[4] * ret), fmaf(upd[5], wr, xv[5] * ret)));
            const __nv_bfloat162 b3 = __float22bfloat162_rn(
                make_float2(fmaf(upd[6], wr, xv[6] * ret), fmaf(upd[7], wr, xv[7] * ret)));
            const uint4 out_packed = make_uint4(
                *reinterpret_cast<const std::uint32_t*>(&b0),
                *reinterpret_cast<const std::uint32_t*>(&b1),
                *reinterpret_cast<const std::uint32_t*>(&b2),
                *reinterpret_cast<const std::uint32_t*>(&b3));
            if constexpr (StreamX) {
                st_cs_u4(x_ptr, out_packed);
            } else {
                *reinterpret_cast<uint4*>(x_ptr) = out_packed;
            }
            if constexpr (DoRead1 || DoRead2) {
                unpack_u4_to_f32(out_packed, xv);
            }
        }

        if constexpr (DoRead1) {
            const float fac = s_f1[s];
#pragma unroll
            for (int i = 0; i < 8; ++i) mix1[i] = fmaf(fac, xv[i], mix1[i]);
        }
        if constexpr (DoRead2) {
            const float fac = s_f2[s];
#pragma unroll
            for (int i = 0; i < 8; ++i) mix2[i] = fmaf(fac, xv[i], mix2[i]);
        }
    }

    if constexpr (DoRead1 && DoRead2) {
        float sq1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 xb = __float2bfloat16_rn(mix1[i]);
            mix1[i]                = __bfloat162float(xb);
            sq1 += mix1[i] * mix1[i];
        }
        float sq2 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 xb = __float2bfloat16_rn(mix2[i]);
            mix2[i]                = __bfloat162float(xb);
            sq2 += mix2[i] * mix2[i];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq1 += __shfl_down_sync(0xffffffffu, sq1, off);
            sq2 += __shfl_down_sync(0xffffffffu, sq2, off);
        }
        if (lane == 0) {
            smem1[warp] = sq1;
            smem2[warp] = sq2;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWarps) ? smem1[lane] : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) smem1[0] = v;
        } else if (warp == 1) {
            float v = (lane < kWarps) ? smem2[lane] : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) smem2[0] = v;
        }
        __syncthreads();
        store_read_norm_out<false>(mix1, smem1[0], r1, t, col_base, lane);
        store_read_norm_out<StreamX>(mix2, smem2[0], r2, t, col_base, lane);
    } else if constexpr (DoRead1) {
        float sq1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 xb = __float2bfloat16_rn(mix1[i]);
            mix1[i]                = __bfloat162float(xb);
            sq1 += mix1[i] * mix1[i];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq1 += __shfl_down_sync(0xffffffffu, sq1, off);
        }
        if (lane == 0) smem1[warp] = sq1;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWarps) ? smem1[lane] : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) smem1[0] = v;
        }
        __syncthreads();
        store_read_norm_out<false>(mix1, smem1[0], r1, t, col_base, lane);
    }
}

template <bool StreamX>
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
            uint4* dst = X + (t * kS + s) * kThreads + chunk;
            if constexpr (StreamX) {
                st_cs_u4(dst, packed);
            } else {
                *dst = packed;
            }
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
    WideResReadParams r1 = read1;
    WideResReadParams r2 = read2;
    if ((r1.read_logit == nullptr || r1.norm_weight == nullptr) &&
        (r2.read_logit != nullptr && r2.norm_weight != nullptr)) {
        r1 = r2;
        r2 = {};
    }
    const bool do_r1   = r1.read_logit != nullptr && r1.norm_weight != nullptr;
    const bool do_r2   = r2.read_logit != nullptr && r2.norm_weight != nullptr;
    if (!do_w && !do_r1 && !do_r2) return;
    const bool stream_x = (T >= kStreamXMinT);

    auto launch = [&]<bool W, bool EX, bool R1, bool R2>() {
        if (stream_x) {
            CUDA_CHECK(pdl_launch(wide_res_fused_kernel<W, EX, R1, R2, true>,
                                  dim3(static_cast<unsigned int>(T)), dim3(kThreads), 0, stream,
                                  X, write, r1, r2));
        } else {
            CUDA_CHECK(pdl_launch(wide_res_fused_kernel<W, EX, R1, R2, false>,
                                  dim3(static_cast<unsigned int>(T)), dim3(kThreads), 0, stream,
                                  X, write, r1, r2));
        }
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
    if (T >= kStreamXMinT) {
        CUDA_CHECK(pdl_launch(wide_res_embed_gather_kernel<true>, dim3(static_cast<unsigned int>(T)),
                              dim3(kThreads), 0, stream, reinterpret_cast<const uint4*>(table),
                              tokens, reinterpret_cast<uint4*>(X), reinterpret_cast<uint4*>(emb)));
    } else {
        CUDA_CHECK(pdl_launch(wide_res_embed_gather_kernel<false>, dim3(static_cast<unsigned int>(T)),
                              dim3(kThreads), 0, stream, reinterpret_cast<const uint4*>(table),
                              tokens, reinterpret_cast<uint4*>(X), reinterpret_cast<uint4*>(emb)));
    }
}

void wide_res_vision_scatter(const __nv_bfloat16* embeds, const std::int32_t* chunk_pos,
                             std::int32_t count, __nv_bfloat16* X, cudaStream_t stream) {
    if (count <= 0) return;
    wide_res_vision_scatter_kernel<<<static_cast<unsigned int>(count), kThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(embeds), chunk_pos, reinterpret_cast<uint4*>(X));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::kernels
