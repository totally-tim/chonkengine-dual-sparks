#include "kernels/vision/vision.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/warp.cuh"
#include "kernels/vision/vision_dims.h"

#include <cublasLt.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <map>
#include <math_constants.h>
#include <stdexcept>
#include <string>
#include <tuple>

namespace chonkengine::kernels {
namespace {

void cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("vision cuBLASLt ") + what + " failed: " +
                                 std::to_string(static_cast<int>(st)));
    }
}

constexpr int kVisH    = vision_dims::kVisionHidden;   // 2048
constexpr int kVisD    = vision_dims::kVisionHeadDim;  // 128
constexpr float kVisEps   = vision_dims::kVisionRmsEps;  // 1e-5
constexpr float kVisTheta = vision_dims::kVisionRopeTheta; // 10000.0
constexpr float kAttnScaleLog2 = 0.08838834764831845f * 1.4426950408889634f; // (1/sqrt(128)) * log2(e)

// 1. RMSNorm(2048, eps=1e-5): 256 threads x 8 elems = 2048!
__global__ __launch_bounds__(256) void pixtral_rms_norm_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ out) {
    const std::int64_t r = static_cast<std::int64_t>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int col        = tid * 8;

    const uint4 raw             = *reinterpret_cast<const uint4*>(x + r * kVisH + col);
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

    __shared__ float smem[8];
    sq = warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s       = warp_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s * (1.0f / static_cast<float>(kVisH)) + kVisEps);
    }
    __syncthreads();
    const float inv = smem[0];

    const float4 w0 = *reinterpret_cast<const float4*>(weight + col);
    const float4 w1 = *reinterpret_cast<const float4*>(weight + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv * wf[i]);
    *reinterpret_cast<uint4*>(out + r * kVisH + col) = *reinterpret_cast<const uint4*>(ob);
}

// 2. Pixtral QKV split + complex interleaved 2D RoPE (matches pixtral.py precompute_freqs_cis_2d).
//    Grid: (N_patches, local_heads). Block: 64 threads (1 thread per complex pair m = 0..63!).
//    m in [0..31]:  angle = row * theta^(-4*m / 128)         (freqs[::2])
//    m in [32..63]: angle = col * theta^(-(4*(m-32)+2) / 128) (freqs[1::2])
__global__ __launch_bounds__(64) void pixtral_qkv_rope_split_kernel(
    const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
    std::int32_t grid_h, std::int32_t grid_w, std::int32_t local_heads) {
    const std::int32_t p = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t h = static_cast<std::int32_t>(blockIdx.y);
    const int m          = static_cast<int>(threadIdx.x);  // 0..63
    const std::int32_t n = grid_h * grid_w;
    if (p >= n || h >= local_heads) return;

    const std::int32_t row = p / grid_w;
    const std::int32_t col = p % grid_w;

    const float exponent = (m < 32) ? (static_cast<float>(4 * m) / static_cast<float>(kVisD))
                                    : (static_cast<float>(4 * (m - 32) + 2) / static_cast<float>(kVisD));
    const float freq  = powf(kVisTheta, -exponent);
    const float angle = static_cast<float>(m < 32 ? row : col) * freq;
    float s_ang = 0.0f, c_ang = 0.0f;
    __sincosf(angle, &s_ang, &c_ang);

    const std::int32_t q_stride = local_heads * kVisD;
    const __nv_bfloat16* row_in = qkv + static_cast<std::int64_t>(p) * (3 * q_stride);
    const std::int64_t dst_off  = (static_cast<std::int64_t>(h) * n + p) * kVisD + 2 * m;

    // Q (complex rotate interleaved pair (2m, 2m+1)).
    {
        const float re = __bfloat162float(row_in[h * kVisD + 2 * m]);
        const float im = __bfloat162float(row_in[h * kVisD + 2 * m + 1]);
        q_out[dst_off]     = __float2bfloat16_rn(re * c_ang - im * s_ang);
        q_out[dst_off + 1] = __float2bfloat16_rn(re * s_ang + im * c_ang);
    }
    // K (complex rotate interleaved pair (2m, 2m+1)).
    {
        const float re = __bfloat162float(row_in[q_stride + h * kVisD + 2 * m]);
        const float im = __bfloat162float(row_in[q_stride + h * kVisD + 2 * m + 1]);
        k_out[dst_off]     = __float2bfloat16_rn(re * c_ang - im * s_ang);
        k_out[dst_off + 1] = __float2bfloat16_rn(re * s_ang + im * c_ang);
    }
    // V (copy directly).
    {
        v_out[dst_off]     = row_in[2 * q_stride + h * kVisD + 2 * m];
        v_out[dst_off + 1] = row_in[2 * q_stride + h * kVisD + 2 * m + 1];
    }
}

// 3. Bidirectional BF16 FlashAttention (head_dim = 128, FP32 online softmax).
//    Grid: (ceil(rows / 8), local_heads). Block: 256 threads (8 warps = 8 queries/CTA).
//    Each warp processes 1 query over all N keys/values staged in SMEM in tiles of 32 K/V rows!
__global__ __launch_bounds__(256) void pixtral_flash_attn_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
    std::int32_t n_patches, std::int32_t local_heads, std::int32_t first, std::int32_t rows) {
    constexpr int kTileKv = 32;
    const int warp        = static_cast<int>(threadIdx.x) >> 5;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int tid         = static_cast<int>(threadIdx.x);
    const int q_local     = static_cast<int>(blockIdx.x) * 8 + warp;
    const int h           = static_cast<int>(blockIdx.y);
    const int q_idx       = first + q_local;
    const bool valid_q    = (q_local < rows) && (q_idx < n_patches);

    const std::int64_t h_base = static_cast<std::int64_t>(h) * n_patches * kVisD;
    float q_reg[4]            = {0, 0, 0, 0};
    if (valid_q) {
        const __nv_bfloat16* qp = q + h_base + static_cast<std::int64_t>(q_idx) * kVisD + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) q_reg[i] = __bfloat162float(qp[i]);
    }

    float o_acc[4] = {0, 0, 0, 0};
    float m_max    = -CUDART_INF_F;
    float l_sum    = 0.0f;

    __shared__ __nv_bfloat16 s_k[kTileKv][kVisD];
    __shared__ __nv_bfloat16 s_v[kTileKv][kVisD];

    for (std::int32_t kv0 = 0; kv0 < n_patches; kv0 += kTileKv) {
        // 256 threads load 32 x 128 = 4096 BF16s (16 BF16 = 2x uint4 per thread).
        const int r0 = tid >> 3;        // 0..31
        const int c0 = (tid & 7) * 16;  // 0, 16, ..., 112
        const int gk = kv0 + r0;
        if (gk < n_patches) {
            const __nv_bfloat16* kp = k + h_base + static_cast<std::int64_t>(gk) * kVisD + c0;
            const __nv_bfloat16* vp = v + h_base + static_cast<std::int64_t>(gk) * kVisD + c0;
            *reinterpret_cast<uint4*>(&s_k[r0][c0])     = *reinterpret_cast<const uint4*>(kp);
            *reinterpret_cast<uint4*>(&s_k[r0][c0 + 8]) = *reinterpret_cast<const uint4*>(kp + 8);
            *reinterpret_cast<uint4*>(&s_v[r0][c0])     = *reinterpret_cast<const uint4*>(vp);
            *reinterpret_cast<uint4*>(&s_v[r0][c0 + 8]) = *reinterpret_cast<const uint4*>(vp + 8);
        }
        __syncthreads();

        if (valid_q) {
            const int kv_len = min(kTileKv, n_patches - kv0);
            for (int j = 0; j < kv_len; ++j) {
                const __nv_bfloat16* kr = &s_k[j][lane * 4];
                float qk = fmaf(q_reg[0], __bfloat162float(kr[0]),
                           fmaf(q_reg[1], __bfloat162float(kr[1]),
                           fmaf(q_reg[2], __bfloat162float(kr[2]),
                                q_reg[3] * __bfloat162float(kr[3]))));
                qk = warp_sum(qk) * kAttnScaleLog2;

                const float new_m = fmaxf(m_max, qk);
                const float alpha = (m_max == -CUDART_INF_F) ? 0.0f : exp2f(m_max - new_m);
                const float p_wt  = exp2f(qk - new_m);
                l_sum             = l_sum * alpha + p_wt;
                m_max             = new_m;

                const __nv_bfloat16* vr = &s_v[j][lane * 4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o_acc[i] = fmaf(p_wt, __bfloat162float(vr[i]), o_acc[i] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l   = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat16* op   = out + (static_cast<std::int64_t>(q_idx) * local_heads + h) * kVisD + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) op[i] = __float2bfloat16_rn(o_acc[i] * inv_l);
    }
}

__global__ __launch_bounds__(256) void pixtral_residual_add_kernel(
    __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ x, std::int64_t count) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        residual[i] = __float2bfloat16_rn(__bfloat162float(residual[i]) + __bfloat162float(x[i]));
    }
}

__global__ __launch_bounds__(256) void pixtral_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ out,
    std::int32_t rows, std::int32_t inter_local) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t tot = static_cast<std::int64_t>(rows) * inter_local;
    if (idx >= tot) return;
    const std::int64_t r = idx / inter_local;
    const std::int64_t c = idx % inter_local;
    const float g        = __bfloat162float(gate_up[r * (2 * inter_local) + c]);
    const float u        = __bfloat162float(gate_up[r * (2 * inter_local) + inter_local + c]);
    const float silu_g   = g / (1.0f + __expf(-g));
    out[idx]             = __float2bfloat16_rn(silu_g * u);
}

// Channel-major 2x2 patch merger unfold:
//   out[mh * mw_tot + mw][d * 4 + (dy * 2 + dx)] = in[(2*mh + dy) * grid_w + (2*mw + dx)][d]
__global__ __launch_bounds__(256) void pixtral_patch_merge_unfold_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out,
    std::int32_t grid_h, std::int32_t grid_w) {
    const std::int32_t mh_tot = grid_h >> 1;
    const std::int32_t mw_tot = grid_w >> 1;
    const std::int32_t tok    = static_cast<std::int32_t>(blockIdx.x);
    if (tok >= mh_tot * mw_tot) return;
    const std::int32_t mh = tok / mw_tot;
    const std::int32_t mw = tok % mw_tot;

    const std::int64_t p00 = static_cast<std::int64_t>(2 * mh + 0) * grid_w + (2 * mw + 0);
    const std::int64_t p01 = static_cast<std::int64_t>(2 * mh + 0) * grid_w + (2 * mw + 1);
    const std::int64_t p10 = static_cast<std::int64_t>(2 * mh + 1) * grid_w + (2 * mw + 0);
    const std::int64_t p11 = static_cast<std::int64_t>(2 * mh + 1) * grid_w + (2 * mw + 1);

    __nv_bfloat16* dst = out + static_cast<std::int64_t>(tok) * (4 * kVisH);
    for (int d = static_cast<int>(threadIdx.x); d < kVisH; d += 256) {
        dst[d * 4 + 0] = in[p00 * kVisH + d];
        dst[d * 4 + 1] = in[p01 * kVisH + d];
        dst[d * 4 + 2] = in[p10 * kVisH + d];
        dst[d * 4 + 3] = in[p11 * kVisH + d];
    }
}

__global__ __launch_bounds__(256) void pixtral_gelu_tanh_kernel(
    __nv_bfloat16* __restrict__ x, std::int64_t count) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = __bfloat162float(x[i]);
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner            = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    x[i]                         = __float2bfloat16_rn(0.5f * v * (1.0f + tanhf(inner)));
}

}  // namespace

struct VisionCublas::Impl {
    cublasLtHandle_t handle = nullptr;
    std::map<std::tuple<int32_t, int32_t, int32_t>, cublasLtMatmulAlgo_t> algos;
};

VisionCublas::VisionCublas() : impl_(new Impl) {
    cublas_check(cublasLtCreate(&impl_->handle), "create");
}

VisionCublas::~VisionCublas() {
    if (impl_ && impl_->handle) cublasLtDestroy(impl_->handle);
    delete impl_;
}

void VisionCublas::gemm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                             std::int32_t m, std::int32_t n, std::int32_t k, void* workspace,
                             std::size_t workspace_bytes, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublas_check(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
    const cublasOperation_t ta = CUBLAS_OP_T;
    const cublasOperation_t tb = CUBLAS_OP_N;
    cublas_check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "ta");
    cublas_check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "tb");
    cublas_check(cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, k, n, k), "la");
    cublas_check(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, k, m, k), "lb");
    cublas_check(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, n, m, n), "lc");

    const auto key = std::make_tuple(m, n, k);
    auto it        = impl_->algos.find(key);
    const cublasLtMatmulAlgo_t* algo_ptr = nullptr;
    if (it == impl_->algos.end()) {
        cublasLtMatmulPreference_t pref = nullptr;
        cublas_check(cublasLtMatmulPreferenceCreate(&pref), "pref");
        cublas_check(cublasLtMatmulPreferenceSetAttribute(
                         pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes,
                         sizeof(workspace_bytes)),
                     "pref ws");
        cublasLtMatmulHeuristicResult_t heur{};
        int ret = 0;
        cublas_check(cublasLtMatmulAlgoGetHeuristic(impl_->handle, desc, la, lb, lc, lc, pref, 1,
                                                    &heur, &ret),
                     "heur");
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret > 0) {
            it       = impl_->algos.emplace(key, heur.algo).first;
            algo_ptr = &it->second;
        }
    } else {
        algo_ptr = &it->second;
    }

    const float alpha = 1.0f, beta = 0.0f;
    cublas_check(cublasLtMatmul(impl_->handle, desc, &alpha, w, la, x, lb, &beta, out, lc, out, lc,
                                algo_ptr, workspace, workspace_bytes, stream),
                 "matmul");
    cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatmulDescDestroy(desc);
}

void pixtral_rms_norm(const __nv_bfloat16* x, const float* weight, __nv_bfloat16* out,
                      std::int32_t rows, cudaStream_t stream) {
    if (rows <= 0) return;
    pixtral_rms_norm_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(x, weight, out);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_qkv_rope_split(const __nv_bfloat16* qkv, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                            __nv_bfloat16* v_out, std::int32_t grid_h, std::int32_t grid_w,
                            std::int32_t local_heads, cudaStream_t stream) {
    const std::int32_t n = grid_h * grid_w;
    if (n <= 0 || local_heads <= 0) return;
    const dim3 grid(static_cast<unsigned int>(n), static_cast<unsigned int>(local_heads));
    pixtral_qkv_rope_split_kernel<<<grid, 64, 0, stream>>>(qkv, q_out, k_out, v_out, grid_h, grid_w,
                                                           local_heads);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_flash_attention_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k,
                                  const __nv_bfloat16* v, __nv_bfloat16* out,
                                  std::int32_t n_patches, std::int32_t local_heads,
                                  std::int32_t first, std::int32_t rows, cudaStream_t stream) {
    if (rows <= 0 || n_patches <= 0) return;
    const dim3 grid(div_up(rows, 8), static_cast<unsigned int>(local_heads));
    pixtral_flash_attn_kernel<<<grid, 256, 0, stream>>>(q, k, v, out, n_patches, local_heads, first,
                                                        rows);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_residual_add(__nv_bfloat16* residual, const __nv_bfloat16* x, std::int64_t count,
                          cudaStream_t stream) {
    if (count <= 0) return;
    pixtral_residual_add_kernel<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream>>>(
        residual, x, count);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_swiglu(const __nv_bfloat16* gate_up, __nv_bfloat16* out, std::int32_t rows,
                    std::int32_t inter_local, cudaStream_t stream) {
    const std::int64_t tot = static_cast<std::int64_t>(rows) * inter_local;
    if (tot <= 0) return;
    pixtral_swiglu_kernel<<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, stream>>>(
        gate_up, out, rows, inter_local);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_patch_merge_unfold(const __nv_bfloat16* in, __nv_bfloat16* out,
                                std::int32_t grid_h, std::int32_t grid_w, cudaStream_t stream) {
    const std::int32_t out_toks = (grid_h >> 1) * (grid_w >> 1);
    if (out_toks <= 0) return;
    pixtral_patch_merge_unfold_kernel<<<static_cast<unsigned int>(out_toks), 256, 0, stream>>>(
        in, out, grid_h, grid_w);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_gelu_tanh(__nv_bfloat16* x, std::int64_t count, cudaStream_t stream) {
    if (count <= 0) return;
    pixtral_gelu_tanh_kernel<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream>>>(
        x, count);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::kernels
