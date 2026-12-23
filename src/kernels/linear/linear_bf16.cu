// BF16 projections for Mistral 5 Nano: CUDA-core GEMV for T <= 16, cuBLASLt (BF16 x BF16 -> FP32
// accumulate) plus epilogue above that. Supports StoreBf16, StoreF32, and ClampedRelu2 for any
// (N, K) with K % 8 == 0.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/linear/bf16/bf16_gemv.cuh"
#include "kernels/linear/linear.h"
#include "kernels/linear/linear_output.cuh"

#include <cublasLt.h>

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

namespace chonkengine::kernels {
namespace {

void cublas_check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLASLt ") + what + " failed: status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

constexpr std::size_t kCublasWorkspaceBytes = 32u << 20;
constexpr std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t{255}; }

using detail::EpilogueTraits;

template <int R, int RW, int KS, bool TwoPacks = false, class Output>
void launch_gemv(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& w,
                 Output output, cudaStream_t stream) {
    using Rows = detail::Bf16IdentityRows;
    const int n = std::is_same_v<Output, detail::Bf16GateDown>
                      ? dims::kExperts + dims::kExpertLatent
                      : w.n;
    const int blocks = div_up(n, RW * R);
    // The packed form of the same weights. The fused gate/down kernel reads two matrices and stays raw.
    constexpr bool kPackable = !std::is_same_v<Output, detail::Bf16GateDown>;
    const bool packed = w.has_lbf12() && (w.k & 31) == 0 && ((w.k / KS) & 31) == 0;
    auto launch = [&]<int Tokens, bool Full>() {
        if constexpr (kPackable) {
            if (packed) {
                CUDA_CHECK(pdl_launch(detail::lbf12_gemv_kernel<Tokens, R, RW, KS, Output, Full>,
                                      dim3(blocks), dim3(RW * KS * 32), 0, stream, x, w.data,
                                      w.lbf12_sm, w.lbf12_ec, w.lbf12_ebase, n, w.k, tokens, output));
                return;
            }
        }
        CUDA_CHECK(pdl_launch(
            detail::bf16_gemv_kernel<Tokens, R, RW, KS, Output, Rows, false, Full, TwoPacks>,
            dim3(blocks), dim3(RW * KS * 32), 0, stream, x, w.data, n, w.k, tokens, output,
            Rows{}));
    };

    if (tokens == 1) return launch.template operator()<1, true>();
    if (tokens == 2) return launch.template operator()<2, true>();
    if (tokens == 3) return launch.template operator()<3, true>();
    if (tokens == 4) return launch.template operator()<4, true>();
    if (tokens < 8)  return launch.template operator()<8, false>();
    if (tokens == 8) return launch.template operator()<8, true>();
    if (tokens < 16) return launch.template operator()<16, false>();
    return launch.template operator()<16, true>();
}

template <LinearEpilogue Kind>
void launch_projection(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& w,
                       const LinearEpilogueParams& ep, cudaStream_t stream) {
    const auto output = EpilogueTraits<Kind>::make(ep, w.n);
    // ClampedRelu2 has always used four slices. Retain its reduction order.
    if constexpr (Kind != LinearEpilogue::ClampedRelu2) {
        if (w.k == dims::kHidden && w.n <= 64) {
            // GDP decay/beta at TP=2 has 48 rows. Give each row its own six-warp CTA.
            return launch_gemv<1, 1, 6, true>(x, tokens, w, output, stream);
        }
        if (w.k <= 512) return launch_gemv<2, 4, 2>(x, tokens, w, output, stream);
        if (w.n <= 768) return launch_gemv<2, 1, 6>(x, tokens, w, output, stream);
    }
    return launch_gemv<2, 2, 4>(x, tokens, w, output, stream);
}

__global__ __launch_bounds__(256) void apply_clamped_relu2_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::int64_t count,
    float clamp_scale) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = __float2bfloat16_rn(mx::clamped_relu2_f32(src[idx], clamp_scale));
    }
}

}  // namespace

struct CublasLtContext::Impl {
    cublasLtHandle_t handle = nullptr;
    std::map<std::tuple<int, int, int, int>, cublasLtMatmulAlgo_t> algos;
};

CublasLtContext::CublasLtContext() : impl_(new Impl) {
    try {
        cublas_check(cublasLtCreate(&impl_->handle), "create");
    } catch (...) {
        delete impl_;
        throw;
    }
}

CublasLtContext::~CublasLtContext() {
    if (impl_->handle) cublasLtDestroy(impl_->handle);
    delete impl_;
}

std::size_t linear_bf16_workspace_bytes(std::int32_t n, std::int32_t /*k*/,
                                        LinearEpilogue epilogue, std::int32_t max_tokens) {
    if (max_tokens <= kLinearBf16GemvMaxTokens) return 0;
    std::size_t bytes = align256(kCublasWorkspaceBytes);
    if (epilogue == LinearEpilogue::ClampedRelu2) {
        bytes += align256(static_cast<std::size_t>(max_tokens) * n * sizeof(float));
    }
    return bytes;
}

void linear_bf16_gate_down(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& gate,
                           const Bf16Weight& down_proj, float* router, __nv_bfloat16* h_lat,
                           CublasLtContext* cublas, void* workspace, std::size_t workspace_bytes,
                           cudaStream_t stream) {
    if (tokens <= 0) return;
    if (tokens <= kLinearBf16GemvMaxTokens && gate.n == dims::kExperts &&
        down_proj.n == dims::kExpertLatent && gate.k == dims::kHidden && down_proj.k == dims::kHidden) {
        // 256 gate CTAs followed by 384 latent CTAs, all sharing the same activation.
        const detail::Bf16GateDown output{down_proj.data, router, h_lat};
        return launch_gemv<2, 1, 6, true>(x, tokens, gate, output, stream);
    }

    linear_bf16(x, tokens, gate, linear_store_f32(router), cublas, workspace, workspace_bytes, stream);
    linear_bf16(x, tokens, down_proj, linear_store_bf16(h_lat), cublas, workspace, workspace_bytes, stream);
}

void linear_bf16(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& weight,
                 const LinearEpilogueParams& epilogue, CublasLtContext* cublas, void* workspace,
                 std::size_t workspace_bytes, cudaStream_t stream) {
    if (tokens <= 0) return;

    if (tokens <= kLinearBf16GemvMaxTokens) {
        switch (epilogue.kind) {
        case LinearEpilogue::StoreBf16:
            return launch_projection<LinearEpilogue::StoreBf16>(x, tokens, weight, epilogue, stream);
        case LinearEpilogue::AddBf16:
            return launch_projection<LinearEpilogue::AddBf16>(x, tokens, weight, epilogue, stream);
        case LinearEpilogue::StoreF32:
            return launch_projection<LinearEpilogue::StoreF32>(x, tokens, weight, epilogue, stream);
        case LinearEpilogue::ClampedRelu2:
            return launch_projection<LinearEpilogue::ClampedRelu2>(x, tokens, weight, epilogue, stream);
        }
        throw std::invalid_argument("linear_bf16: unknown epilogue");
    }

    if (cublas == nullptr) {
        throw std::invalid_argument("linear_bf16: cublas context required for tokens > 16");
    }
    const std::size_t need = linear_bf16_workspace_bytes(weight.n, weight.k, epilogue.kind, tokens);
    if (workspace == nullptr || workspace_bytes < need) {
        throw std::invalid_argument("linear_bf16: insufficient workspace");
    }

    const bool out_f32     = (epilogue.kind != LinearEpilogue::StoreBf16 &&
                              epilogue.kind != LinearEpilogue::AddBf16);
    const cudaDataType_t d_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
    void* cublas_ws        = workspace;
    void* d_out            = (epilogue.kind == LinearEpilogue::ClampedRelu2)
                                 ? static_cast<void*>(static_cast<std::uint8_t*>(workspace) +
                                                      align256(kCublasWorkspaceBytes))
                                 : epilogue.out;

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lay_a = nullptr, lay_b = nullptr, lay_c = nullptr;
    try {
        cublas_check(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
        const cublasOperation_t trans_a = CUBLAS_OP_T;
        const cublasOperation_t trans_b = CUBLAS_OP_N;
        cublas_check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a,
                                                    sizeof(trans_a)),
                     "transA");
        cublas_check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b,
                                                    sizeof(trans_b)),
                     "transB");

        // Column-major view of row-major D[T][N] = X[T][K] @ W[N][K]^T:
        //   D_col[N][T] = W_col[K][N]^T @ X_col[K][T]
        cublas_check(cublasLtMatrixLayoutCreate(&lay_a, CUDA_R_16BF, weight.k, weight.n, weight.k), "layA");
        cublas_check(cublasLtMatrixLayoutCreate(&lay_b, CUDA_R_16BF, weight.k, tokens, weight.k), "layB");
        cublas_check(cublasLtMatrixLayoutCreate(&lay_c, d_type, weight.n, tokens, weight.n), "layC");

        const auto key = std::make_tuple(weight.n, weight.k, tokens, static_cast<int>(d_type));
        auto it        = cublas->impl()->algos.find(key);
        const cublasLtMatmulAlgo_t* algo_ptr = nullptr;
        if (it == cublas->impl()->algos.end()) {
            cublasLtMatmulPreference_t pref = nullptr;
            cublas_check(cublasLtMatmulPreferenceCreate(&pref), "pref");
            const std::size_t ws_sz = kCublasWorkspaceBytes;
            cublas_check(cublasLtMatmulPreferenceSetAttribute(
                             pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz)),
                         "pref ws");
            cublasLtMatmulHeuristicResult_t heur{};
            int returned = 0;
            cublas_check(cublasLtMatmulAlgoGetHeuristic(cublas->impl()->handle, desc, lay_a, lay_b,
                                                        lay_c, lay_c, pref, 1, &heur, &returned),
                         "heuristic");
            cublasLtMatmulPreferenceDestroy(pref);
            if (returned > 0) {
                it       = cublas->impl()->algos.emplace(key, heur.algo).first;
                algo_ptr = &it->second;
            }
        } else {
            algo_ptr = &it->second;
        }

        const float alpha = 1.0f;
        const float beta  = (epilogue.kind == LinearEpilogue::AddBf16) ? 1.0f : 0.0f;
        cublas_check(cublasLtMatmul(cublas->impl()->handle, desc, &alpha, weight.data, lay_a, x,
                                    lay_b, &beta, d_out, lay_c, d_out, lay_c, algo_ptr, cublas_ws,
                                    kCublasWorkspaceBytes, stream),
                     "matmul");

        if (epilogue.kind == LinearEpilogue::ClampedRelu2) {
            const std::int64_t count = static_cast<std::int64_t>(tokens) * weight.n;
            const auto grid          = static_cast<unsigned int>((count + 255) / 256);
            apply_clamped_relu2_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const float*>(d_out), static_cast<__nv_bfloat16*>(epilogue.out), count,
                epilogue.clamp_scale);
            CUDA_CHECK(cudaGetLastError());
        }
    } catch (...) {
        if (lay_c) cublasLtMatrixLayoutDestroy(lay_c);
        if (lay_b) cublasLtMatrixLayoutDestroy(lay_b);
        if (lay_a) cublasLtMatrixLayoutDestroy(lay_a);
        if (desc) cublasLtMatmulDescDestroy(desc);
        throw;
    }
    cublasLtMatrixLayoutDestroy(lay_c);
    cublasLtMatrixLayoutDestroy(lay_b);
    cublasLtMatrixLayoutDestroy(lay_a);
    cublasLtMatmulDescDestroy(desc);
}

}  // namespace chonkengine::kernels
