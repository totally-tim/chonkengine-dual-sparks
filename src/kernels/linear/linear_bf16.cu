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

template <int Tokens, int R, int RW, int KS, LinearEpilogue Kind>
void launch_gemv_tokens(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& w,
                        const LinearEpilogueParams& ep, cudaStream_t stream) {
    using Traits          = EpilogueTraits<Kind>;
    using Rows            = detail::Bf16IdentityRows;
    const int blocks      = div_up(w.n, RW * R);
    const auto output     = Traits::make(ep, w.n);
    if (w.has_lbf12() && (w.k & 31) == 0 && ((w.k / KS) & 31) == 0) {
        if (tokens == Tokens) {
            CUDA_CHECK(pdl_launch(
                detail::lbf12_gemv_kernel<Tokens, R, RW, KS, typename Traits::Output, true>,
                dim3(blocks), dim3(RW * KS * 32), 0, stream, x, w.data, w.lbf12_sm, w.lbf12_ec,
                w.lbf12_ebase, w.n, w.k, Tokens, output));
        } else {
            CUDA_CHECK(pdl_launch(
                detail::lbf12_gemv_kernel<Tokens, R, RW, KS, typename Traits::Output, false>,
                dim3(blocks), dim3(RW * KS * 32), 0, stream, x, w.data, w.lbf12_sm, w.lbf12_ec,
                w.lbf12_ebase, w.n, w.k, tokens, output));
        }
        return;
    }
    if (tokens == Tokens) {
        CUDA_CHECK(pdl_launch(
            detail::bf16_gemv_kernel<Tokens, R, RW, KS, typename Traits::Output, Rows, false, true>,
            dim3(blocks), dim3(RW * KS * 32), 0, stream, x, w.data, w.n, w.k, Tokens, output,
            Rows{}));
    } else {
        CUDA_CHECK(pdl_launch(
            detail::bf16_gemv_kernel<Tokens, R, RW, KS, typename Traits::Output, Rows, false, false>,
            dim3(blocks), dim3(RW * KS * 32), 0, stream, x, w.data, w.n, w.k, tokens, output,
            Rows{}));
    }
}

template <int R, int RW, int KS, LinearEpilogue Kind>
void launch_gemv(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& w,
                 const LinearEpilogueParams& ep, cudaStream_t stream) {
    if (tokens == 1)  return launch_gemv_tokens<1, R, RW, KS, Kind>(x, tokens, w, ep, stream);
    if (tokens == 2)  return launch_gemv_tokens<2, R, RW, KS, Kind>(x, tokens, w, ep, stream);
    if (tokens == 3)  return launch_gemv_tokens<3, R, RW, KS, Kind>(x, tokens, w, ep, stream);
    if (tokens == 4)  return launch_gemv_tokens<4, R, RW, KS, Kind>(x, tokens, w, ep, stream);
    if (tokens <= 8)  return launch_gemv_tokens<8, R, RW, KS, Kind>(x, tokens, w, ep, stream);
    return launch_gemv_tokens<16, R, RW, KS, Kind>(x, tokens, w, ep, stream);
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

void linear_bf16(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& weight,
                 const LinearEpilogueParams& epilogue, CublasLtContext* cublas, void* workspace,
                 std::size_t workspace_bytes, cudaStream_t stream) {
    if (tokens <= 0) return;

    if (tokens <= kLinearBf16GemvMaxTokens) {
        // Choose K-split to maximize warp lane utilization (256 cols/warp step):
        //   K <= 512 (sharded up_proj K=384): KS=2, RW=4 -> 24/32 active lanes, 8 rows/CTA
        //   narrow (N <= 768, K=3072):        KS=6, RW=1 -> 6*512=3072 (100% lane util!)
        //   wide   (N > 768, K >= 768):       KS=4, RW=2 -> 4 rows/CTA
        const bool small_k = (weight.k <= 512);
        const bool narrow  = (weight.n <= 768);
        switch (epilogue.kind) {
        case LinearEpilogue::StoreBf16:
            if (small_k)     launch_gemv<2, 4, 2, LinearEpilogue::StoreBf16>(x, tokens, weight, epilogue, stream);
            else if (narrow) launch_gemv<2, 1, 6, LinearEpilogue::StoreBf16>(x, tokens, weight, epilogue, stream);
            else             launch_gemv<2, 2, 4, LinearEpilogue::StoreBf16>(x, tokens, weight, epilogue, stream);
            return;
        case LinearEpilogue::AddBf16:
            if (small_k)     launch_gemv<2, 4, 2, LinearEpilogue::AddBf16>(x, tokens, weight, epilogue, stream);
            else if (narrow) launch_gemv<2, 1, 6, LinearEpilogue::AddBf16>(x, tokens, weight, epilogue, stream);
            else             launch_gemv<2, 2, 4, LinearEpilogue::AddBf16>(x, tokens, weight, epilogue, stream);
            return;
        case LinearEpilogue::StoreF32:
            if (small_k)     launch_gemv<2, 4, 2, LinearEpilogue::StoreF32>(x, tokens, weight, epilogue, stream);
            else if (narrow) launch_gemv<2, 1, 6, LinearEpilogue::StoreF32>(x, tokens, weight, epilogue, stream);
            else             launch_gemv<2, 2, 4, LinearEpilogue::StoreF32>(x, tokens, weight, epilogue, stream);
            return;
        case LinearEpilogue::ClampedRelu2:
            launch_gemv<2, 2, 4, LinearEpilogue::ClampedRelu2>(x, tokens, weight, epilogue, stream);
            return;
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
