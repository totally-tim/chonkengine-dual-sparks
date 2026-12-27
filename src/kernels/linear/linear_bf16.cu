// BF16 projections for Mistral 5 Nano: CUDA-core GEMV (T <= 8), zero-workspace LBF12/BF16 Tensor
// Core MMA (9 <= T <= 32), cuBLASLt (BF16 x BF16 -> FP32 accumulate) plus epilogue above that.
// Supports StoreBf16, AddBf16, StoreF32, ClampedRelu2, Bf16GateDown, and GdpDecayBetaGatingOutput.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/linear/bf16/bf16_gemv.cuh"
#include "kernels/linear/blood_ptx_kernels.h"
#include "kernels/linear/coalesced_mma.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/linear_output.cuh"

#include <cublasLt.h>

#include <cstdint>
#include <cstdlib>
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
constexpr std::int32_t kTwoPacksK           = 6 * 512;  // 3072: 6 warps x 2 packs of 256
constexpr std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t{255}; }

using detail::EpilogueTraits;

template <int R, int RW, int KS, bool TwoPacks = false, class Output>
void launch_gemv(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& w,
                 Output output, cudaStream_t stream) {
    static_assert(!TwoPacks || (KS == 6 && RW == 1));
    if constexpr (TwoPacks) {
        if (w.k != kTwoPacksK) {
            throw std::invalid_argument("launch_gemv<TwoPacks>: k must be 3072");
        }
    }
    if (w.k <= 0 || (w.k % (KS * 8)) != 0) {
        throw std::invalid_argument("launch_gemv: k must be a positive multiple of KSplit * 8");
    }
    using Rows  = detail::Bf16IdentityRows;
    const int n = std::is_same_v<Output, detail::Bf16GateDown>
                      ? dims::kExperts + dims::kExpertLatent
                      : w.n;
    const int blocks = div_up(n, RW * R);
    bool packed      = w.has_lbf12() && (w.k % (KS * 32)) == 0;
    if constexpr (std::is_same_v<Output, detail::Bf16GateDown>) {
        packed = packed && (output.down_sm != nullptr);
    }
    auto launch = [&]<int Tokens, bool Full>() {
        if (packed) {
            CUDA_CHECK(pdl_launch(
                detail::lbf12_gemv_kernel<Tokens, R, RW, KS, Output, Full, TwoPacks>, dim3(blocks),
                dim3(RW * KS * 32), 0, stream, x, w.data, w.lbf12_sm, w.lbf12_ec, w.lbf12_ebase, n,
                w.k, tokens, output));
            return;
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
    if (tokens == 5) return launch.template operator()<5, true>();
    if (tokens == 6) return launch.template operator()<6, true>();
    if (tokens == 7) return launch.template operator()<7, true>();
    if (tokens == 8) return launch.template operator()<8, true>();
    if (tokens < 16) return launch.template operator()<16, false>();
    return launch.template operator()<16, true>();
}

template <class Output>
void launch_gemv_k384(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& w,
                      Output output, cudaStream_t stream) {
    constexpr int kRW = 4;
    const int blocks  = div_up(w.n, kRW * 2);
    const bool packed = w.has_lbf12();
    auto launch = [&]<int Tokens, bool Full>() {
        if (packed) {
            CUDA_CHECK(pdl_launch(detail::bf16_gemv_k384_kernel<Tokens, kRW, Output, Full, true>,
                                  dim3(blocks), dim3(kRW * 32), 0, stream, x, w.data, w.lbf12_sm,
                                  w.lbf12_ec, w.lbf12_ebase, w.n, tokens, output));
        } else {
            CUDA_CHECK(pdl_launch(detail::bf16_gemv_k384_kernel<Tokens, kRW, Output, Full, false>,
                                  dim3(blocks), dim3(kRW * 32), 0, stream, x, w.data, w.lbf12_sm,
                                  w.lbf12_ec, w.lbf12_ebase, w.n, tokens, output));
        }
    };
    if (tokens == 1) return launch.template operator()<1, true>();
    if (tokens == 2) return launch.template operator()<2, true>();
    if (tokens == 3) return launch.template operator()<3, true>();
    if (tokens == 4) return launch.template operator()<4, true>();
    if (tokens == 5) return launch.template operator()<5, true>();
    if (tokens == 6) return launch.template operator()<6, true>();
    if (tokens == 7) return launch.template operator()<7, true>();
    return launch.template operator()<8, true>();
}

template <int RowWarps, int KSplit, class Output>
void launch_mma_cfg(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& w, Output output,
                    cudaStream_t stream) {
    const int n = std::is_same_v<Output, detail::Bf16GateDown>
                      ? dims::kExperts + dims::kExpertLatent
                      : w.n;
    const int blocks = div_up(n, RowWarps * 8);
    bool packed      = w.has_lbf12() && (w.k & 31) == 0;
    if constexpr (std::is_same_v<Output, detail::Bf16GateDown>) {
        packed = packed && (output.down_sm != nullptr);
    }
    auto go = [&]<int MTiles>() {
        if (packed) {
            CUDA_CHECK(pdl_launch(
                detail::lbf12_mma_small_m_kernel<MTiles, RowWarps, KSplit, Output, true>,
                dim3(blocks), dim3(RowWarps * KSplit * 32), 0, stream, x, w.data, w.lbf12_sm,
                w.lbf12_ec, w.lbf12_ebase, n, w.k, tokens, output));
        } else {
            CUDA_CHECK(pdl_launch(
                detail::lbf12_mma_small_m_kernel<MTiles, RowWarps, KSplit, Output, false>,
                dim3(blocks), dim3(RowWarps * KSplit * 32), 0, stream, x, w.data, w.lbf12_sm,
                w.lbf12_ec, w.lbf12_ebase, n, w.k, tokens, output));
        }
    };
    if (tokens <= 16) return go.template operator()<1>();
    return go.template operator()<2>();
}

template <class Output>
void launch_mma_small_m(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& w,
                        Output output, cudaStream_t stream) {
    const int n = std::is_same_v<Output, detail::Bf16GateDown>
                      ? dims::kExperts + dims::kExpertLatent
                      : w.n;
    if (w.k <= 512) return launch_mma_cfg<4, 1>(x, tokens, w, output, stream);
    if (n <= 128)   return launch_mma_cfg<1, 4>(x, tokens, w, output, stream);
    if (n <= 1536)  return launch_mma_cfg<2, 2>(x, tokens, w, output, stream);
    return launch_mma_cfg<4, 2>(x, tokens, w, output, stream);
}

template <LinearEpilogue Kind, class Output>
void launch_gemv_small_t(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& w,
                         Output output, cudaStream_t stream) {
    // ClampedRelu2 has always used four slices when K % 32 == 0. Retain its reduction order.
    if constexpr (Kind != LinearEpilogue::ClampedRelu2) {
        if (w.k == kTwoPacksK && w.n <= 64) {
            // GDP decay/beta at TP=2 has 48 rows. Give each row its own six-warp CTA.
            return launch_gemv<1, 1, 6, true>(x, tokens, w, output, stream);
        }
        if (w.k == 384 && tokens <= 8) return launch_gemv_k384(x, tokens, w, output, stream);
        if (w.k <= 512 && (w.k % 16) == 0) {
            return launch_gemv<2, 4, 2>(x, tokens, w, output, stream);
        }
        if (w.n <= 768) {
            if (w.k == kTwoPacksK) {
                return launch_gemv<2, 1, 6, true>(x, tokens, w, output, stream);
            }
            if ((w.k % 48) == 0) return launch_gemv<2, 1, 6>(x, tokens, w, output, stream);
        }
    }
    if ((w.k % 32) == 0) return launch_gemv<2, 2, 4>(x, tokens, w, output, stream);
    if ((w.k % 16) == 0) return launch_gemv<2, 4, 2>(x, tokens, w, output, stream);
    return launch_gemv<2, 4, 1>(x, tokens, w, output, stream);
}

template <LinearEpilogue Kind>
void launch_projection(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& w,
                       const LinearEpilogueParams& ep, cudaStream_t stream) {
    const auto output = EpilogueTraits<Kind>::make(ep, w.n);
    // GEMV stays faster through T = 16 on GB10 (LBF12 gate/down at T=16: 1.6 vs 2.8 ms with the
    // MMA kernel), so the small-M MMA path only takes T = 17..32.
    if (tokens > 16 && (w.k & 31) == 0) {
        return launch_mma_small_m(x, tokens, w, output, stream);
    }
    if (tokens > 16) {
        // Rare fallback when K % 32 != 0 and 17 <= T <= 32: chunk into 16-token GEMVs.
        for (std::int32_t off = 0; off < tokens; off += 16) {
            const std::int32_t chunk = (tokens - off > 16) ? 16 : (tokens - off);
            auto sub_ep              = ep;
            if constexpr (Kind == LinearEpilogue::StoreF32) {
                sub_ep.out = static_cast<float*>(ep.out) + static_cast<std::int64_t>(off) * w.n;
            } else {
                sub_ep.out =
                    static_cast<__nv_bfloat16*>(ep.out) + static_cast<std::int64_t>(off) * w.n;
            }
            launch_gemv_small_t<Kind>(x + static_cast<std::int64_t>(off) * w.k, chunk, w,
                                      EpilogueTraits<Kind>::make(sub_ep, w.n), stream);
        }
        return;
    }
    return launch_gemv_small_t<Kind>(x, tokens, w, output, stream);
}

__global__ __launch_bounds__(256) void apply_clamped_relu2_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::int64_t count,
    float clamp_scale) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = __float2bfloat16_rn(mx::clamped_relu2_f32(src[idx], clamp_scale));
    }
}

__global__ __launch_bounds__(256) void apply_gdp_gating_kernel(
    const float* __restrict__ decay_beta, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t tokens, std::int32_t H) {
    const std::int32_t idx = static_cast<std::int32_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= tokens * H) return;
    const std::int32_t t = idx / H;
    const std::int32_t h = idx % H;
    const float* row     = decay_beta + static_cast<std::int64_t>(t) * (4 * H);
    const float x        = row[h] + dt_bias[h];
    const float sp       = (x <= 20.0f) ? log1pf(__expf(x)) : x;
    g_out[idx]           = -expf(A_log[h]) * sp;
    const float* b_in    = row + H + h * 3;
    float* b_out         = beta_out + static_cast<std::int64_t>(t) * (3 * H) + h * 3;
#pragma unroll
    for (int u = 0; u < 3; ++u) b_out[u] = 1.0f / (1.0f + __expf(-b_in[u]));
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

std::size_t linear_bf16_workspace_bytes(std::int32_t n, std::int32_t k,
                                        LinearEpilogue epilogue, std::int32_t max_tokens) {
    if (max_tokens <= kLinearBf16GemvMaxTokens && (k & 7) == 0) return 0;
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
    static const bool kBloodPtxEnabled = []() {
        const char* v = std::getenv("CHONKENGINE_BLOOD_PTX");
        return (!v || !*v) ? true : (std::atoi(v) != 0);
    }();
    if (kBloodPtxEnabled && gate.has_lbf12() && down_proj.has_q8() &&
        gate.data != nullptr && down_proj.k == gate.k &&
        blood_ptx::can_dispatch_lbf12_gate_q8_down(tokens, gate.n, down_proj.n, gate.k)) {
        CUDA_CHECK(blood_ptx::launch_lbf12_gate_q8_down(
            x, gate.data, gate.lbf12_sm, gate.lbf12_ec, gate.lbf12_ebase,
            down_proj.q8_codes, down_proj.q8_scales, down_proj.q8_row_scales,
            router, h_lat, tokens, gate.n, down_proj.n, gate.k, stream, /*pdl=*/true));
        return;
    }
    if (tokens >= 1 && tokens <= kLinearBf16GemvMaxTokens && down_proj.has_q8() &&
        can_dispatch_coalesced_gate_down(tokens, gate, down_proj, /*allow_q8_small_t=*/true)) {
        linear_bf16_gate_down_coalesced_mma(x, tokens, gate, down_proj, router, h_lat, stream,
                                            /*allow_q8_small_t=*/true);
        return;
    }
    if (kBloodPtxEnabled && gate.has_lbf12() && down_proj.has_lbf12() &&
        gate.data != nullptr && down_proj.data != nullptr &&
        down_proj.k == gate.k &&
        blood_ptx::can_dispatch_lbf12_gate_down(tokens, gate.n, down_proj.n, gate.k)) {
        CUDA_CHECK(blood_ptx::launch_lbf12_gate_down(
            x, gate.data, gate.lbf12_sm, gate.lbf12_ec, gate.lbf12_ebase,
            down_proj.data, down_proj.lbf12_sm, down_proj.lbf12_ec, down_proj.lbf12_ebase,
            router, h_lat, tokens, gate.n, down_proj.n, gate.k, stream, /*pdl=*/true));
        return;
    }
    if (tokens <= kLinearBf16GemvMaxTokens && gate.n == dims::kExperts &&
        down_proj.n == dims::kExpertLatent && gate.k == kTwoPacksK && down_proj.k == kTwoPacksK) {
        const detail::Bf16GateDown output{down_proj.data, down_proj.lbf12_sm, down_proj.lbf12_ec,
                                          down_proj.lbf12_ebase, router, h_lat};
        if (tokens <= 16) {
            // 256 gate CTAs followed by 384 latent CTAs, sharing x + LBF12 TwoPacks preload.
            // GEMV beats small-M MMA through T = 16 on GB10 (matching launch_projection).
            return launch_gemv<2, 1, 6, true>(x, tokens, gate, output, stream);
        }
        return launch_mma_cfg<2, 2>(x, tokens, gate, output, stream);
    }

    linear_bf16(x, tokens, gate, linear_store_f32(router), cublas, workspace, workspace_bytes, stream);
    linear_bf16(x, tokens, down_proj, linear_store_bf16(h_lat), cublas, workspace, workspace_bytes, stream);
}

void linear_bf16_gdp_decay_beta_gating(const __nv_bfloat16* x, std::int32_t tokens,
                                       const Bf16Weight& w_decay_beta,
                                       const float* A_log, const float* dt_bias,
                                       float* g_out, float* beta_out,
                                       CublasLtContext* cublas, void* workspace,
                                       std::size_t workspace_bytes, cudaStream_t stream) {
    if (tokens <= 0) return;
    if (w_decay_beta.k <= 0) {
        throw std::invalid_argument("linear_bf16_gdp_decay_beta_gating: k must be positive");
    }
    if (w_decay_beta.n <= 0 || (w_decay_beta.n & 3) != 0) {
        throw std::invalid_argument("linear_bf16_gdp_decay_beta_gating: n must be multiple of 4");
    }
    const std::int32_t H = w_decay_beta.n >> 2;
    if (tokens <= kLinearBf16GemvMaxTokens && (w_decay_beta.k & 7) == 0) {
        auto launch_small = [&](const __nv_bfloat16* x_sub, std::int32_t chunk, float* g_sub,
                                float* beta_sub) {
            const detail::GdpDecayBetaGatingOutput output{A_log, dt_bias, g_sub, beta_sub, H};
            if (w_decay_beta.k == kTwoPacksK && w_decay_beta.n <= 64) {
                return launch_gemv<1, 1, 6, true>(x_sub, chunk, w_decay_beta, output, stream);
            }
            if ((w_decay_beta.k % 32) == 0) {
                return launch_gemv<2, 2, 4>(x_sub, chunk, w_decay_beta, output, stream);
            }
            if ((w_decay_beta.k % 16) == 0) {
                return launch_gemv<2, 4, 2>(x_sub, chunk, w_decay_beta, output, stream);
            }
            return launch_gemv<2, 4, 1>(x_sub, chunk, w_decay_beta, output, stream);
        };
        if (tokens <= 16) {
            return launch_small(x, tokens, g_out, beta_out);
        }
        if ((w_decay_beta.k & 31) == 0) {
            const detail::GdpDecayBetaGatingOutput output{A_log, dt_bias, g_out, beta_out, H};
            return launch_mma_small_m(x, tokens, w_decay_beta, output, stream);
        }
        // Rare zero-workspace fallback when K % 32 != 0 and 17 <= T <= 32: chunk into <= 16 GEMVs.
        for (std::int32_t off = 0; off < tokens; off += 16) {
            const std::int32_t chunk = (tokens - off > 16) ? 16 : (tokens - off);
            launch_small(x + static_cast<std::int64_t>(off) * w_decay_beta.k, chunk,
                         g_out + static_cast<std::int64_t>(off) * H,
                         beta_out + static_cast<std::int64_t>(off) * (3 * H));
        }
        return;
    }

    const std::size_t cublas_ws_sz = align256(kCublasWorkspaceBytes);
    const std::size_t tmp_bytes =
        align256(static_cast<std::size_t>(tokens) * w_decay_beta.n * sizeof(float));
    if (workspace == nullptr || workspace_bytes < cublas_ws_sz + tmp_bytes) {
        throw std::invalid_argument("linear_bf16_gdp_decay_beta_gating: insufficient workspace");
    }
    auto* decay_beta_tmp =
        reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + cublas_ws_sz);
    linear_bf16(x, tokens, w_decay_beta, linear_store_f32(decay_beta_tmp), cublas, workspace,
                cublas_ws_sz, stream);
    const std::int32_t total = tokens * H;
    apply_gdp_gating_kernel<<<div_up(total, 256), 256, 0, stream>>>(
        decay_beta_tmp, A_log, dt_bias, g_out, beta_out, tokens, H);
    CUDA_CHECK(cudaGetLastError());
}

void linear_bf16(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& weight,
                 const LinearEpilogueParams& epilogue, CublasLtContext* cublas, void* workspace,
                 std::size_t workspace_bytes, cudaStream_t stream) {
    if (tokens <= 0) return;
    if (weight.k <= 0) {
        throw std::invalid_argument("linear_bf16: k must be positive");
    }

    if (tokens <= kLinearBf16GemvMaxTokens && (weight.k & 7) == 0) {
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
        throw std::invalid_argument(
            "linear_bf16: cublas context required for tokens > 32 or k % 8 != 0");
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
