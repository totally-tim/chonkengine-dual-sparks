// Gated DeltaProduct (GDP, num_householder = 3) superkernels for Mistral 5 Nano.
// Every head's FP32 state S[64][128] = 8192 floats lives in 32 registers/thread across a
// 256-thread CTA (64 v-rows x 4 k-lanes), eliminating all intermediate state DRAM traffic!

#include "kernels/gdp/gdp.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

constexpr int kDKey  = gdp_dims::kKeyDimHead;   // 128
constexpr int kDVal  = gdp_dims::kValDimHead;   // 64
constexpr int kNH    = gdp_dims::kHouseholder;  // 3
constexpr int kHist  = gdp_dims::kConvHistory;  // 3
constexpr int kMaxW  = gdp_dims::kMaxRecordWidth;  // 16
constexpr float kQScale = 0.08838834764831845f; // 1 / sqrt(128)
constexpr float kL2Eps  = 1e-6f;

__device__ __forceinline__ float silu_f32(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x <= 20.0f) ? log1pf(__expf(x)) : x;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float4 gdp_ld_stream_f4(const void* p) {
    float4 v;
    asm volatile("ld.global.L1::no_allocate.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

// GPU-scope coherent streaming load for settled rec_pool preloads ahead of pdl_wait().
// Bypasses L1 unconditionally (gpu scope) so an SM that did not run the preceding conv grid
// cannot hit a stale L1 line from an earlier step, while keeping L1 unpolluted.
__device__ __forceinline__ float4 gdp_ld_settled_stream_f4(const void* p) {
    unsigned u0, u1, u2, u3;
    asm volatile("ld.relaxed.gpu.global.L1::no_allocate.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3)
                 : "l"(p));
    return make_float4(__uint_as_float(u0), __uint_as_float(u1), __uint_as_float(u2),
                       __uint_as_float(u3));
}

__device__ __forceinline__ uint2 gdp_ld_settled_u2(const void* p) {
    uint2 v;
    asm volatile("ld.relaxed.gpu.global.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint16_t gdp_ld_settled_u16(const void* p) {
    std::uint16_t v;
    asm volatile("ld.relaxed.gpu.global.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 gdp_ld_cached_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t gdp_ld_cached_u1(const void* p) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t gdp_ld_acquire_gpu_u32(const std::uint32_t* p) {
    std::uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void gdp_st_release_gpu_u32(std::uint32_t* p, std::uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ std::uint32_t gdp_atom_add_acq_rel_gpu_u32(std::uint32_t* p,
                                                                      std::uint32_t v) {
    std::uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(p), "r"(v)
                 : "memory");
    return old;
}

__device__ __forceinline__ void gdp_discard_l2_128(const void* line) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("discard.global.L2 [%0], 128;" ::"l"(line) : "memory");
#else
    static_cast<void>(line);
#endif
}

__device__ __forceinline__ float gdp_ld_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float4 gdp_ld_const_f4(const void* p) {
    float4 v;
    asm volatile("ld.global.nc.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ float2 gdp_ld_const_f2(const void* p) {
    float2 v;
    asm volatile("ld.global.nc.L2::256B.v2.f32 {%0,%1}, [%2];"
                 : "=f"(v.x), "=f"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void gdp_st_stream_f4(float4* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint2 gdp_ld_stream_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t gdp_ld_stream_u1(const void* p) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void gdp_u2_to_f4(uint2 raw, float (&out)[4]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 a          = __bfloat1622float2(p[0]);
    const float2 b          = __bfloat1622float2(p[1]);
    out[0]                  = a.x;
    out[1]                  = a.y;
    out[2]                  = b.x;
    out[3]                  = b.y;
}

__device__ __forceinline__ std::int32_t gdp_head_ch(int lc, int h, std::int32_t q_dim,
                                                    std::int32_t k_dim) {
    if (lc < kDKey) return h * kDKey + lc;
    if (lc < kDKey + kNH * kDKey) return q_dim + h * (kNH * kDKey) + (lc - kDKey);
    return q_dim + k_dim + h * (kNH * kDVal) + (lc - (kDKey + kNH * kDKey));
}

// Bank-conflict-free float4 swizzle for 128-float (32-float4) shared vector with 8 k-lanes:
//   reads j = 4 * k_lane + i (k_lane in 0..7, i in 0..3) -> f(j) = (i << 3) | (k_lane ^ i),
//   a bijection on 0..31 mapping all 8 k-lanes onto distinct bank quartets (0 conflicts!).
__device__ __forceinline__ int gdp_qk_vec_idx512(int j) {
    return ((j & 3) << 3) | ((j >> 2) ^ (j & 3));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void gdp_cluster_sync() {
    asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
}

__device__ __forceinline__ float gdp_dsmem_read_f32(const float* p, std::uint32_t rank) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    unsigned ra;
    asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(rank));
    float v;
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(ra));
    return v;
}
#endif

template <class... Params, class... Args>
cudaError_t gdp_pdl_cluster_launch(void (*kernel)(Params...), dim3 grid, dim3 block,
                                   unsigned int cluster_x, std::size_t smem, cudaStream_t stream,
                                   Args&&... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream           = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id               = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = cluster_x;
    attr[1].val.clusterDim.y = 1;
    attr[1].val.clusterDim.z = 1;
    cfg.attrs                = attr;
    cfg.numAttrs             = 2;
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

bool gdp_device_supports_cluster() noexcept {
    static const bool supported = []() {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            return false;
        }
        return major >= 9;
    }();
    return supported;
}

struct GdpPrefillAux {
    cudaStream_t prep_stream = nullptr;
    cudaEvent_t ev_start     = nullptr;
    cudaEvent_t ev_prep[2]   = {nullptr, nullptr};
    cudaEvent_t ev_scan[2]   = {nullptr, nullptr};
    int device               = -1;

    void ensure() {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        if (prep_stream != nullptr && device == dev) return;
        if (prep_stream != nullptr) {
            cudaStreamDestroy(prep_stream);
            cudaEventDestroy(ev_start);
            cudaEventDestroy(ev_prep[0]);
            cudaEventDestroy(ev_prep[1]);
            cudaEventDestroy(ev_scan[0]);
            cudaEventDestroy(ev_scan[1]);
            prep_stream = nullptr;
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&prep_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_start, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_prep[0], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_prep[1], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_scan[0], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_scan[1], cudaEventDisableTiming));
        device = dev;
    }
};

GdpPrefillAux& gdp_prefill_aux() {
    // Intentionally heap-leaked singleton: avoids cudaStreamDestroy during static teardown after
    // CUDA runtime unload.
    static auto* aux = new GdpPrefillAux();
    aux->ensure();
    return *aux;
}

// -----------------------------------------------------------------------------
// 1. Gating: decay_beta FP32 [T][4*H] -> g FP32 [T][H], beta FP32 [T][3*H].
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void gdp_gating_kernel(
    const float* __restrict__ decay_beta, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t T, std::int32_t H) {
    pdl_wait();
    pdl_trigger();
    const std::int32_t idx = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= T * H) return;
    const std::int32_t t = idx / H;
    const std::int32_t h = idx % H;

    const float* row = pdl_coherent(decay_beta) + static_cast<std::int64_t>(t) * (4 * H);
    const float d    = row[h];
    const float sp   = softplus_f32(d + dt_bias[h]);
    g_out[idx]       = -expf(A_log[h]) * sp;

    const float* b_in = row + H + h * kNH;
    float* b_out      = beta_out + static_cast<std::int64_t>(t) * (kNH * H) + h * kNH;
#pragma unroll
    for (int u = 0; u < kNH; ++u) {
        b_out[u] = sigmoid_f32(b_in[u]);
    }
}

// -----------------------------------------------------------------------------
// 2. Gated Output Norm (Mamba2 style: norm_before_gate = false, group_size = 64, silu):
//    g_d = core[t, h, d] * silu(z[t, h, d])
//    out[t, h, d] = bf16(g_d * rsqrt(mean_64(g_d^2) + 1e-5) * w[h*64 + d])
//    1 warp (32 lanes x 2 elems/lane = 64) per (token, head)!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void gdp_out_norm_kernel(
    const __nv_bfloat16* __restrict__ core, const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ o_norm_w, __nv_bfloat16* __restrict__ out,
    std::int32_t T, std::int32_t H, std::int32_t conv_c, std::int32_t qkv_gate_ld) {
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int th      = static_cast<int>(blockIdx.x) * 8 + warp;
    const bool active = (th < T * H);

    const std::int64_t t       = active ? (th / H) : 0;
    const std::int64_t h       = active ? (th % H) : 0;
    const std::int64_t out_dim = static_cast<std::int64_t>(H) * kDVal;
    const int d0               = lane * 2;
    // Preload immutable o_norm_w ahead of pdl_wait() (asm volatile prevents ptxas sinking).
    const float2 w01 = active ? gdp_ld_const_f2(o_norm_w + h * kDVal + d0) : make_float2(0.0f, 0.0f);

    pdl_wait();
    pdl_trigger();
    if (!active) return;

    const __nv_bfloat16* c_ptr = pdl_coherent(core) + t * out_dim + h * kDVal;
    const __nv_bfloat16* z_ptr = pdl_coherent(qkv_gate) + t * qkv_gate_ld + conv_c + h * kDVal;
    __nv_bfloat16* o_ptr       = out + t * out_dim + h * kDVal;

    const float2 cf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(c_ptr + d0));
    const float2 zf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(z_ptr + d0));
    const float g0  = cf.x * silu_f32(zf.x);
    const float g1  = cf.y * silu_f32(zf.y);

    const float sq      = warp_sum(g0 * g0 + g1 * g1);
    const float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(kDVal)) + dims::kRmsEps);

    *reinterpret_cast<__nv_bfloat162*>(o_ptr + d0) =
        __floats2bfloat162_rn(g0 * inv_rms * w01.x, g1 * inv_rms * w01.y);
}

// Fused Gated Output Norm + block-32 OCP MXFP8 activation quantization (0-ULP bit-exact with
// gdp_out_norm + quantize_activations_mxfp8). Each warp owns 1 (token, head) = 64 elements:
// lanes 0..15 reduce block 0 (32 elems) and lanes 16..31 reduce block 1 (32 elems).
__global__ __launch_bounds__(256) void gdp_out_norm_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ core, const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ o_norm_w, std::uint8_t* __restrict__ codes_out,
    std::uint8_t* __restrict__ scales_out, std::int32_t T, std::int32_t H,
    std::int32_t conv_c, std::int32_t qkv_gate_ld,
    __nv_bfloat16* __restrict__ bf16_out = nullptr) {
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int th      = static_cast<int>(blockIdx.x) * 8 + warp;
    const bool active = (th < T * H);

    const std::int64_t t       = active ? (th / H) : 0;
    const std::int64_t h       = active ? (th % H) : 0;
    const std::int64_t out_dim = static_cast<std::int64_t>(H) * kDVal;
    const int d0               = lane * 2;
    const float2 w01 = active ? gdp_ld_const_f2(o_norm_w + h * kDVal + d0) : make_float2(0.0f, 0.0f);

    pdl_wait();
    pdl_trigger();
    if (!active) return;

    const __nv_bfloat16* c_ptr = pdl_coherent(core) + t * out_dim + h * kDVal;
    const __nv_bfloat16* z_ptr = pdl_coherent(qkv_gate) + t * qkv_gate_ld + conv_c + h * kDVal;

    const float2 cf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(c_ptr + d0));
    const float2 zf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(z_ptr + d0));
    const float g0  = cf.x * silu_f32(zf.x);
    const float g1  = cf.y * silu_f32(zf.y);

    const float sq      = warp_sum(g0 * g0 + g1 * g1);
    const float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(kDVal)) + dims::kRmsEps);

    // Match exact BF16 rounding before MXFP8 quantization.
    const __nv_bfloat16 y0_b = __float2bfloat16_rn(g0 * inv_rms * w01.x);
    const __nv_bfloat16 y1_b = __float2bfloat16_rn(g1 * inv_rms * w01.y);
    if (bf16_out != nullptr) {
        *reinterpret_cast<__nv_bfloat162*>(bf16_out + t * out_dim + h * kDVal + d0) =
            __halves2bfloat162(y0_b, y1_b);
    }
    const float y0 = __bfloat162float(y0_b);
    const float y1 = __bfloat162float(y1_b);

    float amax = fmaxf(fabsf(y0), fabsf(y1));
    amax       = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax       = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax       = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax       = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));

    float inv_sc          = 0.0f;
    const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(amax, inv_sc);
    const std::uint8_t q0 = static_cast<std::uint8_t>(
        __nv_cvt_float_to_fp8(fminf(fmaxf(y0 * inv_sc, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
    const std::uint8_t q1 = static_cast<std::uint8_t>(
        __nv_cvt_float_to_fp8(fminf(fmaxf(y1 * inv_sc, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
    const std::uint16_t q2 = static_cast<std::uint16_t>(q0) | (static_cast<std::uint16_t>(q1) << 8);
    *reinterpret_cast<std::uint16_t*>(codes_out + t * out_dim + h * kDVal + d0) = q2;
    if ((lane & 15) == 0) {
        scales_out[t * (out_dim >> 5) + h * 2 + (lane >> 4)] = e8;
    }
}

// -----------------------------------------------------------------------------
// 3. Causal Depthwise Conv1d (width 4) + SiLU.
//    2D parallel over (channels, time_tiles=64) for T > 64 -> 100% SM saturation (~4x faster!).
//    Separate tiny save-state kernel eliminates any WAR race when state_in == state_out.
// -----------------------------------------------------------------------------
constexpr int kConvTileT = 64;

__global__ __launch_bounds__(256) void gdp_conv_prefill_2d_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ state_in, __nv_bfloat16* __restrict__ conv_out,
    std::int32_t T, std::int32_t C, std::int32_t ld) {
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;

    const std::int32_t t0    = static_cast<std::int32_t>(blockIdx.y) * kConvTileT;
    const std::int32_t t_end = min(T, t0 + kConvTileT);
    if (t0 >= t_end) return;

    const float4 w = *reinterpret_cast<const float4*>(conv_w + c * 4);
    auto load_hist = [&](std::int32_t t) -> float {
        if (t < 0) {
            return state_in ? __bfloat162float(state_in[static_cast<std::int64_t>(3 + t) * C + c])
                            : 0.0f;
        }
        return __bfloat162float(qkv_gate[static_cast<std::int64_t>(t) * ld + c]);
    };

    float h0 = load_hist(t0 - 3);
    float h1 = load_hist(t0 - 2);
    float h2 = load_hist(t0 - 1);

    for (std::int32_t t = t0; t < t_end; ++t) {
        const float x = __bfloat162float(qkv_gate[static_cast<std::int64_t>(t) * ld + c]);
        const float y = fmaf(w.x, h0, fmaf(w.y, h1, fmaf(w.z, h2, w.w * x)));
        conv_out[static_cast<std::int64_t>(t) * C + c] = __float2bfloat16_rn(silu_f32(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
}

__global__ __launch_bounds__(256) void gdp_conv_save_state_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, const __nv_bfloat16* state_in,
    __nv_bfloat16* state_out, std::int32_t T, std::int32_t C, std::int32_t ld) {
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C || state_out == nullptr) return;
    // Read all 3 values before writing so in-place state_in == state_out is 100% safe even for T < 3!
    __nv_bfloat16 vals[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const std::int32_t t = T - 3 + k;
        if (t < 0) {
            vals[k] = state_in ? state_in[static_cast<std::int64_t>(3 + t) * C + c]
                               : __float2bfloat16_rn(0.0f);
        } else {
            vals[k] = qkv_gate[static_cast<std::int64_t>(t) * ld + c];
        }
    }
    state_out[0 * C + c] = vals[0];
    state_out[1 * C + c] = vals[1];
    state_out[2 * C + c] = vals[2];
}

__global__ __launch_bounds__(256) void gdp_conv_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ conv_w,
    const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
    __nv_bfloat16* __restrict__ conv_out, std::int32_t T, std::int32_t C, std::int32_t ld) {
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;

    const float4 w = *reinterpret_cast<const float4*>(conv_w + c * 4);
    float h0 = state_in ? __bfloat162float(state_in[0 * C + c]) : 0.0f;
    float h1 = state_in ? __bfloat162float(state_in[1 * C + c]) : 0.0f;
    float h2 = state_in ? __bfloat162float(state_in[2 * C + c]) : 0.0f;

    for (std::int32_t t = 0; t < T; ++t) {
        const float x = __bfloat162float(qkv_gate[static_cast<std::int64_t>(t) * ld + c]);
        const float y = fmaf(w.x, h0, fmaf(w.y, h1, fmaf(w.z, h2, w.w * x)));
        conv_out[static_cast<std::int64_t>(t) * C + c] = __float2bfloat16_rn(silu_f32(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    if (state_out != nullptr) {
        state_out[0 * C + c] = __float2bfloat16_rn(h0);
        state_out[1 * C + c] = __float2bfloat16_rn(h1);
        state_out[2 * C + c] = __float2bfloat16_rn(h2);
    }
}

__global__ __launch_bounds__(256) void gdp_conv_prefill_packed_2d_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_pool, std::int32_t layer, GdpPackedSeqTable table,
    __nv_bfloat16* __restrict__ conv_out, std::int32_t C, std::int32_t ld) {
    const int seq_idx    = static_cast<int>(blockIdx.z);
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (seq_idx >= table.num_seqs || c >= C) return;

    const GdpPackedSeqDesc d = table.seqs[seq_idx];
    const std::int32_t i0    = static_cast<std::int32_t>(blockIdx.y) * kConvTileT;
    const std::int32_t i_end = min(d.length, i0 + kConvTileT);
    if (i0 >= i_end) return;

    const std::size_t layer_stride = static_cast<std::size_t>(kHist) * C;
    const std::size_t slot_stride  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_stride;
    const __nv_bfloat16* st        = conv_pool + static_cast<std::size_t>(d.active_slot) * slot_stride +
                                     static_cast<std::size_t>(layer) * layer_stride;

    const float4 w = *reinterpret_cast<const float4*>(conv_w + c * 4);
    auto load_hist = [&](std::int32_t idx) -> float {
        if (idx < 0) {
            return d.cold_start ? 0.0f : __bfloat162float(st[static_cast<std::int64_t>(3 + idx) * C + c]);
        }
        return __bfloat162float(qkv_gate[static_cast<std::int64_t>(d.offset + idx) * ld + c]);
    };

    float h0 = load_hist(i0 - 3);
    float h1 = load_hist(i0 - 2);
    float h2 = load_hist(i0 - 1);

    for (std::int32_t i = i0; i < i_end; ++i) {
        const std::int64_t t = d.offset + i;
        const float x        = __bfloat162float(qkv_gate[t * ld + c]);
        const float y        = fmaf(w.x, h0, fmaf(w.y, h1, fmaf(w.z, h2, w.w * x)));
        conv_out[t * C + c]  = __float2bfloat16_rn(silu_f32(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
}

__global__ __launch_bounds__(256) void gdp_conv_save_state_packed_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, __nv_bfloat16* __restrict__ conv_pool,
    std::int32_t layer, GdpPackedSeqTable table, std::int32_t C, std::int32_t ld,
    __nv_bfloat16* __restrict__ ckpt_conv_pool = nullptr) {
    const int seq_idx    = static_cast<int>(blockIdx.y);
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (seq_idx >= table.num_seqs || c >= C) return;

    const GdpPackedSeqDesc d       = table.seqs[seq_idx];
    const std::size_t layer_stride = static_cast<std::size_t>(kHist) * C;
    const std::size_t slot_stride  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_stride;
    __nv_bfloat16* st              = conv_pool + static_cast<std::size_t>(d.active_slot) * slot_stride +
                                     static_cast<std::size_t>(layer) * layer_stride;

    // Save optional mid-pass checkpoint conv state BEFORE overwriting `st`.
    if (ckpt_conv_pool != nullptr && d.ckpt_save_offset > 0 && d.ckpt_save_offset <= d.length &&
        d.ckpt_save_slot >= 0) {
        __nv_bfloat16* cst = ckpt_conv_pool +
                             static_cast<std::size_t>(d.ckpt_save_slot) * slot_stride +
                             static_cast<std::size_t>(layer) * layer_stride;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const std::int32_t idx = d.ckpt_save_offset - 3 + k;
            if (idx < 0) {
                cst[k * C + c] = d.cold_start ? __float2bfloat16_rn(0.0f)
                                              : st[static_cast<std::int64_t>(3 + idx) * C + c];
            } else {
                cst[k * C + c] = qkv_gate[static_cast<std::int64_t>(d.offset + idx) * ld + c];
            }
        }
    }

    __nv_bfloat16 vals[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const std::int32_t idx = d.length - 3 + k;
        if (idx < 0) {
            vals[k] = d.cold_start ? __float2bfloat16_rn(0.0f)
                                   : st[static_cast<std::int64_t>(3 + idx) * C + c];
        } else {
            vals[k] = qkv_gate[static_cast<std::int64_t>(d.offset + idx) * ld + c];
        }
    }
    st[0 * C + c] = vals[0];
    st[1 * C + c] = vals[1];
    st[2 * C + c] = vals[2];
}

// Vectorized 4-channel/thread Decode (T=1 in-place) & Verify Record (T=1..16 non-mutating, or
// anchor-0 in-place commit) — preloads immutable conv_w ahead of pdl_wait() and calls pdl_wait()
// BEFORE pdl_trigger() so a dependent gdp_recurrent_step_kernel<PreloadRec=true> sees settled
// rec_pool and active_slots/ctrl immediately on launch!
template <bool RecordMode, bool Batched, bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(256) void gdp_conv_step_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_pool, std::int32_t layer,
    const GdpStepControl* __restrict__ ctrl, const std::int32_t* __restrict__ active_slots,
    __nv_bfloat16* __restrict__ rec_conv, std::int32_t B, std::int32_t T_per_seq,
    __nv_bfloat16* __restrict__ conv_out, std::int32_t C, std::int32_t ld) {
    const int b           = Batched ? static_cast<int>(blockIdx.y) : 0;
    const std::int32_t c4 = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const bool active     = (b < B && c4 < C);

    float4 w[4];
    if (active) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            w[s] = gdp_ld_const_f4(conv_w + static_cast<std::int64_t>(c4 + s) * 4);
        }
    }

    pdl_wait();
    pdl_trigger();
    if (!active) return;

    const std::int32_t slot = Batched ? pdl_coherent(active_slots)[b] : pdl_coherent(ctrl)->source_slot;
    if (slot < 0) return;
    const std::size_t layer_stride = static_cast<std::size_t>(kHist) * C;
    const std::size_t slot_stride  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_stride;
    __nv_bfloat16* st              = pdl_coherent(conv_pool) +
                                     static_cast<std::size_t>(slot) * slot_stride +
                                     static_cast<std::size_t>(layer) * layer_stride;

    const uint2 st0 = *reinterpret_cast<const uint2*>(st + 0 * C + c4);
    const uint2 st1 = *reinterpret_cast<const uint2*>(st + 1 * C + c4);
    const uint2 st2 = *reinterpret_cast<const uint2*>(st + 2 * C + c4);
    auto u2_to_f4   = [](uint2 u, float (&out)[4]) {
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 a          = __bfloat1622float2(p[0]);
        const float2 b2         = __bfloat1622float2(p[1]);
        out[0]                  = a.x;
        out[1]                  = a.y;
        out[2]                  = b2.x;
        out[3]                  = b2.y;
    };
    float h0[4], h1[4], h2[4];
    u2_to_f4(st0, h0);
    u2_to_f4(st1, h1);
    u2_to_f4(st2, h2);

    const __nv_bfloat16* qg = pdl_coherent(qkv_gate);
    const std::int32_t T    = RecordMode ? T_per_seq : 1;
    uint2 last_h0 = st0, last_h1 = st1, last_h2 = st2;

    for (std::int32_t t = 0; t < T; ++t) {
        const std::int64_t row = static_cast<std::int64_t>(b) * T + t;
        const uint2 xb         = *reinterpret_cast<const uint2*>(qg + row * ld + c4);
        float x[4];
        u2_to_f4(xb, x);
        __nv_bfloat16 out4[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float y = fmaf(w[s].x, h0[s], fmaf(w[s].y, h1[s], fmaf(w[s].z, h2[s], w[s].w * x[s])));
            out4[s]       = __float2bfloat16_rn(silu_f32(y));
            h0[s]         = h1[s];
            h1[s]         = h2[s];
            h2[s]         = x[s];
        }
        *reinterpret_cast<uint2*>(conv_out + row * C + c4) = *reinterpret_cast<const uint2*>(out4);
        if constexpr (RecordMode) {
            if ((!InPlaceAnchor0 || t > 0) && rec_conv != nullptr) {
                const std::size_t rec_col =
                    (static_cast<std::size_t>(b) * gdp_dims::kLayers + layer) * kMaxW + t;
                *reinterpret_cast<uint2*>(rec_conv + rec_col * C + c4) = xb;
            }
            if constexpr (InPlaceAnchor0) {
                if (t == 0) {
                    *reinterpret_cast<uint2*>(st + 0 * C + c4) = st1;
                    *reinterpret_cast<uint2*>(st + 1 * C + c4) = st2;
                    *reinterpret_cast<uint2*>(st + 2 * C + c4) = xb;
                }
            }
        }
        last_h0 = last_h1;
        last_h1 = last_h2;
        last_h2 = xb;
    }

    if constexpr (!RecordMode) {
        *reinterpret_cast<uint2*>(st + 0 * C + c4) = last_h0;
        *reinterpret_cast<uint2*>(st + 1 * C + c4) = last_h1;
        *reinterpret_cast<uint2*>(st + 2 * C + c4) = last_h2;
    }
}

// Vectorized 4-channel/thread causal depthwise conv1d (width 4) + SiLU over a finalized
// SpecTreeDesc (M <= 16). Follows Heavy-Child-Last DFS with 3 bank-conflict-free SMEM conv
// checkpoints (zero local memory, STACK:0 LOCAL:0), preloads conv_w ahead of pdl_wait(), and
// calls pdl_wait() before pdl_trigger() so a dependent tree recurrence kernel sees settled rec_pool!
template <bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(256) void gdp_conv_tree_vec4_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_pool, std::int32_t layer,
    const SpecTreeDesc* __restrict__ tree, const GdpStepControl* __restrict__ ctrl,
    __nv_bfloat16* __restrict__ rec_conv, __nv_bfloat16* __restrict__ conv_out,
    std::int32_t C, std::int32_t ld) {
    const int tid         = static_cast<int>(threadIdx.x);
    const std::int32_t c4 = static_cast<std::int32_t>(blockIdx.x * blockDim.x + tid) * 4;
    const bool active     = (c4 < C);

    float4 w[4];
    if (active) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            w[s] = gdp_ld_const_f4(conv_w + static_cast<std::int64_t>(c4 + s) * 4);
        }
    }

    pdl_wait();
    pdl_trigger();
    if (!active) return;

    const SpecTreeDesc* t_ptr = pdl_coherent(tree);
    const std::int32_t M      = min(max(t_ptr->num_nodes, 0), kSpecTreeMaxNodes);
    if (M <= 0) return;

    const std::int32_t slot = ctrl ? pdl_coherent(ctrl)->source_slot : t_ptr->active_slot;
    if (slot < 0) return;

    const std::size_t layer_stride = static_cast<std::size_t>(kHist) * C;
    const std::size_t slot_stride  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_stride;
    __nv_bfloat16* st              = pdl_coherent(conv_pool) +
                                     static_cast<std::size_t>(slot) * slot_stride +
                                     static_cast<std::size_t>(layer) * layer_stride;

    uint2 h0 = *reinterpret_cast<const uint2*>(st + 0 * C + c4);
    uint2 h1 = *reinterpret_cast<const uint2*>(st + 1 * C + c4);
    uint2 h2 = *reinterpret_cast<const uint2*>(st + 2 * C + c4);

    // Per-thread column indexing -> zero bank conflicts, zero __syncthreads(), zero local spills.
    __shared__ alignas(16) uint2 s_hckpt[kSpecTreeMaxCheckpoints][3][256];

    const __nv_bfloat16* qg = pdl_coherent(qkv_gate);
    for (std::int32_t step = 0; step < M; ++step) {
        const int load_slot = static_cast<int>(t_ptr->dfs_load_slot[step]);
        const int u         = static_cast<int>(t_ptr->dfs_order[step]);
        const int save_slot = static_cast<int>(t_ptr->dfs_save_slot[step]);
        if (u < 0 || u >= M) continue;

        if (load_slot >= 0 && load_slot < kSpecTreeMaxCheckpoints) {
            h0 = s_hckpt[load_slot][0][tid];
            h1 = s_hckpt[load_slot][1][tid];
            h2 = s_hckpt[load_slot][2][tid];
        }

        const uint2 xb = *reinterpret_cast<const uint2*>(qg + static_cast<std::int64_t>(u) * ld + c4);
        if (rec_conv != nullptr && (!InPlaceAnchor0 || u != 0)) {
            const std::size_t rec_col =
                static_cast<std::size_t>(layer) * kMaxW + static_cast<std::size_t>(u);
            *reinterpret_cast<uint2*>(rec_conv + rec_col * C + c4) = xb;
        }

        float f0[4], f1[4], f2[4], fx[4];
        gdp_u2_to_f4(h0, f0);
        gdp_u2_to_f4(h1, f1);
        gdp_u2_to_f4(h2, f2);
        gdp_u2_to_f4(xb, fx);

        __nv_bfloat16 out4[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float y =
                fmaf(w[s].x, f0[s], fmaf(w[s].y, f1[s], fmaf(w[s].z, f2[s], w[s].w * fx[s])));
            out4[s] = __float2bfloat16_rn(silu_f32(y));
        }
        *reinterpret_cast<uint2*>(conv_out + static_cast<std::int64_t>(u) * C + c4) =
            *reinterpret_cast<const uint2*>(out4);

        h0 = h1;
        h1 = h2;
        h2 = xb;

        if constexpr (InPlaceAnchor0) {
            if (u == 0) {
                *reinterpret_cast<uint2*>(st + 0 * C + c4) = h0;
                *reinterpret_cast<uint2*>(st + 1 * C + c4) = h1;
                *reinterpret_cast<uint2*>(st + 2 * C + c4) = h2;
            }
        }
        if (save_slot >= 0 && save_slot < kSpecTreeMaxCheckpoints) {
            s_hckpt[save_slot][0][tid] = h0;
            s_hckpt[save_slot][1][tid] = h1;
            s_hckpt[save_slot][2][tid] = h2;
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Register-Resident 1-Warp Zero-Barrier Gated DeltaProduct Recurrence Core.
//    Block: 32 threads (1 warp) = 8 v-rows x 4 k-lanes (each thread holds 32 floats of S[v_row]).
//    Grid: H * 8 CTAs (96 CTAs at TP=2 -> 100% SM occupancy on GB10, 0 __syncthreads()!).
// -----------------------------------------------------------------------------
constexpr int kGdpVBlocks = kDVal / 8;  // 8 CTAs per head (8 v-rows per 32-thread warp CTA)

// Bank-conflict-free float4 swizzle for 128-float (32-float4) shared vector s_qk:
//   load_norm_vec128_warp writes vector j = lane (0..31);
//   gdp_step_token_warp / fold reads vector j = 8 * (lane & 3) + i (stride 8 -> 4-way conflict without swizzle!).
//   j ^ (j >> 3) maps all 4 k-lanes onto distinct bank quartets while keeping stores conflict-free.
__device__ __forceinline__ int gdp_qk_vec_idx(int j) { return j ^ (j >> 3); }

// Canonical 4-element L2-norm sum-of-squares and 8-element FMA dot product shared across ALL
// KLanes=4/8/16 recurrence and fold kernels. Tree-reducing 16 groups of 8 as ((p0+p1)+(p2+p3))+...
// guarantees 100% bit-exact (0-ULP) FP32 state & output parity across prefill, decode, verify,
// TURBO-3k, v4, tree verify, and fold with zero overhead!
__device__ __forceinline__ float gdp_sq4_f32(float a, float b, float c, float d) {
    return fmaf(a, a, fmaf(b, b, fmaf(c, c, d * d)));
}

__device__ __forceinline__ float gdp_dot8_f32(
    float s0, float s1, float s2, float s3, float s4, float s5, float s6, float s7,
    float k0, float k1, float k2, float k3, float k4, float k5, float k6, float k7) {
    return fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, fmaf(s3, k3,
           fmaf(s4, k4, fmaf(s5, k5, fmaf(s6, k6, s7 * k7)))))));
}

__device__ __forceinline__ float gdp_dot8_f4_f32(const float* s8, float4 k0, float4 k1) {
    return gdp_dot8_f32(s8[0], s8[1], s8[2], s8[3], s8[4], s8[5], s8[6], s8[7],
                        k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w);
}

__device__ __forceinline__ void load_norm_vec128_warp(
    const __nv_bfloat16* __restrict__ src, float* s_vec, int lane) {
    const uint2 raw          = *reinterpret_cast<const uint2*>(src + lane * 4);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0          = __bfloat1622float2(p2[0]);
    const float2 f1          = __bfloat1622float2(p2[1]);
    const float sq           = warp_sum(gdp_sq4_f32(f0.x, f0.y, f1.x, f1.y));
    const float inv          = rsqrtf(sq + kL2Eps);
    reinterpret_cast<float4*>(s_vec)[gdp_qk_vec_idx(lane)] =
        make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
    __syncwarp();
}

// Apply one full token (decay + 3 Householder updates + q-read) to register-resident S_reg[32].
// Zero __syncthreads(): single-warp lockstep with coalesced uint2 + conflict-free float4 SMEM loads.
__device__ __forceinline__ void gdp_step_token_warp(
    float (&S_reg)[32], const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr, const __nv_bfloat16* __restrict__ v_ptr,
    float g_log, const float* __restrict__ beta3, __nv_bfloat16* __restrict__ o_ptr,
    float* s_qk, int lane, int v_row, int k_lane) {
    const float decay = __expf(g_log);
#pragma unroll
    for (int j = 0; j < 32; ++j) S_reg[j] *= decay;

    const float4* s_qk4 = reinterpret_cast<const float4*>(s_qk);
    // 3 consecutive Householder rank-1 delta-rule updates (reloads 1-cycle LDS.128 from s_qk
    // instead of pinning 32 live kv[8] registers -> higher SM occupancy & 0 spills!):
#pragma unroll
    for (int u = 0; u < kNH; ++u) {
        load_norm_vec128_warp(k_ptr + u * kDKey, s_qk, lane);
        const float v_val = __bfloat162float(v_ptr[u * kDVal + v_row]);
        float p[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 k0 = s_qk4[gdp_qk_vec_idx(k_lane * 8 + g * 2 + 0)];
            const float4 k1 = s_qk4[gdp_qk_vec_idx(k_lane * 8 + g * 2 + 1)];
            p[g]            = gdp_dot8_f4_f32(&S_reg[g * 8], k0, k1);
        }
        float dot = (p[0] + p[1]) + (p[2] + p[3]);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);

        const float delta = beta3[u] * (v_val - dot);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 kv  = s_qk4[gdp_qk_vec_idx(k_lane * 8 + i)];
            S_reg[i * 4 + 0] = fmaf(delta, kv.x, S_reg[i * 4 + 0]);
            S_reg[i * 4 + 1] = fmaf(delta, kv.y, S_reg[i * 4 + 1]);
            S_reg[i * 4 + 2] = fmaf(delta, kv.z, S_reg[i * 4 + 2]);
            S_reg[i * 4 + 3] = fmaf(delta, kv.w, S_reg[i * 4 + 3]);
        }
        __syncwarp();
    }

    // Read state with L2-normalized q * (1 / sqrt(128)):
    load_norm_vec128_warp(q_ptr, s_qk, lane);
    float op[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4 q0 = s_qk4[gdp_qk_vec_idx(k_lane * 8 + g * 2 + 0)];
        const float4 q1 = s_qk4[gdp_qk_vec_idx(k_lane * 8 + g * 2 + 1)];
        op[g]           = gdp_dot8_f4_f32(&S_reg[g * 8], q0, q1);
    }
    float out_dot = (op[0] + op[1]) + (op[2] + op[3]);
    out_dot += __shfl_xor_sync(0xffffffffu, out_dot, 1);
    out_dot += __shfl_xor_sync(0xffffffffu, out_dot, 2);
    if (k_lane == 0) {
        o_ptr[v_row] = __float2bfloat16_rn(out_dot * kQScale);
    }
    __syncwarp();
}

__global__ __launch_bounds__(32) void gdp_recurrent_prefill_kernel(
    const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g,
    const float* __restrict__ beta, const float* state_in,
    float* state_out, __nv_bfloat16* __restrict__ core_out,
    std::int32_t T, std::int32_t H,
    std::int32_t ckpt_save_offset = 0, __nv_bfloat16* __restrict__ ckpt_rec_bf16 = nullptr) {
    const int hv     = static_cast<int>(blockIdx.x);
    const int h      = hv >> 3;
    const int v_blk  = hv & 7;
    const int lane   = static_cast<int>(threadIdx.x);
    const int v_row  = v_blk * 8 + (lane >> 2);  // 0..63
    const int k_lane = lane & 3;                 // 0..3

    const std::int32_t q_dim = H * kDKey;
    const std::int32_t k_dim = H * kNH * kDKey;
    const std::int32_t C     = q_dim + k_dim + H * kNH * kDVal;

    float S_reg[32];
    const std::size_t head_off = static_cast<std::size_t>(h) * kDVal * kDKey +
                                 static_cast<std::size_t>(v_row) * kDKey + k_lane * 32;
    if (state_in != nullptr) {
        const float4* sp = reinterpret_cast<const float4*>(state_in + head_off);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f      = sp[i];
            S_reg[i * 4 + 0]    = f.x;
            S_reg[i * 4 + 1]    = f.y;
            S_reg[i * 4 + 2]    = f.z;
            S_reg[i * 4 + 3]    = f.w;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 32; ++j) S_reg[j] = 0.0f;
    }

    __shared__ alignas(16) float s_qk[kDKey];

    for (std::int32_t t = 0; t < T; ++t) {
        const __nv_bfloat16* row = conv_out + static_cast<std::int64_t>(t) * C;
        const __nv_bfloat16* q_p = row + h * kDKey;
        const __nv_bfloat16* k_p = row + q_dim + h * (kNH * kDKey);
        const __nv_bfloat16* v_p = row + q_dim + k_dim + h * (kNH * kDVal);
        const float g_log        = g[static_cast<std::int64_t>(t) * H + h];
        const float* b3          = beta + static_cast<std::int64_t>(t) * (H * kNH) + h * kNH;
        __nv_bfloat16* o_p       = core_out + static_cast<std::int64_t>(t) * (H * kDVal) + h * kDVal;
        gdp_step_token_warp(S_reg, q_p, k_p, v_p, g_log, b3, o_p, s_qk, lane, v_row, k_lane);
        if (ckpt_rec_bf16 != nullptr && t + 1 == ckpt_save_offset) {
            __nv_bfloat162* cp = reinterpret_cast<__nv_bfloat162*>(ckpt_rec_bf16 + head_off);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                cp[i] = __floats2bfloat162_rn(S_reg[i * 2 + 0], S_reg[i * 2 + 1]);
            }
        }
    }

    if (state_out != nullptr) {
        float4* dp = reinterpret_cast<float4*>(state_out + head_off);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dp[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1], S_reg[i * 4 + 2], S_reg[i * 4 + 3]);
        }
    }
}

__global__ __launch_bounds__(32) void gdp_recurrent_prefill_packed_kernel(
    const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ rec_pool, std::int32_t layer,
    GdpPackedSeqTable table, __nv_bfloat16* __restrict__ core_out, std::int32_t H,
    __nv_bfloat16* __restrict__ ckpt_rec_pool = nullptr) {
    const int hv      = static_cast<int>(blockIdx.x);
    const int h       = hv >> 3;
    const int v_blk   = hv & 7;
    const int seq_idx = static_cast<int>(blockIdx.y);
    if (seq_idx >= table.num_seqs) return;

    const GdpPackedSeqDesc d = table.seqs[seq_idx];
    const int lane   = static_cast<int>(threadIdx.x);
    const int v_row  = v_blk * 8 + (lane >> 2);
    const int k_lane = lane & 3;

    const std::size_t layer_elems = static_cast<std::size_t>(H) * kDVal * kDKey;
    const std::size_t slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_elems;
    float* st = rec_pool + static_cast<std::size_t>(d.active_slot) * slot_elems +
                static_cast<std::size_t>(layer) * layer_elems;
    __nv_bfloat16* ckpt_st =
        (ckpt_rec_pool != nullptr && d.ckpt_save_offset > 0 && d.ckpt_save_slot >= 0)
            ? (ckpt_rec_pool + static_cast<std::size_t>(d.ckpt_save_slot) * slot_elems +
               static_cast<std::size_t>(layer) * layer_elems)
            : nullptr;
    const std::size_t head_off = static_cast<std::size_t>(h) * kDVal * kDKey +
                                 static_cast<std::size_t>(v_row) * kDKey + k_lane * 32;

    float S_reg[32];
    if (!d.cold_start) {
        const float4* sp = reinterpret_cast<const float4*>(st + head_off);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f   = sp[i];
            S_reg[i * 4 + 0] = f.x;
            S_reg[i * 4 + 1] = f.y;
            S_reg[i * 4 + 2] = f.z;
            S_reg[i * 4 + 3] = f.w;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 32; ++j) S_reg[j] = 0.0f;
    }

    const std::int32_t q_dim = H * kDKey;
    const std::int32_t k_dim = H * kNH * kDKey;
    const std::int32_t C     = q_dim + k_dim + H * kNH * kDVal;

    __shared__ alignas(16) float s_qk[kDKey];

    for (std::int32_t i = 0; i < d.length; ++i) {
        const std::int64_t t     = d.offset + i;
        const __nv_bfloat16* row = conv_out + t * C;
        const __nv_bfloat16* q_p = row + h * kDKey;
        const __nv_bfloat16* k_p = row + q_dim + h * (kNH * kDKey);
        const __nv_bfloat16* v_p = row + q_dim + k_dim + h * (kNH * kDVal);
        const float g_log        = g[t * H + h];
        const float* b3          = beta + t * (H * kNH) + h * kNH;
        __nv_bfloat16* o_p       = core_out + t * (H * kDVal) + h * kDVal;
        gdp_step_token_warp(S_reg, q_p, k_p, v_p, g_log, b3, o_p, s_qk, lane, v_row, k_lane);
        if (ckpt_st != nullptr && i + 1 == d.ckpt_save_offset) {
            __nv_bfloat162* cp = reinterpret_cast<__nv_bfloat162*>(ckpt_st + head_off);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                cp[j] = __floats2bfloat162_rn(S_reg[j * 2 + 0], S_reg[j * 2 + 1]);
            }
        }
    }

    float4* dp = reinterpret_cast<float4*>(st + head_off);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dp[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1], S_reg[i * 4 + 2], S_reg[i * 4 + 3]);
    }
}

// -----------------------------------------------------------------------------
// 4B. 2-Stage FLA Chunked WY BF16 Tensor Core GDP Prefill (C = 16 -> L = 48 micro-steps).
//     Stage 1 (`gdp_chunk_wy_prep_kernel`, grid = (num_chunks, H) = 1,536 CTAs at T=2048):
//       100% parallel across ALL chunks & heads! Computes L2-normalized K/Q, A = K@K^T,
//       T = (I+A)^{-1}, W = T@(beta*e^G*K), U = T@(beta*V), K_tilde^T = (e^{G_end-G}*K)^T,
//       Q_scaled = e^G*Q, M = causal_decay(Q@K^T), and exp(G_end) into ws.linear_ws scratch!
//     Stage 2 (`gdp_chunk_state_scan_kernel`, grid = H * 4 = 48 CTAs, 128t = 4 warps):
//       Holds FP32 state S[16][128] permanently in MMA accumulator registers `S_reg[4][4]`
//       (16 FP32 regs/thread!), streams W/U/Q/M/K_T via cp.async with zero-bank-conflict
//       swizzled/padded BF16 SMEM, and runs pure NT BF16 mma.sync.aligned.m16n8k16 (~28 MMAs/warp)!
// -----------------------------------------------------------------------------
constexpr int kGdpChunkT     = 16;
constexpr int kGdpChunkL     = kGdpChunkT * kNH;  // 48
constexpr int kGdpScanVBlks  = kDVal / 32;        // 2 CTAs per head (32 v-rows/CTA -> 2x less W/K_T/Q/M L2 traffic!)
constexpr int kGdpWy16VBlks  = kDVal / 16;        // 4 CTAs per head for Cluster(4) WY-16 verify
constexpr int kPad48         = 56;                // 56 BF16 = 112 B = 28 banks -> 0 bank conflicts!

__device__ __forceinline__ int bf_swiz128(int row, int col_bf16) {
    return col_bf16 ^ ((row & 7) << 3);
}

__device__ __forceinline__ int bf_swiz64(int row, int col_bf16) {
    return col_bf16 ^ ((row & 7) << 3);
}

__device__ __forceinline__ void gdp_cp_async16(void* smem, const void* gmem) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(gmem) : "memory");
}

__device__ __forceinline__ void gdp_cp_async16_ca(void* smem, const void* gmem) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(gmem) : "memory");
}

__device__ __forceinline__ void gdp_cp_async16_l256_zfill(void* smem, const void* gmem,
                                                          bool valid) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int src_sz   = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;"
                 ::"r"(dst), "l"(gmem), "r"(src_sz)
                 : "memory");
}

// Warp-coalesced 128-bit store for an m16n8 MMA tile (rows r0, r0+8; 8 BF16 cols = 16 B each).
__device__ __forceinline__ void gdp_st_mma16x8_u4_pred(
    __nv_bfloat16* row0_ptr, __nv_bfloat16* row8_ptr, bool ok0, bool ok8,
    float d0, float d1, float d2, float d3, int tg) {
    const __nv_bfloat162 b_lo = __floats2bfloat162_rn(d0, d1);
    const __nv_bfloat162 b_hi = __floats2bfloat162_rn(d2, d3);
    const std::uint32_t p_lo  = *reinterpret_cast<const std::uint32_t*>(&b_lo);
    const std::uint32_t p_hi  = *reinterpret_cast<const std::uint32_t*>(&b_hi);
    const int base            = static_cast<int>(threadIdx.x) & 28;
    const std::uint32_t r0_0  = __shfl_sync(0xffffffffu, p_lo, base + 0);
    const std::uint32_t r0_1  = __shfl_sync(0xffffffffu, p_lo, base + 1);
    const std::uint32_t r0_2  = __shfl_sync(0xffffffffu, p_lo, base + 2);
    const std::uint32_t r0_3  = __shfl_sync(0xffffffffu, p_lo, base + 3);
    const std::uint32_t r8_0  = __shfl_sync(0xffffffffu, p_hi, base + 0);
    const std::uint32_t r8_1  = __shfl_sync(0xffffffffu, p_hi, base + 1);
    const std::uint32_t r8_2  = __shfl_sync(0xffffffffu, p_hi, base + 2);
    const std::uint32_t r8_3  = __shfl_sync(0xffffffffu, p_hi, base + 3);
    if (tg == 0 && ok0) {
        *reinterpret_cast<uint4*>(row0_ptr) = make_uint4(r0_0, r0_1, r0_2, r0_3);
    } else if (tg == 1 && ok8) {
        *reinterpret_cast<uint4*>(row8_ptr) = make_uint4(r8_0, r8_1, r8_2, r8_3);
    }
}

__device__ __forceinline__ void gdp_st_mma16x8_u4(__nv_bfloat16* row0_ptr, __nv_bfloat16* row8_ptr,
                                                  float d0, float d1, float d2, float d3, int tg) {
    gdp_st_mma16x8_u4_pred(row0_ptr, row8_ptr, true, true, d0, d1, d2, d3, tg);
}

// In-register 8x8 BF16 transpose across an 8-lane sub-warp (`r = lane & 7`).
// Input: thread r holds row r = (p0, p1, p2, p3) = 4 x bf16x2 (cols 0..7).
// Output: thread r holds col r = (o0, o1, o2, o3) = 4 x bf16x2 (rows 0..7).
__device__ __forceinline__ uint4 gdp_transpose_8x8_bf16(std::uint32_t p0, std::uint32_t p1,
                                                        std::uint32_t p2, std::uint32_t p3, int r) {
    const bool c0 = (r & 1) != 0;
    const bool c1 = (r & 2) != 0;
    const bool c2 = (r & 4) != 0;

    const std::uint32_t x0 = __shfl_xor_sync(0xffffffffu, p0, 1);
    const std::uint32_t x1 = __shfl_xor_sync(0xffffffffu, p1, 1);
    const std::uint32_t x2 = __shfl_xor_sync(0xffffffffu, p2, 1);
    const std::uint32_t x3 = __shfl_xor_sync(0xffffffffu, p3, 1);
    const std::uint32_t q0 = c0 ? __byte_perm(x0, p0, 0x7632u) : __byte_perm(p0, x0, 0x5410u);
    const std::uint32_t q1 = c0 ? __byte_perm(x1, p1, 0x7632u) : __byte_perm(p1, x1, 0x5410u);
    const std::uint32_t q2 = c0 ? __byte_perm(x2, p2, 0x7632u) : __byte_perm(p2, x2, 0x5410u);
    const std::uint32_t q3 = c0 ? __byte_perm(x3, p3, 0x7632u) : __byte_perm(p3, x3, 0x5410u);

    const std::uint32_t t01 = __shfl_xor_sync(0xffffffffu, c1 ? q0 : q1, 2);
    const std::uint32_t t23 = __shfl_xor_sync(0xffffffffu, c1 ? q2 : q3, 2);
    const std::uint32_t u0  = c1 ? t01 : q0;
    const std::uint32_t u1  = c1 ? q1 : t01;
    const std::uint32_t u2  = c1 ? t23 : q2;
    const std::uint32_t u3  = c1 ? q3 : t23;

    const std::uint32_t s0 = __shfl_xor_sync(0xffffffffu, c2 ? u0 : u2, 4);
    const std::uint32_t s1 = __shfl_xor_sync(0xffffffffu, c2 ? u1 : u3, 4);
    return c2 ? make_uint4(s0, s1, u2, u3) : make_uint4(u0, u1, s0, s1);
}

__device__ __forceinline__ void gdp_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void gdp_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

__device__ __forceinline__ void gdp_ldmatrix_x4(
    std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2, std::uint32_t& r3, const void* smem) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

__device__ __forceinline__ void gdp_ldmatrix_x2(
    std::uint32_t& r0, std::uint32_t& r1, const void* smem) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(a));
}

__device__ __forceinline__ void gdp_ldmatrix_x2_trans(
    std::uint32_t& r0, std::uint32_t& r1, const void* smem) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(a));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// D[16, 8] += A[16, 128] @ B[8, 128]^T where A and B are bf_swiz128-swizzled BF16 [*, 128]!
__device__ __forceinline__ void warp_gemm_nt_bf16_swiz128(
    const __nv_bfloat16 (*A)[kDKey], int a_r0, const __nv_bfloat16 (*B)[kDKey], int b_r0,
    float& d0, float& d1, float& d2, float& d3, int lane) {
    const int rA = a_r0 + (lane & 15);
    const int kA = (lane >> 4) * 8;
    const int rB = b_r0 + (lane & 7);
    const int kB = ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int ks = 0; ks < kDKey; ks += 16) {
        std::uint32_t a0, a1, a2, a3, b0, b1;
        gdp_ldmatrix_x4(a0, a1, a2, a3, &A[rA][bf_swiz128(rA, ks + kA)]);
        gdp_ldmatrix_x2(b0, b1, &B[rB][bf_swiz128(rB, ks + kB)]);
        mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
}

// D[16, 8] += A[16, K] @ B[8, K]^T where A and B are row-major BF16 with stride kPad48 (56)!
__device__ __forceinline__ void warp_gemm_nt_bf16_pad48(
    const __nv_bfloat16* A, const __nv_bfloat16* B, int K,
    float& d0, float& d1, float& d2, float& d3, int lane) {
    const int rA = lane & 15;
    const int kA = (lane >> 4) * 8;
    const int rB = lane & 7;
    const int kB = ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int ks = 0; ks < K; ks += 16) {
        std::uint32_t a0, a1, a2, a3, b0, b1;
        gdp_ldmatrix_x4(a0, a1, a2, a3, A + rA * kPad48 + ks + kA);
        gdp_ldmatrix_x2(b0, b1, B + rB * kPad48 + ks + kB);
        mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
}

// D[16, 8] += A[16, 16] @ B[16, 8] (non-transposed B) from BF16 with stride kPad48.
__device__ __forceinline__ void warp_gemm_nn_bf16_16x8(
    const __nv_bfloat16* A, const __nv_bfloat16* B,
    float& d0, float& d1, float& d2, float& d3, int lane) {
    std::uint32_t a0, a1, a2, a3, b0, b1;
    gdp_ldmatrix_x4(a0, a1, a2, a3, A + (lane & 15) * kPad48 + (lane >> 4) * 8);
    gdp_ldmatrix_x2_trans(b0, b1, B + (lane & 15) * kPad48);
    mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

struct GdpChunkWorkspace {
    __nv_bfloat16* W     = nullptr;  // [H][num_chunks][48][128]
    __nv_bfloat16* U     = nullptr;  // [H][num_chunks][48][64]
    __nv_bfloat16* K_T   = nullptr;  // [H][num_chunks][128][48] (pre-scaled by exp(G_end - G_j))
    __nv_bfloat16* Q     = nullptr;  // [H][num_chunks][16][128] (pre-scaled by exp(G_tok))
    __nv_bfloat16* M     = nullptr;  // [H][num_chunks][16][48]  (causal_decay(Q @ K^T))
    float* G_end         = nullptr;  // [H][num_chunks]          (exp(G_end))
};

std::size_t gdp_chunk_workspace_bytes_nc(std::size_t nc, std::int32_t H) {
    const std::size_t hn = static_cast<std::size_t>(H) * nc;
    return align256(hn * kGdpChunkL * kDKey * sizeof(__nv_bfloat16)) +
           align256(hn * kGdpChunkL * kDVal * sizeof(__nv_bfloat16)) +
           align256(hn * kDKey * kGdpChunkL * sizeof(__nv_bfloat16)) +
           align256(hn * kGdpChunkT * kDKey * sizeof(__nv_bfloat16)) +
           align256(hn * kGdpChunkT * kGdpChunkL * sizeof(__nv_bfloat16)) +
           align256(hn * sizeof(float));
}

std::size_t gdp_chunk_workspace_bytes(std::int32_t T, std::int32_t H) {
    return gdp_chunk_workspace_bytes_nc(static_cast<std::size_t>(div_up(T, kGdpChunkT)), H);
}

GdpChunkWorkspace make_gdp_chunk_workspace_nc(void* base, std::size_t nc, std::int32_t H) {
    const std::size_t hn = static_cast<std::size_t>(H) * nc;
    auto* p              = static_cast<std::uint8_t*>(base);
    auto take            = [&](std::size_t bytes) -> void* {
        void* r = p;
        p += align256(bytes);
        return r;
    };
    GdpChunkWorkspace ws;
    ws.W     = static_cast<__nv_bfloat16*>(take(hn * kGdpChunkL * kDKey * sizeof(__nv_bfloat16)));
    ws.U     = static_cast<__nv_bfloat16*>(take(hn * kGdpChunkL * kDVal * sizeof(__nv_bfloat16)));
    ws.K_T   = static_cast<__nv_bfloat16*>(take(hn * kDKey * kGdpChunkL * sizeof(__nv_bfloat16)));
    ws.Q     = static_cast<__nv_bfloat16*>(take(hn * kGdpChunkT * kDKey * sizeof(__nv_bfloat16)));
    ws.M     = static_cast<__nv_bfloat16*>(take(hn * kGdpChunkT * kGdpChunkL * sizeof(__nv_bfloat16)));
    ws.G_end = static_cast<float*>(take(hn * sizeof(float)));
    return ws;
}

GdpChunkWorkspace make_gdp_chunk_workspace(void* base, std::int32_t T, std::int32_t H) {
    return make_gdp_chunk_workspace_nc(base, static_cast<std::size_t>(div_up(T, kGdpChunkT)), H);
}

// Per-panel packed multi-sequence descriptor passed by value (< 600 B in constant memory).
struct GdpPackedPanelDesc {
    std::int32_t seq_idx[kGdpMaxPackedSeqs];
    std::int32_t seq_t_off[kGdpMaxPackedSeqs];
    std::int32_t cur_t[kGdpMaxPackedSeqs];
    std::int32_t chunk_base[kGdpMaxPackedSeqs + 1];
    std::int32_t num_active   = 0;
    std::int32_t total_chunks = 0;
};

__device__ __forceinline__ void load_conv_bf16x4(
    const __nv_bfloat16* __restrict__ qkv_gate_seq, const __nv_bfloat16* __restrict__ conv_state_in,
    std::int32_t st, std::int32_t c_base, std::int32_t C, std::int32_t ld, float (&out)[4]) {
    if (st < 0) {
        if (conv_state_in == nullptr) {
            out[0] = out[1] = out[2] = out[3] = 0.0f;
            return;
        }
        const uint2 raw = *reinterpret_cast<const uint2*>(
            conv_state_in + static_cast<std::int64_t>(3 + st) * C + c_base);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0          = __bfloat1622float2(p2[0]);
        const float2 f1          = __bfloat1622float2(p2[1]);
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(
            qkv_gate_seq + static_cast<std::int64_t>(st) * ld + c_base);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0          = __bfloat1622float2(p2[0]);
        const float2 f1          = __bfloat1622float2(p2[1]);
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    }
}

__device__ __forceinline__ void load_conv_bf16x2(
    const __nv_bfloat16* __restrict__ qkv_gate_seq, const __nv_bfloat16* __restrict__ conv_state_in,
    std::int32_t st, std::int32_t c_base, std::int32_t C, std::int32_t ld, float (&out)[2]) {
    if (st < 0) {
        if (conv_state_in == nullptr) {
            out[0] = out[1] = 0.0f;
            return;
        }
        const __nv_bfloat162 raw = *reinterpret_cast<const __nv_bfloat162*>(
            conv_state_in + static_cast<std::int64_t>(3 + st) * C + c_base);
        const float2 f = __bfloat1622float2(raw);
        out[0]         = f.x;
        out[1]         = f.y;
    } else {
        const __nv_bfloat162 raw = *reinterpret_cast<const __nv_bfloat162*>(
            qkv_gate_seq + static_cast<std::int64_t>(st) * ld + c_base);
        const float2 f = __bfloat1622float2(raw);
        out[0]         = f.x;
        out[1]         = f.y;
    }
}

struct GdpRingWorkspace {
    GdpChunkWorkspace ws{};
    std::uint32_t* slot_ready    = nullptr;  // [H][ring_slots]: 1-based chunk index ready
    std::uint32_t* slot_reads    = nullptr;  // [H][ring_slots]: per-v_blk read arrival counter
    std::uint32_t* slot_consumed = nullptr;  // [H][ring_slots]: released AFTER last-consumer L2 discard
    std::uint32_t* next_chunk    = nullptr;  // [H]: monotonic Prep work cursor
    std::int32_t ring_slots      = 16;       // power-of-two ring capacity per head
};

std::size_t gdp_ring_workspace_bytes(std::int32_t ring_slots, std::int32_t H) {
    const std::size_t hr = static_cast<std::size_t>(H) * static_cast<std::size_t>(ring_slots);
    return align256(gdp_chunk_workspace_bytes_nc(static_cast<std::size_t>(ring_slots), H)) +
           align256(hr * sizeof(std::uint32_t)) * 3u +
           align256(static_cast<std::size_t>(H) * sizeof(std::uint32_t));
}

GdpRingWorkspace make_gdp_ring_workspace(void* base, std::int32_t ring_slots, std::int32_t H) {
    auto* p = static_cast<std::uint8_t*>(base);
    GdpRingWorkspace rw{};
    rw.ring_slots = ring_slots;
    rw.ws         = make_gdp_chunk_workspace_nc(p, static_cast<std::size_t>(ring_slots), H);
    p += align256(gdp_chunk_workspace_bytes_nc(static_cast<std::size_t>(ring_slots), H));
    const std::size_t hr = static_cast<std::size_t>(H) * static_cast<std::size_t>(ring_slots);
    rw.slot_ready        = reinterpret_cast<std::uint32_t*>(p);
    p += align256(hr * sizeof(std::uint32_t));
    rw.slot_reads        = reinterpret_cast<std::uint32_t*>(p);
    p += align256(hr * sizeof(std::uint32_t));
    rw.slot_consumed     = reinterpret_cast<std::uint32_t*>(p);
    p += align256(hr * sizeof(std::uint32_t));
    rw.next_chunk        = reinterpret_cast<std::uint32_t*>(p);
    return rw;
}

__global__ __launch_bounds__(256) void gdp_ring_init_kernel(GdpRingWorkspace ring, std::int32_t H) {
    const int tid = static_cast<int>(threadIdx.x);
    const int hr  = H * ring.ring_slots;
    for (int i = tid; i < hr; i += 256) {
        ring.slot_ready[i]    = 0u;
        ring.slot_reads[i]    = 0u;
        ring.slot_consumed[i] = 0u;
    }
    if (tid < H) ring.next_chunk[tid] = 0u;
}

__device__ __forceinline__ uint2 load_conv_u2_raw(
    const __nv_bfloat16* __restrict__ qkv_gate_seq, const __nv_bfloat16* __restrict__ conv_state_in,
    std::int32_t st, std::int32_t c_base, std::int32_t C, std::int32_t ld) {
    if (st < 0) {
        if (conv_state_in == nullptr) return make_uint2(0u, 0u);
        return *reinterpret_cast<const uint2*>(
            conv_state_in + static_cast<std::int64_t>(3 + st) * C + c_base);
    }
    return gdp_ld_cached_u2(qkv_gate_seq + static_cast<std::int64_t>(st) * ld + c_base);
}

__device__ __forceinline__ std::uint32_t load_conv_u1_raw(
    const __nv_bfloat16* __restrict__ qkv_gate_seq, const __nv_bfloat16* __restrict__ conv_state_in,
    std::int32_t st, std::int32_t c_base, std::int32_t C, std::int32_t ld) {
    if (st < 0) {
        if (conv_state_in == nullptr) return 0u;
        return *reinterpret_cast<const std::uint32_t*>(
            conv_state_in + static_cast<std::int64_t>(3 + st) * C + c_base);
    }
    return gdp_ld_cached_u1(qkv_gate_seq + static_cast<std::int64_t>(st) * ld + c_base);
}

// Per-CTA SMEM halo carry across consecutive chunks in persistent ring Prep (4.1 KiB):
// eliminates 75% of halo loads across 4-chunk batches with zero persistent register pressure!
struct alignas(16) GdpPrepCarrySmem {
    uint2 qk[3][128];        // warps 0..2 (K0..K2) -> [0..95], warp 6 (Q) -> [96..127]
    std::uint32_t v[3][96];  // warps 3..5 (V0..V2) -> [0..95]
};

// Shared Stage-1 WY prep body (256t = 8 warps, used by single-sequence, ring, and packed prefill):
//   - Single-pass 8-warp parallel K(0..2) + V(3..5) + Q(6) + G/beta(7) with 4-deep qg prefetch.
//   - Optional SMEM halo carry across consecutive chunks (`carry != nullptr`) & folded
//     `conv_state_out` / `mid_conv_out` epilogue saves (zero extra kernel launches!).
template <bool FusedConv>
__device__ __forceinline__ void gdp_wy_prep_body(
    const __nv_bfloat16* __restrict__ conv_out_seq, const __nv_bfloat16* __restrict__ qkv_gate_seq,
    const float* __restrict__ conv_w, const __nv_bfloat16* __restrict__ conv_state_in,
    const float* __restrict__ g_seq, const float* __restrict__ beta_seq, std::int32_t seq_t0,
    int c_len, int h, std::int32_t H, std::size_t hc, const GdpChunkWorkspace& ws,
    GdpPrepCarrySmem* carry = nullptr, bool has_carry = false,
    __nv_bfloat16* __restrict__ save_conv_out = nullptr,
    __nv_bfloat16* __restrict__ save_mid_conv_out = nullptr) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int gid  = lane >> 2;  // 0..7
    const int tg   = lane & 3;   // 0..3

    const int L              = c_len * kNH;
    const std::int32_t q_dim = H * kDKey;
    const std::int32_t k_dim = H * kNH * kDKey;
    const std::int32_t C     = q_dim + k_dim + H * kNH * kDVal;
    const std::int32_t ld    = C + H * kDVal;

    // 36.1 KiB static SMEM -> 2 CTAs/SM (16 warps/SM) on GB10!
    __shared__ alignas(16) __nv_bfloat16 sK[kGdpChunkL][kDKey];
    __shared__ alignas(16) __nv_bfloat16 sT_bf[kGdpChunkL][kPad48];
    __shared__ alignas(16) float sA_diag[3][16][17];
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 V_T[kDVal][kPad48];
            alignas(16) __nv_bfloat16 Q[kGdpChunkT][kDKey];
        } vq;
        alignas(16) __nv_bfloat16 B_T[kDKey][kPad48];
    } u;
    __shared__ float sG[kGdpChunkT];
    __shared__ float sExpG[kGdpChunkT];
    __shared__ alignas(16) float sExpDiff[kGdpChunkT][kGdpChunkT + 1];
    __shared__ float sExpGend[kGdpChunkT];
    __shared__ float sB[kGdpChunkL];
    __shared__ float sBG[kGdpChunkL];
    __shared__ std::uint8_t sTokOfJ[kGdpChunkL];

    for (int i = tid; i < (kGdpChunkL * kPad48) / 8; i += 256) {
        reinterpret_cast<uint4*>(&sT_bf[0][0])[i] = make_uint4(0u, 0u, 0u, 0u);
    }

    // 1. Single-pass 8-warp parallel K(0..2), V(3..5), Q(6), G/beta(7).
    if constexpr (FusedConv) {
        const bool interior = (seq_t0 >= 3);
        if (warp < 3) {
            const int u_idx          = warp;
            const int col            = lane * 4;
            const std::int32_t c_off = q_dim + h * (kNH * kDKey) + u_idx * kDKey + col;
            const int carry_idx      = u_idx * 32 + lane;
            float4 w4[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                w4[s] = gdp_ld_const_f4(conv_w + static_cast<std::int64_t>(c_off + s) * 4);
            }
            auto ld_u2 = [&](std::int32_t st) -> uint2 {
                return gdp_ld_stream_u2(qkv_gate_seq + static_cast<std::int64_t>(st) * ld + c_off);
            };
            uint2 r0, r1, r2;
            if (carry != nullptr && has_carry) {
                r0 = carry->qk[0][carry_idx];
                r1 = carry->qk[1][carry_idx];
                r2 = carry->qk[2][carry_idx];
            } else if (interior) {
                r0 = gdp_ld_cached_u2(qkv_gate_seq + static_cast<std::int64_t>(seq_t0 - 3) * ld + c_off);
                r1 = gdp_ld_cached_u2(qkv_gate_seq + static_cast<std::int64_t>(seq_t0 - 2) * ld + c_off);
                r2 = gdp_ld_cached_u2(qkv_gate_seq + static_cast<std::int64_t>(seq_t0 - 1) * ld + c_off);
            } else {
                r0 = load_conv_u2_raw(qkv_gate_seq, conv_state_in, seq_t0 - 3, c_off, C, ld);
                r1 = load_conv_u2_raw(qkv_gate_seq, conv_state_in, seq_t0 - 2, c_off, C, ld);
                r2 = load_conv_u2_raw(qkv_gate_seq, conv_state_in, seq_t0 - 1, c_off, C, ld);
            }
            float h0[4], h1[4], h2[4];
            gdp_u2_to_f4(r0, h0);
            gdp_u2_to_f4(r1, h1);
            gdp_u2_to_f4(r2, h2);
            uint2 pf0 = (0 < c_len) ? ld_u2(seq_t0 + 0) : make_uint2(0u, 0u);
            uint2 pf1 = (1 < c_len) ? ld_u2(seq_t0 + 1) : make_uint2(0u, 0u);
            uint2 pf2 = (2 < c_len) ? ld_u2(seq_t0 + 2) : make_uint2(0u, 0u);
            uint2 pf3 = (3 < c_len) ? ld_u2(seq_t0 + 3) : make_uint2(0u, 0u);
            for (int tok = 0; tok < kGdpChunkT; ++tok) {
                const int i = tok * kNH + u_idx;
                if (tok < c_len) {
                    const uint2 raw_x = pf0;
                    pf0               = pf1;
                    pf1               = pf2;
                    pf2               = pf3;
                    if (tok + 4 < c_len) pf3 = ld_u2(seq_t0 + tok + 4);
                    r0 = r1;
                    r1 = r2;
                    r2 = raw_x;
                    float x[4], kv[4];
                    gdp_u2_to_f4(raw_x, x);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const float y = fmaf(
                            w4[s].x, h0[s],
                            fmaf(w4[s].y, h1[s], fmaf(w4[s].z, h2[s], w4[s].w * x[s])));
                        kv[s] = __bfloat162float(__float2bfloat16_rn(silu_f32(y)));
                        h0[s] = h1[s];
                        h1[s] = h2[s];
                        h2[s] = x[s];
                    }
                    const float sq =
                        warp_sum(kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3]);
                    const float inv = rsqrtf(sq + kL2Eps);
                    *reinterpret_cast<__nv_bfloat162*>(&sK[i][bf_swiz128(i, col)]) =
                        __floats2bfloat162_rn(kv[0] * inv, kv[1] * inv);
                    *reinterpret_cast<__nv_bfloat162*>(&sK[i][bf_swiz128(i, col + 2)]) =
                        __floats2bfloat162_rn(kv[2] * inv, kv[3] * inv);
                } else {
                    *reinterpret_cast<uint2*>(&sK[i][bf_swiz128(i, col)]) = make_uint2(0u, 0u);
                }
            }
            if (carry != nullptr) {
                carry->qk[0][carry_idx] = r0;
                carry->qk[1][carry_idx] = r1;
                carry->qk[2][carry_idx] = r2;
            }
            if (save_mid_conv_out != nullptr) {
                *reinterpret_cast<uint2*>(save_mid_conv_out + static_cast<std::int64_t>(0) * C + c_off) = r0;
                *reinterpret_cast<uint2*>(save_mid_conv_out + static_cast<std::int64_t>(1) * C + c_off) = r1;
                *reinterpret_cast<uint2*>(save_mid_conv_out + static_cast<std::int64_t>(2) * C + c_off) = r2;
            }
            if (save_conv_out != nullptr) {
                *reinterpret_cast<uint2*>(save_conv_out + static_cast<std::int64_t>(0) * C + c_off) = r0;
                *reinterpret_cast<uint2*>(save_conv_out + static_cast<std::int64_t>(1) * C + c_off) = r1;
                *reinterpret_cast<uint2*>(save_conv_out + static_cast<std::int64_t>(2) * C + c_off) = r2;
            }
        } else if (warp < 6) {
            const int u_idx          = warp - 3;
            const int d0             = lane * 2;
            const std::int32_t c_off = q_dim + k_dim + h * (kNH * kDVal) + u_idx * kDVal + d0;
            const int carry_idx      = u_idx * 32 + lane;
            const float4 vw0         = gdp_ld_const_f4(conv_w + static_cast<std::int64_t>(c_off + 0) * 4);
            const float4 vw1         = gdp_ld_const_f4(conv_w + static_cast<std::int64_t>(c_off + 1) * 4);
            auto ld_u1               = [&](std::int32_t st) -> std::uint32_t {
                return gdp_ld_stream_u1(qkv_gate_seq + static_cast<std::int64_t>(st) * ld + c_off);
            };
            std::uint32_t r0, r1, r2;
            if (carry != nullptr && has_carry) {
                r0 = carry->v[0][carry_idx];
                r1 = carry->v[1][carry_idx];
                r2 = carry->v[2][carry_idx];
            } else if (interior) {
                r0 = gdp_ld_cached_u1(qkv_gate_seq + static_cast<std::int64_t>(seq_t0 - 3) * ld + c_off);
                r1 = gdp_ld_cached_u1(qkv_gate_seq + static_cast<std::int64_t>(seq_t0 - 2) * ld + c_off);
                r2 = gdp_ld_cached_u1(qkv_gate_seq + static_cast<std::int64_t>(seq_t0 - 1) * ld + c_off);
            } else {
                r0 = load_conv_u1_raw(qkv_gate_seq, conv_state_in, seq_t0 - 3, c_off, C, ld);
                r1 = load_conv_u1_raw(qkv_gate_seq, conv_state_in, seq_t0 - 2, c_off, C, ld);
                r2 = load_conv_u1_raw(qkv_gate_seq, conv_state_in, seq_t0 - 1, c_off, C, ld);
            }
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2));
            float h0[2]     = {f0.x, f0.y};
            float h1[2]     = {f1.x, f1.y};
            float h2[2]     = {f2.x, f2.y};
            std::uint32_t pf0 = (0 < c_len) ? ld_u1(seq_t0 + 0) : 0u;
            std::uint32_t pf1 = (1 < c_len) ? ld_u1(seq_t0 + 1) : 0u;
            std::uint32_t pf2 = (2 < c_len) ? ld_u1(seq_t0 + 2) : 0u;
            std::uint32_t pf3 = (3 < c_len) ? ld_u1(seq_t0 + 3) : 0u;
            for (int tok = 0; tok < kGdpChunkT; ++tok) {
                const int j = tok * kNH + u_idx;
                if (tok < c_len) {
                    const std::uint32_t raw_b = pf0;
                    pf0                       = pf1;
                    pf1                       = pf2;
                    pf2                       = pf3;
                    if (tok + 4 < c_len) pf3 = ld_u1(seq_t0 + tok + 4);
                    r0 = r1;
                    r1 = r2;
                    r2 = raw_b;
                    const float2 xf =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_b));
                    const float y0 = fmaf(vw0.x, h0[0], fmaf(vw0.y, h1[0], fmaf(vw0.z, h2[0], vw0.w * xf.x)));
                    const float y1 = fmaf(vw1.x, h0[1], fmaf(vw1.y, h1[1], fmaf(vw1.z, h2[1], vw1.w * xf.y)));
                    const float v0 = __bfloat162float(__float2bfloat16_rn(silu_f32(y0)));
                    const float v1 = __bfloat162float(__float2bfloat16_rn(silu_f32(y1)));
                    h0[0] = h1[0]; h1[0] = h2[0]; h2[0] = xf.x;
                    h0[1] = h1[1]; h1[1] = h2[1]; h2[1] = xf.y;
                    const float bj = __ldg(
                        beta_seq + static_cast<std::int64_t>(seq_t0 + tok) * (H * kNH) + h * kNH + u_idx);
                    u.vq.V_T[d0 + 0][j] = __float2bfloat16_rn(bj * v0);
                    u.vq.V_T[d0 + 1][j] = __float2bfloat16_rn(bj * v1);
                } else {
                    u.vq.V_T[d0 + 0][j] = __float2bfloat16_rn(0.0f);
                    u.vq.V_T[d0 + 1][j] = __float2bfloat16_rn(0.0f);
                }
            }
            if (carry != nullptr) {
                carry->v[0][carry_idx] = r0;
                carry->v[1][carry_idx] = r1;
                carry->v[2][carry_idx] = r2;
            }
            if (save_mid_conv_out != nullptr) {
                *reinterpret_cast<std::uint32_t*>(save_mid_conv_out + static_cast<std::int64_t>(0) * C + c_off) = r0;
                *reinterpret_cast<std::uint32_t*>(save_mid_conv_out + static_cast<std::int64_t>(1) * C + c_off) = r1;
                *reinterpret_cast<std::uint32_t*>(save_mid_conv_out + static_cast<std::int64_t>(2) * C + c_off) = r2;
            }
            if (save_conv_out != nullptr) {
                *reinterpret_cast<std::uint32_t*>(save_conv_out + static_cast<std::int64_t>(0) * C + c_off) = r0;
                *reinterpret_cast<std::uint32_t*>(save_conv_out + static_cast<std::int64_t>(1) * C + c_off) = r1;
                *reinterpret_cast<std::uint32_t*>(save_conv_out + static_cast<std::int64_t>(2) * C + c_off) = r2;
            }
        } else if (warp == 6) {
            const int col            = lane * 4;
            const std::int32_t c_off = h * kDKey + col;
            const int carry_idx      = 96 + lane;
            float4 w4[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                w4[s] = gdp_ld_const_f4(conv_w + static_cast<std::int64_t>(c_off + s) * 4);
            }
            auto ld_u2 = [&](std::int32_t st) -> uint2 {
                return gdp_ld_stream_u2(qkv_gate_seq + static_cast<std::int64_t>(st) * ld + c_off);
            };
            uint2 r0, r1, r2;
            if (carry != nullptr && has_carry) {
                r0 = carry->qk[0][carry_idx];
                r1 = carry->qk[1][carry_idx];
                r2 = carry->qk[2][carry_idx];
            } else if (interior) {
                r0 = gdp_ld_cached_u2(qkv_gate_seq + static_cast<std::int64_t>(seq_t0 - 3) * ld + c_off);
                r1 = gdp_ld_cached_u2(qkv_gate_seq + static_cast<std::int64_t>(seq_t0 - 2) * ld + c_off);
                r2 = gdp_ld_cached_u2(qkv_gate_seq + static_cast<std::int64_t>(seq_t0 - 1) * ld + c_off);
            } else {
                r0 = load_conv_u2_raw(qkv_gate_seq, conv_state_in, seq_t0 - 3, c_off, C, ld);
                r1 = load_conv_u2_raw(qkv_gate_seq, conv_state_in, seq_t0 - 2, c_off, C, ld);
                r2 = load_conv_u2_raw(qkv_gate_seq, conv_state_in, seq_t0 - 1, c_off, C, ld);
            }
            float h0[4], h1[4], h2[4];
            gdp_u2_to_f4(r0, h0);
            gdp_u2_to_f4(r1, h1);
            gdp_u2_to_f4(r2, h2);
            uint2 pf0 = (0 < c_len) ? ld_u2(seq_t0 + 0) : make_uint2(0u, 0u);
            uint2 pf1 = (1 < c_len) ? ld_u2(seq_t0 + 1) : make_uint2(0u, 0u);
            uint2 pf2 = (2 < c_len) ? ld_u2(seq_t0 + 2) : make_uint2(0u, 0u);
            uint2 pf3 = (3 < c_len) ? ld_u2(seq_t0 + 3) : make_uint2(0u, 0u);
            for (int tok = 0; tok < kGdpChunkT; ++tok) {
                if (tok < c_len) {
                    const uint2 raw_x = pf0;
                    pf0               = pf1;
                    pf1               = pf2;
                    pf2               = pf3;
                    if (tok + 4 < c_len) pf3 = ld_u2(seq_t0 + tok + 4);
                    r0 = r1;
                    r1 = r2;
                    r2 = raw_x;
                    float x[4], qv[4];
                    gdp_u2_to_f4(raw_x, x);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const float y = fmaf(
                            w4[s].x, h0[s],
                            fmaf(w4[s].y, h1[s], fmaf(w4[s].z, h2[s], w4[s].w * x[s])));
                        qv[s] = __bfloat162float(__float2bfloat16_rn(silu_f32(y)));
                        h0[s] = h1[s];
                        h1[s] = h2[s];
                        h2[s] = x[s];
                    }
                    const float sq =
                        warp_sum(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3]);
                    const float inv = rsqrtf(sq + kL2Eps);
                    *reinterpret_cast<__nv_bfloat162*>(&u.vq.Q[tok][bf_swiz128(tok, col)]) =
                        __floats2bfloat162_rn(qv[0] * inv, qv[1] * inv);
                    *reinterpret_cast<__nv_bfloat162*>(&u.vq.Q[tok][bf_swiz128(tok, col + 2)]) =
                        __floats2bfloat162_rn(qv[2] * inv, qv[3] * inv);
                } else {
                    *reinterpret_cast<uint2*>(&u.vq.Q[tok][bf_swiz128(tok, col)]) = make_uint2(0u, 0u);
                }
            }
            if (carry != nullptr) {
                carry->qk[0][carry_idx] = r0;
                carry->qk[1][carry_idx] = r1;
                carry->qk[2][carry_idx] = r2;
            }
            if (save_mid_conv_out != nullptr) {
                *reinterpret_cast<uint2*>(save_mid_conv_out + static_cast<std::int64_t>(0) * C + c_off) = r0;
                *reinterpret_cast<uint2*>(save_mid_conv_out + static_cast<std::int64_t>(1) * C + c_off) = r1;
                *reinterpret_cast<uint2*>(save_mid_conv_out + static_cast<std::int64_t>(2) * C + c_off) = r2;
            }
            if (save_conv_out != nullptr) {
                *reinterpret_cast<uint2*>(save_conv_out + static_cast<std::int64_t>(0) * C + c_off) = r0;
                *reinterpret_cast<uint2*>(save_conv_out + static_cast<std::int64_t>(1) * C + c_off) = r1;
                *reinterpret_cast<uint2*>(save_conv_out + static_cast<std::int64_t>(2) * C + c_off) = r2;
            }
        } else {
            float gv = (lane < c_len) ? g_seq[static_cast<std::int64_t>(seq_t0 + lane) * H + h] : 0.0f;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float n = __shfl_up_sync(0xffffffffu, gv, off);
                if (lane >= off && lane < 16) gv += n;
            }
            const float g_end = __shfl_sync(0xffffffffu, gv, c_len - 1);
            if (lane < kGdpChunkT) {
                sG[lane]       = gv;
                sExpG[lane]    = __expf(gv);
                sExpGend[lane] = __expf(g_end - gv);
            }
            if (lane == c_len - 1) ws.G_end[hc] = __expf(gv);
            __syncwarp();
            {
                const int c_l   = lane & 15;
                const int r_p   = lane >> 4;
                const float g_c = sG[c_l];
#pragma unroll
                for (int r0 = 0; r0 < kGdpChunkT; r0 += 2) {
                    const int r      = r0 + r_p;
                    sExpDiff[r][c_l] = (r >= c_l) ? __expf(sG[r] - g_c) : 0.0f;
                }
            }
            for (int i = lane; i < kGdpChunkL; i += 32) {
                const int tok = i / kNH;
                sTokOfJ[i]    = static_cast<std::uint8_t>(tok);
                const float b = (i < L)
                                    ? beta_seq[static_cast<std::int64_t>(seq_t0 + tok) * (H * kNH) +
                                               h * kNH + (i - tok * kNH)]
                                    : 0.0f;
                sB[i]         = b;
                sBG[i]        = b * sExpG[tok];
            }
        }
    } else {
        if (warp < 3) {
            const int u_idx = warp;
            const int col   = lane * 4;
            for (int tok = 0; tok < kGdpChunkT; ++tok) {
                const int i = tok * kNH + u_idx;
                if (tok < c_len) {
                    const __nv_bfloat16* kp = conv_out_seq +
                                              static_cast<std::int64_t>(seq_t0 + tok) * C + q_dim +
                                              h * (kNH * kDKey) + u_idx * kDKey;
                    const uint2 raw          = gdp_ld_stream_u2(kp + col);
                    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0          = __bfloat1622float2(p2[0]);
                    const float2 f1          = __bfloat1622float2(p2[1]);
                    const float sq  = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
                    const float inv = rsqrtf(sq + kL2Eps);
                    *reinterpret_cast<__nv_bfloat162*>(&sK[i][bf_swiz128(i, col)]) =
                        __floats2bfloat162_rn(f0.x * inv, f0.y * inv);
                    *reinterpret_cast<__nv_bfloat162*>(&sK[i][bf_swiz128(i, col + 2)]) =
                        __floats2bfloat162_rn(f1.x * inv, f1.y * inv);
                } else {
                    *reinterpret_cast<uint2*>(&sK[i][bf_swiz128(i, col)]) = make_uint2(0u, 0u);
                }
            }
        } else if (warp < 6) {
            const int u_idx = warp - 3;
            const int d0    = lane * 2;
            for (int tok = 0; tok < kGdpChunkT; ++tok) {
                const int j = tok * kNH + u_idx;
                if (tok < c_len) {
                    const __nv_bfloat16* vp = conv_out_seq +
                                              static_cast<std::int64_t>(seq_t0 + tok) * C + q_dim +
                                              k_dim + h * (kNH * kDVal) + u_idx * kDVal;
                    const std::uint32_t raw_b = gdp_ld_stream_u1(vp + d0);
                    const float2 vf =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_b));
                    const float bj =
                        beta_seq[static_cast<std::int64_t>(seq_t0 + tok) * (H * kNH) + h * kNH + u_idx];
                    u.vq.V_T[d0 + 0][j] = __float2bfloat16_rn(bj * vf.x);
                    u.vq.V_T[d0 + 1][j] = __float2bfloat16_rn(bj * vf.y);
                } else {
                    u.vq.V_T[d0 + 0][j] = __float2bfloat16_rn(0.0f);
                    u.vq.V_T[d0 + 1][j] = __float2bfloat16_rn(0.0f);
                }
            }
        } else if (warp == 6) {
            const int col = lane * 4;
            for (int tok = 0; tok < kGdpChunkT; ++tok) {
                if (tok < c_len) {
                    const __nv_bfloat16* qp =
                        conv_out_seq + static_cast<std::int64_t>(seq_t0 + tok) * C + h * kDKey;
                    const uint2 raw          = gdp_ld_stream_u2(qp + col);
                    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0          = __bfloat1622float2(p2[0]);
                    const float2 f1          = __bfloat1622float2(p2[1]);
                    const float sq  = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
                    const float inv = rsqrtf(sq + kL2Eps);
                    *reinterpret_cast<__nv_bfloat162*>(&u.vq.Q[tok][bf_swiz128(tok, col)]) =
                        __floats2bfloat162_rn(f0.x * inv, f0.y * inv);
                    *reinterpret_cast<__nv_bfloat162*>(&u.vq.Q[tok][bf_swiz128(tok, col + 2)]) =
                        __floats2bfloat162_rn(f1.x * inv, f1.y * inv);
                } else {
                    *reinterpret_cast<uint2*>(&u.vq.Q[tok][bf_swiz128(tok, col)]) = make_uint2(0u, 0u);
                }
            }
        } else {
            float gv = (lane < c_len) ? g_seq[static_cast<std::int64_t>(seq_t0 + lane) * H + h] : 0.0f;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float n = __shfl_up_sync(0xffffffffu, gv, off);
                if (lane >= off && lane < 16) gv += n;
            }
            const float g_end = __shfl_sync(0xffffffffu, gv, c_len - 1);
            if (lane < kGdpChunkT) {
                sG[lane]       = gv;
                sExpG[lane]    = __expf(gv);
                sExpGend[lane] = __expf(g_end - gv);
            }
            if (lane == c_len - 1) ws.G_end[hc] = __expf(gv);
            __syncwarp();
            {
                const int c_l   = lane & 15;
                const int r_p   = lane >> 4;
                const float g_c = sG[c_l];
#pragma unroll
                for (int r0 = 0; r0 < kGdpChunkT; r0 += 2) {
                    const int r      = r0 + r_p;
                    sExpDiff[r][c_l] = (r >= c_l) ? __expf(sG[r] - g_c) : 0.0f;
                }
            }
            for (int i = lane; i < kGdpChunkL; i += 32) {
                const int tok = i / kNH;
                sTokOfJ[i]    = static_cast<std::uint8_t>(tok);
                const float b = (i < L)
                                    ? beta_seq[static_cast<std::int64_t>(seq_t0 + tok) * (H * kNH) +
                                               h * kNH + (i - tok * kNH)]
                                    : 0.0f;
                sB[i]         = b;
                sBG[i]        = b * sExpG[tok];
            }
        }
    }
    __syncthreads();

    // 2. Write pre-scaled ws.Q[16][128] = Q * exp(G_tok) coalesced across all 256 threads!
    {
        __nv_bfloat16* q_dst     = ws.Q + hc * (kGdpChunkT * kDKey);
        const int qt             = tid >> 4;
        const int qcol           = (tid & 15) * 8;
        const float eg           = (qt < c_len) ? sExpG[qt] : 0.0f;
        const uint4 qraw         = *reinterpret_cast<const uint4*>(&u.vq.Q[qt][bf_swiz128(qt, qcol)]);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qraw);
        __nv_bfloat162 qo[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(qp[i]);
            qo[i]          = __floats2bfloat162_rn(f.x * eg, f.y * eg);
        }
        *reinterpret_cast<uint4*>(q_dst + qt * kDKey + qcol) = *reinterpret_cast<const uint4*>(qo);
    }

    // 3. Combined A (12 tiles) + M = causal_decay(Q @ K^T) (6 tiles) across 8 warps!
    static constexpr int kATiles[12][2] = {
        {0, 0}, {0, 1}, {1, 0}, {1, 1}, {1, 2}, {1, 3},
        {2, 0}, {2, 1}, {2, 2}, {2, 3}, {2, 4}, {2, 5},
    };
    __nv_bfloat16* m_dst = ws.M + hc * (kGdpChunkT * kGdpChunkL);
    for (int ti = warp; ti < 18; ti += 8) {
        if (ti < 12) {
            const int r_base = kATiles[ti][0] * 16;
            const int c_base = kATiles[ti][1] * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            warp_gemm_nt_bf16_swiz128(sK, r_base, sK, c_base, d0, d1, d2, d3, lane);
            const int r0   = r_base + gid;
            const int r1   = r0 + 8;
            const int c0   = c_base + tg * 2;
            const int c1   = c0 + 1;
            const int tr0  = sTokOfJ[r0];
            const int tr1  = sTokOfJ[r1];
            const int tc0  = sTokOfJ[c0];
            const int tc1  = sTokOfJ[c1];
            const float b0 = sB[r0];
            const float b1 = sB[r1];
            const float v0 = (c0 < r0 && r0 < L) ? (b0 * sExpDiff[tr0][tc0] * d0) : 0.0f;
            const float v1 = (c1 < r0 && r0 < L) ? (b0 * sExpDiff[tr0][tc1] * d1) : 0.0f;
            const float v2 = (c0 < r1 && r1 < L) ? (b1 * sExpDiff[tr1][tc0] * d2) : 0.0f;
            const float v3 = (c1 < r1 && r1 < L) ? (b1 * sExpDiff[tr1][tc1] * d3) : 0.0f;
            if ((c_base >> 4) == kATiles[ti][0]) {
                const int blk                 = kATiles[ti][0];
                const int lc0                 = c0 - r_base;
                sA_diag[blk][gid][lc0]        = v0;
                sA_diag[blk][gid][lc0 + 1]    = v1;
                sA_diag[blk][gid + 8][lc0]    = v2;
                sA_diag[blk][gid + 8][lc0 + 1] = v3;
            }
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0][c0]) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r1][c0]) = __floats2bfloat162_rn(v2, v3);
        } else {
            const int c_base = (ti - 12) * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            warp_gemm_nt_bf16_swiz128(u.vq.Q, 0, sK, c_base, d0, d1, d2, d3, lane);
            const int ta   = gid;
            const int tb   = gid + 8;
            const int j0   = c_base + tg * 2;
            const int j1   = j0 + 1;
            const int tj0  = sTokOfJ[j0];
            const int tj1  = sTokOfJ[j1];
            const float m0 = (j0 <= ta * kNH + 2 && ta < c_len) ? (sExpDiff[ta][tj0] * d0) : 0.0f;
            const float m1 = (j1 <= ta * kNH + 2 && ta < c_len) ? (sExpDiff[ta][tj1] * d1) : 0.0f;
            const float m2 = (j0 <= tb * kNH + 2 && tb < c_len) ? (sExpDiff[tb][tj0] * d2) : 0.0f;
            const float m3 = (j1 <= tb * kNH + 2 && tb < c_len) ? (sExpDiff[tb][tj1] * d3) : 0.0f;
            gdp_st_mma16x8_u4(m_dst + ta * kGdpChunkL + c_base, m_dst + tb * kGdpChunkL + c_base,
                              m0, m1, m2, m3, tg);
        }
    }
    __syncthreads();

    // 4A. Exact FP32 6-warp unrolled 8x8 Block-Schur diagonal 16x16 inversions (0 stack, 0 spills!).
    if (warp < 6) {
        const int blk = warp >> 1;
        const int sub = (warp & 1) * 8;
        if (lane < 8) {
            const float c0 = (lane == 0) ? 1.0f : 0.0f;
            const float c1 = (lane == 1) ? 1.0f : ((lane < 1) ? -sA_diag[blk][sub + 1][sub + 0] : 0.0f);
            const float c2 = (lane == 2)
                                 ? 1.0f
                                 : ((lane < 2) ? -(sA_diag[blk][sub + 2][sub + 0] * c0 +
                                                   sA_diag[blk][sub + 2][sub + 1] * c1)
                                               : 0.0f);
            const float c3 = (lane == 3)
                                 ? 1.0f
                                 : ((lane < 3) ? -(sA_diag[blk][sub + 3][sub + 0] * c0 +
                                                   sA_diag[blk][sub + 3][sub + 1] * c1 +
                                                   sA_diag[blk][sub + 3][sub + 2] * c2)
                                               : 0.0f);
            const float c4 = (lane == 4)
                                 ? 1.0f
                                 : ((lane < 4) ? -(sA_diag[blk][sub + 4][sub + 0] * c0 +
                                                   sA_diag[blk][sub + 4][sub + 1] * c1 +
                                                   sA_diag[blk][sub + 4][sub + 2] * c2 +
                                                   sA_diag[blk][sub + 4][sub + 3] * c3)
                                               : 0.0f);
            const float c5 = (lane == 5)
                                 ? 1.0f
                                 : ((lane < 5) ? -(sA_diag[blk][sub + 5][sub + 0] * c0 +
                                                   sA_diag[blk][sub + 5][sub + 1] * c1 +
                                                   sA_diag[blk][sub + 5][sub + 2] * c2 +
                                                   sA_diag[blk][sub + 5][sub + 3] * c3 +
                                                   sA_diag[blk][sub + 5][sub + 4] * c4)
                                               : 0.0f);
            const float c6 = (lane == 6)
                                 ? 1.0f
                                 : ((lane < 6) ? -(sA_diag[blk][sub + 6][sub + 0] * c0 +
                                                   sA_diag[blk][sub + 6][sub + 1] * c1 +
                                                   sA_diag[blk][sub + 6][sub + 2] * c2 +
                                                   sA_diag[blk][sub + 6][sub + 3] * c3 +
                                                   sA_diag[blk][sub + 6][sub + 4] * c4 +
                                                   sA_diag[blk][sub + 6][sub + 5] * c5)
                                               : 0.0f);
            const float c7 = (lane == 7)
                                 ? 1.0f
                                 : ((lane < 7) ? -(sA_diag[blk][sub + 7][sub + 0] * c0 +
                                                   sA_diag[blk][sub + 7][sub + 1] * c1 +
                                                   sA_diag[blk][sub + 7][sub + 2] * c2 +
                                                   sA_diag[blk][sub + 7][sub + 3] * c3 +
                                                   sA_diag[blk][sub + 7][sub + 4] * c4 +
                                                   sA_diag[blk][sub + 7][sub + 5] * c5 +
                                                   sA_diag[blk][sub + 7][sub + 6] * c6)
                                               : 0.0f);
            __syncwarp(0xffu);
            const int b0             = blk * 16 + sub;
            sT_bf[b0 + 0][b0 + lane] = __float2bfloat16_rn(c0);
            sT_bf[b0 + 1][b0 + lane] = __float2bfloat16_rn(c1);
            sT_bf[b0 + 2][b0 + lane] = __float2bfloat16_rn(c2);
            sT_bf[b0 + 3][b0 + lane] = __float2bfloat16_rn(c3);
            sT_bf[b0 + 4][b0 + lane] = __float2bfloat16_rn(c4);
            sT_bf[b0 + 5][b0 + lane] = __float2bfloat16_rn(c5);
            sT_bf[b0 + 6][b0 + lane] = __float2bfloat16_rn(c6);
            sT_bf[b0 + 7][b0 + lane] = __float2bfloat16_rn(c7);
            sA_diag[blk][sub + 0][sub + lane] = c0;
            sA_diag[blk][sub + 1][sub + lane] = c1;
            sA_diag[blk][sub + 2][sub + lane] = c2;
            sA_diag[blk][sub + 3][sub + lane] = c3;
            sA_diag[blk][sub + 4][sub + lane] = c4;
            sA_diag[blk][sub + 5][sub + lane] = c5;
            sA_diag[blk][sub + 6][sub + lane] = c6;
            sA_diag[blk][sub + 7][sub + lane] = c7;
        }
    }
    __syncthreads();
    if (warp < 6) {
        const int blk = warp >> 1;
        const int r   = ((warp & 1) << 2) + (lane >> 3);
        const int c   = lane & 7;
        float tmp     = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) tmp = fmaf(sA_diag[blk][8 + r][k], sA_diag[blk][k][c], tmp);
        sA_diag[blk][r][8 + c] = tmp;
    }
    __syncthreads();
    if (warp < 6) {
        const int blk = warp >> 1;
        const int r   = ((warp & 1) << 2) + (lane >> 3);
        const int c   = lane & 7;
        float acc     = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc = fmaf(sA_diag[blk][8 + r][8 + k], sA_diag[blk][k][8 + c], acc);
        sT_bf[blk * 16 + 8 + r][blk * 16 + c] = __float2bfloat16_rn(-acc);
    }
    __syncthreads();

    // 4B. 3-pass off-diagonal 16x16 block inversion via BF16 m16n8k16 (6 warps = 1 pass each!).
    {
        static constexpr int kP1[6][4] = {
            {16, 16, 16, 0},  {16, 16, 16, 8},
            {32, 32, 32, 16}, {32, 32, 32, 24},
            {32, 32, 32, 0},  {32, 32, 32, 8},
        };
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (warp < 6) {
            warp_gemm_nn_bf16_16x8(&sT_bf[kP1[warp][0]][kP1[warp][1]],
                                   &sT_bf[kP1[warp][2]][kP1[warp][3]], d0, d1, d2, d3, lane);
        }
        __syncthreads();
        if (warp < 6) {
            const int r0 = kP1[warp][2] + gid;
            const int c0 = kP1[warp][3] + tg * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0][c0])     = __floats2bfloat162_rn(-d0, -d1);
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0 + 8][c0]) = __floats2bfloat162_rn(-d2, -d3);
        }
        __syncthreads();
    }
    if (warp < 2) {
        const int c_off = warp * 8;
        const int r0    = 32 + gid;
        const int c0    = c_off + tg * 2;
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sT_bf[r0][c0]));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sT_bf[r0 + 8][c0]));
        float d0 = p0.x, d1 = p0.y, d2 = p1.x, d3 = p1.y;
        warp_gemm_nn_bf16_16x8(&sT_bf[32][16], &sT_bf[16][c_off], d0, d1, d2, d3, lane);
        *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0][c0])     = __floats2bfloat162_rn(d0, d1);
        *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0 + 8][c0]) = __floats2bfloat162_rn(d2, d3);
    }
    __syncthreads();
    {
        static constexpr int kP3[6][4] = {
            {16, 0,  0,  0},  {16, 0,  0,  8},
            {32, 16, 16, 16}, {32, 16, 16, 24},
            {32, 0,  0,  0},  {32, 0,  0,  8},
        };
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (warp < 6) {
            warp_gemm_nn_bf16_16x8(&sT_bf[kP3[warp][0]][kP3[warp][1]],
                                   &sT_bf[kP3[warp][2]][kP3[warp][3]], d0, d1, d2, d3, lane);
        }
        __syncthreads();
        if (warp < 6) {
            const int r0 = kP3[warp][0] + gid;
            const int c0 = kP3[warp][1] + (kP3[warp][3] & 8) + tg * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0][c0])     = __floats2bfloat162_rn(d0, d1);
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0 + 8][c0]) = __floats2bfloat162_rn(d2, d3);
        }
        __syncthreads();
    }

    // 5. U = sT_bf @ u.vq.V_T^T -> ws.U[48][64] (coalesced 128-bit STG.E.128!).
    __nv_bfloat16* u_dst = ws.U + hc * (kGdpChunkL * kDVal);
#pragma unroll
    for (int ti = warp; ti < 24; ti += 8) {
        const int r_base = (ti >> 3) * 16;
        const int c_base = (ti & 7) * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        warp_gemm_nt_bf16_pad48(&sT_bf[r_base][0], &u.vq.V_T[c_base][0], kGdpChunkL, d0, d1, d2, d3, lane);
        const int r0 = r_base + gid;
        gdp_st_mma16x8_u4(u_dst + r0 * kDVal + c_base, u_dst + (r0 + 8) * kDVal + c_base, d0, d1,
                          d2, d3, tg);
    }
    __syncthreads();

    // 6. Build u.B_T[128][48] = (sBG * K)^T AND write ws.K_T[128][48] via 8x8 warp-group BF16
    //    transpose: 3 conflict-free LDS.128 (8x fewer SMEM loads!), zero integer divides!
    __nv_bfloat16* k_t_dst = ws.K_T + hc * (kDKey * kGdpChunkL);
    const int r8           = tid & 7;
#pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        const int tile  = iter * 32 + (tid >> 3);  // 0..95 = 6 j-blocks x 16 d-blocks
        const int j0    = (tile >> 4) * 8;
        const int d0    = (tile & 15) * 8;
        const int j     = j0 + r8;
        const uint4 raw = *reinterpret_cast<const uint4*>(&sK[j][bf_swiz128(j, d0)]);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float bg           = sBG[j];
        const float ke           = (j < L) ? sExpGend[sTokOfJ[j]] : 0.0f;
        std::uint32_t bp[4], kpq[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float2 f          = __bfloat1622float2(kp[s]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(bg * f.x, bg * f.y);
            const __nv_bfloat162 k2 = __floats2bfloat162_rn(ke * f.x, ke * f.y);
            bp[s]                   = *reinterpret_cast<const std::uint32_t*>(&b2);
            kpq[s]                  = *reinterpret_cast<const std::uint32_t*>(&k2);
        }
        const uint4 b_tr = gdp_transpose_8x8_bf16(bp[0], bp[1], bp[2], bp[3], r8);
        const uint4 k_tr = gdp_transpose_8x8_bf16(kpq[0], kpq[1], kpq[2], kpq[3], r8);
        const int d      = d0 + r8;
        *reinterpret_cast<uint4*>(&u.B_T[d][j0])                 = b_tr;
        *reinterpret_cast<uint4*>(k_t_dst + d * kGdpChunkL + j0) = k_tr;
    }
    __syncthreads();

    // 7. W = sT_bf @ u.B_T^T -> stage in dead sK[48][128], then full-warp coalesced STG.E.128!
#pragma unroll
    for (int ti = warp; ti < 48; ti += 8) {
        const int r_base = (ti >> 4) * 16;
        const int c_base = (ti & 15) * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        warp_gemm_nt_bf16_pad48(&sT_bf[r_base][0], &u.B_T[c_base][0], kGdpChunkL, d0, d1, d2, d3, lane);
        const int r0 = r_base + gid;
        const int c0 = c_base + tg * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sK[r0][c0])     = __floats2bfloat162_rn(d0, d1);
        *reinterpret_cast<__nv_bfloat162*>(&sK[r0 + 8][c0]) = __floats2bfloat162_rn(d2, d3);
    }
    __syncthreads();
    __nv_bfloat16* w_dst = ws.W + hc * (kGdpChunkL * kDKey);
#pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        const int idx = iter * 256 + tid;
        reinterpret_cast<uint4*>(w_dst)[idx] = reinterpret_cast<const uint4*>(&sK[0][0])[idx];
    }
}

// Stage 1 (single-sequence): Parallel WY prep across ALL (chunk, head) pairs (256t = 8 warps).
template <bool FusedConv>
__global__ __launch_bounds__(256, 2) void gdp_chunk_wy_prep_kernel(
    const __nv_bfloat16* __restrict__ conv_out_seq, const __nv_bfloat16* __restrict__ qkv_gate_seq,
    const float* __restrict__ conv_w, const __nv_bfloat16* __restrict__ conv_state_in,
    const float* __restrict__ g_seq, const float* __restrict__ beta_seq,
    std::int32_t panel_t_off, std::int32_t cur_t, std::int32_t H, std::int32_t num_chunks,
    GdpChunkWorkspace ws) {
    const int c_idx = static_cast<int>(blockIdx.x);
    const int h     = static_cast<int>(blockIdx.y);
    if (c_idx >= num_chunks || h >= H) return;
    const std::int32_t seq_t0 = panel_t_off + c_idx * kGdpChunkT;
    const int c_len           = min(kGdpChunkT, cur_t - c_idx * kGdpChunkT);
    const std::size_t hc      = static_cast<std::size_t>(h) * num_chunks + c_idx;
    gdp_wy_prep_body<FusedConv>(conv_out_seq, qkv_gate_seq, conv_w, conv_state_in, g_seq, beta_seq,
                                seq_t0, c_len, h, H, hc, ws);
}

// Stage 1 (persistent L2 ring): 1 launch across ALL chunks with 4-chunk halo reuse & folded
// conv_state_out / mid_ckpt_conv_out epilogue saves (eliminates 32-panel host event syncs & 32
// standalone conv_save_state launches!).
template <bool FusedConv, int PrepBatch = 4>
__global__ __launch_bounds__(256, 2) void gdp_chunk_wy_prep_ring_kernel(
    const __nv_bfloat16* __restrict__ conv_out_seq, const __nv_bfloat16* __restrict__ qkv_gate_seq,
    const float* __restrict__ conv_w, const __nv_bfloat16* __restrict__ conv_state_in,
    __nv_bfloat16* __restrict__ conv_state_out, const float* __restrict__ g_seq,
    const float* __restrict__ beta_seq, std::int32_t T, std::int32_t H, std::int32_t num_chunks,
    GdpRingWorkspace ring, int mid_ckpt_chunk = -1,
    __nv_bfloat16* __restrict__ mid_ckpt_conv_out = nullptr) {
    const int h   = static_cast<int>(blockIdx.y);
    if (h >= H) return;
    const int tid       = static_cast<int>(threadIdx.x);
    const int ring_mask = ring.ring_slots - 1;
    const std::size_t h_base = static_cast<std::size_t>(h) * static_cast<std::size_t>(ring.ring_slots);

    __shared__ GdpPrepCarrySmem s_carry;
    __shared__ int s_c_base;

    while (true) {
        if (tid == 0) {
            s_c_base = static_cast<int>(atomicAdd(&ring.next_chunk[h], static_cast<std::uint32_t>(PrepBatch)));
        }
        __syncthreads();
        const int c_base = s_c_base;
        if (c_base >= num_chunks) break;

        const int batch_end = min(num_chunks, c_base + PrepBatch);
        for (int c_idx = c_base; c_idx < batch_end; ++c_idx) {
            const int slot = c_idx & ring_mask;
            const std::size_t hc = h_base + static_cast<std::size_t>(slot);
            const std::uint32_t need_consumed =
                static_cast<std::uint32_t>((c_idx / ring.ring_slots) * kGdpScanVBlks);
            const bool need_wait_c0 =
                FusedConv && (conv_state_out != nullptr) && (c_idx == num_chunks - 1) &&
                (num_chunks > 1) && (conv_state_in == conv_state_out);

            if (need_consumed > 0u || need_wait_c0) {
                if (tid == 0) {
                    if (need_consumed > 0u) {
                        while (gdp_ld_acquire_gpu_u32(&ring.slot_consumed[hc]) < need_consumed) {
                            __nanosleep(32);
                        }
                    }
                    if (need_wait_c0) {
                        while (gdp_ld_acquire_gpu_u32(&ring.slot_ready[h_base]) < 1u) {
                            __nanosleep(32);
                        }
                    }
                }
                __syncthreads();
            }

            const std::int32_t seq_t0 = c_idx * kGdpChunkT;
            const int c_len           = min(kGdpChunkT, T - seq_t0);
            __nv_bfloat16* save_conv  = (FusedConv && c_idx == num_chunks - 1) ? conv_state_out : nullptr;
            __nv_bfloat16* save_mid =
                (FusedConv && mid_ckpt_conv_out != nullptr && c_idx == mid_ckpt_chunk)
                    ? mid_ckpt_conv_out
                    : nullptr;

            gdp_wy_prep_body<FusedConv>(conv_out_seq, qkv_gate_seq, conv_w, conv_state_in, g_seq,
                                        beta_seq, seq_t0, c_len, h, H, hc, ring.ws,
                                        FusedConv ? &s_carry : nullptr, (c_idx > c_base),
                                        save_conv, save_mid);
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                gdp_st_release_gpu_u32(&ring.slot_ready[hc], static_cast<std::uint32_t>(c_idx + 1));
            }
        }
    }
}

// Stage 1 (packed multi-sequence): Single launch across ALL active sequences' chunks!
template <bool FusedConv>
__global__ __launch_bounds__(256, 2) void gdp_chunk_wy_prep_packed_kernel(
    const __nv_bfloat16* __restrict__ conv_out, const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ conv_w, const __nv_bfloat16* __restrict__ conv_pool,
    std::int32_t layer, const float* __restrict__ g, const float* __restrict__ beta,
    GdpPackedSeqTable table, GdpPackedPanelDesc panel, std::int32_t H, GdpChunkWorkspace ws) {
    const int gc = static_cast<int>(blockIdx.x);
    const int h  = static_cast<int>(blockIdx.y);
    if (gc >= panel.total_chunks || h >= H) return;

    int ai = 0;
    while (ai + 1 < panel.num_active && gc >= panel.chunk_base[ai + 1]) ++ai;
    const int lc             = gc - panel.chunk_base[ai];
    const GdpPackedSeqDesc d = table.seqs[panel.seq_idx[ai]];
    const std::int32_t C     = H * (kDKey + kNH * kDKey + kNH * kDVal);
    const std::int32_t ld    = C + H * kDVal;

    const __nv_bfloat16* conv_out_seq =
        FusedConv ? nullptr : (conv_out + static_cast<std::int64_t>(d.offset) * C);
    const __nv_bfloat16* qkv_gate_seq =
        FusedConv ? (qkv_gate + static_cast<std::int64_t>(d.offset) * ld) : nullptr;
    const __nv_bfloat16* conv_state_in = nullptr;
    if constexpr (FusedConv) {
        if (!d.cold_start) {
            const std::size_t layer_stride = static_cast<std::size_t>(kHist) * C;
            const std::size_t slot_stride  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_stride;
            conv_state_in                  = conv_pool + static_cast<std::size_t>(d.active_slot) * slot_stride +
                                             static_cast<std::size_t>(layer) * layer_stride;
        }
    }
    const float* g_seq        = g + static_cast<std::int64_t>(d.offset) * H;
    const float* beta_seq     = beta + static_cast<std::int64_t>(d.offset) * (H * kNH);
    const std::int32_t seq_t0 = panel.seq_t_off[ai] + lc * kGdpChunkT;
    const int c_len           = min(kGdpChunkT, panel.cur_t[ai] - lc * kGdpChunkT);
    const std::size_t hc      = static_cast<std::size_t>(h) * panel.total_chunks + gc;
    gdp_wy_prep_body<FusedConv>(conv_out_seq, qkv_gate_seq, conv_w, conv_state_in, g_seq, beta_seq,
                                seq_t0, c_len, h, H, hc, ws);
}

struct alignas(16) GdpScanSmem {
    __nv_bfloat16 sS[32][kDKey];             // 8,192 B
    __nv_bfloat16 sW[kGdpChunkL][kDKey];     // 12,288 B
    __nv_bfloat16 sK_T[kDKey][kPad48];       // 14,336 B
    __nv_bfloat16 sQ[kGdpChunkT][kDKey];     // 4,096 B
    __nv_bfloat16 sD_T[32][kPad48];          // 3,584 B
    __nv_bfloat16 sM[2][kGdpChunkT][kPad48]; // 3,584 B
    __nv_bfloat16 sU[kGdpChunkL][32];        // 3,072 B
};
static_assert(sizeof(GdpScanSmem) == 49152, "GdpScanSmem must fit exact 48 KiB");

// Shared Stage-2 coalesced v_blk=2 state scan body (32 V-rows/CTA, 24 CTAs at TP=2, 256t = 8 warps):
//   - Halves W, K_T, Q, M L2+SMEM copies across CTAs (60.4 vs 120.8 KiB/chunk) and frees 24 SMs on
//     GB10 for concurrent Prep CTAs!
//   - Exact 2-tile/warp balance (warps 0..5: 12 D tiles sharing sW ldmatrix; warps 6..7: 4 Q@S^T +
//     4 M@D_T tiles sharing sQ/sM ldmatrix; all 8 warps: 2x2 S_reg update sharing sD_T & sK_T!).
//   - Exact 48.0 KiB SMEM (<= 48 KiB -> co-resides with Prep 41.2 KiB = 89.2 KiB <= 99 KiB!).
//   - RingMode=true consumes a 16-chunk L2 ring directly with zero intermediate rec_state reloads!
template <bool RingMode = false>
__device__ __forceinline__ void gdp_state_scan_body(
    const GdpChunkWorkspace& ws, std::size_t hc0, const float* state_in, float* state_out,
    __nv_bfloat16* __restrict__ core_out, std::int32_t cur_t, std::int32_t H,
    std::int32_t num_chunks, int h, int v_blk, int ckpt_after_chunk = -1,
    __nv_bfloat16* __restrict__ ckpt_rec_bf16 = nullptr,
    const std::uint32_t* slot_ready = nullptr, std::uint32_t* slot_reads = nullptr,
    std::uint32_t* slot_consumed = nullptr, int ring_mask = 0) {
    const int v_base = v_blk * 32;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int gid  = lane >> 2;  // 0..7
    const int tg   = lane & 3;   // 0..3

    __shared__ GdpScanSmem sm;

    const std::size_t state_base =
        static_cast<std::size_t>(h) * kDVal * kDKey + static_cast<std::size_t>(v_base) * kDKey;
    float S_reg[2][2][4];
    if (state_in != nullptr) {
#pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int k0 = warp * 16 + nt * 8 + tg * 2;
                const float2 f0 = *reinterpret_cast<const float2*>(
                    state_in + state_base + (vh * 16 + gid) * kDKey + k0);
                const float2 f1 = *reinterpret_cast<const float2*>(
                    state_in + state_base + (vh * 16 + gid + 8) * kDKey + k0);
                S_reg[vh][nt][0] = f0.x;
                S_reg[vh][nt][1] = f0.y;
                S_reg[vh][nt][2] = f1.x;
                S_reg[vh][nt][3] = f1.y;
            }
        }
    } else {
#pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) S_reg[vh][nt][c] = 0.0f;
            }
        }
    }

    // Hoist loop-invariant divide-by-6 coordinates for sM and sK_T outside the chunk loop.
    const bool owns_u = (tid < kGdpChunkL * 4);  // 192 threads x 16B = 3072 B
    const bool owns_m = (tid < kGdpChunkT * 6);  // 96 threads x 16B = 1536 B
    const int m_r     = owns_m ? (tid / 6) : 0;
    const int m_c     = owns_m ? ((tid - m_r * 6) * 8) : 0;
    int kt_r[3], kt_c[3];
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int idx = p * 256 + tid;
        kt_r[p]       = idx / 6;
        kt_c[p]       = (idx - kt_r[p] * 6) * 8;
    }

    auto hc_of = [&](int c_idx) -> std::size_t {
        if constexpr (RingMode) {
            return hc0 + static_cast<std::size_t>(c_idx & ring_mask);
        } else {
            return hc0 + static_cast<std::size_t>(c_idx);
        }
    };

    auto issue_wuqm = [&](std::size_t hc_idx, int m_buf) {
        const __nv_bfloat16* w_src = ws.W + hc_idx * (kGdpChunkL * kDKey);
        const __nv_bfloat16* u_src = ws.U + hc_idx * (kGdpChunkL * kDVal) + v_base;
        const __nv_bfloat16* q_src = ws.Q + hc_idx * (kGdpChunkT * kDKey);
        const __nv_bfloat16* m_src = ws.M + hc_idx * (kGdpChunkT * kGdpChunkL);
#pragma unroll
        for (int i = tid; i < kGdpChunkL * 16; i += 256) {
            const int r = i >> 4;
            const int c = (i & 15) * 8;
            gdp_cp_async16(&sm.sW[r][bf_swiz128(r, c)], w_src + r * kDKey + c);
        }
        if (owns_u) {
            const int r = tid >> 2;
            const int c = (tid & 3) * 8;
            gdp_cp_async16(&sm.sU[r][c], u_src + r * kDVal + c);
        }
        if (owns_m) {
            gdp_cp_async16(&sm.sM[m_buf][m_r][m_c], m_src + m_r * kGdpChunkL + m_c);
        }
        {
            const int r = tid >> 4;
            const int c = (tid & 15) * 8;
            gdp_cp_async16(&sm.sQ[r][bf_swiz128(r, c)], q_src + r * kDKey + c);
        }
        gdp_cp_async_commit();
    };

    const std::int64_t out_dim = static_cast<std::int64_t>(H) * kDVal;

    if constexpr (RingMode) {
        if (tid == 0) {
            while (gdp_ld_acquire_gpu_u32(&slot_ready[hc_of(0)]) < 1u) {
                __nanosleep(32);
            }
        }
        __syncthreads();
    }
    issue_wuqm(hc_of(0), 0);

    for (int c_idx = 0; c_idx < num_chunks; ++c_idx) {
        const std::size_t hc       = hc_of(c_idx);
        const bool has_next        = (c_idx + 1 < num_chunks);
        const int m_cur            = c_idx & 1;
        const std::int32_t t0      = c_idx * kGdpChunkT;
        const int c_len            = min(kGdpChunkT, cur_t - t0);
        const __nv_bfloat16* k_src = ws.K_T + hc * (kDKey * kGdpChunkL);
        const float decay_end      = RingMode ? gdp_ld_cg_f32(&ws.G_end[hc]) : ws.G_end[hc];

#pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
            const int r0 = vh * 16 + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int k0 = warp * 16 + nt * 8 + tg * 2;
                *reinterpret_cast<__nv_bfloat162*>(&sm.sS[r0][bf_swiz128(r0, k0)]) =
                    __floats2bfloat162_rn(S_reg[vh][nt][0], S_reg[vh][nt][1]);
                *reinterpret_cast<__nv_bfloat162*>(&sm.sS[r1][bf_swiz128(r1, k0)]) =
                    __floats2bfloat162_rn(S_reg[vh][nt][2], S_reg[vh][nt][3]);
            }
        }
        gdp_cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (int p = 0; p < 3; ++p) {
            gdp_cp_async16(&sm.sK_T[kt_r[p]][kt_c[p]], k_src + kt_r[p] * kGdpChunkL + kt_c[p]);
        }
        gdp_cp_async_commit();

        // Exact 2-tile/warp balance across all 8 warps with shared A-operand ldmatrix!
        // Warps 0..5: 12 D tiles (2 col-tiles/warp sharing sW). Warps 6..7: 4 Q@S^T tiles sharing sQ.
        float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (warp < 6) {
            const int r_base  = (warp >> 1) * 16;
            const int c_base0 = (warp & 1) * 16;
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int rA  = r_base + (lane & 15);
            const int kA  = (lane >> 4) * 8;
            const int rB0 = c_base0 + (lane & 7);
            const int rB1 = c_base0 + 8 + (lane & 7);
            const int kB  = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int ks = 0; ks < kDKey; ks += 16) {
                std::uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.sW[rA][bf_swiz128(rA, ks + kA)]);
                gdp_ldmatrix_x2(b0, b1, &sm.sS[rB0][bf_swiz128(rB0, ks + kB)]);
                gdp_ldmatrix_x2(b2, b3, &sm.sS[rB1][bf_swiz128(rB1, ks + kB)]);
                mma_bf16_m16n8k16(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0, b1);
                mma_bf16_m16n8k16(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b2, b3);
            }
            const int j0    = r_base + gid;
            const int j1    = j0 + 8;
            const int v0    = c_base0 + tg * 2;
            const int v1    = v0 + 8;
            const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.sU[j0][v0]));
            const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.sU[j1][v0]));
            const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.sU[j0][v1]));
            const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.sU[j1][v1]));
            sm.sD_T[v0 + 0][j0] = __float2bfloat16_rn(u0.x - d0[0]);
            sm.sD_T[v0 + 1][j0] = __float2bfloat16_rn(u0.y - d0[1]);
            sm.sD_T[v0 + 0][j1] = __float2bfloat16_rn(u1.x - d0[2]);
            sm.sD_T[v0 + 1][j1] = __float2bfloat16_rn(u1.y - d0[3]);
            sm.sD_T[v1 + 0][j0] = __float2bfloat16_rn(u2.x - d1[0]);
            sm.sD_T[v1 + 1][j0] = __float2bfloat16_rn(u2.y - d1[1]);
            sm.sD_T[v1 + 0][j1] = __float2bfloat16_rn(u3.x - d1[2]);
            sm.sD_T[v1 + 1][j1] = __float2bfloat16_rn(u3.y - d1[3]);
        } else {
            const int c_base0 = (warp - 6) * 16;
            const int rA      = lane & 15;
            const int kA      = (lane >> 4) * 8;
            const int rB0     = c_base0 + (lane & 7);
            const int rB1     = c_base0 + 8 + (lane & 7);
            const int kB      = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int ks = 0; ks < kDKey; ks += 16) {
                std::uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.sQ[rA][bf_swiz128(rA, ks + kA)]);
                gdp_ldmatrix_x2(b0, b1, &sm.sS[rB0][bf_swiz128(rB0, ks + kB)]);
                gdp_ldmatrix_x2(b2, b3, &sm.sS[rB1][bf_swiz128(rB1, ks + kB)]);
                mma_bf16_m16n8k16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b0, b1);
                mma_bf16_m16n8k16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b2, b3);
            }
        }
        // Complete sK_T AND (in RingMode) verify next chunk is ready before ONE single barrier!
        gdp_cp_async_wait<0>();
        if constexpr (RingMode) {
            if (has_next && tid == 0) {
                const std::size_t hc_next = hc_of(c_idx + 1);
                const std::uint32_t want  = static_cast<std::uint32_t>(c_idx + 2);
                while (gdp_ld_acquire_gpu_u32(&slot_ready[hc_next]) < want) {
                    __nanosleep(32);
                }
            }
        }
        __syncthreads();

        if constexpr (RingMode) {
            std::uint32_t release_val = 0u;
            if (tid == 0) {
                const std::uint32_t prev = gdp_atom_add_acq_rel_gpu_u32(&slot_reads[hc], 1u);
                release_val              = ((prev & 1u) == 1u) ? (prev + 1u) : 0u;
            }
            if (__syncthreads_or(release_val != 0u)) {
                // Last consumer of ring slot hc: discard all 284 dead 128B L2 lines (35.5 KiB)
                // BEFORE releasing slot_consumed[hc] so GB10 never writes dead ring lines to DRAM!
                const auto* w_p =
                    reinterpret_cast<const std::uint8_t*>(ws.W + hc * (kGdpChunkL * kDKey));
                const auto* u_p =
                    reinterpret_cast<const std::uint8_t*>(ws.U + hc * (kGdpChunkL * kDVal));
                const auto* kt_p =
                    reinterpret_cast<const std::uint8_t*>(ws.K_T + hc * (kDKey * kGdpChunkL));
                const auto* q_p =
                    reinterpret_cast<const std::uint8_t*>(ws.Q + hc * (kGdpChunkT * kDKey));
                const auto* m_p =
                    reinterpret_cast<const std::uint8_t*>(ws.M + hc * (kGdpChunkT * kGdpChunkL));
                if (tid < 96) {
                    gdp_discard_l2_128(w_p + tid * 128);
                    gdp_discard_l2_128(kt_p + tid * 128);
                } else if (tid < 144) {
                    gdp_discard_l2_128(u_p + (tid - 96) * 128);
                } else if (tid < 176) {
                    gdp_discard_l2_128(q_p + (tid - 144) * 128);
                } else if (tid < 188) {
                    gdp_discard_l2_128(m_p + (tid - 176) * 128);
                }
                __syncthreads();
                if (tid == 0) {
                    __threadfence();
                    gdp_st_release_gpu_u32(&slot_consumed[hc], release_val);
                }
            }
        }

        // sW, sU, sQ, and sM[m_cur^1] are all consumed -> prefetch next chunk's W+U+Q+M now!
        if (has_next) issue_wuqm(hc_of(c_idx + 1), m_cur ^ 1);

        if (warp >= 6) {
            const int c_base0 = (warp - 6) * 16;
            const int rA      = lane & 15;
            const int kA      = (lane >> 4) * 8;
            const int rB      = lane & 7;
            const int kB      = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int ks = 0; ks < kGdpChunkL; ks += 16) {
                std::uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.sM[m_cur][rA][ks + kA]);
                gdp_ldmatrix_x2(b0, b1, &sm.sD_T[c_base0 + rB][ks + kB]);
                gdp_ldmatrix_x2(b2, b3, &sm.sD_T[c_base0 + 8 + rB][ks + kB]);
                mma_bf16_m16n8k16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b0, b1);
                mma_bf16_m16n8k16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b2, b3);
            }
            const int ta               = gid;
            const int tb               = gid + 8;
            const std::int64_t col_off = static_cast<std::int64_t>(h) * kDVal + v_base + c_base0;
            __nv_bfloat16* p0          = core_out + static_cast<std::int64_t>(t0 + ta) * out_dim + col_off;
            __nv_bfloat16* p8          = core_out + static_cast<std::int64_t>(t0 + tb) * out_dim + col_off;
            gdp_st_mma16x8_u4_pred(p0, p8, ta < c_len, tb < c_len, o0[0] * kQScale, o0[1] * kQScale,
                                   o0[2] * kQScale, o0[3] * kQScale, tg);
            gdp_st_mma16x8_u4_pred(p0 + 8, p8 + 8, ta < c_len, tb < c_len, o1[0] * kQScale,
                                   o1[1] * kQScale, o1[2] * kQScale, o1[3] * kQScale, tg);
        }

        // 2x2 shared-operand S_reg update (halves ldmatrix on BOTH sD_T and sK_T!).
#pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                S_reg[vh][nt][0] *= decay_end;
                S_reg[vh][nt][1] *= decay_end;
                S_reg[vh][nt][2] *= decay_end;
                S_reg[vh][nt][3] *= decay_end;
            }
        }
        {
            const int rA  = lane & 15;
            const int kA  = (lane >> 4) * 8;
            const int rB  = lane & 7;
            const int kB  = ((lane >> 3) & 1) * 8;
            const int kW0 = warp * 16 + rB;
            const int kW1 = kW0 + 8;
#pragma unroll
            for (int ks = 0; ks < kGdpChunkL; ks += 16) {
                std::uint32_t a0_0, a0_1, a0_2, a0_3;
                std::uint32_t a1_0, a1_1, a1_2, a1_3;
                std::uint32_t b0_0, b0_1, b1_0, b1_1;
                gdp_ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &sm.sD_T[rA][ks + kA]);
                gdp_ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, &sm.sD_T[16 + rA][ks + kA]);
                gdp_ldmatrix_x2(b0_0, b0_1, &sm.sK_T[kW0][ks + kB]);
                gdp_ldmatrix_x2(b1_0, b1_1, &sm.sK_T[kW1][ks + kB]);
                mma_bf16_m16n8k16(S_reg[0][0][0], S_reg[0][0][1], S_reg[0][0][2], S_reg[0][0][3],
                                  a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
                mma_bf16_m16n8k16(S_reg[0][1][0], S_reg[0][1][1], S_reg[0][1][2], S_reg[0][1][3],
                                  a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
                mma_bf16_m16n8k16(S_reg[1][0][0], S_reg[1][0][1], S_reg[1][0][2], S_reg[1][0][3],
                                  a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
                mma_bf16_m16n8k16(S_reg[1][1][0], S_reg[1][1][1], S_reg[1][1][2], S_reg[1][1][3],
                                  a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
            }
        }

        // Optional mid-pass bit-identical BF16 checkpoint snapshot directly from S_reg!
        if (ckpt_rec_bf16 != nullptr && c_idx == ckpt_after_chunk) {
#pragma unroll
            for (int vh = 0; vh < 2; ++vh) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int k0 = warp * 16 + nt * 8 + tg * 2;
                    *reinterpret_cast<__nv_bfloat162*>(
                        ckpt_rec_bf16 + state_base + (vh * 16 + gid) * kDKey + k0) =
                        __floats2bfloat162_rn(S_reg[vh][nt][0], S_reg[vh][nt][1]);
                    *reinterpret_cast<__nv_bfloat162*>(
                        ckpt_rec_bf16 + state_base + (vh * 16 + gid + 8) * kDKey + k0) =
                        __floats2bfloat162_rn(S_reg[vh][nt][2], S_reg[vh][nt][3]);
                }
            }
        }
    }

    if (state_out != nullptr) {
#pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int k0 = warp * 16 + nt * 8 + tg * 2;
                *reinterpret_cast<float2*>(state_out + state_base + (vh * 16 + gid) * kDKey + k0) =
                    make_float2(S_reg[vh][nt][0], S_reg[vh][nt][1]);
                *reinterpret_cast<float2*>(
                    state_out + state_base + (vh * 16 + gid + 8) * kDKey + k0) =
                    make_float2(S_reg[vh][nt][2], S_reg[vh][nt][3]);
            }
        }
    }
}

// Stage 2 (single-sequence panelized): 24 CTAs at TP=2 = 12 heads x 2 v-blocks (256t = 8 warps).
__global__ __launch_bounds__(256, 2) void gdp_chunk_state_scan_kernel(
    const GdpChunkWorkspace ws, const float* state_in, float* state_out,
    __nv_bfloat16* __restrict__ core_out, std::int32_t T, std::int32_t H,
    std::int32_t num_chunks, int ckpt_after_chunk = -1,
    __nv_bfloat16* __restrict__ ckpt_rec_bf16 = nullptr) {
    const int hv          = static_cast<int>(blockIdx.x);
    const int h           = hv >> 1;
    const int v_blk       = hv & 1;
    const std::size_t hc0 = static_cast<std::size_t>(h) * num_chunks;
    gdp_state_scan_body<false>(ws, hc0, state_in, state_out, core_out, T, H, num_chunks, h, v_blk,
                               ckpt_after_chunk, ckpt_rec_bf16);
}

// Stage 2 (persistent 16-chunk L2 ring): 1 launch across ALL chunks (zero rec_state DRAM reloads!).
__global__ __launch_bounds__(256, 2) void gdp_chunk_state_scan_ring_kernel(
    GdpRingWorkspace ring, const float* state_in, float* state_out,
    __nv_bfloat16* __restrict__ core_out, std::int32_t T, std::int32_t H,
    std::int32_t num_chunks, int ckpt_after_chunk = -1,
    __nv_bfloat16* __restrict__ ckpt_rec_bf16 = nullptr) {
    const int hv          = static_cast<int>(blockIdx.x);
    const int h           = hv >> 1;
    const int v_blk       = hv & 1;
    const std::size_t hc0 = static_cast<std::size_t>(h) * static_cast<std::size_t>(ring.ring_slots);
    gdp_state_scan_body<true>(ring.ws, hc0, state_in, state_out, core_out, T, H, num_chunks, h,
                              v_blk, ckpt_after_chunk, ckpt_rec_bf16, ring.slot_ready,
                              ring.slot_reads, ring.slot_consumed, ring.ring_slots - 1);
}

// Stage 2 (packed multi-sequence): runs ALL active sequences in parallel across blockIdx.y!
__global__ __launch_bounds__(256, 2) void gdp_chunk_state_scan_packed_kernel(
    const GdpChunkWorkspace ws, float* __restrict__ rec_pool, std::int32_t layer,
    GdpPackedSeqTable table, GdpPackedPanelDesc panel, __nv_bfloat16* __restrict__ core_out,
    std::int32_t H, __nv_bfloat16* __restrict__ ckpt_rec_pool = nullptr) {
    const int hv    = static_cast<int>(blockIdx.x);
    const int h     = hv >> 1;
    const int v_blk = hv & 1;
    const int ai    = static_cast<int>(blockIdx.y);
    if (ai >= panel.num_active) return;

    const GdpPackedSeqDesc d      = table.seqs[panel.seq_idx[ai]];
    const int c_base              = panel.chunk_base[ai];
    const int nc_i                = panel.chunk_base[ai + 1] - c_base;
    const std::int32_t seq_t_off  = panel.seq_t_off[ai];
    const std::int32_t cur_t      = panel.cur_t[ai];
    const std::size_t layer_elems = static_cast<std::size_t>(H) * kDVal * kDKey;
    const std::size_t slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_elems;
    float* st                     = rec_pool + static_cast<std::size_t>(d.active_slot) * slot_elems +
                                    static_cast<std::size_t>(layer) * layer_elems;
    const float* p_in             = (seq_t_off == 0 && d.cold_start) ? nullptr : st;
    const std::int64_t tok_off    = static_cast<std::int64_t>(d.offset + seq_t_off);
    const std::int64_t out_dim    = static_cast<std::int64_t>(H) * kDVal;

    int ckpt_after_chunk        = -1;
    __nv_bfloat16* ckpt_rec_ptr = nullptr;
    if (ckpt_rec_pool != nullptr && d.ckpt_save_offset > seq_t_off &&
        d.ckpt_save_offset <= seq_t_off + cur_t && d.ckpt_save_slot >= 0) {
        ckpt_after_chunk = (d.ckpt_save_offset - seq_t_off) / kGdpChunkT - 1;
        ckpt_rec_ptr     = ckpt_rec_pool + static_cast<std::size_t>(d.ckpt_save_slot) * slot_elems +
                           static_cast<std::size_t>(layer) * layer_elems;
    }

    const std::size_t hc0 = static_cast<std::size_t>(h) * panel.total_chunks + c_base;
    gdp_state_scan_body<false>(ws, hc0, p_in, st, core_out + tok_off * out_dim, cur_t, H, nc_i, h,
                               v_blk, ckpt_after_chunk, ckpt_rec_ptr);
}

template <bool FusedConv>
void launch_gdp_prefill_packed_wy(const __nv_bfloat16* conv_out, const __nv_bfloat16* qkv_gate,
                                  const float* conv_w, const float* g, const float* beta,
                                  const GdpStatePool& pool, std::int32_t layer,
                                  const GdpPackedSeqTable& table, __nv_bfloat16* core_out,
                                  cudaStream_t stream, void* workspace,
                                  std::size_t workspace_bytes,
                                  const GdpCheckpointPool* ckpt_pool = nullptr) {
    const std::int32_t H          = gdp_dims::heads(pool.tp);
    __nv_bfloat16* ckpt_rec_pool  = (ckpt_pool != nullptr) ? ckpt_pool->recurrent_bf16 : nullptr;
    __nv_bfloat16* ckpt_conv_pool = (ckpt_pool != nullptr) ? ckpt_pool->conv_bf16 : nullptr;

    // Compute max chunks per panel fitting both workspace_bytes and GB10's L2 budget (~14 MiB).
    const std::size_t one_chunk = gdp_chunk_workspace_bytes_nc(1u, H);
    std::int32_t max_nc =
        static_cast<std::int32_t>(workspace_bytes / std::max<std::size_t>(one_chunk, 1u));
    while (max_nc > 1 &&
           gdp_chunk_workspace_bytes_nc(static_cast<std::size_t>(max_nc), H) > workspace_bytes) {
        --max_nc;
    }
#ifdef CHONKENGINE_GB10
    constexpr std::size_t kGb10L2Budget = 14u * 1024u * 1024u;
    std::int32_t l2_nc =
        static_cast<std::int32_t>(kGb10L2Budget / std::max<std::size_t>(one_chunk, 1u));
    if (l2_nc < 1) l2_nc = 1;
    if (max_nc > l2_nc) max_nc = l2_nc;
#endif
    if (max_nc < 1) max_nc = 1;

    std::int32_t prog[kGdpMaxPackedSeqs]{};
    while (true) {
        int remaining_seqs = 0;
        for (int i = 0; i < table.num_seqs; ++i) {
            if (prog[i] < table.seqs[i].length) ++remaining_seqs;
        }
        if (remaining_seqs == 0) break;

        GdpPackedPanelDesc panel{};
        panel.chunk_base[0]    = 0;
        const int fair_per_seq = std::max(1, max_nc / remaining_seqs);
        int chunks_assigned[kGdpMaxPackedSeqs]{};
        int used_chunks = 0;

        for (int i = 0; i < table.num_seqs && used_chunks < max_nc; ++i) {
            const std::int32_t rem = table.seqs[i].length - prog[i];
            if (rem <= 0) continue;
            const int rem_c = div_up(rem, kGdpChunkT);
            const int take  = std::min({rem_c, fair_per_seq, max_nc - used_chunks});
            if (take <= 0) continue;
            const int ai        = panel.num_active++;
            panel.seq_idx[ai]   = i;
            panel.seq_t_off[ai] = prog[i];
            chunks_assigned[ai] = take;
            used_chunks += take;
        }
        for (int ai = 0; ai < panel.num_active && used_chunks < max_nc; ++ai) {
            const int i            = panel.seq_idx[ai];
            const std::int32_t rem = table.seqs[i].length - prog[i];
            const int rem_c        = div_up(rem, kGdpChunkT);
            const int extra        = std::min(rem_c - chunks_assigned[ai], max_nc - used_chunks);
            if (extra > 0) {
                chunks_assigned[ai] += extra;
                used_chunks += extra;
            }
        }
        for (int ai = 0; ai < panel.num_active; ++ai) {
            const int i              = panel.seq_idx[ai];
            const std::int32_t rem   = table.seqs[i].length - prog[i];
            const std::int32_t cur   = std::min<std::int32_t>(rem, chunks_assigned[ai] * kGdpChunkT);
            panel.cur_t[ai]          = cur;
            panel.chunk_base[ai + 1] = panel.chunk_base[ai] + chunks_assigned[ai];
            prog[i] += cur;
        }
        panel.total_chunks = panel.chunk_base[panel.num_active];

        auto ws = make_gdp_chunk_workspace_nc(workspace, static_cast<std::size_t>(panel.total_chunks), H);
        gdp_chunk_wy_prep_packed_kernel<FusedConv>
            <<<dim3(static_cast<unsigned int>(panel.total_chunks), static_cast<unsigned int>(H)),
               256, 0, stream>>>(conv_out, qkv_gate, conv_w, pool.conv, layer, g, beta, table, panel,
                                 H, ws);
        const dim3 sgrid(static_cast<unsigned int>(H * kGdpScanVBlks),
                         static_cast<unsigned int>(panel.num_active));
        gdp_chunk_state_scan_packed_kernel<<<sgrid, 256, 0, stream>>>(
            ws, pool.recurrent, layer, table, panel, core_out, H, ckpt_rec_pool);
    }
    if constexpr (FusedConv) {
        const std::int32_t C  = gdp_dims::conv_channels(pool.tp);
        const std::int32_t ld = gdp_dims::qkv_gate_ld(pool.tp);
        const dim3 sgrid(static_cast<unsigned int>(div_up(C, 256)),
                         static_cast<unsigned int>(table.num_seqs));
        gdp_conv_save_state_packed_kernel<<<sgrid, 256, 0, stream>>>(
            qkv_gate, pool.conv, layer, table, C, ld, ckpt_conv_pool);
    }
}

// -----------------------------------------------------------------------------
// 4B-2. Fused BF16 decay_beta Projection + Gating for Prefill (T > 32, K % 64 == 0).
//       TP=2 (H=12, N=48): 128t (4 warps), 3-stage cp.async (L2::256B on x, ca on w_db),
//                          30 KiB SMEM -> 3 CTAs/SM (144 slots >= 128 CTAs at T=4096!).
//       TP=1 (H=24, N=96): 256t (8 warps), 2-stage cp.async, 32 KiB SMEM -> 3 CTAs/SM.
// -----------------------------------------------------------------------------
template <int HHeads, int WarpsN>
__global__ __launch_bounds__(2 * WarpsN * 32) void gdp_decay_beta_gating_prefill_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w_db,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ g_out, float* __restrict__ beta_out, std::int32_t T, std::int32_t K) {
    constexpr int kTileM   = 32;
    constexpr int kOutCols = 4 * HHeads;  // 48 (TP=2) or 96 (TP=1)
    constexpr int kTileK   = 64;
    constexpr int kStages  = (HHeads == 12) ? 3 : 2;
    constexpr int kThreads = 2 * WarpsN * 32;
    static_assert(kOutCols == WarpsN * 24);

    const std::int32_t t0 = static_cast<std::int32_t>(blockIdx.x) * kTileM;
    if (t0 >= T) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp / WarpsN;  // 0..1
    const int warp_n = warp % WarpsN;  // 0..WarpsN-1
    const int gid    = lane >> 2;      // 0..7
    const int tg     = lane & 3;       // 0..3

    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 sA[kStages][kTileM][kTileK];
            alignas(16) __nv_bfloat16 sB[kStages][kOutCols][kTileK];
        } mm;
        alignas(16) float s_db[kTileM][kOutCols];
    } smem;

    const int num_k = K >> 6;
    auto issue_stage = [&](int k_idx, int st) {
        const std::int32_t k0 = k_idx * kTileK;
        for (int i = tid; i < kTileM * 8; i += kThreads) {
            const int r          = i >> 3;
            const int c8         = (i & 7) * 8;
            const std::int32_t t = t0 + r;
            const bool ok        = (t < T);
            const void* gp       = ok ? (x + static_cast<std::int64_t>(t) * K + k0 + c8) : x;
            gdp_cp_async16_l256_zfill(&smem.mm.sA[st][r][bf_swiz64(r, c8)], gp, ok);
        }
        for (int i = tid; i < kOutCols * 8; i += kThreads) {
            const int r  = i >> 3;
            const int c8 = (i & 7) * 8;
            gdp_cp_async16_ca(&smem.mm.sB[st][r][bf_swiz64(r, c8)],
                              w_db + static_cast<std::int64_t>(r) * K + k0 + c8);
        }
        gdp_cp_async_commit();
    };

    float acc[3][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    const int preload = min(kStages - 1, num_k);
    for (int s = 0; s < preload; ++s) issue_stage(s, s);
    if (preload == 2) {
        gdp_cp_async_wait<1>();
    } else {
        gdp_cp_async_wait<0>();
    }
    __syncthreads();

    int stage = 0;
    for (int k_idx = 0; k_idx < num_k; ++k_idx) {
        const int pf_idx = k_idx + preload;
        if (pf_idx < num_k) {
            const int pf_st = (stage + preload) % kStages;
            issue_stage(pf_idx, pf_st);
        }

        const int rA = warp_m * 16 + (lane & 15);
        const int kA = (lane >> 4) * 8;
        const int kB = ((lane >> 3) & 1) * 8;
#pragma unroll
        for (int ks = 0; ks < kTileK; ks += 16) {
            std::uint32_t a0, a1, a2, a3;
            gdp_ldmatrix_x4(a0, a1, a2, a3, &smem.mm.sA[stage][rA][bf_swiz64(rA, ks + kA)]);
#pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const int rB = warp_n * 24 + nt * 8 + (lane & 7);
                std::uint32_t b0, b1;
                gdp_ldmatrix_x2(b0, b1, &smem.mm.sB[stage][rB][bf_swiz64(rB, ks + kB)]);
                mma_bf16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3,
                                  b0, b1);
            }
        }
        if (k_idx + 1 < num_k) {
            const int in_flight_after = min(preload, num_k - 1 - k_idx) - 1;
            if (in_flight_after >= 1) {
                gdp_cp_async_wait<1>();
            } else {
                gdp_cp_async_wait<0>();
            }
            __syncthreads();
            stage = (stage + 1) % kStages;
        }
    }
    __syncthreads();

    const int rm0 = warp_m * 16 + gid;
    const int rm1 = rm0 + 8;
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
        const int cn = warp_n * 24 + nt * 8 + tg * 2;
        smem.s_db[rm0][cn + 0] = acc[nt][0];
        smem.s_db[rm0][cn + 1] = acc[nt][1];
        smem.s_db[rm1][cn + 0] = acc[nt][2];
        smem.s_db[rm1][cn + 1] = acc[nt][3];
    }
    __syncthreads();

    const int cur_m = min(kTileM, T - t0);
    for (int idx = tid; idx < cur_m * HHeads; idx += kThreads) {
        const int r          = idx / HHeads;
        const int h          = idx - r * HHeads;
        const std::int64_t t = static_cast<std::int64_t>(t0 + r);
        const float d        = smem.s_db[r][h];
        const float sp       = softplus_f32(d + dt_bias[h]);
        g_out[t * HHeads + h] = -expf(A_log[h]) * sp;
        float* b_dst          = beta_out + t * (kNH * HHeads) + h * kNH;
        const float* b_src    = &smem.s_db[r][HHeads + h * kNH];
#pragma unroll
        for (int u = 0; u < kNH; ++u) {
            b_dst[u] = sigmoid_f32(b_src[u]);
        }
    }
}

void gdp_configure_prefill_carveouts() {
    static std::atomic<std::uint64_t> configured_mask{0u};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const std::uint64_t bit = (dev >= 0 && dev < 64) ? (std::uint64_t{1} << dev) : 0u;
    if (bit != 0u && (configured_mask.load(std::memory_order_acquire) & bit) != 0u) return;
    auto set_max = [](const void* fn) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
    };
    set_max(reinterpret_cast<const void*>(&gdp_chunk_wy_prep_kernel<true>));
    set_max(reinterpret_cast<const void*>(&gdp_chunk_wy_prep_kernel<false>));
    set_max(reinterpret_cast<const void*>(&gdp_chunk_wy_prep_ring_kernel<true, 4>));
    set_max(reinterpret_cast<const void*>(&gdp_chunk_wy_prep_ring_kernel<false, 4>));
    set_max(reinterpret_cast<const void*>(&gdp_chunk_wy_prep_packed_kernel<true>));
    set_max(reinterpret_cast<const void*>(&gdp_chunk_wy_prep_packed_kernel<false>));
    set_max(reinterpret_cast<const void*>(&gdp_chunk_state_scan_kernel));
    set_max(reinterpret_cast<const void*>(&gdp_chunk_state_scan_ring_kernel));
    set_max(reinterpret_cast<const void*>(&gdp_chunk_state_scan_packed_kernel));
    set_max(reinterpret_cast<const void*>(&gdp_decay_beta_gating_prefill_kernel<12, 2>));
    set_max(reinterpret_cast<const void*>(&gdp_decay_beta_gating_prefill_kernel<24, 4>));
    if (bit != 0u) configured_mask.fetch_or(bit, std::memory_order_release);
}

template <bool RecordMode, bool Batched, bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(32) void gdp_recurrent_step_kernel(
    const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ rec_pool, std::int32_t layer,
    const GdpStepControl* __restrict__ ctrl, const std::int32_t* __restrict__ active_slots,
    GdpRecords records, std::int32_t B, std::int32_t T_per_seq,
    __nv_bfloat16* __restrict__ core_out, std::int32_t H) {
    const int hv     = static_cast<int>(blockIdx.x);
    const int h      = hv >> 3;
    const int v_blk  = hv & 7;
    const int b      = Batched ? static_cast<int>(blockIdx.y) : 0;
    if (b >= B) return;
    const int lane   = static_cast<int>(threadIdx.x);
    const int v_row  = v_blk * 8 + (lane >> 2);
    const int k_lane = lane & 3;

    const std::size_t layer_elems = static_cast<std::size_t>(H) * kDVal * kDKey;
    const std::size_t slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_elems;
    const std::size_t head_off    = static_cast<std::size_t>(h) * kDVal * kDKey +
                                    static_cast<std::size_t>(v_row) * kDKey + k_lane * 32;

    pdl_wait();
    pdl_trigger();
    const std::int32_t slot = Batched ? pdl_coherent(active_slots)[b] : pdl_coherent(ctrl)->source_slot;
    if (slot < 0) return;
    float* st = pdl_coherent(rec_pool) + static_cast<std::size_t>(slot) * slot_elems +
                static_cast<std::size_t>(layer) * layer_elems;

    float S_reg[32];
    const float4* sp = reinterpret_cast<const float4*>(st + head_off);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 f   = gdp_ld_stream_f4(sp + i);
        S_reg[i * 4 + 0] = f.x;
        S_reg[i * 4 + 1] = f.y;
        S_reg[i * 4 + 2] = f.z;
        S_reg[i * 4 + 3] = f.w;
    }

    const std::int32_t q_dim = H * kDKey;
    const std::int32_t k_dim = H * kNH * kDKey;
    const std::int32_t v_dim = H * kNH * kDVal;
    const std::int32_t C     = q_dim + k_dim + v_dim;
    const std::int32_t T     = RecordMode ? T_per_seq : 1;

    const __nv_bfloat16* co_in = pdl_coherent(conv_out);
    const float* g_in          = pdl_coherent(g);
    const float* beta_in       = pdl_coherent(beta);

    __shared__ alignas(16) float s_qk[kDKey];

    for (std::int32_t t = 0; t < T; ++t) {
        const std::int64_t row   = static_cast<std::int64_t>(b) * T + t;
        const __nv_bfloat16* r   = co_in + row * C;
        const __nv_bfloat16* q_p = r + h * kDKey;
        const __nv_bfloat16* k_p = r + q_dim + h * (kNH * kDKey);
        const __nv_bfloat16* v_p = r + q_dim + k_dim + h * (kNH * kDVal);
        const float g_log        = g_in[row * H + h];
        const float* b3          = beta_in + row * (H * kNH) + h * kNH;
        __nv_bfloat16* o_p       = core_out + row * (H * kDVal) + h * kDVal;

        if constexpr (RecordMode) {
            if (v_blk == 0 && (!InPlaceAnchor0 || t > 0)) {
                const std::size_t col =
                    (static_cast<std::size_t>(b) * gdp_dims::kLayers + layer) * kMaxW + t;
                if (records.key != nullptr) {
                    uint4* rk4       = reinterpret_cast<uint4*>(records.key + col * k_dim + h * (kNH * kDKey));
                    const uint4* kp4 = reinterpret_cast<const uint4*>(k_p);
                    rk4[lane]        = kp4[lane];
                    if (lane < 16) rk4[32 + lane] = kp4[32 + lane];
                }
                if (records.value != nullptr) {
                    uint4* rv4       = reinterpret_cast<uint4*>(records.value + col * v_dim + h * (kNH * kDVal));
                    const uint4* vp4 = reinterpret_cast<const uint4*>(v_p);
                    if (lane < 24) rv4[lane] = vp4[lane];
                }
                if (lane == 0 && records.gate != nullptr) {
                    float* rg = records.gate + (col * H + h) * 4;
                    rg[0]     = g_log;
                    rg[1]     = b3[0];
                    rg[2]     = b3[1];
                    rg[3]     = b3[2];
                }
            }
        }
        gdp_step_token_warp(S_reg, q_p, k_p, v_p, g_log, b3, o_p, s_qk, lane, v_row, k_lane);
        if constexpr (RecordMode && InPlaceAnchor0) {
            if (t == 0) {
                float4* dp = reinterpret_cast<float4*>(st + head_off);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dp[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1], S_reg[i * 4 + 2],
                                        S_reg[i * 4 + 3]);
                }
            }
        }
    }

    if constexpr (!RecordMode) {
        float4* dp = reinterpret_cast<float4*>(st + head_off);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dp[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1], S_reg[i * 4 + 2], S_reg[i * 4 + 3]);
        }
    }
}

// High-occupancy 128t (4 warps/CTA, KLanes=16, S_reg[8] = 40-48 regs -> 100% SM occupancy!)
// PDL-overlapped Turbo-3k recurrence kernel:
//   - Preloads settled slot + S_reg[8] via GPU-scope L1::no_allocate loads ahead of pdl_wait().
//   - Safe ONLY when immediately preceded by gdp_conv_step_kernel (which calls pdl_wait() before
//     pdl_trigger() and never writes rec_pool or active_slots/ctrl).
//   - All 4 warps L2-normalize Q, K0, K1, K2 in parallel into 0-bank-conflict s_qk[4][160] (stride
//     10 floats per 8-float k_lane group: (k_lane*10)%32 hits all 16 distinct even banks!).
template <bool RecordMode, bool Batched, bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(128) void gdp_recurrent_turbo_128_kernel(
    const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ rec_pool, std::int32_t layer,
    const GdpStepControl* __restrict__ ctrl, const std::int32_t* __restrict__ active_slots,
    GdpRecords records, std::int32_t B, std::int32_t T_per_seq,
    __nv_bfloat16* __restrict__ core_out, std::int32_t H) {
    const int hv     = static_cast<int>(blockIdx.x);
    const int h      = hv >> 3;
    const int v_blk  = hv & 7;
    const int b      = Batched ? static_cast<int>(blockIdx.y) : 0;
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;  // 0..3
    const int lane   = tid & 31;
    const int v_row  = v_blk * 8 + warp * 2 + (lane >> 4);
    const int k_lane = lane & 15;  // 0..15 -> 8 floats/thread

    const std::size_t layer_elems = static_cast<std::size_t>(H) * kDVal * kDKey;
    const std::size_t slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_elems;
    const std::size_t head_off    = static_cast<std::size_t>(h) * kDVal * kDKey +
                                    static_cast<std::size_t>(v_row) * kDKey + k_lane * 8;

    const std::int32_t slot =
        (b < B) ? (Batched ? pdl_load_settled(active_slots + b) : pdl_load_settled(&ctrl->source_slot))
                : -1;
    float S_reg[8];
    float* st = nullptr;
    if (slot >= 0) {
        st               = rec_pool + static_cast<std::size_t>(slot) * slot_elems +
                           static_cast<std::size_t>(layer) * layer_elems;
        const float4* sp = reinterpret_cast<const float4*>(st + head_off);
        const float4 f0  = gdp_ld_settled_stream_f4(sp + 0);
        const float4 f1  = gdp_ld_settled_stream_f4(sp + 1);
        S_reg[0] = f0.x; S_reg[1] = f0.y; S_reg[2] = f0.z; S_reg[3] = f0.w;
        S_reg[4] = f1.x; S_reg[5] = f1.y; S_reg[6] = f1.z; S_reg[7] = f1.w;
    }

    pdl_wait();
    if constexpr (RecordMode && !InPlaceAnchor0) pdl_trigger();
    if (slot < 0) {
        if constexpr (!RecordMode || InPlaceAnchor0) pdl_trigger();
        return;
    }

    const std::int32_t q_dim   = H * kDKey;
    const std::int32_t k_dim   = H * kNH * kDKey;
    const std::int32_t v_dim   = H * kNH * kDVal;
    const std::int32_t C       = q_dim + k_dim + v_dim;
    const std::int32_t out_dim = H * kDVal;
    const std::int32_t T       = RecordMode ? T_per_seq : 1;

    const __nv_bfloat16* co_in = pdl_coherent(conv_out);
    const float* g_in          = pdl_coherent(g);
    const float* beta_in       = pdl_coherent(beta);

    __shared__ alignas(16) float s_qk[4][160];  // 16 groups x 10 floats -> 0-conflict float2 reads!

    for (std::int32_t t = 0; t < T; ++t) {
        const std::int64_t row   = static_cast<std::int64_t>(b) * T + t;
        const __nv_bfloat16* r   = co_in + row * C;
        const __nv_bfloat16* v_p = r + q_dim + k_dim + h * (kNH * kDVal);
        const float g_log        = g_in[row * H + h];
        const float* b3          = beta_in + row * (H * kNH) + h * kNH;

        const __nv_bfloat16* src_qk =
            (warp == 0) ? (r + h * kDKey) : (r + q_dim + h * (kNH * kDKey) + (warp - 1) * kDKey);
        const uint2 raw          = *reinterpret_cast<const uint2*>(src_qk + lane * 4);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 fa          = __bfloat1622float2(p2[0]);
        const float2 fb          = __bfloat1622float2(p2[1]);
        const float inv = rsqrtf(warp_sum(gdp_sq4_f32(fa.x, fa.y, fb.x, fb.y)) + kL2Eps);
        const int dst_off                                     = (lane >> 1) * 10 + (lane & 1) * 4;
        *reinterpret_cast<float2*>(&s_qk[warp][dst_off + 0]) = make_float2(fa.x * inv, fa.y * inv);
        *reinterpret_cast<float2*>(&s_qk[warp][dst_off + 2]) = make_float2(fb.x * inv, fb.y * inv);

        if constexpr (RecordMode) {
            if (v_blk == 0 && (!InPlaceAnchor0 || t > 0)) {
                const std::size_t col =
                    (static_cast<std::size_t>(b) * gdp_dims::kLayers + layer) * kMaxW + t;
                if (warp > 0 && records.key != nullptr) {
                    *reinterpret_cast<uint2*>(records.key + col * k_dim + h * (kNH * kDKey) +
                                              (warp - 1) * kDKey + lane * 4) = raw;
                }
                if (warp == 0 && lane < 24 && records.value != nullptr) {
                    reinterpret_cast<uint4*>(records.value + col * v_dim + h * (kNH * kDVal))[lane] =
                        reinterpret_cast<const uint4*>(v_p)[lane];
                }
                if (tid == 0 && records.gate != nullptr) {
                    float* rg = records.gate + (col * H + h) * 4;
                    rg[0]     = g_log;
                    rg[1]     = b3[0];
                    rg[2]     = b3[1];
                    rg[3]     = b3[2];
                }
            }
        }
        __syncthreads();

        const float decay = __expf(g_log);
#pragma unroll
        for (int j = 0; j < 8; ++j) S_reg[j] *= decay;

        const int qk_off = k_lane * 10;
#pragma unroll
        for (int u = 0; u < kNH; ++u) {
            const float v_val = __bfloat162float(v_p[u * kDVal + v_row]);
            const float2 ka   = *reinterpret_cast<const float2*>(&s_qk[1 + u][qk_off + 0]);
            const float2 kb   = *reinterpret_cast<const float2*>(&s_qk[1 + u][qk_off + 2]);
            const float2 kc   = *reinterpret_cast<const float2*>(&s_qk[1 + u][qk_off + 4]);
            const float2 kd   = *reinterpret_cast<const float2*>(&s_qk[1 + u][qk_off + 6]);
            float dot         = gdp_dot8_f32(S_reg[0], S_reg[1], S_reg[2], S_reg[3], S_reg[4],
                                             S_reg[5], S_reg[6], S_reg[7], ka.x, ka.y, kb.x, kb.y,
                                             kc.x, kc.y, kd.x, kd.y);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            const float delta = b3[u] * (v_val - dot);
            S_reg[0]          = fmaf(delta, ka.x, S_reg[0]);
            S_reg[1]          = fmaf(delta, ka.y, S_reg[1]);
            S_reg[2]          = fmaf(delta, kb.x, S_reg[2]);
            S_reg[3]          = fmaf(delta, kb.y, S_reg[3]);
            S_reg[4]          = fmaf(delta, kc.x, S_reg[4]);
            S_reg[5]          = fmaf(delta, kc.y, S_reg[5]);
            S_reg[6]          = fmaf(delta, kd.x, S_reg[6]);
            S_reg[7]          = fmaf(delta, kd.y, S_reg[7]);
        }
        {
            const float2 qa = *reinterpret_cast<const float2*>(&s_qk[0][qk_off + 0]);
            const float2 qb = *reinterpret_cast<const float2*>(&s_qk[0][qk_off + 2]);
            const float2 qc = *reinterpret_cast<const float2*>(&s_qk[0][qk_off + 4]);
            const float2 qd = *reinterpret_cast<const float2*>(&s_qk[0][qk_off + 6]);
            float od        = gdp_dot8_f32(S_reg[0], S_reg[1], S_reg[2], S_reg[3], S_reg[4],
                                           S_reg[5], S_reg[6], S_reg[7], qa.x, qa.y, qb.x, qb.y,
                                           qc.x, qc.y, qd.x, qd.y);
            od += __shfl_xor_sync(0xffffffffu, od, 1);
            od += __shfl_xor_sync(0xffffffffu, od, 2);
            od += __shfl_xor_sync(0xffffffffu, od, 4);
            od += __shfl_xor_sync(0xffffffffu, od, 8);
            if (k_lane == 0) {
                core_out[row * out_dim + h * kDVal + v_row] = __float2bfloat16_rn(od * kQScale);
            }
        }
        if constexpr (RecordMode && InPlaceAnchor0) {
            if (t == 0) {
                float4* dp = reinterpret_cast<float4*>(st + head_off);
                gdp_st_stream_f4(dp + 0, make_float4(S_reg[0], S_reg[1], S_reg[2], S_reg[3]));
                gdp_st_stream_f4(dp + 1, make_float4(S_reg[4], S_reg[5], S_reg[6], S_reg[7]));
                pdl_trigger();
            }
        }
        if (t + 1 < T) __syncthreads();
    }

    if constexpr (!RecordMode) {
        float4* dp = reinterpret_cast<float4*>(st + head_off);
        dp[0]      = make_float4(S_reg[0], S_reg[1], S_reg[2], S_reg[3]);
        dp[1]      = make_float4(S_reg[4], S_reg[5], S_reg[6], S_reg[7]);
        pdl_trigger();
    }
}

// High-occupancy 128t (4 warps/CTA, KLanes=16, S_reg[8]) Tree Verify recurrence kernel using
// Heavy-Child-Last DFS with <= 3 bank-conflict-free FP32 checkpoints in SMEM (12 KiB/CTA).
// Reads persistent FP32 state S from DRAM ONCE per (head, v_blk), 4-warp parallel Q/K0/K1/K2
// L2-norm into 0-bank-conflict s_qk[4][160], and produces 0-ULP bit-exact core_out + records.
template <bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(128) void gdp_recurrent_tree_turbo_128_kernel(
    const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ rec_pool, std::int32_t layer,
    const SpecTreeDesc* __restrict__ tree, const GdpStepControl* __restrict__ ctrl,
    GdpRecords records, __nv_bfloat16* __restrict__ core_out, std::int32_t H) {
    const int hv     = static_cast<int>(blockIdx.x);
    const int h      = hv >> 3;
    const int v_blk  = hv & 7;
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;  // 0..3
    const int lane   = tid & 31;
    const int v_row  = v_blk * 8 + warp * 2 + (lane >> 4);
    const int k_lane = lane & 15;  // 0..15 -> 8 floats/thread

    const std::size_t layer_elems = static_cast<std::size_t>(H) * kDVal * kDKey;
    const std::size_t slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_elems;
    const std::size_t head_off    = static_cast<std::size_t>(h) * kDVal * kDKey +
                                    static_cast<std::size_t>(v_row) * kDKey + k_lane * 8;

    pdl_wait();
    if constexpr (!InPlaceAnchor0) pdl_trigger();

    const SpecTreeDesc* t_ptr = pdl_coherent(tree);
    const std::int32_t M      = min(max(t_ptr->num_nodes, 0), kSpecTreeMaxNodes);
    const std::int32_t slot   = ctrl ? pdl_coherent(ctrl)->source_slot : t_ptr->active_slot;
    if (slot < 0 || M <= 0) {
        if constexpr (InPlaceAnchor0) pdl_trigger();
        return;
    }

    float* st        = pdl_coherent(rec_pool) + static_cast<std::size_t>(slot) * slot_elems +
                       static_cast<std::size_t>(layer) * layer_elems;
    const float4* sp = reinterpret_cast<const float4*>(st + head_off);
    const float4 f0  = gdp_ld_stream_f4(sp + 0);
    const float4 f1  = gdp_ld_stream_f4(sp + 1);
    float S_reg[8]   = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};

    const std::int32_t q_dim   = H * kDKey;
    const std::int32_t k_dim   = H * kNH * kDKey;
    const std::int32_t v_dim   = H * kNH * kDVal;
    const std::int32_t C       = q_dim + k_dim + v_dim;
    const std::int32_t out_dim = H * kDVal;

    const __nv_bfloat16* co_in = pdl_coherent(conv_out);
    const float* g_in          = pdl_coherent(g);
    const float* beta_in       = pdl_coherent(beta);

    __shared__ alignas(16) float s_qk[4][160];
    __shared__ alignas(16) float s_ckpt[kSpecTreeMaxCheckpoints][8][128];

    bool triggered = !InPlaceAnchor0;
    for (std::int32_t step = 0; step < M; ++step) {
        const int load_slot = static_cast<int>(t_ptr->dfs_load_slot[step]);
        const int u         = static_cast<int>(t_ptr->dfs_order[step]);
        const int save_slot = static_cast<int>(t_ptr->dfs_save_slot[step]);
        if (u < 0 || u >= M) continue;

        if (load_slot >= 0 && load_slot < kSpecTreeMaxCheckpoints) {
#pragma unroll
            for (int j = 0; j < 8; ++j) S_reg[j] = s_ckpt[load_slot][j][tid];
        }

        const std::int64_t row   = static_cast<std::int64_t>(u);
        const __nv_bfloat16* r   = co_in + row * C;
        const __nv_bfloat16* v_p = r + q_dim + k_dim + h * (kNH * kDVal);
        const float g_log        = g_in[row * H + h];
        const float* b3          = beta_in + row * (H * kNH) + h * kNH;

        const __nv_bfloat16* src_qk =
            (warp == 0) ? (r + h * kDKey) : (r + q_dim + h * (kNH * kDKey) + (warp - 1) * kDKey);
        const uint2 raw          = *reinterpret_cast<const uint2*>(src_qk + lane * 4);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 fa          = __bfloat1622float2(p2[0]);
        const float2 fb          = __bfloat1622float2(p2[1]);
        const float inv = rsqrtf(warp_sum(gdp_sq4_f32(fa.x, fa.y, fb.x, fb.y)) + kL2Eps);
        const int dst_off                                     = (lane >> 1) * 10 + (lane & 1) * 4;
        *reinterpret_cast<float2*>(&s_qk[warp][dst_off + 0]) = make_float2(fa.x * inv, fa.y * inv);
        *reinterpret_cast<float2*>(&s_qk[warp][dst_off + 2]) = make_float2(fb.x * inv, fb.y * inv);

        if (v_blk == 0 && (!InPlaceAnchor0 || u != 0)) {
            const std::size_t col =
                static_cast<std::size_t>(layer) * kMaxW + static_cast<std::size_t>(u);
            if (warp > 0 && records.key != nullptr) {
                *reinterpret_cast<uint2*>(records.key + col * k_dim + h * (kNH * kDKey) +
                                          (warp - 1) * kDKey + lane * 4) = raw;
            }
            if (warp == 0 && lane < 24 && records.value != nullptr) {
                reinterpret_cast<uint4*>(records.value + col * v_dim + h * (kNH * kDVal))[lane] =
                    reinterpret_cast<const uint4*>(v_p)[lane];
            }
            if (tid == 0 && records.gate != nullptr) {
                float* rg = records.gate + (col * H + h) * 4;
                rg[0]     = g_log;
                rg[1]     = b3[0];
                rg[2]     = b3[1];
                rg[3]     = b3[2];
            }
        }
        __syncthreads();

        const float decay = __expf(g_log);
#pragma unroll
        for (int j = 0; j < 8; ++j) S_reg[j] *= decay;

        const int qk_off = k_lane * 10;
#pragma unroll
        for (int uu = 0; uu < kNH; ++uu) {
            const float v_val = __bfloat162float(v_p[uu * kDVal + v_row]);
            const float2 ka   = *reinterpret_cast<const float2*>(&s_qk[1 + uu][qk_off + 0]);
            const float2 kb   = *reinterpret_cast<const float2*>(&s_qk[1 + uu][qk_off + 2]);
            const float2 kc   = *reinterpret_cast<const float2*>(&s_qk[1 + uu][qk_off + 4]);
            const float2 kd   = *reinterpret_cast<const float2*>(&s_qk[1 + uu][qk_off + 6]);
            float dot         = gdp_dot8_f32(S_reg[0], S_reg[1], S_reg[2], S_reg[3], S_reg[4],
                                             S_reg[5], S_reg[6], S_reg[7], ka.x, ka.y, kb.x, kb.y,
                                             kc.x, kc.y, kd.x, kd.y);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            const float delta = b3[uu] * (v_val - dot);
            S_reg[0]          = fmaf(delta, ka.x, S_reg[0]);
            S_reg[1]          = fmaf(delta, ka.y, S_reg[1]);
            S_reg[2]          = fmaf(delta, kb.x, S_reg[2]);
            S_reg[3]          = fmaf(delta, kb.y, S_reg[3]);
            S_reg[4]          = fmaf(delta, kc.x, S_reg[4]);
            S_reg[5]          = fmaf(delta, kc.y, S_reg[5]);
            S_reg[6]          = fmaf(delta, kd.x, S_reg[6]);
            S_reg[7]          = fmaf(delta, kd.y, S_reg[7]);
        }
        {
            const float2 qa = *reinterpret_cast<const float2*>(&s_qk[0][qk_off + 0]);
            const float2 qb = *reinterpret_cast<const float2*>(&s_qk[0][qk_off + 2]);
            const float2 qc = *reinterpret_cast<const float2*>(&s_qk[0][qk_off + 4]);
            const float2 qd = *reinterpret_cast<const float2*>(&s_qk[0][qk_off + 6]);
            float od        = gdp_dot8_f32(S_reg[0], S_reg[1], S_reg[2], S_reg[3], S_reg[4],
                                           S_reg[5], S_reg[6], S_reg[7], qa.x, qa.y, qb.x, qb.y,
                                           qc.x, qc.y, qd.x, qd.y);
            od += __shfl_xor_sync(0xffffffffu, od, 1);
            od += __shfl_xor_sync(0xffffffffu, od, 2);
            od += __shfl_xor_sync(0xffffffffu, od, 4);
            od += __shfl_xor_sync(0xffffffffu, od, 8);
            if (k_lane == 0) {
                core_out[row * out_dim + h * kDVal + v_row] = __float2bfloat16_rn(od * kQScale);
            }
        }
        if constexpr (InPlaceAnchor0) {
            if (u == 0) {
                float4* dp = reinterpret_cast<float4*>(st + head_off);
                gdp_st_stream_f4(dp + 0, make_float4(S_reg[0], S_reg[1], S_reg[2], S_reg[3]));
                gdp_st_stream_f4(dp + 1, make_float4(S_reg[4], S_reg[5], S_reg[6], S_reg[7]));
                pdl_trigger();
                triggered = true;
            }
        }
        if (save_slot >= 0 && save_slot < kSpecTreeMaxCheckpoints) {
#pragma unroll
            for (int j = 0; j < 8; ++j) s_ckpt[save_slot][j][tid] = S_reg[j];
        }
        if (step + 1 < M) __syncthreads();
    }
    if constexpr (InPlaceAnchor0) {
        if (!triggered) pdl_trigger();
    }
}

// Self-resetting per-(layer, head) arrival counter for InPlaceAnchor0 conv_state update in
// gdp_tree_conv_rec_128_kernel: the 8th (last) v_blk CTA of head h updates conv_st[0..2][qk_gc]
// only after all 8 v_blk CTAs have consumed their preloaded conv_st values (zero WAR race even
// across multiple waves at TP=1 and across CUDA Graph replays!).
__device__ std::uint32_t g_tree_conv_arrive[gdp_dims::kLayers][gdp_dims::kHeads];

// Super-Fused 96-CTA (H*8) x 128-Thread Conv4 + SiLU + L2-Norm + FP32 Tree Recurrence Kernel:
//   - Eliminates ws.gdp_conv_out round-trips & 32 kernel launches/step (2 kernels/layer with
//     lightweight gdp_out_norm[_mxfp8]).
//   - Preloads immutable conv_w + settled rec_pool & conv_pool ahead of pdl_wait() (hides 12 MiB
//     state reads behind 02a/02b on idle SMs!).
//   - 24.0 KiB SMEM/CTA (48.0 KiB at 2 CTAs/SM <= 100 KiB SMEM on GB10), 100% 0-ULP bit-exact!
template <bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(128) void gdp_tree_conv_rec_128_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ conv_w,
    const float* __restrict__ g, const float* __restrict__ beta, float* __restrict__ rec_pool,
    __nv_bfloat16* __restrict__ conv_pool, std::int32_t layer,
    const SpecTreeDesc* __restrict__ tree, const GdpStepControl* __restrict__ ctrl,
    GdpRecords records, __nv_bfloat16* __restrict__ core_out, std::int32_t H) {
    const int hv      = static_cast<int>(blockIdx.x);
    const int h       = hv >> 3;
    const int v_blk   = hv & 7;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;  // 0..3: 0=Q, 1=K0, 2=K1, 3=K2
    const int lane    = tid & 31;
    const int v_local = warp * 2 + (lane >> 4);
    const int v_row   = v_blk * 8 + v_local;
    const int k_lane  = lane & 15;

    const std::int32_t q_dim   = H * kDKey;
    const std::int32_t k_dim   = H * kNH * kDKey;
    const std::int32_t v_dim   = H * kNH * kDVal;
    const std::int32_t C       = q_dim + k_dim + v_dim;
    const std::int32_t ld      = C + H * kDVal;
    const std::int32_t out_dim = H * kDVal;

    const std::int32_t qk_gc =
        (warp == 0) ? (h * kDKey + lane * 4)
                    : (q_dim + h * (kNH * kDKey) + (warp - 1) * kDKey + lane * 4);
    const int vu            = tid >> 3;  // 0..2 for tid < 24
    const int vl            = tid & 7;   // 0..7
    const std::int32_t v_gc = q_dim + k_dim + h * (kNH * kDVal) + vu * kDVal + v_blk * 8 + vl;

    // Preload immutable conv_w ahead of pdl_wait() (100% L2-resident across 8 v_blk CTAs/head!).
    float4 cw[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        cw[s] = gdp_ld_const_f4(conv_w + static_cast<std::int64_t>(qk_gc + s) * 4);
    }
    float4 vw{};
    if (tid < 24) {
        vw = gdp_ld_const_f4(conv_w + static_cast<std::int64_t>(v_gc) * 4);
    }

    const std::size_t rec_layer_elems  = static_cast<std::size_t>(H) * kDVal * kDKey;
    const std::size_t rec_slot_elems   = static_cast<std::size_t>(gdp_dims::kLayers) * rec_layer_elems;
    const std::size_t conv_layer_elems = static_cast<std::size_t>(kHist) * C;
    const std::size_t conv_slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * conv_layer_elems;
    const std::size_t head_off         = static_cast<std::size_t>(h) * kDVal * kDKey +
                                         static_cast<std::size_t>(v_row) * kDKey + k_lane * 8;

    // Preload settled slot + FP32 rec_pool + BF16 conv_pool ahead of pdl_wait()!
    const std::int32_t slot =
        ctrl ? pdl_load_settled(&ctrl->source_slot) : pdl_load_settled(&tree->active_slot);
    float S_reg[8];
    float* rec_st          = nullptr;
    __nv_bfloat16* conv_st = nullptr;
    uint2 h0{}, h1{}, h2{};
    std::uint16_t vh0 = 0u, vh1 = 0u, vh2 = 0u;
    if (slot >= 0) {
        rec_st  = rec_pool + static_cast<std::size_t>(slot) * rec_slot_elems +
                  static_cast<std::size_t>(layer) * rec_layer_elems;
        conv_st = conv_pool + static_cast<std::size_t>(slot) * conv_slot_elems +
                  static_cast<std::size_t>(layer) * conv_layer_elems;
        const float4* sp = reinterpret_cast<const float4*>(rec_st + head_off);
        const float4 f0  = gdp_ld_settled_stream_f4(sp + 0);
        const float4 f1  = gdp_ld_settled_stream_f4(sp + 1);
        S_reg[0] = f0.x; S_reg[1] = f0.y; S_reg[2] = f0.z; S_reg[3] = f0.w;
        S_reg[4] = f1.x; S_reg[5] = f1.y; S_reg[6] = f1.z; S_reg[7] = f1.w;
        h0 = gdp_ld_settled_u2(conv_st + static_cast<std::int64_t>(0) * C + qk_gc);
        h1 = gdp_ld_settled_u2(conv_st + static_cast<std::int64_t>(1) * C + qk_gc);
        h2 = gdp_ld_settled_u2(conv_st + static_cast<std::int64_t>(2) * C + qk_gc);
        if (tid < 24) {
            vh0 = gdp_ld_settled_u16(conv_st + static_cast<std::int64_t>(0) * C + v_gc);
            vh1 = gdp_ld_settled_u16(conv_st + static_cast<std::int64_t>(1) * C + v_gc);
            vh2 = gdp_ld_settled_u16(conv_st + static_cast<std::int64_t>(2) * C + v_gc);
        }
    }

    pdl_wait();
    if constexpr (!InPlaceAnchor0) pdl_trigger();

    const SpecTreeDesc* t_ptr = pdl_coherent(tree);
    const std::int32_t M      = min(max(t_ptr->num_nodes, 0), kSpecTreeMaxNodes);
    if (slot < 0 || M <= 0) {
        if constexpr (InPlaceAnchor0) pdl_trigger();
        return;
    }

    const __nv_bfloat16* qg = pdl_coherent(qkv_gate);
    const float* g_in       = pdl_coherent(g);
    const float* beta_in    = pdl_coherent(beta);

    // 24.0 KiB total SMEM (48.0 KiB at 2 CTAs/SM <= 100 KiB SMEM on GB10!).
    __shared__ alignas(16) float s_qk[4][160];
    __shared__ alignas(16) float s_v[kNH][8];
    __shared__ alignas(16) float s_ckpt[kSpecTreeMaxCheckpoints][8][128];
    __shared__ alignas(16) uint2 s_hckpt[kSpecTreeMaxCheckpoints][3][128];
    __shared__ alignas(16) std::uint16_t s_vhckpt[kSpecTreeMaxCheckpoints][3][24];

    auto u16_to_f32 = [](std::uint16_t raw) -> float {
        return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
    };

    bool triggered = !InPlaceAnchor0;
    for (std::int32_t step = 0; step < M; ++step) {
        const int load_slot = static_cast<int>(t_ptr->dfs_load_slot[step]);
        const int u         = static_cast<int>(t_ptr->dfs_order[step]);
        const int save_slot = static_cast<int>(t_ptr->dfs_save_slot[step]);
        if (u < 0 || u >= M) continue;

        if (load_slot >= 0 && load_slot < kSpecTreeMaxCheckpoints) {
#pragma unroll
            for (int j = 0; j < 8; ++j) S_reg[j] = s_ckpt[load_slot][j][tid];
            h0 = s_hckpt[load_slot][0][tid];
            h1 = s_hckpt[load_slot][1][tid];
            h2 = s_hckpt[load_slot][2][tid];
            if (tid < 24) {
                vh0 = s_vhckpt[load_slot][0][tid];
                vh1 = s_vhckpt[load_slot][1][tid];
                vh2 = s_vhckpt[load_slot][2][tid];
            }
        }

        const std::int64_t row = static_cast<std::int64_t>(u);
        const std::size_t col  = static_cast<std::size_t>(layer) * kMaxW + static_cast<std::size_t>(u);
        const float g_log      = g_in[row * H + h];
        const float* b3        = beta_in + row * (H * kNH) + h * kNH;

        // 1. Q (warp 0) + K0..K2 (warps 1..3): conv4 + SiLU + L2-norm in parallel!
        const uint2 xb = *reinterpret_cast<const uint2*>(qg + row * ld + qk_gc);
        float f0[4], f1[4], f2[4], fx[4], cf[4];
        gdp_u2_to_f4(h0, f0);
        gdp_u2_to_f4(h1, f1);
        gdp_u2_to_f4(h2, f2);
        gdp_u2_to_f4(xb, fx);
        __nv_bfloat16 cb[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float y =
                fmaf(cw[s].x, f0[s], fmaf(cw[s].y, f1[s], fmaf(cw[s].z, f2[s], cw[s].w * fx[s])));
            cb[s] = __float2bfloat16_rn(silu_f32(y));
            cf[s] = __bfloat162float(cb[s]);
        }

        if (v_blk == 0 && (!InPlaceAnchor0 || u != 0)) {
            if (records.conv != nullptr) {
                *reinterpret_cast<uint2*>(records.conv + col * C + qk_gc) = xb;
            }
            if (warp > 0 && records.key != nullptr) {
                *reinterpret_cast<uint2*>(records.key + col * k_dim + h * (kNH * kDKey) +
                                          (warp - 1) * kDKey + lane * 4) =
                    *reinterpret_cast<const uint2*>(cb);
            }
            if (tid == 0 && records.gate != nullptr) {
                float* rg = records.gate + (col * H + h) * 4;
                rg[0]     = g_log;
                rg[1]     = b3[0];
                rg[2]     = b3[1];
                rg[3]     = b3[2];
            }
        }

        h0 = h1;
        h1 = h2;
        h2 = xb;
        if (save_slot >= 0 && save_slot < kSpecTreeMaxCheckpoints) {
            s_hckpt[save_slot][0][tid] = h0;
            s_hckpt[save_slot][1][tid] = h1;
            s_hckpt[save_slot][2][tid] = h2;
        }

        const float inv = rsqrtf(warp_sum(gdp_sq4_f32(cf[0], cf[1], cf[2], cf[3])) + kL2Eps);
        const int dst_off                                     = (lane >> 1) * 10 + (lane & 1) * 4;
        *reinterpret_cast<float2*>(&s_qk[warp][dst_off + 0]) = make_float2(cf[0] * inv, cf[1] * inv);
        *reinterpret_cast<float2*>(&s_qk[warp][dst_off + 2]) = make_float2(cf[2] * inv, cf[3] * inv);

        // 2. V slice (this CTA's 8 V-rows x 3 Householder = 24 channels, disjoint across v_blk 0..7!).
        if (tid < 24) {
            const std::uint16_t vxb =
                *reinterpret_cast<const std::uint16_t*>(qg + row * ld + v_gc);
            const float vy = fmaf(vw.x, u16_to_f32(vh0),
                                  fmaf(vw.y, u16_to_f32(vh1),
                                       fmaf(vw.z, u16_to_f32(vh2), vw.w * u16_to_f32(vxb))));
            const __nv_bfloat16 vcb = __float2bfloat16_rn(silu_f32(vy));
            s_v[vu][vl]             = __bfloat162float(vcb);

            if (!InPlaceAnchor0 || u != 0) {
                if (records.conv != nullptr) {
                    *reinterpret_cast<std::uint16_t*>(records.conv + col * C + v_gc) = vxb;
                }
                if (records.value != nullptr) {
                    records.value[col * v_dim + h * (kNH * kDVal) + vu * kDVal + v_blk * 8 + vl] =
                        vcb;
                }
            }
            vh0 = vh1;
            vh1 = vh2;
            vh2 = vxb;
            if constexpr (InPlaceAnchor0) {
                if (u == 0) {
                    *reinterpret_cast<std::uint16_t*>(
                        conv_st + static_cast<std::int64_t>(0) * C + v_gc) = vh0;
                    *reinterpret_cast<std::uint16_t*>(
                        conv_st + static_cast<std::int64_t>(1) * C + v_gc) = vh1;
                    *reinterpret_cast<std::uint16_t*>(
                        conv_st + static_cast<std::int64_t>(2) * C + v_gc) = vh2;
                }
            }
            if (save_slot >= 0 && save_slot < kSpecTreeMaxCheckpoints) {
                s_vhckpt[save_slot][0][tid] = vh0;
                s_vhckpt[save_slot][1][tid] = vh1;
                s_vhckpt[save_slot][2][tid] = vh2;
            }
        }
        __syncthreads();

        if constexpr (InPlaceAnchor0) {
            if (u == 0) {
                __shared__ std::uint32_t s_conv_last;
                if (tid == 0) {
                    std::uint32_t prev;
                    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                 : "=r"(prev)
                                 : "l"(&g_tree_conv_arrive[layer][h])
                                 : "memory");
                    s_conv_last = ((prev & 7u) == 7u) ? 1u : 0u;
                }
                __syncthreads();
                if (s_conv_last) {
                    *reinterpret_cast<uint2*>(conv_st + static_cast<std::int64_t>(0) * C + qk_gc) =
                        h0;
                    *reinterpret_cast<uint2*>(conv_st + static_cast<std::int64_t>(1) * C + qk_gc) =
                        h1;
                    *reinterpret_cast<uint2*>(conv_st + static_cast<std::int64_t>(2) * C + qk_gc) =
                        h2;
                    __threadfence();
                }
            }
        }

        // 3. Exact 0-ULP FP32 decay + 3x Householder + Q-read (KLanes=16, S_reg[8]).
        const float decay = __expf(g_log);
#pragma unroll
        for (int j = 0; j < 8; ++j) S_reg[j] *= decay;

        const int qk_off = k_lane * 10;
#pragma unroll
        for (int uu = 0; uu < kNH; ++uu) {
            const float v_val = s_v[uu][v_local];
            const float2 ka   = *reinterpret_cast<const float2*>(&s_qk[1 + uu][qk_off + 0]);
            const float2 kb   = *reinterpret_cast<const float2*>(&s_qk[1 + uu][qk_off + 2]);
            const float2 kc   = *reinterpret_cast<const float2*>(&s_qk[1 + uu][qk_off + 4]);
            const float2 kd   = *reinterpret_cast<const float2*>(&s_qk[1 + uu][qk_off + 6]);
            float dot         = gdp_dot8_f32(S_reg[0], S_reg[1], S_reg[2], S_reg[3], S_reg[4],
                                             S_reg[5], S_reg[6], S_reg[7], ka.x, ka.y, kb.x, kb.y,
                                             kc.x, kc.y, kd.x, kd.y);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            const float delta = b3[uu] * (v_val - dot);
            S_reg[0]          = fmaf(delta, ka.x, S_reg[0]);
            S_reg[1]          = fmaf(delta, ka.y, S_reg[1]);
            S_reg[2]          = fmaf(delta, kb.x, S_reg[2]);
            S_reg[3]          = fmaf(delta, kb.y, S_reg[3]);
            S_reg[4]          = fmaf(delta, kc.x, S_reg[4]);
            S_reg[5]          = fmaf(delta, kc.y, S_reg[5]);
            S_reg[6]          = fmaf(delta, kd.x, S_reg[6]);
            S_reg[7]          = fmaf(delta, kd.y, S_reg[7]);
        }
        {
            const float2 qa = *reinterpret_cast<const float2*>(&s_qk[0][qk_off + 0]);
            const float2 qb = *reinterpret_cast<const float2*>(&s_qk[0][qk_off + 2]);
            const float2 qc = *reinterpret_cast<const float2*>(&s_qk[0][qk_off + 4]);
            const float2 qd = *reinterpret_cast<const float2*>(&s_qk[0][qk_off + 6]);
            float od        = gdp_dot8_f32(S_reg[0], S_reg[1], S_reg[2], S_reg[3], S_reg[4],
                                           S_reg[5], S_reg[6], S_reg[7], qa.x, qa.y, qb.x, qb.y,
                                           qc.x, qc.y, qd.x, qd.y);
            od += __shfl_xor_sync(0xffffffffu, od, 1);
            od += __shfl_xor_sync(0xffffffffu, od, 2);
            od += __shfl_xor_sync(0xffffffffu, od, 4);
            od += __shfl_xor_sync(0xffffffffu, od, 8);
            if (k_lane == 0) {
                core_out[row * out_dim + h * kDVal + v_row] = __float2bfloat16_rn(od * kQScale);
            }
        }
        if constexpr (InPlaceAnchor0) {
            if (u == 0) {
                float4* dp = reinterpret_cast<float4*>(rec_st + head_off);
                gdp_st_stream_f4(dp + 0, make_float4(S_reg[0], S_reg[1], S_reg[2], S_reg[3]));
                gdp_st_stream_f4(dp + 1, make_float4(S_reg[4], S_reg[5], S_reg[6], S_reg[7]));
                pdl_trigger();
                triggered = true;
            }
        }
        if (save_slot >= 0 && save_slot < kSpecTreeMaxCheckpoints) {
#pragma unroll
            for (int j = 0; j < 8; ++j) s_ckpt[save_slot][j][tid] = S_reg[j];
        }
        if (step + 1 < M) __syncthreads();
    }
    if constexpr (InPlaceAnchor0) {
        if (!triggered) pdl_trigger();
    }
}

// -----------------------------------------------------------------------------
// 4C. Super-Fused GDP Mixer (Conv1d + SiLU + FP32 Recurrence + Gated RMSNorm [+ MXFP8])
//     Eliminates ws.gdp_conv_out and ws.gdp_core DRAM round-trips & 64 kernel launches/step.
//     1 CTA per (head, seq): head h owns an exact disjoint partition of 704 conv channels
//     (128 Q + 384 K + 192 V) for both TP=1 (H=24) and TP=2 (H=12).
//     Immutable conv_w & o_norm_w preload into SMEM ahead of pdl_wait(), keeping register
//     pressure low (0 spills across all instantiations).
// -----------------------------------------------------------------------------
template <int Threads, bool Batched, bool RecMode, bool Anchor0InPlace, bool OutMxfp8>
__global__ __launch_bounds__(Threads) void gdp_super_fused_v4_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ conv_w,
    const float* __restrict__ g, const float* __restrict__ beta,
    const float* __restrict__ o_norm_w, float* __restrict__ rec_pool,
    __nv_bfloat16* __restrict__ conv_pool, std::int32_t layer,
    const GdpStepControl* __restrict__ ctrl, const std::int32_t* __restrict__ active_slots,
    GdpRecords records, std::int32_t B, std::int32_t T_per_seq, __nv_bfloat16* __restrict__ out_bf16,
    std::uint8_t* __restrict__ out_mx_codes, std::uint8_t* __restrict__ out_mx_scales,
    std::int32_t H) {
    static_assert(Threads == 256 || Threads == 512, "Threads must be 256 or 512");
    constexpr int kHeadCh     = kDKey + kNH * kDKey + kNH * kDVal;  // 704
    constexpr int kKLanes     = (Threads == 512) ? 8 : 4;
    constexpr int kVecs       = 32 / kKLanes;                       // 4 (512t) or 8 (256t)
    constexpr int kRegs       = kVecs * 4;                          // 16 (512t) or 32 (256t)
    constexpr int kVRowsWarp  = 32 / kKLanes;                       // 4 (512t) or 8 (256t)

    const int h   = static_cast<int>(blockIdx.x);
    const int b   = Batched ? static_cast<int>(blockIdx.y) : 0;
    if (h >= H || b >= B) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int k_lane = lane & (kKLanes - 1);
    const int v_row  = warp * kVRowsWarp + (lane >> ((Threads == 512) ? 3 : 2));

    const std::int32_t q_dim = H * kDKey;
    const std::int32_t k_dim = H * kNH * kDKey;
    const std::int32_t v_dim = H * kNH * kDVal;
    const std::int32_t C     = q_dim + k_dim + v_dim;
    const std::int32_t ld    = C + H * kDVal;

    // 18.4 KiB static SMEM: preloaded immutable weights + conv history + normalized q/k/v + core.
    __shared__ alignas(16) float4 s_cw[kHeadCh];
    __shared__ alignas(16) __nv_bfloat16 s_h[kHist][kHeadCh];
    __shared__ alignas(16) float s_q[kDKey];
    __shared__ alignas(16) float s_k[kNH][kDKey];
    __shared__ alignas(16) float s_v[kNH][kDVal];
    __shared__ alignas(16) float s_core[kDVal];
    __shared__ alignas(16) float s_ow[kDVal];
    __shared__ float s_g;
    __shared__ float s_b[kNH];

    // Preload immutable conv_w and o_norm_w BEFORE pdl_wait() to hide DRAM latency.
    for (int lc = tid; lc < kHeadCh; lc += Threads) {
        const std::int32_t gc = gdp_head_ch(lc, h, q_dim, k_dim);
        s_cw[lc]              = *reinterpret_cast<const float4*>(conv_w + static_cast<std::int64_t>(gc) * 4);
    }
    if (tid < kDVal) {
        s_ow[tid] = o_norm_w[h * kDVal + tid];
    }

    pdl_wait();
    pdl_trigger();

    const std::int32_t slot =
        Batched ? pdl_coherent(active_slots)[b] : pdl_coherent(ctrl)->source_slot;
    if (slot < 0) return;

    const std::size_t rec_layer_elems  = static_cast<std::size_t>(H) * kDVal * kDKey;
    const std::size_t rec_slot_elems   = static_cast<std::size_t>(gdp_dims::kLayers) * rec_layer_elems;
    const std::size_t conv_layer_elems = static_cast<std::size_t>(kHist) * C;
    const std::size_t conv_slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * conv_layer_elems;

    float* rec_st = pdl_coherent(rec_pool) + static_cast<std::size_t>(slot) * rec_slot_elems +
                    static_cast<std::size_t>(layer) * rec_layer_elems;
    __nv_bfloat16* conv_st = pdl_coherent(conv_pool) +
                             static_cast<std::size_t>(slot) * conv_slot_elems +
                             static_cast<std::size_t>(layer) * conv_layer_elems;

    const std::size_t head_off = static_cast<std::size_t>(h) * kDVal * kDKey +
                                 static_cast<std::size_t>(v_row) * kDKey + k_lane * kRegs;

    // Stream recurrent FP32 state into registers via plain L1::no_allocate (preserves L2).
    float S_reg[kRegs];
    const float4* sp = reinterpret_cast<const float4*>(rec_st + head_off);
#pragma unroll
    for (int i = 0; i < kVecs; ++i) {
        const float4 f   = gdp_ld_stream_f4(sp + i);
        S_reg[i * 4 + 0] = f.x;
        S_reg[i * 4 + 1] = f.y;
        S_reg[i * 4 + 2] = f.z;
        S_reg[i * 4 + 3] = f.w;
    }

    // Load 3-step conv history for this head's 704 channels.
    for (int lc = tid; lc < kHeadCh; lc += Threads) {
        const std::int32_t gc = gdp_head_ch(lc, h, q_dim, k_dim);
        s_h[0][lc]            = conv_st[0 * C + gc];
        s_h[1][lc]            = conv_st[1 * C + gc];
        s_h[2][lc]            = conv_st[2 * C + gc];
    }

    const __nv_bfloat16* qg = pdl_coherent(qkv_gate);
    const float* g_in       = pdl_coherent(g);
    const float* beta_in    = pdl_coherent(beta);
    const std::int32_t T    = RecMode ? T_per_seq : 1;

    auto swiz_idx = [](int j) -> int {
        if constexpr (Threads == 512) return gdp_qk_vec_idx512(j);
        else                          return gdp_qk_vec_idx(j);
    };

    for (std::int32_t t = 0; t < T; ++t) {
        const std::int64_t row = static_cast<std::int64_t>(b) * T + t;
        const std::size_t rec_col =
            (static_cast<std::size_t>(b) * gdp_dims::kLayers + layer) * kMaxW + t;

        // Step A: Causal 4-tap Conv1d + SiLU (+ optional GdpRecords & anchor0 conv commit).
        for (int lc = tid; lc < kHeadCh; lc += Threads) {
            const std::int32_t gc  = gdp_head_ch(lc, h, q_dim, k_dim);
            const __nv_bfloat16 xb = qg[row * ld + gc];
            const __nv_bfloat16 h0b = s_h[0][lc];
            const __nv_bfloat16 h1b = s_h[1][lc];
            const __nv_bfloat16 h2b = s_h[2][lc];
            const float4 w          = s_cw[lc];
            const float y = fmaf(w.x, __bfloat162float(h0b),
                                 fmaf(w.y, __bfloat162float(h1b),
                                      fmaf(w.z, __bfloat162float(h2b), w.w * __bfloat162float(xb))));
            const __nv_bfloat16 cb = __float2bfloat16_rn(silu_f32(y));
            const float cf         = __bfloat162float(cb);

            if (lc < kDKey) {
                s_q[lc] = cf;
            } else if (lc < kDKey + kNH * kDKey) {
                const int kl = lc - kDKey;
                s_k[kl >> 7][kl & 127] = cf;
            } else {
                const int vl = lc - (kDKey + kNH * kDKey);
                s_v[vl >> 6][vl & 63] = cf;
            }

            if constexpr (RecMode) {
                if (!Anchor0InPlace || t > 0) {
                    if (records.conv != nullptr) {
                        records.conv[rec_col * C + gc] = xb;
                    }
                    if (lc >= kDKey && lc < kDKey + kNH * kDKey) {
                        if (records.key != nullptr) {
                            records.key[rec_col * k_dim + h * (kNH * kDKey) + (lc - kDKey)] = cb;
                        }
                    } else if (lc >= kDKey + kNH * kDKey) {
                        if (records.value != nullptr) {
                            records.value[rec_col * v_dim + h * (kNH * kDVal) +
                                          (lc - (kDKey + kNH * kDKey))] = cb;
                        }
                    }
                }
                if constexpr (Anchor0InPlace) {
                    if (t == 0) {
                        conv_st[0 * C + gc] = h1b;
                        conv_st[1 * C + gc] = h2b;
                        conv_st[2 * C + gc] = xb;
                    }
                }
            }

            s_h[0][lc] = h1b;
            s_h[1][lc] = h2b;
            s_h[2][lc] = xb;
        }

        if (tid == 0) {
            const float gv   = g_in[row * H + h];
            const float* bp  = beta_in + row * (H * kNH) + h * kNH;
            const float b0   = bp[0];
            const float b1   = bp[1];
            const float b2   = bp[2];
            s_g              = gv;
            s_b[0]           = b0;
            s_b[1]           = b1;
            s_b[2]           = b2;
            if constexpr (RecMode) {
                if ((!Anchor0InPlace || t > 0) && records.gate != nullptr) {
                    float* rg = records.gate + (rec_col * H + h) * 4;
                    rg[0]     = gv;
                    rg[1]     = b0;
                    rg[2]     = b1;
                    rg[3]     = b2;
                }
            }
        }
        __syncthreads();

        // Step B: Parallel L2-normalization of Q (warp 0) and K[0..2] (warps 1..3) with swizzle.
        if (warp < 4) {
            float* vec      = (warp == 0) ? s_q : s_k[warp - 1];
            const float4 v  = reinterpret_cast<const float4*>(vec)[lane];
            const float sq  = warp_sum(gdp_sq4_f32(v.x, v.y, v.z, v.w));
            const float inv = rsqrtf(sq + kL2Eps);
            __syncwarp();
            reinterpret_cast<float4*>(vec)[swiz_idx(lane)] =
                make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
        __syncthreads();

        // Step C: Register-resident FP32 decay + 3x Householder delta-rule + Q read.
        const float decay = __expf(s_g);
#pragma unroll
        for (int j = 0; j < kRegs; ++j) S_reg[j] *= decay;

#pragma unroll
        for (int u = 0; u < kNH; ++u) {
            const float4* sk4 = reinterpret_cast<const float4*>(s_k[u]);
            const float v_val = s_v[u][v_row];
            float dot;
            if constexpr (Threads == 512) {
                const float4 k0 = sk4[swiz_idx(k_lane * 4 + 0)];
                const float4 k1 = sk4[swiz_idx(k_lane * 4 + 1)];
                const float4 k2 = sk4[swiz_idx(k_lane * 4 + 2)];
                const float4 k3 = sk4[swiz_idx(k_lane * 4 + 3)];
                dot             = gdp_dot8_f4_f32(&S_reg[0], k0, k1) +
                                  gdp_dot8_f4_f32(&S_reg[8], k2, k3);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            } else {
                float p[4];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float4 k0 = sk4[swiz_idx(k_lane * 8 + g * 2 + 0)];
                    const float4 k1 = sk4[swiz_idx(k_lane * 8 + g * 2 + 1)];
                    p[g]            = gdp_dot8_f4_f32(&S_reg[g * 8], k0, k1);
                }
                dot = (p[0] + p[1]) + (p[2] + p[3]);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            }

            const float delta = s_b[u] * (v_val - dot);
#pragma unroll
            for (int i = 0; i < kVecs; ++i) {
                const float4 kv  = sk4[swiz_idx(k_lane * kVecs + i)];
                S_reg[i * 4 + 0] = fmaf(delta, kv.x, S_reg[i * 4 + 0]);
                S_reg[i * 4 + 1] = fmaf(delta, kv.y, S_reg[i * 4 + 1]);
                S_reg[i * 4 + 2] = fmaf(delta, kv.z, S_reg[i * 4 + 2]);
                S_reg[i * 4 + 3] = fmaf(delta, kv.w, S_reg[i * 4 + 3]);
            }
        }

        {
            const float4* sq4 = reinterpret_cast<const float4*>(s_q);
            float out_dot;
            if constexpr (Threads == 512) {
                const float4 q0 = sq4[swiz_idx(k_lane * 4 + 0)];
                const float4 q1 = sq4[swiz_idx(k_lane * 4 + 1)];
                const float4 q2 = sq4[swiz_idx(k_lane * 4 + 2)];
                const float4 q3 = sq4[swiz_idx(k_lane * 4 + 3)];
                out_dot         = gdp_dot8_f4_f32(&S_reg[0], q0, q1) +
                                  gdp_dot8_f4_f32(&S_reg[8], q2, q3);
                out_dot += __shfl_xor_sync(0xffffffffu, out_dot, 1);
                out_dot += __shfl_xor_sync(0xffffffffu, out_dot, 2);
                out_dot += __shfl_xor_sync(0xffffffffu, out_dot, 4);
            } else {
                float op[4];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float4 q0 = sq4[swiz_idx(k_lane * 8 + g * 2 + 0)];
                    const float4 q1 = sq4[swiz_idx(k_lane * 8 + g * 2 + 1)];
                    op[g]           = gdp_dot8_f4_f32(&S_reg[g * 8], q0, q1);
                }
                out_dot = (op[0] + op[1]) + (op[2] + op[3]);
                out_dot += __shfl_xor_sync(0xffffffffu, out_dot, 1);
                out_dot += __shfl_xor_sync(0xffffffffu, out_dot, 2);
            }
            if (k_lane == 0) {
                s_core[v_row] = __bfloat162float(__float2bfloat16_rn(out_dot * kQScale));
            }
        }

        if constexpr (RecMode && Anchor0InPlace) {
            if (t == 0) {
                float4* dp = reinterpret_cast<float4*>(rec_st + head_off);
#pragma unroll
                for (int i = 0; i < kVecs; ++i) {
                    gdp_st_stream_f4(dp + i,
                                     make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1],
                                                 S_reg[i * 4 + 2], S_reg[i * 4 + 3]));
                }
            }
        }
        __syncthreads();

        // Step D: Fused Mamba2 Gated RMSNorm [+ OCP MXFP8 block-32 quantization] on warp 0.
        // Warps 1..N overlap Step A of token t+1 (or final state writeback) immediately!
        if (warp == 0) {
            const int d0               = lane * 2;
            const int d1               = d0 + 1;
            const __nv_bfloat16* z_ptr = qg + row * ld + C + h * kDVal;
            const float g0             = s_core[d0] * silu_f32(__bfloat162float(z_ptr[d0]));
            const float g1             = s_core[d1] * silu_f32(__bfloat162float(z_ptr[d1]));
            const float sq             = warp_sum(g0 * g0 + g1 * g1);
            const float inv_rms        = rsqrtf(sq * (1.0f / static_cast<float>(kDVal)) + dims::kRmsEps);
            const __nv_bfloat16 y0_b   = __float2bfloat16_rn(g0 * inv_rms * s_ow[d0]);
            const __nv_bfloat16 y1_b   = __float2bfloat16_rn(g1 * inv_rms * s_ow[d1]);

            const std::int64_t out_dim = static_cast<std::int64_t>(H) * kDVal;
            if (out_bf16 != nullptr) {
                *reinterpret_cast<__nv_bfloat162*>(out_bf16 + row * out_dim + h * kDVal + d0) =
                    __halves2bfloat162(y0_b, y1_b);
            }
            if constexpr (OutMxfp8) {
                const float y0 = __bfloat162float(y0_b);
                const float y1 = __bfloat162float(y1_b);
                float amax     = fmaxf(fabsf(y0), fabsf(y1));
                amax           = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax           = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax           = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax           = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));

                float inv_sc          = 0.0f;
                const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(amax, inv_sc);
                const std::uint8_t q0 = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(
                    fminf(fmaxf(y0 * inv_sc, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
                const std::uint8_t q1 = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(
                    fminf(fmaxf(y1 * inv_sc, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
                const std::uint16_t q2 =
                    static_cast<std::uint16_t>(q0) | (static_cast<std::uint16_t>(q1) << 8);
                *reinterpret_cast<std::uint16_t*>(out_mx_codes + row * out_dim + h * kDVal + d0) =
                    q2;
                if ((lane & 15) == 0) {
                    out_mx_scales[row * (out_dim >> 5) + h * 2 + (lane >> 4)] = e8;
                }
            }
        }
    }

    if constexpr (!RecMode) {
        float4* dp = reinterpret_cast<float4*>(rec_st + head_off);
#pragma unroll
        for (int i = 0; i < kVecs; ++i) {
            dp[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1], S_reg[i * 4 + 2],
                                S_reg[i * 4 + 3]);
        }
        for (int lc = tid; lc < kHeadCh; lc += Threads) {
            const std::int32_t gc = gdp_head_ch(lc, h, q_dim, k_dim);
            conv_st[0 * C + gc]   = s_h[0][lc];
            conv_st[1 * C + gc]   = s_h[1][lc];
            conv_st[2 * C + gc]   = s_h[2][lc];
        }
    }
}

// -----------------------------------------------------------------------------
// 4D. 2-Stage Chunked WY-16 Verify-Record + Cluster(4) DSMEM Fused Out-Norm/MXFP8
//     For B == 1, T in [9, 16], !anchor0_in_place on SM >= 9.0.
//     Stage 1: Fused 4-tap conv1d + SiLU + ALL 4 GdpRecords (conv/key/value/gate) + WY prep.
//     Stage 2: Cluster(4) x 128t per head, pure BF16 MMA (no S update needed in !anchor0 mode!)
//              + DSMEM cross-CTA RMSNorm & block-32 MXFP8 reduction (zero ws.gdp_core traffic!).
// -----------------------------------------------------------------------------
template <bool Batched>
__global__ __launch_bounds__(256, 2) void gdp_wy16_prep_record_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_pool, const float* __restrict__ g,
    const float* __restrict__ beta, std::int32_t layer, const GdpStepControl* __restrict__ ctrl,
    const std::int32_t* __restrict__ active_slots, GdpRecords records, std::int32_t c_len,
    std::int32_t H, GdpChunkWorkspace ws) {
    const int h      = static_cast<int>(blockIdx.x);
    const bool valid = (h < H);
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;  // 0..7
    const int lane   = tid & 31;
    const int gid    = lane >> 2;
    const int tg     = lane & 3;

    const std::int32_t q_dim = H * kDKey;
    const std::int32_t k_dim = H * kNH * kDKey;
    const std::int32_t v_dim = H * kNH * kDVal;
    const std::int32_t C     = q_dim + k_dim + v_dim;
    const std::int32_t ld    = C + H * kDVal;

    // Preload immutable conv_w ahead of uniform pdl_wait() (asm volatile prevents sinking!).
    float4 w4[4];
    float4 vw0{}, vw1{};
    std::int32_t my_c_off = 0;
    if (valid) {
        if (warp < 3) {
            my_c_off = q_dim + h * (kNH * kDKey) + warp * kDKey + lane * 4;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                w4[s] = gdp_ld_const_f4(conv_w + static_cast<std::int64_t>(my_c_off + s) * 4);
            }
        } else if (warp < 6) {
            my_c_off = q_dim + k_dim + h * (kNH * kDVal) + (warp - 3) * kDVal + lane * 2;
            vw0      = gdp_ld_const_f4(conv_w + static_cast<std::int64_t>(my_c_off + 0) * 4);
            vw1      = gdp_ld_const_f4(conv_w + static_cast<std::int64_t>(my_c_off + 1) * 4);
        } else if (warp == 6) {
            my_c_off = h * kDKey + lane * 4;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                w4[s] = gdp_ld_const_f4(conv_w + static_cast<std::int64_t>(my_c_off + s) * 4);
            }
        }
    }

    pdl_wait();
    pdl_trigger();
    if (!valid) return;

    const std::int32_t slot =
        Batched ? pdl_coherent(active_slots)[0] : pdl_coherent(ctrl)->source_slot;
    if (slot < 0) return;

    const int L                        = c_len * kNH;
    const std::size_t conv_layer_elems = static_cast<std::size_t>(kHist) * C;
    const std::size_t conv_slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * conv_layer_elems;
    const __nv_bfloat16* conv_state_in = pdl_coherent(conv_pool) +
                                         static_cast<std::size_t>(slot) * conv_slot_elems +
                                         static_cast<std::size_t>(layer) * conv_layer_elems;
    const __nv_bfloat16* qg    = pdl_coherent(qkv_gate);
    const float* g_in          = pdl_coherent(g);
    const float* beta_in       = pdl_coherent(beta);
    const std::size_t rec_col0 = static_cast<std::size_t>(layer) * kMaxW;
    const std::size_t hc       = static_cast<std::size_t>(h);

    __shared__ alignas(16) __nv_bfloat16 sK[kGdpChunkL][kDKey];
    __shared__ alignas(16) __nv_bfloat16 sT_bf[kGdpChunkL][kPad48];
    __shared__ alignas(16) float sA_diag[3][16][17];
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 V_T[kDVal][kPad48];
            alignas(16) __nv_bfloat16 Q[kGdpChunkT][kDKey];
        } vq;
        alignas(16) __nv_bfloat16 B_T[kDKey][kPad48];
    } u;
    __shared__ float sG[kGdpChunkT];
    __shared__ float sExpG[kGdpChunkT];
    __shared__ alignas(16) float sExpDiff[kGdpChunkT][kGdpChunkT + 1];
    __shared__ float sB[kGdpChunkL];
    __shared__ float sBG[kGdpChunkL];
    __shared__ std::uint8_t sTokOfJ[kGdpChunkL];

    for (int i = tid; i < (kGdpChunkL * kPad48) / 8; i += 256) {
        reinterpret_cast<uint4*>(&sT_bf[0][0])[i] = make_uint4(0u, 0u, 0u, 0u);
    }

    // 1. Single-pass 8-warp parallel K(0..2) + V(3..5) + Q(6) + G/beta(7) with 2-deep qg prefetch!
    if (warp < 3) {
        const int u_idx = warp;
        const int col   = lane * 4;
        float h0[4], h1[4], h2[4];
        load_conv_bf16x4(qg, conv_state_in, -3, my_c_off, C, ld, h0);
        load_conv_bf16x4(qg, conv_state_in, -2, my_c_off, C, ld, h1);
        load_conv_bf16x4(qg, conv_state_in, -1, my_c_off, C, ld, h2);
        auto ld_u2 = [&](int tok) -> uint2 {
            return *reinterpret_cast<const uint2*>(qg + static_cast<std::int64_t>(tok) * ld + my_c_off);
        };
        uint2 pf0 = (0 < c_len) ? ld_u2(0) : make_uint2(0u, 0u);
        uint2 pf1 = (1 < c_len) ? ld_u2(1) : make_uint2(0u, 0u);
        for (int tok = 0; tok < kGdpChunkT; ++tok) {
            const int i = tok * kNH + u_idx;
            if (tok < c_len) {
                const uint2 raw_x = pf0;
                pf0               = pf1;
                if (tok + 2 < c_len) pf1 = ld_u2(tok + 2);
                if (records.conv != nullptr) {
                    *reinterpret_cast<uint2*>(records.conv + (rec_col0 + tok) * C + my_c_off) = raw_x;
                }
                float x[4], kv[4];
                gdp_u2_to_f4(raw_x, x);
                __nv_bfloat16 kb[4];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float y = fmaf(w4[s].x, h0[s],
                                         fmaf(w4[s].y, h1[s], fmaf(w4[s].z, h2[s], w4[s].w * x[s])));
                    kb[s] = __float2bfloat16_rn(silu_f32(y));
                    kv[s] = __bfloat162float(kb[s]);
                    h0[s] = h1[s];
                    h1[s] = h2[s];
                    h2[s] = x[s];
                }
                if (records.key != nullptr) {
                    *reinterpret_cast<uint2*>(records.key + (rec_col0 + tok) * k_dim +
                                              h * (kNH * kDKey) + u_idx * kDKey + col) =
                        *reinterpret_cast<const uint2*>(kb);
                }
                const float sq =
                    warp_sum(kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3]);
                const float inv = rsqrtf(sq + kL2Eps);
                *reinterpret_cast<__nv_bfloat162*>(&sK[i][bf_swiz128(i, col)]) =
                    __floats2bfloat162_rn(kv[0] * inv, kv[1] * inv);
                *reinterpret_cast<__nv_bfloat162*>(&sK[i][bf_swiz128(i, col + 2)]) =
                    __floats2bfloat162_rn(kv[2] * inv, kv[3] * inv);
            } else {
                *reinterpret_cast<uint2*>(&sK[i][bf_swiz128(i, col)]) = make_uint2(0u, 0u);
            }
        }
    } else if (warp < 6) {
        const int u_idx = warp - 3;
        const int d0    = lane * 2;
        float h0[2], h1[2], h2[2];
        load_conv_bf16x2(qg, conv_state_in, -3, my_c_off, C, ld, h0);
        load_conv_bf16x2(qg, conv_state_in, -2, my_c_off, C, ld, h1);
        load_conv_bf16x2(qg, conv_state_in, -1, my_c_off, C, ld, h2);
        auto ld_u1 = [&](int tok) -> std::uint32_t {
            return *reinterpret_cast<const std::uint32_t*>(
                qg + static_cast<std::int64_t>(tok) * ld + my_c_off);
        };
        std::uint32_t pf0 = (0 < c_len) ? ld_u1(0) : 0u;
        std::uint32_t pf1 = (1 < c_len) ? ld_u1(1) : 0u;
        for (int tok = 0; tok < kGdpChunkT; ++tok) {
            const int j = tok * kNH + u_idx;
            if (tok < c_len) {
                const std::uint32_t raw_b = pf0;
                pf0                       = pf1;
                if (tok + 2 < c_len) pf1 = ld_u1(tok + 2);
                const __nv_bfloat162 raw_x = *reinterpret_cast<const __nv_bfloat162*>(&raw_b);
                if (records.conv != nullptr) {
                    *reinterpret_cast<__nv_bfloat162*>(records.conv + (rec_col0 + tok) * C + my_c_off) =
                        raw_x;
                }
                const float2 xf  = __bfloat1622float2(raw_x);
                const float y0   = fmaf(vw0.x, h0[0], fmaf(vw0.y, h1[0], fmaf(vw0.z, h2[0], vw0.w * xf.x)));
                const float y1   = fmaf(vw1.x, h0[1], fmaf(vw1.y, h1[1], fmaf(vw1.z, h2[1], vw1.w * xf.y)));
                const __nv_bfloat162 vb = __floats2bfloat162_rn(silu_f32(y0), silu_f32(y1));
                if (records.value != nullptr) {
                    *reinterpret_cast<__nv_bfloat162*>(records.value + (rec_col0 + tok) * v_dim +
                                                       h * (kNH * kDVal) + u_idx * kDVal + d0) = vb;
                }
                const float2 vf  = __bfloat1622float2(vb);
                h0[0] = h1[0]; h1[0] = h2[0]; h2[0] = xf.x;
                h0[1] = h1[1]; h1[1] = h2[1]; h2[1] = xf.y;
                const float bj =
                    beta_in[static_cast<std::int64_t>(tok) * (H * kNH) + h * kNH + u_idx];
                u.vq.V_T[d0 + 0][j] = __float2bfloat16_rn(bj * vf.x);
                u.vq.V_T[d0 + 1][j] = __float2bfloat16_rn(bj * vf.y);
            } else {
                u.vq.V_T[d0 + 0][j] = __float2bfloat16_rn(0.0f);
                u.vq.V_T[d0 + 1][j] = __float2bfloat16_rn(0.0f);
            }
        }
    } else if (warp == 6) {
        const int col = lane * 4;
        float h0[4], h1[4], h2[4];
        load_conv_bf16x4(qg, conv_state_in, -3, my_c_off, C, ld, h0);
        load_conv_bf16x4(qg, conv_state_in, -2, my_c_off, C, ld, h1);
        load_conv_bf16x4(qg, conv_state_in, -1, my_c_off, C, ld, h2);
        auto ld_u2 = [&](int tok) -> uint2 {
            return *reinterpret_cast<const uint2*>(qg + static_cast<std::int64_t>(tok) * ld + my_c_off);
        };
        uint2 pf0 = (0 < c_len) ? ld_u2(0) : make_uint2(0u, 0u);
        uint2 pf1 = (1 < c_len) ? ld_u2(1) : make_uint2(0u, 0u);
        for (int tok = 0; tok < kGdpChunkT; ++tok) {
            if (tok < c_len) {
                const uint2 raw_x = pf0;
                pf0               = pf1;
                if (tok + 2 < c_len) pf1 = ld_u2(tok + 2);
                if (records.conv != nullptr) {
                    *reinterpret_cast<uint2*>(records.conv + (rec_col0 + tok) * C + my_c_off) = raw_x;
                }
                float x[4], qv[4];
                gdp_u2_to_f4(raw_x, x);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float y = fmaf(w4[s].x, h0[s],
                                         fmaf(w4[s].y, h1[s], fmaf(w4[s].z, h2[s], w4[s].w * x[s])));
                    qv[s] = __bfloat162float(__float2bfloat16_rn(silu_f32(y)));
                    h0[s] = h1[s];
                    h1[s] = h2[s];
                    h2[s] = x[s];
                }
                const float sq =
                    warp_sum(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3]);
                const float inv = rsqrtf(sq + kL2Eps);
                *reinterpret_cast<__nv_bfloat162*>(&u.vq.Q[tok][bf_swiz128(tok, col)]) =
                    __floats2bfloat162_rn(qv[0] * inv, qv[1] * inv);
                *reinterpret_cast<__nv_bfloat162*>(&u.vq.Q[tok][bf_swiz128(tok, col + 2)]) =
                    __floats2bfloat162_rn(qv[2] * inv, qv[3] * inv);
            } else {
                *reinterpret_cast<uint2*>(&u.vq.Q[tok][bf_swiz128(tok, col)]) = make_uint2(0u, 0u);
            }
        }
    } else {
        const float g_raw = (lane < c_len) ? g_in[static_cast<std::int64_t>(lane) * H + h] : 0.0f;
        if (lane < c_len && records.gate != nullptr) {
            float* rg       = records.gate + ((rec_col0 + lane) * H + h) * 4;
            const float* b3 = beta_in + static_cast<std::int64_t>(lane) * (H * kNH) + h * kNH;
            rg[0]           = g_raw;
            rg[1]           = b3[0];
            rg[2]           = b3[1];
            rg[3]           = b3[2];
        }
        float gv = g_raw;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const float n = __shfl_up_sync(0xffffffffu, gv, off);
            if (lane >= off && lane < 16) gv += n;
        }
        if (lane < kGdpChunkT) {
            sG[lane]    = gv;
            sExpG[lane] = __expf(gv);
        }
        __syncwarp();
        {
            const int c_l   = lane & 15;
            const int r_p   = lane >> 4;
            const float g_c = sG[c_l];
#pragma unroll
            for (int r0 = 0; r0 < kGdpChunkT; r0 += 2) {
                const int r      = r0 + r_p;
                sExpDiff[r][c_l] = (r >= c_l) ? __expf(sG[r] - g_c) : 0.0f;
            }
        }
        for (int i = lane; i < kGdpChunkL; i += 32) {
            const int tok = i / kNH;
            sTokOfJ[i]    = static_cast<std::uint8_t>(tok);
            const float b =
                (i < L) ? beta_in[static_cast<std::int64_t>(tok) * (H * kNH) + h * kNH + (i - tok * kNH)]
                        : 0.0f;
            sB[i]         = b;
            sBG[i]        = b * sExpG[tok];
        }
    }
    __syncthreads();

    // 2. Write pre-scaled ws.Q[16][128] = Q * exp(G_tok) coalesced across all 256 threads!
    {
        __nv_bfloat16* q_dst     = ws.Q + hc * (kGdpChunkT * kDKey);
        const int qt             = tid >> 4;
        const int qcol           = (tid & 15) * 8;
        const float eg           = (qt < c_len) ? sExpG[qt] : 0.0f;
        const uint4 qraw         = *reinterpret_cast<const uint4*>(&u.vq.Q[qt][bf_swiz128(qt, qcol)]);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qraw);
        __nv_bfloat162 qo[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(qp[i]);
            qo[i]          = __floats2bfloat162_rn(f.x * eg, f.y * eg);
        }
        *reinterpret_cast<uint4*>(q_dst + qt * kDKey + qcol) = *reinterpret_cast<const uint4*>(qo);
    }

    // 3. Combined A (12 tiles) + M (6 tiles) across 8 warps!
    static constexpr int kATiles[12][2] = {
        {0, 0}, {0, 1}, {1, 0}, {1, 1}, {1, 2}, {1, 3},
        {2, 0}, {2, 1}, {2, 2}, {2, 3}, {2, 4}, {2, 5},
    };
    __nv_bfloat16* m_dst = ws.M + hc * (kGdpChunkT * kGdpChunkL);
    for (int ti = warp; ti < 18; ti += 8) {
        if (ti < 12) {
            const int r_base = kATiles[ti][0] * 16;
            const int c_base = kATiles[ti][1] * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            warp_gemm_nt_bf16_swiz128(sK, r_base, sK, c_base, d0, d1, d2, d3, lane);
            const int r0   = r_base + gid;
            const int r1   = r0 + 8;
            const int c0   = c_base + tg * 2;
            const int c1   = c0 + 1;
            const int tr0  = sTokOfJ[r0];
            const int tr1  = sTokOfJ[r1];
            const int tc0  = sTokOfJ[c0];
            const int tc1  = sTokOfJ[c1];
            const float b0 = sB[r0];
            const float b1 = sB[r1];
            const float v0 = (c0 < r0 && r0 < L) ? (b0 * sExpDiff[tr0][tc0] * d0) : 0.0f;
            const float v1 = (c1 < r0 && r0 < L) ? (b0 * sExpDiff[tr0][tc1] * d1) : 0.0f;
            const float v2 = (c0 < r1 && r1 < L) ? (b1 * sExpDiff[tr1][tc0] * d2) : 0.0f;
            const float v3 = (c1 < r1 && r1 < L) ? (b1 * sExpDiff[tr1][tc1] * d3) : 0.0f;
            if ((c_base >> 4) == kATiles[ti][0]) {
                const int blk                 = kATiles[ti][0];
                const int lc0                 = c0 - r_base;
                sA_diag[blk][gid][lc0]        = v0;
                sA_diag[blk][gid][lc0 + 1]    = v1;
                sA_diag[blk][gid + 8][lc0]    = v2;
                sA_diag[blk][gid + 8][lc0 + 1] = v3;
            }
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0][c0]) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r1][c0]) = __floats2bfloat162_rn(v2, v3);
        } else {
            const int c_base = (ti - 12) * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            warp_gemm_nt_bf16_swiz128(u.vq.Q, 0, sK, c_base, d0, d1, d2, d3, lane);
            const int ta   = gid;
            const int tb   = gid + 8;
            const int j0   = c_base + tg * 2;
            const int j1   = j0 + 1;
            const int tj0  = sTokOfJ[j0];
            const int tj1  = sTokOfJ[j1];
            const float m0 = (j0 <= ta * kNH + 2 && ta < c_len) ? (sExpDiff[ta][tj0] * d0) : 0.0f;
            const float m1 = (j1 <= ta * kNH + 2 && ta < c_len) ? (sExpDiff[ta][tj1] * d1) : 0.0f;
            const float m2 = (j0 <= tb * kNH + 2 && tb < c_len) ? (sExpDiff[tb][tj0] * d2) : 0.0f;
            const float m3 = (j1 <= tb * kNH + 2 && tb < c_len) ? (sExpDiff[tb][tj1] * d3) : 0.0f;
            gdp_st_mma16x8_u4(m_dst + ta * kGdpChunkL + c_base, m_dst + tb * kGdpChunkL + c_base,
                              m0, m1, m2, m3, tg);
        }
    }
    __syncthreads();

    // 4A. Exact FP32 6-warp unrolled 8x8 Block-Schur diagonal 16x16 inversions (0 stack, 0 spills!).
    if (warp < 6) {
        const int blk = warp >> 1;
        const int sub = (warp & 1) * 8;
        if (lane < 8) {
            const float c0 = (lane == 0) ? 1.0f : 0.0f;
            const float c1 = (lane == 1) ? 1.0f : ((lane < 1) ? -sA_diag[blk][sub + 1][sub + 0] : 0.0f);
            const float c2 = (lane == 2)
                                 ? 1.0f
                                 : ((lane < 2) ? -(sA_diag[blk][sub + 2][sub + 0] * c0 +
                                                   sA_diag[blk][sub + 2][sub + 1] * c1)
                                               : 0.0f);
            const float c3 = (lane == 3)
                                 ? 1.0f
                                 : ((lane < 3) ? -(sA_diag[blk][sub + 3][sub + 0] * c0 +
                                                   sA_diag[blk][sub + 3][sub + 1] * c1 +
                                                   sA_diag[blk][sub + 3][sub + 2] * c2)
                                               : 0.0f);
            const float c4 = (lane == 4)
                                 ? 1.0f
                                 : ((lane < 4) ? -(sA_diag[blk][sub + 4][sub + 0] * c0 +
                                                   sA_diag[blk][sub + 4][sub + 1] * c1 +
                                                   sA_diag[blk][sub + 4][sub + 2] * c2 +
                                                   sA_diag[blk][sub + 4][sub + 3] * c3)
                                               : 0.0f);
            const float c5 = (lane == 5)
                                 ? 1.0f
                                 : ((lane < 5) ? -(sA_diag[blk][sub + 5][sub + 0] * c0 +
                                                   sA_diag[blk][sub + 5][sub + 1] * c1 +
                                                   sA_diag[blk][sub + 5][sub + 2] * c2 +
                                                   sA_diag[blk][sub + 5][sub + 3] * c3 +
                                                   sA_diag[blk][sub + 5][sub + 4] * c4)
                                               : 0.0f);
            const float c6 = (lane == 6)
                                 ? 1.0f
                                 : ((lane < 6) ? -(sA_diag[blk][sub + 6][sub + 0] * c0 +
                                                   sA_diag[blk][sub + 6][sub + 1] * c1 +
                                                   sA_diag[blk][sub + 6][sub + 2] * c2 +
                                                   sA_diag[blk][sub + 6][sub + 3] * c3 +
                                                   sA_diag[blk][sub + 6][sub + 4] * c4 +
                                                   sA_diag[blk][sub + 6][sub + 5] * c5)
                                               : 0.0f);
            const float c7 = (lane == 7)
                                 ? 1.0f
                                 : ((lane < 7) ? -(sA_diag[blk][sub + 7][sub + 0] * c0 +
                                                   sA_diag[blk][sub + 7][sub + 1] * c1 +
                                                   sA_diag[blk][sub + 7][sub + 2] * c2 +
                                                   sA_diag[blk][sub + 7][sub + 3] * c3 +
                                                   sA_diag[blk][sub + 7][sub + 4] * c4 +
                                                   sA_diag[blk][sub + 7][sub + 5] * c5 +
                                                   sA_diag[blk][sub + 7][sub + 6] * c6)
                                               : 0.0f);
            __syncwarp(0xffu);
            const int b0             = blk * 16 + sub;
            sT_bf[b0 + 0][b0 + lane] = __float2bfloat16_rn(c0);
            sT_bf[b0 + 1][b0 + lane] = __float2bfloat16_rn(c1);
            sT_bf[b0 + 2][b0 + lane] = __float2bfloat16_rn(c2);
            sT_bf[b0 + 3][b0 + lane] = __float2bfloat16_rn(c3);
            sT_bf[b0 + 4][b0 + lane] = __float2bfloat16_rn(c4);
            sT_bf[b0 + 5][b0 + lane] = __float2bfloat16_rn(c5);
            sT_bf[b0 + 6][b0 + lane] = __float2bfloat16_rn(c6);
            sT_bf[b0 + 7][b0 + lane] = __float2bfloat16_rn(c7);
            sA_diag[blk][sub + 0][sub + lane] = c0;
            sA_diag[blk][sub + 1][sub + lane] = c1;
            sA_diag[blk][sub + 2][sub + lane] = c2;
            sA_diag[blk][sub + 3][sub + lane] = c3;
            sA_diag[blk][sub + 4][sub + lane] = c4;
            sA_diag[blk][sub + 5][sub + lane] = c5;
            sA_diag[blk][sub + 6][sub + lane] = c6;
            sA_diag[blk][sub + 7][sub + lane] = c7;
        }
    }
    __syncthreads();
    if (warp < 6) {
        const int blk = warp >> 1;
        const int r   = ((warp & 1) << 2) + (lane >> 3);
        const int c   = lane & 7;
        float tmp     = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) tmp = fmaf(sA_diag[blk][8 + r][k], sA_diag[blk][k][c], tmp);
        sA_diag[blk][r][8 + c] = tmp;
    }
    __syncthreads();
    if (warp < 6) {
        const int blk = warp >> 1;
        const int r   = ((warp & 1) << 2) + (lane >> 3);
        const int c   = lane & 7;
        float acc     = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc = fmaf(sA_diag[blk][8 + r][8 + k], sA_diag[blk][k][8 + c], acc);
        sT_bf[blk * 16 + 8 + r][blk * 16 + c] = __float2bfloat16_rn(-acc);
    }
    __syncthreads();

    // 4B. 3-pass off-diagonal 16x16 block inversion via BF16 m16n8k16.
    {
        static constexpr int kP1[6][4] = {
            {16, 16, 16, 0},  {16, 16, 16, 8},
            {32, 32, 32, 16}, {32, 32, 32, 24},
            {32, 32, 32, 0},  {32, 32, 32, 8},
        };
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (warp < 6) {
            warp_gemm_nn_bf16_16x8(&sT_bf[kP1[warp][0]][kP1[warp][1]],
                                   &sT_bf[kP1[warp][2]][kP1[warp][3]], d0, d1, d2, d3, lane);
        }
        __syncthreads();
        if (warp < 6) {
            const int r0 = kP1[warp][2] + gid;
            const int c0 = kP1[warp][3] + tg * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0][c0])     = __floats2bfloat162_rn(-d0, -d1);
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0 + 8][c0]) = __floats2bfloat162_rn(-d2, -d3);
        }
        __syncthreads();
    }
    if (warp < 2) {
        const int c_off = warp * 8;
        const int r0    = 32 + gid;
        const int c0    = c_off + tg * 2;
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sT_bf[r0][c0]));
        const float2 p1 =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sT_bf[r0 + 8][c0]));
        float d0 = p0.x, d1 = p0.y, d2 = p1.x, d3 = p1.y;
        warp_gemm_nn_bf16_16x8(&sT_bf[32][16], &sT_bf[16][c_off], d0, d1, d2, d3, lane);
        *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0][c0])     = __floats2bfloat162_rn(d0, d1);
        *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0 + 8][c0]) = __floats2bfloat162_rn(d2, d3);
    }
    __syncthreads();
    {
        static constexpr int kP3[6][4] = {
            {16, 0,  0,  0},  {16, 0,  0,  8},
            {32, 16, 16, 16}, {32, 16, 16, 24},
            {32, 0,  0,  0},  {32, 0,  0,  8},
        };
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (warp < 6) {
            warp_gemm_nn_bf16_16x8(&sT_bf[kP3[warp][0]][kP3[warp][1]],
                                   &sT_bf[kP3[warp][2]][kP3[warp][3]], d0, d1, d2, d3, lane);
        }
        __syncthreads();
        if (warp < 6) {
            const int r0 = kP3[warp][0] + gid;
            const int c0 = kP3[warp][1] + (kP3[warp][3] & 8) + tg * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0][c0])     = __floats2bfloat162_rn(d0, d1);
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0 + 8][c0]) = __floats2bfloat162_rn(d2, d3);
        }
        __syncthreads();
    }

    // 5. ws.U = sT_bf @ u.vq.V_T^T (24 tiles / 8 warps = 3 tiles/warp!).
    __nv_bfloat16* u_dst = ws.U + hc * (kGdpChunkL * kDVal);
#pragma unroll
    for (int ti = warp; ti < 24; ti += 8) {
        const int r_base = (ti >> 3) * 16;
        const int c_base = (ti & 7) * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        warp_gemm_nt_bf16_pad48(&sT_bf[r_base][0], &u.vq.V_T[c_base][0], kGdpChunkL, d0, d1, d2, d3,
                                lane);
        const int r0 = r_base + gid;
        const int c0 = c_base + tg * 2;
        *reinterpret_cast<__nv_bfloat162*>(u_dst + r0 * kDVal + c0) =
            __floats2bfloat162_rn(d0, d1);
        *reinterpret_cast<__nv_bfloat162*>(u_dst + (r0 + 8) * kDVal + c0) =
            __floats2bfloat162_rn(d2, d3);
    }
    __syncthreads();

    // 6. Build u.B_T[128][48] = (sBG * K)^T (K_T skipped: single-chunk !anchor0 needs no S update).
#pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        const int idx = iter * 256 + tid;
        const int d   = idx / 6;
        const int j0  = (idx - d * 6) * 8;
        __nv_bfloat16 b8[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int j    = j0 + s;
            const float kv = __bfloat162float(sK[j][bf_swiz128(j, d)]);
            b8[s]          = __float2bfloat16_rn(sBG[j] * kv);
        }
        *reinterpret_cast<uint4*>(&u.B_T[d][j0]) = *reinterpret_cast<const uint4*>(b8);
    }
    __syncthreads();

    // 7. ws.W = sT_bf @ u.B_T^T (48 tiles / 8 warps = 6 tiles/warp!).
    __nv_bfloat16* w_dst = ws.W + hc * (kGdpChunkL * kDKey);
#pragma unroll
    for (int ti = warp; ti < 48; ti += 8) {
        const int r_base = (ti >> 4) * 16;
        const int c_base = (ti & 15) * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        warp_gemm_nt_bf16_pad48(&sT_bf[r_base][0], &u.B_T[c_base][0], kGdpChunkL, d0, d1, d2, d3,
                                lane);
        const int r0 = r_base + gid;
        const int c0 = c_base + tg * 2;
        *reinterpret_cast<__nv_bfloat162*>(w_dst + r0 * kDKey + c0) =
            __floats2bfloat162_rn(d0, d1);
        *reinterpret_cast<__nv_bfloat162*>(w_dst + (r0 + 8) * kDKey + c0) =
            __floats2bfloat162_rn(d2, d3);
    }
}

template <bool Batched, bool OutMxfp8>
__global__ __launch_bounds__(256, 2) void gdp_wy16_scan_cluster4_norm_kernel(
    GdpChunkWorkspace ws, const float* __restrict__ rec_pool,
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ o_norm_w,
    std::int32_t layer, const GdpStepControl* __restrict__ ctrl,
    const std::int32_t* __restrict__ active_slots, __nv_bfloat16* __restrict__ out_bf16,
    std::uint8_t* __restrict__ out_mx_codes, std::uint8_t* __restrict__ out_mx_scales,
    std::int32_t c_len, std::int32_t H) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const int hv     = static_cast<int>(blockIdx.x);
    const int h      = hv >> 2;
    const int v_blk  = hv & 3;
    const int v_base = v_blk * 16;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tg   = lane & 3;

    __shared__ alignas(16) __nv_bfloat16 sS[16][kDKey];
    __shared__ alignas(16) __nv_bfloat16 sW[kGdpChunkL][kDKey];
    __shared__ alignas(16) __nv_bfloat16 sQ[kGdpChunkT][kDKey];
    __shared__ alignas(16) __nv_bfloat16 sD_T[16][kPad48];
    __shared__ alignas(16) __nv_bfloat16 sM[kGdpChunkT][kPad48];
    __shared__ alignas(16) __nv_bfloat16 sU[kGdpChunkL][16];
    __shared__ alignas(16) float s_gate[kGdpChunkT][16];
    __shared__ alignas(16) float s_sq_part[kGdpChunkT];
    __shared__ alignas(16) float s_amax_part[kGdpChunkT];
    __shared__ alignas(16) float s_ow[16];

    // Preload immutable o_norm_w[h, v_base..v_base+15] and settled rec_pool state S[16][128]
    // ahead of pdl_wait() (512 float4s / 256t = 2 loads/thread!).
    if (tid < 16) {
        s_ow[tid] = o_norm_w[h * kDVal + v_base + tid];
    }
    const std::int32_t slot =
        Batched ? pdl_load_settled(active_slots) : pdl_load_settled(&ctrl->source_slot);
    if (slot >= 0) {
        const std::size_t layer_elems = static_cast<std::size_t>(H) * kDVal * kDKey;
        const std::size_t slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_elems;
        const float* st_base = rec_pool + static_cast<std::size_t>(slot) * slot_elems +
                               static_cast<std::size_t>(layer) * layer_elems +
                               static_cast<std::size_t>(h) * kDVal * kDKey +
                               static_cast<std::size_t>(v_base) * kDKey;
#pragma unroll
        for (int i = tid; i < 512; i += 256) {
            const int r    = i >> 5;
            const int col  = (i & 31) * 4;
            const float4 f = gdp_ld_settled_stream_f4(st_base + r * kDKey + col);
            const int sw   = bf_swiz128(r, col);
            *reinterpret_cast<__nv_bfloat162*>(&sS[r][sw])     = __floats2bfloat162_rn(f.x, f.y);
            *reinterpret_cast<__nv_bfloat162*>(&sS[r][sw + 2]) = __floats2bfloat162_rn(f.z, f.w);
        }
    }

    pdl_wait();
    pdl_trigger();
    if (slot < 0) return;

    const std::size_t hc       = static_cast<std::size_t>(h);
    const __nv_bfloat16* w_src = pdl_coherent(ws.W) + hc * (kGdpChunkL * kDKey);
    const __nv_bfloat16* u_src = pdl_coherent(ws.U) + hc * (kGdpChunkL * kDVal) + v_base;
    const __nv_bfloat16* q_src = pdl_coherent(ws.Q) + hc * (kGdpChunkT * kDKey);
    const __nv_bfloat16* m_src = pdl_coherent(ws.M) + hc * (kGdpChunkT * kGdpChunkL);

    // 1. Async-load W, U, Q, M across all 256 threads (all L2-resident from Stage 1)!
#pragma unroll
    for (int i = tid; i < kGdpChunkL * 16; i += 256) {
        const int r = i >> 4;
        const int c = (i & 15) * 8;
        gdp_cp_async16(&sW[r][bf_swiz128(r, c)], w_src + r * kDKey + c);
    }
    if (tid < kGdpChunkL * 2) {
        const int r = tid >> 1;
        const int c = (tid & 1) * 8;
        gdp_cp_async16(&sU[r][c], u_src + r * kDVal + c);
    }
    {
        const int r = tid >> 4;
        const int c = (tid & 15) * 8;
        gdp_cp_async16(&sQ[r][bf_swiz128(r, c)], q_src + r * kDKey + c);
    }
    if (tid < kGdpChunkT * 6) {
        const int r = tid / 6;
        const int c = (tid % 6) * 8;
        gdp_cp_async16(&sM[r][c], m_src + r * kGdpChunkL + c);
    }
    gdp_cp_async_commit();
    gdp_cp_async_wait<0>();
    __syncthreads();

    // 2. Exact 1:1 8-warp lockstep: warps 0..5 compute 6 D tiles, warps 6..7 Q_scaled @ S^T!
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (warp < 6) {
        const int r_base = (warp >> 1) * 16;
        const int c_base = (warp & 1) * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        warp_gemm_nt_bf16_swiz128(sW, r_base, sS, c_base, d0, d1, d2, d3, lane);
        const int j0    = r_base + gid;
        const int j1    = j0 + 8;
        const int v0    = c_base + tg * 2;
        const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sU[j0][v0]));
        const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sU[j1][v0]));
        sD_T[v0 + 0][j0] = __float2bfloat16_rn(u0.x - d0);
        sD_T[v0 + 1][j0] = __float2bfloat16_rn(u0.y - d1);
        sD_T[v0 + 0][j1] = __float2bfloat16_rn(u1.x - d2);
        sD_T[v0 + 1][j1] = __float2bfloat16_rn(u1.y - d3);
    } else {
        warp_gemm_nt_bf16_swiz128(sQ, 0, sS, (warp - 6) * 8, o0, o1, o2, o3, lane);
    }
    __syncthreads();

    // 3. Finish O = (Q_scaled @ S^T + M @ D) * kQScale and multiply by silu(z) into s_gate!
    const std::int32_t C    = H * (kDKey + kNH * kDKey + kNH * kDVal);
    const std::int32_t ld   = C + H * kDVal;
    const __nv_bfloat16* qg = pdl_coherent(qkv_gate);
    if (warp >= 6) {
        const int c_base = (warp - 6) * 8;
        warp_gemm_nt_bf16_pad48(&sM[0][0], &sD_T[c_base][0], kGdpChunkL, o0, o1, o2, o3, lane);
        const int ta      = gid;
        const int tb      = gid + 8;
        const int v_local = c_base + tg * 2;
        if (ta < c_len) {
            const __nv_bfloat16* za =
                qg + static_cast<std::int64_t>(ta) * ld + C + h * kDVal + v_base + v_local;
            s_gate[ta][v_local + 0] = __bfloat162float(__float2bfloat16_rn(o0 * kQScale)) *
                                      silu_f32(__bfloat162float(za[0]));
            s_gate[ta][v_local + 1] = __bfloat162float(__float2bfloat16_rn(o1 * kQScale)) *
                                      silu_f32(__bfloat162float(za[1]));
        }
        if (tb < c_len) {
            const __nv_bfloat16* zb =
                qg + static_cast<std::int64_t>(tb) * ld + C + h * kDVal + v_base + v_local;
            s_gate[tb][v_local + 0] = __bfloat162float(__float2bfloat16_rn(o2 * kQScale)) *
                                      silu_f32(__bfloat162float(zb[0]));
            s_gate[tb][v_local + 1] = __bfloat162float(__float2bfloat16_rn(o3 * kQScale)) *
                                      silu_f32(__bfloat162float(zb[1]));
        }
    }
    __syncthreads();

    // 4. Single-pass 256t Cluster(4) DSMEM RMSNorm (+ optional MXFP8 across pair v_blk ^ 1).
    // 256t = 16 tokens x 16 lanes: ALL 16 tokens normed in 1 single divergence-free pass!
    const int t        = tid >> 4;  // 0..15
    const int lane16   = tid & 15;  // 0..15
    const int half_src = lane & 16;
    {
        const float gv = (t < c_len) ? s_gate[t][lane16] : 0.0f;
        float sq       = gv * gv;
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        if (t < c_len && lane16 == 0) s_sq_part[t] = sq;
    }
    gdp_cluster_sync();

    const std::int64_t out_dim = static_cast<std::int64_t>(H) * kDVal;
    {
        float inv_rms = 0.0f;
        if (t < c_len && lane16 == 0) {
            const float sq0 = gdp_dsmem_read_f32(&s_sq_part[t], 0u);
            const float sq1 = gdp_dsmem_read_f32(&s_sq_part[t], 1u);
            const float sq2 = gdp_dsmem_read_f32(&s_sq_part[t], 2u);
            const float sq3 = gdp_dsmem_read_f32(&s_sq_part[t], 3u);
            inv_rms = rsqrtf((sq0 + sq1 + sq2 + sq3) * (1.0f / static_cast<float>(kDVal)) +
                             dims::kRmsEps);
        }
        inv_rms = __shfl_sync(0xffffffffu, inv_rms, half_src);

        float y_f = 0.0f;
        if (t < c_len) {
            const __nv_bfloat16 y_bf = __float2bfloat16_rn(s_gate[t][lane16] * inv_rms * s_ow[lane16]);
            if (out_bf16 != nullptr) {
                out_bf16[static_cast<std::int64_t>(t) * out_dim + h * kDVal + v_base + lane16] = y_bf;
            }
            y_f               = __bfloat162float(y_bf);
            s_gate[t][lane16] = y_f;
        }
        if constexpr (OutMxfp8) {
            float amax = fabsf(y_f);
            amax       = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax       = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax       = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax       = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            if (t < c_len && lane16 == 0) s_amax_part[t] = amax;
        }
    }

    if constexpr (OutMxfp8) {
        gdp_cluster_sync();
        float inv_sc    = 0.0f;
        std::uint8_t e8 = 0;
        if (t < c_len && lane16 == 0) {
            const float a_self = s_amax_part[t];
            const float a_peer =
                gdp_dsmem_read_f32(&s_amax_part[t], static_cast<std::uint32_t>(v_blk ^ 1));
            e8 = mx::amax_to_ue8m0_e4m3(fmaxf(a_self, a_peer), inv_sc);
            if ((v_blk & 1) == 0) {
                out_mx_scales[static_cast<std::int64_t>(t) * (out_dim >> 5) + h * 2 + (v_blk >> 1)] =
                    e8;
            }
        }
        inv_sc = __shfl_sync(0xffffffffu, inv_sc, half_src);
        if (t < c_len) {
            const std::uint8_t q = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(
                fminf(fmaxf(s_gate[t][lane16] * inv_sc, -448.0f), 448.0f), __NV_SATFINITE,
                __NV_E4M3));
            out_mx_codes[static_cast<std::int64_t>(t) * out_dim + h * kDVal + v_base + lane16] = q;
        }
    }
    gdp_cluster_sync();
#else
    (void)ws; (void)rec_pool; (void)qkv_gate; (void)o_norm_w; (void)layer; (void)ctrl;
    (void)active_slots; (void)out_bf16; (void)out_mx_codes; (void)out_mx_scales; (void)c_len;
    (void)H;
#endif
}

// -----------------------------------------------------------------------------
// 5. Fused 1-Launch Speculative Fold: replay [0, commit) (or [1, commit) when InPlaceAnchor0)
//    for BOTH recurrent state and conv state across ALL 32 layers in a single launch!
//    8 CTAs (128t = 4 warps = 8 v-rows x 16 k-lanes, S_reg[8] = 40 regs -> 100% SM occupancy!)
//    per (head, layer, batch):
//      - Warps 0..2 L2-normalize all 3 keys in parallel into 0-bank-conflict s_k[3][160],
//        warp 3 loads V[0..2] + gate.
//      - O(1) conv-state fold (vb==0, tid < 88): jumps directly to final 3 rows (zero dead reads!).
//      - st.global.cs.v4.f32 state stores saturate GB10 LPDDR5X (~214 GB/s) without L2 pollution!
// -----------------------------------------------------------------------------
template <bool Batched, bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(128) void gdp_fold_fused_kernel(
    float* __restrict__ rec_pool, __nv_bfloat16* __restrict__ conv_pool, GdpRecords records,
    const GdpStepControl* __restrict__ ctrl, const std::int32_t* __restrict__ active_slots,
    const std::int32_t* __restrict__ dst_slots, const std::int32_t* __restrict__ commit_counts,
    std::int32_t B, std::int32_t H, std::int32_t max_w) {
    const int hv    = static_cast<int>(blockIdx.x);
    const int h     = hv >> 3;
    const int vb    = hv & 7;  // 8 CTAs/head x 8 v-rows/CTA = 64 v-rows!
    const int lb    = static_cast<int>(blockIdx.y);
    const int b     = lb / gdp_dims::kLayers;
    const int layer = lb % gdp_dims::kLayers;
    if (h >= H || b >= B) return;

    const std::int32_t src_slot = Batched ? active_slots[b] : ctrl->source_slot;
    const std::int32_t dst_slot =
        Batched ? (dst_slots ? dst_slots[b] : src_slot) : ctrl->destination_slot;
    if (src_slot < 0 || dst_slot < 0) return;
    std::int32_t commit = Batched ? commit_counts[b] : ctrl->commit;
    if (commit < 0) commit = 0;
    if (commit > max_w) commit = max_w;
    constexpr std::int32_t kStartT = InPlaceAnchor0 ? 1 : 0;
    const std::int32_t n_steps     = commit - kStartT;
    if (n_steps <= 0 && src_slot == dst_slot) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;  // 0..3
    const int lane   = tid & 31;
    const int v_row  = vb * 8 + warp * 2 + (lane >> 4);
    const int k_lane = lane & 15;  // 0..15 -> 8 floats/thread

    const std::size_t rec_layer_elems = static_cast<std::size_t>(H) * kDVal * kDKey;
    const std::size_t rec_slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * rec_layer_elems;
    const std::size_t head_off        = static_cast<std::size_t>(h) * kDVal * kDKey +
                                        static_cast<std::size_t>(v_row) * kDKey + k_lane * 8;

    const float* src = rec_pool + static_cast<std::size_t>(src_slot) * rec_slot_elems +
                       static_cast<std::size_t>(layer) * rec_layer_elems + head_off;
    float* dst = rec_pool + static_cast<std::size_t>(dst_slot) * rec_slot_elems +
                 static_cast<std::size_t>(layer) * rec_layer_elems + head_off;

    const float4* sp = reinterpret_cast<const float4*>(src);
    const float4 f0  = gdp_ld_stream_f4(sp + 0);
    const float4 f1  = gdp_ld_stream_f4(sp + 1);
    float S_reg[8]   = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};

    const std::int32_t q_dim = H * kDKey;
    const std::int32_t k_dim = H * kNH * kDKey;
    const std::int32_t v_dim = H * kNH * kDVal;
    const std::int32_t C     = q_dim + k_dim + v_dim;

    __shared__ alignas(16) float s_k[kNH][160];  // 16 groups x 10 floats -> 0-conflict float2 reads!
    __shared__ alignas(16) float s_v[kNH][kDVal];
    __shared__ float s_rg[4];

    const std::size_t base_col = (static_cast<std::size_t>(b) * gdp_dims::kLayers + layer) * kMaxW;
    for (std::int32_t t = kStartT; t < commit; ++t) {
        const std::size_t col    = base_col + t;
        const __nv_bfloat16* k_p = records.key + col * k_dim + h * (kNH * kDKey);
        const __nv_bfloat16* v_p = records.value + col * v_dim + h * (kNH * kDVal);
        const float* rg          = records.gate + (col * H + h) * 4;

        if (warp < kNH) {
            const uint2 raw          = *reinterpret_cast<const uint2*>(k_p + warp * kDKey + lane * 4);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 fa          = __bfloat1622float2(p2[0]);
            const float2 fb          = __bfloat1622float2(p2[1]);
            const float inv          = rsqrtf(warp_sum(gdp_sq4_f32(fa.x, fa.y, fb.x, fb.y)) + kL2Eps);
            const int dst_off        = (lane >> 1) * 10 + (lane & 1) * 4;
            *reinterpret_cast<float2*>(&s_k[warp][dst_off + 0]) = make_float2(fa.x * inv, fa.y * inv);
            *reinterpret_cast<float2*>(&s_k[warp][dst_off + 2]) = make_float2(fb.x * inv, fb.y * inv);
        } else {
#pragma unroll
            for (int u = 0; u < kNH; ++u) {
                const __nv_bfloat162 v2 =
                    *reinterpret_cast<const __nv_bfloat162*>(v_p + u * kDVal + lane * 2);
                const float2 vf      = __bfloat1622float2(v2);
                s_v[u][lane * 2 + 0] = vf.x;
                s_v[u][lane * 2 + 1] = vf.y;
            }
            if (lane < 4) s_rg[lane] = rg[lane];
        }
        __syncthreads();

        const float decay = __expf(s_rg[0]);
#pragma unroll
        for (int j = 0; j < 8; ++j) S_reg[j] *= decay;

        const int ko = k_lane * 10;
#pragma unroll
        for (int u = 0; u < kNH; ++u) {
            const float v_val = s_v[u][v_row];
            const float2 ka   = *reinterpret_cast<const float2*>(&s_k[u][ko + 0]);
            const float2 kb   = *reinterpret_cast<const float2*>(&s_k[u][ko + 2]);
            const float2 kc   = *reinterpret_cast<const float2*>(&s_k[u][ko + 4]);
            const float2 kd   = *reinterpret_cast<const float2*>(&s_k[u][ko + 6]);
            float dot         = gdp_dot8_f32(S_reg[0], S_reg[1], S_reg[2], S_reg[3], S_reg[4],
                                             S_reg[5], S_reg[6], S_reg[7], ka.x, ka.y, kb.x, kb.y,
                                             kc.x, kc.y, kd.x, kd.y);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);

            const float delta = s_rg[1 + u] * (v_val - dot);
            S_reg[0]          = fmaf(delta, ka.x, S_reg[0]);
            S_reg[1]          = fmaf(delta, ka.y, S_reg[1]);
            S_reg[2]          = fmaf(delta, kb.x, S_reg[2]);
            S_reg[3]          = fmaf(delta, kb.y, S_reg[3]);
            S_reg[4]          = fmaf(delta, kc.x, S_reg[4]);
            S_reg[5]          = fmaf(delta, kc.y, S_reg[5]);
            S_reg[6]          = fmaf(delta, kd.x, S_reg[6]);
            S_reg[7]          = fmaf(delta, kd.y, S_reg[7]);
        }
        if (t + 1 < commit) __syncthreads();
    }

    float4* dp = reinterpret_cast<float4*>(dst);
    gdp_st_stream_f4(dp + 0, make_float4(S_reg[0], S_reg[1], S_reg[2], S_reg[3]));
    gdp_st_stream_f4(dp + 1, make_float4(S_reg[4], S_reg[5], S_reg[6], S_reg[7]));

    // O(1) fused conv-state fold: head h owns 704 channels = 88 uint4 chunks, handled by vb == 0!
    if (vb == 0 && tid < 88) {
        std::int32_t c_base;
        if (tid < 16) {
            c_base = h * kDKey + tid * 8;
        } else if (tid < 64) {
            c_base = q_dim + h * (kNH * kDKey) + (tid - 16) * 8;
        } else {
            c_base = q_dim + k_dim + h * (kNH * kDVal) + (tid - 64) * 8;
        }
        const std::size_t conv_layer_elems = static_cast<std::size_t>(kHist) * C;
        const std::size_t conv_slot_elems =
            static_cast<std::size_t>(gdp_dims::kLayers) * conv_layer_elems;
        const __nv_bfloat16* c_src = conv_pool + static_cast<std::size_t>(src_slot) * conv_slot_elems +
                                     static_cast<std::size_t>(layer) * conv_layer_elems;
        __nv_bfloat16* c_dst = conv_pool + static_cast<std::size_t>(dst_slot) * conv_slot_elems +
                               static_cast<std::size_t>(layer) * conv_layer_elems;

        uint4 h0, h1, h2;
        if (n_steps >= 3) {
            h0 = *reinterpret_cast<const uint4*>(records.conv + (base_col + commit - 3) * C + c_base);
            h1 = *reinterpret_cast<const uint4*>(records.conv + (base_col + commit - 2) * C + c_base);
            h2 = *reinterpret_cast<const uint4*>(records.conv + (base_col + commit - 1) * C + c_base);
        } else if (n_steps == 2) {
            h0 = *reinterpret_cast<const uint4*>(c_src + 2 * C + c_base);
            h1 = *reinterpret_cast<const uint4*>(records.conv + (base_col + commit - 2) * C + c_base);
            h2 = *reinterpret_cast<const uint4*>(records.conv + (base_col + commit - 1) * C + c_base);
        } else if (n_steps == 1) {
            h0 = *reinterpret_cast<const uint4*>(c_src + 1 * C + c_base);
            h1 = *reinterpret_cast<const uint4*>(c_src + 2 * C + c_base);
            h2 = *reinterpret_cast<const uint4*>(records.conv + (base_col + commit - 1) * C + c_base);
        } else {
            h0 = *reinterpret_cast<const uint4*>(c_src + 0 * C + c_base);
            h1 = *reinterpret_cast<const uint4*>(c_src + 1 * C + c_base);
            h2 = *reinterpret_cast<const uint4*>(c_src + 2 * C + c_base);
        }
        *reinterpret_cast<uint4*>(c_dst + 0 * C + c_base) = h0;
        *reinterpret_cast<uint4*>(c_dst + 1 * C + c_base) = h1;
        *reinterpret_cast<uint4*>(c_dst + 2 * C + c_base) = h2;
    }
}

// Fused 1-Launch 128t Tree Fold: replays accepted path `commit->path[0 .. count-1]` (or
// `[1 .. count-1]` when InPlaceAnchor0) for BOTH FP32 recurrent state and BF16 conv state across
// all 32 layers in a single launch (0-ULP bit-exact mirror of gdp_fold_fused_kernel!).
template <bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(128) void gdp_tree_fold_fused_kernel(
    float* __restrict__ rec_pool, __nv_bfloat16* __restrict__ conv_pool, GdpRecords records,
    const SpecTreeCommit* __restrict__ commit, const GdpStepControl* __restrict__ ctrl,
    std::int32_t H) {
    const int hv    = static_cast<int>(blockIdx.x);
    const int h     = hv >> 3;
    const int vb    = hv & 7;
    const int layer = static_cast<int>(blockIdx.y);
    if (h >= H || layer >= gdp_dims::kLayers) return;

    const SpecTreeCommit cm     = *commit;
    const std::int32_t src_slot = ctrl ? ctrl->source_slot : cm.active_slot;
    const std::int32_t dst_slot = ctrl ? ctrl->destination_slot : cm.active_slot;
    if (src_slot < 0 || dst_slot < 0) return;

    const std::int32_t count          = min(max(cm.count, 0), kSpecTreeMaxDepth);
    constexpr std::int32_t kStartStep = InPlaceAnchor0 ? 1 : 0;
    const std::int32_t n_steps        = count - kStartStep;
    if (n_steps <= 0 && src_slot == dst_slot) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int v_row  = vb * 8 + warp * 2 + (lane >> 4);
    const int k_lane = lane & 15;

    const std::size_t rec_layer_elems = static_cast<std::size_t>(H) * kDVal * kDKey;
    const std::size_t rec_slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * rec_layer_elems;
    const std::size_t head_off        = static_cast<std::size_t>(h) * kDVal * kDKey +
                                        static_cast<std::size_t>(v_row) * kDKey + k_lane * 8;

    const float* src = rec_pool + static_cast<std::size_t>(src_slot) * rec_slot_elems +
                       static_cast<std::size_t>(layer) * rec_layer_elems + head_off;
    float* dst = rec_pool + static_cast<std::size_t>(dst_slot) * rec_slot_elems +
                 static_cast<std::size_t>(layer) * rec_layer_elems + head_off;

    const float4* sp = reinterpret_cast<const float4*>(src);
    const float4 f0  = gdp_ld_stream_f4(sp + 0);
    const float4 f1  = gdp_ld_stream_f4(sp + 1);
    float S_reg[8]   = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};

    const std::int32_t q_dim = H * kDKey;
    const std::int32_t k_dim = H * kNH * kDKey;
    const std::int32_t v_dim = H * kNH * kDVal;
    const std::int32_t C     = q_dim + k_dim + v_dim;

    __shared__ alignas(16) float s_k[kNH][160];
    __shared__ alignas(16) float s_v[kNH][kDVal];
    __shared__ float s_rg[4];

    const std::size_t base_col = static_cast<std::size_t>(layer) * kMaxW;
    for (std::int32_t step = kStartStep; step < count; ++step) {
        const std::int32_t node = cm.path[step];
        if (node < 0 || node >= kMaxW) continue;
        const std::size_t col    = base_col + static_cast<std::size_t>(node);
        const __nv_bfloat16* k_p = records.key + col * k_dim + h * (kNH * kDKey);
        const __nv_bfloat16* v_p = records.value + col * v_dim + h * (kNH * kDVal);
        const float* rg          = records.gate + (col * H + h) * 4;

        if (warp < kNH) {
            const uint2 raw          = *reinterpret_cast<const uint2*>(k_p + warp * kDKey + lane * 4);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 fa          = __bfloat1622float2(p2[0]);
            const float2 fb          = __bfloat1622float2(p2[1]);
            const float inv          = rsqrtf(warp_sum(gdp_sq4_f32(fa.x, fa.y, fb.x, fb.y)) + kL2Eps);
            const int dst_off        = (lane >> 1) * 10 + (lane & 1) * 4;
            *reinterpret_cast<float2*>(&s_k[warp][dst_off + 0]) = make_float2(fa.x * inv, fa.y * inv);
            *reinterpret_cast<float2*>(&s_k[warp][dst_off + 2]) = make_float2(fb.x * inv, fb.y * inv);
        } else {
#pragma unroll
            for (int u = 0; u < kNH; ++u) {
                const __nv_bfloat162 v2 =
                    *reinterpret_cast<const __nv_bfloat162*>(v_p + u * kDVal + lane * 2);
                const float2 vf      = __bfloat1622float2(v2);
                s_v[u][lane * 2 + 0] = vf.x;
                s_v[u][lane * 2 + 1] = vf.y;
            }
            if (lane < 4) s_rg[lane] = rg[lane];
        }
        __syncthreads();

        const float decay = __expf(s_rg[0]);
#pragma unroll
        for (int j = 0; j < 8; ++j) S_reg[j] *= decay;

        const int ko = k_lane * 10;
#pragma unroll
        for (int u = 0; u < kNH; ++u) {
            const float v_val = s_v[u][v_row];
            const float2 ka   = *reinterpret_cast<const float2*>(&s_k[u][ko + 0]);
            const float2 kb   = *reinterpret_cast<const float2*>(&s_k[u][ko + 2]);
            const float2 kc   = *reinterpret_cast<const float2*>(&s_k[u][ko + 4]);
            const float2 kd   = *reinterpret_cast<const float2*>(&s_k[u][ko + 6]);
            float dot         = gdp_dot8_f32(S_reg[0], S_reg[1], S_reg[2], S_reg[3], S_reg[4],
                                             S_reg[5], S_reg[6], S_reg[7], ka.x, ka.y, kb.x, kb.y,
                                             kc.x, kc.y, kd.x, kd.y);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);

            const float delta = s_rg[1 + u] * (v_val - dot);
            S_reg[0]          = fmaf(delta, ka.x, S_reg[0]);
            S_reg[1]          = fmaf(delta, ka.y, S_reg[1]);
            S_reg[2]          = fmaf(delta, kb.x, S_reg[2]);
            S_reg[3]          = fmaf(delta, kb.y, S_reg[3]);
            S_reg[4]          = fmaf(delta, kc.x, S_reg[4]);
            S_reg[5]          = fmaf(delta, kc.y, S_reg[5]);
            S_reg[6]          = fmaf(delta, kd.x, S_reg[6]);
            S_reg[7]          = fmaf(delta, kd.y, S_reg[7]);
        }
        if (step + 1 < count) __syncthreads();
    }

    float4* dp = reinterpret_cast<float4*>(dst);
    gdp_st_stream_f4(dp + 0, make_float4(S_reg[0], S_reg[1], S_reg[2], S_reg[3]));
    gdp_st_stream_f4(dp + 1, make_float4(S_reg[4], S_reg[5], S_reg[6], S_reg[7]));

    // Fused vectorized uint4 conv-state fold: head h owns 704 channels = 88 uint4s (vb == 0).
    if (vb == 0 && tid < 88) {
        std::int32_t c_base;
        if (tid < 16) {
            c_base = h * kDKey + tid * 8;
        } else if (tid < 64) {
            c_base = q_dim + h * (kNH * kDKey) + (tid - 16) * 8;
        } else {
            c_base = q_dim + k_dim + h * (kNH * kDVal) + (tid - 64) * 8;
        }
        const std::size_t conv_layer_elems = static_cast<std::size_t>(kHist) * C;
        const std::size_t conv_slot_elems =
            static_cast<std::size_t>(gdp_dims::kLayers) * conv_layer_elems;
        const __nv_bfloat16* c_src = conv_pool + static_cast<std::size_t>(src_slot) * conv_slot_elems +
                                     static_cast<std::size_t>(layer) * conv_layer_elems;
        __nv_bfloat16* c_dst = conv_pool + static_cast<std::size_t>(dst_slot) * conv_slot_elems +
                               static_cast<std::size_t>(layer) * conv_layer_elems;

        uint4 h0 = *reinterpret_cast<const uint4*>(c_src + 0 * C + c_base);
        uint4 h1 = *reinterpret_cast<const uint4*>(c_src + 1 * C + c_base);
        uint4 h2 = *reinterpret_cast<const uint4*>(c_src + 2 * C + c_base);
        for (std::int32_t step = kStartStep; step < count; ++step) {
            const std::int32_t node = cm.path[step];
            if (node < 0 || node >= kMaxW) continue;
            h0 = h1;
            h1 = h2;
            h2 = *reinterpret_cast<const uint4*>(
                records.conv + (base_col + static_cast<std::size_t>(node)) * C + c_base);
        }
        *reinterpret_cast<uint4*>(c_dst + 0 * C + c_base) = h0;
        *reinterpret_cast<uint4*>(c_dst + 1 * C + c_base) = h1;
        *reinterpret_cast<uint4*>(c_dst + 2 * C + c_base) = h2;
    }
}

__global__ void gdp_swap_slots_kernel(GdpStepControl* ctrl) {
    const std::int32_t tmp = ctrl->source_slot;
    ctrl->source_slot      = ctrl->destination_slot;
    ctrl->destination_slot = tmp;
}

// -----------------------------------------------------------------------------
// 6. BF16 Checkpoint Save / Restore across all 32 GDP layers.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void gdp_save_ckpt_kernel(
    const float* __restrict__ rec_f32, __nv_bfloat16* __restrict__ rec_bf16,
    std::size_t rec_elems, const __nv_bfloat16* __restrict__ conv_src,
    __nv_bfloat16* __restrict__ conv_dst, std::size_t conv_elems) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < rec_elems; i += stride) {
        rec_bf16[i] = __float2bfloat16_rn(rec_f32[i]);
    }
    for (std::size_t i = idx; i < conv_elems; i += stride) {
        conv_dst[i] = conv_src[i];
    }
}

__global__ __launch_bounds__(256) void gdp_restore_ckpt_kernel(
    const __nv_bfloat16* __restrict__ rec_bf16, float* __restrict__ rec_f32,
    std::size_t rec_elems, const __nv_bfloat16* __restrict__ conv_src,
    __nv_bfloat16* __restrict__ conv_dst, std::size_t conv_elems) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < rec_elems; i += stride) {
        rec_f32[i] = __bfloat162float(rec_bf16[i]);
    }
    for (std::size_t i = idx; i < conv_elems; i += stride) {
        conv_dst[i] = conv_src[i];
    }
}

}  // namespace

std::size_t gdp_state_slot_recurrent_bytes(std::int32_t tp) {
    return static_cast<std::size_t>(gdp_dims::kLayers) * gdp_dims::recurrent_layer_elems(tp) *
           sizeof(float);
}

std::size_t gdp_state_slot_conv_bytes(std::int32_t tp) {
    return static_cast<std::size_t>(gdp_dims::kLayers) * gdp_dims::conv_layer_elems(tp) *
           sizeof(__nv_bfloat16);
}

std::size_t gdp_state_pool_bytes(std::int32_t slots, std::int32_t tp) {
    return align256(static_cast<std::size_t>(slots) * gdp_state_slot_recurrent_bytes(tp)) +
           align256(static_cast<std::size_t>(slots) * gdp_state_slot_conv_bytes(tp));
}

GdpStatePool gdp_state_pool_bind(void* backing, std::size_t bytes, std::int32_t slots,
                                 std::int32_t tp) {
    if (bytes < gdp_state_pool_bytes(slots, tp)) {
        throw std::invalid_argument("gdp_state_pool_bind: backing too small");
    }
    auto* p = static_cast<std::uint8_t*>(backing);
    GdpStatePool pool;
    pool.recurrent = reinterpret_cast<float*>(p);
    p += align256(static_cast<std::size_t>(slots) * gdp_state_slot_recurrent_bytes(tp));
    pool.conv  = reinterpret_cast<__nv_bfloat16*>(p);
    pool.slots = slots;
    pool.tp    = tp;
    return pool;
}

float* gdp_recurrent_state(const GdpStatePool& pool, std::int32_t slot, std::int32_t layer) {
    const std::size_t le = gdp_dims::recurrent_layer_elems(pool.tp);
    return pool.recurrent +
           (static_cast<std::size_t>(slot) * gdp_dims::kLayers + layer) * le;
}

__nv_bfloat16* gdp_conv_state(const GdpStatePool& pool, std::int32_t slot, std::int32_t layer) {
    const std::size_t le = gdp_dims::conv_layer_elems(pool.tp);
    return pool.conv + (static_cast<std::size_t>(slot) * gdp_dims::kLayers + layer) * le;
}

std::size_t gdp_checkpoint_pool_bytes(std::int32_t num_slots, std::int32_t tp) {
    if (num_slots <= 0) return 0;
    const std::size_t rec_slot  = static_cast<std::size_t>(gdp_dims::kLayers) *
                                  gdp_dims::recurrent_layer_elems(tp) * sizeof(__nv_bfloat16);
    const std::size_t conv_slot = gdp_state_slot_conv_bytes(tp);
    return align256(static_cast<std::size_t>(num_slots) * rec_slot) +
           align256(static_cast<std::size_t>(num_slots) * conv_slot);
}

GdpCheckpointPool gdp_checkpoint_pool_bind(void* backing, std::size_t bytes, std::int32_t num_slots,
                                           std::int32_t tp) {
    if (num_slots <= 0) return {};
    if (bytes < gdp_checkpoint_pool_bytes(num_slots, tp)) {
        throw std::invalid_argument("gdp_checkpoint_pool_bind: backing too small");
    }
    const std::size_t rec_slot = static_cast<std::size_t>(gdp_dims::kLayers) *
                                 gdp_dims::recurrent_layer_elems(tp) * sizeof(__nv_bfloat16);
    auto* p = static_cast<std::uint8_t*>(backing);
    GdpCheckpointPool pool;
    pool.recurrent_bf16 = reinterpret_cast<__nv_bfloat16*>(p);
    p += align256(static_cast<std::size_t>(num_slots) * rec_slot);
    pool.conv_bf16 = reinterpret_cast<__nv_bfloat16*>(p);
    pool.num_slots = num_slots;
    pool.tp        = tp;
    return pool;
}

__nv_bfloat16* gdp_ckpt_recurrent_state(const GdpCheckpointPool& pool, std::int32_t ckpt_slot,
                                        std::int32_t layer) {
    const std::size_t le = gdp_dims::recurrent_layer_elems(pool.tp);
    return pool.recurrent_bf16 +
           (static_cast<std::size_t>(ckpt_slot) * gdp_dims::kLayers + layer) * le;
}

__nv_bfloat16* gdp_ckpt_conv_state(const GdpCheckpointPool& pool, std::int32_t ckpt_slot,
                                   std::int32_t layer) {
    const std::size_t le = gdp_dims::conv_layer_elems(pool.tp);
    return pool.conv_bf16 +
           (static_cast<std::size_t>(ckpt_slot) * gdp_dims::kLayers + layer) * le;
}

void gdp_checkpoint_save_bf16(const GdpStatePool& active_pool, std::int32_t active_slot,
                              const GdpCheckpointPool& ckpt_pool, std::int32_t ckpt_slot,
                              cudaStream_t stream) {
    const std::size_t rec_elems  = static_cast<std::size_t>(gdp_dims::kLayers) *
                                   gdp_dims::recurrent_layer_elems(active_pool.tp);
    const std::size_t conv_elems = static_cast<std::size_t>(gdp_dims::kLayers) *
                                   gdp_dims::conv_layer_elems(active_pool.tp);
    gdp_save_ckpt_kernel<<<512, 256, 0, stream>>>(
        active_pool.recurrent + static_cast<std::size_t>(active_slot) * rec_elems,
        ckpt_pool.recurrent_bf16 + static_cast<std::size_t>(ckpt_slot) * rec_elems, rec_elems,
        active_pool.conv + static_cast<std::size_t>(active_slot) * conv_elems,
        ckpt_pool.conv_bf16 + static_cast<std::size_t>(ckpt_slot) * conv_elems, conv_elems);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_checkpoint_restore_bf16(const GdpCheckpointPool& ckpt_pool, std::int32_t ckpt_slot,
                                 const GdpStatePool& active_pool, std::int32_t active_slot,
                                 cudaStream_t stream) {
    const std::size_t rec_elems  = static_cast<std::size_t>(gdp_dims::kLayers) *
                                   gdp_dims::recurrent_layer_elems(active_pool.tp);
    const std::size_t conv_elems = static_cast<std::size_t>(gdp_dims::kLayers) *
                                   gdp_dims::conv_layer_elems(active_pool.tp);
    gdp_restore_ckpt_kernel<<<512, 256, 0, stream>>>(
        ckpt_pool.recurrent_bf16 + static_cast<std::size_t>(ckpt_slot) * rec_elems,
        active_pool.recurrent + static_cast<std::size_t>(active_slot) * rec_elems, rec_elems,
        ckpt_pool.conv_bf16 + static_cast<std::size_t>(ckpt_slot) * conv_elems,
        active_pool.conv + static_cast<std::size_t>(active_slot) * conv_elems, conv_elems);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t gdp_records_bytes(std::int32_t tp, std::int32_t batch) {
    const std::size_t cols = static_cast<std::size_t>(batch) * gdp_dims::kLayers * kMaxW;
    return align256(cols * gdp_dims::conv_channels(tp) * sizeof(__nv_bfloat16)) +
           align256(cols * gdp_dims::k_dim(tp) * sizeof(__nv_bfloat16)) +
           align256(cols * gdp_dims::v_dim(tp) * sizeof(__nv_bfloat16)) +
           align256(cols * gdp_dims::heads(tp) * 4u * sizeof(float));
}

GdpRecords gdp_records_bind(void* backing, std::size_t bytes, std::int32_t tp, std::int32_t batch) {
    if (bytes < gdp_records_bytes(tp, batch)) {
        throw std::invalid_argument("gdp_records_bind: backing too small");
    }
    const std::size_t cols = static_cast<std::size_t>(batch) * gdp_dims::kLayers * kMaxW;
    auto* p                = static_cast<std::uint8_t*>(backing);
    GdpRecords r;
    r.conv = reinterpret_cast<__nv_bfloat16*>(p);
    p += align256(cols * gdp_dims::conv_channels(tp) * sizeof(__nv_bfloat16));
    r.key = reinterpret_cast<__nv_bfloat16*>(p);
    p += align256(cols * gdp_dims::k_dim(tp) * sizeof(__nv_bfloat16));
    r.value = reinterpret_cast<__nv_bfloat16*>(p);
    p += align256(cols * gdp_dims::v_dim(tp) * sizeof(__nv_bfloat16));
    r.gate  = reinterpret_cast<float*>(p);
    r.tp    = tp;
    r.batch = batch;
    return r;
}

void gdp_gating(const float* decay_beta, const float* A_log, const float* dt_bias,
                float* g_out, float* beta_out, std::int32_t T, cudaStream_t stream,
                std::int32_t tp) {
    if (T <= 0) return;
    const std::int32_t H = gdp_dims::heads(tp);
    CUDA_CHECK(pdl_launch(gdp_gating_kernel, dim3(div_up(T * H, 256)), dim3(256), 0, stream,
                          decay_beta, A_log, dt_bias, g_out, beta_out, T, H));
}

void gdp_decay_beta_gating_prefill(const __nv_bfloat16* x, const __nv_bfloat16* w_decay_beta,
                                   const float* A_log, const float* dt_bias, float* g_out,
                                   float* beta_out, std::int32_t T, std::int32_t K,
                                   cudaStream_t stream, std::int32_t tp) {
    if (T <= 0) return;
    if ((K & 63) != 0) {
        throw std::invalid_argument("gdp_decay_beta_gating_prefill: K must be a multiple of 64");
    }
    gdp_configure_prefill_carveouts();
    const dim3 grid(static_cast<unsigned int>(div_up(T, 32)));
    if (tp == 2) {
        gdp_decay_beta_gating_prefill_kernel<12, 2><<<grid, 128, 0, stream>>>(
            x, w_decay_beta, A_log, dt_bias, g_out, beta_out, T, K);
    } else if (tp == 1) {
        gdp_decay_beta_gating_prefill_kernel<24, 4><<<grid, 256, 0, stream>>>(
            x, w_decay_beta, A_log, dt_bias, g_out, beta_out, T, K);
    } else {
        throw std::invalid_argument("gdp_decay_beta_gating_prefill: unsupported tp");
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {

bool gdp_device_supports_ring(std::int32_t H) noexcept {
    // Persistent producer/consumer ring across two streams requires non-blocking concurrent
    // kernel launches; fall back cleanly to finite panels under CUDA_LAUNCH_BLOCKING=1.
    if (const char* blk = std::getenv("CUDA_LAUNCH_BLOCKING");
        blk != nullptr && blk[0] != '\0' && blk[0] != '0') {
        return false;
    }
    int dev = 0, sms = 0, max_smem = 0, concurrent = 0, max_thr = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentKernels, dev) != cudaSuccess ||
        concurrent == 0) {
        return false;
    }
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        return false;
    }
    if (cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) !=
        cudaSuccess) {
        return false;
    }
    if (cudaDeviceGetAttribute(&max_thr, cudaDevAttrMaxThreadsPerMultiProcessor, dev) !=
        cudaSuccess) {
        return false;
    }
    return sms >= H * kGdpScanVBlks && max_smem >= 92 * 1024 && max_thr >= 512;
}

}  // namespace

void gdp_out_norm(const __nv_bfloat16* core, const __nv_bfloat16* qkv_gate, std::int32_t T,
                  const float* o_norm_w, __nv_bfloat16* out, cudaStream_t stream,
                  std::int32_t tp) {
    if (T <= 0) return;
    const std::int32_t H = gdp_dims::heads(tp);
    CUDA_CHECK(pdl_launch(gdp_out_norm_kernel, dim3(div_up(T * H, 8)), dim3(256), 0, stream, core,
                          qkv_gate, o_norm_w, out, T, H, gdp_dims::conv_channels(tp),
                          gdp_dims::qkv_gate_ld(tp)));
}

void gdp_out_norm_mxfp8(const __nv_bfloat16* core, const __nv_bfloat16* qkv_gate, std::int32_t T,
                        const float* o_norm_w, std::uint8_t* codes_out, std::uint8_t* scales_out,
                        cudaStream_t stream, std::int32_t tp) {
    if (T <= 0) return;
    const std::int32_t H = gdp_dims::heads(tp);
    CUDA_CHECK(pdl_launch(gdp_out_norm_mxfp8_kernel, dim3(div_up(T * H, 8)), dim3(256), 0, stream,
                          core, qkv_gate, o_norm_w, codes_out, scales_out, T, H,
                          gdp_dims::conv_channels(tp), gdp_dims::qkv_gate_ld(tp),
                          static_cast<__nv_bfloat16*>(nullptr)));
}

void gdp_conv_prefill(const __nv_bfloat16* qkv_gate, const float* conv_w,
                      const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
                      __nv_bfloat16* conv_out, std::int32_t T, cudaStream_t stream,
                      std::int32_t tp) {
    if (T <= 0) return;
    const std::int32_t C = gdp_dims::conv_channels(tp);
    const std::int32_t ld = gdp_dims::qkv_gate_ld(tp);
    if (T > kConvTileT) {
        const dim3 grid(static_cast<unsigned int>(div_up(C, 256)),
                        static_cast<unsigned int>(div_up(T, kConvTileT)));
        gdp_conv_prefill_2d_kernel<<<grid, 256, 0, stream>>>(
            qkv_gate, conv_w, state_in, conv_out, T, C, ld);
        if (state_out != nullptr) {
            gdp_conv_save_state_kernel<<<div_up(C, 256), 256, 0, stream>>>(
                qkv_gate, state_in, state_out, T, C, ld);
        }
    } else {
        gdp_conv_prefill_kernel<<<div_up(C, 256), 256, 0, stream>>>(
            qkv_gate, conv_w, state_in, state_out, conv_out, T, C, ld);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdp_recurrent_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                           const float* state_in, float* state_out, __nv_bfloat16* core_out,
                           std::int32_t T, cudaStream_t stream, std::int32_t tp,
                           void* workspace, std::size_t workspace_bytes) {
    if (T <= 0) return;
    const std::int32_t H = gdp_dims::heads(tp);
    // Panelize into <= 256-token L2-resident WY slabs (~6.98 MiB at TP=2, ~13.96 MiB at TP=1,
    // fitting comfortably inside GB10's 24 MiB L2!) while carrying FP32 state_out in sequence.
#ifdef CHONKENGINE_GB10
    constexpr std::int32_t kPanelT = 256;
    const std::int32_t panel_t     = (state_out != nullptr && T > kPanelT) ? kPanelT : T;
#else
    const std::int32_t panel_t     = T;
#endif
    const std::size_t need = gdp_chunk_workspace_bytes(panel_t, H);
    if (T >= 32 && workspace != nullptr && workspace_bytes >= need) {
        gdp_configure_prefill_carveouts();
        const std::int32_t out_d = H * kDVal;
        for (std::int32_t t_off = 0; t_off < T; t_off += panel_t) {
            const std::int32_t cur_t = std::min(panel_t, T - t_off);
            const std::int32_t nc    = div_up(cur_t, kGdpChunkT);
            auto ws                  = make_gdp_chunk_workspace(workspace, cur_t, H);
            const float* p_in        = (t_off == 0) ? state_in : state_out;
            gdp_chunk_wy_prep_kernel<false>
                <<<dim3(static_cast<unsigned int>(nc), static_cast<unsigned int>(H)), 256, 0,
                   stream>>>(conv_out, nullptr, nullptr, nullptr, g, beta, t_off, cur_t, H, nc, ws);
            gdp_chunk_state_scan_kernel<<<static_cast<unsigned int>(H * kGdpScanVBlks), 256, 0,
                                          stream>>>(
                ws, p_in, state_out, core_out + static_cast<std::int64_t>(t_off) * out_d, cur_t, H,
                nc);
        }
    } else {
        gdp_recurrent_prefill_kernel<<<static_cast<unsigned int>(H * kGdpVBlocks), 32, 0, stream>>>(
            conv_out, g, beta, state_in, state_out, core_out, T, H);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdp_prefill_fused(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                       const float* beta, const __nv_bfloat16* conv_state_in,
                       __nv_bfloat16* conv_state_out, const float* rec_state_in,
                       float* rec_state_out, __nv_bfloat16* core_out, std::int32_t T,
                       cudaStream_t stream, std::int32_t tp, void* workspace,
                       std::size_t workspace_bytes, __nv_bfloat16* fallback_conv_out,
                       const GdpPrefillFusedNorm* fused_norm,
                       const GdpMidPassCheckpoint* mid_ckpt) {
    if (T <= 0) return;
    const std::int32_t H  = gdp_dims::heads(tp);
    const std::int32_t C  = gdp_dims::conv_channels(tp);
    const std::int32_t ld = gdp_dims::qkv_gate_ld(tp);
    const bool want_norm  = (fused_norm != nullptr && fused_norm->enabled());
    const bool want_mxfp8 = want_norm && fused_norm->out_mx_codes != nullptr &&
                            fused_norm->out_mx_scales != nullptr;
    const bool want_mid   = (mid_ckpt != nullptr && mid_ckpt->enabled());
    if (want_mid && (mid_ckpt->save_offset <= 0 || mid_ckpt->save_offset > T)) {
        throw std::invalid_argument("gdp_prefill_fused: mid_ckpt.save_offset out of (0, T]");
    }

#ifdef CHONKENGINE_GB10
    constexpr std::int32_t kPanelT = 128;  // 2x 3.49 MiB = 6.98 MiB (TP=2) / 13.96 MiB (TP=1) <= 24 MiB L2
    const std::int32_t panel_t     = (rec_state_out != nullptr && T > kPanelT) ? kPanelT : T;
#else
    const std::int32_t panel_t = T;
#endif
    const std::size_t panel_bytes = align256(gdp_chunk_workspace_bytes(panel_t, H));
    const bool wy_mid_ok = !want_mid || ((mid_ckpt->save_offset % kGdpChunkT) == 0);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
         cap_status != cudaStreamCaptureStatusNone);

    const bool use_fused = workspace != nullptr && workspace_bytes >= panel_bytes && wy_mid_ok &&
                           (T >= 32 || fallback_conv_out == nullptr);
    if (use_fused) {
        gdp_configure_prefill_carveouts();
        const std::int32_t out_d      = H * kDVal;
        const std::int32_t num_chunks = div_up(T, kGdpChunkT);

        // Persistent 16-chunk (8-chunk TP=1 fallback) L2 ring-buffered Prep+Scan:
        // 1 Scan launch + 1 Prep launch + 2 events (vs 64 launches + 96 events + 32 rec_state DRAM
        // reloads per layer!), with 4-chunk halo reuse & folded conv_state_out epilogue saves!
        std::int32_t ring_slots = 0;
        if (num_chunks >= 2 && (!is_capturing || tp == 2) && gdp_device_supports_ring(H)) {
            if (workspace_bytes >= gdp_ring_workspace_bytes(16, H)) {
                ring_slots = 16;
            } else if (workspace_bytes >= gdp_ring_workspace_bytes(8, H)) {
                ring_slots = 8;
            }
        }

        if (ring_slots > 0) {
            auto& aux         = gdp_prefill_aux();
            auto ring         = make_gdp_ring_workspace(workspace, ring_slots, H);
            const int max_p   = (tp == 2) ? (ring_slots / 4) : std::min(2, ring_slots / 4);
            const int prep_p  = std::max(1, std::min(max_p, div_up(num_chunks, 4)));
            const int mid_chk = (want_mid && (mid_ckpt->rec_bf16_out != nullptr ||
                                              mid_ckpt->conv_bf16_out != nullptr))
                                    ? (mid_ckpt->save_offset / kGdpChunkT - 1)
                                    : -1;

            gdp_ring_init_kernel<<<1, 256, 0, stream>>>(ring, H);
            CUDA_CHECK(cudaEventRecord(aux.ev_start, stream));
            CUDA_CHECK(cudaStreamWaitEvent(aux.prep_stream, aux.ev_start, 0));

            // Launch Scan FIRST so it claims 1 slot/SM (48 KiB) before Prep (41.2 KiB) co-resides.
            gdp_chunk_state_scan_ring_kernel
                <<<static_cast<unsigned int>(H * kGdpScanVBlks), 256, 0, stream>>>(
                    ring, rec_state_in, rec_state_out, core_out, T, H, num_chunks,
                    (want_mid && mid_ckpt->rec_bf16_out != nullptr) ? mid_chk : -1,
                    want_mid ? mid_ckpt->rec_bf16_out : nullptr);
            gdp_chunk_wy_prep_ring_kernel<true, 4>
                <<<dim3(static_cast<unsigned int>(prep_p), static_cast<unsigned int>(H)), 256, 0,
                   aux.prep_stream>>>(
                    nullptr, qkv_gate, conv_w, conv_state_in, conv_state_out, g, beta, T, H,
                    num_chunks, ring,
                    (want_mid && mid_ckpt->conv_bf16_out != nullptr) ? mid_chk : -1,
                    want_mid ? mid_ckpt->conv_bf16_out : nullptr);
            CUDA_CHECK(cudaEventRecord(aux.ev_prep[0], aux.prep_stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, aux.ev_prep[0], 0));
        } else {
            const std::int32_t num_panels = div_up(T, panel_t);
            const bool use_dbuf = !is_capturing && num_panels >= 2 &&
                                  (workspace_bytes >= 2u * panel_bytes);

            auto launch_prep = [&](std::int32_t p, void* ws_ptr, cudaStream_t ps) {
                const std::int32_t t_off = p * panel_t;
                const std::int32_t cur_t = std::min(panel_t, T - t_off);
                const std::int32_t nc    = div_up(cur_t, kGdpChunkT);
                auto ws                  = make_gdp_chunk_workspace(ws_ptr, cur_t, H);
                gdp_chunk_wy_prep_kernel<true>
                    <<<dim3(static_cast<unsigned int>(nc), static_cast<unsigned int>(H)), 256, 0,
                       ps>>>(nullptr, qkv_gate, conv_w, conv_state_in, g, beta, t_off, cur_t, H, nc,
                             ws);
            };

            auto launch_scan = [&](std::int32_t p, void* ws_ptr, cudaStream_t ss) {
                const std::int32_t t_off = p * panel_t;
                const std::int32_t cur_t = std::min(panel_t, T - t_off);
                const std::int32_t nc    = div_up(cur_t, kGdpChunkT);
                auto ws                  = make_gdp_chunk_workspace(ws_ptr, cur_t, H);
                const float* p_in        = (t_off == 0) ? rec_state_in : rec_state_out;

                int ckpt_after_chunk        = -1;
                __nv_bfloat16* ckpt_rec_ptr = nullptr;
                if (want_mid && mid_ckpt->rec_bf16_out != nullptr &&
                    mid_ckpt->save_offset > t_off && mid_ckpt->save_offset <= t_off + cur_t) {
                    ckpt_after_chunk = (mid_ckpt->save_offset - t_off) / kGdpChunkT - 1;
                    ckpt_rec_ptr     = mid_ckpt->rec_bf16_out;
                }

                const dim3 sgrid(static_cast<unsigned int>(H * kGdpScanVBlks));
                gdp_chunk_state_scan_kernel<<<sgrid, 256, 0, ss>>>(
                    ws, p_in, rec_state_out, core_out + static_cast<std::int64_t>(t_off) * out_d,
                    cur_t, H, nc, ckpt_after_chunk, ckpt_rec_ptr);
            };

            if (use_dbuf) {
                auto& aux        = gdp_prefill_aux();
                void* ws_bufs[2] = {workspace, static_cast<std::uint8_t*>(workspace) + panel_bytes};
                CUDA_CHECK(cudaEventRecord(aux.ev_start, stream));
                CUDA_CHECK(cudaStreamWaitEvent(aux.prep_stream, aux.ev_start, 0));

                launch_prep(0, ws_bufs[0], aux.prep_stream);
                CUDA_CHECK(cudaEventRecord(aux.ev_prep[0], aux.prep_stream));

                for (std::int32_t p = 0; p < num_panels; ++p) {
                    const int cur = p & 1;
                    const int nxt = cur ^ 1;
                    CUDA_CHECK(cudaStreamWaitEvent(stream, aux.ev_prep[cur], 0));
                    launch_scan(p, ws_bufs[cur], stream);
                    if (p + 2 < num_panels) {
                        CUDA_CHECK(cudaEventRecord(aux.ev_scan[cur], stream));
                    }
                    if (p + 1 < num_panels) {
                        if (p >= 1) {
                            CUDA_CHECK(cudaStreamWaitEvent(aux.prep_stream, aux.ev_scan[nxt], 0));
                        }
                        launch_prep(p + 1, ws_bufs[nxt], aux.prep_stream);
                        CUDA_CHECK(cudaEventRecord(aux.ev_prep[nxt], aux.prep_stream));
                    }
                }
            } else {
                for (std::int32_t p = 0; p < num_panels; ++p) {
                    launch_prep(p, workspace, stream);
                    launch_scan(p, workspace, stream);
                }
            }

            // Save mid-pass conv checkpoint BEFORE overwriting conv_state_out (safe even in-place!).
            if (want_mid && mid_ckpt->conv_bf16_out != nullptr) {
                gdp_conv_save_state_kernel<<<div_up(C, 256), 256, 0, stream>>>(
                    qkv_gate, conv_state_in, mid_ckpt->conv_bf16_out, mid_ckpt->save_offset, C, ld);
            }
            if (conv_state_out != nullptr) {
                gdp_conv_save_state_kernel<<<div_up(C, 256), 256, 0, stream>>>(
                    qkv_gate, conv_state_in, conv_state_out, T, C, ld);
            }
        }
        if (want_norm) {
            if (want_mxfp8) {
                CUDA_CHECK(pdl_launch(gdp_out_norm_mxfp8_kernel, dim3(div_up(T * H, 8)), dim3(256),
                                      0, stream, core_out, qkv_gate, fused_norm->o_norm_w,
                                      fused_norm->out_mx_codes, fused_norm->out_mx_scales, T, H, C,
                                      ld, fused_norm->out_bf16));
            } else {
                gdp_out_norm(core_out, qkv_gate, T, fused_norm->o_norm_w, fused_norm->out_bf16,
                             stream, tp);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (fallback_conv_out == nullptr) {
        throw std::invalid_argument("gdp_prefill_fused: insufficient workspace and no fallback_conv_out");
    }
    if (want_mid && mid_ckpt->conv_bf16_out != nullptr) {
        gdp_conv_save_state_kernel<<<div_up(C, 256), 256, 0, stream>>>(
            qkv_gate, conv_state_in, mid_ckpt->conv_bf16_out, mid_ckpt->save_offset, C, ld);
    }
    gdp_conv_prefill(qkv_gate, conv_w, conv_state_in, conv_state_out, fallback_conv_out, T, stream,
                     tp);
    gdp_recurrent_prefill_kernel<<<static_cast<unsigned int>(H * kGdpVBlocks), 32, 0, stream>>>(
        fallback_conv_out, g, beta, rec_state_in, rec_state_out, core_out, T, H,
        want_mid ? mid_ckpt->save_offset : 0, want_mid ? mid_ckpt->rec_bf16_out : nullptr);
    if (want_norm) {
        if (want_mxfp8) {
            CUDA_CHECK(pdl_launch(gdp_out_norm_mxfp8_kernel, dim3(div_up(T * H, 8)), dim3(256), 0,
                                  stream, core_out, qkv_gate, fused_norm->o_norm_w,
                                  fused_norm->out_mx_codes, fused_norm->out_mx_scales, T, H, C, ld,
                                  fused_norm->out_bf16));
        } else {
            gdp_out_norm(core_out, qkv_gate, T, fused_norm->o_norm_w, fused_norm->out_bf16, stream,
                         tp);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdp_conv_prefill_packed(const __nv_bfloat16* qkv_gate, const float* conv_w,
                             const GdpStatePool& pool, std::int32_t layer,
                             const GdpPackedSeqTable& table, __nv_bfloat16* conv_out,
                             cudaStream_t stream) {
    if (table.num_seqs <= 0) return;
    const std::int32_t C  = gdp_dims::conv_channels(pool.tp);
    const std::int32_t ld = gdp_dims::qkv_gate_ld(pool.tp);
    std::int32_t max_len  = 0;
    for (int i = 0; i < table.num_seqs; ++i) {
        if (table.seqs[i].length > max_len) max_len = table.seqs[i].length;
    }
    if (max_len <= 0) return;
    const dim3 grid(static_cast<unsigned int>(div_up(C, 256)),
                    static_cast<unsigned int>(div_up(max_len, kConvTileT)),
                    static_cast<unsigned int>(table.num_seqs));
    gdp_conv_prefill_packed_2d_kernel<<<grid, 256, 0, stream>>>(
        qkv_gate, conv_w, pool.conv, layer, table, conv_out, C, ld);
    const dim3 sgrid(static_cast<unsigned int>(div_up(C, 256)),
                     static_cast<unsigned int>(table.num_seqs));
    gdp_conv_save_state_packed_kernel<<<sgrid, 256, 0, stream>>>(
        qkv_gate, pool.conv, layer, table, C, ld);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_recurrent_prefill_packed(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdpStatePool& pool, std::int32_t layer,
                                  const GdpPackedSeqTable& table, __nv_bfloat16* core_out,
                                  cudaStream_t stream, void* workspace,
                                  std::size_t workspace_bytes) {
    if (table.num_seqs <= 0) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    std::int32_t max_len = 0;
    for (int i = 0; i < table.num_seqs; ++i) {
        max_len = std::max(max_len, table.seqs[i].length);
    }
    if (max_len <= 0) return;
    if (max_len >= 32 && workspace != nullptr &&
        workspace_bytes >= gdp_chunk_workspace_bytes_nc(1u, H)) {
        gdp_configure_prefill_carveouts();
        launch_gdp_prefill_packed_wy<false>(conv_out, nullptr, nullptr, g, beta, pool, layer, table,
                                            core_out, stream, workspace, workspace_bytes);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid(static_cast<unsigned int>(H * kGdpVBlocks),
                    static_cast<unsigned int>(table.num_seqs));
    gdp_recurrent_prefill_packed_kernel<<<grid, 32, 0, stream>>>(
        conv_out, g, beta, pool.recurrent, layer, table, core_out, H);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_prefill_fused_packed(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                              const float* beta, const GdpStatePool& pool, std::int32_t layer,
                              const GdpPackedSeqTable& table, __nv_bfloat16* core_out,
                              cudaStream_t stream, void* workspace, std::size_t workspace_bytes,
                              __nv_bfloat16* fallback_conv_out,
                              const GdpPrefillFusedNorm* fused_norm,
                              const GdpCheckpointPool* ckpt_pool) {
    if (table.num_seqs <= 0) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    std::int32_t max_len = 0;
    std::int32_t total_T = 0;
    bool wy_mid_ok       = true;
    for (int i = 0; i < table.num_seqs; ++i) {
        const auto& d = table.seqs[i];
        max_len       = std::max(max_len, d.length);
        total_T       = std::max(total_T, d.offset + d.length);
        if (d.ckpt_save_offset > 0 && d.ckpt_save_slot >= 0 && (d.ckpt_save_offset % kGdpChunkT) != 0) {
            wy_mid_ok = false;
        }
    }
    if (max_len <= 0) return;

    const bool want_norm  = (fused_norm != nullptr && fused_norm->enabled());
    const bool want_mxfp8 = want_norm && fused_norm->out_mx_codes != nullptr &&
                            fused_norm->out_mx_scales != nullptr;

    const bool use_fused  = workspace != nullptr &&
                            workspace_bytes >= gdp_chunk_workspace_bytes_nc(1u, H) && wy_mid_ok &&
                            (max_len >= 32 || fallback_conv_out == nullptr);
    if (use_fused) {
        gdp_configure_prefill_carveouts();
        launch_gdp_prefill_packed_wy<true>(nullptr, qkv_gate, conv_w, g, beta, pool, layer, table,
                                           core_out, stream, workspace, workspace_bytes, ckpt_pool);
        if (want_norm) {
            const std::int32_t C  = gdp_dims::conv_channels(pool.tp);
            const std::int32_t ld = gdp_dims::qkv_gate_ld(pool.tp);
            if (want_mxfp8) {
                CUDA_CHECK(pdl_launch(gdp_out_norm_mxfp8_kernel, dim3(div_up(total_T * H, 8)),
                                      dim3(256), 0, stream, core_out, qkv_gate,
                                      fused_norm->o_norm_w, fused_norm->out_mx_codes,
                                      fused_norm->out_mx_scales, total_T, H, C, ld,
                                      fused_norm->out_bf16));
            } else {
                gdp_out_norm(core_out, qkv_gate, total_T, fused_norm->o_norm_w,
                             fused_norm->out_bf16, stream, pool.tp);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (fallback_conv_out == nullptr) {
        throw std::invalid_argument(
            "gdp_prefill_fused_packed: insufficient workspace and no fallback_conv_out");
    }
    const std::int32_t C  = gdp_dims::conv_channels(pool.tp);
    const std::int32_t ld = gdp_dims::qkv_gate_ld(pool.tp);
    const dim3 cgrid(static_cast<unsigned int>(div_up(C, 256)),
                     static_cast<unsigned int>(div_up(max_len, kConvTileT)),
                     static_cast<unsigned int>(table.num_seqs));
    gdp_conv_prefill_packed_2d_kernel<<<cgrid, 256, 0, stream>>>(
        qkv_gate, conv_w, pool.conv, layer, table, fallback_conv_out, C, ld);
    const dim3 sgrid(static_cast<unsigned int>(div_up(C, 256)),
                     static_cast<unsigned int>(table.num_seqs));
    gdp_conv_save_state_packed_kernel<<<sgrid, 256, 0, stream>>>(
        qkv_gate, pool.conv, layer, table, C, ld,
        ckpt_pool != nullptr ? ckpt_pool->conv_bf16 : nullptr);
    const dim3 rgrid(static_cast<unsigned int>(H * kGdpVBlocks),
                     static_cast<unsigned int>(table.num_seqs));
    gdp_recurrent_prefill_packed_kernel<<<rgrid, 32, 0, stream>>>(
        fallback_conv_out, g, beta, pool.recurrent, layer, table, core_out, H,
        ckpt_pool != nullptr ? ckpt_pool->recurrent_bf16 : nullptr);
    if (want_norm) {
        if (want_mxfp8) {
            CUDA_CHECK(pdl_launch(gdp_out_norm_mxfp8_kernel, dim3(div_up(total_T * H, 8)),
                                  dim3(256), 0, stream, core_out, qkv_gate, fused_norm->o_norm_w,
                                  fused_norm->out_mx_codes, fused_norm->out_mx_scales, total_T, H,
                                  C, ld, fused_norm->out_bf16));
        } else {
            gdp_out_norm(core_out, qkv_gate, total_T, fused_norm->o_norm_w, fused_norm->out_bf16,
                         stream, pool.tp);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdp_conv_decode(const __nv_bfloat16* qkv_gate, const float* conv_w, const GdpStatePool& pool,
                     std::int32_t layer, const GdpStepControl* control, __nv_bfloat16* conv_out,
                     cudaStream_t stream) {
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    CUDA_CHECK(pdl_launch(gdp_conv_step_kernel<false, false>, dim3(div_up(C >> 2, 256)), dim3(256),
                          0, stream, qkv_gate, conv_w, pool.conv, layer, control, nullptr, nullptr,
                          1, 1, conv_out, C, gdp_dims::qkv_gate_ld(pool.tp)));
}

void gdp_conv_decode_batched(const __nv_bfloat16* qkv_gate, const float* conv_w,
                             const GdpStatePool& pool, std::int32_t layer, std::int32_t B,
                             const std::int32_t* active_slots, __nv_bfloat16* conv_out,
                             cudaStream_t stream) {
    if (B <= 0) return;
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    const dim3 grid(div_up(C >> 2, 256), static_cast<unsigned int>(B));
    CUDA_CHECK(pdl_launch(gdp_conv_step_kernel<false, true>, grid, dim3(256), 0, stream, qkv_gate,
                          conv_w, pool.conv, layer, nullptr, active_slots, nullptr, B, 1, conv_out,
                          C, gdp_dims::qkv_gate_ld(pool.tp)));
}

void gdp_recurrent_decode(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdpStatePool& pool, std::int32_t layer,
                          const GdpStepControl* control, __nv_bfloat16* core_out,
                          cudaStream_t stream) {
    const std::int32_t H = gdp_dims::heads(pool.tp);
    CUDA_CHECK(pdl_launch(gdp_recurrent_step_kernel<false, false, false>,
                          dim3(static_cast<unsigned int>(H * kGdpVBlocks)), dim3(32), 0, stream,
                          conv_out, g, beta, pool.recurrent, layer, control, nullptr, GdpRecords{},
                          1, 1, core_out, H));
}

void gdp_recurrent_decode_batched(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdpStatePool& pool, std::int32_t layer, std::int32_t B,
                                  const std::int32_t* active_slots, __nv_bfloat16* core_out,
                                  cudaStream_t stream) {
    if (B <= 0) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const dim3 grid(static_cast<unsigned int>(H * kGdpVBlocks), static_cast<unsigned int>(B));
    CUDA_CHECK(pdl_launch(gdp_recurrent_step_kernel<false, true, false>, grid, dim3(32), 0, stream,
                          conv_out, g, beta, pool.recurrent, layer, nullptr, active_slots,
                          GdpRecords{}, B, 1, core_out, H));
}

void gdp_conv_record(const __nv_bfloat16* qkv_gate, const float* conv_w, const GdpStatePool& pool,
                     std::int32_t layer, const GdpStepControl* control, const GdpRecords& records,
                     std::int32_t T, __nv_bfloat16* conv_out, cudaStream_t stream) {
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    CUDA_CHECK(pdl_launch(gdp_conv_step_kernel<true, false>, dim3(div_up(C >> 2, 256)), dim3(256),
                          0, stream, qkv_gate, conv_w, pool.conv, layer, control, nullptr,
                          records.conv, 1, T, conv_out, C, gdp_dims::qkv_gate_ld(pool.tp)));
}

void gdp_conv_record_batched(const __nv_bfloat16* qkv_gate, const float* conv_w,
                             const GdpStatePool& pool, std::int32_t layer, std::int32_t B,
                             std::int32_t T_per_seq, const std::int32_t* active_slots,
                             const GdpRecords& records, __nv_bfloat16* conv_out,
                             cudaStream_t stream, bool anchor0_in_place) {
    if (B <= 0) return;
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    const dim3 grid(div_up(C >> 2, 256), static_cast<unsigned int>(B));
    if (anchor0_in_place) {
        CUDA_CHECK(pdl_launch(gdp_conv_step_kernel<true, true, true>, grid, dim3(256), 0, stream,
                              qkv_gate, conv_w, pool.conv, layer, nullptr, active_slots,
                              records.conv, B, T_per_seq, conv_out, C,
                              gdp_dims::qkv_gate_ld(pool.tp)));
    } else {
        CUDA_CHECK(pdl_launch(gdp_conv_step_kernel<true, true, false>, grid, dim3(256), 0, stream,
                              qkv_gate, conv_w, pool.conv, layer, nullptr, active_slots,
                              records.conv, B, T_per_seq, conv_out, C,
                              gdp_dims::qkv_gate_ld(pool.tp)));
    }
}

void gdp_recurrent_record(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdpStatePool& pool, std::int32_t layer,
                          const GdpStepControl* control, const GdpRecords& records,
                          std::int32_t T, __nv_bfloat16* core_out, cudaStream_t stream) {
    const std::int32_t H = gdp_dims::heads(pool.tp);
    CUDA_CHECK(pdl_launch(gdp_recurrent_step_kernel<true, false, false>,
                          dim3(static_cast<unsigned int>(H * kGdpVBlocks)), dim3(32), 0, stream,
                          conv_out, g, beta, pool.recurrent, layer, control, nullptr, records, 1, T,
                          core_out, H));
}

void gdp_recurrent_record_batched(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdpStatePool& pool, std::int32_t layer, std::int32_t B,
                                  std::int32_t T_per_seq, const std::int32_t* active_slots,
                                  const GdpRecords& records, __nv_bfloat16* core_out,
                                  cudaStream_t stream, bool anchor0_in_place) {
    if (B <= 0) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const dim3 grid(static_cast<unsigned int>(H * kGdpVBlocks), static_cast<unsigned int>(B));
    if (anchor0_in_place) {
        CUDA_CHECK(pdl_launch(gdp_recurrent_step_kernel<true, true, true>, grid, dim3(32), 0,
                              stream, conv_out, g, beta, pool.recurrent, layer, nullptr,
                              active_slots, records, B, T_per_seq, core_out, H));
    } else {
        CUDA_CHECK(pdl_launch(gdp_recurrent_step_kernel<true, true, false>, grid, dim3(32), 0,
                              stream, conv_out, g, beta, pool.recurrent, layer, nullptr,
                              active_slots, records, B, T_per_seq, core_out, H));
    }
}

namespace {

// PDL-overlapped Turbo-3k helper: vec4 conv (preloads conv_w, pdl_wait -> pdl_trigger) ->
// high-occupancy 128t KLanes=16 rec (40-48 regs, 4-warp parallel Q/K0/K1/K2 L2-norm, preloads
// settled rec_pool via GPU-scope L1::no_allocate ahead of pdl_wait!) -> preloaded out_norm[_mxfp8].
template <bool RecordMode, bool Batched, bool Anchor0>
bool try_launch_gdp_turbo_3k(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                             const float* beta, const float* o_norm_w, const GdpStatePool& pool,
                             std::int32_t layer, std::int32_t B, std::int32_t T_per_seq,
                             const GdpStepControl* control, const std::int32_t* active_slots,
                             const GdpRecords& records, __nv_bfloat16* out_bf16,
                             std::uint8_t* out_mx_codes, std::uint8_t* out_mx_scales,
                             cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
    if (workspace == nullptr) return false;
    const std::int32_t H          = gdp_dims::heads(pool.tp);
    const std::int32_t C          = gdp_dims::conv_channels(pool.tp);
    const std::int32_t ld         = gdp_dims::qkv_gate_ld(pool.tp);
    const std::int32_t total_rows = B * (RecordMode ? T_per_seq : 1);
    const std::size_t conv_bytes =
        align256(static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(C) *
                 sizeof(__nv_bfloat16));
    const std::size_t core_bytes =
        align256(static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(H * kDVal) *
                 sizeof(__nv_bfloat16));
    if (workspace_bytes < conv_bytes + core_bytes) return false;

    auto* conv_out = static_cast<__nv_bfloat16*>(workspace);
    auto* core_out = reinterpret_cast<__nv_bfloat16*>(static_cast<std::uint8_t*>(workspace) + conv_bytes);

    const dim3 cgrid(div_up(C >> 2, 256), static_cast<unsigned int>(B));
    CUDA_CHECK(pdl_launch(gdp_conv_step_kernel<RecordMode, Batched, Anchor0>, cgrid, dim3(256), 0,
                          stream, qkv_gate, conv_w, pool.conv, layer, control, active_slots,
                          records.conv, B, T_per_seq, conv_out, C, ld));

    const dim3 rgrid(static_cast<unsigned int>(H * kGdpVBlocks), static_cast<unsigned int>(B));
    CUDA_CHECK(pdl_launch(gdp_recurrent_turbo_128_kernel<RecordMode, Batched, Anchor0>, rgrid,
                          dim3(128), 0, stream, conv_out, g, beta, pool.recurrent, layer, control,
                          active_slots, records, B, T_per_seq, core_out, H));

    const bool out_mxfp8 = (out_mx_codes != nullptr && out_mx_scales != nullptr);
    const dim3 ngrid(div_up(total_rows * H, 8));
    if (out_mxfp8) {
        CUDA_CHECK(pdl_launch(gdp_out_norm_mxfp8_kernel, ngrid, dim3(256), 0, stream, core_out,
                              qkv_gate, o_norm_w, out_mx_codes, out_mx_scales, total_rows, H, C, ld,
                              out_bf16));
    } else if (out_bf16 != nullptr) {
        CUDA_CHECK(pdl_launch(gdp_out_norm_kernel, ngrid, dim3(256), 0, stream, core_out, qkv_gate,
                              o_norm_w, out_bf16, total_rows, H, C, ld));
    }
    return true;
}

}  // namespace

std::size_t gdp_record_wy16_workspace_bytes(std::int32_t tp) {
    return gdp_chunk_workspace_bytes_nc(1u, gdp_dims::heads(tp));
}

void gdp_decode_fused(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                      const float* beta, const float* o_norm_w, const GdpStatePool& pool,
                      std::int32_t layer, const GdpStepControl* control, __nv_bfloat16* out_bf16,
                      std::uint8_t* out_mx_codes, std::uint8_t* out_mx_scales, cudaStream_t stream,
                      void* workspace, std::size_t workspace_bytes) {
    if (try_launch_gdp_turbo_3k<false, false, false>(
            qkv_gate, conv_w, g, beta, o_norm_w, pool, layer, 1, 1, control, nullptr, GdpRecords{},
            out_bf16, out_mx_codes, out_mx_scales, stream, workspace, workspace_bytes)) {
        return;
    }
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const bool out_mxfp8 = (out_mx_codes != nullptr && out_mx_scales != nullptr);
    const dim3 grid(static_cast<unsigned int>(H));
    if (out_mxfp8) {
        CUDA_CHECK(pdl_launch(gdp_super_fused_v4_kernel<512, false, false, false, true>, grid,
                              dim3(512), 0, stream, qkv_gate, conv_w, g, beta, o_norm_w,
                              pool.recurrent, pool.conv, layer, control, nullptr, GdpRecords{}, 1,
                              1, out_bf16, out_mx_codes, out_mx_scales, H));
    } else {
        CUDA_CHECK(pdl_launch(gdp_super_fused_v4_kernel<512, false, false, false, false>, grid,
                              dim3(512), 0, stream, qkv_gate, conv_w, g, beta, o_norm_w,
                              pool.recurrent, pool.conv, layer, control, nullptr, GdpRecords{}, 1,
                              1, out_bf16, out_mx_codes, out_mx_scales, H));
    }
}

void gdp_decode_fused_batched(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                              const float* beta, const float* o_norm_w, const GdpStatePool& pool,
                              std::int32_t layer, std::int32_t B, const std::int32_t* active_slots,
                              __nv_bfloat16* out_bf16, std::uint8_t* out_mx_codes,
                              std::uint8_t* out_mx_scales, cudaStream_t stream, void* workspace,
                              std::size_t workspace_bytes) {
    if (B <= 0) return;
    if (try_launch_gdp_turbo_3k<false, true, false>(
            qkv_gate, conv_w, g, beta, o_norm_w, pool, layer, B, 1, nullptr, active_slots,
            GdpRecords{}, out_bf16, out_mx_codes, out_mx_scales, stream, workspace,
            workspace_bytes)) {
        return;
    }
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const bool out_mxfp8 = (out_mx_codes != nullptr && out_mx_scales != nullptr);
    const bool use_512   = (B * H < 48);
    const dim3 grid(static_cast<unsigned int>(H), static_cast<unsigned int>(B));
    if (use_512) {
        if (out_mxfp8) {
            CUDA_CHECK(pdl_launch(gdp_super_fused_v4_kernel<512, true, false, false, true>, grid,
                                  dim3(512), 0, stream, qkv_gate, conv_w, g, beta, o_norm_w,
                                  pool.recurrent, pool.conv, layer, nullptr, active_slots,
                                  GdpRecords{}, B, 1, out_bf16, out_mx_codes, out_mx_scales, H));
        } else {
            CUDA_CHECK(pdl_launch(gdp_super_fused_v4_kernel<512, true, false, false, false>, grid,
                                  dim3(512), 0, stream, qkv_gate, conv_w, g, beta, o_norm_w,
                                  pool.recurrent, pool.conv, layer, nullptr, active_slots,
                                  GdpRecords{}, B, 1, out_bf16, out_mx_codes, out_mx_scales, H));
        }
    } else {
        if (out_mxfp8) {
            CUDA_CHECK(pdl_launch(gdp_super_fused_v4_kernel<256, true, false, false, true>, grid,
                                  dim3(256), 0, stream, qkv_gate, conv_w, g, beta, o_norm_w,
                                  pool.recurrent, pool.conv, layer, nullptr, active_slots,
                                  GdpRecords{}, B, 1, out_bf16, out_mx_codes, out_mx_scales, H));
        } else {
            CUDA_CHECK(pdl_launch(gdp_super_fused_v4_kernel<256, true, false, false, false>, grid,
                                  dim3(256), 0, stream, qkv_gate, conv_w, g, beta, o_norm_w,
                                  pool.recurrent, pool.conv, layer, nullptr, active_slots,
                                  GdpRecords{}, B, 1, out_bf16, out_mx_codes, out_mx_scales, H));
        }
    }
}

void gdp_record_fused(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                      const float* beta, const float* o_norm_w, const GdpStatePool& pool,
                      std::int32_t layer, const GdpStepControl* control, const GdpRecords& records,
                      std::int32_t T, __nv_bfloat16* out_bf16, std::uint8_t* out_mx_codes,
                      std::uint8_t* out_mx_scales, cudaStream_t stream, void* workspace,
                      std::size_t workspace_bytes) {
    if (T <= 0) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const bool out_mxfp8 = (out_mx_codes != nullptr && out_mx_scales != nullptr);
    if (T >= 9 && T <= kGdpChunkT && workspace != nullptr &&
        workspace_bytes >= gdp_chunk_workspace_bytes_nc(1u, H) && gdp_device_supports_cluster()) {
        auto ws = make_gdp_chunk_workspace_nc(workspace, 1u, H);
        CUDA_CHECK(pdl_launch(gdp_wy16_prep_record_kernel<false>,
                              dim3(static_cast<unsigned int>(H)), dim3(256), 0, stream, qkv_gate,
                              conv_w, pool.conv, g, beta, layer, control, nullptr, records, T, H,
                              ws));
        if (out_mxfp8) {
            CUDA_CHECK(gdp_pdl_cluster_launch(
                gdp_wy16_scan_cluster4_norm_kernel<false, true>,
                dim3(static_cast<unsigned int>(H * kGdpWy16VBlks)), dim3(256), 4u, 0, stream, ws,
                pool.recurrent, qkv_gate, o_norm_w, layer, control, nullptr, out_bf16, out_mx_codes,
                out_mx_scales, T, H));
        } else {
            CUDA_CHECK(gdp_pdl_cluster_launch(
                gdp_wy16_scan_cluster4_norm_kernel<false, false>,
                dim3(static_cast<unsigned int>(H * kGdpWy16VBlks)), dim3(256), 4u, 0, stream, ws,
                pool.recurrent, qkv_gate, o_norm_w, layer, control, nullptr, out_bf16, out_mx_codes,
                out_mx_scales, T, H));
        }
        return;
    }
    if (try_launch_gdp_turbo_3k<true, false, false>(
            qkv_gate, conv_w, g, beta, o_norm_w, pool, layer, 1, T, control, nullptr, records,
            out_bf16, out_mx_codes, out_mx_scales, stream, workspace, workspace_bytes)) {
        return;
    }
    const dim3 grid(static_cast<unsigned int>(H));
    if (out_mxfp8) {
        CUDA_CHECK(pdl_launch(gdp_super_fused_v4_kernel<512, false, true, false, true>, grid,
                              dim3(512), 0, stream, qkv_gate, conv_w, g, beta, o_norm_w,
                              pool.recurrent, pool.conv, layer, control, nullptr, records, 1, T,
                              out_bf16, out_mx_codes, out_mx_scales, H));
    } else {
        CUDA_CHECK(pdl_launch(gdp_super_fused_v4_kernel<512, false, true, false, false>, grid,
                              dim3(512), 0, stream, qkv_gate, conv_w, g, beta, o_norm_w,
                              pool.recurrent, pool.conv, layer, control, nullptr, records, 1, T,
                              out_bf16, out_mx_codes, out_mx_scales, H));
    }
}

void gdp_record_fused_batched(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                              const float* beta, const float* o_norm_w, const GdpStatePool& pool,
                              std::int32_t layer, std::int32_t B, std::int32_t T_per_seq,
                              const std::int32_t* active_slots, const GdpRecords& records,
                              __nv_bfloat16* out_bf16, std::uint8_t* out_mx_codes,
                              std::uint8_t* out_mx_scales, cudaStream_t stream,
                              bool anchor0_in_place, void* workspace,
                              std::size_t workspace_bytes) {
    if (B <= 0 || T_per_seq <= 0) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const bool out_mxfp8 = (out_mx_codes != nullptr && out_mx_scales != nullptr);
    if (B == 1 && !anchor0_in_place && T_per_seq >= 9 && T_per_seq <= kGdpChunkT &&
        workspace != nullptr && workspace_bytes >= gdp_chunk_workspace_bytes_nc(1u, H) &&
        gdp_device_supports_cluster()) {
        auto ws = make_gdp_chunk_workspace_nc(workspace, 1u, H);
        CUDA_CHECK(pdl_launch(gdp_wy16_prep_record_kernel<true>,
                              dim3(static_cast<unsigned int>(H)), dim3(256), 0, stream, qkv_gate,
                              conv_w, pool.conv, g, beta, layer, nullptr, active_slots, records,
                              T_per_seq, H, ws));
        if (out_mxfp8) {
            CUDA_CHECK(gdp_pdl_cluster_launch(
                gdp_wy16_scan_cluster4_norm_kernel<true, true>,
                dim3(static_cast<unsigned int>(H * kGdpWy16VBlks)), dim3(256), 4u, 0, stream, ws,
                pool.recurrent, qkv_gate, o_norm_w, layer, nullptr, active_slots, out_bf16,
                out_mx_codes, out_mx_scales, T_per_seq, H));
        } else {
            CUDA_CHECK(gdp_pdl_cluster_launch(
                gdp_wy16_scan_cluster4_norm_kernel<true, false>,
                dim3(static_cast<unsigned int>(H * kGdpWy16VBlks)), dim3(256), 4u, 0, stream, ws,
                pool.recurrent, qkv_gate, o_norm_w, layer, nullptr, active_slots, out_bf16,
                out_mx_codes, out_mx_scales, T_per_seq, H));
        }
        return;
    }

    if (anchor0_in_place) {
        if (try_launch_gdp_turbo_3k<true, true, true>(
                qkv_gate, conv_w, g, beta, o_norm_w, pool, layer, B, T_per_seq, nullptr,
                active_slots, records, out_bf16, out_mx_codes, out_mx_scales, stream, workspace,
                workspace_bytes)) {
            return;
        }
    } else {
        if (try_launch_gdp_turbo_3k<true, true, false>(
                qkv_gate, conv_w, g, beta, o_norm_w, pool, layer, B, T_per_seq, nullptr,
                active_slots, records, out_bf16, out_mx_codes, out_mx_scales, stream, workspace,
                workspace_bytes)) {
            return;
        }
    }

    const bool use_512 = (B * H < 48);
    const dim3 grid(static_cast<unsigned int>(H), static_cast<unsigned int>(B));
    auto dispatch = [&](auto th_tag, auto a0_tag, auto mx_tag) {
        constexpr int kTh   = decltype(th_tag)::value;
        constexpr bool kA0  = decltype(a0_tag)::value;
        constexpr bool kMx  = decltype(mx_tag)::value;
        CUDA_CHECK(pdl_launch(gdp_super_fused_v4_kernel<kTh, true, true, kA0, kMx>, grid,
                              dim3(kTh), 0, stream, qkv_gate, conv_w, g, beta, o_norm_w,
                              pool.recurrent, pool.conv, layer, nullptr, active_slots, records, B,
                              T_per_seq, out_bf16, out_mx_codes, out_mx_scales, H));
    };
    if (use_512) {
        if (anchor0_in_place) {
            if (out_mxfp8) dispatch(std::integral_constant<int, 512>{}, std::true_type{}, std::true_type{});
            else           dispatch(std::integral_constant<int, 512>{}, std::true_type{}, std::false_type{});
        } else {
            if (out_mxfp8) dispatch(std::integral_constant<int, 512>{}, std::false_type{}, std::true_type{});
            else           dispatch(std::integral_constant<int, 512>{}, std::false_type{}, std::false_type{});
        }
    } else {
        if (anchor0_in_place) {
            if (out_mxfp8) dispatch(std::integral_constant<int, 256>{}, std::true_type{}, std::true_type{});
            else           dispatch(std::integral_constant<int, 256>{}, std::true_type{}, std::false_type{});
        } else {
            if (out_mxfp8) dispatch(std::integral_constant<int, 256>{}, std::false_type{}, std::true_type{});
            else           dispatch(std::integral_constant<int, 256>{}, std::false_type{}, std::false_type{});
        }
    }
}

void gdp_fold(const GdpStatePool& pool, const GdpRecords& records, const GdpStepControl* control,
              std::int32_t width, cudaStream_t stream) {
    const std::int32_t H = gdp_dims::heads(pool.tp);
    gdp_fold_fused_kernel<false, false>
        <<<dim3(static_cast<unsigned int>(H * 8), static_cast<unsigned int>(gdp_dims::kLayers)), 128,
           0, stream>>>(pool.recurrent, pool.conv, records, control, nullptr, nullptr, nullptr, 1, H,
                        width);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_fold_batched(const GdpStatePool& pool, const GdpRecords& records, std::int32_t B,
                      std::int32_t T_per_seq, const std::int32_t* active_slots,
                      const std::int32_t* commit_counts, cudaStream_t stream,
                      const std::int32_t* dst_slots, bool anchor0_in_place) {
    if (B <= 0) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const dim3 grid(static_cast<unsigned int>(H * 8),
                    static_cast<unsigned int>(gdp_dims::kLayers * B));
    if (anchor0_in_place) {
        gdp_fold_fused_kernel<true, true><<<grid, 128, 0, stream>>>(
            pool.recurrent, pool.conv, records, nullptr, active_slots, dst_slots, commit_counts, B,
            H, T_per_seq);
    } else {
        gdp_fold_fused_kernel<true, false><<<grid, 128, 0, stream>>>(
            pool.recurrent, pool.conv, records, nullptr, active_slots, dst_slots, commit_counts, B,
            H, T_per_seq);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdp_conv_tree_verify(const __nv_bfloat16* qkv_gate, const float* conv_w,
                          const GdpStatePool& pool, std::int32_t layer,
                          const SpecTreeDesc* tree, const GdpRecords& records,
                          __nv_bfloat16* conv_out, cudaStream_t stream,
                          const GdpStepControl* control, bool anchor0_in_place) {
    if (tree == nullptr) return;
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    if (anchor0_in_place) {
        CUDA_CHECK(pdl_launch(gdp_conv_tree_vec4_kernel<true>, dim3(div_up(C >> 2, 256)), dim3(256),
                              0, stream, qkv_gate, conv_w, pool.conv, layer, tree, control,
                              records.conv, conv_out, C, gdp_dims::qkv_gate_ld(pool.tp)));
    } else {
        CUDA_CHECK(pdl_launch(gdp_conv_tree_vec4_kernel<false>, dim3(div_up(C >> 2, 256)),
                              dim3(256), 0, stream, qkv_gate, conv_w, pool.conv, layer, tree,
                              control, records.conv, conv_out, C, gdp_dims::qkv_gate_ld(pool.tp)));
    }
}

void gdp_tree_verify(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                     const GdpStatePool& pool, std::int32_t layer,
                     const SpecTreeDesc* tree, const GdpRecords& records,
                     __nv_bfloat16* core_out, cudaStream_t stream,
                     const GdpStepControl* control, bool anchor0_in_place) {
    if (tree == nullptr) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    if (anchor0_in_place) {
        CUDA_CHECK(pdl_launch(gdp_recurrent_tree_turbo_128_kernel<true>,
                              dim3(static_cast<unsigned int>(H * kGdpVBlocks)), dim3(128), 0,
                              stream, conv_out, g, beta, pool.recurrent, layer, tree, control,
                              records, core_out, H));
    } else {
        CUDA_CHECK(pdl_launch(gdp_recurrent_tree_turbo_128_kernel<false>,
                              dim3(static_cast<unsigned int>(H * kGdpVBlocks)), dim3(128), 0,
                              stream, conv_out, g, beta, pool.recurrent, layer, tree, control,
                              records, core_out, H));
    }
}

void gdp_tree_verify_fused(const __nv_bfloat16* qkv_gate, const float* conv_w, const float* g,
                           const float* beta, const float* o_norm_w, const GdpStatePool& pool,
                           std::int32_t layer, const SpecTreeDesc* tree, const GdpRecords& records,
                           std::int32_t T, __nv_bfloat16* out_bf16, std::uint8_t* out_mx_codes,
                           std::uint8_t* out_mx_scales, cudaStream_t stream,
                           const GdpStepControl* control, bool anchor0_in_place, void* workspace,
                           std::size_t workspace_bytes) {
    if (tree == nullptr || T <= 0) return;
    const std::int32_t H  = gdp_dims::heads(pool.tp);
    const std::int32_t C  = gdp_dims::conv_channels(pool.tp);
    const std::int32_t ld = gdp_dims::qkv_gate_ld(pool.tp);
    const std::size_t core_bytes =
        align256(static_cast<std::size_t>(T) * static_cast<std::size_t>(H * kDVal) *
                 sizeof(__nv_bfloat16));
    if (workspace == nullptr || workspace_bytes < core_bytes) {
        throw std::invalid_argument("gdp_tree_verify_fused: workspace too small for core_out");
    }

    auto* core_out = static_cast<__nv_bfloat16*>(workspace);
    const dim3 rgrid(static_cast<unsigned int>(H * kGdpVBlocks));
    if (anchor0_in_place) {
        CUDA_CHECK(pdl_launch(gdp_tree_conv_rec_128_kernel<true>, rgrid, dim3(128), 0, stream,
                              qkv_gate, conv_w, g, beta, pool.recurrent, pool.conv, layer, tree,
                              control, records, core_out, H));
    } else {
        CUDA_CHECK(pdl_launch(gdp_tree_conv_rec_128_kernel<false>, rgrid, dim3(128), 0, stream,
                              qkv_gate, conv_w, g, beta, pool.recurrent, pool.conv, layer, tree,
                              control, records, core_out, H));
    }

    const bool out_mxfp8 = (out_mx_codes != nullptr && out_mx_scales != nullptr);
    const dim3 ngrid(div_up(T * H, 8));
    if (out_mxfp8) {
        CUDA_CHECK(pdl_launch(gdp_out_norm_mxfp8_kernel, ngrid, dim3(256), 0, stream, core_out,
                              qkv_gate, o_norm_w, out_mx_codes, out_mx_scales, T, H, C, ld,
                              out_bf16));
    } else if (out_bf16 != nullptr) {
        CUDA_CHECK(pdl_launch(gdp_out_norm_kernel, ngrid, dim3(256), 0, stream, core_out, qkv_gate,
                              o_norm_w, out_bf16, T, H, C, ld));
    }
}

void gdp_tree_fold(const GdpStatePool& pool, const GdpRecords& records,
                   const SpecTreeCommit* commit, cudaStream_t stream,
                   const GdpStepControl* control, bool anchor0_in_place) {
    if (commit == nullptr) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const dim3 grid(static_cast<unsigned int>(H * 8), static_cast<unsigned int>(gdp_dims::kLayers));
    if (anchor0_in_place) {
        gdp_tree_fold_fused_kernel<true><<<grid, 128, 0, stream>>>(
            pool.recurrent, pool.conv, records, commit, control, H);
    } else {
        gdp_tree_fold_fused_kernel<false><<<grid, 128, 0, stream>>>(
            pool.recurrent, pool.conv, records, commit, control, H);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdp_swap_slots(GdpStepControl* control, cudaStream_t stream) {
    gdp_swap_slots_kernel<<<1, 1, 0, stream>>>(control);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::kernels
