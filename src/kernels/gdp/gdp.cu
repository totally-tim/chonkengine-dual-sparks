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
#include <cmath>
#include <cstdint>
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
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x <= 20.0f) ? log1pf(__expf(x)) : x;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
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
    pdl_wait();
    pdl_trigger();
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int th        = static_cast<int>(blockIdx.x) * 8 + warp;
    if (th >= T * H) return;

    const std::int64_t t = th / H;
    const std::int64_t h = th % H;
    const std::int64_t out_dim = static_cast<std::int64_t>(H) * kDVal;

    const __nv_bfloat16* c_ptr = pdl_coherent(core) + t * out_dim + h * kDVal;
    const __nv_bfloat16* z_ptr = pdl_coherent(qkv_gate) + t * qkv_gate_ld + conv_c + h * kDVal;
    const float* w_ptr         = o_norm_w + h * kDVal;
    __nv_bfloat16* o_ptr       = out + t * out_dim + h * kDVal;

    const int d0 = lane * 2;
    const int d1 = d0 + 1;
    const float g0 = __bfloat162float(c_ptr[d0]) * silu_f32(__bfloat162float(z_ptr[d0]));
    const float g1 = __bfloat162float(c_ptr[d1]) * silu_f32(__bfloat162float(z_ptr[d1]));

    const float sq      = warp_sum(g0 * g0 + g1 * g1);
    const float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(kDVal)) + dims::kRmsEps);

    o_ptr[d0] = __float2bfloat16_rn(g0 * inv_rms * w_ptr[d0]);
    o_ptr[d1] = __float2bfloat16_rn(g1 * inv_rms * w_ptr[d1]);
}

// Fused Gated Output Norm + block-32 OCP MXFP8 activation quantization (0-ULP bit-exact with
// gdp_out_norm + quantize_activations_mxfp8). Each warp owns 1 (token, head) = 64 elements:
// lanes 0..15 reduce block 0 (32 elems) and lanes 16..31 reduce block 1 (32 elems).
__global__ __launch_bounds__(256) void gdp_out_norm_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ core, const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ o_norm_w, std::uint8_t* __restrict__ codes_out,
    std::uint8_t* __restrict__ scales_out, std::int32_t T, std::int32_t H,
    std::int32_t conv_c, std::int32_t qkv_gate_ld) {
    pdl_wait();
    pdl_trigger();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int th   = static_cast<int>(blockIdx.x) * 8 + warp;
    if (th >= T * H) return;

    const std::int64_t t       = th / H;
    const std::int64_t h       = th % H;
    const std::int64_t out_dim = static_cast<std::int64_t>(H) * kDVal;

    const __nv_bfloat16* c_ptr = pdl_coherent(core) + t * out_dim + h * kDVal;
    const __nv_bfloat16* z_ptr = pdl_coherent(qkv_gate) + t * qkv_gate_ld + conv_c + h * kDVal;
    const float* w_ptr         = o_norm_w + h * kDVal;

    const int d0   = lane * 2;
    const int d1   = d0 + 1;
    const float g0 = __bfloat162float(c_ptr[d0]) * silu_f32(__bfloat162float(z_ptr[d0]));
    const float g1 = __bfloat162float(c_ptr[d1]) * silu_f32(__bfloat162float(z_ptr[d1]));

    const float sq      = warp_sum(g0 * g0 + g1 * g1);
    const float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(kDVal)) + dims::kRmsEps);

    // Match exact BF16 rounding before MXFP8 quantization.
    const float y0 = __bfloat162float(__float2bfloat16_rn(g0 * inv_rms * w_ptr[d0]));
    const float y1 = __bfloat162float(__float2bfloat16_rn(g1 * inv_rms * w_ptr[d1]));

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
    std::int32_t layer, GdpPackedSeqTable table, std::int32_t C, std::int32_t ld) {
    const int seq_idx    = static_cast<int>(blockIdx.y);
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (seq_idx >= table.num_seqs || c >= C) return;

    const GdpPackedSeqDesc d       = table.seqs[seq_idx];
    const std::size_t layer_stride = static_cast<std::size_t>(kHist) * C;
    const std::size_t slot_stride  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_stride;
    __nv_bfloat16* st              = conv_pool + static_cast<std::size_t>(d.active_slot) * slot_stride +
                                     static_cast<std::size_t>(layer) * layer_stride;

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

// Decode (T=1 in-place) & Verify Record (T=1..16 non-mutating, or anchor-0 in-place commit) —
// supports single & batched!
template <bool RecordMode, bool Batched, bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(256) void gdp_conv_step_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_pool, std::int32_t layer,
    const GdpStepControl* __restrict__ ctrl, const std::int32_t* __restrict__ active_slots,
    __nv_bfloat16* __restrict__ rec_conv, std::int32_t B, std::int32_t T_per_seq,
    __nv_bfloat16* __restrict__ conv_out, std::int32_t C, std::int32_t ld) {
    pdl_wait();
    pdl_trigger();
    const int b          = Batched ? static_cast<int>(blockIdx.y) : 0;
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= B || c >= C) return;

    const std::int32_t slot = Batched ? pdl_coherent(active_slots)[b] : pdl_coherent(ctrl)->source_slot;
    if (slot < 0) return;
    const std::size_t layer_stride = static_cast<std::size_t>(kHist) * C;
    const std::size_t slot_stride  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_stride;
    __nv_bfloat16* st = conv_pool + static_cast<std::size_t>(slot) * slot_stride +
                        static_cast<std::size_t>(layer) * layer_stride;

    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];

    const __nv_bfloat16 st1_b = st[1 * C + c];
    const __nv_bfloat16 st2_b = st[2 * C + c];
    float h0 = __bfloat162float(st[0 * C + c]);
    float h1 = __bfloat162float(st1_b);
    float h2 = __bfloat162float(st2_b);

    const __nv_bfloat16* qg = pdl_coherent(qkv_gate);
    const std::int32_t T    = RecordMode ? T_per_seq : 1;

    for (std::int32_t t = 0; t < T; ++t) {
        const std::int64_t row = static_cast<std::int64_t>(b) * T + t;
        const __nv_bfloat16 xb = qg[row * ld + c];
        const float x          = __bfloat162float(xb);
        const float y          = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        conv_out[row * C + c]  = __float2bfloat16_rn(silu_f32(y));
        if constexpr (RecordMode) {
            if (!InPlaceAnchor0 || t > 0) {
                const std::size_t rec_col =
                    (static_cast<std::size_t>(b) * gdp_dims::kLayers + layer) * kMaxW + t;
                rec_conv[rec_col * C + c] = xb;
            }
            if constexpr (InPlaceAnchor0) {
                if (t == 0) {
                    st[0 * C + c] = st1_b;
                    st[1 * C + c] = st2_b;
                    st[2 * C + c] = xb;
                }
            }
        }
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    if constexpr (!RecordMode) {
        st[0 * C + c] = __float2bfloat16_rn(h0);
        st[1 * C + c] = __float2bfloat16_rn(h1);
        st[2 * C + c] = __float2bfloat16_rn(h2);
    }
}

// Causal depthwise conv1d (width 4) + SiLU over a finalized SpecTreeDesc (M <= 16).
// Each channel thread loads the 3-element history once and evaluates every tree node u along its
// ancestor chain, writing records.conv[layer][u] for zero-overhead tree fold rollback.
// When InPlaceAnchor0 == true, tree root u == 0 is committed in-place and skipped in records.
template <bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(256) void gdp_conv_tree_verify_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_pool, std::int32_t layer,
    const SpecTreeDesc* __restrict__ tree, const GdpStepControl* __restrict__ ctrl,
    __nv_bfloat16* __restrict__ rec_conv, __nv_bfloat16* __restrict__ conv_out,
    std::int32_t C, std::int32_t ld) {
    pdl_wait();
    pdl_trigger();
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;

    const SpecTreeDesc* t_ptr = pdl_coherent(tree);
    const std::int32_t M      = min(max(t_ptr->num_nodes, 0), kSpecTreeMaxNodes);
    if (M <= 0) return;

    const std::int32_t slot =
        ctrl ? pdl_coherent(ctrl)->source_slot : t_ptr->active_slot;
    if (slot < 0) return;

    const std::size_t layer_stride = static_cast<std::size_t>(kHist) * C;
    const std::size_t slot_stride  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_stride;
    __nv_bfloat16* st              = pdl_coherent(conv_pool) +
                                     static_cast<std::size_t>(slot) * slot_stride +
                                     static_cast<std::size_t>(layer) * layer_stride;

    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];

    const __nv_bfloat16 st0_b = st[0 * C + c];
    const __nv_bfloat16 st1_b = st[1 * C + c];
    const __nv_bfloat16 st2_b = st[2 * C + c];
    const float st_f[3] = {
        __bfloat162float(st0_b),
        __bfloat162float(st1_b),
        __bfloat162float(st2_b),
    };

    const __nv_bfloat16* qg = pdl_coherent(qkv_gate);
    __nv_bfloat16 xb[kSpecTreeMaxNodes];
    for (std::int32_t u = 0; u < M; ++u) {
        xb[u] = qg[static_cast<std::int64_t>(u) * ld + c];
        if (rec_conv != nullptr && (!InPlaceAnchor0 || u != 0)) {
            const std::size_t rec_col =
                static_cast<std::size_t>(layer) * kMaxW + static_cast<std::size_t>(u);
            rec_conv[rec_col * C + c] = xb[u];
        }
    }

    for (std::int32_t u = 0; u < M; ++u) {
        const int d = min(max(t_ptr->depth[u], 0), kSpecTreeMaxDepth - 1);
        const float h0 =
            (d >= 3) ? __bfloat162float(xb[static_cast<int>(t_ptr->ancestors[u][d - 3])])
                     : st_f[min(d, 2)];
        const float h1 =
            (d >= 2) ? __bfloat162float(xb[static_cast<int>(t_ptr->ancestors[u][d - 2])])
                     : st_f[min(d + 1, 2)];
        const float h2 =
            (d >= 1) ? __bfloat162float(xb[static_cast<int>(t_ptr->ancestors[u][d - 1])])
                     : st_f[2];
        const float x = __bfloat162float(xb[u]);
        const float y = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        conv_out[static_cast<std::int64_t>(u) * C + c] = __float2bfloat16_rn(silu_f32(y));
    }

    if constexpr (InPlaceAnchor0) {
        st[0 * C + c] = st1_b;
        st[1 * C + c] = st2_b;
        st[2 * C + c] = xb[0];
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

__device__ __forceinline__ void load_norm_vec128_warp(
    const __nv_bfloat16* __restrict__ src, float* s_vec, int lane) {
    const uint2 raw          = *reinterpret_cast<const uint2*>(src + lane * 4);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0          = __bfloat1622float2(p2[0]);
    const float2 f1          = __bfloat1622float2(p2[1]);
    const float sq           = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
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
    // 3 consecutive Householder rank-1 delta-rule updates:
#pragma unroll
    for (int u = 0; u < kNH; ++u) {
        load_norm_vec128_warp(k_ptr + u * kDKey, s_qk, lane);
        const float v_val = __bfloat162float(v_ptr[u * kDVal + v_row]);
        float4 kv[8];
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kv[i] = s_qk4[gdp_qk_vec_idx(k_lane * 8 + i)];
            dot   = fmaf(S_reg[i * 4 + 0], kv[i].x, dot);
            dot   = fmaf(S_reg[i * 4 + 1], kv[i].y, dot);
            dot   = fmaf(S_reg[i * 4 + 2], kv[i].z, dot);
            dot   = fmaf(S_reg[i * 4 + 3], kv[i].w, dot);
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);

        const float delta = beta3[u] * (v_val - dot);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            S_reg[i * 4 + 0] = fmaf(delta, kv[i].x, S_reg[i * 4 + 0]);
            S_reg[i * 4 + 1] = fmaf(delta, kv[i].y, S_reg[i * 4 + 1]);
            S_reg[i * 4 + 2] = fmaf(delta, kv[i].z, S_reg[i * 4 + 2]);
            S_reg[i * 4 + 3] = fmaf(delta, kv[i].w, S_reg[i * 4 + 3]);
        }
        __syncwarp();
    }

    // Read state with L2-normalized q * (1 / sqrt(128)):
    load_norm_vec128_warp(q_ptr, s_qk, lane);
    float out_dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 qv = s_qk4[gdp_qk_vec_idx(k_lane * 8 + i)];
        out_dot         = fmaf(S_reg[i * 4 + 0], qv.x, out_dot);
        out_dot         = fmaf(S_reg[i * 4 + 1], qv.y, out_dot);
        out_dot         = fmaf(S_reg[i * 4 + 2], qv.z, out_dot);
        out_dot         = fmaf(S_reg[i * 4 + 3], qv.w, out_dot);
    }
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
    std::int32_t T, std::int32_t H) {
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
    GdpPackedSeqTable table, __nv_bfloat16* __restrict__ core_out, std::int32_t H) {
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
constexpr int kGdpChunkVBlks = kDVal / 16;        // 4 CTAs per head (16 v-rows/CTA)
constexpr int kPad48         = 56;                // 56 BF16 = 112 B = 28 banks -> 0 bank conflicts!

__device__ __forceinline__ int bf_swiz128(int row, int col_bf16) {
    return col_bf16 ^ ((row & 7) << 3);
}

__device__ __forceinline__ void gdp_cp_async16(void* smem, const void* gmem) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(gmem) : "memory");
}

__device__ __forceinline__ void gdp_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void gdp_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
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
    float& d0, float& d1, float& d2, float& d3, int gid, int tg) {
    const int ar0 = a_r0 + gid;
    const int ar1 = ar0 + 8;
    const int br0 = b_r0 + gid;
#pragma unroll
    for (int k = 0; k < kDKey; k += 16) {
        const int c0 = k + tg * 2;
        const int c1 = k + 8 + tg * 2;
        const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&A[ar0][bf_swiz128(ar0, c0)]);
        const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&A[ar1][bf_swiz128(ar1, c0)]);
        const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&A[ar0][bf_swiz128(ar0, c1)]);
        const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&A[ar1][bf_swiz128(ar1, c1)]);
        const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&B[br0][bf_swiz128(br0, c0)]);
        const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&B[br0][bf_swiz128(br0, c1)]);
        mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
}

// D[16, 8] += A[16, K] @ B[8, K]^T where A and B are row-major BF16 with stride kPad48 (56)!
__device__ __forceinline__ void warp_gemm_nt_bf16_pad48(
    const __nv_bfloat16* A, const __nv_bfloat16* B, int K,
    float& d0, float& d1, float& d2, float& d3, int gid, int tg) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const int c0 = k + tg * 2;
        const int c1 = k + 8 + tg * 2;
        const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(A + gid * kPad48 + c0);
        const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(A + (gid + 8) * kPad48 + c0);
        const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(A + gid * kPad48 + c1);
        const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(A + (gid + 8) * kPad48 + c1);
        const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(B + gid * kPad48 + c0);
        const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(B + gid * kPad48 + c1);
        mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
}

// D[16, 8] += A[16, 16] @ B[16, 8] (non-transposed B) from FP32/BF16 with stride kPad48.
__device__ __forceinline__ void warp_gemm_nn_bf16_16x8(
    const __nv_bfloat16* A, const __nv_bfloat16* B,
    float& d0, float& d1, float& d2, float& d3, int gid, int tg) {
    const int c0 = tg * 2;
    const int c1 = 8 + tg * 2;
    const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(A + gid * kPad48 + c0);
    const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(A + (gid + 8) * kPad48 + c0);
    const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(A + gid * kPad48 + c1);
    const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(A + (gid + 8) * kPad48 + c1);
    const __nv_bfloat162 b0p = __halves2bfloat162(B[c0 * kPad48 + gid], B[(c0 + 1) * kPad48 + gid]);
    const __nv_bfloat162 b1p = __halves2bfloat162(B[c1 * kPad48 + gid], B[(c1 + 1) * kPad48 + gid]);
    const std::uint32_t b0   = *reinterpret_cast<const std::uint32_t*>(&b0p);
    const std::uint32_t b1   = *reinterpret_cast<const std::uint32_t*>(&b1p);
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

// Shared Stage-1 WY prep body (used by both single-sequence and packed prefill, with optional
// on-the-fly 4-tap causal conv1d + SiLU fusion that eliminates ws.gdp_conv_out DRAM round-trips!).
template <bool FusedConv>
__device__ __forceinline__ void gdp_wy_prep_body(
    const __nv_bfloat16* __restrict__ conv_out_seq, const __nv_bfloat16* __restrict__ qkv_gate_seq,
    const float* __restrict__ conv_w, const __nv_bfloat16* __restrict__ conv_state_in,
    const float* __restrict__ g_seq, const float* __restrict__ beta_seq, std::int32_t seq_t0,
    int c_len, int h, std::int32_t H, std::size_t hc, const GdpChunkWorkspace& ws) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int gid  = lane >> 2;  // 0..7
    const int tg   = lane & 3;   // 0..3

    const int L              = c_len * kNH;
    const std::int32_t q_dim = H * kDKey;
    const std::int32_t k_dim = H * kNH * kDKey;
    const std::int32_t C     = q_dim + k_dim + H * kNH * kDVal;
    const std::int32_t ld    = C + H * kDVal;

    // 42.0 KiB static SMEM -> 2 CTAs/SM on GB10!
    __shared__ alignas(16) __nv_bfloat16 sK[kGdpChunkL][kDKey];
    __shared__ alignas(16) float sT_f32[kGdpChunkL][kPad48];
    __shared__ alignas(16) __nv_bfloat16 sT_bf[kGdpChunkL][kPad48];
    __shared__ union {
        alignas(16) __nv_bfloat16 B_T[kDKey][kPad48];    // 128 x 56 BF16 = 14,336 B
        alignas(16) __nv_bfloat16 V_T[kDVal][kPad48];    //  64 x 56 BF16 =  7,168 B
        alignas(16) __nv_bfloat16 Q[kGdpChunkT][kDKey];  //  16 x 128 BF16 = 4,096 B
        alignas(16) float diag[3][16][16];               //  3,072 B scratch for FP32 diag inv
    } u;
    __shared__ float sG[kGdpChunkT];
    __shared__ float sB[kGdpChunkL];

    // 1. Load & L2-normalize K[0..L-1][128] into bf_swiz128 sK, plus g prefix sum & beta.
    if constexpr (FusedConv) {
        if (warp < 3) {
            const int u_idx          = warp;
            const int col            = lane * 4;
            const std::int32_t c_off = q_dim + h * (kNH * kDKey) + u_idx * kDKey + col;
            float4 w4[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                w4[s] = *reinterpret_cast<const float4*>(conv_w + (c_off + s) * 4);
            }
            float h0[4], h1[4], h2[4];
            load_conv_bf16x4(qkv_gate_seq, conv_state_in, seq_t0 - 3, c_off, C, ld, h0);
            load_conv_bf16x4(qkv_gate_seq, conv_state_in, seq_t0 - 2, c_off, C, ld, h1);
            load_conv_bf16x4(qkv_gate_seq, conv_state_in, seq_t0 - 1, c_off, C, ld, h2);

            for (int tok = 0; tok < kGdpChunkT; ++tok) {
                const int i = tok * kNH + u_idx;
                if (tok < c_len) {
                    float x[4], kv[4];
                    load_conv_bf16x4(qkv_gate_seq, conv_state_in, seq_t0 + tok, c_off, C, ld, x);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const float y =
                            fmaf(w4[s].x, h0[s], fmaf(w4[s].y, h1[s], fmaf(w4[s].z, h2[s], w4[s].w * x[s])));
                        kv[s] = __bfloat162float(__float2bfloat16_rn(silu_f32(y)));
                        h0[s] = h1[s];
                        h1[s] = h2[s];
                        h2[s] = x[s];
                    }
                    const float sq  = warp_sum(kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3]);
                    const float inv = rsqrtf(sq + kL2Eps);
                    *reinterpret_cast<__nv_bfloat162*>(&sK[i][bf_swiz128(i, col)]) =
                        __floats2bfloat162_rn(kv[0] * inv, kv[1] * inv);
                    *reinterpret_cast<__nv_bfloat162*>(&sK[i][bf_swiz128(i, col + 2)]) =
                        __floats2bfloat162_rn(kv[2] * inv, kv[3] * inv);
                } else {
                    *reinterpret_cast<uint2*>(&sK[i][bf_swiz128(i, col)]) = make_uint2(0u, 0u);
                }
            }
        } else {
            float gv = (lane < c_len) ? g_seq[static_cast<std::int64_t>(seq_t0 + lane) * H + h] : 0.0f;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float n = __shfl_up_sync(0xffffffffu, gv, off);
                if (lane >= off && lane < 16) gv += n;
            }
            if (lane < kGdpChunkT) sG[lane] = gv;
            if (lane == c_len - 1) ws.G_end[hc] = __expf(gv);
            for (int i = lane; i < kGdpChunkL; i += 32) {
                if (i < L) {
                    const int tok   = i / kNH;
                    const int u_idx = i % kNH;
                    sB[i]           = beta_seq[static_cast<std::int64_t>(seq_t0 + tok) * (H * kNH) +
                                               h * kNH + u_idx];
                } else {
                    sB[i] = 0.0f;
                }
            }
        }
    } else {
        for (int i = warp; i < kGdpChunkL; i += 4) {
            if (i < L) {
                const int tok            = i / kNH;
                const int u_idx          = i % kNH;
                const std::int64_t g_tok = static_cast<std::int64_t>(seq_t0 + tok);
                const __nv_bfloat16* kp  = conv_out_seq + g_tok * C + q_dim + h * (kNH * kDKey) + u_idx * kDKey;
                const uint2 raw          = *reinterpret_cast<const uint2*>(kp + lane * 4);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 f0          = __bfloat1622float2(p2[0]);
                const float2 f1          = __bfloat1622float2(p2[1]);
                const float sq           = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
                const float inv          = rsqrtf(sq + kL2Eps);
                const int col            = lane * 4;
                *reinterpret_cast<__nv_bfloat162*>(&sK[i][bf_swiz128(i, col)]) =
                    __floats2bfloat162_rn(f0.x * inv, f0.y * inv);
                *reinterpret_cast<__nv_bfloat162*>(&sK[i][bf_swiz128(i, col + 2)]) =
                    __floats2bfloat162_rn(f1.x * inv, f1.y * inv);
            } else {
                const int col = lane * 4;
                *reinterpret_cast<uint2*>(&sK[i][bf_swiz128(i, col)]) = make_uint2(0u, 0u);
            }
        }
        if (warp == 0) {
            float gv = (lane < c_len) ? g_seq[static_cast<std::int64_t>(seq_t0 + lane) * H + h] : 0.0f;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float n = __shfl_up_sync(0xffffffffu, gv, off);
                if (lane >= off && lane < 16) gv += n;
            }
            if (lane < kGdpChunkT) sG[lane] = gv;
            if (lane == c_len - 1) ws.G_end[hc] = __expf(gv);
        }
        if (warp == 1) {
            for (int i = lane; i < kGdpChunkL; i += 32) {
                if (i < L) {
                    const int tok   = i / kNH;
                    const int u_idx = i % kNH;
                    sB[i]           = beta_seq[static_cast<std::int64_t>(seq_t0 + tok) * (H * kNH) +
                                               h * kNH + u_idx];
                } else {
                    sB[i] = 0.0f;
                }
            }
        }
    }
    for (int i = tid; i < kGdpChunkL * kPad48; i += 128) {
        (&sT_f32[0][0])[i] = 0.0f;
        (&sT_bf[0][0])[i]  = __float2bfloat16_rn(0.0f);
    }
    __syncthreads();

    // 2A. Strictly lower-triangular A = diag(beta) * exp(G_r - G_c) * (K @ K^T) via BF16 m16n8k16!
    static constexpr int kATiles[12][2] = {
        {0, 0}, {0, 1}, {1, 0}, {1, 1}, {1, 2}, {1, 3},
        {2, 0}, {2, 1}, {2, 2}, {2, 3}, {2, 4}, {2, 5},
    };
#pragma unroll
    for (int ti = warp; ti < 12; ti += 4) {
        const int r_base = kATiles[ti][0] * 16;
        const int c_base = kATiles[ti][1] * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        warp_gemm_nt_bf16_swiz128(sK, r_base, sK, c_base, d0, d1, d2, d3, gid, tg);
        const int r0    = r_base + gid;
        const int r1    = r0 + 8;
        const int c0    = c_base + tg * 2;
        const int c1    = c0 + 1;
        const float br0 = sB[r0], br1 = sB[r1];
        const float gr0 = sG[r0 / kNH], gr1 = sG[r1 / kNH];
        const float gc0 = sG[c0 / kNH], gc1 = sG[c1 / kNH];
        const float v0  = (c0 < r0 && r0 < L) ? (br0 * __expf(gr0 - gc0) * d0) : 0.0f;
        const float v1  = (c1 < r0 && r0 < L) ? (br0 * __expf(gr0 - gc1) * d1) : 0.0f;
        const float v2  = (c0 < r1 && r1 < L) ? (br1 * __expf(gr1 - gc0) * d2) : 0.0f;
        const float v3  = (c1 < r1 && r1 < L) ? (br1 * __expf(gr1 - gc1) * d3) : 0.0f;
        sT_f32[r0][c0]  = v0;
        sT_f32[r0][c1]  = v1;
        sT_f32[r1][c0]  = v2;
        sT_f32[r1][c1]  = v3;
        *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0][c0]) = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r1][c0]) = __floats2bfloat162_rn(v2, v3);
    }
    __syncthreads();

    // 2B. Invert 3 diagonal 16x16 blocks in exact FP32 (warps 0, 1, 2 in parallel, 0 stack spill!).
    if (warp < 3) {
        const int b0 = warp * 16;
        if (lane < 16) {
#pragma unroll
            for (int r = 0; r < 16; ++r) u.diag[warp][r][lane] = 0.0f;
            u.diag[warp][lane][lane] = 1.0f;
            for (int r = lane + 1; r < 16; ++r) {
                float acc = 0.0f;
                for (int j = lane; j < r; ++j) {
                    acc = fmaf(sT_f32[b0 + r][b0 + j], u.diag[warp][j][lane], acc);
                }
                u.diag[warp][r][lane] = -acc;
            }
        }
        __syncwarp();
        if (lane < 16) {
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                sT_bf[b0 + r][b0 + lane] = __float2bfloat16_rn(u.diag[warp][r][lane]);
            }
        }
    }
    __syncthreads();

    // 2C. 3-pass off-diagonal 16x16 block inversion via BF16 m16n8k16 (1 MMA per 16x8 tile!).
    {
        static constexpr int kP1[6][4] = {
            {16, 16, 16, 0},  {16, 16, 16, 8},
            {32, 32, 32, 16}, {32, 32, 32, 24},
            {32, 32, 32, 0},  {32, 32, 32, 8},
        };
        float res[2][4];
        int own_ti[2];
        int n_own = 0;
        for (int ti = warp; ti < 6; ti += 4) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            warp_gemm_nn_bf16_16x8(&sT_bf[kP1[ti][0]][kP1[ti][1]],
                                   &sT_bf[kP1[ti][2]][kP1[ti][3]], d0, d1, d2, d3, gid, tg);
            res[n_own][0]   = -d0;
            res[n_own][1]   = -d1;
            res[n_own][2]   = -d2;
            res[n_own][3]   = -d3;
            own_ti[n_own++] = ti;
        }
        __syncthreads();
        for (int k = 0; k < n_own; ++k) {
            const int ti = own_ti[k];
            const int r0 = kP1[ti][2] + gid;
            const int c0 = kP1[ti][3] + tg * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0][c0]) =
                __floats2bfloat162_rn(res[k][0], res[k][1]);
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0 + 8][c0]) =
                __floats2bfloat162_rn(res[k][2], res[k][3]);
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
        warp_gemm_nn_bf16_16x8(&sT_bf[32][16], &sT_bf[16][c_off], d0, d1, d2, d3, gid, tg);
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
        float res[2][4];
        int own_ti[2];
        int n_own = 0;
        for (int ti = warp; ti < 6; ti += 4) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            warp_gemm_nn_bf16_16x8(&sT_bf[kP3[ti][0]][kP3[ti][1]],
                                   &sT_bf[kP3[ti][2]][kP3[ti][3]], d0, d1, d2, d3, gid, tg);
            res[n_own][0]   = d0;
            res[n_own][1]   = d1;
            res[n_own][2]   = d2;
            res[n_own][3]   = d3;
            own_ti[n_own++] = ti;
        }
        __syncthreads();
        for (int k = 0; k < n_own; ++k) {
            const int ti = own_ti[k];
            const int r0 = kP3[ti][0] + gid;
            const int c0 = kP3[ti][1] + (kP3[ti][3] & 8) + tg * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0][c0]) =
                __floats2bfloat162_rn(res[k][0], res[k][1]);
            *reinterpret_cast<__nv_bfloat162*>(&sT_bf[r0 + 8][c0]) =
                __floats2bfloat162_rn(res[k][2], res[k][3]);
        }
        __syncthreads();
    }

    // 3. Build B_T[128][48] = (beta * exp(G) * K)^T AND write ws.K_T[128][48] coalesced (uint4)!
    const float g_end      = sG[c_len - 1];
    __nv_bfloat16* k_t_dst = ws.K_T + hc * (kDKey * kGdpChunkL);
    for (int i = tid; i < kDKey * 6; i += 128) {
        const int d  = i / 6;
        const int j0 = (i % 6) * 8;
        __nv_bfloat16 b8[8], k8[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int j    = j0 + s;
            const float kv = __bfloat162float(sK[j][bf_swiz128(j, d)]);
            const float gj = sG[j / kNH];
            b8[s]          = __float2bfloat16_rn(sB[j] * __expf(gj) * kv);
            k8[s]          = __float2bfloat16_rn((j < L) ? (__expf(g_end - gj) * kv) : 0.0f);
        }
        *reinterpret_cast<uint4*>(&u.B_T[d][j0])      = *reinterpret_cast<const uint4*>(b8);
        *reinterpret_cast<uint4*>(k_t_dst + d * kGdpChunkL + j0) = *reinterpret_cast<const uint4*>(k8);
    }
    __syncthreads();

    // 4. W = sT_bf @ B_T^T ([48, 48] @ [128, 48]^T -> ws.W[48][128])!
    __nv_bfloat16* w_dst = ws.W + hc * (kGdpChunkL * kDKey);
    for (int ti = warp; ti < 48; ti += 4) {
        const int r_base = (ti >> 4) * 16;   // 0, 16, 32
        const int c_base = (ti & 15) * 8;    // 0, 8, ..., 120
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        warp_gemm_nt_bf16_pad48(&sT_bf[r_base][0], &u.B_T[c_base][0], kGdpChunkL, d0, d1, d2, d3, gid, tg);
        const int r0 = r_base + gid;
        const int c0 = c_base + tg * 2;
        *reinterpret_cast<__nv_bfloat162*>(w_dst + r0 * kDKey + c0)       = __floats2bfloat162_rn(d0, d1);
        *reinterpret_cast<__nv_bfloat162*>(w_dst + (r0 + 8) * kDKey + c0) = __floats2bfloat162_rn(d2, d3);
    }
    __syncthreads();

    // 5. Load V[0..L-1][64] scaled by beta into u.V_T[64][48] -> U = sT_bf @ V_T^T -> ws.U[48][64]!
    if constexpr (FusedConv) {
        if (warp < 3) {
            const int u_idx          = warp;
            const int d0             = lane * 2;
            const std::int32_t c_off = q_dim + k_dim + h * (kNH * kDVal) + u_idx * kDVal + d0;
            const float4 w0          = *reinterpret_cast<const float4*>(conv_w + (c_off + 0) * 4);
            const float4 w1          = *reinterpret_cast<const float4*>(conv_w + (c_off + 1) * 4);
            float h0[2], h1[2], h2[2];
            load_conv_bf16x2(qkv_gate_seq, conv_state_in, seq_t0 - 3, c_off, C, ld, h0);
            load_conv_bf16x2(qkv_gate_seq, conv_state_in, seq_t0 - 2, c_off, C, ld, h1);
            load_conv_bf16x2(qkv_gate_seq, conv_state_in, seq_t0 - 1, c_off, C, ld, h2);
            for (int tok = 0; tok < kGdpChunkT; ++tok) {
                const int j = tok * kNH + u_idx;
                if (tok < c_len) {
                    float x[2];
                    load_conv_bf16x2(qkv_gate_seq, conv_state_in, seq_t0 + tok, c_off, C, ld, x);
                    const float y0 = fmaf(w0.x, h0[0], fmaf(w0.y, h1[0], fmaf(w0.z, h2[0], w0.w * x[0])));
                    const float y1 = fmaf(w1.x, h0[1], fmaf(w1.y, h1[1], fmaf(w1.z, h2[1], w1.w * x[1])));
                    const float v0 = __bfloat162float(__float2bfloat16_rn(silu_f32(y0)));
                    const float v1 = __bfloat162float(__float2bfloat16_rn(silu_f32(y1)));
                    h0[0] = h1[0]; h1[0] = h2[0]; h2[0] = x[0];
                    h0[1] = h1[1]; h1[1] = h2[1]; h2[1] = x[1];
                    const float bj   = sB[j];
                    u.V_T[d0 + 0][j] = __float2bfloat16_rn(bj * v0);
                    u.V_T[d0 + 1][j] = __float2bfloat16_rn(bj * v1);
                } else {
                    u.V_T[d0 + 0][j] = __float2bfloat16_rn(0.0f);
                    u.V_T[d0 + 1][j] = __float2bfloat16_rn(0.0f);
                }
            }
        }
    } else {
        for (int j = warp; j < kGdpChunkL; j += 4) {
            const float bj = sB[j];
            if (j < L) {
                const int tok            = j / kNH;
                const int u_idx          = j % kNH;
                const __nv_bfloat16* vp  = conv_out_seq + static_cast<std::int64_t>(seq_t0 + tok) * C +
                                           q_dim + k_dim + h * (kNH * kDVal) + u_idx * kDVal;
                const __nv_bfloat162 v2  = *reinterpret_cast<const __nv_bfloat162*>(vp + lane * 2);
                const float2 vf          = __bfloat1622float2(v2);
                u.V_T[lane * 2 + 0][j]   = __float2bfloat16_rn(bj * vf.x);
                u.V_T[lane * 2 + 1][j]   = __float2bfloat16_rn(bj * vf.y);
            } else {
                u.V_T[lane * 2 + 0][j] = __float2bfloat16_rn(0.0f);
                u.V_T[lane * 2 + 1][j] = __float2bfloat16_rn(0.0f);
            }
        }
    }
    __syncthreads();

    __nv_bfloat16* u_dst = ws.U + hc * (kGdpChunkL * kDVal);
    for (int ti = warp; ti < 24; ti += 4) {
        const int r_base = (ti >> 3) * 16;  // 0, 16, 32
        const int c_base = (ti & 7) * 8;    // 0, 8, ..., 56
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        warp_gemm_nt_bf16_pad48(&sT_bf[r_base][0], &u.V_T[c_base][0], kGdpChunkL, d0, d1, d2, d3, gid, tg);
        const int r0 = r_base + gid;
        const int c0 = c_base + tg * 2;
        *reinterpret_cast<__nv_bfloat162*>(u_dst + r0 * kDVal + c0)       = __floats2bfloat162_rn(d0, d1);
        *reinterpret_cast<__nv_bfloat162*>(u_dst + (r0 + 8) * kDVal + c0) = __floats2bfloat162_rn(d2, d3);
    }
    __syncthreads();

    // 6. Load & L2-normalize Q[0..c_len-1][128] -> write pre-scaled ws.Q[16][128] AND M = causal_decay(Q @ K^T)!
    __nv_bfloat16* q_dst = ws.Q + hc * (kGdpChunkT * kDKey);
    if constexpr (FusedConv) {
        const int col       = lane * 4;
        const int tok_start = warp * 4;
        if (tok_start < c_len) {
            const std::int32_t c_off = h * kDKey + col;
            float4 w4[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                w4[s] = *reinterpret_cast<const float4*>(conv_w + (c_off + s) * 4);
            }
            float h0[4], h1[4], h2[4];
            load_conv_bf16x4(qkv_gate_seq, conv_state_in, seq_t0 + tok_start - 3, c_off, C, ld, h0);
            load_conv_bf16x4(qkv_gate_seq, conv_state_in, seq_t0 + tok_start - 2, c_off, C, ld, h1);
            load_conv_bf16x4(qkv_gate_seq, conv_state_in, seq_t0 + tok_start - 1, c_off, C, ld, h2);
            for (int tok = tok_start; tok < tok_start + 4; ++tok) {
                if (tok < c_len) {
                    float x[4], qv[4];
                    load_conv_bf16x4(qkv_gate_seq, conv_state_in, seq_t0 + tok, c_off, C, ld, x);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const float y =
                            fmaf(w4[s].x, h0[s], fmaf(w4[s].y, h1[s], fmaf(w4[s].z, h2[s], w4[s].w * x[s])));
                        qv[s] = __bfloat162float(__float2bfloat16_rn(silu_f32(y)));
                        h0[s] = h1[s];
                        h1[s] = h2[s];
                        h2[s] = x[s];
                    }
                    const float sq  = warp_sum(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3]);
                    const float inv = rsqrtf(sq + kL2Eps);
                    const float eg  = __expf(sG[tok]);
                    *reinterpret_cast<__nv_bfloat162*>(&u.Q[tok][bf_swiz128(tok, col)]) =
                        __floats2bfloat162_rn(qv[0] * inv, qv[1] * inv);
                    *reinterpret_cast<__nv_bfloat162*>(&u.Q[tok][bf_swiz128(tok, col + 2)]) =
                        __floats2bfloat162_rn(qv[2] * inv, qv[3] * inv);
                    *reinterpret_cast<__nv_bfloat162*>(q_dst + tok * kDKey + col) =
                        __floats2bfloat162_rn(qv[0] * inv * eg, qv[1] * inv * eg);
                    *reinterpret_cast<__nv_bfloat162*>(q_dst + tok * kDKey + col + 2) =
                        __floats2bfloat162_rn(qv[2] * inv * eg, qv[3] * inv * eg);
                } else {
                    *reinterpret_cast<uint2*>(&u.Q[tok][bf_swiz128(tok, col)]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(q_dst + tok * kDKey + col)       = make_uint2(0u, 0u);
                }
            }
        } else {
            for (int tok = tok_start; tok < tok_start + 4; ++tok) {
                *reinterpret_cast<uint2*>(&u.Q[tok][bf_swiz128(tok, col)]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(q_dst + tok * kDKey + col)       = make_uint2(0u, 0u);
            }
        }
    } else {
        for (int t = warp; t < kGdpChunkT; t += 4) {
            if (t < c_len) {
                const __nv_bfloat16* qp  = conv_out_seq + static_cast<std::int64_t>(seq_t0 + t) * C + h * kDKey;
                const uint2 raw          = *reinterpret_cast<const uint2*>(qp + lane * 4);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 f0          = __bfloat1622float2(p2[0]);
                const float2 f1          = __bfloat1622float2(p2[1]);
                const float sq           = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
                const float inv          = rsqrtf(sq + kL2Eps);
                const float eg           = __expf(sG[t]);
                const int col            = lane * 4;
                *reinterpret_cast<__nv_bfloat162*>(&u.Q[t][bf_swiz128(t, col)]) =
                    __floats2bfloat162_rn(f0.x * inv, f0.y * inv);
                *reinterpret_cast<__nv_bfloat162*>(&u.Q[t][bf_swiz128(t, col + 2)]) =
                    __floats2bfloat162_rn(f1.x * inv, f1.y * inv);
                *reinterpret_cast<__nv_bfloat162*>(q_dst + t * kDKey + col) =
                    __floats2bfloat162_rn(f0.x * inv * eg, f0.y * inv * eg);
                *reinterpret_cast<__nv_bfloat162*>(q_dst + t * kDKey + col + 2) =
                    __floats2bfloat162_rn(f1.x * inv * eg, f1.y * inv * eg);
            } else {
                const int col = lane * 4;
                *reinterpret_cast<uint2*>(&u.Q[t][bf_swiz128(t, col)]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(q_dst + t * kDKey + col)     = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    __nv_bfloat16* m_dst = ws.M + hc * (kGdpChunkT * kGdpChunkL);
    for (int nb = warp; nb < 6; nb += 4) {
        const int c_base = nb * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        warp_gemm_nt_bf16_swiz128(u.Q, 0, sK, c_base, d0, d1, d2, d3, gid, tg);
        const int ta    = gid;
        const int tb    = gid + 8;
        const int j0    = c_base + tg * 2;
        const int j1    = j0 + 1;
        const float ga  = sG[ta], gb = sG[tb];
        const float gj0 = sG[j0 / kNH], gj1 = sG[j1 / kNH];
        const float m0  = (j0 <= ta * kNH + 2 && ta < c_len) ? (__expf(ga - gj0) * d0) : 0.0f;
        const float m1  = (j1 <= ta * kNH + 2 && ta < c_len) ? (__expf(ga - gj1) * d1) : 0.0f;
        const float m2  = (j0 <= tb * kNH + 2 && tb < c_len) ? (__expf(gb - gj0) * d2) : 0.0f;
        const float m3  = (j1 <= tb * kNH + 2 && tb < c_len) ? (__expf(gb - gj1) * d3) : 0.0f;
        *reinterpret_cast<__nv_bfloat162*>(m_dst + ta * kGdpChunkL + j0) = __floats2bfloat162_rn(m0, m1);
        *reinterpret_cast<__nv_bfloat162*>(m_dst + tb * kGdpChunkL + j0) = __floats2bfloat162_rn(m2, m3);
    }
}

// Stage 1 (single-sequence): Parallel WY prep across ALL (chunk, head) pairs.
template <bool FusedConv>
__global__ __launch_bounds__(128, 2) void gdp_chunk_wy_prep_kernel(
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

// Stage 1 (packed multi-sequence): Single launch across ALL active sequences' chunks!
template <bool FusedConv>
__global__ __launch_bounds__(128, 2) void gdp_chunk_wy_prep_packed_kernel(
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

// Shared Stage-2 chunk-to-chunk state scan body (rebalanced: warps 2..3 overlap Q@S^T with D
// in Step 3 so all 4 warps run 16 MMAs in lockstep and Step 4 shrinks to 3 MMAs!).
__device__ __forceinline__ void gdp_state_scan_body(
    const GdpChunkWorkspace& ws, std::size_t hc0, const float* state_in, float* state_out,
    __nv_bfloat16* __restrict__ core_out, std::int32_t cur_t, std::int32_t H,
    std::int32_t num_chunks, int h, int v_blk) {
    const int v_base = v_blk * 16;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int gid  = lane >> 2;  // 0..7
    const int tg   = lane & 3;   // 0..3

    // 39.0 KiB static SMEM -> 2 CTAs/SM, 0 bank conflicts!
    __shared__ alignas(16) __nv_bfloat16 sS[16][kDKey];
    __shared__ alignas(16) __nv_bfloat16 sW[kGdpChunkL][kDKey];
    __shared__ alignas(16) __nv_bfloat16 sK_T[kDKey][kPad48];
    __shared__ alignas(16) __nv_bfloat16 sQ[kGdpChunkT][kDKey];
    __shared__ alignas(16) __nv_bfloat16 sD_T[16][kPad48];
    __shared__ alignas(16) __nv_bfloat16 sM[kGdpChunkT][kPad48];
    __shared__ alignas(16) __nv_bfloat16 sU[kGdpChunkL][16];

    // Load initial FP32 state directly into MMA accumulator registers S_reg[4][4]!
    const std::size_t state_base =
        static_cast<std::size_t>(h) * kDVal * kDKey + static_cast<std::size_t>(v_base) * kDKey;
    float S_reg[4][4];
    if (state_in != nullptr) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int k0 = warp * 32 + nt * 8 + tg * 2;
            S_reg[nt][0] = state_in[state_base + gid * kDKey + k0];
            S_reg[nt][1] = state_in[state_base + gid * kDKey + k0 + 1];
            S_reg[nt][2] = state_in[state_base + (gid + 8) * kDKey + k0];
            S_reg[nt][3] = state_in[state_base + (gid + 8) * kDKey + k0 + 1];
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) S_reg[nt][c] = 0.0f;
        }
    }

    auto issue_wu = [&](std::size_t hc_idx) {
        const __nv_bfloat16* w_src = ws.W + hc_idx * (kGdpChunkL * kDKey);
        const __nv_bfloat16* u_src = ws.U + hc_idx * (kGdpChunkL * kDVal) + v_base;
#pragma unroll
        for (int i = tid; i < kGdpChunkL * 16; i += 128) {
            const int r = i >> 4;
            const int c = (i & 15) * 8;
            gdp_cp_async16(&sW[r][bf_swiz128(r, c)], w_src + r * kDKey + c);
        }
        if (tid < kGdpChunkL * 2) {
            const int r = tid >> 1;
            const int c = (tid & 1) * 8;
            gdp_cp_async16(&sU[r][c], u_src + r * kDVal + c);
        }
        gdp_cp_async_commit();
    };
    auto issue_qm = [&](std::size_t hc_idx) {
        const __nv_bfloat16* q_src = ws.Q + hc_idx * (kGdpChunkT * kDKey);
        const __nv_bfloat16* m_src = ws.M + hc_idx * (kGdpChunkT * kGdpChunkL);
#pragma unroll
        for (int i = tid; i < kGdpChunkT * 16; i += 128) {
            const int r = i >> 4;
            const int c = (i & 15) * 8;
            gdp_cp_async16(&sQ[r][bf_swiz128(r, c)], q_src + r * kDKey + c);
        }
        if (tid < kGdpChunkT * 6) {
            const int r = tid / 6;
            const int c = (tid % 6) * 8;
            gdp_cp_async16(&sM[r][c], m_src + r * kGdpChunkL + c);
        }
        gdp_cp_async_commit();
    };

    // Prologue: pre-issue chunk 0 W, U, Q, M!
    issue_wu(hc0);
    issue_qm(hc0);

    for (int c_idx = 0; c_idx < num_chunks; ++c_idx) {
        const std::size_t hc       = hc0 + c_idx;
        const bool has_next        = (c_idx + 1 < num_chunks);
        const std::int32_t t0      = c_idx * kGdpChunkT;
        const int c_len            = min(kGdpChunkT, cur_t - t0);
        const __nv_bfloat16* k_src = ws.K_T + hc * (kDKey * kGdpChunkL);
        const float decay_end      = ws.G_end[hc];

        // 1. Materialize BF16 sS[16][128] from S_reg while chunk c_idx W/U/Q/M arrive!
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int k0 = warp * 32 + nt * 8 + tg * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sS[gid][bf_swiz128(gid, k0)]) =
                __floats2bfloat162_rn(S_reg[nt][0], S_reg[nt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&sS[gid + 8][bf_swiz128(gid + 8, k0)]) =
                __floats2bfloat162_rn(S_reg[nt][2], S_reg[nt][3]);
        }
        gdp_cp_async_wait<0>();
        __syncthreads();

        // 2. Overlap K_T cp.async behind D and O computation!
#pragma unroll
        for (int i = tid; i < kDKey * 6; i += 128) {
            const int r = i / 6;
            const int c = (i % 6) * 8;
            gdp_cp_async16(&sK_T[r][c], k_src + r * kGdpChunkL + c);
        }
        gdp_cp_async_commit();

        // 3. Rebalanced Step 3 (16 MMAs on ALL 4 warps!):
        //    - Warps 0..1 compute 2 D tiles each (ti=0,4 and ti=1,5)
        //    - Warps 2..3 compute 1 D tile each (ti=2 and ti=3) PLUS Q_scaled @ S^T in parallel!
        for (int ti = warp; ti < 6; ti += 4) {
            const int r_base = (ti >> 1) * 16;
            const int c_base = (ti & 1) * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            warp_gemm_nt_bf16_swiz128(sW, r_base, sS, c_base, d0, d1, d2, d3, gid, tg);
            const int j0    = r_base + gid;
            const int j1    = j0 + 8;
            const int v0    = c_base + tg * 2;
            const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sU[j0][v0]));
            const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sU[j1][v0]));
            sD_T[v0 + 0][j0] = __float2bfloat16_rn(u0.x - d0);
            sD_T[v0 + 1][j0] = __float2bfloat16_rn(u0.y - d1);
            sD_T[v0 + 0][j1] = __float2bfloat16_rn(u1.x - d2);
            sD_T[v0 + 1][j1] = __float2bfloat16_rn(u1.y - d3);
        }
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (warp >= 2) {
            warp_gemm_nt_bf16_swiz128(sQ, 0, sS, (warp - 2) * 8, o0, o1, o2, o3, gid, tg);
        }
        __syncthreads();  // publishes sD_T AND retires all sW/sU/sQ/sS readers!

        // Pre-issue next chunk's sW (12 KiB) + sU (1.5 KiB) while O tail and S update run!
        if (has_next) issue_wu(hc + 1);

        // 4. Finish O = (o_QS + M @ D) * kQScale (ONLY 3 MMAs!) -> store BF16 core_out!
        if (warp >= 2) {
            const int c_base = (warp - 2) * 8;
            warp_gemm_nt_bf16_pad48(&sM[0][0], &sD_T[c_base][0], kGdpChunkL, o0, o1, o2, o3, gid, tg);
            const int ta = gid;
            const int tb = gid + 8;
            const int v0 = v_base + c_base + tg * 2;
            if (ta < c_len) {
                const std::int64_t dst = static_cast<std::int64_t>(t0 + ta) * (H * kDVal) + h * kDVal + v0;
                *reinterpret_cast<__nv_bfloat162*>(core_out + dst) =
                    __floats2bfloat162_rn(o0 * kQScale, o1 * kQScale);
            }
            if (tb < c_len) {
                const std::int64_t dst = static_cast<std::int64_t>(t0 + tb) * (H * kDVal) + h * kDVal + v0;
                *reinterpret_cast<__nv_bfloat162*>(core_out + dst) =
                    __floats2bfloat162_rn(o2 * kQScale, o3 * kQScale);
            }
        }

        // 5. Wait ONLY for sK_T (leaving next-chunk sW/sU in flight!) and retire sM readers!
        if (has_next) gdp_cp_async_wait<1>();
        else          gdp_cp_async_wait<0>();
        __syncthreads();

        // Pre-issue next chunk's sQ (4 KiB) + sM (1.5 KiB) while S_reg update runs!
        if (has_next) issue_qm(hc + 1);

        // 6. Update S_reg = decay_end * S_reg + sD_T @ sK_T^T IN REGISTERS!
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            S_reg[nt][0] *= decay_end;
            S_reg[nt][1] *= decay_end;
            S_reg[nt][2] *= decay_end;
            S_reg[nt][3] *= decay_end;
            warp_gemm_nt_bf16_pad48(&sD_T[0][0], &sK_T[warp * 32 + nt * 8][0], kGdpChunkL,
                                    S_reg[nt][0], S_reg[nt][1], S_reg[nt][2], S_reg[nt][3], gid, tg);
        }
    }

    if (state_out != nullptr) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int k0 = warp * 32 + nt * 8 + tg * 2;
            state_out[state_base + gid * kDKey + k0]           = S_reg[nt][0];
            state_out[state_base + gid * kDKey + k0 + 1]       = S_reg[nt][1];
            state_out[state_base + (gid + 8) * kDKey + k0]     = S_reg[nt][2];
            state_out[state_base + (gid + 8) * kDKey + k0 + 1] = S_reg[nt][3];
        }
    }
}

// Stage 2 (single-sequence): 48 CTAs at TP=2 = 12 heads x 4 v-blocks.
__global__ __launch_bounds__(128, 2) void gdp_chunk_state_scan_kernel(
    const GdpChunkWorkspace ws, const float* state_in, float* state_out,
    __nv_bfloat16* __restrict__ core_out, std::int32_t T, std::int32_t H,
    std::int32_t num_chunks) {
    const int hv          = static_cast<int>(blockIdx.x);
    const int h           = hv >> 2;
    const int v_blk       = hv & 3;
    const std::size_t hc0 = static_cast<std::size_t>(h) * num_chunks;
    gdp_state_scan_body(ws, hc0, state_in, state_out, core_out, T, H, num_chunks, h, v_blk);
}

// Stage 2 (packed multi-sequence): runs ALL active sequences in parallel across blockIdx.y!
__global__ __launch_bounds__(128, 2) void gdp_chunk_state_scan_packed_kernel(
    const GdpChunkWorkspace ws, float* __restrict__ rec_pool, std::int32_t layer,
    GdpPackedSeqTable table, GdpPackedPanelDesc panel, __nv_bfloat16* __restrict__ core_out,
    std::int32_t H) {
    const int hv    = static_cast<int>(blockIdx.x);
    const int h     = hv >> 2;
    const int v_blk = hv & 3;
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
    __nv_bfloat16* core_panel =
        core_out + static_cast<std::int64_t>(d.offset + seq_t_off) * (H * kDVal);
    const std::size_t hc0 = static_cast<std::size_t>(h) * panel.total_chunks + c_base;
    gdp_state_scan_body(ws, hc0, p_in, st, core_panel, cur_t, H, nc_i, h, v_blk);
}

template <bool FusedConv>
void launch_gdp_prefill_packed_wy(const __nv_bfloat16* conv_out, const __nv_bfloat16* qkv_gate,
                                  const float* conv_w, const float* g, const float* beta,
                                  const GdpStatePool& pool, std::int32_t layer,
                                  const GdpPackedSeqTable& table, __nv_bfloat16* core_out,
                                  cudaStream_t stream, void* workspace,
                                  std::size_t workspace_bytes) {
    const std::int32_t H = gdp_dims::heads(pool.tp);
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
               128, 0, stream>>>(conv_out, qkv_gate, conv_w, pool.conv, layer, g, beta, table, panel,
                                 H, ws);
        gdp_chunk_state_scan_packed_kernel
            <<<dim3(static_cast<unsigned int>(H * kGdpChunkVBlks),
                    static_cast<unsigned int>(panel.num_active)),
               128, 0, stream>>>(ws, pool.recurrent, layer, table, panel, core_out, H);
    }
    if constexpr (FusedConv) {
        const std::int32_t C  = gdp_dims::conv_channels(pool.tp);
        const std::int32_t ld = gdp_dims::qkv_gate_ld(pool.tp);
        const dim3 sgrid(static_cast<unsigned int>(div_up(C, 256)),
                         static_cast<unsigned int>(table.num_seqs));
        gdp_conv_save_state_packed_kernel<<<sgrid, 256, 0, stream>>>(
            qkv_gate, pool.conv, layer, table, C, ld);
    }
}

template <bool RecordMode, bool Batched, bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(32) void gdp_recurrent_step_kernel(
    const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ rec_pool, std::int32_t layer,
    const GdpStepControl* __restrict__ ctrl, const std::int32_t* __restrict__ active_slots,
    GdpRecords records, std::int32_t B, std::int32_t T_per_seq,
    __nv_bfloat16* __restrict__ core_out, std::int32_t H) {
    pdl_wait();
    pdl_trigger();

    const int hv     = static_cast<int>(blockIdx.x);
    const int h      = hv >> 3;
    const int v_blk  = hv & 7;
    const int b      = Batched ? static_cast<int>(blockIdx.y) : 0;
    if (b >= B) return;
    const int lane   = static_cast<int>(threadIdx.x);
    const int v_row  = v_blk * 8 + (lane >> 2);
    const int k_lane = lane & 3;

    const std::int32_t slot = Batched ? pdl_coherent(active_slots)[b] : pdl_coherent(ctrl)->source_slot;
    if (slot < 0) return;
    const std::size_t layer_elems = static_cast<std::size_t>(H) * kDVal * kDKey;
    const std::size_t slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_elems;
    float* st = rec_pool + static_cast<std::size_t>(slot) * slot_elems +
                static_cast<std::size_t>(layer) * layer_elems;
    const std::size_t head_off = static_cast<std::size_t>(h) * kDVal * kDKey +
                                 static_cast<std::size_t>(v_row) * kDKey + k_lane * 32;

    float S_reg[32];
    const float4* sp = reinterpret_cast<const float4*>(st + head_off);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 f   = sp[i];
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
                uint4* rk4       = reinterpret_cast<uint4*>(records.key + col * k_dim + h * (kNH * kDKey));
                const uint4* kp4 = reinterpret_cast<const uint4*>(k_p);
                // 384 BF16 = 48 uint4s (32 threads -> 2 iterations)
                rk4[lane] = kp4[lane];
                if (lane < 16) rk4[32 + lane] = kp4[32 + lane];
                // 192 BF16 = 24 uint4s
                uint4* rv4       = reinterpret_cast<uint4*>(records.value + col * v_dim + h * (kNH * kDVal));
                const uint4* vp4 = reinterpret_cast<const uint4*>(v_p);
                if (lane < 24) rv4[lane] = vp4[lane];
                if (lane == 0) {
                    float* rg = records.gate + (col * H + h) * 4;
                    rg[0] = g_log;
                    rg[1] = b3[0];
                    rg[2] = b3[1];
                    rg[3] = b3[2];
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

// 1-warp (32-thread) GDP Tree Verify kernel using Heavy-Child-Last DFS with <= 3
// bank-conflict-free FP32 state checkpoints in SMEM (3 x 4 KiB = 12 KiB/CTA).
// Reads persistent FP32 state S from DRAM exactly ONCE per (head, v_blk) and produces bit-exact
// core_out[u] + records[layer][u] for every node u in [0, tree->num_nodes).
// When InPlaceAnchor0 == true, tree root u == 0 is committed in-place and skipped in records.
template <bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(32) void gdp_recurrent_tree_verify_kernel(
    const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ rec_pool, std::int32_t layer,
    const SpecTreeDesc* __restrict__ tree, const GdpStepControl* __restrict__ ctrl,
    GdpRecords records, __nv_bfloat16* __restrict__ core_out, std::int32_t H) {
    pdl_wait();
    pdl_trigger();

    const int hv     = static_cast<int>(blockIdx.x);
    const int h      = hv >> 3;
    const int v_blk  = hv & 7;
    const int lane   = static_cast<int>(threadIdx.x);
    const int v_row  = v_blk * 8 + (lane >> 2);
    const int k_lane = lane & 3;

    const SpecTreeDesc* t_ptr = pdl_coherent(tree);
    const std::int32_t M      = min(max(t_ptr->num_nodes, 0), kSpecTreeMaxNodes);
    if (M <= 0) return;

    const std::int32_t slot =
        ctrl ? pdl_coherent(ctrl)->source_slot : t_ptr->active_slot;
    if (slot < 0) return;

    const std::size_t layer_elems = static_cast<std::size_t>(H) * kDVal * kDKey;
    const std::size_t slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_elems;
    float* st                     = pdl_coherent(rec_pool) +
                                    static_cast<std::size_t>(slot) * slot_elems +
                                    static_cast<std::size_t>(layer) * layer_elems;
    const std::size_t head_off    = static_cast<std::size_t>(h) * kDVal * kDKey +
                                    static_cast<std::size_t>(v_row) * kDKey + k_lane * 32;

    float S_reg[32];
    const float4* sp = reinterpret_cast<const float4*>(st + head_off);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 f   = sp[i];
        S_reg[i * 4 + 0] = f.x;
        S_reg[i * 4 + 1] = f.y;
        S_reg[i * 4 + 2] = f.z;
        S_reg[i * 4 + 3] = f.w;
    }

    const std::int32_t q_dim = H * kDKey;
    const std::int32_t k_dim = H * kNH * kDKey;
    const std::int32_t v_dim = H * kNH * kDVal;
    const std::int32_t C     = q_dim + k_dim + v_dim;

    const __nv_bfloat16* co_in = pdl_coherent(conv_out);
    const float* g_in          = pdl_coherent(g);
    const float* beta_in       = pdl_coherent(beta);

    __shared__ alignas(16) float s_qk[kDKey];
    // [slot][reg_idx][lane]: each lane owns its column -> 32-way bank-conflict-free, zero barriers.
    __shared__ alignas(16) float s_ckpt[kSpecTreeMaxCheckpoints][32][32];

    for (std::int32_t step = 0; step < M; ++step) {
        const int load_slot = static_cast<int>(t_ptr->dfs_load_slot[step]);
        const int u         = static_cast<int>(t_ptr->dfs_order[step]);
        const int save_slot = static_cast<int>(t_ptr->dfs_save_slot[step]);
        if (u < 0 || u >= M) continue;

        if (load_slot >= 0 && load_slot < kSpecTreeMaxCheckpoints) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                S_reg[j] = s_ckpt[load_slot][j][lane];
            }
        }

        const std::int64_t row   = static_cast<std::int64_t>(u);
        const __nv_bfloat16* r   = co_in + row * C;
        const __nv_bfloat16* q_p = r + h * kDKey;
        const __nv_bfloat16* k_p = r + q_dim + h * (kNH * kDKey);
        const __nv_bfloat16* v_p = r + q_dim + k_dim + h * (kNH * kDVal);
        const float g_log        = g_in[row * H + h];
        const float* b3          = beta_in + row * (H * kNH) + h * kNH;
        __nv_bfloat16* o_p       = core_out + row * (H * kDVal) + h * kDVal;

        if (v_blk == 0 && records.key != nullptr && (!InPlaceAnchor0 || u != 0)) {
            const std::size_t col =
                static_cast<std::size_t>(layer) * kMaxW + static_cast<std::size_t>(u);
            uint4* rk4       = reinterpret_cast<uint4*>(records.key + col * k_dim + h * (kNH * kDKey));
            const uint4* kp4 = reinterpret_cast<const uint4*>(k_p);
            rk4[lane] = kp4[lane];
            if (lane < 16) rk4[32 + lane] = kp4[32 + lane];
            uint4* rv4       = reinterpret_cast<uint4*>(records.value + col * v_dim + h * (kNH * kDVal));
            const uint4* vp4 = reinterpret_cast<const uint4*>(v_p);
            if (lane < 24) rv4[lane] = vp4[lane];
            if (lane == 0) {
                float* rg = records.gate + (col * H + h) * 4;
                rg[0]     = g_log;
                rg[1]     = b3[0];
                rg[2]     = b3[1];
                rg[3]     = b3[2];
            }
        }

        gdp_step_token_warp(S_reg, q_p, k_p, v_p, g_log, b3, o_p, s_qk, lane, v_row, k_lane);

        if constexpr (InPlaceAnchor0) {
            if (u == 0) {
                float4* dp = reinterpret_cast<float4*>(st + head_off);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dp[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1], S_reg[i * 4 + 2],
                                        S_reg[i * 4 + 3]);
                }
            }
        }

        if (save_slot >= 0 && save_slot < kSpecTreeMaxCheckpoints) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                s_ckpt[save_slot][j][lane] = S_reg[j];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Speculative Fold: replay [0, commit) (or [1, commit) when InPlaceAnchor0) across ALL 32 layers!
// -----------------------------------------------------------------------------
template <bool Batched, bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(32) void gdp_fold_recurrent_kernel(
    float* __restrict__ rec_pool, GdpRecords records, const GdpStepControl* __restrict__ ctrl,
    const std::int32_t* __restrict__ active_slots, const std::int32_t* __restrict__ dst_slots,
    const std::int32_t* __restrict__ commit_counts, std::int32_t B, std::int32_t H,
    std::int32_t max_w) {
    // Grid: (H * 8, 32 * B)
    const int hv     = static_cast<int>(blockIdx.x);
    const int h      = hv >> 3;
    const int v_blk  = hv & 7;
    const int lb     = static_cast<int>(blockIdx.y);
    const int b      = lb / gdp_dims::kLayers;
    const int layer  = lb % gdp_dims::kLayers;
    if (b >= B) return;

    const std::int32_t src_slot = Batched ? active_slots[b] : ctrl->source_slot;
    const std::int32_t dst_slot =
        Batched ? (dst_slots ? dst_slots[b] : src_slot) : ctrl->destination_slot;
    if (src_slot < 0 || dst_slot < 0) return;
    std::int32_t commit = Batched ? commit_counts[b] : ctrl->commit;
    if (commit < 0) commit = 0;
    if (commit > max_w) commit = max_w;
    constexpr std::int32_t kStartT = InPlaceAnchor0 ? 1 : 0;
    if (commit <= kStartT && src_slot == dst_slot) return;

    const int lane   = static_cast<int>(threadIdx.x);
    const int v_row  = v_blk * 8 + (lane >> 2);
    const int k_lane = lane & 3;

    const std::size_t layer_elems = static_cast<std::size_t>(H) * kDVal * kDKey;
    const std::size_t slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_elems;
    const std::size_t head_off    = static_cast<std::size_t>(h) * kDVal * kDKey +
                                    static_cast<std::size_t>(v_row) * kDKey + k_lane * 32;

    const float* src = rec_pool + static_cast<std::size_t>(src_slot) * slot_elems +
                       static_cast<std::size_t>(layer) * layer_elems + head_off;
    float* dst = rec_pool + static_cast<std::size_t>(dst_slot) * slot_elems +
                 static_cast<std::size_t>(layer) * layer_elems + head_off;

    float S_reg[32];
    const float4* sp = reinterpret_cast<const float4*>(src);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 f   = sp[i];
        S_reg[i * 4 + 0] = f.x;
        S_reg[i * 4 + 1] = f.y;
        S_reg[i * 4 + 2] = f.z;
        S_reg[i * 4 + 3] = f.w;
    }

    const std::int32_t k_dim = H * kNH * kDKey;
    const std::int32_t v_dim = H * kNH * kDVal;
    __shared__ alignas(16) float s_qk[kDKey];

    for (std::int32_t t = kStartT; t < commit; ++t) {
        const std::size_t col    = (static_cast<std::size_t>(b) * gdp_dims::kLayers + layer) * kMaxW + t;
        const __nv_bfloat16* k_p = records.key + col * k_dim + h * (kNH * kDKey);
        const __nv_bfloat16* v_p = records.value + col * v_dim + h * (kNH * kDVal);
        const float* rg          = records.gate + (col * H + h) * 4;
        const float decay        = __expf(rg[0]);
#pragma unroll
        for (int j = 0; j < 32; ++j) S_reg[j] *= decay;

        const float4* s_qk4 = reinterpret_cast<const float4*>(s_qk);
#pragma unroll
        for (int u = 0; u < kNH; ++u) {
            load_norm_vec128_warp(k_p + u * kDKey, s_qk, lane);
            const float v_val = __bfloat162float(v_p[u * kDVal + v_row]);
            float4 kv[8];
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] = s_qk4[gdp_qk_vec_idx(k_lane * 8 + i)];
                dot   = fmaf(S_reg[i * 4 + 0], kv[i].x, dot);
                dot   = fmaf(S_reg[i * 4 + 1], kv[i].y, dot);
                dot   = fmaf(S_reg[i * 4 + 2], kv[i].z, dot);
                dot   = fmaf(S_reg[i * 4 + 3], kv[i].w, dot);
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);

            const float delta = rg[1 + u] * (v_val - dot);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                S_reg[i * 4 + 0] = fmaf(delta, kv[i].x, S_reg[i * 4 + 0]);
                S_reg[i * 4 + 1] = fmaf(delta, kv[i].y, S_reg[i * 4 + 1]);
                S_reg[i * 4 + 2] = fmaf(delta, kv[i].z, S_reg[i * 4 + 2]);
                S_reg[i * 4 + 3] = fmaf(delta, kv[i].w, S_reg[i * 4 + 3]);
            }
            __syncwarp();
        }
    }

    float4* dp = reinterpret_cast<float4*>(dst);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dp[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1], S_reg[i * 4 + 2], S_reg[i * 4 + 3]);
    }
}

template <bool Batched, bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(256) void gdp_fold_conv_kernel(
    __nv_bfloat16* __restrict__ conv_pool, const __nv_bfloat16* __restrict__ rec_conv,
    const GdpStepControl* __restrict__ ctrl, const std::int32_t* __restrict__ active_slots,
    const std::int32_t* __restrict__ dst_slots, const std::int32_t* __restrict__ commit_counts,
    std::int32_t B, std::int32_t C, std::int32_t max_w) {
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int lb         = static_cast<int>(blockIdx.y);
    const int b          = lb / gdp_dims::kLayers;
    const int layer      = lb % gdp_dims::kLayers;
    if (b >= B || c >= C) return;

    const std::int32_t src_slot = Batched ? active_slots[b] : ctrl->source_slot;
    const std::int32_t dst_slot =
        Batched ? (dst_slots ? dst_slots[b] : src_slot) : ctrl->destination_slot;
    if (src_slot < 0 || dst_slot < 0) return;
    std::int32_t commit = Batched ? commit_counts[b] : ctrl->commit;
    if (commit < 0) commit = 0;
    if (commit > max_w) commit = max_w;
    constexpr std::int32_t kStartT = InPlaceAnchor0 ? 1 : 0;
    if (commit <= kStartT && src_slot == dst_slot) return;

    const std::size_t layer_elems = static_cast<std::size_t>(kHist) * C;
    const std::size_t slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_elems;
    const __nv_bfloat16* src = conv_pool + static_cast<std::size_t>(src_slot) * slot_elems +
                               static_cast<std::size_t>(layer) * layer_elems;
    __nv_bfloat16* dst = conv_pool + static_cast<std::size_t>(dst_slot) * slot_elems +
                         static_cast<std::size_t>(layer) * layer_elems;

    __nv_bfloat16 h0 = src[0 * C + c];
    __nv_bfloat16 h1 = src[1 * C + c];
    __nv_bfloat16 h2 = src[2 * C + c];
    const std::size_t base_col = (static_cast<std::size_t>(b) * gdp_dims::kLayers + layer) * kMaxW;
    for (std::int32_t t = kStartT; t < commit; ++t) {
        h0 = h1;
        h1 = h2;
        h2 = rec_conv[(base_col + t) * C + c];
    }
    dst[0 * C + c] = h0;
    dst[1 * C + c] = h1;
    dst[2 * C + c] = h2;
}

// Tree Fold: replays accepted path `commit->path[0 .. count-1]` (or `[1 .. count-1]` when
// InPlaceAnchor0) across all 32 layers!
template <bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(32) void gdp_tree_fold_recurrent_kernel(
    float* __restrict__ rec_pool, GdpRecords records, const SpecTreeCommit* __restrict__ commit,
    const GdpStepControl* __restrict__ ctrl, std::int32_t H) {
    const int hv    = static_cast<int>(blockIdx.x);
    const int h     = hv >> 3;
    const int v_blk = hv & 7;
    const int layer = static_cast<int>(blockIdx.y);
    if (layer >= gdp_dims::kLayers) return;

    const SpecTreeCommit cm     = *commit;
    const std::int32_t src_slot = ctrl ? ctrl->source_slot : cm.active_slot;
    const std::int32_t dst_slot = ctrl ? ctrl->destination_slot : cm.active_slot;
    if (src_slot < 0 || dst_slot < 0) return;

    const std::int32_t count          = min(max(cm.count, 0), kSpecTreeMaxDepth);
    constexpr std::int32_t kStartStep = InPlaceAnchor0 ? 1 : 0;
    if (count <= kStartStep && src_slot == dst_slot) return;

    const int lane   = static_cast<int>(threadIdx.x);
    const int v_row  = v_blk * 8 + (lane >> 2);
    const int k_lane = lane & 3;

    const std::size_t layer_elems = static_cast<std::size_t>(H) * kDVal * kDKey;
    const std::size_t slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_elems;
    const std::size_t head_off    = static_cast<std::size_t>(h) * kDVal * kDKey +
                                    static_cast<std::size_t>(v_row) * kDKey + k_lane * 32;

    const float* src = rec_pool + static_cast<std::size_t>(src_slot) * slot_elems +
                       static_cast<std::size_t>(layer) * layer_elems + head_off;
    float* dst = rec_pool + static_cast<std::size_t>(dst_slot) * slot_elems +
                 static_cast<std::size_t>(layer) * layer_elems + head_off;

    float S_reg[32];
    const float4* sp = reinterpret_cast<const float4*>(src);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 f   = sp[i];
        S_reg[i * 4 + 0] = f.x;
        S_reg[i * 4 + 1] = f.y;
        S_reg[i * 4 + 2] = f.z;
        S_reg[i * 4 + 3] = f.w;
    }

    const std::int32_t k_dim = H * kNH * kDKey;
    const std::int32_t v_dim = H * kNH * kDVal;
    __shared__ alignas(16) float s_qk[kDKey];

    for (std::int32_t step = kStartStep; step < count; ++step) {
        const std::int32_t node = cm.path[step];
        if (node < 0 || node >= kMaxW) continue;
        const std::size_t col    = static_cast<std::size_t>(layer) * kMaxW +
                                   static_cast<std::size_t>(node);
        const __nv_bfloat16* k_p = records.key + col * k_dim + h * (kNH * kDKey);
        const __nv_bfloat16* v_p = records.value + col * v_dim + h * (kNH * kDVal);
        const float* rg          = records.gate + (col * H + h) * 4;
        const float decay        = __expf(rg[0]);
#pragma unroll
        for (int j = 0; j < 32; ++j) S_reg[j] *= decay;

        const float4* s_qk4 = reinterpret_cast<const float4*>(s_qk);
#pragma unroll
        for (int u = 0; u < kNH; ++u) {
            load_norm_vec128_warp(k_p + u * kDKey, s_qk, lane);
            const float v_val = __bfloat162float(v_p[u * kDVal + v_row]);
            float4 kv[8];
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] = s_qk4[gdp_qk_vec_idx(k_lane * 8 + i)];
                dot   = fmaf(S_reg[i * 4 + 0], kv[i].x, dot);
                dot   = fmaf(S_reg[i * 4 + 1], kv[i].y, dot);
                dot   = fmaf(S_reg[i * 4 + 2], kv[i].z, dot);
                dot   = fmaf(S_reg[i * 4 + 3], kv[i].w, dot);
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);

            const float delta = rg[1 + u] * (v_val - dot);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                S_reg[i * 4 + 0] = fmaf(delta, kv[i].x, S_reg[i * 4 + 0]);
                S_reg[i * 4 + 1] = fmaf(delta, kv[i].y, S_reg[i * 4 + 1]);
                S_reg[i * 4 + 2] = fmaf(delta, kv[i].z, S_reg[i * 4 + 2]);
                S_reg[i * 4 + 3] = fmaf(delta, kv[i].w, S_reg[i * 4 + 3]);
            }
            __syncwarp();
        }
    }

    float4* dp = reinterpret_cast<float4*>(dst);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dp[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1], S_reg[i * 4 + 2], S_reg[i * 4 + 3]);
    }
}

template <bool InPlaceAnchor0 = false>
__global__ __launch_bounds__(256) void gdp_tree_fold_conv_kernel(
    __nv_bfloat16* __restrict__ conv_pool, const __nv_bfloat16* __restrict__ rec_conv,
    const SpecTreeCommit* __restrict__ commit, const GdpStepControl* __restrict__ ctrl,
    std::int32_t C) {
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int layer      = static_cast<int>(blockIdx.y);
    if (layer >= gdp_dims::kLayers || c >= C) return;

    const SpecTreeCommit cm     = *commit;
    const std::int32_t src_slot = ctrl ? ctrl->source_slot : cm.active_slot;
    const std::int32_t dst_slot = ctrl ? ctrl->destination_slot : cm.active_slot;
    if (src_slot < 0 || dst_slot < 0) return;

    const std::int32_t count          = min(max(cm.count, 0), kSpecTreeMaxDepth);
    constexpr std::int32_t kStartStep = InPlaceAnchor0 ? 1 : 0;
    if (count <= kStartStep && src_slot == dst_slot) return;

    const std::size_t layer_elems = static_cast<std::size_t>(kHist) * C;
    const std::size_t slot_elems  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_elems;
    const __nv_bfloat16* src = conv_pool + static_cast<std::size_t>(src_slot) * slot_elems +
                               static_cast<std::size_t>(layer) * layer_elems;
    __nv_bfloat16* dst = conv_pool + static_cast<std::size_t>(dst_slot) * slot_elems +
                         static_cast<std::size_t>(layer) * layer_elems;

    __nv_bfloat16 h0 = src[0 * C + c];
    __nv_bfloat16 h1 = src[1 * C + c];
    __nv_bfloat16 h2 = src[2 * C + c];
    const std::size_t base_col = static_cast<std::size_t>(layer) * kMaxW;
    for (std::int32_t step = kStartStep; step < count; ++step) {
        const std::int32_t node = cm.path[step];
        if (node < 0 || node >= kMaxW) continue;
        h0 = h1;
        h1 = h2;
        h2 = rec_conv[(base_col + static_cast<std::size_t>(node)) * C + c];
    }
    dst[0 * C + c] = h0;
    dst[1 * C + c] = h1;
    dst[2 * C + c] = h2;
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

void gdp_out_norm(const __nv_bfloat16* core, const __nv_bfloat16* qkv_gate, std::int32_t T,
                  const float* o_norm_w, __nv_bfloat16* out, cudaStream_t stream,
                  std::int32_t tp) {
    if (T <= 0) return;
    const std::int32_t H = gdp_dims::heads(tp);
    CUDA_CHECK(pdl_launch(gdp_out_norm_kernel, dim3(div_up(T * H, 8)), dim3(256), 0, stream,
                          core, qkv_gate, o_norm_w, out, T, H, gdp_dims::conv_channels(tp),
                          gdp_dims::qkv_gate_ld(tp)));
}

void gdp_out_norm_mxfp8(const __nv_bfloat16* core, const __nv_bfloat16* qkv_gate, std::int32_t T,
                        const float* o_norm_w, std::uint8_t* codes_out, std::uint8_t* scales_out,
                        cudaStream_t stream, std::int32_t tp) {
    if (T <= 0) return;
    const std::int32_t H = gdp_dims::heads(tp);
    CUDA_CHECK(pdl_launch(gdp_out_norm_mxfp8_kernel, dim3(div_up(T * H, 8)), dim3(256), 0, stream,
                          core, qkv_gate, o_norm_w, codes_out, scales_out, T, H,
                          gdp_dims::conv_channels(tp), gdp_dims::qkv_gate_ld(tp)));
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
        const std::int32_t out_d = H * kDVal;
        for (std::int32_t t_off = 0; t_off < T; t_off += panel_t) {
            const std::int32_t cur_t = std::min(panel_t, T - t_off);
            const std::int32_t nc    = div_up(cur_t, kGdpChunkT);
            auto ws                  = make_gdp_chunk_workspace(workspace, cur_t, H);
            const float* p_in        = (t_off == 0) ? state_in : state_out;
            gdp_chunk_wy_prep_kernel<false>
                <<<dim3(static_cast<unsigned int>(nc), static_cast<unsigned int>(H)), 128, 0,
                   stream>>>(conv_out, nullptr, nullptr, nullptr, g, beta, t_off, cur_t, H, nc, ws);
            gdp_chunk_state_scan_kernel<<<static_cast<unsigned int>(H * kGdpChunkVBlks), 128, 0,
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
                       std::size_t workspace_bytes, __nv_bfloat16* fallback_conv_out) {
    if (T <= 0) return;
    const std::int32_t H = gdp_dims::heads(tp);
#ifdef CHONKENGINE_GB10
    constexpr std::int32_t kPanelT = 256;
    const std::int32_t panel_t     = (rec_state_out != nullptr && T > kPanelT) ? kPanelT : T;
#else
    const std::int32_t panel_t     = T;
#endif
    const std::size_t need = gdp_chunk_workspace_bytes(panel_t, H);
    const bool use_fused   = workspace != nullptr && workspace_bytes >= need &&
                             (T >= 32 || fallback_conv_out == nullptr);
    if (use_fused) {
        const std::int32_t out_d = H * kDVal;
        for (std::int32_t t_off = 0; t_off < T; t_off += panel_t) {
            const std::int32_t cur_t = std::min(panel_t, T - t_off);
            const std::int32_t nc    = div_up(cur_t, kGdpChunkT);
            auto ws                  = make_gdp_chunk_workspace(workspace, cur_t, H);
            const float* p_in        = (t_off == 0) ? rec_state_in : rec_state_out;
            gdp_chunk_wy_prep_kernel<true>
                <<<dim3(static_cast<unsigned int>(nc), static_cast<unsigned int>(H)), 128, 0,
                   stream>>>(nullptr, qkv_gate, conv_w, conv_state_in, g, beta, t_off, cur_t, H, nc,
                             ws);
            gdp_chunk_state_scan_kernel<<<static_cast<unsigned int>(H * kGdpChunkVBlks), 128, 0,
                                          stream>>>(
                ws, p_in, rec_state_out, core_out + static_cast<std::int64_t>(t_off) * out_d, cur_t,
                H, nc);
        }
        if (conv_state_out != nullptr) {
            const std::int32_t C  = gdp_dims::conv_channels(tp);
            const std::int32_t ld = gdp_dims::qkv_gate_ld(tp);
            gdp_conv_save_state_kernel<<<div_up(C, 256), 256, 0, stream>>>(
                qkv_gate, conv_state_in, conv_state_out, T, C, ld);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (fallback_conv_out == nullptr) {
        throw std::invalid_argument("gdp_prefill_fused: insufficient workspace and no fallback_conv_out");
    }
    gdp_conv_prefill(qkv_gate, conv_w, conv_state_in, conv_state_out, fallback_conv_out, T, stream,
                     tp);
    gdp_recurrent_prefill(fallback_conv_out, g, beta, rec_state_in, rec_state_out, core_out, T,
                          stream, tp, workspace, workspace_bytes);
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
                              __nv_bfloat16* fallback_conv_out) {
    if (table.num_seqs <= 0) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    std::int32_t max_len = 0;
    for (int i = 0; i < table.num_seqs; ++i) {
        max_len = std::max(max_len, table.seqs[i].length);
    }
    if (max_len <= 0) return;
    const bool use_fused = workspace != nullptr &&
                           workspace_bytes >= gdp_chunk_workspace_bytes_nc(1u, H) &&
                           (max_len >= 32 || fallback_conv_out == nullptr);
    if (use_fused) {
        launch_gdp_prefill_packed_wy<true>(nullptr, qkv_gate, conv_w, g, beta, pool, layer, table,
                                           core_out, stream, workspace, workspace_bytes);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (fallback_conv_out == nullptr) {
        throw std::invalid_argument(
            "gdp_prefill_fused_packed: insufficient workspace and no fallback_conv_out");
    }
    gdp_conv_prefill_packed(qkv_gate, conv_w, pool, layer, table, fallback_conv_out, stream);
    gdp_recurrent_prefill_packed(fallback_conv_out, g, beta, pool, layer, table, core_out, stream,
                                 workspace, workspace_bytes);
}

void gdp_conv_decode(const __nv_bfloat16* qkv_gate, const float* conv_w, const GdpStatePool& pool,
                     std::int32_t layer, const GdpStepControl* control, __nv_bfloat16* conv_out,
                     cudaStream_t stream) {
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    CUDA_CHECK(pdl_launch(gdp_conv_step_kernel<false, false>, dim3(div_up(C, 256)), dim3(256), 0,
                          stream, qkv_gate, conv_w, pool.conv, layer, control, nullptr, nullptr, 1,
                          1, conv_out, C, gdp_dims::qkv_gate_ld(pool.tp)));
}

void gdp_conv_decode_batched(const __nv_bfloat16* qkv_gate, const float* conv_w,
                             const GdpStatePool& pool, std::int32_t layer, std::int32_t B,
                             const std::int32_t* active_slots, __nv_bfloat16* conv_out,
                             cudaStream_t stream) {
    if (B <= 0) return;
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    const dim3 grid(div_up(C, 256), static_cast<unsigned int>(B));
    CUDA_CHECK(pdl_launch(gdp_conv_step_kernel<false, true>, grid, dim3(256), 0, stream, qkv_gate,
                          conv_w, pool.conv, layer, nullptr, active_slots, nullptr, B, 1, conv_out,
                          C, gdp_dims::qkv_gate_ld(pool.tp)));
}

void gdp_recurrent_decode(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdpStatePool& pool, std::int32_t layer,
                          const GdpStepControl* control, __nv_bfloat16* core_out,
                          cudaStream_t stream) {
    const std::int32_t H = gdp_dims::heads(pool.tp);
    CUDA_CHECK(pdl_launch(gdp_recurrent_step_kernel<false, false>,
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
    CUDA_CHECK(pdl_launch(gdp_recurrent_step_kernel<false, true>, grid, dim3(32), 0, stream,
                          conv_out, g, beta, pool.recurrent, layer, nullptr, active_slots,
                          GdpRecords{}, B, 1, core_out, H));
}

void gdp_conv_record(const __nv_bfloat16* qkv_gate, const float* conv_w, const GdpStatePool& pool,
                     std::int32_t layer, const GdpStepControl* control, const GdpRecords& records,
                     std::int32_t T, __nv_bfloat16* conv_out, cudaStream_t stream) {
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    CUDA_CHECK(pdl_launch(gdp_conv_step_kernel<true, false>, dim3(div_up(C, 256)), dim3(256), 0,
                          stream, qkv_gate, conv_w, pool.conv, layer, control, nullptr,
                          records.conv, 1, T, conv_out, C, gdp_dims::qkv_gate_ld(pool.tp)));
}

void gdp_conv_record_batched(const __nv_bfloat16* qkv_gate, const float* conv_w,
                             const GdpStatePool& pool, std::int32_t layer, std::int32_t B,
                             std::int32_t T_per_seq, const std::int32_t* active_slots,
                             const GdpRecords& records, __nv_bfloat16* conv_out,
                             cudaStream_t stream, bool anchor0_in_place) {
    if (B <= 0) return;
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    const dim3 grid(div_up(C, 256), static_cast<unsigned int>(B));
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
    CUDA_CHECK(pdl_launch(gdp_recurrent_step_kernel<true, false>,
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

void gdp_fold(const GdpStatePool& pool, const GdpRecords& records, const GdpStepControl* control,
              std::int32_t width, cudaStream_t stream) {
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    gdp_fold_recurrent_kernel<false><<<dim3(H * kGdpVBlocks, gdp_dims::kLayers), 32, 0, stream>>>(
        pool.recurrent, records, control, nullptr, nullptr, nullptr, 1, H, width);
    gdp_fold_conv_kernel<false><<<dim3(div_up(C, 256), gdp_dims::kLayers), 256, 0, stream>>>(
        pool.conv, records.conv, control, nullptr, nullptr, nullptr, 1, C, width);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_fold_batched(const GdpStatePool& pool, const GdpRecords& records, std::int32_t B,
                      std::int32_t T_per_seq, const std::int32_t* active_slots,
                      const std::int32_t* commit_counts, cudaStream_t stream,
                      const std::int32_t* dst_slots, bool anchor0_in_place) {
    if (B <= 0) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    if (anchor0_in_place) {
        gdp_fold_recurrent_kernel<true, true>
            <<<dim3(H * kGdpVBlocks, gdp_dims::kLayers * B), 32, 0, stream>>>(
                pool.recurrent, records, nullptr, active_slots, dst_slots, commit_counts, B, H,
                T_per_seq);
        gdp_fold_conv_kernel<true, true>
            <<<dim3(div_up(C, 256), gdp_dims::kLayers * B), 256, 0, stream>>>(
                pool.conv, records.conv, nullptr, active_slots, dst_slots, commit_counts, B, C,
                T_per_seq);
    } else {
        gdp_fold_recurrent_kernel<true, false>
            <<<dim3(H * kGdpVBlocks, gdp_dims::kLayers * B), 32, 0, stream>>>(
                pool.recurrent, records, nullptr, active_slots, dst_slots, commit_counts, B, H,
                T_per_seq);
        gdp_fold_conv_kernel<true, false>
            <<<dim3(div_up(C, 256), gdp_dims::kLayers * B), 256, 0, stream>>>(
                pool.conv, records.conv, nullptr, active_slots, dst_slots, commit_counts, B, C,
                T_per_seq);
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
        CUDA_CHECK(pdl_launch(gdp_conv_tree_verify_kernel<true>, dim3(div_up(C, 256)), dim3(256), 0,
                              stream, qkv_gate, conv_w, pool.conv, layer, tree, control,
                              records.conv, conv_out, C, gdp_dims::qkv_gate_ld(pool.tp)));
    } else {
        CUDA_CHECK(pdl_launch(gdp_conv_tree_verify_kernel<false>, dim3(div_up(C, 256)), dim3(256),
                              0, stream, qkv_gate, conv_w, pool.conv, layer, tree, control,
                              records.conv, conv_out, C, gdp_dims::qkv_gate_ld(pool.tp)));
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
        CUDA_CHECK(pdl_launch(gdp_recurrent_tree_verify_kernel<true>,
                              dim3(static_cast<unsigned int>(H * kGdpVBlocks)), dim3(32), 0, stream,
                              conv_out, g, beta, pool.recurrent, layer, tree, control, records,
                              core_out, H));
    } else {
        CUDA_CHECK(pdl_launch(gdp_recurrent_tree_verify_kernel<false>,
                              dim3(static_cast<unsigned int>(H * kGdpVBlocks)), dim3(32), 0, stream,
                              conv_out, g, beta, pool.recurrent, layer, tree, control, records,
                              core_out, H));
    }
}

void gdp_tree_fold(const GdpStatePool& pool, const GdpRecords& records,
                   const SpecTreeCommit* commit, cudaStream_t stream,
                   const GdpStepControl* control, bool anchor0_in_place) {
    if (commit == nullptr) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    if (anchor0_in_place) {
        gdp_tree_fold_recurrent_kernel<true>
            <<<dim3(H * kGdpVBlocks, gdp_dims::kLayers), 32, 0, stream>>>(
                pool.recurrent, records, commit, control, H);
        gdp_tree_fold_conv_kernel<true>
            <<<dim3(div_up(C, 256), gdp_dims::kLayers), 256, 0, stream>>>(
                pool.conv, records.conv, commit, control, C);
    } else {
        gdp_tree_fold_recurrent_kernel<false>
            <<<dim3(H * kGdpVBlocks, gdp_dims::kLayers), 32, 0, stream>>>(
                pool.recurrent, records, commit, control, H);
        gdp_tree_fold_conv_kernel<false>
            <<<dim3(div_up(C, 256), gdp_dims::kLayers), 256, 0, stream>>>(
                pool.conv, records.conv, commit, control, C);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdp_swap_slots(GdpStepControl* control, cudaStream_t stream) {
    gdp_swap_slots_kernel<<<1, 1, 0, stream>>>(control);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::kernels
