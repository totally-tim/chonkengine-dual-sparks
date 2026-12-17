// Gated DeltaProduct (GDP, num_householder = 3) superkernels for Mistral 5 Nano.
// Every head's FP32 state S[64][128] = 8192 floats lives in 32 registers/thread across a
// 256-thread CTA (64 v-rows x 4 k-lanes), eliminating all intermediate state DRAM traffic!

#include "kernels/gdp/gdp.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>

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
    const __nv_bfloat16* z_ptr = qkv_gate + t * qkv_gate_ld + conv_c + h * kDVal;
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

// -----------------------------------------------------------------------------
// 3. Causal Depthwise Conv1d (width 4) + SiLU.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void gdp_conv_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ conv_w,
    const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
    __nv_bfloat16* __restrict__ conv_out, std::int32_t T, std::int32_t C, std::int32_t ld) {
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;

    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];

    float h0 = state_in ? __bfloat162float(state_in[0 * C + c]) : 0.0f;
    float h1 = state_in ? __bfloat162float(state_in[1 * C + c]) : 0.0f;
    float h2 = state_in ? __bfloat162float(state_in[2 * C + c]) : 0.0f;

    for (std::int32_t t = 0; t < T; ++t) {
        const float x = __bfloat162float(qkv_gate[static_cast<std::int64_t>(t) * ld + c]);
        const float y = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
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

__global__ __launch_bounds__(256) void gdp_conv_prefill_packed_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_pool, std::int32_t layer, GdpPackedSeqTable table,
    __nv_bfloat16* __restrict__ conv_out, std::int32_t C, std::int32_t ld) {
    const int seq_idx    = static_cast<int>(blockIdx.y);
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (seq_idx >= table.num_seqs || c >= C) return;

    const GdpPackedSeqDesc d = table.seqs[seq_idx];
    const std::size_t layer_stride = static_cast<std::size_t>(kHist) * C;
    const std::size_t slot_stride  = static_cast<std::size_t>(gdp_dims::kLayers) * layer_stride;
    __nv_bfloat16* st = conv_pool + static_cast<std::size_t>(d.active_slot) * slot_stride +
                        static_cast<std::size_t>(layer) * layer_stride;

    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];

    float h0 = d.cold_start ? 0.0f : __bfloat162float(st[0 * C + c]);
    float h1 = d.cold_start ? 0.0f : __bfloat162float(st[1 * C + c]);
    float h2 = d.cold_start ? 0.0f : __bfloat162float(st[2 * C + c]);

    for (std::int32_t i = 0; i < d.length; ++i) {
        const std::int64_t t = d.offset + i;
        const float x        = __bfloat162float(qkv_gate[t * ld + c]);
        const float y        = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        conv_out[t * C + c]  = __float2bfloat16_rn(silu_f32(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    st[0 * C + c] = __float2bfloat16_rn(h0);
    st[1 * C + c] = __float2bfloat16_rn(h1);
    st[2 * C + c] = __float2bfloat16_rn(h2);
}

// Decode (T=1 in-place) & Verify Record (T=1..16 non-mutating) — supports single & batched!
template <bool RecordMode, bool Batched>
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

    float h0 = __bfloat162float(st[0 * C + c]);
    float h1 = __bfloat162float(st[1 * C + c]);
    float h2 = __bfloat162float(st[2 * C + c]);

    const __nv_bfloat16* qg = pdl_coherent(qkv_gate);
    const std::int32_t T    = RecordMode ? T_per_seq : 1;

    for (std::int32_t t = 0; t < T; ++t) {
        const std::int64_t row = static_cast<std::int64_t>(b) * T + t;
        const __nv_bfloat16 xb = qg[row * ld + c];
        const float x          = __bfloat162float(xb);
        const float y          = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        conv_out[row * C + c]  = __float2bfloat16_rn(silu_f32(y));
        if constexpr (RecordMode) {
            const std::size_t rec_col =
                (static_cast<std::size_t>(b) * gdp_dims::kLayers + layer) * kMaxW + t;
            rec_conv[rec_col * C + c] = xb;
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

// -----------------------------------------------------------------------------
// 4. Register-Resident 1-Warp Zero-Barrier Gated DeltaProduct Recurrence Core.
//    Block: 32 threads (1 warp) = 8 v-rows x 4 k-lanes (each thread holds 32 floats of S[v_row]).
//    Grid: H * 8 CTAs (96 CTAs at TP=2 -> 100% SM occupancy on GB10, 0 __syncthreads()!).
// -----------------------------------------------------------------------------
constexpr int kGdpVBlocks = kDVal / 8;  // 8 CTAs per head (8 v-rows per 32-thread warp CTA)

__device__ __forceinline__ void load_norm_vec128_warp(
    const __nv_bfloat16* __restrict__ src, float* s_vec, int lane) {
    const uint2 raw          = *reinterpret_cast<const uint2*>(src + lane * 4);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0          = __bfloat1622float2(p2[0]);
    const float2 f1          = __bfloat1622float2(p2[1]);
    const float sq           = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
    const float inv          = rsqrtf(sq + kL2Eps);
    *reinterpret_cast<float4*>(s_vec + lane * 4) =
        make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
    __syncwarp();
}

// Apply one full token (decay + 3 Householder updates + q-read) to register-resident S_reg[32].
// Zero __syncthreads(): single-warp lockstep with coalesced uint2 + float4 SMEM loads.
__device__ __forceinline__ void gdp_step_token_warp(
    float (&S_reg)[32], const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr, const __nv_bfloat16* __restrict__ v_ptr,
    float g_log, const float* __restrict__ beta3, __nv_bfloat16* __restrict__ o_ptr,
    float* s_qk, int lane, int v_row, int k_lane) {
    const float decay = __expf(g_log);
#pragma unroll
    for (int j = 0; j < 32; ++j) S_reg[j] *= decay;

    // 3 consecutive Householder rank-1 delta-rule updates:
#pragma unroll
    for (int u = 0; u < kNH; ++u) {
        load_norm_vec128_warp(k_ptr + u * kDKey, s_qk, lane);
        const float v_val  = __bfloat162float(v_ptr[u * kDVal + v_row]);
        const float4* kp4  = reinterpret_cast<const float4*>(s_qk + k_lane * 32);
        float4 kv[8];
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kv[i] = kp4[i];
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
    const float4* qp4 = reinterpret_cast<const float4*>(s_qk + k_lane * 32);
    float out_dot     = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 qv = qp4[i];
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

template <bool RecordMode, bool Batched>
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
            if (v_blk == 0) {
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
    }

    if constexpr (!RecordMode) {
        float4* dp = reinterpret_cast<float4*>(st + head_off);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dp[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1], S_reg[i * 4 + 2], S_reg[i * 4 + 3]);
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Speculative Fold: replay [0, commit) records into destination slot across ALL 32 layers!
// -----------------------------------------------------------------------------
template <bool Batched>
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
    if (commit == 0 && src_slot == dst_slot) return;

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

    for (std::int32_t t = 0; t < commit; ++t) {
        const std::size_t col    = (static_cast<std::size_t>(b) * gdp_dims::kLayers + layer) * kMaxW + t;
        const __nv_bfloat16* k_p = records.key + col * k_dim + h * (kNH * kDKey);
        const __nv_bfloat16* v_p = records.value + col * v_dim + h * (kNH * kDVal);
        const float* rg          = records.gate + (col * H + h) * 4;
        const float decay        = __expf(rg[0]);
#pragma unroll
        for (int j = 0; j < 32; ++j) S_reg[j] *= decay;

#pragma unroll
        for (int u = 0; u < kNH; ++u) {
            load_norm_vec128_warp(k_p + u * kDKey, s_qk, lane);
            const float v_val = __bfloat162float(v_p[u * kDVal + v_row]);
            const float4* kp4 = reinterpret_cast<const float4*>(s_qk + k_lane * 32);
            float4 kv[8];
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] = kp4[i];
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

template <bool Batched>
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
    if (commit == 0 && src_slot == dst_slot) return;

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
    for (std::int32_t t = 0; t < commit; ++t) {
        h0 = h1;
        h1 = h2;
        h2 = rec_conv[(base_col + t) * C + c];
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

void gdp_conv_prefill(const __nv_bfloat16* qkv_gate, const float* conv_w,
                      const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
                      __nv_bfloat16* conv_out, std::int32_t T, cudaStream_t stream,
                      std::int32_t tp) {
    if (T <= 0) return;
    const std::int32_t C = gdp_dims::conv_channels(tp);
    gdp_conv_prefill_kernel<<<div_up(C, 256), 256, 0, stream>>>(
        qkv_gate, conv_w, state_in, state_out, conv_out, T, C, gdp_dims::qkv_gate_ld(tp));
    CUDA_CHECK(cudaGetLastError());
}

void gdp_recurrent_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                           const float* state_in, float* state_out, __nv_bfloat16* core_out,
                           std::int32_t T, cudaStream_t stream, std::int32_t tp) {
    if (T <= 0) return;
    const std::int32_t H = gdp_dims::heads(tp);
    gdp_recurrent_prefill_kernel<<<static_cast<unsigned int>(H * kGdpVBlocks), 32, 0, stream>>>(
        conv_out, g, beta, state_in, state_out, core_out, T, H);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_conv_prefill_packed(const __nv_bfloat16* qkv_gate, const float* conv_w,
                             const GdpStatePool& pool, std::int32_t layer,
                             const GdpPackedSeqTable& table, __nv_bfloat16* conv_out,
                             cudaStream_t stream) {
    if (table.num_seqs <= 0) return;
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    const dim3 grid(div_up(C, 256), static_cast<unsigned int>(table.num_seqs));
    gdp_conv_prefill_packed_kernel<<<grid, 256, 0, stream>>>(
        qkv_gate, conv_w, pool.conv, layer, table, conv_out, C, gdp_dims::qkv_gate_ld(pool.tp));
    CUDA_CHECK(cudaGetLastError());
}

void gdp_recurrent_prefill_packed(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdpStatePool& pool, std::int32_t layer,
                                  const GdpPackedSeqTable& table, __nv_bfloat16* core_out,
                                  cudaStream_t stream) {
    if (table.num_seqs <= 0) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const dim3 grid(static_cast<unsigned int>(H * kGdpVBlocks),
                    static_cast<unsigned int>(table.num_seqs));
    gdp_recurrent_prefill_packed_kernel<<<grid, 32, 0, stream>>>(
        conv_out, g, beta, pool.recurrent, layer, table, core_out, H);
    CUDA_CHECK(cudaGetLastError());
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
                             cudaStream_t stream) {
    if (B <= 0) return;
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    const dim3 grid(div_up(C, 256), static_cast<unsigned int>(B));
    CUDA_CHECK(pdl_launch(gdp_conv_step_kernel<true, true>, grid, dim3(256), 0, stream, qkv_gate,
                          conv_w, pool.conv, layer, nullptr, active_slots, records.conv, B,
                          T_per_seq, conv_out, C, gdp_dims::qkv_gate_ld(pool.tp)));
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
                                  cudaStream_t stream) {
    if (B <= 0) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const dim3 grid(static_cast<unsigned int>(H * kGdpVBlocks), static_cast<unsigned int>(B));
    CUDA_CHECK(pdl_launch(gdp_recurrent_step_kernel<true, true>, grid, dim3(32), 0, stream,
                          conv_out, g, beta, pool.recurrent, layer, nullptr, active_slots, records,
                          B, T_per_seq, core_out, H));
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
                      const std::int32_t* dst_slots) {
    if (B <= 0) return;
    const std::int32_t H = gdp_dims::heads(pool.tp);
    const std::int32_t C = gdp_dims::conv_channels(pool.tp);
    gdp_fold_recurrent_kernel<true><<<dim3(H * kGdpVBlocks, gdp_dims::kLayers * B), 32, 0, stream>>>(
        pool.recurrent, records, nullptr, active_slots, dst_slots, commit_counts, B, H, T_per_seq);
    gdp_fold_conv_kernel<true><<<dim3(div_up(C, 256), gdp_dims::kLayers * B), 256, 0, stream>>>(
        pool.conv, records.conv, nullptr, active_slots, dst_slots, commit_counts, B, C, T_per_seq);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_swap_slots(GdpStepControl* control, cudaStream_t stream) {
    gdp_swap_slots_kernel<<<1, 1, 0, stream>>>(control);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::kernels
