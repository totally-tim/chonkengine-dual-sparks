// Standalone parity, determinism, boundary-count, skew, and performance test for
// persistent L2-ring W4A8 `moe_prefill` (TP=2 inter=2048 and TP=1 inter=4096, raw and blk8).

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace chonkengine;
using namespace chonkengine::kernels;

constexpr int kE      = dims::kExperts;       // 512
constexpr int kTopK   = dims::kTopK;          // 10
constexpr int kLatent = dims::kExpertLatent;  // 768

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

__device__ __forceinline__ float decode_e2m1(std::uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0xFu];
}

__device__ __forceinline__ float decode_e4m3(std::uint8_t b) {
    __nv_fp8_storage_t s = b;
    return __half2float(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3));
}

// Independent exact FP32 W4A8 reference oracle for selected token IDs:
//   - No grouping, no sorting, no ring buffer, no persistent scheduler, no swizzle, no blk8.
//   - Computes exact block-32 scaled dot products in FP32 matching OCP MXFP8 x MXFP4 spec.
__global__ void ref_moe_w4a8_up_kernel(
    const std::uint8_t* __restrict__ x_q, const std::uint8_t* __restrict__ x_s,
    const std::int32_t* __restrict__ idx, const std::int32_t* __restrict__ sample_toks,
    std::int32_t num_samples, const std::uint8_t* __restrict__ w1,
    const std::uint8_t* __restrict__ w1_scale, std::int32_t inter_dim,
    std::uint8_t* __restrict__ act_q_out, std::uint8_t* __restrict__ act_s_out) {
    // 1 CTA per (sample_idx, k_slot, block32_j): 32 threads = 32 output rows j in one block-32!
    const int s_idx = static_cast<int>(blockIdx.y);
    const int k_sl  = static_cast<int>(blockIdx.z);
    const int blk_j = static_cast<int>(blockIdx.x);
    const int lane  = static_cast<int>(threadIdx.x);  // 0..31
    if (s_idx >= num_samples) return;

    const int tok = sample_toks[s_idx];
    const int e   = idx[tok * kTopK + k_sl];
    const int j   = blk_j * 32 + lane;

    const std::uint8_t* xq_row = x_q + static_cast<std::int64_t>(tok) * kLatent;
    const std::uint8_t* xs_row = x_s + static_cast<std::int64_t>(tok) * 24;
    const std::int64_t wrow    = static_cast<std::int64_t>(e) * inter_dim + j;
    const std::uint8_t* w1_row = w1 + wrow * 384;
    const std::uint8_t* ws_row = w1_scale + wrow * 24;

    float sum = 0.0f;
    for (int kb = 0; kb < 24; ++kb) {
        float blk_dot = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const std::uint8_t wb = w1_row[kb * 16 + i];
            const float w0        = decode_e2m1(wb & 0xFu);
            const float w1v       = decode_e2m1(wb >> 4);
            const float a0        = decode_e4m3(xq_row[kb * 32 + 2 * i]);
            const float a1        = decode_e4m3(xq_row[kb * 32 + 2 * i + 1]);
            blk_dot               = fmaf(a0, w0, blk_dot);
            blk_dot               = fmaf(a1, w1v, blk_dot);
        }
        const float sc = mx::ue8m0_to_f32(xs_row[kb]) * mx::ue8m0_to_f32(ws_row[kb]);
        sum            = fmaf(blk_dot, sc, sum);
    }

    const float act_val = mx::clamped_relu2_f32(sum, dims::kClampedRelu2Max);
    float amax          = fabsf(act_val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float inv_sc          = 0.0f;
    const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(amax, inv_sc);
    const float scaled    = fminf(fmaxf(act_val * inv_sc, -448.0f), 448.0f);
    const std::uint8_t q  = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3));

    const std::int64_t pair = static_cast<std::int64_t>(s_idx) * kTopK + k_sl;
    act_q_out[pair * inter_dim + j] = q;
    if (lane == 0) {
        act_s_out[pair * (inter_dim >> 5) + blk_j] = e8;
    }
}

__global__ void ref_moe_w4a8_down_combine_kernel(
    const std::uint8_t* __restrict__ act_q, const std::uint8_t* __restrict__ act_s,
    const std::int32_t* __restrict__ idx, const float* __restrict__ wts,
    const std::int32_t* __restrict__ sample_toks, std::int32_t num_samples,
    const std::uint8_t* __restrict__ w2, const std::uint8_t* __restrict__ w2_scale,
    std::int32_t inter_dim, bool round_down_bf16, __nv_bfloat16* __restrict__ y_out) {
    // 1 CTA per sample token, 128 threads looping over cols c in 0..767.
    const int s_idx = static_cast<int>(blockIdx.x);
    if (s_idx >= num_samples) return;
    const int tok      = sample_toks[s_idx];
    const int k_blocks = inter_dim >> 5;
    const int row_b    = inter_dim >> 1;

    for (int c = static_cast<int>(threadIdx.x); c < kLatent; c += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
        for (int k_sl = 0; k_sl < kTopK; ++k_sl) {
            const int e             = idx[tok * kTopK + k_sl];
            const float wt          = wts[tok * kTopK + k_sl];
            const std::int64_t pair = static_cast<std::int64_t>(s_idx) * kTopK + k_sl;
            const std::uint8_t* aq  = act_q + pair * inter_dim;
            const std::uint8_t* as  = act_s + pair * k_blocks;
            const std::int64_t wrow = static_cast<std::int64_t>(e) * kLatent + c;
            const std::uint8_t* w2r = w2 + wrow * row_b;
            const std::uint8_t* w2s = w2_scale + wrow * k_blocks;

            float dn = 0.0f;
            for (int kb = 0; kb < k_blocks; ++kb) {
                float blk_dot = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    const std::uint8_t wb = w2r[kb * 16 + i];
                    const float w0        = decode_e2m1(wb & 0xFu);
                    const float w1v       = decode_e2m1(wb >> 4);
                    const float a0        = decode_e4m3(aq[kb * 32 + 2 * i]);
                    const float a1        = decode_e4m3(aq[kb * 32 + 2 * i + 1]);
                    blk_dot               = fmaf(a0, w0, blk_dot);
                    blk_dot               = fmaf(a1, w1v, blk_dot);
                }
                const float sc = mx::ue8m0_to_f32(as[kb]) * mx::ue8m0_to_f32(w2s[kb]);
                dn             = fmaf(blk_dot, sc, dn);
            }
            const float dn_use = round_down_bf16 ? __bfloat162float(__float2bfloat16_rn(dn)) : dn;
            acc                = fmaf(dn_use, wt, acc);
        }
        y_out[static_cast<std::int64_t>(s_idx) * kLatent + c] = __float2bfloat16_rn(acc);
    }
}

struct DiffStats {
    double max_abs   = 0.0;
    double rel_l2    = 0.0;
    int non_finite   = 0;
    int bf16_diff_gt1 = 0;
};

DiffStats compare_outputs(const std::vector<__nv_bfloat16>& ref_samples,
                          const std::vector<__nv_bfloat16>& got_full,
                          const std::vector<std::int32_t>& sample_toks) {
    DiffStats st;
    double num = 0.0, den = 0.0;
    for (std::size_t si = 0; si < sample_toks.size(); ++si) {
        const std::int32_t tok = sample_toks[si];
        for (int c = 0; c < kLatent; ++c) {
            const __nv_bfloat16 rb = ref_samples[si * kLatent + c];
            const __nv_bfloat16 gb = got_full[static_cast<std::size_t>(tok) * kLatent + c];
            const float rf         = __bfloat162float(rb);
            const float gf         = __bfloat162float(gb);
            if (!std::isfinite(rf) || !std::isfinite(gf)) {
                ++st.non_finite;
                continue;
            }
            const double d = std::abs(static_cast<double>(rf) - static_cast<double>(gf));
            st.max_abs     = std::max(st.max_abs, d);
            num += d * d;
            den += static_cast<double>(rf) * static_cast<double>(rf);
            std::uint16_t ru = 0, gu = 0;
            std::memcpy(&ru, &rb, 2);
            std::memcpy(&gu, &gb, 2);
            const int ulp = std::abs(static_cast<int>(ru) - static_cast<int>(gu));
            if (ulp > 1 && d > 1e-4) ++st.bf16_diff_gt1;
        }
    }
    st.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return st;
}

struct SyntheticExperts {
    int inter_dim = 2048;
    DeviceBuffer dw1, dw1s, dw1s_s2, dw2, dw2s;
    DeviceBuffer dw1_blk8, dw2_blk8;
    DeviceBuffer dbias;
    Mxfp4Experts raw{};
    Mxfp4Experts blk8{};
};

// Fill randomized (non-uniform!) MXFP4 expert weights + UE8M0 scales using a fast GPU PRNG
// so every expert, row, and k32 block has distinct values (catching any index/swizzle bug!).
__global__ void fill_random_u8_kernel(std::uint8_t* dst, std::size_t n, std::uint32_t seed,
                                      bool is_scale) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    std::uint64_t x = static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL ^
                      (static_cast<std::uint64_t>(seed) * 0xBF58476D1CE4E5B9ULL);
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 27);
    x *= 0x94D049BB133111EBULL;
    x ^= (x >> 31);
    if (is_scale) {
        // UE8M0 exponents: 93.75% span<=3 (packed w1_scale_s2 fast path) + 6.25% span=4
        // (exercises exact span>3 fallback path!).
        const std::uint64_t row_id = i / 24u;
        const std::uint32_t span   = ((row_id & 15u) == 0u) ? 5u : 4u;
        dst[i] = static_cast<std::uint8_t>(120u + (x % span));
    } else {
        // Avoid -0.0f nibble 0x8 just for cleanliness; use full signed E2M1 range [-6..6].
        dst[i] = static_cast<std::uint8_t>(x & 0xFFu);
    }
}

SyntheticExperts make_experts(int inter_dim, std::uint32_t seed, cudaStream_t stream) {
    SyntheticExperts ex;
    ex.inter_dim              = inter_dim;
    const std::size_t w1_sz   = std::size_t(kE) * inter_dim * 384;
    const std::size_t w1s_sz  = std::size_t(kE) * inter_dim * 24;
    const std::size_t w2_sz   = std::size_t(kE) * kLatent * (inter_dim / 2);
    const std::size_t w2s_sz  = std::size_t(kE) * kLatent * (inter_dim / 32);

    ex.dw1      = DeviceBuffer(w1_sz);
    ex.dw1s     = DeviceBuffer(w1s_sz);
    ex.dw1s_s2  = DeviceBuffer(std::size_t(kE) * inter_dim * sizeof(std::uint64_t));
    ex.dw2      = DeviceBuffer(w2_sz);
    ex.dw2s     = DeviceBuffer(w2s_sz);
    ex.dw1_blk8 = DeviceBuffer(w1_sz);
    ex.dw2_blk8 = DeviceBuffer(w2_sz);

    auto fill = [&](DeviceBuffer& buf, std::uint32_t s, bool sc) {
        const std::size_t blk = (buf.bytes + 255) / 256;
        fill_random_u8_kernel<<<static_cast<unsigned int>(blk), 256, 0, stream>>>(
            static_cast<std::uint8_t*>(buf.p), buf.bytes, s, sc);
    };
    fill(ex.dw1, seed + 1, false);
    fill(ex.dw1s, seed + 2, true);
    fill(ex.dw2, seed + 3, false);
    fill(ex.dw2s, seed + 4, true);

    moe_pack_w1_scale_s2(static_cast<const std::uint8_t*>(ex.dw1s.p), inter_dim,
                         static_cast<std::uint64_t*>(ex.dw1s_s2.p), stream);
    moe_pack_w1_blk8(static_cast<const std::uint8_t*>(ex.dw1.p), inter_dim,
                     static_cast<std::uint8_t*>(ex.dw1_blk8.p), stream);
    moe_pack_w2_blk8(static_cast<const std::uint8_t*>(ex.dw2.p), inter_dim,
                     static_cast<std::uint8_t*>(ex.dw2_blk8.p), stream);

    std::mt19937 rng(seed + 5);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<float> hb(kE);
    for (float& v : hb) v = dist(rng);
    ex.dbias = DeviceBuffer(hb.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(ex.dbias.p, hb.data(), ex.dbias.bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    ex.raw.w1        = static_cast<const std::uint8_t*>(ex.dw1.p);
    ex.raw.w1_scale  = static_cast<const std::uint8_t*>(ex.dw1s.p);
    ex.raw.w2        = static_cast<const std::uint8_t*>(ex.dw2.p);
    ex.raw.w2_scale  = static_cast<const std::uint8_t*>(ex.dw2s.p);
    ex.raw.inter_dim = inter_dim;

    ex.blk8             = ex.raw;
    ex.blk8.w1_blk8     = static_cast<const std::uint8_t*>(ex.dw1_blk8.p);
    ex.blk8.w2_blk8     = static_cast<const std::uint8_t*>(ex.dw2_blk8.p);
    ex.blk8.w1_scale_s2 = static_cast<const std::uint64_t*>(ex.dw1s_s2.p);
    return ex;
}

void run_parity_case(const char* label, int T, int tp_size, const SyntheticExperts& ex,
                     const std::vector<__nv_bfloat16>& hh, const std::vector<float>& hlog,
                     const std::vector<std::int32_t>& sample_toks, cudaStream_t stream,
                     bool check_blk8_and_det = true) {
    DeviceBuffer dh(hh.size() * 2);
    DeviceBuffer dlog(hlog.size() * 4);
    DeviceBuffer dy_raw(static_cast<std::size_t>(T) * kLatent * 2);
    DeviceBuffer dy_raw2(static_cast<std::size_t>(T) * kLatent * 2);
    DeviceBuffer dy_blk8(static_cast<std::size_t>(T) * kLatent * 2);
    DeviceBuffer dws(moe_prefill_workspace_bytes(T, tp_size));

    CUDA_CHECK(cudaMemcpy(dh.p, hh.data(), dh.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dlog.p, hlog.data(), dlog.bytes, cudaMemcpyHostToDevice));
    auto ws = make_moe_prefill_workspace(dws.p, T, tp_size);

    // 1. Run raw weights
    CUDA_CHECK(cudaMemsetAsync(dy_raw.p, 0x5A, dy_raw.bytes, stream));
    moe_prefill(static_cast<const __nv_bfloat16*>(dh.p), static_cast<const float*>(dlog.p),
                static_cast<const float*>(ex.dbias.p), T, ex.raw,
                static_cast<__nv_bfloat16*>(dy_raw.p), ws, stream);

    // 2. Run independent exact W4A8 reference oracle on `sample_toks` using the EXACT same
    //    (ws.idx, ws.wts, ws.x_q, ws.x_s) produced by moe_route + quantize_activations_mxfp8!
    const int ns = static_cast<int>(sample_toks.size());
    DeviceBuffer d_stoks(sample_toks.size() * sizeof(std::int32_t));
    DeviceBuffer d_ref_aq(static_cast<std::size_t>(ns) * kTopK * ex.inter_dim);
    DeviceBuffer d_ref_as(static_cast<std::size_t>(ns) * kTopK * (ex.inter_dim >> 5));
    DeviceBuffer d_ref_y(static_cast<std::size_t>(ns) * kLatent * 2);
    CUDA_CHECK(cudaMemcpyAsync(d_stoks.p, sample_toks.data(), d_stoks.bytes, cudaMemcpyHostToDevice,
                               stream));
    ref_moe_w4a8_up_kernel<<<dim3(static_cast<unsigned int>(ex.inter_dim / 32),
                                  static_cast<unsigned int>(ns), kTopK),
                             32, 0, stream>>>(
        ws.x_q, ws.x_s, ws.idx, static_cast<const std::int32_t*>(d_stoks.p), ns, ex.raw.w1,
        ex.raw.w1_scale, ex.inter_dim, static_cast<std::uint8_t*>(d_ref_aq.p),
        static_cast<std::uint8_t*>(d_ref_as.p));
    ref_moe_w4a8_down_combine_kernel<<<static_cast<unsigned int>(ns), 128, 0, stream>>>(
        static_cast<const std::uint8_t*>(d_ref_aq.p), static_cast<const std::uint8_t*>(d_ref_as.p),
        ws.idx, ws.wts, static_cast<const std::int32_t*>(d_stoks.p), ns, ex.raw.w2,
        ex.raw.w2_scale, ex.inter_dim, /*round_down_bf16=*/true,
        static_cast<__nv_bfloat16*>(d_ref_y.p));

    // 3. Re-run for bit-exact determinism + blk8 layout equivalence proof!
    if (check_blk8_and_det) {
        moe_prefill(static_cast<const __nv_bfloat16*>(dh.p), static_cast<const float*>(dlog.p),
                    static_cast<const float*>(ex.dbias.p), T, ex.raw,
                    static_cast<__nv_bfloat16*>(dy_raw2.p), ws, stream);
        moe_prefill(static_cast<const __nv_bfloat16*>(dh.p), static_cast<const float*>(dlog.p),
                    static_cast<const float*>(ex.dbias.p), T, ex.blk8,
                    static_cast<__nv_bfloat16*>(dy_blk8.p), ws, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> got_raw(static_cast<std::size_t>(T) * kLatent);
    std::vector<__nv_bfloat16> ref_y(static_cast<std::size_t>(ns) * kLatent);
    CUDA_CHECK(cudaMemcpy(got_raw.data(), dy_raw.p, dy_raw.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_y.data(), d_ref_y.p, d_ref_y.bytes, cudaMemcpyDeviceToHost));

    const DiffStats st = compare_outputs(ref_y, got_raw, sample_toks);
    // Exact W4A8 hardware MMA vs scalar FP32 oracle differs ONLY by rare FP32 accumulation-order
    // tie flips at E4M3 quant boundaries (rel_l2 ~ 1e-5..2e-4 vs 0.08 in legacy tests).
    const int total_elems   = ns * kLatent;
    const double gt1_frac   = static_cast<double>(st.bf16_diff_gt1) / total_elems;
    if (st.non_finite != 0 || st.rel_l2 >= 1e-3 || gt1_frac >= 5e-3) {
        std::cerr << "DIAG " << label << " T=" << T << " inter=" << ex.inter_dim
                  << " non_finite=" << st.non_finite << " rel_l2=" << st.rel_l2
                  << " max_abs=" << st.max_abs << " bf16_diff_gt1=" << st.bf16_diff_gt1
                  << " (" << (gt1_frac * 100.0) << "%)\n";
        int shown = 0;
        for (std::size_t si = 0; si < sample_toks.size() && shown < 8; ++si) {
            const std::int32_t tok = sample_toks[si];
            for (int c = 0; c < kLatent && shown < 8; ++c) {
                const __nv_bfloat16 rb = ref_y[si * kLatent + c];
                const __nv_bfloat16 gb = got_raw[static_cast<std::size_t>(tok) * kLatent + c];
                const float rf = __bfloat162float(rb), gf = __bfloat162float(gb);
                const double d = std::abs(double(rf) - double(gf));
                std::uint16_t ru = 0, gu = 0;
                std::memcpy(&ru, &rb, 2);
                std::memcpy(&gu, &gb, 2);
                if (std::abs(int(ru) - int(gu)) > 1 && d > 1e-4) {
                    std::cerr << "  mismatch tok=" << tok << " c=" << c << " ref=" << rf
                              << " (0x" << std::hex << ru << ") got=" << gf << " (0x" << gu
                              << std::dec << ") diff=" << d << "\n";
                    ++shown;
                }
            }
        }
    }
    check(st.non_finite == 0, "non-finite output detected in moe_prefill");
    check(st.rel_l2 < 1e-3, "moe_prefill rel_l2 vs exact W4A8 oracle >= 1e-3");
    check(gt1_frac < 5e-3, "moe_prefill had >= 0.5% elements with >1 BF16 ULP discrepancy");

    if (check_blk8_and_det) {
        std::vector<__nv_bfloat16> tmp(static_cast<std::size_t>(T) * kLatent);
        CUDA_CHECK(cudaMemcpy(tmp.data(), dy_raw2.p, dy_raw2.bytes, cudaMemcpyDeviceToHost));
        check(std::memcmp(got_raw.data(), tmp.data(), dy_raw.bytes) == 0,
              "moe_prefill is NOT bit-exact deterministic across repeated runs!");

        CUDA_CHECK(cudaMemcpy(tmp.data(), dy_blk8.p, dy_blk8.bytes, cudaMemcpyDeviceToHost));
        check(std::memcmp(got_raw.data(), tmp.data(), dy_raw.bytes) == 0,
              "moe_prefill blk8 layout != raw layout bit-for-bit!");
    }

    std::cout << "[PASS] " << label << " T=" << T << " inter=" << ex.inter_dim
              << " samples=" << ns << " rel_l2=" << std::scientific << std::setprecision(3)
              << st.rel_l2 << " max_abs=" << st.max_abs
              << " bit_exact(repeat/blk8)=0\n";
}

std::vector<std::int32_t> make_sample_tokens(int T, int max_samples) {
    std::vector<std::int32_t> toks;
    if (T <= max_samples) {
        toks.resize(T);
        for (int i = 0; i < T; ++i) toks[i] = i;
        return toks;
    }
    for (int i = 0; i < max_samples; ++i) {
        toks.push_back(static_cast<std::int32_t>((static_cast<std::int64_t>(i) * T) / max_samples));
    }
    toks.back() = T - 1;
    return toks;
}

void run_benchmarks(const SyntheticExperts& ex, cudaStream_t stream) {
    for (int dist = 0; dist <= 2; ++dist) {
        const char* name = (dist == 0) ? "balanced-512"
                                       : ((dist == 1) ? "zipf-skewed-512" : "mistral-bimodal-368");
        std::cout << "\n--- MoE Prefill Microbenchmark (inter=" << ex.inter_dim << ", blk8, "
                  << name << ", x28 layers equiv) ---\n";
        for (int T : {512, 1024, 2048, 4096}) {
            std::mt19937 rng(1234 + T);
            std::uniform_real_distribution<float> hdist(-0.8f, 0.8f);
            std::normal_distribution<float> ldist(0.0f, 1.0f);
            std::vector<float> pop(kE, 0.0f);
            if (dist == 0) {
                for (int e = 0; e < 16; ++e) pop[e] = 0.25f;
            } else if (dist == 1) {
                for (int e = 0; e < kE; ++e) {
                    pop[e] = (e < 16) ? 1.1f : ((e < 96) ? 0.45f : ((e < 256) ? 0.0f : -0.45f));
                }
            } else {
                // Real Mistral 5 Nano power-law profile (~368 active, p50~7, p99~1400, max~2800).
                for (int e = 0; e < kE; ++e) {
                    if (e < 5)        pop[e] = 3.8f;
                    else if (e < 35)  pop[e] = 2.4f;
                    else if (e < 85)  pop[e] = 1.4f;
                    else if (e < 190) pop[e] = 0.35f;
                    else if (e < 368) pop[e] = -0.35f;
                    else              pop[e] = -8.0f;
                }
            }

        std::vector<__nv_bfloat16> hh(static_cast<std::size_t>(T) * kLatent);
        std::vector<float> hlog(static_cast<std::size_t>(T) * kE);
        for (auto& v : hh) v = __float2bfloat16_rn(hdist(rng));
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < kE; ++e) hlog[static_cast<std::size_t>(t) * kE + e] = ldist(rng) + pop[e];
        }

        DeviceBuffer dh(hh.size() * 2), dlog(hlog.size() * 4), dy(hh.size() * 2),
            dws(moe_prefill_workspace_bytes(T, 2));
        CUDA_CHECK(cudaMemcpy(dh.p, hh.data(), dh.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dlog.p, hlog.data(), dlog.bytes, cudaMemcpyHostToDevice));
        auto ws = make_moe_prefill_workspace(dws.p, T, 2);

        for (int w = 0; w < 3; ++w) {
            moe_prefill(static_cast<const __nv_bfloat16*>(dh.p), static_cast<const float*>(dlog.p),
                        static_cast<const float*>(ex.dbias.p), T, ex.blk8,
                        static_cast<__nv_bfloat16*>(dy.p), ws, stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        constexpr int kIters = 10;
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < kIters; ++it) {
            moe_prefill(static_cast<const __nv_bfloat16*>(dh.p), static_cast<const float*>(dlog.p),
                        static_cast<const float*>(ex.dbias.p), T, ex.blk8,
                        static_cast<__nv_bfloat16*>(dy.p), ws, stream);
        }
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        const double per_layer = static_cast<double>(ms) / kIters;
        const double x28_ms    = per_layer * 28.0;
        const double eff_gbps  = 23.958 / (x28_ms * 1e-3);
        std::cout << "  T=" << std::setw(4) << T
                  << " | 1L=" << std::fixed << std::setprecision(3) << per_layer << " ms"
                  << " | x28=" << std::setprecision(2) << x28_ms << " ms"
                  << " | wt_eff_bw=" << std::setprecision(1) << eff_gbps << " GB/s\n";
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Negative control: confirm compare_outputs catches a corrupted output.
    {
        std::vector<__nv_bfloat16> ref(kLatent, __float2bfloat16_rn(1.0f));
        std::vector<__nv_bfloat16> bad = ref;
        bad[17]                        = __float2bfloat16_rn(1.25f);
        const auto st                  = compare_outputs(ref, bad, {0});
        check(st.rel_l2 >= 1e-3 && st.bf16_diff_gt1 > 0,
              "negative control failed to trip rel_l2 >= 1e-3 threshold");
        std::cout << "[PASS] negative control caught injected mismatch (rel_l2=" << st.rel_l2
                  << ", max_abs=" << st.max_abs << ")\n";
    }

    auto ex_tp2 = make_experts(/*inter_dim=*/2048, /*seed=*/42, stream);

    // 1. Standard T sweep across T = 1, 16, 64, 128, 512, 1024, 2048, 4096 (TP=2, inter=2048).
    for (int T : {1, 16, 64, 128, 512, 1024, 2048, 4096}) {
        std::mt19937 rng(1000 + T);
        std::uniform_real_distribution<float> hdist(-0.75f, 0.75f);
        std::normal_distribution<float> ldist(0.0f, 1.5f);

        std::vector<__nv_bfloat16> hh(static_cast<std::size_t>(T) * kLatent);
        std::vector<float> hlog(static_cast<std::size_t>(T) * kE);
        for (auto& v : hh) v = __float2bfloat16_rn(hdist(rng));
        for (auto& v : hlog) v = ldist(rng);

        const auto samples = make_sample_tokens(T, (T <= 256) ? T : 128);
        run_parity_case("uniform_tp2", T, 2, ex_tp2, hh, hlog, samples, stream);
    }

    // 2. Exact boundary expert counts {1..200} at T=1050 (Serpentine TM64) and T=2560 (Bimodal 3-Tier).
    for (int T_min : {1050, 2560}) {
        const std::vector<int> target_counts = {
            1, 2, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 80, 95, 96, 97, 127, 128, 129, 144,
            160, 191, 192, 193, 199, 200};
        std::vector<std::vector<int>> tok_experts;
        int max_c = *std::max_element(target_counts.begin(), target_counts.end());
        int total_slots = 0;
        for (int c : target_counts) total_slots += c;
        const int T = std::max({T_min, max_c, (total_slots + kTopK - 1) / kTopK});
        tok_experts.resize(T);

        // Assign each engineered expert e_idx to `c` distinct tokens with smallest current load.
        std::vector<int> order(T);
        for (int i = 0; i < T; ++i) order[i] = i;
        for (std::size_t ei = 0; ei < target_counts.size(); ++ei) {
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return tok_experts[a].size() < tok_experts[b].size();
            });
            for (int r = 0; r < target_counts[ei]; ++r) {
                tok_experts[order[r]].push_back(static_cast<int>(ei));
            }
        }
        // Fill remaining slots up to kTopK with distinct experts >= 100.
        int fill_e = 100;
        for (int t = 0; t < T; ++t) {
            while (static_cast<int>(tok_experts[t].size()) < kTopK) {
                tok_experts[t].push_back(fill_e);
                fill_e = 100 + ((fill_e - 100 + 1) % 300);
            }
        }

        std::mt19937 rng(777 + T);
        std::uniform_real_distribution<float> hdist(-0.6f, 0.6f);
        std::vector<__nv_bfloat16> hh(static_cast<std::size_t>(T) * kLatent);
        std::vector<float> hlog(static_cast<std::size_t>(T) * kE, -20.0f);
        for (auto& v : hh) v = __float2bfloat16_rn(hdist(rng));
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < kTopK; ++k) {
                hlog[static_cast<std::size_t>(t) * kE + tok_experts[t][k]] = 8.0f - 0.1f * k;
            }
        }
        run_parity_case("boundary_counts_1_to_200", T, 2, ex_tp2, hh, hlog,
                        make_sample_tokens(T, 128), stream);
    }

    // 3. Adversarial skewed routing (T=2048 Serpentine + T=3072 Bimodal 3-Tier, Zipf hot experts).
    for (int T : {2048, 3072}) {
        std::mt19937 rng(888 + T);
        std::uniform_real_distribution<float> hdist(-0.8f, 0.8f);
        std::normal_distribution<float> ldist(0.0f, 1.0f);
        std::vector<__nv_bfloat16> hh(static_cast<std::size_t>(T) * kLatent);
        std::vector<float> hlog(static_cast<std::size_t>(T) * kE);
        for (auto& v : hh) v = __float2bfloat16_rn(hdist(rng));
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < kE; ++e) {
                const float skew = (e < 8) ? 2.2f : ((e < 32) ? 1.1f : ((e < 128) ? 0.3f : -1.0f));
                hlog[static_cast<std::size_t>(t) * kE + e] = ldist(rng) + skew;
            }
        }
        run_parity_case("skewed_zipf_tp2", T, 2, ex_tp2, hh, hlog, make_sample_tokens(T, 128),
                        stream);
    }

    // 4. Extreme 100% routing collapse (all tokens pick exact same 10 experts -> count == T!).
    for (int T : {512, 1050, 2560}) {
        std::mt19937 rng(999 + T);
        std::uniform_real_distribution<float> hdist(-0.5f, 0.5f);
        std::vector<__nv_bfloat16> hh(static_cast<std::size_t>(T) * kLatent);
        std::vector<float> hlog(static_cast<std::size_t>(T) * kE, -20.0f);
        for (auto& v : hh) v = __float2bfloat16_rn(hdist(rng));
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < kTopK; ++k) {
                hlog[static_cast<std::size_t>(t) * kE + k * 7] = 10.0f - 0.1f * k;
            }
        }
        run_parity_case("collapse_10_experts", T, 2, ex_tp2, hh, hlog, make_sample_tokens(T, 96),
                        stream);
    }

    // 5. TP=1 (inter_dim=4096, streaming W2 scales ScalePreload=false) across all 3 regimes.
    {
        auto ex_tp1 = make_experts(/*inter_dim=*/4096, /*seed=*/77, stream);
        for (int T : {64, 512, 1536, 2560}) {
            std::mt19937 rng(2000 + T);
            std::uniform_real_distribution<float> hdist(-0.5f, 0.5f);
            std::normal_distribution<float> ldist(0.0f, 1.5f);
            std::vector<__nv_bfloat16> hh(static_cast<std::size_t>(T) * kLatent);
            std::vector<float> hlog(static_cast<std::size_t>(T) * kE);
            for (auto& v : hh) v = __float2bfloat16_rn(hdist(rng));
            for (auto& v : hlog) v = ldist(rng);
            run_parity_case("uniform_tp1", T, 1, ex_tp1, hh, hlog, make_sample_tokens(T, 64),
                            stream);
        }
    }

    if (do_bench) {
        run_benchmarks(ex_tp2, stream);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::cout << "ALL MOE PREFILL TESTS PASSED!\n";
    return 0;
}
