#pragma once

// BF16 weight x BF16 activation CUDA-core GEMV for small T (<= 16), FP32 accumulation. Each warp
// owns RowsPerWarp rows over one K slice; lanes walk K in 8-value (16-byte) packs, so any K that is
// a multiple of 8 (per slice) is accepted, as is any N (rows >= n are not loaded or stored for
// elementwise outputs). K-split warps are reduced in a fixed order (deterministic).

#include "core/model_dims.h"
#include "kernels/common/math.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/linear/linear_output.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <type_traits>

namespace chonkengine::kernels::detail {

struct Bf16IdentityRows {
    __device__ __forceinline__ int weight_row(int row_begin, int local_row) const {
        return row_begin + local_row;
    }
};

// Pair rows: local rows below RowsPerBranch are gate rows, the rest the matching up rows.
template <int RowsPerBranch>
struct Bf16PairRows {
    int intermediate;
    __device__ __forceinline__ int weight_row(int row_begin, int local_row) const {
        return row_begin + (local_row % RowsPerBranch) +
               (local_row >= RowsPerBranch ? intermediate : 0);
    }
};

struct Bf16UnitScale {
    __device__ __forceinline__ float operator()(int) const { return 1.0F; }
};

__device__ __forceinline__ uint4 load_bf16_weight_cg(const __nv_bfloat16* p) {
    uint4 v;
    asm volatile("ld.global.cg.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// Each CTA owns two adjacent rows of just one projection (or 8 rows/warp in MMA mode).
// The virtual row index spans both matrices [0..512) = gate, [512..1280) = down_proj.
struct Bf16GateDown {
    const __nv_bfloat16* down_proj;
    const std::uint8_t* down_sm    = nullptr;
    const std::uint8_t* down_ec    = nullptr;
    const std::uint8_t* down_ebase = nullptr;
    float* router                  = nullptr;
    __nv_bfloat16* h_lat           = nullptr;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        if (row < dims::kExperts) {
            router[static_cast<std::int64_t>(token) * dims::kExperts + row] = value;
        } else {
            h_lat[static_cast<std::int64_t>(token) * dims::kExpertLatent + (row - dims::kExperts)] =
                __float2bfloat16_rn(value);
        }
    }
};

// Fused GDP decay + beta gating epilogue (bit-exact match to gdp_gating_kernel):
//   row in [0, H)    -> g_out[t * H + row]           = -expf(A_log[row]) * softplus(v + dt_bias[row])
//   row in [H, 4*H)  -> beta_out[t * 3*H + (row-H)]  = sigmoid(v)
struct GdpDecayBetaGatingOutput {
    const float* A_log;
    const float* dt_bias;
    float* g_out;
    float* beta_out;
    std::int32_t H;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        if (row < H) {
            const float x  = value + dt_bias[row];
            const float sp = (x <= 20.0f) ? log1pf(__expf(x)) : x;
            g_out[static_cast<std::int64_t>(token) * H + row] = -expf(A_log[row]) * sp;
        } else {
            beta_out[static_cast<std::int64_t>(token) * (3 * H) + (row - H)] =
                1.0f / (1.0f + __expf(-value));
        }
    }
};

// Exact 4x4 uint32_t register transpose across thr_in_g = 0..3 (4 adjacent lanes in a warp).
// Lane t holds row t = {u0, u1, u2, u3}; outputs col t = {o0, o1, o2, o3} with zero SMEM.
__device__ __forceinline__ void transpose_4x4_u32(std::uint32_t u0, std::uint32_t u1,
                                                  std::uint32_t u2, std::uint32_t u3,
                                                  int thr_in_g,
                                                  std::uint32_t& o0, std::uint32_t& o1,
                                                  std::uint32_t& o2, std::uint32_t& o3) {
    const std::uint32_t x0 = __shfl_xor_sync(kFullWarpMask, (thr_in_g & 2) ? u0 : u2, 2);
    const std::uint32_t x1 = __shfl_xor_sync(kFullWarpMask, (thr_in_g & 2) ? u1 : u3, 2);
    const std::uint32_t v0 = (thr_in_g & 2) ? x0 : u0;
    const std::uint32_t v1 = (thr_in_g & 2) ? x1 : u1;
    const std::uint32_t v2 = (thr_in_g & 2) ? u2 : x0;
    const std::uint32_t v3 = (thr_in_g & 2) ? u3 : x1;
    const std::uint32_t y0 = __shfl_xor_sync(kFullWarpMask, (thr_in_g & 1) ? v0 : v1, 1);
    const std::uint32_t y1 = __shfl_xor_sync(kFullWarpMask, (thr_in_g & 1) ? v2 : v3, 1);
    o0                     = (thr_in_g & 1) ? y0 : v0;
    o1                     = (thr_in_g & 1) ? v1 : y0;
    o2                     = (thr_in_g & 1) ? y1 : v2;
    o3                     = (thr_in_g & 1) ? v3 : y1;
}

// A 3072-column projection split six ways has two 256-column steps per warp.
// Issue both immutable weight packs before waiting for the activation producer.
template <int Tokens, int RowsPerWarp, int RowWarps, int KSplit, class Output, class RowPolicy,
          bool PairRows, bool FullTokens = false, bool TwoPacks = false>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    std::int32_t n, std::int32_t k, std::int32_t live_tokens, Output output,
    RowPolicy row_policy) {
    if constexpr (FullTokens) live_tokens = Tokens;
    constexpr int kStoredPerWarp = PairRows ? RowsPerWarp / 2 : RowsPerWarp;
    using Reduce                 = WarpKSplitReduce<KSplit, RowWarps, RowsPerWarp * Tokens>;
    __shared__ typename Reduce::Storage reduce_storage;

    pdl_trigger();
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int row_warp  = warp % RowWarps;
    const int k_slice   = warp / RowWarps;
    const int row_begin = (static_cast<int>(blockIdx.x) * RowWarps + row_warp) * kStoredPerWarp;
    const int row_limit = PairRows ? n / 2 : n;
    if constexpr (TwoPacks) {
        static_assert(KSplit == 6 && RowWarps == 1 && dims::kHidden == KSplit * 512);
        k = dims::kHidden;
    }
    const int slice_k = k / KSplit;
    const int k_begin = k_slice * slice_k;
    const int k_end   = k_begin + slice_k;

    const auto load_weight_packs = [&](int kk, uint4 (&wp)[RowsPerWarp]) {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int row = row_policy.weight_row(row_begin, r);
            if constexpr (std::is_same_v<Output, Bf16GateDown>) {
                static_assert(TwoPacks && RowsPerWarp == 2 && dims::kExperts % 2 == 0 &&
                              dims::kExpertLatent % 2 == 0);
                const bool gate = row_begin < dims::kExperts;
                const auto* w   = gate ? weight : output.down_proj;
                const int local = gate ? row : row - dims::kExperts;
                wp[r] = load_bf16_weight_cg(w + local * k + kk);
            } else {
                wp[r] = make_uint4(0, 0, 0, 0);
                if (PairRows || row < n) {
                    wp[r] = load_bf16_weight_cg(weight + static_cast<std::int64_t>(row) * k + kk);
                }
            }
        }
    };

    float acc[RowsPerWarp][Tokens] = {};
    const auto accumulate = [&](const __nv_bfloat16* xs, int kk, const uint4 (&wp)[RowsPerWarp]) {
        float w[RowsPerWarp][8];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float2 a = bf16x2_bits_to_float2(wp[r].x);
            const float2 b = bf16x2_bits_to_float2(wp[r].y);
            const float2 c = bf16x2_bits_to_float2(wp[r].z);
            const float2 d = bf16x2_bits_to_float2(wp[r].w);
            w[r][0] = a.x, w[r][1] = a.y, w[r][2] = b.x, w[r][3] = b.y;
            w[r][4] = c.x, w[r][5] = c.y, w[r][6] = d.x, w[r][7] = d.y;
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int source = FullTokens ? t : (t < live_tokens ? t : live_tokens - 1);
            const uint4 packed =
                load_vec<uint4>(xs + static_cast<std::int64_t>(source) * k + kk);
            const float2 a = bf16x2_bits_to_float2(packed.x);
            const float2 b = bf16x2_bits_to_float2(packed.y);
            const float2 c = bf16x2_bits_to_float2(packed.z);
            const float2 d = bf16x2_bits_to_float2(packed.w);
            const float v[8] = {a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y};
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r][t] = fmaf(w[r][i], v[i], acc[r][t]);
            }
        }
    };

    uint4 wp[RowsPerWarp];
    int kk = k_begin + lane * 8;
    if constexpr (TwoPacks) {
        uint4 second[RowsPerWarp];
        load_weight_packs(kk, wp);
        load_weight_packs(kk + 256, second);
        pdl_wait();
        const auto* xs = pdl_coherent(x);
        accumulate(xs, kk, wp);
        accumulate(xs, kk + 256, second);
    } else {
        if (kk < k_end) load_weight_packs(kk, wp);
        pdl_wait();
        const auto* xs = pdl_coherent(x);
        while (kk < k_end) {
            uint4 next_wp[RowsPerWarp];
            const int kk_next = kk + 256;
            if (kk_next < k_end) load_weight_packs(kk_next, next_wp);
            accumulate(xs, kk, wp);
            kk = kk_next;
            if (kk < k_end) {
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) wp[r] = next_wp[r];
            }
        }
    }

    // Butterfly reduction: every lane holds every total; lane t finishes token t.
    static_assert(Tokens <= 32);
    float totals[RowsPerWarp * Tokens];
    if constexpr (Tokens >= 3 && Tokens <= 8) {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float a3 = [&] {
                if constexpr (Tokens >= 4) return acc[r][3];
                else return 0.f;
            }();
            const float s4 = warp_sum4(acc[r][0], acc[r][1], acc[r][2], a3, lane);
            totals[0 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 0);
            totals[1 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 8);
            totals[2 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 16);
            if constexpr (Tokens >= 4) {
                totals[3 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 24);
            }
            if constexpr (Tokens == 5) {
                totals[4 * RowsPerWarp + r] = warp_sum(acc[r][4]);
            } else if constexpr (Tokens >= 6) {
                const float a6 = [&] {
                    if constexpr (Tokens >= 7) return acc[r][6];
                    else return 0.f;
                }();
                const float a7 = [&] {
                    if constexpr (Tokens >= 8) return acc[r][7];
                    else return 0.f;
                }();
                const float s8 = warp_sum4(acc[r][4], acc[r][5], a6, a7, lane);
                totals[4 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s8, 0);
                totals[5 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s8, 8);
                if constexpr (Tokens >= 7) {
                    totals[6 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s8, 16);
                }
                if constexpr (Tokens >= 8) {
                    totals[7 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s8, 24);
                }
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) totals[t * RowsPerWarp + r] = warp_sum(acc[r][t]);
        }
    }
    if (!Reduce::template run<true>(reduce_storage, row_warp, k_slice, lane, totals)) return;
    if (row_begin >= row_limit) return;
    float row_totals[RowsPerWarp];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        if (lane == t) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) row_totals[r] = totals[t * RowsPerWarp + r];
        }
    }
    if (lane < Tokens && (FullTokens || lane < live_tokens)) {
        finish_token<PairRows>(output, row_policy, Bf16UnitScale{}, row_begin, lane, row_totals, n);
    }
}

// Bit-exact (0-ULP, memcmp == 0) LBF12 GEMV for T <= 16: identical warp/KSplit accumulation
// order to bf16_gemv_kernel with 23.4% less DRAM traffic (12.25 vs 16 bits/wt).
__device__ __forceinline__ uint2 load_lbf12_sm_cg(const std::uint8_t* p) {
    uint2 v;
    asm volatile("ld.global.cg.L2::256B.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t load_lbf12_ec_cg(const std::uint8_t* p) {
    std::uint32_t v;
    asm volatile("ld.global.cg.L2::256B.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

template <int Tokens, int RowsPerWarp, int RowWarps, int KSplit, class Output,
          bool FullTokens = false, bool TwoPacks = false>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void lbf12_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ raw_weight,
    const std::uint8_t* __restrict__ sm_w, const std::uint8_t* __restrict__ ec_w,
    const std::uint8_t* __restrict__ ebase_w, std::int32_t n, std::int32_t k,
    std::int32_t live_tokens, Output output) {
    if constexpr (FullTokens) live_tokens = Tokens;
    using Reduce = WarpKSplitReduce<KSplit, RowWarps, RowsPerWarp * Tokens>;
    __shared__ typename Reduce::Storage reduce_storage;

    pdl_trigger();
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int row_warp  = warp % RowWarps;
    const int k_slice   = warp / RowWarps;
    const int row_begin = (static_cast<int>(blockIdx.x) * RowWarps + row_warp) * RowsPerWarp;
    if constexpr (TwoPacks) {
        static_assert(KSplit == 6 && RowWarps == 1 && dims::kHidden == KSplit * 512);
        k = dims::kHidden;
    }
    const int slice_k = k / KSplit;
    const int k_begin = k_slice * slice_k;
    const int k_end   = k_begin + slice_k;
    const int k_blks  = k >> 5;
    const int k_half  = k >> 1;

    struct Lbf12Pack {
        uint2 sm;
        std::uint32_t ec;
        std::uint32_t eb;
    };

    // Issue eb, sm, and ec unconditionally in parallel (0 DRAM RTT stall between eb and sm/ec).
    const auto load_packs = [&](int kk, Lbf12Pack (&pk)[RowsPerWarp]) {
        const int blk = kk >> 5;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int row = row_begin + r;
            if constexpr (std::is_same_v<Output, Bf16GateDown>) {
                static_assert(TwoPacks && RowsPerWarp == 2 && dims::kExperts % 2 == 0 &&
                              dims::kExpertLatent % 2 == 0);
                const bool gate        = row_begin < dims::kExperts;
                const std::int64_t loc = gate ? row : (row - dims::kExperts);
                const auto* sm_p       = gate ? sm_w : output.down_sm;
                const auto* ec_p       = gate ? ec_w : output.down_ec;
                const auto* eb_p       = gate ? ebase_w : output.down_ebase;
                pk[r].eb               = __ldg(eb_p + loc * k_blks + blk);
                pk[r].sm               = load_lbf12_sm_cg(sm_p + loc * k + kk);
                pk[r].ec               = load_lbf12_ec_cg(ec_p + loc * k_half + (kk >> 1));
            } else if (row < n) {
                const std::int64_t r64 = row;
                pk[r].eb               = __ldg(ebase_w + r64 * k_blks + blk);
                pk[r].sm               = load_lbf12_sm_cg(sm_w + r64 * k + kk);
                pk[r].ec               = load_lbf12_ec_cg(ec_w + r64 * k_half + (kk >> 1));
            } else {
                pk[r].eb = 0u;
                pk[r].sm = make_uint2(0u, 0u);
                pk[r].ec = 0xFFFFFFFFu;
            }
        }
    };

    float acc[RowsPerWarp][Tokens] = {};
    const auto accumulate = [&](const __nv_bfloat16* xs, int kk, const Lbf12Pack (&pk)[RowsPerWarp]) {
        float w[RowsPerWarp][8];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::uint32_t eb = pk[r].eb;
            if (eb != 255u) {
                const std::uint32_t sm_lo = pk[r].sm.x;
                const std::uint32_t sm_hi = pk[r].sm.y;
                const std::uint32_t ec    = pk[r].ec;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const std::uint32_t s_m = (sm_lo >> (i * 8)) & 0xFFu;
                    const std::uint32_t d   = (ec >> (i * 4)) & 0xFu;
                    const std::uint32_t e   = (d == 15u) ? 0u : (eb - d);
                    w[r][i] =
                        __uint_as_float(((s_m & 0x80u) << 24) | (e << 23) | ((s_m & 0x7Fu) << 16));
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const std::uint32_t s_m = (sm_hi >> (i * 8)) & 0xFFu;
                    const std::uint32_t d   = (ec >> ((i + 4) * 4)) & 0xFu;
                    const std::uint32_t e   = (d == 15u) ? 0u : (eb - d);
                    w[r][i + 4] =
                        __uint_as_float(((s_m & 0x80u) << 24) | (e << 23) | ((s_m & 0x7Fu) << 16));
                }
            } else {
                uint4 wp;
                if constexpr (std::is_same_v<Output, Bf16GateDown>) {
                    const bool gate        = row_begin < dims::kExperts;
                    const std::int64_t loc = gate ? (row_begin + r) : (row_begin + r - dims::kExperts);
                    const auto* raw_p      = gate ? raw_weight : output.down_proj;
                    wp                     = load_bf16_weight_cg(raw_p + loc * k + kk);
                } else {
                    const int row = row_begin + r;
                    wp = load_bf16_weight_cg(raw_weight + static_cast<std::int64_t>(row) * k + kk);
                }
                const float2 a = bf16x2_bits_to_float2(wp.x);
                const float2 b = bf16x2_bits_to_float2(wp.y);
                const float2 c = bf16x2_bits_to_float2(wp.z);
                const float2 d = bf16x2_bits_to_float2(wp.w);
                w[r][0] = a.x, w[r][1] = a.y, w[r][2] = b.x, w[r][3] = b.y;
                w[r][4] = c.x, w[r][5] = c.y, w[r][6] = d.x, w[r][7] = d.y;
            }
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int source = FullTokens ? t : (t < live_tokens ? t : live_tokens - 1);
            const uint4 packed =
                load_vec<uint4>(xs + static_cast<std::int64_t>(source) * k + kk);
            const float2 a   = bf16x2_bits_to_float2(packed.x);
            const float2 b   = bf16x2_bits_to_float2(packed.y);
            const float2 c   = bf16x2_bits_to_float2(packed.z);
            const float2 d   = bf16x2_bits_to_float2(packed.w);
            const float v[8] = {a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y};
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r][t] = fmaf(w[r][i], v[i], acc[r][t]);
            }
        }
    };

    Lbf12Pack pk[RowsPerWarp];
    int kk = k_begin + lane * 8;
    if constexpr (TwoPacks) {
        Lbf12Pack second[RowsPerWarp];
        load_packs(kk, pk);
        load_packs(kk + 256, second);
        pdl_wait();
        const __nv_bfloat16* const xs = pdl_coherent(x);
        accumulate(xs, kk, pk);
        accumulate(xs, kk + 256, second);
    } else {
        if (kk < k_end) load_packs(kk, pk);
        pdl_wait();
        const __nv_bfloat16* const xs = pdl_coherent(x);
        while (kk < k_end) {
            Lbf12Pack next_pk[RowsPerWarp];
            const int kk_next = kk + 256;
            if (kk_next < k_end) load_packs(kk_next, next_pk);
            accumulate(xs, kk, pk);
            kk = kk_next;
            if (kk < k_end) {
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) pk[r] = next_pk[r];
            }
        }
    }

    static_assert(Tokens <= 32);
    float totals[RowsPerWarp * Tokens];
    if constexpr (Tokens >= 3 && Tokens <= 8) {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float a3 = [&] {
                if constexpr (Tokens >= 4) return acc[r][3];
                else return 0.f;
            }();
            const float s4 = warp_sum4(acc[r][0], acc[r][1], acc[r][2], a3, lane);
            totals[0 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 0);
            totals[1 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 8);
            totals[2 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 16);
            if constexpr (Tokens >= 4) {
                totals[3 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 24);
            }
            if constexpr (Tokens == 5) {
                totals[4 * RowsPerWarp + r] = warp_sum(acc[r][4]);
            } else if constexpr (Tokens >= 6) {
                const float a6 = [&] {
                    if constexpr (Tokens >= 7) return acc[r][6];
                    else return 0.f;
                }();
                const float a7 = [&] {
                    if constexpr (Tokens >= 8) return acc[r][7];
                    else return 0.f;
                }();
                const float s8 = warp_sum4(acc[r][4], acc[r][5], a6, a7, lane);
                totals[4 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s8, 0);
                totals[5 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s8, 8);
                if constexpr (Tokens >= 7) {
                    totals[6 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s8, 16);
                }
                if constexpr (Tokens >= 8) {
                    totals[7 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s8, 24);
                }
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) totals[t * RowsPerWarp + r] = warp_sum(acc[r][t]);
        }
    }
    if (!Reduce::template run<true>(reduce_storage, row_warp, k_slice, lane, totals)) return;
    if (row_begin >= n) return;
    float row_totals[RowsPerWarp];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        if (lane == t) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) row_totals[r] = totals[t * RowsPerWarp + r];
        }
    }
    if (lane < Tokens && (FullTokens || lane < live_tokens)) {
        finish_token<false>(output, Bf16IdentityRows{}, Bf16UnitScale{}, row_begin, lane, row_totals,
                            n);
    }
}

// 16-lane sub-warp GEMV specialized for K == 384 (TP=2 routed up_proj):
// 2 rows/warp x 4 warps = 8 rows/CTA (384 CTAs = 8x48 SMs), 3 full 128-elem steps,
// 100% lane utilization, 0 SMEM, 0 __syncthreads(), bit-exact between raw BF16 and LBF12!
template <int Tokens, int RowWarps, class Output, bool FullTokens, bool UseLbf12>
__global__ __launch_bounds__(RowWarps * 32) void bf16_gemv_k384_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ raw_weight,
    const std::uint8_t* __restrict__ sm_w, const std::uint8_t* __restrict__ ec_w,
    const std::uint8_t* __restrict__ ebase_w, std::int32_t n, std::int32_t live_tokens,
    Output output) {
    static_assert(Tokens <= 16);
    if constexpr (FullTokens) live_tokens = Tokens;
    constexpr int kK     = 384;
    constexpr int kBlks  = kK >> 5;  // 12
    constexpr int kHalf  = kK >> 1;  // 192

    pdl_trigger();
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int sub_warp = lane >> 4;  // 0 or 1
    const int lane16   = lane & 15;  // 0..15
    const int row      = (static_cast<int>(blockIdx.x) * RowWarps + warp) * 2 + sub_warp;
    const bool valid   = (row < n);
    const std::int64_t r64 = row;

    struct Lbf12Pack {
        uint2 sm;
        std::uint32_t ec;
        std::uint32_t eb;
    };

    const auto load_raw = [&](int kk) -> uint4 {
        return valid ? load_bf16_weight_cg(raw_weight + r64 * kK + kk) : make_uint4(0u, 0u, 0u, 0u);
    };
    const auto load_lbf = [&](int kk) -> Lbf12Pack {
        Lbf12Pack p;
        if (valid) {
            p.eb = __ldg(ebase_w + r64 * kBlks + (kk >> 5));
            p.sm = load_lbf12_sm_cg(sm_w + r64 * kK + kk);
            p.ec = load_lbf12_ec_cg(ec_w + r64 * kHalf + (kk >> 1));
        } else {
            p.eb = 0u;
            p.sm = make_uint2(0u, 0u);
            p.ec = 0xFFFFFFFFu;
        }
        return p;
    };

    const int kk0 = lane16 * 8;
    const int kk1 = kk0 + 128;
    const int kk2 = kk0 + 256;

    uint4 rw0, rw1;
    Lbf12Pack lp0, lp1;
    if constexpr (UseLbf12) {
        lp0 = load_lbf(kk0);
        lp1 = load_lbf(kk1);
    } else {
        rw0 = load_raw(kk0);
        rw1 = load_raw(kk1);
    }

    pdl_wait();
    const __nv_bfloat16* const xs = pdl_coherent(x);

    uint4 rw2;
    Lbf12Pack lp2;
    if constexpr (UseLbf12) lp2 = load_lbf(kk2);
    else                    rw2 = load_raw(kk2);

    float acc[Tokens] = {};
    auto step_raw = [&](int kk, uint4 wp) {
        const float2 a = bf16x2_bits_to_float2(wp.x);
        const float2 b = bf16x2_bits_to_float2(wp.y);
        const float2 c = bf16x2_bits_to_float2(wp.z);
        const float2 d = bf16x2_bits_to_float2(wp.w);
        const float w[8] = {a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y};
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int src = FullTokens ? t : (t < live_tokens ? t : live_tokens - 1);
            const uint4 xp = load_vec<uint4>(xs + static_cast<std::int64_t>(src) * kK + kk);
            const float2 xa = bf16x2_bits_to_float2(xp.x);
            const float2 xb = bf16x2_bits_to_float2(xp.y);
            const float2 xc = bf16x2_bits_to_float2(xp.z);
            const float2 xd = bf16x2_bits_to_float2(xp.w);
            acc[t] = fmaf(w[0], xa.x, acc[t]);
            acc[t] = fmaf(w[1], xa.y, acc[t]);
            acc[t] = fmaf(w[2], xb.x, acc[t]);
            acc[t] = fmaf(w[3], xb.y, acc[t]);
            acc[t] = fmaf(w[4], xc.x, acc[t]);
            acc[t] = fmaf(w[5], xc.y, acc[t]);
            acc[t] = fmaf(w[6], xd.x, acc[t]);
            acc[t] = fmaf(w[7], xd.y, acc[t]);
        }
    };
    auto step_lbf = [&](int kk, const Lbf12Pack& p) {
        if (p.eb == 255u) {
            step_raw(kk, load_raw(kk));
            return;
        }
        float w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t s_m = (p.sm.x >> (i * 8)) & 0xFFu;
            const std::uint32_t d   = (p.ec >> (i * 4)) & 0xFu;
            const std::uint32_t e   = (d == 15u) ? 0u : (p.eb - d);
            w[i] = __uint_as_float(((s_m & 0x80u) << 24) | (e << 23) | ((s_m & 0x7Fu) << 16));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t s_m = (p.sm.y >> (i * 8)) & 0xFFu;
            const std::uint32_t d   = (p.ec >> ((i + 4) * 4)) & 0xFu;
            const std::uint32_t e   = (d == 15u) ? 0u : (p.eb - d);
            w[i + 4] = __uint_as_float(((s_m & 0x80u) << 24) | (e << 23) | ((s_m & 0x7Fu) << 16));
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int src = FullTokens ? t : (t < live_tokens ? t : live_tokens - 1);
            const uint4 xp = load_vec<uint4>(xs + static_cast<std::int64_t>(src) * kK + kk);
            const float2 xa = bf16x2_bits_to_float2(xp.x);
            const float2 xb = bf16x2_bits_to_float2(xp.y);
            const float2 xc = bf16x2_bits_to_float2(xp.z);
            const float2 xd = bf16x2_bits_to_float2(xp.w);
            acc[t] = fmaf(w[0], xa.x, acc[t]);
            acc[t] = fmaf(w[1], xa.y, acc[t]);
            acc[t] = fmaf(w[2], xb.x, acc[t]);
            acc[t] = fmaf(w[3], xb.y, acc[t]);
            acc[t] = fmaf(w[4], xc.x, acc[t]);
            acc[t] = fmaf(w[5], xc.y, acc[t]);
            acc[t] = fmaf(w[6], xd.x, acc[t]);
            acc[t] = fmaf(w[7], xd.y, acc[t]);
        }
    };

    if constexpr (UseLbf12) {
        step_lbf(kk0, lp0);
        step_lbf(kk1, lp1);
        step_lbf(kk2, lp2);
    } else {
        step_raw(kk0, rw0);
        step_raw(kk1, rw1);
        step_raw(kk2, rw2);
    }

    float my_val = 0.0f;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float sum = warp_sum<16>(acc[t]);
        if (lane16 == t) my_val = sum;
    }
    if (valid && lane16 < Tokens && (FullTokens || lane16 < live_tokens)) {
        output.store(row, lane16, my_val);
    }
}

__device__ __forceinline__ int bf16_swiz16(int row, int byte_col) {
    return byte_col ^ (((row >> 1) & 3) << 4);
}

// Zero-workspace BF16 / LBF12 Tensor Core MMA kernel (m16n8k16, FP32 accumulate) for 9 <= T <= 32.
// Decodes LBF12 directly to exact BF16x2 registers + 4-shuffle transpose (0 SMEM for B!) so
// UseLbf12=true and UseLbf12=false execute the exact same Tensor Core MMA instructions (0-ULP!).
template <int MTiles, int RowWarps, int KSplit, class Output, bool UseLbf12>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void lbf12_mma_small_m_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ raw_weight,
    const std::uint8_t* __restrict__ sm_w, const std::uint8_t* __restrict__ ec_w,
    const std::uint8_t* __restrict__ ebase_w, std::int32_t n, std::int32_t k,
    std::int32_t live_tokens, Output output) {
    constexpr int kBM = MTiles * 16;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int row_warp  = warp / KSplit;
    const int k_slice   = warp % KSplit;
    const int tid_in_ks = row_warp * 32 + lane;
    const int group_id  = lane >> 2;  // 0..7
    const int thr_in_g  = lane & 3;   // 0..3

    const int cta_n_base = static_cast<int>(blockIdx.x) * RowWarps * 8;
    if (head_tile_inactive(output, cta_n_base, RowWarps * 8)) return;
    const int n_base = cta_n_base + row_warp * 8;

    pdl_trigger();

    const int b_row      = n_base + group_id;
    const bool b_valid   = (b_row < n);
    const int k_blks     = k >> 5;
    const int k_half     = k >> 1;
    const int k_step     = KSplit * 32;
    const int num_iter   = (k + k_step - 1) / k_step;

    const __nv_bfloat16* raw_ptr = raw_weight;
    const std::uint8_t* sm_ptr   = sm_w;
    const std::uint8_t* ec_ptr   = ec_w;
    const std::uint8_t* eb_ptr   = ebase_w;
    std::int64_t loc_row         = b_row;
    if constexpr (std::is_same_v<Output, Bf16GateDown>) {
        static_assert(dims::kExperts % 8 == 0 && dims::kExpertLatent % 8 == 0);
        const bool is_gate = (n_base < dims::kExperts);
        if (!is_gate) {
            raw_ptr = output.down_proj;
            sm_ptr  = output.down_sm;
            ec_ptr  = output.down_ec;
            eb_ptr  = output.down_ebase;
            loc_row = b_row - dims::kExperts;
        }
    }

    struct Lbf12Reg {
        uint2 sm;
        std::uint32_t ec;
        std::uint32_t eb;
    };

    const auto load_w_raw = [&](int k0) -> uint4 {
        if (!b_valid || k0 >= k) return make_uint4(0u, 0u, 0u, 0u);
        return load_bf16_weight_cg(raw_ptr + loc_row * k + k0 + thr_in_g * 8);
    };
    const auto load_w_lbf = [&](int k0) -> Lbf12Reg {
        Lbf12Reg r;
        if (!b_valid || k0 >= k) {
            r.eb = 0u;
            r.sm = make_uint2(0u, 0u);
            r.ec = 0xFFFFFFFFu;
            return r;
        }
        const int kk = k0 + thr_in_g * 8;
        r.eb         = __ldg(eb_ptr + loc_row * k_blks + (k0 >> 5));
        r.sm         = load_lbf12_sm_cg(sm_ptr + loc_row * k + kk);
        r.ec         = load_lbf12_ec_cg(ec_ptr + loc_row * k_half + (kk >> 1));
        return r;
    };

    const int k0_init = k_slice * 32;
    uint4 b_raw_cur   = make_uint4(0u, 0u, 0u, 0u);
    Lbf12Reg b_lbf_cur{};
    if constexpr (UseLbf12) b_lbf_cur = load_w_lbf(k0_init);
    else                    b_raw_cur = load_w_raw(k0_init);

    pdl_wait();
    const __nv_bfloat16* const xs = pdl_coherent(x);

    union SmemMma {
        struct {
            alignas(16) std::uint8_t sA[2][KSplit][kBM][64];
        } k;
        float red[(KSplit > 1 ? KSplit - 1 : 1)][RowWarps][MTiles][16][8];
    };
    __shared__ SmemMma smem;

    auto load_sa = [&](int buf, int k0) {
        const bool k_ok = (k0 < k);
#pragma unroll
        for (int i = tid_in_ks; i < kBM * 4; i += RowWarps * 32) {
            const int r       = i >> 2;
            const int c_elems = (i & 3) * 8;
            const int c_bytes = (i & 3) * 16;
            const uint4 v     = (k_ok && r < live_tokens)
                                    ? load_vec<uint4>(xs + static_cast<std::int64_t>(r) * k + k0 + c_elems)
                                    : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.k.sA[buf][k_slice][r][bf16_swiz16(r, c_bytes)]) = v;
        }
    };

    load_sa(0, k0_init);
    __syncthreads();

    float acc[MTiles][4];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    int buf = 0;
    for (int it = 0; it < num_iter; ++it) {
        const int k0          = it * k_step + k0_init;
        const int k_nx        = k0 + k_step;
        const bool has_next   = (it + 1 < num_iter);

        uint4 b_raw_nx   = make_uint4(0u, 0u, 0u, 0u);
        Lbf12Reg b_lbf_nx{};
        if (has_next) {
            if constexpr (UseLbf12) b_lbf_nx = load_w_lbf(k_nx);
            else                    b_raw_nx = load_w_raw(k_nx);
            load_sa(buf ^ 1, k_nx);
        }

        if (k0 < k) {
            std::uint32_t u0, u1, u2, u3;
            if constexpr (UseLbf12) {
                if (b_lbf_cur.eb != 255u) {
                    const std::uint32_t eb = b_lbf_cur.eb;
                    auto dec2 = [&](std::uint32_t sm_w32, std::uint32_t ec_shift, int pair_idx) {
                        const std::uint32_t sm0 = (sm_w32 >> (pair_idx * 16)) & 0xFFu;
                        const std::uint32_t sm1 = (sm_w32 >> (pair_idx * 16 + 8)) & 0xFFu;
                        const std::uint32_t d0  = (b_lbf_cur.ec >> (ec_shift + pair_idx * 8)) & 0xFu;
                        const std::uint32_t d1  = (b_lbf_cur.ec >> (ec_shift + pair_idx * 8 + 4)) & 0xFu;
                        const std::uint32_t e0  = (d0 == 15u) ? 0u : (eb - d0);
                        const std::uint32_t e1  = (d1 == 15u) ? 0u : (eb - d1);
                        const std::uint32_t bf0 = ((sm0 & 0x80u) << 8) | (e0 << 7) | (sm0 & 0x7Fu);
                        const std::uint32_t bf1 = ((sm1 & 0x80u) << 8) | (e1 << 7) | (sm1 & 0x7Fu);
                        return bf0 | (bf1 << 16);
                    };
                    u0 = dec2(b_lbf_cur.sm.x, 0u, 0);
                    u1 = dec2(b_lbf_cur.sm.x, 0u, 1);
                    u2 = dec2(b_lbf_cur.sm.y, 16u, 0);
                    u3 = dec2(b_lbf_cur.sm.y, 16u, 1);
                } else {
                    const uint4 wp = load_w_raw(k0);
                    u0             = wp.x;
                    u1             = wp.y;
                    u2             = wp.z;
                    u3             = wp.w;
                }
            } else {
                u0 = b_raw_cur.x;
                u1 = b_raw_cur.y;
                u2 = b_raw_cur.z;
                u3 = b_raw_cur.w;
            }

            std::uint32_t b0_k0, b1_k0, b0_k1, b1_k1;
            transpose_4x4_u32(u0, u1, u2, u3, thr_in_g, b0_k0, b1_k0, b0_k1, b1_k1);

#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int m_base = mt * 16;
                const int a_r    = m_base + (lane & 15);
                const int a_c0   = (lane >> 4) * 16;
                const int a_c1   = 32 + a_c0;
                std::uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&smem.k.sA[buf][k_slice][a_r][bf16_swiz16(a_r, a_c0)]));
                mma_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, b0_k0,
                         b1_k0);
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&smem.k.sA[buf][k_slice][a_r][bf16_swiz16(a_r, a_c1)]));
                mma_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, b0_k1,
                         b1_k1);
            }
        }

        if (has_next) {
            if constexpr (UseLbf12) b_lbf_cur = b_lbf_nx;
            else                    b_raw_cur = b_raw_nx;
            __syncthreads();
            buf ^= 1;
        }
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            const int m0 = mt * 16 + group_id;
            const int m1 = m0 + 8;
            const int n0 = n_base + thr_in_g * 2;
            const int n1 = n0 + 1;
            if (m0 < live_tokens) {
                if (n0 < n) output.store(n0, m0, acc[mt][0]);
                if (n1 < n) output.store(n1, m0, acc[mt][1]);
            }
            if (m1 < live_tokens) {
                if (n0 < n) output.store(n0, m1, acc[mt][2]);
                if (n1 < n) output.store(n1, m1, acc[mt][3]);
            }
        }
    } else {
        __syncthreads();  // all warps finished reading smem.k.sA before union reuse
        if (k_slice > 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                smem.red[k_slice - 1][row_warp][mt][group_id][thr_in_g * 2]         = acc[mt][0];
                smem.red[k_slice - 1][row_warp][mt][group_id][thr_in_g * 2 + 1]     = acc[mt][1];
                smem.red[k_slice - 1][row_warp][mt][group_id + 8][thr_in_g * 2]     = acc[mt][2];
                smem.red[k_slice - 1][row_warp][mt][group_id + 8][thr_in_g * 2 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (k_slice == 0) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                float v0 = acc[mt][0], v1 = acc[mt][1], v2 = acc[mt][2], v3 = acc[mt][3];
#pragma unroll
                for (int ks = 0; ks < KSplit - 1; ++ks) {
                    v0 += smem.red[ks][row_warp][mt][group_id][thr_in_g * 2];
                    v1 += smem.red[ks][row_warp][mt][group_id][thr_in_g * 2 + 1];
                    v2 += smem.red[ks][row_warp][mt][group_id + 8][thr_in_g * 2];
                    v3 += smem.red[ks][row_warp][mt][group_id + 8][thr_in_g * 2 + 1];
                }
                const int m0 = mt * 16 + group_id;
                const int m1 = m0 + 8;
                const int n0 = n_base + thr_in_g * 2;
                const int n1 = n0 + 1;
                if (m0 < live_tokens) {
                    if (n0 < n) output.store(n0, m0, v0);
                    if (n1 < n) output.store(n1, m0, v1);
                }
                if (m1 < live_tokens) {
                    if (n0 < n) output.store(n0, m1, v2);
                    if (n1 < n) output.store(n1, m1, v3);
                }
            }
        }
    }
}

// Applies an epilogue policy to an FP32 GEMM result acc [T][n] (one thread per stored unit:
// row, pair, or 4-row group).
template <class Output, bool PairRows>
__global__ __launch_bounds__(256) void bf16_epilogue_kernel(const float* __restrict__ acc,
                                                            std::int32_t n, std::int32_t units,
                                                            Output output) {
    const int unit  = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    if (unit >= units) return;
    const float* row = acc + static_cast<std::int64_t>(token) * n;
    if constexpr (PairRows) {
        output.store_pair(unit, token, row[unit], row[unit + n / 2]);
    } else if constexpr (output_row_group<Output>() == 4) {
        output.store_group4(unit * 4, token, load_vec<float4>(row + unit * 4));
    } else {
        output.store(unit, token, row[unit]);
    }
}

} // namespace chonkengine::kernels::detail
