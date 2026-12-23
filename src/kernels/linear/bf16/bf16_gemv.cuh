#pragma once

// BF16 weight x BF16 activation CUDA-core GEMV for small T (<= 16), FP32 accumulation. Each warp
// owns RowsPerWarp rows over one K slice; lanes walk K in 8-value (16-byte) packs, so any K that is
// a multiple of 8 (per slice) is accepted, as is any N (rows >= n are not loaded or stored for
// elementwise outputs). K-split warps are reduced in a fixed order (deterministic).

#include "core/model_dims.h"
#include "kernels/common/math.cuh"
#include "kernels/common/memory.cuh"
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

// Each CTA owns two adjacent rows of just one projection. The virtual row
// index spans both matrices, while each output keeps its own leading dimension.
struct Bf16GateDown {
    const __nv_bfloat16* down_proj;
    float* router;
    __nv_bfloat16* h_lat;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        if (row < dims::kExperts) {
            router[token * dims::kExperts + row] = value;
        } else {
            h_lat[token * dims::kExpertLatent + (row - dims::kExperts)] = __float2bfloat16_rn(value);
        }
    }
};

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
            accumulate(xs, kk, wp);
            kk += 256;
            if (kk < k_end) load_weight_packs(kk, wp);
        }
    }

    // Butterfly reduction: every lane holds every total; lane t finishes token t.
    static_assert(Tokens <= 32);
    float totals[RowsPerWarp * Tokens];
    if constexpr (Tokens >= 3 && Tokens <= 8) {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float s4 =
                warp_sum4(acc[r][0], acc[r][1], acc[r][2], Tokens >= 4 ? acc[r][3] : 0.f, lane);
            totals[0 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 0);
            totals[1 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 8);
            totals[2 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 16);
            if constexpr (Tokens >= 4) {
                totals[3 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 24);
            }
            if constexpr (Tokens == 5) {
                totals[4 * RowsPerWarp + r] = warp_sum(acc[r][4]);
            } else if constexpr (Tokens >= 6) {
                const float s8 =
                    warp_sum4(acc[r][4], acc[r][5], Tokens >= 7 ? acc[r][6] : 0.f,
                              Tokens >= 8 ? acc[r][7] : 0.f, lane);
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

template <int Tokens, int RowsPerWarp, int RowWarps, int KSplit, class Output, bool FullTokens = false>
__global__ __launch_bounds__(RowWarps* KSplit * 32) void lbf12_gemv_kernel(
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
    const int slice_k   = k / KSplit;
    const int k_begin   = k_slice * slice_k;
    const int k_end     = k_begin + slice_k;
    const int k_blks    = k >> 5;
    const int k_half    = k >> 1;

    struct Lbf12Pack {
        uint2 sm;
        std::uint32_t ec;
        std::uint32_t eb;
    };

    const auto load_packs = [&](int kk, Lbf12Pack (&pk)[RowsPerWarp]) {
        const int blk = kk >> 5;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int row = row_begin + r;
            if (row < n) {
                const std::uint32_t eb =
                    __ldg(ebase_w + static_cast<std::int64_t>(row) * k_blks + blk);
                pk[r].eb = eb;
                if (eb != 255u) {
                    pk[r].sm = load_lbf12_sm_cg(sm_w + static_cast<std::int64_t>(row) * k + kk);
                    pk[r].ec =
                        load_lbf12_ec_cg(ec_w + static_cast<std::int64_t>(row) * k_half + (kk >> 1));
                }
            } else {
                pk[r].eb = 0u;
                pk[r].sm = make_uint2(0u, 0u);
                pk[r].ec = 0xFFFFFFFFu;
            }
        }
    };

    float acc[RowsPerWarp][Tokens] = {};
    Lbf12Pack pk[RowsPerWarp];
    int kk = k_begin + lane * 8;
    if (kk < k_end) load_packs(kk, pk);
    pdl_wait();
    const __nv_bfloat16* const xs = pdl_coherent(x);

    while (kk < k_end) {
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
                    w[r][i] = __uint_as_float(((s_m & 0x80u) << 24) | (e << 23) | ((s_m & 0x7Fu) << 16));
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
                const int row = row_begin + r;
                const uint4 wp =
                    load_bf16_weight_cg(raw_weight + static_cast<std::int64_t>(row) * k + kk);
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
        kk += 256;
        if (kk < k_end) load_packs(kk, pk);
    }

    static_assert(Tokens <= 32);
    float totals[RowsPerWarp * Tokens];
    if constexpr (Tokens >= 3 && Tokens <= 8) {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float s4 =
                warp_sum4(acc[r][0], acc[r][1], acc[r][2], Tokens >= 4 ? acc[r][3] : 0.f, lane);
            totals[0 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 0);
            totals[1 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 8);
            totals[2 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 16);
            if constexpr (Tokens >= 4) {
                totals[3 * RowsPerWarp + r] = __shfl_sync(kFullWarpMask, s4, 24);
            }
            if constexpr (Tokens == 5) {
                totals[4 * RowsPerWarp + r] = warp_sum(acc[r][4]);
            } else if constexpr (Tokens >= 6) {
                const float s8 =
                    warp_sum4(acc[r][4], acc[r][5], Tokens >= 7 ? acc[r][6] : 0.f,
                              Tokens >= 8 ? acc[r][7] : 0.f, lane);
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
