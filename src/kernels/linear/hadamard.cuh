#pragma once

// Block-diagonal Walsh-Hadamard + Bent Rademacher sign transform (D * H_b, b in {32, 64, 128})
// shared across NVFP4 load-time weight quantization and runtime in-register activation transforms.
//
// Mathematical identity (for any block size b in {32, 64, 128}):
//   T(v) = (1 / sqrt(b)) * H_b * (D_b * v)
//   <T(x), T(w)> == <x, w>
// At load time we store Q_nv4(T(w)) and fold the second (1 / sqrt(b)) factor into row_scales,
// so runtime kernels compute unscaled H_b * (D_b * x) in registers with zero extra scaling ops.
//
// Sign masks D_b have optimal flat / semi-bent Walsh spectra (verified exact):
//   b = 32:  mask = 0xC9FA390Au (unique |W| in {0, 8})
//   b = 64:  lo   = 0xC369F05Au, hi = 0x339900AAu (lo ^ hi = 0xF0F0F0F0u, exact Bent |W| == 8!)
//   b = 128: sub0 = 0xC369F05Au, flip (e & 4) on s0, flip (e & 1) on s1 (unique |W| in {0, 16})

#include <cstdint>

namespace chonkengine::kernels {

template <int HBlock>
__host__ __device__ __forceinline__ constexpr float hadamard_inv_sqrt() noexcept {
    static_assert(HBlock == 0 || HBlock == 32 || HBlock == 64 || HBlock == 128);
    if constexpr (HBlock == 32) {
        return 0.17677669529663688f;  // 1 / sqrt(32)
    } else if constexpr (HBlock == 64) {
        return 0.125f;  // 1 / sqrt(64) = 2^-3 (exact power of two)
    } else if constexpr (HBlock == 128) {
        return 0.08838834764831844f;  // 1 / sqrt(128)
    } else {
        return 1.0f;
    }
}

template <int HBlock>
__host__ __device__ __forceinline__ bool hadamard_sign_neg(int idx) noexcept {
    static_assert(HBlock == 32 || HBlock == 64 || HBlock == 128);
    const int e = idx & 31;
    if constexpr (HBlock == 32) {
        return ((0xC9FA390Au >> e) & 1u) != 0u;
    } else if constexpr (HBlock == 64) {
        const std::uint32_t base = (0xC369F05Au >> e) & 1u;
        const std::uint32_t s1   = static_cast<std::uint32_t>((idx >> 5) & 1);
        const std::uint32_t flip = s1 & static_cast<std::uint32_t>((e >> 2) & 1);
        return (base ^ flip) != 0u;
    } else {
        const std::uint32_t base  = (0xC369F05Au >> e) & 1u;
        const std::uint32_t s1    = static_cast<std::uint32_t>((idx >> 5) & 1);
        const std::uint32_t s2    = static_cast<std::uint32_t>((idx >> 6) & 1);
        const std::uint32_t flip1 = s1 & static_cast<std::uint32_t>((e >> 2) & 1);
        const std::uint32_t flip2 = s2 & static_cast<std::uint32_t>(e & 1);
        return (base ^ flip1 ^ flip2) != 0u;
    }
}

__device__ __forceinline__ void fwht8_inplace(float (&v)[8]) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i];
        const float b = v[i + 1];
        v[i]          = a + b;
        v[i + 1]      = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i]     = a0 + b0;
        v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1;
        v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i];
        const float b = v[i + 4];
        v[i]          = a + b;
        v[i + 4]      = a - b;
    }
}

__device__ __forceinline__ void fwht32_inplace(float (&v)[32]) {
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
#pragma unroll
        for (int base = 0; base < 32; base += step * 2) {
#pragma unroll
            for (int j = 0; j < step; ++j) {
                const float a   = v[base + j];
                const float b   = v[base + j + step];
                v[base + j]     = a + b;
                v[base + j + step] = a - b;
            }
        }
    }
}

// Transform HBlock elements distributed across (HBlock / 8) consecutive lanes (8 elems/lane).
// Computes unscaled H_b * (D_b * v); caller scales by hadamard_inv_sqrt<HBlock>() when needed.
template <int HBlock>
__device__ __forceinline__ void hadamard_transform_8_per_lane(float (&v)[8], int sub_in_block,
                                                              unsigned warp_mask = 0xffffffffu) {
    static_assert(HBlock == 32 || HBlock == 64 || HBlock == 128);
    const int base_idx = sub_in_block * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (hadamard_sign_neg<HBlock>(base_idx + i)) v[i] = -v[i];
    }
    fwht8_inplace(v);
#pragma unroll
    for (int stride = 1; stride < (HBlock / 8); stride <<= 1) {
        const bool is_hi = (sub_in_block & stride) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = __shfl_xor_sync(warp_mask, v[i], stride);
            v[i]              = is_hi ? (other - v[i]) : (v[i] + other);
        }
    }
}

// Transform HBlock elements distributed across (HBlock / 32) consecutive lanes (32 elems/lane).
// Computes unscaled H_b * (D_b * v); bit-identical mathematically to hadamard_transform_8_per_lane.
template <int HBlock>
__device__ __forceinline__ void hadamard_transform_32_per_lane(float (&v)[32], int sub_in_block,
                                                               unsigned warp_mask = 0xffffffffu) {
    static_assert(HBlock == 32 || HBlock == 64 || HBlock == 128);
    const int base_idx = sub_in_block * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        if (hadamard_sign_neg<HBlock>(base_idx + i)) v[i] = -v[i];
    }
    fwht32_inplace(v);
#pragma unroll
    for (int stride = 1; stride < (HBlock / 32); stride <<= 1) {
        const bool is_hi = (sub_in_block & stride) != 0;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float other = __shfl_xor_sync(warp_mask, v[i], stride);
            v[i]              = is_hi ? (other - v[i]) : (v[i] + other);
        }
    }
}

}  // namespace chonkengine::kernels
