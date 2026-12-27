#pragma once

// Hardware-native OCP Microscaling (MX) Tensor Core MMA primitives for NVIDIA Blackwell
// (sm_120a / sm_121a, CUDA >= 13.0, PTX >= 8.7):
//   - MXFP8 x MXFP8: mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0
//   - MXFP8 x MXFP4: mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0
// Plus exact UE8M0 helper conversions and Clamped Squared-ReLU activation.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace chonkengine::kernels::mx {

// Exact Mistral 5 Nano Clamped Squared-ReLU activation:
//   clamped = bf16(16.0f * tanh(x / 16.0f))
//   out     = relu(clamped)^2
__device__ __forceinline__ float clamped_relu2_f32(float x, float clamp_scale = 16.0f) {
    if (x <= 0.0f) return 0.0f;
    const float clamped = clamp_scale * tanhf(x * (1.0f / clamp_scale));
    const float c_bf16  = __bfloat162float(__float2bfloat16_rn(clamped));
    return c_bf16 * c_bf16;
}

// Convert UE8M0 biased exponent byte (0..254) to exact power-of-two float32: 2^(e - 127).
// e == 0 is 2^-127 (IEEE FP32 subnormal 0x00400000); e == 255 is NaN.
__device__ __forceinline__ float ue8m0_to_f32(std::uint8_t e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<std::uint32_t>(e) << 23);
}

// Expand 4 packed E2M1 nibbles (2 bytes: n0,n1,n2,n3) into 4 bytes with each nibble
// placed in bits [5:2] of its byte — the exact register operand encoding required by
// Blackwell mma.sync.aligned.m16n8k32...kind::mxf8f6f4.e4m3.e2m1 (verified on sm_121a).
__device__ __forceinline__ std::uint32_t unpack_e2m1x4_for_mma(std::uint16_t packed4) {
    std::uint32_t v = static_cast<std::uint32_t>(packed4);
    v = (v & 0x00FFu) | ((v & 0xFF00u) << 8);
    v = (v & 0x000F000Fu) | ((v & 0x00F000F0u) << 4);
    return v << 2;
}

// Compute upward power-of-two UE8M0 scale from block absmax (matching wide_residual.py).
// Returns UE8M0 byte e in [0, 254] and exact reciprocal inv_scale = 2^(127 - e).
__device__ __forceinline__ std::uint8_t amax_to_ue8m0_e4m3(float amax, float& inv_scale_out) {
    const float raw        = amax * (1.0f / 448.0f);
    const std::uint32_t b  = __float_as_uint(raw);
    const std::uint32_t e  = (b >> 23) & 0xFFu;
    const std::uint32_t m  = b & 0x7FFFFFu;
    const std::uint32_t up = (m != 0u) && ((e != 0u) || (m > 0x400000u)) ? 1u : 0u;
    const std::uint32_t e8 = min(e + up, 254u);
    inv_scale_out          = (e8 == 0u) ? 0.0f : __uint_as_float((254u - e8) << 23);
    return static_cast<std::uint8_t>(e8);
}


// Round FP32 value to nearest-even OCP E2M1FN nibble (values: 0, 0.5, 1, 1.5, 2, 3, 4, 6).
__device__ __forceinline__ std::uint8_t f32_to_e2m1_nibble(float v) {
    const std::uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a           = fabsf(v);
    std::uint8_t mag;
    if (a <= 0.25f)      mag = 0u;
    else if (a < 0.75f)  mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f)  mag = 3u;
    else if (a <= 2.5f)  mag = 4u;
    else if (a < 3.5f)   mag = 5u;
    else if (a <= 5.0f)  mag = 6u;
    else                 mag = 7u;
    return static_cast<std::uint8_t>(sign | mag);
}

// Decode 2 E4M3FN bytes packed in u16 to FP16x2 (native single instruction on sm_120a/sm_121a).
__device__ __forceinline__ std::uint32_t f16x2_from_e4m3x2(std::uint16_t v) {
    std::uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}

// Decode 2 OCP MXFP6 E2M3 codes packed in low 6 bits of each byte of u16 to FP16x2 (1 SASS inst on sm_121a).
__device__ __forceinline__ std::uint32_t f16x2_from_e2m3x2(std::uint16_t v) {
    std::uint32_t r;
    asm("cvt.rn.f16x2.e2m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}

// Quantize 2 FP32 values (x0 -> low byte, x1 -> high byte) to round-to-nearest-even saturated E2M3x2.
__device__ __forceinline__ std::uint16_t e2m3x2_from_f32x2(float x0, float x1) {
    std::uint16_t r;
    asm("cvt.rn.satfinite.e2m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(x0), "f"(x1));
    return r;
}

// Exact reciprocal of ue8m0_to_f32(e): 2^(127 - e) for all e in [0, 254].
__device__ __forceinline__ float ue8m0_inv_to_f32(std::uint8_t e) {
    if (e == 254u) return __uint_as_float(0x00400000u);  // 2^-127
    return __uint_as_float((254u - static_cast<std::uint32_t>(e)) << 23);
}

// Smallest UE8M0 biased exponent e in [0, 254] such that 7.5 * 2^(e - 127) >= amax.
__device__ __forceinline__ std::uint8_t amax_to_ue8m0_e2m3_ceil(float amax) {
    if (amax <= 0.0f) return 0u;
    const float raw        = amax * (1.0f / 7.5f);
    const std::uint32_t b  = __float_as_uint(raw);
    const std::uint32_t e  = (b >> 23) & 0xFFu;
    const std::uint32_t m  = b & 0x7FFFFFu;
    const std::uint32_t up = (m != 0u) && ((e != 0u) || (m > 0x400000u)) ? 1u : 0u;
    return static_cast<std::uint8_t>(min(e + up, 254u));
}

// Unpack 16 planar E2M3 codes (lo4 = uint2{loA, loB}, hi2 = uint32_t) into 4x uint32_t
// holding consecutive bytes [00 | e2m3[5:0]] for w[0..3], w[4..7], w[8..11], w[12..15].
__device__ __forceinline__ uint4 unpack_e2m3x16_to_u4(uint2 lo4, std::uint32_t hi2) {
    const std::uint32_t u0 = (lo4.x & 0x0F0F0F0Fu) | (hi2 & 0x30303030u);
    const std::uint32_t u1 = ((lo4.x >> 4) & 0x0F0F0F0Fu) | ((hi2 >> 2) & 0x30303030u);
    const std::uint32_t u2 = (lo4.y & 0x0F0F0F0Fu) | ((hi2 << 4) & 0x30303030u);
    const std::uint32_t u3 = ((lo4.y >> 4) & 0x0F0F0F0Fu) | ((hi2 << 2) & 0x30303030u);
    return make_uint4(u0, u1, u2, u3);
}

// Decode 4 E2M1 nibbles packed in low 16 bits (2 bytes) to 2x FP16x2 (native on CUDA 13.0 sm_121a).
__device__ __forceinline__ void f16x2_from_e2m1x4(std::uint16_t packed2b,
                                                  std::uint32_t& out0, std::uint32_t& out1) {
    asm("{\n"
        ".reg .b8 b0, b1;\n"
        "mov.b16 {b0, b1}, %2;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "}"
        : "=r"(out0), "=r"(out1)
        : "h"(packed2b));
}

// Decode 8 E2M1 nibbles packed in u32 (4 bytes) to 4x FP16x2.
__device__ __forceinline__ void f16x2_from_e2m1x8(std::uint32_t packed4b, std::uint32_t (&f)[4]) {
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(packed4b));
}

// Hardware Blackwell sm_120a / sm_121a MXFP8 x MXFP8 MMA (m16n8k32, block-32 UE8M0).
// A fragment (row-major 16x32 E4M3): a0=row g cols 4t..4t+3, a1=row g+8 cols 4t..4t+3,
//                                    a2=row g cols 4t+16..19, a3=row g+8 cols 4t+16..19.
// B fragment (col-major 32x8 E4M3):  b0=row g cols 4t..4t+3, b1=row g cols 4t+16..19.
// Scale A (u32, {0,0}): byte 0 on lane (4g+0) = sfA[g], byte 0 on lane (4g+1) = sfA[g+8].
// Scale B (u32, {0,0}): byte 0 on lane (4g+0) = sfB[g].
__device__ __forceinline__ void mma_mxfp8_mxfp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1,
    std::uint32_t scale_a, std::uint32_t scale_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b));
#endif
}

// Hardware Blackwell sm_120a / sm_121a W4A8 MXFP8 x MXFP4 MMA (m16n8k32, block-32 UE8M0).
// A fragment (row-major 16x32 E4M3): same as above.
// B fragment (col-major 32x8 E2M1): b0 = unpack_e2m1x4_for_mma(cols 4t..4t+3),
//                                   b1 = unpack_e2m1x4_for_mma(cols 4t+16..4t+19).
// Scale A / Scale B: same UE8M0 per-thread byte-0 convention as above.
__device__ __forceinline__ void mma_mxfp8_mxfp4_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1,
    std::uint32_t scale_a, std::uint32_t scale_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b));
#endif
}

// Hardware Blackwell sm_120a / sm_121a W6A8 MXFP8 x MXFP6 (E2M3) MMA (m16n8k32, block-32 UE8M0).
// A fragment (row-major 16x32 E4M3): same as above.
// B fragment (col-major 32x8 E2M3):  b0 = cols 4t..4t+3, b1 = cols 4t+16..4t+19 (each byte [00|e2m3[5:0]]).
// Scale A / Scale B: same UE8M0 per-thread byte-0 convention as above.
__device__ __forceinline__ void mma_mxfp8_mxfp6_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1,
    std::uint32_t scale_a, std::uint32_t scale_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "f32.e4m3.e2m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b));
#endif
}

}  // namespace chonkengine::kernels::mx
