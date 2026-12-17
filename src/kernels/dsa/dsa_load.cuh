#pragma once

#include "kernels/common/memory.cuh"
#include "kernels/common/mx_mma.cuh"

#include <cstring>

namespace chonkengine::kernels {

// Local arrays may only have element alignment. Form the packed register
// without dereferencing a more strictly aligned vector pointer.
template <class V, class T, int N>
__device__ __forceinline__ V pack_dsa_vector(const T (&elements)[N]) {
    static_assert(sizeof(V) == sizeof(elements));
    V value;
    memcpy(&value, elements, sizeof(value));
    return value;
}

__device__ __forceinline__ float4 decode_e4m3x4(std::uint32_t bits) {
    const auto lo   = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(bits));
    const auto hi   = mx::f16x2_from_e4m3x2(static_cast<std::uint16_t>(bits >> 16));
    const float2 a  = __half22float2(load_vec<__half2>(&lo));
    const float2 b  = __half22float2(load_vec<__half2>(&hi));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 load_e4m3x4(const std::uint8_t* src) {
    return decode_e4m3x4(load_vec<std::uint32_t>(src));
}

}  // namespace chonkengine::kernels
