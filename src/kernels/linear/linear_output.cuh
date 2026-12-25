#pragma once

// Output policies shared by every MXFP8 and BF16 projection kernel in chonkengine.
#include "core/model_dims.h"
#include "kernels/common/math.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace chonkengine::kernels::detail {

template <class Output>
constexpr int output_row_group() {
    if constexpr (requires { Output::kRowGroup; }) {
        return Output::kRowGroup;
    } else {
        return 1;
    }
}

template <class Output>
constexpr bool output_has_store8() {
    return requires(const Output& o, const float (&v)[8]) { o.store8(0, 0, v); };
}

struct OutBf16 {
    __nv_bfloat16* data;
    std::int32_t ld;

    __device__ __forceinline__ void store(std::int32_t row, std::int32_t token, float v) const {
        data[static_cast<std::int64_t>(token) * ld + row] = __float2bfloat16_rn(v);
    }
    __device__ __forceinline__ void store8(std::int32_t row, std::int32_t token,
                                           const float (&v)[8]) const {
        const uint4 packed = make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]),
                                        pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
        store_vec(data + static_cast<std::int64_t>(token) * ld + row, packed);
    }
};

struct OutAddBf16 {
    __nv_bfloat16* data;
    std::int32_t ld;

    __device__ __forceinline__ void store(std::int32_t row, std::int32_t token, float v) const {
        __nv_bfloat16* p = data + static_cast<std::int64_t>(token) * ld + row;
        *p               = __float2bfloat16_rn(__bfloat162float(*p) + v);
    }
    __device__ __forceinline__ void store8(std::int32_t row, std::int32_t token,
                                           const float (&v)[8]) const {
        __nv_bfloat16* p           = data + static_cast<std::int64_t>(token) * ld + row;
        const uint4 prev            = load_vec<uint4>(p);
        const __nv_bfloat162* prev2 = reinterpret_cast<const __nv_bfloat162*>(&prev);
        float s[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(prev2[i]);
            s[2 * i]       = f.x + v[2 * i];
            s[2 * i + 1]   = f.y + v[2 * i + 1];
        }
        const uint4 packed = make_uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]),
                                        pack_bf16x2(s[4], s[5]), pack_bf16x2(s[6], s[7]));
        store_vec(p, packed);
    }
};

struct OutF32 {
    float* data;
    std::int32_t ld;
    const HeadTiles* head_tiles = nullptr;

    __device__ __forceinline__ void store(std::int32_t row, std::int32_t token, float v) const {
        data[static_cast<std::int64_t>(token) * ld + row] = v;
    }
    __device__ __forceinline__ void store8(std::int32_t row, std::int32_t token,
                                           const float (&v)[8]) const {
        float* d = data + static_cast<std::int64_t>(token) * ld + row;
        store_vec(d, make_float4(v[0], v[1], v[2], v[3]));
        store_vec(d + 4, make_float4(v[4], v[5], v[6], v[7]));
    }
};

struct OutClampedRelu2 {
    __nv_bfloat16* data;
    std::int32_t ld;
    float clamp_scale;
    std::uint8_t* mx_codes  = nullptr;
    std::uint8_t* mx_scales = nullptr;

    __device__ __forceinline__ void store(std::int32_t row, std::int32_t token, float v) const {
        if (data != nullptr) {
            data[static_cast<std::int64_t>(token) * ld + row] =
                __float2bfloat16_rn(mx::clamped_relu2_f32(v, clamp_scale));
        }
    }
    __device__ __forceinline__ void store8(std::int32_t row, std::int32_t token,
                                           const float (&v)[8]) const {
        if (data == nullptr) return;
        float r[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = mx::clamped_relu2_f32(v[i], clamp_scale);
        const uint4 packed = make_uint4(pack_bf16x2(r[0], r[1]), pack_bf16x2(r[2], r[3]),
                                        pack_bf16x2(r[4], r[5]), pack_bf16x2(r[6], r[7]));
        store_vec(data + static_cast<std::int64_t>(token) * ld + row, packed);
    }
};

template <class Output>
__device__ __forceinline__ bool head_tile_active(const Output& out, std::int32_t row,
                                                 std::int32_t count) {
    if constexpr (!std::is_same_v<Output, OutF32>) {
        return true;
    } else {
        if (!out.head_tiles) return true;
        const auto* tiles = pdl_coherent(out.head_tiles);
        const auto first  = row / HeadTiles::kRows;
        const auto last   = (row + count - 1) / HeadTiles::kRows;
        for (auto tile = first; tile <= last; ++tile) {
            if (tile < HeadTiles::kTiles &&
                ((static_cast<std::uint32_t>(tiles->bits[tile >> 5]) >> (tile & 31)) & 1u)) {
                return true;
            }
        }
        return false;
    }
}

template <class Output>
__device__ __forceinline__ bool head_tile_inactive(const Output& out, std::int32_t row,
                                                   std::int32_t count) {
    return !head_tile_active(out, row, count);
}

template <bool PairRows, int Rows, class Output, class RowPolicy, class ScaleFn>
__device__ __forceinline__ void finish_token(const Output& output, const RowPolicy& row_policy,
                                             ScaleFn scale, int row_begin, int token,
                                             const float (&totals)[Rows], int n) {
    static_assert(!PairRows, "chonkengine uses non-gated projections");
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int row = row_policy.weight_row(row_begin, r);
        if (row < n) output.store(row, token, totals[r] * scale(row));
    }
}

template <int KSplit, int RowWarps, int Count>
struct WarpKSplitReduce {
    struct Storage {
        float partial[KSplit > 1 ? KSplit - 1 : 1][KSplit > 1 ? RowWarps : 1]
                     [KSplit > 1 ? Count : 1];
    };

    template <bool AllLanes = false>
    __device__ __forceinline__ static bool run(Storage& storage, int row_warp, int k_slice,
                                               int lane, float (&totals)[Count]) {
        if constexpr (KSplit == 1) {
            return AllLanes || lane == 0;
        } else {
            if (lane == 0 && k_slice > 0) {
#pragma unroll
                for (int i = 0; i < Count; ++i) storage.partial[k_slice - 1][row_warp][i] = totals[i];
            }
            __syncthreads();
            if (k_slice != 0 || (!AllLanes && lane != 0)) return false;
#pragma unroll
            for (int slice = 0; slice < KSplit - 1; ++slice) {
#pragma unroll
                for (int i = 0; i < Count; ++i) totals[i] += storage.partial[slice][row_warp][i];
            }
            return true;
        }
    }
};

template <LinearEpilogue Kind>
struct EpilogueTraits;

template <>
struct EpilogueTraits<LinearEpilogue::StoreBf16> {
    using Output = OutBf16;
    static constexpr bool kPair = false;
    static Output make(const LinearEpilogueParams& p, std::int32_t n) {
        return {static_cast<__nv_bfloat16*>(p.out), n};
    }
};

template <>
struct EpilogueTraits<LinearEpilogue::StoreF32> {
    using Output = OutF32;
    static constexpr bool kPair = false;
    static Output make(const LinearEpilogueParams& p, std::int32_t n) {
        return {static_cast<float*>(p.out), n, p.head_tiles};
    }
};

template <>
struct EpilogueTraits<LinearEpilogue::ClampedRelu2> {
    using Output = OutClampedRelu2;
    static constexpr bool kPair = false;
    static Output make(const LinearEpilogueParams& p, std::int32_t n) {
        return {static_cast<__nv_bfloat16*>(p.out), n, p.clamp_scale, p.out_mx_codes,
                p.out_mx_scales};
    }
};

template <>
struct EpilogueTraits<LinearEpilogue::AddBf16> {
    using Output = OutAddBf16;
    static constexpr bool kPair = false;
    static Output make(const LinearEpilogueParams& p, std::int32_t n) {
        return {static_cast<__nv_bfloat16*>(p.out), n};
    }
};

}  // namespace chonkengine::kernels::detail
