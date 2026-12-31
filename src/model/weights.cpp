#include "model/weights.h"

#include "core/device.h"
#include "core/host_memory.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace chonkengine::model {
namespace {

using namespace chonkengine::dims;
namespace k = chonkengine::kernels;

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Read a 1D or 2D BF16 or F32 tensor from safetensors as FP32 on host (with optional [begin, count) slice).
std::vector<float> read_as_f32(const SafetensorsModel& sf, const std::string& name,
                               std::size_t elem_offset = 0, std::size_t elem_count = 0) {
    const SafetensorsRef ref = sf.at(name);
    const std::size_t total  = static_cast<std::size_t>(ref->numel());
    const std::size_t count  = (elem_count == 0) ? (total - elem_offset) : elem_count;
    if (elem_offset + count > total) {
        throw std::runtime_error("weights: slice out of range for " + name);
    }
    std::vector<float> out(count);
    if (ref->dtype == "F32") {
        ref.file->read_range(ref->offset + elem_offset * 4u, count * 4u, out.data());
    } else if (ref->dtype == "BF16") {
        std::vector<std::uint16_t> raw(count);
        ref.file->read_range(ref->offset + elem_offset * 2u, count * 2u, raw.data());
        for (std::size_t i = 0; i < count; ++i) out[i] = bf16_bits_to_f32(raw[i]);
    } else {
        throw std::runtime_error("weights: unsupported dtype " + ref->dtype + " for " + name);
    }
    return out;
}

// Read a row/col slice of a 2D BF16 matrix [rows, cols] -> contiguous BF16 [out_rows, out_cols].
void read_bf16_slice(const SafetensorsModel& sf, const std::string& name, std::int32_t row0,
                     std::int32_t out_rows, std::int32_t col0, std::int32_t out_cols,
                     std::uint16_t* dst) {
    const SafetensorsRef ref = sf.at(name);
    if (ref->dtype != "BF16" || ref->shape.size() != 2) {
        throw std::runtime_error("weights: expected 2D BF16 for " + name);
    }
    const std::int64_t rows = ref->shape[0];
    const std::int64_t cols = ref->shape[1];
    if (row0 + out_rows > rows || col0 + out_cols > cols) {
        throw std::runtime_error("weights: BF16 slice out of range for " + name);
    }
    if (col0 == 0 && out_cols == cols) {
        const std::uint64_t off = ref->offset + static_cast<std::uint64_t>(row0) * cols * 2u;
        ref.file->read_range(off, static_cast<std::uint64_t>(out_rows) * cols * 2u, dst);
    } else {
        for (std::int32_t r = 0; r < out_rows; ++r) {
            const std::uint64_t off =
                ref->offset + (static_cast<std::uint64_t>(row0 + r) * cols + col0) * 2u;
            ref.file->read_range(off, static_cast<std::uint64_t>(out_cols) * 2u,
                                 dst + static_cast<std::size_t>(r) * out_cols);
        }
    }
}

void read_f32_slice(const SafetensorsModel& sf, const std::string& name, std::int32_t row0,
                    std::int32_t out_rows, std::int32_t col0, std::int32_t out_cols, float* dst) {
    const SafetensorsRef ref = sf.at(name);
    if (ref->dtype != "F32" || ref->shape.size() != 2) {
        throw std::runtime_error("weights: expected 2D F32 for " + name);
    }
    const std::int64_t rows = ref->shape[0];
    const std::int64_t cols = ref->shape[1];
    if (row0 + out_rows > rows || col0 + out_cols > cols) {
        throw std::runtime_error("weights: F32 slice out of range for " + name);
    }
    if (col0 == 0 && out_cols == cols) {
        const std::uint64_t off = ref->offset + static_cast<std::uint64_t>(row0) * cols * 4u;
        ref.file->read_range(off, static_cast<std::uint64_t>(out_rows) * cols * 4u, dst);
    } else {
        for (std::int32_t r = 0; r < out_rows; ++r) {
            const std::uint64_t off =
                ref->offset + (static_cast<std::uint64_t>(row0 + r) * cols + col0) * 4u;
            ref.file->read_range(off, static_cast<std::uint64_t>(out_cols) * 4u,
                                 dst + static_cast<std::size_t>(r) * out_cols);
        }
    }
}

// Bump-allocator helper for sizing (pass 0) and binding (pass 1) a single DeviceBuffer.
struct Bump {
    std::uint8_t* base = nullptr;
    std::size_t offset = 0;

    template <class T>
    T* alloc(std::size_t count) {
        offset = align256(offset);
        T* ptr = base ? reinterpret_cast<T*>(base + offset) : nullptr;
        offset += count * sizeof(T);
        return ptr;
    }

    F32Weight alloc_f32(std::int32_t count) { return {alloc<float>(count), count}; }

    k::Bf16Weight alloc_bf16(std::int32_t n, std::int32_t col, bool lbf12 = false) {
        k::Bf16Weight w{};
        w.data = alloc<__nv_bfloat16>(static_cast<std::size_t>(n) * col);
        w.n    = n;
        w.k    = col;
        if (lbf12 && (col & 31) == 0) {
            w.lbf12_sm    = alloc<std::uint8_t>(static_cast<std::size_t>(n) * col);
            w.lbf12_ec    = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (col >> 1));
            w.lbf12_ebase = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (col >> 5));
        }
        return w;
    }

    k::Bf16Weight alloc_bf16_q8(std::int32_t n, std::int32_t col) {
        k::Bf16Weight w{};
        w.data = alloc<__nv_bfloat16>(static_cast<std::size_t>(n) * col);
        w.n    = n;
        w.k    = col;
        if ((col & 31) == 0) {
            w.q8_codes      = alloc<std::int8_t>(static_cast<std::size_t>(n) * col);
            w.q8_scales     = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (col >> 5));
            w.q8_row_scales = alloc<float>(static_cast<std::size_t>(n));
        }
        return w;
    }

    void alloc_bf16_hot(k::Bf16Weight& w, std::int32_t n, std::int32_t col, bool lbf12) {
        w.n = n;
        w.k = col;
        if (lbf12 && (col & 31) == 0) {
            w.lbf12_sm    = alloc<std::uint8_t>(static_cast<std::size_t>(n) * col);
            w.lbf12_ec    = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (col >> 1));
            w.lbf12_ebase = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (col >> 5));
        } else {
            w.data = alloc<__nv_bfloat16>(static_cast<std::size_t>(n) * col);
        }
    }

    void alloc_bf16_cold_raw(k::Bf16Weight& w, std::int32_t n, std::int32_t col, bool lbf12) {
        if (lbf12 && (col & 31) == 0) {
            w.data = alloc<__nv_bfloat16>(static_cast<std::size_t>(n) * col);
        }
    }

    DenseWeight alloc_dense(std::int32_t n, std::int32_t col, bool as_mxfp8,
                            WeightFormat lowbit = WeightFormat::Fp8,
                            std::int32_t lowbit_max_t = kDraftLowbitMaxT,
                            bool split_q6 = false, std::uint8_t nvfp4_hadamard = 0) {
        DenseWeight w;
        w.n = n;
        w.k = col;
        if (as_mxfp8) {
            w.mxfp8.codes  = alloc<std::uint8_t>(static_cast<std::size_t>(n) * col);
            w.mxfp8.scales = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (col >> 5));
            w.mxfp8.n      = n;
            w.mxfp8.k      = col;
            if ((col & 63) == 0) {
                w.mxfp8.scales_kpanel =
                    alloc<std::uint8_t>(k::mxfp8_scales_kpanel_bytes(n, col));
            }
        } else {
            w.bf16 = alloc_bf16(n, col);
        }
        if (as_mxfp8 && lowbit != WeightFormat::Fp8) {
            if (lowbit == WeightFormat::Q6) {
                if (split_q6) {
                    w.q6_split = alloc_q6_split(n, col);
                    if ((n & 7) == 0 && (col & 511) == 0) {
                        w.q6_split_v3.base        = w.q6_split;
                        w.q6_split_v3.hi3_sb8x16  = alloc<std::uint8_t>(k::q6_split_hi3_sb8x16_bytes(n, col));
                        w.q6_split_v3.lo3_row_std = alloc<std::uint8_t>(k::q6_split_lo3_row_bytes(n, col));
                        w.q6_split_v3.lo3_row_int = nullptr;
                    }
                } else {
                    w.q6 = alloc_q6(n, col);
                }
            } else if (lowbit == WeightFormat::Q5) {
                if ((n & 7) == 0 && (col & 511) == 0) {
                    w.q5_aligned8x16 = alloc_q5_aligned8x16(n, col);
                } else {
                    w.q5 = alloc_q5(n, col);
                }
            } else if (lowbit == WeightFormat::E2m3) {
                w.e2m3 = alloc_e2m3(n, col);
            } else {
                const std::uint8_t hb =
                    (nvfp4_hadamard != 0 && (col % nvfp4_hadamard) == 0) ? nvfp4_hadamard : 0u;
                w.nvfp4 = alloc_nvfp4(n, col, hb);
            }
            w.lowbit_max_t = lowbit_max_t;
        }
        return w;
    }

    k::Q5Aligned8x16Weight alloc_q5_aligned8x16(std::int32_t n, std::int32_t k) {
        k::Q5Aligned8x16Weight w{};
        w.data       = alloc<std::uint8_t>(k::q5_aligned8x16_bytes(n, k));
        w.row_scales = alloc<float>(static_cast<std::size_t>(n));
        w.n          = n;
        w.k          = k;
        return w;
    }

    k::Q5Weight alloc_q5(std::int32_t n, std::int32_t k) {
        k::Q5Weight w{};
        w.lo4        = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 1));
        w.hi1        = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 3));
        w.scales     = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 5));
        w.row_scales = alloc<float>(static_cast<std::size_t>(n));
        w.n          = n;
        w.k          = k;
        return w;
    }

    k::E2m3Weight alloc_e2m3(std::int32_t n, std::int32_t k) {
        k::E2m3Weight w{};
        w.lo4    = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 1));
        w.hi2    = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 2));
        w.scales = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 5));
        w.n      = n;
        w.k      = k;
        return w;
    }

    k::Q6Weight alloc_q6(std::int32_t n, std::int32_t k) {
        k::Q6Weight w{};
        w.lo4        = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 1));
        w.hi2        = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 2));
        w.scales     = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 5));
        w.row_scales = alloc<float>(static_cast<std::size_t>(n));
        w.n          = n;
        w.k          = k;
        return w;
    }

    k::Q6SplitWeight alloc_q6_split(std::int32_t n, std::int32_t k) {
        k::Q6SplitWeight w{};
        w.hi3_lo2    = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 2));
        w.hi3_b2     = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 3));
        w.lo3_lo2    = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 2));
        w.lo3_b2     = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 3));
        w.scales     = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 5));
        w.row_scales = alloc<float>(static_cast<std::size_t>(n));
        w.n          = n;
        w.k          = k;
        return w;
    }

    k::Nvfp4Weight alloc_nvfp4(std::int32_t n, std::int32_t k, std::uint8_t hadamard_block = 0) {
        k::Nvfp4Weight w{};
        w.codes          = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 1));
        w.scales         = alloc<std::uint8_t>(static_cast<std::size_t>(n) * (k >> 4));
        w.row_scales     = alloc<float>(static_cast<std::size_t>(n));
        w.n              = n;
        w.k              = k;
        w.hadamard_block = hadamard_block;
        return w;
    }

    k::Mxfp4Experts alloc_experts(std::int32_t inter, bool sparse_w2 = false, bool w1_s2 = false,
                                  bool w2_s2 = false, bool moe_v5 = false) {
        k::Mxfp4Experts e;
        e.inter_dim = inter;
        e.w1        = alloc<std::uint8_t>(static_cast<std::size_t>(kExperts) * inter * (kExpertLatent / 2));
        e.w1_scale  = alloc<std::uint8_t>(static_cast<std::size_t>(kExperts) * inter * (kExpertLatent / 32));
        if (w1_s2) {
            e.w1_scale_s2 = alloc<std::uint64_t>(static_cast<std::size_t>(kExperts) * inter);
        }
        e.w2        = alloc<std::uint8_t>(static_cast<std::size_t>(kExperts) * kExpertLatent * (inter / 2));
        e.w2_scale  = alloc<std::uint8_t>(static_cast<std::size_t>(kExperts) * kExpertLatent * (inter / 32));
        if (sparse_w2) {
            e.w2_col = alloc<std::uint8_t>(static_cast<std::size_t>(kExperts) * inter * (kExpertLatent / 2));
            if (w2_s2) {
                e.w2_col_s2_base   = alloc<std::uint8_t>(static_cast<std::size_t>(kExperts) * kExpertLatent);
                e.w2_col_s2_deltas = alloc<std::uint8_t>(static_cast<std::size_t>(kExperts) * (inter / 128) * kExpertLatent);
            } else {
                e.w2_col_scale = alloc<std::uint8_t>(static_cast<std::size_t>(kExperts) * (inter / 32) * kExpertLatent);
            }
            e.w2_live_mask = alloc<std::uint32_t>(static_cast<std::size_t>(kExperts) * (inter / 32));
        }
        if (moe_v5 && sparse_w2 && w1_s2 && w2_s2 && (inter & 127) == 0) {
            // 100% in-place packed blk8 layouts (0 B extra VRAM): packed in load_mxfp4_experts
            // strictly AFTER moe_pack_w2_col finishes reading row-major w2.
            e.w1_blk8 = e.w1;
            e.w2_blk8 = e.w2;
        }
        return e;
    }
};

struct DenseStaging {
    DeviceBuffer bf16_buf;
    DeviceBuffer qscale_buf;
    DeviceBuffer q5_tmp_buf;
    std::vector<std::uint16_t> host_bf16;
    std::vector<float> host_qscale;

    void ensure(std::size_t elems) {
        if (host_bf16.size() < elems) host_bf16.resize(elems);
        if (host_qscale.size() < (elems >> 5)) host_qscale.resize(elems >> 5);
        if (bf16_buf.bytes < elems * 2u) bf16_buf = DeviceBuffer(elems * 2u);
        if (qscale_buf.bytes < (elems >> 5) * 4u) qscale_buf = DeviceBuffer((elems >> 5) * 4u);
    }

    k::Q5Weight ensure_q5_tmp(std::int32_t n, std::int32_t k_dim, const float* row_scales_dst) {
        const std::size_t lo4_b = align256(static_cast<std::size_t>(n) * static_cast<std::size_t>(k_dim >> 1));
        const std::size_t hi1_b = align256(static_cast<std::size_t>(n) * static_cast<std::size_t>(k_dim >> 3));
        const std::size_t sc_b  = align256(static_cast<std::size_t>(n) * static_cast<std::size_t>(k_dim >> 5));
        const std::size_t need  = lo4_b + hi1_b + sc_b;
        if (q5_tmp_buf.bytes < need) q5_tmp_buf = DeviceBuffer(need);
        auto* p = static_cast<std::uint8_t*>(q5_tmp_buf.p);
        k::Q5Weight tmp{};
        tmp.lo4        = p;
        tmp.hi1        = p + lo4_b;
        tmp.scales     = p + lo4_b + hi1_b;
        tmp.row_scales = row_scales_dst;
        tmp.n          = n;
        tmp.k          = k_dim;
        return tmp;
    }
};

void upload_f32(const std::vector<float>& src, const F32Weight& dst, cudaStream_t stream,
                WeightsLoadStats& stats) {
    if (src.size() != static_cast<std::size_t>(dst.count)) {
        throw std::runtime_error("weights: F32 tensor element count mismatch (got " +
                                 std::to_string(src.size()) + ", expected " +
                                 std::to_string(dst.count) + ")");
    }
    const std::size_t bytes = src.size() * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(const_cast<float*>(dst.data), src.data(), bytes,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    stats.bytes_read += bytes;
    stats.h2d_bytes += bytes;
}

bool has_matching_qscale(const SafetensorsModel& sf, const std::string& weight_name,
                         const std::string& qscale_name) {
    if (!sf.contains(qscale_name)) return false;
    // Never pair an overlaid fine-tuned weight with a stale base-checkpoint qscale_weight;
    // auto-quantize the overlaid weight into fresh block-32 MXFP8 scales instead.
    if (sf.is_overlaid(weight_name) && !sf.is_overlaid(qscale_name)) return false;
    return true;
}

void upload_bf16_mat(const std::uint16_t* host, const k::Bf16Weight& dst, cudaStream_t stream,
                     WeightsLoadStats& stats) {
    const std::size_t bytes = static_cast<std::size_t>(dst.n) * dst.k * 2u;
    CUDA_CHECK(cudaMemcpyAsync(const_cast<__nv_bfloat16*>(dst.data), host, bytes,
                               cudaMemcpyHostToDevice, stream));
    if (dst.has_lbf12()) {
        k::pack_bf16_to_lbf12(dst.data, dst.n, dst.k, const_cast<std::uint8_t*>(dst.lbf12_sm),
                              const_cast<std::uint8_t*>(dst.lbf12_ec),
                              const_cast<std::uint8_t*>(dst.lbf12_ebase), stream);
    }
    if (dst.has_q8()) {
        k::quantize_bf16_to_q8(dst.data, dst.n, dst.k, const_cast<std::int8_t*>(dst.q8_codes),
                               const_cast<std::uint8_t*>(dst.q8_scales),
                               const_cast<float*>(dst.q8_row_scales), stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    stats.bytes_read += bytes;
    stats.h2d_bytes += bytes;
}

void upload_dense_mat(const std::uint16_t* host_bf16, const float* host_qscale,
                      const DenseWeight& dst, DenseStaging& stg, cudaStream_t stream,
                      WeightsLoadStats& stats, bool nvfp4_46 = false) {
    const std::size_t elems = static_cast<std::size_t>(dst.n) * dst.k;
    if (!dst.is_mxfp8()) {
        upload_bf16_mat(host_bf16, dst.bf16, stream, stats);
        return;
    }
    stg.ensure(elems);
    CUDA_CHECK(cudaMemcpyAsync(stg.bf16_buf.p, host_bf16, elems * 2u, cudaMemcpyHostToDevice, stream));
    stats.bytes_read += elems * 2u;
    stats.h2d_bytes += elems * 2u;
    if (host_qscale != nullptr) {
        const std::size_t s_bytes = (elems >> 5) * 4u;
        CUDA_CHECK(cudaMemcpyAsync(stg.qscale_buf.p, host_qscale, s_bytes, cudaMemcpyHostToDevice, stream));
        stats.bytes_read += s_bytes;
        stats.h2d_bytes += s_bytes;
        k::quantize_bf16_with_qscale_to_mxfp8(
            static_cast<const __nv_bfloat16*>(stg.bf16_buf.p),
            static_cast<const float*>(stg.qscale_buf.p), dst.n, dst.k,
            const_cast<std::uint8_t*>(dst.mxfp8.codes),
            const_cast<std::uint8_t*>(dst.mxfp8.scales), stream);
    } else {
        k::quantize_bf16_to_mxfp8_auto(
            static_cast<const __nv_bfloat16*>(stg.bf16_buf.p), dst.n, dst.k,
            const_cast<std::uint8_t*>(dst.mxfp8.codes),
            const_cast<std::uint8_t*>(dst.mxfp8.scales), stream);
    }
    if (dst.mxfp8.scales_kpanel != nullptr) {
        k::pack_mxfp8_scales_kpanel(
            dst.mxfp8.scales, dst.n, dst.k,
            const_cast<std::uint8_t*>(dst.mxfp8.scales_kpanel), stream);
    }
    if (dst.is_nvfp4()) {
        k::quantize_bf16_to_nvfp4_auto(static_cast<const __nv_bfloat16*>(stg.bf16_buf.p),
                                       dst.nvfp4.n, dst.nvfp4.k,
                                       const_cast<std::uint8_t*>(dst.nvfp4.codes),
                                       const_cast<std::uint8_t*>(dst.nvfp4.scales),
                                       const_cast<float*>(dst.nvfp4.row_scales), stream, nvfp4_46,
                                       dst.nvfp4.hadamard_block);
    }
    if (dst.is_q5()) {
        k::quantize_bf16_to_q5(static_cast<const __nv_bfloat16*>(stg.bf16_buf.p), dst.q5, stream);
    }
    if (dst.is_q5_aligned8x16()) {
        const k::Q5Weight q5_tmp = stg.ensure_q5_tmp(dst.n, dst.k, dst.q5_aligned8x16.row_scales);
        k::quantize_bf16_to_q5(static_cast<const __nv_bfloat16*>(stg.bf16_buf.p), q5_tmp, stream);
        k::pack_q5_aligned8x16(q5_tmp, const_cast<std::uint8_t*>(dst.q5_aligned8x16.data), stream);
    }
    if (dst.is_e2m3()) {
        k::quantize_bf16_to_e2m3(static_cast<const __nv_bfloat16*>(stg.bf16_buf.p), dst.e2m3,
                                 stream);
    }
    if (dst.is_q6()) {
        k::quantize_bf16_to_q6(static_cast<const __nv_bfloat16*>(stg.bf16_buf.p), dst.q6, stream);
    }
    if (dst.is_q6_split()) {
        k::quantize_bf16_to_q6_split(static_cast<const __nv_bfloat16*>(stg.bf16_buf.p),
                                     dst.q6_split, stream);
        if (dst.is_q6_split_v3()) {
            k::pack_q6_split_sb8x16(
                dst.q6_split, const_cast<std::uint8_t*>(dst.q6_split_v3.hi3_sb8x16),
                const_cast<std::uint8_t*>(dst.q6_split_v3.lo3_row_std), nullptr, stream);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void load_mxfp4_experts(const SafetensorsModel& sf, const std::string& prefix,
                        const k::Mxfp4Experts& dst, int tp, int rank,
                        DeviceUploader& uploader, cudaStream_t stream, WeightsLoadStats& stats) {
    const std::int32_t inter   = kExpertInter / tp;
    const std::int32_t r0      = rank * inter;
    const std::int32_t w2_cb0  = rank * (inter / 2);
    const std::int32_t w2_sb0  = rank * (inter / 32);

    const auto validate_mxfp4_expert = [&](const std::string& w_name, const std::string& s_name,
                                           std::int64_t exp_rows, std::int64_t exp_w_cols,
                                           std::int64_t exp_s_cols) {
        if (sf.is_overlaid(w_name) != sf.is_overlaid(s_name)) {
            throw std::runtime_error("load_mxfp4_experts: mismatched overlay provenance between '" +
                                     w_name + "' and '" + s_name + "'");
        }
        const auto check_u8 = [&](const std::string& name, std::int64_t r, std::int64_t c) {
            const SafetensorsRef ref = sf.at(name);
            const std::uint64_t want = static_cast<std::uint64_t>(r) * static_cast<std::uint64_t>(c);
            if (ref->dtype != "U8" || ref->shape.size() != 2 || ref->shape[0] != r ||
                ref->shape[1] != c || ref->bytes != want) {
                throw std::runtime_error("load_mxfp4_experts: '" + name + "' expected U8 [" +
                                         std::to_string(r) + ", " + std::to_string(c) + "] (" +
                                         std::to_string(want) + " bytes), got " + ref->dtype +
                                         " (" + std::to_string(ref->bytes) + " bytes)");
            }
            return ref;
        };
        return std::pair<SafetensorsRef, SafetensorsRef>{
            check_u8(w_name, exp_rows, exp_w_cols),
            check_u8(s_name, exp_rows, exp_s_cols),
        };
    };

    std::vector<UploadRequest> reqs;
    reqs.reserve(tp == 1 ? kExperts * 4 : kExperts * 2);

    for (int e = 0; e < kExperts; ++e) {
        const std::string ep = prefix + ".experts." + std::to_string(e);
        const auto [rw1, rw1s] = validate_mxfp4_expert(
            ep + ".w1.weight", ep + ".w1.weight_scale", kExpertInter, kExpertLatent / 2,
            kExpertLatent / 32);
        const auto [rw2, rw2s] = validate_mxfp4_expert(
            ep + ".w2.weight", ep + ".w2.weight_scale", kExpertLatent, kExpertInter / 2,
            kExpertInter / 32);

        // w1: [4096, 384] -> contiguous row slice [r0 .. r0+inter)
        {
            const std::uint64_t row_bytes = kExpertLatent / 2;
            const std::uint64_t bytes     = static_cast<std::uint64_t>(inter) * row_bytes;
            reqs.push_back(UploadRequest{
                rw1.file, rw1->offset + static_cast<std::uint64_t>(r0) * row_bytes, bytes,
                const_cast<std::uint8_t*>(dst.w1) + static_cast<std::size_t>(e) * bytes});
        }
        // w1_scale: [4096, 24] -> contiguous row slice [r0 .. r0+inter)
        {
            const std::uint64_t row_bytes = kExpertLatent / 32;
            const std::uint64_t bytes     = static_cast<std::uint64_t>(inter) * row_bytes;
            reqs.push_back(UploadRequest{
                rw1s.file, rw1s->offset + static_cast<std::uint64_t>(r0) * row_bytes, bytes,
                const_cast<std::uint8_t*>(dst.w1_scale) + static_cast<std::size_t>(e) * bytes});
        }
        if (tp == 1) {
            const std::uint64_t b2  = static_cast<std::uint64_t>(kExpertLatent) * (inter / 2);
            reqs.push_back(UploadRequest{
                rw2.file, rw2->offset, b2,
                const_cast<std::uint8_t*>(dst.w2) + static_cast<std::size_t>(e) * b2});

            const std::uint64_t b2s = static_cast<std::uint64_t>(kExpertLatent) * (inter / 32);
            reqs.push_back(UploadRequest{
                rw2s.file, rw2s->offset, b2s,
                const_cast<std::uint8_t*>(dst.w2_scale) + static_cast<std::size_t>(e) * b2s});
        }
    }

    const UploadStats us = uploader.upload(reqs, stream);
    stats.bytes_read += us.bytes;
    stats.h2d_bytes += us.bytes;

    // For TP=2, w2 [768, 2048] and w2_scale [768, 128] are column-sliced in half.
    // Read each expert contiguously in parallel across CPU threads into a pinned chunk buffer
    // and issue one large DMA per chunk instead of 786K tiny row uploads!
    if (tp > 1) {
        constexpr int kChunk            = 32;
        constexpr int kWorkers          = 8;
        const std::size_t full_w2_row   = kExpertInter / 2;   // 2048
        const std::size_t out_w2_row    = inter / 2;          // 1024
        const std::size_t full_w2s_row  = kExpertInter / 32;  // 128
        const std::size_t out_w2s_row   = inter / 32;         // 64
        const std::size_t out_w2_exp    = static_cast<std::size_t>(kExpertLatent) * out_w2_row;
        const std::size_t out_w2s_exp   = static_cast<std::size_t>(kExpertLatent) * out_w2s_row;

        std::uint8_t* h_w2  = nullptr;
        std::uint8_t* h_w2s = nullptr;
        CUDA_CHECK(cudaMallocHost(&h_w2, static_cast<std::size_t>(kChunk) * out_w2_exp));
        CUDA_CHECK(cudaMallocHost(&h_w2s, static_cast<std::size_t>(kChunk) * out_w2s_exp));

        for (int e0 = 0; e0 < kExperts; e0 += kChunk) {
            const int cnt = std::min(kChunk, kExperts - e0);
            std::vector<std::thread> threads;
            threads.reserve(kWorkers);
            for (int w = 0; w < kWorkers; ++w) {
                threads.emplace_back([&, w]() {
                    std::vector<std::uint8_t> tmp(static_cast<std::size_t>(kExpertLatent) * full_w2_row);
                    std::vector<std::uint8_t> tmps(static_cast<std::size_t>(kExpertLatent) * full_w2s_row);
                    for (int i = w; i < cnt; i += kWorkers) {
                        const int e          = e0 + i;
                        const std::string ep = prefix + ".experts." + std::to_string(e);
                        const SafetensorsRef r2 = sf.at(ep + ".w2.weight");
                        r2.file->read(*r2.tensor, tmp.data());
                        std::uint8_t* d2 = h_w2 + static_cast<std::size_t>(i) * out_w2_exp;
                        for (int r = 0; r < kExpertLatent; ++r) {
                            std::memcpy(d2 + static_cast<std::size_t>(r) * out_w2_row,
                                        tmp.data() + static_cast<std::size_t>(r) * full_w2_row + w2_cb0,
                                        out_w2_row);
                        }
                        const SafetensorsRef r2s = sf.at(ep + ".w2.weight_scale");
                        r2s.file->read(*r2s.tensor, tmps.data());
                        std::uint8_t* d2s = h_w2s + static_cast<std::size_t>(i) * out_w2s_exp;
                        for (int r = 0; r < kExpertLatent; ++r) {
                            std::memcpy(d2s + static_cast<std::size_t>(r) * out_w2s_row,
                                        tmps.data() + static_cast<std::size_t>(r) * full_w2s_row + w2_sb0,
                                        out_w2s_row);
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();

            CUDA_CHECK(cudaMemcpyAsync(
                const_cast<std::uint8_t*>(dst.w2) + static_cast<std::size_t>(e0) * out_w2_exp,
                h_w2, static_cast<std::size_t>(cnt) * out_w2_exp, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(
                const_cast<std::uint8_t*>(dst.w2_scale) + static_cast<std::size_t>(e0) * out_w2s_exp,
                h_w2s, static_cast<std::size_t>(cnt) * out_w2s_exp, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            stats.bytes_read += static_cast<std::size_t>(cnt) *
                                (static_cast<std::size_t>(kExpertLatent) * (full_w2_row + full_w2s_row));
            stats.h2d_bytes += static_cast<std::size_t>(cnt) * (out_w2_exp + out_w2s_exp);
        }

        CUDA_CHECK(cudaFreeHost(h_w2));
        CUDA_CHECK(cudaFreeHost(h_w2s));
    }

    if (dst.w1_scale_s2 != nullptr) {
        k::moe_pack_w1_scale_s2(dst.w1_scale, inter,
                                const_cast<std::uint64_t*>(dst.w1_scale_s2), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (dst.has_sparse_w2()) {
        k::moe_pack_w2_col(dst.w2, dst.w2_scale, inter,
                           const_cast<std::uint8_t*>(dst.w2_col),
                           const_cast<std::uint8_t*>(dst.w2_col_scale),
                           const_cast<std::uint32_t*>(dst.w2_live_mask), stream);
        if (dst.w2_col_s2_base != nullptr) {
            k::moe_pack_w2_col_s2(dst.w2_scale, inter,
                                  const_cast<std::uint8_t*>(dst.w2_col_s2_base),
                                  const_cast<std::uint8_t*>(dst.w2_col_s2_deltas), stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    // Pack w1/w2 into 128B-aligned 8-row blk8 layout IN-PLACE strictly AFTER moe_pack_w2_col
    // finishes reading row-major w2 (0.00 GB extra VRAM; accelerates BOTH V5 decode & prefill).
    if (dst.w1_blk8 != nullptr) {
        k::moe_pack_w1_blk8(dst.w1, inter, const_cast<std::uint8_t*>(dst.w1_blk8), stream);
    }
    if (dst.w2_blk8 != nullptr) {
        k::moe_pack_w2_blk8(dst.w2, inter, const_cast<std::uint8_t*>(dst.w2_blk8), stream);
    }
    if (dst.w1_blk8 != nullptr || dst.w2_blk8 != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void load_dsa_weights(const SafetensorsModel& sf, const std::string& prefix,
                      const DsaWeights& dst, int tp, int rank, bool use_mxfp8, bool nvfp4_46,
                      DenseStaging& stg, cudaStream_t stream, WeightsLoadStats& stats) {
    const std::int32_t q_local = kDsaAttnOut / tp;
    const std::int32_t qkv_n   = q_local + 2 * kDsaKvDim;
    stg.ensure(static_cast<std::size_t>(qkv_n) * kHidden);
    read_bf16_slice(sf, prefix + ".attention.wq.weight", rank * q_local, q_local, 0, kHidden,
                    stg.host_bf16.data());
    read_bf16_slice(sf, prefix + ".attention.wk.weight", 0, kDsaKvDim, 0, kHidden,
                    stg.host_bf16.data() + static_cast<std::size_t>(q_local) * kHidden);
    read_bf16_slice(sf, prefix + ".attention.wv.weight", 0, kDsaKvDim, 0, kHidden,
                    stg.host_bf16.data() + static_cast<std::size_t>(q_local + kDsaKvDim) * kHidden);
    const bool qkv_use_qscale =
        use_mxfp8 &&
        has_matching_qscale(sf, prefix + ".attention.wq.weight",
                            prefix + ".attention.wq.qscale_weight") &&
        has_matching_qscale(sf, prefix + ".attention.wk.weight",
                            prefix + ".attention.wk.qscale_weight") &&
        has_matching_qscale(sf, prefix + ".attention.wv.weight",
                            prefix + ".attention.wv.qscale_weight");
    if (qkv_use_qscale) {
        const std::int32_t kb = kHidden >> 5;
        read_f32_slice(sf, prefix + ".attention.wq.qscale_weight", rank * q_local, q_local, 0, kb,
                       stg.host_qscale.data());
        read_f32_slice(sf, prefix + ".attention.wk.qscale_weight", 0, kDsaKvDim, 0, kb,
                       stg.host_qscale.data() + static_cast<std::size_t>(q_local) * kb);
        read_f32_slice(sf, prefix + ".attention.wv.qscale_weight", 0, kDsaKvDim, 0, kb,
                       stg.host_qscale.data() + static_cast<std::size_t>(q_local + kDsaKvDim) * kb);
    }
    upload_dense_mat(stg.host_bf16.data(), qkv_use_qscale ? stg.host_qscale.data() : nullptr,
                     dst.qkv, stg, stream, stats, nvfp4_46);

    // wo: [3072, 4096] -> col slice [rank * q_local .. +q_local)
    stg.ensure(static_cast<std::size_t>(kHidden) * q_local);
    read_bf16_slice(sf, prefix + ".attention.wo.weight", 0, kHidden, rank * q_local, q_local,
                    stg.host_bf16.data());
    const bool wo_use_qscale =
        use_mxfp8 && has_matching_qscale(sf, prefix + ".attention.wo.weight",
                                         prefix + ".attention.wo.qscale_weight");
    if (wo_use_qscale) {
        read_f32_slice(sf, prefix + ".attention.wo.qscale_weight", 0, kHidden, (rank * q_local) >> 5,
                       q_local >> 5, stg.host_qscale.data());
    }
    upload_dense_mat(stg.host_bf16.data(), wo_use_qscale ? stg.host_qscale.data() : nullptr, dst.wo,
                     stg, stream, stats, nvfp4_46);

    // Indexer (replicated):
    upload_f32(read_as_f32(sf, prefix + ".attention.indexer.q_input_norm.weight"), dst.idx_q_norm_w, stream, stats);
    upload_f32(read_as_f32(sf, prefix + ".attention.indexer.q_input_norm.bias"), dst.idx_q_norm_b, stream, stats);
    upload_f32(read_as_f32(sf, prefix + ".attention.indexer.k_norm.weight"), dst.idx_k_norm_w, stream, stats);
    upload_f32(read_as_f32(sf, prefix + ".attention.indexer.k_norm.bias"), dst.idx_k_norm_b, stream, stats);

    stg.ensure(static_cast<std::size_t>(kIndexerQRows) * kHidden);
    read_bf16_slice(sf, prefix + ".attention.indexer.wq_b.weight", 0, kIndexerQRows, 0, kHidden,
                    stg.host_bf16.data());
    const bool idx_use_qscale =
        use_mxfp8 && has_matching_qscale(sf, prefix + ".attention.indexer.wq_b.weight",
                                         prefix + ".attention.indexer.wq_b.qscale_weight");
    if (idx_use_qscale) {
        read_f32_slice(sf, prefix + ".attention.indexer.wq_b.qscale_weight", 0, kIndexerQRows, 0,
                       kHidden >> 5, stg.host_qscale.data());
    }
    upload_dense_mat(stg.host_bf16.data(), idx_use_qscale ? stg.host_qscale.data() : nullptr,
                     dst.idx_wq_b, stg, stream, stats, nvfp4_46);

    stg.ensure(static_cast<std::size_t>(kIndexerKwRows) * kHidden);
    read_bf16_slice(sf, prefix + ".attention.indexer.wk.weight", 0, kIndexerHeadDim, 0, kHidden,
                    stg.host_bf16.data());
    read_bf16_slice(sf, prefix + ".attention.indexer.weights_proj.weight", 0, kIndexerHeads, 0,
                    kHidden,
                    stg.host_bf16.data() + static_cast<std::size_t>(kIndexerHeadDim) * kHidden);
    upload_bf16_mat(stg.host_bf16.data(), dst.idx_kw, stream, stats);
}

void load_moe_weights(const SafetensorsModel& sf, const std::string& prefix, bool is_trunk,
                      const MoeWeights& dst, int tp, int rank, bool use_mxfp8, bool nvfp4_46,
                      DenseStaging& stg, DeviceUploader& uploader, cudaStream_t stream,
                      WeightsLoadStats& stats) {
    if (is_trunk) {
        upload_f32(read_as_f32(sf, prefix + ".shortcut_moe_reader.read_logit"),
                   dst.shortcut_read_logit, stream, stats);
    }
    upload_f32(read_as_f32(sf, prefix + ".shortcut_moe_pre_norm.weight"), dst.shortcut_norm, stream, stats);
    upload_f32(read_as_f32(sf, prefix + ".router_biases"), dst.router_biases, stream, stats);
    upload_f32(read_as_f32(sf, prefix + ".routed_expert_norm.weight"), dst.latent_norm, stream, stats);

    stg.ensure(static_cast<std::size_t>(kExperts) * kHidden);
    read_bf16_slice(sf, prefix + ".gate.weight", 0, kExperts, 0, kHidden, stg.host_bf16.data());
    upload_bf16_mat(stg.host_bf16.data(), dst.gate, stream, stats);

    stg.ensure(static_cast<std::size_t>(kExpertLatent) * kHidden);
    read_bf16_slice(sf, prefix + ".routed_expert_down_proj.weight", 0, kExpertLatent, 0, kHidden,
                    stg.host_bf16.data());
    upload_bf16_mat(stg.host_bf16.data(), dst.down_proj, stream, stats);

    // Column-shard routed_expert_up_proj [3072, 768] -> [3072, 768 / tp] across TP ranks;
    // partials add directly into shared_w2 before its existing TP=2 AllReduce (zero extra AR!).
    const std::int32_t lat_local = kExpertLatent / tp;
    stg.ensure(static_cast<std::size_t>(kHidden) * lat_local);
    read_bf16_slice(sf, prefix + ".routed_expert_up_proj.weight", 0, kHidden, rank * lat_local,
                    lat_local, stg.host_bf16.data());
    upload_bf16_mat(stg.host_bf16.data(), dst.up_proj, stream, stats);

    // Shared experts (sharded inter = 4096 / tp):
    const std::int32_t sh_local = kSharedInter / tp;
    stg.ensure(static_cast<std::size_t>(sh_local) * kHidden);
    read_bf16_slice(sf, prefix + ".shared_experts.w1.weight", rank * sh_local, sh_local, 0, kHidden,
                    stg.host_bf16.data());
    const bool sh1_use_qscale =
        use_mxfp8 && has_matching_qscale(sf, prefix + ".shared_experts.w1.weight",
                                         prefix + ".shared_experts.w1.qscale_weight");
    if (sh1_use_qscale) {
        read_f32_slice(sf, prefix + ".shared_experts.w1.qscale_weight", rank * sh_local, sh_local,
                       0, kHidden >> 5, stg.host_qscale.data());
    }
    upload_dense_mat(stg.host_bf16.data(), sh1_use_qscale ? stg.host_qscale.data() : nullptr,
                     dst.shared_w1, stg, stream, stats, nvfp4_46);

    read_bf16_slice(sf, prefix + ".shared_experts.w2.weight", 0, kHidden, rank * sh_local, sh_local,
                    stg.host_bf16.data());
    const bool sh2_use_qscale =
        use_mxfp8 && has_matching_qscale(sf, prefix + ".shared_experts.w2.weight",
                                         prefix + ".shared_experts.w2.qscale_weight");
    if (sh2_use_qscale) {
        read_f32_slice(sf, prefix + ".shared_experts.w2.qscale_weight", 0, kHidden,
                       (rank * sh_local) >> 5, sh_local >> 5, stg.host_qscale.data());
    }
    upload_dense_mat(stg.host_bf16.data(), sh2_use_qscale ? stg.host_qscale.data() : nullptr,
                     dst.shared_w2, stg, stream, stats, nvfp4_46);

    load_mxfp4_experts(sf, prefix, dst.experts, tp, rank, uploader, stream, stats);
}

std::uint64_t fnv1a_i32_vec(const std::vector<std::int32_t>& ids) noexcept {
    if (ids.empty()) return 0u;
    std::uint64_t h = 14695981039346656037ull;
    for (std::int32_t v : ids) {
        const auto u = static_cast<std::uint32_t>(v);
        for (int b = 0; b < 4; ++b) {
            h ^= static_cast<std::uint64_t>((u >> (b * 8)) & 0xFFu);
            h *= 1099511628211ull;
        }
    }
    return h != 0u ? h : 1u;
}

void validate_mtp_id_map(const std::vector<std::int32_t>& ids, const char* source) {
    if (ids.empty()) {
        throw std::invalid_argument(std::string(source) + ": mtp_id_map is empty");
    }
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(kVocab), 0u);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const std::int32_t id = ids[i];
        if (id < 0 || id >= kVocab) {
            throw std::invalid_argument(std::string(source) + ": token id " + std::to_string(id) +
                                        " out of range [0, " + std::to_string(kVocab) + ")");
        }
        if (seen[static_cast<std::size_t>(id)] != 0u) {
            throw std::invalid_argument(std::string(source) + ": duplicate token id " +
                                        std::to_string(id));
        }
        seen[static_cast<std::size_t>(id)] = 1u;
    }
}

std::vector<std::int32_t> load_mtp_id_map_file(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("CHONKENGINE_MTP_ID_MAP: failed to open " + path.string());
    }
    const std::streamsize sz = f.tellg();
    if (sz <= 0) {
        throw std::invalid_argument("CHONKENGINE_MTP_ID_MAP: empty file " + path.string());
    }
    f.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("CHONKENGINE_MTP_ID_MAP: failed to read " + path.string());
    }

    const std::string ext = path.extension().string();
    bool is_binary        = (ext == ".bin" || ext == ".i32");
    if (!is_binary) {
        for (std::size_t i = 0; i < std::min<std::size_t>(buf.size(), 256u); ++i) {
            const std::uint8_t c = buf[i];
            if (c == 0u || (c < 0x09u) || (c > 0x0Du && c < 0x20u) || c >= 0x7Fu) {
                is_binary = true;
                break;
            }
        }
    }

    std::vector<std::int32_t> ids;
    if (is_binary) {
        if ((buf.size() & 3u) != 0u) {
            throw std::invalid_argument("CHONKENGINE_MTP_ID_MAP: binary size not multiple of 4: " +
                                        path.string());
        }
        ids.resize(buf.size() / sizeof(std::int32_t));
        std::memcpy(ids.data(), buf.data(), buf.size());
    } else {
        std::string text(reinterpret_cast<const char*>(buf.data()), buf.size());
        std::istringstream iss(text);
        std::string line;
        while (std::getline(iss, line)) {
            const std::size_t hash_pos = line.find('#');
            if (hash_pos != std::string::npos) line.resize(hash_pos);
            for (char& ch : line) {
                if (ch == ',') ch = ' ';
            }
            std::istringstream lss(line);
            std::int64_t v = 0;
            while (lss >> v) {
                if (v < 0 || v >= kVocab) {
                    throw std::invalid_argument("CHONKENGINE_MTP_ID_MAP: token id out of range");
                }
                ids.push_back(static_cast<std::int32_t>(v));
            }
        }
    }
    validate_mtp_id_map(ids, "CHONKENGINE_MTP_ID_MAP");
    return ids;
}

std::vector<std::int32_t> load_mtp_id_map_from_model(const SafetensorsModel& sf) {
    const char* tensor_name = sf.contains("mtp_id_map")    ? "mtp_id_map"
                              : sf.contains("draft_id_map") ? "draft_id_map"
                                                            : nullptr;
    if (tensor_name == nullptr) return {};
    const SafetensorsRef ref = sf.at(tensor_name);
    if (ref->shape.size() != 1 || ref->numel() <= 0) {
        throw std::invalid_argument(std::string("weights: expected 1D tensor for ") + tensor_name);
    }
    const std::size_t count = static_cast<std::size_t>(ref->numel());
    std::vector<std::int32_t> ids(count);
    if (ref->dtype == "I32") {
        ref.file->read(*ref.tensor, ids.data());
    } else if (ref->dtype == "I64") {
        std::vector<std::int64_t> tmp(count);
        ref.file->read(*ref.tensor, tmp.data());
        for (std::size_t i = 0; i < count; ++i) {
            if (tmp[i] < 0 || tmp[i] >= kVocab) {
                throw std::invalid_argument(std::string("weights: out-of-range id in ") + tensor_name);
            }
            ids[i] = static_cast<std::int32_t>(tmp[i]);
        }
    } else {
        throw std::invalid_argument(std::string("weights: unsupported dtype ") + ref->dtype +
                                    " for " + tensor_name);
    }
    validate_mtp_id_map(ids, tensor_name);
    return ids;
}

std::uint32_t parse_layer_mask(const char* env, const char* env_name, int max_layers) {
    if (env == nullptr || *env == '\0') return 0u;
    std::string s(env);
    s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c) != 0; }),
            s.end());
    if (s.empty() || s == "none" || s == "0") return 0u;
    if (s == "all") {
        return (max_layers >= 32) ? 0xFFFFFFFFu : ((1u << static_cast<unsigned>(max_layers)) - 1u);
    }
    if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        unsigned long v = 0;
        std::size_t pos = 0;
        try {
            v = std::stoul(s, &pos, 16);
        } catch (...) {
            throw std::invalid_argument(std::string(env_name) + ": invalid hex mask: " + s);
        }
        if (pos != s.size() || v > 0xFFFFFFFFul) {
            throw std::invalid_argument(std::string(env_name) + ": invalid hex mask: " + s);
        }
        return static_cast<std::uint32_t>(v);
    }
    std::uint32_t mask = 0u;
    std::size_t start  = 0;
    while (start < s.size()) {
        std::size_t comma = s.find(',', start);
        if (comma == std::string::npos) comma = s.size();
        const std::string tok = s.substr(start, comma - start);
        start                 = comma + 1;
        if (tok.empty()) continue;
        const std::size_t dash = tok.find('-');
        auto parse_idx         = [&](const std::string& p) -> int {
            std::size_t pos = 0;
            int idx         = 0;
            try {
                idx = std::stoi(p, &pos, 10);
            } catch (...) {
                throw std::invalid_argument(std::string(env_name) + ": bad layer index: " + p);
            }
            if (pos != p.size() || idx < 0 || idx >= max_layers) {
                throw std::invalid_argument(std::string(env_name) + ": layer out of [0, " +
                                            std::to_string(max_layers - 1) + "]: " + p);
            }
            return idx;
        };
        if (dash == std::string::npos) {
            mask |= (1u << static_cast<unsigned>(parse_idx(tok)));
        } else {
            const int lo = parse_idx(tok.substr(0, dash));
            const int hi = parse_idx(tok.substr(dash + 1));
            if (lo > hi) {
                throw std::invalid_argument(std::string(env_name) + ": reversed range: " + tok);
            }
            for (int i = lo; i <= hi; ++i) mask |= (1u << static_cast<unsigned>(i));
        }
    }
    return mask;
}

void read_bf16_rows_indexed(const SafetensorsModel& sf, const std::string& name,
                            const std::vector<std::int32_t>& row_ids, std::int32_t cols,
                            int num_threads, std::uint16_t* dst) {
    const SafetensorsRef ref = sf.at(name);
    if (ref->dtype != "BF16" || ref->shape.size() != 2 || ref->shape[1] != cols) {
        throw std::runtime_error("weights: expected 2D BF16 [*," + std::to_string(cols) + "] for " +
                                 name);
    }
    const std::size_t n_rows     = row_ids.size();
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(cols) * 2u;
    const int workers            = std::max(1, std::min<int>(num_threads, static_cast<int>(n_rows)));
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(workers));
    for (int w = 0; w < workers; ++w) {
        threads.emplace_back([&, w]() {
            for (std::size_t i = static_cast<std::size_t>(w); i < n_rows; i += static_cast<std::size_t>(workers)) {
                const std::uint64_t off =
                    ref->offset + static_cast<std::uint64_t>(row_ids[i]) * row_bytes;
                ref.file->read_range(off, row_bytes, dst + i * static_cast<std::size_t>(cols));
            }
        });
    }
    for (auto& th : threads) th.join();
}

}  // namespace

WeightSwitches WeightSwitches::from_env() {
    const auto value = [](const char* name, std::int32_t fallback) {
        const char* v = std::getenv(name);
        return (v && *v) ? static_cast<std::int32_t>(std::atoi(v)) : fallback;
    };
    const auto on = [&](const char* name) { return static_cast<std::int32_t>(value(name, 1) != 0); };
    const auto format = [](const char* name, const char* fallback, bool allow_nvfp4 = true) {
        const char* v = std::getenv(name);
        const std::string s = (v && *v) ? v : fallback;
        if (s == "fp8") return WeightFormat::Fp8;
        if (s == "q5") return WeightFormat::Q5;
        if (s == "q6") return WeightFormat::Q6;
        if (s == "e2m3") return WeightFormat::E2m3;
        if (s == "nvfp4" && allow_nvfp4) return WeightFormat::Nvfp4;
        throw std::invalid_argument(std::string(name) + "=" + s + ": expected fp8, q5, q6, e2m3" +
                                    (allow_nvfp4 ? " or nvfp4" : ""));
    };
    // Q5Aligned8x16 BF16->FP32 MMA beats MXFP8 on GB10 across T=5..32 (-1.7..2.2 ms @ T=16),
    // so trunk_lowbit_max_t defaults to 32 (NVFP4 stays capped at kDraftLowbitMaxT = 8).
    const std::int32_t max_t = value("CHONKENGINE_TRUNK_LOWBIT_MAX_T", 32);
    if (max_t < 1 || max_t > 32) {
        throw std::invalid_argument("CHONKENGINE_TRUNK_LOWBIT_MAX_T must be in [1, 32]");
    }
    const std::int32_t mtp_shortlist = std::max(0, value("CHONKENGINE_MTP_SHORTLIST", 65536));
    std::uint64_t id_map_hash = 0u;
    if (const char* id_map_env = std::getenv("CHONKENGINE_MTP_ID_MAP");
        id_map_env != nullptr && *id_map_env != '\0') {
        auto ids = load_mtp_id_map_file(id_map_env);
        if (mtp_shortlist > 0 && static_cast<std::size_t>(mtp_shortlist) < ids.size()) {
            ids.resize(static_cast<std::size_t>(mtp_shortlist));
        }
        id_map_hash = fnv1a_i32_vec(ids);
    }
    const std::int32_t nvfp4_had = value("CHONKENGINE_NVFP4_HADAMARD", 64);
    if (nvfp4_had != 0 && nvfp4_had != 32 && nvfp4_had != 64 && nvfp4_had != 128) {
        throw std::invalid_argument("CHONKENGINE_NVFP4_HADAMARD must be 0, 32, 64, or 128");
    }
    return {.nvfp4_draft_head   = on("CHONKENGINE_NVFP4_DRAFT_HEAD"),
            .nvfp4_mtp_layer    = on("CHONKENGINE_NVFP4_MTP_LAYER"),
            .mtp_shortlist      = mtp_shortlist,
            .lbf12              = on("CHONKENGINE_LBF12"),
            .sparse_w2          = on("CHONKENGINE_SPARSE_W2"),
            .w1_scale_s2        = on("CHONKENGINE_W1_SCALE_S2"),
            .w2_scale_s2        = on("CHONKENGINE_W2_SCALE_S2"),
            // The checkpoint ships GDP and the head in BF16. Unified Q5Aligned8x16 (5.25 bpw) on
            // GDP QKV beats MXFP8 across T=1..32 with lower KL; OCP MXFP6 E2M3 (6.25 bpw,
            // 2-candidate MSE UE8M0) on gdp.wo, shared, dense, and dsa hits 95-102% GB10 STREAM
            // and lower 40K KL than MXFP8 while keeping MXFP8 for prefill; screened head uses
            // Q6Split V3.
            .trunk_gdp_qkv      = format("CHONKENGINE_TRUNK_GDP_QKV", "q5"),
            .trunk_gdp_wo       = format("CHONKENGINE_TRUNK_GDP_WO", "e2m3"),
            .trunk_shared       = format("CHONKENGINE_TRUNK_SHARED", "e2m3"),
            .trunk_dense        = format("CHONKENGINE_TRUNK_DENSE", "e2m3"),
            .trunk_dsa          = format("CHONKENGINE_TRUNK_DSA", "e2m3"),
            .trunk_head         = format("CHONKENGINE_TRUNK_HEAD", "q6", false),
            .screened_head      = on("CHONKENGINE_SCREENED_HEAD"),
            .trunk_lowbit_max_t = max_t,
            .nvfp4_46           = static_cast<std::int32_t>(value("CHONKENGINE_NVFP4_46", 1) != 0),
            .nvfp4_hadamard     = nvfp4_had,
            .gdp_qkv_nvfp4_mask = parse_layer_mask(std::getenv("CHONKENGINE_GDP_QKV_LAYERS"),
                                                   "CHONKENGINE_GDP_QKV_LAYERS", kGdpLayers),
            .shared_nvfp4_mask  = parse_layer_mask(std::getenv("CHONKENGINE_SHARED_NVFP4_LAYERS"),
                                                   "CHONKENGINE_SHARED_NVFP4_LAYERS", 28),
            .q8_moe_down        = on("CHONKENGINE_Q8_MOE_DOWN"),
            .moe_v5             = static_cast<std::uint32_t>(on("CHONKENGINE_MOE_V5")),
            .mtp_id_map_hash    = id_map_hash};
}

std::string WeightSwitches::describe() const {
    const auto item = [](const char* name, std::int32_t v) {
        return std::string(name) + "=" + std::to_string(v);
    };
    const auto format = [](const char* name, WeightFormat f) {
        constexpr const char* kNames[] = {"fp8", "q6", "nvfp4", "q5", "e2m3"};
        return std::string(name) + "=" + kNames[static_cast<int>(f)];
    };
    std::string out =
        item("NVFP4_DRAFT_HEAD", nvfp4_draft_head) + item(" NVFP4_MTP_LAYER", nvfp4_mtp_layer) +
        item(" MTP_SHORTLIST", mtp_shortlist) + item(" LBF12", lbf12) +
        item(" SPARSE_W2", sparse_w2) + item(" W1_SCALE_S2", w1_scale_s2) +
        item(" W2_SCALE_S2", w2_scale_s2) + format(" TRUNK_GDP_QKV", trunk_gdp_qkv) +
        format(" TRUNK_GDP_WO", trunk_gdp_wo) + format(" TRUNK_SHARED", trunk_shared) +
        format(" TRUNK_DENSE", trunk_dense) + format(" TRUNK_DSA", trunk_dsa) +
        format(" TRUNK_HEAD", trunk_head) + item(" SCREENED_HEAD", screened_head) +
        item(" TRUNK_LOWBIT_MAX_T", trunk_lowbit_max_t) + item(" NVFP4_46", nvfp4_46) +
        item(" NVFP4_HADAMARD", nvfp4_hadamard) +
        item(" Q8_MOE_DOWN", q8_moe_down) + item(" MOE_V5", static_cast<std::int32_t>(moe_v5));
    if (gdp_qkv_nvfp4_mask != 0u) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), " GDP_QKV_LAYERS=0x%08x", gdp_qkv_nvfp4_mask);
        out += buf;
    }
    if (shared_nvfp4_mask != 0u) {
        char buf[36];
        std::snprintf(buf, sizeof(buf), " SHARED_NVFP4_LAYERS=0x%08x", shared_nvfp4_mask);
        out += buf;
    }
    if (mtp_id_map_hash != 0u) {
        char buf[40];
        std::snprintf(buf, sizeof(buf), " MTP_ID_MAP=0x%016llx",
                      static_cast<unsigned long long>(mtp_id_map_hash));
        out += buf;
    }
    return out;
}

std::filesystem::path resolve_mtp_overlay(const std::filesystem::path& explicit_path) {
    if (!explicit_path.empty()) return explicit_path;
    const char* env = std::getenv("CHONKENGINE_MTP_OVERLAY");
    if (env != nullptr && *env != '\0') return std::filesystem::path(env);
    return {};
}

ModelWeights ModelWeights::load(const SafetensorsModel& model, cudaStream_t stream,
                                const WeightsOptions& options) {
    const auto t0 = std::chrono::steady_clock::now();
    const int tp  = options.tp_size;
    const int r   = options.tp_rank;
    if (tp != 1 && tp != 2) throw std::invalid_argument("ModelWeights: tp_size must be 1 or 2");
    if (r < 0 || r >= tp) throw std::invalid_argument("ModelWeights: invalid tp_rank");
    if (!options.mtp_overlay.empty() && !model.has_overlay()) {
        throw std::logic_error(
            "ModelWeights::load: options.mtp_overlay is set, call SafetensorsModel::apply_overlay first");
    }

    const bool use_mxfp8_scaled = !options.dense_bf16;
    const bool use_mxfp8_gdp    = !options.dense_bf16 && options.fp8_gdp;
    const bool use_mxfp8_head   = !options.dense_bf16 && options.fp8_lm_head;
    const WeightSwitches& sw    = options.switches;
    const auto nvfp4_if         = [](bool on) { return on ? WeightFormat::Nvfp4 : WeightFormat::Fp8; };
    const WeightFormat draft_format = nvfp4_if(use_mxfp8_head && sw.nvfp4_draft_head);
    const WeightFormat mtp_format   = nvfp4_if(use_mxfp8_scaled && sw.nvfp4_mtp_layer);
    const bool use_lbf12        = sw.lbf12;
    const bool use_sparse_w2    = sw.sparse_w2;
    const bool use_w1_scale_s2  = sw.w1_scale_s2;
    const bool use_w2_scale_s2  = sw.w2_scale_s2;
    const bool use_moe_v5        = (sw.moe_v5 != 0u);
    const bool use_nvfp4_46             = (sw.nvfp4_46 != 0);
    const std::uint8_t trunk_nvfp4_had  = static_cast<std::uint8_t>(sw.nvfp4_hadamard);
    const bool use_q8_moe_down = !options.dense_bf16 && (sw.q8_moe_down != 0);
    const bool has_mtp         = options.load_mtp && model.contains("mtp_linear.weight");

    const bool has_eagle3_fc = model.contains("eagle3_fc_fuse.weight");
    const bool has_eagle3_t0 = model.contains("eagle3_tap_norms.0.weight");
    const bool has_eagle3_t1 = model.contains("eagle3_tap_norms.1.weight");
    const bool has_eagle3_t2 = model.contains("eagle3_tap_norms.2.weight");
    if (has_eagle3_fc || has_eagle3_t0 || has_eagle3_t1 || has_eagle3_t2) {
        if (!(has_eagle3_fc && has_eagle3_t0 && has_eagle3_t1 && has_eagle3_t2)) {
            throw std::runtime_error(
                "ModelWeights: incomplete EAGLE-3 fusion tensors (expected "
                "eagle3_fc_fuse.weight and eagle3_tap_norms.{0,1,2}.weight)");
        }
    }
    const bool has_eagle3 = has_mtp && has_eagle3_fc;

    // Optional FR-Spec frequency-ranked draft vocabulary map (file or overlay tensor),
    // even/odd interleaved across TP=2 ranks (`local_i -> full_map[local_i * tp + rank]`).
    std::vector<std::int32_t> local_mtp_id_map;
    if (has_mtp) {
        std::vector<std::int32_t> full_map;
        if (const char* id_map_env = std::getenv("CHONKENGINE_MTP_ID_MAP");
            id_map_env != nullptr && *id_map_env != '\0') {
            full_map = load_mtp_id_map_file(id_map_env);
        } else {
            full_map = load_mtp_id_map_from_model(model);
        }
        if (!full_map.empty()) {
            // Allow CHONKENGINE_MTP_SHORTLIST (e.g. 16384 or 24576) to dynamically slice the
            // frequency-ranked prefix of the FR-Spec map (default 65536 keeps full 32K intact).
            if (sw.mtp_shortlist > 0 && static_cast<std::size_t>(sw.mtp_shortlist) < full_map.size()) {
                full_map.resize(static_cast<std::size_t>(sw.mtp_shortlist));
            }
            const std::int32_t align_g = tp * 32;
            const std::int32_t usable =
                (static_cast<std::int32_t>(full_map.size()) / align_g) * align_g;
            if (usable <= 0) {
                throw std::invalid_argument("ModelWeights: mtp_id_map has fewer than " +
                                            std::to_string(align_g) + " entries");
            }
            const std::int32_t local_n = usable / tp;
            local_mtp_id_map.resize(static_cast<std::size_t>(local_n));
            for (std::int32_t i = 0; i < local_n; ++i) {
                local_mtp_id_map[static_cast<std::size_t>(i)] =
                    full_map[static_cast<std::size_t>(i * tp + r)];
            }
        }
    }

    // Draft-head rows per rank. When `local_mtp_id_map` is non-empty, uses FR-Spec map;
    // otherwise contiguous BPE shortlist [0..mtp_shortlist) sharded across TP ranks.
    const std::int32_t mtp_vocab_local = [&]() -> std::int32_t {
        if (!local_mtp_id_map.empty()) {
            return static_cast<std::int32_t>(local_mtp_id_map.size());
        }
        const std::int32_t rows = sw.mtp_shortlist / (tp * 128) * 128;
        return (has_mtp && rows > 0 && rows < kVocab / tp) ? rows : kVocab / tp;
    }();

    const bool use_screened_head =
        use_mxfp8_head && sw.trunk_head == WeightFormat::Q6 && sw.screened_head != 0;

    ModelWeights w;
    w.tp_size_       = tp;
    w.tp_rank_       = r;
    w.screened_head_ = use_screened_head;

    // Two-pass layout over dense_ and experts_ DeviceBuffers.
    // Phase 1 groups all compact per-step-hot weights contiguously at the front of dense_
    // for cache locality with zero extra VRAM.
    auto layout = [&](Bump& bd, Bump& be) {
        const auto trunk = [&](std::int32_t n, std::int32_t k, bool mxfp8, WeightFormat f,
                               bool split_q6 = false) {
            // Q5Aligned8x16, E2M3, and Q6/Q6Split beat MXFP8 through T=32; NVFP4 beats/ties
            // through T=16 (kDraftLowbitMaxT) while MXFP8 native MMA wins at T > 16.
            const bool q5_aligned    = (f == WeightFormat::Q5 && (n & 7) == 0 && (k & 511) == 0);
            const std::int32_t max_t =
                (f == WeightFormat::Nvfp4 || (f == WeightFormat::Q5 && !q5_aligned))
                    ? std::min(sw.trunk_lowbit_max_t, kDraftLowbitMaxT)
                    : sw.trunk_lowbit_max_t;
            return bd.alloc_dense(n, k, mxfp8, f, max_t, split_q6, trunk_nvfp4_had);
        };

        // ---- Phase 1: Contiguous hot small weights for persisting L2 pinning (~17.7 MiB @ TP=2) ----
        // Priority 1: All norms, WideResConn logits, GDP conv/gating, router biases (~6.1 MiB).
        w.readout_logit_ = bd.alloc_f32(kStreams);
        w.final_norm_    = bd.alloc_f32(kHidden);
        for (int b = 0; b < kLayers; ++b) {
            BlockWeights& L = w.layers_[static_cast<std::size_t>(b)];
            L.spec          = kBlockSpecs[static_cast<std::size_t>(b)];

            L.attn_conn.read_logit      = bd.alloc_f32(kStreams);
            L.attn_conn.write_logit     = bd.alloc_f32(kStreams);
            L.attn_conn.retention_logit = bd.alloc_f32(kStreams);
            L.attn_norm                 = bd.alloc_f32(kHidden);

            if (!L.spec.is_dsa) {
                L.gdp.conv    = bd.alloc_f32((kGdpConvChannels / tp) * kGdpConvWidth);
                L.gdp.A_log   = bd.alloc_f32(kGdpValueHeads / tp);
                L.gdp.dt_bias = bd.alloc_f32(kGdpValueHeads / tp);
                L.gdp.o_norm  = bd.alloc_f32(kGdpOutDim / tp);
                if (tp == 2) {
                    L.gdp.A_log_peer   = bd.alloc_f32(kGdpValueHeads / tp);
                    L.gdp.dt_bias_peer = bd.alloc_f32(kGdpValueHeads / tp);
                }
            } else {
                L.dsa.idx_q_norm_w = bd.alloc_f32(kHidden);
                L.dsa.idx_q_norm_b = bd.alloc_f32(kHidden);
                L.dsa.idx_k_norm_w = bd.alloc_f32(kIndexerHeadDim);
                L.dsa.idx_k_norm_b = bd.alloc_f32(kIndexerHeadDim);
            }

            if (L.spec.ffn_kind != FfnKind::None) {
                L.ffn_conn.read_logit      = bd.alloc_f32(kStreams);
                L.ffn_conn.write_logit     = bd.alloc_f32(kStreams);
                L.ffn_conn.retention_logit = bd.alloc_f32(kStreams);
                L.ffn_norm                 = bd.alloc_f32(kHidden);
                if (L.spec.ffn_kind == FfnKind::Moe) {
                    L.moe.shortcut_read_logit = bd.alloc_f32(kStreams);
                    L.moe.shortcut_norm       = bd.alloc_f32(kHidden);
                    L.moe.router_biases       = bd.alloc_f32(kExperts);
                    L.moe.latent_norm         = bd.alloc_f32(kExpertLatent);
                }
            }
        }
        if (has_mtp) {
            w.mtp_.loaded            = true;
            w.mtp_.norm_e            = bd.alloc_f32(kHidden);
            w.mtp_.norm_h            = bd.alloc_f32(kHidden);
            w.mtp_.attn_norm         = bd.alloc_f32(kHidden);
            w.mtp_.dsa.idx_q_norm_w  = bd.alloc_f32(kHidden);
            w.mtp_.dsa.idx_q_norm_b  = bd.alloc_f32(kHidden);
            w.mtp_.dsa.idx_k_norm_w  = bd.alloc_f32(kIndexerHeadDim);
            w.mtp_.dsa.idx_k_norm_b  = bd.alloc_f32(kIndexerHeadDim);
            w.mtp_.ffn_norm          = bd.alloc_f32(kHidden);
            w.mtp_.moe.shortcut_norm = bd.alloc_f32(kHidden);
            w.mtp_.moe.router_biases = bd.alloc_f32(kExperts);
            w.mtp_.moe.latent_norm   = bd.alloc_f32(kExpertLatent);
            w.mtp_.final_norm        = bd.alloc_f32(kHidden);
            if (has_eagle3) {
                w.mtp_.has_eagle3_fusion = true;
                for (int i = 0; i < kEagle3Taps; ++i) {
                    w.mtp_.eagle3_tap_norms[static_cast<std::size_t>(i)] = bd.alloc_f32(kHidden);
                }
            }
        }

        // Priority 2: Compact decode-hot small projections (32x GDP w_decay_beta, 8x DSA idx_kw)
        // placed right after norms for contiguous cache locality at the front of the dense arena.
        for (int b = 0; b < kLayers; ++b) {
            BlockWeights& L = w.layers_[static_cast<std::size_t>(b)];
            if (!L.spec.is_dsa) {
                bd.alloc_bf16_hot(L.gdp.w_decay_beta, kGdpDecayBetaRows / tp, kHidden, use_lbf12);
            }
        }
        for (int b = 0; b < kLayers; ++b) {
            BlockWeights& L = w.layers_[static_cast<std::size_t>(b)];
            if (L.spec.is_dsa) {
                bd.alloc_bf16_hot(L.dsa.idx_kw, kIndexerKwRows, kHidden, use_lbf12);
            }
        }

        // ---- Phase 2: Streaming large dense weights & cold raw fallback slices ----
        w.lm_head_ = use_screened_head
                         ? bd.alloc_dense(kVocab / tp, kHidden, use_mxfp8_head, sw.trunk_head,
                                          k::kQ6ScreenMaxTokens, /*split_q6=*/true)
                         : trunk(kVocab / tp, kHidden, use_mxfp8_head, sw.trunk_head);
        w.mtp_vocab_local_ = mtp_vocab_local;
        if (!local_mtp_id_map.empty()) {
            w.mtp_id_map_dev_ = bd.alloc<std::int32_t>(mtp_vocab_local);
            w.mtp_lm_head_    = bd.alloc_dense(mtp_vocab_local, kHidden, use_mxfp8_head, draft_format);
        } else if (mtp_vocab_local < kVocab / tp) {
            w.mtp_lm_head_ = bd.alloc_dense(mtp_vocab_local, kHidden, use_mxfp8_head, draft_format);
        } else if (has_mtp && draft_format == WeightFormat::Nvfp4) {
            w.mtp_lm_head_.nvfp4        = bd.alloc_nvfp4(kVocab / tp, kHidden);
            w.mtp_lm_head_.lowbit_max_t = kDraftLowbitMaxT;
        }

        int moe_idx = 0;
        for (int b = 0; b < kLayers; ++b) {
            BlockWeights& L = w.layers_[static_cast<std::size_t>(b)];
            if (!L.spec.is_dsa) {
                const bool gdp_nvfp4_layer =
                    (L.spec.gdp_idx >= 0 && L.spec.gdp_idx < kGdpLayers &&
                     ((sw.gdp_qkv_nvfp4_mask >> static_cast<unsigned>(L.spec.gdp_idx)) & 1u) != 0u);
                const WeightFormat gdp_qkv_fmt =
                    gdp_nvfp4_layer ? WeightFormat::Nvfp4 : sw.trunk_gdp_qkv;
                L.gdp.wqkv_gate = trunk(kGdpQkvGateRows / tp, kHidden, use_mxfp8_gdp, gdp_qkv_fmt);
                bd.alloc_bf16_cold_raw(L.gdp.w_decay_beta, kGdpDecayBetaRows / tp, kHidden, use_lbf12);
                if (tp == 2) {
                    bd.alloc_bf16_hot(L.gdp.w_decay_beta_peer, kGdpDecayBetaRows / tp, kHidden,
                                      /*lbf12=*/false);
                }
                L.gdp.wo        = trunk(kHidden, kGdpOutDim / tp, use_mxfp8_gdp, sw.trunk_gdp_wo);
            } else {
                L.dsa.qkv      = trunk(kDsaAttnOut / tp + 2 * kDsaKvDim, kHidden, use_mxfp8_scaled, sw.trunk_dsa);
                L.dsa.wo       = trunk(kHidden, kDsaAttnOut / tp, use_mxfp8_scaled, sw.trunk_dsa);
                L.dsa.idx_wq_b = trunk(kIndexerQRows, kHidden, use_mxfp8_scaled, sw.trunk_dsa);
                bd.alloc_bf16_cold_raw(L.dsa.idx_kw, kIndexerKwRows, kHidden, use_lbf12);
            }

            if (L.spec.ffn_kind != FfnKind::None) {
                if (L.spec.ffn_kind == FfnKind::Dense) {
                    L.dense_ffn.w1 = trunk(kDenseFfnInter / tp, kHidden, use_mxfp8_scaled, sw.trunk_dense);
                    L.dense_ffn.w2 = trunk(kHidden, kDenseFfnInter / tp, use_mxfp8_scaled, sw.trunk_dense);
                } else {
                    const bool shared_nvfp4_layer =
                        (moe_idx < 28 &&
                         ((sw.shared_nvfp4_mask >> static_cast<unsigned>(moe_idx)) & 1u) != 0u);
                    const WeightFormat shared_fmt =
                        shared_nvfp4_layer ? WeightFormat::Nvfp4 : sw.trunk_shared;
                    ++moe_idx;
                    L.moe.gate      = bd.alloc_bf16(kExperts, kHidden, use_lbf12);
                    L.moe.down_proj = use_q8_moe_down ? bd.alloc_bf16_q8(kExpertLatent, kHidden)
                                                      : bd.alloc_bf16(kExpertLatent, kHidden, use_lbf12);
                    L.moe.up_proj   = bd.alloc_bf16(kHidden, kExpertLatent / tp, use_lbf12);
                    L.moe.shared_w1 = trunk(kSharedInter / tp, kHidden, use_mxfp8_scaled, shared_fmt);
                    L.moe.shared_w2 = trunk(kHidden, kSharedInter / tp, use_mxfp8_scaled, shared_fmt);
                    L.moe.experts   = be.alloc_experts(kExpertInter / tp, use_sparse_w2,
                                                       use_w1_scale_s2, use_w2_scale_s2,
                                                       use_moe_v5);
                }
            }
        }

        if (has_mtp) {
            w.mtp_.mtp_linear   = bd.alloc_dense(kHidden, (2 * kHidden) / tp, use_mxfp8_scaled, mtp_format);
            w.mtp_.dsa.qkv      = bd.alloc_dense(kDsaAttnOut / tp + 2 * kDsaKvDim, kHidden, use_mxfp8_scaled, mtp_format);
            w.mtp_.dsa.wo       = bd.alloc_dense(kHidden, kDsaAttnOut / tp, use_mxfp8_scaled, mtp_format);
            w.mtp_.dsa.idx_wq_b = bd.alloc_dense(kIndexerQRows, kHidden, use_mxfp8_scaled, mtp_format);
            w.mtp_.dsa.idx_kw   = bd.alloc_bf16(kIndexerKwRows, kHidden, use_lbf12);
            w.mtp_.moe.gate      = bd.alloc_bf16(kExperts, kHidden, use_lbf12);
            w.mtp_.moe.down_proj = use_q8_moe_down
                                       ? bd.alloc_bf16_q8(kExpertLatent, kHidden)
                                       : bd.alloc_bf16(kExpertLatent, kHidden, use_lbf12);
            w.mtp_.moe.up_proj  = bd.alloc_bf16(kHidden, kExpertLatent / tp, use_lbf12);
            w.mtp_.moe.shared_w1 = bd.alloc_dense(kSharedInter / tp, kHidden, use_mxfp8_scaled, mtp_format);
            w.mtp_.moe.shared_w2 = bd.alloc_dense(kHidden, kSharedInter / tp, use_mxfp8_scaled, mtp_format);
            w.mtp_.moe.experts  = be.alloc_experts(kExpertInter / tp, use_sparse_w2,
                                                   use_w1_scale_s2, use_w2_scale_s2, use_moe_v5);
            if (has_eagle3) {
                w.mtp_.eagle3_fc_fuse =
                    bd.alloc_dense(kHidden, kEagle3Taps * kHidden, use_mxfp8_scaled, mtp_format);
            }
        }
    };

    Bump size_d, size_e;
    layout(size_d, size_e);
    w.dense_   = DeviceBuffer(align256(size_d.offset));
    w.experts_ = DeviceBuffer(align256(size_e.offset));
    Bump bind_d{static_cast<std::uint8_t*>(w.dense_.p), 0};
    Bump bind_e{static_cast<std::uint8_t*>(w.experts_.p), 0};
    layout(bind_d, bind_e);

    // Load tok_embeddings.weight directly into 2 MiB-paged cudaMalloc device memory
    // (eliminates GB10 ATS/SMMU TLB penalties on random token IDs with 0 net RAM increase).
    {
        const SafetensorsRef emb_ref = model.at("tok_embeddings.weight");
        HostRegion staging(emb_ref->bytes);
        emb_ref.file->read(*emb_ref.tensor, staging.data());
        w.embed_dev_ = DeviceBuffer(emb_ref->bytes);
        CUDA_CHECK(cudaMemcpyAsync(w.embed_dev_.p, staging.data(), emb_ref->bytes,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        w.embedding_.host   = nullptr;
        w.embedding_.device = static_cast<const __nv_bfloat16*>(w.embed_dev_.p);
        w.embedding_.rows   = kVocab;
        w.embedding_.cols   = kHidden;
        w.stats_.bytes_read += emb_ref->bytes;
        w.stats_.h2d_bytes += emb_ref->bytes;
    }

    DenseStaging stg;
    DeviceUploader uploader(UploadOptions{
        .chunk_bytes     = 32u << 20,
        .staging_buffers = 8,
        .reader_threads  = std::max(1, options.read_threads),
    });

    // Global readout + norm + lm_head.
    upload_f32(read_as_f32(model, "wide_residual_readout.read_logit"), w.readout_logit_, stream, w.stats_);
    upload_f32(read_as_f32(model, "norm.weight"), w.final_norm_, stream, w.stats_);
    {
        const std::int32_t v_local = kVocab / tp;
        stg.ensure(static_cast<std::size_t>(v_local) * kHidden);
        read_bf16_slice(model, "output.weight", r * v_local, v_local, 0, kHidden, stg.host_bf16.data());
        upload_dense_mat(stg.host_bf16.data(), nullptr, w.lm_head_, stg, stream, w.stats_, use_nvfp4_46);
        if (!local_mtp_id_map.empty()) {
            const std::size_t map_bytes = local_mtp_id_map.size() * sizeof(std::int32_t);
            CUDA_CHECK(cudaMemcpyAsync(const_cast<std::int32_t*>(w.mtp_id_map_dev_),
                                       local_mtp_id_map.data(), map_bytes,
                                       cudaMemcpyHostToDevice, stream));
            w.stats_.h2d_bytes += map_bytes;
            stg.ensure(static_cast<std::size_t>(mtp_vocab_local) * kHidden);
            read_bf16_rows_indexed(model, "output.weight", local_mtp_id_map, kHidden,
                                   options.read_threads, stg.host_bf16.data());
            upload_dense_mat(stg.host_bf16.data(), nullptr, w.mtp_lm_head_, stg, stream, w.stats_,
                             use_nvfp4_46);
        } else if (w.mtp_lm_head_.valid()) {
            read_bf16_slice(model, "output.weight", r * mtp_vocab_local, mtp_vocab_local, 0, kHidden,
                            stg.host_bf16.data());
            upload_dense_mat(stg.host_bf16.data(), nullptr, w.mtp_lm_head_, stg, stream, w.stats_,
                             use_nvfp4_46);
        } else if (w.mtp_lm_head_.is_nvfp4()) {
            const auto& q = w.mtp_lm_head_.nvfp4;
            k::quantize_bf16_to_nvfp4_auto(static_cast<const __nv_bfloat16*>(stg.bf16_buf.p), q.n, q.k,
                                           const_cast<std::uint8_t*>(q.codes),
                                           const_cast<std::uint8_t*>(q.scales),
                                           const_cast<float*>(q.row_scales), stream, use_nvfp4_46);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    // All 40 decoder blocks.
    for (int b = 0; b < kLayers; ++b) {
        const BlockWeights& L   = w.layers_[static_cast<std::size_t>(b)];
        const std::string mpref = "layers." + std::to_string(L.spec.mixer_sublayer);

        upload_f32(read_as_f32(model, mpref + ".attention_connection.reader.read_logit"),
                   L.attn_conn.read_logit, stream, w.stats_);
        upload_f32(read_as_f32(model, mpref + ".attention_connection.writer.write_logit"),
                   L.attn_conn.write_logit, stream, w.stats_);
        upload_f32(read_as_f32(model, mpref + ".attention_connection.writer.discount.retention_logit"),
                   L.attn_conn.retention_logit, stream, w.stats_);
        upload_f32(read_as_f32(model, mpref + ".attention_norm.weight"),
                   L.attn_norm, stream, w.stats_);

        if (!L.spec.is_dsa) {
            const std::int32_t q_l = kGdpQDim / tp;
            const std::int32_t k_l = kGdpKDim / tp;
            const std::int32_t v_l = kGdpVDim / tp;
            const std::int32_t o_l = kGdpOutDim / tp;
            const std::int32_t h_l = kGdpValueHeads / tp;

            // Pack wq | wk | wv | wo_gate along dim 0.
            stg.ensure(static_cast<std::size_t>(q_l + k_l + v_l + o_l) * kHidden);
            std::size_t row_off = 0;
            read_bf16_slice(model, mpref + ".attention.wq.weight", r * q_l, q_l, 0, kHidden,
                            stg.host_bf16.data() + row_off * kHidden);
            row_off += q_l;
            read_bf16_slice(model, mpref + ".attention.wk.weight", r * k_l, k_l, 0, kHidden,
                            stg.host_bf16.data() + row_off * kHidden);
            row_off += k_l;
            read_bf16_slice(model, mpref + ".attention.wv.weight", r * v_l, v_l, 0, kHidden,
                            stg.host_bf16.data() + row_off * kHidden);
            row_off += v_l;
            read_bf16_slice(model, mpref + ".attention.wo_gate.weight", r * o_l, o_l, 0, kHidden,
                            stg.host_bf16.data() + row_off * kHidden);
            upload_dense_mat(stg.host_bf16.data(), nullptr, L.gdp.wqkv_gate, stg, stream, w.stats_,
                             use_nvfp4_46);

            // Pack w_decay | w_beta.
            stg.ensure(static_cast<std::size_t>(h_l * 4) * kHidden);
            read_bf16_slice(model, mpref + ".attention.w_decay.weight", r * h_l, h_l, 0, kHidden,
                            stg.host_bf16.data());
            read_bf16_slice(model, mpref + ".attention.w_beta.weight", r * (h_l * 3), h_l * 3, 0,
                            kHidden, stg.host_bf16.data() + static_cast<std::size_t>(h_l) * kHidden);
            upload_bf16_mat(stg.host_bf16.data(), L.gdp.w_decay_beta, stream, w.stats_);

            if (tp == 2) {
                const int peer_r = 1 - r;
                read_bf16_slice(model, mpref + ".attention.w_decay.weight", peer_r * h_l, h_l, 0,
                                kHidden, stg.host_bf16.data());
                read_bf16_slice(model, mpref + ".attention.w_beta.weight", peer_r * (h_l * 3),
                                h_l * 3, 0, kHidden,
                                stg.host_bf16.data() + static_cast<std::size_t>(h_l) * kHidden);
                upload_bf16_mat(stg.host_bf16.data(), L.gdp.w_decay_beta_peer, stream, w.stats_);
            }

            // Pack q_conv1d | k_conv1d | v_conv1d -> FP32 [(q_l + k_l + v_l) * 4].
            std::vector<float> conv_all;
            conv_all.reserve(static_cast<std::size_t>(q_l + k_l + v_l) * kGdpConvWidth);
            auto append_conv = [&](const std::string& suffix, std::int32_t c_local) {
                auto v = read_as_f32(model, mpref + suffix,
                                     static_cast<std::size_t>(r * c_local) * kGdpConvWidth,
                                     static_cast<std::size_t>(c_local) * kGdpConvWidth);
                conv_all.insert(conv_all.end(), v.begin(), v.end());
            };
            append_conv(".attention.q_conv1d.weight", q_l);
            append_conv(".attention.k_conv1d.weight", k_l);
            append_conv(".attention.v_conv1d.weight", v_l);
            upload_f32(conv_all, L.gdp.conv, stream, w.stats_);

            upload_f32(read_as_f32(model, mpref + ".attention.decay.A_log", r * h_l, h_l),
                       L.gdp.A_log, stream, w.stats_);
            upload_f32(read_as_f32(model, mpref + ".attention.decay.dt_bias", r * h_l, h_l),
                       L.gdp.dt_bias, stream, w.stats_);
            if (tp == 2) {
                const int peer_r = 1 - r;
                upload_f32(read_as_f32(model, mpref + ".attention.decay.A_log", peer_r * h_l, h_l),
                           L.gdp.A_log_peer, stream, w.stats_);
                upload_f32(
                    read_as_f32(model, mpref + ".attention.decay.dt_bias", peer_r * h_l, h_l),
                    L.gdp.dt_bias_peer, stream, w.stats_);
            }
            upload_f32(read_as_f32(model, mpref + ".attention.o_norm.weight", r * o_l, o_l),
                       L.gdp.o_norm, stream, w.stats_);

            // wo: [3072, 1536] -> col slice [r * o_l .. +o_l)
            stg.ensure(static_cast<std::size_t>(kHidden) * o_l);
            read_bf16_slice(model, mpref + ".attention.wo.weight", 0, kHidden, r * o_l, o_l,
                            stg.host_bf16.data());
            upload_dense_mat(stg.host_bf16.data(), nullptr, L.gdp.wo, stg, stream, w.stats_,
                             use_nvfp4_46);
        } else {
            load_dsa_weights(model, mpref, L.dsa, tp, r, use_mxfp8_scaled, use_nvfp4_46, stg,
                             stream, w.stats_);
        }

        if (L.spec.ffn_kind != FfnKind::None) {
            const std::string fpref = "layers." + std::to_string(L.spec.ffn_sublayer);
            upload_f32(read_as_f32(model, fpref + ".ffn_connection.reader.read_logit"),
                       L.ffn_conn.read_logit, stream, w.stats_);
            upload_f32(read_as_f32(model, fpref + ".ffn_connection.writer.write_logit"),
                       L.ffn_conn.write_logit, stream, w.stats_);
            upload_f32(read_as_f32(model, fpref + ".ffn_connection.writer.discount.retention_logit"),
                       L.ffn_conn.retention_logit, stream, w.stats_);
            upload_f32(read_as_f32(model, fpref + ".ffn_norm.weight"), L.ffn_norm, stream, w.stats_);

            if (L.spec.ffn_kind == FfnKind::Dense) {
                const std::int32_t inter_l = kDenseFfnInter / tp;
                stg.ensure(static_cast<std::size_t>(inter_l) * kHidden);
                read_bf16_slice(model, fpref + ".ffn.ffn.w1.weight", r * inter_l, inter_l, 0,
                                kHidden, stg.host_bf16.data());
                const bool w1_use_qscale =
                    use_mxfp8_scaled &&
                    has_matching_qscale(model, fpref + ".ffn.ffn.w1.weight",
                                        fpref + ".ffn.ffn.w1.qscale_weight");
                if (w1_use_qscale) {
                    read_f32_slice(model, fpref + ".ffn.ffn.w1.qscale_weight", r * inter_l, inter_l,
                                   0, kHidden >> 5, stg.host_qscale.data());
                }
                upload_dense_mat(stg.host_bf16.data(),
                                 w1_use_qscale ? stg.host_qscale.data() : nullptr,
                                 L.dense_ffn.w1, stg, stream, w.stats_, use_nvfp4_46);

                read_bf16_slice(model, fpref + ".ffn.ffn.w2.weight", 0, kHidden, r * inter_l,
                                inter_l, stg.host_bf16.data());
                const bool w2_use_qscale =
                    use_mxfp8_scaled &&
                    has_matching_qscale(model, fpref + ".ffn.ffn.w2.weight",
                                        fpref + ".ffn.ffn.w2.qscale_weight");
                if (w2_use_qscale) {
                    read_f32_slice(model, fpref + ".ffn.ffn.w2.qscale_weight", 0, kHidden,
                                   (r * inter_l) >> 5, inter_l >> 5, stg.host_qscale.data());
                }
                upload_dense_mat(stg.host_bf16.data(),
                                 w2_use_qscale ? stg.host_qscale.data() : nullptr,
                                 L.dense_ffn.w2, stg, stream, w.stats_, use_nvfp4_46);
            } else {
                load_moe_weights(model, fpref, /*is_trunk=*/true, L.moe, tp, r, use_mxfp8_scaled,
                                 use_nvfp4_46, stg, uploader, stream, w.stats_);
            }
        }
    }

    // Built-in 3-token MTP layer.
    if (has_mtp) {
        upload_f32(read_as_f32(model, "mtp_norm_e.weight"), w.mtp_.norm_e, stream, w.stats_);
        upload_f32(read_as_f32(model, "mtp_norm_h.weight"), w.mtp_.norm_h, stream, w.stats_);
        upload_f32(read_as_f32(model, "mtp_norm.weight"), w.mtp_.final_norm, stream, w.stats_);

        const std::int32_t lin_k = (2 * kHidden) / tp;
        stg.ensure(static_cast<std::size_t>(kHidden) * lin_k);
        read_bf16_slice(model, "mtp_linear.weight", 0, kHidden, r * lin_k, lin_k,
                        stg.host_bf16.data());
        const bool mtp_lin_use_qscale =
            use_mxfp8_scaled &&
            has_matching_qscale(model, "mtp_linear.weight", "mtp_linear.qscale_weight");
        if (mtp_lin_use_qscale) {
            read_f32_slice(model, "mtp_linear.qscale_weight", 0, kHidden, (r * lin_k) >> 5,
                           lin_k >> 5, stg.host_qscale.data());
        }
        upload_dense_mat(stg.host_bf16.data(),
                         mtp_lin_use_qscale ? stg.host_qscale.data() : nullptr, w.mtp_.mtp_linear,
                         stg, stream, w.stats_, use_nvfp4_46);

        upload_f32(read_as_f32(model, "mtp_layers.0.attention_norm.weight"), w.mtp_.attn_norm,
                   stream, w.stats_);
        upload_f32(read_as_f32(model, "mtp_layers.0.ffn_norm.weight"), w.mtp_.ffn_norm, stream,
                   w.stats_);
        load_dsa_weights(model, "mtp_layers.0", w.mtp_.dsa, tp, r, use_mxfp8_scaled, use_nvfp4_46,
                         stg, stream, w.stats_);
        load_moe_weights(model, "mtp_layers.0", /*is_trunk=*/false, w.mtp_.moe, tp, r,
                         use_mxfp8_scaled, use_nvfp4_46, stg, uploader, stream, w.stats_);

        if (has_eagle3) {
            for (int i = 0; i < kEagle3Taps; ++i) {
                const std::string tname = "eagle3_tap_norms." + std::to_string(i) + ".weight";
                upload_f32(read_as_f32(model, tname),
                           w.mtp_.eagle3_tap_norms[static_cast<std::size_t>(i)], stream, w.stats_);
            }
            const SafetensorsRef fc_ref = model.at("eagle3_fc_fuse.weight");
            if (fc_ref->shape.size() != 2 || fc_ref->shape[0] != kHidden ||
                fc_ref->shape[1] != kEagle3Taps * kHidden) {
                throw std::runtime_error(
                    "weights: eagle3_fc_fuse.weight must have shape [3072, 9216]");
            }
            const bool fc_use_qscale =
                use_mxfp8_scaled &&
                has_matching_qscale(model, "eagle3_fc_fuse.weight", "eagle3_fc_fuse.qscale_weight");
            stg.ensure(static_cast<std::size_t>(kHidden) * (kEagle3Taps * kHidden));
            read_bf16_slice(model, "eagle3_fc_fuse.weight", 0, kHidden, 0, kEagle3Taps * kHidden,
                            stg.host_bf16.data());
            if (fc_use_qscale) {
                read_f32_slice(model, "eagle3_fc_fuse.qscale_weight", 0, kHidden, 0,
                               (kEagle3Taps * kHidden) >> 5, stg.host_qscale.data());
            }
            upload_dense_mat(stg.host_bf16.data(),
                             fc_use_qscale ? stg.host_qscale.data() : nullptr,
                             w.mtp_.eagle3_fc_fuse, stg, stream, w.stats_, use_nvfp4_46);
        }
    }

    w.stats_.dense_vram   = w.dense_.bytes;
    w.stats_.experts_vram = w.experts_.bytes;
    w.stats_.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return w;
}

}  // namespace chonkengine::model
