#include "model/vision_encoder.h"

#include "comm/allreduce_kernels.cuh"
#include "comm/rdma_transport.h"
#include "core/device.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace chonkengine::model {
namespace {

using namespace chonkengine::vision_dims;
namespace k = chonkengine::kernels;

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

float bf16_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<float> read_norm_f32(const SafetensorsModel& sf, const std::string& name) {
    const SafetensorsRef ref = sf.at(name);
    const std::size_t n      = static_cast<std::size_t>(ref->numel());
    std::vector<float> out(n);
    if (ref->dtype == "F32") {
        ref.file->read(*ref.tensor, out.data());
    } else if (ref->dtype == "BF16") {
        std::vector<std::uint16_t> raw(n);
        ref.file->read(*ref.tensor, raw.data());
        for (std::size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(raw[i]);
    } else {
        throw std::runtime_error("vision: unsupported norm dtype " + ref->dtype);
    }
    return out;
}

void read_bf16_slice(const SafetensorsModel& sf, const std::string& name, std::int32_t row0,
                     std::int32_t out_rows, std::int32_t col0, std::int32_t out_cols,
                     std::uint16_t* dst) {
    const SafetensorsRef ref = sf.at(name);
    const std::int64_t cols  = ref->shape.back();
    if (ref->shape.size() == 4) {
        // patch_conv.weight: [2048, 3, 14, 14] -> flat [2048, 588]
        ref.file->read(*ref.tensor, dst);
        return;
    }
    if (col0 == 0 && out_cols == cols) {
        ref.file->read_range(ref->offset + static_cast<std::uint64_t>(row0) * cols * 2u,
                             static_cast<std::uint64_t>(out_rows) * cols * 2u, dst);
    } else {
        for (std::int32_t r = 0; r < out_rows; ++r) {
            ref.file->read_range(
                ref->offset + (static_cast<std::uint64_t>(row0 + r) * cols + col0) * 2u,
                static_cast<std::uint64_t>(out_cols) * 2u,
                dst + static_cast<std::size_t>(r) * out_cols);
        }
    }
}

struct VisBump {
    std::uint8_t* base = nullptr;
    std::size_t off    = 0;
    template <class T>
    T* alloc(std::size_t n) {
        off = align256(off);
        T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
        off += n * sizeof(T);
        return p;
    }
};

template <class Transport>
std::uint32_t alloc_large_ar_slot_from(Transport* comm, std::uint32_t& fallback_toggle) noexcept {
    // Use RdmaTransport's shared 128/129 slot allocator when available so interleaved
    // VisionEncoder and Forward large collectives never collide on the same RDMA slot.
    if constexpr (requires(Transport& t) { t.alloc_large_ar_slot(); }) {
        if (comm != nullptr) {
            return static_cast<std::uint32_t>(comm->alloc_large_ar_slot());
        }
    }
    return 128u + (fallback_toggle++ & 1u);
}

}  // namespace

std::uint32_t VisionEncoder::alloc_large_ar_slot(comm::RdmaTransport* comm) noexcept {
    return alloc_large_ar_slot_from(comm != nullptr ? comm : comm_, large_ar_toggle_);
}

std::unique_ptr<VisionEncoder> VisionEncoder::try_load(const SafetensorsModel& sf,
                                                       cudaStream_t stream, int tp_size,
                                                       int tp_rank) {
    if (!sf.contains("vision_encoder.patch_conv.weight")) return nullptr;

    std::unique_ptr<VisionEncoder> enc(new VisionEncoder());
    enc->tp_size_ = tp_size;
    enc->tp_rank_ = tp_rank;

    const std::int32_t h_local     = kVisionHidden / tp_size;  // 2048 or 1024
    const std::int32_t inter_local = kVisionInter / tp_size;   // 6144 or 3072

    auto layout = [&](VisBump& b) {
        enc->patch_conv_w_    = b.alloc<__nv_bfloat16>(std::size_t(kVisionHidden) * kVisionPatchDim);
        enc->ln_pre_w_        = b.alloc<float>(kVisionHidden);
        for (int l = 0; l < kVisionDepth; ++l) {
            auto& blk      = enc->blocks_[static_cast<std::size_t>(l)];
            blk.attn_norm_w = b.alloc<float>(kVisionHidden);
            blk.qkv_w      = b.alloc<__nv_bfloat16>(std::size_t(3 * h_local) * kVisionHidden);
            blk.wo_w       = b.alloc<__nv_bfloat16>(std::size_t(kVisionHidden) * h_local);
            blk.ffn_norm_w = b.alloc<float>(kVisionHidden);
            blk.gate_up_w  = b.alloc<__nv_bfloat16>(std::size_t(2 * inter_local) * kVisionHidden);
            blk.down_w     = b.alloc<__nv_bfloat16>(std::size_t(kVisionHidden) * inter_local);
        }
        enc->pre_proj_norm_w_ = b.alloc<float>(kVisionHidden);
        enc->patch_merger_w_  = b.alloc<__nv_bfloat16>(std::size_t(kVisionHidden) * kVisionMergeDim);
        enc->adapter_w_in_    = b.alloc<__nv_bfloat16>(std::size_t(kVisionOutHidden) * kVisionHidden);
        enc->adapter_w_out_   = b.alloc<__nv_bfloat16>(std::size_t(kVisionOutHidden) * kVisionOutHidden);
    };

    VisBump sz;
    layout(sz);
    enc->weights_buf_ = DeviceBuffer(align256(sz.off));
    VisBump bind{static_cast<std::uint8_t*>(enc->weights_buf_.p), 0};
    layout(bind);

    enc->cublas_ws_ = DeviceBuffer(k::kVisionCublasWorkspaceBytes);

    std::vector<std::uint16_t> hbuf;
    auto upload_bf16 = [&](const __nv_bfloat16* dst, std::size_t elems) {
        CUDA_CHECK(cudaMemcpyAsync(const_cast<__nv_bfloat16*>(dst), hbuf.data(), elems * 2u,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    };
    auto upload_f32 = [&](const float* dst, const std::vector<float>& v) {
        CUDA_CHECK(cudaMemcpyAsync(const_cast<float*>(dst), v.data(), v.size() * 4u,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    hbuf.resize(std::size_t(kVisionHidden) * kVisionPatchDim);
    read_bf16_slice(sf, "vision_encoder.patch_conv.weight", 0, kVisionHidden, 0, kVisionPatchDim,
                    hbuf.data());
    upload_bf16(enc->patch_conv_w_, hbuf.size());
    upload_f32(enc->ln_pre_w_, read_norm_f32(sf, "vision_encoder.ln_pre.weight"));

    for (int l = 0; l < kVisionDepth; ++l) {
        const auto& blk   = enc->blocks_[static_cast<std::size_t>(l)];
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l);

        upload_f32(blk.attn_norm_w, read_norm_f32(sf, p + ".attention_norm.weight"));
        upload_f32(blk.ffn_norm_w, read_norm_f32(sf, p + ".ffn_norm.weight"));

        // Pack wq | wk | wv (sharded along dim 0 by tp_rank).
        hbuf.resize(std::size_t(3 * h_local) * kVisionHidden);
        read_bf16_slice(sf, p + ".attention.wq.weight", tp_rank * h_local, h_local, 0, kVisionHidden,
                        hbuf.data());
        read_bf16_slice(sf, p + ".attention.wk.weight", tp_rank * h_local, h_local, 0, kVisionHidden,
                        hbuf.data() + std::size_t(h_local) * kVisionHidden);
        read_bf16_slice(sf, p + ".attention.wv.weight", tp_rank * h_local, h_local, 0, kVisionHidden,
                        hbuf.data() + std::size_t(2 * h_local) * kVisionHidden);
        upload_bf16(blk.qkv_w, hbuf.size());

        // wo (sharded along dim 1).
        hbuf.resize(std::size_t(kVisionHidden) * h_local);
        read_bf16_slice(sf, p + ".attention.wo.weight", 0, kVisionHidden, tp_rank * h_local,
                        h_local, hbuf.data());
        upload_bf16(blk.wo_w, hbuf.size());

        // Pack gate(w1) | up(w3) (sharded along dim 0).
        hbuf.resize(std::size_t(2 * inter_local) * kVisionHidden);
        read_bf16_slice(sf, p + ".feed_forward.w1.weight", tp_rank * inter_local, inter_local, 0,
                        kVisionHidden, hbuf.data());
        read_bf16_slice(sf, p + ".feed_forward.w3.weight", tp_rank * inter_local, inter_local, 0,
                        kVisionHidden, hbuf.data() + std::size_t(inter_local) * kVisionHidden);
        upload_bf16(blk.gate_up_w, hbuf.size());

        // down(w2) (sharded along dim 1).
        hbuf.resize(std::size_t(kVisionHidden) * inter_local);
        read_bf16_slice(sf, p + ".feed_forward.w2.weight", 0, kVisionHidden, tp_rank * inter_local,
                        inter_local, hbuf.data());
        upload_bf16(blk.down_w, hbuf.size());
    }

    upload_f32(enc->pre_proj_norm_w_, read_norm_f32(sf, "pre_mm_projector_norm.weight"));
    hbuf.resize(std::size_t(kVisionHidden) * kVisionMergeDim);
    read_bf16_slice(sf, "patch_merger.merging_layer.weight", 0, kVisionHidden, 0, kVisionMergeDim,
                    hbuf.data());
    upload_bf16(enc->patch_merger_w_, hbuf.size());

    hbuf.resize(std::size_t(kVisionOutHidden) * kVisionHidden);
    read_bf16_slice(sf, "vision_language_adapter.w_in.weight", 0, kVisionOutHidden, 0,
                    kVisionHidden, hbuf.data());
    upload_bf16(enc->adapter_w_in_, hbuf.size());

    hbuf.resize(std::size_t(kVisionOutHidden) * kVisionOutHidden);
    read_bf16_slice(sf, "vision_language_adapter.w_out.weight", 0, kVisionOutHidden, 0,
                    kVisionOutHidden, hbuf.data());
    upload_bf16(enc->adapter_w_out_, hbuf.size());

    return enc;
}

void VisionEncoder::encode_image(const uint16_t* patches_bf16_host, int32_t grid_h, int32_t grid_w,
                                 __nv_bfloat16* out_dev, cudaStream_t stream,
                                 const comm::DeviceCommHandle& handle, VisionSlice slice,
                                 comm::RdmaTransport* comm) {
    const std::int32_t n         = grid_h * grid_w;
    const std::int32_t n_merged  = n / kVisionMergeUnit;
    const std::int32_t h_local   = kVisionHidden / tp_size_;
    const std::int32_t heads_loc = kVisionHeads / tp_size_;
    const std::int32_t inter_loc = kVisionInter / tp_size_;

    // Layout scratch buffer for N patches (retained across slices of the same image).
    auto layout_scratch = [&](VisBump& b, __nv_bfloat16*& patches_dev, __nv_bfloat16*& x,
                              __nv_bfloat16*& norm_buf, __nv_bfloat16*& qkv, __nv_bfloat16*& q,
                              __nv_bfloat16*& k_buf, __nv_bfloat16*& v_buf, __nv_bfloat16*& attn_o,
                              __nv_bfloat16*& proj_o, __nv_bfloat16*& ffn_gu,
                              __nv_bfloat16*& ffn_act, __nv_bfloat16*& unfold,
                              __nv_bfloat16*& merged, __nv_bfloat16*& adapt_mid) {
        patches_dev = b.alloc<__nv_bfloat16>(std::size_t(n) * kVisionPatchDim);
        x           = b.alloc<__nv_bfloat16>(std::size_t(n) * kVisionHidden);
        norm_buf    = b.alloc<__nv_bfloat16>(std::size_t(n) * kVisionHidden);
        qkv         = b.alloc<__nv_bfloat16>(std::size_t(n) * (3 * h_local));
        q           = b.alloc<__nv_bfloat16>(std::size_t(n) * h_local);
        k_buf       = b.alloc<__nv_bfloat16>(std::size_t(n) * h_local);
        v_buf       = b.alloc<__nv_bfloat16>(std::size_t(n) * h_local);
        attn_o      = b.alloc<__nv_bfloat16>(std::size_t(n) * h_local);
        proj_o      = b.alloc<__nv_bfloat16>(std::size_t(n) * kVisionHidden);
        ffn_gu      = b.alloc<__nv_bfloat16>(std::size_t(n) * (2 * inter_loc));
        ffn_act     = b.alloc<__nv_bfloat16>(std::size_t(n) * inter_loc);
        unfold      = b.alloc<__nv_bfloat16>(std::size_t(n_merged) * kVisionMergeDim);
        merged      = b.alloc<__nv_bfloat16>(std::size_t(n_merged) * kVisionHidden);
        adapt_mid   = b.alloc<__nv_bfloat16>(std::size_t(n_merged) * kVisionOutHidden);
    };

    __nv_bfloat16 *patches_dev, *x, *norm_buf, *qkv, *q, *k_buf, *v_buf, *attn_o, *proj_o, *ffn_gu,
        *ffn_act, *unfold, *merged, *adapt_mid;
    VisBump sz;
    layout_scratch(sz, patches_dev, x, norm_buf, qkv, q, k_buf, v_buf, attn_o, proj_o, ffn_gu,
                   ffn_act, unfold, merged, adapt_mid);
    const std::size_t need = align256(sz.off);
    if (scratch_buf_.bytes < need) {
        scratch_buf_ = DeviceBuffer(need);
    }
    VisBump bind{static_cast<std::uint8_t*>(scratch_buf_.p), 0};
    layout_scratch(bind, patches_dev, x, norm_buf, qkv, q, k_buf, v_buf, attn_o, proj_o, ffn_gu,
                   ffn_act, unfold, merged, adapt_mid);

    auto ar_bf16 = [&](const __nv_bfloat16* in, __nv_bfloat16* out, std::size_t elems) {
        if (handle.world_size <= 1) {
            if (in != out) {
                CUDA_CHECK(cudaMemcpyAsync(out, in, elems * 2u, cudaMemcpyDeviceToDevice, stream));
            }
            return;
        }
        // Chunk into <= 16 MiB large RDMA slots, strictly alternating 128 <-> 129!
        constexpr std::size_t kMaxChunkElems = (16u << 20) / sizeof(__nv_bfloat16);
        for (std::size_t off = 0; off < elems; off += kMaxChunkElems) {
            const std::size_t cnt = std::min(kMaxChunkElems, elems - off);
            const std::uint32_t slot = alloc_large_ar_slot(comm);
            comm::launch_tp2_allreduce_bf16(stream, handle, slot, in + off, out + off, cnt);
        }
    };

    // Slice 0: upload patches (and broadcast rank 0 -> rank 1 over RDMA) + patch_conv + ln_pre.
    if (slice.begin == 0) {
        const std::size_t p_bytes = std::size_t(n) * kVisionPatchDim * sizeof(uint16_t);
        if (handle.world_size <= 1 || handle.rank == 0) {
            CUDA_CHECK(cudaMemcpyAsync(patches_dev, patches_bf16_host, p_bytes,
                                       cudaMemcpyHostToDevice, stream));
        }
        if (handle.world_size > 1) {
            // Broadcast rank 0 patches -> rank 1 over alternating RDMA slots 128/129 in <= 16 MiB chunks.
            constexpr std::size_t kMaxB = 16u << 20;
            for (std::size_t off = 0; off < p_bytes; off += kMaxB) {
                const std::size_t cnt    = std::min(kMaxB, p_bytes - off);
                const std::uint32_t slot = alloc_large_ar_slot(comm);
                auto* dst                = reinterpret_cast<std::uint8_t*>(patches_dev) + off;
                if (handle.rank == 0) {
                    comm::launch_tp2_exchange_bytes(stream, handle, slot, dst,
                                                    handle.rx_buf(slot), cnt);
                } else {
                    comm::launch_tp2_exchange_bytes(stream, handle, slot, handle.tx_buf(slot),
                                                    dst, cnt);
                }
            }
        }
        cublas_.gemm_bf16(patches_dev, patch_conv_w_, norm_buf, n, kVisionHidden, kVisionPatchDim,
                          cublas_ws_.p, cublas_ws_.bytes, stream);
        k::pixtral_rms_norm(norm_buf, ln_pre_w_, x, n, stream);
    }

    // Run Transformer blocks covered by [slice.begin, slice.end).
    const int parts = std::max(1, slice.parts);
    for (int step = slice.begin; step < slice.end; ++step) {
        const int l    = step / parts;
        const int part = step % parts;
        const auto& blk = blocks_[static_cast<std::size_t>(l)];

        const std::int32_t q_first = (n * part) / parts;
        const std::int32_t q_end   = (n * (part + 1)) / parts;
        const std::int32_t q_rows  = q_end - q_first;

        if (part == 0) {
            k::pixtral_rms_norm(x, blk.attn_norm_w, norm_buf, n, stream);
            cublas_.gemm_bf16(norm_buf, blk.qkv_w, qkv, n, 3 * h_local, kVisionHidden,
                              cublas_ws_.p, cublas_ws_.bytes, stream);
            k::pixtral_qkv_rope_split(qkv, q, k_buf, v_buf, grid_h, grid_w, heads_loc, stream);
        }

        k::pixtral_flash_attention_bf16(q, k_buf, v_buf, attn_o, n, heads_loc, q_first, q_rows,
                                        stream);

        if (part + 1 == parts) {
            cublas_.gemm_bf16(attn_o, blk.wo_w, proj_o, n, kVisionHidden, h_local, cublas_ws_.p,
                              cublas_ws_.bytes, stream);
            ar_bf16(proj_o, proj_o, std::size_t(n) * kVisionHidden);
            k::pixtral_residual_add(x, proj_o, std::int64_t(n) * kVisionHidden, stream);

            k::pixtral_rms_norm(x, blk.ffn_norm_w, norm_buf, n, stream);
            cublas_.gemm_bf16(norm_buf, blk.gate_up_w, ffn_gu, n, 2 * inter_loc, kVisionHidden,
                              cublas_ws_.p, cublas_ws_.bytes, stream);
            k::pixtral_swiglu(ffn_gu, ffn_act, n, inter_loc, stream);
            cublas_.gemm_bf16(ffn_act, blk.down_w, proj_o, n, kVisionHidden, inter_loc,
                              cublas_ws_.p, cublas_ws_.bytes, stream);
            ar_bf16(proj_o, proj_o, std::size_t(n) * kVisionHidden);
            k::pixtral_residual_add(x, proj_o, std::int64_t(n) * kVisionHidden, stream);
        }
    }

    // Final slice: pre_mm_projector_norm -> 2x2 channel-major patch_merger -> GeLU-tanh VL adapter.
    if (slice.final()) {
        k::pixtral_rms_norm(x, pre_proj_norm_w_, norm_buf, n, stream);
        k::pixtral_patch_merge_unfold(norm_buf, unfold, grid_h, grid_w, stream);
        cublas_.gemm_bf16(unfold, patch_merger_w_, merged, n_merged, kVisionHidden, kVisionMergeDim,
                          cublas_ws_.p, cublas_ws_.bytes, stream);
        cublas_.gemm_bf16(merged, adapter_w_in_, adapt_mid, n_merged, kVisionOutHidden,
                          kVisionHidden, cublas_ws_.p, cublas_ws_.bytes, stream);
        k::pixtral_gelu_tanh(adapt_mid, std::int64_t(n_merged) * kVisionOutHidden, stream);
        cublas_.gemm_bf16(adapt_mid, adapter_w_out_, out_dev, n_merged, kVisionOutHidden,
                          kVisionOutHidden, cublas_ws_.p, cublas_ws_.bytes, stream);
    }
}

}  // namespace chonkengine::model
