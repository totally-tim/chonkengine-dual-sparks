#include "model/runtime.h"

#include "core/decode_graph.h"

#include "comm/allreduce_kernels.cuh"
#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "kernels/head/head.h"
#include "kernels/head/head_tiles.h"
#include "kernels/head/sampling_workspace.h"
#include "model/step_kernels.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace chonkengine::model {
namespace {

using namespace chonkengine::dims;
namespace k = chonkengine::kernels;

struct alignas(16) PrefillSampleDevLayout {
    k::SamplingConfig cfgs[kMaxBatchSeqs];
    uint64_t seeds[kMaxBatchSeqs];
    uint64_t counters[kMaxBatchSeqs];
    int32_t sampled[kMaxBatchSeqs];
    k::HeadTiles head_tiles;
    int32_t mask_rows[kMaxBatchSeqs];
    // Extra +1 entry/row holds packed LocalTopKStats (8 B/row) alongside kSamplerCandidateCap
    // candidates so TP=2 exchange transfers both in one RDMA op with zero OOB.
    k::LocalTopKEntry local_topk[kMaxBatchSeqs * (k::kSamplerCandidateCap + 1)];
    k::LocalTopKEntry peer_topk[kMaxBatchSeqs * (k::kSamplerCandidateCap + 1)];
};

bool prefill_needs_exact_logits(const k::SamplingConfig& cfg) noexcept {
    return cfg.needs_exact_logits(k::kSamplerCandidateCap);
}

}  // namespace

ModelRuntime::ModelRuntime(const RuntimeOptions& options, PoolSizer size_pools) : options_(options) {
    if (options_.model_dir.empty()) {
        throw std::invalid_argument("ModelRuntime: model_dir is required");
    }
    if (options_.tp_size != 1 && options_.tp_size != 2) {
        throw std::invalid_argument("ModelRuntime: tp_size must be 1 or 2");
    }
    if (options_.max_running < 1 || options_.max_running > kMaxBatchSeqs) {
        throw std::invalid_argument("ModelRuntime: max_running must be in [1, 32]");
    }
    if (options_.tp_size > 1 && options_.prefill_chunk > 0) {
        comm::check_large_slot_bytes(comm::collective_bytes(
            static_cast<std::size_t>(options_.prefill_chunk) * (dims::kHidden + dims::kExpertLatent),
            sizeof(__nv_bfloat16)));
    }

    if (graph_node_priority_enabled()) {
        int least_prio    = 0;
        int greatest_prio = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
        CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, greatest_prio));
        CUDA_CHECK(cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, least_prio));
    } else {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking));
    }

    if (options_.tp_size > 1) {
        comm::TpConfig tpc{};
        tpc.world_size  = options_.tp_size;
        tpc.rank        = options_.tp_rank;
        tpc.master_addr = options_.tp_master_addr;
        tpc.master_port = options_.tp_master_port;
        tpc.rail_a_dev  = options_.tp_rail_a;
        tpc.rail_b_dev  = options_.tp_rail_b;
        tpc.gid_index   = options_.tp_gid_index;
        comm_           = std::make_unique<comm::RdmaTransport>(tpc);
        comm_->barrier();
    }

    WeightsOptions wopt{};
    if (comm_) {
        // Complete the exchange before validating, so both ranks stop with the same message.
        WeightSwitches peer{};
        if (options_.tp_rank == 0) comm_->send_control(&wopt.switches, sizeof(peer));
        comm_->recv_control(&peer, sizeof(peer));
        if (options_.tp_rank != 0) comm_->send_control(&wopt.switches, sizeof(peer));
        if (peer != wopt.switches) {
            throw std::runtime_error("CHONKENGINE_* weight switches differ between ranks. Rank " +
                                     std::to_string(options_.tp_rank) + ": " +
                                     wopt.switches.describe() + ". Peer: " + peer.describe());
        }
    }
    spdlog::info("Weight switches: {}", wopt.switches.describe());

    config_ = ModelConfig::from_model_dir(options_.model_dir);
    SafetensorsModel sf(options_.model_dir);
    const std::filesystem::path overlay = resolve_mtp_overlay(options_.mtp_overlay);
    if (!overlay.empty()) {
        static constexpr std::array<std::string_view, 2> kMtpOverlayPrefixes{"mtp_", "eagle3_"};
        sf.apply_overlay(overlay, kMtpOverlayPrefixes);
    }

    wopt.fp8_gdp      = options_.fp8_gdp;
    wopt.fp8_lm_head  = options_.fp8_lm_head;
    wopt.dense_bf16   = options_.dense_bf16;
    wopt.load_mtp     = options_.mtp;
    wopt.mtp_overlay  = overlay;
    wopt.tp_size      = options_.tp_size;
    wopt.tp_rank      = options_.tp_rank;
    wopt.read_threads = options_.read_threads;
    weights_          = ModelWeights::load(sf, stream_, wopt);

    if (comm_) {
        struct OverlayFlags {
            std::uint64_t overlay_digest;
            std::int32_t prefill_chunk;
            std::uint8_t has_overlay;
            std::uint8_t has_eagle3;
            std::uint8_t layer_sliced_prefill;
            std::uint8_t pad;
        };
        const OverlayFlags local{
            sf.overlay_digest(),
            options_.prefill_chunk,
            sf.has_overlay() ? std::uint8_t{1} : std::uint8_t{0},
            weights_.has_eagle3_fusion() ? std::uint8_t{1} : std::uint8_t{0},
            options_.layer_sliced_prefill ? std::uint8_t{1} : std::uint8_t{0},
            0u,
        };
        OverlayFlags peer = local;
        if (options_.tp_rank == 0) comm_->send_control(&local, sizeof(local));
        comm_->recv_control(&peer, sizeof(peer));
        if (options_.tp_rank != 0) comm_->send_control(&local, sizeof(local));
        if (options_.tp_rank != 0) {
            options_.layer_sliced_prefill = (peer.layer_sliced_prefill != 0u);
        }
        if (peer.has_overlay != local.has_overlay || peer.has_eagle3 != local.has_eagle3 ||
            peer.overlay_digest != local.overlay_digest) {
            throw std::runtime_error(
                "MTP overlay / EAGLE-3 state differs between TP ranks (rank " +
                std::to_string(options_.tp_rank) + ": overlay=" +
                std::to_string(local.has_overlay) + ", eagle3=" +
                std::to_string(local.has_eagle3) + ", digest=" +
                std::to_string(local.overlay_digest) + "; peer: overlay=" +
                std::to_string(peer.has_overlay) + ", eagle3=" +
                std::to_string(peer.has_eagle3) + ", digest=" +
                std::to_string(peer.overlay_digest) +
                "); ensure both ranks load the identical --mtp-overlay file");
        }
        if (peer.prefill_chunk != local.prefill_chunk) {
            throw std::runtime_error(
                "Effective prefill chunk differs between TP ranks (rank " +
                std::to_string(options_.tp_rank) + ": " + std::to_string(local.prefill_chunk) +
                ", peer: " + std::to_string(peer.prefill_chunk) +
                "); ensure --prefill-chunk and CHONKENGINE_COLD_PREFILL_CHUNK match on both ranks");
        }
    }

    if (options_.enable_vision) {
        vision_encoder_ = VisionEncoder::try_load(sf, stream_, options_.tp_size, options_.tp_rank);
        if (vision_encoder_ && comm_) vision_encoder_->set_comm(comm_.get());
    }
    vision_embed_bufs_.resize(static_cast<std::size_t>(options_.max_running));

    WorkspaceOptions wsopt{};
    wsopt.max_tokens        = std::max<int32_t>(options_.prefill_chunk, kMaxBatchTokens);
    wsopt.logit_rows        = std::max<int32_t>(options_.logit_rows, kMaxBatchTokens);
    wsopt.max_context       = options_.max_context;
    wsopt.tp_size           = options_.tp_size;
    wsopt.max_running       = options_.max_running;
    wsopt.max_decode_tokens = kMaxBatchTokens;
    wsopt.has_eagle3_fusion = weights_.has_eagle3_fusion();
    workspace_              = std::make_unique<WorkspaceBuffer>(wsopt);

    if (options_.layer_sliced_prefill) {
        PrefillSliceOptions psopt{};
        psopt.max_tokens        = wsopt.max_tokens;
        psopt.has_eagle3_fusion = weights_.has_eagle3_fusion();
        prefill_slice_          = std::make_unique<PrefillSliceBuffer>(psopt);
    }

    cublas_ = std::make_unique<k::CublasLtContext>();

    StateOptions sopt{};
    sopt.max_context    = options_.max_context;
    sopt.kv_format      = options_.kv;
    sopt.mtp_kv_format  = config_.mtp_fp8_kv_cache ? k::DsaKvFormat::Fp8 : k::DsaKvFormat::BF16;
    sopt.has_mtp        = weights_.has_mtp();
    sopt.tp_size        = options_.tp_size;
    sopt.max_running    = options_.max_running;
    sopt.kv_pages       = options_.kv_pages;
    sopt.gdp_ckpt_slots = options_.gdp_ckpt_slots;
    if (size_pools) {
        size_pools(sopt, comm_.get());
        options_.kv_pages = sopt.kv_pages;
        options_.gdp_ckpt_slots = sopt.gdp_ckpt_slots;
    }
    state_ = std::make_unique<ModelState>(sopt);
    state_->reset(stream_);

    ForwardContext fctx{};
    fctx.weights    = &weights_;
    fctx.state      = state_.get();
    fctx.ws         = &workspace_->get();
    fctx.cublas     = cublas_.get();
    fctx.comm       = comm_.get();
    fctx.tp_size    = options_.tp_size;
    fctx.tp_rank    = options_.tp_rank;
    fctx.mxfp8_path = options_.mxfp8_path;
    fctx.aux_stream = aux_stream_;
    forward_        = std::make_unique<Forward>(fctx);

    const std::size_t stage_bytes =
        static_cast<std::size_t>(wsopt.max_tokens) * 3 * sizeof(int32_t) + 4096u;
    input_staging_[0] = std::make_unique<PinnedHostBuffer>(stage_bytes);
    input_staging_[1] = std::make_unique<PinnedHostBuffer>(stage_bytes);

    slot_last_hidden_ = DeviceBuffer(
        static_cast<std::size_t>(options_.max_running) * kHidden * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemsetAsync(slot_last_hidden_.p, 0, slot_last_hidden_.bytes, stream_));
    slot_has_last_hidden_.assign(static_cast<std::size_t>(options_.max_running), 0u);
    ckpt_has_last_hidden_.assign(static_cast<std::size_t>(std::max<int32_t>(0, state_->gdp_ckpt_slots())), 0u);
    slot_needs_mtp_cow_.assign(static_cast<std::size_t>(options_.max_running), 0u);
    slot_bt_shadow_.resize(static_cast<std::size_t>(options_.max_running));

    if (weights_.has_mtp()) {
        mtp_prev_hidden_buf_ = DeviceBuffer(
            static_cast<std::size_t>(wsopt.max_tokens) * kHidden * sizeof(__nv_bfloat16));
        mtp_pos_buf_   = DeviceBuffer(static_cast<std::size_t>(wsopt.max_tokens) * sizeof(int32_t));
        mtp_pos_stage_ = std::make_unique<PinnedHostBuffer>(
            static_cast<std::size_t>(wsopt.max_tokens) * sizeof(int32_t));
        cow_patch_stage_ = std::make_unique<PinnedHostBuffer>(
            static_cast<std::size_t>(options_.max_running) * sizeof(int32_t));
    }

    prefill_sample_dev_ = DeviceBuffer(sizeof(PrefillSampleDevLayout));
    const std::int32_t v_local = kVocab / options_.tp_size;
    prefill_mask_words_        = static_cast<std::size_t>((v_local + 31) / 32);
    const std::size_t mbytes   = kMaxBatchSeqs * prefill_mask_words_ * sizeof(uint32_t);
    prefill_mask_dev_          = DeviceBuffer(mbytes);
    prefill_mask_stage_        = std::make_unique<PinnedHostBuffer>(mbytes);

    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (comm_) comm_->barrier();

    spdlog::info("{}", summary());
}

ModelRuntime::~ModelRuntime() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (aux_stream_) cudaStreamSynchronize(aux_stream_);
    forward_.reset();
    cublas_.reset();
    prefill_slice_.reset();
    workspace_.reset();
    state_.reset();
    vision_encoder_.reset();
    if (aux_stream_) cudaStreamDestroy(aux_stream_);
    if (stream_) cudaStreamDestroy(stream_);
}

__nv_bfloat16* ModelRuntime::slot_last_hidden(int32_t active_slot) const {
    if (active_slot < 0 || active_slot >= options_.max_running) {
        throw std::out_of_range("ModelRuntime::slot_last_hidden: slot out of range");
    }
    return static_cast<__nv_bfloat16*>(slot_last_hidden_.p) +
           static_cast<std::size_t>(active_slot) * kHidden;
}

void ModelRuntime::save_checkpoint(int32_t active_slot, int32_t ckpt_slot) {
    state_->save_checkpoint(active_slot, ckpt_slot, stream_);
    if (ckpt_slot >= 0 && ckpt_slot < static_cast<int32_t>(ckpt_has_last_hidden_.size()) &&
        active_slot >= 0 && active_slot < static_cast<int32_t>(slot_has_last_hidden_.size())) {
        if (slot_has_last_hidden_[static_cast<std::size_t>(active_slot)] != 0u) {
            CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_last_hidden(ckpt_slot),
                                       slot_last_hidden(active_slot),
                                       kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                       stream_));
            ckpt_has_last_hidden_[static_cast<std::size_t>(ckpt_slot)] = 1u;
        } else {
            ckpt_has_last_hidden_[static_cast<std::size_t>(ckpt_slot)] = 0u;
        }
    }
}

int32_t ModelRuntime::reserve_mtp_bridge_pages() noexcept {
    const int32_t total = state_->kv_pages();
    if (!weights_.has_mtp() || total <= options_.max_running * 2) {
        cow_page_base_ = -1;
        return total;
    }
    cow_page_base_ = total - options_.max_running;
    return cow_page_base_;
}

void ModelRuntime::upload_block_table(int32_t active_slot, std::span<const int32_t> pages,
                                      int32_t start_logical_page) {
    if (pages.empty()) return;
    state_->upload_block_table(active_slot, pages, start_logical_page, stream_);
    if (active_slot >= 0 && active_slot < static_cast<int32_t>(slot_bt_shadow_.size()) &&
        start_logical_page >= 0) {
        auto& shadow = slot_bt_shadow_[static_cast<std::size_t>(active_slot)];
        const std::size_t end_p =
            static_cast<std::size_t>(start_logical_page) + pages.size();
        if (start_logical_page == 0) {
            shadow.assign(pages.begin(), pages.end());
        } else {
            if (shadow.size() < end_p) shadow.resize(end_p, -1);
            std::copy(pages.begin(), pages.end(),
                      shadow.begin() + static_cast<std::ptrdiff_t>(start_logical_page));
        }
    }
}

void ModelRuntime::cow_boundary_page_for_mtp(int32_t active_slot, int32_t bridge_logical_page) {
    if (cow_page_base_ < 0 || active_slot < 0 ||
        active_slot >= static_cast<int32_t>(slot_needs_mtp_cow_.size())) {
        return;
    }
    if (slot_needs_mtp_cow_[static_cast<std::size_t>(active_slot)] == 0u) return;
    slot_needs_mtp_cow_[static_cast<std::size_t>(active_slot)] = 0u;

    auto& shadow = slot_bt_shadow_[static_cast<std::size_t>(active_slot)];
    if (bridge_logical_page < 0 ||
        static_cast<std::size_t>(bridge_logical_page) >= shadow.size()) {
        return;
    }
    const int32_t src_phys = shadow[static_cast<std::size_t>(bridge_logical_page)];
    const int32_t dst_phys = cow_page_base_ + active_slot;
    if (src_phys < 0 || src_phys == dst_phys) return;

    // Copy the single shared boundary page into this slot's private CoW page across all DSA
    // caches (trunk 0..7 + MTP layer 8, honoring both FP8 and BF16 KV layouts) so writing
    // MTP position `start_pos - 1` never mutates a shared RadixTree page.
    for (int32_t c = 0; c < state_->num_dsa_caches(); ++c) {
        const auto& dsa = state_->dsa(c);
        const std::size_t elem_bytes =
            (dsa.kv.format == k::DsaKvFormat::BF16) ? sizeof(__nv_bfloat16) : sizeof(std::uint8_t);
        const std::size_t kv_page_bytes =
            static_cast<std::size_t>(k::kDsaPageTokens) * kDsaHeadDim * elem_bytes;
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::uint8_t*>(dsa.kv.k) +
                static_cast<std::size_t>(dst_phys) * kv_page_bytes,
            static_cast<const std::uint8_t*>(dsa.kv.k) +
                static_cast<std::size_t>(src_phys) * kv_page_bytes,
            kv_page_bytes, cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::uint8_t*>(dsa.kv.v) +
                static_cast<std::size_t>(dst_phys) * kv_page_bytes,
            static_cast<const std::uint8_t*>(dsa.kv.v) +
                static_cast<std::size_t>(src_phys) * kv_page_bytes,
            kv_page_bytes, cudaMemcpyDeviceToDevice, stream_));
        if (dsa.kv.format == k::DsaKvFormat::Fp8 && dsa.kv.k_scale && dsa.kv.v_scale) {
            const std::size_t sc_page_bytes =
                static_cast<std::size_t>(k::kDsaPageTokens) * 2u * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(
                reinterpret_cast<std::uint8_t*>(dsa.kv.k_scale) +
                    static_cast<std::size_t>(dst_phys) * sc_page_bytes,
                reinterpret_cast<const std::uint8_t*>(dsa.kv.k_scale) +
                    static_cast<std::size_t>(src_phys) * sc_page_bytes,
                sc_page_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(
                reinterpret_cast<std::uint8_t*>(dsa.kv.v_scale) +
                    static_cast<std::size_t>(dst_phys) * sc_page_bytes,
                reinterpret_cast<const std::uint8_t*>(dsa.kv.v_scale) +
                    static_cast<std::size_t>(src_phys) * sc_page_bytes,
                sc_page_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
        const std::size_t idx_k_bytes =
            static_cast<std::size_t>(k::kDsaPageTokens) * kIndexerHeadDim * sizeof(std::uint8_t);
        const std::size_t idx_s_bytes =
            static_cast<std::size_t>(k::kDsaPageTokens) * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(
            dsa.indexer.k_fp8 + static_cast<std::size_t>(dst_phys) * idx_k_bytes,
            dsa.indexer.k_fp8 + static_cast<std::size_t>(src_phys) * idx_k_bytes,
            idx_k_bytes, cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(
            dsa.indexer.k_scale + static_cast<std::size_t>(dst_phys) * k::kDsaPageTokens,
            dsa.indexer.k_scale + static_cast<std::size_t>(src_phys) * k::kDsaPageTokens,
            idx_s_bytes, cudaMemcpyDeviceToDevice, stream_));
    }

    shadow[static_cast<std::size_t>(bridge_logical_page)] = dst_phys;
    // Patch the single device block-table entry directly from pinned memory (never calling
    // state_->upload_block_table at logical page 0, which would shrink slot_valid_pages_ to 1!).
    auto* staged = static_cast<int32_t*>(cow_patch_stage_->data()) + active_slot;
    *staged      = dst_phys;
    CUDA_CHECK(cudaMemcpyAsync(state_->block_table_slot(active_slot) + bridge_logical_page, staged,
                               sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
}

void ModelRuntime::restore_checkpoint(int32_t ckpt_slot, int32_t active_slot) {
    state_->restore_checkpoint(ckpt_slot, active_slot, stream_);
    if (active_slot >= 0 && active_slot < static_cast<int32_t>(slot_has_last_hidden_.size())) {
        if (ckpt_slot >= 0 && ckpt_slot < static_cast<int32_t>(ckpt_has_last_hidden_.size()) &&
            ckpt_has_last_hidden_[static_cast<std::size_t>(ckpt_slot)] != 0u) {
            CUDA_CHECK(cudaMemcpyAsync(slot_last_hidden(active_slot),
                                       state_->ckpt_last_hidden(ckpt_slot),
                                       kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                       stream_));
            slot_has_last_hidden_[static_cast<std::size_t>(active_slot)] = 1u;
        } else {
            slot_has_last_hidden_[static_cast<std::size_t>(active_slot)] = 0u;
        }
        slot_needs_mtp_cow_[static_cast<std::size_t>(active_slot)] = 1u;
    }
}

void ModelRuntime::clear_active_slot(int32_t active_slot) {
    state_->clear_active_slot(active_slot, stream_);
    if (active_slice_.valid && active_slice_.active_slot == active_slot) {
        active_slice_ = {};
    }
    if (active_slot >= 0 && active_slot < static_cast<int32_t>(slot_has_last_hidden_.size())) {
        slot_has_last_hidden_[static_cast<std::size_t>(active_slot)] = 0u;
        slot_needs_mtp_cow_[static_cast<std::size_t>(active_slot)]   = 0u;
        slot_bt_shadow_[static_cast<std::size_t>(active_slot)].clear();
    }
}

uint32_t ModelRuntime::next_seq() {
    ++seq_;
    if (seq_ == 0u) seq_ = 1u;
    return seq_;
}

void ModelRuntime::discard_vision(int32_t active_slot) {
    if (vision_encoder_) vision_encoder_->discard_image();
    if (active_slot >= 0 && active_slot < static_cast<int32_t>(vision_embed_bufs_.size())) {
        vision_embed_bufs_[static_cast<std::size_t>(active_slot)] = DeviceBuffer{};
    } else {
        for (auto& buf : vision_embed_bufs_) buf = DeviceBuffer{};
    }
}

void ModelRuntime::encode_vision_slice(const VisionImageInput& image, VisionSlice slice,
                                       int32_t active_slot) {
    if (!vision_encoder_) {
        throw std::runtime_error("ModelRuntime::encode_vision_slice: vision encoder not loaded");
    }
    const std::size_t slot  = static_cast<std::size_t>(std::clamp(active_slot, 0, options_.max_running - 1));
    auto& buf               = vision_embed_bufs_[slot];
    const std::size_t bytes =
        static_cast<std::size_t>(image.token_count) * kHidden * sizeof(__nv_bfloat16);
    if (buf.bytes < bytes) buf = DeviceBuffer(bytes);
    const comm::DeviceCommHandle h = comm_ ? comm_->device_handle() : comm::DeviceCommHandle{};
    vision_encoder_->encode_image(image.patches, image.grid_h, image.grid_w,
                                  static_cast<__nv_bfloat16*>(buf.p), stream_, h, slice);
}

void ModelRuntime::encode_vision(std::span<const VisionImageInput> images, int32_t min_token_pos,
                                 EncodedVisionBatch& batch, VisionSlice slice,
                                 int32_t active_slot) {
    if (!vision_encoder_) {
        throw std::runtime_error("ModelRuntime::encode_vision: vision encoder not loaded");
    }
    std::size_t total_toks = 0;
    for (const auto& img : images) {
        const int32_t h_tok = img.grid_h / vision_dims::kVisionSpatialMerge;
        const int32_t w_tok = img.grid_w / vision_dims::kVisionSpatialMerge;
        const int32_t span  = (w_tok + 1) * h_tok;
        if (img.token_offset + span > min_token_pos) {
            total_toks += static_cast<std::size_t>(img.token_count);
        }
    }
    if (total_toks == 0) {
        batch.embeds = nullptr;
        batch.token_positions.clear();
        return;
    }

    const std::size_t slot   = static_cast<std::size_t>(std::clamp(active_slot, 0, options_.max_running - 1));
    auto& buf                = vision_embed_bufs_[slot];
    const std::size_t needed = total_toks * kHidden * sizeof(__nv_bfloat16);
    if (buf.bytes < needed) buf = DeviceBuffer(needed);

    const comm::DeviceCommHandle h = comm_ ? comm_->device_handle() : comm::DeviceCommHandle{};
    std::size_t offset_tok         = 0;
    batch.token_positions.clear();
    batch.token_positions.reserve(total_toks);

    for (const auto& img : images) {
        const int32_t h_tok = img.grid_h / vision_dims::kVisionSpatialMerge;
        const int32_t w_tok = img.grid_w / vision_dims::kVisionSpatialMerge;
        const int32_t span  = (w_tok + 1) * h_tok;
        if (img.token_offset + span <= min_token_pos) continue;
        __nv_bfloat16* dst =
            static_cast<__nv_bfloat16*>(buf.p) + offset_tok * kHidden;
        vision_encoder_->encode_image(img.patches, img.grid_h, img.grid_w, dst, stream_, h, slice);
        // Pixtral layout: each row has w_tok [IMG] tokens followed by [IMG_BREAK] / [IMG_END].
        for (int32_t r = 0; r < h_tok; ++r) {
            for (int32_t c = 0; c < w_tok; ++c) {
                batch.token_positions.push_back(img.token_offset + r * (w_tok + 1) + c);
            }
        }
        offset_tok += static_cast<std::size_t>(img.token_count);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    batch.embeds = static_cast<const __nv_bfloat16*>(buf.p);
}

void ModelRuntime::warmup_mtp_for_chunk(int32_t active_slot, const int32_t* d_tokens,
                                        const int32_t* d_positions, const __nv_bfloat16* d_hidden,
                                        int32_t start_pos, int32_t T, const int32_t* d_block_table,
                                        bool had_prev_hidden, int32_t pos_stage_off) {
    if (!weights_.has_mtp() || T <= 0) return;

    if (start_pos == 0 || !had_prev_hidden) {
        // Warm up T-1 positions [start_pos .. start_pos + T - 2] using (tok[1..T-1], hidden[0..T-2]).
        // cache_only=true skips attention, wo, and ShortcutMoE (only 1 MTP layer -> ~80% faster!).
        if (T > 1) {
            forward_->run_mtp_step(d_tokens + 1, d_hidden, d_positions, T - 1, d_block_table,
                                   start_pos + T - 1, /*batched=*/false, 1, T - 1, nullptr, 0,
                                   stream_, /*cache_only=*/true);
        }
    } else {
        // Bridge previous chunk's last hidden state with tokens[0] at position start_pos - 1,
        // plus tokens[1..T-1] with d_hidden[0..T-2] at [start_pos .. start_pos + T - 2].
        // Copy-on-write the shared boundary page on post-restore chunks so concurrent branches
        // never race on shared RadixTree MTP KV slot 63.
        if (start_pos >= k::kDsaPageTokens && (start_pos % k::kDsaPageTokens) == 0) {
            cow_boundary_page_for_mtp(active_slot, (start_pos / k::kDsaPageTokens) - 1);
        }
        auto* prev_h = static_cast<__nv_bfloat16*>(mtp_prev_hidden_buf_.p);
        CUDA_CHECK(cudaMemcpyAsync(prev_h, slot_last_hidden(active_slot),
                                   kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                   stream_));
        if (T > 1) {
            CUDA_CHECK(cudaMemcpyAsync(prev_h + kHidden, d_hidden,
                                       static_cast<std::size_t>(T - 1) * kHidden *
                                           sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream_));
        }
        auto* pos_stage = static_cast<int32_t*>(mtp_pos_stage_->data()) + pos_stage_off;
        for (int32_t i = 0; i < T; ++i) pos_stage[i] = start_pos - 1 + i;
        CUDA_CHECK(cudaMemcpyAsync(mtp_pos_buf_.p, pos_stage,
                                   static_cast<std::size_t>(T) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));
        forward_->run_mtp_step(d_tokens, prev_h, static_cast<const int32_t*>(mtp_pos_buf_.p), T,
                               d_block_table, start_pos + T - 1, /*batched=*/false, 1, T, nullptr,
                               0, stream_, /*cache_only=*/true);
    }

    // Save last trunk hidden row for next chunk or initial MTP draft.
    CUDA_CHECK(cudaMemcpyAsync(slot_last_hidden(active_slot),
                               d_hidden + static_cast<std::size_t>(T - 1) * kHidden,
                               kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
    slot_has_last_hidden_[static_cast<std::size_t>(active_slot)] = 1u;
}

void ModelRuntime::prefill_paged_chunk(
    int32_t active_slot, std::span<const int32_t> tokens, int32_t start_pos,
    std::span<const int32_t> block_table, bool compute_last_logits,
    const k::SamplingConfig* sample_cfg, uint64_t seed, int32_t* first_token_out,
    const VisionChunkInput* vision, bool cold_start,
    const std::function<void(int32_t)>& on_first_token, int32_t block_table_offset,
    const uint32_t* local_logit_mask, int32_t known_token, int32_t in_pass_ckpt_offset,
    int32_t in_pass_ckpt_slot, int32_t block_begin, int32_t block_end) {
    if (block_begin < 0 || block_begin >= block_end || block_end > kLayers) {
        throw std::invalid_argument("ModelRuntime::prefill_paged_chunk: invalid block slice [" +
                                    std::to_string(block_begin) + ", " +
                                    std::to_string(block_end) + ")");
    }
    const bool is_first  = (block_begin == 0);
    const bool is_last   = (block_end == kLayers);
    const bool is_sliced = !is_first || !is_last;

    int32_t T = static_cast<int32_t>(tokens.size());
    if (!is_first) {
        if (!active_slice_.valid || active_slice_.active_slot != active_slot ||
            active_slice_.start_pos != start_pos || active_slice_.next_block != block_begin ||
            (T > 0 && T != active_slice_.chunk_len)) {
            throw std::logic_error(
                "ModelRuntime::prefill_paged_chunk: slice cursor mismatch on resume");
        }
        T = active_slice_.chunk_len;
    }
    if (T <= 0) return;

    auto& ws = workspace_->get();
    if (is_sliced && !prefill_slice_) {
        PrefillSliceOptions psopt{};
        psopt.max_tokens        = ws.options.max_tokens;
        psopt.has_eagle3_fusion = weights_.has_eagle3_fusion();
        prefill_slice_          = std::make_unique<PrefillSliceBuffer>(psopt);
    }

    int32_t* tok_dev             = is_sliced ? prefill_slice_->get().tokens : ws.tokens;
    int32_t* pos_dev             = is_sliced ? prefill_slice_->get().positions : ws.positions;
    __nv_bfloat16* slice_X_ptr   = is_sliced ? prefill_slice_->get().X : nullptr;
    __nv_bfloat16* const* slice_taps_ptr =
        (is_sliced && weights_.has_eagle3_fusion()) ? prefill_slice_->get().eagle_taps.data()
                                                    : nullptr;

    int32_t vis_count = 0;
    if (is_first) {
        if (!block_table.empty()) {
            upload_block_table(active_slot, block_table, block_table_offset);
        }
        if (cold_start) {
            slot_has_last_hidden_[static_cast<std::size_t>(active_slot)] = 0u;
            slot_needs_mtp_cow_[static_cast<std::size_t>(active_slot)]   = 0u;
        }
        stage_slot_ ^= 1;
        auto* stage = static_cast<int32_t*>(input_staging_[stage_slot_]->data());
        std::memcpy(stage, tokens.data(), static_cast<std::size_t>(T) * sizeof(int32_t));
        int32_t* pos_stage = stage + T;
        for (int32_t i = 0; i < T; ++i) pos_stage[i] = start_pos + i;

        CUDA_CHECK(cudaMemcpyAsync(tok_dev, stage, static_cast<std::size_t>(T) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(pos_dev, pos_stage,
                                   static_cast<std::size_t>(T) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));

        if (vision && vision->vision_count > 0 && vision->vision_embeds &&
            vision->vision_chunk_pos) {
            vis_count           = vision->vision_count;
            int32_t* vpos_stage = pos_stage + T;
            std::memcpy(vpos_stage, vision->vision_chunk_pos,
                        static_cast<std::size_t>(vis_count) * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(ws.vision_chunk_pos, vpos_stage,
                                       static_cast<std::size_t>(vis_count) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_));
        }

        if (is_sliced) {
            active_slice_ = ActiveSliceCursor{
                .valid       = !is_last,
                .active_slot = active_slot,
                .start_pos   = start_pos,
                .chunk_len   = T,
                .next_block  = block_end,
            };
        } else {
            active_slice_ = {};
        }
    } else {
        active_slice_.next_block = block_end;
        if (is_last) {
            active_slice_.valid = false;
        }
    }

    const bool need_logits =
        is_last && compute_last_logits && (known_token < 0) && (first_token_out != nullptr);
    auto* sdev = static_cast<PrefillSampleDevLayout*>(prefill_sample_dev_.p);
    const k::HeadTiles* tiles_ptr = nullptr;
    const uint32_t* mask_dev_ptr  = nullptr;

    if (need_logits && local_logit_mask != nullptr) {
        std::memcpy(prefill_mask_stage_->data(), local_logit_mask,
                    prefill_mask_words_ * sizeof(uint32_t));
        CUDA_CHECK(cudaMemcpyAsync(prefill_mask_dev_.p, prefill_mask_stage_->data(),
                                   prefill_mask_words_ * sizeof(uint32_t), cudaMemcpyHostToDevice,
                                   stream_));
        mask_dev_ptr = static_cast<const uint32_t*>(prefill_mask_dev_.p);
        if (options_.tp_size == 2) {
            k::HeadTiles ht{};
            ht.select(local_logit_mask, 1);
            CUDA_CHECK(cudaMemcpyAsync(&sdev->head_tiles, &ht, sizeof(ht), cudaMemcpyHostToDevice,
                                       stream_));
            tiles_ptr = &sdev->head_tiles;
        }
    }

    StepIo io{};
    io.pass                = Pass::Prefill;
    io.T                   = T;
    io.tokens              = tok_dev;
    io.positions           = pos_dev;
    io.active_slot         = active_slot;
    io.cold_start          = cold_start;
    io.block_table         = state_->block_table_slot(active_slot);
    io.last_position       = start_pos + T - 1;
    io.compute_logits      = need_logits;
    io.last_row_only       = true;
    io.allow_screened_head =
        (local_logit_mask == nullptr) && (!sample_cfg || !prefill_needs_exact_logits(*sample_cfg));
    io.vision_embeds        = (is_first && vis_count > 0) ? vision->vision_embeds : nullptr;
    io.vision_chunk_pos     = (is_first && vis_count > 0) ? ws.vision_chunk_pos : nullptr;
    io.vision_count         = is_first ? vis_count : 0;
    io.gdp_ckpt_save_offset = in_pass_ckpt_offset;
    io.gdp_ckpt_save_slot   = in_pass_ckpt_slot;
    io.block_begin          = block_begin;
    io.block_end            = block_end;
    io.slice_X              = slice_X_ptr;
    io.slice_eagle_taps     = slice_taps_ptr;

    forward_->run_trunk(io, stream_, is_last ? tiles_ptr : nullptr);

    if (!is_last) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return;
    }

    if (in_pass_ckpt_offset > 0 && in_pass_ckpt_offset <= T && in_pass_ckpt_slot >= 0 &&
        in_pass_ckpt_slot < static_cast<int32_t>(ckpt_has_last_hidden_.size())) {
        CUDA_CHECK(cudaMemcpyAsync(
            state_->ckpt_last_hidden(in_pass_ckpt_slot),
            ws.mtp_trunk_hidden() + static_cast<std::size_t>(in_pass_ckpt_offset - 1) * kHidden,
            kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        ckpt_has_last_hidden_[static_cast<std::size_t>(in_pass_ckpt_slot)] = 1u;
    }

    int32_t sampled_tok = known_token;
    if (need_logits) {
        const int32_t v_local    = kVocab / options_.tp_size;
        const int32_t v_off      = options_.tp_rank * v_local;
        const k::SamplingConfig cfg = sample_cfg ? *sample_cfg : k::SamplingConfig{};
        const uint64_t step_ctr  = static_cast<uint64_t>(start_pos + T - 1);
        const int32_t mask_row0  = (mask_dev_ptr != nullptr) ? 0 : -1;

        CUDA_CHECK(cudaMemcpyAsync(&sdev->cfgs[0], &cfg, sizeof(cfg), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(&sdev->counters[0], &step_ctr, sizeof(step_ctr),
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(&sdev->mask_rows[0], &mask_row0, sizeof(mask_row0),
                                   cudaMemcpyHostToDevice, stream_));

        constexpr int32_t kTargetTopK = k::kSamplerCandidateCap;
        auto* local_stats             = k::topk_packed_stats(sdev->local_topk, 1, kTargetTopK);
        k::head_local_topk(ws.logits, 1, v_local, v_off, kTargetTopK, &sdev->cfgs[0], nullptr,
                           sdev->local_topk, stream_, nullptr,
                           static_cast<unsigned long long*>(ws.sample_ws), mask_dev_ptr,
                           mask_dev_ptr ? &sdev->mask_rows[0] : nullptr,
                           static_cast<int32_t>(prefill_mask_words_), nullptr, local_stats);

        const k::LocalTopKEntry* peer       = nullptr;
        const k::LocalTopKStats* peer_stats = nullptr;
        if (options_.tp_size == 2) {
            comm::launch_tp2_exchange_topk_with_stats(stream_, comm_->device_handle(), /*slot=*/126u,
                                                      sdev->local_topk, sdev->peer_topk, 1,
                                                      kTargetTopK);
            peer       = sdev->peer_topk;
            peer_stats = k::topk_packed_stats(sdev->peer_topk, 1, kTargetTopK);
        }
        k::head_sample_from_merged_topk(sdev->local_topk, peer, 1, kTargetTopK, &sdev->cfgs[0],
                                        seed, &sdev->counters[0], &sdev->sampled[0], nullptr,
                                        stream_, local_stats, peer_stats);
        CUDA_CHECK(cudaMemcpyAsync(&sampled_tok, &sdev->sampled[0], sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_));
    }

    // Warm up MTP KV cache for this prompt chunk (and save last trunk hidden state).
    const bool had_prev = (slot_has_last_hidden_[static_cast<std::size_t>(active_slot)] != 0u);
    warmup_mtp_for_chunk(active_slot, tok_dev, pos_dev, ws.mtp_trunk_hidden(), start_pos, T,
                         state_->block_table_slot(active_slot), had_prev);

    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (first_token_out && (need_logits || known_token >= 0)) {
        *first_token_out = sampled_tok;
        if (on_first_token) on_first_token(sampled_tok);
    }
}

void ModelRuntime::prefill_packed_batch(
    std::span<const PackedPrefillRequest> reqs, std::span<int32_t> first_tokens_out,
    const std::function<void(std::span<const int32_t>)>& on_first_tokens) {
    const int32_t K = static_cast<int32_t>(reqs.size());
    if (K <= 0) return;
    if (K > kMaxBatchSeqs) {
        throw std::invalid_argument("ModelRuntime::prefill_packed_batch: K > 32");
    }

    int32_t total_T = 0;
    for (const auto& r : reqs) total_T += static_cast<int32_t>(r.tokens.size());
    if (total_T <= 0) return;

    auto& ws = workspace_->get();
    stage_slot_ ^= 1;
    auto* tok_stage = static_cast<int32_t*>(input_staging_[stage_slot_]->data());
    auto* pos_stage = tok_stage + total_T;

    k::GdpPackedSeqTable gdp_tbl{};
    k::DsaPackedSeqTable dsa_tbl{};
    gdp_tbl.num_seqs = K;
    dsa_tbl.num_seqs = K;

    std::vector<int32_t> final_req_indices;
    PackedRowGatherTable gather_tbl{};
    int32_t max_last_pos = 0;

    int32_t off = 0;
    for (int32_t i = 0; i < K; ++i) {
        const auto& r    = reqs[static_cast<std::size_t>(i)];
        const int32_t len = static_cast<int32_t>(r.tokens.size());
        std::memcpy(tok_stage + off, r.tokens.data(), static_cast<std::size_t>(len) * sizeof(int32_t));
        for (int32_t j = 0; j < len; ++j) pos_stage[off + j] = r.start_pos + j;

        gdp_tbl.seqs[i] = k::GdpPackedSeqDesc{
            .offset           = off,
            .length           = len,
            .active_slot      = r.active_slot,
            .cold_start       = r.cold_start ? 1 : 0,
            .ckpt_save_offset = r.in_pass_ckpt_offset,
            .ckpt_save_slot   = r.in_pass_ckpt_slot,
        };
        dsa_tbl.seqs[i] = k::DsaPackedSeqDesc{
            .offset      = off,
            .length      = len,
            .start_pos   = r.start_pos,
            .block_table = state_->block_table_slot(r.active_slot),
        };
        max_last_pos    = std::max(max_last_pos, r.start_pos + len - 1);

        if (r.cold_start) {
            slot_has_last_hidden_[static_cast<std::size_t>(r.active_slot)] = 0u;
            slot_needs_mtp_cow_[static_cast<std::size_t>(r.active_slot)]   = 0u;
        }
        if (r.is_final_chunk && r.known_token < 0) {
            gather_tbl.row_indices[gather_tbl.num_rows++] = off + len - 1;
            final_req_indices.push_back(i);
        } else if (r.is_final_chunk && r.known_token >= 0 &&
                   static_cast<std::size_t>(i) < first_tokens_out.size()) {
            first_tokens_out[static_cast<std::size_t>(i)] = r.known_token;
        }
        off += len;
    }

    CUDA_CHECK(cudaMemcpyAsync(ws.tokens, tok_stage,
                               static_cast<std::size_t>(total_T) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(ws.positions, pos_stage,
                               static_cast<std::size_t>(total_T) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));

    StepIo io{};
    io.pass           = Pass::Prefill;
    io.T              = total_T;
    io.tokens         = ws.tokens;
    io.positions      = ws.positions;
    io.packed         = true;
    io.gdp_packed     = gdp_tbl;
    io.dsa_packed     = dsa_tbl;
    io.last_position  = max_last_pos;
    io.compute_logits = false;
    forward_->run_trunk(io, stream_);

    off = 0;
    for (int32_t i = 0; i < K; ++i) {
        const auto& r     = reqs[static_cast<std::size_t>(i)];
        const int32_t len = static_cast<int32_t>(r.tokens.size());
        if (r.in_pass_ckpt_offset > 0 && r.in_pass_ckpt_offset <= len &&
            r.in_pass_ckpt_slot >= 0 &&
            r.in_pass_ckpt_slot < static_cast<int32_t>(ckpt_has_last_hidden_.size())) {
            CUDA_CHECK(cudaMemcpyAsync(
                state_->ckpt_last_hidden(r.in_pass_ckpt_slot),
                ws.mtp_trunk_hidden() +
                    static_cast<std::size_t>(off + r.in_pass_ckpt_offset - 1) * kHidden,
                kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            ckpt_has_last_hidden_[static_cast<std::size_t>(r.in_pass_ckpt_slot)] = 1u;
        }
        off += len;
    }

    // Sample all final-chunk requests in ONE batched lm_head + Top-K exchange!
    const int32_t n_final = gather_tbl.num_rows;
    std::vector<int32_t> h_sampled(static_cast<std::size_t>(n_final), -1);
    if (n_final > 0) {
        // Reuse ws.out_a (capacity max_tokens x 3072) to gather the n_final hidden rows.
        step_gather_rows_bf16(ws.hidden, gather_tbl, kHidden, ws.out_a, stream_);

        auto* sdev = static_cast<PrefillSampleDevLayout*>(prefill_sample_dev_.p);
        std::vector<k::SamplingConfig> h_cfgs(static_cast<std::size_t>(n_final));
        std::vector<uint64_t> h_seeds(static_cast<std::size_t>(n_final));
        std::vector<uint64_t> h_ctrs(static_cast<std::size_t>(n_final));
        std::vector<int32_t> h_mrows(static_cast<std::size_t>(n_final), -1);
        int32_t mask_count = 0;

        for (int32_t f = 0; f < n_final; ++f) {
            const auto& r = reqs[static_cast<std::size_t>(final_req_indices[static_cast<std::size_t>(f)])];
            h_cfgs[static_cast<std::size_t>(f)]  = r.sampling;
            h_seeds[static_cast<std::size_t>(f)] = r.seed;
            h_ctrs[static_cast<std::size_t>(f)]  =
                static_cast<uint64_t>(r.start_pos + static_cast<int32_t>(r.tokens.size()) - 1);
            if (r.local_logit_mask != nullptr) {
                std::memcpy(static_cast<uint32_t*>(prefill_mask_stage_->data()) +
                                static_cast<std::size_t>(mask_count) * prefill_mask_words_,
                            r.local_logit_mask, prefill_mask_words_ * sizeof(uint32_t));
                h_mrows[static_cast<std::size_t>(f)] = mask_count++;
            }
        }

        const uint32_t* mask_dev_ptr = nullptr;
        if (mask_count > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                prefill_mask_dev_.p, prefill_mask_stage_->data(),
                static_cast<std::size_t>(mask_count) * prefill_mask_words_ * sizeof(uint32_t),
                cudaMemcpyHostToDevice, stream_));
            mask_dev_ptr = static_cast<const uint32_t*>(prefill_mask_dev_.p);
        }

        CUDA_CHECK(cudaMemcpyAsync(sdev->cfgs, h_cfgs.data(),
                                   static_cast<std::size_t>(n_final) * sizeof(k::SamplingConfig),
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(sdev->seeds, h_seeds.data(),
                                   static_cast<std::size_t>(n_final) * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(sdev->counters, h_ctrs.data(),
                                   static_cast<std::size_t>(n_final) * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(sdev->mask_rows, h_mrows.data(),
                                   static_cast<std::size_t>(n_final) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));

        bool any_exact_row = false;
        for (int32_t f = 0; f < n_final; ++f) {
            if (prefill_needs_exact_logits(h_cfgs[static_cast<std::size_t>(f)])) {
                any_exact_row = true;
                break;
            }
        }
        forward_->lm_head(ws.out_a, n_final, ws.logits, stream_, nullptr,
                          /*allow_screened=*/(mask_dev_ptr == nullptr) && !any_exact_row);
        const int32_t v_local         = kVocab / options_.tp_size;
        const int32_t v_off           = options_.tp_rank * v_local;
        constexpr int32_t kTargetTopK = k::kSamplerCandidateCap;
        auto* local_stats             = k::topk_packed_stats(sdev->local_topk, n_final, kTargetTopK);
        k::head_local_topk_batched(ws.logits, n_final, v_local, v_off, kTargetTopK, sdev->cfgs,
                                   nullptr, sdev->local_topk, stream_, nullptr, 1,
                                   static_cast<unsigned long long*>(ws.sample_ws), mask_dev_ptr,
                                   mask_dev_ptr ? sdev->mask_rows : nullptr,
                                   static_cast<int32_t>(prefill_mask_words_), nullptr, local_stats);
        const k::LocalTopKEntry* peer       = nullptr;
        const k::LocalTopKStats* peer_stats = nullptr;
        if (options_.tp_size == 2) {
            comm::launch_tp2_exchange_topk_with_stats(stream_, comm_->device_handle(), /*slot=*/126u,
                                                      sdev->local_topk, sdev->peer_topk, n_final,
                                                      kTargetTopK);
            peer       = sdev->peer_topk;
            peer_stats = k::topk_packed_stats(sdev->peer_topk, n_final, kTargetTopK);
        }
        k::head_sample_from_merged_topk_batched(sdev->local_topk, peer, n_final, kTargetTopK,
                                                sdev->cfgs, sdev->seeds, sdev->counters,
                                                sdev->sampled, nullptr, stream_, local_stats,
                                                peer_stats);
        CUDA_CHECK(cudaMemcpyAsync(h_sampled.data(), sdev->sampled,
                                   static_cast<std::size_t>(n_final) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_));
    }

    // Warm up MTP KV cache for each request in the packed batch.
    if (weights_.has_mtp()) {
        off = 0;
        for (int32_t i = 0; i < K; ++i) {
            const auto& r     = reqs[static_cast<std::size_t>(i)];
            const int32_t len = static_cast<int32_t>(r.tokens.size());
            const bool had_prev = (slot_has_last_hidden_[static_cast<std::size_t>(r.active_slot)] != 0u);
            warmup_mtp_for_chunk(r.active_slot, ws.tokens + off, ws.positions + off,
                                 ws.mtp_trunk_hidden() + static_cast<std::size_t>(off) * kHidden,
                                 r.start_pos, len, state_->block_table_slot(r.active_slot),
                                 had_prev, /*pos_stage_off=*/off);
            off += len;
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (int32_t f = 0; f < n_final; ++f) {
        const int32_t idx = final_req_indices[static_cast<std::size_t>(f)];
        if (static_cast<std::size_t>(idx) < first_tokens_out.size()) {
            first_tokens_out[static_cast<std::size_t>(idx)] = h_sampled[static_cast<std::size_t>(f)];
        }
    }
    if (on_first_tokens) on_first_tokens(first_tokens_out);
}

std::string ModelRuntime::summary() const {
    std::ostringstream oss;
    oss << "Mistral 5 Nano runtime ready: tp=" << options_.tp_size << " rank=" << options_.tp_rank
        << " ctx=" << state_->capacity()
        << " kv=" << (options_.kv == k::DsaKvFormat::Fp8 ? "fp8_ds_mla" : "bf16")
        << " kv_pages=" << state_->kv_pages()
        << " gdp_ckpts=" << state_->gdp_ckpt_slots()
        << " mtp=" << (weights_.has_eagle3_fusion() ? "on(3,eagle3)"
                                                    : (weights_.has_mtp() ? "on(3)" : "off"))
        << " vision=" << (vision_encoder_ ? "pixtral-30L" : "off")
        << " fp8_gdp=" << (options_.fp8_gdp ? "on" : "off")
        << " fp8_head=" << (options_.fp8_lm_head ? "on" : "off")
        << " dense=" << (weights_.dense_vram_bytes() / 1e9) << "GB"
        << " experts=" << (weights_.experts_vram_bytes() / 1e9) << "GB"
        << " state=" << (state_->bytes() / 1e9) << "GB"
        << " load=" << weights_.stats().load_seconds << "s";
    return oss.str();
}

}  // namespace chonkengine::model
