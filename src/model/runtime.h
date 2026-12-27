#pragma once

// ModelRuntime owns everything one loaded Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) model
// needs: GPU-resident weights (MXFP4 routed experts, OCP MXFP8 scaled dense, BF16 or opt-in MXFP8
// GDP/lm_head, optional built-in 3-token MTP, optional 30-layer Pixtral ViT vision encoder),
// optional TP=2 dual-rail RoCEv2 RDMA transport, multi-slot paged DSA+GDP state + BF16 GDP
// checkpoint pool, workspace, and the Forward composer.
#include "comm/rdma_transport.h"
#include "core/arena.h"
#include "core/host_memory.h"
#include "kernels/dsa/dsa.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "model/config.h"
#include "model/forward.h"
#include "model/state.h"
#include "model/vision_encoder.h"
#include "model/vision_input.h"
#include "model/weights.h"
#include "model/workspace.h"
#include "chonkengine/types.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace chonkengine::model {

struct RuntimeOptions {
    std::filesystem::path model_dir;
    int32_t max_context              = 1048576;
    int32_t prefill_chunk            = 2048;
    kernels::DsaKvFormat kv          = kernels::DsaKvFormat::Fp8;
    bool fp8_gdp                     = false;
    bool fp8_lm_head                 = false;
    bool dense_bf16                  = false;
    kernels::Mxfp8LinearPath mxfp8_path = kernels::Mxfp8LinearPath::Auto;
    bool mtp                         = true;
    std::filesystem::path mtp_overlay;
    int32_t logit_rows               = 32;
    int read_threads                 = 8;

    // TP=2 dual-rail RoCEv2 RDMA transport options (tp_size == 1 runs standalone solo).
    int tp_size                      = 1;
    int tp_rank                      = 0;
    std::string tp_master_addr       = "192.168.100.10";
    int tp_master_port               = 29550;
    std::string tp_rail_a            = "rocep1s0f0";
    std::string tp_rail_b            = "roceP2p1s0f0";
    int tp_gid_index                 = -1;  // -1 = auto-detect IPv4 RoCEv2 GID

    // Continuous-batching multi-slot & paged KV / GDP checkpoint pool options.
    int32_t max_running              = 32;
    int32_t kv_pages                 = 0;  // 0 = auto-size from max_context
    int32_t gdp_ckpt_slots           = 0;  // 0 = disabled

    // Multimodal Pixtral 30-layer ViT vision encoder.
    bool enable_vision               = true;
    // Dedicated PrefillSliceBuffer for block-boundary interruptible/layer-sliced prefill.
    bool layer_sliced_prefill        = true;
};

struct VisionChunkInput {
    const __nv_bfloat16* vision_embeds = nullptr;  // device [vision_count, 3072]
    const int32_t* vision_chunk_pos    = nullptr;  // host [vision_count], values in [0, T)
    int32_t vision_count               = 0;
};

struct EncodedVisionBatch {
    const __nv_bfloat16* embeds = nullptr;  // device pointer owned by ModelRuntime
    std::vector<int32_t> token_positions;   // host prompt token positions, ascending
};

struct PackedPrefillRequest {
    int32_t active_slot = -1;
    std::span<const int32_t> tokens;
    int32_t start_pos = 0;
    kernels::SamplingConfig sampling{};
    uint64_t seed = 0;
    bool enable_mtp = false;
    bool is_final_chunk = false;
    int32_t known_token = -1;
    bool cold_start = false;
    const uint32_t* local_logit_mask = nullptr;
    int32_t in_pass_ckpt_offset = 0;
    int32_t in_pass_ckpt_slot = -1;
};

class ModelRuntime {
public:
    // The serving engine sizes its pools after weights and workspace are resident.
    // Standalone profiling uses StateOptions defaults or caller-supplied counts.
    using PoolSizer = void (*)(StateOptions&, comm::RdmaTransport*);
    explicit ModelRuntime(const RuntimeOptions& options, PoolSizer size_pools = nullptr);
    ~ModelRuntime();
    ModelRuntime(const ModelRuntime&)            = delete;
    ModelRuntime& operator=(const ModelRuntime&) = delete;

    [[nodiscard]] const RuntimeOptions& options() const noexcept { return options_; }
    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
    [[nodiscard]] const ModelWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] bool has_mtp() const noexcept { return weights_.has_mtp(); }
    [[nodiscard]] bool has_eagle3_fusion() const noexcept { return weights_.has_eagle3_fusion(); }
    [[nodiscard]] bool has_vision() const noexcept { return vision_encoder_ != nullptr; }
    [[nodiscard]] std::size_t vision_vram_bytes() const noexcept {
        return vision_encoder_ ? vision_encoder_->vram_bytes() : 0;
    }
    [[nodiscard]] comm::RdmaTransport* comm() noexcept { return comm_.get(); }
    [[nodiscard]] const comm::RdmaTransport* comm() const noexcept { return comm_.get(); }
    [[nodiscard]] int tp_size() const noexcept { return options_.tp_size; }
    [[nodiscard]] int tp_rank() const noexcept { return options_.tp_rank; }
    [[nodiscard]] ModelState& state() noexcept { return *state_; }
    [[nodiscard]] const ModelState& state() const noexcept { return *state_; }
    [[nodiscard]] Workspace& ws() noexcept { return workspace_->get(); }
    [[nodiscard]] const WorkspaceBuffer& workspace_buffer() const noexcept { return *workspace_; }
    [[nodiscard]] std::size_t prefill_slice_bytes() const noexcept {
        return prefill_slice_ ? prefill_slice_->bytes() : 0u;
    }
    [[nodiscard]] Forward& forward() noexcept { return *forward_; }
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
    [[nodiscard]] cudaStream_t aux_stream() const noexcept { return aux_stream_; }
    [[nodiscard]] std::size_t host_pinned_bytes() const noexcept {
        return (input_staging_[0] ? input_staging_[0]->size() : 0) +
               (input_staging_[1] ? input_staging_[1]->size() : 0);
    }

    // Per-slot last committed trunk hidden state [max_running][3072] (used to bridge chunked prefill
    // into MTP KV warmup and initial 3-token MTP drafting).
    [[nodiscard]] __nv_bfloat16* slot_last_hidden(int32_t active_slot) const;
    // Reserves the last `max_running` physical KV pages for per-slot private boundary-page CoW
    // during post-restore MTP warmup (`warmup_mtp_for_chunk`), preventing concurrent branching
    // sessions from mutating shared RadixTree KV pages at `start_pos - 1`. Returns the usable
    // KV page count for KvBlockAllocator (both TP ranks call this identically at startup).
    [[nodiscard]] int32_t reserve_mtp_bridge_pages() noexcept;
    void upload_block_table(int32_t active_slot, std::span<const int32_t> pages,
                            int32_t start_logical_page);
    void save_checkpoint(int32_t active_slot, int32_t ckpt_slot);
    void restore_checkpoint(int32_t ckpt_slot, int32_t active_slot);
    void clear_active_slot(int32_t active_slot);
    void discard_prefill_slice() noexcept;

    void discard_vision(int32_t active_slot = -1);
    void encode_vision_slice(const VisionImageInput& image, VisionSlice slice, int32_t active_slot = 0);
    void encode_vision(std::span<const VisionImageInput> images, int32_t min_token_pos,
                       EncodedVisionBatch& batch, VisionSlice slice = {}, int32_t active_slot = 0);

    // Multi-slot paged chunked prefill for continuous batching.
    // Uploads block_table (when non-empty), runs trunk Pass::Prefill on blocks
    // `[block_begin, block_end)` (default `[0, kLayers)` = un-sliced fast path), warms up MTP KV
    // cache and saves last hidden row on `block_end == kLayers`, and optionally computes logits +
    // samples first_token_out (invoking on_first_token immediately when available).
    // On resumed slices (`block_begin > 0`), `tokens` may be empty (reuses slice buffer).
    void prefill_paged_chunk(
        int32_t active_slot, std::span<const int32_t> tokens, int32_t start_pos,
        std::span<const int32_t> block_table, bool compute_last_logits,
        const kernels::SamplingConfig* sample_cfg, uint64_t seed, int32_t* first_token_out,
        const VisionChunkInput* vision = nullptr, bool cold_start = false,
        const std::function<void(int32_t)>& on_first_token = {}, int32_t block_table_offset = 0,
        const uint32_t* local_logit_mask = nullptr, int32_t known_token = -1,
        int32_t in_pass_ckpt_offset = 0, int32_t in_pass_ckpt_slot = -1,
        int32_t block_begin = 0, int32_t block_end = dims::kLayers);

    // Packed multi-request short prefill (1 <= K <= 32 text-only requests, sum(T_k) <= prefill_chunk).
    void prefill_packed_batch(
        std::span<const PackedPrefillRequest> reqs, std::span<int32_t> first_tokens_out,
        const std::function<void(std::span<const int32_t>)>& on_first_tokens = {});

    // Next nonzero step sequence number (used by draft RNG).
    uint32_t next_seq();

    [[nodiscard]] std::string summary() const;

private:
    void cow_boundary_page_for_mtp(int32_t active_slot, int32_t bridge_logical_page);
    void warmup_mtp_for_chunk(int32_t active_slot, const int32_t* d_tokens,
                              const int32_t* d_positions, const __nv_bfloat16* d_hidden,
                              int32_t start_pos, int32_t T, const int32_t* d_block_table,
                              bool had_prev_hidden, int32_t pos_stage_off = 0);

    RuntimeOptions options_;
    ModelConfig config_;
    cudaStream_t stream_     = nullptr;
    cudaStream_t aux_stream_ = nullptr;
    std::unique_ptr<comm::RdmaTransport> comm_;
    ModelWeights weights_;
    std::unique_ptr<VisionEncoder> vision_encoder_;
    std::vector<DeviceBuffer> vision_embed_bufs_;
    std::unique_ptr<ModelState> state_;
    std::unique_ptr<WorkspaceBuffer> workspace_;
    std::unique_ptr<PrefillSliceBuffer> prefill_slice_;
    struct ActiveSliceCursor {
        bool valid            = false;
        int32_t active_slot   = -1;
        int32_t start_pos     = 0;
        int32_t chunk_len     = 0;
        int32_t next_block    = 0;
    };
    ActiveSliceCursor active_slice_{};
    std::unique_ptr<kernels::CublasLtContext> cublas_;
    std::unique_ptr<PinnedHostBuffer> input_staging_[2];
    int32_t stage_slot_ = 0;
    DeviceBuffer slot_last_hidden_;    // [max_running][3072] BF16
    DeviceBuffer mtp_prev_hidden_buf_; // [prefill_chunk][3072] BF16 (chunk bridge)
    DeviceBuffer mtp_pos_buf_;         // [prefill_chunk] I32
    std::unique_ptr<PinnedHostBuffer> mtp_pos_stage_;
    std::unique_ptr<PinnedHostBuffer> cow_patch_stage_;
    DeviceBuffer prefill_sample_dev_;
    DeviceBuffer prefill_mask_dev_;
    std::unique_ptr<PinnedHostBuffer> prefill_mask_stage_;
    std::size_t prefill_mask_words_ = 0;
    std::unique_ptr<Forward> forward_;
    std::vector<uint8_t> slot_has_last_hidden_;
    std::vector<uint8_t> ckpt_has_last_hidden_;
    int32_t cow_page_base_ = -1;
    std::vector<uint8_t> slot_needs_mtp_cow_;
    std::vector<std::vector<int32_t>> slot_bt_shadow_;
    uint32_t seq_ = 0;
};

}  // namespace chonkengine::model
