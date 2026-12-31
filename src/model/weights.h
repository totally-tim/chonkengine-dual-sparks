#pragma once

// GPU-resident weights of Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview)
// loaded directly from consolidated safetensors shards:
//   - Routed experts (28 trunk + 1 MTP x 512 experts): verbatim OCP MXFP4 (E2M1x2 + UE8M0 block-32)
//   - Scaled trunk/MTP dense weights (qscale_weight): OCP MXFP8 (E4M3FN + UE8M0 block-32) on GPU
//   - Unscaled BF16 weights (32 GDP layers, latent projections, router, lm_head): BF16 by default,
//     with opt-in OCP MXFP8 quantization for GDP (`fp8_gdp`) and/or lm_head (`fp8_lm_head`).
//   - Token embedding (262144 x 3072 BF16, 1.61 GB): 2 MiB-paged cudaMalloc device memory (embed_dev_).

#include "core/arena.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/q5_q6_v5.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>

namespace chonkengine::model {

// Format a projection is read in on narrow decode steps. Fp8 means no copy beside the base weight.
enum class WeightFormat : std::int32_t { Fp8, Q6, Nvfp4, Q5, E2m3 };

// Widest step for which the 4-bit NVFP4 kernels of the draft head and MTP layer beat MXFP8.
inline constexpr std::int32_t kDraftLowbitMaxT = 16;

// A dense projection stored either in OCP MXFP8 (mxfp8.codes != nullptr) or BF16 (bf16.data != nullptr).
struct DenseWeight {
    kernels::Mxfp8Weight mxfp8{};
    kernels::Bf16Weight bf16{};
    std::int32_t n = 0;
    std::int32_t k = 0;

    // Optional low-bit copy, at most one active, read instead of the base for T <= lowbit_max_t.
    kernels::Nvfp4Weight nvfp4{};
    kernels::Q5Weight q5{};
    kernels::Q5Aligned8x16Weight q5_aligned8x16{};
    kernels::E2m3Weight e2m3{};
    kernels::Q6Weight q6{};
    kernels::Q6SplitWeight q6_split{};
    kernels::Q6SplitPackedV3Weight q6_split_v3{};
    std::int32_t lowbit_max_t = 0;
    [[nodiscard]] bool is_mxfp8() const noexcept { return mxfp8.codes != nullptr; }
    [[nodiscard]] bool is_nvfp4() const noexcept { return nvfp4.codes != nullptr; }
    [[nodiscard]] bool is_q5() const noexcept { return q5.lo4 != nullptr; }
    [[nodiscard]] bool is_q5_aligned8x16() const noexcept { return q5_aligned8x16.valid(); }
    [[nodiscard]] bool is_e2m3() const noexcept { return e2m3.valid(); }
    [[nodiscard]] bool is_q6() const noexcept { return q6.lo4 != nullptr; }
    [[nodiscard]] bool is_q6_split() const noexcept { return q6_split.valid(); }
    [[nodiscard]] bool is_q6_split_v3() const noexcept { return q6_split_v3.valid(); }
    [[nodiscard]] bool reads_lowbit(std::int32_t T) const noexcept {
        return (is_nvfp4() || is_q5() || is_q5_aligned8x16() || is_e2m3() || is_q6() ||
                is_q6_split()) &&
               T <= lowbit_max_t;
    }
    [[nodiscard]] bool valid() const noexcept { return mxfp8.codes != nullptr || bf16.data != nullptr; }
};

struct F32Weight {
    const float* data  = nullptr;
    std::int32_t count = 0;
};

struct WideResConnWeights {
    F32Weight read_logit;       // [3]
    F32Weight write_logit;      // [3]
    F32Weight retention_logit;  // [3]
};

struct GdpWeights {
    DenseWeight wqkv_gate;              // [18432 / tp, 3072] = wq | wk | wv | wo_gate
    kernels::Bf16Weight w_decay_beta;   // [96 / tp, 3072] = w_decay | w_beta
    F32Weight conv;                     // [16896 / tp, 4] = q_conv | k_conv | v_conv
    F32Weight A_log;                    // [24 / tp]
    F32Weight dt_bias;                  // [24 / tp]
    F32Weight o_norm;                   // [1536 / tp]
    DenseWeight wo;                     // [3072, 1536 / tp]
    // TP=2 peer-rank copies (9 MiB total across 32 layers) for SP owned-row prefill gating.
    kernels::Bf16Weight w_decay_beta_peer; // [48, 3072] BF16 (TP=2 only)
    F32Weight A_log_peer;                  // [12] FP32 (TP=2 only)
    F32Weight dt_bias_peer;                // [12] FP32 (TP=2 only)
};

struct DsaWeights {
    DenseWeight qkv;               // [4096 / tp + 512, 3072] = wq_shard | wk | wv
    DenseWeight wo;                // [3072, 4096 / tp]
    F32Weight idx_q_norm_w;        // [3072] LayerNorm weight
    F32Weight idx_q_norm_b;        // [3072] LayerNorm bias
    DenseWeight idx_wq_b;          // [512, 3072]
    kernels::Bf16Weight idx_kw;    // [132, 3072] = wk(128) | weights_proj(4)
    F32Weight idx_k_norm_w;        // [128] LayerNorm weight
    F32Weight idx_k_norm_b;        // [128] LayerNorm bias
};

struct DenseFfnWeights {
    DenseWeight w1;                // [12288 / tp, 3072]
    DenseWeight w2;                // [3072, 12288 / tp]
};

struct MoeWeights {
    F32Weight shortcut_read_logit; // [3] (trunk only; null on MTP)
    F32Weight shortcut_norm;       // [3072]
    kernels::Bf16Weight gate;      // [512, 3072]
    F32Weight router_biases;       // [512]
    kernels::Bf16Weight down_proj; // [768, 3072] (optional Q8 8.25 bpw decode copy attached)
    F32Weight latent_norm;         // [768]
    kernels::Bf16Weight up_proj;   // [3072, 768]
    DenseWeight shared_w1;         // [4096 / tp, 3072]
    DenseWeight shared_w2;         // [3072, 4096 / tp]
    kernels::Mxfp4Experts experts; // 512 routed MXFP4 experts (inter = 4096 / tp)
};

struct BlockWeights {
    dims::BlockSpec spec{};
    WideResConnWeights attn_conn;
    F32Weight attn_norm;           // [3072]
    GdpWeights gdp;                // valid when !spec.is_dsa
    DsaWeights dsa;                // valid when spec.is_dsa

    WideResConnWeights ffn_conn;   // valid when spec.ffn_kind != None
    F32Weight ffn_norm;            // [3072]
    DenseFfnWeights dense_ffn;     // valid when spec.ffn_kind == Dense
    MoeWeights moe;                // valid when spec.ffn_kind == Moe
};

struct MtpWeights {
    bool loaded            = false;
    bool has_eagle3_fusion = false;
    F32Weight norm_e;              // [3072]
    F32Weight norm_h;              // [3072]
    DenseWeight mtp_linear;        // [3072, 6144 / tp]
    F32Weight attn_norm;           // [3072]
    DsaWeights dsa;
    F32Weight ffn_norm;            // [3072]
    MoeWeights moe;
    F32Weight final_norm;          // [3072] (mtp_norm)
    std::array<F32Weight, dims::kEagle3Taps> eagle3_tap_norms{};  // 3 x [3072]
    DenseWeight eagle3_fc_fuse;                                   // [3072, 9216] (replicated)
};

struct EmbeddingTable {
    const __nv_bfloat16* host   = nullptr;
    const __nv_bfloat16* device = nullptr;
    std::int32_t rows           = 0;
    std::int32_t cols           = 0;
};

// Environment switches for comparing one weight format at a time. Both TP=2 ranks need equal
// values: the shortlist sets token id offsets and the formats set memory use and rounding.
struct WeightSwitches {
    std::int32_t nvfp4_draft_head;  // CHONKENGINE_NVFP4_DRAFT_HEAD
    std::int32_t nvfp4_mtp_layer;   // CHONKENGINE_NVFP4_MTP_LAYER
    std::int32_t mtp_shortlist;     // CHONKENGINE_MTP_SHORTLIST, 0 = full vocabulary
    std::int32_t lbf12;             // CHONKENGINE_LBF12
    std::int32_t sparse_w2;         // CHONKENGINE_SPARSE_W2
    std::int32_t w1_scale_s2;       // CHONKENGINE_W1_SCALE_S2
    std::int32_t w2_scale_s2;       // CHONKENGINE_W2_SCALE_S2

    // Trunk weights read by decode: fp8, q6 or nvfp4. q6 and nvfp4 add a copy beside the MXFP8
    // weight, which prefill still needs, and are ignored for a group that is loaded in BF16.
    WeightFormat trunk_gdp_qkv;     // CHONKENGINE_TRUNK_GDP_QKV
    WeightFormat trunk_gdp_wo;      // CHONKENGINE_TRUNK_GDP_WO
    WeightFormat trunk_shared;      // CHONKENGINE_TRUNK_SHARED, shared experts w1 and w2
    WeightFormat trunk_dense;       // CHONKENGINE_TRUNK_DENSE, dense FFN w1 and w2
    WeightFormat trunk_dsa;         // CHONKENGINE_TRUNK_DSA, qkv, wo and the indexer query
    WeightFormat trunk_head;        // CHONKENGINE_TRUNK_HEAD, fp8 or q6
    std::int32_t screened_head;     // CHONKENGINE_SCREENED_HEAD, 1 = 2-stage hi3 screened Q6 lm_head
    std::int32_t trunk_lowbit_max_t;  // CHONKENGINE_TRUNK_LOWBIT_MAX_T, 1..32, widest step reading them
    std::int32_t nvfp4_46;          // CHONKENGINE_NVFP4_46, 1 = 4/6 NVFP4 block scale search
    std::int32_t nvfp4_hadamard;    // CHONKENGINE_NVFP4_HADAMARD, 0/32/64/128 block-diagonal D*H_b
    std::uint32_t gdp_qkv_nvfp4_mask;  // CHONKENGINE_GDP_QKV_LAYERS, bitmask of GDP layers [0..31] in NVFP4
    std::uint32_t shared_nvfp4_mask;   // CHONKENGINE_SHARED_NVFP4_LAYERS, bitmask of MoE layers [0..27] in NVFP4
    std::int32_t q8_moe_down;       // CHONKENGINE_Q8_MOE_DOWN, 1 = block-32 INT8 Q8 MoE down_proj (T <= 32)
    std::uint32_t moe_v5;              // CHONKENGINE_MOE_V5, 1 = in-place w1_blk8/w2_blk8 + fused V5 decode
    std::uint64_t mtp_id_map_hash;     // FNV-1a hash of CHONKENGINE_MTP_ID_MAP (0 = contiguous)

    static WeightSwitches from_env();
    [[nodiscard]] std::string describe() const;
    bool operator==(const WeightSwitches&) const = default;
};

struct WeightsOptions {
    bool fp8_gdp      = false;  // quantize unscaled BF16 GDP projections to OCP MXFP8
    bool fp8_lm_head  = false;  // quantize unscaled BF16 lm_head to OCP MXFP8
    bool dense_bf16   = false;  // validation mode: keep all dense weights (incl. qscale) in BF16
    bool load_mtp     = true;
    std::filesystem::path mtp_overlay;  // optional safetensors overlay (CHONKENGINE_MTP_OVERLAY fallback)
    int read_threads  = 8;
    int tp_size       = 1;
    int tp_rank       = 0;
    WeightSwitches switches = WeightSwitches::from_env();
};

// Returns `explicit_path` when non-empty, otherwise falls back to CHONKENGINE_MTP_OVERLAY.
[[nodiscard]] std::filesystem::path resolve_mtp_overlay(const std::filesystem::path& explicit_path);

struct WeightsLoadStats {
    double load_seconds          = 0.0;
    std::uint64_t bytes_read     = 0;
    std::uint64_t h2d_bytes      = 0;
    std::uint64_t dense_vram     = 0;
    std::uint64_t experts_vram   = 0;
    std::uint64_t mtp_vram       = 0;
};

class ModelWeights {
public:
    static ModelWeights load(const SafetensorsModel& model, cudaStream_t stream,
                             const WeightsOptions& options = {});

    ModelWeights()                                 = default;
    ModelWeights(ModelWeights&&) noexcept          = default;
    ModelWeights& operator=(ModelWeights&&) noexcept = default;

    [[nodiscard]] const BlockWeights& layer(int i) const { return layers_.at(static_cast<std::size_t>(i)); }
    [[nodiscard]] const F32Weight& readout_logit() const noexcept { return readout_logit_; }
    [[nodiscard]] const F32Weight& final_norm() const noexcept { return final_norm_; }
    [[nodiscard]] const DenseWeight& lm_head() const noexcept { return lm_head_; }
    // Draft-only head. Without a valid() base it falls back to lm_head() for wide batches.
    [[nodiscard]] const DenseWeight& mtp_lm_head() const noexcept { return mtp_lm_head_; }
    // Draft-head rows on this rank, covering token ids [rank * n, (rank + 1) * n) when mtp_id_map() == nullptr.
    [[nodiscard]] std::int32_t mtp_vocab_local() const noexcept { return mtp_vocab_local_; }
    // Optional FR-Spec device token-ID map [mtp_vocab_local()] (nullptr => contiguous rank * n + i).
    [[nodiscard]] const std::int32_t* mtp_id_map() const noexcept { return mtp_id_map_dev_; }
    [[nodiscard]] const MtpWeights& mtp() const noexcept { return mtp_; }
    [[nodiscard]] const EmbeddingTable& embedding() const noexcept { return embedding_; }
    [[nodiscard]] bool has_mtp() const noexcept { return mtp_.loaded; }
    [[nodiscard]] bool has_eagle3_fusion() const noexcept { return mtp_.has_eagle3_fusion; }
    [[nodiscard]] bool screened_head() const noexcept { return screened_head_; }
    [[nodiscard]] int tp_size() const noexcept { return tp_size_; }
    [[nodiscard]] int tp_rank() const noexcept { return tp_rank_; }

    [[nodiscard]] std::uint64_t dense_vram_bytes() const noexcept { return dense_.bytes; }
    [[nodiscard]] std::uint64_t experts_vram_bytes() const noexcept { return experts_.bytes; }
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept {
        return dense_.bytes + experts_.bytes + embed_dev_.bytes;
    }
    [[nodiscard]] std::uint64_t host_bytes() const noexcept { return 0u; }
    [[nodiscard]] const WeightsLoadStats& stats() const noexcept { return stats_; }

private:
    DeviceBuffer dense_;
    DeviceBuffer experts_;
    DeviceBuffer embed_dev_;
    std::array<BlockWeights, dims::kLayers> layers_{};
    F32Weight readout_logit_;
    F32Weight final_norm_;
    DenseWeight lm_head_;
    DenseWeight mtp_lm_head_{};
    std::int32_t mtp_vocab_local_ = 0;
    const std::int32_t* mtp_id_map_dev_ = nullptr;
    MtpWeights mtp_;
    EmbeddingTable embedding_;
    int tp_size_ = 1;
    int tp_rank_ = 0;
    bool screened_head_ = false;
    WeightsLoadStats stats_;
};

}  // namespace chonkengine::model
