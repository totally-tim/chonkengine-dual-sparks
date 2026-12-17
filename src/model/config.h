#pragma once

// Typed model configuration read from a Mistral 5 Nano checkpoint directory's params.json
// and validated against chonkengine::dims.
#include "core/model_dims.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace chonkengine::model {

struct SamplingDefaults {
    float temperature  = 1.0f;
    float top_p        = 1.0f;
    std::int32_t top_k = 0;
    float min_p        = 0.005f;
};

struct VisionConfig {
    bool present               = false;
    std::int32_t hidden_size   = dims::kVisionHidden;
    std::int32_t inter_size    = dims::kVisionInter;
    std::int32_t num_layers    = dims::kVisionLayers;
    std::int32_t num_heads     = dims::kVisionHeads;
    std::int32_t patch_size    = dims::kVisionPatchSize;
    std::int32_t spatial_merge = dims::kVisionSpatialMerge;
    std::int32_t max_image_size = dims::kVisionMaxImageSize;
    float rope_theta           = dims::kVisionRopeTheta;
    std::int32_t image_token_id       = dims::kTokImg;
    std::int32_t image_break_token_id = dims::kTokImgBreak;
    std::int32_t image_end_token_id   = dims::kTokImgEnd;
};

struct ModelConfig {
    std::int32_t hidden          = dims::kHidden;
    std::int32_t streams         = dims::kStreams;
    float wide_res_max_forget    = dims::kWideResMaxForget;
    std::int32_t sublayers       = dims::kSublayers;
    std::int32_t layers          = dims::kLayers;
    std::int32_t vocab           = dims::kVocab;
    float rms_eps                = dims::kRmsEps;
    std::int32_t max_positions   = dims::kMaxPos;
    std::string hybrid_pattern   = std::string(dims::kHybridPattern);
    float clamped_relu2_scale    = dims::kClampedRelu2Max;

    // GDP
    std::int32_t gdp_qk_heads      = dims::kGdpQkHeads;
    std::int32_t gdp_v_heads       = dims::kGdpValueHeads;
    std::int32_t gdp_qk_head_dim   = dims::kGdpQkHeadDim;
    std::int32_t gdp_v_head_dim    = dims::kGdpValueHeadDim;
    std::int32_t gdp_conv_width    = dims::kGdpConvWidth;
    std::int32_t gdp_householder   = dims::kGdpHouseholder;

    // DSA
    std::int32_t dsa_heads          = dims::kDsaHeads;
    std::int32_t dsa_kv_heads       = dims::kDsaKvHeads;
    std::int32_t dsa_head_dim       = dims::kDsaHeadDim;
    std::int32_t indexer_heads      = dims::kIndexerHeads;
    std::int32_t indexer_head_dim   = dims::kIndexerHeadDim;
    std::int32_t indexer_topk       = dims::kIndexerTopK;
    float indexer_norm_eps          = dims::kIndexerNormEps;
    bool dsa_fp8_indexer            = true;
    bool dsa_fp8_kv_cache           = true;

    // MoE + FFN
    std::int32_t dense_ffn_inter = dims::kDenseFfnInter;
    std::int32_t experts         = dims::kExperts;
    std::int32_t top_k           = dims::kTopK;
    std::int32_t expert_latent   = dims::kExpertLatent;
    std::int32_t expert_inter    = dims::kExpertInter;
    std::int32_t shared_inter    = dims::kSharedInter;
    float routed_scale           = dims::kRoutedScale;
    bool packed_mxfp4_experts    = true;

    // MTP
    bool has_mtp             = true;
    std::int32_t mtp_layers  = dims::kMtpLayers;
    std::int32_t mtp_depth   = dims::kMtpDepth;
    bool mtp_fp8_kv_cache    = false;

    // Vision
    VisionConfig vision;

    // Tokens & sampling
    std::vector<std::int32_t> eos_token_ids = {dims::kTokEos};
    std::int32_t pad_token_id               = dims::kTokPad;
    SamplingDefaults sampling;

    static ModelConfig from_model_dir(const std::filesystem::path& model_dir);
};

}  // namespace chonkengine::model
