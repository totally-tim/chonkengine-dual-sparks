#include "model/config.h"

#include "core/model_dims.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

namespace chonkengine::model {
namespace {

using nlohmann::json;
using namespace chonkengine::dims;

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("config: " + what);
}

json read_json(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) fail("cannot open " + path.string());
    try {
        return json::parse(in);
    } catch (const json::exception& e) {
        fail(path.string() + ": " + e.what());
    }
}

template <class T>
T get(const json& j, const char* key) {
    const auto it = j.find(key);
    if (it == j.end() || it->is_null()) fail(std::string("missing '") + key + "'");
    try {
        return it->get<T>();
    } catch (const json::exception& e) {
        fail(std::string(key) + ": " + e.what());
    }
}

template <class T>
T get_or(const json& j, const char* key, T fallback) {
    const auto it = j.find(key);
    if (it == j.end() || it->is_null()) return fallback;
    try {
        return it->get<T>();
    } catch (const json::exception& e) {
        fail(std::string(key) + ": " + e.what());
    }
}

void expect(std::int64_t got, std::int64_t want, const char* what) {
    if (got != want) {
        fail(std::string(what) + " is " + std::to_string(got) + ", chonkengine requires " +
             std::to_string(want));
    }
}

void expect_f(double got, double want, const char* what) {
    if (std::fabs(got - want) > 1e-5 * std::max(1.0, std::fabs(want))) {
        fail(std::string(what) + " is " + std::to_string(got) + ", chonkengine requires " +
             std::to_string(want));
    }
}

void expect_str(const std::string& got, std::string_view want, const char* what) {
    if (got != want) {
        fail(std::string(what) + " is '" + got + "', chonkengine requires '" + std::string(want) +
             "'");
    }
}

}  // namespace

ModelConfig ModelConfig::from_model_dir(const std::filesystem::path& model_dir) {
    const json p = read_json(model_dir / "params.json");

    ModelConfig cfg;
    cfg.hidden        = get<std::int32_t>(p, "dim");
    cfg.sublayers     = get<std::int32_t>(p, "n_layers");
    cfg.vocab         = get<std::int32_t>(p, "vocab_size");
    cfg.rms_eps       = get<float>(p, "norm_eps");
    cfg.max_positions = get_or<std::int32_t>(p, "max_position_embeddings", kMaxPos);
    cfg.dense_ffn_inter     = get<std::int32_t>(p, "hidden_dim");
    cfg.hybrid_pattern      = get<std::string>(p, "hybrid_layer_pattern");
    cfg.clamped_relu2_scale = get_or<float>(p, "squared_relu_tanh_clamp_scale", kClampedRelu2Max);

    expect(cfg.hidden, kHidden, "dim");
    expect(cfg.sublayers, kSublayers, "n_layers");
    expect(cfg.vocab, kVocab, "vocab_size");
    expect_f(cfg.rms_eps, kRmsEps, "norm_eps");
    expect(cfg.dense_ffn_inter, kDenseFfnInter, "hidden_dim");
    expect_str(cfg.hybrid_pattern, kHybridPattern, "hybrid_layer_pattern");
    expect_str(get_or<std::string>(p, "ffn_type", "squared_relu"), "squared_relu", "ffn_type");
    expect_str(get_or<std::string>(p, "nope", "nope"), "nope", "nope");
    expect_f(cfg.clamped_relu2_scale, kClampedRelu2Max, "squared_relu_tanh_clamp_scale");
    if (get_or<bool>(p, "tied_embeddings", false)) fail("tied_embeddings must be false");

    // Wide residual.
    const json& wr = p.at("residual").at("wide_residual");
    cfg.streams    = get<std::int32_t>(wr, "num_residuals");
    cfg.wide_res_max_forget = get<float>(wr.at("retention"), "max_forget");
    expect(cfg.streams, kStreams, "wide_residual.num_residuals");
    expect_f(cfg.wide_res_max_forget, kWideResMaxForget, "wide_residual.retention.max_forget");

    // GDP.
    const json& gdp     = p.at("gdp");
    cfg.gdp_qk_heads    = get<std::int32_t>(gdp, "n_qk_heads");
    cfg.gdp_v_heads     = get<std::int32_t>(gdp, "n_v_heads");
    cfg.gdp_qk_head_dim = get<std::int32_t>(gdp, "qk_head_dim");
    cfg.gdp_v_head_dim  = get<std::int32_t>(gdp, "v_head_dim");
    cfg.gdp_conv_width  = get<std::int32_t>(gdp, "conv_kernel_size");
    cfg.gdp_householder = get<std::int32_t>(gdp, "num_householder");
    expect(cfg.gdp_qk_heads, kGdpQkHeads, "gdp.n_qk_heads");
    expect(cfg.gdp_v_heads, kGdpValueHeads, "gdp.n_v_heads");
    expect(cfg.gdp_qk_head_dim, kGdpQkHeadDim, "gdp.qk_head_dim");
    expect(cfg.gdp_v_head_dim, kGdpValueHeadDim, "gdp.v_head_dim");
    expect(cfg.gdp_conv_width, kGdpConvWidth, "gdp.conv_kernel_size");
    expect(cfg.gdp_householder, kGdpHouseholder, "gdp.num_householder");
    expect_str(get_or<std::string>(gdp, "output_gate", "mamba2"), "mamba2", "gdp.output_gate");

    // DSA.
    cfg.dsa_heads    = get<std::int32_t>(p, "n_heads");
    cfg.dsa_kv_heads = get<std::int32_t>(p, "n_kv_heads");
    cfg.dsa_head_dim = get<std::int32_t>(p, "head_dim");
    expect(cfg.dsa_heads, kDsaHeads, "n_heads");
    expect(cfg.dsa_kv_heads, kDsaKvHeads, "n_kv_heads");
    expect(cfg.dsa_head_dim, kDsaHeadDim, "head_dim");

    const json& dsa      = p.at("dsa");
    cfg.indexer_topk     = get<std::int32_t>(dsa, "topk");
    cfg.indexer_heads    = get<std::int32_t>(dsa, "n_heads");
    cfg.indexer_head_dim = get<std::int32_t>(dsa, "head_dim");
    cfg.indexer_norm_eps = get_or<float>(dsa, "norm_eps", kIndexerNormEps);
    cfg.dsa_fp8_indexer  = get_or<bool>(dsa, "fp8_indexer", true);
    cfg.dsa_fp8_kv_cache = get_or<bool>(dsa, "fp8_kv_cache", true);
    expect(cfg.indexer_topk, kIndexerTopK, "dsa.topk");
    expect(cfg.indexer_heads, kIndexerHeads, "dsa.n_heads");
    expect(cfg.indexer_head_dim, kIndexerHeadDim, "dsa.head_dim");
    expect(get_or<std::int32_t>(dsa, "rope_head_dim", 0), 0, "dsa.rope_head_dim");

    // Shortcut Latent MoE.
    const json& moe   = p.at("moe");
    cfg.experts       = get<std::int32_t>(moe, "num_experts");
    cfg.top_k         = get<std::int32_t>(moe, "num_experts_per_tok");
    cfg.expert_inter  = get<std::int32_t>(moe, "expert_hidden_dim");
    cfg.expert_latent = get<std::int32_t>(moe, "expert_latent_dim");
    cfg.routed_scale  = get_or<float>(moe, "routed_scale", kRoutedScale);
    const std::int32_t n_shared = get_or<std::int32_t>(moe, "num_shared_experts", 1);
    cfg.shared_inter  = cfg.expert_inter * n_shared;
    expect(cfg.experts, kExperts, "moe.num_experts");
    expect(cfg.top_k, kTopK, "moe.num_experts_per_tok");
    expect(cfg.expert_inter, kExpertInter, "moe.expert_hidden_dim");
    expect(cfg.expert_latent, kExpertLatent, "moe.expert_latent_dim");
    expect(n_shared, 1, "moe.num_shared_experts");
    expect_f(cfg.routed_scale, kRoutedScale, "moe.routed_scale");
    expect_str(get_or<std::string>(moe, "renorm_strategy", "NORMALIZED_SIGMOID"),
               "NORMALIZED_SIGMOID", "moe.renorm_strategy");
    expect_str(get_or<std::string>(moe, "router_bias_space", "score"), "score",
               "moe.router_bias_space");
    if (!get_or<bool>(moe, "shortcut_moe_pos1", true)) fail("moe.shortcut_moe_pos1 must be true");
    if (!get_or<bool>(moe, "expert_latent_rms_norm", true))
        fail("moe.expert_latent_rms_norm must be true");

    if (const auto it = p.find("converted"); it != p.end() && it->is_object()) {
        cfg.packed_mxfp4_experts = get_or<bool>(*it, "PackMxfp4RoutedExperts", true);
    }
    if (!cfg.packed_mxfp4_experts) fail("checkpoint must have PackMxfp4RoutedExperts=true");

    // MTP.
    if (const auto it = p.find("mtp"); it != p.end() && it->is_object()) {
        cfg.has_mtp    = true;
        cfg.mtp_layers = get<std::int32_t>(*it, "n_layers");
        cfg.mtp_depth  = get<std::int32_t>(*it, "depth");
        expect(cfg.mtp_layers, kMtpLayers, "mtp.n_layers");
        expect(cfg.mtp_depth, kMtpDepth, "mtp.depth");
        if (const auto dsa_it = it->find("dsa"); dsa_it != it->end() && dsa_it->is_object()) {
            cfg.mtp_fp8_kv_cache = get_or<bool>(*dsa_it, "fp8_kv_cache", false);
        }
    } else {
        cfg.has_mtp = false;
    }

    // Pixtral Vision Encoder.
    if (const auto it = p.find("vision_encoder"); it != p.end() && it->is_object()) {
        cfg.vision.present              = true;
        cfg.vision.hidden_size          = get<std::int32_t>(*it, "hidden_size");
        cfg.vision.inter_size           = get<std::int32_t>(*it, "intermediate_size");
        cfg.vision.num_layers           = get<std::int32_t>(*it, "num_hidden_layers");
        cfg.vision.num_heads            = get<std::int32_t>(*it, "num_attention_heads");
        cfg.vision.patch_size           = get<std::int32_t>(*it, "patch_size");
        cfg.vision.spatial_merge        = get<std::int32_t>(*it, "spatial_merge_size");
        cfg.vision.max_image_size       = get_or<std::int32_t>(*it, "max_image_size", kVisionMaxImageSize);
        cfg.vision.rope_theta           = get_or<float>(*it, "rope_theta", kVisionRopeTheta);
        cfg.vision.image_token_id       = get_or<std::int32_t>(*it, "image_token_id", kTokImg);
        cfg.vision.image_break_token_id = get_or<std::int32_t>(*it, "image_break_token_id", kTokImgBreak);
        cfg.vision.image_end_token_id   = get_or<std::int32_t>(*it, "image_end_token_id", kTokImgEnd);
        expect(cfg.vision.hidden_size, kVisionHidden, "vision_encoder.hidden_size");
        expect(cfg.vision.inter_size, kVisionInter, "vision_encoder.intermediate_size");
        expect(cfg.vision.num_layers, kVisionLayers, "vision_encoder.num_hidden_layers");
        expect(cfg.vision.num_heads, kVisionHeads, "vision_encoder.num_attention_heads");
        expect(cfg.vision.patch_size, kVisionPatchSize, "vision_encoder.patch_size");
        expect(cfg.vision.spatial_merge, kVisionSpatialMerge, "vision_encoder.spatial_merge_size");
    }

    cfg.eos_token_ids = {kTokEos};
    cfg.pad_token_id  = kTokPad;
    cfg.sampling      = SamplingDefaults{1.0f, 1.0f, 0, 0.005f};
    return cfg;
}

}  // namespace chonkengine::model
