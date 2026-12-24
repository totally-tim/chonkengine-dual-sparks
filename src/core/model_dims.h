#pragma once

// Fixed dimensions and block topology of Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview).
// Verified directly against params.json, safetensors headers, and Mistral's reference vLLM implementation.
#include <array>
#include <cstdint>
#include <string_view>

namespace chonkengine::dims {

inline constexpr std::int32_t kHidden       = 3072;
inline constexpr std::int32_t kStreams      = 3;
inline constexpr std::int32_t kStreamHidden = kStreams * kHidden;  // 9216
inline constexpr float kWideResMaxForget    = 0.1f;

inline constexpr std::int32_t kSublayers = 72;
inline constexpr std::int32_t kLayers    = 40;  // decoder blocks parsed from hybrid_layer_pattern
inline constexpr std::int32_t kVocab     = 262144;
inline constexpr std::int32_t kMaxPos    = 1048576;
inline constexpr float kRmsEps           = 1e-5f;
inline constexpr float kIndexerNormEps   = 1e-6f;
inline constexpr float kClampedRelu2Max  = 16.0f;

// Hybrid 72-sublayer pattern -> 40 decoder blocks (32 GDP + 8 DSA; 4 Dense FFN + 28 MoE + 8 None).
inline constexpr std::string_view kHybridPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
static_assert(kHybridPattern.size() == static_cast<std::size_t>(kSublayers));

enum class FfnKind : std::uint8_t {
    None  = 0,
    Dense = 1,
    Moe   = 2,
};

struct BlockSpec {
    std::int32_t block_idx      = 0;
    std::int32_t mixer_sublayer = -1;  // sublayer index in safetensors `layers.<sublayer>.*`
    std::int32_t ffn_sublayer   = -1;  // -1 when FfnKind::None
    bool is_dsa                 = false;
    FfnKind ffn_kind            = FfnKind::None;
    std::int32_t gdp_idx        = -1;  // dense index 0..31 among GDP blocks
    std::int32_t dsa_idx        = -1;  // dense index 0..7  among DSA blocks
};

consteval std::array<BlockSpec, kLayers> build_block_specs() {
    std::array<BlockSpec, kLayers> specs{};
    std::int32_t b   = -1;
    std::int32_t gdp = 0;
    std::int32_t dsa = 0;
    for (std::int32_t sub = 0; sub < kSublayers; ++sub) {
        const char ch = kHybridPattern[static_cast<std::size_t>(sub)];
        if (ch == 'M' || ch == '*') {
            ++b;
            specs[static_cast<std::size_t>(b)].block_idx      = b;
            specs[static_cast<std::size_t>(b)].mixer_sublayer = sub;
            specs[static_cast<std::size_t>(b)].is_dsa         = (ch == '*');
            if (ch == '*') {
                specs[static_cast<std::size_t>(b)].dsa_idx = dsa++;
            } else {
                specs[static_cast<std::size_t>(b)].gdp_idx = gdp++;
            }
        } else if (ch == '-') {
            specs[static_cast<std::size_t>(b)].ffn_sublayer = sub;
            specs[static_cast<std::size_t>(b)].ffn_kind     = FfnKind::Dense;
        } else if (ch == 'E') {
            // ShortcutMoE weights share the paired attention sublayer prefix (`layers.<mixer_sublayer>.*`)
            // in Mistral's consolidated safetensors checkpoint; sublayer `sub` itself is empty.
            specs[static_cast<std::size_t>(b)].ffn_sublayer =
                specs[static_cast<std::size_t>(b)].mixer_sublayer;
            specs[static_cast<std::size_t>(b)].ffn_kind = FfnKind::Moe;
        }
    }
    return specs;
}

inline constexpr std::array<BlockSpec, kLayers> kBlockSpecs = build_block_specs();

inline constexpr std::int32_t kGdpLayers      = 32;
inline constexpr std::int32_t kDsaLayers      = 8;
inline constexpr std::int32_t kDenseFfnLayers = 4;
inline constexpr std::int32_t kMoeLayers      = 28;

constexpr const BlockSpec& block_spec(std::int32_t layer) {
    return kBlockSpecs[static_cast<std::size_t>(layer)];
}
constexpr bool is_dsa_layer(std::int32_t layer) { return block_spec(layer).is_dsa; }
constexpr bool is_gdp_layer(std::int32_t layer) { return !block_spec(layer).is_dsa; }
constexpr std::int32_t dsa_index(std::int32_t layer) { return block_spec(layer).dsa_idx; }
constexpr std::int32_t gdp_index(std::int32_t layer) { return block_spec(layer).gdp_idx; }
constexpr FfnKind ffn_kind(std::int32_t layer) { return block_spec(layer).ffn_kind; }

static_assert(kBlockSpecs[0].is_dsa == false && kBlockSpecs[0].ffn_kind == FfnKind::Dense);
static_assert(kBlockSpecs[2].is_dsa == false && kBlockSpecs[2].ffn_kind == FfnKind::None);
static_assert(kBlockSpecs[3].is_dsa == true && kBlockSpecs[3].ffn_kind == FfnKind::Moe);
static_assert(kBlockSpecs[36].is_dsa == true && kBlockSpecs[36].dsa_idx == 7);
static_assert(kBlockSpecs[39].is_dsa == false && kBlockSpecs[39].gdp_idx == 31 &&
              kBlockSpecs[39].ffn_kind == FfnKind::Dense);

// -----------------------------------------------------------------------------
// Gated DeltaProduct (GDP) linear attention (32 blocks).
// -----------------------------------------------------------------------------
inline constexpr std::int32_t kGdpQkHeads      = 24;
inline constexpr std::int32_t kGdpValueHeads   = 24;
inline constexpr std::int32_t kGdpQkHeadDim    = 128;
inline constexpr std::int32_t kGdpValueHeadDim = 64;
inline constexpr std::int32_t kGdpHouseholder  = 3;
inline constexpr std::int32_t kGdpConvWidth    = 4;
inline constexpr std::int32_t kGdpConvHistory  = kGdpConvWidth - 1;  // 3

inline constexpr std::int32_t kGdpQDim         = kGdpQkHeads * kGdpQkHeadDim;                           // 3072
inline constexpr std::int32_t kGdpKDim         = kGdpQkHeads * kGdpHouseholder * kGdpQkHeadDim;         // 9216
inline constexpr std::int32_t kGdpVDim         = kGdpValueHeads * kGdpHouseholder * kGdpValueHeadDim;   // 4608
inline constexpr std::int32_t kGdpConvChannels = kGdpQDim + kGdpKDim + kGdpVDim;                        // 16896
inline constexpr std::int32_t kGdpOutDim       = kGdpValueHeads * kGdpValueHeadDim;                     // 1536
inline constexpr std::int32_t kGdpQkvGateRows  = kGdpConvChannels + kGdpOutDim;                         // 18432
inline constexpr std::int32_t kGdpDecayBetaRows =
    kGdpValueHeads + kGdpValueHeads * kGdpHouseholder;                                                  // 96

// -----------------------------------------------------------------------------
// DSA Sparse MQA attention (8 trunk blocks + 1 MTP layer, NoPE).
// -----------------------------------------------------------------------------
inline constexpr std::int32_t kDsaHeads        = 16;
inline constexpr std::int32_t kDsaKvHeads      = 1;
inline constexpr std::int32_t kDsaHeadDim      = 256;
inline constexpr std::int32_t kDsaAttnOut      = kDsaHeads * kDsaHeadDim;  // 4096
inline constexpr std::int32_t kDsaKvDim        = kDsaKvHeads * kDsaHeadDim;  // 256
inline constexpr std::int32_t kIndexerHeads    = 4;
inline constexpr std::int32_t kIndexerHeadDim  = 128;
inline constexpr std::int32_t kIndexerTopK     = 2048;
inline constexpr std::int32_t kIndexerKwRows   = kIndexerHeadDim + kIndexerHeads;  // 132
inline constexpr std::int32_t kIndexerQRows    = kIndexerHeads * kIndexerHeadDim;  // 512

// -----------------------------------------------------------------------------
// Dense FFN & Shortcut Latent Mixture of Experts.
// -----------------------------------------------------------------------------
inline constexpr std::int32_t kDenseFfnInter  = 12288;
inline constexpr std::int32_t kExperts        = 512;
inline constexpr std::int32_t kTopK           = 10;
inline constexpr std::int32_t kExpertLatent   = 768;
inline constexpr std::int32_t kExpertInter    = 4096;
inline constexpr std::int32_t kSharedInter    = 4096;
inline constexpr float kRoutedScale           = 3.16f;

// -----------------------------------------------------------------------------
// Built-in 3-token MTP speculative drafter + optional EAGLE-3 trunk feature fusion.
// -----------------------------------------------------------------------------
inline constexpr std::int32_t kMtpLayers  = 1;
inline constexpr std::int32_t kMtpDepth   = 3;
inline constexpr std::int32_t kEagle3Taps = 3;
// Entry block indices where post-WideRes + attention_norm hidden states (ws.norm_a) are tapped.
inline constexpr std::array<std::int32_t, kEagle3Taps> kEagle3TapLayers = {12, 26, 39};

// -----------------------------------------------------------------------------
// Pixtral Vision Encoder (30-layer ViT, 2D RoPE, 2x2 patch merger).
// -----------------------------------------------------------------------------
inline constexpr std::int32_t kVisionHidden       = 2048;
inline constexpr std::int32_t kVisionInter        = 6144;
inline constexpr std::int32_t kVisionLayers       = 30;
inline constexpr std::int32_t kVisionHeads        = 16;
inline constexpr std::int32_t kVisionHeadDim      = kVisionHidden / kVisionHeads;  // 128
inline constexpr std::int32_t kVisionPatchSize    = 14;
inline constexpr std::int32_t kVisionSpatialMerge = 2;
inline constexpr std::int32_t kVisionMaxImageSize = 1540;
inline constexpr std::int32_t kVisionPatchDim     = 3 * kVisionPatchSize * kVisionPatchSize;  // 588
inline constexpr std::int32_t kVisionMergeDim     = kVisionHidden * kVisionSpatialMerge * kVisionSpatialMerge;  // 8192
inline constexpr float kVisionRopeTheta           = 10000.0f;

// -----------------------------------------------------------------------------
// Tekken v15 Special Token IDs (verified from tekken.json).
// -----------------------------------------------------------------------------
inline constexpr std::int32_t kTokUnk                = 0;
inline constexpr std::int32_t kTokBos                = 1;   // <s>
inline constexpr std::int32_t kTokEos                = 2;   // </s>
inline constexpr std::int32_t kEosToken              = kTokEos;
inline constexpr std::int32_t kTokBeginInst          = 3;   // [INST]
inline constexpr std::int32_t kTokEndInst            = 4;   // [/INST]
inline constexpr std::int32_t kTokBeginTools         = 5;   // [AVAILABLE_TOOLS]
inline constexpr std::int32_t kTokEndTools           = 6;   // [/AVAILABLE_TOOLS]
inline constexpr std::int32_t kTokBeginToolResults   = 7;   // [TOOL_RESULTS]
inline constexpr std::int32_t kTokEndToolResults     = 8;   // [/TOOL_RESULTS]
inline constexpr std::int32_t kTokToolCalls          = 9;   // [TOOL_CALLS]
inline constexpr std::int32_t kTokImg                = 10;  // [IMG]
inline constexpr std::int32_t kTokPad                = 11;  // <pad>
inline constexpr std::int32_t kTokImgBreak           = 12;  // [IMG_BREAK]
inline constexpr std::int32_t kTokImgEnd             = 13;  // [IMG_END]
inline constexpr std::int32_t kTokBeginSystem        = 17;  // [SYSTEM_PROMPT]
inline constexpr std::int32_t kTokEndSystem          = 18;  // [/SYSTEM_PROMPT]
inline constexpr std::int32_t kTokArgs               = 32;  // [ARGS]
inline constexpr std::int32_t kTokCallId             = 33;  // [CALL_ID]
inline constexpr std::int32_t kTokBeginThink         = 34;  // [THINK]
inline constexpr std::int32_t kTokEndThink           = 35;  // [/THINK]
inline constexpr std::int32_t kTokBeginModelSettings = 36;  // [MODEL_SETTINGS]
inline constexpr std::int32_t kTokEndModelSettings   = 37;  // [/MODEL_SETTINGS]

// Decode/verify step widths captured as CUDA graphs (anchor + up to 7 drafts = 8 tokens;
// MTP uses width 4 = anchor + 3 drafts, prompt lookup uses up to 8 or 16).
inline constexpr std::int32_t kMaxStepTokens = 8;
inline constexpr std::int32_t kMaxGraphWidth = 8;

}  // namespace chonkengine::dims
