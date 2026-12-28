#pragma once

// Activation buffers and kernel scratch for one forward step of up to `max_tokens` tokens.
#include "core/arena.h"
#include "core/model_dims.h"
#include "kernels/dsa/dsa.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace chonkengine::model {

struct WorkspaceOptions {
    std::int32_t max_tokens        = 2048;
    std::int32_t logit_rows        = 32;
    std::int32_t max_context       = 1048576;
    std::int32_t tp_size           = 1;
    std::int32_t max_running       = 32;
    std::int32_t max_decode_tokens = 32;
    bool has_eagle3_fusion         = false;
};

struct Workspace {
    WorkspaceOptions options;

    // Device inputs.
    std::int32_t* tokens           = nullptr;  // [max_tokens + 4]
    std::int32_t* positions        = nullptr;  // [max_tokens + 4]
    std::int32_t* vision_chunk_pos = nullptr;  // [max_tokens]
    std::uint32_t* seq             = nullptr;  // [4]

    // 3-stream Wide Residual & normalized activations.
    __nv_bfloat16* X        = nullptr;  // [T][3][3072]
    __nv_bfloat16* norm_a   = nullptr;  // [T][3072] (mixer / FFN input)
    std::uint8_t* norm_a_q  = nullptr;  // [T][3072] fused pre-quantized MXFP8 E4M3FN
    std::uint8_t* norm_a_s  = nullptr;  // [T][96]   fused pre-quantized MXFP8 UE8M0
    __nv_bfloat16* norm_b   = nullptr;  // [T][3072] (shortcut MoE input)
    __nv_bfloat16* out_a   = nullptr;  // [T][3072] (mixer / dense / shared output)
    __nv_bfloat16* out_b   = nullptr;  // [T][3072] (routed MoE output)
    __nv_bfloat16* ar_pack = nullptr;  // [T][3840] (packed mixer[3072] + y_lat[768] AllReduce dst)
    __nv_bfloat16* hidden  = nullptr;  // [T][3072] (post-final-norm trunk hidden state)

    // GDP scratch (aliases DSA scratch).
    __nv_bfloat16* gdp_qkv_gate   = nullptr;  // [T][18432 / tp]
    float* gdp_decay_beta         = nullptr;  // [T][96 / tp]
    __nv_bfloat16* gdp_conv_out   = nullptr;  // [T][16896 / tp]
    float* gdp_g                  = nullptr;  // [T][24 / tp]
    float* gdp_beta               = nullptr;  // [T][72 / tp]
    __nv_bfloat16* gdp_core       = nullptr;  // [T][1536 / tp]
    __nv_bfloat16* gdp_normed     = nullptr;  // [T][1536 / tp]

    // DSA scratch.
    __nv_bfloat16* dsa_qkv        = nullptr;  // [T][4096 / tp + 512]
    __nv_bfloat16* dsa_attn_out   = nullptr;  // [T][4096 / tp]
    __nv_bfloat16* idx_q_in       = nullptr;  // [T][3072]
    __nv_bfloat16* idx_q          = nullptr;  // [T][512]
    __nv_bfloat16* idx_kw         = nullptr;  // [T][132]
    std::uint8_t* idx_q_fp8       = nullptr;  // [T][512]
    float* idx_w_eff              = nullptr;  // [T][4]
    std::int32_t* dsa_selected    = nullptr;  // [T][2048]
    std::int32_t* dsa_counts      = nullptr;  // [T]

    // Dense FFN & Shortcut Latent MoE scratch.
    __nv_bfloat16* ffn_h          = nullptr;  // [T][12288 / tp] (shared with shared_h)
    float* router                 = nullptr;  // [T][512]
    __nv_bfloat16* h_lat          = nullptr;  // [T][768]
    __nv_bfloat16* y_lat          = nullptr;  // [T][768]
    __nv_bfloat16* y_lat_norm     = nullptr;  // [T][768]
    kernels::MoeDecodeWorkspace moe_decode{};
    kernels::MoePrefillWorkspace moe_prefill{};

    // Built-in 3-token MTP scratch.
    __nv_bfloat16* mtp_emb        = nullptr;  // [T][3072]
    __nv_bfloat16* mtp_in         = nullptr;  // [T][6144 / tp]
    __nv_bfloat16* mtp_res        = nullptr;  // [T][3072]
    __nv_bfloat16* mtp_hid        = nullptr;  // [T][3072]

    // Optional EAGLE-3 trunk feature fusion scratch (null & 0 VRAM when disabled).
    std::array<__nv_bfloat16*, dims::kEagle3Taps> eagle_taps{};  // 3 x [T][3072]
    __nv_bfloat16* eagle_cat        = nullptr;                   // [T][9216]
    __nv_bfloat16* mtp_fused_hidden = nullptr;                   // [T][3072]

    // Trunk hidden states feeding MTP: fused when EAGLE-3 is active, else raw post-final-norm hidden.
    [[nodiscard]] __nv_bfloat16* mtp_trunk_hidden() noexcept {
        return mtp_fused_hidden ? mtp_fused_hidden : hidden;
    }
    [[nodiscard]] const __nv_bfloat16* mtp_trunk_hidden() const noexcept {
        return mtp_fused_hidden ? mtp_fused_hidden : hidden;
    }

    // Head & sampling: [logit_rows * 128 entries | logit_rows LocalTopKStats] = logit_rows * 129.
    float* logits                       = nullptr;  // [logit_rows][262144 / tp]
    kernels::LocalTopKEntry* local_topk = nullptr;  // [max_decode_tokens * (kSamplerCandidateCap + 1)]
    kernels::LocalTopKEntry* peer_topk  = nullptr;  // [max_decode_tokens * (kSamplerCandidateCap + 1)]

    // Kernel workspaces.
    void* linear_ws = nullptr; std::size_t linear_ws_bytes = 0;
    void* score_ws  = nullptr; std::size_t score_ws_bytes  = 0;
    void* attn_ws   = nullptr; std::size_t attn_ws_bytes   = 0;
    void* sample_ws = nullptr; std::size_t sample_ws_bytes = 0;
    void* accept_ws = nullptr; std::size_t accept_ws_bytes = 0;
};

class WorkspaceBuffer {
public:
    static std::size_t device_bytes(const WorkspaceOptions& options);
    explicit WorkspaceBuffer(const WorkspaceOptions& options);
    ~WorkspaceBuffer();
    WorkspaceBuffer(const WorkspaceBuffer&)            = delete;
    WorkspaceBuffer& operator=(const WorkspaceBuffer&) = delete;

    [[nodiscard]] Workspace& get() noexcept { return ws_; }
    [[nodiscard]] const Workspace& get() const noexcept { return ws_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return buffer_.bytes; }

private:
    DeviceBuffer buffer_;
    Workspace ws_;
    cudaStream_t moe_hot_stream_ = nullptr;
    cudaEvent_t moe_ev_fork_     = nullptr;
    cudaEvent_t moe_ev_join_     = nullptr;
};

// Dedicated device buffer holding the live residual and inputs of one paused block-sliced
// prefill chunk, kept strictly separate from decode `Workspace` so interleaved decode steps
// never overwrite paused prefill activations (~18.9 MiB @ T=1024, ~37.7 MiB @ T=2048).
struct PrefillSliceOptions {
    std::int32_t max_tokens = 2048;
    bool has_eagle3_fusion  = false;
};

struct PrefillSliceState {
    PrefillSliceOptions options{};
    std::int32_t* tokens    = nullptr;  // [max_tokens + 4] I32
    std::int32_t* positions = nullptr;  // [max_tokens + 4] I32
    __nv_bfloat16* X        = nullptr;  // [max_tokens][3][3072] BF16 (18.432 KB/tok)
    std::array<__nv_bfloat16*, dims::kEagle3Taps> eagle_taps{};  // 3 x [max_tokens][3072] BF16
};

class PrefillSliceBuffer {
public:
    static std::size_t device_bytes(const PrefillSliceOptions& options);
    explicit PrefillSliceBuffer(const PrefillSliceOptions& options);
    ~PrefillSliceBuffer() = default;
    PrefillSliceBuffer(const PrefillSliceBuffer&)            = delete;
    PrefillSliceBuffer& operator=(const PrefillSliceBuffer&) = delete;

    [[nodiscard]] PrefillSliceState& get() noexcept { return state_; }
    [[nodiscard]] const PrefillSliceState& get() const noexcept { return state_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return buffer_.bytes; }

private:
    DeviceBuffer buffer_;
    PrefillSliceState state_{};
};

}  // namespace chonkengine::model
