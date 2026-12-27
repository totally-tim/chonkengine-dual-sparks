#include "model/workspace.h"

#include "core/device.h"
#include "kernels/gdp/gdp.h"
#include "kernels/head/sampling_workspace.h"

#include <algorithm>

namespace chonkengine::model {
namespace {

using namespace chonkengine::dims;
namespace k = chonkengine::kernels;

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

struct WsBump {
    std::uint8_t* base = nullptr;
    std::size_t off    = 0;

    void* take(std::size_t bytes) {
        off = align256(off);
        void* p = base ? base + off : nullptr;
        off += bytes;
        return p;
    }

    template <class T>
    T* alloc(std::size_t count) {
        return static_cast<T*>(take(count * sizeof(T)));
    }
};

std::size_t bind_workspace(const WorkspaceOptions& opt, void* memory, Workspace& ws) {
    const std::int32_t T   = opt.max_tokens;
    const std::int32_t tp  = opt.tp_size;
    const std::int32_t l_r = std::max(opt.logit_rows, opt.max_decode_tokens);

    ws.options = opt;
    WsBump b{static_cast<std::uint8_t*>(memory), 0};

    ws.tokens           = b.alloc<std::int32_t>(T + 4);
    ws.positions        = b.alloc<std::int32_t>(T + 4);
    ws.vision_chunk_pos = b.alloc<std::int32_t>(T);
    ws.seq              = b.alloc<std::uint32_t>(4);

    ws.X        = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kStreams * kHidden);
    ws.norm_a   = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kHidden);
    ws.norm_a_q = b.alloc<std::uint8_t>(static_cast<std::size_t>(T) * kHidden);
    ws.norm_a_s = b.alloc<std::uint8_t>(static_cast<std::size_t>(T) * (kHidden >> 5));
    ws.norm_b   = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kHidden);
    ws.out_a   = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kHidden);
    ws.out_b   = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kHidden);
    ws.ar_pack = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * (kHidden + kExpertLatent));
    ws.hidden  = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kHidden);

    // Mixer union: GDP scratch and DSA scratch share the same starting offset.
    const std::size_t mixer_start = align256(b.off);
    b.off = mixer_start;
    ws.gdp_qkv_gate   = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * (kGdpQkvGateRows / tp));
    ws.gdp_decay_beta = b.alloc<float>(static_cast<std::size_t>(T) * (kGdpDecayBetaRows / tp));
    ws.gdp_conv_out   = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * (kGdpConvChannels / tp));
    ws.gdp_g          = b.alloc<float>(static_cast<std::size_t>(T) * (kGdpValueHeads / tp));
    ws.gdp_beta       = b.alloc<float>(static_cast<std::size_t>(T) * (kGdpValueHeads * kGdpHouseholder / tp));
    ws.gdp_core       = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * (kGdpOutDim / tp));
    ws.gdp_normed     = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * (kGdpOutDim / tp));
    const std::size_t gdp_end = b.off;

    b.off = mixer_start;
    ws.dsa_qkv      = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * (kDsaAttnOut / tp + 2 * kDsaKvDim));
    ws.dsa_attn_out = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * (kDsaAttnOut / tp));
    ws.idx_q_in     = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kHidden);
    ws.idx_q        = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kIndexerQRows);
    ws.idx_kw       = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kIndexerKwRows);
    ws.idx_q_fp8    = b.alloc<std::uint8_t>(static_cast<std::size_t>(T) * kIndexerQRows);
    ws.idx_w_eff    = b.alloc<float>(static_cast<std::size_t>(T) * kIndexerHeads);
    ws.dsa_selected = b.alloc<std::int32_t>(static_cast<std::size_t>(T) * kIndexerTopK);
    ws.dsa_counts   = b.alloc<std::int32_t>(T);
    const std::size_t dsa_end = b.off;

    b.off = std::max(gdp_end, dsa_end);

    // FFN / MoE.
    ws.ffn_h      = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * (kDenseFfnInter / tp));
    ws.router     = b.alloc<float>(static_cast<std::size_t>(T) * kExperts);
    ws.h_lat      = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kExpertLatent);
    ws.y_lat      = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kExpertLatent);
    ws.y_lat_norm = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kExpertLatent);

    const std::size_t md_bytes = k::moe_decode_workspace_bytes(k::kMoeDecodeMaxTokens, tp);
    void* md_base = b.take(md_bytes);
    if (md_base) ws.moe_decode = k::make_moe_decode_workspace(md_base, k::kMoeDecodeMaxTokens, tp);

    const std::size_t mp_bytes = k::moe_prefill_workspace_bytes(T, tp);
    void* mp_base = b.take(mp_bytes);
    if (mp_base) ws.moe_prefill = k::make_moe_prefill_workspace(mp_base, T, tp);

    // MTP.
    ws.mtp_emb = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kHidden);
    ws.mtp_in  = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * ((2 * kHidden) / tp));
    ws.mtp_res = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kHidden);
    ws.mtp_hid = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kHidden);

    if (opt.has_eagle3_fusion) {
        for (int i = 0; i < kEagle3Taps; ++i) {
            ws.eagle_taps[static_cast<std::size_t>(i)] =
                b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kHidden);
        }
        ws.eagle_cat =
            b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * (kEagle3Taps * kHidden));
        ws.mtp_fused_hidden = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kHidden);
    }

    // Head & Top-K: sized for target K=128 + 1 trailing LocalTopKStats slot per row (129 * 8 B).
    const std::size_t topk_elems =
        static_cast<std::size_t>(l_r) * static_cast<std::size_t>(k::kSamplerCandidateCap + 1);
    ws.logits     = b.alloc<float>(static_cast<std::size_t>(l_r) * (kVocab / tp));
    ws.local_topk = b.alloc<k::LocalTopKEntry>(topk_elems);
    ws.peer_topk  = b.alloc<k::LocalTopKEntry>(topk_elems);

    // Scratch pools (linear_ws covers MXFP8 act quant, cuBLASLt 32 MiB + ClampedRelu2 FP32, and
    // screened Q6Split lm_head up to 32 tokens even when T <= 32 sets bf_ws == 0).
    const std::size_t max_k = std::max<std::size_t>(
        static_cast<std::size_t>(kDenseFfnInter / tp),
        opt.has_eagle3_fusion ? static_cast<std::size_t>(kEagle3Taps * kHidden) : 0u);
    const std::size_t mx_ws = k::linear_mxfp8_workspace_bytes(static_cast<std::int32_t>(max_k), T);
    const std::size_t bf_ws = k::linear_bf16_workspace_bytes(kDenseFfnInter / tp, kHidden,
                                                             k::LinearEpilogue::ClampedRelu2, T);
    const std::size_t q6_screen_ws = k::linear_q6_split_screened_workspace_bytes(
        kVocab / tp, std::min<std::int32_t>(l_r, 32));
    const std::size_t gdp_wy16_ws =
        k::linear_mxfp8_workspace_bytes(kGdpOutDim / tp, std::min<std::int32_t>(T, 32)) +
        k::gdp_record_wy16_workspace_bytes(tp);
    ws.linear_ws_bytes = std::max({mx_ws, bf_ws, q6_screen_ws, gdp_wy16_ws});
    ws.linear_ws       = b.take(ws.linear_ws_bytes);

    ws.score_ws_bytes = k::dsa_indexer_workspace_bytes(T, opt.max_context);
    ws.score_ws       = b.take(ws.score_ws_bytes);

    ws.attn_ws_bytes  = k::dsa_attention_workspace_bytes(T, tp);
    ws.attn_ws        = b.take(ws.attn_ws_bytes);

    ws.sample_ws_bytes =
        k::sampling_workspace_bytes(kVocab, std::min<std::int32_t>(l_r, k::kSamplerMaxColumns));
    ws.sample_ws       = b.take(ws.sample_ws_bytes);

    ws.accept_ws_bytes = k::speculative_accept_workspace_bytes(kVocab, 15);
    ws.accept_ws       = b.take(ws.accept_ws_bytes);

    return align256(b.off);
}

}  // namespace

std::size_t WorkspaceBuffer::device_bytes(const WorkspaceOptions& options) {
    Workspace dummy;
    return bind_workspace(options, nullptr, dummy);
}

WorkspaceBuffer::WorkspaceBuffer(const WorkspaceOptions& options) {
    const std::size_t bytes = device_bytes(options);
    buffer_                 = DeviceBuffer(bytes);
    CUDA_CHECK(cudaMemset(buffer_.p, 0, bytes));
    (void)bind_workspace(options, buffer_.p, ws_);
    try {
        CUDA_CHECK(cudaStreamCreateWithFlags(&moe_hot_stream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&moe_ev_fork_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&moe_ev_join_, cudaEventDisableTiming));
    } catch (...) {
        if (moe_ev_join_) { cudaEventDestroy(moe_ev_join_); moe_ev_join_ = nullptr; }
        if (moe_ev_fork_) { cudaEventDestroy(moe_ev_fork_); moe_ev_fork_ = nullptr; }
        if (moe_hot_stream_) { cudaStreamDestroy(moe_hot_stream_); moe_hot_stream_ = nullptr; }
        throw;
    }
    ws_.moe_decode.hot_stream = moe_hot_stream_;
    ws_.moe_decode.ev_fork    = moe_ev_fork_;
    ws_.moe_decode.ev_join    = moe_ev_join_;
}

WorkspaceBuffer::~WorkspaceBuffer() {
    if (moe_ev_join_) cudaEventDestroy(moe_ev_join_);
    if (moe_ev_fork_) cudaEventDestroy(moe_ev_fork_);
    if (moe_hot_stream_) cudaStreamDestroy(moe_hot_stream_);
}

namespace {

std::size_t bind_prefill_slice(const PrefillSliceOptions& opt, void* memory,
                               PrefillSliceState& st) {
    const std::int32_t T = std::max<std::int32_t>(1, opt.max_tokens);
    st                   = PrefillSliceState{};
    st.options           = opt;
    WsBump b{static_cast<std::uint8_t*>(memory), 0};

    st.tokens    = b.alloc<std::int32_t>(static_cast<std::size_t>(T) + 4u);
    st.positions = b.alloc<std::int32_t>(static_cast<std::size_t>(T) + 4u);
    st.X         = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kStreams * kHidden);
    if (opt.has_eagle3_fusion) {
        for (int i = 0; i < kEagle3Taps; ++i) {
            st.eagle_taps[static_cast<std::size_t>(i)] =
                b.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * kHidden);
        }
    }
    return align256(b.off);
}

}  // namespace

std::size_t PrefillSliceBuffer::device_bytes(const PrefillSliceOptions& options) {
    PrefillSliceState dummy{};
    return bind_prefill_slice(options, nullptr, dummy);
}

PrefillSliceBuffer::PrefillSliceBuffer(const PrefillSliceOptions& options) {
    const std::size_t bytes = device_bytes(options);
    buffer_                 = DeviceBuffer(bytes);
    CUDA_CHECK(cudaMemset(buffer_.p, 0, bytes));
    (void)bind_prefill_slice(options, buffer_.p, state_);
}

}  // namespace chonkengine::model
