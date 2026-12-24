#include "model/batch_step_runner.h"

#include "comm/allreduce_kernels.cuh"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dsa/dsa.h"
#include "kernels/dsa/dsa_plan.h"
#include "kernels/gdp/gdp.h"
#include "kernels/head/head.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace chonkengine::model {
namespace {

using namespace chonkengine::dims;
namespace k = chonkengine::kernels;

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

bool parse_env_bool(const char* name, bool default_val) noexcept {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return default_val;
    const std::string_view v(raw);
    if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF") return false;
    if (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON") return true;
    return default_val;
}

k::SpecTreeMode parse_spec_tree_mode(const char* name) noexcept {
    // Default Off: live Dual Sparks A/B showed linear 2-graph beats M=6/7 tree on stock MTP
    // (129.6 vs 119.8 tok/s bench.py, 119.0 vs 116.0 tok/s @ 215K, 40.95 vs 40.67 GiB free)
    // because M=6/7 bypasses T<=4 screened hi3 lm_head; opt-in via CHONKENGINE_SPEC_TREE=auto|1
    // for strong fine-tuned EAGLE-3 drafters.
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return k::SpecTreeMode::Off;
    const std::string_view v(raw);
    if (v == "0" || v == "off" || v == "OFF" || v == "false" || v == "FALSE") {
        return k::SpecTreeMode::Off;
    }
    if (v == "1" || v == "all" || v == "ALL" || v == "on" || v == "ON" || v == "true" ||
        v == "TRUE") {
        return k::SpecTreeMode::All;
    }
    if (v == "auto" || v == "AUTO") {
        return k::SpecTreeMode::Auto;
    }
    return k::SpecTreeMode::Off;
}

const char* spec_tree_mode_name(k::SpecTreeMode m) noexcept {
    switch (m) {
        case k::SpecTreeMode::Off:  return "off";
        case k::SpecTreeMode::Auto: return "auto";
        case k::SpecTreeMode::All:  return "all";
    }
    return "auto";
}

struct Bump {
    uint8_t* base      = nullptr;
    std::size_t offset = 0;
    template <class T>
    T* alloc(std::size_t n) {
        offset = align256(offset);
        T* p   = base ? reinterpret_cast<T*>(base + offset) : nullptr;
        offset += n * sizeof(T);
        return p;
    }
};

}  // namespace

BatchStepRunner::BatchStepRunner(ModelRuntime& rt, bool use_graphs)
    : rt_(rt),
      use_graphs_(use_graphs),
      // Default OFF: measured 2-graph beats static padded 1-graph (+4.5 tok/s 4K, +5.9 tok/s 215K,
      // +10.6 tok/s 512K) because 2-graph refreshes only `commit` MTP rows instead of `W` padded rows.
      fused_verify_draft_(parse_env_bool("CHONKENGINE_FUSED_VERIFY_DRAFT", false)),
      spec_tree_mode_(parse_spec_tree_mode("CHONKENGINE_SPEC_TREE")),
      max_running_(rt.state().max_running()) {
    if (max_running_ < 1 || max_running_ > kMaxBatchSeqs) {
        throw std::invalid_argument("BatchStepRunner: max_running must be in [1, 32]");
    }
    if (rt_.tp_size() > 1 && rt_.comm() != nullptr) {
        // Keep Rank 0 and Rank 1 strictly synchronized on fused graph and spec tree selection
        // even if env vars are set only on Rank 0.
        std::uint8_t flags[2] = {
            static_cast<std::uint8_t>(fused_verify_draft_ ? 1u : 0u),
            static_cast<std::uint8_t>(spec_tree_mode_),
        };
        if (rt_.tp_rank() == 0) {
            rt_.comm()->send_control(flags, sizeof(flags));
        } else {
            rt_.comm()->recv_control(flags, sizeof(flags));
            fused_verify_draft_ = (flags[0] != 0u);
            spec_tree_mode_     = static_cast<k::SpecTreeMode>(flags[1]);
        }
    }
    if (rt_.tp_rank() == 0 && rt_.has_mtp()) {
        spdlog::info("BatchStepRunner: fused B=1 verify+MTP graph {}, spec tree {}",
                     fused_verify_draft_ ? "ON" : "OFF", spec_tree_mode_name(spec_tree_mode_));
    }

    const int32_t max_pages = rt_.state().max_pages_per_seq();

    // Layout device buffers for graphed step I/O + per-slot penalties + MTP hidden/dists.
    auto layout_dev = [&](Bump& b) {
        in_dev_                 = b.alloc<BatchStepInDev>(1);
        out_dev_                = b.alloc<BatchStepOutDev>(1);
        tree_in_dev_            = b.alloc<TreeStepInDev>(1);
        tree_commit_dev_        = b.alloc<k::SpecTreeCommit>(1);
        seq_cfgs_dev_           = b.alloc<k::SamplingConfig>(kMaxBatchSeqs);
        row_cfgs_dev_           = b.alloc<k::SamplingConfig>(kMaxBatchTokens);
        batch_block_tables_dev_ = b.alloc<int32_t>(
            static_cast<std::size_t>(kMaxBatchSeqs) * static_cast<std::size_t>(max_pages));
        slot_token_counts_dev_ = b.alloc<int32_t>(
            static_cast<std::size_t>(max_running_) * static_cast<std::size_t>(kVocab));
        slot_mtp_dists_dev_ = b.alloc<k::DraftDistribution>(
            static_cast<std::size_t>(max_running_) * static_cast<std::size_t>(kMtpDrafts));
        slot_tree_dists_dev_ = b.alloc<k::DraftDistribution>(
            static_cast<std::size_t>(max_running_) * static_cast<std::size_t>(k::kSpecTreeMaxNodes));
        slot_mtp_hidden_dev_ = b.alloc<__nv_bfloat16>(
            static_cast<std::size_t>(max_running_) * kStepMaxTokens * kHidden);
    };

    Bump sz;
    layout_dev(sz);
    dev_buf_ = DeviceBuffer(align256(sz.offset));
    CUDA_CHECK(cudaMemset(dev_buf_.p, 0, dev_buf_.bytes));
    Bump bd{static_cast<uint8_t*>(dev_buf_.p), 0};
    layout_dev(bd);

    // Layout CUDA-graphed + batched MTP drafting scratch.
    auto layout_mtp = [&](Bump& b) {
        const std::size_t max_mtp_rows = static_cast<std::size_t>(kMaxBatchSeqs) * kStepMaxTokens;
        mtp_in_dev_         = b.alloc<MtpStepInDev>(1);
        mtp_tail_in_dev_    = b.alloc<MtpTreeTailInDev>(1);
        mtp_batch_in_dev_   = b.alloc<MtpBatchInDev>(1);
        mtp_btable_dev_     = b.alloc<int32_t>(static_cast<std::size_t>(kMaxBatchSeqs) * max_pages);
        mtp_commit_h_dev_   = b.alloc<__nv_bfloat16>(max_mtp_rows * kHidden);
        mtp_prev_h_dev_     = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(kMaxBatchSeqs) * kHidden);
        mtp_cfg_dev_        = b.alloc<k::SamplingConfig>(kMaxBatchSeqs);
        mtp_drafts_dev_     = b.alloc<int32_t>(static_cast<std::size_t>(kMtpDrafts) * kMaxBatchSeqs);
        mtp_tmp_dists_dev_  = b.alloc<k::DraftDistribution>(static_cast<std::size_t>(kMtpDrafts) * kMaxBatchSeqs);
        mtp_tail_toks_dev_  = b.alloc<int32_t>(6);
        mtp_tail_dists_dev_ = b.alloc<k::DraftDistribution>(4);
        mtp_local_topk_dev_ = b.alloc<k::LocalTopKEntry>(static_cast<std::size_t>(kMaxBatchSeqs) * k::kDraftSupport);
        mtp_peer_topk_dev_  = b.alloc<k::LocalTopKEntry>(static_cast<std::size_t>(kMaxBatchSeqs) * k::kDraftSupport);
        mtp_toks_dev_       = b.alloc<int32_t>(kStepMaxTokens);
    };
    Bump msz;
    layout_mtp(msz);
    mtp_scratch_dev_ = DeviceBuffer(align256(msz.offset));
    CUDA_CHECK(cudaMemset(mtp_scratch_dev_.p, 0, mtp_scratch_dev_.bytes));
    Bump mbd{static_cast<uint8_t*>(mtp_scratch_dev_.p), 0};
    layout_mtp(mbd);

    const std::size_t off_mtp_out       = align256(sizeof(MtpStepInDev));
    const std::size_t off_mtp_p0_out    = off_mtp_out + align256(sizeof(MtpStepOutDev));
    const std::size_t off_mtp_tail_in   = off_mtp_p0_out + align256(sizeof(MtpPass0OutDev));
    const std::size_t off_mtp_tail_out  = off_mtp_tail_in + align256(sizeof(MtpTreeTailInDev));
    const std::size_t off_mtp_batch_in  = off_mtp_tail_out + align256(sizeof(MtpTreeTailOutDev));
    const std::size_t off_mtp_batch_out = off_mtp_batch_in + align256(sizeof(MtpBatchInDev));
    const std::size_t off_fused_timing  = off_mtp_batch_out + align256(sizeof(MtpBatchOutDev));
    const std::size_t mtp_host_bytes    = off_fused_timing + align256(sizeof(FusedStepTimingDev));
    mtp_host_io_                        = MappedHostBuffer(mtp_host_bytes);
    auto* mhp                           = static_cast<uint8_t*>(mtp_host_io_.data());
    auto* mdp                           = static_cast<uint8_t*>(mtp_host_io_.device_ptr());
    mtp_in_host_                        = reinterpret_cast<MtpStepInDev*>(mhp);
    mtp_out_host_                       = reinterpret_cast<MtpStepOutDev*>(mhp + off_mtp_out);
    mtp_in_mapped_                      = reinterpret_cast<const MtpStepInDev*>(mdp);
    mtp_out_mapped_                     = reinterpret_cast<MtpStepOutDev*>(mdp + off_mtp_out);
    mtp_pass0_out_host_                 = reinterpret_cast<MtpPass0OutDev*>(mhp + off_mtp_p0_out);
    mtp_pass0_out_mapped_               = reinterpret_cast<MtpPass0OutDev*>(mdp + off_mtp_p0_out);
    mtp_tail_in_host_                   = reinterpret_cast<MtpTreeTailInDev*>(mhp + off_mtp_tail_in);
    mtp_tail_in_mapped_                 = reinterpret_cast<const MtpTreeTailInDev*>(mdp + off_mtp_tail_in);
    mtp_tail_out_host_                  = reinterpret_cast<MtpTreeTailOutDev*>(mhp + off_mtp_tail_out);
    mtp_tail_out_mapped_                = reinterpret_cast<MtpTreeTailOutDev*>(mdp + off_mtp_tail_out);
    mtp_batch_in_host_                  = reinterpret_cast<MtpBatchInDev*>(mhp + off_mtp_batch_in);
    mtp_batch_out_host_                 = reinterpret_cast<MtpBatchOutDev*>(mhp + off_mtp_batch_out);
    mtp_batch_in_mapped_                = reinterpret_cast<const MtpBatchInDev*>(mdp + off_mtp_batch_in);
    mtp_batch_out_mapped_               = reinterpret_cast<MtpBatchOutDev*>(mdp + off_mtp_batch_out);
    fused_timing_host_                  = reinterpret_cast<FusedStepTimingDev*>(mhp + off_fused_timing);
    fused_timing_mapped_                = reinterpret_cast<FusedStepTimingDev*>(mdp + off_fused_timing);
    std::memset(mhp, 0, mtp_host_bytes);

    // Mapped host I/O buffer (zero-copy read/write inside CUDA graphs).
    const std::size_t off_out_host = align256(sizeof(BatchStepInDev));
    const std::size_t off_tree_in  = off_out_host + align256(sizeof(BatchStepOutDev));
    const std::size_t host_bytes   = off_tree_in + align256(sizeof(TreeStepInDev));
    host_io_                       = MappedHostBuffer(host_bytes);
    auto* hp                       = static_cast<uint8_t*>(host_io_.data());
    auto* dp                       = static_cast<uint8_t*>(host_io_.device_ptr());
    in_host_                       = reinterpret_cast<BatchStepInDev*>(hp);
    out_host_                      = reinterpret_cast<BatchStepOutDev*>(hp + off_out_host);
    in_mapped_                     = reinterpret_cast<const BatchStepInDev*>(dp);
    out_mapped_                    = reinterpret_cast<BatchStepOutDev*>(dp + off_out_host);
    tree_in_host_                  = reinterpret_cast<TreeStepInDev*>(hp + off_tree_in);
    tree_in_mapped_                = reinterpret_cast<const TreeStepInDev*>(dp + off_tree_in);
    std::memset(hp, 0, host_bytes);

    // Structured output / tool_choice logit masks.
    const int32_t v_local = kVocab / rt_.tp_size();
    mask_words_           = static_cast<std::size_t>((v_local + 31) / 32);
    const std::size_t mb  = static_cast<std::size_t>(kMaxBatchTokens) * mask_words_ * sizeof(uint32_t);
    mask_dev_             = DeviceBuffer(mb);
    mask_stage_           = std::make_unique<PinnedHostBuffer>(mb);

    slot_mtp_drafts_.assign(static_cast<std::size_t>(max_running_), {});
    slot_mtp_count_.assign(static_cast<std::size_t>(max_running_), 0);
    slot_mtp_tree_.assign(static_cast<std::size_t>(max_running_), {});
    slot_has_tree_.assign(static_cast<std::size_t>(max_running_), 0u);
}

BatchStepRunner::~BatchStepRunner() {
    reset_graphs();
    CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
}

int32_t BatchStepRunner::select_batch_bucket(int32_t actual_b) noexcept {
    if (actual_b <= 1) return 1;
    if (actual_b <= 2) return 2;
    if (actual_b <= 4) return 4;
    if (actual_b <= 8) return 8;
    if (actual_b <= 16) return 16;
    return 32;
}

void BatchStepRunner::reset_slot(int32_t active_slot, std::span<const int32_t> prompt,
                                 std::span<const int32_t> generated, bool uses_penalties) {
    if (active_slot < 0 || active_slot >= max_running_) {
        throw std::out_of_range("BatchStepRunner::reset_slot: active_slot out of range");
    }
    slot_mtp_count_[static_cast<std::size_t>(active_slot)] = 0;
    slot_has_tree_[static_cast<std::size_t>(active_slot)]  = 0u;
    if (!uses_penalties) return;

    int32_t* counts = slot_token_counts_dev_ + static_cast<std::size_t>(active_slot) * kVocab;
    if (prompt.empty() && generated.empty()) {
        CUDA_CHECK(cudaMemsetAsync(counts, 0, static_cast<std::size_t>(kVocab) * sizeof(int32_t),
                                   rt_.stream()));
        return;
    }

    std::vector<int32_t> h_counts(static_cast<std::size_t>(kVocab), 0);
    for (int32_t id : prompt) {
        if (id >= 0 && id < kVocab) h_counts[static_cast<std::size_t>(id)] = k::kPromptSeen;
    }
    for (int32_t id : generated) {
        if (id >= 0 && id < kVocab) {
            const int32_t prev = h_counts[static_cast<std::size_t>(id)];
            const int32_t seen = prev & k::kPromptSeen;
            const int32_t gen  = (prev & ~k::kPromptSeen) + 1;
            h_counts[static_cast<std::size_t>(id)] = seen | gen;
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(counts, h_counts.data(),
                               static_cast<std::size_t>(kVocab) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt_.stream()));
}

void BatchStepRunner::note_slot_tokens(int32_t active_slot, std::span<const int32_t> tokens) {
    if (active_slot < 0 || active_slot >= max_running_ || tokens.empty()) return;
    int32_t* counts = slot_token_counts_dev_ + static_cast<std::size_t>(active_slot) * kVocab;
    const std::size_t n = std::min<std::size_t>(tokens.size(), kStepMaxTokens);
    CUDA_CHECK(cudaMemcpyAsync(mtp_toks_dev_, tokens.data(), n * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt_.stream()));
    k::increment_token_counts(mtp_toks_dev_, static_cast<int32_t>(n), counts, rt_.stream());
}

std::span<const int32_t> BatchStepRunner::peek_slot_drafts(int32_t active_slot) const noexcept {
    if (active_slot < 0 || active_slot >= max_running_) return {};
    const int32_t c = slot_mtp_count_[static_cast<std::size_t>(active_slot)];
    return {slot_mtp_drafts_[static_cast<std::size_t>(active_slot)].data(),
            static_cast<std::size_t>(std::max(0, c))};
}

void BatchStepRunner::clear_slot_drafts(int32_t active_slot) noexcept {
    if (active_slot >= 0 && active_slot < max_running_) {
        slot_mtp_count_[static_cast<std::size_t>(active_slot)] = 0;
        slot_has_tree_[static_cast<std::size_t>(active_slot)]  = 0u;
    }
}

void BatchStepRunner::enqueue_mtp_graph(int32_t commit_count, int32_t depth, int32_t max_keys,
                                        cudaStream_t s) {
    auto& ws              = rt_.ws();
    auto& st              = rt_.state();
    auto& fwd             = rt_.forward();
    const int32_t v_local = rt_.weights().mtp_vocab_local();
    const int32_t v_off   = rt_.tp_rank() * v_local;

    step_mtp_prep(mtp_in_mapped_, mtp_in_dev_, slot_token_counts_dev_, st.block_tables_dev(),
                  st.max_pages_per_seq(), slot_mtp_hidden_dev_, mtp_btable_dev_, mtp_commit_h_dev_,
                  mtp_cfg_dev_, s);

    // Suppressed rows still append every committed KV and index K. No logits,
    // random draw or draft distribution are needed for a cache-only append.
    fwd.run_mtp_step(mtp_in_dev_->commit_toks, mtp_commit_h_dev_, mtp_in_dev_->pos0, commit_count,
                     mtp_btable_dev_, max_keys, /*batched=*/false, 1, commit_count, nullptr, 0, s,
                     /*cache_only=*/depth == 0, /*last_row_only=*/true);
    if (depth == 0) return;
    const __nv_bfloat16* last_h = ws.mtp_hid;
    fwd.mtp_lm_head(last_h, 1, ws.logits, s);
    if (depth > 1) {
        CUDA_CHECK(cudaMemcpyAsync(mtp_prev_h_dev_, last_h, kHidden * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, s));
    }
    // Both MTP sampling and verification consume only the winner on greedy
    // rows. Stochastic rows still need the full proposal or target support.
    k::head_verify_topk(ws.logits, 1, v_local, v_off, k::kDraftSupport, mtp_cfg_dev_,
                        mtp_local_topk_dev_, ws.sample_ws, ws.sample_ws_bytes, s, nullptr);
    const k::LocalTopKEntry* peer = nullptr;
    if (rt_.tp_size() == 2) {
        comm::launch_tp2_exchange_topk(
            s, rt_.comm()->device_handle(), /*slot=*/127u,
            reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
            reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), 1, k::kDraftSupport);
        peer = mtp_peer_topk_dev_;
    }
    step_mtp_sample_from_topk(mtp_local_topk_dev_, peer, 1, k::kDraftSupport, mtp_cfg_dev_,
                              &mtp_in_dev_->dpos[0], 0, &mtp_in_dev_->draw_ctr,
                              &mtp_drafts_dev_[0], &mtp_tmp_dists_dev_[0], s);

    // Depths 1..depth-1: fast 1-token autoregressive MTP steps inside the SAME CUDA graph!
    // Reuse d=0's sparse DSA top-2048 selection (patching newest local positions) to skip
    // redundant long-context indexer scans on autoregressive draft tokens.
    for (int32_t d = 1; d < depth; ++d) {
        fwd.run_mtp_step(&mtp_drafts_dev_[d - 1], mtp_prev_h_dev_, &mtp_in_dev_->dpos[d], 1,
                         mtp_btable_dev_, max_keys, /*batched=*/false, 1, 1, nullptr, 0, s,
                         /*cache_only=*/false, /*last_row_only=*/false,
                         /*reuse_selected_from_prev=*/true);
        fwd.mtp_lm_head(ws.mtp_hid, 1, ws.logits, s);
        if (d + 1 < depth) {
            CUDA_CHECK(cudaMemcpyAsync(mtp_prev_h_dev_, ws.mtp_hid, kHidden * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, s));
        }
        k::head_verify_topk(ws.logits, 1, v_local, v_off, k::kDraftSupport, mtp_cfg_dev_,
                            mtp_local_topk_dev_, ws.sample_ws, ws.sample_ws_bytes, s, nullptr);
        if (rt_.tp_size() == 2) {
            comm::launch_tp2_exchange_topk(
                s, rt_.comm()->device_handle(), /*slot=*/127u,
                reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), 1, k::kDraftSupport);
        }
        step_mtp_sample_from_topk(mtp_local_topk_dev_, peer, 1, k::kDraftSupport, mtp_cfg_dev_,
                                  &mtp_in_dev_->dpos[d], d, &mtp_in_dev_->draw_ctr,
                                  &mtp_drafts_dev_[d], &mtp_tmp_dists_dev_[d], s);
    }

    step_mtp_finish(mtp_drafts_dev_, mtp_tmp_dists_dev_, mtp_in_dev_, slot_mtp_dists_dev_,
                    mtp_out_mapped_, s);
}

DecodeGraphExecutable& BatchStepRunner::get_or_capture_mtp_graph(int32_t commit_count, int32_t depth,
                                                                 int32_t max_keys) {
    const MtpGraphKey key{commit_count, depth, max_keys};
    if (auto* hit = mtp_graphs_.find(key); hit != nullptr) return *hit;

    std::memset(mtp_in_host_, 0, sizeof(MtpStepInDev));
    mtp_in_host_->slot         = -1;
    mtp_in_host_->commit_count = commit_count;
    for (int32_t i = 0; i < kStepMaxTokens; ++i) mtp_in_host_->pos0[i] = -1;
    for (int32_t d = 0; d < kMtpDrafts; ++d) mtp_in_host_->dpos[d] = -1;

    if (mtp_graphs_.needs_eviction()) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        mtp_graphs_.evict_lru();
    }

    DecodeGraphDefinition def;
    def.capture(rt_.stream(), [&] { enqueue_mtp_graph(commit_count, depth, max_keys, rt_.stream()); });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(rt_.stream());
    return mtp_graphs_.insert(key, std::move(exec));
}

void BatchStepRunner::enqueue_mtp_pass0_graph(int32_t commit_count, int32_t max_keys,
                                              cudaStream_t s) {
    auto& ws              = rt_.ws();
    auto& st              = rt_.state();
    auto& fwd             = rt_.forward();
    const int32_t v_local = rt_.weights().mtp_vocab_local();
    const int32_t v_off   = rt_.tp_rank() * v_local;

    step_mtp_prep(mtp_in_mapped_, mtp_in_dev_, slot_token_counts_dev_, st.block_tables_dev(),
                  st.max_pages_per_seq(), slot_mtp_hidden_dev_, mtp_btable_dev_, mtp_commit_h_dev_,
                  mtp_cfg_dev_, s, /*cfg_copies=*/2);

    fwd.run_mtp_step(mtp_in_dev_->commit_toks, mtp_commit_h_dev_, mtp_in_dev_->pos0, commit_count,
                     mtp_btable_dev_, max_keys, /*batched=*/false, 1, commit_count, nullptr, 0, s,
                     /*cache_only=*/false, /*last_row_only=*/true);

    // Stage h_0 into both row 0 and row 1 of mtp_prev_h_dev_ so either linear tail (T=1) or
    // parallel tree Pass 1 (T=2: [a1, b1]) consumes it directly without extra copies.
    CUDA_CHECK(cudaMemcpyAsync(mtp_prev_h_dev_, ws.mtp_hid, kHidden * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(mtp_prev_h_dev_ + kHidden, ws.mtp_hid,
                               kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s));

    fwd.mtp_lm_head(ws.mtp_hid, 1, ws.logits, s);

    // Extract full top-K (even on greedy under CHONKENGINE_GB10) so top-2 probabilities are exact.
    auto* split_ws =
        (ws.sample_ws_bytes >= 64u * k::kDraftSupport * sizeof(unsigned long long))
            ? static_cast<unsigned long long*>(ws.sample_ws)
            : nullptr;
    k::head_local_topk(ws.logits, 1, v_local, v_off, k::kDraftSupport, mtp_cfg_dev_, nullptr,
                       mtp_local_topk_dev_, s, nullptr, split_ws);
    const k::LocalTopKEntry* peer = nullptr;
    if (rt_.tp_size() == 2) {
        comm::launch_tp2_exchange_topk(
            s, rt_.comm()->device_handle(), /*slot=*/127u,
            reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
            reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), 1, k::kDraftSupport);
        peer = mtp_peer_topk_dev_;
    }

    step_mtp_sample_top2_from_topk(
        mtp_local_topk_dev_, peer, k::kDraftSupport, mtp_cfg_dev_, &mtp_in_dev_->dpos[0],
        &mtp_in_dev_->draw_ctr, mtp_in_dev_, &mtp_drafts_dev_[0], &mtp_tmp_dists_dev_[0],
        slot_mtp_dists_dev_, slot_tree_dists_dev_, mtp_pass0_out_mapped_, s);
}

DecodeGraphExecutable& BatchStepRunner::get_or_capture_mtp_pass0_graph(int32_t commit_count,
                                                                       int32_t max_keys) {
    const MtpPass0GraphKey key{commit_count, max_keys};
    if (auto* hit = mtp_pass0_graphs_.find(key); hit != nullptr) return *hit;

    std::memset(mtp_in_host_, 0, sizeof(MtpStepInDev));
    mtp_in_host_->slot         = -1;
    mtp_in_host_->commit_count = commit_count;
    for (int32_t i = 0; i < kStepMaxTokens; ++i) mtp_in_host_->pos0[i] = -1;
    for (int32_t d = 0; d < kMtpDrafts; ++d) mtp_in_host_->dpos[d] = -1;

    if (mtp_pass0_graphs_.needs_eviction()) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        mtp_pass0_graphs_.evict_lru();
    }

    DecodeGraphDefinition def;
    def.capture(rt_.stream(),
                [&] { enqueue_mtp_pass0_graph(commit_count, max_keys, rt_.stream()); });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(rt_.stream());
    return mtp_pass0_graphs_.insert(key, std::move(exec));
}

void BatchStepRunner::enqueue_mtp_tail_lin_graph(int32_t depth, int32_t max_keys, cudaStream_t s) {
    auto& ws                      = rt_.ws();
    auto& fwd                     = rt_.forward();
    const int32_t v_local         = rt_.weights().mtp_vocab_local();
    const int32_t v_off           = rt_.tp_rank() * v_local;
    const k::LocalTopKEntry* peer = (rt_.tp_size() == 2) ? mtp_peer_topk_dev_ : nullptr;

    for (int32_t d = 1; d < depth; ++d) {
        fwd.run_mtp_step(&mtp_drafts_dev_[d - 1], mtp_prev_h_dev_, &mtp_in_dev_->dpos[d], 1,
                         mtp_btable_dev_, max_keys, /*batched=*/false, 1, 1, nullptr, 0, s,
                         /*cache_only=*/false, /*last_row_only=*/false,
                         /*reuse_selected_from_prev=*/true);
        fwd.mtp_lm_head(ws.mtp_hid, 1, ws.logits, s);
        if (d + 1 < depth) {
            CUDA_CHECK(cudaMemcpyAsync(mtp_prev_h_dev_, ws.mtp_hid, kHidden * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, s));
        }
        k::head_verify_topk(ws.logits, 1, v_local, v_off, k::kDraftSupport, mtp_cfg_dev_,
                            mtp_local_topk_dev_, ws.sample_ws, ws.sample_ws_bytes, s, nullptr);
        if (rt_.tp_size() == 2) {
            comm::launch_tp2_exchange_topk(
                s, rt_.comm()->device_handle(), /*slot=*/127u,
                reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), 1, k::kDraftSupport);
        }
        step_mtp_sample_from_topk(mtp_local_topk_dev_, peer, 1, k::kDraftSupport, mtp_cfg_dev_,
                                  &mtp_in_dev_->dpos[d], d, &mtp_in_dev_->draw_ctr,
                                  &mtp_drafts_dev_[d], &mtp_tmp_dists_dev_[d], s);
    }

    step_mtp_finish(mtp_drafts_dev_, mtp_tmp_dists_dev_, mtp_in_dev_, slot_mtp_dists_dev_,
                    mtp_out_mapped_, s);
}

DecodeGraphExecutable& BatchStepRunner::get_or_capture_mtp_tail_lin_graph(int32_t depth,
                                                                          int32_t max_keys) {
    const MtpTailLinGraphKey key{depth, max_keys};
    if (auto* hit = mtp_tail_lin_graphs_.find(key); hit != nullptr) return *hit;

    std::memset(mtp_in_host_, 0, sizeof(MtpStepInDev));
    mtp_in_host_->slot = -1;
    for (int32_t i = 0; i < kStepMaxTokens; ++i) mtp_in_host_->pos0[i] = -1;
    for (int32_t d = 0; d < kMtpDrafts; ++d) mtp_in_host_->dpos[d] = -1;
    CUDA_CHECK(cudaMemcpyAsync(mtp_in_dev_, mtp_in_host_, sizeof(MtpStepInDev),
                               cudaMemcpyHostToDevice, rt_.stream()));
    CUDA_CHECK(cudaMemsetAsync(mtp_cfg_dev_, 0, 2 * sizeof(k::SamplingConfig), rt_.stream()));
    CUDA_CHECK(cudaMemsetAsync(mtp_drafts_dev_, 0, kMtpDrafts * sizeof(int32_t), rt_.stream()));

    if (mtp_tail_lin_graphs_.needs_eviction()) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        mtp_tail_lin_graphs_.evict_lru();
    }

    DecodeGraphDefinition def;
    def.capture(rt_.stream(), [&] { enqueue_mtp_tail_lin_graph(depth, max_keys, rt_.stream()); });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(rt_.stream());
    return mtp_tail_lin_graphs_.insert(key, std::move(exec));
}

void BatchStepRunner::enqueue_mtp_tail_tree_graph(int32_t M, int32_t max_keys, cudaStream_t s) {
    auto& ws                      = rt_.ws();
    auto& fwd                     = rt_.forward();
    const int32_t v_local         = rt_.weights().mtp_vocab_local();
    const int32_t v_off           = rt_.tp_rank() * v_local;
    const k::LocalTopKEntry* peer = (rt_.tp_size() == 2) ? mtp_peer_topk_dev_ : nullptr;
    int32_t* p1_in_toks           = mtp_tail_toks_dev_ + 0;
    int32_t* p1_out_toks          = mtp_tail_toks_dev_ + 2;
    int32_t* p2_out_toks          = mtp_tail_toks_dev_ + 4;
    auto* p1_dists                = mtp_tail_dists_dev_ + 0;
    auto* p2_dists                = mtp_tail_dists_dev_ + 2;

    step_copy_mtp_tree_tail_in(mtp_tail_in_dev_, mtp_tail_in_mapped_, p1_in_toks, s);

    if (max_keys > kIndexerTopK) {
        CUDA_CHECK(cudaMemcpyAsync(ws.dsa_selected + kIndexerTopK, ws.dsa_selected,
                                   static_cast<std::size_t>(kIndexerTopK) * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, s));
    }

    // Pass 1 (T = 2): [a1, b1] at [d0+1, d0+2] with isolated sibling tree mask.
    fwd.run_mtp_step(p1_in_toks, mtp_prev_h_dev_, mtp_tail_in_dev_->pos_pass1, /*T=*/2,
                     mtp_btable_dev_, max_keys, /*batched=*/false, 1, 2, nullptr, 0, s,
                     /*cache_only=*/false, /*last_row_only=*/false,
                     /*reuse_selected_from_prev=*/true, &mtp_tail_in_dev_->tree_pass1);
    fwd.mtp_lm_head(ws.mtp_hid, 2, ws.logits, s);
    if (M >= 6) {
        const int32_t save_rows = (M == 7) ? 2 : 1;
        CUDA_CHECK(cudaMemcpyAsync(
            mtp_prev_h_dev_, ws.mtp_hid,
            static_cast<std::size_t>(save_rows) * kHidden * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, s));
    }
    k::head_verify_topk(ws.logits, 2, v_local, v_off, k::kDraftSupport, mtp_cfg_dev_,
                        mtp_local_topk_dev_, ws.sample_ws, ws.sample_ws_bytes, s, nullptr);
    if (rt_.tp_size() == 2) {
        comm::launch_tp2_exchange_topk(
            s, rt_.comm()->device_handle(), /*slot=*/127u,
            reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
            reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), 2, k::kDraftSupport);
    }
    step_mtp_sample_from_topk(mtp_local_topk_dev_, peer, 2, k::kDraftSupport, mtp_cfg_dev_,
                              mtp_tail_in_dev_->pos_pass1, /*draft_idx=*/1,
                              mtp_tail_in_dev_->draw_ctr_1, p1_out_toks, p1_dists, s);

    // Pass 2 (M = 6 -> T = 1 [a2], M = 7 -> T = 2 [a2, b2]) with branch-isolated tree mask.
    if (M >= 6) {
        const int32_t T2 = (M == 7) ? 2 : 1;
        fwd.run_mtp_step(p1_out_toks, mtp_prev_h_dev_, mtp_tail_in_dev_->pos_pass2, T2,
                         mtp_btable_dev_, max_keys, /*batched=*/false, 1, T2, nullptr, 0, s,
                         /*cache_only=*/false, /*last_row_only=*/false,
                         /*reuse_selected_from_prev=*/true, &mtp_tail_in_dev_->tree_pass2);
        fwd.mtp_lm_head(ws.mtp_hid, T2, ws.logits, s);
        k::head_verify_topk(ws.logits, T2, v_local, v_off, k::kDraftSupport, mtp_cfg_dev_,
                            mtp_local_topk_dev_, ws.sample_ws, ws.sample_ws_bytes, s, nullptr);
        if (rt_.tp_size() == 2) {
            comm::launch_tp2_exchange_topk(
                s, rt_.comm()->device_handle(), /*slot=*/127u,
                reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), T2, k::kDraftSupport);
        }
        step_mtp_sample_from_topk(mtp_local_topk_dev_, peer, T2, k::kDraftSupport, mtp_cfg_dev_,
                                  mtp_tail_in_dev_->pos_pass2, /*draft_idx=*/2,
                                  mtp_tail_in_dev_->draw_ctr_2, p2_out_toks, p2_dists, s);
    }

    step_mtp_tree_tail_finish(mtp_tail_in_dev_, p1_out_toks, (M >= 6) ? p2_out_toks : nullptr,
                              p1_dists, (M >= 6) ? p2_dists : nullptr, slot_mtp_dists_dev_,
                              slot_tree_dists_dev_, mtp_tail_out_mapped_, s);
}

DecodeGraphExecutable& BatchStepRunner::get_or_capture_mtp_tail_tree_graph(int32_t M,
                                                                           int32_t max_keys) {
    const MtpTailTreeGraphKey key{M, max_keys};
    if (auto* hit = mtp_tail_tree_graphs_.find(key); hit != nullptr) return *hit;

    std::memset(mtp_tail_in_host_, 0, sizeof(MtpTreeTailInDev));
    mtp_tail_in_host_->slot         = -1;
    mtp_tail_in_host_->tree_nodes   = M;
    mtp_tail_in_host_->pos_pass1[0] = -1;
    mtp_tail_in_host_->pos_pass1[1] = -1;
    mtp_tail_in_host_->pos_pass2[0] = -1;
    mtp_tail_in_host_->pos_pass2[1] = -1;
    mtp_tail_in_host_->tree_pass1   = k::spec_tree_make_mtp_dual_branch(-2, 1);
    mtp_tail_in_host_->tree_pass2   = k::spec_tree_make_mtp_dual_branch(-2, 2);
    CUDA_CHECK(cudaMemsetAsync(mtp_cfg_dev_, 0, 2 * sizeof(k::SamplingConfig), rt_.stream()));

    if (mtp_tail_tree_graphs_.needs_eviction()) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        mtp_tail_tree_graphs_.evict_lru();
    }

    DecodeGraphDefinition def;
    def.capture(rt_.stream(), [&] { enqueue_mtp_tail_tree_graph(M, max_keys, rt_.stream()); });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(rt_.stream());
    return mtp_tail_tree_graphs_.insert(key, std::move(exec));
}

void BatchStepRunner::run_mtp_draft_slot(int32_t slot, int32_t mtp_start_pos, int32_t commit_count,
                                         std::span<const int32_t> commit_toks,
                                         const k::SamplingConfig& sampling, uint64_t seed,
                                         int32_t requested_depth, bool allow_tree,
                                         int32_t eos_token) {
    if (!rt_.has_mtp() || slot < 0 || slot >= max_running_ || commit_count <= 0) {
        if (slot >= 0 && slot < max_running_) {
            slot_mtp_count_[static_cast<std::size_t>(slot)] = 0;
            slot_has_tree_[static_cast<std::size_t>(slot)]  = 0u;
        }
        return;
    }
    const int32_t cap = rt_.state().capacity();
    const int32_t d0  = mtp_start_pos + commit_count - 1;
    if (d0 + 1 >= cap) {
        slot_mtp_count_[static_cast<std::size_t>(slot)] = 0;
        slot_has_tree_[static_cast<std::size_t>(slot)]  = 0u;
        return;
    }

    const int32_t valid_pages = rt_.state().slot_valid_pages(slot);
    const int32_t max_pos = valid_pages > 0 ? std::min(cap, valid_pages * k::kDsaPageTokens) : cap;
    if (d0 >= max_pos) {
        slot_mtp_count_[static_cast<std::size_t>(slot)] = 0;
        slot_has_tree_[static_cast<std::size_t>(slot)]  = 0u;
        return;
    }
    const int32_t depth = std::min(std::clamp(requested_depth, 0, kMtpDrafts), max_pos - d0);

    // Check eligibility for confidence-gated parallel T=2 depth-1 top-2 tree drafting.
    const bool try_tree =
        allow_tree && (spec_tree_mode_ != k::SpecTreeMode::Off) && (depth >= 2) &&
        (commit_count <= kStepMaxTokens) && (d0 + 2 < max_pos) &&
        (sampling.target_filter.size == 0) &&
        k::spec_tree_should_dispatch(spec_tree_mode_, sampling.temperature, false, 0);

    if (try_tree) {
        const int32_t max_span = std::max(depth, std::min<int32_t>(5, max_pos - d0));
        const int32_t max_keys = k::select_mtp_keys_bucket(d0 + max_span, cap);

        // Pre-capture Pass 0 + Linear Tail + Tree Tail graphs BEFORE launching Pass 0 so a cold
        // cache miss can never clobber Pass 0's live device state!
        DecodeGraphExecutable* g_p0 =
            use_graphs_ ? &get_or_capture_mtp_pass0_graph(commit_count, max_keys) : nullptr;
        DecodeGraphExecutable* g_lin =
            use_graphs_ ? &get_or_capture_mtp_tail_lin_graph(depth, max_keys) : nullptr;
        DecodeGraphExecutable* g_t5 =
            (use_graphs_ && (depth == 2 || d0 + 3 >= max_pos))
                ? &get_or_capture_mtp_tail_tree_graph(5, max_keys)
                : nullptr;
        DecodeGraphExecutable* g_t6 =
            (use_graphs_ && depth >= 3 && d0 + 3 < max_pos)
                ? &get_or_capture_mtp_tail_tree_graph(6, max_keys)
                : nullptr;
        DecodeGraphExecutable* g_t7 =
            (use_graphs_ && depth >= 3 && d0 + 4 < max_pos)
                ? &get_or_capture_mtp_tail_tree_graph(7, max_keys)
                : nullptr;

        const int32_t max_dpos = std::min(d0 + max_span - 1, max_pos - 1);
        mtp_in_host_->slot         = slot;
        mtp_in_host_->commit_count = commit_count;
        for (int32_t i = 0; i < commit_count; ++i) {
            mtp_in_host_->commit_toks[i] = commit_toks[static_cast<std::size_t>(i)];
            mtp_in_host_->pos0[i]        = mtp_start_pos + i;
        }
        for (int32_t d = 0; d < kMtpDrafts; ++d) {
            mtp_in_host_->dpos[d] = std::min(d0 + d, max_dpos);
        }
        mtp_in_host_->draw_ctr = rt_.next_seq();
        mtp_in_host_->cfg      = sampling;
        mtp_in_host_->cfg.seed = seed;

        cudaStream_t s = rt_.stream();
        if (g_p0 != nullptr) {
            g_p0->launch(s);
        } else {
            enqueue_mtp_pass0_graph(commit_count, max_keys, s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));

        const MtpPass0OutDev p0 = *mtp_pass0_out_host_;

        // Confidence gate depends strictly on q_0's fixed distribution statistics (top1/top2
        // probabilities & IDs), never on the random draw (a1, b1), keeping stochastic SpecInfer
        // 100% lossless (0.0000 KL).
        const float min_p2   = (spec_tree_mode_ == k::SpecTreeMode::All) ? 0.05f : 0.12f;
        const float max_p1   = (spec_tree_mode_ == k::SpecTreeMode::All) ? 0.95f : 0.90f;
        const bool ids_valid = (p0.a1 >= 0 && p0.b1 >= 0 && p0.b1 != p0.a1 &&
                                (eos_token < 0 || (p0.top1_id != eos_token && p0.top2_id != eos_token)));
        const bool expand_tree =
            ids_valid && (p0.top2_prob >= min_p2) && (p0.top1_prob <= max_p1);

        if (expand_tree) {
            int32_t M = 6;
            if (depth == 2 || d0 + 3 >= max_pos) {
                M = 5;
            } else if (d0 + 4 < max_pos &&
                       (p0.top2_prob >= 0.20f || spec_tree_mode_ == k::SpecTreeMode::All)) {
                M = 7;
            }

            const uint32_t d1_a = rt_.next_seq();
            const uint32_t d1_b = rt_.next_seq();
            const uint32_t d2_a = (M >= 6) ? rt_.next_seq() : 0u;
            const uint32_t d2_b = (M >= 7) ? rt_.next_seq() : 0u;

            mtp_tail_in_host_->slot          = slot;
            mtp_tail_in_host_->tree_nodes    = M;
            mtp_tail_in_host_->a1            = p0.a1;
            mtp_tail_in_host_->b1            = p0.b1;
            mtp_tail_in_host_->pos_pass1[0]  = d0 + 1;
            mtp_tail_in_host_->pos_pass1[1]  = d0 + 2;
            mtp_tail_in_host_->pos_pass2[0]  = (M >= 6) ? (d0 + 3) : -1;
            mtp_tail_in_host_->pos_pass2[1]  = (M >= 7) ? (d0 + 4) : -1;
            mtp_tail_in_host_->draw_ctr_1[0] = d1_a;
            mtp_tail_in_host_->draw_ctr_1[1] = d1_b;
            mtp_tail_in_host_->draw_ctr_2[0] = d2_a;
            mtp_tail_in_host_->draw_ctr_2[1] = d2_b;
            mtp_tail_in_host_->tree_pass1    = k::spec_tree_make_mtp_dual_branch(d0, 1);
            mtp_tail_in_host_->tree_pass2    = k::spec_tree_make_mtp_dual_branch(d0, 2);

            DecodeGraphExecutable* g_tree = (M == 5) ? g_t5 : ((M == 6) ? g_t6 : g_t7);
            if (g_tree != nullptr) {
                g_tree->launch(s);
            } else {
                enqueue_mtp_tail_tree_graph(M, max_keys, s);
            }
            CUDA_CHECK(cudaStreamSynchronize(s));

            const MtpTreeTailOutDev tout = *mtp_tail_out_host_;
            const int32_t len_a          = (M >= 6) ? 3 : 2;
            const int32_t len_b          = (M == 7) ? 3 : 2;
            const int32_t br_a[3]        = {p0.a1, tout.a2, tout.a3};
            const int32_t br_b[3]        = {p0.b1, tout.b2, tout.b3};
            const bool point_mass        = !(sampling.temperature > 0.0f);
            const int32_t root_tok = commit_toks[static_cast<std::size_t>(commit_count - 1)];

            slot_mtp_tree_[static_cast<std::size_t>(slot)] =
                k::spec_tree_make_depth1_top2(root_tok, br_a, len_a, br_b, len_b, point_mass);
            slot_has_tree_[static_cast<std::size_t>(slot)] = 1u;

            // Mirror branch A into the linear draft cache for seamless fallback on B > 1 or masks.
            for (int32_t d = 0; d < len_a; ++d) {
                slot_mtp_drafts_[static_cast<std::size_t>(slot)][static_cast<std::size_t>(d)] =
                    br_a[d];
            }
            slot_mtp_count_[static_cast<std::size_t>(slot)] = len_a;
            return;
        }

        // Confidence gate kept linear: finish depths 1..depth-1 cleanly from Pass 0's state.
        if (g_lin != nullptr) {
            g_lin->launch(s);
        } else {
            enqueue_mtp_tail_lin_graph(depth, max_keys, s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));

        for (int32_t d = 0; d < depth; ++d) {
            slot_mtp_drafts_[static_cast<std::size_t>(slot)][static_cast<std::size_t>(d)] =
                mtp_out_host_->drafts[d];
        }
        slot_mtp_count_[static_cast<std::size_t>(slot)] = depth;
        slot_has_tree_[static_cast<std::size_t>(slot)]  = 0u;
        return;
    }

    // step_mtp_prep derives the page span from dpos.back(), including d0
    // even when a suppressed append starts on the first token of a page.
    const int32_t last_pos = d0 + std::max(0, depth - 1);
    const int32_t max_keys = k::select_mtp_keys_bucket(last_pos + 1, cap);
    // Consecutive cache-only calls must alternate TP=2 large slots. Capture
    // would bake the same slot into every replay.
    DecodeGraphExecutable* g =
        (use_graphs_ && depth > 0 && commit_count <= kStepMaxTokens)
            ? &get_or_capture_mtp_graph(commit_count, depth, max_keys)
            : nullptr;

    mtp_in_host_->slot         = slot;
    mtp_in_host_->commit_count = commit_count;
    for (int32_t i = 0; i < commit_count; ++i) {
        mtp_in_host_->commit_toks[i] = commit_toks[static_cast<std::size_t>(i)];
        mtp_in_host_->pos0[i]        = mtp_start_pos + i;
    }
    for (int32_t d = 0; d < kMtpDrafts; ++d) {
        mtp_in_host_->dpos[d] = std::min(d0 + d, last_pos);
    }
    mtp_in_host_->draw_ctr = depth > 0 ? rt_.next_seq() : 0;
    mtp_in_host_->cfg      = sampling;
    mtp_in_host_->cfg.seed = seed;

    cudaStream_t s = rt_.stream();
    if (g != nullptr) {
        g->launch(s);
    } else {
        enqueue_mtp_graph(commit_count, depth, max_keys, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));

    for (int32_t d = 0; d < depth; ++d) {
        slot_mtp_drafts_[static_cast<std::size_t>(slot)][static_cast<std::size_t>(d)] =
            mtp_out_host_->drafts[d];
    }
    slot_mtp_count_[static_cast<std::size_t>(slot)] = depth;
    slot_has_tree_[static_cast<std::size_t>(slot)]  = 0u;
}

void BatchStepRunner::enqueue_mtp_batch_graph(int32_t B_bucket, int32_t nt_w, int32_t depth,
                                              int32_t max_keys, cudaStream_t s) {
    auto& ws                = rt_.ws();
    auto& st                = rt_.state();
    auto& fwd               = rt_.forward();
    const int32_t max_pages = st.max_pages_per_seq();
    const int32_t v_local   = rt_.weights().mtp_vocab_local();
    const int32_t v_off     = rt_.tp_rank() * v_local;
    const k::LocalTopKEntry* peer = (rt_.tp_size() == 2) ? mtp_peer_topk_dev_ : nullptr;

    step_mtp_batch_prep(mtp_batch_in_mapped_, mtp_batch_in_dev_, B_bucket, nt_w,
                        slot_token_counts_dev_, st.block_tables_dev(), max_pages,
                        slot_mtp_hidden_dev_, mtp_btable_dev_, mtp_commit_h_dev_, mtp_prev_h_dev_,
                        mtp_cfg_dev_, s);

    // Depth 0, Stage A (only when nt_w > 0): ONE batched cache_only pass appends all nonterminal
    // MTP KV + indexer K rows across all B_bucket slots simultaneously!
    if (nt_w > 0) {
        const int32_t nt_M = B_bucket * nt_w;
        fwd.run_mtp_step(mtp_batch_in_dev_->nt_toks, mtp_commit_h_dev_, mtp_batch_in_dev_->nt_pos,
                         nt_M, nullptr, max_keys, /*batched=*/true, B_bucket, nt_w, mtp_btable_dev_,
                         max_pages, s, /*cache_only=*/true);
    }

    // Depth 0, Stage B: ONE batched mtp_layers.0 + ONE batched lm_head across all B_bucket rows!
    fwd.run_mtp_step(mtp_batch_in_dev_->term_toks, mtp_prev_h_dev_, mtp_batch_in_dev_->dpos[0],
                     B_bucket, nullptr, max_keys, /*batched=*/true, B_bucket, 1, mtp_btable_dev_,
                     max_pages, s);
    fwd.mtp_lm_head(ws.mtp_hid, B_bucket, ws.logits, s);
    if (depth > 1) {
        CUDA_CHECK(cudaMemcpyAsync(mtp_prev_h_dev_, ws.mtp_hid,
                                   static_cast<std::size_t>(B_bucket) * kHidden * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, s));
    }
    k::head_verify_topk(ws.logits, B_bucket, v_local, v_off, k::kDraftSupport, mtp_cfg_dev_,
                        mtp_local_topk_dev_, ws.sample_ws, ws.sample_ws_bytes, s, nullptr);
    if (rt_.tp_size() == 2) {
        comm::launch_tp2_exchange_topk(s, rt_.comm()->device_handle(), /*slot=*/127u,
                                       reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                                       reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_),
                                       B_bucket, k::kDraftSupport);
    }
    step_mtp_sample_from_topk(mtp_local_topk_dev_, peer, B_bucket, k::kDraftSupport, mtp_cfg_dev_,
                              mtp_batch_in_dev_->dpos[0], /*draft_idx=*/0,
                              mtp_batch_in_dev_->draw_ctr, mtp_drafts_dev_, mtp_tmp_dists_dev_, s);

    // Depths 1..depth-1: ONE batched mtp_layers.0 + ONE batched lm_head per depth inside the graph!
    // Reuse d=0's sparse DSA top-2048 selection per slot (patching newest local positions).
    for (int32_t d = 1; d < depth; ++d) {
        fwd.run_mtp_step(mtp_drafts_dev_ + static_cast<std::size_t>(d - 1) * B_bucket,
                         mtp_prev_h_dev_, mtp_batch_in_dev_->dpos[d], B_bucket, nullptr, max_keys,
                         /*batched=*/true, B_bucket, 1, mtp_btable_dev_, max_pages, s,
                         /*cache_only=*/false, /*last_row_only=*/false,
                         /*reuse_selected_from_prev=*/true);
        fwd.mtp_lm_head(ws.mtp_hid, B_bucket, ws.logits, s);
        if (d + 1 < depth) {
            CUDA_CHECK(cudaMemcpyAsync(
                mtp_prev_h_dev_, ws.mtp_hid,
                static_cast<std::size_t>(B_bucket) * kHidden * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, s));
        }
        k::head_verify_topk(ws.logits, B_bucket, v_local, v_off, k::kDraftSupport, mtp_cfg_dev_,
                            mtp_local_topk_dev_, ws.sample_ws, ws.sample_ws_bytes, s, nullptr);
        if (rt_.tp_size() == 2) {
            comm::launch_tp2_exchange_topk(
                s, rt_.comm()->device_handle(), /*slot=*/127u,
                reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), B_bucket, k::kDraftSupport);
        }
        step_mtp_sample_from_topk(mtp_local_topk_dev_, peer, B_bucket, k::kDraftSupport,
                                  mtp_cfg_dev_, mtp_batch_in_dev_->dpos[d], d,
                                  mtp_batch_in_dev_->draw_ctr,
                                  mtp_drafts_dev_ + static_cast<std::size_t>(d) * B_bucket,
                                  mtp_tmp_dists_dev_ + static_cast<std::size_t>(d) * B_bucket, s);
    }

    step_mtp_batch_finish(mtp_drafts_dev_, mtp_tmp_dists_dev_, mtp_batch_in_dev_, B_bucket, depth,
                          slot_mtp_dists_dev_, mtp_batch_out_mapped_, s);
}

DecodeGraphExecutable& BatchStepRunner::get_or_capture_mtp_batch_graph(int32_t B_bucket,
                                                                       int32_t nt_w, int32_t depth,
                                                                       int32_t max_keys) {
    const MtpBatchGraphKey key{B_bucket, nt_w, depth, max_keys};
    if (auto* hit = mtp_batch_graphs_.find(key); hit != nullptr) return *hit;

    std::memset(mtp_batch_in_host_, 0, sizeof(MtpBatchInDev));
    mtp_batch_in_host_->nt_w      = nt_w;
    mtp_batch_in_host_->max_depth = depth;
    for (int32_t b = 0; b < kMaxBatchSeqs; ++b) {
        mtp_batch_in_host_->slots[b] = -1;
        for (int32_t d = 0; d < kMtpDrafts; ++d) mtp_batch_in_host_->dpos[d][b] = -1;
    }
    for (int32_t i = 0; i < kMaxBatchSeqs * (kStepMaxTokens - 1); ++i) {
        mtp_batch_in_host_->nt_pos[i] = -1;
    }

    if (mtp_batch_graphs_.needs_eviction()) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        mtp_batch_graphs_.evict_lru();
    }

    DecodeGraphDefinition def;
    def.capture(rt_.stream(), [&] {
        enqueue_mtp_batch_graph(B_bucket, nt_w, depth, max_keys, rt_.stream());
    });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(rt_.stream());
    return mtp_batch_graphs_.insert(key, std::move(exec));
}

int32_t BatchStepRunner::run_mtp_draft_batch(std::span<const MtpBatchJob> jobs) {
    const int32_t K = static_cast<int32_t>(jobs.size());
    if (!rt_.has_mtp() || K <= 0) return 0;
    auto run_one = [&](const MtpBatchJob& j, int32_t depth) {
        run_mtp_draft_slot(j.slot, j.mtp_start_pos, j.commit_count,
                           std::span<const int32_t>(j.commit_toks.data(),
                                                    static_cast<std::size_t>(j.commit_count)),
                           j.sampling, j.seed, depth, j.allow_tree, j.eos_token);
    };

    cudaStream_t s          = rt_.stream();
    auto& st                = rt_.state();
    const int32_t cap       = st.capacity();
    const int32_t max_pages = st.max_pages_per_seq();

    // Resolve safe per-job depths (respecting context cap and allocated physical KV pages),
    // compacting active jobs so zero-depth jobs never occupy batched MTP rows.
    struct ActiveJob {
        int32_t orig_idx = 0;
        int32_t depth    = 0;
        int32_t d0       = 0;
    };
    std::vector<ActiveJob> active;
    if (K > 1) active.reserve(static_cast<std::size_t>(K));
    int32_t max_depth       = 0;
    int32_t max_commit      = 0;
    int32_t max_pos_overall = 0;
    int32_t executed_depth  = 0;

    for (int32_t i = 0; i < K; ++i) {
        const auto& j = jobs[static_cast<std::size_t>(i)];
        if (j.depth <= 0 || K == 1) {
            run_one(j, j.depth);
            if (j.slot >= 0 && j.slot < max_running_) {
                executed_depth = std::max(executed_depth,
                                          slot_mtp_count_[static_cast<std::size_t>(j.slot)]);
            }
            continue;
        }
        const int32_t d0   = j.mtp_start_pos + j.commit_count - 1;
        const int32_t vp   = st.slot_valid_pages(j.slot);
        const int32_t mpos = (vp > 0) ? std::min(cap, vp * k::kDsaPageTokens) : cap;
        if (d0 >= mpos || d0 + 1 >= cap) {
            clear_slot_drafts(j.slot);
            continue;
        }
        const int32_t dep = std::min({j.depth, kMtpDrafts, mpos - d0});
        active.push_back({i, dep, d0});
        max_depth       = std::max(max_depth, dep);
        max_commit      = std::max(max_commit, j.commit_count);
        max_pos_overall = std::max(max_pos_overall, d0 + dep);
    }

    const int32_t Ka = static_cast<int32_t>(active.size());
    if (Ka <= 0 || max_depth <= 0) return executed_depth;
    if (Ka == 1) {
        const auto& j = jobs[static_cast<std::size_t>(active[0].orig_idx)];
        run_one(j, active[0].depth);
        if (j.slot >= 0 && j.slot < max_running_) {
            return std::max(executed_depth, slot_mtp_count_[static_cast<std::size_t>(j.slot)]);
        }
        return executed_depth;
    }

    const int32_t B_bucket = select_batch_bucket(Ka);
    const int32_t nt_w     = std::max(0, max_commit - 1);
    const int32_t max_keys = k::select_mtp_keys_bucket(max_pos_overall, cap);

    DecodeGraphExecutable* g =
        use_graphs_ ? &get_or_capture_mtp_batch_graph(B_bucket, nt_w, max_depth, max_keys)
                    : nullptr;

    auto& in       = *mtp_batch_in_host_;
    in.B_active    = Ka;
    in.nt_w        = nt_w;
    in.max_depth   = max_depth;
    for (int32_t b = 0; b < B_bucket; ++b) {
        if (b < Ka) {
            const auto& aj   = active[static_cast<std::size_t>(b)];
            const auto& j    = jobs[static_cast<std::size_t>(aj.orig_idx)];
            const int32_t vp = st.slot_valid_pages(j.slot);
            const int32_t needed_pages =
                (aj.d0 + aj.depth + k::kDsaPageTokens - 1) / k::kDsaPageTokens;
            in.slots[b]        = j.slot;
            in.commit_count[b] = j.commit_count;
            in.depth[b]        = aj.depth;
            in.copy_pages[b] =
                std::min(max_pages, (vp > 0) ? std::min(vp, needed_pages) : needed_pages);
            in.term_toks[b]    = j.commit_toks[static_cast<std::size_t>(j.commit_count - 1)];
            in.draw_ctr[b]     = rt_.next_seq();
            in.cfgs[b]         = j.sampling;
            in.cfgs[b].seed    = j.seed;
            for (int32_t d = 0; d < kMtpDrafts; ++d) {
                in.dpos[d][b] = (d < aj.depth) ? (aj.d0 + d) : -1;
            }
            if (nt_w > 0) {
                const int32_t n_nt = j.commit_count - 1;
                for (int32_t r = 0; r < nt_w; ++r) {
                    const int32_t idx = b * nt_w + r;
                    if (r < n_nt) {
                        in.nt_toks[idx] = j.commit_toks[static_cast<std::size_t>(r)];
                        in.nt_pos[idx]  = j.mtp_start_pos + r;
                    } else {
                        in.nt_toks[idx] = 0;
                        in.nt_pos[idx]  = -1;
                    }
                }
            }
        } else {
            in.slots[b]        = -1;
            in.commit_count[b] = 0;
            in.depth[b]        = 0;
            in.copy_pages[b]   = 0;
            in.term_toks[b]    = 0;
            in.draw_ctr[b]     = 0;
            in.cfgs[b]         = k::SamplingConfig{};
            for (int32_t d = 0; d < kMtpDrafts; ++d) in.dpos[d][b] = -1;
            if (nt_w > 0) {
                for (int32_t r = 0; r < nt_w; ++r) {
                    in.nt_toks[b * nt_w + r] = 0;
                    in.nt_pos[b * nt_w + r]  = -1;
                }
            }
        }
    }

    if (g != nullptr) {
        g->launch(s);
    } else {
        enqueue_mtp_batch_graph(B_bucket, nt_w, max_depth, max_keys, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));

    for (int32_t a = 0; a < Ka; ++a) {
        const auto& aj     = active[static_cast<std::size_t>(a)];
        const int32_t slot = jobs[static_cast<std::size_t>(aj.orig_idx)].slot;
        for (int32_t d = 0; d < aj.depth; ++d) {
            slot_mtp_drafts_[static_cast<std::size_t>(slot)][static_cast<std::size_t>(d)] =
                mtp_batch_out_host_->drafts[d][a];
        }
        slot_mtp_count_[static_cast<std::size_t>(slot)] = aj.depth;
        slot_has_tree_[static_cast<std::size_t>(slot)]  = 0u;
    }
    return std::max(executed_depth, max_depth);
}

void BatchStepRunner::draft_after_prefill(int32_t active_slot, int32_t first_token,
                                          int32_t prompt_len,
                                          const k::SamplingConfig& sampling, uint64_t seed,
                                          bool enable_mtp, int32_t max_drafts) {
    if (active_slot < 0 || active_slot >= max_running_) return;
    if (sampling.uses_token_counts()) {
        const int32_t toks[1] = {first_token};
        note_slot_tokens(active_slot, toks);
    }
    if (!enable_mtp || !rt_.has_mtp() || prompt_len <= 0) {
        slot_mtp_count_[static_cast<std::size_t>(active_slot)] = 0;
        slot_has_tree_[static_cast<std::size_t>(active_slot)]  = 0u;
        return;
    }
    // Copy prefill's last hidden state into slot_mtp_hidden_dev_[slot][0].
    CUDA_CHECK(cudaMemcpyAsync(
        slot_mtp_hidden_dev_ + static_cast<std::size_t>(active_slot) * kStepMaxTokens * kHidden,
        rt_.slot_last_hidden(active_slot), kHidden * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, rt_.stream()));
    const int32_t toks[1] = {first_token};
    const bool allow_tree = (spec_tree_mode_ != k::SpecTreeMode::Off) &&
                            (prompt_len + 8 <= rt_.state().capacity()) && (max_drafts >= 2);
    run_mtp_draft_slot(active_slot, prompt_len - 1, 1, toks, sampling, seed, max_drafts,
                       allow_tree, dims::kTokEos);
}

void BatchStepRunner::draft_after_prefill_batch(std::span<const PrefillDraftItem> items) {
    if (items.size() == 1) {
        const auto& it = items[0];
        draft_after_prefill(it.active_slot, it.first_token, it.prompt_len, it.sampling, it.seed,
                            it.enable_mtp, it.max_drafts);
        return;
    }
    std::vector<MtpBatchJob> jobs;
    jobs.reserve(items.size());
    cudaStream_t s = rt_.stream();
    for (const auto& item : items) {
        if (item.active_slot < 0 || item.active_slot >= max_running_) continue;
        if (item.sampling.uses_token_counts()) {
            const int32_t toks[1] = {item.first_token};
            note_slot_tokens(item.active_slot, toks);
        }
        if (!item.enable_mtp || !rt_.has_mtp() || item.prompt_len <= 0) {
            clear_slot_drafts(item.active_slot);
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            slot_mtp_hidden_dev_ +
                static_cast<std::size_t>(item.active_slot) * kStepMaxTokens * kHidden,
            rt_.slot_last_hidden(item.active_slot), kHidden * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, s));
        MtpBatchJob job{};
        job.slot           = item.active_slot;
        job.mtp_start_pos  = item.prompt_len - 1;
        job.commit_count   = 1;
        job.commit_toks[0] = item.first_token;
        job.sampling       = item.sampling;
        job.seed           = item.seed;
        job.depth          = item.max_drafts;
        jobs.push_back(job);
    }
    if (!jobs.empty()) {
        run_mtp_draft_batch(jobs);
    }
}

void BatchStepRunner::reset_graphs() {
    graphs_.clear();
    mtp_graphs_.clear();
    mtp_batch_graphs_.clear();
    fused_graphs_.clear();
    tree_graphs_.clear();
    mtp_pass0_graphs_.clear();
    mtp_tail_lin_graphs_.clear();
    mtp_tail_tree_graphs_.clear();
}

void BatchStepRunner::enqueue_tree_step_graph(int32_t M, int32_t max_keys, cudaStream_t s) {
    auto& ws                = rt_.ws();
    auto& st                = rt_.state();
    auto& fwd               = rt_.forward();
    const int32_t v_local   = kVocab / rt_.tp_size();
    const int32_t v_off     = rt_.tp_rank() * v_local;
    const int32_t max_pages = st.max_pages_per_seq();

    // 1. Copy SpecTreeDesc + positions + SamplingConfig from zero-copy mapped host memory.
    step_copy_tree_in(tree_in_dev_, tree_in_mapped_, s);

    // 2. Bind per-slot token_counts and gather physical KV block table for slot 0.
    step_tree_prep(tree_in_dev_, slot_token_counts_dev_, st.block_tables_dev(), max_pages,
                   seq_cfgs_dev_, batch_block_tables_dev_, s);

    // 3. Run 40-block Mistral 5 Nano trunk with exact GDP TreeWY + DSA Tree Attention & Indexer.
    StepIo io{};
    io.pass                = Pass::Verify;
    io.T                   = M;
    io.tokens              = tree_in_dev_->tree.tokens;
    io.positions           = tree_in_dev_->positions;
    io.last_position       = std::max(0, max_keys - 1);
    io.block_table         = batch_block_tables_dev_;
    io.batched             = false;
    io.B                   = 1;
    io.T_per_seq           = M;
    io.max_pages_per_seq   = max_pages;
    io.tree                = &tree_in_dev_->tree;
    io.compute_logits      = true;
    io.last_row_only       = false;
    io.allow_screened_head = true;
    fwd.run_trunk(io, s, nullptr);

    // 4. Tree-aware local Top-K extraction (exact ancestor penalty overlay) + optional TP=2 merge.
    const k::LocalTopKEntry* peer = nullptr;
    k::head_verify_topk(ws.logits, M, v_local, v_off, k::kDraftSupport, seq_cfgs_dev_,
                        ws.local_topk, ws.sample_ws, ws.sample_ws_bytes, s, &tree_in_dev_->tree,
                        nullptr, M);
    if (rt_.tp_size() == 2) {
        comm::launch_tp2_exchange_topk(s, rt_.comm()->device_handle(), /*slot=*/126u,
                                       reinterpret_cast<const comm::TopKPair*>(ws.local_topk),
                                       reinterpret_cast<comm::TopKPair*>(ws.peer_topk), M,
                                       k::kDraftSupport);
        peer = ws.peer_topk;
    }

    // 5. 100% lossless greedy / SpecInfer without-replacement tree verify-accept + token_counts.
    step_tree_verify_accept(ws.local_topk, peer, M, k::kDraftSupport, tree_in_dev_, seq_cfgs_dev_,
                            slot_tree_dists_dev_, out_dev_, tree_commit_dev_, s);

    // 6. Commit winning branch GDP recurrent & conv state across all 32 GDP layers.
    k::gdp_tree_fold(st.gdp_pool(), st.gdp_records(), tree_commit_dev_, s);

    // 7. Compact winning branch DSA KV + Indexer K slots across all 8 trunk DSA layers
    //    (strict no-op whenever branch A wins).
    k::dsa_tree_commit_kv(st.trunk_dsa_commit_caches(), batch_block_tables_dev_, tree_commit_dev_,
                          s);

    // 8. Gather winning-path trunk hidden states into slot_mtp_hidden_dev_ for next MTP refresh.
    if (rt_.has_mtp()) {
        step_save_committed_hidden_tree(ws.mtp_trunk_hidden(), tree_commit_dev_,
                                        slot_mtp_hidden_dev_, s);
    }

    // 9. Copy compact BatchStepOutDev back to zero-copy mapped host memory.
    step_copy_batch_out(out_mapped_, out_dev_, 1, kStepMaxTokens, s);
}

DecodeGraphExecutable& BatchStepRunner::get_or_capture_tree_graph(int32_t M, int32_t max_keys) {
    const TreeGraphKey key{M, max_keys};
    if (auto* hit = tree_graphs_.find(key); hit != nullptr) return *hit;

    std::memset(tree_in_host_, 0, sizeof(TreeStepInDev));
    const int32_t len_a     = (M >= 6) ? 3 : 2;
    const int32_t len_b     = (M == 7) ? 3 : 2;
    const int32_t dummy[3]  = {0, 0, 0};
    tree_in_host_->tree     = k::spec_tree_make_depth1_top2(0, dummy, len_a, dummy, len_b, true);
    tree_in_host_->tree.active_slot = -1;
    tree_in_host_->tree.pos0        = -1;
    tree_in_host_->eos_token        = dims::kTokEos;
    for (int32_t i = 0; i < k::kSpecTreeMaxNodes; ++i) tree_in_host_->positions[i] = -1;

    if (tree_graphs_.needs_eviction()) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        tree_graphs_.evict_lru();
    }

    DecodeGraphDefinition def;
    def.capture(rt_.stream(), [&] { enqueue_tree_step_graph(M, max_keys, rt_.stream()); });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(rt_.stream());
    return tree_graphs_.insert(key, std::move(exec));
}

void BatchStepRunner::enqueue_fused_verify_mtp_graph(int32_t W, int32_t depth, int32_t max_keys,
                                                     cudaStream_t s) {
    auto& ws                = rt_.ws();
    auto& st                = rt_.state();
    auto& fwd               = rt_.forward();
    const int32_t v_local   = kVocab / rt_.tp_size();
    const int32_t v_off     = rt_.tp_rank() * v_local;
    const int32_t mtp_vloc  = rt_.weights().mtp_vocab_local();
    const int32_t mtp_voff  = rt_.tp_rank() * mtp_vloc;
    const int32_t max_pages = st.max_pages_per_seq();

    // --- Stage 1: B=1 Trunk Verify + Sample + Accept + GDP Fold ---
    step_copy_batch_in(in_dev_, in_mapped_, 1, W, s, fused_timing_mapped_);
    step_batch_prep(in_dev_, 1, W, slot_token_counts_dev_, st.block_tables_dev(), max_pages,
                    seq_cfgs_dev_, row_cfgs_dev_, batch_block_tables_dev_, s);

    StepIo io{};
    io.pass              = (W == 1) ? Pass::Decode : Pass::Verify;
    io.T                 = W;
    io.tokens            = in_dev_->tokens;
    io.positions         = in_dev_->positions;
    io.last_position     = std::max(0, max_keys - 1);
    io.batched           = true;
    io.B                 = 1;
    io.T_per_seq         = W;
    io.active_slots      = in_dev_->active_slots;
    io.block_tables      = batch_block_tables_dev_;
    io.max_pages_per_seq = max_pages;
    io.compute_logits       = true;
    io.last_row_only        = false;
    io.force_exact_head_dev = &in_dev_->head_tiles.force_exact;
    fwd.run_trunk(io, s, (rt_.tp_size() == 2) ? &in_dev_->head_tiles : nullptr);

    const k::LocalTopKEntry* verify_peer = nullptr;
    k::head_verify_topk(ws.logits, W, v_local, v_off, k::kDraftSupport, row_cfgs_dev_,
                        ws.local_topk, ws.sample_ws, ws.sample_ws_bytes, s, nullptr,
                        W > 1 ? in_dev_->drafts : nullptr, W,
                        static_cast<const uint32_t*>(mask_dev_.p), in_dev_->mask_row_idx);
    if (rt_.tp_size() == 2) {
        comm::launch_tp2_exchange_topk(s, rt_.comm()->device_handle(), /*slot=*/126u,
                                       reinterpret_cast<const comm::TopKPair*>(ws.local_topk),
                                       reinterpret_cast<comm::TopKPair*>(ws.peer_topk), W,
                                       k::kDraftSupport);
        verify_peer = ws.peer_topk;
    }

    step_batched_verify_accept(ws.local_topk, verify_peer, 1, W, k::kDraftSupport, in_dev_,
                               seq_cfgs_dev_, out_dev_, slot_mtp_dists_dev_, dims::kTokEos, s);

    if (W > 1) {
        k::gdp_fold_batched(st.gdp_pool(), st.gdp_records(), 1, W, in_dev_->active_slots,
                            out_dev_->licensed_count, s);
    }

    step_save_committed_hidden(ws.mtp_trunk_hidden(), 1, W, in_dev_->active_slots,
                               out_dev_->licensed_count, slot_mtp_hidden_dev_, s);
    step_copy_batch_out(out_mapped_, out_dev_, 1, W, s);

    // --- Stage 2: Device Bridge Verify -> Multi-Token MTP Draft (Zero Inter-Graph Host Sync) ---
    step_verify_to_mtp_bridge(in_dev_, out_dev_, seq_cfgs_dev_, ws.mtp_trunk_hidden(),
                              st.block_tables_dev(), max_pages, W, depth, &mtp_in_mapped_->draw_ctr,
                              mtp_in_dev_, mtp_btable_dev_, mtp_commit_h_dev_, mtp_cfg_dev_,
                              fused_timing_mapped_, s);

    // Committed rows are right-aligned across [0..W-1] with pos0 == -1 on left padding so
    // dsa_kv_append / dsa_indexer_prepare skip padding and index W-1 is always the terminal token.
    // Splitting W > kDraftLowbitMaxT (W in {5..8}) into Stage A (head_w = W - 4 <= 4, batched
    // cache_only using disjoint RDMA slot 120) + Stage B (tail_w = 4, last_row_only, slot 121)
    // keeps BOTH calls on NVFP4 and bit-exact with 2-graph MTP for commit_count in {1..4}.
    const int32_t head_w = std::max<int32_t>(0, W - kDraftLowbitMaxT);
    const int32_t tail_w = W - head_w;
    if (head_w > 0) {
        fwd.run_mtp_step(mtp_in_dev_->commit_toks, mtp_commit_h_dev_, mtp_in_dev_->pos0, head_w,
                         nullptr, max_keys, /*batched=*/true, 1, head_w, mtp_btable_dev_, max_pages,
                         s, /*cache_only=*/true);
    }
    fwd.run_mtp_step(mtp_in_dev_->commit_toks + head_w,
                     mtp_commit_h_dev_ + static_cast<std::size_t>(head_w) * kHidden,
                     mtp_in_dev_->pos0 + head_w, tail_w, mtp_btable_dev_, max_keys,
                     /*batched=*/false, 1, tail_w, nullptr, 0, s, /*cache_only=*/false,
                     /*last_row_only=*/tail_w > 1);

    const __nv_bfloat16* last_h = ws.mtp_hid;
    fwd.mtp_lm_head(last_h, 1, ws.logits, s);
    if (depth > 1) {
        CUDA_CHECK(cudaMemcpyAsync(mtp_prev_h_dev_, last_h, kHidden * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, s));
    }
    k::head_verify_topk(ws.logits, 1, mtp_vloc, mtp_voff, k::kDraftSupport, mtp_cfg_dev_,
                        mtp_local_topk_dev_, ws.sample_ws, ws.sample_ws_bytes, s, nullptr);
    const k::LocalTopKEntry* mtp_peer = nullptr;
    if (rt_.tp_size() == 2) {
        comm::launch_tp2_exchange_topk(
            s, rt_.comm()->device_handle(), /*slot=*/127u,
            reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
            reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), 1, k::kDraftSupport);
        mtp_peer = mtp_peer_topk_dev_;
    }
    step_mtp_sample_from_topk(mtp_local_topk_dev_, mtp_peer, 1, k::kDraftSupport, mtp_cfg_dev_,
                              &mtp_in_dev_->dpos[0], 0, &mtp_in_dev_->draw_ctr,
                              &mtp_drafts_dev_[0], &mtp_tmp_dists_dev_[0], s);

    for (int32_t d = 1; d < depth; ++d) {
        fwd.run_mtp_step(&mtp_drafts_dev_[d - 1], mtp_prev_h_dev_, &mtp_in_dev_->dpos[d], 1,
                         mtp_btable_dev_, max_keys, /*batched=*/false, 1, 1, nullptr, 0, s,
                         /*cache_only=*/false, /*last_row_only=*/false,
                         /*reuse_selected_from_prev=*/true);
        fwd.mtp_lm_head(ws.mtp_hid, 1, ws.logits, s);
        if (d + 1 < depth) {
            CUDA_CHECK(cudaMemcpyAsync(mtp_prev_h_dev_, ws.mtp_hid, kHidden * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, s));
        }
        k::head_verify_topk(ws.logits, 1, mtp_vloc, mtp_voff, k::kDraftSupport, mtp_cfg_dev_,
                            mtp_local_topk_dev_, ws.sample_ws, ws.sample_ws_bytes, s, nullptr);
        if (rt_.tp_size() == 2) {
            comm::launch_tp2_exchange_topk(
                s, rt_.comm()->device_handle(), /*slot=*/127u,
                reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), 1, k::kDraftSupport);
        }
        step_mtp_sample_from_topk(mtp_local_topk_dev_, mtp_peer, 1, k::kDraftSupport, mtp_cfg_dev_,
                                  &mtp_in_dev_->dpos[d], d, &mtp_in_dev_->draw_ctr,
                                  &mtp_drafts_dev_[d], &mtp_tmp_dists_dev_[d], s);
    }

    step_mtp_finish(mtp_drafts_dev_, mtp_tmp_dists_dev_, mtp_in_dev_, slot_mtp_dists_dev_,
                    mtp_out_mapped_, s, fused_timing_mapped_);
}

DecodeGraphExecutable& BatchStepRunner::get_or_capture_fused_graph(int32_t W, int32_t depth,
                                                                   int32_t max_keys) {
    const FusedGraphKey key{W, depth, max_keys};
    if (auto* hit = fused_graphs_.find(key); hit != nullptr) return *hit;

    std::memset(in_host_, 0, sizeof(BatchStepInDev));
    in_host_->active_slots[0]  = -1;
    in_host_->pos0[0]          = -1;
    in_host_->forced_tokens[0] = -1;
    for (int32_t i = 0; i < W; ++i) {
        in_host_->positions[i]    = -1;
        in_host_->mask_row_idx[i] = -1;
    }
    in_host_->head_tiles.select(nullptr, 0);
    std::memset(mtp_in_host_, 0, sizeof(MtpStepInDev));
    mtp_in_host_->slot = -1;
    for (int32_t i = 0; i < kStepMaxTokens; ++i) mtp_in_host_->pos0[i] = -1;
    for (int32_t d = 0; d < kMtpDrafts; ++d) mtp_in_host_->dpos[d] = -1;
    std::memset(fused_timing_host_, 0, sizeof(FusedStepTimingDev));

    if (fused_graphs_.needs_eviction()) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        fused_graphs_.evict_lru();
    }

    DecodeGraphDefinition def;
    def.capture(rt_.stream(), [&] {
        enqueue_fused_verify_mtp_graph(W, depth, max_keys, rt_.stream());
    });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(rt_.stream());
    return fused_graphs_.insert(key, std::move(exec));
}

void BatchStepRunner::enqueue_step_graph(int32_t B_bucket, int32_t T_bucket, int32_t max_keys,
                                         bool compute_logits, cudaStream_t s) {
    auto& ws                  = rt_.ws();
    auto& st                  = rt_.state();
    auto& fwd                 = rt_.forward();
    const int32_t M           = B_bucket * T_bucket;
    const int32_t v_local     = kVocab / rt_.tp_size();
    const int32_t v_off       = rt_.tp_rank() * v_local;
    const int32_t max_pages   = st.max_pages_per_seq();

    // 1. Copy compact inputs from zero-copy mapped host memory to device memory.
    step_copy_batch_in(in_dev_, in_mapped_, B_bucket, T_bucket, s);

    // 2. Prepare per-seq / per-row SamplingConfigs and gather physical KV block tables.
    step_batch_prep(in_dev_, B_bucket, T_bucket, slot_token_counts_dev_, st.block_tables_dev(),
                    max_pages, seq_cfgs_dev_, row_cfgs_dev_, batch_block_tables_dev_, s);

    // 3. Run 40-block Mistral 5 Nano trunk (Pass::Decode for T=1, Pass::Verify for T>1).
    StepIo io{};
    io.pass              = (T_bucket == 1) ? Pass::Decode : Pass::Verify;
    io.T                 = M;
    io.tokens            = in_dev_->tokens;
    io.positions         = in_dev_->positions;
    io.last_position     = std::max(0, max_keys - 1);
    io.batched           = true;
    io.B                 = B_bucket;
    io.T_per_seq         = T_bucket;
    io.active_slots      = in_dev_->active_slots;
    io.block_tables      = batch_block_tables_dev_;
    io.max_pages_per_seq = max_pages;
    io.compute_logits       = compute_logits;
    io.last_row_only        = false;
    io.force_exact_head_dev = &in_dev_->head_tiles.force_exact;
    fwd.run_trunk(io, s, (rt_.tp_size() == 2) ? &in_dev_->head_tiles : nullptr);

    // 4. Local Top-K extraction + optional TP=2 dual-rail RoCEv2 Top-K exchange.
    const k::LocalTopKEntry* peer = nullptr;
    if (compute_logits) {
        k::head_verify_topk(ws.logits, M, v_local, v_off, k::kDraftSupport, row_cfgs_dev_,
                            ws.local_topk, ws.sample_ws, ws.sample_ws_bytes, s, nullptr,
                            T_bucket > 1 ? in_dev_->drafts : nullptr, T_bucket,
                            static_cast<const uint32_t*>(mask_dev_.p), in_dev_->mask_row_idx);
        if (rt_.tp_size() == 2) {
            comm::launch_tp2_exchange_topk(s, rt_.comm()->device_handle(), /*slot=*/126u,
                                           reinterpret_cast<const comm::TopKPair*>(ws.local_topk),
                                           reinterpret_cast<comm::TopKPair*>(ws.peer_topk), M,
                                           k::kDraftSupport);
            peer = ws.peer_topk;
        }
    }

    // 5. Batched exact greedy / lossless Leviathan speculative accept + token_counts update.
    step_batched_verify_accept(ws.local_topk, peer, B_bucket, T_bucket, k::kDraftSupport, in_dev_,
                               seq_cfgs_dev_, out_dev_, slot_mtp_dists_dev_, dims::kTokEos, s);

    // 6. Commit exact GDP recurrent/conv state for verify steps (T > 1).
    if (T_bucket > 1) {
        k::gdp_fold_batched(st.gdp_pool(), st.gdp_records(), B_bucket, T_bucket,
                            in_dev_->active_slots, out_dev_->licensed_count, s);
    }

    // 7. Save committed trunk hidden states into per-slot MTP buffer (when MTP is loaded).
    if (rt_.has_mtp()) {
        step_save_committed_hidden(ws.mtp_trunk_hidden(), B_bucket, T_bucket, in_dev_->active_slots,
                                   out_dev_->licensed_count, slot_mtp_hidden_dev_, s);
    }

    // 8. Copy compact outputs back to zero-copy mapped host memory.
    step_copy_batch_out(out_mapped_, out_dev_, B_bucket, T_bucket, s);
}

DecodeGraphExecutable& BatchStepRunner::get_or_capture_graph(int32_t B_bucket, int32_t T_bucket,
                                                             int32_t max_keys, bool compute_logits) {
    const GraphKey key{B_bucket, T_bucket, max_keys, compute_logits};
    if (auto* hit = graphs_.find(key); hit != nullptr) return *hit;

    // Seed benign dummy inputs so capture kernels run safely without OOB reads.
    std::memset(in_host_, 0, sizeof(BatchStepInDev));
    for (int32_t b = 0; b < B_bucket; ++b) {
        in_host_->active_slots[b]  = -1;
        in_host_->pos0[b]          = -1;
        in_host_->forced_tokens[b] = -1;
    }
    for (int32_t i = 0; i < B_bucket * T_bucket; ++i) {
        in_host_->positions[i]    = -1;
        in_host_->mask_row_idx[i] = -1;
    }
    in_host_->head_tiles.select(nullptr, 0);

    if (graphs_.needs_eviction()) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        graphs_.evict_lru();
    }

    DecodeGraphDefinition def;
    def.capture(rt_.stream(), [&] {
        enqueue_step_graph(B_bucket, T_bucket, max_keys, compute_logits, rt_.stream());
    });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(rt_.stream());
    return graphs_.insert(key, std::move(exec));
}

void BatchStepRunner::warmup_graphs() {
    if (!use_graphs_) return;
    const int32_t cap     = rt_.state().capacity();
    const int32_t dense_k = k::select_mtp_keys_bucket(dims::kIndexerTopK, cap);

    // Collect deduplicated long-context buckets in {65536, 131072, 262144, 524288} within capacity.
    std::vector<int32_t> long_buckets;
    for (int32_t target : {65536, 131072, 262144, 524288}) {
        const int32_t bucket = k::select_mtp_keys_bucket(target, cap);
        if (bucket != dense_k &&
            std::find(long_buckets.begin(), long_buckets.end(), bucket) == long_buckets.end()) {
            long_buckets.push_back(bucket);
        }
    }

    // Warm long-context buckets first so dense_k stays at the MRU front of each 64-entry LRU cache.
    // Total warmed graphs per cache remain strictly <= kMaxCachedGraphs (44 trunk, 56 solo MTP,
    // 42 batched MTP at full 512K capacity) so nothing is evicted during warmup.
    for (int32_t max_keys : long_buckets) {
        (void)get_or_capture_graph(1, 1, max_keys);
        if (rt_.has_mtp()) {
            for (int32_t depth : {3, 4, 5}) {
                if (depth > kMtpDrafts) continue;
                (void)get_or_capture_graph(1, depth + 1, max_keys);
                if (fused_verify_draft_) {
                    (void)get_or_capture_fused_graph(depth + 1, depth, max_keys);
                }
            }
            (void)get_or_capture_mtp_graph(1, 3, max_keys);
            (void)get_or_capture_mtp_graph(2, 3, max_keys);
            (void)get_or_capture_mtp_graph(4, 3, max_keys);
            if constexpr (kMtpDrafts >= 4) {
                (void)get_or_capture_mtp_graph(1, 4, max_keys);
                (void)get_or_capture_mtp_graph(3, 4, max_keys);
                (void)get_or_capture_mtp_graph(5, 4, max_keys);
            }
            if constexpr (kMtpDrafts >= 5) {
                (void)get_or_capture_mtp_graph(1, 5, max_keys);
                (void)get_or_capture_mtp_graph(4, 5, max_keys);
                (void)get_or_capture_mtp_graph(6, 5, max_keys);
            }
            if (spec_tree_mode_ != k::SpecTreeMode::Off) {
                (void)get_or_capture_tree_graph(6, max_keys);
                (void)get_or_capture_tree_graph(7, max_keys);
                (void)get_or_capture_mtp_pass0_graph(1, max_keys);
                (void)get_or_capture_mtp_pass0_graph(4, max_keys);
                (void)get_or_capture_mtp_tail_tree_graph(6, max_keys);
                (void)get_or_capture_mtp_tail_tree_graph(7, max_keys);
                (void)get_or_capture_mtp_tail_lin_graph(3, max_keys);
            }
        }
        if (max_running_ >= 2 && rt_.has_mtp()) {
            (void)get_or_capture_graph(2, 3, max_keys);
            (void)get_or_capture_graph(2, 4, max_keys);
            for (int32_t depth : {2, 3}) {
                (void)get_or_capture_mtp_batch_graph(2, 0, depth, max_keys);
                (void)get_or_capture_mtp_batch_graph(2, 1, depth, max_keys);
            }
        }
        if (max_running_ >= 4 && rt_.has_mtp()) {
            (void)get_or_capture_graph(4, 2, max_keys);
            (void)get_or_capture_graph(4, 3, max_keys);
            for (int32_t depth : {1, 2}) {
                (void)get_or_capture_mtp_batch_graph(4, 0, depth, max_keys);
                (void)get_or_capture_mtp_batch_graph(4, 1, depth, max_keys);
            }
        }
    }

    // Capture hot single-user decode (1,1), MTP verify (1,2..kMtpDrafts+1), and MTP draft graphs
    // at dense_k (2048).
    (void)get_or_capture_graph(1, 1, dense_k);
    if (rt_.has_mtp()) {
        // The draft depth can change between rounds. A round commits at most depth + 1 tokens.
        for (int32_t depth = 1; depth <= kMtpDrafts; ++depth) {
            (void)get_or_capture_graph(1, depth + 1, dense_k);
            if (fused_verify_draft_) {
                (void)get_or_capture_fused_graph(depth + 1, depth, dense_k);
            }
            for (int32_t c = 1; c <= depth + 1; ++c) {
                (void)get_or_capture_mtp_graph(c, depth, dense_k);
            }
        }
        if (fused_verify_draft_) {
            (void)get_or_capture_fused_graph(1, 2, dense_k);
            (void)get_or_capture_fused_graph(1, 3, dense_k);
        }
        if (spec_tree_mode_ != k::SpecTreeMode::Off) {
            for (int32_t M : {5, 6, 7}) {
                (void)get_or_capture_tree_graph(M, dense_k);
                (void)get_or_capture_mtp_tail_tree_graph(M, dense_k);
            }
            for (int32_t c = 1; c <= 4; ++c) {
                (void)get_or_capture_mtp_pass0_graph(c, dense_k);
            }
            for (int32_t depth = 2; depth <= kMtpDrafts; ++depth) {
                (void)get_or_capture_mtp_tail_lin_graph(depth, dense_k);
            }
        }
    }
    if (max_running_ >= 2) {
        (void)get_or_capture_graph(2, 1, dense_k);
        if (rt_.has_mtp()) {
            (void)get_or_capture_graph(2, 3, dense_k);
            (void)get_or_capture_graph(2, 4, dense_k);
            for (int32_t depth : {2, 3}) {
                (void)get_or_capture_mtp_batch_graph(2, 0, depth, dense_k);
                (void)get_or_capture_mtp_batch_graph(2, 1, depth, dense_k);
            }
        }
    }
    if (max_running_ >= 4 && rt_.has_mtp()) {
        (void)get_or_capture_graph(4, 2, dense_k);
        (void)get_or_capture_graph(4, 3, dense_k);
        for (int32_t depth : {1, 2}) {
            (void)get_or_capture_mtp_batch_graph(4, 0, depth, dense_k);
            (void)get_or_capture_mtp_batch_graph(4, 1, depth, dense_k);
        }
    }
    if (max_running_ >= 8 && rt_.has_mtp()) {
        (void)get_or_capture_graph(8, 2, dense_k);
        (void)get_or_capture_mtp_batch_graph(8, 0, 1, dense_k);
        (void)get_or_capture_mtp_batch_graph(8, 1, 1, dense_k);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
}

bool BatchStepRunner::try_run_single_tree_verify_and_draft(const BatchDecodeEntry& e,
                                                           BatchDecodeOutput& r) {
    if (spec_tree_mode_ == k::SpecTreeMode::Off || !rt_.has_mtp()) return false;
    if (e.active_slot < 0 || e.active_slot >= max_running_) return false;
    if (!slot_has_tree_[static_cast<std::size_t>(e.active_slot)]) return false;
    if (!e.enable_mtp || e.forced_token >= 0 || e.forced_count != 0) return false;
    if (!e.override_drafts.empty()) return false;
    if (e.sampling.target_filter.size > 0) return false;
    for (const uint32_t* m : e.local_logit_masks) {
        if (m != nullptr) return false;
    }
    if (!k::spec_tree_should_dispatch(spec_tree_mode_, e.sampling.temperature, false, 0)) {
        return false;
    }

    auto tree       = slot_mtp_tree_[static_cast<std::size_t>(e.active_slot)];
    const int32_t M = tree.num_nodes;
    if (M < 5 || M > k::kSpecTreeMaxNodes) return false;
    if (e.max_valid_drafts >= 0 && e.max_valid_drafts < tree.max_depth) return false;

    const int32_t cap = rt_.state().capacity();
    int32_t remaining = cap - e.pos0;
    if (e.remaining_output_tokens >= 0) {
        remaining = std::min(remaining, e.remaining_output_tokens);
    }
    if (remaining < 7 || e.pos0 < 0 || e.pos0 + M > cap) return false;

    const int32_t valid_pages = rt_.state().slot_valid_pages(e.active_slot);
    const int32_t max_pos =
        (valid_pages > 0) ? std::min(cap, valid_pages * k::kDsaPageTokens) : cap;
    if (e.pos0 + M > max_pos) return false;

    const int32_t max_keys = k::select_mtp_keys_bucket(e.pos0 + M, cap);

    // Capture BEFORE timing and populating tree_in_host_ so capture never inflates SpecPolicy EMA.
    DecodeGraphExecutable* g = use_graphs_ ? &get_or_capture_tree_graph(M, max_keys) : nullptr;

    const auto t0 = std::chrono::steady_clock::now();

    tree.tokens[0]    = e.anchor;
    tree.active_slot  = e.active_slot;
    tree.pos0         = e.pos0;
    tree_in_host_->tree      = tree;
    tree_in_host_->cfg       = e.sampling;
    tree_in_host_->cfg.seed  = e.seed;
    tree_in_host_->seq_step  = rt_.next_seq();
    tree_in_host_->eos_token = e.eos_token;
    for (int32_t i = 0; i < k::kSpecTreeMaxNodes; ++i) {
        tree_in_host_->positions[i] = (i < M) ? (e.pos0 + i) : -1;
    }

    cudaStream_t s = rt_.stream();
    if (g != nullptr) {
        g->launch(s);
    } else {
        enqueue_tree_step_graph(M, max_keys, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const auto t_after_verify = std::chrono::steady_clock::now();
    const double verify_ms =
        std::chrono::duration<double, std::milli>(t_after_verify - t0).count();

    slot_has_tree_[static_cast<std::size_t>(e.active_slot)] = 0u;

    const int32_t cnt = out_host_->licensed_count[0];
    r                 = BatchDecodeOutput{};
    r.licensed_count  = cnt;
    r.accepted        = out_host_->accepted[0];
    r.offered         = tree.max_depth;
    r.forced          = 0;
    r.anchor          = out_host_->anchor[0];
    r.used_mtp        = true;
    r.used_override   = false;
    for (int32_t j = 0; j < cnt && j < kStepMaxTokens; ++j) {
        r.licensed[static_cast<std::size_t>(j)] = out_host_->licensed[j];
    }

    const int32_t rem_after = remaining - cnt;
    const bool hit_eos      = cnt > 0 && r.licensed[static_cast<std::size_t>(cnt - 1)] == e.eos_token;
    const bool refresh      = e.enable_mtp && rt_.has_mtp() && !hit_eos && cnt > 0 && rem_after > 0;
    r.allow_gen_end_checkpoint = !rt_.has_mtp() || refresh || cnt == 1;
    if (rt_.has_mtp() && r.allow_gen_end_checkpoint && cnt > 0 &&
        (e.pos0 + cnt) % k::kDsaPageTokens == 0) {
        const auto row = static_cast<std::size_t>(e.active_slot) * kStepMaxTokens + cnt - 1;
        CUDA_CHECK(cudaMemcpyAsync(rt_.slot_last_hidden(e.active_slot),
                                   slot_mtp_hidden_dev_ + row * kHidden,
                                   kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s));
    }

    const auto t_draft0 = std::chrono::steady_clock::now();
    int32_t drafted_dep = 0;
    if (refresh) {
        const int32_t requested = e.next_mtp_drafts >= 0 ? e.next_mtp_drafts : e.max_valid_drafts;
        const int32_t next_dep  = std::min(requested >= 0 ? requested : kMtpDrafts, rem_after - 1);
        run_mtp_draft_slot(e.active_slot, e.pos0, cnt, r.tokens(), e.sampling, e.seed, next_dep,
                           /*allow_tree=*/rem_after >= 7, e.eos_token);
        drafted_dep = slot_mtp_count_[static_cast<std::size_t>(e.active_slot)];
    } else {
        clear_slot_drafts(e.active_slot);
    }
    const auto t_end      = std::chrono::steady_clock::now();
    const double draft_ms = refresh
                                ? std::chrono::duration<double, std::milli>(t_end - t_draft0).count()
                                : 0.0;

    r.seconds         = std::chrono::duration<double>(t_end - t0).count();
    r.verify_ms       = verify_ms;
    r.draft_ms        = draft_ms;
    r.verified_drafts = M - 1;
    r.drafted_depth   = drafted_dep;
    r.max_keys_bucket = max_keys;
    return true;
}

bool BatchStepRunner::try_run_single_verify_and_mtp_draft(const BatchDecodeEntry& e,
                                                          BatchDecodeOutput& r) {
    if (!fused_verify_draft_ || !rt_.has_mtp()) return false;
    if (e.active_slot < 0 || e.active_slot >= max_running_) return false;
    if (!e.enable_mtp || e.forced_token >= 0) return false;
    if (e.sampling.target_filter.size > 0) return false;
    for (const uint32_t* m : e.local_logit_masks) {
        if (m != nullptr) return false;
    }
    if (e.forced_count < 0) {
        throw std::invalid_argument("BatchStepRunner::step: negative forced_count");
    }
    if (e.forced_count > 0 && e.override_drafts.empty() && e.max_valid_drafts >= 0 &&
        e.forced_count > e.max_valid_drafts) {
        throw std::invalid_argument(
            "BatchStepRunner::step: forced_count exceeds max_valid_drafts");
    }

    const int32_t cap = rt_.state().capacity();
    int32_t remaining = cap - e.pos0;
    if (e.remaining_output_tokens >= 0) {
        remaining = std::min(remaining, e.remaining_output_tokens);
    }

    std::array<int32_t, kStepMaxTokens> drafts{};
    int32_t draft_count = 0;
    bool use_mtp        = false;
    bool use_override   = false;
    if (!e.override_drafts.empty()) {
        const int32_t n = std::min<int32_t>(static_cast<int32_t>(e.override_drafts.size()),
                                            kStepMaxTokens - 1);
        for (int32_t j = 0; j < n; ++j) {
            drafts[static_cast<std::size_t>(j)] = e.override_drafts[static_cast<std::size_t>(j)];
        }
        draft_count  = n;
        use_override = true;
    } else if (slot_mtp_count_[static_cast<std::size_t>(e.active_slot)] > 0) {
        int32_t n = slot_mtp_count_[static_cast<std::size_t>(e.active_slot)];
        if (e.max_valid_drafts >= 0) n = std::min(n, e.max_valid_drafts);
        n = std::clamp(n, 0, kMtpDrafts);
        const auto& cached = slot_mtp_drafts_[static_cast<std::size_t>(e.active_slot)];
        for (int32_t j = 0; j < n; ++j) {
            drafts[static_cast<std::size_t>(j)] = cached[static_cast<std::size_t>(j)];
        }
        draft_count = n;
        use_mtp     = (n > 0);
    }
    draft_count = std::min(draft_count, std::max(0, remaining - 1));
    if (e.forced_count > draft_count) {
        throw std::invalid_argument(
            "BatchStepRunner::step: forced_count exceeds verified draft count");
    }
    if (draft_count == 0) {
        use_mtp      = false;
        use_override = false;
    }

    const int32_t W         = 1 + draft_count;
    const int32_t requested = e.next_mtp_drafts >= 0 ? e.next_mtp_drafts : e.max_valid_drafts;
    const int32_t depth     = std::clamp(requested >= 0 ? requested : kMtpDrafts, 0, kMtpDrafts);
    if (depth <= 0) return false;

    // Guarantee that for EVERY possible commit_count in [1..W]:
    //   - remaining_after = remaining - cnt >= depth + 1 (depth never gets clamped)
    //   - d0 + 1 <= pos0 + W < cap
    //   - dpos[depth - 1] < max_pos <= valid_pages * 64 (every page MTP accesses is mapped)
    //   - verify_max_keys == mtp_max_keys (no DSA bucket transition inside the fused graph)
    if (remaining - W - 1 < depth) return false;
    if (e.pos0 < 0 || e.pos0 + W >= cap) return false;
    const int32_t valid_pages = rt_.state().slot_valid_pages(e.active_slot);
    const int32_t max_pos =
        (valid_pages > 0) ? std::min(cap, valid_pages * k::kDsaPageTokens) : cap;
    if (e.pos0 + W + depth - 1 > max_pos) return false;

    const int32_t verify_max_keys = k::select_mtp_keys_bucket(e.pos0 + W, cap);
    const int32_t mtp_max_keys    = k::select_mtp_keys_bucket(e.pos0 + W + depth - 1, cap);
    if (verify_max_keys != mtp_max_keys) return false;
    const int32_t max_keys = verify_max_keys;

    // Capture BEFORE timing and populating in_host_ / mtp_in_host_ because first-time capture
    // seeds dummies and should not inflate SpecPolicy step timing.
    DecodeGraphExecutable* g =
        use_graphs_ ? &get_or_capture_fused_graph(W, depth, max_keys) : nullptr;

    const auto t0 = std::chrono::steady_clock::now();

    in_host_->active_slots[0]  = e.active_slot;
    in_host_->pos0[0]          = e.pos0;
    in_host_->forced_tokens[0] = -1;
    in_host_->forced_count[0]  = e.forced_count;
    in_host_->draft_counts[0]  = draft_count;
    in_host_->draft_kind[0]    = use_mtp ? 1 : 0;
    in_host_->enable_mtp[0]    = 1;
    in_host_->seq_steps[0]     = rt_.next_seq();
    in_host_->cfgs[0]          = e.sampling;
    in_host_->cfgs[0].seed     = e.seed;
    in_host_->head_tiles.select(nullptr, 0);

    in_host_->tokens[0]       = e.anchor;
    in_host_->positions[0]    = e.pos0;
    in_host_->drafts[0]       = (draft_count > 0) ? drafts[0] : 0;
    in_host_->mask_row_idx[0] = -1;
    for (int32_t j = 1; j < W; ++j) {
        in_host_->tokens[j]       = drafts[static_cast<std::size_t>(j - 1)];
        in_host_->positions[j]    = e.pos0 + j;
        in_host_->drafts[j]       = (j < draft_count) ? drafts[static_cast<std::size_t>(j)] : 0;
        in_host_->mask_row_idx[j] = -1;
    }

    mtp_in_host_->draw_ctr = rt_.next_seq();
    std::memset(fused_timing_host_, 0, sizeof(FusedStepTimingDev));

    cudaStream_t s = rt_.stream();
    if (g != nullptr) {
        g->launch(s);
    } else {
        enqueue_fused_verify_mtp_graph(W, depth, max_keys, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const auto t_end = std::chrono::steady_clock::now();

    const int32_t cnt = out_host_->licensed_count[0];
    r                 = BatchDecodeOutput{};
    r.licensed_count  = cnt;
    r.accepted        = out_host_->accepted[0];
    r.offered         = draft_count;
    r.forced          = e.forced_count;
    r.anchor          = out_host_->anchor[0];
    r.used_mtp        = use_mtp;
    r.used_override   = use_override;
    for (int32_t j = 0; j < cnt && j < kStepMaxTokens; ++j) {
        r.licensed[static_cast<std::size_t>(j)] = out_host_->licensed[j];
    }

    const bool hit_eos         = cnt > 0 && r.licensed[static_cast<std::size_t>(cnt - 1)] == e.eos_token;
    r.allow_gen_end_checkpoint = true;
    if (cnt > 0 && (e.pos0 + cnt) % k::kDsaPageTokens == 0) {
        const auto row = static_cast<std::size_t>(e.active_slot) * kStepMaxTokens + cnt - 1;
        CUDA_CHECK(cudaMemcpyAsync(rt_.slot_last_hidden(e.active_slot),
                                   slot_mtp_hidden_dev_ + row * kHidden,
                                   kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s));
    }

    if (!hit_eos && cnt > 0) {
        for (int32_t d = 0; d < depth; ++d) {
            slot_mtp_drafts_[static_cast<std::size_t>(e.active_slot)][static_cast<std::size_t>(d)] =
                mtp_out_host_->drafts[d];
        }
        slot_mtp_count_[static_cast<std::size_t>(e.active_slot)] = depth;
        slot_has_tree_[static_cast<std::size_t>(e.active_slot)]  = 0u;
    } else {
        slot_mtp_count_[static_cast<std::size_t>(e.active_slot)] = 0;
        slot_has_tree_[static_cast<std::size_t>(e.active_slot)]  = 0u;
    }

    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
    const uint64_t ts     = fused_timing_host_->t_start_ns;
    const uint64_t tm     = fused_timing_host_->t_mid_ns;
    const uint64_t te     = fused_timing_host_->t_end_ns;
    double verify_ms      = total_ms;
    double draft_ms       = 0.0;
    if (!hit_eos && cnt > 0) {
        if (te > tm && tm >= ts) {
            const double gpu_v   = static_cast<double>(tm - ts) * 1e-6;
            const double gpu_d   = static_cast<double>(te - tm) * 1e-6;
            const double gpu_tot = gpu_v + gpu_d;
            if (gpu_tot > 0.0 && gpu_tot <= total_ms) {
                draft_ms  = gpu_d;
                verify_ms = total_ms - gpu_d;
            } else if (gpu_tot > 0.0) {
                verify_ms = total_ms * (gpu_v / gpu_tot);
                draft_ms  = total_ms * (gpu_d / gpu_tot);
            }
        } else {
            draft_ms  = std::min(total_ms * 0.25, 0.55 * static_cast<double>(depth));
            verify_ms = std::max(0.05, total_ms - draft_ms);
        }
    }

    r.seconds         = total_ms * 1e-3;
    r.verify_ms       = verify_ms;
    r.draft_ms        = draft_ms;
    r.verified_drafts = W - 1;
    r.drafted_depth   = (!hit_eos && cnt > 0) ? depth : 0;
    r.max_keys_bucket = max_keys;
    return true;
}

BatchDecodeOutput BatchStepRunner::run_single_verify_and_mtp_draft(const BatchDecodeEntry& entry) {
    BatchDecodeOutput out{};
    if (try_run_single_tree_verify_and_draft(entry, out)) {
        return out;
    }
    if (try_run_single_verify_and_mtp_draft(entry, out)) {
        return out;
    }
    auto outs = step_two_graph(std::span<const BatchDecodeEntry>(&entry, 1));
    return outs.empty() ? BatchDecodeOutput{} : outs[0];
}

std::vector<BatchDecodeOutput> BatchStepRunner::step(std::span<const BatchDecodeEntry> entries) {
    if (entries.size() == 1) {
        BatchDecodeOutput out{};
        if (try_run_single_tree_verify_and_draft(entries[0], out)) {
            return {out};
        }
        if (try_run_single_verify_and_mtp_draft(entries[0], out)) {
            return {out};
        }
    }
    return step_two_graph(entries);
}

std::vector<BatchDecodeOutput> BatchStepRunner::step_two_graph(
    std::span<const BatchDecodeEntry> entries) {
    const int32_t B = static_cast<int32_t>(entries.size());
    if (B <= 0) return {};
    if (B > max_running_) {
        throw std::invalid_argument("BatchStepRunner::step: batch exceeds max_running");
    }

    // Determine effective draft plan for each sequence and unified verify width T_bucket.
    struct PlanItem {
        std::array<int32_t, kStepMaxTokens> drafts{};
        int32_t remaining   = 0;
        int32_t draft_count = 0;
        int32_t forced_cnt  = 0;
        bool use_mtp        = false;
        bool use_override   = false;
    };
    std::vector<PlanItem> plans(static_cast<std::size_t>(B));

    int32_t max_drafts = 0;
    for (int32_t b = 0; b < B; ++b) {
        const auto& e = entries[static_cast<std::size_t>(b)];
        auto& p       = plans[static_cast<std::size_t>(b)];
        p.remaining = rt_.state().capacity() - e.pos0;
        if (e.remaining_output_tokens >= 0) {
            p.remaining = std::min(p.remaining, e.remaining_output_tokens);
        }
        if (e.forced_token >= 0) continue;
        if (e.forced_count < 0) {
            throw std::invalid_argument("BatchStepRunner::step: negative forced_count");
        }
        if (e.forced_count > 0 && e.override_drafts.empty() && e.max_valid_drafts >= 0 &&
            e.forced_count > e.max_valid_drafts) {
            throw std::invalid_argument(
                "BatchStepRunner::step: forced_count exceeds max_valid_drafts");
        }

        if (!e.override_drafts.empty()) {
            const int32_t n = std::min<int32_t>(static_cast<int32_t>(e.override_drafts.size()),
                                                kStepMaxTokens - 1);
            for (int32_t j = 0; j < n; ++j) p.drafts[static_cast<std::size_t>(j)] = e.override_drafts[static_cast<std::size_t>(j)];
            p.draft_count  = n;
            p.forced_cnt   = e.forced_count;
            p.use_override = true;
        } else if (e.enable_mtp && rt_.has_mtp() && e.active_slot >= 0 &&
                   slot_mtp_count_[static_cast<std::size_t>(e.active_slot)] > 0) {
            int32_t n = slot_mtp_count_[static_cast<std::size_t>(e.active_slot)];
            if (e.max_valid_drafts >= 0) n = std::min(n, e.max_valid_drafts);
            n = std::clamp(n, 0, kMtpDrafts);
            const auto& cached = slot_mtp_drafts_[static_cast<std::size_t>(e.active_slot)];
            for (int32_t j = 0; j < n; ++j) p.drafts[static_cast<std::size_t>(j)] = cached[static_cast<std::size_t>(j)];
            p.draft_count = n;
            p.forced_cnt  = e.forced_count;
            p.use_mtp     = (n > 0);
        }
        // A verify round can license every draft plus a terminal.
        p.draft_count = std::min(p.draft_count, std::max(0, p.remaining - 1));
        if (e.forced_count > p.draft_count) {
            throw std::invalid_argument(
                "BatchStepRunner::step: forced_count exceeds verified draft count");
        }
        p.forced_cnt = e.forced_count;
        if (p.draft_count == 0) {
            p.use_mtp      = false;
            p.use_override = false;
        }
        max_drafts = std::max(max_drafts, p.draft_count);
    }

    const int32_t B_bucket = select_batch_bucket(B);
    const int32_t T_bucket = 1 + max_drafts;
    int32_t max_end_pos    = 1;
    for (int32_t b = 0; b < B; ++b) {
        max_end_pos = std::max(max_end_pos,
                               entries[static_cast<std::size_t>(b)].pos0 +
                                   plans[static_cast<std::size_t>(b)].draft_count + 1);
    }
    const int32_t max_keys = k::select_mtp_keys_bucket(max_end_pos, rt_.state().capacity());

    // A forced draft prefix still needs a sampled terminal. Only forced_tokens
    // and inactive slots bypass all reads of TopK in batched_verify_accept.
    const bool compute_logits = std::any_of(entries.begin(), entries.end(), [](const auto& e) {
        return e.active_slot >= 0 && e.forced_token < 0;
    });
    // Ensure the CUDA graph is captured BEFORE timing and populating `in_host_`,
    // because first-time capture seeds `in_host_` with safe dummy slots and should not inflate
    // SpecPolicy EMA timings.
    DecodeGraphExecutable* graph_exec =
        use_graphs_ ? &get_or_capture_graph(B_bucket, T_bucket, max_keys, compute_logits) : nullptr;

    const auto t0 = std::chrono::steady_clock::now();

    // Populate zero-copy mapped host input struct.
    int32_t mask_count = 0;
    std::vector<const uint32_t*> active_masks;
    for (int32_t b = 0; b < B_bucket; ++b) {
        const int32_t base = b * T_bucket;
        if (b < B) {
            const auto& e = entries[static_cast<std::size_t>(b)];
            const auto& p = plans[static_cast<std::size_t>(b)];
            in_host_->active_slots[b]  = e.active_slot;
            in_host_->pos0[b]          = e.pos0;
            in_host_->forced_tokens[b] = e.forced_token;
            in_host_->forced_count[b]  = p.forced_cnt;
            in_host_->draft_counts[b]  = p.draft_count;
            in_host_->draft_kind[b]    = p.use_mtp ? 1 : 0;
            in_host_->enable_mtp[b]    = (e.enable_mtp && rt_.has_mtp()) ? 1 : 0;
            in_host_->seq_steps[b]     = rt_.next_seq();
            in_host_->cfgs[b]          = e.sampling;
            in_host_->cfgs[b].seed     = e.seed;

            in_host_->tokens[base]    = e.anchor;
            in_host_->positions[base] = e.pos0;
            for (int32_t j = 0; j < T_bucket; ++j) {
                if (j > 0) {
                    in_host_->tokens[base + j] =
                        (j <= p.draft_count) ? p.drafts[static_cast<std::size_t>(j - 1)] : e.anchor;
                    in_host_->positions[base + j] =
                        (j <= p.draft_count) ? (e.pos0 + j) : -1;
                }
                in_host_->drafts[base + j] =
                    (j < p.draft_count) ? p.drafts[static_cast<std::size_t>(j)] : 0;

                const uint32_t* m = static_cast<std::size_t>(j) < e.local_logit_masks.size()
                                        ? e.local_logit_masks[static_cast<std::size_t>(j)]
                                        : nullptr;
                if (m != nullptr) {
                    std::memcpy(static_cast<uint32_t*>(mask_stage_->data()) +
                                    static_cast<std::size_t>(mask_count) * mask_words_,
                                m, mask_words_ * sizeof(uint32_t));
                    in_host_->mask_row_idx[base + j] = mask_count++;
                    active_masks.push_back(m);
                } else {
                    in_host_->mask_row_idx[base + j] = -1;
                }
            }
        } else {
            in_host_->active_slots[b]  = -1;
            in_host_->pos0[b]          = -1;
            in_host_->forced_tokens[b] = -1;
            in_host_->forced_count[b]  = 0;
            in_host_->draft_counts[b]  = 0;
            in_host_->draft_kind[b]    = 0;
            in_host_->enable_mtp[b]    = 0;
            in_host_->seq_steps[b]     = 0;
            in_host_->cfgs[b]          = k::SamplingConfig{};
            for (int32_t j = 0; j < T_bucket; ++j) {
                in_host_->tokens[base + j]       = 0;
                in_host_->positions[base + j]    = -1;
                in_host_->drafts[base + j]       = 0;
                in_host_->mask_row_idx[base + j] = -1;
            }
        }
    }

    cudaStream_t s = rt_.stream();
    if (mask_count > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            mask_dev_.p, mask_stage_->data(),
            static_cast<std::size_t>(mask_count) * mask_words_ * sizeof(uint32_t),
            cudaMemcpyHostToDevice, s));
        // Only enable HeadTiles skip if EVERY active row in the batch is masked!
        // Always force exact full-vocab lm_head whenever ANY row has a sampler mask.
        if (rt_.tp_size() == 2 && static_cast<int32_t>(active_masks.size()) == B * T_bucket) {
            std::vector<uint32_t> flat(active_masks.size() * mask_words_);
            for (std::size_t i = 0; i < active_masks.size(); ++i) {
                std::memcpy(flat.data() + i * mask_words_, active_masks[i],
                            mask_words_ * sizeof(uint32_t));
            }
            in_host_->head_tiles.select(flat.data(), static_cast<int>(active_masks.size()));
        } else {
            in_host_->head_tiles.set_all_exact();
        }
    } else {
        in_host_->head_tiles.select(nullptr, 0);
    }

    // Launch CUDA-graphed or eager trunk step.
    if (graph_exec != nullptr) {
        graph_exec->launch(s);
    } else {
        enqueue_step_graph(B_bucket, T_bucket, max_keys, compute_logits, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const auto t_after_verify = std::chrono::steady_clock::now();
    const double verify_ms =
        std::chrono::duration<double, std::milli>(t_after_verify - t0).count();

    // Read verified outputs and batch multi-token MTP drafting across all active MTP slots!
    std::vector<BatchDecodeOutput> results(static_cast<std::size_t>(B));
    std::vector<MtpBatchJob> mtp_jobs;
    mtp_jobs.reserve(static_cast<std::size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
        const auto& e     = entries[static_cast<std::size_t>(b)];
        const auto& p     = plans[static_cast<std::size_t>(b)];
        auto& r           = results[static_cast<std::size_t>(b)];
        const int32_t cnt = out_host_->licensed_count[b];
        r.licensed_count  = cnt;
        r.accepted        = out_host_->accepted[b];
        r.offered         = p.draft_count;
        r.forced          = p.forced_cnt;
        r.anchor          = out_host_->anchor[b];
        r.used_mtp        = p.use_mtp;
        r.used_override   = p.use_override;
        for (int32_t j = 0; j < cnt && j < kStepMaxTokens; ++j) {
            r.licensed[static_cast<std::size_t>(j)] = out_host_->licensed[b * T_bucket + j];
        }

        const int32_t remaining = p.remaining - cnt;
        const bool hit_eos = cnt > 0 && r.licensed[static_cast<std::size_t>(cnt - 1)] == e.eos_token;
        const bool refresh = e.enable_mtp && rt_.has_mtp() && !hit_eos && cnt > 0 && remaining > 0;
        // Restore can bridge the last position from one saved hidden row.
        // A skipped multi-token refresh would leave earlier MTP rows missing.
        r.allow_gen_end_checkpoint = !rt_.has_mtp() || refresh || cnt == 1;
        if (rt_.has_mtp() && r.allow_gen_end_checkpoint && cnt > 0 &&
            (e.pos0 + cnt) % k::kDsaPageTokens == 0) {
            const auto row = static_cast<std::size_t>(e.active_slot) * kStepMaxTokens + cnt - 1;
            CUDA_CHECK(cudaMemcpyAsync(rt_.slot_last_hidden(e.active_slot),
                                       slot_mtp_hidden_dev_ + row * kHidden,
                                       kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s));
        }

        if (refresh) {
            MtpBatchJob job{};
            job.slot          = e.active_slot;
            job.mtp_start_pos = e.pos0;
            job.commit_count  = cnt;
            for (int32_t j = 0; j < cnt; ++j) job.commit_toks[static_cast<std::size_t>(j)] = r.licensed[static_cast<std::size_t>(j)];
            job.sampling = e.sampling;
            job.seed     = e.seed;
            const int32_t requested = e.next_mtp_drafts >= 0 ? e.next_mtp_drafts
                                                              : e.max_valid_drafts;
            job.depth = std::min(requested >= 0 ? requested : kMtpDrafts, remaining - 1);
            bool has_masks = false;
            for (const uint32_t* m : e.local_logit_masks) {
                if (m != nullptr) {
                    has_masks = true;
                    break;
                }
            }
            job.allow_tree = (B == 1) && (spec_tree_mode_ != k::SpecTreeMode::Off) && !has_masks &&
                             (e.forced_token < 0) && (e.forced_count == 0) &&
                             e.override_drafts.empty() && (e.sampling.target_filter.size == 0) &&
                             (remaining >= 7);
            job.eos_token = e.eos_token;
            mtp_jobs.push_back(job);
        } else if (e.active_slot >= 0 && e.active_slot < max_running_) {
            slot_mtp_count_[static_cast<std::size_t>(e.active_slot)] = 0;
            slot_has_tree_[static_cast<std::size_t>(e.active_slot)]  = 0u;
        }
    }
    const auto t_draft0       = std::chrono::steady_clock::now();
    int32_t batch_draft_depth = 0;
    if (!mtp_jobs.empty()) {
        batch_draft_depth = run_mtp_draft_batch(mtp_jobs);
    }
    const auto t_end      = std::chrono::steady_clock::now();
    const double draft_ms = mtp_jobs.empty()
                                ? 0.0
                                : std::chrono::duration<double, std::milli>(t_end - t_draft0).count();
    const double secs     = std::chrono::duration<double>(t_end - t0).count();
    for (auto& r : results) {
        r.seconds         = secs;
        r.verify_ms       = verify_ms;
        r.draft_ms        = draft_ms;
        r.verified_drafts = T_bucket - 1;
        r.drafted_depth   = batch_draft_depth;
        r.max_keys_bucket = max_keys;
    }
    return results;
}

}  // namespace chonkengine::model
