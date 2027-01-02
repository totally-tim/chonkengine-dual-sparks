#include "model/batch_step_runner.h"

#include "core/decode_graph.h"

#include "comm/allreduce_kernels.cuh"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dsa/dsa.h"
#include "kernels/dsa/dsa_plan.h"
#include "kernels/gdp/gdp.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_workspace.h"
#include "kernels/mtp/mtp.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace chonkengine::model {
namespace {

using namespace chonkengine::dims;
namespace k = chonkengine::kernels;

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

// Small RDMA slot (1 MiB) holds up to 170 BF16 rows of width kHidden (3072 * 2 = 6144 B/row).
constexpr int32_t kSmallSlotMaxMtpRows = 170;

constexpr int32_t kTargetVerifyK = k::kSamplerCandidateCap;

bool parse_env_bool(const char* name, bool default_val) noexcept {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return default_val;
    const std::string_view v(raw);
    if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF") return false;
    if (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON") return true;
    return default_val;
}

unsigned long long graph_instantiate_flags() noexcept {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    return graph_node_priority_enabled() ? cudaGraphInstantiateFlagUseNodePriority : 0ull;
#else
    return 0ull;
#endif
}

float parse_env_float(const char* name, float default_val, float lo, float hi) noexcept {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return default_val;
    char* end = nullptr;
    const float v = std::strtof(raw, &end);
    if (end == raw || !std::isfinite(v)) return default_val;
    return std::clamp(v, lo, hi);
}

int32_t parse_env_int(const char* name, int32_t default_val, int32_t lo, int32_t hi) noexcept {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return default_val;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw) return default_val;
    return static_cast<int32_t>(std::clamp<long>(v, lo, hi));
}

k::SpecTreeMode parse_spec_tree_mode(const char* name) noexcept {
    // Default Auto: 1-graph fused conditional Tree-4 (2+1) / Tree-3 (1+1) on B=1 greedy/low-temp
    // (temp <= 0.35) with 0.0000 KL and zero inter-graph sync; override with 0|off|auto|1|all.
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return k::SpecTreeMode::Auto;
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
    return k::SpecTreeMode::Auto;
}

const char* spec_tree_mode_name(k::SpecTreeMode m) noexcept {
    switch (m) {
        case k::SpecTreeMode::Off:  return "off";
        case k::SpecTreeMode::Auto: return "auto";
        case k::SpecTreeMode::All:  return "all";
    }
    return "auto";
}

struct RunnerInitFlags {
    std::uint8_t fused_verify_draft       = 0u;
    std::uint8_t fused_batch_verify_draft = 0u;
    std::uint8_t spec_tree_mode           = 0u;
    std::uint8_t cond_graph               = 0u;
    std::uint8_t spec_tree_max_m          = 4u;
    std::uint8_t lookup_graft_enabled     = 1u;
    float early_exit_min_reach            = 0.22f;
    float spec_tree_auto_max_temp         = k::kSpecTreeAutoMaxTemp;
    float tree_draft_temp_scale           = 1.0f;
};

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

inline bool has_allowlist_filter(const k::SamplingConfig& cfg) noexcept {
    return cfg.target_filter.size > 0 && !cfg.target_filter.exclude;
}

inline bool requires_exact_head(const k::SamplingConfig& cfg) noexcept {
    return cfg.needs_exact_logits(k::kSamplerCandidateCap);
}

inline bool weights_support_screened_t5_plus(const ModelWeights& weights) noexcept {
    return weights.screened_head() && weights.lm_head().lowbit_max_t >= 8;
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
template <typename NodeOutT, typename GraphT, typename DepsT, typename ParamsT>
inline cudaError_t add_graph_node_compat(NodeOutT* node_out, GraphT graph, const DepsT* deps,
                                         std::size_t num_deps, ParamsT* params) {
    if constexpr (requires { cudaGraphAddNode(node_out, graph, deps, nullptr, num_deps, params); }) {
        return cudaGraphAddNode(node_out, graph, deps, nullptr, num_deps, params);
    } else {
        return cudaGraphAddNode(node_out, graph, deps, num_deps, params);
    }
}
#endif

inline void log_cleanup_err(const char* op, cudaError_t err) noexcept {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "BatchStepRunner cleanup failed during %s: %s: %s\n", op,
                     cudaGetErrorName(err), cudaGetErrorString(err));
    }
}

}  // namespace

// -----------------------------------------------------------------------------
// CondGraphExecutable RAII implementation
// -----------------------------------------------------------------------------

BatchStepRunner::CondGraphExecutable::~CondGraphExecutable() { reset(); }

BatchStepRunner::CondGraphExecutable::CondGraphExecutable(CondGraphExecutable&& other) noexcept
    : graph(other.graph), exec(other.exec) {
    other.graph = nullptr;
    other.exec  = nullptr;
}

BatchStepRunner::CondGraphExecutable& BatchStepRunner::CondGraphExecutable::operator=(
    CondGraphExecutable&& other) noexcept {
    if (this == &other) return *this;
    reset();
    graph       = other.graph;
    exec        = other.exec;
    other.graph = nullptr;
    other.exec  = nullptr;
    return *this;
}

void BatchStepRunner::CondGraphExecutable::launch(cudaStream_t s) {
    if (exec == nullptr) {
        throw std::logic_error("CondGraphExecutable::launch on uninitialized executable");
    }
    CUDA_CHECK(cudaGraphLaunch(exec, s));
}

void BatchStepRunner::CondGraphExecutable::reset() noexcept {
    if (exec != nullptr) {
        log_cleanup_err("cudaGraphExecDestroy", cudaGraphExecDestroy(exec));
        exec = nullptr;
    }
    if (graph != nullptr) {
        log_cleanup_err("cudaGraphDestroy", cudaGraphDestroy(graph));
        graph = nullptr;
    }
}

// -----------------------------------------------------------------------------
// BatchStepRunner lifecycle
// -----------------------------------------------------------------------------

BatchStepRunner::BatchStepRunner(ModelRuntime& rt, bool use_graphs)
    : rt_(rt),
      use_graphs_(use_graphs),
      fused_verify_draft_(parse_env_bool("CHONKENGINE_FUSED_VERIFY_DRAFT", true)),
      fused_batch_verify_draft_(parse_env_bool("CHONKENGINE_FUSED_BATCH_VERIFY_DRAFT", true)),
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
      cond_graph_(parse_env_bool("CHONKENGINE_COND_GRAPH", true)),
#else
      cond_graph_(parse_env_bool("CHONKENGINE_COND_GRAPH", false)),
#endif
      lookup_graft_enabled_(parse_env_bool("CHONKENGINE_LOOKUP_GRAFT", true)),
      early_exit_min_reach_(parse_env_float("CHONKENGINE_MTP_EARLY_EXIT_THRESH", 0.22f, 0.0f, 0.95f)),
      spec_tree_auto_max_temp_(parse_env_float("CHONKENGINE_SPEC_TREE_MAX_TEMP",
                                               k::kSpecTreeAutoMaxTemp, 0.0f, 4.0f)),
      tree_draft_temp_scale_(parse_env_float("CHONKENGINE_MTP_TREE_DRAFT_TEMP_SCALE", 1.0f, 0.0f, 2.0f)),
      spec_tree_max_m_(parse_env_int("CHONKENGINE_SPEC_TREE_MAX_M", 4, 4, 7)),
      spec_tree_mode_(parse_spec_tree_mode("CHONKENGINE_SPEC_TREE")),
      max_running_(rt.state().max_running()) {
    if (max_running_ < 1 || max_running_ > kMaxBatchSeqs) {
        throw std::invalid_argument("BatchStepRunner: max_running must be in [1, 32]");
    }
    if (rt_.tp_size() > 1 && rt_.comm() != nullptr) {
        // Keep Rank 0 and Rank 1 strictly synchronized on ALL graph/tree/early-exit flags
        // even if env vars are set only on Rank 0.
        RunnerInitFlags flags{
            .fused_verify_draft       = static_cast<std::uint8_t>(fused_verify_draft_ ? 1u : 0u),
            .fused_batch_verify_draft = static_cast<std::uint8_t>(fused_batch_verify_draft_ ? 1u : 0u),
            .spec_tree_mode           = static_cast<std::uint8_t>(spec_tree_mode_),
            .cond_graph               = static_cast<std::uint8_t>(cond_graph_ ? 1u : 0u),
            .spec_tree_max_m          = static_cast<std::uint8_t>(spec_tree_max_m_),
            .lookup_graft_enabled     = static_cast<std::uint8_t>(lookup_graft_enabled_ ? 1u : 0u),
            .early_exit_min_reach     = early_exit_min_reach_,
            .spec_tree_auto_max_temp  = spec_tree_auto_max_temp_,
            .tree_draft_temp_scale    = tree_draft_temp_scale_,
        };
        if (rt_.tp_rank() == 0) {
            rt_.comm()->send_control(&flags, sizeof(flags));
        } else {
            rt_.comm()->recv_control(&flags, sizeof(flags));
            fused_verify_draft_       = (flags.fused_verify_draft != 0u);
            fused_batch_verify_draft_ = (flags.fused_batch_verify_draft != 0u);
            spec_tree_mode_           = static_cast<k::SpecTreeMode>(flags.spec_tree_mode);
            cond_graph_               = (flags.cond_graph != 0u);
            spec_tree_max_m_          = std::clamp<int32_t>(flags.spec_tree_max_m, 4, 7);
            lookup_graft_enabled_     = (flags.lookup_graft_enabled != 0u);
            early_exit_min_reach_     = std::clamp(flags.early_exit_min_reach, 0.0f, 0.95f);
            spec_tree_auto_max_temp_  = std::clamp(flags.spec_tree_auto_max_temp, 0.0f, 4.0f);
            tree_draft_temp_scale_    = std::clamp(flags.tree_draft_temp_scale, 0.0f, 2.0f);
        }
    }
    // Create GDP fold stream/events with rollback guard so throwing later in ctor never leaks them.
    struct CudaHandleRollback {
        cudaStream_t& stream;
        cudaEvent_t& fork_ev;
        cudaEvent_t& join_ev;
        bool armed = true;
        ~CudaHandleRollback() noexcept {
            if (!armed) return;
            if (join_ev != nullptr) { (void)cudaEventDestroy(join_ev); join_ev = nullptr; }
            if (fork_ev != nullptr) { (void)cudaEventDestroy(fork_ev); fork_ev = nullptr; }
            if (stream != nullptr) { (void)cudaStreamDestroy(stream); stream = nullptr; }
        }
    } handle_rollback{gdp_fold_stream_, gdp_fold_fork_ev_, gdp_fold_join_ev_};
    if (graph_node_priority_enabled()) {
        int least_prio    = 0;
        int greatest_prio = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
        CUDA_CHECK(
            cudaStreamCreateWithPriority(&gdp_fold_stream_, cudaStreamNonBlocking, least_prio));
    } else {
        CUDA_CHECK(cudaStreamCreateWithFlags(&gdp_fold_stream_, cudaStreamNonBlocking));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&gdp_fold_fork_ev_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&gdp_fold_join_ev_, cudaEventDisableTiming));

    if (rt_.tp_rank() == 0 && rt_.has_mtp()) {
        spdlog::info(
            "BatchStepRunner: cond 1-graph {}, fused B=1 verify+MTP {}, fused B>=2 verify+MTP {}, "
            "spec tree {} (max M={}), 0-KL early-exit thresh {:.2f}, target K={} / draft K={}",
            cond_graph_ ? "ON" : "OFF", fused_verify_draft_ ? "ON" : "OFF",
            (fused_verify_draft_ && fused_batch_verify_draft_) ? "ON" : "OFF",
            spec_tree_mode_name(spec_tree_mode_), spec_tree_max_m_, early_exit_min_reach_,
            kTargetVerifyK, k::kDraftSupport);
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

    // Layout CUDA-graphed + batched MTP drafting scratch (decoupled draft K = kDraftSupport = 32).
    auto layout_mtp = [&](Bump& b) {
        const std::size_t max_mtp_rows = static_cast<std::size_t>(kMaxBatchSeqs) * kStepMaxTokens;
        mtp_in_dev_           = b.alloc<MtpStepInDev>(1);
        mtp_tail_in_dev_      = b.alloc<MtpTreeTailInDev>(1);
        mtp_batch_in_dev_     = b.alloc<MtpBatchInDev>(1);
        mtp_btable_dev_       = b.alloc<int32_t>(static_cast<std::size_t>(kMaxBatchSeqs) * max_pages);
        mtp_commit_h_dev_     = b.alloc<__nv_bfloat16>(max_mtp_rows * kHidden);
        mtp_prev_h_dev_       = b.alloc<__nv_bfloat16>(static_cast<std::size_t>(kMaxBatchSeqs) * kHidden);
        mtp_cfg_dev_          = b.alloc<k::SamplingConfig>(kMaxBatchSeqs);
        mtp_drafts_dev_       = b.alloc<int32_t>(static_cast<std::size_t>(kMtpDrafts) * kMaxBatchSeqs);
        mtp_tmp_dists_dev_    = b.alloc<k::DraftDistribution>(static_cast<std::size_t>(kMtpDrafts) * kMaxBatchSeqs);
        mtp_tail_toks_dev_    = b.alloc<int32_t>(6);
        mtp_tail_dists_dev_   = b.alloc<k::DraftDistribution>(4);
        mtp_local_topk_dev_   = b.alloc<k::LocalTopKEntry>(static_cast<std::size_t>(kMaxBatchSeqs) * k::kDraftSupport);
        mtp_peer_topk_dev_    = b.alloc<k::LocalTopKEntry>(static_cast<std::size_t>(kMaxBatchSeqs) * k::kDraftSupport);
        mtp_toks_dev_         = b.alloc<int32_t>(kStepMaxTokens);
        mtp_cum_reach_dev_          = b.alloc<float>(1);
        mtp_top2_prob_dev_          = b.alloc<float>(1);
        mtp_actual_depth_dev_       = b.alloc<int32_t>(1);
        mtp_choose_tree4_dev_       = b.alloc<int32_t>(1);
        mtp_b1_dev_                 = b.alloc<int32_t>(1);
        mtp_batch_cum_reach_dev_    = b.alloc<float>(kMaxBatchSeqs);
        mtp_batch_actual_depth_dev_ = b.alloc<int32_t>(kMaxBatchSeqs);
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
    handle_rollback.armed = false;
}

BatchStepRunner::~BatchStepRunner() {
    reset_graphs();
    if (gdp_fold_join_ev_ != nullptr) {
        log_cleanup_err("cudaEventDestroy(gdp_fold_join)", cudaEventDestroy(gdp_fold_join_ev_));
        gdp_fold_join_ev_ = nullptr;
    }
    if (gdp_fold_fork_ev_ != nullptr) {
        log_cleanup_err("cudaEventDestroy(gdp_fold_fork)", cudaEventDestroy(gdp_fold_fork_ev_));
        gdp_fold_fork_ev_ = nullptr;
    }
    if (gdp_fold_stream_ != nullptr) {
        log_cleanup_err("cudaStreamSynchronize(gdp_fold)", cudaStreamSynchronize(gdp_fold_stream_));
        log_cleanup_err("cudaStreamDestroy(gdp_fold)", cudaStreamDestroy(gdp_fold_stream_));
        gdp_fold_stream_ = nullptr;
    }
    log_cleanup_err("cudaStreamSynchronize", cudaStreamSynchronize(rt_.stream()));
}

int32_t BatchStepRunner::select_batch_bucket(int32_t actual_b) noexcept {
    if (actual_b <= 1) return 1;
    if (actual_b <= 2) return 2;
    if (actual_b <= 3) return 3;
    if (actual_b <= 4) return 4;
    if (actual_b <= 6) return 6;
    if (actual_b <= 8) return 8;
    if (actual_b <= 12) return 12;
    if (actual_b <= 16) return 16;
    if (actual_b <= 24) return 24;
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

// -----------------------------------------------------------------------------
// Single-slot MTP graphs (zero redundant mtp_prev_h_dev_ copies; FR-Spec id_map)
// -----------------------------------------------------------------------------

bool BatchStepRunner::can_fuse_mtp_head(const k::SamplingConfig& cfg) const noexcept {
    return can_fuse_mtp_head_t(1, cfg);
}

bool BatchStepRunner::can_fuse_mtp_head_t(int32_t T,
                                          const k::SamplingConfig& cfg) const noexcept {
    static const bool enabled = parse_env_bool("CHONKENGINE_MTP_FUSED_HEAD", true);
    if (!enabled || T <= 0 || T > kDraftLowbitMaxT) return false;
    const auto& head = rt_.weights().mtp_lm_head();
    return head.is_nvfp4() && head.reads_lowbit(T) &&
           rt_.ws().sample_ws_bytes >= k::mtp_lm_head_topk32_workspace_bytes(T) &&
           !cfg.uses_token_counts() && cfg.target_filter.size == 0;
}

bool BatchStepRunner::can_fuse_mtp_head_batched(
    int32_t B_bucket, std::span<const BatchDecodeEntry> entries) const noexcept {
    static const bool enabled = parse_env_bool("CHONKENGINE_MTP_FUSED_HEAD", true);
    if (!enabled || B_bucket <= 0 || B_bucket > kDraftLowbitMaxT) return false;
    const auto& head = rt_.weights().mtp_lm_head();
    if (!head.is_nvfp4() || !head.reads_lowbit(B_bucket)) return false;
    if (rt_.ws().sample_ws_bytes < k::mtp_lm_head_topk32_workspace_bytes(B_bucket)) return false;
    for (const auto& e : entries) {
        if (e.sampling.uses_token_counts() || e.sampling.target_filter.size > 0) return false;
    }
    return true;
}

void BatchStepRunner::enqueue_mtp_head_topk1(bool fused_mtp_head, bool force_full_topk,
                                             cudaStream_t s) {
    auto& ws              = rt_.ws();
    auto& fwd             = rt_.forward();
    const int32_t v_local = rt_.weights().mtp_vocab_local();
    const int32_t v_off   = rt_.tp_rank() * v_local;
    const int32_t* id_map = rt_.weights().mtp_id_map();
    if (fused_mtp_head && rt_.weights().mtp_lm_head().is_nvfp4() &&
        ws.sample_ws_bytes >= k::mtp_lm_head_topk32_workspace_bytes(1)) {
        k::mtp_lm_head_nvfp4_local_topk32(ws.mtp_hid, rt_.weights().mtp_lm_head().nvfp4, v_off,
                                          id_map, mtp_local_topk_dev_, ws.sample_ws,
                                          ws.sample_ws_bytes, s, /*tokens=*/1);
        return;
    }
    fwd.mtp_lm_head(ws.mtp_hid, 1, ws.logits, s);
    if (force_full_topk) {
        auto* split_ws =
            (ws.sample_ws_bytes >= 64u * k::kDraftSupport * sizeof(unsigned long long))
                ? static_cast<unsigned long long*>(ws.sample_ws)
                : nullptr;
        k::head_local_topk(ws.logits, 1, v_local, v_off, k::kDraftSupport, mtp_cfg_dev_, nullptr,
                           mtp_local_topk_dev_, s, nullptr, split_ws, nullptr, nullptr, 0, id_map,
                           nullptr);
    } else {
        k::head_verify_topk(ws.logits, 1, v_local, v_off, k::kDraftSupport, mtp_cfg_dev_,
                            mtp_local_topk_dev_, ws.sample_ws, ws.sample_ws_bytes, s, nullptr,
                            nullptr, 1, nullptr, nullptr, id_map, nullptr);
    }
}

void BatchStepRunner::enqueue_mtp_head_topk_batched(int32_t B_bucket, bool fused_mtp_head,
                                                    cudaStream_t s) {
    auto& ws              = rt_.ws();
    auto& fwd             = rt_.forward();
    const int32_t v_local = rt_.weights().mtp_vocab_local();
    const int32_t v_off   = rt_.tp_rank() * v_local;
    const int32_t* id_map = rt_.weights().mtp_id_map();
    if (fused_mtp_head && B_bucket <= kDraftLowbitMaxT &&
        rt_.weights().mtp_lm_head().is_nvfp4() &&
        ws.sample_ws_bytes >= k::mtp_lm_head_topk32_workspace_bytes(B_bucket)) {
        k::mtp_lm_head_nvfp4_local_topk32(ws.mtp_hid, rt_.weights().mtp_lm_head().nvfp4, v_off,
                                          id_map, mtp_local_topk_dev_, ws.sample_ws,
                                          ws.sample_ws_bytes, s, /*tokens=*/B_bucket);
        return;
    }
    fwd.mtp_lm_head(ws.mtp_hid, B_bucket, ws.logits, s);
    k::head_verify_topk(ws.logits, B_bucket, v_local, v_off, k::kDraftSupport, mtp_cfg_dev_,
                        mtp_local_topk_dev_, ws.sample_ws, ws.sample_ws_bytes, s, nullptr, nullptr,
                        1, nullptr, nullptr, id_map, nullptr);
}

void BatchStepRunner::enqueue_mtp_graph(int32_t commit_count, int32_t depth, int32_t max_keys,
                                        bool fused_mtp_head, cudaStream_t s) {
    auto& ws                = rt_.ws();
    auto& st                = rt_.state();
    auto& fwd               = rt_.forward();
    const int32_t max_pages = st.max_pages_per_seq();

    step_mtp_prep(mtp_in_mapped_, mtp_in_dev_, slot_token_counts_dev_, st.block_tables_dev(),
                  max_pages, slot_mtp_hidden_dev_, mtp_btable_dev_, mtp_commit_h_dev_, mtp_cfg_dev_,
                  s);

    // Suppressed depth == 0 single-slot rows use batched=true cache_only on small RDMA slot 120
    // (safe for commit_count <= 170; single-slot d=0 is never issued twice consecutively).
    if (depth == 0) {
        fwd.run_mtp_step(mtp_in_dev_->commit_toks, mtp_commit_h_dev_, mtp_in_dev_->pos0,
                         commit_count, nullptr, max_keys, /*batched=*/true, /*B=*/1, commit_count,
                         mtp_btable_dev_, max_pages, s, /*cache_only=*/true,
                         /*last_row_only=*/false);
        return;
    }

    fwd.run_mtp_step(mtp_in_dev_->commit_toks, mtp_commit_h_dev_, mtp_in_dev_->pos0, commit_count,
                     mtp_btable_dev_, max_keys, /*batched=*/false, 1, commit_count, nullptr, 0, s,
                     /*cache_only=*/false, /*last_row_only=*/commit_count > 1);
    enqueue_mtp_head_topk1(fused_mtp_head, /*force_full_topk=*/false, s);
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

    // Depths 1..depth-1: pass ws.mtp_hid directly as prev_hidden (zero aliasing: mtp_prepare_input
    // consumes prev_hidden into ws.mtp_in before the layer writes ws.mtp_hid at the end).
    for (int32_t d = 1; d < depth; ++d) {
        fwd.run_mtp_step(&mtp_drafts_dev_[d - 1], ws.mtp_hid, &mtp_in_dev_->dpos[d], 1,
                         mtp_btable_dev_, max_keys, /*batched=*/false, 1, 1, nullptr, 0, s,
                         /*cache_only=*/false, /*last_row_only=*/false,
                         /*reuse_selected_from_prev=*/true);
        enqueue_mtp_head_topk1(fused_mtp_head, /*force_full_topk=*/false, s);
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
                                                                 int32_t max_keys,
                                                                 bool fused_mtp_head) {
    const MtpGraphKey key{commit_count, depth, max_keys, fused_mtp_head};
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
    def.capture(rt_.stream(), [&] {
        enqueue_mtp_graph(commit_count, depth, max_keys, fused_mtp_head, rt_.stream());
    });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(rt_.stream());
    return mtp_graphs_.insert(key, std::move(exec));
}

void BatchStepRunner::enqueue_mtp_pass0_graph(int32_t commit_count, int32_t max_keys,
                                              bool fused_mtp_head, cudaStream_t s) {
    auto& ws  = rt_.ws();
    auto& st  = rt_.state();
    auto& fwd = rt_.forward();

    step_mtp_prep(mtp_in_mapped_, mtp_in_dev_, slot_token_counts_dev_, st.block_tables_dev(),
                  st.max_pages_per_seq(), slot_mtp_hidden_dev_, mtp_btable_dev_, mtp_commit_h_dev_,
                  mtp_cfg_dev_, s, /*cfg_copies=*/2);

    fwd.run_mtp_step(mtp_in_dev_->commit_toks, mtp_commit_h_dev_, mtp_in_dev_->pos0, commit_count,
                     mtp_btable_dev_, max_keys, /*batched=*/false, 1, commit_count, nullptr, 0, s,
                     /*cache_only=*/false, /*last_row_only=*/commit_count > 1);

    // Stage h_0 into both row 0 and row 1 of mtp_prev_h_dev_ so either linear/Tree-4 tail (T=1)
    // or parallel Tree-5/6/7 Pass 1 (T=2: [a1, b1]) consumes it directly without extra copies.
    CUDA_CHECK(cudaMemcpyAsync(mtp_prev_h_dev_, ws.mtp_hid, kHidden * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(mtp_prev_h_dev_ + kHidden, ws.mtp_hid,
                               kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s));

    // Extract full top-K (even on greedy) so top-2 probabilities and calibrated confidence are exact.
    enqueue_mtp_head_topk1(fused_mtp_head, /*force_full_topk=*/true, s);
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
                                                                       int32_t max_keys,
                                                                       bool fused_mtp_head) {
    const MtpPass0GraphKey key{commit_count, max_keys, fused_mtp_head};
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
    def.capture(rt_.stream(), [&] {
        enqueue_mtp_pass0_graph(commit_count, max_keys, fused_mtp_head, rt_.stream());
    });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(rt_.stream());
    return mtp_pass0_graphs_.insert(key, std::move(exec));
}

void BatchStepRunner::enqueue_mtp_tail_lin_graph(int32_t depth, int32_t max_keys,
                                                 bool fused_mtp_head, cudaStream_t s) {
    auto& ws                      = rt_.ws();
    auto& fwd                     = rt_.forward();
    const k::LocalTopKEntry* peer = (rt_.tp_size() == 2) ? mtp_peer_topk_dev_ : nullptr;

    for (int32_t d = 1; d < depth; ++d) {
        // d == 1 consumes Pass 0's staged h_0 in mtp_prev_h_dev_; d >= 2 reads ws.mtp_hid directly.
        const __nv_bfloat16* prev_h = (d == 1) ? mtp_prev_h_dev_ : ws.mtp_hid;
        fwd.run_mtp_step(&mtp_drafts_dev_[d - 1], prev_h, &mtp_in_dev_->dpos[d], 1,
                         mtp_btable_dev_, max_keys, /*batched=*/false, 1, 1, nullptr, 0, s,
                         /*cache_only=*/false, /*last_row_only=*/false,
                         /*reuse_selected_from_prev=*/true);
        enqueue_mtp_head_topk1(fused_mtp_head, /*force_full_topk=*/false, s);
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
                                                                          int32_t max_keys,
                                                                          bool fused_mtp_head) {
    const MtpTailLinGraphKey key{depth, max_keys, fused_mtp_head};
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
    def.capture(rt_.stream(), [&] {
        enqueue_mtp_tail_lin_graph(depth, max_keys, fused_mtp_head, rt_.stream());
    });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(rt_.stream());
    return mtp_tail_lin_graphs_.insert(key, std::move(exec));
}

void BatchStepRunner::enqueue_mtp_tail_tree_graph(int32_t M, int32_t max_keys,
                                                  bool fused_mtp_head, cudaStream_t s) {
    auto& ws                      = rt_.ws();
    auto& fwd                     = rt_.forward();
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
    enqueue_mtp_head_topk_batched(2, fused_mtp_head, s);
    if (rt_.tp_size() == 2) {
        comm::launch_tp2_exchange_topk(
            s, rt_.comm()->device_handle(), /*slot=*/127u,
            reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
            reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), 2, k::kDraftSupport);
    }
    step_mtp_sample_from_topk(mtp_local_topk_dev_, peer, 2, k::kDraftSupport, mtp_cfg_dev_,
                              mtp_tail_in_dev_->pos_pass1, /*draft_idx=*/1,
                              mtp_tail_in_dev_->draw_ctr_1, p1_out_toks, p1_dists, s);

    // Pass 2 (M = 6 -> T = 1 [a2], M = 7 -> T = 2 [a2, b2]): reads ws.mtp_hid directly (zero D2D copy).
    if (M >= 6) {
        const int32_t T2 = (M == 7) ? 2 : 1;
        fwd.run_mtp_step(p1_out_toks, ws.mtp_hid, mtp_tail_in_dev_->pos_pass2, T2,
                         mtp_btable_dev_, max_keys, /*batched=*/false, 1, T2, nullptr, 0, s,
                         /*cache_only=*/false, /*last_row_only=*/false,
                         /*reuse_selected_from_prev=*/true, &mtp_tail_in_dev_->tree_pass2);
        enqueue_mtp_head_topk_batched(T2, fused_mtp_head, s);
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
                                                                           int32_t max_keys,
                                                                           bool fused_mtp_head) {
    const MtpTailTreeGraphKey key{M, max_keys, fused_mtp_head};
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
    def.capture(rt_.stream(), [&] {
        enqueue_mtp_tail_tree_graph(M, max_keys, fused_mtp_head, rt_.stream());
    });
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

    // Check eligibility for confidence-gated Pass-0 inspection:
    //   - Tree-4 (2+1) (M=4, works on T<=4 screened head & saves Pass 2!)
    //   - Tree-5/6/7 (unlocked when Wave D1 T<=32 screened head is active)
    //   - 0-KL q_0-stat Early-Exit (Lin-1 / Lin-2 when top1_prob indicates steep prose uncertainty)
    const bool tree_eligible =
        allow_tree && (spec_tree_mode_ != k::SpecTreeMode::Off) && (depth >= 2) &&
        (commit_count <= kStepMaxTokens) && (d0 + 2 < max_pos) &&
        (sampling.target_filter.size == 0) && !sampling.replay_seed &&
        k::spec_tree_should_dispatch(spec_tree_mode_, sampling.temperature, false, 0,
                                     spec_tree_auto_max_temp_);

    if (tree_eligible) {
        const bool screened_t5_plus =
            weights_support_screened_t5_plus(rt_.weights()) && (spec_tree_max_m_ >= 5);
        const int32_t max_nodes_allowed =
            std::min<int32_t>(spec_tree_max_m_, std::min<int32_t>(7, max_pos - d0 + 1));
        const int32_t max_span = std::max(depth, std::min<int32_t>(5, max_pos - d0));
        const int32_t max_keys = k::select_mtp_keys_bucket(d0 + max_span, cap);

        const bool fused_head    = can_fuse_mtp_head(sampling);
        const bool fused_head_t2 = can_fuse_mtp_head_t(2, sampling);

        // Pre-capture Pass 0 + Linear Tail (depth & depth=2 for Tree-4/EE) + Tree Tail graphs
        // BEFORE launching Pass 0 so a cold cache miss never clobbers Pass 0's live device state!
        DecodeGraphExecutable* g_p0 =
            use_graphs_ ? &get_or_capture_mtp_pass0_graph(commit_count, max_keys, fused_head) : nullptr;
        DecodeGraphExecutable* g_lin =
            use_graphs_ ? &get_or_capture_mtp_tail_lin_graph(depth, max_keys, fused_head) : nullptr;
        DecodeGraphExecutable* g_lin2 =
            (use_graphs_ && depth != 2) ? &get_or_capture_mtp_tail_lin_graph(2, max_keys, fused_head) : g_lin;
        DecodeGraphExecutable* g_t5 =
            (use_graphs_ && screened_t5_plus && max_nodes_allowed >= 5 &&
             (depth == 2 || d0 + 3 >= max_pos))
                ? &get_or_capture_mtp_tail_tree_graph(5, max_keys, fused_head_t2)
                : nullptr;
        DecodeGraphExecutable* g_t6 =
            (use_graphs_ && screened_t5_plus && max_nodes_allowed >= 6 && depth >= 3 &&
             d0 + 3 < max_pos)
                ? &get_or_capture_mtp_tail_tree_graph(6, max_keys, fused_head_t2)
                : nullptr;
        DecodeGraphExecutable* g_t7 =
            (use_graphs_ && screened_t5_plus && max_nodes_allowed >= 7 && depth >= 3 &&
             d0 + 4 < max_pos)
                ? &get_or_capture_mtp_tail_tree_graph(7, max_keys, fused_head_t2)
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
        mtp_in_host_->draw_ctr = sampling.replay_seed ? 0u : rt_.next_seq();
        mtp_in_host_->cfg      = sampling;
        mtp_in_host_->cfg.seed = seed;

        cudaStream_t s = rt_.stream();
        if (g_p0 != nullptr) {
            g_p0->launch(s);
        } else {
            enqueue_mtp_pass0_graph(commit_count, max_keys, fused_head, s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));

        const MtpPass0OutDev p0 = *mtp_pass0_out_host_;

        // Confidence gate depends STRICTLY on q_0's fixed distribution statistics (top1/top2
        // probabilities & IDs), never on the random draw (a1, b1) -> strictly 0.0000 KL!
        const bool ids_valid =
            (p0.a1 >= 0 && p0.b1 >= 0 && p0.b1 != p0.a1 &&
             (eos_token < 0 || (p0.top1_id != eos_token && p0.top2_id != eos_token)));
        const k::SpecTreeGateConfig gcfg =
            k::spec_tree_gate_for_context(max_keys, early_exit_min_reach_);
        const int32_t chosen_M = k::spec_tree_select_width_from_q0(
            spec_tree_mode_, p0.top1_prob, p0.top2_prob, depth, max_nodes_allowed, ids_valid,
            screened_t5_plus, gcfg);

        const bool point_mass  = !(sampling.temperature > 0.0f);
        const int32_t root_tok = commit_toks[static_cast<std::size_t>(commit_count - 1)];

        // Case 1: Tree-4 (2+1) [root, a1->a2, b1] — uses T=1 linear Pass 1 ONLY (saves Pass 2!)
        // and hits T<=4 screened lm_head! Pass 0 already sampled b1 without replacement from
        // q_0 \ {a1} and wrote q_0 into slot_tree_dists_dev_[slot*16 + 0].
        if (chosen_M == 4) {
            if (g_lin2 != nullptr) {
                g_lin2->launch(s);
            } else {
                enqueue_mtp_tail_lin_graph(2, max_keys, fused_head, s);
            }
            // Mirror q_1 (a1's DraftDistribution) from linear slot pool into tree slot pool [1].
            CUDA_CHECK(cudaMemcpyAsync(
                slot_tree_dists_dev_ +
                    static_cast<std::size_t>(slot) * k::kSpecTreeMaxNodes + 1,
                slot_mtp_dists_dev_ + static_cast<std::size_t>(slot) * kMtpDrafts + 1,
                sizeof(k::DraftDistribution), cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaStreamSynchronize(s));

            const int32_t br_a[2] = {p0.a1, mtp_out_host_->drafts[1]};
            const int32_t br_b[1] = {p0.b1};
            slot_mtp_tree_[static_cast<std::size_t>(slot)] =
                k::spec_tree_make_depth1_top2(root_tok, br_a, 2, br_b, 1, point_mass);
            slot_has_tree_[static_cast<std::size_t>(slot)] = 1u;
            slot_mtp_drafts_[static_cast<std::size_t>(slot)][0] = br_a[0];
            slot_mtp_drafts_[static_cast<std::size_t>(slot)][1] = br_a[1];
            slot_mtp_count_[static_cast<std::size_t>(slot)]     = 2;
            return;
        }

        // Case 2: Tree-5 (2+2), Tree-6 (3+2), or Tree-7 (3+3) via parallel T=2 MTP tail.
        if (chosen_M >= 5) {
            const int32_t M     = chosen_M;
            const uint32_t d1_a = sampling.replay_seed ? 0x11111111u : rt_.next_seq();
            const uint32_t d1_b = sampling.replay_seed ? 0x22222222u : rt_.next_seq();
            const uint32_t d2_a = (M >= 6) ? (sampling.replay_seed ? 0x33333333u : rt_.next_seq()) : 0u;
            const uint32_t d2_b = (M >= 7) ? (sampling.replay_seed ? 0x44444444u : rt_.next_seq()) : 0u;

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
                enqueue_mtp_tail_tree_graph(M, max_keys, fused_head_t2, s);
            }
            CUDA_CHECK(cudaStreamSynchronize(s));

            const MtpTreeTailOutDev tout = *mtp_tail_out_host_;
            const int32_t len_a          = (M >= 6) ? 3 : 2;
            const int32_t len_b          = (M == 7) ? 3 : 2;
            const int32_t br_a[3]        = {p0.a1, tout.a2, tout.a3};
            const int32_t br_b[3]        = {p0.b1, tout.b2, tout.b3};

            slot_mtp_tree_[static_cast<std::size_t>(slot)] =
                k::spec_tree_make_depth1_top2(root_tok, br_a, len_a, br_b, len_b, point_mass);
            slot_has_tree_[static_cast<std::size_t>(slot)] = 1u;

            for (int32_t d = 0; d < len_a; ++d) {
                slot_mtp_drafts_[static_cast<std::size_t>(slot)][static_cast<std::size_t>(d)] =
                    br_a[d];
            }
            slot_mtp_count_[static_cast<std::size_t>(slot)] = len_a;
            return;
        }

        // Case 3: Linear path with strictly 0-KL q_0 distribution-stat Early-Exit!
        // Never discard a1; only decide whether to launch Pass 1..depth-1 using fixed q_0 stats.
        const bool stop_at_1 =
            (early_exit_min_reach_ > 0.0f && p0.top1_prob < early_exit_min_reach_) ||
            (eos_token >= 0 && p0.top1_id == eos_token);
        if (stop_at_1) {
            slot_mtp_drafts_[static_cast<std::size_t>(slot)][0] = p0.a1;
            slot_mtp_count_[static_cast<std::size_t>(slot)]     = 1;
            slot_has_tree_[static_cast<std::size_t>(slot)]      = 0u;
            return;
        }

        int32_t eff_depth = depth;
        if (early_exit_min_reach_ > 0.0f && depth >= 3 &&
            (p0.top1_prob * p0.top1_prob) < early_exit_min_reach_) {
            eff_depth = 2;
        }
        DecodeGraphExecutable* g_lin_eff = (eff_depth == 2) ? g_lin2 : g_lin;
        if (g_lin_eff != nullptr) {
            g_lin_eff->launch(s);
        } else {
            enqueue_mtp_tail_lin_graph(eff_depth, max_keys, fused_head, s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));

        for (int32_t d = 0; d < eff_depth; ++d) {
            slot_mtp_drafts_[static_cast<std::size_t>(slot)][static_cast<std::size_t>(d)] =
                mtp_out_host_->drafts[d];
        }
        slot_mtp_count_[static_cast<std::size_t>(slot)] = eff_depth;
        slot_has_tree_[static_cast<std::size_t>(slot)]  = 0u;
        return;
    }

    // Standard single-slot MTP graph (now capturable for depth == 0 too via small slot 120!).
    const int32_t last_pos = d0 + std::max(0, depth - 1);
    const int32_t max_keys = k::select_mtp_keys_bucket(last_pos + 1, cap);
    const bool fused_head  = (depth > 0) && can_fuse_mtp_head(sampling);
    DecodeGraphExecutable* g =
        (use_graphs_ && commit_count <= kStepMaxTokens)
            ? &get_or_capture_mtp_graph(commit_count, depth, max_keys, fused_head)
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
    mtp_in_host_->draw_ctr = (depth > 0 && !sampling.replay_seed) ? rt_.next_seq() : 0u;
    mtp_in_host_->cfg      = sampling;
    mtp_in_host_->cfg.seed = seed;

    cudaStream_t s = rt_.stream();
    if (g != nullptr) {
        g->launch(s);
    } else {
        enqueue_mtp_graph(commit_count, depth, max_keys, fused_head, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));

    for (int32_t d = 0; d < depth; ++d) {
        slot_mtp_drafts_[static_cast<std::size_t>(slot)][static_cast<std::size_t>(d)] =
            mtp_out_host_->drafts[d];
    }
    slot_mtp_count_[static_cast<std::size_t>(slot)] = depth;
    slot_has_tree_[static_cast<std::size_t>(slot)]  = 0u;
}

// -----------------------------------------------------------------------------
// Batched MTP graphs:
//   - depth == 0: ONE CUDA-graphed batched cache_only pass on slot 120 (B=8 d=0 Day-1 prereq!)
//   - depth >= 1, W_c >= 2: Fused Depth-0 Stage A+B via run_mtp_step(..., last_row_only=true)!
//   - depth >= 1, d >= 1: zero redundant mtp_prev_h_dev_ D2D copies; FR-Spec id_map[]!
// -----------------------------------------------------------------------------

void BatchStepRunner::enqueue_mtp_batch_graph(int32_t B_bucket, int32_t W_c, int32_t depth,
                                              int32_t max_keys, bool fused_mtp_head,
                                              cudaStream_t s) {
    auto& ws                      = rt_.ws();
    auto& st                      = rt_.state();
    auto& fwd                     = rt_.forward();
    const int32_t max_pages       = st.max_pages_per_seq();
    const k::LocalTopKEntry* peer = (rt_.tp_size() == 2) ? mtp_peer_topk_dev_ : nullptr;

    // Case A: Batched depth == 0 cache_only refresh (slot 120 for <=170 rows, alternating large
    // slot above; ~0.14-0.20 ms @ B=8).
    if (depth == 0) {
        if (W_c <= 1) {
            step_mtp_batch_prep(mtp_batch_in_mapped_, mtp_batch_in_dev_, B_bucket, /*nt_w=*/0,
                                slot_token_counts_dev_, st.block_tables_dev(), max_pages,
                                slot_mtp_hidden_dev_, mtp_btable_dev_, mtp_commit_h_dev_,
                                mtp_prev_h_dev_, mtp_cfg_dev_, s, /*fused_stage0=*/false);
            fwd.run_mtp_step(mtp_batch_in_dev_->term_toks, mtp_prev_h_dev_,
                             mtp_batch_in_dev_->dpos[0], B_bucket, nullptr, max_keys,
                             /*batched=*/true, B_bucket, 1, mtp_btable_dev_, max_pages, s,
                             /*cache_only=*/true, /*last_row_only=*/false);
        } else {
            step_mtp_batch_prep(mtp_batch_in_mapped_, mtp_batch_in_dev_, B_bucket, W_c,
                                slot_token_counts_dev_, st.block_tables_dev(), max_pages,
                                slot_mtp_hidden_dev_, mtp_btable_dev_, mtp_commit_h_dev_,
                                mtp_prev_h_dev_, mtp_cfg_dev_, s, /*fused_stage0=*/true);
            fwd.run_mtp_step(mtp_batch_in_dev_->nt_toks, mtp_commit_h_dev_,
                             mtp_batch_in_dev_->nt_pos, B_bucket * W_c, nullptr, max_keys,
                             /*batched=*/true, B_bucket, W_c, mtp_btable_dev_, max_pages, s,
                             /*cache_only=*/true, /*last_row_only=*/false);
        }
        return;
    }

    // Case B: Batched depth >= 1 drafting.
    if (W_c <= 1) {
        step_mtp_batch_prep(mtp_batch_in_mapped_, mtp_batch_in_dev_, B_bucket, /*nt_w=*/0,
                            slot_token_counts_dev_, st.block_tables_dev(), max_pages,
                            slot_mtp_hidden_dev_, mtp_btable_dev_, mtp_commit_h_dev_,
                            mtp_prev_h_dev_, mtp_cfg_dev_, s, /*fused_stage0=*/false);
        fwd.run_mtp_step(mtp_batch_in_dev_->term_toks, mtp_prev_h_dev_, mtp_batch_in_dev_->dpos[0],
                         B_bucket, nullptr, max_keys, /*batched=*/true, B_bucket, 1,
                         mtp_btable_dev_, max_pages, s);
    } else {
        // Fused Batched Depth-0 Stage A+B: ONE batched run_mtp_step(..., last_row_only=true)
        // updates KV/indexer for all B_bucket*W_c right-aligned rows and runs attn+MoE+norm ONLY
        // on the B_bucket terminal rows into ws.mtp_hid[0..B_bucket-1]!
        step_mtp_batch_prep(mtp_batch_in_mapped_, mtp_batch_in_dev_, B_bucket, W_c,
                            slot_token_counts_dev_, st.block_tables_dev(), max_pages,
                            slot_mtp_hidden_dev_, mtp_btable_dev_, mtp_commit_h_dev_,
                            mtp_prev_h_dev_, mtp_cfg_dev_, s, /*fused_stage0=*/true);
        fwd.run_mtp_step(mtp_batch_in_dev_->nt_toks, mtp_commit_h_dev_, mtp_batch_in_dev_->nt_pos,
                         B_bucket * W_c, nullptr, max_keys, /*batched=*/true, B_bucket, W_c,
                         mtp_btable_dev_, max_pages, s, /*cache_only=*/false,
                         /*last_row_only=*/true);
    }

    enqueue_mtp_head_topk_batched(B_bucket, fused_mtp_head, s);
    if (rt_.tp_size() == 2) {
        comm::launch_tp2_exchange_topk(s, rt_.comm()->device_handle(), /*slot=*/127u,
                                       reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                                       reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_),
                                       B_bucket, k::kDraftSupport);
    }
    step_mtp_sample_from_topk(mtp_local_topk_dev_, peer, B_bucket, k::kDraftSupport, mtp_cfg_dev_,
                              mtp_batch_in_dev_->dpos[0], /*draft_idx=*/0,
                              mtp_batch_in_dev_->draw_ctr, mtp_drafts_dev_, mtp_tmp_dists_dev_, s);

    // Depths 1..depth-1: read ws.mtp_hid directly (zero redundant mtp_prev_h_dev_ D2D copies!).
    for (int32_t d = 1; d < depth; ++d) {
        fwd.run_mtp_step(mtp_drafts_dev_ + static_cast<std::size_t>(d - 1) * B_bucket, ws.mtp_hid,
                         mtp_batch_in_dev_->dpos[d], B_bucket, nullptr, max_keys, /*batched=*/true,
                         B_bucket, 1, mtp_btable_dev_, max_pages, s, /*cache_only=*/false,
                         /*last_row_only=*/false, /*reuse_selected_from_prev=*/true);
        enqueue_mtp_head_topk_batched(B_bucket, fused_mtp_head, s);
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

DecodeGraphExecutable& BatchStepRunner::get_or_capture_mtp_batch_graph(int32_t B_bucket, int32_t W_c,
                                                                       int32_t depth,
                                                                       int32_t max_keys,
                                                                       bool fused_mtp_head) {
    const MtpBatchGraphKey key{B_bucket, W_c, depth, max_keys, fused_mtp_head};
    if (auto* hit = mtp_batch_graphs_.find(key); hit != nullptr) return *hit;

    std::memset(mtp_batch_in_host_, 0, sizeof(MtpBatchInDev));
    mtp_batch_in_host_->nt_w      = W_c;
    mtp_batch_in_host_->max_depth = depth;
    for (int32_t b = 0; b < kMaxBatchSeqs; ++b) {
        mtp_batch_in_host_->slots[b] = -1;
        for (int32_t d = 0; d < kMtpDrafts; ++d) mtp_batch_in_host_->dpos[d][b] = -1;
    }
    constexpr std::size_t kNtCap = sizeof(mtp_batch_in_host_->nt_pos) / sizeof(int32_t);
    for (std::size_t i = 0; i < kNtCap; ++i) mtp_batch_in_host_->nt_pos[i] = -1;

    if (mtp_batch_graphs_.needs_eviction()) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        mtp_batch_graphs_.evict_lru();
    }

    DecodeGraphDefinition def;
    def.capture(rt_.stream(), [&] {
        enqueue_mtp_batch_graph(B_bucket, W_c, depth, max_keys, fused_mtp_head, rt_.stream());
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

    // Single job fast path (preserves Tree-4/5/6/7 + 0-KL early exit for B=1).
    if (K == 1) {
        run_one(jobs[0], jobs[0].depth);
        const int32_t slot = jobs[0].slot;
        return (slot >= 0 && slot < max_running_)
                   ? slot_mtp_count_[static_cast<std::size_t>(slot)]
                   : 0;
    }

    cudaStream_t s          = rt_.stream();
    auto& st                = rt_.state();
    const int32_t cap       = st.capacity();
    const int32_t max_pages = st.max_pages_per_seq();

    struct ResolvedJob {
        int32_t orig_idx = 0;
        int32_t depth    = 0;
        int32_t d0       = 0;
    };
    std::vector<ResolvedJob> active;
    std::vector<ResolvedJob> cache_only;
    active.reserve(static_cast<std::size_t>(K));
    cache_only.reserve(static_cast<std::size_t>(K));

    int32_t max_depth       = 0;
    int32_t max_commit_act  = 0;
    int32_t max_pos_act     = 0;
    int32_t max_commit_co   = 0;
    int32_t max_pos_co      = 0;
    int32_t executed_depth  = 0;

    for (int32_t i = 0; i < K; ++i) {
        const auto& j = jobs[static_cast<std::size_t>(i)];
        if (j.slot < 0 || j.slot >= max_running_ || j.commit_count <= 0) continue;
        const int32_t d0   = j.mtp_start_pos + j.commit_count - 1;
        const int32_t vp   = st.slot_valid_pages(j.slot);
        const int32_t mpos = (vp > 0) ? std::min(cap, vp * k::kDsaPageTokens) : cap;
        if (d0 >= mpos || d0 + 1 >= cap) {
            clear_slot_drafts(j.slot);
            continue;
        }
        const int32_t dep = std::min({std::max<int32_t>(0, j.depth), kMtpDrafts, mpos - d0});
        if (dep <= 0) {
            cache_only.push_back({i, 0, d0});
            max_commit_co = std::max(max_commit_co, j.commit_count);
            max_pos_co    = std::max(max_pos_co, d0 + 1);
        } else {
            active.push_back({i, dep, d0});
            max_depth      = std::max(max_depth, dep);
            max_commit_act = std::max(max_commit_act, j.commit_count);
            max_pos_act    = std::max(max_pos_act, d0 + dep);
        }
    }

    auto populate_and_launch_batch = [&](const std::vector<ResolvedJob>& group, int32_t max_commit,
                                         int32_t group_depth, int32_t max_pos_overall) {
        const int32_t G = static_cast<int32_t>(group.size());
        if (G <= 0) return;

        const int32_t B_bucket = select_batch_bucket(G);
        const int32_t W_c      = std::clamp(max_commit, 1, kStepMaxTokens);
        const int32_t max_keys = k::select_mtp_keys_bucket(max_pos_overall, cap);
        const bool use_fused   = (W_c >= 2);
        const bool can_graph =
            use_graphs_ && (B_bucket * W_c <= kSmallSlotMaxMtpRows);
        bool fused_head = (group_depth > 0) && (B_bucket <= kDraftLowbitMaxT) &&
                          parse_env_bool("CHONKENGINE_MTP_FUSED_HEAD", true) &&
                          rt_.weights().mtp_lm_head().is_nvfp4() &&
                          rt_.weights().mtp_lm_head().reads_lowbit(B_bucket) &&
                          rt_.ws().sample_ws_bytes >=
                              k::mtp_lm_head_topk32_workspace_bytes(B_bucket);
        if (fused_head) {
            for (const auto& rj : group) {
                const auto& j = jobs[static_cast<std::size_t>(rj.orig_idx)];
                if (j.sampling.uses_token_counts() || j.sampling.target_filter.size > 0) {
                    fused_head = false;
                    break;
                }
            }
        }

        DecodeGraphExecutable* g =
            can_graph ? &get_or_capture_mtp_batch_graph(B_bucket, W_c, group_depth, max_keys,
                                                        fused_head)
                      : nullptr;

        auto& in     = *mtp_batch_in_host_;
        in.B_active  = G;
        in.nt_w      = use_fused ? W_c : 0;
        in.max_depth = group_depth;
        constexpr std::size_t kNtCap = sizeof(in.nt_pos) / sizeof(int32_t);

        for (int32_t b = 0; b < B_bucket; ++b) {
            if (b < G) {
                const auto& rj   = group[static_cast<std::size_t>(b)];
                const auto& j    = jobs[static_cast<std::size_t>(rj.orig_idx)];
                const int32_t vp = st.slot_valid_pages(j.slot);
                const int32_t needed_pages =
                    (rj.d0 + std::max<int32_t>(1, rj.depth) + k::kDsaPageTokens - 1) /
                    k::kDsaPageTokens;
                in.slots[b]        = j.slot;
                in.commit_count[b] = j.commit_count;
                in.depth[b]        = rj.depth;
                in.copy_pages[b] =
                    std::min(max_pages, (vp > 0) ? std::min(vp, needed_pages) : needed_pages);
                in.term_toks[b]    = j.commit_toks[static_cast<std::size_t>(j.commit_count - 1)];
                in.draw_ctr[b]     = (group_depth > 0 && !j.sampling.replay_seed) ? rt_.next_seq() : 0u;
                in.cfgs[b]         = j.sampling;
                in.cfgs[b].seed    = j.seed;
                for (int32_t d = 0; d < kMtpDrafts; ++d) {
                    if (group_depth == 0) {
                        in.dpos[d][b] = (d == 0) ? rj.d0 : -1;
                    } else {
                        in.dpos[d][b] = (d < rj.depth) ? (rj.d0 + d) : -1;
                    }
                }
                if (use_fused) {
                    // Right-aligned [0..W_c): left padding pos=-1, row W_c-1 is terminal token!
                    const int32_t pad_left = W_c - j.commit_count;
                    for (int32_t r = 0; r < W_c; ++r) {
                        const std::size_t idx = static_cast<std::size_t>(b * W_c + r);
                        if (idx >= kNtCap) break;
                        if (r < pad_left) {
                            in.nt_toks[idx] = 0;
                            in.nt_pos[idx]  = -1;
                        } else {
                            const int32_t src = r - pad_left;
                            in.nt_toks[idx]   = j.commit_toks[static_cast<std::size_t>(src)];
                            in.nt_pos[idx]    = j.mtp_start_pos + src;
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
                if (use_fused) {
                    for (int32_t r = 0; r < W_c; ++r) {
                        const std::size_t idx = static_cast<std::size_t>(b * W_c + r);
                        if (idx >= kNtCap) break;
                        in.nt_toks[idx] = 0;
                        in.nt_pos[idx]  = -1;
                    }
                }
            }
        }

        if (g != nullptr) {
            g->launch(s);
        } else {
            enqueue_mtp_batch_graph(B_bucket, W_c, group_depth, max_keys, fused_head, s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));

        for (int32_t a = 0; a < G; ++a) {
            const auto& rj     = group[static_cast<std::size_t>(a)];
            const int32_t slot = jobs[static_cast<std::size_t>(rj.orig_idx)].slot;
            if (group_depth > 0) {
                for (int32_t d = 0; d < rj.depth; ++d) {
                    slot_mtp_drafts_[static_cast<std::size_t>(slot)][static_cast<std::size_t>(d)] =
                        mtp_batch_out_host_->drafts[d][a];
                }
                slot_mtp_count_[static_cast<std::size_t>(slot)] = rj.depth;
                slot_has_tree_[static_cast<std::size_t>(slot)]  = 0u;
            } else {
                slot_mtp_count_[static_cast<std::size_t>(slot)] = 0;
                slot_has_tree_[static_cast<std::size_t>(slot)]  = 0u;
            }
        }
    };

    // IMPORTANT RDMA slot-alternation ordering invariant:
    // Run `active` FIRST (ends on slot 127 TopK exchange) and `cache_only` SECOND (uses slot 120,
    // followed by the next step's 40 trunk blocks on slots 0..119, 126). This guarantees slot 120
    // is NEVER used on two immediately consecutive RDMA ops even in mixed active + d=0 batches!
    if (active.size() == 1) {
        const auto& j = jobs[static_cast<std::size_t>(active[0].orig_idx)];
        run_one(j, active[0].depth);
        executed_depth = std::max(executed_depth, slot_mtp_count_[static_cast<std::size_t>(j.slot)]);
    } else if (active.size() > 1) {
        populate_and_launch_batch(active, max_commit_act, max_depth, max_pos_act);
        executed_depth = std::max(executed_depth, max_depth);
    }

    if (!cache_only.empty()) {
        // Batched CUDA-graphed d=0 cache_only refresh (1 single slot-120 op — handles B=8 d=0!).
        populate_and_launch_batch(cache_only, max_commit_co, /*group_depth=*/0, max_pos_co);
    }

    return executed_depth;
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
    CUDA_CHECK(cudaMemcpyAsync(
        slot_mtp_hidden_dev_ + static_cast<std::size_t>(active_slot) * kStepMaxTokens * kHidden,
        rt_.slot_last_hidden(active_slot), kHidden * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, rt_.stream()));
    const int32_t toks[1] = {first_token};
    const bool allow_tree = (spec_tree_mode_ != k::SpecTreeMode::Off) &&
                            !sampling.replay_seed &&
                            (prompt_len + 4 <= rt_.state().capacity()) && (max_drafts >= 2);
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
    batched_fused_graphs_.clear();
    batched_cond_graphs_.clear();
    cond_graphs_.clear();
    cond_tree_graphs_.clear();
    tree_graphs_.clear();
    mtp_pass0_graphs_.clear();
    mtp_tail_lin_graphs_.clear();
    mtp_tail_tree_graphs_.clear();
}

// -----------------------------------------------------------------------------
// B=1 Speculative Tree Verification (Tree-4 (2+1), Tree-5/6/7, Hybrid SAM+MTP)
// -----------------------------------------------------------------------------

void BatchStepRunner::enqueue_tree_step_graph(int32_t M, int32_t max_keys, cudaStream_t s) {
    auto& ws                = rt_.ws();
    auto& st                = rt_.state();
    auto& fwd               = rt_.forward();
    const int32_t v_local   = kVocab / rt_.tp_size();
    const int32_t v_off     = rt_.tp_rank() * v_local;
    const int32_t max_pages = st.max_pages_per_seq();

    // 1. Copy SpecTreeDesc + positions + SamplingConfig + Leak-2 force_exact flag (pad[0]).
    step_copy_tree_in(tree_in_dev_, tree_in_mapped_, s);

    // 2. Bind per-slot token_counts and gather physical KV block table for slot 0.
    step_tree_prep(tree_in_dev_, slot_token_counts_dev_, st.block_tables_dev(), max_pages,
                   seq_cfgs_dev_, batch_block_tables_dev_, s);

    // 3. Run 40-block Mistral 5 Nano trunk with exact GDP TreeWY + DSA Tree Attention & Indexer.
    StepIo io{};
    io.pass                 = Pass::Verify;
    io.T                    = M;
    io.tokens               = tree_in_dev_->tree.tokens;
    io.positions            = tree_in_dev_->positions;
    io.last_position        = std::max(0, max_keys - 1);
    io.block_table          = batch_block_tables_dev_;
    io.batched              = false;
    io.B                    = 1;
    io.T_per_seq            = M;
    io.max_pages_per_seq    = max_pages;
    io.tree                 = &tree_in_dev_->tree;
    io.compute_logits       = true;
    io.last_row_only        = false;
    io.allow_screened_head  = true;
    // Leak 2 + full-Z guard: tree_in_dev_->force_exact is non-zero whenever penalties/allowlist/full-Z apply.
    io.force_exact_head_dev = &tree_in_dev_->force_exact;
    io.gdp_anchor0_in_place = true;
    fwd.run_trunk(io, s, nullptr);

    // 4. Tree-aware local Top-K extraction (target K=128 + stats) + optional TP=2 merge.
    auto* local_stats                   = k::topk_packed_stats(ws.local_topk, M, kTargetVerifyK);
    const k::LocalTopKEntry* peer       = nullptr;
    const k::LocalTopKStats* peer_stats = nullptr;
    k::head_verify_topk(ws.logits, M, v_local, v_off, kTargetVerifyK, seq_cfgs_dev_, ws.local_topk,
                        ws.sample_ws, ws.sample_ws_bytes, s, &tree_in_dev_->tree, nullptr, M,
                        nullptr, nullptr, nullptr, local_stats);
    if (rt_.tp_size() == 2) {
        comm::launch_tp2_exchange_topk_with_stats(s, rt_.comm()->device_handle(), /*slot=*/126u,
                                                  ws.local_topk, ws.peer_topk, M, kTargetVerifyK);
        peer       = ws.peer_topk;
        peer_stats = k::topk_packed_stats(ws.peer_topk, M, kTargetVerifyK);
    }

    // 5. 100% lossless greedy / SpecInfer without-replacement tree verify-accept + token_counts.
    step_tree_verify_accept(ws.local_topk, peer, M, kTargetVerifyK, tree_in_dev_, seq_cfgs_dev_,
                            slot_tree_dists_dev_, out_dev_, tree_commit_dev_, s, local_stats,
                            peer_stats);

    // 6. Commit winning branch GDP recurrent & conv state across all 32 GDP layers.
    k::gdp_tree_fold(st.gdp_pool(), st.gdp_records(), tree_commit_dev_, s, nullptr,
                     /*anchor0_in_place=*/true);

    // 7. Compact winning branch DSA KV + Indexer K slots across all 8 trunk DSA layers.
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
    const int32_t len_a    = (M >= 6) ? 3 : std::max<int32_t>(1, M - 2);
    const int32_t len_b    = std::max<int32_t>(0, M - 1 - len_a);
    const int32_t dummy[3] = {0, 0, 0};
    tree_in_host_->tree    = k::spec_tree_make_depth1_top2(0, dummy, std::min<int32_t>(len_a, 3),
                                                           dummy, std::min<int32_t>(len_b, 3),
                                                           true);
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

// -----------------------------------------------------------------------------
// Static Fused B=1 Verify + MTP 1-Graph (with Leak 2 fix, zero D2D copies, K=128/32)
// -----------------------------------------------------------------------------

void BatchStepRunner::enqueue_fused_verify_mtp_graph(int32_t W, int32_t depth, int32_t max_keys,
                                                     bool fused_mtp_head, cudaStream_t s) {
    auto& ws                = rt_.ws();
    auto& st                = rt_.state();
    auto& fwd               = rt_.forward();
    const int32_t v_local   = kVocab / rt_.tp_size();
    const int32_t v_off     = rt_.tp_rank() * v_local;
    const int32_t max_pages = st.max_pages_per_seq();

    // --- Stage 1: B=1 Trunk Verify + Sample + Accept ---
    step_copy_batch_in(in_dev_, in_mapped_, 1, W, s, fused_timing_mapped_);
    step_batch_prep(in_dev_, 1, W, slot_token_counts_dev_, st.block_tables_dev(), max_pages,
                    seq_cfgs_dev_, row_cfgs_dev_, batch_block_tables_dev_, s);

    StepIo io{};
    io.pass                 = (W == 1) ? Pass::Decode : Pass::Verify;
    io.T                    = W;
    io.tokens               = in_dev_->tokens;
    io.positions            = in_dev_->positions;
    io.last_position        = std::max(0, max_keys - 1);
    io.batched              = true;
    io.B                    = 1;
    io.T_per_seq            = W;
    io.active_slots         = in_dev_->active_slots;
    io.block_tables         = batch_block_tables_dev_;
    io.max_pages_per_seq    = max_pages;
    io.compute_logits       = true;
    io.last_row_only        = false;
    const bool anchor0_in_place = (W > 1) && (W <= 8);
    io.force_exact_head_dev = &in_dev_->head_tiles.force_exact;
    io.exact_row_mask_dev   = &in_dev_->head_tiles.exact_row_mask;
    io.gdp_anchor0_in_place = anchor0_in_place;
    fwd.run_trunk(io, s, (rt_.tp_size() == 2) ? &in_dev_->head_tiles : nullptr);

    auto* local_stats                    = k::topk_packed_stats(ws.local_topk, W, kTargetVerifyK);
    const k::LocalTopKEntry* verify_peer = nullptr;
    const k::LocalTopKStats* peer_stats  = nullptr;
    k::head_verify_topk(ws.logits, W, v_local, v_off, kTargetVerifyK, row_cfgs_dev_, ws.local_topk,
                        ws.sample_ws, ws.sample_ws_bytes, s, nullptr,
                        W > 1 ? in_dev_->drafts : nullptr, W,
                        static_cast<const uint32_t*>(mask_dev_.p), in_dev_->mask_row_idx, nullptr,
                        local_stats);
    if (rt_.tp_size() == 2) {
        comm::launch_tp2_exchange_topk_with_stats(s, rt_.comm()->device_handle(), /*slot=*/126u,
                                                  ws.local_topk, ws.peer_topk, W, kTargetVerifyK);
        verify_peer = ws.peer_topk;
        peer_stats  = k::topk_packed_stats(ws.peer_topk, W, kTargetVerifyK);
    }

    step_batched_verify_accept(ws.local_topk, verify_peer, 1, W, kTargetVerifyK, in_dev_,
                               seq_cfgs_dev_, out_dev_, slot_mtp_dists_dev_, dims::kTokEos, s,
                               local_stats, peer_stats);

    // Fork 1-launch GDP fold + committed hidden snapshot onto gdp_fold_stream_ CONCURRENTLY with
    // MTP drafting (0 buffer overlap: MTP never reads/writes GDP pool, GDP records, or slot_mtp_hidden).
    CUDA_CHECK(cudaEventRecord(gdp_fold_fork_ev_, s));
    CUDA_CHECK(cudaStreamWaitEvent(gdp_fold_stream_, gdp_fold_fork_ev_, 0));
    if (W > 1) {
        k::gdp_fold_batched(st.gdp_pool(), st.gdp_records(), 1, W, in_dev_->active_slots,
                            out_dev_->licensed_count, gdp_fold_stream_, nullptr,
                            /*anchor0_in_place=*/anchor0_in_place);
    }
    step_save_committed_hidden(ws.mtp_trunk_hidden(), 1, W, in_dev_->active_slots,
                               out_dev_->licensed_count, slot_mtp_hidden_dev_, gdp_fold_stream_);
    CUDA_CHECK(cudaEventRecord(gdp_fold_join_ev_, gdp_fold_stream_));

    step_copy_batch_out(out_mapped_, out_dev_, 1, W, s);

    // --- Stage 2: Device Bridge Verify -> Multi-Token MTP Draft ---
    step_verify_to_mtp_bridge(in_dev_, out_dev_, seq_cfgs_dev_, ws.mtp_trunk_hidden(),
                              st.block_tables_dev(), max_pages, W, depth, &mtp_in_mapped_->draw_ctr,
                              mtp_in_dev_, mtp_btable_dev_, mtp_commit_h_dev_, mtp_cfg_dev_,
                              fused_timing_mapped_, s);

    // With kDraftLowbitMaxT >= W, head_w == 0 for all supported B=1 verify widths.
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

    enqueue_mtp_head_topk1(fused_mtp_head, /*force_full_topk=*/false, s);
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
        fwd.run_mtp_step(&mtp_drafts_dev_[d - 1], ws.mtp_hid, &mtp_in_dev_->dpos[d], 1,
                         mtp_btable_dev_, max_keys, /*batched=*/false, 1, 1, nullptr, 0, s,
                         /*cache_only=*/false, /*last_row_only=*/false,
                         /*reuse_selected_from_prev=*/true);
        enqueue_mtp_head_topk1(fused_mtp_head, /*force_full_topk=*/false, s);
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
    CUDA_CHECK(cudaStreamWaitEvent(s, gdp_fold_join_ev_, 0));
}

DecodeGraphExecutable& BatchStepRunner::get_or_capture_fused_graph(int32_t W, int32_t depth,
                                                                   int32_t max_keys,
                                                                   bool fused_mtp_head) {
    const FusedGraphKey key{W, depth, max_keys, fused_mtp_head};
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
        enqueue_fused_verify_mtp_graph(W, depth, max_keys, fused_mtp_head, rt_.stream());
    });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(rt_.stream());
    return fused_graphs_.insert(key, std::move(exec));
}

// -----------------------------------------------------------------------------
// Fused B >= 2 Verify + Overlapped gdp_fold_batched + Batched MTP 1-Graph:
//   - Eliminates the mid-step host sync & second graph launch for B = 2..32!
//   - Forks gdp_fold_batched + step_save_committed_hidden onto gdp_fold_stream_
//     concurrently with batched MTP drafting (zero buffer overlap).
//   - Preserves exact RNG, per-slot logit masks, forced tokens, TP=2 lockstep,
//     per-slot uneven depth / EOS / page-bound masking, and the RDMA slot-120
//     non-repetition invariant (slot 120 runs at most once per step on d=0,
//     always sandwiched by trunk slots 0..119/126!).
// -----------------------------------------------------------------------------

void BatchStepRunner::enqueue_batched_fused_verify_mtp_graph(int32_t B_bucket, int32_t T_bucket,
                                                             int32_t depth, int32_t max_keys,
                                                             bool fused_mtp_head, cudaStream_t s) {
    auto& ws                = rt_.ws();
    auto& st                = rt_.state();
    auto& fwd               = rt_.forward();
    const int32_t M         = B_bucket * T_bucket;
    const int32_t v_local   = kVocab / rt_.tp_size();
    const int32_t v_off     = rt_.tp_rank() * v_local;
    const int32_t max_pages = st.max_pages_per_seq();

    // --- Stage 1: Batched Trunk Verify + TopK + Accept ---
    step_copy_batch_in(in_dev_, in_mapped_, B_bucket, T_bucket, s, fused_timing_mapped_);
    step_batch_prep(in_dev_, B_bucket, T_bucket, slot_token_counts_dev_, st.block_tables_dev(),
                    max_pages, seq_cfgs_dev_, row_cfgs_dev_, batch_block_tables_dev_, s);

    StepIo io{};
    io.pass                 = (T_bucket == 1) ? Pass::Decode : Pass::Verify;
    io.T                    = M;
    io.tokens               = in_dev_->tokens;
    io.positions            = in_dev_->positions;
    io.last_position        = std::max(0, max_keys - 1);
    io.batched              = true;
    io.B                    = B_bucket;
    io.T_per_seq            = T_bucket;
    io.active_slots         = in_dev_->active_slots;
    io.block_tables         = batch_block_tables_dev_;
    io.max_pages_per_seq    = max_pages;
    io.compute_logits       = true;
    io.last_row_only        = false;
    io.force_exact_head_dev = &in_dev_->head_tiles.force_exact;
    io.exact_row_mask_dev   = &in_dev_->head_tiles.exact_row_mask;
    io.gdp_anchor0_in_place = (T_bucket > 1);
    fwd.run_trunk(io, s, (rt_.tp_size() == 2) ? &in_dev_->head_tiles : nullptr);

    auto* local_stats                    = k::topk_packed_stats(ws.local_topk, M, kTargetVerifyK);
    const k::LocalTopKEntry* verify_peer = nullptr;
    const k::LocalTopKStats* peer_stats  = nullptr;
    k::head_verify_topk(ws.logits, M, v_local, v_off, kTargetVerifyK, row_cfgs_dev_, ws.local_topk,
                        ws.sample_ws, ws.sample_ws_bytes, s, nullptr,
                        T_bucket > 1 ? in_dev_->drafts : nullptr, T_bucket,
                        static_cast<const uint32_t*>(mask_dev_.p), in_dev_->mask_row_idx, nullptr,
                        local_stats);
    if (rt_.tp_size() == 2) {
        comm::launch_tp2_exchange_topk_with_stats(s, rt_.comm()->device_handle(), /*slot=*/126u,
                                                  ws.local_topk, ws.peer_topk, M, kTargetVerifyK);
        verify_peer = ws.peer_topk;
        peer_stats  = k::topk_packed_stats(ws.peer_topk, M, kTargetVerifyK);
    }

    step_batched_verify_accept(ws.local_topk, verify_peer, B_bucket, T_bucket, kTargetVerifyK,
                               in_dev_, seq_cfgs_dev_, out_dev_, slot_mtp_dists_dev_, dims::kTokEos,
                               s, local_stats, peer_stats);

    // Fork 1-launch GDP fold + committed hidden snapshot onto gdp_fold_stream_ CONCURRENTLY with
    // batched MTP drafting (zero buffer overlap: MTP never reads/writes GDP or slot_mtp_hidden).
    // With anchor0_in_place=true, all rejected/pruned slots (licensed_count == 1) exit gdp_fold
    // immediately with zero DRAM reads/writes, eliminating bandwidth contention with MTP Pass 0!
    CUDA_CHECK(cudaEventRecord(gdp_fold_fork_ev_, s));
    CUDA_CHECK(cudaStreamWaitEvent(gdp_fold_stream_, gdp_fold_fork_ev_, 0));
    if (T_bucket > 1) {
        k::gdp_fold_batched(st.gdp_pool(), st.gdp_records(), B_bucket, T_bucket,
                            in_dev_->active_slots, out_dev_->licensed_count, gdp_fold_stream_,
                            nullptr, /*anchor0_in_place=*/true);
    }
    step_save_committed_hidden(ws.mtp_trunk_hidden(), B_bucket, T_bucket, in_dev_->active_slots,
                               out_dev_->licensed_count, slot_mtp_hidden_dev_, gdp_fold_stream_);
    CUDA_CHECK(cudaEventRecord(gdp_fold_join_ev_, gdp_fold_stream_));

    step_copy_batch_out(out_mapped_, out_dev_, B_bucket, T_bucket, s);

    // --- Stage 2: Device Bridge Verify -> Batched MTP Pass 0..depth-1 ---
    step_batched_verify_to_mtp_bridge(
        in_dev_, out_dev_, seq_cfgs_dev_, ws.mtp_trunk_hidden(), st.block_tables_dev(), max_pages,
        B_bucket, T_bucket, depth, dims::kTokEos, st.capacity(), mtp_batch_in_mapped_,
        mtp_batch_in_dev_, mtp_btable_dev_, mtp_commit_h_dev_, mtp_prev_h_dev_, mtp_cfg_dev_,
        fused_timing_mapped_, s);

    if (depth == 0) {
        if (T_bucket <= 1) {
            fwd.run_mtp_step(mtp_batch_in_dev_->term_toks, mtp_prev_h_dev_,
                             mtp_batch_in_dev_->dpos[0], B_bucket, nullptr, max_keys,
                             /*batched=*/true, B_bucket, 1, mtp_btable_dev_, max_pages, s,
                             /*cache_only=*/true, /*last_row_only=*/false);
        } else {
            fwd.run_mtp_step(mtp_batch_in_dev_->nt_toks, mtp_commit_h_dev_,
                             mtp_batch_in_dev_->nt_pos, B_bucket * T_bucket, nullptr, max_keys,
                             /*batched=*/true, B_bucket, T_bucket, mtp_btable_dev_, max_pages, s,
                             /*cache_only=*/true, /*last_row_only=*/false);
        }
        step_mtp_batch_finish(nullptr, nullptr, mtp_batch_in_dev_, B_bucket, /*max_depth=*/0,
                              slot_mtp_dists_dev_, mtp_batch_out_mapped_, s, fused_timing_mapped_);
        CUDA_CHECK(cudaStreamWaitEvent(s, gdp_fold_join_ev_, 0));
        return;
    }

    const k::LocalTopKEntry* mtp_peer = (rt_.tp_size() == 2) ? mtp_peer_topk_dev_ : nullptr;
    if (T_bucket <= 1) {
        fwd.run_mtp_step(mtp_batch_in_dev_->term_toks, mtp_prev_h_dev_, mtp_batch_in_dev_->dpos[0],
                         B_bucket, nullptr, max_keys, /*batched=*/true, B_bucket, 1,
                         mtp_btable_dev_, max_pages, s);
    } else {
        // dpos[0] has -1 for pruned eff_d == 0 slots so MTP Pass-0 MoE skips them while nt_pos
        // still appends their committed tokens to the MTP KV/indexer cache.
        fwd.run_mtp_step(mtp_batch_in_dev_->nt_toks, mtp_commit_h_dev_, mtp_batch_in_dev_->nt_pos,
                         B_bucket * T_bucket, nullptr, max_keys, /*batched=*/true, B_bucket,
                         T_bucket, mtp_btable_dev_, max_pages, s, /*cache_only=*/false,
                         /*last_row_only=*/true, /*reuse_selected_from_prev=*/false,
                         /*tree=*/nullptr, /*moe_row_positions=*/mtp_batch_in_dev_->dpos[0]);
    }

    enqueue_mtp_head_topk_batched(B_bucket, fused_mtp_head, s);
    if (rt_.tp_size() == 2) {
        comm::launch_tp2_exchange_topk(s, rt_.comm()->device_handle(), /*slot=*/127u,
                                       reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                                       reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_),
                                       B_bucket, k::kDraftSupport);
    }
    step_mtp_sample_from_topk(mtp_local_topk_dev_, mtp_peer, B_bucket, k::kDraftSupport,
                              mtp_cfg_dev_, mtp_batch_in_dev_->dpos[0], /*draft_idx=*/0,
                              mtp_batch_in_dev_->draw_ctr, mtp_drafts_dev_, mtp_tmp_dists_dev_, s);

    for (int32_t d = 1; d < depth; ++d) {
        fwd.run_mtp_step(mtp_drafts_dev_ + static_cast<std::size_t>(d - 1) * B_bucket, ws.mtp_hid,
                         mtp_batch_in_dev_->dpos[d], B_bucket, nullptr, max_keys, /*batched=*/true,
                         B_bucket, 1, mtp_btable_dev_, max_pages, s, /*cache_only=*/false,
                         /*last_row_only=*/false, /*reuse_selected_from_prev=*/true);
        enqueue_mtp_head_topk_batched(B_bucket, fused_mtp_head, s);
        if (rt_.tp_size() == 2) {
            comm::launch_tp2_exchange_topk(
                s, rt_.comm()->device_handle(), /*slot=*/127u,
                reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), B_bucket, k::kDraftSupport);
        }
        step_mtp_sample_from_topk(mtp_local_topk_dev_, mtp_peer, B_bucket, k::kDraftSupport,
                                  mtp_cfg_dev_, mtp_batch_in_dev_->dpos[d], d,
                                  mtp_batch_in_dev_->draw_ctr,
                                  mtp_drafts_dev_ + static_cast<std::size_t>(d) * B_bucket,
                                  mtp_tmp_dists_dev_ + static_cast<std::size_t>(d) * B_bucket, s);
    }

    step_mtp_batch_finish(mtp_drafts_dev_, mtp_tmp_dists_dev_, mtp_batch_in_dev_, B_bucket, depth,
                          slot_mtp_dists_dev_, mtp_batch_out_mapped_, s, fused_timing_mapped_);
    CUDA_CHECK(cudaStreamWaitEvent(s, gdp_fold_join_ev_, 0));
}

DecodeGraphExecutable& BatchStepRunner::get_or_capture_batched_fused_graph(int32_t B_bucket,
                                                                           int32_t T_bucket,
                                                                           int32_t depth,
                                                                           int32_t max_keys,
                                                                           bool fused_mtp_head) {
    const BatchedFusedGraphKey key{B_bucket, T_bucket, depth, max_keys, fused_mtp_head};
    if (auto* hit = batched_fused_graphs_.find(key); hit != nullptr) return *hit;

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
    std::memset(mtp_batch_in_host_, 0, sizeof(MtpBatchInDev));
    mtp_batch_in_host_->nt_w      = (T_bucket > 1) ? T_bucket : 0;
    mtp_batch_in_host_->max_depth = depth;
    for (int32_t b = 0; b < kMaxBatchSeqs; ++b) {
        mtp_batch_in_host_->slots[b] = -1;
        for (int32_t d = 0; d < kMtpDrafts; ++d) mtp_batch_in_host_->dpos[d][b] = -1;
    }
    constexpr std::size_t kNtCap = sizeof(mtp_batch_in_host_->nt_pos) / sizeof(int32_t);
    for (std::size_t i = 0; i < kNtCap; ++i) mtp_batch_in_host_->nt_pos[i] = -1;
    std::memset(fused_timing_host_, 0, sizeof(FusedStepTimingDev));

    if (batched_fused_graphs_.needs_eviction()) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        batched_fused_graphs_.evict_lru();
    }

    DecodeGraphDefinition def;
    def.capture(rt_.stream(), [&] {
        enqueue_batched_fused_verify_mtp_graph(B_bucket, T_bucket, depth, max_keys, fused_mtp_head,
                                               rt_.stream());
    });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(rt_.stream());
    return batched_fused_graphs_.insert(key, std::move(exec));
}

// -----------------------------------------------------------------------------
// Batched (B >= 2) CUDA 13.0 Conditional 1-Graph (Angle 08.1):
//   - Same 1-graph fused verify + parallel gdp_fold_batched as batched_fused_graphs_,
//     plus per-pass CUDA 13.0 IF early-exit for MTP Pass 1..depth-1!
//   - TP=2 lockstep: both ranks evaluate identical merged Top-K -> identical cont_h[d+1].
//   - Early-exiting slots set dpos[d+1..depth-1][b] = -1 (skipping MoE even if a peer continues);
//     when all slots exit early, cont_h[d+1] = 0 skips the entire pass!
// -----------------------------------------------------------------------------

BatchStepRunner::CondGraphExecutable& BatchStepRunner::get_or_build_batched_cond_graph(
    int32_t B_bucket, int32_t T_bucket, int32_t depth, int32_t max_keys, bool fused_mtp_head) {
    const BatchedFusedGraphKey key{B_bucket, T_bucket, depth, max_keys, fused_mtp_head};
    if (auto* hit = batched_cond_graphs_.find(key); hit != nullptr) return *hit;

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (batched_cond_graphs_.needs_eviction()) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        batched_cond_graphs_.evict_lru();
    }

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
    std::memset(mtp_batch_in_host_, 0, sizeof(MtpBatchInDev));
    mtp_batch_in_host_->nt_w      = (T_bucket > 1) ? T_bucket : 0;
    mtp_batch_in_host_->max_depth = depth;
    for (int32_t b = 0; b < kMaxBatchSeqs; ++b) {
        mtp_batch_in_host_->slots[b] = -1;
        for (int32_t d = 0; d < kMtpDrafts; ++d) mtp_batch_in_host_->dpos[d][b] = -1;
    }
    constexpr std::size_t kNtCap = sizeof(mtp_batch_in_host_->nt_pos) / sizeof(int32_t);
    for (std::size_t i = 0; i < kNtCap; ++i) mtp_batch_in_host_->nt_pos[i] = -1;
    std::memset(fused_timing_host_, 0, sizeof(FusedStepTimingDev));

    auto& ws                = rt_.ws();
    auto& st                = rt_.state();
    auto& fwd               = rt_.forward();
    const int32_t M         = B_bucket * T_bucket;
    const int32_t v_local   = kVocab / rt_.tp_size();
    const int32_t v_off     = rt_.tp_rank() * v_local;
    const int32_t max_pages = st.max_pages_per_seq();
    const int32_t cap       = st.capacity();
    cudaStream_t s          = rt_.stream();

    const k::SpecTreeGateConfig ctx_gate =
        k::spec_tree_gate_for_context(max_keys, early_exit_min_reach_);
    const float batch_min_reach = ctx_gate.early_exit_min_reach;

    auto capture_child = [&](cudaStream_t cap_s, auto&& fn) -> cudaGraph_t {
        cudaGraph_t child = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal));
        try {
            fn(cap_s);
        } catch (...) {
            cudaGraph_t discard = nullptr;
            (void)cudaStreamEndCapture(cap_s, &discard);
            if (discard) (void)cudaGraphDestroy(discard);
            throw;
        }
        CUDA_CHECK(cudaStreamEndCapture(cap_s, &child));
        return child;
    };

    auto exec_ptr = std::make_unique<CondGraphExecutable>();
    CUDA_CHECK(cudaGraphCreate(&exec_ptr->graph, 0));
    cudaGraph_t root = exec_ptr->graph;

    std::array<cudaGraphConditionalHandle, kMtpDrafts> cont_h{};
    for (int32_t d = 1; d < depth; ++d) {
        CUDA_CHECK(cudaGraphConditionalHandleCreate(&cont_h[static_cast<std::size_t>(d)], root, 0,
                                                    cudaGraphCondAssignDefault));
    }

    // Node 1: Batched Trunk Verify + Accept + Copy Out + Device Bridge.
    cudaGraph_t verify_child = capture_child(s, [&](cudaStream_t cs) {
        step_copy_batch_in(in_dev_, in_mapped_, B_bucket, T_bucket, cs, fused_timing_mapped_);
        step_batch_prep(in_dev_, B_bucket, T_bucket, slot_token_counts_dev_, st.block_tables_dev(),
                        max_pages, seq_cfgs_dev_, row_cfgs_dev_, batch_block_tables_dev_, cs);

        StepIo io{};
        io.pass                 = (T_bucket == 1) ? Pass::Decode : Pass::Verify;
        io.T                    = M;
        io.tokens               = in_dev_->tokens;
        io.positions            = in_dev_->positions;
        io.last_position        = std::max(0, max_keys - 1);
        io.batched              = true;
        io.B                    = B_bucket;
        io.T_per_seq            = T_bucket;
        io.active_slots         = in_dev_->active_slots;
        io.block_tables         = batch_block_tables_dev_;
        io.max_pages_per_seq    = max_pages;
        io.compute_logits       = true;
        io.last_row_only        = false;
        io.force_exact_head_dev = &in_dev_->head_tiles.force_exact;
        io.exact_row_mask_dev   = &in_dev_->head_tiles.exact_row_mask;
        io.gdp_anchor0_in_place = (T_bucket > 1);
        fwd.run_trunk(io, cs, (rt_.tp_size() == 2) ? &in_dev_->head_tiles : nullptr);

        auto* local_stats                    = k::topk_packed_stats(ws.local_topk, M, kTargetVerifyK);
        const k::LocalTopKEntry* verify_peer = nullptr;
        const k::LocalTopKStats* peer_stats  = nullptr;
        k::head_verify_topk(ws.logits, M, v_local, v_off, kTargetVerifyK, row_cfgs_dev_,
                            ws.local_topk, ws.sample_ws, ws.sample_ws_bytes, cs, nullptr,
                            T_bucket > 1 ? in_dev_->drafts : nullptr, T_bucket,
                            static_cast<const uint32_t*>(mask_dev_.p), in_dev_->mask_row_idx,
                            nullptr, local_stats);
        if (rt_.tp_size() == 2) {
            comm::launch_tp2_exchange_topk_with_stats(cs, rt_.comm()->device_handle(), /*slot=*/126u,
                                                      ws.local_topk, ws.peer_topk, M,
                                                      kTargetVerifyK);
            verify_peer = ws.peer_topk;
            peer_stats  = k::topk_packed_stats(ws.peer_topk, M, kTargetVerifyK);
        }

        step_batched_verify_accept(ws.local_topk, verify_peer, B_bucket, T_bucket, kTargetVerifyK,
                                   in_dev_, seq_cfgs_dev_, out_dev_, slot_mtp_dists_dev_,
                                   dims::kTokEos, cs, local_stats, peer_stats);
        step_copy_batch_out(out_mapped_, out_dev_, B_bucket, T_bucket, cs);

        step_batched_verify_to_mtp_bridge(
            in_dev_, out_dev_, seq_cfgs_dev_, ws.mtp_trunk_hidden(), st.block_tables_dev(),
            max_pages, B_bucket, T_bucket, depth, dims::kTokEos, cap, mtp_batch_in_mapped_,
            mtp_batch_in_dev_, mtp_btable_dev_, mtp_commit_h_dev_, mtp_prev_h_dev_, mtp_cfg_dev_,
            fused_timing_mapped_, cs, mtp_batch_cum_reach_dev_, mtp_batch_actual_depth_dev_);
    });
    cudaGraphNode_t verify_node = nullptr;
    CUDA_CHECK(cudaGraphAddChildGraphNode(&verify_node, root, nullptr, 0, verify_child));
    CUDA_CHECK(cudaGraphDestroy(verify_child));

    // Node 2 (CONCURRENT on gdp_fold_stream_): gdp_fold_batched + save_committed_hidden.
    cudaGraph_t fold_child = capture_child(gdp_fold_stream_, [&](cudaStream_t fs) {
        if (T_bucket > 1) {
            k::gdp_fold_batched(st.gdp_pool(), st.gdp_records(), B_bucket, T_bucket,
                                in_dev_->active_slots, out_dev_->licensed_count, fs, nullptr,
                                /*anchor0_in_place=*/true);
        }
        step_save_committed_hidden(ws.mtp_trunk_hidden(), B_bucket, T_bucket, in_dev_->active_slots,
                                   out_dev_->licensed_count, slot_mtp_hidden_dev_, fs);
    });
    cudaGraphNode_t fold_node = nullptr;
    CUDA_CHECK(cudaGraphAddChildGraphNode(&fold_node, root, &verify_node, 1, fold_child));
    CUDA_CHECK(cudaGraphDestroy(fold_child));

    // Node 3: Batched MTP Pass 0 + 0-KL early-exit decision setting cont_h[1].
    const k::LocalTopKEntry* mtp_peer = (rt_.tp_size() == 2) ? mtp_peer_topk_dev_ : nullptr;
    cudaGraph_t p0_child = capture_child(s, [&](cudaStream_t cs) {
        if (T_bucket <= 1) {
            fwd.run_mtp_step(mtp_batch_in_dev_->term_toks, mtp_prev_h_dev_,
                             mtp_batch_in_dev_->dpos[0], B_bucket, nullptr, max_keys,
                             /*batched=*/true, B_bucket, 1, mtp_btable_dev_, max_pages, cs);
        } else {
            fwd.run_mtp_step(mtp_batch_in_dev_->nt_toks, mtp_commit_h_dev_,
                             mtp_batch_in_dev_->nt_pos, B_bucket * T_bucket, nullptr, max_keys,
                             /*batched=*/true, B_bucket, T_bucket, mtp_btable_dev_, max_pages, cs,
                             /*cache_only=*/false, /*last_row_only=*/true,
                             /*reuse_selected_from_prev=*/false, /*tree=*/nullptr,
                             /*moe_row_positions=*/mtp_batch_in_dev_->dpos[0]);
        }
        enqueue_mtp_head_topk_batched(B_bucket, fused_mtp_head, cs);
        if (rt_.tp_size() == 2) {
            comm::launch_tp2_exchange_topk(
                cs, rt_.comm()->device_handle(), /*slot=*/127u,
                reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), B_bucket, k::kDraftSupport);
        }
        step_mtp_sample_from_topk_cond_batched(
            mtp_local_topk_dev_, mtp_peer, B_bucket, k::kDraftSupport, mtp_cfg_dev_,
            mtp_batch_in_dev_, /*draft_idx=*/0, depth, batch_min_reach, dims::kTokEos,
            mtp_drafts_dev_, mtp_tmp_dists_dev_, mtp_batch_cum_reach_dev_,
            mtp_batch_actual_depth_dev_,
            (depth >= 2) ? cont_h[1] : cudaGraphConditionalHandle{}, cs);
    });
    cudaGraphNode_t prev_node = nullptr;
    CUDA_CHECK(cudaGraphAddChildGraphNode(&prev_node, root, &verify_node, 1, p0_child));
    CUDA_CHECK(cudaGraphDestroy(p0_child));

    // Nodes 4..: IF-guarded Pass 1..depth-1 (skipped entirely when all slots exit early!).
    for (int32_t d = 1; d < depth; ++d) {
        cudaGraphNodeParams pass_if_params{};
        pass_if_params.type               = cudaGraphNodeTypeConditional;
        pass_if_params.conditional.handle = cont_h[static_cast<std::size_t>(d)];
        pass_if_params.conditional.type   = cudaGraphCondTypeIf;
        pass_if_params.conditional.size   = 1u;
        cudaGraphNode_t pass_if_node      = nullptr;
        CUDA_CHECK(add_graph_node_compat(&pass_if_node, root, &prev_node, 1, &pass_if_params));

        cudaGraph_t pass_body  = pass_if_params.conditional.phGraph_out[0];
        cudaGraph_t pass_child = capture_child(s, [&](cudaStream_t cs) {
            fwd.run_mtp_step(mtp_drafts_dev_ + static_cast<std::size_t>(d - 1) * B_bucket,
                             ws.mtp_hid, mtp_batch_in_dev_->dpos[d], B_bucket, nullptr, max_keys,
                             /*batched=*/true, B_bucket, 1, mtp_btable_dev_, max_pages, cs,
                             /*cache_only=*/false, /*last_row_only=*/false,
                             /*reuse_selected_from_prev=*/true);
            enqueue_mtp_head_topk_batched(B_bucket, fused_mtp_head, cs);
            if (rt_.tp_size() == 2) {
                comm::launch_tp2_exchange_topk(
                    cs, rt_.comm()->device_handle(), /*slot=*/127u,
                    reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                    reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), B_bucket,
                    k::kDraftSupport);
            }
            step_mtp_sample_from_topk_cond_batched(
                mtp_local_topk_dev_, mtp_peer, B_bucket, k::kDraftSupport, mtp_cfg_dev_,
                mtp_batch_in_dev_, d, depth, batch_min_reach, dims::kTokEos,
                mtp_drafts_dev_ + static_cast<std::size_t>(d) * B_bucket,
                mtp_tmp_dists_dev_ + static_cast<std::size_t>(d) * B_bucket,
                mtp_batch_cum_reach_dev_, mtp_batch_actual_depth_dev_,
                (d + 1 < depth) ? cont_h[static_cast<std::size_t>(d + 1)]
                                : cudaGraphConditionalHandle{},
                cs);
        });
        cudaGraphNode_t pass_inner = nullptr;
        CUDA_CHECK(cudaGraphAddChildGraphNode(&pass_inner, pass_body, nullptr, 0, pass_child));
        CUDA_CHECK(cudaGraphDestroy(pass_child));
        prev_node = pass_if_node;
    }

    // Final node: batched finish copying drafts, per-slot actual_depth, dists & timing!
    cudaGraph_t finish_child = capture_child(s, [&](cudaStream_t cs) {
        step_mtp_batch_finish(mtp_drafts_dev_, mtp_tmp_dists_dev_, mtp_batch_in_dev_, B_bucket,
                              depth, slot_mtp_dists_dev_, mtp_batch_out_mapped_, cs,
                              fused_timing_mapped_, mtp_batch_actual_depth_dev_);
    });
    cudaGraphNode_t finish_node = nullptr;
    CUDA_CHECK(cudaGraphAddChildGraphNode(&finish_node, root, &prev_node, 1, finish_child));
    CUDA_CHECK(cudaGraphDestroy(finish_child));

    CUDA_CHECK(cudaGraphInstantiate(&exec_ptr->exec, root, graph_instantiate_flags()));
    CUDA_CHECK(cudaGraphUpload(exec_ptr->exec, s));
    return batched_cond_graphs_.insert(key, std::move(exec_ptr));
#else
    (void)B_bucket;
    (void)T_bucket;
    (void)depth;
    (void)max_keys;
    (void)fused_mtp_head;
    throw std::logic_error("BatchStepRunner: CUDA 13.0 conditional kernels not compiled in");
#endif
}

// -----------------------------------------------------------------------------
// CUDA 13.0 Conditional 1-Graph (CHONKENGINE_COND_GRAPH):
//   - Linear (`get_or_build_cond_graph`) AND Tree (`get_or_build_cond_tree_graph`)!
//   - Node 1: Trunk Verify (linear W or tree M=3..7) + Bridge setting SWITCH(0..max_commit) + IF(run_mtp)
//   - Node 2 (parallel on gdp_fold_stream_!): gdp_fold_batched OR gdp_tree_fold + dsa_tree_commit_kv
//   - Node 3: SWITCH(0..max_commit) unpadded MTP Pass 0 (branch 0 = EOS no-op; branch c = exact T=c rows!)
//   - Node 4: IF(run_mtp) Pass 0 head + 0-KL q_0 Top-2/Early-Exit + IF-guarded Pass 1..depth-1
//             (skips Pass 2 on Tree-4 (2+1) & Pass 1..2 on Tree-3 (1+1) with zero host sync!) + Finish!
// -----------------------------------------------------------------------------

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
void BatchStepRunner::append_cond_mtp_tail(
    cudaGraph_t root, cudaGraphNode_t verify_node, int32_t max_commit, int32_t depth,
    int32_t max_keys, int32_t tree_max_m, bool fused_mtp_head, const int32_t* eos_token_dev,
    cudaGraphConditionalHandle switch_commit_h, cudaGraphConditionalHandle run_mtp_h,
    const std::array<cudaGraphConditionalHandle, kMtpDrafts>& cont_h) {
    auto& ws                = rt_.ws();
    auto& st                = rt_.state();
    auto& fwd               = rt_.forward();
    const int32_t max_pages = st.max_pages_per_seq();
    cudaStream_t s          = rt_.stream();

    const bool allow_tree4   = (tree_max_m >= 4);
    const bool allow_tree567 = (tree_max_m >= 5 && depth >= 2);
    const bool fused_t2 =
        fused_mtp_head && rt_.weights().mtp_lm_head().is_nvfp4() &&
        rt_.weights().mtp_lm_head().reads_lowbit(2) &&
        ws.sample_ws_bytes >= k::mtp_lm_head_topk32_workspace_bytes(2);
    const k::SpecTreeGateConfig ctx_gate =
        k::spec_tree_gate_for_context(max_keys, early_exit_min_reach_);

    auto capture_child = [&](cudaStream_t cap_s, auto&& fn) -> cudaGraph_t {
        cudaGraph_t child = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal));
        try {
            fn(cap_s);
        } catch (...) {
            cudaGraph_t discard = nullptr;
            (void)cudaStreamEndCapture(cap_s, &discard);
            if (discard) (void)cudaGraphDestroy(discard);
            throw;
        }
        CUDA_CHECK(cudaStreamEndCapture(cap_s, &child));
        return child;
    };

    // Optional Pass-2 Tree SWITCH handle (0=Tree-5/skip, 1=Tree-6 T=1, 2=Tree-7 T=2).
    cudaGraphConditionalHandle pass2_tree_h{};
    if (allow_tree567 && depth >= 3 && tree_max_m >= 6) {
        CUDA_CHECK(cudaGraphConditionalHandleCreate(&pass2_tree_h, root, 0,
                                                    cudaGraphCondAssignDefault));
    }

    // Node 3: CUDA 13.0 SWITCH(0..max_commit) — branch 0 is empty (EOS/skip), branch c runs EXACT T=c rows!
    cudaGraphNodeParams switch_params{};
    switch_params.type               = cudaGraphNodeTypeConditional;
    switch_params.conditional.handle = switch_commit_h;
    switch_params.conditional.type   = cudaGraphCondTypeSwitch;
    switch_params.conditional.size   = static_cast<unsigned int>(max_commit + 1);
    cudaGraphNode_t switch_node      = nullptr;
    CUDA_CHECK(add_graph_node_compat(&switch_node, root, &verify_node, 1, &switch_params));

    for (int32_t c = 1; c <= max_commit; ++c) {
        cudaGraph_t body_c  = switch_params.conditional.phGraph_out[c];
        cudaGraph_t pass0_c = capture_child(s, [&](cudaStream_t cs) {
            const int32_t head_w = std::max<int32_t>(0, c - kDraftLowbitMaxT);
            const int32_t tail_w = c - head_w;
            if (head_w > 0) {
                fwd.run_mtp_step(mtp_in_dev_->commit_toks, mtp_commit_h_dev_, mtp_in_dev_->pos0,
                                 head_w, nullptr, max_keys, /*batched=*/true, 1, head_w,
                                 mtp_btable_dev_, max_pages, cs, /*cache_only=*/true);
            }
            fwd.run_mtp_step(mtp_in_dev_->commit_toks + head_w,
                             mtp_commit_h_dev_ + static_cast<std::size_t>(head_w) * kHidden,
                             mtp_in_dev_->pos0 + head_w, tail_w, mtp_btable_dev_, max_keys,
                             /*batched=*/false, 1, tail_w, nullptr, 0, cs, /*cache_only=*/false,
                             /*last_row_only=*/tail_w > 1);
        });
        cudaGraphNode_t branch_node = nullptr;
        CUDA_CHECK(cudaGraphAddChildGraphNode(&branch_node, body_c, nullptr, 0, pass0_c));
        CUDA_CHECK(cudaGraphDestroy(pass0_c));
    }

    // Node 4: IF(run_mtp_h) — Pass 0 head + 0-KL q_0 Top-2/Early-Exit + dynamic Tree-3/4/5/6/7 + Finish!
    cudaGraphNodeParams mtp_if_params{};
    mtp_if_params.type               = cudaGraphNodeTypeConditional;
    mtp_if_params.conditional.handle = run_mtp_h;
    mtp_if_params.conditional.type   = cudaGraphCondTypeIf;
    mtp_if_params.conditional.size   = 1u;
    cudaGraphNode_t mtp_if_node      = nullptr;
    CUDA_CHECK(add_graph_node_compat(&mtp_if_node, root, &switch_node, 1, &mtp_if_params));

    cudaGraph_t mtp_body              = mtp_if_params.conditional.phGraph_out[0];
    const k::LocalTopKEntry* mtp_peer = (rt_.tp_size() == 2) ? mtp_peer_topk_dev_ : nullptr;
    int32_t* p1_in_toks               = mtp_tail_toks_dev_ + 0;
    int32_t* p1_out_toks              = mtp_tail_toks_dev_ + 2;
    int32_t* p2_out_toks              = mtp_tail_toks_dev_ + 4;
    auto* p1_dists                    = mtp_tail_dists_dev_ + 0;
    auto* p2_dists                    = mtp_tail_dists_dev_ + 2;

    // 4a: Pass 0 head + TopK + context-calibrated 0-KL q_0 Top-2 / Early-Exit / Tree-3..7 gate!
    cudaGraph_t p0_head_child = capture_child(s, [&](cudaStream_t cs) {
        enqueue_mtp_head_topk1(fused_mtp_head, /*force_full_topk=*/true, cs);
        if (rt_.tp_size() == 2) {
            comm::launch_tp2_exchange_topk(
                cs, rt_.comm()->device_handle(), /*slot=*/127u,
                reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), 1, k::kDraftSupport);
        }
        CondMtpEarlyExitParams ee{};
        ee.cont_handle        = (depth >= 2) ? cont_h[1] : cudaGraphConditionalHandle{};
        ee.tree4_handle       = cudaGraphConditionalHandle{};
        ee.cum_reach_dev      = mtp_cum_reach_dev_;
        ee.top2_prob_dev      = mtp_top2_prob_dev_;
        ee.actual_depth_dev   = mtp_actual_depth_dev_;
        ee.choose_tree4_dev   = mtp_choose_tree4_dev_;
        ee.out_b1_dev         = mtp_b1_dev_;
        ee.eos_token_dev      = eos_token_dev;
        ee.min_reach_prob     = ctx_gate.early_exit_min_reach;
        const bool tree3_only = (depth == 2);
        const bool all_mode   = (spec_tree_mode_ == k::SpecTreeMode::All);
        ee.tree4_min_top2_prob =
            all_mode ? std::min(0.12f, ctx_gate.tree4_min_top2_prob) : ctx_gate.tree4_min_top2_prob;
        ee.tree4_max_top1_prob =
            tree3_only ? (all_mode ? 0.50f : 0.42f)
                       : (all_mode ? std::max(0.72f, ctx_gate.tree4_max_top1_prob)
                                   : std::min(0.72f, ctx_gate.tree4_max_top1_prob));
        ee.tree56_min_top2_prob =
            all_mode ? std::min(0.14f, ctx_gate.tree56_min_top2_prob) : ctx_gate.tree56_min_top2_prob;
        ee.tree56_max_top1_prob =
            all_mode ? std::max(0.84f, ctx_gate.tree56_max_top1_prob) : ctx_gate.tree56_max_top1_prob;
        ee.tree_draft_temp_scale = tree_draft_temp_scale_;
        ee.allow_tree4           = (allow_tree4 && depth >= 2) ? 1 : 0;
        ee.allow_tree3           = (allow_tree4 && depth >= 2) ? (tree3_only ? 2 : 1) : 0;
        ee.tree_max_m            = tree_max_m;
        ee.max_depth             = depth;
        step_mtp_sample_top2_from_topk_cond(
            mtp_local_topk_dev_, mtp_peer, k::kDraftSupport, mtp_cfg_dev_, &mtp_in_dev_->dpos[0],
            &mtp_in_dev_->draw_ctr, mtp_in_dev_, &mtp_drafts_dev_[0], &mtp_tmp_dists_dev_[0],
            slot_mtp_dists_dev_, slot_tree_dists_dev_, mtp_pass0_out_mapped_, ee, cs);
    });
    cudaGraphNode_t prev_node = nullptr;
    CUDA_CHECK(cudaGraphAddChildGraphNode(&prev_node, mtp_body, nullptr, 0, p0_head_child));
    CUDA_CHECK(cudaGraphDestroy(p0_head_child));

    // 4b: Pass 1..depth-1:
    //   - When allow_tree567: Pass 1 is SWITCH(3): 0=skip, 1=T=1 linear/Tree-4, 2=T=2 dual-branch
    //     [a1,b1] (Tree-5/6/7), followed by Pass-2 Tree SWITCH(3) (0=skip, 1=Tree-6, 2=Tree-7)!
    //   - When !allow_tree567: Pass 1..depth-1 are IF(cont_h[d]).
    for (int32_t d = 1; d < depth; ++d) {
        if (d == 1 && allow_tree567) {
            cudaGraphNodeParams p1_sw_params{};
            p1_sw_params.type               = cudaGraphNodeTypeConditional;
            p1_sw_params.conditional.handle = cont_h[1];
            p1_sw_params.conditional.type   = cudaGraphCondTypeSwitch;
            p1_sw_params.conditional.size   = 3u;
            cudaGraphNode_t p1_sw_node      = nullptr;
            CUDA_CHECK(add_graph_node_compat(&p1_sw_node, mtp_body, &prev_node, 1, &p1_sw_params));

            // Branch 1: T=1 linear / Tree-4 (2+1) Pass 1.
            cudaGraph_t p1_lin_child = capture_child(s, [&](cudaStream_t cs) {
                fwd.run_mtp_step(&mtp_drafts_dev_[0], ws.mtp_hid, &mtp_in_dev_->dpos[1], 1,
                                 mtp_btable_dev_, max_keys, /*batched=*/false, 1, 1, nullptr, 0, cs,
                                 /*cache_only=*/false, /*last_row_only=*/false,
                                 /*reuse_selected_from_prev=*/true);
                enqueue_mtp_head_topk1(fused_mtp_head, /*force_full_topk=*/false, cs);
                if (rt_.tp_size() == 2) {
                    comm::launch_tp2_exchange_topk(
                        cs, rt_.comm()->device_handle(), /*slot=*/127u,
                        reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                        reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), 1, k::kDraftSupport);
                }
                CondMtpEarlyExitParams ee{};
                ee.cont_handle =
                    (depth > 2) ? cont_h[2] : cudaGraphConditionalHandle{};
                ee.cum_reach_dev    = mtp_cum_reach_dev_;
                ee.actual_depth_dev = mtp_actual_depth_dev_;
                ee.choose_tree4_dev = mtp_choose_tree4_dev_;
                ee.min_reach_prob   = ctx_gate.early_exit_min_reach;
                ee.max_depth        = depth;
                step_mtp_sample_from_topk_cond(
                    mtp_local_topk_dev_, mtp_peer, 1, k::kDraftSupport, mtp_cfg_dev_,
                    &mtp_in_dev_->dpos[1], 1, &mtp_in_dev_->draw_ctr, &mtp_drafts_dev_[1],
                    &mtp_tmp_dists_dev_[1], ee, cs);
            });
            cudaGraphNode_t b1_inner = nullptr;
            CUDA_CHECK(cudaGraphAddChildGraphNode(&b1_inner, p1_sw_params.conditional.phGraph_out[1],
                                                  nullptr, 0, p1_lin_child));
            CUDA_CHECK(cudaGraphDestroy(p1_lin_child));

            // Branch 2: T=2 dual-branch [a1, b1] Pass 1 (Tree-5/6/7) with fused NVFP4 TopK32 head!
            cudaGraph_t p1_tree_child = capture_child(s, [&](cudaStream_t cs) {
                step_cond_tree_prep_pass1(mtp_in_dev_, &mtp_drafts_dev_[0], mtp_b1_dev_, ws.mtp_hid,
                                          mtp_prev_h_dev_, ws.dsa_selected, max_keys,
                                          mtp_tail_in_dev_, p1_in_toks, cs);
                fwd.run_mtp_step(p1_in_toks, mtp_prev_h_dev_, mtp_tail_in_dev_->pos_pass1, /*T=*/2,
                                 mtp_btable_dev_, max_keys, /*batched=*/false, 1, 2, nullptr, 0, cs,
                                 /*cache_only=*/false, /*last_row_only=*/false,
                                 /*reuse_selected_from_prev=*/true, &mtp_tail_in_dev_->tree_pass1);
                enqueue_mtp_head_topk_batched(2, fused_t2, cs);
                if (rt_.tp_size() == 2) {
                    comm::launch_tp2_exchange_topk(
                        cs, rt_.comm()->device_handle(), /*slot=*/127u,
                        reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                        reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), 2, k::kDraftSupport);
                }
                CondMtpEarlyExitParams ee{};
                ee.cont_handle      = pass2_tree_h;
                ee.cum_reach_dev    = mtp_cum_reach_dev_;
                ee.top2_prob_dev    = mtp_top2_prob_dev_;
                ee.actual_depth_dev = mtp_actual_depth_dev_;
                ee.choose_tree4_dev = mtp_choose_tree4_dev_;
                ee.eos_token_dev    = eos_token_dev;
                ee.min_reach_prob   = ctx_gate.early_exit_min_reach;
                ee.tree_max_m       = tree_max_m;
                ee.max_depth        = depth;
                step_mtp_sample_tree_pass1_cond(
                    mtp_local_topk_dev_, mtp_peer, k::kDraftSupport, mtp_cfg_dev_, mtp_tail_in_dev_,
                    p1_out_toks, p1_dists, &mtp_drafts_dev_[1], &mtp_tmp_dists_dev_[1], ee, cs);
            });
            cudaGraphNode_t b2_inner = nullptr;
            CUDA_CHECK(cudaGraphAddChildGraphNode(&b2_inner, p1_sw_params.conditional.phGraph_out[2],
                                                  nullptr, 0, p1_tree_child));
            CUDA_CHECK(cudaGraphDestroy(p1_tree_child));
            prev_node = p1_sw_node;

            // Pass-2 Tree SWITCH(3): 0=skip (Tree-5/lin), 1=Tree-6 T=1 [a2], 2=Tree-7 T=2 [a2,b2].
            if (pass2_tree_h) {
                cudaGraphNodeParams p2_sw_params{};
                p2_sw_params.type               = cudaGraphNodeTypeConditional;
                p2_sw_params.conditional.handle = pass2_tree_h;
                p2_sw_params.conditional.type   = cudaGraphCondTypeSwitch;
                p2_sw_params.conditional.size   = 3u;
                cudaGraphNode_t p2_sw_node      = nullptr;
                CUDA_CHECK(
                    add_graph_node_compat(&p2_sw_node, mtp_body, &prev_node, 1, &p2_sw_params));

                for (int32_t t2_br = 1; t2_br <= 2; ++t2_br) {
                    if (t2_br == 2 && tree_max_m < 7) continue;
                    const int32_t T2 = t2_br;
                    cudaGraph_t p2_child = capture_child(s, [&](cudaStream_t cs) {
                        fwd.run_mtp_step(p1_out_toks, ws.mtp_hid, mtp_tail_in_dev_->pos_pass2, T2,
                                         mtp_btable_dev_, max_keys, /*batched=*/false, 1, T2,
                                         nullptr, 0, cs, /*cache_only=*/false,
                                         /*last_row_only=*/false, /*reuse_selected_from_prev=*/true,
                                         &mtp_tail_in_dev_->tree_pass2);
                        enqueue_mtp_head_topk_batched(T2, (T2 == 2) ? fused_t2 : fused_mtp_head, cs);
                        if (rt_.tp_size() == 2) {
                            comm::launch_tp2_exchange_topk(
                                cs, rt_.comm()->device_handle(), /*slot=*/127u,
                                reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                                reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), T2,
                                k::kDraftSupport);
                        }
                        step_mtp_sample_from_topk(mtp_local_topk_dev_, mtp_peer, T2,
                                                  k::kDraftSupport, mtp_cfg_dev_,
                                                  mtp_tail_in_dev_->pos_pass2, /*draft_idx=*/2,
                                                  mtp_tail_in_dev_->draw_ctr_2, p2_out_toks,
                                                  p2_dists, cs);
                    });
                    cudaGraphNode_t p2_inner = nullptr;
                    CUDA_CHECK(cudaGraphAddChildGraphNode(
                        &p2_inner, p2_sw_params.conditional.phGraph_out[t2_br], nullptr, 0,
                        p2_child));
                    CUDA_CHECK(cudaGraphDestroy(p2_child));
                }
                prev_node = p2_sw_node;
            }
            continue;
        }

        cudaGraphNodeParams pass_if_params{};
        pass_if_params.type               = cudaGraphNodeTypeConditional;
        pass_if_params.conditional.handle = cont_h[static_cast<std::size_t>(d)];
        pass_if_params.conditional.type   = cudaGraphCondTypeIf;
        pass_if_params.conditional.size   = 1u;
        cudaGraphNode_t pass_if_node      = nullptr;
        CUDA_CHECK(add_graph_node_compat(&pass_if_node, mtp_body, &prev_node, 1, &pass_if_params));

        cudaGraph_t pass_body  = pass_if_params.conditional.phGraph_out[0];
        cudaGraph_t pass_child = capture_child(s, [&](cudaStream_t cs) {
            fwd.run_mtp_step(&mtp_drafts_dev_[d - 1], ws.mtp_hid, &mtp_in_dev_->dpos[d], 1,
                             mtp_btable_dev_, max_keys, /*batched=*/false, 1, 1, nullptr, 0, cs,
                             /*cache_only=*/false, /*last_row_only=*/false,
                             /*reuse_selected_from_prev=*/true);
            enqueue_mtp_head_topk1(fused_mtp_head, /*force_full_topk=*/false, cs);
            if (rt_.tp_size() == 2) {
                comm::launch_tp2_exchange_topk(
                    cs, rt_.comm()->device_handle(), /*slot=*/127u,
                    reinterpret_cast<const comm::TopKPair*>(mtp_local_topk_dev_),
                    reinterpret_cast<comm::TopKPair*>(mtp_peer_topk_dev_), 1, k::kDraftSupport);
            }
            CondMtpEarlyExitParams ee{};
            ee.cont_handle =
                (d + 1 < depth) ? cont_h[static_cast<std::size_t>(d + 1)]
                                : cudaGraphConditionalHandle{};
            ee.cum_reach_dev    = mtp_cum_reach_dev_;
            ee.actual_depth_dev = mtp_actual_depth_dev_;
            ee.choose_tree4_dev = mtp_choose_tree4_dev_;
            ee.min_reach_prob   = ctx_gate.early_exit_min_reach;
            ee.max_depth        = depth;
            step_mtp_sample_from_topk_cond(
                mtp_local_topk_dev_, mtp_peer, 1, k::kDraftSupport, mtp_cfg_dev_,
                &mtp_in_dev_->dpos[d], d, &mtp_in_dev_->draw_ctr, &mtp_drafts_dev_[d],
                &mtp_tmp_dists_dev_[d], ee, cs);
        });
        cudaGraphNode_t pass_inner = nullptr;
        CUDA_CHECK(cudaGraphAddChildGraphNode(&pass_inner, pass_body, nullptr, 0, pass_child));
        CUDA_CHECK(cudaGraphDestroy(pass_child));
        prev_node = pass_if_node;
    }

    // 4c: Finish node (copies drafts + actual_depth + tree shape + b1 + tail a2/b2/a3/b3 + dists + timing!).
    cudaGraph_t finish_child = capture_child(s, [&](cudaStream_t cs) {
        step_mtp_finish(mtp_drafts_dev_, mtp_tmp_dists_dev_, mtp_in_dev_, slot_mtp_dists_dev_,
                        mtp_out_mapped_, cs, fused_timing_mapped_, mtp_actual_depth_dev_,
                        mtp_choose_tree4_dev_, mtp_b1_dev_, slot_tree_dists_dev_,
                        allow_tree567 ? p1_out_toks : nullptr,
                        (allow_tree567 && pass2_tree_h) ? p2_out_toks : nullptr,
                        allow_tree567 ? p1_dists : nullptr,
                        (allow_tree567 && pass2_tree_h) ? p2_dists : nullptr,
                        allow_tree567 ? mtp_tail_out_mapped_ : nullptr);
    });
    cudaGraphNode_t finish_node = nullptr;
    CUDA_CHECK(cudaGraphAddChildGraphNode(&finish_node, mtp_body, &prev_node, 1, finish_child));
    CUDA_CHECK(cudaGraphDestroy(finish_child));
}
#endif

BatchStepRunner::CondGraphExecutable& BatchStepRunner::get_or_build_cond_graph(
    int32_t W, int32_t depth, int32_t max_keys, int32_t tree_max_m, bool fused_mtp_head) {
    const CondGraphKey key{W, depth, max_keys, tree_max_m, fused_mtp_head};
    if (auto* hit = cond_graphs_.find(key); hit != nullptr) return *hit;

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (cond_graphs_.needs_eviction()) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        cond_graphs_.evict_lru();
    }

    // Seed benign dummy inputs before sub-graph captures.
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
    std::memset(mtp_tail_in_host_, 0, sizeof(MtpTreeTailInDev));
    mtp_tail_in_host_->slot       = -1;
    mtp_tail_in_host_->tree_pass1 = k::spec_tree_make_mtp_dual_branch(-2, 1);
    mtp_tail_in_host_->tree_pass2 = k::spec_tree_make_mtp_dual_branch(-2, 2);
    std::memset(fused_timing_host_, 0, sizeof(FusedStepTimingDev));

    auto& ws                = rt_.ws();
    auto& st                = rt_.state();
    auto& fwd               = rt_.forward();
    const int32_t v_local   = kVocab / rt_.tp_size();
    const int32_t v_off     = rt_.tp_rank() * v_local;
    const int32_t max_pages = st.max_pages_per_seq();
    const int32_t cap       = st.capacity();
    cudaStream_t s          = rt_.stream();

    auto capture_child = [&](cudaStream_t cap_s, auto&& fn) -> cudaGraph_t {
        cudaGraph_t child = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal));
        try {
            fn(cap_s);
        } catch (...) {
            cudaGraph_t discard = nullptr;
            (void)cudaStreamEndCapture(cap_s, &discard);
            if (discard) (void)cudaGraphDestroy(discard);
            throw;
        }
        CUDA_CHECK(cudaStreamEndCapture(cap_s, &child));
        return child;
    };

    auto exec_ptr = std::make_unique<CondGraphExecutable>();
    CUDA_CHECK(cudaGraphCreate(&exec_ptr->graph, 0));
    cudaGraph_t root = exec_ptr->graph;

    cudaGraphConditionalHandle switch_commit_h{};
    cudaGraphConditionalHandle run_mtp_h{};
    std::array<cudaGraphConditionalHandle, kMtpDrafts> cont_h{};
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&switch_commit_h, root, 0,
                                                cudaGraphCondAssignDefault));
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&run_mtp_h, root, 0, cudaGraphCondAssignDefault));
    for (int32_t d = 1; d < depth; ++d) {
        CUDA_CHECK(cudaGraphConditionalHandleCreate(&cont_h[static_cast<std::size_t>(d)], root, 0,
                                                    cudaGraphCondAssignDefault));
    }

    const bool anchor0_in_place = (W > 1) && (W <= 8);

    // Node 1: Trunk Verify + Bridge (left-aligns [0..cnt) and sets switch_commit_h + run_mtp_h).
    cudaGraph_t verify_child = capture_child(s, [&](cudaStream_t cs) {
        step_copy_batch_in(in_dev_, in_mapped_, 1, W, cs, fused_timing_mapped_);
        step_batch_prep(in_dev_, 1, W, slot_token_counts_dev_, st.block_tables_dev(), max_pages,
                        seq_cfgs_dev_, row_cfgs_dev_, batch_block_tables_dev_, cs);
        StepIo io{};
        io.pass                 = (W == 1) ? Pass::Decode : Pass::Verify;
        io.T                    = W;
        io.tokens               = in_dev_->tokens;
        io.positions            = in_dev_->positions;
        io.last_position        = std::max(0, max_keys - 1);
        io.batched              = true;
        io.B                    = 1;
        io.T_per_seq            = W;
        io.active_slots         = in_dev_->active_slots;
        io.block_tables         = batch_block_tables_dev_;
        io.max_pages_per_seq    = max_pages;
        io.compute_logits       = true;
        io.last_row_only        = false;
        io.force_exact_head_dev = &in_dev_->head_tiles.force_exact;
        io.exact_row_mask_dev   = &in_dev_->head_tiles.exact_row_mask;
        io.gdp_anchor0_in_place = anchor0_in_place;
        fwd.run_trunk(io, cs, (rt_.tp_size() == 2) ? &in_dev_->head_tiles : nullptr);

        auto* local_stats                    = k::topk_packed_stats(ws.local_topk, W, kTargetVerifyK);
        const k::LocalTopKEntry* verify_peer = nullptr;
        const k::LocalTopKStats* peer_stats  = nullptr;
        k::head_verify_topk(ws.logits, W, v_local, v_off, kTargetVerifyK, row_cfgs_dev_,
                            ws.local_topk, ws.sample_ws, ws.sample_ws_bytes, cs, nullptr,
                            W > 1 ? in_dev_->drafts : nullptr, W,
                            static_cast<const uint32_t*>(mask_dev_.p), in_dev_->mask_row_idx,
                            nullptr, local_stats);
        if (rt_.tp_size() == 2) {
            comm::launch_tp2_exchange_topk_with_stats(cs, rt_.comm()->device_handle(), /*slot=*/126u,
                                                      ws.local_topk, ws.peer_topk, W,
                                                      kTargetVerifyK);
            verify_peer = ws.peer_topk;
            peer_stats  = k::topk_packed_stats(ws.peer_topk, W, kTargetVerifyK);
        }
        step_batched_verify_accept(ws.local_topk, verify_peer, 1, W, kTargetVerifyK, in_dev_,
                                   seq_cfgs_dev_, out_dev_, slot_mtp_dists_dev_, dims::kTokEos, cs,
                                   local_stats, peer_stats);
        step_save_committed_hidden(ws.mtp_trunk_hidden(), 1, W, in_dev_->active_slots,
                                   out_dev_->licensed_count, slot_mtp_hidden_dev_, cs);
        step_copy_batch_out(out_mapped_, out_dev_, 1, W, cs);

        step_verify_to_mtp_bridge_cond(
            in_dev_, out_dev_, seq_cfgs_dev_, ws.mtp_trunk_hidden(), st.block_tables_dev(),
            max_pages, W, depth, dims::kTokEos, cap, &mtp_in_mapped_->draw_ctr, mtp_in_dev_,
            mtp_btable_dev_, mtp_commit_h_dev_, mtp_cfg_dev_, switch_commit_h, run_mtp_h,
            mtp_cum_reach_dev_, mtp_actual_depth_dev_, mtp_choose_tree4_dev_, mtp_b1_dev_,
            fused_timing_mapped_, cs);
    });
    cudaGraphNode_t verify_node = nullptr;
    CUDA_CHECK(cudaGraphAddChildGraphNode(&verify_node, root, nullptr, 0, verify_child));
    CUDA_CHECK(cudaGraphDestroy(verify_child));

    // Node 2 (CONCURRENT with MTP!): Dedicated gdp_fold_stream_ child graph depending ONLY on
    // verify_node — overlaps GDP fold behind MTP Pass 0 with zero memory/state hazards!
    if (W > 1) {
        cudaGraph_t fold_child = capture_child(gdp_fold_stream_, [&](cudaStream_t fs) {
            k::gdp_fold_batched(st.gdp_pool(), st.gdp_records(), 1, W, in_dev_->active_slots,
                                out_dev_->licensed_count, fs, nullptr,
                                /*anchor0_in_place=*/anchor0_in_place);
        });
        cudaGraphNode_t fold_node = nullptr;
        CUDA_CHECK(cudaGraphAddChildGraphNode(&fold_node, root, &verify_node, 1, fold_child));
        CUDA_CHECK(cudaGraphDestroy(fold_child));
    }

    append_cond_mtp_tail(root, verify_node, W, depth, max_keys, tree_max_m, fused_mtp_head,
                         &in_dev_->seq_eos_tokens[0], switch_commit_h, run_mtp_h, cont_h);

    CUDA_CHECK(cudaGraphInstantiate(&exec_ptr->exec, root, graph_instantiate_flags()));
    CUDA_CHECK(cudaGraphUpload(exec_ptr->exec, s));
    return cond_graphs_.insert(key, std::move(exec_ptr));
#else
    (void)W;
    (void)depth;
    (void)max_keys;
    (void)tree_max_m;
    (void)fused_mtp_head;
    throw std::logic_error("BatchStepRunner: CUDA 13.0 conditional MTP kernels not compiled in");
#endif
}

BatchStepRunner::CondGraphExecutable& BatchStepRunner::get_or_build_cond_tree_graph(
    int32_t M, int32_t depth, int32_t max_keys, int32_t tree_max_m, bool fused_mtp_head) {
    const CondTreeGraphKey key{M, depth, max_keys, tree_max_m, fused_mtp_head};
    if (auto* hit = cond_tree_graphs_.find(key); hit != nullptr) return *hit;

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (cond_tree_graphs_.needs_eviction()) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        cond_tree_graphs_.evict_lru();
    }

    // Seed benign dummy inputs before sub-graph captures.
    std::memset(tree_in_host_, 0, sizeof(TreeStepInDev));
    const int32_t len_a    = (M >= 6) ? 3 : std::max<int32_t>(1, M - 2);
    const int32_t len_b    = std::max<int32_t>(0, M - 1 - len_a);
    const int32_t dummy[3] = {0, 0, 0};
    tree_in_host_->tree    = k::spec_tree_make_depth1_top2(0, dummy, std::min<int32_t>(len_a, 3),
                                                           dummy, std::min<int32_t>(len_b, 3),
                                                           true);
    tree_in_host_->tree.active_slot = -1;
    tree_in_host_->tree.pos0        = -1;
    tree_in_host_->eos_token        = dims::kTokEos;
    for (int32_t i = 0; i < k::kSpecTreeMaxNodes; ++i) tree_in_host_->positions[i] = -1;

    std::memset(mtp_in_host_, 0, sizeof(MtpStepInDev));
    mtp_in_host_->slot = -1;
    for (int32_t i = 0; i < kStepMaxTokens; ++i) mtp_in_host_->pos0[i] = -1;
    for (int32_t d = 0; d < kMtpDrafts; ++d) mtp_in_host_->dpos[d] = -1;
    std::memset(mtp_tail_in_host_, 0, sizeof(MtpTreeTailInDev));
    mtp_tail_in_host_->slot       = -1;
    mtp_tail_in_host_->tree_pass1 = k::spec_tree_make_mtp_dual_branch(-2, 1);
    mtp_tail_in_host_->tree_pass2 = k::spec_tree_make_mtp_dual_branch(-2, 2);
    std::memset(fused_timing_host_, 0, sizeof(FusedStepTimingDev));

    auto& ws                 = rt_.ws();
    auto& st                 = rt_.state();
    auto& fwd                = rt_.forward();
    const int32_t v_local    = kVocab / rt_.tp_size();
    const int32_t v_off      = rt_.tp_rank() * v_local;
    const int32_t max_pages  = st.max_pages_per_seq();
    const int32_t cap        = st.capacity();
    const int32_t max_commit = std::min(M, kStepMaxTokens);
    cudaStream_t s           = rt_.stream();

    auto capture_child = [&](cudaStream_t cap_s, auto&& fn) -> cudaGraph_t {
        cudaGraph_t child = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal));
        try {
            fn(cap_s);
        } catch (...) {
            cudaGraph_t discard = nullptr;
            (void)cudaStreamEndCapture(cap_s, &discard);
            if (discard) (void)cudaGraphDestroy(discard);
            throw;
        }
        CUDA_CHECK(cudaStreamEndCapture(cap_s, &child));
        return child;
    };

    auto exec_ptr = std::make_unique<CondGraphExecutable>();
    CUDA_CHECK(cudaGraphCreate(&exec_ptr->graph, 0));
    cudaGraph_t root = exec_ptr->graph;

    cudaGraphConditionalHandle switch_commit_h{};
    cudaGraphConditionalHandle run_mtp_h{};
    std::array<cudaGraphConditionalHandle, kMtpDrafts> cont_h{};
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&switch_commit_h, root, 0,
                                                cudaGraphCondAssignDefault));
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&run_mtp_h, root, 0, cudaGraphCondAssignDefault));
    for (int32_t d = 1; d < depth; ++d) {
        CUDA_CHECK(cudaGraphConditionalHandleCreate(&cont_h[static_cast<std::size_t>(d)], root, 0,
                                                    cudaGraphCondAssignDefault));
    }

    // Node 1: Trunk Tree Verify + TopK + Lossless SpecInfer Verify-Accept + Bridge to MTP!
    cudaGraph_t verify_child = capture_child(s, [&](cudaStream_t cs) {
        step_copy_tree_in(tree_in_dev_, tree_in_mapped_, cs, fused_timing_mapped_);
        step_tree_prep(tree_in_dev_, slot_token_counts_dev_, st.block_tables_dev(), max_pages,
                       seq_cfgs_dev_, batch_block_tables_dev_, cs);

        StepIo io{};
        io.pass                 = Pass::Verify;
        io.T                    = M;
        io.tokens               = tree_in_dev_->tree.tokens;
        io.positions            = tree_in_dev_->positions;
        io.last_position        = std::max(0, max_keys - 1);
        io.block_table          = batch_block_tables_dev_;
        io.batched              = false;
        io.B                    = 1;
        io.T_per_seq            = M;
        io.max_pages_per_seq    = max_pages;
        io.tree                 = &tree_in_dev_->tree;
        io.compute_logits       = true;
        io.last_row_only        = false;
        io.allow_screened_head  = true;
        io.force_exact_head_dev = &tree_in_dev_->force_exact;
        io.gdp_anchor0_in_place = true;
        fwd.run_trunk(io, cs, nullptr);

        auto* local_stats                   = k::topk_packed_stats(ws.local_topk, M, kTargetVerifyK);
        const k::LocalTopKEntry* peer       = nullptr;
        const k::LocalTopKStats* peer_stats = nullptr;
        k::head_verify_topk(ws.logits, M, v_local, v_off, kTargetVerifyK, seq_cfgs_dev_,
                            ws.local_topk, ws.sample_ws, ws.sample_ws_bytes, cs,
                            &tree_in_dev_->tree, nullptr, M, nullptr, nullptr, nullptr,
                            local_stats);
        if (rt_.tp_size() == 2) {
            comm::launch_tp2_exchange_topk_with_stats(cs, rt_.comm()->device_handle(), /*slot=*/126u,
                                                      ws.local_topk, ws.peer_topk, M,
                                                      kTargetVerifyK);
            peer       = ws.peer_topk;
            peer_stats = k::topk_packed_stats(ws.peer_topk, M, kTargetVerifyK);
        }

        step_tree_verify_accept(ws.local_topk, peer, M, kTargetVerifyK, tree_in_dev_, seq_cfgs_dev_,
                                slot_tree_dists_dev_, out_dev_, tree_commit_dev_, cs, local_stats,
                                peer_stats);
        step_copy_batch_out(out_mapped_, out_dev_, 1, kStepMaxTokens, cs);

        step_tree_verify_to_mtp_bridge_cond(
            tree_in_dev_, out_dev_, tree_commit_dev_, seq_cfgs_dev_, ws.mtp_trunk_hidden(),
            st.block_tables_dev(), max_pages, max_commit, depth, cap, &mtp_in_mapped_->draw_ctr,
            mtp_in_dev_, mtp_btable_dev_, mtp_commit_h_dev_, slot_mtp_hidden_dev_, mtp_cfg_dev_,
            switch_commit_h, run_mtp_h, mtp_cum_reach_dev_, mtp_actual_depth_dev_,
            mtp_choose_tree4_dev_, mtp_b1_dev_, fused_timing_mapped_, cs);
    });
    cudaGraphNode_t verify_node = nullptr;
    CUDA_CHECK(cudaGraphAddChildGraphNode(&verify_node, root, nullptr, 0, verify_child));
    CUDA_CHECK(cudaGraphDestroy(verify_child));

    // Node 2 (CONCURRENT with MTP!): Overlap BOTH gdp_tree_fold AND trunk dsa_tree_commit_kv
    // behind MTP Pass 0..depth-1 on gdp_fold_stream_ (zero buffer overlap: MTP only reads/writes
    // layer-8 kMtpCache, mtp_btable_dev_, and mtp_commit_h_dev_, never trunk GDP/DSA caches!).
    cudaGraph_t fold_child = capture_child(gdp_fold_stream_, [&](cudaStream_t fs) {
        k::gdp_tree_fold(st.gdp_pool(), st.gdp_records(), tree_commit_dev_, fs, nullptr,
                         /*anchor0_in_place=*/true);
        k::dsa_tree_commit_kv(st.trunk_dsa_commit_caches(), batch_block_tables_dev_,
                              tree_commit_dev_, fs);
    });
    cudaGraphNode_t fold_node = nullptr;
    CUDA_CHECK(cudaGraphAddChildGraphNode(&fold_node, root, &verify_node, 1, fold_child));
    CUDA_CHECK(cudaGraphDestroy(fold_child));

    // Nodes 3 & 4: Unpadded SWITCH(0..max_commit) MTP Pass 0 + dynamic Tree-3..7 / linear tail + Finish!
    append_cond_mtp_tail(root, verify_node, max_commit, depth, max_keys, tree_max_m,
                         fused_mtp_head, &tree_in_dev_->eos_token, switch_commit_h, run_mtp_h,
                         cont_h);

    CUDA_CHECK(cudaGraphInstantiate(&exec_ptr->exec, root, graph_instantiate_flags()));
    CUDA_CHECK(cudaGraphUpload(exec_ptr->exec, s));
    return cond_tree_graphs_.insert(key, std::move(exec_ptr));
#else
    (void)M;
    (void)depth;
    (void)max_keys;
    (void)tree_max_m;
    (void)fused_mtp_head;
    throw std::logic_error("BatchStepRunner: CUDA 13.0 conditional tree kernels not compiled in");
#endif
}

bool BatchStepRunner::try_run_single_cond_verify_and_mtp_draft(const BatchDecodeEntry& e,
                                                               BatchDecodeOutput& r) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (!cond_graph_ || !use_graphs_ || !rt_.has_mtp()) return false;
    if (e.active_slot < 0 || e.active_slot >= max_running_) return false;
    if (!e.enable_mtp || e.forced_token >= 0) return false;
    if (has_allowlist_filter(e.sampling)) return false;
    if (e.has_any_logit_mask) return false;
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

    const int32_t need_tree_room = (depth == 2) ? 3 : 4;
    const bool tree_temp_ok =
        (spec_tree_mode_ == k::SpecTreeMode::All) ||
        (e.sampling.temperature <= spec_tree_auto_max_temp_);
    const bool allow_tree4 =
        (spec_tree_mode_ != k::SpecTreeMode::Off) && tree_temp_ok && (depth >= 2) &&
        (remaining - W >= need_tree_room) && (e.pos0 + W + need_tree_room <= max_pos) &&
        (e.forced_count == 0) && e.override_drafts.empty() &&
        (e.sampling.target_filter.size == 0) && !e.sampling.replay_seed;
    int32_t tree_max_m = allow_tree4 ? 4 : 0;
    if (allow_tree4 && weights_support_screened_t5_plus(rt_.weights()) && spec_tree_max_m_ >= 5 &&
        max_keys < 131072 && depth >= 3 && (remaining - W >= 5) && (e.pos0 + W + 4 <= max_pos) &&
        (verify_max_keys == k::select_mtp_keys_bucket(e.pos0 + W + 4, cap))) {
        tree_max_m = std::clamp<int32_t>(
            std::min<int32_t>(spec_tree_max_m_, std::min<int32_t>(7, remaining - W)), 5, 7);
    }

    CondGraphExecutable& g =
        get_or_build_cond_graph(W, depth, max_keys, tree_max_m, can_fuse_mtp_head(e.sampling));

    const auto t0 = std::chrono::steady_clock::now();

    in_host_->active_slots[0]  = e.active_slot;
    in_host_->pos0[0]          = e.pos0;
    in_host_->forced_tokens[0] = -1;
    in_host_->forced_count[0]  = e.forced_count;
    in_host_->draft_counts[0]  = draft_count;
    in_host_->draft_kind[0]    = use_mtp ? 1 : 0;
    in_host_->enable_mtp[0]    = 1;
    in_host_->seq_steps[0]     = rt_.next_seq();
    in_host_->cfgs[0]             = e.sampling;
    in_host_->cfgs[0].seed        = e.seed;
    in_host_->remaining_tokens[0] = remaining;
    in_host_->has_seq_eos         = 1;
    in_host_->seq_eos_tokens[0]   = e.eos_token;
    // Leak 2 + full-Z guard: force exact full-vocab lm_head for penalties, allowlist, or full-Z top_p.
    if (requires_exact_head(e.sampling)) {
        in_host_->head_tiles.set_all_exact();
    } else {
        in_host_->head_tiles.select(nullptr, 0);
    }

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

    mtp_in_host_->draw_ctr      = e.sampling.replay_seed ? 0u : rt_.next_seq();
    mtp_out_host_->actual_depth = 0;
    mtp_out_host_->choose_tree4 = 0;
    mtp_out_host_->b1           = -1;
    std::memset(mtp_tail_out_host_, 0, sizeof(MtpTreeTailOutDev));
    std::memset(fused_timing_host_, 0, sizeof(FusedStepTimingDev));
    __atomic_thread_fence(__ATOMIC_RELEASE);

    cudaStream_t s = rt_.stream();
    g.launch(s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    const auto t_end = std::chrono::steady_clock::now();

    const int32_t cnt = __atomic_load_n(&out_host_->licensed_count[0], __ATOMIC_ACQUIRE);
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

    const bool hit_eos =
        (e.eos_token >= 0) && cnt > 0 && r.licensed[static_cast<std::size_t>(cnt - 1)] == e.eos_token;
    r.allow_gen_end_checkpoint = true;
    if (cnt > 0 && (e.pos0 + cnt) % k::kDsaPageTokens == 0) {
        const auto row = static_cast<std::size_t>(e.active_slot) * kStepMaxTokens + cnt - 1;
        CUDA_CHECK(cudaMemcpyAsync(rt_.slot_last_hidden(e.active_slot),
                                   slot_mtp_hidden_dev_ + row * kHidden,
                                   kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s));
    }

    int32_t drafted_dep = 0;
    const int32_t reported_actual_depth =
        __atomic_load_n(&mtp_out_host_->actual_depth, __ATOMIC_ACQUIRE);
    const auto slot_u = static_cast<std::size_t>(e.active_slot);
    if (!hit_eos && cnt > 0 && reported_actual_depth > 0) {
        const int32_t actual = std::clamp(reported_actual_depth, 1, depth);
        for (int32_t d = 0; d < actual; ++d) {
            slot_mtp_drafts_[slot_u][static_cast<std::size_t>(d)] = mtp_out_host_->drafts[d];
        }
        slot_mtp_count_[slot_u] = actual;
        drafted_dep             = actual;
        const int32_t tree_m    = __atomic_load_n(&mtp_out_host_->choose_tree4, __ATOMIC_ACQUIRE);
        if (tree_max_m >= 4 && tree_m > 0 && mtp_out_host_->b1 >= 0 &&
            mtp_out_host_->b1 != mtp_out_host_->drafts[0]) {
            const bool point_mass  = !(e.sampling.temperature > 0.0f);
            const int32_t root_tok = r.licensed[static_cast<std::size_t>(cnt - 1)];
            if (tree_m >= 5 && tree_m <= 7) {
                const MtpTreeTailOutDev tout = *mtp_tail_out_host_;
                const int32_t len_a          = (tree_m >= 6) ? 3 : 2;
                const int32_t len_b          = (tree_m == 7) ? 3 : 2;
                const int32_t br_a[3]        = {mtp_out_host_->drafts[0], tout.a2, tout.a3};
                const int32_t br_b[3]        = {mtp_out_host_->b1, tout.b2, tout.b3};
                slot_mtp_tree_[slot_u] =
                    k::spec_tree_make_depth1_top2(root_tok, br_a, len_a, br_b, len_b, point_mass);
                for (int32_t d = 0; d < len_a; ++d) {
                    slot_mtp_drafts_[slot_u][static_cast<std::size_t>(d)] = br_a[d];
                }
                slot_mtp_count_[slot_u] = len_a;
                drafted_dep             = len_a;
            } else {
                const int32_t len_a   = (tree_m == 3) ? 1 : ((actual >= 2) ? 2 : 1);
                const int32_t br_a[2] = {mtp_out_host_->drafts[0], mtp_out_host_->drafts[1]};
                const int32_t br_b[1] = {mtp_out_host_->b1};
                slot_mtp_tree_[slot_u] =
                    k::spec_tree_make_depth1_top2(root_tok, br_a, len_a, br_b, 1, point_mass);
            }
            slot_has_tree_[slot_u] = 1u;
        } else {
            slot_has_tree_[slot_u] = 0u;
        }
    } else {
        slot_mtp_count_[slot_u] = 0;
        slot_has_tree_[slot_u]  = 0u;
    }

    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
    const uint64_t ts     = fused_timing_host_->t_start_ns;
    const uint64_t tm     = fused_timing_host_->t_mid_ns;
    const uint64_t te     = fused_timing_host_->t_end_ns;
    double verify_ms      = total_ms;
    double draft_ms       = 0.0;
    if (!hit_eos && cnt > 0 && drafted_dep > 0) {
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
            draft_ms  = std::min(total_ms * 0.25, 0.55 * static_cast<double>(drafted_dep));
            verify_ms = std::max(0.05, total_ms - draft_ms);
        }
    }

    r.seconds                = total_ms * 1e-3;
    r.verify_ms              = verify_ms;
    r.draft_ms               = draft_ms;
    r.verified_drafts        = W - 1;
    r.active_verified_drafts = W - 1;
    r.drafted_depth          = drafted_dep;
    r.max_keys_bucket        = max_keys;
    return true;
#else
    (void)e;
    (void)r;
    return false;
#endif
}

// -----------------------------------------------------------------------------
// Standard Continuous-Batching Trunk Step Graph (B = 1..32)
// -----------------------------------------------------------------------------

void BatchStepRunner::enqueue_step_graph(int32_t B_bucket, int32_t T_bucket, int32_t max_keys,
                                         bool compute_logits, cudaStream_t s) {
    auto& ws                = rt_.ws();
    auto& st                = rt_.state();
    auto& fwd               = rt_.forward();
    const int32_t M         = B_bucket * T_bucket;
    const int32_t v_local   = kVocab / rt_.tp_size();
    const int32_t v_off     = rt_.tp_rank() * v_local;
    const int32_t max_pages = st.max_pages_per_seq();

    // 1. Copy compact inputs from zero-copy mapped host memory to device memory.
    step_copy_batch_in(in_dev_, in_mapped_, B_bucket, T_bucket, s);

    // 2. Prepare per-seq / per-row SamplingConfigs and gather physical KV block tables.
    step_batch_prep(in_dev_, B_bucket, T_bucket, slot_token_counts_dev_, st.block_tables_dev(),
                    max_pages, seq_cfgs_dev_, row_cfgs_dev_, batch_block_tables_dev_, s);

    // 3. Run 40-block Mistral 5 Nano trunk (Pass::Decode for T=1, Pass::Verify for T>1).
    StepIo io{};
    io.pass                 = (T_bucket == 1) ? Pass::Decode : Pass::Verify;
    io.T                    = M;
    io.tokens               = in_dev_->tokens;
    io.positions            = in_dev_->positions;
    io.last_position        = std::max(0, max_keys - 1);
    io.batched              = true;
    io.B                    = B_bucket;
    io.T_per_seq            = T_bucket;
    io.active_slots         = in_dev_->active_slots;
    io.block_tables         = batch_block_tables_dev_;
    io.max_pages_per_seq    = max_pages;
    io.compute_logits       = compute_logits;
    io.last_row_only        = false;
    const bool anchor0_in_place = (T_bucket > 1) && !(B_bucket == 1 && T_bucket >= 9);
    io.force_exact_head_dev = &in_dev_->head_tiles.force_exact;
    io.exact_row_mask_dev   = &in_dev_->head_tiles.exact_row_mask;
    io.gdp_anchor0_in_place = anchor0_in_place;
    fwd.run_trunk(io, s, (rt_.tp_size() == 2) ? &in_dev_->head_tiles : nullptr);

    // 4. Local Top-K extraction (target K=128 + exact full-vocab stats) + optional TP=2 merge.
    auto* local_stats                   = k::topk_packed_stats(ws.local_topk, M, kTargetVerifyK);
    const k::LocalTopKEntry* peer       = nullptr;
    const k::LocalTopKStats* peer_stats = nullptr;
    if (compute_logits) {
        k::head_verify_topk(ws.logits, M, v_local, v_off, kTargetVerifyK, row_cfgs_dev_,
                            ws.local_topk, ws.sample_ws, ws.sample_ws_bytes, s, nullptr,
                            T_bucket > 1 ? in_dev_->drafts : nullptr, T_bucket,
                            static_cast<const uint32_t*>(mask_dev_.p), in_dev_->mask_row_idx,
                            nullptr, local_stats);
        if (rt_.tp_size() == 2) {
            comm::launch_tp2_exchange_topk_with_stats(s, rt_.comm()->device_handle(), /*slot=*/126u,
                                                      ws.local_topk, ws.peer_topk, M,
                                                      kTargetVerifyK);
            peer       = ws.peer_topk;
            peer_stats = k::topk_packed_stats(ws.peer_topk, M, kTargetVerifyK);
        }
    }

    // 5. Batched exact greedy / lossless Leviathan / block_verify accept + token_counts update.
    step_batched_verify_accept(ws.local_topk, peer, B_bucket, T_bucket, kTargetVerifyK, in_dev_,
                               seq_cfgs_dev_, out_dev_, slot_mtp_dists_dev_, dims::kTokEos, s,
                               local_stats, peer_stats);

    // 6. Commit exact GDP recurrent/conv state for verify steps (T > 1).
    if (T_bucket > 1) {
        k::gdp_fold_batched(st.gdp_pool(), st.gdp_records(), B_bucket, T_bucket,
                            in_dev_->active_slots, out_dev_->licensed_count, s, nullptr,
                            /*anchor0_in_place=*/anchor0_in_place);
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
                                                             int32_t max_keys,
                                                             bool compute_logits) {
    const GraphKey key{B_bucket, T_bucket, max_keys, compute_logits};
    if (auto* hit = graphs_.find(key); hit != nullptr) return *hit;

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

    std::vector<int32_t> long_buckets;
    for (int32_t target : {65536, 131072, 262144, 524288}) {
        const int32_t bucket = k::select_mtp_keys_bucket(target, cap);
        if (bucket != dense_k &&
            std::find(long_buckets.begin(), long_buckets.end(), bucket) == long_buckets.end()) {
            long_buckets.push_back(bucket);
        }
    }

    const bool warm_trees =
        (spec_tree_mode_ != k::SpecTreeMode::Off) || lookup_graft_enabled_;
    const bool default_fused_head    = can_fuse_mtp_head(k::SamplingConfig{});
    const bool default_fused_head_t2 = can_fuse_mtp_head_t(2, k::SamplingConfig{});
    const int32_t default_tree_max_m =
        (weights_support_screened_t5_plus(rt_.weights()) && spec_tree_max_m_ >= 5)
            ? std::clamp<int32_t>(spec_tree_max_m_, 5, 7)
            : 4;
    auto warm_cond_graphs = [&](int32_t max_keys) {
        if (!cond_graph_ || !rt_.has_mtp()) return;
        const int32_t d = std::min<int32_t>(3, kMtpDrafts);
        if (d <= 0) return;
        const int32_t bucket_tree_max_m =
            (max_keys < 131072) ? default_tree_max_m : 4;
        for (int32_t w = 1; w <= d + 1; ++w) {
            (void)get_or_build_cond_graph(w, d, max_keys, /*tree_max_m=*/0, default_fused_head);
            if (spec_tree_mode_ != k::SpecTreeMode::Off) {
                (void)get_or_build_cond_graph(w, d, max_keys, bucket_tree_max_m,
                                              default_fused_head);
            }
        }
        if (spec_tree_mode_ != k::SpecTreeMode::Off) {
            if (kMtpDrafts >= 1) {
                (void)get_or_build_cond_graph(1, 1, max_keys, /*tree_max_m=*/0, default_fused_head);
                (void)get_or_build_cond_graph(2, 1, max_keys, /*tree_max_m=*/0, default_fused_head);
            }
            if (kMtpDrafts >= 2) {
                for (int32_t w = 1; w <= 3; ++w) {
                    (void)get_or_build_cond_graph(w, 2, max_keys, /*tree_max_m=*/4,
                                                  default_fused_head);
                }
                (void)get_or_build_cond_tree_graph(3, 2, max_keys, /*tree_max_m=*/4,
                                                   default_fused_head);
                (void)get_or_build_cond_tree_graph(4, 2, max_keys, /*tree_max_m=*/4,
                                                   default_fused_head);
            }
            if (kMtpDrafts >= 3) {
                (void)get_or_build_cond_tree_graph(3, 3, max_keys, bucket_tree_max_m,
                                                   default_fused_head);
                (void)get_or_build_cond_tree_graph(4, 3, max_keys, bucket_tree_max_m,
                                                   default_fused_head);
            }
        }
        if (lookup_graft_enabled_ || bucket_tree_max_m >= 5) {
            const int32_t tm = (spec_tree_mode_ != k::SpecTreeMode::Off) ? bucket_tree_max_m : 0;
            const int32_t max_m =
                (max_keys < 131072) ? std::clamp<int32_t>(spec_tree_max_m_, 4, 7) : 4;
            for (int32_t M = 4; M <= max_m; ++M) {
                (void)get_or_build_cond_tree_graph(M, d, max_keys, tm, default_fused_head);
            }
        }
    };

    for (int32_t max_keys : long_buckets) {
        (void)get_or_capture_graph(1, 1, max_keys);
        if (rt_.has_mtp()) {
            warm_cond_graphs(max_keys);
            for (int32_t depth : {3, 4, 5}) {
                if (depth > kMtpDrafts) continue;
                (void)get_or_capture_graph(1, depth + 1, max_keys);
                if (fused_verify_draft_) {
                    (void)get_or_capture_fused_graph(depth + 1, depth, max_keys, default_fused_head);
                }
            }
            (void)get_or_capture_mtp_graph(1, 3, max_keys, default_fused_head);
            (void)get_or_capture_mtp_graph(2, 3, max_keys, default_fused_head);
            (void)get_or_capture_mtp_graph(4, 3, max_keys, default_fused_head);
            if constexpr (kMtpDrafts >= 4) {
                (void)get_or_capture_mtp_graph(1, 4, max_keys, default_fused_head);
                (void)get_or_capture_mtp_graph(3, 4, max_keys, default_fused_head);
                (void)get_or_capture_mtp_graph(5, 4, max_keys, default_fused_head);
            }
            if constexpr (kMtpDrafts >= 5) {
                (void)get_or_capture_mtp_graph(1, 5, max_keys, default_fused_head);
                (void)get_or_capture_mtp_graph(4, 5, max_keys, default_fused_head);
                (void)get_or_capture_mtp_graph(6, 5, max_keys, default_fused_head);
            }
            if (warm_trees) {
                for (int32_t M : {3, 4, 5, 6, 7}) {
                    if (M == 3 || M == 5) {
                        if (lookup_graft_enabled_) (void)get_or_capture_tree_graph(M, max_keys);
                    } else {
                        (void)get_or_capture_tree_graph(M, max_keys);
                    }
                }
            }
            if (spec_tree_mode_ != k::SpecTreeMode::Off) {
                (void)get_or_capture_mtp_pass0_graph(1, max_keys, default_fused_head);
                (void)get_or_capture_mtp_pass0_graph(4, max_keys, default_fused_head);
                (void)get_or_capture_mtp_tail_lin_graph(2, max_keys, default_fused_head);
                (void)get_or_capture_mtp_tail_lin_graph(3, max_keys, default_fused_head);
                (void)get_or_capture_mtp_tail_tree_graph(6, max_keys, default_fused_head_t2);
                (void)get_or_capture_mtp_tail_tree_graph(7, max_keys, default_fused_head_t2);
            }
        }
        if (max_running_ >= 2 && rt_.has_mtp()) {
            const bool f2 = can_fuse_mtp_head_batched(2, {});
            (void)get_or_capture_graph(2, 3, max_keys);
            (void)get_or_capture_graph(2, 4, max_keys);
            for (int32_t depth : {2, 3}) {
                (void)get_or_capture_mtp_batch_graph(2, 1, depth, max_keys, f2);
                (void)get_or_capture_mtp_batch_graph(2, 2, depth, max_keys, f2);
            }
        }
        if (max_running_ >= 4 && rt_.has_mtp()) {
            const bool f4 = can_fuse_mtp_head_batched(4, {});
            (void)get_or_capture_graph(4, 2, max_keys);
            (void)get_or_capture_graph(4, 3, max_keys);
            for (int32_t depth : {1, 2}) {
                (void)get_or_capture_mtp_batch_graph(4, 1, depth, max_keys, f4);
                (void)get_or_capture_mtp_batch_graph(4, 2, depth, max_keys, f4);
            }
        }
    }

    (void)get_or_capture_graph(1, 1, dense_k);
    if (rt_.has_mtp()) {
        warm_cond_graphs(dense_k);
        for (int32_t depth = 1; depth <= kMtpDrafts; ++depth) {
            (void)get_or_capture_graph(1, depth + 1, dense_k);
            if (fused_verify_draft_) {
                (void)get_or_capture_fused_graph(depth + 1, depth, dense_k, default_fused_head);
            }
            for (int32_t c = 1; c <= depth + 1; ++c) {
                (void)get_or_capture_mtp_graph(c, depth, dense_k, default_fused_head);
            }
        }
        if (fused_verify_draft_) {
            (void)get_or_capture_fused_graph(1, 2, dense_k, default_fused_head);
            (void)get_or_capture_fused_graph(1, 3, dense_k, default_fused_head);
        }
        if (warm_trees) {
            if (lookup_graft_enabled_) (void)get_or_capture_tree_graph(3, dense_k);
            for (int32_t M : {4, 5, 6, 7}) {
                (void)get_or_capture_tree_graph(M, dense_k);
                if (spec_tree_mode_ != k::SpecTreeMode::Off && M >= 5) {
                    (void)get_or_capture_mtp_tail_tree_graph(M, dense_k, default_fused_head_t2);
                }
            }
        }
        if (spec_tree_mode_ != k::SpecTreeMode::Off) {
            for (int32_t c = 1; c <= 4; ++c) {
                (void)get_or_capture_mtp_pass0_graph(c, dense_k, default_fused_head);
            }
            for (int32_t depth = 2; depth <= kMtpDrafts; ++depth) {
                (void)get_or_capture_mtp_tail_lin_graph(depth, dense_k, default_fused_head);
            }
        }
    }
    if (max_running_ >= 2) {
        (void)get_or_capture_graph(2, 1, dense_k);
        if (rt_.has_mtp()) {
            const bool f2 = can_fuse_mtp_head_batched(2, {});
            (void)get_or_capture_graph(2, 3, dense_k);
            (void)get_or_capture_graph(2, 4, dense_k);
            for (int32_t depth : {2, 3}) {
                (void)get_or_capture_mtp_batch_graph(2, 1, depth, dense_k, f2);
                (void)get_or_capture_mtp_batch_graph(2, 2, depth, dense_k, f2);
            }
            if (fused_verify_draft_ && fused_batch_verify_draft_) {
                (void)get_or_capture_batched_fused_graph(2, 1, 0, dense_k, false);
                (void)get_or_capture_batched_fused_graph(2, 2, 1, dense_k, f2);
                if (cond_graph_) {
                    (void)get_or_build_batched_cond_graph(2, 3, 2, dense_k, f2);
                    (void)get_or_build_batched_cond_graph(2, 4, 3, dense_k, f2);
                } else {
                    (void)get_or_capture_batched_fused_graph(2, 3, 2, dense_k, f2);
                    (void)get_or_capture_batched_fused_graph(2, 4, 3, dense_k, f2);
                }
            }
        }
    }
    if (max_running_ >= 4 && rt_.has_mtp()) {
        const bool f4 = can_fuse_mtp_head_batched(4, {});
        (void)get_or_capture_graph(4, 1, dense_k);
        (void)get_or_capture_graph(4, 2, dense_k);
        (void)get_or_capture_graph(4, 3, dense_k);
        for (int32_t depth : {1, 2}) {
            (void)get_or_capture_mtp_batch_graph(4, 1, depth, dense_k, f4);
            (void)get_or_capture_mtp_batch_graph(4, 2, depth, dense_k, f4);
        }
        if (fused_verify_draft_ && fused_batch_verify_draft_) {
            (void)get_or_capture_batched_fused_graph(4, 1, 0, dense_k, false);
            (void)get_or_capture_batched_fused_graph(4, 2, 1, dense_k, f4);
            if (cond_graph_) {
                (void)get_or_build_batched_cond_graph(4, 3, 2, dense_k, f4);
            } else {
                (void)get_or_capture_batched_fused_graph(4, 3, 2, dense_k, f4);
            }
        }
    }
    if (max_running_ >= 8 && rt_.has_mtp()) {
        const bool f8 = can_fuse_mtp_head_batched(8, {});
        // Warm B=8 d=0 and B=8 d=1 (both 2-graph fallback and fused 1-graph!).
        (void)get_or_capture_graph(8, 1, dense_k);
        (void)get_or_capture_graph(8, 2, dense_k);
        (void)get_or_capture_mtp_batch_graph(8, 1, 0, dense_k, false);
        (void)get_or_capture_mtp_batch_graph(8, 1, 1, dense_k, f8);
        (void)get_or_capture_mtp_batch_graph(8, 2, 1, dense_k, f8);
        if (fused_verify_draft_ && fused_batch_verify_draft_) {
            (void)get_or_capture_batched_fused_graph(8, 1, 0, dense_k, false);
            (void)get_or_capture_batched_fused_graph(8, 2, 1, dense_k, f8);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
}

// -----------------------------------------------------------------------------
// B=1 Tree Verify Dispatch (Tree-4 (2+1) M=4 + Tree-5/6/7 + Hybrid SAM+MTP Graft)
// -----------------------------------------------------------------------------

bool BatchStepRunner::try_run_single_tree_verify_and_draft(const BatchDecodeEntry& e,
                                                           BatchDecodeOutput& r) {
    if (!rt_.has_mtp()) return false;
    if (e.active_slot < 0 || e.active_slot >= max_running_) return false;
    if (!e.enable_mtp || e.forced_token >= 0 || e.forced_count != 0) return false;
    if (!e.override_drafts.empty()) return false;
    if (e.sampling.target_filter.size > 0) return false;
    if (e.has_any_logit_mask) return false;
    for (const uint32_t* m : e.local_logit_masks) {
        if (m != nullptr) return false;
    }

    const auto slot_u   = static_cast<std::size_t>(e.active_slot);
    const bool has_tree = (slot_has_tree_[slot_u] != 0u);
    const bool has_graft = !e.lookup_graft_drafts.empty();
    if (!has_tree && !has_graft) return false;
    if (!has_graft && spec_tree_mode_ == k::SpecTreeMode::Off) return false;

    const int32_t cap = rt_.state().capacity();
    int32_t remaining = cap - e.pos0;
    if (e.remaining_output_tokens >= 0) {
        remaining = std::min(remaining, e.remaining_output_tokens);
    }
    const int32_t valid_pages = rt_.state().slot_valid_pages(e.active_slot);
    const int32_t max_pos =
        (valid_pages > 0) ? std::min(cap, valid_pages * k::kDsaPageTokens) : cap;

    cudaStream_t s = rt_.stream();
    k::SpecTreeDesc tree{};
    if (has_tree) {
        tree = slot_mtp_tree_[slot_u];
    } else {
        // Promote linear MTP cache to a SpecTreeDesc so medium-confidence SAM proposals can graft
        // alongside MTP without losing neural predictions on false SAM hits!
        int32_t n_mtp = slot_mtp_count_[slot_u];
        if (e.max_valid_drafts >= 0) n_mtp = std::min(n_mtp, e.max_valid_drafts);
        n_mtp = std::clamp(n_mtp, 0, kMtpDrafts);
        if (n_mtp <= 0) return false;
        const bool point_mass = !(e.sampling.temperature > 0.0f);
        tree = k::spec_tree_make_linear(e.anchor, slot_mtp_drafts_[slot_u].data(), n_mtp,
                                        point_mass);
        if (!point_mass) {
            CUDA_CHECK(cudaMemcpyAsync(
                slot_tree_dists_dev_ + slot_u * k::kSpecTreeMaxNodes,
                slot_mtp_dists_dev_ + slot_u * kMtpDrafts,
                static_cast<std::size_t>(n_mtp) * sizeof(k::DraftDistribution),
                cudaMemcpyDeviceToDevice, s));
        }
    }

    if (has_graft) {
        const bool screened_t5_plus =
            weights_support_screened_t5_plus(rt_.weights()) && (spec_tree_max_m_ >= 5);
        int32_t max_nodes = screened_t5_plus ? spec_tree_max_m_ : 4;
        max_nodes         = std::min({max_nodes, max_pos - e.pos0, remaining, k::kSpecTreeMaxNodes});
        if (max_nodes < 3) return false;
        int32_t graft_len = static_cast<int32_t>(e.lookup_graft_drafts.size());
        if (e.max_valid_drafts >= 0) graft_len = std::min(graft_len, e.max_valid_drafts);
        graft_len = std::min<int32_t>(graft_len, screened_t5_plus ? 3 : 2);
        if (graft_len > 0) {
            k::spec_tree_graft_lookup(tree, e.lookup_graft_drafts.data(), graft_len, max_nodes,
                                      /*protect_primary_child0=*/true);
        }
    }

    const int32_t M = tree.num_nodes;
    if (M < 3 || M > k::kSpecTreeMaxNodes) return false;
    if (e.max_valid_drafts >= 0 && e.max_valid_drafts < tree.max_depth) return false;
    if (remaining < M || e.pos0 < 0 || e.pos0 + M > cap || e.pos0 + M > max_pos) return false;

    const int32_t max_commit      = std::min(M, kStepMaxTokens);
    const int32_t requested       = e.next_mtp_drafts >= 0 ? e.next_mtp_drafts : e.max_valid_drafts;
    const int32_t depth           = std::clamp(requested >= 0 ? requested : kMtpDrafts, 0, kMtpDrafts);
    const int32_t verify_max_keys = k::select_mtp_keys_bucket(e.pos0 + M, cap);
    const int32_t mtp_max_keys =
        (depth > 0) ? k::select_mtp_keys_bucket(e.pos0 + max_commit + depth - 1, cap)
                    : verify_max_keys;

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    // 1-Graph Fused Conditional Tree Verify + Overlapped GDP/DSA Commit + MTP Draft:
    // ZERO inter-graph host sync, ZERO 2-graph penalty, overlapped gdp_tree_fold + dsa_tree_commit_kv!
    const bool can_cond_tree =
        cond_graph_ && use_graphs_ && (depth > 0) && (remaining - max_commit - 1 >= depth) &&
        (e.pos0 + max_commit + depth - 1 <= max_pos) && (verify_max_keys == mtp_max_keys);
    if (can_cond_tree) {
        const int32_t max_keys = verify_max_keys;
        const int32_t need_tree_room = (depth == 2) ? 3 : 4;
        const bool tree_temp_ok =
            (spec_tree_mode_ == k::SpecTreeMode::All) ||
            (e.sampling.temperature <= spec_tree_auto_max_temp_);
        const bool allow_tree4 =
            (spec_tree_mode_ != k::SpecTreeMode::Off) && tree_temp_ok && (depth >= 2) &&
            (remaining - max_commit >= need_tree_room) &&
            (e.pos0 + max_commit + need_tree_room <= max_pos) &&
            (e.sampling.target_filter.size == 0) && !e.sampling.replay_seed;
        int32_t tree_max_m = allow_tree4 ? 4 : 0;
        if (allow_tree4 && weights_support_screened_t5_plus(rt_.weights()) && spec_tree_max_m_ >= 5 &&
            max_keys < 131072 && depth >= 3 && (remaining - max_commit >= 5) &&
            (e.pos0 + max_commit + 4 <= max_pos) &&
            (verify_max_keys == k::select_mtp_keys_bucket(e.pos0 + max_commit + 4, cap))) {
            tree_max_m = std::clamp<int32_t>(
                std::min<int32_t>(spec_tree_max_m_, std::min<int32_t>(7, remaining - max_commit)),
                5, 7);
        }

        CondGraphExecutable& g = get_or_build_cond_tree_graph(
            M, depth, max_keys, tree_max_m, can_fuse_mtp_head(e.sampling));

        const auto t0 = std::chrono::steady_clock::now();

        tree.tokens[0]                  = e.anchor;
        tree.active_slot                = e.active_slot;
        tree.pos0                       = e.pos0;
        tree_in_host_->tree             = tree;
        tree_in_host_->cfg              = e.sampling;
        tree_in_host_->cfg.seed         = e.seed;
        tree_in_host_->seq_step         = rt_.next_seq();
        tree_in_host_->eos_token        = e.eos_token;
        tree_in_host_->force_exact      = requires_exact_head(e.sampling) ? 1 : 0;
        tree_in_host_->remaining_tokens = remaining;
        for (int32_t i = 0; i < k::kSpecTreeMaxNodes; ++i) {
            tree_in_host_->positions[i] = (i < M) ? (e.pos0 + i) : -1;
        }

        mtp_in_host_->draw_ctr      = e.sampling.replay_seed ? 0u : rt_.next_seq();
        mtp_out_host_->actual_depth = 0;
        mtp_out_host_->choose_tree4 = 0;
        mtp_out_host_->b1           = -1;
        std::memset(mtp_tail_out_host_, 0, sizeof(MtpTreeTailOutDev));
        std::memset(fused_timing_host_, 0, sizeof(FusedStepTimingDev));
        __atomic_thread_fence(__ATOMIC_RELEASE);

        g.launch(s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const auto t_end = std::chrono::steady_clock::now();

        const int32_t cnt = __atomic_load_n(&out_host_->licensed_count[0], __ATOMIC_ACQUIRE);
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

        const bool hit_eos =
            (e.eos_token >= 0) && cnt > 0 &&
            r.licensed[static_cast<std::size_t>(cnt - 1)] == e.eos_token;
        r.allow_gen_end_checkpoint = true;
        if (cnt > 0 && (e.pos0 + cnt) % k::kDsaPageTokens == 0) {
            const auto row = slot_u * kStepMaxTokens + cnt - 1;
            CUDA_CHECK(cudaMemcpyAsync(rt_.slot_last_hidden(e.active_slot),
                                       slot_mtp_hidden_dev_ + row * kHidden,
                                       kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                       s));
        }

        int32_t drafted_dep = 0;
        const int32_t reported_actual_depth =
            __atomic_load_n(&mtp_out_host_->actual_depth, __ATOMIC_ACQUIRE);
        if (!hit_eos && cnt > 0 && reported_actual_depth > 0) {
            const int32_t actual = std::clamp(reported_actual_depth, 1, depth);
            for (int32_t d = 0; d < actual; ++d) {
                slot_mtp_drafts_[slot_u][static_cast<std::size_t>(d)] = mtp_out_host_->drafts[d];
            }
            slot_mtp_count_[slot_u] = actual;
            drafted_dep             = actual;
            const int32_t tree_m    = __atomic_load_n(&mtp_out_host_->choose_tree4, __ATOMIC_ACQUIRE);
            if (tree_max_m >= 4 && tree_m > 0 && mtp_out_host_->b1 >= 0 &&
                mtp_out_host_->b1 != mtp_out_host_->drafts[0]) {
                const bool point_mass  = !(e.sampling.temperature > 0.0f);
                const int32_t root_tok = r.licensed[static_cast<std::size_t>(cnt - 1)];
                if (tree_m >= 5 && tree_m <= 7) {
                    const MtpTreeTailOutDev tout = *mtp_tail_out_host_;
                    const int32_t len_a          = (tree_m >= 6) ? 3 : 2;
                    const int32_t len_b          = (tree_m == 7) ? 3 : 2;
                    const int32_t br_a[3]        = {mtp_out_host_->drafts[0], tout.a2, tout.a3};
                    const int32_t br_b[3]        = {mtp_out_host_->b1, tout.b2, tout.b3};
                    slot_mtp_tree_[slot_u] =
                        k::spec_tree_make_depth1_top2(root_tok, br_a, len_a, br_b, len_b, point_mass);
                    for (int32_t d = 0; d < len_a; ++d) {
                        slot_mtp_drafts_[slot_u][static_cast<std::size_t>(d)] = br_a[d];
                    }
                    slot_mtp_count_[slot_u] = len_a;
                    drafted_dep             = len_a;
                } else {
                    const int32_t len_a   = (tree_m == 3) ? 1 : ((actual >= 2) ? 2 : 1);
                    const int32_t br_a[2] = {mtp_out_host_->drafts[0], mtp_out_host_->drafts[1]};
                    const int32_t br_b[1] = {mtp_out_host_->b1};
                    slot_mtp_tree_[slot_u] =
                        k::spec_tree_make_depth1_top2(root_tok, br_a, len_a, br_b, 1, point_mass);
                }
                slot_has_tree_[slot_u] = 1u;
            } else {
                slot_has_tree_[slot_u] = 0u;
            }
        } else {
            slot_mtp_count_[slot_u] = 0;
            slot_has_tree_[slot_u]  = 0u;
        }

        const double total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
        const uint64_t ts     = fused_timing_host_->t_start_ns;
        const uint64_t tm     = fused_timing_host_->t_mid_ns;
        const uint64_t te     = fused_timing_host_->t_end_ns;
        double verify_ms      = total_ms;
        double draft_ms       = 0.0;
        if (!hit_eos && cnt > 0 && drafted_dep > 0) {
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
                draft_ms  = std::min(total_ms * 0.25, 0.55 * static_cast<double>(drafted_dep));
                verify_ms = std::max(0.05, total_ms - draft_ms);
            }
        }

        r.seconds                = total_ms * 1e-3;
        r.verify_ms              = verify_ms;
        r.draft_ms               = draft_ms;
        r.verified_drafts        = M - 1;
        r.active_verified_drafts = M - 1;
        r.drafted_depth          = drafted_dep;
        r.max_keys_bucket        = max_keys;
        return true;
    }
#endif

    const int32_t max_keys = verify_max_keys;

    // Capture BEFORE timing and populating tree_in_host_ so capture never inflates SpecPolicy EMA.
    DecodeGraphExecutable* g = use_graphs_ ? &get_or_capture_tree_graph(M, max_keys) : nullptr;

    const auto t0 = std::chrono::steady_clock::now();

    tree.tokens[0]                  = e.anchor;
    tree.active_slot                = e.active_slot;
    tree.pos0                       = e.pos0;
    tree_in_host_->tree             = tree;
    tree_in_host_->cfg              = e.sampling;
    tree_in_host_->cfg.seed         = e.seed;
    tree_in_host_->seq_step         = rt_.next_seq();
    tree_in_host_->eos_token        = e.eos_token;
    // Leak 2 guard: force exact full-vocab lm_head for penalties or allowlist target_filter.
    tree_in_host_->force_exact      = requires_exact_head(e.sampling) ? 1 : 0;
    tree_in_host_->remaining_tokens = remaining;
    for (int32_t i = 0; i < k::kSpecTreeMaxNodes; ++i) {
        tree_in_host_->positions[i] = (i < M) ? (e.pos0 + i) : -1;
    }

    if (g != nullptr) {
        g->launch(s);
    } else {
        enqueue_tree_step_graph(M, max_keys, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const auto t_after_verify = std::chrono::steady_clock::now();
    const double verify_ms =
        std::chrono::duration<double, std::milli>(t_after_verify - t0).count();

    slot_has_tree_[slot_u] = 0u;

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
    const bool hit_eos = cnt > 0 && r.licensed[static_cast<std::size_t>(cnt - 1)] == e.eos_token;
    const bool refresh = e.enable_mtp && rt_.has_mtp() && !hit_eos && cnt > 0 && rem_after > 0;
    r.allow_gen_end_checkpoint = !rt_.has_mtp() || refresh || cnt == 1;
    if (rt_.has_mtp() && r.allow_gen_end_checkpoint && cnt > 0 &&
        (e.pos0 + cnt) % k::kDsaPageTokens == 0) {
        const auto row = slot_u * kStepMaxTokens + cnt - 1;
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
                           /*allow_tree=*/rem_after >= 4, e.eos_token);
        drafted_dep = slot_mtp_count_[slot_u];
    } else {
        clear_slot_drafts(e.active_slot);
    }
    const auto t_end      = std::chrono::steady_clock::now();
    const double draft_ms = refresh
                                ? std::chrono::duration<double, std::milli>(t_end - t_draft0).count()
                                : 0.0;

    r.seconds                = std::chrono::duration<double>(t_end - t0).count();
    r.verify_ms              = verify_ms;
    r.draft_ms               = draft_ms;
    r.verified_drafts        = M - 1;
    r.active_verified_drafts = M - 1;
    r.drafted_depth          = drafted_dep;
    r.max_keys_bucket        = max_keys;
    return true;
}

bool BatchStepRunner::try_run_single_verify_and_mtp_draft(const BatchDecodeEntry& e,
                                                          BatchDecodeOutput& r) {
    if (!fused_verify_draft_ || !rt_.has_mtp()) return false;
    if (e.active_slot < 0 || e.active_slot >= max_running_) return false;
    if (!e.enable_mtp || e.forced_token >= 0) return false;
    if (has_allowlist_filter(e.sampling)) return false;
    if (e.has_any_logit_mask) return false;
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

    const bool fused_head = can_fuse_mtp_head(e.sampling);
    DecodeGraphExecutable* g =
        use_graphs_ ? &get_or_capture_fused_graph(W, depth, max_keys, fused_head) : nullptr;

    const auto t0 = std::chrono::steady_clock::now();

    in_host_->active_slots[0]  = e.active_slot;
    in_host_->pos0[0]          = e.pos0;
    in_host_->forced_tokens[0] = -1;
    in_host_->forced_count[0]  = e.forced_count;
    in_host_->draft_counts[0]  = draft_count;
    in_host_->draft_kind[0]    = use_mtp ? 1 : 0;
    in_host_->enable_mtp[0]    = 1;
    in_host_->seq_steps[0]     = rt_.next_seq();
    in_host_->cfgs[0]             = e.sampling;
    in_host_->cfgs[0].seed        = e.seed;
    in_host_->remaining_tokens[0] = remaining;
    in_host_->has_seq_eos         = 1;
    in_host_->seq_eos_tokens[0]   = e.eos_token;
    // Leak 2 + full-Z guard: force exact full-vocab lm_head for penalties, allowlist, or full-Z top_p.
    if (requires_exact_head(e.sampling)) {
        in_host_->head_tiles.set_all_exact();
    } else {
        in_host_->head_tiles.select(nullptr, 0);
    }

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

    mtp_in_host_->draw_ctr = e.sampling.replay_seed ? 0u : rt_.next_seq();
    std::memset(fused_timing_host_, 0, sizeof(FusedStepTimingDev));

    cudaStream_t s = rt_.stream();
    if (g != nullptr) {
        g->launch(s);
    } else {
        enqueue_fused_verify_mtp_graph(W, depth, max_keys, fused_head, s);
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

    const bool hit_eos = cnt > 0 && r.licensed[static_cast<std::size_t>(cnt - 1)] == e.eos_token;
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

    r.seconds                = total_ms * 1e-3;
    r.verify_ms              = verify_ms;
    r.draft_ms               = draft_ms;
    r.verified_drafts        = W - 1;
    r.active_verified_drafts = W - 1;
    r.drafted_depth          = (!hit_eos && cnt > 0) ? depth : 0;
    r.max_keys_bucket        = max_keys;
    return true;
}

BatchDecodeOutput BatchStepRunner::run_single_verify_and_mtp_draft(const BatchDecodeEntry& entry) {
    BatchDecodeOutput out{};
    if (try_run_single_tree_verify_and_draft(entry, out)) {
        return out;
    }
    if (try_run_single_cond_verify_and_mtp_draft(entry, out)) {
        return out;
    }
    if (try_run_single_verify_and_mtp_draft(entry, out)) {
        return out;
    }
    auto outs = step_two_graph(std::span<const BatchDecodeEntry>(&entry, 1));
    return outs.empty() ? BatchDecodeOutput{} : outs[0];
}

bool BatchStepRunner::try_run_batched_verify_and_mtp_draft(
    std::span<const BatchDecodeEntry> entries, std::vector<BatchDecodeOutput>& results) {
    if (!fused_verify_draft_ || !fused_batch_verify_draft_ || !rt_.has_mtp()) return false;

    const int32_t B = static_cast<int32_t>(entries.size());
    if (B < 2 || B > max_running_) return false;

    struct PlanItem {
        std::array<int32_t, kStepMaxTokens> drafts{};
        int32_t remaining    = 0;
        int32_t draft_count  = 0;
        int32_t forced_cnt   = 0;
        int32_t target_depth = 0;
        bool use_mtp         = false;
        bool use_override    = false;
    };
    std::vector<PlanItem> plans(static_cast<std::size_t>(B));

    const int32_t cap = rt_.state().capacity();
    int32_t max_drafts     = 0;
    int32_t max_depth      = 0;
    bool any_enable_mtp    = false;
    bool compute_logits    = false;

    for (int32_t b = 0; b < B; ++b) {
        const auto& e = entries[static_cast<std::size_t>(b)];
        auto& p       = plans[static_cast<std::size_t>(b)];
        if (e.active_slot < 0 || e.active_slot >= max_running_ || e.pos0 < 0) return false;
        p.remaining = cap - e.pos0;
        if (e.remaining_output_tokens >= 0) {
            p.remaining = std::min(p.remaining, e.remaining_output_tokens);
        }
        if (p.remaining <= 0) return false;

        if (e.forced_token < 0) {
            compute_logits = true;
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
                for (int32_t j = 0; j < n; ++j) {
                    p.drafts[static_cast<std::size_t>(j)] =
                        e.override_drafts[static_cast<std::size_t>(j)];
                }
                p.draft_count  = n;
                p.forced_cnt   = e.forced_count;
                p.use_override = true;
            } else if (e.enable_mtp &&
                       slot_mtp_count_[static_cast<std::size_t>(e.active_slot)] > 0) {
                int32_t n = slot_mtp_count_[static_cast<std::size_t>(e.active_slot)];
                if (e.max_valid_drafts >= 0) n = std::min(n, e.max_valid_drafts);
                n = std::clamp(n, 0, kMtpDrafts);
                const auto& cached = slot_mtp_drafts_[static_cast<std::size_t>(e.active_slot)];
                for (int32_t j = 0; j < n; ++j) {
                    p.drafts[static_cast<std::size_t>(j)] = cached[static_cast<std::size_t>(j)];
                }
                p.draft_count = n;
                p.forced_cnt  = e.forced_count;
                p.use_mtp     = (n > 0);
            }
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

        if (e.enable_mtp) {
            any_enable_mtp = true;
            const int32_t requested =
                e.next_mtp_drafts >= 0 ? e.next_mtp_drafts : e.max_valid_drafts;
            p.target_depth = std::clamp(requested >= 0 ? requested : kMtpDrafts, 0, kMtpDrafts);
            max_depth      = std::max(max_depth, p.target_depth);
        }
    }

    if (!any_enable_mtp || !compute_logits) return false;

    const int32_t B_bucket = select_batch_bucket(B);
    const int32_t T_bucket = 1 + max_drafts;
    const int32_t M_bucket = B_bucket * T_bucket;
    if (M_bucket > kSmallSlotMaxMtpRows || M_bucket > kMaxBatchTokens) return false;

    int32_t max_end_pos_verify = 1;
    int32_t max_end_pos_mtp    = 1;
    for (int32_t b = 0; b < B; ++b) {
        const auto& e = entries[static_cast<std::size_t>(b)];
        const auto& p = plans[static_cast<std::size_t>(b)];
        const int32_t vend = e.pos0 + p.draft_count + 1;
        max_end_pos_verify = std::max(max_end_pos_verify, vend);
        const int32_t mend = vend + std::max<int32_t>(0, p.target_depth - 1);
        max_end_pos_mtp    = std::max(max_end_pos_mtp, mend);
    }
    const int32_t verify_max_keys = k::select_mtp_keys_bucket(max_end_pos_verify, cap);
    const int32_t mtp_max_keys    = k::select_mtp_keys_bucket(max_end_pos_mtp, cap);
    if (verify_max_keys != mtp_max_keys) return false;
    const int32_t max_keys = verify_max_keys;

    const bool fused_head = (max_depth > 0) && can_fuse_mtp_head_batched(B_bucket, entries);
    const bool use_batched_cond =
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
        cond_graph_ && use_graphs_ && (max_depth >= 2);
#else
        false;
#endif
    CondGraphExecutable* cond_exec =
        use_batched_cond
            ? &get_or_build_batched_cond_graph(B_bucket, T_bucket, max_depth, max_keys, fused_head)
            : nullptr;
    DecodeGraphExecutable* graph_exec =
        (!use_batched_cond && use_graphs_)
            ? &get_or_capture_batched_fused_graph(B_bucket, T_bucket, max_depth, max_keys,
                                                  fused_head)
            : nullptr;

    const auto t0 = std::chrono::steady_clock::now();

    int32_t mask_count          = 0;
    std::uint32_t per_row_exact = 0u;
    bool any_exact_needed       = false;
    bool exact_overflow_32      = false;
    int32_t exact_active_rows   = 0;
    int32_t total_active_rows   = 0;
    std::vector<const uint32_t*> active_masks;
    auto& st = rt_.state();

    mtp_batch_in_host_->B_active  = B;
    mtp_batch_in_host_->nt_w      = (T_bucket > 1) ? T_bucket : 0;
    mtp_batch_in_host_->max_depth = max_depth;

    for (int32_t b = 0; b < B_bucket; ++b) {
        const int32_t base = b * T_bucket;
        if (b < B) {
            const auto& e = entries[static_cast<std::size_t>(b)];
            const auto& p = plans[static_cast<std::size_t>(b)];
            in_host_->active_slots[b]     = e.active_slot;
            in_host_->pos0[b]             = e.pos0;
            in_host_->forced_tokens[b]    = e.forced_token;
            in_host_->forced_count[b]     = p.forced_cnt;
            in_host_->draft_counts[b]     = p.draft_count;
            in_host_->draft_kind[b]       = p.use_mtp ? 1 : 0;
            in_host_->enable_mtp[b]       = e.enable_mtp ? 1 : 0;
            in_host_->seq_steps[b]        = rt_.next_seq();
            in_host_->cfgs[b]             = e.sampling;
            in_host_->cfgs[b].seed        = e.seed;
            in_host_->remaining_tokens[b] = p.remaining;
            in_host_->has_seq_eos         = 1;
            in_host_->seq_eos_tokens[b]   = e.eos_token;

            mtp_batch_in_host_->depth[b]      = e.enable_mtp ? p.target_depth : 0;
            mtp_batch_in_host_->copy_pages[b] = st.slot_valid_pages(e.active_slot);
            mtp_batch_in_host_->draw_ctr[b] =
                (e.enable_mtp && p.target_depth > 0 && !e.sampling.replay_seed) ? rt_.next_seq() : 0u;

            const bool seq_needs_exact = requires_exact_head(e.sampling);

            in_host_->tokens[base]    = e.anchor;
            in_host_->positions[base] = e.pos0;
            for (int32_t j = 0; j < T_bucket; ++j) {
                const bool active_row = (j <= p.draft_count);
                if (active_row) ++total_active_rows;
                if (j > 0) {
                    in_host_->tokens[base + j] =
                        active_row ? p.drafts[static_cast<std::size_t>(j - 1)] : e.anchor;
                    in_host_->positions[base + j] = active_row ? (e.pos0 + j) : -1;
                }
                in_host_->drafts[base + j] =
                    (j < p.draft_count) ? p.drafts[static_cast<std::size_t>(j)] : 0;

                const uint32_t* m =
                    (active_row && static_cast<std::size_t>(j) < e.local_logit_masks.size())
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

                // Angle 16.1 fix: never mark inactive filler rows (j > p.draft_count) in
                // exact_row_mask or count them toward set_all_exact()!
                const bool row_exact = active_row && ((m != nullptr) || seq_needs_exact);
                if (row_exact) {
                    any_exact_needed = true;
                    ++exact_active_rows;
                    const int32_t row_idx = base + j;
                    if (row_idx < 32) {
                        per_row_exact |= (1u << row_idx);
                    } else {
                        exact_overflow_32 = true;
                    }
                }
            }
        } else {
            in_host_->active_slots[b]     = -1;
            in_host_->pos0[b]             = -1;
            in_host_->forced_tokens[b]    = -1;
            in_host_->forced_count[b]     = 0;
            in_host_->draft_counts[b]     = 0;
            in_host_->draft_kind[b]       = 0;
            in_host_->enable_mtp[b]       = 0;
            in_host_->seq_steps[b]        = 0;
            in_host_->remaining_tokens[b] = 0;
            in_host_->seq_eos_tokens[b]   = dims::kTokEos;
            in_host_->cfgs[b]             = k::SamplingConfig{};

            mtp_batch_in_host_->depth[b]      = 0;
            mtp_batch_in_host_->copy_pages[b] = 0;
            mtp_batch_in_host_->draw_ctr[b]   = 0u;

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
    }

    if (mask_count > 0 && rt_.tp_size() == 2 &&
        static_cast<int32_t>(active_masks.size()) == B * T_bucket) {
        std::vector<uint32_t> flat(active_masks.size() * mask_words_);
        for (std::size_t i = 0; i < active_masks.size(); ++i) {
            std::memcpy(flat.data() + i * mask_words_, active_masks[i],
                        mask_words_ * sizeof(uint32_t));
        }
        in_host_->head_tiles.select(flat.data(), static_cast<int>(active_masks.size()));
    } else if (any_exact_needed) {
        const bool all_exact =
            exact_overflow_32 || (exact_active_rows >= B * T_bucket) || (M_bucket > 32);
        if (all_exact) {
            in_host_->head_tiles.set_all_exact();
        } else {
            in_host_->head_tiles.select(nullptr, 0);
            in_host_->head_tiles.exact_row_mask = per_row_exact;
        }
    } else {
        in_host_->head_tiles.select(nullptr, 0);
    }
    (void)total_active_rows;

    std::memset(fused_timing_host_, 0, sizeof(FusedStepTimingDev));
    __atomic_thread_fence(__ATOMIC_RELEASE);

    if (cond_exec != nullptr) {
        cond_exec->launch(s);
    } else if (graph_exec != nullptr) {
        graph_exec->launch(s);
    } else {
        enqueue_batched_fused_verify_mtp_graph(B_bucket, T_bucket, max_depth, max_keys, fused_head,
                                               s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    const auto t_end = std::chrono::steady_clock::now();

    results.assign(static_cast<std::size_t>(B), BatchDecodeOutput{});
    int32_t executed_depth = 0;
    for (int32_t b = 0; b < B; ++b) {
        const auto& e     = entries[static_cast<std::size_t>(b)];
        const auto& p     = plans[static_cast<std::size_t>(b)];
        auto& r           = results[static_cast<std::size_t>(b)];
        const int32_t cnt = __atomic_load_n(&out_host_->licensed_count[b], __ATOMIC_ACQUIRE);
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
        const bool hit_eos =
            (e.eos_token >= 0) && cnt > 0 && r.licensed[static_cast<std::size_t>(cnt - 1)] == e.eos_token;
        const bool refresh = e.enable_mtp && !hit_eos && cnt > 0 && remaining > 0;
        r.allow_gen_end_checkpoint = refresh || cnt == 1;
        if (r.allow_gen_end_checkpoint && cnt > 0 && (e.pos0 + cnt) % k::kDsaPageTokens == 0) {
            const auto row = static_cast<std::size_t>(e.active_slot) * kStepMaxTokens + cnt - 1;
            CUDA_CHECK(cudaMemcpyAsync(rt_.slot_last_hidden(e.active_slot),
                                       slot_mtp_hidden_dev_ + row * kHidden,
                                       kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                       s));
        }

        const int32_t act_d = std::clamp(
            __atomic_load_n(&mtp_batch_out_host_->actual_depth[b], __ATOMIC_ACQUIRE), 0, max_depth);
        if (refresh && act_d > 0) {
            for (int32_t d = 0; d < act_d; ++d) {
                slot_mtp_drafts_[static_cast<std::size_t>(e.active_slot)][static_cast<std::size_t>(d)] =
                    mtp_batch_out_host_->drafts[d][b];
            }
            slot_mtp_count_[static_cast<std::size_t>(e.active_slot)] = act_d;
            slot_has_tree_[static_cast<std::size_t>(e.active_slot)]  = 0u;
            executed_depth = std::max(executed_depth, act_d);
        } else {
            slot_mtp_count_[static_cast<std::size_t>(e.active_slot)] = 0;
            slot_has_tree_[static_cast<std::size_t>(e.active_slot)]  = 0u;
        }
    }

    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
    const uint64_t ts     = fused_timing_host_->t_start_ns;
    const uint64_t tm     = fused_timing_host_->t_mid_ns;
    const uint64_t te     = fused_timing_host_->t_end_ns;
    double verify_ms      = total_ms;
    double draft_ms       = 0.0;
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
    } else if (executed_depth > 0) {
        draft_ms  = std::min(total_ms * 0.25, 0.75 * static_cast<double>(executed_depth));
        verify_ms = std::max(0.05, total_ms - draft_ms);
    } else {
        draft_ms  = std::min(total_ms * 0.05, 0.20);
        verify_ms = std::max(0.05, total_ms - draft_ms);
    }

    int32_t active_verified_drafts = 0;
    for (int32_t b = 0; b < B; ++b) active_verified_drafts += plans[static_cast<std::size_t>(b)].draft_count;

    const double secs = total_ms * 1e-3;
    for (auto& r : results) {
        r.seconds                = secs;
        r.verify_ms              = verify_ms;
        r.draft_ms               = draft_ms;
        r.verified_drafts        = T_bucket - 1;
        r.active_verified_drafts = active_verified_drafts;
        r.drafted_depth          = executed_depth;
        r.max_keys_bucket        = max_keys;
    }
    return true;
}

std::vector<BatchDecodeOutput> BatchStepRunner::step(std::span<const BatchDecodeEntry> entries) {
    if (entries.size() == 1) {
        BatchDecodeOutput out{};
        if (try_run_single_tree_verify_and_draft(entries[0], out)) {
            return {out};
        }
        if (try_run_single_cond_verify_and_mtp_draft(entries[0], out)) {
            return {out};
        }
        if (try_run_single_verify_and_mtp_draft(entries[0], out)) {
            return {out};
        }
    } else if (entries.size() >= 2) {
        std::vector<BatchDecodeOutput> outs;
        if (try_run_batched_verify_and_mtp_draft(entries, outs)) {
            return outs;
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
        p.remaining   = rt_.state().capacity() - e.pos0;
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
            for (int32_t j = 0; j < n; ++j) {
                p.drafts[static_cast<std::size_t>(j)] = e.override_drafts[static_cast<std::size_t>(j)];
            }
            p.draft_count  = n;
            p.forced_cnt   = e.forced_count;
            p.use_override = true;
        } else if (e.enable_mtp && rt_.has_mtp() && e.active_slot >= 0 &&
                   slot_mtp_count_[static_cast<std::size_t>(e.active_slot)] > 0) {
            int32_t n = slot_mtp_count_[static_cast<std::size_t>(e.active_slot)];
            if (e.max_valid_drafts >= 0) n = std::min(n, e.max_valid_drafts);
            n = std::clamp(n, 0, kMtpDrafts);
            const auto& cached = slot_mtp_drafts_[static_cast<std::size_t>(e.active_slot)];
            for (int32_t j = 0; j < n; ++j) {
                p.drafts[static_cast<std::size_t>(j)] = cached[static_cast<std::size_t>(j)];
            }
            p.draft_count = n;
            p.forced_cnt  = e.forced_count;
            p.use_mtp     = (n > 0);
        }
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
    const int32_t M_bucket = B_bucket * T_bucket;
    int32_t max_end_pos    = 1;
    for (int32_t b = 0; b < B; ++b) {
        max_end_pos = std::max(max_end_pos,
                               entries[static_cast<std::size_t>(b)].pos0 +
                                   plans[static_cast<std::size_t>(b)].draft_count + 1);
    }
    const int32_t max_keys = k::select_mtp_keys_bucket(max_end_pos, rt_.state().capacity());

    const bool compute_logits = std::any_of(entries.begin(), entries.end(), [](const auto& e) {
        return e.active_slot >= 0 && e.forced_token < 0;
    });
    DecodeGraphExecutable* graph_exec =
        use_graphs_ ? &get_or_capture_graph(B_bucket, T_bucket, max_keys, compute_logits) : nullptr;

    const auto t0 = std::chrono::steady_clock::now();

    // Populate zero-copy mapped host input struct and compute per-row exact_row_mask
    // (Leak 2: penalties & allowlist target_filter; F12: partial-batch constrained masks).
    int32_t mask_count          = 0;
    std::uint32_t per_row_exact = 0u;
    bool any_exact_needed       = false;
    bool exact_overflow_32      = false;
    int32_t exact_active_rows   = 0;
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
            in_host_->cfgs[b]             = e.sampling;
            in_host_->cfgs[b].seed        = e.seed;
            in_host_->remaining_tokens[b] = p.remaining;
            in_host_->has_seq_eos         = 1;
            in_host_->seq_eos_tokens[b]   = e.eos_token;

            const bool seq_needs_exact = requires_exact_head(e.sampling);

            in_host_->tokens[base]    = e.anchor;
            in_host_->positions[base] = e.pos0;
            for (int32_t j = 0; j < T_bucket; ++j) {
                const bool active_row = (j <= p.draft_count);
                if (j > 0) {
                    in_host_->tokens[base + j] =
                        active_row ? p.drafts[static_cast<std::size_t>(j - 1)] : e.anchor;
                    in_host_->positions[base + j] = active_row ? (e.pos0 + j) : -1;
                }
                in_host_->drafts[base + j] =
                    (j < p.draft_count) ? p.drafts[static_cast<std::size_t>(j)] : 0;

                const uint32_t* m =
                    (active_row && static_cast<std::size_t>(j) < e.local_logit_masks.size())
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

                // Angle 16.1 fix: never mark inactive filler rows (j > p.draft_count) in
                // exact_row_mask or count them toward set_all_exact()!
                const bool row_exact = active_row && ((m != nullptr) || seq_needs_exact);
                if (row_exact) {
                    any_exact_needed = true;
                    ++exact_active_rows;
                    const int32_t row_idx = base + j;
                    if (row_idx < 32) {
                        per_row_exact |= (1u << row_idx);
                    } else {
                        exact_overflow_32 = true;
                    }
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
    }

    // Configure HeadTiles tile-skip vs per-row exact_row_mask (Leak 2 + F12):
    //   - All active rows masked on TP=2 -> HeadTiles tile-skip exact full-vocab lm_head.
    //   - Partial masks / penalties / target_filter -> per-row exact_row_mask (force_exact == 0)
    //     so unconstrained peers in the same batch remain on screened Q6Split!
    //   - All rows needing exact or M > 32 -> set_all_exact().
    if (mask_count > 0 && rt_.tp_size() == 2 &&
        static_cast<int32_t>(active_masks.size()) == B * T_bucket) {
        std::vector<uint32_t> flat(active_masks.size() * mask_words_);
        for (std::size_t i = 0; i < active_masks.size(); ++i) {
            std::memcpy(flat.data() + i * mask_words_, active_masks[i],
                        mask_words_ * sizeof(uint32_t));
        }
        in_host_->head_tiles.select(flat.data(), static_cast<int>(active_masks.size()));
    } else if (any_exact_needed) {
        const bool all_exact =
            exact_overflow_32 || (exact_active_rows >= B * T_bucket) || (M_bucket > 32);
        if (all_exact) {
            in_host_->head_tiles.set_all_exact();
        } else {
            // Keep force_exact == 0 so unconstrained/unpenalized peers stay on screened Q6Split.
            in_host_->head_tiles.select(nullptr, 0);
            in_host_->head_tiles.exact_row_mask = per_row_exact;
        }
    } else {
        in_host_->head_tiles.select(nullptr, 0);
    }

    if (graph_exec != nullptr) {
        graph_exec->launch(s);
    } else {
        enqueue_step_graph(B_bucket, T_bucket, max_keys, compute_logits, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const auto t_after_verify = std::chrono::steady_clock::now();
    const double verify_ms =
        std::chrono::duration<double, std::milli>(t_after_verify - t0).count();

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
        const bool hit_eos =
            cnt > 0 && r.licensed[static_cast<std::size_t>(cnt - 1)] == e.eos_token;
        const bool refresh = e.enable_mtp && rt_.has_mtp() && !hit_eos && cnt > 0 && remaining > 0;
        r.allow_gen_end_checkpoint = !rt_.has_mtp() || refresh || cnt == 1;
        if (rt_.has_mtp() && r.allow_gen_end_checkpoint && cnt > 0 &&
            (e.pos0 + cnt) % k::kDsaPageTokens == 0) {
            const auto row = static_cast<std::size_t>(e.active_slot) * kStepMaxTokens + cnt - 1;
            CUDA_CHECK(cudaMemcpyAsync(rt_.slot_last_hidden(e.active_slot),
                                       slot_mtp_hidden_dev_ + row * kHidden,
                                       kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                       s));
        }

        if (refresh) {
            MtpBatchJob job{};
            job.slot          = e.active_slot;
            job.mtp_start_pos = e.pos0;
            job.commit_count  = cnt;
            for (int32_t j = 0; j < cnt; ++j) {
                job.commit_toks[static_cast<std::size_t>(j)] =
                    r.licensed[static_cast<std::size_t>(j)];
            }
            job.sampling = e.sampling;
            job.seed     = e.seed;
            const int32_t requested = e.next_mtp_drafts >= 0 ? e.next_mtp_drafts
                                                             : e.max_valid_drafts;
            job.depth = std::min(requested >= 0 ? requested : kMtpDrafts, remaining - 1);
            bool has_masks = e.has_any_logit_mask;
            for (const uint32_t* m : e.local_logit_masks) {
                if (m != nullptr) {
                    has_masks = true;
                    break;
                }
            }
            // Lowered remaining >= 7 -> >= 4 so Tree-4 (2+1) (M=4) can draft near output limit!
            job.allow_tree = (B == 1) && (spec_tree_mode_ != k::SpecTreeMode::Off) && !has_masks &&
                             (e.forced_token < 0) && (e.forced_count == 0) &&
                             e.override_drafts.empty() && (e.sampling.target_filter.size == 0) &&
                             !e.sampling.replay_seed && (remaining >= 4);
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
    int32_t active_verified_drafts = 0;
    for (int32_t b = 0; b < B; ++b) active_verified_drafts += plans[static_cast<std::size_t>(b)].draft_count;

    const double secs = std::chrono::duration<double>(t_end - t0).count();
    for (auto& r : results) {
        r.seconds                = secs;
        r.verify_ms              = verify_ms;
        r.draft_ms               = draft_ms;
        r.verified_drafts        = T_bucket - 1;
        r.active_verified_drafts = active_verified_drafts;
        r.drafted_depth          = batch_draft_depth;
        r.max_keys_bucket        = max_keys;
    }
    return results;
}

}  // namespace chonkengine::model
