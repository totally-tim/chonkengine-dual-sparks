// chonkengine::Engine — unified continuous-batching inference engine for Mistral 5 Nano
// (NemoChonk-Nano-95B-A7B-Preview) over ModelRuntime + BatchStepRunner + RadixTree + Scheduler +
// Tekken v15 Frontend + Pixtral VisionEncoder + built-in 3-token MTP + PromptLookup.

#include "chonkengine/engine.h"

#include "cache/gdn_pool_allocator.h"
#include "cache/kv_allocator.h"
#include "cache/radix_tree.h"
#include "cache/scheduler.h"
#include "comm/idle_heartbeat.h"
#include "comm/rdma_transport.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "engine/constrained_round.h"
#include "engine/pool_sizing.h"
#include "engine/spec_policy.h"
#include "engine/vision_sideband.h"
#include "model/batch_step_runner.h"
#include "model/runtime.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/prompt_lookup.h"
#include "text/structured_output.h"
#include "text/tokenizer.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace chonkengine {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

std::uint64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

struct Event {
    enum class Kind : std::uint8_t { Start, Progress, Timing, Delta } kind = Kind::Delta;
    GenerationStart start;
    PromptProgress progress;
    GenerationTimingObservation timing;
    OutputDelta delta;
};

// Switches for comparing one feature at a time. Rank 0 alone reads them: their effect reaches
// rank 1 inside the sampling config and draft counts of each command.
bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || *v == '\0' || *v == '1';
}

bool env_opt_in(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && *v == '1';
}

kernels::SamplingConfig to_sampling_config(const ResolvedSamplingParameters& s,
                                           const TokenFilter& filter = {}) {
    kernels::SamplingConfig cfg{};
    cfg.temperature        = s.temperature;
    cfg.top_k              = s.top_k;
    cfg.top_p              = s.top_p;
    cfg.min_p              = s.min_p;
    cfg.presence_penalty   = s.presence_penalty;
    cfg.frequency_penalty  = s.frequency_penalty;
    cfg.repetition_penalty = s.repetition_penalty;
    cfg.seed               = s.seed;
    cfg.replay_seed        = s.replay_seed;
    static const bool block_verify = env_on("CHONKENGINE_BLOCK_VERIFY");
    cfg.block_verify               = block_verify;
    // Sharpen the MTP proposal. The draft sampler stores the sharpened distribution as q.
    static const float draft_temp_scale = [] {
        const char* v     = std::getenv("CHONKENGINE_MTP_DRAFT_TEMP_SCALE");
        const float sharp = (v && *v) ? std::strtof(v, nullptr) : 1.5f;
        return sharp > 0.0f ? 1.0f / sharp : 1.0f;
    }();
    std::fill(std::begin(cfg.draft_temp_scale), std::end(cfg.draft_temp_scale), draft_temp_scale);
    if (!filter.ids.empty()) {
        cfg.target_filter.size    = static_cast<int>(filter.ids.size());
        cfg.target_filter.exclude = filter.exclude;
        for (std::size_t i = 0; i < filter.ids.size(); ++i) {
            cfg.target_filter.ids_inline[i] = filter.ids[i];
        }
    }
    return cfg;
}

// -----------------------------------------------------------------------------
// Compact binary control channel framing for TP=2 Rank 0 -> Rank 1 lockstep!
// -----------------------------------------------------------------------------
enum class TpCmd : std::uint32_t {
    Ping = 0,  // the all-zero frame IdleHeartbeat::tick sends
    CheckpointSave = 1,
    CheckpointRestore = 2,
    ClearSlot = 3,
    ResetSlot = 4,
    UploadBlockTable = 5,
    EncodeVision = 6,
    PrefillChunk = 7,
    PrefillPacked = 8,
    DraftAfterPrefill = 9,
    DecodeStep = 10,
    DraftAfterPrefillBatch = 11,
    Shutdown = 12,
};

struct BinWriter {
    std::vector<std::uint8_t> buf;
    template <class T>
    void put(const T& v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }
    void put_bytes(const void* data, std::size_t n) {
        if (n == 0) return;
        const auto* p = static_cast<const std::uint8_t*>(data);
        buf.insert(buf.end(), p, p + n);
    }
    void put_masks(const std::vector<text::CompactBitmask>& masks) {
        put(static_cast<std::uint32_t>(masks.size()));
        for (const auto& cm : masks) put_mask(cm);
    }
    void put_mask(const text::CompactBitmask& cm) {
        const std::uint8_t m = static_cast<std::uint8_t>(cm.mode);
        const std::uint32_t n = static_cast<std::uint32_t>(cm.data.size());
        put(m);
        put(n);
        put_bytes(cm.data.data(), cm.data.size() * sizeof(std::uint32_t));
    }
};

struct BinReader {
    const std::uint8_t* p = nullptr;
    std::size_t rem       = 0;
    template <class T>
    T get() {
        if (rem < sizeof(T)) throw std::runtime_error("TP=2 control frame truncated");
        T v{};
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        rem -= sizeof(T);
        return v;
    }
    void get_bytes(void* dst, std::size_t n) {
        if (rem < n) throw std::runtime_error("TP=2 control frame truncated");
        if (n > 0) std::memcpy(dst, p, n);
        p += n;
        rem -= n;
    }
    text::CompactBitmask get_mask() {
        text::CompactBitmask cm;
        cm.mode = static_cast<text::CompactBitmask::Mode>(get<std::uint8_t>());
        const auto n = get<std::uint32_t>();
        cm.data.resize(n);
        get_bytes(cm.data.data(), static_cast<std::size_t>(n) * sizeof(std::uint32_t));
        return cm;
    }
};

void send_frame(comm::RdmaTransport* comm, TpCmd cmd, const BinWriter& w) {
    if (!comm) return;
    comm->send_control_frame(static_cast<std::uint32_t>(cmd), w.buf.data(), w.buf.size());
}

TpCmd recv_frame(comm::RdmaTransport* comm, std::vector<std::uint8_t>& out) {
    return static_cast<TpCmd>(comm->recv_control_frame(out));
}

// Pin Engine::worker_ to a Grace Cortex-X925 big core (avoiding the highest X925 core reserved
// for RdmaTransport's proxy thread). Prevents ~2x CPU regressions when Linux schedules worker_
// onto Cortex-A725 cores on DGX Spark GB10. Set CHONKENGINE_PIN_WORKER=0 to disable, or
// CHONKENGINE_WORKER_CPU=<id> to pin explicitly.
void pin_engine_worker_to_x925(int tp_rank) noexcept {
#if defined(__linux__)
    if (!env_on("CHONKENGINE_PIN_WORKER")) return;

    int target_cpu = -1;
    if (const char* env_cpu = std::getenv("CHONKENGINE_WORKER_CPU");
        env_cpu != nullptr && *env_cpu != '\0') {
        char* endp     = nullptr;
        const long val = std::strtol(env_cpu, &endp, 10);
        if (endp != env_cpu && *endp == '\0' && val >= 0 && val < CPU_SETSIZE) {
            target_cpu = static_cast<int>(val);
        }
    }

    if (target_cpu < 0) {
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        const bool have_affinity = (sched_getaffinity(0, sizeof(cpu_set_t), &allowed) == 0);
        long nprocs              = ::sysconf(_SC_NPROCESSORS_CONF);
        if (nprocs <= 0) nprocs  = 256;
        const int max_cpus       = static_cast<int>(std::min<long>(nprocs, CPU_SETSIZE));

        constexpr std::uint64_t kArmImpl       = 0x41ull;
        constexpr std::uint64_t kCortexX925    = 0xD85ull;
        std::vector<int> x925_cpus;
        for (int cpu = 0; cpu < max_cpus; ++cpu) {
            if (have_affinity && !CPU_ISSET(cpu, &allowed)) continue;
            char path[128];
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", cpu);
            std::ifstream f(path);
            std::uint64_t midr = 0;
            if (f >> std::hex >> midr) {
                const std::uint64_t impl = (midr >> 24) & 0xFFull;
                const std::uint64_t part = (midr >> 4) & 0xFFFull;
                if (impl == kArmImpl && part == kCortexX925) {
                    x925_cpus.push_back(cpu);
                }
            }
        }
        if (x925_cpus.empty()) return;
        // RdmaTransport's resolve_proxy_cpu() picks the highest X925 core (cpu19 on GB10).
        // Pick cpu6 (index 1) on rank 0 / cpu7 (index 2) on rank 1 so worker_ never contends with proxy.
        const std::size_t usable = x925_cpus.size() > 1 ? (x925_cpus.size() - 1) : 1;
        const std::size_t idx    = static_cast<std::size_t>(1 + (tp_rank > 0 ? tp_rank : 0)) % usable;
        target_cpu               = x925_cpus[idx];
    }

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(target_cpu, &cpuset);
    const int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    if (rc == 0) {
        spdlog::info("Engine worker pinned to Cortex-X925 cpu {} (tp_rank={})", target_cpu, tp_rank);
    } else {
        spdlog::warn("Failed to pin Engine worker to cpu {}: {}", target_cpu, std::strerror(rc));
    }
#else
    (void)tp_rank;
#endif
}

// On unified-memory Linux GPUs (e.g. DGX Spark GB10), cudaMemGetInfo reports MemFree without
// reclaimable Linux page cache, so reading 59 GB of safetensors transiently collapses cuda_free
// even while MemAvailable still has 90+ GiB. Use max(cuda_free, MemAvailable) on integrated GPUs.
void query_free_device_bytes(std::size_t& free_out, std::size_t& total_out) {
    CUDA_CHECK(cudaMemGetInfo(&free_out, &total_out));
    int dev        = 0;
    int integrated = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess &&
        integrated != 0) {
        std::ifstream f("/proc/meminfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("MemAvailable:", 0) == 0) {
                std::istringstream iss(line.substr(13));
                std::uint64_t kib = 0;
                if (iss >> kib) {
                    const std::size_t avail = static_cast<std::size_t>(kib) * 1024u;
                    free_out = std::min(total_out, std::max(free_out, avail));
                }
                break;
            }
        }
    }
}

void autosize_pools(model::StateOptions& state, comm::RdmaTransport* tp) {
    // Derive marginal costs from the actual aligned state layout, including
    // the MTP cache only when it was loaded. Zero pages means a full context.
    auto unit = state;
    unit.kv_pages = 1;
    unit.gdp_ckpt_slots = 0;
    const auto one = model::ModelState::device_bytes(unit);
    unit.kv_pages = 2;
    const auto page_bytes = model::ModelState::device_bytes(unit) - one;
    unit.kv_pages = 1;
    unit.gdp_ckpt_slots = 1;
    const auto slot_bytes = model::ModelState::device_bytes(unit) - one;
    const auto ctx_pages = (static_cast<std::size_t>(state.max_context) + kernels::kDsaPageTokens - 1) /
                           kernels::kDsaPageTokens;
    std::size_t free = 0, total = 0;
    query_free_device_bytes(free, total);
    const engine::PoolOffer local{
        {ctx_pages, one - page_bytes, page_bytes, slot_bytes,
         static_cast<std::uint64_t>(state.kv_pages), static_cast<std::uint64_t>(state.gdp_ckpt_slots)},
        free, total};
    auto peer = local;
    if (tp) {
        // Both ranks must use the same physical page and checkpoint ranges.
        // Complete the exchange before validating, so either side can fail cleanly.
        if (tp->rank() == 0) tp->send_control(&local, sizeof(local));
        tp->recv_control(&peer, sizeof(peer));
        if (tp->rank() != 0) tp->send_control(&local, sizeof(local));
    }
    const auto plan = engine::plan_pools(local, peer);
    state.kv_pages = plan.pages;
    state.gdp_ckpt_slots = plan.checkpoints;
    const auto state_bytes = model::ModelState::device_bytes(state);
    if (state_bytes != local.layout.fixed_bytes + page_bytes * plan.pages + slot_bytes * plan.checkpoints) {
        throw std::logic_error("Cache layout differs from the computed pool plan");
    }
    constexpr double gib = engine::kGiB;
    spdlog::info("Rank {} pools: free {:.2f}/{:.2f} GiB after weights and workspace, "
                 "headroom {:.0f} GiB, shared budget {:.2f} GiB, {} KV pages, {} GDP slots, "
                 "state {:.2f} GiB", tp ? tp->rank() : 0, free / gib, total / gib,
                 engine::pool_headroom(total) / gib, std::min(local.budget(), peer.budget()) / gib,
                 plan.pages, plan.checkpoints, state_bytes / gib);
}

}  // namespace

// -----------------------------------------------------------------------------
// PreparedPrompt
// -----------------------------------------------------------------------------
class PreparedPrompt::Impl {
public:
    text::PreparedText text;
    PromptSummary summary;
};

PreparedPrompt::PreparedPrompt() noexcept = default;
PreparedPrompt::~PreparedPrompt()         = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary kEmpty{};
    return impl_ ? impl_->summary : kEmpty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats kEmpty{};
    return impl_ ? impl_->text.stats : kEmpty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

// -----------------------------------------------------------------------------
// GenerationHandle + shared RequestState
// -----------------------------------------------------------------------------
struct RequestState {
    std::uint64_t request_id = 0;
    text::PreparedText prompt;
    PromptSummary prompt_summary;
    RequestOptions options;
    ResolvedSamplingParameters sampling;
    OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point submit_time;
    Clock::time_point pending_deadline;

    // Output & constraint state (owned by worker thread during execution).
    std::unique_ptr<text::OutputSession> output_session;
    text::StructuredOutputMatcher structured;
    std::unique_ptr<text::PromptLookup> lookup;
    std::shared_ptr<std::atomic<bool>> lookup_cancel;
    std::future<std::unique_ptr<text::PromptLookup>> lookup_future;

    ~RequestState() {
        if (lookup_cancel) lookup_cancel->store(true, std::memory_order_release);
        if (lookup_future.valid()) lookup_future.wait();
    }
    engine::DraftDepthPolicy draft_depth;
    int32_t ready_drafts = 0;  // MTP drafts requested for the next verify round
    std::vector<TokenId> generated_tokens;
    std::uint32_t output_limit = 0;  // Generation capacity validated at admission.
    TokenId stop_eos = -1;  // Only a terminal EOS may suppress an MTP refresh.
    [[nodiscard]] int32_t remaining_output_tokens() const noexcept {
        return generated_tokens.size() < output_limit
                   ? static_cast<int32_t>(output_limit - generated_tokens.size())
                   : 0;
    }
    [[nodiscard]] int32_t remaining_model_tokens() const noexcept {
        return static_cast<int32_t>(output_session->model_token_budget_remaining(
            static_cast<std::uint32_t>(remaining_output_tokens())));
    }
    std::size_t control_cursor = 0;
    [[nodiscard]] engine::ConstraintState constraints() const {
        return {*output_session, structured, control_cursor};
    }
    [[nodiscard]] TokenId next_forced_token() const {
        const auto run = engine::forced_run(constraints(), 1);
        return run.empty() ? -1 : run.front();
    }
    std::string content_accum;
    std::string reasoning_accum;

    model::EncodedVisionBatch encoded_vision;
    bool vision_encoded      = false;
    int32_t last_active_slot = -1;

    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t processed_prompt_tokens = 0;
    bool start_emitted                    = false;
    Clock::time_point prefill_start;
    Clock::time_point first_token_time;
    double prefill_seconds = 0.0;
    double decode_seconds  = 0.0;
    SpeculativeStats spec_stats;

    std::atomic<bool> cancelled{false};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Event> events;
    bool done = false;
    GenerationResult result;
    std::exception_ptr error;

    static constexpr std::size_t kMaxQueuedEvents = 8192u;

    void push_event(Event ev) {
        std::lock_guard<std::mutex> lk(mu);
        if (events.size() >= kMaxQueuedEvents) {
            cancelled.store(true, std::memory_order_release);
            cv.notify_one();
            return;
        }
        events.push_back(std::move(ev));
        cv.notify_one();
    }

    void push_events(std::vector<Event>& batch) {
        if (batch.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        if (events.size() + batch.size() > kMaxQueuedEvents) {
            cancelled.store(true, std::memory_order_release);
            cv.notify_one();
            return;
        }
        for (auto& ev : batch) events.push_back(std::move(ev));
        cv.notify_one();
    }

    void finish_ok(GenerationResult r) {
        std::lock_guard<std::mutex> lk(mu);
        result = std::move(r);
        done   = true;
        cv.notify_one();
    }

    void finish_err(std::exception_ptr ep) {
        std::lock_guard<std::mutex> lk(mu);
        error = std::move(ep);
        done  = true;
        cv.notify_one();
    }
};

class GenerationHandle::Impl {
public:
    std::shared_ptr<RequestState> state;
    bool consumed = false;
    ~Impl() {
        if (state && !consumed) state->cancelled.store(true, std::memory_order_release);
    }
};

GenerationHandle::GenerationHandle() noexcept = default;
GenerationHandle::~GenerationHandle()         = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;
GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ && impl_->state; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters kEmpty{};
    return (impl_ && impl_->state) ? impl_->state->sampling : kEmpty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (!impl_ || !impl_->state) {
        throw std::logic_error("GenerationHandle::wait on empty handle");
    }
    impl_->consumed = true;
    auto st         = impl_->state;

    if (st->consumer_mode == OutputConsumerMode::Streaming && sink == nullptr) {
        throw std::invalid_argument("GenerationHandle::wait: Streaming mode requires non-null sink");
    }
    if (st->consumer_mode == OutputConsumerMode::Aggregate && sink != nullptr) {
        throw std::invalid_argument("GenerationHandle::wait: Aggregate mode requires null sink");
    }

    while (true) {
        if (cancellation.requested()) {
            st->cancelled.store(true, std::memory_order_release);
        }
        std::deque<Event> batch;
        bool finished = false;
        {
            std::unique_lock<std::mutex> lk(st->mu);
            st->cv.wait_for(lk, std::chrono::milliseconds(10),
                            [&] { return !st->events.empty() || st->done; });
            batch.swap(st->events);
            finished = st->done;
        }
        if (sink != nullptr) {
            try {
                for (auto& ev : batch) {
                    switch (ev.kind) {
                    case Event::Kind::Start:
                        sink->start(std::move(ev.start));
                        break;
                    case Event::Kind::Progress:
                        sink->progress(ev.progress);
                        break;
                    case Event::Kind::Timing:
                        sink->timing(ev.timing);
                        break;
                    case Event::Kind::Delta:
                        sink->publish(std::move(ev.delta));
                        break;
                    }
                }
            } catch (...) {
                st->cancelled.store(true, std::memory_order_release);
                throw;
            }
        }
        if (finished) {
            std::lock_guard<std::mutex> lk(st->mu);
            if (st->error) std::rethrow_exception(st->error);
            return std::move(st->result);
        }
    }
}

// -----------------------------------------------------------------------------
// Engine::Impl
// -----------------------------------------------------------------------------
class Engine::Impl {
public:
    explicit Impl(EngineOptions opts) : options_(std::move(opts)) {
        CUDA_CHECK(cudaSetDevice(options_.device));
        // Eliminate GB10 SoC blocking-sync wake spikes (~66 us SPIN vs ~137 us AUTO mean / 1.26 ms BLOCK p95).
        if (env_on("CHONKENGINE_CUDA_SPIN")) {
            const cudaError_t spin_err = cudaSetDeviceFlags(cudaDeviceScheduleSpin);
            if (spin_err == cudaErrorSetOnActiveProcess) {
                (void)cudaGetLastError();
            } else if (spin_err != cudaSuccess) {
                spdlog::warn("cudaSetDeviceFlags(cudaDeviceScheduleSpin) failed: {}",
                             cudaGetErrorString(spin_err));
                (void)cudaGetLastError();
            }
        }
        CUDA_CHECK(cudaMemGetInfo(&device_free_at_start_, &device_total_bytes_));

        frontend_ = std::make_unique<text::Frontend>(
            text::Frontend::load(options_.model_dir, text::FrontendOptions{options_.max_context}));

        constexpr auto max_i32 = std::numeric_limits<std::int32_t>::max();
        if (options_.max_context > max_i32 - kernels::kDsaPageTokens + 1 ||
            options_.kv_cache_pages > max_i32 / kernels::kDsaPageTokens ||
            options_.gdp_checkpoint_slots > max_i32) {
            throw std::invalid_argument("Context or cache capacity exceeds the supported index range");
        }

        // Default to 4096-token cold prefill chunks whenever base prefill_chunk >= 2048 (+11%
        // 215K prefill throughput at ~0.3 GiB extra workspace); CHONKENGINE_COLD_PREFILL_CHUNK=0
        // disables widening, or an explicit positive multiple of 8 overrides it.
        int32_t cold_prefill_chunk = static_cast<int32_t>(options_.prefill_chunk);
        if (const char* cold_env = std::getenv("CHONKENGINE_COLD_PREFILL_CHUNK");
            cold_env != nullptr && *cold_env != '\0') {
            char* endp        = nullptr;
            const long cold_l = std::strtol(cold_env, &endp, 10);
            if (endp == cold_env || *endp != '\0' || cold_l < 0 || (cold_l > 0 && (cold_l % 8) != 0)) {
                throw std::invalid_argument(
                    "CHONKENGINE_COLD_PREFILL_CHUNK must be 0 or a positive multiple of 8");
            }
            const int32_t cold_val = static_cast<int32_t>(std::min<long>(cold_l, 4096));
            if (cold_val > cold_prefill_chunk) {
                cold_prefill_chunk = cold_val;
            }
        } else if (cold_prefill_chunk >= 2048 && cold_prefill_chunk < 4096) {
            cold_prefill_chunk = 4096;
        }

        model::RuntimeOptions ropt{};
        ropt.model_dir      = options_.model_dir;
        ropt.max_context    = static_cast<int32_t>(options_.max_context);
        ropt.prefill_chunk  = cold_prefill_chunk;
        ropt.kv             = (options_.kv_cache == KvCacheStorage::BF16)
                                  ? kernels::DsaKvFormat::BF16
                                  : kernels::DsaKvFormat::Fp8;
        ropt.fp8_gdp        = options_.fp8_gdp;
        ropt.fp8_lm_head    = options_.fp8_lm_head;
        ropt.dense_bf16     = options_.dense_bf16;
        ropt.mtp            = (options_.speculative.backend != SpeculativeBackend::None &&
                               options_.speculative.backend != SpeculativeBackend::Lookup);
        ropt.mtp_overlay    = options_.mtp_overlay;
        ropt.read_threads   = options_.read_threads;
        ropt.tp_size        = options_.tp_size;
        ropt.tp_rank        = options_.tp_rank;
        ropt.tp_master_addr = options_.tp_master_addr;
        ropt.tp_master_port = options_.tp_master_port;
        ropt.tp_rail_a      = options_.tp_rail_a;
        ropt.tp_rail_b      = options_.tp_rail_b;
        ropt.tp_gid_index   = options_.tp_gid_index;
        ropt.max_running    = std::clamp<int32_t>(static_cast<int32_t>(options_.max_running_requests),
                                                  1, model::kMaxBatchSeqs);
        ropt.kv_pages       = static_cast<int32_t>(options_.kv_cache_pages);
        ropt.gdp_ckpt_slots = static_cast<int32_t>(options_.gdp_checkpoint_slots);
        ropt.enable_vision  = options_.enable_vision;
        const bool layer_sliced_prefill = env_on("CHONKENGINE_LAYER_SLICED_PREFILL");
        ropt.layer_sliced_prefill       = layer_sliced_prefill;

        rt_     = std::make_unique<model::ModelRuntime>(ropt, autosize_pools);
        runner_ = std::make_unique<model::BatchStepRunner>(*rt_, options_.use_cuda_graph);
        runner_->warmup_graphs();
        // Rank 0 starts to time heartbeat replies as soon as its loop runs.
        if (rt_->comm() != nullptr) rt_->comm()->barrier();
        std::size_t free = 0, total = 0;
        query_free_device_bytes(free, total);
        const auto reserve = engine::pool_headroom(total);
        spdlog::log(free < reserve ? spdlog::level::warn : spdlog::level::info,
                    "Rank {} after graph warmup: {:.2f} GiB free (target >= {:.0f} GiB)",
                    ropt.tp_rank, double(free) / engine::kGiB, double(reserve) / engine::kGiB);

        {
            model::StateOptions unit{};
            unit.max_context    = rt_->state().capacity();
            unit.kv_format      = rt_->state().kv_format();
            unit.mtp_kv_format  = rt_->state().mtp_kv_format();
            unit.has_mtp        = rt_->has_mtp();
            unit.tp_size        = rt_->state().tp_size();
            unit.max_running    = rt_->state().max_running();
            unit.kv_pages       = 1;
            unit.gdp_ckpt_slots = 0;
            const std::size_t one = model::ModelState::device_bytes(unit);
            unit.kv_pages         = 2;
            const std::size_t page_bytes = model::ModelState::device_bytes(unit) - one;
            unit.kv_pages       = 1;
            unit.gdp_ckpt_slots = 1;
            const std::size_t slot_bytes = model::ModelState::device_bytes(unit) - one;
            kv_cache_bytes_  = page_bytes * static_cast<std::size_t>(rt_->state().kv_pages());
            gdp_cache_bytes_ = slot_bytes * static_cast<std::size_t>(rt_->state().gdp_ckpt_slots());
        }

        // Reserve per-slot private MTP boundary CoW pages identically on BOTH TP ranks.
        const int32_t usable_kv_pages = rt_->reserve_mtp_bridge_pages();

        // Cache + scheduler live on rank 0 (and standalone TP=1).
        if (options_.tp_rank == 0) {
            kv_alloc_   = std::make_unique<cache::KvBlockAllocator>(usable_kv_pages);
            gdp_pool_   = std::make_unique<cache::GdnCheckpointPool>(rt_->state().gdp_ckpt_slots());
            tip_cache_  = std::make_unique<cache::DFlashTipCache>(0);
            slot_pool_  = std::make_unique<cache::ActiveSlotPool>(rt_->state().max_running());
            radix_tree_ = std::make_unique<cache::RadixTree>(
                *kv_alloc_, *gdp_pool_, tip_cache_.get(),
                static_cast<std::uint32_t>(options_.checkpoint_interval));

            cache::SchedulerConfig scfg{};
            scfg.max_running                    = rt_->state().max_running();
            scfg.max_pending                    = static_cast<int>(options_.max_pending_requests);
            scfg.prefill_chunk_size             = static_cast<int>(options_.prefill_chunk);
            if (cold_prefill_chunk > scfg.prefill_chunk_size) {
                scfg.cold_prefill_chunk_size = cold_prefill_chunk;
            }
            scfg.mixed_prefill_chunk_size           = (scfg.prefill_chunk_size > 512) ? 512 : 0;
            scfg.high_load_mixed_prefill_chunk_size = (scfg.prefill_chunk_size > 256) ? 256 : 0;
            scfg.high_load_decode_threshold         = 4;
            if (layer_sliced_prefill) {
                int slice_blocks = 2;
                if (const char* sb = std::getenv("CHONKENGINE_PREFILL_SLICE_BLOCKS");
                    sb != nullptr && *sb != '\0') {
                    slice_blocks = std::clamp<int>(std::atoi(sb), 1, dims::kLayers);
                }
                float slice_budget_ms = 10.0f;
                if (const char* bm = std::getenv("CHONKENGINE_PREFILL_SLICE_BUDGET_MS");
                    bm != nullptr && *bm != '\0') {
                    const float v = std::strtof(bm, nullptr);
                    if (std::isfinite(v) && v >= 0.0f) {
                        slice_budget_ms = std::clamp(v, 0.0f, 100.0f);
                    }
                }
                int sliced_chunk = std::min<int>(scfg.prefill_chunk_size, 1024);
                if (const char* sc = std::getenv("CHONKENGINE_SLICED_PREFILL_CHUNK");
                    sc != nullptr && *sc != '\0') {
                    const int v = std::atoi(sc);
                    if (v >= static_cast<int>(cache::kPageSize) &&
                        (v % static_cast<int>(cache::kPageSize)) == 0) {
                        sliced_chunk = std::min<int>(v, scfg.prefill_chunk_size);
                    }
                }
                float target_p95_itl_ms = 17.0f;
                if (const char* ti = std::getenv("CHONKENGINE_TARGET_P95_ITL_MS");
                    ti != nullptr && *ti != '\0') {
                    const float v = std::strtof(ti, nullptr);
                    if (std::isfinite(v) && v >= 0.0f) {
                        target_p95_itl_ms = std::clamp(v, 0.0f, 100.0f);
                    }
                }
                float mixed_decode_share = 0.90f;
                if (const char* ds = std::getenv("CHONKENGINE_MIXED_DECODE_SHARE");
                    ds != nullptr && *ds != '\0') {
                    const float v = std::strtof(ds, nullptr);
                    if (std::isfinite(v) && v >= 0.0f) {
                        mixed_decode_share = std::clamp(v, 0.0f, 0.95f);
                    }
                }
                scfg.layer_sliced_prefill_blocks     = slice_blocks;
                scfg.layer_slice_budget_ms           = slice_budget_ms;
                scfg.target_p95_itl_ms               = target_p95_itl_ms;
                scfg.mixed_decode_share              = mixed_decode_share;
                scfg.sliced_mixed_prefill_chunk_size = sliced_chunk;
                spdlog::info(
                    "Layer-sliced prefill ON: chunk={} blocks_init={} budget={:.1f}ms "
                    "target_p95_itl={:.1f}ms decode_share={:.2f} (PrefillSliceBuffer={:.1f} MiB)",
                    sliced_chunk, slice_blocks, slice_budget_ms, target_p95_itl_ms,
                    mixed_decode_share,
                    static_cast<double>(rt_->prefill_slice_bytes()) / (1024.0 * 1024.0));
            }
            scfg.checkpoint_interval                = static_cast<int>(options_.checkpoint_interval);
            scfg.decode_priority_ratio              = 2;
            scfg.max_decode_priority_ratio          = 6;
            scfg.max_context                        = static_cast<std::uint32_t>(rt_->state().capacity());
            scfg.default_spec_width                 = model::kStepMaxTokens;
            scfg.high_batch_spec_width              = model::kMtpDrafts + 1;
            scheduler_ = std::make_unique<cache::Scheduler>(
                scfg, *kv_alloc_, *slot_pool_, *gdp_pool_, *tip_cache_, *radix_tree_);
            refresh_live_stats();
        }

        const auto& ws    = rt_->weights().stats();
        load_summary_.architecture        = "MistralLarge5ForConditionalGeneration";
        load_summary_.model_name          = options_.model_dir.filename().string();
        load_summary_.model_dir           = options_.model_dir;
        load_summary_.load_seconds        = ws.load_seconds;
        load_summary_.bytes_read          = ws.bytes_read;
        load_summary_.host_to_device_bytes = ws.h2d_bytes;

        v_local_    = dims::kVocab / options_.tp_size;
        mask_words_ = static_cast<std::size_t>((v_local_ + 31) / 32);

        start_corpus_worker();
        try {
            worker_ = std::thread([this] {
                pin_engine_worker_to_x925(options_.tp_rank);
                try {
                    if (options_.tp_size > 1 && options_.tp_rank > 0) {
                        run_tp_worker_loop();
                    } else {
                        run_scheduler_loop();
                    }
                } catch (const std::exception& e) {
                    spdlog::error("Engine worker fatal error: {}", e.what());
                    failed_.store(true, std::memory_order_release);
                    fail_all_requests(std::current_exception());
                }
                worker_done_.store(true, std::memory_order_release);
            });
        } catch (...) {
            stop_corpus_worker();
            throw;
        }
    }

    ~Impl() {
        request_stop();
    }

    void stop_corpus_worker() {
        {
            std::lock_guard<std::mutex> lk(corpus_mu_);
            corpus_stop_ = true;
            corpus_cv_.notify_all();
        }
        if (corpus_worker_.joinable()) corpus_worker_.join();
    }

    void request_stop() {
        if (!stopping_.exchange(true, std::memory_order_acq_rel)) {
            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                queue_cv_.notify_all();
            }
            if (options_.tp_size > 1 && options_.tp_rank > 0) {
                // The worker blocks in recv until rank 0 answers with Shutdown or closes the socket.
                // Cut the connection when rank 0 does neither.
                auto deadline = Clock::now() + comm::IdleHeartbeat::timeout;
                try {
                    rt_->comm()->request_peer_stop();
                } catch (const std::exception& e) {
                    spdlog::warn("Rank 0 did not take the stop request: {}", e.what());
                    deadline = Clock::now();
                }
                while (!worker_done_.load(std::memory_order_acquire) && Clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                if (!worker_done_.load(std::memory_order_acquire)) rt_->comm()->abort_control();
            }
        }
        std::lock_guard<std::mutex> slk(stop_mu_);
        if (worker_.joinable()) worker_.join();
        stop_corpus_worker();
    }

    void start_corpus_worker() {
        if (options_.tp_rank != 0) return;
        corpus_worker_ = std::thread([this]() {
            while (true) {
                std::vector<TokenId> batch;
                {
                    std::unique_lock<std::mutex> lk(corpus_mu_);
                    corpus_cv_.wait(lk, [this]() { return corpus_stop_ || !corpus_queue_.empty(); });
                    if (corpus_stop_ && corpus_queue_.empty()) return;
                    batch = std::move(corpus_queue_.front());
                    corpus_queue_.pop_front();
                }
                if (cross_request_corpus_) {
                    try {
                        cross_request_corpus_->ingest(batch);
                    } catch (const std::exception& e) {
                        spdlog::warn("Cross-request corpus ingest skipped: {}", e.what());
                    } catch (...) {
                    }
                }
            }
        });
    }

    void enqueue_corpus_ingest(std::span<const TokenId> prompt_toks,
                               std::span<const TokenId> gen_toks) noexcept {
        try {
            if (!cross_request_corpus_ || !corpus_worker_.joinable()) return;
            if (prompt_toks.size() + gen_toks.size() < 64) return;
            // Keep a bounded slice (<= 8K tokens) off the decode hot path.
            constexpr std::size_t kMaxSlice = 8192;
            std::vector<TokenId> sample;
            const std::size_t gen_take = std::min(gen_toks.size(), kMaxSlice);
            const std::size_t rem      = kMaxSlice - gen_take;
            const std::size_t p_take   = std::min(prompt_toks.size(), rem);
            sample.reserve(p_take + gen_take);
            if (p_take > 0) {
                const auto p_sub = prompt_toks.subspan(prompt_toks.size() - p_take, p_take);
                sample.insert(sample.end(), p_sub.begin(), p_sub.end());
            }
            if (gen_take > 0) {
                sample.insert(sample.end(), gen_toks.begin(), gen_toks.begin() + gen_take);
            }
            std::lock_guard<std::mutex> lk(corpus_mu_);
            if (corpus_stop_ || corpus_queue_.size() >= 4) return;
            corpus_queue_.push_back(std::move(sample));
            corpus_cv_.notify_one();
        } catch (const std::exception& e) {
            spdlog::warn("Cross-request corpus enqueue skipped: {}", e.what());
        } catch (...) {
        }
    }

    PreparedPrompt prepare(PromptInput input, const PreparationControl& control) const {
        auto impl          = std::make_unique<PreparedPrompt::Impl>();
        impl->text         = frontend_->prepare(std::move(input), control);
        impl->summary.prompt_tokens = static_cast<std::uint32_t>(impl->text.token_ids.size());
        impl->summary.image_tokens  = impl->text.image_tokens;
        impl->summary.starts_in_reasoning = impl->text.starts_in_reasoning;
        return PreparedPrompt(std::move(impl));
    }

    PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_reuse) const {
        auto impl          = std::make_unique<PreparedPrompt::Impl>();
        impl->text         = frontend_->prepare_tokens(std::move(token_ids), allow_prefix_reuse);
        impl->summary.prompt_tokens = static_cast<std::uint32_t>(impl->text.token_ids.size());
        return PreparedPrompt(std::move(impl));
    }

    std::vector<TokenId> tokenize_text(std::string_view text) const {
        return frontend_->tokenize_text(text);
    }

    std::uint32_t count_tokens(PromptInput input, const PreparationControl& control) const {
        return frontend_->count_tokens(std::move(input), control);
    }

    ModelSamplingDefaults sampling_defaults() const { return frontend_->sampling_defaults(); }

    GenerationHandle submit(PreparedPrompt prompt, RequestOptions opts,
                            OutputConsumerMode consumer_mode,
                            GenerationObservationOptions observation,
                            Clock::time_point pending_deadline) {
        if (!prompt || !prompt.impl_) {
            throw RequestError(RequestErrorKind::InvalidRequest, "empty PreparedPrompt");
        }
        if (stopping_.load(std::memory_order_acquire) || failed_.load(std::memory_order_acquire)) {
            throw RequestError(RequestErrorKind::Unavailable, "engine is stopping or unavailable");
        }
        text::validate_output_constraints(opts.output.require_tool_call,
                                          opts.execution.response_format);

        const std::uint32_t prompt_len = prompt.impl_->summary.prompt_tokens;
        const std::uint32_t cap        = static_cast<std::uint32_t>(rt_->state().capacity());
        if (prompt_len == 0 || prompt_len >= cap) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "prompt length " + std::to_string(prompt_len) +
                                   " exceeds engine context capacity " + std::to_string(cap));
        }

        auto st = std::make_shared<RequestState>();
        st->prompt         = std::move(prompt.impl_->text);
        st->prompt_summary = prompt.impl_->summary;
        st->options        = std::move(opts);
        st->consumer_mode  = consumer_mode;
        st->observation    = observation;
        st->submit_time    = Clock::now();
        st->pending_deadline = pending_deadline;

        const std::uint64_t def_seed =
            options_.seed.has_value() ? *options_.seed : next_random_seed();
        st->sampling = frontend_->resolve_sampling(st->options.execution.sampling,
                                                   st->prompt_summary.starts_in_reasoning, def_seed);

        // Build OutputSession & validate thinking budget capacity up front.
        st->output_session = std::make_unique<text::OutputSession>(frontend_->make_output_session(
            st->prompt, st->options.stop, st->options.output, st->options.execution.thinking));
        const auto eos = frontend_->default_stop_policy().token_ids.front();
        const auto& stop = st->options.stop;
        if (stop.include_model_defaults ||
            std::find(stop.token_ids.begin(), stop.token_ids.end(), eos) != stop.token_ids.end()) {
            st->stop_eos = eos;
        }
        const auto requested = st->options.execution.requested_output_tokens;
        st->output_limit = requested > 0 ? std::min(requested, cap - prompt_len) : cap - prompt_len;
        st->output_session->validate_generation_capacity(st->output_limit);

        if (st->options.execution.response_format.is_constrained()) {
            st->structured = frontend_->make_structured_matcher(
                st->options.execution.response_format, st->prompt_summary.starts_in_reasoning,
                st->options.output);
        }

        if (options_.speculative.backend == SpeculativeBackend::Auto ||
            options_.speculative.backend == SpeculativeBackend::Lookup) {
            const bool allow_reuse =
                st->options.execution.allow_prefix_reuse && st->prompt.allow_prefix_reuse;
            const std::size_t n_toks = st->prompt.token_ids.size();
            try {
                if (n_toks <= 8192u) {
                    st->lookup = std::make_unique<text::PromptLookup>();
                    st->lookup->index_prompt(st->prompt.token_ids);
                } else {
                    // Warm path: O(1) zero-copy attachment if a cached SAM snapshot already covers
                    // almost the entire prompt (delta <= 4096 tokens -> < 0.3 ms!).
                    // Respect allow_prefix_reuse: skip shared cache when cross-request reuse is off.
                    bool attached_warm = false;
                    if (allow_reuse && sam_snapshot_cache_) {
                        if (auto hit = sam_snapshot_cache_->find_best_prefix(st->prompt.token_ids)) {
                            if (n_toks - hit->covered_tokens <= 4096u) {
                                st->lookup = std::make_unique<text::PromptLookup>();
                                st->lookup->index_prompt(st->prompt.token_ids,
                                                         sam_snapshot_cache_.get());
                                attached_warm = true;
                            }
                        }
                    }
                    if (!attached_warm) {
                        // Cold long prompt (32K..1M): build 4x256K sharded SAM asynchronously in the
                        // background overlapped with GPU prefill -> 0.00 ms cold TTFT stall!
                        // `RequestState::~RequestState()` cancels & waits on `lookup_future` before
                        // `st->prompt` is destroyed, guaranteeing lifetime safety with zero token copy.
                        st->lookup_cancel = std::make_shared<std::atomic<bool>>(false);
                        const std::vector<TokenId>* toks_ptr = &st->prompt.token_ids;
                        auto cache = allow_reuse ? sam_snapshot_cache_ : nullptr;
                        auto cancel = st->lookup_cancel;
                        st->lookup_future = std::async(
                            std::launch::async, [toks_ptr, cache, cancel]() {
                                auto pl = std::make_unique<text::PromptLookup>();
                                pl->index_prompt(*toks_ptr, cache.get(), cancel.get());
                                return pl;
                            });
                    }
                }
            } catch (const std::exception& e) {
                spdlog::warn("Optional prompt lookup init skipped: {}", e.what());
                st->lookup.reset();
            }
        }
        st->draft_depth = engine::DraftDepthPolicy(st->sampling.temperature > 0.0f ? 2 : 3);

        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            // Checked again under the lock: fail_all_requests drains the queue once, on the way out.
            if (!is_available()) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "engine is stopping or unavailable");
            }
            const std::size_t queued =
                pending_.size() + scheduler_waiting_.load(std::memory_order_acquire);
            if (queued >= options_.max_pending_requests) {
                throw RequestError(RequestErrorKind::Overloaded,
                                   "engine pending queue is full");
            }
            st->request_id = next_req_id_++;
            pending_.push_back(st);
            queue_cv_.notify_one();
        }

        auto himpl   = std::make_unique<GenerationHandle::Impl>();
        himpl->state = std::move(st);
        return GenerationHandle(std::move(himpl));
    }

    const EngineOptions& options() const { return options_; }
    LoadSummary load_summary() const { return load_summary_; }

    MemorySummary memory_summary() const {
        MemorySummary m{};
        m.device               = options_.device;
        m.max_context          = static_cast<std::uint32_t>(rt_->state().capacity());
        m.kv_cache             = options_.kv_cache;
        m.device_total_bytes   = device_total_bytes_;
        m.device_free_at_start = device_free_at_start_;
        m.dense_weight_bytes   = rt_->weights().dense_vram_bytes();
        m.expert_weight_bytes  = rt_->weights().experts_vram_bytes();
        m.vision_weight_bytes  = rt_->vision_vram_bytes();
        m.state_bytes          = rt_->state().bytes();
        m.workspace_bytes      = rt_->workspace_buffer().bytes() + rt_->prefill_slice_bytes();
        m.host_embed_bytes     = rt_->weights().host_bytes();
        m.host_pinned_bytes    = rt_->host_pinned_bytes();
        m.snapshot_slots       = static_cast<std::uint32_t>(rt_->state().gdp_ckpt_slots());
        return m;
    }

    RuntimeStats runtime_stats() const {
        std::lock_guard<std::mutex> lk(stats_mu_);
        RuntimeStats s = stats_;
        if (s.mtp_rounds > 0) {
            s.accepted_tokens_per_round_mtp =
                static_cast<double>(s.mtp_accepted_tokens + s.mtp_rounds) /
                static_cast<double>(s.mtp_rounds);
        }
        if (s.lookup_rounds > 0) {
            s.accepted_tokens_per_round_lookup =
                static_cast<double>(s.lookup_accepted_tokens + s.lookup_rounds) /
                static_cast<double>(s.lookup_rounds);
        }
        if (s.total_prompt_tokens > 0) {
            s.cache_hit_rate = static_cast<double>(s.reused_prompt_tokens) /
                               static_cast<double>(s.total_prompt_tokens);
        }
        return s;
    }

    bool is_available() const {
        return !stopping_.load(std::memory_order_acquire) &&
               !failed_.load(std::memory_order_acquire);
    }
    bool has_failed() const { return failed_.load(std::memory_order_acquire); }

    void note_prepare_begin() const noexcept {
        in_flight_prep_.fetch_add(1u, std::memory_order_acq_rel);
    }

    void note_prepare_end() const noexcept {
        if (in_flight_prep_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            std::lock_guard<std::mutex> lk(queue_mu_);
            queue_cv_.notify_one();
        }
    }

private:
    std::uint64_t next_random_seed() {
        std::lock_guard<std::mutex> lk(rng_mu_);
        return rng_();
    }

    void fail_all_requests(std::exception_ptr ep) {
        std::lock_guard<std::mutex> lk(queue_mu_);
        while (!pending_.empty()) {
            pending_.front()->finish_err(ep);
            pending_.pop_front();
        }
        for (auto& [id, req] : active_) {
            req->finish_err(ep);
        }
        active_.clear();
    }

    // Public option zero selects the default. Inside the runner a resolved
    // depth of zero always requests a cache-only append.
    int32_t mtp_depth(std::size_t batch, const RequestState& req, int32_t ctx_len = 0,
                      bool allow_probe = false) const {
        const auto& spec = options_.speculative;
        int32_t depth = model::kMtpDrafts;
        if (spec.max_mtp_drafts > 0) {
            depth = static_cast<int32_t>(std::min<std::uint32_t>(spec.max_mtp_drafts, depth));
        }
        if (batch > 0) {
            const int32_t token_budget_depth =
                std::max<int32_t>(0, model::kMaxBatchTokens / static_cast<int32_t>(batch) - 1);
            depth = std::min(depth, token_budget_depth);
            if (scheduler_ != nullptr) {
                const std::uint32_t eff_ctx =
                    ctx_len > 0 ? static_cast<std::uint32_t>(ctx_len)
                                : static_cast<std::uint32_t>(req.prompt.token_ids.size() +
                                                             req.generated_tokens.size());
                const int32_t sched_max_drafts = std::max<int32_t>(
                    0, scheduler_->batch_spec_width_for(static_cast<int>(batch), eff_ctx) - 1);
                depth = std::min(depth, sched_max_drafts);
            }
        }
        if (spec.backend == SpeculativeBackend::Auto) {
            static const bool dynamic = env_on("CHONKENGINE_AUTO_DYNAMIC_MTP");
            const int32_t ctx = ctx_len > 0
                                    ? ctx_len
                                    : static_cast<int32_t>(req.prompt.token_ids.size() +
                                                           req.generated_tokens.size());
            const int b_int     = static_cast<int>(std::max<std::size_t>(1, batch));
            const bool allow_z     = (b_int >= 2);
            const bool use_dynamic = dynamic && !req.sampling.replay_seed;
            int32_t chosen =
                use_dynamic ? spec_policy_.choose_depth(b_int, ctx, req.draft_depth, depth, allow_z)
                            : std::min<int32_t>(depth, req.sampling.temperature > 0.0f ? 2 : 3);
            if (use_dynamic && allow_probe && depth > 0) {
                chosen = spec_policy_.maybe_probe_depth(b_int, ctx, chosen, depth, allow_z);
            }
            depth = std::min(depth, chosen);
        }
        return depth;
    }

    model::BatchStepRunner::PrefillDraftItem prefill_draft(
        RequestState& req, int32_t slot, TokenId first, int32_t end_len,
        const kernels::SamplingConfig& sampling, std::size_t batch, bool finished) const {
        const bool cache = rt_->has_mtp() && !finished && req.remaining_output_tokens() > 0;
        const int32_t room = req.remaining_model_tokens();
        const std::size_t raw_eff_batch =
            scheduler_ != nullptr
                ? std::max<std::size_t>(batch, scheduler_->running_count() +
                                                   scheduler_->waiting_count())
                : batch;
        const std::size_t eff_batch =
            std::min<std::size_t>(raw_eff_batch, static_cast<std::size_t>(rt_->state().max_running()));
        int32_t depth =
            cache && room > 1 ? std::min(mtp_depth(eff_batch, req, end_len), room - 1) : 0;
        if (depth > 0) {
            const auto constr = req.constraints();
            if (!engine::allow_round_speculation(constrained_spec(), req.sampling, constr)) {
                depth = 0;
            } else if (constr.active()) {
                // The next round takes a longer forced run instead of these drafts.
                const auto run = engine::forced_run(constr, static_cast<std::size_t>(depth));
                if (run.size() == static_cast<std::size_t>(depth)) {
                    depth = 0;
                }
            }
        }
        req.ready_drafts = depth;
        return {slot, first, end_len, sampling, req.sampling.seed, cache, depth};
    }

    static bool constrained_spec() {
        static const bool on = env_on("CHONKENGINE_CONSTRAINED_SPEC");
        return on;
    }

    // Mask for one prefill sample, or null. Rank 0 reads the first mask_words_ words of the
    // full-vocabulary mask; rank 1 gets its half in compact form.
    const std::uint32_t* build_constraint_mask(const RequestState& req,
                                               std::vector<std::uint32_t>& full_mask,
                                               text::CompactBitmask& rank1_mask) const {
        auto round = engine::constrain_round(req.constraints(), {}, 0, req.sampling, false);
        if (round.masks.empty()) return nullptr;
        full_mask = std::move(round.masks.front());
        if (options_.tp_size == 2) rank1_mask = rank1_shard(full_mask);
        return full_mask.data();
    }

    text::CompactBitmask rank1_shard(const std::vector<std::uint32_t>& full_mask) const {
        if (full_mask.empty()) return {};
        return text::CompactBitmask::encode_shard(full_mask.data(), v_local_, v_local_);
    }

    void execute_checkpoint_ops(const std::vector<cache::StepPlan::CheckpointOp>& ops,
                                bool sync = false) {
        std::uint64_t restores = 0;
        for (const auto& op : ops) {
            if (op.type == cache::StepPlan::CheckpointOp::Save) {
                if (options_.tp_size == 2) {
                    BinWriter w;
                    w.put(op.active_slot);
                    w.put(op.ckpt_slot);
                    send_frame(rt_->comm(), TpCmd::CheckpointSave, w);
                }
                rt_->save_checkpoint(op.active_slot, op.ckpt_slot);
            } else if (op.type == cache::StepPlan::CheckpointOp::Restore) {
                if (options_.tp_size == 2) {
                    BinWriter w;
                    w.put(op.ckpt_slot);
                    w.put(op.active_slot);
                    send_frame(rt_->comm(), TpCmd::CheckpointRestore, w);
                }
                rt_->restore_checkpoint(op.ckpt_slot, op.active_slot);
                ++restores;
            }
        }
        // Checkpoint D2D copies execute on rt_->stream(), so CUDA stream ordering guarantees
        // completion before any subsequent step mutates active_slot without a host sync stall.
        if (sync && !ops.empty()) CUDA_CHECK(cudaStreamSynchronize(rt_->stream()));
        if (restores > 0) {
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.snapshot_restores += restores;
        }
    }

    void broadcast_upload_block_table(int32_t slot, std::span<const int32_t> pages,
                                      int32_t start_page) {
        if (pages.empty()) return;
        if (options_.tp_size == 2) {
            BinWriter w;
            w.put(slot);
            w.put(start_page);
            const std::uint32_t n = static_cast<std::uint32_t>(pages.size());
            w.put(n);
            w.put_bytes(pages.data(), pages.size() * sizeof(int32_t));
            send_frame(rt_->comm(), TpCmd::UploadBlockTable, w);
        }
        rt_->upload_block_table(slot, pages, start_page);
    }

    void broadcast_reset_slot(int32_t slot, std::span<const int32_t> prompt, bool clear_state,
                              std::span<const int32_t> generated = {}, bool uses_penalties = true) {
        if (options_.tp_size == 2) {
            BinWriter w;
            w.put(slot);
            w.put(static_cast<std::uint8_t>(clear_state ? 1 : 0));
            w.put(static_cast<std::uint8_t>(uses_penalties ? 1 : 0));
            const std::uint32_t n = static_cast<std::uint32_t>(prompt.size());
            w.put(n);
            w.put_bytes(prompt.data(), prompt.size() * sizeof(int32_t));
            const std::uint32_t ng = static_cast<std::uint32_t>(generated.size());
            w.put(ng);
            if (ng > 0) w.put_bytes(generated.data(), generated.size() * sizeof(int32_t));
            send_frame(rt_->comm(), TpCmd::ResetSlot, w);
        }
        if (clear_state) rt_->clear_active_slot(slot);
        runner_->reset_slot(slot, prompt, generated, uses_penalties);
    }

    void reset_slot_for_request(int32_t active_slot, const RequestState& req, bool clear_state) {
        // Skip uploading the full prompt (e.g. ~860 KiB at 215K ctx) over TCP to Rank 1 and
        // scanning token counts on both ranks when sampling penalties are disabled.
        const bool need_counts = to_sampling_config(req.sampling).uses_token_counts();
        const bool need_prompt = req.sampling.repetition_penalty != 1.0F;
        broadcast_reset_slot(
            active_slot,
            need_prompt ? std::span<const int32_t>(req.prompt.token_ids)
                        : std::span<const int32_t>{},
            clear_state,
            need_counts ? std::span<const int32_t>(req.generated_tokens)
                        : std::span<const int32_t>{},
            need_counts);
    }

    text::OutputDecision handle_emitted_tokens(RequestState& req, std::span<const TokenId> new_toks) {
        const auto remaining = static_cast<std::uint32_t>(req.remaining_output_tokens());
        const auto capacity = static_cast<std::uint32_t>(rt_->state().capacity());
        const auto limit = req.prompt_summary.prompt_tokens + req.output_limit >= capacity
                               ? FinishReason::ContextCapacity
                               : FinishReason::OutputLimit;
        const bool in_control = !req.output_session->pending_control_tokens().empty();
        text::PublishedOutput published;
        // parallel_tool_calls=false enforcement lives directly in OutputSession::verify_filters
        // and preview_model, avoiding post-spec truncation and keeping rolling checkpoints valid.
        text::OutputDecision dec = engine::publish_round(*req.output_session, req.control_cursor,
                                                         new_toks, remaining, limit, published);

        const std::uint32_t kept = dec.accepted_tokens;

        for (std::uint32_t i = 0; i < kept; ++i) {
            const TokenId tok = new_toks[i];
            req.generated_tokens.push_back(tok);
            if (req.structured.valid()) req.structured.advance_token(tok);
        }
        if (req.lookup && kept > 0) req.lookup->observe(new_toks.first(kept));

        std::vector<Event> stream_events;
        if (req.consumer_mode == OutputConsumerMode::Streaming) {
            stream_events.reserve(published.size() + (req.observation.live_timings ? 1u : 0u));
            if (req.observation.live_timings && kept > 0) {
                Event tev{};
                tev.kind                         = Event::Kind::Timing;
                tev.timing.generated_tokens      = static_cast<std::uint32_t>(req.generated_tokens.size());
                tev.timing.prompt_elapsed_ns     =
                    static_cast<std::uint64_t>(std::max(0.0, req.prefill_seconds) * 1e9);
                tev.timing.generation_elapsed_ns =
                    (req.first_token_time != Clock::time_point{})
                        ? ns_between(req.first_token_time, Clock::now())
                        : 0ull;
                stream_events.push_back(std::move(tev));
            }
        }
        for (auto& d : published) {
            if (d.channel == OutputChannel::Reasoning) req.reasoning_accum += d.text;
            else req.content_accum += d.text;
            if (req.consumer_mode == OutputConsumerMode::Streaming) {
                Event ev{};
                ev.kind  = Event::Kind::Delta;
                ev.delta = std::move(d);
                stream_events.push_back(std::move(ev));
            }
        }
        if (!stream_events.empty()) req.push_events(stream_events);

        // A generated [THINK] can start reasoning after admission. The suffix
        // must fit in full and leave at least one post-close model token.
        if (!in_control && dec.continuation == text::ContinuationAction::ApplyTargetControl &&
            req.output_session->pending_control_tokens().size() >= remaining - kept) {
            dec.finish_reason = limit;
        }
        return dec;
    }

    void complete_request(RequestState& req, FinishReason reason) {
        if (req.lookup_cancel) {
            req.lookup_cancel->store(true, std::memory_order_release);
        }
        const auto now = Clock::now();
        if (reason != FinishReason::Cancelled && !req.output_session->pending_control_tokens().empty()) {
            req.prompt.release_images();
            req.finish_err(std::make_exception_ptr(RequestError(
                RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                "output capacity cannot fit the thinking control suffix and one response token")));
            return;
        }
        // Model preview already terminalized budget and context limits.
        if (reason == FinishReason::Cancelled) {
            (void)req.output_session->preview_terminal(reason);
            auto pub = req.output_session->commit_preview();
            for (auto& d : pub) {
                if (d.channel == OutputChannel::Reasoning) req.reasoning_accum += d.text;
                else req.content_accum += d.text;
                if (req.consumer_mode == OutputConsumerMode::Streaming) {
                    Event ev{};
                    ev.kind  = Event::Kind::Delta;
                    ev.delta = std::move(d);
                    req.push_event(std::move(ev));
                }
            }
        }

        GenerationResult r{};
        r.prompt               = req.prompt_summary;
        r.generated_token_ids  = std::move(req.generated_tokens);
        r.content              = std::move(req.content_accum);
        r.reasoning            = std::move(req.reasoning_accum);
        r.tool_calls           = req.output_session->take_tool_calls();
        r.tool_call_parse      = req.output_session->tool_call_parse_diagnostics();
        r.reasoning_tokens     = req.output_session->reasoning_tokens();
        r.finish_reason        = reason;
        r.matched_stop_string  = req.output_session->matched_stop_string();
        r.reused_prompt_tokens = req.reused_prompt_tokens;
        r.thinking             = req.output_session->thinking_stats();
        r.speculative          = req.spec_stats;

        r.timings.prepare_seconds         = req.prompt.stats.seconds;
        r.timings.prefill_seconds         = req.prefill_seconds;
        r.timings.decode_seconds          = req.decode_seconds;
        r.timings.prompt_wall_seconds     = req.prefill_seconds;
        r.timings.generation_wall_seconds = req.decode_seconds;
        r.timings.first_token_seconds =
            req.start_emitted ? seconds_between(req.submit_time, req.first_token_time)
                              : seconds_between(req.submit_time, now);
        r.timings.total_seconds = seconds_between(req.submit_time, now);

        if (reason != FinishReason::Cancelled && req.options.execution.allow_prefix_reuse &&
            req.prompt.allow_prefix_reuse) {
            enqueue_corpus_ingest(req.prompt.token_ids, r.generated_token_ids);
        }
        req.prompt.release_images();
        req.finish_ok(std::move(r));

        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.requests += 1;
        if (reason == FinishReason::Cancelled) stats_.cancelled_requests += 1;
    }

    void refresh_live_stats_locked() {
        const auto rm = radix_tree_->metrics();
        const auto sm = scheduler_->metrics();
        std::uint64_t max_active_ctx = 0;
        for (const auto& [rid, st] : active_) {
            const std::uint64_t ctx =
                static_cast<std::uint64_t>(st->prompt_summary.prompt_tokens) +
                static_cast<std::uint64_t>(st->generated_tokens.size());
            max_active_ctx = std::max(max_active_ctx, ctx);
        }
        stats_.running_requests              = static_cast<std::uint32_t>(scheduler_->running_count());
        stats_.waiting_requests              = static_cast<std::uint32_t>(scheduler_->waiting_count());
        stats_.active_request                = !active_.empty();
        stats_.max_running_requests          = static_cast<std::uint32_t>(rt_->state().max_running());
        stats_.used_kv_tokens                = kv_alloc_->used_pages() * cache::kPageSize;
        stats_.max_kv_tokens                 = kv_alloc_->capacity_pages() * cache::kPageSize;
        stats_.evicted_tokens_total          = rm.evicted_tokens_total;
        stats_.preemptions_total             = sm.preemptions_total;
        stats_.used_gdp_slots                = gdp_pool_->used_slots();
        stats_.max_gdp_slots                 = gdp_pool_->capacity();
        stats_.kv_cache_memory_gb            = static_cast<double>(kv_cache_bytes_) / 1e9;
        stats_.gdp_cache_memory_gb           = static_cast<double>(gdp_cache_bytes_) / 1e9;
        stats_.prefill_chunks_total          = sm.prefill_steps;
        stats_.max_active_context_tokens     = max_active_ctx;
    }

    void refresh_live_stats() {
        std::lock_guard<std::mutex> lk(stats_mu_);
        refresh_live_stats_locked();
    }

    // Drain scheduler-initiated completions (e.g. ContextCapacity aborts from admit_waiting or
    // ensure_kv_pages_for_request) so HTTP callers never hang and active_.empty() stays accurate
    // for IdleHeartbeat.
    void drain_scheduler_completed() {
        const auto completed = scheduler_->take_completed();
        for (const auto& info : completed) {
            const auto it = active_.find(info.request_id);
            if (it == active_.end()) continue;
            auto req_ptr = std::move(it->second);
            active_.erase(it);
            if (info.finish_reason == FinishReason::ContextCapacity &&
                req_ptr->generated_tokens.empty()) {
                req_ptr->prompt.release_images();
                req_ptr->finish_err(std::make_exception_ptr(RequestError(
                    RequestErrorKind::ContextLengthExceeded,
                    "request exceeded available KV cache capacity")));
            } else {
                complete_request(*req_ptr, info.finish_reason);
            }
        }
    }

    // Main continuous-batching scheduler loop (Rank 0 / TP=1).
    void run_scheduler_loop() {
        while (!stopping_.load(std::memory_order_acquire)) {
            if (options_.tp_size == 2 && peer_requested_stop()) {
                spdlog::info("Rank 1 requested a stop");
                stopping_.store(true, std::memory_order_release);
                break;
            }

            // 1. Drain newly submitted requests into Scheduler, coalescing simultaneous cold-start
            // arrivals finishing prepare() and enforcing pending_deadline + waiting_ capacity.
            {
                std::unique_lock<std::mutex> lk(queue_mu_);
                if (pending_.empty() && active_.empty()) {
                    queue_cv_.wait_for(lk, std::chrono::milliseconds(5), [&] {
                        return !pending_.empty() || stopping_.load(std::memory_order_acquire);
                    });
                }
                if (active_.empty() && !pending_.empty() &&
                    in_flight_prep_.load(std::memory_order_acquire) > 0u) {
                    // Brief burst coalescing strictly when sibling HTTP requests are already in
                    // prepare(); adds 0.0 ms to solo B=1 requests (in_flight_prep_ == 0).
                    queue_cv_.wait_for(lk, std::chrono::microseconds(1500), [&] {
                        return in_flight_prep_.load(std::memory_order_acquire) == 0u ||
                               pending_.size() >= options_.max_running_requests ||
                               stopping_.load(std::memory_order_acquire);
                    });
                }
                const auto now = Clock::now();
                while (!pending_.empty()) {
                    auto& front = pending_.front();
                    if (front->cancelled.load(std::memory_order_acquire)) {
                        auto req = std::move(front);
                        pending_.pop_front();
                        complete_request(*req, FinishReason::Cancelled);
                        continue;
                    }
                    if (front->pending_deadline != Clock::time_point{} &&
                        now >= front->pending_deadline) {
                        auto req = std::move(front);
                        pending_.pop_front();
                        req->prompt.release_images();
                        req->finish_err(std::make_exception_ptr(RequestError(
                            RequestErrorKind::QueueTimeout,
                            "request timed out while waiting in pending queue")));
                        continue;
                    }
                    if (scheduler_->waiting_count() >= options_.max_pending_requests) {
                        // Preemption can push victims back into scheduler_->waiting_; hold
                        // additional requests safely in pending_ until a waiting slot opens.
                        break;
                    }

                    auto req = std::move(front);
                    pending_.pop_front();
                    const std::size_t n_pages =
                        (req->prompt.token_ids.size() + cache::kPageSize - 1u) / cache::kPageSize;
                    std::vector<std::uint64_t> page_vhashes;
                    if (req->prompt.has_vision()) {
                        page_vhashes.assign(n_pages, 0ull);
                        for (const auto& pi : req->prompt.image_sources()) {
                            const std::int64_t lo = pi.token_offset;
                            const std::int64_t hi =
                                lo + engine::pixtral_placeholder_span(pi.image.grid_h, pi.image.grid_w);
                            for (std::size_t pg = static_cast<std::size_t>(lo / cache::kPageSize);
                                 pg < n_pages &&
                                 static_cast<std::int64_t>(pg * cache::kPageSize) < hi;
                                 ++pg) {
                                page_vhashes[pg] ^= pi.image.content_hash + 0x9e3779b97f4a7c15ull +
                                                    (page_vhashes[pg] << 6) + (page_vhashes[pg] >> 2);
                            }
                        }
                    }

                    cache::RequestSpec spec{};
                    spec.request_id         = req->request_id;
                    spec.prompt_tokens      = req->prompt.token_ids;
                    spec.page_vision_hashes = std::move(page_vhashes);
                    spec.max_new_tokens     = req->output_limit;
                    spec.sampling           = req->sampling;
                    // OutputSession decides when to finish. A fixed-length
                    // request can emit EOS and still need the same live slot.
                    spec.stop_tokens.clear();
                    spec.allow_prefix_reuse =
                        req->options.execution.allow_prefix_reuse && req->prompt.allow_prefix_reuse;
                    spec.enable_dflash      = rt_->has_mtp();
                    spec.enable_lookup      = (req->lookup != nullptr || req->lookup_future.valid());
                    spec.has_vision         = req->prompt.has_vision();
                    if (req->prompt_summary.prompt_tokens <= 2048u) {
                        spec.priority = cache::RequestPriority::Interactive;
                    } else if (req->prompt_summary.prompt_tokens >= 32768u) {
                        spec.priority = cache::RequestPriority::Batch;
                    } else {
                        spec.priority = cache::RequestPriority::Normal;
                    }

                    try {
                        (void)scheduler_->submit_request(std::move(spec));
                        active_.emplace(req->request_id, std::move(req));
                    } catch (const RequestError& e) {
                        if (e.kind() == RequestErrorKind::Overloaded) {
                            pending_.push_front(std::move(req));
                            break;
                        }
                        req->prompt.release_images();
                        req->finish_err(std::current_exception());
                    }
                }
                scheduler_waiting_.store(scheduler_->waiting_count(), std::memory_order_release);
            }

            if (active_.empty()) continue;

            // 2. Check cancellations and pre-start queue timeouts for active requests.
            const auto check_now = Clock::now();
            bool any_removed = false;
            for (auto it = active_.begin(); it != active_.end();) {
                if (it->second->cancelled.load(std::memory_order_acquire)) {
                    const std::uint64_t rid = it->first;
                    auto req                = std::move(it->second);
                    it                      = active_.erase(it);
                    (void)scheduler_->cancel_request(rid);
                    complete_request(*req, FinishReason::Cancelled);
                    any_removed = true;
                } else if (!it->second->start_emitted &&
                           it->second->pending_deadline != Clock::time_point{} &&
                           check_now >= it->second->pending_deadline) {
                    const std::uint64_t rid = it->first;
                    auto req                = std::move(it->second);
                    it                      = active_.erase(it);
                    (void)scheduler_->cancel_request(rid);
                    req->prompt.release_images();
                    req->finish_err(std::make_exception_ptr(RequestError(
                        RequestErrorKind::QueueTimeout,
                        "request timed out while waiting for KV admission")));
                    any_removed = true;
                } else {
                    ++it;
                }
            }
            if (active_.empty()) {
                if (any_removed) {
                    (void)scheduler_->next_step();
                    drain_scheduler_completed();
                    scheduler_waiting_.store(scheduler_->waiting_count(),
                                             std::memory_order_release);
                    refresh_live_stats();
                }
                continue;
            }

            // 3. Plan next step!
            cache::StepPlan plan = scheduler_->next_step();
            drain_scheduler_completed();
            execute_checkpoint_ops(plan.pre_ops);

            // 4. Execute prefill (single chunk or packed batch) or decode batch.
            bool stats_refreshed = false;
            if (plan.kind == cache::StepPlan::Kind::PrefillChunk) {
                execute_prefill_chunk(plan.prefill);
                last_step_was_prefill_ = true;
            } else if (plan.kind == cache::StepPlan::Kind::PrefillBatch) {
                execute_prefill_packed(plan.prefill_batch);
                last_step_was_prefill_ = true;
            } else if (plan.kind == cache::StepPlan::Kind::DecodeBatch) {
                execute_decode_step(plan.decode_entries);
                last_step_was_prefill_ = false;
                stats_refreshed = true;
            }

            execute_checkpoint_ops(plan.post_ops);
            drain_scheduler_completed();
            scheduler_waiting_.store(scheduler_->waiting_count(), std::memory_order_release);

            // Update live stats snapshot (decode step already merged its refresh under 1 lock).
            if (!stats_refreshed) refresh_live_stats();
        }

        fail_all_requests(std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "engine is shutting down")));

        // Cleanly notify TP=2 rank 1 to exit.
        if (options_.tp_size == 2) {
            BinWriter empty;
            send_frame(rt_->comm(), TpCmd::Shutdown, empty);
            rt_->comm()->wait_for_worker_shutdown();
        }
    }

    // Throws when rank 1 is gone. A closed socket shows on the next poll; a silent peer (power or
    // link loss) only through the ping timeout, and pings are only answered between commands.
    bool peer_requested_stop() {
        const auto now = Clock::now();
        if (active_.empty() && now >= next_ping_) {
            next_ping_ = now + comm::IdleHeartbeat::interval;
            return rt_->comm()->tick_idle_heartbeat();
        }
        return rt_->comm()->poll_worker_stop();
    }

    void execute_prefill_chunk(const cache::StepPlan::PrefillChunkPlan& pf) {
        auto it = active_.find(pf.request_id);
        if (it == active_.end()) return;
        auto& req = *it->second;

        const bool is_first_slice = pf.is_first_slice();
        const bool is_last_slice  = pf.is_last_slice();

        if (is_first_slice) {
            if (!req.start_emitted) {
                req.reused_prompt_tokens    = pf.start_pos;
                req.processed_prompt_tokens = pf.start_pos;
                req.prefill_start           = Clock::now();
                req.start_emitted           = true;
                if (req.consumer_mode == OutputConsumerMode::Streaming) {
                    Event ev{};
                    ev.kind                       = Event::Kind::Start;
                    ev.start.prompt               = req.prompt_summary;
                    ev.start.reused_prompt_tokens = req.reused_prompt_tokens;
                    req.push_event(std::move(ev));
                }
                reset_slot_for_request(pf.active_slot, req, pf.start_pos == 0);
                req.last_active_slot = pf.active_slot;
                std::lock_guard<std::mutex> lk(stats_mu_);
                stats_.total_prompt_tokens += req.prompt_summary.prompt_tokens;
                stats_.reused_prompt_tokens += req.reused_prompt_tokens;
            } else if (pf.block_table_offset == 0 || req.last_active_slot != pf.active_slot) {
                // Re-admission uploads the whole table, even if a slot was reused.
                reset_slot_for_request(pf.active_slot, req, pf.start_pos == 0);
                req.last_active_slot = pf.active_slot;
                req.vision_encoded   = false;
            }

            broadcast_upload_block_table(pf.active_slot, pf.block_table_delta,
                                         static_cast<int32_t>(pf.block_table_offset));
        }

        // Encode Pixtral images once before the first slice of an uncached chunk containing images.
        model::VisionChunkInput vchunk{};
        std::vector<int32_t> chunk_vpos;
        if (is_first_slice && req.prompt.has_vision() && rt_->has_vision()) {
            if (!req.vision_encoded) {
                std::vector<model::VisionImageInput> imgs;
                for (const auto& pi : req.prompt.image_sources()) {
                    imgs.push_back(model::VisionImageInput{
                        pi.image.grid_h, pi.image.grid_w, pi.image.patches_bf16.data(),
                        pi.token_offset, pi.token_count});
                }
                if (options_.tp_size == 2) {
                    BinWriter w;
                    w.put(pf.active_slot);
                    w.put(static_cast<std::int32_t>(pf.start_pos));
                    const std::uint32_t ni = static_cast<std::uint32_t>(imgs.size());
                    w.put(ni);
                    for (const auto& im : imgs) {
                        w.put(im.grid_h);
                        w.put(im.grid_w);
                        w.put(im.token_offset);
                        w.put(im.token_count);
                    }
                    send_frame(rt_->comm(), TpCmd::EncodeVision, w);
                }
                rt_->encode_vision(imgs, static_cast<int32_t>(pf.start_pos), req.encoded_vision, {},
                                   pf.active_slot);
                req.vision_encoded = true;
            }
            if (req.encoded_vision.embeds != nullptr) {
                const int32_t lo = static_cast<int32_t>(pf.start_pos);
                const int32_t hi = lo + static_cast<int32_t>(pf.tokens.size());
                int32_t first_idx = -1;
                for (std::size_t i = 0; i < req.encoded_vision.token_positions.size(); ++i) {
                    const int32_t p = req.encoded_vision.token_positions[i];
                    if (p >= lo && p < hi) {
                        if (first_idx < 0) first_idx = static_cast<int32_t>(i);
                        chunk_vpos.push_back(p - lo);
                    }
                }
                if (!chunk_vpos.empty()) {
                    vchunk.vision_embeds =
                        req.encoded_vision.embeds + static_cast<std::size_t>(first_idx) * dims::kHidden;
                    vchunk.vision_chunk_pos = chunk_vpos.data();
                    vchunk.vision_count     = static_cast<int32_t>(chunk_vpos.size());
                }
            }
        }

        const auto t0 = Clock::now();
        const bool sample_now = is_last_slice && pf.is_final_chunk;
        std::vector<std::uint32_t> full_mask;
        text::CompactBitmask r1_mask;
        const std::uint32_t* local_mask = nullptr;
        int32_t forced_first            = -1;
        if (sample_now) {
            forced_first = req.next_forced_token();
            if (forced_first < 0) {
                local_mask = build_constraint_mask(req, full_mask, r1_mask);
            }
        }

        kernels::SamplingConfig scfg = to_sampling_config(req.sampling);
        scfg.resumes_decode          = pf.resumes_decode;
        scfg.token_counts            = scfg.uses_token_counts()
                                           ? runner_->slot_token_counts_dev(pf.active_slot)
                                           : nullptr;
        int32_t first_tok            = forced_first;

        if (options_.tp_size == 2) {
            BinWriter w;
            w.put(pf.active_slot);
            w.put(static_cast<int32_t>(pf.start_pos));
            w.put(pf.block_begin);
            w.put(pf.block_end);
            w.put(static_cast<std::uint8_t>(sample_now ? 1 : 0));
            w.put(static_cast<std::uint8_t>(pf.start_pos == 0 ? 1 : 0));
            w.put(forced_first);
            w.put(scfg);
            w.put(req.sampling.seed);
            const std::uint32_t nt =
                is_first_slice ? static_cast<std::uint32_t>(pf.tokens.size()) : 0u;
            w.put(nt);
            if (nt > 0) {
                w.put_bytes(pf.tokens.data(), pf.tokens.size() * sizeof(int32_t));
            }
            const std::uint32_t nv =
                is_first_slice ? static_cast<std::uint32_t>(chunk_vpos.size()) : 0u;
            w.put(nv);
            if (nv > 0) {
                const std::ptrdiff_t emb_off = vchunk.vision_embeds - req.encoded_vision.embeds;
                w.put(static_cast<std::int64_t>(emb_off));
                w.put_bytes(chunk_vpos.data(), chunk_vpos.size() * sizeof(int32_t));
            }
            w.put_mask(r1_mask);
            w.put(static_cast<int32_t>(pf.in_pass_ckpt_offset));
            w.put(pf.in_pass_ckpt_slot);
            send_frame(rt_->comm(), TpCmd::PrefillChunk, w);
        }

        rt_->prefill_paged_chunk(
            pf.active_slot,
            is_first_slice ? std::span<const int32_t>(pf.tokens) : std::span<const int32_t>{},
            static_cast<int32_t>(pf.start_pos), {}, sample_now, &scfg, req.sampling.seed,
            sample_now ? &first_tok : nullptr,
            (is_first_slice && vchunk.vision_count > 0) ? &vchunk : nullptr, pf.start_pos == 0, {},
            0, local_mask, forced_first, static_cast<int32_t>(pf.in_pass_ckpt_offset),
            pf.in_pass_ckpt_slot, pf.block_begin, pf.block_end);

        const double dt = seconds_between(t0, Clock::now());
        req.prefill_seconds += dt;
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.prefill_seconds += dt;
            if (is_last_slice) {
                stats_.computed_prefill_tokens += pf.tokens.size();
            }
        }

        if (!is_last_slice) {
            cache::PrefillChunkResult res{};
            res.request_id       = pf.request_id;
            res.slice_elapsed_ms = dt * 1000.0;
            scheduler_->finish_prefill_chunk(res);
            return;
        }

        req.processed_prompt_tokens += static_cast<std::uint32_t>(pf.tokens.size());

        if (req.observation.prompt_progress && req.consumer_mode == OutputConsumerMode::Streaming) {
            Event ev{};
            ev.kind                             = Event::Kind::Progress;
            ev.progress.total_prompt_tokens     = req.prompt_summary.prompt_tokens;
            ev.progress.reused_prompt_tokens    = req.reused_prompt_tokens;
            ev.progress.processed_prompt_tokens = req.processed_prompt_tokens;
            ev.progress.elapsed_ns              = ns_between(req.prefill_start, Clock::now());
            req.push_event(std::move(ev));
        }

        if (!pf.is_final_chunk) {
            cache::PrefillChunkResult res{};
            res.request_id       = pf.request_id;
            res.slice_elapsed_ms = dt * 1000.0;
            scheduler_->finish_prefill_chunk(res);
            return;
        }

        req.first_token_time = Clock::now();
        const TokenId toks[1] = {first_tok};
        const auto decision = handle_emitted_tokens(req, toks);
        const auto draft = prefill_draft(req, pf.active_slot, first_tok,
                                         static_cast<int32_t>(pf.start_pos + pf.tokens.size()),
                                         scfg, 1, decision.finished());
        if (options_.tp_size == 2) {
            BinWriter w;
            w.put(draft.active_slot);
            w.put(draft.first_token);
            w.put(draft.prompt_len);
            w.put(draft.sampling);
            w.put(draft.seed);
            w.put(static_cast<std::uint8_t>(draft.enable_mtp ? 1 : 0));
            w.put(draft.max_drafts);
            send_frame(rt_->comm(), TpCmd::DraftAfterPrefill, w);
        }
        runner_->draft_after_prefill(draft.active_slot, draft.first_token, draft.prompt_len,
                                     draft.sampling, draft.seed, draft.enable_mtp, draft.max_drafts);

        cache::PrefillChunkResult res{};
        res.request_id            = pf.request_id;
        res.first_generated_token = first_tok;
        res.finished              = decision.finished();
        res.finish_reason         = decision.finish_reason;
        res.slice_elapsed_ms      = dt * 1000.0;
        scheduler_->finish_prefill_chunk(res);

        if (decision.finished()) {
            auto req_ptr = std::move(active_[pf.request_id]);
            active_.erase(pf.request_id);
            complete_request(*req_ptr, decision.finish_reason);
        }
    }

    void execute_prefill_packed(const std::vector<cache::StepPlan::PrefillChunkPlan>& items) {
        const std::size_t K = items.size();
        if (K == 0) return;

        std::vector<model::PackedPrefillRequest> preqs;
        preqs.reserve(K);
        std::vector<std::vector<std::uint32_t>> full_masks(K);
        std::vector<text::CompactBitmask> r1_masks(K);
        std::vector<RequestState*> req_ptrs(K, nullptr);

        for (std::size_t i = 0; i < K; ++i) {
            const auto& item = items[i];
            auto& req        = *active_.at(item.request_id);
            req_ptrs[i]      = &req;

            if (!req.start_emitted) {
                req.reused_prompt_tokens    = item.start_pos;
                req.processed_prompt_tokens = item.start_pos;
                req.prefill_start           = Clock::now();
                req.start_emitted           = true;
                if (req.consumer_mode == OutputConsumerMode::Streaming) {
                    Event ev{};
                    ev.kind                       = Event::Kind::Start;
                    ev.start.prompt               = req.prompt_summary;
                    ev.start.reused_prompt_tokens = req.reused_prompt_tokens;
                    req.push_event(std::move(ev));
                }
                reset_slot_for_request(item.active_slot, req, item.start_pos == 0);
                req.last_active_slot = item.active_slot;
                std::lock_guard<std::mutex> lk(stats_mu_);
                stats_.total_prompt_tokens += req.prompt_summary.prompt_tokens;
                stats_.reused_prompt_tokens += req.reused_prompt_tokens;
            } else if (item.block_table_offset == 0 || req.last_active_slot != item.active_slot) {
                reset_slot_for_request(item.active_slot, req, item.start_pos == 0);
                req.last_active_slot = item.active_slot;
                req.vision_encoded   = false;
            }
            broadcast_upload_block_table(item.active_slot, item.block_table_delta,
                                         static_cast<int32_t>(item.block_table_offset));

            model::PackedPrefillRequest pr{};
            pr.active_slot             = item.active_slot;
            pr.tokens                  = item.tokens;
            pr.start_pos               = static_cast<int32_t>(item.start_pos);
            pr.sampling                = to_sampling_config(req.sampling);
            pr.sampling.resumes_decode = item.resumes_decode;
            pr.sampling.token_counts   = pr.sampling.uses_token_counts()
                                             ? runner_->slot_token_counts_dev(item.active_slot)
                                             : nullptr;
            pr.seed                = req.sampling.seed;
            pr.enable_mtp          = rt_->has_mtp();
            pr.is_final_chunk      = item.is_final_chunk;
            pr.cold_start          = (item.start_pos == 0);
            pr.in_pass_ckpt_offset = static_cast<int32_t>(item.in_pass_ckpt_offset);
            pr.in_pass_ckpt_slot   = item.in_pass_ckpt_slot;
            if (item.is_final_chunk) {
                pr.known_token = req.next_forced_token();
                if (pr.known_token < 0) {
                    pr.local_logit_mask = build_constraint_mask(req, full_masks[i], r1_masks[i]);
                }
            }
            preqs.push_back(pr);
        }

        if (options_.tp_size == 2) {
            BinWriter w;
            w.put(static_cast<std::uint32_t>(K));
            for (std::size_t i = 0; i < K; ++i) {
                const auto& pr = preqs[i];
                w.put(pr.active_slot);
                w.put(pr.start_pos);
                w.put(pr.sampling);
                w.put(pr.seed);
                w.put(static_cast<std::uint8_t>(pr.is_final_chunk ? 1 : 0));
                w.put(static_cast<std::uint8_t>(pr.cold_start ? 1 : 0));
                w.put(pr.known_token);
                const std::uint32_t nt = static_cast<std::uint32_t>(pr.tokens.size());
                w.put(nt);
                w.put_bytes(pr.tokens.data(), pr.tokens.size() * sizeof(int32_t));
                w.put_mask(r1_masks[i]);
                w.put(pr.in_pass_ckpt_offset);
                w.put(pr.in_pass_ckpt_slot);
            }
            send_frame(rt_->comm(), TpCmd::PrefillPacked, w);
        }

        const auto t0 = Clock::now();
        std::vector<int32_t> first_tokens(K, -1);
        rt_->prefill_packed_batch(preqs, first_tokens);
        const double dt = seconds_between(t0, Clock::now());

        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.prefill_seconds += dt;
            for (const auto& item : items) stats_.computed_prefill_tokens += item.tokens.size();
        }

        std::vector<cache::PrefillChunkResult> results(K);
        std::vector<std::pair<std::uint64_t, FinishReason>> to_finish;
        std::vector<model::BatchStepRunner::PrefillDraftItem> draft_items;
        draft_items.reserve(K);
        for (std::size_t i = 0; i < K; ++i) {
            const auto& item = items[i];
            auto& req        = *req_ptrs[i];
            req.prefill_seconds += dt;
            req.processed_prompt_tokens += static_cast<std::uint32_t>(item.tokens.size());
            results[i].request_id = item.request_id;
            if (!item.is_final_chunk) continue;

            req.first_token_time  = Clock::now();
            const TokenId toks[1] = {first_tokens[i]};
            const auto decision = handle_emitted_tokens(req, toks);
            draft_items.push_back(prefill_draft(
                req, item.active_slot, first_tokens[i],
                static_cast<int32_t>(item.start_pos + item.tokens.size()), preqs[i].sampling,
                K, decision.finished()));

            results[i].first_generated_token = first_tokens[i];
            results[i].finished              = decision.finished();
            results[i].finish_reason         = decision.finish_reason;
            if (decision.finished()) to_finish.emplace_back(item.request_id, decision.finish_reason);
        }

        if (!draft_items.empty()) {
            if (options_.tp_size == 2) {
                BinWriter w;
                w.put(static_cast<std::uint32_t>(draft_items.size()));
                for (const auto& di : draft_items) {
                    w.put(di.active_slot);
                    w.put(di.first_token);
                    w.put(di.prompt_len);
                    w.put(di.sampling);
                    w.put(di.seed);
                    w.put(static_cast<std::uint8_t>(di.enable_mtp ? 1 : 0));
                    w.put(di.max_drafts);
                }
                send_frame(rt_->comm(), TpCmd::DraftAfterPrefillBatch, w);
            }
            runner_->draft_after_prefill_batch(draft_items);
        }

        scheduler_->finish_prefill_batch(results);
        for (const auto& [rid, reason] : to_finish) {
            auto req_ptr = std::move(active_[rid]);
            active_.erase(rid);
            complete_request(*req_ptr, reason);
        }
    }

    void execute_decode_step(const std::vector<cache::StepPlan::DecodeEntry>& decode_entries) {
        const std::size_t B = decode_entries.size();
        if (B == 0) return;

        std::vector<model::BatchDecodeEntry> entries(B);
        std::vector<std::vector<TokenId>> lookup_drafts(B);
        std::vector<std::vector<TokenId>> forced_drafts(B);
        std::vector<engine::RoundConstraints> rounds(B);
        std::vector<std::vector<const std::uint32_t*>> mask_ptrs(B);
        std::vector<PlainCause> plain_cause(B, PlainCause::Width);
        struct SlotMatchMeta {
            bool can_expand_verify   = false;
            bool can_expand_next_mtp = false;
            int32_t max_sched_drafts = 0;
            int32_t model_tokens     = 0;
            int32_t max_allowed_mtp  = 0;
        };
        std::vector<SlotMatchMeta> match_meta(B);
        std::uint32_t max_decode_ctx_pos = 0u;
        for (const auto& de : decode_entries) {
            max_decode_ctx_pos = std::max(max_decode_ctx_pos, de.pos);
        }
        const int32_t sched_batch_max_drafts = std::max<int32_t>(
            0, scheduler_->batch_spec_width_for(static_cast<int>(B), max_decode_ctx_pos) - 1);
        const int32_t batch_max_mtp_cap = [&]() {
            int32_t d = model::kMtpDrafts;
            if (options_.speculative.max_mtp_drafts > 0) {
                d = static_cast<int32_t>(
                    std::min<std::uint32_t>(options_.speculative.max_mtp_drafts, d));
            }
            const int32_t token_budget_depth =
                std::max<int32_t>(0, model::kMaxBatchTokens / static_cast<int32_t>(B) - 1);
            return std::min({d, token_budget_depth, sched_batch_max_drafts});
        }();

        // Precompute per-slot target MTP depth and baseline ready draft counts across the batch.
        // For B >= 2 in Auto dynamic mode, jointly optimize depth across the entire batch via
        // SpecPolicy::choose_batch_plan() so we maximize sum_b E[committed_b(d_b)] / T_round(B, d)
        // and never draft tokens beyond the scheduler's next-step width cap.
        std::vector<int32_t> slot_depths(B, 0);
        std::vector<int32_t> peer_base_drafts(B, 0);
        std::vector<int32_t> cached_mtp_sizes(B, 0);
        static const bool dynamic_auto_mtp = env_on("CHONKENGINE_AUTO_DYNAMIC_MTP");
        const bool use_joint_batch_plan =
            (B >= 2) && rt_->has_mtp() &&
            (options_.speculative.backend == SpeculativeBackend::Auto) && dynamic_auto_mtp;
        int32_t chosen_batch_depth = 0;

        if (use_joint_batch_plan) {
            std::array<engine::BatchSlotSpecInput, engine::BatchDepthPlan::kMaxSlots> slot_inputs{};
            const std::size_t n_plan =
                std::min<std::size_t>(B, static_cast<std::size_t>(engine::BatchDepthPlan::kMaxSlots));
            int32_t max_ctx_pos = 0;
            bool any_replay_seed = false;
            for (std::size_t b = 0; b < n_plan; ++b) {
                const auto& de       = decode_entries[b];
                const auto& req      = *active_.at(de.request_id);
                const auto constr    = req.constraints();
                const bool may_draft =
                    engine::allow_round_speculation(constrained_spec(), req.sampling, constr);
                any_replay_seed = any_replay_seed || req.sampling.replay_seed;
                const int32_t model_tokens = req.remaining_model_tokens();
                const int32_t budget =
                    constr.control().empty() ? model_tokens : req.remaining_output_tokens();
                const int32_t room =
                    std::max(0, std::min(rt_->state().capacity() - static_cast<int32_t>(de.pos), budget) - 1);
                const bool eligible = de.enable_dflash && may_draft && (batch_max_mtp_cap > 0);
                const auto cached   = runner_->peek_slot_drafts(de.active_slot);
                slot_inputs[b]      = engine::BatchSlotSpecInput{
                    .policy     = &req.draft_depth,
                    .max_depth  = eligible ? std::min(batch_max_mtp_cap, room) : 0,
                    .eligible   = eligible,
                    .prev_depth = static_cast<int>(cached.size()),
                };
                max_ctx_pos = std::max(max_ctx_pos, static_cast<int32_t>(de.pos));
            }
            const auto plan = spec_policy_.choose_batch_plan(
                static_cast<int>(B), max_ctx_pos, slot_inputs.data(), static_cast<int>(n_plan),
                batch_max_mtp_cap, /*allow_probe=*/!any_replay_seed, /*allow_uneven=*/true);
            chosen_batch_depth = plan.batch_depth;
            for (std::size_t b = 0; b < B; ++b) {
                const auto& de       = decode_entries[b];
                const auto& req      = *active_.at(de.request_id);
                const auto constr    = req.constraints();
                const bool may_draft =
                    engine::allow_round_speculation(constrained_spec(), req.sampling, constr);
                const int32_t model_tokens = req.remaining_model_tokens();
                const int32_t budget =
                    constr.control().empty() ? model_tokens : req.remaining_output_tokens();
                const int32_t room =
                    std::max(0, std::min(rt_->state().capacity() - static_cast<int32_t>(de.pos), budget) - 1);
                const int32_t max_sched = may_draft ? std::clamp(de.spec_width - 1, 0, room) : 0;
                const int32_t depth =
                    (b < n_plan) ? plan.slot_depths[b] : 0;
                slot_depths[b]      = depth;
                const auto cached   = runner_->peek_slot_drafts(de.active_slot);
                cached_mtp_sizes[b] = static_cast<int32_t>(cached.size());
                peer_base_drafts[b] = static_cast<int32_t>(std::min<std::size_t>(
                    cached.size(), static_cast<std::size_t>(max_sched)));
            }
        } else {
            for (std::size_t b = 0; b < B; ++b) {
                const auto& de       = decode_entries[b];
                const auto& req      = *active_.at(de.request_id);
                const auto constr    = req.constraints();
                const bool may_draft =
                    engine::allow_round_speculation(constrained_spec(), req.sampling, constr);
                const int32_t model_tokens = req.remaining_model_tokens();
                const int32_t budget =
                    constr.control().empty() ? model_tokens : req.remaining_output_tokens();
                const int32_t room =
                    std::max(0, std::min(rt_->state().capacity() - static_cast<int32_t>(de.pos), budget) - 1);
                const int32_t max_sched = may_draft ? std::clamp(de.spec_width - 1, 0, room) : 0;
                const int32_t depth =
                    (rt_->has_mtp() && de.enable_dflash && may_draft)
                        ? mtp_depth(B, req, static_cast<int32_t>(de.pos), /*allow_probe=*/b == 0)
                        : 0;
                slot_depths[b]      = depth;
                chosen_batch_depth  = std::max(chosen_batch_depth, depth);
                const auto cached   = runner_->peek_slot_drafts(de.active_slot);
                cached_mtp_sizes[b] = static_cast<int32_t>(cached.size());
                peer_base_drafts[b] = static_cast<int32_t>(std::min<std::size_t>(
                    cached.size(), static_cast<std::size_t>(max_sched)));
            }
        }

        for (std::size_t b = 0; b < B; ++b) {
            const auto& de = decode_entries[b];
            auto& req      = *active_.at(de.request_id);
            broadcast_upload_block_table(de.active_slot, de.kv_pages_delta,
                                         static_cast<int32_t>(de.block_table_offset));

            auto& e       = entries[b];
            e.active_slot = de.active_slot;
            e.anchor      = de.last_token;
            e.pos0        = static_cast<int32_t>(de.pos);
            e.sampling    = to_sampling_config(req.sampling);
            e.seed        = req.sampling.seed;
            e.eos_token   = req.stop_eos;
            e.remaining_output_tokens = req.remaining_output_tokens();
            e.enable_mtp = rt_->has_mtp();
            e.max_valid_drafts = 0;
            e.next_mtp_drafts = 0;

            const auto constraints = req.constraints();
            const auto control     = constraints.control();
            const bool may_draft =
                engine::allow_round_speculation(constrained_spec(), req.sampling, constraints);
            const int32_t model_tokens = req.remaining_model_tokens();
            const int32_t budget = control.empty() ? model_tokens : e.remaining_output_tokens;
            const int32_t room =
                std::max(0, std::min(rt_->state().capacity() - e.pos0, budget) - 1);
            const int32_t max_sched_drafts =
                may_draft ? std::clamp(de.spec_width - 1, 0, room) : 0;
            // A disabled batch policy suppresses new drafts but keeps KV warm.
            const int32_t depth = slot_depths[b];
            // A fully accepted round can enter forced control. Keep the MTP cache continuous even
            // when no new draft fits.
            const auto next_drafts = [&](int32_t verified) {
                return model_tokens < e.remaining_output_tokens
                           ? std::min(depth, std::max(0, model_tokens - verified - 2))
                           : depth;
            };
            // Constrains the columns of this round and returns how many drafts to verify.
            const auto constrain = [&](std::span<const TokenId> drafts, std::size_t forced) {
                rounds[b] = engine::constrain_round(constraints, drafts, forced, req.sampling);
                e.sampling = to_sampling_config(req.sampling, rounds[b].filter);
                e.has_any_logit_mask = false;
                for (const auto& mask : rounds[b].masks) {
                    const bool masked = !mask.empty();
                    mask_ptrs[b].push_back(masked ? mask.data() : nullptr);
                    e.has_any_logit_mask = e.has_any_logit_mask || masked;
                }
                e.local_logit_masks = mask_ptrs[b];
                return static_cast<int32_t>(rounds[b].drafts);
            };
            const auto cached = runner_->peek_slot_drafts(de.active_slot);
            // Always verify already-cached drafts up to the scheduler's width cap (their draft
            // cost is already sunk, and skipping them would throw away width/re-probe drafts
            // before observing verify_ms or acceptance!). Pruned/d=0 slots set next_mtp_drafts=0
            // so cached is naturally empty on subsequent steps.
            const auto ready = cached.first(
                std::min<std::size_t>(cached.size(), static_cast<std::size_t>(max_sched_drafts)));

            // One token more than fits shows whether the run goes on after this round.
            const auto run = engine::forced_run(constraints,
                                                static_cast<std::size_t>(max_sched_drafts) + 1);
            if (!run.empty()) {
                const auto fits  = static_cast<std::size_t>(max_sched_drafts);
                const bool ends  = control.empty() ? run.size() <= fits : run.size() == control.size();
                // The round samples one token past its drafts. The last control token takes that
                // place, and nothing follows an end of message.
                const auto count = control.empty() ? std::min(run.size(), fits) : run.size() - 1;
                if (count == 0 || run.front() == dims::kTokEos) {
                    e.forced_token  = run.front();
                    e.next_mtp_drafts = !ends || run.front() == dims::kTokEos ? 0
                                        : control.empty() ? next_drafts(0)
                                                          : depth;
                    plain_cause[b] = PlainCause::Forced;
                    continue;
                }
                e.forced_count = static_cast<int32_t>(count);
                if (control.empty() && ready.size() > run.size() &&
                    std::equal(run.begin(), run.end(), ready.begin())) {
                    // The model predicted the forced tokens, so its later drafts are usable too.
                    e.max_valid_drafts = constrain(ready, count);
                    e.next_mtp_drafts  = next_drafts(e.max_valid_drafts);
                    peer_base_drafts[b] = e.max_valid_drafts;
                } else {
                    forced_drafts[b].assign(run.begin(), run.begin() + static_cast<std::ptrdiff_t>(count));
                    (void)constrain(forced_drafts[b], count);
                    e.override_drafts = forced_drafts[b];
                    e.next_mtp_drafts = !ends ? 0
                                        : control.empty() ? next_drafts(e.forced_count)
                                                          : depth;
                    peer_base_drafts[b] = e.forced_count;
                }
                continue;
            }

            // Collect async background sharded SAM once ready (non-blocking: never stalls GPU!).
            if (!req.lookup && req.lookup_future.valid() &&
                req.lookup_future.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                try {
                    req.lookup = req.lookup_future.get();
                } catch (const std::exception& e) {
                    spdlog::warn("Optional async prompt lookup skipped: {}", e.what());
                    req.lookup.reset();
                } catch (...) {
                    req.lookup.reset();
                }
            }

            std::size_t lookup_found = 0;
            if (req.lookup && max_sched_drafts > 0) {
                const auto configured = options_.speculative.max_lookup_drafts;
                const int32_t limit = configured > 0
                                          ? static_cast<int32_t>(std::min<std::uint32_t>(
                                                configured, model::kStepMaxTokens - 1))
                                          : model::kStepMaxTokens - 1;
                // Use the choose_lookup EV gate across all B >= 1 when MTP is enabled; keep
                // MTP drafts warm across lookup rounds so the slot doesn't stall when lookup ends.
                static const bool gate_on = env_on("CHONKENGINE_LOOKUP_EV");
                const bool gate = gate_on && e.enable_mtp;
                constexpr int32_t kAutoLookupMin = 4;
                const int32_t probe = e.enable_mtp && !gate
                                          ? std::max(kAutoLookupMin, max_sched_drafts)
                                          : max_sched_drafts;
                const int32_t size = std::min({limit, room, probe});
                const auto ctx = scheduler_->decode_context(de);
                auto& proposal = lookup_drafts[b];
                proposal.resize(static_cast<std::size_t>(size));
                const auto* corpus = (!req.sampling.replay_seed &&
                                      req.options.execution.allow_prefix_reuse &&
                                      req.prompt.allow_prefix_reuse)
                                         ? cross_request_corpus_.get()
                                         : nullptr;
                const auto found = ctx.empty() ? 0u : req.lookup->propose(ctx, proposal, corpus);
                lookup_found = found;
                const bool sampled_req = req.sampling.temperature > 0.0f;
                if (gate) {
                    int32_t other_drafts = 0;
                    for (std::size_t j = 0; j < B; ++j) {
                        if (j != b) other_drafts = std::max(other_drafts, peer_base_drafts[j]);
                    }
                    const auto choice = spec_policy_.choose_lookup_for_batch(
                        static_cast<int>(B), e.pos0, static_cast<int>(found),
                        req.lookup->expected_accept_rate(),
                        static_cast<int>(ready.size()),
                        req.draft_depth.acceptance(), depth,
                        B > 1 ? other_drafts : -1,
                        static_cast<int>(req.lookup->proposal_match_length()), sampled_req);
                    if (choice.tokens > 0) {
                        proposal.resize(static_cast<std::size_t>(choice.tokens));
                        proposal.resize(static_cast<std::size_t>(constrain(proposal, 0)));
                        e.override_drafts = proposal;
                        peer_base_drafts[b] = static_cast<int32_t>(proposal.size());
                        if (choice.draft_mtp && depth > 0) {
                            e.next_mtp_drafts = next_drafts(static_cast<int32_t>(proposal.size()));
                        }
                        match_meta[b].can_expand_next_mtp =
                            !use_joint_batch_plan && e.enable_mtp && de.enable_dflash &&
                            may_draft && batch_max_mtp_cap > 0;
                        match_meta[b].model_tokens    = model_tokens;
                        match_meta[b].max_allowed_mtp =
                            use_joint_batch_plan ? depth : batch_max_mtp_cap;
                        plain_cause[b] = PlainCause::Constraint;
                        continue;
                    }
                } else if (found > 0 && (!e.enable_mtp ||
                                         (found >= kAutoLookupMin &&
                                          req.lookup->confident(sampled_req)))) {
                    proposal.resize(std::min<std::size_t>(found, max_sched_drafts));
                    proposal.resize(static_cast<std::size_t>(constrain(proposal, 0)));
                    e.override_drafts = proposal;
                    if (e.enable_mtp && depth > 0) {
                        e.next_mtp_drafts = next_drafts(static_cast<int32_t>(proposal.size()));
                    }
                    match_meta[b].can_expand_next_mtp =
                        !use_joint_batch_plan && e.enable_mtp && de.enable_dflash && may_draft &&
                        batch_max_mtp_cap > 0;
                    match_meta[b].model_tokens    = model_tokens;
                    match_meta[b].max_allowed_mtp =
                        use_joint_batch_plan ? depth : batch_max_mtp_cap;
                    plain_cause[b] = PlainCause::Constraint;
                    continue;
                }
            }

            // A width-one checkpoint boundary caps only the current verify.
            e.max_valid_drafts = constrain(ready, 0);
            e.next_mtp_drafts  = next_drafts(e.max_valid_drafts);
            // Graft EV-positive divergent SAM continuations onto B=1 greedy/low-temp MTP trees at
            // 0.0000 KL by default (disable via CHONKENGINE_LOOKUP_GRAFT=0).
            static const bool graft_on = env_on("CHONKENGINE_LOOKUP_GRAFT");
            if (graft_on && !req.sampling.replay_seed && B == 1 && e.enable_mtp && req.lookup &&
                lookup_found > 0 && e.max_valid_drafts > 0 && !e.has_any_logit_mask &&
                e.sampling.target_filter.size == 0) {
                const int graft_n = engine::choose_lookup_graft(
                    static_cast<int>(B), req.sampling.temperature,
                    static_cast<int>(req.lookup->proposal_match_length()),
                    req.lookup->expected_accept_rate(),
                    std::span<const TokenId>(lookup_drafts[b].data(), lookup_found),
                    ready.first(static_cast<std::size_t>(e.max_valid_drafts)),
                    e.max_valid_drafts, constraints.active(),
                    engine::LookupGraftPolicy{},
                    &spec_policy_.cost(static_cast<int>(B), e.pos0),
                    req.draft_depth.acceptance());
                if (graft_n > 0) {
                    lookup_drafts[b].resize(static_cast<std::size_t>(graft_n));
                    e.lookup_graft_drafts = lookup_drafts[b];
                }
            }
            match_meta[b].can_expand_verify =
                e.enable_mtp && de.enable_dflash && may_draft && max_sched_drafts > 0 &&
                (!use_joint_batch_plan || depth > 0);
            match_meta[b].can_expand_next_mtp =
                !use_joint_batch_plan && e.enable_mtp && de.enable_dflash && may_draft &&
                batch_max_mtp_cap > 0;
            match_meta[b].max_sched_drafts = max_sched_drafts;
            match_meta[b].model_tokens     = model_tokens;
            match_meta[b].max_allowed_mtp  = use_joint_batch_plan ? depth : batch_max_mtp_cap;
            plain_cause[b]     = !ready.empty()         ? PlainCause::Constraint
                                 : depth == 0           ? PlainCause::Off
                                 : max_sched_drafts > 0 ? PlainCause::NoDraft
                                                        : PlainCause::Width;
        }

        // Intra-batch verify & MTP width matching: when B > 1, the trunk already runs every slot
        // at T_bucket = 1 + max_b(drafts_b) and batched MTP runs up to max_b(next_mtp_drafts_b),
        // so lower-depth slots get extra verify/draft columns up to the batch width for free.
        if (B > 1) {
            int32_t batch_max_verify = 0;
            int32_t batch_max_next   = 0;
            for (std::size_t b = 0; b < B; ++b) {
                const int32_t v = !entries[b].override_drafts.empty()
                                      ? static_cast<int32_t>(entries[b].override_drafts.size())
                                      : std::max<int32_t>(0, entries[b].max_valid_drafts);
                batch_max_verify = std::max(batch_max_verify, v);
                batch_max_next   = std::max(batch_max_next, entries[b].next_mtp_drafts);
            }
            for (std::size_t b = 0; b < B; ++b) {
                const auto& meta = match_meta[b];
                if (meta.can_expand_verify && batch_max_verify > entries[b].max_valid_drafts) {
                    const auto cached = runner_->peek_slot_drafts(decode_entries[b].active_slot);
                    const int32_t target = std::min({batch_max_verify, meta.max_sched_drafts,
                                                     static_cast<int32_t>(cached.size()),
                                                     meta.max_allowed_mtp});
                    if (target > entries[b].max_valid_drafts) {
                        auto& req = *active_.at(decode_entries[b].request_id);
                        mask_ptrs[b].clear();
                        rounds[b] = engine::constrain_round(
                            req.constraints(), cached.first(static_cast<std::size_t>(target)), 0,
                            req.sampling);
                        entries[b].sampling = to_sampling_config(req.sampling, rounds[b].filter);
                        entries[b].has_any_logit_mask = false;
                        for (const auto& mask : rounds[b].masks) {
                            const bool masked = !mask.empty();
                            mask_ptrs[b].push_back(masked ? mask.data() : nullptr);
                            entries[b].has_any_logit_mask = entries[b].has_any_logit_mask || masked;
                        }
                        entries[b].local_logit_masks = mask_ptrs[b];
                        entries[b].max_valid_drafts  = static_cast<int32_t>(rounds[b].drafts);
                        plain_cause[b]               = PlainCause::Constraint;
                    }
                }
                if (meta.can_expand_next_mtp && batch_max_next > entries[b].next_mtp_drafts) {
                    const int32_t verified = !entries[b].override_drafts.empty()
                                                 ? static_cast<int32_t>(entries[b].override_drafts.size())
                                                 : std::max<int32_t>(0, entries[b].max_valid_drafts);
                    int32_t boosted = std::min(batch_max_next, meta.max_allowed_mtp);
                    if (meta.model_tokens < entries[b].remaining_output_tokens) {
                        boosted = std::min(boosted,
                                           std::max<int32_t>(0, meta.model_tokens - verified - 2));
                    }
                    if (boosted > entries[b].next_mtp_drafts) {
                        entries[b].next_mtp_drafts = boosted;
                    }
                }
            }
        }

        std::uint64_t step_discarded_drafts = 0;
        for (std::size_t b = 0; b < B; ++b) {
            if (cached_mtp_sizes[b] <= 0) continue;
            const int32_t verified_from_cache =
                (entries[b].forced_token < 0 && entries[b].override_drafts.empty())
                    ? std::max<int32_t>(0, entries[b].max_valid_drafts)
                    : 0;
            if (cached_mtp_sizes[b] > verified_from_cache) {
                step_discarded_drafts +=
                    static_cast<std::uint64_t>(cached_mtp_sizes[b] - verified_from_cache);
            }
        }

        if (options_.tp_size == 2) {
            BinWriter w;
            w.put(static_cast<std::uint32_t>(B));
            for (std::size_t b = 0; b < B; ++b) {
                const auto& e = entries[b];
                w.put(e.active_slot);
                w.put(e.anchor);
                w.put(e.pos0);
                w.put(e.forced_token);
                w.put(e.forced_count);
                w.put(e.max_valid_drafts);
                w.put(e.next_mtp_drafts);
                w.put(e.remaining_output_tokens);
                w.put(e.sampling);
                w.put(e.seed);
                w.put(static_cast<std::uint8_t>(e.enable_mtp ? 1 : 0));
                w.put(static_cast<std::uint8_t>(e.has_any_logit_mask ? 1 : 0));
                w.put(e.eos_token);
                const std::uint32_t no = static_cast<std::uint32_t>(e.override_drafts.size());
                w.put(no);
                w.put_bytes(e.override_drafts.data(), e.override_drafts.size() * sizeof(int32_t));
                const std::uint32_t ng = static_cast<std::uint32_t>(e.lookup_graft_drafts.size());
                w.put(ng);
                w.put_bytes(e.lookup_graft_drafts.data(),
                            e.lookup_graft_drafts.size() * sizeof(int32_t));
                std::vector<text::CompactBitmask> r1_masks;
                for (const auto& mask : rounds[b].masks) r1_masks.push_back(rank1_shard(mask));
                w.put_masks(r1_masks);
            }
            send_frame(rt_->comm(), TpCmd::DecodeStep, w);
        }

        std::vector<model::BatchDecodeOutput> outs;
        if (B == 1) {
            outs.push_back(runner_->run_single_verify_and_mtp_draft(entries[0]));
        } else {
            outs = runner_->step(entries);
        }
        if (!outs.empty()) {
            spec_policy_.observe_timing(static_cast<int>(B), outs[0].max_keys_bucket,
                                        outs[0].verify_ms, outs[0].draft_ms,
                                        outs[0].drafted_depth, outs[0].verified_drafts,
                                        outs[0].active_verified_drafts,
                                        last_step_was_prefill_);
            scheduler_->observe_decode_timing(outs[0].seconds * 1000.0);
        }

        std::vector<cache::DecodeStepResult> commits(B);
        std::vector<std::pair<std::uint64_t, FinishReason>> to_finish;

        std::uint64_t total_committed = 0;
        double step_secs              = outs.empty() ? 0.0 : outs[0].seconds;

        for (std::size_t b = 0; b < B; ++b) {
            const auto& de = decode_entries[b];
            auto& req      = *active_.at(de.request_id);
            const auto& o  = outs[b];
            req.decode_seconds += o.seconds;
            req.ready_drafts = entries[b].next_mtp_drafts;

            // Forced tokens say nothing about how well drafts are accepted.
            const auto offered  = static_cast<std::uint64_t>(o.offered - o.forced);
            const auto accepted = static_cast<std::uint64_t>(std::max(0, o.accepted - o.forced));
            if (o.used_mtp || o.used_override) {
                req.spec_stats.rounds += 1;
                req.spec_stats.drafted_tokens += offered;
                req.spec_stats.accepted_tokens += accepted;
            }
            if (o.used_mtp) {
                req.spec_stats.backend = SpeculativeBackend::Mtp;
                req.spec_stats.mtp_rounds += 1;
                if (offered > 0) {
                    req.draft_depth.observe(
                        static_cast<int>(accepted), static_cast<int>(offered),
                        spec_policy_.cost(static_cast<int>(B), outs[0].max_keys_bucket),
                        batch_max_mtp_cap, /*allow_zero=*/B >= 2);
                }
                req.spec_stats.mtp_drafted += offered;
                req.spec_stats.mtp_accepted += accepted;
            } else if (o.used_override && o.forced == 0) {
                req.spec_stats.backend = SpeculativeBackend::Lookup;
                req.spec_stats.lookup_rounds += 1;
                req.spec_stats.lookup_drafted += offered;
                req.spec_stats.lookup_accepted += accepted;
            } else if (!o.used_override) {
                req.spec_stats.plain_steps += 1;
                if (rt_->has_mtp() && B >= 2) req.draft_depth.note_skipped_round();
            }

            const auto decision = handle_emitted_tokens(req, o.tokens());
            const auto kept = o.tokens().first(decision.accepted_tokens);
            total_committed += kept.size();
            commits[b].request_id = de.request_id;
            commits[b].accepted_tokens.assign(kept.begin(), kept.end());
            // A custom stop can truncate a speculative round after the device
            // folded the whole span. Never checkpoint that extra state.
            commits[b].allow_gen_end_checkpoint = o.allow_gen_end_checkpoint &&
                                                  kept.size() == o.tokens().size();
            commits[b].finished      = decision.finished();
            commits[b].finish_reason = decision.finish_reason;
            if (decision.finished()) to_finish.emplace_back(de.request_id, decision.finish_reason);
        }

        auto post_ops = scheduler_->finish_decode_step(commits);
        execute_checkpoint_ops(post_ops);

        for (const auto& [rid, reason] : to_finish) {
            auto req_ptr = std::move(active_[rid]);
            active_.erase(rid);
            complete_request(*req_ptr, reason);
        }

        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.decode_steps += 1;
        stats_.committed_decode_tokens += total_committed;
        stats_.decode_seconds += step_secs;
        if (!outs.empty()) {
            stats_.spec_verify_seconds += outs[0].verify_ms * 1e-3;
            stats_.spec_draft_seconds += outs[0].draft_ms * 1e-3;
        }
        stats_.mtp_discarded_drafts += step_discarded_drafts;
        {
            const int32_t dep_clamped =
                std::clamp<int32_t>(chosen_batch_depth, 0, engine::kMaxMtpDepth);
            stats_.spec_batch_depth_steps[static_cast<std::size_t>(dep_clamped)] += 1;
            stats_.spec_last_batch_depth = static_cast<std::uint32_t>(dep_clamped);
        }
        for (std::size_t b = 0; b < B; ++b) {
            const auto& o       = outs[b];
            const auto offered  = static_cast<std::uint64_t>(o.offered - o.forced);
            const auto accepted = static_cast<std::uint64_t>(std::max(0, o.accepted - o.forced));
            if (o.forced > 0) {
                stats_.forced_draft_rounds += 1;
                stats_.forced_draft_tokens += static_cast<std::uint64_t>(o.forced);
            }
            if (o.used_mtp) {
                stats_.mtp_rounds += 1;
                stats_.mtp_drafted_tokens += offered;
                stats_.mtp_accepted_tokens += accepted;
            } else if (o.used_override && o.forced == 0) {
                stats_.lookup_rounds += 1;
                stats_.lookup_drafted_tokens += offered;
                stats_.lookup_accepted_tokens += accepted;
            } else if (!o.used_override) {
                stats_.plain_rounds[static_cast<std::size_t>(plain_cause[b])] += 1;
            }
        }
        refresh_live_stats_locked();
    }

    // TP=2 Rank 1 lockstep command loop!
    void run_tp_worker_loop() {
        std::vector<std::uint8_t> buf;
        std::vector<model::EncodedVisionBatch> r1_visions(static_cast<std::size_t>(rt_->state().max_running()));

        while (true) {
            const TpCmd cmd = recv_frame(rt_->comm(), buf);
            BinReader rd{buf.data(), buf.size()};

            switch (cmd) {
            case TpCmd::Ping:
                rt_->comm()->reply_idle_heartbeat();
                break;

            case TpCmd::Shutdown:
                stopping_.store(true, std::memory_order_release);
                rt_->comm()->acknowledge_shutdown();
                return;

            case TpCmd::CheckpointSave: {
                const auto active = rd.get<int32_t>();
                const auto ckpt   = rd.get<int32_t>();
                rt_->save_checkpoint(active, ckpt);
                break;
            }
            case TpCmd::CheckpointRestore: {
                const auto ckpt   = rd.get<int32_t>();
                const auto active = rd.get<int32_t>();
                rt_->restore_checkpoint(ckpt, active);
                break;
            }
            case TpCmd::ClearSlot: {
                const auto slot = rd.get<int32_t>();
                rt_->clear_active_slot(slot);
                break;
            }
            case TpCmd::ResetSlot: {
                const auto slot           = rd.get<int32_t>();
                const auto clear          = rd.get<std::uint8_t>() != 0;
                const auto uses_penalties = rd.get<std::uint8_t>() != 0;
                const auto n              = rd.get<std::uint32_t>();
                std::vector<int32_t> prompt(n);
                rd.get_bytes(prompt.data(), prompt.size() * sizeof(int32_t));
                const auto ng = rd.get<std::uint32_t>();
                std::vector<int32_t> generated(ng);
                if (ng > 0) rd.get_bytes(generated.data(), generated.size() * sizeof(int32_t));
                if (clear) rt_->clear_active_slot(slot);
                runner_->reset_slot(slot, prompt, generated, uses_penalties);
                break;
            }
            case TpCmd::UploadBlockTable: {
                const auto slot       = rd.get<int32_t>();
                const auto start_page = rd.get<int32_t>();
                const auto n          = rd.get<std::uint32_t>();
                std::vector<int32_t> pages(n);
                rd.get_bytes(pages.data(), pages.size() * sizeof(int32_t));
                rt_->upload_block_table(slot, pages, start_page);
                break;
            }
            case TpCmd::EncodeVision: {
                const auto slot    = rd.get<int32_t>();
                const auto min_pos = rd.get<int32_t>();
                const auto ni      = rd.get<std::uint32_t>();
                std::vector<model::VisionImageInput> imgs(ni);
                for (std::uint32_t i = 0; i < ni; ++i) {
                    imgs[i].grid_h       = rd.get<int32_t>();
                    imgs[i].grid_w       = rd.get<int32_t>();
                    imgs[i].token_offset = rd.get<int32_t>();
                    imgs[i].token_count  = rd.get<int32_t>();
                }
                rt_->encode_vision(imgs, min_pos, r1_visions[static_cast<std::size_t>(slot)], {},
                                   slot);
                break;
            }
            case TpCmd::PrefillChunk: {
                const auto slot        = rd.get<int32_t>();
                const auto start_pos   = rd.get<int32_t>();
                const auto block_begin = rd.get<int32_t>();
                const auto block_end   = rd.get<int32_t>();
                const bool sample_now  = rd.get<std::uint8_t>() != 0;
                const bool cold_start  = rd.get<std::uint8_t>() != 0;
                const auto forced      = rd.get<int32_t>();
                auto scfg              = rd.get<kernels::SamplingConfig>();
                scfg.token_counts =
                    scfg.uses_token_counts() ? runner_->slot_token_counts_dev(slot) : nullptr;
                const auto seed       = rd.get<std::uint64_t>();
                const auto nt         = rd.get<std::uint32_t>();
                std::vector<int32_t> toks(nt);
                if (nt > 0) rd.get_bytes(toks.data(), toks.size() * sizeof(int32_t));
                const auto nv = rd.get<std::uint32_t>();
                model::VisionChunkInput vc{};
                std::vector<int32_t> vpos(nv);
                if (nv > 0) {
                    const auto emb_off = rd.get<std::int64_t>();
                    rd.get_bytes(vpos.data(), vpos.size() * sizeof(int32_t));
                    vc.vision_embeds    = r1_visions[static_cast<std::size_t>(slot)].embeds + emb_off;
                    vc.vision_chunk_pos = vpos.data();
                    vc.vision_count     = static_cast<int32_t>(nv);
                }
                const auto cm = rd.get_mask();
                const auto mid_off  = rd.get<int32_t>();
                const auto mid_slot = rd.get<int32_t>();
                std::vector<std::uint32_t> local_mask;
                const std::uint32_t* mask_ptr = nullptr;
                if (cm.mode != text::CompactBitmask::Mode::Unconstrained) {
                    local_mask.assign(mask_words_, 0u);
                    cm.decode_into(local_mask.data(), v_local_);
                    mask_ptr = local_mask.data();
                }
                int32_t dummy_tok = forced;
                rt_->prefill_paged_chunk(slot, toks, start_pos, {}, sample_now, &scfg, seed,
                                         sample_now ? &dummy_tok : nullptr,
                                         vc.vision_count > 0 ? &vc : nullptr, cold_start, {}, 0,
                                         mask_ptr, forced, mid_off, mid_slot, block_begin, block_end);
                break;
            }
            case TpCmd::PrefillPacked: {
                const auto K = rd.get<std::uint32_t>();
                std::vector<model::PackedPrefillRequest> preqs(K);
                std::vector<std::vector<int32_t>> tok_vecs(K);
                std::vector<std::vector<std::uint32_t>> masks(K);
                for (std::uint32_t i = 0; i < K; ++i) {
                    auto& pr          = preqs[i];
                    pr.active_slot    = rd.get<int32_t>();
                    pr.start_pos      = rd.get<int32_t>();
                    pr.sampling              = rd.get<kernels::SamplingConfig>();
                    pr.sampling.token_counts = pr.sampling.uses_token_counts()
                                                   ? runner_->slot_token_counts_dev(pr.active_slot)
                                                   : nullptr;
                    pr.seed           = rd.get<std::uint64_t>();
                    pr.enable_mtp     = rt_->has_mtp();
                    pr.is_final_chunk = rd.get<std::uint8_t>() != 0;
                    pr.cold_start     = rd.get<std::uint8_t>() != 0;
                    pr.known_token    = rd.get<int32_t>();
                    const auto nt     = rd.get<std::uint32_t>();
                    tok_vecs[i].resize(nt);
                    rd.get_bytes(tok_vecs[i].data(), tok_vecs[i].size() * sizeof(int32_t));
                    pr.tokens     = tok_vecs[i];
                    const auto cm = rd.get_mask();
                    if (cm.mode != text::CompactBitmask::Mode::Unconstrained) {
                        masks[i].assign(mask_words_, 0u);
                        cm.decode_into(masks[i].data(), v_local_);
                        pr.local_logit_mask = masks[i].data();
                    }
                    pr.in_pass_ckpt_offset = rd.get<int32_t>();
                    pr.in_pass_ckpt_slot   = rd.get<int32_t>();
                }
                std::vector<int32_t> out_toks(K, -1);
                rt_->prefill_packed_batch(preqs, out_toks);
                break;
            }
            case TpCmd::DraftAfterPrefill: {
                const auto slot       = rd.get<int32_t>();
                const auto first_tok  = rd.get<int32_t>();
                const auto prompt_len = rd.get<int32_t>();
                const auto scfg       = rd.get<kernels::SamplingConfig>();
                const auto seed       = rd.get<std::uint64_t>();
                const bool want_mtp   = rd.get<std::uint8_t>() != 0;
                const auto m_dep      = rd.get<int32_t>();
                runner_->draft_after_prefill(slot, first_tok, prompt_len, scfg, seed, want_mtp,
                                             m_dep);
                break;
            }
            case TpCmd::DraftAfterPrefillBatch: {
                const auto count = rd.get<std::uint32_t>();
                std::vector<model::BatchStepRunner::PrefillDraftItem> items(count);
                for (std::uint32_t i = 0; i < count; ++i) {
                    items[i].active_slot = rd.get<int32_t>();
                    items[i].first_token = rd.get<int32_t>();
                    items[i].prompt_len  = rd.get<int32_t>();
                    items[i].sampling    = rd.get<kernels::SamplingConfig>();
                    items[i].seed        = rd.get<std::uint64_t>();
                    items[i].enable_mtp  = rd.get<std::uint8_t>() != 0;
                    items[i].max_drafts  = rd.get<int32_t>();
                }
                runner_->draft_after_prefill_batch(items);
                break;
            }
            case TpCmd::DecodeStep: {
                const auto B = rd.get<std::uint32_t>();
                std::vector<model::BatchDecodeEntry> entries(B);
                std::vector<std::vector<int32_t>> overrides(B);
                std::vector<std::vector<int32_t>> grafts(B);
                std::vector<std::vector<std::vector<std::uint32_t>>> masks(B);
                std::vector<std::vector<const std::uint32_t*>> mask_ptrs(B);
                for (std::uint32_t b = 0; b < B; ++b) {
                    auto& e            = entries[b];
                    e.active_slot      = rd.get<int32_t>();
                    e.anchor           = rd.get<int32_t>();
                    e.pos0             = rd.get<int32_t>();
                    e.forced_token     = rd.get<int32_t>();
                    e.forced_count     = rd.get<int32_t>();
                    e.max_valid_drafts = rd.get<int32_t>();
                    e.next_mtp_drafts = rd.get<int32_t>();
                    e.remaining_output_tokens = rd.get<int32_t>();
                    e.sampling         = rd.get<kernels::SamplingConfig>();
                    e.seed             = rd.get<std::uint64_t>();
                    e.enable_mtp         = rd.get<std::uint8_t>() != 0;
                    e.has_any_logit_mask = rd.get<std::uint8_t>() != 0;
                    e.eos_token          = rd.get<int32_t>();
                    const auto no      = rd.get<std::uint32_t>();
                    overrides[b].resize(no);
                    rd.get_bytes(overrides[b].data(), overrides[b].size() * sizeof(int32_t));
                    e.override_drafts = overrides[b];
                    const auto ng      = rd.get<std::uint32_t>();
                    grafts[b].resize(ng);
                    rd.get_bytes(grafts[b].data(), grafts[b].size() * sizeof(int32_t));
                    e.lookup_graft_drafts = grafts[b];
                    masks[b].resize(rd.get<std::uint32_t>());
                    for (auto& mask : masks[b]) {
                        const auto cm = rd.get_mask();
                        if (cm.mode != text::CompactBitmask::Mode::Unconstrained) {
                            mask.assign(mask_words_, 0u);
                            cm.decode_into(mask.data(), v_local_);
                        }
                        mask_ptrs[b].push_back(mask.empty() ? nullptr : mask.data());
                    }
                    e.local_logit_masks = mask_ptrs[b];
                }
                if (B == 1) {
                    (void)runner_->run_single_verify_and_mtp_draft(entries[0]);
                } else {
                    (void)runner_->step(entries);
                }
                break;
            }
            }
        }
    }

    EngineOptions options_;
    std::size_t device_total_bytes_   = 0;
    std::size_t device_free_at_start_ = 0;
    std::size_t kv_cache_bytes_       = 0;
    std::size_t gdp_cache_bytes_      = 0;
    std::size_t v_local_              = 0;
    std::size_t mask_words_           = 0;
    LoadSummary load_summary_;

    std::unique_ptr<text::Frontend> frontend_;
    std::unique_ptr<model::ModelRuntime> rt_;
    std::unique_ptr<model::BatchStepRunner> runner_;

    std::unique_ptr<cache::KvBlockAllocator> kv_alloc_;
    std::unique_ptr<cache::GdnCheckpointPool> gdp_pool_;
    std::unique_ptr<cache::DFlashTipCache> tip_cache_;
    std::unique_ptr<cache::ActiveSlotPool> slot_pool_;
    std::unique_ptr<cache::RadixTree> radix_tree_;
    std::unique_ptr<cache::Scheduler> scheduler_;
    mutable engine::SpecPolicy spec_policy_;
    bool last_step_was_prefill_ = false;
    std::shared_ptr<text::SamSnapshotCache> sam_snapshot_cache_ =
        std::make_shared<text::SamSnapshotCache>();
    std::shared_ptr<text::CrossRequestSamCorpus> cross_request_corpus_ =
        std::make_shared<text::CrossRequestSamCorpus>();
    std::mutex corpus_mu_;
    std::condition_variable corpus_cv_;
    std::deque<std::vector<TokenId>> corpus_queue_;
    bool corpus_stop_ = false;
    std::thread corpus_worker_;

    mutable std::mutex queue_mu_;
    mutable std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<RequestState>> pending_;
    std::unordered_map<std::uint64_t, std::shared_ptr<RequestState>> active_;
    std::uint64_t next_req_id_ = 1;
    Clock::time_point next_ping_{};
    std::atomic<std::size_t> scheduler_waiting_{0};
    mutable std::atomic<std::uint32_t> in_flight_prep_{0};

    mutable std::mutex stats_mu_;
    RuntimeStats stats_;

    std::mutex rng_mu_;
    std::mt19937_64 rng_{std::random_device{}()};

    std::atomic<bool> stopping_{false};
    std::mutex stop_mu_;
    std::atomic<bool> failed_{false};
    std::atomic<bool> worker_done_{false};
    std::thread worker_;
};

// -----------------------------------------------------------------------------
// Engine public facade
// -----------------------------------------------------------------------------
Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}
Engine::~Engine()                             = default;
Engine::Engine(Engine&&) noexcept             = default;
Engine& Engine::operator=(Engine&&) noexcept  = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    return impl_->prepare(std::move(input), control);
}
PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    return impl_->prepare_tokens(std::move(token_ids), allow_prefix_reuse);
}
std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    return impl_->tokenize_text(text);
}
std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return impl_->count_tokens(std::move(input), control);
}
ModelSamplingDefaults Engine::sampling_defaults() const { return impl_->sampling_defaults(); }

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    return impl_->submit(std::move(prompt), std::move(options), consumer_mode, observation,
                         pending_deadline);
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    const OutputConsumerMode mode =
        sink ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    auto h = submit(std::move(prompt), std::move(options), mode);
    return h.wait(sink, cancellation);
}

const EngineOptions& Engine::options() const { return impl_->options(); }
LoadSummary Engine::load_summary() const { return impl_->load_summary(); }
MemorySummary Engine::memory_summary() const { return impl_->memory_summary(); }
RuntimeStats Engine::runtime_stats() const { return impl_->runtime_stats(); }
bool Engine::is_available() const { return impl_->is_available(); }
bool Engine::has_failed() const { return impl_->has_failed(); }
void Engine::request_stop() {
    if (impl_) impl_->request_stop();
}
void Engine::reset_memory_peaks() noexcept {}
void Engine::note_prepare_begin() const noexcept {
    if (impl_) impl_->note_prepare_begin();
}
void Engine::note_prepare_end() const noexcept {
    if (impl_) impl_->note_prepare_end();
}

}  // namespace chonkengine
