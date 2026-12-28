// Modified for chonkengine from cinference:src/serve/generation_service.h @ 383e5db. See NOTICE.
// chonkengine changes: single-engine FIFO (1 active + max_pending queued), no media/context cache.
#pragma once

// Product-side adapter from one protocol-neutral generation request to the public Engine. Wire
// adapters normalize before this layer and render IDs, usage, and response events after it.

#include "chonkengine/engine.h"
#include "serve/request.h"
#include "serve/serve_options.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace chonkengine::serve {

struct RequestLifetime;
struct RequestCapacity;

struct GenerationMetrics {
    double prepare_seconds         = 0.0;
    double ttft_seconds            = 0.0;
    double prefill_seconds         = 0.0;
    double decode_seconds          = 0.0;
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    double total_seconds           = 0.0;

    SpeculativeBackend speculative_backend    = SpeculativeBackend::None;
    std::uint64_t speculative_rounds          = 0;
    std::uint64_t speculative_draft_tokens    = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::vector<std::uint64_t> speculative_accepted_per_position;
    // Prompt tokens restored from a session snapshot (OpenAI usage cached_tokens).
    std::uint32_t reused_prompt_tokens = 0;
};

struct GenerationOutcome {
    std::string text;
    std::string reasoning;
    std::vector<chonkengine::GeneratedToolCall> tool_calls;
    chonkengine::ToolCallParseDiagnostics tool_call_parse;
    int prompt_tokens     = 0;
    int image_tokens      = 0;
    int completion_tokens = 0;
    int reasoning_tokens  = 0;
    chonkengine::ThinkingBudgetStats thinking;
    chonkengine::FinishReason finish_reason = chonkengine::FinishReason::OutputLimit;
    std::optional<std::string> matched_stop_string;
    GenerationMetrics metrics;
};

// Builds the protocol outcome from an Engine result (engine-independent).
GenerationOutcome make_generation_outcome(chonkengine::GenerationResult result, double prepare_seconds);

struct StreamSink {
    std::function<void(const chonkengine::GenerationStart& start)> on_start;
    std::function<void(const chonkengine::PromptProgress& progress)> on_progress;
    std::function<void(const chonkengine::GenerationTimingObservation& timing)> on_timing;
    std::function<void(const std::string& delta_text)> on_content;
    std::function<void(const std::string& delta_text)> on_reasoning;
    std::function<void(const chonkengine::ToolCallDelta& delta)> on_tool_call_delta;
    std::function<bool()> is_cancelled;
};

enum class GenerationConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

// Translate Engine request failures into the shared protocol-neutral HTTP error contract.
ApiError request_error_to_api_error(const chonkengine::RequestError& exception);

// Preparation ends by synchronously submitting the owning prompt to the Engine FIFO. The returned
// request keeps its admission reservation until the HTTP response is released and is consumed
// exactly once by run().
struct PreparedRequest {
    chonkengine::GenerationHandle generation;
    chonkengine::ResolvedSamplingParameters sampling;
    double prepare_seconds = 0.0;
    PromptPreparationStats preparation;
    int prompt_tokens    = 0;
    int image_tokens     = 0;
    bool require_tool_call = false;
    bool parallel_tool_calls = true;
    bool enable_thinking = true;
    std::optional<std::uint32_t> thinking_budget;
    std::optional<chonkengine::ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    std::shared_ptr<RequestLifetime> lifetime;
};

class GenerationService {
public:
    explicit GenerationService(ServeOptions options);

    [[nodiscard]] const ServeOptions& options() const noexcept { return options_; }
    [[nodiscard]] const chonkengine::EngineOptions& engine_options() const { return engine_->options(); }
    [[nodiscard]] chonkengine::LoadSummary load_summary() const { return engine_->load_summary(); }
    [[nodiscard]] chonkengine::MemorySummary memory_summary() const { return engine_->memory_summary(); }
    [[nodiscard]] chonkengine::RuntimeStats runtime_stats() const { return engine_->runtime_stats(); }
    [[nodiscard]] bool is_available() const { return engine_->is_available(); }
    [[nodiscard]] bool has_failed() const { return engine_->has_failed(); }
    void request_stop() { engine_->request_stop(); }
    [[nodiscard]] chonkengine::ModelSamplingDefaults sampling_defaults() const {
        return engine_->sampling_defaults();
    }

    // RAII hint tracking an in-flight HTTP request across JSON parse + validation + prepare() so
    // the engine burst coalescer sees concurrent arrivals immediately without idle bubbles.
    class IngressGuard {
    public:
        IngressGuard() noexcept = default;
        explicit IngressGuard(const chonkengine::Engine* engine) noexcept;
        ~IngressGuard();
        IngressGuard(IngressGuard&& other) noexcept;
        IngressGuard& operator=(IngressGuard&& other) noexcept;
        IngressGuard(const IngressGuard&)            = delete;
        IngressGuard& operator=(const IngressGuard&) = delete;

        void release() noexcept;

    private:
        const chonkengine::Engine* engine_ = nullptr;
    };

    [[nodiscard]] IngressGuard begin_ingress() const noexcept;

    // Admission: up to max_running_requests + max_pending_requests; beyond that 429.
    // If the caller already holds an IngressGuard covering JSON parse, pass it so prepare()
    // releases it immediately before Engine::submit() (preventing lone c=1 self-coalescing).
    [[nodiscard]] PreparedRequest prepare(const GenerationRequest& req,
                                          GenerationConsumerMode consumer_mode,
                                          chonkengine::GenerationObservationOptions observation = {},
                                          std::function<bool()> is_cancelled = {},
                                          IngressGuard* ingress = nullptr) const;
    [[nodiscard]] PreparedRequest prepare(GenerationRequest&& req,
                                          GenerationConsumerMode consumer_mode,
                                          chonkengine::GenerationObservationOptions observation = {},
                                          std::function<bool()> is_cancelled = {},
                                          IngressGuard* ingress = nullptr) const;
    [[nodiscard]] int count_prompt_tokens(const GenerationRequest& req,
                                          std::function<bool()> is_cancelled = {}) const;
    [[nodiscard]] std::vector<chonkengine::TokenId> tokenize_text(std::string_view text) const {
        return engine_->tokenize_text(text);
    }

    // Consumes prepared.generation. A PreparedRequest is single-use.
    GenerationOutcome run(PreparedRequest& prepared, const StreamSink* sink,
                          std::function<bool()> is_cancelled = {});

    void warmup();

private:
    enum class DeadlinePolicy : std::uint8_t {
        ClientPendingTimeout,
        UnboundedStartup,
    };

    [[nodiscard]] PreparedRequest prepare_impl(const GenerationRequest& req,
                                               GenerationConsumerMode consumer_mode,
                                               chonkengine::GenerationObservationOptions observation,
                                               std::function<bool()> is_cancelled,
                                               DeadlinePolicy deadline_policy,
                                               IngressGuard* ingress = nullptr,
                                               GenerationRequest* movable_req = nullptr) const;
    [[nodiscard]] std::shared_ptr<RequestLifetime>
    acquire_request_lifetime(DeadlinePolicy deadline_policy) const;

    ServeOptions options_;
    std::unique_ptr<chonkengine::Engine> engine_;
    std::shared_ptr<RequestCapacity> request_capacity_;
};

} // namespace chonkengine::serve
