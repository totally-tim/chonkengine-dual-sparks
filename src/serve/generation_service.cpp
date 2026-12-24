// Modified for chonkengine from cinference:src/serve/generation_service.cpp @ 383e5db. See NOTICE.
// chonkengine changes: no media acquisition or context-cache hints; FIFO of 1 active + max_pending.
#include "serve/generation_service.h"

#include "serve/request_json.h"
#include "serve/translate.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace chonkengine::engine_bridge {
struct ExtendedRuntimeStats {
    double gdp_cache_memory_gb              = 0.0;
    std::uint64_t prefill_chunks_total      = 0;
    std::uint64_t max_active_context_tokens = 0;
};
ExtendedRuntimeStats read_extended_runtime_stats(const Engine& engine) noexcept;
void set_thread_single_tool_call(bool enabled) noexcept;
bool get_thread_single_tool_call() noexcept;
}  // namespace chonkengine::engine_bridge

namespace chonkengine::serve {

struct RequestCapacity {
    explicit RequestCapacity(std::size_t limit) : maximum(limit) {}

    std::atomic<std::size_t> active{0};
    const std::size_t maximum;
};

struct RequestLifetime {
    RequestLifetime(std::shared_ptr<RequestCapacity> owner,
                    std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point limit)
        : capacity(std::move(owner)), started(begin), deadline(limit) {}

    ~RequestLifetime() { capacity->active.fetch_sub(1U, std::memory_order_release); }

    std::shared_ptr<RequestCapacity> capacity;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point deadline;
};

namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void throw_invalid_input(const std::exception& exception, const char* code) {
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = code;
    error.message = exception.what();
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_request_error(const chonkengine::RequestError& exception) {
    throw ApiException(request_error_to_api_error(exception));
}

void check_preparation_control(Clock::time_point deadline,
                               const std::function<bool()>& is_cancelled) {
    if (is_cancelled && is_cancelled()) {
        throw_request_error(chonkengine::RequestError(RequestErrorKind::Cancelled,
                                                 "client disconnected during preparation"));
    }
    if (Clock::now() >= deadline) {
        throw_request_error(chonkengine::RequestError(RequestErrorKind::QueueTimeout,
                                                 "inference request expired during preparation"));
    }
}

class ServiceOutputSink final : public chonkengine::OutputSink {
public:
    explicit ServiceOutputSink(const StreamSink& sink) : sink_(&sink) {}

    void start(chonkengine::GenerationStart start) override {
        if (sink_->on_start) { sink_->on_start(start); }
    }

    void progress(chonkengine::PromptProgress progress) override {
        if (sink_->on_progress) { sink_->on_progress(progress); }
    }

    void timing(chonkengine::GenerationTimingObservation timing) override {
        if (sink_->on_timing) { sink_->on_timing(timing); }
    }

    void publish(chonkengine::OutputDelta delta) override {
        if (delta.text.empty()) { return; }
        if (delta.channel == chonkengine::OutputChannel::Reasoning) {
            if (sink_->on_reasoning) { sink_->on_reasoning(delta.text); }
        } else {
            if (sink_->on_content) { sink_->on_content(delta.text); }
        }
    }

private:
    const StreamSink* sink_ = nullptr;
};

class ScopedSingleToolCall {
public:
    explicit ScopedSingleToolCall(bool enabled) noexcept
        : prev_(chonkengine::engine_bridge::get_thread_single_tool_call()) {
        chonkengine::engine_bridge::set_thread_single_tool_call(enabled);
    }
    ~ScopedSingleToolCall() { chonkengine::engine_bridge::set_thread_single_tool_call(prev_); }
    ScopedSingleToolCall(const ScopedSingleToolCall&)            = delete;
    ScopedSingleToolCall& operator=(const ScopedSingleToolCall&) = delete;

private:
    bool prev_ = false;
};

bool resolve_parallel_tool_calls(const GenerationRequest& request,
                                 const ResolvedPromptSemantics& semantics) noexcept {
    if (!request.uses_tools() || semantics.chat_template_kwargs_json.empty()) {
        return true;
    }
    try {
        const RequestJson kwargs = RequestJson::parse(semantics.chat_template_kwargs_json);
        if (kwargs.is_object() && kwargs.contains("parallel_tool_calls") &&
            kwargs.at("parallel_tool_calls").is_boolean()) {
            return kwargs.at("parallel_tool_calls").get<bool>();
        }
    } catch (...) {
    }
    return true;
}

} // namespace

ExtendedRuntimeStats GenerationService::extended_runtime_stats() const {
    const auto ext = chonkengine::engine_bridge::read_extended_runtime_stats(*engine_);
    return ExtendedRuntimeStats{
        .gdp_cache_memory_gb       = ext.gdp_cache_memory_gb,
        .prefill_chunks_total      = ext.prefill_chunks_total,
        .max_active_context_tokens = ext.max_active_context_tokens,
    };
}

GenerationService::GenerationService(ServeOptions options) : options_(std::move(options)) {
    engine_ = std::make_unique<chonkengine::Engine>(options_.engine);
    const std::size_t max_running =
        std::max<std::size_t>(1U, static_cast<std::size_t>(options_.engine.max_running_requests));
    request_capacity_ = std::make_shared<RequestCapacity>(
        max_running + static_cast<std::size_t>(options_.engine.max_pending_requests));
}

GenerationService::IngressGuard::IngressGuard(const chonkengine::Engine* engine) noexcept
    : engine_(engine) {
    if (engine_ != nullptr) { engine_->note_prepare_begin(); }
}

GenerationService::IngressGuard::~IngressGuard() { release(); }

GenerationService::IngressGuard::IngressGuard(IngressGuard&& other) noexcept
    : engine_(std::exchange(other.engine_, nullptr)) {}

GenerationService::IngressGuard&
GenerationService::IngressGuard::operator=(IngressGuard&& other) noexcept {
    if (this != &other) {
        release();
        engine_ = std::exchange(other.engine_, nullptr);
    }
    return *this;
}

void GenerationService::IngressGuard::release() noexcept {
    if (engine_ != nullptr) {
        const chonkengine::Engine* eng = std::exchange(engine_, nullptr);
        eng->note_prepare_end();
    }
}

GenerationService::IngressGuard GenerationService::begin_ingress() const noexcept {
    return IngressGuard(engine_.get());
}

std::shared_ptr<RequestLifetime>
GenerationService::acquire_request_lifetime(DeadlinePolicy deadline_policy) const {
    const auto started = Clock::now();
    std::size_t cur    = request_capacity_->active.load(std::memory_order_relaxed);
    for (;;) {
        if (cur >= request_capacity_->maximum) {
            throw_request_error(chonkengine::RequestError(RequestErrorKind::Overloaded,
                                                       "inference request queue is full"));
        }
        if (request_capacity_->active.compare_exchange_weak(
                cur, cur + 1U, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
    try {
        const Clock::time_point deadline =
            deadline_policy == DeadlinePolicy::UnboundedStartup
                ? Clock::time_point::max()
                : started + std::chrono::milliseconds(options_.engine.pending_timeout_ms);
        return std::make_shared<RequestLifetime>(request_capacity_, started, deadline);
    } catch (...) {
        request_capacity_->active.fetch_sub(1U, std::memory_order_release);
        throw;
    }
}

PreparedRequest GenerationService::prepare(const GenerationRequest& request,
                                           GenerationConsumerMode consumer_mode,
                                           chonkengine::GenerationObservationOptions observation,
                                           std::function<bool()> is_cancelled,
                                           IngressGuard* ingress) const {
    return prepare_impl(request, consumer_mode, observation, std::move(is_cancelled),
                        DeadlinePolicy::ClientPendingTimeout, ingress);
}

PreparedRequest GenerationService::prepare_impl(const GenerationRequest& request,
                                                GenerationConsumerMode consumer_mode,
                                                chonkengine::GenerationObservationOptions observation,
                                                std::function<bool()> is_cancelled,
                                                DeadlinePolicy deadline_policy,
                                                IngressGuard* ingress) const {
    IngressGuard local_ingress =
        (ingress == nullptr) ? IngressGuard(engine_.get()) : IngressGuard{};
    IngressGuard* active_ingress = (ingress != nullptr) ? ingress : &local_ingress;

    PreparedRequest prepared;
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    chonkengine::RequestOptions request_options  = to_request_options(request, options_, semantics);
    prepared.require_tool_call   = request_options.output.require_tool_call;
    prepared.parallel_tool_calls = resolve_parallel_tool_calls(request, semantics);
    prepared.thinking_budget     = request_options.execution.thinking.budget;
    prepared.reasoning_effort  = semantics.reasoning_effort;
    prepared.preserve_thinking = semantics.preserve_thinking;
    prepared.lifetime          = acquire_request_lifetime(deadline_policy);

    try {
        chonkengine::PromptInput input = to_prompt_input(request, semantics);
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = prepared.lifetime->deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        chonkengine::PreparedPrompt prompt = engine_->prepare(std::move(input), control);
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        prepared.enable_thinking = prompt.summary().starts_in_reasoning;
        if (!prepared.enable_thinking) {
            request_options.execution.thinking.budget.reset();
            prepared.thinking_budget.reset();
        }
        prepared.prompt_tokens = static_cast<int>(prompt.summary().prompt_tokens);
        prepared.image_tokens  = static_cast<int>(prompt.summary().image_tokens);
        prepared.preparation   = prompt.preparation_stats();
        prepared.prepare_seconds =
            std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count();
        // Release ingress hint immediately before submit() so a lone c=1 request does not see its
        // own in_flight_prep > 0 when waking the engine thread.
        active_ingress->release();
        ScopedSingleToolCall single_tool_guard(!prepared.parallel_tool_calls);
        prepared.generation = engine_->submit(std::move(prompt), std::move(request_options),
                                              consumer_mode == GenerationConsumerMode::Streaming
                                                  ? chonkengine::OutputConsumerMode::Streaming
                                                  : chonkengine::OutputConsumerMode::Aggregate,
                                              observation, prepared.lifetime->deadline);
        prepared.sampling = prepared.generation.resolved_sampling();
    } catch (const ApiException&) { throw; } catch (const chonkengine::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
    return prepared;
}

int GenerationService::count_prompt_tokens(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled) const {
    const auto lifetime = acquire_request_lifetime(DeadlinePolicy::ClientPendingTimeout);
    const auto deadline = lifetime->deadline;
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    try {
        chonkengine::PromptInput input = to_prompt_input(request, semantics);
        const PreparationControl control{
            .deadline     = deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        const int prompt_tokens =
            static_cast<int>(engine_->count_tokens(std::move(input), control));
        check_preparation_control(deadline, is_cancelled);
        return prompt_tokens;
    } catch (const ApiException&) { throw; } catch (const chonkengine::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
}

GenerationOutcome GenerationService::run(PreparedRequest& prepared, const StreamSink* sink,
                                         std::function<bool()> is_cancelled) {
    std::unique_ptr<ServiceOutputSink> output_sink;
    if (sink != nullptr) { output_sink = std::make_unique<ServiceOutputSink>(*sink); }
    chonkengine::CancellationView cancellation;
    if (is_cancelled || (sink != nullptr && sink->is_cancelled)) {
        cancellation = chonkengine::CancellationView([external = std::move(is_cancelled), sink]() {
            return (external && external()) ||
                   (sink != nullptr && sink->is_cancelled && sink->is_cancelled());
        });
    }
    chonkengine::GenerationResult result;
    try {
        result = prepared.generation.wait(output_sink.get(), cancellation);
    } catch (const chonkengine::RequestError& exception) { throw_request_error(exception); }
    if (!prepared.parallel_tool_calls && result.tool_calls.size() > 1u) {
        result.tool_calls.resize(1u);
    }
    if (prepared.require_tool_call && result.tool_calls.empty() &&
        result.finish_reason == FinishReason::StopToken) {
        throw ApiException({.status = 500, .type = "server_error",
                            .message = "generation ended without a complete required tool call",
                            .code = "incomplete_tool_call"});
    }
    return make_generation_outcome(std::move(result), prepared.prepare_seconds);
}

void GenerationService::warmup() {
    GenerationRequest request;
    ChatTurn turn;
    turn.role = ChatRole::User;
    turn.content.push_back(ContentPart{.text = "hi", .type_raw = "text"});
    request.messages.push_back(std::move(turn));
    request.max_tokens = 4;
    PreparedRequest prepared = prepare_impl(request, GenerationConsumerMode::Aggregate, {}, {},
                                            DeadlinePolicy::UnboundedStartup);
    run(prepared, nullptr);
}

} // namespace chonkengine::serve
