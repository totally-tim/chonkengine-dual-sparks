// Modified for chonkengine-dual-sparks from qwengine-dual-sparks/include/qwengine/types.h. See NOTICE.
// Target model: Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview) on dual DGX Sparks (TP=2)
// or single Blackwell GPU (TP=1).

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace chonkengine {

using TokenId = std::int32_t;

// DSA sparse MQA KV cache storage per token per trunk layer:
//   Fp8  (default, fp8_ds_mla): 528 B/tok/layer ([K_fp8(256) | V_fp8(256) | 4x FP32 UE8M0 scales])
//   BF16 (validation):         1024 B/tok/layer ([K_bf16(512) | V_bf16(512)])
enum class KvCacheStorage : std::uint8_t {
    Fp8,
    BF16,
};

[[nodiscard]] constexpr std::string_view kv_cache_storage_name(KvCacheStorage storage) noexcept {
    switch (storage) {
    case KvCacheStorage::Fp8:
        return "fp8";
    case KvCacheStorage::BF16:
        return "bf16";
    }
    return {};
}

enum class SpeculativeBackend : std::uint8_t {
    None,
    Mtp,
    Lookup,
    Auto,
};

[[nodiscard]] constexpr std::string_view speculative_backend_name(SpeculativeBackend b) noexcept {
    switch (b) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::Lookup:
        return "lookup";
    case SpeculativeBackend::Auto:
        return "auto";
    }
    return {};
}

struct SpeculativeOptions {
    SpeculativeBackend backend = SpeculativeBackend::Auto;
    // Explicit caps: 1..3 for built-in 3-token MTP, 1..15 for prompt lookup. Zero selects default.
    std::uint32_t max_mtp_drafts    = 0;
    std::uint32_t max_lookup_drafts = 0;
};

struct EngineOptions {
    std::filesystem::path model_dir;
    int device                         = 0;
    std::uint32_t max_context          = 1048576;
    std::uint32_t max_pending_requests = 8;
    std::uint32_t pending_timeout_ms   = 30000;
    std::uint32_t prefill_chunk        = 2048;
    KvCacheStorage kv_cache            = KvCacheStorage::Fp8;
    SpeculativeOptions speculative;
    std::filesystem::path mtp_overlay;  // optional fine-tuned MTP safetensors overlay (CHONKENGINE_MTP_OVERLAY)
    bool use_cuda_graph = true;
    int read_threads    = 8;  // parallel safetensors loader threads

    // Weight precision controls:
    //   Default (best speed+quality): MXFP4 routed experts + OCP MXFP8 for scaled dense, GDP, and
    //   lm_head (0.00% task drop vs BF16 ref, +0.0010 Mean KL, +60% faster B=1 / +52% faster B=8).
    //   Pass --bf16-gdp / --bf16-lm-head to keep unscaled GDP / lm_head in checkpoint-native BF16,
    //   or --dense bf16 to keep ALL dense weights in BF16.
    bool fp8_gdp     = true;
    bool fp8_lm_head = true;
    bool dense_bf16  = false;

    std::uint32_t snapshots = 6;

    // Tensor-parallel (TP=2) dual-Spark configuration.
    int tp_size                = 1;  // 1 or 2
    int tp_rank                = 0;  // 0 or 1
    std::string tp_master_addr = "192.168.100.10";
    int tp_master_port         = 29550;
    std::string tp_rail_a      = "rocep1s0f0";
    std::string tp_rail_b      = "roceP2p1s0f0";
    int tp_gid_index           = -1;  // -1 = auto-detect IPv4 RoCEv2 GID

    // Continuous batching, paged KV cache, and GDP state checkpointing.
    std::uint32_t max_running_requests = 32;
    std::uint32_t checkpoint_interval  = 4096;
    // 0 = auto-size from free memory leaving headroom.
    std::uint32_t kv_cache_pages       = 0;
    // 0 = auto-size.
    std::uint32_t gdp_checkpoint_slots = 0;
    bool enable_vision                 = true;  // load Pixtral 30-layer ViT encoder when present

    // Default seed for requests that do not set SamplingOverrides::seed. Unset = random per request.
    std::optional<std::uint64_t> seed;
};

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

struct SamplingPreset {
    float temperature       = 1.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.005F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// Mistral 5 Nano recommended defaults (model card: temperature=1.0, top_p=1.0, min_p=0.005).
inline constexpr ModelSamplingDefaults kMistral5SamplingDefaults{
    SamplingPreset{1.0F, 0, 1.0F, 0.005F, 0.0F, 0.0F},
    SamplingPreset{1.0F, 0, 1.0F, 0.005F, 0.0F, 0.0F},
};

struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    std::optional<float> repetition_penalty;
    std::optional<std::uint64_t> seed;
};

struct ResolvedSamplingParameters {
    float temperature        = 1.0F;
    std::int32_t top_k       = 0;
    float top_p              = 1.0F;
    float min_p              = 0.005F;
    float presence_penalty   = 0.0F;
    float frequency_penalty  = 0.0F;
    std::uint64_t seed       = 0;
    float repetition_penalty = 1.0F;
    bool replay_seed         = false;
};

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    bool include_model_defaults = true;
    bool publish_stop_token     = false;
};

struct ThinkingControlOptions {
    std::optional<std::uint32_t> budget;
};

enum class ResponseFormatType : std::uint8_t {
    Text,
    JsonObject,
    JsonSchema,
};

struct ResponseFormat {
    ResponseFormatType type = ResponseFormatType::Text;
    std::string name;
    std::string schema_json;
    bool strict = true;

    [[nodiscard]] bool is_constrained() const noexcept {
        return type != ResponseFormatType::Text;
    }
};

struct ExecutionOptions {
    SamplingOverrides sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    ThinkingControlOptions thinking;
    ResponseFormat response_format;
};

// Constraints on the next target token. Empty means unconstrained.
struct TokenFilter {
    std::vector<TokenId> ids;
    bool exclude = false;
    bool operator==(const TokenFilter&) const = default;
    // No ids means no restriction.
    [[nodiscard]] bool allows(TokenId id) const {
        return ids.empty() || (std::find(ids.begin(), ids.end(), id) != ids.end()) != exclude;
    }
};

struct OutputOptions {
    bool raw                           = false;
    bool preserve_special_tokens       = false;
    bool require_tool_call             = false;
    // false: emitted tool-call tokens stay text and no tool call is returned (tool_choice "none").
    bool parse_tool_calls              = true;
    // false: stop after the first complete tool call (parallel_tool_calls=false).
    bool allow_parallel_tool_calls     = true;
    // true: suppress opening [THINK] token on step 0 (--no-thinking / enable_thinking=false / none|off).
    bool disallow_thinking             = false;
    // true: ban [TOOL_CALLS] token outside reasoning (tool_choice="none" with tools/history).
    bool disallow_tool_calls           = false;
    std::string forced_tool_name;
    // Non-empty restricts callable tools without mutating [AVAILABLE_TOOLS] (allowed_tools / forced tool).
    std::vector<std::string> allowed_tool_names;
    std::uint32_t tool_name_max_length = 128;
};

struct RequestOptions {
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct GeneratedToolCall {
    std::string name;
    std::string arguments_json;
};

enum class ToolCallParseFallbackReason : std::uint8_t {
    None,
    MalformedStructure,
    DuplicateParameter,
    InvalidToolName,
    UndeclaredTool,
    TrailingContent,
};

[[nodiscard]] inline constexpr const char*
tool_call_parse_fallback_reason_name(ToolCallParseFallbackReason reason) noexcept {
    switch (reason) {
    case ToolCallParseFallbackReason::None:
        return "none";
    case ToolCallParseFallbackReason::MalformedStructure:
        return "malformed_structure";
    case ToolCallParseFallbackReason::DuplicateParameter:
        return "duplicate_parameter";
    case ToolCallParseFallbackReason::InvalidToolName:
        return "invalid_tool_name";
    case ToolCallParseFallbackReason::UndeclaredTool:
        return "undeclared_tool";
    case ToolCallParseFallbackReason::TrailingContent:
        return "trailing_content";
    }
    return "malformed_structure";
}

struct ToolCallParseDiagnostics {
    bool marker_seen                            = false;
    std::uint32_t structured_call_count         = 0;
    std::uint32_t empty_arguments_omitted       = 0;
    std::uint32_t schema_mismatch_arguments     = 0;
    ToolCallParseFallbackReason fallback_reason = ToolCallParseFallbackReason::None;

    [[nodiscard]] friend constexpr bool
    operator==(const ToolCallParseDiagnostics&, const ToolCallParseDiagnostics&) noexcept = default;
};

enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

struct MessagePart {
    enum class Kind : std::uint8_t {
        Text,
        ImageUrl,
    };
    Kind kind = Kind::Text;
    std::string text;       // Kind::Text
    std::string image_url;  // Kind::ImageUrl ("data:image/...;base64,...")
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::string content;
    std::vector<MessagePart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

// Mistral 5 Nano accepts low, high (default), and max in [MODEL_SETTINGS].
enum class ReasoningEffort : std::uint8_t {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
};

[[nodiscard]] constexpr std::string_view reasoning_effort_name(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::None:
        return "off";
    case ReasoningEffort::Minimal:
        return "minimal";
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::Medium:
        return "medium";
    case ReasoningEffort::High:
        return "high";
    case ReasoningEffort::XHigh:
        return "xhigh";
    case ReasoningEffort::Max:
        return "max";
    }
    return {};
}

[[nodiscard]] constexpr std::optional<ReasoningEffort>
parse_reasoning_effort(std::string_view name) noexcept {
    if (name == "none" || name == "off") return ReasoningEffort::None;
    for (auto e : {ReasoningEffort::Minimal, ReasoningEffort::Low, ReasoningEffort::Medium,
                   ReasoningEffort::High, ReasoningEffort::XHigh, ReasoningEffort::Max}) {
        if (reasoning_effort_name(e) == name) {
            return e;
        }
    }
    return std::nullopt;
}

struct PromptOptions {
    std::optional<ReasoningEffort> reasoning_effort;
    // When true, reject OpenAI/agent reasoning_effort aliases (medium/minimal/xhigh/none/off) with 400.
    bool strict_reasoning_effort = false;
    // When false, omit historical assistant [THINK]...[/THINK] blocks before the final user turn.
    bool preserve_thinking       = true;
    // When true and the final message is an assistant message, omit trailing </s> for continuation.
    bool continue_final_message  = false;
    // Optional response_format passed into [MODEL_SETTINGS] (json_schema / json_object).
    ResponseFormat response_format;
    // One JSON object per tool (OpenAI {"type":"function","function":{...}} form).
    std::vector<std::string> tool_jsons;
};

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
};

enum class RequestErrorKind : std::uint8_t {
    InvalidRequest,
    ContextLengthExceeded,
    ThinkingBudgetCapacityInsufficient,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
};

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message)
        : std::invalid_argument(std::move(message)), kind_(kind) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

private:
    RequestErrorKind kind_;
};

struct PromptSummary {
    bool starts_in_reasoning    = false;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t image_tokens  = 0;
};

struct PromptPreparationStats {
    double seconds          = 0.0;
    double render_seconds   = 0.0;
    double tokenize_seconds = 0.0;
};

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
};

struct ToolCallDelta {
    std::uint32_t index = 0;
    std::string name;             // non-empty on opening delta for this call index
    std::string arguments_delta;  // incremental raw JSON fragment
};

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
    // Incremental tool-call deltas (carried on Content channel with empty text so existing
    // content accumulators and CLI sinks remain untouched).
    std::vector<ToolCallDelta> tool_call_deltas;
};

struct GenerationStart {
    PromptSummary prompt;
    std::uint32_t reused_prompt_tokens = 0;
};

struct PromptProgress {
    std::uint32_t total_prompt_tokens     = 0;
    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t processed_prompt_tokens = 0;
    std::uint64_t elapsed_ns              = 0;
};

struct GenerationTimingObservation {
    std::uint32_t generated_tokens      = 0;
    std::uint64_t prompt_elapsed_ns     = 0;
    std::uint64_t generation_elapsed_ns = 0;
};

class OutputSink {
public:
    virtual ~OutputSink()                                   = default;
    virtual void start(GenerationStart start)               = 0;
    virtual void progress(PromptProgress progress)          = 0;
    virtual void timing(GenerationTimingObservation timing) = 0;
    virtual void publish(OutputDelta delta)                 = 0;
};

enum class OutputConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

struct GenerationObservationOptions {
    bool phase_timings   = false;
    bool live_timings    = false;
    bool prompt_progress = false;
};

class CancellationView {
public:
    CancellationView() = default;
    explicit CancellationView(std::function<bool()> requested) : requested_(std::move(requested)) {}

    [[nodiscard]] bool requested() const { return requested_ && requested_(); }

private:
    std::function<bool()> requested_;
};

struct PreparationControl {
    std::chrono::steady_clock::time_point deadline;
    CancellationView cancellation;
};

struct GenerationTimings {
    double prepare_seconds         = 0.0;
    double first_token_seconds     = 0.0;
    double prefill_seconds         = 0.0;
    double decode_seconds          = 0.0;
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    double total_seconds           = 0.0;
};

// Why a sequence decoded one token without verifying a draft.
enum class PlainCause : std::uint8_t {
    Forced,      // the next token was forced and there was no room to verify past it
    Constraint,  // the output constraint rejected the first draft
    Width,       // checkpoint boundary, output limit, thinking budget or context end
    NoDraft,     // nothing was drafted in the round before
    Off,         // speculation is off for this batch or request
};
inline constexpr std::array<std::string_view, 5> kPlainCauseNames = {"forced", "constraint", "width",
                                                                     "no_draft", "off"};

struct SpeculativeStats {
    SpeculativeBackend backend     = SpeculativeBackend::None;
    std::uint64_t rounds           = 0;
    std::uint64_t mtp_rounds       = 0;
    std::uint64_t lookup_rounds    = 0;
    std::uint64_t drafted_tokens   = 0;
    std::uint64_t accepted_tokens  = 0;
    std::uint64_t mtp_drafted      = 0;
    std::uint64_t mtp_accepted     = 0;
    std::uint64_t lookup_drafted   = 0;
    std::uint64_t lookup_accepted  = 0;
    std::uint64_t plain_steps      = 0;
    std::vector<std::uint64_t> accepted_per_position;
};

struct ThinkingBudgetStats {
    std::optional<std::uint32_t> configured_budget;
    std::uint32_t model_thinking_tokens = 0;
    std::uint32_t injected_tokens       = 0;
    bool applied                        = false;
};

struct GenerationResult {
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    std::string content;
    std::string reasoning;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    std::uint32_t reasoning_tokens = 0;
    FinishReason finish_reason     = FinishReason::None;
    std::optional<std::string> matched_stop_string;
    std::uint32_t reused_prompt_tokens = 0;
    GenerationTimings timings;
    SpeculativeStats speculative;
    ThinkingBudgetStats thinking;
};

struct MemorySummary {
    int device                       = 0;
    std::uint32_t max_context        = 0;
    KvCacheStorage kv_cache          = KvCacheStorage::Fp8;
    std::size_t device_total_bytes   = 0;
    std::size_t device_free_at_start = 0;
    std::size_t dense_weight_bytes   = 0;
    std::size_t expert_weight_bytes  = 0;
    std::size_t vision_weight_bytes  = 0;
    std::size_t state_bytes          = 0;
    std::size_t workspace_bytes      = 0;
    std::size_t host_embed_bytes     = 0;
    std::size_t host_pinned_bytes    = 0;
    std::uint32_t snapshot_slots     = 0;
    std::uint32_t snapshot_occupied  = 0;
};

struct RuntimeStats {
    std::uint64_t requests                = 0;
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t reused_prompt_tokens    = 0;
    std::uint64_t committed_decode_tokens = 0;
    std::uint64_t decode_steps            = 0;
    double prefill_seconds                = 0.0;
    double decode_seconds                 = 0.0;
    double spec_verify_seconds            = 0.0;
    double spec_draft_seconds             = 0.0;
    std::uint64_t mtp_rounds                 = 0;
    std::uint64_t mtp_drafted_tokens         = 0;
    std::uint64_t mtp_accepted_tokens        = 0;
    std::uint64_t mtp_discarded_drafts       = 0;
    std::array<std::uint64_t, 6> spec_batch_depth_steps{};  // decode steps by chosen batch depth 0..5
    std::uint32_t spec_last_batch_depth      = 0;
    std::uint64_t lookup_rounds              = 0;
    std::uint64_t lookup_drafted_tokens      = 0;
    std::uint64_t lookup_accepted_tokens     = 0;
    std::uint64_t forced_draft_rounds        = 0;  // rounds that verified past forced tokens
    std::uint64_t forced_draft_tokens        = 0;
    std::array<std::uint64_t, kPlainCauseNames.size()> plain_rounds{};  // by PlainCause
    double accepted_tokens_per_round_mtp     = 0.0;
    double accepted_tokens_per_round_lookup  = 0.0;
    std::uint64_t snapshot_restores      = 0;
    std::uint32_t waiting_requests       = 0;
    bool active_request                  = false;
    std::uint32_t running_requests       = 0;
    std::uint32_t max_running_requests   = 1;
    std::uint64_t used_kv_tokens         = 0;
    std::uint64_t max_kv_tokens          = 0;
    std::uint64_t evicted_tokens_total   = 0;
    std::uint64_t used_gdp_slots           = 0;
    std::uint64_t max_gdp_slots            = 0;
    double kv_cache_memory_gb              = 0.0;
    double gdp_cache_memory_gb             = 0.0;
    std::uint64_t prefill_chunks_total     = 0;
    std::uint64_t max_active_context_tokens = 0;
    double cache_hit_rate                  = 0.0;
    std::uint64_t preemptions_total      = 0;
    std::uint64_t cancelled_requests     = 0;
    std::uint64_t total_prompt_tokens    = 0;
};

class StartupError final : public std::runtime_error {
public:
    explicit StartupError(std::string message, int exit_code = 2)
        : std::runtime_error(std::move(message)), exit_code_(exit_code) {}

    [[nodiscard]] int exit_code() const noexcept { return exit_code_; }

private:
    int exit_code_;
};

struct LoadSummary {
    std::string architecture;
    std::string model_name;
    std::filesystem::path model_dir;
    double load_seconds                = 0.0;
    std::uint64_t bytes_read           = 0;
    std::uint64_t host_to_device_bytes = 0;
};

}  // namespace chonkengine
