// Text frontend facade for Mistral 5 Nano (Tekken v15 + Mistral v15 wire protocol + Pixtral).
#include "text/frontend.h"

#include "core/model_dims.h"
#include "text/chat_template.h"
#include "text/image_processor.h"
#include "text/reasoning.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"
#include "text/unicode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace chonkengine::text {
namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void throw_context_length_exceeded(std::size_t tokens, std::uint32_t max_context) {
    throw RequestError(RequestErrorKind::ContextLengthExceeded,
                       "prompt of " + std::to_string(tokens) + " tokens exceeds max_context " +
                           std::to_string(max_context));
}

StopPolicy merge_stop_policy(const Tokenizer& tokenizer, const StopPolicy& caller) {
    StopPolicy result;
    result.include_model_defaults = caller.include_model_defaults;
    result.publish_stop_token     = caller.publish_stop_token;
    const auto append_token       = [&](TokenId token) {
        if (!tokenizer.is_valid_token(token)) {
            throw std::invalid_argument("stop token id is outside the vocabulary: " +
                                        std::to_string(token));
        }
        if (std::find(result.token_ids.begin(), result.token_ids.end(), token) ==
            result.token_ids.end()) {
            result.token_ids.push_back(token);
        }
    };
    if (caller.include_model_defaults) {
        for (const int token : tokenizer.default_stop_token_ids()) { append_token(token); }
    }
    for (const TokenId token : caller.token_ids) { append_token(token); }

    result.strings.reserve(caller.strings.size());
    for (const StopString& stop : caller.strings) {
        if (stop.text.empty()) throw std::invalid_argument("stop string must not be empty");
        (void)unicode_internal::utf8_codepoints(stop.text, "stop string");
        const auto duplicate = std::find_if(
            result.strings.begin(), result.strings.end(), [&](const StopString& existing) {
                return existing.text == stop.text && existing.channel == stop.channel &&
                       existing.include_in_output == stop.include_in_output;
            });
        if (duplicate == result.strings.end()) result.strings.push_back(stop);
    }
    return result;
}

void validate_sampling(const ResolvedSamplingParameters& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        throw std::invalid_argument("sampling parameters must be finite");
    }
    if (sampling.temperature < 0.0F || sampling.temperature > 2.0F)
        throw std::invalid_argument("temperature must be in [0,2]");
    if (sampling.top_k < 0) throw std::invalid_argument("top_k must be non-negative");
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F)
        throw std::invalid_argument("top_p must be in [0,1]");
    if (sampling.min_p < 0.0F || sampling.min_p > 1.0F)
        throw std::invalid_argument("min_p must be in [0,1]");
    if (!std::isfinite(sampling.repetition_penalty) || sampling.repetition_penalty <= 0.0F)
        throw std::invalid_argument("repetition_penalty must be finite and positive");
    if (sampling.presence_penalty < -2.0F || sampling.presence_penalty > 2.0F)
        throw std::invalid_argument("presence_penalty must be in [-2,2]");
    if (sampling.frequency_penalty < -2.0F || sampling.frequency_penalty > 2.0F)
        throw std::invalid_argument("frequency_penalty must be in [-2,2]");
}

std::filesystem::path resolve_tekken_path(const std::filesystem::path& path) {
    if (std::filesystem::is_regular_file(path)) return path;
    const auto p = path / "tekken.json";
    if (std::filesystem::exists(p)) return p;
    throw std::invalid_argument("tekken.json not found in " + path.string());
}

}  // namespace

class Frontend::Impl {
public:
    Impl(const std::filesystem::path& model_dir, FrontendOptions options)
        : max_context(options.max_context) {
        if (max_context == 0) throw std::invalid_argument("frontend max_context must be nonzero");
        tokenizer = std::make_shared<const Tokenizer>(
            Tokenizer::from_file(resolve_tekken_path(model_dir)));

        if (tokenizer->default_stop_token_ids().empty()) {
            throw std::invalid_argument("tekken.json has no EOS token");
        }
        for (const int token : tokenizer->default_stop_token_ids()) {
            defaults.token_ids.push_back(token);
        }

        // Encode forced thinking-close sequences using parse_added_tokens=true so [/THINK] -> ID 35.
        std::vector<TokenId> ctrl =
            tokenizer->encode(kThinkingControl, EncodeOptions{.parse_added_tokens = true});
        if (ctrl.empty() || ctrl.back() != dims::kTokEndThink) {
            ctrl.push_back(dims::kTokEndThink);
        }
        thinking_control = std::make_shared<const std::vector<TokenId>>(std::move(ctrl));

        thinking_close_compact =
            std::make_shared<const std::vector<TokenId>>(std::vector<TokenId>{dims::kTokEndThink});

        vocab_index = VocabIndex::build(tokenizer, defaults.token_ids);
    }

    std::shared_ptr<const Tokenizer> tokenizer;
    std::shared_ptr<const VocabIndex> vocab_index;
    StopPolicy defaults;
    ModelSamplingDefaults sampling = kMistral5SamplingDefaults;
    std::shared_ptr<const std::vector<TokenId>> thinking_control;
    std::shared_ptr<const std::vector<TokenId>> thinking_close_compact;
    std::uint32_t max_context = 0;
};

Frontend Frontend::load(const std::filesystem::path& model_dir, FrontendOptions options) {
    return Frontend(std::make_shared<const Impl>(model_dir, std::move(options)));
}

Frontend::Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}
Frontend::Frontend(const Frontend&)                = default;
Frontend& Frontend::operator=(const Frontend&)     = default;
Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;

void PreparedText::release_patches() noexcept {
    if (images.empty()) return;
    std::size_t retained = 0;
    for (auto& pi : images) {
        std::vector<uint16_t>().swap(pi.image.patches_bf16);
        retained += pi.image.resized_rgb.capacity();
    }
    replay_.swap(images);
    image_memory.shrink(retained);
}

void PreparedText::release_images() noexcept {
    std::vector<PreparedImage>().swap(images);
    std::vector<PreparedImage>().swap(replay_);
    image_memory.shrink(0);
}

PreparedText Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    check_preparation_control(control, "prompt preparation");
    const auto start = Clock::now();

    PreparedText result;
    result.tool_call_output = build_tool_call_output_contract(input.options.tool_jsons,
                                                              !input.options.tool_jsons.empty());

    // Reserve image preparation budget if any image parts are present.
    bool any_image = false;
    for (const auto& msg : input.messages) {
        for (const auto& p : msg.parts) {
            if (p.kind == MessagePart::Kind::ImageUrl) {
                any_image = true;
                break;
            }
        }
        if (any_image) break;
    }
    if (any_image) result.image_memory.acquire(ImageMemory::kPreparation);

    const ChatEncodeOptions encode_opts{
        .reasoning_effort        = input.options.reasoning_effort,
        .strict_reasoning_effort = input.options.strict_reasoning_effort,
        .preserve_thinking       = input.options.preserve_thinking,
        .continue_final_message  = input.options.continue_final_message,
        .response_format         = input.options.response_format,
        .tool_jsons              = input.options.tool_jsons,
    };
    EncodedChat encoded = encode_mistral_v15_chat(*impl_->tokenizer, input.messages, encode_opts, control);
    const auto encoded_at = Clock::now();

    if (encoded.token_ids.size() > impl_->max_context) {
        throw_context_length_exceeded(encoded.token_ids.size(), impl_->max_context);
    }

    result.token_ids           = std::move(encoded.token_ids);
    result.image_tokens        = encoded.image_tokens;
    result.starts_in_reasoning = encoded.starts_in_reasoning;
    result.images.reserve(encoded.images.size());
    std::size_t image_bytes = 0;
    for (auto& placement : encoded.images) {
        image_bytes += placement.image.patches_bf16.capacity() * sizeof(uint16_t) +
                       placement.image.resized_rgb.capacity();
        result.images.push_back(PreparedImage{
            .image        = std::move(placement.image),
            .token_offset = placement.token_offset,
            .token_count  = placement.token_count,
        });
    }
    if (any_image) result.image_memory.shrink(image_bytes);

    const auto finish             = Clock::now();
    result.stats.render_seconds   = std::chrono::duration<double>(encoded_at - start).count();
    result.stats.tokenize_seconds = std::chrono::duration<double>(finish - encoded_at).count();
    result.stats.seconds          = std::chrono::duration<double>(finish - start).count();
    return result;
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    const PreparedText prepared = prepare(std::move(input), control);
    return static_cast<std::uint32_t>(prepared.token_ids.size());
}

std::string Frontend::render(const PromptInput& input, const PreparationControl& control) const {
    const ChatEncodeOptions encode_opts{
        .reasoning_effort        = input.options.reasoning_effort,
        .strict_reasoning_effort = input.options.strict_reasoning_effort,
        .preserve_thinking       = input.options.preserve_thinking,
        .continue_final_message  = input.options.continue_final_message,
        .response_format         = input.options.response_format,
        .tool_jsons              = input.options.tool_jsons,
    };
    const EncodedChat encoded =
        encode_mistral_v15_chat(*impl_->tokenizer, input.messages, encode_opts, control);
    return impl_->tokenizer->decode(encoded.token_ids, DecodeOptions{.skip_special_tokens = false});
}

PreparedText Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    if (token_ids.empty()) throw std::invalid_argument("prepare_tokens: token_ids must not be empty");
    if (token_ids.size() > impl_->max_context) {
        throw_context_length_exceeded(token_ids.size(), impl_->max_context);
    }
    for (const TokenId id : token_ids) {
        if (!impl_->tokenizer->is_valid_token(id)) {
            throw std::invalid_argument("prepare_tokens: invalid token id " + std::to_string(id));
        }
    }
    PreparedText result;
    result.token_ids          = std::move(token_ids);
    result.allow_prefix_reuse = allow_prefix_reuse;
    return result;
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    return impl_->tokenizer->encode(text, EncodeOptions{.parse_added_tokens = false});
}

std::string Frontend::decode(std::span<const TokenId> ids, bool skip_special_tokens) const {
    return impl_->tokenizer->decode(ids, DecodeOptions{.skip_special_tokens = skip_special_tokens});
}

OutputSession Frontend::make_output_session(const PreparedText& prompt, const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking) const {
    return OutputSession(impl_->tokenizer, merge_stop_policy(*impl_->tokenizer, caller_stop),
                         output, prompt.starts_in_reasoning, thinking, impl_->thinking_control,
                         prompt.tool_call_output);
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }
const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept { return impl_->sampling; }

ResolvedSamplingParameters Frontend::resolve_sampling(const SamplingOverrides& overrides,
                                                      bool thinking,
                                                      std::uint64_t default_seed) const {
    const SamplingPreset& preset =
        impl_->sampling.for_mode(thinking ? SamplingMode::Thinking : SamplingMode::NonThinking);
    ResolvedSamplingParameters out;
    out.temperature        = overrides.temperature.value_or(preset.temperature);
    out.top_k              = overrides.top_k.value_or(preset.top_k);
    out.top_p              = overrides.top_p.value_or(preset.top_p);
    out.min_p              = overrides.min_p.value_or(preset.min_p);
    out.presence_penalty   = overrides.presence_penalty.value_or(preset.presence_penalty);
    out.frequency_penalty  = overrides.frequency_penalty.value_or(preset.frequency_penalty);
    out.repetition_penalty = overrides.repetition_penalty.value_or(1.0F);
    out.seed               = overrides.seed.value_or(default_seed);
    out.replay_seed        = overrides.seed.has_value();
    validate_sampling(out);
    return out;
}

const Tokenizer& Frontend::tokenizer() const noexcept { return *impl_->tokenizer; }
std::shared_ptr<const Tokenizer> Frontend::shared_tokenizer() const noexcept {
    return impl_->tokenizer;
}
std::shared_ptr<const VocabIndex> Frontend::vocab_index() const noexcept {
    return impl_->vocab_index;
}

StructuredOutputMatcher Frontend::make_structured_matcher(const ResponseFormat& format,
                                                          bool starts_in_reasoning,
                                                          const OutputOptions& output) const {
    validate_output_constraints(output.require_tool_call, format);
    if (!format.is_constrained()) return StructuredOutputMatcher{};
    auto schema = CompiledSchema::from_response_format(format);
    return StructuredOutputMatcher(impl_->vocab_index, std::move(schema), starts_in_reasoning,
                                   preserve_specials(output), output.disallow_thinking);
}

std::span<const TokenId> Frontend::thinking_control_tokens() const noexcept {
    return *impl_->thinking_control;
}
std::span<const TokenId> Frontend::thinking_close_compact_tokens() const noexcept {
    return *impl_->thinking_close_compact;
}

}  // namespace chonkengine::text
