// Text frontend facade for Mistral 5 Nano (Tekken v15 tokenizer + Mistral v15 chat protocol +
// Pixtral image processor + streaming reasoning/tool/structured-output sessions).
#pragma once

#include "text/image_memory.h"
#include "text/image_processor.h"
#include "text/output_session.h"
#include "text/structured_output.h"

#include <chonkengine/types.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace chonkengine::text {

class Tokenizer;
struct ToolCallOutputContract;

// Forced close when a thinking budget is reached in Mistral 5 Nano.
inline constexpr std::string_view kThinkingControl =
    "\n\nConsidering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.[/THINK]";

inline constexpr std::string_view kThinkingCloseCompact = "[/THINK]";

struct FrontendOptions {
    std::uint32_t max_context = 1048576;
};

struct PreparedImage {
    ProcessedImage image;
    std::int32_t token_offset = 0;  // start offset of image placeholder run in token_ids
    std::int32_t token_count  = 0;  // number of [IMG] tokens (token_rows * token_cols)
};

// Fully prepared prompt text (engine-independent).
struct PreparedText {
    // Declared first so its charge outlives all image storage during unwinding.
    ImageMemory image_memory;
    std::string rendered;  // empty for prepare_tokens()
    std::vector<TokenId> token_ids;
    std::vector<PreparedImage> images;
    std::uint32_t image_tokens = 0;  // total [IMG] tokens across all images
    bool starts_in_reasoning   = false;
    // Present iff the request declared tools; drives the streaming tool-call decoder unless
    // OutputOptions::parse_tool_calls is false.
    std::shared_ptr<const ToolCallOutputContract> tool_call_output;
    bool allow_prefix_reuse = true;
    PromptPreparationStats stats;

    [[nodiscard]] std::span<const PreparedImage> image_sources() const noexcept {
        return images.empty() ? replay_ : images;
    }
    [[nodiscard]] bool has_vision() const noexcept { return !image_sources().empty(); }
    void release_patches() noexcept;
    void release_images() noexcept;

private:
    std::vector<PreparedImage> replay_;
};

class Frontend {
public:
    // Loads tekken.json directly from `model_dir` (or explicit path to tekken.json).
    static Frontend load(const std::filesystem::path& model_dir, FrontendOptions options = {});

    Frontend(const Frontend&);
    Frontend& operator=(const Frontend&);
    Frontend(Frontend&&) noexcept;
    Frontend& operator=(Frontend&&) noexcept;
    ~Frontend();

    [[nodiscard]] PreparedText prepare(PromptInput input,
                                       const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] std::string render(const PromptInput& input,
                                     const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedText prepare_tokens(std::vector<TokenId> token_ids,
                                              bool allow_prefix_reuse = true) const;
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] std::string decode(std::span<const TokenId> ids,
                                     bool skip_special_tokens = false) const;

    [[nodiscard]] OutputSession
    make_output_session(const PreparedText& prompt, const StopPolicy& caller_stop,
                        const OutputOptions& output            = {},
                        const ThinkingControlOptions& thinking = {}) const;

    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept;
    [[nodiscard]] ResolvedSamplingParameters resolve_sampling(const SamplingOverrides& overrides,
                                                              bool thinking,
                                                              std::uint64_t default_seed) const;
    [[nodiscard]] const Tokenizer& tokenizer() const noexcept;
    [[nodiscard]] std::shared_ptr<const Tokenizer> shared_tokenizer() const noexcept;
    [[nodiscard]] std::shared_ptr<const VocabIndex> vocab_index() const noexcept;
    [[nodiscard]] StructuredOutputMatcher
    make_structured_matcher(const ResponseFormat& format, bool starts_in_reasoning,
                            const OutputOptions& output) const;
    [[nodiscard]] std::span<const TokenId> thinking_control_tokens() const noexcept;
    [[nodiscard]] std::span<const TokenId> thinking_close_compact_tokens() const noexcept;

private:
    class Impl;
    explicit Frontend(std::shared_ptr<const Impl> impl) noexcept;
    std::shared_ptr<const Impl> impl_;
};

}  // namespace chonkengine::text
