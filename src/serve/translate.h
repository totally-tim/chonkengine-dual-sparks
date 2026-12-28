// Modified for chonkengine from cinference:src/serve/translate.h @ 383e5db. See NOTICE.
// chonkengine changes: no media acquisition; prefix reuse is always requested (snapshot reuse).
#pragma once

// Adapter between the wire-independent protocol request and the public engine API.

#include "chonkengine/types.h"
#include "serve/request.h"
#include "serve/serve_options.h"

namespace chonkengine::serve {

struct ResolvedPromptSemantics {
    std::optional<bool> enable_thinking;
    std::optional<chonkengine::ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    bool strict_reasoning_effort = false;
    bool disallow_thinking       = false;
    std::string chat_template_kwargs_json;
};

ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& req,
                                                 const ServeOptions& server);

chonkengine::PromptInput to_prompt_input(const GenerationRequest& req,
                                    const ResolvedPromptSemantics& semantics);
chonkengine::PromptInput to_prompt_input(GenerationRequest&& req,
                                    const ResolvedPromptSemantics& semantics);

// Public request options (output budget, thinking, stop policy, sampler). The sampler is
// resolved from the request's SamplingParams over the server overrides; --greedy forces exact
// argmax. An omitted seed becomes a fresh random seed per request.
chonkengine::RequestOptions to_request_options(const GenerationRequest& req, const ServeOptions& server,
                                          const ResolvedPromptSemantics& semantics);

} // namespace chonkengine::serve
