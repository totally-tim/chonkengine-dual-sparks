// Constrained speculation against one-token decoding and seeded determinism regression tests.
// Runs unconditionally via a self-contained synthetic Tekken v15 tokenizer (matching Mistral 5 Nano
// special token IDs and byte tokens 1000..1255), and also exercises a real model tekken.json when
// CHONKENGINE_TEST_TEKKEN=/path/to/tekken.json is set.
#include "core/model_dims.h"
#include "engine/constrained_round.h"
#include "text/frontend.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace chonkengine;
using namespace chonkengine::text;

#define CHECK(cond)                                                         \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

namespace {

constexpr std::size_t kWords = (dims::kVocab + 31u) / 32u;
using Mask = std::vector<std::uint32_t>;

bool allowed(const Mask& m, TokenId t) { return m.empty() || ((m[t >> 5] >> (t & 31)) & 1u); }

std::uint64_t mix(std::uint64_t h, std::uint64_t v) {
    h = (h ^ v) * 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 29);
}

// Matches sampling_splitmix64 / sampling_uniform in src/kernels/head/sampling_device.cuh.
std::uint64_t sampling_splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

float sampling_uniform(std::uint64_t seed, int position, int purpose, std::uint32_t sub) {
    std::uint64_t key = seed;
    key               = sampling_splitmix64(
        key ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(position)) *
               0xD1B54A32D192ED03ull));
    key = sampling_splitmix64(
        key ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(purpose)) << 21) ^
        (static_cast<std::uint64_t>(sub) * 0x2545F4914F6CDD1Dull));
    const std::uint32_t bits = static_cast<std::uint32_t>(key >> 40);
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

std::string base64_encode_bytes(std::span<const std::uint8_t> data) {
    static constexpr char kTbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2u) / 3u) * 4u);
    for (std::size_t i = 0; i < data.size(); i += 3u) {
        const std::uint32_t b0 = data[i];
        const std::uint32_t b1 = i + 1u < data.size() ? data[i + 1u] : 0u;
        const std::uint32_t b2 = i + 2u < data.size() ? data[i + 2u] : 0u;
        const std::uint32_t v  = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTbl[(v >> 18) & 0x3Fu]);
        out.push_back(kTbl[(v >> 12) & 0x3Fu]);
        out.push_back(i + 1u < data.size() ? kTbl[(v >> 6) & 0x3Fu] : '=');
        out.push_back(i + 2u < data.size() ? kTbl[v & 0x3Fu] : '=');
    }
    return out;
}

std::filesystem::path write_synthetic_tekken_json() {
    using Json    = nlohmann::json;
    Json specials = Json::array({
        {{"rank", dims::kTokUnk}, {"token_str", "<unk>"}, {"is_control", true}},
        {{"rank", dims::kTokBos}, {"token_str", "<s>"}, {"is_control", true}},
        {{"rank", dims::kTokEos}, {"token_str", "</s>"}, {"is_control", true}},
        {{"rank", dims::kTokBeginInst}, {"token_str", "[INST]"}, {"is_control", true}},
        {{"rank", dims::kTokEndInst}, {"token_str", "[/INST]"}, {"is_control", true}},
        {{"rank", dims::kTokBeginTools}, {"token_str", "[AVAILABLE_TOOLS]"}, {"is_control", true}},
        {{"rank", dims::kTokEndTools}, {"token_str", "[/AVAILABLE_TOOLS]"}, {"is_control", true}},
        {{"rank", dims::kTokBeginToolResults}, {"token_str", "[TOOL_RESULTS]"}, {"is_control", true}},
        {{"rank", dims::kTokEndToolResults}, {"token_str", "[/TOOL_RESULTS]"}, {"is_control", true}},
        {{"rank", dims::kTokToolCalls}, {"token_str", "[TOOL_CALLS]"}, {"is_control", true}},
        {{"rank", dims::kTokImg}, {"token_str", "[IMG]"}, {"is_control", true}},
        {{"rank", dims::kTokPad}, {"token_str", "<pad>"}, {"is_control", true}},
        {{"rank", dims::kTokImgBreak}, {"token_str", "[IMG_BREAK]"}, {"is_control", true}},
        {{"rank", dims::kTokImgEnd}, {"token_str", "[IMG_END]"}, {"is_control", true}},
        {{"rank", dims::kTokBeginSystem}, {"token_str", "[SYSTEM_PROMPT]"}, {"is_control", true}},
        {{"rank", dims::kTokEndSystem}, {"token_str", "[/SYSTEM_PROMPT]"}, {"is_control", true}},
        {{"rank", dims::kTokArgs}, {"token_str", "[ARGS]"}, {"is_control", true}},
        {{"rank", dims::kTokCallId}, {"token_str", "[CALL_ID]"}, {"is_control", true}},
        {{"rank", dims::kTokBeginThink}, {"token_str", "[THINK]"}, {"is_control", true}},
        {{"rank", dims::kTokEndThink}, {"token_str", "[/THINK]"}, {"is_control", true}},
        {{"rank", dims::kTokBeginModelSettings}, {"token_str", "[MODEL_SETTINGS]"}, {"is_control", true}},
        {{"rank", dims::kTokEndModelSettings}, {"token_str", "[/MODEL_SETTINGS]"}, {"is_control", true}},
    });
    Json vocab = Json::array();
    for (int b = 0; b < 256; ++b) {
        const std::uint8_t byte = static_cast<std::uint8_t>(b);
        vocab.push_back({{"rank", b}, {"token_bytes", base64_encode_bytes({&byte, 1})}});
    }
    Json root = {
        {"config",
         {{"default_vocab_size", 1256}, {"default_num_special_tokens", 1000}}},
        {"special_tokens", std::move(specials)},
        {"vocab", std::move(vocab)},
        {"model_settings_builder",
         {{"reasoning_effort",
           {{"default", "high"}, {"values", Json::array({"low", "high", "max"})}}}}},
    };
    const auto stamp = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const auto path = std::filesystem::temp_directory_path() /
                      ("chonkengine_constrained_round_tekken_" + std::to_string(stamp) + ".json");
    std::ofstream out(path, std::ios::binary);
    out << root.dump();
    CHECK(out.good());
    return path;
}

struct Case {
    std::string name;
    ResponseFormat format;
    OutputOptions output;
    StopPolicy stop;
    ThinkingControlOptions thinking;
    std::vector<TokenId> script;  // what the model wants to say
    std::uint32_t limit = 240;
    std::uint64_t seed  = 0;  // nonzero: the draw also depends on the position
};

struct Request {
    OutputSession session;
    StructuredOutputMatcher matcher;
    std::size_t cursor = 0;
    std::vector<TokenId> out;
    std::string reasoning, content;
    std::vector<GeneratedToolCall> tool_calls;
    FinishReason finish         = FinishReason::None;
    std::size_t speculated_rounds = 0;

    engine::ConstraintState state() const { return {session, matcher, cursor}; }
};

class Harness {
public:
    Harness(const Frontend& f, const PreparedText& p) : frontend(f), prompt(p) {}

    Request start(const Case& c) const {
        Request r{frontend.make_output_session(prompt, c.stop, c.output, c.thinking), {}};
        if (c.format.is_constrained()) {
            r.matcher = frontend.make_structured_matcher(c.format, false, c.output);
        }
        return r;
    }

    // The model follows its script while the output matches it. Off script, or when the script's
    // token is masked, it takes a pseudo-random allowed token, with a pull towards short output.
    TokenId model(const Case& c, const std::vector<TokenId>& prefix, const Mask& mask,
                  const TokenFilter& filter) const {
        const auto ok = [&](TokenId t) { return allowed(mask, t) && filter.allows(t); };
        const auto n = prefix.size();
        if (n < c.script.size() && std::equal(prefix.begin(), prefix.end(), c.script.begin()) &&
            ok(c.script[n])) {
            return c.script[n];
        }
        // Rejoin the script by position, so that a deviation does not end in noise.
        if (n < c.script.size() && ok(c.script[n])) return c.script[n];
        std::uint64_t h = c.seed ? mix(c.seed, n) : 1;
        for (const TokenId t : prefix) h = mix(h, static_cast<std::uint64_t>(t));
        for (const TokenId t : {dims::kTokEos, dims::kTokEndThink, TokenId{1034}, TokenId{1125}}) {
            if (h % 3 != 0 && ok(t)) return t;
        }
        TokenId best = -1;
        std::uint64_t score = 0;
        for (std::size_t w = 0; w < kWords; ++w) {
            if (!mask.empty() && mask[w] == 0) continue;
            for (int i = 0; i < 32; ++i) {
                const auto t = static_cast<TokenId>(w * 32 + i);
                if (!ok(t) || !frontend.tokenizer().is_valid_token(t)) continue;
                const auto s = mix(h, static_cast<std::uint64_t>(t));
                if (best < 0 || s > score) best = t, score = s;
            }
        }
        CHECK(best >= 0);
        return best;
    }

    void commit(const Case& c, Request& r, const std::vector<TokenId>& tokens) const {
        const auto remaining = c.limit - static_cast<std::uint32_t>(r.out.size());
        const bool in_control = !r.session.pending_control_tokens().empty();
        PublishedOutput pub;
        const auto d = engine::publish_round(r.session, r.cursor, tokens, remaining,
                                             FinishReason::OutputLimit, pub);
        for (std::uint32_t i = 0; i < d.accepted_tokens; ++i) {
            r.out.push_back(tokens[i]);
            if (r.matcher.valid()) CHECK(r.matcher.advance_token(tokens[i]));
        }
        for (const auto& x : pub) (x.channel == OutputChannel::Reasoning ? r.reasoning : r.content) += x.text;
        r.finish = d.finish_reason;
        if (!in_control && d.continuation == ContinuationAction::ApplyTargetControl &&
            r.session.pending_control_tokens().size() >= remaining - d.accepted_tokens) {
            r.finish = FinishReason::OutputLimit;
        }
    }

    // One token per step, with the masks spelled out here instead of through constrain_round().
    Request plain(const Case& c) const {
        Request r = start(c);
        while (r.finish == FinishReason::None) {
            TokenId next = -1;
            const auto control = r.session.pending_control_tokens();
            if (!control.empty()) {
                next = control[r.cursor];
            } else if (r.matcher.valid()) {
                const auto forced = r.matcher.compute_forced_tokens(1);
                if (!forced.empty()) next = forced.front();
            }
            if (next < 0) {
                Mask mask;
                if (r.matcher.valid() && r.matcher.needs_token_mask()) {
                    mask.resize(kWords);
                    r.matcher.fill_token_mask(mask.data(), mask.size());
                }
                next = model(c, r.out, mask, r.session.next_token_filter());
            }
            commit(c, r, {next});
        }
        r.tool_calls = r.session.take_tool_calls();
        return r;
    }

    // Rounds as the engine plans them, with drafts that are right with probability `quality`.
    Request rounds(const Case& c, const Request& want, int width, double quality, unsigned seed) {
        Request r = start(c);
        std::mt19937 rng(seed);
        ResolvedSamplingParameters sampling;
        sampling.temperature = 0.0f;
        while (r.finish == FinishReason::None) {
            ++steps;
            const auto left    = c.limit - static_cast<std::uint32_t>(r.out.size());
            const auto state   = r.state();
            const auto control = state.control();
            const auto budget  = control.empty() ? r.session.model_token_budget_remaining(left) : left;
            const int w        = 1 + static_cast<int>(rng() % static_cast<unsigned>(width));
            const auto fits    = static_cast<std::size_t>(std::clamp<int>(w - 1, 0, static_cast<int>(budget) - 1));

            const auto run = engine::forced_run(state, fits + 1);
            std::vector<TokenId> drafts;
            std::size_t forced = 0;
            if (!run.empty()) {
                forced = control.empty() ? std::min(run.size(), fits) : run.size() - 1;
                if (forced == 0 || run.front() == dims::kTokEos) {
                    commit(c, r, {run.front()});
                    continue;
                }
                drafts.assign(run.begin(), run.begin() + static_cast<std::ptrdiff_t>(forced));
            }
            if (control.empty()) {
                while (drafts.size() < fits) {
                    const auto at    = r.out.size() + drafts.size();
                    const bool right = std::uniform_real_distribution<>(0, 1)(rng) < quality;
                    const auto vocab_span =
                        static_cast<unsigned>(std::max<std::size_t>(1, frontend.tokenizer().vocab_size() - 1000));
                    drafts.push_back(right && at < want.out.size() ? want.out[at]
                                     : rng() % 4 == 0              ? dims::kTokEndThink
                                     : rng() % 4 == 0              ? dims::kTokEos
                                                                   : static_cast<TokenId>(1000 + rng() % vocab_span));
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            const auto plan = engine::constrain_round(state, drafts, forced, sampling);
            seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            columns += plan.drafts + 1;
            CHECK(plan.drafts >= forced && plan.drafts <= drafts.size());
            CHECK(plan.filter.ids.size() <= engine::kInlineFilterIds);

            // The kernel's greedy rule: keep drafts while each equals the masked argmax.
            std::vector<TokenId> prefix = r.out, tokens;
            for (std::size_t col = 0;; ++col) {
                TokenId t;
                if (col < forced) {
                    t = drafts[col];
                } else {
                    t = model(c, prefix, col < plan.masks.size() ? plan.masks[col] : Mask{}, plan.filter);
                }
                tokens.push_back(t);
                prefix.push_back(t);
                if (t == dims::kTokEos || col == plan.drafts || t != drafts[col]) break;
            }
            commit(c, r, tokens);
        }
        r.tool_calls = r.session.take_tool_calls();
        return r;
    }

    // Simulates engine.cpp's decode loop under CHONKENGINE_CONSTRAINED_SPEC=1 with seeded
    // stochastic or greedy sampling and realistic adversarial multi-run perturbations:
    //   - varying SpecPolicy verify widths across runs (W in {2, 4, 6, 8})
    //   - varying global rt_.next_seq() draft proposals across runs
    //   - cross-request corpus proposals injected from prior runs
    //   - tiny width/head-dependent FP rounding jitter when a round verifies >1 token
    //     (modeling real T=1 vs T>1 GEMV/MMA and screened-vs-exact LM-head numeric drift).
    // When `use_fixed_gate == true`, uses engine::allow_round_speculation() (the fix).
    // When `use_fixed_gate == false`, uses the pre-fix engine.cpp condition to verify the test
    // genuinely catches both greedy-seeded and post-[ARGS] non-determinism.
    Request run_seeded_engine_sim(const Case& c, const ResolvedSamplingParameters& sampling,
                                  bool constrained_spec_enabled, bool use_fixed_gate,
                                  int run_idx, const std::vector<TokenId>& prior_corpus,
                                  const std::vector<TokenId>& alt_script) const {
        Request r = start(c);
        const int prompt_len = static_cast<int>(prompt.token_ids.size());
        constexpr std::array<int, 4> kWidths{2, 4, 6, 8};
        const int run_width = kWidths[static_cast<std::size_t>(run_idx) % kWidths.size()];
        std::mt19937 draft_rng(0x51A7u + static_cast<unsigned>(run_idx) * 97u);

        auto pick_token = [&](const std::vector<TokenId>& prefix, const Mask& mask,
                              const TokenFilter& filter, int verify_width,
                              bool exact_head_mask) -> TokenId {
            const auto ok = [&](TokenId t) { return allowed(mask, t) && filter.allows(t); };
            const std::size_t n = prefix.size();
            const int pos       = prompt_len + static_cast<int>(n);

            std::vector<std::pair<TokenId, float>> cands;
            auto add_cand = [&](TokenId t, float logit) {
                if (t < 0 || !frontend.tokenizer().is_valid_token(t) || !ok(t)) return;
                for (const auto& [existing, _] : cands) {
                    if (existing == t) return;
                }
                cands.emplace_back(t, logit);
            };

            // Primary script candidate + close competing candidate (near-tie when unconstrained or
            // during thinking/arguments so width-dependent FP jitter flips argmax/CDF if >1 token
            // is speculated).
            const TokenId primary = (n < c.script.size()) ? c.script[n] : dims::kTokEos;
            const TokenId alt =
                (n < alt_script.size()) ? alt_script[n] : static_cast<TokenId>(1000 + ((n + 33) % 90));
            add_cand(primary, 6.0000f);
            // Tiny gap (2e-4) is stable on deterministic T=1 runs but flips if T>1 width/head
            // jitter changes across runs.
            const float jitter =
                (verify_width > 1)
                    ? (0.0005f * static_cast<float>((run_idx % 2 == 0) ? 1 : -1) *
                       static_cast<float>(verify_width) * (exact_head_mask ? 1.5f : 1.0f))
                    : 0.0f;
            add_cand(alt, 5.9998f + jitter);
            // Additional deterministic fallback candidates so valid tokens always exist under any
            // grammar/filter mask.
            add_cand(model(c, prefix, mask, filter), 4.0f);
            for (const TokenId t : {dims::kTokToolCalls, dims::kTokEndThink, dims::kTokEos,
                                    TokenId{1034}, TokenId{1125}}) {
                add_cand(t, 2.5f);
            }
            CHECK(!cands.empty());
            std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
                if (a.second != b.second) return a.second > b.second;
                return a.first < b.first;
            });

            if (!(sampling.temperature > 0.0f) || cands.size() == 1) {
                return cands.front().first;
            }
            const float max_l = cands.front().second;
            std::vector<float> probs(cands.size(), 0.0f);
            float sum = 0.0f;
            for (std::size_t i = 0; i < cands.size(); ++i) {
                probs[i] = std::exp((cands[i].second - max_l) / sampling.temperature);
                sum += probs[i];
            }
            const float u = sampling_uniform(sampling.seed, pos, /*kSamplePurposeDecode=*/1, 0u);
            float acc     = 0.0f;
            for (std::size_t i = 0; i < cands.size(); ++i) {
                acc += probs[i] / sum;
                if (u < acc || i + 1 == cands.size()) return cands[i].first;
            }
            return cands.front().first;
        };

        while (r.finish == FinishReason::None) {
            const auto left    = c.limit - static_cast<std::uint32_t>(r.out.size());
            const auto state   = r.state();
            const auto control = state.control();
            const auto budget  = control.empty() ? r.session.model_token_budget_remaining(left) : left;
            const bool may_draft =
                use_fixed_gate
                    ? engine::allow_round_speculation(constrained_spec_enabled, sampling, state)
                    : ((constrained_spec_enabled &&
                        !(sampling.replay_seed && sampling.temperature > 0.0f)) ||
                       !state.active());
            const std::size_t fits =
                may_draft
                    ? static_cast<std::size_t>(
                          std::clamp<int>(run_width - 1, 0, static_cast<int>(budget) - 1))
                    : 0u;

            const auto run = engine::forced_run(state, fits + 1);
            std::vector<TokenId> drafts;
            std::size_t forced = 0;
            if (!run.empty()) {
                forced = control.empty() ? std::min(run.size(), fits) : run.size() - 1;
                if (forced == 0 || run.front() == dims::kTokEos) {
                    commit(c, r, {run.front()});
                    continue;
                }
                drafts.assign(run.begin(), run.begin() + static_cast<std::ptrdiff_t>(forced));
            }
            if (control.empty() && fits > drafts.size()) {
                while (drafts.size() < fits) {
                    const std::size_t at = r.out.size() + drafts.size();
                    if (!prior_corpus.empty() && at < prior_corpus.size() && (run_idx % 2 == 1)) {
                        drafts.push_back(prior_corpus[at]);
                    } else if (draft_rng() % 5 == 0) {
                        drafts.push_back(dims::kTokToolCalls);
                    } else if (at < c.script.size()) {
                        drafts.push_back(c.script[at]);
                    } else {
                        drafts.push_back(dims::kTokEos);
                    }
                }
            }

            const auto plan = engine::constrain_round(state, drafts, forced, sampling);
            CHECK(plan.drafts >= forced && plan.drafts <= drafts.size());
            if (plan.drafts > 0) ++r.speculated_rounds;

            const int verify_width = static_cast<int>(plan.drafts) + 1;
            const bool exact_head  = !plan.masks.empty();
            std::vector<TokenId> prefix = r.out;
            std::vector<TokenId> tokens;
            for (std::size_t col = 0;; ++col) {
                TokenId t;
                if (col < forced) {
                    t = drafts[col];
                } else {
                    t = pick_token(prefix, col < plan.masks.size() ? plan.masks[col] : Mask{},
                                   plan.filter, verify_width, exact_head);
                }
                tokens.push_back(t);
                prefix.push_back(t);
                if (t == dims::kTokEos || col == plan.drafts || t != drafts[col]) break;
            }
            commit(c, r, tokens);
        }
        r.tool_calls = r.session.take_tool_calls();
        return r;
    }

    std::size_t steps = 0, columns = 0;
    double seconds = 0;

private:
    const Frontend& frontend;
    const PreparedText& prompt;
};

bool tool_calls_equal(const std::vector<GeneratedToolCall>& a,
                      const std::vector<GeneratedToolCall>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].name != b[i].name || a[i].arguments_json != b[i].arguments_json) return false;
    }
    return true;
}

void test_seeded_forced_tool_call_determinism_10_runs(const Frontend& frontend,
                                                      const PreparedText& prompt,
                                                      const char* label) {
    const auto& tok = frontend.tokenizer();
    const auto text = [&](std::string_view s) {
        return tok.encode(s, EncodeOptions{.parse_added_tokens = false});
    };
    const auto join = [](std::initializer_list<std::vector<TokenId>> parts) {
        std::vector<TokenId> all;
        for (const auto& p : parts) all.insert(all.end(), p.begin(), p.end());
        return all;
    };

    const std::vector<TokenId> think{dims::kTokBeginThink}, close{dims::kTokEndThink},
        eos{dims::kTokEos}, call{dims::kTokToolCalls}, args{dims::kTokArgs};
    const auto thought     = text("Need weather for Paris.");
    const auto alt_thought = text("Need weather for Milan.");

    OutputOptions required;
    required.require_tool_call = true;
    OutputOptions named = required;
    named.forced_tool_name = "get_weather";

    ResponseFormat schema;
    schema.type        = ResponseFormatType::JsonSchema;
    schema.name        = "weather_reply";
    schema.schema_json = R"({"type":"object","properties":{"city":{"type":"string"},"unit":{"enum":["c","f"]}},"required":["city","unit"],"additionalProperties":false})";

    const auto weather_paris =
        join({call, text("get_weather"), args, text(R"({"city":"Paris"})"), eos});
    const auto weather_lyon =
        join({call, text("get_weather"), args, text(R"({"city":"Milan"})"), eos});
    const auto schema_paris = text(R"({"city":"Paris","unit":"c"})");
    const auto schema_milan = text(R"({"city":"Milan","unit":"f"})");

    struct SeededScenario {
        const char* name;
        Case c;
        std::vector<TokenId> alt_script;
        ResolvedSamplingParameters sampling;
        bool expect_named_tool;
    };

    const std::vector<SeededScenario> scenarios = {
        {
            "named forced tool (seeded stochastic T=0.7)",
            Case{.name   = "named_stoch",
                 .output = named,
                 .script = join({think, thought, close, weather_paris}),
                 .limit  = 240,
                 .seed   = 42},
            join({think, alt_thought, close, weather_lyon}),
            ResolvedSamplingParameters{.temperature = 0.7f, .seed = 42, .replay_seed = true},
            true,
        },
        {
            "named forced tool (seeded greedy T=0.0)",
            Case{.name   = "named_greedy",
                 .output = named,
                 .script = join({think, thought, close, weather_paris}),
                 .limit  = 240,
                 .seed   = 42},
            join({think, alt_thought, close, weather_lyon}),
            ResolvedSamplingParameters{.temperature = 0.0f, .seed = 42, .replay_seed = true},
            true,
        },
        {
            "required tool (seeded stochastic T=0.7)",
            Case{.name   = "req_stoch",
                 .output = required,
                 .script = join({think, thought, close, weather_paris}),
                 .limit  = 240,
                 .seed   = 1337},
            join({think, alt_thought, close, weather_lyon}),
            ResolvedSamplingParameters{.temperature = 0.7f, .seed = 1337, .replay_seed = true},
            false,
        },
        {
            "required tool (seeded greedy T=0.0)",
            Case{.name   = "req_greedy",
                 .output = required,
                 .script = join({think, thought, close, weather_paris}),
                 .limit  = 240,
                 .seed   = 1337},
            join({think, alt_thought, close, weather_lyon}),
            ResolvedSamplingParameters{.temperature = 0.0f, .seed = 1337, .replay_seed = true},
            false,
        },
        {
            "json schema (seeded stochastic T=0.7)",
            Case{.name   = "schema_stoch",
                 .format = schema,
                 .script = join({think, thought, close, schema_paris, eos}),
                 .limit  = 240,
                 .seed   = 99},
            join({think, alt_thought, close, schema_milan, eos}),
            ResolvedSamplingParameters{.temperature = 0.7f, .seed = 99, .replay_seed = true},
            false,
        },
        {
            "json schema (seeded greedy T=0.0)",
            Case{.name   = "schema_greedy",
                 .format = schema,
                 .script = join({think, thought, close, schema_paris, eos}),
                 .limit  = 240,
                 .seed   = 99},
            join({think, alt_thought, close, schema_milan, eos}),
            ResolvedSamplingParameters{.temperature = 0.0f, .seed = 99, .replay_seed = true},
            false,
        },
    };

    Harness harness(frontend, prompt);

    // Explicitly verify the post-[ARGS] lifecycle transition: once `[TOOL_CALLS]get_weather[ARGS]`
    // is emitted, `state.active()` becomes false while `state.has_request_constraint()` remains
    // true, so `allow_round_speculation` keeps seeded runs on 1-token decoding whereas the
    // unseeded path still speculates freely.
    {
        auto r = harness.start(scenarios[0].c);
        harness.commit(scenarios[0].c, r,
                       join({think, thought, close, call, text("get_weather"), args}));
        const auto st = r.state();
        CHECK(!st.active());
        CHECK(st.has_request_constraint());
        CHECK(!engine::allow_round_speculation(/*constrained_spec=*/true, scenarios[0].sampling, st));
        CHECK(!engine::allow_round_speculation(/*constrained_spec=*/true, scenarios[1].sampling, st));
        ResolvedSamplingParameters unseeded{.temperature = 0.7f, .replay_seed = false};
        CHECK(engine::allow_round_speculation(/*constrained_spec=*/true, unseeded, st));
    }

    // Verify that the pre-fix gate WOULD diverge across runs on forced named tool calls (both
    // stochastic post-[ARGS] and greedy seeded) under CHONKENGINE_CONSTRAINED_SPEC=1, proving
    // this regression test catches the exact bug rather than passing vacuously.
    {
        const auto& sc = scenarios[1];  // greedy seeded forced tool call
        const auto r0  = harness.run_seeded_engine_sim(sc.c, sc.sampling, true,
                                                       /*use_fixed_gate=*/false, 0, {}, sc.alt_script);
        const auto r1  = harness.run_seeded_engine_sim(sc.c, sc.sampling, true,
                                                       /*use_fixed_gate=*/false, 1, r0.out,
                                                       sc.alt_script);
        CHECK(r0.speculated_rounds > 0 && r1.speculated_rounds > 0);
        CHECK(r0.out != r1.out);

        const auto& sc_st = scenarios[0];  // stochastic seeded forced tool call (post-[ARGS] leak)
        const auto s0 = harness.run_seeded_engine_sim(sc_st.c, sc_st.sampling, true,
                                                      /*use_fixed_gate=*/false, 0, {},
                                                      sc_st.alt_script);
        const auto s1 = harness.run_seeded_engine_sim(sc_st.c, sc_st.sampling, true,
                                                      /*use_fixed_gate=*/false, 1, s0.out,
                                                      sc_st.alt_script);
        CHECK(s0.speculated_rounds > 0 && s1.speculated_rounds > 0);
        CHECK(s0.out != s1.out);
    }

    constexpr int kRuns = 10;
    for (const auto& sc : scenarios) {
        // Reference with CHONKENGINE_CONSTRAINED_SPEC=0 (1-token baseline).
        const auto ref_off = harness.run_seeded_engine_sim(
            sc.c, sc.sampling, /*constrained_spec_enabled=*/false, /*use_fixed_gate=*/true, 0, {},
            sc.alt_script);
        CHECK(ref_off.speculated_rounds == 0);
        if (sc.expect_named_tool) {
            CHECK(!ref_off.tool_calls.empty());
            CHECK(ref_off.tool_calls[0].name == "get_weather");
            CHECK(!ref_off.tool_calls[0].arguments_json.empty());
        }

        std::vector<TokenId> corpus;
        for (int run = 0; run < kRuns; ++run) {
            const auto got = harness.run_seeded_engine_sim(
                sc.c, sc.sampling, /*constrained_spec_enabled=*/true, /*use_fixed_gate=*/true,
                run, corpus, sc.alt_script);
            CHECK(got.speculated_rounds == 0);
            CHECK(got.out == ref_off.out);
            CHECK(got.finish == ref_off.finish);
            CHECK(got.reasoning == ref_off.reasoning);
            CHECK(got.content == ref_off.content);
            CHECK(tool_calls_equal(got.tool_calls, ref_off.tool_calls));
            // Feed run output into simulated CrossRequestSamCorpus for subsequent runs.
            corpus = got.out;
        }
        std::printf("[%s] 10/10 identical seeded runs (CHONKENGINE_CONSTRAINED_SPEC=1): %s (%zu tokens)\n",
                    label, sc.name, ref_off.out.size());
    }
}

void run_suite(const Frontend& frontend, const char* label) {
    const auto& tok = frontend.tokenizer();
    PromptInput input;
    input.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "Go."});
    input.options.reasoning_effort = ReasoningEffort::High;
    input.options.tool_jsons       = {
        R"({"type":"function","function":{"name":"get_weather","description":"","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})",
        R"({"type":"function","function":{"name":"get_time","description":"","parameters":{"type":"object","properties":{}}}})",
        R"({"type":"function","function":{"name":"write_file","description":"","parameters":{"type":"object","properties":{}}}})"};
    const auto prompt = frontend.prepare(input);

    const auto text = [&](std::string_view s) {
        return tok.encode(s, EncodeOptions{.parse_added_tokens = false});
    };
    const auto join = [](std::initializer_list<std::vector<TokenId>> parts) {
        std::vector<TokenId> all;
        for (const auto& p : parts) all.insert(all.end(), p.begin(), p.end());
        return all;
    };
    const std::vector<TokenId> think{dims::kTokBeginThink}, close{dims::kTokEndThink},
        eos{dims::kTokEos}, call{dims::kTokToolCalls}, args{dims::kTokArgs};
    const auto thought = text("The user wants a short answer. I will check the file first, then reply.");

    ResponseFormat schema;
    schema.type        = ResponseFormatType::JsonSchema;
    schema.name        = "edit";
    schema.schema_json = R"({"type":"object","properties":{"file_path":{"type":"string"},"replacement_text":{"type":"string"},"line_number":{"type":"integer"},"mode":{"enum":["insert_before","insert_after"]},"tags":{"type":"array","items":{"type":"string"}}},"required":["file_path","replacement_text","line_number","mode","tags"],"additionalProperties":false})";
    ResponseFormat object;
    object.type = ResponseFormatType::JsonObject;
    OutputOptions required;
    required.require_tool_call = true;
    OutputOptions named = required;
    named.forced_tool_name = "get_weather";
    OutputOptions no_think;
    no_think.disallow_thinking = true;
    OutputOptions no_think_required = required;
    no_think_required.disallow_thinking = true;
    OutputOptions disallow_tools;
    disallow_tools.disallow_tool_calls = true;
    disallow_tools.parse_tool_calls    = false;
    OutputOptions single_tool;
    single_tool.allow_parallel_tool_calls = false;
    OutputOptions single_required = required;
    single_required.allow_parallel_tool_calls = false;
    OutputOptions allowed_auto;
    allowed_auto.allowed_tool_names = {"get_time"};
    StopPolicy stop_string;
    stop_string.strings.push_back(StopString{.text = "file first", .channel = OutputChannel::Reasoning});

    const auto json = R"({"file_path":"src/a.cpp","replacement_text":"int x = 1;\n","line_number":42,"mode":"insert_after","tags":["a","b"]})";
    const auto spaced = R"({"file_path": "src/a.cpp", "replacement_text": "é \u00e9", "line_number": 7, "mode": "insert_before", "tags": []})";
    const auto weather = join({call, text("get_weather"), args, text(R"({"city": "Paris"})"), eos});
    const auto double_weather = join({call, text("get_weather"), args, text(R"({"city": "Paris"})"),
                                      call, text("get_time"), args, text("{}"), eos});
    const std::vector<Case> cases = {
        {.name = "schema", .format = schema, .script = join({text(json), eos})},
        {.name = "schema spaced", .format = schema, .script = join({text(spaced), eos})},
        {.name = "schema after thinking", .format = schema, .script = join({think, thought, close, text(json), eos})},
        {.name = "schema, prose after thinking", .format = schema,
         .script = join({think, thought, close, text("Here is the JSON: "), text(json), eos})},
        {.name = "schema seeded", .format = schema, .script = join({think, thought, close}), .seed = 7},
        {.name = "object", .format = object, .script = join({think, thought, close, text(spaced), eos})},
        {.name = "required", .output = required, .script = join({think, thought, close, weather})},
        {.name = "required, no thinking", .output = required, .script = weather},
        {.name = "required, stops while thinking", .output = required, .script = join({think, thought, eos, close, weather})},
        {.name = "required, prose after thinking", .output = required, .script = join({think, thought, close, text("Sure."), weather})},
        {.name = "named", .output = named, .script = join({think, thought, close, weather})},
        {.name = "named seeded", .output = named, .script = join({think, thought}), .seed = 11},
        {.name = "required, stop string", .output = required, .stop = stop_string, .script = join({think, thought, close, weather})},
        {.name = "schema, max_tokens", .format = schema, .script = join({text(json), eos}), .limit = 23},
        {.name = "required, max_tokens", .output = required, .script = join({think, thought, close, weather}), .limit = 22},
        {.name = "schema, budget", .format = schema, .thinking = {.budget = 9}, .script = join({think, thought, close, text(json), eos})},
        {.name = "required, budget", .output = required, .thinking = {.budget = 9}, .script = join({think, thought, close, weather})},
        {.name = "free, budget", .thinking = {.budget = 9}, .script = join({think, thought, close, text("Done."), eos})},
        {.name = "free, tiny budget < width", .thinking = {.budget = 2}, .script = join({think, thought, close, text("Ok."), eos})},
        {.name = "disallow thinking", .output = no_think, .script = join({think, thought, close, text("Direct."), eos})},
        {.name = "disallow thinking + required", .output = no_think_required, .script = join({think, weather})},
        {.name = "disallow thinking + schema", .format = schema, .output = no_think, .script = join({think, text(json), eos})},
        {.name = "disallow tool calls (none)", .output = disallow_tools, .script = join({think, thought, close, weather})},
        {.name = "single tool auto", .output = single_tool, .script = join({think, thought, close, double_weather})},
        {.name = "single tool required", .output = single_required, .script = join({think, thought, close, double_weather})},
        {.name = "allowed_tools auto", .output = allowed_auto, .script = join({think, thought, close, weather})},
    };

    Harness harness(frontend, prompt);
    for (const auto& c : cases) {
        const auto want = harness.plain(c);
        harness.steps   = 0;
        int runs        = 0;
        for (const int width : {1, 2, 4, 8}) {
            for (const double quality : {0.0, 0.6, 1.0}) {
                for (unsigned seed = 1; seed <= 4; ++seed, ++runs) {
                    const auto got = harness.rounds(c, want, width, quality, seed);
                    if (got.out != want.out) {
                        std::fprintf(stderr, "[%s] %s: width %d quality %.1f seed %u differs\n",
                                     label, c.name.c_str(), width, quality, seed);
                        std::exit(1);
                    }
                    CHECK(got.finish == want.finish && got.content == want.content &&
                          got.reasoning == want.reasoning);
                }
            }
        }
        std::printf("[%s] %-34s %3zu tokens, finish %d, %.2f tokens per round\n", label,
                    c.name.c_str(), want.out.size(), static_cast<int>(want.finish),
                    static_cast<double>(want.out.size()) * runs / static_cast<double>(harness.steps));
    }
    std::printf("[%s] constrain_round: %.0f us per column\n", label,
                harness.seconds / harness.columns * 1e6);

    // Required keys come as one run, and the run stops where the model has a choice.
    {
        auto r = harness.start(cases[0]);
        for (const TokenId t : text("{\"")) {
            if (r.matcher.compute_forced_tokens(1).empty()) CHECK(r.matcher.advance_token(t));
        }
        CHECK(engine::forced_run(r.state(), 8).size() >= 2);
    }

    // Planning never touches the request's own state.
    {
        auto r            = harness.start(cases[2]);
        const auto before = engine::forced_run(r.state(), 8);
        const auto drafts = join({think, thought, close, text(json)});
        ResolvedSamplingParameters s;
        (void)engine::constrain_round(r.state(), drafts, 0, s);
        CHECK(engine::forced_run(r.state(), 8) == before);
        CHECK(r.matcher.phase() == StructuredOutputMatcher::Phase::BeforeOutput);
    }

    // The end-of-message ban travels inline while thinking, and turns into per-column masks when
    // a draft closes the thinking block.
    {
        auto r = harness.start(cases[6]);
        harness.commit(cases[6], r, {dims::kTokBeginThink});
        ResolvedSamplingParameters s;
        s.temperature = 1.0f;
        auto plan = engine::constrain_round(r.state(), thought, 0, s);
        CHECK(plan.masks.empty() && plan.filter.exclude && !plan.filter.allows(dims::kTokEos));
        CHECK(plan.drafts == thought.size());
        plan = engine::constrain_round(r.state(), join({close, text("Hello there")}), 0, s);
        CHECK(plan.filter.ids.empty() && plan.masks.size() == 2);
        CHECK(!allowed(plan.masks[0], dims::kTokEos) && allowed(plan.masks[0], dims::kTokEndThink));
        CHECK(allowed(plan.masks[1], dims::kTokToolCalls) && !allowed(plan.masks[1], dims::kTokEos));
        // Sampled verification keeps the rejected draft, greedy and replay_seed drop it.
        CHECK(plan.drafts == 2);
        s.replay_seed = true;
        CHECK(!engine::allow_constrained_spec(s));
        CHECK(engine::constrain_round(r.state(), join({close, text("Hello there")}), 0, s).drafts == 1);
        s.replay_seed = false;
        s.temperature = 0.0f;
        CHECK(engine::constrain_round(r.state(), join({close, text("Hello there")}), 0, s).drafts == 1);
    }

    // Seeded replay_seed forced-prefix invariant: trimming ready drafts under replay_seed must
    // never truncate below forced_count, and invalid forced prefixes throw immediately.
    {
        auto r = harness.start(cases[10]);  // named forced tool call: get_weather
        harness.commit(cases[10], r, {dims::kTokToolCalls});
        const auto run = engine::forced_run(r.state(), 6);
        CHECK(run.size() >= 2);
        ResolvedSamplingParameters seeded;
        seeded.temperature = 1.0f;
        seeded.replay_seed = true;
        CHECK(!engine::allow_constrained_spec(seeded));

        auto ready = run;
        ready.push_back(dims::kTokEos);
        const auto plan = engine::constrain_round(r.state(), ready, run.size(), seeded);
        CHECK(plan.drafts >= run.size());

        // Passing a forced prefix that violates the filter throws instead of silently truncating.
        std::vector<TokenId> bad_forced = run;
        bad_forced[0]                   = dims::kTokEos;
        bool threw                      = false;
        try {
            (void)engine::constrain_round(r.state(), bad_forced, bad_forced.size(), seeded);
        } catch (const std::logic_error&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 10-run seeded determinism regression test under CHONKENGINE_CONSTRAINED_SPEC=1.
    test_seeded_forced_tool_call_determinism_10_runs(frontend, prompt, label);
}

}  // namespace

int main() {
    // Unconditional checks (do not require tekken.json): seeded constrained-spec gate,
    // allow_round_speculation lifecycle gate, and forced_count <= max_valid_drafts invariant.
    {
        ResolvedSamplingParameters greedy_unseeded{.temperature = 0.0f, .replay_seed = false};
        ResolvedSamplingParameters greedy_seeded{.temperature = 0.0f, .replay_seed = true};
        ResolvedSamplingParameters sampled_unseeded{.temperature = 1.0f, .replay_seed = false};
        ResolvedSamplingParameters sampled_seeded{.temperature = 1.0f, .replay_seed = true};
        CHECK(engine::allow_constrained_spec(greedy_unseeded));
        CHECK(!engine::allow_constrained_spec(greedy_seeded));
        CHECK(engine::allow_constrained_spec(sampled_unseeded));
        CHECK(!engine::allow_constrained_spec(sampled_seeded));

        CHECK(engine::allow_round_speculation(true, greedy_unseeded, true, true));
        CHECK(engine::allow_round_speculation(true, sampled_unseeded, true, true));
        CHECK(!engine::allow_round_speculation(true, greedy_seeded, true, true));
        CHECK(!engine::allow_round_speculation(true, greedy_seeded, false, true));
        CHECK(!engine::allow_round_speculation(true, sampled_seeded, true, true));
        CHECK(!engine::allow_round_speculation(true, sampled_seeded, false, true));
        CHECK(engine::allow_round_speculation(true, greedy_seeded, false, false));

        CHECK(engine::check_forced_draft_invariant(2, 2) == 2);
        bool threw = false;
        try {
            (void)engine::check_forced_draft_invariant(3, 2);
        } catch (const std::logic_error&) {
            threw = true;
        }
        CHECK(threw);
    }

    // Always run the full constrained-round + 10-run seeded determinism suite on a self-contained
    // synthetic Tekken v15 tokenizer so standard CTest never skips on CPU builds.
    {
        const auto synth_path = write_synthetic_tekken_json();
        struct TempGuard {
            std::filesystem::path p;
            ~TempGuard() {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
        } cleanup{synth_path};
        const auto frontend = Frontend::load(synth_path);
        run_suite(frontend, "synthetic-tekken-v15");
    }

    // Additionally run against a real model tekken.json when provided.
    if (const char* path = std::getenv("CHONKENGINE_TEST_TEKKEN");
        path != nullptr && std::filesystem::exists(path)) {
        const auto frontend = Frontend::load(path);
        run_suite(frontend, "model-tekken");
    }

    std::puts("PASS: constrained rounds match one-token decoding and 10 seeded runs repeat identically");
    return 0;
}
