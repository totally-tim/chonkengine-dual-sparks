// Constrained speculation against one-token decoding. A fake model picks tokens as a pure function
// of the output so far; every round shape must then emit what one-token steps emit.
// Needs the model's tekken.json: CHONKENGINE_TEST_TEKKEN=/path/to/tekken.json.
#include "core/model_dims.h"
#include "engine/constrained_round.h"
#include "text/frontend.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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

struct Case {
    std::string name;
    ResponseFormat format;
    OutputOptions output;
    StopPolicy stop;
    ThinkingControlOptions thinking;
    std::vector<TokenId> script;  // what the model wants to say
    std::uint32_t limit = 160;
    std::uint64_t seed  = 0;  // nonzero: the draw also depends on the position
};

struct Request {
    OutputSession session;
    StructuredOutputMatcher matcher;
    std::size_t cursor = 0;
    std::vector<TokenId> out;
    std::string reasoning, content;
    FinishReason finish = FinishReason::None;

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
        return r;
    }

    std::size_t steps = 0, columns = 0;
    double seconds = 0;

private:
    const Frontend& frontend;
    const PreparedText& prompt;
};

}  // namespace

int main() {
    // Unconditional checks (do not require tekken.json): seeded constrained-spec gate and
    // forced_count <= max_valid_drafts invariant.
    {
        ResolvedSamplingParameters greedy_seeded{.temperature = 0.0f, .replay_seed = true};
        ResolvedSamplingParameters sampled_unseeded{.temperature = 1.0f, .replay_seed = false};
        ResolvedSamplingParameters sampled_seeded{.temperature = 1.0f, .replay_seed = true};
        CHECK(engine::allow_constrained_spec(greedy_seeded));
        CHECK(engine::allow_constrained_spec(sampled_unseeded));
        CHECK(!engine::allow_constrained_spec(sampled_seeded));
        CHECK(engine::check_forced_draft_invariant(2, 2) == 2);
        bool threw = false;
        try {
            (void)engine::check_forced_draft_invariant(3, 2);
        } catch (const std::logic_error&) {
            threw = true;
        }
        CHECK(threw);
    }

    const char* path = std::getenv("CHONKENGINE_TEST_TEKKEN");
    if (path == nullptr || !std::filesystem::exists(path)) {
        std::puts("SKIP: set CHONKENGINE_TEST_TEKKEN to the model's tekken.json");
        return 77;
    }
    const auto frontend = Frontend::load(path);
    const auto& tok     = frontend.tokenizer();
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
                        std::fprintf(stderr, "%s: width %d quality %.1f seed %u differs\n",
                                     c.name.c_str(), width, quality, seed);
                        return 1;
                    }
                    CHECK(got.finish == want.finish && got.content == want.content &&
                          got.reasoning == want.reasoning);
                }
            }
        }
        std::printf("%-34s %3zu tokens, finish %d, %.2f tokens per round\n", c.name.c_str(),
                    want.out.size(), static_cast<int>(want.finish),
                    static_cast<double>(want.out.size()) * runs / static_cast<double>(harness.steps));
    }
    std::printf("constrain_round: %.0f us per column\n", harness.seconds / harness.columns * 1e6);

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
    std::puts("PASS: constrained rounds match one-token decoding");
    return 0;
}
