// Modified for chonkengine from cinference:src/serve/http_server.cpp @ 383e5db. See NOTICE.
// chonkengine changes: Chat Completions/models/health routes only; spdlog request and stats lines.
#include "serve/http_server.h"

#include "serve/openai_chat.h"
#include "serve/openai_common.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <locale>
#if defined(__linux__)
#    include <malloc.h>
#endif
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace chonkengine::serve {
namespace {

void write_internal_error(httplib::Response& res, const std::string& message) {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = message;
    write_openai_error(res, error);
}

void write_unavailable_error(httplib::Response& res) {
    ApiError error;
    error.status  = 503;
    error.type    = "server_error";
    error.code    = "service_unavailable";
    error.message = "generation service is not attached";
    write_openai_error(res, error);
}

double sanitize_metric(double value) noexcept {
    return std::isfinite(value) ? value : 0.0;
}

std::string escape_prom_label(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (char ch : input) {
        if (ch == '\\') {
            out += "\\\\";
        } else if (ch == '"') {
            out += "\\\"";
        } else if (ch == '\n') {
            out += "\\n";
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

std::uint32_t effective_running_requests(const chonkengine::RuntimeStats& stats) noexcept {
    if (stats.running_requests > 0) return stats.running_requests;
    return stats.active_request ? 1U : 0U;
}

std::uint64_t effective_max_kv_tokens(const chonkengine::RuntimeStats& stats,
                                      const ServeOptions& options) noexcept {
    if (stats.max_kv_tokens > 0) return stats.max_kv_tokens;
    return static_cast<std::uint64_t>(options.engine.max_context);
}

double effective_token_usage(const chonkengine::RuntimeStats& stats,
                             const ServeOptions& options) noexcept {
    const std::uint64_t max_kv = effective_max_kv_tokens(stats, options);
    return sanitize_metric(static_cast<double>(stats.used_kv_tokens) /
                           static_cast<double>(std::max<std::uint64_t>(1ULL, max_kv)));
}

double effective_cache_hit_rate(const chonkengine::RuntimeStats& stats) noexcept {
    if (stats.cache_hit_rate > 0.0 && std::isfinite(stats.cache_hit_rate)) {
        return stats.cache_hit_rate;
    }
    const std::uint64_t total_prompt =
        stats.total_prompt_tokens > 0
            ? stats.total_prompt_tokens
            : (stats.computed_prefill_tokens + stats.reused_prompt_tokens);
    if (total_prompt == 0) return 0.0;
    return sanitize_metric(static_cast<double>(stats.reused_prompt_tokens) /
                           static_cast<double>(total_prompt));
}

bool is_unauthenticated_observability_path(std::string_view path) noexcept {
    return path == "/health" || path == "/metrics" || path == "/get_server_info" ||
           path == "/get_model_info" || path == "/get_load";
}

} // namespace

HttpServer::HttpServer(ServeOptions options, std::shared_ptr<spdlog::logger> logger)
    : options_(std::move(options)), logger_(std::move(logger)) {
    // Scale worker pool for multi-concurrency streaming plus telemetry and introspection, while
    // keeping thread count bounded so glibc arena / stack overhead stays flat over long soaks.
    const std::size_t max_running =
        std::max<std::size_t>(1U, static_cast<std::size_t>(options_.engine.max_running_requests));
    const std::size_t max_pending =
        static_cast<std::size_t>(options_.engine.max_pending_requests);
    const std::size_t admitted_capacity = max_running + max_pending;
    const std::size_t worker_count =
        std::clamp<std::size_t>(max_running * 2U + 16U, 64U, 96U);
    const std::size_t queued_tasks = std::max<std::size_t>(256U, admitted_capacity * 2U);
    server_.new_task_queue         = [worker_count, queued_tasks] {
        return new httplib::ThreadPool(worker_count, worker_count, queued_tasks);
    };
    server_.set_tcp_nodelay(true);
    server_.set_socket_options(configure_http_server_socket);
    server_.set_payload_max_length(options_.max_request_bytes);
    register_routes();
}

HttpServer::RequestLifecycle::RequestLifecycle(HttpServer& owner, std::uint64_t id,
                                               std::string summary)
    : owner_(&owner), id_(id) {
    owner_->logger_->info("request {} start {}", id_, summary);
}

void HttpServer::RequestLifecycle::done(const GenerationOutcome& outcome) {
    if (finished_.exchange(true)) return;
    const auto& m = outcome.metrics;
    const double decode_rate =
        m.generation_wall_seconds > 0.0 && outcome.completion_tokens > 1
            ? (outcome.completion_tokens - 1) / m.generation_wall_seconds
            : 0.0;
    owner_->logger_->info(
        "request {} done prompt={} reused={} completion={} reasoning={} tool_calls={} "
        "ttft={:.3f}s prefill={:.3f}s decode={:.1f} tok/s spec={}/{} total={:.3f}s",
        id_, outcome.prompt_tokens, m.reused_prompt_tokens, outcome.completion_tokens,
        outcome.reasoning_tokens, outcome.tool_calls.size(), m.ttft_seconds, m.prefill_seconds,
        decode_rate, m.speculative_accepted_tokens, m.speculative_draft_tokens, m.total_seconds);
}

void HttpServer::RequestLifecycle::failure(const std::string& reason) {
    if (finished_.exchange(true)) return;
    owner_->logger_->warn("request {} failed: {}", id_, reason);
}

void HttpServer::RequestLifecycle::response_failure(const std::string& reason) {
    owner_->logger_->warn("request {} response failed: {}", id_, reason);
}

void HttpServer::run_stats_reporter() {
    using Clock                       = std::chrono::steady_clock;
    chonkengine::RuntimeStats previous     = service_->runtime_stats();
    Clock::time_point previous_time   = Clock::now();
    const auto interval               = std::chrono::milliseconds(options_.log_stats_interval_ms);
    for (;;) {
        {
            std::unique_lock lock(stats_mutex_);
            if (stats_cv_.wait_for(lock, interval, [this] { return stats_stopping_; })) break;
        }
        const chonkengine::RuntimeStats current = service_->runtime_stats();
        const Clock::time_point now        = Clock::now();
        const double seconds = std::chrono::duration<double>(now - previous_time).count();
        const auto prefill   = current.computed_prefill_tokens - previous.computed_prefill_tokens;
        const auto decode    = current.committed_decode_tokens - previous.committed_decode_tokens;
        if ((prefill != 0 || decode != 0) && seconds > 0.0) {
            logger_->info(
                "stats prefill {:.1f} tok/s decode {:.1f} tok/s mtp-accept {:.2f} running {} waiting {}",
                prefill / seconds, decode / seconds, current.accepted_tokens_per_round_mtp,
                effective_running_requests(current), current.waiting_requests);
        }
#if defined(__linux__)
        // Avoid grabbing glibc arena locks mid-decode on every 5s tick; trim only when
        // fragmented free heap crosses 64 MiB (or 16 MiB while idle).
        const auto mi = ::mallinfo2();
        const bool idle =
            effective_running_requests(current) == 0U && prefill == 0 && decode == 0;
        const std::size_t trim_threshold = idle ? (16ULL << 20) : (64ULL << 20);
        if (mi.fordblks >= trim_threshold) {
            (void)::malloc_trim(0);
        }
#endif
        previous      = current;
        previous_time = now;
    }
}

void HttpServer::stop_stats_reporter() {
    if (!stats_thread_.joinable()) { return; }
    {
        std::lock_guard lock(stats_mutex_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_one();
    stats_thread_.join();
}

void HttpServer::register_routes() {
    server_.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
        return handle_unrendered_http_error(options_.max_request_bytes, request, response);
    });
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Expose-Headers", "x-request-id"},
             {"Access-Control-Allow-Headers", "Authorization, Content-Type"},
             {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"}});
        // CORS preflight carries no credentials; answer it without auth.
        server_.Options(R"(.*)",
                        [](const httplib::Request&, httplib::Response& res) { res.status = 204; });
    }

    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        ensure_openai_request_id(req, res);
        if (options_.api_key.empty() || is_unauthenticated_observability_path(req.path) ||
            req.method == "OPTIONS") {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        if (!matches_bearer_credential(req.get_header_value("Authorization"), options_.api_key)) {
            ApiError error;
            error.status  = 401;
            error.type    = "invalid_request_error";
            error.code    = "invalid_api_key";
            error.message = "missing or invalid API key";
            write_openai_error(res, error);
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    server_.set_exception_handler(
        [this](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
            ensure_openai_request_id(req, res);
            try {
                std::rethrow_exception(ep);
            } catch (const ApiException& e) {
                if (e.error().status >= 500) {
                    logger_->error("{} {}: {}", req.method, req.path, e.error().message);
                }
                write_openai_error(res, e.error());
            } catch (const std::exception& e) {
                logger_->error("{} {}: {}", req.method, req.path, e.what());
                write_internal_error(res, e.what());
            } catch (...) {
                logger_->error("{} {}: unknown error", req.method, req.path);
                write_internal_error(res, "unknown error");
            }
        });

    server_.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        const bool available = service_ != nullptr && service_->is_available();
        res.status           = available ? 200 : 503;
        res.set_content(nlohmann::json{{"status", available ? "ok" : "unavailable"}}.dump(),
                        "application/json");
    });
    server_.Get("/metrics", [this](const httplib::Request& req, httplib::Response& res) {
        handle_metrics(req, res);
    });
    server_.Get("/get_server_info", [this](const httplib::Request& req, httplib::Response& res) {
        handle_get_server_info(req, res);
    });
    server_.Get("/get_model_info", [this](const httplib::Request& req, httplib::Response& res) {
        handle_get_model_info(req, res);
    });
    server_.Get("/get_load", [this](const httplib::Request& req, httplib::Response& res) {
        handle_get_load(req, res);
    });
    server_.Post("/tokenize", [this](const httplib::Request& req, httplib::Response& res) {
        handle_tokenize(req, res);
    });
    server_.Post("/v1/tokenize", [this](const httplib::Request& req, httplib::Response& res) {
        handle_tokenize(req, res);
    });
    server_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res);
    });
    server_.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_model(req, res);
    });
    server_.Post("/v1/chat/completions",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_chat_completions(req, res);
                 });
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) const {
    res.set_content(
        make_models_list(options_.model_id, unix_time_now(), options_.engine.max_context),
        "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (id != options_.model_id) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "model_not_found";
        error.message = "model '" + id + "' not found";
        write_openai_error(res, error);
        return;
    }
    res.set_content(
        make_model_object(options_.model_id, unix_time_now(), options_.engine.max_context),
        "application/json");
}

void HttpServer::handle_metrics(const httplib::Request&, httplib::Response& res) const {
    if (service_ == nullptr) {
        write_unavailable_error(res);
        return;
    }
    const chonkengine::RuntimeStats s = service_->runtime_stats();
    const std::uint64_t spec_verify_calls = s.mtp_rounds + s.lookup_rounds;
    const std::uint64_t spec_drafted      = s.mtp_drafted_tokens + s.lookup_drafted_tokens;
    const std::uint64_t spec_accepted     = s.mtp_accepted_tokens + s.lookup_accepted_tokens;
    const double accepted_per_round =
        spec_verify_calls > 0
            ? static_cast<double>(spec_accepted) / static_cast<double>(spec_verify_calls)
            : 0.0;
    const double spec_accept_length = sanitize_metric(1.0 + accepted_per_round);
    const double spec_accept_rate =
        spec_drafted > 0
            ? sanitize_metric(static_cast<double>(spec_accepted) /
                              static_cast<double>(spec_drafted))
            : 0.0;
    const std::uint32_t running_reqs = effective_running_requests(s);
    const std::uint32_t max_running =
        s.max_running_requests > 0 ? s.max_running_requests : options_.engine.max_running_requests;
    const std::uint64_t max_kv_tokens = effective_max_kv_tokens(s, options_);
    const double token_usage          = effective_token_usage(s, options_);
    const double cache_hit_rate       = effective_cache_hit_rate(s);
    const double kv_cache_memory_gb   = sanitize_metric(s.kv_cache_memory_gb);
    const double mamba_cache_usage =
        sanitize_metric(static_cast<double>(s.used_gdp_slots) /
                        static_cast<double>(std::max<std::uint64_t>(1ULL, s.max_gdp_slots)));

    const std::string label =
        "{model_name=\"" + escape_prom_label(options_.model_id) + "\"}";

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(10);

    auto emit_u64 = [&](std::string_view name, std::string_view type, std::string_view help,
                        std::string_view labels, std::uint64_t val) {
        out << "# HELP " << name << ' ' << help << '\n'
            << "# TYPE " << name << ' ' << type << '\n'
            << name << labels << ' ' << val << '\n';
    };
    auto emit_f64 = [&](std::string_view name, std::string_view type, std::string_view help,
                        std::string_view labels, double val) {
        out << "# HELP " << name << ' ' << help << '\n'
            << "# TYPE " << name << ' ' << type << '\n'
            << name << labels << ' ' << sanitize_metric(val) << '\n';
    };

    // SGLang-compatible Prometheus metrics scraped by decode-bench.py, sglang-reader.py & board.
    emit_u64("sglang:generation_tokens_total", "counter",
             "Total number of generated decode tokens.", label, s.committed_decode_tokens);
    emit_u64("sglang:spec_verify_calls_total", "counter",
             "Total number of speculative verification rounds.", label, spec_verify_calls);
    emit_f64("sglang:spec_accept_length", "gauge",
             "Mean accepted tokens per speculative verification round (including anchor).", label,
             spec_accept_length);
    emit_f64("sglang:spec_accept_rate", "gauge",
             "Ratio of accepted speculative draft tokens to drafted tokens.", label,
             spec_accept_rate);
    emit_u64("sglang:num_requests_total", "counter", "Total number of processed requests.", label,
             s.requests);
    emit_u64("sglang:num_running_reqs", "gauge", "Number of currently running requests.", label,
             running_reqs);
    emit_u64("sglang:num_queue_reqs", "gauge", "Number of queued waiting requests.", label,
             s.waiting_requests);
    emit_u64("sglang:num_used_tokens", "gauge", "Number of KV cache tokens currently in use.",
             label, s.used_kv_tokens);
    emit_u64("sglang:max_total_num_tokens", "gauge", "Maximum KV cache token capacity.", label,
             max_kv_tokens);
    emit_f64("sglang:token_usage", "gauge", "Fraction of KV cache token capacity in use.", label,
             token_usage);
    emit_u64("sglang:cached_tokens_total", "counter",
             "Total number of reused cached prompt tokens.", label, s.reused_prompt_tokens);
    emit_u64("sglang:evicted_tokens_total", "counter",
             "Total number of KV cache tokens evicted.", label, s.evicted_tokens_total);
    emit_f64("sglang:cache_hit_rate", "gauge", "Prefix cache hit rate.", label, cache_hit_rate);
    emit_f64("sglang:kv_cache_memory_usage_gb", "gauge", "KV cache memory footprint in GB.", label,
             kv_cache_memory_gb);
    emit_f64("sglang:mamba_cache_usage", "gauge",
             "Fraction of GDN/Mamba state checkpoint slots in use.", label, mamba_cache_usage);
    emit_u64("sglang:preemptions_total", "counter", "Total number of request preemptions.", label,
             s.preemptions_total);

    // Native chonkengine Prometheus metrics.
    emit_u64("chonkengine_requests_total", "counter", "Total number of processed requests.", "",
             s.requests);
    emit_u64("chonkengine_running_requests", "gauge", "Currently running requests.", "", running_reqs);
    emit_u64("chonkengine_max_running_requests", "gauge", "Maximum concurrent running requests.", "",
             max_running);
    emit_u64("chonkengine_waiting_requests", "gauge", "Queued waiting requests.", "",
             s.waiting_requests);
    emit_u64("chonkengine_computed_prefill_tokens_total", "counter",
             "Total newly computed prefill tokens.", "", s.computed_prefill_tokens);
    emit_u64("chonkengine_reused_prompt_tokens_total", "counter",
             "Total prompt tokens reused from prefix cache or snapshots.", "",
             s.reused_prompt_tokens);
    emit_u64("chonkengine_total_prompt_tokens_total", "counter", "Total prompt tokens processed.", "",
             s.total_prompt_tokens > 0
                 ? s.total_prompt_tokens
                 : (s.computed_prefill_tokens + s.reused_prompt_tokens));
    emit_u64("chonkengine_committed_decode_tokens_total", "counter",
             "Total committed decode tokens.", "", s.committed_decode_tokens);
    emit_u64("chonkengine_decode_steps_total", "counter", "Total decode/verify steps.", "",
             s.decode_steps);
    emit_f64("chonkengine_prefill_seconds_total", "counter", "Cumulative prefill seconds.", "",
             s.prefill_seconds);
    emit_f64("chonkengine_decode_seconds_total", "counter", "Cumulative decode seconds.", "",
             s.decode_seconds);
    emit_f64("chonkengine_spec_verify_seconds_total", "counter",
             "Cumulative trunk verify/decode seconds (GPU-timed in fused 1-graph).", "",
             s.spec_verify_seconds);
    emit_f64("chonkengine_spec_draft_seconds_total", "counter",
             "Cumulative MTP drafting seconds (GPU-timed in fused 1-graph).", "",
             s.spec_draft_seconds);
    emit_u64("chonkengine_mtp_rounds_total", "counter", "Total built-in MTP speculative rounds.", "",
             s.mtp_rounds);
    emit_u64("chonkengine_mtp_drafted_tokens_total", "counter", "Total MTP drafted tokens.", "",
             s.mtp_drafted_tokens);
    emit_u64("chonkengine_mtp_accepted_tokens_total", "counter", "Total MTP accepted tokens.",
             "", s.mtp_accepted_tokens);
    emit_u64("chonkengine_mtp_discarded_drafts_total", "counter",
             "Total cached MTP draft tokens discarded without verification.", "",
             s.mtp_discarded_drafts);
    out << "# HELP chonkengine_spec_batch_depth_steps_total Decode steps by chosen batch MTP depth.\n"
           "# TYPE chonkengine_spec_batch_depth_steps_total counter\n";
    for (std::size_t d = 0; d < s.spec_batch_depth_steps.size(); ++d) {
        out << "chonkengine_spec_batch_depth_steps_total{depth=\"" << d << "\"} "
            << s.spec_batch_depth_steps[d] << '\n';
    }
    emit_u64("chonkengine_spec_last_batch_depth", "gauge",
             "Chosen batch MTP draft depth on the most recent decode step.", "",
             s.spec_last_batch_depth);
    emit_u64("chonkengine_lookup_rounds_total", "counter", "Total prompt-lookup speculative rounds.",
             "", s.lookup_rounds);
    emit_u64("chonkengine_lookup_drafted_tokens_total", "counter",
             "Total prompt-lookup drafted tokens.", "", s.lookup_drafted_tokens);
    emit_u64("chonkengine_lookup_accepted_tokens_total", "counter",
             "Total prompt-lookup accepted tokens.", "", s.lookup_accepted_tokens);
    emit_u64("chonkengine_forced_draft_rounds_total", "counter",
             "Rounds that emitted grammar, tool-header or thinking-control tokens as drafts.", "",
             s.forced_draft_rounds);
    emit_u64("chonkengine_forced_draft_tokens_total", "counter",
             "Forced tokens emitted as drafts.", "", s.forced_draft_tokens);
    out << "# HELP chonkengine_plain_rounds_total Sequence rounds without a verified draft, by cause.\n"
           "# TYPE chonkengine_plain_rounds_total counter\n";
    for (std::size_t i = 0; i < s.plain_rounds.size(); ++i) {
        out << "chonkengine_plain_rounds_total{cause=\"" << kPlainCauseNames[i] << "\"} "
            << s.plain_rounds[i] << '\n';
    }
    emit_u64("chonkengine_snapshot_restores_total", "counter", "Total state snapshot restores.", "",
             s.snapshot_restores);
    emit_u64("chonkengine_used_kv_tokens", "gauge", "KV cache tokens in use.", "", s.used_kv_tokens);
    emit_u64("chonkengine_max_kv_tokens", "gauge", "KV cache token capacity.", "", max_kv_tokens);
    emit_u64("chonkengine_evicted_tokens_total", "counter", "Total evicted KV cache tokens.", "",
             s.evicted_tokens_total);
    emit_u64("chonkengine_used_gdp_slots", "gauge", "GDP checkpoint slots in use.", "",
             s.used_gdp_slots);
    emit_u64("chonkengine_max_gdp_slots", "gauge", "Maximum GDP checkpoint slots.", "",
             s.max_gdp_slots);
    emit_f64("chonkengine_kv_cache_memory_gb", "gauge", "KV cache memory footprint in GB.", "",
             kv_cache_memory_gb);
    emit_f64("chonkengine_gdp_cache_memory_gb", "gauge",
             "GDP checkpoint cache memory footprint in GB.", "", sanitize_metric(s.gdp_cache_memory_gb));
    emit_u64("chonkengine_prefill_chunks_total", "counter",
             "Total prefill chunk and packed prefill batch steps executed.", "",
             s.prefill_chunks_total);
    emit_u64("chonkengine_max_active_context_tokens", "gauge",
             "Maximum context length (prompt + generated tokens) across currently active requests.",
             "", s.max_active_context_tokens);
    emit_f64("chonkengine_cache_hit_rate", "gauge", "Prefix cache hit rate.", "", cache_hit_rate);
    emit_u64("chonkengine_scheduler_cancellations_total", "counter",
             "Requests released by scheduler cancellation.", "", s.cancelled_requests);
    emit_u64("chonkengine_preemptions_total", "counter", "Total request preemptions.", "",
             s.preemptions_total);

    res.status = 200;
    res.set_content(out.str(), "text/plain; version=0.0.4; charset=utf-8");
}

void HttpServer::handle_get_server_info(const httplib::Request&, httplib::Response& res) const {
    if (service_ == nullptr) {
        write_unavailable_error(res);
        return;
    }
    const chonkengine::RuntimeStats s = service_->runtime_stats();
    const std::uint32_t max_running =
        s.max_running_requests > 0 ? s.max_running_requests : options_.engine.max_running_requests;
    const std::uint64_t max_kv_tokens = effective_max_kv_tokens(s, options_);
    const nlohmann::json info{
        {"served_model_name", options_.model_id},
        {"model_path", options_.engine.model_dir.string()},
        {"context_length", options_.engine.max_context},
        {"max_running_requests", max_running},
        {"max_queued_requests", options_.engine.max_pending_requests},
        {"max_total_num_tokens", max_kv_tokens},
        {"max_mamba_cache_size", s.max_gdp_slots},
        {"chunked_prefill_size", options_.engine.prefill_chunk},
        {"max_prefill_tokens", options_.engine.prefill_chunk},
        {"tp_size", options_.engine.tp_size},
        {"tp_rank", options_.engine.tp_rank},
        {"enable_cache_report", true},
        {"enable_hierarchical_cache", false},
        {"enable_session_radix_cache", true},
        {"reasoning_parser", "mistral5"},
        {"tool_call_parser", "mistral"},
        {"version", "chonkengine-tp2"},
    };
    res.status = 200;
    res.set_content(info.dump(), "application/json");
}

void HttpServer::handle_get_model_info(const httplib::Request&, httplib::Response& res) const {
    if (service_ == nullptr) {
        write_unavailable_error(res);
        return;
    }
    const nlohmann::json info{
        {"served_model_name", options_.model_id},
        {"model_path", options_.engine.model_dir.string()},
        {"is_generation", true},
    };
    res.status = 200;
    res.set_content(info.dump(), "application/json");
}

void HttpServer::handle_get_load(const httplib::Request&, httplib::Response& res) const {
    if (service_ == nullptr) {
        write_unavailable_error(res);
        return;
    }
    const chonkengine::RuntimeStats s = service_->runtime_stats();
    const std::uint32_t running_reqs = effective_running_requests(s);
    const nlohmann::json load{
        {"num_reqs", running_reqs + s.waiting_requests},
        {"num_waiting_reqs", s.waiting_requests},
        {"token_usage", effective_token_usage(s, options_)},
    };
    res.status = 200;
    res.set_content(load.dump(), "application/json");
}

void HttpServer::handle_tokenize(const httplib::Request& req, httplib::Response& res) const {
    if (service_ == nullptr) {
        write_unavailable_error(res);
        return;
    }
    try {
        RequestJson body = parse_json_body(req);
        if (!body.is_object()) {
            ApiError error;
            error.status  = 400;
            error.message = "tokenize request body must be a JSON object";
            write_openai_error(res, error);
            return;
        }
        if (body.contains("model") && !body.at("model").is_null()) {
            if (!body.at("model").is_string()) {
                ApiError error;
                error.status  = 400;
                error.param   = "model";
                error.message = "model must be a string";
                write_openai_error(res, error);
                return;
            }
            validate_openai_model(body.at("model").get<std::string>(), options_.model_id);
        }

        const bool has_text   = body.contains("text") && !body.at("text").is_null();
        const bool has_prompt = body.contains("prompt") && !body.at("prompt").is_null();
        const bool has_msgs   = body.contains("messages") && !body.at("messages").is_null();

        if (has_text || has_prompt) {
            const char* key = has_text ? "text" : "prompt";
            if (!body.at(key).is_string()) {
                ApiError error;
                error.status  = 400;
                error.param   = key;
                error.message = std::string(key) + " must be a string";
                write_openai_error(res, error);
                return;
            }
            const std::string text = body.at(key).get<std::string>();
            const std::vector<chonkengine::TokenId> tokens = service_->tokenize_text(text);
            const nlohmann::json reply{
                {"tokens", tokens},
                {"count", tokens.size()},
            };
            res.status = 200;
            res.set_content(reply.dump(), "application/json");
            return;
        }

        if (has_msgs) {
            if (!body.contains("model") || body.at("model").is_null()) {
                body["model"] = options_.model_id;
            }
            RequestLimits limits;
            limits.default_max_tokens      = options_.default_max_tokens;
            const OpenAIChatRequest parsed = parse_chat_completion_request(body, limits);
            const int count                = service_->count_prompt_tokens(
                parsed.generation, [&req] { return client_disconnected(req); });
            const nlohmann::json reply{
                {"tokens", nlohmann::json::array()},
                {"count", count},
            };
            res.status = 200;
            res.set_content(reply.dump(), "application/json");
            return;
        }

        ApiError error;
        error.status  = 400;
        error.message = "tokenize request must contain 'text', 'prompt', or 'messages'";
        write_openai_error(res, error);
    } catch (const ApiException& exception) {
        write_openai_error(res, exception.error());
    }
}

bool HttpServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

void HttpServer::attach(GenerationService& service) {
    if (service_ != nullptr) {
        throw std::logic_error("HTTP generation service is already attached");
    }
    service_ = &service;
}

bool HttpServer::listen() {
    if (service_ == nullptr) { throw std::logic_error("HTTP generation service is not attached"); }
    logger_->info("serving {} on http://{}:{}/v1", options_.model_id, options_.host,
                  options_.port);
    if (options_.log_stats_interval_ms != 0) {
        stats_stopping_ = false;
        stats_thread_   = std::thread([this] { run_stats_reporter(); });
    }
    try {
        const bool result = server_.listen_after_bind();
        stop_stats_reporter();
        return result;
    } catch (...) {
        stop_stats_reporter();
        throw;
    }
}

void HttpServer::stop() { server_.stop(); }

} // namespace chonkengine::serve
