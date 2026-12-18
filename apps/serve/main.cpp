// Modified for chonkengine from cinference:apps/serve/main.cpp @ 383e5db. See NOTICE.
// chonkengine changes: spdlog lines instead of the operational log; StartupError → exit code 2.
#include "comm/rank_control.h"
#include "chonkengine/engine.h"
#include "serve/app_support.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <iostream>
#if defined(__linux__)
#    include <malloc.h>
#endif
#include <memory>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>

namespace {

using chonkengine::comm::RankProcess;
static_assert(std::atomic<bool>::is_always_lock_free);

void handle_signal(int) noexcept {
    RankProcess::stop_requested.store(true, std::memory_order_relaxed);
}

bool stopping() {
    return RankProcess::stop_requested.load(std::memory_order_relaxed);
}

// A disconnected peer can strand an entire captured graph. Keep the
// supervisor alive from startup through destruction, even if a CUDA call
// never returns to the engine thread. Clean stops have no watchdog deadline.
std::jthread bound_rank_teardown() {
    return std::jthread([](std::stop_token done) {
        std::stop_callback clean_exit(done, &RankProcess::wake_watchdog);
        RankProcess::watchdog_wake.wait(false, std::memory_order_acquire);
        if (done.stop_requested()) return;
        std::mutex mutex;
        std::unique_lock lock(mutex);
        std::condition_variable_any cv;
        cv.wait_for(lock, done, std::chrono::seconds(5), [] { return false; });
        if (!done.stop_requested()) std::_Exit(EXIT_FAILURE);
    });
}

} // namespace

int main(int argc, char** argv) {
#if defined(__linux__)
    // Cap glibc secondary arenas and route >=128 KiB JSON/token buffers through mmap/munmap so
    // multi-MB HTTP requests across worker threads return memory to the OS immediately.
    (void)::mallopt(M_ARENA_MAX, 4);
    (void)::mallopt(M_MMAP_THRESHOLD, 131072);
#endif
    chonkengine::serve::ServeOptions options;
    try {
        options = chonkengine::serve::parse_serve_options(argc, argv);
    } catch (const std::exception& exception) {
        std::cerr << "chonkengine-serve: " << exception.what() << '\n';
        std::cerr << chonkengine::serve::serve_usage_text(argv[0]);
        return 1;
    }
    if (options.help_requested) {
        std::cout << chonkengine::serve::serve_usage_text(argv[0]);
        return 0;
    }
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    const auto logger = chonkengine::serve::make_logger("chonkengine-serve", options.log_level);

    try {
        // The guard must outlive the engine, service and HTTP server.
        std::jthread teardown;
        if (options.engine.tp_size > 1) teardown = bound_rank_teardown();
        constexpr double kGiB = double(1ull << 30);
        if (options.engine.tp_size > 1 && options.engine.tp_rank > 0) {
            logger->info("starting TP={} rank {} worker (master {}:{})", options.engine.tp_size,
                         options.engine.tp_rank, options.engine.tp_master_addr,
                         options.engine.tp_master_port);
            chonkengine::Engine engine(options.engine);
            const chonkengine::LoadSummary load     = engine.load_summary();
            const chonkengine::MemorySummary memory = engine.memory_summary();
            logger->info(
                "worker rank {} ready: {} ({:.1f} s), VRAM {:.2f} GiB weights + {:.2f} GiB state/ws",
                options.engine.tp_rank, load.model_name, load.load_seconds,
                double(memory.dense_weight_bytes + memory.expert_weight_bytes) / kGiB,
                double(memory.state_bytes + memory.workspace_bytes) / kGiB);
            while (!stopping() && engine.is_available()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (stopping()) engine.request_stop();
            const bool failed = engine.has_failed();
            logger->info("worker rank {} stopped", options.engine.tp_rank);
            return failed ? 1 : 0;
        }

        chonkengine::serve::HttpServer server(options, logger);
        if (!server.bind()) {
            logger->error("cannot bind {}:{}", options.host, options.port);
            return 1;
        }

        chonkengine::serve::GenerationService service(options);
        const chonkengine::LoadSummary load     = service.load_summary();
        const chonkengine::MemorySummary memory = service.memory_summary();
        logger->info("engine ready: {} ({:.1f} s), VRAM {:.2f} GiB weights + {:.2f} GiB state/ws",
                     load.model_name, load.load_seconds,
                     double(memory.dense_weight_bytes + memory.expert_weight_bytes) / kGiB,
                     double(memory.state_bytes + memory.workspace_bytes) / kGiB);

        if (!stopping()) {
            using Clock          = std::chrono::steady_clock;
            const auto warmup_t0 = Clock::now();
            try {
                service.warmup();
                logger->info("warmup {:.2f} s",
                             std::chrono::duration<double>(Clock::now() - warmup_t0).count());
            } catch (const chonkengine::serve::ApiException& error) {
                // Both ranks can receive TERM while the warmup request is queued.
                if (error.error().status != 503 || !stopping() || service.has_failed()) throw;
            }
        }

        bool ok = true;
        if (stopping()) {
            service.request_stop();
        } else {
            server.attach(service);
            if (!options.api_key.empty()) logger->info("bearer API key required");
            std::jthread monitor([&](std::stop_token stop) {
                while (!stop.stop_requested()) {
                    if (stopping()) {
                        service.request_stop();
                    } else if (!service.is_available()) {
                        // Allow probes to observe 503 before closing the listener.
                        std::this_thread::sleep_for(std::chrono::seconds(1));
                    } else {
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                        continue;
                    }
                    server.stop();
                    return;
                }
            });
            ok = server.listen();
        }
        if (service.has_failed() || (!service.is_available() && !stopping())) {
            logger->error("engine stopped while serving");
            return 1;
        }
        // httplib returns false when stop raced with listen_after_bind.
        if (!ok && !stopping()) {
            logger->error("listen failed on {}:{}", options.host, options.port);
            return 1;
        }
        logger->info("server stopped");
        return 0;
    } catch (const chonkengine::comm::RendezvousCancelled& error) {
        logger->info("{}", error.what());
        return 0;
    } catch (const chonkengine::StartupError& error) {
        logger->critical("startup failed: {}", error.what());
        return error.exit_code();
    } catch (const std::exception& exception) {
        logger->critical("{}", exception.what());
        return 1;
    }
}
