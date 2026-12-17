#pragma once

#include <atomic>
#include <cstdint>
#include <exception>

namespace chonkengine::comm {

// chonkengine-serve owns one rank per process. Its supervisor must be able to
// interrupt rendezvous and observe fatal transport errors even while Engine
// construction is blocked in graph warmup. Library code never exits the process.
struct RankProcess {
    static inline std::atomic<bool> stop_requested{false};
    static inline std::atomic_flag watchdog_wake{};

    static void wake_watchdog() noexcept {
        watchdog_wake.test_and_set(std::memory_order_release);
        watchdog_wake.notify_one();
    }
};

struct RendezvousCancelled : std::exception {
    const char* what() const noexcept override { return "TP rendezvous cancelled"; }
};

// Only check TCP when a GPU wait reports a fresh stall. A final stale report
// followed by an orderly close is not evidence of an interrupted collective.
class StalledPeer {
public:
    bool disconnected(int fd, std::uint64_t wait_epoch) noexcept;

private:
    std::uint64_t last_epoch_ = 0;
    bool closed_ = false;
};

} // namespace chonkengine::comm
