#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

namespace chonkengine::comm {

// After startup the reverse stream carries one-byte heartbeat replies,
// a worker stop request and a final shutdown acknowledgement. At most
// one heartbeat reply can be pending during active inference.
class IdleHeartbeat {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr auto interval = std::chrono::seconds(3);
    static constexpr auto timeout = std::chrono::seconds(9);

    enum class Await { StopRequest, ShutdownAck };
    bool poll(int fd, Await expected = Await::StopRequest);
    bool tick(int fd, Clock::time_point now);
    static void reply(int fd);
    static void request_stop(int fd);
    static void acknowledge_shutdown(int fd);

private:
    std::optional<Clock::time_point> sent_;
};

} // namespace chonkengine::comm
