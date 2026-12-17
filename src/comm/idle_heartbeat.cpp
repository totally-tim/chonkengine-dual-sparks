#include "comm/idle_heartbeat.h"

#include <sys/socket.h>

#include <cerrno>
#include <stdexcept>
#include <system_error>

namespace chonkengine::comm {
namespace {
constexpr std::uint8_t kAck     = 0xa5;
constexpr std::uint8_t kStop    = 0x5a;
constexpr std::uint8_t kDrained = 0x5b;

void send_idle(int fd, const void* data, std::size_t size) {
    ssize_t written;
    do {
        written = ::send(fd, data, size, MSG_NOSIGNAL | MSG_DONTWAIT);
    } while (written < 0 && errno == EINTR);
    if (written < 0) throw std::system_error(errno, std::generic_category(), "TP idle heartbeat send");
    if (static_cast<std::size_t>(written) != size) {
        throw std::runtime_error("incomplete TP idle heartbeat frame");
    }
}
} // namespace

bool IdleHeartbeat::poll(int fd, Await expected) {
    for (;;) {
        std::uint8_t ack{};
        ssize_t n;
        do {
            n = ::recv(fd, &ack, sizeof(ack), MSG_DONTWAIT);
        } while (n < 0 && errno == EINTR);
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            return false;
        }
        if (n < 0) throw std::system_error(errno, std::generic_category(), "rank 1 idle heartbeat");
        if (n == 0) throw std::runtime_error("rank 1 closed the idle heartbeat connection");
        // TERM on rank 1 can race the shutdown plan. It never suffices
        // as confirmation that the worker drained its final collective.
        if (ack == kStop) return expected == Await::StopRequest;
        if (ack == kDrained && expected == Await::ShutdownAck && !sent_) return true;
        if (!sent_ || ack != kAck) {
            throw std::runtime_error("invalid rank 1 idle heartbeat acknowledgement");
        }
        sent_.reset();
        // A stop request can already be queued behind the reply.
    }
}

bool IdleHeartbeat::tick(int fd, Clock::time_point now) {
    if (poll(fd)) return true;
    if (sent_) {
        if (now - *sent_ >= timeout) throw std::runtime_error("rank 1 idle heartbeat timed out");
        return false;
    }
    const std::uint64_t empty_frame = 0;
    send_idle(fd, &empty_frame, sizeof(empty_frame));
    sent_ = now;
    return false;
}

void IdleHeartbeat::request_stop(int fd) {
    send_idle(fd, &kStop, sizeof(kStop));
}

void IdleHeartbeat::acknowledge_shutdown(int fd) {
    send_idle(fd, &kDrained, sizeof(kDrained));
}

void IdleHeartbeat::reply(int fd) {
    send_idle(fd, &kAck, sizeof(kAck));
}
} // namespace chonkengine::comm
