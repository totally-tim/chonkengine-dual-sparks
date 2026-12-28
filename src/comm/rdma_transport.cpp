#include "comm/rdma_transport.h"
#include "comm/gid_select.h"
#include "comm/idle_heartbeat.h"
#include "comm/rank_control.h"

#include <arpa/inet.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(CHONKENGINE_HAVE_MLX5DV)
#include <infiniband/mlx5dv.h>
#endif

#if defined(CHONKENGINE_HAVE_BLOOD_RDMA)
#include "blood_rdma_proxy.h"
#endif

namespace chonkengine::comm {
namespace {

constexpr std::uint32_t kHandshakeMagic   = 0x51575450u; // "QWTP"
constexpr std::uint32_t kHandshakeVersion = 7u;          // v7: dual-rail 1-WQE 64B BF + guarded Rail-A RX
constexpr std::uint32_t kBarrierMagic     = 0x51574252u; // "QWBR"
constexpr std::uint32_t kCapFastCtrl      = 1u << 0;
constexpr std::uint32_t kCapOneWqeBf      = 1u << 1;
constexpr std::uint32_t kCapDualOneWqeBf  = 1u << 2;
constexpr std::uint32_t kQpMaxSendWr      = 512u;
constexpr std::uint32_t kQpMaxRecvWr      = 16u;
constexpr std::uint32_t kCqSize           = 1024u;
constexpr std::uint32_t kCtrlQpMaxSendWr  = 512u;
constexpr std::uint32_t kCtrlQpMaxRecvWr  = 16u;
constexpr std::uint32_t kCtrlCqSize       = 256u;
constexpr std::uint32_t kReqInlineData    = 512u;
constexpr std::uint64_t kSignalInterval   = 16ull;
constexpr std::uint64_t kMaxInflightOps   = 128ull; // 256 WRs < kQpMaxSendWr (512)
constexpr std::uint32_t kCtrlHotSpinIters = 15'000'000u; // ~50 ms hot poll on Cortex-X925 before idle backoff
constexpr int kOobConnectTimeoutSec       = 60;

constexpr std::uint8_t kHeartbeatAck     = 0xa5;
constexpr std::uint8_t kHeartbeatStop    = 0x5a;
constexpr std::uint8_t kHeartbeatDrained = 0x5b;

constexpr std::uint32_t kMlx5OpcodeRdmaWrite    = 8u;
constexpr std::uint32_t kMlx5WqeCtrlCqUpdateLe  = 0x08000000u;
constexpr std::uint32_t kMlx5Inline8BBe         = 0x08000080u; // htobe32(0x80000008)

enum class ProxyBackend {
    Ibv,
    CppDirectWqe,
    BloodDirectWqe,
};

inline const char* proxy_backend_name(ProxyBackend b) noexcept {
    switch (b) {
        case ProxyBackend::BloodDirectWqe: return "blood-mlx5dv";
        case ProxyBackend::CppDirectWqe:   return "cpp-mlx5dv";
        case ProxyBackend::Ibv:            return "ibv";
    }
    return "ibv";
}

inline std::uint32_t bswap32_be(std::uint32_t x) noexcept {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    return x;
#else
    return __builtin_bswap32(x);
#endif
}

inline std::uint64_t bswap64_be(std::uint64_t x) noexcept {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    return x;
#else
    return __builtin_bswap64(x);
#endif
}

inline void mlx5_mmio_wmb() noexcept {
#if defined(__aarch64__)
    asm volatile("dsb st" ::: "memory");
#elif defined(__x86_64__)
    asm volatile("sfence" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

// Flat C-ABI descriptors shared bit-for-bit with blood/rdma_proxy/src/lib.blood.
struct Mlx5RailDescC {
    std::uint64_t sq_buf        = 0;
    std::uint64_t dbrec_snd     = 0;
    std::uint64_t bf_reg        = 0;
    std::uint64_t cq_buf        = 0;
    std::uint64_t cq_dbrec      = 0;
    std::uint64_t local_slab    = 0;
    std::uint64_t remote_slab   = 0;
    std::uint32_t sq_mask       = 0;
    std::uint32_t bf_size       = 0;
    std::uint32_t bf_offset     = 0;
    std::uint32_t sqn           = 0;
    std::uint32_t lkey_be       = 0;
    std::uint32_t rkey_be       = 0;
    std::uint32_t sq_pi         = 0;
    std::uint32_t cq_mask       = 0;
    std::uint32_t cq_log_cnt    = 0;
    std::uint32_t cq_ci         = 0;
    std::uint64_t posted_ops    = 0;
    std::uint64_t completed_ops = 0;
    std::uint32_t max_inline    = 0;
    std::uint32_t active        = 0;
    std::uint64_t pad0          = 0;
};
static_assert(sizeof(Mlx5RailDescC) == 128, "Mlx5RailDescC must match Blood Mlx5RailDesc");
static_assert(offsetof(Mlx5RailDescC, sq_mask) == 56);
static_assert(offsetof(Mlx5RailDescC, posted_ops) == 96);

struct Mlx5ProxyConfigC {
    std::uint64_t ring_base           = 0;
    std::uint64_t stop_flag_ptr       = 0;
    std::uint64_t ready_flag_ptr      = 0;
    std::uint64_t posted_seq_ptr      = 0;
    std::uint64_t error_code_ptr      = 0;
    std::uint64_t wait_epoch_ptr      = 0;
    std::uint64_t tx_small_off        = 0;
    std::uint64_t rx_small_off        = 0;
    std::uint64_t tx_large_off        = 0;
    std::uint64_t rx_large_off        = 0;
    std::uint64_t trailer_a_off       = 0;
    std::uint64_t trailer_b_off       = 0;
    std::uint32_t dual_rail_threshold = 0;
    std::uint32_t dual_rail_active    = 0;
    std::uint32_t signal_mask         = 0;
    std::uint32_t max_inflight        = 0;
    std::int32_t  peer_fd             = -1;
    std::uint32_t pad1                = 0;
    Mlx5RailDescC rail_a{};
    Mlx5RailDescC rail_b{};
};
static_assert(sizeof(Mlx5ProxyConfigC) == 376, "Mlx5ProxyConfigC must match Blood Mlx5ProxyConfig");
static_assert(offsetof(Mlx5ProxyConfigC, rail_a) == 120);
static_assert(offsetof(Mlx5ProxyConfigC, rail_b) == 248);

struct Mlx5CtrlRingC {
    std::uint64_t sq_buf             = 0;
    std::uint64_t dbrec_snd          = 0;
    std::uint64_t bf_reg             = 0;
    std::uint64_t cq_buf             = 0;
    std::uint64_t cq_dbrec           = 0;
    std::uint64_t local_tx_base      = 0;
    std::uint64_t local_rx_base      = 0;
    std::uint64_t local_tail_base    = 0;
    std::uint64_t remote_rx_base     = 0;
    std::uint64_t remote_tail_base   = 0;
    std::uint64_t remote_credit_addr = 0;
    std::uint32_t sq_mask            = 0;
    std::uint32_t bf_size            = 0;
    std::uint32_t bf_offset          = 0;
    std::uint32_t sqn                = 0;
    std::uint32_t lkey_be            = 0;
    std::uint32_t rkey_be            = 0;
    std::uint32_t sq_pi              = 0;
    std::uint32_t cq_mask            = 0;
    std::uint32_t cq_log_cnt         = 0;
    std::uint32_t cq_ci              = 0;
    std::uint32_t max_inline         = 0;
    std::uint32_t pad0               = 0;
    std::uint64_t posted_ops         = 0;
    std::uint64_t completed_ops      = 0;
    std::uint64_t credit_ops         = 0;
    std::uint64_t stop_flag_ptr      = 0;
};
static_assert(sizeof(Mlx5CtrlRingC) == 168, "Mlx5CtrlRingC must match Blood Mlx5CtrlRing");
static_assert(offsetof(Mlx5CtrlRingC, sq_mask) == 88);
static_assert(offsetof(Mlx5CtrlRingC, posted_ops) == 136);
static_assert(offsetof(Mlx5CtrlRingC, stop_flag_ptr) == 160);

#if defined(CHONKENGINE_HAVE_BLOOD_RDMA)
struct BloodRdmaThreadGuard {
    bool registered = false;
    BloodRdmaThreadGuard() noexcept : registered(chonk_rdma_thread_enter() == 0) {}
    ~BloodRdmaThreadGuard() noexcept {
        if (registered) { chonk_rdma_thread_leave(); }
    }
};

inline bool ensure_blood_rdma_thread() noexcept {
    thread_local BloodRdmaThreadGuard guard;
    return guard.registered;
}
#endif

struct RailWireInfo {
    std::uint64_t slab_addr;
    std::uint32_t active;
    std::uint32_t qpn;
    std::uint32_t psn;
    std::uint32_t rkey;
    std::uint16_t lid;
    std::uint16_t mtu;
    std::uint32_t pad;
    std::uint8_t gid[16];
};
static_assert(sizeof(RailWireInfo) == 48, "RailWireInfo must have no implicit padding");

struct HandshakeMsg {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint64_t slab_bytes;
    std::uint32_t dual_rail_threshold_bytes;
    std::uint32_t caps;
    RailWireInfo rail_a;
    RailWireInfo rail_b;
    RailWireInfo rail_ctrl;
};
static_assert(sizeof(HandshakeMsg) == 168, "HandshakeMsg must have no implicit padding");

struct RailContext {
    std::string dev_name;
    ibv_context* ctx           = nullptr;
    ibv_pd* pd                 = nullptr;
    ibv_mr* mr                 = nullptr;
    ibv_cq* cq                 = nullptr;
    ibv_qp* qp                 = nullptr;
    ibv_gid local_gid{};
    int gid_index              = kAutoGidIndex;
    ibv_mtu active_mtu         = IBV_MTU_4096;
    std::uint16_t local_lid    = 0;
    std::uint32_t local_psn    = 0;
    std::uint32_t max_inline   = 0;
    bool can_inline_trailer    = false;
    bool initialized           = false;

    // Peer connection state populated during handshake.
    std::uint64_t remote_slab_addr = 0;
    std::uint32_t remote_rkey      = 0;

    // Proxy-thread-only SQ/CQ tracking.
    std::uint64_t posted_ops    = 0;
    std::uint64_t completed_ops = 0;
};

bool is_zero_ibv_gid(const ibv_gid& gid) noexcept {
    std::array<std::uint8_t, 16> raw{};
    std::memcpy(raw.data(), gid.raw, raw.size());
    return is_zero_gid(raw);
}

void destroy_rail(RailContext& rail) noexcept {
    if (rail.qp != nullptr) {
        (void)ibv_destroy_qp(rail.qp);
        rail.qp = nullptr;
    }
    if (rail.cq != nullptr) {
        (void)ibv_destroy_cq(rail.cq);
        rail.cq = nullptr;
    }
    if (rail.mr != nullptr) {
        (void)ibv_dereg_mr(rail.mr);
        rail.mr = nullptr;
    }
    if (rail.pd != nullptr) {
        (void)ibv_dealloc_pd(rail.pd);
        rail.pd = nullptr;
    }
    if (rail.ctx != nullptr) {
        (void)ibv_close_device(rail.ctx);
        rail.ctx = nullptr;
    }
    rail.initialized = false;
}

void send_all(int fd, const void* data, std::size_t bytes) {
    const auto* ptr   = static_cast<const std::uint8_t*>(data);
    std::size_t total = 0;
    while (total < bytes) {
        const ssize_t n = ::send(fd, ptr + total, bytes - total, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) { continue; }
            throw std::runtime_error(std::string("OOB TCP send failed: ") + std::strerror(errno));
        }
        if (n == 0) { throw std::runtime_error("OOB TCP send: peer closed connection"); }
        total += static_cast<std::size_t>(n);
    }
}

void recv_all(int fd, void* data, std::size_t bytes) {
    auto* ptr         = static_cast<std::uint8_t*>(data);
    std::size_t total = 0;
    while (total < bytes) {
        const ssize_t n = ::recv(fd, ptr + total, bytes - total, 0);
        if (n < 0) {
            if (errno == EINTR) { continue; }
            throw std::runtime_error(std::string("OOB TCP recv failed: ") + std::strerror(errno));
        }
        if (n == 0) { throw std::runtime_error("OOB TCP recv: peer closed connection"); }
        total += static_cast<std::size_t>(n);
    }
}

void set_tcp_nodelay(int fd) {
    int one = 1;
    if (::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0) {
        std::fprintf(stderr, "[chonkengine::comm] warn: setsockopt(TCP_NODELAY) failed: %s\n",
                     std::strerror(errno));
    }
}

sockaddr_in resolve_master(const std::string& master_addr, int port) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<std::uint16_t>(port));

    if (::inet_pton(AF_INET, master_addr.c_str(), &addr.sin_addr) != 1) {
        addrinfo hints{};
        hints.ai_family   = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res     = nullptr;
        const int gai     = ::getaddrinfo(master_addr.c_str(), nullptr, &hints, &res);
        if (gai != 0 || res == nullptr) {
            throw std::runtime_error("OOB getaddrinfo(" + master_addr +
                                     ") failed: " + gai_strerror(gai));
        }
        addr.sin_addr = reinterpret_cast<sockaddr_in*>(res->ai_addr)->sin_addr;
        ::freeaddrinfo(res);
    }

    return addr;
}

// Before the two ranks connect, no collective can be outstanding. Bound
// every wait here so a signal on another thread can also cancel startup.
struct RendezvousSocket {
    int fd;
    explicit RendezvousSocket(int socket) : fd(socket) {}
    RendezvousSocket(const RendezvousSocket&) = delete;
    RendezvousSocket& operator=(const RendezvousSocket&) = delete;
    ~RendezvousSocket() {
        if (fd >= 0) ::close(fd);
    }

    void set_nonblocking(bool enabled) const {
        const int flags = ::fcntl(fd, F_GETFL);
        if (flags < 0 ||
            ::fcntl(fd, F_SETFL, enabled ? flags | O_NONBLOCK : flags & ~O_NONBLOCK) < 0) {
            throw std::system_error(errno, std::generic_category(), "OOB socket flags");
        }
    }

    int connected() {
        set_nonblocking(false);
        set_tcp_nodelay(fd);
        return std::exchange(fd, -1);
    }
};

void check_rendezvous(std::chrono::steady_clock::time_point deadline) {
    if (RankProcess::stop_requested.load(std::memory_order_relaxed)) {
        throw RendezvousCancelled{};
    }
    if (std::chrono::steady_clock::now() >= deadline) {
        throw std::runtime_error("OOB TP rendezvous timed out after " +
                                 std::to_string(kOobConnectTimeoutSec) + "s");
    }
}

void wait_for_socket(int fd, short events, std::chrono::steady_clock::time_point deadline) {
    pollfd pfd{fd, events, 0};
    for (;;) {
        check_rendezvous(deadline);
        const int n = ::poll(&pfd, 1, 100);
        if (n > 0) return;
        if (n < 0 && errno != EINTR) {
            throw std::system_error(errno, std::generic_category(), "OOB rendezvous poll");
        }
    }
}

int open_oob(const TpConfig& config) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(kOobConnectTimeoutSec);
    sockaddr_in addr = resolve_master(config.master_addr, config.master_port);
    for (;;) {
        check_rendezvous(deadline);
        RendezvousSocket sock{::socket(AF_INET, SOCK_STREAM, 0)};
        if (sock.fd < 0) throw std::system_error(errno, std::generic_category(), "OOB socket");
        sock.set_nonblocking(true);
        if (config.rank == 0) {
            const int one = 1;
            if (::setsockopt(sock.fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) < 0 ||
                ::bind(sock.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
                ::listen(sock.fd, 4) < 0) {
                throw std::system_error(errno, std::generic_category(), "OOB listen on port " +
                                        std::to_string(config.master_port));
            }
            for (;;) {
                wait_for_socket(sock.fd, POLLIN, deadline);
                RendezvousSocket peer{::accept(sock.fd, nullptr, nullptr)};
                if (peer.fd >= 0) return peer.connected();
                if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                    throw std::system_error(errno, std::generic_category(), "OOB accept");
                }
            }
        }

        if (::connect(sock.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            return sock.connected();
        }
        if (errno == EINPROGRESS) {
            wait_for_socket(sock.fd, POLLOUT, deadline);
            int err = 0;
            socklen_t len = sizeof(err);
            if (::getsockopt(sock.fd, SOL_SOCKET, SO_ERROR, &err, &len) != 0) {
                throw std::system_error(errno, std::generic_category(), "OOB connect status");
            }
            if (!err) return sock.connected();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

GidType read_gid_type(const std::string& dev_name, int gid_index,
                      std::string* raw_type_out = nullptr) noexcept {
#if defined(__linux__)
    char path[256];
    std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d",
                  dev_name.c_str(), gid_index);
    std::FILE* f = std::fopen(path, "r");
    if (f == nullptr) { return GidType::Unknown; }
    char buf[64]{};
    const bool ok = (std::fgets(buf, sizeof(buf), f) != nullptr);
    std::fclose(f);
    if (!ok) { return GidType::Unknown; }
    std::size_t n = std::strlen(buf);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) { buf[--n] = '\0'; }
    if (raw_type_out != nullptr) { *raw_type_out = buf; }
    return (std::strstr(buf, "RoCE v2") != nullptr) ? GidType::RoceV2 : GidType::Other;
#else
    static_cast<void>(dev_name);
    static_cast<void>(gid_index);
    static_cast<void>(raw_type_out);
    return GidType::Unknown;
#endif
}

void check_rocev2_gid_type(const std::string& dev_name, int gid_index) noexcept {
    std::string raw_type;
    const GidType gt = read_gid_type(dev_name, gid_index, &raw_type);
    if (gt == GidType::Other) {
        std::fprintf(stderr,
                     "[chonkengine::comm] warn: '%s' gid[%d] type is '%s' (expected 'RoCE v2')\n",
                     dev_name.c_str(), gid_index, raw_type.c_str());
    }
}

int resolve_rail_gid(const RailContext& rail, const ibv_port_attr& port_attr, int requested_gid,
                     ibv_gid& gid_out) {
    const int tbl_len = std::min<int>(port_attr.gid_tbl_len, kMaxGidIndex + 1);
    if (requested_gid != kAutoGidIndex) {
        if (requested_gid < 0 || requested_gid >= tbl_len) { return -1; }
        if (ibv_query_gid(rail.ctx, 1, requested_gid, &gid_out) != 0 || is_zero_ibv_gid(gid_out)) {
            return -1;
        }
        return requested_gid;
    }

    std::vector<GidEntry> entries;
    entries.reserve(static_cast<std::size_t>(std::max(0, tbl_len)));
    bool try_query_ex = true;
    for (int i = 0; i < tbl_len; ++i) {
        std::array<std::uint8_t, 16> raw{};
        GidType gt = GidType::Unknown;
        bool valid = false;

        if (try_query_ex) {
            ibv_gid_entry ex{};
            errno        = 0;
            const int rc = ibv_query_gid_ex(rail.ctx, 1u, static_cast<std::uint32_t>(i), &ex, 0u);
            if (rc == 0) {
                std::memcpy(raw.data(), ex.gid.raw, raw.size());
                if (!is_zero_gid(raw)) {
                    gt    = (ex.gid_type == IBV_GID_TYPE_ROCE_V2) ? GidType::RoceV2 : GidType::Other;
                    valid = true;
                }
            } else {
                const int err = (rc > 0) ? rc : errno;
                if (err == ENODATA) {
                    continue;
                } else if (err == EOPNOTSUPP || err == ENOSYS) {
                    try_query_ex = false;
                } else {
                    continue;
                }
            }
        }

        if (!try_query_ex) {
            ibv_gid g{};
            if (ibv_query_gid(rail.ctx, 1, i, &g) != 0) { continue; }
            std::memcpy(raw.data(), g.raw, raw.size());
            if (!is_zero_gid(raw)) {
                gt    = read_gid_type(rail.dev_name, i);
                valid = true;
            }
        }

        if (valid) { entries.push_back(GidEntry{i, raw, gt}); }
    }

    const int chosen = select_rocev2_gid_index(entries);
    if (chosen < 0) { return -1; }
    for (const auto& e : entries) {
        if (e.index == chosen) {
            std::memcpy(gid_out.raw, e.raw.data(), e.raw.size());
            return chosen;
        }
    }
    return -1;
}

ibv_qp* create_rc_qp_with_inline(ibv_pd* pd,
                                 ibv_cq* cq,
                                 std::uint32_t max_send_wr,
                                 std::uint32_t max_recv_wr,
                                 std::uint32_t& granted_inline_out) noexcept {
    constexpr std::uint32_t kInlineLadder[] = {kReqInlineData, 256u, 128u, 64u, 0u};
    for (std::uint32_t req_inline : kInlineLadder) {
        ibv_qp_init_attr qp_init{};
        qp_init.send_cq             = cq;
        qp_init.recv_cq             = cq;
        qp_init.qp_type             = IBV_QPT_RC;
        qp_init.sq_sig_all          = 0; // selective signaling
        qp_init.cap.max_send_wr     = max_send_wr;
        qp_init.cap.max_recv_wr     = max_recv_wr;
        qp_init.cap.max_send_sge    = 2;
        qp_init.cap.max_recv_sge    = 1;
        qp_init.cap.max_inline_data = req_inline;

        ibv_qp* qp = ibv_create_qp(pd, &qp_init);
        if (qp != nullptr) {
            granted_inline_out = qp_init.cap.max_inline_data;
            return qp;
        }
    }
    granted_inline_out = 0u;
    return nullptr;
}

void transition_qp_init(ibv_qp* qp, const std::string& label) {
    ibv_qp_attr init_attr{};
    init_attr.qp_state        = IBV_QPS_INIT;
    init_attr.pkey_index      = 0;
    init_attr.port_num        = 1;
    init_attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;

    const int rc = ibv_modify_qp(
        qp, &init_attr,
        IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    if (rc != 0) {
        throw std::runtime_error("ibv_modify_qp(INIT, '" + label +
                                 "') failed: " + std::strerror(rc));
    }
}

void connect_qp_rtr_rts(ibv_qp* qp,
                        const std::string& label,
                        ibv_mtu local_mtu,
                        std::uint32_t local_psn,
                        const RailWireInfo& remote,
                        std::uint32_t remote_qpn,
                        std::uint32_t remote_psn,
                        int gid_index) {
    ibv_qp_attr rtr{};
    rtr.qp_state              = IBV_QPS_RTR;
    rtr.path_mtu              = std::min(local_mtu, static_cast<ibv_mtu>(remote.mtu));
    rtr.dest_qp_num           = remote_qpn;
    rtr.rq_psn                = remote_psn;
    rtr.max_dest_rd_atomic    = 1;
    rtr.min_rnr_timer         = 12;
    rtr.ah_attr.is_global     = 1;
    std::memcpy(rtr.ah_attr.grh.dgid.raw, remote.gid, sizeof(remote.gid));
    rtr.ah_attr.grh.sgid_index    = static_cast<std::uint8_t>(gid_index);
    rtr.ah_attr.grh.hop_limit     = 64;
    rtr.ah_attr.grh.traffic_class = 0;
    rtr.ah_attr.grh.flow_label    = 0;
    rtr.ah_attr.dlid              = remote.lid;
    rtr.ah_attr.sl                = 0;
    rtr.ah_attr.src_path_bits     = 0;
    rtr.ah_attr.port_num          = 1;

    int rc = ibv_modify_qp(
        qp, &rtr,
        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
            IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc != 0) {
        throw std::runtime_error("ibv_modify_qp(RTR, '" + label +
                                 "') failed: " + std::strerror(rc));
    }

    ibv_qp_attr rts{};
    rts.qp_state      = IBV_QPS_RTS;
    rts.timeout       = 11; // 4.096 us * 2^11 = 8.4 ms (fast RoCEv2 tail recovery on direct 200GbE)
    rts.retry_cnt     = 7;
    rts.rnr_retry     = 7;
    rts.sq_psn        = local_psn;
    rts.max_rd_atomic = 1;

    rc = ibv_modify_qp(
        qp, &rts,
        IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
            IBV_QP_MAX_QP_RD_ATOMIC);
    if (rc != 0) {
        throw std::runtime_error("ibv_modify_qp(RTS, '" + label +
                                 "') failed: " + std::strerror(rc));
    }
}

bool init_rail_local(RailContext& rail,
                     const std::string& dev_name,
                     int gid_index,
                     int rank,
                     std::uint32_t rail_idx,
                     void* slab_host,
                     std::size_t slab_bytes,
                     bool required) {
    rail.dev_name = dev_name;

    int num_devs         = 0;
    ibv_device** devlist = ibv_get_device_list(&num_devs);
    if (devlist == nullptr || num_devs <= 0) {
        if (devlist != nullptr) { ibv_free_device_list(devlist); }
        if (required) { throw std::runtime_error("ibv_get_device_list returned no RDMA devices"); }
        return false;
    }

    ibv_device* matched = nullptr;
    for (int i = 0; i < num_devs; ++i) {
        const char* name = ibv_get_device_name(devlist[i]);
        if (name != nullptr && dev_name == name) {
            matched = devlist[i];
            break;
        }
    }

    if (matched == nullptr) {
        ibv_free_device_list(devlist);
        if (required) {
            throw std::runtime_error("RDMA device '" + dev_name + "' not found");
        }
        std::fprintf(stderr,
                     "[chonkengine::comm] warn: optional rail device '%s' not found; falling back\n",
                     dev_name.c_str());
        return false;
    }

    rail.ctx = ibv_open_device(matched);
    ibv_free_device_list(devlist);
    if (rail.ctx == nullptr) {
        if (required) {
            throw std::runtime_error("ibv_open_device('" + dev_name + "') failed");
        }
        return false;
    }

    ibv_port_attr port_attr{};
    if (ibv_query_port(rail.ctx, 1, &port_attr) != 0) {
        destroy_rail(rail);
        if (required) {
            throw std::runtime_error("ibv_query_port('" + dev_name + "', 1) failed");
        }
        return false;
    }
    if (port_attr.state != IBV_PORT_ACTIVE) {
        destroy_rail(rail);
        if (required) {
            throw std::runtime_error("RDMA device '" + dev_name + "' port 1 is not ACTIVE (state=" +
                                     std::to_string(static_cast<int>(port_attr.state)) + ")");
        }
        std::fprintf(stderr,
                     "[chonkengine::comm] warn: optional rail '%s' port 1 not active; falling back\n",
                     dev_name.c_str());
        return false;
    }

    const int resolved_gid = resolve_rail_gid(rail, port_attr, gid_index, rail.local_gid);
    if (resolved_gid < 0) {
        destroy_rail(rail);
        if (required) {
            if (gid_index == kAutoGidIndex) {
                throw std::runtime_error(
                    "No verified RoCE v2 GID found on RDMA device '" + dev_name +
                    "' (inspected " + std::to_string(port_attr.gid_tbl_len) +
                    " entries; check /sys/class/infiniband/" + dev_name +
                    "/ports/1/gid_attrs/types/* or pass --tp-gid N)");
            }
            throw std::runtime_error("ibv_query_gid('" + dev_name + "', gid_index=" +
                                     std::to_string(gid_index) + ") returned invalid/zero GID");
        }
        if (gid_index == kAutoGidIndex) {
            std::fprintf(stderr,
                         "[chonkengine::comm] warn: optional rail '%s' has no verified RoCE v2 "
                         "GID; falling back\n",
                         dev_name.c_str());
        } else {
            std::fprintf(stderr,
                         "[chonkengine::comm] warn: optional rail '%s' gid[%d] invalid; falling back\n",
                         dev_name.c_str(), gid_index);
        }
        return false;
    }

    rail.gid_index = resolved_gid;
    if (gid_index == kAutoGidIndex) {
        std::array<std::uint8_t, 16> raw{};
        std::memcpy(raw.data(), rail.local_gid.raw, raw.size());
        const std::string gid_str = format_gid(raw);
        std::fprintf(stderr,
                     "[chonkengine::comm] info: rail '%s' auto-selected gid[%d] (%s, RoCE v2)\n",
                     dev_name.c_str(), resolved_gid, gid_str.c_str());
    } else {
        check_rocev2_gid_type(dev_name, resolved_gid);
    }

    rail.active_mtu = port_attr.active_mtu;
    rail.local_lid  = port_attr.lid;
    rail.local_psn  = (0x123456u ^ (static_cast<std::uint32_t>(rank) << 12) ^ (rail_idx << 4)) &
                     0xffffffu;

    rail.pd = ibv_alloc_pd(rail.ctx);
    if (rail.pd == nullptr) {
        destroy_rail(rail);
        if (required) { throw std::runtime_error("ibv_alloc_pd('" + dev_name + "') failed"); }
        return false;
    }

    rail.mr = ibv_reg_mr(rail.pd, slab_host, slab_bytes,
                         IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (rail.mr == nullptr) {
        const int err = errno;
        destroy_rail(rail);
        if (required) {
            throw std::runtime_error("ibv_reg_mr('" + dev_name + "', " +
                                     std::to_string(slab_bytes) +
                                     " bytes) failed: " + std::strerror(err));
        }
        return false;
    }

    rail.cq = ibv_create_cq(rail.ctx, static_cast<int>(kCqSize), nullptr, nullptr, 0);
    if (rail.cq == nullptr) {
        destroy_rail(rail);
        if (required) { throw std::runtime_error("ibv_create_cq('" + dev_name + "') failed"); }
        return false;
    }

    rail.qp = create_rc_qp_with_inline(rail.pd, rail.cq, kQpMaxSendWr, kQpMaxRecvWr,
                                       rail.max_inline);
    if (rail.qp == nullptr) {
        destroy_rail(rail);
        if (required) { throw std::runtime_error("ibv_create_qp('" + dev_name + "') failed"); }
        return false;
    }

    rail.can_inline_trailer = (rail.max_inline >= sizeof(std::uint64_t));

    try {
        transition_qp_init(rail.qp, dev_name);
    } catch (...) {
        destroy_rail(rail);
        if (required) { throw; }
        return false;
    }

    rail.initialized = true;
    return true;
}

RailWireInfo pack_wire_info(const RailContext& rail, void* slab_host) noexcept {
    RailWireInfo info{};
    if (!rail.initialized) { return info; }
    info.active    = 1u;
    info.qpn       = rail.qp->qp_num;
    info.psn       = rail.local_psn;
    info.rkey      = rail.mr->rkey;
    info.lid       = rail.local_lid;
    info.mtu       = static_cast<std::uint16_t>(rail.active_mtu);
    info.slab_addr = reinterpret_cast<std::uint64_t>(slab_host);
    std::memcpy(info.gid, rail.local_gid.raw, sizeof(info.gid));
    return info;
}

void connect_rail_rtr_rts(RailContext& rail, const RailWireInfo& remote) {
    if (rail.gid_index < 0 || rail.gid_index > kMaxGidIndex) {
        throw std::logic_error("connect_rail_rtr_rts('" + rail.dev_name +
                               "'): unresolved gid_index " + std::to_string(rail.gid_index));
    }
    rail.remote_slab_addr = remote.slab_addr;
    rail.remote_rkey      = remote.rkey;
    connect_qp_rtr_rts(rail.qp, rail.dev_name, rail.active_mtu, rail.local_psn, remote,
                       remote.qpn, remote.psn, rail.gid_index);
}

#if defined(CHONKENGINE_HAVE_MLX5DV)
bool init_mlx5dv_rail_desc(ibv_qp* qp,
                           ibv_cq* cq,
                           ibv_mr* mr,
                           void* slab_host,
                           std::uint32_t max_inline,
                           Mlx5RailDescC& out) noexcept {
    if (qp == nullptr || cq == nullptr || mr == nullptr || slab_host == nullptr) { return false; }
    mlx5dv_qp dv_qp{};
    mlx5dv_cq dv_cq{};
    mlx5dv_obj obj{};
    obj.qp.in  = qp;
    obj.qp.out = &dv_qp;
    obj.cq.in  = cq;
    obj.cq.out = &dv_cq;
    if (mlx5dv_init_obj(&obj, MLX5DV_OBJ_QP | MLX5DV_OBJ_CQ) != 0) { return false; }
    if (dv_qp.sq.stride != 64u || dv_cq.cqe_size != 64u || dv_qp.sq.wqe_cnt < 256u ||
        (dv_qp.sq.wqe_cnt & (dv_qp.sq.wqe_cnt - 1u)) != 0u || dv_cq.cqe_cnt < 64u ||
        (dv_cq.cqe_cnt & (dv_cq.cqe_cnt - 1u)) != 0u || dv_qp.sq.buf == nullptr ||
        dv_qp.dbrec == nullptr || dv_qp.bf.reg == nullptr || dv_cq.buf == nullptr ||
        dv_cq.dbrec == nullptr) {
        return false;
    }
    std::uint32_t cq_log = 0;
    for (std::uint32_t c = dv_cq.cqe_cnt; c > 1u; c >>= 1u) { ++cq_log; }

    out               = Mlx5RailDescC{};
    out.sq_buf        = reinterpret_cast<std::uintptr_t>(dv_qp.sq.buf);
    out.dbrec_snd     = reinterpret_cast<std::uintptr_t>(&dv_qp.dbrec[1]); // MLX5_SND_DBR == 1
    out.bf_reg        = reinterpret_cast<std::uintptr_t>(dv_qp.bf.reg);
    out.cq_buf        = reinterpret_cast<std::uintptr_t>(dv_cq.buf);
    out.cq_dbrec      = reinterpret_cast<std::uintptr_t>(dv_cq.dbrec);
    out.local_slab    = reinterpret_cast<std::uintptr_t>(slab_host);
    out.sq_mask       = dv_qp.sq.wqe_cnt - 1u;
    out.bf_size       = dv_qp.bf.size;
    out.bf_offset     = 0u;
    out.sqn           = qp->qp_num;
    out.lkey_be       = bswap32_be(mr->lkey);
    out.sq_pi         = 0u;
    out.cq_mask       = dv_cq.cqe_cnt - 1u;
    out.cq_log_cnt    = cq_log;
    out.cq_ci         = 0u;
    out.posted_ops    = 0u;
    out.completed_ops = 0u;
    out.max_inline    = max_inline;
    out.active        = 1u;
    return true;
}

inline void mlx5_ring_doorbell_u64_cpp(std::uint64_t dbrec_snd_addr,
                                       std::uint32_t dbrec_be,
                                       std::uint64_t bf_addr,
                                       std::uint64_t bf_val) noexcept {
    mlx5_mmio_wmb();
    *reinterpret_cast<volatile std::uint32_t*>(static_cast<std::uintptr_t>(dbrec_snd_addr)) =
        dbrec_be;
    mlx5_mmio_wmb();
    *reinterpret_cast<volatile std::uint64_t*>(static_cast<std::uintptr_t>(bf_addr)) = bf_val;
    mlx5_mmio_wmb();
}

// Batched dual-rail doorbell: writes both dbrecs before one dsb st, then both BF MMIOs before one
// trailing dsb st (1 barrier pair for both rails instead of 2 independent sequences).
inline void mlx5_ring_doorbell_dual_u64_cpp(std::uint64_t dbrec_a,
                                            std::uint32_t db_be_a,
                                            std::uint64_t bf_a,
                                            std::uint64_t val_a,
                                            std::uint64_t dbrec_b,
                                            std::uint32_t db_be_b,
                                            std::uint64_t bf_b,
                                            std::uint64_t val_b) noexcept {
    mlx5_mmio_wmb();
    *reinterpret_cast<volatile std::uint32_t*>(static_cast<std::uintptr_t>(dbrec_a)) = db_be_a;
    *reinterpret_cast<volatile std::uint32_t*>(static_cast<std::uintptr_t>(dbrec_b)) = db_be_b;
    mlx5_mmio_wmb();
    *reinterpret_cast<volatile std::uint64_t*>(static_cast<std::uintptr_t>(bf_a)) = val_a;
    *reinterpret_cast<volatile std::uint64_t*>(static_cast<std::uintptr_t>(bf_b)) = val_b;
    mlx5_mmio_wmb();
}

inline void mlx5_ring_doorbell_bf64_cpp(std::uint64_t dbrec_snd_addr,
                                        std::uint32_t dbrec_be,
                                        std::uint64_t bf_addr,
                                        std::uint64_t wqe_addr) noexcept {
    mlx5_mmio_wmb();
    *reinterpret_cast<volatile std::uint32_t*>(static_cast<std::uintptr_t>(dbrec_snd_addr)) =
        dbrec_be;
    mlx5_mmio_wmb();
    const auto* src = reinterpret_cast<const std::uint64_t*>(static_cast<std::uintptr_t>(wqe_addr));
    auto* dst = reinterpret_cast<volatile std::uint64_t*>(static_cast<std::uintptr_t>(bf_addr));
    const std::uint64_t s0 = src[0], s1 = src[1], s2 = src[2], s3 = src[3];
    const std::uint64_t s4 = src[4], s5 = src[5], s6 = src[6], s7 = src[7];
    dst[0] = s0; dst[1] = s1; dst[2] = s2; dst[3] = s3;
    dst[4] = s4; dst[5] = s5; dst[6] = s6; dst[7] = s7;
    mlx5_mmio_wmb();
}

inline void mlx5_ring_doorbell_dual_bf64_cpp(std::uint64_t dbrec_a,
                                             std::uint32_t db_be_a,
                                             std::uint64_t bf_a,
                                             std::uint64_t wqe_a,
                                             std::uint64_t dbrec_b,
                                             std::uint32_t db_be_b,
                                             std::uint64_t bf_b,
                                             std::uint64_t wqe_b) noexcept {
    mlx5_mmio_wmb();
    *reinterpret_cast<volatile std::uint32_t*>(static_cast<std::uintptr_t>(dbrec_a)) = db_be_a;
    *reinterpret_cast<volatile std::uint32_t*>(static_cast<std::uintptr_t>(dbrec_b)) = db_be_b;
    mlx5_mmio_wmb();
    const auto* sa = reinterpret_cast<const std::uint64_t*>(static_cast<std::uintptr_t>(wqe_a));
    auto* da       = reinterpret_cast<volatile std::uint64_t*>(static_cast<std::uintptr_t>(bf_a));
    const std::uint64_t a0 = sa[0], a1 = sa[1], a2 = sa[2], a3 = sa[3];
    const std::uint64_t a4 = sa[4], a5 = sa[5], a6 = sa[6], a7 = sa[7];
    da[0] = a0; da[1] = a1; da[2] = a2; da[3] = a3;
    da[4] = a4; da[5] = a5; da[6] = a6; da[7] = a7;
    const auto* sb = reinterpret_cast<const std::uint64_t*>(static_cast<std::uintptr_t>(wqe_b));
    auto* db       = reinterpret_cast<volatile std::uint64_t*>(static_cast<std::uintptr_t>(bf_b));
    const std::uint64_t b0 = sb[0], b1 = sb[1], b2 = sb[2], b3 = sb[3];
    const std::uint64_t b4 = sb[4], b5 = sb[5], b6 = sb[6], b7 = sb[7];
    db[0] = b0; db[1] = b1; db[2] = b2; db[3] = b3;
    db[4] = b4; db[5] = b5; db[6] = b6; db[7] = b7;
    mlx5_mmio_wmb();
}

inline std::uint64_t mlx5_write_wqe_pair_cpp(std::uint64_t sq_buf,
                                             std::uint32_t sq_mask,
                                             std::uint32_t pi0,
                                             std::uint32_t sqn,
                                             std::uint32_t lkey_be,
                                             std::uint32_t rkey_be,
                                             std::uint64_t laddr,
                                             std::uint64_t raddr,
                                             std::uint32_t bytes,
                                             std::uint64_t rtrailer,
                                             std::uint64_t tag,
                                             bool signaled) noexcept {
    auto* w0 = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uintptr_t>(sq_buf + (static_cast<std::uint64_t>(pi0 & sq_mask) << 6)));
    w0[0] = bswap32_be(((pi0 & 0xFFFFu) << 8) | kMlx5OpcodeRdmaWrite);
    w0[1] = bswap32_be((sqn << 8) | 3u);
    w0[2] = 0u;
    w0[3] = 0u;

    const std::uint64_t ra0_be = bswap64_be(raddr);
    w0[4] = static_cast<std::uint32_t>(ra0_be);
    w0[5] = static_cast<std::uint32_t>(ra0_be >> 32);
    w0[6] = rkey_be;
    w0[7] = 0u;

    w0[8]  = bswap32_be(bytes);
    w0[9]  = lkey_be;
    const std::uint64_t la0_be = bswap64_be(laddr);
    w0[10] = static_cast<std::uint32_t>(la0_be);
    w0[11] = static_cast<std::uint32_t>(la0_be >> 32);

    const std::uint32_t pi1 = pi0 + 1u;
    auto* w1 = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uintptr_t>(sq_buf + (static_cast<std::uint64_t>(pi1 & sq_mask) << 6)));
    const std::uint32_t c1_w0 = bswap32_be(((pi1 & 0xFFFFu) << 8) | kMlx5OpcodeRdmaWrite);
    const std::uint32_t c1_w1 = bswap32_be((sqn << 8) | 3u);
    w1[0] = c1_w0;
    w1[1] = c1_w1;
    w1[2] = signaled ? kMlx5WqeCtrlCqUpdateLe : 0u;
    w1[3] = 0u;

    const std::uint64_t ra1_be = bswap64_be(rtrailer);
    w1[4] = static_cast<std::uint32_t>(ra1_be);
    w1[5] = static_cast<std::uint32_t>(ra1_be >> 32);
    w1[6] = rkey_be;
    w1[7] = 0u;

    w1[8]  = kMlx5Inline8BBe;
    w1[9]  = static_cast<std::uint32_t>(tag);
    w1[10] = static_cast<std::uint32_t>(tag >> 32);
    w1[11] = 0u;

    return (static_cast<std::uint64_t>(c1_w1) << 32) | static_cast<std::uint64_t>(c1_w0);
}

inline std::pair<std::uint64_t, std::uint32_t> mlx5_write_wqe_inline_pair_cpp(
    std::uint64_t sq_buf,
    std::uint32_t sq_mask,
    std::uint32_t pi0,
    std::uint32_t sqn,
    std::uint32_t rkey_be,
    std::uint64_t src_addr,
    std::uint64_t raddr,
    std::uint32_t bytes,
    std::uint64_t rtrailer,
    std::uint64_t tag,
    bool signaled) noexcept {
    const std::uint64_t sq_byte_mask = (static_cast<std::uint64_t>(sq_mask + 1u) << 6) - 1ull;
    const std::uint64_t base0        = static_cast<std::uint64_t>(pi0 & sq_mask) << 6;
    const std::uint32_t total_b      = 36u + bytes;
    const std::uint32_t ds           = (total_b + 15u) >> 4;
    const std::uint32_t bbs0         = (ds + 3u) >> 2;

    auto* w0 = reinterpret_cast<std::uint32_t*>(static_cast<std::uintptr_t>(sq_buf + base0));
    w0[0]    = bswap32_be(((pi0 & 0xFFFFu) << 8) | kMlx5OpcodeRdmaWrite);
    w0[1]    = bswap32_be((sqn << 8) | ds);
    w0[2]    = 0u;
    w0[3]    = 0u;

    const std::uint64_t ra0_be = bswap64_be(raddr);
    w0[4] = static_cast<std::uint32_t>(ra0_be);
    w0[5] = static_cast<std::uint32_t>(ra0_be >> 32);
    w0[6] = rkey_be;
    w0[7] = 0u;
    w0[8] = bswap32_be(0x80000000u | bytes);

    const auto* src_u8 = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(src_addr));
    auto* sq_u8        = reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(sq_buf));
    const std::uint64_t dst_start = (base0 + 36ull) & sq_byte_mask;
    const std::uint64_t ring_sz   = sq_byte_mask + 1ull;
    const std::uint64_t first     = std::min<std::uint64_t>(bytes, ring_sz - dst_start);
    if (first > 0) { std::memcpy(sq_u8 + dst_start, src_u8, first); }
    if (bytes > first) { std::memcpy(sq_u8, src_u8 + first, bytes - first); }

    const std::uint32_t pi1 = pi0 + bbs0;
    auto* w1 = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uintptr_t>(sq_buf + (static_cast<std::uint64_t>(pi1 & sq_mask) << 6)));
    const std::uint32_t c1_w0 = bswap32_be(((pi1 & 0xFFFFu) << 8) | kMlx5OpcodeRdmaWrite);
    const std::uint32_t c1_w1 = bswap32_be((sqn << 8) | 3u);
    w1[0] = c1_w0;
    w1[1] = c1_w1;
    w1[2] = signaled ? kMlx5WqeCtrlCqUpdateLe : 0u;
    w1[3] = 0u;

    const std::uint64_t ra1_be = bswap64_be(rtrailer);
    w1[4] = static_cast<std::uint32_t>(ra1_be);
    w1[5] = static_cast<std::uint32_t>(ra1_be >> 32);
    w1[6] = rkey_be;
    w1[7] = 0u;

    w1[8]  = kMlx5Inline8BBe;
    w1[9]  = static_cast<std::uint32_t>(tag);
    w1[10] = static_cast<std::uint32_t>(tag >> 32);
    w1[11] = 0u;

    const std::uint64_t bf_val =
        (static_cast<std::uint64_t>(c1_w1) << 32) | static_cast<std::uint64_t>(c1_w0);
    return {bf_val, bbs0 + 1u};
}

inline std::pair<std::uint32_t, bool> mlx5_drain_cq_raw_cpp(std::uint64_t cq_buf,
                                                            std::uint64_t cq_dbrec,
                                                            std::uint32_t cq_mask,
                                                            std::uint32_t cq_log_cnt,
                                                            std::uint32_t& cq_ci) noexcept {
    std::uint32_t ci      = cq_ci;
    std::uint32_t drained = 0;
    bool had_err          = false;
    for (;;) {
        const std::uint64_t cqe_addr = cq_buf + (static_cast<std::uint64_t>(ci & cq_mask) << 6);
        const std::uint32_t last_word = __atomic_load_n(
            reinterpret_cast<const volatile std::uint32_t*>(
                static_cast<std::uintptr_t>(cqe_addr + 60ull)),
            __ATOMIC_ACQUIRE);
        const std::uint32_t op_own    = last_word >> 24;
        const std::uint32_t opcode    = op_own >> 4;
        const std::uint32_t owner     = op_own & 1u;
        const std::uint32_t exp_owner = (ci >> cq_log_cnt) & 1u;
        if (opcode == 15u || owner != exp_owner) { break; }
        if (opcode == 13u || opcode == 14u) {
            had_err = true;
            break;
        }
        ++ci;
        ++drained;
    }
    if (drained > 0u) {
        cq_ci = ci;
        __atomic_store_n(
            reinterpret_cast<volatile std::uint32_t*>(static_cast<std::uintptr_t>(cq_dbrec)),
            bswap32_be(ci & 0xFFFFFFu), __ATOMIC_RELEASE);
    }
    return {drained, had_err};
}

inline bool mlx5_drain_rail_cq_cpp(Mlx5RailDescC& r, std::uint64_t ops_per_cqe) noexcept {
    const auto [drained, had_err] =
        mlx5_drain_cq_raw_cpp(r.cq_buf, r.cq_dbrec, r.cq_mask, r.cq_log_cnt, r.cq_ci);
    if (drained > 0u) { r.completed_ops += static_cast<std::uint64_t>(drained) * ops_per_cqe; }
    return !had_err;
}

inline std::uint32_t mlx5_ctrl_ring_send_cpp(Mlx5CtrlRingC& ch,
                                             std::uint32_t slot,
                                             std::uint32_t frame_bytes,
                                             std::uint64_t seq) noexcept {
    auto drain_once = [&]() -> bool {
        const auto [drained, had_err] =
            mlx5_drain_cq_raw_cpp(ch.cq_buf, ch.cq_dbrec, ch.cq_mask, ch.cq_log_cnt, ch.cq_ci);
        if (had_err) { return false; }
        if (drained > 0u) { ch.completed_ops += static_cast<std::uint64_t>(drained) * 16ull; }
        return true;
    };
    if ((ch.posted_ops - ch.completed_ops) >= 16ull && !drain_once()) { return 1u; }
    std::uint64_t cq_spins = 0;
    while ((ch.posted_ops - ch.completed_ops) >= 48ull) {
        if (ch.stop_flag_ptr != 0u &&
            __atomic_load_n(reinterpret_cast<const volatile std::uint32_t*>(
                                static_cast<std::uintptr_t>(ch.stop_flag_ptr)),
                            __ATOMIC_ACQUIRE) != 0u) {
            return 1u;
        }
        const std::uint64_t before = ch.completed_ops;
        if (!drain_once()) { return 1u; }
        if (ch.completed_ops != before) {
            cq_spins = 0;
        } else if (++cq_spins > 200'000'000ull) {
            return 1u;
        }
    }

    const std::uint64_t next_op  = ch.posted_ops + 1ull;
    const bool sig               = ((static_cast<std::uint32_t>(next_op) & 15u) == 0u);
    const std::uint64_t tag      = (seq << 24) | static_cast<std::uint64_t>(frame_bytes);
    const std::uint64_t slot_off = static_cast<std::uint64_t>(slot) << 16;
    const std::uint64_t tail_off = static_cast<std::uint64_t>(slot) << 6;
    const std::uint32_t pi0      = ch.sq_pi;
    const std::uint32_t inl_cap  = std::min<std::uint32_t>(ch.max_inline, 480u);

    std::uint64_t bf_val = 0;
    std::uint32_t bbs    = 2u;
    if (frame_bytes <= inl_cap) {
        std::tie(bf_val, bbs) = mlx5_write_wqe_inline_pair_cpp(
            ch.sq_buf, ch.sq_mask, pi0, ch.sqn, ch.rkey_be, ch.local_tx_base + slot_off,
            ch.remote_rx_base + slot_off, frame_bytes, ch.remote_tail_base + tail_off, tag, sig);
    } else {
        bf_val = mlx5_write_wqe_pair_cpp(ch.sq_buf, ch.sq_mask, pi0, ch.sqn, ch.lkey_be, ch.rkey_be,
                                         ch.local_tx_base + slot_off, ch.remote_rx_base + slot_off,
                                         frame_bytes, ch.remote_tail_base + tail_off, tag, sig);
    }

    const std::uint32_t new_pi = pi0 + bbs;
    mlx5_ring_doorbell_u64_cpp(ch.dbrec_snd, bswap32_be(new_pi & 0xFFFFu),
                               ch.bf_reg + ch.bf_offset, bf_val);
    ch.bf_offset  ^= ch.bf_size;
    ch.sq_pi       = new_pi;
    ch.posted_ops  = next_op;
    return 0u;
}

inline std::uint32_t mlx5_ctrl_ring_recv_cpp(const Mlx5CtrlRingC& ch,
                                             std::uint32_t slot,
                                             std::uint64_t expected_seq,
                                             const std::atomic<std::uint32_t>& stop_flag,
                                             std::uint32_t hot_spin_iters) noexcept {
    const auto* tail_ptr = reinterpret_cast<const volatile std::uint64_t*>(
        static_cast<std::uintptr_t>(ch.local_tail_base + (static_cast<std::uint64_t>(slot) << 6)));
    for (std::uint32_t spins = 0;; ++spins) {
        const std::uint64_t obs = __atomic_load_n(tail_ptr, __ATOMIC_ACQUIRE);
        if ((obs >> 24) == expected_seq) {
            return static_cast<std::uint32_t>(obs & 0xFFFFFFull);
        }
        if (spins >= hot_spin_iters) { return 0u; }
        if ((spins & 1023u) == 0u && stop_flag.load(std::memory_order_acquire) != 0u) {
            return 0xFFFFFFFFu;
        }
    }
}

inline std::uint32_t mlx5_ctrl_send_credit_cpp(Mlx5CtrlRingC& ch, std::uint64_t rx_seq) noexcept {
    auto drain_once = [&]() -> bool {
        const auto [drained, had_err] =
            mlx5_drain_cq_raw_cpp(ch.cq_buf, ch.cq_dbrec, ch.cq_mask, ch.cq_log_cnt, ch.cq_ci);
        if (had_err) { return false; }
        if (drained > 0u) { ch.completed_ops += static_cast<std::uint64_t>(drained) * 16ull; }
        return true;
    };
    if ((ch.posted_ops - ch.completed_ops) >= 16ull && !drain_once()) { return 1u; }
    std::uint64_t cq_spins = 0;
    while ((ch.posted_ops - ch.completed_ops) >= 48ull) {
        if (ch.stop_flag_ptr != 0u &&
            __atomic_load_n(reinterpret_cast<const volatile std::uint32_t*>(
                                static_cast<std::uintptr_t>(ch.stop_flag_ptr)),
                            __ATOMIC_ACQUIRE) != 0u) {
            return 1u;
        }
        const std::uint64_t before = ch.completed_ops;
        if (!drain_once()) { return 1u; }
        if (ch.completed_ops != before) {
            cq_spins = 0;
        } else if (++cq_spins > 200'000'000ull) {
            return 1u;
        }
    }

    const std::uint64_t next_op = ch.posted_ops + 1ull;
    const bool sig              = ((static_cast<std::uint32_t>(next_op) & 15u) == 0u);
    const std::uint32_t pi0     = ch.sq_pi;
    auto* w0 = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uintptr_t>(ch.sq_buf + (static_cast<std::uint64_t>(pi0 & ch.sq_mask) << 6)));
    const std::uint32_t c0_w0 = bswap32_be(((pi0 & 0xFFFFu) << 8) | kMlx5OpcodeRdmaWrite);
    const std::uint32_t c0_w1 = bswap32_be((ch.sqn << 8) | 3u);
    w0[0] = c0_w0;
    w0[1] = c0_w1;
    w0[2] = sig ? kMlx5WqeCtrlCqUpdateLe : 0u;
    w0[3] = 0u;

    const std::uint64_t ra_be = bswap64_be(ch.remote_credit_addr);
    w0[4]  = static_cast<std::uint32_t>(ra_be);
    w0[5]  = static_cast<std::uint32_t>(ra_be >> 32);
    w0[6]  = ch.rkey_be;
    w0[7]  = 0u;
    w0[8]  = kMlx5Inline8BBe;
    w0[9]  = static_cast<std::uint32_t>(rx_seq);
    w0[10] = static_cast<std::uint32_t>(rx_seq >> 32);
    w0[11] = 0u;

    const std::uint32_t new_pi = pi0 + 1u;
    const std::uint64_t bf_val =
        (static_cast<std::uint64_t>(c0_w1) << 32) | static_cast<std::uint64_t>(c0_w0);
    mlx5_ring_doorbell_u64_cpp(ch.dbrec_snd, bswap32_be(new_pi & 0xFFFFu),
                               ch.bf_reg + ch.bf_offset, bf_val);
    ch.bf_offset  ^= ch.bf_size;
    ch.sq_pi       = new_pi;
    ch.posted_ops  = next_op;
    ch.credit_ops += 1ull;
    return 0u;
}
#endif // CHONKENGINE_HAVE_MLX5DV

#if defined(__linux__)
bool read_sysfs_u64(const char* path, std::uint64_t& out) noexcept {
    FILE* f = std::fopen(path, "r");
    if (f == nullptr) { return false; }
    char buf[64]{};
    const bool ok = (std::fgets(buf, sizeof(buf), f) != nullptr);
    std::fclose(f);
    if (!ok) { return false; }
    char* end             = nullptr;
    errno                 = 0;
    const unsigned long long val = std::strtoull(buf, &end, 0);
    if (errno != 0 || end == buf) { return false; }
    out = static_cast<std::uint64_t>(val);
    return true;
}

bool cpu_is_online(int cpu) noexcept {
    char path[96];
    std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/online", cpu);
    std::uint64_t online = 1;
    if (read_sysfs_u64(path, online)) { return online != 0; }
    // cpu0 (and CPUs on kernels without hotplug) have no `online` file; check cpu dir exists.
    std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d", cpu);
    return ::access(path, F_OK) == 0;
}

// Auto-detect a Cortex-X925 big core (ARM64 MIDR_EL1 implementer 0x41, part 0xd85) or
// highest-capacity big core on heterogeneous ARM64 hosts (e.g. DGX Spark GB10), falling back
// cleanly to `fallback_cpu` if absent or homogeneous.
int resolve_proxy_cpu(int fallback_cpu) noexcept {
    if (fallback_cpu < 0) { return fallback_cpu; }

    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    const bool have_affinity = (sched_getaffinity(0, sizeof(cpu_set_t), &allowed) == 0);

    long nprocs = ::sysconf(_SC_NPROCESSORS_CONF);
    if (nprocs <= 0) { nprocs = 256; }
    const int max_cpus = static_cast<int>(std::min<long>(nprocs, CPU_SETSIZE));

    constexpr std::uint64_t kArmImplementer  = 0x41ull;
    constexpr std::uint64_t kCortexX925Part  = 0xD85ull;

    int best_x925          = -1;
    bool fallback_is_x925  = false;
    std::uint64_t min_cap  = ~0ull;
    std::uint64_t max_cap  = 0ull;
    std::uint64_t fb_cap   = 0ull;
    bool fb_has_cap        = false;
    int best_cap_cpu       = -1;

    for (int cpu = 0; cpu < max_cpus; ++cpu) {
        if (have_affinity && !CPU_ISSET(cpu, &allowed)) { continue; }
        if (!cpu_is_online(cpu)) { continue; }

        char path[128];
        std::uint64_t midr = 0;
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", cpu);
        if (read_sysfs_u64(path, midr)) {
            const std::uint64_t impl = (midr >> 24) & 0xFFull;
            const std::uint64_t part = (midr >> 4) & 0xFFFull;
            if (impl == kArmImplementer && part == kCortexX925Part) {
                if (cpu == fallback_cpu) { fallback_is_x925 = true; }
                best_x925 = cpu;
            }
        }

        std::uint64_t cap = 0;
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
        if (read_sysfs_u64(path, cap) && cap > 0) {
            if (cap < min_cap) { min_cap = cap; }
            if (cap >= max_cap) {
                max_cap      = cap;
                best_cap_cpu = cpu;
            }
            if (cpu == fallback_cpu) {
                fb_cap     = cap;
                fb_has_cap = true;
            }
        }
    }

    if (best_x925 >= 0) {
        return fallback_is_x925 ? fallback_cpu : best_x925;
    }
    if (best_cap_cpu >= 0 && max_cap > min_cap) {
        if (fb_has_cap && fb_cap == max_cap) { return fallback_cpu; }
        return best_cap_cpu;
    }
    return fallback_cpu;
}
#endif

void pin_current_thread_to_cpu(int cpu_id) noexcept {
#if defined(__linux__)
    if (cpu_id < 0) { return; }
    const int target_cpu = resolve_proxy_cpu(cpu_id);
    if (target_cpu < 0 || target_cpu >= CPU_SETSIZE) { return; }
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(target_cpu, &cpuset);
    const int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    if (rc != 0) {
        std::fprintf(stderr,
                     "[chonkengine::comm] warn: failed to pin proxy thread to cpu %d: %s\n",
                     target_cpu, std::strerror(rc));
    } else if (target_cpu != cpu_id) {
        std::fprintf(stderr,
                     "[chonkengine::comm] info: auto-pinned RDMA proxy thread to big core cpu %d "
                     "(config proxy_cpu=%d)\n",
                     target_cpu, cpu_id);
    }
#else
    static_cast<void>(cpu_id);
#endif
}

} // namespace

bool StalledPeer::disconnected(int fd, std::uint64_t wait_epoch) noexcept {
    if (wait_epoch == last_epoch_) return false;
    last_epoch_ = wait_epoch;
    // Do not consume a frame or an ACK, even when FIN follows queued bytes.
    pollfd pfd{fd, POLLRDHUP, 0};
    const int n = ::poll(&pfd, 1, 0);
    if (n < 0 && errno == EINTR) return false;
    const bool lost = fd < 0 || n < 0 ||
                      (pfd.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL));
    return std::exchange(closed_, lost) && lost;
}

struct RdmaTransport::Impl {
    TpConfig config;
    SlabLayout layout = make_slab_layout();
    DeviceCommHandle handle{};

    void* slab_host        = nullptr;
    void* slab_device      = nullptr;
    bool mlocked           = false;
    bool cuda_registered   = false;
    bool dual_rail_active  = false;
    bool direct_wqe_active = false;
    bool one_wqe_bf_active = false;
    bool fast_ctrl_active  = false;
    bool use_blood_ctrl    = false;
    bool is_shutdown       = false;
    ProxyBackend proxy_backend = ProxyBackend::Ibv;

    // The owner closes the socket after the blocking control loop and
    // proxy have stopped. Cross-thread stop and abort calls take this lock.
    int peer_fd = -1;
    std::mutex peer_close_mu;
    IdleHeartbeat idle_heartbeat;
    std::optional<IdleHeartbeat::Clock::time_point> fast_ping_sent;
    StalledPeer stalled_peer;
    RailContext rail_a{};
    RailContext rail_b{};

    // Dedicated RDMA control-plane QP/CQ sharing rail_a's PD and MR.
    ibv_cq* ctrl_cq              = nullptr;
    ibv_qp* ctrl_qp              = nullptr;
    std::uint32_t ctrl_max_inline = 0;
    std::uint32_t ctrl_local_psn  = 0;
    Mlx5RailDescC dv_rail_a{};
    Mlx5RailDescC dv_rail_b{};
    Mlx5CtrlRingC ctrl_ring{};
    std::mutex ctrl_tx_mu;
    std::uint64_t ctrl_tx_seq = 0;
    std::uint64_t ctrl_rx_seq = 0;
    bool ctrl_rx_hot          = true;

    std::atomic<std::uint32_t> stop_flag{0};
    std::atomic<std::uint32_t> proxy_ready{0};
    std::atomic<std::uint32_t> proxy_error_code{0};
    std::atomic<std::uint64_t> posted_proxy_seq{0};
    std::atomic<std::uint32_t> large_ar_toggle{0};
    std::atomic<bool> fatal_error{false};
    mutable std::mutex fatal_mu;
    std::string fatal_msg;

    std::thread proxy_thread;

    static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(std::uint32_t) &&
                      std::atomic<std::uint32_t>::is_always_lock_free,
                  "atomic<uint32_t> must be lock-free 32-bit for Blood FFI");
    static_assert(sizeof(std::atomic<std::uint64_t>) == sizeof(std::uint64_t) &&
                      std::atomic<std::uint64_t>::is_always_lock_free,
                  "atomic<uint64_t> must be lock-free 64-bit for Blood FFI");

    DeviceSeqState* sequence_state() const noexcept {
        return reinterpret_cast<DeviceSeqState*>(
            static_cast<std::uint8_t*>(slab_host) + layout.seq_state_offset);
    }

    const TrailerTrapDiag* trailer_trap_diag() const noexcept {
        return reinterpret_cast<const TrailerTrapDiag*>(
            static_cast<const std::uint8_t*>(slab_host) + layout.seq_state_offset +
            kTrailerTrapDiagOffset);
    }

    void log_trailer_trap_diag_if_set() const noexcept {
        if (slab_host == nullptr) { return; }
        const TrailerTrapDiag* d = trailer_trap_diag();
        const std::uint64_t reason = __atomic_load_n(&d->reason, __ATOMIC_ACQUIRE);
        if (reason == 0ull) { return; }
        const char* kind = (reason == 1ull) ? "mismatch" : "timeout>=60s";
        std::fprintf(stderr,
                     "[chonkengine::comm] GPU RDMA trailer %s: exp=(seq=%llu bytes=%u dual=%d) "
                     "obs=(seq=%llu bytes=%u dual=%d raw=0x%llx) ar_seq=%llu abort=%llu\n",
                     kind,
                     static_cast<unsigned long long>(trailer_tag_seq(d->expected_tag)),
                     trailer_tag_bytes(d->expected_tag),
                     trailer_tag_dual_rail(d->expected_tag) ? 1 : 0,
                     static_cast<unsigned long long>(trailer_tag_seq(d->observed_tag)),
                     trailer_tag_bytes(d->observed_tag),
                     trailer_tag_dual_rail(d->observed_tag) ? 1 : 0,
                     static_cast<unsigned long long>(d->observed_tag),
                     static_cast<unsigned long long>(d->ar_seq),
                     static_cast<unsigned long long>(d->abort_val));
    }

    std::uint64_t* local_ctrl_credit_ptr() const noexcept {
        return reinterpret_cast<std::uint64_t*>(
            static_cast<std::uint8_t*>(slab_host) + layout.ctrl_credit_offset);
    }

    void abort_control() noexcept {
        std::lock_guard lock(peer_close_mu);
        if (peer_fd < 0) return;
        __atomic_store_n(&sequence_state()->abort, 1ULL, __ATOMIC_RELEASE);
        fatal_error.store(true, std::memory_order_release);
        RankProcess::wake_watchdog();
        stop_flag.store(1u, std::memory_order_release);
        ::shutdown(peer_fd, SHUT_RDWR);
    }

    int checked_peer() const {
        if (peer_fd < 0) throw std::logic_error("OOB control socket is not connected");
        return peer_fd;
    }

    void record_fatal(const std::string& msg) noexcept {
        {
            std::lock_guard<std::mutex> lock(fatal_mu);
            if (fatal_msg.empty()) { fatal_msg = msg; }
        }
        abort_control();
        std::fprintf(stderr, "[chonkengine::comm] FATAL: %s\n", msg.c_str());
    }

    bool poll_fast_reverse_locked(int fd, IdleHeartbeat::Await expected) {
        for (;;) {
            std::uint8_t ack{};
            ssize_t n;
            do {
                n = ::recv(fd, &ack, sizeof(ack), MSG_DONTWAIT);
            } while (n < 0 && errno == EINTR);
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) { return false; }
            if (n < 0) {
                throw std::system_error(errno, std::generic_category(), "rank 1 idle heartbeat");
            }
            if (n == 0) {
                throw std::runtime_error("rank 1 closed the idle heartbeat connection");
            }
            if (ack == kHeartbeatStop) { return expected == IdleHeartbeat::Await::StopRequest; }
            if (ack == kHeartbeatDrained && expected == IdleHeartbeat::Await::ShutdownAck &&
                !fast_ping_sent.has_value()) {
                return true;
            }
            if (!fast_ping_sent.has_value() || ack != kHeartbeatAck) {
                throw std::runtime_error("invalid rank 1 idle heartbeat acknowledgement");
            }
            fast_ping_sent.reset();
        }
    }

    bool peer_fd_closed() const noexcept {
        if (peer_fd < 0) { return true; }
        pollfd pfd{peer_fd, POLLIN | POLLRDHUP, 0};
        const int n = ::poll(&pfd, 1, 0);
        if (n < 0) { return errno != EINTR; }
        if ((pfd.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL)) != 0) { return true; }
        if ((pfd.revents & POLLIN) != 0) {
            std::uint8_t peek_byte = 0;
            ssize_t r              = 0;
            do {
                r = ::recv(peer_fd, &peek_byte, 1, MSG_PEEK | MSG_DONTWAIT);
            } while (r < 0 && errno == EINTR);
            if (r == 0) { return true; }
        }
        return false;
    }

    void destroy_ctrl_qp() noexcept {
        if (ctrl_qp != nullptr) {
            (void)ibv_destroy_qp(ctrl_qp);
            ctrl_qp = nullptr;
        }
        if (ctrl_cq != nullptr) {
            (void)ibv_destroy_cq(ctrl_cq);
            ctrl_cq = nullptr;
        }
        fast_ctrl_active = false;
        use_blood_ctrl   = false;
    }

    bool peer_lost() noexcept {
        const auto epoch = __atomic_load_n(&sequence_state()->wait_epoch, __ATOMIC_ACQUIRE);
        if (!stalled_peer.disconnected(peer_fd, epoch)) return false;
        record_fatal("peer disconnected during a GPU collective");
        return true;
    }

    bool drain_cq(RailContext& rail) noexcept {
        if (!rail.initialized) { return true; }
        ibv_wc wcs[16];
        const int n = ibv_poll_cq(rail.cq, 16, wcs);
        if (n < 0) {
            record_fatal("ibv_poll_cq failed on " + rail.dev_name);
            return false;
        }
        for (int i = 0; i < n; ++i) {
            if (wcs[i].status != IBV_WC_SUCCESS) {
                record_fatal("RDMA WC error on " + rail.dev_name + ": " +
                             ibv_wc_status_str(wcs[i].status) + " (vendor_err=" +
                             std::to_string(wcs[i].vendor_err) + ")");
                return false;
            }
            if (wcs[i].wr_id > rail.completed_ops) { rail.completed_ops = wcs[i].wr_id; }
        }
        return true;
    }

    bool post_rail_write(RailContext& rail,
                         std::size_t src_off,
                         std::size_t dst_off,
                         std::uint32_t payload_bytes,
                         std::size_t trailer_off,
                         std::uint32_t ring_idx) noexcept {
        // Ensure SQ credits are available before posting 2 chained WRs.
        std::uint32_t credit_spins = 0;
        while ((rail.posted_ops - rail.completed_ops) >= kMaxInflightOps) {
            if (!drain_cq(rail)) { return false; }
            if (stop_flag.load(std::memory_order_relaxed) != 0u) { return false; }
            if ((++credit_spins & 65535u) == 0 && peer_lost()) return false;
        }

        const auto local_slab_base = reinterpret_cast<std::uintptr_t>(slab_host);
        const std::size_t tag_off =
            layout.ring_offset + static_cast<std::size_t>(ring_idx) * sizeof(RingCmd) +
            offsetof(RingCmd, trailer_tag);

        ibv_sge sge_payload{};
        sge_payload.addr   = static_cast<std::uint64_t>(local_slab_base + src_off);
        sge_payload.length = payload_bytes;
        sge_payload.lkey   = rail.mr->lkey;

        ibv_sge sge_trailer{};
        sge_trailer.addr   = static_cast<std::uint64_t>(local_slab_base + tag_off);
        sge_trailer.length = sizeof(std::uint64_t);
        sge_trailer.lkey   = rail.mr->lkey;

        const std::uint64_t next_op = rail.posted_ops + 1;
        const bool signal_this      = ((next_op % kSignalInterval) == 0);

        ibv_send_wr wr_trailer{};
        wr_trailer.wr_id                 = next_op;
        wr_trailer.next                  = nullptr;
        wr_trailer.sg_list               = &sge_trailer;
        wr_trailer.num_sge               = 1;
        wr_trailer.opcode                = IBV_WR_RDMA_WRITE;
        wr_trailer.send_flags            = (rail.can_inline_trailer ? IBV_SEND_INLINE : 0u) |
                                           (signal_this ? IBV_SEND_SIGNALED : 0u);
        wr_trailer.wr.rdma.remote_addr   = rail.remote_slab_addr + trailer_off;
        wr_trailer.wr.rdma.rkey          = rail.remote_rkey;

        ibv_send_wr wr_payload{};
        wr_payload.wr_id                 = next_op;
        wr_payload.next                  = &wr_trailer;
        wr_payload.sg_list               = &sge_payload;
        wr_payload.num_sge               = 1;
        wr_payload.opcode                = IBV_WR_RDMA_WRITE;
        wr_payload.send_flags            = (payload_bytes <= rail.max_inline) ? IBV_SEND_INLINE : 0u;
        wr_payload.wr.rdma.remote_addr   = rail.remote_slab_addr + dst_off;
        wr_payload.wr.rdma.rkey          = rail.remote_rkey;

        ibv_send_wr* bad_wr = nullptr;
        const int rc        = ibv_post_send(rail.qp, &wr_payload, &bad_wr);
        if (rc != 0) {
            record_fatal("ibv_post_send failed on " + rail.dev_name + ": " + std::strerror(rc));
            return false;
        }
        rail.posted_ops = next_op;
        return true;
    }

    void proxy_loop_ibv() noexcept {
        auto* ring = reinterpret_cast<RingCmd*>(static_cast<std::uint8_t*>(slab_host) +
                                                layout.ring_offset);

        proxy_ready.store(1u, std::memory_order_release);

        std::uint64_t expected_seq = 1;
        std::uint64_t idle_spins   = 0;

        while (true) {
            const std::uint32_t idx = ring_index(expected_seq);
            RingCmd* cmd            = &ring[idx];

            const std::uint64_t observed = __atomic_load_n(&cmd->seq, __ATOMIC_ACQUIRE);
            if (observed == expected_seq) {
                idle_spins = 0;

                const std::uint32_t slot     = cmd->slot;
                const std::uint32_t bytes    = cmd->bytes;
                const std::uint32_t flags    = cmd->flags;
                const bool sub_stripe        = (flags & kRingFlagSubStripe) != 0u;
                const std::uint32_t byte_off = sub_stripe ? cmd->byte_offset : 0u;
                const std::uint32_t t_slot   = sub_stripe ? cmd->trailer_slot : slot;

                if (!is_valid_slot(slot) || !is_valid_slot(t_slot) || bytes == 0 ||
                    static_cast<std::size_t>(byte_off) + bytes > slot_capacity(slot)) {
                    record_fatal("Invalid RingCmd seq=" + std::to_string(expected_seq) +
                                 " slot=" + std::to_string(slot) +
                                 " trailer_slot=" + std::to_string(t_slot) +
                                 " byte_offset=" + std::to_string(byte_off) +
                                 " bytes=" + std::to_string(bytes));
                    return;
                }

                const std::size_t tx_off        = layout.tx_offset(slot) + byte_off;
                const std::size_t rx_off        = layout.rx_offset(slot) + byte_off;
                const std::size_t trailer_a_off = layout.trailer_a_offset_for(t_slot);
                const bool use_dual             = ((flags & kRingFlagDualRail) != 0u) &&
                                                  dual_rail_active;
                const std::uint64_t expected_tag = make_trailer_tag(expected_seq, bytes, use_dual);
                if (cmd->trailer_tag != expected_tag) {
                    record_fatal("RingCmd trailer_tag mismatch seq=" +
                                 std::to_string(expected_seq) + " got=" +
                                 std::to_string(cmd->trailer_tag) + " expected=" +
                                 std::to_string(expected_tag));
                    return;
                }

                if (!use_dual) {
                    if (!post_rail_write(rail_a, tx_off, rx_off, bytes, trailer_a_off, idx)) {
                        return;
                    }
                } else {
                    const DualRailSplit split = compute_dual_rail_split(
                        bytes, static_cast<std::uint32_t>(config.dual_rail_threshold_bytes), true);
                    const std::size_t trailer_b_off = layout.trailer_b_offset_for(t_slot);

                    if (!post_rail_write(rail_a, tx_off, rx_off, split.rail_a_bytes, trailer_a_off,
                                         idx)) {
                        return;
                    }
                    if (!post_rail_write(rail_b, tx_off + split.rail_b_offset,
                                         rx_off + split.rail_b_offset, split.rail_b_bytes,
                                         trailer_b_off, idx)) {
                        return;
                    }
                }

                posted_proxy_seq.store(expected_seq, std::memory_order_release);
                ++expected_seq;
                continue;
            }

            // Off-critical-path housekeeping while polling for the next GPU RingCmd.
            ++idle_spins;
            if ((idle_spins & 255ull) == 0ull) {
                if ((rail_a.posted_ops - rail_a.completed_ops) >= kSignalInterval &&
                    !drain_cq(rail_a)) {
                    return;
                }
                if (dual_rail_active &&
                    (rail_b.posted_ops - rail_b.completed_ops) >= kSignalInterval &&
                    !drain_cq(rail_b)) {
                    return;
                }
                if (stop_flag.load(std::memory_order_acquire) != 0u) { return; }
                if ((idle_spins & 65535ull) == 0ull && peer_lost()) return;
                // Yield Cortex-X925 TDP only during true request-idle gaps (~100-200 ms; 1M spins
                // is only ~0.36 ms on Cortex-X925 and would sleep mid-step during MoE/prefill layers).
                if (idle_spins > 200'000'000ull &&
                    (rail_a.posted_ops - rail_a.completed_ops) < kSignalInterval &&
                    (!dual_rail_active ||
                     (rail_b.posted_ops - rail_b.completed_ops) < kSignalInterval)) {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
        }
    }

#if defined(CHONKENGINE_HAVE_MLX5DV)
    struct PreparedDoorbellCpp {
        std::uint32_t dbrec_be = 0;
        std::uint64_t bf_addr  = 0;
        std::uint64_t bf_val   = 0;
    };

    bool prepare_direct_2wqe_cpp(Mlx5RailDescC& r,
                                 std::size_t src_off,
                                 std::size_t dst_off,
                                 std::uint32_t bytes,
                                 std::size_t trailer_off,
                                 std::uint64_t tag,
                                 std::uint32_t signal_mask,
                                 std::uint64_t max_inflight,
                                 PreparedDoorbellCpp& db_out) noexcept {
        const std::uint64_t ops_per_cqe = static_cast<std::uint64_t>(signal_mask) + 1ull;
        std::uint32_t credit_spins      = 0;
        while ((r.posted_ops - r.completed_ops) >= max_inflight) {
            if (!mlx5_drain_rail_cq_cpp(r, ops_per_cqe)) {
                record_fatal("Direct-WQE CQE error on rail sqn=" + std::to_string(r.sqn));
                return false;
            }
            if (stop_flag.load(std::memory_order_relaxed) != 0u) { return false; }
            if ((++credit_spins & 65535u) == 0u && peer_lost()) { return false; }
        }

        const std::uint64_t next_op = r.posted_ops + 1ull;
        const bool sig              = ((static_cast<std::uint32_t>(next_op) & signal_mask) == 0u);
        const std::uint32_t pi0     = r.sq_pi;
        const std::uint32_t inl_cap = std::min<std::uint32_t>(r.max_inline, 480u);

        std::uint64_t bf_val = 0;
        std::uint32_t bbs    = 2u;
        if (bytes <= inl_cap) {
            std::tie(bf_val, bbs) = mlx5_write_wqe_inline_pair_cpp(
                r.sq_buf, r.sq_mask, pi0, r.sqn, r.rkey_be, r.local_slab + src_off,
                r.remote_slab + dst_off, bytes, r.remote_slab + trailer_off, tag, sig);
        } else {
            bf_val = mlx5_write_wqe_pair_cpp(r.sq_buf, r.sq_mask, pi0, r.sqn, r.lkey_be, r.rkey_be,
                                             r.local_slab + src_off, r.remote_slab + dst_off, bytes,
                                             r.remote_slab + trailer_off, tag, sig);
        }

        const std::uint32_t new_pi = pi0 + bbs;
        db_out.dbrec_be            = bswap32_be(new_pi & 0xFFFFu);
        db_out.bf_addr             = r.bf_reg + r.bf_offset;
        db_out.bf_val              = bf_val;
        r.bf_offset               ^= r.bf_size;
        r.sq_pi                    = new_pi;
        r.posted_ops               = next_op;
        return true;
    }

    bool post_direct_2wqe_cpp(Mlx5RailDescC& r,
                              std::size_t src_off,
                              std::size_t dst_off,
                              std::uint32_t bytes,
                              std::size_t trailer_off,
                              std::uint64_t tag,
                              std::uint32_t signal_mask,
                              std::uint64_t max_inflight) noexcept {
        PreparedDoorbellCpp db{};
        if (!prepare_direct_2wqe_cpp(r, src_off, dst_off, bytes, trailer_off, tag, signal_mask,
                                     max_inflight, db)) {
            return false;
        }
        mlx5_ring_doorbell_u64_cpp(r.dbrec_snd, db.dbrec_be, db.bf_addr, db.bf_val);
        return true;
    }

    struct PreparedBf64Cpp {
        std::uint32_t dbrec_be = 0;
        std::uint64_t bf_addr  = 0;
        std::uint64_t wqe_addr = 0;
        std::uint64_t bf_val   = 0;
    };

    bool prepare_direct_1wqe_bf64_cpp(Mlx5RailDescC& r,
                                      std::size_t src_off,
                                      std::size_t dst_off,
                                      std::uint32_t bytes,
                                      std::size_t tag_local_off,
                                      std::uint32_t signal_mask,
                                      std::uint64_t max_inflight,
                                      PreparedBf64Cpp& db_out) noexcept {
        const std::uint64_t ops_per_cqe = static_cast<std::uint64_t>(signal_mask) + 1ull;
        std::uint32_t credit_spins      = 0;
        while ((r.posted_ops - r.completed_ops) >= max_inflight) {
            if (!mlx5_drain_rail_cq_cpp(r, ops_per_cqe)) {
                record_fatal("Direct-WQE 1-WQE CQE error on rail sqn=" + std::to_string(r.sqn));
                return false;
            }
            if (stop_flag.load(std::memory_order_relaxed) != 0u) { return false; }
            if ((++credit_spins & 65535u) == 0u && peer_lost()) { return false; }
        }

        const std::uint64_t next_op  = r.posted_ops + 1ull;
        const bool sig               = ((static_cast<std::uint32_t>(next_op) & signal_mask) == 0u);
        const std::uint32_t pi0      = r.sq_pi;
        const std::uint64_t wqe_addr = r.sq_buf + (static_cast<std::uint64_t>(pi0 & r.sq_mask) << 6);
        auto* w0 = reinterpret_cast<std::uint32_t*>(static_cast<std::uintptr_t>(wqe_addr));
        const std::uint32_t c0_w0 = bswap32_be(((pi0 & 0xFFFFu) << 8) | kMlx5OpcodeRdmaWrite);
        const std::uint32_t c0_w1 = bswap32_be((r.sqn << 8) | 4u);
        w0[0]    = c0_w0;
        w0[1]    = c0_w1;
        w0[2]    = sig ? kMlx5WqeCtrlCqUpdateLe : 0u;
        w0[3]    = 0u;

        const std::uint64_t ra0_be = bswap64_be(r.remote_slab + dst_off);
        w0[4]  = static_cast<std::uint32_t>(ra0_be);
        w0[5]  = static_cast<std::uint32_t>(ra0_be >> 32);
        w0[6]  = r.rkey_be;
        w0[7]  = 0u;

        w0[8]  = bswap32_be(bytes);
        w0[9]  = r.lkey_be;
        const std::uint64_t la0_be = bswap64_be(r.local_slab + src_off);
        w0[10] = static_cast<std::uint32_t>(la0_be);
        w0[11] = static_cast<std::uint32_t>(la0_be >> 32);

        w0[12] = bswap32_be(8u);
        w0[13] = r.lkey_be;
        const std::uint64_t la1_be = bswap64_be(r.local_slab + tag_local_off);
        w0[14] = static_cast<std::uint32_t>(la1_be);
        w0[15] = static_cast<std::uint32_t>(la1_be >> 32);

        const std::uint32_t new_pi = pi0 + 1u;
        db_out.dbrec_be            = bswap32_be(new_pi & 0xFFFFu);
        db_out.bf_addr             = r.bf_reg + r.bf_offset;
        db_out.wqe_addr            = wqe_addr;
        db_out.bf_val =
            (static_cast<std::uint64_t>(c0_w1) << 32) | static_cast<std::uint64_t>(c0_w0);
        r.bf_offset               ^= r.bf_size;
        r.sq_pi                    = new_pi;
        r.posted_ops               = next_op;
        return true;
    }

    bool post_direct_1wqe_bf64_cpp(Mlx5RailDescC& r,
                                   std::size_t src_off,
                                   std::size_t dst_off,
                                   std::uint32_t bytes,
                                   std::size_t tag_local_off,
                                   std::uint32_t signal_mask,
                                   std::uint64_t max_inflight) noexcept {
        PreparedBf64Cpp db{};
        if (!prepare_direct_1wqe_bf64_cpp(r, src_off, dst_off, bytes, tag_local_off, signal_mask,
                                          max_inflight, db)) {
            return false;
        }
        if (r.bf_size >= 64u) {
            mlx5_ring_doorbell_bf64_cpp(r.dbrec_snd, db.dbrec_be, db.bf_addr, db.wqe_addr);
        } else {
            mlx5_ring_doorbell_u64_cpp(r.dbrec_snd, db.dbrec_be, db.bf_addr, db.bf_val);
        }
        return true;
    }

    std::uint32_t compute_direct_max_inflight() const noexcept {
        std::uint32_t min_sq = dv_rail_a.sq_mask + 1u;
        if (dual_rail_active) { min_sq = std::min(min_sq, dv_rail_b.sq_mask + 1u); }
        return std::min<std::uint32_t>(static_cast<std::uint32_t>(kMaxInflightOps),
                                       std::max<std::uint32_t>(16u, min_sq / 12u));
    }

    void proxy_loop_cpp_direct() noexcept {
        auto* ring = reinterpret_cast<RingCmd*>(static_cast<std::uint8_t*>(slab_host) +
                                                layout.ring_offset);
        constexpr std::uint32_t kSigMask = static_cast<std::uint32_t>(kSignalInterval - 1ull);
        const std::uint64_t max_inflight = compute_direct_max_inflight();

        proxy_ready.store(1u, std::memory_order_release);

        std::uint64_t expected_seq = 1;
        std::uint64_t idle_spins   = 0;

        while (true) {
            const std::uint32_t idx      = ring_index(expected_seq);
            RingCmd* cmd                 = &ring[idx];
            const std::uint64_t observed = __atomic_load_n(&cmd->seq, __ATOMIC_ACQUIRE);

            if (observed == expected_seq) {
                idle_spins                   = 0;
                const std::uint32_t slot     = cmd->slot;
                const std::uint32_t bytes    = cmd->bytes;
                const std::uint32_t flags    = cmd->flags;
                const bool sub_stripe        = (flags & kRingFlagSubStripe) != 0u;
                const std::uint32_t byte_off = sub_stripe ? cmd->byte_offset : 0u;
                const std::uint32_t t_slot   = sub_stripe ? cmd->trailer_slot : slot;

                if (!is_valid_slot(slot) || !is_valid_slot(t_slot) || bytes == 0 ||
                    static_cast<std::size_t>(byte_off) + bytes > slot_capacity(slot)) {
                    record_fatal("Direct-WQE invalid RingCmd seq=" + std::to_string(expected_seq));
                    return;
                }

                const std::size_t tx_off         = layout.tx_offset(slot) + byte_off;
                const std::size_t rx_off         = layout.rx_offset(slot) + byte_off;
                const std::size_t trailer_a_off  = layout.trailer_a_offset_for(t_slot);
                const bool use_dual              = ((flags & kRingFlagDualRail) != 0u) &&
                                                   dual_rail_active;
                const std::uint64_t expected_tag = make_trailer_tag(expected_seq, bytes, use_dual);
                if (cmd->trailer_tag != expected_tag) {
                    record_fatal("Direct-WQE RingCmd trailer_tag mismatch seq=" +
                                 std::to_string(expected_seq));
                    return;
                }
                const bool one_wqe =
                    ((flags & kRingFlagOneWqe) != 0u) && !use_dual && !sub_stripe &&
                    slot < kSmallSlots && bytes > 512u && (bytes & 15u) == 0u &&
                    (static_cast<std::size_t>(bytes) <= kSmallSlotBytes);

                if (!use_dual) {
                    if (one_wqe) {
                        const std::size_t tag_local_off =
                            layout.ring_offset + static_cast<std::size_t>(idx) * sizeof(RingCmd) +
                            offsetof(RingCmd, trailer_tag);
                        const std::size_t rx_right_off =
                            rx_off + (kSmallSlotBytes - static_cast<std::size_t>(bytes));
                        if (!post_direct_1wqe_bf64_cpp(dv_rail_a, tx_off, rx_right_off, bytes,
                                                       tag_local_off, kSigMask, max_inflight)) {
                            return;
                        }
                    } else {
                        if (!post_direct_2wqe_cpp(dv_rail_a, tx_off, rx_off, bytes, trailer_a_off,
                                                  expected_tag, kSigMask, max_inflight)) {
                            return;
                        }
                    }
                } else {
                    const DualRailSplit split = compute_dual_rail_split(
                        bytes, static_cast<std::uint32_t>(config.dual_rail_threshold_bytes), true);
                    const bool dual_one_wqe =
                        ((flags & kRingFlagOneWqe) != 0u) && !sub_stripe && slot < kSmallSlots &&
                        bytes <= kDualOneWqeMaxBytes && (bytes & 15u) == 0u &&
                        split.rail_a_bytes > 512u && split.rail_b_bytes > 512u &&
                        static_cast<std::size_t>(split.rail_a_bytes) <= kSmallRxDualABytes;
                    if (dual_one_wqe) {
                        const std::size_t tag_local_off =
                            layout.ring_offset + static_cast<std::size_t>(idx) * sizeof(RingCmd) +
                            offsetof(RingCmd, trailer_tag);
                        const std::size_t rx_a_right_off =
                            rx_off + (kSmallRxDualATrailerOff -
                                      static_cast<std::size_t>(split.rail_a_bytes));
                        const std::size_t rx_b_right_off =
                            rx_off + (kSmallSlotBytes -
                                      static_cast<std::size_t>(split.rail_b_bytes));
                        PreparedBf64Cpp db_a{};
                        PreparedBf64Cpp db_b{};
                        if (!prepare_direct_1wqe_bf64_cpp(dv_rail_a, tx_off, rx_a_right_off,
                                                          split.rail_a_bytes, tag_local_off,
                                                          kSigMask, max_inflight, db_a)) {
                            return;
                        }
                        if (!prepare_direct_1wqe_bf64_cpp(dv_rail_b, tx_off + split.rail_b_offset,
                                                          rx_b_right_off, split.rail_b_bytes,
                                                          tag_local_off, kSigMask, max_inflight,
                                                          db_b)) {
                            return;
                        }
                        if (dv_rail_a.bf_size >= 64u && dv_rail_b.bf_size >= 64u) {
                            mlx5_ring_doorbell_dual_bf64_cpp(
                                dv_rail_a.dbrec_snd, db_a.dbrec_be, db_a.bf_addr, db_a.wqe_addr,
                                dv_rail_b.dbrec_snd, db_b.dbrec_be, db_b.bf_addr, db_b.wqe_addr);
                        } else {
                            mlx5_ring_doorbell_dual_u64_cpp(
                                dv_rail_a.dbrec_snd, db_a.dbrec_be, db_a.bf_addr, db_a.bf_val,
                                dv_rail_b.dbrec_snd, db_b.dbrec_be, db_b.bf_addr, db_b.bf_val);
                        }
                    } else {
                        const std::size_t trailer_b_off = layout.trailer_b_offset_for(t_slot);
                        PreparedDoorbellCpp db_a{};
                        PreparedDoorbellCpp db_b{};
                        if (!prepare_direct_2wqe_cpp(dv_rail_a, tx_off, rx_off, split.rail_a_bytes,
                                                     trailer_a_off, expected_tag, kSigMask,
                                                     max_inflight, db_a)) {
                            return;
                        }
                        if (!prepare_direct_2wqe_cpp(dv_rail_b, tx_off + split.rail_b_offset,
                                                     rx_off + split.rail_b_offset,
                                                     split.rail_b_bytes, trailer_b_off,
                                                     expected_tag, kSigMask, max_inflight, db_b)) {
                            return;
                        }
                        mlx5_ring_doorbell_dual_u64_cpp(
                            dv_rail_a.dbrec_snd, db_a.dbrec_be, db_a.bf_addr, db_a.bf_val,
                            dv_rail_b.dbrec_snd, db_b.dbrec_be, db_b.bf_addr, db_b.bf_val);
                    }
                }

                posted_proxy_seq.store(expected_seq, std::memory_order_release);
                ++expected_seq;
                continue;
            }

            ++idle_spins;
            if ((idle_spins & 255ull) == 0ull) {
                if ((dv_rail_a.posted_ops - dv_rail_a.completed_ops) >= kSignalInterval &&
                    !mlx5_drain_rail_cq_cpp(dv_rail_a, kSignalInterval)) {
                    record_fatal("Direct-WQE CQE error on " + rail_a.dev_name);
                    return;
                }
                if (dual_rail_active &&
                    (dv_rail_b.posted_ops - dv_rail_b.completed_ops) >= kSignalInterval &&
                    !mlx5_drain_rail_cq_cpp(dv_rail_b, kSignalInterval)) {
                    record_fatal("Direct-WQE CQE error on " + rail_b.dev_name);
                    return;
                }
                if (stop_flag.load(std::memory_order_acquire) != 0u) { return; }
                if ((idle_spins & 65535ull) == 0ull && peer_lost()) { return; }
                if (idle_spins > 200'000'000ull &&
                    (dv_rail_a.posted_ops - dv_rail_a.completed_ops) < kSignalInterval &&
                    (!dual_rail_active ||
                     (dv_rail_b.posted_ops - dv_rail_b.completed_ops) < kSignalInterval)) {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
        }
    }
#endif // CHONKENGINE_HAVE_MLX5DV

#if defined(CHONKENGINE_HAVE_BLOOD_RDMA)
    void proxy_loop_blood() noexcept {
        Mlx5ProxyConfigC cfg{};
        cfg.ring_base           = reinterpret_cast<std::uintptr_t>(
            static_cast<std::uint8_t*>(slab_host) + layout.ring_offset);
        cfg.stop_flag_ptr       = reinterpret_cast<std::uintptr_t>(&stop_flag);
        cfg.ready_flag_ptr      = reinterpret_cast<std::uintptr_t>(&proxy_ready);
        cfg.posted_seq_ptr      = reinterpret_cast<std::uintptr_t>(&posted_proxy_seq);
        cfg.error_code_ptr      = reinterpret_cast<std::uintptr_t>(&proxy_error_code);
        cfg.wait_epoch_ptr      = reinterpret_cast<std::uintptr_t>(&sequence_state()->wait_epoch);
        cfg.tx_small_off        = layout.tx_small_offset;
        cfg.rx_small_off        = layout.rx_small_offset;
        cfg.tx_large_off        = layout.tx_large_offset;
        cfg.rx_large_off        = layout.rx_large_offset;
        cfg.trailer_a_off       = layout.trailer_a_offset;
        cfg.trailer_b_off       = layout.trailer_b_offset;
        cfg.dual_rail_threshold = static_cast<std::uint32_t>(config.dual_rail_threshold_bytes);
        cfg.dual_rail_active    = dual_rail_active ? 1u : 0u;
        cfg.signal_mask         = static_cast<std::uint32_t>(kSignalInterval - 1ull);
        cfg.max_inflight        = compute_direct_max_inflight();
        cfg.peer_fd             = peer_fd;
        cfg.rail_a              = dv_rail_a;
        cfg.rail_b              = dv_rail_b;

        if (chonk_rdma_thread_enter() != 0) {
            record_fatal("Blood RDMA proxy: thread registration failed");
            return;
        }
        (void)blood_mlx5_direct_proxy_run(reinterpret_cast<std::uintptr_t>(&cfg));
        const int32_t trap_code = chonk_rdma_last_trap_code();
        std::string trap_msg;
        if (trap_code != 0) {
            const char* raw_msg = chonk_rdma_last_trap_msg();
            trap_msg            = (raw_msg != nullptr) ? raw_msg : "unknown";
        }
        chonk_rdma_thread_leave();

        dv_rail_a = cfg.rail_a;
        dv_rail_b = cfg.rail_b;

        if (trap_code != 0) {
            record_fatal(std::string("Blood RDMA proxy trap (code=") + std::to_string(trap_code) +
                         "): " + trap_msg);
            return;
        }
        const std::uint32_t err = proxy_error_code.load(std::memory_order_acquire);
        if (err == 1u) {
            record_fatal("Blood RDMA proxy: invalid RingCmd slot or payload size");
        } else if (err == 2u) {
            record_fatal("Blood RDMA proxy: ConnectX-7 CQE error");
        } else if (err == 3u) {
            record_fatal("peer disconnected during a GPU collective");
        } else if (err == 4u) {
            record_fatal("Blood RDMA proxy: RingCmd trailer_tag mismatch");
        }
    }
#endif // CHONKENGINE_HAVE_BLOOD_RDMA

    void proxy_loop() noexcept {
        struct StartupWakeGuard {
            std::atomic<std::uint32_t>& ready;
            ~StartupWakeGuard() noexcept {
                std::uint32_t expected = 0u;
                (void)ready.compare_exchange_strong(expected, 2u, std::memory_order_release);
            }
        } wake_guard{proxy_ready};
        pin_current_thread_to_cpu(config.proxy_cpu);
#if defined(CHONKENGINE_HAVE_BLOOD_RDMA)
        if (proxy_backend == ProxyBackend::BloodDirectWqe) {
            proxy_loop_blood();
            return;
        }
#endif
#if defined(CHONKENGINE_HAVE_MLX5DV)
        if (proxy_backend == ProxyBackend::CppDirectWqe) {
            proxy_loop_cpp_direct();
            return;
        }
#endif
        proxy_loop_ibv();
    }

    std::uint32_t post_ctrl_ring_send_locked(std::uint32_t slot,
                                             std::uint32_t frame_bytes,
                                             std::uint64_t seq) noexcept {
#if defined(CHONKENGINE_HAVE_BLOOD_RDMA)
        if (use_blood_ctrl) {
            if (!ensure_blood_rdma_thread()) {
                record_fatal("Blood RDMA control send: thread registration failed");
                return 1u;
            }
            const std::uint32_t rc = blood_rdma_ctrl_ring_send(
                reinterpret_cast<std::uintptr_t>(&ctrl_ring), slot, frame_bytes, seq);
            const int32_t tc = chonk_rdma_last_trap_code();
            if (tc != 0) {
                const char* msg = chonk_rdma_last_trap_msg();
                record_fatal(std::string("Blood RDMA control send trap (code=") +
                             std::to_string(tc) + "): " + (msg ? msg : "unknown"));
                return 1u;
            }
            return rc;
        }
#endif
#if defined(CHONKENGINE_HAVE_MLX5DV)
        return mlx5_ctrl_ring_send_cpp(ctrl_ring, slot, frame_bytes, seq);
#else
        static_cast<void>(slot);
        static_cast<void>(frame_bytes);
        static_cast<void>(seq);
        return 1u;
#endif
    }

    std::uint32_t poll_ctrl_ring_recv(std::uint32_t slot,
                                      std::uint64_t expected_seq,
                                      std::uint32_t hot_spin_iters) noexcept {
#if defined(CHONKENGINE_HAVE_BLOOD_RDMA)
        if (use_blood_ctrl) {
            if (!ensure_blood_rdma_thread()) {
                record_fatal("Blood RDMA control recv: thread registration failed");
                return 0xFFFFFFFFu;
            }
            const std::uint32_t rc = blood_rdma_ctrl_ring_recv(
                reinterpret_cast<std::uintptr_t>(&ctrl_ring), slot, expected_seq,
                reinterpret_cast<std::uintptr_t>(&stop_flag), hot_spin_iters);
            const int32_t tc = chonk_rdma_last_trap_code();
            if (tc != 0) {
                const char* msg = chonk_rdma_last_trap_msg();
                record_fatal(std::string("Blood RDMA control recv trap (code=") +
                             std::to_string(tc) + "): " + (msg ? msg : "unknown"));
                return 0xFFFFFFFFu;
            }
            return rc;
        }
#endif
#if defined(CHONKENGINE_HAVE_MLX5DV)
        return mlx5_ctrl_ring_recv_cpp(ctrl_ring, slot, expected_seq, stop_flag, hot_spin_iters);
#else
        static_cast<void>(slot);
        static_cast<void>(expected_seq);
        static_cast<void>(hot_spin_iters);
        return 0xFFFFFFFFu;
#endif
    }

    std::uint32_t post_ctrl_send_credit_locked(std::uint64_t rx_seq) noexcept {
#if defined(CHONKENGINE_HAVE_BLOOD_RDMA)
        if (use_blood_ctrl) {
            if (!ensure_blood_rdma_thread()) {
                record_fatal("Blood RDMA control credit: thread registration failed");
                return 1u;
            }
            const std::uint32_t rc = blood_rdma_ctrl_send_credit(
                reinterpret_cast<std::uintptr_t>(&ctrl_ring), rx_seq);
            const int32_t tc = chonk_rdma_last_trap_code();
            if (tc != 0) {
                const char* msg = chonk_rdma_last_trap_msg();
                record_fatal(std::string("Blood RDMA control credit trap (code=") +
                             std::to_string(tc) + "): " + (msg ? msg : "unknown"));
                return 1u;
            }
            return rc;
        }
#endif
#if defined(CHONKENGINE_HAVE_MLX5DV)
        return mlx5_ctrl_send_credit_cpp(ctrl_ring, rx_seq);
#else
        static_cast<void>(rx_seq);
        return 1u;
#endif
    }

    void init_distributed() {
        // 1. Allocate page-aligned coherent slab, advise 2 MiB THP to minimize ConnectX-7 MTT &
        //    GPU/IOMMU TLB entries across the 320 MiB slab, mlock, and register with CUDA.
        const char* thp_env     = std::getenv("CHONKENGINE_RDMA_THP");
        const bool use_thp      = (thp_env == nullptr || std::strcmp(thp_env, "0") != 0);
        constexpr std::size_t kHugeAlign = 2ULL * 1024ULL * 1024ULL;
        const std::size_t alloc_align    = use_thp ? kHugeAlign : kPageAlign;
        const std::size_t alloc_bytes =
            use_thp ? align_up(layout.total_bytes, kHugeAlign) : layout.total_bytes;

        const int pm_rc = ::posix_memalign(&slab_host, alloc_align, alloc_bytes);
        if (pm_rc != 0 || slab_host == nullptr) {
            throw std::runtime_error("posix_memalign(" + std::to_string(alloc_bytes) +
                                     ") failed: " + std::strerror(pm_rc));
        }
#if defined(MADV_HUGEPAGE)
        if (use_thp) {
            (void)::madvise(slab_host, alloc_bytes, MADV_HUGEPAGE);
        }
#endif
        std::memset(slab_host, 0, layout.total_bytes);

        if (::mlock(slab_host, layout.total_bytes) != 0) {
            throw std::runtime_error("mlock(" + std::to_string(layout.total_bytes) +
                                     ") failed (check ulimit -l): " + std::strerror(errno));
        }
        mlocked = true;

        cudaError_t cerr = cudaHostRegister(
            slab_host, layout.total_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (cerr != cudaSuccess) {
            throw std::runtime_error(std::string("cudaHostRegister failed: ") +
                                     cudaGetErrorName(cerr) + ": " + cudaGetErrorString(cerr));
        }
        cuda_registered = true;

        cerr = cudaHostGetDevicePointer(&slab_device, slab_host, 0);
        if (cerr != cudaSuccess) {
            throw std::runtime_error(std::string("cudaHostGetDevicePointer failed: ") +
                                     cudaGetErrorName(cerr) + ": " + cudaGetErrorString(cerr));
        }

        // 2. Open Rail A (required) and Rail B (optional when fallback enabled).
        init_rail_local(rail_a, config.rail_a_dev, config.gid_index, config.rank, 0u, slab_host,
                        layout.total_bytes, /*required=*/true);

        const bool want_rail_b = !config.rail_b_dev.empty();
        if (want_rail_b) {
            init_rail_local(rail_b, config.rail_b_dev, config.gid_index, config.rank, 1u, slab_host,
                            layout.total_bytes, /*required=*/!config.allow_single_rail_fallback);
        } else if (!config.allow_single_rail_fallback) {
            throw std::runtime_error("rail_b_dev is empty and allow_single_rail_fallback=false");
        }

        // 2b. Probe mlx5dv Direct-WQE capability and create dedicated RDMA control QP on rail_a.
        const char* direct_env    = std::getenv("CHONKENGINE_RDMA_DIRECT_WQE");
        const char* proxy_env     = std::getenv("CHONKENGINE_RDMA_PROXY");
        const char* fast_ctrl_env = std::getenv("CHONKENGINE_RDMA_FAST_CTRL");
        const bool want_direct =
            (direct_env == nullptr || std::strcmp(direct_env, "0") != 0) &&
            (proxy_env == nullptr || std::strcmp(proxy_env, "ibv") != 0);
        const bool want_fast_ctrl =
            (fast_ctrl_env == nullptr || std::strcmp(fast_ctrl_env, "0") != 0);

        bool local_dv_a    = false;
        bool local_dv_b    = false;
        bool local_dv_ctrl = false;
        Mlx5RailDescC dv_ctrl_desc{};
#if defined(CHONKENGINE_HAVE_MLX5DV)
        if (want_direct) {
            local_dv_a = init_mlx5dv_rail_desc(rail_a.qp, rail_a.cq, rail_a.mr, slab_host,
                                               rail_a.max_inline, dv_rail_a);
            if (rail_b.initialized) {
                local_dv_b = init_mlx5dv_rail_desc(rail_b.qp, rail_b.cq, rail_b.mr, slab_host,
                                                   rail_b.max_inline, dv_rail_b);
            }
        }
        if (want_fast_ctrl) {
            ctrl_cq = ibv_create_cq(rail_a.ctx, static_cast<int>(kCtrlCqSize), nullptr, nullptr, 0);
            if (ctrl_cq != nullptr) {
                ctrl_qp = create_rc_qp_with_inline(rail_a.pd, ctrl_cq, kCtrlQpMaxSendWr,
                                                   kCtrlQpMaxRecvWr, ctrl_max_inline);
                if (ctrl_qp != nullptr) {
                    ctrl_local_psn =
                        (0x654321u ^ (static_cast<std::uint32_t>(config.rank) << 12)) & 0xffffffu;
                    try {
                        transition_qp_init(ctrl_qp, rail_a.dev_name + ":ctrl");
                        local_dv_ctrl = init_mlx5dv_rail_desc(ctrl_qp, ctrl_cq, rail_a.mr, slab_host,
                                                              ctrl_max_inline, dv_ctrl_desc);
                    } catch (...) {
                        local_dv_ctrl = false;
                    }
                }
            }
            if (!local_dv_ctrl) { destroy_ctrl_qp(); }
        }
#else
        static_cast<void>(want_direct);
        static_cast<void>(want_fast_ctrl);
#endif

        // 3. Establish OOB TCP control socket.
        peer_fd = open_oob(config);

        // Bound rank 1's blocking receive if rank 0 disappears without a FIN.
        const int enabled = 1, idle = 3, interval = 3, probes = 3;
        if (::setsockopt(peer_fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle)) < 0 ||
            ::setsockopt(peer_fd, IPPROTO_TCP, TCP_KEEPINTVL, &interval, sizeof(interval)) < 0 ||
            ::setsockopt(peer_fd, IPPROTO_TCP, TCP_KEEPCNT, &probes, sizeof(probes)) < 0 ||
            ::setsockopt(peer_fd, SOL_SOCKET, SO_KEEPALIVE, &enabled, sizeof(enabled)) < 0) {
            throw std::system_error(errno, std::generic_category(), "OOB TCP keepalive");
        }

        // 4. Exchange RDMA handshake metadata (validate 8-byte magic+version prefix first under a
        //    bounded socket timeout so mixed-version peers fail fast instead of deadlocking).
        const char* one_wqe_env  = std::getenv("CHONKENGINE_RDMA_ONE_WQE");
        const bool allow_one_wqe = (one_wqe_env == nullptr || std::strcmp(one_wqe_env, "0") != 0);

        HandshakeMsg local_msg{};
        local_msg.magic                     = kHandshakeMagic;
        local_msg.version                   = kHandshakeVersion;
        local_msg.slab_bytes                = layout.total_bytes;
        local_msg.dual_rail_threshold_bytes = static_cast<std::uint32_t>(
            config.dual_rail_threshold_bytes);
        local_msg.caps = (local_dv_ctrl ? kCapFastCtrl : 0u) |
                         ((local_dv_a && allow_one_wqe) ? kCapOneWqeBf : 0u);
        local_msg.rail_a = pack_wire_info(rail_a, slab_host);
        local_msg.rail_b = pack_wire_info(rail_b, slab_host);
        if (local_dv_ctrl) {
            local_msg.rail_ctrl           = local_msg.rail_a;
            local_msg.rail_ctrl.active    = 1u;
            local_msg.rail_ctrl.qpn       = ctrl_qp->qp_num;
            local_msg.rail_ctrl.psn       = ctrl_local_psn;
        }

        const timeval hs_tv{30, 0};
        (void)::setsockopt(peer_fd, SOL_SOCKET, SO_RCVTIMEO, &hs_tv, sizeof(hs_tv));
        (void)::setsockopt(peer_fd, SOL_SOCKET, SO_SNDTIMEO, &hs_tv, sizeof(hs_tv));

        auto recv_handshake = [&](HandshakeMsg& msg) {
            recv_all(peer_fd, &msg, sizeof(msg.magic) + sizeof(msg.version));
            if (msg.magic != kHandshakeMagic || msg.version != kHandshakeVersion) {
                throw std::runtime_error(
                    "RDMA handshake magic/version mismatch with peer (expected v" +
                    std::to_string(kHandshakeVersion) + ", got v" + std::to_string(msg.version) +
                    ")");
            }
            recv_all(peer_fd,
                     reinterpret_cast<std::uint8_t*>(&msg) + sizeof(msg.magic) + sizeof(msg.version),
                     sizeof(HandshakeMsg) - (sizeof(msg.magic) + sizeof(msg.version)));
        };

        HandshakeMsg remote_msg{};
        if (config.rank == 0) {
            send_all(peer_fd, &local_msg, sizeof(local_msg));
            recv_handshake(remote_msg);
        } else {
            recv_handshake(remote_msg);
            send_all(peer_fd, &local_msg, sizeof(local_msg));
        }
        if (remote_msg.slab_bytes != layout.total_bytes) {
            throw std::runtime_error("RDMA slab_bytes mismatch with peer");
        }
        if (remote_msg.dual_rail_threshold_bytes != local_msg.dual_rail_threshold_bytes) {
            throw std::runtime_error(
                "dual_rail_threshold_bytes mismatch between rank 0 and rank 1 (local=" +
                std::to_string(local_msg.dual_rail_threshold_bytes) + ", peer=" +
                std::to_string(remote_msg.dual_rail_threshold_bytes) +
                "); set identical CHONKENGINE_DUAL_RAIL_THRESHOLD on both ranks");
        }
        if (remote_msg.rail_a.active == 0u) {
            throw std::runtime_error("Peer Rail A is not active");
        }
        {
            std::array<std::uint8_t, 16> local_a{}, remote_a{};
            std::memcpy(local_a.data(), rail_a.local_gid.raw, local_a.size());
            std::memcpy(remote_a.data(), remote_msg.rail_a.gid, remote_a.size());
            if (!gid_family_compatible(local_a, remote_a)) {
                throw std::runtime_error(
                    "Rail A GID address-family mismatch (local=" + format_gid(local_a) +
                    ", peer=" + format_gid(remote_a) +
                    "); configure matching IPv4/IPv6 addresses on both ranks or pass --tp-gid N");
            }
        }

        bool rail_b_family_ok = true;
        if (rail_b.initialized && remote_msg.rail_b.active != 0u) {
            std::array<std::uint8_t, 16> local_b{}, remote_b{};
            std::memcpy(local_b.data(), rail_b.local_gid.raw, local_b.size());
            std::memcpy(remote_b.data(), remote_msg.rail_b.gid, remote_b.size());
            rail_b_family_ok = gid_family_compatible(local_b, remote_b);
            if (!rail_b_family_ok) {
                std::fprintf(
                    stderr,
                    "[chonkengine::comm] warn: Rail B GID address-family mismatch "
                    "(local=%s, peer=%s); disabling Rail B\n",
                    format_gid(local_b).c_str(), format_gid(remote_b).c_str());
            }
        }

        dual_rail_active = rail_b.initialized && (remote_msg.rail_b.active != 0u) && rail_b_family_ok;
        if (!dual_rail_active && !config.allow_single_rail_fallback) {
            throw std::runtime_error("Dual-rail unavailable on peer and fallback is disabled");
        }
        if (rail_b.initialized && !dual_rail_active) {
            if (rail_b_family_ok) {
                std::fprintf(
                    stderr,
                    "[chonkengine::comm] warn: peer Rail B inactive; dropping local Rail B\n");
            }
            destroy_rail(rail_b);
            local_dv_b = false;
        }

        // 5. Transition QPs INIT -> RTR -> RTS.
        connect_rail_rtr_rts(rail_a, remote_msg.rail_a);
        if (dual_rail_active) {
            connect_rail_rtr_rts(rail_b, remote_msg.rail_b);
        }

        // 5b. Finalize Direct-WQE proxy descriptors and negotiate 1-WQE + fast RDMA control ring.
        direct_wqe_active = local_dv_a && (!dual_rail_active || local_dv_b);
        if (direct_wqe_active) {
            dv_rail_a.remote_slab = rail_a.remote_slab_addr;
            dv_rail_a.rkey_be     = bswap32_be(rail_a.remote_rkey);
            if (dual_rail_active) {
                dv_rail_b.remote_slab = rail_b.remote_slab_addr;
                dv_rail_b.rkey_be     = bswap32_be(rail_b.remote_rkey);
            }
#if defined(CHONKENGINE_HAVE_BLOOD_RDMA)
            if (proxy_env != nullptr && std::strcmp(proxy_env, "cpp") == 0) {
                proxy_backend = ProxyBackend::CppDirectWqe;
            } else {
                proxy_backend = ProxyBackend::BloodDirectWqe;
            }
#else
            proxy_backend = ProxyBackend::CppDirectWqe;
#endif
        } else {
            proxy_backend = ProxyBackend::Ibv;
        }

        // Exchange post-rail-negotiation effective 1-WQE capability so both ranks always agree on
        // trailer placement even under asymmetric rail B fallback or CHONKENGINE_RDMA_ONE_WQE=0.
        const std::uint32_t local_eff_caps =
            ((allow_one_wqe && direct_wqe_active) ? kCapOneWqeBf : 0u) |
            ((allow_one_wqe && direct_wqe_active && dual_rail_active) ? kCapDualOneWqeBf : 0u);
        std::uint32_t remote_eff_caps = 0u;
        if (config.rank == 0) {
            send_all(peer_fd, &local_eff_caps, sizeof(local_eff_caps));
            recv_all(peer_fd, &remote_eff_caps, sizeof(remote_eff_caps));
        } else {
            recv_all(peer_fd, &remote_eff_caps, sizeof(remote_eff_caps));
            send_all(peer_fd, &local_eff_caps, sizeof(local_eff_caps));
        }
        const std::uint32_t eff_caps = local_eff_caps & remote_eff_caps;
        const bool single_one_wqe    = (eff_caps & kCapOneWqeBf) != 0u;
        const bool dual_one_wqe_ok   = (eff_caps & kCapDualOneWqeBf) != 0u;
        one_wqe_bf_active            = single_one_wqe;
        const std::uint32_t one_wqe_mask =
            (single_one_wqe ? kOneWqeSingleBit : 0u) | (dual_one_wqe_ok ? kOneWqeDualBit : 0u);

        const timeval no_tv{0, 0};
        (void)::setsockopt(peer_fd, SOL_SOCKET, SO_RCVTIMEO, &no_tv, sizeof(no_tv));
        (void)::setsockopt(peer_fd, SOL_SOCKET, SO_SNDTIMEO, &no_tv, sizeof(no_tv));

        const bool negotiated_fast_ctrl =
            local_dv_ctrl && ((remote_msg.caps & kCapFastCtrl) != 0u) &&
            (remote_msg.rail_ctrl.active != 0u);
        if (negotiated_fast_ctrl) {
            connect_qp_rtr_rts(ctrl_qp, rail_a.dev_name + ":ctrl", rail_a.active_mtu,
                               ctrl_local_psn, remote_msg.rail_ctrl, remote_msg.rail_ctrl.qpn,
                               remote_msg.rail_ctrl.psn, rail_a.gid_index);
            const auto local_base        = reinterpret_cast<std::uintptr_t>(slab_host);
            const auto remote_base       = remote_msg.rail_ctrl.slab_addr;
            ctrl_ring                    = Mlx5CtrlRingC{};
            ctrl_ring.sq_buf             = dv_ctrl_desc.sq_buf;
            ctrl_ring.dbrec_snd          = dv_ctrl_desc.dbrec_snd;
            ctrl_ring.bf_reg             = dv_ctrl_desc.bf_reg;
            ctrl_ring.cq_buf             = dv_ctrl_desc.cq_buf;
            ctrl_ring.cq_dbrec           = dv_ctrl_desc.cq_dbrec;
            ctrl_ring.local_tx_base      = local_base + layout.ctrl_tx_offset;
            ctrl_ring.local_rx_base      = local_base + layout.ctrl_rx_offset;
            ctrl_ring.local_tail_base    = local_base + layout.ctrl_tail_offset;
            ctrl_ring.remote_rx_base     = remote_base + layout.ctrl_rx_offset;
            ctrl_ring.remote_tail_base   = remote_base + layout.ctrl_tail_offset;
            ctrl_ring.remote_credit_addr = remote_base + layout.ctrl_credit_offset;
            ctrl_ring.sq_mask            = dv_ctrl_desc.sq_mask;
            ctrl_ring.bf_size            = dv_ctrl_desc.bf_size;
            ctrl_ring.bf_offset          = 0u;
            ctrl_ring.sqn                = dv_ctrl_desc.sqn;
            ctrl_ring.lkey_be            = dv_ctrl_desc.lkey_be;
            ctrl_ring.rkey_be            = bswap32_be(remote_msg.rail_ctrl.rkey);
            ctrl_ring.sq_pi              = 0u;
            ctrl_ring.cq_mask            = dv_ctrl_desc.cq_mask;
            ctrl_ring.cq_log_cnt         = dv_ctrl_desc.cq_log_cnt;
            ctrl_ring.cq_ci              = 0u;
            ctrl_ring.max_inline         = ctrl_max_inline;
            ctrl_ring.stop_flag_ptr      = reinterpret_cast<std::uintptr_t>(&stop_flag);
            fast_ctrl_active             = true;
#if defined(CHONKENGINE_HAVE_BLOOD_RDMA)
            use_blood_ctrl = (proxy_env == nullptr || std::strcmp(proxy_env, "cpp") != 0);
#else
            use_blood_ctrl = false;
#endif
        } else {
            destroy_ctrl_qp();
        }

        // 6. Populate immutable DeviceCommHandle.
        auto* d_base                     = static_cast<std::uint8_t*>(slab_device);
        handle.d_slab_base               = d_base;
        handle.d_ring                    = reinterpret_cast<RingCmd*>(d_base + layout.ring_offset);
        handle.d_rx_trailer_a            = reinterpret_cast<SlotTrailer*>(d_base +
                                                                          layout.trailer_a_offset);
        handle.d_rx_trailer_b            = reinterpret_cast<SlotTrailer*>(d_base +
                                                                          layout.trailer_b_offset);
        handle.d_seq                     = reinterpret_cast<DeviceSeqState*>(
                                                d_base + layout.seq_state_offset);
        handle.layout                    = layout;
        handle.dual_rail_threshold_bytes = static_cast<std::uint32_t>(
            config.dual_rail_threshold_bytes);
        handle.dual_rail_active          = dual_rail_active ? 1u : 0u;
        handle.one_wqe_bf_active         = one_wqe_mask;
        handle.rank                      = config.rank;
        handle.world_size                = config.world_size;

        // 7. Barrier over TCP so both sides are guaranteed in RTS before proxy starts.
        oob_barrier();

        std::fprintf(stderr,
                     "[chonkengine::comm] info: RDMA rank %d ready (dual_rail=%d threshold=%d "
                     "proxy=%s one_wqe_bf=0x%x fast_ctrl=%d)\n",
                     config.rank, dual_rail_active ? 1 : 0, config.dual_rail_threshold_bytes,
                     proxy_backend_name(proxy_backend), one_wqe_mask,
                     fast_ctrl_active ? 1 : 0);

        // 8. Spawn pinned proxy thread and wait until it enters polling loop or reports failure.
        proxy_thread = std::thread([this]() { proxy_loop(); });
        std::uint32_t ready_state = 0u;
        while ((ready_state = proxy_ready.load(std::memory_order_acquire)) == 0u) {
            std::this_thread::yield();
        }
        if (ready_state != 1u) {
            std::string err_msg;
            {
                std::lock_guard<std::mutex> lk(fatal_mu);
                err_msg = fatal_msg;
            }
            throw std::runtime_error(err_msg.empty() ? "RDMA proxy failed during startup" : err_msg);
        }
    }

    void oob_barrier() {
        if (config.world_size <= 1) { return; }
        if (peer_fd < 0) { throw std::logic_error("OOB control socket is not connected"); }
        const std::uint32_t tx = kBarrierMagic;
        std::uint32_t rx       = 0;
        if (config.rank == 0) {
            send_all(peer_fd, &tx, sizeof(tx));
            recv_all(peer_fd, &rx, sizeof(rx));
        } else {
            recv_all(peer_fd, &rx, sizeof(rx));
            send_all(peer_fd, &tx, sizeof(tx));
        }
        if (rx != kBarrierMagic) {
            throw std::runtime_error("OOB barrier magic mismatch");
        }
    }

    void shutdown_all() noexcept {
        if (is_shutdown) { return; }
        is_shutdown = true;

        stop_flag.store(1u, std::memory_order_release);
        if (proxy_thread.joinable()) { proxy_thread.join(); }
        log_trailer_trap_diag_if_set();

        {
            std::lock_guard lock(peer_close_mu);
            fast_ping_sent.reset();
            if (peer_fd >= 0) {
                ::shutdown(peer_fd, SHUT_RDWR);
                ::close(peer_fd);
                peer_fd = -1;
            }
        }

        destroy_ctrl_qp();
        destroy_rail(rail_b);
        destroy_rail(rail_a);

        if (cuda_registered && slab_host != nullptr) {
            const cudaError_t cerr = cudaHostUnregister(slab_host);
            if (cerr != cudaSuccess) {
                std::fprintf(stderr, "[chonkengine::comm] cudaHostUnregister failed: %s\n",
                             cudaGetErrorString(cerr));
            }
            cuda_registered = false;
            slab_device     = nullptr;
        }
        if (mlocked && slab_host != nullptr) {
            if (::munlock(slab_host, layout.total_bytes) != 0) {
                std::fprintf(stderr, "[chonkengine::comm] munlock failed: %s\n",
                             std::strerror(errno));
            }
            mlocked = false;
        }
        if (slab_host != nullptr) {
            std::free(slab_host);
            slab_host = nullptr;
        }

        handle = DeviceCommHandle{};
        handle.rank       = config.rank;
        handle.world_size = config.world_size;
        dual_rail_active  = false;
        direct_wqe_active = false;
        one_wqe_bf_active = false;
        fast_ctrl_active  = false;
        use_blood_ctrl    = false;
        proxy_backend     = ProxyBackend::Ibv;
    }
};

RdmaTransport::RdmaTransport(const TpConfig& config) : impl_(std::make_unique<Impl>()) {
    TpConfig effective = config;
    effective.dual_rail_threshold_bytes =
        resolve_dual_rail_threshold_bytes(config.dual_rail_threshold_bytes);
    validate_tp_config(effective);
    impl_->config             = effective;
    impl_->handle.rank        = effective.rank;
    impl_->handle.world_size  = effective.world_size;
    impl_->handle.layout      = impl_->layout;
    impl_->handle.dual_rail_threshold_bytes =
        static_cast<std::uint32_t>(effective.dual_rail_threshold_bytes);

    if (effective.world_size == 1) { return; }

    try {
        impl_->init_distributed();
    } catch (...) {
        impl_->shutdown_all();
        throw;
    }
}

RdmaTransport::~RdmaTransport() {
    if (impl_) { impl_->shutdown_all(); }
}

const TpConfig& RdmaTransport::config() const noexcept { return impl_->config; }

int RdmaTransport::rank() const noexcept { return impl_->config.rank; }

int RdmaTransport::world_size() const noexcept { return impl_->config.world_size; }

bool RdmaTransport::is_distributed() const noexcept { return impl_->config.world_size > 1; }

bool RdmaTransport::dual_rail_active() const noexcept { return impl_->dual_rail_active; }

bool RdmaTransport::direct_wqe_active() const noexcept { return impl_->direct_wqe_active; }

bool RdmaTransport::fast_control_active() const noexcept { return impl_->fast_ctrl_active; }

const SlabLayout& RdmaTransport::layout() const noexcept { return impl_->layout; }

DeviceCommHandle RdmaTransport::device_handle() const noexcept { return impl_->handle; }

std::uint32_t RdmaTransport::alloc_large_ar_slot() noexcept {
    return kSmallSlots + (impl_->large_ar_toggle.fetch_add(1u, std::memory_order_relaxed) & 1u);
}

void* RdmaTransport::device_tx_buf(std::uint32_t slot) const {
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("RdmaTransport::device_tx_buf: invalid slot " +
                                std::to_string(slot));
    }
    if (impl_->slab_device == nullptr) { return nullptr; }
    return impl_->handle.tx_buf(slot);
}

void* RdmaTransport::device_rx_buf(std::uint32_t slot) const {
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("RdmaTransport::device_rx_buf: invalid slot " +
                                std::to_string(slot));
    }
    if (impl_->slab_device == nullptr) { return nullptr; }
    return impl_->handle.rx_buf(slot);
}

void* RdmaTransport::host_tx_buf(std::uint32_t slot) const {
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("RdmaTransport::host_tx_buf: invalid slot " +
                                std::to_string(slot));
    }
    if (impl_->slab_host == nullptr) { return nullptr; }
    return static_cast<std::uint8_t*>(impl_->slab_host) + impl_->layout.tx_offset(slot);
}

void* RdmaTransport::host_rx_buf(std::uint32_t slot) const {
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("RdmaTransport::host_rx_buf: invalid slot " +
                                std::to_string(slot));
    }
    if (impl_->slab_host == nullptr) { return nullptr; }
    return static_cast<std::uint8_t*>(impl_->slab_host) + impl_->layout.rx_offset(slot);
}

std::uint64_t RdmaTransport::posted_proxy_seq() const noexcept {
    return impl_->posted_proxy_seq.load(std::memory_order_acquire);
}

std::uint64_t RdmaTransport::device_ar_seq() const noexcept {
    if (impl_->slab_host == nullptr) { return 0; }
    return __atomic_load_n(&impl_->sequence_state()->ar_seq, __ATOMIC_ACQUIRE);
}

CommWaitStats RdmaTransport::comm_wait_stats() const noexcept {
    if (impl_->slab_host == nullptr) { return {}; }
    const DeviceSeqState* st = impl_->sequence_state();
    CommWaitStats out{};
    out.wait_ns     = __atomic_load_n(&st->wait_ns_accum, __ATOMIC_ACQUIRE);
    out.wait_misses = __atomic_load_n(&st->wait_misses_accum, __ATOMIC_ACQUIRE);
    out.ar_ops      = __atomic_load_n(&st->ar_seq, __ATOMIC_ACQUIRE);
    return out;
}

void RdmaTransport::reset_comm_wait_stats() noexcept {
    if (impl_->slab_host == nullptr) { return; }
    DeviceSeqState* st = impl_->sequence_state();
    __atomic_store_n(&st->wait_ns_accum, 0ULL, __ATOMIC_RELEASE);
    __atomic_store_n(&st->wait_misses_accum, 0ULL, __ATOMIC_RELEASE);
}

bool RdmaTransport::has_fatal_error() const noexcept {
    return impl_->fatal_error.load(std::memory_order_acquire);
}

std::string RdmaTransport::fatal_error_message() const {
    std::lock_guard<std::mutex> lock(impl_->fatal_mu);
    return impl_->fatal_msg;
}

void RdmaTransport::send_control(const void* data, std::size_t bytes) {
    if (bytes == 0) { return; }
    if (impl_->config.world_size <= 1 || impl_->peer_fd < 0) {
        throw std::logic_error("RdmaTransport::send_control requires world_size == 2");
    }
    send_all(impl_->peer_fd, data, bytes);
}

void RdmaTransport::recv_control(void* data, std::size_t bytes) {
    if (bytes == 0) { return; }
    if (impl_->config.world_size <= 1 || impl_->peer_fd < 0) {
        throw std::logic_error("RdmaTransport::recv_control requires world_size == 2");
    }
    recv_all(impl_->peer_fd, data, bytes);
}

void RdmaTransport::send_control_frame(std::uint32_t cmd, const void* payload, std::size_t bytes) {
    if (impl_->config.world_size <= 1 || impl_->peer_fd < 0) {
        throw std::logic_error("RdmaTransport::send_control_frame requires world_size == 2");
    }
    if (bytes > 0 && payload == nullptr) {
        throw std::invalid_argument("RdmaTransport::send_control_frame: null payload");
    }
    if (bytes > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("RdmaTransport::send_control_frame: payload exceeds uint32_t");
    }
    if (cmd == kCtrlTcpOverflowCmd) {
        throw std::invalid_argument("RdmaTransport::send_control_frame: reserved command sentinel");
    }

    if (!impl_->fast_ctrl_active) {
        struct FrameHdr {
            std::uint32_t cmd;
            std::uint32_t bytes;
        } hdr{cmd, static_cast<std::uint32_t>(bytes)};
        if (bytes <= 4096u) {
            std::uint8_t stack_buf[sizeof(hdr) + 4096u];
            std::memcpy(stack_buf, &hdr, sizeof(hdr));
            if (bytes > 0) { std::memcpy(stack_buf + sizeof(hdr), payload, bytes); }
            send_all(impl_->peer_fd, stack_buf, sizeof(hdr) + bytes);
        } else {
            send_all(impl_->peer_fd, &hdr, sizeof(hdr));
            send_all(impl_->peer_fd, payload, bytes);
        }
        return;
    }

    std::lock_guard<std::mutex> tx_lock(impl_->ctrl_tx_mu);
    const std::uint64_t* credit_ptr = impl_->local_ctrl_credit_ptr();
    std::uint32_t credit_spins      = 0;
    const auto credit_wait_start    = std::chrono::steady_clock::now();
    while ((impl_->ctrl_tx_seq - __atomic_load_n(credit_ptr, __ATOMIC_ACQUIRE)) >=
           (kCtrlRingSlots - 1u)) {
        if (impl_->stop_flag.load(std::memory_order_acquire) != 0u || impl_->peer_fd_closed()) {
            throw std::runtime_error("RDMA control send aborted waiting for ring credit");
        }
        if (++credit_spins > 4096u) {
#if defined(CHONKENGINE_HAVE_MLX5DV)
            const auto [drained, had_err] = mlx5_drain_cq_raw_cpp(
                impl_->ctrl_ring.cq_buf, impl_->ctrl_ring.cq_dbrec, impl_->ctrl_ring.cq_mask,
                impl_->ctrl_ring.cq_log_cnt, impl_->ctrl_ring.cq_ci);
            if (drained > 0u) {
                impl_->ctrl_ring.completed_ops += static_cast<std::uint64_t>(drained) * 16ull;
            }
            if (had_err) {
                impl_->record_fatal("RDMA control send CQE error while waiting for ring credit");
                throw std::runtime_error("RDMA control send CQE error while waiting for ring credit");
            }
#endif
            if (std::chrono::steady_clock::now() - credit_wait_start >= std::chrono::seconds(30)) {
                impl_->record_fatal("RDMA control send timed out waiting for ring credit");
                throw std::runtime_error("RDMA control send timed out waiting for ring credit");
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
    }

    const std::uint64_t seq  = impl_->ctrl_tx_seq + 1ull;
    const std::uint32_t slot = static_cast<std::uint32_t>((seq - 1ull) & kCtrlRingMask);
    auto* slot_tx = static_cast<std::uint8_t*>(impl_->slab_host) +
                    impl_->layout.ctrl_tx_offset_for(slot);

    if (bytes <= kCtrlMaxInlinePayload) {
        const std::uint32_t body_u32 = static_cast<std::uint32_t>(bytes);
        std::memcpy(slot_tx, &cmd, sizeof(cmd));
        std::memcpy(slot_tx + 4, &body_u32, sizeof(body_u32));
        if (bytes > 0) { std::memcpy(slot_tx + kCtrlFrameHeaderBytes, payload, bytes); }
        const std::uint32_t frame_bytes = static_cast<std::uint32_t>(kCtrlFrameHeaderBytes + bytes);
        if (impl_->post_ctrl_ring_send_locked(slot, frame_bytes, seq) != 0u) {
            impl_->record_fatal("RDMA control send CQE error");
            throw std::runtime_error("RDMA control send CQE error");
        }
        impl_->ctrl_tx_seq = seq;
    } else {
        const std::uint32_t sentinel[4] = {
            kCtrlTcpOverflowCmd, cmd, static_cast<std::uint32_t>(bytes), 0u};
        std::memcpy(slot_tx, sentinel, sizeof(sentinel));
        if (impl_->post_ctrl_ring_send_locked(slot, static_cast<std::uint32_t>(sizeof(sentinel)),
                                              seq) != 0u) {
            impl_->record_fatal("RDMA control overflow sentinel CQE error");
            throw std::runtime_error("RDMA control overflow sentinel CQE error");
        }
        impl_->ctrl_tx_seq = seq;
        // Bound TCP send so an async control-QP sentinel failure cannot wedge send_all() forever.
        const timeval overflow_tv{30, 0};
        const timeval no_tv{0, 0};
        (void)::setsockopt(impl_->peer_fd, SOL_SOCKET, SO_SNDTIMEO, &overflow_tv,
                           sizeof(overflow_tv));
        try {
            send_all(impl_->peer_fd, payload, bytes);
        } catch (...) {
            (void)::setsockopt(impl_->peer_fd, SOL_SOCKET, SO_SNDTIMEO, &no_tv, sizeof(no_tv));
            impl_->record_fatal("RDMA control TCP overflow send failed");
            throw;
        }
        (void)::setsockopt(impl_->peer_fd, SOL_SOCKET, SO_SNDTIMEO, &no_tv, sizeof(no_tv));
    }
}

std::uint32_t RdmaTransport::recv_control_frame(std::vector<std::uint8_t>& out) {
    if (impl_->config.world_size <= 1 || impl_->peer_fd < 0) {
        throw std::logic_error("RdmaTransport::recv_control_frame requires world_size == 2");
    }

    if (!impl_->fast_ctrl_active) {
        struct FrameHdr {
            std::uint32_t cmd;
            std::uint32_t bytes;
        } hdr{};
        recv_all(impl_->peer_fd, &hdr, sizeof(hdr));
        out.resize(hdr.bytes);
        if (hdr.bytes > 0) { recv_all(impl_->peer_fd, out.data(), hdr.bytes); }
        return hdr.cmd;
    }

    const std::uint64_t seq  = impl_->ctrl_rx_seq + 1ull;
    const std::uint32_t slot = static_cast<std::uint32_t>((seq - 1ull) & kCtrlRingMask);

    std::uint32_t frame_bytes = 0;
    for (;;) {
        const std::uint32_t spin_budget = impl_->ctrl_rx_hot ? kCtrlHotSpinIters : 0u;
        frame_bytes = impl_->poll_ctrl_ring_recv(slot, seq, spin_budget);
        if (frame_bytes == 0xFFFFFFFFu) {
            throw std::runtime_error("RDMA control recv aborted");
        }
        if (frame_bytes > 0u) {
            impl_->ctrl_rx_hot = true;
            break;
        }
        impl_->ctrl_rx_hot = false;
        if (impl_->stop_flag.load(std::memory_order_acquire) != 0u) {
            throw std::runtime_error("RDMA control recv aborted");
        }
        if (impl_->peer_fd_closed()) {
            throw std::runtime_error("OOB TCP recv: peer closed connection");
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    if (frame_bytes < kCtrlFrameHeaderBytes || frame_bytes > kCtrlSlotBytes) {
        throw std::runtime_error("RDMA control recv: invalid frame_bytes " +
                                 std::to_string(frame_bytes));
    }

    const auto* slot_rx = static_cast<const std::uint8_t*>(impl_->slab_host) +
                          impl_->layout.ctrl_rx_offset_for(slot);
    std::uint32_t cmd        = 0;
    std::uint32_t body_bytes = 0;
    std::memcpy(&cmd, slot_rx, sizeof(cmd));
    std::memcpy(&body_bytes, slot_rx + 4, sizeof(body_bytes));

    auto maybe_send_credit = [&](std::uint64_t done_seq) {
        if ((done_seq % kCtrlCreditInterval) == 0ull) {
            std::lock_guard<std::mutex> tx_lock(impl_->ctrl_tx_mu);
            if (impl_->post_ctrl_send_credit_locked(done_seq) != 0u) {
                impl_->record_fatal("RDMA control credit CQE error");
                throw std::runtime_error("RDMA control credit CQE error");
            }
        }
    };

    if (cmd == kCtrlTcpOverflowCmd) {
        if (frame_bytes != 16u) {
            throw std::runtime_error("RDMA control recv: invalid overflow sentinel size");
        }
        std::uint32_t real_cmd   = 0;
        std::uint32_t real_bytes = 0;
        std::memcpy(&real_cmd, slot_rx + 4, sizeof(real_cmd));
        std::memcpy(&real_bytes, slot_rx + 8, sizeof(real_bytes));
        impl_->ctrl_rx_seq = seq;
        maybe_send_credit(seq);
        out.resize(real_bytes);
        if (real_bytes > 0) { recv_all(impl_->peer_fd, out.data(), real_bytes); }
        return real_cmd;
    }

    if (frame_bytes != kCtrlFrameHeaderBytes + body_bytes) {
        throw std::runtime_error("RDMA control recv: frame/body length mismatch");
    }
    out.resize(body_bytes);
    if (body_bytes > 0) { std::memcpy(out.data(), slot_rx + kCtrlFrameHeaderBytes, body_bytes); }
    impl_->ctrl_rx_seq = seq;
    maybe_send_credit(seq);
    return cmd;
}

void RdmaTransport::barrier() { impl_->oob_barrier(); }

bool RdmaTransport::poll_worker_stop() {
    std::lock_guard lock(impl_->peer_close_mu);
    const int fd = impl_->checked_peer();
    if (!impl_->fast_ctrl_active) { return impl_->idle_heartbeat.poll(fd); }
    return impl_->poll_fast_reverse_locked(fd, IdleHeartbeat::Await::StopRequest);
}

bool RdmaTransport::tick_idle_heartbeat() {
    bool send_fast_ping = false;
    {
        std::lock_guard lock(impl_->peer_close_mu);
        const int fd = impl_->checked_peer();
        if (!impl_->fast_ctrl_active) {
            return impl_->idle_heartbeat.tick(fd, IdleHeartbeat::Clock::now());
        }
        if (impl_->poll_fast_reverse_locked(fd, IdleHeartbeat::Await::StopRequest)) {
            return true;
        }
        const auto now = IdleHeartbeat::Clock::now();
        if (impl_->fast_ping_sent.has_value()) {
            if (now - *impl_->fast_ping_sent >= IdleHeartbeat::timeout) {
                throw std::runtime_error("rank 1 idle heartbeat timed out");
            }
            return false;
        }
        impl_->fast_ping_sent = now;
        send_fast_ping        = true;
    }
    if (send_fast_ping) {
        try {
            send_control_frame(0u, nullptr, 0u);
        } catch (...) {
            std::lock_guard lock(impl_->peer_close_mu);
            impl_->fast_ping_sent.reset();
            throw;
        }
    }
    return false;
}

void RdmaTransport::request_peer_stop() {
    std::lock_guard lock(impl_->peer_close_mu);
    IdleHeartbeat::request_stop(impl_->checked_peer());
}

void RdmaTransport::reply_idle_heartbeat() {
    std::lock_guard lock(impl_->peer_close_mu);
    IdleHeartbeat::reply(impl_->checked_peer());
}

void RdmaTransport::wait_for_worker_shutdown() {
    const auto deadline = IdleHeartbeat::Clock::now() + IdleHeartbeat::timeout;
    while (IdleHeartbeat::Clock::now() < deadline) {
        {
            std::lock_guard lock(impl_->peer_close_mu);
            const int fd = impl_->checked_peer();
            const bool done =
                impl_->fast_ctrl_active
                    ? impl_->poll_fast_reverse_locked(fd, IdleHeartbeat::Await::ShutdownAck)
                    : impl_->idle_heartbeat.poll(fd, IdleHeartbeat::Await::ShutdownAck);
            if (done) { return; }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::runtime_error("timed out waiting for rank 1 shutdown acknowledgement");
}

void RdmaTransport::acknowledge_shutdown() {
    std::lock_guard lock(impl_->peer_close_mu);
    IdleHeartbeat::acknowledge_shutdown(impl_->checked_peer());
}

void RdmaTransport::abort_control() noexcept {
    impl_->abort_control();
}

void RdmaTransport::shutdown() noexcept {
    if (impl_) { impl_->shutdown_all(); }
}

} // namespace chonkengine::comm
