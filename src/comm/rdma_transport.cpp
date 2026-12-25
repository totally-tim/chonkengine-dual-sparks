#include "comm/rdma_transport.h"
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
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

#if defined(__linux__)
#include <sched.h>
#endif

namespace chonkengine::comm {
namespace {

constexpr std::uint32_t kHandshakeMagic   = 0x51575450u; // "QWTP"
constexpr std::uint32_t kHandshakeVersion = 6u;          // v6: dedicated RDMA control ring QP
constexpr std::uint32_t kBarrierMagic     = 0x51574252u; // "QWBR"
constexpr std::uint32_t kQpMaxSendWr      = 512u;
constexpr std::uint32_t kQpMaxRecvWr      = 16u;
constexpr std::uint32_t kCqSize           = 1024u;
constexpr std::uint32_t kReqInlineData    = 512u;
constexpr std::uint64_t kSignalInterval   = 16ull;
constexpr std::uint64_t kMaxInflightOps   = 128ull; // 256 WRs < kQpMaxSendWr (512)
constexpr std::uint32_t kCtrlQpMaxSendWr  = 64u;
constexpr std::uint32_t kCtrlCqSize       = 128u;
constexpr std::uint64_t kCtrlSigInterval  = 4ull;
constexpr std::uint64_t kCtrlMaxInflight  = 8ull;  // <= kCtrlRingSlots/2: guarantees TX DMA retires before slot wrap
static_assert(kCtrlMaxInflight <= kCtrlRingSlots / 2u,
              "kCtrlMaxInflight must not wrap kCtrlRingSlots before TX DMA completes");
static_assert(kCtrlSigInterval <= kCtrlMaxInflight,
              "kCtrlSigInterval must produce CQ completions before hitting kCtrlMaxInflight");
constexpr int kOobConnectTimeoutSec       = 60;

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
    std::uint32_t ctrl_qpn;
    std::uint32_t ctrl_psn;
    std::uint32_t pad;
    RailWireInfo rail_a;
    RailWireInfo rail_b;
};
static_assert(sizeof(HandshakeMsg) == 128, "HandshakeMsg must have no implicit padding");

struct RailContext {
    std::string dev_name;
    ibv_context* ctx           = nullptr;
    ibv_pd* pd                 = nullptr;
    ibv_mr* mr                 = nullptr;
    ibv_cq* cq                 = nullptr;
    ibv_qp* qp                 = nullptr;
    ibv_gid local_gid{};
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

bool is_zero_gid(const ibv_gid& gid) noexcept {
    for (unsigned char b : gid.raw) {
        if (b != 0) { return false; }
    }
    return true;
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

void check_rocev2_gid_type(const std::string& dev_name, int gid_index) noexcept {
#if defined(__linux__)
    char path[256];
    std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d",
                  dev_name.c_str(), gid_index);
    std::FILE* f = std::fopen(path, "r");
    if (f == nullptr) { return; }
    char buf[64]{};
    const bool ok = (std::fgets(buf, sizeof(buf), f) != nullptr);
    std::fclose(f);
    if (!ok) { return; }
    if (std::strstr(buf, "RoCE v2") == nullptr) {
        std::size_t n = std::strlen(buf);
        while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) { buf[--n] = '\0'; }
        std::fprintf(stderr,
                     "[chonkengine::comm] warn: '%s' gid[%d] type is '%s' (expected 'RoCE v2')\n",
                     dev_name.c_str(), gid_index, buf);
    }
#else
    static_cast<void>(dev_name);
    static_cast<void>(gid_index);
#endif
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

    if (ibv_query_gid(rail.ctx, 1, gid_index, &rail.local_gid) != 0 ||
        is_zero_gid(rail.local_gid)) {
        destroy_rail(rail);
        if (required) {
            throw std::runtime_error("ibv_query_gid('" + dev_name + "', gid_index=" +
                                     std::to_string(gid_index) + ") returned invalid/zero GID");
        }
        std::fprintf(stderr,
                     "[chonkengine::comm] warn: optional rail '%s' gid[%d] invalid; falling back\n",
                     dev_name.c_str(), gid_index);
        return false;
    }

    check_rocev2_gid_type(dev_name, gid_index);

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

void connect_rail_rtr_rts(RailContext& rail, const RailWireInfo& remote, int gid_index) {
    rail.remote_slab_addr = remote.slab_addr;
    rail.remote_rkey      = remote.rkey;
    connect_qp_rtr_rts(rail.qp, rail.dev_name, rail.active_mtu, rail.local_psn, remote,
                       remote.qpn, remote.psn, gid_index);
}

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
    bool is_shutdown       = false;

    // The owner closes the socket after the blocking control loop and
    // proxy have stopped. Cross-thread stop and abort calls take this lock.
    int peer_fd = -1;
    std::mutex peer_close_mu;
    IdleHeartbeat idle_heartbeat;
    StalledPeer stalled_peer;
    RailContext rail_a{};
    RailContext rail_b{};

    // Dedicated host-only RDMA control ring QP on rail_a (never contends with proxy_loop's SQ).
    ibv_cq* ctrl_cq              = nullptr;
    ibv_qp* ctrl_qp              = nullptr;
    std::uint32_t ctrl_local_psn = 0;
    std::uint32_t ctrl_max_inline = 0;
    std::uint64_t ctrl_posted_ops = 0;
    std::uint64_t ctrl_completed_ops = 0;
    std::atomic<std::uint64_t> ctrl_tx_seq{0};
    std::atomic<std::uint64_t> ctrl_rx_seq{0};
    bool ctrl_ready = false;

    std::atomic<bool> stop_flag{false};
    std::atomic<bool> proxy_ready{false};
    std::atomic<std::uint64_t> posted_proxy_seq{0};
    std::atomic<std::uint32_t> large_ar_toggle{0};
    std::atomic<bool> fatal_error{false};
    mutable std::mutex fatal_mu;
    std::string fatal_msg;

    std::thread proxy_thread;

    DeviceSeqState* sequence_state() const noexcept {
        return reinterpret_cast<DeviceSeqState*>(
            static_cast<std::uint8_t*>(slab_host) + layout.seq_state_offset);
    }

    void abort_control() noexcept {
        std::lock_guard lock(peer_close_mu);
        if (peer_fd < 0) return;
        __atomic_store_n(&sequence_state()->abort, 1ULL, __ATOMIC_RELEASE);
        fatal_error.store(true, std::memory_order_release);
        RankProcess::wake_watchdog();
        stop_flag.store(true, std::memory_order_release);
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
            if (stop_flag.load(std::memory_order_relaxed)) { return false; }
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

    void proxy_loop() noexcept {
        pin_current_thread_to_cpu(config.proxy_cpu);
        auto* ring = reinterpret_cast<RingCmd*>(static_cast<std::uint8_t*>(slab_host) +
                                                layout.ring_offset);

        proxy_ready.store(true, std::memory_order_release);

        std::uint64_t expected_seq = 1;
        std::uint32_t idle_spins   = 0;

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
            if ((idle_spins & 63u) == 0u) {
                if (rail_a.posted_ops > rail_a.completed_ops && !drain_cq(rail_a)) { return; }
                if (dual_rail_active && rail_b.posted_ops > rail_b.completed_ops &&
                    !drain_cq(rail_b)) {
                    return;
                }
                if (stop_flag.load(std::memory_order_acquire)) { return; }
                if ((idle_spins & 65535u) == 0 && peer_lost()) return;
                // Yield Cortex-X925 TDP only during long request-idle gaps (> ~2-5 ms),
                // never during active decode/prefill steps (idle_spins resets on every op).
                if (idle_spins > 1'000'000u && rail_a.posted_ops == rail_a.completed_ops &&
                    (!dual_rail_active || rail_b.posted_ops == rail_b.completed_ops)) {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
        }
    }

    bool drain_ctrl_cq() noexcept {
        if (ctrl_cq == nullptr) { return true; }
        ibv_wc wcs[16];
        const int n = ibv_poll_cq(ctrl_cq, 16, wcs);
        if (n < 0) {
            record_fatal("ibv_poll_cq(ctrl) failed on " + rail_a.dev_name);
            return false;
        }
        for (int i = 0; i < n; ++i) {
            if (wcs[i].status != IBV_WC_SUCCESS) {
                record_fatal("RDMA ctrl WC error on " + rail_a.dev_name + ": " +
                             ibv_wc_status_str(wcs[i].status) + " (vendor_err=" +
                             std::to_string(wcs[i].vendor_err) + ")");
                return false;
            }
            if (wcs[i].wr_id > ctrl_completed_ops) { ctrl_completed_ops = wcs[i].wr_id; }
        }
        return true;
    }

    void destroy_ctrl_qp() noexcept {
        ctrl_ready = false;
        if (ctrl_qp != nullptr) {
            (void)ibv_destroy_qp(ctrl_qp);
            ctrl_qp = nullptr;
        }
        if (ctrl_cq != nullptr) {
            (void)ibv_destroy_cq(ctrl_cq);
            ctrl_cq = nullptr;
        }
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

        // 2B. Create dedicated host-only RDMA control ring QP on Rail A PD/MR.
        ctrl_local_psn =
            (0x654321u ^ (static_cast<std::uint32_t>(config.rank) << 12) ^ 0xA0u) & 0xffffffu;
        ctrl_cq = ibv_create_cq(rail_a.ctx, static_cast<int>(kCtrlCqSize), nullptr, nullptr, 0);
        if (ctrl_cq == nullptr) {
            throw std::runtime_error("ibv_create_cq(ctrl, '" + rail_a.dev_name + "') failed");
        }
        ctrl_qp = create_rc_qp_with_inline(rail_a.pd, ctrl_cq, kCtrlQpMaxSendWr, kQpMaxRecvWr,
                                           ctrl_max_inline);
        if (ctrl_qp == nullptr) {
            throw std::runtime_error("ibv_create_qp(ctrl, '" + rail_a.dev_name + "') failed");
        }
        transition_qp_init(ctrl_qp, rail_a.dev_name + ":ctrl");

        const bool want_rail_b = !config.rail_b_dev.empty();
        if (want_rail_b) {
            init_rail_local(rail_b, config.rail_b_dev, config.gid_index, config.rank, 1u, slab_host,
                            layout.total_bytes, /*required=*/!config.allow_single_rail_fallback);
        } else if (!config.allow_single_rail_fallback) {
            throw std::runtime_error("rail_b_dev is empty and allow_single_rail_fallback=false");
        }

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

        // 4. Exchange RDMA handshake metadata.
        HandshakeMsg local_msg{};
        local_msg.magic                     = kHandshakeMagic;
        local_msg.version                   = kHandshakeVersion;
        local_msg.slab_bytes                = layout.total_bytes;
        local_msg.dual_rail_threshold_bytes = static_cast<std::uint32_t>(
            config.dual_rail_threshold_bytes);
        local_msg.ctrl_qpn                  = ctrl_qp->qp_num;
        local_msg.ctrl_psn                  = ctrl_local_psn;
        local_msg.rail_a                    = pack_wire_info(rail_a, slab_host);
        local_msg.rail_b                    = pack_wire_info(rail_b, slab_host);

        HandshakeMsg remote_msg{};
        if (config.rank == 0) {
            send_all(peer_fd, &local_msg, sizeof(local_msg));
            recv_all(peer_fd, &remote_msg, sizeof(remote_msg));
        } else {
            recv_all(peer_fd, &remote_msg, sizeof(remote_msg));
            send_all(peer_fd, &local_msg, sizeof(local_msg));
        }

        if (remote_msg.magic != kHandshakeMagic || remote_msg.version != kHandshakeVersion) {
            throw std::runtime_error("RDMA handshake magic/version mismatch with peer");
        }
        if (remote_msg.slab_bytes != layout.total_bytes) {
            throw std::runtime_error("RDMA slab_bytes mismatch with peer");
        }
        if (remote_msg.dual_rail_threshold_bytes != local_msg.dual_rail_threshold_bytes) {
            throw std::runtime_error("dual_rail_threshold_bytes mismatch between rank 0 and rank 1");
        }
        if (remote_msg.rail_a.active == 0u) {
            throw std::runtime_error("Peer Rail A is not active");
        }

        dual_rail_active = rail_b.initialized && (remote_msg.rail_b.active != 0u);
        if (!dual_rail_active && !config.allow_single_rail_fallback) {
            throw std::runtime_error("Dual-rail unavailable on peer and fallback is disabled");
        }
        if (rail_b.initialized && !dual_rail_active) {
            std::fprintf(stderr,
                         "[chonkengine::comm] warn: peer Rail B inactive; dropping local Rail B\n");
            destroy_rail(rail_b);
        }

        // 5. Transition QPs INIT -> RTR -> RTS.
        connect_rail_rtr_rts(rail_a, remote_msg.rail_a, config.gid_index);
        connect_qp_rtr_rts(ctrl_qp, rail_a.dev_name + ":ctrl", rail_a.active_mtu, ctrl_local_psn,
                           remote_msg.rail_a, remote_msg.ctrl_qpn, remote_msg.ctrl_psn,
                           config.gid_index);
        ctrl_ready = true;
        if (dual_rail_active) {
            connect_rail_rtr_rts(rail_b, remote_msg.rail_b, config.gid_index);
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
        handle.rank                      = config.rank;
        handle.world_size                = config.world_size;

        // 7. Barrier over TCP so both sides are guaranteed in RTS before proxy starts.
        oob_barrier();

        // 8. Spawn pinned proxy thread and wait until it enters polling loop.
        proxy_thread = std::thread([this]() { proxy_loop(); });
        while (!proxy_ready.load(std::memory_order_acquire)) {
            std::this_thread::yield();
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

        stop_flag.store(true, std::memory_order_release);
        if (proxy_thread.joinable()) { proxy_thread.join(); }

        {
            std::lock_guard lock(peer_close_mu);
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
    }
};

RdmaTransport::RdmaTransport(const TpConfig& config) : impl_(std::make_unique<Impl>()) {
    validate_tp_config(config);
    impl_->config             = config;
    impl_->handle.rank        = config.rank;
    impl_->handle.world_size  = config.world_size;
    impl_->handle.layout      = impl_->layout;
    impl_->handle.dual_rail_threshold_bytes =
        static_cast<std::uint32_t>(config.dual_rail_threshold_bytes);

    if (config.world_size == 1) { return; }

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

bool RdmaTransport::rdma_control_ready() const noexcept {
    return impl_->ctrl_ready && !impl_->fatal_error.load(std::memory_order_acquire);
}

std::uint64_t RdmaTransport::rdma_control_tx_seq() const noexcept {
    return impl_->ctrl_tx_seq.load(std::memory_order_acquire);
}

std::uint64_t RdmaTransport::rdma_control_rx_seq() const noexcept {
    return impl_->ctrl_rx_seq.load(std::memory_order_acquire);
}

std::uint64_t RdmaTransport::send_rdma_control(std::uint32_t cmd,
                                               const void* payload,
                                               std::size_t bytes) {
    if (impl_->config.world_size <= 1 || !impl_->ctrl_ready || impl_->ctrl_qp == nullptr) {
        throw std::logic_error("RdmaTransport::send_rdma_control requires active TP=2 ctrl QP");
    }
    if (impl_->fatal_error.load(std::memory_order_acquire)) {
        throw std::runtime_error("RdmaTransport::send_rdma_control: transport in fatal state");
    }
    if (bytes > kCtrlMaxPayloadBytes) {
        throw std::invalid_argument("RdmaTransport::send_rdma_control: payload " +
                                    std::to_string(bytes) + " exceeds kCtrlMaxPayloadBytes (" +
                                    std::to_string(kCtrlMaxPayloadBytes) + ")");
    }
    if (bytes > 0 && payload == nullptr) {
        throw std::invalid_argument("RdmaTransport::send_rdma_control: null payload");
    }

    while ((impl_->ctrl_posted_ops - impl_->ctrl_completed_ops) >= kCtrlMaxInflight) {
        if (!impl_->drain_ctrl_cq()) {
            throw std::runtime_error("RdmaTransport::send_rdma_control: ctrl CQ error");
        }
        if (impl_->stop_flag.load(std::memory_order_acquire)) {
            throw std::runtime_error("RdmaTransport::send_rdma_control: transport stopped");
        }
    }

    const std::uint64_t seq      = impl_->ctrl_tx_seq.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
    const std::uint32_t slot_idx = rdma_ctrl_index(seq);
    const std::size_t tx_off     = impl_->layout.ctrl_tx_offset_for(slot_idx);
    const std::size_t rx_off     = impl_->layout.ctrl_rx_offset_for(slot_idx);
    const std::size_t tail_off   = rdma_ctrl_tail_offset(bytes);
    const std::size_t wire_bytes = rdma_ctrl_wire_bytes(bytes);

    auto* slot_ptr = static_cast<std::uint8_t*>(impl_->slab_host) + tx_off;
    auto* hdr      = reinterpret_cast<RdmaCtrlSlotHdr*>(slot_ptr);
    hdr->cmd           = cmd;
    hdr->payload_bytes = static_cast<std::uint32_t>(bytes);
    hdr->ctrl_seq      = seq;
    if (bytes > 0) {
        std::memcpy(slot_ptr + kCtrlHeaderBytes, payload, bytes);
    }
    const std::size_t payload_end = kCtrlHeaderBytes + bytes;
    if (tail_off > payload_end) {
        std::memset(slot_ptr + payload_end, 0, tail_off - payload_end);
    }
    *reinterpret_cast<std::uint64_t*>(slot_ptr + tail_off) = seq;

    const std::uint64_t next_op = impl_->ctrl_posted_ops + 1ull;
    const bool signal_this      = ((next_op % kCtrlSigInterval) == 0ull);

    ibv_sge sge{};
    sge.addr   = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(slot_ptr));
    sge.length = static_cast<std::uint32_t>(wire_bytes);
    sge.lkey   = impl_->rail_a.mr->lkey;

    ibv_send_wr wr{};
    wr.wr_id               = next_op;
    wr.next                = nullptr;
    wr.sg_list             = &sge;
    wr.num_sge             = 1;
    wr.opcode              = IBV_WR_RDMA_WRITE;
    wr.send_flags          = (wire_bytes <= impl_->ctrl_max_inline ? IBV_SEND_INLINE : 0u) |
                             (signal_this ? IBV_SEND_SIGNALED : 0u);
    wr.wr.rdma.remote_addr = impl_->rail_a.remote_slab_addr + rx_off;
    wr.wr.rdma.rkey        = impl_->rail_a.remote_rkey;

    ibv_send_wr* bad_wr = nullptr;
    const int rc        = ibv_post_send(impl_->ctrl_qp, &wr, &bad_wr);
    if (rc != 0) {
        impl_->record_fatal("ibv_post_send(ctrl) failed on " + impl_->rail_a.dev_name + ": " +
                            std::strerror(rc));
        throw std::runtime_error("RdmaTransport::send_rdma_control: ibv_post_send failed");
    }
    impl_->ctrl_posted_ops = next_op;
    if (impl_->ctrl_posted_ops > impl_->ctrl_completed_ops && (next_op & 3ull) == 0ull) {
        (void)impl_->drain_ctrl_cq();
    }
    return seq;
}

bool RdmaTransport::try_recv_rdma_control(std::uint32_t& cmd_out,
                                          void* payload_out,
                                          std::size_t max_bytes,
                                          std::size_t& bytes_out,
                                          std::uint64_t spin_us) {
    if (impl_->config.world_size <= 1 || !impl_->ctrl_ready || impl_->slab_host == nullptr) {
        throw std::logic_error("RdmaTransport::try_recv_rdma_control requires active TP=2 ctrl QP");
    }
    const std::uint64_t next_seq = impl_->ctrl_rx_seq.load(std::memory_order_relaxed) + 1ull;
    const std::uint32_t slot_idx = rdma_ctrl_index(next_seq);
    const auto* slot_ptr = static_cast<const std::uint8_t*>(impl_->slab_host) +
                           impl_->layout.ctrl_rx_offset_for(slot_idx);
    const auto* hdr = reinterpret_cast<const RdmaCtrlSlotHdr*>(slot_ptr);

    if (__atomic_load_n(&hdr->ctrl_seq, __ATOMIC_ACQUIRE) != next_seq) {
        if (spin_us == 0) { return false; }
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
        std::uint32_t spins = 0;
        while (__atomic_load_n(&hdr->ctrl_seq, __ATOMIC_ACQUIRE) != next_seq) {
            if ((++spins & 63u) == 0u) {
                if (impl_->stop_flag.load(std::memory_order_acquire) ||
                    impl_->fatal_error.load(std::memory_order_acquire)) {
                    throw std::runtime_error("RdmaTransport::try_recv_rdma_control: aborted");
                }
                if (std::chrono::steady_clock::now() >= deadline) { return false; }
            }
        }
    }

    const std::uint32_t cmd = __atomic_load_n(&hdr->cmd, __ATOMIC_RELAXED);
    const std::uint32_t len = __atomic_load_n(&hdr->payload_bytes, __ATOMIC_RELAXED);
    if (len > kCtrlMaxPayloadBytes) {
        impl_->record_fatal("RDMA ctrl header corrupted: payload_bytes=" + std::to_string(len));
        throw std::runtime_error("RdmaTransport::try_recv_rdma_control: invalid payload_bytes");
    }
    const auto* tail_ptr = reinterpret_cast<const std::uint64_t*>(
        slot_ptr + rdma_ctrl_tail_offset(len));
    std::uint32_t tail_spins = 0;
    while (__atomic_load_n(tail_ptr, __ATOMIC_ACQUIRE) != next_seq) {
        if ((++tail_spins & 63u) == 0u) {
            if (impl_->stop_flag.load(std::memory_order_acquire) ||
                impl_->fatal_error.load(std::memory_order_acquire)) {
                throw std::runtime_error("RdmaTransport::try_recv_rdma_control: aborted waiting tail");
            }
        }
    }
    if (len > max_bytes) {
        throw std::length_error("RdmaTransport::try_recv_rdma_control: buffer too small (" +
                                std::to_string(max_bytes) + " < " + std::to_string(len) + ")");
    }
    if (len > 0) {
        if (payload_out == nullptr) {
            throw std::invalid_argument("RdmaTransport::try_recv_rdma_control: null payload_out");
        }
        std::memcpy(payload_out, slot_ptr + kCtrlHeaderBytes, len);
    }
    cmd_out   = cmd;
    bytes_out = len;
    impl_->ctrl_rx_seq.store(next_seq, std::memory_order_release);
    return true;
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

void RdmaTransport::barrier() { impl_->oob_barrier(); }

bool RdmaTransport::poll_worker_stop() {
    std::lock_guard lock(impl_->peer_close_mu);
    return impl_->idle_heartbeat.poll(impl_->checked_peer());
}

bool RdmaTransport::tick_idle_heartbeat() {
    std::lock_guard lock(impl_->peer_close_mu);
    return impl_->idle_heartbeat.tick(impl_->checked_peer(), IdleHeartbeat::Clock::now());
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
            if (impl_->idle_heartbeat.poll(impl_->checked_peer(), IdleHeartbeat::Await::ShutdownAck)) {
                return;
            }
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
