// CPU-only unit tests for chonkengine::comm (no GPU or RDMA hardware required).
// Tests TpConfig defaults & validation, ring/slot/slab layout math, dual-rail byte-split
// alignment invariants, TopKPair merge oracle, and world_size == 1 RdmaTransport lifecycle.

#include "comm/comm_protocol.h"
#include "comm/gid_select.h"
#include "comm/idle_heartbeat.h"
#include "comm/rank_control.h"
#include "comm/rdma_transport.h"
#include "comm/tp_config.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>
#include <sys/socket.h>
#include <unistd.h>

namespace {

using namespace chonkengine::comm;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

template <typename Fn>
void require_throws(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    std::cerr << "FAIL (expected exception): " << msg << "\n";
    std::exit(1);
}

void test_idle_heartbeat() {
    int pair[2];
    require(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "heartbeat socket pair");
    const auto now = IdleHeartbeat::Clock::now();
    IdleHeartbeat heartbeat;
    auto read_ping = [&] {
        std::uint64_t frame_length = 1;
        require(::recv(pair[1], &frame_length, sizeof(frame_length), MSG_DONTWAIT) ==
                    sizeof(frame_length) && frame_length == 0, "empty heartbeat frame");
    };
    heartbeat.tick(pair[0], now);
    read_ping();
    heartbeat.tick(pair[0], now + IdleHeartbeat::interval);
    char extra;
    require(::recv(pair[1], &extra, 1, MSG_DONTWAIT) < 0 && errno == EAGAIN,
            "only one ping outstanding");
    IdleHeartbeat::reply(pair[1]);
    // Busy inference can postpone the next tick indefinitely. Consume the queued ACK first.
    const auto after_work = now + std::chrono::hours(1);
    heartbeat.tick(pair[0], after_work);
    read_ping();
    require_throws([&] { heartbeat.tick(pair[0], after_work + IdleHeartbeat::timeout); },
                   "unresponsive rank 1");
    ::close(pair[1]);
    require_throws([&] { heartbeat.tick(pair[0], after_work); }, "rank 1 disconnected");
    ::close(pair[0]);
}

void test_worker_stop() {
    const auto now = IdleHeartbeat::Clock::now();
    for (bool busy : {false, true}) {
        for (bool pending : {false, true}) {
            int pair[2];
            require(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "stop socketpair");
            IdleHeartbeat heartbeat;
            require(!heartbeat.poll(pair[0]), "no early shutdown");
            if (pending) {
                require(!heartbeat.tick(pair[0], now), "first ping");
                std::uint64_t length = 1;
                require(::recv(pair[1], &length, sizeof(length), 0) == sizeof(length) && !length,
                        "expected ping frame");
                IdleHeartbeat::reply(pair[1]);
            }
            IdleHeartbeat::request_stop(pair[1]);
            const auto deadline = now + IdleHeartbeat::timeout;
            require(busy ? heartbeat.poll(pair[0]) : heartbeat.tick(pair[0], deadline),
                    "worker stop lost behind acknowledgement");
            char extra;
            require(::recv(pair[1], &extra, 1, MSG_DONTWAIT) < 0 && errno == EAGAIN,
                    "ping sent after stop");
            IdleHeartbeat::reply(pair[1]);
            require_throws([&] { heartbeat.poll(pair[0]); }, "unexpected acknowledgement");
            ::close(pair[1]);
            require_throws([&] { heartbeat.poll(pair[0]); }, "peer left during work");
            ::close(pair[0]);
        }
    }
}

void test_shutdown_ack() {
    constexpr auto drained = IdleHeartbeat::Await::ShutdownAck;
    for (bool stop_first : {false, true}) {
        int pair[2];
        require(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "shutdown socketpair");
        IdleHeartbeat heartbeat;
        require(!heartbeat.tick(pair[0], IdleHeartbeat::Clock::now()), "first ping");
        std::uint64_t frame = 1;
        require(::recv(pair[1], &frame, sizeof(frame), 0) == sizeof(frame) && !frame,
                "expected ping before shutdown");
        if (stop_first) IdleHeartbeat::request_stop(pair[1]);
        IdleHeartbeat::reply(pair[1]);
        if (!stop_first) IdleHeartbeat::request_stop(pair[1]);
        require(!heartbeat.poll(pair[0], drained), "neither ACK nor stop confirms shutdown");
        IdleHeartbeat::acknowledge_shutdown(pair[1]);
        require(heartbeat.poll(pair[0], drained), "complete shutdown after in-flight control");
        ::close(pair[1]);
        require_throws([&] { heartbeat.poll(pair[0], drained); }, "unconfirmed shutdown");
        ::close(pair[0]);
    }

    int pair[2];
    require(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "invalid shutdown socketpair");
    IdleHeartbeat heartbeat;
    IdleHeartbeat::acknowledge_shutdown(pair[1]);
    require_throws([&] { heartbeat.poll(pair[0]); }, "unsolicited shutdown acknowledgement");
    ::close(pair[1]);
    ::close(pair[0]);
}

void test_stalled_peer() {
    int pair[2];
    require(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "stalled peer socketpair");
    StalledPeer peer;
    IdleHeartbeat::request_stop(pair[1]);
    require(!peer.disconnected(pair[0], 1), "pending control is not a disconnect");
    require(!peer.disconnected(pair[0], 2), "slow live peer is still healthy");
    ::close(pair[1]);
    require(!peer.disconnected(pair[0], 3), "late stall report at shutdown");
    require(!peer.disconnected(pair[0], 3), "stale stall report at shutdown");
    require(peer.disconnected(pair[0], 4), "new stall after peer disconnect");
    IdleHeartbeat heartbeat;
    require(heartbeat.poll(pair[0]), "disconnect check must not consume control bytes");
    ::close(pair[0]);
}

void test_tp_config_defaults_and_validation() {
    TpConfig cfg{};
    require(cfg.rank == 0, "default rank == 0");
    require(cfg.world_size == 1, "default world_size == 1");
    require(cfg.master_addr == "192.168.100.10", "default master_addr");
    require(cfg.master_port == 29550, "default master_port");
    require(cfg.rail_a_dev == "rocep1s0f0", "default rail_a_dev");
    require(cfg.rail_b_dev == "roceP2p1s0f0", "default rail_b_dev");
    require(cfg.gid_index == kAutoGidIndex, "default gid_index is auto (-1)");
    require(cfg.proxy_cpu == 5, "default proxy_cpu");
    require(cfg.dual_rail_threshold_bytes == 16384, "default dual_rail_threshold_bytes");
    require(cfg.allow_single_rail_fallback == true, "default allow_single_rail_fallback");
    require(!cfg.is_distributed(), "world_size=1 not distributed");
    require(cfg.peer_rank() == 0, "world_size=1 peer_rank == 0");
    validate_tp_config(cfg);

    TpConfig tp2 = cfg;
    tp2.world_size = 2;
    tp2.rank       = 0;
    require(tp2.is_distributed(), "world_size=2 is distributed");
    require(tp2.peer_rank() == 1, "rank 0 peer is 1");
    validate_tp_config(tp2);

    tp2.rank = 1;
    require(tp2.peer_rank() == 0, "rank 1 peer is 0");
    validate_tp_config(tp2);

    require_throws([&] { TpConfig bad = cfg; bad.world_size = 0; validate_tp_config(bad); },
                   "world_size == 0 rejected");
    require_throws([&] { TpConfig bad = cfg; bad.world_size = 4; validate_tp_config(bad); },
                   "world_size == 4 rejected");
    require_throws([&] { TpConfig bad = cfg; bad.rank = 1; validate_tp_config(bad); },
                   "rank >= world_size rejected");
    require_throws([&] { TpConfig bad = tp2; bad.rank = -1; validate_tp_config(bad); },
                   "negative rank rejected");
    require_throws([&] { TpConfig bad = tp2; bad.master_addr.clear(); validate_tp_config(bad); },
                   "empty master_addr rejected");
    require_throws([&] { TpConfig bad = tp2; bad.master_port = 0; validate_tp_config(bad); },
                   "port 0 rejected");
    require_throws([&] { TpConfig bad = tp2; bad.master_port = 70000; validate_tp_config(bad); },
                   "port > 65535 rejected");
    require_throws([&] { TpConfig bad = tp2; bad.rail_a_dev.clear(); validate_tp_config(bad); },
                   "empty rail_a_dev rejected");
    {
        TpConfig ok = tp2;
        ok.gid_index = kAutoGidIndex;
        validate_tp_config(ok);
        ok.gid_index = 0;
        validate_tp_config(ok);
        ok.gid_index = 5;
        validate_tp_config(ok);
        ok.gid_index = kMaxGidIndex;
        validate_tp_config(ok);
    }

    require_throws([&] { TpConfig bad = tp2; bad.gid_index = -2; validate_tp_config(bad); },
                   "gid_index < -1 rejected");
    require_throws([&] { TpConfig bad = tp2; bad.gid_index = 256; validate_tp_config(bad); },
                   "gid_index > 255 rejected");
    require(parse_gid_index("auto") == kAutoGidIndex, "parse auto");
    require(parse_gid_index("AUTO") == kAutoGidIndex, "parse AUTO");
    require(parse_gid_index("0") == 0, "parse 0");
    require(parse_gid_index("5") == 5, "parse 5");
    require(parse_gid_index("255") == 255, "parse 255");
    require_throws([] { (void)parse_gid_index(""); }, "empty gid rejected");
    require_throws([] { (void)parse_gid_index("-1"); }, "negative -1 string gid rejected");
    require_throws([] { (void)parse_gid_index("256"); }, "gid 256 string rejected");
    require_throws([] { (void)parse_gid_index("3x"); }, "trailing junk gid rejected");
    require_throws([] { (void)parse_gid_index("abc"); }, "non-numeric gid rejected");
    require_throws(
        [&] { TpConfig bad = tp2; bad.dual_rail_threshold_bytes = -1; validate_tp_config(bad); },
        "negative threshold rejected");

    require(parse_dual_rail_threshold_bytes("0") == 0, "parse threshold 0");
    require(parse_dual_rail_threshold_bytes("16384") == 16384, "parse threshold 16384");
    require(parse_dual_rail_threshold_bytes("32768") == 32768, "parse threshold 32768");
    require(parse_dual_rail_threshold_bytes("65536") == 65536, "parse threshold 65536");
    require_throws([] { (void)parse_dual_rail_threshold_bytes(""); }, "empty threshold rejected");
    require_throws([] { (void)parse_dual_rail_threshold_bytes("-1"); }, "neg threshold rejected");
    require_throws([] { (void)parse_dual_rail_threshold_bytes("32k"); }, "suffix threshold rejected");
    require_throws([] { (void)parse_dual_rail_threshold_bytes("abc"); }, "alpha threshold rejected");
    {
        ::unsetenv("CHONKENGINE_DUAL_RAIL_THRESHOLD");
        require(resolve_dual_rail_threshold_bytes(24576) == 24576, "unset env keeps configured");
        ::setenv("CHONKENGINE_DUAL_RAIL_THRESHOLD", "32768", 1);
        require(resolve_dual_rail_threshold_bytes(16384) == 32768, "env overrides threshold");
        ::setenv("CHONKENGINE_DUAL_RAIL_THRESHOLD", "bad", 1);
        require_throws([] { (void)resolve_dual_rail_threshold_bytes(16384); },
                       "invalid env threshold rejected");
        ::unsetenv("CHONKENGINE_DUAL_RAIL_THRESHOLD");
    }

    std::cout << "  tp_config defaults & validation ok\n";
}

void test_rocev2_gid_selection() {
    auto ipv6_ll = [](std::uint8_t tail) {
        std::array<std::uint8_t, 16> raw{};
        raw[0]  = 0xfe;
        raw[1]  = 0x80;
        raw[15] = tail;
        return raw;
    };
    auto ipv4 = [](std::uint8_t a, std::uint8_t b, std::uint8_t c, std::uint8_t d) {
        std::array<std::uint8_t, 16> raw{};
        raw[10] = 0xff;
        raw[11] = 0xff;
        raw[12] = a;
        raw[13] = b;
        raw[14] = c;
        raw[15] = d;
        return raw;
    };

    require(format_gid(ipv4(192, 168, 100, 10)) == "::ffff:192.168.100.10", "format IPv4 GID");
    require(format_gid(ipv6_ll(1)) == "fe80:0000:0000:0000:0000:0000:0000:0001", "format IPv6 GID");

    // Standard DGX Spark port 0 layout: RoCEv2 IPv4 at idx 3.
    {
        const std::vector<GidEntry> tbl = {
            {0, ipv6_ll(1), GidType::Other},
            {1, ipv6_ll(1), GidType::RoceV2},
            {2, ipv4(192, 168, 100, 10), GidType::Other},
            {3, ipv4(192, 168, 100, 10), GidType::RoceV2},
        };
        require(select_rocev2_gid_index(tbl) == 3, "DGX Spark layout picks idx 3");
    }

    // Dell Pro Max GB10 port 1 layout: extra IPv6 entries push RoCEv2 IPv4 to idx 5.
    {
        const std::vector<GidEntry> tbl = {
            {0, ipv6_ll(1), GidType::Other},
            {1, ipv6_ll(1), GidType::RoceV2},
            {2, ipv6_ll(2), GidType::Other},
            {3, ipv6_ll(2), GidType::RoceV2},
            {4, ipv4(192, 168, 200, 10), GidType::Other},
            {5, ipv4(192, 168, 200, 10), GidType::RoceV2},
        };
        require(select_rocev2_gid_index(tbl) == 5, "port-1 layout skips IPv6 at idx 3 and picks idx 5");
    }

    // Skip loopback (127.x) and prefer non-link-local IPv4 over 169.254.x.x.
    {
        const std::vector<GidEntry> tbl = {
            {1, ipv4(127, 0, 0, 1), GidType::RoceV2},
            {2, ipv4(169, 254, 1, 2), GidType::RoceV2},
            {4, ipv4(10, 0, 0, 2), GidType::RoceV2},
        };
        require(select_rocev2_gid_index(tbl) == 4, "prefers non-LL IPv4 over loopback and 169.254");
    }

    // Allow 169.254.x.x link-local IPv4 over pure IPv6 when no routed IPv4 exists.
    {
        const std::vector<GidEntry> tbl = {
            {1, ipv6_ll(1), GidType::RoceV2},
            {3, ipv4(169, 254, 1, 2), GidType::RoceV2},
        };
        require(select_rocev2_gid_index(tbl) == 3, "prefers 169.254 IPv4 over IPv6");
    }

    // Pure-IPv6 RoCEv2 fallback (and loopback IPv4 must NOT win the IPv6 fallback).
    {
        const std::vector<GidEntry> tbl = {
            {0, ipv6_ll(1), GidType::Other},
            {1, ipv4(127, 0, 0, 1), GidType::RoceV2},
            {2, ipv6_ll(1), GidType::RoceV2},
        };
        require(select_rocev2_gid_index(tbl) == 2,
                "skips loopback IPv4 and falls back to IPv6 RoCEv2");
    }

    // Only RoCEv1 / zero entries -> -1.
    {
        const std::vector<GidEntry> tbl = {
            {0, std::array<std::uint8_t, 16>{}, GidType::RoceV2},
            {2, ipv4(192, 168, 100, 10), GidType::Other},
        };
        require(select_rocev2_gid_index(tbl) == -1, "rejects table with no usable RoCEv2 GID");
    }

    // Unknown GID types (unreadable metadata) are rejected rather than guessing RoCEv1 vs RoCEv2.
    {
        const std::vector<GidEntry> tbl = {
            {0, ipv6_ll(1), GidType::Unknown},
            {1, ipv6_ll(1), GidType::Unknown},
            {4, ipv4(192, 168, 200, 10), GidType::Unknown},
            {5, ipv4(192, 168, 200, 10), GidType::Unknown},
        };
        require(select_rocev2_gid_index(tbl) == -1, "unknown gid_type never guesses");
    }

    // Address-family compatibility check for peer handshake validation.
    require(gid_family_compatible(ipv4(192, 168, 100, 10), ipv4(192, 168, 100, 11)),
            "IPv4 <-> IPv4 compatible");
    require(gid_family_compatible(ipv6_ll(1), ipv6_ll(2)), "IPv6 <-> IPv6 compatible");
    require(!gid_family_compatible(ipv4(192, 168, 100, 10), ipv6_ll(1)),
            "IPv4 <-> IPv6 incompatible");

    std::cout << "  rocev2 gid auto-selection ok\n";
}

void test_large_slot_bounds() {
    check_large_slot_bytes(0);
    check_large_slot_bytes(kSmallSlotBytes);
    check_large_slot_bytes(kLargeSlotBytes);
    require_throws([] { check_large_slot_bytes(kLargeSlotBytes + 1); },
                   "1 byte past kLargeSlotBytes rejected");
    require_throws(
        [] { check_large_slot_bytes(collective_bytes(kLargeSlotBytes / 2 + 1, 2)); },
        "BF16 element count past kLargeSlotBytes rejected");
    std::cout << "  large RDMA slot bounds check ok\n";
}

void test_ring_slot_and_slab_math() {
    static_assert(kSmallSlots == 128);
    static_assert(kSmallSlotBytes == 1024ULL * 1024ULL);
    static_assert(kLargeArSlots == 2);
    static_assert(kLargeSlots == 3);
    static_assert(kLargeSlotBytes == 32ULL * 1024ULL * 1024ULL);
    static_assert(kDsaPrefillExchangeSlot == 130u);
    static_assert(kDsaPrefillSlotBytes == 16ULL * 1024ULL * 1024ULL);
    static_assert(kTotalSlots == 131);
    static_assert(kRingSize == 256);
    static_assert(kRingMask == 255);
    static_assert(sizeof(RingCmd) == 64);
    static_assert(offsetof(RingCmd, seq) == 0);
    static_assert(offsetof(RingCmd, slot) == 8);
    static_assert(offsetof(RingCmd, bytes) == 12);
    static_assert(offsetof(RingCmd, flags) == 16);
    static_assert(offsetof(RingCmd, byte_offset) == 20);
    static_assert(offsetof(RingCmd, trailer_slot) == 24);
    static_assert(offsetof(RingCmd, pad0) == 28);
    static_assert(offsetof(RingCmd, trailer_tag) == 32);
    static_assert(offsetof(RingCmd, pad) == 40);
    static_assert(kRingFlagDualRail == (1u << 0));
    static_assert(kRingFlagSubStripe == (1u << 1));
    static_assert((kRingFlagDualRail & kRingFlagSubStripe) == 0u);
    static_assert(sizeof(SlotTrailer) == 64);
    static_assert(sizeof(DeviceSeqState) == 192);
    static_assert(offsetof(DeviceSeqState, ar_seq) == 0);
    static_assert(offsetof(DeviceSeqState, wait_epoch) == 64);
    static_assert(offsetof(DeviceSeqState, abort) == 72);
    static_assert(offsetof(DeviceSeqState, wait_ns_accum) == 128);
    static_assert(offsetof(DeviceSeqState, wait_misses_accum) == 136);
    static_assert(sizeof(TrailerTrapDiag) == 64);
    static_assert(kTrailerTrapDiagOffset == 320);
    static_assert(kSmallRxSlotStride == 1187840ULL);
    static_assert(kSmallRxDualATrailerOff == 1183744ULL);
    static_assert(kFp8WireRowBytes == 3264u && (kFp8WireRowBytes % 64u) == 0u);
    static_assert(sizeof(TopKPair) == 8);
    static_assert(sizeof(TopKRowStats) == 8);
    static_assert(verify_rdma_slot_map_disjoint());

    // Packed trailer tag round-trip & mismatch detection (including 32 MiB large slot & T=4 DSA).
    {
        const std::uint64_t t_single = make_trailer_tag(42ull, 7680u, false);
        const std::uint64_t t_dual   = make_trailer_tag(42ull, 10240u, true);
        require(trailer_tag_seq(t_single) == 42ull, "trailer_tag_seq single");
        require(trailer_tag_bytes(t_single) == 7680u, "trailer_tag_bytes single");
        require(!trailer_tag_dual_rail(t_single), "trailer_tag_dual_rail single");
        require(trailer_tag_seq(t_dual) == 42ull, "trailer_tag_seq dual");
        require(trailer_tag_bytes(t_dual) == 10240u, "trailer_tag_bytes dual");
        require(trailer_tag_dual_rail(t_dual), "trailer_tag_dual_rail dual");
        require(t_single != t_dual, "same seq with mismatched bytes/rail yields distinct tags");
        require(trailer_tag_seq(t_single) == trailer_tag_seq(t_dual),
                "mismatched tags share seq for immediate mismatch trap");

        const std::uint64_t max_seq = kTrailerSeqMask;
        const std::uint64_t t_max   = make_trailer_tag(max_seq, static_cast<std::uint32_t>(kLargeSlotBytes), true);
        require(trailer_tag_seq(t_max) == max_seq, "trailer_tag max seq");
        require(trailer_tag_bytes(t_max) == kLargeSlotBytes, "trailer_tag max 32 MiB bytes");
        require(trailer_tag_dual_rail(t_max), "trailer_tag max dual");

        // Wrapped 37-bit seq == 0 must stay non-zero (bytes >= 1) so untouched 0-init slots never alias.
        const std::uint64_t t_wrap = make_trailer_tag(1ull << (64u - kTrailerSeqShift), 16u, false);
        require(t_wrap != 0ull, "wrapped trailer tag remains non-zero");
        require(trailer_tag_seq(t_wrap) == 0ull, "wrapped trailer seq field");
        require(trailer_tag_bytes(t_wrap) == 16u, "wrapped trailer bytes preserved");
    }

    // Ring wraparound checks.
    require(ring_index(0) == 0, "ring_index(0)");
    require(ring_index(1) == 1, "ring_index(1)");
    require(ring_index(255) == 255, "ring_index(255)");
    require(ring_index(256) == 0, "ring_index(256) wraps");
    require(ring_index(257) == 1, "ring_index(257) wraps");
    require(ring_index((1ULL << 40) + 173ULL) == 173u, "ring_index high seq");

    // Slot validity and capacity: 0..127 = 1 MiB, 128..129 = 32 MiB, 130 = 16 MiB.
    for (std::uint32_t s = 0; s < kSmallSlots; ++s) {
        require(is_valid_slot(s), "small slot valid");
        require(slot_capacity(s) == kSmallSlotBytes, "small slot capacity 1 MiB");
    }
    for (std::uint32_t s = kSmallSlots; s < kSmallSlots + kLargeArSlots; ++s) {
        require(is_valid_slot(s), "large AR slot valid");
        require(slot_capacity(s) == kLargeSlotBytes, "large AR slot capacity 32 MiB");
    }
    require(is_valid_slot(kDsaPrefillExchangeSlot), "slot 130 valid");
    require(slot_capacity(kDsaPrefillExchangeSlot) == kDsaPrefillSlotBytes,
            "slot 130 capacity 16 MiB");
    require(!is_valid_slot(kTotalSlots), "kTotalSlots out of range");
    require(!is_valid_slot(9999u), "9999 out of range");

    // Slab layout alignment & non-overlap invariants.
    const SlabLayout l = make_slab_layout();
    require(l.tx_small_offset % kPageAlign == 0, "tx_small page-aligned");
    require(l.rx_small_offset % kPageAlign == 0, "rx_small page-aligned");
    require(l.tx_large_offset % kPageAlign == 0, "tx_large page-aligned");
    require(l.rx_large_offset % kPageAlign == 0, "rx_large page-aligned");
    require(l.ring_offset % kPageAlign == 0, "ring page-aligned");
    require(l.trailer_a_offset % kPageAlign == 0, "trailer_a page-aligned");
    require(l.trailer_b_offset % kPageAlign == 0, "trailer_b page-aligned");
    require(l.seq_state_offset % kPageAlign == 0, "seq_state page-aligned");
    require(l.total_bytes % kPageAlign == 0, "total_bytes page-aligned");

    // Verify monotonically ordered, non-overlapping regions.
    require(l.tx_small_offset + kSmallSlots * kSmallSlotBytes == l.rx_small_offset,
            "tx_small -> rx_small contiguous");
    require(l.rx_small_offset + kSmallSlots * kSmallRxSlotStride == l.tx_large_offset,
            "rx_small -> tx_large contiguous");
    require(l.tx_large_offset + kLargeBankBytes == l.rx_large_offset,
            "tx_large -> rx_large contiguous");
    require(l.rx_large_offset + kLargeBankBytes <= l.ring_offset,
            "rx_large before ring");
    require(l.ring_offset + kRingSize * sizeof(RingCmd) <= l.trailer_a_offset,
            "ring before trailer_a");
    require(l.trailer_a_offset + kTotalSlots * sizeof(SlotTrailer) <= l.trailer_b_offset,
            "trailer_a before trailer_b");
    require(l.trailer_b_offset + kTotalSlots * sizeof(SlotTrailer) <= l.seq_state_offset,
            "trailer_b before seq_state");
    require(l.seq_state_offset + sizeof(DeviceSeqState) <= l.total_bytes,
            "seq_state inside total_bytes");

    // Verify per-slot offset functions & strict pairwise non-overlap across slots 128, 129, 130.
    for (std::uint32_t s = 0; s < kTotalSlots; ++s) {
        const std::size_t tx = l.tx_offset(s);
        const std::size_t rx = l.rx_offset(s);
        const std::size_t ta = l.trailer_a_offset_for(s);
        const std::size_t tb = l.trailer_b_offset_for(s);
        require(tx % kPageAlign == 0, "slot tx offset page-aligned");
        require(rx % kPageAlign == 0, "slot rx offset page-aligned");
        require(tx + slot_capacity(s) <= l.ring_offset, "slot tx in payload region");
        require(rx + slot_capacity(s) <= l.ring_offset, "slot rx in payload region");
        if (s < kSmallSlots) {
            require(rx + kSmallSlotBytes + sizeof(std::uint64_t) <=
                        rx + kSmallSlotBytes + kSmallRxGuardBytes,
                    "small slot guard page B holds inline trailer");
            require(rx + kSmallRxDualATrailerOff + sizeof(std::uint64_t) <=
                        l.rx_small_offset + static_cast<std::size_t>(s + 1u) * kSmallRxSlotStride,
                    "small slot guard page A holds dual-rail Rail A inline trailer");
            require((rx + kSmallRxDualATrailerOff) % kPageAlign == 0,
                    "guard page A is page-aligned");
        }
        require(tx != rx, "slot tx != rx");
        require(ta % kCacheLineBytes == 0, "trailer_a cache-line aligned");
        require(tb % kCacheLineBytes == 0, "trailer_b cache-line aligned");
        require(ta != tb, "trailer_a != trailer_b");
        require(tb + sizeof(SlotTrailer) <= l.seq_state_offset, "trailer_b in range");
    }
    require(l.tx_offset(128u) + slot_capacity(128u) == l.tx_offset(129u), "128 -> 129 tx contiguous");
    require(l.tx_offset(129u) + slot_capacity(129u) == l.tx_offset(130u), "129 -> 130 tx contiguous");
    require(l.tx_offset(130u) + slot_capacity(130u) == l.rx_large_offset, "130 tx ends at rx_large");
    require(l.rx_offset(128u) + slot_capacity(128u) == l.rx_offset(129u), "128 -> 129 rx contiguous");
    require(l.rx_offset(129u) + slot_capacity(129u) == l.rx_offset(130u), "129 -> 130 rx contiguous");
    require(l.rx_offset(130u) + slot_capacity(130u) <= l.ring_offset, "130 rx ends before ring");

    std::cout << "  ring, slot & slab layout math ok (total_bytes=" << l.total_bytes << ")\n";
}

void test_dual_rail_split_alignment() {
    constexpr std::uint32_t kThresh = 8192;

    // Single-rail active -> never splits.
    for (std::uint32_t bytes : {64u, 4096u, 8192u, 16384u, 65536u, 8388608u}) {
        const DualRailSplit s = compute_dual_rail_split(bytes, kThresh, /*dual_rail_active=*/false);
        require(!s.use_dual_rail, "inactive rail_b never splits");
        require(s.rail_a_bytes == bytes && s.rail_b_bytes == 0 && s.rail_b_offset == bytes,
                "single-rail sends all bytes on rail A");
    }

    // Dual-rail active, at or below threshold -> single rail.
    for (std::uint32_t bytes : {2u, 64u, 4096u, 8190u, 8192u}) {
        const DualRailSplit s = compute_dual_rail_split(bytes, kThresh, /*dual_rail_active=*/true);
        require(!s.use_dual_rail, "bytes <= threshold uses single rail");
        require(s.rail_a_bytes == bytes && s.rail_b_bytes == 0, "below threshold all on rail A");
    }

    // Dual-rail active, above threshold -> 16B-aligned balanced split covering all bytes.
    const std::vector<std::uint32_t> large_sizes = {
        8194u,   8208u,   12288u,  16384u,  16386u,  32768u,   65536u,
        131072u, 262144u, 524288u, 786432u, 1048576u, 2097152u, 8388608u, 16777216u};
    for (std::uint32_t bytes : large_sizes) {
        const DualRailSplit s = compute_dual_rail_split(bytes, kThresh, /*dual_rail_active=*/true);
        require(s.use_dual_rail, "bytes > threshold uses dual rail");
        require(s.rail_a_bytes > 0 && s.rail_b_bytes > 0, "both rails non-zero");
        require(s.rail_b_offset == s.rail_a_bytes, "rail_b starts right after rail_a");
        require(s.rail_a_bytes + s.rail_b_bytes == bytes, "split sums to exact bytes");
        require((s.rail_b_offset % kDualRailSplitAlign) == 0u, "rail_b_offset 16B-aligned");
        const int diff = std::abs(static_cast<int>(s.rail_a_bytes) -
                                  static_cast<int>(s.rail_b_bytes));
        require(diff <= static_cast<int>(kDualRailSplitAlign * 2u), "split balanced within 32B");
    }

    // Edge case: threshold == 0 with tiny payloads must never emit 0-byte Rail B write.
    for (std::uint32_t bytes = 1u; bytes <= 16u; ++bytes) {
        const DualRailSplit s = compute_dual_rail_split(bytes, 0u, /*dual_rail_active=*/true);
        require(!s.use_dual_rail, "bytes <= 16 with threshold=0 stays single rail");
        require(s.rail_a_bytes == bytes && s.rail_b_bytes == 0u, "tiny payload all on rail A");
    }
    {
        const DualRailSplit s = compute_dual_rail_split(24u, 0u, /*dual_rail_active=*/true);
        require(s.use_dual_rail && s.rail_a_bytes == 16u && s.rail_b_offset == 16u &&
                    s.rail_b_bytes == 8u,
                "24 bytes with threshold=0 splits 16 + 8");
    }

    // Verify default 16 KiB threshold keeps T=1/2 trunk ARs (<= 15 KiB) single-rail while splitting
    // T=4 trunk ARs (24-30 KiB), T=4 sharded DSA exchanges (64 KiB), and B=4/8 decode ARs across both rails.
    {
        const TpConfig def_cfg{};
        const auto t = static_cast<std::uint32_t>(def_cfg.dual_rail_threshold_bytes);
        require(!compute_dual_rail_split(7680u, t, true).use_dual_rail, "7.5 KiB T=1 packed AR 1-rail");
        require(!compute_dual_rail_split(15360u, t, true).use_dual_rail, "15 KiB T=2 packed AR 1-rail");
        const auto ar24 = compute_dual_rail_split(24576u, t, true);
        require(ar24.use_dual_rail && ar24.rail_a_bytes == 12288u && ar24.rail_b_bytes == 12288u,
                "24 KiB T=4 trunk AR splits 12+12 KiB dual-rail");
        const auto ar30 = compute_dual_rail_split(30720u, t, true);
        require(ar30.use_dual_rail && ar30.rail_a_bytes == 15360u && ar30.rail_b_bytes == 15360u,
                "30 KiB T=4 packed AR splits 15+15 KiB dual-rail");
        const auto dsa64 = compute_dual_rail_split(65536u, t, true);
        require(dsa64.use_dual_rail && dsa64.rail_a_bytes == 32768u && dsa64.rail_b_bytes == 32768u,
                "64 KiB T=4 DSA exchange splits 32+32 KiB dual-rail");

        // Dual-rail 1-WQE 64B BlueFlame bounds & alignment invariants (covers T=4..32 packed).
        const std::uint32_t both_1wqe = kOneWqeSingleBit | kOneWqeDualBit;
        require(can_use_one_wqe(both_1wqe, 0u, 7680u, false), "T=1 7.5 KiB uses single-rail 1-WQE");
        require(!can_use_one_wqe(both_1wqe, 0u, 24576u, true), "single-rail 1-WQE rejects dual-rail");
        require(can_use_dual_one_wqe(both_1wqe, 0u, 24576u, ar24),
                "T=4 24 KiB uses dual-rail 1-WQE");
        require(can_use_dual_one_wqe(both_1wqe, 0u, 30720u, ar30),
                "T=4 packed 30 KiB uses dual-rail 1-WQE");
        const auto ar240k = compute_dual_rail_split(245760u, t, true);
        require(can_use_dual_one_wqe(both_1wqe, 0u, 245760u, ar240k),
                "T=32 packed 240 KiB uses dual-rail 1-WQE");
        const auto ar256k = compute_dual_rail_split(262144u, t, true);
        require(can_use_dual_one_wqe(both_1wqe, 0u, 262144u, ar256k),
                "256 KiB boundary uses dual-rail 1-WQE");
        const auto ar256k_plus = compute_dual_rail_split(262160u, t, true);
        require(!can_use_dual_one_wqe(both_1wqe, 0u, 262160u, ar256k_plus),
                "above 256 KiB falls back to 2-WQE");
        require(!can_use_dual_one_wqe(kOneWqeSingleBit, 0u, 24576u, ar24),
                "dual-rail 1-WQE disabled when bit 1 clear");
        require(!can_use_dual_one_wqe(both_1wqe, kSmallSlots, 24576u, ar24),
                "large slot never uses dual-rail 1-WQE");
    }

    std::cout << "  dual_rail byte-split alignment math ok\n";
}

void test_topk_merge_oracle() {
    // 1. Standard merge across two ranks + tie-breaking by lower token_id.
    const TopKPair local[4] = {
        {5.0f, 100},
        {3.5f, 200},
        {3.5f, 50},
        {-1.0f, 400},
    };
    const TopKPair peer[4] = {
        {6.25f, 10},
        {5.0f, 42},   // ties with local {5.0f, 100}; lower token_id 42 must win.
        {3.5f, 75},   // ties with local {3.5f, 50} and {3.5f, 200}
        {1.0f, 999},
    };

    const auto merged = merge_topk_pairs_cpu(local, peer, 4);
    require(merged.size() == 4, "merged size == K");
    require(merged[0].logit == 6.25f && merged[0].token_id == 10, "rank 0 topk[0]");
    require(merged[1].logit == 5.0f && merged[1].token_id == 42, "tie breaks to lower token_id 42");
    require(merged[2].logit == 5.0f && merged[2].token_id == 100, "second 5.0 is token_id 100");
    require(merged[3].logit == 3.5f && merged[3].token_id == 50, "tie on 3.5 picks token_id 50");

    // 2. K = 0 returns empty.
    const auto empty = merge_topk_pairs_cpu(local, peer, 0);
    require(empty.empty(), "K=0 merge returns empty");

    // 3. Negative logits ordering.
    const TopKPair neg_a[2] = {{-10.0f, 1}, {-2.0f, 5}};
    const TopKPair neg_b[2] = {{-2.0f, 3}, {-0.5f, 9}};
    const auto neg_m        = merge_topk_pairs_cpu(neg_a, neg_b, 2);
    require(neg_m[0].logit == -0.5f && neg_m[0].token_id == 9, "neg topk[0]");
    require(neg_m[1].logit == -2.0f && neg_m[1].token_id == 3, "neg tie breaks to token_id 3");

    std::cout << "  TopKPair merge oracle ok\n";
}

void test_world_size_1_lifecycle() {
    TpConfig cfg{};
    cfg.world_size = 1;
    cfg.rank       = 0;

    RdmaTransport transport(cfg);
    require(transport.rank() == 0, "ws1 rank == 0");
    require(transport.world_size() == 1, "ws1 world_size == 1");
    require(!transport.is_distributed(), "ws1 not distributed");
    require(!transport.dual_rail_active(), "ws1 dual_rail_active == false");
    require(!transport.has_fatal_error(), "ws1 no fatal error");
    require(transport.posted_proxy_seq() == 0, "ws1 posted_proxy_seq == 0");
    require(transport.device_ar_seq() == 0, "ws1 device_ar_seq == 0");
    {
        const CommWaitStats ws = transport.comm_wait_stats();
        require(ws.wait_ns == 0 && ws.wait_misses == 0 && ws.ar_ops == 0, "ws1 comm_wait_stats == 0");
        transport.reset_comm_wait_stats();
    }

    // alloc_large_ar_slot() strictly alternates 128 <-> 129, never returning dedicated slot 130.
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t s = transport.alloc_large_ar_slot();
        require(s == (i % 2 == 0 ? 128u : 129u), "alloc_large_ar_slot alternates 128 <-> 129");
        require(s != kDsaPrefillExchangeSlot, "alloc_large_ar_slot never returns slot 130");
    }

    const DeviceCommHandle h = transport.device_handle();
    require(h.world_size == 1 && h.rank == 0, "ws1 DeviceCommHandle rank/world_size");
    require(h.dual_rail_threshold_bytes == 16384u, "ws1 DeviceCommHandle threshold == 16384");
    require(h.d_slab_base == nullptr, "ws1 allocates no GPU slab");
    require(transport.device_tx_buf(0) == nullptr, "ws1 device_tx_buf(0) == nullptr");
    require(transport.device_rx_buf(0) == nullptr, "ws1 device_rx_buf(0) == nullptr");
    require(transport.host_tx_buf(0) == nullptr, "ws1 host_tx_buf(0) == nullptr");
    require(transport.host_rx_buf(0) == nullptr, "ws1 host_rx_buf(0) == nullptr");

    require_throws([&] { (void)transport.device_tx_buf(kTotalSlots); }, "invalid slot throws");
    require_throws([&] { (void)transport.host_rx_buf(kTotalSlots); }, "invalid host slot throws");

    // barrier() and 0-byte control are clean no-ops in world_size == 1.
    transport.barrier();
    transport.send_control(nullptr, 0);
    transport.recv_control(nullptr, 0);

    // Non-zero control send/recv in world_size == 1 must throw.
    std::uint32_t dummy = 42;
    require_throws([&] { transport.send_control(&dummy, sizeof(dummy)); },
                   "ws1 send_control(4B) throws");
    require_throws([&] { transport.recv_control(&dummy, sizeof(dummy)); },
                   "ws1 recv_control(4B) throws");

    // A shutdown notification can race the owner's explicit teardown.
    std::jthread wake([&] { for (int i = 0; i < 128; ++i) transport.abort_control(); });
    transport.shutdown();
    wake.join();
    transport.shutdown();
    require(!transport.has_fatal_error(), "no transport to abort in world size 1");
    require_throws([&] { transport.poll_worker_stop(); }, "poll closed worker socket");
    require_throws([&] { transport.tick_idle_heartbeat(); }, "tick closed worker socket");
    require_throws([&] { transport.request_peer_stop(); }, "stop closed worker socket");
    require_throws([&] { transport.reply_idle_heartbeat(); }, "reply on closed worker socket");
    require_throws([&] { transport.wait_for_worker_shutdown(); }, "wait on closed worker socket");
    require_throws([&] { transport.acknowledge_shutdown(); }, "ack on closed worker socket");

    // Invalid config throws from constructor.
    require_throws(
        [] {
            TpConfig bad{};
            bad.world_size = 3;
            RdmaTransport t(bad);
        },
        "RdmaTransport rejects world_size=3");

    std::cout << "  world_size == 1 RdmaTransport lifecycle ok\n";
}

void test_sub_stripe_protocol() {
    auto validate_ring_cmd = [](const RingCmd& cmd) -> bool {
        const bool sub_stripe        = (cmd.flags & kRingFlagSubStripe) != 0u;
        const std::uint32_t byte_off = sub_stripe ? cmd.byte_offset : 0u;
        const std::uint32_t t_slot   = sub_stripe ? cmd.trailer_slot : cmd.slot;
        return is_valid_slot(cmd.slot) && is_valid_slot(t_slot) && cmd.bytes > 0u &&
               static_cast<std::size_t>(byte_off) + static_cast<std::size_t>(cmd.bytes) <=
                   slot_capacity(cmd.slot);
    };

    // Legacy (non-sub-stripe) command ignores byte_offset and trailer_slot.
    {
        RingCmd legacy{};
        legacy.seq          = 1;
        legacy.slot         = kSmallSlots;  // 16 MiB large slot
        legacy.bytes        = static_cast<std::uint32_t>(kLargeSlotBytes);
        legacy.flags        = kRingFlagDualRail;
        legacy.byte_offset  = 0xdeadbeefu;
        legacy.trailer_slot = 0xdeadbeefu;
        require(validate_ring_cmd(legacy), "non-sub-stripe ignores byte_offset/trailer_slot");
    }

    // Valid sub-stripe fan-out across a 16 MiB large slot (8 stripes x 2 MiB, trailers 16..23).
    const SlabLayout l                = make_slab_layout();
    constexpr std::uint32_t kLarge    = kSmallSlots;
    constexpr std::uint32_t kStripes  = 8;
    constexpr std::uint32_t kStripeB  = 2u * 1024u * 1024u;
    constexpr std::uint32_t kTBase    = 16;
    for (std::uint32_t i = 0; i < kStripes; ++i) {
        RingCmd cmd{};
        cmd.seq          = 100ull + i;
        cmd.slot         = kLarge;
        cmd.bytes        = kStripeB;
        cmd.flags        = kRingFlagDualRail | kRingFlagSubStripe;
        cmd.byte_offset  = i * kStripeB;
        cmd.trailer_slot = kTBase + i;
        require(validate_ring_cmd(cmd), "valid large-slot sub-stripe");

        const std::size_t tx_off = l.tx_offset(cmd.slot) + cmd.byte_offset;
        const std::size_t rx_off = l.rx_offset(cmd.slot) + cmd.byte_offset;
        const std::size_t ta_off = l.trailer_a_offset_for(cmd.trailer_slot);
        const std::size_t tb_off = l.trailer_b_offset_for(cmd.trailer_slot);
        require(tx_off + cmd.bytes <= l.tx_offset(cmd.slot) + slot_capacity(cmd.slot),
                "sub-stripe TX fits in slot");
        require(rx_off + cmd.bytes <= l.rx_offset(cmd.slot) + slot_capacity(cmd.slot),
                "sub-stripe RX fits in slot");
        require(ta_off % kCacheLineBytes == 0 && tb_off % kCacheLineBytes == 0,
                "sub-stripe trailer offsets cache-line aligned");
        require(ta_off != l.trailer_a_offset_for(cmd.slot),
                "sub-stripe uses dedicated trailer_slot");
    }

    // Exact end boundary on small slot (1 MiB) and large slot (16 MiB).
    {
        RingCmd ok_small{};
        ok_small.slot         = 0;
        ok_small.bytes        = 512u * 1024u;
        ok_small.flags        = kRingFlagSubStripe;
        ok_small.byte_offset  = 512u * 1024u;
        ok_small.trailer_slot = 1;
        require(validate_ring_cmd(ok_small), "exact small-slot boundary passes");

        RingCmd over_small = ok_small;
        over_small.bytes += 1u;
        require(!validate_ring_cmd(over_small), "1 byte past small-slot capacity rejected");
    }
    {
        RingCmd ok_large{};
        ok_large.slot         = kSmallSlots + 1;
        ok_large.bytes        = 1024u * 1024u;
        ok_large.flags        = kRingFlagSubStripe | kRingFlagDualRail;
        ok_large.byte_offset  = static_cast<std::uint32_t>(kLargeSlotBytes - 1024u * 1024u);
        ok_large.trailer_slot = kSmallSlots - 1;
        require(validate_ring_cmd(ok_large), "exact large-slot boundary passes");

        RingCmd over_large = ok_large;
        over_large.byte_offset += 1u;
        require(!validate_ring_cmd(over_large), "1 byte past large-slot capacity rejected");
    }

    // Invalid sub-stripe fields rejected.
    {
        RingCmd zero_bytes{};
        zero_bytes.slot         = kSmallSlots;
        zero_bytes.bytes        = 0;
        zero_bytes.flags        = kRingFlagSubStripe;
        zero_bytes.byte_offset  = 0;
        zero_bytes.trailer_slot = 0;
        require(!validate_ring_cmd(zero_bytes), "zero bytes rejected");

        RingCmd bad_slot = zero_bytes;
        bad_slot.slot    = kTotalSlots;
        bad_slot.bytes   = 4096;
        require(!validate_ring_cmd(bad_slot), "out-of-range slot rejected");

        RingCmd bad_trailer        = zero_bytes;
        bad_trailer.bytes          = 4096;
        bad_trailer.trailer_slot   = kTotalSlots;
        require(!validate_ring_cmd(bad_trailer), "out-of-range trailer_slot rejected");

        RingCmd wrap_u32       = zero_bytes;
        wrap_u32.bytes         = 64;
        wrap_u32.byte_offset   = std::numeric_limits<std::uint32_t>::max();
        require(!validate_ring_cmd(wrap_u32), "uint32 byte_offset + bytes wraparound rejected");
    }

    // 2-half prefill sub-stripe range partitioning across exact and non-multiple token counts.
    constexpr std::uint32_t kRowBytes = 2048u * 2u;
    for (int T : {512, 768, 892, 1024, 1290, 2048, 4096}) {
        int stripe_T = 256;
        while (stripe_T < T && ((T + stripe_T - 1) / stripe_T) > 16) stripe_T *= 2;
        const int total_stripes = (T + stripe_T - 1) / stripe_T;
        const int half_stripes  = std::max(1, total_stripes / 2);
        const int half_T        = half_stripes * stripe_T;
        require(total_stripes >= 1 && total_stripes <= 16, "total_stripes fits 16-trailer bank");

        int covered_tokens = 0;
        std::uint32_t si   = 0;
        for (int c_off = 0; c_off < T; c_off += half_T) {
            const int c_len      = std::min(half_T, T - c_off);
            const int n_stripes  = (c_len + stripe_T - 1) / stripe_T;
            const int last_s_len = c_len - (n_stripes - 1) * stripe_T;
            for (int i = 0; i < n_stripes; ++i) {
                const int s_len = (i + 1 == n_stripes) ? last_s_len : stripe_T;
                RingCmd cmd{};
                cmd.slot         = kSmallSlots + 1u;  // slot 129 (trailer bank 112..127)
                cmd.bytes        = static_cast<std::uint32_t>(s_len) * kRowBytes;
                cmd.flags        = kRingFlagDualRail | kRingFlagSubStripe;
                cmd.byte_offset  = static_cast<std::uint32_t>(c_off + i * stripe_T) * kRowBytes;
                cmd.trailer_slot = 112u + si;
                require(validate_ring_cmd(cmd), "2-half BF16 sub-stripe cmd valid");
                const DualRailSplit sp = compute_dual_rail_split(cmd.bytes, 8192u, true);
                require(sp.use_dual_rail && sp.rail_a_bytes + sp.rail_b_bytes == cmd.bytes &&
                            (sp.rail_b_offset % kDualRailSplitAlign) == 0u,
                        "2-half BF16 sub-stripe dual-rail split aligned");
                covered_tokens += s_len;
                ++si;
            }
        }
        require(covered_tokens == T && static_cast<int>(si) == total_stripes,
                "2-half partitioning covers exact T tokens and total_stripes trailers");
    }

    {
        RingCmd ok_dsa{};
        ok_dsa.slot         = kDsaPrefillExchangeSlot;
        ok_dsa.bytes        = static_cast<std::uint32_t>(kDsaPrefillSlotBytes);
        ok_dsa.flags        = kRingFlagDualRail;
        ok_dsa.byte_offset  = 0;
        ok_dsa.trailer_slot = kDsaPrefillExchangeSlot;
        require(validate_ring_cmd(ok_dsa), "exact 16 MiB slot 130 boundary passes");

        RingCmd over_dsa = ok_dsa;
        over_dsa.bytes += 1u;
        require(!validate_ring_cmd(over_dsa), "1 byte past 16 MiB slot 130 capacity rejected");
    }

    // Verify target K=128 + 8B stats (4,128 B @ T=4) and decoupled draft K=32 (256 B @ T=1).
    {
        constexpr std::size_t kTargetRowBytes = 128u * sizeof(TopKPair) + sizeof(TopKRowStats);
        static_assert(kTargetRowBytes == 1032u);
        require(collective_bytes(4u, kTargetRowBytes) == 4128u, "T=4 K=128+stats == 4128 B");
        require(collective_bytes(256u, kTargetRowBytes) <= kSmallSlotBytes,
                "M=256 K=128+stats fits 1 MiB small slot 126");
        require(collective_bytes(32u, sizeof(TopKPair)) == 256u, "T=1 draft K=32 == 256 B");
    }

    // Verify Sequence-Parallel owned-row prefill slot 130 split & trailer disjointness.
    {
        require(kSpMx8RowBytes == 3168u && (kSpMx8RowBytes % 32u) == 0u,
                "kSpMx8RowBytes is 3168 B and 32B-aligned");
        require(2048u * kSpMx8RowBytes <= kSpAuxSlotOffset,
                "T=4096 AG_MX8 fits in slot 130 Region A (8 MiB)");

        // Verify SP AG/Aux trailers are pairwise distinct and disjoint from RS j=0..3,
        // R1 trailers, trunk mixer/ffn slots, DSA small slots, and MTP/TopK slots.
        const std::uint32_t sp_tr[4] = {
            sp_ag_trailer_slot(false),
            sp_aux_trailer_slot(false),
            sp_ag_trailer_slot(true),
            sp_aux_trailer_slot(true),
        };
        for (int i = 0; i < 4; ++i) {
            require(sp_tr[i] < kSmallSlots && (sp_tr[i] % 3u) == 2u,
                    "SP trailer slot in %3==2 small slot band");
            for (int j = i + 1; j < 4; ++j) {
                require(sp_tr[i] != sp_tr[j], "SP trailer slots pairwise distinct");
            }
            for (std::uint32_t ls = kSmallSlots; ls < kSmallSlots + kLargeArSlots; ++ls) {
                require(sp_tr[i] != r1_trailer_mixer(ls) && sp_tr[i] != r1_trailer_latent(ls),
                        "SP trailer disjoint from R1 trailers");
                for (std::uint32_t k = 0; k < 4u; ++k) {
                    require(sp_tr[i] != r2_geom_trailer_base(ls) + k * kR2TrailerStride,
                            "SP trailer disjoint from SP RS stripes j=0..3");
                }
            }
            for (std::uint32_t d = 0; d < 8u; ++d) {
                require(sp_tr[i] != dsa_exchange_small_slot(d),
                        "SP trailer disjoint from DSA small slots");
            }
            require(sp_tr[i] < kMtpCacheOnlySlot, "SP trailer disjoint from MTP/TopK slots");
        }

        // Verify asymmetric RS RingCmd (Rank 0 peer_row0=2048, Rank 1 peer_row0=0) at T=4096.
        for (std::uint32_t peer_row0 : {0u, 2048u}) {
            RingCmd rs{};
            rs.slot         = kSmallSlots;
            rs.bytes        = 2048u * 6144u;
            rs.flags        = kRingFlagDualRail | kRingFlagSubStripe;
            rs.byte_offset  = peer_row0 * 6144u;
            rs.trailer_slot = r1_trailer_mixer(kSmallSlots);
            require(validate_ring_cmd(rs), "T=4096 asymmetric RS RingCmd valid");
        }
        RingCmd ag{};
        ag.slot         = kDsaPrefillExchangeSlot;
        ag.bytes        = 2048u * kSpMx8RowBytes;
        ag.flags        = kRingFlagDualRail | kRingFlagSubStripe;
        ag.byte_offset  = 0u;
        ag.trailer_slot = sp_ag_trailer_slot(false);
        require(validate_ring_cmd(ag), "T=4096 AG_MX8 RingCmd valid");

        RingCmd aux{};
        aux.slot         = kDsaPrefillExchangeSlot;
        aux.bytes        = 5948416u;  // worst-case DSA+MoE AuxExchange @ T=4096
        aux.flags        = kRingFlagDualRail | kRingFlagSubStripe;
        aux.byte_offset  = kSpAuxSlotOffset;
        aux.trailer_slot = sp_aux_trailer_slot(false);
        require(validate_ring_cmd(aux), "T=4096 DSA+MoE AuxExchange RingCmd valid");
    }

    std::cout << "  sub-stripe RingCmd protocol & boundary math ok\n";
}

} // namespace

int main() {
    std::cout << "[test_comm_cpu]\n";
    test_worker_stop();
    test_shutdown_ack();
    test_stalled_peer();
    test_tp_config_defaults_and_validation();
    test_rocev2_gid_selection();
    test_large_slot_bounds();
    test_ring_slot_and_slab_math();
    test_dual_rail_split_alignment();
    require(collective_bytes(7, 2) == 14, "partial BF16 payload");
    require_throws([] { (void)collective_bytes(std::numeric_limits<std::size_t>::max(), 2); },
                   "collective byte range");
    test_topk_merge_oracle();
    test_world_size_1_lifecycle();
    test_sub_stripe_protocol();
    test_idle_heartbeat();
    std::cout << "PASS\n";
    return 0;
}
