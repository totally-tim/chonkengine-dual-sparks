#pragma once

#include "comm/comm_protocol.h"
#include "comm/tp_config.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace chonkengine::comm {

// Trivially copyable device handle passed by value into CUDA kernels.
// Every pointer is fixed for the lifetime of RdmaTransport so captured CUDA Graphs replay
// indefinitely without host callbacks or parameter updates.
struct DeviceCommHandle {
    std::uint8_t* d_slab_base               = nullptr;
    RingCmd* d_ring                         = nullptr;
    SlotTrailer* d_rx_trailer_a             = nullptr;
    SlotTrailer* d_rx_trailer_b             = nullptr;
    DeviceSeqState* d_seq                   = nullptr;
    SlabLayout layout{};
    std::uint32_t dual_rail_threshold_bytes = 32768;
    std::uint32_t dual_rail_active          = 0;
    int rank                                = 0;
    int world_size                          = 1;

    CHONKENGINE_COMM_HD void* tx_buf(std::uint32_t slot) const noexcept {
        return d_slab_base + layout.tx_offset(slot);
    }

    CHONKENGINE_COMM_HD void* rx_buf(std::uint32_t slot) const noexcept {
        return d_slab_base + layout.rx_offset(slot);
    }

    template <typename T>
    CHONKENGINE_COMM_HD T* tx_buf_as(std::uint32_t slot) const noexcept {
        return reinterpret_cast<T*>(tx_buf(slot));
    }

    template <typename T>
    CHONKENGINE_COMM_HD T* rx_buf_as(std::uint32_t slot) const noexcept {
        return reinterpret_cast<T*>(rx_buf(slot));
    }
};

struct CommWaitStats {
    std::uint64_t wait_ns     = 0;
    std::uint64_t wait_misses = 0;
    std::uint64_t ar_ops      = 0;
};

// Dual-Rail Coherent Zero-Copy libibverbs RDMA Transport + TCP OOB Control Plane for TP=2.
//
// In world_size == 1 mode, construction, barrier(), and destruction are clean no-ops that touch
// neither CUDA nor libibverbs.
//
// In world_size == 2 mode:
//   - Allocates one contiguous 4 KiB-aligned slab (kSmallSlots x 1 MiB + 2 x 32 MiB AR slots +
//     1 x 16 MiB DSA prefill exchange slot TX/RX + lock-free 256-entry RingCmd queue + per-slot
//     Rail A/B 64B trailers + device sequence/telemetry state + 16 x 4 KiB RDMA control ring).
//   - Locks pages with mlock(), maps into GPU address space via cudaHostRegisterMapped, and
//     registers MRs on both ConnectX-7 RoCEv2 rails.
//   - Exchanges QP/MR metadata over the OOB TCP control socket, transitions QPs to RTS, barriers,
//     and launches a pinned CPU proxy thread that polls a single RingCmd cache line and posts
//     ordered chained RDMA_WRITE WRs (payload + inline 8-byte seq trailer).
class RdmaTransport {
public:
    explicit RdmaTransport(const TpConfig& config);
    ~RdmaTransport();

    RdmaTransport(const RdmaTransport&)            = delete;
    RdmaTransport& operator=(const RdmaTransport&) = delete;
    RdmaTransport(RdmaTransport&&)                 = delete;
    RdmaTransport& operator=(RdmaTransport&&)      = delete;

    [[nodiscard]] const TpConfig& config() const noexcept;
    [[nodiscard]] int rank() const noexcept;
    [[nodiscard]] int world_size() const noexcept;
    [[nodiscard]] bool is_distributed() const noexcept;
    [[nodiscard]] bool dual_rail_active() const noexcept;
    [[nodiscard]] const SlabLayout& layout() const noexcept;

    [[nodiscard]] DeviceCommHandle device_handle() const noexcept;

    // Allocates the next alternating 32 MiB large RDMA AR slot (128 or 129) from a single
    // transport-wide toggle so independent callers (Forward, VisionEncoder, etc.) never
    // collide on consecutive large collectives (slot 130 is reserved for P3.2 DSA exchange).
    [[nodiscard]] std::uint32_t alloc_large_ar_slot() noexcept;

    [[nodiscard]] void* device_tx_buf(std::uint32_t slot) const;
    [[nodiscard]] void* device_rx_buf(std::uint32_t slot) const;
    [[nodiscard]] void* host_tx_buf(std::uint32_t slot) const;
    [[nodiscard]] void* host_rx_buf(std::uint32_t slot) const;

    [[nodiscard]] std::uint64_t posted_proxy_seq() const noexcept;
    [[nodiscard]] std::uint64_t device_ar_seq() const noexcept;
    [[nodiscard]] CommWaitStats comm_wait_stats() const noexcept;
    void reset_comm_wait_stats() noexcept;
    [[nodiscard]] bool has_fatal_error() const noexcept;
    [[nodiscard]] std::string fatal_error_message() const;

    // Pinned host-only RDMA control ring (dedicated QP on Rail A, inline BlueFlame fast path for
    // DecodeStep metadata; ordered against TCP slow-path frames via monotonic ctrl_seq).
    // Contract: single-producer on send_rdma_control, single-consumer on try_recv_rdma_control,
    // and at most kCtrlRingSlots (16) unconsumed messages in flight on the peer RX ring
    // (automatically satisfied by DecodeStep where GPU collectives sync ranks every 1-2 steps).
    [[nodiscard]] bool rdma_control_ready() const noexcept;
    std::uint64_t send_rdma_control(std::uint32_t cmd, const void* payload, std::size_t bytes);
    bool try_recv_rdma_control(std::uint32_t& cmd_out, void* payload_out, std::size_t max_bytes,
                               std::size_t& bytes_out, std::uint64_t spin_us = 0);
    [[nodiscard]] std::uint64_t rdma_control_tx_seq() const noexcept;
    [[nodiscard]] std::uint64_t rdma_control_rx_seq() const noexcept;

    // Out-of-band TCP control plane.
    void send_control(const void* data, std::size_t bytes);
    void recv_control(void* data, std::size_t bytes);
    bool poll_worker_stop();
    bool tick_idle_heartbeat();
    void request_peer_stop();
    void reply_idle_heartbeat();
    void wait_for_worker_shutdown();
    void acknowledge_shutdown();
    void barrier();

    // Interrupt a failed session. This also stops the GPU collective proxy.
    void abort_control() noexcept;

    // Idempotent shutdown (invoked automatically by destructor).
    void shutdown() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace chonkengine::comm
