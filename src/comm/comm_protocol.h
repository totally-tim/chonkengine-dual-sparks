#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#define CHONKENGINE_COMM_HD __host__ __device__ __forceinline__
#define CHONKENGINE_COMM_CONSTEXPR __host__ __device__ constexpr
#else
#define CHONKENGINE_COMM_HD constexpr
#define CHONKENGINE_COMM_CONSTEXPR constexpr
#endif

namespace chonkengine::comm {

// Slot pool geometry:
// - 128 small slots x 1 MiB each (handles decode/verify and small collectives up to 1 MiB).
// - 2 alternating large AR slots (128, 129) x 32 MiB each (handles prefill T <= 4096 packed
//   30 MiB MoE + 24 MiB FFN collectives, double-buffered).
// - 1 dedicated 16 MiB large slot (130) for TP=2 query-row sharded DSA prefill ID exchange
//   (8 MiB @ T=2048, 16 MiB @ T=4096), keeping slots 128 <-> 129 strictly alternating so local
//   TX DMA from layer b-1 FFN never races with block b's aux_stream MoE or DSA exchange.
// Note: Callers must not reuse the exact same slot index on two immediately consecutive ops
// (seq and seq+1). Alternating >= 2 slots guarantees both TX DMA and RX consumption are 100%
// hazard-free without extra barriers.
inline constexpr std::uint32_t kSmallSlots             = 128;
inline constexpr std::size_t kSmallSlotBytes           = 1024ULL * 1024ULL;
inline constexpr std::size_t kSmallRxGuardBytes        = 4096ULL;
inline constexpr std::size_t kSmallRxDualABytes        = 131072ULL;  // 128 KiB dedicated dual-rail 1-WQE Rail A RX
inline constexpr std::size_t kSmallRxDualATrailerOff   = kSmallSlotBytes + kSmallRxGuardBytes +
                                                         kSmallRxDualABytes;  // 1,183,744 B (guard page A)
inline constexpr std::size_t kSmallRxSlotStride        = kSmallRxDualATrailerOff + kSmallRxGuardBytes;  // 1,187,840 B
inline constexpr std::uint32_t kDualOneWqeMaxBytes     = 262144u;    // 256 KiB (covers T <= 32 packed 240 KiB)
inline constexpr std::uint32_t kOneWqeSingleBit        = 1u << 0;
inline constexpr std::uint32_t kOneWqeDualBit          = 1u << 1;
inline constexpr std::uint32_t kLargeArSlots           = 2;
inline constexpr std::uint32_t kLargeSlots             = 3;
inline constexpr std::size_t kLargeSlotBytes           = 32ULL * 1024ULL * 1024ULL;
inline constexpr std::uint32_t kDsaPrefillExchangeSlot = kSmallSlots + kLargeArSlots; // 130
inline constexpr std::size_t kDsaPrefillSlotBytes      = 16ULL * 1024ULL * 1024ULL;
inline constexpr std::uint32_t kTotalSlots             = kSmallSlots + kLargeSlots;   // 131

// Block-32 FP8 E4M3FN + FP16 scale prefill AllReduce wire row size (H = 3072 -> 96 blocks of 32):
// 3072 B E4M3FN codes + 192 B FP16 scales = 3264 B/row (64B-aligned; 12.750 MiB @ T=4096, -46.9% wire).
inline constexpr std::uint32_t kFp8WireRowBytes        = 3264u;

// Sequence-Parallel owned-row prefill constants (TP=2, T >= 512, even T, 0.0000 KL):
// - AG_MX8 row wire size: 3072 B E4M3FN codes + 96 B UE8M0 scales = 3168 B/row (32B-aligned;
//   6.1875 MiB @ T_own=2048). Lives in slot 130 [0, kSpAuxSlotOffset).
// - AuxExchange (Shortcut MoE [h_lat|idx|wts] + optional DSA [idx_kw|idx_q]) lives in slot 130
//   [kSpAuxSlotOffset, kDsaPrefillSlotBytes) = 8 MiB (5.67 MiB max @ T_own=2048).
inline constexpr std::uint32_t kSpMx8RowBytes          = 3168u;
inline constexpr std::uint32_t kSpAuxSlotOffset        = 8u * 1024u * 1024u;
inline constexpr std::uint32_t kSpAgTrailerIdx         = 12u;
inline constexpr std::uint32_t kSpAuxTrailerIdx        = 13u;
static_assert(kSpAuxSlotOffset * 2u == kDsaPrefillSlotBytes,
              "Slot 130 must split cleanly into two disjoint 8 MiB SP regions");

// Canonical RDMA slot map (131 slots total, 0..130), shared by Forward, AllReduce, and
// compile-time disjointness checks so no call site can drift into a slot collision.
inline constexpr std::uint32_t kR2MaxStripes        = 14u;
inline constexpr std::uint32_t kR2TrailerStride     = 3u;
inline constexpr std::uint32_t kMtpCacheOnlySlot    = 120u;
inline constexpr std::uint32_t kMtpLinearSlot       = 121u;
inline constexpr std::uint32_t kMtpPackedSlot       = 122u;
inline constexpr std::uint32_t kMtpFfnSlot          = 124u;
inline constexpr std::uint32_t kMtpDsaExchangeSlot  = 125u;
inline constexpr std::uint32_t kTopKVerifySlot      = 126u;
inline constexpr std::uint32_t kTopKMtpSlot         = 127u;

CHONKENGINE_COMM_CONSTEXPR std::uint32_t trunk_mixer_slot(std::uint32_t block_idx) noexcept {
    return block_idx * 3u;
}
CHONKENGINE_COMM_CONSTEXPR std::uint32_t trunk_ffn_slot(std::uint32_t block_idx) noexcept {
    return block_idx * 3u + 1u;
}
CHONKENGINE_COMM_CONSTEXPR std::uint32_t dsa_exchange_small_slot(std::uint32_t cache_idx,
                                                                 std::uint32_t mtp_cache_idx = 8u) noexcept {
    return (cache_idx == mtp_cache_idx) ? kMtpDsaExchangeSlot : (2u + cache_idx * 3u);
}
CHONKENGINE_COMM_CONSTEXPR std::uint32_t r2_geom_trailer_base(std::uint32_t large_slot) noexcept {
    return (large_slot == kSmallSlots) ? 68u : 26u;
}
CHONKENGINE_COMM_CONSTEXPR std::uint32_t sp_ag_trailer_slot(bool alt) noexcept {
    return r2_geom_trailer_base(alt ? (kSmallSlots + 1u) : kSmallSlots) +
           kSpAgTrailerIdx * kR2TrailerStride;
}
CHONKENGINE_COMM_CONSTEXPR std::uint32_t sp_aux_trailer_slot(bool alt) noexcept {
    return r2_geom_trailer_base(alt ? (kSmallSlots + 1u) : kSmallSlots) +
           kSpAuxTrailerIdx * kR2TrailerStride;
}
CHONKENGINE_COMM_CONSTEXPR std::uint32_t r1_trailer_mixer(std::uint32_t large_slot) noexcept {
    return (large_slot == kSmallSlots) ? 110u : 116u;
}
CHONKENGINE_COMM_CONSTEXPR std::uint32_t r1_trailer_latent(std::uint32_t large_slot) noexcept {
    return r1_trailer_mixer(large_slot) + 3u;
}

inline constexpr bool verify_rdma_slot_map_disjoint() noexcept {
    bool used[kTotalSlots]{};
    auto claim = [&](std::uint32_t slot) noexcept -> bool {
        if (slot >= kTotalSlots || used[slot]) return false;
        used[slot] = true;
        return true;
    };
    for (std::uint32_t b = 0; b < 40; ++b) {
        if (!claim(trunk_mixer_slot(b)) || !claim(trunk_ffn_slot(b))) return false;
    }
    for (std::uint32_t d = 0; d < 8; ++d) {
        if (!claim(dsa_exchange_small_slot(d))) return false;
    }
    for (std::uint32_t ls = kSmallSlots; ls < kSmallSlots + kLargeArSlots; ++ls) {
        if (!claim(ls)) return false;
        for (std::uint32_t j = 0; j < kR2MaxStripes; ++j) {
            if (!claim(r2_geom_trailer_base(ls) + j * kR2TrailerStride)) return false;
        }
        if (!claim(r1_trailer_mixer(ls)) || !claim(r1_trailer_latent(ls))) return false;
    }
    if (!claim(kDsaPrefillExchangeSlot)) return false;
    for (std::uint32_t s : {kMtpCacheOnlySlot, kMtpLinearSlot, kMtpPackedSlot, 123u, kMtpFfnSlot,
                            kMtpDsaExchangeSlot, kTopKVerifySlot, kTopKMtpSlot}) {
        if (!claim(s)) return false;
    }
    return true;
}
static_assert(kSpAgTrailerIdx < kR2MaxStripes && kSpAuxTrailerIdx < kR2MaxStripes &&
                  kSpAgTrailerIdx != kSpAuxTrailerIdx,
              "SP AG/Aux trailers must sit inside the reserved 14-stripe R2 trailer range");
static_assert(verify_rdma_slot_map_disjoint(), "RDMA slot assignments must be pairwise disjoint");

// Lock-free GPU -> CPU proxy command ring. Power-of-two size strictly greater than kTotalSlots.
inline constexpr std::uint32_t kRingSize            = 256;
inline constexpr std::uint32_t kRingMask            = kRingSize - 1;
static_assert((kRingSize & kRingMask) == 0, "kRingSize must be a power of two");
static_assert(kRingSize > kTotalSlots, "kRingSize must exceed kTotalSlots");

inline constexpr std::size_t kPageAlign             = 4096;
inline constexpr std::size_t kCacheLineBytes        = 64;
inline constexpr std::uint32_t kDualRailSplitAlign  = 16;

// Single-CTA fused AllReduce threshold (64 KiB = T <= 16 at H = 2048 BF16).
inline constexpr std::size_t kFusedSingleCtaMaxBytes = 65536;

// RingCmd::flags bits.
inline constexpr std::uint32_t kRingFlagDualRail    = 1u << 0;
inline constexpr std::uint32_t kRingFlagSubStripe   = 1u << 1;
inline constexpr std::uint32_t kRingFlagOneWqe      = 1u << 2;

// 64-slot RDMA control channel geometry (4 MiB TX + 4 MiB RX + 64 x 64 B trailers + 64 B credit).
// Frames <= kCtrlMaxInlinePayload carry [uint32_t cmd][uint32_t bytes][payload] directly over RDMA;
// larger payloads write a 16-byte kCtrlTcpOverflowCmd sentinel to the RDMA ring and stream the body
// over the OOB TCP socket in strict FIFO order.
inline constexpr std::uint32_t kCtrlRingSlots         = 64u;
inline constexpr std::uint32_t kCtrlRingMask          = kCtrlRingSlots - 1u;
inline constexpr std::size_t kCtrlSlotBytes           = 65536ULL;
inline constexpr std::size_t kCtrlFrameHeaderBytes    = 8ULL;
inline constexpr std::size_t kCtrlMaxInlinePayload    = kCtrlSlotBytes - kCtrlFrameHeaderBytes;
inline constexpr std::uint32_t kCtrlTcpOverflowCmd    = 0xFFFFFFFFu;
inline constexpr std::uint32_t kCtrlCreditInterval    = 8u;
static_assert((kCtrlRingSlots & kCtrlRingMask) == 0, "kCtrlRingSlots must be a power of two");

// 64-byte cache-line-aligned GPU -> proxy doorbell command.
// GPU writes slot, bytes, flags, trailer_tag (and byte_offset/trailer_slot when kRingFlagSubStripe
// is set), then fence_system, then release-stores seq.
// Proxy polls ring[expected_seq & kRingMask].seq with acquire semantics and RDMA-writes
// trailer_tag into the peer's SlotTrailer::seq so both ranks verify exact seq + bytes + rail mode.
struct alignas(64) RingCmd {
    std::uint64_t seq;
    std::uint32_t slot;
    std::uint32_t bytes;
    std::uint32_t flags;
    std::uint32_t byte_offset;   // used when (flags & kRingFlagSubStripe) != 0
    std::uint32_t trailer_slot;  // used when (flags & kRingFlagSubStripe) != 0
    std::uint32_t pad0;
    std::uint64_t trailer_tag;   // make_trailer_tag(seq, bytes, use_dual_rail)
    std::uint32_t pad[6];
};
static_assert(sizeof(RingCmd) == 64, "RingCmd must occupy exactly one 64-byte cache line");

// 64-byte cache-line-aligned per-slot RDMA completion trailer written by remote NIC.
// `seq` carries the packed 64-bit trailer_tag (38-bit seq | 1-bit dual_rail | 25-bit bytes).
struct alignas(64) SlotTrailer {
    std::uint64_t seq;
    std::uint64_t pad[7];
};
static_assert(sizeof(SlotTrailer) == 64, "SlotTrailer must occupy exactly one 64-byte cache line");

// Packed 64-bit RDMA trailer tag:
//   bits [63:27] = low 37 bits of monotonic collective seq (~137B ops before wrap)
//   bit  [26]    = 1 if dual-rail split is active for this collective
//   bits [25:0]  = collective payload byte count (up to 64 MiB - 1, covering 32 MiB large slots)
// Carried atomically in the existing 8-byte inline RDMA trailer so peer mismatches on payload
// length or rail mode trap immediately instead of silently mixing rows or timing out after 60 s.
inline constexpr std::uint32_t kTrailerBytesBits = 26u;
inline constexpr std::uint32_t kTrailerDualBit   = 26u;
inline constexpr std::uint32_t kTrailerSeqShift  = 27u;
inline constexpr std::uint64_t kTrailerBytesMask = (1ull << kTrailerBytesBits) - 1ull;
inline constexpr std::uint64_t kTrailerDualMask  = 1ull << kTrailerDualBit;
inline constexpr std::uint64_t kTrailerSeqMask   = (1ull << (64u - kTrailerSeqShift)) - 1ull;
static_assert(kLargeSlotBytes <= kTrailerBytesMask,
              "kLargeSlotBytes must fit within trailer tag bytes field");

CHONKENGINE_COMM_HD std::uint64_t make_trailer_tag(std::uint64_t seq,
                                                std::uint32_t bytes,
                                                bool use_dual_rail) noexcept {
    return ((seq & kTrailerSeqMask) << kTrailerSeqShift) |
           (use_dual_rail ? kTrailerDualMask : 0ull) |
           (static_cast<std::uint64_t>(bytes) & kTrailerBytesMask);
}

CHONKENGINE_COMM_HD std::uint64_t trailer_tag_seq(std::uint64_t tag) noexcept {
    return tag >> kTrailerSeqShift;
}

CHONKENGINE_COMM_HD std::uint32_t trailer_tag_bytes(std::uint64_t tag) noexcept {
    return static_cast<std::uint32_t>(tag & kTrailerBytesMask);
}

CHONKENGINE_COMM_HD bool trailer_tag_dual_rail(std::uint64_t tag) noexcept {
    return (tag & kTrailerDualMask) != 0ull;
}

// Mapped, zeroed once when the transport is created. Only the GPU writes
// ar_seq, wait_epoch, and wait_*_accum. The CPU permanently latches abort on a fatal error.
struct alignas(64) DeviceSeqState {
    std::uint64_t ar_seq;
    // Keep host polling off the GPU's hot all-reduce counter line.
    alignas(64) std::uint64_t wait_epoch;
    std::uint64_t abort;
    // Separate cache line for RDMA trailer-wait telemetry (updated only on first-load misses).
    alignas(64) std::uint64_t wait_ns_accum;
    std::uint64_t wait_misses_accum;
};
static_assert(sizeof(DeviceSeqState) == 192);
static_assert(offsetof(DeviceSeqState, ar_seq) == 0);
static_assert(offsetof(DeviceSeqState, wait_epoch) == 64);
static_assert(offsetof(DeviceSeqState, abort) == 72);
static_assert(offsetof(DeviceSeqState, wait_ns_accum) == 128);
static_assert(offsetof(DeviceSeqState, wait_misses_accum) == 136);

// GPU-written diagnostic record placed inside the dedicated 4 KiB seq_state slab page after
// GridSyncLine (offset 320..384) so kernels trap cleanly with zero device-side printf stack frames.
struct alignas(64) TrailerTrapDiag {
    std::uint64_t reason;        // 0 = none, 1 = trailer mismatch, 2 = 60s timeout
    std::uint64_t expected_tag;
    std::uint64_t observed_tag;
    std::uint64_t ar_seq;
    std::uint64_t abort_val;
    std::uint64_t pad[3];
};
static_assert(sizeof(TrailerTrapDiag) == 64);
inline constexpr std::size_t kTrailerTrapDiagOffset = 320;
static_assert(kTrailerTrapDiagOffset + sizeof(TrailerTrapDiag) <= kPageAlign,
              "TrailerTrapDiag must fit inside the 4 KiB seq_state slab page");

// Logit + token ID pair exchanged across TP=2 ranks for distributed sampling/argmax.
// Binary- and alignment-compatible with kernels::LocalTopKEntry.
struct alignas(8) TopKPair {
    float logit;
    std::int32_t token_id;
};
static_assert(sizeof(TopKPair) == 8, "TopKPair must be tightly packed 8 bytes");
static_assert(alignof(TopKPair) == 8, "TopKPair must be 8-byte aligned for uint64_t copies");
static_assert(offsetof(TopKPair, logit) == 0, "TopKPair::logit at offset 0");
static_assert(offsetof(TopKPair, token_id) == 4, "TopKPair::token_id at offset 4");

// Per-row full-vocab normalization summary exchanged alongside target Top-K candidates so
// top_p/min_p truncation remains exact across TP=2 shards.
struct alignas(8) TopKRowStats {
    float max_logit;
    float sum_exp;
};
static_assert(sizeof(TopKRowStats) == 8, "TopKRowStats must be tightly packed 8 bytes");
static_assert(alignof(TopKRowStats) == 8, "TopKRowStats must be 8-byte aligned for uint64_t copies");
static_assert(offsetof(TopKRowStats, max_logit) == 0, "TopKRowStats::max_logit at offset 0");
static_assert(offsetof(TopKRowStats, sum_exp) == 4, "TopKRowStats::sum_exp at offset 4");

CHONKENGINE_COMM_HD std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

CHONKENGINE_COMM_HD std::uint32_t align_up_u32(std::uint32_t value, std::uint32_t alignment) noexcept {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

CHONKENGINE_COMM_HD std::uint32_t ring_index(std::uint64_t seq) noexcept {
    return static_cast<std::uint32_t>(seq & static_cast<std::uint64_t>(kRingMask));
}

CHONKENGINE_COMM_HD bool is_valid_slot(std::uint32_t slot) noexcept {
    return slot < kTotalSlots;
}

CHONKENGINE_COMM_HD std::size_t slot_capacity(std::uint32_t slot) noexcept {
    if (slot < kSmallSlots) return kSmallSlotBytes;
    if (slot == kDsaPrefillExchangeSlot) return kDsaPrefillSlotBytes;
    return kLargeSlotBytes;
}

inline constexpr std::size_t kLargeBankBytes =
    static_cast<std::size_t>(kLargeArSlots) * kLargeSlotBytes + kDsaPrefillSlotBytes;

inline std::size_t collective_bytes(std::size_t count, std::size_t element_size) {
    if (element_size && count > std::numeric_limits<std::size_t>::max() / element_size) {
        throw std::length_error("collective payload size overflow");
    }
    return count * element_size;
}

inline void check_large_slot_bytes(std::size_t bytes) {
    if (bytes > kLargeSlotBytes) {
        throw std::invalid_argument(
            "RDMA collective payload (" + std::to_string(bytes) +
            " bytes) exceeds kLargeSlotBytes (" + std::to_string(kLargeSlotBytes) + " bytes)");
    }
}

struct DualRailSplit {
    std::uint32_t rail_a_bytes;
    std::uint32_t rail_b_offset;
    std::uint32_t rail_b_bytes;
    bool use_dual_rail;
};

// Computes exact byte split across Rail A and Rail B. Both GPU kernel and CPU proxy call this
// identical function so they always agree on whether Rail B is active and where its half begins.
CHONKENGINE_COMM_HD DualRailSplit compute_dual_rail_split(std::uint32_t bytes,
                                                       std::uint32_t threshold_bytes,
                                                       bool dual_rail_active) noexcept {
    if (!dual_rail_active || bytes <= threshold_bytes) {
        return DualRailSplit{bytes, bytes, 0u, false};
    }
    const std::uint32_t half = align_up_u32(bytes / 2u, kDualRailSplitAlign);
    if (half == 0u || half >= bytes) {
        return DualRailSplit{bytes, bytes, 0u, false};
    }
    return DualRailSplit{half, half, bytes - half, true};
}

// Guardrail B: 1-WQE 64B BlueFlame contiguous payload+trailer on small-slot AllReduce collectives
// (> 512 B, 16-byte aligned). Single-rail right-aligns payload to rx_slot + kSmallSlotBytes with
// 8B trailer in never-payload-touched guard page B (rx_slot + kSmallSlotBytes).
CHONKENGINE_COMM_HD bool can_use_one_wqe(std::uint32_t one_wqe_bf_active,
                                         std::uint32_t slot,
                                         std::uint32_t bytes,
                                         bool use_dual_rail) noexcept {
    return (one_wqe_bf_active & kOneWqeSingleBit) != 0u && !use_dual_rail && slot < kSmallSlots &&
           bytes > 512u && (bytes & 15u) == 0u &&
           static_cast<std::size_t>(bytes) <= kSmallSlotBytes;
}

// Dual-rail 1-WQE 64B BlueFlame for small-slot collectives <= 256 KiB (T <= 32):
//   - Rail A writes [0, rail_a_bytes) right-aligned to rx_slot + kSmallRxDualATrailerOff with
//     8B trailer in dedicated never-payload-touched guard page A (rx_slot + kSmallRxDualATrailerOff).
//   - Rail B writes [rail_b_offset, bytes) right-aligned to rx_slot + kSmallSlotBytes with
//     8B trailer in never-payload-touched guard page B (rx_slot + kSmallSlotBytes).
CHONKENGINE_COMM_HD bool can_use_dual_one_wqe(std::uint32_t one_wqe_bf_active,
                                              std::uint32_t slot,
                                              std::uint32_t bytes,
                                              const DualRailSplit& split) noexcept {
    return (one_wqe_bf_active & kOneWqeDualBit) != 0u && split.use_dual_rail &&
           slot < kSmallSlots && bytes <= kDualOneWqeMaxBytes && (bytes & 15u) == 0u &&
           split.rail_a_bytes > 512u && split.rail_b_bytes > 512u &&
           static_cast<std::size_t>(split.rail_a_bytes) <= kSmallRxDualABytes;
}

// Single contiguous page-aligned slab layout registered once with CUDA and both RDMA MRs.
struct SlabLayout {
    std::size_t tx_small_offset  = 0;
    std::size_t rx_small_offset  = 0;
    std::size_t tx_large_offset  = 0;
    std::size_t rx_large_offset  = 0;
    std::size_t ring_offset      = 0;
    std::size_t trailer_a_offset = 0;
    std::size_t trailer_b_offset   = 0;
    std::size_t seq_state_offset   = 0;
    std::size_t ctrl_tx_offset     = 0;
    std::size_t ctrl_rx_offset     = 0;
    std::size_t ctrl_tail_offset   = 0;
    std::size_t ctrl_credit_offset = 0;
    std::size_t total_bytes        = 0;

    CHONKENGINE_COMM_HD std::size_t large_slot_offset(std::uint32_t slot) const noexcept {
        return (slot == kDsaPrefillExchangeSlot)
                   ? static_cast<std::size_t>(kLargeArSlots) * kLargeSlotBytes
                   : static_cast<std::size_t>(slot - kSmallSlots) * kLargeSlotBytes;
    }

    CHONKENGINE_COMM_HD std::size_t tx_offset(std::uint32_t slot) const noexcept {
        return slot < kSmallSlots
                   ? tx_small_offset + static_cast<std::size_t>(slot) * kSmallSlotBytes
                   : tx_large_offset + large_slot_offset(slot);
    }

    CHONKENGINE_COMM_HD std::size_t rx_offset(std::uint32_t slot) const noexcept {
        return slot < kSmallSlots
                   ? rx_small_offset + static_cast<std::size_t>(slot) * kSmallRxSlotStride
                   : rx_large_offset + large_slot_offset(slot);
    }

    CHONKENGINE_COMM_HD std::size_t trailer_a_offset_for(std::uint32_t slot) const noexcept {
        return trailer_a_offset + static_cast<std::size_t>(slot) * sizeof(SlotTrailer);
    }

    CHONKENGINE_COMM_HD std::size_t trailer_b_offset_for(std::uint32_t slot) const noexcept {
        return trailer_b_offset + static_cast<std::size_t>(slot) * sizeof(SlotTrailer);
    }

    CHONKENGINE_COMM_HD std::size_t ctrl_tx_offset_for(std::uint32_t slot) const noexcept {
        return ctrl_tx_offset + static_cast<std::size_t>(slot & kCtrlRingMask) * kCtrlSlotBytes;
    }

    CHONKENGINE_COMM_HD std::size_t ctrl_rx_offset_for(std::uint32_t slot) const noexcept {
        return ctrl_rx_offset + static_cast<std::size_t>(slot & kCtrlRingMask) * kCtrlSlotBytes;
    }

    CHONKENGINE_COMM_HD std::size_t ctrl_tail_offset_for(std::uint32_t slot) const noexcept {
        return ctrl_tail_offset + static_cast<std::size_t>(slot & kCtrlRingMask) * sizeof(SlotTrailer);
    }
};

CHONKENGINE_COMM_HD SlabLayout make_slab_layout() noexcept {
    SlabLayout l{};
    std::size_t off = 0;

    l.tx_small_offset = off;
    off += static_cast<std::size_t>(kSmallSlots) * kSmallSlotBytes;

    l.rx_small_offset = off;
    off += static_cast<std::size_t>(kSmallSlots) * kSmallRxSlotStride;

    l.tx_large_offset = off;
    off += kLargeBankBytes;

    l.rx_large_offset = off;
    off += kLargeBankBytes;

    l.ring_offset = align_up(off, kPageAlign);
    off           = l.ring_offset + static_cast<std::size_t>(kRingSize) * sizeof(RingCmd);

    l.trailer_a_offset = align_up(off, kPageAlign);
    off                = l.trailer_a_offset + static_cast<std::size_t>(kTotalSlots) * sizeof(SlotTrailer);

    l.trailer_b_offset = align_up(off, kPageAlign);
    off                = l.trailer_b_offset + static_cast<std::size_t>(kTotalSlots) * sizeof(SlotTrailer);

    l.seq_state_offset = align_up(off, kPageAlign);
    off                = l.seq_state_offset + sizeof(DeviceSeqState);

    l.ctrl_tx_offset = align_up(off, kPageAlign);
    off              = l.ctrl_tx_offset + static_cast<std::size_t>(kCtrlRingSlots) * kCtrlSlotBytes;

    l.ctrl_rx_offset = align_up(off, kPageAlign);
    off              = l.ctrl_rx_offset + static_cast<std::size_t>(kCtrlRingSlots) * kCtrlSlotBytes;

    l.ctrl_tail_offset = align_up(off, kPageAlign);
    off                = l.ctrl_tail_offset + static_cast<std::size_t>(kCtrlRingSlots) * sizeof(SlotTrailer);

    l.ctrl_credit_offset = align_up(off, kPageAlign);
    off                  = l.ctrl_credit_offset + sizeof(SlotTrailer);

    l.total_bytes = align_up(off, kPageAlign);
    return l;
}

// Total-order comparison for TopKPair matching kernels/common/score_id_order.cuh:
// higher logit wins; exact ties break by lower token_id.
CHONKENGINE_COMM_HD bool topk_pair_greater(const TopKPair& a, const TopKPair& b) noexcept {
    if (a.logit != b.logit) { return a.logit > b.logit; }
    return a.token_id < b.token_id;
}

// Host CPU reference oracle: merges rank-local and peer Top-K candidates into the global Top-K.
inline std::vector<TopKPair> merge_topk_pairs_cpu(const TopKPair* local_topk,
                                                  const TopKPair* peer_topk,
                                                  int k) {
    std::vector<TopKPair> merged;
    if (k <= 0) { return merged; }
    merged.reserve(static_cast<std::size_t>(k) * 2u);
    for (int i = 0; i < k; ++i) { merged.push_back(local_topk[i]); }
    for (int i = 0; i < k; ++i) { merged.push_back(peer_topk[i]); }
    std::sort(merged.begin(), merged.end(), topk_pair_greater);
    merged.resize(static_cast<std::size_t>(k));
    return merged;
}

} // namespace chonkengine::comm
