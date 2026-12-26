#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>

namespace chonkengine::comm {

enum class GidType : std::uint8_t {
    Unknown = 0,
    Other   = 1,
    RoceV2  = 2,
};

struct GidEntry {
    int index = -1;
    std::array<std::uint8_t, 16> raw{};
    GidType type = GidType::Unknown;
};

inline bool is_zero_gid(std::span<const std::uint8_t, 16> raw) noexcept {
    for (std::uint8_t b : raw) {
        if (b != 0u) { return false; }
    }
    return true;
}

// RFC 4291 IPv4-mapped IPv6 GID: ::ffff:a.b.c.d with non-zero IPv4 address.
inline bool is_ipv4_mapped_gid(std::span<const std::uint8_t, 16> raw) noexcept {
    for (int i = 0; i < 10; ++i) {
        if (raw[static_cast<std::size_t>(i)] != 0u) { return false; }
    }
    if (raw[10] != 0xffu || raw[11] != 0xffu) { return false; }
    return (raw[12] | raw[13] | raw[14] | raw[15]) != 0u;
}

inline bool is_ipv4_loopback_gid(std::span<const std::uint8_t, 16> raw) noexcept {
    return is_ipv4_mapped_gid(raw) && raw[12] == 127u;
}

inline bool is_ipv4_link_local_gid(std::span<const std::uint8_t, 16> raw) noexcept {
    return is_ipv4_mapped_gid(raw) && raw[12] == 169u && raw[13] == 254u;
}

inline bool gid_family_compatible(std::span<const std::uint8_t, 16> a,
                                  std::span<const std::uint8_t, 16> b) noexcept {
    return is_ipv4_mapped_gid(a) == is_ipv4_mapped_gid(b);
}

inline std::string format_gid(std::span<const std::uint8_t, 16> raw) {
    char buf[64]{};
    if (is_ipv4_mapped_gid(raw)) {
        std::snprintf(buf, sizeof(buf), "::ffff:%u.%u.%u.%u",
                      static_cast<unsigned>(raw[12]), static_cast<unsigned>(raw[13]),
                      static_cast<unsigned>(raw[14]), static_cast<unsigned>(raw[15]));
        return buf;
    }
    std::snprintf(buf, sizeof(buf),
                  "%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x",
                  raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                  raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15]);
    return buf;
}

// Selects the best verified RoCEv2 GID index from a port's GID table:
//   1. First non-zero RoCEv2 IPv4-mapped GID (non-loopback, non-169.254.x.x).
//   2. First non-zero RoCEv2 IPv4-mapped GID (non-loopback, allowing 169.254.x.x link-local).
//   3. First non-zero RoCEv2 GID (pure-IPv6 RoCEv2 fallback).
// Never selects unverified (GidType::Unknown) or non-RoCEv2 entries, avoiding silent RoCEv1
// mismatches when metadata is unavailable. Returns -1 when no verified RoCEv2 GID exists.
inline int select_rocev2_gid_index(std::span<const GidEntry> entries) noexcept {
    int best_ipv4_ll = -1;
    int best_ipv6    = -1;

    for (const auto& e : entries) {
        if (e.index < 0 || e.index > 255 || is_zero_gid(e.raw)) { continue; }
        if (e.type != GidType::RoceV2) { continue; }
        if (is_ipv4_loopback_gid(e.raw)) { continue; }
        if (is_ipv4_mapped_gid(e.raw)) {
            if (!is_ipv4_link_local_gid(e.raw)) { return e.index; }
            if (best_ipv4_ll < 0) { best_ipv4_ll = e.index; }
        } else if (best_ipv6 < 0) {
            best_ipv6 = e.index;
        }
    }

    if (best_ipv4_ll >= 0) { return best_ipv4_ll; }
    return best_ipv6;
}

} // namespace chonkengine::comm
