#pragma once

#include <cerrno>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace chonkengine::comm {

inline constexpr int kAutoGidIndex                  = -1;
inline constexpr int kMaxGidIndex                   = 255;
inline constexpr int kDefaultDualRailThresholdBytes = 16384;

inline int parse_gid_index(std::string_view text) {
    if (text == "auto" || text == "AUTO") { return kAutoGidIndex; }
    if (text.empty()) {
        throw std::invalid_argument("invalid GID index (expected 'auto' or 0..255): empty");
    }
    const std::string copy(text);
    char* end        = nullptr;
    errno            = 0;
    const long value = std::strtol(copy.c_str(), &end, 10);
    if (errno == ERANGE || end == copy.c_str() || *end != '\0' || value < 0 ||
        value > kMaxGidIndex) {
        throw std::invalid_argument("invalid GID index (expected 'auto' or 0..255): " + copy);
    }
    return static_cast<int>(value);
}

inline int parse_dual_rail_threshold_bytes(std::string_view text) {
    if (text.empty()) {
        throw std::invalid_argument("invalid CHONKENGINE_DUAL_RAIL_THRESHOLD (expected >= 0 bytes): empty");
    }
    const std::string copy(text);
    char* end             = nullptr;
    errno                 = 0;
    const long long value = std::strtoll(copy.c_str(), &end, 10);
    if (errno == ERANGE || end == copy.c_str() || *end != '\0' || value < 0 ||
        value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(
            "invalid CHONKENGINE_DUAL_RAIL_THRESHOLD (expected >= 0 bytes): " + copy);
    }
    return static_cast<int>(value);
}

inline int resolve_dual_rail_threshold_bytes(int configured) {
    const char* env = std::getenv("CHONKENGINE_DUAL_RAIL_THRESHOLD");
    if (env == nullptr || *env == '\0') { return configured; }
    return parse_dual_rail_threshold_bytes(env);
}

struct TpConfig {
    int rank                        = 0;
    int world_size                  = 1;
    std::string master_addr         = "192.168.100.10";
    int master_port                 = 29550;
    std::string rail_a_dev          = "rocep1s0f0";
    std::string rail_b_dev          = "roceP2p1s0f0";
    int gid_index                   = kAutoGidIndex;
    int proxy_cpu                   = 5;
    int dual_rail_threshold_bytes   = kDefaultDualRailThresholdBytes;
    bool allow_single_rail_fallback = true;

    [[nodiscard]] bool is_distributed() const noexcept { return world_size > 1; }
    [[nodiscard]] int peer_rank() const noexcept { return world_size == 2 ? (1 - rank) : 0; }
};

inline void validate_tp_config(const TpConfig& cfg) {
    if (cfg.world_size != 1 && cfg.world_size != 2) {
        throw std::invalid_argument("TpConfig: world_size must be 1 or 2, got " +
                                    std::to_string(cfg.world_size));
    }
    if (cfg.rank < 0 || cfg.rank >= cfg.world_size) {
        throw std::invalid_argument("TpConfig: rank " + std::to_string(cfg.rank) +
                                    " out of range for world_size " +
                                    std::to_string(cfg.world_size));
    }
    if (cfg.world_size == 2) {
        if (cfg.master_addr.empty()) {
            throw std::invalid_argument("TpConfig: master_addr must not be empty for TP=2");
        }
        if (cfg.master_port <= 0 || cfg.master_port > 65535) {
            throw std::invalid_argument("TpConfig: master_port out of range: " +
                                        std::to_string(cfg.master_port));
        }
        if (cfg.rail_a_dev.empty()) {
            throw std::invalid_argument("TpConfig: rail_a_dev must not be empty for TP=2");
        }
        if (cfg.gid_index < kAutoGidIndex || cfg.gid_index > kMaxGidIndex) {
            throw std::invalid_argument("TpConfig: gid_index must be -1 (auto) or in [0,255]");
        }
        if (cfg.dual_rail_threshold_bytes < 0) {
            throw std::invalid_argument("TpConfig: dual_rail_threshold_bytes must be non-negative");
        }
    }
}

} // namespace chonkengine::comm
