#pragma once

// Persistent device state for Mistral 5 Nano:
//   - Active per-slot FP32 GDP recurrent + BF16 conv state & verify records (32 GDP layers, max_running slots)
//   - Optional BF16 GDP radix checkpoint pool (`gdp_ckpt_slots` slots, 7.55 MiB/slot/rank at TP=2)
//   - Paged DSA KV caches + paged FP8 indexer caches (8 trunk DSA layers + 1 MTP DSA layer = 9 caches)
//   - Per-slot physical KV block tables ([max_running][max_pages_per_seq])

#include "core/arena.h"
#include "kernels/dsa/dsa.h"
#include "kernels/gdp/gdp.h"

#define CHONKENGINE_STATE_MTP_KV_FORMAT 1
#define CHONKENGINE_HAS_MTP_KV_FORMAT 1

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace chonkengine::model {

inline constexpr std::int32_t kDsaCaches = dims::kDsaLayers + 1;  // 8 trunk + 1 MTP = 9
inline constexpr std::int32_t kMtpCache  = dims::kDsaLayers;      // 8

struct StateOptions {
    std::int32_t max_context            = 1048576;
    kernels::DsaKvFormat kv_format      = kernels::DsaKvFormat::Fp8;
    // Checkpoint params.json configures MTP DSA KV in BF16 (`mtp.dsa.fp8_kv_cache = false`).
    kernels::DsaKvFormat mtp_kv_format  = kernels::DsaKvFormat::BF16;
    bool has_mtp                        = true;
    std::int32_t tp_size                = 1;
    std::int32_t max_running            = 1;
    std::int32_t kv_pages               = 0;  // 0 = max_context / 64
    std::int32_t gdp_ckpt_slots         = 0;
};

struct DsaLayerState {
    kernels::DsaKvCache kv;
    kernels::DsaIndexerCache indexer;
};

class ModelState {
public:
    static std::size_t device_bytes(const StateOptions& options);

    explicit ModelState(const StateOptions& options, void* memory = nullptr);
    ModelState(const ModelState&)            = delete;
    ModelState& operator=(const ModelState&) = delete;

    void reset(cudaStream_t stream);
    void save_checkpoint(std::int32_t active_slot, std::int32_t ckpt_slot, cudaStream_t stream);
    void restore_checkpoint(std::int32_t ckpt_slot, std::int32_t active_slot, cudaStream_t stream);
    void clear_active_slot(std::int32_t active_slot, cudaStream_t stream);
    void upload_block_table(std::int32_t active_slot, std::span<const std::int32_t> pages,
                            std::int32_t start_logical_page, cudaStream_t stream);

    [[nodiscard]] std::int32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::int32_t max_pages_per_seq() const noexcept { return max_pages_per_seq_; }
    [[nodiscard]] std::int32_t kv_pages() const noexcept { return kv_pages_; }
    [[nodiscard]] std::int32_t kv_pool_tokens() const noexcept { return kv_pool_tokens_; }
    [[nodiscard]] std::int32_t tp_size() const noexcept { return options_.tp_size; }
    [[nodiscard]] std::int32_t max_running() const noexcept { return max_running_; }
    [[nodiscard]] std::int32_t gdp_ckpt_slots() const noexcept { return options_.gdp_ckpt_slots; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] kernels::DsaKvFormat kv_format() const noexcept { return options_.kv_format; }
    [[nodiscard]] kernels::DsaKvFormat mtp_kv_format() const noexcept { return options_.mtp_kv_format; }

    [[nodiscard]] const kernels::GdpStatePool& gdp_pool() const noexcept { return gdp_pool_; }
    [[nodiscard]] const kernels::GdpRecords& gdp_records() const noexcept { return gdp_records_; }
    [[nodiscard]] kernels::GdpStepControl* gdp_control() const noexcept { return gdp_control_; }
    [[nodiscard]] float* gdp_recurrent(std::int32_t gdp_layer, std::int32_t active_slot = 0) const;
    [[nodiscard]] __nv_bfloat16* gdp_conv(std::int32_t gdp_layer, std::int32_t active_slot = 0) const;

    [[nodiscard]] std::int32_t num_dsa_caches() const noexcept { return num_dsa_caches_; }
    [[nodiscard]] const DsaLayerState& dsa(std::int32_t cache) const {
        return dsa_.at(static_cast<std::size_t>(cache));
    }
    [[nodiscard]] kernels::DsaTreeCommitCaches trunk_dsa_commit_caches() const noexcept {
        kernels::DsaTreeCommitCaches c{};
        const std::int32_t n =
            (num_dsa_caches_ < dims::kDsaLayers) ? num_dsa_caches_ : dims::kDsaLayers;
        c.num_layers = n;
        for (std::int32_t i = 0; i < n; ++i) {
            c.kv[i]      = dsa_[static_cast<std::size_t>(i)].kv;
            c.indexer[i] = dsa_[static_cast<std::size_t>(i)].indexer;
        }
        return c;
    }
    [[nodiscard]] std::int32_t* block_tables_dev() const noexcept { return block_tables_dev_; }
    [[nodiscard]] std::int32_t* block_table_slot(std::int32_t active_slot) const;
    [[nodiscard]] std::int32_t slot_valid_pages(std::int32_t active_slot) const noexcept;

    [[nodiscard]] const kernels::GdpCheckpointPool& gdp_ckpt_pool() const noexcept {
        return gdp_ckpt_pool_;
    }
    [[nodiscard]] __nv_bfloat16* ckpt_last_hidden(std::int32_t ckpt_slot) const;

private:
    StateOptions options_;
    std::int32_t capacity_          = 0;
    std::int32_t max_pages_per_seq_ = 0;
    std::int32_t kv_pages_          = 0;
    std::int32_t kv_pool_tokens_    = 0;
    std::int32_t max_running_       = 1;
    std::int32_t num_dsa_caches_    = kDsaCaches;
    DeviceBuffer buffer_;
    std::uint8_t* base_ = nullptr;
    std::size_t bytes_  = 0;

    kernels::GdpStatePool gdp_pool_{};
    kernels::GdpRecords gdp_records_{};
    kernels::GdpStepControl* gdp_control_ = nullptr;
    kernels::GdpCheckpointPool gdp_ckpt_pool_{};
    __nv_bfloat16* ckpt_hidden_dev_ = nullptr;
    std::vector<DsaLayerState> dsa_;
    std::int32_t* block_tables_dev_ = nullptr;
    std::vector<std::int32_t> slot_valid_pages_;
};

}  // namespace chonkengine::model
