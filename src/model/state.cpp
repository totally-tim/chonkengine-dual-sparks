#include "model/state.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>

namespace chonkengine::model {
namespace {

namespace k = chonkengine::kernels;
constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

struct StateLayout {
    std::int32_t capacity = 0;
    std::int32_t max_pages_per_seq = 0;
    std::int32_t kv_pages = 0;
    std::int32_t num_dsa = 0;
    std::size_t gdp_pool_off = 0, gdp_pool_sz = 0;
    std::size_t gdp_rec_off = 0, gdp_rec_sz = 0;
    std::size_t gdp_ctrl_off = 0;
    std::size_t gdp_ckpt_off = 0, gdp_ckpt_sz = 0;
    std::size_t ckpt_hid_off = 0, ckpt_hid_sz = 0;
    std::size_t bt_off = 0, bt_sz = 0;
    std::vector<std::size_t> kv_off, kv_sz, idx_off, idx_sz;
    std::size_t total = 0;

    static StateLayout compute(const StateOptions& opt) {
        StateLayout L;
        L.max_pages_per_seq = (opt.max_context + k::kDsaPageTokens - 1) / k::kDsaPageTokens;
        L.capacity          = L.max_pages_per_seq * k::kDsaPageTokens;
        L.kv_pages          = (opt.kv_pages > 0) ? opt.kv_pages : L.max_pages_per_seq;
        L.num_dsa           = opt.has_mtp ? kDsaCaches : dims::kDsaLayers;

        std::size_t off = 0;
        auto take = [&](std::size_t sz) {
            off = align256(off);
            const std::size_t r = off;
            off += sz;
            return r;
        };

        L.gdp_pool_sz  = k::gdp_state_pool_bytes(opt.max_running, opt.tp_size);
        L.gdp_pool_off = take(L.gdp_pool_sz);
        L.gdp_rec_sz   = k::gdp_records_bytes(opt.tp_size, opt.max_running);
        L.gdp_rec_off  = take(L.gdp_rec_sz);
        L.gdp_ctrl_off = take(sizeof(k::GdpStepControl));
        L.gdp_ckpt_sz  = k::gdp_checkpoint_pool_bytes(opt.gdp_ckpt_slots, opt.tp_size);
        L.gdp_ckpt_off = take(L.gdp_ckpt_sz);
        L.ckpt_hid_sz  = static_cast<std::size_t>(opt.gdp_ckpt_slots) * dims::kHidden * sizeof(__nv_bfloat16);
        L.ckpt_hid_off = take(L.ckpt_hid_sz);
        L.bt_sz        = static_cast<std::size_t>(opt.max_running) * L.max_pages_per_seq * sizeof(std::int32_t);
        L.bt_off       = take(L.bt_sz);

        L.kv_off.resize(L.num_dsa);
        L.kv_sz.resize(L.num_dsa);
        L.idx_off.resize(L.num_dsa);
        L.idx_sz.resize(L.num_dsa);
        for (int i = 0; i < L.num_dsa; ++i) {
            // Trunk DSA layers 0..7 use options.kv_format (fp8_ds_mla default); MTP layer 8 honors
            // options.mtp_kv_format (BF16 default matching params.json mtp.dsa.fp8_kv_cache=false).
            const k::DsaKvFormat fmt = (i == kMtpCache) ? opt.mtp_kv_format : opt.kv_format;
            L.kv_sz[i]   = k::dsa_kv_layer_bytes(fmt, L.kv_pages);
            L.kv_off[i]  = take(L.kv_sz[i]);
            L.idx_sz[i]  = k::dsa_indexer_cache_bytes(L.kv_pages);
            L.idx_off[i] = take(L.idx_sz[i]);
        }
        L.total = align256(off);
        return L;
    }
};

}  // namespace

std::size_t ModelState::device_bytes(const StateOptions& options) {
    return StateLayout::compute(options).total;
}

ModelState::ModelState(const StateOptions& options, void* memory) : options_(options) {
    const StateLayout L = StateLayout::compute(options);
    capacity_          = L.capacity;
    max_pages_per_seq_ = L.max_pages_per_seq;
    kv_pages_          = L.kv_pages;
    kv_pool_tokens_    = L.kv_pages * k::kDsaPageTokens;
    max_running_       = options.max_running;
    num_dsa_caches_    = L.num_dsa;
    bytes_             = L.total;

    if (memory != nullptr) {
        base_ = static_cast<std::uint8_t*>(memory);
    } else {
        buffer_ = DeviceBuffer(bytes_);
        base_   = static_cast<std::uint8_t*>(buffer_.p);
        CUDA_CHECK(cudaMemset(base_, 0, bytes_));
    }

    gdp_pool_    = k::gdp_state_pool_bind(base_ + L.gdp_pool_off, L.gdp_pool_sz, max_running_, options.tp_size);
    gdp_records_ = k::gdp_records_bind(base_ + L.gdp_rec_off, L.gdp_rec_sz, options.tp_size, max_running_);
    gdp_control_ = reinterpret_cast<k::GdpStepControl*>(base_ + L.gdp_ctrl_off);
    if (options.gdp_ckpt_slots > 0) {
        gdp_ckpt_pool_ = k::gdp_checkpoint_pool_bind(base_ + L.gdp_ckpt_off, L.gdp_ckpt_sz,
                                                     options.gdp_ckpt_slots, options.tp_size);
        ckpt_hidden_dev_ = reinterpret_cast<__nv_bfloat16*>(base_ + L.ckpt_hid_off);
    }
    block_tables_dev_ = reinterpret_cast<std::int32_t*>(base_ + L.bt_off);
    CUDA_CHECK(cudaMemset(block_tables_dev_, 0xFF, L.bt_sz));
    slot_valid_pages_.assign(static_cast<std::size_t>(max_running_), 0);

    dsa_.resize(static_cast<std::size_t>(num_dsa_caches_));
    for (int i = 0; i < num_dsa_caches_; ++i) {
        const k::DsaKvFormat fmt = (i == kMtpCache) ? options.mtp_kv_format : options.kv_format;
        dsa_[i].kv      = k::dsa_kv_cache_bind(fmt, base_ + L.kv_off[i], L.kv_sz[i], kv_pages_);
        dsa_[i].indexer = k::dsa_indexer_cache_bind(base_ + L.idx_off[i], L.idx_sz[i], kv_pages_);
    }
}

void ModelState::reset(cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(gdp_pool_.recurrent, 0,
                               static_cast<std::size_t>(max_running_) *
                                   k::gdp_state_slot_recurrent_bytes(options_.tp_size),
                               stream));
    CUDA_CHECK(cudaMemsetAsync(gdp_pool_.conv, 0,
                               static_cast<std::size_t>(max_running_) *
                                   k::gdp_state_slot_conv_bytes(options_.tp_size),
                               stream));
    k::GdpStepControl zero{};
    CUDA_CHECK(cudaMemcpyAsync(gdp_control_, &zero, sizeof(zero), cudaMemcpyHostToDevice, stream));
}

void ModelState::save_checkpoint(std::int32_t active_slot, std::int32_t ckpt_slot,
                                 cudaStream_t stream) {
    k::gdp_checkpoint_save_bf16(gdp_pool_, active_slot, gdp_ckpt_pool_, ckpt_slot, stream);
}

void ModelState::restore_checkpoint(std::int32_t ckpt_slot, std::int32_t active_slot,
                                    cudaStream_t stream) {
    k::gdp_checkpoint_restore_bf16(gdp_ckpt_pool_, ckpt_slot, gdp_pool_, active_slot, stream);
}

void ModelState::clear_active_slot(std::int32_t active_slot, cudaStream_t stream) {
    const std::size_t r_bytes = k::gdp_state_slot_recurrent_bytes(options_.tp_size);
    const std::size_t c_bytes = k::gdp_state_slot_conv_bytes(options_.tp_size);
    CUDA_CHECK(cudaMemsetAsync(
        reinterpret_cast<std::uint8_t*>(gdp_pool_.recurrent) + static_cast<std::size_t>(active_slot) * r_bytes,
        0, r_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(
        reinterpret_cast<std::uint8_t*>(gdp_pool_.conv) + static_cast<std::size_t>(active_slot) * c_bytes,
        0, c_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(block_table_slot(active_slot), 0xFF,
                               static_cast<std::size_t>(max_pages_per_seq_) * sizeof(std::int32_t),
                               stream));
    if (active_slot >= 0 && active_slot < max_running_) {
        slot_valid_pages_[static_cast<std::size_t>(active_slot)] = 0;
    }
}

void ModelState::upload_block_table(std::int32_t active_slot, std::span<const std::int32_t> pages,
                                    std::int32_t start_logical_page, cudaStream_t stream) {
    if (pages.empty()) return;
    CUDA_CHECK(cudaMemcpyAsync(block_table_slot(active_slot) + start_logical_page, pages.data(),
                               pages.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    if (active_slot >= 0 && active_slot < max_running_) {
        const std::int32_t end_p = start_logical_page + static_cast<std::int32_t>(pages.size());
        auto& vp                 = slot_valid_pages_[static_cast<std::size_t>(active_slot)];
        vp                       = (start_logical_page == 0) ? end_p : std::max(vp, end_p);
    }
}

std::int32_t ModelState::slot_valid_pages(std::int32_t active_slot) const noexcept {
    if (active_slot < 0 || active_slot >= max_running_) return 0;
    return slot_valid_pages_[static_cast<std::size_t>(active_slot)];
}

float* ModelState::gdp_recurrent(std::int32_t gdp_layer, std::int32_t active_slot) const {
    return k::gdp_recurrent_state(gdp_pool_, active_slot, gdp_layer);
}

__nv_bfloat16* ModelState::gdp_conv(std::int32_t gdp_layer, std::int32_t active_slot) const {
    return k::gdp_conv_state(gdp_pool_, active_slot, gdp_layer);
}

std::int32_t* ModelState::block_table_slot(std::int32_t active_slot) const {
    return block_tables_dev_ + static_cast<std::size_t>(active_slot) * max_pages_per_seq_;
}

__nv_bfloat16* ModelState::ckpt_last_hidden(std::int32_t ckpt_slot) const {
    if (!ckpt_hidden_dev_ || ckpt_slot < 0 || ckpt_slot >= options_.gdp_ckpt_slots) {
        throw std::out_of_range("ModelState::ckpt_last_hidden: ckpt_slot out of range");
    }
    return ckpt_hidden_dev_ + static_cast<std::size_t>(ckpt_slot) * dims::kHidden;
}

}  // namespace chonkengine::model
