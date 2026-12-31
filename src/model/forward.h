#pragma once

// Complete Mistral 5 Nano forward composer (40 decoder blocks + final readout + lm_head +
// built-in 3-token MTP layer), supporting TP=1 and TP=2, single-sequence and continuous batching.

#include "comm/rdma_transport.h"
#include "core/model_dims.h"
#include "kernels/dsa/dsa.h"
#include "kernels/gdp/gdp.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "model/state.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace chonkengine::model {

enum class Pass : std::uint8_t {
    Prefill = 0,
    Decode  = 1,
    Verify  = 2,
};

struct StepIo {
    Pass pass                         = Pass::Prefill;
    std::int32_t T                    = 0;
    const std::int32_t* tokens        = nullptr;  // device [T]
    const std::int32_t* positions     = nullptr;  // device [T]
    std::int32_t active_slot          = 0;
    bool cold_start                   = false;
    std::int32_t last_position        = -1;       // host upper-bound pos for DSA indexer max_keys (<0 => capacity)
    const std::int32_t* block_table   = nullptr;  // device [max_pages_per_seq] (null => identity)

    // Batched decode / verify fields (B > 1 when batched == true):
    bool batched                      = false;
    std::int32_t B                    = 1;
    std::int32_t T_per_seq            = 1;
    const std::int32_t* active_slots  = nullptr;  // device [B]
    const std::int32_t* block_tables  = nullptr;  // device [B][max_pages_per_seq]
    std::int32_t max_pages_per_seq    = 0;

    // Packed multi-sequence prefill fields (packed == true):
    bool packed                       = false;
    kernels::GdpPackedSeqTable gdp_packed{};
    kernels::DsaPackedSeqTable dsa_packed{};

    // Speculative tree verify / parallel MTP branch descriptor (B == 1, device pointer):
    const kernels::SpecTreeDesc* tree = nullptr;

    // Vision injection (optional, Prefill only):
    const __nv_bfloat16* vision_embeds  = nullptr;  // device [vision_count][3072]
    const std::int32_t* vision_chunk_pos = nullptr; // device [vision_count]
    std::int32_t vision_count           = 0;

    // Optional in-pass GDP checkpoint inside a single-sequence prefill chunk (0 = disabled).
    std::int32_t gdp_ckpt_save_offset        = 0;
    std::int32_t gdp_ckpt_save_slot          = -1;

    // Output control:
    bool compute_logits                      = true;
    bool last_row_only                       = false;    // prefill: only compute lm_head for last row
    bool allow_screened_head                 = true;     // false whenever any row has a sampler logit mask
    const std::int32_t* force_exact_head_dev = nullptr;  // device flag inside captured graphs
    const std::uint32_t* exact_row_mask_dev  = nullptr;  // device bitmask: bit t == 1 => exact lm_head for row t
    bool gdp_anchor0_in_place                = false;    // verify: commit token 0 / tree root 0 in-place

    // Resumable block-boundary prefill slicing (`[block_begin, block_end)` within `[0, kLayers)`):
    // Default `[0, kLayers)` with null `slice_X` runs the un-sliced fast path directly on `ws.X`.
    // When `slice_X != nullptr`, trunk reads/writes the 3-stream WideRes state in `slice_X` so
    // interleaved decode steps on `ws.X` never disturb paused prefill activations.
    // When `slice_eagle_taps != nullptr`, copies `ws.norm_a` into `slice_eagle_taps[0..2]` at
    // `kEagle3TapLayers` (used both for sliced EAGLE-3 prefill and `--dump-eagle-features`).
    std::int32_t block_begin               = 0;
    std::int32_t block_end                 = dims::kLayers;
    __nv_bfloat16* slice_X                 = nullptr;
    __nv_bfloat16* const* slice_eagle_taps = nullptr;
};

struct ForwardContext {
    const ModelWeights* weights          = nullptr;
    ModelState* state                    = nullptr;
    Workspace* ws                        = nullptr;
    kernels::CublasLtContext* cublas     = nullptr;
    comm::RdmaTransport* comm            = nullptr;
    int tp_size                          = 1;
    int tp_rank                          = 0;
    kernels::Mxfp8LinearPath mxfp8_path  = kernels::Mxfp8LinearPath::Auto;
    cudaStream_t aux_stream              = nullptr;
};

// Kernel families the trunk dispatched to, counted at the dispatch site (host side, once per launch).
struct PathCounts {
    std::uint64_t dense_nvfp4 = 0;
    std::uint64_t dense_q5    = 0;
    std::uint64_t dense_e2m3  = 0;
    std::uint64_t dense_q6    = 0;
    std::uint64_t dense_mxfp8 = 0;
    std::uint64_t dense_bf16    = 0;
    std::uint64_t head_q2       = 0;
    std::uint64_t head_screened = 0;
    std::uint64_t moe_decode    = 0;
    std::uint64_t moe_prefill = 0;
    std::uint64_t dsa_sparse  = 0;
    std::uint64_t dsa_dense   = 0;
};

class Forward {
public:
    Forward() = default;
    explicit Forward(const ForwardContext& ctx);
    ~Forward();

    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    // Full 40-block trunk forward -> post-final-norm hidden states in ws.hidden [T][3072].
    // When io.compute_logits is true, also projects ws.hidden -> ws.logits.
    void run_trunk(const StepIo& io, cudaStream_t s, const kernels::HeadTiles* tiles = nullptr);

    // Project `rows` BF16 hidden vectors [rows][3072] through lm_head -> FP32 logits [rows][V/tp].
    void lm_head(const __nv_bfloat16* hidden, std::int32_t rows, float* logits, cudaStream_t s,
                 const kernels::HeadTiles* tiles = nullptr, bool allow_screened = true,
                 const std::int32_t* force_exact_dev = nullptr,
                 const std::uint32_t* exact_row_mask_dev = nullptr);
    void mtp_lm_head(const __nv_bfloat16* hidden, std::int32_t rows, float* logits, cudaStream_t s);

    // Run one built-in MTP step (mtp_layers.0):
    //   tokens [T] + prev_hidden [T][3072] at `positions` -> post-mtp_norm hidden in ws.mtp_hid.
    //   - cache_only: only populate MTP KV + indexer K cache (prompt warmup; skips attn+MoE!).
    //   - last_row_only: populate KV + indexer K for all T rows, then run attn+MoE+final_norm ONLY
    //     on terminal row(s) — row T-1 into ws.mtp_hid[0] when !batched, or all B terminal rows
    //     `b * T_per_seq + T_per_seq - 1` into ws.mtp_hid[0..B-1] when batched!
    //   - reuse_selected_from_prev: reuse ws.dsa_selected from d=0 (updating newest [pos-3..pos]
    //     positions via exact argmin eviction) to skip redundant long-context indexer scans.
    void run_mtp_step(const std::int32_t* tokens, const __nv_bfloat16* prev_hidden,
                      const std::int32_t* positions, std::int32_t T,
                      const std::int32_t* block_table, std::int32_t max_keys,
                      bool batched, std::int32_t B, std::int32_t T_per_seq,
                      const std::int32_t* block_tables, std::int32_t max_pages_per_seq,
                      cudaStream_t s, bool cache_only = false, bool last_row_only = false,
                      bool reuse_selected_from_prev = false,
                      const kernels::SpecTreeDesc* tree = nullptr,
                      const std::int32_t* moe_row_positions = nullptr);

    [[nodiscard]] const PathCounts& path_counts() const noexcept { return paths_; }

private:
    std::uint32_t pick_ar_slot(std::int32_t slot_id, std::size_t elems);
    std::uint32_t pick_exchange_slot(std::int32_t small_slot, std::size_t bytes,
                                     bool force_large = false);
    void dense(const __nv_bfloat16* x, std::int32_t T, const DenseWeight& w,
               const kernels::LinearEpilogueParams& ep, cudaStream_t s);
    void dense_norm_a(std::int32_t T, const DenseWeight& w,
                      const kernels::LinearEpilogueParams& ep, bool prequant_a, cudaStream_t s);
    void dense_bf16(const __nv_bfloat16* x, std::int32_t T, const kernels::Bf16Weight& w,
                    const kernels::LinearEpilogueParams& ep, cudaStream_t s);
    void allreduce_bf16(std::uint32_t slot, const __nv_bfloat16* in, __nv_bfloat16* out,
                        std::size_t elems, cudaStream_t s);

    void run_gdp(std::int32_t block_idx, const StepIo& io, cudaStream_t s,
                 __nv_bfloat16* defer_ar_dst = nullptr, bool prequant_a = false);
    void run_dsa_score_topk(std::int32_t cache_idx, const kernels::DsaIndexerCache& idx_cache,
                            const std::int32_t* positions, std::int32_t T, std::int32_t max_k,
                            const std::int32_t* block_table, bool batched, std::int32_t B,
                            std::int32_t T_per_seq, const std::int32_t* block_tables,
                            std::int32_t max_pages_per_seq, bool packed,
                            const kernels::DsaPackedSeqTable& dsa_packed, cudaStream_t s,
                            const kernels::SpecTreeDesc* tree = nullptr);
    void run_dsa(const DsaWeights& w, std::int32_t cache_idx, std::int32_t slot_id,
                 const __nv_bfloat16* x_in, __nv_bfloat16* out_buf, const StepIo& io,
                 cudaStream_t s, __nv_bfloat16* defer_ar_dst = nullptr, bool prequant_a = false,
                 bool reuse_selected_from_prev = false,
                 std::uint32_t* defer_ar_slot_out = nullptr, std::size_t defer_ar_elems = 0,
                 bool use_mtp_cached_nvfp4 = false, bool sp_precomputed_qkv_idx = false);
    [[nodiscard]] bool can_sp_prefill(const StepIo& io, bool prequant_a) const noexcept;
    void run_trunk_sp_prefill(const StepIo& io, cudaStream_t s, const kernels::HeadTiles* tiles);
    void run_moe_routed_partial(const MoeWeights& w, const __nv_bfloat16* shortcut_in,
                                __nv_bfloat16* lat_partial_dst, std::int32_t T, Pass pass,
                                cudaStream_t s, const std::int32_t* row_positions = nullptr);
    void run_moe_finish(const MoeWeights& w, std::int32_t slot_id, const __nv_bfloat16* ffn_in,
                        const __nv_bfloat16* y_lat, __nv_bfloat16* combined_out, std::int32_t T,
                        bool overlap, cudaStream_t s, bool prequant_a = false,
                        __nv_bfloat16* defer_ar_dst = nullptr, bool y_lat_already_normed = false,
                        bool is_mtp = false);

    ForwardContext ctx_{};
    PathCounts paths_{};
    cudaEvent_t fork_ev_           = nullptr;
    cudaEvent_t join_ev_           = nullptr;
    std::uint32_t large_ar_toggle_ = 0;
    bool dsa_tp_shard_             = true;
    bool sp_prefill_               = true;
    bool sp_weights_ready_         = false;
};

}  // namespace chonkengine::model
