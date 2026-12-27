#pragma once

// NoPE DSA Sparse MQA + Per-Token FP8 Lightning Indexer kernels for Mistral 5 Nano:
//   - 8 trunk DSA layers + 1 MTP DSA layer (all default to fp8_ds_mla KV cache: 528 B/tok/layer)
//   - 16 Q heads (8/rank at TP=2), 1 MQA KV head (replicated), head_dim = 256, scale = 1/16, NoPE
//   - Per-token FP8 indexer: 4 heads x 128, LayerNorm on q_input (3072) and k (128), topk = 2048
//   - 64-token paged KV and indexer caches (matching RadixTree page size = 64).

#include "core/model_dims.h"
#include "kernels/common/spec_tree.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace chonkengine::comm { struct TopKPair; }

namespace chonkengine::kernels {

inline constexpr std::int32_t kDsaPageTokens = 64;

enum class DsaKvFormat : std::int32_t {
    Fp8  = 0,  // native fp8_ds_mla: 528 B/tok ([K_e4m3(256) | V_e4m3(256) | 4x FP32 UE8M0 scales])
    BF16 = 1,  // full precision: 1024 B/tok ([K_bf16(512) | V_bf16(512)])
};

struct DsaKvCache {
    DsaKvFormat format          = DsaKvFormat::Fp8;
    std::int32_t num_pages      = 0;
    std::int32_t capacity_tokens = 0;  // num_pages * 64
    void* k                     = nullptr;  // [pages][64][256] E4M3 or BF16
    void* v                     = nullptr;  // [pages][64][256] E4M3 or BF16
    float* k_scale              = nullptr;  // [pages][64][2] FP32 (Fp8 only)
    float* v_scale              = nullptr;  // [pages][64][2] FP32 (Fp8 only)
};

// Paged per-token FP8 indexer key cache (132 B/tok/layer):
//   k_fp8   [pages][64][128] E4M3FN
//   k_scale [pages][64]      FP32 UE8M0 power-of-two scale
struct DsaIndexerCache {
    std::int32_t num_pages = 0;
    std::uint8_t* k_fp8    = nullptr;
    float* k_scale         = nullptr;
};

std::size_t dsa_kv_bytes_per_token(DsaKvFormat format);
std::size_t dsa_kv_layer_bytes(DsaKvFormat format, std::int32_t num_pages);
DsaKvCache dsa_kv_cache_bind(DsaKvFormat format, void* base, std::size_t bytes,
                             std::int32_t num_pages);

std::size_t dsa_indexer_cache_bytes(std::int32_t num_pages);
DsaIndexerCache dsa_indexer_cache_bind(void* base, std::size_t bytes, std::int32_t num_pages);

// -----------------------------------------------------------------------------
// Packed multi-sequence descriptor for prefill.
// -----------------------------------------------------------------------------
inline constexpr std::int32_t kDsaMaxPackedSeqs = 32;

struct DsaPackedSeqDesc {
    std::int32_t offset             = 0;
    std::int32_t length             = 0;
    std::int32_t start_pos          = 0;
    const std::int32_t* block_table = nullptr;
};

struct DsaPackedSeqTable {
    DsaPackedSeqDesc seqs[kDsaMaxPackedSeqs];
    std::int32_t num_seqs = 0;
};

// -----------------------------------------------------------------------------
// 1. LayerNorm(3072, eps=1e-6) for indexer q_input_norm (+ fused MXFP8 quant).
// -----------------------------------------------------------------------------
void dsa_layernorm_3072(const __nv_bfloat16* x, const float* weight, const float* bias,
                        std::int32_t T, __nv_bfloat16* out, cudaStream_t stream);

void dsa_layernorm_3072_mxfp8(const __nv_bfloat16* x, const float* weight, const float* bias,
                              std::int32_t T, std::uint8_t* codes_out, std::uint8_t* scales_out,
                              cudaStream_t stream);

// Race-free in-place gather of batched terminal rows `b * T_per_seq + (T_per_seq - 1)` -> `b`
// for fused batched MTP Depth-0 (`batched=true && last_row_only=true`, B <= 32, T_per_seq >= 2).
void dsa_gather_batched_last_rows(__nv_bfloat16* mtp_res, __nv_bfloat16* norm_a,
                                  __nv_bfloat16* dsa_qkv, std::int32_t qkv_ld,
                                  __nv_bfloat16* idx_kw, const std::int32_t* pos_in,
                                  std::int32_t* pos_out, std::int32_t B, std::int32_t T_per_seq,
                                  cudaStream_t stream);

// -----------------------------------------------------------------------------
// 2. KV append (from qkv [T][q_dim + 256 + 256]).
// -----------------------------------------------------------------------------
void dsa_kv_append(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_dim,
                   const std::int32_t* positions, std::int32_t T, cudaStream_t stream,
                   const std::int32_t* block_table = nullptr);

void dsa_kv_append_batched(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_dim,
                           const std::int32_t* positions, const std::int32_t* block_tables,
                           std::int32_t max_pages_per_seq, std::int32_t B, std::int32_t T_per_seq,
                           cudaStream_t stream);

void dsa_kv_append_packed(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_dim,
                          const std::int32_t* positions, const DsaPackedSeqTable& table,
                          cudaStream_t stream);

// -----------------------------------------------------------------------------
// 3. Indexer prepare (quantize Q + scale weights + LayerNorm K + FP8 quant + paged write).
// -----------------------------------------------------------------------------
void dsa_indexer_prepare(const __nv_bfloat16* q_bf16, const __nv_bfloat16* kw_bf16,
                         const float* k_norm_w, const float* k_norm_b,
                         const std::int32_t* positions, std::int32_t T,
                         const DsaIndexerCache& cache, std::uint8_t* q_fp8_out,
                         float* w_eff_out, cudaStream_t stream,
                         const std::int32_t* block_table = nullptr);

void dsa_indexer_prepare_batched(const __nv_bfloat16* q_bf16, const __nv_bfloat16* kw_bf16,
                                 const float* k_norm_w, const float* k_norm_b,
                                 const std::int32_t* positions, const std::int32_t* block_tables,
                                 std::int32_t max_pages_per_seq, std::int32_t B,
                                 std::int32_t T_per_seq, const DsaIndexerCache& cache,
                                 std::uint8_t* q_fp8_out, float* w_eff_out, cudaStream_t stream);

void dsa_indexer_prepare_packed(const __nv_bfloat16* q_bf16, const __nv_bfloat16* kw_bf16,
                                const float* k_norm_w, const float* k_norm_b,
                                const std::int32_t* positions, const DsaPackedSeqTable& table,
                                const DsaIndexerCache& cache, std::uint8_t* q_fp8_out,
                                float* w_eff_out, cudaStream_t stream);

// Fused KV append + Indexer prepare (single launch sharing positions[] & block_table[] lookup).
void dsa_kv_and_indexer_prepare(const DsaKvCache& kv_cache, const __nv_bfloat16* qkv,
                                std::int32_t q_dim, const __nv_bfloat16* q_bf16,
                                const __nv_bfloat16* kw_bf16, const float* k_norm_w,
                                const float* k_norm_b, const std::int32_t* positions,
                                std::int32_t T, const DsaIndexerCache& idx_cache,
                                std::uint8_t* q_fp8_out, float* w_eff_out, cudaStream_t stream,
                                const std::int32_t* block_table = nullptr);

void dsa_kv_and_indexer_prepare_batched(
    const DsaKvCache& kv_cache, const __nv_bfloat16* qkv, std::int32_t q_dim,
    const __nv_bfloat16* q_bf16, const __nv_bfloat16* kw_bf16, const float* k_norm_w,
    const float* k_norm_b, const std::int32_t* positions, const std::int32_t* block_tables,
    std::int32_t max_pages_per_seq, std::int32_t B, std::int32_t T_per_seq,
    const DsaIndexerCache& idx_cache, std::uint8_t* q_fp8_out, float* w_eff_out,
    cudaStream_t stream);

void dsa_kv_and_indexer_prepare_packed(
    const DsaKvCache& kv_cache, const __nv_bfloat16* qkv, std::int32_t q_dim,
    const __nv_bfloat16* q_bf16, const __nv_bfloat16* kw_bf16, const float* k_norm_w,
    const float* k_norm_b, const std::int32_t* positions, const DsaPackedSeqTable& table,
    const DsaIndexerCache& idx_cache, std::uint8_t* q_fp8_out, float* w_eff_out,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// 4. Indexer scoring + exact top-2048 selection (single, batched, packed, & TP=2 split).
// -----------------------------------------------------------------------------
// (score, global_pos) pair for rank-local even/odd page-sharded top-2048 exchange.
// Binary- and alignment-compatible with comm::TopKPair ({float, int32_t}).
struct alignas(8) DsaScorePos {
    float score;
    std::int32_t pos;
};
static_assert(sizeof(DsaScorePos) == 8 && alignof(DsaScorePos) == 8);

std::size_t dsa_indexer_workspace_bytes(std::int32_t max_tokens, std::int32_t max_context);

void dsa_indexer_score_topk(const std::uint8_t* q_fp8, const float* w_eff,
                            const DsaIndexerCache& cache, const std::int32_t* positions,
                            std::int32_t T, std::int32_t max_keys, void* workspace,
                            std::size_t workspace_bytes, std::int32_t* selected_out,
                            std::int32_t* counts_out, cudaStream_t stream,
                            const std::int32_t* block_table = nullptr,
                            const SpecTreeDesc* tree = nullptr);

void dsa_indexer_score_topk_batched(const std::uint8_t* q_fp8, const float* w_eff,
                                    const DsaIndexerCache& cache, const std::int32_t* positions,
                                    const std::int32_t* block_tables, std::int32_t max_pages_per_seq,
                                    std::int32_t B, std::int32_t T_per_seq, std::int32_t max_keys,
                                    void* workspace, std::size_t workspace_bytes,
                                    std::int32_t* selected_out, std::int32_t* counts_out,
                                    cudaStream_t stream);

void dsa_indexer_score_topk_packed(const std::uint8_t* q_fp8, const float* w_eff,
                                   const DsaIndexerCache& cache, const std::int32_t* positions,
                                   const DsaPackedSeqTable& table, std::int32_t max_keys,
                                   void* workspace, std::size_t workspace_bytes,
                                   std::int32_t* selected_out, std::int32_t* counts_out,
                                   cudaStream_t stream);

// Rank-local even/odd logical-page sharded scoring + exact local top-2048 extraction (tp_rank in {0, 1}).
// Writes up to 2048 (score, global_pos) pairs per query row into `local_pairs_out` ([T][2048]).
// Dense queries (pos + 1 <= 2048) are skipped; rows with 2048 < pos + 1 <= 4096 emit all local keys.
void dsa_indexer_score_topk_sharded(const std::uint8_t* q_fp8, const float* w_eff,
                                    const DsaIndexerCache& cache, const std::int32_t* positions,
                                    std::int32_t T, std::int32_t max_keys, int tp_rank,
                                    void* workspace, std::size_t workspace_bytes,
                                    DsaScorePos* local_pairs_out, cudaStream_t stream,
                                    const std::int32_t* block_table = nullptr,
                                    const SpecTreeDesc* tree = nullptr);

void dsa_indexer_score_topk_sharded_batched(const std::uint8_t* q_fp8, const float* w_eff,
                                            const DsaIndexerCache& cache,
                                            const std::int32_t* positions,
                                            const std::int32_t* block_tables,
                                            std::int32_t max_pages_per_seq, std::int32_t B,
                                            std::int32_t T_per_seq, std::int32_t max_keys,
                                            int tp_rank, void* workspace,
                                            std::size_t workspace_bytes,
                                            DsaScorePos* local_pairs_out, cudaStream_t stream);

// Exact 2048 + 2048 -> 2048 merge of even-page (rank 0) and odd-page (rank 1) local top-K pairs
// with deterministic smaller-pos tie-break. Uses cache-volatile loads so RDMA RX buffers can be
// consumed zero-copy. Passing (even, odd) in canonical order yields bit-identical output on both ranks.
void dsa_indexer_merge_topk_pairs(const DsaScorePos* even_pairs, const DsaScorePos* odd_pairs,
                                  const std::int32_t* positions, std::int32_t T,
                                  std::int32_t* selected_out, std::int32_t* counts_out,
                                  cudaStream_t stream);

// Update cached top-2048 `selected_inout` ([T][2048]) across autoregressive MTP steps (d >= 1):
// ensures newest local positions [pos - 3 .. pos] are present without duplicates and updates
// `counts_out`. When `q_fp8`, `w_eff`, and `cache` are provided, re-scores the 2,048 cached keys
// and evicts the exact lowest-scoring (argmin) non-local slots instead of blind tail eviction!
void dsa_indexer_reuse_update(const std::int32_t* positions, std::int32_t T,
                              std::int32_t* selected_inout, std::int32_t* counts_out,
                              cudaStream_t stream,
                              const std::uint8_t* q_fp8 = nullptr,
                              const float* w_eff = nullptr,
                              const DsaIndexerCache* cache = nullptr,
                              const std::int32_t* block_tables = nullptr,
                              std::int32_t max_pages_per_seq = 0,
                              std::int32_t T_per_seq = 1,
                              std::int32_t q_rows = 1);

// Tree-aware MTP reuse update: ensures recent history (< tree->pos0) and ancestor tree slots of
// query `t` are present in `selected_inout[t]` without duplicates, while scrubbing any non-ancestor
// tree slots (>= tree->pos0) so sibling branches never pollute each other's top-2048.
// Uses exact argmin score eviction when `q_fp8`, `w_eff`, and `cache` are provided.
void dsa_indexer_reuse_update_tree(const std::int32_t* positions, std::int32_t T,
                                   const SpecTreeDesc* tree, std::int32_t* selected_inout,
                                   std::int32_t* counts_out, cudaStream_t stream,
                                   const std::uint8_t* q_fp8 = nullptr,
                                   const float* w_eff = nullptr,
                                   const DsaIndexerCache* cache = nullptr,
                                   const std::int32_t* block_table = nullptr,
                                   std::int32_t q_rows = 1);

// -----------------------------------------------------------------------------
// 5. Sparse MQA Attention (H = 16 / tp, KV = 1, D = 256, scale = 1/16, NoPE).
// -----------------------------------------------------------------------------
std::size_t dsa_attention_workspace_bytes(std::int32_t max_tokens, std::int32_t tp = 1);

void dsa_attention(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_heads,
                   const std::int32_t* positions, const std::int32_t* selected,
                   const std::int32_t* counts, std::int32_t T, void* workspace,
                   std::size_t workspace_bytes, __nv_bfloat16* out, cudaStream_t stream,
                   const std::int32_t* block_table = nullptr);

void dsa_attention_batched(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_heads,
                           const std::int32_t* positions, const std::int32_t* selected,
                           const std::int32_t* counts, const std::int32_t* block_tables,
                           std::int32_t max_pages_per_seq, std::int32_t B, std::int32_t T_per_seq,
                           void* workspace, std::size_t workspace_bytes, __nv_bfloat16* out,
                           cudaStream_t stream);

void dsa_attention_packed(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_heads,
                          const std::int32_t* positions, const std::int32_t* selected,
                          const std::int32_t* counts, const DsaPackedSeqTable& table,
                          void* workspace, std::size_t workspace_bytes, __nv_bfloat16* out,
                          cudaStream_t stream);

// Pack local rank's Q heads for `T` contiguous rows from interleaved `qkv` ([T][(q_heads+2)*256])
// into contiguous `q_out` ([T][q_heads*256]) for TP=2 query-owned 16-head prefill exchange.
void dsa_pack_q_heads(const __nv_bfloat16* qkv, std::int32_t q_heads, std::int32_t T,
                      __nv_bfloat16* q_out, cudaStream_t stream);

// Cache-volatile bulk copy (ld.global.cv) from an RDMA RX slice into a coherent local buffer.
// Both pointers and `bytes` must be 16-byte aligned.
void dsa_copy_rx_cv(const void* rx_src, void* dst, std::size_t bytes, cudaStream_t stream);

// Query-owned 16-head prefill Sparse MQA Attention (TP=2 split-Q):
//   Reads local 8 Q heads from `qkv` (stride `10*256`) and peer 8 Q heads from `peer_q`
//   (stride `8*256`, with optional cache-volatile loads when `peer_q_cv=true` for zero-copy RX).
//   Reads each FP8/BF16 KV block ONCE for all 16 heads via tc::attend<2>, writing local 8 O heads
//   to `local_out` and peer 8 O heads to `peer_out` (both stride `8*256`). Bit-exact vs two
//   independent 8-head dsa_attention calls.
void dsa_attention_prefill_splitq_16h(const DsaKvCache& cache, const __nv_bfloat16* qkv,
                                      const __nv_bfloat16* peer_q, const std::int32_t* positions,
                                      const std::int32_t* selected, const std::int32_t* counts,
                                      std::int32_t T, __nv_bfloat16* local_out,
                                      __nv_bfloat16* peer_out, cudaStream_t stream,
                                      const std::int32_t* block_table = nullptr,
                                      bool peer_q_cv = false);

// Computes the bitmask of tree nodes visible to `node` (bit j is 1 iff node j is an ancestor of
// `node`, including root 0 and `node` itself; supports all M <= kSpecTreeMaxNodes = 16 trees).
#if defined(__CUDACC__)
__host__ __device__
#endif
inline std::uint32_t spec_tree_ancestor_mask(const SpecTreeDesc& tree,
                                             std::int32_t node) noexcept {
    if (node < 0 || node >= tree.num_nodes || node >= kSpecTreeMaxNodes) return 0u;
    std::uint32_t mask = 0u;
    const std::int32_t d =
        tree.depth[node] < 0
            ? 0
            : (tree.depth[node] >= kSpecTreeMaxDepth ? kSpecTreeMaxDepth - 1 : tree.depth[node]);
    for (std::int32_t a = 0; a <= d; ++a) {
        const std::int32_t anc = static_cast<std::int32_t>(tree.ancestors[node][a]);
        if (anc >= 0 && anc < kSpecTreeMaxNodes) {
            mask |= (1u << anc);
        }
    }
    return mask;
}

// Speculative tree attention (M <= kSpecTreeMaxNodes = 16, NoPE):
//   - Shared history resides at cache positions [0 .. tree->pos0 - 1] (always visible).
//   - Tree nodes 0..M-1 reside at temporary cache positions [tree->pos0 .. tree->pos0 + M - 1].
//   - Query node i attends to history keys (< tree->pos0) and tree key (tree->pos0 + j) iff
//     `(spec_tree_ancestor_mask(*tree, i) & (1u << j)) != 0`.
//   - `positions` may be nullptr (defaults to tree->pos0 + i) or an explicit device array of
//     [tree->pos0 + 0 .. tree->pos0 + T - 1]. `tree` is a device pointer (CUDA-graph capturable).
void dsa_attention_tree(const DsaKvCache& cache, const __nv_bfloat16* qkv, std::int32_t q_heads,
                        const std::int32_t* positions, const std::int32_t* selected,
                        const std::int32_t* counts, std::int32_t T, const SpecTreeDesc* tree,
                        void* workspace, std::size_t workspace_bytes, __nv_bfloat16* out,
                        cudaStream_t stream, const std::int32_t* block_table = nullptr);

// Descriptor of trunk DSA KV + Indexer caches passed by value to `dsa_tree_commit_kv`.
struct DsaTreeCommitCaches {
    DsaKvCache kv[dims::kDsaLayers];
    DsaIndexerCache indexer[dims::kDsaLayers];
    std::int32_t num_layers = 0;  // 1..dims::kDsaLayers
};

// Post-verify single-launch DSA KV + Indexer K compaction across all trunk DSA layers:
// copies temporary tree slots `pos0 + commit->path[k]` -> `pos0 + k` for k = 1..commit->count - 1
// (strict no-op whenever path[k] == k, e.g. branch A win). Handles paged block tables across
// 64-token page boundaries and both FP8 and BF16 KV formats. CUDA-graph capturable.
void dsa_tree_commit_kv(const DsaTreeCommitCaches& caches, const std::int32_t* block_table,
                        const SpecTreeCommit* commit, cudaStream_t stream);

}  // namespace chonkengine::kernels
