#include "model/step_kernels.h"

#include "core/device.h"
#include "kernels/common/pdl.cuh"
#include "kernels/head/sampling_device.cuh"

#include <climits>
#include <cmath>
#include <cstdint>
#include <math_constants.h>
#include <stdexcept>

namespace chonkengine::model {
namespace {

__global__ void copy_batch_in_kernel(BatchStepInDev* __restrict__ dst,
                                     const BatchStepInDev* __restrict__ src, int32_t B,
                                     int32_t T_per_seq) {
    const int tid = static_cast<int>(threadIdx.x);
    const int M   = B * T_per_seq;
    for (int i = tid; i < M; i += static_cast<int>(blockDim.x)) {
        dst->tokens[i]       = src->tokens[i];
        dst->positions[i]    = src->positions[i];
        dst->drafts[i]       = src->drafts[i];
        dst->mask_row_idx[i] = src->mask_row_idx[i];
    }
    for (int i = tid; i < kernels::HeadTiles::kWords; i += static_cast<int>(blockDim.x)) {
        dst->head_tiles.bits[i] = src->head_tiles.bits[i];
    }
    for (int b = tid; b < B; b += static_cast<int>(blockDim.x)) {
        dst->active_slots[b]  = src->active_slots[b];
        dst->pos0[b]          = src->pos0[b];
        dst->forced_tokens[b] = src->forced_tokens[b];
        dst->forced_count[b]  = src->forced_count[b];
        dst->draft_counts[b]  = src->draft_counts[b];
        dst->draft_kind[b]    = src->draft_kind[b];
        dst->enable_mtp[b]    = src->enable_mtp[b];
        dst->seq_steps[b]     = src->seq_steps[b];
        dst->cfgs[b]          = src->cfgs[b];
    }
}

__global__ void copy_batch_out_kernel(BatchStepOutDev* __restrict__ dst,
                                      const BatchStepOutDev* __restrict__ src, int32_t B,
                                      int32_t T_per_seq) {
    const int tid = static_cast<int>(threadIdx.x);
    const int M   = B * T_per_seq;
    for (int i = tid; i < M; i += static_cast<int>(blockDim.x)) {
        dst->licensed[i] = src->licensed[i];
    }
    for (int b = tid; b < B; b += static_cast<int>(blockDim.x)) {
        dst->licensed_count[b] = src->licensed_count[b];
        dst->accepted[b]       = src->accepted[b];
        dst->anchor[b]         = src->anchor[b];
    }
}

__global__ void batch_prep_kernel(const BatchStepInDev* __restrict__ in, int32_t B,
                                  int32_t T_per_seq, int32_t* __restrict__ slot_token_counts,
                                  const int32_t* __restrict__ state_block_tables,
                                  int32_t max_pages_per_seq,
                                  kernels::SamplingConfig* __restrict__ seq_cfgs_out,
                                  kernels::SamplingConfig* __restrict__ row_cfgs_out,
                                  int32_t* __restrict__ batch_block_tables_out) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int tid      = static_cast<int>(threadIdx.x);
    const int32_t slot = in->active_slots[b];

    if (tid == 0) {
        kernels::SamplingConfig cfg = in->cfgs[b];
        cfg.token_counts =
            (slot >= 0 && cfg.uses_token_counts() && slot_token_counts != nullptr)
                ? (slot_token_counts + static_cast<std::size_t>(slot) * dims::kVocab)
                : nullptr;
        seq_cfgs_out[b] = cfg;
        for (int32_t j = 0; j < T_per_seq; ++j) {
            row_cfgs_out[static_cast<std::size_t>(b) * T_per_seq + j] = cfg;
        }
    }

    if (slot < 0 || state_block_tables == nullptr || batch_block_tables_out == nullptr) return;
    const int32_t p0 = in->pos0[b];
    if (p0 < 0) return;
    int32_t pages = (p0 + T_per_seq + 63) / 64;
    if (pages > max_pages_per_seq) pages = max_pages_per_seq;
    const int32_t* src =
        state_block_tables + static_cast<std::size_t>(slot) * static_cast<std::size_t>(max_pages_per_seq);
    int32_t* dst =
        batch_block_tables_out + static_cast<std::size_t>(b) * static_cast<std::size_t>(max_pages_per_seq);
    for (int i = tid; i < pages; i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
    }
}

__device__ __forceinline__ unsigned long long topk_entry_key(kernels::LocalTopKEntry e) {
    if (e.token_id < 0 || e.token_id == INT_MAX || ::isnan(e.logit)) return 0ull;
    return kernels::sampling_sort_key(e.logit, e.token_id);
}

__device__ __forceinline__ int warp_merge_topk_row(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, std::int64_t row, int K,
    const kernels::SamplingConfig& cfg, int lane, float* cand_val, int* cand_idx) {
    const std::size_t base    = static_cast<std::size_t>(row) * static_cast<std::size_t>(K);
    unsigned long long kl     = (lane < K) ? topk_entry_key(local_topk[base + lane]) : 0ull;
    unsigned long long merged = kernels::sampling_warp_sort32_desc(kl, lane);
    if (peer_topk != nullptr) {
        const unsigned long long kp = (lane < K) ? topk_entry_key(peer_topk[base + lane]) : 0ull;
        const unsigned long long kp_sorted = kernels::sampling_warp_sort32_desc(kp, lane);
        merged                             = kernels::sampling_warp_merge_top20(merged, kp_sorted, lane);
    }
    if (lane < K) {
        if (merged != 0ull) {
            cand_val[lane] = kernels::sampling_key_float(merged);
            cand_idx[lane] = kernels::sampling_key_index(merged);
        } else {
            cand_val[lane] = -CUDART_INF_F;
            cand_idx[lane] = -1;
        }
    }
    __syncwarp();
    int n = K;
    if (cfg.top_k > 0 && cfg.top_k < n) n = cfg.top_k;
    while (n > 1 && cand_idx[n - 1] < 0) --n;
    return n;
}

__device__ __forceinline__ int plain_target_draw(const kernels::SamplingConfig& cfg, int pos,
                                                 const float* values, const int* ids, int n,
                                                 float* prob) {
    if (!(cfg.temperature > 0.0f) || n <= 1 || !::isfinite(values[0])) return ids[0];
    const int support = kernels::sampling_support(cfg, values, n, prob);
    const float u     = kernels::sampling_uniform(cfg.seed, pos, kernels::kSamplePurposeDecode, 0u);
    return kernels::sampling_pick_from_support(ids, prob, support, -1, u);
}

__launch_bounds__(32) __global__ void batched_verify_accept_kernel(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, int32_t B, int32_t T_per_seq, int32_t K,
    const BatchStepInDev* __restrict__ in, const kernels::SamplingConfig* __restrict__ seq_cfgs,
    BatchStepOutDev* __restrict__ out,
    const kernels::DraftDistribution* __restrict__ slot_draft_dists, int32_t eos_token) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int lane     = static_cast<int>(threadIdx.x);
    const int32_t slot = in->active_slots[b];

    if (slot < 0) {
        if (lane == 0) {
            out->licensed_count[b] = 0;
            out->accepted[b]       = 0;
            out->anchor[b]         = -1;
            for (int32_t i = 0; i < T_per_seq; ++i) {
                out->licensed[static_cast<std::size_t>(b) * T_per_seq + i] = 0;
            }
        }
        return;
    }

    __shared__ float cand_val[kernels::kSamplerCandidateCap];
    __shared__ int cand_idx[kernels::kSamplerCandidateCap];
    __shared__ float prob[kernels::kSamplerCandidateCap];
    __shared__ int s_stop;

    const kernels::SamplingConfig cfg = seq_cfgs[b];
    const bool greedy                 = !(cfg.temperature > 0.0f);
    const int32_t p0                  = in->pos0[b];
    const int32_t row_base            = b * T_per_seq;
    const int32_t* seq_drafts         = in->drafts + row_base;
    int32_t* seq_licensed             = out->licensed + row_base;
    const int32_t k                   = T_per_seq - 1;
    int32_t extent                    = in->draft_counts[b];
    if (extent < 0) extent = 0;
    if (extent > k) extent = k;

    if (lane == 0) {
        s_stop = 0;
        for (int32_t i = 0; i < T_per_seq; ++i) seq_licensed[i] = 0;
    }
    __syncwarp();

    int32_t accepted = 0;
    int32_t terminal = 0;

    if (in->forced_tokens[b] >= 0) {
        terminal = in->forced_tokens[b];
    } else if (T_per_seq == 1 || extent == 0) {
        const int n =
            warp_merge_topk_row(local_topk, peer_topk, row_base, K, cfg, lane, cand_val, cand_idx);
        if (lane == 0) {
            if (greedy || n <= 1 || !::isfinite(cand_val[0])) {
                terminal = cand_idx[0];
            } else {
                const int support = kernels::sampling_support(cfg, cand_val, n, prob);
                const float u =
                    kernels::sampling_uniform(cfg.seed, p0, kernels::kSamplePurposeDecode, 0u);
                terminal = kernels::sampling_pick_from_support(cand_idx, prob, support, -1, u);
            }
        }
    } else {
        int32_t forced_cnt = in->forced_count[b];
        if (forced_cnt < 0) forced_cnt = 0;
        if (forced_cnt > extent) forced_cnt = extent;
        const bool use_dists = (slot_draft_dists != nullptr && in->draft_kind[b] != 0);
        const kernels::DraftDistribution* dd_base =
            use_dists ? (slot_draft_dists + static_cast<std::size_t>(slot) * kMtpDrafts) : nullptr;
        for (int32_t col = 0; col <= extent; ++col) {
            if (col < forced_cnt) {
                if (lane == 0) {
                    seq_licensed[col] = seq_drafts[col];
                    ++accepted;
                }
                __syncwarp();
                continue;
            }
            const int n = warp_merge_topk_row(local_topk, peer_topk, row_base + col, K, cfg, lane,
                                              cand_val, cand_idx);
            if (lane == 0 && !s_stop) {
                if (col < extent) {
                    const int32_t d = seq_drafts[col];
                    if (greedy || cfg.replay_seed) {
                        const int target =
                            plain_target_draw(cfg, p0 + col, cand_val, cand_idx, n, prob);
                        if (d == target) {
                            seq_licensed[col] = d;
                            ++accepted;
                        } else {
                            terminal = target;
                            s_stop   = 1;
                        }
                    } else {
                        const int support = (n > 1 && ::isfinite(cand_val[0]))
                                                ? kernels::sampling_support(cfg, cand_val, n, prob)
                                                : 1;
                        if (support == 1) prob[0] = 1.0f;
                        float p_d = 0.0f;
                        for (int j = 0; j < support; ++j) {
                            if (cand_idx[j] == d) {
                                p_d = prob[j];
                                break;
                            }
                        }
                        float q_d                            = 1.0f;
                        bool has_q                           = false;
                        const kernels::DraftDistribution* dd =
                            (dd_base && col < kMtpDrafts) ? &dd_base[col] : nullptr;
                        if (dd != nullptr && dd->n > 0) {
                            for (int j = 0; j < dd->n && j < kernels::kDraftSupport; ++j) {
                                if (dd->ids[j] == d) {
                                    q_d   = dd->probs[j];
                                    has_q = true;
                                    break;
                                }
                            }
                        }
                        const float u = kernels::sampling_uniform(
                            cfg.seed, p0 + col + 1, kernels::kSamplePurposeSpeculativeAccept, 0u);
                        if (u * q_d < p_d) {
                            seq_licensed[col] = d;
                            ++accepted;
                        } else {
                            const float u_corr = kernels::sampling_uniform(
                                cfg.seed, p0 + col + 1, kernels::kSamplePurposeSpeculativeCorrection,
                                0u);
                            if (has_q) {
                                terminal = kernels::sampling_pick_residual(
                                    cand_idx, prob, support, dd->ids, dd->probs, dd->n, u_corr);
                            } else {
                                terminal = kernels::sampling_pick_from_support(cand_idx, prob,
                                                                               support, d, u_corr);
                            }
                            s_stop = 1;
                        }
                    }
                } else {
                    if (cfg.replay_seed || greedy || n <= 1 || !::isfinite(cand_val[0])) {
                        terminal = plain_target_draw(cfg, p0 + col, cand_val, cand_idx, n, prob);
                    } else {
                        const int support   = kernels::sampling_support(cfg, cand_val, n, prob);
                        const float u_bonus = kernels::sampling_uniform(
                            cfg.seed, p0 + extent + 1, kernels::kSamplePurposeSpeculativeBonus, 0u);
                        terminal =
                            kernels::sampling_pick_from_support(cand_idx, prob, support, -1, u_bonus);
                    }
                    s_stop = 1;
                }
            }
            __syncwarp();
            if (s_stop) break;
        }
    }

    if (lane == 0) {
        seq_licensed[accepted] = terminal;
        int32_t produced       = accepted + 1;
        // Truncate immediately at EOS if emitted inside accepted drafts so counts stay exact.
        if (eos_token >= 0) {
            for (int32_t i = 0; i < produced; ++i) {
                if (seq_licensed[i] == eos_token) {
                    produced = i + 1;
                    accepted = i;
                    terminal = eos_token;
                    break;
                }
            }
        }
        out->licensed_count[b] = produced;
        out->accepted[b]       = accepted;
        out->anchor[b]         = terminal;
        if (cfg.token_counts != nullptr) {
            for (int32_t i = 0; i < produced; ++i) {
                const int32_t tok = seq_licensed[i];
                if (tok >= 0 && tok < dims::kVocab) atomicAdd(&cfg.token_counts[tok], 1);
            }
        }
    }
}

__launch_bounds__(32) __global__ void mtp_sample_from_topk_kernel(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, int32_t B, int32_t K,
    const kernels::SamplingConfig* __restrict__ seq_cfgs, const int32_t* __restrict__ positions,
    int32_t draft_idx, const uint32_t* __restrict__ draw_counters, int32_t* __restrict__ out_tokens,
    kernels::DraftDistribution* __restrict__ out_dists) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int lane                    = static_cast<int>(threadIdx.x);
    const kernels::SamplingConfig cfg = seq_cfgs ? seq_cfgs[b] : kernels::SamplingConfig{};

    __shared__ float cand_val[kernels::kSamplerCandidateCap];
    __shared__ int cand_idx[kernels::kSamplerCandidateCap];
    __shared__ float prob[kernels::kSamplerCandidateCap];

    const int n = warp_merge_topk_row(local_topk, peer_topk, b, K, cfg, lane, cand_val, cand_idx);
    if (lane != 0) return;

    const bool greedy = !(cfg.temperature > 0.0f) || n <= 1 || !::isfinite(cand_val[0]);
    if (greedy) {
        out_tokens[b] = cand_idx[0];
        if (out_dists) out_dists[b].n = 0;
        return;
    }

    // Apply optional draft proposal shaping (exact: saved in out_dists[b] for verification).
    kernels::SamplingConfig dcfg = cfg;
    const int slot               = (draft_idx >= 0 && draft_idx < 8) ? draft_idx : 0;
    dcfg.temperature             = cfg.temperature * cfg.draft_temp_scale[slot];
    const int support            = kernels::sampling_support(dcfg, cand_val, n, prob);

    // Optional probability mass truncation `draft_cut[slot]`.
    int kept = support;
    const float cut = cfg.draft_cut[slot];
    if (cut > 0.0f && cut < 1.0f && support > 1) {
        float acc = 0.0f;
        kept      = 0;
        for (int i = 0; i < support; ++i) {
            acc += prob[i];
            ++kept;
            if (acc >= cut) break;
        }
        float inv = (acc > 0.0f) ? (1.0f / acc) : 1.0f;
        for (int i = 0; i < kept; ++i) prob[i] *= inv;
    }

    const int32_t pos   = positions ? (positions[b] + 1) : (draft_idx + 1);
    const uint32_t draw = draw_counters ? draw_counters[b] : 0u;
    const float u =
        kernels::sampling_uniform(cfg.seed, pos, kernels::kSamplePurposeDraft, draw);
    out_tokens[b] = kernels::sampling_pick_from_support(cand_idx, prob, kept, -1, u);

    if (out_dists) {
        kernels::DraftDistribution& dd = out_dists[b];
        dd.n                           = kept;
        for (int i = 0; i < kept; ++i) {
            dd.ids[i]   = cand_idx[i];
            dd.probs[i] = prob[i];
        }
    }
}

__global__ void gather_rows_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                        PackedRowGatherTable table, int32_t cols,
                                        __nv_bfloat16* __restrict__ dst) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= table.num_rows) return;
    const std::int64_t src_row = table.row_indices[r];
    const __nv_bfloat16* sp    = src + src_row * cols;
    __nv_bfloat16* dp          = dst + static_cast<std::int64_t>(r) * cols;
    const int vec_cols         = cols >> 3;
    const uint4* sv            = reinterpret_cast<const uint4*>(sp);
    uint4* dv                  = reinterpret_cast<uint4*>(dp);
    for (int i = static_cast<int>(threadIdx.x); i < vec_cols; i += static_cast<int>(blockDim.x)) {
        dv[i] = sv[i];
    }
}

__global__ void save_committed_hidden_kernel(const __nv_bfloat16* __restrict__ trunk_hidden,
                                             int32_t B, int32_t T_per_seq,
                                             const int32_t* __restrict__ active_slots,
                                             const int32_t* __restrict__ licensed_count,
                                             __nv_bfloat16* __restrict__ slot_hidden_pool) {
    const int b = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int32_t slot = active_slots[b];
    if (slot < 0) return;
    const int32_t cnt = licensed_count[b];
    if (j >= cnt) return;

    constexpr int kVecCols = dims::kHidden >> 3;  // 384 uint4s = 3072 BF16
    const std::int64_t src_row = static_cast<std::int64_t>(b) * T_per_seq + j;
    const std::int64_t dst_row = static_cast<std::int64_t>(slot) * kStepMaxTokens + j;
    const uint4* sv = reinterpret_cast<const uint4*>(trunk_hidden + src_row * dims::kHidden);
    uint4* dv       = reinterpret_cast<uint4*>(slot_hidden_pool + dst_row * dims::kHidden);
    for (int i = static_cast<int>(threadIdx.x); i < kVecCols; i += static_cast<int>(blockDim.x)) {
        dv[i] = sv[i];
    }
}

}  // namespace

void step_copy_batch_in(BatchStepInDev* dst, const BatchStepInDev* src, int32_t B,
                        int32_t T_per_seq, cudaStream_t s) {
    copy_batch_in_kernel<<<1, 256, 0, s>>>(dst, src, B, T_per_seq);
    CUDA_CHECK(cudaGetLastError());
}

void step_copy_batch_out(BatchStepOutDev* dst, const BatchStepOutDev* src, int32_t B,
                         int32_t T_per_seq, cudaStream_t s) {
    copy_batch_out_kernel<<<1, 256, 0, s>>>(dst, src, B, T_per_seq);
    CUDA_CHECK(cudaGetLastError());
}

void step_batch_prep(const BatchStepInDev* in, int32_t B, int32_t T_per_seq,
                     int32_t* slot_token_counts, const int32_t* state_block_tables,
                     int32_t max_pages_per_seq, kernels::SamplingConfig* seq_cfgs_out,
                     kernels::SamplingConfig* row_cfgs_out, int32_t* batch_block_tables_out,
                     cudaStream_t s) {
    if (B <= 0) return;
    batch_prep_kernel<<<B, 128, 0, s>>>(in, B, T_per_seq, slot_token_counts, state_block_tables,
                                        max_pages_per_seq, seq_cfgs_out, row_cfgs_out,
                                        batch_block_tables_out);
    CUDA_CHECK(cudaGetLastError());
}

void step_batched_verify_accept(const kernels::LocalTopKEntry* local_topk,
                                const kernels::LocalTopKEntry* peer_topk, int32_t B,
                                int32_t T_per_seq, int32_t K, const BatchStepInDev* in,
                                const kernels::SamplingConfig* seq_cfgs, BatchStepOutDev* out,
                                const kernels::DraftDistribution* slot_draft_dists,
                                int32_t eos_token, cudaStream_t s) {
    if (B <= 0) return;
    batched_verify_accept_kernel<<<B, 32, 0, s>>>(local_topk, peer_topk, B, T_per_seq, K, in,
                                                  seq_cfgs, out, slot_draft_dists, eos_token);
    CUDA_CHECK(cudaGetLastError());
}

void step_mtp_sample_from_topk(const kernels::LocalTopKEntry* local_topk,
                               const kernels::LocalTopKEntry* peer_topk, int32_t B, int32_t K,
                               const kernels::SamplingConfig* seq_cfgs, const int32_t* positions,
                               int32_t draft_idx, const uint32_t* draw_counters,
                               int32_t* out_tokens, kernels::DraftDistribution* out_dists,
                               cudaStream_t s) {
    if (B <= 0) return;
    mtp_sample_from_topk_kernel<<<B, 32, 0, s>>>(local_topk, peer_topk, B, K, seq_cfgs, positions,
                                                 draft_idx, draw_counters, out_tokens, out_dists);
    CUDA_CHECK(cudaGetLastError());
}

void step_gather_rows_bf16(const __nv_bfloat16* src, const PackedRowGatherTable& table,
                           int32_t cols, __nv_bfloat16* dst, cudaStream_t s) {
    if (table.num_rows <= 0) return;
    gather_rows_bf16_kernel<<<table.num_rows, 256, 0, s>>>(src, table, cols, dst);
    CUDA_CHECK(cudaGetLastError());
}

void step_save_committed_hidden(const __nv_bfloat16* trunk_hidden, int32_t B, int32_t T_per_seq,
                                const int32_t* active_slots, const int32_t* licensed_count,
                                __nv_bfloat16* slot_hidden_pool, cudaStream_t s) {
    if (B <= 0 || T_per_seq <= 0) return;
    save_committed_hidden_kernel<<<dim3(T_per_seq, B), 256, 0, s>>>(
        trunk_hidden, B, T_per_seq, active_slots, licensed_count, slot_hidden_pool);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void mtp_prep_kernel(const MtpStepInDev* __restrict__ in_mapped,
                                MtpStepInDev* __restrict__ in_dev,
                                int32_t* __restrict__ slot_token_counts,
                                const int32_t* __restrict__ state_block_tables,
                                int32_t max_pages_per_seq,
                                const __nv_bfloat16* __restrict__ slot_hidden_pool,
                                int32_t* __restrict__ mtp_btable_out,
                                __nv_bfloat16* __restrict__ mtp_commit_h_out,
                                kernels::SamplingConfig* __restrict__ mtp_cfg_out) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        *in_dev                    = *in_mapped;
        const int32_t slot         = in_dev->slot;
        kernels::SamplingConfig cf = in_dev->cfg;
        cf.token_counts =
            (slot >= 0 && cf.uses_token_counts() && slot_token_counts != nullptr)
                ? (slot_token_counts + static_cast<std::size_t>(slot) * dims::kVocab)
                : nullptr;
        *mtp_cfg_out = cf;
    }
    __syncthreads();

    const int32_t slot = in_dev->slot;
    const int32_t cnt  = in_dev->commit_count;
    if (slot < 0) return;

    // Copy physical KV block table for this slot up to dpos[2].
    if (state_block_tables != nullptr && mtp_btable_out != nullptr) {
        int32_t pages = (in_dev->dpos[kMtpDrafts - 1] + 64) / 64;
        if (pages > max_pages_per_seq) pages = max_pages_per_seq;
        const int32_t* src =
            state_block_tables + static_cast<std::size_t>(slot) * static_cast<std::size_t>(max_pages_per_seq);
        for (int i = tid; i < pages; i += static_cast<int>(blockDim.x)) {
            mtp_btable_out[i] = src[i];
        }
    }

    // Copy committed trunk hidden rows [0..cnt) into contiguous mtp_commit_h_out.
    constexpr int kVecCols = dims::kHidden >> 3;  // 384 uint4s = 3072 BF16
    const int total_vecs   = cnt * kVecCols;
    const uint4* sv = reinterpret_cast<const uint4*>(
        slot_hidden_pool + static_cast<std::size_t>(slot) * kStepMaxTokens * dims::kHidden);
    uint4* dv = reinterpret_cast<uint4*>(mtp_commit_h_out);
    for (int i = tid; i < total_vecs; i += static_cast<int>(blockDim.x)) {
        dv[i] = sv[i];
    }
}

__global__ void mtp_finish_kernel(const int32_t* __restrict__ drafts_dev,
                                  const kernels::DraftDistribution* __restrict__ tmp_dists,
                                  const MtpStepInDev* __restrict__ in_dev,
                                  kernels::DraftDistribution* __restrict__ slot_dists_pool,
                                  MtpStepOutDev* __restrict__ out_mapped) {
    const int tid      = static_cast<int>(threadIdx.x);
    const int32_t slot = in_dev->slot;
    if (tid < kMtpDrafts) {
        out_mapped->drafts[tid] = drafts_dev[tid];
        if (slot >= 0 && slot_dists_pool != nullptr && tmp_dists != nullptr) {
            slot_dists_pool[static_cast<std::size_t>(slot) * kMtpDrafts + tid] = tmp_dists[tid];
        }
    }
}

}  // namespace

void step_mtp_prep(const MtpStepInDev* in_mapped, MtpStepInDev* in_dev, int32_t* slot_token_counts,
                   const int32_t* state_block_tables, int32_t max_pages_per_seq,
                   const __nv_bfloat16* slot_hidden_pool, int32_t* mtp_btable_out,
                   __nv_bfloat16* mtp_commit_h_out, kernels::SamplingConfig* mtp_cfg_out,
                   cudaStream_t s) {
    mtp_prep_kernel<<<1, 256, 0, s>>>(in_mapped, in_dev, slot_token_counts, state_block_tables,
                                      max_pages_per_seq, slot_hidden_pool, mtp_btable_out,
                                      mtp_commit_h_out, mtp_cfg_out);
    CUDA_CHECK(cudaGetLastError());
}

void step_mtp_finish(const int32_t* drafts_dev, const kernels::DraftDistribution* tmp_dists,
                     const MtpStepInDev* in_dev, kernels::DraftDistribution* slot_dists_pool,
                     MtpStepOutDev* out_mapped, cudaStream_t s) {
    mtp_finish_kernel<<<1, 32, 0, s>>>(drafts_dev, tmp_dists, in_dev, slot_dists_pool, out_mapped);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::model
