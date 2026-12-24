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

__device__ __forceinline__ std::uint64_t read_globaltimer_ns() noexcept {
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return static_cast<std::uint64_t>(ns);
}

__global__ void copy_batch_in_kernel(BatchStepInDev* __restrict__ dst,
                                     const BatchStepInDev* __restrict__ src, int32_t B,
                                     int32_t T_per_seq,
                                     FusedStepTimingDev* __restrict__ timing_mapped) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0 && timing_mapped != nullptr) {
        timing_mapped->t_start_ns = read_globaltimer_ns();
    }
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
    if (tid == 0) {
        dst->head_tiles.force_exact = src->head_tiles.force_exact;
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
    __shared__ int s_ids[kStepMaxTokens][kernels::kSamplerCandidateCap];
    __shared__ float s_probs[kStepMaxTokens][kernels::kSamplerCandidateCap];
    __shared__ int s_sup[kStepMaxTokens];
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
        if (cfg.block_verify && !greedy && allow_constrained_spec(cfg) &&
            (extent - forced_cnt) >= 2) {
            // Block verification (Sun et al., arXiv:2403.10444, Algorithm 2): accepts at least as
            // many drafts as the token-by-token rule and leaves the output distribution unchanged.
            // It reads a uniform for every draft, including those after the accepted prefix, so
            // the draws need the per-round counter: position keys alone would repeat next round.
            if (lane == 0) {
                for (int32_t col = 0; col < forced_cnt; ++col) {
                    seq_licensed[col] = seq_drafts[col];
                }
            }
            for (int32_t col = forced_cnt; col <= extent; ++col) {
                const int n = warp_merge_topk_row(local_topk, peer_topk, row_base + col, K, cfg,
                                                  lane, cand_val, cand_idx);
                if (lane == 0) {
                    const int support = (n > 1 && ::isfinite(cand_val[0]))
                                            ? kernels::sampling_support(cfg, cand_val, n, prob)
                                            : 1;
                    if (support == 1) prob[0] = 1.0f;
                    s_sup[col] = support;
                    for (int j = 0; j < support; ++j) {
                        s_ids[col][j]   = cand_idx[j];
                        s_probs[col][j] = prob[j];
                    }
                }
                __syncwarp();
            }
            if (lane == 0) {
                const int32_t f         = forced_cnt;
                const int32_t gamma     = extent - f;
                const uint32_t rng_draw = in->seq_steps[b];
                float p_arr[kStepMaxTokens];
                p_arr[0]    = 1.0f;
                int32_t tau = 0;

                auto lookup_q = [&](int32_t c, int32_t tok) -> float {
                    const kernels::DraftDistribution* dd =
                        (dd_base && c < kMtpDrafts) ? &dd_base[c] : nullptr;
                    if (dd != nullptr && dd->n > 0) {
                        const int qn =
                            dd->n < kernels::kDraftSupport ? dd->n : kernels::kDraftSupport;
                        for (int j = 0; j < qn; ++j) {
                            if (dd->ids[j] == tok) return dd->probs[j];
                        }
                        return 0.0f;
                    }
                    return (tok == seq_drafts[c]) ? 1.0f : 0.0f;
                };

                for (int32_t i = 1; i <= gamma; ++i) {
                    const int32_t c_prev = f + i - 1;
                    const int32_t d      = seq_drafts[c_prev];
                    float p_d            = 0.0f;
                    const int sup_prev   = s_sup[c_prev];
                    for (int j = 0; j < sup_prev; ++j) {
                        if (s_ids[c_prev][j] == d) {
                            p_d = s_probs[c_prev][j];
                            break;
                        }
                    }
                    const float q_d = lookup_q(c_prev, d);
                    float p_i       = 0.0f;
                    if (p_arr[i - 1] > 0.0f && p_d > 0.0f && q_d > 0.0f) {
                        const float r = p_arr[i - 1] * (p_d / q_d);
                        p_i           = (r < 1.0f) ? r : 1.0f;
                    }
                    p_arr[i] = p_i;

                    float h_i = 0.0f;
                    if (i == gamma) {
                        h_i = p_i;
                    } else if (p_i > 0.0f) {
                        const int32_t c_cur = f + i;
                        const int sup_cur   = s_sup[c_cur];
                        float S_i           = 0.0f;
                        for (int j = 0; j < sup_cur; ++j) {
                            const float diff =
                                p_i * s_probs[c_cur][j] - lookup_q(c_cur, s_ids[c_cur][j]);
                            if (diff > 0.0f) S_i += diff;
                        }
                        const float denom = S_i + (1.0f - p_i);
                        if (S_i > 0.0f && denom > 0.0f) {
                            h_i = S_i / denom;
                        }
                    }
                    const float eta = kernels::sampling_uniform(
                        cfg.seed, p0 + c_prev + 1, kernels::kSamplePurposeSpeculativeAccept,
                        rng_draw);
                    if (eta < h_i) {
                        tau = i;
                    }
                }

                for (int32_t i = 0; i < tau; ++i) {
                    seq_licensed[f + i] = seq_drafts[f + i];
                }
                accepted             = f + tau;
                const int32_t c_term = f + tau;
                if (tau == gamma) {
                    const float u_bonus = kernels::sampling_uniform(
                        cfg.seed, p0 + extent + 1, kernels::kSamplePurposeSpeculativeBonus,
                        rng_draw);
                    terminal = kernels::sampling_pick_from_support(
                        s_ids[extent], s_probs[extent], s_sup[extent], -1, u_bonus);
                } else {
                    const float u_corr = kernels::sampling_uniform(
                        cfg.seed, p0 + c_term + 1, kernels::kSamplePurposeSpeculativeCorrection,
                        rng_draw);
                    const float p_scale = p_arr[tau];
                    const int sup_term  = s_sup[c_term];
                    float residual[kernels::kSamplerCandidateCap];
                    float mass = 0.0f;
                    for (int j = 0; j < sup_term; ++j) {
                        const float diff =
                            p_scale * s_probs[c_term][j] - lookup_q(c_term, s_ids[c_term][j]);
                        residual[j] = (diff > 0.0f) ? diff : 0.0f;
                        mass += residual[j];
                    }
                    if (mass <= 0.0f) {
                        terminal = s_ids[c_term][0];
                    } else {
                        const float goal = u_corr * mass;
                        float acc        = 0.0f;
                        int picked       = s_ids[c_term][0];
                        for (int j = 0; j < sup_term; ++j) {
                            if (!(residual[j] > 0.0f)) continue;
                            acc += residual[j];
                            picked = s_ids[c_term][j];
                            if (goal < acc) break;
                        }
                        terminal = picked;
                    }
                }
            }
            __syncwarp();
        } else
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
                        int32_t T_per_seq, cudaStream_t s, FusedStepTimingDev* timing_mapped) {
    copy_batch_in_kernel<<<1, 256, 0, s>>>(dst, src, B, T_per_seq, timing_mapped);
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

    // Copy physical KV block table for this slot up to dpos[kMtpDrafts - 1].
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
                                  MtpStepOutDev* __restrict__ out_mapped,
                                  FusedStepTimingDev* __restrict__ timing_mapped) {
    const int tid      = static_cast<int>(threadIdx.x);
    const int32_t slot = in_dev->slot;
    if (tid < kMtpDrafts) {
        out_mapped->drafts[tid] = drafts_dev[tid];
        if (slot >= 0 && slot_dists_pool != nullptr && tmp_dists != nullptr) {
            slot_dists_pool[static_cast<std::size_t>(slot) * kMtpDrafts + tid] = tmp_dists[tid];
        }
    }
    if (tid == 0 && timing_mapped != nullptr) {
        timing_mapped->t_end_ns = read_globaltimer_ns();
    }
}

__global__ void verify_to_mtp_bridge_kernel(
    const BatchStepInDev* __restrict__ batch_in_dev,
    const BatchStepOutDev* __restrict__ batch_out_dev,
    const kernels::SamplingConfig* __restrict__ seq_cfgs,
    const __nv_bfloat16* __restrict__ trunk_hidden,
    const int32_t* __restrict__ state_block_tables, int32_t max_pages_per_seq, int32_t W,
    int32_t depth, const uint32_t* __restrict__ draw_ctr_mapped,
    MtpStepInDev* __restrict__ mtp_in_dev, int32_t* __restrict__ mtp_btable_out,
    __nv_bfloat16* __restrict__ mtp_commit_h_out, kernels::SamplingConfig* __restrict__ mtp_cfg_out,
    FusedStepTimingDev* __restrict__ timing_mapped) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        if (timing_mapped != nullptr) {
            timing_mapped->t_mid_ns = read_globaltimer_ns();
        }
        const int32_t slot  = batch_in_dev->active_slots[0];
        const int32_t start = batch_in_dev->pos0[0];
        int32_t cnt         = (slot >= 0) ? batch_out_dev->licensed_count[0] : 0;
        if (cnt < 0) cnt = 0;
        if (cnt > W) cnt = W;

        if (slot < 0 || start < 0 || cnt <= 0) {
            mtp_in_dev->slot         = -1;
            mtp_in_dev->commit_count = 0;
            mtp_in_dev->draw_ctr     = 0u;
            for (int32_t i = 0; i < kStepMaxTokens; ++i) {
                mtp_in_dev->commit_toks[i] = 0;
                mtp_in_dev->pos0[i]        = -1;
            }
            for (int32_t d = 0; d < kMtpDrafts; ++d) {
                mtp_in_dev->dpos[d] = -1;
            }
            const kernels::SamplingConfig empty_cfg{};
            mtp_in_dev->cfg = empty_cfg;
            *mtp_cfg_out    = empty_cfg;
        } else {
            const int32_t pad_left   = W - cnt;
            mtp_in_dev->slot         = slot;
            mtp_in_dev->commit_count = cnt;
            mtp_in_dev->draw_ctr     = draw_ctr_mapped != nullptr ? *draw_ctr_mapped : 0u;
            for (int32_t i = 0; i < W; ++i) {
                if (i < pad_left) {
                    mtp_in_dev->commit_toks[i] = 0;
                    mtp_in_dev->pos0[i]        = -1;
                } else {
                    const int32_t src          = i - pad_left;
                    mtp_in_dev->commit_toks[i] = batch_out_dev->licensed[src];
                    mtp_in_dev->pos0[i]        = start + src;
                }
            }
            for (int32_t i = W; i < kStepMaxTokens; ++i) {
                mtp_in_dev->commit_toks[i] = 0;
                mtp_in_dev->pos0[i]        = -1;
            }
            const int32_t d0       = start + cnt - 1;
            const int32_t last_pos = d0 + (depth > 0 ? (depth - 1) : 0);
            for (int32_t d = 0; d < kMtpDrafts; ++d) {
                const int32_t dp    = d0 + d;
                mtp_in_dev->dpos[d] = (dp < last_pos) ? dp : last_pos;
            }
            // seq_cfgs[0] already has token_counts bound by step_batch_prep.
            const kernels::SamplingConfig cf = seq_cfgs[0];
            mtp_in_dev->cfg                  = cf;
            *mtp_cfg_out                     = cf;
        }
    }
    __syncthreads();

    const int32_t slot = mtp_in_dev->slot;
    const int32_t cnt  = mtp_in_dev->commit_count;

    // Copy physical KV block table covering up to dpos[kMtpDrafts - 1].
    if (slot >= 0 && state_block_tables != nullptr && mtp_btable_out != nullptr) {
        int32_t pages = (mtp_in_dev->dpos[kMtpDrafts - 1] + 64) / 64;
        if (pages < 0) pages = 0;
        if (pages > max_pages_per_seq) pages = max_pages_per_seq;
        const int32_t* src_bt =
            state_block_tables +
            static_cast<std::size_t>(slot) * static_cast<std::size_t>(max_pages_per_seq);
        for (int i = tid; i < pages; i += static_cast<int>(blockDim.x)) {
            mtp_btable_out[i] = src_bt[i];
        }
    }

    // Populate right-aligned committed hidden rows [0..W-cnt) = 0, [W-cnt..W) = trunk_hidden[0..cnt).
    if (mtp_commit_h_out != nullptr) {
        constexpr int kVecCols = dims::kHidden >> 3;  // 384 uint4s = 3072 BF16
        const int32_t pad_left = (slot >= 0 && cnt > 0) ? (W - cnt) : W;
        const int pad_vecs     = pad_left * kVecCols;
        const uint4 z          = make_uint4(0u, 0u, 0u, 0u);
        uint4* dv              = reinterpret_cast<uint4*>(mtp_commit_h_out);
        for (int i = tid; i < pad_vecs; i += static_cast<int>(blockDim.x)) {
            dv[i] = z;
        }
        if (slot >= 0 && cnt > 0 && trunk_hidden != nullptr) {
            const uint4* sv   = reinterpret_cast<const uint4*>(trunk_hidden);
            uint4* dv_live    = dv + pad_vecs;
            const int live_v  = cnt * kVecCols;
            for (int i = tid; i < live_v; i += static_cast<int>(blockDim.x)) {
                dv_live[i] = sv[i];
            }
        }
    }
}

__global__ void mtp_batch_prep_kernel(const MtpBatchInDev* __restrict__ in_mapped,
                                      MtpBatchInDev* __restrict__ in_dev, int32_t B_bucket,
                                      int32_t nt_w, int32_t* __restrict__ slot_token_counts,
                                      const int32_t* __restrict__ state_block_tables,
                                      int32_t max_pages_per_seq,
                                      const __nv_bfloat16* __restrict__ slot_hidden_pool,
                                      int32_t* __restrict__ mtp_btable_out,
                                      __nv_bfloat16* __restrict__ mtp_commit_h_out,
                                      __nv_bfloat16* __restrict__ mtp_prev_h_out,
                                      kernels::SamplingConfig* __restrict__ mtp_cfg_out) {
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (b >= B_bucket) return;

    if (b == 0 && tid == 0) {
        in_dev->B_active  = in_mapped->B_active;
        in_dev->nt_w      = in_mapped->nt_w;
        in_dev->max_depth = in_mapped->max_depth;
    }
    if (tid == 0) {
        const int32_t slot         = in_mapped->slots[b];
        in_dev->slots[b]           = slot;
        in_dev->commit_count[b]    = in_mapped->commit_count[b];
        in_dev->depth[b]           = in_mapped->depth[b];
        in_dev->copy_pages[b]      = in_mapped->copy_pages[b];
        in_dev->term_toks[b]       = in_mapped->term_toks[b];
        in_dev->draw_ctr[b]        = in_mapped->draw_ctr[b];
        kernels::SamplingConfig cf = in_mapped->cfgs[b];
        cf.token_counts =
            (slot >= 0 && cf.uses_token_counts() && slot_token_counts != nullptr)
                ? (slot_token_counts + static_cast<std::size_t>(slot) * dims::kVocab)
                : nullptr;
        in_dev->cfgs[b] = cf;
        mtp_cfg_out[b]  = cf;
    }
    if (tid < kMtpDrafts) {
        in_dev->dpos[tid][b] = in_mapped->dpos[tid][b];
    }
    if (nt_w > 0 && tid < nt_w) {
        const int idx        = b * nt_w + tid;
        in_dev->nt_toks[idx] = in_mapped->nt_toks[idx];
        in_dev->nt_pos[idx]  = in_mapped->nt_pos[idx];
    }
    __syncthreads();

    const int32_t slot  = in_dev->slots[b];
    const int32_t cnt   = in_dev->commit_count[b];
    const int32_t pages = in_dev->copy_pages[b];

    constexpr int kVecCols = dims::kHidden >> 3;  // 384 uint4s = 3072 BF16
    uint4* dst_prev = reinterpret_cast<uint4*>(mtp_prev_h_out + static_cast<std::size_t>(b) * dims::kHidden);

    if (slot >= 0) {
        if (state_block_tables != nullptr && mtp_btable_out != nullptr && pages > 0) {
            const int32_t clamped = (pages > max_pages_per_seq) ? max_pages_per_seq : pages;
            const int32_t* src_bt =
                state_block_tables + static_cast<std::size_t>(slot) * static_cast<std::size_t>(max_pages_per_seq);
            int32_t* dst_bt =
                mtp_btable_out + static_cast<std::size_t>(b) * static_cast<std::size_t>(max_pages_per_seq);
            for (int i = tid; i < clamped; i += static_cast<int>(blockDim.x)) {
                dst_bt[i] = src_bt[i];
            }
        }
        const int32_t term_r = (cnt > 0) ? (cnt - 1) : 0;
        const uint4* src_term = reinterpret_cast<const uint4*>(
            slot_hidden_pool +
            (static_cast<std::size_t>(slot) * kStepMaxTokens + static_cast<std::size_t>(term_r)) * dims::kHidden);
        for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
            dst_prev[i] = src_term[i];
        }
        if (nt_w > 0) {
            const int32_t n_nt = (cnt > 1) ? (cnt - 1) : 0;
            for (int r = 0; r < nt_w; ++r) {
                const int32_t sr = (r < n_nt) ? r : 0;
                const uint4* sv  = reinterpret_cast<const uint4*>(
                    slot_hidden_pool +
                    (static_cast<std::size_t>(slot) * kStepMaxTokens + static_cast<std::size_t>(sr)) *
                        dims::kHidden);
                uint4* dv = reinterpret_cast<uint4*>(
                    mtp_commit_h_out + static_cast<std::size_t>(b * nt_w + r) * dims::kHidden);
                for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
                    dv[i] = sv[i];
                }
            }
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
            dst_prev[i] = z;
        }
        if (nt_w > 0) {
            uint4* dv_base = reinterpret_cast<uint4*>(
                mtp_commit_h_out + static_cast<std::size_t>(b * nt_w) * dims::kHidden);
            const int total = nt_w * kVecCols;
            for (int i = tid; i < total; i += static_cast<int>(blockDim.x)) {
                dv_base[i] = z;
            }
        }
    }
}

__global__ void mtp_batch_finish_kernel(const int32_t* __restrict__ drafts_dev,
                                        const kernels::DraftDistribution* __restrict__ tmp_dists,
                                        const MtpBatchInDev* __restrict__ in_dev, int32_t B_bucket,
                                        int32_t max_depth,
                                        kernels::DraftDistribution* __restrict__ slot_dists_pool,
                                        MtpBatchOutDev* __restrict__ out_mapped) {
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (b >= B_bucket || tid >= max_depth) return;
    const int32_t slot = in_dev->slots[b];
    const int32_t dep  = in_dev->depth[b];
    out_mapped->drafts[tid][b] = drafts_dev[static_cast<std::size_t>(tid) * B_bucket + b];
    if (slot >= 0 && tid < dep && slot_dists_pool != nullptr && tmp_dists != nullptr) {
        slot_dists_pool[static_cast<std::size_t>(slot) * kMtpDrafts + tid] =
            tmp_dists[static_cast<std::size_t>(tid) * B_bucket + b];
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
                     MtpStepOutDev* out_mapped, cudaStream_t s, FusedStepTimingDev* timing_mapped) {
    mtp_finish_kernel<<<1, 32, 0, s>>>(drafts_dev, tmp_dists, in_dev, slot_dists_pool, out_mapped,
                                       timing_mapped);
    CUDA_CHECK(cudaGetLastError());
}

void step_verify_to_mtp_bridge(
    const BatchStepInDev* batch_in_dev, const BatchStepOutDev* batch_out_dev,
    const kernels::SamplingConfig* seq_cfgs, const __nv_bfloat16* trunk_hidden,
    const int32_t* state_block_tables, int32_t max_pages_per_seq, int32_t W, int32_t depth,
    const uint32_t* draw_ctr_mapped, MtpStepInDev* mtp_in_dev, int32_t* mtp_btable_out,
    __nv_bfloat16* mtp_commit_h_out, kernels::SamplingConfig* mtp_cfg_out,
    FusedStepTimingDev* timing_mapped, cudaStream_t s) {
    if (W <= 0 || W > kStepMaxTokens) {
        throw std::invalid_argument("step_verify_to_mtp_bridge: W out of range");
    }
    if (depth <= 0 || depth > kMtpDrafts) {
        throw std::invalid_argument("step_verify_to_mtp_bridge: depth out of range");
    }
    verify_to_mtp_bridge_kernel<<<1, 256, 0, s>>>(
        batch_in_dev, batch_out_dev, seq_cfgs, trunk_hidden, state_block_tables, max_pages_per_seq,
        W, depth, draw_ctr_mapped, mtp_in_dev, mtp_btable_out, mtp_commit_h_out, mtp_cfg_out,
        timing_mapped);
    CUDA_CHECK(cudaGetLastError());
}

void step_mtp_batch_prep(const MtpBatchInDev* in_mapped, MtpBatchInDev* in_dev, int32_t B_bucket,
                         int32_t nt_w, int32_t* slot_token_counts,
                         const int32_t* state_block_tables, int32_t max_pages_per_seq,
                         const __nv_bfloat16* slot_hidden_pool, int32_t* mtp_btable_out,
                         __nv_bfloat16* mtp_commit_h_out, __nv_bfloat16* mtp_prev_h_out,
                         kernels::SamplingConfig* mtp_cfg_out, cudaStream_t s) {
    if (B_bucket <= 0) return;
    mtp_batch_prep_kernel<<<B_bucket, 256, 0, s>>>(in_mapped, in_dev, B_bucket, nt_w,
                                                   slot_token_counts, state_block_tables,
                                                   max_pages_per_seq, slot_hidden_pool,
                                                   mtp_btable_out, mtp_commit_h_out, mtp_prev_h_out,
                                                   mtp_cfg_out);
    CUDA_CHECK(cudaGetLastError());
}

void step_mtp_batch_finish(const int32_t* drafts_dev, const kernels::DraftDistribution* tmp_dists,
                           const MtpBatchInDev* in_dev, int32_t B_bucket, int32_t max_depth,
                           kernels::DraftDistribution* slot_dists_pool, MtpBatchOutDev* out_mapped,
                           cudaStream_t s) {
    if (B_bucket <= 0 || max_depth <= 0) return;
    mtp_batch_finish_kernel<<<B_bucket, 32, 0, s>>>(drafts_dev, tmp_dists, in_dev, B_bucket,
                                                    max_depth, slot_dists_pool, out_mapped);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::model
