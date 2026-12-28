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

__device__ __forceinline__ int32_t ld_acq_gpu_i32(const int32_t* p) noexcept {
    int32_t v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_rel_gpu_i32(int32_t* p, int32_t v) noexcept {
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ float ld_acq_gpu_f32(const float* p) noexcept {
    float v;
    asm volatile("ld.acquire.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_rel_gpu_f32(float* p, float v) noexcept {
    asm volatile("st.release.gpu.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ kernels::LocalTopKEntry ld_acq_gpu_topk(
    const kernels::LocalTopKEntry* p) noexcept {
    static_assert(sizeof(kernels::LocalTopKEntry) == sizeof(unsigned long long),
                  "LocalTopKEntry must be 8 bytes");
    unsigned long long bits;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(bits) : "l"(p) : "memory");
    kernels::LocalTopKEntry out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

__global__ void copy_batch_in_kernel(BatchStepInDev* __restrict__ dst,
                                     const BatchStepInDev* __restrict__ src, int32_t B,
                                     int32_t T_per_seq,
                                     FusedStepTimingDev* __restrict__ timing_mapped) {
    kernels::pdl_trigger();
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0 && timing_mapped != nullptr) {
        timing_mapped->t_start_ns = read_globaltimer_ns();
    }
    const int M = B * T_per_seq;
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
        dst->head_tiles.force_exact    = src->head_tiles.force_exact;
        dst->head_tiles.exact_row_mask = src->head_tiles.exact_row_mask;
        dst->has_seq_eos               = src->has_seq_eos;
    }
    for (int b = tid; b < B; b += static_cast<int>(blockDim.x)) {
        dst->active_slots[b]     = src->active_slots[b];
        dst->pos0[b]             = src->pos0[b];
        dst->forced_tokens[b]    = src->forced_tokens[b];
        dst->forced_count[b]     = src->forced_count[b];
        dst->draft_counts[b]     = src->draft_counts[b];
        dst->draft_kind[b]       = src->draft_kind[b];
        dst->enable_mtp[b]       = src->enable_mtp[b];
        dst->seq_steps[b]        = src->seq_steps[b];
        dst->remaining_tokens[b] = src->remaining_tokens[b];
        dst->seq_eos_tokens[b]   = src->seq_eos_tokens[b];
        dst->cfgs[b]             = src->cfgs[b];
    }
}

__global__ void copy_batch_out_kernel(BatchStepOutDev* __restrict__ dst,
                                      const BatchStepOutDev* __restrict__ src, int32_t B,
                                      int32_t T_per_seq) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    src           = kernels::pdl_coherent(src);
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
    __syncthreads();
    if (tid == 0) __threadfence_system();
}

__global__ void batch_prep_kernel(const BatchStepInDev* __restrict__ in, int32_t B,
                                  int32_t T_per_seq, int32_t* __restrict__ slot_token_counts,
                                  const int32_t* __restrict__ state_block_tables,
                                  int32_t max_pages_per_seq,
                                  kernels::SamplingConfig* __restrict__ seq_cfgs_out,
                                  kernels::SamplingConfig* __restrict__ row_cfgs_out,
                                  int32_t* __restrict__ batch_block_tables_out) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    in                 = kernels::pdl_coherent(in);
    state_block_tables = kernels::pdl_coherent(state_block_tables);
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
    const int32_t* src = state_block_tables +
                         static_cast<std::size_t>(slot) * static_cast<std::size_t>(max_pages_per_seq);
    int32_t* dst = batch_block_tables_out +
                   static_cast<std::size_t>(b) * static_cast<std::size_t>(max_pages_per_seq);
    for (int i = tid; i < pages; i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
    }
}

__device__ __forceinline__ unsigned long long topk_entry_key(kernels::LocalTopKEntry e) {
    if (e.token_id < 0 || e.token_id == INT_MAX || ::isnan(e.logit)) return 0ull;
    return kernels::sampling_sort_key(e.logit, e.token_id);
}

// Merges `local_topk[row]` (K) + optional `peer_topk[row]` (K) into exact descending
// `cand_val[0..n)` / `cand_idx[0..n)`. Supports fast 1-reg/lane K<=32 (MTP) and exact
// 4-reg/lane WarpTop128 K<=128 (target verify). Bit-identical regardless of rank ordering.
template <bool CoherentGpu = false>
__device__ __forceinline__ int warp_merge_topk_row(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, std::int64_t row, int K,
    const kernels::SamplingConfig& cfg, int lane, float* cand_val, int* cand_idx) {
    const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(K);
    if (K <= 32) {
        const kernels::LocalTopKEntry el =
            (lane < K) ? (CoherentGpu ? ld_acq_gpu_topk(local_topk + base + lane)
                                      : local_topk[base + lane])
                       : kernels::LocalTopKEntry{};
        const unsigned long long kl = (lane < K) ? topk_entry_key(el) : 0ull;
        unsigned long long merged   = kernels::sampling_warp_sort32_desc(kl, lane);
        if (peer_topk != nullptr) {
            const kernels::LocalTopKEntry ep =
                (lane < K) ? (CoherentGpu ? ld_acq_gpu_topk(peer_topk + base + lane)
                                          : peer_topk[base + lane])
                           : kernels::LocalTopKEntry{};
            const unsigned long long kp        = (lane < K) ? topk_entry_key(ep) : 0ull;
            const unsigned long long kp_sorted = kernels::sampling_warp_sort32_desc(kp, lane);
            merged = kernels::sampling_warp_merge_top32(merged, kp_sorted, lane);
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
    } else {
        kernels::WarpTop128 merged = kernels::warp_top128_zero();
        for (int off = 0; off < K; off += 32) {
            const int idx               = off + lane;
            const unsigned long long kl = (idx < K) ? topk_entry_key(local_topk[base + idx]) : 0ull;
            merged                      = kernels::warp_top128_merge_sorted32(
                merged, kernels::sampling_warp_sort32_desc(kl, lane), lane);
        }
        if (peer_topk != nullptr) {
            for (int off = 0; off < K; off += 32) {
                const int idx = off + lane;
                const unsigned long long kp =
                    (idx < K) ? topk_entry_key(peer_topk[base + idx]) : 0ull;
                merged = kernels::warp_top128_merge_sorted32(
                    merged, kernels::sampling_warp_sort32_desc(kp, lane), lane);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = r * 32 + lane;
            if (idx < K) {
                if (merged.k[r] != 0ull) {
                    cand_val[idx] = kernels::sampling_key_float(merged.k[r]);
                    cand_idx[idx] = kernels::sampling_key_index(merged.k[r]);
                } else {
                    cand_val[idx] = -CUDART_INF_F;
                    cand_idx[idx] = -1;
                }
            }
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
                                                 float* prob, float full_z = 0.0f) {
    if (!(cfg.temperature > 0.0f) || n <= 1 || !::isfinite(values[0])) return ids[0];
    const int support = kernels::sampling_support(cfg, values, n, prob, full_z);
    const float u     = kernels::sampling_uniform(cfg.seed, pos, kernels::kSamplePurposeDecode, 0u);
    return kernels::sampling_pick_from_support(ids, prob, support, -1, u);
}

__launch_bounds__(32) __global__ void batched_verify_accept_kernel(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk,
    const kernels::LocalTopKStats* __restrict__ local_stats,
    const kernels::LocalTopKStats* __restrict__ peer_stats, int32_t B, int32_t T_per_seq,
    int32_t K, const BatchStepInDev* __restrict__ in,
    const kernels::SamplingConfig* __restrict__ seq_cfgs, BatchStepOutDev* __restrict__ out,
    const kernels::DraftDistribution* __restrict__ slot_draft_dists, int32_t eos_token) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    local_topk       = kernels::pdl_coherent(local_topk);
    peer_topk        = kernels::pdl_coherent(peer_topk);
    local_stats      = kernels::pdl_coherent(local_stats);
    peer_stats       = kernels::pdl_coherent(peer_stats);
    in               = kernels::pdl_coherent(in);
    seq_cfgs         = kernels::pdl_coherent(seq_cfgs);
    slot_draft_dists = kernels::pdl_coherent(slot_draft_dists);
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
                const float full_z = kernels::sampling_full_z_for_row(
                    cfg, cand_val[0], local_stats, peer_stats, row_base);
                const int support = kernels::sampling_support(cfg, cand_val, n, prob, full_z);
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
            if (lane == 0) {
                for (int32_t col = 0; col < forced_cnt; ++col) {
                    seq_licensed[col] = seq_drafts[col];
                }
            }
            for (int32_t col = forced_cnt; col <= extent; ++col) {
                const int n = warp_merge_topk_row(local_topk, peer_topk, row_base + col, K, cfg,
                                                  lane, cand_val, cand_idx);
                if (lane == 0) {
                    const float full_z = kernels::sampling_full_z_for_row(
                        cfg, cand_val[0], local_stats, peer_stats, row_base + col);
                    const int support =
                        (n > 1 && ::isfinite(cand_val[0]))
                            ? kernels::sampling_support(cfg, cand_val, n, prob, full_z)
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
        } else {
            for (int32_t col = 0; col <= extent; ++col) {
                if (col < forced_cnt) {
                    if (lane == 0) {
                        seq_licensed[col] = seq_drafts[col];
                        ++accepted;
                    }
                    __syncwarp();
                    continue;
                }
                const int n = warp_merge_topk_row(local_topk, peer_topk, row_base + col, K, cfg,
                                                  lane, cand_val, cand_idx);
                if (lane == 0 && !s_stop) {
                    const float full_z = kernels::sampling_full_z_for_row(
                        cfg, cand_val[0], local_stats, peer_stats, row_base + col);
                    if (col < extent) {
                        const int32_t d = seq_drafts[col];
                        if (greedy || cfg.replay_seed) {
                            const int target = plain_target_draw(cfg, p0 + col, cand_val, cand_idx,
                                                                 n, prob, full_z);
                            if (d == target) {
                                seq_licensed[col] = d;
                                ++accepted;
                            } else {
                                terminal = target;
                                s_stop   = 1;
                            }
                        } else {
                            const int support =
                                (n > 1 && ::isfinite(cand_val[0]))
                                    ? kernels::sampling_support(cfg, cand_val, n, prob, full_z)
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
                                const int qn = dd->n < kernels::kDraftSupport
                                                   ? dd->n
                                                   : kernels::kDraftSupport;
                                for (int j = 0; j < qn; ++j) {
                                    if (dd->ids[j] == d) {
                                        q_d   = dd->probs[j];
                                        has_q = true;
                                        break;
                                    }
                                }
                            }
                            const float u = kernels::sampling_uniform(
                                cfg.seed, p0 + col + 1, kernels::kSamplePurposeSpeculativeAccept,
                                0u);
                            if (u * q_d < p_d) {
                                seq_licensed[col] = d;
                                ++accepted;
                            } else {
                                const float u_corr = kernels::sampling_uniform(
                                    cfg.seed, p0 + col + 1,
                                    kernels::kSamplePurposeSpeculativeCorrection, 0u);
                                if (has_q) {
                                    const int qn = dd->n < kernels::kDraftSupport
                                                       ? dd->n
                                                       : kernels::kDraftSupport;
                                    terminal = kernels::sampling_pick_residual(
                                        cand_idx, prob, support, dd->ids, dd->probs, qn, u_corr);
                                } else {
                                    terminal = kernels::sampling_pick_from_support(
                                        cand_idx, prob, support, d, u_corr);
                                }
                                s_stop = 1;
                            }
                        }
                    } else {
                        if (cfg.replay_seed || greedy || n <= 1 || !::isfinite(cand_val[0])) {
                            terminal = plain_target_draw(cfg, p0 + col, cand_val, cand_idx, n, prob,
                                                         full_z);
                        } else {
                            const int support =
                                kernels::sampling_support(cfg, cand_val, n, prob, full_z);
                            const float u_bonus = kernels::sampling_uniform(
                                cfg.seed, p0 + extent + 1, kernels::kSamplePurposeSpeculativeBonus,
                                0u);
                            terminal = kernels::sampling_pick_from_support(cand_idx, prob, support,
                                                                           -1, u_bonus);
                        }
                        s_stop = 1;
                    }
                }
                __syncwarp();
                if (s_stop) break;
            }
        }
    }

    if (lane == 0) {
        seq_licensed[accepted] = terminal;
        int32_t produced       = accepted + 1;
        const int32_t seq_eos  = (in->has_seq_eos != 0) ? in->seq_eos_tokens[b] : eos_token;
        // Truncate immediately at EOS if emitted inside accepted drafts so counts stay exact.
        if (seq_eos >= 0) {
            for (int32_t i = 0; i < produced; ++i) {
                if (seq_licensed[i] == seq_eos) {
                    produced = i + 1;
                    accepted = i;
                    terminal = seq_eos;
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

__device__ __forceinline__ int draft_clamp_renorm(float* prob, int kept) {
    if (kept <= kernels::kDraftSupport) return kept;
    kept      = kernels::kDraftSupport;
    float sum = 0.0f;
    for (int i = 0; i < kept; ++i) sum += prob[i];
    if (sum > 0.0f) {
        const float inv = 1.0f / sum;
        for (int i = 0; i < kept; ++i) prob[i] *= inv;
    }
    return kept;
}

__launch_bounds__(32) __global__ void mtp_sample_from_topk_kernel(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, int32_t B, int32_t K,
    const kernels::SamplingConfig* __restrict__ seq_cfgs, const int32_t* __restrict__ positions,
    int32_t draft_idx, const uint32_t* __restrict__ draw_counters, int32_t* __restrict__ out_tokens,
    kernels::DraftDistribution* __restrict__ out_dists) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    local_topk    = kernels::pdl_coherent(local_topk);
    peer_topk     = kernels::pdl_coherent(peer_topk);
    seq_cfgs      = kernels::pdl_coherent(seq_cfgs);
    positions     = kernels::pdl_coherent(positions);
    draw_counters = kernels::pdl_coherent(draw_counters);
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int lane = static_cast<int>(threadIdx.x);
    if (positions != nullptr && positions[b] < 0) {
        if (lane == 0) {
            out_tokens[b] = 0;
            if (out_dists) out_dists[b].n = 0;
        }
        return;
    }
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
    const int n_draft            = n < kernels::kDraftSupport ? n : kernels::kDraftSupport;
    const int support            = kernels::sampling_support(dcfg, cand_val, n_draft, prob);

    // Optional probability mass truncation `draft_cut[slot]`.
    int kept        = support;
    const float cut = cfg.draft_cut[slot];
    if (cut > 0.0f && cut < 1.0f && support > 1) {
        float acc = 0.0f;
        kept      = 0;
        for (int i = 0; i < support; ++i) {
            acc += prob[i];
            ++kept;
            if (acc >= cut) break;
        }
        const float inv = (acc > 0.0f) ? (1.0f / acc) : 1.0f;
        for (int i = 0; i < kept; ++i) prob[i] *= inv;
    }
    kept = draft_clamp_renorm(prob, kept);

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
    kernels::pdl_wait();
    kernels::pdl_trigger();
    trunk_hidden   = kernels::pdl_coherent(trunk_hidden);
    active_slots   = kernels::pdl_coherent(active_slots);
    licensed_count = kernels::pdl_coherent(licensed_count);
    const int b = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int32_t slot = active_slots[b];
    if (slot < 0) return;
    const int32_t cnt = licensed_count[b];
    if (j >= cnt) return;

    constexpr int kVecCols     = dims::kHidden >> 3;  // 384 uint4s = 3072 BF16
    const std::int64_t src_row = static_cast<std::int64_t>(b) * T_per_seq + j;
    const std::int64_t dst_row = static_cast<std::int64_t>(slot) * kStepMaxTokens + j;
    const uint4* sv            = reinterpret_cast<const uint4*>(trunk_hidden + src_row * dims::kHidden);
    uint4* dv                  = reinterpret_cast<uint4*>(slot_hidden_pool + dst_row * dims::kHidden);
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
    CUDA_CHECK(kernels::pdl_launch(copy_batch_out_kernel, dim3(1), dim3(256), 0, s, dst, src, B,
                                   T_per_seq));
}

void step_batch_prep(const BatchStepInDev* in, int32_t B, int32_t T_per_seq,
                     int32_t* slot_token_counts, const int32_t* state_block_tables,
                     int32_t max_pages_per_seq, kernels::SamplingConfig* seq_cfgs_out,
                     kernels::SamplingConfig* row_cfgs_out, int32_t* batch_block_tables_out,
                     cudaStream_t s) {
    if (B <= 0) return;
    CUDA_CHECK(kernels::pdl_launch(batch_prep_kernel, dim3(static_cast<unsigned int>(B)), dim3(128),
                                   0, s, in, B, T_per_seq, slot_token_counts, state_block_tables,
                                   max_pages_per_seq, seq_cfgs_out, row_cfgs_out,
                                   batch_block_tables_out));
}

void step_batched_verify_accept(const kernels::LocalTopKEntry* local_topk,
                                const kernels::LocalTopKEntry* peer_topk, int32_t B,
                                int32_t T_per_seq, int32_t K, const BatchStepInDev* in,
                                const kernels::SamplingConfig* seq_cfgs, BatchStepOutDev* out,
                                const kernels::DraftDistribution* slot_draft_dists,
                                int32_t eos_token, cudaStream_t s,
                                const kernels::LocalTopKStats* local_stats,
                                const kernels::LocalTopKStats* peer_stats) {
    if (B <= 0) return;
    CUDA_CHECK(kernels::pdl_launch(batched_verify_accept_kernel, dim3(static_cast<unsigned int>(B)),
                                   dim3(32), 0, s, local_topk, peer_topk, local_stats, peer_stats,
                                   B, T_per_seq, K, in, seq_cfgs, out, slot_draft_dists,
                                   eos_token));
}

void step_mtp_sample_from_topk(const kernels::LocalTopKEntry* local_topk,
                               const kernels::LocalTopKEntry* peer_topk, int32_t B, int32_t K,
                               const kernels::SamplingConfig* seq_cfgs, const int32_t* positions,
                               int32_t draft_idx, const uint32_t* draw_counters,
                               int32_t* out_tokens, kernels::DraftDistribution* out_dists,
                               cudaStream_t s) {
    if (B <= 0) return;
    CUDA_CHECK(kernels::pdl_launch(mtp_sample_from_topk_kernel, dim3(static_cast<unsigned int>(B)),
                                   dim3(32), 0, s, local_topk, peer_topk, B, K, seq_cfgs, positions,
                                   draft_idx, draw_counters, out_tokens, out_dists));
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
    CUDA_CHECK(kernels::pdl_launch(
        save_committed_hidden_kernel,
        dim3(static_cast<unsigned int>(T_per_seq), static_cast<unsigned int>(B)), dim3(256), 0, s,
        trunk_hidden, B, T_per_seq, active_slots, licensed_count, slot_hidden_pool));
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
                                kernels::SamplingConfig* __restrict__ mtp_cfg_out,
                                int32_t cfg_copies) {
    kernels::pdl_trigger();
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        *in_dev                    = *in_mapped;
        const int32_t slot         = in_dev->slot;
        kernels::SamplingConfig cf = in_dev->cfg;
        cf.token_counts =
            (slot >= 0 && cf.uses_token_counts() && slot_token_counts != nullptr)
                ? (slot_token_counts + static_cast<std::size_t>(slot) * dims::kVocab)
                : nullptr;
        const int32_t n_cfg = (cfg_copies > 0) ? cfg_copies : 1;
        for (int32_t i = 0; i < n_cfg; ++i) mtp_cfg_out[i] = cf;
    }
    __syncthreads();

    const int32_t slot = in_dev->slot;
    const int32_t cnt  = in_dev->commit_count;
    if (slot < 0) return;

    // Copy physical KV block table for this slot up to dpos[kMtpDrafts - 1].
    if (state_block_tables != nullptr && mtp_btable_out != nullptr) {
        int32_t pages = (in_dev->dpos[kMtpDrafts - 1] + 64) / 64;
        if (pages > max_pages_per_seq) pages = max_pages_per_seq;
        const int32_t* src = state_block_tables +
                             static_cast<std::size_t>(slot) *
                                 static_cast<std::size_t>(max_pages_per_seq);
        for (int i = tid; i < pages; i += static_cast<int>(blockDim.x)) {
            mtp_btable_out[i] = src[i];
        }
    }

    // Copy committed trunk hidden rows [0..cnt) into contiguous mtp_commit_h_out.
    constexpr int kVecCols = dims::kHidden >> 3;  // 384 uint4s = 3072 BF16
    const int total_vecs   = cnt * kVecCols;
    const uint4* sv        = reinterpret_cast<const uint4*>(
        slot_hidden_pool + static_cast<std::size_t>(slot) * kStepMaxTokens * dims::kHidden);
    uint4* dv = reinterpret_cast<uint4*>(mtp_commit_h_out);
    for (int i = tid; i < total_vecs; i += static_cast<int>(blockDim.x)) {
        dv[i] = sv[i];
    }
}

__global__ void mtp_finish_kernel(const int32_t* drafts_dev,
                                  const kernels::DraftDistribution* tmp_dists,
                                  const MtpStepInDev* in_dev,
                                  kernels::DraftDistribution* __restrict__ slot_dists_pool,
                                  MtpStepOutDev* __restrict__ out_mapped,
                                  FusedStepTimingDev* __restrict__ timing_mapped,
                                  const int32_t* actual_depth_dev,
                                  const int32_t* choose_tree4_dev,
                                  const int32_t* b1_dev,
                                  kernels::DraftDistribution* __restrict__ slot_tree_dists_pool,
                                  const int32_t* tail_p1_toks,
                                  const int32_t* tail_p2_toks,
                                  const kernels::DraftDistribution* tail_p1_dists,
                                  const kernels::DraftDistribution* tail_p2_dists,
                                  MtpTreeTailOutDev* __restrict__ tail_out_mapped) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    drafts_dev       = kernels::pdl_coherent(drafts_dev);
    tmp_dists        = kernels::pdl_coherent(tmp_dists);
    in_dev           = kernels::pdl_coherent(in_dev);
    actual_depth_dev = kernels::pdl_coherent(actual_depth_dev);
    choose_tree4_dev = kernels::pdl_coherent(choose_tree4_dev);
    b1_dev           = kernels::pdl_coherent(b1_dev);
    tail_p1_toks     = kernels::pdl_coherent(tail_p1_toks);
    tail_p2_toks     = kernels::pdl_coherent(tail_p2_toks);
    tail_p1_dists    = kernels::pdl_coherent(tail_p1_dists);
    tail_p2_dists    = kernels::pdl_coherent(tail_p2_dists);

    const int tid      = static_cast<int>(threadIdx.x);
    const int32_t slot = ld_acq_gpu_i32(&in_dev->slot);
    const int32_t tree_m = choose_tree4_dev ? ld_acq_gpu_i32(choose_tree4_dev) : 0;

    if (tree_m >= 5 && tail_p1_toks != nullptr) {
        if (tid == 0) {
            const int32_t a1 = ld_acq_gpu_i32(drafts_dev + 0);
            const int32_t a2 = ld_acq_gpu_i32(tail_p1_toks + 0);
            const int32_t b2 = ld_acq_gpu_i32(tail_p1_toks + 1);
            const int32_t a3 = (tree_m >= 6 && tail_p2_toks != nullptr)
                                   ? ld_acq_gpu_i32(tail_p2_toks + 0)
                                   : 0;
            const int32_t b3 = (tree_m >= 7 && tail_p2_toks != nullptr)
                                   ? ld_acq_gpu_i32(tail_p2_toks + 1)
                                   : 0;
            out_mapped->drafts[0] = a1;
            out_mapped->drafts[1] = a2;
            out_mapped->drafts[2] = a3;
            for (int i = 3; i < kMtpDrafts; ++i) out_mapped->drafts[i] = 0;
            if (tail_out_mapped != nullptr) {
                tail_out_mapped->a2 = a2;
                tail_out_mapped->b2 = b2;
                tail_out_mapped->a3 = a3;
                tail_out_mapped->b3 = b3;
            }
            if (slot >= 0 && tail_p1_dists != nullptr) {
                if (slot_dists_pool != nullptr) {
                    auto* lin = slot_dists_pool + static_cast<std::size_t>(slot) * kMtpDrafts;
                    lin[1]    = tail_p1_dists[0];
                    if (tree_m >= 6 && tail_p2_dists != nullptr) lin[2] = tail_p2_dists[0];
                }
                if (slot_tree_dists_pool != nullptr) {
                    auto* td =
                        slot_tree_dists_pool +
                        static_cast<std::size_t>(slot) * kernels::kSpecTreeMaxNodes;
                    if (tree_m == 5) {
                        td[1] = tail_p1_dists[0];
                        td[3] = tail_p1_dists[1];
                    } else {
                        td[1] = tail_p1_dists[0];
                        td[4] = tail_p1_dists[1];
                        if (tree_m >= 6 && tail_p2_dists != nullptr) td[2] = tail_p2_dists[0];
                        if (tree_m >= 7 && tail_p2_dists != nullptr) td[5] = tail_p2_dists[1];
                    }
                }
            }
        }
    } else if (tid < kMtpDrafts) {
        out_mapped->drafts[tid] = ld_acq_gpu_i32(drafts_dev + tid);
        if (slot >= 0 && tmp_dists != nullptr) {
            if (slot_dists_pool != nullptr) {
                slot_dists_pool[static_cast<std::size_t>(slot) * kMtpDrafts + tid] = tmp_dists[tid];
            }
            if (slot_tree_dists_pool != nullptr) {
                slot_tree_dists_pool[static_cast<std::size_t>(slot) * kernels::kSpecTreeMaxNodes +
                                     tid] = tmp_dists[tid];
            }
        }
    }
    if (tid == 0) {
        out_mapped->actual_depth = actual_depth_dev ? ld_acq_gpu_i32(actual_depth_dev) : 0;
        out_mapped->choose_tree4 = tree_m;
        out_mapped->b1           = b1_dev ? ld_acq_gpu_i32(b1_dev) : -1;
        if (timing_mapped != nullptr) {
            timing_mapped->t_end_ns = read_globaltimer_ns();
        }
    }
    __syncwarp();
    if (tid == 0) __threadfence_system();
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
    kernels::pdl_wait();
    kernels::pdl_trigger();
    batch_in_dev       = kernels::pdl_coherent(batch_in_dev);
    batch_out_dev      = kernels::pdl_coherent(batch_out_dev);
    seq_cfgs           = kernels::pdl_coherent(seq_cfgs);
    trunk_hidden       = kernels::pdl_coherent(trunk_hidden);
    state_block_tables = kernels::pdl_coherent(state_block_tables);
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
        const int32_t* src_bt = state_block_tables +
                                static_cast<std::size_t>(slot) *
                                    static_cast<std::size_t>(max_pages_per_seq);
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
            const uint4* sv  = reinterpret_cast<const uint4*>(trunk_hidden);
            uint4* dv_live   = dv + pad_vecs;
            const int live_v = cnt * kVecCols;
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
                                      kernels::SamplingConfig* __restrict__ mtp_cfg_out,
                                      bool fused_stage0) {
    kernels::pdl_trigger();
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
    const uint4 z          = make_uint4(0u, 0u, 0u, 0u);
    uint4* dst_prev        = (mtp_prev_h_out != nullptr)
                                 ? reinterpret_cast<uint4*>(
                                       mtp_prev_h_out + static_cast<std::size_t>(b) * dims::kHidden)
                                 : nullptr;

    if (slot >= 0) {
        if (state_block_tables != nullptr && mtp_btable_out != nullptr && pages > 0) {
            const int32_t clamped = (pages > max_pages_per_seq) ? max_pages_per_seq : pages;
            const int32_t* src_bt = state_block_tables +
                                    static_cast<std::size_t>(slot) *
                                        static_cast<std::size_t>(max_pages_per_seq);
            int32_t* dst_bt = mtp_btable_out +
                              static_cast<std::size_t>(b) *
                                  static_cast<std::size_t>(max_pages_per_seq);
            for (int i = tid; i < clamped; i += static_cast<int>(blockDim.x)) {
                dst_bt[i] = src_bt[i];
            }
        }
        if (dst_prev != nullptr) {
            const int32_t term_r  = (cnt > 0) ? (cnt - 1) : 0;
            const uint4* src_term = reinterpret_cast<const uint4*>(
                slot_hidden_pool +
                (static_cast<std::size_t>(slot) * kStepMaxTokens + static_cast<std::size_t>(term_r)) *
                    dims::kHidden);
            for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
                dst_prev[i] = src_term[i];
            }
        }
        if (nt_w > 0 && mtp_commit_h_out != nullptr) {
            if (fused_stage0) {
                // Right-align committed rows [0..clamped_cnt) at [pad_left..nt_w); zero [0..pad_left).
                const int32_t clamped_cnt = (cnt < 0) ? 0 : (cnt > nt_w ? nt_w : cnt);
                const int32_t pad_left    = nt_w - clamped_cnt;
                for (int r = 0; r < nt_w; ++r) {
                    uint4* dv = reinterpret_cast<uint4*>(
                        mtp_commit_h_out + static_cast<std::size_t>(b * nt_w + r) * dims::kHidden);
                    if (r < pad_left) {
                        for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
                            dv[i] = z;
                        }
                    } else {
                        const int32_t sr = r - pad_left;
                        const uint4* sv  = reinterpret_cast<const uint4*>(
                            slot_hidden_pool +
                            (static_cast<std::size_t>(slot) * kStepMaxTokens +
                             static_cast<std::size_t>(sr)) *
                                dims::kHidden);
                        for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
                            dv[i] = sv[i];
                        }
                    }
                }
            } else {
                const int32_t n_nt = (cnt > 1) ? (cnt - 1) : 0;
                for (int r = 0; r < nt_w; ++r) {
                    const int32_t sr = (r < n_nt) ? r : 0;
                    const uint4* sv  = reinterpret_cast<const uint4*>(
                        slot_hidden_pool +
                        (static_cast<std::size_t>(slot) * kStepMaxTokens +
                         static_cast<std::size_t>(sr)) *
                            dims::kHidden);
                    uint4* dv = reinterpret_cast<uint4*>(
                        mtp_commit_h_out + static_cast<std::size_t>(b * nt_w + r) * dims::kHidden);
                    for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
                        dv[i] = sv[i];
                    }
                }
            }
        }
    } else {
        if (dst_prev != nullptr) {
            for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
                dst_prev[i] = z;
            }
        }
        if (nt_w > 0 && mtp_commit_h_out != nullptr) {
            uint4* dv_base = reinterpret_cast<uint4*>(
                mtp_commit_h_out + static_cast<std::size_t>(b * nt_w) * dims::kHidden);
            const int total = nt_w * kVecCols;
            for (int i = tid; i < total; i += static_cast<int>(blockDim.x)) {
                dv_base[i] = z;
            }
        }
    }
}

__global__ void mtp_batch_finish_kernel(const int32_t* drafts_dev,
                                        const kernels::DraftDistribution* tmp_dists,
                                        const MtpBatchInDev* in_dev, int32_t B_bucket,
                                        int32_t max_depth,
                                        kernels::DraftDistribution* __restrict__ slot_dists_pool,
                                        MtpBatchOutDev* __restrict__ out_mapped,
                                        FusedStepTimingDev* __restrict__ timing_mapped,
                                        const int32_t* actual_depth_dev) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    drafts_dev       = kernels::pdl_coherent(drafts_dev);
    tmp_dists        = kernels::pdl_coherent(tmp_dists);
    in_dev           = kernels::pdl_coherent(in_dev);
    actual_depth_dev = kernels::pdl_coherent(actual_depth_dev);

    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (b >= B_bucket) return;
    const int32_t slot = ld_acq_gpu_i32(&in_dev->slots[b]);
    const int32_t dep  = actual_depth_dev ? ld_acq_gpu_i32(actual_depth_dev + b)
                                          : ld_acq_gpu_i32(&in_dev->depth[b]);
    if (tid < max_depth && drafts_dev != nullptr) {
        out_mapped->drafts[tid][b] =
            ld_acq_gpu_i32(drafts_dev + static_cast<std::size_t>(tid) * B_bucket + b);
        if (slot >= 0 && tid < dep && slot_dists_pool != nullptr && tmp_dists != nullptr) {
            slot_dists_pool[static_cast<std::size_t>(slot) * kMtpDrafts + tid] =
                tmp_dists[static_cast<std::size_t>(tid) * B_bucket + b];
        }
    }
    if (tid == 0) {
        out_mapped->actual_depth[b] = (slot >= 0 && dep > 0) ? dep : 0;
        if (b == 0 && timing_mapped != nullptr) {
            timing_mapped->t_end_ns = read_globaltimer_ns();
        }
    }
    __syncwarp();
    if (tid == 0) __threadfence_system();
}

__global__ void batched_verify_to_mtp_bridge_kernel(
    const BatchStepInDev* __restrict__ batch_in_dev,
    const BatchStepOutDev* __restrict__ batch_out_dev,
    const kernels::SamplingConfig* __restrict__ seq_cfgs,
    const __nv_bfloat16* __restrict__ trunk_hidden,
    const int32_t* __restrict__ state_block_tables, int32_t max_pages_per_seq, int32_t B_bucket,
    int32_t T_bucket, int32_t max_depth, int32_t eos_token, int32_t capacity,
    const MtpBatchInDev* __restrict__ mtp_batch_in_mapped,
    MtpBatchInDev* __restrict__ mtp_batch_in_dev, int32_t* __restrict__ mtp_btable_out,
    __nv_bfloat16* __restrict__ mtp_commit_h_out, __nv_bfloat16* __restrict__ mtp_prev_h_out,
    kernels::SamplingConfig* __restrict__ mtp_cfg_out,
    FusedStepTimingDev* __restrict__ timing_mapped, float* __restrict__ batch_cum_reach_dev,
    int32_t* __restrict__ batch_actual_depth_dev) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    batch_in_dev       = kernels::pdl_coherent(batch_in_dev);
    batch_out_dev      = kernels::pdl_coherent(batch_out_dev);
    seq_cfgs           = kernels::pdl_coherent(seq_cfgs);
    trunk_hidden       = kernels::pdl_coherent(trunk_hidden);
    state_block_tables = kernels::pdl_coherent(state_block_tables);

    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (b >= B_bucket) return;

    if (tid == 0) {
        if (batch_cum_reach_dev != nullptr) st_rel_gpu_f32(batch_cum_reach_dev + b, 1.0f);
        if (batch_actual_depth_dev != nullptr) st_rel_gpu_i32(batch_actual_depth_dev + b, 0);
    }

    if (b == 0 && tid == 0) {
        if (timing_mapped != nullptr) {
            timing_mapped->t_mid_ns = read_globaltimer_ns();
        }
        mtp_batch_in_dev->B_active  = mtp_batch_in_mapped->B_active;
        mtp_batch_in_dev->nt_w      = (T_bucket > 1) ? T_bucket : 0;
        mtp_batch_in_dev->max_depth = max_depth;
    }

    if (tid == 0) {
        const int32_t slot   = batch_in_dev->active_slots[b];
        const int32_t start  = batch_in_dev->pos0[b];
        const int32_t en_mtp = batch_in_dev->enable_mtp[b];
        int32_t cnt          = (slot >= 0) ? batch_out_dev->licensed_count[b] : 0;
        if (cnt < 0) cnt = 0;
        if (cnt > T_bucket) cnt = T_bucket;

        const int32_t base   = b * T_bucket;
        const int32_t seq_eos =
            (batch_in_dev->has_seq_eos != 0) ? batch_in_dev->seq_eos_tokens[b] : eos_token;
        const int32_t last_tok = (cnt > 0) ? batch_out_dev->licensed[base + cnt - 1] : -1;
        const bool hit_eos     = (seq_eos >= 0 && cnt > 0 && last_tok == seq_eos);

        const int32_t rem       = batch_in_dev->remaining_tokens[b];
        const int32_t rem_after = (rem > 0) ? (rem - cnt) : 999999;
        const int32_t vp        = mtp_batch_in_mapped->copy_pages[b];
        const int32_t vp_pos    = (vp > 0) ? (vp * 64) : capacity;
        const int32_t mpos      = (vp_pos < capacity) ? vp_pos : capacity;
        const int32_t d0        = start + cnt - 1;

        const bool active = (slot >= 0) && (start >= 0) && (cnt > 0) && (en_mtp != 0) && !hit_eos &&
                            (rem_after > 0) && (d0 < mpos) && (d0 + 1 < capacity);
        if (!active) {
            mtp_batch_in_dev->slots[b]        = -1;
            mtp_batch_in_dev->commit_count[b] = 0;
            mtp_batch_in_dev->depth[b]        = 0;
            mtp_batch_in_dev->copy_pages[b]   = 0;
            mtp_batch_in_dev->term_toks[b]    = 0;
            mtp_batch_in_dev->draw_ctr[b]     = 0u;
            const kernels::SamplingConfig empty_cfg{};
            mtp_batch_in_dev->cfgs[b] = empty_cfg;
            mtp_cfg_out[b]            = empty_cfg;
            for (int32_t d = 0; d < kMtpDrafts; ++d) {
                mtp_batch_in_dev->dpos[d][b] = -1;
            }
            if (T_bucket > 1) {
                for (int32_t r = 0; r < T_bucket; ++r) {
                    mtp_batch_in_dev->nt_toks[base + r] = 0;
                    mtp_batch_in_dev->nt_pos[base + r]  = -1;
                }
            }
        } else {
            int32_t eff_d = mtp_batch_in_mapped->depth[b];
            if (eff_d < 0) eff_d = 0;
            if (eff_d > max_depth) eff_d = max_depth;
            if (eff_d > kMtpDrafts) eff_d = kMtpDrafts;
            if (eff_d > rem_after - 1) eff_d = rem_after - 1;
            if (eff_d > mpos - d0) eff_d = mpos - d0;
            if (eff_d < 0) eff_d = 0;

            int32_t needed_pages = (d0 + (eff_d > 0 ? eff_d : 1) + 63) / 64;
            if (needed_pages < 0) needed_pages = 0;
            if (vp > 0 && needed_pages > vp) needed_pages = vp;
            if (needed_pages > max_pages_per_seq) needed_pages = max_pages_per_seq;

            const int32_t safe_term = (last_tok >= 0) ? last_tok : 0;
            mtp_batch_in_dev->slots[b]        = slot;
            mtp_batch_in_dev->commit_count[b] = cnt;
            mtp_batch_in_dev->depth[b]        = eff_d;
            mtp_batch_in_dev->copy_pages[b]   = needed_pages;
            mtp_batch_in_dev->term_toks[b]    = safe_term;
            mtp_batch_in_dev->draw_ctr[b]     = (eff_d > 0) ? mtp_batch_in_mapped->draw_ctr[b] : 0u;
            const kernels::SamplingConfig cf  = seq_cfgs[b];
            mtp_batch_in_dev->cfgs[b]         = cf;
            mtp_cfg_out[b]                    = cf;
            for (int32_t d = 0; d < kMtpDrafts; ++d) {
                if (d == 0) {
                    // When T_bucket > 1, KV append reads nt_pos while dpos[0] drives Pass-0
                    // sampling and MTP MoE filler-row masking, so eff_d == 0 slots skip both!
                    // When T_bucket == 1, Pass 0 uses dpos[0] directly for KV append.
                    mtp_batch_in_dev->dpos[0][b] = (T_bucket > 1 && eff_d <= 0) ? -1 : d0;
                } else {
                    mtp_batch_in_dev->dpos[d][b] = (d < eff_d) ? (d0 + d) : -1;
                }
            }
            if (T_bucket > 1) {
                const int32_t pad_left = T_bucket - cnt;
                for (int32_t r = 0; r < T_bucket; ++r) {
                    if (r < pad_left) {
                        mtp_batch_in_dev->nt_toks[base + r] = 0;
                        mtp_batch_in_dev->nt_pos[base + r]  = -1;
                    } else {
                        const int32_t src = r - pad_left;
                        const int32_t tk  = batch_out_dev->licensed[base + src];
                        mtp_batch_in_dev->nt_toks[base + r] = (tk >= 0) ? tk : 0;
                        mtp_batch_in_dev->nt_pos[base + r]  = start + src;
                    }
                }
            }
        }
    }
    __syncthreads();

    const int32_t slot  = mtp_batch_in_dev->slots[b];
    const int32_t cnt   = mtp_batch_in_dev->commit_count[b];
    const int32_t pages = mtp_batch_in_dev->copy_pages[b];

    if (slot >= 0 && state_block_tables != nullptr && mtp_btable_out != nullptr && pages > 0) {
        const int32_t clamped = (pages > max_pages_per_seq) ? max_pages_per_seq : pages;
        const int32_t* src_bt = state_block_tables +
                                static_cast<std::size_t>(slot) *
                                    static_cast<std::size_t>(max_pages_per_seq);
        int32_t* dst_bt = mtp_btable_out +
                          static_cast<std::size_t>(b) *
                              static_cast<std::size_t>(max_pages_per_seq);
        for (int i = tid; i < clamped; i += static_cast<int>(blockDim.x)) {
            dst_bt[i] = src_bt[i];
        }
    }

    constexpr int kVecCols = dims::kHidden >> 3;  // 384 uint4s = 3072 BF16
    const uint4 z          = make_uint4(0u, 0u, 0u, 0u);
    if (T_bucket <= 1) {
        if (mtp_prev_h_out != nullptr) {
            uint4* dv = reinterpret_cast<uint4*>(
                mtp_prev_h_out + static_cast<std::size_t>(b) * dims::kHidden);
            if (slot >= 0 && cnt > 0 && trunk_hidden != nullptr) {
                const uint4* sv = reinterpret_cast<const uint4*>(
                    trunk_hidden + static_cast<std::size_t>(b) * dims::kHidden);
                for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
                    dv[i] = sv[i];
                }
            } else {
                for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
                    dv[i] = z;
                }
            }
        }
    } else if (mtp_commit_h_out != nullptr) {
        const int32_t pad_left = (slot >= 0 && cnt > 0) ? (T_bucket - cnt) : T_bucket;
        for (int32_t r = 0; r < T_bucket; ++r) {
            uint4* dv = reinterpret_cast<uint4*>(
                mtp_commit_h_out + static_cast<std::size_t>(b * T_bucket + r) * dims::kHidden);
            if (r < pad_left || trunk_hidden == nullptr) {
                for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
                    dv[i] = z;
                }
            } else {
                const int32_t sr = r - pad_left;
                const uint4* sv  = reinterpret_cast<const uint4*>(
                    trunk_hidden + static_cast<std::size_t>(b * T_bucket + sr) * dims::kHidden);
                for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
                    dv[i] = sv[i];
                }
            }
        }
    }
}

}  // namespace

void step_mtp_prep(const MtpStepInDev* in_mapped, MtpStepInDev* in_dev, int32_t* slot_token_counts,
                   const int32_t* state_block_tables, int32_t max_pages_per_seq,
                   const __nv_bfloat16* slot_hidden_pool, int32_t* mtp_btable_out,
                   __nv_bfloat16* mtp_commit_h_out, kernels::SamplingConfig* mtp_cfg_out,
                   cudaStream_t s, int32_t cfg_copies) {
    mtp_prep_kernel<<<1, 256, 0, s>>>(in_mapped, in_dev, slot_token_counts, state_block_tables,
                                      max_pages_per_seq, slot_hidden_pool, mtp_btable_out,
                                      mtp_commit_h_out, mtp_cfg_out, cfg_copies);
    CUDA_CHECK(cudaGetLastError());
}

void step_mtp_finish(const int32_t* drafts_dev, const kernels::DraftDistribution* tmp_dists,
                     const MtpStepInDev* in_dev, kernels::DraftDistribution* slot_dists_pool,
                     MtpStepOutDev* out_mapped, cudaStream_t s, FusedStepTimingDev* timing_mapped,
                     const int32_t* actual_depth_dev, const int32_t* choose_tree4_dev,
                     const int32_t* b1_dev, kernels::DraftDistribution* slot_tree_dists_pool,
                     const int32_t* tail_p1_toks, const int32_t* tail_p2_toks,
                     const kernels::DraftDistribution* tail_p1_dists,
                     const kernels::DraftDistribution* tail_p2_dists,
                     MtpTreeTailOutDev* tail_out_mapped) {
    CUDA_CHECK(kernels::pdl_launch(mtp_finish_kernel, dim3(1), dim3(32), 0, s, drafts_dev,
                                   tmp_dists, in_dev, slot_dists_pool, out_mapped, timing_mapped,
                                   actual_depth_dev, choose_tree4_dev, b1_dev, slot_tree_dists_pool,
                                   tail_p1_toks, tail_p2_toks, tail_p1_dists, tail_p2_dists,
                                   tail_out_mapped));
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
    CUDA_CHECK(kernels::pdl_launch(
        verify_to_mtp_bridge_kernel, dim3(1), dim3(256), 0, s, batch_in_dev, batch_out_dev,
        seq_cfgs, trunk_hidden, state_block_tables, max_pages_per_seq, W, depth, draw_ctr_mapped,
        mtp_in_dev, mtp_btable_out, mtp_commit_h_out, mtp_cfg_out, timing_mapped));
}

void step_mtp_batch_prep(const MtpBatchInDev* in_mapped, MtpBatchInDev* in_dev, int32_t B_bucket,
                         int32_t nt_w, int32_t* slot_token_counts,
                         const int32_t* state_block_tables, int32_t max_pages_per_seq,
                         const __nv_bfloat16* slot_hidden_pool, int32_t* mtp_btable_out,
                         __nv_bfloat16* mtp_commit_h_out, __nv_bfloat16* mtp_prev_h_out,
                         kernels::SamplingConfig* mtp_cfg_out, cudaStream_t s, bool fused_stage0) {
    if (B_bucket <= 0) return;
    mtp_batch_prep_kernel<<<B_bucket, 256, 0, s>>>(in_mapped, in_dev, B_bucket, nt_w,
                                                   slot_token_counts, state_block_tables,
                                                   max_pages_per_seq, slot_hidden_pool,
                                                   mtp_btable_out, mtp_commit_h_out, mtp_prev_h_out,
                                                   mtp_cfg_out, fused_stage0);
    CUDA_CHECK(cudaGetLastError());
}

void step_mtp_batch_finish(const int32_t* drafts_dev, const kernels::DraftDistribution* tmp_dists,
                           const MtpBatchInDev* in_dev, int32_t B_bucket, int32_t max_depth,
                           kernels::DraftDistribution* slot_dists_pool, MtpBatchOutDev* out_mapped,
                           cudaStream_t s, FusedStepTimingDev* timing_mapped,
                           const int32_t* actual_depth_dev) {
    if (B_bucket <= 0 || max_depth < 0) return;
    CUDA_CHECK(kernels::pdl_launch(
        mtp_batch_finish_kernel, dim3(static_cast<unsigned int>(B_bucket)), dim3(32), 0, s,
        drafts_dev, tmp_dists, in_dev, B_bucket, max_depth, slot_dists_pool, out_mapped,
        timing_mapped, actual_depth_dev));
}

void step_batched_verify_to_mtp_bridge(
    const BatchStepInDev* batch_in_dev, const BatchStepOutDev* batch_out_dev,
    const kernels::SamplingConfig* seq_cfgs, const __nv_bfloat16* trunk_hidden,
    const int32_t* state_block_tables, int32_t max_pages_per_seq, int32_t B_bucket,
    int32_t T_bucket, int32_t max_depth, int32_t eos_token, int32_t capacity,
    const MtpBatchInDev* mtp_batch_in_mapped, MtpBatchInDev* mtp_batch_in_dev,
    int32_t* mtp_btable_out, __nv_bfloat16* mtp_commit_h_out, __nv_bfloat16* mtp_prev_h_out,
    kernels::SamplingConfig* mtp_cfg_out, FusedStepTimingDev* timing_mapped, cudaStream_t s,
    float* batch_cum_reach_dev, int32_t* batch_actual_depth_dev) {
    if (B_bucket <= 0 || B_bucket > kMaxBatchSeqs) {
        throw std::invalid_argument("step_batched_verify_to_mtp_bridge: B_bucket out of range");
    }
    if (T_bucket <= 0 || T_bucket > kStepMaxTokens) {
        throw std::invalid_argument("step_batched_verify_to_mtp_bridge: T_bucket out of range");
    }
    if (max_depth < 0 || max_depth > kMtpDrafts) {
        throw std::invalid_argument("step_batched_verify_to_mtp_bridge: max_depth out of range");
    }
    CUDA_CHECK(kernels::pdl_launch(
        batched_verify_to_mtp_bridge_kernel, dim3(static_cast<unsigned int>(B_bucket)), dim3(256), 0,
        s, batch_in_dev, batch_out_dev, seq_cfgs, trunk_hidden, state_block_tables,
        max_pages_per_seq, B_bucket, T_bucket, max_depth, eos_token, capacity, mtp_batch_in_mapped,
        mtp_batch_in_dev, mtp_btable_out, mtp_commit_h_out, mtp_prev_h_out, mtp_cfg_out,
        timing_mapped, batch_cum_reach_dev, batch_actual_depth_dev));
}

namespace {

__global__ void copy_tree_in_kernel(TreeStepInDev* __restrict__ dst,
                                    const TreeStepInDev* __restrict__ src,
                                    FusedStepTimingDev* __restrict__ timing_mapped) {
    kernels::pdl_trigger();
    if (threadIdx.x == 0 && timing_mapped != nullptr) {
        timing_mapped->t_start_ns = read_globaltimer_ns();
    }
    constexpr int kVecs = static_cast<int>(sizeof(TreeStepInDev) / sizeof(uint4));
    const uint4* sv     = reinterpret_cast<const uint4*>(src);
    uint4* dv           = reinterpret_cast<uint4*>(dst);
    for (int i = static_cast<int>(threadIdx.x); i < kVecs; i += static_cast<int>(blockDim.x)) {
        dv[i] = sv[i];
    }
}

__global__ void tree_prep_kernel(const TreeStepInDev* __restrict__ in,
                                 int32_t* __restrict__ slot_token_counts,
                                 const int32_t* __restrict__ state_block_tables,
                                 int32_t max_pages_per_seq,
                                 kernels::SamplingConfig* __restrict__ seq_cfg_out,
                                 int32_t* __restrict__ block_table_out) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    in                 = kernels::pdl_coherent(in);
    state_block_tables = kernels::pdl_coherent(state_block_tables);
    const int tid      = static_cast<int>(threadIdx.x);
    const int32_t slot = in->tree.active_slot;
    if (tid == 0) {
        kernels::SamplingConfig cfg = in->cfg;
        cfg.token_counts =
            (slot >= 0 && cfg.uses_token_counts() && slot_token_counts != nullptr)
                ? (slot_token_counts + static_cast<std::size_t>(slot) * dims::kVocab)
                : nullptr;
        *seq_cfg_out = cfg;
    }
    if (slot < 0 || state_block_tables == nullptr || block_table_out == nullptr) return;
    const int32_t p0 = in->tree.pos0;
    const int32_t M  = in->tree.num_nodes;
    if (p0 < 0 || M <= 0) return;
    int32_t pages = (p0 + M + 63) / 64;
    if (pages > max_pages_per_seq) pages = max_pages_per_seq;
    const int32_t* src = state_block_tables +
                         static_cast<std::size_t>(slot) * static_cast<std::size_t>(max_pages_per_seq);
    for (int i = tid; i < pages; i += static_cast<int>(blockDim.x)) {
        block_table_out[i] = src[i];
    }
}

__launch_bounds__(32) __global__ void tree_verify_accept_kernel(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk,
    const kernels::LocalTopKStats* __restrict__ local_stats,
    const kernels::LocalTopKStats* __restrict__ peer_stats, int32_t M, int32_t K,
    const TreeStepInDev* __restrict__ in, const kernels::SamplingConfig* __restrict__ seq_cfg,
    const kernels::DraftDistribution* __restrict__ slot_tree_dists,
    BatchStepOutDev* __restrict__ out, kernels::SpecTreeCommit* __restrict__ commit_out) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    local_topk      = kernels::pdl_coherent(local_topk);
    peer_topk       = kernels::pdl_coherent(peer_topk);
    local_stats     = kernels::pdl_coherent(local_stats);
    peer_stats      = kernels::pdl_coherent(peer_stats);
    in              = kernels::pdl_coherent(in);
    seq_cfg         = kernels::pdl_coherent(seq_cfg);
    slot_tree_dists = kernels::pdl_coherent(slot_tree_dists);
    const int lane     = static_cast<int>(threadIdx.x);
    const int32_t slot = in->tree.active_slot;
    int32_t num_nodes  = in->tree.num_nodes;
    if (num_nodes > M) num_nodes = M;
    if (num_nodes > kernels::kSpecTreeMaxNodes) num_nodes = kernels::kSpecTreeMaxNodes;

    if (slot < 0 || num_nodes <= 0) {
        if (lane == 0) {
            out->licensed_count[0] = 0;
            out->accepted[0]       = 0;
            out->anchor[0]         = -1;
            for (int i = 0; i < kStepMaxTokens; ++i) out->licensed[i] = 0;
            commit_out->count       = 0;
            commit_out->active_slot = -1;
            commit_out->pos0        = -1;
            for (int i = 0; i < kernels::kSpecTreeMaxDepth; ++i) commit_out->path[i] = 0;
        }
        return;
    }

    __shared__ float cand_val[kernels::kSamplerCandidateCap];
    __shared__ int cand_idx[kernels::kSamplerCandidateCap];
    __shared__ float prob[kernels::kSamplerCandidateCap];

    const kernels::SamplingConfig cfg = *seq_cfg;
    const bool greedy                 = !(cfg.temperature > 0.0f);
    const int32_t p0                  = in->tree.pos0;
    const int32_t eos_token           = in->eos_token;
    const kernels::DraftDistribution* node_dists =
        (slot_tree_dists != nullptr)
            ? (slot_tree_dists + static_cast<std::size_t>(slot) * kernels::kSpecTreeMaxNodes)
            : nullptr;

    int32_t licensed[kStepMaxTokens]         = {};
    int32_t path[kernels::kSpecTreeMaxDepth] = {};
    path[0]                                  = 0;
    int32_t cur                              = 0;
    int32_t depth                            = 0;
    int32_t accepted                         = 0;
    int32_t terminal                         = 0;
    int stop                                 = 0;

    while (!stop && depth < kernels::kSpecTreeMaxDepth) {
        const int n =
            warp_merge_topk_row(local_topk, peer_topk, cur, K, cfg, lane, cand_val, cand_idx);
        if (lane == 0) {
            const float full_z = kernels::sampling_full_z_for_row(
                cfg, cand_val[0], local_stats, peer_stats, cur);
            int R = in->tree.num_children[cur];
            if (R < 0) R = 0;
            if (R > kernels::kSpecTreeMaxChildren) R = kernels::kSpecTreeMaxChildren;
            if (depth + 1 >= kernels::kSpecTreeMaxDepth) R = 0;

            if (greedy || cfg.replay_seed || n <= 1 || !::isfinite(cand_val[0])) {
                const int target =
                    plain_target_draw(cfg, p0 + depth, cand_val, cand_idx, n, prob, full_z);
                int matched_ch = -1;
                for (int ci = 0; ci < R; ++ci) {
                    const int ch = in->tree.children[cur][ci];
                    if (ch > cur && ch < num_nodes && in->tree.tokens[ch] == target) {
                        matched_ch = ch;
                        break;
                    }
                }
                if (matched_ch >= 0) {
                    licensed[depth] = target;
                    path[depth + 1] = matched_ch;
                    cur             = matched_ch;
                    ++accepted;
                    ++depth;
                } else {
                    terminal = target;
                    stop     = 1;
                }
            } else {
                // Exact SpecInfer / Sequoia without-replacement residual verification.
                const int sup = kernels::sampling_support(cfg, cand_val, n, prob, full_z);
                if (R == 0) {
                    const float u_bonus = kernels::sampling_uniform(
                        cfg.seed, p0 + depth + 1, kernels::kSamplePurposeSpeculativeBonus, 0u);
                    terminal =
                        kernels::sampling_pick_from_support(cand_idx, prob, sup, -1, u_bonus);
                    stop = 1;
                } else {
                    float r[kernels::kSamplerCandidateCap];
                    for (int j = 0; j < sup; ++j) r[j] = prob[j];
                    float r_sum = 1.0f;

                    int32_t q_ids[kernels::kDraftSupport];
                    float q_probs[kernels::kDraftSupport];
                    int q_n         = 0;
                    float q_sum     = 0.0f;
                    const int dslot = static_cast<int>(in->tree.dist_slot[cur]);
                    if (node_dists != nullptr && dslot >= 0 && dslot < kernels::kSpecTreeMaxNodes) {
                        const auto& dd = node_dists[dslot];
                        q_n            = dd.n;
                        if (q_n < 0) q_n = 0;
                        if (q_n > kernels::kDraftSupport) q_n = kernels::kDraftSupport;
                        for (int j = 0; j < q_n; ++j) {
                            q_ids[j]   = dd.ids[j];
                            q_probs[j] = (dd.probs[j] > 0.0f) ? dd.probs[j] : 0.0f;
                            q_sum += q_probs[j];
                        }
                    }

                    int accepted_ch = -1;
                    for (int ci = 0; ci < R; ++ci) {
                        const int ch = in->tree.children[cur][ci];
                        if (ch <= cur || ch >= num_nodes) continue;
                        const int tok = in->tree.tokens[ch];

                        float r_tok = 0.0f;
                        if (r_sum > 0.0f) {
                            for (int j = 0; j < sup; ++j) {
                                if (cand_idx[j] == tok) {
                                    r_tok = r[j];
                                    break;
                                }
                            }
                        }

                        bool is_pm = (in->tree.child_is_point_mass[cur][ci] != 0u) || (q_n == 0) ||
                                     !(q_sum > 0.0f);
                        int q_hit       = -1;
                        float q_tok_raw = 0.0f;
                        if (!is_pm) {
                            for (int j = 0; j < q_n; ++j) {
                                if (q_ids[j] == tok) {
                                    q_hit     = j;
                                    q_tok_raw = q_probs[j];
                                    break;
                                }
                            }
                            if (!(q_tok_raw > 0.0f)) is_pm = true;
                        }
                        const float q_k = is_pm ? 1.0f : (q_tok_raw / q_sum);

                        const float u_acc = kernels::sampling_uniform(
                            cfg.seed, p0 + depth + 1, kernels::kSamplePurposeSpeculativeAccept,
                            static_cast<unsigned int>(ci));
                        if (r_sum > 0.0f && u_acc * q_k < r_tok) {
                            accepted_ch = ch;
                            break;
                        }

                        // Rejected child ci: update residual target r <- norm(max(0, r - q_k_dist))
                        // and remove tok from q_rem without replacement.
                        if (r_sum > 0.0f) {
                            float new_sum = 0.0f;
                            if (is_pm) {
                                for (int j = 0; j < sup; ++j) {
                                    if (cand_idx[j] == tok) r[j] = 0.0f;
                                    new_sum += r[j];
                                }
                            } else {
                                const float inv_q = 1.0f / q_sum;
                                for (int j = 0; j < sup; ++j) {
                                    float qj       = 0.0f;
                                    const int id_j = cand_idx[j];
                                    for (int t = 0; t < q_n; ++t) {
                                        if (q_ids[t] == id_j) {
                                            qj = q_probs[t] * inv_q;
                                            break;
                                        }
                                    }
                                    const float diff = r[j] - qj;
                                    r[j]             = (diff > 0.0f) ? diff : 0.0f;
                                    new_sum += r[j];
                                }
                            }
                            r_sum = new_sum;
                            if (r_sum > 0.0f) {
                                const float inv_r = 1.0f / r_sum;
                                for (int j = 0; j < sup; ++j) r[j] *= inv_r;
                            }
                        }
                        if (!is_pm && q_hit >= 0) {
                            q_probs[q_hit] = 0.0f;
                            q_sum          = 0.0f;
                            for (int t = 0; t < q_n; ++t) q_sum += q_probs[t];
                        }
                    }

                    if (accepted_ch >= 0) {
                        licensed[depth] = in->tree.tokens[accepted_ch];
                        path[depth + 1] = accepted_ch;
                        cur             = accepted_ch;
                        ++accepted;
                        ++depth;
                    } else {
                        const float u_corr = kernels::sampling_uniform(
                            cfg.seed, p0 + depth + 1,
                            kernels::kSamplePurposeSpeculativeCorrection, 0u);
                        if (r_sum > 0.0f) {
                            terminal =
                                kernels::sampling_pick_from_support(cand_idx, r, sup, -1, u_corr);
                        } else {
                            terminal = cand_idx[0];
                        }
                        stop = 1;
                    }
                }
            }
        }
        cur   = __shfl_sync(0xffffffffu, cur, 0);
        depth = __shfl_sync(0xffffffffu, depth, 0);
        stop  = __shfl_sync(0xffffffffu, stop, 0);
    }

    if (lane == 0) {
        licensed[accepted] = terminal;
        int32_t produced   = accepted + 1;
        if (eos_token >= 0) {
            for (int32_t i = 0; i < produced; ++i) {
                if (licensed[i] == eos_token) {
                    produced = i + 1;
                    accepted = i;
                    terminal = eos_token;
                    break;
                }
            }
        }
        for (int32_t i = 0; i < kStepMaxTokens; ++i) {
            out->licensed[i] = (i < produced) ? licensed[i] : 0;
        }
        out->licensed_count[0]  = produced;
        out->accepted[0]        = accepted;
        out->anchor[0]          = terminal;
        commit_out->count       = produced;
        commit_out->active_slot = slot;
        commit_out->pos0        = p0;
        commit_out->pad         = 0;
        for (int32_t i = 0; i < kernels::kSpecTreeMaxDepth; ++i) {
            commit_out->path[i] = (i < produced) ? path[i] : 0;
        }
        if (cfg.token_counts != nullptr) {
            for (int32_t i = 0; i < produced; ++i) {
                const int32_t tok = licensed[i];
                if (tok >= 0 && tok < dims::kVocab) atomicAdd(&cfg.token_counts[tok], 1);
            }
        }
    }
}

__global__ void save_committed_hidden_tree_kernel(
    const __nv_bfloat16* __restrict__ trunk_hidden,
    const kernels::SpecTreeCommit* __restrict__ commit,
    __nv_bfloat16* __restrict__ slot_hidden_pool) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    trunk_hidden  = kernels::pdl_coherent(trunk_hidden);
    commit        = kernels::pdl_coherent(commit);
    const int k   = static_cast<int>(blockIdx.x);
    const auto cm = *commit;
    if (cm.active_slot < 0 || k >= cm.count || k >= kStepMaxTokens) return;
    const int32_t src_node = cm.path[k];
    if (src_node < 0 || src_node >= kernels::kSpecTreeMaxNodes) return;

    constexpr int kVecCols     = dims::kHidden >> 3;  // 384 uint4s = 3072 BF16
    const std::int64_t dst_row = static_cast<std::int64_t>(cm.active_slot) * kStepMaxTokens + k;
    const uint4* sv            = reinterpret_cast<const uint4*>(
        trunk_hidden + static_cast<std::int64_t>(src_node) * dims::kHidden);
    uint4* dv = reinterpret_cast<uint4*>(slot_hidden_pool + dst_row * dims::kHidden);
    for (int i = static_cast<int>(threadIdx.x); i < kVecCols; i += static_cast<int>(blockDim.x)) {
        dv[i] = sv[i];
    }
}

__launch_bounds__(32) __global__ void mtp_sample_top2_from_topk_kernel(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, int32_t K,
    const kernels::SamplingConfig* __restrict__ seq_cfg, const int32_t* __restrict__ pos_dev,
    const uint32_t* __restrict__ draw_ctr_dev, const MtpStepInDev* __restrict__ in_dev,
    int32_t* __restrict__ out_a1_dev, kernels::DraftDistribution* __restrict__ out_dist_tmp_dev,
    kernels::DraftDistribution* __restrict__ slot_linear_dists_pool,
    kernels::DraftDistribution* __restrict__ slot_tree_dists_pool,
    MtpPass0OutDev* __restrict__ out_mapped) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    local_topk   = kernels::pdl_coherent(local_topk);
    peer_topk    = kernels::pdl_coherent(peer_topk);
    seq_cfg      = kernels::pdl_coherent(seq_cfg);
    pos_dev      = kernels::pdl_coherent(pos_dev);
    draw_ctr_dev = kernels::pdl_coherent(draw_ctr_dev);
    in_dev       = kernels::pdl_coherent(in_dev);
    const int lane                    = static_cast<int>(threadIdx.x);
    const kernels::SamplingConfig cfg = seq_cfg ? *seq_cfg : kernels::SamplingConfig{};

    __shared__ float cand_val[kernels::kSamplerCandidateCap];
    __shared__ int cand_idx[kernels::kSamplerCandidateCap];
    __shared__ float prob[kernels::kSamplerCandidateCap];

    const int n =
        warp_merge_topk_row<true>(local_topk, peer_topk, 0, K, cfg, lane, cand_val, cand_idx);
    if (lane != 0) return;

    const int32_t slot = in_dev ? in_dev->slot : -1;
    const bool greedy  = !(cfg.temperature > 0.0f) || n <= 1 || !::isfinite(cand_val[0]);

    int32_t a1      = cand_idx[0];
    int32_t b1      = -1;
    int32_t top1_id = cand_idx[0];
    int32_t top2_id = -1;
    float top1_prob = 1.0f;
    float top2_prob = 0.0f;

    kernels::DraftDistribution dd{};
    if (greedy) {
        if (n >= 2 && ::isfinite(cand_val[0])) {
            const float m = cand_val[0];
            float z       = 0.0f;
            for (int i = 0; i < n; ++i) {
                prob[i] = ::isfinite(cand_val[i]) ? __expf(cand_val[i] - m) : 0.0f;
                z += prob[i];
            }
            if (z > 0.0f) {
                top1_prob = prob[0] / z;
                top2_prob = prob[1] / z;
            }
            top2_id = cand_idx[1];
            b1      = cand_idx[1];
        }
        dd.n = 0;
    } else {
        kernels::SamplingConfig dcfg = cfg;
        dcfg.temperature             = cfg.temperature * cfg.draft_temp_scale[0];
        const int n_draft            = n < kernels::kDraftSupport ? n : kernels::kDraftSupport;
        const int support            = kernels::sampling_support(dcfg, cand_val, n_draft, prob);

        int kept        = support;
        const float cut = cfg.draft_cut[0];
        if (cut > 0.0f && cut < 1.0f && support > 1) {
            float acc = 0.0f;
            kept      = 0;
            for (int i = 0; i < support; ++i) {
                acc += prob[i];
                ++kept;
                if (acc >= cut) break;
            }
            const float inv = (acc > 0.0f) ? (1.0f / acc) : 1.0f;
            for (int i = 0; i < kept; ++i) prob[i] *= inv;
        }
        kept = draft_clamp_renorm(prob, kept);

        top1_id   = cand_idx[0];
        top1_prob = prob[0];
        if (kept >= 2) {
            top2_id   = cand_idx[1];
            top2_prob = prob[1];
        }

        const int32_t pos   = pos_dev ? (*pos_dev + 1) : 1;
        const uint32_t draw = draw_ctr_dev ? *draw_ctr_dev : 0u;
        const float u0 =
            kernels::sampling_uniform(cfg.seed, pos, kernels::kSamplePurposeDraft, draw);
        a1 = kernels::sampling_pick_from_support(cand_idx, prob, kept, -1, u0);

        float rem_mass = 0.0f;
        for (int i = 0; i < kept; ++i) {
            if (cand_idx[i] != a1) rem_mass += prob[i];
        }
        if (kept >= 2 && rem_mass > 0.0f) {
            const float u1 = kernels::sampling_uniform(
                cfg.seed, pos, kernels::kSamplePurposeDraft, draw ^ 0x9E3779B9u);
            b1 = kernels::sampling_pick_from_support(cand_idx, prob, kept, a1, u1);
            if (b1 == a1) b1 = -1;
        }

        dd.n = kept;
        for (int i = 0; i < kept; ++i) {
            dd.ids[i]   = cand_idx[i];
            dd.probs[i] = prob[i];
        }
    }

    if (out_a1_dev != nullptr) *out_a1_dev = (a1 >= 0) ? a1 : 0;
    if (out_dist_tmp_dev != nullptr) *out_dist_tmp_dev = dd;
    if (slot >= 0) {
        if (slot_linear_dists_pool != nullptr) {
            slot_linear_dists_pool[static_cast<std::size_t>(slot) * kMtpDrafts + 0] = dd;
        }
        if (slot_tree_dists_pool != nullptr) {
            slot_tree_dists_pool[static_cast<std::size_t>(slot) * kernels::kSpecTreeMaxNodes + 0] =
                dd;
        }
    }
    if (out_mapped != nullptr) {
        out_mapped->a1        = a1;
        out_mapped->b1        = b1;
        out_mapped->top1_id   = top1_id;
        out_mapped->top2_id   = top2_id;
        out_mapped->top1_prob = top1_prob;
        out_mapped->top2_prob = top2_prob;
        out_mapped->pad[0]    = 0;
        out_mapped->pad[1]    = 0;
    }
}

__global__ void copy_mtp_tree_tail_in_kernel(MtpTreeTailInDev* __restrict__ dst,
                                             const MtpTreeTailInDev* __restrict__ src,
                                             int32_t* __restrict__ toks_pass1_out) {
    constexpr int kVecs = static_cast<int>(sizeof(MtpTreeTailInDev) / sizeof(uint4));
    const uint4* sv     = reinterpret_cast<const uint4*>(src);
    uint4* dv           = reinterpret_cast<uint4*>(dst);
    for (int i = static_cast<int>(threadIdx.x); i < kVecs; i += static_cast<int>(blockDim.x)) {
        dv[i] = sv[i];
    }
    if (threadIdx.x == 0 && toks_pass1_out != nullptr) {
        toks_pass1_out[0] = (src->a1 >= 0) ? src->a1 : 0;
        toks_pass1_out[1] = (src->b1 >= 0) ? src->b1 : 0;
    }
}

__global__ void mtp_tree_tail_finish_kernel(
    const MtpTreeTailInDev* __restrict__ in_dev, const int32_t* __restrict__ pass1_toks,
    const int32_t* __restrict__ pass2_toks,
    const kernels::DraftDistribution* __restrict__ pass1_dists,
    const kernels::DraftDistribution* __restrict__ pass2_dists,
    kernels::DraftDistribution* __restrict__ slot_linear_dists_pool,
    kernels::DraftDistribution* __restrict__ slot_tree_dists_pool,
    MtpTreeTailOutDev* __restrict__ out_mapped) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    in_dev      = kernels::pdl_coherent(in_dev);
    pass1_toks  = kernels::pdl_coherent(pass1_toks);
    pass2_toks  = kernels::pdl_coherent(pass2_toks);
    pass1_dists = kernels::pdl_coherent(pass1_dists);
    pass2_dists = kernels::pdl_coherent(pass2_dists);
    if (threadIdx.x != 0) return;
    const int32_t slot = in_dev->slot;
    const int32_t M    = in_dev->tree_nodes;

    out_mapped->a2 = pass1_toks[0];
    out_mapped->b2 = (M >= 5) ? pass1_toks[1] : 0;
    out_mapped->a3 = (M >= 6 && pass2_toks != nullptr) ? pass2_toks[0] : 0;
    out_mapped->b3 = (M >= 7 && pass2_toks != nullptr) ? pass2_toks[1] : 0;
    __threadfence_system();

    if (slot < 0) return;
    if (slot_linear_dists_pool != nullptr && pass1_dists != nullptr) {
        auto* lin = slot_linear_dists_pool + static_cast<std::size_t>(slot) * kMtpDrafts;
        lin[1]    = pass1_dists[0];
        if (M >= 6 && pass2_dists != nullptr) lin[2] = pass2_dists[0];
    }
    if (slot_tree_dists_pool != nullptr && pass1_dists != nullptr) {
        auto* td = slot_tree_dists_pool + static_cast<std::size_t>(slot) * kernels::kSpecTreeMaxNodes;
        if (M == 4) {
            td[1] = pass1_dists[0];  // parent of a2 in Tree-4(2+1)
        } else if (M == 5) {
            td[1] = pass1_dists[0];  // parent of a2
            td[3] = pass1_dists[1];  // parent of b2
        } else {
            td[1] = pass1_dists[0];  // parent of a2
            td[4] = pass1_dists[1];  // parent of b2
            if (M >= 6 && pass2_dists != nullptr) td[2] = pass2_dists[0];  // parent of a3
            if (M >= 7 && pass2_dists != nullptr) td[5] = pass2_dists[1];  // parent of b3
        }
    }
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
__global__ void verify_to_mtp_bridge_cond_kernel(
    const BatchStepInDev* __restrict__ batch_in_dev,
    const BatchStepOutDev* __restrict__ batch_out_dev,
    const kernels::SamplingConfig* __restrict__ seq_cfgs,
    const __nv_bfloat16* __restrict__ trunk_hidden,
    const int32_t* __restrict__ state_block_tables, int32_t max_pages_per_seq, int32_t W,
    int32_t depth, int32_t eos_token, int32_t max_context,
    const uint32_t* __restrict__ draw_ctr_mapped, MtpStepInDev* __restrict__ mtp_in_dev,
    int32_t* __restrict__ mtp_btable_out, __nv_bfloat16* __restrict__ mtp_commit_h_out,
    kernels::SamplingConfig* __restrict__ mtp_cfg_out,
    cudaGraphConditionalHandle switch_commit_handle, cudaGraphConditionalHandle run_mtp_handle,
    float* __restrict__ cum_reach_dev, int32_t* __restrict__ actual_depth_dev,
    int32_t* __restrict__ choose_tree4_dev, int32_t* __restrict__ out_b1_dev,
    FusedStepTimingDev* __restrict__ timing_mapped) {
    kernels::pdl_wait();
    batch_in_dev       = kernels::pdl_coherent(batch_in_dev);
    batch_out_dev      = kernels::pdl_coherent(batch_out_dev);
    seq_cfgs           = kernels::pdl_coherent(seq_cfgs);
    trunk_hidden       = kernels::pdl_coherent(trunk_hidden);
    state_block_tables = kernels::pdl_coherent(state_block_tables);
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        if (timing_mapped != nullptr) {
            timing_mapped->t_mid_ns = read_globaltimer_ns();
        }
        if (cum_reach_dev != nullptr) st_rel_gpu_f32(cum_reach_dev, 1.0f);
        if (actual_depth_dev != nullptr) st_rel_gpu_i32(actual_depth_dev, 0);
        if (choose_tree4_dev != nullptr) st_rel_gpu_i32(choose_tree4_dev, 0);
        if (out_b1_dev != nullptr) st_rel_gpu_i32(out_b1_dev, -1);

        const int32_t slot    = batch_in_dev->active_slots[0];
        const int32_t start   = batch_in_dev->pos0[0];
        const int32_t rem     = batch_in_dev->remaining_tokens[0];
        const int32_t eff_eos = (batch_in_dev->has_seq_eos != 0) ? batch_in_dev->seq_eos_tokens[0]
                                                                 : eos_token;
        int32_t cnt           = (slot >= 0) ? batch_out_dev->licensed_count[0] : 0;
        if (cnt < 0) cnt = 0;
        if (cnt > W) cnt = W;

        const bool hit_eos = (eff_eos >= 0 && cnt > 0 && batch_out_dev->anchor[0] == eff_eos);
        const bool hit_rem = (rem > 0 && cnt >= rem);
        const bool hit_ctx = (max_context > 0 && start >= 0 && (start + cnt) >= max_context);
        const bool skip    = (slot < 0 || start < 0 || cnt <= 0 || depth <= 0 || hit_eos ||
                              hit_rem || hit_ctx || batch_in_dev->enable_mtp[0] == 0);

        if (skip) {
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
            mtp_cfg_out[0]  = empty_cfg;
            mtp_cfg_out[1]  = empty_cfg;
            if (switch_commit_handle) cudaGraphSetConditional(switch_commit_handle, 0u);
            if (run_mtp_handle) cudaGraphSetConditional(run_mtp_handle, 0u);
        } else {
            // Left-aligned [0..cnt) so SWITCH(0..W) branch c runs exact T = c with 0 wasted pad!
            mtp_in_dev->slot         = slot;
            mtp_in_dev->commit_count = cnt;
            mtp_in_dev->draw_ctr     = draw_ctr_mapped != nullptr ? *draw_ctr_mapped : 0u;
            for (int32_t i = 0; i < kStepMaxTokens; ++i) {
                if (i < cnt) {
                    mtp_in_dev->commit_toks[i] = batch_out_dev->licensed[i];
                    mtp_in_dev->pos0[i]        = start + i;
                } else {
                    mtp_in_dev->commit_toks[i] = 0;
                    mtp_in_dev->pos0[i]        = -1;
                }
            }
            const int32_t d0       = start + cnt - 1;
            const int32_t last_pos = d0 + (depth > 0 ? (depth - 1) : 0);
            for (int32_t d = 0; d < kMtpDrafts; ++d) {
                const int32_t dp    = d0 + d;
                mtp_in_dev->dpos[d] = (dp < last_pos) ? dp : last_pos;
            }
            const kernels::SamplingConfig cf = seq_cfgs[0];
            mtp_in_dev->cfg                  = cf;
            mtp_cfg_out[0]                   = cf;
            mtp_cfg_out[1]                   = cf;
            if (switch_commit_handle) {
                cudaGraphSetConditional(switch_commit_handle, static_cast<unsigned int>(cnt));
            }
            if (run_mtp_handle) {
                cudaGraphSetConditional(run_mtp_handle, 1u);
            }
        }
    }
    __syncthreads();

    const int32_t slot = mtp_in_dev->slot;
    const int32_t cnt  = mtp_in_dev->commit_count;
    if (slot < 0 || cnt <= 0) return;

    if (state_block_tables != nullptr && mtp_btable_out != nullptr) {
        // +2 covers Tree-6/7 dual-branch Pass 2 temporary slots (d0 + 3, d0 + 4).
        int32_t pages = (mtp_in_dev->dpos[kMtpDrafts - 1] + 2 + 64) / 64;
        if (pages < 0) pages = 0;
        if (pages > max_pages_per_seq) pages = max_pages_per_seq;
        const int32_t* src_bt = state_block_tables +
                                static_cast<std::size_t>(slot) *
                                    static_cast<std::size_t>(max_pages_per_seq);
        for (int i = tid; i < pages; i += static_cast<int>(blockDim.x)) {
            mtp_btable_out[i] = src_bt[i];
        }
    }

    if (mtp_commit_h_out != nullptr && trunk_hidden != nullptr) {
        constexpr int kVecCols = dims::kHidden >> 3;  // 384 uint4s = 3072 BF16
        const int live_v       = cnt * kVecCols;
        const uint4* sv        = reinterpret_cast<const uint4*>(trunk_hidden);
        uint4* dv              = reinterpret_cast<uint4*>(mtp_commit_h_out);
        for (int i = tid; i < live_v; i += static_cast<int>(blockDim.x)) {
            dv[i] = sv[i];
        }
    }
}

__global__ void tree_verify_to_mtp_bridge_cond_kernel(
    const TreeStepInDev* __restrict__ tree_in_dev,
    const BatchStepOutDev* __restrict__ batch_out_dev,
    const kernels::SpecTreeCommit* __restrict__ commit,
    const kernels::SamplingConfig* __restrict__ seq_cfg,
    const __nv_bfloat16* __restrict__ trunk_hidden,
    const int32_t* __restrict__ state_block_tables, int32_t max_pages_per_seq,
    int32_t max_commit, int32_t depth, int32_t max_context,
    const uint32_t* __restrict__ draw_ctr_mapped, MtpStepInDev* __restrict__ mtp_in_dev,
    int32_t* __restrict__ mtp_btable_out, __nv_bfloat16* __restrict__ mtp_commit_h_out,
    __nv_bfloat16* __restrict__ slot_hidden_pool, kernels::SamplingConfig* __restrict__ mtp_cfg_out,
    cudaGraphConditionalHandle switch_commit_handle, cudaGraphConditionalHandle run_mtp_handle,
    float* __restrict__ cum_reach_dev, int32_t* __restrict__ actual_depth_dev,
    int32_t* __restrict__ choose_tree4_dev, int32_t* __restrict__ out_b1_dev,
    FusedStepTimingDev* __restrict__ timing_mapped) {
    kernels::pdl_wait();
    tree_in_dev        = kernels::pdl_coherent(tree_in_dev);
    batch_out_dev      = kernels::pdl_coherent(batch_out_dev);
    commit             = kernels::pdl_coherent(commit);
    seq_cfg            = kernels::pdl_coherent(seq_cfg);
    trunk_hidden       = kernels::pdl_coherent(trunk_hidden);
    state_block_tables = kernels::pdl_coherent(state_block_tables);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t s_slot;
    __shared__ int32_t s_cnt;
    __shared__ int32_t s_skip;
    __shared__ int32_t s_path[kStepMaxTokens];

    if (tid == 0) {
        if (timing_mapped != nullptr) {
            timing_mapped->t_mid_ns = read_globaltimer_ns();
        }
        if (cum_reach_dev != nullptr) st_rel_gpu_f32(cum_reach_dev, 1.0f);
        if (actual_depth_dev != nullptr) st_rel_gpu_i32(actual_depth_dev, 0);
        if (choose_tree4_dev != nullptr) st_rel_gpu_i32(choose_tree4_dev, 0);
        if (out_b1_dev != nullptr) st_rel_gpu_i32(out_b1_dev, -1);

        const int32_t slot    = tree_in_dev->tree.active_slot;
        const int32_t start   = tree_in_dev->tree.pos0;
        const int32_t rem     = tree_in_dev->remaining_tokens;
        const int32_t eff_eos = tree_in_dev->eos_token;
        int32_t cnt           = (slot >= 0) ? batch_out_dev->licensed_count[0] : 0;
        if (cnt < 0) cnt = 0;
        if (cnt > max_commit) cnt = max_commit;
        if (cnt > kStepMaxTokens) cnt = kStepMaxTokens;

        for (int32_t i = 0; i < kStepMaxTokens; ++i) {
            s_path[i] = (commit != nullptr && i < cnt && i < kernels::kSpecTreeMaxDepth)
                            ? commit->path[i]
                            : 0;
        }

        const bool hit_eos = (eff_eos >= 0 && cnt > 0 && batch_out_dev->anchor[0] == eff_eos);
        const bool hit_rem = (rem > 0 && cnt >= rem);
        const bool hit_ctx = (max_context > 0 && start >= 0 && (start + cnt) >= max_context);
        const bool skip    = (slot < 0 || start < 0 || cnt <= 0 || depth <= 0 || hit_eos ||
                              hit_rem || hit_ctx);
        s_slot             = slot;
        s_cnt              = cnt;
        s_skip             = skip ? 1 : 0;

        if (skip) {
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
            mtp_cfg_out[0]  = empty_cfg;
            mtp_cfg_out[1]  = empty_cfg;
            if (switch_commit_handle) cudaGraphSetConditional(switch_commit_handle, 0u);
            if (run_mtp_handle) cudaGraphSetConditional(run_mtp_handle, 0u);
        } else {
            mtp_in_dev->slot         = slot;
            mtp_in_dev->commit_count = cnt;
            mtp_in_dev->draw_ctr     = draw_ctr_mapped != nullptr ? *draw_ctr_mapped : 0u;
            for (int32_t i = 0; i < kStepMaxTokens; ++i) {
                if (i < cnt) {
                    mtp_in_dev->commit_toks[i] = batch_out_dev->licensed[i];
                    mtp_in_dev->pos0[i]        = start + i;
                } else {
                    mtp_in_dev->commit_toks[i] = 0;
                    mtp_in_dev->pos0[i]        = -1;
                }
            }
            const int32_t d0       = start + cnt - 1;
            const int32_t last_pos = d0 + (depth > 0 ? (depth - 1) : 0);
            for (int32_t d = 0; d < kMtpDrafts; ++d) {
                const int32_t dp    = d0 + d;
                mtp_in_dev->dpos[d] = (dp < last_pos) ? dp : last_pos;
            }
            const kernels::SamplingConfig cf = *seq_cfg;
            mtp_in_dev->cfg                  = cf;
            mtp_cfg_out[0]                   = cf;
            mtp_cfg_out[1]                   = cf;
            if (switch_commit_handle) {
                cudaGraphSetConditional(switch_commit_handle, static_cast<unsigned int>(cnt));
            }
            if (run_mtp_handle) {
                cudaGraphSetConditional(run_mtp_handle, 1u);
            }
        }
    }
    __syncthreads();

    const int32_t slot = s_slot;
    const int32_t cnt  = s_cnt;
    const bool skip    = (s_skip != 0);
    if (slot < 0 || cnt <= 0) return;

    // Gather winning-path hidden states once into both slot_hidden_pool (for page-boundary
    // checkpoints, even on EOS/skip) and left-aligned mtp_commit_h_out (when !skip).
    if (trunk_hidden != nullptr) {
        constexpr int kVecCols = dims::kHidden >> 3;  // 384 uint4s = 3072 BF16
        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t src_node = s_path[k];
            if (src_node < 0 || src_node >= kernels::kSpecTreeMaxNodes) continue;
            const uint4* sv = reinterpret_cast<const uint4*>(
                trunk_hidden + static_cast<std::int64_t>(src_node) * dims::kHidden);
            uint4* dv_slot =
                (slot_hidden_pool != nullptr)
                    ? reinterpret_cast<uint4*>(
                          slot_hidden_pool +
                          (static_cast<std::int64_t>(slot) * kStepMaxTokens + k) * dims::kHidden)
                    : nullptr;
            uint4* dv_mtp =
                (!skip && mtp_commit_h_out != nullptr)
                    ? reinterpret_cast<uint4*>(
                          mtp_commit_h_out + static_cast<std::int64_t>(k) * dims::kHidden)
                    : nullptr;
            for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
                const uint4 v = sv[i];
                if (dv_slot != nullptr) dv_slot[i] = v;
                if (dv_mtp != nullptr) dv_mtp[i] = v;
            }
        }
    }

    if (!skip && state_block_tables != nullptr && mtp_btable_out != nullptr) {
        // +2 covers Tree-6/7 dual-branch Pass 2 temporary slots (d0 + 3, d0 + 4).
        int32_t pages = (mtp_in_dev->dpos[kMtpDrafts - 1] + 2 + 64) / 64;
        if (pages < 0) pages = 0;
        if (pages > max_pages_per_seq) pages = max_pages_per_seq;
        const int32_t* src_bt = state_block_tables +
                                static_cast<std::size_t>(slot) *
                                    static_cast<std::size_t>(max_pages_per_seq);
        for (int i = tid; i < pages; i += static_cast<int>(blockDim.x)) {
            mtp_btable_out[i] = src_bt[i];
        }
    }
}

__launch_bounds__(32) __global__ void mtp_sample_top2_from_topk_cond_kernel(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, int32_t K,
    const kernels::SamplingConfig* __restrict__ seq_cfg, const int32_t* __restrict__ pos_dev,
    const uint32_t* __restrict__ draw_ctr_dev, const MtpStepInDev* __restrict__ in_dev,
    int32_t* __restrict__ out_a1_dev, kernels::DraftDistribution* __restrict__ out_dist_tmp_dev,
    kernels::DraftDistribution* __restrict__ slot_linear_dists_pool,
    kernels::DraftDistribution* __restrict__ slot_tree_dists_pool,
    MtpPass0OutDev* __restrict__ out_mapped, CondMtpEarlyExitParams cond) {
    kernels::pdl_wait();
    local_topk   = kernels::pdl_coherent(local_topk);
    peer_topk    = kernels::pdl_coherent(peer_topk);
    seq_cfg      = kernels::pdl_coherent(seq_cfg);
    pos_dev      = kernels::pdl_coherent(pos_dev);
    draw_ctr_dev = kernels::pdl_coherent(draw_ctr_dev);
    in_dev       = kernels::pdl_coherent(in_dev);
    const int lane                    = static_cast<int>(threadIdx.x);
    const kernels::SamplingConfig cfg = seq_cfg ? *seq_cfg : kernels::SamplingConfig{};

    __shared__ float cand_val[kernels::kSamplerCandidateCap];
    __shared__ int cand_idx[kernels::kSamplerCandidateCap];
    __shared__ float prob[kernels::kSamplerCandidateCap];

    const int n =
        warp_merge_topk_row<true>(local_topk, peer_topk, 0, K, cfg, lane, cand_val, cand_idx);
    if (lane != 0) return;

    const int32_t slot = in_dev ? in_dev->slot : -1;
    const bool greedy  = !(cfg.temperature > 0.0f) || n <= 1 || !::isfinite(cand_val[0]);

    int32_t a1      = cand_idx[0];
    int32_t b1      = -1;
    int32_t top1_id = cand_idx[0];
    int32_t top2_id = -1;
    float top1_prob = 1.0f;
    float top2_prob = 0.0f;

    kernels::DraftDistribution dd{};
    if (greedy) {
        if (n >= 2 && ::isfinite(cand_val[0])) {
            const float m = cand_val[0];
            float z       = 0.0f;
            for (int i = 0; i < n; ++i) {
                prob[i] = ::isfinite(cand_val[i]) ? __expf(cand_val[i] - m) : 0.0f;
                z += prob[i];
            }
            if (z > 0.0f) {
                top1_prob = prob[0] / z;
                top2_prob = prob[1] / z;
            }
            top2_id = cand_idx[1];
            b1      = cand_idx[1];
        }
        dd.n = 0;
    } else {
        kernels::SamplingConfig dcfg = cfg;
        // Temperature-aware Pass-0 draft scale (Angle 43.2): at high temp (T > 0.35) on tree-
        // eligible steps, use unsharpened q (tree_draft_temp_scale = 1.0) so 1.5x sharpening
        // does not collapse residual r_1 = max(0, p - q) on sibling b1. Exact dd is saved to
        // both linear and tree pools -> strictly 0.0000 KL!
        const float eff_scale =
            (cond.allow_tree4 != 0 && cfg.temperature > 0.35f && cond.tree_draft_temp_scale > 0.0f)
                ? cond.tree_draft_temp_scale
                : cfg.draft_temp_scale[0];
        dcfg.temperature  = cfg.temperature * eff_scale;
        const int n_draft = n < kernels::kDraftSupport ? n : kernels::kDraftSupport;
        const int support = kernels::sampling_support(dcfg, cand_val, n_draft, prob);

        int kept        = support;
        const float cut = cfg.draft_cut[0];
        if (cut > 0.0f && cut < 1.0f && support > 1) {
            float acc = 0.0f;
            kept      = 0;
            for (int i = 0; i < support; ++i) {
                acc += prob[i];
                ++kept;
                if (acc >= cut) break;
            }
            const float inv = (acc > 0.0f) ? (1.0f / acc) : 1.0f;
            for (int i = 0; i < kept; ++i) prob[i] *= inv;
        }
        kept = draft_clamp_renorm(prob, kept);

        // Strictly q_0 distribution stats (independent of realized draw a1 -> 0.0000 KL!).
        top1_id   = cand_idx[0];
        top1_prob = prob[0];
        if (kept >= 2) {
            top2_id   = cand_idx[1];
            top2_prob = prob[1];
        }

        const int32_t pos   = pos_dev ? (*pos_dev + 1) : 1;
        const uint32_t draw = draw_ctr_dev ? *draw_ctr_dev : 0u;
        const float u0 =
            kernels::sampling_uniform(cfg.seed, pos, kernels::kSamplePurposeDraft, draw);
        a1 = kernels::sampling_pick_from_support(cand_idx, prob, kept, -1, u0);

        float rem_mass = 0.0f;
        for (int i = 0; i < kept; ++i) {
            if (cand_idx[i] != a1) rem_mass += prob[i];
        }
        if (kept >= 2 && rem_mass > 0.0f) {
            const float u1 = kernels::sampling_uniform(
                cfg.seed, pos, kernels::kSamplePurposeDraft, draw ^ 0x9E3779B9u);
            b1 = kernels::sampling_pick_from_support(cand_idx, prob, kept, a1, u1);
            if (b1 == a1) b1 = -1;
        }

        dd.n = kept;
        for (int i = 0; i < kept; ++i) {
            dd.ids[i]   = cand_idx[i];
            dd.probs[i] = prob[i];
        }
    }

    if (out_a1_dev != nullptr) st_rel_gpu_i32(out_a1_dev, (a1 >= 0) ? a1 : 0);
    if (out_dist_tmp_dev != nullptr) *out_dist_tmp_dev = dd;
    if (slot >= 0) {
        if (slot_linear_dists_pool != nullptr) {
            slot_linear_dists_pool[static_cast<std::size_t>(slot) * kMtpDrafts + 0] = dd;
        }
        if (slot_tree_dists_pool != nullptr) {
            slot_tree_dists_pool[static_cast<std::size_t>(slot) * kernels::kSpecTreeMaxNodes + 0] =
                dd;
        }
    }
    if (out_mapped != nullptr) {
        out_mapped->a1        = a1;
        out_mapped->b1        = b1;
        out_mapped->top1_id   = top1_id;
        out_mapped->top2_id   = top2_id;
        out_mapped->top1_prob = top1_prob;
        out_mapped->top2_prob = top2_prob;
        out_mapped->pad[0]    = 0;
        out_mapped->pad[1]    = 0;
    }

    // 0-KL early-exit & dynamic Tree-3/4/5/6/7 decision strictly from q_0 stats
    // (top1_prob, top2_prob, top1_id, top2_id), NEVER from the realized draw a1.
    const int32_t eos_tok = (cond.eos_token_dev != nullptr) ? *cond.eos_token_dev : -1;
    const bool eos_top1   = (eos_tok >= 0 && top1_id == eos_tok);
    const bool eos_top2   = (eos_tok >= 0 && top2_id == eos_tok);
    const bool ids_ok =
        (cond.allow_tree4 != 0 && !eos_top1 && !eos_top2 && top2_id >= 0 && top2_id != top1_id);
    const bool choose_t567 = ids_ok && (cond.tree_max_m >= 5) && (cond.max_depth >= 2) &&
                             (top2_prob >= cond.tree56_min_top2_prob) &&
                             (top1_prob <= cond.tree56_max_top1_prob);
    const bool choose_t4 = !choose_t567 && ids_ok && (top2_prob >= cond.tree4_min_top2_prob) &&
                           (top1_prob < cond.tree4_max_top1_prob);
    const bool stop_for_tree3 =
        (choose_t4 && (cond.allow_tree3 >= 2 ||
                       (cond.allow_tree3 == 1 && top1_prob < cond.min_reach_prob)));

    int32_t tree_m       = 0;
    unsigned int cont_p1 = 0u;
    if (choose_t567) {
        tree_m  = 5;
        cont_p1 = 2u;  // Pass-1 SWITCH branch 2: T=2 dual-branch [a1, b1]
    } else if (choose_t4) {
        tree_m  = 1;   // 1 = Tree-3 (actual_depth==1) or Tree-4 (actual_depth>=2)
        cont_p1 = (!stop_for_tree3 && cond.max_depth > 1) ? 1u : 0u;
    } else {
        tree_m  = 0;
        cont_p1 = (!eos_top1 && cond.max_depth > 1 && top1_prob >= cond.min_reach_prob) ? 1u : 0u;
    }

    if (cond.cum_reach_dev != nullptr) st_rel_gpu_f32(cond.cum_reach_dev, top1_prob);
    if (cond.top2_prob_dev != nullptr) st_rel_gpu_f32(cond.top2_prob_dev, top2_prob);
    if (cond.actual_depth_dev != nullptr) st_rel_gpu_i32(cond.actual_depth_dev, 1);
    if (cond.choose_tree4_dev != nullptr) st_rel_gpu_i32(cond.choose_tree4_dev, tree_m);
    if (cond.out_b1_dev != nullptr) st_rel_gpu_i32(cond.out_b1_dev, b1);

    if (cond.cont_handle) cudaGraphSetConditional(cond.cont_handle, cont_p1);
    if (cond.tree4_handle) cudaGraphSetConditional(cond.tree4_handle, (tree_m > 0) ? 1u : 0u);
}

__launch_bounds__(32) __global__ void mtp_sample_from_topk_cond_kernel(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, int32_t B, int32_t K,
    const kernels::SamplingConfig* __restrict__ seq_cfgs, const int32_t* __restrict__ positions,
    int32_t draft_idx, const uint32_t* __restrict__ draw_counters, int32_t* __restrict__ out_tokens,
    kernels::DraftDistribution* __restrict__ out_dists, CondMtpEarlyExitParams cond) {
    kernels::pdl_wait();
    local_topk    = kernels::pdl_coherent(local_topk);
    peer_topk     = kernels::pdl_coherent(peer_topk);
    seq_cfgs      = kernels::pdl_coherent(seq_cfgs);
    positions     = kernels::pdl_coherent(positions);
    draw_counters = kernels::pdl_coherent(draw_counters);
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int lane = static_cast<int>(threadIdx.x);
    if (positions != nullptr && positions[b] < 0) {
        if (lane == 0) {
            out_tokens[b] = 0;
            if (out_dists) out_dists[b].n = 0;
        }
        return;
    }
    const kernels::SamplingConfig cfg = seq_cfgs ? seq_cfgs[b] : kernels::SamplingConfig{};

    __shared__ float cand_val[kernels::kSamplerCandidateCap];
    __shared__ int cand_idx[kernels::kSamplerCandidateCap];
    __shared__ float prob[kernels::kSamplerCandidateCap];

    const int n =
        warp_merge_topk_row<true>(local_topk, peer_topk, b, K, cfg, lane, cand_val, cand_idx);
    if (lane != 0) return;

    const bool greedy = !(cfg.temperature > 0.0f) || n <= 1 || !::isfinite(cand_val[0]);
    float top1_prob   = 1.0f;

    if (greedy) {
        if (n >= 2 && ::isfinite(cand_val[0])) {
            const float m = cand_val[0];
            float z       = 0.0f;
            for (int i = 0; i < n; ++i) {
                prob[i] = ::isfinite(cand_val[i]) ? __expf(cand_val[i] - m) : 0.0f;
                z += prob[i];
            }
            if (z > 0.0f) top1_prob = prob[0] / z;
        }
        st_rel_gpu_i32(out_tokens + b, cand_idx[0]);
        if (out_dists) out_dists[b].n = 0;
    } else {
        kernels::SamplingConfig dcfg = cfg;
        const int slot               = (draft_idx >= 0 && draft_idx < 8) ? draft_idx : 0;
        dcfg.temperature             = cfg.temperature * cfg.draft_temp_scale[slot];
        const int n_draft            = n < kernels::kDraftSupport ? n : kernels::kDraftSupport;
        const int support            = kernels::sampling_support(dcfg, cand_val, n_draft, prob);

        int kept        = support;
        const float cut = cfg.draft_cut[slot];
        if (cut > 0.0f && cut < 1.0f && support > 1) {
            float acc = 0.0f;
            kept      = 0;
            for (int i = 0; i < support; ++i) {
                acc += prob[i];
                ++kept;
                if (acc >= cut) break;
            }
            const float inv = (acc > 0.0f) ? (1.0f / acc) : 1.0f;
            for (int i = 0; i < kept; ++i) prob[i] *= inv;
        }
        kept = draft_clamp_renorm(prob, kept);

        // Strictly q_d stat (max_v q_d(v), independent of realized draw X_d -> 0.0000 KL!).
        top1_prob = prob[0];

        const int32_t pos   = positions ? (positions[b] + 1) : (draft_idx + 1);
        const uint32_t draw = draw_counters ? draw_counters[b] : 0u;
        const float u =
            kernels::sampling_uniform(cfg.seed, pos, kernels::kSamplePurposeDraft, draw);
        st_rel_gpu_i32(out_tokens + b,
                       kernels::sampling_pick_from_support(cand_idx, prob, kept, -1, u));

        if (out_dists) {
            kernels::DraftDistribution& dd = out_dists[b];
            dd.n                           = kept;
            for (int i = 0; i < kept; ++i) {
                dd.ids[i]   = cand_idx[i];
                dd.probs[i] = prob[i];
            }
        }
    }

    if (b == 0) {
        const float r_prev = cond.cum_reach_dev ? ld_acq_gpu_f32(cond.cum_reach_dev) : 1.0f;
        const float r_next = r_prev * top1_prob;
        if (cond.cum_reach_dev != nullptr) st_rel_gpu_f32(cond.cum_reach_dev, r_next);
        if (cond.actual_depth_dev != nullptr) st_rel_gpu_i32(cond.actual_depth_dev, draft_idx + 1);

        const bool is_tree4 =
            (cond.choose_tree4_dev != nullptr && ld_acq_gpu_i32(cond.choose_tree4_dev) != 0);
        const bool stop_for_tree4 = (is_tree4 && draft_idx >= 1);
        const unsigned int cont   = (!stop_for_tree4 && (draft_idx + 1) < cond.max_depth &&
                                     r_next >= cond.min_reach_prob)
                                        ? 1u
                                        : 0u;
        if (cond.cont_handle) cudaGraphSetConditional(cond.cont_handle, cont);
    }
}

__global__ void cond_tree_prep_pass1_kernel(
    const MtpStepInDev* __restrict__ mtp_in_dev, const int32_t* __restrict__ a1_dev,
    const int32_t* __restrict__ b1_dev, const __nv_bfloat16* __restrict__ mtp_hid_in,
    __nv_bfloat16* __restrict__ mtp_prev_h_out, int32_t* __restrict__ dsa_selected,
    int32_t max_keys, MtpTreeTailInDev* __restrict__ tail_in_dev,
    int32_t* __restrict__ p1_in_toks_out) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    mtp_in_dev = kernels::pdl_coherent(mtp_in_dev);
    a1_dev     = kernels::pdl_coherent(a1_dev);
    b1_dev     = kernels::pdl_coherent(b1_dev);
    mtp_hid_in = kernels::pdl_coherent(mtp_hid_in);

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const int32_t slot     = mtp_in_dev->slot;
        const int32_t d0       = mtp_in_dev->dpos[0];
        const int32_t a1       = a1_dev ? ld_acq_gpu_i32(a1_dev) : 0;
        const int32_t b1       = b1_dev ? ld_acq_gpu_i32(b1_dev) : 0;
        const uint32_t ctr     = mtp_in_dev->draw_ctr;
        tail_in_dev->slot       = slot;
        tail_in_dev->tree_nodes = 5;
        tail_in_dev->a1         = a1;
        tail_in_dev->b1         = b1;
        tail_in_dev->pos_pass1[0]  = d0 + 1;
        tail_in_dev->pos_pass1[1]  = d0 + 2;
        tail_in_dev->pos_pass2[0]  = d0 + 3;
        tail_in_dev->pos_pass2[1]  = d0 + 4;
        tail_in_dev->draw_ctr_1[0] = ctr ^ 0x11111111u;
        tail_in_dev->draw_ctr_1[1] = ctr ^ 0x22222222u;
        tail_in_dev->draw_ctr_2[0] = ctr ^ 0x33333333u;
        tail_in_dev->draw_ctr_2[1] = ctr ^ 0x44444444u;
        tail_in_dev->tree_pass1    = kernels::spec_tree_make_mtp_dual_branch(d0, 1);
        tail_in_dev->tree_pass2    = kernels::spec_tree_make_mtp_dual_branch(d0, 2);
        p1_in_toks_out[0]          = (a1 >= 0) ? a1 : 0;
        p1_in_toks_out[1]          = (b1 >= 0) ? b1 : 0;
    }

    // Replicate h_0 -> mtp_prev_h_out[0] and mtp_prev_h_out[1] (6 KiB read -> 12 KiB write).
    constexpr int kVecCols = dims::kHidden >> 3;  // 384 uint4s
    const uint4* sv        = reinterpret_cast<const uint4*>(mtp_hid_in);
    uint4* dv0             = reinterpret_cast<uint4*>(mtp_prev_h_out);
    uint4* dv1             = reinterpret_cast<uint4*>(mtp_prev_h_out + dims::kHidden);
    for (int i = tid; i < kVecCols; i += static_cast<int>(blockDim.x)) {
        const uint4 v = sv[i];
        dv0[i]        = v;
        dv1[i]        = v;
    }

    if (max_keys > dims::kIndexerTopK && dsa_selected != nullptr) {
        int32_t* sel = kernels::pdl_coherent(dsa_selected);
        for (int i = tid; i < dims::kIndexerTopK; i += static_cast<int>(blockDim.x)) {
            sel[dims::kIndexerTopK + i] = sel[i];
        }
    }
}

__launch_bounds__(64) __global__ void mtp_sample_tree_pass1_cond_kernel(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, int32_t K,
    const kernels::SamplingConfig* __restrict__ seq_cfgs,
    const MtpTreeTailInDev* __restrict__ tail_in_dev, int32_t* __restrict__ p1_out_toks,
    kernels::DraftDistribution* __restrict__ p1_out_dists, int32_t* __restrict__ lin_a2_dev,
    kernels::DraftDistribution* __restrict__ lin_d1_dev, CondMtpEarlyExitParams cond) {
    kernels::pdl_wait();
    local_topk  = kernels::pdl_coherent(local_topk);
    peer_topk   = kernels::pdl_coherent(peer_topk);
    seq_cfgs    = kernels::pdl_coherent(seq_cfgs);
    tail_in_dev = kernels::pdl_coherent(tail_in_dev);

    const int b    = static_cast<int>(threadIdx.x >> 5);  // warp 0 = branch A, warp 1 = branch B
    const int lane = static_cast<int>(threadIdx.x & 31);

    __shared__ float s_cand_val[2][kernels::kDraftSupport];
    __shared__ int s_cand_idx[2][kernels::kDraftSupport];
    __shared__ float s_prob[2][kernels::kDraftSupport];
    __shared__ float s_top1_prob[2];
    __shared__ int32_t s_top1_id[2];

    const kernels::SamplingConfig cfg = seq_cfgs ? seq_cfgs[b] : kernels::SamplingConfig{};
    const int k_eff = (K < kernels::kDraftSupport) ? K : kernels::kDraftSupport;
    const int n =
        warp_merge_topk_row<true>(local_topk, peer_topk, b, k_eff, cfg, lane, s_cand_val[b],
                                  s_cand_idx[b]);

    if (lane == 0) {
        const bool greedy = !(cfg.temperature > 0.0f) || n <= 1 || !::isfinite(s_cand_val[b][0]);
        float top1_prob   = 1.0f;
        int32_t top1_id   = s_cand_idx[b][0];
        int32_t picked    = s_cand_idx[b][0];
        kernels::DraftDistribution dd{};

        if (greedy) {
            if (n >= 2 && ::isfinite(s_cand_val[b][0])) {
                const float m = s_cand_val[b][0];
                float z       = 0.0f;
                for (int i = 0; i < n; ++i) {
                    s_prob[b][i] = ::isfinite(s_cand_val[b][i]) ? __expf(s_cand_val[b][i] - m) : 0.0f;
                    z += s_prob[b][i];
                }
                if (z > 0.0f) top1_prob = s_prob[b][0] / z;
            }
            dd.n = 0;
        } else {
            kernels::SamplingConfig dcfg = cfg;
            dcfg.temperature             = cfg.temperature * cfg.draft_temp_scale[1];
            const int support = kernels::sampling_support(dcfg, s_cand_val[b], n, s_prob[b]);
            int kept          = support;
            const float cut   = cfg.draft_cut[1];
            if (cut > 0.0f && cut < 1.0f && support > 1) {
                float acc = 0.0f;
                kept      = 0;
                for (int i = 0; i < support; ++i) {
                    acc += s_prob[b][i];
                    ++kept;
                    if (acc >= cut) break;
                }
                const float inv = (acc > 0.0f) ? (1.0f / acc) : 1.0f;
                for (int i = 0; i < kept; ++i) s_prob[b][i] *= inv;
            }
            kept      = draft_clamp_renorm(s_prob[b], kept);
            top1_prob = s_prob[b][0];
            top1_id   = s_cand_idx[b][0];

            const int32_t pos   = tail_in_dev->pos_pass1[b] + 1;
            const uint32_t draw = tail_in_dev->draw_ctr_1[b];
            const float u =
                kernels::sampling_uniform(cfg.seed, pos, kernels::kSamplePurposeDraft, draw);
            picked = kernels::sampling_pick_from_support(s_cand_idx[b], s_prob[b], kept, -1, u);
            dd.n   = kept;
            for (int i = 0; i < kept; ++i) {
                dd.ids[i]   = s_cand_idx[b][i];
                dd.probs[i] = s_prob[b][i];
            }
        }

        st_rel_gpu_i32(p1_out_toks + b, (picked >= 0) ? picked : 0);
        if (p1_out_dists != nullptr) p1_out_dists[b] = dd;
        if (b == 0) {
            if (lin_a2_dev != nullptr) st_rel_gpu_i32(lin_a2_dev, (picked >= 0) ? picked : 0);
            if (lin_d1_dev != nullptr) *lin_d1_dev = dd;
        }
        s_top1_prob[b] = top1_prob;
        s_top1_id[b]   = top1_id;
    }
    __syncthreads();

    if (b == 0 && lane == 0) {
        const float p1_a = cond.cum_reach_dev ? ld_acq_gpu_f32(cond.cum_reach_dev) : 1.0f;
        const float p1_b = cond.top2_prob_dev ? ld_acq_gpu_f32(cond.top2_prob_dev) : 0.0f;
        const float reach_a   = p1_a * s_top1_prob[0];
        const float reach_b   = p1_b * s_top1_prob[1];
        const int32_t eos_tok = (cond.eos_token_dev != nullptr) ? *cond.eos_token_dev : -1;
        const bool eos_a      = (eos_tok >= 0 && s_top1_id[0] == eos_tok);
        const bool eos_b      = (eos_tok >= 0 && s_top1_id[1] == eos_tok);

        const bool want_a3 =
            (cond.max_depth >= 3 && cond.tree_max_m >= 6 && !eos_a && reach_a >= cond.min_reach_prob);
        const bool want_b3 =
            (want_a3 && cond.tree_max_m >= 7 && !eos_b && reach_b >= cond.min_reach_prob);

        int32_t tree_m       = 5;
        int32_t act_depth    = 2;
        unsigned int p2_mode = 0u;
        if (want_b3) {
            tree_m    = 7;
            act_depth = 3;
            p2_mode   = 2u;  // Tree-7 (3+3) Pass-2 T=2
        } else if (want_a3) {
            tree_m    = 6;
            act_depth = 3;
            p2_mode   = 1u;  // Tree-6 (3+2) Pass-2 T=1
        }
        if (cond.choose_tree4_dev != nullptr) st_rel_gpu_i32(cond.choose_tree4_dev, tree_m);
        if (cond.actual_depth_dev != nullptr) st_rel_gpu_i32(cond.actual_depth_dev, act_depth);
        if (cond.cont_handle) cudaGraphSetConditional(cond.cont_handle, p2_mode);
    }
}

__launch_bounds__(256) __global__ void mtp_sample_from_topk_cond_batched_kernel(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, int32_t B_bucket, int32_t K,
    const kernels::SamplingConfig* __restrict__ seq_cfgs, MtpBatchInDev* __restrict__ in_dev,
    int32_t draft_idx, int32_t max_depth, float min_reach_prob, int32_t eos_token,
    int32_t* __restrict__ out_tokens, kernels::DraftDistribution* __restrict__ out_dists,
    float* __restrict__ batch_cum_reach_dev, int32_t* __restrict__ batch_actual_depth_dev,
    cudaGraphConditionalHandle cont_handle) {
    kernels::pdl_wait();
    local_topk = kernels::pdl_coherent(local_topk);
    peer_topk  = kernels::pdl_coherent(peer_topk);
    seq_cfgs   = kernels::pdl_coherent(seq_cfgs);
    in_dev     = kernels::pdl_coherent(in_dev);

    constexpr int kNumWarps = 8;
    const int warp_id       = static_cast<int>(threadIdx.x >> 5);
    const int lane          = static_cast<int>(threadIdx.x & 31);

    __shared__ float s_cand_val[kNumWarps][kernels::kDraftSupport];
    __shared__ int s_cand_idx[kNumWarps][kernels::kDraftSupport];
    __shared__ float s_prob[kNumWarps][kernels::kDraftSupport];
    __shared__ int s_any_cont;

    if (threadIdx.x == 0) s_any_cont = 0;
    __syncthreads();

    const int k_eff = (K < kernels::kDraftSupport) ? K : kernels::kDraftSupport;
    for (int b = warp_id; b < B_bucket; b += kNumWarps) {
        const int32_t slot = in_dev->slots[b];
        const int32_t dep  = in_dev->depth[b];
        const int32_t dpos = in_dev->dpos[draft_idx][b];
        if (slot < 0 || draft_idx >= dep || dpos < 0) {
            if (lane == 0) {
                st_rel_gpu_i32(out_tokens + b, 0);
                if (out_dists != nullptr) out_dists[b].n = 0;
            }
            continue;
        }

        const kernels::SamplingConfig cfg = seq_cfgs ? seq_cfgs[b] : kernels::SamplingConfig{};
        const int n = warp_merge_topk_row<true>(local_topk, peer_topk, b, k_eff, cfg, lane,
                                                s_cand_val[warp_id], s_cand_idx[warp_id]);
        if (lane != 0) continue;

        const bool greedy =
            !(cfg.temperature > 0.0f) || n <= 1 || !::isfinite(s_cand_val[warp_id][0]);
        float top1_prob = 1.0f;
        int32_t top1_id = s_cand_idx[warp_id][0];

        if (greedy) {
            if (n >= 2 && ::isfinite(s_cand_val[warp_id][0])) {
                const float m = s_cand_val[warp_id][0];
                float z       = 0.0f;
                for (int i = 0; i < n; ++i) {
                    s_prob[warp_id][i] =
                        ::isfinite(s_cand_val[warp_id][i]) ? __expf(s_cand_val[warp_id][i] - m)
                                                           : 0.0f;
                    z += s_prob[warp_id][i];
                }
                if (z > 0.0f) top1_prob = s_prob[warp_id][0] / z;
            }
            st_rel_gpu_i32(out_tokens + b, s_cand_idx[warp_id][0]);
            if (out_dists != nullptr) out_dists[b].n = 0;
        } else {
            kernels::SamplingConfig dcfg = cfg;
            const int dslot              = (draft_idx >= 0 && draft_idx < 8) ? draft_idx : 0;
            dcfg.temperature             = cfg.temperature * cfg.draft_temp_scale[dslot];
            const int support =
                kernels::sampling_support(dcfg, s_cand_val[warp_id], n, s_prob[warp_id]);
            int kept        = support;
            const float cut = cfg.draft_cut[dslot];
            if (cut > 0.0f && cut < 1.0f && support > 1) {
                float acc = 0.0f;
                kept      = 0;
                for (int i = 0; i < support; ++i) {
                    acc += s_prob[warp_id][i];
                    ++kept;
                    if (acc >= cut) break;
                }
                const float inv = (acc > 0.0f) ? (1.0f / acc) : 1.0f;
                for (int i = 0; i < kept; ++i) s_prob[warp_id][i] *= inv;
            }
            kept      = draft_clamp_renorm(s_prob[warp_id], kept);
            top1_prob = s_prob[warp_id][0];
            top1_id   = s_cand_idx[warp_id][0];

            const int32_t pos   = dpos + 1;
            const uint32_t draw = in_dev->draw_ctr[b];
            const float u =
                kernels::sampling_uniform(cfg.seed, pos, kernels::kSamplePurposeDraft, draw);
            st_rel_gpu_i32(
                out_tokens + b,
                kernels::sampling_pick_from_support(s_cand_idx[warp_id], s_prob[warp_id], kept, -1,
                                                    u));
            if (out_dists != nullptr) {
                kernels::DraftDistribution& dd = out_dists[b];
                dd.n                           = kept;
                for (int i = 0; i < kept; ++i) {
                    dd.ids[i]   = s_cand_idx[warp_id][i];
                    dd.probs[i] = s_prob[warp_id][i];
                }
            }
        }

        const float r_prev = (draft_idx == 0 || batch_cum_reach_dev == nullptr)
                                 ? 1.0f
                                 : ld_acq_gpu_f32(batch_cum_reach_dev + b);
        const float r_next = r_prev * top1_prob;
        if (batch_cum_reach_dev != nullptr) st_rel_gpu_f32(batch_cum_reach_dev + b, r_next);
        if (batch_actual_depth_dev != nullptr) {
            st_rel_gpu_i32(batch_actual_depth_dev + b, draft_idx + 1);
        }

        const bool eos_top1 = (eos_token >= 0 && top1_id == eos_token);
        const bool slot_cont = (draft_idx + 1 < dep) && (draft_idx + 1 < max_depth) && !eos_top1 &&
                               (r_next >= min_reach_prob) && (in_dev->dpos[draft_idx + 1][b] >= 0);
        if (slot_cont) {
            atomicOr(&s_any_cont, 1);
        } else {
            for (int k = draft_idx + 1; k < max_depth && k < kMtpDrafts; ++k) {
                in_dev->dpos[k][b] = -1;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0 && cont_handle) {
        cudaGraphSetConditional(cont_handle, s_any_cont ? 1u : 0u);
    }
}
#endif

}  // namespace

void step_copy_tree_in(TreeStepInDev* dst, const TreeStepInDev* src, cudaStream_t s,
                       FusedStepTimingDev* timing_mapped) {
    copy_tree_in_kernel<<<1, 128, 0, s>>>(dst, src, timing_mapped);
    CUDA_CHECK(cudaGetLastError());
}

void step_tree_prep(const TreeStepInDev* in, int32_t* slot_token_counts,
                    const int32_t* state_block_tables, int32_t max_pages_per_seq,
                    kernels::SamplingConfig* seq_cfg_out, int32_t* block_table_out,
                    cudaStream_t s) {
    CUDA_CHECK(kernels::pdl_launch(tree_prep_kernel, dim3(1), dim3(128), 0, s, in,
                                   slot_token_counts, state_block_tables, max_pages_per_seq,
                                   seq_cfg_out, block_table_out));
}

void step_tree_verify_accept(const kernels::LocalTopKEntry* local_topk,
                             const kernels::LocalTopKEntry* peer_topk, int32_t M, int32_t K,
                             const TreeStepInDev* in, const kernels::SamplingConfig* seq_cfg,
                             const kernels::DraftDistribution* slot_tree_dists,
                             BatchStepOutDev* out, kernels::SpecTreeCommit* commit_out,
                             cudaStream_t s, const kernels::LocalTopKStats* local_stats,
                             const kernels::LocalTopKStats* peer_stats) {
    if (M <= 0) return;
    CUDA_CHECK(kernels::pdl_launch(tree_verify_accept_kernel, dim3(1), dim3(32), 0, s, local_topk,
                                   peer_topk, local_stats, peer_stats, M, K, in, seq_cfg,
                                   slot_tree_dists, out, commit_out));
}

void step_save_committed_hidden_tree(const __nv_bfloat16* trunk_hidden,
                                     const kernels::SpecTreeCommit* commit,
                                     __nv_bfloat16* slot_hidden_pool, cudaStream_t s) {
    CUDA_CHECK(kernels::pdl_launch(
        save_committed_hidden_tree_kernel,
        dim3(static_cast<unsigned int>(kernels::kSpecTreeMaxDepth)), dim3(256), 0, s, trunk_hidden,
        commit, slot_hidden_pool));
}

void step_mtp_sample_top2_from_topk(const kernels::LocalTopKEntry* local_topk,
                                    const kernels::LocalTopKEntry* peer_topk, int32_t K,
                                    const kernels::SamplingConfig* seq_cfg, const int32_t* pos_dev,
                                    const uint32_t* draw_ctr_dev, const MtpStepInDev* in_dev,
                                    int32_t* out_a1_dev,
                                    kernels::DraftDistribution* out_dist_tmp_dev,
                                    kernels::DraftDistribution* slot_linear_dists_pool,
                                    kernels::DraftDistribution* slot_tree_dists_pool,
                                    MtpPass0OutDev* out_mapped, cudaStream_t s) {
    CUDA_CHECK(kernels::pdl_launch(
        mtp_sample_top2_from_topk_kernel, dim3(1), dim3(32), 0, s, local_topk, peer_topk, K,
        seq_cfg, pos_dev, draw_ctr_dev, in_dev, out_a1_dev, out_dist_tmp_dev,
        slot_linear_dists_pool, slot_tree_dists_pool, out_mapped));
}

void step_copy_mtp_tree_tail_in(MtpTreeTailInDev* dst, const MtpTreeTailInDev* src,
                                int32_t* toks_pass1_out, cudaStream_t s) {
    copy_mtp_tree_tail_in_kernel<<<1, 128, 0, s>>>(dst, src, toks_pass1_out);
    CUDA_CHECK(cudaGetLastError());
}

void step_mtp_tree_tail_finish(const MtpTreeTailInDev* in_dev, const int32_t* pass1_toks,
                               const int32_t* pass2_toks,
                               const kernels::DraftDistribution* pass1_dists,
                               const kernels::DraftDistribution* pass2_dists,
                               kernels::DraftDistribution* slot_linear_dists_pool,
                               kernels::DraftDistribution* slot_tree_dists_pool,
                               MtpTreeTailOutDev* out_mapped, cudaStream_t s) {
    CUDA_CHECK(kernels::pdl_launch(
        mtp_tree_tail_finish_kernel, dim3(1), dim3(32), 0, s, in_dev, pass1_toks, pass2_toks,
        pass1_dists, pass2_dists, slot_linear_dists_pool, slot_tree_dists_pool, out_mapped));
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
void step_verify_to_mtp_bridge_cond(
    const BatchStepInDev* batch_in_dev, const BatchStepOutDev* batch_out_dev,
    const kernels::SamplingConfig* seq_cfgs, const __nv_bfloat16* trunk_hidden,
    const int32_t* state_block_tables, int32_t max_pages_per_seq, int32_t W, int32_t depth,
    int32_t eos_token, int32_t max_context, const uint32_t* draw_ctr_mapped,
    MtpStepInDev* mtp_in_dev, int32_t* mtp_btable_out, __nv_bfloat16* mtp_commit_h_out,
    kernels::SamplingConfig* mtp_cfg_out, cudaGraphConditionalHandle switch_commit_handle,
    cudaGraphConditionalHandle run_mtp_handle, float* cum_reach_dev, int32_t* actual_depth_dev,
    int32_t* choose_tree4_dev, int32_t* out_b1_dev, FusedStepTimingDev* timing_mapped,
    cudaStream_t s) {
    if (W <= 0 || W > kStepMaxTokens) {
        throw std::invalid_argument("step_verify_to_mtp_bridge_cond: W out of range");
    }
    if (depth < 0 || depth > kMtpDrafts) {
        throw std::invalid_argument("step_verify_to_mtp_bridge_cond: depth out of range");
    }
    CUDA_CHECK(kernels::pdl_launch(
        verify_to_mtp_bridge_cond_kernel, dim3(1), dim3(256), 0, s, batch_in_dev, batch_out_dev,
        seq_cfgs, trunk_hidden, state_block_tables, max_pages_per_seq, W, depth, eos_token,
        max_context, draw_ctr_mapped, mtp_in_dev, mtp_btable_out, mtp_commit_h_out, mtp_cfg_out,
        switch_commit_handle, run_mtp_handle, cum_reach_dev, actual_depth_dev, choose_tree4_dev,
        out_b1_dev, timing_mapped));
}

void step_tree_verify_to_mtp_bridge_cond(
    const TreeStepInDev* tree_in_dev, const BatchStepOutDev* batch_out_dev,
    const kernels::SpecTreeCommit* commit, const kernels::SamplingConfig* seq_cfg,
    const __nv_bfloat16* trunk_hidden, const int32_t* state_block_tables,
    int32_t max_pages_per_seq, int32_t max_commit, int32_t depth, int32_t max_context,
    const uint32_t* draw_ctr_mapped, MtpStepInDev* mtp_in_dev, int32_t* mtp_btable_out,
    __nv_bfloat16* mtp_commit_h_out, __nv_bfloat16* slot_hidden_pool,
    kernels::SamplingConfig* mtp_cfg_out, cudaGraphConditionalHandle switch_commit_handle,
    cudaGraphConditionalHandle run_mtp_handle, float* cum_reach_dev, int32_t* actual_depth_dev,
    int32_t* choose_tree4_dev, int32_t* out_b1_dev, FusedStepTimingDev* timing_mapped,
    cudaStream_t s) {
    if (max_commit <= 0 || max_commit > kStepMaxTokens) {
        throw std::invalid_argument("step_tree_verify_to_mtp_bridge_cond: max_commit out of range");
    }
    if (depth < 0 || depth > kMtpDrafts) {
        throw std::invalid_argument("step_tree_verify_to_mtp_bridge_cond: depth out of range");
    }
    CUDA_CHECK(kernels::pdl_launch(
        tree_verify_to_mtp_bridge_cond_kernel, dim3(1), dim3(256), 0, s, tree_in_dev, batch_out_dev,
        commit, seq_cfg, trunk_hidden, state_block_tables, max_pages_per_seq, max_commit, depth,
        max_context, draw_ctr_mapped, mtp_in_dev, mtp_btable_out, mtp_commit_h_out,
        slot_hidden_pool, mtp_cfg_out, switch_commit_handle, run_mtp_handle, cum_reach_dev,
        actual_depth_dev, choose_tree4_dev, out_b1_dev, timing_mapped));
}

void step_mtp_sample_top2_from_topk_cond(
    const kernels::LocalTopKEntry* local_topk, const kernels::LocalTopKEntry* peer_topk, int32_t K,
    const kernels::SamplingConfig* seq_cfg, const int32_t* pos_dev, const uint32_t* draw_ctr_dev,
    const MtpStepInDev* in_dev, int32_t* out_a1_dev,
    kernels::DraftDistribution* out_dist_tmp_dev,
    kernels::DraftDistribution* slot_linear_dists_pool,
    kernels::DraftDistribution* slot_tree_dists_pool, MtpPass0OutDev* out_mapped,
    const CondMtpEarlyExitParams& cond, cudaStream_t s) {
    CUDA_CHECK(kernels::pdl_launch(
        mtp_sample_top2_from_topk_cond_kernel, dim3(1), dim3(32), 0, s, local_topk, peer_topk, K,
        seq_cfg, pos_dev, draw_ctr_dev, in_dev, out_a1_dev, out_dist_tmp_dev,
        slot_linear_dists_pool, slot_tree_dists_pool, out_mapped, cond));
}

void step_mtp_sample_from_topk_cond(
    const kernels::LocalTopKEntry* local_topk, const kernels::LocalTopKEntry* peer_topk, int32_t B,
    int32_t K, const kernels::SamplingConfig* seq_cfgs, const int32_t* positions,
    int32_t draft_idx, const uint32_t* draw_counters, int32_t* out_tokens,
    kernels::DraftDistribution* out_dists, const CondMtpEarlyExitParams& cond, cudaStream_t s) {
    if (B <= 0) return;
    CUDA_CHECK(kernels::pdl_launch(
        mtp_sample_from_topk_cond_kernel, dim3(static_cast<unsigned int>(B)), dim3(32), 0, s,
        local_topk, peer_topk, B, K, seq_cfgs, positions, draft_idx, draw_counters, out_tokens,
        out_dists, cond));
}

void step_cond_tree_prep_pass1(const MtpStepInDev* mtp_in_dev, const int32_t* a1_dev,
                               const int32_t* b1_dev, const __nv_bfloat16* mtp_hid_in,
                               __nv_bfloat16* mtp_prev_h_out, int32_t* dsa_selected,
                               int32_t max_keys, MtpTreeTailInDev* tail_in_dev,
                               int32_t* p1_in_toks_out, cudaStream_t s) {
    CUDA_CHECK(kernels::pdl_launch(cond_tree_prep_pass1_kernel, dim3(1), dim3(256), 0, s,
                                   mtp_in_dev, a1_dev, b1_dev, mtp_hid_in, mtp_prev_h_out,
                                   dsa_selected, max_keys, tail_in_dev, p1_in_toks_out));
}

void step_mtp_sample_tree_pass1_cond(
    const kernels::LocalTopKEntry* local_topk, const kernels::LocalTopKEntry* peer_topk, int32_t K,
    const kernels::SamplingConfig* seq_cfgs, const MtpTreeTailInDev* tail_in_dev,
    int32_t* p1_out_toks, kernels::DraftDistribution* p1_out_dists, int32_t* lin_a2_dev,
    kernels::DraftDistribution* lin_d1_dev, const CondMtpEarlyExitParams& cond, cudaStream_t s) {
    CUDA_CHECK(kernels::pdl_launch(mtp_sample_tree_pass1_cond_kernel, dim3(1), dim3(64), 0, s,
                                   local_topk, peer_topk, K, seq_cfgs, tail_in_dev, p1_out_toks,
                                   p1_out_dists, lin_a2_dev, lin_d1_dev, cond));
}

void step_mtp_sample_from_topk_cond_batched(
    const kernels::LocalTopKEntry* local_topk, const kernels::LocalTopKEntry* peer_topk,
    int32_t B_bucket, int32_t K, const kernels::SamplingConfig* seq_cfgs, MtpBatchInDev* in_dev,
    int32_t draft_idx, int32_t max_depth, float min_reach_prob, int32_t eos_token,
    int32_t* out_tokens, kernels::DraftDistribution* out_dists, float* batch_cum_reach_dev,
    int32_t* batch_actual_depth_dev, cudaGraphConditionalHandle cont_handle, cudaStream_t s) {
    if (B_bucket <= 0) return;
    CUDA_CHECK(kernels::pdl_launch(
        mtp_sample_from_topk_cond_batched_kernel, dim3(1), dim3(256), 0, s, local_topk, peer_topk,
        B_bucket, K, seq_cfgs, in_dev, draft_idx, max_depth, min_reach_prob, eos_token, out_tokens,
        out_dists, batch_cum_reach_dev, batch_actual_depth_dev, cont_handle));
}
#endif

}  // namespace chonkengine::model
