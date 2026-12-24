#pragma once

// Per-request and batch-aware choices for speculative decoding: how many MTP tokens to draft, and
// whether a prompt lookup proposal beats the MTP round it would replace. Both use only past
// acceptance counts, measured step timings, and the lookup estimate — never the value of a pending
// draft — so they are strictly lossless (0.0000 KL).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace chonkengine::engine {

// Calibrated post-PR#7 NVFP4 single-user defaults at 4K context (ms).
inline constexpr int kMaxMtpDepth               = 5;
inline constexpr int kMaxVerifyDrafts           = 7;  // verify width <= 8 (anchor + 7 drafts)
inline constexpr double kDefaultVerifyBaseMs    = 11.2;
inline constexpr double kDefaultVerifySlopeMs   = 1.15;
inline constexpr double kDefaultDraftMs         = 0.55;  // per MTP pass; pass 0 also refreshes KV

// Default single-user verify times in ms for 0..7 drafts (width 1..8), derived from the calibrated
// NVFP4 linear cost model (V0 = 11.2 ms, slope = 1.15 ms/draft).
inline constexpr std::array<double, 8> kVerifyMs{
    11.20, 12.35, 13.50, 14.65, 15.80, 16.95, 18.10, 19.25};
inline constexpr double kDraftMs = kDefaultDraftMs;

struct StepCostModel {
    double verify_base_ms  = kDefaultVerifyBaseMs;
    double verify_slope_ms = kDefaultVerifySlopeMs;
    double draft_ms        = kDefaultDraftMs;

    [[nodiscard]] constexpr double verify_ms(int verified) const noexcept {
        return verify_base_ms + verify_slope_ms * static_cast<double>(std::max(0, verified));
    }

    [[nodiscard]] constexpr double draft_total_ms(int next_drafts) const noexcept {
        // next_drafts == 0 still runs one cache-only refresh pass.
        return draft_ms * static_cast<double>(std::max(1, next_drafts));
    }

    [[nodiscard]] constexpr double round_ms(int verified, int next_drafts) const noexcept {
        return verify_ms(verified) + draft_total_ms(next_drafts);
    }
};

[[nodiscard]] inline double round_ms(int verified, int next_drafts,
                                     const StepCostModel& cost) noexcept {
    return cost.round_ms(verified, next_drafts);
}

[[nodiscard]] inline double round_ms(int verified, int next_drafts) noexcept {
    const int v = std::clamp(verified, 0, static_cast<int>(kVerifyMs.size()) - 1);
    return kVerifyMs[static_cast<std::size_t>(v)] + kDraftMs * std::max(1, next_drafts);
}

// Expected committed tokens from a round that verifies n drafts, each accepted with probability p.
[[nodiscard]] inline double expected_tokens(double p, int n) noexcept {
    double tokens = 1.0, reach = 1.0;
    for (int i = 0; i < n; ++i) tokens += reach *= p;
    return tokens;
}

// Exact throughput-maximizing MTP depth in [1..cap] for acceptance probability `p` and cost model.
// Returns 0 only when `max_depth <= 0`. Ties prefer the smaller depth.
[[nodiscard]] inline int optimal_mtp_depth(double p, const StepCostModel& cost,
                                           int max_depth = kMaxMtpDepth) noexcept {
    if (max_depth <= 0) return 0;
    const int cap = std::clamp(max_depth, 1, kMaxMtpDepth);
    p             = std::clamp(p, 0.0, 1.0);
    int best_d    = 1;
    double best_r = expected_tokens(p, 1) / cost.round_ms(1, 1);
    for (int d = 2; d <= cap; ++d) {
        const double r = expected_tokens(p, d) / cost.round_ms(d, d);
        if (r > best_r * (1.0 + 1e-9)) {
            best_r = r;
            best_d = d;
        }
    }
    return best_d;
}

// Per-request MTP acceptance tracker and hysteresis-smoothed depth selector (1..kMaxDepth).
class DraftDepthPolicy {
public:
    static constexpr int kMaxDepth = kMaxMtpDepth;

    explicit DraftDepthPolicy(int start = 2, int max_depth = kMaxDepth) noexcept
        : max_depth_(std::clamp(max_depth, 1, kMaxDepth)),
          depth_(std::clamp(start, 1, max_depth_)) {}

    [[nodiscard]] int depth() const noexcept { return depth_; }
    [[nodiscard]] int max_depth() const noexcept { return max_depth_; }

    // Estimated probability that a draft is accepted when all drafts before it were. Drafts after
    // the first rejection were never tested, so they do not count as failures.
    [[nodiscard]] double acceptance() const noexcept {
        // Four trials at the typical rate keep the first rounds from swinging it.
        double hits = 0.6 * 4, trials = 4;
        for (int i = 0; i < count_; ++i) {
            hits += window_[i].accepted;
            trials += std::min(window_[i].accepted + 1, window_[i].offered);
        }
        return hits / trials;
    }

    [[nodiscard]] int optimal_depth(const StepCostModel& cost,
                                    int max_depth = kMaxDepth) const noexcept {
        return optimal_mtp_depth(acceptance(), cost, std::min(max_depth, max_depth_));
    }

    void observe(int accepted, int offered, const StepCostModel& cost, int max_depth) noexcept {
        if (offered <= 0) return;
        const int cap = std::clamp(std::min(max_depth, max_depth_), 1, kMaxDepth);
        if (depth_ > cap) depth_ = cap;

        window_[next_] = {std::clamp(accepted, 0, offered), offered};
        next_          = (next_ + 1) % kWindow;
        count_         = std::min(count_ + 1, kWindow);
        if (++since_change_ < kMinRounds) return;

        // Move one step toward the optimal depth, only for a clear gain, to avoid thrashing near
        // break-even boundaries.
        const double p     = acceptance();
        const double floor = 1.01 * tokens_per_ms(p, depth_, cost);
        if (depth_ < cap && tokens_per_ms(p, depth_ + 1, cost) > floor) {
            ++depth_;
            since_change_ = 0;
        } else if (depth_ > 1 && tokens_per_ms(p, depth_ - 1, cost) > floor) {
            --depth_;
            since_change_ = 0;
        }
    }

    void observe(int accepted, int offered) noexcept {
        observe(accepted, offered, StepCostModel{}, max_depth_);
    }

private:
    [[nodiscard]] static double tokens_per_ms(double p, int depth,
                                              const StepCostModel& cost) noexcept {
        return expected_tokens(p, depth) / cost.round_ms(depth, depth);
    }

    static constexpr int kWindow    = 32;
    static constexpr int kMinRounds = 8;
    struct Round {
        int accepted = 0;
        int offered  = 0;
    };
    std::array<Round, kWindow> window_{};
    int max_depth_    = kMaxDepth;
    int depth_        = 2;
    int next_         = 0;
    int count_        = 0;
    int since_change_ = 0;
};

struct LookupChoice {
    int tokens     = 0;     // proposal tokens to verify; 0 keeps the MTP round
    bool draft_mtp = true;  // draft MTP tokens for the next round, or only refresh the cache
};

// Batch-aware EV comparison between a PromptLookup proposal and the MTP round it would replace.
// Works for all batch sizes B >= 1:
//   - At B == 1, matches exact single-user surplus maximization.
//   - At B > 1, accounts for unified batch verify width (using drafts <= other_drafts is width-free,
//     while widening past other_drafts charges the marginal verify slope across all B sequences) and
//     shared batched MTP passes.
//   - When displacing ready MTP drafts (`ready > 0`) and `match_len >= 0` is supplied, enforces the
//     minimum match floor (6 greedy / 8 sampled) unless empirical `lookup_p >= 0.90`.
[[nodiscard]] inline LookupChoice choose_lookup_for_batch(
    int batch_size, int available, double lookup_p, int ready, double mtp_p, int depth,
    const StepCostModel& cost = StepCostModel{}, int other_drafts = -1, int match_len = -1,
    bool sampled = false) noexcept {
    batch_size = std::max(1, batch_size);
    available  = std::clamp(available, 0, kMaxVerifyDrafts);
    if (available <= 0 || !(lookup_p > 0.0) || !std::isfinite(lookup_p)) return {};

    lookup_p = std::clamp(lookup_p, 0.0, 1.0);
    mtp_p    = std::clamp(mtp_p, 0.0, 1.0);
    ready    = std::clamp(ready, 0, kMaxVerifyDrafts);
    depth    = std::clamp(depth, 0, kMaxMtpDepth);

    if (match_len >= 0 && ready > 0) {
        const int min_match = sampled ? 8 : 6;
        if (match_len < min_match && lookup_p < 0.90) return {};
    }

    if (depth == 0) {
        const int peer_w       = (batch_size == 1) ? 0 : std::max(0, other_drafts);
        const double peer_toks = (batch_size == 1)
                                     ? 0.0
                                     : static_cast<double>(batch_size - 1) *
                                           expected_tokens(mtp_p, peer_w);
        const double base_ms   = cost.verify_ms(peer_w);
        const double rate      = (peer_toks + expected_tokens(mtp_p, 0)) / base_ms;
        const auto surplus     = [&](double p, int n) {
            const int eff_v = (batch_size == 1) ? n : std::max(n, peer_w);
            return (peer_toks + expected_tokens(p, n)) - rate * cost.verify_ms(eff_v);
        };
        LookupChoice best{0, false};
        double best_surplus = surplus(mtp_p, ready);
        for (int n = 1; n <= available; ++n) {
            const double s = surplus(lookup_p, n);
            if (s > best_surplus + 1e-9) {
                best_surplus = s;
                best         = {n, false};
            }
        }
        return best;
    }

    const int peer_w =
        (batch_size == 1) ? 0 : (other_drafts >= 0 ? std::clamp(other_drafts, 0, kMaxVerifyDrafts) : depth);
    const double peer_toks = (batch_size == 1)
                                 ? 0.0
                                 : static_cast<double>(batch_size - 1) *
                                       expected_tokens(mtp_p, depth);
    const double rate = (static_cast<double>(batch_size) * expected_tokens(mtp_p, depth)) /
                        cost.round_ms(depth, depth);
    const auto eff_round_ms = [&](int n, int next_mtp) {
        const int eff_v = (batch_size == 1) ? n : std::max(n, peer_w);
        const int eff_d = (batch_size == 1) ? next_mtp : std::max(next_mtp, depth);
        return cost.round_ms(eff_v, eff_d);
    };
    const auto surplus = [&](double p, int n, int next_mtp) {
        return (peer_toks + expected_tokens(p, n)) - rate * eff_round_ms(n, next_mtp);
    };

    // Entering a round with no MTP drafts costs this much, unless lookup fires again. A fully
    // accepted proposal is taken as the sign that it will.
    const double no_drafts = surplus(mtp_p, depth, depth) - surplus(mtp_p, 0, depth);

    LookupChoice best;
    double best_surplus = surplus(mtp_p, ready, depth);
    double full         = 1.0;
    for (int n = 1; n <= available; ++n) {
        full *= lookup_p;
        const double with_mtp = surplus(lookup_p, n, depth);
        const double refresh  = surplus(lookup_p, n, 0) - (1.0 - full) * no_drafts;
        const double cand     = std::max(with_mtp, refresh);
        if (cand > best_surplus + 1e-9) {
            best_surplus = cand;
            best         = {n, with_mtp >= refresh};
        }
    }
    return best;
}

// Single-user convenience overload (backwards-compatible signature).
[[nodiscard]] inline LookupChoice choose_lookup(int available, double lookup_p, int ready,
                                                double mtp_p, int depth,
                                                const StepCostModel& cost = StepCostModel{}) noexcept {
    return choose_lookup_for_batch(1, available, lookup_p, ready, mtp_p, depth, cost);
}

// Engine-level speculation policy maintaining a live per-(batch_bucket, ctx_bucket) EMA step cost
// model `(verify_base_ms, verify_slope_ms, draft_ms)` initialized to calibrated post-PR#7 NVFP4
// defaults. Computes exact throughput-maximizing MTP depths up to kMaxDepth = 5 across all batch
// sizes and context lengths without artificially clamping B = 2..4 to depth = 1.
class SpecPolicy {
public:
    static constexpr int kMaxDepth     = kMaxMtpDepth;
    static constexpr int kBatchBuckets = 6;  // B in {1, 2, 4, 8, 16, 32}
    static constexpr int kCtxBuckets   = 6;  // ctx in {<=8K, <=32K, <=64K, <=128K, <=256K, >256K}

    SpecPolicy() noexcept {
        for (int b = 0; b < kBatchBuckets; ++b) {
            for (int c = 0; c < kCtxBuckets; ++c) {
                buckets_[static_cast<std::size_t>(b)][static_cast<std::size_t>(c)].model =
                    default_cost_for_indices(b, c);
            }
        }
    }

    [[nodiscard]] static constexpr int batch_bucket_index(int batch_size) noexcept {
        if (batch_size <= 1) return 0;
        if (batch_size <= 2) return 1;
        if (batch_size <= 4) return 2;
        if (batch_size <= 8) return 3;
        if (batch_size <= 16) return 4;
        return 5;
    }

    // Maps context length or DSA `max_keys` bucket (tokens) to one of 6 context cost buckets.
    [[nodiscard]] static constexpr int ctx_bucket_index(int ctx_bucket) noexcept {
        if (ctx_bucket <= 8192) return 0;
        if (ctx_bucket <= 32768) return 1;
        if (ctx_bucket <= 65536) return 2;
        if (ctx_bucket <= 131072) return 3;
        if (ctx_bucket <= 262144) return 4;
        return 5;
    }

    [[nodiscard]] static constexpr StepCostModel default_cost(int batch_size,
                                                              int ctx_bucket) noexcept {
        return default_cost_for_indices(batch_bucket_index(batch_size),
                                        ctx_bucket_index(ctx_bucket));
    }

    [[nodiscard]] const StepCostModel& cost(int batch_size, int ctx_bucket) const noexcept {
        return buckets_[static_cast<std::size_t>(batch_bucket_index(batch_size))]
                       [static_cast<std::size_t>(ctx_bucket_index(ctx_bucket))]
                           .model;
    }

    // Updates live EMA `(verify_base_ms, verify_slope_ms, draft_ms)` for `(batch_size, ctx_bucket)`
    // from measured step durations. `verified_drafts` defaults to `drafted_depth` when omitted (<0).
    void observe_timing(int batch_size, int ctx_bucket, double verify_ms, double draft_ms,
                        int drafted_depth, int verified_drafts = -1) noexcept {
        auto& st = buckets_[static_cast<std::size_t>(batch_bucket_index(batch_size))]
                           [static_cast<std::size_t>(ctx_bucket_index(ctx_bucket))];

        if (std::isfinite(draft_ms) && draft_ms > 0.0) {
            const int passes      = std::max(1, drafted_depth);
            const double per_pass = std::clamp(draft_ms / static_cast<double>(passes), 0.05, 500.0);
            const double alpha    = (st.draft_samples < 4) ? 0.35 : 0.15;
            if (st.draft_samples == 0) {
                st.model.draft_ms = 0.5 * st.model.draft_ms + 0.5 * per_pass;
            } else {
                st.model.draft_ms += alpha * (per_pass - st.model.draft_ms);
            }
            st.model.draft_ms = std::clamp(st.model.draft_ms, 0.05, 500.0);
            ++st.draft_samples;
        }

        if (std::isfinite(verify_ms) && verify_ms > 0.0) {
            const int v = std::clamp(verified_drafts >= 0 ? verified_drafts : std::max(0, drafted_depth),
                                     0, kMaxVerifyDrafts);
            const double vd = static_cast<double>(v);
            if (st.verify_samples == 0) {
                const double pred = st.model.verify_ms(v);
                if (pred > 0.0 && verify_ms < 0.5 * pred) {
                    // Much faster GPU than GB10 prior: scale both base and slope proportionally.
                    const double scale = verify_ms / pred;
                    st.model.verify_base_ms  = std::max(0.2, st.model.verify_base_ms * scale);
                    st.model.verify_slope_ms = std::max(0.02, st.model.verify_slope_ms * scale);
                } else {
                    // Absorb level shift (e.g., long-context DSA scan cost) primarily into base V0.
                    st.model.verify_base_ms =
                        std::max(0.25 * verify_ms, verify_ms - st.model.verify_slope_ms * vd);
                }
                st.recent_v = vd;
            } else {
                const double pred = st.model.verify_ms(v);
                const double err  = verify_ms - pred;
                const double dv   = vd - st.recent_v;
                if (std::abs(dv) >= 0.5) {
                    // Normalized LMS slope identification when observed verify width varies.
                    constexpr double kSlopeLr = 0.12;
                    const double min_slope    = std::max(0.02, 0.01 * st.model.verify_base_ms);
                    const double max_slope    = std::max(min_slope, st.model.verify_base_ms);
                    st.model.verify_slope_ms = std::clamp(
                        st.model.verify_slope_ms + kSlopeLr * err * dv / (dv * dv + 0.5),
                        min_slope, max_slope);
                }
                const double alpha = (st.verify_samples < 8) ? 0.30 : 0.15;
                const double post_err = verify_ms - st.model.verify_ms(v);
                st.model.verify_base_ms =
                    std::clamp(st.model.verify_base_ms + alpha * post_err, 0.2, 5000.0);
                st.recent_v += alpha * (vd - st.recent_v);
            }
            ++st.verify_samples;
        }
    }

    // Optional built-in acceptance window for standalone / single-stream callers.
    void observe_acceptance(int accepted, int offered) noexcept {
        depth_policy_.observe(accepted, offered);
    }

    [[nodiscard]] double acceptance() const noexcept { return depth_policy_.acceptance(); }

    // Exact throughput-maximizing MTP depth in [1..max_depth] using live EMA costs for
    // `(batch_size, ctx_bucket)` and explicit acceptance probability `acceptance_p`.
    [[nodiscard]] int choose_depth(int batch_size, int ctx_bucket, double acceptance_p,
                                   int max_depth = kMaxDepth) const noexcept {
        return optimal_mtp_depth(acceptance_p, cost(batch_size, ctx_bucket), max_depth);
    }

    // Overload taking a per-request DraftDepthPolicy.
    [[nodiscard]] int choose_depth(int batch_size, int ctx_bucket,
                                   const DraftDepthPolicy& req_policy,
                                   int max_depth = kMaxDepth) const noexcept {
        return optimal_mtp_depth(req_policy.acceptance(), cost(batch_size, ctx_bucket),
                                 std::min(max_depth, req_policy.max_depth()));
    }

    // Convenience overload using the SpecPolicy's own acceptance window.
    [[nodiscard]] int choose_depth(int batch_size, int ctx_bucket,
                                   int max_depth = kMaxDepth) const noexcept {
        return choose_depth(batch_size, ctx_bucket, depth_policy_.acceptance(), max_depth);
    }

    // Batch- and context-aware PromptLookup EV gate using live EMA costs for all B >= 1.
    [[nodiscard]] LookupChoice choose_lookup_for_batch(
        int batch_size, int ctx_bucket, int available, double lookup_p, int ready, double mtp_p,
        int depth, int other_drafts = -1, int match_len = -1, bool sampled = false) const noexcept {
        return chonkengine::engine::choose_lookup_for_batch(
            batch_size, available, lookup_p, ready, mtp_p, depth, cost(batch_size, ctx_bucket),
            other_drafts, match_len, sampled);
    }

private:
    [[nodiscard]] static constexpr StepCostModel default_cost_for_indices(int b_idx,
                                                                          int c_idx) noexcept {
        // Post-PR#7 NVFP4 batch priors (B = 1, 2, 4, 8, 16, 32) at 4K context.
        constexpr std::array<double, kBatchBuckets> kBaseB{11.2, 12.2, 14.0, 18.0, 26.0, 42.0};
        constexpr std::array<double, kBatchBuckets> kSlopeB{1.15, 1.65, 2.60, 4.40, 7.80, 14.50};
        constexpr std::array<double, kBatchBuckets> kDraftB{0.55, 0.65, 0.85, 1.25, 2.00, 3.50};

        // Incremental DSA sparse-indexer + KV scan cost priors by context bucket
        // (<=8K, <=32K, <=64K, <=128K, <=256K, >256K). Refined online by observe_timing().
        constexpr std::array<double, kCtxBuckets> kCtxBaseAdd{0.0, 2.5, 6.0, 12.5, 25.0, 50.0};
        constexpr std::array<double, kCtxBuckets> kCtxSlopeAdd{0.0, 0.15, 0.30, 0.55, 1.00, 1.90};
        constexpr std::array<double, kCtxBuckets> kCtxDraftAdd{0.0, 0.15, 0.35, 0.70, 1.40, 2.80};

        const auto bi = static_cast<std::size_t>(std::clamp(b_idx, 0, kBatchBuckets - 1));
        const auto ci = static_cast<std::size_t>(std::clamp(c_idx, 0, kCtxBuckets - 1));
        return StepCostModel{
            .verify_base_ms  = kBaseB[bi] + kCtxBaseAdd[ci],
            .verify_slope_ms = kSlopeB[bi] + kCtxSlopeAdd[ci],
            .draft_ms        = kDraftB[bi] + kCtxDraftAdd[ci],
        };
    }

    struct BucketState {
        StepCostModel model{};
        double recent_v               = 0.0;
        std::uint64_t verify_samples  = 0;
        std::uint64_t draft_samples   = 0;
    };

    std::array<std::array<BucketState, kCtxBuckets>, kBatchBuckets> buckets_{};
    DraftDepthPolicy depth_policy_{2, kMaxDepth};
};

}  // namespace chonkengine::engine
