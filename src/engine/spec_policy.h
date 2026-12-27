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
#include <span>

namespace chonkengine::engine {

// Calibrated post-PR#7 NVFP4 single-user defaults at 4K context (ms).
inline constexpr int kMaxMtpDepth               = 5;
inline constexpr int kMaxVerifyDrafts           = 7;  // verify width <= 8 (anchor + 7 drafts)
inline constexpr double kDefaultVerifyBaseMs    = 11.2;
inline constexpr double kDefaultVerifySlopeMs   = 1.15;
inline constexpr double kDefaultDraftMs         = 0.55;  // per MTP pass; pass 0 also refreshes KV
inline constexpr double kDefaultCacheOnlyMs     = 0.20;  // CUDA-graphed batched d=0 cache-only pass
inline constexpr int kDefaultScreenedHeadMaxT   = 32;    // Wave D1 screened Q6Split supports T <= 32
inline constexpr double kDefaultScreenedCliffMs = 0.61;  // extra ms when M > screened_head_max_t

// Default single-user verify times in ms for 0..7 drafts (width 1..8), derived from the calibrated
// NVFP4 linear cost model (V0 = 11.2 ms, slope = 1.15 ms/draft).
inline constexpr std::array<double, 8> kVerifyMs{
    11.20, 12.35, 13.50, 14.65, 15.80, 16.95, 18.10, 19.25};
inline constexpr double kDraftMs = kDefaultDraftMs;

struct StepCostModel {
    double verify_base_ms      = kDefaultVerifyBaseMs;
    double verify_slope_ms     = kDefaultVerifySlopeMs;
    double draft_ms            = kDefaultDraftMs;
    double cache_only_draft_ms = kDefaultCacheOnlyMs;
    int batch_size             = 1;
    int screened_head_max_t    = kDefaultScreenedHeadMaxT;
    double screened_cliff_ms   = kDefaultScreenedCliffMs;
    double moe_m8_cliff_ms     = 0.0;

    [[nodiscard]] constexpr double cliff_ms(int verified) const noexcept {
        const int b = batch_size > 1 ? batch_size : 1;
        const int m = b * (1 + std::max(0, verified));
        double c    = 0.0;
        if (screened_head_max_t > 0 && m > screened_head_max_t) {
            c += screened_cliff_ms;
        }
        if (moe_m8_cliff_ms > 0.0 && b >= 2 && m > 8) {
            c += moe_m8_cliff_ms;
        }
        return c;
    }

    [[nodiscard]] constexpr double verify_ms(int verified) const noexcept {
        return verify_base_ms + verify_slope_ms * static_cast<double>(std::max(0, verified)) +
               cliff_ms(verified);
    }

    [[nodiscard]] constexpr double draft_total_ms(int next_drafts) const noexcept {
        // next_drafts <= 0 runs one CUDA-graphed cache-only KV refresh pass.
        if (next_drafts <= 0) return cache_only_draft_ms;
        return draft_ms * static_cast<double>(next_drafts);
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
    const double d_ms =
        (next_drafts <= 0) ? kDefaultCacheOnlyMs : (kDraftMs * static_cast<double>(next_drafts));
    return kVerifyMs[static_cast<std::size_t>(v)] + d_ms;
}

// Expected committed tokens from a round that verifies n drafts, each accepted with probability p.
[[nodiscard]] inline double expected_tokens(double p, int n) noexcept {
    double tokens = 1.0, reach = 1.0;
    for (int i = 0; i < n; ++i) tokens += reach *= p;
    return tokens;
}

// Expected committed tokens from a round that verifies n drafts with per-position conditional
// acceptance probabilities a[0..n-1] (where a[i] = P(accept i | accepted 0..i-1)).
[[nodiscard]] inline double expected_tokens_per_pos(const std::array<double, kMaxMtpDepth>& pos_acc,
                                                    int n) noexcept {
    const int k   = std::clamp(n, 0, kMaxMtpDepth);
    double tokens = 1.0, reach = 1.0;
    for (int i = 0; i < k; ++i) {
        reach *= std::clamp(pos_acc[static_cast<std::size_t>(i)], 0.0, 1.0);
        tokens += reach;
    }
    return tokens;
}

// Exact throughput-maximizing MTP depth in [min_d..cap] for per-position conditional acceptance
// `pos_acc` and cost model. Evaluates d = 0 (plain verify + cache-only refresh) when `allow_zero`
// is true. Returns 0 when `max_depth <= 0`. Ties prefer the smaller depth.
[[nodiscard]] inline int optimal_mtp_depth(const std::array<double, kMaxMtpDepth>& pos_acc,
                                           const StepCostModel& cost,
                                           int max_depth = kMaxMtpDepth,
                                           bool allow_zero = false) noexcept {
    if (max_depth <= 0) return 0;
    const int cap   = std::clamp(max_depth, 1, kMaxMtpDepth);
    const int start = allow_zero ? 0 : 1;
    int best_d      = start;
    double best_r   = expected_tokens_per_pos(pos_acc, start) / cost.round_ms(start, start);
    for (int d = start + 1; d <= cap; ++d) {
        const double r = expected_tokens_per_pos(pos_acc, d) / cost.round_ms(d, d);
        if (r > best_r * (1.0 + 1e-9)) {
            best_r = r;
            best_d = d;
        }
    }
    return best_d;
}

// Exact throughput-maximizing MTP depth in [min_d..cap] for scalar acceptance probability `p`.
[[nodiscard]] inline int optimal_mtp_depth(double p, const StepCostModel& cost,
                                           int max_depth = kMaxMtpDepth,
                                           bool allow_zero = false) noexcept {
    p = std::clamp(p, 0.0, 1.0);
    std::array<double, kMaxMtpDepth> pos_acc{};
    pos_acc.fill(p);
    return optimal_mtp_depth(pos_acc, cost, max_depth, allow_zero);
}

// Per-request MTP acceptance tracker and hysteresis-smoothed depth selector (0/1..kMaxDepth).
// Tracks a 32-round sliding window of (accepted, offered) outcomes and derives both pooled
// acceptance and Empirical-Bayes shrunk per-position conditional acceptance a[0..kMaxDepth-1]
// (observing position i only on rounds where drafts 0..i-1 were accepted, forgetting cleanly
// within 32 rounds on domain transitions, and shrinking unobserved deep positions to the pooled
// prefix rate so depth can still climb cleanly from start = 1).
class DraftDepthPolicy {
public:
    static constexpr int kMaxDepth = kMaxMtpDepth;

    explicit DraftDepthPolicy(int start = 2, int max_depth = kMaxDepth) noexcept
        : max_depth_(std::clamp(max_depth, 1, kMaxDepth)),
          depth_(std::clamp(start, 0, max_depth_)) {}

    [[nodiscard]] int depth() const noexcept { return depth_; }
    [[nodiscard]] int max_depth() const noexcept { return max_depth_; }
    [[nodiscard]] int rounds_observed() const noexcept { return count_; }
    [[nodiscard]] int rounds_since_change() const noexcept { return since_change_; }

    // Pooled conditional acceptance rate across all observed positions in the sliding window.
    [[nodiscard]] double acceptance() const noexcept {
        // Four prior trials at the typical rate keep the first rounds from swinging it.
        double hits = 0.6 * 4.0, trials = 4.0;
        for (int i = 0; i < count_; ++i) {
            hits += window_[static_cast<std::size_t>(i)].accepted;
            trials += std::min(window_[static_cast<std::size_t>(i)].accepted + 1,
                               window_[static_cast<std::size_t>(i)].offered);
        }
        return hits / trials;
    }

    // Per-position conditional acceptance a[pos] = P(accept pos | accepted 0..pos-1) with
    // Empirical Bayes shrinkage toward the pooled prefix acceptance rate.
    [[nodiscard]] double acceptance_at(int pos_zero_based) const noexcept {
        const double p_pool = acceptance();
        if (pos_zero_based < 0 || pos_zero_based >= kMaxDepth) return p_pool;
        double hits   = 0.0;
        double trials = 0.0;
        for (int i = 0; i < count_; ++i) {
            const auto& r = window_[static_cast<std::size_t>(i)];
            const int obs = std::min(r.accepted + 1, r.offered);
            if (pos_zero_based < obs) {
                trials += 1.0;
                if (pos_zero_based < r.accepted) hits += 1.0;
            }
        }
        constexpr double kPosPrior = 4.0;
        return (hits + kPosPrior * p_pool) / (trials + kPosPrior);
    }

    [[nodiscard]] std::array<double, kMaxDepth> per_position_acceptance() const noexcept {
        const double p_pool = acceptance();
        std::array<double, kMaxDepth> hits{};
        std::array<double, kMaxDepth> trials{};
        for (int i = 0; i < count_; ++i) {
            const auto& r = window_[static_cast<std::size_t>(i)];
            const int obs = std::min({r.accepted + 1, r.offered, kMaxDepth});
            for (int pos = 0; pos < obs; ++pos) {
                trials[static_cast<std::size_t>(pos)] += 1.0;
                if (pos < r.accepted) hits[static_cast<std::size_t>(pos)] += 1.0;
            }
        }
        constexpr double kPosPrior = 4.0;
        std::array<double, kMaxDepth> out{};
        for (int pos = 0; pos < kMaxDepth; ++pos) {
            const auto u = static_cast<std::size_t>(pos);
            out[u]       = (hits[u] + kPosPrior * p_pool) / (trials[u] + kPosPrior);
        }
        return out;
    }

    [[nodiscard]] double expected_tokens_for(int n) const noexcept {
        return expected_tokens_per_pos(per_position_acceptance(), n);
    }

    [[nodiscard]] int optimal_depth(const StepCostModel& cost, int max_depth = kMaxDepth,
                                    bool allow_zero = false) const noexcept {
        return optimal_mtp_depth(per_position_acceptance(), cost, std::min(max_depth, max_depth_),
                                 allow_zero);
    }

    // Hysteresis-aware depth selection against `cost`: holds the request's smoothed `depth_`
    // whenever `optimal_depth` does not clear the hysteresis margin (preventing thrashing near
    // break-even boundaries), while switching immediately on large batch/context regime shifts
    // (> 3% throughput gap).
    [[nodiscard]] int choose_depth_hysteresis(const StepCostModel& cost, int max_depth = kMaxDepth,
                                              bool allow_zero = false) const noexcept {
        if (max_depth <= 0) return 0;
        const int cap   = std::clamp(std::min(max_depth, max_depth_), 1, kMaxDepth);
        const int min_d = allow_zero ? 0 : 1;
        const auto pos  = per_position_acceptance();
        const int opt   = optimal_mtp_depth(pos, cost, cap, allow_zero);
        const int cur   = std::clamp(depth_, min_d, cap);
        if (cur == opt) return cur;

        const double cur_rate = expected_tokens_per_pos(pos, cur) / cost.round_ms(cur, cur);
        const double opt_rate = expected_tokens_per_pos(pos, opt) / cost.round_ms(opt, opt);
        // Hold current depth when within the 1% hysteresis band; during the cooldown window
        // (since_change_ < kMinRounds), allow immediate switch only for a large (>3%) regime jump
        // (e.g. batch size jumping B=1 -> B=8 or context bucket shift).
        const double margin = (since_change_ < kMinRounds) ? 1.03 : 1.01;
        if (opt_rate <= cur_rate * margin) return cur;
        return opt;
    }

    void observe(int accepted, int offered, const StepCostModel& cost, int max_depth,
                 bool allow_zero = false) noexcept {
        if (offered <= 0) return;
        const int cap   = std::clamp(std::min(max_depth, max_depth_), 1, kMaxDepth);
        const int min_d = allow_zero ? 0 : 1;
        if (depth_ > cap) depth_ = cap;
        if (depth_ < min_d) depth_ = min_d;

        window_[static_cast<std::size_t>(next_)] = {std::clamp(accepted, 0, offered), offered};
        next_                                    = (next_ + 1) % kWindow;
        count_                                   = std::min(count_ + 1, kWindow);
        if (++since_change_ < kMinRounds) return;

        // Move one step toward the optimal depth, only for a clear (>1%) gain, to avoid thrashing
        // near break-even boundaries.
        const auto pos     = per_position_acceptance();
        const double floor = 1.01 * tokens_per_ms(pos, depth_, cost);
        if (depth_ < cap && tokens_per_ms(pos, depth_ + 1, cost) > floor) {
            ++depth_;
            since_change_ = 0;
        } else if (depth_ > min_d && tokens_per_ms(pos, depth_ - 1, cost) > floor) {
            --depth_;
            since_change_ = 0;
        }
    }

    void observe(int accepted, int offered) noexcept {
        observe(accepted, offered, StepCostModel{}, max_depth_, false);
    }

private:
    [[nodiscard]] static double tokens_per_ms(const std::array<double, kMaxDepth>& pos_acc,
                                              int depth, const StepCostModel& cost) noexcept {
        return expected_tokens_per_pos(pos_acc, depth) / cost.round_ms(depth, depth);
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
        const double base_ms   = cost.round_ms(peer_w, 0);
        const double rate      = (peer_toks + expected_tokens(mtp_p, 0)) / base_ms;
        const auto surplus     = [&](double p, int n) {
            const int eff_v = (batch_size == 1) ? n : std::max(n, peer_w);
            return (peer_toks + expected_tokens(p, n)) - rate * cost.round_ms(eff_v, 0);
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
        (batch_size == 1) ? 0
                          : (other_drafts >= 0 ? std::clamp(other_drafts, 0, kMaxVerifyDrafts) : depth);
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

// Policy parameters for grafting a B=1 SAM/PromptLookup continuation onto a divergent MTP tree
// branch via BatchDecodeEntry::lookup_graft_drafts (verified losslessly with 0.0000 KL).
struct LookupGraftPolicy {
    float max_temperature  = 0.35f;  // greedy and low-temperature codeedit/tool/review decoding
    int min_match_len      = 3;      // minimum SAM suffix match tokens
    double min_accept_rate = 0.45;   // minimum calibrated per-token SAM accept rate
    int max_graft_tokens   = 3;      // maximum SAM continuation tokens to graft
};

// Returns how many tokens (0..max_graft_tokens) of `sam_proposal` to graft onto `mtp_ready`.
// Returns 0 whenever batch_size != 1, constrained, high-temperature, below confidence floor,
// or non-divergent from `mtp_ready` (so matching SAM hits stay on the faster linear cond graph).
[[nodiscard]] inline int choose_lookup_graft(
    int batch_size, float temperature, int match_len, double lookup_p,
    std::span<const std::int32_t> sam_proposal, std::span<const std::int32_t> mtp_ready,
    int max_valid_drafts, bool constrained = false,
    const LookupGraftPolicy& policy = LookupGraftPolicy{}) noexcept {
    if (batch_size != 1 || constrained) return 0;
    if (!std::isfinite(temperature) || temperature > policy.max_temperature) return 0;
    if (mtp_ready.empty() || sam_proposal.empty()) return 0;
    if (match_len < policy.min_match_len || !std::isfinite(lookup_p) ||
        lookup_p < policy.min_accept_rate) {
        return 0;
    }

    int cap = std::min<int>(static_cast<int>(sam_proposal.size()), policy.max_graft_tokens);
    if (max_valid_drafts >= 0) cap = std::min(cap, max_valid_drafts);
    if (cap <= 0) return 0;

    const int shared = std::min<int>(cap, static_cast<int>(mtp_ready.size()));
    bool diverges    = (cap > shared);
    for (int i = 0; i < shared; ++i) {
        if (sam_proposal[static_cast<std::size_t>(i)] != mtp_ready[static_cast<std::size_t>(i)]) {
            diverges = true;
            break;
        }
    }
    return diverges ? cap : 0;
}

// Engine-level speculation policy maintaining a live per-(batch_bucket, ctx_bucket) EMA step cost
// model `(verify_base_ms, verify_slope_ms, draft_ms, cache_only_draft_ms)` initialized to
// calibrated post-PR#7 NVFP4 defaults across 10 fine batch buckets {1,2,3,4,6,8,12,16,24,32} x 6
// context buckets. Evaluates d = 0 automatically at high batch (B >= 8) or when `allow_zero=true`,
// respects per-position acceptance and hysteresis, and supports periodic low-overhead width probes
// so verify_slope_ms remains identifiable even at steady-state widths.
class SpecPolicy {
public:
    static constexpr int kMaxDepth     = kMaxMtpDepth;
    static constexpr int kBatchBuckets = 10;  // B in {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}
    static constexpr int kCtxBuckets   = 6;   // ctx in {<=8K, <=32K, <=64K, <=128K, <=256K, >256K}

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
        if (batch_size <= 3) return 2;
        if (batch_size <= 4) return 3;
        if (batch_size <= 6) return 4;
        if (batch_size <= 8) return 5;
        if (batch_size <= 12) return 6;
        if (batch_size <= 16) return 7;
        if (batch_size <= 24) return 8;
        return 9;
    }

    [[nodiscard]] static constexpr int batch_bucket_size(int b_idx) noexcept {
        constexpr std::array<int, kBatchBuckets> kSizes{1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
        return kSizes[static_cast<std::size_t>(std::clamp(b_idx, 0, kBatchBuckets - 1))];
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

    void set_screened_head_max_t(int max_t) noexcept {
        const int clamped = std::max(0, max_t);
        for (auto& row : buckets_) {
            for (auto& st : row) {
                st.model.screened_head_max_t = clamped;
            }
        }
    }

    [[nodiscard]] const StepCostModel& cost(int batch_size, int ctx_bucket) const noexcept {
        return buckets_[static_cast<std::size_t>(batch_bucket_index(batch_size))]
                       [static_cast<std::size_t>(ctx_bucket_index(ctx_bucket))]
                           .model;
    }

    // Updates live EMA `(verify_base_ms, verify_slope_ms, draft_ms, cache_only_draft_ms)` for
    // `(batch_size, ctx_bucket)` from measured step durations.
    void observe_timing(int batch_size, int ctx_bucket, double verify_ms, double draft_ms,
                        int drafted_depth, int verified_drafts = -1) noexcept {
        auto& st = buckets_[static_cast<std::size_t>(batch_bucket_index(batch_size))]
                           [static_cast<std::size_t>(ctx_bucket_index(ctx_bucket))];

        if (std::isfinite(draft_ms) && draft_ms > 0.0) {
            if (drafted_depth <= 0) {
                const double clamped = std::clamp(draft_ms, 0.02, 50.0);
                const double alpha   = (st.cache_only_samples < 4) ? 0.35 : 0.15;
                if (st.cache_only_samples == 0) {
                    st.model.cache_only_draft_ms = 0.5 * st.model.cache_only_draft_ms + 0.5 * clamped;
                } else {
                    st.model.cache_only_draft_ms += alpha * (clamped - st.model.cache_only_draft_ms);
                }
                st.model.cache_only_draft_ms = std::clamp(st.model.cache_only_draft_ms, 0.02, 50.0);
                ++st.cache_only_samples;
            } else {
                const double per_pass =
                    std::clamp(draft_ms / static_cast<double>(drafted_depth), 0.05, 500.0);
                const double alpha = (st.draft_samples < 4) ? 0.35 : 0.15;
                if (st.draft_samples == 0) {
                    st.model.draft_ms = 0.5 * st.model.draft_ms + 0.5 * per_pass;
                } else {
                    st.model.draft_ms += alpha * (per_pass - st.model.draft_ms);
                }
                st.model.draft_ms = std::clamp(st.model.draft_ms, 0.05, 500.0);
                ++st.draft_samples;
            }
        }

        if (std::isfinite(verify_ms) && verify_ms > 0.0) {
            const int v = std::clamp(
                verified_drafts >= 0 ? verified_drafts : std::max(0, drafted_depth),
                0, kMaxVerifyDrafts);
            const double vd    = static_cast<double>(v);
            const double cliff = st.model.cliff_ms(v);
            if (st.verify_samples == 0) {
                const double pred = st.model.verify_ms(v);
                if (pred > 0.0 && verify_ms < 0.5 * pred) {
                    // Much faster GPU than GB10 prior: scale base, slope, and cliffs together.
                    const double scale = verify_ms / pred;
                    st.model.verify_base_ms    = std::max(0.2, st.model.verify_base_ms * scale);
                    st.model.verify_slope_ms   = std::max(0.02, st.model.verify_slope_ms * scale);
                    st.model.screened_cliff_ms = st.model.screened_cliff_ms * scale;
                    st.model.moe_m8_cliff_ms   = st.model.moe_m8_cliff_ms * scale;
                } else {
                    // Absorb level shift (e.g., long-context DSA scan cost) primarily into base V0.
                    st.model.verify_base_ms = std::max(
                        0.25 * verify_ms, verify_ms - cliff - st.model.verify_slope_ms * vd);
                }
                st.recent_v      = vd;
                st.flat_v_rounds = 0;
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
                    st.flat_v_rounds = 0;
                } else {
                    ++st.flat_v_rounds;
                }
                const double alpha    = (st.verify_samples < 8) ? 0.30 : 0.15;
                const double post_err = verify_ms - st.model.verify_ms(v);
                st.model.verify_base_ms =
                    std::clamp(st.model.verify_base_ms + alpha * post_err, 0.2, 5000.0);
                st.recent_v += alpha * (vd - st.recent_v);
            }
            ++st.verify_samples;
        }
    }

    // Lightweight periodic width probe (<0.3% throughput budget) to ensure `verify_slope_ms`
    // stays identifiable even when steady-state traffic runs at a constant depth (`dv == 0`).
    [[nodiscard]] int maybe_probe_depth(int batch_size, int ctx_bucket, int chosen_depth,
                                        int max_depth, bool allow_zero = false) noexcept {
        if (max_depth <= 0) return 0;
        const int cap   = std::clamp(max_depth, 1, kMaxDepth);
        const int min_d = (allow_zero || batch_size >= 8) ? 0 : 1;
        chosen_depth    = std::clamp(chosen_depth, min_d, cap);
        auto& st = buckets_[static_cast<std::size_t>(batch_bucket_index(batch_size))]
                           [static_cast<std::size_t>(ctx_bucket_index(ctx_bucket))];
        constexpr std::uint32_t kProbeInterval = 64u;
        if (st.flat_v_rounds < kProbeInterval) return chosen_depth;

        const int wider    = (chosen_depth + 1 <= cap) ? (chosen_depth + 1) : -1;
        const int narrower = (chosen_depth - 1 >= min_d) ? (chosen_depth - 1) : -1;
        const int cand =
            st.probe_wider ? (wider >= 0 ? wider : narrower) : (narrower >= 0 ? narrower : wider);
        if (cand < 0 || cand == chosen_depth) return chosen_depth;
        st.probe_wider   = (cand < chosen_depth);
        st.flat_v_rounds = 0;
        return cand;
    }

    // Optional built-in acceptance window for standalone / single-stream callers.
    void observe_acceptance(int accepted, int offered) noexcept {
        depth_policy_.observe(accepted, offered);
    }

    [[nodiscard]] double acceptance() const noexcept { return depth_policy_.acceptance(); }

    // Exact throughput-maximizing MTP depth using live EMA costs for `(batch_size, ctx_bucket)`
    // and explicit scalar acceptance probability `acceptance_p`. Evaluates d = 0 automatically
    // when `allow_zero` is true or `batch_size >= 8`.
    [[nodiscard]] int choose_depth(int batch_size, int ctx_bucket, double acceptance_p,
                                   int max_depth = kMaxDepth,
                                   bool allow_zero = false) const noexcept {
        const bool eval_zero = allow_zero || (batch_size >= 8);
        return optimal_mtp_depth(acceptance_p, cost(batch_size, ctx_bucket), max_depth, eval_zero);
    }

    // Overload taking a per-request DraftDepthPolicy: uses per-position acceptance a[0..4] and
    // honors hysteresis near break-even boundaries while reacting immediately to large batch or
    // context regime shifts.
    [[nodiscard]] int choose_depth(int batch_size, int ctx_bucket,
                                   const DraftDepthPolicy& req_policy, int max_depth = kMaxDepth,
                                   bool allow_zero = false) const noexcept {
        const bool eval_zero = allow_zero || (batch_size >= 8);
        return req_policy.choose_depth_hysteresis(cost(batch_size, ctx_bucket), max_depth,
                                                  eval_zero);
    }

    // Convenience overload using the SpecPolicy's own acceptance window.
    [[nodiscard]] int choose_depth(int batch_size, int ctx_bucket, int max_depth = kMaxDepth,
                                   bool allow_zero = false) const noexcept {
        return choose_depth(batch_size, ctx_bucket, depth_policy_, max_depth, allow_zero);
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
        // Post-PR#7 NVFP4 batch priors across 10 fine buckets {1,2,3,4,6,8,12,16,24,32} at 4K ctx.
        constexpr std::array<double, kBatchBuckets> kBaseB{
            11.2, 12.2, 13.1, 14.0, 16.0, 18.0, 22.0, 26.0, 34.0, 42.0};
        constexpr std::array<double, kBatchBuckets> kSlopeB{
            1.15, 1.65, 2.15, 2.60, 3.50, 4.40, 6.10, 7.80, 11.20, 14.50};
        constexpr std::array<double, kBatchBuckets> kDraftB{
            0.55, 0.65, 0.75, 0.85, 1.05, 1.25, 1.65, 2.00, 2.75, 3.50};
        constexpr std::array<double, kBatchBuckets> kCacheB{
            0.14, 0.15, 0.16, 0.17, 0.19, 0.20, 0.24, 0.28, 0.35, 0.42};
        // B=6 and B=8 cross the M <= 8 -> M > 8 MoE/NVFP4 cliff between d=0 (M<=8) and d=1 (M>=12).
        constexpr std::array<double, kBatchBuckets> kMoeM8CliffB{
            0.0, 0.0, 0.0, 0.0, 1.4, 2.2, 0.0, 0.0, 0.0, 0.0};

        // Incremental DSA sparse-indexer + KV scan cost priors by context bucket
        // (<=8K, <=32K, <=64K, <=128K, <=256K, >256K). Refined online by observe_timing().
        constexpr std::array<double, kCtxBuckets> kCtxBaseAdd{0.0, 2.5, 6.0, 12.5, 25.0, 50.0};
        constexpr std::array<double, kCtxBuckets> kCtxSlopeAdd{0.0, 0.15, 0.30, 0.55, 1.00, 1.90};
        constexpr std::array<double, kCtxBuckets> kCtxDraftAdd{0.0, 0.15, 0.35, 0.70, 1.40, 2.80};

        const auto bi = static_cast<std::size_t>(std::clamp(b_idx, 0, kBatchBuckets - 1));
        const auto ci = static_cast<std::size_t>(std::clamp(c_idx, 0, kCtxBuckets - 1));
        return StepCostModel{
            .verify_base_ms      = kBaseB[bi] + kCtxBaseAdd[ci],
            .verify_slope_ms     = kSlopeB[bi] + kCtxSlopeAdd[ci],
            .draft_ms            = kDraftB[bi] + kCtxDraftAdd[ci],
            .cache_only_draft_ms = kCacheB[bi],
            .batch_size          = batch_bucket_size(static_cast<int>(bi)),
            .screened_head_max_t = kDefaultScreenedHeadMaxT,
            .screened_cliff_ms   = kDefaultScreenedCliffMs,
            .moe_m8_cliff_ms     = kMoeM8CliffB[bi],
        };
    }

    struct BucketState {
        StepCostModel model{};
        double recent_v                  = 0.0;
        std::uint64_t verify_samples     = 0;
        std::uint64_t draft_samples      = 0;
        std::uint64_t cache_only_samples = 0;
        std::uint32_t flat_v_rounds      = 0;
        bool probe_wider                 = false;
    };

    std::array<std::array<BucketState, kCtxBuckets>, kBatchBuckets> buckets_{};
    DraftDepthPolicy depth_policy_{2, kMaxDepth};
};

}  // namespace chonkengine::engine
