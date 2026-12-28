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

// Calibrated post-E2M3 Dual-Spark GB10 single-user defaults at 4K context (ms).
inline constexpr int kMaxMtpDepth               = 5;
inline constexpr int kMaxVerifyDrafts           = 7;  // verify width <= 8 (anchor + 7 drafts)
inline constexpr double kDefaultVerifyBaseMs    = 9.75;
inline constexpr double kDefaultVerifySlopeMs   = 0.90;
inline constexpr double kDefaultDraftMs         = 0.50;  // per MTP pass; pass 0 also refreshes KV
inline constexpr double kDefaultCacheOnlyMs     = 0.20;  // CUDA-graphed batched d=0 cache-only pass
inline constexpr double kFillerMoeSavingsFrac   = 0.20;  // measured fraction of verify slope saved per masked MoE filler row
inline constexpr int kDefaultScreenedHeadMaxT   = 32;    // Wave D1 screened Q6Split supports T <= 32
inline constexpr double kDefaultScreenedCliffMs = 0.61;  // extra ms when M > screened_head_max_t

// Default single-user verify times in ms for 0..7 drafts (width 1..8), derived from the calibrated
// post-E2M3 linear cost model (V0 = 9.75 ms, slope = 0.90 ms/draft).
inline constexpr std::array<double, 8> kVerifyMs{
    9.75, 10.65, 11.55, 12.45, 13.35, 14.25, 15.15, 16.05};
inline constexpr double kDraftMs = kDefaultDraftMs;

struct StepCostModel {
    double verify_base_ms      = kDefaultVerifyBaseMs;
    double verify_slope_ms     = kDefaultVerifySlopeMs;
    double draft_ms            = kDefaultDraftMs;
    double draft_overhead_ms   = 0.0;  // extra Pass-0 fixed overhead above per-pass draft_ms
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

    // Estimated verify time when filler-row expert masking skips MoE on unused draft rows.
    [[nodiscard]] constexpr double verify_ms_with_active_drafts(int verified,
                                                                int active_draft_rows,
                                                                int batch_slots) const noexcept {
        if (verified <= 0 || batch_slots <= 1) return verify_ms(verified);
        const int max_rows = batch_slots * verified;
        const double frac_active =
            std::clamp(static_cast<double>(active_draft_rows) / static_cast<double>(max_rows),
                       0.0, 1.0);
        const double slope_scale =
            (1.0 - kFillerMoeSavingsFrac) + kFillerMoeSavingsFrac * frac_active;
        return verify_base_ms + cliff_ms(verified) +
               verify_slope_ms * static_cast<double>(verified) * slope_scale;
    }

    [[nodiscard]] constexpr double draft_total_ms(int next_drafts) const noexcept {
        // next_drafts <= 0 runs one CUDA-graphed cache-only KV refresh pass.
        if (next_drafts <= 0) return cache_only_draft_ms;
        return draft_overhead_ms + draft_ms * static_cast<double>(next_drafts);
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
    [[nodiscard]] int skipped_rounds() const noexcept { return skipped_rounds_; }
    void note_skipped_round() noexcept {
        if (skipped_rounds_ < 10000) ++skipped_rounds_;
    }

    // Pooled conditional acceptance rate using an explicit prior mean and pseudo-count weight.
    [[nodiscard]] double acceptance_with_prior(double prior_p,
                                               double prior_weight = 4.0) const noexcept {
        const double p0 = std::clamp(prior_p, 0.0, 1.0);
        const double w0 = std::max(0.0, prior_weight);
        double hits = p0 * w0, trials = w0;
        for (int i = 0; i < count_; ++i) {
            hits += window_[static_cast<std::size_t>(i)].accepted;
            trials += std::min(window_[static_cast<std::size_t>(i)].accepted + 1,
                               window_[static_cast<std::size_t>(i)].offered);
        }
        return trials > 0.0 ? (hits / trials) : p0;
    }

    // Pooled conditional acceptance rate across all observed positions in the sliding window.
    [[nodiscard]] double acceptance() const noexcept {
        // Four prior trials at the typical rate keep the first rounds from swinging it.
        return acceptance_with_prior(0.6, 4.0);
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

    [[nodiscard]] std::array<double, kMaxDepth> per_position_acceptance_with_prior(
        double prior_p, double prior_weight = 4.0) const noexcept {
        const double p_pool = acceptance_with_prior(prior_p, prior_weight);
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

    [[nodiscard]] std::array<double, kMaxDepth> per_position_acceptance() const noexcept {
        return per_position_acceptance_with_prior(0.6, 4.0);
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
        skipped_rounds_                          = 0;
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
    int count_          = 0;
    int since_change_   = 0;
    int skipped_rounds_ = 0;
};

struct BatchSlotSpecInput {
    const DraftDepthPolicy* policy = nullptr;  // per-request acceptance tracker (null => no drafting)
    int max_depth                  = 0;        // per-slot hard cap (remaining room, sched cap, etc.)
    bool eligible                  = true;     // false => always contributes 1.0 tok, 0 drafts
    int prev_depth                 = -1;       // previous cached draft depth for anti-thrash hysteresis
};

struct BatchDepthPlan {
    static constexpr int kMaxSlots = 32;
    int batch_depth                = 0;
    std::array<int, kMaxSlots> slot_depths{};
    double expected_tokens         = 0.0;
    double expected_ms             = 0.0;
    double expected_tps            = 0.0;
    bool probed                    = false;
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

    if (match_len >= 0) {
        if (ready > 0) {
            const int min_match = sampled ? 8 : 6;
            if (match_len < min_match && lookup_p < 0.90) return {};
        } else {
            const int min_cold_match = sampled ? 5 : 3;
            if (match_len < min_cold_match && lookup_p < 0.85) return {};
        }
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
// non-divergent from `mtp_ready`, or (when live `cost` and `mtp_p` are supplied) EV-negative
// against staying on the linear 1-graph cond path.
[[nodiscard]] inline int choose_lookup_graft(
    int batch_size, float temperature, int match_len, double lookup_p,
    std::span<const std::int32_t> sam_proposal, std::span<const std::int32_t> mtp_ready,
    int max_valid_drafts, bool constrained = false,
    const LookupGraftPolicy& policy = LookupGraftPolicy{},
    const StepCostModel* cost = nullptr, double mtp_p = -1.0) noexcept {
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
    int div_idx      = -1;
    for (int i = 0; i < shared; ++i) {
        if (sam_proposal[static_cast<std::size_t>(i)] != mtp_ready[static_cast<std::size_t>(i)]) {
            div_idx = i;
            break;
        }
    }
    if (div_idx < 0 && cap > shared) {
        div_idx = shared;
    }
    if (div_idx < 0) return 0;

    // Optional live StepCostModel EV gate: ensure expected extra accepted tokens from the
    // divergent SAM branch strictly clear the extra verify width + tree-graph overhead.
    if (cost != nullptr && std::isfinite(mtp_p) && mtp_p >= 0.0) {
        const double mp      = std::clamp(mtp_p, 0.0, 1.0);
        const double lp      = std::clamp(lookup_p, 0.0, 1.0);
        const int mtp_len    = static_cast<int>(mtp_ready.size());
        const double base_tk = expected_tokens(mp, mtp_len);
        const double base_ms = std::max(0.1, cost->round_ms(mtp_len, mtp_len));
        const double base_tps = base_tk / base_ms;

        // Probability we reach `div_idx` along the MTP spine and need the SAM sibling branch.
        double p_reach_div = 1.0;
        for (int i = 0; i < div_idx; ++i) p_reach_div *= mp;
        if (div_idx < mtp_len) p_reach_div *= (1.0 - mp);

        // Pick the graft length (div_idx + 1 .. cap) maximizing net throughput surplus.
        constexpr double kTreeVerifyOverheadMs = 0.35;
        int best_g         = 0;
        double best_surplus = 0.0;
        double sam_tail_ev  = 0.0;
        double sam_pow      = 1.0;
        for (int g = div_idx + 1; g <= cap; ++g) {
            sam_pow *= lp;
            sam_tail_ev += sam_pow;
            const int extra_nodes = g - div_idx;
            const int new_drafts  = std::min(kMaxVerifyDrafts, mtp_len + extra_nodes);
            const double extra_ms =
                std::max(0.0, cost->verify_ms(new_drafts) - cost->verify_ms(mtp_len)) +
                kTreeVerifyOverheadMs;
            const double ev_gain = p_reach_div * sam_tail_ev;
            const double surplus = ev_gain - base_tps * extra_ms;
            if (surplus > best_surplus + 1e-9) {
                best_surplus = surplus;
                best_g       = g;
            }
        }
        return best_g;
    }
    return cap;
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
    // `(batch_size, ctx_bucket)` from measured step durations. `active_verified_drafts` (>= 0)
    // records the exact sum of non-filler verified draft rows so uneven/pruned batches and
    // underfilled buckets (B=5 in bucket 6, B=7 in bucket 8) feed unbiased effective load `vd`.
    // When `l2_cold_after_prefill` is true (first decode step right after a prefill slice), skips
    // the verify timing EMA update so the transient L2 refill spike never biases SpecPolicy.
    void observe_timing(int batch_size, int ctx_bucket, double verify_ms, double draft_ms,
                        int drafted_depth, int verified_drafts = -1,
                        int active_verified_drafts = -1,
                        bool l2_cold_after_prefill = false) noexcept {
        const int b_idx    = batch_bucket_index(batch_size);
        const int bucket_b = batch_bucket_size(b_idx);
        auto& st           = buckets_[static_cast<std::size_t>(b_idx)]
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
                const double dd      = static_cast<double>(drafted_depth);
                const double clamped = std::clamp(draft_ms, 0.05, 500.0 * dd);
                const double alpha   = (st.draft_samples < 4) ? 0.35 : 0.15;
                if (st.draft_samples == 0) {
                    const double per_pass = std::clamp(clamped / dd, 0.05, 500.0);
                    st.model.draft_ms = 0.5 * st.model.draft_ms + 0.5 * per_pass;
                    st.recent_d       = dd;
                } else {
                    const double diff_d = dd - st.recent_d;
                    if (std::abs(diff_d) >= 0.5) {
                        // Separate Pass-0 fixed overhead vs extra-pass cost when multiple depths
                        // are observed, preserving draft_overhead_ms == 0 on proportional timings.
                        const double pred = st.model.draft_total_ms(drafted_depth);
                        const double err  = clamped - pred;
                        constexpr double kDraftSlopeLr = 0.18;
                        st.model.draft_ms = std::clamp(
                            st.model.draft_ms +
                                kDraftSlopeLr * err * diff_d / (diff_d * diff_d + 0.5),
                            0.05, 500.0);
                        const double post_err = clamped - st.model.draft_total_ms(drafted_depth);
                        st.model.draft_overhead_ms = std::clamp(
                            st.model.draft_overhead_ms + alpha * post_err, 0.0, 50.0);
                    } else {
                        const double eff_per =
                            std::clamp((clamped - st.model.draft_overhead_ms) / dd, 0.05, 500.0);
                        st.model.draft_ms += alpha * (eff_per - st.model.draft_ms);
                    }
                    st.recent_d += alpha * (dd - st.recent_d);
                }
                st.model.draft_ms = std::clamp(st.model.draft_ms, 0.05, 500.0);
                ++st.draft_samples;
            }
        }

        if (!l2_cold_after_prefill && std::isfinite(verify_ms) && verify_ms > 0.0) {
            const int v = std::clamp(
                verified_drafts >= 0 ? verified_drafts : std::max(0, drafted_depth),
                0, kMaxVerifyDrafts);
            const int live_b = std::max(batch_size, 1);
            const int act_rows = (v <= 0)
                                     ? 0
                                     : ((active_verified_drafts >= 0) ? active_verified_drafts
                                                                      : (live_b * v));
            const double frac_active =
                (v <= 0 || bucket_b <= 1)
                    ? 1.0
                    : std::clamp(static_cast<double>(act_rows) / static_cast<double>(bucket_b * v),
                                 0.0, 1.0);
            const double live_frac_active =
                (v <= 0 || live_b <= 1)
                    ? 1.0
                    : std::clamp(static_cast<double>(act_rows) / static_cast<double>(live_b * v),
                                 0.0, 1.0);
            const double s_frac =
                (v <= 0 || bucket_b <= 1)
                    ? 1.0
                    : ((1.0 - kFillerMoeSavingsFrac) + kFillerMoeSavingsFrac * frac_active);
            const double vd    = static_cast<double>(v) * s_frac;
            const double cliff = st.model.cliff_ms(v);

            // Direct per-width EMA (immune to non-linear cliffs such as B=2 M=4->M=6 or B=4 M=4->M=8).
            // Only update full-width v>0 slots when >=75% of the live batch's draft rows are active
            // so heavily pruned steps never extrapolate inflated costs into width_verify_ms, while
            // non-power-of-two batches (e.g. B=17 in bucket 24) still refresh normally.
            if (v == 0 || live_frac_active >= 0.75) {
                const double base_ref =
                    (st.width_samples[0] > 0u) ? st.width_verify_ms[0] : st.model.verify_base_ms;
                double full_v_ms = verify_ms;
                if (v > 0 && s_frac < 0.999 && verify_ms > base_ref) {
                    full_v_ms = std::clamp(
                        base_ref + (verify_ms - base_ref) / std::max(s_frac, 0.25),
                        verify_ms, 2.0 * verify_ms);
                }
                const auto vu = static_cast<std::size_t>(v);
                if (st.width_samples[vu] == 0u) {
                    st.width_verify_ms[vu] = full_v_ms;
                } else {
                    const double wa = (st.width_samples[vu] < 4u) ? 0.35 : 0.15;
                    st.width_verify_ms[vu] += wa * (full_v_ms - st.width_verify_ms[vu]);
                }
                ++st.width_samples[vu];
            }

            const double default_base =
                default_cost_for_indices(b_idx, ctx_bucket_index(ctx_bucket)).verify_base_ms;
            const auto pred_v = [&]() {
                return st.model.verify_base_ms + st.model.verify_slope_ms * vd + cliff;
            };
            if (st.verify_samples == 0) {
                const double pred = pred_v();
                if (pred > 0.0 && verify_ms < pred) {
                    // Faster GPU or post-optimization regime: scale base, slope, and cliffs
                    // proportionally so an oversized prior slope never crushes verify_base_ms.
                    const double scale = verify_ms / pred;
                    st.model.verify_base_ms    = std::max(0.2, st.model.verify_base_ms * scale);
                    st.model.verify_slope_ms   = std::max(0.02, st.model.verify_slope_ms * scale);
                    st.model.screened_cliff_ms = st.model.screened_cliff_ms * scale;
                    st.model.moe_m8_cliff_ms   = st.model.moe_m8_cliff_ms * scale;
                } else {
                    // Slower regime (e.g., long-context DSA scan): absorb excess into base V0.
                    st.model.verify_base_ms = std::max(
                        0.25 * verify_ms, verify_ms - cliff - st.model.verify_slope_ms * vd);
                }
                st.recent_v      = vd;
                st.flat_v_rounds = 0;
            } else {
                const double pred = pred_v();
                const double err  = verify_ms - pred;
                const double dv   = vd - st.recent_v;
                if (std::abs(dv) >= 0.15) {
                    // Normalized LMS slope identification when observed effective load varies.
                    constexpr double kSlopeLr = 0.12;
                    const double min_slope    = std::max(0.02, 0.01 * st.model.verify_base_ms);
                    const double max_slope    = std::max(min_slope, st.model.verify_base_ms);
                    st.model.verify_slope_ms = std::clamp(
                        st.model.verify_slope_ms + kSlopeLr * err * dv / (dv * dv + 0.35),
                        min_slope, max_slope);
                    st.flat_v_rounds = 0;
                    st.has_slope_obs = true;
                } else {
                    ++st.flat_v_rounds;
                }
                const double alpha    = (st.verify_samples < 8) ? 0.30 : 0.15;
                const double post_err = verify_ms - pred_v();
                st.model.verify_base_ms =
                    std::clamp(st.model.verify_base_ms + alpha * post_err, 0.2, 5000.0);
                // Prevent steep cross-cliff slopes (e.g., B=2 M=4->M=6) from extrapolating
                // verify_base_ms unrealistically low when v=0 hasn't been measured, and lock to
                // the direct v=0 EMA for batched buckets where d=0 is a real operating mode.
                if (batch_size >= 2 && st.width_samples[0] > 0u) {
                    st.model.verify_base_ms = st.width_verify_ms[0];
                } else if (batch_size >= 2 && verify_ms >= 0.5 * default_base) {
                    st.model.verify_base_ms =
                        std::max(st.model.verify_base_ms, 0.85 * default_base);
                }
                st.recent_v += alpha * (vd - st.recent_v);
            }
            ++st.verify_samples;
        }
    }

    // Lightweight periodic width probe to ensure verify costs stay identifiable even when
    // steady-state traffic runs at a constant depth. When trapped at d=0, probes d=1 after 16
    // rounds; once both d and its neighbor are directly observed, stretches maintenance to 128
    // rounds; at B=2/3 prefers probing >=1 widths instead of dropping to d=0.
    [[nodiscard]] int maybe_probe_depth(int batch_size, int ctx_bucket, int chosen_depth,
                                        int max_depth, bool allow_zero = false) noexcept {
        if (max_depth <= 0) return 0;
        const int cap   = std::clamp(max_depth, 1, kMaxDepth);
        const int min_d = (allow_zero || batch_size >= 2) ? 0 : 1;
        chosen_depth    = std::clamp(chosen_depth, min_d, cap);
        auto& st = buckets_[static_cast<std::size_t>(batch_bucket_index(batch_size))]
                           [static_cast<std::size_t>(ctx_bucket_index(ctx_bucket))];
        const std::uint32_t probe_interval =
            (chosen_depth == 0)
                ? 16u
                : (!st.has_slope_obs ? (batch_size <= 1 ? 32u : 16u)
                                     : ((st.width_samples[0] > 0u && st.width_samples[1] > 0u)
                                            ? 128u
                                            : 64u));
        const bool d0_due = (chosen_depth == 0 && st.d0_rounds >= 16u);
        if (!d0_due && st.flat_v_rounds < probe_interval) return chosen_depth;

        const int wider = (chosen_depth + 1 <= cap) ? (chosen_depth + 1) : -1;
        // At small batches (B <= 3 with cap >= 2), probing d=0 incurs a large throughput dip;
        // prefer probing adjacent active widths >= 1 when available.
        const int probe_min_d = (batch_size >= 2 && batch_size <= 3 && cap >= 2) ? 1 : min_d;
        const int narrower = (chosen_depth - 1 >= probe_min_d) ? (chosen_depth - 1) : -1;
        const int cand =
            st.probe_wider ? (wider >= 0 ? wider : narrower) : (narrower >= 0 ? narrower : wider);
        if (cand < 0 || cand == chosen_depth) return chosen_depth;
        st.probe_wider   = (cand < chosen_depth);
        st.flat_v_rounds = 0;
        if (chosen_depth == 0) st.d0_rounds = 0;
        return cand;
    }

    // Optional built-in acceptance window for standalone / single-stream callers.
    void observe_acceptance(int accepted, int offered) noexcept {
        depth_policy_.observe(accepted, offered);
    }

    [[nodiscard]] double acceptance() const noexcept { return depth_policy_.acceptance(); }

    // Exact throughput-maximizing MTP depth using live EMA costs for `(batch_size, ctx_bucket)`
    // and explicit scalar acceptance probability `acceptance_p`. Evaluates d = 0 automatically
    // when `allow_zero` is true or `batch_size >= 2`.
    [[nodiscard]] int choose_depth(int batch_size, int ctx_bucket, double acceptance_p,
                                   int max_depth = kMaxDepth,
                                   bool allow_zero = false) const noexcept {
        const bool eval_zero = allow_zero || (batch_size >= 2);
        return optimal_mtp_depth(acceptance_p, cost(batch_size, ctx_bucket), max_depth, eval_zero);
    }

    // Overload taking a per-request DraftDepthPolicy: uses per-position acceptance a[0..4] and
    // honors hysteresis near break-even boundaries while reacting immediately to large batch or
    // context regime shifts.
    [[nodiscard]] int choose_depth(int batch_size, int ctx_bucket,
                                   const DraftDepthPolicy& req_policy, int max_depth = kMaxDepth,
                                   bool allow_zero = false) const noexcept {
        const bool eval_zero = allow_zero || (batch_size >= 2);
        return req_policy.choose_depth_hysteresis(cost(batch_size, ctx_bucket), max_depth,
                                                  eval_zero);
    }

    // Convenience overload using the SpecPolicy's own acceptance window.
    [[nodiscard]] int choose_depth(int batch_size, int ctx_bucket, int max_depth = kMaxDepth,
                                   bool allow_zero = false) const noexcept {
        return choose_depth(batch_size, ctx_bucket, depth_policy_, max_depth, allow_zero);
    }

    // Joint batch speculation planner for B >= 1:
    //   - Evaluates d = 0..max_batch_depth jointly across ALL slots maximizing
    //     `sum_b E[committed_b(d_b)] / T_round(B, d, active_draft_rows, ctx)`.
    //   - Shrinks fresh slots (rounds_observed() < 4) toward settled batch peers (blended with a
    //     neutral 0.48 batch prior) so one fresh request's 0.60 prior never overrides settled peers.
    //   - When `allow_uneven` is true (paired with filler-row expert masking), allows individual
    //     settled low-acceptance slots to drop to a smaller depth (including d_b = 0) when their
    //     marginal MoE row cost exceeds their expected tokens, with periodic 24-step re-probing.
    [[nodiscard]] BatchDepthPlan choose_batch_plan(int batch_size, int ctx_bucket,
                                                   const BatchSlotSpecInput* slots, int num_slots,
                                                   int max_batch_depth = kMaxDepth,
                                                   bool allow_probe = false,
                                                   bool allow_uneven = true) noexcept {
        BatchDepthPlan best{};
        const int B = std::clamp(num_slots, 0, BatchDepthPlan::kMaxSlots);
        if (B <= 0 || slots == nullptr) return best;

        const int eff_b    = std::max(batch_size, B);
        const int b_idx    = batch_bucket_index(eff_b);
        const int bucket_b = batch_bucket_size(b_idx);
        auto& st           = buckets_[static_cast<std::size_t>(b_idx)]
                                     [static_cast<std::size_t>(ctx_bucket_index(ctx_bucket))];
        const auto& c      = st.model;
        int cap            = std::clamp(max_batch_depth, 0, kMaxDepth);
        int max_slot_cap   = 0;
        double settled_sum = 0.0;
        int settled_cnt    = 0;
        for (int b = 0; b < B; ++b) {
            if (!slots[b].eligible || slots[b].policy == nullptr) continue;
            const int sc = std::clamp(slots[b].max_depth, 0, cap);
            max_slot_cap = std::max(max_slot_cap, sc);
            if (slots[b].policy->rounds_observed() >= 4) {
                settled_sum += slots[b].policy->acceptance_with_prior(0.45, 2.0);
                ++settled_cnt;
            }
        }
        cap = std::min(cap, max_slot_cap);

        constexpr double kBatchNeutralPrior = 0.48;
        const double batch_prior =
            (B == 1) ? 0.60
                     : ((settled_cnt > 0)
                            ? ((settled_sum + 2.0 * kBatchNeutralPrior) /
                               (static_cast<double>(settled_cnt) + 2.0))
                            : kBatchNeutralPrior);

        std::array<std::array<double, kMaxDepth>, BatchDepthPlan::kMaxSlots> pos_acc{};
        std::array<int, BatchDepthPlan::kMaxSlots> slot_cap{};
        std::array<bool, BatchDepthPlan::kMaxSlots> slot_settled{};
        std::array<bool, BatchDepthPlan::kMaxSlots> slot_reprobe{};
        std::array<int, BatchDepthPlan::kMaxSlots> slot_prev_d{};
        constexpr int kPerSlotReprobeInterval = 24;
        for (int b = 0; b < B; ++b) {
            const auto u   = static_cast<std::size_t>(b);
            slot_prev_d[u] = slots[b].prev_depth;
            if (!slots[b].eligible || slots[b].policy == nullptr) {
                slot_cap[u] = 0;
                continue;
            }
            slot_cap[u]        = std::clamp(slots[b].max_depth, 0, cap);
            slot_settled[u]    = (slots[b].policy->rounds_observed() >= 6);
            slot_reprobe[u]    = (slots[b].policy->skipped_rounds() >= kPerSlotReprobeInterval);
            const double prior = (B == 1) ? 0.60 : batch_prior;
            const double w0    = (B == 1) ? 4.0 : 3.0;
            pos_acc[u]         = slots[b].policy->per_position_acceptance_with_prior(prior, w0);
        }

        auto eval_plan = [&](int D, bool prune_weak) -> BatchDepthPlan {
            BatchDepthPlan p{};
            p.batch_depth = D;
            int active_rows = 0;
            double total_tok = 0.0;
            for (int b = 0; b < B; ++b) {
                const auto u = static_cast<std::size_t>(b);
                const int d  = std::min(D, slot_cap[u]);
                p.slot_depths[u] = d;
                active_rows += d;
                total_tok += (d > 0) ? expected_tokens_per_pos(pos_acc[u], d) : 1.0;
            }

            const auto calc_ms = [&](int act_r) {
                // Direct per-width EMA lookup when available (zero linear-extrapolation error
                // across non-linear M=4->M=6 or M=4->M=8 cliffs), with filler-row scaling.
                const double v0_ms =
                    (st.width_samples[0] > 0u) ? st.width_verify_ms[0] : c.verify_base_ms;
                double v_ms = v0_ms;
                if (D > 0) {
                    const auto du = static_cast<std::size_t>(std::min(D, kMaxVerifyDrafts));
                    double v_full =
                        (st.width_samples[du] > 0u) ? st.width_verify_ms[du] : c.verify_ms(D);
                    // Enforce non-decreasing latency across observed narrower widths.
                    for (int w = 0; w < D && w <= kMaxVerifyDrafts; ++w) {
                        const auto wu = static_cast<std::size_t>(w);
                        if (st.width_samples[wu] > 0u) {
                            v_full = std::max(v_full, st.width_verify_ms[wu]);
                        }
                    }
                    const double delta = std::max(0.0, v_full - v0_ms);
                    const double frac =
                        (bucket_b > 1)
                            ? std::clamp(static_cast<double>(act_r) /
                                             static_cast<double>(bucket_b * D),
                                         0.0, 1.0)
                            : 1.0;
                    const double scale =
                        (1.0 - kFillerMoeSavingsFrac) + kFillerMoeSavingsFrac * frac;
                    v_ms = v0_ms + delta * scale;
                }
                return v_ms + c.draft_total_ms(D);
            };
            double cur_ms   = calc_ms(active_rows);
            double cur_rate = (cur_ms > 0.0) ? (total_tok / cur_ms) : 0.0;

            if (prune_weak && allow_uneven && D >= 1 && B >= 2) {
                // Greedy coordinate pruning: drop a settled slot's depth by 1 whenever the saved
                // filler-row MoE/fold time improves joint batch tokens/ms, keeping at least one
                // slot at width D, honoring periodic 24-step re-probing, and applying a 1.5%
                // anti-thrash hysteresis band when dropping below a slot's cached prev_depth.
                bool improved = true;
                while (improved) {
                    improved      = false;
                    int at_full_d = 0;
                    for (int b = 0; b < B; ++b) {
                        if (p.slot_depths[static_cast<std::size_t>(b)] == D) ++at_full_d;
                    }
                    int best_drop_b      = -1;
                    double best_drop_rat = 1.0 + 1e-6;
                    for (int b = 0; b < B; ++b) {
                        const auto u = static_cast<std::size_t>(b);
                        const int d  = p.slot_depths[u];
                        if (d <= 0 || !slot_settled[u]) continue;
                        if (d == 1 && slot_reprobe[u]) continue;  // periodic re-probe
                        if (d == D && at_full_d <= 1) continue;   // preserve batch width D
                        const double tok_before = expected_tokens_per_pos(pos_acc[u], d);
                        const double tok_after  = expected_tokens_per_pos(pos_acc[u], d - 1);
                        const double cand_tok   = total_tok - tok_before + tok_after;
                        const double cand_ms    = calc_ms(active_rows - 1);
                        const double cand_r     = (cand_ms > 0.0) ? (cand_tok / cand_ms) : 0.0;
                        // Scale anti-thrash hysteresis to the achievable per-slot marginal savings
                        // (capped at 1.5%) so truly dead slots still re-prune cleanly after re-probe.
                        const double hyst =
                            std::min(0.015, 0.25 * (kFillerMoeSavingsFrac /
                                                    static_cast<double>(std::max(bucket_b, 1))) *
                                                0.25);
                        const double min_gain = (slot_prev_d[u] >= d) ? (1.0 + hyst) : (1.0 + 1e-6);
                        const double ratio      = (cur_rate > 0.0) ? (cand_r / cur_rate) : 0.0;
                        if (ratio >= min_gain && ratio > best_drop_rat) {
                            best_drop_rat = ratio;
                            best_drop_b   = b;
                        }
                    }
                    if (best_drop_b >= 0) {
                        const auto u = static_cast<std::size_t>(best_drop_b);
                        const int d  = p.slot_depths[u];
                        total_tok += expected_tokens_per_pos(pos_acc[u], d - 1) -
                                     expected_tokens_per_pos(pos_acc[u], d);
                        p.slot_depths[u] = d - 1;
                        --active_rows;
                        cur_ms   = calc_ms(active_rows);
                        cur_rate = (cur_ms > 0.0) ? (total_tok / cur_ms) : 0.0;
                        improved = true;
                    }
                }
            }

            p.expected_tokens = total_tok;
            p.expected_ms     = cur_ms;
            p.expected_tps    = cur_rate * 1000.0;
            return p;
        };

        const int start_d = (eff_b >= 2) ? 0 : 1;
        best              = eval_plan(std::min(start_d, cap), /*prune_weak=*/true);
        double best_rate  = (best.expected_ms > 0.0) ? (best.expected_tokens / best.expected_ms) : 0.0;
        BatchDepthPlan prev_plan{};
        bool have_prev_plan = false;
        if (st.last_batch_depth >= start_d && st.last_batch_depth <= cap) {
            prev_plan      = eval_plan(st.last_batch_depth, /*prune_weak=*/true);
            have_prev_plan = true;
        }
        for (int D = start_d + 1; D <= cap; ++D) {
            BatchDepthPlan cand = eval_plan(D, /*prune_weak=*/true);
            const double rate =
                (cand.expected_ms > 0.0) ? (cand.expected_tokens / cand.expected_ms) : 0.0;
            if (rate > best_rate * (1.0 + 1e-9)) {
                best      = cand;
                best_rate = rate;
            }
        }
        if (have_prev_plan && best.batch_depth != prev_plan.batch_depth) {
            const double prev_rate =
                (prev_plan.expected_ms > 0.0) ? (prev_plan.expected_tokens / prev_plan.expected_ms) : 0.0;
            const double margin = (st.rounds_at_depth < 4u) ? 1.03 : 1.015;
            if (best_rate <= prev_rate * margin) {
                best = prev_plan;
            }
        }

        if (allow_probe && cap > 0) {
            const int probed_d = maybe_probe_depth(eff_b, ctx_bucket, best.batch_depth, cap,
                                                   /*allow_zero=*/eff_b >= 2);
            if (probed_d != best.batch_depth) {
                // Probe without pruning so all eligible slots refresh acceptance and slope LMS.
                best        = eval_plan(probed_d, /*prune_weak=*/false);
                best.probed = true;
            }
        }
        if (!best.probed) {
            if (best.batch_depth == 0) {
                if (st.d0_rounds < 10000u) ++st.d0_rounds;
            } else {
                st.d0_rounds = 0;
            }
            if (best.batch_depth == st.last_batch_depth) {
                if (st.rounds_at_depth < 10000u) ++st.rounds_at_depth;
            } else {
                st.last_batch_depth = best.batch_depth;
                st.rounds_at_depth  = 1u;
            }
        }
        return best;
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
        // Calibrated post-E2M3 Dual-Spark GB10 priors (Blood E2M3 decode + fused 1-graph +
        // anchor0-in-place + SmallTokens batched MTP head) across 10 buckets at 4K ctx.
        constexpr std::array<double, kBatchBuckets> kBaseB{
            9.75, 10.60, 11.80, 13.40, 16.00, 18.20, 21.50, 25.50, 33.50, 41.50};
        constexpr std::array<double, kBatchBuckets> kSlopeB{
            0.90, 1.35, 1.95, 2.85, 3.20, 4.30, 6.00, 8.00, 11.20, 14.20};
        constexpr std::array<double, kBatchBuckets> kDraftB{
            0.50, 0.55, 0.62, 0.68, 0.78, 0.87, 1.10, 1.40, 1.95, 2.55};
        constexpr std::array<double, kBatchBuckets> kCacheB{
            0.14, 0.15, 0.16, 0.17, 0.19, 0.20, 0.24, 0.28, 0.35, 0.42};
        constexpr std::array<double, kBatchBuckets> kMoeM8CliffB{
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

        // Incremental DSA sparse-indexer + KV scan cost priors by context bucket
        // (<=8K, <=32K, <=64K, <=128K, <=256K, >256K). Measured +1.35ms @ 215K with multi-Q DSA.
        constexpr std::array<double, kCtxBuckets> kCtxBaseAdd{0.0, 0.35, 0.70, 1.20, 2.00, 4.50};
        constexpr std::array<double, kCtxBuckets> kCtxSlopeAdd{0.0, 0.02, 0.04, 0.06, 0.08, 0.15};
        constexpr std::array<double, kCtxBuckets> kCtxDraftAdd{0.0, 0.01, 0.02, 0.04, 0.06, 0.12};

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
        static constexpr int kWidthSlots = kMaxVerifyDrafts + 1;
        StepCostModel model{};
        std::array<double, kWidthSlots> width_verify_ms{};
        std::array<std::uint32_t, kWidthSlots> width_samples{};
        double recent_v                  = 0.0;
        double recent_d                  = 0.0;
        std::uint64_t verify_samples     = 0;
        std::uint64_t draft_samples      = 0;
        std::uint64_t cache_only_samples = 0;
        std::uint32_t flat_v_rounds      = 0;
        std::uint32_t d0_rounds          = 0;
        bool has_slope_obs               = false;
        bool probe_wider                 = false;
        int last_batch_depth             = -1;
        std::uint32_t rounds_at_depth    = 0;
    };

    std::array<std::array<BucketState, kCtxBuckets>, kBatchBuckets> buckets_{};
    DraftDepthPolicy depth_policy_{2, kMaxDepth};
};

}  // namespace chonkengine::engine
