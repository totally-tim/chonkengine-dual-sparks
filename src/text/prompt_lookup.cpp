// Modified for chonkengine from cinference:src/models/qwen3_5/program/speculative/prompt_lookup.cpp @ 383e5db. See NOTICE.
#include "text/prompt_lookup.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <future>

namespace chonkengine::text {
namespace {

// Per observed round, older evidence decays so the estimate follows the output's current mode
// (free reasoning text vs. copied code). On a complete 0-hit miss, hits decay faster so mode
// switches (leaving a copied block or hitting a rename mismatch) yield promptly back to MTP.
constexpr double kDecay           = 0.9;
constexpr double kZeroHitDecay    = 0.6;
constexpr double kMinimum         = 0.01;
constexpr double kMaximum         = 0.98;
constexpr std::size_t kMatchLimit = 128;

// Active tail SAM hysteresis cap before sealing a shard (256K + 32K slack).
constexpr std::size_t kSamSoftCap = PromptLookup::kShardStride;  // 262,144
constexpr std::size_t kSamHardCap = kSamSoftCap + 32768;         // 294,912

// Length-aware cold prior probability: short accidental n-gram hits (2..5 tokens) stay conservative
// while verbatim code/text suffixes (>= 6 greedy, >= 8 sampled, >= 16 long copy) start calibrated.
double length_prior_rate(std::size_t match_len) noexcept {
    switch (match_len) {
    case 0:
    case 1:
        return 0.15;
    case 2:
        return 0.35;
    case 3:
        return 0.48;
    case 4:
        return 0.60;
    case 5:
        return 0.70;
    case 6:
        return 0.80;
    case 7:
        return 0.83;
    case 8:
        return 0.86;
    default: {
        const double extra = static_cast<double>(std::min(match_len, kMatchLimit) - 8);
        return 0.86 + (0.975 - 0.86) * (1.0 - std::exp(-0.08 * extra));
    }
    }
}

// Prior pseudo-count weight: stays small (4.0) for short/medium matches so empirical evidence
// dominates within a few rounds and steady-state 100% copying reaches kMaximum without deadlocking,
// while longer verbatim matches carry extra prior confidence on cold rounds.
double length_prior_weight(std::size_t match_len) noexcept {
    if (match_len <= 8) return 4.0;
    const double extra = static_cast<double>(std::min<std::size_t>(match_len - 8, 48));
    return 4.0 + 0.25 * extra;
}

std::array<TokenId, 5> make_fingerprint(std::span<const TokenId> tokens, std::size_t n) noexcept {
    if (n == 0) return {};
    return {
        tokens[0],
        tokens[n / 4],
        tokens[n / 2],
        tokens[(3 * n) / 4],
        tokens[n - 1],
    };
}

std::shared_ptr<const SamShard> build_sealed_shard(std::span<const TokenId> context,
                                                   std::size_t g_start, std::size_t g_end) {
    const std::size_t count = g_end - g_start;
    auto shard              = std::make_shared<SamShard>(count + 256);
    shard->global_start     = g_start;
    shard->global_end       = g_end;
    shard->sam.reserve(count);
    shard->sam.extend_batch(context.subspan(g_start, count));
    shard->sam.finalize_endpos();
    return shard;
}

bool snapshot_matches_prefix(const SamSnapshot& snap, std::span<const TokenId> tokens) noexcept {
    if (snap.covered_tokens == 0 || snap.shards.empty() || tokens.size() < snap.covered_tokens) {
        return false;
    }
    if (snap.shards.front()->global_start != 0) return false;
    const auto fp = make_fingerprint(tokens, snap.covered_tokens);
    if (fp != snap.fingerprint) return false;
    for (const auto& shard : snap.shards) {
        if (!shard || shard->global_end > tokens.size()) return false;
        const auto shard_toks = shard->sam.tokens();
        const std::size_t len = shard->global_end - shard->global_start;
        if (shard_toks.size() != len) return false;
        if (std::memcmp(shard_toks.data(), tokens.data() + shard->global_start,
                        len * sizeof(TokenId)) != 0) {
            return false;
        }
    }
    return true;
}

void draft_from_context_endpos(std::span<const TokenId> context, std::size_t global_endpos,
                               std::span<TokenId> out) noexcept {
    const std::size_t indexed_len = context.size() - 1;
    const TokenId next_anchor     = context[indexed_len];
    const std::size_t period      = indexed_len - global_endpos;
    for (std::size_t j = 0; j < out.size(); ++j) {
        const std::size_t source = global_endpos + 1 + j;
        if (source < indexed_len) {
            out[j] = context[source];
        } else if (source == indexed_len) {
            out[j] = next_anchor;
        } else {
            out[j] = out[j - period];
        }
    }
}

}  // namespace

// -----------------------------------------------------------------------------
// SamSnapshotCache
// -----------------------------------------------------------------------------
std::shared_ptr<const SamSnapshot> SamSnapshotCache::find_best_prefix(
    std::span<const TokenId> tokens) const {
    if (tokens.size() < PromptLookup::kMinSnapshotLen) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    std::size_t best_idx     = entries_.size();
    std::size_t best_covered = 0;
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        const auto& snap = entries_[i];
        if (!snap || snap->covered_tokens <= best_covered) continue;
        if (snapshot_matches_prefix(*snap, tokens)) {
            best_covered = snap->covered_tokens;
            best_idx     = i;
        }
    }
    if (best_idx == entries_.size()) return nullptr;
    auto hit = entries_[best_idx];
    if (best_idx + 1 < entries_.size()) {
        entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(best_idx));
        entries_.push_back(hit);
    }
    return hit;
}

void SamSnapshotCache::insert(std::shared_ptr<const SamSnapshot> snapshot) {
    if (!snapshot || snapshot->covered_tokens < PromptLookup::kMinSnapshotLen ||
        snapshot->shards.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if ((*it)->covered_tokens == snapshot->covered_tokens &&
            (*it)->fingerprint == snapshot->fingerprint) {
            entries_.erase(it);
            break;
        }
    }
    entries_.push_back(std::move(snapshot));
    while (entries_.size() > max_entries_) {
        entries_.erase(entries_.begin());
    }
}

void SamSnapshotCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    entries_.clear();
}

std::size_t SamSnapshotCache::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
}

// -----------------------------------------------------------------------------
// CrossRequestSamCorpus
// -----------------------------------------------------------------------------
void CrossRequestSamCorpus::ingest(std::span<const TokenId> tokens) {
    if (tokens.size() < 32) return;
    std::lock_guard<std::mutex> wlk(write_mu_);
    // Cap per-request contribution so one giant 1M prompt doesn't flush every peer's history;
    // keep the newest 64K tokens per request.
    constexpr std::size_t kPerReqCap = 65536;
    const auto slice =
        tokens.size() > kPerReqCap ? tokens.subspan(tokens.size() - kPerReqCap) : tokens;
    if (ring_.size() + slice.size() > kMaxTokens) {
        const std::size_t drop = (ring_.size() + slice.size()) - kMaxTokens;
        if (drop >= ring_.size()) {
            ring_.clear();
        } else {
            ring_.erase(ring_.begin(), ring_.begin() + static_cast<std::ptrdiff_t>(drop));
        }
    }
    ring_.insert(ring_.end(), slice.begin(), slice.end());
    pending_since_rebuild_ += slice.size();

    // Rebuild immutable snapshot once enough new tokens accumulate (avoids rebuild churn).
    if (pending_since_rebuild_ < 256 && published_ != nullptr) return;
    auto next = std::make_shared<SuffixAutomaton>(kMaxTokens);
    next->reserve(ring_.size());
    next->extend_batch(ring_);
    next->finalize_endpos();
    pending_since_rebuild_ = 0;

    std::lock_guard<std::mutex> slk(snap_mu_);
    published_ = std::move(next);
}

SamMatch CrossRequestSamCorpus::query(std::span<const TokenId> recent_tail, std::span<TokenId> out,
                                      std::size_t min_match_len) const {
    std::shared_ptr<const SuffixAutomaton> snap;
    {
        std::lock_guard<std::mutex> slk(snap_mu_);
        snap = published_;
    }
    if (!snap || recent_tail.empty() || out.empty()) return {};
    return snap->match_and_draft_readonly(recent_tail, out, min_match_len);
}

// -----------------------------------------------------------------------------
// PromptLookup (Full-1M 4x256K Sharded SAM + Radix Snapshot Reuse)
// -----------------------------------------------------------------------------
void PromptLookup::reset() noexcept {
    sealed_shards_.clear();
    sam_.reset();
    coverage_start_  = 0;
    window_start_    = 0;
    indexed_end_     = 0;
    indexed_first_   = 0;
    indexed_mid_     = 0;
    indexed_last_    = 0;
    estimates_       = {};
    proposal_.clear();
    proposal_window_ = -1;
    proposal_match_  = 0;
}

void PromptLookup::update_fingerprints(std::span<const TokenId> context) noexcept {
    if (indexed_end_ == 0 || indexed_end_ > context.size()) return;
    coverage_start_ = sealed_shards_.empty() ? window_start_ : sealed_shards_.front()->global_start;
    const std::size_t count = indexed_end_ - coverage_start_;
    indexed_first_          = context[coverage_start_];
    indexed_mid_            = context[coverage_start_ + count / 2];
    indexed_last_           = context[indexed_end_ - 1];
}

void PromptLookup::build_sharded_range(std::span<const TokenId> context, std::size_t start_off,
                                       std::size_t end, bool seal_all,
                                       const std::atomic<bool>* cancel) {
    if (end <= start_off) return;
    if (cancel && cancel->load(std::memory_order_acquire)) return;

    struct ShardSpan {
        std::size_t g_start;
        std::size_t g_end;
    };
    std::vector<ShardSpan> spans;

    std::size_t cur = start_off;
    while (cur < end) {
        const std::size_t rem = end - cur;
        if (!seal_all && rem <= kShardStride) break;
        const std::size_t next_end = std::min(end, cur + kShardStride);
        const std::size_t g_start  = (cur > kShardOverlap) ? (cur - kShardOverlap) : 0;
        spans.push_back(ShardSpan{g_start, next_end});
        cur = next_end;
    }

    // Build sealed shards in parallel across up to 4 CPU threads when >= 2 shards are needed.
    std::vector<std::shared_ptr<const SamShard>> built(spans.size());
    if (spans.size() >= 2) {
        std::vector<std::future<std::shared_ptr<const SamShard>>> futs;
        futs.reserve(spans.size() - 1);
        for (std::size_t i = 1; i < spans.size(); ++i) {
            const auto sp = spans[i];
            futs.push_back(std::async(std::launch::async, [context, sp, cancel]() {
                if (cancel && cancel->load(std::memory_order_acquire)) {
                    return std::shared_ptr<const SamShard>{};
                }
                return build_sealed_shard(context, sp.g_start, sp.g_end);
            }));
        }
        if (!cancel || !cancel->load(std::memory_order_acquire)) {
            built[0] = build_sealed_shard(context, spans[0].g_start, spans[0].g_end);
        }
        for (std::size_t i = 1; i < spans.size(); ++i) {
            built[i] = futs[i - 1].get();
        }
        if (cancel && cancel->load(std::memory_order_acquire)) return;
    } else if (spans.size() == 1) {
        built[0] = build_sealed_shard(context, spans[0].g_start, spans[0].g_end);
    }

    for (auto& sh : built) {
        if (sh) sealed_shards_.push_back(std::move(sh));
    }
    while (sealed_shards_.size() > kMaxFrozenShards) {
        sealed_shards_.erase(sealed_shards_.begin());
    }

    // Populate the active tail SAM with either the unsealed remainder or the last kShardOverlap
    // tokens so incremental O(1) decode extension continues smoothly across the boundary.
    sam_.reset();
    if (cur < end) {
        window_start_ = (cur > kShardOverlap) ? (cur - kShardOverlap) : 0;
        const std::size_t count = end - window_start_;
        sam_.reserve(count);
        sam_.extend_batch(context.subspan(window_start_, count));
    } else {
        window_start_ = (end > kShardOverlap) ? (end - kShardOverlap) : 0;
        const std::size_t count = end - window_start_;
        sam_.reserve(count + 256);
        sam_.extend_batch(context.subspan(window_start_, count));
    }
    indexed_end_ = end;
    update_fingerprints(context);
}

void PromptLookup::index_prompt(std::span<const TokenId> prompt_tokens, SamSnapshotCache* cache,
                                const std::atomic<bool>* cancel) {
    reset();
    const std::size_t n = prompt_tokens.size();
    if (n <= kSearchWindows.back()) return;
    if (cancel && cancel->load(std::memory_order_acquire)) return;

    // 1. Fast warm path: attach cached immutable shards matching a prefix of `prompt_tokens`.
    if (cache != nullptr && n >= kMinSnapshotLen) {
        if (auto snap = cache->find_best_prefix(prompt_tokens)) {
            sealed_shards_ = snap->shards;
            const std::size_t covered = snap->covered_tokens;
            if (covered < n) {
                const std::size_t delta = n - covered;
                if (delta >= kMinSnapshotLen) {
                    build_sharded_range(prompt_tokens, covered, n, /*seal_all=*/true, cancel);
                } else {
                    window_start_ = (covered > kShardOverlap) ? (covered - kShardOverlap) : 0;
                    const std::size_t count = n - window_start_;
                    sam_.reserve(count + 256);
                    sam_.extend_batch(prompt_tokens.subspan(window_start_, count));
                    indexed_end_ = n;
                    update_fingerprints(prompt_tokens);
                }
            } else {
                window_start_ = (n > kShardOverlap) ? (n - kShardOverlap) : 0;
                const std::size_t count = n - window_start_;
                sam_.reserve(count + 256);
                sam_.extend_batch(prompt_tokens.subspan(window_start_, count));
                indexed_end_ = n;
                update_fingerprints(prompt_tokens);
            }
            if (cancel && cancel->load(std::memory_order_acquire)) {
                reset();
                return;
            }
            if (n > covered + kMinSnapshotLen) {
                if (auto fresh = export_snapshot()) cache->insert(std::move(fresh));
            }
            return;
        }
    }

    // 2. Cold build: small prompts (< 32K) stay single-SAM (0 shard overhead); large prompts
    //    (>= 32K) seal into immutable 256K shards (parallelized up to 4 threads for 1M prompts!)
    //    and populate `cache` for zero-copy multi-turn reuse.
    if (n >= kMinSnapshotLen && (cache != nullptr || n > kShardStride)) {
        const std::size_t max_cov = kMaxFrozenShards * kShardStride;
        const std::size_t start   = (n > max_cov) ? (n - max_cov) : 0;
        build_sharded_range(prompt_tokens, start, n, /*seal_all=*/true, cancel);
        if (cancel && cancel->load(std::memory_order_acquire)) {
            reset();
            return;
        }
        if (cache != nullptr && start == 0) {
            if (auto fresh = export_snapshot()) cache->insert(std::move(fresh));
        }
        return;
    }

    index_until(prompt_tokens, n, cancel);
}

std::shared_ptr<const SamSnapshot> PromptLookup::export_snapshot() const {
    if (sealed_shards_.empty() || sealed_shards_.front()->global_start != 0) return nullptr;
    const std::size_t covered = sealed_shards_.back()->global_end;
    if (covered < kMinSnapshotLen) return nullptr;

    auto snap            = std::make_shared<SamSnapshot>();
    snap->shards         = sealed_shards_;
    snap->covered_tokens = covered;
    auto token_at = [&](std::size_t pos) noexcept -> TokenId {
        for (const auto& sh : sealed_shards_) {
            if (pos >= sh->global_start && pos < sh->global_end) {
                return sh->sam.tokens()[pos - sh->global_start];
            }
        }
        return 0;
    };
    snap->fingerprint = {
        token_at(0),
        token_at(covered / 4),
        token_at(covered / 2),
        token_at((3 * covered) / 4),
        token_at(covered - 1),
    };
    return snap;
}

void PromptLookup::index_until(std::span<const TokenId> context, std::size_t end,
                               const std::atomic<bool>* cancel) {
    if (indexed_end_ == 0) {
        if (end <= kSamSoftCap) {
            window_start_ = 0;
            sam_.reset();
            sam_.reserve(end);
            sam_.extend_batch(context.subspan(0, end));
            indexed_end_ = end;
            update_fingerprints(context);
            return;
        }
        // Cold sharded build across up to 4x256K + active tail (covers full 1M+ prompt!).
        const std::size_t max_cov = kMaxFrozenShards * kShardStride + kSamSoftCap;
        const std::size_t start   = (end > max_cov) ? (end - max_cov) : 0;
        build_sharded_range(context, start, end, /*seal_all=*/false, cancel);
        return;
    }

    if (end > window_start_ + kSamHardCap) {
        // Seal the completed portion of the active tail into an immutable shard rather than
        // dropping older context, preserving full-1M 4x256K coverage during long generation.
        const std::size_t seal_from =
            sealed_shards_.empty() ? window_start_ : sealed_shards_.back()->global_end;
        build_sharded_range(context, seal_from, end, /*seal_all=*/false, cancel);
        return;
    }

    if (end > indexed_end_) {
        const std::size_t delta = end - indexed_end_;
        if (delta == 1) {
            sam_.extend(context[indexed_end_]);
        } else {
            sam_.extend_batch(context.subspan(indexed_end_, delta));
        }
        indexed_end_ = end;
        update_fingerprints(context);
    }
}

std::uint32_t PromptLookup::propose(std::span<const TokenId> context, std::span<TokenId> out,
                                    const CrossRequestSamCorpus* fallback_corpus) {
    proposal_.clear();
    proposal_window_         = -1;
    proposal_match_          = 0;
    const std::size_t length = context.size();

    if (indexed_end_ >= length ||
        (indexed_end_ > 0 &&
         (context[indexed_end_ - 1] != indexed_last_ ||
          context[coverage_start_] != indexed_first_ ||
          context[coverage_start_ + (indexed_end_ - coverage_start_) / 2] != indexed_mid_))) {
        sealed_shards_.clear();
        sam_.reset();
        coverage_start_ = 0;
        window_start_   = 0;
        indexed_end_    = 0;
        indexed_first_  = 0;
        indexed_mid_    = 0;
        indexed_last_   = 0;
        estimates_      = {};
    }

    // Never index the anchor itself, even when the caller rewinds one token.
    if (length <= kSearchWindows.back() || out.empty()) { return 0; }
    index_until(context, length - 1);

    // 1. Fast amortized O(1) query against the active tail SAM.
    SamMatch best =
        sam_.match_anchor_and_draft(context[length - 1], out, kSearchWindows.back());
    std::size_t best_global_endpos = best.drafted > 0 ? (window_start_ + best.last_endpos) : 0;
    bool best_from_shard           = false;

    // 2. Query immutable frozen 256K shards (covers full 1M context!) unless the active tail
    //    already matched a long verbatim suffix (>= 64 tokens).
    if (!sealed_shards_.empty() && best.match_len < 64) {
        const std::size_t tail_len = std::min<std::size_t>(kMatchLimit, length);
        const auto recent_tail     = context.subspan(length - tail_len, tail_len);
        const std::span<TokenId> empty_out{};

        // Scan newest-to-oldest so equal-length ties prefer the most recent occurrence.
        for (auto it = sealed_shards_.rbegin(); it != sealed_shards_.rend(); ++it) {
            const SamShard& sh = **it;
            const SamMatch m   = sh.sam.match_and_draft_readonly(recent_tail, empty_out,
                                                                 kSearchWindows.back());
            if (m.match_len < kSearchWindows.back()) continue;
            const std::size_t g_end = sh.global_start + m.last_endpos;
            if (g_end >= length - 1) continue;
            if (m.match_len > best.match_len ||
                (m.match_len == best.match_len && g_end > best_global_endpos)) {
                best               = m;
                best_global_endpos = g_end;
                best_from_shard    = true;
            }
        }
        if (best_from_shard) {
            draft_from_context_endpos(context, best_global_endpos, out);
            best.drafted = static_cast<std::uint32_t>(out.size());
        }
    }

    // 3. Optional cross-request corpus fallback only when per-request SAM found no strong match.
    if (fallback_corpus != nullptr && best.match_len < 4) {
        const std::size_t tail_len = std::min<std::size_t>(64, length);
        const auto recent_tail     = context.subspan(length - tail_len, tail_len);
        std::array<TokenId, 16> corpus_buf{};
        const std::size_t want = std::min(out.size(), corpus_buf.size());
        const SamMatch cm =
            fallback_corpus->query(recent_tail, std::span<TokenId>(corpus_buf.data(), want));
        if (cm.drafted > 0 && cm.match_len >= CrossRequestSamCorpus::kMinMatchFloor &&
            cm.match_len > best.match_len) {
            std::copy_n(corpus_buf.data(), cm.drafted, out.data());
            best = cm;
        }
    }

    if (best.drafted == 0 || best.match_len < kSearchWindows.back()) { return 0; }

    proposal_.assign(out.begin(), out.begin() + best.drafted);
    proposal_window_ = static_cast<int>(window_for_match(best.match_len));
    proposal_match_  = best.match_len;
    return best.drafted;
}

void PromptLookup::observe(std::span<const TokenId> committed) {
    if (proposal_window_ < 0) { return; }
    const std::size_t limit = std::min(proposal_.size(), committed.size());
    if (limit == 0) {
        proposal_window_ = -1;
        return;
    }
    std::size_t hits = 0;
    while (hits < limit && proposal_[hits] == committed[hits]) { ++hits; }
    Estimate& estimate     = estimates_[static_cast<std::size_t>(proposal_window_)];
    const double hit_decay = (hits == 0) ? kZeroHitDecay : kDecay;
    estimate.hits          = hit_decay * estimate.hits + static_cast<double>(hits);
    estimate.misses        = kDecay * estimate.misses + (hits < limit ? 1.0 : 0.0);
    proposal_window_       = -1;
}

double PromptLookup::expected_accept_rate(std::size_t match_len) const noexcept {
    if (match_len == 0) { return 0.0; }
    const std::size_t w      = window_for_match(match_len);
    const Estimate& estimate = estimates_[w];
    const double prior_w     = length_prior_weight(match_len);
    const double prior_hits  = prior_w * length_prior_rate(match_len);
    const double probability =
        (estimate.hits + prior_hits) / (estimate.hits + estimate.misses + prior_w);
    return std::clamp(probability, kMinimum, kMaximum);
}

double PromptLookup::expected_accept_rate() const noexcept {
    if (proposal_window_ < 0 || proposal_match_ == 0) { return 0.0; }
    return expected_accept_rate(proposal_match_);
}

float PromptLookup::log_probability() const noexcept {
    if (proposal_window_ < 0 || proposal_match_ == 0) { return 0.0F; }
    return static_cast<float>(std::log(expected_accept_rate(proposal_match_)));
}

std::uint32_t PromptLookup::proposal_window_size() const noexcept {
    if (proposal_window_ < 0 ||
        static_cast<std::size_t>(proposal_window_) >= kSearchWindows.size()) {
        return 0;
    }
    return kSearchWindows[static_cast<std::size_t>(proposal_window_)];
}

bool PromptLookup::meets_match_floor(bool sampled) const noexcept {
    if (proposal_window_ < 0 || proposal_match_ == 0) { return false; }
    const std::size_t min_match = sampled ? kMinConfidentMatchSampled : kMinConfidentMatchGreedy;
    if (proposal_match_ >= min_match) { return true; }
    // Allow shorter matches only after sustained empirical hits confirm verbatim copying.
    const Estimate& estimate = estimates_[static_cast<std::size_t>(proposal_window_)];
    return estimate.hits >= 8.0 && expected_accept_rate(proposal_match_) >= 0.90;
}

bool PromptLookup::confident(bool sampled) const noexcept {
    if (!meets_match_floor(sampled)) { return false; }
    const double threshold = sampled ? static_cast<double>(kConfidentSampled)
                                     : static_cast<double>(kConfidentGreedy);
    return expected_accept_rate(proposal_match_) >= threshold;
}

}  // namespace chonkengine::text
