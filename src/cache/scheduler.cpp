#include "cache/scheduler.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

namespace chonkengine::cache {

namespace {

constexpr std::uint32_t kStepPlanMagic = 0x51575350u;  // "QWSP"
constexpr std::uint32_t kStepPlanVersion = 7u;
constexpr std::uint32_t kPackedShortPrefillMaxTokens = 512u;

// Relative block execution weight for online ms/block prefill slice budgeting at T=1024.
// Isolates heavy deep-context DSA blocks so no slice bundles multiple slow DSA blocks.
double prefill_block_weight(std::int32_t block_idx, std::uint32_t end_pos) noexcept {
    const auto& spec = dims::block_spec(block_idx);
    if (spec.is_dsa) {
        if (end_pos >= 131072u) return 2.6;
        if (end_pos >= 32768u) return 1.8;
        return 1.3;
    }
    if (spec.ffn_kind == dims::FfnKind::Moe) {
        return 1.0;
    }
    return 0.55;
}

double prefill_chunk_time_scale(std::uint32_t chunk_len) noexcept {
    // MoE expert bandwidth floor (~50% fixed weight load) + linear compute/activation term.
    const double t = static_cast<double>(std::max<std::uint32_t>(1u, chunk_len));
    return 0.5 + 0.5 * (t / 1024.0);
}
constexpr std::uint32_t kMinBranchCheckpointTokens = 256u;
constexpr std::uint32_t kMaxWaitingHolSkips = 8u;
constexpr std::size_t kPackedShortPrefillMaxReqs = 32u;

enum class BatchSpecMode : std::uint8_t {
    V2Agg = 0,
    Spec4Hi = 1,
    Nospec24 = 2,
    Spec2_16 = 3,
    V2T8Mid = 4,
    V2T8All = 5,
};

struct SpecScheduleEntry {
    int max_b = 0;
    int width = 1;
};

const std::vector<SpecScheduleEntry>& custom_spec_schedule() noexcept {
    static const std::vector<SpecScheduleEntry> sched = [] {
        std::vector<SpecScheduleEntry> out;
        const char* env = std::getenv("CHONKENGINE_SPEC_SCHEDULE");
        if (env == nullptr || env[0] == '\0') return out;
        std::string_view sv(env);
        while (!sv.empty()) {
            const std::size_t comma = sv.find(',');
            const std::string_view tok =
                (comma == std::string_view::npos) ? sv : sv.substr(0, comma);
            const std::size_t colon = tok.find(':');
            if (colon != std::string_view::npos && colon > 0 && colon + 1 < tok.size()) {
                const int b = std::atoi(std::string(tok.substr(0, colon)).c_str());
                const int w = std::atoi(std::string(tok.substr(colon + 1)).c_str());
                if (b > 0 && w >= 1) {
                    out.push_back(SpecScheduleEntry{b, w});
                }
            }
            if (comma == std::string_view::npos) break;
            sv.remove_prefix(comma + 1);
        }
        return out;
    }();
    return sched;
}

BatchSpecMode batch_spec_mode() noexcept {
    static const BatchSpecMode mode = [] {
        const char* env = std::getenv("CHONKENGINE_BATCH_SPEC_MODE");
        if (env == nullptr || env[0] == '\0') return BatchSpecMode::V2Agg;
        const std::string_view sv(env);
        if (sv == "v2_agg" || sv == "auto") return BatchSpecMode::V2Agg;
        if (sv == "v2_t8mid") return BatchSpecMode::V2T8Mid;
        if (sv == "v2_t8all") return BatchSpecMode::V2T8All;
        if (sv == "spec4_hi") return BatchSpecMode::Spec4Hi;
        if (sv == "nospec_24") return BatchSpecMode::Nospec24;
        if (sv == "spec2_16") return BatchSpecMode::Spec2_16;
        return BatchSpecMode::V2Agg;
    }();
    return mode;
}

int select_batch_spec_width(int active_dec, int default_spec_width,
                            std::uint32_t max_ctx_pos = 0u) noexcept {
    if (default_spec_width <= 1) return 1;
    const auto& custom = custom_spec_schedule();
    if (!custom.empty()) {
        int width = custom.back().width;
        for (const auto& e : custom) {
            if (active_dec <= e.max_b) {
                width = e.width;
                break;
            }
        }
        return std::clamp(width, 1, default_spec_width);
    }
    int width = default_spec_width;
    switch (batch_spec_mode()) {
    case BatchSpecMode::V2Agg:
        // B=1 allows up to T=8 (7 drafts); B=2..4 caps at T=4 (3 drafts, kBlk=4 -> single SWA
        // q_half and tight MoE active-expert footprint) with causal BATCH_SPEC_CONF trimming below.
        // At short contexts (<64K), B>=5 caps at T=2 to keep B=8 4K MoE/head tight.
        // At long contexts (>=64K), DSA KV/indexer latency lifts base V0 (~15-28 ms) while extra
        // drafts share indexer K reads, so SpecPolicy safely unlocks B=5..8 -> T=4 and B=9..16 -> T=3.
        if (active_dec <= 1) {
            width = 8;
        } else if (active_dec <= 4) {
            width = 4;
        } else if (max_ctx_pos >= 65536u) {
            width = (active_dec <= 8) ? 4 : (active_dec <= 16) ? 3 : 2;
        } else {
            width = 2;
        }
        break;
    case BatchSpecMode::V2T8Mid:
        width = (active_dec <= 4) ? 8 : 4;
        break;
    case BatchSpecMode::V2T8All:
        width = 8;
        break;
    case BatchSpecMode::Spec4Hi:
        if (active_dec >= 9) width = 4;
        else if (active_dec >= 5) width = 1;
        else if (active_dec >= 3) width = 2;
        else if (active_dec >= 2) width = 4;
        else width = 8;
        break;
    case BatchSpecMode::Nospec24:
        if (active_dec >= 5) width = 1;
        else if (active_dec >= 3) width = 2;
        else if (active_dec >= 2) width = 4;
        else width = 8;
        break;
    case BatchSpecMode::Spec2_16:
        if (active_dec >= 25) width = 4;
        else if (active_dec >= 13) width = 1;
        else if (active_dec >= 5) width = 2;
        else if (active_dec >= 2) width = 4;
        else width = 8;
        break;
    }
    return std::clamp(width, 1, default_spec_width);
}

bool float_bits_equal(float a, float b) noexcept {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

bool sampling_equal(const ResolvedSamplingParameters& a,
                    const ResolvedSamplingParameters& b) noexcept {
    return float_bits_equal(a.temperature, b.temperature) && a.top_k == b.top_k &&
           float_bits_equal(a.top_p, b.top_p) && float_bits_equal(a.min_p, b.min_p) &&
           float_bits_equal(a.presence_penalty, b.presence_penalty) &&
           float_bits_equal(a.frequency_penalty, b.frequency_penalty) && a.seed == b.seed &&
           float_bits_equal(a.repetition_penalty, b.repetition_penalty) && a.replay_seed == b.replay_seed;
}

class BinaryWriter {
public:
    void write_u8(std::uint8_t v) { buf_.push_back(v); }
    void write_bool(bool v) { write_u8(v ? 1u : 0u); }

    void write_u32(std::uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            buf_.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu));
        }
    }

    void write_i32(std::int32_t v) { write_u32(std::bit_cast<std::uint32_t>(v)); }

    void write_u64(std::uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            buf_.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu));
        }
    }

    void write_f32(float v) { write_u32(std::bit_cast<std::uint32_t>(v)); }

    void write_i32_vec(const std::vector<std::int32_t>& vec) {
        write_u32(static_cast<std::uint32_t>(vec.size()));
        for (std::int32_t x : vec) {
            write_i32(x);
        }
    }

    void write_filter(const TokenFilter& f) {
        write_i32_vec(f.ids);
        write_bool(f.exclude);
    }

    void write_sampling(const ResolvedSamplingParameters& s) {
        write_f32(s.temperature);
        write_i32(s.top_k);
        write_f32(s.top_p);
        write_f32(s.min_p);
        write_f32(s.presence_penalty);
        write_f32(s.frequency_penalty);
        write_u64(s.seed);
        write_f32(s.repetition_penalty);
        write_bool(s.replay_seed);
    }

    void write_ckpt_ops(std::span<const StepPlan::CheckpointOp> ops) {
        write_u32(static_cast<std::uint32_t>(ops.size()));
        for (const auto& op : ops) {
            write_u8(static_cast<std::uint8_t>(op.type));
            write_i32(op.active_slot);
            write_i32(op.ckpt_slot);
            write_i32(op.dflash_tip_slot);
        }
    }

    void write_prefill_chunk(const StepPlan::PrefillChunkPlan& pf) {
        write_i32(pf.active_slot);
        write_u64(pf.request_id);
        write_u32(pf.start_pos);
        write_i32_vec(pf.tokens);
        write_i32_vec(pf.repetition_prompt);
        write_i32_vec(pf.penalty_history);
        write_i32_vec(pf.kv_pages_for_chunk);
        write_u32(pf.block_table_offset);
        write_i32_vec(pf.block_table_delta);
        write_bool(pf.is_final_chunk);
        write_bool(pf.resumes_decode);
        write_bool(pf.reset_active_slot);
        write_i32(pf.history_prev1);
        write_i32(pf.history_prev2);
        write_i32(pf.rope_delta);
        write_bool(pf.enable_dflash);
        write_sampling(pf.sampling);
        write_i32(pf.forced_token);
        write_filter(pf.token_filter);
        write_bool(pf.has_logit_mask);
        write_u32(pf.in_pass_ckpt_offset);
        write_i32(pf.in_pass_ckpt_slot);
        write_i32(pf.block_begin);
        write_i32(pf.block_end);
    }

    [[nodiscard]] std::vector<std::uint8_t> take() { return std::move(buf_); }

private:
    std::vector<std::uint8_t> buf_;
};

class BinaryReader {
public:
    explicit BinaryReader(std::span<const std::uint8_t> data) : data_(data) {}

    std::uint8_t read_u8() {
        require_bytes(1);
        return data_[pos_++];
    }

    bool read_bool() {
        const std::uint8_t v = read_u8();
        if (v > 1u) {
            throw std::runtime_error("StepPlan::deserialize: invalid bool value");
        }
        return v != 0u;
    }

    std::uint32_t read_u32() {
        require_bytes(4);
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            v |= static_cast<std::uint32_t>(data_[pos_++]) << (i * 8);
        }
        return v;
    }

    std::int32_t read_i32() { return std::bit_cast<std::int32_t>(read_u32()); }

    std::uint64_t read_u64() {
        require_bytes(8);
        std::uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= static_cast<std::uint64_t>(data_[pos_++]) << (i * 8);
        }
        return v;
    }

    float read_f32() { return std::bit_cast<float>(read_u32()); }

    std::vector<std::int32_t> read_i32_vec() {
        const std::uint32_t n = read_u32();
        require_bytes(static_cast<std::size_t>(n) * 4u);
        std::vector<std::int32_t> vec;
        vec.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            vec.push_back(read_i32());
        }
        return vec;
    }

    TokenFilter read_filter() {
        return {read_i32_vec(), read_bool()};
    }

    ResolvedSamplingParameters read_sampling() {
        ResolvedSamplingParameters s;
        s.temperature = read_f32();
        s.top_k = read_i32();
        s.top_p = read_f32();
        s.min_p = read_f32();
        s.presence_penalty = read_f32();
        s.frequency_penalty = read_f32();
        s.seed = read_u64();
        s.repetition_penalty = read_f32();
        s.replay_seed = read_bool();
        return s;
    }

    std::vector<StepPlan::CheckpointOp> read_ckpt_ops() {
        const std::uint32_t n = read_u32();
        require_bytes(static_cast<std::size_t>(n) * 13u);
        std::vector<StepPlan::CheckpointOp> ops;
        ops.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            StepPlan::CheckpointOp op;
            const std::uint8_t t = read_u8();
            if (t > 1u) {
                throw std::runtime_error("StepPlan::deserialize: invalid CheckpointOp::Type");
            }
            op.type = static_cast<StepPlan::CheckpointOp::Type>(t);
            op.active_slot = read_i32();
            op.ckpt_slot = read_i32();
            op.dflash_tip_slot = read_i32();
            ops.push_back(op);
        }
        return ops;
    }

    StepPlan::PrefillChunkPlan read_prefill_chunk() {
        StepPlan::PrefillChunkPlan pf;
        pf.active_slot = read_i32();
        pf.request_id = read_u64();
        pf.start_pos = read_u32();
        pf.tokens = read_i32_vec();
        pf.repetition_prompt = read_i32_vec();
        pf.penalty_history = read_i32_vec();
        pf.kv_pages_for_chunk = read_i32_vec();
        pf.block_table_offset = read_u32();
        pf.block_table_delta = read_i32_vec();
        pf.is_final_chunk = read_bool();
        pf.resumes_decode = read_bool();
        pf.reset_active_slot = read_bool();
        pf.history_prev1 = read_i32();
        pf.history_prev2 = read_i32();
        pf.rope_delta = read_i32();
        pf.enable_dflash = read_bool();
        pf.sampling = read_sampling();
        pf.forced_token = read_i32();
        pf.token_filter = read_filter();
        pf.has_logit_mask = read_bool();
        pf.in_pass_ckpt_offset = read_u32();
        pf.in_pass_ckpt_slot = read_i32();
        pf.block_begin = read_i32();
        pf.block_end = read_i32();
        if (pf.block_begin < 0 || pf.block_begin >= pf.block_end || pf.block_end > dims::kLayers) {
            throw std::runtime_error("StepPlan::deserialize: invalid prefill block slice range");
        }
        return pf;
    }

    void require_eof() const {
        if (pos_ != data_.size()) {
            throw std::runtime_error("StepPlan::deserialize: trailing bytes in buffer");
        }
    }

private:
    void require_bytes(std::size_t n) const {
        if (n > data_.size() - pos_) {
            throw std::runtime_error("StepPlan::deserialize: truncated buffer");
        }
    }

    std::span<const std::uint8_t> data_;
    std::size_t pos_ = 0;
};

}  // namespace

// ---- StepPlan equality & binary serialization ----

bool StepPlan::PrefillChunkPlan::operator==(const PrefillChunkPlan& other) const noexcept {
    return active_slot == other.active_slot && request_id == other.request_id &&
           start_pos == other.start_pos && tokens == other.tokens &&
           repetition_prompt == other.repetition_prompt &&
           penalty_history == other.penalty_history &&
           kv_pages_for_chunk == other.kv_pages_for_chunk &&
           block_table_offset == other.block_table_offset &&
           block_table_delta == other.block_table_delta &&
           is_final_chunk == other.is_final_chunk && resumes_decode == other.resumes_decode &&
           reset_active_slot == other.reset_active_slot &&
           history_prev1 == other.history_prev1 && history_prev2 == other.history_prev2 &&
           rope_delta == other.rope_delta && enable_dflash == other.enable_dflash &&
           token_filter == other.token_filter && forced_token == other.forced_token &&
           has_logit_mask == other.has_logit_mask &&
           in_pass_ckpt_offset == other.in_pass_ckpt_offset &&
           in_pass_ckpt_slot == other.in_pass_ckpt_slot &&
           block_begin == other.block_begin && block_end == other.block_end &&
           sampling_equal(sampling, other.sampling);
}

bool StepPlan::DecodeEntry::operator==(const DecodeEntry& other) const noexcept {
    return active_slot == other.active_slot && request_id == other.request_id &&
           pos == other.pos && last_token == other.last_token &&
           spec_width == other.spec_width && block_table_offset == other.block_table_offset &&
           kv_pages_delta == other.kv_pages_delta && sampling_equal(sampling, other.sampling) &&
           enable_dflash == other.enable_dflash &&
           seq_step == other.seq_step && rope_delta == other.rope_delta &&
           token_filter == other.token_filter && forced_token == other.forced_token &&
           has_logit_mask == other.has_logit_mask && forced_count == other.forced_count &&
           max_valid_drafts == other.max_valid_drafts &&
           has_override_drafts == other.has_override_drafts &&
           override_keep_dflash_dists == other.override_keep_dflash_dists &&
           override_drafts == other.override_drafts &&
           lookup_drafts == other.lookup_drafts &&
           float_bits_equal(lookup_log_prob, other.lookup_log_prob) &&
           lookup_confident == other.lookup_confident;
}

bool StepPlan::operator==(const StepPlan& other) const noexcept {
    return kind == other.kind && step_id == other.step_id && pre_ops == other.pre_ops &&
           post_ops == other.post_ops && prefill == other.prefill &&
           prefill_batch == other.prefill_batch && decode_entries == other.decode_entries;
}

std::vector<std::uint8_t> StepPlan::serialize() const {
    BinaryWriter w;
    w.write_u32(kStepPlanMagic);
    w.write_u32(kStepPlanVersion);
    w.write_u8(static_cast<std::uint8_t>(kind));
    w.write_u64(step_id);
    w.write_ckpt_ops(pre_ops);
    w.write_ckpt_ops(post_ops);

    if (kind == Kind::PrefillChunk || kind == Kind::VisionSlice) {
        w.write_prefill_chunk(prefill);
    } else if (kind == Kind::PrefillBatch) {
        w.write_u32(static_cast<std::uint32_t>(prefill_batch.size()));
        for (const auto& pf : prefill_batch) {
            w.write_prefill_chunk(pf);
        }
    } else if (kind == Kind::DecodeBatch) {
        w.write_u32(static_cast<std::uint32_t>(decode_entries.size()));
        for (const auto& e : decode_entries) {
            w.write_i32(e.active_slot);
            w.write_u64(e.request_id);
            w.write_u32(e.pos);
            w.write_i32(e.last_token);
            w.write_i32(e.spec_width);
            w.write_u32(e.block_table_offset);
            w.write_i32_vec(e.kv_pages_delta);
            w.write_sampling(e.sampling);
            w.write_bool(e.enable_dflash);
            w.write_u32(e.seq_step);
            w.write_i32(e.rope_delta);
            w.write_i32(e.forced_token);
            w.write_filter(e.token_filter);
            w.write_bool(e.has_logit_mask);
            w.write_i32(e.forced_count);
            w.write_i32(e.max_valid_drafts);
            w.write_bool(e.has_override_drafts);
            w.write_bool(e.override_keep_dflash_dists);
            w.write_i32_vec(e.override_drafts);
            w.write_i32_vec(e.lookup_drafts);
            w.write_f32(e.lookup_log_prob);
            w.write_bool(e.lookup_confident);
        }
    }

    return w.take();
}

StepPlan StepPlan::deserialize(std::span<const std::uint8_t> bytes) {
    BinaryReader r(bytes);
    const std::uint32_t magic = r.read_u32();
    if (magic != kStepPlanMagic) {
        throw std::runtime_error("StepPlan::deserialize: bad magic");
    }
    const std::uint32_t version = r.read_u32();
    if (version != kStepPlanVersion) {
        throw std::runtime_error("StepPlan::deserialize: unsupported version");
    }

    StepPlan plan;
    const std::uint8_t kind_raw = r.read_u8();
    if (kind_raw > static_cast<std::uint8_t>(Kind::DiscardVision)) {
        throw std::runtime_error("StepPlan::deserialize: invalid StepPlan::Kind");
    }
    plan.kind = static_cast<Kind>(kind_raw);
    plan.step_id = r.read_u64();
    plan.pre_ops = r.read_ckpt_ops();
    plan.post_ops = r.read_ckpt_ops();

    if (plan.kind == Kind::PrefillChunk || plan.kind == Kind::VisionSlice) {
        plan.prefill = r.read_prefill_chunk();
    } else if (plan.kind == Kind::PrefillBatch) {
        const std::uint32_t n = r.read_u32();
        if (n > kPackedShortPrefillMaxReqs) throw std::runtime_error("oversized prefill batch");
        plan.prefill_batch.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            plan.prefill_batch.push_back(r.read_prefill_chunk());
        }
    } else if (plan.kind == Kind::DecodeBatch) {
        const std::uint32_t n = r.read_u32();
        if (n > 32u) throw std::runtime_error("oversized decode batch");
        plan.decode_entries.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            DecodeEntry e;
            e.active_slot = r.read_i32();
            e.request_id = r.read_u64();
            e.pos = r.read_u32();
            e.last_token = r.read_i32();
            e.spec_width = r.read_i32();
            e.block_table_offset = r.read_u32();
            e.kv_pages_delta = r.read_i32_vec();
            e.sampling = r.read_sampling();
            e.enable_dflash = r.read_bool();
            e.seq_step = r.read_u32();
            e.rope_delta = r.read_i32();
            e.forced_token = r.read_i32();
            e.token_filter = r.read_filter();
            e.has_logit_mask = r.read_bool();
            e.forced_count = r.read_i32();
            e.max_valid_drafts = r.read_i32();
            e.has_override_drafts = r.read_bool();
            e.override_keep_dflash_dists = r.read_bool();
            e.override_drafts = r.read_i32_vec();
            e.lookup_drafts = r.read_i32_vec();
            e.lookup_log_prob = r.read_f32();
            e.lookup_confident = r.read_bool();
            plan.decode_entries.push_back(std::move(e));
        }
    }

    r.require_eof();
    return plan;
}

std::vector<std::uint8_t> StepPlan::serialize_ops(std::span<const CheckpointOp> ops) {
    BinaryWriter w;
    w.write_ckpt_ops(ops);
    return w.take();
}

std::vector<StepPlan::CheckpointOp> StepPlan::deserialize_ops(std::span<const std::uint8_t> bytes) {
    BinaryReader r(bytes);
    auto ops = r.read_ckpt_ops();
    r.require_eof();
    return ops;
}

// ---- Scheduler ----

Scheduler::Scheduler(SchedulerConfig config, KvBlockAllocator& kv_alloc,
                     ActiveSlotPool& active_pool, GdnCheckpointPool& gdn_pool,
                     DFlashTipCache& dflash_tips, RadixTree& radix_tree)
    : config_(config),
      kv_alloc_(kv_alloc),
      active_pool_(active_pool),
      gdn_pool_(gdn_pool),
      dflash_tips_(dflash_tips),
      radix_(radix_tree) {
    if (config_.max_running <= 0) {
        throw std::invalid_argument("Scheduler: max_running must be positive");
    }
    if (config_.max_pending <= 0) {
        throw std::invalid_argument("Scheduler: max_pending must be positive");
    }
    if (config_.prefill_chunk_size <= 0 || (config_.prefill_chunk_size % dims::kMaxStepTokens) != 0) {
        throw std::invalid_argument(
            "Scheduler: prefill_chunk_size must be a positive multiple of the model step width");
    }
    if (config_.mixed_prefill_chunk_size < 0 ||
        (config_.mixed_prefill_chunk_size % kPageSize) != 0) {
        throw std::invalid_argument(
            "Scheduler: mixed_prefill_chunk_size must be 0 or a positive multiple of kPageSize (64)");
    }
    if (config_.high_load_mixed_prefill_chunk_size < 0 ||
        (config_.high_load_mixed_prefill_chunk_size % kPageSize) != 0) {
        throw std::invalid_argument(
            "Scheduler: high_load_mixed_prefill_chunk_size must be 0 or a positive multiple of kPageSize (64)");
    }
    if (config_.high_load_decode_threshold <= 0) {
        throw std::invalid_argument("Scheduler: high_load_decode_threshold must be positive");
    }
    if (config_.min_uncached_prompt_split_tokens < 0) {
        throw std::invalid_argument(
            "Scheduler: min_uncached_prompt_split_tokens must be non-negative");
    }
    if (config_.layer_sliced_prefill_blocks < 0 ||
        config_.layer_sliced_prefill_blocks > dims::kLayers) {
        throw std::invalid_argument(
            "Scheduler: layer_sliced_prefill_blocks must be in [0, kLayers]");
    }
    if (config_.layer_slice_budget_ms < 0.0f) {
        throw std::invalid_argument("Scheduler: layer_slice_budget_ms must be non-negative");
    }
    if (config_.target_p95_itl_ms < 0.0f) {
        throw std::invalid_argument("Scheduler: target_p95_itl_ms must be non-negative");
    }
    if (config_.mixed_decode_share < 0.0f || config_.mixed_decode_share > 0.95f) {
        throw std::invalid_argument("Scheduler: mixed_decode_share must be in [0, 0.95]");
    }
    if (config_.sliced_mixed_prefill_chunk_size < 0 ||
        (config_.sliced_mixed_prefill_chunk_size % kPageSize) != 0) {
        throw std::invalid_argument(
            "Scheduler: sliced_mixed_prefill_chunk_size must be 0 or a multiple of kPageSize (64)");
    }
    if (config_.checkpoint_interval <= 0 || (config_.checkpoint_interval % kPageSize) != 0) {
        throw std::invalid_argument(
            "Scheduler: checkpoint_interval must be a positive multiple of kPageSize (64)");
    }
    if (config_.decode_priority_ratio <= 0) {
        throw std::invalid_argument("Scheduler: decode_priority_ratio must be positive");
    }
    if (config_.max_decode_priority_ratio < 0) {
        throw std::invalid_argument("Scheduler: max_decode_priority_ratio must be non-negative");
    }
    if (config_.short_prefill_threshold < 0) {
        throw std::invalid_argument("Scheduler: short_prefill_threshold must be non-negative");
    }
    if (config_.reserve_pages_per_running < 0) {
        throw std::invalid_argument("Scheduler: reserve_pages_per_running must be non-negative");
    }
    if (config_.default_spec_width <= 0 || config_.high_batch_spec_width <= 0) {
        throw std::invalid_argument("Scheduler: speculative widths must be positive");
    }
}

std::uint64_t Scheduler::submit_request(RequestSpec spec) {
    if (spec.prompt_tokens.empty()) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "Scheduler::submit_request: prompt_tokens must not be empty");
    }
    const std::size_t full_pages =
        spec.prompt_tokens.size() / static_cast<std::size_t>(kPageSize);
    if (!spec.page_vision_hashes.empty() && spec.page_vision_hashes.size() < full_pages) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "Scheduler::submit_request: page_vision_hashes smaller than page count");
    }
    if (static_cast<int>(waiting_.size()) >= config_.max_pending) {
        throw RequestError(RequestErrorKind::Overloaded,
                           "Scheduler::submit_request: waiting queue full");
    }

    const std::uint64_t id = (spec.request_id != 0) ? spec.request_id : next_request_id_++;
    if (id >= next_request_id_) {
        next_request_id_ = id + 1;
    }

    PendingRequest pending;
    pending.request_id = id;
    pending.original_prompt_tokens = static_cast<std::uint32_t>(spec.prompt_tokens.size());
    pending.prompt_tokens = std::move(spec.prompt_tokens);
    pending.page_vision_hashes = std::move(spec.page_vision_hashes);
    pending.max_new_tokens = spec.max_new_tokens;
    pending.sampling = spec.sampling;
    pending.stop_tokens = std::move(spec.stop_tokens);
    pending.allow_prefix_reuse = spec.allow_prefix_reuse;
    pending.enable_dflash = spec.enable_dflash;
    pending.enable_lookup = spec.enable_lookup;
    pending.rope_delta = spec.rope_delta;
    pending.has_vision = spec.has_vision || !pending.page_vision_hashes.empty();
    pending.priority = spec.priority;

    waiting_.push_back(std::move(pending));
    ++metrics_.submitted_requests;
    return id;
}

void Scheduler::release_waiting_request(std::deque<PendingRequest>::iterator it, FinishReason reason) {
    CompletedRequestInfo info;
    info.request_id = it->request_id;
    info.finish_reason = reason;
    info.prompt_tokens = it->original_prompt_tokens;
    info.matched_prefix_tokens = it->initial_matched_tokens;
    info.generated_tokens = std::move(it->generated_tokens);
    completed_.push_back(std::move(info));
    waiting_.erase(it);
}

bool Scheduler::cancel_request(std::uint64_t request_id) {
    // Immediate removal if still waiting.
    for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
        if (it->request_id == request_id) {
            release_waiting_request(it, FinishReason::Cancelled);
            ++metrics_.cancelled_requests;
            return true;
        }
    }

    const auto it = running_.find(request_id);
    if (it != running_.end()) {
        it->second.cancelled = true;
        return true;
    }
    return false;
}

void Scheduler::erase_from_phase_list(std::uint64_t request_id) {
    if (vision_owner_ == request_id) vision_owner_ = 0;
    if (slice_owner_ == request_id) slice_owner_ = 0;
    prefilling_.erase(std::remove(prefilling_.begin(), prefilling_.end(), request_id),
                      prefilling_.end());
    decoding_.erase(std::remove(decoding_.begin(), decoding_.end(), request_id), decoding_.end());
}

void Scheduler::release_running_request(std::uint64_t request_id, FinishReason reason) {
    const auto it = running_.find(request_id);
    if (it == running_.end()) {
        return;
    }
    RunningRequest req = std::move(it->second);
    running_.erase(it);
    erase_from_phase_list(request_id);

    // If an in-flight or rolling checkpoint slot was never committed, return it cleanly.
    if (req.in_flight_mid_save_ckpt >= 0) {
        gdn_pool_.free(req.in_flight_mid_save_ckpt);
        req.in_flight_mid_save_ckpt = -1;
        req.in_flight_mid_save_pos = 0;
    }
    if (req.in_flight_save_ckpt >= 0) {
        gdn_pool_.free(req.in_flight_save_ckpt);
        req.in_flight_save_ckpt = -1;
    }
    if (req.rolling_ckpt_slot >= 0) {
        gdn_pool_.free(req.rolling_ckpt_slot);
        req.rolling_ckpt_slot = -1;
        req.rolling_ckpt_pos = 0;
    }
    if (req.locked_node_id != kInvalidNodeId) {
        radix_.unlock_path(req.locked_node_id);
        req.locked_node_id = kInvalidNodeId;
    }
    kv_alloc_.decref_many(req.allocated_pages);
    req.allocated_pages.clear();
    req.block_table.clear();
    if (req.active_slot >= 0) {
        active_pool_.free(req.active_slot);
        req.active_slot = -1;
    }

    CompletedRequestInfo info;
    info.request_id = req.request_id;
    info.finish_reason = reason;
    info.prompt_tokens = req.original_prompt_tokens;
    info.matched_prefix_tokens = req.initial_matched_tokens;
    info.generated_tokens = std::move(req.generated_tokens);
    completed_.push_back(std::move(info));

    if (reason == FinishReason::Cancelled) {
        ++metrics_.cancelled_requests;
    } else if (reason == FinishReason::ContextCapacity) {
        ++metrics_.context_capacity_aborts;
    } else {
        ++metrics_.completed_requests;
    }
}

void Scheduler::reap_cancelled() {
    std::vector<std::uint64_t> to_reap;
    for (const auto& [id, req] : running_) {
        if (req.cancelled) {
            to_reap.push_back(id);
        }
    }
    for (std::uint64_t id : to_reap) {
        release_running_request(id, FinishReason::Cancelled);
    }
}

void Scheduler::admit_waiting() {
    while (static_cast<int>(running_.size()) < config_.max_running && !waiting_.empty()) {
        if (active_pool_.free_slots() == 0) {
            break;
        }

        // Order waiting indices: starvation-promoted requests (hol_skip_count >= kMaxWaitingHolSkips)
        // come first in strict FIFO arrival order; remaining requests order by priority
        // (Interactive < Normal < Batch), keeping preempted resumes ahead of fresh requests within
        // the same priority and preserving FIFO order.
        std::vector<std::size_t> order(waiting_.size());
        for (std::size_t i = 0; i < waiting_.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            const auto& pa        = waiting_[a];
            const auto& pb        = waiting_[b];
            const bool a_promoted = pa.hol_skip_count >= kMaxWaitingHolSkips;
            const bool b_promoted = pb.hol_skip_count >= kMaxWaitingHolSkips;
            if (a_promoted != b_promoted) {
                return a_promoted;
            }
            if (a_promoted) {
                return false;  // both promoted: preserve strict FIFO order in waiting_
            }
            if (pa.priority != pb.priority) {
                return static_cast<std::uint8_t>(pa.priority) <
                       static_cast<std::uint8_t>(pb.priority);
            }
            if (pa.resumed_from_preemption != pb.resumed_from_preemption) {
                return pa.resumed_from_preemption;
            }
            return false;
        });

        const std::size_t head_idx = order.front();
        const bool allow_bypass =
            !running_.empty() && waiting_[head_idx].hol_skip_count < kMaxWaitingHolSkips;

        bool admitted = false;
        bool aborted_head = false;
        for (std::size_t pos = 0; pos < order.size(); ++pos) {
            if (pos > 0 && !allow_bypass) break;
            const std::size_t idx = order[pos];
            PendingRequest& pending = waiting_[idx];

            MatchResult match;
            if (pending.allow_prefix_reuse) {
                // Reserve the last prompt token so at least 1 token is always prefilled for logits.
                // Delay recording metrics until admission actually succeeds.
                match = radix_.match_prefix(pending.prompt_tokens, pending.page_vision_hashes,
                                            /*reserve_last_token=*/true, /*record_metrics=*/false);
            }

            const std::uint32_t prompt_len =
                static_cast<std::uint32_t>(pending.prompt_tokens.size());
            const std::uint32_t remaining = prompt_len - match.matched_tokens;
            const bool is_short =
                config_.short_prefill_threshold > 0 &&
                remaining <= static_cast<std::uint32_t>(config_.short_prefill_threshold);
            const std::uint32_t admit_chunk_cap = effective_long_prefill_chunk_size();
            const std::uint32_t first_chunk = std::min<std::uint32_t>(remaining, admit_chunk_cap);
            const std::size_t matched_pages =
                match.matched_tokens / static_cast<std::size_t>(kPageSize);
            const std::size_t target_pages =
                (static_cast<std::size_t>(match.matched_tokens) + first_chunk +
                 static_cast<std::size_t>(kPageSize) - 1u) /
                static_cast<std::size_t>(kPageSize);
            const std::size_t first_chunk_pages =
                (target_pages > matched_pages) ? (target_pages - matched_pages) : 0u;
            const std::size_t headroom =
                running_.empty()
                    ? 0u
                    : static_cast<std::size_t>(config_.reserve_pages_per_running);
            const std::size_t required_free = first_chunk_pages + headroom;

            // Only the queue head (pos == 0) triggers prefix-cache eviction; bypass candidates
            // admit only if enough pages are already free so failed probes never thrash cache.
            if (pos == 0 && kv_alloc_.free_pages() < required_free) {
                radix_.evict_kv_pages(required_free);
            }
            if (kv_alloc_.free_pages() < required_free) {
                if (match.locked_node_id != kInvalidNodeId) {
                    radix_.unlock_path(match.locked_node_id);
                }
                if (running_.empty() && pos == 0) {
                    // Eviction exhausted the available pages and no running owner can release more.
                    release_waiting_request(
                        waiting_.begin() + static_cast<std::ptrdiff_t>(idx),
                        FinishReason::ContextCapacity);
                    ++metrics_.context_capacity_aborts;
                    aborted_head = true;
                    break;
                }
                continue;
            }

            const std::int32_t active_slot = active_pool_.alloc();
            if (active_slot < 0) {
                if (match.locked_node_id != kInvalidNodeId) {
                    radix_.unlock_path(match.locked_node_id);
                }
                break;
            }

            // Credit a skip to every older waiting request bypassed by priority sort or KV bypass
            // so lower-priority large requests age out of starvation in bounded steps.
            for (std::size_t j = 0; j < idx; ++j) {
                ++waiting_[j].hol_skip_count;
            }

            // Record prefix cache metrics once per original request admission (not double-counted
            // on preemption resume).
            if (!pending.resumed_from_preemption) {
                radix_.record_match_metrics(pending.original_prompt_tokens, match.matched_tokens);
            }

            RunningRequest req;
            req.request_id = pending.request_id;
            req.active_slot = active_slot;
            req.original_prompt_tokens = pending.original_prompt_tokens;
            req.max_new_tokens = pending.max_new_tokens;
            req.sampling = pending.sampling;
            req.stop_tokens = std::move(pending.stop_tokens);
            req.allow_prefix_reuse = pending.allow_prefix_reuse;
            req.enable_dflash = pending.enable_dflash;
            req.enable_lookup = pending.enable_lookup;
            req.rope_delta = pending.rope_delta;
            req.has_vision = pending.has_vision;
            req.priority = pending.priority;
            req.prompt_tokens = std::move(pending.prompt_tokens);
            req.page_vision_hashes = std::move(pending.page_vision_hashes);
            req.all_tokens = req.prompt_tokens;
            req.generated_tokens = std::move(pending.generated_tokens);
            req.resumed_from_preemption = pending.resumed_from_preemption;
            req.initial_matched_tokens = pending.initial_matched_tokens;
            // Classify once. Following a live request to a shared checkpoint
            // must never give its unstarted siblings priority over the producer.
            if (is_short) {
                req.prefill_class = PrefillClass::Short;
            } else if (config_.short_prefill_threshold > 0 && match.matched_tokens > 0 &&
                       remaining <= static_cast<std::uint32_t>(config_.prefill_chunk_size) &&
                       !req.resumed_from_preemption && !req.has_vision && req.rope_delta == 0) {
                req.prefill_class = PrefillClass::Warm;
            }
            req.common_tokens = match.common_tokens;
            req.block_table = std::move(match.matched_kv_pages);
            req.start_at(match.locked_node_id, match.matched_tokens, match.gdn_ckpt_slot);
            req.needs_full_block_table_sync = true;
            req.admit_seq = ++admit_clock_;

            const std::uint64_t req_id = req.request_id;
            waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(idx));
            running_.emplace(req_id, std::move(req));
            prefilling_.push_back(req_id);
            admitted = true;
            break;
        }
        if (!admitted && !aborted_head) {
            break;
        }
    }
}

std::uint32_t deep_context_mixed_cap(std::uint32_t prefill_pos, std::uint32_t limit) noexcept {
    // Deep-context prefill chunks scan tens/hundreds of thousands of DSA indexer keys per query
    // row (512 tokens at 215K stalls active decoders by ~200 ms). Scale the mixed chunk cap down
    // with context depth whenever mixed chunking is enabled and any decoder is active.
    if (prefill_pos >= 65536u) return std::min<std::uint32_t>(limit, 128u);
    if (prefill_pos >= 16384u) return std::min<std::uint32_t>(limit, 256u);
    return limit;
}

std::uint32_t Scheduler::effective_long_prefill_chunk_size() const noexcept {
    std::uint32_t limit = static_cast<std::uint32_t>(config_.prefill_chunk_size);
    if (decoding_.empty()) {
        if (config_.cold_prefill_chunk_size > config_.prefill_chunk_size) {
            limit = static_cast<std::uint32_t>(config_.cold_prefill_chunk_size);
        }
        return limit;
    }

    // With block-boundary layer-sliced prefill enabled, keep an efficient chunk size (e.g. 1024)
    // for MoE expert amortization at short/mid contexts, and scale down to 512 at >=64K (256 at
    // >=128K) when ITL-deadline budgeting is enabled so even a single deep-context DSA block fits
    // cleanly inside a <=3 ms slice without stalling active decoders.
    if (config_.layer_sliced_prefill_blocks > 0 && config_.sliced_mixed_prefill_chunk_size > 0) {
        std::uint32_t sliced_cap = std::min<std::uint32_t>(
            limit, static_cast<std::uint32_t>(config_.sliced_mixed_prefill_chunk_size));
        if (config_.target_p95_itl_ms > 0.0f && !prefilling_.empty()) {
            const auto hit = running_.find(prefilling_.front());
            if (hit != running_.end()) {
                const std::uint32_t pos = hit->second.prefill_pos;
                if (pos >= 131072u) {
                    sliced_cap = std::min<std::uint32_t>(sliced_cap, 256u);
                } else if (pos >= 65536u) {
                    sliced_cap = std::min<std::uint32_t>(sliced_cap, 512u);
                }
            }
        }
        return sliced_cap;
    }

    bool interactive_vs_batch = false;
    std::uint32_t head_prefill_pos = 0u;
    if (!prefilling_.empty()) {
        const auto hit = running_.find(prefilling_.front());
        if (hit != running_.end()) {
            head_prefill_pos = hit->second.prefill_pos;
            if (hit->second.priority == RequestPriority::Batch) {
                for (std::uint64_t did : decoding_) {
                    const auto dit = running_.find(did);
                    if (dit != running_.end() && dit->second.priority == RequestPriority::Interactive) {
                        interactive_vs_batch = true;
                        break;
                    }
                }
            }
        }
    }

    if ((static_cast<int>(decoding_.size()) >= config_.high_load_decode_threshold ||
         interactive_vs_batch) &&
        config_.high_load_mixed_prefill_chunk_size > 0) {
        limit = std::min<std::uint32_t>(
            limit, static_cast<std::uint32_t>(config_.high_load_mixed_prefill_chunk_size));
    } else if (interactive_vs_batch) {
        const std::uint32_t batch_cap =
            (config_.mixed_prefill_chunk_size > 0)
                ? std::min<std::uint32_t>(
                      static_cast<std::uint32_t>(config_.mixed_prefill_chunk_size), 256u)
                : 256u;
        limit = std::min<std::uint32_t>(limit, batch_cap);
    } else if (config_.mixed_prefill_chunk_size > 0) {
        limit = std::min<std::uint32_t>(
            limit, static_cast<std::uint32_t>(config_.mixed_prefill_chunk_size));
    }
    if (config_.mixed_prefill_chunk_size > 0) {
        limit = deep_context_mixed_cap(head_prefill_pos, limit);
    }
    return limit;
}

int Scheduler::effective_decode_priority_ratio() const noexcept {
    const int base = config_.decode_priority_ratio;
    if (config_.max_decode_priority_ratio <= base || prefilling_.empty()) {
        return base;
    }
    const auto it = running_.find(prefilling_.front());
    if (it == running_.end()) {
        return base;
    }
    const RunningRequest& head = it->second;
    if (head.priority == RequestPriority::Batch) {
        for (std::uint64_t did : decoding_) {
            const auto dit = running_.find(did);
            if (dit != running_.end() && dit->second.priority == RequestPriority::Interactive) {
                return config_.max_decode_priority_ratio;
            }
        }
    }
    const std::uint32_t prompt_len = static_cast<std::uint32_t>(head.prompt_tokens.size());
    const std::uint32_t remaining =
        (prompt_len > head.prefill_pos) ? (prompt_len - head.prefill_pos) : 0u;
    const std::uint32_t chunk_cap = effective_long_prefill_chunk_size();
    const std::uint32_t chunk_end =
        std::min<std::uint32_t>(prompt_len, head.prefill_pos + chunk_cap);

    int dpr = base;
    if (chunk_end >= 65536u || remaining >= 32768u) {
        dpr = config_.max_decode_priority_ratio;
    } else if (chunk_end >= 16384u || remaining >= 8192u) {
        dpr = std::min(config_.max_decode_priority_ratio, base + 2);
    } else if (chunk_end >= 4096u || remaining >= 2048u) {
        dpr = std::min(config_.max_decode_priority_ratio, base + 1);
    }
    if (config_.layer_sliced_prefill_blocks > 0 && !decoding_.empty() &&
        (chunk_end >= 4096u || remaining >= 1024u)) {
        dpr = std::max(dpr, std::min(config_.max_decode_priority_ratio, base + 3));
    }
    if (decoding_.size() >= 4u && remaining > chunk_cap) {
        dpr = std::min(config_.max_decode_priority_ratio, dpr + 1);
    }
    return dpr;
}

std::int32_t Scheduler::choose_slice_end(std::int32_t block_begin, std::uint32_t chunk_len,
                                         std::uint32_t end_pos,
                                         bool is_final_chunk) const noexcept {
    if (config_.layer_sliced_prefill_blocks <= 0 || decoding_.empty()) {
        return dims::kLayers;
    }
    // Never layer-slice tiny short prompts (e.g., <=128 uncached tokens at short context):
    // a single un-sliced 40-layer pass (~14 ms) beats splitting into 6+ slices that re-read
    // 95B weights and stall multi-user admission by hundreds of milliseconds.
    if (block_begin == 0 && config_.target_p95_itl_ms > 0.0f && chunk_len <= 128u &&
        end_pos <= 4096u) {
        return dims::kLayers;
    }
    if (config_.layer_slice_budget_ms <= 0.0f && config_.target_p95_itl_ms <= 0.0f) {
        return std::min<std::int32_t>(dims::kLayers,
                                      block_begin + config_.layer_sliced_prefill_blocks);
    }
    double budget_ms = (config_.layer_slice_budget_ms > 0.0f)
                           ? static_cast<double>(config_.layer_slice_budget_ms)
                           : 10.0;
    if (config_.target_p95_itl_ms > 0.0f) {
        const double deadline_budget =
            static_cast<double>(config_.target_p95_itl_ms) - ema_decode_step_ms_ - 0.5;
        budget_ms = std::clamp(deadline_budget, std::min(2.0, budget_ms), budget_ms);
    }
    const double scale       = prefill_chunk_time_scale(chunk_len);
    const double other_unit  = slice_ms_per_unit_ * scale;
    const double dsa_unit    = slice_dsa_ms_per_unit_ * scale;

    std::int32_t b_end = block_begin;
    double acc_ms      = 0.0;
    while (b_end < dims::kLayers) {
        const double w   = prefill_block_weight(b_end, end_pos);
        const bool is_dsa = dims::block_spec(b_end).is_dsa;
        double next_ms   = w * (is_dsa ? dsa_unit : other_unit);
        // Account for MTP warmup / final readout + sampling overhead on the terminal block.
        if (b_end == dims::kLayers - 1) {
            next_ms += (is_final_chunk ? 1.5 : 1.0) * other_unit;
        }
        if (b_end > block_begin && acc_ms + next_ms > budget_ms) {
            break;
        }
        acc_ms += next_ms;
        ++b_end;
    }
    return std::max<std::int32_t>(block_begin + 1, std::min<std::int32_t>(b_end, dims::kLayers));
}

void Scheduler::observe_slice_timing(std::int32_t block_begin, std::int32_t block_end,
                                     std::uint32_t chunk_len, std::uint32_t end_pos,
                                     bool is_final_chunk, double elapsed_ms) noexcept {
    if (!(elapsed_ms > 0.0) || block_begin < 0 || block_end <= block_begin ||
        block_end > dims::kLayers) {
        return;
    }
    double w_dsa   = 0.0;
    double w_other = 0.0;
    for (std::int32_t b = block_begin; b < block_end; ++b) {
        const double w = prefill_block_weight(b, end_pos);
        if (dims::block_spec(b).is_dsa) {
            w_dsa += w;
        } else {
            w_other += w;
        }
    }
    if (block_end == dims::kLayers) {
        w_other += is_final_chunk ? 1.5 : 1.0;
    }
    const double scale = prefill_chunk_time_scale(chunk_len);
    if (w_dsa <= 0.0 && w_other > 0.0) {
        const double obs = std::clamp(elapsed_ms / (w_other * scale), 0.4, 50.0);
        if (!slice_ms_observed_) {
            slice_ms_per_unit_ = obs;
            slice_ms_observed_ = true;
        } else {
            slice_ms_per_unit_ = 0.7 * slice_ms_per_unit_ + 0.3 * obs;
        }
    } else if (w_other <= 0.0 && w_dsa > 0.0) {
        const double obs = std::clamp(elapsed_ms / (w_dsa * scale), 0.4, 50.0);
        if (!slice_dsa_ms_observed_) {
            slice_dsa_ms_per_unit_ = obs;
            slice_dsa_ms_observed_ = true;
        } else {
            slice_dsa_ms_per_unit_ = 0.7 * slice_dsa_ms_per_unit_ + 0.3 * obs;
        }
    } else if (w_dsa + w_other > 0.0) {
        const double denom = (w_dsa + w_other) * scale;
        const double obs   = std::clamp(elapsed_ms / denom, 0.4, 50.0);
        if (!slice_ms_observed_) {
            slice_ms_per_unit_ = obs;
            slice_ms_observed_ = true;
        } else {
            slice_ms_per_unit_ = 0.7 * slice_ms_per_unit_ + 0.3 * obs;
        }
        if (!slice_dsa_ms_observed_) {
            slice_dsa_ms_per_unit_ = obs;
            slice_dsa_ms_observed_ = true;
        } else {
            slice_dsa_ms_per_unit_ = 0.7 * slice_dsa_ms_per_unit_ + 0.3 * obs;
        }
    }
    const bool was_sliced = (block_begin > 0 || block_end < dims::kLayers);
    const bool is_heavy_prefill = was_sliced || chunk_len > 256u || end_pos > 4096u;
    if (config_.mixed_decode_share > 0.0f && !decoding_.empty() && is_heavy_prefill) {
        const double share =
            std::clamp(static_cast<double>(config_.mixed_decode_share), 0.10, 0.95);
        prefill_debt_ms_ =
            std::min(160.0, prefill_debt_ms_ + elapsed_ms * (share / (1.0 - share)));
    }
}

void Scheduler::observe_decode_timing(double decode_step_ms) noexcept {
    if (!std::isfinite(decode_step_ms) || !(decode_step_ms > 0.0)) return;
    const double ms = std::clamp(decode_step_ms, 1.0, 200.0);
    if (!decode_ms_observed_) {
        ema_decode_step_ms_ = ms;
        decode_ms_observed_ = true;
    } else {
        ema_decode_step_ms_ = 0.85 * ema_decode_step_ms_ + 0.15 * ms;
    }
    if (prefill_debt_ms_ > 0.0) {
        prefill_debt_ms_ = std::max(0.0, prefill_debt_ms_ - ms);
    }
}

std::int32_t Scheduler::alloc_ckpt_slot_with_eviction() {
    if (gdn_pool_.free_slots() == 0) {
        radix_.evict_gdn_checkpoints(1);
    }
    return gdn_pool_.alloc();
}

bool Scheduler::commit_segment_to_radix(RunningRequest& req, std::uint32_t end_pos,
                                        std::int32_t ckpt_slot, bool attach_dflash_tip,
                                        std::int32_t* out_tip_slot) {
    if (out_tip_slot != nullptr) {
        *out_tip_slot = -1;
    }
    if (ckpt_slot < 0) {
        return false;
    }
    if (end_pos < req.committed_tokens ||
        (end_pos % static_cast<std::uint32_t>(kPageSize)) != 0 ||
        end_pos > req.all_tokens.size()) {
        gdn_pool_.free(ckpt_slot);
        return false;
    }

    const std::size_t start_page = req.committed_tokens / static_cast<std::size_t>(kPageSize);
    const std::size_t end_page = end_pos / static_cast<std::size_t>(kPageSize);
    const std::size_t num_pages = end_page - start_page;

    const auto tok_span = std::span<const TokenId>(req.all_tokens)
                              .subspan(req.committed_tokens, end_pos - req.committed_tokens);
    const auto page_span =
        std::span<const std::int32_t>(req.block_table).subspan(start_page, num_pages);

    std::vector<std::uint64_t> vhashes;
    if (!req.page_vision_hashes.empty() && num_pages > 0) {
        vhashes.resize(num_pages, 0ULL);
        for (std::size_t p = 0; p < num_pages; ++p) {
            const std::size_t abs_p = start_page + p;
            if (abs_p < req.page_vision_hashes.size()) {
                vhashes[p] = req.page_vision_hashes[abs_p];
            }
        }
    }

    const RadixNodeId parent =
        (req.locked_node_id == kInvalidNodeId) ? radix_.root_id() : req.locked_node_id;
    const RadixNodeId new_node = radix_.insert_or_attach(parent, tok_span, page_span, ckpt_slot,
                                                         vhashes);

    if (new_node != req.locked_node_id) {
        radix_.lock_path(new_node);
        if (req.locked_node_id != kInvalidNodeId) {
            radix_.unlock_path(req.locked_node_id);
        }
        req.locked_node_id = new_node;
    }
    req.committed_tokens = end_pos;
    req.last_ckpt_pos = end_pos;

    const bool retained = gdn_pool_.is_allocated(ckpt_slot);
    if (attach_dflash_tip && req.enable_dflash && retained) {
        const RadixNode* node = radix_.find_node(new_node);
        if (node != nullptr && node->is_leaf()) {
            const std::int32_t tip = dflash_tips_.allocate_or_replace(new_node);
            if (out_tip_slot != nullptr) {
                *out_tip_slot = tip;
            }
        }
    }
    return retained;
}

void Scheduler::preempt_request(std::uint64_t victim_id, StepPlan* active_decode_plan) {
    const auto it = running_.find(victim_id);
    if (it == running_.end()) {
        return;
    }
    RunningRequest req = std::move(it->second);
    running_.erase(it);
    erase_from_phase_list(victim_id);

    // If this victim was already placed in the current DecodeBatch plan, strip it out.
    if (active_decode_plan != nullptr) {
        active_decode_plan->decode_entries.erase(
            std::remove_if(active_decode_plan->decode_entries.begin(),
                           active_decode_plan->decode_entries.end(),
                           [victim_id](const StepPlan::DecodeEntry& e) {
                               return e.request_id == victim_id;
                           }),
            active_decode_plan->decode_entries.end());
        active_decode_plan->pre_ops.erase(
            std::remove_if(active_decode_plan->pre_ops.begin(), active_decode_plan->pre_ops.end(),
                           [slot = req.active_slot](const StepPlan::CheckpointOp& op) {
                               return op.active_slot == slot;
                           }),
            active_decode_plan->pre_ops.end());
    }

    if (req.in_flight_mid_save_ckpt >= 0) {
        gdn_pool_.free(req.in_flight_mid_save_ckpt);
        req.in_flight_mid_save_ckpt = -1;
        req.in_flight_mid_save_pos = 0;
    }
    if (req.in_flight_save_ckpt >= 0) {
        gdn_pool_.free(req.in_flight_save_ckpt);
        req.in_flight_save_ckpt = -1;
    }
    if (req.rolling_ckpt_slot >= 0) {
        gdn_pool_.free(req.rolling_ckpt_slot);
        req.rolling_ckpt_slot = -1;
        req.rolling_ckpt_pos = 0;
    }

    // Unlock committed Radix prefix (keeping it cached in RadixTree so victim can resume fast).
    if (req.locked_node_id != kInvalidNodeId) {
        radix_.unlock_path(req.locked_node_id);
        req.locked_node_id = kInvalidNodeId;
    }

    // Free uncommitted/active KV pages and active slot.
    kv_alloc_.decref_many(req.allocated_pages);
    req.allocated_pages.clear();
    req.block_table.clear();
    if (req.active_slot >= 0) {
        active_pool_.free(req.active_slot);
        req.active_slot = -1;
    }

    // Re-queue at front of waiting_ so it resumes promptly with all tokens generated so far.
    PendingRequest resumed;
    resumed.request_id = req.request_id;
    resumed.prompt_tokens = std::move(req.all_tokens);
    resumed.page_vision_hashes = std::move(req.page_vision_hashes);
    if (!resumed.page_vision_hashes.empty()) {
        resumed.page_vision_hashes.resize((resumed.prompt_tokens.size() + kPageSize - 1) / kPageSize, 0);
    }
    resumed.original_prompt_tokens = req.original_prompt_tokens;
    resumed.max_new_tokens = req.max_new_tokens;
    resumed.sampling = req.sampling;
    resumed.stop_tokens = std::move(req.stop_tokens);
    resumed.allow_prefix_reuse = req.allow_prefix_reuse;
    resumed.enable_dflash = req.enable_dflash;
    resumed.enable_lookup = req.enable_lookup;
    resumed.rope_delta = req.rope_delta;
    resumed.has_vision = req.has_vision;
    resumed.priority = req.priority;
    resumed.generated_tokens = std::move(req.generated_tokens);
    resumed.resumed_from_preemption = true;
    resumed.initial_matched_tokens = req.initial_matched_tokens;

    waiting_.push_front(std::move(resumed));
    ++metrics_.preemptions_total;
}

bool Scheduler::preempt_victim(std::uint64_t protected_request_id, StepPlan* active_decode_plan) {
    // Prefer preempting the newest/lowest-progress prefilling request first, then newest/lowest-
    // progress decoding request (excluding the protected requester).
    std::uint64_t victim_id = 0;
    std::uint64_t best_admit_seq = 0;
    std::size_t min_progress = std::numeric_limits<std::size_t>::max();
    bool victim_is_prefill = false;

    for (const auto& [id, req] : running_) {
        if (id == protected_request_id) {
            continue;
        }
        const bool is_prefill = !req.is_decoding;
        const std::size_t progress =
            req.is_decoding ? req.generated_tokens.size() : static_cast<std::size_t>(req.prefill_pos);
        if (victim_id == 0 || (is_prefill && !victim_is_prefill) ||
            (is_prefill == victim_is_prefill &&
             (req.admit_seq > best_admit_seq ||
              (req.admit_seq == best_admit_seq && progress < min_progress)))) {
            victim_id = id;
            victim_is_prefill = is_prefill;
            best_admit_seq = req.admit_seq;
            min_progress = progress;
        }
    }

    if (victim_id == 0) {
        return false;
    }
    preempt_request(victim_id, active_decode_plan);
    return true;
}

bool Scheduler::ensure_kv_pages_for_request(RunningRequest& requester, std::size_t needed,
                                            StepPlan* active_decode_plan) {
    if (needed == 0 || kv_alloc_.free_pages() >= needed) {
        return true;
    }
    radix_.evict_kv_pages(needed);
    while (kv_alloc_.free_pages() < needed) {
        if (!preempt_victim(requester.request_id, active_decode_plan)) {
            // At a split without an earlier checkpoint the request can own
            // private copies of pages also pinned by its radix lock. Resume
            // from the newer checkpoint to reclaim them. Requiring progress
            // beyond the last match bounds retries, even for an oversized job.
            if (requester.block_table.size() + needed <= kv_alloc_.capacity_pages() &&
                requester.committed_tokens > requester.matched_tokens &&
                requester.committed_tokens < requester.all_tokens.size()) {
                preempt_request(requester.request_id, active_decode_plan);
            } else {
                release_running_request(requester.request_id, FinishReason::ContextCapacity);
            }
            return false;
        }
        if (kv_alloc_.free_pages() < needed) {
            radix_.evict_kv_pages(needed);
        }
    }
    return kv_alloc_.free_pages() >= needed;
}

// A branch just before a checkpoint can strand almost a full interval.
// Check only the suffix beyond the pinned prefix. Keep one private token
// for each request and avoid an extra save for short or fully shared work.
std::uint32_t Scheduler::shared_prefill_end(const RunningRequest& owner, std::uint32_t end,
                                            bool& out_shared_boundary) const {
    out_shared_boundary = false;
    const auto start = owner.committed_tokens;
    if (owner.has_vision || owner.rope_delta != 0) {
        return end;
    }
    constexpr auto page = static_cast<std::uint32_t>(kPageSize);
    const bool serial_branch_in_chunk =
        owner.common_tokens > owner.prefill_pos && owner.common_tokens <= end &&
        owner.common_tokens >= start + kMinBranchCheckpointTokens;
    auto shared = serial_branch_in_chunk ? owner.common_tokens : start;
    bool has_concurrent_split = false;

    if (end - start > kPackedShortPrefillMaxTokens) {
        for (auto id : prefilling_) {
            const auto& dst = running_.at(id);
            if (id == owner.request_id || !dst.can_follow(owner, owner.locked_node_id) ||
                dst.prompt_tokens.size() <= owner.prefill_pos) continue;
            const auto limit = std::min({end, static_cast<std::uint32_t>(owner.prompt_tokens.size() - 1),
                                         static_cast<std::uint32_t>(dst.prompt_tokens.size() - 1)});
            const auto mismatch = std::mismatch(owner.prompt_tokens.begin() + start,
                                                owner.prompt_tokens.begin() + limit,
                                                dst.prompt_tokens.begin() + start);
            const auto length = static_cast<std::uint32_t>(mismatch.first - owner.prompt_tokens.begin());
            if (length == end) return end;
            const auto aligned = length / page * page;
            if (aligned >= start + kPackedShortPrefillMaxTokens && aligned > shared) {
                shared = aligned;
                has_concurrent_split = true;
            }
        }
    }

    if (shared > owner.prefill_pos &&
        (has_concurrent_split || serial_branch_in_chunk)) {
        out_shared_boundary = true;
        return shared;
    }
    return end;
}

StepPlan Scheduler::build_prefill_step(const NeedsVisionSlice& vision) {
    while (!prefilling_.empty() && running_.find(prefilling_.front()) == running_.end()) {
        prefilling_.pop_front();
    }
    if (prefilling_.empty()) {
        StepPlan idle;
        idle.kind = StepPlan::Kind::Idle;
        idle.step_id = ++step_id_;
        ++metrics_.idle_steps;
        return idle;
    }

    const std::uint32_t interval = static_cast<std::uint32_t>(config_.checkpoint_interval);
    const std::uint32_t long_chunk_cap = effective_long_prefill_chunk_size();
    struct ChunkBounds {
        std::uint32_t start_pos = 0;
        std::uint32_t remaining = 0;
        std::uint32_t chunk_len = 0;
        std::uint32_t end_pos = 0;
        std::uint32_t aligned_prompt_end = 0;
        std::uint32_t pre_prompt_end_ckpt = 0;
        std::uint32_t branch_ckpt = 0;
        std::uint32_t in_pass_ckpt_pos = 0;
        bool is_final = false;
        bool shared_boundary = false;
        std::size_t current_pages = 0;
        std::size_t target_pages = 0;
        std::size_t needed_pages = 0;
    };
    auto compute_bounds = [&](const RunningRequest& req, std::uint32_t chunk_cap,
                              bool look_for_branch = false) -> ChunkBounds {
        ChunkBounds b;
        const std::uint32_t prompt_len = static_cast<std::uint32_t>(req.prompt_tokens.size());
        const std::uint32_t total_uncached =
            (prompt_len > req.matched_tokens) ? (prompt_len - req.matched_tokens) : 0u;
        b.start_pos = req.prefill_pos;
        b.remaining = prompt_len - b.start_pos;
        b.aligned_prompt_end = (prompt_len / static_cast<std::uint32_t>(kPageSize)) *
                               static_cast<std::uint32_t>(kPageSize);
        const bool allow_prompt_split =
            req.allow_prefix_reuse &&
            prompt_len >= static_cast<std::uint32_t>(config_.min_prompt_split_tokens) &&
            total_uncached >= static_cast<std::uint32_t>(config_.min_uncached_prompt_split_tokens);
        // Only split at A-64 when L is an exact multiple of 64 (so an exact-length replay
        // with reserve_last_token=true can still cache-hit through A-64). When L % 64 != 0,
        // aligned_prompt_end (A) already serves replays and follow-up turns without causing a
        // phantom triple-chunk split on warm turns.
        b.pre_prompt_end_ckpt =
            (allow_prompt_split &&
             b.aligned_prompt_end == prompt_len &&
             b.aligned_prompt_end >= 2u * static_cast<std::uint32_t>(kPageSize) &&
             (b.aligned_prompt_end - static_cast<std::uint32_t>(kPageSize)) > req.matched_tokens)
                ? (b.aligned_prompt_end - static_cast<std::uint32_t>(kPageSize))
                : 0u;

        // Checkpoint an observed RadixTree divergence >= 256 tokens past matched_tokens when
        // near aligned_prompt_end (or on short/batched prefills where shared_prefill_end doesn't
        // run). For multi-chunk long prefills, shared_prefill_end handles arbitrary <4K branch
        // points while letting concurrent full-chunk followers keep full chunks unsplit.
        if (allow_prompt_split && b.aligned_prompt_end < prompt_len && !req.has_vision &&
            req.rope_delta == 0 && req.common_tokens < b.aligned_prompt_end &&
            req.common_tokens >= req.matched_tokens + kMinBranchCheckpointTokens &&
            (!look_for_branch ||
             b.aligned_prompt_end - req.common_tokens <= kPackedShortPrefillMaxTokens)) {
            b.branch_ckpt = req.common_tokens;
        }

        b.chunk_len = std::min<std::uint32_t>(b.remaining, chunk_cap);
        if (req.allow_prefix_reuse) {
            // Anchor checkpoint cadence to req.last_ckpt_pos so warm chunks are never sliced at
            // an arbitrary absolute modulus that wouldn't even trigger a checkpoint save.
            const std::uint32_t since_ckpt =
                (b.start_pos >= req.last_ckpt_pos) ? (b.start_pos - req.last_ckpt_pos) : 0u;
            const std::uint32_t next_ckpt_boundary =
                req.last_ckpt_pos + ((since_ckpt / interval) + 1u) * interval;
            if (b.start_pos + b.chunk_len > next_ckpt_boundary) {
                b.chunk_len = next_ckpt_boundary - b.start_pos;
            }
        }
        if (b.branch_ckpt > 0 && b.start_pos < b.branch_ckpt &&
            b.start_pos + b.chunk_len > b.branch_ckpt) {
            b.chunk_len = b.branch_ckpt - b.start_pos;
        }
        b.end_pos = b.start_pos + b.chunk_len;
        if (look_for_branch && allow_prompt_split) {
            bool shared_boundary = false;
            const auto shared = shared_prefill_end(req, b.end_pos, shared_boundary);
            b.shared_boundary = shared_boundary;
            b.end_pos = shared;
            b.chunk_len = b.end_pos - b.start_pos;
        }
        // Save prompt-end aligned checkpoints (pre_prompt_end_ckpt on L%64==0 or
        // aligned_prompt_end on L%64!=0) IN-PASS inside the single trunk chunk instead of
        // splitting off a separate 1..64 token tail pass!
        if (allow_prompt_split) {
            if (b.pre_prompt_end_ckpt > b.start_pos && b.pre_prompt_end_ckpt < b.end_pos &&
                b.pre_prompt_end_ckpt > req.last_ckpt_pos) {
                b.in_pass_ckpt_pos = b.pre_prompt_end_ckpt;
            } else if (b.aligned_prompt_end > b.start_pos && b.aligned_prompt_end < b.end_pos &&
                       b.aligned_prompt_end < prompt_len &&
                       b.aligned_prompt_end > req.last_ckpt_pos) {
                b.in_pass_ckpt_pos = b.aligned_prompt_end;
            }
        }
        b.is_final = (b.end_pos == prompt_len);
        b.current_pages = req.block_table.size();
        b.target_pages =
            (static_cast<std::size_t>(b.end_pos) + static_cast<std::size_t>(kPageSize) - 1u) /
            static_cast<std::size_t>(kPageSize);
        b.needed_pages =
            (b.target_pages > b.current_pages) ? (b.target_pages - b.current_pages) : 0u;
        return b;
    };

    auto is_packable = [&](const RunningRequest& req, const ChunkBounds& b) -> bool {
        if (req.has_vision || !req.page_vision_hashes.empty() || req.rope_delta != 0 ||
            b.remaining == 0u) return false;
        if (b.is_final && b.remaining <= kPackedShortPrefillMaxTokens) return true;
        // A medium cached continuation can fill half a chunk without taking
        // short-request priority or forcing a split of a cold prefill.
        if (req.matched_tokens == 0u || config_.short_prefill_threshold == 0) return false;
        const auto limit = std::max(std::min(kPackedShortPrefillMaxTokens,
                                             static_cast<std::uint32_t>(config_.short_prefill_threshold)),
                                    long_chunk_cap / 2);
        return req.prompt_tokens.size() - req.matched_tokens <= limit;
    };

    auto populate_chunk_plan = [&](RunningRequest& req, const ChunkBounds& b,
                                   std::vector<std::int32_t> delta_pages,
                                   StepPlan& plan, std::int32_t b_begin = 0,
                                   std::int32_t b_end = dims::kLayers) -> StepPlan::PrefillChunkPlan {
        StepPlan::PrefillChunkPlan cp;
        const bool is_first_slice = (b_begin == 0);
        const bool is_last_slice  = (b_end >= dims::kLayers);

        if (is_first_slice) {
            if (req.pending_restore_ckpt >= 0) {
                plan.pre_ops.push_back(StepPlan::CheckpointOp{
                    StepPlan::CheckpointOp::Restore,
                    req.active_slot,
                    req.pending_restore_ckpt,
                    req.enable_dflash ? dflash_tips_.lookup(req.locked_node_id) : -1,
                });
                req.pending_restore_ckpt = -1;
            } else if (b.start_pos == 0 && !req.has_run_any_step) {
                cp.reset_active_slot = true;
            }
        }

        if (req.allow_prefix_reuse && b.in_pass_ckpt_pos > b.start_pos &&
            b.in_pass_ckpt_pos < b.end_pos && b.in_pass_ckpt_pos > req.last_ckpt_pos &&
            ((b.in_pass_ckpt_pos - b.start_pos) & 15u) == 0u) {
            const std::int32_t mid_ckpt = alloc_ckpt_slot_with_eviction();
            if (mid_ckpt >= 0) {
                cp.in_pass_ckpt_offset = b.in_pass_ckpt_pos - b.start_pos;
                cp.in_pass_ckpt_slot = mid_ckpt;
                req.in_flight_mid_save_ckpt = mid_ckpt;
                req.in_flight_mid_save_pos = b.in_pass_ckpt_pos;
            }
        }

        const bool at_aligned_boundary = (b.end_pos % static_cast<std::uint32_t>(kPageSize)) == 0;
        const bool reached_interval = (b.end_pos - req.last_ckpt_pos) >= interval;
        const bool at_pre_prompt_end =
            (b.pre_prompt_end_ckpt > 0 && b.end_pos == b.pre_prompt_end_ckpt);
        const bool at_branch_ckpt = (b.branch_ckpt > 0 && b.end_pos == b.branch_ckpt);
        const bool at_aligned_prompt_end = (b.end_pos == b.aligned_prompt_end && b.end_pos > 0);
        const bool want_ckpt =
            req.allow_prefix_reuse && at_aligned_boundary && b.end_pos > req.last_ckpt_pos &&
            (reached_interval || at_pre_prompt_end || at_branch_ckpt || at_aligned_prompt_end ||
             b.shared_boundary);

        if (is_last_slice) {
            if (want_ckpt) {
                const std::int32_t ckpt_slot = alloc_ckpt_slot_with_eviction();
                if (ckpt_slot >= 0) {
                    plan.post_ops.push_back(StepPlan::CheckpointOp{
                        StepPlan::CheckpointOp::Save,
                        req.active_slot,
                        ckpt_slot,
                        -1,
                    });
                    req.in_flight_save_ckpt = ckpt_slot;
                    req.in_flight_save_pos = b.end_pos;
                }
            }
            req.slice_should_save_ckpt = false;
            req.slice_save_pos = 0;
        } else {
            // Defer checkpoint slot allocation & Save op until final slice (b_end == kLayers)
            // so mid-chunk cancellation/preemption never saves half-updated GDP state.
            req.slice_start_pos = b.start_pos;
            req.slice_end_pos = b.end_pos;
            req.slice_is_final_chunk = b.is_final;
            req.slice_should_save_ckpt = want_ckpt;
            req.slice_save_pos = want_ckpt ? b.end_pos : 0u;
        }

        cp.active_slot = req.active_slot;
        cp.request_id = req.request_id;
        cp.start_pos = b.start_pos;
        cp.tokens.assign(
            req.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(b.start_pos),
            req.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(b.end_pos));

        const std::size_t chunk_first_page = b.start_pos / static_cast<std::size_t>(kPageSize);
        cp.kv_pages_for_chunk.assign(
            req.block_table.begin() + static_cast<std::ptrdiff_t>(chunk_first_page),
            req.block_table.begin() + static_cast<std::ptrdiff_t>(b.target_pages));

        if (!is_first_slice) {
            cp.block_table_offset = static_cast<std::uint32_t>(req.block_table.size());
            cp.block_table_delta.clear();
        } else if (req.needs_full_block_table_sync) {
            cp.block_table_offset = 0;
            cp.block_table_delta = req.block_table;
        } else {
            cp.block_table_offset = static_cast<std::uint32_t>(b.current_pages);
            cp.block_table_delta = std::move(delta_pages);
        }

        cp.is_final_chunk = b.is_final;
        cp.resumes_decode = b.is_final && !req.generated_tokens.empty();
        if (b.is_final && req.sampling.repetition_penalty != 1.0F) {
            cp.repetition_prompt.assign(req.prompt_tokens.begin(),
                                        req.prompt_tokens.begin() + req.original_prompt_tokens);
        }
        if (b.is_final && (req.sampling.presence_penalty != 0 || req.sampling.frequency_penalty != 0 ||
                           req.sampling.repetition_penalty != 1.0F)) {
            cp.penalty_history = req.generated_tokens;
        }
        cp.history_prev1 =
            (b.start_pos >= 1u) ? req.prompt_tokens[b.start_pos - 1u] : dims::kEosToken;
        cp.history_prev2 =
            (b.start_pos >= 2u) ? req.prompt_tokens[b.start_pos - 2u] : dims::kEosToken;
        cp.rope_delta = req.rope_delta;
        cp.enable_dflash = req.enable_dflash;
        cp.sampling = req.sampling;
        cp.block_begin = b_begin;
        cp.block_end = b_end;

        req.in_flight_end_pos = b.end_pos;
        req.in_flight_final_chunk = b.is_final;
        req.in_flight_block_begin = b_begin;
        req.in_flight_block_end = b_end;
        return cp;
    };

    // Resume an in-progress block-sliced prefill chunk before starting any new chunk or batch.
    if (slice_owner_ != 0) {
        auto sit = running_.find(slice_owner_);
        if (sit != running_.end() && sit->second.slice_next_block > 0) {
            RunningRequest& req = sit->second;
            const std::int32_t b_begin = req.slice_next_block;
            const std::uint32_t chunk_len = req.slice_end_pos - req.slice_start_pos;
            const std::int32_t b_end =
                choose_slice_end(b_begin, chunk_len, req.slice_end_pos, req.slice_is_final_chunk);

            StepPlan plan;
            plan.kind = StepPlan::Kind::PrefillChunk;
            plan.step_id = ++step_id_;

            StepPlan::PrefillChunkPlan cp;
            cp.active_slot = req.active_slot;
            cp.request_id = req.request_id;
            cp.start_pos = req.slice_start_pos;
            cp.tokens.assign(
                req.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(req.slice_start_pos),
                req.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(req.slice_end_pos));
            const std::size_t chunk_first_page =
                req.slice_start_pos / static_cast<std::size_t>(kPageSize);
            const std::size_t target_pages =
                (static_cast<std::size_t>(req.slice_end_pos) + static_cast<std::size_t>(kPageSize) -
                 1u) /
                static_cast<std::size_t>(kPageSize);
            cp.kv_pages_for_chunk.assign(
                req.block_table.begin() + static_cast<std::ptrdiff_t>(chunk_first_page),
                req.block_table.begin() + static_cast<std::ptrdiff_t>(target_pages));
            cp.block_table_offset = static_cast<std::uint32_t>(req.block_table.size());
            cp.is_final_chunk = req.slice_is_final_chunk;
            cp.resumes_decode = req.slice_is_final_chunk && !req.generated_tokens.empty();
            if (req.slice_is_final_chunk && req.sampling.repetition_penalty != 1.0F) {
                cp.repetition_prompt.assign(
                    req.prompt_tokens.begin(),
                    req.prompt_tokens.begin() + req.original_prompt_tokens);
            }
            if (req.slice_is_final_chunk &&
                (req.sampling.presence_penalty != 0 || req.sampling.frequency_penalty != 0 ||
                 req.sampling.repetition_penalty != 1.0F)) {
                cp.penalty_history = req.generated_tokens;
            }
            cp.history_prev1 = (req.slice_start_pos >= 1u)
                                   ? req.prompt_tokens[req.slice_start_pos - 1u]
                                   : dims::kEosToken;
            cp.history_prev2 = (req.slice_start_pos >= 2u)
                                   ? req.prompt_tokens[req.slice_start_pos - 2u]
                                   : dims::kEosToken;
            cp.rope_delta = req.rope_delta;
            cp.enable_dflash = req.enable_dflash;
            cp.sampling = req.sampling;
            if (req.in_flight_mid_save_ckpt >= 0 && req.in_flight_mid_save_pos > req.slice_start_pos) {
                cp.in_pass_ckpt_offset = req.in_flight_mid_save_pos - req.slice_start_pos;
                cp.in_pass_ckpt_slot = req.in_flight_mid_save_ckpt;
            }
            cp.block_begin = b_begin;
            cp.block_end = b_end;

            if (b_end >= dims::kLayers && req.slice_should_save_ckpt) {
                const std::int32_t ckpt_slot = alloc_ckpt_slot_with_eviction();
                if (ckpt_slot >= 0) {
                    plan.post_ops.push_back(StepPlan::CheckpointOp{
                        StepPlan::CheckpointOp::Save,
                        req.active_slot,
                        ckpt_slot,
                        -1,
                    });
                    req.in_flight_save_ckpt = ckpt_slot;
                    req.in_flight_save_pos = req.slice_save_pos;
                }
            }

            req.in_flight_end_pos = req.slice_end_pos;
            req.in_flight_final_chunk = req.slice_is_final_chunk;
            req.in_flight_block_begin = b_begin;
            req.in_flight_block_end = b_end;

            plan.prefill = std::move(cp);
            step_in_flight_ = true;
            in_flight_kind_ = StepPlan::Kind::PrefillChunk;
            in_flight_prefill_req_ = req.request_id;
            ++metrics_.prefill_steps;
            return plan;
        }
        slice_owner_ = 0;
    }

    // Pack short text prompts and warm tails up to the active chunk budget (full 2048 when
    // idle; when layer-sliced prefill is active with live decoders, still allow packing tiny
    // short-context bursts <=256 tokens so multi-user short arrivals join decode in one step
    // instead of serializing behind per-slice decode bursts).
    const bool sliced_active = (config_.layer_sliced_prefill_blocks > 0 && !decoding_.empty());
    if (!sliced_active || config_.target_p95_itl_ms > 0.0f) {
        const std::uint32_t batch_token_cap =
            sliced_active ? std::min<std::uint32_t>(long_chunk_cap, 256u) : long_chunk_cap;
        const auto front_it = running_.find(prefilling_.front());
        if (front_it != running_.end()) {
            const ChunkBounds front_b = compute_bounds(front_it->second, batch_token_cap);
            // Only short requests may spend a whole packed chunk out of turn.
            const bool warm_turn = deferred_prefill_ != 0 &&
                                   front_it->second.prefill_class == PrefillClass::Warm;
            const bool front_short_ok =
                !sliced_active ||
                (front_it->second.prefill_class == PrefillClass::Short && front_b.is_final &&
                 front_b.end_pos <= 4096u);
            if (!warm_turn && front_short_ok && is_packable(front_it->second, front_b)) {
                struct BatchCandidate {
                    std::uint64_t req_id = 0;
                    ChunkBounds bounds{};
                };
                std::vector<BatchCandidate> candidates;
                candidates.reserve(kPackedShortPrefillMaxReqs);
                std::uint32_t active_batch_cap = batch_token_cap;
                std::uint32_t total_tokens = 0;
                std::size_t total_needed_pages = 0;
                for (std::uint64_t cid : prefilling_) {
                    auto cit = running_.find(cid);
                    if (cit == running_.end()) continue;
                    std::uint32_t cand_cap = active_batch_cap;
                    if (!decoding_.empty() && config_.mixed_prefill_chunk_size > 0) {
                        cand_cap = deep_context_mixed_cap(cit->second.prefill_pos, cand_cap);
                    }
                    const ChunkBounds cb = compute_bounds(cit->second, cand_cap);
                    if (sliced_active &&
                        (cit->second.prefill_class != PrefillClass::Short || !cb.is_final ||
                         cb.end_pos > 4096u)) {
                        continue;
                    }
                    if (!is_packable(cit->second, cb)) continue;
                    if (candidates.size() >= kPackedShortPrefillMaxReqs) break;
                    if (total_tokens + cb.chunk_len > cand_cap) {
                        continue;
                    }
                    active_batch_cap = cand_cap;
                    total_tokens += cb.chunk_len;
                    total_needed_pages += cb.needed_pages;
                    candidates.push_back(BatchCandidate{cid, cb});
                }
                if (candidates.size() >= 2u) {
                    if (kv_alloc_.free_pages() < total_needed_pages) {
                        radix_.evict_kv_pages(total_needed_pages);
                    }
                    const std::size_t avail_pages = kv_alloc_.free_pages();
                    std::size_t fit_count = 0;
                    std::size_t used_pages = 0;
                    for (const auto& c : candidates) {
                        if (used_pages + c.bounds.needed_pages > avail_pages) break;
                        used_pages += c.bounds.needed_pages;
                        ++fit_count;
                    }
                    if (fit_count >= 2u) {
                        candidates.resize(fit_count);
                        StepPlan plan;
                        plan.kind = StepPlan::Kind::PrefillBatch;
                        plan.step_id = ++step_id_;
                        plan.prefill_batch.reserve(candidates.size());
                        in_flight_prefill_batch_reqs_.clear();
                        in_flight_prefill_batch_reqs_.reserve(candidates.size());

                        for (const auto& c : candidates) {
                            RunningRequest& req = running_.at(c.req_id);
                            std::vector<std::int32_t> delta_pages;
                            if (c.bounds.needed_pages > 0) {
                                if (!kv_alloc_.alloc_n(c.bounds.needed_pages, delta_pages)) {
                                    throw std::logic_error(
                                        "Scheduler::build_prefill_step: batch alloc_n failed");
                                }
                                req.block_table.insert(req.block_table.end(), delta_pages.begin(),
                                                       delta_pages.end());
                                req.allocated_pages.insert(req.allocated_pages.end(),
                                                           delta_pages.begin(), delta_pages.end());
                            }
                            plan.prefill_batch.push_back(
                                populate_chunk_plan(req, c.bounds, std::move(delta_pages), plan));
                            in_flight_prefill_batch_reqs_.push_back(req.request_id);
                        }

                        step_in_flight_ = true;
                        in_flight_kind_ = StepPlan::Kind::PrefillBatch;
                        in_flight_prefill_req_ = 0;
                        ++metrics_.prefill_steps;
                        return plan;
                    }
                }
            }
        }
    }

    while (!prefilling_.empty()) {
        const std::uint64_t req_id = prefilling_.front();
        auto it = running_.find(req_id);
        if (it == running_.end()) {
            prefilling_.pop_front();
            continue;
        }
        RunningRequest& req = it->second;
        const std::uint32_t prompt_len = static_cast<std::uint32_t>(req.prompt_tokens.size());
        const std::uint32_t total_uncached =
            (prompt_len > req.matched_tokens) ? (prompt_len - req.matched_tokens) : 0u;
        const bool is_short =
            config_.short_prefill_threshold > 0 &&
            total_uncached <= static_cast<std::uint32_t>(config_.short_prefill_threshold);
        const ChunkBounds b = compute_bounds(req, long_chunk_cap, !is_short);
        if (req.has_vision && vision) {
            StepPlan slice;
            slice.prefill.request_id = req_id;
            slice.prefill.start_pos  = b.start_pos;
            slice.prefill.tokens.assign(req.prompt_tokens.begin() + b.start_pos,
                                        req.prompt_tokens.begin() + b.end_pos);
            if (vision(slice.prefill)) {
                vision_owner_ = req_id;
                slice.kind = StepPlan::Kind::VisionSlice;
                slice.step_id = ++step_id_;
                return slice;
            }
        }

        if (!ensure_kv_pages_for_request(req, b.needed_pages, nullptr)) continue;

        std::vector<std::int32_t> delta_pages;
        if (b.needed_pages > 0) {
            if (!kv_alloc_.alloc_n(b.needed_pages, delta_pages)) {
                throw std::logic_error("Scheduler::build_prefill_step: alloc_n failed unexpectedly");
            }
            req.block_table.insert(req.block_table.end(), delta_pages.begin(), delta_pages.end());
            req.allocated_pages.insert(req.allocated_pages.end(), delta_pages.begin(),
                                       delta_pages.end());
        }

        const std::int32_t b_end = choose_slice_end(0, b.chunk_len, b.end_pos, b.is_final);

        StepPlan plan;
        plan.kind = StepPlan::Kind::PrefillChunk;
        plan.step_id = ++step_id_;
        plan.prefill = populate_chunk_plan(req, b, std::move(delta_pages), plan, 0, b_end);
        if (b_end < dims::kLayers) {
            slice_owner_ = req.request_id;
        }

        step_in_flight_ = true;
        in_flight_kind_ = StepPlan::Kind::PrefillChunk;
        in_flight_prefill_req_ = req.request_id;
        ++metrics_.prefill_steps;
        return plan;
    }

    StepPlan idle;
    idle.kind = StepPlan::Kind::Idle;
    idle.step_id = ++step_id_;
    ++metrics_.idle_steps;
    return idle;
}

StepPlan Scheduler::build_decode_step() {
    StepPlan plan;
    plan.kind = StepPlan::Kind::DecodeBatch;
    plan.step_id = ++step_id_;

    const int active_dec = static_cast<int>(decoding_.size());
    std::uint32_t max_ctx_pos = 0u;
    for (std::uint64_t req_id : decoding_) {
        const auto it = running_.find(req_id);
        if (it != running_.end() && it->second.is_decoding) {
            max_ctx_pos = std::max(max_ctx_pos, it->second.pos);
        }
    }
    const int batch_spec_width =
        select_batch_spec_width(active_dec, config_.default_spec_width, max_ctx_pos);
    const std::uint32_t interval = static_cast<std::uint32_t>(config_.checkpoint_interval);

    // Snapshot candidate IDs because preemption may remove another request from decoding_.
    const std::vector<std::uint64_t> candidates = decoding_;
    in_flight_decode_reqs_.clear();

    // Phase 1: Ensure KV page capacity (evicting / preempting if needed) and allocate delta pages
    // before emitting any periodic CheckpointOp::Save into plan.pre_ops, so preemption can never
    // orphan a committed checkpoint op.
    struct PlannedDecode {
        std::uint64_t request_id = 0;
        int spec_width = 1;
        std::uint32_t block_table_offset = 0;
        std::vector<std::int32_t> delta_pages;
    };
    std::vector<PlannedDecode> planned;
    planned.reserve(candidates.size());

    for (std::uint64_t req_id : candidates) {
        auto it = running_.find(req_id);
        if (it == running_.end() || !it->second.is_decoding) {
            continue;
        }
        RunningRequest& req = it->second;

        // Clamp spec_width so we land cleanly on the next checkpoint_interval boundary when close
        // and never overshoot max_new_tokens or per-request cap (e.g., thinking budget / control).
        int spec_width = (req.enable_dflash || req.enable_lookup) ? batch_spec_width : 1;
        if (req.max_spec_width_override > 0) {
            spec_width = std::min(spec_width, req.max_spec_width_override);
        }
        if (req.max_new_tokens > 0) {
            const std::uint32_t rem_out =
                (req.max_new_tokens > req.generated_tokens.size())
                    ? (req.max_new_tokens - static_cast<std::uint32_t>(req.generated_tokens.size()))
                    : 1u;
            spec_width = std::min<int>(spec_width, static_cast<int>(rem_out));
        }
        if (req.allow_prefix_reuse && gdn_pool_.capacity() > 0 && interval > 0u) {
            // Clamp spec_width only at checkpoint_interval boundaries (4K) rather than every
            // 64-tok page so B > 1 batches never suffer staggered page-boundary width clamping;
            // rolling 64-tok gen_end saves still fire opportunistically when pos % 64 == 0 lands.
            const std::uint32_t next_ckpt = ((req.pos / interval) + 1u) * interval;
            if (req.pos + static_cast<std::uint32_t>(spec_width) > next_ckpt) {
                spec_width = static_cast<int>(next_ckpt - req.pos);
            }
        }
        if (spec_width < 1) {
            spec_width = 1;
        }

        // BatchStepRunner coalesces mixed spec_widths into the active verify width <= batch_spec_width
        // (whenever context permits), so ensure KV pages cover the full coalesced span.
        const int batch_bucket_width = std::clamp(batch_spec_width, 1, 8);
        const int bucket_width       = std::clamp(spec_width, 1, 8);
        const bool fits_batch_bucket =
            (batch_spec_width > 1) &&
            (config_.max_context == 0u ||
             req.pos + static_cast<std::uint32_t>(batch_bucket_width) <= config_.max_context);
        const int alloc_bucket_width =
            fits_batch_bucket ? std::max(bucket_width, batch_bucket_width) : bucket_width;
        const std::size_t current_pages = req.block_table.size();
        const std::size_t max_end_pos =
            static_cast<std::size_t>(req.pos) + static_cast<std::size_t>(alloc_bucket_width);
        const std::size_t target_pages =
            (max_end_pos + static_cast<std::size_t>(kPageSize) - 1u) /
            static_cast<std::size_t>(kPageSize);
        const std::size_t needed_pages =
            (target_pages > current_pages) ? (target_pages - current_pages) : 0u;

        if (!ensure_kv_pages_for_request(req, needed_pages, &plan)) continue;

        // Re-fetch iterator after potential preemption mutations to running_.
        it = running_.find(req_id);
        if (it == running_.end()) {
            continue;
        }
        RunningRequest& live_req = it->second;

        std::vector<std::int32_t> delta_pages;
        if (needed_pages > 0) {
            if (!kv_alloc_.alloc_n(needed_pages, delta_pages)) {
                throw std::logic_error("Scheduler::build_decode_step: alloc_n failed unexpectedly");
            }
            live_req.block_table.insert(live_req.block_table.end(), delta_pages.begin(),
                                        delta_pages.end());
            live_req.allocated_pages.insert(live_req.allocated_pages.end(), delta_pages.begin(),
                                            delta_pages.end());
        }

        planned.push_back(PlannedDecode{
            live_req.request_id,
            spec_width,
            static_cast<std::uint32_t>(current_pages),
            std::move(delta_pages),
        });
    }

    // Phase 2: Build DecodeEntry list and emit periodic Level-3 checkpoint saves for all
    // surviving requests (none of which can be preempted now).
    for (auto& p : planned) {
        auto it = running_.find(p.request_id);
        if (it == running_.end() || !it->second.is_decoding) {
            // Victim was preempted later in Phase 1; its allocated_pages were already freed.
            continue;
        }
        RunningRequest& live_req = it->second;

        if (live_req.allow_prefix_reuse && live_req.pos > live_req.last_ckpt_pos &&
            (live_req.pos % static_cast<std::uint32_t>(kPageSize)) == 0 &&
            ((live_req.pos % interval) == 0 ||
             (live_req.pos - live_req.last_ckpt_pos) >= interval)) {
            if (live_req.rolling_ckpt_slot >= 0 && live_req.rolling_ckpt_pos == live_req.pos) {
                const std::int32_t ckpt_slot = live_req.rolling_ckpt_slot;
                live_req.rolling_ckpt_slot = -1;
                live_req.rolling_ckpt_pos = 0;
                (void)commit_segment_to_radix(live_req, live_req.pos, ckpt_slot,
                                              /*attach_dflash_tip=*/false, nullptr);
            } else {
                const std::int32_t ckpt_slot = alloc_ckpt_slot_with_eviction();
                if (ckpt_slot >= 0) {
                    if (commit_segment_to_radix(live_req, live_req.pos, ckpt_slot,
                                                /*attach_dflash_tip=*/false, nullptr)) {
                        plan.pre_ops.push_back(StepPlan::CheckpointOp{
                            StepPlan::CheckpointOp::Save,
                            live_req.active_slot,
                            ckpt_slot,
                            -1,
                        });
                    }
                }
            }
        }

        StepPlan::DecodeEntry entry;
        entry.active_slot = live_req.active_slot;
        entry.request_id = live_req.request_id;
        entry.pos = live_req.pos;
        entry.last_token = live_req.last_token;
        entry.spec_width = p.spec_width;
        entry.block_table_offset = p.block_table_offset;
        entry.kv_pages_delta = std::move(p.delta_pages);
        entry.sampling = live_req.sampling;
        entry.enable_dflash = live_req.enable_dflash && (batch_spec_width > 1);
        if (++decode_seq_counter_ == 0u) {
            decode_seq_counter_ = 1u;
        }
        entry.seq_step = decode_seq_counter_;
        entry.rope_delta = live_req.rope_delta;

        plan.decode_entries.push_back(std::move(entry));
    }

    if (plan.decode_entries.empty()) {
        plan.kind = StepPlan::Kind::Idle;
        plan.pre_ops.clear();
        plan.post_ops.clear();
        ++metrics_.idle_steps;
        return plan;
    }

    for (const auto& entry : plan.decode_entries) {
        in_flight_decode_reqs_.push_back(entry.request_id);
    }
    step_in_flight_ = true;
    in_flight_kind_ = StepPlan::Kind::DecodeBatch;
    ++metrics_.decode_steps;
    return plan;
}

StepPlan Scheduler::next_step(const NeedsVisionSlice& vision) {
    if (step_in_flight_) {
        throw std::logic_error(
            "Scheduler::next_step: previous step still in flight; call finish_* first");
    }

    reap_cancelled();
    admit_waiting();

    if (prefilling_.empty()) {
        consecutive_decode_steps_ = 0;
        decode_due_ = false;
        deferred_prefill_ = 0;
        prefill_debt_ms_ = 0.0;
        if (!decoding_.empty()) return build_decode_step();
        StepPlan idle;
        idle.kind = StepPlan::Kind::Idle;
        idle.step_id = ++step_id_;
        ++metrics_.idle_steps;
        return idle;
    }
    if (decoding_.empty()) {
        prefill_debt_ms_ = 0.0;
    }

    const int dpr = effective_decode_priority_ratio();
    const bool head_is_tiny_short = [&]() noexcept -> bool {
        if (slice_owner_ != 0 || prefilling_.empty()) return false;
        const auto it = running_.find(prefilling_.front());
        if (it == running_.end()) return false;
        const RunningRequest& h = it->second;
        const std::size_t rem =
            (h.prompt_tokens.size() > h.prefill_pos) ? (h.prompt_tokens.size() - h.prefill_pos) : 0u;
        return h.prefill_class == PrefillClass::Short && rem <= 256u &&
               h.prompt_tokens.size() <= 4096u;
    }();
    const auto need_decode_turn = [&]() noexcept -> bool {
        if (decoding_.empty()) return false;
        if (config_.mixed_decode_share > 0.0f && decode_ms_observed_ && !head_is_tiny_short) {
            // Continuous ms-credit duty cycle + L2-amortized burst floor (>= 4 decode steps when
            // layer slicing is active), capped at max_burst so prefill always makes bounded progress.
            const int min_burst = (config_.layer_sliced_prefill_blocks > 0) ? std::max(dpr, 4) : dpr;
            const int max_burst = std::max(dpr + 6, 12);
            return (consecutive_decode_steps_ < max_burst) &&
                   (consecutive_decode_steps_ < min_burst || prefill_debt_ms_ > 0.0);
        }
        return consecutive_decode_steps_ < dpr;
    };

    // If a block-sliced prefill chunk is paused in PrefillSliceBuffer, interleave DecodeBatch
    // according to the ms-credit duty cycle (or `dpr`), then resume `slice_owner_` (never letting
    // another prefill clobber the shared slice buffer).
    if (slice_owner_ != 0) {
        if (need_decode_turn()) {
            ++consecutive_decode_steps_;
            decode_due_ = false;
            return build_decode_step();
        }
        consecutive_decode_steps_ = 0;
        decode_due_ = false;
        auto sit = std::find(prefilling_.begin(), prefilling_.end(), slice_owner_);
        if (sit != prefilling_.end() && sit != prefilling_.begin()) {
            std::rotate(prefilling_.begin(), sit, sit + 1);
        }
        return build_prefill_step(vision);
    }

    // Let a short burst (including warm hits) jump the queue once. Even a
    // continuous supply must leave a turn for the stream and the skipped head.
    auto next = prefilling_.end();
    if (deferred_prefill_ != 0) {
        // A promoted warm tail can itself span several checkpoint boundaries.
        next = std::find(prefilling_.begin(), prefilling_.end(), deferred_prefill_);
    }
    bool fast = false;
    if (next == prefilling_.end() && (!decode_due_ || decoding_.empty())) {
        // A shared checkpoint must not promote a queued sibling ahead of
        // the request still filling the rest of the same prefix.
        next = std::find_if(prefilling_.begin(), prefilling_.end(), [&](std::uint64_t id) {
            const auto& req = running_.at(id);
            // A warm image can still need the entire encoder. Give newly
            // arrived short text a turn before resuming that image.
            return req.prefill_class == PrefillClass::Short && (!req.has_vision || vision_owner_ == 0);
        });
        if (next == prefilling_.end() && vision_owner_ != 0 &&
            running_.at(vision_owner_).prefill_class == PrefillClass::Short) {
            next = std::find(prefilling_.begin(), prefilling_.end(), vision_owner_);
        }
        // When an active scan can spare two decoder turns, spend one
        // either side of the bypass. Keep the first short batch immediate
        // when there is no unfinished scan.
        const bool can_promote = decoding_.empty() || consecutive_decode_steps_ > 0;
        if (!can_promote && dpr > 1 &&
            next != prefilling_.end() && next != prefilling_.begin() &&
            running_.at(prefilling_.front()).has_run_any_step) {
            next = prefilling_.end();
        }
        // Lend a warm continuation one capped turn behind an unrelated scan.
        if (next == prefilling_.end() && prefilling_.size() > 1 && can_promote) {
            const auto& head = running_.at(prefilling_.front());
            const auto left = head.prompt_tokens.size() - head.prefill_pos;
            if (left > static_cast<std::size_t>(config_.prefill_chunk_size)) {
                next = std::find_if(prefilling_.begin() + 1, prefilling_.end(), [&](auto id) {
                    const auto& r = running_.at(id);
                    return r.prefill_class == PrefillClass::Warm &&
                           r.locked_node_id != head.locked_node_id &&
                           r.prompt_tokens.size() - r.prefill_pos < left / 2;
                });
            }
        }
        fast = next != prefilling_.end();
    }

    if (!fast && need_decode_turn()) {
        ++consecutive_decode_steps_;
        decode_due_ = false;
        return build_decode_step();
    }
    if (vision_owner_ != 0) {
        // The deferred head can itself be another image after a short
        // image was promoted. Do not let it replace an unfinished residual.
        const auto selected = next != prefilling_.end() ? *next : prefilling_.front();
        if (selected != vision_owner_ && running_.at(selected).has_vision) {
            next = std::find(prefilling_.begin(), prefilling_.end(), vision_owner_);
        }
    }
    // A turn before an overtaking prefill counts toward the scan's quota.
    // Always leave a turn for the active stream after the bypass.
    const bool credit = fast && next != prefilling_.begin() && consecutive_decode_steps_ > 0;
    consecutive_decode_steps_ = credit && !decoding_.empty() && dpr > 1 ? 1 : 0;
    decode_due_ = fast && !decoding_.empty();
    deferred_prefill_ = fast && next != prefilling_.begin() ? prefilling_.front() : 0;
    if (next != prefilling_.end() && next != prefilling_.begin()) {
        std::rotate(prefilling_.begin(), next, next + 1);
    }
    return build_prefill_step(vision);
}

bool Scheduler::is_stop_token(const RunningRequest& req, TokenId tok) const noexcept {
    return std::find(req.stop_tokens.begin(), req.stop_tokens.end(), tok) != req.stop_tokens.end();
}

// A request admitted alongside a cold prefill can use each completed checkpoint
// before its first forward. Compare only the new segment and leave at least one
// private token for first-token logits. The tree owns the pages if the producer exits.
void Scheduler::share_prefill_checkpoint(const RunningRequest& owner, RadixNodeId base) {
    if (owner.has_vision || owner.rope_delta != 0 || prefilling_.size() < 2) return;
    const auto* node = radix_.find_node(owner.locked_node_id);
    if (!node || !node->has_checkpoint()) return;
    for (auto id : prefilling_) {
        auto& dst = running_.at(id);
        if (!dst.can_follow(owner, base) || dst.prompt_tokens.size() <= node->depth_tokens) continue;
        const auto start = dst.matched_tokens;
        if (!std::equal(owner.prompt_tokens.begin() + start,
                        owner.prompt_tokens.begin() + node->depth_tokens,
                        dst.prompt_tokens.begin() + start)) continue;
        radix_.extend_match(base, node->id, dst.block_table);
        dst.start_at(node->id, node->depth_tokens, node->gdn_ckpt_slot);
    }
}

void Scheduler::commit_single_prefill_result(const PrefillChunkResult& result) {
    auto it = running_.find(result.request_id);
    if (it == running_.end()) {
        return;
    }
    RunningRequest& req = it->second;

    const std::uint32_t slice_start =
        (req.slice_next_block > 0 || req.in_flight_block_end < dims::kLayers) ? req.slice_start_pos
                                                                               : req.prefill_pos;
    const std::uint32_t slice_len =
        (req.in_flight_end_pos > slice_start) ? (req.in_flight_end_pos - slice_start) : 0u;
    if (result.slice_elapsed_ms > 0.0 && slice_len > 0u) {
        observe_slice_timing(req.in_flight_block_begin, req.in_flight_block_end, slice_len,
                             req.in_flight_end_pos, req.in_flight_final_chunk,
                             result.slice_elapsed_ms);
    }

    req.has_run_any_step = true;
    req.needs_full_block_table_sync = false;

    if (req.in_flight_block_end < dims::kLayers) {
        // Intermediate block slice completed: preserve slice cursor without advancing prefill_pos
        // or committing Radix checkpoints. Cancellation mid-chunk cleanly discards everything.
        if (req.cancelled) {
            release_running_request(result.request_id, FinishReason::Cancelled);
            return;
        }
        req.slice_next_block = req.in_flight_block_end;
        slice_owner_ = req.request_id;
        return;
    }

    // Final slice (or full un-sliced chunk): clear slice cursor and commit progress.
    req.slice_next_block = 0;
    req.slice_should_save_ckpt = false;
    req.slice_save_pos = 0;
    if (slice_owner_ == req.request_id) {
        slice_owner_ = 0;
    }

    req.prefill_pos = req.in_flight_end_pos;
    if (result.retains_vision) {
        vision_owner_ = result.request_id;
    } else if (vision_owner_ == result.request_id) {
        vision_owner_ = 0;
    }
    req.pos = req.in_flight_end_pos;

    // Commit any in-pass mid-chunk checkpoint first, then any post_ops end-of-chunk checkpoint,
    // before checking cancellation so completed chunk work is preserved in the Radix tree.
    if (req.in_flight_mid_save_ckpt >= 0) {
        const std::int32_t ckpt = req.in_flight_mid_save_ckpt;
        const std::uint32_t save_pos = req.in_flight_mid_save_pos;
        req.in_flight_mid_save_ckpt = -1;
        req.in_flight_mid_save_pos = 0;
        const auto base = req.locked_node_id;
        if (commit_segment_to_radix(req, save_pos, ckpt, /*attach_dflash_tip=*/false, nullptr)) {
            share_prefill_checkpoint(req, base);
        }
    }
    if (req.in_flight_save_ckpt >= 0) {
        const std::int32_t ckpt = req.in_flight_save_ckpt;
        const std::uint32_t save_pos = req.in_flight_save_pos;
        req.in_flight_save_ckpt = -1;
        req.in_flight_save_pos = 0;
        const auto base = req.locked_node_id;
        if (commit_segment_to_radix(req, save_pos, ckpt, /*attach_dflash_tip=*/false, nullptr)) {
            share_prefill_checkpoint(req, base);
        }
    }

    if (req.cancelled) {
        release_running_request(result.request_id, FinishReason::Cancelled);
        return;
    }

    if (!req.in_flight_final_chunk) {
        return;
    }

    // Final prompt chunk completed: transition from prefilling_ to decoding_.
    erase_from_phase_list(req.request_id);

    if (req.max_new_tokens == 0) {
        release_running_request(req.request_id, FinishReason::OutputLimit);
        return;
    }

    if (result.first_generated_token.has_value()) {
        const TokenId tok = *result.first_generated_token;
        req.generated_tokens.push_back(tok);
        req.all_tokens.push_back(tok);
        req.last_token = tok;

        if (result.finished) {
            const FinishReason reason = (result.finish_reason != FinishReason::None)
                                            ? result.finish_reason
                                            : FinishReason::StopString;
            release_running_request(req.request_id, reason);
            return;
        }
        if (is_stop_token(req, tok)) {
            release_running_request(req.request_id, FinishReason::StopToken);
            return;
        }
        if (req.generated_tokens.size() >= req.max_new_tokens) {
            release_running_request(req.request_id, FinishReason::OutputLimit);
            return;
        }
    } else {
        req.last_token = req.prompt_tokens.back();
        if (result.finished) {
            const FinishReason reason = (result.finish_reason != FinishReason::None)
                                            ? result.finish_reason
                                            : FinishReason::StopString;
            release_running_request(req.request_id, reason);
            return;
        }
    }

    req.max_spec_width_override = result.next_max_spec_width;
    req.is_decoding = true;
    decoding_.push_back(req.request_id);
}

void Scheduler::finish_prefill_chunk(const PrefillChunkResult& result) {
    if (!step_in_flight_ || in_flight_kind_ != StepPlan::Kind::PrefillChunk) {
        throw std::logic_error("Scheduler::finish_prefill_chunk: no PrefillChunk step in flight");
    }
    if (result.request_id != in_flight_prefill_req_) {
        throw std::logic_error("Scheduler::finish_prefill_chunk: request_id mismatch");
    }

    step_in_flight_ = false;
    in_flight_kind_ = StepPlan::Kind::Idle;
    in_flight_prefill_req_ = 0;

    commit_single_prefill_result(result);
}

void Scheduler::finish_prefill_batch(std::span<const PrefillChunkResult> results) {
    if (!step_in_flight_ || in_flight_kind_ != StepPlan::Kind::PrefillBatch) {
        throw std::logic_error("Scheduler::finish_prefill_batch: no PrefillBatch step in flight");
    }
    if (results.size() != in_flight_prefill_batch_reqs_.size()) {
        throw std::logic_error("Scheduler::finish_prefill_batch: result count mismatch");
    }
    for (std::size_t i = 0; i < results.size(); ++i) {
        if (results[i].request_id != in_flight_prefill_batch_reqs_[i]) {
            throw std::logic_error("Scheduler::finish_prefill_batch: request_id mismatch");
        }
    }

    step_in_flight_ = false;
    in_flight_kind_ = StepPlan::Kind::Idle;
    in_flight_prefill_batch_reqs_.clear();

    for (const auto& res : results) {
        commit_single_prefill_result(res);
    }
}

std::vector<StepPlan::CheckpointOp> Scheduler::finish_decode_step(
    std::span<const DecodeStepResult> results) {
    if (!step_in_flight_ || in_flight_kind_ != StepPlan::Kind::DecodeBatch) {
        throw std::logic_error("Scheduler::finish_decode_step: no DecodeBatch step in flight");
    }

    step_in_flight_ = false;
    in_flight_kind_ = StepPlan::Kind::Idle;
    in_flight_decode_reqs_.clear();

    std::vector<StepPlan::CheckpointOp> gen_end_saves;
    const std::uint32_t interval = static_cast<std::uint32_t>(config_.checkpoint_interval);

    for (const auto& res : results) {
        auto it = running_.find(res.request_id);
        if (it == running_.end()) {
            continue;
        }
        RunningRequest& req = it->second;

        FinishReason finish_reason = FinishReason::None;
        if (res.finished) {
            finish_reason = (res.finish_reason != FinishReason::None) ? res.finish_reason
                                                                      : FinishReason::StopString;
        }
        req.max_spec_width_override = res.next_max_spec_width;

        // Advance KV/GDN processed position by accepted token count and record newly sampled tokens.
        std::size_t consumed = 0;
        for (TokenId tok : res.accepted_tokens) {
            ++consumed;
            ++req.pos;
            req.generated_tokens.push_back(tok);
            req.all_tokens.push_back(tok);
            req.last_token = tok;

            if (is_stop_token(req, tok)) {
                if (finish_reason == FinishReason::None) finish_reason = FinishReason::StopToken;
                break;
            }
            if (req.generated_tokens.size() >= req.max_new_tokens) {
                if (finish_reason == FinishReason::None) finish_reason = FinishReason::OutputLimit;
                break;
            }
        }
        const bool device_pos_exact = (consumed == res.accepted_tokens.size());

        if (req.cancelled) {
            release_running_request(res.request_id, FinishReason::Cancelled);
            continue;
        }

        const bool at_saveable_page =
            device_pos_exact && res.allow_gen_end_checkpoint && req.allow_prefix_reuse &&
            gdn_pool_.capacity() > 0 && req.pos > req.committed_tokens &&
            (req.pos % static_cast<std::uint32_t>(kPageSize)) == 0 &&
            req.pos <= req.all_tokens.size() &&
            (req.pos / static_cast<std::uint32_t>(kPageSize)) <= req.block_table.size();

        if (finish_reason != FinishReason::None) {
            if (at_saveable_page) {
                // Gen-end landed right on a 64-token page boundary: reuse rolling slot if held,
                // commit with leaf DFlash tip, and emit Save op.
                std::int32_t ckpt_slot = -1;
                if (req.rolling_ckpt_slot >= 0) {
                    ckpt_slot = req.rolling_ckpt_slot;
                    req.rolling_ckpt_slot = -1;
                    req.rolling_ckpt_pos = 0;
                } else {
                    ckpt_slot = alloc_ckpt_slot_with_eviction();
                }
                if (ckpt_slot >= 0) {
                    std::int32_t tip_slot = -1;
                    if (commit_segment_to_radix(req, req.pos, ckpt_slot,
                                                /*attach_dflash_tip=*/true, &tip_slot)) {
                        gen_end_saves.push_back(StepPlan::CheckpointOp{
                            StepPlan::CheckpointOp::Save,
                            req.active_slot,
                            ckpt_slot,
                            tip_slot,
                        });
                    }
                }
            } else if (req.allow_prefix_reuse && req.rolling_ckpt_slot >= 0 &&
                       req.rolling_ckpt_pos > req.committed_tokens &&
                       req.rolling_ckpt_pos <= req.all_tokens.size() &&
                       (req.rolling_ckpt_pos / static_cast<std::uint32_t>(kPageSize)) <=
                           req.block_table.size()) {
                // Off-page gen-end (63/64 of turns) or truncated terminal step: commit the
                // already-saved rolling 64-tok boundary checkpoint directly into RadixTree.
                const std::int32_t ckpt_slot = req.rolling_ckpt_slot;
                const std::uint32_t save_pos = req.rolling_ckpt_pos;
                req.rolling_ckpt_slot = -1;
                req.rolling_ckpt_pos = 0;
                (void)commit_segment_to_radix(req, save_pos, ckpt_slot,
                                              /*attach_dflash_tip=*/false, nullptr);
            }
            release_running_request(res.request_id, finish_reason);
        } else if (at_saveable_page && req.pos > req.rolling_ckpt_pos) {
            // Mid-decode 64-tok boundary: commit immediately if interval reached, else snapshot
            // into this active request's single reusable rolling checkpoint slot.
            const bool reached_interval =
                ((req.pos % interval) == 0) || ((req.pos - req.last_ckpt_pos) >= interval);
            if (reached_interval) {
                std::int32_t ckpt_slot = -1;
                if (req.rolling_ckpt_slot >= 0) {
                    ckpt_slot = req.rolling_ckpt_slot;
                    req.rolling_ckpt_slot = -1;
                    req.rolling_ckpt_pos = 0;
                } else {
                    ckpt_slot = alloc_ckpt_slot_with_eviction();
                }
                if (ckpt_slot >= 0) {
                    if (commit_segment_to_radix(req, req.pos, ckpt_slot,
                                                /*attach_dflash_tip=*/false, nullptr)) {
                        gen_end_saves.push_back(StepPlan::CheckpointOp{
                            StepPlan::CheckpointOp::Save,
                            req.active_slot,
                            ckpt_slot,
                            -1,
                        });
                    }
                }
            } else {
                if (req.rolling_ckpt_slot < 0) {
                    req.rolling_ckpt_slot = alloc_ckpt_slot_with_eviction();
                }
                if (req.rolling_ckpt_slot >= 0) {
                    req.rolling_ckpt_pos = req.pos;
                    gen_end_saves.push_back(StepPlan::CheckpointOp{
                        StepPlan::CheckpointOp::Save,
                        req.active_slot,
                        req.rolling_ckpt_slot,
                        -1,
                    });
                }
            }
        }
    }

    return gen_end_saves;
}

void Scheduler::finish_host_terminal(std::span<const DecodeStepResult> results) {
    if (!step_in_flight_ || in_flight_kind_ != StepPlan::Kind::DecodeBatch ||
        results.size() != in_flight_decode_reqs_.size() || results.empty()) {
        throw std::logic_error("finish_host_terminal: expected a full decode batch");
    }
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& row = results[i];
        const auto& req = running_.at(in_flight_decode_reqs_[i]);
        const auto count = row.accepted_tokens.size();
        if (row.request_id != req.request_id || !row.finished ||
            row.finish_reason != FinishReason::StopToken || row.allow_gen_end_checkpoint ||
            count == 0 || count > dims::kMaxStepTokens ||
            req.pos % kPageSize + count >= kPageSize ||
            req.generated_tokens.size() + count > req.max_new_tokens ||
            (config_.max_context && req.pos + count > config_.max_context)) {
            throw std::logic_error("finish_host_terminal: invalid terminal row");
        }
    }

    step_in_flight_ = false;
    in_flight_kind_ = StepPlan::Kind::Idle;
    in_flight_decode_reqs_.clear();
    for (const auto& row : results) {
        auto& req = running_.at(row.request_id);
        req.generated_tokens.insert(req.generated_tokens.end(), row.accepted_tokens.begin(),
                                    row.accepted_tokens.end());
        release_running_request(row.request_id, req.cancelled ? FinishReason::Cancelled
                                                              : FinishReason::StopToken);
    }
}

std::vector<CompletedRequestInfo> Scheduler::take_completed() {
    std::vector<CompletedRequestInfo> out;
    out.swap(completed_);
    return out;
}

int Scheduler::batch_spec_width_for(int active_dec, std::uint32_t max_ctx_pos) const noexcept {
    return select_batch_spec_width(active_dec, config_.default_spec_width, max_ctx_pos);
}

SchedulerMetrics Scheduler::metrics() const noexcept {
    SchedulerMetrics m = metrics_;
    m.waiting_requests = waiting_.size();
    m.prefilling_requests = prefilling_.size();
    m.decoding_requests = decoding_.size();
    return m;
}

void Scheduler::validate_invariants() const {
    if (prefilling_.size() + decoding_.size() != running_.size()) {
        throw std::logic_error("Scheduler invariant: prefilling + decoding != running");
    }
    if (active_pool_.used_slots() != running_.size()) {
        throw std::logic_error("Scheduler invariant: active_pool.used_slots != running.size");
    }
    for (std::uint64_t id : prefilling_) {
        const auto it = running_.find(id);
        if (it == running_.end() || it->second.is_decoding) {
            throw std::logic_error("Scheduler invariant: corrupt prefilling list");
        }
        if (it->second.slice_next_block > 0 && id != slice_owner_) {
            throw std::logic_error("Scheduler invariant: non-owner has active prefill slice");
        }
    }
    if (slice_owner_ != 0) {
        const auto sit = running_.find(slice_owner_);
        if (sit == running_.end() || sit->second.is_decoding ||
            (!step_in_flight_ &&
             (sit->second.slice_next_block <= 0 ||
              sit->second.slice_next_block >= dims::kLayers))) {
            throw std::logic_error("Scheduler invariant: invalid slice_owner_ state");
        }
    }
    for (std::uint64_t id : decoding_) {
        const auto it = running_.find(id);
        if (it == running_.end() || !it->second.is_decoding) {
            throw std::logic_error("Scheduler invariant: corrupt decoding list");
        }
    }
    if (running_.empty() && !radix_.all_locks_released()) {
        throw std::logic_error("Scheduler invariant: leaked Radix locks while idle");
    }
    kv_alloc_.validate_invariants();
    active_pool_.validate_invariants();
    gdn_pool_.validate_invariants();
    dflash_tips_.validate_invariants();
    radix_.validate_invariants();
}

}  // namespace chonkengine::cache
