// Tekken v15 (n4-v6) byte-level BPE tokenizer for Mistral 5 Nano.
#include "text/tokenizer.h"

#ifdef CHONKENGINE_HAVE_BLOOD_HOST
#include "chonk_blood_runtime.h"
#endif

#include "core/model_dims.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace chonkengine::text {
namespace {

using Json    = nlohmann::json;
namespace uni = chonkengine::text::unicode_internal;

// 256-byte ASCII Tekken class table matching unicode.h TekkenFlags & bpe.blood ASCII_TK.
constexpr std::array<std::uint8_t, 256> make_ascii_tk_table() noexcept {
    std::array<std::uint8_t, 256> t{};
    for (int c = 0; c < 128; ++c) {
        if (c >= 'A' && c <= 'Z') t[static_cast<std::size_t>(c)] = uni::kTkUpper | uni::kTkLetter;
        else if (c >= 'a' && c <= 'z') t[static_cast<std::size_t>(c)] = uni::kTkLower | uni::kTkLetter;
        else if (c >= '0' && c <= '9') t[static_cast<std::size_t>(c)] = uni::kTkNumber;
        else if (c == ' ' || (c >= '\t' && c <= '\r')) t[static_cast<std::size_t>(c)] = uni::kTkSpace;
    }
    return t;
}

constexpr std::array<std::uint8_t, 256> kAsciiTk = make_ascii_tk_table();

// Fast SWAR scan for the first non-ASCII byte (>= 0x80). Returns `n` if all ASCII.
std::size_t find_first_non_ascii_swar(const char* data, std::size_t n) noexcept {
    std::size_t i = 0;
    while (i + 8u <= n) {
        std::uint64_t w = 0;
        std::memcpy(&w, data + i, 8u);
        if ((w & 0x8080808080808080ULL) != 0ULL) {
            for (std::size_t k = 0; k < 8u; ++k) {
                if (static_cast<unsigned char>(data[i + k]) >= 0x80u) return i + k;
            }
        }
        i += 8u;
    }
    while (i < n) {
        if (static_cast<unsigned char>(data[i]) >= 0x80u) return i;
        ++i;
    }
    return n;
}

bool has_ascii_run_32(std::string_view text, std::size_t pos) noexcept {
    if (pos >= text.size()) return false;
    const std::size_t check_len = std::min<std::size_t>(32u, text.size() - pos);
    return find_first_non_ascii_swar(text.data() + pos, check_len) == check_len;
}

// Checks whether byte offset `cut` (0 < cut < text.size()) is a mathematically invariant
// Tekken v15 piece boundary with zero lookbehind/lookahead dependence across `cut`:
//   Rule A: text[cut-1] == '\n' && text[cut] is ASCII non-space non-'/'
//   Rule B: text[cut-1] is ASCII letter/digit && text[cut] is ASCII non-letter non-digit
//   Rule C: text[cut-1] == '\n' && text[cut] is valid non-ASCII non-space UTF-8 codepoint
bool is_exact_tekken_split_boundary(std::string_view text, std::size_t cut) noexcept {
    if (cut == 0 || cut >= text.size()) return false;
    const auto prev = static_cast<unsigned char>(text[cut - 1u]);
    const auto next = static_cast<unsigned char>(text[cut]);
    if (prev < 0x80u && next < 0x80u) {
        // Rule A: newline followed by non-space, non-'/' ASCII.
        if (prev == '\n' && next != '/' && (kAsciiTk[next] & uni::kTkSpace) == 0) {
            return true;
        }
        // Rule B: ASCII letter/digit followed by ASCII non-letter, non-digit.
        constexpr std::uint8_t kAlnum = uni::kTkLetter | uni::kTkNumber;
        if ((kAsciiTk[prev] & kAlnum) != 0 && (kAsciiTk[next] & kAlnum) == 0) {
            return true;
        }
        return false;
    }
    // Rule C: newline followed by valid non-ASCII non-space codepoint (handles pure CJK/UTF-8).
    if (prev == '\n' && next >= 0x80u) {
        try {
            const uni::CodepointSpan sp = uni::utf8_codepoint_at(text, cut, "tekken_split");
            return (uni::non_ascii_tekken_flags(sp.value) & uni::kTkSpace) == 0;
        } catch (...) {
            return false;
        }
    }
    return false;
}

std::size_t find_exact_split_offset(std::string_view text, std::size_t target,
                                    std::size_t min_off, std::size_t max_off) noexcept {
    if (min_off >= max_off) return 0;
    const std::size_t clamped = std::clamp(target, min_off, max_off - 1u);
    if (is_exact_tekken_split_boundary(text, clamped)) return clamped;
    const std::size_t max_delta = std::max(clamped - min_off, max_off - 1u - clamped);
    for (std::size_t d = 1u; d <= max_delta; ++d) {
        if (clamped + d < max_off && is_exact_tekken_split_boundary(text, clamped + d)) {
            return clamped + d;
        }
        if (d <= clamped && clamped - d >= min_off &&
            is_exact_tekken_split_boundary(text, clamped - d)) {
            return clamped - d;
        }
    }
    return 0;
}

// Persistent work-stealing thread pool for parallel chunked BPE encoding.
// Safe under arbitrary concurrent requests (callers steal from their own job so nested or
// simultaneous encode() calls never deadlock).
class BpeThreadPool {
public:
    static BpeThreadPool& instance() {
        static BpeThreadPool pool;
        return pool;
    }

    std::size_t max_parallelism() const noexcept { return workers_.size() + 1u; }

    template <typename Fn>
    void parallel_for(std::size_t total_tasks, Fn&& fn) {
        if (total_tasks <= 1u || workers_.empty()) {
            for (std::size_t i = 0; i < total_tasks; ++i) fn(i);
            return;
        }

        struct Job {
            std::atomic<std::size_t> next_idx{0};
            std::atomic<std::size_t> done_count{0};
            std::size_t total = 0;
            std::function<void(std::size_t)> func;
            std::mutex done_mu;
            std::condition_variable done_cv;
            std::exception_ptr err;
            std::mutex err_mu;
        };

        auto job   = std::make_shared<Job>();
        job->total = total_tasks;
        job->func  = std::forward<Fn>(fn);

        const std::size_t helpers = std::min(workers_.size(), total_tasks - 1u);
        {
            std::lock_guard<std::mutex> lk(mu_);
            const std::size_t prev_sz = queue_.size();
            try {
                for (std::size_t h = 0; h < helpers; ++h) {
                    queue_.push_back([job]() {
                        while (true) {
                            const std::size_t idx =
                                job->next_idx.fetch_add(1u, std::memory_order_relaxed);
                            if (idx >= job->total) break;
                            try {
                                job->func(idx);
                            } catch (...) {
                                std::lock_guard<std::mutex> elk(job->err_mu);
                                if (!job->err) job->err = std::current_exception();
                            }
                            if (job->done_count.fetch_add(1u, std::memory_order_acq_rel) + 1u ==
                                job->total) {
                                std::lock_guard<std::mutex> dlk(job->done_mu);
                                job->done_cv.notify_one();
                            }
                        }
                    });
                }
            } catch (...) {
                queue_.resize(prev_sz);
                throw;
            }
        }
        cv_.notify_all();

        // Caller thread steals tasks from its own job immediately.
        while (true) {
            const std::size_t idx = job->next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= job->total) break;
            try {
                job->func(idx);
            } catch (...) {
                std::lock_guard<std::mutex> elk(job->err_mu);
                if (!job->err) job->err = std::current_exception();
            }
            if (job->done_count.fetch_add(1u, std::memory_order_acq_rel) + 1u == job->total) {
                std::lock_guard<std::mutex> dlk(job->done_mu);
                job->done_cv.notify_one();
            }
        }

        // Wait for any remaining in-flight helper tasks.
        if (job->done_count.load(std::memory_order_acquire) < job->total) {
            std::unique_lock<std::mutex> dlk(job->done_mu);
            job->done_cv.wait(dlk, [&]() {
                return job->done_count.load(std::memory_order_acquire) >= job->total;
            });
        }
        if (job->err) std::rethrow_exception(job->err);
    }

private:
    BpeThreadPool() {
        const unsigned hw = std::thread::hardware_concurrency();
        // Spawn up to 11 background workers (+ caller = 12 parallel BPE threads on 20-core Grace).
        const std::size_t n_workers =
            hw <= 1u ? 0u : std::clamp<std::size_t>(static_cast<std::size_t>(hw) - 1u, 1u, 11u);
        workers_.reserve(n_workers);
        try {
            for (std::size_t i = 0; i < n_workers; ++i) {
                workers_.emplace_back([this]() { worker_loop(); });
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
            }
            cv_.notify_all();
            for (std::thread& t : workers_) {
                if (t.joinable()) t.join();
            }
            throw;
        }
    }

    ~BpeThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (std::thread& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void worker_loop() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) return;
                task = std::move(queue_.front());
                queue_.pop_front();
            }
            task();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> queue_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
};

// Exact base64 decoder for Tekken vocab token_bytes entries.
std::string decode_base64(std::string_view encoded) {
    static constexpr std::array<std::int8_t, 256> kTable = [] {
        std::array<std::int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<std::size_t>(c)] = static_cast<std::int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<std::size_t>(c)] = static_cast<std::int8_t>(26 + c - 'a');
        for (int c = '0'; c <= '9'; ++c) t[static_cast<std::size_t>(c)] = static_cast<std::int8_t>(52 + c - '0');
        t[static_cast<std::size_t>('+')] = 62;
        t[static_cast<std::size_t>('/')] = 63;
        return t;
    }();

    std::string out;
    out.reserve((encoded.size() * 3u) / 4u + 1u);
    std::uint32_t acc = 0;
    int bits          = 0;
    for (const char ch : encoded) {
        if (ch == '=' || ch == '\r' || ch == '\n' || ch == ' ') continue;
        const std::int8_t v = kTable[static_cast<unsigned char>(ch)];
        if (v < 0) throw std::invalid_argument("tekken.json: invalid base64 in token_bytes");
        acc = (acc << 6) | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

struct CpInfo {
    std::int32_t cp   = 0;
    std::size_t off   = 0;
    std::size_t len   = 0;
    std::uint8_t flag = 0;
};

// Streaming ASCII prefix encoder for Blood-OFF builds (100% parity with Blood bpe.blood!).
// Stops cleanly at exact piece boundary before any non-ASCII boundary piece or >254B piece.
std::size_t encode_ascii_prefix_cpp(std::string_view text,
                                    const std::function<void(std::string_view)>& emit_piece,
                                    const std::function<bool()>& at_limit,
                                    std::uint32_t& stopped_reason_out) {
    const std::size_t n = text.size();
    if (n == 0 || at_limit()) {
        stopped_reason_out = 0u;
        return 0u;
    }
    const std::size_t hi_pos = find_first_non_ascii_swar(text.data(), n);
    const bool has_non_ascii = hi_pos < n;
    if (hi_pos == 0u) {
        stopped_reason_out = 1u;
        return 0u;
    }

    const auto* bytes = reinterpret_cast<const unsigned char*>(text.data());
    std::size_t i     = 0;
    while (i < hi_pos && !at_limit()) {
        const unsigned char c0 = bytes[i];
        const std::uint8_t f0  = kAsciiTk[c0];
        std::size_t end           = 0;
        std::size_t lookahead_end = 0;

        const bool is_pref =
            c0 != '\r' && c0 != '\n' && ((f0 & (uni::kTkLetter | uni::kTkNumber)) == 0);
        if (is_pref) {
            if (i + 1u >= hi_pos) {
                if (has_non_ascii) {
                    stopped_reason_out = 1u;
                    return i;
                }
            } else {
                const std::uint8_t f1 = kAsciiTk[bytes[i + 1u]];
                if ((f1 & uni::kTkLetter) != 0) {
                    std::size_t p = i + 1u;
                    while (p < hi_pos && (kAsciiTk[bytes[p]] & uni::kTkUpper) != 0) ++p;
                    while (p < hi_pos && (kAsciiTk[bytes[p]] & uni::kTkLower) != 0) ++p;
                    end           = p;
                    lookahead_end = p;
                }
            }
        }
        if (end == 0 && (f0 & uni::kTkLetter) != 0) {
            std::size_t p = i;
            while (p < hi_pos && (kAsciiTk[bytes[p]] & uni::kTkUpper) != 0) ++p;
            while (p < hi_pos && (kAsciiTk[bytes[p]] & uni::kTkLower) != 0) ++p;
            end           = p;
            lookahead_end = p;
        }
        if (end == 0 && (f0 & uni::kTkNumber) != 0) {
            std::size_t run_end = i + 1u;
            while (run_end < hi_pos && (kAsciiTk[bytes[run_end]] & uni::kTkNumber) != 0) ++run_end;
            const std::size_t rlen = run_end - i;
            const std::size_t rem  = rlen % 3u;
            end                    = i + (rem == 0u ? 3u : rem);
            lookahead_end          = run_end;
        }
        if (end == 0) {
            std::size_t p_start = i;
            if (c0 == ' ' && i + 1u < hi_pos &&
                (kAsciiTk[bytes[i + 1u]] & (uni::kTkSpace | uni::kTkLetter | uni::kTkNumber)) == 0) {
                p_start = i + 1u;
            }
            if (p_start < hi_pos &&
                (kAsciiTk[bytes[p_start]] & (uni::kTkSpace | uni::kTkLetter | uni::kTkNumber)) == 0) {
                std::size_t p = p_start + 1u;
                while (p < hi_pos &&
                       (kAsciiTk[bytes[p]] & (uni::kTkSpace | uni::kTkLetter | uni::kTkNumber)) == 0) {
                    ++p;
                }
                while (p < hi_pos && (bytes[p] == '\r' || bytes[p] == '\n' || bytes[p] == '/')) ++p;
                end           = p;
                lookahead_end = p;
            }
        }
        if (end == 0 && (f0 & uni::kTkSpace) != 0) {
            std::size_t ws_end = i + 1u;
            while (ws_end < hi_pos && (kAsciiTk[bytes[ws_end]] & uni::kTkSpace) != 0) ++ws_end;
            std::size_t last_nl = hi_pos;
            for (std::size_t j = ws_end; j > i; --j) {
                const unsigned char ch = bytes[j - 1u];
                if (ch == '\r' || ch == '\n') {
                    last_nl = j - 1u;
                    break;
                }
            }
            if (last_nl != hi_pos) end = last_nl + 1u;
            else if (ws_end == hi_pos) end = ws_end;
            else if (ws_end - i >= 2u) end = ws_end - 1u;
            else end = ws_end;
            lookahead_end = ws_end;
        }
        if (end <= i) {
            end = i + 1u;
            if (lookahead_end < end) lookahead_end = end;
        }
        if (has_non_ascii && lookahead_end >= hi_pos) {
            stopped_reason_out = 1u;
            return i;
        }
        emit_piece(text.substr(i, end - i));
        i = end;
    }

    stopped_reason_out = (i < n && !at_limit()) ? 1u : 0u;
    return i;
}

// Streaming exact Unicode Tekken v15 scanner starting at `start_pos`.
// Uses a small reusable thread-local `CpInfo` window (zero 4 MB CpInfo allocations) and returns
// control to the SIMD ASCII fast path as soon as a complete piece finishes before a >=32B ASCII run.
template <typename EmitFn, typename LimitFn>
std::size_t scan_unicode_until_ascii_reentry(std::string_view text, std::size_t start_pos,
                                             EmitFn&& emit_piece, LimitFn&& at_limit) {
    thread_local std::vector<CpInfo> cps;
    cps.clear();

    std::size_t dec_off = start_pos;
    const auto refill   = [&](std::size_t target_size) {
        while (cps.size() < target_size && dec_off < text.size()) {
            const auto lead = static_cast<unsigned char>(text[dec_off]);
            if (lead < 0x80u) {
                cps.push_back(CpInfo{static_cast<std::int32_t>(lead), dec_off, 1u, kAsciiTk[lead]});
                ++dec_off;
            } else {
                try {
                    const uni::CodepointSpan sp = uni::utf8_codepoint_at(text, dec_off, "tekken");
                    cps.push_back(CpInfo{sp.value, sp.offset, sp.length,
                                         uni::non_ascii_tekken_flags(sp.value)});
                    dec_off += sp.length;
                } catch (...) {
                    cps.push_back(CpInfo{-1, dec_off, 1u, uni::kTkNone});
                    ++dec_off;
                }
            }
        }
    };

    const auto is_prefix = [&](std::size_t idx) noexcept -> bool {
        const auto& c = cps[idx];
        return c.cp != '\r' && c.cp != '\n' && ((c.flag & (uni::kTkLetter | uni::kTkNumber)) == 0);
    };
    const auto is_u = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & uni::kTkUpper) != 0;
    };
    const auto is_l = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & uni::kTkLower) != 0;
    };
    const auto is_num = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & uni::kTkNumber) != 0;
    };
    const auto is_ws = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & uni::kTkSpace) != 0;
    };
    const auto is_punct_other = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & (uni::kTkSpace | uni::kTkLetter | uni::kTkNumber)) == 0;
    };
    const auto is_nl = [&](std::size_t idx) noexcept -> bool {
        return cps[idx].cp == '\r' || cps[idx].cp == '\n';
    };

    std::size_t i              = 0;
    std::size_t pieces_emitted = 0;
    bool passed_trigger        = false;

    while (!at_limit()) {
        if (i >= 256u) {
            cps.erase(cps.begin(), cps.begin() + static_cast<std::ptrdiff_t>(i));
            i = 0;
        }
        if (cps.size() - i < 64u && dec_off < text.size()) {
            refill(cps.size() + 256u);
        }
        if (i >= cps.size()) break;

        std::size_t end = 0;
        while (true) {
            const std::size_t n = cps.size();
            const bool more     = dec_off < text.size();
            bool hit_buf_end    = false;

            if (more && i + 1u >= n) {
                refill(n + 256u);
                continue;
            }

            auto match_u_star_l_plus = [&](std::size_t start) noexcept -> std::size_t {
                std::size_t u_end = start;
                while (u_end < n && is_u(u_end)) ++u_end;
                if (more && u_end == n) {
                    hit_buf_end = true;
                    return 0;
                }
                for (std::size_t j = u_end;; --j) {
                    if (j < n && is_l(j)) {
                        std::size_t e = j + 1u;
                        while (e < n && is_l(e)) ++e;
                        if (more && e == n) {
                            hit_buf_end = true;
                            return 0;
                        }
                        return e;
                    }
                    if (j == start) break;
                }
                return 0;
            };

            auto match_u_plus_l_star = [&](std::size_t start) noexcept -> std::size_t {
                if (start >= n || !is_u(start)) return 0;
                std::size_t e = start + 1u;
                while (e < n && is_u(e)) ++e;
                while (e < n && is_l(e)) ++e;
                if (more && e == n) {
                    hit_buf_end = true;
                    return 0;
                }
                return e;
            };

            end = 0;
            // Branch 1: [^\r\n\p{L}\p{N}]? U* L+
            if (is_prefix(i)) {
                end = match_u_star_l_plus(i + 1u);
            }
            if (!hit_buf_end && end == 0) {
                end = match_u_star_l_plus(i);
            }

            // Branch 2: [^\r\n\p{L}\p{N}]? U+ L*
            if (!hit_buf_end && end == 0) {
                if (is_prefix(i)) {
                    end = match_u_plus_l_star(i + 1u);
                }
                if (!hit_buf_end && end == 0) {
                    end = match_u_plus_l_star(i);
                }
            }

            // Branch 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
            if (!hit_buf_end && end == 0 && is_num(i)) {
                std::size_t run_end = i + 1u;
                while (run_end < n && is_num(run_end)) ++run_end;
                if (more && run_end == n) {
                    hit_buf_end = true;
                } else {
                    const std::size_t run_len = run_end - i;
                    const std::size_t take    = (run_len % 3u == 0u) ? 3u : (run_len % 3u);
                    end                       = i + take;
                }
            }

            // Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
            if (!hit_buf_end && end == 0) {
                std::size_t p_start = i;
                if (cps[i].cp == ' ' && i + 1u < n && is_punct_other(i + 1u)) {
                    p_start = i + 1u;
                }
                if (p_start < n && is_punct_other(p_start)) {
                    std::size_t e = p_start + 1u;
                    while (e < n && is_punct_other(e)) ++e;
                    while (e < n && (is_nl(e) || cps[e].cp == '/')) ++e;
                    if (more && e == n) {
                        hit_buf_end = true;
                    } else {
                        end = e;
                    }
                }
            }

            // Branch 6, 7, 8: \s*[\r\n]+ | \s+(?!\S) | \s+
            if (!hit_buf_end && end == 0 && is_ws(i)) {
                std::size_t ws_end = i + 1u;
                while (ws_end < n && is_ws(ws_end)) ++ws_end;
                if (more && ws_end == n) {
                    hit_buf_end = true;
                } else {
                    std::size_t last_nl = n;
                    for (std::size_t j = ws_end; j > i; --j) {
                        if (is_nl(j - 1u)) {
                            last_nl = j - 1u;
                            break;
                        }
                    }
                    if (last_nl != n) end = last_nl + 1u;
                    else if (ws_end == n) end = ws_end;
                    else if (ws_end - i >= 2u) end = ws_end - 1u;
                    else end = ws_end;
                }
            }

            if (hit_buf_end && more) {
                // Exponential growth for very long unbroken pieces avoids O(L^2) retries.
                const std::size_t grow = std::max<std::size_t>(256u, n - i);
                refill(n + grow);
                continue;
            }
            if (end <= i) end = i + 1u;
            break;
        }

        const std::size_t byte_begin = cps[i].off;
        const std::size_t byte_end   = cps[end - 1u].off + cps[end - 1u].len;
        if (!passed_trigger) {
            if (byte_end - byte_begin > 254u) {
                passed_trigger = true;
            } else {
                for (std::size_t k = i; k < end; ++k) {
                    if (cps[k].cp < 0 || cps[k].cp >= 0x80) {
                        passed_trigger = true;
                        break;
                    }
                }
            }
        }
        emit_piece(text.substr(byte_begin, byte_end - byte_begin));
        i = end;
        ++pieces_emitted;

        const std::size_t next_pos = (i < cps.size()) ? cps[i].off : dec_off;
        if (next_pos >= text.size()) {
            if (cps.capacity() > 65536u) {
                std::vector<CpInfo>().swap(cps);
            }
            return text.size();
        }
        if ((passed_trigger || pieces_emitted >= 64u) && next_pos > start_pos &&
            has_ascii_run_32(text, next_pos)) {
            if (cps.capacity() > 65536u) {
                std::vector<CpInfo>().swap(cps);
            }
            return next_pos;
        }
    }

    const std::size_t out_pos = (i < cps.size()) ? cps[i].off : dec_off;
    if (cps.capacity() > 65536u) {
        std::vector<CpInfo>().swap(cps);
    }
    return out_pos;
}

#ifdef CHONKENGINE_HAVE_BLOOD_HOST

}  // namespace

struct BloodBpeTable {
    std::vector<chonk_host_BpeRankSlot> slots;
    std::vector<std::uint8_t> arena;
};

namespace {

std::shared_ptr<const BloodBpeTable> build_blood_bpe_table(
    const std::vector<std::string>& decoded, std::size_t num_special) {
    if (decoded.size() <= num_special) return nullptr;
    if (!chonkengine::blood_host::ensure_thread_registered()) return nullptr;

    const std::size_t inner = decoded.size() - num_special;
    std::size_t total_bytes = 0;
    for (std::size_t r = 0; r < inner; ++r) {
        total_bytes += decoded[num_special + r].size();
    }
    // Blood long-key arena offset packs into 22 bits (4 MiB max) and length into 9 bits (<= 511 B).
    if (total_bytes >= (1u << 22)) return nullptr;

    auto tbl = std::make_shared<BloodBpeTable>();
    tbl->arena.reserve(total_bytes + 8);
    std::vector<std::uint32_t> offsets(inner);
    std::vector<std::uint16_t> lengths(inner);
    for (std::size_t r = 0; r < inner; ++r) {
        const std::string& s = decoded[num_special + r];
        if (s.size() > 511u) return nullptr;
        offsets[r] = static_cast<std::uint32_t>(tbl->arena.size());
        lengths[r] = static_cast<std::uint16_t>(s.size());
        tbl->arena.insert(tbl->arena.end(), reinterpret_cast<const std::uint8_t*>(s.data()),
                          reinterpret_cast<const std::uint8_t*>(s.data() + s.size()));
    }
    std::size_t cap = 64;
    while (cap < inner * 2u) cap <<= 1u;
    tbl->slots.resize(cap);
    chonk_blood_bpe_table_build(tbl->slots.data(), tbl->slots.size(),
                                tbl->arena.data(), tbl->arena.size(),
                                offsets.data(), offsets.size(),
                                lengths.data(), lengths.size());
    if (chonk_host_last_trap_code() != 0) return nullptr;
    return tbl;
}

#endif  // CHONKENGINE_HAVE_BLOOD_HOST

}  // namespace

std::uint64_t TekkenRankTable::pack_short(const char* data, std::size_t len) noexcept {
    const auto* u = reinterpret_cast<const unsigned char*>(data);
    switch (len) {
    case 1: return static_cast<std::uint64_t>(u[0]);
    case 2: return static_cast<std::uint64_t>(u[0]) | (static_cast<std::uint64_t>(u[1]) << 8);
    case 3:
        return static_cast<std::uint64_t>(u[0]) | (static_cast<std::uint64_t>(u[1]) << 8) |
               (static_cast<std::uint64_t>(u[2]) << 16);
    case 4:
        return static_cast<std::uint64_t>(u[0]) | (static_cast<std::uint64_t>(u[1]) << 8) |
               (static_cast<std::uint64_t>(u[2]) << 16) | (static_cast<std::uint64_t>(u[3]) << 24);
    case 5:
        return static_cast<std::uint64_t>(u[0]) | (static_cast<std::uint64_t>(u[1]) << 8) |
               (static_cast<std::uint64_t>(u[2]) << 16) | (static_cast<std::uint64_t>(u[3]) << 24) |
               (static_cast<std::uint64_t>(u[4]) << 32);
    case 6:
        return static_cast<std::uint64_t>(u[0]) | (static_cast<std::uint64_t>(u[1]) << 8) |
               (static_cast<std::uint64_t>(u[2]) << 16) | (static_cast<std::uint64_t>(u[3]) << 24) |
               (static_cast<std::uint64_t>(u[4]) << 32) | (static_cast<std::uint64_t>(u[5]) << 40);
    case 7:
        return static_cast<std::uint64_t>(u[0]) | (static_cast<std::uint64_t>(u[1]) << 8) |
               (static_cast<std::uint64_t>(u[2]) << 16) | (static_cast<std::uint64_t>(u[3]) << 24) |
               (static_cast<std::uint64_t>(u[4]) << 32) | (static_cast<std::uint64_t>(u[5]) << 40) |
               (static_cast<std::uint64_t>(u[6]) << 48);
    case 8:
        return static_cast<std::uint64_t>(u[0]) | (static_cast<std::uint64_t>(u[1]) << 8) |
               (static_cast<std::uint64_t>(u[2]) << 16) | (static_cast<std::uint64_t>(u[3]) << 24) |
               (static_cast<std::uint64_t>(u[4]) << 32) | (static_cast<std::uint64_t>(u[5]) << 40) |
               (static_cast<std::uint64_t>(u[6]) << 48) | (static_cast<std::uint64_t>(u[7]) << 56);
    default: return 0;
    }
}

std::uint64_t TekkenRankTable::hash_short(std::uint64_t packed, std::size_t len) noexcept {
    const std::uint64_t x = packed ^ (static_cast<std::uint64_t>(len) * 0x9e3779b97f4a7c15ULL);
    const std::uint64_t h = x * 0xbf58476d1ce4e5b9ULL;
    return h ^ (h >> 32);
}

std::uint64_t TekkenRankTable::hash_long(std::string_view s) noexcept {
    // 64-bit FNV-1a with final Murmur3 avalanche mix.
    std::uint64_t h = 14695981039346656037ULL;
    for (const char ch : s) {
        h ^= static_cast<unsigned char>(ch);
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

void TekkenRankTable::build(const std::vector<std::string>& token_bytes_by_rank) {
    const std::size_t count = token_bytes_by_rank.size();
    std::size_t long_bytes  = 0;
    for (const auto& s : token_bytes_by_rank) {
        if (s.size() > 8u) long_bytes += s.size();
    }

    arena_.clear();
    arena_.reserve(long_bytes);
    overflow_.clear();
    std::size_t cap = 64u;
    while (cap < count * 2u) cap <<= 1u;
    slots_.assign(cap, Slot{});
    mask_ = cap - 1u;

    for (std::size_t rank = 0; rank < count; ++rank) {
        const std::string& s = token_bytes_by_rank[rank];
        if (s.size() > std::numeric_limits<std::uint16_t>::max()) {
            throw std::invalid_argument("tekken.json: token byte length exceeds 65535");
        }
        if (s.size() <= 8u) {
            const std::uint64_t packed = pack_short(s.data(), s.size());
            std::size_t idx            = static_cast<std::size_t>(hash_short(packed, s.size())) & mask_;
            while (slots_[idx].rank >= 0) idx = (idx + 1u) & mask_;
            slots_[idx] = Slot{
                .key  = packed,
                .meta = static_cast<std::uint32_t>(s.size()),
                .rank = static_cast<std::int32_t>(rank),
            };
        } else {
            const std::uint32_t offset = static_cast<std::uint32_t>(arena_.size());
            arena_.append(s);
            const std::uint64_t h = hash_long(s);
            std::size_t idx       = static_cast<std::size_t>(h) & mask_;
            while (slots_[idx].rank >= 0) idx = (idx + 1u) & mask_;
            std::uint32_t meta = 0;
            if (offset <= kLongOffMask && s.size() <= kLongLenMask) {
                meta = kLongFlag | (static_cast<std::uint32_t>(s.size()) << kLongLenShift) | offset;
            } else {
                const std::uint32_t ov_idx = static_cast<std::uint32_t>(overflow_.size());
                overflow_.push_back(LongOverflow{offset, static_cast<std::uint32_t>(s.size())});
                meta = kLongFlag | kOverflowFlag | ov_idx;
            }
            slots_[idx] = Slot{
                .key  = h,
                .meta = meta,
                .rank = static_cast<std::int32_t>(rank),
            };
        }
    }
}

int TekkenRankTable::find_rank(std::string_view bytes) const noexcept {
    if (slots_.empty() || bytes.empty()) return -1;
    const std::size_t len = bytes.size();
    if (len <= 8u) {
        const std::uint64_t packed = pack_short(bytes.data(), len);
        const std::uint32_t want   = static_cast<std::uint32_t>(len);
        std::size_t idx            = static_cast<std::size_t>(hash_short(packed, len)) & mask_;
        while (true) {
            const Slot& s = slots_[idx];
            if (s.rank < 0) return -1;
            if (s.key == packed && s.meta == want) return s.rank;
            idx = (idx + 1u) & mask_;
        }
    }
    const std::uint64_t h = hash_long(bytes);
    std::size_t idx       = static_cast<std::size_t>(h) & mask_;
    while (true) {
        const Slot& s = slots_[idx];
        if (s.rank < 0) return -1;
        if (s.key == h && (s.meta & kLongFlag) != 0u) {
            std::uint32_t soff = 0;
            std::uint32_t slen = 0;
            if ((s.meta & kOverflowFlag) == 0u) {
                slen = (s.meta >> kLongLenShift) & kLongLenMask;
                soff = s.meta & kLongOffMask;
            } else {
                const LongOverflow& ov = overflow_[s.meta & 0x3FFFFFFFu];
                soff                   = ov.offset;
                slen                   = ov.len;
            }
            if (slen == len && std::memcmp(arena_.data() + soff, bytes.data(), len) == 0) {
                return s.rank;
            }
        }
        idx = (idx + 1u) & mask_;
    }
}

Tokenizer Tokenizer::from_file(const std::filesystem::path& tekken_json_path) {
    std::ifstream in(tekken_json_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open tekken tokenizer: " + tekken_json_path.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string contents = ss.str();
    return Tokenizer(TokenizerResources{.tekken_json = contents});
}

Tokenizer::Tokenizer(TokenizerResources resources) {
    Json root;
    try {
        root = Json::parse(resources.tekken_json);
    } catch (const Json::exception& e) {
        throw std::invalid_argument(std::string("malformed tekken.json: ") + e.what());
    }
    if (!root.is_object() || !root.contains("config") || !root.contains("vocab")) {
        throw std::invalid_argument("tekken.json missing required 'config' or 'vocab'");
    }

    const Json& cfg            = root.at("config");
    const std::size_t v_size   = cfg.at("default_vocab_size").get<std::size_t>();
    num_special_tokens_        = cfg.at("default_num_special_tokens").get<std::size_t>();
    const std::size_t inner_sz = v_size - num_special_tokens_;

    decoded_token_bytes_.assign(v_size, {});
    valid_token_ids_.assign(v_size, true);
    special_token_ids_.assign(v_size, false);
    control_token_ids_.assign(v_size, false);

    // 1. Parse special tokens (IDs 0 .. num_special_tokens_ - 1).
    if (root.contains("special_tokens") && root.at("special_tokens").is_array()) {
        for (const Json& st : root.at("special_tokens")) {
            const int rank = st.at("rank").get<int>();
            if (rank < 0 || static_cast<std::size_t>(rank) >= num_special_tokens_) {
                throw std::invalid_argument("tekken.json: special token rank out of range");
            }
            const std::string tok_str = st.at("token_str").get<std::string>();
            const bool is_ctrl        = st.value("is_control", true);
            decoded_token_bytes_[static_cast<std::size_t>(rank)] = tok_str;
            special_token_ids_[static_cast<std::size_t>(rank)]   = true;
            control_token_ids_[static_cast<std::size_t>(rank)]   = is_ctrl;
            if (!tok_str.empty()) {
                special_tokens_.push_back(SpecialTokenEntry{rank, tok_str, is_ctrl});
            }
        }
    }
    // Fill any undefined special token slots up to num_special_tokens_ with <SPECIAL_i>.
    for (std::size_t i = 0; i < num_special_tokens_; ++i) {
        if (!special_token_ids_[i]) {
            const std::string filler = "<SPECIAL_" + std::to_string(i) + ">";
            decoded_token_bytes_[i]  = filler;
            special_token_ids_[i]    = true;
            control_token_ids_[i]    = true;
            special_tokens_.push_back(SpecialTokenEntry{static_cast<int>(i), filler, true});
        }
    }

    // Sort special tokens longest-first for greedy matching when parse_added_tokens=true.
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const SpecialTokenEntry& a, const SpecialTokenEntry& b) {
                  return a.content.size() != b.content.size() ? a.content.size() > b.content.size()
                                                              : a.id < b.id;
              });
    for (std::size_t i = 0; i < special_tokens_.size(); ++i) {
        if (!special_tokens_[i].content.empty()) {
            special_candidates_[static_cast<unsigned char>(special_tokens_[i].content[0])].push_back(i);
        }
    }

    // 2. Parse BPE vocab (ranks 0 .. inner_sz - 1 -> token IDs num_special_tokens_ + rank).
    const Json& vocab = root.at("vocab");
    if (!vocab.is_array() || vocab.size() < inner_sz) {
        throw std::invalid_argument("tekken.json: vocab shorter than vocab_size - num_special_tokens");
    }
    std::vector<std::string> by_rank(inner_sz);
    for (std::size_t i = 0; i < inner_sz; ++i) {
        const Json& entry = vocab[i];
        const int rank    = entry.at("rank").get<int>();
        if (rank < 0 || static_cast<std::size_t>(rank) >= inner_sz) {
            throw std::invalid_argument("tekken.json: vocab rank out of range");
        }
        std::string raw_bytes = decode_base64(entry.at("token_bytes").get<std::string>());
        by_rank[static_cast<std::size_t>(rank)]                             = raw_bytes;
        decoded_token_bytes_[num_special_tokens_ + static_cast<std::size_t>(rank)] = std::move(raw_bytes);
    }
    rank_table_.build(by_rank);
#ifdef CHONKENGINE_HAVE_BLOOD_HOST
    blood_bpe_table_ = build_blood_bpe_table(decoded_token_bytes_, num_special_tokens_);
#endif

    // 3. Parse model_settings_builder if present.
    if (root.contains("model_settings_builder") && root.at("model_settings_builder").is_object()) {
        const Json& msb = root.at("model_settings_builder");
        if (msb.contains("reasoning_effort") && msb.at("reasoning_effort").is_object()) {
            const Json& re = msb.at("reasoning_effort");
            if (re.contains("default") && re.at("default").is_string()) {
                default_reasoning_effort_ = re.at("default").get<std::string>();
            }
            if (re.contains("values") && re.at("values").is_array()) {
                valid_reasoning_efforts_.clear();
                for (const Json& v : re.at("values")) {
                    if (v.is_string()) valid_reasoning_efforts_.push_back(v.get<std::string>());
                }
            }
        }
    }

    const int eos = special_token_id("</s>");
    default_stop_token_ids_ = {eos >= 0 ? eos : dims::kTokEos};
}

int Tokenizer::special_token_id(std::string_view token_str) const noexcept {
    for (const SpecialTokenEntry& e : special_tokens_) {
        if (e.content == token_str) return e.id;
    }
    return -1;
}

bool Tokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < special_token_ids_.size() &&
           special_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_control_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < control_token_ids_.size() &&
           control_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < valid_token_ids_.size() &&
           valid_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return decoded_token_bytes_.size() == size;
}

void Tokenizer::encode_piece_bpe(std::string_view piece, std::vector<int>& out,
                                 std::size_t max_tokens) const {
    if (piece.empty() || out.size() >= max_tokens) return;

    // Fast path: whole piece is directly in vocab!
    const int direct = rank_table_.find_rank(piece);
    if (direct >= 0) {
        out.push_back(static_cast<int>(num_special_tokens_) + direct);
        return;
    }
    const std::size_t len = piece.size();
    if (len == 1u) {
        out.push_back(static_cast<int>(num_special_tokens_) +
                      static_cast<unsigned char>(piece[0]));
        return;
    }

    constexpr int kInf = std::numeric_limits<int>::max();

    // Fast path 2: stack-allocated zero-heap BPE merge for pieces <= 254 bytes (99.99% of pieces).
    if (len <= 254u) {
        std::array<std::uint32_t, 256> p_start{};
        std::array<int, 256> p_rank{};
        std::size_t count = len + 1u;
        for (std::size_t i = 0; i < count; ++i) {
            p_start[i] = static_cast<std::uint32_t>(i);
            p_rank[i]  = kInf;
        }
        const auto get_rank = [&](std::size_t idx) noexcept -> int {
            if (idx + 2u >= count) return kInf;
            const std::size_t b = p_start[idx];
            const std::size_t e = p_start[idx + 2u];
            const int r         = rank_table_.find_rank(piece.substr(b, e - b));
            return r >= 0 ? r : kInf;
        };
        for (std::size_t i = 0; i + 2u < count; ++i) {
            p_rank[i] = get_rank(i);
        }
        while (count > 2u) {
            int best_rank       = kInf;
            std::size_t best_i  = 0;
            const std::size_t m = count - 2u;
            for (std::size_t i = 0; i < m; ++i) {
                if (p_rank[i] < best_rank) {
                    best_rank = p_rank[i];
                    best_i    = i;
                }
            }
            if (best_rank == kInf) break;
            for (std::size_t k = best_i + 1u; k + 1u < count; ++k) {
                p_start[k] = p_start[k + 1u];
                p_rank[k]  = p_rank[k + 1u];
            }
            --count;
            p_rank[best_i] = get_rank(best_i);
            if (best_i > 0u) {
                p_rank[best_i - 1u] = get_rank(best_i - 1u);
            }
        }
        for (std::size_t i = 0; i + 1u < count && out.size() < max_tokens; ++i) {
            const std::size_t b = p_start[i];
            const std::size_t e = p_start[i + 1u];
            const int r         = rank_table_.find_rank(piece.substr(b, e - b));
            if (r < 0) {
                for (std::size_t k = b; k < e && out.size() < max_tokens; ++k) {
                    out.push_back(static_cast<int>(num_special_tokens_) +
                                  static_cast<unsigned char>(piece[k]));
                }
            } else {
                out.push_back(static_cast<int>(num_special_tokens_) + r);
            }
        }
        return;
    }

    // Long piece (> 254 bytes): O(L log L) doubly-linked list + min-heap with exact leftmost
    // tie-breaking matching tiktoken byte_pair_merge.
    constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
    struct HeapItem {
        int rank;
        std::uint32_t idx;
        std::uint32_t mid;
        bool operator>(const HeapItem& o) const noexcept {
            return rank != o.rank ? rank > o.rank : idx > o.idx;
        }
    };

    const std::size_t n_nodes = len + 1u;
    std::vector<std::uint32_t> prev(n_nodes, kNone);
    std::vector<std::uint32_t> next(n_nodes, kNone);
    std::vector<int> cur_rank(n_nodes, kInf);
    std::vector<std::uint8_t> alive(n_nodes, 1u);
    for (std::size_t i = 0; i < n_nodes; ++i) {
        if (i > 0u) prev[i] = static_cast<std::uint32_t>(i - 1u);
        if (i + 1u < n_nodes) next[i] = static_cast<std::uint32_t>(i + 1u);
    }

    std::vector<HeapItem> heap_buf;
    heap_buf.reserve(len);
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq(
        std::greater<HeapItem>{}, std::move(heap_buf));

    for (std::size_t i = 0; i + 2u < n_nodes; ++i) {
        const int r = rank_table_.find_rank(piece.substr(i, 2u));
        if (r >= 0) {
            cur_rank[i] = r;
            pq.push(HeapItem{r, static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(i + 1u)});
        }
    }

    while (!pq.empty()) {
        const HeapItem top = pq.top();
        pq.pop();
        const std::uint32_t idx = top.idx;
        const std::uint32_t mid = top.mid;
        if (!alive[idx] || !alive[mid] || next[idx] != mid || cur_rank[idx] != top.rank) {
            continue;
        }
        const std::uint32_t nxt = next[mid];
        if (nxt == kNone) continue;

        alive[mid] = 0u;
        next[idx]  = nxt;
        prev[nxt]  = idx;

        const std::uint32_t nxt2 = next[nxt];
        if (nxt2 != kNone) {
            const int nr = rank_table_.find_rank(piece.substr(idx, nxt2 - idx));
            cur_rank[idx] = nr >= 0 ? nr : kInf;
            if (nr >= 0) pq.push(HeapItem{nr, idx, nxt});
        } else {
            cur_rank[idx] = kInf;
        }

        const std::uint32_t p = prev[idx];
        if (p != kNone) {
            const int pr = rank_table_.find_rank(piece.substr(p, nxt - p));
            cur_rank[p]  = pr >= 0 ? pr : kInf;
            if (pr >= 0) pq.push(HeapItem{pr, p, idx});
        }
    }

    for (std::uint32_t i = 0; next[i] != kNone && out.size() < max_tokens; i = next[i]) {
        const std::uint32_t e = next[i];
        const int r           = rank_table_.find_rank(piece.substr(i, e - i));
        if (r < 0) {
            for (std::uint32_t k = i; k < e && out.size() < max_tokens; ++k) {
                out.push_back(static_cast<int>(num_special_tokens_) +
                              static_cast<unsigned char>(piece[k]));
            }
        } else {
            out.push_back(static_cast<int>(num_special_tokens_) + r);
        }
    }
}

void Tokenizer::encode_plain_chunk(std::string_view text, std::vector<int>& out,
                                   std::size_t max_tokens) const {
    if (text.empty() || out.size() >= max_tokens) return;

    std::size_t pos = 0;
    const auto emit_piece = [&](std::string_view piece) {
        encode_piece_bpe(piece, out, max_tokens);
    };
    const auto at_limit = [&]() noexcept -> bool { return out.size() >= max_tokens; };

    while (pos < text.size() && out.size() < max_tokens) {
        if (static_cast<unsigned char>(text[pos]) < 0x80u) {
            std::uint32_t stop_reason = 0u;
#ifdef CHONKENGINE_HAVE_BLOOD_HOST
            if (blood_bpe_table_ && chonkengine::blood_host::ensure_thread_registered()) {
                const BloodBpeTable& tbl = *blood_bpe_table_;
                thread_local std::vector<std::int32_t> blood_out;
                constexpr std::size_t kBloodChunkCap = 131072u;
                while (pos < text.size() && out.size() < max_tokens) {
                    const std::size_t rem_tokens = max_tokens - out.size();
                    const std::size_t out_len    = std::min<std::size_t>(rem_tokens, kBloodChunkCap);
                    if (blood_out.size() < out_len) blood_out.resize(out_len);
                    const std::string_view rem = text.substr(pos);
                    const chonk_host_BpePrefixOut r = chonk_blood_bpe_encode_ascii_prefix(
                        tbl.slots.data(), tbl.slots.size(),
                        tbl.arena.data(), tbl.arena.size(),
                        static_cast<std::int32_t>(num_special_tokens_),
                        reinterpret_cast<const std::uint8_t*>(rem.data()), rem.size(),
                        blood_out.data(), out_len, static_cast<std::uint64_t>(rem_tokens));
                    if (chonk_host_last_trap_code() != 0 || r.stopped_reason == 4u) {
                        stop_reason = 4u;
                        break;
                    }
                    if (r.tokens_written > 0u) {
                        out.insert(out.end(), blood_out.data(),
                                   blood_out.data() + static_cast<std::size_t>(r.tokens_written));
                    }
                    pos += static_cast<std::size_t>(r.bytes_consumed);
                    stop_reason = r.stopped_reason;
                    if (stop_reason != 3u) break;  // STOP_OUT_FULL loops to continue ASCII!
                    if (r.bytes_consumed == 0u) break;
                }
                if (stop_reason == 0u || pos >= text.size() || out.size() >= max_tokens) {
                    break;
                }
                if (stop_reason == 1u || stop_reason == 2u) {
                    pos = scan_unicode_until_ascii_reentry(text, pos, emit_piece, at_limit);
                    continue;
                }
            }
#endif
            // Blood-OFF (or Blood unavailable) streaming ASCII prefix path.
            const std::size_t consumed =
                encode_ascii_prefix_cpp(text.substr(pos), emit_piece, at_limit, stop_reason);
            pos += consumed;
            if (pos >= text.size() || out.size() >= max_tokens) break;
        }
        // Handle local non-ASCII / >254B piece window and re-enter ASCII fast path immediately.
        pos = scan_unicode_until_ascii_reentry(text, pos, emit_piece, at_limit);
    }
}

void Tokenizer::encode_plain(std::string_view text, std::vector<int>& out,
                             std::size_t max_tokens) const {
    if (text.empty() || out.size() >= max_tokens) return;

    const std::size_t rem_tokens = max_tokens - out.size();
    constexpr std::size_t kParallelThreshold = 32768u;
    if (text.size() < kParallelThreshold || rem_tokens <= 4096u) {
        encode_plain_chunk(text, out, max_tokens);
        return;
    }

    auto& pool = BpeThreadPool::instance();
    const std::size_t max_par = pool.max_parallelism();
    const std::size_t desired_chunks =
        std::min<std::size_t>(max_par, std::max<std::size_t>(2u, text.size() / kParallelThreshold));
    if (desired_chunks <= 1u) {
        encode_plain_chunk(text, out, max_tokens);
        return;
    }

    // Partition text at mathematically invariant Tekken v15 split boundaries (Rule A / B / C).
    std::vector<std::size_t> cuts;
    cuts.reserve(desired_chunks + 1u);
    cuts.push_back(0u);
    const std::size_t step = text.size() / desired_chunks;
    for (std::size_t c = 1u; c < desired_chunks; ++c) {
        const std::size_t target  = c * step;
        const std::size_t min_off = cuts.back() + 1024u;
        const std::size_t max_off =
            (c + 1u < desired_chunks) ? std::min(text.size() - 1024u, (c + 1u) * step)
                                      : (text.size() > 1024u ? text.size() - 1024u : text.size());
        if (min_off >= max_off) break;
        const std::size_t cut = find_exact_split_offset(text, target, min_off, max_off);
        if (cut > cuts.back() && cut < text.size()) {
            cuts.push_back(cut);
        }
    }
    cuts.push_back(text.size());

    const std::size_t num_chunks = cuts.size() - 1u;
    if (num_chunks <= 1u) {
        encode_plain_chunk(text, out, max_tokens);
        return;
    }

    std::vector<std::vector<int>> chunk_outs(num_chunks);
    pool.parallel_for(num_chunks, [&](std::size_t idx) {
        const std::string_view slice = text.substr(cuts[idx], cuts[idx + 1u] - cuts[idx]);
        auto& local                  = chunk_outs[idx];
        local.reserve(slice.size() / 3u + 16u);
        encode_plain_chunk(slice, local, rem_tokens);
    });

    std::size_t total_new = 0;
    for (const auto& v : chunk_outs) total_new += v.size();
    const std::size_t to_copy = std::min(total_new, rem_tokens);
    out.reserve(out.size() + to_copy);
    for (const auto& v : chunk_outs) {
        if (out.size() >= max_tokens) break;
        const std::size_t take = std::min(v.size(), max_tokens - out.size());
        out.insert(out.end(), v.begin(), v.begin() + static_cast<std::ptrdiff_t>(take));
    }
}

void Tokenizer::encode_into(std::string_view text, std::vector<int>& out,
                            EncodeOptions options) const {
    if (text.empty() || options.max_tokens == 0u) return;
    const std::size_t limit =
        (options.max_tokens >= std::numeric_limits<std::size_t>::max() - out.size())
            ? std::numeric_limits<std::size_t>::max()
            : out.size() + options.max_tokens;
    const std::size_t est_add = std::min<std::size_t>(text.size() / 3u + 8u, options.max_tokens);
    if (out.capacity() < out.size() + est_add) {
        out.reserve(out.size() + est_add);
    }

    if (!options.parse_added_tokens) {
        encode_plain(text, out, limit);
        return;
    }

    std::size_t plain_start = 0;
    std::size_t pos         = 0;
    while (pos < text.size() && out.size() < limit) {
        const auto& cands       = special_candidates_[static_cast<unsigned char>(text[pos])];
        int matched_id          = -1;
        std::size_t matched_len = 0;
        for (const std::size_t idx : cands) {
            const SpecialTokenEntry& st = special_tokens_[idx];
            if (text.substr(pos).starts_with(st.content)) {
                matched_id  = st.id;
                matched_len = st.content.size();
                break;
            }
        }
        if (matched_id >= 0) {
            if (pos > plain_start) {
                encode_plain(text.substr(plain_start, pos - plain_start), out, limit);
            }
            if (out.size() < limit) {
                out.push_back(matched_id);
            }
            pos += matched_len;
            plain_start = pos;
        } else {
            ++pos;
        }
    }
    if (plain_start < text.size() && out.size() < limit) {
        encode_plain(text.substr(plain_start), out, limit);
    }
}

std::vector<int> Tokenizer::encode(std::string_view text, EncodeOptions options) const {
    std::vector<int> out;
    encode_into(text, out, options);
    return out;
}

DecodedTokenView Tokenizer::decoded_token(int id) const {
    if (!is_valid_token(id)) {
        throw std::out_of_range("token id out of range: " + std::to_string(id));
    }
    return DecodedTokenView{
        .bytes   = decoded_token_bytes_[static_cast<std::size_t>(id)],
        .special = special_token_ids_[static_cast<std::size_t>(id)],
    };
}

std::string_view Tokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    const DecodedTokenView v = decoded_token(id);
    if (skip_special_tokens && v.special) return {};
    return v.bytes;
}

std::string Tokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string out;
    for (const int id : ids) {
        if (!options.stop_token_ids.empty() &&
            std::find(options.stop_token_ids.begin(), options.stop_token_ids.end(), id) !=
                options.stop_token_ids.end()) {
            break;
        }
        const std::string_view bytes = decode_token_bytes(id, options.skip_special_tokens);
        out.append(bytes);
    }
    return out;
}

}  // namespace chonkengine::text
