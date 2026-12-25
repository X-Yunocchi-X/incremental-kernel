#pragma once

// ============================================================================
// incremental-kernel - Runtime Primitives (C++17, zero external dependencies)
//
// Origin: Extracted and generalized from our validated hand-written C++17
// baseline (`benchmarks/async_baseline/handwritten_cpp/main.cpp`), keeping the
// original benchmark untouched as an independent competitor baseline.
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ik::runtime {

inline constexpr double kDefaultEps = 1e-12;
inline constexpr double kQuietNaN = std::numeric_limits<double>::quiet_NaN();

// ----------------------------------------------------------------------------
// 1. Fixed-capacity circular monotonic deque (zero heap allocation, O(1) amort.)
//    Ties are broken strictly in favor of the newest sample (smaller age):
//      IsMin == true  -> pop back while back.val >= val
//      IsMin == false -> pop back while back.val <= val
// ----------------------------------------------------------------------------
template <size_t W, bool IsMin>
struct MonoDeque {
    static_assert(W >= 1, "Window size W must be >= 1");
    static constexpr size_t kCap = W + 1;

    struct Entry {
        uint64_t seq;
        double val;
    };

    Entry buf[kCap]{};
    uint32_t head = 0;
    uint32_t tail = 0;

    inline void reset() noexcept { head = tail = 0; }
    inline bool empty() const noexcept { return head == tail; }

    inline void push(uint64_t seq, double val) noexcept {
        if (head != tail && buf[head].seq + W <= seq) {
            head = (head + 1 == kCap) ? 0 : (head + 1);
        }
        while (head != tail) {
            const uint32_t back = (tail == 0) ? static_cast<uint32_t>(kCap - 1) : (tail - 1);
            if constexpr (IsMin) {
                if (buf[back].val >= val) {
                    tail = back;
                } else {
                    break;
                }
            } else {
                if (buf[back].val <= val) {
                    tail = back;
                } else {
                    break;
                }
            }
        }
        buf[tail] = {seq, val};
        tail = (tail + 1 == kCap) ? 0 : (tail + 1);
    }

    inline double value() const noexcept { return buf[head].val; }
    inline double value_for_window(size_t w, uint64_t cur_seq) const noexcept {
        if (w >= W) return buf[head].val;
        const uint32_t len = (tail >= head) ? (tail - head) : static_cast<uint32_t>(kCap - head + tail);
        uint32_t lo = 0;
        uint32_t hi = len - 1;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            uint32_t idx = head + mid;
            if (idx >= kCap) idx -= static_cast<uint32_t>(kCap);
            if (buf[idx].seq + w <= cur_seq) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        uint32_t res_idx = head + lo;
        if (res_idx >= kCap) res_idx -= static_cast<uint32_t>(kCap);
        return buf[res_idx].val;
    }
    inline uint64_t front_seq() const noexcept { return buf[head].seq; }
    inline double age(uint64_t cur_seq) const noexcept {
        return static_cast<double>(cur_seq - buf[head].seq);
    }
};

// ----------------------------------------------------------------------------
// 1b. Multi-window shared monotonic deque with O(1) per-window head cursors
//     Shares one buffer of capacity WMax + 1 across M >= 1 fixed windows.
// ----------------------------------------------------------------------------
template <size_t WMax, bool IsMin, size_t M>
struct SharedMonoDequeCursor {
    static_assert(WMax >= 1, "WMax must be >= 1");
    static_assert(M >= 1, "M must be >= 1");
    static constexpr size_t kCap = WMax + 1;

    struct Entry {
        uint64_t seq;
        double val;
    };

    Entry buf[kCap]{};
    uint32_t head = 0;
    uint32_t tail = 0;
    uint32_t win_head[M]{};

    inline void reset() noexcept {
        head = tail = 0;
        for (size_t k = 0; k < M; ++k) win_head[k] = 0;
    }

    inline bool empty() const noexcept { return head == tail; }

    inline void push(uint64_t seq, double val, const size_t (&windows)[M]) noexcept {
        const bool was_empty = (head == tail);
        if (!was_empty && buf[head].seq + WMax <= seq) {
            const uint32_t old_head = head;
            head = (head + 1 == kCap) ? 0 : (head + 1);
            for (size_t k = 0; k < M; ++k) {
                if (win_head[k] == old_head) win_head[k] = head;
            }
        }
        while (head != tail) {
            const uint32_t back = (tail == 0) ? static_cast<uint32_t>(kCap - 1) : (tail - 1);
            if constexpr (IsMin) {
                if (buf[back].val >= val) {
                    tail = back;
                } else {
                    break;
                }
            } else {
                if (buf[back].val <= val) {
                    tail = back;
                } else {
                    break;
                }
            }
        }
        const uint32_t write_idx = tail;
        buf[write_idx] = {seq, val};
        tail = (write_idx + 1 == kCap) ? 0 : (write_idx + 1);

        if (was_empty || head == write_idx) {
            for (size_t k = 0; k < M; ++k) win_head[k] = write_idx;
            return;
        }
        for (size_t k = 0; k < M; ++k) {
            uint32_t p = win_head[k];
            const bool in_prefix = (head < write_idx)
                ? (p >= head && p < write_idx)
                : (p >= head || p < write_idx);
            if (!in_prefix) {
                win_head[k] = write_idx;
            } else {
                const size_t wk = windows[k];
                while (p != write_idx && buf[p].seq + wk <= seq) {
                    p = (p + 1 == kCap) ? 0 : (p + 1);
                }
                win_head[k] = p;
            }
        }
    }

    inline double value(size_t k) const noexcept { return buf[win_head[k]].val; }
};

// ----------------------------------------------------------------------------
// 2. Shared window-family cursor and fixed-capacity ring buffer (zero heap alloc)
//    Multiple fields and multiple window lengths W <= Cap share one RingCursor<Cap>.
// ----------------------------------------------------------------------------
template <size_t Cap>
struct RingCursor {
    static_assert(Cap >= 1, "RingCursor capacity must be >= 1");
    uint32_t pos = 0;
    uint64_t count = 0;

    inline void reset() noexcept {
        pos = 0;
        count = 0;
    }

    // Index of the element that is about to be evicted for a window of length w
    // (must be called BEFORE writing the new sample at `pos` and calling `advance()`).
    inline uint32_t evict_index(size_t w) const noexcept {
        if (w == Cap) {
            return pos;
        }
        return static_cast<uint32_t>((pos + Cap - w) % Cap);
    }

    // Index of the element `age` steps before the most recently written element
    // (must be called AFTER `advance()`; age=0 is latest, age=1 is previous, ...).
    inline uint32_t lag_index_after_advance(size_t age) const noexcept {
        return static_cast<uint32_t>((pos + Cap - 1 - age) % Cap);
    }

    inline void advance() noexcept {
        pos = (pos + 1 == Cap) ? 0 : (pos + 1);
        ++count;
    }
};

template <typename T, size_t Cap>
struct RingBuffer {
    static_assert(Cap >= 1, "RingBuffer capacity must be >= 1");
    T data[Cap]{};

    inline void reset() noexcept {
        for (size_t i = 0; i < Cap; ++i) data[i] = T{};
    }

    inline T at(uint32_t idx) const noexcept { return data[idx]; }
    inline void write(uint32_t pos, T val) noexcept { data[pos] = val; }
};

// ----------------------------------------------------------------------------
// 3. Plain rolling sum & rolling NaN-mask accumulator (O(1) per event)
// ----------------------------------------------------------------------------
struct RollingSum {
    double sum = 0.0;

    inline void reset() noexcept { sum = 0.0; }
    inline void add(double x) noexcept { sum += x; }
    inline void remove(double old_x) noexcept { sum -= old_x; }
    inline void update(double x, bool evict, double old_x) noexcept {
        if (evict) sum -= old_x;
        sum += x;
    }
    inline double value() const noexcept { return sum; }
};

struct RollingNanMask {
    uint32_t nan_count = 0;

    inline void reset() noexcept { nan_count = 0; }
    inline void update(uint8_t is_nan, bool evict, uint8_t old_is_nan) noexcept {
        if (evict) nan_count -= static_cast<uint32_t>(old_is_nan);
        nan_count += static_cast<uint32_t>(is_nan);
    }
    inline bool has_nan() const noexcept { return nan_count > 0; }
};

// ----------------------------------------------------------------------------
// 4. Shifted-mean incremental moments (ddof = 1) with optional:
//    - periodic re-anchoring (using caller's shared RingBuffer<double, Cap>)
//    - consecutive-identical-value exact-zero variance guard (inspired by
//      pandas / Point72 CSP Variance::m_consecutiveValueCount)
// ----------------------------------------------------------------------------
struct ShiftedMoments {
    double anchor = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double last_val = 0.0;
    uint64_t consecutive_same = 0;
    bool initialized = false;

    inline void reset() noexcept {
        anchor = 0.0;
        s1 = 0.0;
        s2 = 0.0;
        last_val = 0.0;
        consecutive_same = 0;
        initialized = false;
    }

    inline void update(double x, bool evict, double old_x) noexcept {
        if (!initialized) {
            anchor = x;
            last_val = x;
            consecutive_same = 1;
            initialized = true;
        } else {
            consecutive_same = (x == last_val) ? (consecutive_same + 1) : 1;
            last_val = x;
        }
        if (evict) {
            const double od = old_x - anchor;
            s1 -= od;
            s2 -= od * od;
        }
        const double d = x - anchor;
        s1 += d;
        s2 += d * d;
    }

    // Re-anchor to the exact window mean over the latest `w` samples in `ring`
    // (called AFTER `cursor.advance()`). Eliminates long-horizon drift error.
    template <size_t Cap>
    inline void reanchor(const RingBuffer<double, Cap> &ring,
                         const RingCursor<Cap> &cursor,
                         size_t w) noexcept {
        const size_t n = (cursor.count < w) ? static_cast<size_t>(cursor.count) : w;
        if (n == 0) return;
        double sum = 0.0;
        for (size_t age = 0; age < n; ++age) {
            sum += ring.at(cursor.lag_index_after_advance(age));
        }
        anchor = sum / static_cast<double>(n);
        double a1 = 0.0;
        double a2 = 0.0;
        for (size_t age = 0; age < n; ++age) {
            const double d = ring.at(cursor.lag_index_after_advance(age)) - anchor;
            a1 += d;
            a2 += d * d;
        }
        s1 = a1;
        s2 = a2;
    }

    inline double mean(size_t w) const noexcept {
        return anchor + s1 / static_cast<double>(w);
    }

    // Sample variance (ddof = 1). Returns quiet NaN if w < 2 or count < w (warmup).
    // When `ExactZeroGuard == true`, returns exact 0.0 if all `w` samples are identical.
    template <bool ExactZeroGuard = true>
    inline double variance(size_t w, uint64_t count) const noexcept {
        if (w < 2 || count < w) return kQuietNaN;
        if constexpr (ExactZeroGuard) {
            if (consecutive_same >= w) return 0.0;
        }
        const double wf = static_cast<double>(w);
        const double v = (s2 - (s1 * s1) / wf) / static_cast<double>(w - 1);
        return (v > 0.0) ? v : 0.0;
    }

    template <bool ExactZeroGuard = true>
    inline double variance(size_t w) const noexcept {
        if (w < 2) return kQuietNaN;
        if constexpr (ExactZeroGuard) {
            if (consecutive_same >= w) return 0.0;
        }
        const double wf = static_cast<double>(w);
        const double v = (s2 - (s1 * s1) / wf) / static_cast<double>(w - 1);
        return (v > 0.0) ? v : 0.0;
    }

    template <bool ExactZeroGuard = true>
    inline double stddev(size_t w, uint64_t count) const noexcept {
        if (w < 2 || count < w) return kQuietNaN;
        if constexpr (ExactZeroGuard) {
            if (consecutive_same >= w) return 0.0;
        }
        const double v = variance<false>(w);
        return (v > 0.0) ? std::sqrt(v) : 0.0;
    }

    template <bool ExactZeroGuard = true>
    inline double stddev(size_t w) const noexcept {
        if (w < 2) return kQuietNaN;
        if constexpr (ExactZeroGuard) {
            if (consecutive_same >= w) return 0.0;
        }
        const double v = variance<false>(w);
        return (v > 0.0) ? std::sqrt(v) : 0.0;
    }
};

// ----------------------------------------------------------------------------
// 5. Scalar EMA (seeded on first sample, branch-minimal steady state)
// ----------------------------------------------------------------------------
struct EmaState {
    double value = kQuietNaN;
    bool initialized = false;

    inline void reset() noexcept {
        value = kQuietNaN;
        initialized = false;
    }

    inline double update(double x, double alpha) noexcept {
        if (!initialized) {
            value = x;
            initialized = true;
        } else {
            value = alpha * x + (1.0 - alpha) * value;
        }
        return value;
    }
};

} // namespace ik::runtime
