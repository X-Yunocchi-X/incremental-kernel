// ============================================================================
// Runtime Primitives Unit Tests & Empirical Numerical/Cost Comparison
//
// - Uses custom IK_CHECK macro (NEVER disabled by NDEBUG in Release builds).
// - Separates correctness verification from performance timing.
// - Consumes all computed values into volatile sink to prevent DCE.
// - Measures actual periodic re-anchor cost (not theoretical estimate).
// - Uses independent two-pass double reference; reports absolute error near 0.
// ============================================================================

#include "runtime/ik_primitives.hpp"
#include "event_wire.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

int g_checks_run = 0;
int g_checks_failed = 0;

#define IK_CHECK(cond, msg)                                                              \
    do {                                                                                 \
        ++g_checks_run;                                                                  \
        if (!(cond)) {                                                                   \
            ++g_checks_failed;                                                           \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " " << (msg)        \
                      << "\n";                                                           \
        }                                                                                \
    } while (0)

bool pin_core0() {
#ifdef _WIN32
    return SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1)) != 0;
#else
    return false;
#endif
}

// Independent two-pass reference for sum, mean, sample variance (ddof=1), and exact homogeneous flag
struct TwoPassRef {
    double sum = 0.0;
    double mean = 0.0;
    double var = 0.0;
    double stddev = 0.0;
    bool all_identical = false;
};

TwoPassRef compute_two_pass(const double *data, size_t end_inclusive, size_t w) {
    TwoPassRef r{};
    const size_t start = end_inclusive + 1 - w;
    double s = 0.0;
    bool same = true;
    const double first = data[start];
    for (size_t i = start; i <= end_inclusive; ++i) {
        s += data[i];
        if (data[i] != first) same = false;
    }
    const double m = s / static_cast<double>(w);
    double sse = 0.0;
    for (size_t i = start; i <= end_inclusive; ++i) {
        const double d = data[i] - m;
        sse += d * d;
    }
    r.sum = s;
    r.mean = m;
    r.all_identical = same;
    r.var = same ? 0.0 : (sse / static_cast<double>(w - 1));
    r.stddev = std::sqrt(r.var);
    return r;
}

// ----------------------------------------------------------------------------
// 1. Unit Tests (Always active under Release /O2 /DNDEBUG)
// ----------------------------------------------------------------------------
void run_unit_tests() {
    using namespace ik::runtime;

    // 1.1 MonoDeque<4, true> (Min) and MonoDeque<4, false> (Max) with ties & expiry
    {
        MonoDeque<4, true> dmin;
        MonoDeque<4, false> dmax;
        const double vals[] = {10.0, 8.0, 8.0, 9.0, 11.0, 7.0, 7.0};
        for (uint64_t i = 0; i < 7; ++i) {
            dmin.push(i, vals[i]);
            dmax.push(i, vals[i]);
            if (i == 2) {
                // Window [10, 8, 8]: tie on min=8 must prefer newest seq=2 (age=0)
                IK_CHECK(dmin.value() == 8.0, "MonoDeque min tie value");
                IK_CHECK(dmin.front_seq() == 2, "MonoDeque min tie prefers newest seq");
                IK_CHECK(dmax.value() == 10.0 && dmax.front_seq() == 0, "MonoDeque max value");
            } else if (i == 4) {
                // Window [8, 8, 9, 11]: seq=0 expired
                IK_CHECK(dmin.value() == 8.0 && dmin.front_seq() == 2, "MonoDeque expiry min");
                IK_CHECK(dmax.value() == 11.0 && dmax.front_seq() == 4, "MonoDeque expiry max");
            } else if (i == 6) {
                // Window [9, 11, 7, 7]: tie on min=7 prefers seq=6
                IK_CHECK(dmin.value() == 7.0 && dmin.front_seq() == 6, "MonoDeque min newest tie");
                IK_CHECK(dmax.value() == 11.0 && dmax.front_seq() == 4, "MonoDeque max retained");
            }
        }
    }

    // 1.2 Shared RingCursor<200> + RingBuffer<double, 200> across W=10, 50, 200
    {
        RingCursor<200> cur;
        RingBuffer<double, 200> buf;
        RollingSum s10, s50, s200;
        std::vector<double> hist;
        for (int i = 1; i <= 350; ++i) {
            const double x = static_cast<double>(i) * 0.5;
            hist.push_back(x);
            s10.update(x, cur.count >= 10, cur.count >= 10 ? buf.at(cur.evict_index(10)) : 0.0);
            s50.update(x, cur.count >= 50, cur.count >= 50 ? buf.at(cur.evict_index(50)) : 0.0);
            s200.update(x, cur.count >= 200, cur.count >= 200 ? buf.at(cur.evict_index(200)) : 0.0);
            buf.write(cur.pos, x);
            cur.advance();
            if (cur.count >= 200) {
                const auto r10 = compute_two_pass(hist.data(), hist.size() - 1, 10);
                const auto r50 = compute_two_pass(hist.data(), hist.size() - 1, 50);
                const auto r200 = compute_two_pass(hist.data(), hist.size() - 1, 200);
                IK_CHECK(std::abs(s10.value() - r10.sum) < 1e-11, "RingBuffer W=10 sum");
                IK_CHECK(std::abs(s50.value() - r50.sum) < 1e-10, "RingBuffer W=50 sum");
                IK_CHECK(std::abs(s200.value() - r200.sum) < 1e-9, "RingBuffer W=200 sum");
            }
        }
    }

    // 1.3 RollingNanMask exact entry and expiry
    {
        RingCursor<10> cur;
        RingBuffer<uint8_t, 10> nan_buf;
        RollingNanMask mask;
        for (int i = 0; i < 15; ++i) {
            const uint8_t is_nan = (i == 0 || i == 2) ? 1 : 0;
            const uint8_t old_nan = (cur.count >= 10) ? nan_buf.at(cur.evict_index(10)) : 0;
            mask.update(is_nan, cur.count >= 10, old_nan);
            nan_buf.write(cur.pos, is_nan);
            cur.advance();
            if (i < 12) {
                IK_CHECK(mask.has_nan(), "RollingNanMask should report NaN while in window");
            } else {
                IK_CHECK(!mask.has_nan(), "RollingNanMask should clear after NaN evicted");
            }
        }
    }

    // 1.4 EmaState
    {
        EmaState ema;
        IK_CHECK(std::isnan(ema.value), "EmaState starts NaN");
        const double alpha = 2.0 / 21.0;
        const double v0 = ema.update(100.0, alpha);
        IK_CHECK(v0 == 100.0, "EmaState seeds on first sample");
        const double v1 = ema.update(121.0, alpha);
        IK_CHECK(std::abs(v1 - (alpha * 121.0 + (1.0 - alpha) * 100.0)) < 1e-14, "EmaState recurrence");
    }

    // 1.5 ShiftedMoments: warmup/ddof=1, bidirectional non-constant <-> constant transitions, & reanchor
    {
        RingCursor<4> cur;
        RingBuffer<double, 4> ring;
        ShiftedMoments sm;
        // Sequence: [100, 102, 105, 105] (non-const) -> [105, 105, 105, 105] (const) -> [105, 105, 105, 107] (non-const)
        const std::vector<double> seq = {100.0, 102.0, 105.0, 105.0, 105.0, 105.0, 107.0, 107.0};
        IK_CHECK(std::isnan(sm.variance<true>(4, 0)), "ShiftedMoments count=0 -> NaN");
        IK_CHECK(std::isnan(sm.variance<true>(1, 1)), "ShiftedMoments w=1 ddof=1 -> NaN");
        for (size_t i = 0; i < seq.size(); ++i) {
            const bool ev = cur.count >= 4;
            const double old_x = ev ? ring.at(cur.evict_index(4)) : 0.0;
            sm.update(seq[i], ev, old_x);
            ring.write(cur.pos, seq[i]);
            cur.advance();
            if (cur.count < 4) {
                IK_CHECK(std::isnan(sm.variance<true>(4, cur.count)), "ShiftedMoments warmup var -> NaN");
                IK_CHECK(std::isnan(sm.stddev<true>(4, cur.count)), "ShiftedMoments warmup std -> NaN");
            } else {
                const auto ref = compute_two_pass(seq.data(), i, 4);
                const double got_v = sm.variance<true>(4, cur.count);
                const double got_s = sm.stddev<true>(4, cur.count);
                if (i == 5) {
                    // Non-constant -> Constant transition: exact 0.0
                    IK_CHECK(ref.all_identical && got_v == 0.0 && got_s == 0.0,
                             "ShiftedMoments non-const -> const exact zero");
                } else {
                    // Initial non-constant (i=3,4) and Constant -> Non-constant (i=6,7)
                    IK_CHECK(!ref.all_identical && got_v > 0.0, "ShiftedMoments non-const > 0");
                    IK_CHECK(std::abs(got_v - ref.var) < 1e-12, "ShiftedMoments bidirectional var accuracy");
                    IK_CHECK(std::abs(got_s - ref.stddev) < 1e-12, "ShiftedMoments bidirectional std accuracy");
                }
            }
        }
        sm.reanchor(ring, cur, 4);
        const auto ref_last = compute_two_pass(seq.data(), seq.size() - 1, 4);
        IK_CHECK(std::abs(sm.variance<true>(4, cur.count) - ref_last.var) < 1e-12,
                 "ShiftedMoments post-reanchor accuracy");
    }
}

// ----------------------------------------------------------------------------
// 2. Accuracy & Performance Comparison Harness (Separated Timing vs Verification)
// ----------------------------------------------------------------------------
struct SumMetrics {
    std::string name;
    size_t state_bytes = 0;
    double max_abs_err = 0.0;
    double ns_per_update = 0.0;
};

struct VarMetrics {
    std::string name;
    size_t state_bytes = 0;
    double max_abs_var_err = 0.0;
    double max_abs_std_err = 0.0;
    double max_zero_win_std_err = 0.0; // Absolute error on homogeneous (true var == 0) windows
    size_t zero_win_count = 0;
    size_t raw_neg_var_count = 0;
    double ns_per_update_steady = 0.0;
    double reanchor_single_call_ns = 0.0;
};

template <size_t W>
std::vector<SumMetrics> compare_sums(const std::vector<double> &series, size_t timing_reps) {
    using namespace ik::runtime;

    const size_t N = series.size();
    std::vector<TwoPassRef> refs(N);
    for (size_t i = W - 1; i < N; ++i) {
        refs[i] = compute_two_pass(series.data(), i, W);
    }

    // 1) Plain RollingSum
    SumMetrics m_plain{"plain_rolling_sum", sizeof(RollingSum), 0.0, 0.0};
    {
        RingCursor<W> cur;
        RingBuffer<double, W> ring;
        RollingSum rs;
        for (size_t i = 0; i < N; ++i) {
            const bool ev = cur.count >= W;
            const double ox = ev ? ring.at(cur.evict_index(W)) : 0.0;
            rs.update(series[i], ev, ox);
            ring.write(cur.pos, series[i]);
            cur.advance();
            if (cur.count >= W) {
                m_plain.max_abs_err = std::max(m_plain.max_abs_err, std::abs(rs.value() - refs[i].sum));
            }
        }
        // Timing (separate from verification)
        volatile double sink = 0.0;
        auto t0 = Clock::now();
        double acc = 0.0;
        for (size_t rep = 0; rep < timing_reps; ++rep) {
            cur.reset();
            ring.reset();
            rs.reset();
            for (size_t i = 0; i < N; ++i) {
                const bool ev = cur.count >= W;
                const double ox = ev ? ring.at(cur.evict_index(W)) : 0.0;
                rs.update(series[i], ev, ox);
                ring.write(cur.pos, series[i]);
                cur.advance();
                acc += rs.value();
            }
        }
        auto t1 = Clock::now();
        sink = acc;
        (void)sink;
        m_plain.ns_per_update =
            std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(N * timing_reps);
    }

    return {m_plain};
}

template <size_t W>
std::vector<VarMetrics> compare_variances(const std::vector<double> &series,
                                          size_t timing_reps,
                                          size_t reanchor_period = 2000) {
    using namespace ik::runtime;

    const size_t N = series.size();
    std::vector<TwoPassRef> refs(N);
    size_t zero_wins = 0;
    for (size_t i = W - 1; i < N; ++i) {
        refs[i] = compute_two_pass(series.data(), i, W);
        if (refs[i].all_identical) ++zero_wins;
    }

    // Measure actual single reanchor(W) call cost via repeated invocations on populated ring
    double measured_reanchor_ns = 0.0;
    {
        RingCursor<W> cur;
        RingBuffer<double, W> ring;
        ShiftedMoments sm;
        for (size_t i = 0; i < std::min(N, W); ++i) {
            sm.update(series[i], false, 0.0);
            ring.write(cur.pos, series[i]);
            cur.advance();
        }
        constexpr size_t kReanchorIters = 20000;
        volatile double sink = 0.0;
        double acc = 0.0;
        auto t0 = Clock::now();
        for (size_t it = 0; it < kReanchorIters; ++it) {
            sm.reanchor(ring, cur, W);
            acc += sm.s2;
        }
        auto t1 = Clock::now();
        sink = acc;
        (void)sink;
        measured_reanchor_ns =
            std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kReanchorIters);
    }

    auto eval_shifted = [&](const std::string &name, bool use_reanchor, bool use_zero_guard) -> VarMetrics {
        VarMetrics m{};
        m.name = name;
        m.state_bytes = sizeof(ShiftedMoments);
        m.zero_win_count = zero_wins;
        m.reanchor_single_call_ns = use_reanchor ? measured_reanchor_ns : 0.0;

        RingCursor<W> cur;
        RingBuffer<double, W> ring;
        ShiftedMoments sm;
        for (size_t i = 0; i < N; ++i) {
            const bool ev = cur.count >= W;
            const double ox = ev ? ring.at(cur.evict_index(W)) : 0.0;
            sm.update(series[i], ev, ox);
            ring.write(cur.pos, series[i]);
            cur.advance();
            if (use_reanchor && (cur.count % reanchor_period == 0)) {
                sm.reanchor(ring, cur, W);
            }
            if (cur.count >= W) {
                const double wf = static_cast<double>(W);
                const double raw_v = (sm.s2 - (sm.s1 * sm.s1) / wf) / static_cast<double>(W - 1);
                if (raw_v < 0.0) ++m.raw_neg_var_count;
                const double v = use_zero_guard ? sm.variance<true>(W) : sm.variance<false>(W);
                const double sd = use_zero_guard ? sm.stddev<true>(W) : sm.stddev<false>(W);
                m.max_abs_var_err = std::max(m.max_abs_var_err, std::abs(v - refs[i].var));
                m.max_abs_std_err = std::max(m.max_abs_std_err, std::abs(sd - refs[i].stddev));
                if (refs[i].all_identical) {
                    m.max_zero_win_std_err = std::max(m.max_zero_win_std_err, std::abs(sd));
                }
            }
        }

        // Pure timing loop (update + variance readout consumed to prevent DCE)
        volatile double sink = 0.0;
        double acc = 0.0;
        auto t0 = Clock::now();
        for (size_t rep = 0; rep < timing_reps; ++rep) {
            cur.reset();
            ring.reset();
            sm.reset();
            for (size_t i = 0; i < N; ++i) {
                const bool ev = cur.count >= W;
                const double ox = ev ? ring.at(cur.evict_index(W)) : 0.0;
                sm.update(series[i], ev, ox);
                ring.write(cur.pos, series[i]);
                cur.advance();
                if (use_reanchor && (cur.count % reanchor_period == 0)) {
                    sm.reanchor(ring, cur, W);
                }
                if (cur.count >= W) {
                    acc += use_zero_guard ? sm.variance<true>(W) : sm.variance<false>(W);
                }
            }
        }
        auto t1 = Clock::now();
        sink = acc;
        (void)sink;
        m.ns_per_update_steady =
            std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(N * timing_reps);
        return m;
    };

    // 1) Shifted fixed anchor (no zero guard)
    auto m1 = eval_shifted("shifted_fixed_no_guard", false, false);
    // 2) Shifted periodic reanchor (no zero guard)
    auto m2 = eval_shifted("shifted_reanchor_no_guard", true, false);
    // 3) Hybrid: Shifted + consecutive exact-zero guard (no reanchor)
    auto m3 = eval_shifted("hybrid_shifted_fixed_zero_guard", false, true);
    // 4) Hybrid: Shifted + periodic reanchor + consecutive exact-zero guard
    auto m4 = eval_shifted("hybrid_shifted_reanchor_zero_guard", true, true);

    return {m1, m2, m3, m4};
}

void print_json_sum(std::ostream &os, const std::vector<SumMetrics> &v) {
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ", ";
        os << "{\"name\": \"" << v[i].name << "\", \"state_bytes\": " << v[i].state_bytes
           << ", \"max_abs_err\": " << std::scientific << std::setprecision(4) << v[i].max_abs_err
           << ", \"ns_per_update\": " << std::fixed << std::setprecision(2) << v[i].ns_per_update << "}";
    }
    os << "]";
}

void print_json_var(std::ostream &os, const std::vector<VarMetrics> &v) {
    os << "[\n";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ",\n";
        os << "      {\"name\": \"" << v[i].name << "\", \"state_bytes\": " << v[i].state_bytes
           << ", \"max_abs_var_err\": " << std::scientific << std::setprecision(4) << v[i].max_abs_var_err
           << ", \"max_abs_std_err\": " << v[i].max_abs_std_err
           << ", \"max_zero_win_std_err\": " << v[i].max_zero_win_std_err
           << ", \"zero_win_count\": " << v[i].zero_win_count
           << ", \"raw_neg_var_count\": " << v[i].raw_neg_var_count
           << ", \"ns_per_update_steady\": " << std::fixed << std::setprecision(2) << v[i].ns_per_update_steady
           << ", \"reanchor_single_call_ns\": " << v[i].reanchor_single_call_ns << "}";
    }
    os << "\n    ]";
}

} // namespace

int main(int argc, char **argv) {
    const bool pinned = pin_core0();
    std::string aapl_path = "build/async_baseline/data/lobster_aapl_real.ikev";
    std::string out_json_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--aapl" && i + 1 < argc) aapl_path = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json_path = argv[++i];
    }

    // 1. Run all unit tests first (active in Release builds)
    run_unit_tests();
    if (g_checks_failed > 0) {
        std::cerr << "Unit tests FAILED: " << g_checks_failed << " / " << g_checks_run << "\n";
        return 1;
    }

    // 2. Load real LOBSTER AAPL trade prices
    ik_async::EventStream es = ik_async::load_event_stream(aapl_path);
    if (es.events.empty()) {
        std::cerr << "Failed to load AAPL events from: " << aapl_path << "\n";
        return 2;
    }
    std::vector<double> aapl_px;
    aapl_px.reserve(es.events.size() / 4);
    for (const auto &e : es.events) {
        if (e.kind == ik_async::EVENT_TRADE) aapl_px.push_back(e.f0);
    }
    IK_CHECK(aapl_px.size() == 6268, "Expected 6268 real LOBSTER AAPL trades");

    // 3. Real LOBSTER AAPL comparisons across W = 10, 50, 200
    auto sum_aapl_10 = compare_sums<10>(aapl_px, 400);
    auto sum_aapl_50 = compare_sums<50>(aapl_px, 400);
    auto sum_aapl_200 = compare_sums<200>(aapl_px, 400);

    auto var_aapl_10 = compare_variances<10>(aapl_px, 400);
    auto var_aapl_50 = compare_variances<50>(aapl_px, 400);
    auto var_aapl_200 = compare_variances<200>(aapl_px, 400);

    // 4. Isolated boundary stress series (NOT primary performance conclusions)
    // 4a) Extreme drift $100 -> $5,000 over 50,000 trades
    std::vector<double> drift_px(50000);
    for (size_t i = 0; i < drift_px.size(); ++i) {
        const double t = static_cast<double>(i) / 49999.0;
        const double osc = ((i % 7) - 3.0) * 0.05;
        drift_px[i] = 100.0 + 4900.0 * t + osc;
    }
    auto var_drift_200 = compare_variances<200>(drift_px, 40);

    // 4b) Constant price $585.33 over 5,000 trades
    std::vector<double> const_px(5000, 585.33);
    auto var_const_50 = compare_variances<50>(const_px, 200);

    // 4c) Tiny jitter around large price $10000 +/- 1e-6 over 5,000 trades
    std::vector<double> jitter_px(5000);
    for (size_t i = 0; i < jitter_px.size(); ++i) {
        jitter_px[i] = 10000.0 + ((i % 2 == 0) ? 1e-6 : -1e-6);
    }
    auto var_jitter_50 = compare_variances<50>(jitter_px, 200);

    std::ostringstream js;
    js << "{\n";
    js << "  \"affinity_pinned\": " << (pinned ? "true" : "false") << ",\n";
    js << "  \"unit_tests\": {\"checks_run\": " << g_checks_run << ", \"checks_failed\": " << g_checks_failed << "},\n";
    js << "  \"real_lobster_aapl\": {\n";
    js << "    \"num_trades\": " << aapl_px.size() << ",\n";
    js << "    \"sum_w10\": "; print_json_sum(js, sum_aapl_10); js << ",\n";
    js << "    \"sum_w50\": "; print_json_sum(js, sum_aapl_50); js << ",\n";
    js << "    \"sum_w200\": "; print_json_sum(js, sum_aapl_200); js << ",\n";
    js << "    \"var_w10\": "; print_json_var(js, var_aapl_10); js << ",\n";
    js << "    \"var_w50\": "; print_json_var(js, var_aapl_50); js << ",\n";
    js << "    \"var_w200\": "; print_json_var(js, var_aapl_200); js << "\n";
    js << "  },\n";
    js << "  \"isolated_boundary_stress\": {\n";
    js << "    \"extreme_drift_100_to_5000_w200\": "; print_json_var(js, var_drift_200); js << ",\n";
    js << "    \"constant_585_33_w50\": "; print_json_var(js, var_const_50); js << ",\n";
    js << "    \"tiny_jitter_10000_1e6_w50\": "; print_json_var(js, var_jitter_50); js << "\n";
    js << "  }\n";
    js << "}\n";

    const std::string json_str = js.str();
    if (!out_json_path.empty()) {
        std::ofstream ofs(out_json_path);
        ofs << json_str;
    }
    std::cout << json_str;
    return (g_checks_failed == 0) ? 0 : 1;
}
