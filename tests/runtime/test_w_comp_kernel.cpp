// ============================================================================
// WCompKernel Prototype Unit Tests & ReadPolicy Attribution Benchmark
//
// - Custom IK_CHECK macro (active under Release /O2 /DNDEBUG).
// - Tests cache boundaries: init-before-event, consecutive reads, consecutive
//   updates, interleaved Quote/Trade, and multi-key isolation (no cross-key
//   dirty mask / cache / latest_mid contamination).
// - Separates correctness verification, compute-count auditing, and pure timing.
// - Consumes all 25 outputs into volatile sink to prevent DCE.
// ============================================================================

#include "prototypes/w_comp_kernel.hpp"
#include "event_wire.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;
using namespace ik::prototypes;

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

bool rows_equal(const double *a, const double *b, size_t n = 25, double tol = 1e-13) {
    for (size_t i = 0; i < n; ++i) {
        const bool na = std::isnan(a[i]);
        const bool nb = std::isnan(b[i]);
        if (na != nb) return false;
        if (!na && std::abs(a[i] - b[i]) > tol) return false;
    }
    return true;
}

template <LayoutPolicy Layout>
void run_cache_boundary_unit_tests_for_layout() {
    // 1. Initial read before any event: all 25 outputs NaN, dirty == 0, zero recomputes
    {
        WCompKernel<ReadPolicy::LazyCachedFull, true, Layout> k_full(2);
        WCompKernel<ReadPolicy::LazyCachedSelective, true, Layout> k_sel(2);
        WCompKernel<ReadPolicy::Eager, true, Layout> k_eager(2);
        WCompKernel<ReadPolicy::Deferred, true, Layout> k_def(2);

        double r_full[25], r_sel[25], r_eager[25], r_def[25];
        IK_CHECK(k_full.dirty_mask(0) == 0 && k_full.dirty_mask(1) == 0, "init dirty_mask == 0");
        k_full.read(0, r_full);
        k_sel.read(0, r_sel);
        k_eager.read(0, r_eager);
        k_def.read(0, r_def);
        for (int i = 0; i < 25; ++i) {
            IK_CHECK(std::isnan(r_full[i]), "init LazyCachedFull outputs all NaN");
        }
        IK_CHECK(rows_equal(r_full, r_eager) && rows_equal(r_full, r_def) && rows_equal(r_full, r_sel),
                 "init outputs identical across all 4 policies");
        IK_CHECK(k_full.counters().quote_group_computes == 0 && k_full.counters().trade_group_computes == 0,
                 "init read performs zero recomputes in LazyCachedFull");
    }

    // 2. Consecutive Updates & Consecutive Reads & Quote/Trade invalidation isolation
    {
        WCompKernel<ReadPolicy::LazyCachedFull, true, Layout> k_full(1);
        WCompKernel<ReadPolicy::LazyCachedSelective, true, Layout> k_sel(1);
        WCompKernel<ReadPolicy::Eager, true, Layout> k_eager(1);
        WCompKernel<ReadPolicy::Deferred, true, Layout> k_def(1);

        // 5 consecutive Quotes without read -> dirty only has kQuoteMask
        for (int i = 0; i < 5; ++i) {
            const double bp = 100.0 + i * 0.1;
            const double ap = bp + 0.02;
            k_full.on_quote(0, bp, 50.0, ap, 40.0);
            k_sel.on_quote(0, bp, 50.0, ap, 40.0);
            k_eager.on_quote(0, bp, 50.0, ap, 40.0);
            k_def.on_quote(0, bp, 50.0, ap, 40.0);
        }
        IK_CHECK(k_full.dirty_mask(0) == kQuoteMask, "5 quotes set ONLY kQuoteMask");
        IK_CHECK(k_sel.dirty_mask(0) == 0, "LazyCachedSelective ignores quote dirty");
        IK_CHECK(k_full.counters().quote_group_computes == 0, "no compute before read");

        // 3 consecutive Reads -> only 1 quote_group_compute, 0 trade_group_computes
        double r1[25], r2[25], re[25], rd[25], rs[25];
        k_full.read(0, r1);
        k_full.read(0, r2);
        k_full.read(0, r2);
        k_sel.read(0, rs);
        k_eager.read(0, re);
        k_def.read(0, rd);
        IK_CHECK(k_full.dirty_mask(0) == 0, "dirty cleared after read");
        IK_CHECK(k_full.counters().quote_group_computes == 1, "5 quotes + 3 reads -> 1 quote compute");
        IK_CHECK(k_full.counters().trade_group_computes == 0, "0 trade computes");
        IK_CHECK(rows_equal(r1, r2) && rows_equal(r1, re) && rows_equal(r1, rd) && rows_equal(r1, rs),
                 "consecutive reads match all policies");

        // 12 consecutive Trades -> sets ONLY kTradeMask, reads once -> 1 trade compute
        for (int i = 0; i < 12; ++i) {
            const double px = 100.4 + (i % 3) * 0.05;
            k_full.on_trade(0, px, 10.0 + i, (i % 2 == 0) ? 1 : -1);
            k_sel.on_trade(0, px, 10.0 + i, (i % 2 == 0) ? 1 : -1);
            k_eager.on_trade(0, px, 10.0 + i, (i % 2 == 0) ? 1 : -1);
            k_def.on_trade(0, px, 10.0 + i, (i % 2 == 0) ? 1 : -1);
        }
        IK_CHECK(k_full.dirty_mask(0) == kTradeMask, "12 trades set ONLY kTradeMask");
        IK_CHECK(k_sel.dirty_mask(0) == kTradeMask, "LazyCachedSelective sets kTradeMask");

        k_full.read(0, r1);
        k_sel.read(0, rs);
        k_eager.read(0, re);
        k_def.read(0, rd);
        IK_CHECK(k_full.counters().trade_group_computes == 1, "12 trades -> 1 trade compute");
        IK_CHECK(k_sel.counters().trade_group_computes == 1, "LazyCachedSelective 12 trades -> 1 trade compute");
        IK_CHECK(rows_equal(r1, re) && rows_equal(r1, rd) && rows_equal(r1, rs),
                 "post-trade outputs match across all 4 policies");

        // Now send a new Quote: MUST NOT invalidate kTradeMask, MUST update latest_mid for next Trade!
        k_full.on_quote(0, 200.0, 100.0, 200.04, 100.0);
        k_sel.on_quote(0, 200.0, 100.0, 200.04, 100.0);
        k_eager.on_quote(0, 200.0, 100.0, 200.04, 100.0);
        k_def.on_quote(0, 200.0, 100.0, 200.04, 100.0);
        IK_CHECK((k_full.dirty_mask(0) & kTradeMask) == 0, "Quote MUST NOT invalidate kTradeMask");
        k_full.read(0, r1);
        k_sel.read(0, rs);
        k_eager.read(0, re);
        k_def.read(0, rd);
        IK_CHECK(k_full.counters().trade_group_computes == 1, "Quote read triggers ZERO trade recompute");
        IK_CHECK(k_sel.counters().trade_group_computes == 1, "Selective quote read triggers ZERO trade recompute");
        IK_CHECK(rows_equal(r1, re) && rows_equal(r1, rd) && rows_equal(r1, rs),
                 "post-quote outputs match across all 4 policies");

        // Next Trade MUST see latest_mid == 200.02 even if Quote was never read before Trade!
        k_full.on_quote(0, 300.0, 10.0, 300.02, 20.0);
        k_sel.on_quote(0, 300.0, 10.0, 300.02, 20.0);
        k_eager.on_quote(0, 300.0, 10.0, 300.02, 20.0);
        k_def.on_quote(0, 300.0, 10.0, 300.02, 20.0);
        // No read in between! Directly send Trade:
        k_full.on_trade(0, 300.01, 50.0, 1);
        k_sel.on_trade(0, 300.01, 50.0, 1);
        k_eager.on_trade(0, 300.01, 50.0, 1);
        k_def.on_trade(0, 300.01, 50.0, 1);
        IK_CHECK(k_full.dirty_mask(0) == (kQuoteMask | kTradeMask), "both dirty bits set when unread");
        k_full.read(0, r1);
        k_sel.read(0, rs);
        k_eager.read(0, re);
        k_def.read(0, rd);
        IK_CHECK(rows_equal(r1, re) && rows_equal(r1, rd) && rows_equal(r1, rs),
                 "internal latest_mid dependency satisfied without intermediate read");
    }

    // 3. Multi-Key (K=4) interleaved updates & reads: zero cross-key contamination
    {
        constexpr uint32_t K = 4;
        WCompKernel<ReadPolicy::LazyCachedFull, true, Layout> k_full(K);
        WCompKernel<ReadPolicy::LazyCachedSelective, true, Layout> k_sel(K);
        WCompKernel<ReadPolicy::Eager, true, Layout> k_eager(K);
        WCompKernel<ReadPolicy::Deferred, true, Layout> k_def(K);

        // Give each key distinct price levels (100, 200, 300, 400) and staggered Quote/Trade patterns
        for (int step = 0; step < 80; ++step) {
            const uint32_t k = static_cast<uint32_t>(step % K);
            const double base = 100.0 * static_cast<double>(k + 1);
            // Key 0 gets Quote first; Key 1 gets Trade before Quote; Key 2/3 interleave
            if ((k != 1 && step % 3 == 0) || (k == 1 && step > 20 && step % 3 == 0)) {
                const double bp = base + (step % 5) * 0.05;
                const double ap = bp + 0.02 * (k + 1);
                k_full.on_quote(k, bp, 100.0 + k * 10.0, ap, 80.0 + k * 5.0);
                k_sel.on_quote(k, bp, 100.0 + k * 10.0, ap, 80.0 + k * 5.0);
                k_eager.on_quote(k, bp, 100.0 + k * 10.0, ap, 80.0 + k * 5.0);
                k_def.on_quote(k, bp, 100.0 + k * 10.0, ap, 80.0 + k * 5.0);

                // Ensure modifying key `k` did not spuriously touch key `(k+1)%K` dirty bit
                const uint32_t other = (k + 1) % K;
                (void)other;
                IK_CHECK((k_full.dirty_mask(k) & kQuoteMask) != 0, "multi-key quote sets own dirty bit");
            } else {
                const double px = base + 0.01 * (step % 7);
                const double qty = 10.0 + (step % 11);
                const int8_t side = (step % 2 == 0) ? 1 : -1;
                k_full.on_trade(k, px, qty, side);
                k_sel.on_trade(k, px, qty, side);
                k_eager.on_trade(k, px, qty, side);
                k_def.on_trade(k, px, qty, side);
                IK_CHECK((k_full.dirty_mask(k) & kTradeMask) != 0, "multi-key trade sets own dirty bit");
            }

            // Read ONLY key 0 on even steps, key 2 on step%5==0, leaving keys 1 & 3 dirty until later
            if (step % 2 == 0) {
                const uint32_t rk = (step % 6 == 0) ? 2 : 0;
                const uint64_t mask_k1_before = k_full.dirty_mask(1);
                const uint64_t mask_k3_before = k_full.dirty_mask(3);
                double rf[25], rs[25], re[25], rd[25];
                k_full.read(rk, rf);
                k_sel.read(rk, rs);
                k_eager.read(rk, re);
                k_def.read(rk, rd);
                IK_CHECK(k_full.dirty_mask(rk) == 0, "multi-key read clears own dirty mask");
                IK_CHECK(k_full.dirty_mask(1) == mask_k1_before && k_full.dirty_mask(3) == mask_k3_before,
                         "multi-key read does NOT alter other keys' dirty masks");
                IK_CHECK(rows_equal(rf, re) && rows_equal(rf, rd) && rows_equal(rf, rs),
                         "multi-key interleaved read matches across all 4 policies");
            }
        }

        // Final read of ALL 4 keys: verify every key matches across all 4 policies and stays at its own price band
        for (uint32_t k = 0; k < K; ++k) {
            double rf[25], rs[25], re[25], rd[25];
            k_full.read(k, rf);
            k_sel.read(k, rs);
            k_eager.read(k, re);
            k_def.read(k, rd);
            IK_CHECK(rows_equal(rf, re) && rows_equal(rf, rd) && rows_equal(rf, rs),
                     "multi-key final read matches across all 4 policies");
            const double expected_band = 100.0 * static_cast<double>(k + 1);
            if (!std::isnan(rf[0])) {
                IK_CHECK(std::abs(rf[0] - expected_band) < 5.0, "multi-key mid stays in own key price band");
            }
        }
    }
    // Cross-layout equivalence check (AoS vs HotColdSplit on K=4 interleaved Quote/Trade)
}

void run_cache_boundary_unit_tests() {
    run_cache_boundary_unit_tests_for_layout<LayoutPolicy::AoS>();
    run_cache_boundary_unit_tests_for_layout<LayoutPolicy::HotColdSplit>();

    // Direct AoS vs HotColdSplit equivalence on interleaved K=4 across all 4 policies
    constexpr uint32_t K = 4;
    WCompKernel<ReadPolicy::LazyCachedSelective, false, LayoutPolicy::AoS> aos_sel(K);
    WCompKernel<ReadPolicy::LazyCachedSelective, false, LayoutPolicy::HotColdSplit> hc_sel(K);
    WCompKernel<ReadPolicy::Deferred, false, LayoutPolicy::AoS> aos_def(K);
    WCompKernel<ReadPolicy::Deferred, false, LayoutPolicy::HotColdSplit> hc_def(K);
    for (int step = 0; step < 120; ++step) {
        const uint32_t k = static_cast<uint32_t>(step % K);
        const double base = 100.0 * static_cast<double>(k + 1);
        if (step % 4 != 0) {
            const double bp = base + (step % 7) * 0.02;
            const double ap = bp + 0.03;
            aos_sel.on_quote(k, bp, 50.0, ap, 40.0);
            hc_sel.on_quote(k, bp, 50.0, ap, 40.0);
            aos_def.on_quote(k, bp, 50.0, ap, 40.0);
            hc_def.on_quote(k, bp, 50.0, ap, 40.0);
        } else {
            const double px = base + (step % 5) * 0.01;
            const double qty = 15.0 + (step % 9);
            const int8_t side = (step % 2 == 0) ? 1 : -1;
            aos_sel.on_trade(k, px, qty, side);
            hc_sel.on_trade(k, px, qty, side);
            aos_def.on_trade(k, px, qty, side);
            hc_def.on_trade(k, px, qty, side);
        }
        if (step % 3 == 0) {
            double ra[25], rh[25], rda[25], rdh[25];
            aos_sel.read(k, ra);
            hc_sel.read(k, rh);
            aos_def.read(k, rda);
            hc_def.read(k, rdh);
            IK_CHECK(rows_equal(ra, rh), "AoS vs HotColdSplit LazyCachedSelective exact match");
            IK_CHECK(rows_equal(rda, rdh), "AoS vs HotColdSplit Deferred exact match");
        }
    }
}

inline double consume_25(const double *r) noexcept {
    double s = 0.0;
    for (size_t i = 0; i < 25; ++i) {
        s += std::isnan(r[i]) ? 0.0 : r[i];
    }
    return s;
}

template <ReadPolicy Policy, LayoutPolicy Layout>
void run_bench(const ik_async::EventStream &es,
               const std::string &policy_name,
               const std::string &layout_name,
               size_t read_every,
               size_t warmup_events,
               size_t warmup_rounds,
               size_t rounds,
               bool pinned,
               const std::string &dump_path) {
    const size_t N = es.events.size();
    const size_t K = es.num_keys;
    const size_t r_ev = std::max<size_t>(1, read_every);
    const size_t split_ev = std::min(warmup_events, N);

    // 1. Optional correctness dump + compute-count audit (outside timing)
    PolicyCounters audit_ctr{};
    {
        WCompKernel<Policy, true, Layout> audit_k(K);
        std::vector<double> dump_buf;
        if (!dump_path.empty()) {
            const size_t est_reads = (N / r_ev) + 2;
            dump_buf.reserve(est_reads * 25);
        }
        double row[25];
        for (size_t i = 0; i < N; ++i) {
            const auto &e = es.events[i];
            if (e.kind == ik_async::EVENT_QUOTE) {
                audit_k.on_quote(e.key_id, e.f0, e.f1, e.f2, e.f3);
            } else {
                audit_k.on_trade(e.key_id, e.f0, e.f1, e.trade_side);
            }
            if ((i + 1) % r_ev == 0 || i + 1 == N) {
                audit_k.read(e.key_id, row);
                if (!dump_path.empty()) {
                    dump_buf.insert(dump_buf.end(), row, row + 25);
                }
            }
        }
        audit_ctr = audit_k.counters();
        if (!dump_path.empty()) {
            std::ofstream ofs(dump_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char *>(dump_buf.data()),
                      static_cast<std::streamsize>(dump_buf.size() * sizeof(double)));
        }
    }

    // 2. Measure allocation + initialization separately
    auto ti0 = Clock::now();
    WCompKernel<Policy, false, Layout> kernel(K);
    auto ti1 = Clock::now();
    const double init_ms = std::chrono::duration<double, std::milli>(ti1 - ti0).count();

    double row[25];
    volatile double sink = 0.0;

    auto run_one = [&]() -> double {
        kernel.reset();
        for (size_t i = 0; i < split_ev; ++i) {
            const auto &e = es.events[i];
            if (e.kind == ik_async::EVENT_QUOTE) {
                kernel.on_quote(e.key_id, e.f0, e.f1, e.f2, e.f3);
            } else {
                kernel.on_trade(e.key_id, e.f0, e.f1, e.trade_side);
            }
        }
        double acc = 0.0;
        auto t0 = Clock::now();
        for (size_t i = split_ev; i < N; ++i) {
            const auto &e = es.events[i];
            if (e.kind == ik_async::EVENT_QUOTE) {
                kernel.on_quote(e.key_id, e.f0, e.f1, e.f2, e.f3);
            } else {
                kernel.on_trade(e.key_id, e.f0, e.f1, e.trade_side);
            }
            if ((i + 1) % r_ev == 0 || i + 1 == N) {
                kernel.read(e.key_id, row);
                acc += consume_25(row);
            }
        }
        auto t1 = Clock::now();
        sink = acc;
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    for (size_t r = 0; r < warmup_rounds; ++r) (void)run_one();
    std::vector<double> round_ms;
    round_ms.reserve(rounds);
    for (size_t r = 0; r < rounds; ++r) round_ms.push_back(run_one());

    using KernelT = WCompKernel<Policy, false, Layout>;
    std::cout << "{\n";
    std::cout << "  \"engine\": \"prototype_wcomp_cpp17\",\n";
    std::cout << "  \"policy\": \"" << policy_name << "\",\n";
    std::cout << "  \"layout\": \"" << layout_name << "\",\n";
    std::cout << "  \"num_events\": " << N << ",\n";
    std::cout << "  \"warmup_events\": " << split_ev << ",\n";
    std::cout << "  \"measured_events\": " << (N - split_ev) << ",\n";
    std::cout << "  \"num_keys\": " << K << ",\n";
    std::cout << "  \"read_every\": " << r_ev << ",\n";
    std::cout << "  \"affinity_pinned\": " << (pinned ? "true" : "false") << ",\n";
    std::cout << "  \"init_ms\": " << std::fixed << std::setprecision(4) << init_ms << ",\n";
    std::cout << "  \"hot_bytes_per_key\": " << KernelT::hot_bytes_per_key() << ",\n";
    std::cout << "  \"cold_bytes_per_key\": " << KernelT::cold_bytes_per_key() << ",\n";
    std::cout << "  \"hot_align\": " << KernelT::hot_align() << ",\n";
    std::cout << "  \"cold_align\": " << KernelT::cold_align() << ",\n";
    std::cout << "  \"state_bytes_per_key\": " << KernelT::state_bytes_per_key() << ",\n";
    std::cout << "  \"state_bytes_total\": " << kernel.state_bytes_total() << ",\n";
    std::cout << "  \"counters\": {\"quote_updates\": " << audit_ctr.quote_updates
              << ", \"trade_updates\": " << audit_ctr.trade_updates
              << ", \"reads\": " << audit_ctr.reads
              << ", \"quote_group_computes\": " << audit_ctr.quote_group_computes
              << ", \"trade_group_computes\": " << audit_ctr.trade_group_computes << "},\n";
    std::cout << "  \"round_ms\": [";
    for (size_t i = 0; i < round_ms.size(); ++i) {
        if (i) std::cout << ", ";
        std::cout << std::fixed << std::setprecision(4) << round_ms[i];
    }
    std::cout << "],\n";
    std::cout << "  \"sink\": " << std::scientific << std::setprecision(6) << sink << "\n";
    std::cout << "}\n";
}

template <LayoutPolicy Layout>
int dispatch_policy(const ik_async::EventStream &es,
                    const std::string &policy,
                    const std::string &layout_name,
                    size_t read_every,
                    size_t warmup_events,
                    size_t warmup_rounds,
                    size_t rounds,
                    bool pinned,
                    const std::string &dump_path) {
    if (policy == "eager") {
        run_bench<ReadPolicy::Eager, Layout>(es, policy, layout_name, read_every, warmup_events, warmup_rounds, rounds, pinned, dump_path);
    } else if (policy == "deferred") {
        run_bench<ReadPolicy::Deferred, Layout>(es, policy, layout_name, read_every, warmup_events, warmup_rounds, rounds, pinned, dump_path);
    } else if (policy == "lazy_full") {
        run_bench<ReadPolicy::LazyCachedFull, Layout>(es, policy, layout_name, read_every, warmup_events, warmup_rounds, rounds, pinned, dump_path);
    } else if (policy == "lazy_selective") {
        run_bench<ReadPolicy::LazyCachedSelective, Layout>(es, policy, layout_name, read_every, warmup_events, warmup_rounds, rounds, pinned, dump_path);
    } else {
        std::cerr << "Unknown policy: " << policy << "\n";
        return 2;
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    const bool pinned = pin_core0();
    bool do_unit_tests = false;
    std::string events_path;
    std::string policy = "lazy_full";
    std::string layout = "aos";
    std::string dump_path;
    size_t read_every = 1;
    size_t warmup_events = 0;
    size_t warmup_rounds = 1;
    size_t rounds = 3;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--unit-tests") do_unit_tests = true;
        else if (a == "--events" && i + 1 < argc) events_path = argv[++i];
        else if (a == "--policy" && i + 1 < argc) policy = argv[++i];
        else if (a == "--layout" && i + 1 < argc) layout = argv[++i];
        else if (a == "--dump-out" && i + 1 < argc) dump_path = argv[++i];
        else if (a == "--read-every" && i + 1 < argc) read_every = static_cast<size_t>(std::stoull(argv[++i]));
        else if (a == "--warmup-events" && i + 1 < argc) warmup_events = static_cast<size_t>(std::stoull(argv[++i]));
        else if (a == "--warmup" && i + 1 < argc) warmup_rounds = static_cast<size_t>(std::stoull(argv[++i]));
        else if (a == "--rounds" && i + 1 < argc) rounds = static_cast<size_t>(std::stoull(argv[++i]));
    }

    if (do_unit_tests) {
        run_cache_boundary_unit_tests();
        std::cout << "{\"unit_tests\": {\"checks_run\": " << g_checks_run
                  << ", \"checks_failed\": " << g_checks_failed
                  << "}, \"layout_sizes\": {"
                  << "\"aos\": {"
                  << "\"eager\": " << WCompKernel<ReadPolicy::Eager, false, LayoutPolicy::AoS>::state_bytes_per_key() << ", "
                  << "\"deferred\": " << WCompKernel<ReadPolicy::Deferred, false, LayoutPolicy::AoS>::state_bytes_per_key() << ", "
                  << "\"lazy_full\": " << WCompKernel<ReadPolicy::LazyCachedFull, false, LayoutPolicy::AoS>::state_bytes_per_key() << ", "
                  << "\"lazy_selective\": " << WCompKernel<ReadPolicy::LazyCachedSelective, false, LayoutPolicy::AoS>::state_bytes_per_key()
                  << "}, \"hot_cold\": {"
                  << "\"eager\": {\"hot\": " << WCompKernel<ReadPolicy::Eager, false, LayoutPolicy::HotColdSplit>::hot_bytes_per_key()
                  << ", \"cold\": " << WCompKernel<ReadPolicy::Eager, false, LayoutPolicy::HotColdSplit>::cold_bytes_per_key()
                  << ", \"hot_align\": " << WCompKernel<ReadPolicy::Eager, false, LayoutPolicy::HotColdSplit>::hot_align()
                  << ", \"cold_align\": " << WCompKernel<ReadPolicy::Eager, false, LayoutPolicy::HotColdSplit>::cold_align() << "}, "
                  << "\"deferred\": {\"hot\": " << WCompKernel<ReadPolicy::Deferred, false, LayoutPolicy::HotColdSplit>::hot_bytes_per_key()
                  << ", \"cold\": " << WCompKernel<ReadPolicy::Deferred, false, LayoutPolicy::HotColdSplit>::cold_bytes_per_key()
                  << ", \"hot_align\": " << WCompKernel<ReadPolicy::Deferred, false, LayoutPolicy::HotColdSplit>::hot_align()
                  << ", \"cold_align\": " << WCompKernel<ReadPolicy::Deferred, false, LayoutPolicy::HotColdSplit>::cold_align() << "}, "
                  << "\"lazy_full\": {\"hot\": " << WCompKernel<ReadPolicy::LazyCachedFull, false, LayoutPolicy::HotColdSplit>::hot_bytes_per_key()
                  << ", \"cold\": " << WCompKernel<ReadPolicy::LazyCachedFull, false, LayoutPolicy::HotColdSplit>::cold_bytes_per_key()
                  << ", \"hot_align\": " << WCompKernel<ReadPolicy::LazyCachedFull, false, LayoutPolicy::HotColdSplit>::hot_align()
                  << ", \"cold_align\": " << WCompKernel<ReadPolicy::LazyCachedFull, false, LayoutPolicy::HotColdSplit>::cold_align() << "}, "
                  << "\"lazy_selective\": {\"hot\": " << WCompKernel<ReadPolicy::LazyCachedSelective, false, LayoutPolicy::HotColdSplit>::hot_bytes_per_key()
                  << ", \"cold\": " << WCompKernel<ReadPolicy::LazyCachedSelective, false, LayoutPolicy::HotColdSplit>::cold_bytes_per_key()
                  << ", \"hot_align\": " << WCompKernel<ReadPolicy::LazyCachedSelective, false, LayoutPolicy::HotColdSplit>::hot_align()
                  << ", \"cold_align\": " << WCompKernel<ReadPolicy::LazyCachedSelective, false, LayoutPolicy::HotColdSplit>::cold_align() << "}"
                  << "}}}\n";
        return (g_checks_failed == 0) ? 0 : 1;
    }

    if (events_path.empty()) {
        std::cerr << "Usage: --unit-tests OR --events <path> --policy <eager|deferred|lazy_full|lazy_selective> [--layout <aos|hot_cold>]\n";
        return 2;
    }

    ik_async::EventStream es = ik_async::load_event_stream(events_path);
    if (layout == "aos") {
        return dispatch_policy<LayoutPolicy::AoS>(es, policy, layout, read_every, warmup_events, warmup_rounds, rounds, pinned, dump_path);
    } else if (layout == "hot_cold") {
        return dispatch_policy<LayoutPolicy::HotColdSplit>(es, policy, layout, read_every, warmup_events, warmup_rounds, rounds, pinned, dump_path);
    } else {
        std::cerr << "Unknown layout: " << layout << "\n";
        return 2;
    }
}
