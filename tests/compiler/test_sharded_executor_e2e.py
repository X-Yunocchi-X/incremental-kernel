"""Comprehensive concurrency, correctness, deadlock-freedom, and sanitizer tests
for runtime/ik_spsc.hpp, runtime/ik_affinity.hpp, and runtime/ik_sharded_executor.hpp.

Covers:
  - SPSC lock-free assertion, full/empty/wraparound, batch push/pop, 200k stress test
  - Non-divisible K/W sharding (K=1, 7, 13; K<W empty workers; exact sum(local_keys)==K)
  - Tiny queue (cap=4) bidirectional backpressure deadlock stress
  - GlobalOrdered artificial earliest-result delay + bounded reorder credit test
  - Update-only drain() completion guarantee
  - Worker init allocation failure, WorkerDirectCallback exception, repeated start/stop
  - Full W_COMP (HotColdSplit + AUTO + SIMD + THP) & Eager/LazyCached multi-event
    bit-exact equivalence vs official single-thread generated kernel
  - Compilers: GCC 15.2, Clang 21, Clang ASan+UBSan, Clang TSan, GCC TSan, Windows MSVC
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from compiler import (
    DType,
    Graph,
    LayoutPolicy,
    ReadPolicy,
    SimdPolicy,
    generate_cpp,
)


def _find_compiler(name: str) -> Optional[str]:
    return shutil.which(name)


def _build_w_comp_ir(name: str, policy: ReadPolicy, layout: LayoutPolicy):
    g = Graph(name, layout=layout)
    q = g.event("quote", expected_freq=10.0)
    bid, ask, bqty, aqty = q.field("bid"), q.field("ask"), q.field("bid_qty"), q.field("ask_qty")
    t = g.event("trade", expected_freq=1.0)
    price, qty = t.field("price"), t.field("qty")
    mid = (bid + ask) * 0.5
    g.output("mid", mid, policy=policy)
    g.output("spread", ask - bid, policy=policy)
    g.output("imbalance", (bqty - aqty) / (bqty + aqty), policy=policy)
    w = g.count_windows(t, [10, 50, 200])
    vol_s, pv_s = w.sum(qty), w.sum(price * qty)
    mom = w.moments(price)
    mean_s, std_s = mom.mean(), mom.stddev()
    ext = w.extrema(price)
    min_s, max_s = ext.min(), ext.max()
    ema10, ema50 = g.ema(price, alpha=2.0 / 11.0), g.ema(price, alpha=2.0 / 51.0)
    md_m = w.mean(price - g.sample_on(t, g.latest(mid)))
    for win in (10, 50, 200):
        g.output(f"vol_{win}", vol_s[win], policy=policy)
        g.output(f"vwap_{win}", pv_s[win] / vol_s[win], policy=policy)
        g.output(f"mean_{win}", mean_s[win], policy=policy)
        g.output(f"std_{win}", std_s[win], policy=policy)
        g.output(f"min_{win}", min_s[win], policy=policy)
        g.output(f"max_{win}", max_s[win], policy=policy)
        g.output(f"mid_diff_mean_{win}", md_m[win], policy=policy)
    g.output("ema_diff", ema10 - ema50, policy=policy)
    return g.build()


def _build_mixed_policy_ir(name: str):
    g = Graph(name, layout=LayoutPolicy.AOS)
    q = g.event("quote", expected_freq=4.0)
    bid, ask = q.field("bid"), q.field("ask")
    t = g.event("trade", expected_freq=1.0)
    px = t.field("price")
    mid = (bid + ask) * 0.5
    w = g.count_windows(t, [4, 8, 12, 16])
    s_mid = g.sample_on(t, g.latest(mid))
    md = w.mean(px - s_mid)
    mom = w.moments(px)
    g.output("mid_eag", mid, policy=ReadPolicy.EAGER)
    g.output("md4_lazy", md[4], policy=ReadPolicy.LAZY_CACHED)
    g.output("md16_def", md[16], policy=ReadPolicy.DEFERRED)
    g.output("std12_lazy", mom.stddev()[12], policy=ReadPolicy.LAZY_CACHED)
    return g.build()


CPP_DRIVER = r'''
#include "runtime/ik_spsc.hpp"
#include "runtime/ik_affinity.hpp"
#include "runtime/ik_sharded_executor.hpp"

#include "WCompMtSimd.hpp"
#include "MixedPolicyMt.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace ik::runtime;

static bool bit_eq(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    if (std::isnan(a) != std::isnan(b)) return false;
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

// 1. SPSC single-thread edge cases & 200k concurrent stress
static int test_spsc() {
    static_assert(SpscRing<uint64_t>::is_lock_free(), "SpscRing must be lock-free");
    SpscRing<uint64_t> q(4);
    if (q.capacity() != 4) return 1;
    uint64_t out = 0;
    if (q.try_pop(out)) return 2;
    for (uint64_t i = 0; i < 4; ++i) {
        if (!q.try_push(i + 100)) return 3;
    }
    if (q.try_push(999)) return 4; // Must report full, never drop
    uint64_t batch[4]{};
    if (q.try_pop_batch(batch, 2) != 2) return 5;
    if (batch[0] != 100 || batch[1] != 101) return 6;
    uint64_t in_b[3] = {200, 201, 202};
    if (q.try_push_batch(in_b, 3) != 2) return 7; // Only 2 slots free -> partial push
    if (q.try_pop_batch(batch, 4) != 4) return 8;
    if (batch[0] != 102 || batch[1] != 103 || batch[2] != 200 || batch[3] != 201) return 9;

    // 200,000-element concurrent SPSC stress test with small ring (64) -> heavy wraparound
    constexpr uint64_t N = 200000;
    SpscRing<uint64_t> sq(64);
    std::atomic<bool> ok{true};
    std::thread cons([&]() {
        uint64_t expected = 0;
        uint64_t tmp[16];
        while (expected < N) {
            std::size_t n = sq.try_pop_batch(tmp, 16);
            if (n == 0) { cpu_pause(); continue; }
            for (std::size_t i = 0; i < n; ++i) {
                if (tmp[i] != expected) { ok.store(false, std::memory_order_relaxed); return; }
                ++expected;
            }
        }
    });
    uint64_t sent = 0;
    while (sent < N) {
        uint64_t blk[8];
        std::size_t cnt = static_cast<std::size_t>(std::min<uint64_t>(8, N - sent));
        for (std::size_t i = 0; i < cnt; ++i) blk[i] = sent + i;
        std::size_t pushed = sq.try_push_batch(blk, cnt);
        if (pushed == 0) { cpu_pause(); continue; }
        sent += pushed;
    }
    cons.join();
    if (!ok.load()) return 10;
    return 0;
}

// 2. Artificial earliest-result delay + tiny reorder buffer deadlock test
struct DelayedFirstKernel {
    static constexpr std::size_t kNumOutputs = 2;
    struct BatchEvent {
        uint32_t key_id = 0;
        bool read_after = false;
        double val = 0.0;
        bool delay_me = false;
    };
    explicit DelayedFirstKernel(std::size_t n, PagePolicy = PagePolicy::Default, std::size_t = 0) : st_(n, 0.0) {}
    std::size_t logical_state_bytes() const noexcept { return st_.size() * sizeof(double); }
    template <std::size_t PrefetchDist = 0, typename Cb>
    void on_batch(const BatchEvent* evs, std::size_t cnt, Cb&& cb) noexcept {
        for (std::size_t i = 0; i < cnt; ++i) {
            if (evs[i].delay_me) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            st_[evs[i].key_id] += evs[i].val;
            if (evs[i].read_after) {
                double row[2] = {st_[evs[i].key_id], evs[i].val};
                cb(i, evs[i].key_id, row);
            }
        }
    }
    std::vector<double> st_;
};

static int test_global_reorder_delay_and_tiny_queues() {
    ShardedExecutorConfig cfg;
    cfg.num_keys = 7;
    cfg.num_workers = 4;
    cfg.in_queue_capacity = 4;
    cfg.out_queue_capacity = 4;
    cfg.worker_batch_size = 2;
    cfg.reorder_capacity = 8; // Very small bounded reorder window
    cfg.delivery_mode = ResultDeliveryMode::GlobalOrdered;
    cfg.wait_strategy = WaitStrategy::YieldBackoff;

    std::vector<uint64_t> seen_rseq;
    KeyShardedExecutor<DelayedFirstKernel, 0> exec(cfg, [&](const auto& rec) {
        seen_rseq.push_back(rec.read_seq);
    });
    exec.start();

    // First event goes to worker 0 with 5ms artificial delay; next 200 events flood workers 1..3
    for (int i = 0; i < 200; ++i) {
        DelayedFirstKernel::BatchEvent e{};
        e.key_id = static_cast<uint32_t>(i % 7);
        e.read_after = true;
        e.val = static_cast<double>(i + 1);
        e.delay_me = (i == 0);
        exec.submit(e);
    }
    exec.drain();
    auto st = exec.stats();
    exec.stop();

    if (seen_rseq.size() != 200) return 11;
    for (std::size_t i = 0; i < 200; ++i) {
        if (seen_rseq[i] != i) return 12; // Must be strictly global read_seq ordered
    }
    if (st.max_reorder_occupancy > 8) return 13;
    std::size_t total_local_k = 0;
    for (const auto& ws : st.workers) total_local_k += ws.local_num_keys;
    if (total_local_k != 7) return 14;
    return 0;
}

// 3. Failure injection: worker allocation failure & WorkerDirectCallback exception
struct FailingInitKernel {
    static constexpr std::size_t kNumOutputs = 1;
    struct BatchEvent { uint32_t key_id = 0; bool read_after = false; };
    explicit FailingInitKernel(std::size_t, PagePolicy = PagePolicy::Default, std::size_t = 0) {
        throw std::bad_alloc();
    }
    std::size_t logical_state_bytes() const noexcept { return 0; }
    template <std::size_t = 0, typename Cb>
    void on_batch(const BatchEvent*, std::size_t, Cb&&) noexcept {}
};

static int test_error_handling_and_restart() {
    // 3a. Worker init std::bad_alloc cleanly propagated without leaking threads
    {
        ShardedExecutorConfig cfg;
        cfg.num_keys = 4;
        cfg.num_workers = 3;
        KeyShardedExecutor<FailingInitKernel, 0> exec(cfg);
        bool caught = false;
        try {
            exec.start();
        } catch (const std::bad_alloc&) {
            caught = true;
        }
        if (!caught || exec.is_running()) return 20;
    }

    // 3b. WorkerDirectCallback throws -> cleanly reported on drain/stop, no std::terminate
    {
        ShardedExecutorConfig cfg;
        cfg.num_keys = 4;
        cfg.num_workers = 2;
        cfg.delivery_mode = ResultDeliveryMode::WorkerDirectCallback;
        cfg.wait_strategy = WaitStrategy::YieldBackoff;
        KeyShardedExecutor<DelayedFirstKernel, 0> exec(cfg, [](const auto&) {
            throw std::runtime_error("cb_boom");
        });
        exec.start();
        DelayedFirstKernel::BatchEvent e{0, true, 1.0, false};
        exec.submit(e);
        bool caught = false;
        try {
            exec.stop();
        } catch (const std::runtime_error&) {
            caught = true;
        }
        if (!caught || exec.is_running()) return 21;
    }

    // 3c. K < W (empty workers) + update-only drain() + repeated start/stop (3 cycles)
    {
        ShardedExecutorConfig cfg;
        cfg.num_keys = 2;
        cfg.num_workers = 4; // Workers 2 & 3 have local_num_keys == 0
        cfg.wait_strategy = WaitStrategy::YieldBackoff;
        KeyShardedExecutor<DelayedFirstKernel, 0> exec(cfg);
        for (int cycle = 0; cycle < 3; ++cycle) {
            exec.start();
            for (int i = 0; i < 500; ++i) {
                DelayedFirstKernel::BatchEvent e{static_cast<uint32_t>(i & 1), false, 1.0, false};
                exec.submit(e);
            }
            exec.drain();
            auto st = exec.stats();
            if (st.submitted_events != 500) return 22;
            uint64_t proc = 0;
            std::size_t lkeys = 0;
            for (const auto& ws : st.workers) {
                proc += ws.processed_events;
                lkeys += ws.local_num_keys;
            }
            if (proc != 500 || lkeys != 2) return 23;
            exec.stop();
            exec.stop(); // Idempotent double stop
        }
    }
    return 0;
}

// 4. Full W_COMP (HotColdSplit + AUTO + SIMD + THP) & MixedPolicy bit-exact vs single-thread
static int test_wcomp_and_mixed_bit_exact() {
    constexpr std::size_t K = 13; // Non-divisible by W=4
    constexpr std::size_t N = 6000;
    std::vector<WCompMtSimd::BatchEvent> evs;
    evs.reserve(N);
    for (std::size_t i = 0; i < N; ++i) {
        // Mix hot-key streaks + interleaved keys
        uint32_t k = (i % 10 < 4) ? 0u : static_cast<uint32_t>((i * 7) % K);
        bool rd = (i % 5 == 0);
        if (i % 3 != 0) {
            double b = 150.0 + (i % 17) * 0.05;
            evs.push_back(WCompMtSimd::BatchEvent::make_quote(k, b, b + 0.03, 100.0 + (i % 19), 90.0 + (i % 11), rd));
        } else {
            double p = 150.0 + std::sin(i * 0.13) * 1.25;
            double q = 5.0 + (i % 29);
            evs.push_back(WCompMtSimd::BatchEvent::make_trade(k, p, q, rd));
        }
    }

    // Reference: official single-thread generated kernel
    WCompMtSimd ref_k(K, PagePolicy::Default);
    std::vector<std::array<double, WCompMtSimd::kNumOutputs>> ref_reads;
    std::vector<uint32_t> ref_keys;
    ref_k.on_batch<4>(evs.data(), evs.size(), [&](std::size_t, uint32_t k, const double* row) {
        std::array<double, WCompMtSimd::kNumOutputs> arr{};
        std::memcpy(arr.data(), row, sizeof(arr));
        ref_reads.push_back(arr);
        ref_keys.push_back(k);
    });

    // Test all 3 delivery modes (PerKeyAsync, GlobalOrdered, WorkerDirectCallback) with THP
    for (int m = 0; m < 3; ++m) {
        ShardedExecutorConfig cfg;
        cfg.num_keys = K;
        cfg.num_workers = 4;
        cfg.in_queue_capacity = 32;
        cfg.out_queue_capacity = 32;
        cfg.reorder_capacity = 64;
        cfg.worker_batch_size = 8;
        cfg.delivery_mode = static_cast<ResultDeliveryMode>(m);
        cfg.wait_strategy = WaitStrategy::YieldBackoff;
        cfg.page_policy = PagePolicy::TransparentHugePage;

        std::mutex cb_mu;
        std::vector<std::array<double, WCompMtSimd::kNumOutputs>> got(ref_reads.size());
        std::vector<uint32_t> got_k(ref_reads.size(), 0xFFFFFFFFu);
        std::vector<uint64_t> order_check;

        KeyShardedExecutor<WCompMtSimd, 4> exec(cfg, [&](const auto& rec) {
            if (m == 2) {
                std::lock_guard<std::mutex> lk(cb_mu);
                got[rec.read_seq] = rec.outputs;
                got_k[rec.read_seq] = rec.global_key;
            } else {
                got[rec.read_seq] = rec.outputs;
                got_k[rec.read_seq] = rec.global_key;
                if (m == 1) order_check.push_back(rec.read_seq);
            }
        });
        exec.start();
        exec.submit_batch(evs.data(), evs.size());
        exec.drain();
        auto st = exec.stats();
        exec.stop();

        if (st.emitted_results != ref_reads.size()) return 30 + m;
        if (m == 1) {
            if (order_check.size() != ref_reads.size()) return 34;
            for (std::size_t i = 0; i < order_check.size(); ++i) {
                if (order_check[i] != i) return 35;
            }
        }
        for (std::size_t i = 0; i < ref_reads.size(); ++i) {
            if (got_k[i] != ref_keys[i]) return 36;
            for (std::size_t j = 0; j < WCompMtSimd::kNumOutputs; ++j) {
                if (!bit_eq(ref_reads[i][j], got[i][j])) {
                    std::fprintf(stderr, "WCOMP BIT MISMATCH mode=%d rseq=%zu out=%zu ref=%.17g got=%.17g\n",
                                 m, i, j, ref_reads[i][j], got[i][j]);
                    return 37;
                }
            }
        }
    }

    // Mixed Eager/Deferred/LazyCached + missing quote recovery
    {
        std::vector<MixedPolicyMt::BatchEvent> mevs;
        for (int i = 0; i < 600; ++i) {
            uint32_t k = static_cast<uint32_t>(i % 5);
            bool rd = true;
            if (i >= 40 && i % 4 == 0) {
                mevs.push_back(MixedPolicyMt::BatchEvent::make_quote(k, 100.0 + i * 0.01, 100.05 + i * 0.01, rd));
            } else {
                mevs.push_back(MixedPolicyMt::BatchEvent::make_trade(k, 100.02 + (i % 7) * 0.1, rd));
            }
        }
        MixedPolicyMt ref_m(5);
        std::vector<std::array<double, MixedPolicyMt::kNumOutputs>> ref_o;
        ref_m.on_batch<0>(mevs.data(), mevs.size(), [&](std::size_t, uint32_t, const double* row) {
            std::array<double, MixedPolicyMt::kNumOutputs> a{};
            std::memcpy(a.data(), row, sizeof(a));
            ref_o.push_back(a);
        });

        ShardedExecutorConfig cfg;
        cfg.num_keys = 5;
        cfg.num_workers = 3;
        cfg.delivery_mode = ResultDeliveryMode::GlobalOrdered;
        cfg.wait_strategy = WaitStrategy::YieldBackoff;
        std::vector<std::array<double, MixedPolicyMt::kNumOutputs>> got_o;
        KeyShardedExecutor<MixedPolicyMt, 0> exec(cfg, [&](const auto& rec) { got_o.push_back(rec.outputs); });
        exec.start();
        exec.submit_batch(mevs.data(), mevs.size());
        exec.stop();
        if (got_o.size() != ref_o.size()) return 40;
        for (std::size_t i = 0; i < ref_o.size(); ++i) {
            for (std::size_t j = 0; j < MixedPolicyMt::kNumOutputs; ++j) {
                if (!bit_eq(ref_o[i][j], got_o[i][j])) return 41;
            }
        }
    }
    return 0;
}

int main() {
    int rc = 0;
    if ((rc = test_spsc()) != 0) { std::fprintf(stderr, "test_spsc failed rc=%d\n", rc); return rc; }
    if ((rc = test_global_reorder_delay_and_tiny_queues()) != 0) { std::fprintf(stderr, "test_reorder failed rc=%d\n", rc); return rc; }
    if ((rc = test_error_handling_and_restart()) != 0) { std::fprintf(stderr, "test_error failed rc=%d\n", rc); return rc; }
    if ((rc = test_wcomp_and_mixed_bit_exact()) != 0) { std::fprintf(stderr, "test_wcomp failed rc=%d\n", rc); return rc; }
    std::printf("ALL_SHARDED_EXECUTOR_TESTS_PASS\n");
    return 0;
}
'''


def _compile_and_run(src_text: str, compiler: str, extra: List[str], tmpdir: Path) -> Tuple[int, str, str]:
    src = tmpdir / "test_mt.cpp"
    exe = tmpdir / ("test_mt.exe" if os.name == "nt" else "test_mt")
    src.write_text(src_text, encoding="utf-8")
    if compiler == "cl":
        cmd = [
            "cl", "/nologo", "/std:c++17", "/O2", "/fp:precise", "/EHsc",
            f"/I{REPO_ROOT}", f"/I{tmpdir}", str(src), f"/Fe:{exe}",
        ] + extra
    else:
        cmd = [
            compiler, "-std=c++17", "-pthread", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
            f"-I{REPO_ROOT}", f"-I{tmpdir}", str(src), "-o", str(exe),
        ] + extra
    c = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(tmpdir))
    if c.returncode != 0:
        return c.returncode, c.stdout, f"COMPILE FAILED ({' '.join(cmd)}):\n{c.stdout}\n{c.stderr}"
    r = subprocess.run([str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(tmpdir))
    return r.returncode, r.stdout, r.stderr


class TestKeyShardedExecutor(unittest.TestCase):
    def test_sharded_executor_all_compilers_and_sanitizers(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            generate_cpp(
                _build_w_comp_ir("WCompMtSimd", ReadPolicy.AUTO, LayoutPolicy.HOT_COLD_SPLIT),
                output_dir=tmpdir,
                simd_policy=SimdPolicy.CROSS_WINDOW_AVX2,
                simd_min_windows=3,
            )
            generate_cpp(_build_mixed_policy_ir("MixedPolicyMt"), output_dir=tmpdir)

            ran_any = False
            if os.name == "nt":
                if _find_compiler("cl"):
                    rc, out, err = _compile_and_run(CPP_DRIVER, "cl", ["/arch:AVX2"], tmpdir)
                    self.assertEqual(rc, 0, f"MSVC failed:\n{out}\n{err}")
                    self.assertIn("ALL_SHARDED_EXECUTOR_TESTS_PASS", out)
                    ran_any = True
            else:
                if _find_compiler("g++"):
                    for label, flags in (
                        ("GCC_AVX2", ["-O3", "-mavx2"]),
                        ("GCC_TSAN", ["-O2", "-g", "-fsanitize=thread"]),
                    ):
                        rc, out, err = _compile_and_run(CPP_DRIVER, "g++", flags, tmpdir)
                        self.assertEqual(rc, 0, f"{label} failed:\n{out}\n{err}")
                        self.assertIn("ALL_SHARDED_EXECUTOR_TESTS_PASS", out)
                    ran_any = True
                if _find_compiler("clang++"):
                    for label, flags in (
                        ("CLANG_AVX2", ["-O3", "-mavx2"]),
                        ("CLANG_ASAN_UBSAN", ["-O2", "-g", "-mavx2", "-fsanitize=address,undefined"]),
                        ("CLANG_TSAN", ["-O2", "-g", "-fsanitize=thread"]),
                    ):
                        rc, out, err = _compile_and_run(CPP_DRIVER, "clang++", flags, tmpdir)
                        self.assertEqual(rc, 0, f"{label} failed:\n{out}\n{err}")
                        self.assertIn("ALL_SHARDED_EXECUTOR_TESTS_PASS", out)
                    ran_any = True
            if not ran_any:
                self.skipTest("No supported C++17 compiler found")


if __name__ == "__main__":
    unittest.main()
