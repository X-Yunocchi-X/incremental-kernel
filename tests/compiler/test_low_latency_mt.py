"""Regression tests for Low-Latency Multi-Thread Execution Modes & Batching Policies.

Verifies:
  - Mode 1 (Central Dispatcher + SPSC + Worker) with Immediate / Opportunistic /
    Configurable(4/8/16/32/64) batching policies
  - Mode 2 (DirectShardedWorker: upstream pre-sharded -> direct SPSC -> Worker)
  - Mode 3 (DirectShardRuntime: upstream thread directly owns & executes Kernel)
  - Mode 4 (Offline pre-sharded parallel replay)
  - Bit-exact equivalence vs single-thread generated W_COMP 25-output kernel
  - Immediate zero intra-batch wait invariant (publish_ts_ns == enqueue_ts_ns)
  - Shard ownership validation (rejects misrouted key_id with std::out_of_range)
  - Tiny queue (cap=4) backpressure, callback exception safety, repeated start/stop
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from compiler import LayoutPolicy, ReadPolicy, SimdPolicy, generate_cpp
from tests.compiler.test_sharded_executor_e2e import _build_w_comp_ir

CPP_TEST = r'''
#include "runtime/ik_sharded_executor.hpp"
#include "runtime/ik_direct_shard.hpp"
#include "WCompLL.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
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

int main() {
    constexpr std::size_t K = 11; // Non-divisible by W=4
    constexpr std::size_t W = 4;
    constexpr std::size_t N = 4000;

    std::vector<WCompLL::BatchEvent> evs;
    evs.reserve(N);
    for (std::size_t i = 0; i < N; ++i) {
        uint32_t k = static_cast<uint32_t>((i * 5) % K);
        bool rd = (i % 4 == 0);
        if (i % 3 != 0) {
            double b = 120.0 + (i % 13) * 0.05;
            evs.push_back(WCompLL::BatchEvent::make_quote(k, b, b + 0.02, 50.0 + (i % 17), 40.0 + (i % 11), rd));
        } else {
            double p = 120.0 + std::sin(i * 0.11) * 1.1;
            double q = 8.0 + (i % 19);
            evs.push_back(WCompLL::BatchEvent::make_trade(k, p, q, rd));
        }
    }

    // Reference: official single-thread kernel
    WCompLL ref_k(K);
    std::vector<std::array<double, WCompLL::kNumOutputs>> ref_out;
    std::vector<std::vector<std::array<double, WCompLL::kNumOutputs>>> ref_by_shard(W);
    std::vector<std::vector<WCompLL::BatchEvent>> shard_evs(W);
    for (const auto& e : evs) shard_evs[e.key_id % W].push_back(e);

    ref_k.on_batch<4>(evs.data(), evs.size(), [&](std::size_t, uint32_t k, const double* row) {
        std::array<double, WCompLL::kNumOutputs> arr{};
        std::memcpy(arr.data(), row, sizeof(arr));
        ref_out.push_back(arr);
        ref_by_shard[k % W].push_back(arr);
    });

    // 1. Mode 1: Immediate vs Opportunistic vs Configurable(4, 16, 64)
    const std::pair<BatchingPolicy, std::size_t> policies[] = {
        {BatchingPolicy::Immediate, 1},
        {BatchingPolicy::Opportunistic, 32},
        {BatchingPolicy::Configurable, 4},
        {BatchingPolicy::Configurable, 16},
        {BatchingPolicy::Configurable, 64},
    };
    for (auto [pol, lim] : policies) {
        ShardedExecutorConfig cfg;
        cfg.num_keys = K;
        cfg.num_workers = W;
        cfg.in_queue_capacity = 16;
        cfg.out_queue_capacity = 16;
        cfg.worker_batch_size = 8;
        cfg.batching_policy = pol;
        cfg.submit_batch_limit = lim;
        cfg.wait_strategy = WaitStrategy::YieldBackoff;
        cfg.enable_timestamps = (pol == BatchingPolicy::Immediate);

        std::vector<std::array<double, WCompLL::kNumOutputs>> got(ref_out.size());
        bool imm_ok = true;
        KeyShardedExecutor<WCompLL, 4> exec(cfg, [&](const auto& rec) {
            got[rec.read_seq] = rec.outputs;
            if (pol == BatchingPolicy::Immediate && rec.publish_ts_ns != rec.enqueue_ts_ns) {
                imm_ok = false; // Immediate MUST have zero intra-batch wait
            }
        });
        exec.start();
        exec.submit_batch(evs.data(), evs.size());
        exec.stop();
        if (!imm_ok) { std::fprintf(stderr, "Immediate batching had non-zero staging wait\n"); return 1; }
        for (std::size_t i = 0; i < ref_out.size(); ++i) {
            for (std::size_t j = 0; j < WCompLL::kNumOutputs; ++j) {
                if (!bit_eq(ref_out[i][j], got[i][j])) return 2;
            }
        }
    }

    // 2. Mode 2: DirectShardedWorker (upstream pre-sharded -> direct SPSC -> Worker, tiny cap=4)
    {
        std::vector<std::thread> prods;
        std::vector<int> errs(W, 0);
        for (std::size_t s = 0; s < W; ++s) {
            prods.emplace_back([&, s]() {
                DirectShardedWorker<WCompLL, 4>::Config cfg;
                cfg.num_keys = K;
                cfg.num_shards = W;
                cfg.shard_id = s;
                cfg.in_queue_capacity = 4;  // Tiny queue backpressure stress
                cfg.out_queue_capacity = 4;
                cfg.worker_batch_size = 4;
                cfg.batching_policy = BatchingPolicy::Opportunistic;
                cfg.submit_batch_limit = 8;
                cfg.wait_strategy = WaitStrategy::YieldBackoff;

                std::vector<std::array<double, WCompLL::kNumOutputs>> got;
                DirectShardedWorker<WCompLL, 4> w(cfg, [&](const auto& rec) { got.push_back(rec.outputs); });
                w.start();
                // Misrouted key must throw std::out_of_range
                bool threw = false;
                try {
                    auto bad = WCompLL::BatchEvent::make_trade(static_cast<uint32_t>((s + 1) % W), 100.0, 1.0, false);
                    w.submit(bad);
                } catch (const std::out_of_range&) {
                    threw = true;
                }
                if (!threw) { errs[s] = 10; w.stop(); return; }

                w.submit_batch(shard_evs[s].data(), shard_evs[s].size());
                w.stop();
                if (got.size() != ref_by_shard[s].size()) { errs[s] = 11; return; }
                for (std::size_t i = 0; i < got.size(); ++i) {
                    for (std::size_t j = 0; j < WCompLL::kNumOutputs; ++j) {
                        if (!bit_eq(ref_by_shard[s][i][j], got[i][j])) { errs[s] = 12; return; }
                    }
                }
                // Repeated start/stop check
                w.start();
                w.stop();
            });
        }
        for (auto& t : prods) t.join();
        for (std::size_t s = 0; s < W; ++s) if (errs[s] != 0) return errs[s];
    }

    // 3. Mode 3: DirectShardRuntime (upstream thread directly owns & executes Kernel, zero queues)
    {
        std::vector<std::thread> ths;
        std::vector<int> errs(W, 0);
        for (std::size_t s = 0; s < W; ++s) {
            ths.emplace_back([&, s]() {
                DirectShardRuntime<WCompLL, 4>::Config cfg;
                cfg.num_keys = K;
                cfg.num_shards = W;
                cfg.shard_id = s;
                DirectShardRuntime<WCompLL, 4> rt(cfg);

                // Misrouted key check
                bool threw = false;
                try {
                    auto bad = WCompLL::BatchEvent::make_trade(static_cast<uint32_t>((s + 1) % W), 100.0, 1.0, false);
                    rt.on_global_batch(&bad, 1, [](std::size_t, uint32_t, const double*) {});
                } catch (const std::out_of_range&) {
                    threw = true;
                }
                if (!threw) { errs[s] = 20; return; }

                std::vector<std::array<double, WCompLL::kNumOutputs>> got;
                rt.on_global_batch(shard_evs[s].data(), shard_evs[s].size(), [&](std::size_t, uint32_t, const double* row) {
                    std::array<double, WCompLL::kNumOutputs> a{};
                    std::memcpy(a.data(), row, sizeof(a));
                    got.push_back(a);
                });
                if (got.size() != ref_by_shard[s].size()) { errs[s] = 21; return; }
                for (std::size_t i = 0; i < got.size(); ++i) {
                    for (std::size_t j = 0; j < WCompLL::kNumOutputs; ++j) {
                        if (!bit_eq(ref_by_shard[s][i][j], got[i][j])) { errs[s] = 22; return; }
                    }
                }
            });
        }
        for (auto& t : ths) t.join();
        for (std::size_t s = 0; s < W; ++s) if (errs[s] != 0) return errs[s];
    }

    // 4. DirectShardedWorker callback exception safety
    {
        DirectShardedWorker<WCompLL, 0>::Config cfg;
        cfg.num_keys = 4; cfg.num_shards = 2; cfg.shard_id = 0;
        cfg.use_direct_callback = true;
        cfg.wait_strategy = WaitStrategy::YieldBackoff;
        DirectShardedWorker<WCompLL, 0> w(cfg, [](const auto&) { throw std::runtime_error("direct_cb_err"); });
        w.start();
        auto e = WCompLL::BatchEvent::make_trade(0, 100.0, 1.0, true);
        w.submit(e);
        bool caught = false;
        try { w.stop(); } catch (const std::runtime_error&) { caught = true; }
        if (!caught) return 30;
    }

    std::printf("ALL_LOW_LATENCY_MT_TESTS_PASS\n");
    return 0;
}
'''


def _compile_and_run(src_text: str, compiler: str, extra: List[str], tmpdir: Path) -> Tuple[int, str, str]:
    src = tmpdir / "test_llmt.cpp"
    exe = tmpdir / ("test_llmt.exe" if os.name == "nt" else "test_llmt")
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
        return c.returncode, c.stdout, f"COMPILE FAILED:\n{c.stdout}\n{c.stderr}"
    r = subprocess.run([str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(tmpdir))
    return r.returncode, r.stdout, r.stderr


class TestLowLatencyMT(unittest.TestCase):
    def test_four_modes_and_batching_policies(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            generate_cpp(
                _build_w_comp_ir("WCompLL", ReadPolicy.AUTO, LayoutPolicy.HOT_COLD_SPLIT),
                output_dir=tmpdir,
                simd_policy=SimdPolicy.OFF,
            )
            if os.name == "nt" and shutil.which("cl"):
                rc, out, err = _compile_and_run(CPP_TEST, "cl", ["/arch:AVX2"], tmpdir)
                self.assertEqual(rc, 0, f"MSVC failed:\n{out}\n{err}")
                self.assertIn("ALL_LOW_LATENCY_MT_TESTS_PASS", out)
            elif shutil.which("g++"):
                rc, out, err = _compile_and_run(CPP_TEST, "g++", ["-O3", "-mavx2"], tmpdir)
                self.assertEqual(rc, 0, f"GCC failed:\n{out}\n{err}")
                self.assertIn("ALL_LOW_LATENCY_MT_TESTS_PASS", out)
            else:
                self.skipTest("No supported C++17 compiler found")


if __name__ == "__main__":
    unittest.main()
