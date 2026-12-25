"""Tests for formally integrated StateBuffer (THP/fallback/RAII), Event-Aware Prefetch,
and Batch Execution API (on_batch / on_batch_to_buffer) in generated C++17 kernels.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from compiler import DType, Graph, LayoutPolicy, ReadPolicy, generate_cpp, plan_kernel

ROOT = Path(__file__).resolve().parents[2]
HAS_GPP = shutil.which("g++") is not None
HAS_CLANGPP = shutil.which("clang++") is not None
HAS_CL = shutil.which("cl") is not None


def _compile_and_run(header_code: str, harness_code: str, compiler_bin: str = "g++", extra_flags=()) -> str:
    with tempfile.TemporaryDirectory(prefix="ik_mem_int_test_") as tmp:
        tp = Path(tmp)
        (tp / "kernel.hpp").write_text(header_code, encoding="utf-8")
        src = tp / "test_main.cpp"
        src.write_text(harness_code, encoding="utf-8")
        exe = tp / ("test_main.exe" if os.name == "nt" else "test_main")
        if compiler_bin == "cl":
            cmd = ["cl", "/nologo", "/std:c++17", "/O2", "/EHsc", f"/I{ROOT}", f"/I{tp}", f"/Fo:{tp}\\", str(src), f"/Fe:{exe}"]
        else:
            cmd = [
                compiler_bin, "-std=c++17", "-O2", "-ffp-contract=off",
                "-Wall", "-Wextra", "-Werror", f"-I{ROOT}", f"-I{tp}",
                *extra_flags, str(src), "-o", str(exe),
            ]
        comp = subprocess.run(cmd, capture_output=True, text=True)
        if comp.returncode != 0:
            raise AssertionError(f"Compile ({compiler_bin}) failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}")
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        if run.returncode != 0:
            raise AssertionError(f"Run ({compiler_bin}) failed ({run.returncode}):\n{run.stderr}\n{run.stdout}")
        return run.stdout.strip()


def _build_multi_event_graph(name: str, layout: LayoutPolicy, q_pol: ReadPolicy, t_pol: ReadPolicy):
    g = Graph(name, layout=layout)
    q = g.event("quote", expected_freq=0.75)
    t = g.event("trade", expected_freq=0.25)
    bid, ask = q.field("bid"), q.field("ask")
    px, qty, side = t.field("px"), t.field("qty"), t.field("side", DType.INT8)
    mid = 0.5 * (bid + ask)
    ema_m = g.ema(mid, alpha=0.2)
    lmid = g.latest(mid)
    samp_mid = g.sample_on(t, lmid)
    dev = px - samp_mid
    w = g.count_windows(t, [4, 12])
    m = w.moments(px)
    ex = w.extrema(px)
    g.output("mid", mid, policy=q_pol, expected_read_freq=0.25)
    g.output("ema_mid", ema_m, policy=q_pol, expected_read_freq=0.25)
    g.output("mean4", m.mean()[4], policy=t_pol, expected_read_freq=0.25)
    g.output("std12", m.stddev()[12], policy=t_pol, expected_read_freq=0.25)
    g.output("min4", ex.min()[4], policy=t_pol, expected_read_freq=0.25)
    g.output("max12", ex.max()[12], policy=t_pol, expected_read_freq=0.25)
    g.output("sum_dev4", w.sum(dev)[4], policy=t_pol, expected_read_freq=0.25)
    g.output("net_flow12", w.sum(side * qty)[12], policy=t_pol, expected_read_freq=0.25)
    return g.build()


class TestMemoryAndBatchCodegen(unittest.TestCase):
    def test_state_buffer_raii_lifecycle_and_thresholds(self) -> None:
        """Verify StateBuffer copy/move/exception-safety, small-K no-bloat, and Linux mmap/THP vs fallback."""
        comp = "g++" if HAS_GPP else ("clang++" if HAS_CLANGPP else ("cl" if HAS_CL else None))
        if comp is None:
            self.skipTest("No C++17 compiler available")

        harness = r"""
#include "runtime/ik_memory.hpp"
#include <cassert>
#include <cstdio>
#include <stdexcept>

struct TrackedObj {
    static inline int alive = 0;
    static inline int fail_at = -1;
    static inline int ctor_count = 0;
    int val = 42;
    TrackedObj() {
        if (fail_at >= 0 && ctor_count == fail_at) throw std::runtime_error("boom");
        ++ctor_count;
        ++alive;
    }
    TrackedObj(const TrackedObj& o) : val(o.val) { ++alive; }
    ~TrackedObj() { --alive; }
};

int main() {
    int bad = 0;
    // 1) Basic RAII + copy + move + self-assign
    {
        ik::runtime::StateBuffer<TrackedObj> a(10, ik::runtime::PagePolicy::Default);
        if (a.size() != 10 || a.using_mmap_path() || a.requested_hugepage_path()) ++bad;
        a[3].val = 99;
        ik::runtime::StateBuffer<TrackedObj> b(a);
        if (b.size() != 10 || b[3].val != 99) ++bad;
        b[3].val = 77;
        if (a[3].val != 99) ++bad;  // deep copy
        ik::runtime::StateBuffer<TrackedObj> c(std::move(b));
        if (c.size() != 10 || c[3].val != 77 || b.size() != 0) ++bad;
        a = c;
        if (a[3].val != 77) ++bad;
    }
    if (TrackedObj::alive != 0) ++bad;

    // 2) Exception safety during construction: partial objects must be destroyed cleanly
    TrackedObj::ctor_count = 0;
    TrackedObj::fail_at = 5;
    bool caught = false;
    try {
        ik::runtime::StateBuffer<TrackedObj> x(10, ik::runtime::PagePolicy::Default);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    TrackedObj::fail_at = -1;
    if (!caught || TrackedObj::alive != 0) ++bad;

    // 3) Small allocation with THP requested must NOT bloat to 2 MiB (stays on heap)
    {
        ik::runtime::StateBuffer<double> small_buf(100, ik::runtime::PagePolicy::TransparentHugePage);
        if (small_buf.using_mmap_path() || small_buf.mapped_bytes() >= 2ULL * 1024ULL * 1024ULL) ++bad;
    }

    // 4) Large allocation (>= 2 MiB) on Linux uses mmap + madvise; on non-Linux safely falls back to heap
    {
        const std::size_t n_large = (3ULL * 1024ULL * 1024ULL) / sizeof(double);
        ik::runtime::StateBuffer<double> b_4k(n_large, ik::runtime::PagePolicy::NoHugePage);
        ik::runtime::StateBuffer<double> b_thp(n_large, ik::runtime::PagePolicy::TransparentHugePage);
        if (b_4k.logical_bytes() != n_large * sizeof(double)) ++bad;
        if (b_thp.logical_bytes() != n_large * sizeof(double)) ++bad;
#if defined(__linux__)
        if (!b_4k.using_mmap_path() || b_4k.requested_hugepage_path()) ++bad;
        if (!b_thp.using_mmap_path() || !b_thp.requested_hugepage_path()) ++bad;
        auto sm4k = b_4k.inspect_smaps();
        if (sm4k.anon_huge_pages_kb != 0) ++bad;
#else
        if (b_4k.using_mmap_path() || b_thp.using_mmap_path()) ++bad;
#endif
    }

    std::printf("%d\n", bad);
    return bad == 0 ? 0 : 1;
}
"""
        out = _compile_and_run("// empty", harness, compiler_bin=comp)
        self.assertEqual(int(out), 0)
        if HAS_CLANGPP:
            out_san = _compile_and_run(
                "// empty", harness, compiler_bin="clang++",
                extra_flags=("-fsanitize=address,undefined", "-fno-omit-frame-pointer"),
            )
            self.assertEqual(int(out_san), 0)

    def test_generated_kernel_batch_prefetch_policies_layouts_and_copy(self) -> None:
        """Verify generated C++17 kernels across AoS/HotColdSplit, all ReadPolicies (Eager/Deferred/Lazy/AUTO),
        single-event vs on_batch<0/4/16> vs on_batch_to_buffer, empty/1-len/tail batches, missing recovery,
        copy/move semantics, and bit-exact equality."""
        comp = "g++" if HAS_GPP else ("clang++" if HAS_CLANGPP else ("cl" if HAS_CL else None))
        if comp is None:
            self.skipTest("No C++17 compiler available")

        variants = [
            ("K_Aos_Def", LayoutPolicy.AOS, ReadPolicy.DEFERRED, ReadPolicy.DEFERRED),
            ("K_Aos_Eag", LayoutPolicy.AOS, ReadPolicy.EAGER, ReadPolicy.EAGER),
            ("K_Aos_Lazy", LayoutPolicy.AOS, ReadPolicy.LAZY_CACHED, ReadPolicy.LAZY_CACHED),
            ("K_HC_Auto", LayoutPolicy.HOT_COLD_SPLIT, ReadPolicy.AUTO, ReadPolicy.AUTO),
        ]
        headers = []
        for nm, lay, qp, tp in variants:
            ir = _build_multi_event_graph(nm, lay, qp, tp)
            plan = plan_kernel(ir, enable_static_mat=True, enable_output_reuse=True, enable_shared_extrema=True)
            code = generate_cpp(plan).header_code
            # Verify Event-Aware Prefetch for HotColdSplit quote touches hot_ ONLY and NOT cold_
            if nm == "K_HC_Auto":
                q_pf = code.split("inline void prefetch_quote(")[1].split("    }")[0]
                self.assertIn("hot_[key]", q_pf)
                self.assertNotIn("cold_[key]", q_pf)
            if headers:
                code = code.replace("#pragma once", "").replace('#include "runtime/ik_primitives.hpp"', "").replace('#include "runtime/ik_memory.hpp"', "")
            headers.append(code)

        combined = "\n".join(headers)
        harness = r"""
#include "kernel.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static bool bit_eq(double a, double b) noexcept {
    if (std::isnan(a) && std::isnan(b)) return true;
    if (std::isnan(a) != std::isnan(b)) return false;
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(double));
    std::memcpy(&ub, &b, sizeof(double));
    return ua == ub;
}

template <typename K>
static std::vector<double> run_single(std::size_t num_keys, ik::runtime::PagePolicy pp) {
    K k(num_keys, pp);
    // Test copy & move semantics preservation
    K k_copy(k);
    K k_moved(std::move(k_copy));
    k = std::move(k_moved);
    k.reset();

    std::vector<double> out_all;
    double row[K::kNumOutputs];
    // Trades before quote (missing NaN) -> quotes -> interleaved multi-key -> wraparound
    for (int i = 0; i < 400; ++i) {
        uint32_t key = static_cast<uint32_t>((i * 7) % num_keys);
        bool is_q = (i >= 40) && ((i % 3) != 0);
        if (is_q) {
            double b = 100.0 + (i % 11) * 0.25;
            k.on_quote(key, b, b + 0.5);
        } else {
            double px = 100.1 + (i % 13) * 0.125;
            double qty = 10.0 + (i % 5) * 2.0;
            int8_t side = (i & 1) ? 1 : -1;
            k.on_trade(key, px, qty, side);
        }
        if ((i % 4) == 0) {
            k.read_features(key, row);
            out_all.insert(out_all.end(), row, row + K::kNumOutputs);
        }
    }
    return out_all;
}

template <typename K, std::size_t PFD>
static std::vector<double> run_batched(std::size_t num_keys, ik::runtime::PagePolicy pp) {
    K k(num_keys, pp);
    // Edge case 1: empty batch & nullptr
    k.template on_batch<PFD>(nullptr, 0, [&](std::size_t, uint32_t, const double*) noexcept {});
    typename K::BatchEvent dummy = K::BatchEvent::make_quote(0, 1.0, 2.0, false);
    k.template on_batch<PFD>(&dummy, 0, [&](std::size_t, uint32_t, const double*) noexcept {});

    std::vector<typename K::BatchEvent> all_ev;
    all_ev.reserve(400);
    for (int i = 0; i < 400; ++i) {
        uint32_t key = static_cast<uint32_t>((i * 7) % num_keys);
        bool is_q = (i >= 40) && ((i % 3) != 0);
        bool ra = ((i % 4) == 0);
        if (is_q) {
            double b = 100.0 + (i % 11) * 0.25;
            all_ev.push_back(K::BatchEvent::make_quote(key, b, b + 0.5, ra));
        } else {
            double px = 100.1 + (i % 13) * 0.125;
            double qty = 10.0 + (i % 5) * 2.0;
            int8_t side = (i & 1) ? 1 : -1;
            all_ev.push_back(K::BatchEvent::make_trade(key, px, qty, side, ra));
        }
    }

    // Irregular batch sizes including length 1 and < PrefetchDist
    const std::size_t chunks[] = {1, 2, 3, 7, 15, 32, 5, 1, 64, 270};
    std::vector<double> out_all;
    std::size_t pos = 0;
    for (std::size_t ch : chunks) {
        std::size_t n = (pos + ch <= all_ev.size()) ? ch : (all_ev.size() - pos);
        if (n == 0) break;
        k.template on_batch<PFD>(all_ev.data() + pos, n, [&](std::size_t, uint32_t, const double* row) noexcept {
            out_all.insert(out_all.end(), row, row + K::kNumOutputs);
        });
        pos += n;
    }

    // Also test on_batch_to_buffer null & capacity clamping (must not crash or overwrite)
    K k2(num_keys, pp);
    if (k2.template on_batch_to_buffer<PFD>(all_ev.data(), 20, nullptr, 10) != 0) return {};
    double small_buf[2 * K::kNumOutputs];
    if (k2.template on_batch_to_buffer<PFD>(all_ev.data(), 40, small_buf, 2) != 2) return {};
    return out_all;
}

int main() {
    const std::size_t K = 11;
    auto ref = run_single<K_Aos_Def>(K, ik::runtime::PagePolicy::Default);
    int bad = 0;
    auto check = [&](const char* nm, const std::vector<double>& got) {
        if (got.size() != ref.size()) { std::fprintf(stderr, "SIZE %s\n", nm); ++bad; return; }
        for (std::size_t i = 0; i < ref.size(); ++i) {
            if (!bit_eq(ref[i], got[i])) {
                std::fprintf(stderr, "DIFF %s at %zu: %.17g vs %.17g\n", nm, i, ref[i], got[i]);
                ++bad; return;
            }
        }
    };
    check("Aos_Def_b0", run_batched<K_Aos_Def, 0>(K, ik::runtime::PagePolicy::Default));
    check("Aos_Def_b4", run_batched<K_Aos_Def, 4>(K, ik::runtime::PagePolicy::TransparentHugePage));
    check("Aos_Def_b16", run_batched<K_Aos_Def, 16>(K, ik::runtime::PagePolicy::NoHugePage));
    check("Aos_Eag_single", run_single<K_Aos_Eag>(K, ik::runtime::PagePolicy::Default));
    check("Aos_Eag_b4", run_batched<K_Aos_Eag, 4>(K, ik::runtime::PagePolicy::Default));
    check("Aos_Lazy_single", run_single<K_Aos_Lazy>(K, ik::runtime::PagePolicy::Default));
    check("Aos_Lazy_b4", run_batched<K_Aos_Lazy, 4>(K, ik::runtime::PagePolicy::Default));
    check("HC_Auto_single", run_single<K_HC_Auto>(K, ik::runtime::PagePolicy::Default));
    check("HC_Auto_b4_thp", run_batched<K_HC_Auto, 4>(K, ik::runtime::PagePolicy::TransparentHugePage));
    std::printf("%d\n", bad);
    return bad == 0 ? 0 : 1;
}
"""
        out = _compile_and_run(combined, harness, compiler_bin=comp)
        self.assertEqual(int(out), 0)
        if HAS_CLANGPP:
            out_san = _compile_and_run(
                combined, harness, compiler_bin="clang++",
                extra_flags=("-fsanitize=address,undefined", "-fno-omit-frame-pointer"),
            )
            self.assertEqual(int(out_san), 0)


if __name__ == "__main__":
    unittest.main()
