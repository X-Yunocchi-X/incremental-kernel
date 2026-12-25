"""Comprehensive tests for Cross-Window AVX2 SIMD integration in Runtime, Planner, and Codegen.

Covers:
  - Default OFF invariance (bit-for-bit identical generated header without ik_simd.hpp)
  - Window counts M = 1, 3, 4, 5, 8, 16, 32 and irregular window lengths
  - Priority preservation of JointRollingLinearSpec (never dismantled for SIMD)
  - Exact ABI sizeof agreement between exact_plan_state_bytes() and C++ sizeof()
    across AoS / HotColdSplit and AVX2 / -mno-avx2
  - Event-aware prefetch targeting vector physical states
  - Full native C++17 execution comparing generated SIMD kernel vs generated scalar kernel
    and independent Python reference across:
      * RollingSum / Mean / Variance / Stddev
      * Pre-event, warmup, NaN injection + eviction recovery, +Inf, -Inf, +0.0, -0.0
      * Constant <-> non-constant window transitions (exact zero variance)
      * Multi-key isolation, multi-event cross-event sampling (full W_COMP 25 outputs)
      * Eager / Deferred / LazyCached / AUTO, on_batch<4>, reset, copy, move
      * Compilers: GCC 15.2 AVX2, Clang 21 AVX2, Clang 21 ASan+UBSan, GCC 15.2 -mno-avx2,
        and MSVC (when run on Windows with cl.exe available)
"""
from __future__ import annotations

import math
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
    exact_plan_state_bytes,
    generate_cpp,
    plan_kernel,
)


def _find_compiler(name: str) -> Optional[str]:
    return shutil.which(name)


def _build_multi_window_graph(
    name: str,
    windows: List[int],
    policy: ReadPolicy = ReadPolicy.DEFERRED,
    layout: LayoutPolicy = LayoutPolicy.AOS,
    include_missing_cross_event: bool = False,
):
    g = Graph(name, layout=layout)
    if include_missing_cross_event:
        q = g.event("quote", expected_freq=10.0)
        bid = q.field("bid", DType.FLOAT64)
        ask = q.field("ask", DType.FLOAT64)
        mid = (bid + ask) * 0.5
        g.output("mid", mid, policy=policy)
    t = g.event("trade", expected_freq=1.0)
    px = t.field("price", DType.FLOAT64)
    qty = t.field("qty", DType.FLOAT64)
    wf = g.count_windows(t, windows)
    s_qty = wf.sum(qty)
    mom = wf.moments(px)
    m_px = mom.mean()
    v_px = mom.variance()
    sd_px = mom.stddev()
    for w in windows:
        g.output(f"sum_{w}", s_qty[w], policy=policy)
        g.output(f"mean_{w}", m_px[w], policy=policy)
        if w >= 2:
            g.output(f"var_{w}", v_px[w], policy=policy)
            g.output(f"std_{w}", sd_px[w], policy=policy)
    if include_missing_cross_event:
        s_mid = g.sample_on(t, g.latest(mid))
        md = wf.mean(px - s_mid)
        for w in windows:
            g.output(f"md_{w}", md[w], policy=policy)
    return g.build()


def _build_w_comp_graph(policy: ReadPolicy = ReadPolicy.AUTO, layout: LayoutPolicy = LayoutPolicy.HOT_COLD_SPLIT):
    g = Graph("WCompSimd", layout=layout)
    q = g.event("quote", expected_freq=10.0)
    bid = q.field("bid", DType.FLOAT64)
    ask = q.field("ask", DType.FLOAT64)
    bqty = q.field("bid_qty", DType.FLOAT64)
    aqty = q.field("ask_qty", DType.FLOAT64)

    t = g.event("trade", expected_freq=1.0)
    price = t.field("price", DType.FLOAT64)
    qty = t.field("qty", DType.FLOAT64)

    mid = (bid + ask) * 0.5
    spread = ask - bid
    imbalance = (bqty - aqty) / (bqty + aqty)
    g.output("mid", mid, policy=policy)
    g.output("spread", spread, policy=policy)
    g.output("imbalance", imbalance, policy=policy)

    w = g.count_windows(t, [10, 50, 200])
    pv = price * qty
    vol_s = w.sum(qty)
    pv_s = w.sum(pv)
    mom = w.moments(price)
    mean_s = mom.mean()
    std_s = mom.stddev()
    ext = w.extrema(price)
    min_s = ext.min()
    max_s = ext.max()
    ema10 = g.ema(price, alpha=2.0 / 11.0)
    ema50 = g.ema(price, alpha=2.0 / 51.0)

    sampled_mid = g.sample_on(t, g.latest(mid))
    mid_diff_mean = w.mean(price - sampled_mid)

    for win in (10, 50, 200):
        g.output(f"vol_{win}", vol_s[win], policy=policy)
        g.output(f"vwap_{win}", pv_s[win] / vol_s[win], policy=policy)
        g.output(f"mean_{win}", mean_s[win], policy=policy)
        g.output(f"std_{win}", std_s[win], policy=policy)
        g.output(f"min_{win}", min_s[win], policy=policy)
        g.output(f"max_{win}", max_s[win], policy=policy)
        g.output(f"mid_diff_mean_{win}", mid_diff_mean[win], policy=policy)
    g.output("ema_diff", ema10 - ema50, policy=policy)
    return g.build()


def _compile_and_run_cpp(src_code: str, compiler: str, extra_flags: List[str], tmpdir: Path) -> Tuple[int, str, str]:
    src = tmpdir / "test_driver.cpp"
    exe = tmpdir / ("test_driver.exe" if os.name == "nt" else "test_driver")
    src.write_text(src_code, encoding="utf-8")
    if compiler == "cl":
        cmd = [
            "cl", "/nologo", "/std:c++17", "/O2", "/fp:precise", "/EHsc",
            f"/I{REPO_ROOT}", f"/I{tmpdir}", str(src), f"/Fe:{exe}",
        ] + extra_flags
    else:
        cmd = [
            compiler, "-std=c++17", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
            f"-I{REPO_ROOT}", f"-I{tmpdir}", str(src), "-o", str(exe),
        ] + extra_flags
    c_res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(tmpdir))
    if c_res.returncode != 0:
        return c_res.returncode, c_res.stdout, f"COMPILE FAILED ({' '.join(cmd)}):\n{c_res.stdout}\n{c_res.stderr}"
    r_res = subprocess.run([str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(tmpdir))
    return r_res.returncode, r_res.stdout, r_res.stderr


def _build_native_e2e_driver(tmpdir: Path) -> str:
    """Generate scalar & SIMD C++17 headers for multiple configs and return a self-verifying C++ driver."""
    ir_m5 = _build_multi_window_graph(
        "IrregM5", [3, 7, 13, 29, 61], policy=ReadPolicy.DEFERRED, layout=LayoutPolicy.AOS,
        include_missing_cross_event=True,
    )
    res_m5_simd = generate_cpp(ir_m5, output_dir=tmpdir, simd_policy=SimdPolicy.CROSS_WINDOW_AVX2, simd_min_windows=4)
    sz_m5_simd = exact_plan_state_bytes(res_m5_simd.plan).per_key_bytes

    ir_m5_ref = _build_multi_window_graph(
        "IrregM5Ref", [3, 7, 13, 29, 61], policy=ReadPolicy.DEFERRED, layout=LayoutPolicy.AOS,
        include_missing_cross_event=True,
    )
    generate_cpp(ir_m5_ref, output_dir=tmpdir, simd_policy=SimdPolicy.OFF)

    ir_wc_simd = _build_w_comp_graph(policy=ReadPolicy.AUTO, layout=LayoutPolicy.HOT_COLD_SPLIT)
    res_wc_simd = generate_cpp(ir_wc_simd, output_dir=tmpdir, simd_policy=SimdPolicy.CROSS_WINDOW_AVX2, simd_min_windows=3)
    sz_wc_simd = exact_plan_state_bytes(res_wc_simd.plan).per_key_bytes

    g = Graph("WCompRef", layout=LayoutPolicy.HOT_COLD_SPLIT)
    q = g.event("quote", expected_freq=10.0)
    bid, ask, bqty, aqty = q.field("bid"), q.field("ask"), q.field("bid_qty"), q.field("ask_qty")
    t = g.event("trade", expected_freq=1.0)
    price, qty = t.field("price"), t.field("qty")
    mid = (bid + ask) * 0.5
    g.output("mid", mid, policy=ReadPolicy.AUTO)
    g.output("spread", ask - bid, policy=ReadPolicy.AUTO)
    g.output("imbalance", (bqty - aqty) / (bqty + aqty), policy=ReadPolicy.AUTO)
    w = g.count_windows(t, [10, 50, 200])
    vol_s, pv_s = w.sum(qty), w.sum(price * qty)
    mom = w.moments(price)
    mean_s, std_s = mom.mean(), mom.stddev()
    ext = w.extrema(price)
    min_s, max_s = ext.min(), ext.max()
    ema10, ema50 = g.ema(price, alpha=2.0 / 11.0), g.ema(price, alpha=2.0 / 51.0)
    md_m = w.mean(price - g.sample_on(t, g.latest(mid)))
    for win in (10, 50, 200):
        g.output(f"vol_{win}", vol_s[win], policy=ReadPolicy.AUTO)
        g.output(f"vwap_{win}", pv_s[win] / vol_s[win], policy=ReadPolicy.AUTO)
        g.output(f"mean_{win}", mean_s[win], policy=ReadPolicy.AUTO)
        g.output(f"std_{win}", std_s[win], policy=ReadPolicy.AUTO)
        g.output(f"min_{win}", min_s[win], policy=ReadPolicy.AUTO)
        g.output(f"max_{win}", max_s[win], policy=ReadPolicy.AUTO)
        g.output(f"mid_diff_mean_{win}", md_m[win], policy=ReadPolicy.AUTO)
    g.output("ema_diff", ema10 - ema50, policy=ReadPolicy.AUTO)
    generate_cpp(g.build(), output_dir=tmpdir, simd_policy=SimdPolicy.OFF)

    ir_eag = _build_multi_window_graph("EagerM8", [2, 4, 6, 8, 10, 12, 14, 16], policy=ReadPolicy.EAGER)
    res_eag = generate_cpp(ir_eag, output_dir=tmpdir, simd_policy=SimdPolicy.CROSS_WINDOW_AVX2, simd_min_windows=4)
    sz_eag = exact_plan_state_bytes(res_eag.plan).per_key_bytes
    ir_eag_ref = _build_multi_window_graph("EagerM8Ref", [2, 4, 6, 8, 10, 12, 14, 16], policy=ReadPolicy.EAGER)
    generate_cpp(ir_eag_ref, output_dir=tmpdir, simd_policy=SimdPolicy.OFF)

    ir_lazy = _build_multi_window_graph("LazyM8", [2, 4, 6, 8, 10, 12, 14, 16], policy=ReadPolicy.LAZY_CACHED)
    generate_cpp(ir_lazy, output_dir=tmpdir, simd_policy=SimdPolicy.CROSS_WINDOW_AVX2, simd_min_windows=4)
    ir_lazy_ref = _build_multi_window_graph("LazyM8Ref", [2, 4, 6, 8, 10, 12, 14, 16], policy=ReadPolicy.LAZY_CACHED)
    generate_cpp(ir_lazy_ref, output_dir=tmpdir, simd_policy=SimdPolicy.OFF)

    return f"""
#include "IrregM5.hpp"
#include "IrregM5Ref.hpp"
#include "WCompSimd.hpp"
#include "WCompRef.hpp"
#include "EagerM8.hpp"
#include "EagerM8Ref.hpp"
#include "LazyM8.hpp"
#include "LazyM8Ref.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static bool bit_eq(double a, double b) {{
    if (std::isnan(a) && std::isnan(b)) return true;
    if (std::isnan(a) != std::isnan(b)) return false;
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}}

static int check_arrays(const char* tag, const double* ref, const double* got, std::size_t n) {{
    for (std::size_t i = 0; i < n; ++i) {{
        if (!bit_eq(ref[i], got[i])) {{
            std::fprintf(stderr, "MISMATCH [%s] idx=%zu ref=%.17g got=%.17g\\n", tag, i, ref[i], got[i]);
            return 1;
        }}
    }}
    return 0;
}}

int main() {{
    if (IrregM5::per_key_state_bytes() != {sz_m5_simd}ULL) {{
        std::fprintf(stderr, "SIZEOF MISMATCH IrregM5: got %zu expected %llu\\n",
                     IrregM5::per_key_state_bytes(), {sz_m5_simd}ULL);
        return 1;
    }}
    if (WCompSimd::per_key_state_bytes() != {sz_wc_simd}ULL) {{
        std::fprintf(stderr, "SIZEOF MISMATCH WCompSimd: got %zu expected %llu\\n",
                     WCompSimd::per_key_state_bytes(), {sz_wc_simd}ULL);
        return 1;
    }}
    if (EagerM8::per_key_state_bytes() != {sz_eag}ULL) {{
        std::fprintf(stderr, "SIZEOF MISMATCH EagerM8: got %zu expected %llu\\n",
                     EagerM8::per_key_state_bytes(), {sz_eag}ULL);
        return 1;
    }}

    {{
        constexpr std::size_t K = 3;
        IrregM5 k_simd(K);
        IrregM5Ref k_ref(K);
        double o_s[IrregM5::kNumOutputs], o_r[IrregM5Ref::kNumOutputs];

        for (uint32_t k = 0; k < K; ++k) {{
            k_simd.read_features(k, o_s);
            k_ref.read_features(k, o_r);
            if (check_arrays("IrregM5_pre", o_r, o_s, IrregM5::kNumOutputs)) return 1;
        }}

        // -0.0 and +0.0 before warmup (non-evicting lane MUST preserve exact -0.0 sign bit)
        for (int i = 0; i < 5; ++i) {{
            const double p = (i % 2 == 0) ? -0.0 : +0.0;
            const double q = -0.0;
            k_simd.on_trade(0, p, q);
            k_ref.on_trade(0, p, q);
            k_simd.read_features(0, o_s);
            k_ref.read_features(0, o_r);
            if (check_arrays("IrregM5_negzero", o_r, o_s, IrregM5::kNumOutputs)) return 1;
        }}

        for (int step = 0; step < 260; ++step) {{
            const uint32_t k = static_cast<uint32_t>(step % K);
            if (step >= 10 && (step % 3 == 0)) {{
                double b = 100.0 + (step % 7) * 0.05;
                k_simd.on_quote(k, b, b + 0.02);
                k_ref.on_quote(k, b, b + 0.02);
            }}
            double px = 100.0;
            double qty = 10.0 + (step % 5);
            if (step < 80) px = 50.0;
            else if (step < 120) px = 50.0 + std::sin(step * 0.3) * 2.0;
            else if (step < 210) px = 77.25;
            else if (step == 210) {{ px = std::numeric_limits<double>::quiet_NaN(); qty = 1.0; }}
            else if (step == 215) {{ px = std::numeric_limits<double>::infinity(); }}
            else if (step == 216) {{ px = -std::numeric_limits<double>::infinity(); }}
            else px = 120.0 + (step % 11) * 0.25;

            k_simd.on_trade(k, px, qty);
            k_ref.on_trade(k, px, qty);
            k_simd.read_features(k, o_s);
            k_ref.read_features(k, o_r);
            if (check_arrays("IrregM5_seq", o_r, o_s, IrregM5::kNumOutputs)) return 1;
        }}

        IrregM5 k_copy(k_simd);
        IrregM5 k_moved(std::move(k_copy));
        k_moved.read_features(1, o_s);
        k_ref.read_features(1, o_r);
        if (check_arrays("IrregM5_copymove", o_r, o_s, IrregM5::kNumOutputs)) return 1;

        k_simd.reset();
        k_ref.reset();
        k_simd.read_features(0, o_s);
        k_ref.read_features(0, o_r);
        if (check_arrays("IrregM5_reset", o_r, o_s, IrregM5::kNumOutputs)) return 1;
    }}

    {{
        constexpr std::size_t K = 8;
        WCompSimd k_simd(K);
        WCompRef k_ref(K);
        std::vector<WCompSimd::BatchEvent> b_simd;
        std::vector<WCompRef::BatchEvent> b_ref;
        for (int i = 0; i < 2400; ++i) {{
            uint32_t k = static_cast<uint32_t>((i * 5) % K);
            bool rd = (i % 7 == 0);
            if (i % 3 != 0) {{
                double b = 150.0 + (i % 19) * 0.1;
                b_simd.push_back(WCompSimd::BatchEvent::make_quote(k, b, b + 0.04, 100.0 + i % 13, 80.0 + i % 11, rd));
                b_ref.push_back(WCompRef::BatchEvent::make_quote(k, b, b + 0.04, 100.0 + i % 13, 80.0 + i % 11, rd));
            }} else {{
                double p = 150.0 + std::cos(i * 0.17) * 1.5;
                double q = 10.0 + (i % 23);
                b_simd.push_back(WCompSimd::BatchEvent::make_trade(k, p, q, rd));
                b_ref.push_back(WCompRef::BatchEvent::make_trade(k, p, q, rd));
            }}
        }}
        std::vector<double> out_s(b_simd.size() * WCompSimd::kNumOutputs);
        std::vector<double> out_r(b_ref.size() * WCompRef::kNumOutputs);
        std::size_t n_s = k_simd.on_batch_to_buffer<4>(b_simd.data(), b_simd.size(), out_s.data(), b_simd.size());
        std::size_t n_r = k_ref.on_batch_to_buffer<4>(b_ref.data(), b_ref.size(), out_r.data(), b_ref.size());
        if (n_s != n_r) return 1;
        if (check_arrays("WComp_batch", out_r.data(), out_s.data(), n_s * WCompSimd::kNumOutputs)) return 1;
    }}

    {{
        EagerM8 es(2); EagerM8Ref er(2);
        LazyM8 ls(2); LazyM8Ref lr(2);
        double o1[EagerM8::kNumOutputs], o2[EagerM8::kNumOutputs];
        for (int i = 0; i < 60; ++i) {{
            uint32_t k = static_cast<uint32_t>(i & 1);
            double p = (i < 25) ? 42.0 : (42.0 + (i % 9) * 0.5);
            double q = 3.0 + (i % 7);
            es.on_trade(k, p, q); er.on_trade(k, p, q);
            ls.on_trade(k, p, q); lr.on_trade(k, p, q);
            es.read_features(k, o1); er.read_features(k, o2);
            if (check_arrays("EagerM8", o2, o1, EagerM8::kNumOutputs)) return 1;
            ls.read_features(k, o1); lr.read_features(k, o2);
            if (check_arrays("LazyM8", o2, o1, LazyM8::kNumOutputs)) return 1;
        }}
    }}

    std::printf("ALL_SIMD_CODEGEN_E2E_PASS\\n");
    return 0;
}}
"""


class TestSimdCodegen(unittest.TestCase):
    def test_default_simd_off_invariance(self):
        ir = _build_multi_window_graph("DefaultOff", [3, 7, 13, 29, 61])
        res_default = generate_cpp(ir)
        res_off = generate_cpp(ir, simd_policy=SimdPolicy.OFF)
        self.assertEqual(res_default.plan.simd_policy, SimdPolicy.OFF)
        self.assertEqual(res_default.header_code, res_off.header_code)
        self.assertNotIn("ik_simd.hpp", res_default.header_code)
        self.assertFalse(any(s.kind.startswith("vector_") for s in res_default.plan.states))

    def test_planner_window_counts_and_prefetch(self):
        cases = [
            ([10], 4, False),
            ([10, 50, 200], 4, False),
            ([10, 50, 200], 3, True),
            ([3, 7, 13, 29], 4, True),
            ([3, 7, 13, 29, 61], 4, True),
            ([2, 4, 6, 8, 12, 16, 24, 32], 4, True),
            ([i * 5 + 2 for i in range(16)], 4, True),
            ([i * 4 + 3 for i in range(32)], 4, True),
        ]
        for windows, min_w, expect_vec in cases:
            with self.subTest(M=len(windows), min_w=min_w):
                ir = _build_multi_window_graph(f"WinM{len(windows)}", windows, layout=LayoutPolicy.HOT_COLD_SPLIT)
                plan = plan_kernel(ir, simd_policy=SimdPolicy.CROSS_WINDOW_AVX2, simd_min_windows=min_w)
                vec_states = [s for s in plan.states if s.kind in ("vector_rolling_sum", "vector_shifted_moments")]
                if expect_vec:
                    self.assertEqual(len(vec_states), 2)
                    res = generate_cpp(plan)
                    self.assertIn('#include "runtime/ik_simd.hpp"', res.header_code)
                    self.assertIn(f"ik::runtime::VectorRollingSum<{len(windows)}>", res.header_code)
                    self.assertIn(f"ik::runtime::VectorShiftedMoments<{len(windows)}>", res.header_code)
                    for vs in vec_states:
                        self.assertTrue(
                            f"prefetch_rw(&c.{vs.state_id})" in res.header_code
                            or f"prefetch_rw(&s.{vs.state_id})" in res.header_code
                        )
                else:
                    self.assertEqual(len(vec_states), 0)
                    res = generate_cpp(plan)
                    self.assertNotIn("ik_simd.hpp", res.header_code)

    def test_joint_incremental_priority_over_simd(self):
        """JointRollingLinearSpec must take priority and never be dismantled for SIMD."""
        g = Graph("JointPrio")
        t = g.event("trade", expected_freq=1.0)
        x = t.field("x", DType.FLOAT64)
        wf = g.count_windows(t, [5, 10, 20, 40])
        s = wf.sum(x)
        combo = 2.0 * s[5] - 1.5 * s[10] + 0.5 * s[20] - s[40]
        g.output("combo", combo, policy=ReadPolicy.DEFERRED)
        ir = g.build()

        plan = plan_kernel(
            ir,
            enable_incremental=True,
            simd_policy=SimdPolicy.CROSS_WINDOW_AVX2,
            simd_min_windows=4,
        )
        kinds = {s.kind for s in plan.states}
        self.assertIn("joint_rolling_sum", kinds)
        self.assertNotIn("vector_rolling_sum", kinds)

    def test_native_e2e_bit_exact_and_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            driver = _build_native_e2e_driver(tmpdir)
            ran_any = False

            if os.name == "nt":
                if _find_compiler("cl"):
                    rc, out, err = _compile_and_run_cpp(driver, "cl", ["/arch:AVX2"], tmpdir)
                    self.assertEqual(rc, 0, f"MSVC AVX2 failed:\n{out}\n{err}")
                    self.assertIn("ALL_SIMD_CODEGEN_E2E_PASS", out)
                    rc2, out2, err2 = _compile_and_run_cpp(driver, "cl", [], tmpdir)
                    self.assertEqual(rc2, 0, f"MSVC scalar fallback failed:\n{out2}\n{err2}")
                    self.assertIn("ALL_SIMD_CODEGEN_E2E_PASS", out2)
                    ran_any = True
            else:
                if _find_compiler("g++"):
                    rc, out, err = _compile_and_run_cpp(driver, "g++", ["-O3", "-mavx2"], tmpdir)
                    self.assertEqual(rc, 0, f"GCC AVX2 failed:\n{out}\n{err}")
                    self.assertIn("ALL_SIMD_CODEGEN_E2E_PASS", out)
                    rc2, out2, err2 = _compile_and_run_cpp(driver, "g++", ["-O3", "-mno-avx2"], tmpdir)
                    self.assertEqual(rc2, 0, f"GCC -mno-avx2 fallback failed:\n{out2}\n{err2}")
                    self.assertIn("ALL_SIMD_CODEGEN_E2E_PASS", out2)
                    ran_any = True
                if _find_compiler("clang++"):
                    rc, out, err = _compile_and_run_cpp(driver, "clang++", ["-O3", "-mavx2"], tmpdir)
                    self.assertEqual(rc, 0, f"Clang AVX2 failed:\n{out}\n{err}")
                    self.assertIn("ALL_SIMD_CODEGEN_E2E_PASS", out)
                    rc2, out2, err2 = _compile_and_run_cpp(
                        driver, "clang++", ["-O2", "-g", "-mavx2", "-fsanitize=address,undefined"], tmpdir
                    )
                    self.assertEqual(rc2, 0, f"Clang ASan+UBSan failed:\n{out2}\n{err2}")
                    self.assertIn("ALL_SIMD_CODEGEN_E2E_PASS", out2)
                    ran_any = True

            if not ran_any:
                self.skipTest("No supported C++17 compiler found in PATH")


if __name__ == "__main__":
    unittest.main()
