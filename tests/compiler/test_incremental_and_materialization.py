"""Comprehensive tests for general incremental computation, static materialization,
output cache reuse, ReadPolicy.AUTO, exact target-ABI sizeof, and independent reference verification.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler import (
    DType,
    Graph,
    LayoutPolicy,
    ReadPolicy,
    SemanticOptConfig,
    exact_plan_state_bytes,
    generate_cpp,
    optimize_semantic,
    plan_kernel,
)

HAS_GPP = shutil.which("g++") is not None
HAS_CLANGPP = shutil.which("clang++") is not None


def _compile_and_run_cpp(
    header_code: str,
    harness_cpp: str,
    *,
    compiler_bin: str = "g++",
    extra_flags: Tuple[str, ...] = (),
) -> str:
    with tempfile.TemporaryDirectory(prefix="ik_inc_test_") as tmp:
        tp = Path(tmp)
        (tp / "kernel.hpp").write_text(header_code, encoding="utf-8")
        (tp / "main.cpp").write_text(harness_cpp, encoding="utf-8")
        exe = tp / "test_bin"
        cmd = [
            compiler_bin,
            "-O2",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            *extra_flags,
            f"-I{ROOT}",
            str(tp / "main.cpp"),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True)
        assert comp.returncode == 0, f"{compiler_bin} failed:\n{comp.stderr}\n---HEADER---\n{header_code[:1200]}"
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, f"Execution failed (rc={run.returncode}):\nstdout={run.stdout}\nstderr={run.stderr}"
        return run.stdout.strip()


class TestExactSizeofAndAutoPolicy(unittest.TestCase):
    """Tests that run in both zero-dep Windows and Linux environments."""

    def test_auto_policy_respects_explicit_and_zero_freq_never_drops_updates(self) -> None:
        g = Graph("AutoPolicyTest")
        q = g.event("quote", expected_freq=0.0)  # zero frequency hint MUST NOT drop updates
        t = g.event("trade", expected_freq=1.0)
        bid, ask = q.field("bid"), q.field("ask")
        px, qty = t.field("px"), t.field("qty")
        g.output("explicit_eager", (bid + ask) * 0.5, policy=ReadPolicy.EAGER, expected_read_freq=0.01)
        g.output("auto_quote_div", (ask - bid) / (ask + bid + 1e-12), policy=ReadPolicy.AUTO, expected_read_freq=1.0)
        g.output("auto_trade_rare_read", (px * qty + px) / (qty + 1.0), policy=ReadPolicy.AUTO, expected_read_freq=0.01)
        ir = g.build()

        plan = plan_kernel(ir, enable_static_mat=True, enable_output_reuse=True)
        omap = {o.name: o for o in plan.outputs}
        # Explicit EAGER untouched
        self.assertEqual(omap["explicit_eager"].policy, ReadPolicy.EAGER)
        # AUTO statically resolved to concrete policies (never left as AUTO)
        for o in plan.outputs:
            self.assertIn(o.policy, (ReadPolicy.EAGER, ReadPolicy.DEFERRED, ReadPolicy.LAZY_CACHED))
        # Zero-freq event 'quote' still has valid update steps in event_plans
        self.assertGreater(len(plan.event_plans["quote"].steps), 0)

    def test_joint_rolling_rejection_when_components_are_outputs(self) -> None:
        """If component sums are already outputs, joint accumulator must be rejected."""
        g = Graph("JointRejectTest", algebraic_opt=True)
        ev = g.event("trade")
        x, y = ev.field("x"), ev.field("y")
        w = g.count_windows(ev, [10, 20])
        g.output("sx10", w.sum(x)[10])
        g.output("sy20", w.sum(y)[20])
        g.output("combo", 2.0 * w.sum(x)[10] + 3.0 * w.sum(y)[20])
        plan = plan_kernel(g.build(), enable_incremental=True)
        assert plan.inc_mat_plan is not None
        self.assertEqual(len(plan.inc_mat_plan.joint_rolling_specs), 0)
        self.assertTrue(any(d.kind == "joint_rolling_linear" and not d.accepted for d in plan.inc_mat_plan.decisions))

    def test_inc_diff_cost_model_rejects_unprofitable_arith(self) -> None:
        """Cost model must actively reject finite-diff when direct recomputation is cheaper."""
        g = Graph("IncRejectTest")
        ev = g.event("ev")
        a, b, c, d = ev.field("a"), ev.field("b"), ev.field("c"), ev.field("d")
        g.output("prod", (a * b) * (c * d))
        plan = plan_kernel(g.build(), enable_incremental=True, force_inc_diff=False)
        assert plan.inc_mat_plan is not None
        self.assertEqual(len(plan.inc_mat_plan.inc_diff_specs), 0)
        self.assertTrue(any(d.kind == "inc_diff" and not d.accepted for d in plan.inc_mat_plan.decisions))


@unittest.skipUnless(HAS_GPP, "Requires g++ for native C++17 compilation and verification")
class TestIncrementalAndMaterializationNativeE2E(unittest.TestCase):
    def test_exact_sizeof_matches_cpp_compiler_byte_for_byte(self) -> None:
        """Verify exact_plan_state_bytes() == C++ sizeof() across AoS, HotColdSplit, MonoDeque, ShiftedMoments, and new states."""
        for layout in (LayoutPolicy.AOS, LayoutPolicy.HOT_COLD_SPLIT):
            g = Graph(f"SizeofCheck_{layout.value}", layout=layout, algebraic_opt=True)
            q = g.event("quote", expected_freq=0.8)
            t = g.event("trade", expected_freq=0.2)
            bid, ask = q.field("bid"), q.field("ask")
            px, qty, side = t.field("px"), t.field("qty"), t.field("side", DType.INT8)
            mid = 0.5 * (bid + ask)
            lm = g.latest(mid)
            w = g.count_windows(t, [10, 50, 200])
            mom = w.moments(px)
            ext = w.extrema(px)
            g.output("mid", mid, policy=ReadPolicy.DEFERRED)
            g.output("jcombo", 2.0 * w.sum(px)[10] - 0.5 * w.sum(qty)[50] + 1.5 * w.sum(px - lm)[200], policy=ReadPolicy.DEFERRED)
            g.output("std50", mom.stddev()[50], policy=ReadPolicy.LAZY_CACHED)
            g.output("min200", ext.min()[200], policy=ReadPolicy.LAZY_CACHED)
            g.output("ema_px", g.ema(px, 0.1), policy=ReadPolicy.EAGER)
            g.output("net10", w.sum(side * qty)[10], policy=ReadPolicy.LAZY_CACHED)
            ir = g.build()

            plan = plan_kernel(ir, enable_incremental=True, enable_static_mat=True, enable_output_reuse=True)
            sz_rep = exact_plan_state_bytes(plan, sort_fields=True)
            code = generate_cpp(plan).header_code

            harness = f"""
#include <cstdio>
#include "kernel.hpp"
int main() {{
  static_assert({plan.name}::per_key_state_bytes() == {sz_rep.per_key_bytes}, "exact sizeof mismatch");
  std::printf("%zu\\n", {plan.name}::per_key_state_bytes());
  return 0;
}}
"""
            out = _compile_and_run_cpp(code, harness)
            self.assertEqual(int(out), sz_rep.per_key_bytes)

    def test_joint_rolling_4_windows_missing_recovery_multi_key_and_reset(self) -> None:
        """4 different windows [5, 12, 30, 75], mixed fields & cross-event missing recovery vs independent Python ref."""
        g = Graph("Joint4Win", algebraic_opt=True)
        q = g.event("quote", expected_freq=0.5)
        t = g.event("trade", expected_freq=0.5)
        m = q.field("m")
        x, y, z = t.field("x"), t.field("y"), t.field("z")
        lm = g.latest(m)
        w = g.count_windows(t, [5, 12, 30, 75])
        expr = (
            2.5 * w.sum(x)[5]
            - 1.25 * w.sum(y)[12]
            + 0.75 * w.sum(x - lm)[30]
            + 3.0 * w.sum(z)[75]
        )
        g.output("joint_out", expr, policy=ReadPolicy.DEFERRED)
        ir = g.build()

        plan = plan_kernel(ir, enable_incremental=True)
        assert plan.inc_mat_plan is not None
        self.assertEqual(len(plan.inc_mat_plan.joint_rolling_specs), 1)
        # All 4 independent RollingSum states eliminated -> replaced by 1 joint_rolling_sum
        self.assertEqual(sum(1 for s in plan.states if s.kind == "rolling_sum"), 0)
        self.assertEqual(sum(1 for s in plan.states if s.kind == "joint_rolling_sum"), 1)

        code = generate_cpp(plan).header_code

        # Build independent pure-Python reference (direct window sums, zero shared C++ logic)
        rng = random.Random(777)
        num_keys = 2
        events: List[Tuple[str, int, Tuple[float, ...]]] = []
        # First 4 trades BEFORE any quote arrives -> tests NaN propagation & later recovery after 30 trades
        for k in range(num_keys):
            events.append(("trade", k, (10.0 + k, 2.0, 3.0)))
            events.append(("trade", k, (11.0 + k, 2.5, 3.5)))
        for i in range(260):
            k = i % num_keys
            if i % 3 == 0:
                events.append(("quote", k, (9.5 + rng.uniform(-1, 1),)))
            else:
                events.append(("trade", k, (10.0 + rng.uniform(-2, 2), 2.0 + rng.uniform(-1, 1), 3.0 + rng.uniform(-1, 1))))

        # Compute independent reference outputs (including pre-event read, reset midpoint, post-reset)
        ref_state = [
            {"has_q": False, "m": math.nan, "hx": deque(maxlen=5), "hy": deque(maxlen=12), "hxm": deque(maxlen=30), "hz": deque(maxlen=75), "cnt": 0}
            for _ in range(num_keys)
        ]

        def ref_read(k: int) -> float:
            st = ref_state[k]
            if st["cnt"] < 75:
                return math.nan
            if any(math.isnan(v) for v in st["hxm"]):
                return math.nan
            return 2.5 * sum(st["hx"]) - 1.25 * sum(st["hy"]) + 0.75 * sum(st["hxm"]) + 3.0 * sum(st["hz"])

        checks: List[Tuple[str, int, float]] = []  # ("read", k, expected)
        cpp_lines = [
            "#include <cmath>",
            "#include <cstdio>",
            '#include "kernel.hpp"',
            "int main() {",
            f"  Joint4Win kern({num_keys});",
            "  double out[1]; int bad = 0; double max_abs = 0.0;",
        ]
        # Pre-first-event read must be NaN
        for k in range(num_keys):
            cpp_lines.append(f"  kern.read_features({k}u, out); if (!std::isnan(out[0])) ++bad;")

        for idx, (ev, k, vals) in enumerate(events):
            if idx == 180:
                # Test reset()
                cpp_lines.append("  kern.reset();")
                ref_state = [
                    {"has_q": False, "m": math.nan, "hx": deque(maxlen=5), "hy": deque(maxlen=12), "hxm": deque(maxlen=30), "hz": deque(maxlen=75), "cnt": 0}
                    for _ in range(num_keys)
                ]
            if ev == "quote":
                ref_state[k]["has_q"] = True
                ref_state[k]["m"] = vals[0]
                cpp_lines.append(f"  kern.on_quote({k}u, {vals[0]:.17g});")
            else:
                st = ref_state[k]
                st["cnt"] += 1
                st["hx"].append(vals[0])
                st["hy"].append(vals[1])
                st["hxm"].append(vals[0] - st["m"] if st["has_q"] else math.nan)
                st["hz"].append(vals[2])
                cpp_lines.append(f"  kern.on_trade({k}u, {vals[0]:.17g}, {vals[1]:.17g}, {vals[2]:.17g});")
            exp = ref_read(k)
            cpp_lines.append(f"  kern.read_features({k}u, out);")
            if math.isnan(exp):
                cpp_lines.append("  if (!std::isnan(out[0])) ++bad;")
            else:
                cpp_lines.append(
                    f"  if (std::isnan(out[0])) ++bad; else {{ double d = std::fabs(out[0] - ({exp:.17g})); "
                    f"if (d > max_abs) max_abs = d; if (d > 1e-10 + 1e-10 * std::fabs({exp:.17g})) ++bad; }}"
                )
        cpp_lines.append('  std::printf("{\\"bad\\": %d, \\"max_abs\\": %.17g}\\n", bad, max_abs);')
        cpp_lines.append("  return bad == 0 ? 0 : 1; }")

        res = json.loads(_compile_and_run_cpp(code, "\n".join(cpp_lines)))
        self.assertEqual(res["bad"], 0)
        self.assertLess(res["max_abs"], 1e-10)

    def test_dag_finite_diff_with_passive_sampling_nan_recovery_and_100k_drift(self) -> None:
        """Test general DAG finite-diff with passive latest_ref (Rule 1), NaN/Inf recovery (Rule 2), and 100k drift."""
        g = Graph("DagDiffMultiEv")
        q = g.event("quote")
        t = g.event("trade")
        qb = q.field("qb")
        a, b, c = t.field("a"), t.field("b"), t.field("c")
        lqb = g.latest(qb)
        # Multi-layer shared product + passive latest_ref (10+ arith ops)
        s1 = a + b
        s2 = b - c
        p1 = s1 * s2
        p2 = p1 * (a + lqb)
        f = p2 + s1 * lqb - (a * c)
        g.output("f", f, policy=ReadPolicy.DEFERRED)
        ir = g.build()

        plan = plan_kernel(ir, enable_incremental=True, force_inc_diff=True)
        assert plan.inc_mat_plan is not None
        self.assertEqual(len(plan.inc_mat_plan.inc_diff_specs), 1)
        code = generate_cpp(plan).header_code

        # Verify on: pre-quote NaN -> quote arrives (recovery) -> quote updates twice between trades
        # -> 100,000 events long-horizon drift check against exact direct formula!
        harness = """
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "kernel.hpp"

static double direct_f(double a, double b, double c, double qb) {
  double s1 = a + b;
  double s2 = b - c;
  double p1 = s1 * s2;
  double p2 = p1 * (a + qb);
  return p2 + s1 * qb - (a * c);
}

int main() {
  DagDiffMultiEv kern(2);
  double out[1];
  int bad = 0;

  // 1) Pre-quote trade -> must be NaN (fallback handles missing passive)
  kern.on_trade(0, 1.5, 2.5, 0.5);
  kern.read_features(0, out);
  if (!std::isnan(out[0])) ++bad;

  // 2) Quote arrives -> next trade recovers from NaN to exact value!
  kern.on_quote(0, 3.0);
  kern.on_trade(0, 1.5, 2.5, 0.5);
  kern.read_features(0, out);
  if (std::fabs(out[0] - direct_f(1.5, 2.5, 0.5, 3.0)) > 1e-12) ++bad;

  // 3) Quote updates TWICE before next trade (Rule 1: delta_lqb must use consumer's previous sampled value!)
  kern.on_quote(0, 4.0);
  kern.on_quote(0, 5.5);
  kern.on_trade(0, 1.6, 2.4, 0.6);
  kern.read_features(0, out);
  if (std::fabs(out[0] - direct_f(1.6, 2.4, 0.6, 5.5)) > 1e-11) ++bad;

  // 4) 100,000-event long-horizon drift check on key 1
  uint64_t rng = 0xabcdef1234567890ULL;
  auto nxt = [&]() -> double {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return ((rng * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
  };
  double cur_qb = 2.0;
  kern.on_quote(1, cur_qb);
  double max_abs = 0.0, max_rel = 0.0;
  for (int i = 0; i < 100000; ++i) {
    if (i % 5 == 0) {
      cur_qb = 1.0 + nxt() * 4.0;
      kern.on_quote(1, cur_qb);
    }
    double av = 1.0 + nxt() * 4.0;
    double bv = 1.0 + nxt() * 4.0;
    double cv = 1.0 + nxt() * 4.0;
    kern.on_trade(1, av, bv, cv);
    if (i % 100 == 0 || i == 99999) {
      kern.read_features(1, out);
      double ref = direct_f(av, bv, cv, cur_qb);
      double d = std::fabs(out[0] - ref);
      double r = d / std::fmax(std::fabs(ref), 1e-12);
      if (d > max_abs) max_abs = d;
      if (r > max_rel) max_rel = r;
    }
  }
  std::printf("{\\"bad\\": %d, \\"max_abs\\": %.17g, \\"max_rel\\": %.17g}\\n", bad, max_abs, max_rel);
  return (bad == 0 && max_rel < 1e-7) ? 0 : 1;
}
"""
        res = json.loads(_compile_and_run_cpp(code, harness))
        self.assertEqual(res["bad"], 0)
        self.assertLess(res["max_rel"], 1e-7)

        # Also run under Clang 21 + ASan/UBSan if available
        if HAS_CLANGPP:
            res_san = json.loads(
                _compile_and_run_cpp(
                    code,
                    harness,
                    compiler_bin="clang++",
                    extra_flags=("-fsanitize=address,undefined", "-fno-omit-frame-pointer"),
                )
            )
            self.assertEqual(res_san["bad"], 0)

    def test_static_mat_and_topological_output_cache_reuse(self) -> None:
        """Verify static mat_slot and LazyCached/Eager output reuse with topological refresh & zero stale reads."""
        g = Graph("MatAndReuseTest")
        q = g.event("quote", expected_freq=0.2)
        t = g.event("trade", expected_freq=0.8)
        bid, ask = q.field("bid"), q.field("ask")
        px = t.field("px")
        # Expensive shared intermediate on quote
        mid_ratio = (ask - bid) / (ask + bid + 1e-12)
        # Output 1: LazyCached on quote
        g.output("out_q_ratio", mid_ratio, policy=ReadPolicy.LAZY_CACHED, expected_read_freq=1.0)
        # Output 2: Deferred depending on out_q_ratio (should reuse refreshed cache slot!)
        g.output("out_q_scaled", mid_ratio * 100.0 + 1.0, policy=ReadPolicy.DEFERRED, expected_read_freq=1.0)
        # Output 3: Eager on trade
        t_base = (px * px + 2.0 * px) / (px + 1.0)
        g.output("out_t_base", t_base, policy=ReadPolicy.EAGER, expected_read_freq=1.0)
        # Output 4: LazyCached on trade reusing Eager out_t_base
        g.output("out_t_derived", t_base * 3.0 - 5.0, policy=ReadPolicy.LAZY_CACHED, expected_read_freq=1.0)
        ir = g.build()

        plan = plan_kernel(ir, enable_static_mat=True, enable_output_reuse=True)
        self.assertGreater(len(plan.output_reuse_map), 0)
        code = generate_cpp(plan).header_code

        harness = """
#include <cmath>
#include <cstdio>
#include "kernel.hpp"
int main() {
  MatAndReuseTest kern(2);
  double out[4];
  int bad = 0;
  // Consecutive updates before read, consecutive reads without update, interleaved keys
  kern.on_quote(0, 99.0, 101.0);
  kern.on_quote(0, 100.0, 102.0);
  kern.on_trade(0, 101.0);
  kern.read_features(0, out);
  double r_exp = (102.0 - 100.0) / (102.0 + 100.0 + 1e-12);
  double tb_exp = (101.0 * 101.0 + 2.0 * 101.0) / (101.0 + 1.0);
  if (std::fabs(out[0] - r_exp) > 1e-12) ++bad;
  if (std::fabs(out[1] - (r_exp * 100.0 + 1.0)) > 1e-12) ++bad;
  if (std::fabs(out[2] - tb_exp) > 1e-12) ++bad;
  if (std::fabs(out[3] - (tb_exp * 3.0 - 5.0)) > 1e-12) ++bad;
  // Consecutive read must match identically
  double out2[4];
  kern.read_features(0, out2);
  for (int i = 0; i < 4; ++i) if (out[i] != out2[i]) ++bad;
  // Key 1 untouched -> must still be NaN
  kern.read_features(1, out);
  for (int i = 0; i < 4; ++i) if (!std::isnan(out[i])) ++bad;
  std::printf("%d\\n", bad);
  return bad == 0 ? 0 : 1;
}
"""
        out = _compile_and_run_cpp(code, harness)
        self.assertEqual(int(out), 0)

    def test_shared_extrema_three_way_selection_and_missing_recovery(self) -> None:
        """Verify 3-way extrema selection (independent / shared_cursor / shared_search),
        internal-dependency evaluation frequency, exact sizeof static_assert, missing-value recovery,
        and exact match vs independent MonoDeque."""
        from compiler.incremental_plan import lazy_miss_rate

        # 0) Post-event read LazyCached miss-rate sanity
        self.assertAlmostEqual(lazy_miss_rate(0.8, 1.0), 0.8, places=12)
        self.assertAlmostEqual(lazy_miss_rate(0.2, 1.0), 0.2, places=12)
        self.assertAlmostEqual(lazy_miss_rate(0.2, 1.0 / 16.0), (1.0 / 16.0) * (1.0 - 0.8**16), places=12)
        self.assertAlmostEqual(lazy_miss_rate(0.3, 0.25), 0.25 * (1.0 - 0.7**4), places=12)

        # 1) M=3 Eager (even with low external read_freq) -> must choose independent, NEVER shared_search
        g_eag = Graph("ExtEager3W")
        t_e = g_eag.event("trade", expected_freq=1.0)
        w_e = g_eag.count_windows(t_e, [4, 11, 37])
        ex_e = w_e.extrema(t_e.field("px"))
        for win in (4, 11, 37):
            g_eag.output(f"mn_{win}", ex_e.min()[win], policy=ReadPolicy.EAGER, expected_read_freq=1.0 / 64.0)
        p_eag = plan_kernel(g_eag.build(), enable_shared_extrema=True)
        ext_states_eag = [s for s in p_eag.states if s.kind in ("mono_deque", "shared_mono_deque_cursor")]
        self.assertEqual(len(ext_states_eag), 3)
        self.assertTrue(all(dict(s.params).get("shared_mode") == "independent" for s in ext_states_eag))

        # 2) Internal stateful dependency (EMA consuming rolling_min) with low external read_freq r=64
        #    -> actual eval freq is u_trade, so must NEVER pick shared_search
        g_int = Graph("ExtInternalDep")
        t_i = g_int.event("trade", expected_freq=1.0)
        w_i = g_int.count_windows(t_i, [4, 11, 37])
        ex_i = w_i.extrema(t_i.field("px"))
        for win in (4, 11, 37):
            g_int.output(f"ema_mn_{win}", g_int.ema(ex_i.min()[win], alpha=0.2), policy=ReadPolicy.DEFERRED, expected_read_freq=1.0 / 64.0)
        p_int = plan_kernel(g_int.build(), enable_shared_extrema=True)
        ext_states_int = [s for s in p_int.states if s.kind in ("mono_deque", "shared_mono_deque_cursor")]
        self.assertTrue(all(dict(s.params).get("shared_mode") != "search" for s in ext_states_int))

        # 3) End-to-end C++ compile & run for BOTH SharedCursor (M=5, r=1) and SharedSearch (M=3, r=16)
        cases = (
            ("cursor", (3, 7, 13, 23, 37), 1.0, "shared_mono_deque_cursor"),
            ("search", (4, 11, 37), 1.0 / 16.0, "mono_deque"),
        )
        for tag, wins, rf_hint, expected_kind in cases:
            g = Graph(f"SharedExt_{tag}")
            q = g.event("quote", expected_freq=0.5)
            t = g.event("trade", expected_freq=0.5)
            m = q.field("m")
            px = t.field("px")
            lm = g.latest(m)
            w = g.count_windows(t, list(wins))
            ext = w.extrema(px - lm)
            for win in wins:
                g.output(f"mn_{win}", ext.min()[win], policy=ReadPolicy.AUTO, expected_read_freq=rf_hint)
                g.output(f"mx_{win}", ext.max()[win], policy=ReadPolicy.AUTO, expected_read_freq=rf_hint)
            ir = g.build()

            p_ind = plan_kernel(ir, enable_shared_extrema=False)
            p_shr = plan_kernel(ir, enable_shared_extrema=True)
            self.assertEqual(sum(1 for s in p_shr.states if s.kind == expected_kind), 2)
            sz_ind = exact_plan_state_bytes(p_ind).per_key_bytes
            sz_shr = exact_plan_state_bytes(p_shr).per_key_bytes
            self.assertLess(sz_shr, sz_ind)

            n_out = 2 * len(wins)
            code_ind = generate_cpp(p_ind).header_code
            code_shr = generate_cpp(p_shr).header_code.replace(f"class {p_shr.name}", f"class {p_shr.name}_Shr").replace(
                f"explicit {p_shr.name}(", f"explicit {p_shr.name}_Shr("
            )
            combined = code_ind + "\n" + code_shr.replace("#pragma once", "").replace('#include "runtime/ik_primitives.hpp"', "")
            harness = f"""
#include <cmath>
#include <cstdio>
#include "kernel.hpp"
int main() {{
  static_assert({p_shr.name}::per_key_state_bytes() == {sz_ind}, "ind sizeof mismatch");
  static_assert({p_shr.name}_Shr::per_key_state_bytes() == {sz_shr}, "shr sizeof mismatch");
  {p_shr.name} ki(2);
  {p_shr.name}_Shr ks(2);
  double oi[{n_out}], os[{n_out}]; int bad = 0;
  // Pre-quote trades -> missing NaN -> quote arrives -> recovery across all windows!
  ki.on_trade(0, 10.0); ks.on_trade(0, 10.0);
  ki.on_trade(0, 11.0); ks.on_trade(0, 11.0);
  ki.on_quote(0, 9.5);  ks.on_quote(0, 9.5);
  for (int i = 0; i < 120; ++i) {{
    if (i % 7 == 0) {{ ki.on_quote(0, 9.0 + (i % 5) * 0.25); ks.on_quote(0, 9.0 + (i % 5) * 0.25); }}
    double v = 10.0 + ((i * 17) % 13) * 0.5;
    ki.on_trade(0, v); ks.on_trade(0, v);
    ki.read_features(0, oi); ks.read_features(0, os);
    for (int j = 0; j < {n_out}; ++j) {{
      if (std::isnan(oi[j]) != std::isnan(os[j])) ++bad;
      else if (!std::isnan(oi[j]) && oi[j] != os[j]) ++bad;
    }}
  }}
  std::printf("%d\\n", bad);
  return bad == 0 ? 0 : 1;
}}
"""
            res_str = _compile_and_run_cpp(combined, harness)
            self.assertEqual(int(res_str), 0)
            if HAS_CLANGPP:
                res_san = _compile_and_run_cpp(
                    combined, harness, compiler_bin="clang++",
                    extra_flags=("-fsanitize=address,undefined", "-fno-omit-frame-pointer"),
                )
                self.assertEqual(int(res_san), 0)


if __name__ == "__main__":
    unittest.main()
