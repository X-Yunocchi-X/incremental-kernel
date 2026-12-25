"""Tests for formal Egglog backend, global MILP extractor (HiGHS), and Planner selector.

Works in BOTH environments:
- Zero-dependency environment (e.g., stdlib-only Windows Python): runs default path
  and missing-dependency fallback tests cleanly; skips Egglog/SciPy-requiring tests.
- Full environment (WSL2 venv with egglog==14.0.0 + scipy): runs full suite including
  B1/D1/D3b global-sharing tests, exhaustive oracle verification, W_COMP, EMA,
  multi-event async sampling, counter-examples, timeout fallback, and native g++ E2E.
"""
from __future__ import annotations

import importlib.util
import json
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler import (
    CostWeights,
    DType,
    Graph,
    LayoutPolicy,
    ReadPolicy,
    SemanticOptConfig,
    generate_cpp,
    optimize_ir,
    optimize_semantic,
    plan_kernel,
)
from compiler.egglog_backend import (
    _serialized_node_cost_fn,
    build_saturated_serialized_egraph,
)
from compiler.global_extractor import (
    exhaustive_extract_optimal,
    solve_global_milp,
)
from compiler.ir import IRGraph

HAS_EGGLOG = importlib.util.find_spec("egglog") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None
HAS_GPP = shutil.which("g++") is not None


def _build_w_comp(algebraic_opt: bool = False) -> IRGraph:
    g = Graph("WCompKernel", layout=LayoutPolicy.AOS, algebraic_opt=algebraic_opt)
    quote = g.event("quote", expected_freq=0.7891)
    trade = g.event("trade", expected_freq=0.2109)

    bid_px = quote.field("bid_px")
    bid_qty = quote.field("bid_qty")
    ask_px = quote.field("ask_px")
    ask_qty = quote.field("ask_qty")

    px = trade.field("px")
    qty = trade.field("qty")
    side = trade.field("side", DType.INT8)

    eps = 1e-12
    mid = 0.5 * (bid_px + ask_px)
    spread = ask_px - bid_px
    obi_l1 = (bid_qty - ask_qty) / (bid_qty + ask_qty + eps)
    ema_mid_20 = g.ema(mid, alpha=2.0 / 21.0)

    g.output("mid", mid, policy=ReadPolicy.DEFERRED)
    g.output("spread", spread, policy=ReadPolicy.DEFERRED)
    g.output("obi_l1", obi_l1, policy=ReadPolicy.DEFERRED)
    g.output("ema_mid_20", ema_mid_20, policy=ReadPolicy.DEFERRED)

    latest_mid = g.latest(mid)
    mid_dev = (px - latest_mid) / (latest_mid + eps)

    w = g.count_windows(trade, [10, 50, 200])
    vwap = w.sum(px * qty) / (w.sum(qty) + eps)
    mom = w.moments(px)
    ext = w.extrema(px)
    mean_px, std_px = mom.mean(), mom.stddev()
    min_px, max_px = ext.min(), ext.max()
    net_flow = w.sum(side * qty)
    mean_mid_dev = w.mean(mid_dev)

    for win in (10, 50, 200):
        g.output(f"vwap_{win}", vwap[win], policy=ReadPolicy.LAZY_CACHED)
        g.output(f"mean_px_{win}", mean_px[win], policy=ReadPolicy.LAZY_CACHED)
        g.output(f"std_px_{win}", std_px[win], policy=ReadPolicy.LAZY_CACHED)
        g.output(f"min_px_{win}", min_px[win], policy=ReadPolicy.LAZY_CACHED)
        g.output(f"max_px_{win}", max_px[win], policy=ReadPolicy.LAZY_CACHED)
        g.output(f"net_flow_{win}", net_flow[win], policy=ReadPolicy.LAZY_CACHED)
        g.output(f"mean_mid_dev_{win}", mean_mid_dev[win], policy=ReadPolicy.LAZY_CACHED)

    return g.build()


def _verify_cpp_equiv(
    ir_a: IRGraph,
    ir_b: IRGraph,
    events_seq: list,
    num_keys: int = 2,
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> dict:
    plan_a = plan_kernel(optimize_ir(ir_a).ir)
    plan_b = plan_kernel(ir_b)
    code_a = generate_cpp(plan_a).header_code
    code_b = generate_cpp(plan_b).header_code
    cls_a = ir_a.name
    cls_b = ir_b.name + "_Opt"
    code_b = code_b.replace(f"class {cls_a}", f"class {cls_b}").replace(
        f"explicit {cls_a}(", f"explicit {cls_b}("
    )
    n_out = len(ir_a.outputs)
    ev_map = {ev.name: ev for ev in ir_a.events}

    lines = [
        "#include <cmath>",
        "#include <cstdint>",
        "#include <cstdio>",
        '#include "ka.hpp"',
        '#include "kb.hpp"',
        "int main() {",
        f"  {cls_a} ka({num_keys});",
        f"  {cls_b} kb({num_keys});",
        f"  double oa[{n_out}], ob[{n_out}];",
        "  double max_abs = 0.0; int64_t pts = 0, bad = 0, nan_bad = 0;",
    ]
    for ev_name, key, vals in events_seq:
        ev_decl = ev_map[ev_name]
        args = [f"{key}u"] + [
            f"static_cast<int8_t>({int(v)})" if f.dtype == DType.INT8 else f"{float(v):.17g}"
            for f, v in zip(ev_decl.fields, vals)
        ]
        lines.append(f"  ka.on_{ev_name}({', '.join(args)});")
        lines.append(f"  kb.on_{ev_name}({', '.join(args)});")
        lines.append(f"  ka.read_features({key}u, oa); kb.read_features({key}u, ob);")
        lines.append(f"  for (int i = 0; i < {n_out}; ++i) {{ ++pts;")
        lines.append("    bool na = std::isnan(oa[i]), nb = std::isnan(ob[i]);")
        lines.append("    if (na != nb) { ++nan_bad; continue; }")
        lines.append("    if (na && nb) continue;")
        lines.append("    double d = std::fabs(oa[i] - ob[i]);")
        lines.append("    if (d > max_abs) max_abs = d;")
        lines.append(f"    if (d > {atol:.17g} + {rtol:.17g} * std::fabs(oa[i])) ++bad;")
        lines.append("  }")
    lines.append(
        '  std::printf("{\\"pts\\": %lld, \\"bad\\": %lld, \\"nan_bad\\": %lld, \\"max_abs\\": %.17g}\\n", '
        "(long long)pts, (long long)bad, (long long)nan_bad, max_abs);"
    )
    lines.append("  return (bad == 0 && nan_bad == 0) ? 0 : 1;")
    lines.append("}")

    with tempfile.TemporaryDirectory(prefix="ik_sem_test_") as tmp:
        tp = Path(tmp)
        (tp / "ka.hpp").write_text(code_a, encoding="utf-8")
        (tp / "kb.hpp").write_text(code_b, encoding="utf-8")
        (tp / "main.cpp").write_text("\n".join(lines), encoding="utf-8")
        exe = tp / "test_bin"
        comp = subprocess.run(
            ["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{ROOT}", str(tp / "main.cpp"), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        assert comp.returncode == 0, f"g++ failed:\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        res = json.loads(run.stdout.strip())
        assert run.returncode == 0, f"C++ mismatch: {res}"
        return res


class TestDefaultAndFallback(unittest.TestCase):
    """Tests that must pass even in zero-dependency stdlib-only environments."""

    def test_default_mode_zero_dependency(self) -> None:
        g = Graph("DefaultZeroDep", algebraic_opt=True)
        ev = g.event("ev")
        a, b, c = ev.field("a"), ev.field("b"), ev.field("c")
        g.output("y", a * b + a * c)
        ir = g.build()
        res = optimize_semantic(ir, SemanticOptConfig(mode="default"))
        self.assertEqual(res.selected_name, "default")
        self.assertFalse(res.fallback_triggered)
        self.assertIsNotNone(res.plan)

    def test_missing_egglog_falls_back_cleanly(self) -> None:
        g = Graph("FallbackNoEgglog", algebraic_opt=True)
        ev = g.event("ev")
        a, b = ev.field("a"), ev.field("b")
        g.output("y", a + b)
        ir = g.build()
        with mock.patch("compiler.egglog_backend._get_egglog_dsl", side_effect=ImportError("no egglog")):
            res = optimize_semantic(ir, SemanticOptConfig(mode="auto_compare"))
        self.assertEqual(res.selected_name, "default")
        self.assertTrue(res.fallback_triggered)
        self.assertTrue(any("egglog" in n.lower() for n in res.notes))


@unittest.skipUnless(HAS_EGGLOG and HAS_SCIPY, "Requires optional egglog and scipy packages")
class TestGlobalMilpAndEgglogBackend(unittest.TestCase):
    def test_b1_classic_global_sharing_beats_greedy(self) -> None:
        """f1=a*b, f2=a*c, f3=a*b+a*c: greedy-dag picks 3 muls (cost 58), global MILP picks 2 muls (cost 43)."""
        for names in (("a", "b", "c"), ("u0", "u1", "u2")):
            g = Graph(f"B1_{names[0]}", algebraic_opt=True)
            ev = g.event("ev")
            x, y, z = ev.field(names[0]), ev.field(names[1]), ev.field(names[2])
            g.output("f1", x * y)
            g.output("f2", x * z)
            g.output("f3", x * y + x * z)
            ir = g.build()

            w = CostWeights(const=1, field=1, add=10, mul=15)
            cfg = SemanticOptConfig(mode="auto_compare", max_iters=5, weights=w)
            res = optimize_semantic(ir, cfg)

            greedy = res.candidates["egglog_greedy"]
            glob = res.candidates["egglog_global"]
            self.assertTrue(greedy.success)
            self.assertTrue(glob.success)
            self.assertEqual(greedy.logical_cost, 58.0)
            self.assertEqual(glob.logical_cost, 43.0)
            self.assertLess(glob.logical_cost, greedy.logical_cost)
            self.assertEqual(glob.live_arith_ops, 3)  # 2 mul + 1 add
            self.assertEqual(greedy.live_arith_ops, 4)  # 3 mul + 1 add
            self.assertIn(res.selected_name, ("default", "egglog_global"))

    def test_exhaustive_oracle_matches_milp_on_small_graphs(self) -> None:
        """Verify MILP global optimum exactly equals brute-force exhaustive DAG optimum."""
        w = CostWeights(const=1, field=1, add=10, sub=10, mul=15, div=40)
        cfg = SemanticOptConfig(mode="egglog_global", max_iters=4, weights=w)

        # Graph 1: B1
        g1 = Graph("Exh_B1", algebraic_opt=True)
        ev = g1.event("ev")
        a, b, c = ev.field("a"), ev.field("b"), ev.field("c")
        g1.output("f1", a * b)
        g1.output("f2", a * c)
        g1.output("f3", a * b + a * c)

        # Graph 2: mid / spread derivation
        g2 = Graph("Exh_MidSpread", algebraic_opt=True)
        q = g2.event("q")
        bid, ask = q.field("bid"), q.field("ask")
        mid = (bid + ask) / 2.0
        spread = ask - bid
        g2.output("mid", mid)
        g2.output("spread", spread)
        g2.output("am", ask - mid)
        g2.output("mb", mid - bid)

        # Graph 3: 4-output mixed sharing + independent factoring
        g3 = Graph("Exh_Mixed4", algebraic_opt=True)
        ev3 = g3.event("ev")
        p, qf, r, s = ev3.field("p"), ev3.field("q"), ev3.field("r"), ev3.field("s")
        g3.output("o1", p * qf)
        g3.output("o2", p * r)
        g3.output("o3", p * qf + p * r)
        g3.output("o4", s * qf + s * r)

        for g in (g1, g2, g3):
            ir = g.build()
            ser, roots, _, _ = build_saturated_serialized_egraph(ir, cfg)
            cost_fn = _serialized_node_cost_fn(w, {})
            milp_res = solve_global_milp(ser, roots, cost_fn, time_limit_s=5.0)
            exh_cost, _ = exhaustive_extract_optimal(ser, roots, cost_fn)
            self.assertTrue(milp_res.success, f"MILP failed on {ir.name}: {milp_res.status_msg}")
            self.assertAlmostEqual(milp_res.objective_cost, exh_cost, places=6, msg=f"Mismatch on {ir.name}")

    def test_stateful_global_sharing_d1_and_d3b(self) -> None:
        """Global MILP resolves sibling sharing on stateful ops where greedy-dag failed (D1 & D3b)."""
        # D1: sum(px) + mean(px) -> global MILP reuses RollingSum / W instead of extra RollingMean!
        g1 = Graph("D1_Global", algebraic_opt=True)
        ev = g1.event("trade")
        px = ev.field("px")
        wf = g1.count_windows(ev, [10, 50])
        g1.output("s10", wf.sum(px)[10])
        g1.output("m10", wf.mean(px)[10])
        g1.output("s50", wf.sum(px)[50])
        g1.output("m50", wf.mean(px)[50])
        ir1 = g1.build()

        cfg1 = SemanticOptConfig(
            mode="auto_compare", max_iters=4, enable_stateful_rules=True, enable_sum_mean_rules=True
        )
        res1 = optimize_semantic(ir1, cfg1)
        self.assertTrue(res1.candidates["egglog_global"].success)
        # Logical level: global MILP eliminates RollingMean in favor of shared RollingSum / W
        self.assertLess(
            res1.candidates["egglog_global"].logical_cost,
            res1.candidates["egglog_greedy"].logical_cost,
        )
        # Physical level: existing Planner already maps sum+mean to shared RollingSum (4 states each)
        self.assertEqual(
            res1.candidates["egglog_global"].planner_num_states,
            res1.candidates["egglog_greedy"].planner_num_states,
        )

        # D3b: sum(x), sum(y), sum(2*x + 3*y) -> global MILP reuses sum(x) & sum(y), saving 1 RollingSum + 1 RingBuffer!
        g2 = Graph("D3b_Global", algebraic_opt=True)
        ev2 = g2.event("trade")
        x, y = ev2.field("x"), ev2.field("y")
        wf2 = g2.count_windows(ev2, [30])
        g2.output("sx", wf2.sum(x)[30])
        g2.output("sy", wf2.sum(y)[30])
        g2.output("sxy", wf2.sum(2.0 * x + 3.0 * y)[30])
        ir2 = g2.build()

        cfg2 = SemanticOptConfig(mode="auto_compare", max_iters=5, enable_stateful_rules=True)
        res2 = optimize_semantic(ir2, cfg2)
        self.assertTrue(res2.candidates["egglog_global"].success)
        self.assertLess(
            res2.candidates["egglog_global"].planner_state_bytes_est,
            res2.candidates["egglog_greedy"].planner_state_bytes_est,
        )
        self.assertEqual(res2.selected_name, "egglog_global")

    def test_timeout_and_missing_scipy_fallback(self) -> None:
        ir = _build_w_comp(algebraic_opt=True)
        # Immediate timeout must cleanly fall back to default
        res_to = optimize_semantic(ir, SemanticOptConfig(mode="egglog_global", time_limit_s=1e-7))
        self.assertEqual(res_to.selected_name, "default")
        self.assertTrue(res_to.fallback_triggered)

        # Missing scipy falls back to default in egglog_global mode
        with mock.patch.dict(sys.modules, {"scipy": None, "scipy.optimize": None}):
            res_ns = optimize_semantic(ir, SemanticOptConfig(mode="egglog_global", max_iters=2))
        self.assertEqual(res_ns.selected_name, "default")
        self.assertTrue(res_ns.fallback_triggered)

    def test_counter_examples_preserved(self) -> None:
        # Normal mode must NOT factor a*b + a*c
        g1 = Graph("CE_Normal", algebraic_opt=False)
        ev = g1.event("ev")
        a, b, c = ev.field("a"), ev.field("b"), ev.field("c")
        g1.output("y", a * b + a * c)
        res1 = optimize_semantic(g1.build(), SemanticOptConfig(mode="egglog_global", max_iters=4))
        self.assertEqual(res1.candidates["egglog_global"].live_arith_ops, 3)

        # +0.0 vs -0.0 distinct
        g2 = Graph("CE_SignedZero", algebraic_opt=False)
        ev2 = g2.event("ev")
        x = ev2.field("x")
        g2.output("pz", x + 0.0)
        g2.output("nz", x + (-0.0))
        res2 = optimize_semantic(g2.build(), SemanticOptConfig(mode="egglog_global", max_iters=3))
        omap = res2.ir.output_map()
        self.assertNotEqual(omap["pz"].node_id, omap["nz"].node_id)

        # EMA: same alpha merges (saves 1 EMA state); different alpha & cross-event blocked
        g3a = Graph("CE_EmaMerge", algebraic_opt=True)
        qa_ev = g3a.event("quote")
        f1, f2 = qa_ev.field("f1"), qa_ev.field("f2")
        g3a.output("same_a", g3a.ema(f1, 0.1) - g3a.ema(f2, 0.1))
        res3a = optimize_semantic(g3a.build(), SemanticOptConfig(mode="auto_compare", max_iters=5, enable_stateful_rules=True))
        self.assertEqual(res3a.selected_name, "egglog_global")
        self.assertLess(
            res3a.candidates["egglog_global"].planner_num_states,
            res3a.candidates["default"].planner_num_states,
        )

        g3b = Graph("CE_EmaGuards", algebraic_opt=True)
        q = g3b.event("quote")
        t = g3b.event("trade")
        qb, qa = q.field("bid"), q.field("ask")
        tp = t.field("px")
        g3b.output("diff_a", g3b.ema(qa, 0.1) - g3b.ema(qb, 0.2))
        g3b.output("cross", g3b.ema(tp, 0.1) + g3b.latest(g3b.ema(qa, 0.1)))
        res3b = optimize_semantic(g3b.build(), SemanticOptConfig(mode="egglog_global", max_iters=5, enable_stateful_rules=True))
        self.assertTrue(res3b.candidates["egglog_global"].success)
        ema_nodes = [n for n in res3b.ir.nodes if n.op == "ema"]
        latest_nodes = [n for n in res3b.ir.nodes if n.op == "latest_ref"]
        self.assertEqual(len(ema_nodes), 3)
        self.assertEqual(len(latest_nodes), 1)

    @unittest.skipUnless(HAS_GPP, "Requires g++ for native C++17 E2E verification")
    def test_w_comp_and_async_cpp_e2e_verification(self) -> None:
        rng = random.Random(2026)
        seq = [
            ("trade", 0, (150.1, 10.0, 1)),
            ("trade", 0, (150.2, 20.0, -1)),
            ("trade", 1, (149.9, 15.0, 1)),
            ("trade", 1, (150.0, 25.0, -1)),
        ]
        for i in range(400):
            k = i % 2
            if rng.random() < 0.75:
                bp = 150.0 + rng.uniform(-2.0, 2.0)
                seq.append(("quote", k, (bp, rng.uniform(10, 500), bp + rng.uniform(0.01, 0.2), rng.uniform(10, 500))))
            else:
                seq.append(("trade", k, (150.0 + rng.uniform(-2.0, 2.0), rng.uniform(1, 100), 1 if rng.random() < 0.5 else -1)))

        for alg in (False, True):
            ir = _build_w_comp(algebraic_opt=alg)
            res = optimize_semantic(ir, SemanticOptConfig(mode="auto_compare", max_iters=4))
            self.assertTrue(res.candidates["egglog_global"].success)
            self.assertEqual(res.candidates["egglog_global"].planner_num_states, 40)
            cpp_res = _verify_cpp_equiv(ir, res.candidates["egglog_global"].ir, seq)
            self.assertEqual(cpp_res["bad"], 0)
            self.assertEqual(cpp_res["nan_bad"], 0)
            self.assertEqual(cpp_res["max_abs"], 0.0)


if __name__ == "__main__":
    unittest.main()
