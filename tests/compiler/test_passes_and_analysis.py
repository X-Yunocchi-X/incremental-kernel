"""Standard-library unittest suite for Step 6.2:
DCE, semantic-safe CSE, optional algebraic optimization, and event dependency analysis.

Zero external dependencies. Run with:
    python -m unittest discover -s tests/compiler -v
"""
from __future__ import annotations

import json
import math
import unittest

from compiler import (
    DType,
    Graph,
    LayoutPolicy,
    ReadPolicy,
    SemanticError,
    analyze_event_dependencies,
    cse_pass,
    dce_pass,
    optimize_ir,
    verify_ir,
)
from tests.compiler.test_frontend_ir import build_w_comp_graph


def build_redundant_benchmark_graph(algebraic_opt: bool) -> Graph:
    """Reasonable graph with dead nodes, duplicate stats, and algebraically equivalent expressions."""
    g = Graph("RedundantMultiEventKernel", layout=LayoutPolicy.AOS, algebraic_opt=algebraic_opt)
    q = g.event("quote", expected_freq=0.75)
    t = g.event("trade", expected_freq=0.25)

    bid = q.field("bid")
    ask = q.field("ask")
    bq = q.field("bq")
    aq = q.field("aq")
    unused_q = q.field("unused_q")  # Unused declared input (must remain in Schema, not live)

    px = t.field("px")
    qty = t.field("qty")
    fee = t.field("fee")

    # Dead arithmetic & dead rolling stats (never referenced by outputs)
    _dead_arith = (unused_q + bid) * 3.0 - ask
    w_t = g.count_windows(t, [10, 50])
    _dead_roll = w_t.stddev(px * 2.0)

    # Duplicate commutative quote mid (two different expressions for same mid)
    mid_a = 0.5 * (bid + ask)
    mid_b = (ask + bid) * 0.5
    g.output("mid_out", mid_a, policy=ReadPolicy.EAGER)

    # Passive latest_ref over mid_b (after CSE mid_b merges into mid_a -> latest_ref must remap!)
    lm = g.latest(mid_b)
    dev1 = px - lm
    dev2 = px - g.latest(mid_a)

    # Duplicate rolling means on equivalent dev1/dev2
    m_dev1 = w_t.mean(dev1)
    m_dev2 = w_t.mean(dev2)
    g.output("dev_mean_10", m_dev1[10], policy=ReadPolicy.LAZY_CACHED)
    g.output("dev_mean_10_alias", m_dev2[10], policy=ReadPolicy.DEFERRED)
    g.output("dev_mean_50", m_dev1[50], policy=ReadPolicy.LAZY_CACHED)

    # Associative equivalent sums: ((px + qty) + fee) vs (fee + (px + qty)) vs (px + (qty + fee))
    s1 = (px + qty) + fee
    s2 = fee + (px + qty)
    s3 = px + (qty + fee)
    g.output("assoc_s1", s1)
    g.output("assoc_s2", s2)
    g.output("assoc_s3", s3)

    # Common factor: px * qty + px * fee  ->  px * (qty + fee) when algebraic_opt=True
    cf = px * qty + px * fee
    g.output("common_factor_out", cf)

    # Spread + OBI (pure deferrable quote outputs)
    g.output("spread", ask - bid)
    g.output("obi", (bq - aq) / (bq + aq + 1e-12))
    return g


class TestPassesAndAnalysis(unittest.TestCase):
    def test_dce_removes_dead_compute_preserves_schema_and_passive_sources(self) -> None:
        g = Graph("DceKernel")
        q = g.event("quote")
        t = g.event("trade")
        bid = q.field("bid")
        ask = q.field("ask")
        unused = q.field("unused_field")
        px = t.field("px")

        # Dead arithmetic and dead rolling window
        _dead1 = (unused + 1.0) * 5.0
        wt = g.count_windows(t, [10])
        _dead_stat = wt.mean(px * 2.0)

        # Live passive source (mid is NOT a direct output, only consumed via latest_ref!)
        mid = 0.5 * (bid + ask)
        dev = px - g.latest(mid)
        res = wt.mean(dev)[10]
        g.output("dev_mean", res, policy=ReadPolicy.LAZY_CACHED)

        ir = g.build()
        snap_before = ir.to_json()
        opt = optimize_ir(ir)

        # Original IR untouched
        self.assertEqual(ir.to_json(), snap_before)
        # Dead nodes eliminated
        self.assertGreater(opt.stats.dce_eliminated, 0)
        # All 3 quote fields preserved in EventDecl (no dangling FieldDecl.node_id)
        q_decl = [e for e in opt.ir.events if e.name == "quote"][0]
        self.assertEqual([f.name for f in q_decl.fields], ["bid", "ask", "unused_field"])
        nmap = opt.ir.node_map()
        for f in q_decl.fields:
            self.assertIn(f.node_id, nmap)
            self.assertEqual(nmap[f.node_id].op, "field")

        # Dependency analysis clearly distinguishes declared_fields vs live_fields
        dep = analyze_event_dependencies(opt.ir)
        unused_id = [f.node_id for f in q_decl.fields if f.name == "unused_field"][0]
        self.assertIn(unused_id, dep.events["quote"].declared_field_nodes)
        self.assertNotIn(unused_id, dep.events["quote"].live_field_nodes)

        # Passive source `mid` MUST NOT be eliminated by DCE
        self.assertEqual(len(dep.passive_sources), 1)
        self.assertEqual(dep.passive_sources[0].source_event, "quote")
        self.assertEqual(opt.ir.outputs[0].policy, ReadPolicy.LAZY_CACHED)

    def test_recursive_cse_commutativity_and_sub_div_order(self) -> None:
        g = Graph("CseKernel")
        e = g.event("ev")
        a = e.field("a")
        b = e.field("b")

        # Multi-level commutative equivalent expressions
        e1 = (a + b) * (b + a)
        e2 = (b + a) * (a + b)
        g.output("o1", e1, policy=ReadPolicy.EAGER)
        g.output("o2", e2, policy=ReadPolicy.DEFERRED)

        # Non-commutative sub & div MUST NOT merge reversed operands
        g.output("sub_ab", a - b)
        g.output("sub_ba", b - a)
        g.output("div_ab", a / b)
        g.output("div_ba", b / a)

        opt = optimize_ir(g.build())
        omap = opt.ir.output_map()
        # o1 and o2 merge to the exact same node while keeping distinct policies!
        self.assertEqual(omap["o1"].node_id, omap["o2"].node_id)
        self.assertEqual(omap["o1"].policy, ReadPolicy.EAGER)
        self.assertEqual(omap["o2"].policy, ReadPolicy.DEFERRED)
        # sub & div preserve operand order
        self.assertNotEqual(omap["sub_ab"].node_id, omap["sub_ba"].node_id)
        self.assertNotEqual(omap["div_ab"].node_id, omap["div_ba"].node_id)

    def test_positive_zero_and_negative_zero_distinct(self) -> None:
        g = Graph("SignedZeroKernel")
        e = g.event("ev")
        x = e.field("x")
        zp = g.const(0.0)
        zn = g.const(-0.0)
        g.output("add_pos0", x + zp)
        g.output("add_neg0", x + zn)

        opt = optimize_ir(g.build())
        omap = opt.ir.output_map()
        self.assertNotEqual(omap["add_pos0"].node_id, omap["add_neg0"].node_id)

    def test_latest_ref_source_node_remapping_integrity(self) -> None:
        g = Graph("LatestRemapKernel")
        q = g.event("quote")
        t = g.event("trade")
        bid = q.field("bid")
        ask = q.field("ask")
        px = t.field("px")

        mid1 = 0.5 * (bid + ask)
        mid2 = (ask + bid) * 0.5  # Will be CSE-merged into mid1
        g.output("mid", mid1)
        g.output("dev", px - g.latest(mid2))

        opt = optimize_ir(g.build())
        verify_ir(opt.ir)
        nmap = opt.ir.node_map()
        omap = opt.ir.output_map()
        latest_nodes = [n for n in opt.ir.nodes if n.op == "latest_ref"]
        self.assertEqual(len(latest_nodes), 1)
        ln = latest_nodes[0]
        self.assertEqual(ln.inputs[0].node_id, omap["mid"].node_id)
        self.assertEqual(ln.params_dict()["source_node"], omap["mid"].node_id)

    def test_cse_counterexamples_prevent_unsafe_merge(self) -> None:
        """Different events, windows, fields, sampling timings, and missing semantics must NEVER merge."""
        g = Graph("CounterExamples")
        e1 = g.event("e1")
        e2 = g.event("e2")
        f_src = g.event("src")

        x1 = e1.field("x")
        y1 = e1.field("y")
        x2 = e2.field("x")
        r = f_src.field("rate")

        w1 = g.count_windows(e1, [10, 20])
        g.output("sum_x1_10", w1.sum(x1)[10])
        g.output("sum_x1_20", w1.sum(x1)[20])
        g.output("sum_y1_10", w1.sum(y1)[10])
        g.output("e1_add", x1 + 1.0)
        g.output("e2_add", x2 + 1.0)
        # Same passive source sampled on two different events
        g.output("samp_e1", g.sample_on(e1, g.passive(r)))
        g.output("samp_e2", g.sample_on(e2, g.passive(r)))

        opt = optimize_ir(g.build())
        omap = opt.ir.output_map()
        ids = [omap[k].node_id for k in omap]
        # Every single one of these 7 outputs must remain distinct!
        self.assertEqual(len(set(ids)), 7)

    def test_normal_mode_forbids_assoc_and_factoring_while_algebraic_opt_enables_them(self) -> None:
        # Normal mode (algebraic_opt=False)
        ir_norm = build_redundant_benchmark_graph(algebraic_opt=False).build()
        self.assertFalse(ir_norm.algebraic_opt)
        res_norm = optimize_ir(ir_norm)
        omap_n = res_norm.ir.output_map()
        self.assertEqual(res_norm.stats.assoc_rewrites, 0)
        self.assertEqual(res_norm.stats.factor_rewrites, 0)
        # (px+qty)+fee and px+(qty+fee) MUST NOT merge in normal mode
        self.assertNotEqual(omap_n["assoc_s1"].node_id, omap_n["assoc_s3"].node_id)

        # Algebraic mode (algebraic_opt=True)
        ir_alg = build_redundant_benchmark_graph(algebraic_opt=True).build()
        self.assertTrue(ir_alg.algebraic_opt)
        res_alg = optimize_ir(ir_alg)
        omap_a = res_alg.ir.output_map()
        self.assertGreater(res_alg.stats.assoc_rewrites, 0)
        self.assertGreater(res_alg.stats.factor_rewrites, 0)
        # All 3 associative sums merge to the exact same node!
        self.assertEqual(omap_a["assoc_s1"].node_id, omap_a["assoc_s2"].node_id)
        self.assertEqual(omap_a["assoc_s1"].node_id, omap_a["assoc_s3"].node_id)
        # Fewer arithmetic nodes than normal mode
        self.assertLess(res_alg.stats.final_arith_nodes, res_norm.stats.final_arith_nodes)

        # Idempotence / stability under repeated optimization
        res_alg_2 = optimize_ir(res_alg.ir)
        self.assertEqual(res_alg.ir.to_json(), res_alg_2.ir.to_json())
        self.assertEqual(res_alg_2.stats.assoc_rewrites, 0)
        self.assertEqual(res_alg_2.stats.factor_rewrites, 0)

    def test_common_factor_respects_existing_shared_subexpressions(self) -> None:
        """If both a*b and a*c are already needed by other outputs, factoring MUST NOT increase total arith ops."""
        g = Graph("NoHarmFactor", algebraic_opt=True)
        e = g.event("ev")
        a = e.field("a")
        b = e.field("b")
        c = e.field("c")
        ab = a * b
        ac = a * c
        g.output("out_ab", ab)
        g.output("out_ac", ac)
        g.output("out_sum", ab + ac)

        res = optimize_ir(g.build())
        # Factoring ab+ac into a*(b+c) would increase arith nodes from 3 (ab, ac, add) to 4!
        self.assertEqual(res.stats.factor_rewrites, 0)
        self.assertEqual(res.stats.final_arith_nodes, 3)

    def test_event_dependency_analysis_quote_mid_trade_window_and_snapshot_safety(self) -> None:
        """Verify:
        1) mid=(bid+ask)*0.5; dev=px-latest(mid); res=w.mean(dev)[200]:
           Quote maintains mid, does NOT trigger Trade window, does NOT invalidate res.
        2) Direct output of passive-dependent `dev` MUST be in must_eager_on_event['trade']
           (cannot be deferred to Read because Quote may overwrite latest(mid) before Read!).
        """
        g = Graph("DepSpecKernel")
        q = g.event("quote")
        t = g.event("trade")
        bid = q.field("bid")
        ask = q.field("ask")
        px = t.field("px")

        mid = (bid + ask) * 0.5
        spread = ask - bid
        dev = px - g.latest(mid)
        w = g.count_windows(t, [200])
        res = w.mean(dev)[200]

        g.output("spread", spread)
        g.output("dev_direct", dev)
        g.output("result", res)

        opt = optimize_ir(g.build())
        dep = analyze_event_dependencies(opt.ir)
        omap = opt.ir.output_map()

        # True invalidation events: `result` and `dev_direct` invalidated ONLY by "trade", NEVER "quote"!
        self.assertEqual(dep.output_invalidation_events["result"], ("trade",))
        self.assertEqual(dep.output_invalidation_events["dev_direct"], ("trade",))
        self.assertEqual(dep.output_invalidation_events["spread"], ("quote",))

        # Quote MUST maintain `mid` eagerly as a passive source
        self.assertEqual(len(dep.passive_sources), 1)
        mid_id = dep.passive_sources[0].source_node_id
        self.assertIn(mid_id, dep.must_eager_on_event["quote"])

        # `dev_direct` depends on latest(mid) snapshot -> MUST be eager on trade, NOT deferrable!
        dev_id = omap["dev_direct"].node_id
        self.assertIn(dev_id, dep.must_eager_on_event["trade"])
        self.assertNotIn(dev_id, dep.deferrable_to_read)

        # `spread` is pure stateless without passive deps -> safe to defer to Read
        self.assertIn(omap["spread"].node_id, dep.deferrable_to_read)

        # Deterministic JSON/text export
        self.assertEqual(dep.to_json(), analyze_event_dependencies(opt.ir).to_json())
        self.assertIn("OutputInvalidationEvents", dep.to_text())

    def test_three_event_dependency_analysis(self) -> None:
        g = Graph("ThreeEventDep")
        e_tick = g.event("tick")
        e_book = g.event("book")
        e_fund = g.event("funding")

        tpx = e_tick.field("px")
        bmid = 0.5 * (e_book.field("b") + e_book.field("a"))
        fr = e_fund.field("r")

        f_at_tick = g.sample_on(e_tick, g.passive(fr))
        adj = tpx * (1.0 + f_at_tick) - g.latest(bmid)
        wt = g.count_windows(e_tick, [16])
        g.output("adj_mean", wt.mean(adj)[16])
        g.output("book_mid", bmid)

        opt = optimize_ir(g.build())
        dep = analyze_event_dependencies(opt.ir)
        self.assertEqual(dep.output_invalidation_events["adj_mean"], ("tick",))
        self.assertEqual(dep.output_invalidation_events["book_mid"], ("book",))
        self.assertEqual(len(dep.passive_sources), 2)
        src_events = sorted(p.source_event for p in dep.passive_sources)
        self.assertEqual(src_events, ["book", "funding"])

    def test_w_comp_full_optimization_and_dependency_analysis(self) -> None:
        ir = build_w_comp_graph().build()
        res = optimize_ir(ir)
        dep = analyze_event_dependencies(res.ir)

        # CSE merges repeated 1e-12 constants in W_COMP without changing outputs
        self.assertGreater(res.stats.cse_eliminated, 0)
        self.assertEqual(len(res.ir.outputs), 25)
        for name in ("mid", "spread", "obi_l1", "ema_mid_20"):
            self.assertEqual(dep.output_invalidation_events[name], ("quote",))
        for win in (10, 50, 200):
            for pfx in ("vwap", "mean_px", "std_px", "min_px", "max_px", "net_flow", "mean_mid_dev"):
                self.assertEqual(dep.output_invalidation_events[f"{pfx}_{win}"], ("trade",))

        # Idempotent
        res2 = optimize_ir(res.ir)
        self.assertEqual(res.ir.to_json(), res2.ir.to_json())

    def test_algebraic_numerical_and_nan_propagation_boundary(self) -> None:
        """Independent numerical check: algebraic_opt preserves NaN propagation and documents float rounding."""
        # 1) NaN propagation preserved for a*(b+c) vs a*b + a*c
        for a, b, c in [
            (float("nan"), 2.0, 3.0),
            (2.0, float("nan"), 3.0),
            (2.0, 3.0, float("nan")),
        ]:
            orig = a * b + a * c
            fact = a * (b + c)
            self.assertTrue(math.isnan(orig) and math.isnan(fact))

        # 2) Finite normal values: close within float64 rounding (not guaranteed bit-identical)
        a, b, c = 585.33, 12.7, 0.13
        orig = a * b + a * c
        fact = a * (b + c)
        self.assertLess(abs(orig - fact), 1e-11)

    def test_all_three_non_w_comp_graphs_optimize_and_analyze(self) -> None:
        """Verify all 3 non-W_COMP graphs from Step 6.1 pass optimize_ir + analyze_event_dependencies."""
        # 1) OrderFlowKernel (single event, windows [5, 15], rolling_count + variance)
        g1 = Graph("OrderFlowKernel")
        order = g1.event("order_event", expected_freq=1.0)
        lpx = order.field("limit_px")
        osz = order.field("order_sz")
        w1 = g1.count_windows(order, [5, 15])
        cnt = w1.count(lpx)
        s_sz = w1.sum(osz)
        var_px = w1.variance(lpx)
        mn, mx = w1.min(lpx), w1.max(lpx)
        for win in (5, 15):
            g1.output(f"cnt_{win}", cnt[win])
            g1.output(f"sum_sz_{win}", s_sz[win], policy=ReadPolicy.EAGER)
            g1.output(f"var_px_{win}", var_px[win], policy=ReadPolicy.LAZY_CACHED)
            g1.output(f"range_px_{win}", mx[win] - mn[win])
        res1 = optimize_ir(g1.build())
        dep1 = analyze_event_dependencies(res1.ir)
        self.assertEqual(len(res1.ir.outputs), 8)
        self.assertTrue(res1.stats.reached_fixed_point)
        self.assertEqual(dep1.output_invalidation_events["range_px_15"], ("order_event",))

        # 2) MultiFeedKernel (3 events: tick, book, funding; windows [8, 32, 128]; dual sample_on)
        g2 = Graph("MultiFeedKernel", layout=LayoutPolicy.HOT_COLD_SPLIT)
        tick = g2.event("tick", expected_freq=0.5)
        book = g2.event("book", expected_freq=0.45)
        funding = g2.event("funding", expected_freq=0.05)
        t_px = tick.field("price")
        b_mid = 0.5 * (book.field("b0") + book.field("a0"))
        f_rate = funding.field("rate")
        f_on_tick = g2.sample_on(tick, g2.passive(f_rate))
        f_on_book = g2.sample_on(book, g2.passive(f_rate))
        adj_px = t_px * (1.0 + f_on_tick) - g2.latest(b_mid)
        w2 = g2.count_windows(tick, [8, 32, 128])
        m_adj = w2.mean(adj_px)
        g2.output("funding_at_tick", f_on_tick, policy=ReadPolicy.EAGER, expected_read_freq=0.5)
        g2.output("funding_at_book", f_on_book, policy=ReadPolicy.DEFERRED, expected_read_freq=0.1)
        for win in (8, 32, 128):
            g2.output(f"mean_adj_{win}", m_adj[win], policy=ReadPolicy.LAZY_CACHED)
        res2 = optimize_ir(g2.build())
        dep2 = analyze_event_dependencies(res2.ir)
        self.assertEqual(dep2.output_invalidation_events["funding_at_tick"], ("tick",))
        self.assertEqual(dep2.output_invalidation_events["funding_at_book"], ("book",))
        self.assertEqual(dep2.output_invalidation_events["mean_adj_128"], ("tick",))
        # Both sample_on nodes capture passive funding -> must be eager on their trigger events!
        self.assertIn(res2.ir.output_map()["funding_at_tick"].node_id, dep2.must_eager_on_event["tick"])
        self.assertIn(res2.ir.output_map()["funding_at_book"].node_id, dep2.must_eager_on_event["book"])

        # 3) MiniL1Kernel (single window [4], EMA + mixed policies + HOT_COLD_SPLIT)
        g3 = Graph("MiniL1Kernel", layout=LayoutPolicy.HOT_COLD_SPLIT)
        l1 = g3.event("l1_msg")
        spr = l1.field("ask") - l1.field("bid")
        w3 = g3.count_windows(l1, [4])
        g3.output("spr_ema", g3.ema(spr, alpha=0.25), policy=ReadPolicy.EAGER)
        g3.output("spr_max4", w3.max(spr)[4], policy=ReadPolicy.LAZY_CACHED)
        g3.output("spr_sum4", w3.sum(spr)[4])
        res3 = optimize_ir(g3.build())
        dep3 = analyze_event_dependencies(res3.ir)
        self.assertEqual(len(res3.ir.outputs), 3)
        self.assertTrue(res3.stats.reached_fixed_point)
        self.assertEqual(dep3.output_invalidation_events["spr_ema"], ("l1_msg",))


if __name__ == "__main__":
    unittest.main()
