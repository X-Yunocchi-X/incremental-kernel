"""Standard-library unittest suite for compiler frontend & lightweight IR (Step 6.1).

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
    IRGraph,
    IRNode,
    InputEdge,
    InputRole,
    LayoutPolicy,
    OutputDecl,
    ReadPolicy,
    SemanticError,
    verify_ir,
)


def build_w_comp_graph() -> Graph:
    """Declare the full 25-output W_COMP workload via the public Builder API."""
    g = Graph("WCompKernel", layout=LayoutPolicy.AOS)
    quote = g.event("quote", expected_freq=0.7891)
    trade = g.event("trade", expected_freq=0.2109)

    bid_px = quote.field("bid_px", DType.FLOAT64)
    bid_qty = quote.field("bid_qty", DType.FLOAT64)
    ask_px = quote.field("ask_px", DType.FLOAT64)
    ask_qty = quote.field("ask_qty", DType.FLOAT64)

    px = trade.field("px", DType.FLOAT64)
    qty = trade.field("qty", DType.FLOAT64)
    side = trade.field("side", DType.INT8)

    # Quote group (4 outputs)
    eps = 1e-12
    mid = 0.5 * (bid_px + ask_px)
    spread = ask_px - bid_px
    obi_l1 = (bid_qty - ask_qty) / (bid_qty + ask_qty + eps)
    ema_mid_20 = g.ema(mid, alpha=2.0 / 21.0)

    g.output("mid", mid, policy=ReadPolicy.DEFERRED)
    g.output("spread", spread, policy=ReadPolicy.DEFERRED)
    g.output("obi_l1", obi_l1, policy=ReadPolicy.DEFERRED)
    g.output("ema_mid_20", ema_mid_20, policy=ReadPolicy.DEFERRED)

    # Cross-event passive sampling: Trade reads latest Quote mid (Quote does NOT trigger Trade windows)
    latest_mid = g.latest(mid)
    mid_dev = (px - latest_mid) / (latest_mid + eps)

    # Shared logical count window family over trade: W = [10, 50, 200]
    w = g.count_windows(trade, [10, 50, 200])
    vol = w.sum(qty)
    amt = w.sum(px * qty)
    vwap = amt / (vol + eps)
    mom = w.moments(px)
    mean_px = mom.mean()
    std_px = mom.stddev()
    ext = w.extrema(px)
    min_px = ext.min()
    max_px = ext.max()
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

    return g


class TestFrontendAndIR(unittest.TestCase):
    def test_w_comp_25_outputs_and_trigger_semantics(self) -> None:
        ir = build_w_comp_graph().build()
        self.assertEqual(ir.name, "WCompKernel")
        self.assertEqual(ir.layout, LayoutPolicy.AOS)
        self.assertEqual(len(ir.outputs), 25)
        self.assertEqual(len(ir.window_families), 1)
        self.assertEqual(ir.window_families[0].windows, (10, 50, 200))

        nmap = ir.node_map()
        omap = ir.output_map()

        # Verify Quote 4 outputs are triggered strictly by "quote"
        for name in ("mid", "spread", "obi_l1", "ema_mid_20"):
            self.assertEqual(nmap[omap[name].node_id].trigger_event, "quote")
            self.assertEqual(omap[name].policy, ReadPolicy.DEFERRED)

        # Verify all 21 Trade outputs (including cross-event mean_mid_dev_*) are triggered strictly by "trade"
        for win in (10, 50, 200):
            for prefix in ("vwap", "mean_px", "std_px", "min_px", "max_px", "net_flow", "mean_mid_dev"):
                oname = f"{prefix}_{win}"
                self.assertIn(oname, omap)
                node = nmap[omap[oname].node_id]
                self.assertEqual(node.trigger_event, "trade")
                self.assertEqual(omap[oname].policy, ReadPolicy.LAZY_CACHED)

        # Verify latest_ref node preserves source identity, source_event, and presence semantics
        latest_nodes = [n for n in ir.nodes if n.op == "latest_ref"]
        self.assertEqual(len(latest_nodes), 1)
        ln = latest_nodes[0]
        self.assertTrue(ln.is_passive)
        self.assertIsNone(ln.trigger_event)
        self.assertEqual(ln.source_event, "quote")
        self.assertEqual(ln.missing_semantics, "nan_until_source_arrives")
        self.assertEqual(ln.params_dict()["source_node"], omap["mid"].node_id)
        self.assertTrue(ln.params_dict()["requires_source_update"])

        # Deterministic JSON & text export round-trip
        ir2 = build_w_comp_graph().build()
        self.assertEqual(ir.to_text(), ir2.to_text())
        self.assertEqual(ir.to_json(), ir2.to_json())
        parsed = json.loads(ir.to_json())
        self.assertEqual(len(parsed["outputs"]), 25)

    def test_custom_graph_1_single_event_orderflow_with_count(self) -> None:
        """Non-W_COMP graph #1: single event, custom fields, windows [5, 15], includes rolling count & variance."""
        g = Graph("OrderFlowKernel")
        order = g.event("order_event", expected_freq=1.0)
        lpx = order.field("limit_px")
        osz = order.field("order_sz")

        # Repeated field reference must share unique semantic identity (same node_id)
        self.assertEqual(order.field("limit_px").node_id, lpx.node_id)

        w = g.count_windows(order, [5, 15])
        cnt = w.count(lpx)
        s_sz = w.sum(osz)
        var_px = w.variance(lpx)
        mn = w.min(lpx)
        mx = w.max(lpx)

        for win in (5, 15):
            g.output(f"cnt_{win}", cnt[win])  # default policy must be DEFERRED
            g.output(f"sum_sz_{win}", s_sz[win], policy=ReadPolicy.EAGER)
            g.output(f"var_px_{win}", var_px[win], policy=ReadPolicy.LAZY_CACHED)
            g.output(f"range_px_{win}", mx[win] - mn[win])

        ir = g.build()
        self.assertEqual(len(ir.events), 1)
        self.assertEqual(ir.window_families[0].windows, (5, 15))
        self.assertEqual(len(ir.outputs), 8)
        omap = ir.output_map()
        nmap = ir.node_map()
        self.assertEqual(omap["cnt_5"].policy, ReadPolicy.DEFERRED)
        self.assertEqual(nmap[omap["cnt_5"].node_id].op, "rolling_count")
        self.assertEqual(nmap[omap["cnt_5"].node_id].warmup_semantics, "zero_until_arrives")
        self.assertEqual(omap["sum_sz_15"].policy, ReadPolicy.EAGER)

    def test_custom_graph_2_three_events_and_sample_on(self) -> None:
        """Non-W_COMP graph #2: 3 events (tick, book, funding), windows [8, 32, 128], distinct sampling timings."""
        g = Graph("MultiFeedKernel", layout=LayoutPolicy.HOT_COLD_SPLIT)
        tick = g.event("tick", expected_freq=0.5)
        book = g.event("book", expected_freq=0.45)
        funding = g.event("funding", expected_freq=0.05)

        t_px = tick.field("price")
        b_mid = 0.5 * (book.field("b0") + book.field("a0"))
        f_rate = funding.field("rate")

        # Same passive funding rate sampled on two different events must be distinct in IR
        f_on_tick = g.sample_on(tick, g.passive(f_rate))
        f_on_book = g.sample_on(book, g.passive(f_rate))

        adj_px = t_px * (1.0 + f_on_tick) - g.latest(b_mid)
        w = g.count_windows(tick, [8, 32, 128])
        m_adj = w.mean(adj_px)

        g.output("funding_at_tick", f_on_tick, policy=ReadPolicy.EAGER, expected_read_freq=0.5)
        g.output("funding_at_book", f_on_book, policy=ReadPolicy.DEFERRED, expected_read_freq=0.1)
        for win in (8, 32, 128):
            g.output(f"mean_adj_{win}", m_adj[win], policy=ReadPolicy.LAZY_CACHED)

        ir = g.build()
        self.assertEqual(ir.layout, LayoutPolicy.HOT_COLD_SPLIT)
        nmap = ir.node_map()
        omap = ir.output_map()
        n_ft = nmap[omap["funding_at_tick"].node_id]
        n_fb = nmap[omap["funding_at_book"].node_id]
        self.assertNotEqual(n_ft.node_id, n_fb.node_id)
        self.assertEqual(n_ft.trigger_event, "tick")
        self.assertEqual(n_fb.trigger_event, "book")
        self.assertEqual(n_ft.source_event, "funding")
        self.assertEqual(n_fb.source_event, "funding")
        self.assertEqual(omap["funding_at_tick"].expected_read_freq, 0.5)
        self.assertEqual(nmap[omap["mean_adj_128"].node_id].trigger_event, "tick")

    def test_custom_graph_3_minimal_single_window_ema(self) -> None:
        """Non-W_COMP graph #3: single window [4], mixed policies, HOT_COLD_SPLIT."""
        g = Graph("MiniL1Kernel", layout=LayoutPolicy.HOT_COLD_SPLIT)
        l1 = g.event("l1_msg")
        bid = l1.field("bid")
        ask = l1.field("ask")

        spr = ask - bid
        ema_spr = g.ema(spr, alpha=0.25)
        w4 = g.count_windows(l1, [4])
        g.output("spr_ema", ema_spr, policy=ReadPolicy.EAGER)
        g.output("spr_max4", w4.max(spr)[4], policy=ReadPolicy.LAZY_CACHED)
        g.output("spr_sum4", w4.sum(spr)[4])  # default DEFERRED

        ir = g.build()
        self.assertEqual(len(ir.outputs), 3)
        self.assertEqual(ir.output_map()["spr_sum4"].policy, ReadPolicy.DEFERRED)
        self.assertEqual(ir.output_map()["spr_ema"].policy, ReadPolicy.EAGER)
        self.assertEqual(ir.output_map()["spr_max4"].policy, ReadPolicy.LAZY_CACHED)

    def test_built_ir_is_immutable_snapshot(self) -> None:
        """Mutating Graph after build() MUST NOT affect previously exported IRGraph."""
        g = Graph("SnapKernel")
        ev = g.event("ev")
        x = ev.field("x")
        g.output("o1", x)
        ir1 = g.build()
        snap_json = ir1.to_json()
        snap_text = ir1.to_text()

        # Mutate original graph heavily after build()
        g.set_layout(LayoutPolicy.HOT_COLD_SPLIT)
        ev2 = g.event("ev2")
        y = ev2.field("y")
        g.output("o2", y * 2.0, policy=ReadPolicy.EAGER)
        ir2 = g.build()

        self.assertEqual(ir1.to_json(), snap_json)
        self.assertEqual(ir1.to_text(), snap_text)
        self.assertEqual(ir1.layout, LayoutPolicy.AOS)
        self.assertEqual(len(ir1.outputs), 1)
        self.assertEqual(ir2.layout, LayoutPolicy.HOT_COLD_SPLIT)
        self.assertEqual(len(ir2.outputs), 2)

    def test_semantic_errors_rejected_with_clear_messages(self) -> None:
        # 1. Illegal window lengths (empty, <=0, duplicate, variance/stddev w=1)
        g = Graph("ErrWin")
        ev = g.event("e")
        x = ev.field("x")
        with self.assertRaises(SemanticError):
            g.count_windows(ev, [])
        with self.assertRaises(SemanticError):
            g.count_windows(ev, [0])
        with self.assertRaises(SemanticError):
            g.count_windows(ev, [-3])
        with self.assertRaises(SemanticError):
            g.count_windows(ev, [5, 5])
        w1 = g.count_windows(ev, [1])
        with self.assertRaisesRegex(SemanticError, "ddof=1"):
            w1.stddev(x)
        with self.assertRaisesRegex(SemanticError, "ddof=1"):
            w1.variance(x)

        # 2. Duplicate or invalid output names
        g2 = Graph("ErrOut")
        e2 = g2.event("e")
        x2 = e2.field("x")
        g2.output("ok_out", x2)
        with self.assertRaisesRegex(SemanticError, "Duplicate output"):
            g2.output("ok_out", x2)
        with self.assertRaisesRegex(SemanticError, "Invalid output"):
            g2.output("123bad", x2)
        with self.assertRaisesRegex(SemanticError, "Invalid output"):
            g2.output("class", x2)

        # 3. Cross-graph reference
        ga = Graph("GA")
        gb = Graph("GB")
        xa = ga.event("e").field("x")
        xb = gb.event("e").field("x")
        with self.assertRaisesRegex(SemanticError, "Cross-graph"):
            _ = xa + xb
        with self.assertRaisesRegex(SemanticError, "Cross-graph"):
            gb.output("bad", xa)

        # 4. Illegal direct cross-event reference without latest()/passive()
        gc = Graph("ErrCrossEv")
        q = gc.event("quote")
        t = gc.event("trade")
        with self.assertRaisesRegex(SemanticError, "cross-event"):
            _ = t.field("px") - q.field("bid")

        # 5. Passive-only expression without trigger_event cannot be output directly
        gp = Graph("ErrPassiveOut")
        q5 = gp.event("quote")
        lm = gp.latest(q5.field("bid"))
        with self.assertRaisesRegex(SemanticError, "trigger_event"):
            gp.output("bad_passive", lm + 1.0)

        # 6. Invalid op params (EMA alpha, non-finite const, bad operand type, conflicting field dtype)
        g6 = Graph("ErrParams")
        e6 = g6.event("e")
        x6 = e6.field("x", DType.FLOAT64)
        with self.assertRaises(SemanticError):
            g6.ema(x6, alpha=0.0)
        with self.assertRaises(SemanticError):
            g6.ema(x6, alpha=1.5)
        with self.assertRaises(SemanticError):
            g6.const(float("nan"))
        with self.assertRaises(SemanticError):
            g6.const(float("inf"))
        with self.assertRaises(SemanticError):
            _ = x6 + "bad_str"  # type: ignore[operator]
        with self.assertRaisesRegex(SemanticError, "conflicting dtype"):
            e6.field("x", DType.INT8)

        # 7. Nested rolling windows forbidden in v1
        g7 = Graph("ErrNested")
        e7 = g7.event("e")
        x7 = e7.field("x")
        w7 = g7.count_windows(e7, [5, 10])
        s5 = w7.sum(x7)[5]
        _ = w7.mean(s5)
        with self.assertRaisesRegex(SemanticError, "nested rolling window"):
            g7.build()

        # 8. Cycle detection in verify_ir
        cyclic = IRGraph(
            name="CyclicGraph",
            layout=LayoutPolicy.AOS,
            events=(),
            window_families=(),
            nodes=(
                IRNode(node_id=0, op="add", dtype=DType.FLOAT64, inputs=(InputEdge(1, InputRole.ACTIVE), InputEdge(1, InputRole.ACTIVE))),
                IRNode(node_id=1, op="neg", dtype=DType.FLOAT64, inputs=(InputEdge(0, InputRole.ACTIVE),)),
            ),
            outputs=(),
        )
        with self.assertRaisesRegex(SemanticError, "Cyclic dependency"):
            verify_ir(cyclic)


if __name__ == "__main__":
    unittest.main()
