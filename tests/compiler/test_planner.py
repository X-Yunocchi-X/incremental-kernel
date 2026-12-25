"""Standard-library unittest suite for Step 6.3 Joint State Planner.

Zero external dependencies. Run with:
    python -m unittest discover -s tests/compiler -v
"""
from __future__ import annotations

import json
import unittest

from compiler import (
    DType,
    Graph,
    LayoutPolicy,
    ReadPolicy,
    SemanticError,
    plan_kernel,
)
from tests.compiler.test_frontend_ir import build_w_comp_graph


class TestJointStatePlanner(unittest.TestCase):
    def test_w_comp_25_outputs_joint_state_plan(self) -> None:
        """Full W_COMP: verify shared history, shared moments, nan_ring, dirty mask, and execution order."""
        ir = build_w_comp_graph().build()
        snap_before = ir.to_json()
        plan = plan_kernel(ir)

        # Original IR untouched & deterministic export
        self.assertEqual(ir.to_json(), snap_before)
        self.assertEqual(plan.to_json(), plan_kernel(ir).to_json())
        self.assertEqual(plan.to_text(), plan_kernel(ir).to_text())

        # 1 live window family (wf0: trade [10, 50, 200]) -> 1 shared cursor<200>
        self.assertEqual(len(plan.window_families), 1)
        wf0 = plan.window_families[0]
        self.assertEqual(wf0.cursor_capacity, 200)
        # 5 distinct Trade inputs needing numeric history: px, qty, px*qty, side*qty, mid_dev
        self.assertEqual(len(wf0.ring_buffer_ids), 5)
        # 1 nan_ring for mid_dev (cross-event missing_semantics)
        self.assertEqual(len(wf0.nan_ring_buffer_ids), 1)

        # Verify Mean & Stddev of px share ShiftedMoments across W=10, 50, 200!
        omap = plan.ir.output_map()
        for w in (10, 50, 200):
            b_mean = plan.node_bindings[omap[f"mean_px_{w}"].node_id]
            b_std = plan.node_bindings[omap[f"std_px_{w}"].node_id]
            self.assertEqual(b_mean.state_id, b_std.state_id)
            self.assertEqual(b_mean.read_expr_kind, "moments_mean")
            self.assertEqual(b_std.read_expr_kind, "moments_std")

        # Verify mean_mid_dev_* has RollingNanMask bound
        for w in (10, 50, 200):
            b_md = plan.node_bindings[omap[f"mean_mid_dev_{w}"].node_id]
            self.assertIsNotNone(b_md.nan_mask_state_id)

        # Verify LazyCached grouping: all 21 Trade outputs fall into 1 cache group (bit 0, invalidated ONLY by trade)
        self.assertEqual(len(plan.cache_groups), 1)
        cg0 = plan.cache_groups[0]
        self.assertEqual(cg0.bit_index, 0)
        self.assertEqual(cg0.invalidation_events, ("trade",))
        self.assertEqual(len(cg0.output_names), 21)
        self.assertEqual(plan.event_dirty_masks["quote"], 0)
        self.assertEqual(plan.event_dirty_masks["trade"], 1)

        # Verify execution step ordering on trade: read_evict < update_stat < write_ring < advance_cursor < mark_dirty
        t_steps = [s.step_kind for s in plan.event_plans["trade"].steps]
        last_evict = max(i for i, k in enumerate(t_steps) if k == "read_evict")
        first_upd = min(i for i, k in enumerate(t_steps) if k == "update_stat")
        last_upd = max(i for i, k in enumerate(t_steps) if k == "update_stat")
        first_write = min(i for i, k in enumerate(t_steps) if k == "write_ring")
        last_write = max(i for i, k in enumerate(t_steps) if k == "write_ring")
        adv_indices = [i for i, k in enumerate(t_steps) if k == "advance_cursor"]
        self.assertEqual(len(adv_indices), 1)  # shared cursor advanced ONCE
        self.assertLess(last_evict, first_upd)
        self.assertLess(last_upd, first_write)
        self.assertLess(last_write, adv_indices[0])

        # Verify resource reduction stats vs independent state plan
        rs = plan.resource_stats
        self.assertEqual(rs.independent_cursors, 24)
        self.assertEqual(rs.planned_cursors, 1)
        self.assertEqual(rs.independent_ring_buffers, 18)
        self.assertEqual(rs.planned_ring_buffers, 5)
        self.assertEqual(rs.independent_ring_capacity, 1560)
        self.assertEqual(rs.planned_ring_capacity, 1000)
        self.assertEqual(rs.eliminated_duplicate_stat_updates, 3)  # 3 mean_px shared with ShiftedMoments

    def test_multi_window_shared_history_and_smaller_buffer_index_mode(self) -> None:
        """If family max live window is 200, a field only needing w=10 gets cap=10 with index_mode='count_modulo'."""
        g = Graph("MixedCapKernel")
        t = g.event("trade")
        px = t.field("px")
        qty = t.field("qty")
        w = g.count_windows(t, [10, 50, 200])

        # px uses [10, 50, 200] -> cap=200 (cursor_direct)
        g.output("px_sum_10", w.sum(px)[10])
        g.output("px_mean_50", w.mean(px)[50])
        g.output("px_std_200", w.stddev(px)[200])
        # qty only uses [10] -> cap=10 (MUST use count_modulo, NOT cursor_direct!)
        g.output("qty_sum_10", w.sum(qty)[10])

        plan = plan_kernel(g.build())
        rings = {s.state_id: s for s in plan.states if s.kind == "ring_buffer"}
        self.assertEqual(len(rings), 2)
        caps_modes = sorted((s.capacity, s.index_mode) for s in rings.values())
        self.assertEqual(caps_modes, [(10, "count_modulo"), (200, "cursor_direct")])

    def test_unused_windows_and_count_or_minmax_only_allocate_zero_ring_buffers(self) -> None:
        """Count-only and Min/Max-only (non-missing) graphs MUST allocate zero numeric RingBuffers."""
        # 1) Count-only + unused large window 500
        g1 = Graph("CountOnlyKernel")
        ev = g1.event("ev")
        x = ev.field("x")
        w = g1.count_windows(ev, [10, 500])
        g1.output("cnt10", w.count(x)[10])  # window 500 unused -> cursor cap must be 10, not 500!
        p1 = plan_kernel(g1.build())
        self.assertEqual(p1.window_families[0].cursor_capacity, 10)
        self.assertEqual(p1.resource_stats.planned_ring_buffers, 0)
        self.assertEqual(p1.resource_stats.planned_stat_states, 0)
        self.assertEqual(p1.outputs[0].init_value_semantics, "0.0")

        # 2) Min/Max-only (finite input) -> MonoDeque only, ZERO RingBuffers
        g2 = Graph("MinMaxOnlyKernel")
        ev2 = g2.event("ev")
        x2 = ev2.field("x")
        w2 = g2.count_windows(ev2, [20])
        g2.output("mn", w2.min(x2)[20])
        p2 = plan_kernel(g2.build())
        self.assertEqual(p2.resource_stats.planned_ring_buffers, 0)
        self.assertEqual(p2.resource_stats.planned_nan_rings, 0)
        deques = [s for s in p2.states if s.kind == "mono_deque"]
        self.assertEqual(len(deques), 1)
        self.assertIn("true", deques[0].cpp_type)

    def test_minmax_with_missing_cross_event_input_gets_nan_mask_without_numeric_ring(self) -> None:
        """Min/Max over cross-event missing input allocates nan_ring + RollingNanMask (no double RingBuffer)."""
        g = Graph("MissingMinMaxKernel")
        q = g.event("quote")
        t = g.event("trade")
        dev = t.field("px") - g.latest(q.field("mid"))
        w = g.count_windows(t, [10])
        g.output("min_dev", w.min(dev)[10])

        plan = plan_kernel(g.build())
        self.assertEqual(plan.resource_stats.planned_ring_buffers, 0)
        self.assertEqual(plan.resource_stats.planned_nan_rings, 1)
        self.assertEqual(plan.resource_stats.planned_nan_masks, 1)
        t_steps = plan.event_plans["trade"].steps
        deque_steps = [s for s in t_steps if s.step_kind == "update_stat" and dict(s.detail).get("kind") == "mono_deque"]
        self.assertEqual(len(deque_steps), 1)
        self.assertEqual(dict(deque_steps[0].detail)["nan_guard_rule"], "sub_zero_push_continuous_seq_with_nan_mask")

    def test_mean_var_std_share_shifted_moments_and_sum_uses_rolling_sum(self) -> None:
        g = Graph("MomentsSharingKernel")
        e = g.event("e")
        x = e.field("x")
        w = g.count_windows(e, [20])
        m = w.moments(x)
        g.output("s", w.sum(x)[20])
        g.output("mu", m.mean()[20])
        g.output("v", m.variance()[20])
        g.output("sd", m.stddev()[20])

        plan = plan_kernel(g.build())
        omap = plan.ir.output_map()
        b_s = plan.node_bindings[omap["s"].node_id]
        b_mu = plan.node_bindings[omap["mu"].node_id]
        b_v = plan.node_bindings[omap["v"].node_id]
        b_sd = plan.node_bindings[omap["sd"].node_id]
        # Conservative rule: sum uses RollingSum; mean/var/std all share 1 ShiftedMoments
        self.assertEqual(b_s.read_expr_kind, "sum_value")
        self.assertEqual(b_mu.state_id, b_v.state_id)
        self.assertEqual(b_v.state_id, b_sd.state_id)
        self.assertNotEqual(b_s.state_id, b_mu.state_id)
        # All 4 share 1 RingBuffer<double, 20>
        self.assertEqual(plan.resource_stats.planned_ring_buffers, 1)

    def test_lazy_cached_persists_fields_and_passive_snapshots(self) -> None:
        """Both Deferred AND LazyCached must persist required fields and passive sampling snapshots."""
        g = Graph("PersistSnapKernel")
        q = g.event("quote")
        t = g.event("trade")
        dev = t.field("px") - g.latest(q.field("mid"))
        # Direct LazyCached output of passive-sampling snapshot `dev`!
        g.output("dev_lazy", dev, policy=ReadPolicy.LAZY_CACHED)
        g.output("q_lazy", q.field("mid") * 2.0, policy=ReadPolicy.LAZY_CACHED)

        plan = plan_kernel(g.build())
        kinds = {s.kind for s in plan.states}
        self.assertIn("snapshot_slot", kinds)
        self.assertIn("field_slot", kinds)
        # Verify 2 separate dirty bits: bit 0 for quote, bit 1 for trade
        self.assertEqual(len(plan.cache_groups), 2)
        self.assertEqual(plan.event_dirty_masks["quote"], 1 << 0)
        self.assertEqual(plan.event_dirty_masks["trade"], 1 << 1)

    def test_same_node_shared_across_mixed_output_policies(self) -> None:
        g = Graph("MixedPoliciesKernel")
        e = g.event("ev")
        x = e.field("x")
        w = g.count_windows(e, [10])
        s = w.sum(x)[10]
        g.output("o_eager", s, policy=ReadPolicy.EAGER)
        g.output("o_def", s, policy=ReadPolicy.DEFERRED)
        g.output("o_lazy", s, policy=ReadPolicy.LAZY_CACHED)

        plan = plan_kernel(g.build())
        # Single underlying RollingSum state shared by all 3 outputs!
        self.assertEqual(plan.resource_stats.planned_stat_states, 1)
        omap = {o.name: o for o in plan.outputs}
        self.assertIsNotNone(omap["o_eager"].eager_slot_id)
        self.assertIsNone(omap["o_def"].cache_group_id)
        self.assertIsNotNone(omap["o_lazy"].cache_group_id)

    def test_hot_cold_split_is_generic_and_not_hardcoded_to_quote_trade(self) -> None:
        """HotColdSplit must work on arbitrary event names using frequency/size rules."""
        g = Graph("GenericHotColdKernel", layout=LayoutPolicy.HOT_COLD_SPLIT)
        fast_ev = g.event("sensor_fast", expected_freq=0.9)
        slow_ev = g.event("sensor_slow", expected_freq=0.1)

        fval = fast_ev.field("v")
        sval = slow_ev.field("v")
        f_ema = g.ema(fval, alpha=0.2)
        w = g.count_windows(slow_ev, [50])
        g.output("fast_ema", f_ema, policy=ReadPolicy.EAGER)
        g.output("slow_mean", w.mean(sval - g.latest(f_ema))[50], policy=ReadPolicy.LAZY_CACHED)

        plan = plan_kernel(g.build())
        by_id = {s.state_id: s for s in plan.states}
        # Fast scalar EMA & passive_source should be placed in "hot"; slow RingBuffer/RollingSum in "cold"
        ema_state = [s for s in plan.states if s.kind == "ema"][0]
        ring_state = [s for s in plan.states if s.kind == "ring_buffer"][0]
        self.assertEqual(ema_state.layout_region, "hot")
        self.assertEqual(ring_state.layout_region, "cold")
        self.assertIn("dirty_mask", by_id)

    def test_more_than_64_lazy_cached_groups_raises_error(self) -> None:
        """Exceeding 64 LazyCached invalidation groups must raise SemanticError, never truncate."""
        g = Graph("TooManyGroups")
        for i in range(65):
            ev = g.event(f"ev_{i}")
            g.output(f"out_{i}", ev.field("x") + 1.0, policy=ReadPolicy.LAZY_CACHED)
        ir = g.build()
        with self.assertRaisesRegex(SemanticError, "64-bit"):
            plan_kernel(ir)

    def test_three_non_w_comp_graphs_plan_cleanly(self) -> None:
        # 1) OrderFlowKernel
        g1 = Graph("OrderFlowKernel")
        order = g1.event("order_event", expected_freq=1.0)
        lpx, osz = order.field("limit_px"), order.field("order_sz")
        w1 = g1.count_windows(order, [5, 15])
        for win in (5, 15):
            g1.output(f"cnt_{win}", w1.count(lpx)[win])
            g1.output(f"sum_sz_{win}", w1.sum(osz)[win], policy=ReadPolicy.EAGER)
            g1.output(f"var_px_{win}", w1.variance(lpx)[win], policy=ReadPolicy.LAZY_CACHED)
            g1.output(f"range_px_{win}", w1.max(lpx)[win] - w1.min(lpx)[win])
        p1 = plan_kernel(g1.build())
        self.assertEqual(p1.resource_stats.planned_cursors, 1)
        self.assertEqual(p1.resource_stats.planned_ring_buffers, 2)

        # 2) MultiFeedKernel (3 events)
        g2 = Graph("MultiFeedKernel", layout=LayoutPolicy.HOT_COLD_SPLIT)
        tick = g2.event("tick", expected_freq=0.5)
        book = g2.event("book", expected_freq=0.45)
        funding = g2.event("funding", expected_freq=0.05)
        b_mid = 0.5 * (book.field("b0") + book.field("a0"))
        f_on_tick = g2.sample_on(tick, g2.passive(funding.field("rate")))
        f_on_book = g2.sample_on(book, g2.passive(funding.field("rate")))
        adj = tick.field("price") * (1.0 + f_on_tick) - g2.latest(b_mid)
        w2 = g2.count_windows(tick, [8, 32, 128])
        g2.output("funding_at_tick", f_on_tick, policy=ReadPolicy.EAGER)
        g2.output("funding_at_book", f_on_book, policy=ReadPolicy.DEFERRED)
        for win in (8, 32, 128):
            g2.output(f"mean_adj_{win}", w2.mean(adj)[win], policy=ReadPolicy.LAZY_CACHED)
        p2 = plan_kernel(g2.build())
        self.assertEqual(p2.resource_stats.planned_cursors, 1)
        self.assertEqual(p2.resource_stats.planned_ring_buffers, 1)
        self.assertEqual(p2.resource_stats.planned_ring_capacity, 128)
        self.assertEqual(p2.resource_stats.planned_nan_rings, 1)

        # 3) MiniL1Kernel
        g3 = Graph("MiniL1Kernel", layout=LayoutPolicy.HOT_COLD_SPLIT)
        l1 = g3.event("l1_msg")
        spr = l1.field("ask") - l1.field("bid")
        w3 = g3.count_windows(l1, [4])
        g3.output("spr_ema", g3.ema(spr, alpha=0.25), policy=ReadPolicy.EAGER)
        g3.output("spr_max4", w3.max(spr)[4], policy=ReadPolicy.LAZY_CACHED)
        g3.output("spr_sum4", w3.sum(spr)[4])
        p3 = plan_kernel(g3.build())
        self.assertEqual(p3.resource_stats.planned_cursors, 1)
        self.assertEqual(p3.resource_stats.planned_ring_buffers, 1)
        self.assertEqual(p3.resource_stats.planned_ring_capacity, 4)
        self.assertIn("KernelPlan(MiniL1Kernel", p3.to_text())
        self.assertIsInstance(json.loads(p3.to_json()), dict)

    def test_post_rolling_ema_and_rolling_passive_source_ordering(self) -> None:
        """Verify EMA consuming a rolling_mean AND latest() over a rolling_mean execute AFTER advance_cursor."""
        g = Graph("PostRollingDepKernel")
        t = g.event("trade")
        q = g.event("quote")
        px = t.field("px")
        w = g.count_windows(t, [10])
        rm = w.mean(px)[10]
        ema_rm = g.ema(rm, alpha=0.2)
        g.output("ema_of_mean", ema_rm, policy=ReadPolicy.EAGER)
        g.output("q_vs_trade_mean", q.field("bid") - g.latest(rm), policy=ReadPolicy.DEFERRED)

        plan = plan_kernel(g.build())
        t_steps = plan.event_plans["trade"].steps
        adv_idx = next(i for i, s in enumerate(t_steps) if s.step_kind == "advance_cursor")
        ema_idx = next(
            i for i, s in enumerate(t_steps)
            if s.step_kind == "update_stat" and dict(s.detail).get("kind") == "ema"
        )
        psrc_idx = next(i for i, s in enumerate(t_steps) if s.step_kind == "update_passive_source")
        self.assertGreater(ema_idx, adv_idx)
        self.assertGreater(psrc_idx, adv_idx)

    def test_p1_to_p5_planner_regressions(self) -> None:
        """Regression tests for Step 6.5 P1-P5 planner fixes."""
        g = Graph("PlannerRegressions")
        q = g.event("quote")
        t = g.event("trade")
        q_px = q.field("px")
        t_px = t.field("px")

        # P1: direct field passive source
        lat_q = g.latest(q_px)
        # P2: chained EMA -> rolling_sum, plus same-event latest over rolling_mean
        e1 = g.ema(t_px, alpha=0.5)
        e2 = g.ema(e1 + 1.0, alpha=0.25)
        w = g.count_windows(t, [4])
        r_from_ema = w.sum(e2)[4]
        # P5: sum + stddev + min sharing one RollingNanMask on cross-event missing input
        diff = t_px - lat_q
        s_diff = w.sum(diff)[4]
        sd_diff = w.stddev(diff)[4]
        mn_diff = w.min(diff)[4]
        # P3: LazyCached initial_dirty == bit_mask
        g.output("r_from_ema", r_from_ema, policy=ReadPolicy.LAZY_CACHED)
        g.output("s_diff", s_diff, policy=ReadPolicy.LAZY_CACHED)
        g.output("sd_diff", sd_diff, policy=ReadPolicy.LAZY_CACHED)
        g.output("mn_diff", mn_diff, policy=ReadPolicy.LAZY_CACHED)

        plan = plan_kernel(g.build())

        # P1: on_quote must update passive source for direct field q_px
        q_kinds = [s.step_kind for s in plan.event_plans["quote"].steps]
        self.assertIn("update_passive_source", q_kinds)

        # P2: ema1 -> temp -> ema2 must all execute BEFORE rolling_sum update
        t_steps = plan.event_plans["trade"].steps
        ema_idxs = [i for i, s in enumerate(t_steps) if s.step_kind == "update_stat" and dict(s.detail).get("kind") == "ema"]
        rsum_idxs = [i for i, s in enumerate(t_steps) if s.step_kind == "update_stat" and dict(s.detail).get("kind") == "rolling_sum"]
        self.assertEqual(len(ema_idxs), 2)
        self.assertLess(max(ema_idxs), min(rsum_idxs))

        # P3: LazyCached group initial_dirty == bit_mask
        self.assertEqual(len(plan.cache_groups), 1)
        self.assertEqual(plan.cache_groups[0].initial_dirty, plan.cache_groups[0].bit_mask)

        # P5: shared RollingNanMask evicted & updated strictly ONCE
        nmask_evicts = [s for s in t_steps if s.step_kind == "read_evict" and "for_nan_mask" in dict(s.detail)]
        nmask_updates = [s for s in t_steps if s.step_kind == "update_stat" and dict(s.detail).get("kind") == "rolling_nan_mask"]
        self.assertEqual(len(nmask_evicts), 1)
        self.assertEqual(len(nmask_updates), 1)


if __name__ == "__main__":
    unittest.main()
