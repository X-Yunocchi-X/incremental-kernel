"""Joint State Planner for incremental-kernel (Step 6.3).

Pure Python standard library, zero external dependencies.
Transforms a verified (and optionally optimized) IRGraph + EventDependencyAnalysis
into a deterministic physical state plan and per-event execution plan directly
consumable by C++17 AOT Codegen (next stage).

Key design invariants:
- Zero hardcoding for W_COMP event names, fields, window lengths, or formulas.
- Shared RingCursor<max_live_w> per live window family; shared RingBuffer<T, cap>
  per (family, input_node) with safe index_mode ("cursor_direct" when cap == family_cap,
  "count_modulo" when cap < family_cap so smaller buffers never index out-of-bounds).
- Conservative stat sharing aligned with Step 5.1 empirical selection:
  * Sum -> RollingSum; standalone Mean -> RollingSum; Sum+Mean -> shared RollingSum;
  * Variance/Stddev -> shared ShiftedMoments; Mean+Variance/Stddev -> shared ShiftedMoments;
  * Count -> zero extra state (reads window family count, min(arrived, W));
  * Min/Max -> MonoDeque<W, IsMin> (no numeric RingBuffer; allocates nan_ring + RollingNanMask
    only if input carries missing_semantics, never passing NaN into MonoDeque comparison);
  * EMA -> EmaState (preserves NaN semantics without silently substituting 0.0).
- Both Deferred and LazyCached outputs persist required input fields and passive
  sampling snapshots so Read never re-samples mutated external latest values.
- uint64_t Dirty Bitmask grouping for LazyCached outputs (>64 groups raises SemanticError).
- Generic deterministic AoS (default) & HotColdSplit layout planning (never hardcoding
  "quote"/"trade" names).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from compiler.analysis import EventDependencyAnalysis, analyze_event_dependencies
from compiler.incremental_plan import (
    IncrementalAndMatPlan,
    build_incremental_and_mat_plan,
    lazy_miss_rate,
)
from compiler.ir import (
    DType,
    IRGraph,
    IRNode,
    InputRole,
    LayoutPolicy,
    ROLLING_OPS,
    ReadPolicy,
    SemanticError,
    SimdPolicy,
)
from compiler.passes import OptimizationStats, optimize_ir
from compiler.verify import verify_ir

_STATEFUL_OPS = ROLLING_OPS | frozenset({"ema"})
_HISTORY_STAT_OPS = frozenset({"rolling_sum", "rolling_mean", "rolling_variance", "rolling_stddev"})
_EXTREMA_OPS = frozenset({"rolling_min", "rolling_max"})
_MOMENT_OPS = frozenset({"rolling_variance", "rolling_stddev"})


@dataclass(frozen=True)
class PhysicalState:
    state_id: str
    kind: str  # ring_cursor | ring_buffer | nan_ring_buffer | rolling_sum | shifted_moments | rolling_nan_mask | mono_deque | ema | passive_source | snapshot_slot | field_slot | eager_out_slot | cache_group_buf | dirty_mask
    cpp_type: str
    owner_event: Optional[str]
    layout_region: str  # "aos" | "hot" | "cold"
    family_id: Optional[int] = None
    window_size: Optional[int] = None
    capacity: Optional[int] = None
    index_mode: Optional[str] = None  # "cursor_direct" | "count_modulo"
    source_node_id: Optional[int] = None
    params: Tuple[Tuple[str, Any], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "state_id": self.state_id,
            "kind": self.kind,
            "cpp_type": self.cpp_type,
            "owner_event": self.owner_event,
            "layout_region": self.layout_region,
        }
        if self.family_id is not None:
            d["family_id"] = self.family_id
        if self.window_size is not None:
            d["window_size"] = self.window_size
        if self.capacity is not None:
            d["capacity"] = self.capacity
        if self.index_mode is not None:
            d["index_mode"] = self.index_mode
        if self.source_node_id is not None:
            d["source_node_id"] = self.source_node_id
        if self.params:
            d["params"] = dict(self.params)
        return d


@dataclass(frozen=True)
class NodeBinding:
    node_id: int
    op: str
    state_id: Optional[str]
    read_expr_kind: str  # e.g. "sum_value", "sum_mean", "moments_mean", "moments_var", "moments_std", "window_count", "deque_value", "ema_value", "passive_val", "snapshot_val", "field_val", "inline_expr"
    nan_mask_state_id: Optional[str] = None
    cursor_state_id: Optional[str] = None
    window_size: Optional[int] = None
    vector_lane: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "node_id": self.node_id,
            "op": self.op,
            "state_id": self.state_id,
            "read_expr_kind": self.read_expr_kind,
        }
        if self.nan_mask_state_id is not None:
            d["nan_mask_state_id"] = self.nan_mask_state_id
        if self.cursor_state_id is not None:
            d["cursor_state_id"] = self.cursor_state_id
        if self.window_size is not None:
            d["window_size"] = self.window_size
        if self.vector_lane is not None:
            d["vector_lane"] = self.vector_lane
        return d


@dataclass(frozen=True)
class WindowFamilyPlan:
    family_id: int
    event_name: str
    declared_windows: Tuple[int, ...]
    live_windows: Tuple[int, ...]
    cursor_state_id: str
    cursor_capacity: int
    ring_buffer_ids: Tuple[str, ...]
    nan_ring_buffer_ids: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "family_id": self.family_id,
            "event_name": self.event_name,
            "declared_windows": list(self.declared_windows),
            "live_windows": list(self.live_windows),
            "cursor_state_id": self.cursor_state_id,
            "cursor_capacity": self.cursor_capacity,
            "ring_buffer_ids": list(self.ring_buffer_ids),
            "nan_ring_buffer_ids": list(self.nan_ring_buffer_ids),
        }


@dataclass(frozen=True)
class ExecStep:
    step_kind: str  # bind_field | eval_temp | read_evict | update_stat | write_ring | advance_cursor | update_passive_source | capture_snapshot | materialize_eager | mark_dirty
    target: str
    detail: Tuple[Tuple[str, Any], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"step_kind": self.step_kind, "target": self.target}
        if self.detail:
            d["detail"] = dict(self.detail)
        return d


@dataclass(frozen=True)
class EventExecPlan:
    event_name: str
    steps: Tuple[ExecStep, ...]
    dirty_mask_value: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_name": self.event_name,
            "dirty_mask_hex": f"0x{self.dirty_mask_value:x}",
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass(frozen=True)
class CacheGroupPlan:
    group_id: str
    bit_index: int
    bit_mask: int
    invalidation_events: Tuple[str, ...]
    output_names: Tuple[str, ...]
    initial_dirty: int
    initial_values: Tuple[Tuple[str, str], ...]
    layout_region: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group_id": self.group_id,
            "bit_index": self.bit_index,
            "bit_mask_hex": f"0x{self.bit_mask:x}",
            "invalidation_events": list(self.invalidation_events),
            "output_names": list(self.output_names),
            "initial_dirty": self.initial_dirty,
            "initial_values": dict(self.initial_values),
            "layout_region": self.layout_region,
        }


@dataclass(frozen=True)
class OutputPlan:
    name: str
    node_id: int
    policy: ReadPolicy
    invalidation_events: Tuple[str, ...]
    init_value_semantics: str  # "0.0" | "NaN" | "const(<v>)"
    cache_group_id: Optional[str] = None
    eager_slot_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "node_id": self.node_id,
            "policy": self.policy.value,
            "invalidation_events": list(self.invalidation_events),
            "init_value_semantics": self.init_value_semantics,
        }
        if self.cache_group_id is not None:
            d["cache_group_id"] = self.cache_group_id
        if self.eager_slot_id is not None:
            d["eager_slot_id"] = self.eager_slot_id
        return d


@dataclass(frozen=True)
class PlanResourceStats:
    """Structural resource comparison: independent per-node state vs. joint planned state."""
    independent_cursors: int
    planned_cursors: int
    independent_ring_buffers: int
    planned_ring_buffers: int
    independent_ring_capacity: int
    planned_ring_capacity: int
    independent_stat_states: int
    planned_stat_states: int
    planned_nan_rings: int
    planned_nan_masks: int
    planned_cache_groups: int
    planned_cached_outputs: int
    eliminated_duplicate_stat_updates: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "independent_cursors": self.independent_cursors,
            "planned_cursors": self.planned_cursors,
            "independent_ring_buffers": self.independent_ring_buffers,
            "planned_ring_buffers": self.planned_ring_buffers,
            "independent_ring_capacity": self.independent_ring_capacity,
            "planned_ring_capacity": self.planned_ring_capacity,
            "independent_stat_states": self.independent_stat_states,
            "planned_stat_states": self.planned_stat_states,
            "planned_nan_rings": self.planned_nan_rings,
            "planned_nan_masks": self.planned_nan_masks,
            "planned_cache_groups": self.planned_cache_groups,
            "planned_cached_outputs": self.planned_cached_outputs,
            "eliminated_duplicate_stat_updates": self.eliminated_duplicate_stat_updates,
        }


@dataclass(frozen=True)
class KernelPlan:
    name: str
    layout: LayoutPolicy
    ir: IRGraph
    opt_stats: Optional[OptimizationStats]
    dependency_analysis: EventDependencyAnalysis
    window_families: Tuple[WindowFamilyPlan, ...]
    states: Tuple[PhysicalState, ...]
    node_bindings: Dict[int, NodeBinding]
    event_plans: Dict[str, EventExecPlan]
    cache_groups: Tuple[CacheGroupPlan, ...]
    event_dirty_masks: Dict[str, int]
    outputs: Tuple[OutputPlan, ...]
    resource_stats: PlanResourceStats
    limitations: Tuple[str, ...]
    inc_mat_plan: Optional[IncrementalAndMatPlan] = None
    output_reuse_map: Tuple[Tuple[int, str, str, int], ...] = ()  # (node_id, kind("eager"|"lazy"), state_or_cg_id, idx_in_cg)
    simd_policy: SimdPolicy = SimdPolicy.OFF
    simd_min_windows: int = 4

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "layout": self.layout.value,
            "window_families": [w.to_dict() for w in self.window_families],
            "states": [s.to_dict() for s in self.states],
            "node_bindings": {str(k): v.to_dict() for k, v in sorted(self.node_bindings.items())},
            "event_plans": {k: v.to_dict() for k, v in self.event_plans.items()},
            "cache_groups": [c.to_dict() for c in self.cache_groups],
            "event_dirty_masks": {k: f"0x{v:x}" for k, v in self.event_dirty_masks.items()},
            "outputs": [o.to_dict() for o in self.outputs],
            "resource_stats": self.resource_stats.to_dict(),
            "limitations": list(self.limitations),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def to_text(self) -> str:
        lines: List[str] = [f"KernelPlan({self.name}, layout={self.layout.value})"]
        lines.append("  WindowFamilies:")
        for wf in self.window_families:
            lines.append(
                f"    wf{wf.family_id} (event={wf.event_name}): live_w={list(wf.live_windows)} "
                f"cursor={wf.cursor_state_id}<{wf.cursor_capacity}> "
                f"rings={list(wf.ring_buffer_ids)} nan_rings={list(wf.nan_ring_buffer_ids)}"
            )
        lines.append(f"  PhysicalStates ({len(self.states)}):")
        for s in self.states:
            extra = f" cap={s.capacity} idx={s.index_mode}" if s.capacity is not None else ""
            lines.append(
                f"    [{s.layout_region:<4s}] {s.state_id:<28s} : {s.cpp_type} "
                f"(kind={s.kind}, ev={s.owner_event}{extra})"
            )
        lines.append("  CacheGroups:")
        if not self.cache_groups:
            lines.append("    (none)")
        for cg in self.cache_groups:
            lines.append(
                f"    {cg.group_id} bit={cg.bit_index} mask=0x{cg.bit_mask:x} "
                f"inval={list(cg.invalidation_events)} outs={list(cg.output_names)}"
            )
        lines.append("  EventPlans:")
        for ev_name, ep in self.event_plans.items():
            lines.append(f"    on_{ev_name} (dirty_mask=0x{ep.dirty_mask_value:x}, {len(ep.steps)} steps):")
            for st in ep.steps:
                det = (" " + str(dict(st.detail))) if st.detail else ""
                lines.append(f"      - {st.step_kind}: {st.target}{det}")
        lines.append("  ResourceStats:")
        rs = self.resource_stats
        lines.append(
            f"    cursors: {rs.independent_cursors} -> {rs.planned_cursors} | "
            f"ring_bufs: {rs.independent_ring_buffers} -> {rs.planned_ring_buffers} | "
            f"ring_cap: {rs.independent_ring_capacity} -> {rs.planned_ring_capacity} | "
            f"stat_states: {rs.independent_stat_states} -> {rs.planned_stat_states} | "
            f"elim_dup_updates: {rs.eliminated_duplicate_stat_updates}"
        )
        return "\n".join(lines)


def _decide_layout_region(
    layout: LayoutPolicy,
    kind: str,
    owner_event: Optional[str],
    hot_events: Set[str],
) -> str:
    if layout == LayoutPolicy.AOS:
        return "aos"
    # Generic deterministic HotColdSplit rule (never hardcodes "quote"/"trade"):
    # Large rolling structures always go to "cold".
    if kind in (
        "ring_cursor",
        "ring_buffer",
        "nan_ring_buffer",
        "rolling_sum",
        "shifted_moments",
        "rolling_nan_mask",
        "mono_deque",
    ):
        return "cold"
    # Small scalar / metadata states: place in "hot" if belonging to a high-frequency event
    # (or if global metadata like dirty_mask / passive_source), else "cold".
    if owner_event is None or owner_event in hot_events:
        return "hot"
    return "cold"


def _init_semantics_for_output(ir_node: IRNode) -> str:
    if ir_node.op == "const":
        return f"const({ir_node.params_dict()['value']})"
    if ir_node.op == "rolling_count":
        return "0.0"
    return "NaN"


def _estimate_extrema_eval_freqs(
    work_ir: IRGraph,
    live_nodes: Set[int],
    nmap: Dict[int, IRNode],
    dep: EventDependencyAnalysis,
    eff_policy: Dict[str, ReadPolicy],
    inc_mat: IncrementalAndMatPlan,
) -> Dict[int, float]:
    """Estimate actual per-event evaluation frequency for each live extrema node.

    Accounts for all four consumer paths (deduplicated per execution stage so shared
    reads within the same stage / CacheGroup are never double-counted):
      1) Eager outputs: invalidation event update rate.
      2) Deferred outputs: external read_features() rate.
      3) LazyCached outputs: post-event cache miss recomputation rate.
      4) Internal stateful / materialized / passive / sample_on dependencies:
         actual consumer trigger event rate.
    """
    freq = inc_mat.freq_profile
    stored_stop_nodes: Set[int] = (
        set(inc_mat.mat_slot_by_node().keys())
        | set(inc_mat.inc_diff_by_target().keys())
        | set(inc_mat.joint_rolling_by_target().keys())
    )
    stages_by_ext: Dict[int, Dict[Tuple[Any, ...], float]] = {}

    def _walk_to_extrema(start_ids: List[int], stage_key: Tuple[Any, ...], rate: float) -> None:
        visited: Set[int] = set()
        stack = list(start_ids)
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            n = nmap[curr]
            if n.op in _EXTREMA_OPS:
                stages_by_ext.setdefault(curr, {})[stage_key] = rate
                continue
            if curr in stored_stop_nodes or n.op in _STATEFUL_OPS or n.op in ("latest_ref", "sample_on"):
                continue
            for e in n.inputs:
                stack.append(e.node_id)

    # 1) Output consumers
    for o in work_ir.outputs:
        pol = eff_policy[o.name]
        inv_evs = dep.output_invalidation_events[o.name]
        if pol == ReadPolicy.EAGER:
            st_key: Tuple[Any, ...] = ("eager", inv_evs)
            rate = freq.invalidation_rate(inv_evs)
        elif pol == ReadPolicy.LAZY_CACHED:
            st_key = ("read_lazy", inv_evs)
            rate = lazy_miss_rate(freq.invalidation_rate(inv_evs), freq.read_rate)
        else:
            st_key = ("read_deferred",)
            rate = freq.read_rate
        _walk_to_extrema([o.node_id], st_key, rate)

    # 2) Internal dependencies (stateful ops, sample_on, latest_ref source, mat/inc targets)
    for nid in live_nodes:
        n = nmap[nid]
        if n.op in _STATEFUL_OPS or n.op == "sample_on" or nid in stored_stop_nodes:
            trig_ev = n.trigger_event
            if trig_ev is not None:
                rate = freq.event_rates.get(trig_ev, 0.0)
                _walk_to_extrema([e.node_id for e in n.inputs], ("internal", trig_ev), rate)
        elif n.op == "latest_ref" and n.inputs:
            src_node = nmap[n.inputs[0].node_id]
            trig_ev = src_node.trigger_event
            if trig_ev is not None:
                rate = freq.event_rates.get(trig_ev, 0.0)
                _walk_to_extrema([src_node.node_id], ("internal", trig_ev), rate)

    return {nid: sum(stage_map.values()) for nid, stage_map in stages_by_ext.items()}


def _select_extrema_physical_mode(
    w_list: Tuple[int, ...],
    eval_freqs: Tuple[float, ...],
    u_rate: float,
) -> Tuple[str, Dict[str, Any]]:
    """3-way static cost competition for multi-window rolling extrema on the same stream:
      - 'independent': M independent MonoDeque<W_k, IsMin>
      - 'shared_cursor': 1 SharedMonoDequeCursor<WMax, IsMin, M>
      - 'shared_search': 1 MonoDeque<WMax, IsMin> + value_for_window() on shorter windows
    """
    m = len(w_list)
    w_max = w_list[-1]
    b_indep = sum(16 * (w + 1) + 8 for w in w_list)
    b_cursor = ((16 * (w_max + 1) + 8 + 4 * m + 7) // 8) * 8
    b_search = 16 * (w_max + 1) + 8

    q_all = sum(eval_freqs)
    q_max = eval_freqs[-1]
    q_short = sum(eval_freqs[:-1])

    # Hardware-calibrated relative per-event cycle costs (aligned with independent PoC & W_COMP):
    # - Single MonoDeque::push ~ 10 cycles; short-window value_for_window() search ~ 22 cycles.
    # - SharedMonoDequeCursor pays 1 push + M cursor updates + loop/register overhead (~3.0).
    # - Mild 0.15 cycle/KB footprint term differentiates equal-compute states without dominating.
    cost_indep = u_rate * (m * 10.0) + q_all * 1.5 + 0.15 * (b_indep / 1024.0)
    cost_cursor = u_rate * (10.0 + m * 6.5 + 3.0) + q_all * 1.8 + 0.15 * (b_cursor / 1024.0)
    cost_search = u_rate * 10.0 + q_max * 1.5 + q_short * 22.0 + 0.15 * (b_search / 1024.0)

    candidates = [
        ("independent", cost_indep),
        ("shared_cursor", cost_cursor),
        ("shared_search", cost_search),
    ]
    best_mode, _ = min(candidates, key=lambda kv: kv[1])
    detail = {
        "mode": best_mode,
        "u_rate": round(u_rate, 6),
        "eval_freqs": tuple(round(q, 6) for q in eval_freqs),
        "cost_indep": round(cost_indep, 4),
        "cost_cursor": round(cost_cursor, 4),
        "cost_search": round(cost_search, 4),
        "bytes_indep": b_indep,
        "bytes_cursor": b_cursor,
        "bytes_search": b_search,
    }
    return best_mode, detail


def plan_kernel(
    ir: IRGraph,
    run_optimize: bool = True,
    *,
    _merge_event_presence: bool = True,
    enable_incremental: bool = False,
    force_inc_diff: bool = False,
    enable_static_mat: bool = False,
    enable_output_reuse: bool = False,
    enable_shared_extrema: bool = False,
    simd_policy: SimdPolicy = SimdPolicy.OFF,
    simd_min_windows: int = 4,
) -> KernelPlan:
    """Build a deterministic physical state and execution plan from an IRGraph."""
    if simd_min_windows < 1:
        raise SemanticError(f"simd_min_windows must be >= 1, got {simd_min_windows}.")
    verify_ir(ir)
    opt_stats: Optional[OptimizationStats] = None
    work_ir = ir
    if run_optimize:
        opt_res = optimize_ir(ir)
        work_ir = opt_res.ir
        opt_stats = opt_res.stats

    dep = analyze_event_dependencies(work_ir)
    inc_mat = build_incremental_and_mat_plan(
        work_ir,
        dep,
        enable_incremental=enable_incremental,
        force_inc_diff=force_inc_diff,
        enable_static_mat=enable_static_mat,
    )
    eff_policy: Dict[str, ReadPolicy] = inc_mat.resolved_policies
    eliminated_sum_nodes: Set[int] = inc_mat.eliminated_rolling_sum_nodes()
    nmap = work_ir.node_map()

    # Determine hot events generically from optional expected_freq (never hardcoding names)
    freqs = {ev.name: ev.expected_freq for ev in work_ir.events}
    known_freqs = [f for f in freqs.values() if f is not None]
    if len(known_freqs) >= 2:
        avg_f = sum(known_freqs) / len(known_freqs)
        hot_events = {ev.name for ev in work_ir.events if (ev.expected_freq or 0.0) >= avg_f}
    else:
        # Conservative default when no frequency hints distinguish events: all scalar states hot
        hot_events = {ev.name for ev in work_ir.events}

    # Live nodes reachable from outputs
    live_nodes: Set[int] = set()
    st_stack = [o.node_id for o in work_ir.outputs]
    while st_stack:
        nid = st_stack.pop()
        if nid in live_nodes:
            continue
        live_nodes.add(nid)
        for edge in nmap[nid].inputs:
            if edge.node_id not in live_nodes:
                st_stack.append(edge.node_id)

    states: List[PhysicalState] = []
    node_bindings: Dict[int, NodeBinding] = {}
    limitations: List[str] = [
        "External finite inputs do not guarantee finite derived expressions (e.g. division by zero or overflow); "
        "missing_semantics tracks cross-event source absence only, not a complete proof against all runtime NaNs.",
        "Structural resource stats reflect logical-to-physical state sharing only; C++ Codegen and runtime "
        "performance measurements are not part of Step 6.3.",
    ]

    # Track EMA missing-input boundary note (do NOT silently substitute 0.0)
    for n in work_ir.nodes:
        if n.node_id in live_nodes and n.op == "ema":
            src = nmap[n.inputs[0].node_id]
            if src.missing_semantics is not None:
                limitations.append(
                    f"EMA node n{n.node_id} consumes potentially missing input n{src.node_id} "
                    f"({src.missing_semantics}); preserves NaN contract without substituting 0.0 or skipping."
                )

    # ------------------------------------------------------------------
    # 1. Shared Window Families, Cursors, RingBuffers, and Missing Rings
    # ------------------------------------------------------------------
    wf_by_id = {wf.family_id: wf for wf in work_ir.window_families}
    live_roll_by_wf: Dict[int, List[IRNode]] = {}
    for n in work_ir.nodes:
        if n.node_id in live_nodes and n.op in ROLLING_OPS:
            assert n.window_family_id is not None
            live_roll_by_wf.setdefault(n.window_family_id, []).append(n)

    wf_plans: List[WindowFamilyPlan] = []
    wf_cursor_id: Dict[int, str] = {}
    wf_cursor_cap: Dict[int, int] = {}
    # (family_id, input_node_id) -> ring_buffer_state_id
    ring_buf_map: Dict[Tuple[int, int], str] = {}
    ring_buf_cap: Dict[Tuple[int, int], int] = {}
    ring_buf_idx_mode: Dict[Tuple[int, int], str] = {}
    # (family_id, input_node_id) -> nan_ring_state_id
    nan_ring_map: Dict[Tuple[int, int], str] = {}
    nan_ring_cap: Dict[Tuple[int, int], int] = {}
    nan_ring_idx_mode: Dict[Tuple[int, int], str] = {}

    for wf_decl in work_ir.window_families:
        fid = wf_decl.family_id
        roll_nodes = live_roll_by_wf.get(fid, [])
        if not roll_nodes:
            # Unused window family produces ZERO physical states
            continue

        live_wins = tuple(sorted({n.window_size for n in roll_nodes if n.window_size is not None}))
        max_live_w = max(live_wins)
        cid = f"wf{fid}_cursor"
        wf_cursor_id[fid] = cid
        wf_cursor_cap[fid] = max_live_w
        states.append(
            PhysicalState(
                state_id=cid,
                kind="ring_cursor",
                cpp_type=f"ik::runtime::RingCursor<{max_live_w}>",
                owner_event=wf_decl.event_name,
                layout_region=_decide_layout_region(work_ir.layout, "ring_cursor", wf_decl.event_name, hot_events),
                family_id=fid,
                capacity=max_live_w,
            )
        )

        # Group required numeric ring buffer capacities by (family_id, input_node_id)
        # ONLY ops in _HISTORY_STAT_OPS need numeric RingBuffer (count & min/max do NOT!)
        num_ring_max_w: Dict[int, int] = {}
        # Missing-mask ring needed for ANY rolling op (including min/max!) whose input has missing_semantics
        nan_ring_max_w: Dict[int, int] = {}

        for rn in roll_nodes:
            if not rn.inputs:
                continue
            inp_id = rn.inputs[0].node_id
            w = rn.window_size or 1
            if rn.op in _HISTORY_STAT_OPS:
                num_ring_max_w[inp_id] = max(num_ring_max_w.get(inp_id, 0), w)
            if rn.op != "rolling_count" and nmap[inp_id].missing_semantics is not None:
                nan_ring_max_w[inp_id] = max(nan_ring_max_w.get(inp_id, 0), w)

        wf_ring_ids: List[str] = []
        for inp_id in sorted(num_ring_max_w):
            cap = num_ring_max_w[inp_id]
            idx_mode = "cursor_direct" if cap == max_live_w else "count_modulo"
            rid = f"wf{fid}_ring_n{inp_id}"
            ring_buf_map[(fid, inp_id)] = rid
            ring_buf_cap[(fid, inp_id)] = cap
            ring_buf_idx_mode[(fid, inp_id)] = idx_mode
            wf_ring_ids.append(rid)
            states.append(
                PhysicalState(
                    state_id=rid,
                    kind="ring_buffer",
                    cpp_type=f"ik::runtime::RingBuffer<double, {cap}>",
                    owner_event=wf_decl.event_name,
                    layout_region=_decide_layout_region(work_ir.layout, "ring_buffer", wf_decl.event_name, hot_events),
                    family_id=fid,
                    capacity=cap,
                    index_mode=idx_mode,
                    source_node_id=inp_id,
                )
            )

        wf_nan_ring_ids: List[str] = []
        for inp_id in sorted(nan_ring_max_w):
            cap = nan_ring_max_w[inp_id]
            idx_mode = "cursor_direct" if cap == max_live_w else "count_modulo"
            nrid = f"wf{fid}_nan_ring_n{inp_id}"
            nan_ring_map[(fid, inp_id)] = nrid
            nan_ring_cap[(fid, inp_id)] = cap
            nan_ring_idx_mode[(fid, inp_id)] = idx_mode
            wf_nan_ring_ids.append(nrid)
            states.append(
                PhysicalState(
                    state_id=nrid,
                    kind="nan_ring_buffer",
                    cpp_type=f"ik::runtime::RingBuffer<uint8_t, {cap}>",
                    owner_event=wf_decl.event_name,
                    layout_region=_decide_layout_region(work_ir.layout, "nan_ring_buffer", wf_decl.event_name, hot_events),
                    family_id=fid,
                    capacity=cap,
                    index_mode=idx_mode,
                    source_node_id=inp_id,
                )
            )

        wf_plans.append(
            WindowFamilyPlan(
                family_id=fid,
                event_name=wf_decl.event_name,
                declared_windows=wf_decl.windows,
                live_windows=live_wins,
                cursor_state_id=cid,
                cursor_capacity=max_live_w,
                ring_buffer_ids=tuple(wf_ring_ids),
                nan_ring_buffer_ids=tuple(wf_nan_ring_ids),
            )
        )

    # ------------------------------------------------------------------
    # 2. Shared Statistical States & RollingNanMasks
    # ------------------------------------------------------------------
    # Group history stats by (family_id, input_node_id, window_size)
    hist_groups: Dict[Tuple[int, int, int], List[IRNode]] = {}
    extrema_groups: Dict[Tuple[int, int, int, str], IRNode] = {}
    ema_groups: Dict[Tuple[str, int, float], List[IRNode]] = {}
    nan_mask_map: Dict[Tuple[int, int, int], str] = {}

    independent_stat_count = 0
    independent_cursor_count = 0
    independent_ring_count = 0
    independent_ring_cap_total = 0

    for n in work_ir.nodes:
        if n.node_id not in live_nodes:
            continue
        if n.op in ROLLING_OPS:
            assert n.window_family_id is not None and n.window_size is not None
            fid, w = n.window_family_id, n.window_size
            independent_cursor_count += 1
            if n.op in _HISTORY_STAT_OPS:
                inp_id = n.inputs[0].node_id
                independent_ring_count += 1
                independent_ring_cap_total += w
                independent_stat_count += 1
                hist_groups.setdefault((fid, inp_id, w), []).append(n)
            elif n.op in _EXTREMA_OPS:
                inp_id = n.inputs[0].node_id
                independent_stat_count += 1
                extrema_groups[(fid, inp_id, w, n.op)] = n
            elif n.op == "rolling_count":
                # Zero extra state: reads shared cursor.count -> min(count, w)
                node_bindings[n.node_id] = NodeBinding(
                    node_id=n.node_id,
                    op=n.op,
                    state_id=wf_cursor_id[fid],
                    read_expr_kind="window_count",
                    cursor_state_id=wf_cursor_id[fid],
                    window_size=w,
                )
        elif n.op == "ema":
            assert n.trigger_event is not None
            inp_id = n.inputs[0].node_id
            alpha = float(n.params_dict()["alpha"])
            independent_stat_count += 1
            ema_groups.setdefault((n.trigger_event, inp_id, alpha), []).append(n)

    def ensure_nan_mask(fid: int, inp_id: int, w: int) -> Optional[str]:
        if (fid, inp_id) not in nan_ring_map:
            return None
        key = (fid, inp_id, w)
        if key not in nan_mask_map:
            mid = f"wf{fid}_nan_mask_n{inp_id}_w{w}"
            nan_mask_map[key] = mid
            ev_name = wf_by_id[fid].event_name
            states.append(
                PhysicalState(
                    state_id=mid,
                    kind="rolling_nan_mask",
                    cpp_type="ik::runtime::RollingNanMask",
                    owner_event=ev_name,
                    layout_region=_decide_layout_region(work_ir.layout, "rolling_nan_mask", ev_name, hot_events),
                    family_id=fid,
                    window_size=w,
                    source_node_id=inp_id,
                )
            )
        return nan_mask_map[key]

    planned_stat_states = 0
    # Track physical stat updates per event for execution plan
    stat_update_specs: Dict[str, List[Dict[str, Any]]] = {ev.name: [] for ev in work_ir.events}

    # 2a) History-backed stats (Conservative rule: Sum -> RollingSum; Mean+Var/Std -> ShiftedMoments; standalone Mean -> RollingSum)
    for (fid, inp_id, w), nodes_in_grp in sorted(hist_groups.items()):
        ev_name = wf_by_id[fid].event_name
        ops_present = {x.op for x in nodes_in_grp}
        has_moments = bool(ops_present & _MOMENT_OPS)
        has_sum = "rolling_sum" in ops_present
        has_mean = "rolling_mean" in ops_present
        nmask_id = ensure_nan_mask(fid, inp_id, w)

        moments_id: Optional[str] = None
        sum_id: Optional[str] = None

        if has_moments:
            moments_id = f"wf{fid}_mom_n{inp_id}_w{w}"
            planned_stat_states += 1
            states.append(
                PhysicalState(
                    state_id=moments_id,
                    kind="shifted_moments",
                    cpp_type="ik::runtime::ShiftedMoments",
                    owner_event=ev_name,
                    layout_region=_decide_layout_region(work_ir.layout, "shifted_moments", ev_name, hot_events),
                    family_id=fid,
                    window_size=w,
                    source_node_id=inp_id,
                    params=(("exact_zero_guard", True), ("periodic_reanchor", False)),
                )
            )
            stat_update_specs[ev_name].append({
                "state_id": moments_id,
                "kind": "shifted_moments",
                "family_id": fid,
                "input_node_id": inp_id,
                "window_size": w,
                "ring_id": ring_buf_map[(fid, inp_id)],
                "nan_mask_id": nmask_id,
                "nan_guard_rule": "sub_zero_if_missing" if nmask_id else "direct",
            })

        if has_sum or (has_mean and not has_moments):
            non_elim_sums = [x for x in nodes_in_grp if x.op == "rolling_sum" and x.node_id not in eliminated_sum_nodes]
            need_indep_sum = bool(non_elim_sums) or (has_mean and not has_moments)
            if need_indep_sum:
                sum_id = f"wf{fid}_sum_n{inp_id}_w{w}"
                planned_stat_states += 1
                states.append(
                    PhysicalState(
                        state_id=sum_id,
                        kind="rolling_sum",
                        cpp_type="ik::runtime::RollingSum",
                        owner_event=ev_name,
                        layout_region=_decide_layout_region(work_ir.layout, "rolling_sum", ev_name, hot_events),
                        family_id=fid,
                        window_size=w,
                        source_node_id=inp_id,
                    )
                )
                stat_update_specs[ev_name].append({
                    "state_id": sum_id,
                    "kind": "rolling_sum",
                    "family_id": fid,
                    "input_node_id": inp_id,
                    "window_size": w,
                    "ring_id": ring_buf_map[(fid, inp_id)],
                    "nan_mask_id": nmask_id,
                    "nan_guard_rule": "sub_zero_if_missing" if nmask_id else "direct",
                })

        for rn in nodes_in_grp:
            if rn.op == "rolling_sum":
                if sum_id is not None:
                    node_bindings[rn.node_id] = NodeBinding(
                        rn.node_id, rn.op, sum_id, "sum_value", nmask_id, wf_cursor_id[fid], w
                    )
            elif rn.op == "rolling_mean":
                if moments_id is not None:
                    node_bindings[rn.node_id] = NodeBinding(
                        rn.node_id, rn.op, moments_id, "moments_mean", nmask_id, wf_cursor_id[fid], w
                    )
                else:
                    assert sum_id is not None
                    node_bindings[rn.node_id] = NodeBinding(
                        rn.node_id, rn.op, sum_id, "sum_mean", nmask_id, wf_cursor_id[fid], w
                    )
            elif rn.op == "rolling_variance":
                assert moments_id is not None
                node_bindings[rn.node_id] = NodeBinding(
                    rn.node_id, rn.op, moments_id, "moments_var", nmask_id, wf_cursor_id[fid], w
                )
            elif rn.op == "rolling_stddev":
                assert moments_id is not None
                node_bindings[rn.node_id] = NodeBinding(
                    rn.node_id, rn.op, moments_id, "moments_std", nmask_id, wf_cursor_id[fid], w
                )

    # 2b) Extrema (3-way competition: independent MonoDeque vs SharedMonoDequeCursor vs SharedMonoDequeSearch)
    #     - No numeric RingBuffer; optional nan_ring + RollingNanMask per window if input may be missing.
    extrema_by_stream: Dict[Tuple[int, int, str], List[Tuple[int, IRNode]]] = {}
    for (fid, inp_id, w, op), rn in sorted(extrema_groups.items()):
        extrema_by_stream.setdefault((fid, inp_id, op), []).append((w, rn))

    extrema_eval_freqs = (
        _estimate_extrema_eval_freqs(work_ir, live_nodes, nmap, dep, eff_policy, inc_mat)
        if enable_shared_extrema and extrema_by_stream
        else {}
    )

    for (fid, inp_id, op), win_nodes in sorted(extrema_by_stream.items()):
        win_nodes.sort(key=lambda pair: pair[0])
        ev_name = wf_by_id[fid].event_name
        is_min = op == "rolling_min"
        dir_tag = "min" if is_min else "max"

        selected_mode = "independent"
        sel_detail: Optional[Dict[str, Any]] = None
        if enable_shared_extrema and len(win_nodes) >= 2:
            w_list = tuple(w for w, _ in win_nodes)
            ev_freqs = tuple(extrema_eval_freqs.get(rn.node_id, 0.0) for _, rn in win_nodes)
            u_ev = inc_mat.freq_profile.event_rates.get(ev_name, 0.0)
            selected_mode, sel_detail = _select_extrema_physical_mode(w_list, ev_freqs, u_ev)

        if selected_mode in ("shared_search", "shared_cursor"):
            w_list = tuple(w for w, _ in win_nodes)
            w_max = w_list[-1]
            # Collect per-window nan_masks (each shorter window keeps its exact missing-value recovery)
            win_nmasks: List[Tuple[int, Optional[str]]] = [(w, ensure_nan_mask(fid, inp_id, w)) for w, _ in win_nodes]
            any_nmask = any(nm is not None for _, nm in win_nmasks)
            if selected_mode == "shared_search":
                did = f"wf{fid}_{dir_tag}_shared_n{inp_id}_w{w_max}"
                planned_stat_states += 1
                states.append(
                    PhysicalState(
                        state_id=did,
                        kind="mono_deque",
                        cpp_type=f"ik::runtime::MonoDeque<{w_max}, {'true' if is_min else 'false'}>",
                        owner_event=ev_name,
                        layout_region=_decide_layout_region(work_ir.layout, "mono_deque", ev_name, hot_events),
                        family_id=fid,
                        window_size=w_max,
                        source_node_id=inp_id,
                        params=(
                            ("shared_windows", w_list),
                            ("shared_mode", "search"),
                            ("selection_detail", tuple(sorted(sel_detail.items())) if sel_detail else ()),
                        ),
                    )
                )
                stat_update_specs[ev_name].append({
                    "state_id": did,
                    "kind": "mono_deque",
                    "family_id": fid,
                    "input_node_id": inp_id,
                    "window_size": w_max,
                    "nan_mask_id": win_nmasks[-1][1],
                    "extra_nan_masks": tuple((w, nm) for w, nm in win_nmasks if nm is not None),
                    "nan_guard_rule": "sub_zero_push_continuous_seq_with_nan_mask" if any_nmask else "direct_seq_push",
                })
                for (w, rn), (_, nmask_id) in zip(win_nodes, win_nmasks):
                    rkind = "deque_value" if w == w_max else "deque_window_search"
                    node_bindings[rn.node_id] = NodeBinding(
                        rn.node_id, rn.op, did, rkind, nmask_id, wf_cursor_id[fid], w
                    )
            else:
                m_cnt = len(w_list)
                did = f"wf{fid}_{dir_tag}_shared_cur_n{inp_id}_w{w_max}"
                planned_stat_states += 1
                states.append(
                    PhysicalState(
                        state_id=did,
                        kind="shared_mono_deque_cursor",
                        cpp_type=f"ik::runtime::SharedMonoDequeCursor<{w_max}, {'true' if is_min else 'false'}, {m_cnt}>",
                        owner_event=ev_name,
                        layout_region=_decide_layout_region(work_ir.layout, "mono_deque", ev_name, hot_events),
                        family_id=fid,
                        window_size=w_max,
                        source_node_id=inp_id,
                        params=(
                            ("shared_windows", w_list),
                            ("num_windows", m_cnt),
                            ("shared_mode", "cursor"),
                            ("selection_detail", tuple(sorted(sel_detail.items())) if sel_detail else ()),
                        ),
                    )
                )
                stat_update_specs[ev_name].append({
                    "state_id": did,
                    "kind": "shared_mono_deque_cursor",
                    "family_id": fid,
                    "input_node_id": inp_id,
                    "window_size": w_max,
                    "shared_windows": w_list,
                    "nan_mask_id": win_nmasks[-1][1],
                    "extra_nan_masks": tuple((w, nm) for w, nm in win_nmasks if nm is not None),
                    "nan_guard_rule": "sub_zero_push_continuous_seq_with_nan_mask" if any_nmask else "direct_seq_push",
                })
                for k_idx, ((w, rn), (_, nmask_id)) in enumerate(zip(win_nodes, win_nmasks)):
                    node_bindings[rn.node_id] = NodeBinding(
                        rn.node_id, rn.op, did, f"shared_deque_cursor_val:{k_idx}", nmask_id, wf_cursor_id[fid], w
                    )
        else:
            ind_params: Tuple[Tuple[str, Any], ...] = (
                (("shared_mode", "independent"), ("selection_detail", tuple(sorted(sel_detail.items()))))
                if sel_detail is not None
                else ()
            )
            for w, rn in win_nodes:
                did = f"wf{fid}_{dir_tag}_n{inp_id}_w{w}"
                nmask_id = ensure_nan_mask(fid, inp_id, w)
                planned_stat_states += 1
                states.append(
                    PhysicalState(
                        state_id=did,
                        kind="mono_deque",
                        cpp_type=f"ik::runtime::MonoDeque<{w}, {'true' if is_min else 'false'}>",
                        owner_event=ev_name,
                        layout_region=_decide_layout_region(work_ir.layout, "mono_deque", ev_name, hot_events),
                        family_id=fid,
                        window_size=w,
                        source_node_id=inp_id,
                        params=ind_params,
                    )
                )
                stat_update_specs[ev_name].append({
                    "state_id": did,
                    "kind": "mono_deque",
                    "family_id": fid,
                    "input_node_id": inp_id,
                    "window_size": w,
                    "nan_mask_id": nmask_id,
                    "nan_guard_rule": "sub_zero_push_continuous_seq_with_nan_mask" if nmask_id else "direct_seq_push",
                })
                node_bindings[rn.node_id] = NodeBinding(
                    rn.node_id, rn.op, did, "deque_value", nmask_id, wf_cursor_id[fid], w
                )

    # 2c) EMA states
    ema_spec_by_node: Dict[int, Dict[str, Any]] = {}
    for (ev_name, inp_id, alpha), ema_nodes in sorted(ema_groups.items()):
        eid = f"ema_{ev_name}_n{inp_id}_{len(states)}"
        planned_stat_states += 1
        states.append(
            PhysicalState(
                state_id=eid,
                kind="ema",
                cpp_type="ik::runtime::EmaState",
                owner_event=ev_name,
                layout_region=_decide_layout_region(work_ir.layout, "ema", ev_name, hot_events),
                source_node_id=inp_id,
                params=(("alpha", alpha),),
            )
        )
        spec = {
            "state_id": eid,
            "kind": "ema",
            "input_node_id": inp_id,
            "alpha": alpha,
        }
        stat_update_specs[ev_name].append(spec)
        for en in ema_nodes:
            node_bindings[en.node_id] = NodeBinding(en.node_id, en.op, eid, "ema_value")
            ema_spec_by_node[en.node_id] = spec

    # 2d) Joint rolling-sum linear accumulators, DAG finite-diff states, and static materialization slots
    for jspec in inc_mat.joint_rolling_specs:
        planned_stat_states += 1
        fid = jspec.window_family_id
        term_nan_masks: List[str] = []
        term_details: List[Tuple[float, int, int, str, Optional[str]]] = []
        for t in jspec.terms:
            nmask_id = ensure_nan_mask(fid, t.input_node_id, t.window_size)
            if nmask_id is not None and nmask_id not in term_nan_masks:
                term_nan_masks.append(nmask_id)
            term_details.append((t.coeff, t.input_node_id, t.window_size, ring_buf_map[(fid, t.input_node_id)], nmask_id))
        states.append(
            PhysicalState(
                state_id=jspec.state_id,
                kind="joint_rolling_sum",
                cpp_type="double",
                owner_event=jspec.event_name,
                layout_region=_decide_layout_region(work_ir.layout, "rolling_sum", jspec.event_name, hot_events),
                family_id=fid,
                window_size=jspec.max_window,
                source_node_id=jspec.target_node_id,
                params=(
                    ("terms", tuple(term_details)),
                    ("nan_masks", tuple(term_nan_masks)),
                ),
            )
        )
        stat_update_specs[jspec.event_name].append({
            "state_id": jspec.state_id,
            "kind": "joint_rolling_sum",
            "family_id": fid,
            "window_size": jspec.max_window,
            "terms": tuple(term_details),
            "nan_masks": tuple(term_nan_masks),
        })
        node_bindings[jspec.target_node_id] = NodeBinding(
            jspec.target_node_id,
            nmap[jspec.target_node_id].op,
            jspec.state_id,
            "joint_rolling_sum",
            ",".join(term_nan_masks) if term_nan_masks else None,
            wf_cursor_id[fid],
            jspec.max_window,
        )

    for ispec in inc_mat.inc_diff_specs:
        planned_stat_states += 1
        states.append(
            PhysicalState(
                state_id=ispec.state_id,
                kind="inc_diff_state",
                cpp_type="struct { double value = ik::runtime::kQuietNaN; bool initialized = false; }",
                owner_event=ispec.event_name,
                layout_region=_decide_layout_region(work_ir.layout, "eager_out_slot", ispec.event_name, hot_events),
                source_node_id=ispec.target_node_id,
            )
        )
        for onid, osid in ispec.old_slot_ids:
            states.append(
                PhysicalState(
                    state_id=osid,
                    kind="inc_old_slot",
                    cpp_type="double",
                    owner_event=ispec.event_name,
                    layout_region=_decide_layout_region(work_ir.layout, "eager_out_slot", ispec.event_name, hot_events),
                    source_node_id=onid,
                )
            )
        node_bindings[ispec.target_node_id] = NodeBinding(
            ispec.target_node_id,
            nmap[ispec.target_node_id].op,
            ispec.state_id,
            "inc_diff_val",
        )

    for mspec in inc_mat.mat_slot_specs:
        states.append(
            PhysicalState(
                state_id=mspec.state_id,
                kind="mat_slot",
                cpp_type="double",
                owner_event=mspec.owner_event,
                layout_region=_decide_layout_region(work_ir.layout, "eager_out_slot", mspec.owner_event, hot_events),
                source_node_id=mspec.node_id,
            )
        )
        node_bindings[mspec.node_id] = NodeBinding(
            mspec.node_id,
            nmap[mspec.node_id].op,
            mspec.state_id,
            "mat_slot_val",
        )

    # ------------------------------------------------------------------
    # 3. Passive Sources, Event Snapshots, and Persisted Fields (Deferred & LazyCached)
    # ------------------------------------------------------------------
    passive_slot_by_src: Dict[int, str] = {}
    for pinfo in dep.passive_sources:
        sid = pinfo.source_node_id
        if sid not in passive_slot_by_src:
            slot_id = f"latest_src_n{sid}"
            passive_slot_by_src[sid] = slot_id
            states.append(
                PhysicalState(
                    state_id=slot_id,
                    kind="passive_source",
                    cpp_type="struct { bool has_value = false; double value = kQuietNaN; }",
                    owner_event=pinfo.source_event,
                    layout_region=_decide_layout_region(work_ir.layout, "passive_source", pinfo.source_event, hot_events),
                    source_node_id=sid,
                    params=(("tracks_presence", True), ("missing_semantics", pinfo.missing_semantics)),
                )
            )
        node_bindings[pinfo.latest_node_id] = NodeBinding(
            pinfo.latest_node_id, "latest_ref", passive_slot_by_src[sid], "passive_val"
        )

    # Identify nodes read during Read phase (for Deferred & LazyCached outputs, plus
    # multi-event Eager outputs whose materialization may read persisted slots across legal
    # passive/snapshot/stateful boundaries without relaxing IR cross-event rules).
    read_phase_roots: Set[int] = {
        o.node_id
        for o in work_ir.outputs
        if eff_policy[o.name] in (ReadPolicy.DEFERRED, ReadPolicy.LAZY_CACHED)
        or (eff_policy[o.name] == ReadPolicy.EAGER and len(dep.output_invalidation_events[o.name]) > 1)
    }
    # Walk backwards from read_phase_roots stopping at stateful ops, passive sources, or snapshots
    persisted_field_slots: Dict[int, str] = {}
    snapshot_slots: Dict[int, str] = {}

    def walk_read_deps(nid: int, visited: Set[int]) -> None:
        if nid in visited:
            return
        visited.add(nid)
        n = nmap[nid]
        if nid in node_bindings or n.op == "const":
            return
        # If this stateless node captures a passive latest_ref snapshot (must_eager on its event),
        # it MUST be persisted as a SnapshotSlot on event arrival so Read does NOT re-sample!
        if n.trigger_event is not None and nid in dep.must_eager_on_event.get(n.trigger_event, ()):
            if n.op == "field":
                if nid not in persisted_field_slots:
                    fslot = f"field_{n.trigger_event}_{n.params_dict()['field']}"
                    persisted_field_slots[nid] = fslot
                    cpp_t = "int8_t" if n.dtype == DType.INT8 else "double"
                    states.append(
                        PhysicalState(
                            state_id=fslot,
                            kind="field_slot",
                            cpp_type=f"struct {{ bool has_value = false; {cpp_t} value = 0; }}",
                            owner_event=n.trigger_event,
                            layout_region=_decide_layout_region(work_ir.layout, "field_slot", n.trigger_event, hot_events),
                            source_node_id=nid,
                        )
                    )
                node_bindings[nid] = NodeBinding(nid, n.op, persisted_field_slots[nid], "field_val")
                return
            if nid in passive_slot_by_src:
                node_bindings[nid] = NodeBinding(nid, n.op, passive_slot_by_src[nid], "passive_val")
                return
            if nid not in snapshot_slots:
                sslot = f"snap_{n.trigger_event}_n{nid}"
                snapshot_slots[nid] = sslot
                states.append(
                    PhysicalState(
                        state_id=sslot,
                        kind="snapshot_slot",
                        cpp_type="double",
                        owner_event=n.trigger_event,
                        layout_region=_decide_layout_region(work_ir.layout, "snapshot_slot", n.trigger_event, hot_events),
                        source_node_id=nid,
                        params=(("init_value", "NaN"),),
                    )
                )
            node_bindings[nid] = NodeBinding(nid, n.op, snapshot_slots[nid], "snapshot_val")
            return

        if n.op == "field":
            if nid not in persisted_field_slots:
                fslot = f"field_{n.trigger_event}_{n.params_dict()['field']}"
                persisted_field_slots[nid] = fslot
                cpp_t = "int8_t" if n.dtype == DType.INT8 else "double"
                states.append(
                    PhysicalState(
                        state_id=fslot,
                        kind="field_slot",
                        cpp_type=f"struct {{ bool has_value = false; {cpp_t} value = 0; }}",
                        owner_event=n.trigger_event,
                        layout_region=_decide_layout_region(work_ir.layout, "field_slot", n.trigger_event, hot_events),
                        source_node_id=nid,
                    )
                )
            node_bindings[nid] = NodeBinding(nid, n.op, persisted_field_slots[nid], "field_val")
            return

        # Pure stateless deferrable expression: bind inline and inspect its active inputs
        node_bindings[nid] = NodeBinding(nid, n.op, None, "inline_expr")
        for e in n.inputs:
            walk_read_deps(e.node_id, visited)

    seen_read: Set[int] = set()
    for root_id in sorted(read_phase_roots):
        walk_read_deps(root_id, seen_read)

    # Step 8 (P0-2): Merge per-field (and provably safe cross-event passive_source)
    # presence flags into a single per-event `has_ev_<event>` bool state.
    event_presence_slot: Dict[str, str] = {}
    if _merge_event_presence:
        pinfo_by_src: Dict[int, List[Any]] = {}
        for pinfo in dep.passive_sources:
            pinfo_by_src.setdefault(pinfo.source_node_id, []).append(pinfo)

        def _passive_source_safe_to_merge(st: PhysicalState, target_region: str) -> bool:
            if st.layout_region != target_region or st.source_node_id is None or st.owner_event is None:
                return False
            src_node = nmap[st.source_node_id]
            # Never conflate event arrival with rolling window warmup
            if src_node.op in ROLLING_OPS:
                return False
            # Require strict cross-event consumption (no same-event consumer that could observe
            # pre-update vs post-update publication ordering differences)
            for pi in pinfo_by_src.get(st.source_node_id, ()):
                for cid in pi.consumer_node_ids:
                    if nmap[cid].trigger_event == st.owner_event:
                        return False
            return True

        mergeable_by_ev: Dict[str, List[int]] = {}
        ev_pres_region: Dict[str, str] = {}
        for idx_s, st in enumerate(states):
            if st.owner_event is None:
                continue
            reg = _decide_layout_region(work_ir.layout, "event_presence", st.owner_event, hot_events)
            if st.kind == "field_slot" and st.layout_region == reg:
                mergeable_by_ev.setdefault(st.owner_event, []).append(idx_s)
                ev_pres_region[st.owner_event] = reg
            elif st.kind == "passive_source" and _passive_source_safe_to_merge(st, reg):
                mergeable_by_ev.setdefault(st.owner_event, []).append(idx_s)
                ev_pres_region[st.owner_event] = reg

        for ev_name in sorted(mergeable_by_ev):
            pres_id = f"has_ev_{ev_name}"
            event_presence_slot[ev_name] = pres_id
            states.append(
                PhysicalState(
                    state_id=pres_id,
                    kind="event_presence",
                    cpp_type="bool",
                    owner_event=ev_name,
                    layout_region=ev_pres_region[ev_name],
                )
            )
            for idx_s in mergeable_by_ev[ev_name]:
                st = states[idx_s]
                if st.kind == "field_slot":
                    scalar_t = "int8_t" if "int8_t" in st.cpp_type else "double"
                    states[idx_s] = PhysicalState(
                        state_id=st.state_id,
                        kind=st.kind,
                        cpp_type=scalar_t,
                        owner_event=st.owner_event,
                        layout_region=st.layout_region,
                        source_node_id=st.source_node_id,
                        params=st.params + (("presence_state_id", pres_id),),
                    )
                else:  # passive_source
                    states[idx_s] = PhysicalState(
                        state_id=st.state_id,
                        kind=st.kind,
                        cpp_type="double",
                        owner_event=st.owner_event,
                        layout_region=st.layout_region,
                        source_node_id=st.source_node_id,
                        params=st.params + (("presence_state_id", pres_id),),
                    )

    # ------------------------------------------------------------------
    # 4. Output Policies, Eager Slots, & uint64_t Dirty Bitmask Grouping
    # ------------------------------------------------------------------
    lazy_by_inval: Dict[Tuple[str, ...], List[Any]] = {}
    eager_slot_by_out: Dict[str, str] = {}

    for out in work_ir.outputs:
        inval = dep.output_invalidation_events[out.name]
        pol = eff_policy[out.name]
        if pol == ReadPolicy.LAZY_CACHED:
            lazy_by_inval.setdefault(inval, []).append(out)
        elif pol == ReadPolicy.EAGER:
            eslot = f"eager_out_{out.name}"
            eager_slot_by_out[out.name] = eslot
            owner_ev = inval[0] if len(inval) == 1 else None
            states.append(
                PhysicalState(
                    state_id=eslot,
                    kind="eager_out_slot",
                    cpp_type="double",
                    owner_event=owner_ev,
                    layout_region=_decide_layout_region(work_ir.layout, "eager_out_slot", owner_ev, hot_events),
                    source_node_id=out.node_id,
                    params=(("init_value", _init_semantics_for_output(nmap[out.node_id])),),
                )
            )

    if len(lazy_by_inval) > 64:
        raise SemanticError(
            f"LazyCached invalidation groups ({len(lazy_by_inval)}) exceed uint64_t 64-bit dirty mask limit."
        )

    cache_groups: List[CacheGroupPlan] = []
    event_dirty_masks: Dict[str, int] = {ev.name: 0 for ev in work_ir.events}
    out_to_cache_group: Dict[str, str] = {}

    init_dirty_all = (1 << len(lazy_by_inval)) - 1 if lazy_by_inval else 0
    if lazy_by_inval:
        states.append(
            PhysicalState(
                state_id="dirty_mask",
                kind="dirty_mask",
                cpp_type="uint64_t",
                owner_event=None,
                layout_region=_decide_layout_region(work_ir.layout, "dirty_mask", None, hot_events),
                params=(("initial_dirty", init_dirty_all), ("num_groups", len(lazy_by_inval))),
            )
        )

    for bit_idx, (inval_evs, outs) in enumerate(sorted(lazy_by_inval.items())):
        gid = f"cache_grp_{bit_idx}"
        mask = 1 << bit_idx
        owner_ev = inval_evs[0] if len(inval_evs) == 1 else None
        region = _decide_layout_region(work_ir.layout, "cache_group_buf", owner_ev, hot_events)
        init_vals = tuple((o.name, _init_semantics_for_output(nmap[o.node_id])) for o in outs)
        cache_groups.append(
            CacheGroupPlan(
                group_id=gid,
                bit_index=bit_idx,
                bit_mask=mask,
                invalidation_events=inval_evs,
                output_names=tuple(o.name for o in outs),
                initial_dirty=mask,
                initial_values=init_vals,
                layout_region=region,
            )
        )
        states.append(
            PhysicalState(
                state_id=gid,
                kind="cache_group_buf",
                cpp_type=f"double[{len(outs)}]",
                owner_event=owner_ev,
                layout_region=region,
                params=(("bit_index", bit_idx), ("num_outputs", len(outs))),
            )
        )
        for ev_name in inval_evs:
            event_dirty_masks[ev_name] |= mask
        for o in outs:
            out_to_cache_group[o.name] = gid

    output_plans = tuple(
        OutputPlan(
            name=o.name,
            node_id=o.node_id,
            policy=eff_policy[o.name],
            invalidation_events=dep.output_invalidation_events[o.name],
            init_value_semantics=_init_semantics_for_output(nmap[o.node_id]),
            cache_group_id=out_to_cache_group.get(o.name),
            eager_slot_id=eager_slot_by_out.get(o.name),
        )
        for o in work_ir.outputs
    )

    # Optional output cache reuse map & topological ordering of CacheGroups
    # Rule 3: ensure upstream cached outputs are refreshed BEFORE any downstream consumer reads them.
    output_reuse_entries: List[Tuple[int, str, str, int]] = []
    if enable_output_reuse:
        seen_reuse_nids: Set[int] = set()
        def _is_inline_or_unbound(nid: int) -> bool:
            b = node_bindings.get(nid)
            return b is None or b.read_expr_kind == "inline_expr"

        # Eager outputs first (always fresh after event update)
        for op_plan in output_plans:
            if op_plan.policy == ReadPolicy.EAGER and op_plan.eager_slot_id is not None:
                if op_plan.node_id not in seen_reuse_nids and _is_inline_or_unbound(op_plan.node_id):
                    seen_reuse_nids.add(op_plan.node_id)
                    output_reuse_entries.append((op_plan.node_id, "eager", op_plan.eager_slot_id, 0))
        # LazyCached outputs (safe in read_features once their CacheGroup is refreshed first)
        cg_by_id_tmp = {cg.group_id: cg for cg in cache_groups}
        out_by_name_tmp = {o.name: o for o in output_plans}
        lazy_nid_to_cg: Dict[int, Tuple[str, int]] = {}
        for cg in cache_groups:
            for idx_in_cg, oname in enumerate(cg.output_names):
                onid = out_by_name_tmp[oname].node_id
                if onid not in seen_reuse_nids and _is_inline_or_unbound(onid):
                    seen_reuse_nids.add(onid)
                    lazy_nid_to_cg[onid] = (cg.group_id, idx_in_cg)
                    output_reuse_entries.append((onid, "lazy", cg.group_id, idx_in_cg))

        # Topologically sort cache_groups so if cg_b's outputs reference an output node of cg_a,
        # cg_a is guaranteed to be refreshed before cg_b in read_features().
        if len(cache_groups) > 1 and lazy_nid_to_cg:
            deps_of_cg: Dict[str, Set[str]] = {cg.group_id: set() for cg in cache_groups}

            def _collect_ancestors(root_id: int) -> Set[int]:
                anc: Set[int] = set()
                st = [e.node_id for e in nmap[root_id].inputs]
                while st:
                    c = st.pop()
                    if c in anc:
                        continue
                    anc.add(c)
                    for e in nmap[c].inputs:
                        st.append(e.node_id)
                return anc

            for cg in cache_groups:
                for oname in cg.output_names:
                    onid = out_by_name_tmp[oname].node_id
                    for anc_id in _collect_ancestors(onid):
                        if anc_id in lazy_nid_to_cg:
                            src_cg, _ = lazy_nid_to_cg[anc_id]
                            if src_cg != cg.group_id:
                                deps_of_cg[cg.group_id].add(src_cg)

            # Kahn's topological sort (fallback to original order if cyclic, and strip cyclic reuse)
            ordered_cgs: List[CacheGroupPlan] = []
            remaining_ids = [cg.group_id for cg in cache_groups]
            done_ids: Set[str] = set()
            while remaining_ids:
                progressed = False
                for gid in list(remaining_ids):
                    if deps_of_cg[gid].issubset(done_ids):
                        ordered_cgs.append(cg_by_id_tmp[gid])
                        done_ids.add(gid)
                        remaining_ids.remove(gid)
                        progressed = True
                if not progressed:
                    # Cycle between cache groups: disable lazy reuse to stay 100% safe
                    output_reuse_entries = [e for e in output_reuse_entries if e[1] != "lazy"]
                    ordered_cgs = list(cache_groups)
                    break
            cache_groups = ordered_cgs

    # ------------------------------------------------------------------
    # 5. Per-Event Deterministic Execution Plan (Respecting True Dependencies)
    # ------------------------------------------------------------------
    event_plans: Dict[str, EventExecPlan] = {}
    for ev in work_ir.events:
        ev_name = ev.name
        dom = dep.events[ev_name]
        steps: List[ExecStep] = []

        # Partition event's must_eager nodes into pre-rolling vs post-rolling based on whether
        # they transitively depend on any ROLLING op in this event domain, including same-event
        # passive latest_ref sources (distinct from cross-event trigger/invalidation analysis).
        ev_rolling_set = {nid for nid in dom.live_state_nodes if nmap[nid].op in ROLLING_OPS}
        depends_on_rolling_cache: Dict[int, bool] = {}

        def depends_on_ev_rolling(nid: int) -> bool:
            if nid in depends_on_rolling_cache:
                return depends_on_rolling_cache[nid]
            n = nmap[nid]
            if nid in ev_rolling_set:
                res = True
            else:
                res = False
                for e in n.inputs:
                    child = nmap[e.node_id]
                    if child.trigger_event == ev_name and depends_on_ev_rolling(child.node_id):
                        res = True
                        break
                    if child.op == "latest_ref" and child.source_event == ev_name:
                        src_id = child.inputs[0].node_id
                        if depends_on_ev_rolling(src_id):
                            res = True
                            break
            depends_on_rolling_cache[nid] = res
            return res

        # Phase A1: Mark event presence (if merged) & bind live fields
        if ev_name in event_presence_slot:
            steps.append(ExecStep("mark_event_present", event_presence_slot[ev_name], (("event", ev_name),)))
        for fid_node in dom.live_field_nodes:
            fname = nmap[fid_node].params_dict()["field"]
            persisted = persisted_field_slots.get(fid_node)
            steps.append(
                ExecStep(
                    "bind_field",
                    f"n{fid_node}",
                    (("field", fname), ("persist_slot", persisted)) if persisted else (("field", fname),),
                )
            )
            if fid_node in passive_slot_by_src:
                steps.append(ExecStep("update_passive_source", passive_slot_by_src[fid_node], (("src_node", fid_node),)))

        inc_diff_internal_nodes: Set[int] = set()
        for ispec in inc_mat.inc_diff_specs:
            if ispec.event_name == ev_name:
                inc_diff_internal_nodes.add(ispec.target_node_id)
                for stp in ispec.steps:
                    if stp.op != "leaf":
                        inc_diff_internal_nodes.add(stp.node_id)

        # Phase A2: Pre-rolling temps & independent/chained EMAs in strict IR topological order
        emitted_ema_states: Set[str] = set()
        for nid in dom.must_eager_nodes:
            n = nmap[nid]
            if n.op == "field" or nid in ev_rolling_set or depends_on_ev_rolling(nid):
                continue
            if nid in inc_diff_internal_nodes and nid not in passive_slot_by_src and nid not in snapshot_slots:
                continue
            if n.op == "ema":
                spec = ema_spec_by_node[nid]
                if spec["state_id"] not in emitted_ema_states:
                    emitted_ema_states.add(spec["state_id"])
                    steps.append(
                        ExecStep(
                            "update_stat",
                            spec["state_id"],
                            tuple((k, v) for k, v in spec.items() if k != "state_id" and v is not None),
                        )
                    )
            else:
                steps.append(ExecStep("eval_temp", f"n{nid}", (("op", n.op),)))
            if nid in passive_slot_by_src:
                steps.append(ExecStep("update_passive_source", passive_slot_by_src[nid], (("src_node", nid),)))
            if nid in snapshot_slots:
                steps.append(ExecStep("capture_snapshot", snapshot_slots[nid], (("src_node", nid),)))

        # Phase B: Window families on this event -> strictly: read_evict -> update_stat -> write_ring -> advance_cursor
        ev_wfs = [wfp for wfp in wf_plans if wfp.event_name == ev_name]
        rolling_stats = [s for s in stat_update_specs[ev_name] if s["kind"] != "ema"]

        # B1: Read evicted old samples BEFORE any ring write or cursor advance (deduplicate shared nan_masks)
        evicted_nan_masks: Set[str] = set()
        for spec in rolling_stats:
            if spec["kind"] in ("rolling_sum", "shifted_moments"):
                fid = spec["family_id"]
                inp_id = spec["input_node_id"]
                w = spec["window_size"]
                idx_mode = ring_buf_idx_mode[(fid, inp_id)]
                steps.append(
                    ExecStep(
                        "read_evict",
                        spec["ring_id"],
                        (
                            ("for_stat", spec["state_id"]),
                            ("window", w),
                            ("index_mode", idx_mode),
                            ("buf_cap", ring_buf_cap[(fid, inp_id)]),
                        ),
                    )
                )
            elif spec["kind"] == "joint_rolling_sum":
                fid = spec["family_id"]
                for tidx, (coeff, inp_id, w, ring_id, nmask_id) in enumerate(spec["terms"]):
                    idx_mode = ring_buf_idx_mode[(fid, inp_id)]
                    steps.append(
                        ExecStep(
                            "read_evict",
                            ring_id,
                            (
                                ("for_stat", f"{spec['state_id']}_t{tidx}"),
                                ("window", w),
                                ("index_mode", idx_mode),
                                ("buf_cap", ring_buf_cap[(fid, inp_id)]),
                            ),
                        )
                    )
                    if nmask_id and nmask_id not in evicted_nan_masks:
                        evicted_nan_masks.add(nmask_id)
                        steps.append(
                            ExecStep(
                                "read_evict",
                                nan_ring_map[(fid, inp_id)],
                                (
                                    ("for_nan_mask", nmask_id),
                                    ("window", w),
                                    ("index_mode", nan_ring_idx_mode[(fid, inp_id)]),
                                    ("buf_cap", nan_ring_cap[(fid, inp_id)]),
                                ),
                            )
                        )
            for ew, enm in spec.get("extra_nan_masks", ()):
                if enm and enm not in evicted_nan_masks:
                    evicted_nan_masks.add(enm)
                    fid = spec["family_id"]
                    inp_id = spec["input_node_id"]
                    steps.append(
                        ExecStep(
                            "read_evict",
                            nan_ring_map[(fid, inp_id)],
                            (
                                ("for_nan_mask", enm),
                                ("window", ew),
                                ("index_mode", nan_ring_idx_mode[(fid, inp_id)]),
                                ("buf_cap", nan_ring_cap[(fid, inp_id)]),
                            ),
                        )
                    )
            nmask_id = spec.get("nan_mask_id")
            if nmask_id and nmask_id not in evicted_nan_masks:
                evicted_nan_masks.add(nmask_id)
                fid = spec["family_id"]
                inp_id = spec["input_node_id"]
                w = spec["window_size"]
                steps.append(
                    ExecStep(
                        "read_evict",
                        nan_ring_map[(fid, inp_id)],
                        (
                            ("for_nan_mask", nmask_id),
                            ("window", w),
                            ("index_mode", nan_ring_idx_mode[(fid, inp_id)]),
                            ("buf_cap", nan_ring_cap[(fid, inp_id)]),
                        ),
                    )
                )

        # B2: Update rolling stats (deduplicate shared RollingNanMask updates)
        updated_nan_masks: Set[str] = set()
        for spec in rolling_stats:
            if spec["kind"] == "joint_rolling_sum":
                for _coeff, inp_id, w, _ring_id, nmask in spec["terms"]:
                    if nmask and nmask not in updated_nan_masks:
                        updated_nan_masks.add(nmask)
                        steps.append(
                            ExecStep(
                                "update_stat",
                                nmask,
                                (("kind", "rolling_nan_mask"), ("input_node", inp_id), ("window", w)),
                            )
                        )
                steps.append(
                    ExecStep(
                        "update_stat",
                        spec["state_id"],
                        tuple((k, v) for k, v in spec.items() if k != "state_id" and v is not None),
                    )
                )
                continue
            for ew, enm in spec.get("extra_nan_masks", ()):
                if enm and enm not in updated_nan_masks:
                    updated_nan_masks.add(enm)
                    steps.append(
                        ExecStep(
                            "update_stat",
                            enm,
                            (("kind", "rolling_nan_mask"), ("input_node", spec["input_node_id"]), ("window", ew)),
                        )
                    )
            nmask = spec.get("nan_mask_id")
            if nmask and nmask not in updated_nan_masks:
                updated_nan_masks.add(nmask)
                steps.append(
                    ExecStep(
                        "update_stat",
                        nmask,
                        (("kind", "rolling_nan_mask"), ("input_node", spec["input_node_id"]), ("window", spec["window_size"])),
                    )
                )
            steps.append(
                ExecStep(
                    "update_stat",
                    spec["state_id"],
                    tuple((k, v) for k, v in spec.items() if k != "state_id" and v is not None),
                )
            )

        # B3: Write new samples to shared RingBuffers & nan_rings
        for wfp in ev_wfs:
            for (fid, inp_id), rid in sorted(ring_buf_map.items()):
                if fid == wfp.family_id:
                    steps.append(
                        ExecStep(
                            "write_ring",
                            rid,
                            (
                                ("input_node", inp_id),
                                ("index_mode", ring_buf_idx_mode[(fid, inp_id)]),
                                ("buf_cap", ring_buf_cap[(fid, inp_id)]),
                                ("nan_safe_zero", (fid, inp_id) in nan_ring_map),
                            ),
                        )
                    )
            for (fid, inp_id), nrid in sorted(nan_ring_map.items()):
                if fid == wfp.family_id:
                    steps.append(
                        ExecStep(
                            "write_ring",
                            nrid,
                            (
                                ("input_node", inp_id),
                                ("index_mode", nan_ring_idx_mode[(fid, inp_id)]),
                                ("buf_cap", nan_ring_cap[(fid, inp_id)]),
                            ),
                        )
                    )

        # B4: Advance each live window family's shared cursor ONCE
        for wfp in ev_wfs:
            steps.append(ExecStep("advance_cursor", wfp.cursor_state_id, (("family_id", wfp.family_id),)))

        # Phase C1: Post-rolling passive sources, derived temps, & EMAs in strict IR topological order
        for nid in dom.must_eager_nodes:
            if nid in ev_rolling_set:
                if nid in passive_slot_by_src:
                    steps.append(ExecStep("update_passive_source", passive_slot_by_src[nid], (("src_node", nid),)))
                continue
            if not depends_on_ev_rolling(nid):
                continue
            n = nmap[nid]
            if n.op == "ema":
                spec = ema_spec_by_node[nid]
                if spec["state_id"] not in emitted_ema_states:
                    emitted_ema_states.add(spec["state_id"])
                    steps.append(
                        ExecStep(
                            "update_stat",
                            spec["state_id"],
                            tuple((k, v) for k, v in spec.items() if k != "state_id" and v is not None),
                        )
                    )
            else:
                steps.append(ExecStep("eval_temp", f"n{nid}", (("op", n.op),)))
            if nid in passive_slot_by_src:
                steps.append(ExecStep("update_passive_source", passive_slot_by_src[nid], (("src_node", nid),)))
            if nid in snapshot_slots:
                steps.append(ExecStep("capture_snapshot", snapshot_slots[nid], (("src_node", nid),)))

        # Phase C1b: Static intermediate materialization slots owned by this event (in IR topological order)
        for mspec in sorted(inc_mat.mat_slot_specs, key=lambda m: m.node_id):
            if mspec.owner_event == ev_name:
                steps.append(
                    ExecStep("materialize_mid", mspec.state_id, (("node_id", mspec.node_id),))
                )

        # Phase C1c: General DAG finite-difference incremental state updates owned by this event
        for ispec in sorted(inc_mat.inc_diff_specs, key=lambda x: x.target_node_id):
            if ispec.event_name == ev_name:
                steps.append(
                    ExecStep("update_inc_diff", ispec.state_id, (("target_node", ispec.target_node_id),))
                )

        # Phase C2: Materialize Eager outputs invalidated by this event
        for o in output_plans:
            if o.policy == ReadPolicy.EAGER and ev_name in o.invalidation_events:
                steps.append(
                    ExecStep("materialize_eager", o.eager_slot_id or o.name, (("output", o.name), ("node_id", o.node_id)))
                )

        # Phase C3: Mark LazyCached dirty bitmask for this event
        dmask = event_dirty_masks[ev_name]
        if dmask != 0:
            steps.append(ExecStep("mark_dirty", "dirty_mask", (("or_mask_hex", f"0x{dmask:x}"),)))

        event_plans[ev_name] = EventExecPlan(event_name=ev_name, steps=tuple(steps), dirty_mask_value=dmask)

    # ------------------------------------------------------------------
    # 5b. Optional Cross-Window AVX2 Vector State Planning (default OFF)
    # ------------------------------------------------------------------
    if simd_policy == SimdPolicy.CROSS_WINDOW_AVX2:
        state_by_id: Dict[str, PhysicalState] = {s.state_id: s for s in states}
        # Group independent scalar rolling_sum / shifted_moments update steps by
        # (event, family_id, input_node_id, stat_kind, layout_region, ring_id, cursor_id, index_mode, buf_cap).
        # JointRollingLinearSpec states have kind="joint_rolling_sum" and are naturally preserved.
        vec_groups: Dict[Tuple[Any, ...], List[Tuple[int, str, Dict[str, Any]]]] = {}
        for ev_name, ev_plan in event_plans.items():
            for step_idx, step in enumerate(ev_plan.steps):
                if step.step_kind != "update_stat":
                    continue
                det = dict(step.detail)
                skind = det.get("kind")
                if skind not in ("rolling_sum", "shifted_moments"):
                    continue
                st_obj = state_by_id.get(step.target)
                if st_obj is None:
                    continue
                gkey = (
                    ev_name,
                    st_obj.family_id,
                    det.get("input_node_id"),
                    skind,
                    st_obj.layout_region,
                    det.get("ring_id"),
                    det.get("cursor_id"),
                    det.get("index_mode"),
                    det.get("buf_cap"),
                    det.get("nan_guard_rule", "direct"),
                )
                vec_groups.setdefault(gkey, []).append((step_idx, step.target, det))

        replaced_scalar_to_vec: Dict[str, Tuple[str, int]] = {}  # old_state_id -> (vec_state_id, lane)
        insert_vec_at_old: Dict[str, PhysicalState] = {}
        ev_step_replacements: Dict[str, Dict[int, Optional[ExecStep]]] = {}

        for gkey in sorted(vec_groups.keys(), key=lambda x: str(x)):
            members = vec_groups[gkey]
            if len(members) < simd_min_windows:
                continue
            ev_name, fid, inp_id, skind, region, ring_id, cursor_id, idx_mode, buf_cap, nan_guard_rule = gkey
            # Sort deterministically by window_size ascending
            members_sorted = sorted(members, key=lambda m: (int(m[2]["window_size"]), m[1]))
            m_count = len(members_sorted)
            wins = tuple(int(m[2]["window_size"]) for m in members_sorted)
            member_stat_ids = tuple(m[1] for m in members_sorted)
            if skind == "rolling_sum":
                vec_kind = "vector_rolling_sum"
                vec_id = f"vec_rsum_wf{fid}_n{inp_id}"
                cpp_type = f"ik::runtime::VectorRollingSum<{m_count}>"
            else:
                vec_kind = "vector_shifted_moments"
                vec_id = f"vec_mom_wf{fid}_n{inp_id}"
                cpp_type = f"ik::runtime::VectorShiftedMoments<{m_count}>"

            vec_state = PhysicalState(
                state_id=vec_id,
                kind=vec_kind,
                cpp_type=cpp_type,
                owner_event=ev_name,
                layout_region=region,
                family_id=fid,
                window_size=max(wins),
                capacity=m_count,
                index_mode=idx_mode,
                source_node_id=inp_id,
                params=(
                    ("num_lanes", m_count),
                    ("windows", wins),
                    ("ring_id", ring_id),
                    ("cursor_id", cursor_id),
                    ("buf_cap", buf_cap),
                ),
            )
            first_old_id = members_sorted[0][1]
            insert_vec_at_old[first_old_id] = vec_state
            for lane_idx, (_sidx, old_id, _det) in enumerate(members_sorted):
                replaced_scalar_to_vec[old_id] = (vec_id, lane_idx)

            # Replace scalar update_stat steps in EventExecPlan with a single update_vec_stat step
            # placed at the first member's step index (still before write_ring & advance_cursor).
            step_indices = sorted(m[0] for m in members_sorted)
            repl_map = ev_step_replacements.setdefault(ev_name, {})
            repl_map[step_indices[0]] = ExecStep(
                "update_vec_stat",
                vec_id,
                (
                    ("kind", vec_kind),
                    ("num_lanes", m_count),
                    ("windows", wins),
                    ("input_node_id", inp_id),
                    ("ring_id", ring_id),
                    ("cursor_id", cursor_id),
                    ("index_mode", idx_mode),
                    ("buf_cap", buf_cap),
                    ("nan_guard_rule", nan_guard_rule),
                    ("member_stat_ids", member_stat_ids),
                ),
            )
            for sidx in step_indices[1:]:
                repl_map[sidx] = None
            planned_stat_states = planned_stat_states - m_count + 1

        if replaced_scalar_to_vec:
            new_states: List[PhysicalState] = []
            for st_obj in states:
                if st_obj.state_id in insert_vec_at_old:
                    new_states.append(insert_vec_at_old[st_obj.state_id])
                elif st_obj.state_id in replaced_scalar_to_vec:
                    continue
                else:
                    new_states.append(st_obj)
            states = new_states

            new_bindings: Dict[int, NodeBinding] = {}
            for nid, bnd in node_bindings.items():
                if bnd.state_id in replaced_scalar_to_vec:
                    vid, lane = replaced_scalar_to_vec[bnd.state_id]
                    new_bindings[nid] = NodeBinding(
                        node_id=bnd.node_id,
                        op=bnd.op,
                        state_id=vid,
                        read_expr_kind=bnd.read_expr_kind,
                        nan_mask_state_id=bnd.nan_mask_state_id,
                        cursor_state_id=bnd.cursor_state_id,
                        window_size=bnd.window_size,
                        vector_lane=lane,
                    )
                else:
                    new_bindings[nid] = bnd
            node_bindings = new_bindings

            for ev_name, repl_map in ev_step_replacements.items():
                ev_plan = event_plans[ev_name]
                new_steps: List[ExecStep] = []
                for idx, step in enumerate(ev_plan.steps):
                    if idx in repl_map:
                        rstep = repl_map[idx]
                        if rstep is not None:
                            new_steps.append(rstep)
                    else:
                        new_steps.append(step)
                event_plans[ev_name] = EventExecPlan(
                    event_name=ev_plan.event_name,
                    steps=tuple(new_steps),
                    dirty_mask_value=ev_plan.dirty_mask_value,
                )

    # ------------------------------------------------------------------
    # 6. Resource Comparison Stats (Independent vs. Joint Plan)
    # ------------------------------------------------------------------
    planned_ring_cap_total = sum(ring_buf_cap.values())
    res_stats = PlanResourceStats(
        independent_cursors=independent_cursor_count,
        planned_cursors=len(wf_plans),
        independent_ring_buffers=independent_ring_count,
        planned_ring_buffers=len(ring_buf_map),
        independent_ring_capacity=independent_ring_cap_total,
        planned_ring_capacity=planned_ring_cap_total,
        independent_stat_states=independent_stat_count,
        planned_stat_states=planned_stat_states,
        planned_nan_rings=len(nan_ring_map),
        planned_nan_masks=len(nan_mask_map),
        planned_cache_groups=len(cache_groups),
        planned_cached_outputs=sum(len(cg.output_names) for cg in cache_groups),
        eliminated_duplicate_stat_updates=max(0, independent_stat_count - planned_stat_states),
    )

    return KernelPlan(
        name=work_ir.name,
        layout=work_ir.layout,
        ir=work_ir,
        opt_stats=opt_stats,
        dependency_analysis=dep,
        window_families=tuple(wf_plans),
        states=tuple(states),
        node_bindings=node_bindings,
        event_plans=event_plans,
        cache_groups=tuple(cache_groups),
        event_dirty_masks=event_dirty_masks,
        outputs=output_plans,
        resource_stats=res_stats,
        limitations=tuple(limitations),
        inc_mat_plan=inc_mat,
        output_reuse_map=tuple(output_reuse_entries),
        simd_policy=simd_policy,
        simd_min_windows=simd_min_windows,
    )
