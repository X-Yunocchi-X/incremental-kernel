"""General incremental computation derivation, static materialization, and frequency-aware cost decisions.

Pure Python standard library, zero external dependencies.

Provides:
1. FrequencyProfile: extracts normalized event arrival rates (`expected_freq`) and global
   `read_features` call rate (`expected_read_freq`, A1 convention: max across outputs,
   default 1.0). Zero frequency affects cost ONLY and never deletes legal event updates.
2. Exact target-ABI (x86-64 LP64/LLP64) per-key `sizeof` estimator (`exact_plan_state_bytes`),
   matching `codegen.py` field alignment sorting and separating per-key state bytes from
   outer `std::vector` container overhead.
3. Static `ReadPolicy.AUTO` resolver (compile-time only, respects explicit user policies).
4. General multi-window rolling-sum linear combination planner (`JointRollingLinearSpec`):
   recognizes arbitrary `sum(c_i * RollingSum(x_i, W_i))` within the same event & window
   family (arbitrary count, window lengths, inputs, finite coefficients) and evaluates
   whether maintaining a single joint accumulator beats independent RollingSum states.
5. General DAG discrete finite-difference derivation (`IncDiffSpec`):
   recursively derives shared `(old, new, delta)` updates over arbitrary legal arithmetic
   DAGs without exponential tree expansion; passive `latest_ref` inputs use the consumer's
   previous sampled value as baseline (never assuming delta=0); runtime guards fall back to
   exact recomputation on init / warmup / NaN / Inf / missing-value recovery.
6. Deterministic static intermediate materialization (`MatSlotSpec`) and existing output
   cache reuse analysis (strictly respecting update vs. read phases and topological refresh).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from compiler.analysis import EventDependencyAnalysis, analyze_event_dependencies
from compiler.ir import (
    DType,
    IRGraph,
    IRNode,
    LayoutPolicy,
    ROLLING_OPS,
    ReadPolicy,
)

_ARITH_OPS = frozenset({"add", "sub", "mul", "div", "neg"})
_DIFF_SAFE_OPS = frozenset({"add", "sub", "mul", "neg"})


# ---------------------------------------------------------------------------
# 1. Frequency Profile (A1 convention)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FrequencyProfile:
    """Normalized compile-time frequency hints (cost guidance only, never alters semantics)."""
    event_rates: Dict[str, float]  # relative arrival rate per event (sum == 1.0)
    read_rate: float               # expected read_features() calls per total event (1/r)

    def invalidation_rate(self, events: Sequence[str]) -> float:
        return sum(self.event_rates.get(ev, 0.0) for ev in events)


def lazy_miss_rate(u_rate: float, r_rate: float) -> float:
    """Expected LazyCached miss (recomputation) rate per key event under post-event reads.

    Distinguishes post-event reads from independent random Poisson reads:
    - When r_rate >= 1.0 (read after every event, or multiple times per event): every
      invalidating update triggers a cache miss on the next read, so miss_rate == u_rate.
    - When 0 < r_rate < 1.0 (one read every N = 1/r_rate key events): probability of >= 1
      invalidating event in the N-event interval is 1 - (1 - u_rate)^N, so
      miss_rate = r_rate * (1 - (1 - u_rate)^(1 / r_rate)).
    """
    u = max(0.0, min(1.0, float(u_rate)))
    r = max(0.0, float(r_rate))
    if u <= 0.0 or r <= 0.0:
        return 0.0
    if r >= 1.0:
        return u
    if u >= 1.0:
        return r
    p_miss = 1.0 - math.pow(1.0 - u, 1.0 / r)
    return r * p_miss


def build_frequency_profile(ir: IRGraph) -> FrequencyProfile:
    """Build normalized FrequencyProfile from EventDecl.expected_freq & OutputDecl.expected_read_freq."""
    raw: Dict[str, float] = {}
    for ev in ir.events:
        raw[ev.name] = float(ev.expected_freq) if ev.expected_freq is not None else 1.0
    total = sum(raw.values())
    if total > 0.0:
        ev_rates = {k: v / total for k, v in raw.items()}
    else:
        # All events declared 0.0 -> uniform fallback for cost comparison; never drops updates.
        n = max(1, len(ir.events))
        ev_rates = {ev.name: 1.0 / n for ev in ir.events}

    declared_rfs = [
        float(o.expected_read_freq)
        for o in ir.outputs
        if o.expected_read_freq is not None
    ]
    # A1: read_features() reads all outputs, so global read rate is max of declared hints (default 1.0)
    read_rate = max(declared_rfs) if declared_rfs else 1.0
    return FrequencyProfile(event_rates=ev_rates, read_rate=read_rate)


# ---------------------------------------------------------------------------
# 2. Exact Target-ABI sizeof Model (x86-64 LP64 / LLP64)
# ---------------------------------------------------------------------------
def _state_size_and_align(s: Any) -> Tuple[int, int]:
    """Return exact (size_bytes, align_bytes) on x86-64 LP64/LLP64 matching runtime/ik_primitives.hpp."""
    k = s.kind
    cap = s.capacity or 0
    p = dict(s.params) if s.params else {}
    has_shared_presence = p.get("presence_state_id") is not None

    if k == "ring_cursor":
        # struct RingCursor { uint32_t pos; [4 pad]; uint64_t count; }; -> 16, align 8
        return 16, 8
    if k == "ring_buffer":
        # struct RingBuffer<double, Cap> { double data[Cap]; }; -> 8*Cap, align 8
        return 8 * cap, 8
    if k == "nan_ring_buffer":
        # struct RingBuffer<uint8_t, Cap> { uint8_t data[Cap]; }; -> Cap, align 1
        return cap, 1
    if k == "rolling_sum":
        # struct RollingSum { double sum; }; -> 8, align 8
        return 8, 8
    if k == "vector_rolling_sum":
        # struct alignas(32) VectorRollingSum<M> { alignas(32) double sum[kPaddedM]; };
        m = int(p.get("num_lanes", cap))
        padded_m = ((max(1, m) + 3) // 4) * 4
        return 8 * padded_m, 32
    if k == "rolling_nan_mask":
        # struct RollingNanMask { uint32_t nan_count; }; -> 4, align 4
        return 4, 4
    if k == "shifted_moments":
        # 4*double (32) + uint64_t (8) + bool (1) + 7 tail pad = 48, align 8
        return 48, 8
    if k == "vector_shifted_moments":
        # alignas(32) s1[kPaddedM] + s2[kPaddedM] + anchor(8)+last_val(8)+consec(8)+init(1)+7pad
        m = int(p.get("num_lanes", cap))
        padded_m = ((max(1, m) + 3) // 4) * 4
        return 16 * padded_m + 32, 32
    if k == "mono_deque":
        # Entry{uint64_t seq; double val;}[W+1] = 16*(W+1) + uint32_t head, tail (8) -> 16*(W+1)+8, align 8
        w = s.window_size if s.window_size is not None else cap
        return 16 * (w + 1) + 8, 8
    if k == "shared_mono_deque_cursor":
        # Entry[WMax+1] (16*(WMax+1)) + head/tail (8) + uint32_t win_head[M] (4*M), align 8
        w = s.window_size if s.window_size is not None else cap
        m = int(p.get("num_windows", 1))
        raw_sz = 16 * (w + 1) + 8 + 4 * m
        aligned_sz = ((raw_sz + 7) // 8) * 8
        return aligned_sz, 8
    if k == "ema":
        # double value (8) + bool initialized (1) + 7 pad = 16, align 8
        return 16, 8
    if k == "event_presence":
        # bool -> 1, align 1
        return 1, 1
    if k == "field_slot":
        is_i8 = "int8_t" in s.cpp_type
        if has_shared_presence:
            return (1, 1) if is_i8 else (8, 8)
        # struct { bool has_value; T value; }
        return (2, 1) if is_i8 else (16, 8)
    if k == "passive_source":
        if has_shared_presence:
            return 8, 8
        return 16, 8
    if k in ("snapshot_slot", "eager_out_slot", "mat_slot", "joint_rolling_sum"):
        return 8, 8
    if k == "inc_diff_state":
        # struct { double val; bool init; } -> 16, align 8
        return 16, 8
    if k == "inc_old_slot":
        return 8, 8
    if k == "dirty_mask":
        return 8, 8
    if k == "cache_group_buf":
        n_out = int(p.get("num_outputs", max(1, cap)))
        return 8 * n_out, 8
    return 8, 8


def _compute_struct_sizeof(states: Sequence[Any], sort_fields: bool = True) -> int:
    """Compute exact C++ struct sizeof with natural alignment & tail padding."""
    if not states:
        return 1  # empty C++ struct has sizeof == 1
    if sort_fields:
        ordered = sorted(states, key=lambda st: -_state_size_and_align(st)[1])
    else:
        ordered = list(states)
    offset = 0
    max_align = 1
    for st in ordered:
        sz, al = _state_size_and_align(st)
        if al > max_align:
            max_align = al
        rem = offset % al
        if rem != 0:
            offset += al - rem
        offset += sz
    rem = offset % max_align
    if rem != 0:
        offset += max_align - rem
    return max(1, offset)


@dataclass(frozen=True)
class ExactSizeofReport:
    """Exact target-ABI state footprint separating per-key state from container overhead."""
    per_key_bytes: int
    hot_bytes: int
    cold_bytes: int
    container_overhead_bytes: int  # 24 B per std::vector on x86-64 LP64/LLP64
    layout: str


def exact_plan_state_bytes(plan: Any, sort_fields: bool = True) -> ExactSizeofReport:
    """Compute exact per-key sizeof(KeyState) or sizeof(HotState)+sizeof(ColdState)."""
    is_split = plan.layout == LayoutPolicy.HOT_COLD_SPLIT
    if not is_split:
        kb = _compute_struct_sizeof(plan.states, sort_fields=sort_fields)
        return ExactSizeofReport(
            per_key_bytes=kb,
            hot_bytes=kb,
            cold_bytes=0,
            container_overhead_bytes=24,  # 1 x std::vector<KeyState>
            layout=plan.layout.value,
        )
    hot = [s for s in plan.states if s.layout_region == "hot"]
    cold = [s for s in plan.states if s.layout_region == "cold"]
    hb = _compute_struct_sizeof(hot, sort_fields=sort_fields) if hot else 0
    cb = _compute_struct_sizeof(cold, sort_fields=sort_fields) if cold else 0
    return ExactSizeofReport(
        per_key_bytes=hb + cb,
        hot_bytes=hb,
        cold_bytes=cb,
        container_overhead_bytes=48,  # 2 x std::vector (hot_ + cold_)
        layout=plan.layout.value,
    )


# ---------------------------------------------------------------------------
# 3. Cost Constants & Node Evaluation Cost Helper
# ---------------------------------------------------------------------------
_OP_CYCLE_COST = {
    "const": 0.5,
    "field": 2.5,             # deferred read requires presence guard (has_ev ? val : NaN)
    "add": 3.0,
    "sub": 3.0,
    "neg": 2.0,
    "mul": 4.0,
    "div": 14.0,
    "cast_f64": 2.0,
    "latest_ref": 2.5,        # presence guard + passive load
    "sample_on": 2.0,
    "rolling_sum": 5.0,       # cursor.count >= W guard + cold RollingSum load
    "rolling_count": 3.5,     # std::min(cursor.count, W) + double cast
    "rolling_mean": 8.0,      # guard + division / mean()
    "rolling_variance": 16.0, # guard + consecutive_same + variance math
    "rolling_stddev": 30.0,   # guard + sqrt
    "rolling_min": 6.0,       # guard + indirect MonoDeque::buf[head] load
    "rolling_max": 6.0,       # guard + indirect MonoDeque::buf[head] load
    "ema": 1.5,               # direct double load, no warmup branch
}

_STATEFUL_LEAF_OPS = ROLLING_OPS | frozenset({"ema", "field", "const", "latest_ref", "sample_on"})


def _read_eval_cost_of_node(
    nid: int,
    nmap: Dict[int, IRNode],
    stop_nodes: Set[int],
) -> float:
    """Estimate compute cost of evaluating node `nid` in read_features (stopping at already-stored nodes)."""
    visited: Set[int] = set()
    total = 0.0

    def dfs(curr: int) -> None:
        nonlocal total
        if curr in visited:
            return
        visited.add(curr)
        n = nmap[curr]
        if curr != nid and curr in stop_nodes:
            total += 1.0  # cheap load from already-materialized output/slot
            return
        if curr != nid and n.op in _STATEFUL_LEAF_OPS:
            total += _OP_CYCLE_COST.get(n.op, 2.0)
            if n.op in ROLLING_OPS and n.inputs and nmap[n.inputs[0].node_id].missing_semantics is not None:
                total += 1.5  # RollingNanMask guard
            return
        total += _OP_CYCLE_COST.get(n.op, 3.0)
        if n.op in ROLLING_OPS and n.inputs and nmap[n.inputs[0].node_id].missing_semantics is not None:
            total += 1.5  # RollingNanMask guard
        if n.op not in _STATEFUL_LEAF_OPS:
            for e in n.inputs:
                dfs(e.node_id)

    dfs(nid)
    return total


def _update_hot_discount(nid: int, nmap: Dict[int, IRNode], stop_nodes: Set[int]) -> float:
    """Discount when evaluating `nid` eagerly inside its owner event (fields/stats already hot in registers/L1)."""
    visited: Set[int] = set()
    discount = 0.0

    def dfs(curr: int) -> None:
        nonlocal discount
        if curr in visited:
            return
        visited.add(curr)
        n = nmap[curr]
        if curr != nid and curr in stop_nodes:
            return
        if n.op == "field":
            discount += 1.5  # input param directly in register, no presence branch
            return
        if n.op in ROLLING_OPS:
            discount += 2.0  # cursor/stat just updated in L1/registers
            return
        if n.op not in _STATEFUL_LEAF_OPS:
            for e in n.inputs:
                dfs(e.node_id)

    dfs(nid)
    return discount


# ---------------------------------------------------------------------------
# 4. Plan Specifications (consumed by Planner & Codegen)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class JointRollingTerm:
    """One term `coeff * RollingSum(input_node_id, window_size)` inside a joint rolling accumulator."""
    coeff: float
    input_node_id: int
    window_size: int
    orig_sum_node_id: int
    has_missing: bool


@dataclass(frozen=True)
class JointRollingLinearSpec:
    """Single-accumulator plan for F = sum_i(coeff_i * RollingSum(x_i, W_i)) in one window family."""
    target_node_id: int
    state_id: str
    event_name: str
    window_family_id: int
    max_window: int
    terms: Tuple[JointRollingTerm, ...]
    eliminated_sum_node_ids: Tuple[int, ...]
    reason: str


@dataclass(frozen=True)
class IncDiffStep:
    """One topological step in a shared DAG discrete finite-difference update."""
    node_id: int
    op: str  # "leaf" | "add" | "sub" | "mul" | "neg"
    inputs: Tuple[int, ...] = ()
    needs_old_slot: bool = False
    old_slot_id: Optional[str] = None


@dataclass(frozen=True)
class IncDiffSpec:
    """Shared DAG discrete finite-difference incremental state for a target node."""
    target_node_id: int
    state_id: str
    event_name: str
    steps: Tuple[IncDiffStep, ...]
    leaf_node_ids: Tuple[int, ...]
    old_slot_ids: Tuple[Tuple[int, str], ...]  # (node_id, old_slot_id)
    direct_cost_est: float
    inc_cost_est: float
    reason: str


@dataclass(frozen=True)
class MatSlotSpec:
    """Static intermediate materialization slot for a non-output shared/expensive node."""
    node_id: int
    state_id: str
    invalidation_events: Tuple[str, ...]
    owner_event: str
    direct_cost_est: float
    mat_cost_est: float
    reason: str


@dataclass(frozen=True)
class CandidateDecisionLog:
    """Audit record explaining why each incremental/materialization/AUTO candidate was accepted or rejected."""
    kind: str       # "joint_rolling_linear" | "inc_diff" | "static_mat" | "auto_policy"
    target: str     # node id or output name
    accepted: bool
    reason: str


@dataclass(frozen=True)
class IncrementalAndMatPlan:
    """Combined static incremental & materialization directives for Planner + Codegen."""
    resolved_policies: Dict[str, ReadPolicy]
    joint_rolling_specs: Tuple[JointRollingLinearSpec, ...]
    inc_diff_specs: Tuple[IncDiffSpec, ...]
    mat_slot_specs: Tuple[MatSlotSpec, ...]
    decisions: Tuple[CandidateDecisionLog, ...]
    freq_profile: FrequencyProfile

    def joint_rolling_by_target(self) -> Dict[int, JointRollingLinearSpec]:
        return {s.target_node_id: s for s in self.joint_rolling_specs}

    def inc_diff_by_target(self) -> Dict[int, IncDiffSpec]:
        return {s.target_node_id: s for s in self.inc_diff_specs}

    def mat_slot_by_node(self) -> Dict[int, MatSlotSpec]:
        return {s.node_id: s for s in self.mat_slot_specs}

    def eliminated_rolling_sum_nodes(self) -> Set[int]:
        out: Set[int] = set()
        for s in self.joint_rolling_specs:
            out.update(s.eliminated_sum_node_ids)
        return out


# ---------------------------------------------------------------------------
# 5. Core Planning Algorithms
# ---------------------------------------------------------------------------
def _extract_linear_rolling_sum_terms(
    nid: int,
    nmap: Dict[int, IRNode],
) -> Optional[List[Tuple[float, int]]]:
    """Recursively decompose an arithmetic DAG rooted at `nid` into [(coeff, rolling_sum_nid), ...].

    Returns None if any leaf is not a `rolling_sum` or if non-linear ops are encountered.
    """
    n = nmap[nid]
    if n.op == "rolling_sum":
        return [(1.0, nid)]
    if n.op == "neg":
        sub = _extract_linear_rolling_sum_terms(n.inputs[0].node_id, nmap)
        if sub is None:
            return None
        return [(-c, x) for c, x in sub]
    if n.op == "add":
        l = _extract_linear_rolling_sum_terms(n.inputs[0].node_id, nmap)
        r = _extract_linear_rolling_sum_terms(n.inputs[1].node_id, nmap)
        if l is None or r is None:
            return None
        return l + r
    if n.op == "sub":
        l = _extract_linear_rolling_sum_terms(n.inputs[0].node_id, nmap)
        r = _extract_linear_rolling_sum_terms(n.inputs[1].node_id, nmap)
        if l is None or r is None:
            return None
        return l + [(-c, x) for c, x in r]
    if n.op == "mul":
        n0, n1 = nmap[n.inputs[0].node_id], nmap[n.inputs[1].node_id]
        if n0.op == "const":
            c = float(n0.params_dict()["value"])
            sub = _extract_linear_rolling_sum_terms(n1.node_id, nmap)
            return None if sub is None else [(c * k, x) for k, x in sub]
        if n1.op == "const":
            c = float(n1.params_dict()["value"])
            sub = _extract_linear_rolling_sum_terms(n0.node_id, nmap)
            return None if sub is None else [(c * k, x) for k, x in sub]
        return None
    if n.op == "div":
        n1 = nmap[n.inputs[1].node_id]
        if n1.op == "const":
            c = float(n1.params_dict()["value"])
            if c != 0.0 and math.isfinite(c):
                sub = _extract_linear_rolling_sum_terms(n.inputs[0].node_id, nmap)
                return None if sub is None else [(k / c, x) for k, x in sub]
        return None
    return None


def _collect_subgraph_nodes(root_nid: int, nmap: Dict[int, IRNode], stop_ops: Set[str]) -> Set[int]:
    visited: Set[int] = set()
    stack = [root_nid]
    while stack:
        c = stack.pop()
        if c in visited:
            continue
        visited.add(c)
        n = nmap[c]
        if n.op not in stop_ops:
            for e in n.inputs:
                stack.append(e.node_id)
    return visited


def _compute_live_nodes(ir: IRGraph) -> Set[int]:
    nmap = ir.node_map()
    live: Set[int] = set()
    stack = [o.node_id for o in ir.outputs]
    while stack:
        nid = stack.pop()
        if nid in live:
            continue
        live.add(nid)
        for e in nmap[nid].inputs:
            if e.node_id not in live:
                stack.append(e.node_id)
    return live


def _plan_joint_rolling_linear(
    ir: IRGraph,
    dep: EventDependencyAnalysis,
    freq: FrequencyProfile,
    decisions: List[CandidateDecisionLog],
) -> List[JointRollingLinearSpec]:
    """Identify general multi-window linear combinations of RollingSum within the same window family."""
    nmap = ir.node_map()
    live = _compute_live_nodes(ir)

    # Build consumer map over live nodes
    consumers: Dict[int, Set[int]] = {nid: set() for nid in live}
    output_nids: Set[int] = {o.node_id for o in ir.outputs}
    for nid in live:
        for e in nmap[nid].inputs:
            if e.node_id in consumers:
                consumers[e.node_id].add(nid)

    specs: List[JointRollingLinearSpec] = []
    claimed_sums: Set[int] = set()

    # Check output nodes (and high-level arithmetic nodes) in deterministic order
    candidate_targets: List[int] = []
    seen_cand: Set[int] = set()
    for o in ir.outputs:
        if o.node_id not in seen_cand and nmap[o.node_id].op in ("add", "sub", "mul", "neg", "div"):
            seen_cand.add(o.node_id)
            candidate_targets.append(o.node_id)

    for tid in candidate_targets:
        raw_terms = _extract_linear_rolling_sum_terms(tid, nmap)
        if raw_terms is None or len(raw_terms) < 2:
            continue

        # Check all rolling_sum leaves share the same trigger_event & window_family_id
        sum_nodes = [nmap[snid] for _, snid in raw_terms]
        evs = {sn.trigger_event for sn in sum_nodes}
        wfs = {sn.window_family_id for sn in sum_nodes}
        if len(evs) != 1 or len(wfs) != 1 or None in evs or None in wfs:
            decisions.append(CandidateDecisionLog(
                "joint_rolling_linear", f"n{tid}", False,
                f"Rejected: rolling_sum terms span multiple events/families ({evs}, {wfs}).",
            ))
            continue

        ev_name = next(iter(evs))
        wf_id = next(iter(wfs))

        # Aggregate coefficients by (input_node_id, window_size)
        agg: Dict[Tuple[int, int], Tuple[float, int, bool]] = {}
        orig_sum_ids: Set[int] = set()
        for coeff, snid in raw_terms:
            sn = nmap[snid]
            in_nid = sn.inputs[0].node_id
            w_sz = int(sn.window_size)
            has_miss = nmap[in_nid].missing_semantics is not None
            orig_sum_ids.add(snid)
            if (in_nid, w_sz) in agg:
                old_c, first_snid, old_m = agg[(in_nid, w_sz)]
                agg[(in_nid, w_sz)] = (old_c + coeff, first_snid, old_m or has_miss)
            else:
                agg[(in_nid, w_sz)] = (coeff, snid, has_miss)

        active_terms: List[JointRollingTerm] = []
        for (in_nid, w_sz), (coeff, first_snid, has_miss) in sorted(agg.items()):
            if coeff == 0.0 or not math.isfinite(coeff):
                continue
            active_terms.append(JointRollingTerm(
                coeff=coeff,
                input_node_id=in_nid,
                window_size=w_sz,
                orig_sum_node_id=first_snid,
                has_missing=has_miss,
            ))

        if len(active_terms) < 2:
            decisions.append(CandidateDecisionLog(
                "joint_rolling_linear", f"n{tid}", False,
                "Rejected: fewer than 2 distinct non-zero rolling_sum terms after aggregation.",
            ))
            continue

        # Check which orig rolling_sum nodes are exclusively consumed inside tid's arithmetic tree
        tree_nodes = _collect_subgraph_nodes(tid, nmap, stop_ops={"rolling_sum"})
        exclusively_owned: List[int] = []
        for snid in sorted(orig_sum_ids):
            if snid in claimed_sums or snid in output_nids:
                continue
            ext_consumers = consumers[snid] - tree_nodes
            if not ext_consumers:
                exclusively_owned.append(snid)

        # Cost gate: only beneficial if we actually eliminate >= 2 independent RollingSum states
        # (trading >=2 RollingSum + read-time linear combo for 1 joint_rolling_sum accumulator)
        if len(exclusively_owned) < 2:
            decisions.append(CandidateDecisionLog(
                "joint_rolling_linear", f"n{tid}", False,
                f"Rejected: only {len(exclusively_owned)} exclusive RollingSum(s) can be eliminated "
                "(other outputs already materialize component sums; reusing them is cheaper).",
            ))
            continue

        claimed_sums.update(exclusively_owned)
        max_w = max(t.window_size for t in active_terms)
        sid = f"jrs_n{tid}"
        reason = (
            f"Accepted: fuses {len(active_terms)} RollingSum terms (windows={[t.window_size for t in active_terms]}) "
            f"into 1 joint accumulator, eliminating {len(exclusively_owned)} independent RollingSum states."
        )
        specs.append(JointRollingLinearSpec(
            target_node_id=tid,
            state_id=sid,
            event_name=ev_name,
            window_family_id=wf_id,
            max_window=max_w,
            terms=tuple(active_terms),
            eliminated_sum_node_ids=tuple(exclusively_owned),
            reason=reason,
        ))
        decisions.append(CandidateDecisionLog("joint_rolling_linear", f"n{tid}", True, reason))

    return specs


def _plan_dag_finite_diff(
    ir: IRGraph,
    dep: EventDependencyAnalysis,
    freq: FrequencyProfile,
    claimed_targets: Set[int],
    decisions: List[CandidateDecisionLog],
    *,
    force_candidates: bool = False,
) -> List[IncDiffSpec]:
    """Derive general DAG discrete finite-difference candidates and apply cost gating.

    When `force_candidates=False` (default / Mode E), strictly compares direct recomputation
    vs. incremental finite-difference maintenance (including extra old-slot read/write & memory
    costs) and rejects candidates where direct recomputation is cheaper.
    When `force_candidates=True` (Mode C ablation), accepts structurally valid finite-diff
    candidates with >= 3 arithmetic ops so Mode C can be directly evaluated & cross-checked.
    """
    nmap = ir.node_map()
    specs: List[IncDiffSpec] = []

    for o in ir.outputs:
        tid = o.node_id
        if tid in claimed_targets:
            continue
        tnode = nmap[tid]
        if tnode.op not in _DIFF_SAFE_OPS or tnode.trigger_event is None or tnode.is_passive:
            continue

        # Collect arithmetic DAG rooted at tid (stopping at non-diff-safe / leaf nodes)
        topo: List[int] = []
        visited: Set[int] = set()
        leaves: List[int] = []
        leaf_set: Set[int] = set()
        arith_count = 0
        mul_count = 0

        def dfs(curr: int) -> None:
            nonlocal arith_count, mul_count
            if curr in visited:
                return
            visited.add(curr)
            n = nmap[curr]
            if n.op in _DIFF_SAFE_OPS and n.trigger_event == tnode.trigger_event:
                for e in n.inputs:
                    dfs(e.node_id)
                arith_count += 1
                if n.op == "mul":
                    mul_count += 1
                topo.append(curr)
            else:
                if curr not in leaf_set:
                    leaf_set.add(curr)
                    leaves.append(curr)
                topo.append(curr)

        dfs(tid)

        # Need a non-trivial arithmetic DAG (at least 3 arithmetic ops)
        if arith_count < 3:
            decisions.append(CandidateDecisionLog(
                "inc_diff", f"n{tid}", False,
                f"Rejected: trivial arithmetic DAG ({arith_count} ops); direct recomputation is cheaper.",
            ))
            continue

        # Determine which nodes need an `old` slot:
        # - Every non-const leaf needs `old_leaf` to compute `d_leaf = leaf_new - old_leaf`
        #   (Rule 1: passive latest_ref uses consumer's previous sampled value, NEVER assumes delta=0!)
        # - Every internal node `a` or `b` participating in a `mul(a, b)` needs `old_b` (for da*b_old + a_new*db)
        #   and `old_a` (to reconstruct a_new = old_a + da).
        needs_old: Set[int] = set()
        for lnid in leaves:
            if nmap[lnid].op != "const":
                needs_old.add(lnid)
        for curr in topo:
            n = nmap[curr]
            if curr not in leaf_set and n.op == "mul":
                a_id, b_id = n.inputs[0].node_id, n.inputs[1].node_id
                if nmap[a_id].op != "const":
                    needs_old.add(a_id)
                if nmap[b_id].op != "const":
                    needs_old.add(b_id)

        old_slots: List[Tuple[int, str]] = []
        old_slot_map: Dict[int, str] = {}
        for idx, onid in enumerate(sorted(needs_old)):
            osid = f"inc_n{tid}_old_{idx}"
            old_slots.append((onid, osid))
            old_slot_map[onid] = osid

        steps: List[IncDiffStep] = []
        for curr in topo:
            n = nmap[curr]
            if curr in leaf_set:
                steps.append(IncDiffStep(
                    node_id=curr,
                    op="leaf",
                    inputs=(),
                    needs_old_slot=(curr in old_slot_map),
                    old_slot_id=old_slot_map.get(curr),
                ))
            else:
                steps.append(IncDiffStep(
                    node_id=curr,
                    op=n.op,
                    inputs=tuple(e.node_id for e in n.inputs),
                    needs_old_slot=(curr in old_slot_map),
                    old_slot_id=old_slot_map.get(curr),
                ))

        # Quantitative cost comparison: Direct recompute vs Incremental Finite-Diff
        u_rate = freq.event_rates.get(tnode.trigger_event, 1.0)
        r_rate = freq.read_rate
        direct_arith_cost = sum(_OP_CYCLE_COST.get(nmap[c].op, 3.0) for c in topo if c not in leaf_set)
        # Direct recomputation cost (best of deferred vs eager)
        direct_cost = min(r_rate * direct_arith_cost, u_rate * (direct_arith_cost + 2.0) + r_rate * 1.0)

        # Incremental finite-diff update cost:
        # - leaf diffs (sub + store old): 4.0 per non-const leaf
        # - linear op diff: 3.0; mul diff (2 mul + 1 add + 1 add for a_new): 14.0
        # - guard + final add + state memory penalty (16B + 8B * len(old_slots))
        diff_update_ops = 0.0
        for st in steps:
            if st.op == "leaf":
                if st.needs_old_slot:
                    diff_update_ops += 4.5  # load old, sub, store new
            elif st.op == "mul":
                diff_update_ops += 14.0     # da*b_old + (a_old+da)*db
            else:
                diff_update_ops += 3.0
        extra_bytes = 16 + 8 * len(old_slots)
        inc_cost = u_rate * (diff_update_ops + 5.0) + r_rate * 1.0 + 0.05 * extra_bytes

        if (not force_candidates) and inc_cost >= direct_cost:
            decisions.append(CandidateDecisionLog(
                "inc_diff", f"n{tid}", False,
                f"Rejected by cost model: inc_cost={inc_cost:.2f} >= direct_cost={direct_cost:.2f} "
                f"(extra_state={extra_bytes} B, mul_count={mul_count}, old_slots={len(old_slots)}).",
            ))
            continue

        sid = f"inc_n{tid}"
        reason = (
            f"Accepted ({'forced Mode C' if force_candidates else 'cost-winning'}): "
            f"shared DAG diff over {arith_count} arith ops ({mul_count} muls), "
            f"{len(old_slots)} old slots ({extra_bytes} B), inc_cost={inc_cost:.2f} vs direct={direct_cost:.2f}."
        )
        specs.append(IncDiffSpec(
            target_node_id=tid,
            state_id=sid,
            event_name=tnode.trigger_event,
            steps=tuple(steps),
            leaf_node_ids=tuple(leaves),
            old_slot_ids=tuple(old_slots),
            direct_cost_est=direct_cost,
            inc_cost_est=inc_cost,
            reason=reason,
        ))
        decisions.append(CandidateDecisionLog("inc_diff", f"n{tid}", True, reason))

    return specs


def _resolve_auto_policies(
    ir: IRGraph,
    dep: EventDependencyAnalysis,
    freq: FrequencyProfile,
    materialized_targets: Set[int],
    decisions: List[CandidateDecisionLog],
) -> Dict[str, ReadPolicy]:
    """Resolve ReadPolicy.AUTO statically at compile time; preserve explicit user policies untouched.

    Accounts for:
    - Deferred warmup/presence guard & cold-state access cost vs. hot-in-register Eager evaluation
    - Already-materialized upstream outputs & states (avoiding double-counting)
    - CacheGroup-amortized LazyCached bitmask set/check overhead and expected miss rate u*r/(u+r)
    """
    nmap = ir.node_map()
    resolved: Dict[str, ReadPolicy] = {}

    # Seed stop_nodes with already-materialized incremental targets and explicit Eager/LazyCached outputs
    known_stored: Set[int] = set(materialized_targets)
    for o in ir.outputs:
        if o.policy in (ReadPolicy.EAGER, ReadPolicy.LAZY_CACHED):
            known_stored.add(o.node_id)

    # Count outputs per invalidation group to amortize LazyCached bitmask overhead accurately
    group_sizes: Dict[Tuple[str, ...], int] = {}
    for o in ir.outputs:
        inval = dep.output_invalidation_events[o.name]
        if o.policy in (ReadPolicy.AUTO, ReadPolicy.LAZY_CACHED):
            group_sizes[inval] = group_sizes.get(inval, 0) + 1

    for o in ir.outputs:
        if o.policy != ReadPolicy.AUTO:
            resolved[o.name] = o.policy
            continue

        inv_evs = dep.output_invalidation_events[o.name]
        u_rate = freq.invalidation_rate(inv_evs)
        r_rate = freq.read_rate
        read_eval = _read_eval_cost_of_node(o.node_id, nmap, known_stored - {o.node_id})
        hot_disc = _update_hot_discount(o.node_id, nmap, known_stored - {o.node_id})
        eager_eval = max(1.0, read_eval - hot_disc)

        # Pure constants, zero-invalidation outputs, or branch-free direct scalar loads (e.g. ema/already-materialized)
        if o.node_id in materialized_targets or not inv_evs or read_eval <= 2.0:
            resolved[o.name] = ReadPolicy.DEFERRED
            decisions.append(CandidateDecisionLog(
                "auto_policy", o.name, True,
                f"AUTO -> DEFERRED (branch-free read_eval={read_eval:.1f}, u_rate={u_rate:.3f}, r_rate={r_rate:.3f}).",
            ))
            continue

        gsize = max(1, group_sizes.get(inv_evs, 1))
        # Post-event read cache miss rate per key event (distinguishes from independent Poisson u*r/(u+r))
        miss_rate = lazy_miss_rate(u_rate, r_rate)

        # Deferred: recompute + guard branches + state reads on every read_features
        cost_deferred = r_rate * read_eval
        # Eager: compute hot on owner event + store 8B + cheap branch-free 8B load on read + tiny 8B footprint penalty
        cost_eager = u_rate * (eager_eval + 1.0) + r_rate * 0.8 + 0.15
        # LazyCached: recompute on cache miss + CacheGroup-amortized bitmask set/check + 8B load + 8B footprint penalty
        cost_lazy = (
            miss_rate * (read_eval + 1.5)
            + u_rate * (0.6 / gsize)
            + r_rate * (1.8 / gsize + 1.0)
            + 0.25
        )

        best_pol, _ = min(
            [
                (ReadPolicy.DEFERRED, cost_deferred),
                (ReadPolicy.EAGER, cost_eager),
                (ReadPolicy.LAZY_CACHED, cost_lazy),
            ],
            key=lambda kv: kv[1],
        )
        resolved[o.name] = best_pol
        if best_pol in (ReadPolicy.EAGER, ReadPolicy.LAZY_CACHED):
            known_stored.add(o.node_id)
        decisions.append(CandidateDecisionLog(
            "auto_policy", o.name, True,
            f"AUTO -> {best_pol.value.upper()} (deferred={cost_deferred:.2f}, eager={cost_eager:.2f}, "
            f"lazy={cost_lazy:.2f}; read_eval={read_eval:.1f}, eager_eval={eager_eval:.1f}, "
            f"u={u_rate:.3f}, r={r_rate:.3f}, gsize={gsize}).",
        ))

    return resolved


def _plan_static_materialization(
    ir: IRGraph,
    dep: EventDependencyAnalysis,
    freq: FrequencyProfile,
    resolved_policies: Dict[str, ReadPolicy],
    already_materialized: Set[int],
    decisions: List[CandidateDecisionLog],
) -> List[MatSlotSpec]:
    """Deterministic static materialization counting distinct execution stages / CacheGroups
    (never double-counting CSEs already shared within the same read_features/CacheGroup var_map).
    """
    nmap = ir.node_map()
    live = _compute_live_nodes(ir)
    output_nids = {o.node_id for o in ir.outputs}

    # Nodes already stored as Eager/LazyCached outputs or incremental targets
    known_stored: Set[int] = set(already_materialized)
    for o in ir.outputs:
        if resolved_policies[o.name] in (ReadPolicy.EAGER, ReadPolicy.LAZY_CACHED):
            known_stored.add(o.node_id)

    # Map each live intermediate node -> set of distinct execution stages that evaluate it
    # (outputs in the SAME stage share var_map in codegen.py and evaluate the node ONCE!)
    stages_by_node: Dict[int, Set[Tuple[Any, ...]]] = {nid: set() for nid in live}
    out_consumers: Dict[int, Set[str]] = {nid: set() for nid in live}

    for o in ir.outputs:
        pol = resolved_policies[o.name]
        inval = dep.output_invalidation_events[o.name]
        if pol == ReadPolicy.DEFERRED:
            stage_key: Tuple[Any, ...] = ("read_deferred",)
        elif pol == ReadPolicy.LAZY_CACHED:
            stage_key = ("read_lazy", inval)
        else:
            stage_key = ("eager", inval)

        visited: Set[int] = set()
        stack = [o.node_id]
        while stack:
            c = stack.pop()
            if c in visited:
                continue
            visited.add(c)
            out_consumers[c].add(o.name)
            stages_by_node[c].add(stage_key)
            n = nmap[c]
            # Stop traversal at already-stored outputs/states (do not double-count behind cached outputs)
            if c != o.node_id and (c in known_stored or n.op in _STATEFUL_LEAF_OPS):
                continue
            if n.op not in _STATEFUL_LEAF_OPS:
                for e in n.inputs:
                    stack.append(e.node_id)

    specs: List[MatSlotSpec] = []
    for nid in sorted(live):
        if nid in output_nids or nid in known_stored:
            continue
        n = nmap[nid]
        if n.op not in _ARITH_OPS or n.trigger_event is None or n.is_passive:
            continue

        fanout = len(out_consumers[nid])
        distinct_stages = stages_by_node[nid]
        if fanout < 2:
            continue

        eval_cost = _read_eval_cost_of_node(nid, nmap, known_stored)
        if eval_cost < 6.0:
            decisions.append(CandidateDecisionLog(
                "static_mat", f"n{nid}", False,
                f"Rejected: fanout={fanout} (stages={len(distinct_stages)}) but eval_cost={eval_cost:.1f} too small.",
            ))
            continue

        u_rate = freq.event_rates.get(n.trigger_event, 1.0)
        r_rate = freq.read_rate

        # Exact stage-aware direct cost (each distinct execution stage evaluates `nid` at most ONCE!)
        direct_cost = 0.0
        load_rate_total = 0.0
        for st_key in distinct_stages:
            if st_key[0] == "read_deferred":
                direct_cost += r_rate * eval_cost
                load_rate_total += r_rate
            elif st_key[0] == "read_lazy":
                st_u = freq.invalidation_rate(st_key[1])
                st_miss = lazy_miss_rate(st_u, r_rate)
                direct_cost += st_miss * eval_cost
                load_rate_total += st_miss
            else:  # eager
                st_u = freq.invalidation_rate(st_key[1])
                direct_cost += st_u * eval_cost
                load_rate_total += st_u

        hot_disc = _update_hot_discount(nid, nmap, known_stored)
        mat_eval = max(1.0, eval_cost - hot_disc)
        mat_cost = u_rate * (mat_eval + 1.5) + load_rate_total * 1.0 + 0.4

        if mat_cost < direct_cost:
            sid = f"mat_n{nid}"
            reason = (
                f"Accepted: shared intermediate (fanout={fanout}, distinct_stages={len(distinct_stages)}, "
                f"eval_cost={eval_cost:.1f}) mat_cost={mat_cost:.2f} < direct_cost={direct_cost:.2f}."
            )
            specs.append(MatSlotSpec(
                node_id=nid,
                state_id=sid,
                invalidation_events=(n.trigger_event,),
                owner_event=n.trigger_event,
                direct_cost_est=direct_cost,
                mat_cost_est=mat_cost,
                reason=reason,
            ))
            known_stored.add(nid)
            decisions.append(CandidateDecisionLog("static_mat", f"n{nid}", True, reason))
        else:
            decisions.append(CandidateDecisionLog(
                "static_mat", f"n{nid}", False,
                f"Rejected: mat_cost={mat_cost:.2f} >= direct_cost={direct_cost:.2f} "
                f"(fanout={fanout}, distinct_stages={len(distinct_stages)}, u={u_rate:.3f}, r={r_rate:.3f}).",
            ))

    return specs


def build_incremental_and_mat_plan(
    ir: IRGraph,
    dep: Optional[EventDependencyAnalysis] = None,
    *,
    enable_incremental: bool = False,
    force_inc_diff: bool = False,
    enable_static_mat: bool = False,
) -> IncrementalAndMatPlan:
    """Build combined incremental & static materialization plan for `plan_kernel()`."""
    dep_info = dep if dep is not None else analyze_event_dependencies(ir)
    freq = build_frequency_profile(ir)
    decisions: List[CandidateDecisionLog] = []

    joint_specs: List[JointRollingLinearSpec] = []
    inc_specs: List[IncDiffSpec] = []
    claimed_targets: Set[int] = set()

    if enable_incremental:
        joint_specs = _plan_joint_rolling_linear(ir, dep_info, freq, decisions)
        claimed_targets.update(s.target_node_id for s in joint_specs)
        inc_specs = _plan_dag_finite_diff(
            ir, dep_info, freq, claimed_targets, decisions, force_candidates=force_inc_diff
        )
        claimed_targets.update(s.target_node_id for s in inc_specs)

    resolved_policies = _resolve_auto_policies(ir, dep_info, freq, claimed_targets, decisions)

    mat_specs: List[MatSlotSpec] = []
    if enable_static_mat:
        mat_specs = _plan_static_materialization(
            ir, dep_info, freq, resolved_policies, claimed_targets, decisions
        )

    return IncrementalAndMatPlan(
        resolved_policies=resolved_policies,
        joint_rolling_specs=tuple(joint_specs),
        inc_diff_specs=tuple(inc_specs),
        mat_slot_specs=tuple(mat_specs),
        decisions=tuple(decisions),
        freq_profile=freq,
    )
