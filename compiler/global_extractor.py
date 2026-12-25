"""Global sharing-aware E-Graph DAG extractor using egraph-serialize + SciPy MILP (HiGHS).

Design principles:
- Zero custom integer programming solver code: delegates all MILP solving to
  `scipy.optimize.milp` (backed by the open-source C++ HiGHS solver).
- Lazy imports `scipy` and `numpy` so default `compiler` remains 100% stdlib-only.
- Optimizes all named outputs jointly as a single DAG objective where every shared
  subexpression (e-class) is charged strictly ONCE regardless of fan-out.
- Guarantees acyclicity via iterative lazy cycle-breaking cuts (`sum_{n in cycle} x_n <= |cycle| - 1`).
- Enforces strict wall-clock `time_limit_s` and returns structured failure diagnostics
  for clean fallback to baseline IR.
"""
from __future__ import annotations

import json
import struct
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from compiler.ir import (
    DType,
    EventDecl,
    FieldDecl,
    IRGraph,
    IRNode,
    InputEdge,
    InputRole,
    OutputDecl,
)
from compiler.verify import verify_ir

_IKEXPR_OPS = frozenset({
    "Const",
    "Field",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Neg",
    "CastF64",
    "LatestRef",
    "SampleOn",
    "RollingSum",
    "RollingCount",
    "RollingMean",
    "RollingVar",
    "RollingStd",
    "RollingMin",
    "RollingMax",
    "Ema",
    "Opaque",
})


def _bits_to_f64(bits: int) -> float:
    u = bits + (1 << 64) if bits < 0 else bits
    return struct.unpack("<d", struct.pack("<Q", u))[0]


def _parse_primitive_node(node: Dict[str, Any]) -> Any:
    op = str(node["op"])
    if op.startswith('"') and op.endswith('"'):
        return json.loads(op)
    try:
        return int(op)
    except ValueError:
        return op


def extract_output_roots_from_serialized(
    serialized: Dict[str, Any],
    expected_output_names: Sequence[str],
) -> List[Tuple[str, str]]:
    """Recover ordered [(output_name, expr_eclass), ...] from serialized OutCons chain."""
    nodes = serialized["nodes"]
    # Find all OutCons nodes; map (name, rest_eclass) -> (expr_eclass, outcons_eclass)
    outcons_by_eclass: Dict[str, List[Dict[str, Any]]] = {}
    for nid, n in nodes.items():
        if n.get("subsumed"):
            continue
        if n.get("op") == "OutCons" and len(n.get("children", [])) == 5:
            outcons_by_eclass.setdefault(n["eclass"], []).append(n)

    if not expected_output_names:
        return []

    first_name = expected_output_names[0]
    # Locate the head OutCons matching expected_output_names[0] whose chain matches all outputs
    def _walk_chain(start_node: Dict[str, Any]) -> Optional[List[Tuple[str, str]]]:
        res: List[Tuple[str, str]] = []
        cur = start_node
        idx = 0
        visited_ec: Set[str] = set()
        while idx < len(expected_output_names):
            ch = cur["children"]
            name_val = _parse_primitive_node(nodes[ch[0]])
            if name_val != expected_output_names[idx]:
                return None
            expr_ec = nodes[ch[3]]["eclass"]
            res.append((str(name_val), expr_ec))
            idx += 1
            if idx == len(expected_output_names):
                return res
            rest_ec = nodes[ch[4]]["eclass"]
            if rest_ec in visited_ec or rest_ec not in outcons_by_eclass:
                return None
            visited_ec.add(rest_ec)
            # Pick matching next OutCons
            nxt = None
            for cand in outcons_by_eclass[rest_ec]:
                if _parse_primitive_node(nodes[cand["children"][0]]) == expected_output_names[idx]:
                    nxt = cand
                    break
            if nxt is None:
                return None
            cur = nxt
        return res

    for ec_nodes in outcons_by_eclass.values():
        for n in ec_nodes:
            if _parse_primitive_node(nodes[n["children"][0]]) == first_name:
                chain = _walk_chain(n)
                if chain is not None:
                    return chain

    raise ValueError(
        f"Failed to locate complete OutCons root chain for outputs {list(expected_output_names)} "
        "in serialized e-graph."
    )


@dataclass(frozen=True)
class GlobalExtractResult:
    """Result of global sharing-aware MILP extraction."""
    success: bool
    selected_nodes_by_eclass: Dict[str, str] = field(default_factory=dict)
    objective_cost: float = 0.0
    solve_ms: float = 0.0
    cycle_cuts_added: int = 0
    num_eclasses: int = 0
    num_enodes: int = 0
    status_msg: str = ""
    timed_out: bool = False


def _filter_reachable_ikexpr(
    serialized: Dict[str, Any],
    root_eclasses: Sequence[str],
) -> Tuple[List[str], Dict[str, List[str]], Dict[str, Tuple[str, ...]]]:
    """Prune serialized e-graph to IKExpr e-classes/e-nodes reachable from root_eclasses.

    Drops subsumed nodes, non-IKExpr helper tables, and direct self-loop e-nodes.
    Returns (eclasses, nodes_by_eclass, child_ikexpr_eclasses_by_node).
    """
    all_nodes = serialized["nodes"]

    # Group valid IKExpr nodes by eclass
    raw_by_ec: Dict[str, List[str]] = {}
    child_ecs_by_node: Dict[str, Tuple[str, ...]] = {}

    for nid, n in all_nodes.items():
        if n.get("subsumed"):
            continue
        if n.get("op") not in _IKEXPR_OPS:
            continue
        ec = n["eclass"]
        # Collect unique child IKExpr e-classes (ignore primitive String/i64 children)
        ch_ecs: List[str] = []
        self_loop = False
        for ch_nid in n.get("children", []):
            ch_node = all_nodes.get(ch_nid)
            if ch_node is None:
                continue
            if ch_node.get("op") in _IKEXPR_OPS:
                ch_ec = ch_node["eclass"]
                if ch_ec == ec:
                    self_loop = True
                    break
                if ch_ec not in ch_ecs:
                    ch_ecs.append(ch_ec)
        if self_loop:
            continue
        raw_by_ec.setdefault(ec, []).append(nid)
        child_ecs_by_node[nid] = tuple(ch_ecs)

    # BFS reachability from root_eclasses
    reachable: Set[str] = set()
    q: deque[str] = deque()
    for r in root_eclasses:
        if r not in reachable:
            reachable.add(r)
            q.append(r)

    while q:
        ec = q.popleft()
        for nid in raw_by_ec.get(ec, []):
            for ch_ec in child_ecs_by_node[nid]:
                if ch_ec not in reachable:
                    reachable.add(ch_ec)
                    q.append(ch_ec)

    eclasses = sorted(reachable)
    nodes_by_ec = {ec: sorted(raw_by_ec.get(ec, [])) for ec in eclasses}
    return eclasses, nodes_by_ec, child_ecs_by_node


def _find_cycles_in_selection(
    selected_by_ec: Dict[str, str],
    child_ecs_by_node: Dict[str, Tuple[str, ...]],
) -> List[List[str]]:
    """Find elementary directed cycles (returned as lists of e-node IDs) in selected subgraph."""
    # 0=unvisited, 1=visiting, 2=visited
    color: Dict[str, int] = {ec: 0 for ec in selected_by_ec}
    cycles: List[List[str]] = []
    seen_cycle_sets: Set[frozenset[str]] = set()

    def dfs(ec: str, path_ecs: List[str]) -> None:
        color[ec] = 1
        path_ecs.append(ec)
        nid = selected_by_ec[ec]
        for ch_ec in child_ecs_by_node.get(nid, ()):
            if ch_ec not in selected_by_ec:
                continue
            st = color[ch_ec]
            if st == 1:
                idx = path_ecs.index(ch_ec)
                cyc_ecs = path_ecs[idx:]
                cyc_nids = [selected_by_ec[c] for c in cyc_ecs]
                key = frozenset(cyc_nids)
                if key not in seen_cycle_sets:
                    seen_cycle_sets.add(key)
                    cycles.append(cyc_nids)
            elif st == 0:
                dfs(ch_ec, path_ecs)
        path_ecs.pop()
        color[ec] = 2

    for ec in sorted(selected_by_ec):
        if color[ec] == 0:
            dfs(ec, [])
    return cycles


def solve_global_milp(
    serialized: Dict[str, Any],
    output_roots: Sequence[Tuple[str, str]],
    node_cost_fn: Callable[[Dict[str, Any], Dict[str, Any]], float],
    *,
    time_limit_s: float = 5.0,
    max_cycle_iters: int = 32,
) -> GlobalExtractResult:
    """Solve global sharing-aware DAG extraction using SciPy MILP (HiGHS)."""
    t0 = time.perf_counter()

    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csc_matrix
    except ImportError as exc:
        return GlobalExtractResult(
            success=False,
            solve_ms=(time.perf_counter() - t0) * 1000.0,
            status_msg=f"Optional solver dependency missing (scipy/numpy): {exc}",
        )

    root_eclasses = sorted({ec for _, ec in output_roots})
    eclasses, nodes_by_ec, child_ecs_by_node = _filter_reachable_ikexpr(serialized, root_eclasses)

    # Validate every root e-class has at least one candidate node
    for r in root_eclasses:
        if not nodes_by_ec.get(r):
            return GlobalExtractResult(
                success=False,
                solve_ms=(time.perf_counter() - t0) * 1000.0,
                status_msg=f"Root e-class {r!r} has no extractable non-self-loop IKExpr nodes.",
            )

    all_nodes = serialized["nodes"]
    ec_to_idx: Dict[str, int] = {ec: i for i, ec in enumerate(eclasses)}
    enodes: List[str] = []
    enode_to_idx: Dict[str, int] = {}
    enode_ec_idx: List[int] = []
    for ec_i, ec in enumerate(eclasses):
        for nid in nodes_by_ec[ec]:
            enode_to_idx[nid] = len(enodes)
            enodes.append(nid)
            enode_ec_idx.append(ec_i)

    n_nodes = len(enodes)
    n_classes = len(eclasses)
    n_vars = n_nodes + n_classes

    if n_nodes == 0:
        return GlobalExtractResult(
            success=False,
            solve_ms=(time.perf_counter() - t0) * 1000.0,
            status_msg="No candidate IKExpr e-nodes available.",
        )

    # Objective: minimize sum_{n} cost(n) * x_n  (y_c has 0 direct cost)
    c_obj = np.zeros(n_vars, dtype=np.float64)
    for ni, nid in enumerate(enodes):
        c_obj[ni] = float(node_cost_fn(all_nodes[nid], all_nodes))

    # Variable bounds: x_n in [0, 1], y_c in [0, 1], root y_c = 1
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    for r in root_eclasses:
        lb[n_nodes + ec_to_idx[r]] = 1.0

    integrality = np.ones(n_vars, dtype=np.int8)

    # Build sparse constraint rows:
    # 1) For each e-class c: sum_{n in c} x_n - y_c == 0
    # 2) For each e-node n and each child IKExpr e-class c': x_n - y_{c'} <= 0
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    c_lb: List[float] = []
    c_ub: List[float] = []
    row_idx = 0

    for ec_i, ec in enumerate(eclasses):
        for nid in nodes_by_ec[ec]:
            rows.append(row_idx)
            cols.append(enode_to_idx[nid])
            vals.append(1.0)
        rows.append(row_idx)
        cols.append(n_nodes + ec_i)
        vals.append(-1.0)
        c_lb.append(0.0)
        c_ub.append(0.0)
        row_idx += 1

    for ni, nid in enumerate(enodes):
        for ch_ec in child_ecs_by_node[nid]:
            if ch_ec not in ec_to_idx:
                continue
            rows.append(row_idx)
            cols.append(ni)
            vals.append(1.0)
            rows.append(row_idx)
            cols.append(n_nodes + ec_to_idx[ch_ec])
            vals.append(-1.0)
            c_lb.append(-np.inf)
            c_ub.append(0.0)
            row_idx += 1

    cycle_cuts = 0
    for _ in range(max_cycle_iters):
        elapsed = time.perf_counter() - t0
        remaining = time_limit_s - elapsed
        if remaining <= 0.001:
            return GlobalExtractResult(
                success=False,
                solve_ms=elapsed * 1000.0,
                cycle_cuts_added=cycle_cuts,
                num_eclasses=n_classes,
                num_enodes=n_nodes,
                status_msg=f"MILP extraction timed out after {elapsed:.3f}s (limit={time_limit_s}s).",
                timed_out=True,
            )

        A = csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars), dtype=np.float64)
        constraints = LinearConstraint(A, np.array(c_lb, dtype=np.float64), np.array(c_ub, dtype=np.float64))
        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=constraints,
            options={"time_limit": float(remaining), "disp": False},
        )

        if res.x is None or res.status not in (0,):
            timed_out = (res.status == 1) or ((time.perf_counter() - t0) >= time_limit_s)
            return GlobalExtractResult(
                success=False,
                solve_ms=(time.perf_counter() - t0) * 1000.0,
                cycle_cuts_added=cycle_cuts,
                num_eclasses=n_classes,
                num_enodes=n_nodes,
                status_msg=f"HiGHS MILP did not find proven optimal solution (status={res.status}: {res.message})",
                timed_out=timed_out,
            )

        selected_by_ec: Dict[str, str] = {}
        for ec_i, ec in enumerate(eclasses):
            if res.x[n_nodes + ec_i] > 0.5:
                # Pick the selected node in this e-class
                chosen_nid = None
                for nid in nodes_by_ec[ec]:
                    if res.x[enode_to_idx[nid]] > 0.5:
                        chosen_nid = nid
                        break
                if chosen_nid is None:
                    return GlobalExtractResult(
                        success=False,
                        solve_ms=(time.perf_counter() - t0) * 1000.0,
                        status_msg=f"Inconsistent MILP assignment for e-class {ec!r}.",
                    )
                selected_by_ec[ec] = chosen_nid

        cycles = _find_cycles_in_selection(selected_by_ec, child_ecs_by_node)
        if not cycles:
            return GlobalExtractResult(
                success=True,
                selected_nodes_by_eclass=selected_by_ec,
                objective_cost=float(res.fun),
                solve_ms=(time.perf_counter() - t0) * 1000.0,
                cycle_cuts_added=cycle_cuts,
                num_eclasses=n_classes,
                num_enodes=n_nodes,
                status_msg="optimal_acyclic",
            )

        # Add lazy cycle-breaking cuts: sum_{n in cycle} x_n <= |cycle| - 1
        for cyc in cycles:
            for nid in cyc:
                rows.append(row_idx)
                cols.append(enode_to_idx[nid])
                vals.append(1.0)
            c_lb.append(-np.inf)
            c_ub.append(float(len(cyc) - 1))
            row_idx += 1
            cycle_cuts += 1

    return GlobalExtractResult(
        success=False,
        solve_ms=(time.perf_counter() - t0) * 1000.0,
        cycle_cuts_added=cycle_cuts,
        num_eclasses=n_classes,
        num_enodes=n_nodes,
        status_msg=f"Exceeded max_cycle_iters={max_cycle_iters} without eliminating all cycles.",
    )


def exhaustive_extract_optimal(
    serialized: Dict[str, Any],
    output_roots: Sequence[Tuple[str, str]],
    node_cost_fn: Callable[[Dict[str, Any], Dict[str, Any]], float],
    *,
    max_combinations: int = 50000,
) -> Tuple[float, Dict[str, str]]:
    """Brute-force exact DAG optimum for SMALL test graphs (verification oracle ONLY)."""
    root_eclasses = sorted({ec for _, ec in output_roots})
    eclasses, nodes_by_ec, child_ecs_by_node = _filter_reachable_ikexpr(serialized, root_eclasses)
    all_nodes = serialized["nodes"]
    costs = {nid: float(node_cost_fn(all_nodes[nid], all_nodes)) for ec in eclasses for nid in nodes_by_ec[ec]}

    best_cost = float("inf")
    best_sel: Dict[str, str] = {}
    visited_states = 0

    def dfs_choose(pending: List[str], chosen: Dict[str, str], cur_cost: float) -> None:
        nonlocal best_cost, best_sel, visited_states
        if cur_cost >= best_cost:
            return
        # Pop next undecided e-class
        while pending and pending[-1] in chosen:
            pending.pop()
        if not pending:
            visited_states += 1
            if not _find_cycles_in_selection(chosen, child_ecs_by_node):
                if cur_cost < best_cost:
                    best_cost = cur_cost
                    best_sel = dict(chosen)
            return
        if visited_states > max_combinations:
            raise RuntimeError(f"Exhaustive oracle exceeded max_combinations={max_combinations}")

        ec = pending[-1]
        for nid in nodes_by_ec[ec]:
            chosen[ec] = nid
            next_pending = list(pending[:-1])
            for ch_ec in child_ecs_by_node[nid]:
                if ch_ec not in chosen:
                    next_pending.append(ch_ec)
            dfs_choose(next_pending, chosen, cur_cost + costs[nid])
            del chosen[ec]

    dfs_choose(list(root_eclasses), {}, 0.0)
    return best_cost, best_sel


def selected_dag_to_ir(
    selected_by_ec: Dict[str, str],
    output_roots: Sequence[Tuple[str, str]],
    serialized: Dict[str, Any],
    orig_ir: IRGraph,
) -> Tuple[Optional[IRGraph], List[str]]:
    """Rebuild a verified immutable IRGraph from globally selected e-nodes."""
    notes: List[str] = []
    all_nodes = serialized["nodes"]

    # Pre-populate all declared field nodes so EventDecl/FieldDecl stay dangling-free
    ir_nodes: List[IRNode] = []
    field_key_to_nid: Dict[Tuple[str, str], int] = {}
    new_events: List[EventDecl] = []
    orig_nmap = orig_ir.node_map()

    for ev in orig_ir.events:
        new_fields: List[FieldDecl] = []
        for f in ev.fields:
            nid = len(ir_nodes)
            orig_fnode = orig_nmap[f.node_id]
            ir_nodes.append(
                IRNode(
                    node_id=nid,
                    op="field",
                    dtype=f.dtype,
                    inputs=(),
                    trigger_event=ev.name,
                    params=orig_fnode.params,
                )
            )
            field_key_to_nid[(ev.name, f.name)] = nid
            new_fields.append(
                FieldDecl(name=f.name, dtype=f.dtype, event_name=ev.name, node_id=nid)
            )
        new_events.append(
            EventDecl(name=ev.name, fields=tuple(new_fields), expected_freq=ev.expected_freq)
        )

    ec_to_ir_nid: Dict[str, int] = {}

    def _edge_role(child_node: IRNode) -> InputRole:
        if child_node.op == "const":
            return InputRole.CONST
        if child_node.is_passive or child_node.op == "latest_ref":
            return InputRole.PASSIVE
        return InputRole.ACTIVE

    def _infer_arith_trigger(in_nodes: List[IRNode]) -> Tuple[Optional[str], bool]:
        active_events = {
            c.trigger_event for c in in_nodes if c.trigger_event is not None and not c.is_passive
        }
        has_passive_in = any(c.is_passive or c.op == "latest_ref" for c in in_nodes)
        if len(active_events) > 1:
            raise ValueError(f"Illegal cross-event arithmetic merge: {sorted(active_events)}")
        if len(active_events) == 1:
            return next(iter(active_events)), False
        if has_passive_in:
            return None, True
        return None, False

    def _propagate_missing(in_nodes: List[IRNode]) -> Optional[str]:
        for c in in_nodes:
            if c.missing_semantics is not None:
                return c.missing_semantics
        return None

    def _child_ec(ch_nid: str) -> str:
        return all_nodes[ch_nid]["eclass"]

    def _child_lit(ch_nid: str) -> Any:
        return _parse_primitive_node(all_nodes[ch_nid])

    def build_ec(ec: str) -> int:
        if ec in ec_to_ir_nid:
            return ec_to_ir_nid[ec]
        ser_nid = selected_by_ec[ec]
        n = all_nodes[ser_nid]
        op = n["op"]
        ch = n["children"]

        if op == "Field":
            ev_name = str(_child_lit(ch[0]))
            f_name = str(_child_lit(ch[1]))
            ir_nid = field_key_to_nid[(ev_name, f_name)]
            ec_to_ir_nid[ec] = ir_nid
            return ir_nid

        if op == "Const":
            bits = int(_child_lit(ch[0]))
            val = _bits_to_f64(bits)
            ir_nid = len(ir_nodes)
            ir_nodes.append(
                IRNode(
                    node_id=ir_nid,
                    op="const",
                    dtype=DType.FLOAT64,
                    inputs=(),
                    trigger_event=None,
                    params=(("value", val),),
                )
            )
            ec_to_ir_nid[ec] = ir_nid
            return ir_nid

        if op in ("Add", "Sub", "Mul", "Div"):
            op_map = {"Add": "add", "Sub": "sub", "Mul": "mul", "Div": "div"}
            c0 = build_ec(_child_ec(ch[0]))
            c1 = build_ec(_child_ec(ch[1]))
            n0, n1 = ir_nodes[c0], ir_nodes[c1]
            trig, is_pas = _infer_arith_trigger([n0, n1])
            ir_nid = len(ir_nodes)
            ir_nodes.append(
                IRNode(
                    node_id=ir_nid,
                    op=op_map[op],
                    dtype=DType.FLOAT64,
                    inputs=(InputEdge(c0, _edge_role(n0)), InputEdge(c1, _edge_role(n1))),
                    trigger_event=trig,
                    is_passive=is_pas,
                    missing_semantics=_propagate_missing([n0, n1]),
                )
            )
            ec_to_ir_nid[ec] = ir_nid
            return ir_nid

        if op in ("Neg", "CastF64"):
            op_name = "neg" if op == "Neg" else "cast_f64"
            c0 = build_ec(_child_ec(ch[0]))
            n0 = ir_nodes[c0]
            trig, is_pas = _infer_arith_trigger([n0])
            ir_nid = len(ir_nodes)
            ir_nodes.append(
                IRNode(
                    node_id=ir_nid,
                    op=op_name,
                    dtype=DType.FLOAT64,
                    inputs=(InputEdge(c0, _edge_role(n0)),),
                    trigger_event=trig,
                    is_passive=is_pas,
                    missing_semantics=_propagate_missing([n0]),
                )
            )
            ec_to_ir_nid[ec] = ir_nid
            return ir_nid

        if op == "LatestRef":
            c0 = build_ec(_child_ec(ch[0]))
            src_ev = str(_child_lit(ch[1]))
            missing_sem = str(_child_lit(ch[2]))
            dt = DType(str(_child_lit(ch[3])))
            ir_nid = len(ir_nodes)
            ir_nodes.append(
                IRNode(
                    node_id=ir_nid,
                    op="latest_ref",
                    dtype=dt,
                    inputs=(InputEdge(c0, InputRole.PASSIVE),),
                    trigger_event=None,
                    source_event=src_ev,
                    is_passive=True,
                    missing_semantics=missing_sem,
                    params=(("source_node", c0),),
                )
            )
            ec_to_ir_nid[ec] = ir_nid
            return ir_nid

        if op == "SampleOn":
            c0 = build_ec(_child_ec(ch[0]))
            n0 = ir_nodes[c0]
            trig_ev = str(_child_lit(ch[1]))
            dt = DType(str(_child_lit(ch[2])))
            ir_nid = len(ir_nodes)
            ir_nodes.append(
                IRNode(
                    node_id=ir_nid,
                    op="sample_on",
                    dtype=dt,
                    inputs=(InputEdge(c0, _edge_role(n0)),),
                    trigger_event=trig_ev,
                    is_passive=False,
                    missing_semantics=_propagate_missing([n0]),
                )
            )
            ec_to_ir_nid[ec] = ir_nid
            return ir_nid

        if op == "RollingCount":
            wf_id = int(_child_lit(ch[0]))
            w = int(_child_lit(ch[1]))
            trig_ev = str(_child_lit(ch[2]))
            ws = str(_child_lit(ch[3]))
            ir_nid = len(ir_nodes)
            ir_nodes.append(
                IRNode(
                    node_id=ir_nid,
                    op="rolling_count",
                    dtype=DType.FLOAT64,
                    inputs=(),
                    trigger_event=trig_ev,
                    window_family_id=wf_id,
                    window_size=w,
                    warmup_semantics=ws,
                )
            )
            ec_to_ir_nid[ec] = ir_nid
            return ir_nid

        rolling_map = {
            "RollingSum": "rolling_sum",
            "RollingMean": "rolling_mean",
            "RollingVar": "rolling_variance",
            "RollingStd": "rolling_stddev",
            "RollingMin": "rolling_min",
            "RollingMax": "rolling_max",
        }
        if op in rolling_map:
            c0 = build_ec(_child_ec(ch[0]))
            n0 = ir_nodes[c0]
            wf_id = int(_child_lit(ch[1]))
            w = int(_child_lit(ch[2]))
            trig_ev = str(_child_lit(ch[3]))
            ws = str(_child_lit(ch[4]))
            ir_nid = len(ir_nodes)
            ir_nodes.append(
                IRNode(
                    node_id=ir_nid,
                    op=rolling_map[op],
                    dtype=DType.FLOAT64,
                    inputs=(InputEdge(c0, _edge_role(n0)),),
                    trigger_event=trig_ev,
                    window_family_id=wf_id,
                    window_size=w,
                    warmup_semantics=ws,
                )
            )
            ec_to_ir_nid[ec] = ir_nid
            return ir_nid

        if op == "Ema":
            c0 = build_ec(_child_ec(ch[0]))
            n0 = ir_nodes[c0]
            alpha = _bits_to_f64(int(_child_lit(ch[1])))
            trig_ev = str(_child_lit(ch[2]))
            ir_nid = len(ir_nodes)
            ir_nodes.append(
                IRNode(
                    node_id=ir_nid,
                    op="ema",
                    dtype=DType.FLOAT64,
                    inputs=(InputEdge(c0, _edge_role(n0)),),
                    trigger_event=trig_ev,
                    params=(("alpha", alpha),),
                )
            )
            ec_to_ir_nid[ec] = ir_nid
            return ir_nid

        raise ValueError(f"Unsupported serialized op {op!r} during IR reconstruction.")

    orig_out_map = orig_ir.output_map()
    new_outputs: List[OutputDecl] = []
    try:
        for out_name, root_ec in output_roots:
            ir_nid = build_ec(root_ec)
            orig_o = orig_out_map[out_name]
            new_outputs.append(
                OutputDecl(
                    name=orig_o.name,
                    node_id=ir_nid,
                    policy=orig_o.policy,
                    expected_read_freq=orig_o.expected_read_freq,
                )
            )
    except Exception as exc:
        notes.append(f"Failed to reconstruct IR from global MILP selection: {exc}")
        return None, notes

    new_ir = IRGraph(
        name=orig_ir.name,
        layout=orig_ir.layout,
        events=tuple(new_events),
        window_families=orig_ir.window_families,
        nodes=tuple(ir_nodes),
        outputs=tuple(new_outputs),
        algebraic_opt=orig_ir.algebraic_opt,
    )
    try:
        verify_ir(new_ir)
    except Exception as exc:
        notes.append(f"verify_ir rejected globally extracted IR: {exc}")
        return None, notes

    return new_ir, notes
