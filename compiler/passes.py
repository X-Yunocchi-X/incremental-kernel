"""Semantic-safe IR optimization passes: DCE, CSE, and optional basic algebraic optimization.

Pure Python standard library, zero external dependencies.
Design invariants:
- Never mutates the input IRGraph; always returns a verified new IRGraph.
- DCE uses the dangling-free policy: preserves all declared EventDecl/FieldDecl
  and their `field` declaration nodes (never mutating external input Schema).
- CSE uses full structural tuple equality (never hash-only matching), distinguishes
  +0.0 from -0.0, normalizes add/mul commutativity with (node_id, role) binding,
  and keeps `latest_ref` input edge and `params["source_node"]` strictly synchronized.
- Optional `algebraic_opt=True` applies only finite, deterministic, NaN-preserving
  rewrites (same-domain add/mul associativity+commutativity normalization and simple
  common-factor extraction), gated by post-(CSE+DCE) global live arithmetic node count
  so existing shared subexpressions are never harmed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from compiler.ir import (
    DType,
    EventDecl,
    FieldDecl,
    IRGraph,
    IRNode,
    InputEdge,
    InputRole,
    OutputDecl,
    ROLLING_OPS,
)
from compiler.verify import verify_ir

_ARITH_OPS = frozenset({"add", "sub", "mul", "div", "neg"})
_COMMUTATIVE_OPS = frozenset({"add", "mul"})


@dataclass(frozen=True)
class OptimizationStats:
    initial_total_nodes: int
    final_total_nodes: int
    initial_live_compute_nodes: int
    final_live_compute_nodes: int
    initial_arith_nodes: int
    final_arith_nodes: int
    initial_rolling_nodes: int
    final_rolling_nodes: int
    dce_eliminated: int
    cse_eliminated: int
    assoc_rewrites: int
    factor_rewrites: int
    iterations: int
    reached_fixed_point: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "initial_total_nodes": self.initial_total_nodes,
            "final_total_nodes": self.final_total_nodes,
            "initial_live_compute_nodes": self.initial_live_compute_nodes,
            "final_live_compute_nodes": self.final_live_compute_nodes,
            "initial_arith_nodes": self.initial_arith_nodes,
            "final_arith_nodes": self.final_arith_nodes,
            "initial_rolling_nodes": self.initial_rolling_nodes,
            "final_rolling_nodes": self.final_rolling_nodes,
            "dce_eliminated": self.dce_eliminated,
            "cse_eliminated": self.cse_eliminated,
            "assoc_rewrites": self.assoc_rewrites,
            "factor_rewrites": self.factor_rewrites,
            "iterations": self.iterations,
            "reached_fixed_point": self.reached_fixed_point,
        }


@dataclass(frozen=True)
class OptimizationResult:
    ir: IRGraph
    stats: OptimizationStats


def _topo_order_ids(ir: IRGraph) -> List[int]:
    nmap = ir.node_map()
    visited: Set[int] = set()
    order: List[int] = []

    def visit(nid: int) -> None:
        if nid in visited:
            return
        visited.add(nid)
        for edge in nmap[nid].inputs:
            visit(edge.node_id)
        order.append(nid)

    for n in ir.nodes:
        visit(n.node_id)
    return order


def _live_node_set(ir: IRGraph) -> Set[int]:
    """Return all nodes reachable backwards from outputs along active, passive, and const edges."""
    nmap = ir.node_map()
    live: Set[int] = set()
    stack: List[int] = [o.node_id for o in ir.outputs]
    while stack:
        nid = stack.pop()
        if nid in live:
            continue
        live.add(nid)
        for edge in nmap[nid].inputs:
            if edge.node_id not in live:
                stack.append(edge.node_id)
    return live


def _count_live_metrics(ir: IRGraph) -> Tuple[int, int, int]:
    """Return (live_compute_nodes, live_arith_nodes, live_rolling_nodes)."""
    live = _live_node_set(ir)
    live_compute = 0
    live_arith = 0
    live_rolling = 0
    for n in ir.nodes:
        if n.node_id not in live:
            continue
        if n.op not in ("field", "const"):
            live_compute += 1
        if n.op in _ARITH_OPS:
            live_arith += 1
        if n.op in ROLLING_OPS:
            live_rolling += 1
    return live_compute, live_arith, live_rolling


def _sync_latest_params(op: str, params: Tuple[Tuple[str, Any], ...], inputs: Tuple[InputEdge, ...]) -> Tuple[Tuple[str, Any], ...]:
    if op != "latest_ref" or not inputs:
        return params
    new_src = inputs[0].node_id
    out: List[Tuple[str, Any]] = []
    found = False
    for k, v in params:
        if k == "source_node":
            out.append((k, new_src))
            found = True
        else:
            out.append((k, v))
    if not found:
        out.append(("source_node", new_src))
    return tuple(out)


def _rebuild_compact(
    ir: IRGraph,
    kept_nodes: List[IRNode],
    id_remap: Dict[int, int],
) -> IRGraph:
    """Compactly renumber `kept_nodes` (0..M-1) and update all references consistently."""
    new_id_of_old: Dict[int, int] = {}
    for idx, n in enumerate(kept_nodes):
        new_id_of_old[n.node_id] = idx

    def resolve(old_id: int) -> int:
        cur = old_id
        seen: Set[int] = set()
        while cur in id_remap and id_remap[cur] != cur and cur not in seen:
            seen.add(cur)
            cur = id_remap[cur]
        return new_id_of_old[cur]

    new_nodes: List[IRNode] = []
    for idx, n in enumerate(kept_nodes):
        new_inputs = tuple(InputEdge(resolve(e.node_id), e.role) for e in n.inputs)
        new_params = _sync_latest_params(n.op, n.params, new_inputs)
        new_nodes.append(
            IRNode(
                node_id=idx,
                op=n.op,
                dtype=n.dtype,
                inputs=new_inputs,
                trigger_event=n.trigger_event,
                source_event=n.source_event,
                is_passive=n.is_passive,
                window_family_id=n.window_family_id,
                window_size=n.window_size,
                missing_semantics=n.missing_semantics,
                warmup_semantics=n.warmup_semantics,
                params=new_params,
            )
        )

    new_events = tuple(
        EventDecl(
            name=ev.name,
            expected_freq=ev.expected_freq,
            fields=tuple(
                FieldDecl(
                    name=f.name,
                    dtype=f.dtype,
                    event_name=f.event_name,
                    node_id=resolve(f.node_id),
                )
                for f in ev.fields
            ),
        )
        for ev in ir.events
    )

    new_outputs = tuple(
        OutputDecl(
            name=o.name,
            node_id=resolve(o.node_id),
            policy=o.policy,
            expected_read_freq=o.expected_read_freq,
        )
        for o in ir.outputs
    )

    return IRGraph(
        name=ir.name,
        layout=ir.layout,
        events=new_events,
        window_families=ir.window_families,
        nodes=tuple(new_nodes),
        outputs=new_outputs,
        algebraic_opt=ir.algebraic_opt,
    )


def dce_pass(ir: IRGraph) -> Tuple[IRGraph, int]:
    """Dead Code Elimination (dangling-free): keeps all declared `field` nodes and live nodes."""
    live = _live_node_set(ir)
    kept: List[IRNode] = []
    eliminated = 0
    for n in ir.nodes:
        # Preserve all `field` declaration nodes so FieldDecl.node_id is never dangling.
        if n.op == "field" or n.node_id in live:
            kept.append(n)
        else:
            eliminated += 1
    if eliminated == 0:
        return ir, 0
    return _rebuild_compact(ir, kept, {}), eliminated


def _normalize_param_value(op: str, key: str, val: Any) -> Any:
    if op == "const" and key == "value":
        fv = float(val)
        # Strictly distinguish +0.0 and -0.0 in normal and algebraic modes
        return (fv, math.copysign(1.0, fv))
    return val


def _semantic_key(node: IRNode, norm_inputs: Tuple[Tuple[int, str], ...], norm_params: Tuple[Tuple[str, Any], ...]) -> Tuple[Any, ...]:
    """Full structural semantic key (exact tuple equality, never hash-only)."""
    key_params = tuple(
        (k, _normalize_param_value(node.op, k, v))
        for k, v in norm_params
    )
    return (
        node.op,
        node.dtype.value,
        norm_inputs,
        node.trigger_event,
        node.source_event,
        node.is_passive,
        node.window_family_id,
        node.window_size,
        node.missing_semantics,
        node.warmup_semantics,
        key_params,
    )


def cse_pass(ir: IRGraph) -> Tuple[IRGraph, int]:
    """Semantic-safe Common Subexpression Elimination in deterministic topological order."""
    nmap = ir.node_map()
    order = _topo_order_ids(ir)

    remap: Dict[int, int] = {}
    seen: Dict[Tuple[Any, ...], int] = {}
    kept: List[IRNode] = []
    eliminated = 0

    for nid in order:
        n = nmap[nid]
        remapped_edges = tuple(InputEdge(remap[e.node_id], e.role) for e in n.inputs)
        if n.op in _COMMUTATIVE_OPS and len(remapped_edges) == 2:
            # Commutative normalization keeping (node_id, role) bound together
            ordered_edges = tuple(sorted(remapped_edges, key=lambda e: (e.node_id, e.role.value)))
        else:
            ordered_edges = remapped_edges

        synced_params = _sync_latest_params(n.op, n.params, ordered_edges)
        norm_inputs = tuple((e.node_id, e.role.value) for e in ordered_edges)
        key = _semantic_key(n, norm_inputs, synced_params)

        if key in seen:
            remap[nid] = seen[key]
            eliminated += 1
        else:
            remap[nid] = nid
            seen[key] = nid
            kept.append(
                IRNode(
                    node_id=nid,
                    op=n.op,
                    dtype=n.dtype,
                    inputs=ordered_edges,
                    trigger_event=n.trigger_event,
                    source_event=n.source_event,
                    is_passive=n.is_passive,
                    window_family_id=n.window_family_id,
                    window_size=n.window_size,
                    missing_semantics=n.missing_semantics,
                    warmup_semantics=n.warmup_semantics,
                    params=synced_params,
                )
            )

    if eliminated == 0 and all(k.inputs == nmap[k.node_id].inputs for k in kept):
        return ir, 0
    return _rebuild_compact(ir, kept, remap), eliminated


def _same_domain(a: IRNode, b: IRNode) -> bool:
    return (
        a.trigger_event == b.trigger_event
        and a.is_passive == b.is_passive
        and a.missing_semantics == b.missing_semantics
        and a.dtype == b.dtype
    )


def _flatten_assoc_terms(nmap: Dict[int, IRNode], root: IRNode) -> List[InputEdge]:
    """Collect associative leaves of `root.op` strictly inside the same event/passive/missing domain."""
    op = root.op
    terms: List[InputEdge] = []

    def collect(edge: InputEdge) -> None:
        child = nmap[edge.node_id]
        if child.op == op and _same_domain(child, root):
            for sub in child.inputs:
                collect(sub)
        else:
            terms.append(edge)

    for e in root.inputs:
        collect(e)
    return terms


def _apply_candidate_replacement(
    ir: IRGraph,
    target_id: int,
    new_nodes_to_append: List[IRNode],
    replacement_id: int,
) -> IRGraph:
    """Replace all references to `target_id` with `replacement_id` and run CSE+DCE."""
    all_nodes = list(ir.nodes) + new_nodes_to_append
    remap = {target_id: replacement_id}
    cand = _rebuild_compact(ir, all_nodes, remap)
    cand, _ = cse_pass(cand)
    cand, _ = dce_pass(cand)
    return cand


def _assoc_normalize_step(ir: IRGraph) -> Tuple[IRGraph, int]:
    """One deterministic pass of associative+commutative canonicalization for add/mul.

    Accepts a candidate rewrite ONLY if post-(CSE+DCE) live arithmetic node count does
    not increase (prevents breaking existing shared subexpressions).
    """
    cur = ir
    rewrites = 0
    cur_live_arith = _count_live_metrics(cur)[1]

    # Iterate over snapshot of node IDs in current graph
    for nid in list(_topo_order_ids(cur)):
        nmap = cur.node_map()
        if nid not in nmap:
            continue
        node = nmap[nid]
        if node.op not in _COMMUTATIVE_OPS or len(node.inputs) != 2:
            continue
        terms = _flatten_assoc_terms(nmap, node)
        if len(terms) < 3:
            continue

        # Sort terms deterministically by (role, node_id) and build canonical left-associated chain
        sorted_terms = sorted(terms, key=lambda e: (e.role.value, e.node_id))

        # Check if current tree already matches this exact canonical left-associated chain
        already_canonical = True
        cur_check = node
        for idx in range(len(sorted_terms) - 1, 1, -1):
            if cur_check.op != node.op or cur_check.inputs[1] != sorted_terms[idx]:
                already_canonical = False
                break
            cur_check = nmap[cur_check.inputs[0].node_id]
        if already_canonical:
            if cur_check.op != node.op or cur_check.inputs != (sorted_terms[0], sorted_terms[1]):
                already_canonical = False
        if already_canonical:
            continue

        # Build canonical left-associated chain as fresh nodes
        next_id = len(cur.nodes)
        appended: List[IRNode] = []
        acc_edge = sorted_terms[0]
        for term in sorted_terms[1:]:
            lhs_e, rhs_e = tuple(sorted((acc_edge, term), key=lambda e: (e.node_id, e.role.value)))
            new_n = IRNode(
                node_id=next_id,
                op=node.op,
                dtype=node.dtype,
                inputs=(lhs_e, rhs_e),
                trigger_event=node.trigger_event,
                source_event=node.source_event,
                is_passive=node.is_passive,
                missing_semantics=node.missing_semantics,
            )
            appended.append(new_n)
            acc_role = InputRole.PASSIVE if node.is_passive else (InputRole.CONST if node.trigger_event is None else InputRole.ACTIVE)
            acc_edge = InputEdge(next_id, acc_role)
            next_id += 1

        cand = _apply_candidate_replacement(cur, nid, appended, appended[-1].node_id)
        cand_arith = _count_live_metrics(cand)[1]
        # Only accept if live arithmetic nodes do not increase (and graph actually changed)
        if cand_arith <= cur_live_arith and cand.to_json() != cur.to_json():
            cur = cand
            cur_live_arith = cand_arith
            rewrites += 1
            # Restart cleanly on updated IDs in next outer iteration
            break

    return cur, rewrites


def _common_factor_step(ir: IRGraph) -> Tuple[IRGraph, int]:
    """One deterministic pass of simple common-factor extraction: a*b + a*c -> a*(b+c).

    Accepts a candidate rewrite ONLY if post-(CSE+DCE) global live arithmetic node count
    STRICTLY decreases (accounts for existing CSE sharing across all outputs).
    """
    cur = ir
    rewrites = 0
    cur_arith = _count_live_metrics(cur)[1]

    for nid in list(_topo_order_ids(cur)):
        nmap = cur.node_map()
        if nid not in nmap:
            continue
        node = nmap[nid]
        if node.op != "add" or len(node.inputs) != 2:
            continue
        e_l, e_r = node.inputs
        nl, nr = nmap[e_l.node_id], nmap[e_r.node_id]
        if nl.op != "mul" or nr.op != "mul":
            continue
        if not (_same_domain(nl, node) and _same_domain(nr, node)):
            continue

        # Find a shared factor edge (a) and remaining factors (b, c)
        l0, l1 = nl.inputs
        r0, r1 = nr.inputs
        match: Optional[Tuple[InputEdge, InputEdge, InputEdge]] = None
        if l0 == r0:
            match = (l0, l1, r1)
        elif l0 == r1:
            match = (l0, l1, r0)
        elif l1 == r0:
            match = (l1, l0, r1)
        elif l1 == r1:
            match = (l1, l0, r0)
        if match is None:
            continue

        a_e, b_e, c_e = match
        # Ensure inner b + c stays in the same trigger/passive/missing domain
        nb, nc = nmap[b_e.node_id], nmap[c_e.node_id]
        inner_active = {
            x.trigger_event
            for e, x in ((b_e, nb), (c_e, nc))
            if e.role == InputRole.ACTIVE and x.trigger_event is not None
        }
        if len(inner_active) > 1:
            continue
        inner_trig = next(iter(inner_active)) if len(inner_active) == 1 else None
        inner_passive = (inner_trig is None) and (nb.is_passive or nc.is_passive)
        inner_missing = "nan_until_source_arrives" if (nb.missing_semantics or nc.missing_semantics) else None

        next_id = len(cur.nodes)
        add_edges = tuple(sorted((b_e, c_e), key=lambda e: (e.node_id, e.role.value)))
        inner_add = IRNode(
            node_id=next_id,
            op="add",
            dtype=node.dtype,
            inputs=add_edges,
            trigger_event=inner_trig,
            is_passive=inner_passive,
            missing_semantics=inner_missing,
        )
        inner_role = InputRole.PASSIVE if inner_passive else (InputRole.CONST if inner_trig is None else InputRole.ACTIVE)
        mul_edges = tuple(sorted((a_e, InputEdge(next_id, inner_role)), key=lambda e: (e.node_id, e.role.value)))
        outer_mul = IRNode(
            node_id=next_id + 1,
            op="mul",
            dtype=node.dtype,
            inputs=mul_edges,
            trigger_event=node.trigger_event,
            is_passive=node.is_passive,
            missing_semantics=node.missing_semantics,
        )

        cand = _apply_candidate_replacement(cur, nid, [inner_add, outer_mul], outer_mul.node_id)
        cand_arith = _count_live_metrics(cand)[1]
        if cand_arith < cur_arith:
            cur = cand
            cur_arith = cand_arith
            rewrites += 1
            break

    return cur, rewrites


def optimize_ir(ir: IRGraph, max_algebraic_iters: int = 8) -> OptimizationResult:
    """Run semantic-safe CSE, DCE, and optional basic algebraic optimization.

    Never mutates `ir`. Always verifies the resulting IRGraph.
    """
    verify_ir(ir)
    init_total = len(ir.nodes)
    init_live, init_arith, init_roll = _count_live_metrics(ir)

    cur = ir
    total_cse = 0
    total_dce = 0
    total_assoc = 0
    total_factor = 0
    iters = 0
    reached_fp = True

    # Baseline CSE + DCE (always enabled)
    cur, c = cse_pass(cur)
    total_cse += c
    cur, d = dce_pass(cur)
    total_dce += d

    if cur.algebraic_opt:
        reached_fp = False
        for it in range(1, max_algebraic_iters + 1):
            iters = it
            changed = False
            cur, a_cnt = _assoc_normalize_step(cur)
            if a_cnt > 0:
                total_assoc += a_cnt
                changed = True
            cur, f_cnt = _common_factor_step(cur)
            if f_cnt > 0:
                total_factor += f_cnt
                changed = True
            cur, c2 = cse_pass(cur)
            if c2 > 0:
                total_cse += c2
                changed = True
            cur, d2 = dce_pass(cur)
            if d2 > 0:
                total_dce += d2
                changed = True
            if not changed:
                reached_fp = True
                break
    else:
        iters = 1
        reached_fp = True

    verify_ir(cur)
    final_total = len(cur.nodes)
    final_live, final_arith, final_roll = _count_live_metrics(cur)

    stats = OptimizationStats(
        initial_total_nodes=init_total,
        final_total_nodes=final_total,
        initial_live_compute_nodes=init_live,
        final_live_compute_nodes=final_live,
        initial_arith_nodes=init_arith,
        final_arith_nodes=final_arith,
        initial_rolling_nodes=init_roll,
        final_rolling_nodes=final_roll,
        dce_eliminated=total_dce,
        cse_eliminated=total_cse,
        assoc_rewrites=total_assoc,
        factor_rewrites=total_factor,
        iterations=iters,
        reached_fixed_point=reached_fp,
    )
    return OptimizationResult(ir=cur, stats=stats)
