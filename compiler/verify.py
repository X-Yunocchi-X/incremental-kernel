"""Semantic verifier for incremental-kernel lightweight IR.

Checks:
1. Event and field uniqueness & valid C/Python identifiers.
2. Window family legality (positive integer windows, no duplicates; variance/stddev require w >= 2).
3. Strict prohibition of nested rolling windows (no rolling op consuming another rolling op).
4. Valid input references, no dangling node IDs, and acyclic DAG (3-color DFS cycle detection).
5. Trigger & sampling semantics:
   - No illegal direct cross-event references without explicit latest/passive.
   - latest_ref preserves source_event, source node identity, and missing_semantics.
   - Every stateful/output expression must have a well-defined trigger event (or explicit sample_on).
6. Valid operation parameters (finite constants, EMA 0 < alpha <= 1, supported dtypes).
7. Output name uniqueness, valid identifier, and valid policy/frequency metadata.
"""
from __future__ import annotations

import keyword
import math
import re
from typing import Dict, List, Set

from compiler.ir import (
    DType,
    IRGraph,
    IRNode,
    InputRole,
    LayoutPolicy,
    ROLLING_OPS,
    ReadPolicy,
    SemanticError,
    VARIANCE_OPS,
)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CPP_RESERVED = frozenset({
    "alignas", "alignof", "and", "asm", "auto", "bool", "break", "case", "catch",
    "char", "class", "const", "constexpr", "continue", "default", "delete", "do",
    "double", "else", "enum", "explicit", "extern", "false", "float", "for",
    "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace", "new",
    "noexcept", "nullptr", "operator", "or", "private", "protected", "public",
    "register", "return", "short", "signed", "sizeof", "static", "struct",
    "switch", "template", "this", "throw", "true", "try", "typedef", "typename",
    "union", "unsigned", "using", "virtual", "void", "volatile", "while",
})

_BINARY_ARITH_OPS = frozenset({"add", "sub", "mul", "div"})
_UNARY_ARITH_OPS = frozenset({"neg", "cast_f64"})
_ALL_VALID_OPS = (
    {"const", "field", "latest_ref", "sample_on", "ema"}
    | _BINARY_ARITH_OPS
    | _UNARY_ARITH_OPS
    | ROLLING_OPS
)


def is_valid_identifier(name: str) -> bool:
    if not isinstance(name, str) or not _IDENT_RE.match(name):
        return False
    if keyword.iskeyword(name) or name in _CPP_RESERVED:
        return False
    return True


def verify_ir(ir: IRGraph) -> None:
    """Validate an IRGraph; raises SemanticError with offending node/name details."""
    if not is_valid_identifier(ir.name):
        raise SemanticError(f"Invalid graph name {ir.name!r}: must be a valid non-reserved identifier.")
    if not isinstance(ir.layout, LayoutPolicy):
        raise SemanticError(f"Invalid layout policy {ir.layout!r}.")

    # 1. Verify events and fields
    event_names: Set[str] = set()
    for ev in ir.events:
        if not is_valid_identifier(ev.name):
            raise SemanticError(f"Invalid event name {ev.name!r}.")
        if ev.name in event_names:
            raise SemanticError(f"Duplicate event name {ev.name!r}.")
        event_names.add(ev.name)
        if ev.expected_freq is not None and (not math.isfinite(ev.expected_freq) or ev.expected_freq < 0.0):
            raise SemanticError(f"Event {ev.name!r} has invalid expected_freq={ev.expected_freq!r}.")
        seen_fields: Set[str] = set()
        for f in ev.fields:
            if not is_valid_identifier(f.name):
                raise SemanticError(f"Invalid field name {f.name!r} on event {ev.name!r}.")
            if f.name in seen_fields:
                raise SemanticError(f"Duplicate field {f.name!r} on event {ev.name!r}.")
            seen_fields.add(f.name)
            if not isinstance(f.dtype, DType):
                raise SemanticError(f"Unsupported dtype {f.dtype!r} on field {ev.name}.{f.name}.")

    # 2. Verify window families
    wf_map = {}
    for wf in ir.window_families:
        if wf.family_id in wf_map:
            raise SemanticError(f"Duplicate window_family_id={wf.family_id}.")
        if wf.event_name not in event_names:
            raise SemanticError(f"WindowFamily wf{wf.family_id} references unknown event {wf.event_name!r}.")
        if len(wf.windows) == 0:
            raise SemanticError(f"WindowFamily wf{wf.family_id} must declare at least one window length.")
        seen_w: Set[int] = set()
        for w in wf.windows:
            if not isinstance(w, int) or isinstance(w, bool) or w <= 0:
                raise SemanticError(
                    f"WindowFamily wf{wf.family_id} has illegal window length {w!r}: must be positive int."
                )
            if w in seen_w:
                raise SemanticError(f"WindowFamily wf{wf.family_id} has duplicate window length {w}.")
            seen_w.add(w)
        wf_map[wf.family_id] = wf

    # 3. Verify unique node IDs and build map
    nodes_by_id: Dict[int, IRNode] = {}
    for n in ir.nodes:
        if n.node_id in nodes_by_id:
            raise SemanticError(f"Duplicate node_id=n{n.node_id}.")
        if n.op not in _ALL_VALID_OPS:
            raise SemanticError(f"Node n{n.node_id} has unsupported op {n.op!r}.")
        if not isinstance(n.dtype, DType):
            raise SemanticError(f"Node n{n.node_id} has unsupported dtype {n.dtype!r}.")
        nodes_by_id[n.node_id] = n

    # 4. Verify all input edges exist & detect cycles (3-color DFS)
    for n in ir.nodes:
        for edge in n.inputs:
            if edge.node_id not in nodes_by_id:
                raise SemanticError(f"Node n{n.node_id} ({n.op}) references missing input n{edge.node_id}.")

    # 0=unvisited, 1=visiting, 2=visited
    color: Dict[int, int] = {nid: 0 for nid in nodes_by_id}

    def dfs(nid: int, stack: List[int]) -> None:
        color[nid] = 1
        stack.append(nid)
        for edge in nodes_by_id[nid].inputs:
            nxt = edge.node_id
            if color[nxt] == 1:
                cycle = " -> ".join(f"n{x}" for x in stack[stack.index(nxt):] + [nxt])
                raise SemanticError(f"Cyclic dependency detected in IR: {cycle}.")
            if color[nxt] == 0:
                dfs(nxt, stack)
        stack.pop()
        color[nid] = 2

    for nid in nodes_by_id:
        if color[nid] == 0:
            dfs(nid, [])

    # Helper: detect whether a node has any rolling-window ancestor (to forbid nested rolling windows)
    has_rolling_ancestor: Dict[int, bool] = {}

    def check_rolling_ancestor(nid: int) -> bool:
        if nid in has_rolling_ancestor:
            return has_rolling_ancestor[nid]
        node = nodes_by_id[nid]
        res = node.op in ROLLING_OPS
        if not res:
            for edge in node.inputs:
                if check_rolling_ancestor(edge.node_id):
                    res = True
                    break
        has_rolling_ancestor[nid] = res
        return res

    # 5. Per-node semantic verification
    for n in ir.nodes:
        params = n.params_dict()

        if n.op == "const":
            if len(n.inputs) != 0:
                raise SemanticError(f"Node n{n.node_id} (const) must not have inputs.")
            val = params.get("value")
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                raise SemanticError(f"Node n{n.node_id} (const) has non-finite or invalid value {val!r}.")

        elif n.op == "field":
            if len(n.inputs) != 0:
                raise SemanticError(f"Node n{n.node_id} (field) must not have inputs.")
            if n.trigger_event not in event_names:
                raise SemanticError(f"Node n{n.node_id} (field) references unknown event {n.trigger_event!r}.")

        elif n.op == "latest_ref":
            if len(n.inputs) != 1:
                raise SemanticError(f"Node n{n.node_id} (latest_ref) must have exactly 1 input.")
            src = nodes_by_id[n.inputs[0].node_id]
            if src.op == "const":
                raise SemanticError(f"Node n{n.node_id} (latest_ref) cannot wrap a constant n{src.node_id}.")
            if src.is_passive or src.op == "latest_ref":
                raise SemanticError(
                    f"Node n{n.node_id} (latest_ref) cannot wrap another passive latest_ref n{src.node_id}."
                )
            if src.trigger_event is None:
                raise SemanticError(
                    f"Node n{n.node_id} (latest_ref) requires source node n{src.node_id} to have a trigger_event."
                )
            if n.source_event != src.trigger_event:
                raise SemanticError(
                    f"Node n{n.node_id} (latest_ref) source_event={n.source_event!r} mismatches "
                    f"source n{src.node_id} trigger_event={src.trigger_event!r}."
                )
            if not n.is_passive or n.trigger_event is not None:
                raise SemanticError(
                    f"Node n{n.node_id} (latest_ref) must be passive with trigger_event=None."
                )
            if n.missing_semantics != "nan_until_source_arrives":
                raise SemanticError(
                    f"Node n{n.node_id} (latest_ref) must declare missing_semantics='nan_until_source_arrives'."
                )
            if "source_node" in params and params["source_node"] != src.node_id:
                raise SemanticError(
                    f"Node n{n.node_id} (latest_ref) params['source_node']={params['source_node']!r} "
                    f"mismatches input edge n{src.node_id}."
                )

        elif n.op == "sample_on":
            if len(n.inputs) != 1:
                raise SemanticError(f"Node n{n.node_id} (sample_on) must have exactly 1 input.")
            if n.trigger_event not in event_names:
                raise SemanticError(
                    f"Node n{n.node_id} (sample_on) references unknown trigger_event {n.trigger_event!r}."
                )
            src = nodes_by_id[n.inputs[0].node_id]
            if not src.is_passive and src.op != "const" and src.trigger_event != n.trigger_event:
                raise SemanticError(
                    f"Node n{n.node_id} (sample_on {n.trigger_event!r}) cannot directly sample active node "
                    f"n{src.node_id} from event {src.trigger_event!r}; wrap with latest()/passive() first."
                )

        elif n.op in _BINARY_ARITH_OPS:
            if len(n.inputs) != 2:
                raise SemanticError(f"Node n{n.node_id} ({n.op}) must have exactly 2 inputs.")
            active_events: Set[str] = set()
            for edge in n.inputs:
                inp = nodes_by_id[edge.node_id]
                if edge.role == InputRole.ACTIVE:
                    if inp.trigger_event is not None:
                        active_events.add(inp.trigger_event)
            if len(active_events) > 1:
                raise SemanticError(
                    f"Node n{n.node_id} ({n.op}) mixes active expressions from different events "
                    f"{sorted(active_events)} without latest()/passive()."
                )
            if len(active_events) == 1:
                expected_ev = next(iter(active_events))
                if n.trigger_event != expected_ev:
                    raise SemanticError(
                        f"Node n{n.node_id} ({n.op}) trigger_event={n.trigger_event!r} mismatches active event {expected_ev!r}."
                    )

        elif n.op in _UNARY_ARITH_OPS:
            if len(n.inputs) != 1:
                raise SemanticError(f"Node n{n.node_id} ({n.op}) must have exactly 1 input.")
            inp = nodes_by_id[n.inputs[0].node_id]
            if n.op == "cast_f64" and n.dtype != DType.FLOAT64:
                raise SemanticError(f"Node n{n.node_id} (cast_f64) must have dtype FLOAT64.")
            if not inp.is_passive and inp.trigger_event != n.trigger_event:
                raise SemanticError(
                    f"Node n{n.node_id} ({n.op}) trigger_event={n.trigger_event!r} mismatches input n{inp.node_id}."
                )

        elif n.op == "ema":
            if len(n.inputs) != 1:
                raise SemanticError(f"Node n{n.node_id} (ema) must have exactly 1 input.")
            inp = nodes_by_id[n.inputs[0].node_id]
            if inp.is_passive or inp.trigger_event is None:
                raise SemanticError(
                    f"Node n{n.node_id} (ema) requires an active input with a definite trigger_event "
                    f"(got n{inp.node_id}, trigger={inp.trigger_event!r}, passive={inp.is_passive})."
                )
            if n.trigger_event != inp.trigger_event:
                raise SemanticError(
                    f"Node n{n.node_id} (ema) trigger_event={n.trigger_event!r} mismatches input n{inp.node_id}."
                )
            alpha = params.get("alpha")
            if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(float(alpha)):
                raise SemanticError(f"Node n{n.node_id} (ema) has invalid alpha={alpha!r}.")
            if not (0.0 < float(alpha) <= 1.0):
                raise SemanticError(f"Node n{n.node_id} (ema) alpha={alpha} must satisfy 0 < alpha <= 1.")

        elif n.op in ROLLING_OPS:
            if n.window_family_id not in wf_map:
                raise SemanticError(
                    f"Node n{n.node_id} ({n.op}) references unknown window_family_id={n.window_family_id!r}."
                )
            wf = wf_map[n.window_family_id]
            if n.window_size not in wf.windows:
                raise SemanticError(
                    f"Node n{n.node_id} ({n.op}) window_size={n.window_size!r} not in wf{wf.family_id} {wf.windows}."
                )
            if n.op in VARIANCE_OPS and (n.window_size is None or n.window_size < 2):
                raise SemanticError(
                    f"Node n{n.node_id} ({n.op}) requires window_size >= 2 for ddof=1 (got {n.window_size!r})."
                )
            if n.trigger_event != wf.event_name:
                raise SemanticError(
                    f"Node n{n.node_id} ({n.op}) trigger_event={n.trigger_event!r} mismatches "
                    f"window family event {wf.event_name!r}."
                )
            if n.op == "rolling_count":
                if len(n.inputs) > 1:
                    raise SemanticError(f"Node n{n.node_id} (rolling_count) accepts at most 1 input.")
            else:
                if len(n.inputs) != 1:
                    raise SemanticError(f"Node n{n.node_id} ({n.op}) must have exactly 1 input.")
            for edge in n.inputs:
                inp = nodes_by_id[edge.node_id]
                if inp.is_passive or inp.trigger_event is None:
                    raise SemanticError(
                        f"Node n{n.node_id} ({n.op}) input n{inp.node_id} has no active trigger_event; "
                        f"bind it to event {wf.event_name!r} via sample_on() or combine with an active {wf.event_name!r} field."
                    )
                if inp.trigger_event != wf.event_name:
                    raise SemanticError(
                        f"Node n{n.node_id} ({n.op}) on event {wf.event_name!r} cannot consume input n{inp.node_id} "
                        f"triggered by event {inp.trigger_event!r} without latest()/passive() + sample_on()."
                    )
                # Forbid nested rolling windows in v1
                if check_rolling_ancestor(inp.node_id):
                    raise SemanticError(
                        f"Node n{n.node_id} ({n.op}) attempts nested rolling window over n{inp.node_id}, "
                        f"which is not supported in v1."
                    )

    # 6. Verify outputs
    seen_out: Set[str] = set()
    for out in ir.outputs:
        if not is_valid_identifier(out.name):
            raise SemanticError(f"Invalid output name {out.name!r}: must be a valid non-reserved identifier.")
        if out.name in seen_out:
            raise SemanticError(f"Duplicate output name {out.name!r}.")
        seen_out.add(out.name)
        if out.node_id not in nodes_by_id:
            raise SemanticError(f"Output {out.name!r} references missing node n{out.node_id}.")
        if not isinstance(out.policy, ReadPolicy):
            raise SemanticError(f"Output {out.name!r} has invalid ReadPolicy {out.policy!r}.")
        if out.expected_read_freq is not None and (
            not math.isfinite(out.expected_read_freq) or out.expected_read_freq < 0.0
        ):
            raise SemanticError(
                f"Output {out.name!r} has invalid expected_read_freq={out.expected_read_freq!r}."
            )
        target = nodes_by_id[out.node_id]
        if target.is_passive or (target.op != "const" and target.trigger_event is None):
            raise SemanticError(
                f"Output {out.name!r} (n{target.node_id}) has no definite trigger_event; "
                f"bind with sample_on() or reference an active expression."
            )
