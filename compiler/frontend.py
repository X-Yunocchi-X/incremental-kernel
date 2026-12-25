"""Declarative Python frontend Builder for incremental-kernel.

Pure Python standard library, zero external dependencies.
Builds a lightweight, immutable IRGraph verified by `compiler.verify.verify_ir`.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from compiler.ir import (
    DType,
    EventDecl,
    FieldDecl,
    IRGraph,
    IRNode,
    InputEdge,
    InputRole,
    LayoutPolicy,
    OutputDecl,
    ReadPolicy,
    SemanticError,
    WindowFamilyDecl,
)
from compiler.verify import is_valid_identifier, verify_ir

Number = Union[int, float]
ExprLike = Union["Expr", Number]


class Expr:
    """Handle to a node in a Graph with Python arithmetic operator overloading."""

    def __init__(self, graph: "Graph", node_id: int) -> None:
        self._graph = graph
        self._node_id = node_id

    @property
    def graph(self) -> "Graph":
        return self._graph

    @property
    def node_id(self) -> int:
        return self._node_id

    @property
    def node(self) -> IRNode:
        return self._graph._get_node(self._node_id)

    @property
    def dtype(self) -> DType:
        return self.node.dtype

    @property
    def trigger_event(self) -> Optional[str]:
        return self.node.trigger_event

    def latest(self) -> "Expr":
        return self._graph.latest(self)

    def passive(self) -> "Expr":
        return self._graph.passive(self)

    def __neg__(self) -> "Expr":
        return self._graph._make_unary("neg", self)

    def __add__(self, other: ExprLike) -> "Expr":
        return self._graph._make_binary("add", self, other)

    def __radd__(self, other: Number) -> "Expr":
        return self._graph._make_binary("add", other, self)

    def __sub__(self, other: ExprLike) -> "Expr":
        return self._graph._make_binary("sub", self, other)

    def __rsub__(self, other: Number) -> "Expr":
        return self._graph._make_binary("sub", other, self)

    def __mul__(self, other: ExprLike) -> "Expr":
        return self._graph._make_binary("mul", self, other)

    def __rmul__(self, other: Number) -> "Expr":
        return self._graph._make_binary("mul", other, self)

    def __truediv__(self, other: ExprLike) -> "Expr":
        return self._graph._make_binary("div", self, other)

    def __rtruediv__(self, other: Number) -> "Expr":
        return self._graph._make_binary("div", other, self)

    def __repr__(self) -> str:
        n = self.node
        return f"Expr(n{n.node_id}:{n.op}, trig={n.trigger_event})"


class WindowedExprSet:
    """Ordered mapping from window length -> Expr for a WindowFamily operation."""

    def __init__(self, family: "WindowFamily", exprs: Dict[int, Expr]) -> None:
        self._family = family
        self._exprs = dict(exprs)

    @property
    def windows(self) -> Tuple[int, ...]:
        return self._family.windows

    def __getitem__(self, window: int) -> Expr:
        if window not in self._exprs:
            raise KeyError(f"Window {window} not in {self.windows}")
        return self._exprs[window]

    def items(self) -> Iterator[Tuple[int, Expr]]:
        for w in self._family.windows:
            yield w, self._exprs[w]

    def _binop(self, op: str, other: Union["WindowedExprSet", ExprLike], reverse: bool = False) -> "WindowedExprSet":
        out: Dict[int, Expr] = {}
        if isinstance(other, WindowedExprSet):
            if other.windows != self.windows:
                raise SemanticError(
                    f"Cannot combine WindowedExprSet with mismatched windows {self.windows} vs {other.windows}."
                )
            for w in self.windows:
                lhs, rhs = (other[w], self[w]) if reverse else (self[w], other[w])
                out[w] = self._family._graph._make_binary(op, lhs, rhs)
        else:
            for w in self.windows:
                lhs, rhs = (other, self[w]) if reverse else (self[w], other)
                out[w] = self._family._graph._make_binary(op, lhs, rhs)
        return WindowedExprSet(self._family, out)

    def __add__(self, other: Union["WindowedExprSet", ExprLike]) -> "WindowedExprSet":
        return self._binop("add", other)

    def __radd__(self, other: ExprLike) -> "WindowedExprSet":
        return self._binop("add", other, reverse=True)

    def __sub__(self, other: Union["WindowedExprSet", ExprLike]) -> "WindowedExprSet":
        return self._binop("sub", other)

    def __rsub__(self, other: ExprLike) -> "WindowedExprSet":
        return self._binop("sub", other, reverse=True)

    def __mul__(self, other: Union["WindowedExprSet", ExprLike]) -> "WindowedExprSet":
        return self._binop("mul", other)

    def __rmul__(self, other: ExprLike) -> "WindowedExprSet":
        return self._binop("mul", other, reverse=True)

    def __truediv__(self, other: Union["WindowedExprSet", ExprLike]) -> "WindowedExprSet":
        return self._binop("div", other)

    def __rtruediv__(self, other: ExprLike) -> "WindowedExprSet":
        return self._binop("div", other, reverse=True)


class MomentsGroup:
    """Logical statistical moments group over a WindowFamily & input expression."""

    def __init__(self, family: "WindowFamily", expr: Expr) -> None:
        self._family = family
        self._expr = expr

    def count(self) -> WindowedExprSet:
        return self._family.count(self._expr)

    def mean(self) -> WindowedExprSet:
        return self._family.mean(self._expr)

    def variance(self) -> WindowedExprSet:
        return self._family.variance(self._expr)

    def stddev(self) -> WindowedExprSet:
        return self._family.stddev(self._expr)


class ExtremaGroup:
    """Logical extrema group (min/max) over a WindowFamily & input expression."""

    def __init__(self, family: "WindowFamily", expr: Expr) -> None:
        self._family = family
        self._expr = expr

    def min(self) -> WindowedExprSet:
        return self._family.min(self._expr)

    def max(self) -> WindowedExprSet:
        return self._family.max(self._expr)


class WindowFamily:
    """Logical count-window family attached to a single Event."""

    def __init__(self, graph: "Graph", family_id: int, event_name: str, windows: Tuple[int, ...]) -> None:
        self._graph = graph
        self._family_id = family_id
        self._event_name = event_name
        self._windows = windows

    @property
    def family_id(self) -> int:
        return self._family_id

    @property
    def event_name(self) -> str:
        return self._event_name

    @property
    def windows(self) -> Tuple[int, ...]:
        return self._windows

    def _make_rolling(self, op: str, expr: Optional[Expr]) -> WindowedExprSet:
        if expr is not None:
            self._graph._ensure_same_graph(expr, op)
            src = self._graph._promote_to_f64(expr) if op != "rolling_count" else expr
            if src.node.is_passive or src.trigger_event is None:
                raise SemanticError(
                    f"{op} on window family wf{self._family_id} (event={self._event_name!r}) requires an active "
                    f"expression triggered by {self._event_name!r}; got passive/triggerless n{src.node_id}."
                )
            if src.trigger_event != self._event_name:
                raise SemanticError(
                    f"{op} on window family wf{self._family_id} (event={self._event_name!r}) cannot consume "
                    f"expression n{src.node_id} triggered by event {src.trigger_event!r}."
                )
            inputs = (InputEdge(src.node_id, InputRole.ACTIVE),)
        else:
            inputs = ()

        result: Dict[int, Expr] = {}
        warmup = "zero_until_arrives" if op == "rolling_count" else "nan_until_window_full"
        for w in self._windows:
            if op in ("rolling_variance", "rolling_stddev") and w < 2:
                raise SemanticError(
                    f"{op} requires window length >= 2 for ddof=1; got window={w} in wf{self._family_id}."
                )
            node = self._graph._append_node(
                op=op,
                dtype=DType.FLOAT64,
                inputs=inputs,
                trigger_event=self._event_name,
                window_family_id=self._family_id,
                window_size=w,
                warmup_semantics=warmup,
                params=(("ddof", 1),) if op in ("rolling_variance", "rolling_stddev") else (),
            )
            result[w] = Expr(self._graph, node.node_id)
        return WindowedExprSet(self, result)

    def sum(self, expr: Expr) -> WindowedExprSet:
        return self._make_rolling("rolling_sum", expr)

    def count(self, expr: Optional[Expr] = None) -> WindowedExprSet:
        return self._make_rolling("rolling_count", expr)

    def mean(self, expr: Expr) -> WindowedExprSet:
        return self._make_rolling("rolling_mean", expr)

    def variance(self, expr: Expr) -> WindowedExprSet:
        return self._make_rolling("rolling_variance", expr)

    def stddev(self, expr: Expr) -> WindowedExprSet:
        return self._make_rolling("rolling_stddev", expr)

    def min(self, expr: Expr) -> WindowedExprSet:
        return self._make_rolling("rolling_min", expr)

    def max(self, expr: Expr) -> WindowedExprSet:
        return self._make_rolling("rolling_max", expr)

    def moments(self, expr: Expr) -> MomentsGroup:
        self._graph._ensure_same_graph(expr, "moments")
        return MomentsGroup(self, expr)

    def extrema(self, expr: Expr) -> ExtremaGroup:
        self._graph._ensure_same_graph(expr, "extrema")
        return ExtremaGroup(self, expr)


class EventRef:
    """Handle to a declared Event in a Graph."""

    def __init__(self, graph: "Graph", name: str) -> None:
        self._graph = graph
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def graph(self) -> "Graph":
        return self._graph

    def field(self, name: str, dtype: DType = DType.FLOAT64) -> Expr:
        return self._graph._declare_field(self._name, name, dtype)

    def __repr__(self) -> str:
        return f"EventRef({self._name!r})"


class Graph:
    """Declarative computation graph builder producing a verified immutable IRGraph."""

    def __init__(
        self,
        name: str,
        layout: LayoutPolicy = LayoutPolicy.AOS,
        algebraic_opt: bool = False,
    ) -> None:
        if not is_valid_identifier(name):
            raise SemanticError(f"Invalid graph name {name!r}: must be a valid non-reserved identifier.")
        if not isinstance(layout, LayoutPolicy):
            raise SemanticError(f"Invalid layout policy {layout!r}.")
        if not isinstance(algebraic_opt, bool):
            raise SemanticError(f"algebraic_opt must be bool; got {algebraic_opt!r}.")
        self._name = name
        self._layout = layout
        self._algebraic_opt = algebraic_opt
        self._events_order: List[str] = []
        self._event_freqs: Dict[str, Optional[float]] = {}
        self._event_fields: Dict[str, Dict[str, FieldDecl]] = {}
        self._window_families: List[WindowFamilyDecl] = []
        self._nodes: List[IRNode] = []
        self._outputs: List[OutputDecl] = []
        self._output_names: set = set()

    @property
    def name(self) -> str:
        return self._name

    def set_layout(self, layout: LayoutPolicy) -> None:
        if not isinstance(layout, LayoutPolicy):
            raise SemanticError(f"Invalid layout policy {layout!r}.")
        self._layout = layout

    def event(self, name: str, expected_freq: Optional[float] = None) -> EventRef:
        if not is_valid_identifier(name):
            raise SemanticError(f"Invalid event name {name!r}.")
        if expected_freq is not None and (not math.isfinite(expected_freq) or expected_freq < 0.0):
            raise SemanticError(f"Event {name!r} has invalid expected_freq={expected_freq!r}.")
        if name in self._event_fields:
            raise SemanticError(f"Duplicate event declaration {name!r}.")
        self._events_order.append(name)
        self._event_freqs[name] = expected_freq
        self._event_fields[name] = {}
        return EventRef(self, name)

    def _declare_field(self, event_name: str, field_name: str, dtype: DType) -> Expr:
        if not is_valid_identifier(field_name):
            raise SemanticError(f"Invalid field name {field_name!r} on event {event_name!r}.")
        if not isinstance(dtype, DType):
            raise SemanticError(f"Unsupported dtype {dtype!r} for field {event_name}.{field_name}.")
        fields = self._event_fields[event_name]
        # Unique semantic identity: repeated reference to the same (event, field) returns the same node.
        if field_name in fields:
            existing = fields[field_name]
            if existing.dtype != dtype:
                raise SemanticError(
                    f"Field {event_name}.{field_name} redeclared with conflicting dtype "
                    f"{dtype.value} vs existing {existing.dtype.value}."
                )
            return Expr(self, existing.node_id)
        node = self._append_node(
            op="field",
            dtype=dtype,
            inputs=(),
            trigger_event=event_name,
            params=(("event", event_name), ("field", field_name)),
        )
        fields[field_name] = FieldDecl(name=field_name, dtype=dtype, event_name=event_name, node_id=node.node_id)
        return Expr(self, node.node_id)

    def const(self, value: Number) -> Expr:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            raise SemanticError(f"Constant value must be a finite real number; got {value!r}.")
        node = self._append_node(
            op="const",
            dtype=DType.FLOAT64,
            inputs=(),
            trigger_event=None,
            params=(("value", float(value)),),
        )
        return Expr(self, node.node_id)

    def count_windows(self, event: EventRef, windows: Sequence[int]) -> WindowFamily:
        if not isinstance(event, EventRef) or event.graph is not self:
            raise SemanticError("count_windows() requires an EventRef belonging to this Graph.")
        win_list = list(windows)
        if len(win_list) == 0:
            raise SemanticError("count_windows() requires at least one window length.")
        seen = set()
        for w in win_list:
            if not isinstance(w, int) or isinstance(w, bool) or w <= 0:
                raise SemanticError(f"Illegal window length {w!r}: must be a positive integer.")
            if w in seen:
                raise SemanticError(f"Duplicate window length {w} in count_windows().")
            seen.add(w)
        wf_id = len(self._window_families)
        wf_decl = WindowFamilyDecl(family_id=wf_id, event_name=event.name, windows=tuple(win_list))
        self._window_families.append(wf_decl)
        return WindowFamily(self, wf_id, event.name, tuple(win_list))

    def latest(self, expr: Expr) -> Expr:
        """Create a passive latest-value reference to `expr` (does NOT trigger downstream updates)."""
        self._ensure_same_graph(expr, "latest")
        src = expr.node
        if src.op == "const":
            raise SemanticError(f"latest() cannot wrap constant node n{src.node_id}.")
        if src.is_passive or src.op == "latest_ref":
            raise SemanticError(f"latest() cannot wrap already-passive node n{src.node_id}.")
        if src.trigger_event is None:
            raise SemanticError(f"latest() requires an active expression with a trigger_event (got n{src.node_id}).")
        node = self._append_node(
            op="latest_ref",
            dtype=src.dtype,
            inputs=(InputEdge(src.node_id, InputRole.PASSIVE),),
            trigger_event=None,
            source_event=src.trigger_event,
            is_passive=True,
            missing_semantics="nan_until_source_arrives",
            params=(("source_node", src.node_id), ("requires_source_update", True)),
        )
        return Expr(self, node.node_id)

    def passive(self, expr: Expr) -> Expr:
        """Alias of `latest(expr)`."""
        return self.latest(expr)

    def sample_on(self, event: EventRef, expr: Expr) -> Expr:
        """Explicitly sample a passive/constant expression when `event` arrives."""
        if not isinstance(event, EventRef) or event.graph is not self:
            raise SemanticError("sample_on() requires an EventRef belonging to this Graph.")
        self._ensure_same_graph(expr, "sample_on")
        src = expr.node
        if not src.is_passive and src.op != "const" and src.trigger_event != event.name:
            raise SemanticError(
                f"sample_on({event.name!r}) cannot directly sample active node n{src.node_id} from event "
                f"{src.trigger_event!r}; wrap with latest()/passive() first."
            )
        role = InputRole.PASSIVE if src.is_passive else (InputRole.CONST if src.op == "const" else InputRole.ACTIVE)
        node = self._append_node(
            op="sample_on",
            dtype=src.dtype,
            inputs=(InputEdge(src.node_id, role),),
            trigger_event=event.name,
            source_event=src.source_event,
            missing_semantics=src.missing_semantics,
        )
        return Expr(self, node.node_id)

    def ema(self, expr: Expr, alpha: float) -> Expr:
        self._ensure_same_graph(expr, "ema")
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(float(alpha)):
            raise SemanticError(f"ema() alpha must be a finite number; got {alpha!r}.")
        if not (0.0 < float(alpha) <= 1.0):
            raise SemanticError(f"ema() alpha={alpha} must satisfy 0 < alpha <= 1.")
        src = self._promote_to_f64(expr)
        if src.node.is_passive or src.trigger_event is None:
            raise SemanticError(f"ema() requires an active expression with a trigger_event (got n{src.node_id}).")
        node = self._append_node(
            op="ema",
            dtype=DType.FLOAT64,
            inputs=(InputEdge(src.node_id, InputRole.ACTIVE),),
            trigger_event=src.trigger_event,
            warmup_semantics="seed_on_first_sample",
            params=(("alpha", float(alpha)),),
        )
        return Expr(self, node.node_id)

    def output(
        self,
        name: str,
        expr: Expr,
        policy: ReadPolicy = ReadPolicy.DEFERRED,
        expected_read_freq: Optional[float] = None,
    ) -> OutputDecl:
        if not is_valid_identifier(name):
            raise SemanticError(f"Invalid output name {name!r}: must be a valid non-reserved identifier.")
        if name in self._output_names:
            raise SemanticError(f"Duplicate output name {name!r}.")
        if not isinstance(policy, ReadPolicy):
            raise SemanticError(f"Output {name!r} has invalid ReadPolicy {policy!r}.")
        if expected_read_freq is not None and (
            not math.isfinite(expected_read_freq) or expected_read_freq < 0.0
        ):
            raise SemanticError(f"Output {name!r} has invalid expected_read_freq={expected_read_freq!r}.")
        self._ensure_same_graph(expr, f"output({name!r})")
        if expr.node.is_passive or (expr.node.op != "const" and expr.trigger_event is None):
            raise SemanticError(
                f"Output {name!r} (n{expr.node_id}) has no definite trigger_event; "
                f"bind with sample_on() or combine with an active expression."
            )
        decl = OutputDecl(
            name=name,
            node_id=expr.node_id,
            policy=policy,
            expected_read_freq=expected_read_freq,
        )
        self._outputs.append(decl)
        self._output_names.add(name)
        return decl

    def build(self) -> IRGraph:
        """Verify semantics and return an immutable IRGraph snapshot."""
        event_decls = tuple(
            EventDecl(
                name=ev_name,
                fields=tuple(self._event_fields[ev_name].values()),
                expected_freq=self._event_freqs[ev_name],
            )
            for ev_name in self._events_order
        )
        ir = IRGraph(
            name=self._name,
            layout=self._layout,
            events=event_decls,
            window_families=tuple(self._window_families),
            nodes=tuple(self._nodes),
            outputs=tuple(self._outputs),
            algebraic_opt=self._algebraic_opt,
        )
        verify_ir(ir)
        return ir

    # ---- Internal helpers ----

    def _get_node(self, node_id: int) -> IRNode:
        return self._nodes[node_id]

    def _append_node(self, **kwargs) -> IRNode:
        nid = len(self._nodes)
        node = IRNode(node_id=nid, **kwargs)
        self._nodes.append(node)
        return node

    def _ensure_same_graph(self, expr: Expr, context: str) -> None:
        if not isinstance(expr, Expr):
            raise SemanticError(f"{context} expected an Expr, got {type(expr).__name__}.")
        if expr.graph is not self:
            raise SemanticError(
                f"Cross-graph reference in {context}: node n{expr.node_id} belongs to graph "
                f"{expr.graph.name!r}, not {self._name!r}."
            )

    def _coerce_expr(self, val: ExprLike, context: str) -> Expr:
        if isinstance(val, Expr):
            self._ensure_same_graph(val, context)
            return val
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return self.const(val)
        raise SemanticError(f"Unsupported operand type {type(val).__name__} in {context}.")

    def _promote_to_f64(self, expr: Expr) -> Expr:
        if expr.dtype == DType.FLOAT64:
            return expr
        if expr.dtype == DType.INT8:
            src = expr.node
            role = InputRole.PASSIVE if src.is_passive else InputRole.ACTIVE
            node = self._append_node(
                op="cast_f64",
                dtype=DType.FLOAT64,
                inputs=(InputEdge(src.node_id, role),),
                trigger_event=src.trigger_event,
                source_event=src.source_event,
                is_passive=src.is_passive,
                missing_semantics=src.missing_semantics,
            )
            return Expr(self, node.node_id)
        raise SemanticError(f"Cannot promote dtype {expr.dtype.value} to float64 on n{expr.node_id}.")

    def _make_unary(self, op: str, val: Expr) -> Expr:
        self._ensure_same_graph(val, op)
        a = self._promote_to_f64(val)
        na = a.node
        role = InputRole.PASSIVE if na.is_passive else (InputRole.CONST if na.op == "const" else InputRole.ACTIVE)
        node = self._append_node(
            op=op,
            dtype=DType.FLOAT64,
            inputs=(InputEdge(na.node_id, role),),
            trigger_event=na.trigger_event,
            source_event=na.source_event,
            is_passive=na.is_passive,
            missing_semantics=na.missing_semantics,
        )
        return Expr(self, node.node_id)

    def _make_binary(self, op: str, lhs_in: ExprLike, rhs_in: ExprLike) -> Expr:
        lhs = self._promote_to_f64(self._coerce_expr(lhs_in, op))
        rhs = self._promote_to_f64(self._coerce_expr(rhs_in, op))
        nl, nr = lhs.node, rhs.node

        def edge_for(n: IRNode) -> InputEdge:
            if n.is_passive:
                return InputEdge(n.node_id, InputRole.PASSIVE)
            if n.op == "const":
                return InputEdge(n.node_id, InputRole.CONST)
            return InputEdge(n.node_id, InputRole.ACTIVE)

        el, er = edge_for(nl), edge_for(nr)
        active_events = set()
        if el.role == InputRole.ACTIVE and nl.trigger_event is not None:
            active_events.add(nl.trigger_event)
        if er.role == InputRole.ACTIVE and nr.trigger_event is not None:
            active_events.add(nr.trigger_event)

        if len(active_events) > 1:
            raise SemanticError(
                f"Illegal direct cross-event {op} between active nodes n{nl.node_id} "
                f"(event={nl.trigger_event!r}) and n{nr.node_id} (event={nr.trigger_event!r}); "
                f"wrap the non-triggering side with latest()/passive()."
            )

        trigger_event = next(iter(active_events)) if len(active_events) == 1 else None
        is_passive = (trigger_event is None) and (nl.is_passive or nr.is_passive)
        # Propagate missing_semantics if any passive input can be absent before source arrival
        missing = None
        if nl.missing_semantics is not None or nr.missing_semantics is not None:
            missing = "nan_until_source_arrives"

        node = self._append_node(
            op=op,
            dtype=DType.FLOAT64,
            inputs=(el, er),
            trigger_event=trigger_event,
            is_passive=is_passive,
            missing_semantics=missing,
        )
        return Expr(self, node.node_id)
