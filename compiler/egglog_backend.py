"""Optional Egglog semantic optimization backend & Planner-aware candidate selector.

Zero hard external dependencies at import time:
- `egglog` and `scipy` are lazily imported only when an Egglog mode is explicitly requested.
- Default compiler path (`compiler.passes.optimize_ir`) remains 100% pure Python stdlib.
- All generated C++17 kernels remain 100% dependency-free.

Supports four explicit modes via `SemanticOptConfig(mode=...)`:
- "default":       existing lightweight zero-dependency DCE/CSE/algebraic pass only.
- "egglog_greedy": Egglog equality saturation + built-in greedy-dag extraction.
- "egglog_global": Egglog equality saturation + egraph-serialize + SciPy MILP (HiGHS)
                   global sharing-aware extraction across all outputs jointly.
- "auto_compare":  evaluates up to 3 candidates (default, egglog_greedy, egglog_global)
                   using existing `plan_kernel()` to measure real physical state cost
                   (shared RingBuffer/RingCursor/ShiftedMoments/etc.) alongside logical
                   expression cost, with `default` always retained as safe fallback.
"""
from __future__ import annotations

import json
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from compiler.global_extractor import (
    GlobalExtractResult,
    extract_output_roots_from_serialized,
    selected_dag_to_ir,
    solve_global_milp,
)
from compiler.incremental_plan import exact_plan_state_bytes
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
from compiler.passes import optimize_ir
from compiler.planner import KernelPlan, PhysicalState, plan_kernel
from compiler.verify import verify_ir

_ARITH_OPS = frozenset({"add", "sub", "mul", "div", "neg"})


def f64_to_bits(val: float) -> int:
    """Encode float64 into signed 64-bit integer preserving exact bit pattern (+0.0 vs -0.0)."""
    u = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
    return u - (1 << 64) if u >= (1 << 63) else u


def bits_to_f64(bits: int) -> float:
    u = bits + (1 << 64) if bits < 0 else bits
    return struct.unpack("<d", struct.pack("<Q", u))[0]


@dataclass(frozen=True)
class CostWeights:
    """Configurable per-operator logical cost weights (integer units)."""
    const: int = 1
    field: int = 1
    add: int = 10
    sub: int = 10
    neg: int = 5
    mul: int = 15
    div: int = 40
    cast_f64: int = 5
    latest_ref: int = 8
    sample_on: int = 8
    rolling_sum: int = 120
    rolling_count: int = 20
    rolling_mean: int = 130
    rolling_var: int = 260
    rolling_std: int = 320
    rolling_min: int = 200
    rolling_max: int = 200
    ema: int = 80
    opaque: int = 100
    event_freq_scale: float = 0.0
    state_size_weight: float = 0.0


@dataclass(frozen=True)
class SemanticOptConfig:
    """Explicit configuration for semantic optimization backend."""
    mode: str = "default"  # "default" | "egglog_greedy" | "egglog_global" | "auto_compare"
    max_iters: int = 6
    max_enodes: int = 6000
    time_limit_s: float = 5.0
    enable_stateful_rules: bool = False
    enable_sum_mean_rules: bool = False
    incremental_opt: bool = False
    force_inc_diff: bool = False
    enable_static_mat: bool = False
    enable_output_reuse: bool = False
    enable_shared_extrema: bool = False
    weights: CostWeights = field(default_factory=CostWeights)


@dataclass(frozen=True)
class CandidateEval:
    """Evaluation summary of one candidate IR & KernelPlan."""
    name: str
    success: bool
    ir: Optional[IRGraph] = None
    plan: Optional[KernelPlan] = None
    logical_cost: float = 0.0
    live_arith_ops: int = 0
    live_compute_ops: int = 0
    planner_num_states: int = 0
    planner_state_bytes_est: int = 0
    compile_ms: float = 0.0
    egraph_enodes: int = 0
    saturated: bool = False
    cycle_cuts_added: int = 0
    fallback_reason: str = ""

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "success": self.success,
            "logical_cost": self.logical_cost,
            "live_arith_ops": self.live_arith_ops,
            "live_compute_ops": self.live_compute_ops,
            "planner_num_states": self.planner_num_states,
            "planner_state_bytes_est": self.planner_state_bytes_est,
            "compile_ms": round(self.compile_ms, 3),
            "egraph_enodes": self.egraph_enodes,
            "saturated": self.saturated,
            "cycle_cuts_added": self.cycle_cuts_added,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class SemanticOptResult:
    """Final selected plan plus per-candidate comparison audit trail."""
    selected_name: str
    ir: IRGraph
    plan: KernelPlan
    candidates: Dict[str, CandidateEval]
    fallback_triggered: bool = False
    notes: Tuple[str, ...] = ()

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "selected_name": self.selected_name,
            "fallback_triggered": self.fallback_triggered,
            "notes": list(self.notes),
            "candidates": {k: v.to_summary_dict() for k, v in self.candidates.items()},
        }


# ---------------------------------------------------------------------------
# Uniform logical & physical cost evaluators (shared by all 3 candidates)
# ---------------------------------------------------------------------------
def _live_node_ids(ir: IRGraph) -> Set[int]:
    nmap = ir.node_map()
    live: Set[int] = set()
    stack = [o.node_id for o in ir.outputs]
    while stack:
        nid = stack.pop()
        if nid in live:
            continue
        live.add(nid)
        for edge in nmap[nid].inputs:
            if edge.node_id not in live:
                stack.append(edge.node_id)
    return live


def _op_logical_cost(
    op: str,
    weights: CostWeights,
    event_freqs: Dict[str, float],
    trig_ev: str = "",
    window_size: int = 1,
) -> float:
    def _ev_mult() -> float:
        if weights.event_freq_scale <= 0.0 or not trig_ev:
            return 1.0
        return max(0.05, event_freqs.get(trig_ev, 1.0) * weights.event_freq_scale)

    def _st(base_bytes: int) -> float:
        return round(base_bytes * weights.state_size_weight) if weights.state_size_weight > 0.0 else 0.0

    simple = {
        "const": weights.const,
        "field": weights.field,
        "add": weights.add,
        "sub": weights.sub,
        "neg": weights.neg,
        "mul": weights.mul,
        "div": weights.div,
        "cast_f64": weights.cast_f64,
        "latest_ref": weights.latest_ref,
        "sample_on": weights.sample_on,
        "opaque": weights.opaque,
    }
    if op in simple:
        return float(simple[op])
    if op == "rolling_sum":
        return float(round(weights.rolling_sum * _ev_mult()) + _st(8 * window_size + 16))
    if op == "rolling_count":
        return float(round(weights.rolling_count * _ev_mult()) + _st(8))
    if op == "rolling_mean":
        return float(round(weights.rolling_mean * _ev_mult()) + _st(8 * window_size + 24))
    if op == "rolling_variance":
        return float(round(weights.rolling_var * _ev_mult()) + _st(8 * window_size + 40))
    if op == "rolling_stddev":
        return float(round(weights.rolling_std * _ev_mult()) + _st(8 * window_size + 40))
    if op == "rolling_min":
        return float(round(weights.rolling_min * _ev_mult()) + _st(16 * window_size))
    if op == "rolling_max":
        return float(round(weights.rolling_max * _ev_mult()) + _st(16 * window_size))
    if op == "ema":
        return float(round(weights.ema * _ev_mult()) + _st(16))
    return 1.0


def compute_ir_logical_metrics(ir: IRGraph, weights: CostWeights) -> Tuple[float, int, int]:
    """Return (total_logical_cost, live_arith_ops, live_compute_ops) on deduplicated IR DAG."""
    live = _live_node_ids(ir)
    ev_freqs = {ev.name: ev.expected_freq for ev in ir.events if ev.expected_freq is not None}
    total_cost = 0.0
    arith = 0
    compute = 0
    for n in ir.nodes:
        if n.node_id not in live:
            continue
        total_cost += _op_logical_cost(
            n.op,
            weights,
            ev_freqs,
            trig_ev=n.trigger_event or "",
            window_size=n.window_size or 1,
        )
        if n.op in _ARITH_OPS:
            arith += 1
        if n.op not in ("field", "const"):
            compute += 1
    return total_cost, arith, compute


def estimate_planner_state_bytes(plan: KernelPlan) -> int:
    """Return exact target-ABI per-key state bytes matching C++17 `sizeof(KeyState)` (or Hot+Cold)."""
    return exact_plan_state_bytes(plan, sort_fields=True).per_key_bytes


def evaluate_ir_candidate(
    name: str,
    cand_ir: IRGraph,
    weights: CostWeights,
    *,
    compile_ms: float = 0.0,
    egraph_enodes: int = 0,
    saturated: bool = False,
    cycle_cuts_added: int = 0,
    enable_incremental: bool = False,
    force_inc_diff: bool = False,
    enable_static_mat: bool = False,
    enable_output_reuse: bool = False,
    enable_shared_extrema: bool = False,
) -> CandidateEval:
    """Evaluate a verified IRGraph candidate using existing Planner + logical cost metrics."""
    try:
        verify_ir(cand_ir)
        plan = plan_kernel(
            cand_ir,
            run_optimize=False,
            enable_incremental=enable_incremental,
            force_inc_diff=force_inc_diff,
            enable_static_mat=enable_static_mat,
            enable_output_reuse=enable_output_reuse,
            enable_shared_extrema=enable_shared_extrema,
        )
        log_cost, arith, comp = compute_ir_logical_metrics(cand_ir, weights)
        st_bytes = estimate_planner_state_bytes(plan)
        return CandidateEval(
            name=name,
            success=True,
            ir=cand_ir,
            plan=plan,
            logical_cost=log_cost,
            live_arith_ops=arith,
            live_compute_ops=comp,
            planner_num_states=len(plan.states),
            planner_state_bytes_est=st_bytes,
            compile_ms=compile_ms,
            egraph_enodes=egraph_enodes,
            saturated=saturated,
            cycle_cuts_added=cycle_cuts_added,
        )
    except Exception as exc:
        return CandidateEval(
            name=name,
            success=False,
            compile_ms=compile_ms,
            egraph_enodes=egraph_enodes,
            saturated=saturated,
            cycle_cuts_added=cycle_cuts_added,
            fallback_reason=f"Candidate {name!r} failed verify/plan: {exc}",
        )


# ---------------------------------------------------------------------------
# Lazy Egglog DSL (loaded only when an Egglog mode is actually invoked)
# ---------------------------------------------------------------------------
_EGGLOG_DSL: Optional[Dict[str, Any]] = None


def _get_egglog_dsl() -> Dict[str, Any]:
    """Lazily import egglog and construct the formal IR DSL + rulesets once."""
    global _EGGLOG_DSL
    if _EGGLOG_DSL is not None:
        return _EGGLOG_DSL

    from egglog import (
        DagCostModel,
        EGraph,
        Expr,
        String,
        StringLike,
        birewrite,
        function,
        get_callable_args,
        get_callable_fn,
        get_literal_value,
        i64,
        i64Like,
        rewrite,
        ruleset,
        var,
        vars_,
    )

    class IKExpr(Expr):
        """Formal IR expression sort."""

    class OutList(Expr):
        """Unified multi-output container root."""

    @function
    def Const(bits: i64Like) -> IKExpr: ...

    @function
    def Field(event: StringLike, name: StringLike, dtype: StringLike) -> IKExpr: ...

    @function
    def Add(a: IKExpr, b: IKExpr) -> IKExpr: ...

    @function
    def Sub(a: IKExpr, b: IKExpr) -> IKExpr: ...

    @function
    def Mul(a: IKExpr, b: IKExpr) -> IKExpr: ...

    @function
    def Div(a: IKExpr, b: IKExpr) -> IKExpr: ...

    @function
    def Neg(a: IKExpr) -> IKExpr: ...

    @function
    def CastF64(a: IKExpr) -> IKExpr: ...

    @function
    def LatestRef(src: IKExpr, src_event: StringLike, missing_sem: StringLike, dtype: StringLike) -> IKExpr: ...

    @function
    def SampleOn(x: IKExpr, trig_event: StringLike, dtype: StringLike) -> IKExpr: ...

    @function
    def RollingSum(x: IKExpr, wf_id: i64Like, w: i64Like, trig: StringLike, warmup: StringLike) -> IKExpr: ...

    @function
    def RollingCount(wf_id: i64Like, w: i64Like, trig: StringLike, warmup: StringLike) -> IKExpr: ...

    @function
    def RollingMean(x: IKExpr, wf_id: i64Like, w: i64Like, trig: StringLike, warmup: StringLike) -> IKExpr: ...

    @function
    def RollingVar(x: IKExpr, wf_id: i64Like, w: i64Like, trig: StringLike, warmup: StringLike) -> IKExpr: ...

    @function
    def RollingStd(x: IKExpr, wf_id: i64Like, w: i64Like, trig: StringLike, warmup: StringLike) -> IKExpr: ...

    @function
    def RollingMin(x: IKExpr, wf_id: i64Like, w: i64Like, trig: StringLike, warmup: StringLike) -> IKExpr: ...

    @function
    def RollingMax(x: IKExpr, wf_id: i64Like, w: i64Like, trig: StringLike, warmup: StringLike) -> IKExpr: ...

    @function
    def Ema(x: IKExpr, alpha_bits: i64Like, trig: StringLike) -> IKExpr: ...

    @function
    def Opaque(orig_id: i64Like, op_name: StringLike, trig: StringLike, dtype: StringLike) -> IKExpr: ...

    @function
    def OutNil() -> OutList: ...

    @function
    def OutCons(name: StringLike, policy: StringLike, read_freq_milli: i64Like, expr: IKExpr, rest: OutList) -> OutList: ...

    C_ZERO = f64_to_bits(0.0)
    C_ONE = f64_to_bits(1.0)
    C_NEG_ONE = f64_to_bits(-1.0)
    C_TWO = f64_to_bits(2.0)
    C_HALF = f64_to_bits(0.5)

    @ruleset
    def rs_safe():
        a, b = vars_("a b", IKExpr)
        yield rewrite(Add(a, b)).to(Add(b, a))
        yield rewrite(Mul(a, b)).to(Mul(b, a))

    @ruleset
    def rs_algebraic_core():
        a, b, c = vars_("a b c", IKExpr)
        yield rewrite(Add(a, b)).to(Add(b, a))
        yield rewrite(Mul(a, b)).to(Mul(b, a))
        yield birewrite(Add(Add(a, b), c)).to(Add(a, Add(b, c)))
        yield birewrite(Mul(Mul(a, b), c)).to(Mul(a, Mul(b, c)))
        yield birewrite(Mul(a, Add(b, c))).to(Add(Mul(a, b), Mul(a, c)))
        yield birewrite(Mul(a, Sub(b, c))).to(Sub(Mul(a, b), Mul(a, c)))
        yield birewrite(Div(Add(a, b), c)).to(Add(Div(a, c), Div(b, c)))
        yield birewrite(Div(Sub(a, b), c)).to(Sub(Div(a, c), Div(b, c)))
        yield birewrite(Sub(a, b)).to(Add(a, Neg(b)))
        yield birewrite(Neg(Add(a, b))).to(Add(Neg(a), Neg(b)))
        yield rewrite(Neg(Neg(a))).to(a)
        yield birewrite(Neg(Mul(a, b))).to(Mul(Neg(a), b))
        yield birewrite(Neg(Div(a, b))).to(Div(Neg(a), b))
        yield birewrite(Sub(a, Sub(b, c))).to(Add(Sub(a, b), c))
        yield rewrite(Add(a, Const(C_ZERO))).to(a)
        yield rewrite(Sub(a, Const(C_ZERO))).to(a)
        yield rewrite(Sub(a, a)).to(Const(C_ZERO))
        yield rewrite(Add(a, Neg(a))).to(Const(C_ZERO))
        yield rewrite(Mul(a, Const(C_ONE))).to(a)
        yield rewrite(Div(a, Const(C_ONE))).to(a)
        yield rewrite(Mul(a, Const(C_NEG_ONE))).to(Neg(a))
        yield rewrite(Mul(a, Const(C_ZERO))).to(Const(C_ZERO))
        yield birewrite(Div(a, Const(C_TWO))).to(Mul(Const(C_HALF), a))
        yield birewrite(Add(a, a)).to(Mul(Const(C_TWO), a))
        yield rewrite(Sub(a, Mul(Const(C_HALF), a))).to(Mul(Const(C_HALF), a))
        yield rewrite(Add(a, Neg(Mul(Const(C_HALF), a)))).to(Mul(Const(C_HALF), a))
        yield rewrite(Add(Mul(Const(C_HALF), a), Neg(a))).to(Neg(Mul(Const(C_HALF), a)))
        yield rewrite(Sub(Mul(Const(C_HALF), a), a)).to(Neg(Mul(Const(C_HALF), a)))
        yield rewrite(Add(Mul(Const(C_HALF), a), Mul(Const(C_HALF), a))).to(a)
        yield rewrite(Mul(Const(C_HALF), Mul(Const(C_TWO), a))).to(a)
        yield rewrite(Div(Mul(Const(C_TWO), a), Const(C_TWO))).to(a)

    @ruleset
    def rs_stateful_linear():
        a, b = vars_("a b", IKExpr)
        wf, w, bits = vars_("wf w bits", i64)
        c_bits = var("c_bits", i64)
        ev, ws = vars_("ev ws", String)
        yield birewrite(RollingSum(Add(a, b), wf, w, ev, ws)).to(
            Add(RollingSum(a, wf, w, ev, ws), RollingSum(b, wf, w, ev, ws))
        )
        yield birewrite(RollingSum(Sub(a, b), wf, w, ev, ws)).to(
            Sub(RollingSum(a, wf, w, ev, ws), RollingSum(b, wf, w, ev, ws))
        )
        yield birewrite(RollingSum(Mul(Const(bits), a), wf, w, ev, ws)).to(
            Mul(Const(bits), RollingSum(a, wf, w, ev, ws))
        )
        yield birewrite(Ema(Add(a, b), bits, ev)).to(
            Add(Ema(a, bits, ev), Ema(b, bits, ev))
        )
        yield birewrite(Ema(Sub(a, b), bits, ev)).to(
            Sub(Ema(a, bits, ev), Ema(b, bits, ev))
        )
        yield birewrite(Ema(Mul(Const(c_bits), a), bits, ev)).to(
            Mul(Const(c_bits), Ema(a, bits, ev))
        )

    def make_sum_mean_rules(window_sizes: Sequence[int]):
        unique_ws = sorted(set(int(w) for w in window_sizes if w > 0))

        @ruleset
        def rs_sum_mean():
            a = var("a", IKExpr)
            wf = var("wf", i64)
            ev, ws = vars_("ev ws", String)
            for w_val in unique_ws:
                w_bits = f64_to_bits(float(w_val))
                yield birewrite(RollingMean(a, wf, i64(w_val), ev, ws)).to(
                    Div(RollingSum(a, wf, i64(w_val), ev, ws), Const(w_bits))
                )

        return rs_sum_mean

    _EGGLOG_DSL = {
        "EGraph": EGraph,
        "DagCostModel": DagCostModel,
        "get_callable_fn": get_callable_fn,
        "get_callable_args": get_callable_args,
        "get_literal_value": get_literal_value,
        "Const": Const,
        "Field": Field,
        "Add": Add,
        "Sub": Sub,
        "Mul": Mul,
        "Div": Div,
        "Neg": Neg,
        "CastF64": CastF64,
        "LatestRef": LatestRef,
        "SampleOn": SampleOn,
        "RollingSum": RollingSum,
        "RollingCount": RollingCount,
        "RollingMean": RollingMean,
        "RollingVar": RollingVar,
        "RollingStd": RollingStd,
        "RollingMin": RollingMin,
        "RollingMax": RollingMax,
        "Ema": Ema,
        "Opaque": Opaque,
        "OutNil": OutNil,
        "OutCons": OutCons,
        "rs_safe": rs_safe,
        "rs_algebraic_core": rs_algebraic_core,
        "rs_stateful_linear": rs_stateful_linear,
        "make_sum_mean_rules": make_sum_mean_rules,
    }
    return _EGGLOG_DSL


def _ir_to_egglog(ir: IRGraph, dsl: Dict[str, Any]) -> Tuple[Dict[int, Any], Any, List[int]]:
    nmap = ir.node_map()
    field_by_nid: Dict[int, FieldDecl] = {
        f.node_id: f for ev in ir.events for f in ev.fields
    }
    memo: Dict[int, Any] = {}
    opaque_ids: List[int] = []

    def convert(nid: int) -> Any:
        if nid in memo:
            return memo[nid]
        n = nmap[nid]
        p = n.params_dict()
        ev = n.trigger_event or ""
        dt = n.dtype.value

        if n.op == "const":
            expr = dsl["Const"](f64_to_bits(float(p["value"])))
        elif n.op == "field":
            fdecl = field_by_nid[nid]
            expr = dsl["Field"](fdecl.event_name, fdecl.name, fdecl.dtype.value)
        elif n.op == "add":
            expr = dsl["Add"](convert(n.inputs[0].node_id), convert(n.inputs[1].node_id))
        elif n.op == "sub":
            expr = dsl["Sub"](convert(n.inputs[0].node_id), convert(n.inputs[1].node_id))
        elif n.op == "mul":
            expr = dsl["Mul"](convert(n.inputs[0].node_id), convert(n.inputs[1].node_id))
        elif n.op == "div":
            expr = dsl["Div"](convert(n.inputs[0].node_id), convert(n.inputs[1].node_id))
        elif n.op == "neg":
            expr = dsl["Neg"](convert(n.inputs[0].node_id))
        elif n.op == "cast_f64":
            expr = dsl["CastF64"](convert(n.inputs[0].node_id))
        elif n.op == "latest_ref":
            expr = dsl["LatestRef"](
                convert(n.inputs[0].node_id),
                n.source_event or "",
                n.missing_semantics or "nan_until_source_arrives",
                dt,
            )
        elif n.op == "sample_on":
            expr = dsl["SampleOn"](convert(n.inputs[0].node_id), ev, dt)
        elif n.op == "rolling_sum":
            expr = dsl["RollingSum"](
                convert(n.inputs[0].node_id),
                int(n.window_family_id),
                int(n.window_size),
                ev,
                n.warmup_semantics or "nan_until_window_full",
            )
        elif n.op == "rolling_count":
            expr = dsl["RollingCount"](
                int(n.window_family_id),
                int(n.window_size),
                ev,
                n.warmup_semantics or "zero_until_arrives",
            )
        elif n.op == "rolling_mean":
            expr = dsl["RollingMean"](
                convert(n.inputs[0].node_id),
                int(n.window_family_id),
                int(n.window_size),
                ev,
                n.warmup_semantics or "nan_until_window_full",
            )
        elif n.op == "rolling_variance":
            expr = dsl["RollingVar"](
                convert(n.inputs[0].node_id),
                int(n.window_family_id),
                int(n.window_size),
                ev,
                n.warmup_semantics or "nan_until_window_full",
            )
        elif n.op == "rolling_stddev":
            expr = dsl["RollingStd"](
                convert(n.inputs[0].node_id),
                int(n.window_family_id),
                int(n.window_size),
                ev,
                n.warmup_semantics or "nan_until_window_full",
            )
        elif n.op == "rolling_min":
            expr = dsl["RollingMin"](
                convert(n.inputs[0].node_id),
                int(n.window_family_id),
                int(n.window_size),
                ev,
                n.warmup_semantics or "nan_until_window_full",
            )
        elif n.op == "rolling_max":
            expr = dsl["RollingMax"](
                convert(n.inputs[0].node_id),
                int(n.window_family_id),
                int(n.window_size),
                ev,
                n.warmup_semantics or "nan_until_window_full",
            )
        elif n.op == "ema":
            expr = dsl["Ema"](
                convert(n.inputs[0].node_id),
                f64_to_bits(float(p["alpha"])),
                ev,
            )
        else:
            opaque_ids.append(nid)
            expr = dsl["Opaque"](nid, n.op, ev, dt)

        memo[nid] = expr
        return expr

    for n in ir.nodes:
        convert(n.node_id)

    root = dsl["OutNil"]()
    for o in reversed(ir.outputs):
        rf_milli = int(round(o.expected_read_freq * 1000.0)) if o.expected_read_freq is not None else 0
        root = dsl["OutCons"](o.name, o.policy.value, rf_milli, memo[o.node_id], root)

    return memo, root, opaque_ids


def _build_egglog_dag_cost_model(
    dsl: Dict[str, Any],
    weights: CostWeights,
    event_freqs: Dict[str, float],
) -> Any:
    get_fn = dsl["get_callable_fn"]
    get_args = dsl["get_callable_args"]
    get_lit = dsl["get_literal_value"]

    fn_to_op = {
        dsl["Const"]: "const",
        dsl["Field"]: "field",
        dsl["Add"]: "add",
        dsl["Sub"]: "sub",
        dsl["Neg"]: "neg",
        dsl["Mul"]: "mul",
        dsl["Div"]: "div",
        dsl["CastF64"]: "cast_f64",
        dsl["LatestRef"]: "latest_ref",
        dsl["SampleOn"]: "sample_on",
        dsl["RollingSum"]: "rolling_sum",
        dsl["RollingCount"]: "rolling_count",
        dsl["RollingMean"]: "rolling_mean",
        dsl["RollingVar"]: "rolling_variance",
        dsl["RollingStd"]: "rolling_stddev",
        dsl["RollingMin"]: "rolling_min",
        dsl["RollingMax"]: "rolling_max",
        dsl["Ema"]: "ema",
        dsl["Opaque"]: "opaque",
    }

    def marginal_cost(_eg: Any, expr: Any) -> int:
        fn = get_fn(expr)
        if fn is None or fn in (dsl["OutNil"], dsl["OutCons"]):
            return 0
        op = fn_to_op.get(fn)
        if op is None:
            return 1
        args = get_args(expr) or ()
        ev = ""
        w_int = 1
        if op in ("rolling_sum", "rolling_mean", "rolling_variance", "rolling_stddev", "rolling_min", "rolling_max"):
            if len(args) >= 4:
                w_val = get_lit(args[2])
                w_int = int(w_val) if isinstance(w_val, int) else 1
                ev = str(get_lit(args[3]) or "")
        elif op in ("rolling_count", "ema"):
            if len(args) >= 3:
                ev = str(get_lit(args[2]) or "")
        return int(round(_op_logical_cost(op, weights, event_freqs, trig_ev=ev, window_size=w_int)))

    return dsl["DagCostModel"](marginal_cost=marginal_cost, identity=0)


def _serialized_node_cost_fn(weights: CostWeights, event_freqs: Dict[str, float]):
    """Build node_cost_fn(node_dict, all_nodes) aligned identically with _op_logical_cost."""
    op_map = {
        "Const": "const",
        "Field": "field",
        "Add": "add",
        "Sub": "sub",
        "Neg": "neg",
        "Mul": "mul",
        "Div": "div",
        "CastF64": "cast_f64",
        "LatestRef": "latest_ref",
        "SampleOn": "sample_on",
        "RollingSum": "rolling_sum",
        "RollingCount": "rolling_count",
        "RollingMean": "rolling_mean",
        "RollingVar": "rolling_variance",
        "RollingStd": "rolling_stddev",
        "RollingMin": "rolling_min",
        "RollingMax": "rolling_max",
        "Ema": "ema",
        "Opaque": "opaque",
    }

    def _lit(all_nodes: Dict[str, Any], ch_nid: str) -> Any:
        raw = str(all_nodes[ch_nid]["op"])
        if raw.startswith('"') and raw.endswith('"'):
            return json.loads(raw)
        try:
            return int(raw)
        except ValueError:
            return raw

    def cost_fn(node: Dict[str, Any], all_nodes: Dict[str, Any]) -> float:
        op = op_map.get(str(node["op"]))
        if op is None:
            return 1.0
        ch = node.get("children", [])
        ev = ""
        w_int = 1
        if op in ("rolling_sum", "rolling_mean", "rolling_variance", "rolling_stddev", "rolling_min", "rolling_max"):
            if len(ch) >= 4:
                w_val = _lit(all_nodes, ch[2])
                w_int = int(w_val) if isinstance(w_val, int) else 1
                ev = str(_lit(all_nodes, ch[3]) or "")
        elif op in ("rolling_count", "ema"):
            if len(ch) >= 3:
                ev = str(_lit(all_nodes, ch[2]) or "")
        return _op_logical_cost(op, weights, event_freqs, trig_ev=ev, window_size=w_int)

    return cost_fn


def _greedy_extracted_to_ir(extracted_root: Any, orig_ir: IRGraph, dsl: Dict[str, Any]) -> Tuple[Optional[IRGraph], List[str]]:
    """Rebuild verified IRGraph from Egglog greedy-dag extracted OutList."""
    notes: List[str] = []
    get_fn = dsl["get_callable_fn"]
    get_args = dsl["get_callable_args"]
    get_lit = dsl["get_literal_value"]

    unpacked: List[Tuple[str, Any]] = []
    cur = extracted_root
    while True:
        fn = get_fn(cur)
        if fn == dsl["OutNil"]:
            break
        if fn != dsl["OutCons"]:
            return None, [f"Unexpected root constructor {fn!r} in extracted OutList."]
        args = get_args(cur)
        unpacked.append((str(get_lit(args[0])), args[3]))
        cur = args[4]

    nodes: List[IRNode] = []
    field_key_to_nid: Dict[Tuple[str, str], int] = {}
    new_events: List[EventDecl] = []
    orig_nmap = orig_ir.node_map()

    for ev in orig_ir.events:
        new_fields: List[FieldDecl] = []
        for f in ev.fields:
            nid = len(nodes)
            nodes.append(
                IRNode(
                    node_id=nid,
                    op="field",
                    dtype=f.dtype,
                    inputs=(),
                    trigger_event=ev.name,
                    params=orig_nmap[f.node_id].params,
                )
            )
            field_key_to_nid[(ev.name, f.name)] = nid
            new_fields.append(FieldDecl(name=f.name, dtype=f.dtype, event_name=ev.name, node_id=nid))
        new_events.append(EventDecl(name=ev.name, fields=tuple(new_fields), expected_freq=ev.expected_freq))

    memo: Dict[str, int] = {}

    def _edge_role(c: IRNode) -> InputRole:
        if c.op == "const":
            return InputRole.CONST
        if c.is_passive or c.op == "latest_ref":
            return InputRole.PASSIVE
        return InputRole.ACTIVE

    def _infer_trig(ins: List[IRNode]) -> Tuple[Optional[str], bool]:
        evs = {c.trigger_event for c in ins if c.trigger_event is not None and not c.is_passive}
        has_p = any(c.is_passive or c.op == "latest_ref" for c in ins)
        if len(evs) > 1:
            raise ValueError(f"Illegal cross-event merge: {sorted(evs)}")
        if len(evs) == 1:
            return next(iter(evs)), False
        return (None, True) if has_p else (None, False)

    def _prop_missing(ins: List[IRNode]) -> Optional[str]:
        for c in ins:
            if c.missing_semantics is not None:
                return c.missing_semantics
        return None

    def rebuild(expr: Any) -> int:
        key = str(expr)
        if key in memo:
            return memo[key]
        fn = get_fn(expr)
        args = get_args(expr) or ()

        if fn == dsl["Field"]:
            nid = field_key_to_nid[(str(get_lit(args[0])), str(get_lit(args[1])))]
            memo[key] = nid
            return nid
        if fn == dsl["Const"]:
            nid = len(nodes)
            nodes.append(IRNode(nid, "const", DType.FLOAT64, (), None, params=(("value", bits_to_f64(int(get_lit(args[0])))),)))
            memo[key] = nid
            return nid
        bin_map = {dsl["Add"]: "add", dsl["Sub"]: "sub", dsl["Mul"]: "mul", dsl["Div"]: "div"}
        if fn in bin_map:
            c0, c1 = rebuild(args[0]), rebuild(args[1])
            n0, n1 = nodes[c0], nodes[c1]
            trig, is_p = _infer_trig([n0, n1])
            nid = len(nodes)
            nodes.append(IRNode(nid, bin_map[fn], DType.FLOAT64, (InputEdge(c0, _edge_role(n0)), InputEdge(c1, _edge_role(n1))), trig, is_passive=is_p, missing_semantics=_prop_missing([n0, n1])))
            memo[key] = nid
            return nid
        if fn in (dsl["Neg"], dsl["CastF64"]):
            c0 = rebuild(args[0])
            n0 = nodes[c0]
            trig, is_p = _infer_trig([n0])
            nid = len(nodes)
            nodes.append(IRNode(nid, "neg" if fn == dsl["Neg"] else "cast_f64", DType.FLOAT64, (InputEdge(c0, _edge_role(n0)),), trig, is_passive=is_p, missing_semantics=_prop_missing([n0])))
            memo[key] = nid
            return nid
        if fn == dsl["LatestRef"]:
            c0 = rebuild(args[0])
            nid = len(nodes)
            nodes.append(IRNode(nid, "latest_ref", DType(str(get_lit(args[3]))), (InputEdge(c0, InputRole.PASSIVE),), None, source_event=str(get_lit(args[1])), is_passive=True, missing_semantics=str(get_lit(args[2])), params=(("source_node", c0),)))
            memo[key] = nid
            return nid
        if fn == dsl["SampleOn"]:
            c0 = rebuild(args[0])
            n0 = nodes[c0]
            nid = len(nodes)
            nodes.append(IRNode(nid, "sample_on", DType(str(get_lit(args[2]))), (InputEdge(c0, _edge_role(n0)),), str(get_lit(args[1])), is_passive=False, missing_semantics=_prop_missing([n0])))
            memo[key] = nid
            return nid
        if fn == dsl["RollingCount"]:
            nid = len(nodes)
            nodes.append(IRNode(nid, "rolling_count", DType.FLOAT64, (), str(get_lit(args[2])), window_family_id=int(get_lit(args[0])), window_size=int(get_lit(args[1])), warmup_semantics=str(get_lit(args[3]))))
            memo[key] = nid
            return nid
        r_map = {
            dsl["RollingSum"]: "rolling_sum",
            dsl["RollingMean"]: "rolling_mean",
            dsl["RollingVar"]: "rolling_variance",
            dsl["RollingStd"]: "rolling_stddev",
            dsl["RollingMin"]: "rolling_min",
            dsl["RollingMax"]: "rolling_max",
        }
        if fn in r_map:
            c0 = rebuild(args[0])
            n0 = nodes[c0]
            nid = len(nodes)
            nodes.append(IRNode(nid, r_map[fn], DType.FLOAT64, (InputEdge(c0, _edge_role(n0)),), str(get_lit(args[3])), window_family_id=int(get_lit(args[1])), window_size=int(get_lit(args[2])), warmup_semantics=str(get_lit(args[4]))))
            memo[key] = nid
            return nid
        if fn == dsl["Ema"]:
            c0 = rebuild(args[0])
            n0 = nodes[c0]
            nid = len(nodes)
            nodes.append(IRNode(nid, "ema", DType.FLOAT64, (InputEdge(c0, _edge_role(n0)),), str(get_lit(args[2])), params=(("alpha", bits_to_f64(int(get_lit(args[1])))),)))
            memo[key] = nid
            return nid
        raise ValueError(f"Unsupported greedy-extracted op {fn!r}")

    orig_out_map = orig_ir.output_map()
    new_outputs: List[OutputDecl] = []
    try:
        for out_name, expr in unpacked:
            nid = rebuild(expr)
            orig_o = orig_out_map[out_name]
            new_outputs.append(OutputDecl(orig_o.name, nid, orig_o.policy, orig_o.expected_read_freq))
    except Exception as exc:
        notes.append(f"Greedy IR reconstruction failed: {exc}")
        return None, notes

    new_ir = IRGraph(orig_ir.name, orig_ir.layout, tuple(new_events), orig_ir.window_families, tuple(nodes), tuple(new_outputs), orig_ir.algebraic_opt)
    try:
        verify_ir(new_ir)
    except Exception as exc:
        notes.append(f"verify_ir rejected greedy IR: {exc}")
        return None, notes
    return new_ir, notes


def _saturate_egraph(
    ir: IRGraph,
    config: SemanticOptConfig,
    dsl: Dict[str, Any],
    t_deadline: float,
) -> Tuple[Any, Any, int, bool, bool]:
    """Build and saturate an EGraph for `ir` respecting max_iters, max_enodes, and wall deadline.

    Returns (egraph, root_expr, total_enodes, saturated, timed_out).
    """
    eg = dsl["EGraph"]()
    _, root, _ = _ir_to_egglog(ir, dsl)
    eg.register(root)

    all_windows = [w for wf in ir.window_families for w in wf.windows]
    rs_sum_mean = dsl["make_sum_mean_rules"](all_windows) if (config.enable_sum_mean_rules and all_windows) else None

    saturated = False
    timed_out = False
    total_enodes = 0

    for _ in range(config.max_iters):
        if time.perf_counter() >= t_deadline:
            timed_out = True
            break
        updated = False
        if ir.algebraic_opt:
            rep = eg.run(1, ruleset=dsl["rs_algebraic_core"])
            updated = updated or rep.updated
        else:
            rep = eg.run(1, ruleset=dsl["rs_safe"])
            updated = updated or rep.updated

        if config.enable_stateful_rules and ir.algebraic_opt and time.perf_counter() < t_deadline:
            rep_s = eg.run(1, ruleset=dsl["rs_stateful_linear"])
            updated = updated or rep_s.updated
        if rs_sum_mean is not None and ir.algebraic_opt and time.perf_counter() < t_deadline:
            rep_sm = eg.run(1, ruleset=rs_sum_mean)
            updated = updated or rep_sm.updated

        total_enodes = sum(sz for _, sz in eg.all_function_sizes())
        if not updated:
            saturated = True
            break
        if total_enodes >= config.max_enodes:
            break

    if total_enodes == 0:
        total_enodes = sum(sz for _, sz in eg.all_function_sizes())
    return eg, root, total_enodes, saturated, timed_out


def build_saturated_serialized_egraph(
    ir: IRGraph,
    config: SemanticOptConfig,
) -> Tuple[Dict[str, Any], List[Tuple[str, str]], int, bool]:
    """Helper for testing/auditing: saturate IR in Egglog and return (serialized_json, output_roots, enodes, saturated)."""
    dsl = _get_egglog_dsl()
    t_deadline = time.perf_counter() + config.time_limit_s
    eg, _root, enodes, saturated, _ = _saturate_egraph(ir, config, dsl, t_deadline)
    serialized = json.loads(eg._serialize().to_json())
    roots = extract_output_roots_from_serialized(serialized, [o.name for o in ir.outputs])
    return serialized, roots, enodes, saturated


def optimize_semantic(
    ir: IRGraph,
    config: Optional[SemanticOptConfig] = None,
) -> SemanticOptResult:
    """Formal entry point for semantic optimization with Planner-aware candidate selection.

    Always evaluates the zero-dependency `default` optimizer first as a guaranteed legal
    baseline and fallback. Advanced Egglog modes (`egglog_greedy`, `egglog_global`,
    `auto_compare`) are opt-in and degrade cleanly on missing optional dependencies,
    timeout, or verification failure.
    """
    cfg = config or SemanticOptConfig(mode="default")
    valid_modes = {"default", "egglog_greedy", "egglog_global", "auto_compare"}
    if cfg.mode not in valid_modes:
        raise ValueError(f"Unsupported SemanticOptConfig.mode={cfg.mode!r}; expected one of {sorted(valid_modes)}.")

    notes: List[str] = []
    candidates: Dict[str, CandidateEval] = {}

    # 1. Always compute zero-dependency default baseline candidate first
    t_def0 = time.perf_counter()
    def_ir = optimize_ir(ir).ir
    t_def_ms = (time.perf_counter() - t_def0) * 1000.0
    default_cand = evaluate_ir_candidate(
        "default",
        def_ir,
        cfg.weights,
        compile_ms=t_def_ms,
        enable_incremental=cfg.incremental_opt,
        force_inc_diff=cfg.force_inc_diff,
        enable_static_mat=cfg.enable_static_mat,
        enable_output_reuse=cfg.enable_output_reuse,
        enable_shared_extrema=cfg.enable_shared_extrema,
    )
    if not default_cand.success or default_cand.ir is None or default_cand.plan is None:
        raise RuntimeError(f"Default baseline optimization failed unexpectedly: {default_cand.fallback_reason}")
    candidates["default"] = default_cand

    if cfg.mode == "default":
        return SemanticOptResult(
            selected_name="default",
            ir=default_cand.ir,
            plan=default_cand.plan,
            candidates=candidates,
            fallback_triggered=False,
            notes=tuple(notes),
        )

    # 2. Attempt lazy import of egglog
    t_start = time.perf_counter()
    t_deadline = t_start + cfg.time_limit_s
    try:
        dsl = _get_egglog_dsl()
    except ImportError as exc:
        msg = f"Optional dependency 'egglog' unavailable ({exc}); fell back to 'default'."
        notes.append(msg)
        return SemanticOptResult(
            selected_name="default",
            ir=default_cand.ir,
            plan=default_cand.plan,
            candidates=candidates,
            fallback_triggered=True,
            notes=tuple(notes),
        )

    # 3. Saturate one shared EGraph for greedy / global extraction
    try:
        eg, root, total_enodes, saturated, sat_timed_out = _saturate_egraph(ir, cfg, dsl, t_deadline)
    except Exception as exc:
        msg = f"Egglog saturation failed ({exc}); fell back to 'default'."
        notes.append(msg)
        return SemanticOptResult(
            selected_name="default",
            ir=default_cand.ir,
            plan=default_cand.plan,
            candidates=candidates,
            fallback_triggered=True,
            notes=tuple(notes),
        )

    sat_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    if sat_timed_out:
        notes.append(f"Egglog saturation reached time_limit_s={cfg.time_limit_s}s; proceeding with partial e-graph or fallback.")

    ev_freqs = {ev.name: ev.expected_freq for ev in ir.events if ev.expected_freq is not None}

    # 4. Candidate: egglog_greedy (if requested)
    if cfg.mode in ("egglog_greedy", "auto_compare"):
        tg0 = time.perf_counter()
        if time.perf_counter() >= t_deadline:
            candidates["egglog_greedy"] = CandidateEval(
                name="egglog_greedy",
                success=False,
                compile_ms=sat_elapsed_ms,
                egraph_enodes=total_enodes,
                saturated=saturated,
                fallback_reason=f"Timed out before greedy extraction (limit={cfg.time_limit_s}s).",
            )
        else:
            try:
                cm = _build_egglog_dag_cost_model(dsl, cfg.weights, ev_freqs)
                ext_root, _ = eg.extract(root, include_cost=True, cost_model=cm, extractor="greedy-dag")
                greedy_ir, g_notes = _greedy_extracted_to_ir(ext_root, ir, dsl)
                g_ms = sat_elapsed_ms + (time.perf_counter() - tg0) * 1000.0
                if greedy_ir is None:
                    candidates["egglog_greedy"] = CandidateEval(
                        name="egglog_greedy",
                        success=False,
                        compile_ms=g_ms,
                        egraph_enodes=total_enodes,
                        saturated=saturated,
                        fallback_reason="; ".join(g_notes),
                    )
                else:
                    candidates["egglog_greedy"] = evaluate_ir_candidate(
                        "egglog_greedy",
                        greedy_ir,
                        cfg.weights,
                        compile_ms=g_ms,
                        egraph_enodes=total_enodes,
                        saturated=saturated,
                        enable_incremental=cfg.incremental_opt,
                        force_inc_diff=cfg.force_inc_diff,
                        enable_static_mat=cfg.enable_static_mat,
                        enable_output_reuse=cfg.enable_output_reuse,
                        enable_shared_extrema=cfg.enable_shared_extrema,
                    )
            except Exception as exc:
                candidates["egglog_greedy"] = CandidateEval(
                    name="egglog_greedy",
                    success=False,
                    compile_ms=sat_elapsed_ms + (time.perf_counter() - tg0) * 1000.0,
                    egraph_enodes=total_enodes,
                    saturated=saturated,
                    fallback_reason=f"Greedy extraction error: {exc}",
                )

    # 5. Candidate: egglog_global (egraph-serialize + SciPy MILP HiGHS)
    if cfg.mode in ("egglog_global", "auto_compare"):
        tm0 = time.perf_counter()
        remaining = t_deadline - time.perf_counter()
        if remaining <= 0.001:
            candidates["egglog_global"] = CandidateEval(
                name="egglog_global",
                success=False,
                compile_ms=sat_elapsed_ms,
                egraph_enodes=total_enodes,
                saturated=saturated,
                fallback_reason=f"Timed out before global MILP extraction (limit={cfg.time_limit_s}s).",
            )
        else:
            try:
                serialized = json.loads(eg._serialize().to_json())
                out_roots = extract_output_roots_from_serialized(serialized, [o.name for o in ir.outputs])
                cost_fn = _serialized_node_cost_fn(cfg.weights, ev_freqs)
                milp_res: GlobalExtractResult = solve_global_milp(
                    serialized,
                    out_roots,
                    cost_fn,
                    time_limit_s=max(0.001, t_deadline - time.perf_counter()),
                )
                m_ms = sat_elapsed_ms + (time.perf_counter() - tm0) * 1000.0
                if not milp_res.success:
                    candidates["egglog_global"] = CandidateEval(
                        name="egglog_global",
                        success=False,
                        compile_ms=m_ms,
                        egraph_enodes=total_enodes,
                        saturated=saturated,
                        cycle_cuts_added=milp_res.cycle_cuts_added,
                        fallback_reason=milp_res.status_msg,
                    )
                else:
                    global_ir, gl_notes = selected_dag_to_ir(
                        milp_res.selected_nodes_by_eclass, out_roots, serialized, ir
                    )
                    if global_ir is None:
                        candidates["egglog_global"] = CandidateEval(
                            name="egglog_global",
                            success=False,
                            compile_ms=m_ms,
                            egraph_enodes=total_enodes,
                            saturated=saturated,
                            cycle_cuts_added=milp_res.cycle_cuts_added,
                            fallback_reason="; ".join(gl_notes),
                        )
                    else:
                        candidates["egglog_global"] = evaluate_ir_candidate(
                            "egglog_global",
                            global_ir,
                            cfg.weights,
                            compile_ms=m_ms,
                            egraph_enodes=total_enodes,
                            saturated=saturated,
                            cycle_cuts_added=milp_res.cycle_cuts_added,
                            enable_incremental=cfg.incremental_opt,
                            force_inc_diff=cfg.force_inc_diff,
                            enable_static_mat=cfg.enable_static_mat,
                            enable_output_reuse=cfg.enable_output_reuse,
                        )
            except Exception as exc:
                candidates["egglog_global"] = CandidateEval(
                    name="egglog_global",
                    success=False,
                    compile_ms=sat_elapsed_ms + (time.perf_counter() - tm0) * 1000.0,
                    egraph_enodes=total_enodes,
                    saturated=saturated,
                    fallback_reason=f"Global extraction error: {exc}",
                )

    # 6. Select winner with guaranteed fallback to 'default'
    if cfg.mode in ("egglog_greedy", "egglog_global"):
        target = candidates.get(cfg.mode)
        if target is not None and target.success and target.ir is not None and target.plan is not None:
            return SemanticOptResult(
                selected_name=cfg.mode,
                ir=target.ir,
                plan=target.plan,
                candidates=candidates,
                fallback_triggered=False,
                notes=tuple(notes),
            )
        reason = target.fallback_reason if target is not None else "Candidate missing"
        notes.append(f"Requested mode {cfg.mode!r} failed ({reason}); fell back to 'default'.")
        return SemanticOptResult(
            selected_name="default",
            ir=default_cand.ir,
            plan=default_cand.plan,
            candidates=candidates,
            fallback_triggered=True,
            notes=tuple(notes),
        )

    # auto_compare: rank all successful candidates by real Planner physical state footprint first,
    # then logical weighted cost, then live arithmetic ops (tie-break prefers default -> global -> greedy).
    valid_cands = [c for c in candidates.values() if c.success and c.ir is not None and c.plan is not None]
    tie_pref = {"default": 0, "egglog_global": 1, "egglog_greedy": 2}
    winner = min(
        valid_cands,
        key=lambda c: (
            c.planner_state_bytes_est,
            c.planner_num_states,
            c.logical_cost,
            c.live_arith_ops,
            tie_pref.get(c.name, 9),
        ),
    )
    fallback = any(not c.success for c in candidates.values())
    if fallback:
        for cname, c in candidates.items():
            if not c.success:
                notes.append(f"Candidate {cname!r} unavailable/failed: {c.fallback_reason}")

    return SemanticOptResult(
        selected_name=winner.name,
        ir=winner.ir,
        plan=winner.plan,
        candidates=candidates,
        fallback_triggered=fallback,
        notes=tuple(notes),
    )
