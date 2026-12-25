"""Full C++17 AOT Code Generator for incremental-kernel (Step 6.5).

Pure Python standard library, zero external template dependencies (no Jinja2).
Faithfully consumes a verified `KernelPlan` and its matching optimized `plan.ir`
to emit a deterministic, standalone C++17 header depending ONLY on the C++17
standard library and `runtime/ik_primitives.hpp`.

Supported capabilities:
- Ops      : const, field (FLOAT64/INT8), add, sub, mul, div, neg, cast_f64,
             rolling_sum, rolling_count, rolling_mean, rolling_variance,
             rolling_stddev, rolling_min, rolling_max, ema, latest_ref, sample_on
- Policies : ReadPolicy.DEFERRED, ReadPolicy.EAGER, ReadPolicy.LAZY_CACHED (and mixed)
- Layouts  : LayoutPolicy.AOS (default), LayoutPolicy.HOT_COLD_SPLIT
- Events   : Arbitrary single or multi-event asynchronous domains with cross-event
             passive sampling, snapshots, and RollingNanMask missing-value recovery
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

from compiler.ir import (
    DType,
    IRGraph,
    IRNode,
    LayoutPolicy,
    ReadPolicy,
    SimdPolicy,
)
from compiler.planner import KernelPlan, PhysicalState, plan_kernel

SUPPORTED_OPS = frozenset({
    "const",
    "field",
    "add",
    "sub",
    "mul",
    "div",
    "neg",
    "cast_f64",
    "rolling_sum",
    "rolling_count",
    "rolling_mean",
    "rolling_variance",
    "rolling_stddev",
    "rolling_min",
    "rolling_max",
    "ema",
    "latest_ref",
    "sample_on",
})

SUPPORTED_POLICIES = frozenset({
    ReadPolicy.DEFERRED,
    ReadPolicy.EAGER,
    ReadPolicy.LAZY_CACHED,
})

SUPPORTED_LAYOUTS = frozenset({
    LayoutPolicy.AOS,
    LayoutPolicy.HOT_COLD_SPLIT,
})


class CodegenError(ValueError):
    """Raised when IR or KernelPlan contains constructs unsupported by C++17 codegen."""


@dataclass(frozen=True)
class CodegenResult:
    kernel_name: str
    header_filename: str
    header_code: str
    header_path: Optional[Path]
    plan: KernelPlan


def _format_double_literal(v: float) -> str:
    """Format a finite Python float as a deterministic C++ double literal preserving -0.0."""
    if math.isnan(v):
        return "ik::runtime::kQuietNaN"
    if v == 0.0:
        return "-0.0" if math.copysign(1.0, v) < 0.0 else "0.0"
    s = repr(float(v))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _cpp_param_type(dtype: DType) -> str:
    if dtype == DType.FLOAT64:
        return "double"
    if dtype == DType.INT8:
        return "int8_t"
    raise CodegenError(f"Unsupported field dtype {dtype!r} in C++17 codegen.")


def _validate_plan_support(plan: KernelPlan) -> None:
    if len(plan.ir.events) > 255:
        raise CodegenError(
            f"Event count {len(plan.ir.events)} exceeds uint8_t BatchEvent EventKind limit (255)."
        )
    if plan.layout not in SUPPORTED_LAYOUTS:
        raise CodegenError(
            f"Unsupported layout {plan.layout.value!r} in C++17 codegen."
        )
    for out in plan.outputs:
        if out.policy not in SUPPORTED_POLICIES:
            raise CodegenError(
                f"Output {out.name!r} uses unsupported policy {out.policy.value!r}."
            )
    live_nodes: Set[int] = set()
    nmap = plan.ir.node_map()
    st = [o.node_id for o in plan.outputs]
    while st:
        nid = st.pop()
        if nid in live_nodes:
            continue
        live_nodes.add(nid)
        for e in nmap[nid].inputs:
            if e.node_id not in live_nodes:
                st.append(e.node_id)

    for nid in sorted(live_nodes):
        n = nmap[nid]
        if n.op not in SUPPORTED_OPS:
            raise CodegenError(
                f"Node n{nid} uses unsupported op {n.op!r} in C++17 codegen."
            )


def _emit_expr_inline(node: IRNode, var_map: Dict[int, str], nmap: Dict[int, IRNode]) -> str:
    op = node.op
    if op == "const":
        return _format_double_literal(float(node.params_dict()["value"]))
    if op == "neg":
        a = var_map[node.inputs[0].node_id]
        if nmap[node.inputs[0].node_id].dtype == DType.INT8:
            a = f"static_cast<double>({a})"
        return f"(-({a}))"
    if op == "cast_f64":
        a = var_map[node.inputs[0].node_id]
        return f"static_cast<double>({a})"
    if op == "sample_on":
        a = var_map[node.inputs[0].node_id]
        if nmap[node.inputs[0].node_id].dtype == DType.INT8:
            a = f"static_cast<double>({a})"
        return a
    if op in ("add", "sub", "mul", "div"):
        sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
        a_id, b_id = node.inputs[0].node_id, node.inputs[1].node_id
        a, b = var_map[a_id], var_map[b_id]
        if nmap[a_id].dtype == DType.INT8:
            a = f"static_cast<double>({a})"
        if nmap[b_id].dtype == DType.INT8:
            b = f"static_cast<double>({b})"
        return f"({a} {sym} {b})"
    raise CodegenError(f"Cannot emit inline C++ expression for op {op!r} (node n{node.node_id}).")


def _state_presence_id(s: PhysicalState) -> Optional[str]:
    if not s.params:
        return None
    val = dict(s.params).get("presence_state_id")
    return str(val) if val is not None else None


def _state_align_rank(s: PhysicalState) -> int:
    """Deterministic descending alignment rank (32B -> 8B -> 4B -> 1B) to minimize struct padding."""
    if s.kind in ("vector_rolling_sum", "vector_shifted_moments"):
        return 32
    if s.kind == "event_presence":
        return 1
    if s.kind == "field_slot":
        if _state_presence_id(s) is not None:
            return 1 if s.cpp_type == "int8_t" else 8
        return 8 if "double" in s.cpp_type else 1
    if s.kind == "nan_ring_buffer":
        return 1
    if s.kind == "rolling_nan_mask":
        return 4
    return 8


def _emit_state_field_decl(s: PhysicalState, init_dirty_hex: str) -> str:
    if s.kind == "event_presence":
        return f"bool {s.state_id} = false;"
    if s.kind == "field_slot":
        if _state_presence_id(s) is not None:
            cpp_t = "int8_t" if s.cpp_type == "int8_t" else "double"
            init_v = "0" if cpp_t == "int8_t" else "0.0"
            return f"{cpp_t} {s.state_id} = {init_v};"
        is_i8 = "int8_t" in s.cpp_type
        cpp_t = "int8_t" if is_i8 else "double"
        return f"struct {{ bool has_value = false; {cpp_t} value = 0; }} {s.state_id};"
    if s.kind == "passive_source":
        if _state_presence_id(s) is not None:
            return f"double {s.state_id} = ik::runtime::kQuietNaN;"
        return f"struct {{ bool has_value = false; double value = ik::runtime::kQuietNaN; }} {s.state_id};"
    if s.kind in ("snapshot_slot", "eager_out_slot", "mat_slot", "inc_old_slot"):
        return f"double {s.state_id} = ik::runtime::kQuietNaN;"
    if s.kind == "joint_rolling_sum":
        return f"double {s.state_id} = 0.0;"
    if s.kind == "inc_diff_state":
        return f"struct {{ double value = ik::runtime::kQuietNaN; bool initialized = false; }} {s.state_id};"
    if s.kind == "dirty_mask":
        return f"uint64_t {s.state_id} = {init_dirty_hex};"
    if s.kind == "cache_group_buf":
        n_out = int(dict(s.params)["num_outputs"])
        return f"double {s.state_id}[{n_out}]{{}};"
    return f"{s.cpp_type} {s.state_id};"


def _emit_state_reset_lines(s: PhysicalState, init_dirty_hex: str, indent: str) -> List[str]:
    if s.kind == "event_presence":
        return [f"{indent}{s.state_id} = false;"]
    if s.kind == "field_slot":
        if _state_presence_id(s) is not None:
            init_v = "0" if s.cpp_type == "int8_t" else "0.0"
            return [f"{indent}{s.state_id} = {init_v};"]
        return [
            f"{indent}{s.state_id}.has_value = false;",
            f"{indent}{s.state_id}.value = 0;",
        ]
    if s.kind == "passive_source":
        if _state_presence_id(s) is not None:
            return [f"{indent}{s.state_id} = ik::runtime::kQuietNaN;"]
        return [
            f"{indent}{s.state_id}.has_value = false;",
            f"{indent}{s.state_id}.value = ik::runtime::kQuietNaN;",
        ]
    if s.kind in ("snapshot_slot", "eager_out_slot", "mat_slot", "inc_old_slot"):
        return [f"{indent}{s.state_id} = ik::runtime::kQuietNaN;"]
    if s.kind == "joint_rolling_sum":
        return [f"{indent}{s.state_id} = 0.0;"]
    if s.kind == "inc_diff_state":
        return [
            f"{indent}{s.state_id}.value = ik::runtime::kQuietNaN;",
            f"{indent}{s.state_id}.initialized = false;",
        ]
    if s.kind == "dirty_mask":
        return [f"{indent}{s.state_id} = {init_dirty_hex};"]
    if s.kind == "cache_group_buf":
        n_out = int(dict(s.params)["num_outputs"])
        return [
            f"{indent}for (std::size_t i = 0; i < {n_out}; ++i) {s.state_id}[i] = ik::runtime::kQuietNaN;"
        ]
    return [f"{indent}{s.state_id}.reset();"]


def _emit_struct_def(
    struct_name: str,
    member_states: List[PhysicalState],
    init_dirty_hex: str,
    sort_fields: bool = True,
) -> List[str]:
    ordered = (
        sorted(member_states, key=lambda st: -_state_align_rank(st))
        if sort_fields
        else list(member_states)
    )
    out: List[str] = [f"    struct {struct_name} {{"]
    for s in ordered:
        out.append(f"        {_emit_state_field_decl(s, init_dirty_hex)}")
    out.append("")
    has_cache_buf = any(s.kind == "cache_group_buf" for s in ordered)
    if has_cache_buf:
        out.append(f"        {struct_name}() noexcept {{")
        for s in ordered:
            if s.kind == "cache_group_buf":
                out.extend(_emit_state_reset_lines(s, init_dirty_hex, "            "))
        out.append("        }")
        out.append("")
    out.append("        inline void reset() noexcept {")
    for s in ordered:
        out.extend(_emit_state_reset_lines(s, init_dirty_hex, "            "))
    out.append("        }")
    out.append("    };")
    return out


def generate_cpp(
    ir_or_plan: Union[IRGraph, KernelPlan],
    output_dir: Optional[Union[str, Path]] = None,
    run_optimize: bool = True,
    *,
    _dedup_evict: bool = True,
    _merge_event_presence: bool = True,
    _sort_struct_fields: bool = True,
    simd_policy: SimdPolicy = SimdPolicy.OFF,
    simd_min_windows: int = 4,
) -> CodegenResult:
    """Generate a standalone, deterministic C++17 header from an IRGraph or KernelPlan."""
    if isinstance(ir_or_plan, KernelPlan):
        plan = ir_or_plan
    elif isinstance(ir_or_plan, IRGraph):
        plan = plan_kernel(
            ir_or_plan,
            run_optimize=run_optimize,
            _merge_event_presence=_merge_event_presence,
            simd_policy=simd_policy,
            simd_min_windows=simd_min_windows,
        )
    else:
        raise CodegenError(f"Expected IRGraph or KernelPlan, got {type(ir_or_plan).__name__}.")

    _validate_plan_support(plan)

    ir = plan.ir
    nmap = ir.node_map()
    wf_by_id = {wf.family_id: wf for wf in plan.window_families}
    state_by_id: Dict[str, PhysicalState] = {s.state_id: s for s in plan.states}
    cg_by_id = {cg.group_id: cg for cg in plan.cache_groups}

    is_split = plan.layout == LayoutPolicy.HOT_COLD_SPLIT
    has_lazy = len(plan.cache_groups) > 0
    has_eager = any(o.policy == ReadPolicy.EAGER for o in plan.outputs)

    init_dirty_val = 0
    for cg in plan.cache_groups:
        init_dirty_val |= cg.initial_dirty
    init_dirty_hex = f"0x{init_dirty_val:x}ULL"

    hot_states = [s for s in plan.states if s.layout_region == "hot"]
    cold_states = [s for s in plan.states if s.layout_region == "cold"]
    aos_states = list(plan.states)

    def sref(state_id: str) -> str:
        if not is_split:
            return f"s.{state_id}"
        reg = state_by_id[state_id].layout_region
        return f"h.{state_id}" if reg == "hot" else f"c.{state_id}"

    def emit_state_bindings(body_lines: List[str], const_refs: bool) -> List[str]:
        body_text = "\n".join(body_lines)
        q = "const " if const_refs else ""
        prefix: List[str] = []
        if not is_split:
            if re.search(r"\bs\.", body_text):
                prefix.append(f"        {q}KeyState &s = states_[key];")
            else:
                prefix.append("        (void)key;")
        else:
            uses_h = bool(re.search(r"\bh\.", body_text))
            uses_c = bool(re.search(r"\bc\.", body_text))
            if uses_h:
                prefix.append(f"        {q}HotState &h = hot_[key];")
            if uses_c:
                prefix.append(f"        {q}ColdState &c = cold_[key];")
            if not uses_h and not uses_c:
                prefix.append("        (void)key;")
        return prefix

    def emit_read_value_for_binding(
        nid: int,
        var_prefix: str,
        target_lines: List[str],
        var_map: Dict[int, str],
        is_init_phase: bool = False,
        bypass_nid: Optional[int] = None,
        reuse_slots: Optional[Dict[int, str]] = None,
    ) -> str:
        """Emit read-side evaluation for `nid` (recursively for inline expressions)."""
        if nid in var_map and nid != bypass_nid:
            return var_map[nid]
        if reuse_slots is not None and nid in reuse_slots and nid != bypass_nid:
            var_map[nid] = reuse_slots[nid]
            return reuse_slots[nid]
        n = nmap[nid]
        if n.op == "const":
            lit = _format_double_literal(float(n.params_dict()["value"]))
            var_map[nid] = lit
            return lit

        b = None if nid == bypass_nid else plan.node_bindings.get(nid)
        vname = f"{var_prefix}_n{nid}"

        # During pre-first-event Eager initialization, any unpersisted field or sample_on
        # has not arrived yet and therefore evaluates to quiet NaN.
        if is_init_phase and (b is None or b.read_expr_kind == "inline_expr"):
            if n.op in ("field", "sample_on"):
                var_map[nid] = "ik::runtime::kQuietNaN"
                return "ik::runtime::kQuietNaN"

        if b is not None and b.read_expr_kind != "inline_expr":
            k = b.read_expr_kind
            if k == "field_val":
                assert b.state_id is not None
                st_info = state_by_id[b.state_id]
                pres_id = _state_presence_id(st_info)
                ref = sref(b.state_id)
                if pres_id is not None:
                    target_lines.append(
                        f"        const double {vname} = {sref(pres_id)} "
                        f"? static_cast<double>({ref}) : ik::runtime::kQuietNaN;"
                    )
                else:
                    target_lines.append(
                        f"        const double {vname} = {ref}.has_value "
                        f"? static_cast<double>({ref}.value) : ik::runtime::kQuietNaN;"
                    )
            elif k == "passive_val":
                assert b.state_id is not None
                st_info = state_by_id[b.state_id]
                pres_id = _state_presence_id(st_info)
                ref = sref(b.state_id)
                if pres_id is not None:
                    target_lines.append(
                        f"        const double {vname} = {sref(pres_id)} ? {ref} : ik::runtime::kQuietNaN;"
                    )
                else:
                    target_lines.append(
                        f"        const double {vname} = {ref}.has_value ? {ref}.value : ik::runtime::kQuietNaN;"
                    )
            elif k == "snapshot_val":
                assert b.state_id is not None
                target_lines.append(f"        const double {vname} = {sref(b.state_id)};")
            elif k == "window_count":
                assert b.cursor_state_id is not None and b.window_size is not None
                target_lines.append(
                    f"        const double {vname} = static_cast<double>("
                    f"std::min<uint64_t>({sref(b.cursor_state_id)}.count, {b.window_size}ULL));"
                )
            elif k in ("sum_value", "sum_mean", "moments_mean", "moments_var", "moments_std", "deque_value", "deque_window_search") or k.startswith("shared_deque_cursor_val:"):
                assert b.state_id is not None and b.cursor_state_id is not None and b.window_size is not None
                guard = f"({sref(b.cursor_state_id)}.count >= {b.window_size}ULL)"
                if b.nan_mask_state_id is not None:
                    guard = f"({guard} && !{sref(b.nan_mask_state_id)}.has_nan())"
                ref = sref(b.state_id)
                if b.vector_lane is not None:
                    lane = b.vector_lane
                    if k == "sum_value":
                        val_expr = f"{ref}.value({lane}ULL)"
                    elif k == "sum_mean":
                        val_expr = f"{ref}.mean({lane}ULL, {b.window_size}ULL)"
                    elif k == "moments_mean":
                        val_expr = f"{ref}.mean({lane}ULL, {b.window_size}ULL)"
                    elif k == "moments_var":
                        val_expr = f"{ref}.variance({lane}ULL, {b.window_size}ULL)"
                    elif k == "moments_std":
                        val_expr = f"{ref}.stddev({lane}ULL, {b.window_size}ULL)"
                    else:
                        raise CodegenError(f"Unsupported vector_lane read_expr_kind {k!r} on node n{nid}.")
                elif k == "sum_value":
                    val_expr = f"{ref}.value()"
                elif k == "sum_mean":
                    wf = _format_double_literal(float(b.window_size))
                    val_expr = f"({ref}.value() / {wf})"
                elif k == "moments_mean":
                    val_expr = f"{ref}.mean({b.window_size}ULL)"
                elif k == "moments_var":
                    val_expr = f"{ref}.variance({b.window_size}ULL)"
                elif k == "moments_std":
                    val_expr = f"{ref}.stddev({b.window_size}ULL)"
                elif k == "deque_window_search":
                    val_expr = f"{ref}.value_for_window({b.window_size}ULL, {sref(b.cursor_state_id)}.count - 1ULL)"
                elif k.startswith("shared_deque_cursor_val:"):
                    k_idx = int(k.split(":", 1)[1])
                    val_expr = f"{ref}.value({k_idx}ULL)"
                else:  # deque_value
                    val_expr = f"{ref}.value()"
                target_lines.append(
                    f"        const double {vname} = {guard} ? {val_expr} : ik::runtime::kQuietNaN;"
                )
            elif k == "ema_value":
                assert b.state_id is not None
                target_lines.append(f"        const double {vname} = {sref(b.state_id)}.value;")
            elif k == "joint_rolling_sum":
                assert b.state_id is not None and b.cursor_state_id is not None and b.window_size is not None
                guard = f"({sref(b.cursor_state_id)}.count >= {b.window_size}ULL)"
                if b.nan_mask_state_id is not None:
                    mask_checks = " || ".join(
                        f"{sref(mid)}.has_nan()" for mid in b.nan_mask_state_id.split(",") if mid
                    )
                    if mask_checks:
                        guard = f"({guard} && !({mask_checks}))"
                target_lines.append(
                    f"        const double {vname} = {guard} ? {sref(b.state_id)} : ik::runtime::kQuietNaN;"
                )
            elif k == "inc_diff_val":
                assert b.state_id is not None
                target_lines.append(f"        const double {vname} = {sref(b.state_id)}.value;")
            elif k == "mat_slot_val":
                assert b.state_id is not None
                target_lines.append(f"        const double {vname} = {sref(b.state_id)};")
            else:
                raise CodegenError(f"Unsupported NodeBinding read_expr_kind {k!r} on node n{nid}.")
            var_map[nid] = vname
            return vname

        # Inline stateless expression: ensure all inputs are evaluated first
        for e in n.inputs:
            emit_read_value_for_binding(
                e.node_id,
                var_prefix,
                target_lines,
                var_map,
                is_init_phase=is_init_phase,
                bypass_nid=bypass_nid,
                reuse_slots=reuse_slots,
            )
        expr_s = _emit_expr_inline(n, var_map, nmap)
        target_lines.append(f"        const double {vname} = {expr_s};")
        var_map[nid] = vname
        return vname

    lines: List[str] = []
    lines.append("#pragma once")
    lines.append("")
    lines.append("// ============================================================================")
    lines.append("// Auto-generated by incremental-kernel C++17 AOT Codegen (Step 6.5)")
    lines.append(f"// Kernel : {plan.name}")
    lines.append(f"// Layout : {plan.layout.value}")
    lines.append(f"// Outputs: {len(plan.outputs)}")
    lines.append("// ============================================================================")
    lines.append("")
    has_simd_states = any(s.kind in ("vector_rolling_sum", "vector_shifted_moments") for s in plan.states)
    lines.append('#include "runtime/ik_primitives.hpp"')
    lines.append('#include "runtime/ik_memory.hpp"')
    if has_simd_states:
        lines.append('#include "runtime/ik_simd.hpp"')
    lines.append("")
    lines.append("#include <algorithm>")
    lines.append("#include <cmath>")
    lines.append("#include <cstddef>")
    lines.append("#include <cstdint>")
    lines.append("#include <cstring>")
    lines.append("")
    lines.append(f"class {plan.name} {{")
    lines.append("public:")
    lines.append(f"    static constexpr std::size_t kNumOutputs = {len(plan.outputs)};")
    lines.append(f"    static constexpr std::size_t kNumEvents = {len(ir.events)};")
    if has_lazy:
        lines.append(f"    static constexpr uint64_t kInitDirtyMask = {init_dirty_hex};")
    lines.append("")
    lines.append("    enum class EventKind : uint8_t {")
    for ev_idx, ev in enumerate(ir.events):
        lines.append(f"        {ev.name} = {ev_idx},")
    lines.append("    };")
    lines.append("")
    for ev in ir.events:
        lines.append(f"    struct Payload_{ev.name} {{")
        if ev.fields:
            for f in ev.fields:
                lines.append(f"        {_cpp_param_type(f.dtype)} {f.name} = 0;")
        else:
            lines.append("        uint8_t _empty = 0;")
        lines.append("    };")
    lines.append("")
    lines.append("    struct BatchEvent {")
    lines.append("        uint32_t key_id = 0;")
    lines.append(f"        EventKind event_kind = EventKind::{ir.events[0].name};")
    lines.append("        bool read_after = false;")
    lines.append("        union Payload {")
    for ev in ir.events:
        lines.append(f"            Payload_{ev.name} {ev.name};")
    lines.append(f"            Payload() noexcept : {ir.events[0].name}{{}} {{}}")
    lines.append("        } payload;")
    lines.append("")
    for ev in ir.events:
        fparams = [f"{_cpp_param_type(f.dtype)} in_{f.name}" for f in ev.fields]
        sig_parts = ["uint32_t key"] + fparams + ["bool read_after_flag = false"]
        lines.append(f"        static inline BatchEvent make_{ev.name}({', '.join(sig_parts)}) noexcept {{")
        lines.append("            BatchEvent e;")
        lines.append("            e.key_id = key;")
        lines.append(f"            e.event_kind = EventKind::{ev.name};")
        lines.append("            e.read_after = read_after_flag;")
        if ev.fields:
            inits = ", ".join(f"in_{f.name}" for f in ev.fields)
            lines.append(f"            e.payload.{ev.name} = Payload_{ev.name}{{{inits}}};")
        else:
            lines.append(f"            e.payload.{ev.name} = Payload_{ev.name}{{}};")
        lines.append("            return e;")
        lines.append("        }")
    lines.append("    };")
    lines.append("")
    lines.append("    // Caller contract: `key < num_keys()` for all on_<event>/read_features calls;")
    lines.append("    // `out` passed to read_features must point to at least `kNumOutputs` doubles.")

    # Constructor (preserves single-arg API; adds optional PagePolicy default=Default)
    if not is_split:
        init_list = "states_(num_keys, page_policy)"
    else:
        parts = ["num_keys_(num_keys)"]
        if hot_states:
            parts.append("hot_(num_keys, page_policy)")
        if cold_states:
            parts.append("cold_(num_keys, page_policy)")
        init_list = ", ".join(parts)

    ctor_sig = f"explicit {plan.name}(std::size_t num_keys, ik::runtime::PagePolicy page_policy = ik::runtime::PagePolicy::Default)"
    if has_eager:
        lines.append(f"    {ctor_sig} : {init_list} {{")
        lines.append("        for (std::size_t k = 0; k < num_keys; ++k) {")
        lines.append("            init_eager_outputs_(static_cast<uint32_t>(k));")
        lines.append("        }")
        lines.append("    }")
    else:
        lines.append(f"    {ctor_sig} : {init_list} {{}}")
    lines.append("")

    # reset()
    lines.append("    inline void reset() noexcept {")
    if not is_split:
        lines.append("        for (auto &s : states_) {")
        lines.append("            s.reset();")
        lines.append("        }")
    else:
        if hot_states:
            lines.append("        for (auto &h : hot_) {")
            lines.append("            h.reset();")
            lines.append("        }")
        if cold_states:
            lines.append("        for (auto &c : cold_) {")
            lines.append("            c.reset();")
            lines.append("        }")
    if has_eager:
        lines.append("        for (std::size_t k = 0; k < num_keys(); ++k) {")
        lines.append("            init_eager_outputs_(static_cast<uint32_t>(k));")
        lines.append("        }")
    lines.append("    }")
    lines.append("")

    # Size & memory introspection methods
    if not is_split:
        lines.append("    inline std::size_t num_keys() const noexcept { return states_.size(); }")
        lines.append("    static constexpr std::size_t state_bytes_per_key() noexcept { return sizeof(KeyState); }")
        lines.append("    inline std::size_t state_bytes_total() const noexcept { return sizeof(KeyState) * states_.size(); }")
        lines.append("    inline std::size_t logical_state_bytes() const noexcept { return states_.logical_bytes(); }")
        lines.append("    inline std::size_t mapped_state_bytes() const noexcept { return states_.mapped_bytes(); }")
        lines.append("    inline bool using_mmap_path() const noexcept { return states_.using_mmap_path(); }")
        lines.append("    inline bool requested_hugepage_path() const noexcept { return states_.requested_hugepage_path(); }")
        lines.append("    inline ik::runtime::SmapsReport inspect_smaps() const noexcept { return states_.inspect_smaps(); }")
    else:
        hot_sz = "sizeof(HotState)" if hot_states else "0"
        cold_sz = "sizeof(ColdState)" if cold_states else "0"
        lines.append("    inline std::size_t num_keys() const noexcept { return num_keys_; }")
        lines.append(f"    static constexpr std::size_t hot_state_bytes_per_key() noexcept {{ return {hot_sz}; }}")
        lines.append(f"    static constexpr std::size_t cold_state_bytes_per_key() noexcept {{ return {cold_sz}; }}")
        lines.append(
            "    static constexpr std::size_t state_bytes_per_key() noexcept { "
            "return hot_state_bytes_per_key() + cold_state_bytes_per_key(); }"
        )
        lines.append(
            "    inline std::size_t state_bytes_total() const noexcept { "
            "return state_bytes_per_key() * num_keys_; }"
        )
        log_expr = " + ".join(([ "hot_.logical_bytes()" ] if hot_states else []) + ([ "cold_.logical_bytes()" ] if cold_states else [])) or "0"
        map_expr = " + ".join(([ "hot_.mapped_bytes()" ] if hot_states else []) + ([ "cold_.mapped_bytes()" ] if cold_states else [])) or "0"
        mmap_expr = " || ".join(([ "hot_.using_mmap_path()" ] if hot_states else []) + ([ "cold_.using_mmap_path()" ] if cold_states else [])) or "false"
        thp_expr = " || ".join(([ "hot_.requested_hugepage_path()" ] if hot_states else []) + ([ "cold_.requested_hugepage_path()" ] if cold_states else [])) or "false"
        lines.append(f"    inline std::size_t logical_state_bytes() const noexcept {{ return {log_expr}; }}")
        lines.append(f"    inline std::size_t mapped_state_bytes() const noexcept {{ return {map_expr}; }}")
        lines.append(f"    inline bool using_mmap_path() const noexcept {{ return {mmap_expr}; }}")
        lines.append(f"    inline bool requested_hugepage_path() const noexcept {{ return {thp_expr}; }}")
        lines.append("    inline ik::runtime::SmapsReport inspect_smaps() const noexcept {")
        lines.append("        ik::runtime::SmapsReport r;")
        if hot_states:
            lines.append("        auto rh = hot_.inspect_smaps();")
            lines.append("        r.vma_size_kb += rh.vma_size_kb; r.rss_kb += rh.rss_kb; r.anon_huge_pages_kb += rh.anon_huge_pages_kb; r.matched_vmas += rh.matched_vmas; r.thp_eligible = rh.thp_eligible;")
        if cold_states:
            lines.append("        auto rc = cold_.inspect_smaps();")
            lines.append("        r.vma_size_kb += rc.vma_size_kb; r.rss_kb += rc.rss_kb; r.anon_huge_pages_kb += rc.anon_huge_pages_kb; r.matched_vmas += rc.matched_vmas; if (rc.thp_eligible >= 0) r.thp_eligible = rc.thp_eligible;")
        lines.append("        return r;")
        lines.append("    }")
    lines.append("")

    # ------------------------------------------------------------------
    # Emit one on_<event>(uint32_t key, <full schema fields>) per EventDecl
    # ------------------------------------------------------------------
    # Map ema state_id -> list of IR node_ids bound to it
    ema_nodes_by_state: Dict[str, List[int]] = {}
    for nid, nb in plan.node_bindings.items():
        if nb.read_expr_kind == "ema_value" and nb.state_id is not None:
            ema_nodes_by_state.setdefault(nb.state_id, []).append(nid)

    ev_touched_states: Dict[str, List[str]] = {ev.name: [] for ev in ir.events}

    for ev in ir.events:
        params_sig = ["uint32_t key"]
        field_param_by_node: Dict[int, str] = {}
        for f in ev.fields:
            pname = f"in_{f.name}"
            params_sig.append(f"{_cpp_param_type(f.dtype)} {pname}")
            field_param_by_node[f.node_id] = pname

        lines.append(f"    inline void on_{ev.name}({', '.join(params_sig)}) noexcept {{")
        ep = plan.event_plans[ev.name]

        if not ep.steps:
            for f in ev.fields:
                lines.append(f"        (void)in_{f.name};")
            lines.append("        (void)key;")
            lines.append("    }")
            lines.append("")
            continue

        body_lines: List[str] = []
        ev_var_map: Dict[int, str] = {}
        for n in ir.nodes:
            if n.op == "const":
                ev_var_map[n.node_id] = _format_double_literal(float(n.params_dict()["value"]))

        evict_var_for_stat: Dict[str, Tuple[str, str]] = {}
        evict_var_for_nmask: Dict[str, Tuple[str, str]] = {}
        # Step 8 (P0-1) three-tier deduplication caches within Phase B1 of this event:
        # 1. Warmup guard : (cursor_id, w) -> ev_var
        # 2. Evict index  : (cursor_id, w, idx_mode, buf_cap) -> idx_var
        # 3. Old sample   : (ring_id, idx_key) -> old_var
        shared_ev_guard: Dict[Tuple[str, int], str] = {}
        shared_ev_index: Dict[Tuple[str, int, str, int], str] = {}
        shared_old_read: Dict[Tuple[str, Tuple[str, int, str, int]], str] = {}
        isnan_var_by_inp: Dict[int, str] = {}
        safe_val_var_by_inp: Dict[int, str] = {}

        def ensure_nan_safe(inp_id: int) -> Tuple[str, str]:
            if inp_id in isnan_var_by_inp:
                return isnan_var_by_inp[inp_id], safe_val_var_by_inp[inp_id]
            raw_expr = ev_var_map[inp_id]
            if nmap[inp_id].dtype == DType.INT8:
                raw_expr = f"static_cast<double>({raw_expr})"
            iv = f"isnan_n{inp_id}"
            sv = f"safe_n{inp_id}"
            body_lines.append(f"        const uint8_t {iv} = static_cast<uint8_t>(std::isnan({raw_expr}) ? 1 : 0);")
            body_lines.append(f"        const double {sv} = {iv} ? 0.0 : {raw_expr};")
            isnan_var_by_inp[inp_id] = iv
            safe_val_var_by_inp[inp_id] = sv
            return iv, sv

        for step in ep.steps:
            det = dict(step.detail)

            if step.step_kind == "mark_event_present":
                body_lines.append(f"        {sref(step.target)} = true;")

            elif step.step_kind == "bind_field":
                nid = int(step.target[1:])
                pname = field_param_by_node[nid]
                ev_var_map[nid] = pname
                pslot = det.get("persist_slot")
                if pslot:
                    ref = sref(pslot)
                    if _state_presence_id(state_by_id[pslot]) is not None:
                        body_lines.append(f"        {ref} = {pname};")
                    else:
                        body_lines.append(f"        {ref}.value = {pname};")
                        body_lines.append(f"        {ref}.has_value = true;")

            elif step.step_kind == "eval_temp":
                nid = int(step.target[1:])
                node = nmap[nid]
                vname = f"t_n{nid}"
                if node.op == "latest_ref":
                    nb = plan.node_bindings[nid]
                    assert nb.state_id is not None
                    st_info = state_by_id[nb.state_id]
                    pres_id = _state_presence_id(st_info)
                    ref = sref(nb.state_id)
                    if pres_id is not None:
                        body_lines.append(
                            f"        const double {vname} = {sref(pres_id)} ? {ref} : ik::runtime::kQuietNaN;"
                        )
                    else:
                        body_lines.append(
                            f"        const double {vname} = {ref}.has_value ? {ref}.value : ik::runtime::kQuietNaN;"
                        )
                    ev_var_map[nid] = vname
                else:
                    # Ensure any rolling/stateful inputs (e.g. in Phase C1) are bound in ev_var_map
                    for e in node.inputs:
                        if e.node_id not in ev_var_map:
                            emit_read_value_for_binding(e.node_id, "t", body_lines, ev_var_map)
                    expr_s = _emit_expr_inline(node, ev_var_map, nmap)
                    body_lines.append(f"        const double {vname} = {expr_s};")
                    ev_var_map[nid] = vname

            elif step.step_kind == "update_passive_source":
                slot_id = step.target
                src_nid = int(det["src_node"])
                if src_nid not in ev_var_map:
                    emit_read_value_for_binding(src_nid, "ps", body_lines, ev_var_map)
                val_expr = ev_var_map[src_nid]
                if nmap[src_nid].dtype == DType.INT8:
                    val_expr = f"static_cast<double>({val_expr})"
                ref = sref(slot_id)
                if _state_presence_id(state_by_id[slot_id]) is not None:
                    body_lines.append(f"        {ref} = {val_expr};")
                else:
                    body_lines.append(f"        {ref}.value = {val_expr};")
                    body_lines.append(f"        {ref}.has_value = true;")

            elif step.step_kind == "capture_snapshot":
                sslot = step.target
                src_nid = int(det["src_node"])
                if src_nid not in ev_var_map:
                    emit_read_value_for_binding(src_nid, "sn", body_lines, ev_var_map)
                val_expr = ev_var_map[src_nid]
                if nmap[src_nid].dtype == DType.INT8:
                    val_expr = f"static_cast<double>({val_expr})"
                body_lines.append(f"        {sref(sslot)} = {val_expr};")

            elif step.step_kind == "read_evict":
                ring_id = step.target
                w = int(det["window"])
                idx_mode = det["index_mode"]
                buf_cap = int(det["buf_cap"])
                fid = state_by_id[ring_id].family_id
                assert fid is not None
                cid = wf_by_id[fid].cursor_state_id
                cref = sref(cid)
                rref = sref(ring_id)

                if _dedup_evict:
                    # Tier 1: Shared warmup guard (cursor, W)
                    ev_key = (cid, w)
                    if ev_key not in shared_ev_guard:
                        ev_var = f"ev_{cid}_w{w}"
                        body_lines.append(f"        const bool {ev_var} = ({cref}.count >= {w}ULL);")
                        shared_ev_guard[ev_key] = ev_var
                    else:
                        ev_var = shared_ev_guard[ev_key]

                    # Tier 2: Shared guarded evict index (cursor, W, idx_mode, buf_cap)
                    idx_key = (cid, w, idx_mode, buf_cap)
                    if idx_key not in shared_ev_index:
                        if idx_mode == "cursor_direct":
                            idx_var = f"idx_{cid}_w{w}_d"
                            body_lines.append(
                                f"        const uint32_t {idx_var} = {ev_var} ? {cref}.evict_index({w}ULL) : 0u;"
                            )
                        else:
                            idx_var = f"idx_{cid}_w{w}_m{buf_cap}"
                            body_lines.append(
                                f"        const uint32_t {idx_var} = {ev_var} "
                                f"? static_cast<uint32_t>(({cref}.count - {w}ULL) % {buf_cap}ULL) : 0u;"
                            )
                        shared_ev_index[idx_key] = idx_var
                    else:
                        idx_var = shared_ev_index[idx_key]

                    # Tier 3: Shared old-sample load (physical ring_id, idx_key)
                    read_key = (ring_id, idx_key)
                    if "for_stat" in det:
                        stat_id = det["for_stat"]
                        if read_key not in shared_old_read:
                            old_var = f"old_{ring_id}_w{w}"
                            body_lines.append(
                                f"        const double {old_var} = {ev_var} ? {rref}.at({idx_var}) : 0.0;"
                            )
                            shared_old_read[read_key] = old_var
                        else:
                            old_var = shared_old_read[read_key]
                        evict_var_for_stat[stat_id] = (ev_var, old_var)
                    elif "for_nan_mask" in det:
                        nmask_id = det["for_nan_mask"]
                        if read_key not in shared_old_read:
                            old_var = f"old_{ring_id}_w{w}"
                            body_lines.append(
                                f"        const uint8_t {old_var} = {ev_var} ? {rref}.at({idx_var}) : static_cast<uint8_t>(0);"
                            )
                            shared_old_read[read_key] = old_var
                        else:
                            old_var = shared_old_read[read_key]
                        evict_var_for_nmask[nmask_id] = (ev_var, old_var)
                    else:
                        raise CodegenError(f"Unknown read_evict target detail: {det}")
                else:
                    if idx_mode == "cursor_direct":
                        idx_expr = f"{cref}.evict_index({w}ULL)"
                    else:
                        idx_expr = f"static_cast<uint32_t>(({cref}.count - {w}ULL) % {buf_cap}ULL)"

                    if "for_stat" in det:
                        stat_id = det["for_stat"]
                        ev_var = f"ev_{stat_id}"
                        old_var = f"old_{stat_id}"
                        body_lines.append(f"        const bool {ev_var} = ({cref}.count >= {w}ULL);")
                        body_lines.append(f"        const double {old_var} = {ev_var} ? {rref}.at({idx_expr}) : 0.0;")
                        evict_var_for_stat[stat_id] = (ev_var, old_var)
                    elif "for_nan_mask" in det:
                        nmask_id = det["for_nan_mask"]
                        ev_var = f"ev_{nmask_id}"
                        old_var = f"old_{nmask_id}"
                        body_lines.append(f"        const bool {ev_var} = ({cref}.count >= {w}ULL);")
                        body_lines.append(
                            f"        const uint8_t {old_var} = {ev_var} ? {rref}.at({idx_expr}) : static_cast<uint8_t>(0);"
                        )
                        evict_var_for_nmask[nmask_id] = (ev_var, old_var)
                    else:
                        raise CodegenError(f"Unknown read_evict target detail: {det}")

            elif step.step_kind == "update_vec_stat":
                vec_id = step.target
                ref = sref(vec_id)
                inp_id = int(det["input_node_id"])
                m_lanes = int(det["num_lanes"])
                padded_m = ((m_lanes + 3) // 4) * 4
                member_stat_ids = det["member_stat_ids"]
                guard_rule = det.get("nan_guard_rule", "direct")
                if guard_rule == "sub_zero_if_missing":
                    _, inp_expr = ensure_nan_safe(inp_id)
                else:
                    if inp_id not in ev_var_map:
                        emit_read_value_for_binding(inp_id, "u", body_lines, ev_var_map)
                    inp_expr = ev_var_map[inp_id]
                    if nmap[inp_id].dtype == DType.INT8:
                        inp_expr = f"static_cast<double>({inp_expr})"
                ev_elems: List[str] = []
                old_elems: List[str] = []
                for sid in member_stat_ids:
                    ev_var, old_var = evict_var_for_stat[sid]
                    ev_elems.append(f"({ev_var} ? ~0ULL : 0ULL)")
                    old_elems.append(old_var)
                for _ in range(padded_m - m_lanes):
                    ev_elems.append("0ULL")
                    old_elems.append("0.0")
                body_lines.append(
                    f"        alignas(32) const uint64_t evm_{vec_id}[{padded_m}] = {{{', '.join(ev_elems)}}};"
                )
                body_lines.append(
                    f"        alignas(32) const double old_{vec_id}[{padded_m}] = {{{', '.join(old_elems)}}};"
                )
                body_lines.append(f"        {ref}.update_pack({inp_expr}, evm_{vec_id}, old_{vec_id});")

            elif step.step_kind == "update_stat":
                stat_id = step.target
                kind = det["kind"]
                ref = sref(stat_id)

                if kind == "rolling_nan_mask":
                    inp_id = int(det["input_node"])
                    iv, _ = ensure_nan_safe(inp_id)
                    ev_var, old_var = evict_var_for_nmask[stat_id]
                    body_lines.append(f"        {ref}.update({iv}, {ev_var}, {old_var});")

                elif kind in ("rolling_sum", "shifted_moments"):
                    inp_id = int(det["input_node_id"])
                    guard_rule = det.get("nan_guard_rule", "direct")
                    if guard_rule == "sub_zero_if_missing":
                        _, inp_expr = ensure_nan_safe(inp_id)
                    else:
                        if inp_id not in ev_var_map:
                            emit_read_value_for_binding(inp_id, "u", body_lines, ev_var_map)
                        inp_expr = ev_var_map[inp_id]
                        if nmap[inp_id].dtype == DType.INT8:
                            inp_expr = f"static_cast<double>({inp_expr})"
                    ev_var, old_var = evict_var_for_stat[stat_id]
                    body_lines.append(f"        {ref}.update({inp_expr}, {ev_var}, {old_var});")

                elif kind == "mono_deque":
                    inp_id = int(det["input_node_id"])
                    fid = int(det["family_id"])
                    cid = wf_by_id[fid].cursor_state_id
                    guard_rule = det.get("nan_guard_rule", "direct_seq_push")
                    if guard_rule == "sub_zero_push_continuous_seq_with_nan_mask":
                        _, inp_expr = ensure_nan_safe(inp_id)
                    else:
                        if inp_id not in ev_var_map:
                            emit_read_value_for_binding(inp_id, "u", body_lines, ev_var_map)
                        inp_expr = ev_var_map[inp_id]
                        if nmap[inp_id].dtype == DType.INT8:
                            inp_expr = f"static_cast<double>({inp_expr})"
                    body_lines.append(f"        {ref}.push({sref(cid)}.count, {inp_expr});")

                elif kind == "shared_mono_deque_cursor":
                    inp_id = int(det["input_node_id"])
                    fid = int(det["family_id"])
                    cid = wf_by_id[fid].cursor_state_id
                    guard_rule = det.get("nan_guard_rule", "direct_seq_push")
                    if guard_rule == "sub_zero_push_continuous_seq_with_nan_mask":
                        _, inp_expr = ensure_nan_safe(inp_id)
                    else:
                        if inp_id not in ev_var_map:
                            emit_read_value_for_binding(inp_id, "u", body_lines, ev_var_map)
                        inp_expr = ev_var_map[inp_id]
                        if nmap[inp_id].dtype == DType.INT8:
                            inp_expr = f"static_cast<double>({inp_expr})"
                    wins_lit = ", ".join(f"{int(w)}ULL" for w in det["shared_windows"])
                    w_arr_var = f"wins_{stat_id}"
                    body_lines.append(f"        static constexpr size_t {w_arr_var}[] = {{{wins_lit}}};")
                    body_lines.append(f"        {ref}.push({sref(cid)}.count, {inp_expr}, {w_arr_var});")

                elif kind == "ema":
                    inp_id = int(det["input_node_id"])
                    if inp_id not in ev_var_map:
                        emit_read_value_for_binding(inp_id, "em", body_lines, ev_var_map)
                    inp_expr = ev_var_map[inp_id]
                    if nmap[inp_id].dtype == DType.INT8:
                        inp_expr = f"static_cast<double>({inp_expr})"
                    alpha_lit = _format_double_literal(float(det["alpha"]))
                    body_lines.append(f"        {ref}.update({inp_expr}, {alpha_lit});")
                    for enid in ema_nodes_by_state.get(stat_id, ()):
                        ev_var_map[enid] = f"{ref}.value"

                elif kind == "joint_rolling_sum":
                    terms = det["terms"]
                    for tidx, (coeff, inp_id, _w, _ring_id, nmask_id) in enumerate(terms):
                        if nmask_id:
                            _, inp_expr = ensure_nan_safe(int(inp_id))
                        else:
                            if int(inp_id) not in ev_var_map:
                                emit_read_value_for_binding(int(inp_id), "ju", body_lines, ev_var_map)
                            inp_expr = ev_var_map[int(inp_id)]
                            if nmap[int(inp_id)].dtype == DType.INT8:
                                inp_expr = f"static_cast<double>({inp_expr})"
                        ev_var, old_var = evict_var_for_stat[f"{stat_id}_t{tidx}"]
                        c_lit = _format_double_literal(float(coeff))
                        body_lines.append(f"        if ({ev_var}) {ref} -= ({c_lit}) * {old_var};")
                        body_lines.append(f"        {ref} += ({c_lit}) * {inp_expr};")

                else:
                    raise CodegenError(f"Unsupported stat update kind {kind!r}.")

            elif step.step_kind == "write_ring":
                ring_id = step.target
                inp_id = int(det["input_node"])
                idx_mode = det["index_mode"]
                buf_cap = int(det["buf_cap"])
                st_info = state_by_id[ring_id]
                fid = st_info.family_id
                assert fid is not None
                cid = wf_by_id[fid].cursor_state_id
                cref = sref(cid)
                rref = sref(ring_id)

                if idx_mode == "cursor_direct":
                    pos_expr = f"{cref}.pos"
                else:
                    pos_expr = f"static_cast<uint32_t>({cref}.count % {buf_cap}ULL)"

                if st_info.kind == "nan_ring_buffer":
                    iv, _ = ensure_nan_safe(inp_id)
                    body_lines.append(f"        {rref}.write({pos_expr}, {iv});")
                else:
                    if det.get("nan_safe_zero", False):
                        _, inp_expr = ensure_nan_safe(inp_id)
                    else:
                        if inp_id not in ev_var_map:
                            emit_read_value_for_binding(inp_id, "w", body_lines, ev_var_map)
                        inp_expr = ev_var_map[inp_id]
                        if nmap[inp_id].dtype == DType.INT8:
                            inp_expr = f"static_cast<double>({inp_expr})"
                    body_lines.append(f"        {rref}.write({pos_expr}, {inp_expr});")

            elif step.step_kind == "advance_cursor":
                cid = step.target
                body_lines.append(f"        {sref(cid)}.advance();")

            elif step.step_kind == "materialize_mid":
                mslot = step.target
                nid = int(det["node_id"])
                val_var = emit_read_value_for_binding(nid, "mm", body_lines, ev_var_map, bypass_nid=nid)
                body_lines.append(f"        {sref(mslot)} = {val_var};")
                ev_var_map[nid] = sref(mslot)

            elif step.step_kind == "update_inc_diff":
                isid = step.target
                tid = int(det["target_node"])
                assert plan.inc_mat_plan is not None
                ispec = plan.inc_mat_plan.inc_diff_by_target()[tid]
                st_ref = sref(isid)
                # Evaluate all leaf inputs first (including passive latest_ref sampled at this event!)
                leaf_vars: Dict[int, str] = {}
                finite_checks: List[str] = [f"{st_ref}.initialized", f"std::isfinite({st_ref}.value)"]
                for lnid in ispec.leaf_node_ids:
                    lv = emit_read_value_for_binding(lnid, f"il_{tid}", body_lines, ev_var_map)
                    if nmap[lnid].dtype == DType.INT8 and lv in field_param_by_node.values():
                        lv = f"static_cast<double>({lv})"
                    leaf_vars[lnid] = lv
                    if nmap[lnid].op != "const":
                        finite_checks.append(f"std::isfinite({lv})")
                ok_var = f"inc_ok_{tid}"
                body_lines.append(f"        const bool {ok_var} = ({' && '.join(finite_checks)});")
                body_lines.append(f"        if ({ok_var}) {{")
                # Incremental shared DAG finite-difference branch
                delta_var: Dict[int, str] = {}
                new_var: Dict[int, str] = dict(leaf_vars)
                old_var: Dict[int, str] = dict(leaf_vars)
                for stp in ispec.steps:
                    snid = stp.node_id
                    dv = f"d_{tid}_n{snid}"
                    nv = f"nv_{tid}_n{snid}"
                    ov = f"ov_{tid}_n{snid}"
                    if stp.op == "leaf":
                        if stp.needs_old_slot and stp.old_slot_id is not None:
                            oref = sref(stp.old_slot_id)
                            body_lines.append(f"            const double {ov} = {oref};")
                            body_lines.append(f"            const double {dv} = {leaf_vars[snid]} - {ov};")
                            body_lines.append(f"            {oref} = {leaf_vars[snid]};")
                            old_var[snid] = ov
                            delta_var[snid] = dv
                        else:
                            delta_var[snid] = "0.0"
                    elif stp.op == "neg":
                        c0 = stp.inputs[0]
                        body_lines.append(f"            const double {dv} = -{delta_var[c0]};")
                        delta_var[snid] = dv
                        if stp.needs_old_slot and stp.old_slot_id is not None:
                            oref = sref(stp.old_slot_id)
                            body_lines.append(f"            const double {ov} = {oref};")
                            body_lines.append(f"            const double {nv} = {ov} + {dv};")
                            body_lines.append(f"            {oref} = {nv};")
                            old_var[snid] = ov
                            new_var[snid] = nv
                    elif stp.op in ("add", "sub"):
                        c0, c1 = stp.inputs
                        sym = "+" if stp.op == "add" else "-"
                        body_lines.append(f"            const double {dv} = {delta_var[c0]} {sym} {delta_var[c1]};")
                        delta_var[snid] = dv
                        if stp.needs_old_slot and stp.old_slot_id is not None:
                            oref = sref(stp.old_slot_id)
                            body_lines.append(f"            const double {ov} = {oref};")
                            body_lines.append(f"            const double {nv} = {ov} + {dv};")
                            body_lines.append(f"            {oref} = {nv};")
                            old_var[snid] = ov
                            new_var[snid] = nv
                    elif stp.op == "mul":
                        c0, c1 = stp.inputs
                        a_new_expr = new_var[c0]
                        b_old_expr = old_var[c1]
                        body_lines.append(
                            f"            const double {dv} = ({delta_var[c0]} * {b_old_expr}) + ({a_new_expr} * {delta_var[c1]});"
                        )
                        delta_var[snid] = dv
                        if stp.needs_old_slot and stp.old_slot_id is not None:
                            oref = sref(stp.old_slot_id)
                            body_lines.append(f"            const double {ov} = {oref};")
                            body_lines.append(f"            const double {nv} = {ov} + {dv};")
                            body_lines.append(f"            {oref} = {nv};")
                            old_var[snid] = ov
                            new_var[snid] = nv
                body_lines.append(f"            {st_ref}.value += {delta_var[tid]};")
                body_lines.append("        } else {")
                # Exact direct recomputation fallback (handles init, warmup, NaN/Inf, missing recovery!)
                fb_var: Dict[int, str] = dict(leaf_vars)
                for stp in ispec.steps:
                    snid = stp.node_id
                    fv = f"fb_{tid}_n{snid}"
                    if stp.op == "leaf":
                        if stp.needs_old_slot and stp.old_slot_id is not None:
                            body_lines.append(f"            {sref(stp.old_slot_id)} = {leaf_vars[snid]};")
                    elif stp.op == "neg":
                        c0 = stp.inputs[0]
                        body_lines.append(f"            const double {fv} = -{fb_var[c0]};")
                        fb_var[snid] = fv
                        if stp.needs_old_slot and stp.old_slot_id is not None:
                            body_lines.append(f"            {sref(stp.old_slot_id)} = {fv};")
                    elif stp.op in ("add", "sub", "mul"):
                        c0, c1 = stp.inputs
                        sym = {"add": "+", "sub": "-", "mul": "*"}[stp.op]
                        body_lines.append(f"            const double {fv} = ({fb_var[c0]} {sym} {fb_var[c1]});")
                        fb_var[snid] = fv
                        if stp.needs_old_slot and stp.old_slot_id is not None:
                            body_lines.append(f"            {sref(stp.old_slot_id)} = {fv};")
                body_lines.append(f"            {st_ref}.value = {fb_var[tid]};")
                body_lines.append(f"            {st_ref}.initialized = std::isfinite({fb_var[tid]});")
                body_lines.append("        }")
                ev_var_map[tid] = f"{st_ref}.value"

            elif step.step_kind == "materialize_eager":
                eslot = step.target
                nid = int(det["node_id"])
                val_var = emit_read_value_for_binding(nid, "eg", body_lines, ev_var_map)
                if nmap[nid].dtype == DType.INT8 and val_var in field_param_by_node.values():
                    val_var = f"static_cast<double>({val_var})"
                body_lines.append(f"        {sref(eslot)} = {val_var};")
                # Safe reuse for subsequent Eager outputs in this same event
                ev_var_map[nid] = sref(eslot)

            elif step.step_kind == "mark_dirty":
                mask_hex = det["or_mask_hex"]
                body_lines.append(f"        {sref('dirty_mask')} |= {mask_hex}ULL;")

            else:
                raise CodegenError(f"Unsupported ExecStep kind {step.step_kind!r}.")

        body_text = "\n".join(body_lines)
        # Record physical states actually accessed by this event (used for generic Event-Aware Prefetch)
        touched_sids: List[str] = []
        for st in plan.states:
            if re.search(rf"\b[shc]\.{re.escape(st.state_id)}\b", body_text):
                touched_sids.append(st.state_id)
        ev_touched_states[ev.name] = touched_sids

        for f in ev.fields:
            pname = f"in_{f.name}"
            if not re.search(rf"\b{re.escape(pname)}\b", body_text):
                lines.append(f"        (void){pname};")

        lines.extend(emit_state_bindings(body_lines, const_refs=False))
        lines.extend(body_lines)
        lines.append("    }")
        lines.append("")

    # ------------------------------------------------------------------
    # Emit read_features(uint32_t key, double* out) [const] noexcept
    # ------------------------------------------------------------------
    const_qual = "" if has_lazy else "const "
    lines.append(f"    inline void read_features(uint32_t key, double *out) {const_qual}noexcept {{")

    read_body: List[str] = []

    # 1) LazyCached group refreshes (each dirty group recomputed once & cleared)
    out_by_name = {o.name: o for o in plan.outputs}
    out_cache_index: Dict[str, Tuple[str, int]] = {}
    for cg in plan.cache_groups:
        for idx_in_grp, oname in enumerate(cg.output_names):
            out_cache_index[oname] = (cg.group_id, idx_in_grp)

    # Build safe read-phase output cache reuse map (Rule 3: cache_groups are topologically sorted)
    read_reuse_slots: Dict[int, str] = {}
    refreshed_cgs: Set[str] = set()
    eager_reuse_slots: Dict[int, str] = {}
    lazy_reuse_by_cg: Dict[str, List[Tuple[int, str]]] = {}
    for rnid, rkind, rtarget, ridx in plan.output_reuse_map:
        if rkind == "eager":
            eager_reuse_slots[rnid] = sref(rtarget)
        elif rkind == "lazy":
            lazy_reuse_by_cg.setdefault(rtarget, []).append((rnid, f"{sref(rtarget)}[{ridx}]"))
    read_reuse_slots.update(eager_reuse_slots)

    for cg in plan.cache_groups:
        dref = sref("dirty_mask")
        gref = sref(cg.group_id)
        mask_lit = f"0x{cg.bit_mask:x}ULL"
        read_body.append(f"        if ({dref} & {mask_lit}) {{")
        grp_lines: List[str] = []
        grp_var_map: Dict[int, str] = {}
        # Only reuse Eager outputs and outputs from ALREADY-refreshed upstream CacheGroups
        cur_reuse = dict(read_reuse_slots)
        for idx_in_grp, oname in enumerate(cg.output_names):
            op_plan = out_by_name[oname]
            v = emit_read_value_for_binding(
                op_plan.node_id,
                f"cg{cg.bit_index}",
                grp_lines,
                grp_var_map,
                bypass_nid=op_plan.node_id if op_plan.node_id in cur_reuse else None,
                reuse_slots=cur_reuse,
            )
            grp_lines.append(f"        {gref}[{idx_in_grp}] = {v};")
            # Now freshly computed within this same CacheGroup -> safe for later outputs in this group
            grp_var_map[op_plan.node_id] = f"{gref}[{idx_in_grp}]"
        for gl in grp_lines:
            read_body.append("    " + gl)
        read_body.append(f"            {dref} &= ~{mask_lit};")
        read_body.append("        }")
        refreshed_cgs.add(cg.group_id)
        for rnid, rref in lazy_reuse_by_cg.get(cg.group_id, ()):
            read_reuse_slots[rnid] = rref

    # 2) Deferred outputs evaluated on read (shared var_map + refreshed output caches)
    def_var_map: Dict[int, str] = {}
    for idx, o in enumerate(plan.outputs):
        if o.policy == ReadPolicy.DEFERRED:
            v = emit_read_value_for_binding(
                o.node_id,
                "r",
                read_body,
                def_var_map,
                reuse_slots=read_reuse_slots,
            )
            read_body.append(f"        out[{idx}] = {v}; // {o.name}")
        elif o.policy == ReadPolicy.EAGER:
            assert o.eager_slot_id is not None
            read_body.append(f"        out[{idx}] = {sref(o.eager_slot_id)}; // {o.name}")
        elif o.policy == ReadPolicy.LAZY_CACHED:
            gid, idx_in_grp = out_cache_index[o.name]
            read_body.append(f"        out[{idx}] = {sref(gid)}[{idx_in_grp}]; // {o.name}")

    lines.extend(emit_state_bindings(read_body, const_refs=not has_lazy))
    lines.extend(read_body)
    lines.append("    }")
    lines.append("")

    # ------------------------------------------------------------------
    # Emit generic Event-Aware Prefetch helpers (derived strictly from KernelPlan)
    # ------------------------------------------------------------------
    _LARGE_HISTORY_KINDS = frozenset({"ring_buffer", "nan_ring_buffer"})
    _EXTREMA_STATE_KINDS = frozenset({"mono_deque", "shared_mono_deque_cursor"})

    for ev in ir.events:
        lines.append(f"    inline void prefetch_{ev.name}(uint32_t key) const noexcept {{")
        touched = ev_touched_states.get(ev.name, [])
        if not touched:
            lines.append("        (void)key;")
            lines.append("    }")
            lines.append("")
            continue

        pf_stmts: List[str] = []
        if is_split:
            touches_hot = any(state_by_id[sid].layout_region == "hot" for sid in touched)
            cold_touched = [sid for sid in touched if state_by_id[sid].layout_region == "cold"]
            if touches_hot and hot_states:
                pf_stmts.append("        ik::runtime::prefetch_rw(&hot_[key]);")
            if cold_touched and cold_states:
                pf_stmts.append("        const ColdState &c = cold_[key];")
                # Prefetch up to 3 warm/stat members (excluding large ring buffers) + up to 2 extrema headers
                warm_sids = [
                    sid for sid in cold_touched
                    if state_by_id[sid].kind not in _LARGE_HISTORY_KINDS
                    and state_by_id[sid].kind not in _EXTREMA_STATE_KINDS
                ]
                ext_sids = [sid for sid in cold_touched if state_by_id[sid].kind in _EXTREMA_STATE_KINDS]
                for sid in warm_sids[:3]:
                    pf_stmts.append(f"        ik::runtime::prefetch_rw(&c.{sid});")
                for sid in ext_sids[:2]:
                    pf_stmts.append(f"        ik::runtime::prefetch_rw(&c.{sid});")
        else:
            pf_stmts.append("        const KeyState &s = states_[key];")
            warm_sids = [
                sid for sid in touched
                if state_by_id[sid].kind not in _LARGE_HISTORY_KINDS
                and state_by_id[sid].kind not in _EXTREMA_STATE_KINDS
            ]
            ext_sids = [sid for sid in touched if state_by_id[sid].kind in _EXTREMA_STATE_KINDS]
            for sid in warm_sids[:4]:
                pf_stmts.append(f"        ik::runtime::prefetch_rw(&s.{sid});")
            for sid in ext_sids[:2]:
                pf_stmts.append(f"        ik::runtime::prefetch_rw(&s.{sid});")

        if not pf_stmts:
            lines.append("        (void)key;")
        else:
            lines.extend(pf_stmts)
        lines.append("    }")
        lines.append("")

    # ------------------------------------------------------------------
    # Emit Batch Execution API (callback-first core + safe buffer wrapper)
    # PrefetchDist is configured solely via compile-time template param (default 0 = disabled).
    # Preserves exact per-event update order and immediate read checkpoints.
    # ------------------------------------------------------------------
    lines.append("    template <std::size_t PrefetchDist = 0, typename ReadCallback>")
    lines.append("    inline void on_batch(const BatchEvent *events, std::size_t count, ReadCallback &&on_read) noexcept {")
    lines.append("        if (!events || count == 0) {")
    lines.append("            return;")
    lines.append("        }")
    lines.append("        double row_buf[kNumOutputs];")
    lines.append("        for (std::size_t i = 0; i < count; ++i) {")
    lines.append("            if constexpr (PrefetchDist > 0) {")
    lines.append("                if (i + PrefetchDist < count) {")
    lines.append("                    prefetch_event_(events[i + PrefetchDist]);")
    lines.append("                }")
    lines.append("            }")
    lines.append("            const BatchEvent &ev = events[i];")
    lines.append("            dispatch_event_(ev);")
    lines.append("            if (ev.read_after) {")
    lines.append("                read_features(ev.key_id, row_buf);")
    lines.append("                on_read(i, ev.key_id, static_cast<const double *>(row_buf));")
    lines.append("            }")
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    template <std::size_t PrefetchDist = 0>")
    lines.append("    inline std::size_t on_batch_to_buffer(")
    lines.append("        const BatchEvent *events,")
    lines.append("        std::size_t count,")
    lines.append("        double *out_buf,")
    lines.append("        std::size_t max_reads")
    lines.append("    ) noexcept {")
    lines.append("        std::size_t written = 0;")
    lines.append("        on_batch<PrefetchDist>(events, count, [&](std::size_t, uint32_t, const double *row) noexcept {")
    lines.append("            if (out_buf != nullptr && written < max_reads) {")
    lines.append("                std::memcpy(out_buf + written * kNumOutputs, row, kNumOutputs * sizeof(double));")
    lines.append("                ++written;")
    lines.append("            }")
    lines.append("        });")
    lines.append("        return written;")
    lines.append("    }")
    lines.append("")

    # ------------------------------------------------------------------
    # Emit private structs, dispatch/prefetch helpers, init_eager_outputs_, and StateBuffer storage
    # ------------------------------------------------------------------
    lines.append("private:")
    lines.append("    inline void dispatch_event_(const BatchEvent &ev) noexcept {")
    if len(ir.events) == 1:
        ev0 = ir.events[0]
        fargs = ["ev.key_id"] + [f"ev.payload.{ev0.name}.{f.name}" for f in ev0.fields]
        lines.append(f"        on_{ev0.name}({', '.join(fargs)});")
    else:
        lines.append("        switch (ev.event_kind) {")
        for ev in ir.events:
            fargs = ["ev.key_id"] + [f"ev.payload.{ev.name}.{f.name}" for f in ev.fields]
            lines.append(f"            case EventKind::{ev.name}: on_{ev.name}({', '.join(fargs)}); break;")
        lines.append("            default: break;")
        lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    inline void prefetch_event_(const BatchEvent &ev) const noexcept {")
    if len(ir.events) == 1:
        ev0 = ir.events[0]
        lines.append(f"        prefetch_{ev0.name}(ev.key_id);")
    else:
        lines.append("        switch (ev.event_kind) {")
        for ev in ir.events:
            lines.append(f"            case EventKind::{ev.name}: prefetch_{ev.name}(ev.key_id); break;")
        lines.append("            default: break;")
        lines.append("        }")
    lines.append("    }")
    lines.append("")
    if not is_split:
        lines.extend(_emit_struct_def("KeyState", aos_states, init_dirty_hex, sort_fields=_sort_struct_fields))
    else:
        if hot_states:
            lines.extend(_emit_struct_def("HotState", hot_states, init_dirty_hex, sort_fields=_sort_struct_fields))
            lines.append("")
        if cold_states:
            lines.extend(_emit_struct_def("ColdState", cold_states, init_dirty_hex, sort_fields=_sort_struct_fields))

    if has_eager:
        lines.append("")
        lines.append("    inline void init_eager_outputs_(uint32_t key) noexcept {")
        init_body: List[str] = []
        init_var_map: Dict[int, str] = {}
        for o in plan.outputs:
            if o.policy == ReadPolicy.EAGER:
                assert o.eager_slot_id is not None
                v = emit_read_value_for_binding(o.node_id, "ie", init_body, init_var_map, is_init_phase=True)
                init_body.append(f"        {sref(o.eager_slot_id)} = {v};")
        lines.extend(emit_state_bindings(init_body, const_refs=False))
        lines.extend(init_body)
        lines.append("    }")

    lines.append("")
    if not is_split:
        lines.append("    ik::runtime::StateBuffer<KeyState> states_;")
        lines.append("public:")
        lines.append("    static constexpr std::size_t per_key_state_bytes() noexcept { return sizeof(KeyState); }")
    else:
        lines.append("    std::size_t num_keys_ = 0;")
        if hot_states:
            lines.append("    ik::runtime::StateBuffer<HotState> hot_;")
        if cold_states:
            lines.append("    ik::runtime::StateBuffer<ColdState> cold_;")
        parts_sz = []
        if hot_states:
            parts_sz.append("sizeof(HotState)")
        if cold_states:
            parts_sz.append("sizeof(ColdState)")
        lines.append("public:")
        lines.append(
            f"    static constexpr std::size_t per_key_state_bytes() noexcept {{ return {' + '.join(parts_sz) if parts_sz else '0'}; }}"
        )
    lines.append("};")
    lines.append("")

    header_code = "\n".join(lines)
    header_filename = f"{plan.name}.hpp"
    header_path: Optional[Path] = None
    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        header_path = out_p / header_filename
        header_path.write_text(header_code, encoding="utf-8")

    return CodegenResult(
        kernel_name=plan.name,
        header_filename=header_filename,
        header_code=header_code,
        header_path=header_path,
        plan=plan,
    )
