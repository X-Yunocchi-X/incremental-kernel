"""Lightweight immutable Intermediate Representation (IR) for incremental-kernel.

Pure Python standard library, zero external dependencies.
Design goals:
- Explicit separation of active trigger event vs. passive latest-value dependencies.
- Explicit presence/missing semantics (distinguishing "source event not yet arrived"
  from "arrived with value 0.0") and window warmup NaN semantics.
- Immutable snapshot returned by Graph.build() so subsequent Graph mutations never
  mutate previously built IRGraph objects.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class SemanticError(ValueError):
    """Raised when graph construction or IR semantic verification fails."""


class DType(str, Enum):
    FLOAT64 = "float64"
    INT8 = "int8"


class ReadPolicy(str, Enum):
    EAGER = "eager"
    DEFERRED = "deferred"
    LAZY_CACHED = "lazy_cached"
    AUTO = "auto"


class LayoutPolicy(str, Enum):
    AOS = "aos"
    HOT_COLD_SPLIT = "hot_cold_split"


class SimdPolicy(str, Enum):
    OFF = "off"
    CROSS_WINDOW_AVX2 = "cross_window_avx2"


class InputRole(str, Enum):
    ACTIVE = "active"
    PASSIVE = "passive"
    CONST = "const"


ROLLING_OPS = frozenset({
    "rolling_sum",
    "rolling_count",
    "rolling_mean",
    "rolling_variance",
    "rolling_stddev",
    "rolling_min",
    "rolling_max",
})

VARIANCE_OPS = frozenset({"rolling_variance", "rolling_stddev"})


@dataclass(frozen=True)
class FieldDecl:
    name: str
    dtype: DType
    event_name: str
    node_id: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype.value,
            "event_name": self.event_name,
            "node_id": self.node_id,
        }


@dataclass(frozen=True)
class EventDecl:
    name: str
    fields: Tuple[FieldDecl, ...]
    expected_freq: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "expected_freq": self.expected_freq,
            "fields": [f.to_dict() for f in self.fields],
        }


@dataclass(frozen=True)
class WindowFamilyDecl:
    family_id: int
    event_name: str
    windows: Tuple[int, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "family_id": self.family_id,
            "event_name": self.event_name,
            "windows": list(self.windows),
        }


@dataclass(frozen=True)
class InputEdge:
    node_id: int
    role: InputRole

    def to_dict(self) -> Dict[str, Any]:
        return {"node_id": self.node_id, "role": self.role.value}


@dataclass(frozen=True)
class IRNode:
    node_id: int
    op: str
    dtype: DType
    inputs: Tuple[InputEdge, ...] = ()
    trigger_event: Optional[str] = None
    source_event: Optional[str] = None
    is_passive: bool = False
    window_family_id: Optional[int] = None
    window_size: Optional[int] = None
    # Presence / missing / warmup semantics metadata (for downstream planner & codegen):
    # - latest_ref    : missing_semantics="nan_until_source_arrives" (tracks source presence;
    #                   distinct from an arrived 0.0 value)
    # - rolling stats : warmup_semantics="nan_until_window_full" (returns NaN while count < W)
    # - rolling_count : warmup_semantics="zero_until_arrives" (returns min(arrived, W) as float64;
    #                   0.0 before any event arrives, never NaN)
    missing_semantics: Optional[str] = None
    warmup_semantics: Optional[str] = None
    params: Tuple[Tuple[str, Any], ...] = ()

    def params_dict(self) -> Dict[str, Any]:
        return dict(self.params)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "node_id": self.node_id,
            "op": self.op,
            "dtype": self.dtype.value,
            "inputs": [e.to_dict() for e in self.inputs],
            "trigger_event": self.trigger_event,
        }
        if self.source_event is not None:
            d["source_event"] = self.source_event
        if self.is_passive:
            d["is_passive"] = True
        if self.window_family_id is not None:
            d["window_family_id"] = self.window_family_id
        if self.window_size is not None:
            d["window_size"] = self.window_size
        if self.missing_semantics is not None:
            d["missing_semantics"] = self.missing_semantics
        if self.warmup_semantics is not None:
            d["warmup_semantics"] = self.warmup_semantics
        if self.params:
            d["params"] = dict(self.params)
        return d


@dataclass(frozen=True)
class OutputDecl:
    name: str
    node_id: int
    policy: ReadPolicy = ReadPolicy.DEFERRED
    expected_read_freq: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "node_id": self.node_id,
            "policy": self.policy.value,
        }
        if self.expected_read_freq is not None:
            d["expected_read_freq"] = self.expected_read_freq
        return d


@dataclass(frozen=True)
class IRGraph:
    name: str
    layout: LayoutPolicy
    events: Tuple[EventDecl, ...]
    window_families: Tuple[WindowFamilyDecl, ...]
    nodes: Tuple[IRNode, ...]
    outputs: Tuple[OutputDecl, ...]
    algebraic_opt: bool = False

    def node_map(self) -> Dict[int, IRNode]:
        return {n.node_id: n for n in self.nodes}

    def output_map(self) -> Dict[str, OutputDecl]:
        return {o.name: o for o in self.outputs}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "layout": self.layout.value,
            "algebraic_opt": self.algebraic_opt,
            "events": [e.to_dict() for e in self.events],
            "window_families": [w.to_dict() for w in self.window_families],
            "nodes": [n.to_dict() for n in self.nodes],
            "outputs": [o.to_dict() for o in self.outputs],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def to_text(self) -> str:
        lines: List[str] = []
        lines.append(
            f"IRGraph({self.name}, layout={self.layout.value}, algebraic_opt={self.algebraic_opt})"
        )
        lines.append("  Events:")
        for ev in self.events:
            fstr = ", ".join(f"{f.name}:{f.dtype.value}@n{f.node_id}" for f in ev.fields)
            freq_s = f" freq={ev.expected_freq}" if ev.expected_freq is not None else ""
            lines.append(f"    event {ev.name}{freq_s} [{fstr}]")
        if self.window_families:
            lines.append("  WindowFamilies:")
            for wf in self.window_families:
                lines.append(
                    f"    wf{wf.family_id} = count_windows(event={wf.event_name}, windows={list(wf.windows)})"
                )
        lines.append("  Nodes:")
        for n in self.nodes:
            args = ", ".join(f"{e.role.value}:n{e.node_id}" for e in n.inputs)
            meta: List[str] = []
            if n.trigger_event is not None:
                meta.append(f"trig={n.trigger_event}")
            if n.source_event is not None:
                meta.append(f"src={n.source_event}")
            if n.is_passive:
                meta.append("passive")
            if n.window_family_id is not None:
                meta.append(f"wf={n.window_family_id}")
            if n.window_size is not None:
                meta.append(f"w={n.window_size}")
            if n.missing_semantics is not None:
                meta.append(f"missing={n.missing_semantics}")
            if n.warmup_semantics is not None:
                meta.append(f"warmup={n.warmup_semantics}")
            for k, v in n.params:
                meta.append(f"{k}={v}")
            meta_s = (" {" + ", ".join(meta) + "}") if meta else ""
            lines.append(f"    n{n.node_id:<3d} : {n.dtype.value:<7s} = {n.op}({args}){meta_s}")
        lines.append("  Outputs:")
        for o in self.outputs:
            rf = f", read_freq={o.expected_read_freq}" if o.expected_read_freq is not None else ""
            lines.append(f"    out {o.name} = n{o.node_id} [policy={o.policy.value}{rf}]")
        return "\n".join(lines)
