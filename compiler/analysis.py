"""Logical Event Dependency Analysis for incremental-kernel IR.

Pure Python standard library, zero external dependencies.
Produces a deterministic, exportable analysis for the downstream Joint State Planner:
1. Active trigger event per node.
2. Complete data dependencies (direct active/passive + transitive).
3. Passive latest-value sources, update requirements, and consumers.
4. Per-event declared fields vs. live fields, live stateful nodes, and valid topological order.
5. True invalidation events per output (strictly following active edges; NEVER crossing
   `latest_ref` passive edges).
6. Classification of nodes into `must_eager_on_event` (stateful ops, passive sources,
   passive-sampling snapshot expressions, and their transitive active dependencies)
   vs. `deferrable_to_read` (pure stateless derived computations safe to delay to Read).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from compiler.ir import (
    IRGraph,
    IRNode,
    InputRole,
    ROLLING_OPS,
)
from compiler.verify import verify_ir

_STATEFUL_OPS = ROLLING_OPS | frozenset({"ema"})


@dataclass(frozen=True)
class PassiveSourceInfo:
    latest_node_id: int
    source_node_id: int
    source_event: str
    missing_semantics: Optional[str]
    requires_source_update: bool
    consumer_node_ids: Tuple[int, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "latest_node_id": self.latest_node_id,
            "source_node_id": self.source_node_id,
            "source_event": self.source_event,
            "missing_semantics": self.missing_semantics,
            "requires_source_update": self.requires_source_update,
            "consumer_node_ids": list(self.consumer_node_ids),
        }


@dataclass(frozen=True)
class EventDomainPlan:
    event_name: str
    declared_field_nodes: Tuple[int, ...]
    live_field_nodes: Tuple[int, ...]
    live_state_nodes: Tuple[int, ...]
    passive_source_nodes: Tuple[int, ...]
    eval_order: Tuple[int, ...]
    must_eager_nodes: Tuple[int, ...]
    deferrable_nodes: Tuple[int, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_name": self.event_name,
            "declared_field_nodes": list(self.declared_field_nodes),
            "live_field_nodes": list(self.live_field_nodes),
            "live_state_nodes": list(self.live_state_nodes),
            "passive_source_nodes": list(self.passive_source_nodes),
            "eval_order": list(self.eval_order),
            "must_eager_nodes": list(self.must_eager_nodes),
            "deferrable_nodes": list(self.deferrable_nodes),
        }


@dataclass(frozen=True)
class EventDependencyAnalysis:
    graph_name: str
    node_trigger_event: Dict[int, Optional[str]]
    node_active_deps: Dict[int, Tuple[int, ...]]
    node_passive_deps: Dict[int, Tuple[int, ...]]
    node_transitive_deps: Dict[int, Tuple[int, ...]]
    passive_sources: Tuple[PassiveSourceInfo, ...]
    events: Dict[str, EventDomainPlan]
    output_invalidation_events: Dict[str, Tuple[str, ...]]
    must_eager_on_event: Dict[str, Tuple[int, ...]]
    deferrable_to_read: Tuple[int, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_name": self.graph_name,
            "node_trigger_event": {str(k): v for k, v in self.node_trigger_event.items()},
            "node_active_deps": {str(k): list(v) for k, v in self.node_active_deps.items()},
            "node_passive_deps": {str(k): list(v) for k, v in self.node_passive_deps.items()},
            "node_transitive_deps": {str(k): list(v) for k, v in self.node_transitive_deps.items()},
            "passive_sources": [p.to_dict() for p in self.passive_sources],
            "events": {k: v.to_dict() for k, v in self.events.items()},
            "output_invalidation_events": {k: list(v) for k, v in self.output_invalidation_events.items()},
            "must_eager_on_event": {k: list(v) for k, v in self.must_eager_on_event.items()},
            "deferrable_to_read": list(self.deferrable_to_read),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def to_text(self) -> str:
        lines: List[str] = [f"EventDependencyAnalysis({self.graph_name})"]
        lines.append("  PassiveSources:")
        for p in self.passive_sources:
            lines.append(
                f"    latest n{p.latest_node_id} <- src n{p.source_node_id} (event={p.source_event}, "
                f"consumers={[f'n{c}' for c in p.consumer_node_ids]})"
            )
        lines.append("  EventDomains:")
        for ev_name, dom in self.events.items():
            lines.append(
                f"    event {ev_name}: live_fields={list(dom.live_field_nodes)} "
                f"states={list(dom.live_state_nodes)} passive_srcs={list(dom.passive_source_nodes)} "
                f"must_eager={list(dom.must_eager_nodes)} deferrable={list(dom.deferrable_nodes)}"
            )
        lines.append("  OutputInvalidationEvents:")
        for oname, evs in self.output_invalidation_events.items():
            lines.append(f"    out {oname} invalidated_by={list(evs)}")
        return "\n".join(lines)


def analyze_event_dependencies(ir: IRGraph) -> EventDependencyAnalysis:
    """Perform deterministic logical event dependency analysis on a verified IRGraph."""
    verify_ir(ir)
    nmap = ir.node_map()

    # 1. Live nodes reachable from outputs (active + passive + const)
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

    # 2. Direct active/passive deps and transitive data deps for every node
    node_trigger: Dict[int, Optional[str]] = {}
    node_active_deps: Dict[int, Tuple[int, ...]] = {}
    node_passive_deps: Dict[int, Tuple[int, ...]] = {}
    node_trans_deps: Dict[int, Tuple[int, ...]] = {}
    consumers_of: Dict[int, List[int]] = {n.node_id: [] for n in ir.nodes}

    for n in ir.nodes:
        node_trigger[n.node_id] = n.trigger_event
        node_active_deps[n.node_id] = tuple(
            e.node_id for e in n.inputs if e.role == InputRole.ACTIVE
        )
        node_passive_deps[n.node_id] = tuple(
            e.node_id for e in n.inputs if e.role == InputRole.PASSIVE
        )
        for e in n.inputs:
            if n.node_id in live:
                consumers_of[e.node_id].append(n.node_id)

    trans_cache: Dict[int, Set[int]] = {}

    def get_trans(nid: int) -> Set[int]:
        if nid in trans_cache:
            return trans_cache[nid]
        acc: Set[int] = set()
        for e in nmap[nid].inputs:
            acc.add(e.node_id)
            acc.update(get_trans(e.node_id))
        trans_cache[nid] = acc
        return acc

    for n in ir.nodes:
        node_trans_deps[n.node_id] = tuple(sorted(get_trans(n.node_id)))

    # 3. Passive latest_ref sources (only live ones require source maintenance)
    passive_infos: List[PassiveSourceInfo] = []
    passive_source_ids_by_event: Dict[str, Set[int]] = {ev.name: set() for ev in ir.events}
    for n in ir.nodes:
        if n.op == "latest_ref" and n.node_id in live:
            src_id = n.inputs[0].node_id
            src_ev = n.source_event or ""
            passive_source_ids_by_event[src_ev].add(src_id)
            passive_infos.append(
                PassiveSourceInfo(
                    latest_node_id=n.node_id,
                    source_node_id=src_id,
                    source_event=src_ev,
                    missing_semantics=n.missing_semantics,
                    requires_source_update=bool(n.params_dict().get("requires_source_update", True)),
                    consumer_node_ids=tuple(sorted(consumers_of[n.node_id])),
                )
            )

    # 4. Identify nodes that depend on a passive latest_ref within the current stateless chain
    #    (MUST be evaluated eagerly when the active event arrives to capture the snapshot!)
    uses_passive_snapshot: Dict[int, bool] = {}

    def check_passive_snapshot(nid: int) -> bool:
        if nid in uses_passive_snapshot:
            return uses_passive_snapshot[nid]
        n = nmap[nid]
        if n.op == "latest_ref":
            res = True
        elif n.op in _STATEFUL_OPS or n.op in ("field", "const"):
            # Stateful ops already materialize on event arrival; downstream reads of stateful ops
            # do not re-sample an external latest_ref.
            res = False
        else:
            res = any(
                (e.role == InputRole.PASSIVE) or check_passive_snapshot(e.node_id)
                for e in n.inputs
            )
        uses_passive_snapshot[nid] = res
        return res

    for n in ir.nodes:
        check_passive_snapshot(n.node_id)

    # 5. Compute must_eager_on_event per event domain:
    #    - Stateful ops (rolling stats, EMA)
    #    - Passive source nodes (referenced by live latest_ref)
    #    - Nodes capturing a passive latest_ref snapshot (sample_on, arithmetic over latest_ref)
    #    - All transitive active dependencies within the same event domain needed to compute them
    must_eager_sets: Dict[str, Set[int]] = {ev.name: set() for ev in ir.events}

    def mark_eager_closure(ev_name: str, root_id: int) -> None:
        st = [root_id]
        while st:
            cid = st.pop()
            if cid in must_eager_sets[ev_name]:
                continue
            cn = nmap[cid]
            if cn.trigger_event != ev_name:
                continue
            must_eager_sets[ev_name].add(cid)
            for e in cn.inputs:
                if e.role == InputRole.ACTIVE and nmap[e.node_id].trigger_event == ev_name:
                    st.append(e.node_id)

    for n in ir.nodes:
        if n.node_id not in live or n.trigger_event is None:
            continue
        ev_name = n.trigger_event
        if (
            n.op in _STATEFUL_OPS
            or n.node_id in passive_source_ids_by_event[ev_name]
            or uses_passive_snapshot[n.node_id]
        ):
            mark_eager_closure(ev_name, n.node_id)

    # 6. Per-event topological order, live states, and deferrable candidates
    events_plan: Dict[str, EventDomainPlan] = {}
    all_deferrable: List[int] = []

    for ev in ir.events:
        ev_name = ev.name
        declared_fields = tuple(f.node_id for f in ev.fields)
        live_fields = tuple(f.node_id for f in ev.fields if f.node_id in live)

        # Deterministic topological order of live nodes in this event domain
        ev_live_ids = [n.node_id for n in ir.nodes if n.node_id in live and n.trigger_event == ev_name]
        ev_live_set = set(ev_live_ids)
        visited: Set[int] = set()
        ev_order: List[int] = []

        def dfs_ev(nid: int) -> None:
            if nid in visited:
                return
            visited.add(nid)
            for e in nmap[nid].inputs:
                if e.role == InputRole.ACTIVE and e.node_id in ev_live_set:
                    dfs_ev(e.node_id)
            ev_order.append(nid)

        for nid in ev_live_ids:
            dfs_ev(nid)

        live_states = tuple(nid for nid in ev_order if nmap[nid].op in _STATEFUL_OPS)
        passive_srcs = tuple(nid for nid in ev_order if nid in passive_source_ids_by_event[ev_name])
        must_eager = tuple(nid for nid in ev_order if nid in must_eager_sets[ev_name])
        deferrable = tuple(
            nid for nid in ev_order
            if nid not in must_eager_sets[ev_name] and nmap[nid].op not in ("field", "const")
        )
        all_deferrable.extend(deferrable)

        events_plan[ev_name] = EventDomainPlan(
            event_name=ev_name,
            declared_field_nodes=declared_fields,
            live_field_nodes=live_fields,
            live_state_nodes=live_states,
            passive_source_nodes=passive_srcs,
            eval_order=tuple(ev_order),
            must_eager_nodes=must_eager,
            deferrable_nodes=deferrable,
        )

    # 7. Output true invalidation events: follow ONLY active trigger chain (NEVER cross PASSIVE edges!)
    output_invalidation: Dict[str, Tuple[str, ...]] = {}
    for out in ir.outputs:
        inval_events: Set[str] = set()
        st = [out.node_id]
        seen_o: Set[int] = set()
        while st:
            cid = st.pop()
            if cid in seen_o:
                continue
            seen_o.add(cid)
            cn = nmap[cid]
            if cn.trigger_event is not None:
                inval_events.add(cn.trigger_event)
            for e in cn.inputs:
                if e.role == InputRole.ACTIVE:
                    st.append(e.node_id)
        output_invalidation[out.name] = tuple(sorted(inval_events))

    return EventDependencyAnalysis(
        graph_name=ir.name,
        node_trigger_event=node_trigger,
        node_active_deps=node_active_deps,
        node_passive_deps=node_passive_deps,
        node_transitive_deps=node_trans_deps,
        passive_sources=tuple(passive_infos),
        events=events_plan,
        output_invalidation_events=output_invalidation,
        must_eager_on_event={k: v.must_eager_nodes for k, v in events_plan.items()},
        deferrable_to_read=tuple(sorted(all_deferrable)),
    )
