"""Minimal explicit state-graph engine (paper §4.2: "the control plane ... is a small state graph").

Features: named nodes over a shared dict state, static and conditional edges, per-node trace with
timing and routing decisions, an error-handler node, pause/resume (human approval gates), and a step
limit that guards against routing loops.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

END = "__end__"
NodeFn = Callable[[dict[str, Any]], dict[str, Any] | None]
Router = Callable[[dict[str, Any]], str]


class GraphError(RuntimeError):
    pass


@dataclass
class StateGraph:
    name: str
    nodes: dict[str, NodeFn] = field(default_factory=dict)
    edges: dict[str, str] = field(default_factory=dict)
    conditionals: dict[str, tuple[Router, dict[str, str]]] = field(default_factory=dict)
    entry: str | None = None
    error_node: str | None = None

    def add_node(self, name: str, fn: NodeFn) -> "StateGraph":
        if name in self.nodes:
            raise GraphError(f"duplicate node {name}")
        self.nodes[name] = fn
        return self

    def add_edge(self, src: str, dst: str) -> "StateGraph":
        self.edges[src] = dst
        return self

    def add_conditional(self, src: str, router: Router, mapping: dict[str, str]) -> "StateGraph":
        self.conditionals[src] = (router, mapping)
        return self

    def validate(self) -> None:
        if self.entry not in self.nodes:
            raise GraphError("entry node missing")
        for s, d in self.edges.items():
            if s not in self.nodes or (d != END and d not in self.nodes):
                raise GraphError(f"bad edge {s}->{d}")
        for s, (_, m) in self.conditionals.items():
            for d in m.values():
                if d != END and d not in self.nodes:
                    raise GraphError(f"bad conditional target {s}->{d}")

    def _next(self, node: str, state: dict[str, Any]) -> tuple[str, str | None]:
        if node in self.conditionals:
            router, mapping = self.conditionals[node]
            key = router(state)
            if key not in mapping:
                raise GraphError(f"router at {node} returned unknown key {key!r}")
            return mapping[key], key
        return self.edges.get(node, END), None

    def run(self, state: dict[str, Any], start: str | None = None, max_steps: int = 64) -> dict[str, Any]:
        self.validate()
        trace: list[dict[str, Any]] = state.setdefault("_trace", [])
        state["_paused_at"] = None
        node = start or self.entry
        steps = 0
        while node != END:
            steps += 1
            if steps > max_steps:
                raise GraphError(f"{self.name}: step limit exceeded (possible routing loop)")
            t0 = time.perf_counter()
            entry: dict[str, Any] = {"graph": self.name, "node": node, "ok": True}
            try:
                upd = self.nodes[node](state) or {}
                state.update(upd)
            except Exception as exc:
                entry.update(ok=False, error=repr(exc)[:500])
                entry["duration_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                trace.append(entry)
                if self.error_node and node != self.error_node:
                    state["_error"] = {"node": node, "error": repr(exc), "traceback": traceback.format_exc()[-2000:]}
                    node = self.error_node
                    continue
                raise
            entry["duration_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            if state.get("_pause"):
                state["_pause"] = False
                state["_paused_at"] = node
                entry["paused"] = True
                trace.append(entry)
                break
            nxt, route = self._next(node, state)
            if route is not None:
                entry["route"] = route
            entry["next"] = nxt
            trace.append(entry)
            node = nxt
        return state
