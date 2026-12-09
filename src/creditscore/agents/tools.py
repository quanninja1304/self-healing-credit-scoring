"""Tool registry with per-agent allowlists and call tracing.

Every agent declares the tools it may use. Calls outside that list raise ``ToolPermissionError``.
Tools are read-only unless explicitly marked otherwise, and write tools exist only in the guarded
executor (agents/executor.py), never in an agent's own allowlist.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable


class ToolPermissionError(PermissionError):
    pass


@dataclass
class Tool:
    name: str
    fn: Callable[..., Any]
    description: str
    read_only: bool = True


@dataclass
class ToolCall:
    agent: str
    tool: str
    args: dict[str, Any]
    ok: bool
    latency_ms: float
    result_digest: str
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, name: str, description: str, read_only: bool = True):
        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            self._tools[name] = Tool(name, fn, description, read_only)
            return fn
        return deco

    def add(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> list[dict[str, Any]]:
        return [{"name": t.name, "description": t.description, "read_only": t.read_only} for t in self._tools.values()]

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ToolPermissionError(f"unknown tool {name}")
        return self._tools[name]


@dataclass
class ScopedTools:
    """The view of the registry an individual agent receives."""

    registry: ToolRegistry
    agent: str
    allowed: frozenset[str]
    calls: list[ToolCall] = field(default_factory=list)

    def call(self, tool: str, /, **args: Any) -> Any:   # positional-only: tools may take a `name` arg
        if tool not in self.allowed:
            self.calls.append(ToolCall(self.agent, tool, _safe_args(args), False, 0.0, "", "permission denied"))
            raise ToolPermissionError(f"agent '{self.agent}' may not call tool '{tool}'")
        t = self.registry.get(tool)
        if not t.read_only:
            raise ToolPermissionError(f"tool '{tool}' is not read-only; use the guarded executor")
        t0 = time.perf_counter()
        try:
            out = t.fn(**args)
        except Exception as exc:
            self.calls.append(ToolCall(self.agent, tool, _safe_args(args), False, _ms(t0), "", repr(exc)[:300]))
            raise
        digest = hashlib.sha256(json.dumps(out, default=str, sort_keys=True).encode()).hexdigest()[:16]
        self.calls.append(ToolCall(self.agent, tool, _safe_args(args), True, _ms(t0), digest))
        return out


def _safe_args(args: dict[str, Any]) -> dict[str, Any]:
    return {k: (v if isinstance(v, (int, float, str, bool)) or v is None else f"<{type(v).__name__}>")
            for k, v in args.items()}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 3)
