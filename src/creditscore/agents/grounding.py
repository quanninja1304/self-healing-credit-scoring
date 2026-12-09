"""Evidence-grounding verifier: every number an agent writes must be traceable to the evidence.

A claim is a numeric token in any string field of the agent output. It is grounded when it matches,
within tolerance, a numeric value in the evidence (or that value expressed as a percentage, rounded to
0-4 decimals). Small integers (0-12) are ignored because they mostly occur as ordinal language
("3 months", "top 4"). This is a conservative proxy for hallucination, not proof of correctness.
"""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

_NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?%?")   # incl. scientific notation


def _numbers_in_evidence(obj: Any, out: list[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers_in_evidence(v, out)
    elif isinstance(obj, (list, tuple)):
        out.append(float(len(obj)))          # "13 columns", "14 checks": counts of evidence items are grounded
        for v in obj:
            _numbers_in_evidence(v, out)
    elif isinstance(obj, str):
        for tok in _NUM.findall(obj):
            try:
                out.append(float(tok.rstrip("%").replace(",", "")))
            except ValueError:
                pass


def _strings(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _strings(v, out)


def _match(x: float, candidates: list[float]) -> bool:
    for c in candidates:
        for v in (c, c * 100):
            if abs(x - v) <= max(abs(v) * 0.01, 0.0051):
                return True
            for nd in range(0, 5):
                if round(v, nd) == x:
                    return True
    return False


def check_grounding(output: BaseModel | dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
    data = output.model_dump() if isinstance(output, BaseModel) else output
    texts: list[str] = []
    _strings(data, texts)
    ev: list[float] = []
    _numbers_in_evidence(evidence, ev)
    claims, unmatched = 0, []
    for t in texts:
        for tok in _NUM.findall(t):
            try:
                x = float(tok.rstrip("%").replace(",", ""))
            except ValueError:
                continue
            if x.is_integer() and 0 <= x <= 12 and not tok.endswith("%"):
                continue
            claims += 1
            if not _match(x, ev):
                unmatched.append(tok)
    return {"numeric_claims": claims, "unmatched": unmatched, "grounded": not unmatched,
            "hallucination_rate": (len(unmatched) / claims) if claims else 0.0}
