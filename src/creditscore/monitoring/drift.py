"""Population / characteristic stability (PSI / CSI) and calibration A/E monitoring.

PSI = sum((a_i - e_i) * ln(a_i / e_i)) over bins fixed on the expected (reference) distribution.
Interpretation (overview.md §8.3): < 0.10 stable, 0.10–0.25 early warning, > 0.25 significant drift.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from creditscore import config


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    uniq = np.unique(expected)
    if len(uniq) <= bins:
        edges = (uniq[:-1] + uniq[1:]) / 2
    else:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))
    e = np.bincount(np.searchsorted(edges, expected), minlength=len(edges) + 1) / len(expected)
    a = np.bincount(np.searchsorted(edges, actual), minlength=len(edges) + 1) / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_status(value: float) -> str:
    t = config.monitoring()["psi"]
    if np.isnan(value):
        return "unknown"
    if value < t["stable_max"]:
        return "stable"
    return "warning" if value <= t["warning_max"] else "drift"


def csi_table(ref: pd.DataFrame, cur: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    rows = []
    for c in columns:
        if c in ref and c in cur:
            v = psi(ref[c].to_numpy(), pd.to_numeric(cur[c], errors="coerce").to_numpy())
            rows.append({"feature": c, "csi": round(v, 4), "status": psi_status(v),
                         "ref_mean": float(ref[c].mean()), "cur_mean": float(pd.to_numeric(cur[c], errors="coerce").mean())})
    return sorted(rows, key=lambda r: -r["csi"] if not np.isnan(r["csi"]) else 0)


def ae_ratio(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(y) / max(np.mean(p), 1e-12))
