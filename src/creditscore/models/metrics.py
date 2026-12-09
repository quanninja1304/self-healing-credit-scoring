"""Credit-risk evaluation metrics: discrimination, calibration, classification, rank-ordering."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)


def ks_statistic(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    ece = 0.0
    for b in bins:
        if len(b):
            ece += len(b) / len(p) * abs(y[b].mean() - p[b].mean())
    return float(ece)


def calibration_curve_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    order = np.argsort(p)
    rows = []
    for i, b in enumerate(np.array_split(order, n_bins)):
        if not len(b):
            continue
        rows.append({"bin": i + 1, "n": int(len(b)), "mean_pd": float(p[b].mean()),
                     "observed_rate": float(y[b].mean())})
    return rows


def decile_table(y: np.ndarray, p: np.ndarray) -> list[dict[str, float]]:
    """Decile 1 = highest risk. Bad rate should decrease monotonically across deciles."""
    df = pd.DataFrame({"y": y, "p": p})
    df["decile"] = pd.qcut(df["p"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    g = df.groupby("decile", observed=True).agg(n=("y", "size"), bads=("y", "sum"), mean_pd=("p", "mean"))
    g["bad_rate"] = g["bads"] / g["n"]
    g["cum_bad_capture"] = g["bads"].cumsum() / g["bads"].sum()
    return [{"decile": int(k), **{c: float(v) for c, v in r.items()}} for k, r in g.iterrows()]


def is_monotone_decreasing(values: list[float], tol: float = 0.0) -> bool:
    return all(a + tol >= b for a, b in zip(values[:-1], values[1:]))


def threshold_metrics(y: np.ndarray, p: np.ndarray, t: float) -> dict[str, Any]:
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(t), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "flag_rate": float(pred.mean())}


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    auc = float(roc_auc_score(y, p))
    dec = decile_table(y, p)
    return {
        "n": int(len(y)), "bad_rate": float(y.mean()),
        "roc_auc": auc, "gini": 2 * auc - 1, "pr_auc": float(average_precision_score(y, p)),
        "ks": ks_statistic(y, p), "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p), "oe_ratio": float(y.mean() / max(p.mean(), 1e-12)),
        "mean_pd": float(p.mean()),
        **{f"at_threshold": threshold_metrics(y, p, threshold)},
        "deciles": dec, "decile_monotone": is_monotone_decreasing([d["bad_rate"] for d in dec]),
        "calibration_curve": calibration_curve_table(y, p),
    }


def bootstrap_auc_ci(y: np.ndarray, p: np.ndarray, n: int = 500, seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return float(np.quantile(aucs, alpha / 2)), float(np.quantile(aucs, 1 - alpha / 2))


def paired_bootstrap_auc_diff(y, p_a, p_b, n: int = 500, seed: int = 42) -> dict[str, float]:
    """AUC(a) - AUC(b) with 95% CI on the same resamples."""
    rng = np.random.default_rng(seed)
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    d = np.asarray(diffs)
    return {"diff": float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)), "ci_low": float(np.quantile(d, 0.025)),
            "ci_high": float(np.quantile(d, 0.975)), "p_le_0": float((d <= 0).mean())}


def cost_optimal_threshold(y: np.ndarray, p: np.ndarray, cost_fn: float, cost_fp: float) -> float:
    """Threshold minimising cost_fn * FN + cost_fp * FP (FN = approving a bad)."""
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))
    best_t, best_c = 0.5, np.inf
    for t in grid:
        pred = p >= t
        c = cost_fn * np.sum(~pred & (y == 1)) + cost_fp * np.sum(pred & (y == 0))
        if c < best_c:
            best_t, best_c = float(t), c
    return best_t


def f1_optimal_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))
    return float(max(grid, key=lambda t: f1_score(y, (p >= t).astype(int), zero_division=0)))
