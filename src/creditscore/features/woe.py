"""Weight-of-Evidence binning and Information Value (scorecard methodology, Siddiqi 2006).

WOE_i = ln(%good_i / %bad_i) with additive smoothing; IV = sum((%good_i - %bad_i) * WOE_i).
Bins are fitted on the training split only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class WoeBinning:
    feature: str
    edges: list[float]                      # interior cut points; bins = (-inf, e1], (e1, e2], ..., (ek, inf)
    woe: list[float]
    counts: list[int]
    bad_rates: list[float]
    iv: float

    def bin_index(self, x: pd.Series) -> np.ndarray:
        return np.searchsorted(np.asarray(self.edges), x.to_numpy(dtype=float), side="left")

    def transform(self, x: pd.Series) -> np.ndarray:
        return np.asarray(self.woe)[self.bin_index(x)]

    def table(self) -> pd.DataFrame:
        labels = []
        bounds = [-np.inf, *self.edges, np.inf]
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            labels.append(f"({lo:.4g}, {hi:.4g}]")
        return pd.DataFrame({"bin": labels, "count": self.counts, "bad_rate": self.bad_rates, "woe": self.woe})


def _woe_iv(bins: np.ndarray, y: np.ndarray, n_bins: int, eps: float = 0.5):
    goods = np.bincount(bins[y == 0], minlength=n_bins).astype(float) + eps
    bads = np.bincount(bins[y == 1], minlength=n_bins).astype(float) + eps
    pg, pb = goods / goods.sum(), bads / bads.sum()
    woe = np.log(pg / pb)
    iv = float(((pg - pb) * woe).sum())
    counts = np.bincount(bins, minlength=n_bins)
    bad_rate = (bads - eps) / np.maximum(counts, 1)
    return woe, iv, counts, bad_rate


def fit_woe(x: pd.Series, y: pd.Series, max_bins: int = 6, min_bin_frac: float = 0.05) -> WoeBinning:
    xv = x.to_numpy(dtype=float)
    yv = y.to_numpy(dtype=int)
    uniq = np.unique(xv)
    if len(uniq) <= max_bins:
        edges = list(uniq[:-1])
    else:
        qs = np.quantile(xv, np.linspace(0, 1, max_bins + 1)[1:-1])
        edges = sorted(set(np.round(qs, 10)))
    # merge bins smaller than min_bin_frac
    while True:
        bins = np.searchsorted(np.asarray(edges), xv, side="left")
        counts = np.bincount(bins, minlength=len(edges) + 1)
        small = np.flatnonzero(counts < min_bin_frac * len(xv))
        if len(small) == 0 or not edges:
            break
        i = int(small[0])
        edges.pop(min(i, len(edges) - 1))
    bins = np.searchsorted(np.asarray(edges), xv, side="left")
    woe, iv, counts, bad_rate = _woe_iv(bins, yv, len(edges) + 1)
    return WoeBinning(feature=str(x.name), edges=[float(e) for e in edges], woe=woe.tolist(),
                      counts=counts.tolist(), bad_rates=bad_rate.tolist(), iv=iv)


@dataclass
class WoeTransformer:
    max_bins: int = 6
    binnings: dict[str, WoeBinning] = field(default_factory=dict)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoeTransformer":
        self.binnings = {c: fit_woe(X[c].rename(c), y, self.max_bins) for c in X.columns}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({c: b.transform(X[c]) for c, b in self.binnings.items()}, index=X.index)

    def iv_table(self) -> pd.Series:
        return pd.Series({c: b.iv for c, b in self.binnings.items()}).sort_values(ascending=False)


def iv_strength(iv: float) -> str:
    if iv < 0.02:
        return "useless"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    return "strong"
