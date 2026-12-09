"""Interpretable benchmarks: a rule-based delinquency scorecard and a WOE logistic-regression scorecard."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from creditscore.features.woe import WoeTransformer


@dataclass
class RuleBasedScorecard:
    """'Existing policy' benchmark: points from recent and worst delinquency, PD from train bad rates.

    points = 2 * clip(pay_status_1, 0, 4) + clip(max_delay_6m, 0, 4) + min(n_delayed_6m, 3)
    """

    pd_by_points: dict[int, float] = field(default_factory=dict)
    global_rate: float = 0.22

    @staticmethod
    def points(X: pd.DataFrame) -> np.ndarray:
        return (2 * X["pay_status_1"].clip(0, 4) + X["max_delay_6m"].clip(0, 4)
                + X["n_delayed_6m"].clip(0, 3)).astype(int).to_numpy()

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RuleBasedScorecard":
        pts = self.points(X)
        self.global_rate = float(y.mean())
        df = pd.DataFrame({"pts": pts, "y": y.to_numpy()})
        g = df.groupby("pts")["y"].agg(["sum", "count"])
        # Bayesian smoothing toward the global rate for sparse point levels
        self.pd_by_points = {int(k): float((r["sum"] + 20 * self.global_rate) / (r["count"] + 20)) for k, r in g.iterrows()}
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.array([self.pd_by_points.get(int(p), self.global_rate) for p in self.points(X)])


@dataclass
class WoeLogisticScorecard:
    """Classic scorecard: WOE binning -> IV & correlation selection -> L2 logistic regression."""

    max_bins: int = 6
    iv_min: float = 0.02
    corr_max: float = 0.9
    seed: int = 42
    woe: WoeTransformer | None = None
    selected: list[str] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)
    model: LogisticRegression | None = None
    C: float = 1.0
    cv_auc: float = float("nan")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoeLogisticScorecard":
        self.woe = WoeTransformer(self.max_bins).fit(X, y)
        iv = self.woe.iv_table()
        cands = [f for f in iv.index if iv[f] >= self.iv_min]
        self.dropped = {f: f"IV={iv[f]:.4f} < {self.iv_min}" for f in iv.index if iv[f] < self.iv_min}
        W = pd.DataFrame({f: self.woe.binnings[f].transform(X[f]) for f in cands}, index=X.index)
        corr = W.corr().abs()
        keep: list[str] = []
        for f in cands:  # ordered by IV desc; keep the higher-IV member of each correlated pair
            clash = [k for k in keep if corr.loc[f, k] > self.corr_max]
            if clash:
                self.dropped[f] = f"|rho|={corr.loc[f, clash[0]]:.3f} with {clash[0]} (higher IV)"
            else:
                keep.append(f)
        self.selected = keep
        Wk = W[keep]
        cv = StratifiedKFold(5, shuffle=True, random_state=self.seed)
        best = (-1.0, 1.0)
        for C in (0.01, 0.1, 1.0, 10.0):
            lr = LogisticRegression(C=C, max_iter=2000)
            s = cross_val_score(lr, Wk, y, cv=cv, scoring="roc_auc").mean()
            if s > best[0]:
                best = (float(s), C)
        self.cv_auc, self.C = best
        self.model = LogisticRegression(C=self.C, max_iter=2000).fit(Wk, y)
        return self

    def _w(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self.woe is not None
        return pd.DataFrame({f: self.woe.binnings[f].transform(X[f]) for f in self.selected}, index=X.index)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return self.model.predict_proba(self._w(X))[:, 1]

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Exact additive log-odds contributions (coef * WOE) per feature."""
        assert self.model is not None
        return self._w(X) * self.model.coef_[0]

    def coefficient_table(self) -> list[dict]:
        assert self.model is not None and self.woe is not None
        return [{"feature": f, "coef": float(c), "iv": float(self.woe.binnings[f].iv)}
                for f, c in zip(self.selected, self.model.coef_[0])]
