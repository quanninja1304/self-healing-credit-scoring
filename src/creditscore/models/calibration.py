"""Post-hoc probability calibration (Platt / isotonic) fitted on the validation split."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from creditscore.models.metrics import expected_calibration_error
from sklearn.metrics import brier_score_loss


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class Calibrator:
    method: Literal["none", "platt", "isotonic"]
    model: object | None = None

    def fit(self, p_raw: np.ndarray, y: np.ndarray) -> "Calibrator":
        if self.method == "platt":
            self.model = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p_raw).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p_raw, y)
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        p_raw = np.asarray(p_raw, dtype=float)
        if self.method == "platt":
            return self.model.predict_proba(_logit(p_raw).reshape(-1, 1))[:, 1]  # type: ignore[union-attr]
        if self.method == "isotonic":
            return self.model.predict(p_raw)  # type: ignore[union-attr]
        return p_raw


def select_calibrator(p_fit: np.ndarray, y_fit: np.ndarray, p_eval: np.ndarray, y_eval: np.ndarray) -> tuple[Calibrator, list[dict]]:
    """Fit each method on one half of validation, compare on the other half, refit winner on all.

    Using disjoint halves avoids choosing the method on the data it was fitted on.
    """
    rows = []
    best: tuple[float, str] = (np.inf, "none")
    for m in ("none", "platt", "isotonic"):
        cal = Calibrator(m).fit(p_fit, y_fit)  # type: ignore[arg-type]
        pe = cal.transform(p_eval)
        brier = float(brier_score_loss(y_eval, pe))
        ece = expected_calibration_error(y_eval, pe)
        rows.append({"method": m, "brier": brier, "ece": ece, "oe_ratio": float(y_eval.mean() / pe.mean())})
        if brier < best[0] - 1e-6:
            best = (brier, m)
    p_all = np.concatenate([p_fit, p_eval])
    y_all = np.concatenate([y_fit, y_eval])
    return Calibrator(best[1]).fit(p_all, y_all), rows  # type: ignore[arg-type]
