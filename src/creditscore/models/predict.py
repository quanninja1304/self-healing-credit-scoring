"""Inference service: canonical account record -> features -> calibrated PD, score, SHAP, OOD flags.

This layer is purely deterministic. Agents read its output through tools; they cannot write to it.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from creditscore import config
from creditscore.models.explain import ScorecardExplainer, ShapExplainer
from creditscore.models.registry import load_bundle


class ScoreResult(BaseModel):
    model_config = ConfigDict(frozen=True)  # immutable: downstream code (incl. agents) cannot alter PD

    model_version: str
    pd: float = Field(ge=0, le=1, description="Calibrated 1-month probability of default")
    raw_score: float
    score_points: int
    features: dict[str, float]
    explanation: dict[str, Any]
    ood_flags: list[dict[str, Any]]
    latency_ms: float


def raw_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    p = np.asarray(model.predict_proba(X))
    return p[:, 1] if p.ndim == 2 else p


def score_points(pd_: float) -> int:
    s = config.settings()["scoring"]
    factor = s["pdo"] / math.log(2)
    offset = s["base_score"] - factor * math.log(s["base_odds"])
    p = min(max(pd_, 1e-6), 1 - 1e-6)
    return int(round(offset + factor * math.log((1 - p) / p)))


class ScoringService:
    def __init__(self, version: str | None = None):
        b = load_bundle(version)
        self.bundle = b
        self.version: str = b["version"]
        self.builder = b["feature_builder"]
        self.model = b["model"]
        self.calibrator = b["calibrator"]
        self.features: list[str] = b["features"]
        self.ood_stats: dict[str, dict[str, float]] = b["ood_stats"]
        if b["algorithm"] in ("lightgbm", "xgboost"):
            self.explainer: Any = ShapExplainer(self.model)
        else:
            self.explainer = ScorecardExplainer(self.model, b["train_mean_contrib"])

    def featurize(self, accounts: pd.DataFrame) -> pd.DataFrame:
        return self.builder.transform(accounts)[self.features]

    def predict_pd(self, accounts: pd.DataFrame) -> np.ndarray:
        X = self.featurize(accounts)
        return self.calibrator.transform(raw_proba(self.model, X))

    def _ood(self, x: pd.Series) -> list[dict[str, Any]]:
        z_lim = config.monitoring()["data_quality"]["ood_feature_z"]
        flags = []
        for f, st in self.ood_stats.items():
            mad = st["mad"] or 1e-9
            z = abs(float(x[f]) - st["median"]) / (1.4826 * mad)
            outside = float(x[f]) < st["min"] or float(x[f]) > st["max"]
            if outside or (st["mad"] > 0 and z > z_lim):
                flags.append({"feature": f, "value": float(x[f]), "train_min": st["min"], "train_max": st["max"],
                              "robust_z": round(z, 2)})
        return flags

    def score(self, record: dict[str, Any]) -> ScoreResult:
        t0 = time.perf_counter()
        acc = pd.DataFrame([record])
        X = self.featurize(acc)
        raw = float(raw_proba(self.model, X)[0])
        pd_ = float(self.calibrator.transform(np.array([raw]))[0])
        expl = self.explainer.explain_row(X) if self.explainer else {}
        expl.pop("all", None)
        return ScoreResult(model_version=self.version, pd=pd_, raw_score=raw, score_points=score_points(pd_),
                           features={k: float(v) for k, v in X.iloc[0].items()}, explanation=expl,
                           ood_flags=self._ood(X.iloc[0]), latency_ms=round((time.perf_counter() - t0) * 1000, 2))
