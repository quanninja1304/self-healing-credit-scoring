"""SHAP explanations and adverse-action reason codes."""
from __future__ import annotations

from typing import Any

import warnings

import numpy as np
import pandas as pd
import shap

REASON_TEXT: dict[str, str] = {
    "pay_status_1": "Current repayment status is delayed",
    "pay_status_2": "Repayment delay one month ago",
    "pay_status_3": "Repayment delay two months ago",
    "pay_status_4": "Repayment delay three months ago",
    "pay_status_5": "Repayment delay four months ago",
    "pay_status_6": "Repayment delay five months ago",
    "max_delay_6m": "Severity of worst repayment delay in last 6 months",
    "max_delay_3m": "Severity of worst repayment delay in last 3 months",
    "n_delayed_6m": "Number of delayed payments in last 6 months",
    "n_delayed_3m": "Number of delayed payments in last 3 months",
    "months_since_delay": "Recency of the latest repayment delay",
    "delay_trend": "Repayment behaviour is deteriorating",
    "n_paid_duly_6m": "Few months paid in full and on time",
    "n_no_consumption_6m": "Pattern of inactive months",
    "pay_ratio_mean_5m": "Low share of statement balances repaid",
    "pay_ratio_min_5m": "At least one month with very low repayment relative to the bill",
    "pay_ratio_1": "Low repayment of the latest statement",
    "n_zero_payment_5m": "Months with no payment while a balance was due",
    "pay_amt_mean_log": "Low average payment amounts",
    "credit_limit_log": "Low current credit limit",
    "util_mean_6m": "High average credit utilisation",
    "util_max_6m": "High peak credit utilisation",
    "util_trend": "Credit utilisation is increasing",
    "bill_growth": "Statement balance is growing relative to the limit",
    "bill_cv": "Volatile statement balances",
    "bill_amt_1_slog": "Level of the latest statement balance",
    "education": "Education category",
    "edu_code_undocumented": "Education code was not documented",
    "has_credit_balance": "Credit balance pattern",
    **{f"utilization_{m}": f"High credit utilisation (month t-{m - 1})" for m in range(1, 7)},
}


class ScorecardExplainer:
    """Exact additive explanation for the WOE logistic scorecard: coef * WOE minus the train mean."""

    def __init__(self, scorecard: Any, train_mean_contrib: dict[str, float]):
        self.sc = scorecard
        self.mean = train_mean_contrib
        self.expected_value = float(scorecard.model.intercept_[0] + sum(train_mean_contrib.values()))

    def explain_row(self, x: pd.DataFrame, top_k: int = 4) -> dict[str, Any]:
        c = self.sc.contributions(x).iloc[0]
        contribs = sorted(({"feature": f, "value": float(x.iloc[0][f]), "shap": float(c[f] - self.mean[f])}
                           for f in self.sc.selected), key=lambda d: -abs(d["shap"]))
        adverse = [d for d in contribs if d["shap"] > 0][:top_k]
        mitigating = [d for d in contribs if d["shap"] < 0][:top_k]
        for d in adverse + mitigating:
            d["reason"] = REASON_TEXT.get(d["feature"], d["feature"])
        return {"base_log_odds": self.expected_value,
                "log_odds": float(self.expected_value + sum(d["shap"] for d in contribs)),
                "top_risk_drivers": adverse, "top_mitigating": mitigating, "space": "scorecard log-odds"}


class ShapExplainer:
    """TreeSHAP on the raw (uncalibrated) booster: contributions are in log-odds space.

    Calibration is a monotone map, so the sign and ranking of contributions carry over to the PD.
    """

    def __init__(self, model: Any, background: pd.DataFrame | None = None):
        self.explainer = shap.TreeExplainer(model)
        ev = self.explainer.expected_value
        self.expected_value = float(ev[-1] if np.ndim(ev) else ev)

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            sv = self.explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[-1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, -1]
        return sv

    def global_importance(self, X: pd.DataFrame) -> list[dict[str, float]]:
        sv = self.shap_values(X)
        imp = np.abs(sv).mean(axis=0)
        order = np.argsort(-imp)
        return [{"feature": X.columns[i], "mean_abs_shap": float(imp[i])} for i in order]

    def explain_row(self, x: pd.DataFrame, top_k: int = 4) -> dict[str, Any]:
        sv = self.shap_values(x)[0]
        contribs = sorted(
            ({"feature": f, "value": float(x.iloc[0][f]), "shap": float(s)} for f, s in zip(x.columns, sv)),
            key=lambda d: -abs(d["shap"]))
        adverse = [c for c in contribs if c["shap"] > 0][:top_k]
        mitigating = [c for c in contribs if c["shap"] < 0][:top_k]
        for c in adverse + mitigating:
            c["reason"] = REASON_TEXT.get(c["feature"], c["feature"])
        return {"base_log_odds": self.expected_value, "log_odds": float(self.expected_value + sv.sum()),
                "top_risk_drivers": adverse, "top_mitigating": mitigating,
                "all": contribs, "space": "log-odds of uncalibrated model"}
