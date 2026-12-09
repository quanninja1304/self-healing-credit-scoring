"""Point-in-time feature engineering over the 6-month observation window.

All features use only statement months t-0..t-5 (Apr–Sep 2005), i.e. information available at the
decision date. Row-wise transforms are stateless; the only fitted state (winsorisation bounds) is
learned on the training split and persisted, so serving applies identical logic (no train/serve skew).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from creditscore.data.contract import MONTHS

PROTECTED = ["sex", "marriage", "age"]

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "credit_limit_log": "log(1 + current credit limit)",
    "education": "Education code (1 grad, 2 univ, 3 high school, 4 other)",
    "edu_code_undocumented": "Source education code was undocumented (0/5/6)",
    "has_credit_balance": "Any negative bill in 6m (credit balance)",
    **{f"pay_status_{m}": f"Repayment status month t-{m - 1}" for m in MONTHS},
    "max_delay_6m": "Worst repayment delay (months) over 6m",
    "max_delay_3m": "Worst repayment delay over last 3m",
    "n_delayed_6m": "Number of months with delay >= 1 in 6m",
    "n_delayed_3m": "Number of months with delay >= 1 in last 3m",
    "months_since_delay": "Months since most recent delay (7 = never delayed in window)",
    "delay_trend": "pay_status_1 minus mean(pay_status_4..6) (worsening > 0)",
    "n_paid_duly_6m": "Months with status -1 (paid duly)",
    "n_no_consumption_6m": "Months with status -2",
    **{f"utilization_{m}": f"bill_amt_{m} / credit_limit (winsorised)" for m in MONTHS},
    "util_mean_6m": "Mean utilisation over 6m",
    "util_max_6m": "Max utilisation over 6m",
    "util_trend": "utilization_1 minus mean(utilization_4..6)",
    "pay_ratio_mean_5m": "Mean of pay_amt_m / bill_amt_(m+1), m=1..5 (fully paid = 1; capped)",
    "pay_ratio_min_5m": "Minimum monthly payment ratio",
    "pay_ratio_1": "Latest payment / previous bill",
    "n_zero_payment_5m": "Months with zero payment while a positive bill was due",
    "pay_amt_mean_log": "log(1 + mean payment amount 6m)",
    "bill_amt_1_slog": "Signed log of latest bill",
    "bill_growth": "(bill_amt_1 - bill_amt_6) / credit_limit (winsorised)",
    "bill_cv": "Coefficient of variation of bill amounts (winsorised)",
}

FEATURES: list[str] = list(FEATURE_DESCRIPTIONS)
MONOTONE_INCREASING = ["max_delay_6m", "max_delay_3m", "n_delayed_6m", "n_delayed_3m", "pay_status_1"]
WINSORISED = [f"utilization_{m}" for m in MONTHS] + ["util_mean_6m", "util_max_6m", "util_trend",
                                                       "bill_growth", "bill_cv"]


def _slog(x: pd.Series) -> pd.Series:
    return np.sign(x) * np.log1p(np.abs(x))


def raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless feature construction from canonical (cleaned) account columns."""
    out = pd.DataFrame(index=df.index)
    lim = df["credit_limit"].astype(float).clip(lower=1.0)
    out["credit_limit_log"] = np.log1p(lim)
    out["education"] = df["education"].astype(int)
    out["edu_code_undocumented"] = df.get("edu_code_undocumented", pd.Series(0, index=df.index)).astype(int)
    bills = df[[f"bill_amt_{m}" for m in MONTHS]].astype(float)
    pays = df[[f"pay_amt_{m}" for m in MONTHS]].astype(float)
    status = df[[f"pay_status_{m}" for m in MONTHS]].astype(int)
    out["has_credit_balance"] = (bills < 0).any(axis=1).astype(int)
    for m in MONTHS:
        out[f"pay_status_{m}"] = status[f"pay_status_{m}"]
    delayed = status.clip(lower=0)
    out["max_delay_6m"] = delayed.max(axis=1)
    out["max_delay_3m"] = delayed.iloc[:, :3].max(axis=1)
    out["n_delayed_6m"] = (status >= 1).sum(axis=1)
    out["n_delayed_3m"] = (status.iloc[:, :3] >= 1).sum(axis=1)
    first_delay = (status >= 1).to_numpy().argmax(axis=1)
    any_delay = (status >= 1).any(axis=1).to_numpy()
    out["months_since_delay"] = np.where(any_delay, first_delay, 7)
    out["delay_trend"] = status["pay_status_1"] - status[[f"pay_status_{m}" for m in (4, 5, 6)]].mean(axis=1)
    out["n_paid_duly_6m"] = (status == -1).sum(axis=1)
    out["n_no_consumption_6m"] = (status == -2).sum(axis=1)
    util = bills.div(lim, axis=0)
    util.columns = [f"utilization_{m}" for m in MONTHS]
    for c in util.columns:
        out[c] = util[c]
    out["util_mean_6m"] = util.mean(axis=1)
    out["util_max_6m"] = util.max(axis=1)
    out["util_trend"] = util["utilization_1"] - util[[f"utilization_{m}" for m in (4, 5, 6)]].mean(axis=1)
    ratios = []
    zero_pay = []
    for m in range(1, 6):
        prev_bill = bills[f"bill_amt_{m + 1}"]
        paid = pays[f"pay_amt_{m}"]
        r = np.where(prev_bill > 0, paid / prev_bill.where(prev_bill > 0, 1.0), 1.0)
        ratios.append(np.clip(r, 0.0, 5.0))
        zero_pay.append(((paid == 0) & (prev_bill > 0)).to_numpy())
    ratios_arr = np.vstack(ratios).T
    out["pay_ratio_mean_5m"] = ratios_arr.mean(axis=1)
    out["pay_ratio_min_5m"] = ratios_arr.min(axis=1)
    out["pay_ratio_1"] = ratios_arr[:, 0]
    out["n_zero_payment_5m"] = np.vstack(zero_pay).T.sum(axis=1)
    out["pay_amt_mean_log"] = np.log1p(pays.mean(axis=1).clip(lower=0))
    out["bill_amt_1_slog"] = _slog(bills["bill_amt_1"])
    out["bill_growth"] = (bills["bill_amt_1"] - bills["bill_amt_6"]) / lim
    out["bill_cv"] = bills.std(axis=1) / (bills.abs().mean(axis=1) + 1.0)
    return out[FEATURES]


@dataclass
class FeatureBuilder:
    """Fits winsorisation bounds on train; transforms any frame consistently."""

    quantiles: tuple[float, float] = (0.01, 0.99)
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        feats = raw_features(df)
        lo, hi = self.quantiles
        self.bounds = {c: (float(feats[c].quantile(lo)), float(feats[c].quantile(hi))) for c in WINSORISED}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.bounds:
            raise RuntimeError("FeatureBuilder must be fitted before transform")
        feats = raw_features(df)
        for c, (lo, hi) in self.bounds.items():
            feats[c] = feats[c].clip(lo, hi)
        return feats

    def save(self, p: Path) -> None:
        p.write_text(json.dumps({"quantiles": self.quantiles, "bounds": self.bounds}, indent=2))

    @classmethod
    def load(cls, p: Path) -> "FeatureBuilder":
        d = json.loads(p.read_text())
        return cls(quantiles=tuple(d["quantiles"]), bounds={k: tuple(v) for k, v in d["bounds"].items()})
