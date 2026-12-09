"""Data stress tests (overview.md §8.2): shock canonical inputs, re-score, compare PD / approval / EL.

Scenarios include a correlated shock (payments down, balances up, delinquency up together), because
single-variable shocks understate joint downturn risk.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from creditscore.data.contract import MONTHS

PAY = [f"pay_amt_{m}" for m in MONTHS]
BILL = [f"bill_amt_{m}" for m in MONTHS]
STATUS = [f"pay_status_{m}" for m in MONTHS]


def _payments_down(df: pd.DataFrame, f: float = 0.8) -> pd.DataFrame:
    d = df.copy(); d[PAY] = d[PAY] * f; return d


def _balances_up(df: pd.DataFrame, f: float = 1.3) -> pd.DataFrame:
    d = df.copy(); d[BILL] = d[BILL] * f; return d


def _delinquency_up(df: pd.DataFrame, k: int = 1) -> pd.DataFrame:
    d = df.copy()
    recent = STATUS[:3]
    d[recent] = np.where(d[recent] >= 0, np.minimum(d[recent] + k, 8), d[recent])
    return d


SCENARIOS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "payments_-20pct": _payments_down,
    "balances_+30pct": _balances_up,
    "delinquency_+1_recent_3m": _delinquency_up,
    "correlated_downturn": lambda df: _delinquency_up(_balances_up(_payments_down(df, 0.8), 1.2), 1),
}


def run_stress(accounts: pd.DataFrame, predict_pd: Callable[[pd.DataFrame], np.ndarray], approve_max_pd: float,
               lgd: float = 0.75) -> list[dict[str, Any]]:
    base = predict_pd(accounts)
    ead = accounts["credit_limit"].to_numpy(dtype=float)
    rows = [{"scenario": "baseline", "mean_pd": float(base.mean()), "approval_rate": float((base <= approve_max_pd).mean()),
             "expected_loss_ntd": float((base * lgd * ead).sum())}]
    for name, fn in SCENARIOS.items():
        p = predict_pd(fn(accounts))
        rows.append({"scenario": name, "mean_pd": float(p.mean()),
                     "approval_rate": float((p <= approve_max_pd).mean()),
                     "expected_loss_ntd": float((p * lgd * ead).sum()),
                     "mean_pd_change": float(p.mean() - base.mean()),
                     "share_accounts_pd_up": float((p > base + 1e-9).mean())})
    return rows
