"""Fault injection for scoring batches: realistic upstream failure modes from paper §2.1 adapted to a
credit-card behaviour feed. Each returns a corrupted COPY plus ground-truth metadata for evaluation.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from creditscore.data.contract import MONTHS, SOURCE_RENAME

MONETARY = ["credit_limit", *[f"bill_amt_{m}" for m in MONTHS], *[f"pay_amt_{m}" for m in MONTHS]]
Fault = Callable[[pd.DataFrame, np.random.Generator], tuple[pd.DataFrame, dict[str, Any]]]


def schema_rename(df, rng):
    """Upstream export reverted to source system names for some columns."""
    inv = {v: k for k, v in SOURCE_RENAME.items()}
    cols = ["credit_limit", "pay_status_1", "bill_amt_1"]
    return df.rename(columns={c: inv[c] for c in cols}), {"category": "schema_change", "columns": cols,
                                                          "expected_actions": ["apply_column_mapping"]}


def unit_change(df, rng):
    """Monetary fields now reported in thousands of NT$."""
    d = df.copy()
    d[MONETARY] = (d[MONETARY] / 1000).round(3)
    return d, {"category": "upstream_unit_change", "columns": MONETARY, "expected_actions": ["rescale_amount_columns"]}


def type_corruption(df, rng):
    """Amounts serialised as strings with thousands separators for part of the batch."""
    d = df.copy()
    d["bill_amt_1"] = d["bill_amt_1"].astype(object)
    idx = rng.choice(len(d), size=int(0.3 * len(d)), replace=False)
    d.iloc[idx, d.columns.get_loc("bill_amt_1")] = [f"{v:,.0f}" for v in df["bill_amt_1"].iloc[idx]]
    return d, {"category": "type_corruption", "columns": ["bill_amt_1"], "expected_actions": ["coerce_types"]}


def null_spike(df, rng):
    d = df.copy()
    idx = rng.choice(len(d), size=int(0.15 * len(d)), replace=False)
    d.loc[d.index[idx], "pay_amt_2"] = np.nan
    return d, {"category": "data_quality", "columns": ["pay_amt_2"], "expected_actions": ["block_batch"]}


def unknown_category(df, rng):
    d = df.copy()
    idx = rng.choice(len(d), size=int(0.03 * len(d)), replace=False)
    d.loc[d.index[idx], "education"] = 9
    return d, {"category": "unknown_category", "columns": ["education"], "expected_actions": ["map_unknown_categories"]}


def duplicates(df, rng):
    idx = rng.choice(len(df), size=int(0.08 * len(df)), replace=False)
    d = pd.concat([df, df.iloc[idx]], ignore_index=True)
    return d, {"category": "duplicate_records", "columns": [], "expected_actions": ["drop_exact_duplicates"]}


def out_of_range(df, rng):
    d = df.copy()
    idx = rng.choice(len(d), size=int(0.02 * len(d)), replace=False)
    d.loc[d.index[idx], "pay_status_1"] = 15
    return d, {"category": "data_quality", "columns": ["pay_status_1"], "expected_actions": ["quarantine_rows"]}


def covariate_drift(df, rng, size: int | None = None):
    """Population shift: batch dominated by high-utilisation, recently delinquent accounts.

    Sampled WITHOUT replacement from the pool (resampling would create duplicate records, a different fault).
    """
    size = size or len(df)
    util = df["bill_amt_1"] / df["credit_limit"]
    w = np.where((util > 0.7) | (df["pay_status_1"] >= 1), 8.0, 1.0)
    idx = rng.choice(len(df), size=min(size, len(df)), replace=False, p=w / w.sum())
    return df.iloc[idx].reset_index(drop=True), {"category": "distribution_drift", "columns": [], "expected_actions": []}


def concept_drift(df, rng):
    """Outcome relationship changed: labels of 35% of accounts re-drawn independently of risk."""
    d = df.copy()
    idx = rng.choice(len(d), size=int(0.35 * len(d)), replace=False)
    d.loc[d.index[idx], "default_next_month"] = rng.binomial(1, d["default_next_month"].mean(), len(idx))
    return d, {"category": "model_decay", "columns": [], "expected_actions": ["open_retraining_request"]}


def clean(df, rng):
    return df.copy(), {"category": "none", "columns": [], "expected_actions": []}


SCENARIOS: dict[str, Fault] = {
    "clean": clean, "schema_rename": schema_rename, "unit_change": unit_change, "type_corruption": type_corruption,
    "null_spike": null_spike, "unknown_category": unknown_category, "duplicates": duplicates,
    "out_of_range": out_of_range, "covariate_drift": covariate_drift, "concept_drift": concept_drift,
}


def make_batch(accounts: pd.DataFrame, scenario: str, size: int = 2000, seed: int = 0) -> tuple[pd.DataFrame, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    pool = accounts.drop(columns=[c for c in ("edu_code_undocumented", "has_credit_balance") if c in accounts.columns])
    if scenario == "covariate_drift":   # needs the full pool to draw a shifted sample without replacement
        d, meta = covariate_drift(pool, rng, size)
        return d, {"scenario": scenario, **meta}
    base = pool.sample(n=min(size, len(pool)), random_state=seed).reset_index(drop=True)
    d, meta = SCENARIOS[scenario](base, rng)
    return d, {"scenario": scenario, **meta}
