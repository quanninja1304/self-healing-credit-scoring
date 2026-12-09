"""Cleaning rules: explicit, documented, logged. Never silently drops rows.

Rules (each recorded with counts in the cleaning log -> MDD):
  R1  education codes {0,5,6} (undocumented) -> 4 ("others"); flag column ``edu_code_undocumented``
  R2  marriage code 0 (undocumented) -> 3 ("others")   [protected attr, audit-only]
  R3  exact duplicate records on all feature columns + target -> keep first (logged, ids kept)
  R4  negative bill amounts are legitimate credit balances -> kept; flag ``has_credit_balance``
  R5  pay_status -2 / 0 kept as distinct codes (meaning not documented; treated as ordinal <= -1/0)
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from creditscore.data.contract import ACCOUNT_CONTRACT, MONTHS


def clean(df: pd.DataFrame, drop_duplicates: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = df.copy()
    log: dict[str, Any] = {"input_rows": len(df), "rules": []}

    edu_bad = out["education"].isin([0, 5, 6])
    out["edu_code_undocumented"] = edu_bad.astype(int)
    out.loc[edu_bad, "education"] = 4
    log["rules"].append({"id": "R1", "rows_affected": int(edu_bad.sum()),
                         "action": "education {0,5,6} -> 4 (others) + flag"})

    if "marriage" in out.columns:
        mar_bad = out["marriage"] == 0
        out.loc[mar_bad, "marriage"] = 3
        log["rules"].append({"id": "R2", "rows_affected": int(mar_bad.sum()), "action": "marriage 0 -> 3 (others)"})

    if drop_duplicates:
        subset = ACCOUNT_CONTRACT.feature_columns() + ([ACCOUNT_CONTRACT.target] if ACCOUNT_CONTRACT.target in out else [])
        subset = [c for c in subset if c in out.columns]
        dup = out.duplicated(subset=subset, keep="first")
        log["rules"].append({"id": "R3", "rows_affected": int(dup.sum()),
                             "action": "drop exact duplicate records (keep first)",
                             "dropped_ids": out.loc[dup, "client_id"].astype(int).tolist()})
        out = out.loc[~dup].reset_index(drop=True)

    neg = (out[[f"bill_amt_{m}" for m in MONTHS]] < 0).any(axis=1)
    out["has_credit_balance"] = neg.astype(int)
    log["rules"].append({"id": "R4", "rows_affected": int(neg.sum()),
                         "action": "negative bill kept (credit balance) + flag"})
    log["rules"].append({"id": "R5", "rows_affected": 0, "action": "pay_status -2/0 kept as ordinal codes"})
    log["output_rows"] = len(out)
    return out, log
