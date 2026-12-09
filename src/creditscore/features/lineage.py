"""Column-level lineage: which engineered features (and downstream consumers) depend on each source column.

Derived empirically by perturbation of the actual feature code, so it cannot drift out of sync with the
implementation (a hand-written lineage map can). Used by triage to estimate blast radius.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from creditscore.data.contract import ACCOUNT_CONTRACT
from creditscore.features.engineering import raw_features

DOWNSTREAM = ["pd_model", "risk_grade", "credit_decision", "expected_loss", "reason_codes", "monitoring_psi"]


def _probe_frame(n: int = 64, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = {"client_id": np.arange(1, n + 1), "credit_limit": rng.uniform(1e4, 5e5, n),
         "education": rng.integers(1, 5, n), "edu_code_undocumented": 0}
    for m in range(1, 7):
        d[f"pay_status_{m}"] = rng.integers(-2, 4, n)
        d[f"bill_amt_{m}"] = rng.uniform(-1e3, 2e5, n)
        d[f"pay_amt_{m}"] = rng.uniform(0, 2e4, n)
    return pd.DataFrame(d)


@lru_cache(maxsize=1)
def column_to_features() -> dict[str, list[str]]:
    base = _probe_frame()
    f0 = raw_features(base)
    out: dict[str, list[str]] = {}
    for col in ACCOUNT_CONTRACT.feature_columns():
        if col not in base.columns:
            out[col] = []      # protected / audit-only columns: not used by any feature
            continue
        pert = base.copy()
        pert[col] = pert[col] * 1.7 + (3 if "status" in col or col == "education" else 1000)
        if col == "education":
            pert[col] = ((base[col] % 4) + 1)
        f1 = raw_features(pert)
        changed = [c for c in f0.columns if not np.allclose(f0[c].to_numpy(float), f1[c].to_numpy(float), equal_nan=True)]
        out[col] = changed
    return out


def blast_radius(columns: list[str]) -> dict[str, list[str]]:
    feats = sorted({f for c in columns for f in column_to_features().get(c, [])})
    return {"features": feats, "downstream": DOWNSTREAM if feats else []}
