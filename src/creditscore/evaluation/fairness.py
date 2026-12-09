"""Group fairness audit on protected attributes (which are excluded from the model's features).

Metrics per group: approval rate, adverse impact ratio (AIR = group rate / max group rate; < 0.8 flags the
'four-fifths' heuristic), TPR (share of actual defaulters flagged), FPR (share of good payers declined),
AUC and observed/expected default ratio (calibration within group).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 29, 45, 200], labels=["<30", "30-45", ">45"]).astype(str)


def group_table(y: np.ndarray, pd_: np.ndarray, groups: pd.Series, approve_max_pd: float) -> list[dict[str, Any]]:
    df = pd.DataFrame({"y": y, "p": pd_, "g": groups.to_numpy()})
    df["approved"] = df["p"] <= approve_max_pd
    rows = []
    for g, d in df.groupby("g"):
        bad, good = d[d.y == 1], d[d.y == 0]
        rows.append({
            "group": str(g), "n": int(len(d)), "bad_rate": float(d.y.mean()),
            "approval_rate": float(d.approved.mean()),
            "tpr_flag_defaulters": float((~bad.approved).mean()) if len(bad) else None,
            "fpr_decline_good": float((~good.approved).mean()) if len(good) else None,
            "auc": float(roc_auc_score(d.y, d.p)) if d.y.nunique() == 2 else None,
            "oe_ratio": float(d.y.mean() / d.p.mean()),
        })
    top = max(r["approval_rate"] for r in rows) or 1.0
    for r in rows:
        r["adverse_impact_ratio"] = r["approval_rate"] / top
        r["air_flag"] = r["adverse_impact_ratio"] < 0.8
    return rows


def fairness_report(frame: pd.DataFrame, y: np.ndarray, pd_: np.ndarray, approve_max_pd: float) -> dict[str, Any]:
    out: dict[str, Any] = {"approve_max_pd": approve_max_pd, "groups": {}}
    sex = frame["sex"].map({1: "male", 2: "female"})
    out["groups"]["sex"] = group_table(y, pd_, sex, approve_max_pd)
    out["groups"]["age_band"] = group_table(y, pd_, age_band(frame["age"]), approve_max_pd)
    out["groups"]["marriage"] = group_table(y, pd_, frame["marriage"].map({1: "married", 2: "single", 3: "other"}),
                                            approve_max_pd)
    flags = []
    for attr, rows in out["groups"].items():
        tprs = [r["tpr_flag_defaulters"] for r in rows if r["tpr_flag_defaulters"] is not None]
        fprs = [r["fpr_decline_good"] for r in rows if r["fpr_decline_good"] is not None]
        out[f"{attr}_equal_opportunity_gap"] = float(max(tprs) - min(tprs)) if tprs else None
        out[f"{attr}_fpr_gap"] = float(max(fprs) - min(fprs)) if fprs else None
        flags += [f"{attr}={r['group']} AIR={r['adverse_impact_ratio']:.2f}" for r in rows if r["air_flag"]]
    out["air_flags"] = flags
    return out
