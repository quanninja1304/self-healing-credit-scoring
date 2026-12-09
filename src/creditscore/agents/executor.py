"""Guarded execution layer (paper Layer 6). The only component that changes data, and only on copies.

Enforces: the allowlist (configs/actions.yaml), risk-tier approval (low auto / medium human / high never),
pre-conditions (e.g. diagnosis confidence, max quarantine fraction), per-day rate caps and an audit record
for every attempt, whether it succeeds or is refused.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from creditscore import config
from creditscore.data.contract import ACCOUNT_CONTRACT
from creditscore.database.repo import Store


class ActionRefused(PermissionError):
    pass


@dataclass
class ApprovalRequirement:
    action: str
    risk: str
    auto: bool
    reason: str


def approval_requirement(action: str, store: Store) -> ApprovalRequirement:
    spec = config.actions()["actions"].get(action)
    if spec is None:
        return ApprovalRequirement(action, "unknown", False, "not in allowlist")
    if spec["auto_approve"] is True:
        cap = spec.get("max_per_day")
        if cap is not None and store.actions_today(action) >= cap:
            return ApprovalRequirement(action, spec["risk"], False, f"daily cap {cap} reached -> human approval")
        return ApprovalRequirement(action, spec["risk"], True, "low risk, auto-approved")
    if spec["auto_approve"] == "never":
        return ApprovalRequirement(action, spec["risk"], False, "high risk: recommendation only, never executed by the system")
    return ApprovalRequirement(action, spec["risk"], False, f"{spec['risk']} risk: requires one human approval")


class GuardedExecutor:
    def __init__(self, store: Store):
        self.store = store

    def execute(self, incident_id: str, action: str, params: dict[str, Any], batch: pd.DataFrame,
                initiator: str, approved_by: str | None, diagnosis_confidence: float) -> tuple[pd.DataFrame, dict[str, Any]]:
        spec = config.actions()["actions"].get(action)
        try:
            if spec is None:
                raise ActionRefused(f"action '{action}' is not in the allowlist")
            if spec["auto_approve"] == "never":
                raise ActionRefused(f"action '{action}' is never executed automatically")
            req = approval_requirement(action, self.store)
            if not req.auto and not approved_by:
                raise ActionRefused(f"action '{action}' requires human approval ({req.reason})")
            cap = spec.get("max_per_day")
            if cap is not None and self.store.actions_today(action) >= cap and not approved_by:
                raise ActionRefused(f"daily cap reached for '{action}'")
            pre = spec.get("requires", {})
            if diagnosis_confidence < pre.get("diagnosis_confidence_min", 0.0):
                raise ActionRefused(f"diagnosis confidence {diagnosis_confidence:.2f} below "
                                    f"{pre['diagnosis_confidence_min']} for '{action}'")
            out, result = getattr(self, f"_a_{action}")(batch.copy(), params, pre)
            ok = True
        except ActionRefused as exc:
            out, result, ok = batch, {"refused": str(exc)}, False
        self.store.record_action(incident_id=incident_id, action=action, params=json.loads(json.dumps(params, default=str)),
                                 initiator=initiator, approved_by=approved_by, ok=ok, result=result)
        self.store.audit(initiator, "action.executed" if ok else "action.refused", incident_id,
                         {"action": action, "params": params, "approved_by": approved_by, "result": result})
        return out, {"action": action, "ok": ok, **result}

    # ---- allowlisted action implementations (pure functions of a copy) --------------------------------
    def _a_apply_column_mapping(self, df, p, pre):
        mapping = {k: v for k, v in p["mapping"].items() if k in df.columns}
        return df.rename(columns=mapping), {"renamed": mapping}

    def _a_coerce_types(self, df, p, pre):
        changed = {}
        for c in p["columns"]:
            before = pd.to_numeric(df[c], errors="coerce").isna().sum()
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")
            changed[c] = {"unparseable_before": int(before), "unparseable_after": int(df[c].isna().sum())}
        return df, {"coerced": changed}

    def _a_map_unknown_categories(self, df, p, pre):
        col, other = p["column"], p["other_code"]
        spec = ACCOUNT_CONTRACT.column(col)
        known = set(spec.allowed or ()) | set(spec.undocumented)
        mask = ~df[col].isin(known)
        df.loc[mask, col] = other
        df["dq_category_remapped"] = mask.astype(int)
        return df, {"column": col, "rows_remapped": int(mask.sum()), "mapped_to": other}

    def _a_drop_exact_duplicates(self, df, p, pre):
        subset = [c for c in ACCOUNT_CONTRACT.names if c in df.columns]
        dup = df.duplicated(subset=subset, keep="first")
        return df.loc[~dup].reset_index(drop=True), {"rows_dropped": int(dup.sum())}

    def _a_quarantine_rows(self, df, p, pre):
        mask = np.zeros(len(df), dtype=bool)
        for c in p["columns"]:
            spec = ACCOUNT_CONTRACT.column(c)
            s = pd.to_numeric(df[c], errors="coerce")
            bad = s.isna()
            if spec.allowed is not None:
                bad |= ~s.isin(set(spec.allowed) | set(spec.undocumented))
            if spec.min is not None:
                bad |= s < spec.min
            if spec.max is not None:
                bad |= s > spec.max
            mask |= bad.to_numpy()
        frac = float(mask.mean()) if len(mask) else 0.0
        if frac > pre.get("max_fraction", 1.0):
            raise ActionRefused(f"quarantine fraction {frac:.3f} exceeds max {pre['max_fraction']}")
        qdir = config.path("artifacts") / "quarantine"
        qdir.mkdir(exist_ok=True)
        qpath = qdir / f"{p['incident_id']}.parquet"
        df.loc[mask].astype(str).to_parquet(qpath, index=False)
        return df.loc[~mask].reset_index(drop=True), {"rows_quarantined": int(mask.sum()), "fraction": round(frac, 4),
                                                      "quarantine_file": qpath.name}

    def _a_rescale_amount_columns(self, df, p, pre):
        for c in p["columns"]:
            df[c] = pd.to_numeric(df[c], errors="coerce") * p["factor"]
        return df, {"columns": p["columns"], "factor": p["factor"]}

    def _a_block_batch(self, df, p, pre):
        return df.iloc[0:0], {"blocked": True, "reason": p.get("reason", "")}

    def _a_open_retraining_request(self, df, p, pre):
        rdir = config.path("artifacts") / "retraining_requests"
        rdir.mkdir(exist_ok=True)
        req = {"incident_id": p["incident_id"], "reason": p.get("reason"), "evidence": p.get("evidence", {}),
               "status": "open", "note": "challenger must be trained offline and promoted by a human",
               "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (rdir / f"{p['incident_id']}.json").write_text(json.dumps(req, indent=2, default=str))
        return df, {"retraining_request": f"{p['incident_id']}.json"}
