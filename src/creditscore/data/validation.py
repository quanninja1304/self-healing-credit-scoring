"""Data-contract validation producing a structured, machine-readable quality report.

Validation never mutates its input. Every check reports observed vs threshold and sample row ids,
so that downstream agents can cite evidence instead of describing the data from memory.
"""
from __future__ import annotations

import difflib
import time
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from creditscore import config
from creditscore.data.contract import ACCOUNT_CONTRACT, DataContract

Severity = Literal["info", "warning", "error"]


class CheckResult(BaseModel):
    check_id: str
    name: str
    column: str | None = None
    severity: Severity
    passed: bool
    observed: Any = None
    threshold: Any = None
    affected_rows: int = 0
    sample_ids: list[int] = Field(default_factory=list)
    detail: str = ""


class DataQualityReport(BaseModel):
    dataset: str
    contract: str
    rows: int
    columns: int
    created_at: str
    checks: list[CheckResult]
    profile: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @property
    def failed(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    @property
    def errors(self) -> list[CheckResult]:
        return [c for c in self.failed if c.severity == "error"]

    @property
    def warnings(self) -> list[CheckResult]:
        return [c for c in self.failed if c.severity == "warning"]

    def status(self) -> Literal["pass", "warn", "fail"]:
        if self.errors:
            return "fail"
        return "warn" if self.warnings else "pass"

    def signature(self) -> str:
        """Stable fingerprint of the failure pattern (used for incident memory and rule promotion)."""
        parts = sorted({f"{c.check_id}:{c.column or '*'}" for c in self.failed if c.severity == "error"})
        if not parts:
            parts = sorted({f"{c.check_id}:{c.column or '*'}" for c in self.failed})
        return "|".join(parts) or "clean"

    def summary(self) -> dict[str, Any]:
        return {"status": self.status(), "rows": self.rows, "errors": len(self.errors),
                "warnings": len(self.warnings), "signature": self.signature()}


def _ids(df: pd.DataFrame, mask: pd.Series, pk: str, n: int = 5) -> list[int]:
    if pk not in df.columns:
        return [int(i) for i in np.flatnonzero(mask.to_numpy())[:n]]
    return [int(v) for v in pd.to_numeric(df.loc[mask, pk], errors="coerce").dropna().head(n)]


def profile_frame(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for c in columns:
        if c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        out[c] = {
            "null_frac": float(s.isna().mean()),
            "mean": float(s.mean()) if s.notna().any() else None,
            "median": float(s.median()) if s.notna().any() else None,
            "p01": float(s.quantile(0.01)) if s.notna().any() else None,
            "p99": float(s.quantile(0.99)) if s.notna().any() else None,
            "std": float(s.std()) if s.notna().any() else None,
            "skew": float(s.skew()) if s.notna().sum() > 2 else None,
            "zero_frac": float((s == 0).mean()),
            "n_unique": int(s.nunique()),
        }
    return out


def validate(
    df: pd.DataFrame,
    dataset: str = "batch",
    contract: DataContract = ACCOUNT_CONTRACT,
    require_target: bool = True,
    reference_profile: dict[str, dict[str, Any]] | None = None,
) -> DataQualityReport:
    thr = config.monitoring()["data_quality"]
    checks: list[CheckResult] = []
    pk = contract.primary_key
    expected = [c for c in contract.names if require_target or c != contract.target]

    # C001 schema: missing / unexpected columns (+ rename candidates as evidence)
    missing = [c for c in expected if c not in df.columns]
    unexpected = [c for c in df.columns if c not in contract.names]
    for c in missing:
        cand = difflib.get_close_matches(c, unexpected, n=1, cutoff=0.5)
        checks.append(CheckResult(
            check_id="C001", name="required_column_present", column=c, severity="error", passed=False,
            observed="missing", threshold="present",
            detail=f"rename candidate: {cand[0]}" if cand else "no similar column found"))
    for c in unexpected:
        checks.append(CheckResult(check_id="C001b", name="unexpected_column", column=c, severity="warning",
                                  passed=False, observed="present", threshold="absent"))
    if not missing:
        checks.append(CheckResult(check_id="C001", name="required_column_present", severity="info",
                                  passed=True, observed=f"{len(expected)} present"))

    n = max(len(df), 1)
    for spec in contract.columns:
        if spec.name not in df.columns or (spec.name == contract.target and not require_target):
            continue
        raw = df[spec.name]
        s = pd.to_numeric(raw, errors="coerce")
        # C002 type: values that are not numeric
        bad_type = s.isna() & raw.notna()
        checks.append(CheckResult(
            check_id="C002", name="numeric_type", column=spec.name, severity="error",
            passed=not bad_type.any(), observed=int(bad_type.sum()), threshold=0,
            affected_rows=int(bad_type.sum()), sample_ids=_ids(df, bad_type, pk)))
        # C003 nulls
        null_frac = float(s.isna().mean())
        lim = 0.0 if not spec.nullable else thr["max_null_fraction"]
        checks.append(CheckResult(
            check_id="C003", name="null_fraction", column=spec.name,
            severity="error" if null_frac > thr["max_null_fraction"] else "warning",
            passed=null_frac <= lim, observed=round(null_frac, 5), threshold=lim,
            affected_rows=int(s.isna().sum()), sample_ids=_ids(df, s.isna(), pk)))
        valid = s.dropna()
        # C004/C005 categorical domains
        if spec.allowed is not None:
            known = set(spec.allowed) | set(spec.undocumented)
            hard = s.notna() & ~s.isin(known)
            soft = s.isin(spec.undocumented)
            checks.append(CheckResult(
                check_id="C004", name="value_in_domain", column=spec.name, severity="error",
                passed=not hard.any(), observed=sorted(map(float, valid[~valid.isin(known)].unique()))[:10],
                threshold=sorted(known), affected_rows=int(hard.sum()), sample_ids=_ids(df, hard, pk)))
            if spec.undocumented:
                checks.append(CheckResult(
                    check_id="C005", name="undocumented_code", column=spec.name, severity="warning",
                    passed=not soft.any(), observed={str(k): int(v) for k, v in s[soft].value_counts().items()},
                    threshold="documented codes only", affected_rows=int(soft.sum()),
                    sample_ids=_ids(df, soft, pk),
                    detail="code observed in source but not in documentation"))
        # C006 numeric range
        if spec.min is not None or spec.max is not None:
            lo = -np.inf if spec.min is None else spec.min
            hi = np.inf if spec.max is None else spec.max
            oor = s.notna() & ((s < lo) | (s > hi))
            frac = float(oor.mean())
            checks.append(CheckResult(
                check_id="C006", name="value_in_range", column=spec.name,
                severity="error" if frac > thr["max_out_of_range_fraction"] else "warning",
                passed=not oor.any(), observed={"fraction": round(frac, 5),
                                                "min": float(valid.min()) if len(valid) else None,
                                                "max": float(valid.max()) if len(valid) else None},
                threshold=[spec.min, spec.max], affected_rows=int(oor.sum()), sample_ids=_ids(df, oor, pk)))

    # C007 primary-key uniqueness, C008 exact duplicate records
    if pk in df.columns:
        dup_pk = df[pk].duplicated(keep=False)
        checks.append(CheckResult(
            check_id="C007", name="primary_key_unique", column=pk, severity="error",
            passed=not dup_pk.any(), observed=int(dup_pk.sum()), threshold=0,
            affected_rows=int(dup_pk.sum()), sample_ids=_ids(df, dup_pk, pk)))
    feat = [c for c in contract.feature_columns() if c in df.columns]
    if feat:
        dup = df.duplicated(subset=feat, keep="first")
        frac = float(dup.mean())
        checks.append(CheckResult(
            check_id="C008", name="duplicate_feature_rows", severity="error" if frac > thr["max_duplicate_fraction"] else "warning",
            passed=not dup.any(), observed=int(dup.sum()), threshold=0, affected_rows=int(dup.sum()),
            sample_ids=_ids(df, dup, pk), detail="identical feature vectors (different ids)"))

    # C009 unit / scale shift on monetary columns vs reference (upstream unit change)
    if reference_profile:
        for spec in contract.columns:
            if not spec.monetary or spec.name not in df.columns or spec.name not in reference_profile:
                continue
            ref_med = reference_profile[spec.name].get("median")
            cur = pd.to_numeric(df[spec.name], errors="coerce")
            cur_abs = float(cur.abs().median()) if cur.notna().any() else None
            ref_abs = abs(ref_med) if ref_med else None
            if not ref_abs or cur_abs is None or cur_abs == 0:
                continue
            ratio = cur_abs / ref_abs
            checks.append(CheckResult(
                check_id="C009", name="monetary_scale_consistent", column=spec.name,
                severity="error", passed=0.2 <= ratio <= 5.0, observed=round(ratio, 4), threshold=[0.2, 5.0],
                detail="median ratio current/reference; ~0.001 or ~1000 suggests a unit change"))

    # C010 target sanity
    if require_target and contract.target in df.columns:
        rate = float(pd.to_numeric(df[contract.target], errors="coerce").mean())
        checks.append(CheckResult(check_id="C010", name="target_rate_plausible", column=contract.target,
                                  severity="warning", passed=0.01 <= rate <= 0.6, observed=round(rate, 4),
                                  threshold=[0.01, 0.6]))

    return DataQualityReport(
        dataset=dataset, contract=f"{contract.name}@{contract.version}", rows=len(df), columns=df.shape[1],
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), checks=checks,
        profile=profile_frame(df, [c for c in contract.names if c in df.columns]))
