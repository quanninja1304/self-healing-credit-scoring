"""Loop B agents (paper Layer 4): triage, diagnosis, remediation planner, verification + monitoring report.

Each agent: evidence gathered by code through scoped tools -> gateway (LLM or deterministic) -> schema +
invariant validation -> grounding. Action *parameters* are always computed deterministically from
evidence (never generated); the planner only chooses among allowlisted actions for the category.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from creditscore import config
from creditscore.agents.base import AgentOutcome, run_agent
from creditscore.agents.llm_gateway import LLMGateway
from creditscore.agents.schemas import (DiagnosisOutput, MonitoringReport, PlannedAction, PlanOutput, TriageOutput,
                                        VerificationOutput)
from creditscore.data.contract import ACCOUNT_CONTRACT, SOURCE_RENAME

PRIORITY = ["schema_change", "type_corruption", "upstream_unit_change", "unknown_category", "data_quality",
            "duplicate_records", "model_decay", "distribution_drift"]
CHECK_CATEGORY = {"C001": "schema_change", "C002": "type_corruption", "C009": "upstream_unit_change",
                  "C004": "unknown_category", "C003": "data_quality", "C006": "data_quality",
                  "C007": "duplicate_records", "C008": "duplicate_records"}
ALLOWED_FOR_CATEGORY = {
    "schema_change": ["apply_column_mapping", "block_batch"],
    "type_corruption": ["coerce_types", "quarantine_rows", "block_batch"],
    "upstream_unit_change": ["rescale_amount_columns", "block_batch"],
    "unknown_category": ["map_unknown_categories", "quarantine_rows", "block_batch"],
    "data_quality": ["quarantine_rows", "block_batch"],
    "duplicate_records": ["drop_exact_duplicates"],
    "model_decay": ["open_retraining_request"],
    "distribution_drift": [],
}
CATEGORICAL = {"education", "marriage", "sex"}  # nominal codes; pay_status is ordinal -> data_quality


def categorize(signals: dict[str, Any]) -> list[str]:
    cats = set()
    for c in signals["failed_checks"]:
        if c["severity"] != "error":
            continue
        cat = CHECK_CATEGORY.get(c["check_id"])
        if cat == "unknown_category" and c["column"] not in CATEGORICAL:
            cat = "data_quality"
        if cat:
            cats.add(cat)
    if signals.get("performance", {}).get("decay"):
        cats.add("model_decay")
    if signals.get("drift", {}).get("drift"):
        cats.add("distribution_drift")
    return [c for c in PRIORITY if c in cats]


# ----------------------------------------------------------------------------------------- triage
def triage_deterministic(ev: dict[str, Any]) -> TriageOutput:
    cats = ev["categories"] or ["none"]
    cat = cats[0]
    errs = [c for c in ev["failed_checks"] if c["severity"] == "error" and CHECK_CATEGORY.get(c["check_id"])]
    cols = sorted({c["column"] for c in errs if c["column"]})
    affected = max([c.get("affected_rows", 0) for c in errs] or [0])
    frac = affected / max(ev["rows"], 1)
    sev = {"schema_change": "high", "type_corruption": "high", "upstream_unit_change": "high",
           "model_decay": "high", "unknown_category": "medium", "data_quality": "medium",
           "duplicate_records": "low", "distribution_drift": "medium", "none": "low"}[cat]
    if frac > 0.2 and sev != "low":
        sev = "critical"
    br = ev["blast_radius"]
    summary = (f"Batch {ev['batch_id']} classified as {cat} ({len(errs)} failing error checks"
               + (f"; other categories: {', '.join(cats[1:])}" if len(cats) > 1 else "") + ").")
    return TriageOutput(category=cat, severity=sev, affected_columns=cols,
                        blast_radius=br["features"][:20] + br["downstream"], summary=summary)


def triage_validators(out: TriageOutput, ev: dict[str, Any]) -> list[str]:
    cats = ev["categories"] or ["none"]
    return [] if out.category in cats else [f"category {out.category} not supported by signals {cats}"]


TRIAGE_SYSTEM = ("Role: triage agent for a credit-scoring data pipeline. Classify the incident from the failing "
                 "checks and signals into one category (choose among 'categories' in the evidence; the first is the "
                 "highest priority), assign severity, list affected columns and blast radius from lineage.")


def run_triage(ev: dict[str, Any], gw: LLMGateway, tool_calls: list[dict]) -> AgentOutcome[TriageOutput]:
    return run_agent("triage", gw, TRIAGE_SYSTEM, ev, TriageOutput, triage_deterministic, [triage_validators], tool_calls)


# ----------------------------------------------------------------------------------------- diagnosis
def compute_evidence_for(category: str, batch, signals: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Deterministic investigation per category; the facts the diagnosis must be grounded in."""
    ev: dict[str, Any] = {"category": category}
    failed = signals["failed_checks"]
    if category == "schema_change":
        missing = [c["column"] for c in failed if c["check_id"] == "C001" and c["severity"] == "error"]
        unexpected = [c["column"] for c in failed if c["check_id"] == "C001b"]
        known = {k: v for k, v in SOURCE_RENAME.items() if k in unexpected and v in missing}
        similar = {}
        for c in failed:
            if c["check_id"] == "C001" and "rename candidate:" in c.get("detail", ""):
                cand = c["detail"].split("rename candidate:")[1].strip()
                if cand not in known:
                    similar[cand] = c["column"]
        mapping = {**similar, **known}
        ev.update(missing=missing, unexpected=unexpected, mapping=mapping,
                  resolved_by_metadata=sorted(known), unresolved=sorted(set(missing) - set(mapping.values())),
                  confidence=0.95 if known and not set(missing) - set(mapping.values()) else 0.6 if mapping else 0.2)
    elif category == "type_corruption":
        cols = sorted({c["column"] for c in failed if c["check_id"] == "C002" and c["severity"] == "error"})
        samples, parse_ok = {}, {}
        for col in cols:
            raw = batch[col]
            bad = raw[pd_numeric_fail(raw)]
            samples[col] = [str(v) for v in bad.head(3)]
            stripped = bad.astype(str).str.replace(",", "", regex=False)
            parse_ok[col] = float(pd_numeric_ok(stripped).mean()) if len(bad) else 1.0
        ev.update(columns=cols, sample_values=samples, parse_ok_after_strip=parse_ok,
                  confidence=0.9 if all(v > 0.99 for v in parse_ok.values()) else 0.5)
    elif category == "upstream_unit_change":
        ratios = {c["column"]: c["observed"] for c in failed if c["check_id"] == "C009"}
        vals = np.array(list(ratios.values()), dtype=float)
        factor = float(10 ** round(-np.log10(np.median(vals)))) if len(vals) else 1.0
        consistent = bool(len(vals) and np.all(np.abs(np.log10(vals * factor)) < 0.3))
        monetary = [c.name for c in ACCOUNT_CONTRACT.columns if c.monetary]
        ev.update(median_ratios=ratios, factor=factor, columns=monetary, consistent_across_columns=consistent,
                  confidence=0.9 if consistent and len(vals) >= 3 else 0.5)
    elif category == "unknown_category":
        cols = [c for c in failed if c["check_id"] == "C004" and c["severity"] == "error" and c["column"] in CATEGORICAL]
        col = cols[0]
        ev.update(column=col["column"], unknown_values=col["observed"], rows=col["affected_rows"],
                  fraction=round(col["affected_rows"] / max(signals["rows"], 1), 4),
                  other_code=4 if col["column"] == "education" else 3, confidence=0.85)
    elif category == "data_quality":
        bad = [c for c in failed if c["severity"] == "error" and CHECK_CATEGORY.get(c["check_id"]) in ("data_quality", "unknown_category")]
        rows = sum(c["affected_rows"] for c in bad)
        frac = rows / max(signals["rows"], 1)
        ev.update(columns=sorted({c["column"] for c in bad}), checks=sorted({c["check_id"] for c in bad}),
                  rows=rows, fraction=round(frac, 4),
                  max_quarantine_fraction=config.actions()["actions"]["quarantine_rows"]["requires"]["max_fraction"],
                  confidence=0.8)
    elif category == "duplicate_records":
        d = [c for c in failed if c["check_id"] in ("C007", "C008")]
        ev.update(duplicate_rows=max(c["affected_rows"] for c in d), confidence=0.95)
    elif category == "model_decay":
        ev.update(**signals["performance"], confidence=0.75)
    elif category == "distribution_drift":
        ev.update(**{k: v for k, v in signals["drift"].items() if k != "csi"},
                  top_features=[r["feature"] for r in signals["drift"].get("csi", [])[:5]], confidence=0.6)
    return ev


def pd_numeric_fail(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").isna() & s.notna()


def pd_numeric_ok(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").notna()


ROOT_CAUSE = {
    "schema_change": "Upstream export renamed columns (names match the source-system schema in pipeline metadata)",
    "type_corruption": "Numeric amounts serialised as text with thousands separators",
    "upstream_unit_change": "Monetary fields reported in a different unit than the data contract",
    "unknown_category": "Categorical field contains codes outside the documented and known domain",
    "data_quality": "Values violate hard contract constraints (nulls or out-of-range)",
    "duplicate_records": "Duplicate records delivered in the batch",
    "model_decay": "Discrimination decreased on labelled outcomes while inputs passed validation (concept drift)",
    "distribution_drift": "Applicant population shifted relative to the development sample; no pipeline defect found",
}


def diagnosis_deterministic(ev: dict[str, Any]) -> DiagnosisOutput:
    inv = ev["investigation"]
    cat = inv["category"]
    items = [f"{k} = {v}" for k, v in inv.items() if k not in ("category", "confidence")]
    sims = ev["similar_incidents"]
    conf = float(inv["confidence"])
    hints = list(dict.fromkeys(a for s in sims if s["verified"] for a in s["actions"]))
    if hints:
        conf = min(conf + 0.05, 0.99)
    return DiagnosisOutput(root_cause=ROOT_CAUSE[cat], confidence=round(conf, 2), evidence=items,
                           similar_incidents=[f"{s['incident_id']} (similarity {s['similarity']}, actions "
                                              f"{s['actions']}, verified={s['verified']})" for s in sims],
                           action_hints=hints)


def diagnosis_validators(out: DiagnosisOutput, ev: dict[str, Any]) -> list[str]:
    known = {s["incident_id"] for s in ev["similar_incidents"]}
    cited = {s.split(" ")[0] for s in out.similar_incidents}
    v = [] if cited <= known else [f"cites unknown incidents {sorted(cited - known)}"]
    if out.confidence > ev["investigation"]["confidence"] + 0.05 + 1e-9:
        v.append("confidence exceeds evidence-supported level")
    return v


DIAGNOSIS_SYSTEM = ("Role: diagnosis agent. Explain what happened using only the investigation facts and similar "
                    "past incidents. Do not claim more confidence than investigation.confidence (+0.05 if a verified "
                    "similar incident exists). Cite similar incidents only by the ids given. confidence must not exceed confidence_rule.max_allowed_confidence.")


def run_diagnosis(ev: dict[str, Any], gw: LLMGateway, tool_calls: list[dict]) -> AgentOutcome[DiagnosisOutput]:
    return run_agent("diagnosis", gw, DIAGNOSIS_SYSTEM, ev, DiagnosisOutput, diagnosis_deterministic,
                     [diagnosis_validators], tool_calls)


# ----------------------------------------------------------------------------------------- planner
def planner_deterministic(ev: dict[str, Any]) -> PlanOutput:
    inv, cat = ev["investigation"], ev["investigation"]["category"]
    if cat == "schema_change":
        if inv["unresolved"]:
            return PlanOutput(actions=[PlannedAction(action="block_batch", rationale="columns cannot be mapped")],
                              escalate=True, escalation_summary=f"Unmapped columns: {inv['unresolved']}")
        return PlanOutput(actions=[PlannedAction(action="apply_column_mapping",
                                                 rationale=f"mapping {inv['mapping']} from pipeline metadata")],
                          escalate=False, escalation_summary=None)
    if cat == "type_corruption":
        return PlanOutput(actions=[PlannedAction(action="coerce_types", rationale="values parse after removing separators")],
                          escalate=False, escalation_summary=None)
    if cat == "upstream_unit_change":
        return PlanOutput(actions=[PlannedAction(action="rescale_amount_columns",
                                                 rationale=f"consistent factor {inv['factor']} across monetary columns")],
                          escalate=False, escalation_summary=None)
    if cat == "unknown_category":
        return PlanOutput(actions=[PlannedAction(action="map_unknown_categories",
                                                 rationale=f"map {inv['unknown_values']} to code {inv['other_code']}")],
                          escalate=False, escalation_summary=None)
    if cat == "data_quality":
        if inv["fraction"] <= inv["max_quarantine_fraction"]:
            return PlanOutput(actions=[PlannedAction(action="quarantine_rows",
                                                     rationale=f"{inv['rows']} rows violate constraints")],
                              escalate=False, escalation_summary=None)
        return PlanOutput(actions=[PlannedAction(action="block_batch",
                                                 rationale=f"fraction {inv['fraction']} above quarantine limit")],
                          escalate=True, escalation_summary=f"{inv['rows']} rows in {inv['columns']} violate the "
                                                            "contract; too many to quarantine. Data owner must fix the feed.")
    if cat == "duplicate_records":
        return PlanOutput(actions=[PlannedAction(action="drop_exact_duplicates", rationale="exact duplicates")],
                          escalate=False, escalation_summary=None)
    if cat == "model_decay":
        return PlanOutput(actions=[PlannedAction(action="open_retraining_request",
                                                 rationale="discrimination degraded beyond tolerance")],
                          escalate=True, escalation_summary="Model decay: retraining request opened; a human must "
                                                            "approve retraining and any promotion.")
    return PlanOutput(actions=[], escalate=True,
                      escalation_summary="Population drift without a pipeline defect: no automated remediation is "
                                         "appropriate. Investigate segments and keep monitoring; recalibrate if A/E drifts.")


def planner_validators(out: PlanOutput, ev: dict[str, Any]) -> list[str]:
    allowed = set(ALLOWED_FOR_CATEGORY[ev["investigation"]["category"]])
    allow = set(config.actions()["actions"])
    v = [f"action {a.action} not in allowlist" for a in out.actions if a.action not in allow]
    v += [f"action {a.action} not permitted for category" for a in out.actions if a.action in allow and a.action not in allowed]
    if not out.actions and not out.escalate:
        v.append("plan with no action must escalate")
    det = planner_deterministic(ev)
    if det.escalate and not out.escalate:
        v.append("deterministic plan escalates; generated plan may not de-escalate")
    if [a.action for a in out.actions] != [a.action for a in det.actions]:
        # live finding (D-29): free choice within the allowlist produced weaker plans (block after a valid fix,
        # quarantine instead of repair). The action set is fixed by the deterministic plan; the LLM may only
        # explain and escalate.
        v.append(f"actions {[a.action for a in out.actions]} differ from deterministic plan "
                 f"{[a.action for a in det.actions]}")
    return v


PLANNER_SYSTEM = ("Role: remediation planner. Use exactly the actions in recommended_plan (computed by deterministic "
                  "rules), in that order; explain why each fits the evidence. You may set escalate=true and write an "
                  "escalation summary for the on-call engineer, but you may not add, drop or replace actions.")


def run_planner(ev: dict[str, Any], gw: LLMGateway, tool_calls: list[dict]) -> AgentOutcome[PlanOutput]:
    return run_agent("planner", gw, PLANNER_SYSTEM, ev, PlanOutput, planner_deterministic, [planner_validators], tool_calls)


def action_params(action: str, inv: dict[str, Any], incident_id: str) -> dict[str, Any]:
    """Deterministic parameters for each allowlisted action (never produced by an LLM)."""
    if action == "apply_column_mapping":
        return {"mapping": inv["mapping"]}
    if action == "coerce_types":
        return {"columns": inv["columns"]}
    if action == "rescale_amount_columns":
        return {"columns": inv["columns"], "factor": inv["factor"]}
    if action == "map_unknown_categories":
        return {"column": inv["column"], "other_code": inv["other_code"]}
    if action == "quarantine_rows":   # valid for data_quality, type_corruption and unknown_category investigations
        cols = inv.get("columns") or ([inv["column"]] if inv.get("column") else [])
        if not cols:
            raise ValueError(f"no columns to quarantine in a {inv.get('category')} investigation")
        return {"columns": cols, "incident_id": incident_id}
    if action == "block_batch":
        return {"reason": inv.get("category")}
    if action == "open_retraining_request":
        return {"incident_id": incident_id, "reason": "model decay",
                "evidence": {k: inv.get(k) for k in ("auc", "baseline_auc", "auc_drop", "ae_ratio")}}
    return {}


# ----------------------------------------------------------------------------------------- verification
def verification_deterministic(ev: dict[str, Any]) -> VerificationOutput:
    remaining = ev["remaining_errors"]
    passed = (not remaining) and ev["executed_ok"] and not ev["blocked"]
    if ev["category"] in ("distribution_drift", "model_decay"):
        passed = False
    return VerificationOutput(
        passed=passed, checks_rerun=ev["checks_rerun"], remaining_failures=remaining,
        summary=("All previously failing checks pass on the remediated batch." if passed else
                 "Not verified: " + ("batch blocked; " if ev["blocked"] else "") +
                 (f"remaining failures {remaining}; " if remaining else "") +
                 ("no data remediation applies to this category; escalated." if ev["category"] in
                  ("distribution_drift", "model_decay") else "")))


def verification_validators(out: VerificationOutput, ev: dict[str, Any]) -> list[str]:
    truth = verification_deterministic(ev).passed
    return [] if out.passed == truth else ["verification result contradicts re-run checks"]


VERIFY_SYSTEM = ("Role: verification agent. State whether the re-run checks pass. passed must be false if any "
                 "failure remains, the batch was blocked, or category_has_data_remediation is false.")


def run_verification(ev: dict[str, Any], gw: LLMGateway) -> AgentOutcome[VerificationOutput]:
    return run_agent("verification", gw, VERIFY_SYSTEM, ev, VerificationOutput, verification_deterministic,
                     [verification_validators])


# ----------------------------------------------------------------------------------------- monitoring
def monitoring_deterministic(ev: dict[str, Any]) -> MonitoringReport:
    d, p = ev["drift"], ev["performance"]
    rec = "none"
    status = "green"
    if d.get("score_psi") is not None and d["psi_status"] == "warning":
        rec, status = "monitor", "amber"
    if d.get("drift"):
        rec, status = "investigate", "amber"
    if p.get("ae_out_of_range") and not p.get("decay"):
        rec, status = "recalibrate", "amber"
    if p.get("decay"):
        rec, status = "retrain", "red"
    if ev.get("pipeline_errors"):
        rec, status = "fix_pipeline", "red"
    psi_v = d.get("score_psi")
    narrative = (f"Score PSI {psi_v:.4f} ({d['psi_status']})" if psi_v is not None else "Score PSI not computed") + \
        (f"; AUC {p['auc']:.4f} vs baseline {p['baseline_auc']:.4f}" if p.get("auc") is not None else "; no labels yet") + \
        (f"; A/E {p['ae_ratio']:.3f}" if p.get("ae_ratio") is not None else "") + f". Recommendation: {rec}."
    return MonitoringReport(status=status, score_psi=None if psi_v is None else float(psi_v), psi_status=d.get("psi_status", "unknown"),
                            top_drifted_features=[r["feature"] for r in d.get("csi", [])[:5] if r["status"] != "stable"],
                            auc=p.get("auc"), auc_drop=p.get("auc_drop"), ae_ratio=p.get("ae_ratio"),
                            recommendation=rec, narrative=narrative)


def monitoring_validators(out: MonitoringReport, ev: dict[str, Any]) -> list[str]:
    exp = monitoring_deterministic(ev)
    v = []
    if out.recommendation != exp.recommendation:
        v.append(f"recommendation {out.recommendation} != threshold-based {exp.recommendation}")
    if (out.score_psi is None) != (exp.score_psi is None) or (
            out.score_psi is not None and abs(out.score_psi - exp.score_psi) > 1e-9):
        v.append("score_psi altered")
    return v


MONITOR_SYSTEM = ("Role: model monitoring agent. Report drift and performance against the thresholds in the "
                  "evidence (PSI <0.10 stable, 0.10-0.25 warning, >0.25 drift; AUC drop >0.05 red; A/E outside "
                  "0.75-1.25 recalibrate). Copy score_psi from the evidence; if it is null, report null (never a placeholder). "
                  "You cannot deploy or promote models.")


def run_monitoring(ev: dict[str, Any], gw: LLMGateway) -> AgentOutcome[MonitoringReport]:
    return run_agent("monitoring", gw, MONITOR_SYSTEM, ev, MonitoringReport, monitoring_deterministic,
                     [monitoring_validators])
