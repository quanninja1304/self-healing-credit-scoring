"""Structured agent outputs (Pydantic). extra='forbid' -> strict JSON schemas for LLM structured output."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------- Loop A: application assessment ----------------------------------------------------
class EvidenceItem(_Strict):
    factor: str
    evidence: str = Field(description="Quote the evidence value this factor is based on")


class RiskAssessment(_Strict):
    summary: str
    risk_level: Literal["low", "moderate", "elevated", "high"]
    pd_reported: float = Field(description="Must equal the model PD in the evidence exactly")
    key_risk_factors: list[EvidenceItem]
    mitigating_factors: list[EvidenceItem]
    data_concerns: list[str]
    peer_comparison: str
    recommend_escalation: bool
    escalation_reason: str | None
    limitations: str


class DecisionReport(_Strict):
    outcome: Literal["APPROVE", "MANUAL_REVIEW", "REJECT"] = Field(description="Must equal the policy outcome")
    headline: str
    rationale: list[str]
    rule_citations: list[str] = Field(description="Policy rule ids, only from the evidence")
    adverse_action_reasons: list[str]
    human_review_required: bool
    reviewer_checklist: list[str]


# ---------------- Loop B: self-healing --------------------------------------------------------------
Category = Literal["schema_change", "type_corruption", "data_quality", "duplicate_records", "upstream_unit_change",
                   "unknown_category", "distribution_drift", "model_decay", "none"]


class TriageOutput(_Strict):
    category: Category
    severity: Literal["low", "medium", "high", "critical"]
    affected_columns: list[str]
    blast_radius: list[str] = Field(description="Downstream features/consumers affected (from lineage)")
    summary: str


class DiagnosisOutput(_Strict):
    root_cause: str
    confidence: float = Field(ge=0, le=1)
    evidence: list[str]
    similar_incidents: list[str]
    action_hints: list[str]


class PlannedAction(_Strict):
    action: str
    rationale: str


class PlanOutput(_Strict):
    actions: list[PlannedAction]
    escalate: bool
    escalation_summary: str | None


class VerificationOutput(_Strict):
    passed: bool
    checks_rerun: list[str]
    remaining_failures: list[str]
    summary: str


class MonitoringReport(_Strict):
    status: Literal["green", "amber", "red"]
    score_psi: float | None = Field(description="null when PSI could not be computed (e.g. batch not scoreable)")
    psi_status: str
    top_drifted_features: list[str]
    auc: float | None
    auc_drop: float | None
    ae_ratio: float | None
    recommendation: Literal["none", "monitor", "investigate", "recalibrate", "retrain", "fix_pipeline"]
    narrative: str


class FeatureProposal(_Strict):
    name: str
    formula: str
    rationale: str
    leakage_check: str
    status: Literal["proposed", "validated_improves", "validated_no_gain", "rejected_leakage"]
    cv_auc_delta: float | None


class FeatureReview(_Strict):
    redundant_pairs: list[str]
    low_value_features: list[str]
    leakage_findings: list[str]
    proposals: list[FeatureProposal]
    summary: str
