"""Deterministic, versioned credit decision engine (the only component that produces a decision).

Order of evaluation: knock-out rules -> PD bands -> expected-loss appetite -> manual-review triggers.
Agents may add an escalation flag (MR5) but cannot remove a trigger, change the PD or approve.
"""
from __future__ import annotations

import operator
from typing import Any

from creditscore import config
from creditscore.decision.schemas import CreditApplication, DecisionResult, ReasonCode, TriggeredRule
from creditscore.models.predict import ScoreResult

_OPS = {">=": operator.ge, ">": operator.gt, "<=": operator.le, "<": operator.lt, "==": operator.eq}


def grade_for(pd_: float, policy: dict[str, Any] | None = None) -> str:
    policy = policy or config.policy()
    for g in policy["risk_grades"]:
        if pd_ <= g["max_pd"]:
            return g["grade"]
    return policy["risk_grades"][-1]["grade"]


def decide(app: CreditApplication, score: ScoreResult, data_quality_flags: list[str] | None = None,
           agent_escalations: list[str] | None = None, policy: dict[str, Any] | None = None) -> DecisionResult:
    pol = policy or config.policy()
    th = pol["thresholds"]
    rules: list[TriggeredRule] = []
    # Policy facts come from the raw application, not from (winsorised) model features.
    feats = {"pay_status_1": app.pay_status_1, "utilization_1": app.bill_amt_1 / app.credit_limit,
             "max_delay_6m": max(0, *(getattr(app, f"pay_status_{m}") for m in range(1, 7)))}
    pd_ = score.pd

    # 1. knock-outs
    for ko in pol["knock_out_rules"]:
        val = feats.get(ko["field"])
        if val is not None and _OPS[ko["op"]](val, ko["value"]):
            rules.append(TriggeredRule(rule_id=ko["id"], effect="REJECT", description=ko["description"],
                                       evidence={ko["field"]: val, "threshold": f"{ko['op']} {ko['value']}"}))

    # 2. expected loss on the increment: EAD = CCF * increment (undrawn), LGD from policy
    increment = app.requested_limit - app.credit_limit
    el_cfg = pol["expected_loss"]
    ead_inc = el_cfg["ccf"] * increment
    el_inc = pd_ * el_cfg["lgd"] * ead_inc
    el_ratio = el_inc / increment

    # 3. PD bands
    if pd_ >= th["reject_min_pd"]:
        rules.append(TriggeredRule(rule_id="PD_REJECT_BAND", effect="REJECT",
                                   description=f"PD at or above reject threshold {th['reject_min_pd']}",
                                   evidence={"pd": pd_}))
    elif pd_ > th["approve_max_pd"]:
        rules.append(TriggeredRule(rule_id="PD_REVIEW_BAND", effect="MANUAL_REVIEW",
                                   description=f"PD between {th['approve_max_pd']} and {th['reject_min_pd']}",
                                   evidence={"pd": pd_}))

    # 4. manual-review triggers
    band = th["near_threshold_band"]
    for t in (th["approve_max_pd"], th["reject_min_pd"]):
        if abs(pd_ - t) <= band:
            rules.append(TriggeredRule(rule_id="MR1_NEAR_THRESHOLD", effect="MANUAL_REVIEW",
                                       description=f"PD within {band} of threshold {t}", evidence={"pd": pd_, "threshold": t}))
    for f in data_quality_flags or []:
        rules.append(TriggeredRule(rule_id="MR2_DATA_QUALITY_FLAG", effect="MANUAL_REVIEW",
                                   description="Input data-quality flag", evidence={"flag": f}))
    if score.ood_flags:
        rules.append(TriggeredRule(rule_id="MR3_OUT_OF_DISTRIBUTION", effect="MANUAL_REVIEW",
                                   description="Input outside the model's training distribution",
                                   evidence={"features": [o["feature"] for o in score.ood_flags]}))
    lim = pol["limits"]
    if increment > lim["max_auto_increase"] or increment > lim["max_increase_ratio"] * app.credit_limit:
        rules.append(TriggeredRule(rule_id="MR4_LARGE_INCREASE", effect="MANUAL_REVIEW",
                                   description="Requested increment above auto-approval limits",
                                   evidence={"increment": increment, "max_auto_increase": lim["max_auto_increase"],
                                             "max_ratio": lim["max_increase_ratio"]}))
    for e in agent_escalations or []:
        rules.append(TriggeredRule(rule_id="MR5_AGENT_ESCALATION", effect="MANUAL_REVIEW",
                                   description="Escalated by an assistant agent for human review", evidence={"reason": e}))
    if el_ratio > th["max_el_ratio"]:
        rules.append(TriggeredRule(rule_id="MR6_EL_ABOVE_APPETITE", effect="MANUAL_REVIEW",
                                   description=f"EL/increment above appetite {th['max_el_ratio']}",
                                   evidence={"el_ratio": round(el_ratio, 5)}))

    effects = {r.effect for r in rules}
    outcome = "REJECT" if "REJECT" in effects else "MANUAL_REVIEW" if "MANUAL_REVIEW" in effects else "APPROVE"
    reasons: list[ReasonCode] = []
    if outcome != "APPROVE":
        for d in score.explanation.get("top_risk_drivers", [])[: pol["reason_code_count"]]:
            reasons.append(ReasonCode(feature=d["feature"], reason=d["reason"], contribution=round(d["shap"], 4)))
    return DecisionResult(
        outcome=outcome, policy_version=pol["version"], model_version=score.model_version, pd=pd_,
        grade=grade_for(pd_, pol), score_points=score.score_points, triggered_rules=rules, reason_codes=reasons,
        increment=increment, ead_increment=ead_inc, expected_loss_increment=round(el_inc, 2),
        el_ratio=round(el_ratio, 6), approved_limit=app.requested_limit if outcome == "APPROVE" else app.credit_limit,
        requires_human=outcome == "MANUAL_REVIEW")
