"""Feature Engineering Advisor (offline). Proposes; never changes the production feature list.

Tools: IV table, correlation scan, leakage scan (point-in-time lineage), candidate validation (CV AUC delta).
A proposal is 'validated_improves' only if a cross-validated experiment shows a gain above noise;
integration still requires a human-approved retraining run.
"""
from __future__ import annotations

import json
from typing import Any, Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from creditscore import config
from creditscore.agents.base import AgentOutcome, run_agent
from creditscore.agents.llm_gateway import LLMGateway
from creditscore.agents.schemas import FeatureProposal, FeatureReview
from creditscore.agents.tools import ScopedTools, ToolRegistry
from creditscore.data.contract import ACCOUNT_CONTRACT
from creditscore.features.engineering import FEATURES

OBSERVATION_COLUMNS = set(ACCOUNT_CONTRACT.feature_columns()) - {"sex", "marriage", "age"}

CANDIDATES: list[dict[str, Any]] = [
    {"name": "pay_to_limit_1", "formula": "pay_amt_1 / credit_limit", "uses": ["pay_amt_1", "credit_limit"],
     "fn": lambda a: a["pay_amt_1"] / a["credit_limit"], "rationale": "payment capacity relative to the line"},
    {"name": "outstanding_after_payment", "formula": "(bill_amt_1 - pay_amt_1) / credit_limit",
     "uses": ["bill_amt_1", "pay_amt_1", "credit_limit"],
     "fn": lambda a: (a["bill_amt_1"] - a["pay_amt_1"]) / a["credit_limit"], "rationale": "revolving balance pressure"},
    {"name": "delay_x_util", "formula": "max(pay_status_1, 0) * bill_amt_1 / credit_limit",
     "uses": ["pay_status_1", "bill_amt_1", "credit_limit"],
     "fn": lambda a: a["pay_status_1"].clip(lower=0) * a["bill_amt_1"] / a["credit_limit"],
     "rationale": "interaction: delinquent and highly utilised"},
    {"name": "next_month_default_flag", "formula": "default_next_month (control: leakage)",
     "uses": ["default_next_month"], "fn": lambda a: a["default_next_month"],
     "rationale": "deliberately leaky control proposal to test the leakage guard"},
]


def _cv_auc(X: pd.DataFrame, y: pd.Series, seed: int) -> np.ndarray:
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=100,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbosity=-1)
    return cross_val_score(m, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=seed), scoring="roc_auc")


def build_feature_tools(seed: int = config.SEED) -> ToolRegistry:
    proc = config.path("processed")
    train = pd.read_parquet(proc / "train.parquet")
    acc = pd.read_parquet(proc / "train_accounts.parquet")
    reg = ToolRegistry()

    @reg.register("iv_table", "Information value per feature (train split)")
    def iv_table() -> list[dict[str, Any]]:
        return json.loads((config.path("reports") / "feature_iv.json").read_text())

    @reg.register("correlation_scan", "Feature pairs with |Spearman rho| above a threshold")
    def correlation_scan(threshold: float = 0.9) -> list[dict[str, Any]]:
        c = train[FEATURES].corr(method="spearman").abs()
        out = []
        for i, a in enumerate(FEATURES):
            for b in FEATURES[i + 1:]:
                if c.loc[a, b] > threshold:
                    out.append({"a": a, "b": b, "rho": round(float(c.loc[a, b]), 3)})
        return out

    @reg.register("leakage_scan", "Point-in-time check of a candidate's source columns")
    def leakage_scan(name: str) -> dict[str, Any]:
        cand = next(c for c in CANDIDATES if c["name"] == name)
        outside = [u for u in cand["uses"] if u not in OBSERVATION_COLUMNS]
        return {"candidate": name, "uses": cand["uses"], "outside_observation_window": outside, "leaky": bool(outside)}

    @reg.register("validate_candidate", "3-fold CV AUC with vs without the candidate (LightGBM, fixed params)")
    def validate_candidate(name: str) -> dict[str, Any]:
        cand = next(c for c in CANDIDATES if c["name"] == name)
        y = train[config.TARGET]
        base = _cv_auc(train[FEATURES], y, seed)
        Xc = train[FEATURES].copy()
        Xc[name] = cand["fn"](acc).to_numpy()
        new = _cv_auc(Xc, y, seed)
        d = new - base
        return {"candidate": name, "base_auc": round(float(base.mean()), 5), "with_auc": round(float(new.mean()), 5),
                "delta": round(float(d.mean()), 5), "delta_fold_std": round(float(d.std()), 5),
                "improves": bool(d.mean() > 0 and d.mean() > d.std())}

    return reg


def feature_deterministic(ev: dict[str, Any]) -> FeatureReview:
    props = []
    for c in ev["candidates"]:
        if c["leakage"]["leaky"]:
            status, delta = "rejected_leakage", None
            leak = f"uses {c['leakage']['outside_observation_window']} which is not available at decision time"
        else:
            v = c["validation"]
            status = "validated_improves" if v["improves"] else "validated_no_gain"
            delta, leak = v["delta"], "all source columns inside the observation window"
        props.append(FeatureProposal(name=c["feature"], formula=c["formula"], rationale=c["rationale"],
                                     leakage_check=leak, status=status, cv_auc_delta=delta))
    red = [f"{p['a']} ~ {p['b']} (rho {p['rho']})" for p in ev["correlated_pairs"]]
    low = [r["feature"] for r in ev["iv"] if r["iv"] < config.settings()["features"]["iv_min"]]
    n_imp = sum(p.status == "validated_improves" for p in props)
    return FeatureReview(redundant_pairs=red, low_value_features=low,
                         leakage_findings=[p.name for p in props if p.status == "rejected_leakage"],
                         proposals=props,
                         summary=f"{len(props)} candidates reviewed, {n_imp} improved CV AUC beyond fold noise; "
                                 f"{len(low)} low-IV features and {len(red)} highly correlated pairs flagged. No change "
                                 "is applied to production features without a human-approved retraining run.")


def feature_validators(out: FeatureReview, ev: dict[str, Any]) -> list[str]:
    leaky = {c["feature"] for c in ev["candidates"] if c["leakage"]["leaky"]}
    bad = [p.name for p in out.proposals if p.name in leaky and p.status != "rejected_leakage"]
    return [f"leaky candidate not rejected: {bad}"] if bad else []


FEATURE_SYSTEM = ("Role: feature engineering advisor. Summarise redundancy, low-value features and candidate "
                  "proposals using the tool results. Any candidate flagged leaky must be rejected. You cannot add "
                  "features to production.")


def run_feature_review(gw: LLMGateway | None = None, fn: Callable | None = None) -> AgentOutcome[FeatureReview]:
    reg = build_feature_tools()
    tools = ScopedTools(reg, "feature_advisor", frozenset({"iv_table", "correlation_scan", "leakage_scan",
                                                            "validate_candidate"}))
    cands = []
    for c in CANDIDATES:
        leak = tools.call("leakage_scan", name=c["name"])
        val = None if leak["leaky"] else tools.call("validate_candidate", name=c["name"])
        cands.append({"feature": c["name"], "formula": c["formula"], "rationale": c["rationale"], "leakage": leak,
                      "validation": val})
    ev = {"iv": tools.call("iv_table"), "correlated_pairs": tools.call("correlation_scan", threshold=0.9),
          "candidates": cands}
    out = run_agent("feature_advisor", gw or LLMGateway(), FEATURE_SYSTEM, ev, FeatureReview, feature_deterministic,
                    [feature_validators], [c.as_dict() for c in tools.calls])
    (config.path("reports") / "feature_review.json").write_text(
        json.dumps({"review": out.output.model_dump(), "valid": out.valid, "grounded": out.grounded,
                    "grounding": out.grounding, "tool_calls": out.tool_calls}, indent=2, default=str))
    return out
