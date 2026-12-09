"""FastAPI service: scoring + agent workflows + monitoring + governance endpoints."""
from __future__ import annotations

import io
import json
import threading
import time
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, ValidationError

from creditscore import config
from creditscore.agents.llm_gateway import LLMGateway
from creditscore.data.validation import validate
from creditscore.database.repo import Store
from creditscore.decision.schemas import CreditApplication
from creditscore.logging_utils import get_logger
from creditscore.models.predict import ScoringService
from creditscore.models.registry import load_card, read_registry
from creditscore.monitoring.faults import SCENARIOS, make_batch
from creditscore.orchestration.credit_workflow import CreditAssessmentWorkflow, result_view
from creditscore.orchestration.healing_workflow import SelfHealingWorkflow, healing_view

log = get_logger("api")
app = FastAPI(title="Agentic Credit Scoring API", version="1.0.0",
              description="PD model + deterministic policy + guarded agents. Decisions are made by the versioned "
                          "policy; agents explain, monitor and escalate.")


class Services:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.store = Store()
        self.gateway = LLMGateway()
        self._scorer: ScoringService | None = None
        self.paused: dict[str, dict[str, Any]] = {}   # incident_id -> paused healing state (in-process)
        self.pipeline_job: dict[str, Any] = {"status": "idle"}

    @property
    def scorer(self) -> ScoringService:
        with self._lock:
            if self._scorer is None:
                try:
                    self._scorer = ScoringService()
                except FileNotFoundError as exc:
                    raise HTTPException(503, f"no trained model: {exc}") from exc
            return self._scorer

    def reload(self) -> None:
        with self._lock:
            self._scorer = None

    def credit_wf(self) -> CreditAssessmentWorkflow:
        return CreditAssessmentWorkflow(self.scorer, self.store, self.gateway)

    def healing_wf(self) -> SelfHealingWorkflow:
        return SelfHealingWorkflow(self.scorer, self.store, self.gateway)


svc = Services()


# ---------------------------------------------------------------------------------------------- system
@app.get("/health")
def health() -> dict[str, Any]:
    reg = read_registry()
    return {"status": "ok", "champion": reg.get("champion"), "llm_provider": svc.gateway.provider,
            "database": config.settings()["database"]["url"].split("://")[0]}


@app.get("/model")
def model_info() -> dict[str, Any]:
    try:
        card = load_card()
    except Exception as exc:
        raise HTTPException(503, f"no model card: {exc}") from exc
    rp = config.path("reports") / "model_report.json"
    rep = json.loads(rp.read_text()) if rp.exists() else {}
    return {"card": card, "registry": read_registry(),
            "comparison": [{k: v for k, v in c.items() if k != "calibration_candidates"} for c in rep.get("comparison", [])],
            "selection": rep.get("selection"), "champion_test_metrics": rep.get("champion_test_metrics"),
            "global_importance": rep.get("global_importance", [])[:15], "fairness": rep.get("fairness"),
            "stability": rep.get("stability"), "stress_tests": rep.get("stress_tests"),
            "protected_attribute_ablation": rep.get("protected_attribute_ablation"),
            "supplementary_german": rep.get("supplementary_german"),
            "significance_test_vs_scorecard": rep.get("significance_test_vs_scorecard")}


# ---------------------------------------------------------------------------------------------- data
class QualityRequest(BaseModel):
    source: Literal["raw", "test_accounts", "csv"] = "raw"
    csv_text: str | None = Field(default=None, description="CSV content with canonical column names")
    max_rows: int = Field(default=50_000, le=200_000)


@app.post("/data/quality")
def data_quality(req: QualityRequest) -> dict[str, Any]:
    if req.source == "csv":
        if not req.csv_text:
            raise HTTPException(422, "csv_text required for source=csv")
        try:
            df = pd.read_csv(io.StringIO(req.csv_text), nrows=req.max_rows)
        except Exception as exc:
            raise HTTPException(422, f"unparseable CSV: {exc}") from exc
    elif req.source == "raw":
        df = pd.read_parquet(config.path("raw") / "accounts.parquet")
    else:
        df = pd.read_parquet(config.path("processed") / "test_accounts.parquet")
    rep = validate(df.head(req.max_rows), dataset=req.source, require_target="default_next_month" in df.columns)
    return {"summary": rep.summary(), "failed_checks": [c.model_dump() for c in rep.failed],
            "profile": rep.profile, "n_checks": len(rep.checks)}


@app.get("/data/reports")
def data_reports() -> dict[str, Any]:
    r = config.path("reports")
    out = {}
    for name in ("data_quality_raw", "data_quality_clean", "cleaning_log", "feature_iv", "feature_review"):
        p = r / f"{name}.json"
        out[name] = json.loads(p.read_text()) if p.exists() else None
    mp = config.path("processed") / "manifest.json"
    out["feature_manifest"] = json.loads(mp.read_text()) if mp.exists() else None
    return out


@app.post("/features/review")
def feature_review() -> dict[str, Any]:
    from creditscore.agents.feature_agent import run_feature_review
    out = run_feature_review(svc.gateway)
    svc.store.save_agent_run(**out.record("feature_review", "train"))
    return {"review": out.output.model_dump(), "valid": out.valid, "grounded": out.grounded,
            "tool_calls": out.tool_calls, "provider": out.provider}


class PipelineRequest(BaseModel):
    fast: bool = True
    approver: str = "model-owner (development sign-off)"


def _run_pipeline(fast: bool, approver: str) -> None:
    from creditscore.pipelines import data_pipeline, train_pipeline
    svc.pipeline_job = {"status": "running", "started": time.time(), "fast": fast}
    try:
        d = data_pipeline.run()
        t = train_pipeline.run(fast=fast, approver=approver)
        svc.reload()
        svc.pipeline_job = {"status": "done", "data": d, "model_version": t["model_version"],
                            "selection": t["selection"], "duration_s": t["duration_s"]}
    except Exception as exc:  # surfaced to the caller, never swallowed silently
        log.exception("pipeline.failed")
        svc.pipeline_job = {"status": "failed", "error": repr(exc)}


@app.post("/pipeline/run")
def pipeline_run(req: PipelineRequest) -> dict[str, Any]:
    if svc.pipeline_job.get("status") == "running":
        raise HTTPException(409, "pipeline already running")
    threading.Thread(target=_run_pipeline, args=(req.fast, req.approver), daemon=True).start()
    return {"status": "started", "fast": req.fast}


@app.get("/pipeline/status")
def pipeline_status() -> dict[str, Any]:
    return svc.pipeline_job


# ---------------------------------------------------------------------------------------------- applications
@app.get("/samples/applications")
def sample_applications(n: int = Query(5, le=50), seed: int = 0) -> list[dict[str, Any]]:
    acc = pd.read_parquet(config.path("processed") / "test_accounts.parquet").sample(n, random_state=seed)
    out = []
    for _, r in acc.iterrows():
        rec = {k: r[k] for k in CreditApplication.model_fields if k in r.index}
        rec = {k: (int(v) if k in ("client_id", "education", "sex", "marriage", "age") or k.startswith("pay_status")
                   else float(v)) for k, v in rec.items()}
        rec["requested_limit"] = round(rec["credit_limit"] * 1.5, -3)
        out.append({"application": rec, "observed_outcome_for_demo": int(r[config.TARGET])})
    return out


@app.post("/applications/score")
def score_application(app_in: dict[str, Any]) -> dict[str, Any]:
    try:
        application = CreditApplication(**app_in)
    except ValidationError as exc:
        raise HTTPException(422, json.loads(exc.json())) from exc
    state = svc.credit_wf().run(application)
    return result_view(state)


@app.get("/applications/{app_id}")
def get_application(app_id: str) -> dict[str, Any]:
    a = svc.store.get_application(app_id)
    if a is None:
        raise HTTPException(404, "not found")
    a["audit"] = svc.store.audit_trail(app_id)
    return a


@app.get("/reviews/pending")
def pending_reviews() -> list[dict[str, Any]]:
    return svc.store.pending_reviews()


class ReviewRequest(BaseModel):
    reviewer: str = Field(min_length=2)
    final_outcome: Literal["APPROVE", "REJECT"]
    comment: str = Field(min_length=3)


@app.post("/reviews/{app_id}")
def submit_review(app_id: str, req: ReviewRequest) -> dict[str, Any]:
    if req.reviewer.lower().startswith(("agent", "auto", "system")):
        raise HTTPException(403, "reviews must be made by a named human")
    try:
        out = svc.store.record_review(app_id, req.reviewer, req.final_outcome, req.comment)
    except KeyError as exc:
        raise HTTPException(404, "no decision for application") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    svc.store.audit(f"human:{req.reviewer}", "review.recorded", app_id, {"final_outcome": req.final_outcome,
                                                                         "comment": req.comment})
    return out


# ---------------------------------------------------------------------------------------------- monitoring
class MonitoringRequest(BaseModel):
    scenario: str = "clean"
    seed: int = 0
    size: int = Field(default=2000, ge=50, le=6000)


@app.get("/monitoring/scenarios")
def scenarios() -> list[str]:
    return list(SCENARIOS)


@app.post("/monitoring/run")
def monitoring_run(req: MonitoringRequest) -> dict[str, Any]:
    if req.scenario not in SCENARIOS:
        raise HTTPException(422, f"unknown scenario; choose from {list(SCENARIOS)}")
    acc = pd.read_parquet(config.path("processed") / "test_accounts.parquet")
    batch, meta = make_batch(acc, req.scenario, req.size, req.seed)
    st = svc.healing_wf().run(batch, f"BATCH-{req.scenario}-{req.seed}-{int(time.time())}")
    if st.get("status") == "awaiting_approval":
        svc.paused[st["incident_id"]] = st
    return {"injected": meta, **healing_view(st)}


@app.get("/incidents")
def incidents(status: str | None = None) -> list[dict[str, Any]]:
    return svc.store.incidents(status)


@app.get("/incidents/{incident_id}")
def incident(incident_id: str) -> dict[str, Any]:
    i = svc.store.get_incident(incident_id)
    if i is None:
        raise HTTPException(404, "not found")
    i["audit"] = svc.store.audit_trail(incident_id)
    return i


class ApprovalRequest(BaseModel):
    approver: str = Field(min_length=2)
    decision: Literal["approve", "reject"]


@app.post("/incidents/{incident_id}/approve")
def approve_incident(incident_id: str, req: ApprovalRequest) -> dict[str, Any]:
    st = svc.paused.get(incident_id)
    if st is None:
        raise HTTPException(404, "no paused incident with that id (paused state is held in-process)")
    try:
        st = svc.healing_wf().resume(st, req.approver, req.decision)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    svc.paused.pop(incident_id, None)
    return healing_view(st)


@app.get("/rules/promoted")
def promoted_rules() -> dict[str, Any]:
    return svc.store.promoted_rules()


# ---------------------------------------------------------------------------------------------- governance
@app.get("/audit")
def audit(subject: str | None = None, limit: int = Query(200, le=2000)) -> list[dict[str, Any]]:
    return svc.store.audit_trail(subject, limit)


@app.get("/audit/verify")
def audit_verify() -> dict[str, Any]:
    return svc.store.verify_audit_chain()


@app.get("/agents/stats")
def agent_stats() -> dict[str, Any]:
    runs = svc.store.agent_runs(5000)
    if not runs:
        return {"runs": 0}
    df = pd.DataFrame(runs)
    g = df.groupby("agent").agg(runs=("agent", "size"), valid_rate=("valid", "mean"),
                                grounded_rate=("grounded", "mean"), fallback_rate=("fallback_used", "mean"),
                                p50_latency_ms=("latency_ms", "median"), input_tokens=("input_tokens", "sum"),
                                output_tokens=("output_tokens", "sum"))
    return {"runs": len(df), "by_agent": json.loads(g.reset_index().to_json(orient="records"))}
