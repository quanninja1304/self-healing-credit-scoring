"""Loop A: credit application assessment as an explicit state graph.

intake -> score -> policy -> risk_analyst -> (escalation? re-decide) -> decision_support
       -> route: MANUAL_REVIEW -> queue_review | else finalize -> persist (audit)
Errors at any node route to `fail_safe`, which forces MANUAL_REVIEW (never auto-approve on failure).
"""
from __future__ import annotations

import time
import uuid
from typing import Any

from creditscore.agents.credit_agents import CaseContext, run_decision_support, run_risk_analyst
from creditscore.agents.llm_gateway import LLMGateway
from creditscore.agents.redaction import scan_untrusted_text
from creditscore.database.repo import Store
from creditscore.decision.policy import decide
from creditscore.decision.schemas import CreditApplication
from creditscore.models.predict import ScoringService
from creditscore.orchestration.graph import END, StateGraph


class CreditAssessmentWorkflow:
    def __init__(self, scorer: ScoringService, store: Store, gateway: LLMGateway | None = None):
        self.scorer = scorer
        self.store = store
        self.gateway = gateway or LLMGateway()
        g = StateGraph("credit_assessment")
        g.add_node("intake", self.intake).add_node("score", self.score).add_node("policy", self.policy)
        g.add_node("risk_analyst", self.risk_analyst).add_node("re_decide", self.re_decide)
        g.add_node("decision_support", self.decision_support).add_node("queue_review", self.queue_review)
        g.add_node("finalize", self.finalize).add_node("persist", self.persist).add_node("fail_safe", self.fail_safe)
        g.entry, g.error_node = "intake", "fail_safe"
        g.add_edge("intake", "score").add_edge("score", "policy").add_edge("policy", "risk_analyst")
        g.add_conditional("risk_analyst", lambda s: "escalate" if s["needs_redecide"] else "ok",
                          {"escalate": "re_decide", "ok": "decision_support"})
        g.add_edge("re_decide", "decision_support")
        g.add_conditional("decision_support", lambda s: s["decision"].outcome,
                          {"MANUAL_REVIEW": "queue_review", "APPROVE": "finalize", "REJECT": "finalize"})
        g.add_edge("queue_review", "persist").add_edge("finalize", "persist").add_edge("persist", END)
        g.add_edge("fail_safe", END)
        self.graph = g

    # ---- nodes ---------------------------------------------------------------------------------------
    def intake(self, s: dict[str, Any]) -> dict[str, Any]:
        app: CreditApplication = s["application"]
        app_id = app.application_id or f"APP-{uuid.uuid4().hex[:12]}"
        flags = []
        if app.education in (0, 5, 6):
            flags.append(f"education code {app.education} is undocumented (mapped to 4=others)")
        text_scan = scan_untrusted_text(app.applicant_note)
        self.store.save_application(app_id, app.client_id, app.model_dump())
        self.store.audit("system", "application.received", app_id, {"client_id": app.client_id,
                                                                    "requested_limit": app.requested_limit})
        return {"application_id": app_id, "input_flags": {"data_quality_flags": flags, "untrusted_text": text_scan}}

    def score(self, s: dict[str, Any]) -> dict[str, Any]:
        res = self.scorer.score(s["application"].account_record())
        return {"score": res}

    def policy(self, s: dict[str, Any]) -> dict[str, Any]:
        d = decide(s["application"], s["score"], s["input_flags"]["data_quality_flags"])
        return {"decision": d, "initial_outcome": d.outcome}

    def risk_analyst(self, s: dict[str, Any]) -> dict[str, Any]:
        case = CaseContext(s["application_id"], s["score"], s["decision"], s["input_flags"])
        out = run_risk_analyst(case, self.gateway)
        needs = out.output.recommend_escalation and s["decision"].outcome == "APPROVE"
        return {"analyst": out, "needs_redecide": needs}

    def re_decide(self, s: dict[str, Any]) -> dict[str, Any]:
        """Agent escalation can only move APPROVE -> MANUAL_REVIEW, via the policy engine itself."""
        reason = s["analyst"].output.escalation_reason or "analyst escalation"
        d = decide(s["application"], s["score"], s["input_flags"]["data_quality_flags"], agent_escalations=[reason])
        return {"decision": d}

    def decision_support(self, s: dict[str, Any]) -> dict[str, Any]:
        case = CaseContext(s["application_id"], s["score"], s["decision"], s["input_flags"])
        return {"report": run_decision_support(case, self.gateway, s["analyst"].output)}

    def queue_review(self, s: dict[str, Any]) -> dict[str, Any]:
        self.store.set_application_status(s["application_id"], "pending_review")
        return {"status": "pending_review"}

    def finalize(self, s: dict[str, Any]) -> dict[str, Any]:
        st = "approved" if s["decision"].outcome == "APPROVE" else "rejected"
        self.store.set_application_status(s["application_id"], st)
        return {"status": st}

    def persist(self, s: dict[str, Any]) -> dict[str, Any]:
        app_id, sc, d = s["application_id"], s["score"], s["decision"]
        self.store.save_prediction(app_id, model_version=sc.model_version, pd=sc.pd, score_points=sc.score_points,
                                   grade=d.grade, explanation=sc.explanation, latency_ms=sc.latency_ms)
        self.store.save_decision(app_id, d.policy_version, d.outcome, d.model_dump())
        for key in ("analyst", "report"):
            self.store.save_agent_run(**s[key].record("credit_assessment", app_id))
        self.store.audit("model:" + sc.model_version, "prediction.made", app_id, {"pd": sc.pd, "grade": d.grade})
        self.store.audit("policy:" + d.policy_version, "decision.made", app_id,
                         {"outcome": d.outcome, "rules": [r.rule_id for r in d.triggered_rules]})
        for key in ("analyst", "report"):
            o = s[key]
            self.store.audit(f"agent:{o.agent}", "agent.report", app_id,
                             {"provider": o.provider, "valid": o.valid, "grounded": o.grounded,
                              "fallback_used": o.fallback_used, "tools": [c["tool"] for c in o.tool_calls]})
        return {}

    def fail_safe(self, s: dict[str, Any]) -> dict[str, Any]:
        app_id = s.get("application_id", "unknown")
        err = s.get("_error", {})
        if app_id != "unknown":
            self.store.set_application_status(app_id, "pending_review")
        self.store.audit("system", "workflow.failed", app_id, {"node": err.get("node"), "error": err.get("error")})
        return {"status": "pending_review", "failed": True}

    # ---- entry point ---------------------------------------------------------------------------------
    def run(self, application: CreditApplication) -> dict[str, Any]:
        t0 = time.perf_counter()
        state = self.graph.run({"application": application})
        state["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return state


def result_view(state: dict[str, Any]) -> dict[str, Any]:
    """JSON-serialisable summary of a workflow run (API response / UI)."""
    if state.get("failed"):
        return {"application_id": state.get("application_id"), "status": state["status"],
                "error": state.get("_error", {}).get("error"), "trace": state["_trace"]}
    sc, d = state["score"], state["decision"]
    return {
        "application_id": state["application_id"], "status": state["status"],
        "model": {"version": sc.model_version, "pd": sc.pd, "score_points": sc.score_points, "grade": d.grade,
                  "explanation": sc.explanation, "ood_flags": sc.ood_flags, "latency_ms": sc.latency_ms},
        "decision": d.model_dump(), "initial_outcome": state["initial_outcome"],
        "agents": {k: {"agent": state[k].agent, "provider": state[k].provider, "valid": state[k].valid,
                       "grounded": state[k].grounded, "fallback_used": state[k].fallback_used,
                       "violations": state[k].violations, "grounding": state[k].grounding,
                       "tool_calls": state[k].tool_calls, "output": state[k].output.model_dump(),
                       "latency_ms": state[k].latency_ms}
                   for k in ("analyst", "report")},
        "input_flags": state["input_flags"], "trace": state["_trace"], "total_ms": state["total_ms"]}
