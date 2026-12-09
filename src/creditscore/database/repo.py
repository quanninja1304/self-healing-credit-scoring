"""Repository: the only write path to the database. Includes the hash-chained audit log."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import threading
from typing import Any

from sqlalchemy import select

from creditscore.database.models import (ActionExecution, AgentRun, Application, Approval, AuditLog, Decision,
                                         Incident, Prediction, PromotedRule, session_factory)

GENESIS = "0" * 64
_lock = threading.Lock()


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))


def _hash(prev: str, at: str, actor: str, event: str, subject: str, payload: dict) -> str:
    return hashlib.sha256(_canon([prev, at, actor, event, subject, payload]).encode()).hexdigest()


class Store:
    def __init__(self, url: str | None = None):
        self.Session = session_factory(url)

    # ---- audit (append-only, tamper-evident) -------------------------------------------------------
    def audit(self, actor: str, event: str, subject: str, payload: dict[str, Any] | None = None) -> str:
        payload = json.loads(_canon(payload or {}))
        with _lock, self.Session() as s:
            last = s.execute(select(AuditLog).order_by(AuditLog.seq.desc()).limit(1)).scalar_one_or_none()
            prev = last.hash if last else GENESIS
            at = dt.datetime.now(dt.timezone.utc).isoformat()
            h = _hash(prev, at, actor, event, subject, payload)
            s.add(AuditLog(at=at, actor=actor, event=event, subject=subject, payload=payload, prev_hash=prev, hash=h))
            s.commit()
            return h

    def verify_audit_chain(self) -> dict[str, Any]:
        with self.Session() as s:
            rows = s.execute(select(AuditLog).order_by(AuditLog.seq)).scalars().all()
        prev = GENESIS
        for r in rows:
            if r.prev_hash != prev or _hash(prev, r.at, r.actor, r.event, r.subject, r.payload) != r.hash:
                return {"valid": False, "entries": len(rows), "broken_at_seq": r.seq}
            prev = r.hash
        return {"valid": True, "entries": len(rows), "head": prev}

    def audit_trail(self, subject: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        with self.Session() as s:
            q = select(AuditLog).order_by(AuditLog.seq.desc()).limit(limit)
            if subject:
                q = q.where(AuditLog.subject == subject)
            rows = s.execute(q).scalars().all()
        return [{"seq": r.seq, "at": r.at, "actor": r.actor, "event": r.event, "subject": r.subject,
                 "payload": r.payload, "hash": r.hash[:16]} for r in reversed(rows)]

    # ---- applications / predictions / decisions --------------------------------------------------
    def save_application(self, app_id: str, client_id: int, payload: dict[str, Any]) -> None:
        h = hashlib.sha256(_canon(payload).encode()).hexdigest()
        with self.Session() as s:
            s.merge(Application(id=app_id, client_id=client_id, payload=payload, payload_hash=h))
            s.commit()

    def set_application_status(self, app_id: str, status: str) -> None:
        with self.Session() as s:
            a = s.get(Application, app_id)
            if a:
                a.status = status
                s.commit()

    def save_prediction(self, app_id: str, **kw: Any) -> None:
        with self.Session() as s:
            s.add(Prediction(application_id=app_id, **kw)); s.commit()

    def save_decision(self, app_id: str, policy_version: str, outcome: str, detail: dict[str, Any]) -> None:
        with self.Session() as s:
            s.add(Decision(application_id=app_id, policy_version=policy_version, outcome=outcome, detail=detail))
            s.commit()

    def record_review(self, app_id: str, reviewer: str, final_outcome: str, comment: str) -> dict[str, Any]:
        with self.Session() as s:
            d = s.execute(select(Decision).where(Decision.application_id == app_id)
                          .order_by(Decision.id.desc())).scalars().first()
            if d is None:
                raise KeyError(app_id)
            if d.outcome != "MANUAL_REVIEW":
                raise ValueError(f"application {app_id} is not in manual review (outcome={d.outcome})")
            if d.final_outcome is not None:
                raise ValueError("review already recorded")
            d.final_outcome = final_outcome
            s.add(Approval(subject_type="application", subject_id=app_id, approver=reviewer,
                           decision=final_outcome, comment=comment))
            s.commit()
        self.set_application_status(app_id, f"reviewed:{final_outcome}")
        return {"application_id": app_id, "final_outcome": final_outcome, "reviewer": reviewer}

    def pending_reviews(self) -> list[dict[str, Any]]:
        with self.Session() as s:
            rows = s.execute(select(Decision).where(Decision.outcome == "MANUAL_REVIEW",
                                                    Decision.final_outcome.is_(None))).scalars().all()
        return [{"application_id": r.application_id, "policy_version": r.policy_version,
                 "pd": r.detail.get("pd"), "rules": [t["rule_id"] for t in r.detail.get("triggered_rules", [])]}
                for r in rows]

    def get_application(self, app_id: str) -> dict[str, Any] | None:
        with self.Session() as s:
            a = s.get(Application, app_id)
            if a is None:
                return None
            p = s.execute(select(Prediction).where(Prediction.application_id == app_id)).scalars().first()
            d = s.execute(select(Decision).where(Decision.application_id == app_id)).scalars().first()
            runs = s.execute(select(AgentRun).where(AgentRun.subject_id == app_id)).scalars().all()
        return {"id": a.id, "status": a.status, "payload": a.payload,
                "prediction": None if p is None else {"pd": p.pd, "model_version": p.model_version,
                                                      "grade": p.grade, "score_points": p.score_points},
                "decision": None if d is None else {"outcome": d.outcome, "final_outcome": d.final_outcome,
                                                    **d.detail},
                "agent_runs": [{"agent": r.agent, "provider": r.provider, "valid": r.valid, "grounded": r.grounded,
                                "fallback_used": r.fallback_used, "output": r.output, "tool_calls": r.tool_calls}
                               for r in runs]}

    # ---- agents ------------------------------------------------------------------------------------
    def save_agent_run(self, **kw: Any) -> None:
        with self.Session() as s:
            s.add(AgentRun(**kw)); s.commit()

    def agent_runs(self, limit: int = 1000) -> list[dict[str, Any]]:
        with self.Session() as s:
            rows = s.execute(select(AgentRun).order_by(AgentRun.id.desc()).limit(limit)).scalars().all()
        return [{"workflow": r.workflow, "agent": r.agent, "provider": r.provider, "valid": r.valid,
                 "grounded": r.grounded, "fallback_used": r.fallback_used, "latency_ms": r.latency_ms,
                 "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "error": r.error,
                 "n_tool_calls": len(r.tool_calls or [])} for r in rows]

    # ---- incidents / memory --------------------------------------------------------------------------
    def save_incident(self, **kw: Any) -> None:
        with self.Session() as s:
            s.merge(Incident(**kw)); s.commit()

    def update_incident(self, incident_id: str, **kw: Any) -> None:
        with self.Session() as s:
            inc = s.get(Incident, incident_id)
            if inc is None:
                raise KeyError(incident_id)
            for k, v in kw.items():
                setattr(inc, k, v)
            s.commit()

    def get_incident(self, incident_id: str) -> dict[str, Any] | None:
        with self.Session() as s:
            i = s.get(Incident, incident_id)
        return None if i is None else _incident_dict(i)

    def incidents(self, status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self.Session() as s:
            q = select(Incident).order_by(Incident.created_at.desc()).limit(limit)
            if status:
                q = q.where(Incident.status == status)
            rows = s.execute(q).scalars().all()
        return [_incident_dict(i) for i in rows]

    def record_action(self, **kw: Any) -> None:
        with self.Session() as s:
            s.add(ActionExecution(**kw)); s.commit()

    def actions_today(self, action: str) -> int:
        start = dt.datetime.now(dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        with self.Session() as s:
            rows = s.execute(select(ActionExecution).where(ActionExecution.action == action,
                                                           ActionExecution.ok.is_(True))).scalars().all()
        return sum(1 for r in rows if (r.at if r.at.tzinfo else r.at.replace(tzinfo=dt.timezone.utc)) >= start)

    def record_approval(self, subject_type: str, subject_id: str, approver: str, decision: str, comment: str) -> None:
        with self.Session() as s:
            s.add(Approval(subject_type=subject_type, subject_id=subject_id, approver=approver,
                           decision=decision, comment=comment)); s.commit()

    def promoted_rules(self) -> dict[str, dict[str, Any]]:
        with self.Session() as s:
            rows = s.execute(select(PromotedRule)).scalars().all()
        return {r.signature: {"category": r.category, "actions": r.actions, "support": r.support} for r in rows}

    def promote_rule(self, signature: str, category: str, actions: list[Any], support: int) -> None:
        with self.Session() as s:
            s.merge(PromotedRule(signature=signature, category=category, actions=actions, support=support))
            s.commit()


def _incident_dict(i: Incident) -> dict[str, Any]:
    return {"id": i.id, "batch_id": i.batch_id, "signature": i.signature, "category": i.category,
            "severity": i.severity, "status": i.status, "resolved_by": i.resolved_by, "summary": i.summary,
            "evidence": i.evidence, "diagnosis": i.diagnosis, "plan": i.plan, "verification": i.verification,
            "provenance": i.provenance, "llm_calls": i.llm_calls, "created_at": str(i.created_at)}
