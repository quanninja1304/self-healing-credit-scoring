"""Loop B: guarded self-healing for scoring batches (paper §2.2 eight-stage loop, Fig. 3 layers 2-7).

detect -> (clean) score_batch
       -> open_incident -> [promoted rule?] rule_path ------------------------------+
                         -> triage -> diagnose -> plan (agents, LLM gateway) -------+-> approve
approve -> (pending human) PAUSE | remediate -> verify -> (remaining errors) retriage | learn -> score_batch/END
"""
from __future__ import annotations

import json
import time
import uuid
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from creditscore import config
from creditscore.agents import healing_agents as ha
from creditscore.agents.executor import GuardedExecutor, approval_requirement
from creditscore.agents.llm_gateway import LLMGateway
from creditscore.agents.memory import IncidentMemory
from creditscore.agents.tools import ScopedTools, ToolRegistry
from creditscore.data.cleaning import clean
from creditscore.data.validation import validate
from creditscore.database.repo import Store
from creditscore.features.engineering import FEATURES
from creditscore.features.lineage import blast_radius
from creditscore.models.predict import ScoringService
from creditscore.models.registry import load_card
from creditscore.monitoring.drift import csi_table, psi, psi_status
from creditscore.orchestration.graph import END, StateGraph

MAX_ITER = 3


@lru_cache(maxsize=1)
def _reference() -> dict[str, Any]:
    ref_dir = config.path("reference")
    profile = json.loads((ref_dir / "profile.json").read_text())
    raw_dq = json.loads((config.path("reports") / "data_quality_raw.json").read_text())
    accepted = {f"{c['check_id']}:{c['column'] or '*'}" for c in raw_dq["checks"]
                if not c["passed"] and c["severity"] == "warning"}
    train_feats = pd.read_parquet(config.path("processed") / "train.parquet")[FEATURES]
    return {"profile": profile, "accepted_warnings": accepted, "train_features": train_feats}


class SelfHealingWorkflow:
    def __init__(self, scorer: ScoringService, store: Store, gateway: LLMGateway | None = None):
        self.scorer, self.store = scorer, store
        self.gw = gateway or LLMGateway()
        self.memory = IncidentMemory(store)
        self.executor = GuardedExecutor(store)
        try:
            self.baseline_auc = float(load_card(scorer.version)["test_metrics"]["roc_auc"])
        except Exception:
            self.baseline_auc = None
        g = StateGraph("self_healing")
        for n in ("detect", "open_incident", "rule_path", "triage", "diagnose", "plan", "approve", "remediate",
                  "verify", "learn", "score_batch", "on_error"):
            g.add_node(n, getattr(self, n))
        g.entry, g.error_node = "detect", "on_error"
        g.add_conditional("detect", lambda s: "incident" if s["incident_needed"] else "clean",
                          {"incident": "open_incident", "clean": "score_batch"})
        g.add_conditional("open_incident", lambda s: "rule" if s.get("rule") else "agents",
                          {"rule": "rule_path", "agents": "triage"})
        g.add_edge("rule_path", "approve").add_edge("triage", "diagnose").add_edge("diagnose", "plan")
        g.add_edge("plan", "approve").add_edge("approve", "remediate").add_edge("remediate", "verify")
        g.add_conditional("verify", self._after_verify, {"retriage": "open_incident", "learn": "learn"})
        g.add_conditional("learn", lambda s: "score" if s["verified"] else "stop", {"score": "score_batch", "stop": END})
        g.add_edge("score_batch", END).add_edge("on_error", END)
        self.graph = g

    # ---------------------------------------------------------------------------------------- signals
    def _signals(self, batch: pd.DataFrame, batch_id: str) -> dict[str, Any]:
        ref = _reference()
        has_target = config.TARGET in batch.columns
        dq = validate(batch, dataset=batch_id, require_target=has_target, reference_profile=ref["profile"])
        failed = [c.model_dump() for c in dq.failed
                  if not (c.severity == "warning" and f"{c.check_id}:{c.column or '*'}" in ref["accepted_warnings"])]
        errors = [c for c in failed if c["severity"] == "error"]
        signals: dict[str, Any] = {"rows": len(batch), "dq_status": dq.status(), "failed_checks": failed,
                                   "signature_checks": sorted({f"{c['check_id']}:{c['column'] or '*'}" for c in errors}),
                                   "drift": {}, "performance": {}}
        if not errors and len(batch):
            cleaned, _ = clean(batch, drop_duplicates=False)
            X = self.scorer.featurize(cleaned)
            p = self.scorer.predict_pd(cleaned)
            sp = psi(self.scorer.bundle["reference_pd"], p)
            csi = csi_table(ref["train_features"], X, FEATURES)
            t = config.monitoring()
            drift = sp > t["psi"]["warning_max"] or any(r["csi"] > t["csi_feature_alert"] for r in csi[:5])
            signals["drift"] = {"score_psi": round(sp, 4), "psi_status": psi_status(sp), "drift": bool(drift),
                                "csi": csi[:8]}
            if has_target and self.baseline_auc is not None and batch[config.TARGET].nunique() == 2:
                y = batch[config.TARGET].to_numpy()
                auc = float(roc_auc_score(y, p))
                ae = float(y.mean() / p.mean())
                drop = self.baseline_auc - auc
                signals["performance"] = {"auc": round(auc, 4), "baseline_auc": round(self.baseline_auc, 4),
                                          "auc_drop": round(drop, 4), "ae_ratio": round(ae, 4),
                                          "decay": bool(drop > t["performance"]["auc_drop_red"]),
                                          "ae_out_of_range": bool(not t["calibration"]["ae_ratio_low"] <= ae <= t["calibration"]["ae_ratio_high"])}
        tags = list(signals["signature_checks"])
        if signals["performance"].get("decay"):
            tags.append("DECAY:auc")
        if signals["drift"].get("drift"):
            tags.append("DRIFT:population")
        signals["signature"] = "|".join(tags) or "clean"
        signals["categories"] = ha.categorize(signals)
        return signals

    # ---------------------------------------------------------------------------------------- nodes
    def detect(self, s: dict[str, Any]) -> dict[str, Any]:
        sig = self._signals(s["batch"], s["batch_id"])
        mon_ev = {"drift": sig["drift"] or {"psi_status": "unknown", "score_psi": None,
                                            "note": "batch not scoreable before remediation; PSI not computed"},
                  "performance": sig["performance"],
                  "thresholds": _thresholds(),
                  "pipeline_errors": sig["signature_checks"]}
        mon = None
        if sig["categories"] or sig["drift"].get("psi_status") == "warning":
            mon = ha.run_monitoring(mon_ev, self.gw)       # narrative only when something is off (P3)
            s["llm_calls"] = s.get("llm_calls", 0) + 1
        self.store.audit("monitor", "batch.checked", s["batch_id"], {"signature": sig["signature"], "rows": sig["rows"]})
        return {"signals": sig, "signals_initial": s.get("signals_initial", sig), "incident_needed": bool(sig["categories"]),
                "monitoring": mon.output.model_dump() if mon else ha.monitoring_deterministic(mon_ev).model_dump(),
                "agent_outcomes": ([mon] if mon else [])}

    def open_incident(self, s: dict[str, Any]) -> dict[str, Any]:
        sig = s["signals"]
        if "incident_id" not in s:
            iid = f"INC-{uuid.uuid4().hex[:10]}"
            self.store.save_incident(id=iid, batch_id=s["batch_id"], signature=sig["signature"],
                                     category=sig["categories"][0], severity="unknown", status="open",
                                     evidence={"signals": _compact(sig)}, llm_calls=0)
            self.store.audit("monitor", "incident.opened", iid, {"signature": sig["signature"]})
        else:
            iid = s["incident_id"]
        rules = self.store.promoted_rules()
        rule = rules.get(sig["signature"])
        return {"incident_id": iid, "rule": rule}

    def _investigate(self, s: dict[str, Any], category: str) -> tuple[dict[str, Any], list[dict]]:
        reg = ToolRegistry()
        reg.register("investigate", "Deterministic investigation for a category")(
            lambda category: ha.compute_evidence_for(category, s["batch"], s["signals"], _reference()))
        reg.register("similar_incidents", "Retrieve similar resolved incidents from memory")(
            lambda: self.memory.similar({"id": s["incident_id"], "signature": s["signals"]["signature"],
                                         "category": category, "evidence": {"affected_columns": s.get("affected", [])},
                                         "summary": ""}))
        tools = ScopedTools(reg, "diagnosis", frozenset({"investigate", "similar_incidents"}))
        inv = tools.call("investigate", category=category)
        sims = tools.call("similar_incidents")
        return {"investigation": inv, "similar_incidents": sims}, [c.as_dict() for c in tools.calls]

    def rule_path(self, s: dict[str, Any]) -> dict[str, Any]:
        """Deterministic tier: a promoted signature is resolved with zero agent/LLM calls."""
        rule = s["rule"]
        ev, _ = self._investigate(s, rule["category"])
        inv = ev["investigation"]
        plan = ha.PlanOutput(actions=[ha.PlannedAction(action=a, rationale="promoted rule") for a in rule["actions"]],
                             escalate=False, escalation_summary=None)
        self.store.update_incident(s["incident_id"], category=rule["category"], severity="known",
                                   diagnosis={"root_cause": ha.ROOT_CAUSE[rule["category"]], "by": "promoted_rule",
                                              "confidence": inv["confidence"]},
                                   plan=plan.model_dump())
        return {"category": rule["category"], "investigation": inv, "plan": plan, "confidence": inv["confidence"],
                "resolved_by": "rule"}

    def triage(self, s: dict[str, Any]) -> dict[str, Any]:
        sig = s["signals"]
        cols = sorted({c["column"] for c in sig["failed_checks"] if c["column"] and c["severity"] == "error"})
        ev = {"batch_id": s["batch_id"], "rows": sig["rows"], "categories": sig["categories"],
              "failed_checks": [{k: c[k] for k in ("check_id", "column", "severity", "affected_rows", "observed")}
                                for c in sig["failed_checks"]],
              "drift": {k: v for k, v in sig["drift"].items() if k != "csi"}, "performance": sig["performance"],
              "blast_radius": blast_radius(cols)}
        out = ha.run_triage(ev, self.gw, [])
        s["llm_calls"] = s.get("llm_calls", 0) + 1
        self.store.update_incident(s["incident_id"], category=out.output.category, severity=out.output.severity,
                                   summary=out.output.summary)
        return {"category": out.output.category, "affected": out.output.affected_columns, "triage": out.output,
                "agent_outcomes": s["agent_outcomes"] + [out], "resolved_by": "agent"}

    def diagnose(self, s: dict[str, Any]) -> dict[str, Any]:
        ev, calls = self._investigate(s, s["category"])
        ev["confidence_rule"] = {"tolerance": 0.05,
                                 "max_allowed_confidence": round(min(ev["investigation"]["confidence"] + 0.05, 1.0), 4)}
        out = ha.run_diagnosis(ev, self.gw, calls)
        s["llm_calls"] += 1
        self.store.update_incident(s["incident_id"], diagnosis=out.output.model_dump())
        return {"investigation": ev["investigation"], "similar": ev["similar_incidents"], "diagnosis": out.output,
                "confidence": out.output.confidence, "agent_outcomes": s["agent_outcomes"] + [out]}

    def plan(self, s: dict[str, Any]) -> dict[str, Any]:
        ev = {"investigation": s["investigation"], "diagnosis": s["diagnosis"].model_dump(),
              "allowed_actions": ha.ALLOWED_FOR_CATEGORY[s["category"]]}
        det = ha.planner_deterministic(ev)
        ev["recommended_plan"] = {"actions": [a.action for a in det.actions], "escalate": det.escalate}
        out = ha.run_planner(ev, self.gw, [])
        s["llm_calls"] += 1
        self.store.update_incident(s["incident_id"], plan=out.output.model_dump())
        return {"plan": out.output, "agent_outcomes": s["agent_outcomes"] + [out]}

    def approve(self, s: dict[str, Any]) -> dict[str, Any]:
        approvals = s.setdefault("approvals", {})
        pending = []
        for a in s["plan"].actions:
            req = approval_requirement(a.action, self.store)
            if req.auto:
                approvals.setdefault(a.action, "auto")
            elif a.action not in approvals:
                pending.append({"action": a.action, "risk": req.risk, "reason": req.reason})
        if pending:
            self.store.update_incident(s["incident_id"], status="awaiting_approval",
                                       evidence={"signals": _compact(s["signals"]), "pending_approvals": pending})
            self.store.audit("policy_gate", "approval.requested", s["incident_id"], {"pending": pending})
            return {"_pause": True, "pending_approvals": pending, "status": "awaiting_approval"}
        return {"pending_approvals": []}

    def remediate(self, s: dict[str, Any]) -> dict[str, Any]:
        batch, results, blocked = s["batch"], [], False
        for a in s["plan"].actions:
            appr = s["approvals"].get(a.action)
            try:
                params = ha.action_params(a.action, s["investigation"], s["incident_id"])
            except (KeyError, ValueError) as exc:   # never crash the loop on a plan/investigation mismatch
                res = {"action": a.action, "ok": False, "refused": f"parameters unavailable: {exc!r}"}
                self.store.record_action(incident_id=s["incident_id"], action=a.action, params={}, initiator="executor",
                                         approved_by=None, ok=False, result=res)
                self.store.audit("executor", "action.refused", s["incident_id"], res)
                results.append(res)
                continue
            batch, res = self.executor.execute(s["incident_id"], a.action, params, batch,
                                               initiator=f"executor:{s.get('resolved_by', 'agent')}",
                                               approved_by=None if appr in (None, "auto") else appr,
                                               diagnosis_confidence=float(s["confidence"]))
            results.append(res)
            blocked |= bool(res.get("blocked"))
        return {"batch": batch, "action_results": results, "blocked": blocked}

    def verify(self, s: dict[str, Any]) -> dict[str, Any]:
        s["iteration"] = s.get("iteration", 0) + 1
        prev = set(s["signals"]["signature_checks"])
        new = self._signals(s["batch"], s["batch_id"]) if len(s["batch"]) else {**s["signals"], "signature_checks": []}
        remaining = sorted(set(new["signature_checks"]))
        ev = {"category": s["category"], "checks_rerun": sorted(prev), "remaining_errors": remaining,
              "executed_ok": all(r["ok"] for r in s["action_results"]) if s["action_results"] else False,
              "blocked": s["blocked"],
              "category_has_data_remediation": s["category"] not in ("distribution_drift", "model_decay")}
        out = ha.run_verification(ev, self.gw)
        if s.get("resolved_by") != "rule":
            s["llm_calls"] += 1
        fixable_left = bool(remaining) and not s["blocked"] and s["iteration"] < MAX_ITER and \
            any(r["ok"] for r in s["action_results"])
        return {"verification": out.output, "verified": out.output.passed, "post_signals": new,
                "retriage": fixable_left, "agent_outcomes": s.get("agent_outcomes", []) + [out],
                **({"signals": new} if fixable_left else {})}

    def _after_verify(self, s: dict[str, Any]) -> str:
        if s["retriage"]:
            s["episodes"] = s.get("episodes", []) + [self._episode(s)]
            return "retriage"
        return "learn"

    def _episode(self, s: dict[str, Any]) -> dict[str, Any]:
        return {"category": s["category"], "actions": [r["action"] for r in s["action_results"]],
                "results": s["action_results"], "verified": s["verification"].passed}

    def learn(self, s: dict[str, Any]) -> dict[str, Any]:
        human = any(v not in ("auto",) for v in s.get("approvals", {}).values())
        status = "resolved" if s["verified"] else "escalated"
        sig = s["signals_initial"]["signature"]
        self.store.update_incident(
            s["incident_id"], status=status, resolved_by=s.get("resolved_by") if s["verified"] else None,
            signature=sig, verification={**s["verification"].model_dump(), "episodes": s.get("episodes", []) + [self._episode(s)]},
            plan={"actions": [{"action": r["action"], "ok": r["ok"]} for e in s.get("episodes", []) for r in e["results"]]
                  + [{"action": r["action"], "ok": r["ok"]} for r in s["action_results"]],
                  "escalate": s["plan"].escalate, "escalation_summary": s["plan"].escalation_summary},
            provenance=("human_confirmed" if human else "auto_verified") if s["verified"] else None,
            llm_calls=s.get("llm_calls", 0))
        promoted = self.memory.promote_patterns()
        self.store.audit("learner", "incident.closed", s["incident_id"], {"status": status, "promoted": promoted})
        return {"status": status, "promoted": promoted}

    def score_batch(self, s: dict[str, Any]) -> dict[str, Any]:
        b = s["batch"]
        if not len(b):
            return {"scoring": {"scored": 0}}
        cleaned, _ = clean(b, drop_duplicates=False)
        p = self.scorer.predict_pd(cleaned)
        out = {"scored": int(len(p)), "mean_pd": float(p.mean())}
        if config.TARGET in b.columns and b[config.TARGET].nunique() == 2:
            out["auc"] = float(roc_auc_score(b[config.TARGET], p))
        return {"scoring": out, "status": s.get("status") or "clean"}

    def on_error(self, s: dict[str, Any]) -> dict[str, Any]:
        err = s.get("_error", {})
        if s.get("incident_id"):
            self.store.update_incident(s["incident_id"], status="escalated", summary=f"workflow error: {err.get('error')}")
        self.store.audit("system", "healing.failed", s.get("batch_id", "?"), {"node": err.get("node"), "error": err.get("error")})
        return {"status": "error_escalated"}

    # ---------------------------------------------------------------------------------------- API
    def run(self, batch: pd.DataFrame, batch_id: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        st: dict[str, Any] = {"batch": batch, "batch_id": batch_id or f"BATCH-{uuid.uuid4().hex[:8]}", "llm_calls": 0,
                              "agent_outcomes": []}
        st = self.graph.run(st)
        if "signals" in st:
            st.setdefault("signals_initial", st["signals"])
        st["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return st

    def resume(self, state: dict[str, Any], approver: str, decision: str = "approve") -> dict[str, Any]:
        """Human approval gate: approve -> continue at remediate; reject -> escalate."""
        if not approver or approver.lower().startswith(("agent", "auto", "system")):
            raise PermissionError("approval requires a named human")
        iid = state["incident_id"]
        for p in state.get("pending_approvals", []):
            self.store.record_approval("incident_action", iid, approver, decision, p["action"])
            self.store.audit(f"human:{approver}", f"approval.{decision}", iid, {"action": p["action"]})
            if decision == "approve":
                state["approvals"][p["action"]] = approver
        if decision != "approve":
            self.store.update_incident(iid, status="rejected")
            state["status"] = "rejected"
            return state
        state = self.graph.run(state, start="remediate")
        return state


def _thresholds() -> dict[str, Any]:
    """Monitoring thresholds as evidence, so narratives can cite them (D-26)."""
    m = config.monitoring()
    return {"psi_stable_max": m["psi"]["stable_max"], "psi_warning_max": m["psi"]["warning_max"],
            "auc_drop_red": m["performance"]["auc_drop_red"],
            "ae_ratio_range": [m["calibration"]["ae_ratio_low"], m["calibration"]["ae_ratio_high"]]}


def _compact(sig: dict[str, Any]) -> dict[str, Any]:
    return {"signature": sig["signature"], "categories": sig["categories"], "rows": sig["rows"],
            "failed_checks": [{k: c[k] for k in ("check_id", "column", "severity", "affected_rows")} for c in sig["failed_checks"]][:30],
            "drift": {k: v for k, v in sig["drift"].items() if k != "csi"}, "performance": sig["performance"]}


def healing_view(st: dict[str, Any]) -> dict[str, Any]:
    v = {"batch_id": st["batch_id"], "status": st.get("status", "clean"), "incident_id": st.get("incident_id"),
         "signature": st.get("signals_initial", st.get("signals", {})).get("signature"),
         "category": st.get("category"), "resolved_by": st.get("resolved_by"), "llm_calls": st.get("llm_calls", 0),
         "monitoring": st.get("monitoring"), "pending_approvals": st.get("pending_approvals", []),
         "action_results": st.get("action_results", []), "scoring": st.get("scoring"),
         "verification": st["verification"].model_dump() if st.get("verification") else None,
         "plan": st["plan"].model_dump() if st.get("plan") else None,
         "diagnosis": st["diagnosis"].model_dump() if st.get("diagnosis") else None,
         "triage": st["triage"].model_dump() if st.get("triage") else None,
         "promoted": st.get("promoted", []), "trace": st.get("_trace", []), "total_ms": st.get("total_ms")}
    return json.loads(json.dumps(v, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)))
