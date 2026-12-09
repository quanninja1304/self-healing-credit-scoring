"""Streamlit demo UI. Talks to the FastAPI service only (no direct model access).

Run:  streamlit run ui/app.py   (API_URL env var, default http://localhost:8000)
"""
from __future__ import annotations

import json
import os

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
BLUE, ORANGE, RED, GRAY = "#257de0", "#f47230", "#ec4647", "#666666"   # validated reference palette slots

st.set_page_config(page_title="Agentic Credit Scoring", layout="wide")


def api(method: str, path: str, **kw):
    try:
        r = httpx.request(method, f"{API}{path}", timeout=600, **kw)
    except httpx.HTTPError as exc:
        st.error(f"API unreachable at {API}: {exc}")
        st.stop()
    if r.status_code >= 400:
        st.error(f"{r.status_code}: {r.text[:1500]}")
        return None
    return r.json()


def bar(df: pd.DataFrame, x: str, y: str, color: str = BLUE, title: str = "", fmt: str = ".3f"):
    c = alt.Chart(df, title=title).mark_bar(cornerRadiusEnd=4, color=color).encode(
        x=alt.X(f"{x}:Q", title=x), y=alt.Y(f"{y}:N", sort="-x", title=None),
        tooltip=[y, alt.Tooltip(x, format=fmt)])
    return c + c.mark_text(align="left", dx=3, color=GRAY).encode(text=alt.Text(f"{x}:Q", format=fmt))


health = api("GET", "/health") or {}
st.sidebar.title("Agentic Credit Scoring")
st.sidebar.caption(f"API: {API}")
st.sidebar.write({"champion model": health.get("champion"), "LLM provider": health.get("llm_provider"),
                  "database": health.get("database")})
if health.get("llm_provider") == "mock":
    st.sidebar.info("LLM provider = mock: agent text comes from deterministic evidence templates, not a language model.")

tabs = st.tabs(["1 · Data & quality", "2 · Features", "3 · Models", "4 · Score an application", "5 · Review queue",
                "6 · Monitoring & self-healing", "7 · Audit"])

# ---------------------------------------------------------------------------------------------- data
with tabs[0]:
    st.header("Data quality")
    st.write("Primary dataset: UCI *Default of Credit Card Clients* (Taiwan 2005, 30,000 accounts, CC BY 4.0).")
    src = st.radio("Dataset", ["raw", "test_accounts", "csv"], horizontal=True)
    csv_text = st.file_uploader("CSV with canonical columns", type="csv") if src == "csv" else None
    if st.button("Run data-contract validation"):
        body = {"source": src, "csv_text": csv_text.getvalue().decode() if csv_text else None}
        rep = api("POST", "/data/quality", json=body)
        if rep:
            st.subheader(f"Status: {rep['summary']['status']}  ·  {rep['summary']['errors']} errors, "
                         f"{rep['summary']['warnings']} warnings  ·  {rep['n_checks']} checks")
            st.code(rep["summary"]["signature"])
            st.dataframe(pd.DataFrame(rep["failed_checks"]), use_container_width=True)
            with st.expander("Column profile"):
                st.dataframe(pd.DataFrame(rep["profile"]).T, use_container_width=True)
    reps = api("GET", "/data/reports") or {}
    if reps.get("cleaning_log"):
        st.subheader("Cleaning rules applied (logged, reversible)")
        st.dataframe(pd.DataFrame(reps["cleaning_log"]["rules"]).drop(columns=["dropped_ids"], errors="ignore"))
    if reps.get("feature_manifest"):
        st.subheader("Processed splits")
        st.json(reps["feature_manifest"]["splits"])

# ---------------------------------------------------------------------------------------------- features
with tabs[1]:
    st.header("Feature engineering")
    reps = api("GET", "/data/reports") or {}
    if reps.get("feature_iv"):
        iv = pd.DataFrame(reps["feature_iv"])
        st.altair_chart(bar(iv, "iv", "feature", BLUE, "Information value (train split)", ".3f"), use_container_width=True)
        st.dataframe(iv, use_container_width=True)
    st.subheader("Feature Engineering Advisor agent")
    st.caption("Proposes candidates, checks point-in-time leakage, validates by CV. It cannot change production features.")
    if st.button("Run feature review"):
        with st.spinner("Running leakage scan and CV validation..."):
            fr = api("POST", "/features/review")
        if fr:
            st.write(fr["review"]["summary"])
            st.dataframe(pd.DataFrame(fr["review"]["proposals"]), use_container_width=True)
            st.write({"redundant pairs": fr["review"]["redundant_pairs"], "low IV": fr["review"]["low_value_features"]})
            with st.expander("Tool calls"):
                st.dataframe(pd.DataFrame(fr["tool_calls"]))

# ---------------------------------------------------------------------------------------------- models
with tabs[2]:
    st.header("Models")
    m = api("GET", "/model")
    if m:
        st.subheader("Comparison (test split; tuned/CV on train, calibrated on validation)")
        comp = pd.DataFrame(m["comparison"])
        st.dataframe(comp.style.format(precision=4), use_container_width=True)
        st.altair_chart(bar(comp, "test_auc", "model", BLUE, "Test ROC-AUC", ".4f"), use_container_width=True)
        st.write("**Selection:**", m["selection"]["rule"], "→", m["selection"]["champion"])
        tm = m["champion_test_metrics"]
        c = st.columns(6)
        for col, (k, lab) in zip(c, [("roc_auc", "AUC"), ("gini", "Gini"), ("ks", "KS"), ("pr_auc", "PR-AUC"),
                                     ("brier", "Brier"), ("oe_ratio", "O/E")]):
            col.metric(lab, f"{tm[k]:.4f}")
        st.caption(f"AUC 95% bootstrap CI: {tm['auc_95ci'][0]:.4f} – {tm['auc_95ci'][1]:.4f}")
        st.write("At cost-optimal threshold", tm["at_threshold"])
        cc = pd.DataFrame(tm["calibration_curve"])
        lim = float(max(cc.mean_pd.max(), cc.observed_rate.max()))
        diag = alt.Chart(pd.DataFrame({"x": [0, lim], "y": [0, lim]})).mark_line(color=GRAY, strokeDash=[4, 4]).encode(x="x", y="y")
        pts = alt.Chart(cc, title="Calibration (reliability) curve: test").mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=64, color=BLUE)).encode(
            x=alt.X("mean_pd:Q", title="Mean predicted PD"), y=alt.Y("observed_rate:Q", title="Observed default rate"),
            tooltip=[alt.Tooltip("mean_pd", format=".3f"), alt.Tooltip("observed_rate", format=".3f"), "n"])
        dec = pd.DataFrame(tm["deciles"])
        decc = alt.Chart(dec, title="Bad rate by risk decile (1 = riskiest)").mark_bar(cornerRadiusEnd=4, color=BLUE).encode(
            x=alt.X("decile:O"), y=alt.Y("bad_rate:Q", title="Observed default rate"),
            tooltip=["decile", alt.Tooltip("bad_rate", format=".3f"), "n"])
        l, r = st.columns(2)
        l.altair_chart(diag + pts, use_container_width=True)
        r.altair_chart(decc, use_container_width=True)
        gi = pd.DataFrame(m["global_importance"])
        st.altair_chart(bar(gi, "mean_abs_shap", "feature", BLUE, "Global importance (mean |SHAP|, test sample)"),
                        use_container_width=True)
        with st.expander("Fairness audit (protected attributes excluded from the model)"):
            for attr, rows in m["fairness"]["groups"].items():
                st.write(f"**{attr}**")
                st.dataframe(pd.DataFrame(rows).style.format(precision=3))
            st.write("Four-fifths flags:", m["fairness"]["air_flags"] or "none")
            st.write("Accuracy cost of excluding protected attributes:", m["protected_attribute_ablation"])
        with st.expander("Stability & stress tests"):
            st.write(m["stability"])
            st.dataframe(pd.DataFrame(m["stress_tests"]))
        with st.expander("Supplementary: German Credit replication"):
            st.write(m["supplementary_german"])
    st.subheader("Retrain")
    st.caption("Runs data pipeline + training (fast mode). Promotion is recorded with a named approver.")
    if st.button("Run pipeline (fast)"):
        st.write(api("POST", "/pipeline/run", json={"fast": True}))
    if st.button("Pipeline status"):
        st.write(api("GET", "/pipeline/status"))

# ---------------------------------------------------------------------------------------------- score
with tabs[3]:
    st.header("Credit-line increase application")
    samples = api("GET", "/samples/applications", params={"n": 8, "seed": 1}) or []
    labels = [f"client {s['application']['client_id']} · limit {s['application']['credit_limit']:,.0f} · "
              f"latest status {s['application']['pay_status_1']}" for s in samples]
    if samples:
        idx = st.selectbox("Sample application (test split)", range(len(samples)), format_func=lambda i: labels[i])
        app_json = st.text_area("Application JSON (editable)", json.dumps(samples[idx]["application"], indent=1), height=300)
        note = st.text_input("Applicant note (untrusted free text)", "")
        if st.button("Submit application", type="primary"):
            body = json.loads(app_json)
            if note:
                body["applicant_note"] = note
            res = api("POST", "/applications/score", json=body)
            if res and "model" in res:
                c = st.columns(5)
                c[0].metric("PD (1-month)", f"{res['model']['pd'] * 100:.2f}%")
                c[1].metric("Grade", res["model"]["grade"])
                c[2].metric("Score", res["model"]["score_points"])
                c[3].metric("Policy outcome", res["decision"]["outcome"])
                c[4].metric("End-to-end", f"{res['total_ms']:.0f} ms")
                st.caption("The ML model produces the PD. The versioned policy produces the decision. Agents explain and may only escalate.")
                st.subheader("Why: feature contributions (log-odds)")
                ex = res["model"]["explanation"]
                rows = [{"feature": d["feature"], "reason": d["reason"], "value": d["value"], "contribution": d["shap"]}
                        for d in ex.get("top_risk_drivers", []) + ex.get("top_mitigating", [])]
                if rows:
                    sd = pd.DataFrame(rows)
                    sd["direction"] = sd["contribution"].map(lambda v: "increases risk" if v > 0 else "decreases risk")
                    ch = alt.Chart(sd).mark_bar(cornerRadiusEnd=4).encode(
                        x=alt.X("contribution:Q", title="Contribution to log-odds of default"),
                        y=alt.Y("reason:N", sort="-x", title=None),
                        color=alt.Color("direction:N", scale=alt.Scale(domain=["increases risk", "decreases risk"],
                                                                       range=[RED, BLUE]), legend=alt.Legend(orient="top")),
                        tooltip=["feature", "value", alt.Tooltip("contribution", format=".3f")])
                    st.altair_chart(ch, use_container_width=True)
                    st.dataframe(sd, use_container_width=True)
                st.subheader("Policy rules triggered")
                st.dataframe(pd.DataFrame(res["decision"]["triggered_rules"]), use_container_width=True)
                st.write("Reason codes:", [r["reason"] for r in res["decision"]["reason_codes"]])
                for key, title in (("analyst", "Credit Risk Analyst agent"), ("report", "Decision Support agent")):
                    a = res["agents"][key]
                    st.subheader(title)
                    st.caption(f"provider={a['provider']} · schema valid={a['valid']} · grounded={a['grounded']} · "
                               f"fallback={a['fallback_used']} · numeric claims={a['grounding']['numeric_claims']}")
                    st.json(a["output"])
                    with st.expander("Tool calls"):
                        st.dataframe(pd.DataFrame(a["tool_calls"]))
                st.subheader("Processing trace")
                st.dataframe(pd.DataFrame(res["trace"]), use_container_width=True)
                st.session_state["last_app"] = res["application_id"]
                st.write("Application id:", res["application_id"])

# ---------------------------------------------------------------------------------------------- reviews
with tabs[4]:
    st.header("Manual review queue (human in the loop)")
    pend = api("GET", "/reviews/pending") or []
    st.dataframe(pd.DataFrame(pend), use_container_width=True)
    if pend:
        aid = st.selectbox("Application", [p["application_id"] for p in pend])
        reviewer = st.text_input("Reviewer name", "credit-officer-1")
        outcome = st.radio("Final outcome", ["APPROVE", "REJECT"], horizontal=True)
        comment = st.text_input("Comment (required)", "Reviewed statements and affordability")
        if st.button("Record review"):
            st.write(api("POST", f"/reviews/{aid}", json={"reviewer": reviewer, "final_outcome": outcome,
                                                          "comment": comment}))

# ---------------------------------------------------------------------------------------------- monitoring
with tabs[5]:
    st.header("Monitoring & guarded self-healing")
    st.caption("Paper loop: detect → triage → diagnose → plan → approve → remediate → verify → learn.")
    sc = api("GET", "/monitoring/scenarios") or ["clean"]
    c1, c2, c3 = st.columns(3)
    scenario = c1.selectbox("Injected fault scenario", sc)
    seed = c2.number_input("Seed", 0, 10_000, 0)
    size = c3.number_input("Batch size", 100, 6000, 2000)
    if st.button("Run monitoring on batch", type="primary"):
        v = api("POST", "/monitoring/run", json={"scenario": scenario, "seed": int(seed), "size": int(size)})
        if v:
            st.session_state["last_heal"] = v
    v = st.session_state.get("last_heal")
    if v:
        c = st.columns(4)
        c[0].metric("Status", v["status"])
        c[1].metric("Category", str(v["category"]))
        c[2].metric("Resolved by", str(v["resolved_by"]))
        c[3].metric("Agent/LLM calls", v["llm_calls"])
        st.write("Injected:", v["injected"])
        st.subheader("Monitoring report"); st.json(v["monitoring"])
        for k in ("triage", "diagnosis", "plan", "verification"):
            if v.get(k):
                st.subheader(k.capitalize()); st.json(v[k])
        if v["action_results"]:
            st.subheader("Executed actions"); st.dataframe(pd.DataFrame(v["action_results"]))
        if v["pending_approvals"]:
            st.warning(f"Awaiting human approval: {v['pending_approvals']}")
            approver = st.text_input("Approver name", "risk-officer-1")
            colA, colB = st.columns(2)
            if colA.button("Approve"):
                st.session_state["last_heal"] = {**v, **(api("POST", f"/incidents/{v['incident_id']}/approve",
                                                             json={"approver": approver, "decision": "approve"}) or {})}
                st.rerun()
            if colB.button("Reject"):
                st.write(api("POST", f"/incidents/{v['incident_id']}/approve", json={"approver": approver, "decision": "reject"}))
        if v.get("scoring"):
            st.subheader("Batch scoring after healing"); st.write(v["scoring"])
        with st.expander("Trace"):
            st.dataframe(pd.DataFrame(v["trace"]))
    st.subheader("Incident history (memory)")
    inc = api("GET", "/incidents") or []
    if inc:
        st.dataframe(pd.DataFrame(inc)[["id", "category", "severity", "status", "resolved_by", "provenance", "llm_calls",
                                        "signature", "created_at"]], use_container_width=True)
    st.subheader("Promoted deterministic rules")
    st.json(api("GET", "/rules/promoted") or {})
    st.subheader("Agent run statistics")
    st.json(api("GET", "/agents/stats") or {})

# ---------------------------------------------------------------------------------------------- audit
with tabs[6]:
    st.header("Audit trail (hash-chained, append-only)")
    st.write(api("GET", "/audit/verify"))
    subj = st.text_input("Filter by subject (application or incident id)", st.session_state.get("last_app", ""))
    st.dataframe(pd.DataFrame(api("GET", "/audit", params={"subject": subj or None, "limit": 300}) or []),
                 use_container_width=True)
