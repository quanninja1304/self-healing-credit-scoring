# Engineering Design Document: Agentic Credit Scoring Platform

Status: Phase 1–2 output (research and system design). Written before implementation. Results from actual runs are in `docs/E2E_REPORT.md` and `reports/`.

---

## 0. Inputs reviewed

| Input | What it actually is | How it is used |
|---|---|---|
| `overview.md` (Vietnamese) | A body of knowledge on bank credit scoring: data distributions, Simpson's paradox, target definition (observation/performance window, label maturity), selection bias and reject inference, leakage vs overfitting, the 6-stage model lifecycle, MDD structure, calibration, stress testing, backtesting thresholds (PSI 0.10/0.25, AUC −0.05, A/E 0.75–1.25). | Treated as the business specification. Its thresholds become the default values in `configs/monitoring.yaml`. Its MDD structure is the template for `docs/MODEL_DEVELOPMENT_DOCUMENT.md`. |
| `agen_selfhelath.pdf` | Despite the filename, it is **not** about health. It is *Eshun et al., "Agentic Self-Healing for Data & AI Pipelines: An Affordable Vendor-Agnostic Architecture using Open-Source Software", arXiv:2608.01955 (Aug 2026), 19 pp.* | Technical reference for the agent architecture (Section 7). |

### 0.1 What the paper contributes (from the full text)

1. A comparison of 8 commercial AIOps/observability platforms. It is qualitative and based on vendor documentation.
2. A prescriptive (non-empirical) reference architecture, "Agentic Recovery and Incident Response", with:
   - an **8-stage self-healing loop**: detect → triage → diagnose → plan → approve → remediate → verify → learn (§2.2, Fig. 5);
   - **six principles**: P1 open interfaces; P2 the LLM is a swappable commodity behind a gateway; P3 *deterministic before generative*; P4 *guarded autonomy*, with a version-controlled action allowlist and risk tiers (Listing 1); P5 *memory is the moat*, an incident history used for retrieval-grounded diagnosis; P6 incremental adoption;
   - **seven layers**: estate, telemetry, incident memory, a deterministic policy engine plus four agents (triage, diagnosis, remediation planner, verification), approval and governance, guarded execution (allowlist, rate and blast-radius caps, reversible mechanisms, immutable audit log), and verification and learning, including **promoting recurring patterns into deterministic rules**;
   - **routing by conditional edges** on the triage classification in a "small state graph" ("LangGraph … or plain Python");
   - **redaction and data minimisation** before any LLM call;
   - a worked MLOps example in which model decay leads to a drift diagnosis and a retraining proposal, a human approves, and the system compares champion and challenger before a human promotes the model.
3. The paper explicitly states that it reports **no empirical evaluation** (§6 Limitations). It proposes measuring time to diagnosis, escalation rate and remediation precision. We adopt those metrics in our own fault-injection benchmark.

---

## 1. Research summary

The labels say how each claim is sourced: **[V]** means verified by a web search in this session. **[M]** means cited from domain knowledge and not re-verified in this session, so it should be checked before external use.

### 1.1 Credit scoring methodology
- **PD modelling.** Under Basel IRB, PD is a one-year probability of default per obligor grade. Default is defined as 90 days past due (DPD), or 180 DPD allowed for retail, or "unlikeliness to pay". PD for defaulted grades is 100%. Basel Framework CRE36 [V: bis.org CRE36; EBA GL/2016/07 default definition]. *Implication:* our dataset's target is a 1-month payment default, not a Basel default. We name it honestly (`default_next_month`) and do not present the PD as a regulatory 12-month PD.
- **LR vs ML.** Lessmann, Baesens, Seow & Thomas (2015, *EJOR* 247(1):124–136) benchmarked 41 classifiers on 8 credit datasets. Heterogeneous ensembles and boosting generally beat LR, but LR remains a strong, interpretable benchmark [V]. Gunnarsson et al. (2021, *EJOR* 295(1):292–305) found XGBoost the best performer and deep nets no better than shallow ones [V]. *Decision:* GBDT as the challenger, a WOE logistic scorecard as the regulatory-style benchmark, and no deep learning.
- **The dataset's original study.** Yeh & Lien (2009, *Expert Syst. Appl.* 36:2473–2480) introduced this 30,000-row Taiwan dataset and emphasised estimating the *real probability*, not just ranking [V]. That emphasis supports our focus on calibration.
- **Scorecards, WOE/IV, PDO scaling.** Siddiqi, *Credit Risk Scorecards* (Wiley, 2006) [M]. The IV thresholds (<0.02 useless, 0.02–0.1 weak, 0.1–0.3 medium, >0.3 strong) are a practitioner convention [M]. overview.md §6 requires IV/WOE documentation in the MDD.
- **Calibration.** Platt scaling (Platt, 1999) and isotonic regression; Niculescu-Mizil & Caruana (ICML 2005) show boosted trees are typically miscalibrated and benefit from calibration [M]. overview.md §8.1 requires O/E ratio, Brier score and a reliability diagram.

### 1.2 Explainability, fairness, regulation
- **SHAP.** Lundberg & Lee (NeurIPS 2017, arXiv:1705.07874) [V]. Exact TreeSHAP for tree ensembles (Lundberg et al., 2020) [M].
- **Adverse-action reasons.** CFPB Circular 2022-03: creditors using complex algorithms must still give *specific and accurate* principal reasons for adverse action. Circular 2023-03: sample checklist reasons are acceptable only if they are specific [V]. *Implication:* every Reject or Manual Review outcome carries machine-generated reason codes derived from SHAP, mapped to human-readable reasons.
- **EU AI Act.** Annex III 5(b) classifies AI systems that assess the creditworthiness or credit score of natural persons as **high-risk**, which brings human oversight and data governance obligations [V: ai-act-service-desk.ec.europa.eu; EBA AI Act mapping, Nov 2025].
- **Model risk management.** SR 11-7 (2011) defined effective challenge, model inventory and ongoing monitoring. **It was superseded in April 2026 by SR 26-2** [V: federalreserve.gov]. We follow the lifecycle in overview.md §5, which is consistent with both.
- **Fairness metrics.** Equal opportunity and equalized odds (Hardt, Price & Srebro, NeurIPS 2016) [M]. The adverse impact ratio uses the "four-fifths" heuristic (approval-rate ratio ≥ 0.8) [M]. *Decision:* protected attributes (SEX, MARRIAGE, AGE) are **excluded from model features** and used **only for fairness auditing**. We measure the accuracy cost of that exclusion.

### 1.3 Agentic AI in financial workflows
- ReAct (Yao et al., ICLR 2023) [M; cited by the paper as ref. 9]. Retrieval-grounded RCA (Chen et al., EuroSys 2024) [M; ref. 8]. These are the patterns the paper builds on.
- Our position, which is consistent with the paper's P3/P4 and with EU AI Act human oversight: **agents never produce or alter the PD and never make the credit decision.** The decision comes from a versioned deterministic policy. Agents contribute data diagnosis, evidence assembly, reporting, monitoring and the incident lifecycle.

### 1.4 Data-engineering technology
At 30,000 rows × 25 columns (about 5 MB), Spark, streaming and Airflow are **not justified**. A single-process, idempotent, file-based pipeline (pandas + parquet, with checksums and a lineage manifest) runs in seconds. Section 8 lists each technology accepted or rejected, with reasons.

---

## 2. Dataset strategy

| Dataset | Rows × cols | Target | History | Access / licence | Verdict |
|---|---|---|---|---|---|
| **UCI Default of Credit Card Clients (Taiwan, 2005)** | 30,000 × 23 features | default payment next month (22.1%) | 6 monthly snapshots (Apr–Sep 2005) of repayment status, bill amount and payment amount | Direct download, **CC BY 4.0** [V: UCI #350] | **Primary.** Reproducible without credentials, has real temporal behaviour, and contains real quality defects. |
| UCI Statlog German Credit | 1,000 × 20 | good/bad | none | Direct download, CC BY 4.0 | **Supplementary:** a robustness check of the model-comparison conclusions on application-type data. |
| Home Credit Default Risk (Kaggle) | ~307k × 122 + bureau, previous-application and instalment tables [M] | payment difficulties | rich relational history | **Needs a Kaggle account and acceptance of competition rules; no credentials on this machine** (HTTP 401 verified) | Best realism. Documented as the recommended upgrade path. Not redistributed via unofficial mirrors. |
| Give Me Some Credit (Kaggle) | 150k × 10 [M] | SeriousDlqin2yrs (90+ DPD within 2 yrs) [M] | aggregated counts only | Kaggle account required | Not used. |
| LendingClub | ~2M loans [M] | charged-off | loan-level | Unofficial mirrors; licence unclear | Not used because of licensing ambiguity. |

**Observed defects in the primary dataset** (measured, not assumed): EDUCATION codes {0, 5, 6} and MARRIAGE code {0} are undocumented; PAY_* uses undocumented codes −2 and 0; BILL_AMT can be negative (credit balance); there are 35 duplicate feature rows (excluding ID); PAY_1 is named `PAY_0`; there are no nulls. These real defects exercise the data-quality layer.

**Known limitations, accepted:** (1) it is a single cohort with no application date, so a true **out-of-time validation is impossible**, and we say so instead of faking it; (2) the horizon is 1 month; (3) it is an approved-population sample, so reject inference cannot be done (overview.md §3.2); (4) the data is from 2005.

---

## 3. Business problem definition

| Item | Definition |
|---|---|
| Institution | A consumer credit-card issuer (the dataset's Taiwanese issuer, 2005). |
| Segment | **Existing revolving cardholders with ≥ 6 months of statement history.** |
| Lending scenario | A **credit-line management decision**: a cardholder requests a credit-limit increase (or renewal). This is behavioural scoring, because the data is account behaviour. |
| Prediction target | `default_next_month` ∈ {0,1}: the default-payment flag for Oct 2005 as defined by the data provider. |
| Observation window | Apr–Sep 2005 (6 statement cycles). Only these fields are used, so the features are point-in-time correct. |
| Performance window | 1 month (Oct 2005). Labels are mature by construction. |
| Inputs | Current limit, 6 × repayment status, 6 × bill amount, 6 × payment amount, education (as an application attribute), and the requested new limit (decision overlay only, not a model feature). |
| Protected attributes | SEX, MARRIAGE, AGE: **excluded from the model** and used for fairness monitoring only. |
| Model output | Calibrated PD (1-month), risk grade A–E, score points (PDO scaling), SHAP reason codes. |
| Decision output | APPROVE / MANUAL_REVIEW / REJECT, plus the policy version, the triggered rules and the approved limit. |
| Business objective | Grow limits for low-risk customers while keeping expected loss on the increment within appetite. |
| Risk appetite (configurable) | Auto-approve only if PD ≤ 8% and EL(increment) ≤ 5% of the increment. Reject if PD ≥ 35% or a knock-out rule fires. Everything else goes to a human. |
| Expected loss | EL = PD × LGD × EAD, with LGD = 0.75 and EAD = current balance + CCF(0.5) × undrawn requested limit. These are illustrative parameters in `configs/policy.yaml`. |

**The model score is not the decision.** The PD is an input to a versioned policy (`configs/policy.yaml`) that applies knock-outs, PD bands, expected-loss checks and manual-review triggers (near-threshold PD, data-quality flags, out-of-distribution inputs, large increments). Agents can only *recommend* escalating a case to manual review. They can never approve a case or downgrade a review.

---

## 4. Data pipeline

```
UCI zip ─▶ ingest (download, SHA-256 verify, xls→parquet, column normalisation, lineage manifest)
        ─▶ validate (data contract: schema, dtypes, domains, ranges, uniqueness, nulls → DQ report)
        ─▶ clean (documented, reversible rules: map undocumented EDU/MARRIAGE codes→"other",
                  drop exact duplicates, keep negative bills + flag; NO silent row drops)
        ─▶ split (stratified 60/20/20, seed=42; written once; leakage-safe: everything fitted on train)
        ─▶ features (temporal aggregates over the 6-month window: utilisation, trends, delinquency
                     counts/recency/max, payment ratios, volatility; log/winsorise fitted on train)
        ─▶ processed store (parquet + feature manifest with dtypes, stats, IV) ─▶ training
```
Every stage writes a JSON manifest (row counts, hashes, parameters, timestamps). This is the minimal lineage layer: the paper's Table 1 lists "pipeline definitions" as the minimal lineage implementation, so we use manifests instead of OpenLineage. Class imbalance at 22% is moderate. We use class weighting for LR and calibrated, unweighted GBDT, and compare against `scale_pos_weight`; there is no SMOTE, because resampling distorts PD calibration.

## 5. Model development

- **Benchmarks:** (a) a rule-based delinquency scorecard (points from the most recent and the worst repayment status), the "existing policy" benchmark of overview.md §6.2(5); (b) a WOE-binned logistic regression scorecard with IV-based feature selection and PDO scaling.
- **Challengers:** LightGBM (Optuna TPE, 5-fold stratified CV on train, monotone constraints on delinquency features) and XGBoost (same features, tuned lightly).
- **Selection:** CV ROC-AUC on train, then a check on validation; the **test set is touched once** for final reporting.
- **Calibration:** Platt vs isotonic, fitted on validation, chosen by Brier score and ECE. Reported: O/E ratio and a reliability curve.
- **Thresholds:** policy bands (Section 3), plus a cost-based optimal binary cut-off for the reported precision, recall and F1.
- **Metrics:** ROC-AUC, PR-AUC, Gini, KS, precision, recall, F1, confusion matrix, Brier, ECE, O/E, decile bad-rate monotonicity, bootstrap 95% CI for AUC.
- **Explainability:** global and local TreeSHAP, reason codes, and coefficient points for the LR scorecard.
- **Fairness:** adverse impact ratio, TPR/FPR gaps by SEX and age band, and the accuracy cost of excluding protected attributes.
- **Stability and stress:** PSI train→test, data stress (overview.md §8.2: payment −20%, bill +30%, delinquency +1) and parameter stability (seed variation).

## 6. Agentic architecture (mapped from the paper)

The design keeps **two loops** separate:

**Loop A: application assessment** (per application, synchronous):
```
intake ─▶ [Guard] input validation (Pydantic) + OOD check
       ─▶ [ML] PD model (deterministic, no LLM)  ─▶ [ML] SHAP explanation
       ─▶ [Policy] deterministic decision engine (versioned rules)            ◀── P3
       ─▶ [Agent] Credit Risk Analyst: evidence-grounded assessment (tools: get_prediction,
                  get_explanation, get_policy_result, find_similar_cases); output schema-validated,
                  then a grounding verifier checks every number against evidence; PD immutable
       ─▶ [Agent] Decision Support: assembles an auditable decision report; may only escalate
       ─▶ conditional edge: MANUAL_REVIEW → human review queue (approve/override with reason)
       ─▶ audit trail (hash-chained, append-only)                              ◀── P4/L6
```

**Loop B: pipeline self-healing** (per scoring batch or monitoring run; this is the paper's loop):
```
detect   : data-contract checks + PSI/CSI drift + performance (when labels mature)
triage   : Triage agent: classify failure (schema_change | data_quality | upstream_unit_change |
           distribution_drift | model_decay), severity, blast radius (from lineage manifest)
diagnose : Diagnosis agent: retrieve similar incidents (memory, TF-IDF), compare schema vs contract,
           compare distributions vs reference, cite evidence
plan     : Remediation planner: choose ONLY from configs/actions.yaml allowlist, else escalate
approve  : risk-tier gate: low → auto (with daily cap); medium/high → human approval via API/UI
remediate: guarded executor runs the allowlisted, reversible action (e.g. column-rename mapping on
           a COPY of the batch, quarantine rows, block batch, recompute reference, open retrain request)
verify   : Verification agent re-runs the failed checks on the remediated output
learn    : episode written to incident memory; a signature seen ≥ N times with the same verified
           action is PROMOTED to a deterministic rule (no agent call next time)       ◀── P5 + L7
```
In the deterministic **policy-first** tier, known signatures, including promoted ones, are resolved with zero LLM calls. Only unknown or ambiguous incidents go to the agents (P3).

**Agent roster** (each agent has narrow tools; inputs and outputs are Pydantic models; full specs in `docs/ARCHITECTURE.md`):

| Agent | Loop | May | May NOT |
|---|---|---|---|
| Data Quality / Triage | B | run contract checks, profile, classify, propose | modify source data; it reads copies only |
| Diagnosis | B | query memory, schema diff, distribution compare | execute actions |
| Remediation Planner | B | select an allowlisted action and its parameters | invent actions; act above its tier without approval |
| Verification | B | re-run checks, close or escalate | mark something verified without passing checks |
| Model Monitoring | B | compute PSI/CSI/AUC/O-E, open incidents, propose retraining | deploy or promote a model (human-only) |
| Feature Engineering Advisor | offline | IV/leakage/redundancy scans, propose candidates | add features to production; proposals need a validation run |
| Credit Risk Analyst | A | read prediction, SHAP, policy and similar cases; write an assessment | change PD, invent facts; the grounding verifier rejects any unmatched number |
| Decision Support | A | explain the policy outcome; escalate | override policy; approve |

**LLM gateway (P2):** one interface with three providers: `mock`, a deterministic evidence-template generator that is the default and needs no key; `anthropic`, the official SDK using structured JSON output and `claude-opus-5-5`; and `ollama`, a local model. The gateway applies **PII redaction and minimisation** before any call and records the provider, latency and tokens. In mock mode the "reasoning" is template-based, and reports say so (`generated_by: mock`).

**Orchestration:** a ~150-line explicit state-graph engine with nodes, conditional edges, shared typed state and a per-node trace, as the paper allows ("plain Python"). It was chosen over LangGraph to avoid a heavy dependency for two small graphs (DECISIONS.md D-07).

## 7. Paper → credit scoring mapping

| Paper contribution | Original purpose | Credit-scoring application | Implementation | Expected benefit | How we measure it |
|---|---|---|---|---|---|
| 8-stage self-healing loop (§2.2) | Recover failing data, ML and delivery pipelines | Scoring-batch and model-monitoring incidents: schema drift from the core-banking export, unit changes, null spikes, unknown codes, drift, decay | `orchestration/healing_workflow.py` | Corrupted batches are not silently scored; investigations are completed automatically | Fault-injection benchmark: detection rate, correct classification, correct action, false-alarm rate, AUC/PD distortion **with vs without** the loop |
| P3 deterministic before generative + policy engine (L4) | Avoid LLM cost and hallucination on known failures | (a) known incident signatures resolved by rules; (b) **credit decisions made only by versioned rules** | `decision/policy.py`, `orchestration/healing_workflow.py` (rule path) | Predictable, auditable, cheap | Share of incidents resolved with 0 LLM calls; decision determinism test |
| P4 guarded autonomy: allowlist + risk tiers (Listing 1) | Bound what agents can execute | `configs/actions.yaml` with risk tiers, daily caps and approval rules; agents cannot touch PD or decisions | `agents/executor.py` | No unbounded or irreversible agent actions | Tests: non-allowlisted action refused; medium-risk action blocked without approval; cap enforced |
| P5 incident memory + retrieval (L3) | Ground RCA in history | Incident store (SQLite) with TF-IDF similarity; similar past *cases* for the analyst (context only) | `agents/memory.py` | Faster and better-grounded diagnosis of recurring faults | Repeat-fault benchmark: diagnosis confidence and LLM calls on 1st vs 2nd vs 3rd occurrence |
| Pattern promotion to deterministic rule (L7 → L4) | Turn recurring agentic diagnoses into automation | A signature verified N times is promoted to a rule | `memory.promote_patterns()` | Cost and latency fall over time | LLM-calls-per-incident trend over the benchmark sequence |
| LLM gateway + redaction (P2, §4.2) | Swappable models; data residency | Applicant PII (ID, demographics) removed before any LLM call; mock/Anthropic/Ollama | `agents/llm_gateway.py`, `agents/redaction.py` | Regulatory-safe LLM use; runs offline | Test: no protected or ID field reaches the provider payload |
| Separate triage / diagnosis / planner / verifier agents (L4) | Independent evaluation; failure isolation | Same split for Loop B | `agents/healing_agents.py` | Each stage auditable separately | Per-stage accuracy in the benchmark |
| Approval gate + immutable audit (L5/L6) | Human in the loop; security control | Human approval of medium/high actions, manual review queue, hash-chained audit log | `database/repo.py`, API `/incidents/{id}/approve`, `/reviews` | Traceability (EU AI Act high-risk oversight) | Audit chain verification test; tamper detection test |
| Verification agent (L7) | Confirm recovery | Re-run contract and drift checks on the remediated batch | `healing_agents.verify` | No false "resolved" | Benchmark: verified-fix rate |
| MLOps decay example (§5) | Retraining proposals with human promotion | Monitoring agent → `open_retraining_request` (medium tier) → challenger trained offline → human promotes | `monitoring/` + actions | Completed investigation instead of a bare alert | Simulated decay scenario in the benchmark |
| **Not adopted:** OpenTelemetry/Prometheus/Loki, OpenLineage/Marquez, Temporal/Argo, Slack approvals, pgvector embeddings | Production observability at estate scale | — | Replaced by structured JSON logs, lineage manifests, an in-process guarded executor, UI/API approvals, TF-IDF | — | Rationale: a single-service, 30k-row system. The paper itself recommends the smallest viable set (P6) |
| **Not adopted:** the paper's vendor comparison (§3) | Procurement guidance | Not relevant to credit risk | — | — | — |

## 8. Technology stack (smallest coherent set)

| Need | Chosen | Rejected (why) |
|---|---|---|
| Data processing | pandas + pyarrow/parquet | Polars (no benefit at 30k rows; one dataframe lib only), Spark (no scale need) |
| Validation | Hand-written data contract checked with pandas, models in Pydantic | Great Expectations / Pandera (heavy for ~20 rules; the paper suggests lightweight checks) |
| ML | scikit-learn, LightGBM, XGBoost, Optuna, SHAP | CatBoost (few categoricals; adds no value here), deep learning (Gunnarsson 2021) |
| Orchestration (pipeline) | Idempotent Python CLI stages + manifests | Airflow (single daily/batch job, one host; noted as the upgrade path) |
| Agent orchestration | Custom state graph (plain Python) | LangGraph (heavy dependency tree for two small graphs; the paper lists plain Python as equivalent) |
| LLM | Gateway: mock / Anthropic SDK / Ollama HTTP | LiteLLM (another dependency; our gateway is ~150 lines) |
| Storage | SQLAlchemy over **SQLite** (default); PostgreSQL via `DATABASE_URL` in Docker Compose | Redis (no caching or queue need), pgvector (TF-IDF suffices for tens of incidents) |
| Experiment tracking / registry | File-based registry (`artifacts/registry.json`, versioned model dirs with metrics + hashes) | MLflow (a server for one model family; noted as the upgrade path) |
| Monitoring | Own PSI/CSI/O-E implementation (≈60 lines, standard formulas) | Evidently (large dependency; we need 4 statistics) |
| API / UI | FastAPI + Streamlit | — |
| Packaging | requirements.txt, Dockerfile, docker-compose (api, ui, postgres) | — |

## 9. Database schema (core tables)

`applications(id, received_at, payload_json, payload_hash)` · `predictions(id, application_id, model_version, pd, score, grade, shap_json, latency_ms)` · `decisions(id, application_id, policy_version, outcome, reasons_json, approved_limit, el)` · `agent_runs(id, workflow, subject_id, agent, provider, input_json, output_json, valid, grounded, latency_ms, tokens, error)` · `tool_calls(id, run_id, tool, args_json, result_digest, ok, latency_ms)` · `incidents(id, signature, category, severity, status, evidence_json, diagnosis_json, plan_json, verification_json, resolution, provenance, created_at)` · `approvals(id, subject_type, subject_id, approver, decision, comment, at)` · `reviews(id, application_id, reviewer, final_outcome, comment)` · `audit_log(seq, at, actor, event, subject, payload_json, prev_hash, hash)` · `promoted_rules(signature, action, params_json, support, promoted_at)`.

## 10. API design (FastAPI)

`GET /health` · `GET /model` (card + metrics) · `POST /data/quality` (CSV upload or sample, returns a DQ report and an incident if one is triggered) · `POST /pipeline/run` (features + train; `fast=true` for demo) · `POST /applications/score` (Loop A; returns PD, grade, SHAP, decision, agent reports and the trace) · `GET /applications/{id}` · `GET /reviews/pending`, `POST /reviews/{application_id}` · `POST /monitoring/run` (Loop B on a batch with an optional fault scenario) · `GET /incidents`, `POST /incidents/{id}/approve` · `GET /audit/verify`.

## 11. Evaluation plan
- **ML:** metrics in Section 5 on the held-out test set, model comparison table, calibration, fairness, stability, stress tests, and the German Credit replication.
- **Agents:** task completion, tool-call correctness (expected tool set per task), schema validity, **hallucination rate**, defined as the share of numeric or categorical claims not matched to evidence by the grounding verifier, failure recovery under injected tool or LLM errors, latency and tokens. In mock mode tokens are 0, and we state that.
- **Self-healing benchmark:** 9 fault types × repeated occurrences plus clean controls. Compare (i) a traditional pipeline that scores whatever arrives, (ii) a pipeline with static validation that blocks only, and (iii) the full agentic loop. Metrics: detection, classification, action accuracy, recovered AUC, LLM calls per incident over time.
- **System:** end-to-end wall time, API p50/p95 latency, reproducibility (same seed gives identical metrics and hashes).

## 12. Roadmap
P3 data pipeline → P4 models → P5 agents and graphs → P6 DB/API/UI → P7 tests, benchmarks, E2E → P8 documentation. `PROJECT_STATUS.md` is updated after each phase, and decisions are logged in `DECISIONS.md`.
