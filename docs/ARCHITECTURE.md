# Architecture

Companion documents: `docs/DESIGN.md` (design rationale and research), `docs/RESEARCH_MAPPING.md` (paper → system),
`docs/MODEL_DEVELOPMENT_DOCUMENT.md` (model), `docs/AGENT_EVALUATION.md` and `docs/E2E_REPORT.md` (measured results).

## 1. System overview

```mermaid
flowchart LR
  subgraph Offline["Offline (batch)"]
    RAW[(UCI raw zip<br/>sha256-verified)] --> DP[Data pipeline<br/>validate → clean → split → features]
    DP --> PROC[(data/processed<br/>+ reference profile)]
    PROC --> TP[Training pipeline<br/>scorecards, LightGBM, XGBoost,<br/>calibration, selection, reports]
    TP --> REG[(Model registry<br/>bundle + model card)]
  end
  subgraph Online["Online service (FastAPI)"]
    API[REST API] --> WA[Loop A: credit assessment graph]
    API --> WB[Loop B: self-healing graph]
    WA --> SC[ScoringService<br/>PD + SHAP + OOD]
    WB --> SC
    WA --> POL[Deterministic policy<br/>configs/policy.yaml]
    WA --> AG1[Analyst + Decision-support agents]
    WB --> AG2[Triage / Diagnosis / Planner /<br/>Verification / Monitoring agents]
    AG1 & AG2 --> GW[LLM gateway<br/>redaction · mock / anthropic / ollama / openrouter]
    WB --> EX[Guarded executor<br/>configs/actions.yaml]
    WA & WB --> DB[(SQLite / PostgreSQL<br/>hash-chained audit)]
  end
  REG --> SC
  UI[Streamlit UI] --> API
  HUMAN((Analyst / Risk ops /<br/>Model owner)) --> UI
```

The **core pipeline never depends on an LLM**. Scoring, policy, detection, categorisation and action parameters are
deterministic code. Agents add structured narratives, evidence assembly and escalation. They are validated and fall
back to deterministic output whenever they break an invariant (`agents/base.py::run_agent`).

## 2. Data flow

```mermaid
flowchart TD
  A[Raw CSV in zip] -->|contract account_behaviour_feed@1.0| B[validate: C001–C010]
  B -->|reports/data_quality_raw.json| C[clean: R1–R5, logged]
  C --> D[stratified 60/20/20 split, seed 42]
  D -->|fit on train only| E[FeatureBuilder: 35 point-in-time features + winsor bounds]
  E --> F[(train/valid/test parquet + sha256 manifest)]
  D --> G[(reference profile for drift / unit checks)]
  F --> H[training + evaluation]
```

Point-in-time correctness: every feature uses only the 6-month observation window. A unit test asserts that
changing the target or the protected attributes leaves every feature unchanged.

## 3. Loop A: credit-assessment workflow (inference)

```mermaid
flowchart LR
  I[intake<br/>schema, DQ flags,<br/>untrusted-text scan] --> S[score<br/>PD, SHAP, OOD]
  S --> P[policy<br/>knock-outs, EL, bands, MR1–MR6]
  P --> RA[risk_analyst agent]
  RA -->|escalation & outcome=APPROVE| RD[re_decide<br/>policy with escalation]
  RA -->|otherwise| DS
  RD --> DS[decision_support agent]
  DS -->|MANUAL_REVIEW| Q[queue_review]
  DS -->|APPROVE / REJECT| FN[finalize]
  Q --> PS[persist + audit]
  FN --> PS
  X[any node error] -.-> FS[fail_safe<br/>→ pending_review]
```

Typical latency: p50 107 ms and p95 164 ms in-process with agents, against 41 / 43 ms for model + policy alone.
API end to end: p50 164 ms (`docs/AGENT_EVALUATION.md` §4).

## 4. Loop B: self-healing workflow (the paper's loop)

```mermaid
flowchart LR
  D[detect<br/>contract checks, PSI/CSI,<br/>AUC & A/E] -->|nothing off| SB[score_batch]
  D -->|incident| O[open_incident]
  O -->|promoted rule matches| R[rule_path<br/>0 agent calls]
  O -->|unknown| T[triage] --> DG[diagnose] --> PL[plan]
  R --> AP
  PL --> AP{approve<br/>risk tier}
  AP -->|low| RM[remediate<br/>guarded executor, copy of batch]
  AP -->|medium| PAUSE[[pause: awaiting human]]
  PAUSE -->|named human approves| RM
  RM --> V[verify<br/>re-run checks]
  V -->|new failures, ≤3 iterations| T
  V --> L[learn<br/>memory, provenance,<br/>rule promotion]
  L --> SB
```

## 5. Agent specifications

All agents share the same mechanics:
- **Inputs:** a typed evidence dict assembled by code from scoped, read-only tools.
- **Outputs:** a Pydantic model (`extra="forbid"`).
- **Logging:** every run is written to `agent_runs` with provider, validity, grounding, fallback, tool calls,
  latency and tokens.
- **Failure handling:** a provider error, off-schema output, an invariant violation or an ungrounded number all lead
  to the deterministic output, with `fallback_used=true`.

| Agent | Responsibility | Tools (allowlist) | Output | Must not (enforced by) | Memory |
|---|---|---|---|---|---|
| Credit risk analyst (A) | Evidence-cited risk assessment; recommend escalation | get_model_output, get_explanation, get_policy_result, get_peer_group, get_input_flags | `RiskAssessment` | change PD (validator); contradict the grade; de-escalate; suppress escalation on injection; cite unsupported numbers (grounding) | none; peer group from the k-NN index |
| Decision support (A) | Auditable decision report with reason codes | get_model_output, get_policy_result, get_policy_thresholds | `DecisionReport` | change outcome; cite rules that did not fire; mis-state human-review requirement (validators) | none |
| Triage (B) | Category, severity, blast radius | signal summary, lineage | `TriageOutput` | pick a category the signals do not support | — |
| Diagnosis (B) | Root cause with evidence and similar incidents | investigate, similar_incidents | `DiagnosisOutput` | claim more confidence than evidence +0.05; cite unknown incidents | TF-IDF incident memory |
| Remediation planner (B) | Choose allowlisted actions or escalate | category allowlist | `PlanOutput` | use non-allowlisted actions or actions outside the category; de-escalate. Parameters are always computed by code (`action_params`) | promoted rules |
| Verification (B) | Pass or fail after re-running checks | re-run results | `VerificationOutput` | contradict re-run checks; mark drift or decay as verified | — |
| Monitoring (B) | Status narrative for PSI/CSI/AUC/A-E | drift + performance metrics | `MonitoringReport` | change metric values or the threshold-based recommendation | — |
| Feature advisor (offline) | IV, redundancy, leakage scan, CV validation of candidates | iv_table, correlation_scan, leakage_scan, validate_candidate | `FeatureReview` | accept a leaky candidate; change production features | — |

**Execution boundary:** agents can only call read-only tools (`ScopedTools` refuses others). State-changing
actions go through `GuardedExecutor`, which enforces in order: allowlist → "never" tier → human approval (for
medium tier) → daily cap → confidence pre-condition → blast-radius limit (quarantine ≤ 5% of rows). It works on a
copy of the batch, and every attempt, including refusals, is recorded in `action_executions` and the audit log.

**Untrusted input:** the applicant note and uploaded CSVs are data. The note is scanned with patterns, the result
becomes a flag, and the note itself is removed before any LLM payload. Pattern scanning is a weak control
(3 of 6 held-out injection phrasings missed). The structural protection is that the note never reaches the
model, the policy or the LLM.

## 6. Database schema

| Table | Key columns | Purpose |
|---|---|---|
| applications | id, client_id, payload (JSON), payload_hash, status | received applications |
| predictions | application_id, model_version, pd, score_points, grade, explanation | model output |
| decisions | application_id, policy_version, outcome, detail, final_outcome | policy decision and human final decision |
| agent_runs | workflow, subject_id, agent, provider, output, valid, grounded, fallback_used, tool_calls, latency, tokens, error | agent observability |
| incidents | id, batch_id, signature, category, severity, status, resolved_by, evidence, diagnosis, plan, verification, provenance, llm_calls | incident memory (paper L3) |
| approvals | subject_type, subject_id, approver, decision, comment | human-in-the-loop record |
| action_executions | incident_id, action, params, initiator, approved_by, ok, result (incl. refusal reason) | guarded execution log |
| promoted_rules | signature, category, actions, support | L7 → L4 rules |
| audit_log | seq, actor, event, subject, payload, prev_hash, hash | append-only hash chain (`GET /audit/verify`) |

SQLAlchemy 2 models (`database/models.py`). Tables are created automatically. SQLite is the default; PostgreSQL is
selected through `DATABASE_URL` (the PostgreSQL path was not exercised in this environment).

## 7. API

| Method & path | Purpose |
|---|---|
| GET /health, GET /model | status, champion, model card and report |
| POST /data/quality, GET /data/reports | validate raw, test or uploaded CSV data; DQ, IV and cleaning reports |
| POST /features/review | feature-engineering agent |
| POST /pipeline/run, GET /pipeline/status | retrain in a background thread (registration requires a named approver) |
| GET /samples/applications | demo applications from held-out test accounts |
| POST /applications/score, GET /applications/{id} | Loop A; application with audit trail |
| GET /reviews/pending, POST /reviews/{id} | manual review queue (agents refused, single review only) |
| GET /monitoring/scenarios, POST /monitoring/run | Loop B on a (fault-injected) batch |
| GET /incidents, GET /incidents/{id}, POST /incidents/{id}/approve | incidents and human approval or rejection |
| GET /rules/promoted, GET /audit, GET /audit/verify, GET /agents/stats | governance |

OpenAPI docs are at `http://localhost:8000/docs`.

## 8. Known architectural limitations and upgrade paths

| Limitation | Upgrade path |
|---|---|
| Paused healing state is held in process memory (lost on restart; single worker) | Persist graph state in the DB or use a durable workflow engine (Temporal) |
| Single-process API; SQLite write concurrency | PostgreSQL (supported by URL) plus several uvicorn workers once paused state is persisted |
| TF-IDF incident retrieval | pgvector embeddings once incident volume justifies it |
| Logs are structured JSON on stdout | Ship to Loki or OpenTelemetry (paper L2) |
| Retraining is a request file | Hook into a scheduler (Airflow, Argo) with champion/challenger evaluation |
