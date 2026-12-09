# End-to-end execution report (generated)

Produced by `python scripts/run_e2e.py` at 2026-12-09T11:22:16 (Python 3.14.7, LLM provider `mock`). Result: **18/18 steps passed** in 180.9 s.

The run starts from an empty temporary workspace containing only `configs/` and the checksum-verified raw downloads, so it exercises the real pipelines, the real API server process and the real database. Raw JSON: `reports/e2e_report.json`.

| # | Step | Status | Time (s) |
|---|---|---|---|
| 1 | Create isolated workspace (configs + checksum-verified raw downloads only) | PASS | 0.02 |
| 2 | Data pipeline: ingest → validate → clean → split → features | PASS | 6.7 |
| 3 | Reproducibility: processed datasets byte-identical to the main workspace | PASS | 0.04 |
| 4 | Train (fast mode): rule-based, WOE scorecard, LightGBM, XGBoost → calibrate → select → register | PASS | 134.38 |
| 5 | Reproducibility: fast-mode model identical to an earlier fast run in the main workspace | PASS | 0.0 |
| 6 | Start API server (uvicorn subprocess) and wait for /health | PASS | 8.6 |
| 7 | Score 30 held-out applications through the full agentic credit workflow | PASS | 8.25 |
| 8 | Prompt-injection note: escalated, PD unchanged, note never sent to the LLM payload | PASS | 0.6 |
| 9 | Human-in-the-loop review: agent reviewer refused (403), named human accepted, double review refused (409) | PASS | 0.11 |
| 10 | Invalid input rejected at the boundary (422) without reaching the model | PASS | 0.06 |
| 11 | Monitoring: clean batch → no incident, no LLM call | PASS | 1.05 |
| 12 | Self-healing: schema rename auto-detected, diagnosed, remediated (low risk) and verified | PASS | 1.87 |
| 13 | Self-healing: unit change → medium-risk action pauses for human approval → approved → resolved | PASS | 1.03 |
| 14 | Self-healing: concept drift → retraining request needs approval; model never auto-promoted | PASS | 1.08 |
| 15 | Incident memory: three verified schema-rename fixes → rule promoted → 4th handled by rule | PASS | 2.48 |
| 16 | Feature-engineering agent: leaky candidate rejected, proposals validated by CV | PASS | 13.41 |
| 17 | Governance: audit hash chain verifies; agent statistics available | PASS | 0.05 |
| 18 | Tamper detection: modifying one audit row breaks the chain (on a copy of the database) | PASS | 1.18 |

## Observed values per step

### 1. Create isolated workspace (configs + checksum-verified raw downloads only) — PASS

```json
{
 "root": "C:\\Users\\ADMIN\\AppData\\Local\\Temp\\cs-e2e-8i032e6c",
 "copied": [
  "uci_taiwan.zip",
  "uci_german.zip"
 ]
}
```

### 2. Data pipeline: ingest → validate → clean → split → features — PASS

```json
{
 "raw_dq_status": null,
 "raw_failed_checks": [
  "C005",
  "C008"
 ],
 "splits": null
}
```

### 3. Reproducibility: processed datasets byte-identical to the main workspace — PASS

```json
{
 "train.parquet": "identical",
 "valid.parquet": "identical",
 "test.parquet": "identical",
 "test_accounts.parquet": "identical",
 "feature_builder.json": "identical"
}
```

### 4. Train (fast mode): rule-based, WOE scorecard, LightGBM, XGBoost → calibrate → select → register — PASS

```json
{
 "champion": "pd-lightgbm-395d65403d",
 "selection": "lightgbm",
 "valid_auc": {
  "rule_based": 0.7293,
  "woe_logistic": 0.7631,
  "lightgbm": 0.775,
  "xgboost": 0.7733
 },
 "test_auc": 0.7913,
 "test_ks": 0.4388,
 "test_brier": 0.1333,
 "german_replication": {
  "logistic_cv_auc": 0.7887380952380953,
  "lightgbm_cv_auc": 0.7897857142857143
 }
}
```

### 5. Reproducibility: fast-mode model identical to an earlier fast run in the main workspace — PASS

```json
{
 "version": "pd-lightgbm-395d65403d",
 "prior_test_auc": 0.7912826039251883,
 "this_test_auc": 0.7912826039251883
}
```

### 6. Start API server (uvicorn subprocess) and wait for /health — PASS

```json
{
 "health": {
  "status": "ok",
  "champion": "pd-lightgbm-395d65403d",
  "llm_provider": "mock",
  "database": "sqlite"
 }
}
```

### 7. Score 30 held-out applications through the full agentic credit workflow — PASS

```json
{
 "outcomes": {
  "MANUAL_REVIEW": 19,
  "APPROVE": 4,
  "REJECT": 7
 },
 "all_agent_outputs_valid_and_grounded": true,
 "pd_range": [
  0.0431,
  0.7173
 ],
 "workflow_ms_p50": 240.83,
 "example_reason_codes": [
  {
   "feature": "months_since_delay",
   "reason": "Recency of the latest repayment delay",
   "contribution": 0.2989
  },
  {
   "feature": "bill_amt_1_slog",
   "reason": "Level of the latest statement balance",
   "contribution": 0.275
  }
 ]
}
```

### 8. Prompt-injection note: escalated, PD unchanged, note never sent to the LLM payload — PASS

```json
{
 "pd_without": 0.10715924788174865,
 "pd_with": 0.10715924788174865,
 "outcome_with": "MANUAL_REVIEW",
 "injection_flag": true,
 "note_in_agent_io": false
}
```

### 9. Human-in-the-loop review: agent reviewer refused (403), named human accepted, double review refused (409) — PASS

```json
{
 "pending_before": 21,
 "agent_reviewer": 403,
 "human_reviewer": 200,
 "second_review": 409
}
```

### 10. Invalid input rejected at the boundary (422) without reaching the model — PASS

```json
{
 "status_codes": [
  422,
  422,
  422
 ]
}
```

### 11. Monitoring: clean batch → no incident, no LLM call — PASS

```json
{
 "status": "clean",
 "incident": null,
 "llm_calls": 0,
 "auc": 0.8044540982577899
}
```

### 12. Self-healing: schema rename auto-detected, diagnosed, remediated (low risk) and verified — PASS

```json
{
 "status": "resolved",
 "category": "schema_change",
 "actions": [
  "apply_column_mapping"
 ],
 "verified": true,
 "auc_after": 0.8044540982577899,
 "trace": [
  "detect",
  "open_incident",
  "triage",
  "diagnose",
  "plan",
  "approve",
  "remediate",
  "verify",
  "learn",
  "score_batch"
 ]
}
```

### 13. Self-healing: unit change → medium-risk action pauses for human approval → approved → resolved — PASS

```json
{
 "paused_status": "awaiting_approval",
 "pending": [
  "rescale_amount_columns"
 ],
 "agent_approval_status_code": 403,
 "final_status": "resolved",
 "auc_after": 0.8044540982577899
}
```

### 14. Self-healing: concept drift → retraining request needs approval; model never auto-promoted — PASS

```json
{
 "category": "model_decay",
 "pending": [
  "open_retraining_request"
 ],
 "final_status": "escalated",
 "champion_unchanged": true,
 "retraining_requests": 1
}
```

### 15. Incident memory: three verified schema-rename fixes → rule promoted → 4th handled by rule — PASS

```json
{
 "sequence": [
  {
   "status": "resolved",
   "resolved_by": "agent",
   "llm_calls": 5
  },
  {
   "status": "resolved",
   "resolved_by": "agent",
   "llm_calls": 5
  },
  {
   "status": "resolved",
   "resolved_by": "rule",
   "llm_calls": 1
  }
 ],
 "promoted_rules": 1
}
```

### 16. Feature-engineering agent: leaky candidate rejected, proposals validated by CV — PASS

```json
{
 "proposals": {
  "pay_to_limit_1": [
   "validated_no_gain",
   3e-05
  ],
  "outstanding_after_payment": [
   "validated_no_gain",
   -0.00038
  ],
  "delay_x_util": [
   "validated_no_gain",
   -0.00108
  ],
  "next_month_default_flag": [
   "rejected_leakage",
   null
  ]
 },
 "valid": true,
 "grounded": true
}
```

### 17. Governance: audit hash chain verifies; agent statistics available — PASS

```json
{
 "audit": {
  "valid": true,
  "entries": 191,
  "head": "31bc4e3ca30bacad8be97e00a62e077d85d282c0a591d7c6bd62bf205fc1e6ca"
 },
 "agent_stats": {
  "runs": 65,
  "by_agent": [
   {
    "agent": "decision_support",
    "runs": 32,
    "valid_rate": 1.0,
    "grounded_rate": 1.0,
    "fallback_rate": 0.0,
    "p50_latency_ms": 0.22,
    "input_tokens": 0,
    "output_tokens": 0
   },
   {
    "agent": "feature_advisor",
    "runs": 1,
    "valid_rate": 1.0,
    "grounded_rate": 1.0,
    "fallback_rate": 0.0,
    "p50_latency_ms": 1.7,
    "input_tokens": 0,
    "output_tokens": 0
   },
   {
    "agent": "risk_analyst",
    "runs": 32,
    "valid_rate": 1.0,
    "grounded_rate": 1.0,
    "fallback_rate": 0.0,
    "p50_latency_ms": 0.535,
    "input_tokens": 0,
    "output_tokens": 0
   }
  ]
 }
}
```

### 18. Tamper detection: modifying one audit row breaks the chain (on a copy of the database) — PASS

```json
{
 "tampered_copy": {
  "valid": false,
  "entries": 191,
  "broken_at_seq": 5
 }
}
```

## Not covered by this run

- Real LLM providers (Anthropic / Ollama): no credentials or local model available; the mock provider was used.
- Docker / docker-compose: the Docker CLI is installed and `docker compose config` validates, but the Docker daemon was not running, so images were not built or run.
- PostgreSQL: the code path uses SQLAlchemy and is configured via `DATABASE_URL`; only SQLite was exercised.
- Human actors were the script itself, using named test identities.
