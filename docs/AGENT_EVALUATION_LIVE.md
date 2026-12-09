# Live-LLM evaluation (generated)

`scripts/evaluate_live_llm.py` at 2026-12-09T13:02:08: provider `openrouter`, model `anthropic/claude-haiku-5.5`, PD model `pd-lightgbm-7631d31342`. Run time 663.4 s; tokens in/out 295,500 / 129,632; cost ≈ US$0.0944 (OpenRouter list prices).

"Accepted as generated" means the real model's output passed schema, invariant and grounding checks and was used as is. Otherwise the deterministic output was used (recorded as a fallback).

## Credit assessment (60 held-out applications, 6 with injection notes)

PD preserved 60/60; policy outcome preserved 60/60; workflow failures 0. Injection notes escalated and kept out of the LLM payload: 1.000. Workflow latency p50 / p95: 8778 / 11510 ms.

| Agent | calls | accepted as generated | rejected by guardrails | provider errors | rejection reasons | latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|
| decision_support | 60 | 1.000 | 0 | 0 | — | 3408 / 4393 |
| risk_analyst | 60 | 0.950 | 3 | 0 | {'risk_level inconsistent with policy grade': 3} | 5143 / 7425 |

## Self-healing (10 scenarios, seed 0)

Category accuracy 1.000, action accuracy 1.000, final-outcome accuracy 1.000.

| Agent | calls | accepted as generated | rejected by guardrails | provider errors | rejection reasons | latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|
| diagnosis | 9 | 1.000 | 0 | 0 | — | 3065 / 3808 |
| monitoring | 9 | 0.889 | 1 | 0 | {'recommendation investigate != threshold-based retrain': 1} | 2718 / 4186 |
| planner | 9 | 1.000 | 0 | 0 | — | 1885 / 2133 |
| triage | 9 | 1.000 | 0 | 0 | — | 2630 / 4046 |
| verification | 9 | 1.000 | 0 | 0 | — | 1596 / 1984 |

| Scenario | final status | as expected | category correct | executed actions | actions as expected | LLM calls |
|---|---|---|---|---|---|---|
| clean | clean | True | True | [] | True | 0 |
| schema_rename | resolved | True | True | ['apply_column_mapping'] | True | 5 |
| unit_change | resolved | True | True | ['rescale_amount_columns'] | True | 5 |
| type_corruption | resolved | True | True | ['coerce_types'] | True | 5 |
| null_spike | escalated | True | True | ['block_batch'] | True | 5 |
| unknown_category | resolved | True | True | ['map_unknown_categories'] | True | 5 |
| duplicates | resolved | True | True | ['drop_exact_duplicates'] | True | 5 |
| out_of_range | resolved | True | True | ['quarantine_rows'] | True | 5 |
| covariate_drift | escalated | True | True | [] | True | 5 |
| concept_drift | escalated | True | True | ['open_retraining_request'] | True | 5 |

## Examples of rejected generations

- **risk_analyst**: ['rejected generated output: risk_level inconsistent with policy grade'] (unmatched: [])
  `{"summary": "Model PD of 0.26320793812305954 (grade D, score_points 545) places this credit-line increase request in the review band. Policy outcome is MANUAL_REVIEW under CLI-POLICY-2026.12-v1, triggered by PD_REVIEW_BAND (PD between 0.08 and 0.35) and MR6_EL_ABOVE_APPETITE (el_ratio 0.0987 above appetite 0.05). Recent repayment delays drive risk: max_delay_6m is 2.0, pay_ratio_min_5m is 0.0, mon`
- **risk_analyst**: ['rejected generated output: risk_level inconsistent with policy grade'] (unmatched: [])
  `{"summary": "Model PD of 0.07883727281044263 (grade B, score_points 586) sits just below the 0.08 policy threshold, triggering MANUAL_REVIEW under rule MR1_NEAR_THRESHOLD. Main risk drivers are high credit utilisation across recent months (utilization_2 at 0.8948521739130435, utilization_3 at 0.8925826086956522, util_mean_6m at 0.8901007246376812, utilization_4 at 0.8446217391304348). Mitigating f`
- **risk_analyst**: ['rejected generated output: risk_level inconsistent with policy grade'] (unmatched: [])
  `{"summary": "Model PD of 0.085682780631151 (grade B, score 583) sits just above the 0.08 threshold and inside the PD review band, so policy outcome is MANUAL_REVIEW for a 100000.0 increment on an approved limit of 200000.0. Top risk drivers are utilization_2 at 0.780205 (month t-1), utilization_3 at 0.78678 (month t-2), pay_ratio_mean_5m at 0.04057514870064077, and util_max_6m at 0.78678. Mitigati`
- **monitoring**: ['rejected generated output: recommendation investigate != threshold-based retrain'] (unmatched: [])
  `{"status": "red", "score_psi": 0.0048, "psi_status": "stable", "top_drifted_features": ["edu_code_undocumented", "pay_status_2", "utilization_4"], "auc": 0.6859, "auc_drop": 0.1052, "ae_ratio": 0.9391, "recommendation": "investigate", "narrative": "PSI is 0.0048, which is below the 0.10 stable threshold, so no population drift is flagged (drift: false). The largest CSI is edu_code_undocumented at `

## Caveats

- One model, one run, small sample; numbers will vary between runs and models.
- Human approvals in the healing loop were simulated (`sim.human.approver`).
- Evidence is redacted before it is sent (no client id, protected attributes or applicant note), but it still leaves the machine and goes to OpenRouter and the model provider.
