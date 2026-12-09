# Model Development Document — PD model for credit-line increases

Model `pd-lightgbm-7631d31342` (champion) · policy `CLI-POLICY-2026.12-v1` · structure follows `overview.md` §6.1 (10 parts).
All figures are taken from `reports/model_report.json` (full run: 40 Optuna trials per GBM, 500 bootstrap
iterations, seed 42, 376 s). Re-run with `python -m creditscore.pipelines.train_pipeline`.

> **Scope warning.** This is a development-grade model built on a public 2005 dataset. It is not validated for
> lending decisions on real customers. Independent validation, an out-of-time sample and a legal review would
> all be required first (see Part 10).

---

## 1. Executive summary

| Item | Value |
|---|---|
| Purpose | Rank and quantify the risk of existing cardholders who request a **credit-line increase** (behavioural scoring) |
| Target | `default_next_month`: payment default in the month following the 6-month observation window (**1-month PD**, not a Basel 12-month PD) |
| Algorithm | LightGBM (gradient-boosted trees), 275 trees, 8 leaves, no post-hoc calibration needed (selected on validation) |
| Test performance (n = 5,993) | ROC-AUC **0.791** (95% CI 0.777–0.804), Gini 0.582, KS 0.439, PR-AUC 0.569, Brier 0.133, ECE 0.013, O/E 1.005 |
| vs. WOE logistic scorecard | +0.0175 AUC (paired bootstrap 95% CI +0.0117 to +0.0238) |
| vs. rule-based scorecard | +0.0555 AUC (95% CI +0.0465 to +0.0653) |
| Use in decisions | The PD feeds a **deterministic, versioned policy** (`configs/policy.yaml`); the model never decides alone |
| Key limitations | 2005 Taiwan data; no time stamp, so no out-of-time validation; 1-month horizon; approval rate under current risk appetite is low (21%); two age/marital groups fall below the four-fifths AIR threshold |

## 2. Business context and use case

- **Decision supported:** approve / reject / send to manual review a request to raise an existing credit limit.
  Only existing accounts with 6 months of behaviour are in scope. This is why the dataset (account behaviour) fits
  this use case and not new-to-bank origination (DECISIONS D-02).
- **Risk appetite** (policy, not model): auto-approve if PD ≤ 8% and the expected loss on the increment
  is ≤ 5% of the increment; reject if PD ≥ 35% or a knock-out fires; otherwise manual review.
  Expected loss = PD × LGD (0.75) × EAD, where EAD = increment × CCF (0.5). These LGD/CCF values are documented
  assumptions, not estimates.
- **Users:** credit analysts (review queue), risk operations (incident approvals), model owner (promotion).

## 3. Data

| Item | Value |
|---|---|
| Source | UCI *Default of Credit Card Clients* (Yeh & Lien 2009), CC BY 4.0; downloaded with sha256 verification |
| Population | 30,000 Taiwanese credit-card accounts, April–September 2005 |
| Observation window | 6 months (repayment status, bill and payment amounts per month) |
| Performance window | the following month (October 2005) |
| Bad rate | 22.1% (identical in train / validation / test after stratification) |
| Supplementary | UCI Statlog German Credit (n = 1,000), only for a replication check (Part 6.6) |

**Data quality (contract `account_behaviour_feed@1.0`, `reports/data_quality_raw.json`):** no errors on the raw
file. There were warnings for undocumented codes: education {0, 5, 6} on 345 rows; marriage 0 on 54 rows; repayment
status −2/0 on 17–21k rows per month, which are not in the dataset documentation. There were also 56 rows in
duplicated feature patterns.

**Cleaning (`reports/cleaning_log.json`, every rule logged, nothing dropped silently):**

| Rule | Rows | Action |
|---|---|---|
| R1 | 345 | education {0,5,6} → 4 ("others") + flag column |
| R2 | 54 | marriage 0 → 3 (audit-only attribute) |
| R3 | 35 | exact duplicates on all features + target removed (ids logged) → 29,965 rows |
| R4 | 1,930 | negative bills kept (credit balances) + flag |
| R5 | — | repayment codes −2/0 kept as ordinal values (meaning undocumented) |

**Split:** stratified 60/20/20 (seed 42): train 17,979 · validation 5,993 · test 5,993. Each split's sha256 is
recorded in `data/processed/manifest.json`. The isolated E2E run reproduced byte-identical files.

**Sampling and selection bias:** the data contains only accounts that were already granted cards. There are no
rejected applicants, so reject inference is impossible (`overview.md` §3.2). The model is valid only for the
through-the-door population of *existing* cardholders, which matches the use case.

## 4. Feature engineering

- 35 point-in-time features built only from the 6-month observation window. They cover delinquency (current and worst
  delay, number of delayed months, recency, trend), utilisation per month (mean, max, trend), payment ratios,
  zero-payment months, bill dynamics and the log of the credit limit. Definitions are in
  `src/creditscore/features/engineering.py` (`FEATURE_DESCRIPTIONS`).
- **Leakage controls:** a unit test asserts that changing the target or a protected attribute changes no feature.
  Winsorisation bounds are fitted on train only. A leaky candidate (`next_month_default_flag`) is rejected by the
  feature-engineering agent's leakage scan.
- **Protected attributes** (sex, marriage, age) are excluded from the model and used only for the fairness audit
  (D-04). On validation, excluding them costs **0.0011 AUC** (0.7746 vs 0.7757).
- **Information value (train):** strongest are pay_status_1 (IV 0.884), n_delayed_6m (0.854), n_delayed_3m (0.842),
  months_since_delay (0.804) and max_delay_6m (0.760). Full list: `reports/feature_iv.json`.

## 5. Methodology

| Model | Role | Specification |
|---|---|---|
| Rule-based scorecard | simplest benchmark | points = 2·current delay + worst delay + min(#delayed months, 3), with a smoothed PD per point level |
| WOE logistic scorecard | interpretable benchmark | 6 quantile bins → WOE. Selection: IV ≥ 0.02 and \|ρ\| < 0.9 (higher IV kept) → 26 features. L2 C = 0.01 chosen by 5-fold CV |
| LightGBM | champion candidate | Optuna TPE, 40 trials, 5-fold CV with early stopping. Search covered monotone constraints and class weighting; both were *not* selected |
| XGBoost | challenger | Optuna TPE, 40 trials (depth 3, 107 trees) |

- **Imbalance:** no resampling (SMOTE distorts PD levels). Class weighting was searched and rejected by CV (D-06).
- **Calibration:** none, Platt and isotonic were compared on half of the validation set and evaluated on the other
  half. For every model the uncalibrated scores had equal or better Brier score, so `none` was selected.
- **Champion rule (set before seeing test results):** the best GBM by validation AUC, unless its gain over the
  WOE scorecard is < 0.005. In that case the scorecard wins for interpretability. Observed gain is 0.0115, so
  LightGBM was chosen.
- **Thresholds** (chosen on validation): cost-optimal at FN:FP = 5:1 gives 0.149. F1-optimal is 0.323. The
  *business* cut-offs are the policy values (8% / 35%), not model thresholds.
- **Score scaling:** points = 600 at odds 19:1 (PD 5%), with PDO 20.

## 6. Performance and validation

### 6.1 Model comparison (test set, n = 5,993)

| Model | Valid AUC | Test AUC | Gini | KS | PR-AUC | Brier | ECE | O/E | Deciles monotone |
|---|---|---|---|---|---|---|---|---|---|
| Rule-based | 0.729 | 0.736 | 0.471 | 0.402 | 0.481 | 0.139 | 0.010 | 1.02 | no |
| WOE logistic | 0.763 | 0.774 | 0.547 | 0.418 | 0.545 | 0.136 | 0.021 | 1.01 | no |
| **LightGBM** | **0.775** | **0.791** | **0.582** | **0.439** | **0.569** | **0.133** | 0.013 | 1.005 | **yes** |
| XGBoost | 0.773 | 0.791 | 0.583 | 0.437 | 0.569 | 0.133 | 0.012 | 1.01 | yes |

LightGBM and XGBoost are statistically indistinguishable. LightGBM was selected by the pre-registered validation rule.

### 6.2 Confusion matrices (champion, test)

| Threshold | Precision | Recall | F1 | TN | FP | FN | TP | Flag rate |
|---|---|---|---|---|---|---|---|---|
| Cost-optimal 0.149 | 0.363 | 0.794 | 0.499 | 2,823 | 1,844 | 273 | 1,053 | 48.3% |
| F1-optimal 0.323 | 0.539 | 0.536 | 0.537 | 4,058 | 609 | 615 | 711 | 22.0% |
| Policy auto-approve (PD ≤ 0.08) | approval rate 21.2%, bad rate among approved 4.5% (vs 22.1% overall) | | | | | | | |

### 6.3 Rank ordering

The top decile has a mean PD of 68.3% and an observed bad rate of 70.7%. It captures 32.0% of all bads, and the top
3 deciles capture 63.8%. Observed bad rates fall monotonically across deciles.

### 6.4 Calibration

ECE is 0.013 and O/E is 1.005 on test. The calibration curve is in the UI (Models tab) and in
`champion_test_metrics.calibration_curve`.

### 6.5 Stability

- Score PSI train → test: **0.0024** (stable; the threshold is 0.10). The largest CSI is 0.0037 (pay_status_2).
- Seed stability (LightGBM refit with seeds 1, 7, 2024): validation AUC 0.7746 / 0.7749 / 0.7746, sd 0.00012.

### 6.6 Supplementary replication (German Credit, 5-fold CV)

Logistic CV AUC is 0.789 ± 0.019. LightGBM (fixed small-data parameters) is 0.790 ± 0.025. On small application-type
data the GBM advantage disappears, which is consistent with the benchmark literature. On this data a scorecard
would be the better choice.

## 7. Explainability

- Global: TreeSHAP mean |SHAP|. The top drivers are max_delay_3m (0.229), pay_status_1 (0.168),
  pay_amt_mean_log (0.159), months_since_delay (0.153), bill_amt_1_slog (0.140) and max_delay_6m (0.096).
- Local: per-application SHAP values are mapped to plain-language reason codes, giving the top 4 adverse factors
  for adverse-action notices (CFPB Circular 2022-03 requires specific reasons even for complex models).
- Attributions describe the model, not causes. Agents state this in every narrative.

## 8. Fairness audit (test set, at the policy approval cut-off PD ≤ 8%)

| Group | n | Bad rate | Approval rate | AIR | AUC |
|---|---|---|---|---|---|
| Female / male | 3,607 / 2,386 | 20.3% / 24.9% | 22.4% / 19.4% | 1.00 / 0.86 | 0.807 / 0.768 |
| Age 30–45 / <30 / >45 | 3,130 / 1,925 / 938 | 21.2% / 21.4% / 26.8% | 23.7% / 18.6% / 18.0% | 1.00 / **0.79** / **0.76** | |
| Married / single / other | 2,770 / 3,152 / 71 | 24.1% / 20.4% / 22.5% | 21.3% / 21.3% / 15.5% | 1.00 / 1.00 / **0.73** | |

Groups below the four-fifths rule (AIR < 0.8) are age < 30, age > 45 and marriage "other" (n = 71, which is very
small). Equal-opportunity gaps (differences in the share of defaulters flagged) are 1.4 pp for sex, 4.5 pp for age
and 3.3 pp for marriage. The model does not use these attributes, so the gaps come through correlated behaviour (for
example, older applicants do have a higher observed bad rate here). **The flags are not resolved.** They require a
business-justification and less-discriminatory-alternative review before any real use.

## 9. Stress testing (champion, test population)

| Scenario | Mean PD | Δ mean PD | Approval rate | Expected loss (NT$) |
|---|---|---|---|---|
| Baseline | 22.0% | — | 21.2% | 130.1 M |
| Payments −20% | 22.7% | +0.6 pp | 18.4% | 134.9 M |
| Balances +30% | 22.6% | +0.5 pp | 17.8% | 136.4 M |
| Delinquency +1 month (last 3 m) | 30.1% | +8.0 pp | 6.6% | 183.0 M |
| Correlated downturn | 30.9% | +8.9 pp | 5.8% | 192.0 M |

The model is far more sensitive to delinquency shocks than to balance or payment shocks. This is consistent with the
feature importance and with credit intuition.

## 10. Limitations, monitoring and governance

**Limitations**
1. The data is from 2005 Taiwan, so the population and macro conditions differ from any current portfolio.
2. There is no application or snapshot date, so **out-of-time validation is impossible**. All validation is out-of-sample only.
3. The 1-month horizon does not meet Basel/IFRS 9 PD definitions (12-month / lifetime).
4. Repayment codes −2 and 0 are undocumented by the data provider.
5. Under the current risk appetite only 21% of increase requests are auto-approved and about two-thirds go to manual
   review (`docs/AGENT_EVALUATION.md`, 300 test applications: 202 review, 64 reject, 34 approve). The review band
   (8–35%) is a business choice that should be recalibrated with the credit committee. The model is not the cause.
6. The fairness flags in Part 8 are open.

**Monitoring** (`configs/monitoring.yaml`, thresholds from `overview.md` §8.3): score PSI < 0.10 is stable and
0.10–0.25 is a warning; CSI > 0.25 per feature; AUC drop > 0.05 is red; A/E outside 0.75–1.25. These are computed
on every scoring batch by the self-healing workflow. Model decay opens a retraining request that a human must approve.

**Governance:** a new champion can only be set by a named human (`registry.set_champion` refuses agent or system
identities). Every decision, agent run, approval and action is written to a hash-chained audit log.
The model card is in `artifacts/models/<version>/model_card.json`.
