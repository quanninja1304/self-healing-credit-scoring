"""Model development pipeline: benchmarks + challengers -> selection -> calibration -> thresholds ->
test evaluation -> explainability -> fairness -> stability -> stress -> registry.

Discipline: CV and tuning on train only; calibration and threshold selection on validation; the test
split is used once, for the final reported numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from creditscore import config
from creditscore.data.ingest import ingest_german, sha256_file
from creditscore.evaluation.fairness import fairness_report
from creditscore.evaluation.stress import run_stress
from creditscore.features.engineering import FEATURES, PROTECTED, FeatureBuilder
from creditscore.logging_utils import get_logger, timed
from creditscore.models import gbm
from creditscore.models.calibration import select_calibrator
from creditscore.models.explain import ShapExplainer
from creditscore.models.metrics import (bootstrap_auc_ci, cost_optimal_threshold, evaluate, f1_optimal_threshold,
                                        paired_bootstrap_auc_diff)
from creditscore.models.registry import save_bundle, set_champion
from creditscore.models.scorecard import RuleBasedScorecard, WoeLogisticScorecard
from creditscore.monitoring.drift import csi_table, psi, psi_status

log = get_logger("train")
OOD_FEATURES = ["credit_limit_log", "util_mean_6m", "pay_amt_mean_log", "bill_amt_1_slog", "pay_ratio_mean_5m",
                "bill_growth"]


def _load() -> dict[str, pd.DataFrame]:
    proc = config.path("processed")
    return {k: pd.read_parquet(proc / f"{k}.parquet") for k in ("train", "valid", "test")}


def _raw(model: Any, X: pd.DataFrame) -> np.ndarray:
    p = np.asarray(model.predict_proba(X))
    return p[:, 1] if p.ndim == 2 else p


def german_replication(seed: int, trials: int) -> dict[str, Any]:
    """Supplementary: does 'GBM >= LR' also hold on application-type data (German Credit, n=1000)?"""
    df = ingest_german()
    y = df.pop("target")
    cat = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in df.columns if c not in cat]
    lr = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat),
                                          ("n", StandardScaler(), num)]), LogisticRegression(C=0.3, max_iter=2000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    lr_auc = cross_val_score(lr, df, y, cv=cv, scoring="roc_auc")
    Xg = df.copy()
    for c in cat:
        Xg[c] = Xg[c].astype("category")
    lg = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=20,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbosity=-1)
    lg_auc = cross_val_score(lg, Xg, y, cv=cv, scoring="roc_auc")
    return {"dataset": "UCI Statlog German Credit", "n": int(len(df)), "bad_rate": float(y.mean()),
            "logistic_cv_auc": float(lr_auc.mean()), "logistic_cv_auc_std": float(lr_auc.std()),
            "lightgbm_cv_auc": float(lg_auc.mean()), "lightgbm_cv_auc_std": float(lg_auc.std()),
            "note": "fixed small-data LightGBM params (no tuning); 5-fold stratified CV"}


def run(fast: bool | None = None, approver: str = "model-owner (development sign-off)") -> dict[str, Any]:
    t_start = time.perf_counter()
    fast = config.fast_mode() if fast is None else fast
    tcfg = config.settings()["training"]
    trials = tcfg["optuna_trials_fast"] if fast else tcfg["optuna_trials"]
    n_boot = 100 if fast else tcfg["bootstrap_iterations"]
    seed = config.SEED
    pol = config.policy()
    approve_max_pd = pol["thresholds"]["approve_max_pd"]
    data = _load()
    Xtr, ytr = data["train"][FEATURES], data["train"][config.TARGET]
    Xva, yva = data["valid"][FEATURES], data["valid"][config.TARGET].to_numpy()
    Xte, yte = data["test"][FEATURES], data["test"][config.TARGET].to_numpy()
    report: dict[str, Any] = {"fast_mode": fast, "optuna_trials": trials, "seed": seed,
                              "split_sizes": {k: len(v) for k, v in data.items()}}
    models: dict[str, Any] = {}
    cv_auc: dict[str, float] = {}

    with timed(log, "fit_rule_based"):
        models["rule_based"] = RuleBasedScorecard().fit(Xtr, ytr)
        cv_auc["rule_based"] = float("nan")
    with timed(log, "fit_woe_logistic"):
        fcfg = config.settings()["features"]
        sc = WoeLogisticScorecard(fcfg["woe_bins"], fcfg["iv_min"], fcfg["corr_max"], seed).fit(Xtr, ytr)
        models["woe_logistic"] = sc
        cv_auc["woe_logistic"] = sc.cv_auc
        report["scorecard"] = {"selected": sc.selected, "dropped": sc.dropped, "C": sc.C,
                               "coefficients": sc.coefficient_table()}
    with timed(log, "tune_lightgbm", trials=trials):
        lgb_tuned = gbm.tune_lightgbm(Xtr, ytr, trials, tcfg["cv_folds"], seed)
        models["lightgbm"] = gbm.fit_lightgbm(Xtr, ytr, lgb_tuned, seed)
        cv_auc["lightgbm"] = lgb_tuned["cv_auc"]
    with timed(log, "tune_xgboost"):
        xgb_tuned = gbm.tune_xgboost(Xtr, ytr, max(4, trials // 2), tcfg["cv_folds"], seed)
        models["xgboost"] = gbm.fit_xgboost(Xtr, ytr, xgb_tuned, seed)
        cv_auc["xgboost"] = xgb_tuned["cv_auc"]
    report["tuning"] = {"lightgbm": {k: v for k, v in lgb_tuned.items() if k != "history"},
                        "lightgbm_trials": lgb_tuned["history"], "xgboost": xgb_tuned}

    # ---- calibration (validation halves) + comparison --------------------------------------------
    idx_a, idx_b = train_test_split(np.arange(len(yva)), test_size=0.5, stratify=yva, random_state=seed)
    comparison, calibrators, test_pd = [], {}, {}
    for name, m in models.items():
        pv, pt = _raw(m, Xva), _raw(m, Xte)
        cal, cal_rows = select_calibrator(pv[idx_a], yva[idx_a], pv[idx_b], yva[idx_b])
        calibrators[name] = cal
        test_pd[name] = cal.transform(pt)
        ev_te = evaluate(yte, test_pd[name])
        comparison.append({
            "model": name, "cv_auc_train": cv_auc[name], "valid_auc": float(roc_auc_score(yva, pv)),
            "test_auc": ev_te["roc_auc"], "test_gini": ev_te["gini"], "test_ks": ev_te["ks"],
            "test_pr_auc": ev_te["pr_auc"], "test_brier": ev_te["brier"], "test_ece": ev_te["ece"],
            "test_oe": ev_te["oe_ratio"], "calibration": cal.method, "calibration_candidates": cal_rows,
            "decile_monotone": ev_te["decile_monotone"]})
    report["comparison"] = comparison

    # ---- champion selection (validation AUC; parsimony rule) ---------------------------------------
    va_auc = {r["model"]: r["valid_auc"] for r in comparison}
    best_gbm = max(("lightgbm", "xgboost"), key=lambda k: va_auc[k])
    gain = va_auc[best_gbm] - va_auc["woe_logistic"]
    champion = best_gbm if gain >= tcfg["champion_min_auc_gain"] else "woe_logistic"
    report["selection"] = {"rule": f"best GBM by validation AUC unless gain over WOE scorecard < "
                                   f"{tcfg['champion_min_auc_gain']} (then scorecard, for interpretability)",
                           "valid_auc": va_auc, "best_gbm": best_gbm, "gain_over_scorecard": gain,
                           "champion": champion}
    report["significance_test_vs_scorecard"] = paired_bootstrap_auc_diff(yte, test_pd[best_gbm], test_pd["woe_logistic"], n_boot, seed)
    report["significance_test_vs_rule_based"] = paired_bootstrap_auc_diff(yte, test_pd[champion], test_pd["rule_based"], n_boot, seed)

    model, cal = models[champion], calibrators[champion]
    pva_cal = cal.transform(_raw(model, Xva))
    t_cost = cost_optimal_threshold(yva, pva_cal, tcfg["cost_fn"], tcfg["cost_fp"])
    t_f1 = f1_optimal_threshold(yva, pva_cal)
    p_test = test_pd[champion]
    final = evaluate(yte, p_test, threshold=t_cost)
    final["auc_95ci"] = bootstrap_auc_ci(yte, p_test, n_boot, seed)
    final["at_f1_optimal"] = evaluate(yte, p_test, threshold=t_f1)["at_threshold"]
    final["at_policy_auto_approve"] = {"approve_max_pd": approve_max_pd,
                                       "approval_rate": float((p_test <= approve_max_pd).mean()),
                                       "bad_rate_in_approved": float(yte[p_test <= approve_max_pd].mean())
                                       if (p_test <= approve_max_pd).any() else None}
    final["thresholds"] = {"cost_optimal": t_cost, "f1_optimal": t_f1, "cost_fn": tcfg["cost_fn"],
                           "cost_fp": tcfg["cost_fp"], "chosen_on": "validation (calibrated)"}
    report["champion_test_metrics"] = final

    # ---- explainability ----------------------------------------------------------------------------
    with timed(log, "explain"):
        sample = Xte.sample(min(2000, len(Xte)), random_state=seed)
        if champion in ("lightgbm", "xgboost"):
            report["global_importance"] = ShapExplainer(model).global_importance(sample)
            train_mean_contrib = None
        else:
            contrib = model.contributions(sample)
            report["global_importance"] = [{"feature": f, "mean_abs_shap": float(v)} for f, v in
                                           contrib.abs().mean().sort_values(ascending=False).items()]
            train_mean_contrib = model.contributions(Xtr).mean().to_dict()
        if champion != "lightgbm":
            report["lightgbm_global_importance"] = ShapExplainer(models["lightgbm"]).global_importance(sample)

    # ---- fairness, stability, stress ---------------------------------------------------------------
    report["fairness"] = fairness_report(data["test"], yte, p_test, approve_max_pd)
    p_train = cal.transform(_raw(model, Xtr))
    report["stability"] = {"score_psi_train_vs_test": psi(p_train, p_test),
                           "score_psi_status": psi_status(psi(p_train, p_test)),
                           "csi_top": csi_table(Xtr, Xte, FEATURES)[:8]}
    builder = FeatureBuilder.load(config.path("artifacts") / "feature_builder.json")
    test_acc = pd.read_parquet(config.path("processed") / "test_accounts.parquet")

    def predict_pd(acc: pd.DataFrame) -> np.ndarray:
        return cal.transform(_raw(model, builder.transform(acc)[FEATURES]))

    report["stress_tests"] = run_stress(test_acc, predict_pd, approve_max_pd, pol["expected_loss"]["lgd"])

    # parameter stability: refit LightGBM with different seeds (same hyper-parameters)
    seeds_auc = []
    for s in (1, 7, 2024):
        m_s = gbm.fit_lightgbm(Xtr, ytr, lgb_tuned, s)
        seeds_auc.append(float(roc_auc_score(yva, _raw(m_s, Xva))))
    report["seed_stability_lightgbm_valid_auc"] = {"seeds": [1, 7, 2024], "auc": seeds_auc,
                                                   "std": float(np.std(seeds_auc))}
    # protected-attribute ablation: accuracy cost of excluding sex / marriage / age
    Xtr_p = pd.concat([Xtr, data["train"][PROTECTED]], axis=1)
    Xva_p = pd.concat([Xva, data["valid"][PROTECTED]], axis=1)
    m_p = gbm.fit_lightgbm(Xtr_p, ytr, lgb_tuned, seed)
    auc_with = float(roc_auc_score(yva, _raw(m_p, Xva_p)))
    report["protected_attribute_ablation"] = {"valid_auc_without": va_auc["lightgbm"], "valid_auc_with": auc_with,
                                              "auc_cost_of_exclusion": auc_with - va_auc["lightgbm"]}
    with timed(log, "german_replication"):
        try:
            report["supplementary_german"] = german_replication(seed, trials)
        except Exception as exc:  # network or parsing failure must not break the core pipeline
            report["supplementary_german"] = {"error": repr(exc)}

    # ---- persist -------------------------------------------------------------------------------------
    train_hash = sha256_file(config.path("processed") / "train.parquet")
    params_hash = hashlib.sha256(json.dumps(report["tuning"]["lightgbm"]["best_params"], sort_keys=True,
                                            default=str).encode()).hexdigest()
    version = f"pd-{champion}-{hashlib.sha256((train_hash + params_hash + champion).encode()).hexdigest()[:10]}"
    Xtr_ood = Xtr[OOD_FEATURES]
    ood_stats = {f: {"median": float(Xtr_ood[f].median()),
                     "mad": float((Xtr_ood[f] - Xtr_ood[f].median()).abs().median()),
                     "min": float(Xtr_ood[f].min()), "max": float(Xtr_ood[f].max())} for f in OOD_FEATURES}
    bundle = {"version": version, "algorithm": champion, "feature_builder": builder, "model": model,
              "calibrator": cal, "features": FEATURES, "ood_stats": ood_stats,
              "train_mean_contrib": train_mean_contrib, "train_sha256": train_hash,
              "reference_pd": p_train, "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    card = {"algorithm": champion, "target": config.TARGET, "horizon": "1 month",
            "features": FEATURES, "excluded_protected": PROTECTED, "calibration": cal.method,
            "test_metrics": {k: v for k, v in final.items() if k not in ("deciles", "calibration_curve")},
            "thresholds": final["thresholds"], "train_sha256": train_hash, "policy_version": pol["version"],
            "limitations": ["1-month horizon (not Basel 12m PD)", "single 2005 cohort: no out-of-time validation",
                            "approved-population sample: no reject inference", "EDUCATION retained; review"]}
    save_bundle(bundle, card)
    set_champion(version, approver=approver, reason=report["selection"]["rule"])
    report["model_version"] = version
    report["duration_s"] = round(time.perf_counter() - t_start, 1)
    (config.path("reports") / "model_report.json").write_text(json.dumps(report, indent=2, default=float))
    log.info("train.done", extra={"extra_fields": {"version": version, "champion": champion,
                                                   "test_auc": final["roc_auc"], "duration_s": report["duration_s"]}})
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    r = run(fast=a.fast or None)
    print(json.dumps({"version": r["model_version"], "selection": r["selection"],
                      "comparison": [{k: v for k, v in c.items() if k != "calibration_candidates"} for c in r["comparison"]],
                      "duration_s": r["duration_s"]}, indent=2, default=float))
