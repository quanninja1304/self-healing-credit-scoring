"""Gradient-boosting challengers with Optuna (TPE) tuning on stratified CV inside the training split."""
from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from creditscore.features.engineering import MONOTONE_INCREASING

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _monotone_vector(columns: list[str]) -> list[int]:
    return [1 if c in MONOTONE_INCREASING else 0 for c in columns]


def tune_lightgbm(X: pd.DataFrame, y: pd.Series, n_trials: int, folds: int = 5, seed: int = 42) -> dict[str, Any]:
    dtrain = lgb.Dataset(X, label=y, free_raw_data=False, params={"feature_pre_filter": False})
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    history: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary", "metric": "auc", "verbosity": -1, "seed": seed, "deterministic": True,
            "num_threads": 4,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 64, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq": 1,
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
            "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 1.0),
        }
        if trial.suggest_categorical("monotone", [True, False]):
            params["monotone_constraints"] = _monotone_vector(list(X.columns))
        if trial.suggest_categorical("class_weighting", [False, True]):
            params["scale_pos_weight"] = float((y == 0).sum() / (y == 1).sum())
        res = lgb.cv(params, dtrain, num_boost_round=3000, folds=skf.split(X, y), stratified=False,
                     callbacks=[lgb.early_stopping(100, verbose=False)])
        auc = float(res["valid auc-mean"][-1])
        trial.set_user_attr("n_estimators", len(res["valid auc-mean"]))
        trial.set_user_attr("auc_std", float(res["valid auc-stdv"][-1]))
        history.append({"trial": trial.number, "cv_auc": auc, **trial.params})
        return auc

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    bt = study.best_trial
    return {"best_params": bt.params, "cv_auc": float(bt.value), "cv_auc_std": bt.user_attrs["auc_std"],
            "n_estimators": int(bt.user_attrs["n_estimators"]), "history": history}


def fit_lightgbm(X: pd.DataFrame, y: pd.Series, tuned: dict[str, Any], seed: int = 42) -> lgb.LGBMClassifier:
    p = dict(tuned["best_params"])
    monotone = p.pop("monotone")
    weighting = p.pop("class_weighting")
    model = lgb.LGBMClassifier(
        n_estimators=tuned["n_estimators"], random_state=seed, deterministic=True, n_jobs=4, verbosity=-1,
        subsample_freq=1, learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
        min_child_samples=p["min_child_samples"], colsample_bytree=p["feature_fraction"],
        subsample=p["bagging_fraction"], reg_lambda=p["lambda_l2"], min_split_gain=p["min_gain_to_split"],
        monotone_constraints=_monotone_vector(list(X.columns)) if monotone else None,
        scale_pos_weight=float((y == 0).sum() / (y == 1).sum()) if weighting else 1.0,
    )
    return model.fit(X, y)


def tune_xgboost(X: pd.DataFrame, y: pd.Series, n_trials: int, folds: int = 5, seed: int = 42) -> dict[str, Any]:
    dtrain = xgb.DMatrix(X, label=y)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary:logistic", "eval_metric": "auc", "seed": seed, "nthread": 4,
            "tree_method": "hist",
            "eta": trial.suggest_float("eta", 0.01, 0.1, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "lambda": trial.suggest_float("lambda", 1e-3, 30.0, log=True),
        }
        res = xgb.cv(params, dtrain, num_boost_round=3000, nfold=folds, stratified=True, seed=seed,
                     early_stopping_rounds=100, verbose_eval=False)
        trial.set_user_attr("n_estimators", len(res))
        trial.set_user_attr("auc_std", float(res["test-auc-std"].iloc[-1]))
        return float(res["test-auc-mean"].iloc[-1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    bt = study.best_trial
    return {"best_params": bt.params, "cv_auc": float(bt.value), "cv_auc_std": bt.user_attrs["auc_std"],
            "n_estimators": int(bt.user_attrs["n_estimators"])}


def fit_xgboost(X: pd.DataFrame, y: pd.Series, tuned: dict[str, Any], seed: int = 42) -> xgb.XGBClassifier:
    p = tuned["best_params"]
    model = xgb.XGBClassifier(
        n_estimators=tuned["n_estimators"], learning_rate=p["eta"], max_depth=p["max_depth"],
        min_child_weight=p["min_child_weight"], subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
        reg_lambda=p["lambda"], tree_method="hist", random_state=seed, n_jobs=4, eval_metric="auc")
    return model.fit(X, y)


def predict_raw(model: Any, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]
