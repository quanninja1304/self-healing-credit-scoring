"""Unit tests: data contract validation, cleaning, feature engineering (point-in-time), WOE, metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditscore.data.cleaning import clean
from creditscore.data.contract import SOURCE_RENAME
from creditscore.data.validation import profile_frame, validate
from creditscore.features.engineering import FEATURES, FeatureBuilder, raw_features
from creditscore.features.lineage import blast_radius, column_to_features
from creditscore.features.woe import fit_woe, iv_strength
from creditscore.models import metrics as M
from tests.conftest import make_accounts


def failed(rep, check_id):
    return [c for c in rep.failed if c.check_id == check_id]


def test_clean_synthetic_batch_passes(accounts):
    rep = validate(accounts)
    assert rep.status() in ("pass", "warn")
    assert not rep.errors


def test_missing_column_reports_rename_candidate(accounts):
    rep = validate(accounts.rename(columns={"bill_amt_1": "bill_amount_1"}))
    c = failed(rep, "C001")
    assert c and c[0].column == "bill_amt_1" and c[0].severity == "error"
    assert "bill_amount_1" in c[0].detail
    inv = {v: k for k, v in SOURCE_RENAME.items()}       # raw source name: not textually close -> no guess
    c2 = failed(validate(accounts.rename(columns={"credit_limit": inv["credit_limit"]})), "C001")
    assert c2 and c2[0].column == "credit_limit"


def test_type_null_domain_range_duplicate_checks(accounts):
    df = accounts.copy()
    df["bill_amt_1"] = df["bill_amt_1"].astype(object)
    df.loc[0, "bill_amt_1"] = "12,345"
    df.loc[1:10, "pay_amt_2"] = np.nan
    df.loc[2, "education"] = 9
    df.loc[3, "pay_status_1"] = 15
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    rep = validate(df)
    assert failed(rep, "C002")[0].column == "bill_amt_1"
    assert any(c.column == "pay_amt_2" for c in failed(rep, "C003"))
    assert {c.column for c in failed(rep, "C004")} >= {"education", "pay_status_1"}
    assert failed(rep, "C007") and failed(rep, "C008")


def test_unit_change_detected_against_reference(accounts):
    ref = profile_frame(accounts, list(accounts.columns))
    scaled = accounts.copy()
    for c in ["credit_limit", *[f"bill_amt_{m}" for m in range(1, 7)]]:
        scaled[c] = scaled[c] / 1000
    rep = validate(scaled, reference_profile=ref)
    assert len(failed(rep, "C009")) >= 6
    assert not failed(validate(accounts, reference_profile=ref), "C009")


def test_validation_does_not_mutate_input(accounts):
    before = accounts.copy()
    validate(accounts)
    pd.testing.assert_frame_equal(before, accounts)


def test_signature_is_stable_and_order_independent(accounts):
    a = accounts.drop(columns=["credit_limit", "age"])
    b = accounts[[c for c in reversed(accounts.columns)]].drop(columns=["age", "credit_limit"])
    assert validate(a).signature() == validate(b).signature()


def test_cleaning_rules_logged_and_no_silent_drops(accounts):
    df = accounts.copy()
    df.loc[0, "education"] = 0
    df.loc[1, "marriage"] = 0
    df.loc[2, "bill_amt_3"] = -500
    df = pd.concat([df, df.iloc[[7]]], ignore_index=True)
    out, log = clean(df)
    rules = {r["id"]: r for r in log["rules"]}
    assert out.loc[out.client_id == 1, "education"].item() == 4
    assert rules["R1"]["rows_affected"] == 1 and rules["R2"]["rows_affected"] == 1
    assert rules["R3"]["rows_affected"] == 1 and rules["R3"]["dropped_ids"] == [8]
    assert len(out) == len(df) - 1 == log["output_rows"]
    assert out["has_credit_balance"].sum() >= 1


def test_feature_values_on_handcrafted_row():
    row = make_accounts(1).iloc[[0]].copy()
    row["credit_limit"] = 100_000.0
    for m in range(1, 7):
        row[f"pay_status_{m}"] = [2, 0, -1, -1, 1, -1][m - 1]
        row[f"bill_amt_{m}"] = 50_000.0
        row[f"pay_amt_{m}"] = 5_000.0
    f = raw_features(row).iloc[0]
    assert f["max_delay_6m"] == 2 and f["max_delay_3m"] == 2
    assert f["n_delayed_6m"] == 2 and f["n_delayed_3m"] == 1
    assert f["months_since_delay"] == 0
    assert f["utilization_1"] == pytest.approx(0.5)
    assert f["pay_ratio_1"] == pytest.approx(0.1)
    assert f["n_paid_duly_6m"] == 3
    assert list(raw_features(row).columns) == FEATURES


def test_features_are_point_in_time_and_exclude_protected(accounts):
    """Changing the target or protected attributes must not change any feature (no leakage / no use)."""
    base = raw_features(accounts)
    alt = accounts.copy()
    alt["default_next_month"] = 1 - alt["default_next_month"]
    alt["sex"] = 3 - alt["sex"]
    alt["age"] = alt["age"] + 20
    alt["marriage"] = 1
    pd.testing.assert_frame_equal(base, raw_features(alt))
    assert not {"sex", "age", "marriage", "default_next_month"} & set(FEATURES)


def test_feature_builder_requires_fit_and_winsorises(accounts):
    with pytest.raises(RuntimeError):
        FeatureBuilder().transform(accounts)
    fb = FeatureBuilder().fit(accounts)
    extreme = accounts.copy()
    extreme.loc[0, "bill_amt_1"] = 9_000_000
    t = fb.transform(extreme)
    assert t.loc[0, "utilization_1"] <= fb.bounds["utilization_1"][1] + 1e-12


def test_lineage_maps_columns_to_features():
    lin = column_to_features()
    assert "pay_status_1" in lin["pay_status_1"] and "max_delay_6m" in lin["pay_status_1"]
    assert "utilization_1" in lin["bill_amt_1"]
    assert lin["sex"] == [] and lin["age"] == []
    assert blast_radius(["credit_limit"])["downstream"]


def test_woe_iv_direction():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(size=4000), name="x")
    y = pd.Series((rng.uniform(size=4000) < 1 / (1 + np.exp(-2 * x))).astype(int))
    b = fit_woe(x, y, 5)
    assert b.iv > 0.3 and iv_strength(b.iv) == "strong"
    assert b.woe[0] > b.woe[-1]          # high x -> more bads -> lower WOE
    noise = fit_woe(pd.Series(rng.normal(size=4000), name="n"), y, 5)
    assert noise.iv < 0.02


def test_metrics_reference_values():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    ev = M.evaluate(y, p, threshold=0.5)
    assert ev["roc_auc"] == pytest.approx(0.75)
    assert ev["gini"] == pytest.approx(0.5)
    assert ev["ks"] == pytest.approx(0.5)
    rng = np.random.default_rng(0)
    pp = rng.uniform(size=20000)
    yy = (rng.uniform(size=20000) < pp).astype(int)
    assert M.expected_calibration_error(yy, pp) < 0.02
    t = M.cost_optimal_threshold(yy, pp, cost_fn=5, cost_fp=1)
    assert 0.1 < t < 0.25                 # Bayes-optimal = 1/(1+5) = 0.167 for calibrated scores
