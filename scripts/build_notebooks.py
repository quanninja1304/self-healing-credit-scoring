"""Build and execute the presentation notebooks in ``notebooks/``.

The notebooks call the package code (``creditscore.*``); they do not re-implement any logic, so what they show is
what the pipelines, API and tests use. Every output in the saved notebooks comes from executing them.

    python scripts/build_notebooks.py              # build + execute all three (~8 min; 03 retrains the models)
    python scripts/build_notebooks.py --only 01    # one notebook
    python scripts/build_notebooks.py --no-exec    # write unexecuted notebooks
    python scripts/build_notebooks.py --figures-only   # re-export docs/figures/*.png from the saved notebooks

After executing, every named figure is exported to ``docs/figures/<name>.png`` (kaleido + a local Chrome), so the
README can show them on GitHub, which does not render Plotly output.

Prerequisite: ``python -m creditscore.pipelines.data_pipeline`` and ``... train_pipeline`` have run (notebook 03
compares its in-memory retrain with the registered champion). The notebooks never write to the registry.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
FIG_DIR = ROOT / "docs" / "figures"

SETUP = '''\
import json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from creditscore import config
import plotly_theme as pt                      # notebooks/plotly_theme.py: shared template + modebar config
from plotly_theme import AQUA, BLUE, GRID, INK, INK2, ORANGE, YELLOW

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="IProgress not found")
pd.set_option("display.max_columns", 40, "display.width", 160, "display.precision", 4)
pt.register()
print("project root:", config.ROOT)
'''


def md(s: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_markdown_cell(s.strip("\n"))


def code(s: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_code_cell(s.strip("\n"))


# --------------------------------------------------------------------------------------------- 01 EDA
def nb_eda() -> list:
    return [
        md("""
# 01 · Exploratory data analysis

**Dataset:** UCI *Default of Credit Card Clients* (Taiwan, Apr–Sep 2005, CC BY 4.0). It has 30,000 card accounts,
6 months of repayment history and a binary target `default_next_month`.

**Use case:** estimate the 1-month probability of default (PD) for a credit-line-increase decision.

This notebook looks at the **raw** data as ingested (checksum-verified) by
`creditscore.data.ingest`. Cleaning and features come in notebook 02.

> Prerequisite: `python -m creditscore.pipelines.data_pipeline` has been run once (it downloads the file).
"""),
        code(SETUP),
        code('''\
from creditscore.data.contract import ACCOUNT_CONTRACT, MONTHS
from creditscore.data.validation import validate

raw = pd.read_parquet(config.path("raw") / "accounts.parquet")
manifest = json.loads((config.path("raw") / "accounts.manifest.json").read_text())
print(f"rows={len(raw):,}  columns={raw.shape[1]}  source zip sha256={manifest['zip_sha256'][:16]}...  licence={manifest['licence']}")
raw.head()
'''),
        md("""
## 1. Schema

The data contract (`creditscore.data.contract`) lists every column with its type, allowed range and role. The
protected attributes `sex`, `marriage` and `age` are **audit-only**. They are never model features and are used
only for the fairness checks.
"""),
        code('''\
contract = pd.DataFrame([{"column": c.name, "dtype": c.dtype, "protected": c.protected, "min": c.min,
                          "max": c.max, "documented_codes": c.allowed, "undocumented_codes": c.undocumented or None,
                          "description": c.description} for c in ACCOUNT_CONTRACT.columns])
contract
'''),
        code('''\
raw.describe().T[["mean", "std", "min", "50%", "max"]]
'''),
        md("## 2. Target"),
        code('''\
y = raw[config.TARGET]
print(f"default rate = {y.mean():.4f}  ({y.sum():,} defaulters / {len(y):,} accounts)")
print("missing values in any column:", int(raw.isna().sum().sum()))
'''),
        md("""
About one account in five defaults. The classes are imbalanced but not extremely so. The model is trained on the
natural rate: resampling such as SMOTE would distort the PD *level*, and the credit policy uses PD levels directly
(DECISIONS D-06).
"""),
        md("""
## 3. Data quality against the contract

`validate()` is the same check suite used by the pipeline and by the self-healing monitor (checks C001–C010).
"""),
        code('''\
dq = validate(raw, dataset="uci_taiwan_raw")
checks = pd.DataFrame([{"check": c.check_id, "name": c.name, "column": c.column, "severity": c.severity,
                        "passed": c.passed, "affected_rows": c.affected_rows, "detail": c.detail[:90]}
                       for c in dq.checks])
print("status:", dq.status(), "| failed checks:", len(dq.failed))
checks[~checks.passed] if (~checks.passed).any() else checks.head(12)
'''),
        code('''\
codes = {
    "education": raw["education"].value_counts().sort_index(),
    "marriage": raw["marriage"].value_counts().sort_index(),
    "pay_status_1": raw["pay_status_1"].value_counts().sort_index(),
}
for k, v in codes.items():
    print(f"{k}: {v.to_dict()}")
feat_cols = ACCOUNT_CONTRACT.feature_columns() + [config.TARGET]
n_dup = int(raw.duplicated(subset=[c for c in feat_cols if c in raw]).sum())
n_neg = int((raw[[f"bill_amt_{m}" for m in MONTHS]] < 0).any(axis=1).sum())
print(f"exact duplicate records (all features + target): {n_dup}")
print(f"accounts with a negative bill in some month: {n_neg:,}")
'''),
        md("""
These findings drive the cleaning rules R1–R5 in notebook 02:
- education codes 0, 5 and 6 and marriage code 0 are not documented by the source;
- `pay_status` uses -2 and 0, whose meaning is not documented;
- a negative bill is a legitimate credit balance, not an error.
"""),
        md("## 4. What drives default? (univariate views)"),
        code('''\
def rate_table(series, min_n=50):
    g = pd.DataFrame({"x": series, "y": y}).groupby("x", observed=True)["y"].agg(["mean", "size"])
    return g[g["size"] >= min_n]

def rate_panels(panels, title, xtitles, name):
    """Two bar panels of default rate per category, with the portfolio rate as a named reference line."""
    fig = pt.subplots(1, 2, titles=tuple(panel for panel, _ in panels), horizontal_spacing=0.1)
    for i, (panel, g) in enumerate(panels, start=1):
        x = g.index.astype(str)
        fig.add_trace(go.Bar(x=x, y=g["mean"], customdata=g["size"], marker_color=BLUE, showlegend=False,
                             name=panel, hovertemplate="%{x}<br>default rate <b>%{y:.1%}</b><br>"
                                                      "n = %{customdata:,}<extra></extra>"), row=1, col=i)
        pt.reference_line(fig, x, y.mean(), f"portfolio default rate {y.mean():.1%}", row=1, col=i,
                          showlegend=(i == 1))
        fig.update_xaxes(title_text=xtitles[i - 1], type="category", row=1, col=i)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_yaxes(title_text="default rate", row=1, col=1)
    pt.show(fig, height=430, title=title, name=name)

g1 = rate_table(raw["pay_status_1"])
n_del = (raw[[f"pay_status_{m}" for m in MONTHS]] >= 1).sum(axis=1)
g2 = rate_table(n_del)
rate_panels([("Latest repayment status (pay_status_1)", g1), ("Delayed months in the last 6", g2)],
            "Repayment history is the strongest driver of default",
            ["months of delay (-2 / -1 / 0 = no-delay codes)", "months with delay ≥ 1"], name="eda_repayment_drivers")
pd.concat({"pay_status_1": g1, "n_delayed_months": g2}).rename(columns={"mean": "default_rate", "size": "n"}).T
'''),
        code('''\
lim_dec = pd.qcut(raw["credit_limit"], 10, labels=[f"D{i}" for i in range(1, 11)])
g3 = rate_table(lim_dec)
util = (raw["bill_amt_1"] / raw["credit_limit"]).clip(-0.5, 1.5)
util_bin = pd.cut(util, [-0.5, 0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.5])
g4 = rate_table(util_bin)
rate_panels([("Credit-limit decile (D1 = lowest)", g3), ("Latest utilisation (bill / limit)", g4)],
            "Lower limits are riskier; utilisation is not monotone",
            ["credit-limit decile", "utilisation bin"], name="eda_limit_utilisation")
pd.concat({"credit_limit_decile": g3, "utilisation_bin": g4}).rename(columns={"mean": "default_rate", "size": "n"}).T
'''),
        md("""
Repayment status dominates. Default risk also rises as the credit limit falls (lowest vs highest decile in the
summary below). Its relationship with utilisation is **not monotone**: risk climbs from about 17% at low usage to
about 30% above the limit, but accounts with a zero or negative balance are riskier than light users. Non-linear
shapes like this one are where tree models gain over a linear scorecard. They also motivate the ratio features
(`utilization_*`, `pay_ratio_*`) in notebook 02.
"""),
        md("## 5. Amount variables are heavily skewed and strongly correlated"),
        code('''\
def log_hist(values, bins=40):
    """Pre-binned histogram (keeps the saved notebook small: bin counts, not 30,000 raw values)."""
    counts, edges = np.histogram(values, bins=bins)
    mids = (edges[:-1] + edges[1:]) / 2
    return mids, counts, edges[1] - edges[0]

fig = pt.subplots(1, 2, titles=("Credit limit", "Latest payment amount"), horizontal_spacing=0.1)
for i, (col, shift) in enumerate([("credit_limit", 0), ("pay_amt_1", 1)], start=1):
    mids, counts, w = log_hist(np.log10(raw[col] + shift))
    fig.add_trace(go.Bar(x=mids, y=counts, width=w * 0.92, marker_color=BLUE, marker_cornerradius=2,
                         showlegend=False, customdata=np.c_[10 ** (mids - w / 2) - shift, 10 ** (mids + w / 2) - shift],
                         hovertemplate="NT$ %{customdata[0]:,.0f} – %{customdata[1]:,.0f}<br>"
                                       "<b>%{y:,}</b> accounts<extra></extra>"), row=1, col=i)
    ticks = [v for v in (1, 10, 100, 1e3, 1e4, 1e5, 1e6) if np.log10(v + shift) <= mids.max() + w]
    fig.update_xaxes(tickvals=[np.log10(v + shift) for v in ticks],
                     ticktext=[f"{v:,.0f}" if v < 1e3 else (f"{v / 1e3:,.0f}k" if v < 1e6 else f"{v / 1e6:,.0f}M") for v in ticks],
                     title_text="NT$ (log scale)" if i == 1 else "NT$ (log scale, +1)", row=1, col=i)
fig.update_layout(bargap=0.02)
fig.update_yaxes(title_text="accounts", row=1, col=1)
pt.show(fig, height=400, title="Amounts span several orders of magnitude, hence the log transforms", name="eda_amount_distributions")
'''),
        code('''\
amt = raw[[f"bill_amt_{m}" for m in MONTHS]]
corr_amt = amt.corr(method="spearman")
fig = go.Figure(go.Heatmap(
    z=corr_amt.values, x=corr_amt.columns, y=corr_amt.index, zmin=0.6, zmax=1,
    colorscale=[[0, "#cce3fd"], [0.5, "#519ced"], [1, "#0e3d7e"]], xgap=2, ygap=2,
    text=corr_amt.round(2).values, texttemplate="%{text:.2f}", textfont=dict(size=11),
    colorbar=dict(title=dict(text="Spearman ρ", side="right"), thickness=12, outlinewidth=0),
    hovertemplate="%{y} × %{x}<br>ρ = <b>%{z:.3f}</b><extra></extra>"))
fig.update_yaxes(autorange="reversed", showgrid=False)
fig.update_xaxes(showline=False, ticks="")
pt.show(fig, height=430, title="Monthly bill amounts are strongly correlated (Spearman)", name="eda_bill_correlation")
corr_amt.round(2)
'''),
        md("""
Monthly bill amounts are strongly correlated with each other, most of all in adjacent months. Raw amounts are therefore summarised as ratios, trends and logs instead
of being fed in as six separate levels.
"""),
        md("""
## 6. Protected attributes (audit only)

They are shown here to document group base rates, which is what the fairness audit compares against. They are
**not** used to build features or train models.
"""),
        code('''\
from creditscore.evaluation.fairness import age_band
prot = {
    "sex": raw["sex"].map({1: "male", 2: "female"}),
    "age_band": age_band(raw["age"]),
    "marriage": raw["marriage"].map({1: "married", 2: "single", 3: "other", 0: "undocumented (0)"}),
}
rows = []
for attr, s in prot.items():
    g = pd.DataFrame({"g": s, "y": y}).groupby("g")["y"].agg(["size", "mean"])
    rows += [{"attribute": attr, "group": k, "n": int(r["size"]), "default_rate": r["mean"]} for k, r in g.iterrows()]
pd.DataFrame(rows)
'''),
        md("## 7. Summary of findings"),
        code('''\
top_status = g1["mean"].idxmax()
print(f"- {len(raw):,} accounts, {raw.shape[1]} columns, no missing values; default rate {y.mean():.1%}.")
print(f"- Contract validation on raw data: status={dq.status()}, {len(dq.failed)} failed checks "
      f"({', '.join(sorted({c.check_id for c in dq.failed})) or 'none'}).")
print(f"- Undocumented codes: education 0/5/6 = {int(raw['education'].isin([0, 5, 6]).sum())} rows, "
      f"marriage 0 = {int((raw['marriage'] == 0).sum())} rows; {n_dup} exact duplicates.")
print(f"- Default rate at pay_status_1 = 0: {g1.loc[0, 'mean']:.1%}; at 2 months' delay: {g1.loc[2, 'mean']:.1%} "
      f"(highest shown: status {top_status}, {g1['mean'].max():.1%}).")
print(f"- Lowest vs highest credit-limit decile default rate: {g3['mean'].iloc[0]:.1%} vs {g3['mean'].iloc[-1]:.1%}.")
'''),
    ]


# --------------------------------------------------------------------------------------------- 02 FE
def nb_features() -> list:
    return [
        md("""
# 02 · Cleaning and feature engineering

This notebook runs, step by step, the same code that `creditscore.pipelines.data_pipeline` runs, and then checks
that the result is **identical** to the processed files the models were trained on.

The steps are: cleaning rules (R1–R5), then the stratified 60/20/20 split, then 35 point-in-time features
(winsorisation bounds fitted on train only), then WOE / information value.
"""),
        code(SETUP),
        code('''\
from creditscore.data.cleaning import clean
from creditscore.pipelines.data_pipeline import split_frame
from creditscore.features.engineering import FEATURES, FEATURE_DESCRIPTIONS, WINSORISED, FeatureBuilder
from creditscore.features.woe import WoeTransformer, iv_strength

raw = pd.read_parquet(config.path("raw") / "accounts.parquet")
cleaned, clean_log = clean(raw)
pd.DataFrame([{k: v for k, v in r.items() if k != "dropped_ids"} for r in clean_log["rules"]])
'''),
        code('''\
print(f"rows: {clean_log['input_rows']:,} -> {clean_log['output_rows']:,}")
'''),
        md("""
Every rule is logged with its row count and no row is dropped silently. The only rows removed are exact
duplicates (R3), and their ids are kept in the log.
"""),
        md("## 1. Train / validation / test split (stratified, seed fixed in config)"),
        code('''\
splits = split_frame(cleaned)
pd.DataFrame({k: {"rows": len(v), "default_rate": v[config.TARGET].mean()} for k, v in splits.items()}).T
'''),
        md("""
Only the **train** split is used to fit anything: the winsorisation bounds, the WOE bins, model tuning. Validation
is used for calibration and thresholds. Test is used once, for the final numbers in notebook 03.
"""),
        md("""
## 2. Point-in-time features

All features use statement months t-0..t-5 only, which is information available at the decision date. There is
no target leakage: the target is the *following* month.
"""),
        code('''\
builder = FeatureBuilder(tuple(config.settings()["features"]["winsor_quantiles"])).fit(splits["train"])
feats = {k: builder.transform(v) for k, v in splits.items()}
catalog = pd.DataFrame({"feature": FEATURES, "description": [FEATURE_DESCRIPTIONS[f] for f in FEATURES],
                        "winsorised": [f in WINSORISED for f in FEATURES]})
print(len(FEATURES), "features")
catalog
'''),
        code('''\
feats["train"].describe().T[["mean", "std", "min", "50%", "max"]].head(40)
'''),
        md("### Parity with the pipeline output"),
        code('''\
stored = pd.read_parquet(config.path("processed") / "train.parquet")
same = np.allclose(stored[FEATURES].to_numpy(float), feats["train"][FEATURES].to_numpy(float), equal_nan=True)
print("notebook features == data/processed/train.parquet:", same)
assert same, "notebook and pipeline disagree: re-run the data pipeline"
'''),
        md("""
## 3. Information value (IV) and WOE

The WOE scorecard bins each feature (at most 6 quantile bins) on train, computes weight of evidence per bin, and
keeps features with IV ≥ 0.02. IV is also a quick univariate ranking for the gradient-boosting models.
"""),
        code('''\
fcfg = config.settings()["features"]
woe = WoeTransformer(fcfg["woe_bins"]).fit(feats["train"][FEATURES], splits["train"][config.TARGET])
iv = woe.iv_table()
iv_df = pd.DataFrame({"iv": iv, "strength": [iv_strength(float(v)) for v in iv]})
top = iv_df.head(20)[::-1]
fig = go.Figure(go.Bar(
    x=top["iv"], y=top.index, orientation="h", marker_color=BLUE, text=top["iv"].map("{:.3f}".format),
    textposition="outside", textfont=dict(color=INK, size=11), cliponaxis=False,
    customdata=np.c_[top["strength"], [FEATURE_DESCRIPTIONS[f] for f in top.index]],
    hovertemplate="<b>%{y}</b><br>IV %{x:.3f} (%{customdata[0]})<br>%{customdata[1]}<extra></extra>"))
fig.add_vline(x=fcfg["iv_min"], line=dict(color=INK2, width=1.2, dash="dash"),
              annotation=dict(text=f"IV min {fcfg['iv_min']}", font=dict(size=11, color=INK2), yshift=16),
              annotation_position="top right")
fig.update_xaxes(title_text="information value (train)", showgrid=True, gridcolor=GRID, range=[0, top["iv"].max() * 1.15])
fig.update_yaxes(showgrid=False, tickfont=dict(size=11, color=INK))
fig.update_layout(bargap=0.3)
pt.show(fig, height=620, title="Delinquency features carry most of the information (top 20 by IV)", name="fe_information_value")
print("features below IV min:", list(iv_df.index[iv_df.iv < fcfg["iv_min"]]))
iv_df.head(10)
'''),
        code('''\
best = iv_df.index[0]
print("WOE table for", best)
woe.binnings[best].table()
'''),
        code('''\
y_tr = splits["train"][config.TARGET]
fig = pt.subplots(1, 2, titles=("max_delay_6m: worst delay in 6 months", "pay_ratio_mean_5m: share of bill paid (octiles)"),
                  horizontal_spacing=0.1)
for i, f in enumerate(["max_delay_6m", "pay_ratio_mean_5m"], start=1):
    b = pd.qcut(feats["train"][f], 8, duplicates="drop") if f.startswith("pay_ratio") else feats["train"][f].clip(upper=4)
    g = pd.DataFrame({"b": b, "y": y_tr}).groupby("b", observed=True)["y"].agg(["mean", "size"])
    labels = ([f"{max(iv.left, 0):.2f}–{iv.right:.2f}" for iv in g.index] if f.startswith("pay_ratio")
              else [str(int(v)) if v < 4 else "4+" for v in g.index])
    fig.add_trace(go.Scatter(x=labels, y=g["mean"], mode="lines+markers", line_color=BLUE, marker_color=BLUE,
                             customdata=g["size"], showlegend=False, name=f,
                             hovertemplate=f + " %{x}<br>default rate <b>%{y:.1%}</b><br>n = %{customdata:,}<extra></extra>"),
                  row=1, col=i)
    fig.update_xaxes(type="category", title_text="months" if i == 1 else "payment / previous bill", row=1, col=i)
    print(f, {lab: round(float(v), 3) for lab, v in zip(labels, g["mean"])})
fig.update_yaxes(tickformat=".0%", rangemode="tozero")
fig.update_yaxes(title_text="default rate (train)", row=1, col=1)
pt.show(fig, height=420, title="Delinquency is monotone in risk; payment behaviour is not", name="fe_monotonicity")
'''),
        md("""
Delinquency features rise monotonically with risk. LightGBM was offered monotone constraints on them during
tuning, but cross-validation did not select them (notebook 03). The payment-ratio relationship is non-linear,
which is where tree models gain over the linear scorecard.
"""),
        md("## 4. Redundancy between features"),
        code('''\
corr = feats["train"][FEATURES].corr(method="spearman").abs()
pairs = (corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().sort_values(ascending=False))
print(f"pairs with |rho| > {fcfg['corr_max']}:")
pairs[pairs > fcfg["corr_max"]].to_frame("abs_spearman")
'''),
        md("""
The scorecard keeps the higher-IV member of each pair whose WOE correlation exceeds 0.9. The tree models get all
35 features.
"""),
        md("""
## 5. Lineage: which features does each source column feed?

This map, computed by perturbation, is what the self-healing agents use to judge the *blast radius* of a broken
column.
"""),
        code('''\
from creditscore.features.lineage import column_to_features
lin = column_to_features()
pd.DataFrame([{"source_column": c, "n_features": len(fs), "features": ", ".join(fs[:6]) + (" ..." if len(fs) > 6 else "")}
              for c, fs in lin.items()]).sort_values("n_features", ascending=False).head(12)
'''),
    ]


# --------------------------------------------------------------------------------------------- 03 training
def nb_training() -> list:
    return [
        md("""
# 03 · Model training, selection and evaluation

This notebook **retrains all four PD models in memory** with the same code, seed and configuration as
`creditscore.pipelines.train_pipeline`. It does not write to the model registry; at the end it checks that the
retrained champion reproduces the registered one.

| Model | Role |
|---|---|
| Rule-based scorecard | the "existing policy" benchmark |
| WOE logistic scorecard | interpretable benchmark |
| LightGBM (Optuna TPE, 40 trials, 5-fold CV) | champion candidate |
| XGBoost (Optuna TPE, 20 trials) | challenger |

Discipline: tuning and CV use train only. Calibration and thresholds use validation. **Test is used once**, after
the champion has been chosen by a rule fixed in `configs/config.yaml`.

> Runtime: about 5–6 minutes, almost all of it Optuna tuning.
"""),
        code(SETUP),
        code('''\
import time
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from creditscore.features.engineering import FEATURES
from creditscore.models import gbm
from creditscore.models.calibration import select_calibrator
from creditscore.models.explain import ShapExplainer
from creditscore.models.metrics import bootstrap_auc_ci, cost_optimal_threshold, evaluate, f1_optimal_threshold, paired_bootstrap_auc_diff
from creditscore.models.registry import load_bundle, read_registry
from creditscore.models.scorecard import RuleBasedScorecard, WoeLogisticScorecard

SEED = config.SEED
tcfg, fcfg = config.settings()["training"], config.settings()["features"]
data = {k: pd.read_parquet(config.path("processed") / f"{k}.parquet") for k in ("train", "valid", "test")}
Xtr, ytr = data["train"][FEATURES], data["train"][config.TARGET]
Xva, yva = data["valid"][FEATURES], data["valid"][config.TARGET].to_numpy()
Xte, yte = data["test"][FEATURES], data["test"][config.TARGET].to_numpy()
print({k: len(v) for k, v in data.items()}, "| trials:", tcfg["optuna_trials"], "| seed:", SEED)
'''),
        md("## 1. Benchmarks: rule-based and WOE logistic scorecards"),
        code('''\
models, cv_auc = {}, {}
models["rule_based"] = RuleBasedScorecard().fit(Xtr, ytr); cv_auc["rule_based"] = float("nan")
sc = WoeLogisticScorecard(fcfg["woe_bins"], fcfg["iv_min"], fcfg["corr_max"], SEED).fit(Xtr, ytr)
models["woe_logistic"] = sc; cv_auc["woe_logistic"] = sc.cv_auc
print(f"WOE scorecard: {len(sc.selected)} features selected, L2 C={sc.C}, 5-fold CV AUC={sc.cv_auc:.4f}")
pd.DataFrame(sc.coefficient_table()).sort_values("iv", ascending=False).head(12)
'''),
        code('''\
pd.Series(sc.dropped, name="reason").to_frame().head(12)
'''),
        md("## 2. Gradient boosting with Optuna (TPE sampler, 5-fold stratified CV, early stopping)"),
        code('''\
t0 = time.perf_counter()
lgb_tuned = gbm.tune_lightgbm(Xtr, ytr, tcfg["optuna_trials"], tcfg["cv_folds"], SEED)
models["lightgbm"] = gbm.fit_lightgbm(Xtr, ytr, lgb_tuned, SEED); cv_auc["lightgbm"] = lgb_tuned["cv_auc"]
t1 = time.perf_counter()
xgb_tuned = gbm.tune_xgboost(Xtr, ytr, max(4, tcfg["optuna_trials"] // 2), tcfg["cv_folds"], SEED)
models["xgboost"] = gbm.fit_xgboost(Xtr, ytr, xgb_tuned, SEED); cv_auc["xgboost"] = xgb_tuned["cv_auc"]
print(f"LightGBM tuning {t1 - t0:.0f}s, XGBoost tuning {time.perf_counter() - t1:.0f}s")
print(f"LightGBM best CV AUC {lgb_tuned['cv_auc']:.4f} ± {lgb_tuned['cv_auc_std']:.4f}, {lgb_tuned['n_estimators']} trees")
print(f"XGBoost  best CV AUC {xgb_tuned['cv_auc']:.4f} ± {xgb_tuned['cv_auc_std']:.4f}, {xgb_tuned['n_estimators']} trees")
pd.Series(lgb_tuned["best_params"], name="LightGBM best params").to_frame()
'''),
        code('''\
hist = pd.DataFrame(lgb_tuned["history"])
hover = ("trial %{x}<br>CV AUC <b>%{y:.4f}</b><br>learning rate %{customdata[0]:.3f} · leaves %{customdata[1]}"
         "<br>monotone %{customdata[2]} · class weighting %{customdata[3]}<extra></extra>")
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist["trial"], y=hist["cv_auc"], mode="markers", name="trial (5-fold CV AUC)",
                         marker=dict(color=BLUE, size=9), hovertemplate=hover,
                         customdata=hist[["learning_rate", "num_leaves", "monotone", "class_weighting"]].to_numpy()))
fig.add_trace(go.Scatter(x=hist["trial"], y=hist["cv_auc"].cummax(), mode="lines", name="best so far",
                         line=dict(color=ORANGE, shape="hv"), hovertemplate="best after trial %{x}: %{y:.4f}<extra></extra>"))
fig.update_xaxes(title_text="Optuna trial (TPE sampler)")
fig.update_yaxes(title_text="5-fold CV AUC", tickformat=".3f")
pt.show(fig, height=400, title="LightGBM tuning converges within about 20 trials", name="train_optuna_search")
print("trials with monotone constraints:", int(hist["monotone"].sum()), "| with class weighting:", int(hist["class_weighting"].sum()))
'''),
        md("""
## 3. Calibration and comparison

For each model, three calibrators (none, Platt and isotonic) are fitted on one half of validation and compared by
Brier score on the other half.
"""),
        code('''\
def raw_pd(m, X):
    p = np.asarray(m.predict_proba(X)); return p[:, 1] if p.ndim == 2 else p

idx_a, idx_b = train_test_split(np.arange(len(yva)), test_size=0.5, stratify=yva, random_state=SEED)
rows, cals, test_pd, valid_pd = [], {}, {}, {}
for name, m in models.items():
    pv, pte = raw_pd(m, Xva), raw_pd(m, Xte)
    cal, cand = select_calibrator(pv[idx_a], yva[idx_a], pv[idx_b], yva[idx_b])
    cals[name], valid_pd[name], test_pd[name] = cal, cal.transform(pv), cal.transform(pte)
    ev = evaluate(yte, test_pd[name])
    rows.append({"model": name, "cv_auc_train": cv_auc[name], "valid_auc": roc_auc_score(yva, pv),
                 "test_auc": ev["roc_auc"], "gini": ev["gini"], "ks": ev["ks"], "pr_auc": ev["pr_auc"],
                 "brier": ev["brier"], "ece": ev["ece"], "o/e": ev["oe_ratio"], "calibration": cal.method,
                 "deciles_monotone": ev["decile_monotone"]})
comparison = pd.DataFrame(rows).set_index("model")
comparison
'''),
        md("## 4. Champion selection (rule fixed before looking at test)"),
        code('''\
va = comparison["valid_auc"]
best_gbm = max(("lightgbm", "xgboost"), key=lambda k: va[k])
gain = va[best_gbm] - va["woe_logistic"]
champion = best_gbm if gain >= tcfg["champion_min_auc_gain"] else "woe_logistic"
print(f"best GBM on validation: {best_gbm} (gain over WOE scorecard {gain:+.4f}; "
      f"required ≥ {tcfg['champion_min_auc_gain']}) -> champion = {champion}")
'''),
        code('''\
n_boot = tcfg["bootstrap_iterations"]
ci = bootstrap_auc_ci(yte, test_pd[champion], n_boot, SEED)
sig = pd.DataFrame({
    f"{champion} vs woe_logistic": paired_bootstrap_auc_diff(yte, test_pd[champion], test_pd["woe_logistic"], n_boot, SEED),
    f"{champion} vs rule_based": paired_bootstrap_auc_diff(yte, test_pd[champion], test_pd["rule_based"], n_boot, SEED),
    "lightgbm vs xgboost": paired_bootstrap_auc_diff(yte, test_pd["lightgbm"], test_pd["xgboost"], n_boot, SEED),
}).T
print(f"champion test AUC {comparison.loc[champion, 'test_auc']:.4f}, 95% bootstrap CI [{ci[0]:.4f}, {ci[1]:.4f}]")
sig
'''),
        md("""
A difference is significant when its 95% CI excludes 0. LightGBM vs XGBoost is the comparison to watch. If its
CI straddles 0, the two are indistinguishable and the pre-registered rule decides.
"""),
        md("## 5. Test-set diagnostics for all models"),
        code('''\
# fixed entity -> colour mapping, used by every figure below
colors = {"lightgbm": BLUE, "xgboost": ORANGE, "woe_logistic": AQUA, "rule_based": YELLOW}
fig = pt.subplots(1, 2, titles=("ROC curve, all models", f"Calibration, {champion} (10 equal-count bins)"),
                  horizontal_spacing=0.12)
for name in colors:
    fpr, tpr, thr = roc_curve(yte, test_pd[name])
    keep = np.unique(np.r_[0, np.linspace(0, len(fpr) - 1, 400).astype(int), len(fpr) - 1])   # thin for file size
    fig.add_trace(go.Scatter(x=fpr[keep], y=tpr[keep], mode="lines", line=dict(color=colors[name], width=2),
                             name=f"{name} · AUC {comparison.loc[name, 'test_auc']:.3f}", legendgroup=name,
                             customdata=np.clip(thr[keep], 0, 1),
                             hovertemplate=f"<b>{name}</b><br>FPR %{{x:.3f}} · TPR %{{y:.3f}}"
                                           "<br>PD cut-off %{customdata:.3f}<extra></extra>"), row=1, col=1)
fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=INK2, width=1, dash="dot"),
                         name="random", hoverinfo="skip", showlegend=False), row=1, col=1)
ev_c = evaluate(yte, test_pd[champion])
cc = pd.DataFrame(ev_c["calibration_curve"])
lim = float(max(cc["mean_pd"].max(), cc["observed_rate"].max()) * 1.08)
fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", line=dict(color=INK2, width=1.2, dash="dash"),
                         name="perfect calibration", hoverinfo="skip"), row=1, col=2)
fig.add_trace(go.Scatter(x=cc["mean_pd"], y=cc["observed_rate"], mode="lines+markers", showlegend=False,
                         line=dict(color=colors[champion]), marker=dict(color=colors[champion], size=10),
                         customdata=cc[["bin", "n"]].to_numpy(), legendgroup=champion,
                         hovertemplate="bin %{customdata[0]} (n = %{customdata[1]:,})<br>mean PD <b>%{x:.1%}</b>"
                                       "<br>observed <b>%{y:.1%}</b><extra></extra>"), row=1, col=2)
fig.update_xaxes(title_text="false positive rate", range=[0, 1], row=1, col=1)
fig.update_yaxes(title_text="true positive rate", range=[0, 1.02], row=1, col=1)
fig.update_xaxes(title_text="mean predicted PD", tickformat=".0%", range=[0, lim], row=1, col=2)
fig.update_yaxes(title_text="observed default rate", tickformat=".0%", range=[0, lim], row=1, col=2)
fig.update_layout(hovermode="closest")
pt.show(fig, height=480, title="Test set: GBMs lead on ranking; the champion is well calibrated", name="train_roc_calibration")
'''),
        code('''\
dec = pd.DataFrame(ev_c["deciles"])
fig = go.Figure()
fig.add_trace(go.Bar(x=dec["decile"], y=dec["bad_rate"], name="observed bad rate", marker_color=colors[champion],
                     customdata=dec[["n", "bads", "cum_bad_capture"]].to_numpy(),
                     hovertemplate="decile %{x}<br>observed <b>%{y:.1%}</b> (%{customdata[1]:.0f} of %{customdata[0]:,.0f})"
                                   "<br>cumulative bads captured %{customdata[2]:.0%}<extra></extra>"))
fig.add_trace(go.Scatter(x=dec["decile"], y=dec["mean_pd"], name="mean predicted PD", mode="lines+markers",
                         line=dict(color=INK, width=1.6), marker=dict(color=INK, size=7),
                         hovertemplate="decile %{x}<br>mean PD <b>%{y:.1%}</b><extra></extra>"))
fig.update_xaxes(title_text="score decile (1 = riskiest)", tickmode="linear", dtick=1)
fig.update_yaxes(title_text="default rate", tickformat=".0%", rangemode="tozero")
pt.show(fig, height=420, title=f"Bad rate falls monotonically across deciles ({champion}, test)", name="train_deciles")
dec[["decile", "n", "bads", "bad_rate", "mean_pd", "cum_bad_capture"]]
'''),
        md("## 6. Thresholds and the credit policy"),
        code('''\
pol = config.policy()["thresholds"]
pva = valid_pd[champion]
t_cost = cost_optimal_threshold(yva, pva, tcfg["cost_fn"], tcfg["cost_fp"])
t_f1 = f1_optimal_threshold(yva, pva)
p = test_pd[champion]
approve = p <= pol["approve_max_pd"]; reject = p >= pol["reject_min_pd"]
print(f"cost-optimal threshold (FN:FP = {tcfg['cost_fn']:.0f}:{tcfg['cost_fp']:.0f}, chosen on validation): {t_cost:.3f}")
print(f"F1-optimal threshold (validation): {t_f1:.3f}")
print(f"policy bands on test: auto-approve PD ≤ {pol['approve_max_pd']} -> {approve.mean():.1%} of accounts, "
      f"bad rate {yte[approve].mean():.1%}; reject PD ≥ {pol['reject_min_pd']} -> {reject.mean():.1%}, "
      f"bad rate {yte[reject].mean():.1%}; between -> manual review {(~approve & ~reject).mean():.1%}")
'''),
        code('''\
edges = np.linspace(0, 1, 51)
mids, w = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]
fig = go.Figure()
for lab, mask, color in [("repaid", yte == 0, BLUE), ("defaulted", yte == 1, ORANGE)]:
    counts, _ = np.histogram(p[mask], bins=edges)
    fig.add_trace(go.Bar(x=mids, y=counts, width=w * 0.94, name=lab, marker_color=color, marker_cornerradius=2,
                         hovertemplate=f"{lab}<br>PD %{{x:.0%}} ± {w / 2:.0%}<br><b>%{{y:,}}</b> accounts<extra></extra>"))
# decision bands use the reserved status colours, always with a text label
bands = [(0, pol["approve_max_pd"], "#0aac23", f"auto-approve {approve.mean():.0%}"),
         (pol["approve_max_pd"], pol["reject_min_pd"], "#fbb315", f"manual review {(~approve & ~reject).mean():.0%}"),
         (pol["reject_min_pd"], 1, "#dc3c3d", f"reject {reject.mean():.0%}")]
for k, (x0, x1, col, text) in enumerate(bands):
    fig.add_vrect(x0=x0, x1=x1, fillcolor=col, opacity=0.09, line_width=0, layer="below")
    # band labels sit above the plot area; the narrow approve band is anchored at its left edge
    fig.add_annotation(x=x0 if k == 0 else (x0 + x1) / 2, xanchor="left" if k == 0 else "center", y=1, yref="paper",
                       yanchor="bottom", text=f"<b>{text}</b>", showarrow=False, font=dict(size=11, color=INK))
for x, lab in [(t_cost, "cost-optimal"), (t_f1, "F1-optimal")]:
    fig.add_vline(x=x, line=dict(color=INK2, width=1, dash="dot"))
    fig.add_annotation(x=x, y=0.97, yref="paper", xanchor="left", yanchor="top", xshift=4, showarrow=False,
                       text=f"{lab} {x:.2f}", font=dict(size=10, color=INK2), bgcolor="rgba(255,255,255,0.8)")
fig.update_layout(barmode="stack", bargap=0)
fig.update_xaxes(title_text="predicted PD (test)", tickformat=".0%", range=[0, 1])
fig.update_yaxes(title_text="accounts")
pt.show(fig, height=460, title="Policy bands on the test PD distribution", name="train_policy_bands")
'''),
        md("""
The model's statistical thresholds are shown for reference only. Decisions use the versioned policy bands in
`configs/policy.yaml`, together with the knock-out and manual-review rules.

Read the band shares above as a statement about **risk appetite**, not about the model. With an 8% auto-approve
cut-off on a portfolio whose base default rate is 22%, most accounts land in manual review. Re-setting the bands
is a credit-committee decision (MODEL_DEVELOPMENT_DOCUMENT, limitations).
"""),
        md("## 7. Explainability (TreeSHAP on the champion)"),
        code('''\
sample = Xte.sample(min(2000, len(Xte)), random_state=SEED)
expl = ShapExplainer(models[champion]) if champion in ("lightgbm", "xgboost") else None
imp = pd.DataFrame(expl.global_importance(sample)).set_index("feature")["mean_abs_shap"]
from creditscore.features.engineering import FEATURE_DESCRIPTIONS
top = imp.head(15)[::-1]
fig = go.Figure(go.Bar(
    x=top.values, y=top.index, orientation="h", marker_color=colors[champion],
    text=[f"{v:.3f}" for v in top.values], textposition="outside", textfont=dict(color=INK, size=11), cliponaxis=False,
    customdata=[FEATURE_DESCRIPTIONS[f] for f in top.index],
    hovertemplate="<b>%{y}</b><br>mean |SHAP| %{x:.3f} log-odds<br>%{customdata}<extra></extra>"))
fig.update_xaxes(title_text="mean |SHAP| (log-odds), 2,000 test accounts", showgrid=True, gridcolor=GRID,
                 range=[0, float(top.max()) * 1.15])
fig.update_yaxes(showgrid=False, tickfont=dict(size=11, color=INK))
fig.update_layout(bargap=0.3)
pt.show(fig, height=560, title=f"What drives the {champion} PD: top 15 features by mean |SHAP|", name="train_shap_importance")
'''),
        code('''\
sv = expl.shap_values(sample)
j = list(sample.columns).index("pay_status_1")
jit = np.random.default_rng(0).uniform(-0.18, 0.18, len(sample))
md3 = sample["max_delay_3m"].clip(upper=4)
fig = go.Figure(go.Scatter(
    x=sample["pay_status_1"] + jit, y=sv[:, j], mode="markers",
    marker=dict(size=7, opacity=0.6, line=dict(width=0), color=md3, cmin=0, cmax=4,
                colorscale=[[0, "#84b9f3"], [0.5, "#2370cd"], [1, "#0e3d7e"]],
                colorbar=dict(title=dict(text="max_delay_3m", side="right"), thickness=12, outlinewidth=0,
                              tickvals=[0, 1, 2, 3, 4], ticktext=["0", "1", "2", "3", "4+"])),
    customdata=np.c_[sample["pay_status_1"], sample["max_delay_3m"]],
    hovertemplate="pay_status_1 = %{customdata[0]}<br>SHAP <b>%{y:+.3f}</b> log-odds"
                  "<br>max_delay_3m = %{customdata[1]}<extra></extra>"))
fig.add_hline(y=0, line=dict(color=INK2, width=1))
fig.update_xaxes(title_text="pay_status_1 (jittered)", tickmode="linear", dtick=1)
fig.update_yaxes(title_text="SHAP contribution (log-odds)")
pt.show(fig, height=440, title="SHAP dependence: the model steps up at 2+ months of delay", name="train_shap_dependence")
print("mean SHAP by pay_status_1:",
      {int(k): round(float(v), 3) for k, v in pd.Series(sv[:, j]).groupby(sample["pay_status_1"].to_numpy()).mean().items()})
'''),
        md("""
The model's response to `pay_status_1` is a step at **2 months' delay or more**. A 1-month delay gets a slightly
*negative* contribution from this particular feature, even though its observed default rate is high (notebook 01).
That risk is carried by correlated delinquency features instead (`max_delay_3m`, `months_since_delay`,
`n_delayed_*`). SHAP splits credit among correlated features, so importance should be read for the delinquency
group as a whole, not feature by feature.
"""),
        md("## 8. Fairness audit (protected attributes are not model inputs)"),
        code('''\
from creditscore.evaluation.fairness import fairness_report
fr = fairness_report(data["test"], yte, p, pol["approve_max_pd"])
tbl = pd.concat({attr: pd.DataFrame(r).set_index("group") for attr, r in fr["groups"].items()})
print("AIR flags (< 0.8):", fr["air_flags"] or "none")
tbl[["n", "bad_rate", "approval_rate", "adverse_impact_ratio", "tpr_flag_defaulters", "fpr_decline_good", "auc", "oe_ratio"]]
'''),
        md("""
Any group listed above has an adverse impact ratio below the four-fifths heuristic at the 8% approval cut-off. The
model does not use these attributes, so the gaps come through correlated behaviour. For example, the older group
has a higher observed bad rate in this data. **These flags are open.** Before any real use they need a
business-justification and less-discriminatory-alternative review (MODEL_DEVELOPMENT_DOCUMENT §8).
"""),
        md("## 9. Reproducibility check against the registered champion"),
        code('''\
reg = read_registry()
bundle = load_bundle()
stored = json.loads((config.path("reports") / "model_report.json").read_text())
stored_cmp = pd.DataFrame(stored["comparison"]).set_index("model")[["valid_auc", "test_auc"]]
p_reg = bundle["calibrator"].transform(raw_pd(bundle["model"], Xte[bundle["features"]]))
check = pd.DataFrame({"notebook_valid_auc": comparison["valid_auc"], "report_valid_auc": stored_cmp["valid_auc"],
                      "notebook_test_auc": comparison["test_auc"], "report_test_auc": stored_cmp["test_auc"]})
check["same"] = np.isclose(check.notebook_test_auc, check.report_test_auc, atol=1e-9) & np.isclose(check.notebook_valid_auc, check.report_valid_auc, atol=1e-9)
print("registered champion:", reg["champion"], "| algorithm:", bundle["algorithm"])
print("champion chosen here:", champion, "| max |PD difference| vs registered model on test:",
      f"{np.abs(p_reg - test_pd[champion]).max():.2e}" if bundle["algorithm"] == champion else "n/a (different algorithm)")
check
'''),
        md("""
If every row shows `same = True`, the notebook, the training pipeline and the registered model agree. With the
seed and the number of trials fixed, the whole training run is deterministic.
"""),
    ]


NOTEBOOKS = {
    "01": ("01_eda.ipynb", nb_eda),
    "02": ("02_feature_engineering.ipynb", nb_features),
    "03": ("03_model_training.ipynb", nb_training),
}


def build(key: str, execute: bool) -> Path:
    fname, fn = NOTEBOOKS[key]
    nb = nbformat.v4.new_notebook()
    nb.cells = fn()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    out = NB_DIR / fname
    if execute:
        t0 = time.perf_counter()
        NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}}).execute()
        print(f"executed {fname} in {time.perf_counter() - t0:.0f}s")
    nbformat.write(nb, out)
    return out


def export_figures(nb_path: Path, width: int = 1100, scale: int = 2) -> list[Path]:
    """Write every named Plotly figure in an executed notebook to docs/figures/<name>.png.

    The PNGs are rendered from the figure JSON stored in the notebook output (the same figure the notebook shows),
    with kaleido, which drives a local Chrome/Chromium. GitHub cannot render Plotly output; the README embeds these.
    """
    import json

    import plotly.io as pio

    nb = nbformat.read(nb_path, as_version=4)
    figs, paths = [], []
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            spec = out.get("data", {}).get("application/vnd.plotly.v1+json")
            if not spec:
                continue
            name = (spec.get("layout", {}).get("meta") or {}).get("figure_name")
            if name:
                figs.append(pio.from_json(json.dumps(spec)))
                paths.append(FIG_DIR / f"{name}.png")
    if figs:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        pio.write_images(figs, paths, width=width, scale=scale)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=sorted(NOTEBOOKS), action="append")
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--no-figures", action="store_true", help="skip the PNG export to docs/figures")
    ap.add_argument("--figures-only", action="store_true", help="export PNGs from the saved notebooks, no execution")
    args = ap.parse_args()
    NB_DIR.mkdir(exist_ok=True)
    for key in args.only or sorted(NOTEBOOKS):
        path = NB_DIR / NOTEBOOKS[key][0]
        if not args.figures_only:
            path = build(key, not args.no_exec)
            print("wrote", path.relative_to(ROOT))
        if not args.no_figures and not args.no_exec:
            pngs = export_figures(path)
            print(f"exported {len(pngs)} figures:", ", ".join(p.name for p in pngs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
