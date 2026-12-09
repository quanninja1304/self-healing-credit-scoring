"""Data pipeline: ingest -> validate -> clean -> split -> features -> processed store (+ manifests)."""
from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from creditscore import config
from creditscore.data.cleaning import clean
from creditscore.data.ingest import ingest_primary, sha256_file
from creditscore.data.validation import profile_frame, validate
from creditscore.features.engineering import FEATURE_DESCRIPTIONS, FEATURES, PROTECTED, FeatureBuilder
from creditscore.features.woe import WoeTransformer, iv_strength
from creditscore.logging_utils import get_logger, timed

log = get_logger("data_pipeline")


def split_frame(df: pd.DataFrame, seed: int = config.SEED) -> dict[str, pd.DataFrame]:
    fr = config.settings()["data"]["split"]
    train, rest = train_test_split(df, train_size=fr["train"], stratify=df[config.TARGET], random_state=seed)
    rel_valid = fr["valid"] / (fr["valid"] + fr["test"])
    valid, test = train_test_split(rest, train_size=rel_valid, stratify=rest[config.TARGET], random_state=seed)
    return {"train": train.reset_index(drop=True), "valid": valid.reset_index(drop=True),
            "test": test.reset_index(drop=True)}


def run(force_ingest: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    reports = config.path("reports")
    processed = config.path("processed")
    reference = config.path("reference")

    raw_path = ingest_primary(force=force_ingest)
    raw = pd.read_parquet(raw_path)

    with timed(log, "validate_raw"):
        dq = validate(raw, dataset="uci_taiwan_raw")
    (reports / "data_quality_raw.json").write_text(dq.model_dump_json(indent=2))

    with timed(log, "clean"):
        cleaned, clean_log = clean(raw)
    dq_clean = validate(cleaned.drop(columns=["edu_code_undocumented", "has_credit_balance"]),
                        dataset="uci_taiwan_clean")
    (reports / "data_quality_clean.json").write_text(dq_clean.model_dump_json(indent=2))
    (reports / "cleaning_log.json").write_text(json.dumps(clean_log, indent=2))

    splits = split_frame(cleaned)
    builder = FeatureBuilder(tuple(config.settings()["features"]["winsor_quantiles"])).fit(splits["train"])
    builder.save(config.path("artifacts") / "feature_builder.json")

    manifest: dict[str, Any] = {"stage": "features", "features": FEATURES, "protected_audit_only": PROTECTED,
                                "splits": {}, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for name, part in splits.items():
        feats = builder.transform(part)
        out = pd.concat([part[[config.ID_COL, *PROTECTED, config.TARGET]].reset_index(drop=True),
                         feats.reset_index(drop=True)], axis=1)
        p = processed / f"{name}.parquet"
        out.to_parquet(p, index=False)
        # canonical (pre-feature) records are kept for serving-path parity tests and monitoring batches
        part.to_parquet(processed / f"{name}_accounts.parquet", index=False)
        manifest["splits"][name] = {"rows": len(out), "bad_rate": round(float(out[config.TARGET].mean()), 4),
                                    "sha256": sha256_file(p)}

    # Reference profile (train, canonical columns) for drift / unit-change detection at serving time
    train_acc = splits["train"]
    ref_profile = profile_frame(train_acc, [c for c in train_acc.columns if c != config.TARGET])
    (reference / "profile.json").write_text(json.dumps(ref_profile, indent=2))

    # IV table (train only) -> feature selection evidence for MDD
    train_feats = pd.read_parquet(processed / "train.parquet")
    woe = WoeTransformer(config.settings()["features"]["woe_bins"]).fit(train_feats[FEATURES], train_feats[config.TARGET])
    iv = woe.iv_table()
    iv_rows = [{"feature": f, "iv": round(float(v), 4), "strength": iv_strength(float(v)),
                "description": FEATURE_DESCRIPTIONS[f]} for f, v in iv.items()]
    (reports / "feature_iv.json").write_text(json.dumps(iv_rows, indent=2))
    manifest["iv_top5"] = iv_rows[:5]
    (processed / "manifest.json").write_text(json.dumps(manifest, indent=2))

    summary = {"raw_dq": dq.summary(), "clean_dq": dq_clean.summary(), "cleaning": {
        r["id"]: r["rows_affected"] for r in clean_log["rules"]}, "splits": manifest["splits"],
        "duration_s": round(time.perf_counter() - t0, 2)}
    log.info("data_pipeline.done", extra={"extra_fields": summary})
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
