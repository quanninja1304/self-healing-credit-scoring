"""File-based model registry: versioned bundles + model cards. Champion promotion is human-only."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import joblib

from creditscore import config


def _registry_path() -> Path:
    return config.path("artifacts") / "registry.json"


def read_registry() -> dict[str, Any]:
    p = _registry_path()
    if not p.exists():
        return {"champion": None, "models": []}
    return json.loads(p.read_text())


def _write_registry(reg: dict[str, Any]) -> None:
    _registry_path().write_text(json.dumps(reg, indent=2))


def save_bundle(bundle: dict[str, Any], card: dict[str, Any]) -> str:
    version = bundle["version"]
    d = config.path("artifacts") / "models" / version
    d.mkdir(parents=True, exist_ok=True)
    bp = d / "bundle.joblib"
    joblib.dump(bundle, bp)
    digest = hashlib.sha256(bp.read_bytes()).hexdigest()
    card = {**card, "version": version, "bundle_sha256": digest}
    (d / "model_card.json").write_text(json.dumps(card, indent=2, default=str))
    reg = read_registry()
    reg["models"] = [m for m in reg["models"] if m["version"] != version]
    reg["models"].append({"version": version, "algorithm": bundle["algorithm"], "status": "registered",
                          "registered_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          "bundle_sha256": digest, "test_auc": card.get("test_metrics", {}).get("roc_auc")})
    _write_registry(reg)
    return version


def set_champion(version: str, approver: str, reason: str) -> None:
    """Promotion requires a named human approver (actions.yaml: promote_model risk=high, never auto)."""
    if not approver or approver.lower().startswith(("agent", "auto", "system")):
        raise PermissionError("model promotion requires a named human approver")
    reg = read_registry()
    if not any(m["version"] == version for m in reg["models"]):
        raise KeyError(version)
    for m in reg["models"]:
        if m["version"] == version:
            m.update(status="champion", promoted_by=approver, promotion_reason=reason,
                     promoted_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        elif m.get("status") == "champion":
            m["status"] = "retired"
    reg["champion"] = version
    _write_registry(reg)


def load_bundle(version: str | None = None) -> dict[str, Any]:
    reg = read_registry()
    version = version or reg.get("champion")
    if not version:
        raise FileNotFoundError("no champion model registered; run the training pipeline first")
    return joblib.load(config.path("artifacts") / "models" / version / "bundle.joblib")


def load_card(version: str | None = None) -> dict[str, Any]:
    version = version or read_registry().get("champion")
    return json.loads((config.path("artifacts") / "models" / str(version) / "model_card.json").read_text())
