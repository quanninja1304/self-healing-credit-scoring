"""Ingestion: download -> checksum -> parse -> canonical columns -> parquet + lineage manifest."""
from __future__ import annotations

import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

from creditscore import config
from creditscore.data.contract import SOURCE_RENAME
from creditscore.logging_utils import get_logger, timed

log = get_logger("ingest")


class IngestionError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def download(url: str, dest: Path, expected_sha256: str | None, retries: int = 3) -> Path:
    """Idempotent download with checksum verification and retry."""
    if dest.exists() and (expected_sha256 is None or sha256_file(dest) == expected_sha256):
        return dest
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            digest = sha256_bytes(resp.content)
            if expected_sha256 and digest != expected_sha256:
                raise IngestionError(f"checksum mismatch for {url}: {digest} != {expected_sha256}")
            dest.write_bytes(resp.content)
            return dest
        except (requests.RequestException, IngestionError) as exc:  # pragma: no cover - network
            last_err = exc
            time.sleep(2 * attempt)
    raise IngestionError(f"download failed after {retries} attempts: {last_err}")


def _write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def ingest_primary(force: bool = False) -> Path:
    """Fetch the UCI Taiwan dataset and write ``data/raw/accounts.parquet`` (canonical names)."""
    cfg = config.settings()["data"]["primary"]
    raw_dir = config.path("raw")
    out = raw_dir / "accounts.parquet"
    if out.exists() and not force:
        return out
    with timed(log, "ingest_primary", source=cfg["url"]) as info:
        zpath = download(cfg["url"], raw_dir / "uci_taiwan.zip", cfg["sha256"])
        with zipfile.ZipFile(zpath) as zf:
            data = zf.read(cfg["member"])
        df = pd.read_excel(io.BytesIO(data), header=1, engine="xlrd")
        missing = set(SOURCE_RENAME) - set(df.columns)
        if missing:
            raise IngestionError(f"source schema changed; missing columns {sorted(missing)}")
        df = df.rename(columns=SOURCE_RENAME)[list(SOURCE_RENAME.values())]
        df.to_parquet(out, index=False)
        info.update(rows=len(df), cols=df.shape[1])
        _write_manifest(raw_dir / "accounts.manifest.json", {
            "stage": "ingest", "source": cfg["url"], "licence": cfg["licence"],
            "zip_sha256": sha256_file(zpath), "member": cfg["member"],
            "rows": len(df), "columns": list(df.columns),
            "output": out.name, "output_sha256": sha256_file(out),
            "column_mapping": SOURCE_RENAME, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
    return out


GERMAN_COLS = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount", "savings",
    "employment", "installment_rate", "personal_status", "other_debtors", "residence_since",
    "property", "age", "other_installment_plans", "housing", "existing_credits", "job",
    "num_dependents", "telephone", "foreign_worker", "target",
]


def ingest_german() -> pd.DataFrame:
    """Supplementary dataset (Statlog German Credit). target: 1 = bad, 0 = good."""
    cfg = config.settings()["data"]["supplementary"]
    raw_dir = config.path("raw")
    zpath = download(cfg["url"], raw_dir / "uci_german.zip", cfg["sha256"])
    with zipfile.ZipFile(zpath) as zf:
        text = zf.read(cfg["member"]).decode("ascii")
    df = pd.read_csv(io.StringIO(text), sep=r"\s+", header=None, names=GERMAN_COLS)
    df["target"] = (df["target"] == 2).astype(int)
    return df
