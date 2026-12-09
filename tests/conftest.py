"""Test configuration: an isolated SQLite database per session; deterministic mock LLM provider."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_TMP = Path(tempfile.mkdtemp(prefix="creditscore-tests-"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["LLM_PROVIDER"] = "mock"

from creditscore import config  # noqa: E402  (import after env is set)
from creditscore.data.contract import MONTHS  # noqa: E402

ROOT = config.ROOT
HAS_MODEL = (ROOT / "artifacts" / "registry.json").exists() and (ROOT / "data" / "processed" / "test_accounts.parquet").exists()
requires_model = pytest.mark.skipif(not HAS_MODEL, reason="run the data + training pipelines first")


def make_accounts(n: int = 200, seed: int = 0, with_target: bool = True) -> pd.DataFrame:
    """Synthetic canonical account records that satisfy the data contract."""
    rng = np.random.default_rng(seed)
    d: dict = {"client_id": np.arange(1, n + 1), "credit_limit": rng.choice([20_000, 50_000, 120_000, 300_000], n).astype(float),
               "sex": rng.integers(1, 3, n), "education": rng.integers(1, 5, n), "marriage": rng.integers(1, 4, n),
               "age": rng.integers(21, 70, n)}
    for m in MONTHS:
        d[f"pay_status_{m}"] = rng.choice([-1, 0, 1, 2], n, p=[0.4, 0.4, 0.15, 0.05])
    for m in MONTHS:
        d[f"bill_amt_{m}"] = rng.uniform(0, 80_000, n).round(0)
    for m in MONTHS:
        d[f"pay_amt_{m}"] = rng.uniform(0, 8_000, n).round(0)
    if with_target:
        d["default_next_month"] = rng.binomial(1, 0.22, n)
    return pd.DataFrame(d)


@pytest.fixture
def accounts() -> pd.DataFrame:
    return make_accounts()


@pytest.fixture
def store(tmp_path):
    from creditscore.database.repo import Store
    return Store(f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}")


@pytest.fixture(scope="session")
def scorer():
    if not HAS_MODEL:
        pytest.skip("no trained model")
    from creditscore.models.predict import ScoringService
    return ScoringService()


@pytest.fixture(scope="session")
def test_accounts() -> pd.DataFrame:
    if not HAS_MODEL:
        pytest.skip("no processed data")
    return pd.read_parquet(ROOT / "data" / "processed" / "test_accounts.parquet")


def application_from_row(row: pd.Series, factor: float = 1.3, **overrides):
    from creditscore.decision.schemas import CreditApplication
    ints = {"client_id", "education", "sex", "marriage", "age"}
    rec = {k: (int(row[k]) if k in ints or k.startswith("pay_status") else float(row[k]))
           for k in CreditApplication.model_fields if k in row.index}
    rec["requested_limit"] = rec["credit_limit"] * factor
    rec.update(overrides)
    return CreditApplication(**rec)
