"""Centralised configuration: YAML files in ``configs/`` plus environment overrides.

Environment variables (see ``.env.example``):
    CS_ROOT            project root (default: repository root)
    DATABASE_URL       SQLAlchemy URL (default: sqlite file under artifacts/)
    LLM_PROVIDER       mock | anthropic | ollama | openrouter
    ANTHROPIC_MODEL, OLLAMA_URL, OLLAMA_MODEL, OPENROUTER_MODEL, OPENROUTER_URL (key: OPENROUTER_API_KEY)
    CS_FAST            "1" -> fewer Optuna trials / bootstrap iterations (demo & tests)
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


def _find_root() -> Path:
    env = os.getenv("CS_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs" / "config.yaml").exists():
            return parent
    return Path.cwd()


ROOT: Path = _find_root()


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no dependency); never overrides already-set variables."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


def load_yaml(name: str) -> dict[str, Any]:
    with open(ROOT / "configs" / name, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def settings() -> dict[str, Any]:
    cfg = load_yaml("config.yaml")
    db_url = os.getenv("DATABASE_URL")
    if db_url:
        cfg["database"]["url"] = db_url
    elif cfg["database"]["url"].startswith("sqlite:///") and not cfg["database"]["url"].startswith("sqlite:////"):
        rel = cfg["database"]["url"].removeprefix("sqlite:///")
        cfg["database"]["url"] = f"sqlite:///{(ROOT / rel).as_posix()}"
    llm = cfg["llm"]
    llm["provider"] = os.getenv("LLM_PROVIDER", llm["provider"])
    llm["anthropic_model"] = os.getenv("ANTHROPIC_MODEL", llm["anthropic_model"])
    llm["ollama_url"] = os.getenv("OLLAMA_URL", llm["ollama_url"])
    llm["ollama_model"] = os.getenv("OLLAMA_MODEL", llm["ollama_model"])
    llm["openrouter_model"] = os.getenv("OPENROUTER_MODEL", llm["openrouter_model"])
    llm["openrouter_url"] = os.getenv("OPENROUTER_URL", llm["openrouter_url"])
    return cfg


def fast_mode() -> bool:
    return os.getenv("CS_FAST", "0") == "1"


def path(key: str) -> Path:
    p = ROOT / settings()["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


@lru_cache(maxsize=1)
def policy() -> dict[str, Any]:
    return load_yaml("policy.yaml")


@lru_cache(maxsize=1)
def actions() -> dict[str, Any]:
    return load_yaml("actions.yaml")


@lru_cache(maxsize=1)
def monitoring() -> dict[str, Any]:
    return load_yaml("monitoring.yaml")


SEED: int = settings()["project"]["seed"]
TARGET: str = settings()["data"]["target"]
ID_COL: str = settings()["data"]["id_column"]
