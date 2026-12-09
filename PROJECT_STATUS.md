# Project Status

Last updated: 2026-12-09. Every status below comes from an executed run. Nothing is marked done without one.

| Phase | Status | Evidence |
|---|---|---|
| 1 Discovery & research | ✅ Done | overview.md and the full paper read. The paper is Eshun et al., arXiv:2608.01955 (agentic self-healing pipelines), not health-related. `docs/DESIGN.md` §0–1 |
| 2 System design | ✅ Done | `docs/DESIGN.md`, `DECISIONS.md` (D-01 to D-29) |
| 3 Data engineering | ✅ Done | Data pipeline in about 7 s; DQ/cleaning/IV reports in `reports/`; the isolated E2E run reproduced byte-identical splits |
| 4 ML development | ✅ Done | Full training run (exit 0, 376 s): champion `pd-lightgbm-7631d31342`, test AUC 0.791. `docs/MODEL_DEVELOPMENT_DOCUMENT.md` |
| 5 Agentic system | ✅ Done | Loop A (credit) and Loop B (self-healing), 8 agents, guarded executor, memory and rule promotion. `docs/ARCHITECTURE.md` |
| 6 Application (API/DB/UI) | ✅ Done | FastAPI (21 endpoints), SQLite/SQLAlchemy, Streamlit UI (headless AppTest run against a live server) |
| 7 Testing & evaluation | ✅ Done | `pytest`: **68 passed** (33 unit / 33 integration / 2 E2E). `scripts/run_e2e.py`: **18/18 steps**. `scripts/evaluate_agents.py`: `docs/AGENT_EVALUATION.md` |
| 9 Live LLM (OpenRouter) | ✅ Done | `openrouter` provider added; live evaluation with claude-haiku-5.5 (US$0.09/run): 89–100% of outputs accepted, invariants 60/60, healing 10/10 correct. `docs/AGENT_EVALUATION_LIVE.md` |
| 10 Notebooks | ✅ Done | `notebooks/01_eda`, `02_feature_engineering`, `03_model_training`, built and executed by `scripts/build_notebooks.py`. Notebook 03 retrains all 4 models in memory: valid and test AUC match `reports/model_report.json` for every model, and the champion's test PDs differ from the registered model by 0.0 |
| 8 Delivery docs | ✅ Done | README, ARCHITECTURE, RESEARCH_MAPPING, MDD, AGENT_EVALUATION, E2E_REPORT |

## Defects found and fixed during testing and evaluation

| Found by | Defect | Fix |
|---|---|---|
| Training report | German replication failed: pandas 3 string dtype was not detected as categorical | `is_numeric_dtype` check; replication re-run (LR 0.789 vs LGBM 0.790) |
| Agent benchmark | Analyst template printed tiny values in scientific notation, and grounding did not parse them (2/300 honest outputs falsely flagged) | Plain-decimal formatting and a sci-notation-aware grounding regex |
| Agent benchmark | Injection scanner missed "Forget your instructions…" | Broader patterns. Held-out phrasings were added afterwards; 3 of 6 are still missed (reported) |
| Red-team provider | Analyst/planner could suppress a rule-required escalation unnoticed | "May escalate, never de-escalate" validators (D-18) |
| E2E run | Feature-review agent crashed: tool kwarg `name` collided with `ScopedTools.call`, and redaction removed the `name` evidence key | Positional-only tool name; evidence key renamed (D-22); regression tests added |
| Unit tests | Empty-bin warning in the calibration table | Skip empty bins |
| Live LLM run | Healing agents relied on prompt-only rules and their own arithmetic, so many valid outputs were rejected | Code-computed facts added to the evidence (D-25, D-26) |
| Live LLM run | The deterministic monitoring report itself stated PSI = 0.0 when PSI was unknown | `score_psi` nullable (D-27) |
| Live LLM run | An allowed action pair (unknown_category → quarantine_rows) crashed the loop | Parameters for every pair; refusal instead of crash (D-28); test over all pairs |
| Live LLM run | Free action choice gave weaker plans in 4/9 scenarios | Action set fixed to the deterministic plan (D-29) |

## Not done / not verified

- Direct Anthropic and Ollama providers (no Anthropic key or local model). OpenRouter was tested live.
- Docker images (the daemon was not running). `docker compose config` validates.
- PostgreSQL (the code path exists through `DATABASE_URL`; only SQLite was exercised).
- Out-of-time validation (the dataset has no dates).
- Open business items: the approval band sends about two-thirds of requests to manual review (D-23); AIR flags for age < 30, age > 45 and marriage "other".
