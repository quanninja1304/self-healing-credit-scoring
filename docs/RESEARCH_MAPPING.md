# Research mapping: paper → credit-scoring platform

**Paper:** Eshun et al., *Agentic Self-Healing for Data & AI Pipelines: An Affordable Vendor-Agnostic Architecture
using Open-Source Software*, arXiv:2608.01955 (Aug 2026), supplied as `agen_selfhelath.pdf`. Despite the file
name, it is not about health.

**Nature of the paper:** a prescriptive reference architecture. Its §6 states that it reports *no empirical
evaluation*. Nothing below claims the paper's results; every "measured" figure comes from our own runs
(`docs/AGENT_EVALUATION.md`, `docs/E2E_REPORT.md`).

## 1. Mapping table

| Paper contribution | Original purpose | Use in credit scoring | Implementation | Measured result (this repo) |
|---|---|---|---|---|
| 8-stage loop: detect → triage → diagnose → plan → approve → remediate → verify → learn (§2.2, Fig. 5) | Recover failing data/ML pipelines | Incidents on scoring batches: schema change from the core-banking export, unit changes, type corruption, nulls, unknown codes, duplicates, out-of-range values, population drift, model decay | `orchestration/healing_workflow.py` (state graph with conditional edges and a retriage loop of at most 3) | Across 27 faulty batches: detection 100% vs 78% for static validation and 0% for a traditional pipeline. Category and action accuracy 100%. 0 false alarms on 13 clean batches |
| P3 *deterministic before generative* | Avoid LLM cost and hallucination on known failures | (a) Incidents are detected and categorised by contract checks and thresholds before any agent runs. (b) **Credit decisions are made only by the versioned policy** | `decision/policy.py`, `healing_agents.categorize`, deterministic fallback for every agent (`agents/base.py`) | 0 LLM calls on clean batches. 0 PD changes and 0 policy-outcome changes in 300 applications and 200 red-team applications |
| P4 guarded autonomy: version-controlled allowlist with risk tiers (Listing 1) | Bound what agents can execute | `configs/actions.yaml`: low tier is automatic with daily caps; medium tier needs a named human; high tier (`promote_model`) is never executed | `agents/executor.py` (`GuardedExecutor`) | Unit tests: non-allowlisted action refused, "never" tier refused, approval required, confidence pre-condition, quarantine size cap. Benchmark: 0.33 human approvals per fault |
| P2 LLM is a commodity behind a gateway | Swappable models, data residency | `mock` (default, deterministic, offline), `anthropic` (official SDK, `claude-opus-5-5`, JSON-schema output), `ollama` (local), `openrouter` (any model with structured output); plus a red-team `adversarial` provider used only for evaluation | `agents/llm_gateway.py` | Provider failure (50% of calls): 60/60 workflows completed. **OpenRouter exercised live** (`docs/AGENT_EVALUATION_LIVE.md`); direct Anthropic and Ollama not exercised |
| Redaction and data minimisation before LLM calls (§4.2) | Privacy | Client id, protected attributes and the free-text applicant note are removed. E-mail addresses and long digit strings are masked | `agents/redaction.py` | Test: no denied key in any provider payload. E2E: injection note absent from all agent I/O |
| P5 incident memory with retrieval-grounded diagnosis (L3) | Ground root-cause analysis in history | Incidents stored with signature, diagnosis, actions and provenance. TF-IDF retrieval of similar incidents is cited by the diagnosis agent | `agents/memory.py`, `database` tables `incidents` and `promoted_rules` | Diagnosis evidence includes similar incidents. Citations of unknown incident ids are rejected by a validator |
| Promotion of recurring patterns to deterministic rules (L7 → L4) | Cost and latency fall over time | A signature resolved and verified 3 times with the same actions becomes a rule. The next occurrence skips triage, diagnosis and planning | `IncidentMemory.promote_patterns`, `healing_workflow.rule_path` | LLM calls per schema-rename incident: 5 → 5 → 5 → **1** (rule) → 1 → 1 |
| Separate triage / diagnosis / planner / verifier agents (L4) | Each stage can be evaluated separately | Same split, plus a monitoring agent (narrative only) and, for Loop A, a credit risk analyst and decision support | `agents/healing_agents.py`, `agents/credit_agents.py` | Per-agent catch rates under red-team attack (AGENT_EVALUATION §2) |
| Approval gate and immutable audit (L5/L6) | Human oversight; security control | Human approval of medium-tier actions. Manual-review queue for MANUAL_REVIEW decisions. Agent identities are refused as approvers or reviewers. Hash-chained audit log | `database/repo.py` (`audit`, `verify_audit_chain`), API `/incidents/{id}/approve`, `/reviews/{id}` | E2E: agent approver gets 403, a double review gets 409, and editing one audit row on a database copy breaks the chain |
| Verification stage (L7) | No false "resolved" | Failing checks are re-run on the remediated copy. Drift and decay are never marked "verified" | `healing_agents.verification_*` | 0 faulty batches scored silently. A remediated batch's AUC equals the clean batch's AUC (0.803) |
| MLOps decay example (§5) | Retraining proposal with human promotion | Concept drift → AUC drop → `open_retraining_request` (medium tier) → human approval → file request. The champion is never changed by agents | `monitoring/drift.py`, executor `_a_open_retraining_request`, `registry.set_champion` (rejects agent or system identities) | E2E step: retraining request written, champion unchanged |

## 2. Where this implementation goes beyond the paper

| Addition | Why |
|---|---|
| A **grounding verifier** that rejects any narrative number not present in the evidence | The paper names hallucination as a risk (§6) but gives no control. Ours catches fabricated numbers 100% in the red-team run |
| **Invariant validators** per agent (PD immutable, outcome equals policy, may escalate but never de-escalate, actions allowed for the category) followed by deterministic fallback | Makes the LLM replaceable without trusting it |
| A **red-team provider** and a fault-injection benchmark | The paper proposes metrics (time to diagnosis, escalation rate, remediation precision) but does not measure them; we do |
| Two loops: the paper's pipeline loop (B) plus an application-assessment loop (A) | Credit decisions need explanation and escalation, which the paper does not cover |

## 3. What was deliberately not adopted

| Paper component | Reason |
|---|---|
| OpenTelemetry, Prometheus, Loki, OpenLineage/Marquez, Temporal/Argo, Slack approvals, pgvector | One service and 30k rows. Structured JSON logs, a perturbation-based lineage map, an in-process executor, API/UI approvals and TF-IDF are enough. The paper's own P6 recommends the smallest viable set |
| Vendor comparison (§3) | Procurement guidance, not relevant to credit risk |
| Free-form agent tool use (ReAct) | Tool calls are planned in code and scoped per agent (`agents/tools.py`). The LLM writes structured output from evidence it cannot choose. This is a deliberate safety trade-off (DECISIONS D-17) |

## 4. Honest assessment of the agentic contribution

- **Live run (OpenRouter, claude-haiku-5.5, `docs/AGENT_EVALUATION_LIVE.md`).** The first live run exposed problems
  the mock could not:
  - agents relied on rules stated only in prompts, or did their own arithmetic, so 11–89% of healing outputs were rejected;
  - one allowed-but-untested action combination crashed the loop;
  - free action choice produced weaker plans.

  After completing the evidence (D-25–D-27), fixing the crash (D-28) and fixing action sets to the deterministic
  plan (D-29), 89–100% of real outputs are accepted and every fault scenario ends correctly. Cost is about
  US$0.09 for 60 applications plus 10 incidents. **Conclusion:** in this system the LLM's value is in
  explanation and escalation narratives; action selection is better left to deterministic rules.

- **Measured value** comes from the loop structure (detect → … → verify) and the deterministic investigation
  tools. In mock mode the agents' text is template-generated, so the benchmark measures the *architecture and
  guardrails*, not the reasoning quality of any LLM.
- With a real LLM, the expected gain is in better narratives for novel incidents and for analyst reports. The
  guardrails ensure a worse LLM can only cause fallbacks, never wrong PDs, outcomes or actions. Two exceptions
  were observed in the red-team run: a confidence value within the tolerated +0.05 band, and a pattern-based
  injection scanner that missed 3 of 6 held-out phrasings. Neither can change PD, outcome or executed actions.
