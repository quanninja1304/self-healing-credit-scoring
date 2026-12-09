"""Incident memory (paper P5 'memory is the moat') and rule promotion (paper Layer 7 -> Layer 4).

Retrieval: TF-IDF cosine similarity over a short structured text of each resolved incident
(signature tokens, category, columns, summary). Promotion: a signature resolved >= N times with the same
verified action list becomes a deterministic rule; future occurrences skip agent reasoning entirely.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from creditscore import config
from creditscore.database.repo import Store


def incident_text(inc: dict[str, Any]) -> str:
    sig = inc.get("signature", "").replace("|", " ").replace(":", "_")
    cols = " ".join(inc.get("evidence", {}).get("affected_columns", []))
    return f"{sig} {inc.get('category', '')} {cols} {inc.get('summary', '')}"


class IncidentMemory:
    def __init__(self, store: Store):
        self.store = store

    def similar(self, query: dict[str, Any], k: int = 3, min_sim: float = 0.25) -> list[dict[str, Any]]:
        past = [i for i in self.store.incidents(limit=500) if i["status"] == "resolved" and i["id"] != query.get("id")]
        if not past:
            return []
        docs = [incident_text(i) for i in past]
        vec = TfidfVectorizer(token_pattern=r"[A-Za-z0-9_]+").fit(docs + [incident_text(query)])
        sims = cosine_similarity(vec.transform([incident_text(query)]), vec.transform(docs))[0]
        ranked = sorted(zip(sims, past), key=lambda t: -t[0])[:k]
        return [{"incident_id": i["id"], "similarity": round(float(s), 3), "category": i["category"],
                 "actions": [a["action"] for a in i["plan"].get("actions", [])],
                 "verified": bool(i["verification"].get("passed")), "provenance": i["provenance"]}
                for s, i in ranked if s >= min_sim]

    def promote_patterns(self) -> list[dict[str, Any]]:
        n_min = config.actions()["promotion"]["min_verified_occurrences"]
        existing = self.store.promoted_rules()
        groups: Counter = Counter()
        cats: dict[tuple, str] = {}
        for i in self.store.incidents(limit=1000):
            if i["status"] != "resolved" or not i["verification"].get("passed") or i["resolved_by"] == "rule":
                continue
            acts = tuple(a["action"] for a in i["plan"].get("actions", []) if a.get("ok", True))
            if not acts:
                continue
            key = (i["signature"], acts)
            groups[key] += 1
            cats[key] = i["category"]
        promoted = []
        for (sig, acts), n in groups.items():
            if n >= n_min and sig not in existing:
                self.store.promote_rule(sig, cats[(sig, acts)], list(acts), n)
                self.store.audit("memory", "rule.promoted", sig[:64], {"signature": sig, "actions": list(acts), "support": n})
                promoted.append({"signature": sig, "actions": list(acts), "support": n})
        return promoted
