"""Peer-group evidence: observed default rate among the most similar *training* accounts.

Provides an independent, model-free sanity check that the analyst agent can cite ("similar accounts
defaulted at X%"). It never changes the PD; a large gap is a reason to escalate to a human.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from creditscore import config
from creditscore.features.engineering import FEATURES


class PeerIndex:
    def __init__(self, k: int = 50):
        train = pd.read_parquet(config.path("processed") / "train.parquet")
        self.k = k
        self.scaler = StandardScaler().fit(train[FEATURES])
        self.nn = NearestNeighbors(n_neighbors=k).fit(self.scaler.transform(train[FEATURES]))
        self.y = train[config.TARGET].to_numpy()

    def peers(self, features: dict[str, float]) -> dict[str, Any]:
        x = self.scaler.transform(pd.DataFrame([features])[FEATURES])
        dist, idx = self.nn.kneighbors(x)
        rate = float(self.y[idx[0]].mean())
        return {"k": self.k, "peer_default_rate": round(rate, 4), "mean_distance": round(float(dist.mean()), 4),
                "source": "training split nearest neighbours (standardised features)"}


@lru_cache(maxsize=1)
def peer_index() -> PeerIndex:
    return PeerIndex()

