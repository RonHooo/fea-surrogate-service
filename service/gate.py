"""Routing rule: send a design to FEA when the chosen score is above the threshold set on val."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ARTIFACTS

VAL_FEA_FRACTION = 0.10


def val_threshold(val_scores, max_fraction: float = VAL_FEA_FRACTION) -> float:
    """Threshold t such that at most max_fraction of the val designs have score > t:
    t = the (n_allowed + 1)-th highest val score (the 7th of 60 for 10 %)."""
    s = np.sort(np.asarray(val_scores, dtype=float))[::-1]
    n_allowed = int(np.floor(max_fraction * len(s) + 1e-9))
    return float(s[n_allowed])


@dataclass
class Gate:
    score: str
    threshold: float

    def route_to_fea(self, scores: dict) -> bool:
        return bool(scores[self.score] > self.threshold)

    @classmethod
    def load(cls, path: str | Path = ARTIFACTS / "gate.json") -> "Gate":
        d = json.loads(Path(path).read_text())
        return cls(d["score"], float(d["threshold"]))
