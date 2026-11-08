"""Where the companion repositories, model weights and reference artifacts are.

Locally the two companion repositories sit next to this one. In the containers they are copied to
/opt at build time, and the environment variables below point there.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GNN_ROOT = Path(os.environ.get("GNN_ROOT", REPO.parent / "gnn-fea-surrogate"))
BRACKET_ROOT = Path(os.environ.get("BRACKET_ROOT", REPO.parent / "bracket-fea"))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", GNN_ROOT / "results" / "runs"))
ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", REPO / "artifacts"))
RUNS = ("transformer_s0", "transformer_s1", "transformer_s2")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "transformer_s0-s2")


def add_companion_paths() -> None:
    for p in (GNN_ROOT, GNN_ROOT / "scripts", BRACKET_ROOT, BRACKET_ROOT / "studies"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
