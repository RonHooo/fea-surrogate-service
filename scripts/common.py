"""Designs of each set with their stored FE graphs and the exact parameters the graphs were built from.

The coarse graphs of the DOE and OOD designs were meshed from the float32 parameters stored in the
.npz files, and gmsh gives a slightly different mesh for the float64 values (see docs/plan.md).
So the service is given the float32 values, and its mesh is then node for node the stored graph.
The shifted designs were meshed from the full geometry stored as JSON in data/raw.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from service.config import BRACKET_ROOT, GNN_ROOT, add_companion_paths  # noqa: E402

add_companion_paths()

from gnnsurrogate.data import PARAM_NAMES, load_dataset, split_dataset  # noqa: E402

FAMILY = ("W", "H", "z_mount", "x_bolt", "L_b")
RESULTS = REPO / "results"
SELECTION = ("val", "ood")
FINAL = ("test", "shift")


def load_sets() -> dict:
    graphs = load_dataset(GNN_ROOT / "data/coarse", GNN_ROOT / "data/graphs_coarse.pt")
    train, val, test, ood = split_dataset(graphs, seed=0)
    shift = [g for g in graphs if g.meta["split"] == "shift"]
    return dict(train=train, val=val, test=test, ood=ood, shift=shift)


def design_params(g) -> dict:
    """Parameters that reproduce the stored coarse mesh of graph g."""
    name = g.meta["name"]
    if g.meta["split"] == "shift":
        z = np.load(GNN_ROOT / "data/raw" / f"{name}.npz")
        geom = json.loads(str(z["geom"]))
        return {k: float(geom[k]) for k in PARAM_NAMES + list(FAMILY)}
    return {k: float(v) for k, v in zip(PARAM_NAMES, g.meta["params_raw"])}


def fe_times() -> dict:
    """FE wall time per design from the bracket-fea DOE (1 thread, 4 jobs in parallel on the M3)."""
    df = pd.read_csv(BRACKET_ROOT / "results/doe/doe_results.csv")
    return {f"{r.split}_{int(r.id):04d}": float(r.t_total) for r in df.itertuples()}


def same_mesh(mesh, g) -> bool:
    pos = g.pos.numpy()
    return mesh.nodes.shape == pos.shape and bool(np.abs(mesh.nodes.astype(np.float32) - pos).max() < 1e-4)
