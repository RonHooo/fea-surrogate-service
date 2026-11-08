"""Inference path for one design given by its parameters, using the existing code of the companion
repositories: screen_designs.mesh_candidate -> data.graph_from_mesh -> evaluate.predict.

The three seed models are averaged: node fields node by node, graph outputs in log space.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import MODEL_DIR, RUNS, add_companion_paths

add_companion_paths()

from gnnsurrogate.data import PARAM_NAMES, Graph, collate, graph_from_mesh  # noqa: E402
from gnnsurrogate.evaluate import load_model, predict  # noqa: E402
from gnnsurrogate.train import PAD  # noqa: E402


@dataclass
class Mesh:
    nodes: np.ndarray
    tets: np.ndarray
    flags: np.ndarray
    mass_kg: float


@dataclass
class EnsembleOutput:
    node: np.ndarray        # (N, 4) u_x, u_y, u_z, von Mises: mean over seeds
    glob: np.ndarray        # (3,) log f1, log10 life, log peak von Mises: mean over seeds
    node_seeds: np.ndarray  # (S, N, 4)
    glob_seeds: np.ndarray  # (S, 3)
    emb: np.ndarray         # (S, 384) attention-pooling output of each seed

    @property
    def vm(self) -> np.ndarray:
        return self.node[:, 3]

    def scalars(self) -> dict:
        return dict(f1_hz=float(np.exp(self.glob[0])), life_h=float(10 ** self.glob[1]),
                    vm_max_mpa=float(np.exp(self.glob[2])))


def init_gmsh() -> None:
    """gmsh must be initialised in the main thread (it installs a signal handler). After that,
    mesh_bracket reuses the session, so it can be called from worker threads (one at a time)."""
    import gmsh
    if not gmsh.isInitialized():
        gmsh.initialize(interruptible=False)


class Surrogate:
    def __init__(self, model_dir: str | Path = MODEL_DIR, runs=RUNS, device: str = "cpu"):
        self.device = torch.device(device)
        self.models = [load_model(Path(model_dir) / r, self.device) for r in runs]
        self.runs = tuple(runs)
        self._mesh_lock = threading.Lock()   # gmsh is not thread safe

    def mesh(self, params: dict) -> Mesh:
        from screen_designs import mesh_candidate
        with self._mesh_lock:
            nodes, tets, flags, mass, _ = mesh_candidate(params)
        return Mesh(nodes, tets, flags, float(mass))

    @staticmethod
    def graph(mesh: Mesh, params: dict, name: str = "request") -> Graph:
        return graph_from_mesh(mesh.nodes, mesh.tets, mesh.flags, [params[k] for k in PARAM_NAMES], name=name)

    @torch.no_grad()
    def run_models(self, graph: Graph) -> EnsembleOutput:
        nodes, globs, embs = [], [], []
        for model, norm, cfg in self.models:
            (yn, gg), = predict(model, norm, [graph], self.device, cfg.get("targets", "vm"))
            b = collate([graph], *PAD).to(self.device)
            embs.append(model.pooled_embedding(b)[0].cpu().numpy())
            nodes.append(yn)
            globs.append(gg)
        node_seeds, glob_seeds = np.stack(nodes), np.stack(globs)
        return EnsembleOutput(node=node_seeds.mean(0), glob=glob_seeds.mean(0), node_seeds=node_seeds,
                              glob_seeds=glob_seeds, emb=np.stack(embs))
