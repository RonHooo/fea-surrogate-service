"""The four uncertainty scores (definitions fixed in docs/plan.md before any score was computed).

S1  distance in the z-scored design variables to the nearest training design
S2  mean distance of the pooled embedding to the 5 nearest training designs, averaged over seeds
S3  disagreement of the seed models: ||std over seeds of the von Mises field|| / ||mean field||
S4  predictive standard deviation of a GP for log f1, fitted on the 280 training designs

The 280 training vectors are kept in memory and compared by brute force (280 x 384 numbers per
seed); there is nothing for a vector database to speed up at this size.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ARTIFACTS, add_companion_paths

add_companion_paths()

from gnnsurrogate import baselines  # noqa: E402
from gnnsurrogate.data import PARAM_NAMES  # noqa: E402

SCORES = ("S1", "S2", "S3", "S4")
K_NEAREST = 5


@dataclass
class Reference:
    train_params: np.ndarray   # (280, 6) raw design variables
    p_mean: np.ndarray         # (6,)
    p_std: np.ndarray          # (6,)
    train_emb: np.ndarray      # (S, 280, 384)
    gp: object                 # sklearn GaussianProcessRegressor for log f1
    names: list

    @classmethod
    def load(cls, folder: str | Path = ARTIFACTS) -> "Reference":
        folder = Path(folder)
        z = np.load(folder / "reference.npz")
        with open(folder / "gp_s4.pkl", "rb") as f:
            gp = pickle.load(f)
        return cls(z["train_params"], z["p_mean"], z["p_std"], z["train_emb"], gp, list(z["names"]))

    def save(self, folder: str | Path = ARTIFACTS) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "reference.npz", train_params=self.train_params, p_mean=self.p_mean,
                            p_std=self.p_std, train_emb=self.train_emb.astype(np.float32),
                            names=np.array(self.names))
        with open(folder / "gp_s4.pkl", "wb") as f:
            pickle.dump(self.gp, f)


def raw_params(params: dict) -> np.ndarray:
    return np.array([float(params[k]) for k in PARAM_NAMES])


def s1_param_distance(p_raw: np.ndarray, ref: Reference) -> float:
    z = (p_raw - ref.p_mean) / ref.p_std
    zt = (ref.train_params - ref.p_mean) / ref.p_std
    return float(np.linalg.norm(zt - z, axis=1).min())


def s2_embedding_distance(emb: np.ndarray, ref: Reference, k: int = K_NEAREST) -> float:
    per_seed = []
    for s in range(emb.shape[0]):
        d = np.linalg.norm(ref.train_emb[s] - emb[s], axis=1)
        per_seed.append(np.sort(d)[:k].mean())
    return float(np.mean(per_seed))


def s3_seed_disagreement(vm_seeds: np.ndarray) -> float:
    """vm_seeds: (S, N) von Mises field of each seed model."""
    return float(np.linalg.norm(vm_seeds.std(axis=0)) / max(np.linalg.norm(vm_seeds.mean(axis=0)), 1e-12))


def s4_gp_std(graph, ref: Reference) -> float:
    _, std = ref.gp.predict(baselines.features([graph]), return_std=True)
    return float(std[0])


def all_scores(params: dict, graph, out, ref: Reference) -> dict:
    """out: inference.EnsembleOutput of the design."""
    return dict(S1=s1_param_distance(raw_params(params), ref),
                S2=s2_embedding_distance(out.emb, ref),
                S3=s3_seed_disagreement(out.node_seeds[:, :, 3]),
                S4=s4_gp_std(graph, ref))
