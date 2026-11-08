"""Reference data for the scores, from the 280 training designs only:
z-score statistics and raw parameters (S1), pooled embeddings of each seed (S2), the GP for log f1 (S4).
Writes artifacts/reference.npz and artifacts/gp_s4.pkl."""

import json
import time

import numpy as np

from common import REPO, load_sets  # noqa: F401  (sets sys.path)
from gnnsurrogate import baselines
from service.inference import Surrogate
from service.scores import Reference


def main():
    sets = load_sets()
    train = sets["train"]
    assert len(train) == 280
    sur = Surrogate()
    t0 = time.perf_counter()
    emb = np.stack([sur.run_models(g).emb for g in train], axis=1)          # (S, 280, 384)
    t_emb = time.perf_counter() - t0
    params = np.array([g.meta["params_raw"] for g in train])
    gp = baselines.fit_gp(baselines.features(train), baselines.targets(train)[:, 0], seed=0)
    ref = Reference(train_params=params, p_mean=params.mean(0), p_std=params.std(0), train_emb=emb, gp=gp,
                    names=[g.meta["name"] for g in train])
    ref.save()
    info = dict(n_train=len(train), emb_shape=list(emb.shape), emb_seconds_cpu=t_emb,
                gp_kernel=str(gp.kernel_), runs=list(sur.runs))
    (REPO / "artifacts/reference_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
