"""The API path (parameters -> mesh -> graph -> 3 models) gives the same prediction as running
evaluate.predict on the stored graph of the same design. Needs the local FE dataset."""

import numpy as np
import pytest
import torch

from service.config import GNN_ROOT

pytestmark = pytest.mark.skipif(not (GNN_ROOT / "data/graphs_coarse.pt").exists(), reason="FE dataset not available")


@pytest.fixture(scope="module")
def sets():
    from common import load_sets
    return load_sets()


def body(params):
    fam = {k: params[k] for k in ("W", "H", "z_mount", "x_bolt", "L_b") if k in params}
    b = {k: params[k] for k in ("t_b", "t_w", "r_f", "L_g", "t_g", "d_h")}
    if fam:
        b["family"] = fam
    return {**b, "fea": "never", "return_field": True}


@pytest.mark.parametrize("set_name,i", [("val", 0), ("val", 7), ("ood", 3), ("shift", 5)])
def test_api_equals_predict_on_stored_graph(client, sets, set_name, i):
    from common import design_params
    from gnnsurrogate.evaluate import load_model, predict
    from service.config import MODEL_DIR, RUNS
    g = sets[set_name][i]
    d = client.post("/predict", json=body(design_params(g))).json()
    assert d["mesh_nodes"] == g.num_nodes
    dev = torch.device("cpu")
    vm, glob = [], []
    for run in RUNS:
        m, norm, cfg = load_model(MODEL_DIR / run, dev)
        (yn, gg), = predict(m, norm, [g], dev, cfg["targets"])
        vm.append(yn[:, 3])
        glob.append(gg)
    vm, glob = np.mean(vm, 0), np.mean(glob, 0)
    api_vm = np.array(d["vm_field"])
    assert np.linalg.norm(api_vm - vm) / np.linalg.norm(vm) < 1e-5
    assert abs(d["prediction"]["f1_hz"] / np.exp(glob[0]) - 1) < 1e-5
    assert abs(np.log10(d["prediction"]["life_h"]) - glob[1]) < 1e-5


def test_api_scores_match_the_scoring_run(client, sets):
    """Same scores as in results/scores_selection.csv (computed by scripts/score_designs.py)."""
    import pandas as pd
    from common import RESULTS, design_params
    df = pd.read_csv(RESULTS / "scores_selection.csv").set_index("name")
    for g in sets["val"][:3]:
        d = client.post("/predict", json=body(design_params(g))).json()
        for s, v in d["uncertainty"]["all"].items():
            assert abs(v / df.loc[g.meta["name"], s] - 1) < 1e-4, s
