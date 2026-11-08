"""Run designs through the service path (from their parameters) and compare with the stored FE fields.

    python scripts/score_designs.py --group selection   # val + OOD: used to choose score and threshold
    python scripts/score_designs.py --group final       # test + shifted: only after gate.json is committed

Writes results/scores_<group>.csv: the four scores, the error of the 3-seed mean and of each seed,
the stage timings and whether the service mesh is node for node the stored graph.
"""

import argparse
import subprocess

import numpy as np
import pandas as pd
import torch

from common import FINAL, REPO, RESULTS, SELECTION, design_params, fe_times, load_sets, same_mesh
from gnnsurrogate.evaluate import graph_metrics
from service.inference import Surrogate, init_gmsh
from service.pipeline import evaluate_design
from service.scores import Reference


def committed(path) -> bool:
    r = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=REPO, capture_output=True)
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)], cwd=REPO).returncode == 0
    return r.returncode == 0 and clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["selection", "final"], required=True)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    if args.group == "final" and not committed(REPO / "artifacts/gate.json"):
        raise SystemExit("artifacts/gate.json must be committed before the final set is scored")
    torch.set_num_threads(args.threads)
    init_gmsh()
    sets = load_sets()
    sur, ref = Surrogate(), Reference.load()
    t_fe = fe_times()
    rows = []
    for set_name in (SELECTION if args.group == "selection" else FINAL):
        for g in sets[set_name]:
            p = design_params(g)
            r = evaluate_design(sur, ref, p, name=g.meta["name"])
            ok = same_mesh(r.mesh, g) and torch.equal(r.graph.edge_index, g.edge_index)
            row = dict(name=g.meta["name"], set=set_name, n_nodes=len(r.mesh.nodes), mesh_identical=ok,
                       **r.scores, t_fe_s=t_fe[g.meta["name"]], mass_kg=r.mesh.mass_kg)
            row.update({f"t_{k}_ms": v for k, v in r.timing_ms.items()})
            if ok:
                m = graph_metrics(g, r.out.node, r.out.glob)
                row.update({k: m[k] for k in ("vm_rel_l2", "u_rel_l2", "vm_max_field_err", "f1_err",
                                              "vm_max_err", "log10_life_err")})
                for s in range(r.out.node_seeds.shape[0]):
                    row[f"vm_rel_l2_seed{s}"] = graph_metrics(g, r.out.node_seeds[s], r.out.glob_seeds[s])["vm_rel_l2"]
            rows.append(row)
            print(f"{row['name']:12s} vm_err={row.get('vm_rel_l2', np.nan):.3f} "
                  + " ".join(f"{k}={row[k]:.4g}" for k in ("S1", "S2", "S3", "S4"))
                  + f" mesh_ok={ok} {r.timing_ms['total_path']:.0f} ms", flush=True)
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"scores_{args.group}.csv", index=False)
    print(f"{len(df)} designs, mesh identical for {int(df.mesh_identical.sum())}")


if __name__ == "__main__":
    main()
