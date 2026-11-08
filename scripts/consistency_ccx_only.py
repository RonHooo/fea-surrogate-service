"""Control for the CalculiX consistency check: change only the solver.

The container run differs from the laptop run in two ways at once: CalculiX 2.20 vs 2.23 and a
different gmsh mesh (gmsh meshes differently on x86-64). This control keeps the laptop mesh, the
laptop input deck and the laptop post-processing, and runs only the ccx step inside the FEA container
(docker, linux/amd64). So any difference left is from the solver build alone.

    python scripts/consistency_ccx_only.py --store build/fea_local
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import pandas as pd

from common import REPO, RESULTS
from service.store import LocalStore

IMAGE = os.environ.get("FEA_IMAGE", "fea-job:amd64")


def run_ccx_in_container(workdir, job, threads=1, timeout=3600):
    w = Path(workdir).resolve()
    res = subprocess.run(["docker", "run", "--rm", "--platform", "linux/amd64", "-v", f"{w}:/w", "-w", "/w",
                          "-e", f"OMP_NUM_THREADS={threads}", IMAGE, "ccx", "-i", job],
                         capture_output=True, text=True, timeout=timeout)
    log = res.stdout + res.stderr
    (w / f"{job}.log").write_text(log)
    if "*ERROR" in log or not (w / f"{job}.frd").exists():
        raise RuntimeError(f"ccx in container failed: {log[-500:]}")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="build/fea_local")
    args = ap.parse_args()
    import bracketfea.analysis as an
    from bracketfea.geometry import BracketParams
    store = LocalStore(args.store)
    ids = json.loads((Path(args.store) / "ids.json").read_text())
    work = REPO / "build/ccx_only"
    work.mkdir(parents=True, exist_ok=True)
    orig = an.run_ccx
    rows = []
    for name, jid in ids.items():
        local = store.get_json(f"jobs/{jid}/result.json")
        p = BracketParams(**store.get_json(f"jobs/{jid}/spec.json")["params"])
        an.run_ccx = run_ccx_in_container
        try:
            r = an.run_design(p, threads=1, workdir=str(work))
        finally:
            an.run_ccx = orig
        s = r.summary()
        assert s["n_nodes"] == local["n_nodes"], "the mesh must be the laptop mesh"
        for key in ("f1", "vm_max", "life_h"):
            rows.append(dict(design=name, quantity=key, laptop_ccx_2_23=local[key], container_ccx_2_20=s[key],
                             rel_diff=s[key] / local[key] - 1, n_nodes=s["n_nodes"]))
        print(name, {k: round(s[k] / local[k] - 1, 6) for k in ("f1", "vm_max", "life_h")}, flush=True)
    df = pd.DataFrame(rows)
    out = RESULTS / "consistency"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "fea_solver_only_laptop_mesh.csv", index=False)
    print(df.to_string(float_format=lambda x: f"{x:.6g}"))


if __name__ == "__main__":
    main()
