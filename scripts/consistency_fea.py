"""CalculiX consistency check (question 3) on 3 fixed designs: val[0], val[1], shift[0].

    python scripts/consistency_fea.py submit --store <dir>    write 3 job specs (queued)
    python scripts/consistency_fea.py run --store <dir>       run them here (laptop, FreeCAD ccx)
    (in the FEA container: python -m fea_job.main --job-id <id> with STORE_URL=<dir>)
    python scripts/consistency_fea.py compare --a <dir> --b <dir> [--names local container]

Each run is also compared with the original DOE numbers in bracket-fea/results/doe/doe_results.csv.
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from common import BRACKET_ROOT, RESULTS, design_params, load_sets
from service import jobs
from service.store import LocalStore

KEYS = (("f1", "f1"), ("vm_max", "vm_max"), ("life_h", "life_h"), ("mass_kg", "mass_kg"))


def designs():
    s = load_sets()
    return [s["val"][0], s["val"][1], s["shift"][0]]


def doe_params(g) -> dict:
    """The exact values the DOE ran (3 decimals); the float32 copies give a different FE mesh."""
    p = design_params(g)
    return p if g.meta["split"] == "shift" else {k: round(v, 3) for k, v in p.items()}


def cmd_submit(store_dir):
    store = LocalStore(store_dir)
    ids = {}
    for g in designs():
        ids[g.meta["name"]] = jobs.submit(store, jobs.NoLauncher(), doe_params(g), "consistency check")
    (Path(store_dir) / "ids.json").write_text(json.dumps(ids, indent=1))
    print(json.dumps(ids, indent=1))


def cmd_run(store_dir):
    from fea_job.main import run_job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    store = LocalStore(store_dir)
    for name, jid in json.loads((Path(store_dir) / "ids.json").read_text()).items():
        print(name, run_job(jid, store), flush=True)


def load(store_dir):
    store = LocalStore(store_dir)
    out = {}
    for name, jid in json.loads((Path(store_dir) / "ids.json").read_text()).items():
        out[name] = store.get_json(f"jobs/{jid}/result.json")
    return out


def cmd_compare(a, b, names):
    doe = pd.read_csv(BRACKET_ROOT / "results/doe/doe_results.csv")
    doe["name"] = doe.split + "_" + doe.id.map("{:04d}".format)
    doe = doe.set_index("name")
    ra, rb = load(a), load(b)
    rows = []
    for name in ra:
        for key, col in KEYS:
            va, vb, vd = ra[name][key], rb[name][key], float(doe.loc[name, col])
            rows.append(dict(design=name, quantity=key, doe=vd, **{names[0]: va, names[1]: vb},
                             **{f"{names[1]}_vs_{names[0]}": vb / va - 1, f"{names[0]}_vs_doe": va / vd - 1}))
    df = pd.DataFrame(rows)
    env = {names[0]: next(iter(ra.values()))["environment"], names[1]: next(iter(rb.values()))["environment"]}
    wall = {names[0]: {k: v["wall_s"] for k, v in ra.items()}, names[1]: {k: v["wall_s"] for k, v in rb.items()}}
    out = RESULTS / "consistency"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"fea_{names[0]}_vs_{names[1]}.csv", index=False)
    (out / f"fea_{names[0]}_vs_{names[1]}_env.json").write_text(json.dumps(dict(environment=env, wall_s=wall), indent=1))
    pd.set_option("display.width", 200)
    print(df.to_string(float_format=lambda x: f"{x:.6g}"))
    print(json.dumps(dict(environment=env, wall_s=wall), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "run", "compare"])
    ap.add_argument("--store")
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--names", nargs=2, default=["local", "container"])
    args = ap.parse_args()
    if args.cmd == "submit":
        cmd_submit(args.store)
    elif args.cmd == "run":
        cmd_run(args.store)
    else:
        cmd_compare(args.a, args.b, args.names)


if __name__ == "__main__":
    main()
