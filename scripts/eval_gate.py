"""Evaluation gate: 10 fixed val designs through the whole API (from parameters), compared with
committed reference values. Used in CI before a deploy and for the cloud-vs-local check.

    python scripts/eval_gate.py write --ref laptop_arm64             # in-process API on the laptop
    python scripts/eval_gate.py write --ref amd64 --url http://...   # a running linux/amd64 container
    python scripts/eval_gate.py check --ref amd64 --url http://... [--token ...] [--out file.json]

Pass = for every design the same mesh (hash), the same routing decision, and a relative difference
below 1e-4 in the von Mises field (L2), f1, life, peak stress and all four scores. Exit code 1 otherwise.

gmsh meshes the same design differently on arm64 and x86-64, so the CI gate uses the reference made
on linux/amd64 (the Cloud Run platform). The laptop reference is used only to report the
laptop-vs-cloud difference, next to the mesh-only control (scripts/mesh_noise_control.py).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def ref_paths(name):
    return REPO / f"artifacts/gate_reference_{name}.json", REPO / f"artifacts/gate_reference_{name}_vm.npz"

TOL = 1e-4
N = 10


def request_body(params):
    fam = {k: params[k] for k in ("W", "H", "z_mount", "x_bolt", "L_b") if k in params}
    b = {k: params[k] for k in ("t_b", "t_w", "r_f", "L_g", "t_g", "d_h")}
    if fam:
        b["family"] = fam
    return {**b, "fea": "never", "return_field": True}


def summarize(d):
    p = d["prediction"]
    return dict(n_nodes=d["mesh_nodes"], mesh_hash=d["mesh_hash"], f1_hz=p["f1_hz"], life_h=p["life_h"], vm_max_mpa=p["vm_max_mpa"],
                scores=d["uncertainty"]["all"], status=d["status"])


def gate_designs():
    """The 10 gate designs: the first 10 val designs, with the parameters of their stored graphs."""
    sys.path.insert(0, str(REPO / "scripts"))
    from common import design_params, load_sets
    return [(g.meta["name"], design_params(g)) for g in load_sets()["val"][:N]]


def cmd_write(name, url, token):
    designs, fields = [], {}
    if url:
        import httpx
        client = httpx.Client(base_url=url, headers={"Authorization": f"Bearer {token}"} if token else {}, timeout=120)
        machine = f"container at {url}"
    else:
        os.environ.setdefault("JOB_LAUNCHER", "none")
        from fastapi.testclient import TestClient
        from service.app import app
        import platform
        client = TestClient(app)
        machine = f"in-process, {platform.machine()}"
    with client as c:
        for dname, p in gate_designs():
            r = c.post("/predict", json=request_body(p))
            r.raise_for_status()
            d = r.json()
            designs.append(dict(name=dname, params=p, **summarize(d)))
            fields[dname] = np.array(d["vm_field"], dtype=np.float64)
    ref, ref_vm = ref_paths(name)
    ref.write_text(json.dumps(dict(tolerance=TOL, made_on=machine, model_version=d["model_version"],
                                   designs=designs), indent=1))
    np.savez_compressed(ref_vm, **fields)
    print(f"wrote {ref} ({len(designs)} designs)")


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def cmd_check(name, url, token, out):
    import httpx
    ref_path, ref_vm_path = ref_paths(name)
    ref = json.loads(ref_path.read_text())
    ref_vm = np.load(ref_vm_path)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    rows, ok = [], True
    with httpx.Client(base_url=url, headers=headers, timeout=120) as c:
        for d in ref["designs"]:
            r = c.post("/predict", json=request_body(d["params"]))
            r.raise_for_status()
            j = r.json()
            s = summarize(j)
            row = dict(name=d["name"], n_nodes_ref=d["n_nodes"], n_nodes=s["n_nodes"],
                       same_mesh=s["mesh_hash"] == d["mesh_hash"])
            if row["same_mesh"]:
                row["vm_field"] = rel(j["vm_field"], ref_vm[d["name"]])
            for k in ("f1_hz", "life_h", "vm_max_mpa"):
                row[k] = abs(s[k] / d[k] - 1)
            for k, v in d["scores"].items():
                row[k] = abs(s["scores"][k] / v - 1)
            row["status_same"] = s["status"] == d["status"]
            diffs = [v for k, v in row.items() if isinstance(v, float)]
            row["max_rel_diff"] = max(diffs) if diffs else float("nan")
            row["pass"] = bool(row["same_mesh"] and row["status_same"] and row["max_rel_diff"] < ref["tolerance"])
            ok &= row["pass"]
            rows.append(row)
            print(f"{d['name']:10s} nodes {s['n_nodes']}/{d['n_nodes']} max rel diff {row['max_rel_diff']:.2e} "
                  f"{'PASS' if row['pass'] else 'FAIL'}", flush=True)
    res = dict(url=url, reference=name, passed=ok, tolerance=ref["tolerance"], reference_made_on=ref["made_on"],
               n_same_mesh=sum(r["same_mesh"] for r in rows), designs=rows,
               max_rel_diff=max(r["max_rel_diff"] for r in rows))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
    print("GATE", "PASSED" if ok else "FAILED", f"(max rel diff {res['max_rel_diff']:.2e}, tolerance {ref['tolerance']})")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["write", "check"])
    ap.add_argument("--url")
    ap.add_argument("--ref", default="amd64", help="reference name: amd64 (CI gate) or laptop_arm64")
    ap.add_argument("--token", default=os.environ.get("ID_TOKEN"))
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "write":
        cmd_write(a.ref, a.url, a.token)
    else:
        sys.exit(0 if cmd_check(a.ref, a.url or "http://localhost:8080", a.token, a.out) else 1)


if __name__ == "__main__":
    main()
