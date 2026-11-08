"""FEA job: run the full bracket-fea analysis (gmsh + CalculiX static and modal, random vibration,
fatigue) for one queued design and write the result to the store.

    JOB_ID=<id> python -m fea_job.main        (Cloud Run Job: JOB_ID comes as an env override)
    python -m fea_job.main --job-id <id>

The analysis is bracket-fea's DOE function doe.run_one, so the stored .npz has the same format as
the training data (gnn-fea-surrogate data/raw) and could be added to it later.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from service.config import add_companion_paths  # noqa: E402
from service.jobs import now  # noqa: E402
from service.store import make_store  # noqa: E402

add_companion_paths()

RESULT_KEYS = ("mass_kg", "vm_max", "f1", "f2", "life_h", "life_x_h", "life_y_h", "life_z_h", "n_nodes",
               "t_mesh", "t_solve", "t_parse", "t_random")


def ccx_version() -> str:
    from bracketfea.ccx import ccx_path
    try:
        out = subprocess.run([ccx_path(), "-v"], capture_output=True, text=True, timeout=30).stdout
        return out.strip().splitlines()[0] if out.strip() else "unknown"
    except Exception as e:
        return f"unknown ({type(e).__name__})"


def run_job(job_id: str, store, params: dict | None = None) -> dict:
    """Writes only new objects (started, result, dataset copy, finished); reads nothing when the
    parameters are given (Cloud Run passes them as JOB_PARAMS)."""
    import doe
    if params is None:
        spec = store.get_json(f"jobs/{job_id}/spec.json")
        if spec is None:
            raise SystemExit(f"no spec for job {job_id}")
        params = spec["params"]
    started = now()
    store.put_json(f"jobs/{job_id}/started.json", dict(started_at=started,
                                                       execution=os.environ.get("CLOUD_RUN_EXECUTION")))
    tmp = Path(tempfile.mkdtemp(prefix="fea_job_"))
    try:
        t0 = time.perf_counter()
        row = doe.run_one(dict(id=0, split="fea", params=params, npz_dir=str(tmp)))
        wall = time.perf_counter() - t0
        env = dict(ccx=ccx_version(), machine=platform.machine(), cpus=os.cpu_count(),
                   omp_threads=os.environ.get("OMP_NUM_THREADS"))
        if row["status"] != "ok":
            status = dict(status="failed", error=row["status"], finished_at=now(), wall_s=wall)
            store.put_json(f"jobs/{job_id}/finished.json", status)
            return status
        result = {k: row[k] for k in RESULT_KEYS if k in row}
        result.update(params=params, wall_s=wall, environment=env)
        store.put_file(f"dataset/{job_id}.npz", tmp / "fea_0000.npz")
        store.put_json(f"dataset/{job_id}.json", result)
        store.put_json(f"jobs/{job_id}/result.json", result)
        status = dict(status="succeeded", finished_at=now(), wall_s=wall)
        store.put_json(f"jobs/{job_id}/finished.json", status)
        return status
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", default=os.environ.get("JOB_ID"))
    args = ap.parse_args()
    if not args.job_id:
        raise SystemExit("job id missing (--job-id or JOB_ID)")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    params = json.loads(os.environ["JOB_PARAMS"]) if os.environ.get("JOB_PARAMS") else None
    status = run_job(args.job_id, make_store(), params)
    print(status, flush=True)
    if status["status"] != "succeeded":
        sys.exit(1)


if __name__ == "__main__":
    main()
