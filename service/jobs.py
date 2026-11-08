"""FEA jobs: write the spec to the store, then start the job.

Status is a set of write-once objects, so the job never reads or overwrites anything (its service
account only needs to create objects):
    jobs/<id>/spec.json      written by the API              -> queued
    jobs/<id>/started.json   written by the job when it starts -> running
    jobs/<id>/result.json    written by the job on success
    jobs/<id>/finished.json  written by the job at the end   -> succeeded / failed
The parameters reach the job as the JOB_PARAMS env override (Cloud Run) or from spec.json (local).

    JOB_LAUNCHER=none        the job stays queued (tests; in docker compose a worker container polls)
    JOB_LAUNCHER=subprocess  python -m fea_job.main in the background (local runs without Docker)
    JOB_LAUNCHER=cloudrun    execute the Cloud Run Job FEA_JOB_NAME with JOB_ID as an env override
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys
import uuid

from .config import MODEL_VERSION, REPO

JOB_ID = re.compile(r"^[0-9a-f]{12}$")


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class NoLauncher:
    name = "none"

    def launch(self, job_id: str, params: dict) -> dict:
        return {}

    def execution_state(self, info: dict) -> str | None:
        return None


class SubprocessLauncher(NoLauncher):
    name = "subprocess"

    def launch(self, job_id: str, params: dict) -> dict:
        p = subprocess.Popen([sys.executable, "-m", "fea_job.main", "--job-id", job_id], cwd=REPO,
                             env=dict(os.environ), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        return {"pid": p.pid}


class CloudRunLauncher(NoLauncher):
    """Needs run.jobs.runWithOverrides on the job and run.executions.get (custom role in infra/)."""
    name = "cloudrun"

    def __init__(self, job_name: str):
        from google.cloud import run_v2
        self.run_v2 = run_v2
        self.jobs = run_v2.JobsClient()
        self.executions = run_v2.ExecutionsClient()
        self.job_name = job_name             # projects/<p>/locations/<region>/jobs/<name>

    def launch(self, job_id: str, params: dict) -> dict:
        r = self.run_v2
        env = [r.EnvVar(name="JOB_ID", value=job_id), r.EnvVar(name="JOB_PARAMS", value=json.dumps(params))]
        req = r.RunJobRequest(name=self.job_name, overrides=r.RunJobRequest.Overrides(
            container_overrides=[r.RunJobRequest.Overrides.ContainerOverride(env=env)]))
        op = self.jobs.run_job(request=req)  # returns at once; the execution runs on its own
        try:
            return {"execution": op.metadata.name}
        except Exception:
            return {}

    def execution_state(self, info: dict) -> str | None:
        """Catches executions that died before the job could write its own status."""
        name = info.get("execution")
        if not name:
            return None
        try:
            ex = self.executions.get_execution(name=name)
        except Exception:                    # no permission or API error: fall back to the store
            return None
        if ex.failed_count > 0 or ex.cancelled_count > 0:
            return "failed"
        return None


def make_launcher(kind: str | None = None):
    kind = kind or os.environ.get("JOB_LAUNCHER", "none")
    if kind == "subprocess":
        return SubprocessLauncher()
    if kind == "cloudrun":
        return CloudRunLauncher(os.environ["FEA_JOB_NAME"])
    return NoLauncher()


def submit(store, launcher, params: dict, reason: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    store.put_json(f"jobs/{job_id}/spec.json", dict(job_id=job_id, params=params, reason=reason,
                                                    created_at=now(), model_version=MODEL_VERSION))
    info = launcher.launch(job_id, params)
    if info:
        store.put_json(f"jobs/{job_id}/launch.json", dict(info, launcher=launcher.name, launched_at=now()))
    return job_id


def status(store, job_id: str) -> dict | None:
    spec = store.get_json(f"jobs/{job_id}/spec.json")
    if spec is None:
        return None
    out = dict(job_id=job_id, status="queued", created_at=spec["created_at"])
    started = store.get_json(f"jobs/{job_id}/started.json")
    if started is not None:
        out.update(status="running", **started)
    finished = store.get_json(f"jobs/{job_id}/finished.json")
    if finished is not None:
        out.update(finished)
    return out


def get(store, launcher, job_id: str) -> dict | None:
    if not JOB_ID.match(job_id):
        return None
    out = status(store, job_id)
    if out is None:
        return None
    if out["status"] in ("queued", "running"):
        info = store.get_json(f"jobs/{job_id}/launch.json") or {}
        if launcher.execution_state(info) == "failed":
            out["status"] = "failed"
            out["error"] = "the job execution failed before it wrote a result"
    if out["status"] == "succeeded":
        out["result"] = store.get_json(f"jobs/{job_id}/result.json")
    return out
