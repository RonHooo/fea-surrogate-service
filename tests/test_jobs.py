import json

import numpy as np
import pytest

from service import jobs
from service.store import LocalStore

PARAMS = dict(t_b=8.0, t_w=6.0, r_f=5.0, L_g=0.0, t_g=5.0, d_h=0.0)


def test_submit_and_status(tmp_path):
    store = LocalStore(tmp_path)
    jid = jobs.submit(store, jobs.NoLauncher(), PARAMS, "test")
    assert jobs.JOB_ID.match(jid)
    assert jobs.get(store, jobs.NoLauncher(), jid)["status"] == "queued"
    assert json.loads((tmp_path / f"jobs/{jid}/spec.json").read_text())["params"] == PARAMS


@pytest.mark.parametrize("bad", ["../../etc/passwd", "abc", "0123456789ab0"])
def test_unknown_or_malformed_job_ids(tmp_path, bad):
    assert jobs.get(LocalStore(tmp_path), jobs.NoLauncher(), bad) is None


def fake_run_one(ok):
    def run_one(job):
        if not ok:
            return dict(status="failed: RuntimeError: ccx failed")
        np.savez_compressed(f"{job['npz_dir']}/fea_0000.npz", params=np.zeros(6))
        return dict(status="ok", mass_kg=0.7, vm_max=20.0, f1=80.0, f2=200.0, life_h=300.0, n_nodes=1000)
    return run_one


@pytest.mark.parametrize("ok", [True, False])
def test_job_runner_writes_status_result_and_dataset(tmp_path, monkeypatch, ok):
    from fea_job.main import run_job      # puts bracket-fea/studies on sys.path
    import doe
    monkeypatch.setattr(doe, "run_one", fake_run_one(ok))
    store = LocalStore(tmp_path)
    jid = jobs.submit(store, jobs.NoLauncher(), PARAMS, "test")
    assert jobs.get(store, jobs.NoLauncher(), jid)["status"] == "queued"
    run_job(jid, store, params=PARAMS)
    j = jobs.get(store, jobs.NoLauncher(), jid)
    if ok:
        assert j["status"] == "succeeded" and j["result"]["f1"] == 80.0
        assert (tmp_path / f"dataset/{jid}.npz").exists()
        assert json.loads((tmp_path / f"dataset/{jid}.json").read_text())["params"] == PARAMS
    else:
        assert j["status"] == "failed" and "ccx" in j["error"]
        assert not (tmp_path / f"dataset/{jid}.npz").exists()


def test_execution_failure_is_reported(tmp_path):
    class Dead(jobs.NoLauncher):
        def launch(self, job_id, params):
            return {"execution": "x"}

        def execution_state(self, info):
            return "failed"
    store = LocalStore(tmp_path)
    jid = jobs.submit(store, Dead(), PARAMS, "test")
    assert jobs.get(store, Dead(), jid)["status"] == "failed"


def test_api_routes_and_reports_jobs(client):
    r = client.post("/predict", json={**PARAMS, "fea": "always"}).json()
    jid = r["fea_job"]["id"]
    assert client.get(f"/jobs/{jid}").json()["status"] == "queued"
    assert client.get("/jobs/ffffffffffff").status_code == 404


def test_high_score_design_is_sent_to_fea(client):
    """An OOD-like design far outside the training ranges must be routed when fea=auto."""
    r = client.post("/predict", json=dict(t_b=16.0, t_w=12.0, r_f=12.0, L_g=0.0, t_g=5.0, d_h=0.0)).json()
    assert r["status"] == "low_confidence" and r["fea_job"] is not None
    r = client.post("/predict", json=dict(t_b=16.0, t_w=12.0, r_f=12.0, L_g=0.0, t_g=5.0, d_h=0.0,
                                          fea="never")).json()
    assert r["status"] == "low_confidence" and r["fea_job"] is None


def test_job_writes_only_new_objects(tmp_path, monkeypatch):
    """The FEA job's service account can only create objects: the job must never overwrite one."""
    import doe
    from fea_job.main import run_job
    monkeypatch.setattr(doe, "run_one", fake_run_one(True))

    class CreateOnly(LocalStore):
        def put_json(self, key, obj):
            assert not (self.root / key).exists(), f"overwrite of {key}"
            super().put_json(key, obj)

        def put_file(self, key, path):
            assert not (self.root / key).exists(), f"overwrite of {key}"
            super().put_file(key, path)

        def get_json(self, key):
            raise AssertionError("the job must not read from the store")
    jid = jobs.submit(LocalStore(tmp_path), jobs.NoLauncher(), PARAMS, "test")
    run_job(jid, CreateOnly(tmp_path), params=PARAMS)
    assert jobs.get(LocalStore(tmp_path), jobs.NoLauncher(), jid)["status"] == "succeeded"
