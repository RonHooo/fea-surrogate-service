"""Local stand-in for Cloud Run Jobs (docker compose): poll the shared store for queued jobs and run
them one at a time with the same entry point (fea_job.main.run_job)."""

from __future__ import annotations

import os
import time

from fea_job.main import run_job
from service.jobs import status
from service.store import make_store


def main():
    store = make_store()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    print("worker polling", os.environ.get("STORE_URL"), flush=True)
    while True:
        for key in store.list_keys("jobs/"):
            job_id = key.split("/")[1]
            if key.endswith("/spec.json") and status(store, job_id)["status"] == "queued":
                print("running", job_id, flush=True)
                print(run_job(job_id, store), flush=True)
        time.sleep(float(os.environ.get("POLL_SECONDS", "2")))


if __name__ == "__main__":
    main()
