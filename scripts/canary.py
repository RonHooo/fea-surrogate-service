"""Canary step of the deploy: give the new revision (tag) 10 % of the traffic, send synthetic requests
to the main URL, compare the new revision with the current one, then promote it to 100 % or roll back.
There are no real users: the canary traffic is synthetic (the 10 gate designs, fea=never).

    python scripts/canary.py --service fea-api --region us-central1 --tag c-<sha> --sha <sha> --n 200
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from load_test import level

MAX_ERROR_RATE = 0.01
MAX_P95_RATIO = 1.5
MIN_CANARY_RESPONSES = 10


def gcloud(*args) -> str:
    return subprocess.run(["gcloud", *args], check=True, capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--service", default="fea-api")
    ap.add_argument("--region", default="us-central1")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sha", required=True, help="git sha in the new revision's MODEL_VERSION")
    ap.add_argument("--percent", type=int, default=10)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", default="canary.json")
    a = ap.parse_args()
    svc = json.loads(gcloud("run", "services", "describe", a.service, "--region", a.region, "--format", "json"))
    url = svc["status"]["url"]
    stable = [t["revisionName"] for t in svc["status"]["traffic"] if t.get("percent", 0) == 100]
    gcloud("run", "services", "update-traffic", a.service, "--region", a.region, f"--to-tags={a.tag}={a.percent}")
    token = gcloud("auth", "print-identity-token", f"--audiences={url}").strip()
    _, res = level(url, {"Authorization": f"Bearer {token}"}, a.concurrency, a.n)
    groups = {"canary": [r for r in res if r["version"] and a.sha in r["version"]],
              "stable": [r for r in res if not (r["version"] and a.sha in r["version"])]}
    rep = dict(percent=a.percent, n=a.n, synthetic=True)
    for k, rs in groups.items():
        lat = [r["latency_ms"] for r in rs if r["ok"]]
        rep[k] = dict(n=len(rs), errors=sum(not r["ok"] for r in rs),
                      p95_ms=float(np.percentile(lat, 95)) if lat else None)
    c, s = rep["canary"], rep["stable"]
    ok = (c["n"] >= MIN_CANARY_RESPONSES and c["errors"] / c["n"] <= MAX_ERROR_RATE
          and (s["p95_ms"] is None or c["p95_ms"] <= MAX_P95_RATIO * s["p95_ms"]))
    rep["promoted"] = bool(ok)
    if ok:
        gcloud("run", "services", "update-traffic", a.service, "--region", a.region, f"--to-tags={a.tag}=100")
    elif stable:
        gcloud("run", "services", "update-traffic", a.service, "--region", a.region, f"--to-revisions={stable[0]}=100")
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
