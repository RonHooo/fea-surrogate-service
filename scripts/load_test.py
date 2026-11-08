"""Synthetic load: the 10 gate designs (fea=never) sent with 1, 5 and 20 requests in flight.

    python scripts/load_test.py --url https://... --token $(gcloud auth print-identity-token) \
        --concurrency 1 5 20 --n 60 --label min0 --out results/cloud/load_min0.json
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

REPO = Path(__file__).resolve().parents[1]


def bodies():
    ref = json.loads((REPO / "artifacts/gate_reference_amd64.json").read_text())
    out = []
    for d in ref["designs"]:
        p = d["params"]
        b = {k: p[k] for k in ("t_b", "t_w", "r_f", "L_g", "t_g", "d_h")}
        out.append({**b, "fea": "never"})
    return out


def one(client, body):
    t = time.perf_counter()
    try:
        r = client.post("/predict", json=body)
        ok = r.status_code == 200
        server = r.json().get("timing_ms", {}) if ok else {}
        code = r.status_code
        ver = r.headers.get("x-model-version")
    except Exception as e:
        ok, server, code, ver = False, {}, type(e).__name__, None
    return dict(ok=ok, code=code, latency_ms=1000 * (time.perf_counter() - t), server=server, version=ver)


def level(url, headers, c, n):
    bs = bodies()
    with httpx.Client(base_url=url, headers=headers, timeout=300,
                      limits=httpx.Limits(max_connections=c + 2)) as client, ThreadPoolExecutor(c) as ex:
        t0 = time.perf_counter()
        res = list(ex.map(lambda i: one(client, bs[i % len(bs)]), range(n)))
        wall = time.perf_counter() - t0
    lat = np.array([r["latency_ms"] for r in res if r["ok"]])
    srv = np.array([r["server"].get("total", np.nan) for r in res if r["ok"]])
    stats = dict(concurrency=c, n=n, wall_s=wall, throughput_rps=n / wall, errors=sum(not r["ok"] for r in res),
                 codes={str(k): sum(r["code"] == k for r in res) for k in {r["code"] for r in res}})
    if len(lat):
        stats.update(p50_ms=float(np.percentile(lat, 50)), p95_ms=float(np.percentile(lat, 95)),
                     max_ms=float(lat.max()), server_p50_ms=float(np.nanpercentile(srv, 50)),
                     server_p95_ms=float(np.nanpercentile(srv, 95)))
        for k in ("mesh", "graph", "model", "score"):
            v = np.array([r["server"].get(k, np.nan) for r in res if r["ok"]])
            stats[f"server_{k}_p50_ms"] = float(np.nanpercentile(v, 50))
    return stats, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--token", default=os.environ.get("ID_TOKEN"))
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 5, 20])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--label", default="")
    ap.add_argument("--out")
    a = ap.parse_args()
    h = {"Authorization": f"Bearer {a.token}"} if a.token else {}
    if a.warmup:
        level(a.url, h, 1, a.warmup)
    out = dict(url=a.url, label=a.label, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), levels=[])
    for c in a.concurrency:
        s, _ = level(a.url, h, c, a.n)
        out["levels"].append(s)
        print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in s.items()}), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
