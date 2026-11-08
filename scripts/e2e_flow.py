"""End-to-end check of the whole flow against a running service (docker compose or Cloud Run):
one in-family design (answered by the surrogate) and one far outside the training ranges (sent to FEA),
then poll the FEA job until it finishes.

    python scripts/e2e_flow.py --url http://localhost:8080 [--token ...]
"""

import argparse
import json
import os
import time

import httpx

IN_FAMILY = dict(t_b=9.0, t_w=7.0, r_f=6.0, L_g=0.0, t_g=5.0, d_h=10.0)
FAR_OUT = dict(t_b=15.0, t_w=12.0, r_f=12.0, L_g=0.0, t_g=5.0, d_h=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--token", default=os.environ.get("ID_TOKEN"))
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--out")
    a = ap.parse_args()
    h = {"Authorization": f"Bearer {a.token}"} if a.token else {}
    out = {}
    with httpx.Client(base_url=a.url, headers=h, timeout=120) as c:
        for name, d in (("in_family", IN_FAMILY), ("far_out", FAR_OUT)):
            t = time.perf_counter()
            r = c.post("/predict", json=d)
            r.raise_for_status()
            j = r.json()
            j["client_latency_ms"] = 1000 * (time.perf_counter() - t)
            out[name] = j
            print(name, j["status"], {k: round(v, 3) for k, v in j["prediction"].items()},
                  "score", round(j["uncertainty"]["value"], 3), "job", j["fea_job"], f"{j['client_latency_ms']:.0f} ms")
        job = out["far_out"]["fea_job"]
        assert out["in_family"]["fea_job"] is None, "in-family design should not be sent to FEA"
        assert job is not None, "far-out design should be sent to FEA"
        t0 = time.perf_counter()
        while True:
            s = c.get(job["status_url"]).json()
            if s["status"] in ("succeeded", "failed") or time.perf_counter() - t0 > a.timeout:
                break
            time.sleep(5)
        s["poll_wait_s"] = time.perf_counter() - t0
        out["job"] = s
        print("job", s["status"], f"after {s['poll_wait_s']:.0f} s")
        if s["status"] == "succeeded":
            res, pred = s["result"], out["far_out"]["prediction"]
            print("FE      f1 %.2f Hz, peak %.2f MPa, life %.4g h, %d nodes, wall %.0f s" %
                  (res["f1"], res["vm_max"], res["life_h"], res["n_nodes"], res["wall_s"]), res["environment"])
            print("surrogate f1 %.2f Hz, peak %.2f MPa, life %.4g h" % (pred["f1_hz"], pred["vm_max_mpa"], pred["life_h"]))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
