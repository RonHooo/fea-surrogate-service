"""The four strategies on the final set (test + shifted), evaluated once with the committed gate.

Cost and latency here are CPU-seconds on the M3 laptop (stage 1): the measured service path per design
for the surrogate, the bracket-fea DOE time per design for FE. Stage 3 adds Cloud Run numbers.
Writes results/strategies.csv and results/final_scores.json.
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import REPO, RESULTS
from select_score import LARGE, auroc_ci
from service.gate import Gate
from service.scores import SCORES


def strategy_row(name, df, routed):
    e = np.where(routed, 0.0, df.vm_rel_l2.values)
    large = df.vm_rel_l2.values > LARGE
    sur_ms = df.t_total_path_ms.values
    fe_s = df.t_fe_s.values
    if name == "FEA only":
        cpu_s = fe_s
        latency_s = fe_s
    else:
        cpu_s = sur_ms / 1000 + np.where(routed, fe_s, 0.0)
        latency_s = np.where(routed, sur_ms / 1000 + fe_s, sur_ms / 1000)   # time to the trusted answer
    row = dict(strategy=name, n=len(df), vm_err_mean=e.mean(), vm_err_p90=np.quantile(e, 0.9),
               missed_large=int((large & ~routed).sum()), n_large=int(large.sum()),
               fea_fraction=routed.mean(), n_fea=int(routed.sum()),
               cpu_s_per_design=cpu_s.mean(), latency_p50_s=np.median(latency_s),
               latency_p95_s=np.quantile(latency_s, 0.95))
    for s in ("test", "shift"):
        m = (df.set == s).values
        row[f"vm_err_mean_{s}"] = e[m].mean()
        row[f"missed_large_{s}"] = int((large & ~routed)[m].sum())
        row[f"n_fea_{s}"] = int(routed[m].sum())
    return row


def main():
    df = pd.read_csv(RESULTS / "scores_final.csv")
    assert set(df.set) == {"test", "shift"} and df.mesh_identical.all()
    gate = Gate.load(REPO / "artifacts/gate.json")
    thr = json.loads((REPO / "artifacts/gate.json").read_text())["thresholds_all_scores"]
    large = (df.vm_rel_l2 > LARGE).values
    routed_gate = (df[gate.score] > gate.threshold).values
    rows = [strategy_row("surrogate only", df, np.zeros(len(df), bool)),
            strategy_row("FEA only", df, np.ones(len(df), bool)),
            strategy_row(f"gated ({gate.score})", df, routed_gate),
            strategy_row("oracle", df, large)]
    st = pd.DataFrame(rows)
    fe_only = st.loc[st.strategy == "FEA only", "cpu_s_per_design"].item()
    st["cost_vs_fea_only"] = st.cpu_s_per_design / fe_only
    st.to_csv(RESULTS / "strategies.csv", index=False)
    # post hoc, not a choice: every score with its own val threshold (shows what the other scores
    # would have done; the committed choice above is not changed by this)
    ph = pd.DataFrame([strategy_row(f"gated ({s}), post hoc", df, (df[s] > thr[s]).values) for s in SCORES])
    ph["cost_vs_fea_only"] = ph.cpu_s_per_design / fe_only
    ph.to_csv(RESULTS / "strategies_posthoc_all_scores.csv", index=False)

    scores = {}
    for s in SCORES:
        a, lo, hi = auroc_ci(large.astype(int), df[s].values)
        r = (df[s] > thr[s]).values
        tp = int((r & large).sum())
        by_set = {}
        for name in ("test", "shift"):
            m = (df.set == name).values
            y = large[m]
            by_set[name] = dict(n_large=int(y.sum()), routed=int(r[m].sum()),
                                auroc=float(roc_auc_score(y, df[s].values[m])) if 0 < y.sum() < m.sum() else None)
        scores[s] = dict(auroc=a, ci95=[lo, hi], threshold=thr[s], routed=int(r.sum()), true_pos=tp,
                         precision=tp / r.sum() if r.sum() else None, recall=tp / large.sum(), by_set=by_set)
    # how the shifted designs compare with the training family on each score (descriptive)
    sel = pd.read_csv(RESULTS / "scores_selection.csv")
    medians = {s: {k: float(v[s].median()) for k, v in (("val", sel[sel.set == "val"]), ("ood", sel[sel.set == "ood"]),
                                                       ("test", df[df.set == "test"]), ("shift", df[df.set == "shift"]))}
               for s in SCORES}
    errs = {k: dict(mean=float(v.vm_rel_l2.mean()), median=float(v.vm_rel_l2.median()), n_large=int((v.vm_rel_l2 > LARGE).sum()),
                    single_seed_mean=float(v[[f"vm_rel_l2_seed{i}" for i in range(3)]].values.mean()), n=len(v))
            for k, v in (("test", df[df.set == "test"]), ("shift", df[df.set == "shift"]))}
    out = dict(chosen=gate.score, threshold=gate.threshold, n_large=int(large.sum()), scores=scores,
               score_medians=medians, errors=errs)
    (RESULTS / "final_scores.json").write_text(json.dumps(out, indent=2, default=float))
    pd.set_option("display.width", 200)
    print(st[["strategy", "vm_err_mean", "vm_err_p90", "missed_large", "n_large", "fea_fraction",
              "cpu_s_per_design", "cost_vs_fea_only", "latency_p50_s", "latency_p95_s"]].round(4).to_string())
    print(ph[["strategy", "vm_err_mean", "missed_large", "n_fea", "n_fea_test", "n_fea_shift", "cost_vs_fea_only"]].round(3).to_string())
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
