"""Choose the score (highest AUROC on val + OOD) and its threshold (val only). Uses no test or
shifted design. Writes artifacts/gate.json and results/selection.json."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import REPO, RESULTS
from service.gate import VAL_FEA_FRACTION, val_threshold
from service.scores import SCORES

LARGE = 0.15
N_BOOT = 2000


def auroc_ci(y, s, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], s[i]))
    return float(roc_auc_score(y, s)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def error_distribution(e) -> dict:
    e = np.asarray(e)
    return dict(n=len(e), mean=float(e.mean()), median=float(np.median(e)), p90=float(np.quantile(e, 0.9)),
                max=float(e.max()), n_large=int((e > LARGE).sum()))


def main():
    df = pd.read_csv(RESULTS / "scores_selection.csv")
    assert set(df.set) == {"val", "ood"} and df.mesh_identical.all()
    y = (df.vm_rel_l2 > LARGE).astype(int).values
    out = dict(large_error_threshold=LARGE, n_selection=len(df), n_large=int(y.sum()),
               error_distribution={s: error_distribution(df[df.set == s].vm_rel_l2) for s in ("val", "ood")},
               single_seed_val_mean=float(df[df.set == "val"][[f"vm_rel_l2_seed{k}" for k in range(3)]].values.mean()),
               auroc={}, auroc_by_set={})
    for s in SCORES:
        a, lo, hi = auroc_ci(y, df[s].values)
        out["auroc"][s] = dict(auroc=a, ci95=[lo, hi])
        for st in ("val", "ood"):
            sub = df[df.set == st]
            ys = (sub.vm_rel_l2 > LARGE).astype(int)
            out["auroc_by_set"].setdefault(s, {})[st] = (float(roc_auc_score(ys, sub[s])) if 0 < ys.sum() < len(ys)
                                                         else None)
    chosen = max(SCORES, key=lambda s: out["auroc"][s]["auroc"])
    val = df[df.set == "val"]
    t = val_threshold(val[chosen].values, VAL_FEA_FRACTION)
    out.update(chosen=chosen, threshold=t, val_routed=int((val[chosen] > t).sum()),
               ood_routed=int((df[df.set == "ood"][chosen] > t).sum()),
               thresholds_all_scores={s: val_threshold(val[s].values, VAL_FEA_FRACTION) for s in SCORES})
    (RESULTS / "selection.json").write_text(json.dumps(out, indent=2))
    (REPO / "artifacts/gate.json").write_text(json.dumps(dict(
        score=chosen, threshold=t, rule=f"route to FEA when {chosen} > threshold; threshold = "
        f"{int(VAL_FEA_FRACTION * 100)} % of val designs above it", large_error=LARGE,
        chosen_on="val + OOD (AUROC), threshold on val only",
        thresholds_all_scores=out["thresholds_all_scores"]), indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
