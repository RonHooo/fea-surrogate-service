"""Figures for the README: ROC curves, error vs score, missed large errors vs FEA fraction."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from common import REPO, RESULTS  # noqa: E402
from select_score import LARGE  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
LABEL = dict(S1="S1 parameter distance", S2="S2 embedding distance", S3="S3 seed disagreement",
             S4="S4 GP std")
FIG = RESULTS / "figures"


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def roc(sel, fin, sel_auc, fin_auc):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), facecolor=SURFACE)
    for ax, df, auc, title in ((axes[0], sel, sel_auc, "Selection set: val 60 + OOD 40 (11 large errors)"),
                               (axes[1], fin, fin_auc, "Final set: test 60 + shifted 30 (27 large errors)")):
        y = (df.vm_rel_l2 > LARGE).astype(int)
        for c, s in zip(SERIES, ("S1", "S2", "S3", "S4")):
            fpr, tpr, _ = roc_curve(y, df[s])
            ax.plot(fpr, tpr, color=c, lw=2, label=f"{LABEL[s]} (AUROC {auc[s]['auroc']:.2f})")
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
        ax.set_xlabel("false positive rate", color=INK)
        ax.set_ylabel("true positive rate (large errors found)", color=INK)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "roc.png", dpi=150)


def error_vs_score(df, thr, chosen):
    groups = [("val + test (training family)", df.set.isin(["val", "test"]), SERIES[0], "o"),
              ("OOD", df.set == "ood", SERIES[1], "s"), ("shifted family", df.set == "shift", SERIES[2], "^")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), facecolor=SURFACE, sharey=True)
    for ax, s in zip(axes, ("S1", "S2", "S3", "S4")):
        for name, m, c, mk in groups:
            ax.scatter(df[m][s], 100 * df[m].vm_rel_l2, s=22, color=c, marker=mk, label=name,
                       edgecolor=SURFACE, linewidth=0.6)
        ax.axhline(100 * LARGE, color=MUTED, lw=1, ls="--")
        ax.axvline(thr[s], color=INK, lw=1, ls=":")
        ax.set_xlabel(LABEL[s] + (" (chosen)" if s == chosen else ""), color=INK, fontsize=9)
        style(ax)
    axes[0].set_ylabel("von Mises field error (%)", color=INK)
    axes[0].text(axes[0].get_xlim()[1], 100 * LARGE + 0.8, "large error (15 %)", ha="right", fontsize=8, color=MUTED)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=9, frameon=False, loc="upper right", ncol=3)
    fig.suptitle("Error vs score, all 190 designs; dotted line = threshold set on val",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "error_vs_score.png", dpi=150)


def sweep(fin, strategies, chosen):
    """Post hoc: every threshold of every score on the final set (not used for any choice)."""
    large = (fin.vm_rel_l2 > LARGE).values
    fig, ax = plt.subplots(figsize=(6.4, 4.4), facecolor=SURFACE)
    for c, s in zip(SERIES, ("S1", "S2", "S3", "S4")):
        order = np.argsort(-fin[s].values)
        frac = np.arange(len(fin) + 1) / len(fin)
        missed = large.sum() - np.concatenate([[0], np.cumsum(large[order])])
        ax.step(100 * frac, missed, where="post", color=c, lw=2, label=LABEL[s])
    ax.plot(100 * np.arange(large.sum() + 1) / len(fin), large.sum() - np.arange(large.sum() + 1),
            color=MUTED, lw=1, ls="--", label="oracle (perfect score)")
    g = strategies[strategies.strategy.str.startswith("gated")].iloc[0]
    ax.scatter([100 * g.fea_fraction], [g.missed_large], s=70, color=INK, zorder=5)
    ax.annotate(f"chosen gate ({chosen}, val threshold):\n{g.n_fea} to FEA, {g.missed_large} of {g.n_large} missed",
                (100 * g.fea_fraction, g.missed_large), xytext=(22, 24), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_xlabel("designs sent to FEA (%)", color=INK)
    ax.set_ylabel("large-error designs answered by the surrogate", color=INK)
    ax.set_title("Final set, post hoc sweep over all thresholds", color=INK, fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "missed_vs_fea_fraction.png", dpi=150)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(RESULTS / "scores_selection.csv")
    fin = pd.read_csv(RESULTS / "scores_final.csv")
    selj = json.loads((RESULTS / "selection.json").read_text())
    finj = json.loads((RESULTS / "final_scores.json").read_text())
    gate = json.loads((REPO / "artifacts/gate.json").read_text())
    roc(sel, fin, selj["auroc"], finj["scores"])
    error_vs_score(pd.concat([sel, fin]), gate["thresholds_all_scores"], gate["score"])
    sweep(fin, pd.read_csv(RESULTS / "strategies.csv"), gate["score"])


if __name__ == "__main__":
    main()
