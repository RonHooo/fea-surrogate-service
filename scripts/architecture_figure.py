"""Architecture diagram (results/figures/architecture.png)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from common import RESULTS  # noqa: E402

INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
BLUE, ORANGE, AQUA, GRAY = "#dbe8f9", "#fbe1d6", "#d3f1e5", "#efeeea"


def box(ax, x, y, w, h, title, lines, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fill, ec=MUTED, lw=1.0))
    ax.text(x + 0.15, y + h - 0.22, title, fontsize=10.5, fontweight="bold", color=INK, va="top")
    for i, l in enumerate(lines):
        ax.text(x + 0.15, y + h - 0.62 - 0.33 * i, l, fontsize=8.6, color=INK, va="top")


def arrow(ax, a, b, text="", dy=0.12, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, color=MUTED, lw=1.2))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, text, fontsize=8.2, color=MUTED, ha="center")


def main():
    fig, ax = plt.subplots(figsize=(12, 6.2), facecolor=SURFACE)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    box(ax, 0.2, 3.6, 2.3, 1.95, "Client", ["engineer, script or agent", "ID token (IAM)", "POST /predict", "GET /jobs/<id>"], GRAY)
    box(ax, 3.2, 2.6, 4.2, 3.3, "API  (Cloud Run service)", [
        "1  coarse mesh (gmsh)       ~0.44 s",
        "2  graph                    ~0.03 s",
        "3  3 seed models + embedding ~0.11 s",
        "4  scores S1-S4             <1 ms",
        "5  S2 > threshold ?",
        "     no  -> answer 'surrogate'",
        "     yes -> answer 'low_confidence'",
        "             + start FEA job",
    ], BLUE)
    box(ax, 8.2, 3.6, 3.6, 2.3, "FEA job  (Cloud Run job)", [
        "bracket-fea doe.run_one:",
        "gmsh + CalculiX static, 10 modes",
        "random vibration, fatigue",
        "~20-75 s per design",
    ], ORANGE)
    box(ax, 8.2, 0.5, 3.6, 2.4, "Bucket  (Cloud Storage)", [
        "jobs/<id>/spec.json      (API)",
        "jobs/<id>/started.json   (job)",
        "jobs/<id>/result.json    (job)",
        "jobs/<id>/finished.json  (job)",
        "dataset/<id>.npz  (future training data)",
    ], AQUA)
    box(ax, 3.2, 0.5, 4.2, 1.6, "Inside the API image", [
        "3 model files (2.5 MB each), 280 training",
        "embeddings, GP, gate.json (score, threshold)",
        "traces -> Cloud Trace, JSON logs -> Logging",
    ], GRAY)
    arrow(ax, (2.5, 4.9), (3.2, 4.9), "design")
    arrow(ax, (3.2, 4.3), (2.5, 4.3), "answer")
    arrow(ax, (7.4, 4.6), (8.2, 4.6))
    ax.text(7.8, 4.75, "run job", fontsize=8.2, color=MUTED, ha="center")
    ax.text(7.8, 3.95, "JOB_ID,\nJOB_PARAMS", fontsize=7.6, color=MUTED, ha="center")
    arrow(ax, (10.0, 3.6), (10.0, 2.9), "writes", dy=0.0)
    arrow(ax, (7.4, 3.0), (8.2, 2.1))
    ax.text(7.55, 2.25, "spec,\nstatus", fontsize=8.2, color=MUTED, ha="center")
    ax.text(0.2, 0.15, "Locally the same images run with docker compose; a worker container polls the store instead of Cloud Run jobs.",
            fontsize=8.2, color=MUTED)
    ax.set_title("FEA surrogate service: answer fast when confident, run real FEA when not", fontsize=12,
                 color=INK, loc="left")
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "figures/architecture.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
