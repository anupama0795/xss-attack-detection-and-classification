"""
paper_figures.py  -  Figures for the journal paper, styled to match the
original draft (boxed pipeline flowchart, grouped bars, blue confusion matrix)
but populated with the REBUILT project's real numbers.

Run:  python paper_figures.py   ->  figures_paper/*.pdf + *.png  (300 DPI)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = "figures_paper"; os.makedirs(OUT, exist_ok=True)

# ---- palette taken from the old draft -------------------------------------
BLUE    = "#2E74B5"
GREEN   = "#5BA83A"
MAGENTA = "#C9208A"
ORANGE  = "#E89A28"
TEAL    = "#2FA3A3"
NAVY    = "#1F4E79"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9, "savefig.dpi": 300, "figure.dpi": 150, "savefig.bbox": "tight",
})

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig); print(f"  [ok] {OUT}/{name}.pdf")

# ===========================================================================
# Fig 1 - pipeline flowchart
# ===========================================================================
def fig_pipeline():
    stages = [
        ("Data\nCollection",      "Payloads +\nbenign corpus"),
        ("Preprocessing",         "Decode-first\nlabeling, dedup"),
        ("Feature\nEngineering",  "Lexical +\nstructural"),
        ("Model\nTraining",       "XGBoost, RF,\nSVM"),
        ("Leak-Safe\nValidation", "GroupKFold on\nfingerprints"),
        ("Evaluation\n& Results", "Detection,\ntechnique, unc."),
    ]
    n = len(stages)
    fig, ax = plt.subplots(figsize=(7.8, 2.4))
    ax.set_xlim(0, n); ax.set_ylim(0, 1); ax.axis("off")
    bw, bh, by = 0.76, 0.40, 0.40
    for i, (title, cap) in enumerate(stages):
        x = i + (1 - bw) / 2
        ax.add_patch(FancyBboxPatch((x, by), bw, bh,
                     boxstyle="round,pad=0.01,rounding_size=0.05",
                     linewidth=0, facecolor=BLUE if i % 2 == 0 else NAVY))
        ax.text(x + bw/2, by + bh/2, title, ha="center", va="center",
                color="white", fontsize=7.0, fontweight="bold")
        ax.text(x + bw/2, by - 0.05, cap, ha="center", va="top",
                color="#333333", fontsize=6.0)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x + bw + 0.01, by + bh/2),
                         (i + 1 + (1 - bw)/2 - 0.01, by + bh/2),
                         arrowstyle="-|>", mutation_scale=10,
                         color="#6E6E6E", linewidth=1.2))
    ax.text(n/2, 0.99, "Proposed XSS detection and classification pipeline",
            ha="center", va="top", fontsize=9, fontweight="bold")
    save(fig, "fig1_pipeline")

# ===========================================================================
# Fig 3 - grouped bars: per-technique precision / recall / F1
# ===========================================================================
def fig_grouped_metrics():
    classes = ["event\nhandler", "js_context\ninjection", "markup\ninjection",
               "script\nbased", "uri\nprotocol"]
    PREC = [0.9840, 0.9832, 0.9643, 0.9768, 0.9671]
    REC  = [0.9906, 0.8980, 0.9087, 0.9944, 0.9841]
    F1   = [0.9873, 0.9387, 0.9356, 0.9855, 0.9755]
    x = np.arange(len(classes)); w = 0.26
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.bar(x - w, PREC, w, label="Precision", color=BLUE)
    ax.bar(x,     REC,  w, label="Recall",    color=GREEN)
    ax.bar(x + w, F1,   w, label="F1-Score",  color=ORANGE)
    ax.set_ylim(0.80, 1.0); ax.set_ylabel("Score")
    ax.set_xticks(x); ax.set_xticklabels(classes, fontsize=8)
    ax.set_title("Per-Technique Classification Performance",
                 fontsize=10, fontweight="bold")
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.28), frameon=False)
    ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
    save(fig, "fig3_per_class_metrics")

# ===========================================================================
# Fig 5 - confusion matrix, blue heatmap
# ===========================================================================
def fig_confusion():
    classes = ["event\nhandler", "js_context\ninjection", "markup\ninjection",
               "script\nbased", "uri\nprotocol"]
    CM = np.array([
        [736,   1,   0,   0,   6],
        [  4, 176,   2,  10,   4],
        [  5,   0, 189,   4,  10],
        [  1,   1,   1, 715,   1],
        [  2,   1,   4,   3, 618],
    ])
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(CM, cmap="Blues",
                   norm=matplotlib.colors.LogNorm(vmin=1, vmax=CM.max()))
    ax.set_xticks(range(5)); ax.set_xticklabels(classes, fontsize=7.5)
    ax.set_yticks(range(5)); ax.set_yticklabels(classes, fontsize=7.5)
    thr = CM.max() * 0.25
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{CM[i,j]}", ha="center", va="center", fontsize=9,
                    fontweight="bold" if i == j else "normal",
                    color="white" if CM[i, j] > thr else "#222222")
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("True Label", fontweight="bold")
    ax.set_title("Confusion Matrix \u2014 Technique Classification\n(out-of-fold, n=2494)",
                 fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save(fig, "fig5_confusion_matrix")

if __name__ == "__main__":
    print("Building paper figures in the old draft's style:")
    fig_pipeline(); fig_grouped_metrics(); fig_confusion()
    print(f"\nDone -> ./{OUT}/")