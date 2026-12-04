"""
Summary figure for the encoding-based PAIRS clustering test: are there
separate semantic-only / syntax-only neuron categories, or one dominant
mixed-tuning population? Two-panel (layer 0, layer 36) angle-distribution
histogram vs the uniform "no clustering" null, annotated with the PAIRS
statistic and p-value, with the 45-degree "balanced tuning" midline marked.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_pairs_summary_figure.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# editable text in Illustrator: TrueType/CID embedding (not Type 3 outlines), Helvetica-metric font,
# and math text in the same font so it stays editable too
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans",
    "mathtext.it": "Nimbus Sans:italic", "mathtext.bf": "Nimbus Sans:bold",
})

from pairs_analysis import pairs_test, PODCAST_RES, FIG_DIR

SEM_C = "#3FA79B"
SYN_C = "#7B5FC4"
MIX_C = "#E8A317"
NULL_C = "#C9C9C9"


def draw_panel(ax, angles, null_example, pairs_stat, pval, k, layer, letter):
    bins = np.linspace(0, 90, 25)
    ax.hist(np.degrees(angles), bins=bins, color=MIX_C, alpha=0.8, density=True,
            label="observed", zorder=2)
    ax.hist(np.degrees(null_example), bins=bins, color=NULL_C, alpha=0.55, density=True,
            label="uniform null", zorder=1)
    ax.axvline(45, color="black", linestyle="--", linewidth=0.8, alpha=0.7, zorder=3)
    ax.text(0, -0.20, "semantic only", transform=ax.get_xaxis_transform(),
            ha="left", va="top", fontsize=6, color=SEM_C, fontweight="bold")
    ax.text(90, -0.20, "syntax only", transform=ax.get_xaxis_transform(),
            ha="right", va="top", fontsize=6, color=SYN_C, fontweight="bold")
    ax.text(45, -0.20, "balanced / mixed", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=6, color="black")
    ax.set_xlabel("neuron tuning angle (degrees)", fontsize=7, labelpad=13)
    ax.set_ylabel("density", fontsize=7)
    ax.set_xlim(0, 90); ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.tick_params(labelsize=6, length=2.5, width=0.6, pad=1.5)
    for sp in ("left", "bottom"): ax.spines[sp].set_linewidth(0.6)
    ax.text(-0.13, 1.28, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
    ax.set_title(f"Podcast layer {layer}:  PAIRS = {pairs_stat:.3f},  p < 0.001", fontsize=7, pad=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=5, loc="upper right", frameon=False, handlelength=1.0, borderaxespad=0.1)


def main():
    # every histogram's plotting area is exactly 3.0 x 1.0 in (true size in Illustrator)
    AX_W, AX_H = 3.0, 1.0
    L, GAP, B, T = 0.55, 0.65, 0.62, 0.40          # inches: left margin, gap between panels, bottom, top
    W = L + 2 * AX_W + GAP + 0.15
    H = B + AX_H + T
    fig = plt.figure(figsize=(W, H))
    fig.patch.set_visible(False)
    axes = [fig.add_axes([(L + j * (AX_W + GAP)) / W, B / H, AX_W / W, AX_H / H]) for j in range(2)]
    k = 24
    for ax, layer, letter in zip(axes, (0, 36), ("A", "B")):
        with open(os.path.join(PODCAST_RES, f"three_models_ols_layer{layer}_nPC3.pkl"), "rb") as f:
            r = pickle.load(f)
        Beta = r["full"]["Beta"]
        g = r["full_predictor_groups"]
        sem_loading = np.linalg.norm(Beta[g["word"][0]:g["word"][1]], axis=0)
        syn_loading = np.linalg.norm(Beta[g["context"][0]:g["context"][1]], axis=0)
        res = pairs_test(np.stack([sem_loading, syn_loading], axis=1), k=k, verbose=False)
        rng = np.random.default_rng(10 + layer)
        null_example = rng.uniform(0, np.pi / 2, size=len(res["angles"]))
        draw_panel(ax, res["angles"], null_example, res["pairs_stat"], res["pval"], k, layer, letter)
    axes[1].set_ylabel("")
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"pairs_summary_figure_3x1in.{ext}"), transparent=True, **kw)
    plt.close(fig)
    print(f"Saved pairs_summary_figure_3x1in.{{png,pdf,svg}} to {FIG_DIR} (page {W:.2f} x {H:.2f} in; each axes 3 x 1 in)")


if __name__ == "__main__":
    main()
