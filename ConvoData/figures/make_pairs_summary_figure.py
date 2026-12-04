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
            label="observed neurons", zorder=2)
    ax.hist(np.degrees(null_example), bins=bins, color=NULL_C, alpha=0.55, density=True,
            label="uniform null (no clustering)", zorder=1)
    ax.axvline(45, color="black", linestyle="--", linewidth=1.2, alpha=0.7, zorder=3)
    ax.text(45, ax.get_ylim()[1] if ax.get_ylim()[1] else 0, "", )  # placeholder, ylim set after hist

    ax.text(0, -0.09, "semantic\nonly", transform=ax.get_xaxis_transform(),
            ha="left", va="top", fontsize=9, color=SEM_C, fontweight="bold")
    ax.text(90, -0.09, "syntax\nonly", transform=ax.get_xaxis_transform(),
            ha="right", va="top", fontsize=9, color=SYN_C, fontweight="bold")
    ax.text(45, -0.09, "balanced /\nmixed", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=9, color="black")

    ax.set_xlabel("neuron tuning angle (degrees)", labelpad=28)
    ax.set_ylabel("density" if letter == "A" else "")
    ax.set_xlim(0, 90)
    ax.text(-0.08, 1.08, letter, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top")
    ax.set_title(f"Podcast layer {layer}\nPAIRS = {pairs_stat:.3f}   p {'< 0.0001' if pval < 0.0001 else f'= {pval:.4f}'}   (k={k})",
                 fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8, loc="upper right")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2))
    k = 24
    for ax, layer, letter in zip(axes, (0, 36), ("A", "B")):
        with open(os.path.join(PODCAST_RES, f"three_models_ols_layer{layer}_nPC3.pkl"), "rb") as f:
            r = pickle.load(f)
        Beta = r["full"]["Beta"]
        g = r["full_predictor_groups"]
        sem_loading = np.linalg.norm(Beta[g["word"][0]:g["word"][1]], axis=0)
        syn_loading = np.linalg.norm(Beta[g["context"][0]:g["context"][1]], axis=0)
        features = np.stack([sem_loading, syn_loading], axis=1)

        res = pairs_test(features, k=k, verbose=False)
        rng = np.random.default_rng(10 + layer)
        null_example = rng.uniform(0, np.pi / 2, size=len(res["angles"]))
        draw_panel(ax, res["angles"], null_example, res["pairs_stat"], res["pval"], k, layer, letter)

    fig.suptitle("Are semantic and syntax tuning separate neuron categories? (PAIRS analysis)\n"
                 "Neurons cluster toward balanced/mixed tuning, not toward pure-category extremes",
                 fontsize=13, y=1.08)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"pairs_summary_figure.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"Saved pairs_summary_figure.{{png,pdf,svg}} to {FIG_DIR}")


if __name__ == "__main__":
    main()
