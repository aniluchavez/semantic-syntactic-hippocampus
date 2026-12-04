"""
Summary figure for the multi-PC decoding-based PAIRS test, matching the
style of the other PAIRS summary figures.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_pairs_decoding_multipc_summary_figure.py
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

from pairs_analysis import FIG_DIR
from pairs_decoding_analysis import DECODE_RES_DIR

MIX_C = "#2A6F7A"
NULL_C = "#C9C9C9"


def draw_panel(ax, angles, null_example, pairs_stat, pval, layer, letter, r2_sem, r2_syn):
    bins = np.linspace(0, 90, 25)
    ax.hist(np.degrees(angles), bins=bins, color=MIX_C, alpha=0.8, density=True,
            label="observed neurons (multi-PC decoder weights)", zorder=2)
    ax.hist(np.degrees(null_example), bins=bins, color=NULL_C, alpha=0.55, density=True,
            label="uniform null (no clustering)", zorder=1)
    ax.axvline(45, color="black", linestyle="--", linewidth=1.2, alpha=0.7, zorder=3)

    ax.text(0, -0.09, "semantic\ndecoder", transform=ax.get_xaxis_transform(),
            ha="left", va="top", fontsize=9, color=MIX_C, fontweight="bold")
    ax.text(90, -0.09, "syntax\ndecoder", transform=ax.get_xaxis_transform(),
            ha="right", va="top", fontsize=9, color="#7B5FC4", fontweight="bold")
    ax.text(45, -0.09, "balanced /\nmixed", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=9, color="black")

    ax.set_xlabel("neuron decoder-weight angle (degrees)", labelpad=28)
    ax.set_ylabel("density" if letter == "A" else "")
    ax.set_xlim(0, 90)
    ax.text(-0.08, 1.08, letter, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top")
    pv = "< 0.0001" if pval < 0.0001 else f"= {pval:.4f}"
    r2sem_max = np.max(r2_sem)
    r2syn_max = np.max(r2_syn)
    ax.set_title(f"Podcast layer {layer}\nPAIRS = {pairs_stat:.3f}   p {pv}\n"
                 f"best per-PC decode R²: sem={r2sem_max:.3f}, syn={r2syn_max:.3f}", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8, loc="upper right")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6))
    summaries = []
    for ax, layer, letter in zip(axes, (0, 36), ("A", "B")):
        with open(os.path.join(DECODE_RES_DIR, f"pairs_decoding_multipc_layer{layer}_nPC3.pkl"), "rb") as f:
            res = pickle.load(f)
        rng = np.random.default_rng(30 + layer)
        null_example = rng.uniform(0, np.pi / 2, size=len(res["angles"]))
        draw_panel(ax, res["angles"], null_example, res["pairs_stat"], res["pval"],
                   layer, letter, res["r2_sem"], res["r2_syn"])
        sig = "significant" if res["pval"] < 0.05 else "not significant"
        summaries.append(f"Layer {layer}: {sig} (p={res['pval']:.4f})")

    fig.suptitle("Multi-PC decoding-based PAIRS (all 3 semantic + 3 syntax PCs jointly decoded)\n"
                 + "  |  ".join(summaries),
                 fontsize=13, y=1.10)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"pairs_decoding_multipc_summary_figure.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"Saved pairs_decoding_multipc_summary_figure.{{png,pdf,svg}} to {FIG_DIR}")


if __name__ == "__main__":
    main()
