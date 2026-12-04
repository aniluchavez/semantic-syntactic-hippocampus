"""
Sankey diagram (hand-drawn in matplotlib, bezier ribbons) showing how neurons
flow from their main-model classification (semantic / syntax / semantic+syntax
/ none) to their full-model classification (+ interaction only / semantic+
interaction / syntax+interaction / all), based on the Type-III partial
F-test block-significance labels from ridge_encoding_core.run_ols_three_models.

Confirms/visualizes: interaction-only neurons in the full model derive
entirely from the "none" (unclassified) group in the main model - i.e. the
interaction term recovers signal in neurons the main-effects-only model
completely missed, rather than just refining neurons it already flagged.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_sankey_m2_m3.py
"""
import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
PODCAST_RES = os.path.join(PROJECT_ROOT, "PodcastEncodingInteractionResults")
FIG_DIR = os.path.join(PROJECT_ROOT, "6_figures")

M2_ORDER = ["semantic only", "syntax only", "semantic+syntax", "none"]
M3_ORDER = ["semantic only", "syntax only", "interaction only", "semantic+syntax",
            "semantic+interaction", "syntax+interaction", "all", "none"]

M2_COLORS = {"semantic only": "#3FA79B", "syntax only": "#7B5FC4",
             "semantic+syntax": "#9B7FBF", "none": "#C9C9C9"}
M3_COLORS = {"semantic only": "#3FA79B", "syntax only": "#7B5FC4", "interaction only": "#D6559C",
             "semantic+syntax": "#9B7FBF", "semantic+interaction": "#6E9FBF",
             "syntax+interaction": "#BF6FA0", "all": "#5B4A8A", "none": "#C9C9C9"}


def classify_m2(semantic, syntax):
    n = len(semantic)
    labels = np.full(n, "none", dtype=object)
    labels[semantic & ~syntax] = "semantic only"
    labels[~semantic & syntax] = "syntax only"
    labels[semantic & syntax] = "semantic+syntax"
    return labels


def classify_m3(semantic, syntax, interaction):
    n = len(semantic)
    labels = np.full(n, "none", dtype=object)
    labels[semantic & ~syntax & ~interaction] = "semantic only"
    labels[~semantic & syntax & ~interaction] = "syntax only"
    labels[~semantic & ~syntax & interaction] = "interaction only"
    labels[semantic & syntax & ~interaction] = "semantic+syntax"
    labels[semantic & ~syntax & interaction] = "semantic+interaction"
    labels[~semantic & syntax & interaction] = "syntax+interaction"
    labels[semantic & syntax & interaction] = "all"
    return labels


def ribbon(ax, x0, y0, h0, x1, y1, h1, color, alpha=0.5):
    """Draw a filled bezier ribbon from [y0, y0+h0] at x0 to [y1, y1+h1] at x1."""
    xm = (x0 + x1) / 2
    verts = [
        (x0, y0), (xm, y0), (xm, y1), (x1, y1),
        (x1, y1 + h1), (xm, y1 + h1), (xm, y0 + h0), (x0, y0 + h0),
        (x0, y0),
    ]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    path = Path(verts, codes)
    ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", alpha=alpha, lw=0))


def draw_sankey(ax, m2, m3, title):
    n = len(m2)
    gap = n * 0.015

    # left column (M2) node heights + y-positions (top to bottom, in M2_ORDER)
    m2_counts = {cat: int((m2 == cat).sum()) for cat in M2_ORDER}
    y = 0
    m2_ypos = {}
    for cat in M2_ORDER:
        m2_ypos[cat] = y
        y += m2_counts[cat] + gap
    total_height = y - gap

    # right column (M3) node heights + y-positions
    m3_counts = {cat: int((m3 == cat).sum()) for cat in M3_ORDER}
    y = 0
    m3_ypos = {}
    for cat in M3_ORDER:
        m3_ypos[cat] = y
        y += m3_counts[cat] + gap

    x0, x1 = 0, 1
    node_w = 0.04

    # draw ribbons: for each (m2_cat, m3_cat) pair, flow = count of neurons with that pair
    m2_cursor = {cat: m2_ypos[cat] for cat in M2_ORDER}
    m3_cursor = {cat: m3_ypos[cat] for cat in M3_ORDER}
    for m2_cat in M2_ORDER:
        mask2 = m2 == m2_cat
        for m3_cat in M3_ORDER:
            flow = int((mask2 & (m3 == m3_cat)).sum())
            if flow == 0:
                continue
            ribbon(ax, x0 + node_w, m2_cursor[m2_cat], flow,
                   x1 - node_w, m3_cursor[m3_cat], flow,
                   M3_COLORS[m3_cat], alpha=0.45)
            m2_cursor[m2_cat] += flow
            m3_cursor[m3_cat] += flow

    # draw nodes
    for cat in M2_ORDER:
        h = m2_counts[cat]
        ax.add_patch(plt.Rectangle((x0, m2_ypos[cat]), node_w, h, facecolor=M2_COLORS[cat], edgecolor="none"))
        ax.text(x0 - 0.02, m2_ypos[cat] + h / 2, f"{cat} ({h})", ha="right", va="center", fontsize=9)
    for cat in M3_ORDER:
        h = m3_counts[cat]
        if h == 0:
            continue
        ax.add_patch(plt.Rectangle((x1 - node_w, m3_ypos[cat]), node_w, h, facecolor=M3_COLORS[cat], edgecolor="none"))
        ax.text(x1 + 0.02, m3_ypos[cat] + h / 2, f"{cat} ({h})", ha="left", va="center", fontsize=9)

    ax.set_xlim(-0.55, 1.6)
    ax.set_ylim(-total_height * 0.14, total_height * 1.02)
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title(title, fontsize=13, pad=36)
    ax.text(x0 + node_w / 2, -total_height * 0.10, "main model\n(semantic + syntax)",
            ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.text(x1 - node_w / 2, -total_height * 0.10, "full model\n(semantic + syntax + interaction)",
            ha="center", va="bottom", fontsize=10, fontweight="bold", color="#C4207A")


def main():
    for layer in (0, 36):
        with open(os.path.join(PODCAST_RES, f"three_models_ols_layer{layer}_nPC3.pkl"), "rb") as f:
            r = pickle.load(f)
        m2 = classify_m2(r["main"]["block_sig"]["word"], r["main"]["block_sig"]["context"])
        m3 = classify_m3(r["full"]["block_sig"]["word"], r["full"]["block_sig"]["context"],
                          r["full"]["block_sig"]["interaction"])

        fig, ax = plt.subplots(figsize=(9, 8))
        draw_sankey(ax, m2, m3, f"Podcast layer {layer}: neuron classification, main model → full model")
        fig.tight_layout()
        for ext in ("png", "pdf", "svg"):
            kw = {"dpi": 200} if ext == "png" else {}
            fig.savefig(os.path.join(FIG_DIR, f"sankey_m2_m3_layer{layer}.{ext}"), **kw)
        plt.close(fig)
        print(f"Saved sankey_m2_m3_layer{layer}.{{png,pdf,svg}}")


if __name__ == "__main__":
    main()
