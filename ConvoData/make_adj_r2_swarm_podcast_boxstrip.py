"""
Strip+box plot of per-neuron OLS adjusted R^2 (ridge_encoding_core.run_ols_three_models,
z-scored predictors + orthogonalized interaction terms), podcast only
(layer 0 and layer 36), models ordered lowest-to-highest by mean adjusted R^2
within each panel.

Significance brackets: paired Wilcoxon signed-rank test across neurons,
*** p<.001, ** p<.01, * p<.05, ns otherwise.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u make_adj_r2_swarm_podcast.py
"""
import os
import pickle
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# editable text in Illustrator: TrueType/CID embedding (not Type 3 outlines), Helvetica-metric font,
# and math text (R^2) in the same font so it stays editable too
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans",
    "mathtext.it": "Nimbus Sans:italic", "mathtext.bf": "Nimbus Sans:bold",
})
import matplotlib.colors
import seaborn as sns

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
PODCAST_RES = os.path.join(PROJECT_ROOT, "PodcastEncodingInteractionResults")
FIG_DIR = os.path.join(PROJECT_ROOT, "6_figures")

MODEL_COLORS = {"main": "#2A9D8F", "interact": "#E8A317", "full": "#7B5FC4"}
MODEL_LABELS = {"main": "main", "interact": "interact", "full": "full"}
ALL_MODELS = ["main", "interact", "full"]


def sig_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def load_podcast(layer):
    with open(os.path.join(PODCAST_RES, f"three_models_ols_layer{layer}_nPC3.pkl"), "rb") as f:
        r = pickle.load(f)
    return {name: r[name]["adj_r2"] for name in ALL_MODELS}



def within_whiskers(x):
    """Points inside the 1.5*IQR whiskers - outliers are not drawn (boxes and stats use all points)."""
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return x[(x >= q1 - 1.5 * iqr) & (x <= q3 + 1.5 * iqr)]

def whisker_range(data):
    """Lowest/highest whisker end (1.5*IQR rule) across the three models."""
    lo, hi = np.inf, -np.inf
    for m in ALL_MODELS:
        q1, q3 = np.percentile(data[m], [25, 75])
        iqr = q3 - q1
        lo = min(lo, data[m][data[m] >= q1 - 1.5 * iqr].min())
        hi = max(hi, data[m][data[m] <= q3 + 1.5 * iqr].max())
    return lo, hi


def draw_panel(ax, data, title, letter, yrange):
    order = ["main", "interact", "full"]   # fixed: simplest -> most complex
    n = len(data["main"])
    df = pd.DataFrame({
        "model": np.repeat(ALL_MODELS, n),
        "adj_r2": np.concatenate([data[m] for m in ALL_MODELS]),
    })
    trimmed = {m: within_whiskers(data[m]) for m in ALL_MODELS}
    df_strip = pd.DataFrame({
        "model": np.concatenate([[m] * len(trimmed[m]) for m in ALL_MODELS]),
        "adj_r2": np.concatenate([trimmed[m] for m in ALL_MODELS]),
    })

    rng_j = np.random.default_rng(0)
    for i, m in enumerate(order):   # neurons within the whiskers, jittered
        v = trimmed[m]
        ax.scatter(i + rng_j.uniform(-0.25, 0.25, len(v)), v, s=9, color=MODEL_COLORS[m],
                   alpha=0.4, linewidths=0, zorder=1)
    for i, m in enumerate(order):   # traditional box plot: white box, black outline, median, capped whiskers
        bp = ax.boxplot(data[m], positions=[i], widths=0.45, showfliers=False, patch_artist=True, zorder=3)
        for box in bp["boxes"]:
            box.set(facecolor=(1, 1, 1, 0.6), edgecolor="black", linewidth=1.4)
        for part in ("whiskers", "caps"):
            for line in bp[part]:
                line.set(color="black", linewidth=1.4)
        for line in bp["medians"]:
            line.set(color="black", linewidth=2.2)

    ax.axhline(0, color="0.6", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([MODEL_LABELS[m] for m in order])
    ax.set_xlabel("")
    ax.set_ylabel(r"adjusted $R^2$" if letter == "A" else "")
    ax.text(-0.12, 1.12, letter, transform=ax.transAxes, fontsize=18, fontweight="bold", va="top")
    ax.set_title(title, fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # zoom y-axis to the box/whisker range (1.5*IQR) so model differences are
    # visible; outlier points beyond the whiskers are clipped from view
    lo, hi = yrange   # shared by both panels -> same y scale
    span = hi - lo
    ax.set_ylim(bottom=lo - 0.02 * span)

    pairs = [(order[0], order[1]), (order[1], order[2]), (order[0], order[2])]
    step = span * 0.085   # compact brackets (room for 11-pt stars)
    base = hi + step * 0.5
    for i, (a, b) in enumerate(pairs):
        stat, p = wilcoxon(data[a], data[b])
        stars = sig_stars(p)
        xi, xj = order.index(a), order.index(b)
        y = base + i * step
        ax.plot([xi, xi, xj, xj], [y, y + step * 0.2, y + step * 0.2, y], color="black", linewidth=1.0)
        ax.text((xi + xj) / 2, y + step * 0.25, stars, ha="center", va="bottom", fontsize=11)
    ax.set_ylim(top=base + len(pairs) * step + step)


def main():
    podcast_l0 = load_podcast(0)
    podcast_l36 = load_podcast(36)

    n0 = len(podcast_l0["main"])
    n36 = len(podcast_l36["main"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2))
    r0, r36 = whisker_range(podcast_l0), whisker_range(podcast_l36)
    yrange = (min(r0[0], r36[0]), max(r0[1], r36[1]))   # common y-axis for both panels
    draw_panel(axes[0], podcast_l0, f"Podcast, layer 0 (lexical)\nn={n0} neurons", "A", yrange)
    draw_panel(axes[1], podcast_l36, f"Podcast, layer 36 (compositional)\nn={n36} neurons", "B", yrange)

    fig.suptitle("OLS adjusted R² by model (main, interaction, full)\n"
                 "z-scored predictors, interaction terms orthogonalized to main effects",
                 fontsize=13, y=1.08)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"adj_r2_swarm_podcast_boxstrip.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"Saved adj_r2_swarm_podcast_boxstrip.{{png,pdf,svg}} to {FIG_DIR}")


if __name__ == "__main__":
    main()
