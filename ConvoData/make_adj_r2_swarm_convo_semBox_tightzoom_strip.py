"""
Conversation-data equivalent of make_adj_r2_swarm_podcast.py: strip+box plot
of per-neuron OLS adjusted R^2 (main/interact/full), pooled across all 15
conversation-data patients (625 neurons per condition), split by condition
(self=speaking, other=listening) and layer (0, 36) - 2x2 grid.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u make_adj_r2_swarm_convo.py
"""
import os
import pickle
import numpy as np
from scipy import stats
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
from matplotlib.patches import Rectangle

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
IN_ROOT = "/scratch/aniluchavez/ConvoDATAS/EncodingInteractionResults"
FIG_DIR = os.path.join(PROJECT_ROOT, "6_figures")

ALL_PATIENTS = [
    "PTYEU_task###", "PTYEV_task###", "PTYEY_task###", "PTYEZ_task###",
    "PTYFA_task###",  "PTYFC_task###", "PTYFF_task###", "PTYFG_task###",
    "PTYFI_task###",  "PTYFK_task###", "PTYFM_task###", "PTYFP_task###",
    "PTYFR_task###",  "PTYFS_task###", "PTYFU_task###",
]
NPC_INT = 3
CONDITIONS = {"self": "speaking", "other": "listening"}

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


def load_pooled_adj_r2(cond, layer):
    out = {m: [] for m in ALL_MODELS}
    for pid in ALL_PATIENTS:
        pkl_path = os.path.join(IN_ROOT, pid, f"hippocampus_{cond}_three_models_ols_layer{layer}_nPC{NPC_INT}.pkl")
        if not os.path.exists(pkl_path):
            continue
        with open(pkl_path, "rb") as f:
            r = pickle.load(f)
        for m in ALL_MODELS:
            out[m].append(r[m]["adj_r2"])
    return {m: np.concatenate(v) for m, v in out.items()}



def within_whiskers(x):
    """Points inside the 1.5*IQR whiskers - outliers are not drawn (boxes and stats use all points)."""
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return x[(x >= q1 - 1.5 * iqr) & (x <= q3 + 1.5 * iqr)]

def mean_sem_range(data):
    """Span of mean +/- SEM across the three models (for the zoomed mean +/- SEM view)."""
    lo, hi = np.inf, -np.inf
    for m in ALL_MODELS:
        mu = data[m].mean(); se = data[m].std(ddof=1) / np.sqrt(len(data[m]))
        se = stats.t.ppf(0.975, len(data[m]) - 1) * se   # use 95% CI extent for the zoom
        lo, hi = min(lo, mu - se), max(hi, mu + se)
    lo = min(lo, 0.0)                       # always keep zero in view
    pad = 0.08 * (hi - lo)
    return lo - pad, hi + pad


def whisker_range(data):
    """Lowest/highest whisker end (1.5*IQR rule) across the three models."""
    lo, hi = np.inf, -np.inf
    for m in ALL_MODELS:
        q1, q3 = np.percentile(data[m], [25, 75])
        iqr = q3 - q1
        lo = min(lo, data[m][data[m] >= q1 - 1.5 * iqr].min())
        hi = max(hi, data[m][data[m] <= q3 + 1.5 * iqr].max())
    return lo, hi


def darken(hex_color, f=0.65):
    """Darker shade of a model colour for the neuron dots."""
    r, g, b = matplotlib.colors.to_rgb(hex_color)
    return (r * f, g * f, b * f)


def draw_panel(ax, data, title, letter, show_ylabel, yrange):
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
    for i, m in enumerate(order):   # all neurons, jittered; clipped to the zoomed axis
        ax.scatter(i + rng_j.uniform(-0.28, 0.28, len(data[m])), data[m], s=6, color=MODEL_COLORS[m],
                   alpha=0.85, linewidths=0, zorder=1)
    for i, m in enumerate(order):
        color = MODEL_COLORS[m]
        mu = data[m].mean(); sem = data[m].std(ddof=1) / np.sqrt(len(data[m]))
        ci = stats.t.ppf(0.975, len(data[m]) - 1) * sem   # 95% CI half-width
        # box-plot look: box = mean +/- s.e.m., thick line = mean, capped whiskers = 95% CI
        w = 0.42
        ax.vlines(i, mu - ci, mu + ci, color="black", linewidth=1.5, zorder=3)
        ax.hlines([mu - ci, mu + ci], i - w / 4, i + w / 4, color="black", linewidth=1.5, zorder=3)
        ax.add_patch(Rectangle((i - w / 2, mu - sem), w, 2 * sem, facecolor=matplotlib.colors.to_rgba(color, 0.85),
                               edgecolor="black", linewidth=1.5, zorder=4))
        ax.hlines(mu, i - w / 2, i + w / 2, color="black", linewidth=2.4, zorder=5)
        ax.plot([i - 0.22, i + 0.22], [mu, mu], color="black", linewidth=1.8, zorder=4)   # mean line

    ax.axhline(0, color="0.6", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([MODEL_LABELS[m] for m in order], fontsize=8)
    ax.set_xlabel("")
    ax.set_ylabel(r"adjusted $R^2$" if show_ylabel else "", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.text(-0.15, 1.18, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")
    ax.set_title(title, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    pairs = [(order[0], order[1]), (order[1], order[2]), (order[0], order[2])]
    # zoom y-axis to the box/whisker range (1.5*IQR) so model differences are
    # visible; outlier points beyond the whiskers are clipped from view.
    # yrange is shared by all panels so every panel has the same y scale.
    lo, hi = yrange
    span = hi - lo
    ax.set_ylim(bottom=lo - 0.02 * span)
    step = span * 0.11   # bracket spacing
    base = hi + step * 0.3
    for i, (a, b) in enumerate(pairs):
        stat, p = wilcoxon(data[a], data[b])
        stars = sig_stars(p)
        xi, xj = order.index(a), order.index(b)
        y = base + i * step
        ax.plot([xi, xi, xj, xj], [y, y + step * 0.2, y + step * 0.2, y], color="black", linewidth=0.9)
        ax.text((xi + xj) / 2, y + step * 0.25, stars, ha="center", va="bottom", fontsize=8)
    ax.set_ylim(top=base + len(pairs) * step + step)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.5))
    letters = [["A", "B"], ["C", "D"]]
    panels = {(cond, layer): load_pooled_adj_r2(cond, layer)
              for cond in ("self", "other") for layer in (0, 36)}
    for row, cond in enumerate(("self", "other")):
        for col, layer in enumerate((0, 36)):
            data = panels[(cond, layer)]
            title = f"{CONDITIONS[cond]}, layer {layer}\nn={len(data['main'])} neurons"
            draw_panel(axes[row, col], data, title, letters[row][col], show_ylabel=(col == 0), yrange=mean_sem_range(data))

    fig.suptitle("Conversation data: OLS adjusted R² by model (main, interaction, full)\n"
                 "pooled across 15 patients, z-scored predictors, interaction terms orthogonalized to main effects",
                 fontsize=11, y=1.03)
    from matplotlib.ticker import MaxNLocator
    for ax in axes.ravel():   # each panel fits its own data + brackets tightly; round ticks inside
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"adj_r2_swarm_convo_semBox_tightzoom_strip.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"Saved adj_r2_swarm_convo_semBox_tightzoom_strip.{{png,pdf,svg}} to {FIG_DIR}")


if __name__ == "__main__":
    main()
