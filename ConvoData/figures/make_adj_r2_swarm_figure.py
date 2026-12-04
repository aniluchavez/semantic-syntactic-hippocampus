"""
Strip+box plot of per-neuron OLS adjusted R^2 (ridge_encoding_core.run_ols_three_models,
z-scored predictors + orthogonalized interaction terms) across the three
interaction-test models (main / interact / full), styled after the
reference figure (strip + box + pairwise significance brackets). One panel
each for podcast layer 0, podcast layer 36, and conversation-data pooled
across all patients/conditions/layers (all nPC=3).

Significance brackets: paired Wilcoxon signed-rank test across neurons,
*** p<.001, ** p<.01, * p<.05, ns otherwise.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_adj_r2_swarm_figure.py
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
import seaborn as sns

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
PODCAST_RES = os.path.join(PROJECT_ROOT, "PodcastEncodingInteractionResults")
CONVO_RES = "/scratch/aniluchavez/ConvoDATAS/EncodingInteractionResults"
FIG_DIR = os.path.join(PROJECT_ROOT, "6_figures")

MODEL_COLORS = {"main": "#3F8FD2", "interact": "#D6559C", "full": "#8B5FBF"}
MODEL_LABELS = {"main": "M1\n(main)", "interact": "M2\n(interact)", "full": "M3\n(full)"}
MODELS = ["main", "interact", "full"]

ALL_PATIENTS = [
    "PTYEU_task###", "PTYEV_task###", "PTYEY_task###", "PTYEZ_task###",
    "PTYFA_task###",  "PTYFC_task###", "PTYFF_task###", "PTYFG_task###",
    "PTYFI_task###",  "PTYFK_task###", "PTYFM_task###", "PTYFP_task###",
    "PTYFR_task###",  "PTYFS_task###", "PTYFU_task###",
]
CONDITIONS = ("self", "other")
LAYERS = (0, 36)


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
    return {name: r[name]["adj_r2"] for name in MODELS}


def load_convo_pooled():
    pooled = {name: [] for name in MODELS}
    for patient_ID in ALL_PATIENTS:
        for cond in CONDITIONS:
            for layer in LAYERS:
                path = os.path.join(CONVO_RES, patient_ID, f"hippocampus_{cond}_three_models_ols_layer{layer}_nPC3.pkl")
                if not os.path.exists(path):
                    continue
                with open(path, "rb") as f:
                    r = pickle.load(f)
                for name in MODELS:
                    if "adj_r2" in r.get(name, {}):
                        pooled[name].append(r[name]["adj_r2"])
    return {name: np.concatenate(v) for name, v in pooled.items() if v}



def within_whiskers(x):
    """Points inside the 1.5*IQR whiskers - outliers are not drawn (boxes and stats use all points)."""
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return x[(x >= q1 - 1.5 * iqr) & (x <= q3 + 1.5 * iqr)]

def draw_panel(ax, data, title, letter):
    order = ["main", "interact", "full"]   # fixed: simplest -> most complex  # lowest -> highest mean adj R^2
    n = len(data["main"])
    df = pd.DataFrame({
        "model": np.repeat(MODELS, n),
        "adj_r2": np.concatenate([data[m] for m in MODELS]),
    })
    trimmed = {m: within_whiskers(data[m]) for m in MODELS}
    df_strip = pd.DataFrame({
        "model": np.concatenate([[m] * len(trimmed[m]) for m in MODELS]),
        "adj_r2": np.concatenate([trimmed[m] for m in MODELS]),
    })

    sns.stripplot(data=df_strip, x="model", y="adj_r2", order=order, ax=ax,
                  palette=[MODEL_COLORS[m] for m in order], size=3, alpha=0.35, jitter=0.28, zorder=1)
    sns.boxplot(data=df, x="model", y="adj_r2", order=order, ax=ax,
                showfliers=False, width=0.35,
                boxprops=dict(facecolor="white", edgecolor="black", linewidth=1.3, zorder=3),
                whiskerprops=dict(color="black", linewidth=1.3, zorder=3),
                capprops=dict(color="black", linewidth=1.3, zorder=3),
                medianprops=dict(color="black", linewidth=1.6, zorder=3))

    ax.axhline(0, color="0.6", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([MODEL_LABELS[m] for m in order])
    ax.set_xlabel("")
    ax.set_ylabel(r"adjusted $R^2$" if letter in ("A", "C", "E") else "")
    ax.text(-0.12, 1.12, letter, transform=ax.transAxes, fontsize=18, fontweight="bold", va="top")
    ax.set_title(title, fontsize=11)

    pairs = [(order[0], order[1]), (order[1], order[2]), (order[0], order[2])]
    # zoom y-axis to the box/whisker range (1.5*IQR) so model differences are
    # visible; outlier points beyond the whiskers are clipped from view
    lo, hi = np.inf, -np.inf
    for m in MODELS:
        q1, q3 = np.percentile(data[m], [25, 75])
        iqr = q3 - q1
        lo = min(lo, data[m][data[m] >= q1 - 1.5 * iqr].min())
        hi = max(hi, data[m][data[m] <= q3 + 1.5 * iqr].max())
    span = hi - lo
    ax.set_ylim(bottom=lo - 0.02 * span)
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
    convo_pooled = load_convo_pooled()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    draw_panel(axes[0], podcast_l0, f"Podcast, layer 0 (lexical)\nn={len(podcast_l0['main'])} neurons", "A")
    draw_panel(axes[1], podcast_l36, f"Podcast, layer 36 (compositional)\nn={len(podcast_l36['main'])} neurons", "B")
    draw_panel(axes[2], convo_pooled, f"Conversation data, pooled\nn={len(convo_pooled['main'])} neuron-sessions", "C")

    fig.suptitle("OLS adjusted R² by model (main, interaction, full)\n"
                 "z-scored predictors, interaction terms orthogonalized to main effects",
                 fontsize=14, y=1.06)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"adj_r2_swarm_by_model.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"Saved adj_r2_swarm_by_model.{{png,pdf,svg}} to {FIG_DIR}")


if __name__ == "__main__":
    main()
