"""
Strip+box plot of per-neuron cross-validated R^2 (NOT adjusted R^2 - see
ridge_encoding_core.cv_r2_at_best_lambda docstring for why: these are ridge
CV models, not OLS, so a held-out CV R^2 is the correct analog rather than
an OLS-style predictor-count penalty) across the three interaction-test
models (main / interact / full), styled after the reference figure (strip +
box + pairwise significance brackets). One panel each for podcast layer 0,
podcast layer 36 (both nPC=3), and conversation-data pooled across all
patients/conditions/layers (nPC=3).

Significance brackets: paired Wilcoxon signed-rank test across neurons
(same neurons scored under all three models, so paired is appropriate),
*** p<.001, ** p<.01, * p<.05, ns otherwise.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_cv_r2_swarm_figure.py
"""
import os
import pickle
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    with open(os.path.join(PODCAST_RES, f"three_models_layer{layer}_nPC3.pkl"), "rb") as f:
        r = pickle.load(f)
    return {name: r[name]["cv_r2"] for name in MODELS}


def load_convo_pooled():
    pooled = {name: [] for name in MODELS}
    for patient_ID in ALL_PATIENTS:
        for cond in CONDITIONS:
            for layer in LAYERS:
                path = os.path.join(CONVO_RES, patient_ID, f"hippocampus_{cond}_three_models_layer{layer}_nPC3.pkl")
                if not os.path.exists(path):
                    continue
                with open(path, "rb") as f:
                    r = pickle.load(f)
                for name in MODELS:
                    if "cv_r2" in r.get(name, {}):
                        pooled[name].append(r[name]["cv_r2"])
    return {name: np.concatenate(v) for name, v in pooled.items() if v}


def draw_panel(ax, data, title, letter):
    """data: dict model -> array of per-neuron cv_r2 values (paired across models, same length)."""
    n = len(data["main"])
    df = pd.DataFrame({
        "model": np.repeat(MODELS, n),
        "cv_r2": np.concatenate([data[m] for m in MODELS]),
    })

    sns.stripplot(data=df, x="model", y="cv_r2", order=MODELS, ax=ax,
                  palette=[MODEL_COLORS[m] for m in MODELS], size=3, alpha=0.35, jitter=0.28, zorder=1)
    sns.boxplot(data=df, x="model", y="cv_r2", order=MODELS, ax=ax,
                showfliers=False, width=0.35,
                boxprops=dict(facecolor="white", edgecolor="black", linewidth=1.3, zorder=3),
                whiskerprops=dict(color="black", linewidth=1.3, zorder=3),
                capprops=dict(color="black", linewidth=1.3, zorder=3),
                medianprops=dict(color="black", linewidth=1.6, zorder=3))

    ax.axhline(0, color="0.6", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS])
    ax.set_xlabel("")
    ax.set_ylabel(r"CV $R^2$" if letter in ("A", "C", "E") else "")
    ax.text(-0.12, 1.12, letter, transform=ax.transAxes, fontsize=18, fontweight="bold", va="top")
    ax.set_title(title, fontsize=11)

    pairs = [("main", "interact"), ("interact", "full"), ("main", "full")]
    ymax = df["cv_r2"].quantile(0.98)
    yrange = df["cv_r2"].max() - df["cv_r2"].min()
    step = max(yrange * 0.12, 0.002)
    base = ymax + step
    for i, (a, b) in enumerate(pairs):
        stat, p = wilcoxon(data[a], data[b])
        stars = sig_stars(p)
        xi, xj = MODELS.index(a), MODELS.index(b)
        y = base + i * step
        ax.plot([xi, xi, xj, xj], [y, y + step * 0.2, y + step * 0.2, y], color="black", linewidth=1.0)
        ax.text((xi + xj) / 2, y + step * 0.25, stars, ha="center", va="bottom", fontsize=11)
    ax.set_ylim(top=base + len(pairs) * step + step)


def main():
    podcast_l0 = load_podcast(0)
    podcast_l36 = load_podcast(36)
    convo_pooled = load_convo_pooled()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    draw_panel(axes[0], podcast_l0, "Podcast, layer 0 (lexical)\nn=498 neurons", "A")
    draw_panel(axes[1], podcast_l36, "Podcast, layer 36 (compositional)\nn=498 neurons", "B")
    draw_panel(axes[2], convo_pooled, f"Conversation data, pooled\nn={len(convo_pooled['main'])} neuron-sessions", "C")

    fig.suptitle("Cross-validated R² by model (main vs. interaction-only vs. full)", fontsize=14, y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"cv_r2_swarm_by_model.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"Saved cv_r2_swarm_by_model.{{png,pdf,svg}} to {FIG_DIR}")


if __name__ == "__main__":
    main()
