"""
Null-corrected beta magnitudes (full model, podcast, nPC_int = 3) from beta_null_permtest_podcast.py:
per neuron, mean |standardized beta| in each block minus its mean under 1000 circular shifts of the
firing rates. Bars = mean +/- SEM across neurons, dots = neurons (no outlines), dashed line = null (0).
Stars above bars: permutation p(block > null). Brackets: permutation p for interaction vs each main effect.
Both layers share one y axis.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_beta_null_corrected_bars.py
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

from make_beta_magnitude_bars_dots import (WORD_C, CONTEXT_C, INTERACT_C, sig_stars, draw_bracket,
                                           upper_fence, PODCAST_RES, FIG_DIR)   # also sets editable-font rcParams

BLOCKS = ("semantic", "syntax", "interaction")
COLORS = (WORD_C, CONTEXT_C, INTERACT_C)
LABELS = (r"$|\beta_{semantic}|$", r"$|\beta_{syntax}|$", r"$|\beta_{interaction}|$")


def lower_fence(v):
    q1, q3 = np.percentile(v, [25, 75])
    return q1 - 1.5 * (q3 - q1)


def main():
    with open(os.path.join(PODCAST_RES, "beta_null_permtest_nPC3.pkl"), "rb") as f:
        R = pickle.load(f)

    hi = max(upper_fence(R[L]["excess"][k]) for L in (0, 36) for k in BLOCKS)
    lo = min(lower_fence(R[L]["excess"][k]) for L in (0, 36) for k in BLOCKS)
    span = hi - lo

    fig, axes = plt.subplots(1, 2, figsize=(5.6, 4.8), sharey=True)
    rng = np.random.default_rng(0)
    for ax, L in zip(axes, (0, 36)):
        x = np.arange(3)
        vals = [R[L]["excess"][k] for k in BLOCKS]
        means = [v.mean() for v in vals]
        sems = [v.std(ddof=1) / np.sqrt(len(v)) for v in vals]
        ax.bar(x, means, yerr=sems, color=COLORS, alpha=0.45, capsize=4, width=0.8, zorder=2,
               error_kw=dict(linewidth=1.8, capthick=1.8, zorder=5))
        for xi, v, c in zip(x, vals, COLORS):   # dots inside the 1.5*IQR fences; stats use all neurons
            keep = v[(v <= upper_fence(v)) & (v >= lower_fence(v))]
            ax.scatter(xi + rng.uniform(-0.28, 0.28, len(keep)), keep, s=6, color=c,
                       linewidths=0, alpha=0.6, zorder=3)
        ax.axhline(0, color="0.4", linewidth=0.9, linestyle="--", zorder=4)
        for xi, k in zip(x, BLOCKS):
            ax.text(xi, hi + span * 0.03, sig_stars(R[L]["p_block"][k]), ha="center", va="bottom", fontsize=9)
        for i, (xj, m) in enumerate(((0, "semantic"), (1, "syntax"))):
            draw_bracket(ax, xj, 2, hi + span * (0.13 + 0.11 * i), span * 0.03, sig_stars(R[L]["p_contrast"][m]))
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS)
        ax.set_title(f"podcast layer {L}", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("|standardized beta| above null")
    axes[0].set_ylim(lo - span * 0.05, hi + span * 0.42)
    fig.suptitle(f"Full model, null-corrected ({R['n_perm']} circular shifts)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"beta_null_corrected_podcast.{ext}"), transparent=True, **kw)
    print("Saved beta_null_corrected_podcast.{png,pdf,svg}")


if __name__ == "__main__":
    main()
