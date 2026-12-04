"""
Supplementary figure: proportion of podcast hippocampal neurons (n = 528) encoding the semantic and syntactic
embeddings at every GPT-2-large layer (0-36), Gaussian durint (run_gaussian_durint.py), random-shuffle
null only. Shading = Wilson 95% CI; dashed line = 5% false-positive rate.

Output: 6_figures/gaussian_durint/supp_layer_sweep.{png,pdf,svg}

Usage: python3 -u figures/make_layer_sweep_figure.py
"""
import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.stats.proportion import proportion_confint

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
RES = os.path.join(ROOT, "GaussianDurintResults", "gaussian_durint_podcast_listen_{t}_layer{l}.pkl")
OUT = os.path.join(ROOT, "6_figures", "gaussian_durint", "supp_layer_sweep")
LAYERS = np.arange(37)
COLOR = {"semantic": "#668CD8", "syntax": "#CC3300"}          # as in make_podcast_encoding_figure.py
LABEL = {"semantic": "Semantics", "syntax": "Syntax"}
N = 528


def counts(t, key):
    out = []
    for L in LAYERS:
        r = pickle.load(open(RES.format(t=t, l=L), "rb"))
        out.append(int(sum(v[key].sum() for v in r["patients"].values())))
    return np.array(out)


def main():
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    for key in ("is_sig_shuffle",):
        for t in ("semantic", "syntax"):
            k = counts(t, key)
            lo, hi = proportion_confint(k, N, method="wilson")
            ax.fill_between(LAYERS, 100 * lo, 100 * hi, color=COLOR[t], alpha=0.18, linewidth=0)
            ax.plot(LAYERS, 100 * k / N, color=COLOR[t], linewidth=2, marker="o", markersize=3.5,
                    markeredgecolor="white", markeredgewidth=0.6, label=LABEL[t])
            ax.text(36.6, 100 * k[-1] / N, LABEL[t], color="0.2", fontsize=8, va="center")
        ax.axhline(5, color="0.5", linestyle="--", linewidth=1)
        for L in (0, 24, 36):
            ax.axvline(L, color="0.85", linewidth=0.8, zorder=0)
        ax.set_xticks([0, 6, 12, 18, 24, 30, 36])
        ax.set_xlim(-0.5, 36.5)
        ax.set_xlabel("GPT-2 layer")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    ax.set_ylabel("Encoding neurons (% of 528)")
    ax.set_ylim(0, 52)
    ax.text(0.5, 6, "5% chance", color="0.45", fontsize=7, va="bottom")
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{OUT}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    print(f"saved {OUT}.png/.pdf/.svg")


if __name__ == "__main__":
    main()
