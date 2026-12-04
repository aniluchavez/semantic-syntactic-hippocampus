"""
Same 4-panel RSA scaling layout as make_jabberwocky_rsa_4panel.py, applied to
the podcast (single-patient, 498-neuron) RSA results from run_podcast_rsa.py's
saved pkls - no recomputation, just replots:
  A: lexical (semantic), layer 0        B: syntactic emb, layer 0
  C: compositional lexical (semantic), layer 36   D: compositional syntactic emb, layer 36

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_podcast_rsa_4panel.py
"""
import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# editable text in Illustrator: TrueType/CID embedding (not Type 3 outlines), Helvetica-metric font,
# and math text (rho) in the same font so it stays editable too
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans",
    "mathtext.it": "Nimbus Sans:italic", "mathtext.bf": "Nimbus Sans:bold",
})

RSA_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/PodcastRSAResults"
FIG_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/6_figures"

SEM_COLOR = "#668CD8"  # semantic = blue  (matches podcast_encoding_combined)
SYN_COLOR = "#CC3300"  # syntax = red

PANELS = [
    ("A", "lexical", "layer 0", "semantic", 0, SEM_COLOR),
    ("B", "syntactic emb", "layer 0", "syntax", 0, SYN_COLOR),
    ("C", "compositional lexical", "layer 36", "semantic", 36, SEM_COLOR),
    ("D", "compositional syntactic emb", "layer 36", "syntax", 36, SYN_COLOR),
]



N_YTICKS = 6


def set_n_ticks(ax, n):
    """Exactly n evenly spaced y ticks at round values (step = 1, 2, 2.5 or 5 x 10^k) covering the data."""
    lo, hi = ax.get_ylim()
    raw = (hi - lo) / (n - 1)
    k = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 2.5, 5, 10, 20):
        step = m * k
        start = np.floor(lo / step + 1e-9) * step
        if start + step * (n - 1) >= hi - 1e-12:
            break
    ticks = start + step * np.arange(n)
    ax.set_yticks(ticks)
    ax.set_ylim(ticks[0], ticks[-1])


def main():
    # square figure with square panels
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 5.5))
    axes = axes.flatten()

    for ax, (label, title, layer_label, embedding_type, layer, color) in zip(axes, PANELS):
        with open(os.path.join(RSA_DIR, f"rsa_{embedding_type}_layer{layer}.pkl"), "rb") as f:
            res = pickle.load(f)
        sizes = np.array(res["sizes"])
        rho = np.array(res["rho_mean"]); lo = np.array(res["rho_lo"]); hi = np.array(res["rho_hi"])
        shuf = np.array(res["shuf_mean"]); shuf_lo = np.array(res["shuf_lo"]); shuf_hi = np.array(res["shuf_hi"])

        ax.fill_between(sizes, shuf_lo, shuf_hi, color="0.6", alpha=0.35, linewidth=0, label="Shuffle (95% CI)")
        ax.plot(sizes, shuf, color="0.35", linestyle="--", linewidth=0.9, label="Shuffle mean")
        ax.fill_between(sizes, lo, hi, color=color, alpha=0.25, linewidth=0, label="Data (95% CI)")
        ax.plot(sizes, rho, color=color, linewidth=1.2, marker="o", markersize=2.5, label="Data mean")

        ax.text(-0.22, 1.2, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
        ax.set_title(title, fontsize=6.5, pad=10)
        ax.text(0.05, 0.95, layer_label, transform=ax.transAxes, fontsize=6, fontweight="bold", va="top")
        ax.set_xlabel("Number of neurons", fontsize=6)
        ax.set_ylabel(r"Spearman($\rho$)", fontsize=6)
        ax.tick_params(labelsize=5.5, length=2.5)
        ax.legend(loc="lower right" if rho[-1] > rho[0] else "upper right", fontsize=4, framealpha=0.9,
                  handlelength=1.2, borderpad=0.3, labelspacing=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_box_aspect(1)

    # each panel keeps its own range but gets the same number of evenly spaced y ticks
    for a in axes:
        set_n_ticks(a, N_YTICKS)
    fig.suptitle(f"Podcast RSA decimation scaling\n(hippocampus, n={res['n_words']} words, single patient)",
                 fontsize=7, y=0.99)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.86, bottom=0.07, hspace=0.5, wspace=0.4)

    out_png = os.path.join(FIG_DIR, "podcast_rsa_4panel.png")
    out_pdf = os.path.join(FIG_DIR, "podcast_rsa_4panel.pdf")
    out_svg = os.path.join(FIG_DIR, "podcast_rsa_4panel.svg")
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    fig.savefig(out_svg)
    print(f"Saved: {out_png}, {out_pdf}, {out_svg}")


if __name__ == "__main__":
    main()
