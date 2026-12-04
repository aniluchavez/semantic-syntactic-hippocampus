"""
Re-plots the Jabberwocky RSA decimation-scaling curves with the noise-ceiling
/ reliability correction applied: corrected_rho = raw_rho / sqrt(reliability),
where reliability is each embedding RDM's own split-half reliability
(rdm_reliability_correction.py) - a classical-test-theory attenuation
correction, applied uniformly across all neuron-subset sizes N since the GPT
RDM's reliability doesn't depend on how many neurons are sampled on the
neural side. No RSA recomputation needed - just rescales the existing curves
(and their CI/shuffle bands) and re-plots both figure styles already built.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_jabberwocky_rsa_corrected.py
"""
import os
SUFFIX = "_yfxfix"   # results/figures from the PTYFX clock-fixed Jabberwocky windows ("" = pre-fix)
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

RSA_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/Jabberwocky/RSAResults" + SUFFIX
FIG_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/6_figures"

PINK = "#D6336C"
PURPLE = "#6741D9"

EMB_LAYER_COMBOS = [("semantic", 0), ("syntax", 0), ("semantic", 36), ("syntax", 36)]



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


def load_corrected():
    with open(os.path.join(RSA_DIR, "gpt_rdm_reliabilities.pkl"), "rb") as f:
        reliabilities = pickle.load(f)
    out = {}
    for embedding_type, layer in EMB_LAYER_COMBOS:
        with open(os.path.join(RSA_DIR, f"rsa_{embedding_type}_layer{layer}.pkl"), "rb") as f:
            res = pickle.load(f)
        scale = 1.0 / np.sqrt(reliabilities[(embedding_type, layer)])
        corrected = dict(res)
        for key in ("rho_mean", "rho_lo", "rho_hi", "shuf_mean", "shuf_lo", "shuf_hi"):
            corrected[key] = [v * scale for v in res[key]]
        corrected["reliability"] = reliabilities[(embedding_type, layer)]
        out[(embedding_type, layer)] = corrected
    return out


def make_combined(results):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_box_aspect(1)  # square plotting area
    styles = {
        ("semantic", 0): dict(color=PINK, linestyle="--", marker="o", label="semantic L0"),
        ("syntax", 0): dict(color=PURPLE, linestyle="--", marker="o", label="syntax L0"),
        ("semantic", 36): dict(color=PINK, linestyle="-", marker="s", label="semantic L36"),
        ("syntax", 36): dict(color=PURPLE, linestyle="-", marker="s", label="syntax L36"),
    }
    all_shuf_mean = []
    n_words = None
    for key, res in results.items():
        sizes = res["sizes"]; n_words = res["n_words"]
        positions = np.arange(len(sizes))
        rho = np.array(res["rho_mean"]); lo = np.array(res["rho_lo"]); hi = np.array(res["rho_hi"])
        st = styles[key]
        ax.plot(positions, rho, **st, linewidth=1.8, markersize=6)
        ax.fill_between(positions, lo, hi, color=st["color"], alpha=0.15, linewidth=0)
        all_shuf_mean.append(res["shuf_mean"])
    shuf_avg = np.mean(all_shuf_mean, axis=0)
    ax.plot(positions, shuf_avg, color="gray", linestyle=":", linewidth=1.5, label="shuffle null (avg)")
    ax.set_xticks(positions); ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("# neurons in subset")
    ax.set_ylabel("Ceiling-corrected Spearman $\\rho$\n(GPT RDM vs HIP RDM)")
    ax.set_title(f"RSA decimation scaling, RELIABILITY-CORRECTED - Jabberwocky\n"
                 f"(hippocampus, pooled n={n_words} words, 8 patients)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"jabberwocky_rsa_scaling_corrected.{ext}"), **kw)
    plt.close(fig)
    print("Saved combined corrected figure")


def make_4panel(results):
    panels = [
        ("A", "lexical", "layer 0", "semantic", 0, PINK),
        ("B", "syntactic emb", "layer 0", "syntax", 0, PURPLE),
        ("C", "compositional lexical", "layer 36", "semantic", 36, PINK),
        ("D", "compositional syntactic emb", "layer 36", "syntax", 36, PURPLE),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    axes = axes.flatten()
    n_words = None
    for ax, (label, title, layer_label, embedding_type, layer, color) in zip(axes, panels):
        res = results[(embedding_type, layer)]
        n_words = res["n_words"]
        sizes = np.array(res["sizes"])
        rho = np.array(res["rho_mean"]); lo = np.array(res["rho_lo"]); hi = np.array(res["rho_hi"])
        shuf = np.array(res["shuf_mean"]); shuf_lo = np.array(res["shuf_lo"]); shuf_hi = np.array(res["shuf_hi"])

        ax.fill_between(sizes, shuf_lo, shuf_hi, color="0.6", alpha=0.35, linewidth=0, label="Shuffle (95% CI)")
        ax.plot(sizes, shuf, color="0.35", linestyle="--", linewidth=1.3, label="Shuffle mean")
        ax.fill_between(sizes, lo, hi, color=color, alpha=0.25, linewidth=0, label="Data (95% CI)")
        ax.plot(sizes, rho, color=color, linewidth=1.8, marker="o", markersize=5, label="Data mean")

        ax.text(0.02, 1.22, label, transform=ax.transAxes, fontsize=22, fontweight="bold", va="top")
        ax.set_title(title, fontsize=14, pad=34)
        ax.text(0.05, 0.95, f"{layer_label}\nreliability={res['reliability']:.2f}",
                transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
        ax.set_xlabel("Number of neurons")
        ax.set_ylabel(r"Ceiling-corrected Spearman($\rho$)")
        ax.legend(loc="lower right" if rho[-1] > rho[0] else "upper right", fontsize=8, framealpha=0.9)
        ax.grid(alpha=0.2)
        ax.set_box_aspect(1)

    # each panel keeps its own range but gets the same number of evenly spaced y ticks
    for a in axes:
        set_n_ticks(a, N_YTICKS)
    fig.suptitle(f"Jabberwocky RSA decimation scaling, RELIABILITY-CORRECTED\n"
                 f"(hippocampus, pooled n={n_words} words, 8 patients)", fontsize=15, y=0.985)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.05, hspace=0.35, wspace=0.25)

    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"jabberwocky_rsa_4panel_corrected.{ext}"), **kw)
    plt.close(fig)
    print("Saved 4-panel corrected figure")


if __name__ == "__main__":
    results = load_corrected()
    make_combined(results)
    make_4panel(results)
