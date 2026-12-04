"""
Bar plot of standardized beta magnitudes (mean |beta| per neuron, averaged
over the PCs within each predictor block: semantic, syntax, interaction),
styled after the reference figure: main model (semantic+syntax) and full
model (semantic+syntax+interaction), with SEM error bars and paired
Wilcoxon significance brackets between predictor blocks.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_beta_magnitude_bars.py
"""
import os
import pickle
import numpy as np
from scipy.stats import wilcoxon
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

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
PODCAST_RES = os.path.join(PROJECT_ROOT, "PodcastEncodingInteractionResults")
FIG_DIR = os.path.join(PROJECT_ROOT, "6_figures")

WORD_C = "#2A9D8F"
CONTEXT_C = "#7B5FC4"
INTERACT_C = "#E8A317"


def sig_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def per_neuron_mean_abs_beta(Beta, lo, hi):
    """Beta: [p+1 x n_neurons] (row 0 = intercept). Returns [n_neurons] mean |beta| in block."""
    return np.abs(Beta[lo:hi]).mean(axis=0)


def draw_bracket(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black", linewidth=1.0)
    ax.text((x1 + x2) / 2, y + h * 1.15, text, ha="center", va="bottom", fontsize=10)


def upper_fence(v):
    q1, q3 = np.percentile(v, [25, 75])
    return q3 + 1.5 * (q3 - q1)


def add_dots(ax, x, vals, colors, seed=0):
    """Every neuron as a jittered dot (outliers above 1.5*IQR not drawn; bars/stats use all neurons)."""
    rng = np.random.default_rng(seed)
    for xi, v, c in zip(x, vals, colors):
        keep = v[v <= upper_fence(v)]
        ax.scatter(xi + rng.uniform(-0.28, 0.28, len(keep)), keep, s=6, color=c,
                   linewidths=0, alpha=0.6, zorder=3)


def draw_m2(ax, ymax_shared, sem_vals, syn_vals, layer):
    means = [sem_vals.mean(), syn_vals.mean()]
    sems = [sem_vals.std(ddof=1) / np.sqrt(len(sem_vals)), syn_vals.std(ddof=1) / np.sqrt(len(syn_vals))]
    colors = [WORD_C, CONTEXT_C]
    x = [0, 1]
    ax.bar(x, means, yerr=sems, color=colors, alpha=0.45, capsize=4, width=0.8, zorder=2,
           error_kw=dict(linewidth=1.8, capthick=1.8, zorder=5))
    ax.set_xticks(x)
    ax.set_xticklabels([r"$|\beta_{semantic}|$", r"$|\beta_{syntax}|$"])
    ax.set_ylabel("mean |standardized beta|")
    ax.set_title(f"main model:\nsemantic + syntax\n(podcast layer {layer})", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _, p = wilcoxon(sem_vals, syn_vals)
    add_dots(ax, x, [sem_vals, syn_vals], colors)
    ymax = max(upper_fence(v) for v in (sem_vals, syn_vals))   # brackets just above the dots
    draw_bracket(ax, 0, 1, ymax * 1.04, ymax * 0.025, sig_stars(p))
    ax.set_ylim(0, ymax_shared * 1.36)   # same y scale in every panel/figure of this set


def draw_m3(ax, ymax_shared, sem_vals, syn_vals, int_vals, layer):
    means = [sem_vals.mean(), syn_vals.mean(), int_vals.mean()]
    sems = [v.std(ddof=1) / np.sqrt(len(v)) for v in (sem_vals, syn_vals, int_vals)]
    colors = [WORD_C, CONTEXT_C, INTERACT_C]
    x = [0, 1, 2]
    ax.bar(x, means, yerr=sems, color=colors, alpha=0.45, capsize=4, width=0.8, zorder=2,
           error_kw=dict(linewidth=1.8, capthick=1.8, zorder=5))
    ax.set_xticks(x)
    ax.set_xticklabels([r"$|\beta_{semantic}|$", r"$|\beta_{syntax}|$", r"$|\beta_{interaction}|$"])
    ax.set_ylabel("mean |standardized beta|")
    ax.set_title(f"full model:\nsemantic + syntax + interaction\n(podcast layer {layer})",
                 fontsize=10, color="#B8860B")
    ax.set_ylabel("")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    pairs = [(0, 1, sem_vals, syn_vals), (1, 2, syn_vals, int_vals), (0, 2, sem_vals, int_vals)]
    add_dots(ax, x, [sem_vals, syn_vals, int_vals], colors)
    ymax = max(upper_fence(v) for v in (sem_vals, syn_vals, int_vals))   # brackets just above the dots
    for i, (xi, xj, a, b) in enumerate(pairs):
        _, p = wilcoxon(a, b)
        y = ymax * (1.04 + i * 0.09)
        draw_bracket(ax, xi, xj, y, ymax * 0.025, sig_stars(p))
    ax.set_ylim(0, ymax_shared * 1.36)   # same y scale in every panel/figure of this set


def bar_top(vals):
    return max(v.mean() + v.std(ddof=1) / np.sqrt(len(v)) for v in vals)


def load_layer(layer):
    with open(os.path.join(PODCAST_RES, f"three_models_ols_layer{layer}_nPC3.pkl"), "rb") as f:
        return pickle.load(f)


def main():
    blocks = {}
    for layer in (0, 36):
        r = load_layer(layer)
        nPC, g = r["nPC_int"], r["full_predictor_groups"]
        blocks[layer] = [per_neuron_mean_abs_beta(r["main"]["Beta"], 1, 1 + nPC),
                         per_neuron_mean_abs_beta(r["main"]["Beta"], 1 + nPC, 1 + 2 * nPC),
                         *(per_neuron_mean_abs_beta(r["full"]["Beta"], *g[k]) for k in ("word", "context", "interaction"))]
    ymax_shared = max(upper_fence(v) for vs in blocks.values() for v in vs)   # common y-axis fitting the dots
    for layer in (0, 36):
        r = load_layer(layer)

        Beta_main = r["main"]["Beta"]
        nPC = r["nPC_int"]
        sem_main = per_neuron_mean_abs_beta(Beta_main, 1, 1 + nPC)
        syn_main = per_neuron_mean_abs_beta(Beta_main, 1 + nPC, 1 + 2 * nPC)

        Beta_full = r["full"]["Beta"]
        g = r["full_predictor_groups"]
        sem_full = per_neuron_mean_abs_beta(Beta_full, *g["word"])
        syn_full = per_neuron_mean_abs_beta(Beta_full, *g["context"])
        int_full = per_neuron_mean_abs_beta(Beta_full, *g["interaction"])

        fig, axes = plt.subplots(1, 2, figsize=(5.6, 4.8), gridspec_kw={"width_ratios": [2, 3]})   # narrow panels, widths match bar counts
        draw_m2(axes[0], ymax_shared, sem_main, syn_main, layer)
        draw_m3(axes[1], ymax_shared, sem_full, syn_full, int_full, layer)
        fig.tight_layout()

        for ext in ("png", "pdf", "svg"):
            kw = {"dpi": 200} if ext == "png" else {}
            fig.savefig(os.path.join(FIG_DIR, f"beta_magnitude_layer{layer}_dots.{ext}"), **kw)
        plt.close(fig)
        print(f"Saved beta_magnitude_layer{layer}_dots.{{png,pdf,svg}}")


if __name__ == "__main__":
    main()
