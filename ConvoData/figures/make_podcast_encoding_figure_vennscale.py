"""
Same style as make_encoding_figure.py's convo_encoding_combined figure
(pie charts of % neurons significantly encoding semantic/syntactic content
at layer 0 vs layer 36, plus Venn diagrams of the overlap), but for the
podcast (single patient, 498 hippocampal neurons, listening only - no
speaking/listening split like the conversation data has).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_podcast_encoding_figure.py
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
from matplotlib_venn import venn2

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"

RESULTS_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/PodcastEncodingResults"
OUT_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/6_figures"

BLUE = "#668CD8"       # semantic (blue)
RED = "#CC3300"        # syntax (red)
LIGHT_GRAY = "#CBCBCB" # semantic non-sig bg
MED_GRAY = "#939598"   # syntax non-sig bg


def load_is_sig(embedding_type, layer):
    pkl_path = os.path.join(RESULTS_ROOT, f"hippocampus_{embedding_type}_layer{layer}",
                             "encoding_permutation_results.pkl")
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    return d["is_sig"]


def draw_pie(ax, n_sig, n_total, color, bg_color, title):
    pct = 100 * n_sig / n_total if n_total else 0
    wedgeprops = {"edgecolor": "white", "linewidth": 1}
    wedges, _ = ax.pie([n_sig, n_total - n_sig], colors=[color, bg_color],
                        startangle=90, counterclock=False, wedgeprops=wedgeprops)
    for w, val in zip(wedges, [pct, 100 - pct]):
        ang = np.deg2rad((w.theta1 + w.theta2) / 2)
        r = 0.6
        ax.text(r * np.cos(ang), r * np.sin(ang), f"{val:.0f}%",
                ha="center", va="center", fontsize=16, fontweight="bold", color="white")
    ax.set_title(f"{title}\nn = {n_sig}/{n_total}", fontsize=10, fontweight="bold")


def draw_venn(ax, sig_a, sig_b, title):
    a_only = int(np.sum(sig_a & ~sig_b))
    b_only = int(np.sum(sig_b & ~sig_a))
    overlap = int(np.sum(sig_a & sig_b))
    n_total = len(sig_a)
    v = venn2(subsets=(a_only, b_only, overlap), set_labels=("semantic", "syntax"), ax=ax,
              subset_label_formatter=lambda x: f"{100 * x / n_total:.0f}%")
    if v.get_patch_by_id("10"):
        v.get_patch_by_id("10").set_color(BLUE); v.get_patch_by_id("10").set_alpha(1.0); v.get_patch_by_id("10").set_edgecolor("none")
    if v.get_patch_by_id("01"):
        v.get_patch_by_id("01").set_color(RED); v.get_patch_by_id("01").set_alpha(1.0); v.get_patch_by_id("01").set_edgecolor("none")
    if v.get_patch_by_id("11"):
        v.get_patch_by_id("11").set_color("#995F6C"); v.get_patch_by_id("11").set_alpha(1.0); v.get_patch_by_id("11").set_edgecolor("none")
    for lbl, c in zip(v.set_labels, (BLUE, RED)):
        if lbl:
            lbl.set_color(c); lbl.set_fontsize(12)
    for lbl in v.subset_labels:
        if lbl:
            lbl.set_fontsize(14)
    ax.set_title(f"{title}\nn={n_total} neurons | overlap={100 * overlap / n_total:.0f}%", fontsize=10, fontweight="bold")


def main():
    fig, axes = plt.subplots(2, 4, figsize=(13, 10), gridspec_kw={"height_ratios": [1, 1.7]})
    gs = axes[0, 0].get_gridspec()
    for ax in axes[1, :]:
        ax.remove()
    ax_venn_l0 = fig.add_subplot(gs[1, 0:2])
    ax_venn_l36 = fig.add_subplot(gs[1, 2:4])

    layer_data = {}
    for layer in (0, 36):
        sig_sem = load_is_sig("semantic", layer)
        sig_syn = load_is_sig("syntax", layer)
        layer_data[layer] = (sig_sem, sig_syn)

    for col_offset, layer in ((0, 0), (2, 36)):
        sig_sem, sig_syn = layer_data[layer]
        draw_pie(axes[0, col_offset], int(sig_sem.sum()), len(sig_sem), BLUE, LIGHT_GRAY,
                  "semantic encoding")
        draw_pie(axes[0, col_offset + 1], int(sig_syn.sum()), len(sig_syn), RED, MED_GRAY,
                  "syntactic encoding")

    fig.text(0.27, 0.92, "layer 0", ha="center", fontsize=13, fontweight="bold")
    fig.text(0.73, 0.92, "layer 36", ha="center", fontsize=13, fontweight="bold")

    draw_venn(ax_venn_l0, *layer_data[0], "layer 0")
    draw_venn(ax_venn_l36, *layer_data[36], "layer 36")
    from venn_scale import rescale_venns
    rescale_venns([(ax_venn_l0, int((layer_data[0][0] | layer_data[0][1]).sum())),
                   (ax_venn_l36, int((layer_data[36][0] | layer_data[36][1]).sum()))])

    n_total = len(layer_data[0][0])
    fig.suptitle(f"Ridge encoding: podcast listening (hippocampus, pooled across patients, n={n_total} neurons)",
                 fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.90])

    out_path = os.path.join(OUT_DIR, "podcast_encoding_combined_venn_to_scale.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    out_pdf = os.path.join(OUT_DIR, "podcast_encoding_combined_venn_to_scale.pdf")
    fig.savefig(out_pdf, bbox_inches="tight")
    out_svg = os.path.join(OUT_DIR, "podcast_encoding_combined_venn_to_scale.svg")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}, {out_pdf}, {out_svg}")


if __name__ == "__main__":
    main()
