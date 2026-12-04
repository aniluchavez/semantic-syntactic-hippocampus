"""
Reproduces the style of 6_figures/draft_figure1.ai (pie charts of % neurons
significantly encoding semantic/syntactic content at layer 0 vs layer 36, plus
Venn diagrams of the semantic/syntax significant-neuron overlap) for the
ConvoDATAS ridge-encoding results, pooling neurons across all 15 patients.

Colors validated with the dataviz skill's CVD checker
(scripts/validate_palette.js "#B2182B,#7FBF7B" --mode light -> ALL CHECKS PASS,
deutan ΔE 24.1; green gets a contrast WARN satisfied by the existing bold
direct-label percentages, same treatment as the reference figure's orange):
  semantic = #B2182B (red),  syntax = #7FBF7B (green)
  semantic non-sig bg = #CBCBCB (light gray), syntax non-sig bg = #939598 (med gray)

One figure per condition (self=speaking, other=listening).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_encoding_figure.py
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
import matplotlib.patheffects as pe
from matplotlib_venn import venn2

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"

RESULTS_ROOT = "/scratch/aniluchavez/ConvoDATAS/EncodingResults"
OUT_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/6_figures"
REGION = "hippocampus"

ALL_PATIENTS = [
    "PTYEU_task###", "PTYEV_task###", "PTYEY_task###", "PTYEZ_task###",
    "PTYFA_task###",  "PTYFC_task###", "PTYFF_task###", "PTYFG_task###",
    "PTYFI_task###",  "PTYFK_task###", "PTYFM_task###", "PTYFP_task###",
    "PTYFR_task###",  "PTYFS_task###", "PTYFU_task###",
]

RED = "#4CAF50"       # semantic (green)
GREEN = "#E8730A"     # syntax (orange)
# podcast-figure palette, used by the combined conversation figure
SEM_BLUE = "#668CD8"
SYN_RED = "#CC3300"
OVERLAP_PURPLE = "#995F6C"
LIGHT_GRAY = "#CBCBCB" # semantic non-sig bg
MED_GRAY = "#939598"   # syntax non-sig bg


def load_is_sig(condition, embedding_type, layer):
    """Concatenate is_sig across all patients, in a fixed patient order."""
    all_sig = []
    for pid in ALL_PATIENTS:
        pkl_path = os.path.join(RESULTS_ROOT, pid, f"{REGION}_{condition}_{embedding_type}_layer{layer}",
                                 "encoding_permutation_results.pkl")
        if not os.path.exists(pkl_path):
            continue
        with open(pkl_path, "rb") as f:
            d = pickle.load(f)
        all_sig.append(d["is_sig"])
    return np.concatenate(all_sig) if all_sig else np.array([], dtype=bool)


def add_hatch_lines(ax, patch, spacing=0.14, lw=1.1, color="white"):
    """
    Draws real clipped diagonal line strokes over `patch` instead of using
    matplotlib's hatch= mechanism (which the SVG backend renders as a
    <pattern> fill - Illustrator's SVG importer handles those unreliably,
    often dropping the hatch entirely). A plain stroked <path> clipped with
    an SVG <clipPath> is standard and opens correctly in Illustrator.
    """
    patch.set_clip_on(True)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    xspan, yspan = xlim[1] - xlim[0], ylim[1] - ylim[0]
    pad = xspan + yspan
    x0, x1 = xlim[0] - pad, xlim[1] + pad
    n = int((2 * pad) / spacing) + 1
    lines = []
    for i in range(-n, n):
        offset = i * spacing
        xs = np.array([x0, x1])
        ys = xs + offset
        line, = ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="butt",
                         zorder=patch.get_zorder() + 0.1)
        line.set_clip_path(patch)
        lines.append(line)
    return lines


def draw_pie(ax, n_sig, n_total, color, bg_color, title, hatch=None):
    pct = 100 * n_sig / n_total if n_total else 0
    wedgeprops = {"edgecolor": "white", "linewidth": 1}
    wedges, _ = ax.pie([n_sig, n_total - n_sig], colors=[color, bg_color],
                        startangle=90, counterclock=False, wedgeprops=wedgeprops)
    if hatch:
        for w in wedges:
            add_hatch_lines(ax, w)
    # direct labels: pct on the colored wedge, (100-pct) on the background wedge
    for w, val in zip(wedges, [pct, 100 - pct]):
        ang = np.deg2rad((w.theta1 + w.theta2) / 2)
        # thin wedges: push label outward (more arc width) and shrink it
        r = 0.6 if val >= 20 else 0.72
        fs = 16 if val >= 10 else 12
        ax.text(r * np.cos(ang), r * np.sin(ang), f"{val:.0f}%",
                ha="center", va="center", fontsize=fs, fontweight="bold", color="white",
                zorder=10,
                path_effects=[pe.withStroke(linewidth=3, foreground=w.get_facecolor())])
    ax.set_title(f"{title}\nn = {n_sig}/{n_total}", fontsize=10, fontweight="bold")


def draw_venn(ax, sig_a, sig_b, title, hatch=None, colors=None, solid=False, overlap_color="#B08A8B", normalize_to=1.0):
    col_a, col_b = colors or (RED, GREEN)
    a_only = int(np.sum(sig_a & ~sig_b))
    b_only = int(np.sum(sig_b & ~sig_a))
    overlap = int(np.sum(sig_a & sig_b))
    n_total = len(sig_a)
    v = venn2(subsets=(a_only, b_only, overlap), set_labels=("semantic", "syntax"), ax=ax,
              subset_label_formatter=lambda x: f"{100 * x / n_total:.0f}%", normalize_to=normalize_to)
    a_side, a_mid = (1.0, 1.0) if solid else (0.55, 0.7)   # solid = opaque fills, as in the podcast figure
    for pid, color, alpha in (("10", col_a, a_side), ("01", col_b, a_side), ("11", overlap_color, a_mid)):
        patch = v.get_patch_by_id(pid)
        if patch:
            patch.set_color(color); patch.set_alpha(alpha)
            patch.set_edgecolor("none")  # per-region translucent strokes stack into muddy borders in PDF
            if hatch:
                add_hatch_lines(ax, patch)
    for lbl, c in zip(v.set_labels, (col_a, col_b)):
        if lbl:
            lbl.set_color(c); lbl.set_fontsize(12)
    for lbl in v.subset_labels:
        if lbl:
            lbl.set_fontsize(14); lbl.set_zorder(10)
    ax.set_title(f"{title}\nn={n_total} neurons | overlap={100 * overlap / n_total:.0f}%", fontsize=10, fontweight="bold")


def make_figure(condition, condition_label):
    fig, axes = plt.subplots(2, 4, figsize=(13, 7))
    gs = axes[0, 0].get_gridspec()
    for ax in axes[1, :]:
        ax.remove()
    ax_venn_l0 = fig.add_subplot(gs[1, 0:2])
    ax_venn_l36 = fig.add_subplot(gs[1, 2:4])

    layer_data = {}
    for layer in (0, 36):
        sig_sem = load_is_sig(condition, "semantic", layer)
        sig_syn = load_is_sig(condition, "syntax", layer)
        layer_data[layer] = (sig_sem, sig_syn)

    # Panel A/B: pies (layer0 in cols 0-1, layer36 in cols 2-3)
    for col_offset, layer in ((0, 0), (2, 36)):
        sig_sem, sig_syn = layer_data[layer]
        draw_pie(axes[0, col_offset], int(sig_sem.sum()), len(sig_sem), RED, LIGHT_GRAY,
                  "semantic encoding")
        draw_pie(axes[0, col_offset + 1], int(sig_syn.sum()), len(sig_syn), GREEN, MED_GRAY,
                  "syntactic encoding")

    fig.text(0.27, 0.92, "layer 0", ha="center", fontsize=13, fontweight="bold")
    fig.text(0.73, 0.92, "layer 36", ha="center", fontsize=13, fontweight="bold")

    draw_venn(ax_venn_l0, *layer_data[0], "layer 0")
    draw_venn(ax_venn_l36, *layer_data[36], "layer 36")

    fig.suptitle(f"Ridge encoding: {condition_label} ({REGION}, all 15 patients pooled)",
                 fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.90])

    out_path = os.path.join(OUT_DIR, f"convo_encoding_{condition}.png")
    fig.savefig(out_path, dpi=200)
    out_pdf = os.path.join(OUT_DIR, f"convo_encoding_{condition}.pdf")
    fig.savefig(out_pdf)
    out_svg = os.path.join(OUT_DIR, f"convo_encoding_{condition}.svg")
    fig.savefig(out_svg)
    plt.close(fig)
    print(f"Saved: {out_path}, {out_pdf}, {out_svg}")


def make_combined_figure():
    """
    Both conditions in one figure: speaking (solid fill) on top, listening
    (diagonal hatch) below, same layer0/layer36 x semantic/syntax columns.
    Hatch (not a second color pair) distinguishes condition because a true
    4-way palette (2 reds + 2 greens) fails the CVD-safety check under
    --pairs all (dark green ends up too close to dark red for deuteranopia
    once you double up within each hue family) - see script docstring.
    """
    fig = plt.figure(figsize=(13, 17))
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1.7, 1, 1.7], hspace=0.35, wspace=0.4)

    data = {}
    for condition in ("self", "other"):
        for layer in (0, 36):
            sig_sem = load_is_sig(condition, "semantic", layer)
            sig_syn = load_is_sig(condition, "syntax", layer)
            data[(condition, layer)] = (sig_sem, sig_syn)

    row_specs = [
        ("self", "SPEAKING", "//"),
        ("other", "LISTENING", None),
    ]

    venn_items = []
    for block, (condition, cond_label, hatch) in enumerate(row_specs):
        pie_row = block * 2
        venn_row = block * 2 + 1

        fig.text(0.02, [0.74, 0.29][block], cond_label, rotation=90, va="center",
                  fontsize=13, fontweight="bold")

        for col_offset, layer in ((0, 0), (2, 36)):
            sig_sem, sig_syn = data[(condition, layer)]
            ax_sem = fig.add_subplot(gs[pie_row, col_offset])
            ax_syn = fig.add_subplot(gs[pie_row, col_offset + 1])
            draw_pie(ax_sem, int(sig_sem.sum()), len(sig_sem), SEM_BLUE, LIGHT_GRAY,
                      f"semantic (L{layer})", hatch=hatch)
            draw_pie(ax_syn, int(sig_syn.sum()), len(sig_syn), SYN_RED, MED_GRAY,
                      f"syntactic (L{layer})", hatch=hatch)

        ax_venn_l0 = fig.add_subplot(gs[venn_row, 0:2])
        ax_venn_l36 = fig.add_subplot(gs[venn_row, 2:4])
        vkw = dict(hatch=hatch, colors=(SEM_BLUE, SYN_RED), solid=True, overlap_color=OVERLAP_PURPLE)
        draw_venn(ax_venn_l0, *data[(condition, 0)], "layer 0", **vkw)
        draw_venn(ax_venn_l36, *data[(condition, 36)], "layer 36", **vkw)
        venn_items += [(ax_venn_l0, int((data[(condition, 0)][0] | data[(condition, 0)][1]).sum())),
                       (ax_venn_l36, int((data[(condition, 36)][0] | data[(condition, 36)][1]).sum()))]

    from venn_scale import rescale_venns
    rescale_venns(venn_items)

    # legend: hue = embedding type, fill = condition
    legend_elems = [
        plt.matplotlib.patches.Patch(facecolor=SEM_BLUE, edgecolor="k", label="semantic"),
        plt.matplotlib.patches.Patch(facecolor=SYN_RED, edgecolor="k", label="syntax"),
        plt.matplotlib.patches.Patch(facecolor="white", edgecolor="k", hatch="//", label="speaking (hatched)"),
        plt.matplotlib.patches.Patch(facecolor="white", edgecolor="k", label="listening (solid)"),
    ]
    fig.legend(handles=legend_elems, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 0.965),
               frameon=False, fontsize=10)

    fig.suptitle(f"Ridge encoding: speaking vs listening ({REGION}, all 15 patients pooled)",
                 fontsize=15, fontweight="bold", y=0.995)

    out_path = os.path.join(OUT_DIR, "convo_encoding_combined_venn_to_scale.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    out_pdf = os.path.join(OUT_DIR, "convo_encoding_combined_venn_to_scale.pdf")
    fig.savefig(out_pdf, bbox_inches="tight")
    out_svg = os.path.join(OUT_DIR, "convo_encoding_combined_venn_to_scale.svg")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}, {out_pdf}, {out_svg}")


if __name__ == "__main__":
    make_combined_figure()
