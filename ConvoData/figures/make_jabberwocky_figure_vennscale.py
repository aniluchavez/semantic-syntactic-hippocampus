"""
Same style as make_encoding_figure.py (pies + Venn diagrams, layer0 vs layer36,
semantic vs syntax), applied to the Jabberwocky results (7 patients, hippocampus,
listening condition only - no self/other split for this stimulus).

Colors: pink/purple, validated with the dataviz skill's CVD checker
(scripts/validate_palette.js "#D6336C,#6741D9" --mode light -> ALL CHECKS PASS,
protan ΔE 18.6, no contrast warning):
  semantic = #D6336C (pink), syntax = #6741D9 (purple)

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_jabberwocky_figure.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
SUFFIX = "_yfxfix"   # results/figures from the PTYFX clock-fixed Jabberwocky windows ("" = pre-fix)
import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_encoding_figure import draw_pie, draw_venn

RESULTS_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/Jabberwocky/EncodingResults" + SUFFIX
OUT_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/6_figures"
REGION = "hippocampus"

PATIENTS = ["PTYFC_task###", "PTYFD_task###", "PTYFF_task###", "PTYFG_task###",
            "PTYFI_task###", "PTYFK_task###", "PTYFP_task###", "PTYFX_task###"]

PINK = "#D6336C"    # semantic
PURPLE = "#6741D9"  # syntax
LIGHT_GRAY = "#CBCBCB"
MED_GRAY = "#939598"


def load_is_sig(embedding_type, layer):
    all_sig = []
    for pid in PATIENTS:
        pkl_path = os.path.join(RESULTS_ROOT, pid, f"{REGION}_listen_{embedding_type}_layer{layer}",
                                 "encoding_permutation_results.pkl")
        if not os.path.exists(pkl_path):
            continue
        with open(pkl_path, "rb") as f:
            d = pickle.load(f)
        all_sig.append(d["is_sig"])
    return np.concatenate(all_sig) if all_sig else np.array([], dtype=bool)


def make_figure():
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
        draw_pie(axes[0, col_offset], int(sig_sem.sum()), len(sig_sem), PINK, LIGHT_GRAY,
                  "semantic encoding")
        draw_pie(axes[0, col_offset + 1], int(sig_syn.sum()), len(sig_syn), PURPLE, MED_GRAY,
                  "syntactic encoding")

    fig.text(0.27, 0.92, "layer 0", ha="center", fontsize=13, fontweight="bold")
    fig.text(0.73, 0.92, "layer 36", ha="center", fontsize=13, fontweight="bold")

    draw_venn(ax_venn_l0, *layer_data[0], "layer 0", colors=(PINK, PURPLE))
    draw_venn(ax_venn_l36, *layer_data[36], "layer 36", colors=(PINK, PURPLE))
    from venn_scale import rescale_venns
    rescale_venns([(ax_venn_l0, int((layer_data[0][0] | layer_data[0][1]).sum())),
                   (ax_venn_l36, int((layer_data[36][0] | layer_data[36][1]).sum()))])

    fig.suptitle(f"Ridge encoding: Jabberwocky listening ({REGION}, all {len(PATIENTS)} patients pooled)",
                 fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.90])

    out_path = os.path.join(OUT_DIR, f"jabberwocky_encoding_venn_to_scale{SUFFIX}.png")
    fig.savefig(out_path, dpi=200)
    out_pdf = os.path.join(OUT_DIR, f"jabberwocky_encoding_venn_to_scale{SUFFIX}.pdf")
    fig.savefig(out_pdf)
    out_svg = os.path.join(OUT_DIR, f"jabberwocky_encoding_venn_to_scale{SUFFIX}.svg")
    fig.savefig(out_svg)
    plt.close(fig)
    print(f"Saved: {out_path}, {out_pdf}, {out_svg}")


if __name__ == "__main__":
    make_figure()
