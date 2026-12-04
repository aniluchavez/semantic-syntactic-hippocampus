"""
Encoding-based PAIRS analysis for Jabberwocky, matching the podcast version:
tests whether hippocampal neurons form separate semantic-encoding and
syntax-encoding categories, or a continuum of joint tuning, using the
Jabberwocky stimulus as a control (real syntax, no real semantics).

Since Jabberwocky is a 7-patient pooled design (unlike podcast's single
498-neuron session), neurons from all 7 patients are horizontally pooled
(matching run_jabberwocky_rsa.py's build_pooled_matrix, aligned via
src_word_row intersection -> 267 pooled neurons, ~1877-1892 shared words
depending on layer/embedding type intersection). A single joint OLS model
(z-scored semantic + syntax PCs, main-effects only - no interaction term,
since per-patient/pooled neuron counts here are small relative to podcast)
is fit once across the pooled population, and each neuron's
(||beta_semantic||, ||beta_syntax||) tuning vector is used for PAIRS, same
construction as pairs_analysis.py's podcast version.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u pairs/pairs_jabberwocky_analysis.py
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

# editable text in Illustrator: TrueType/CID embedding (not Type 3 outlines), Helvetica-metric font,
# and math text in the same font so it stays editable too
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans",
    "mathtext.it": "Nimbus Sans:italic", "mathtext.bf": "Nimbus Sans:bold",
})

import ridge_encoding_core as rec
from run_jabberwocky_rsa import build_pooled_matrix, PATIENTS
from pairs_analysis import pairs_test, FIG_DIR

OUT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/Jabberwocky/RSAResults"
NPC_INT = 3


def fit_pooled_joint_model(layer):
    sem_X, Y_sem, n_sem = build_pooled_matrix("semantic", layer)
    syn_X, Y_syn, n_syn = build_pooled_matrix("syntax", layer)
    assert n_sem == n_syn, f"pooled word count mismatch: {n_sem} vs {n_syn}"
    assert np.allclose(Y_sem, Y_syn), "pooled neuron matrices differ between semantic/syntax calls"
    Y = Y_sem
    n_words, n_neurons = Y.shape
    print(f"  pooled: {n_words} words x {n_neurons} neurons")

    sem_pc, sem_expl = rec._pc_scores(sem_X, NPC_INT)
    syn_pc, syn_expl = rec._pc_scores(syn_X, NPC_INT)
    sem_pc = rec.zscore(sem_pc)
    syn_pc = rec.zscore(syn_pc)
    print(f"  {NPC_INT} semantic PCs explain {sem_expl:.2f}%, {NPC_INT} syntax PCs explain {syn_expl:.2f}%")

    ones = np.ones((n_words, 1))
    X = np.concatenate([ones, sem_pc, syn_pc], axis=1)
    Beta = rec._ols_fit(X, Y)
    return Beta, n_neurons, n_words


def main():
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2))
    for ax, layer, letter in zip(axes, (0, 36), ("A", "B")):
        print(f"\n=== Jabberwocky layer {layer}: pooled joint model + PAIRS ===")
        Beta, n_neurons, n_words = fit_pooled_joint_model(layer)

        sem_loading = np.linalg.norm(Beta[1:1 + NPC_INT], axis=0)
        syn_loading = np.linalg.norm(Beta[1 + NPC_INT:1 + 2 * NPC_INT], axis=0)
        features = np.stack([sem_loading, syn_loading], axis=1)

        k = min(24, n_neurons - 1)
        res = pairs_test(features, k=k)

        with open(os.path.join(OUT_ROOT, f"pairs_jabberwocky_layer{layer}.pkl"), "wb") as f:
            pickle.dump({"angles": res["angles"], "pairs_stat": res["pairs_stat"],
                         "pval": res["pval"], "k": k, "n_neurons": n_neurons, "n_words": n_words}, f)

        bins = np.linspace(0, 90, min(25, n_neurons // 4))
        ax.hist(np.degrees(res["angles"]), bins=bins, color="#2A9D8F", alpha=0.8, density=True,
                label="observed neurons", zorder=2)
        rng = np.random.default_rng(40 + layer)
        null_example = rng.uniform(0, np.pi / 2, size=len(res["angles"]))
        ax.hist(np.degrees(null_example), bins=bins, color="#C9C9C9", alpha=0.55, density=True,
                label="uniform null (no clustering)", zorder=1)
        ax.axvline(45, color="black", linestyle="--", linewidth=1.2, alpha=0.7, zorder=3)
        ax.text(0, -0.09, "semantic\nonly", transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=9, color="#3FA79B", fontweight="bold")
        ax.text(90, -0.09, "syntax\nonly", transform=ax.get_xaxis_transform(),
                ha="right", va="top", fontsize=9, color="#7B5FC4", fontweight="bold")
        ax.text(45, -0.09, "balanced /\nmixed", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color="black")
        ax.set_xlabel("neuron tuning angle (degrees)", labelpad=28)
        ax.set_ylabel("density" if letter == "A" else "")
        ax.set_xlim(0, 90)
        ax.text(-0.08, 1.08, letter, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top")
        pv = "< 0.0001" if res["pval"] < 0.0001 else f"= {res['pval']:.4f}"
        ax.set_title(f"Jabberwocky layer {layer} (pooled, n={n_neurons} neurons)\n"
                     f"PAIRS = {res['pairs_stat']:.3f}   p {pv}   (k={k})", fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Jabberwocky control: are semantic/syntax neuron categories separable?\n"
                 f"(pooled across {len(PATIENTS)} patients)", fontsize=13, y=1.08)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"pairs_summary_jabberwocky.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"\nSaved pairs_summary_jabberwocky.{{png,pdf,svg}} to {FIG_DIR}")


if __name__ == "__main__":
    main()
