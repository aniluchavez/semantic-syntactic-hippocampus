"""
MDS of the GPT-2 layer-36 embeddings for the Fig. 3B word set (gallery set 4), split into
compositional semantics (X36 - X̄36, word_semantic.csv) and compositional syntax
(X̄36, word_syntax.csv). Same word set, averaging and drawing style as
make_podcast_mds_decimation.py; syntax panel Procrustes-aligned to the semantics panel.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_gpt_sem_syn_mds.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import make_podcast_mds_decimation as M   # also applies the editable-font rcParams

SET = 4
SEM_COLOR = "#668CD8"   # semantic blue
SYN_COLOR = "#CC3300"   # syntactic red


def word_type_vectors(words, X, clean, good):
    out = []
    for w in words:
        m = good & (clean == w)
        Xn = X[m] / np.linalg.norm(X[m], axis=1, keepdims=True)
        out.append(Xn.mean(0))
    return np.array(out)


def main():
    _, Y, pos, clean, good = M.load_all()
    words = M.gallery_set(SET, M.noun_pool(pos, clean, good))
    n = len(clean)
    sem = pd.read_csv(os.path.join(M.CSV_DIR, "word_semantic.csv")).values[:n].astype(np.float64)
    syn = pd.read_csv(os.path.join(M.CSV_DIR, "word_syntax.csv")).values[:n].astype(np.float64)
    good = good & (np.linalg.norm(syn, axis=1) > 0) & ~np.any(np.isnan(syn), axis=1)

    D_sem = M.cos_rdm(word_type_vectors(words, sem, clean, good))
    D_syn = M.cos_rdm(word_type_vectors(words, syn, clean, good))
    Z_sem = M.unit_rms(M.cmds(D_sem) - M.cmds(D_sem).mean(0))
    Z_syn = M.unit_rms(M.align(M.cmds(D_syn), Z_sem))
    rho = spearmanr(M.upper(D_sem), M.upper(D_syn)).correlation
    print("words:", ", ".join(words))
    print(f"rho(semantic RDM, syntactic RDM) = {rho:.3f}")

    lim = np.abs(np.vstack([Z_sem, Z_syn])).max() * 1.22
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6))
    fig.patch.set_visible(False)   # no figure-sized background rectangle in PDF/SVG
    M.draw_panel(axes[0], Z_sem, D_sem, words, SEM_COLOR, 560, 6.5, lim,
                 "MDS (GPT-2 layer 36)", "compositional semantic")
    M.draw_panel(axes[1], Z_syn, D_syn, words, SYN_COLOR, 560, 6.5, lim,
                 "MDS (GPT-2 layer 36)", "compositional syntactic")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.08, wspace=0.08)
    fig.text(0.5, 0.02, "Same words as Fig. 3B, each averaged over its occurrences. Syntax panel aligned to "
             "semantics panel. Lines: all word pairs, darker = more similar in that space.",
             ha="center", fontsize=9, color=M.MUTED)
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(M.FIG_DIR, f"gpt_mds_sem_vs_syn_layer36_set{SET}.{ext}"), bbox_inches="tight", **kw, transparent=True)
    print(f"Saved gpt_mds_sem_vs_syn_layer36_set{SET}.{{png,pdf,svg}}")


if __name__ == "__main__":
    main()
