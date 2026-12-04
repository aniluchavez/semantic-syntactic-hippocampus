"""
Word-level MDS view of the podcast RSA decimation result for the compositional
lexical embedding (semantic, layer 36): GPT-2 geometry of a handful of podcast
nouns next to the hippocampal geometry of the same words with 100 vs 200 neurons.

  - each word type is averaged over all its occurrences (layer-36 embeddings are
    contextual, so this gives one vector per word type and raises neural SNR)
  - GPT panel: classical MDS of the cosine-distance RDM of the averaged embeddings
  - neuron panels: classical MDS of the cosine-distance RDM of the averaged firing-rate
    vectors over a random N-neuron subset (same metric as run_podcast_rsa.py),
    Procrustes-aligned (rotation/reflection + uniform scale) onto the GPT layout
  - plotted subset for each N = the draw with the median rho among N_REPEATS draws
    (a typical subset - the neuron draw is never picked for looks)
  - every layout rescaled to the same RMS radius (shape comparison, not scale)
  - lines: all word pairs; darker/thicker = more similar *in that panel's own space*

Panel text: Spearman rho(GPT RDM, neural RDM) over these words, mean [2.5, 97.5 pct]
across N_REPEATS random neuron subsets.

Usage:
    # final figure for the WORDS list below
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_podcast_mds_decimation.py
    # contact sheet of 8 random 10-noun sets to choose from (set number = seed)
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_podcast_mds_decimation.py --gallery 8
    # final figure for gallery set #3
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_podcast_mds_decimation.py --set 3
"""
import os
import sys
import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.linalg import orthogonal_procrustes
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
RATES_PATH = os.path.join(PROJECT_ROOT, "hpc_rates498.mat")
CSV_DIR = os.path.join(PROJECT_ROOT, "npy_csv")
FIG_DIR = os.path.join(PROJECT_ROOT, "6_figures")

WORDS = ["dad", "father", "brother", "friends", "team", "room",
         "house", "school", "car", "eye", "hand", "night"]
N_SIZES = (100, 200)
N_REPEATS = 500
SEED = 1
SET_SIZE = 10          # words per gallery set
MIN_OCCURRENCES = 3    # gallery pool: nouns heard at least this often

GPT_COLOR = "#668CD8"      # LLM = blue
NEURON_COLOR = "#B0338F"   # neural = magenta-purple
EDGE_COLOR = "#374151"
INK, MUTED = "#1F2937", "#6B7280"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"


def load_all():
    with h5py.File(RATES_PATH, "r") as f:
        rates = f["rates"][:].T.astype(np.float64)          # words x neurons
    X = pd.read_csv(os.path.join(CSV_DIR, "word_semantic.csv")).values.astype(np.float64)
    meta = pd.read_csv(os.path.join(CSV_DIR, "word_meta.csv"))
    n = min(len(X), rates.shape[0], len(meta))
    X, Y, meta = X[:n], rates[:n], meta.iloc[:n].reset_index(drop=True)
    clean = meta["Word"].astype(str).str.lower().str.replace(r"[^\w']", "", regex=True).values
    good = (~np.any(np.isnan(X), axis=1) & ~np.any(np.isnan(Y), axis=1)
            & (np.linalg.norm(X, axis=1) > 0))
    return X, Y, meta["pos"].values, clean, good


def noun_pool(pos, clean, good):
    s = pd.Series(clean[good & (pos == "NOUN")])
    s = s[s.str.len() > 2]
    vc = s.value_counts()
    return sorted(vc[vc >= MIN_OCCURRENCES].index)


def word_vectors(words, X, Y, clean, good):
    Xw, Yw, counts = [], [], []
    for w in words:
        m = good & (clean == w)
        if not m.any():
            raise ValueError(f"'{w}' not found in podcast")
        Xn = X[m] / np.linalg.norm(X[m], axis=1, keepdims=True)
        Xw.append(Xn.mean(0)); Yw.append(Y[m].mean(0)); counts.append(int(m.sum()))
    return np.array(Xw), np.array(Yw), counts


def cos_rdm(A):
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    D = 1 - A @ A.T
    np.fill_diagonal(D, 0)
    return np.clip(D, 0, None)


def upper(D):
    return D[np.triu_indices_from(D, k=1)]


def cmds(D, dim=2):
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    vals, vecs = np.linalg.eigh(B)
    idx = np.argsort(vals)[::-1][:dim]
    return vecs[:, idx] * np.sqrt(np.maximum(vals[idx], 0))


def align(Z, ref):
    Zc = Z - Z.mean(0)
    R, _ = orthogonal_procrustes(Zc, ref)
    Zr = Zc @ R
    return Zr * (np.sum(Zr * ref) / np.sum(Zr * Zr))


def unit_rms(Z):
    """Rescale a centered layout to RMS radius 1 (Procrustes shrinks poor matches)."""
    return Z / np.sqrt(np.mean(np.sum(Z ** 2, axis=1)))


def compute(Xw, Yw, rng):
    D_gpt = cos_rdm(Xw)
    ref = cmds(D_gpt); ref -= ref.mean(0); ref = unit_rms(ref)
    panels = []
    for N in N_SIZES:
        draws = []
        for _ in range(N_REPEATS):
            idx = rng.choice(Yw.shape[1], N, replace=False)
            D = cos_rdm(Yw[:, idx])
            draws.append((spearmanr(upper(D_gpt), upper(D)).correlation, D))
        rhos = np.array([d[0] for d in draws])
        _, D_med = draws[int(np.argsort(rhos)[len(rhos) // 2])]
        panels.append((N, rhos, D_med, unit_rms(align(cmds(D_med), ref))))
    return D_gpt, ref, panels


def draw_panel(ax, Z, D, words, color, node_size, font_size, lim, title, sub=None, title_size=13):
    # all pairs; similarity ranked within this panel -> opacity/width
    iu = np.triu_indices(len(D), k=1)
    sims = -D[iu]
    rank = (np.argsort(np.argsort(sims)) + 1) / len(sims)          # 0..1, 1 = most similar
    for (i, j), r in zip(zip(*iu), rank):
        ax.plot(*zip(Z[i], Z[j]), color=EDGE_COLOR, linewidth=0.5 + 1.9 * r ** 1.5,
                alpha=0.18 + 0.72 * r ** 1.5, zorder=1, solid_capstyle="round", clip_on=False)
    ax.scatter(Z[:, 0], Z[:, 1], s=node_size, color=color, edgecolor="white", linewidth=1.6, zorder=2, clip_on=False)
    for i, w in enumerate(words):
        ax.text(*Z[i], w, ha="center", va="center", fontsize=font_size, color="white",
                fontweight="bold", zorder=3, clip_on=False)
    ax.set_box_aspect(1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.patch.set_visible(False)   # no axes background / clip-box rectangles in the vector output
    ax.set_title(title, fontsize=title_size, fontweight="bold", color=INK, pad=20 if sub else 8)
    if sub:
        ax.text(0.5, 1.01, sub, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=title_size * 0.77, color=color)


def rho_text(rhos):
    lo, hi = np.percentile(rhos, [2.5, 97.5])
    return f"ρ = {rhos.mean():.2f} [{lo:.2f}, {hi:.2f}]"


def final_figure(words, data, rng, out_name):
    Xw, Yw, counts = word_vectors(words, *data)
    print("occurrences per word:", dict(zip(words, counts)))
    D_gpt, ref, panels = compute(Xw, Yw, rng)
    for N, rhos, _, _ in panels:
        print(f"N={N}: {rho_text(rhos)}")
    lim = np.abs(np.vstack([ref] + [p[3] for p in panels])).max() * 1.22

    # three equal panels in a row, identical node size for LLM and neural
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    fig.patch.set_visible(False)   # no figure-sized background rectangle in PDF/SVG
    draw_panel(axes[0], ref, D_gpt, words, GPT_COLOR, 560, 6.5, lim,
               "MDS (GPT-2 layer 36)", "compositional lexical")
    for ax, (N, rhos, D_med, Z) in zip(axes[1:], panels):
        draw_panel(ax, Z, D_med, words, NEURON_COLOR, 560, 6.5, lim,
                   f"MDS ({N} neurons)", rho_text(rhos))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.08, wspace=0.08)
    fig.text(0.5, 0.02, f"Podcast nouns, each averaged over its occurrences. Neuron panels: a typical random subset "
             f"(median ρ of {N_REPEATS}), aligned to GPT. Lines: all word pairs, darker = more similar in that space.",
             ha="center", fontsize=9, color=MUTED)
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"{out_name}.{ext}"), bbox_inches="tight", **kw, transparent=True)
    plt.close(fig)
    print(f"Saved {out_name}.{{png,pdf,svg}}")


def gallery_set(k, pool):
    return sorted(np.random.default_rng(100 + k).choice(pool, SET_SIZE, replace=False).tolist())


def gallery(n_sets, data):
    X, Y, pos, clean, good = data
    pool = noun_pool(pos, clean, good)
    print(f"noun pool: {len(pool)} nouns heard >= {MIN_OCCURRENCES} times")
    fig, axes = plt.subplots(n_sets, 3, figsize=(10.5, 3.6 * n_sets))
    fig.patch.set_visible(False)   # no figure-sized background rectangle in PDF/SVG
    for k in range(1, n_sets + 1):
        words = gallery_set(k, pool)
        Xw, Yw, _ = word_vectors(words, X, Y, clean, good)
        D_gpt, ref, panels = compute(Xw, Yw, np.random.default_rng(SEED))
        lim = np.abs(np.vstack([ref] + [p[3] for p in panels])).max() * 1.25
        row = axes[k - 1]
        draw_panel(row[0], ref, D_gpt, words, GPT_COLOR, 420, 5.5, lim, f"set {k}: GPT-2 L36", title_size=10)
        for ax, (N, rhos, D_med, Z) in zip(row[1:], panels):
            draw_panel(ax, Z, D_med, words, NEURON_COLOR, 420, 5.5, lim, f"{N} neurons", rho_text(rhos), title_size=10)
        print(f"set {k}: {', '.join(words)} | " + " | ".join(f"N={N} {rho_text(r)}" for N, r, _, _ in panels))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "podcast_mds_gallery.png"), dpi=130, bbox_inches="tight", transparent=True)
    fig.savefig(os.path.join(FIG_DIR, "podcast_mds_gallery.pdf"), bbox_inches="tight", transparent=True)
    plt.close(fig)
    print("Saved podcast_mds_gallery.{png,pdf}")


if __name__ == "__main__":
    data_full = load_all()
    X, Y, pos, clean, good = data_full
    args = sys.argv[1:]
    if "--gallery" in args:
        gallery(int(args[args.index("--gallery") + 1]), data_full)
    elif "--set" in args:
        k = int(args[args.index("--set") + 1])
        words = gallery_set(k, noun_pool(pos, clean, good))
        final_figure(words, (X, Y, clean, good), np.random.default_rng(SEED), f"podcast_mds_decimation_sem36_set{k}")
    else:
        final_figure(WORDS, (X, Y, clean, good), np.random.default_rng(SEED), "podcast_mds_decimation_sem36")
