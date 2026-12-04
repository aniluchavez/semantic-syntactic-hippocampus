"""
Python port of 1_ANALYSES_RSA/batch_01_RSA_scale_{semantics,syntactics}_{0,36}.m
(RSA decimation scaling: Spearman rho between GPT-embedding RDM and neural
RDM vs number of neurons pooled), applied to the PODCAST/narrative stimulus -
these .m scripts were never actually run (no output dirs existed on disk).

Real single-patient neural data (hpc_rates498.mat, 498 hippocampal neurons,
word-aligned to the podcast text) - structural info only is ever printed
here (shapes/counts), never actual rate values, same handling as all other
patient neural data in this project.

Method identical to run_jabberwocky_rsa.py (same helper functions): sample
~60000 unique word pairs, dGPT = cosine distance on GPT embeddings, dHIP =
cosine distance on a random N-neuron subset of firing rates, Spearman
rho(dGPT, dHIP) averaged over repeats per N, plus a word-order-shuffled null.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u rsa/run_podcast_rsa.py
"""
import os
import pickle
import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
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

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
RATES_PATH = os.path.join(PROJECT_ROOT, "hpc_rates498.mat")
CSV_DIR = os.path.join(PROJECT_ROOT, "npy_csv")

OUT_ROOT = os.path.join(PROJECT_ROOT, "PodcastRSAResults")
FIG_DIR = os.path.join(PROJECT_ROOT, "6_figures")

EMB_LAYER_COMBOS = [("semantic", 0), ("syntax", 0), ("semantic", 36), ("syntax", 36)]
EMB_FILES = {
    ("semantic", 0): "word_semantic_layer0.csv", ("syntax", 0): "word_syntax_layer0.csv",
    ("semantic", 36): "word_semantic.csv", ("syntax", 36): "word_syntax.csv",
}

RSA_PAIR_SAMPLES = 60000
RSA_N_REPEATS = 200
N_SHUFFLE = 50
NEURON_SIZES = [5, 10, 20, 40, 80, 160, 320, 528]
SEED = 1
N_SPLIT_REPEATS = 30

PINK = "#D6336C"
PURPLE = "#6741D9"


def load_rates():
    with h5py.File(RATES_PATH, "r") as f:
        rates = f["rates"][:].T  # MATLAB [words x neurons] -> h5py reads transposed
    return rates.astype(np.float64)


def cosine_distance_pairs(A, pi, pj):
    Ai, Aj = A[pi], A[pj]
    num = np.sum(Ai * Aj, axis=1)
    den = np.linalg.norm(Ai, axis=1) * np.linalg.norm(Aj, axis=1) + 1e-12
    return 1 - num / den


def sample_pairs(n, m, rng):
    seen = set()
    pi = np.empty(m, dtype=int); pj = np.empty(m, dtype=int)
    k = 0
    while k < m:
        i = int(rng.integers(0, n - 1))
        j = int(rng.integers(i + 1, n))
        key = (i, j)
        if key not in seen:
            seen.add(key)
            pi[k] = i; pj[k] = j
            k += 1
    return pi, pj


def load_aligned(embedding_type, layer, rates):
    X = pd.read_csv(os.path.join(CSV_DIR, EMB_FILES[(embedding_type, layer)])).values.astype(np.float64)
    n = min(len(X), rates.shape[0])
    X, Y = X[:n], rates[:n]
    good = ~np.any(np.isnan(X), axis=1) & ~np.any(np.isnan(Y), axis=1)
    n_dropped = int((~good).sum())
    return X[good], Y[good], n_dropped


def split_half_reliability(X, rng, n_repeats=N_SPLIT_REPEATS):
    n, d = X.shape
    m = min(RSA_PAIR_SAMPLES, n * (n - 1) // 2)
    pi, pj = sample_pairs(n, m, rng)
    rs = np.empty(n_repeats)
    dims = np.arange(d)
    for r in range(n_repeats):
        rng.shuffle(dims)
        half_a, half_b = dims[: d // 2], dims[d // 2:]
        da = cosine_distance_pairs(X[:, half_a], pi, pj)
        db = cosine_distance_pairs(X[:, half_b], pi, pj)
        rs[r] = spearmanr(da, db).correlation
    r_half = float(np.mean(rs))
    return 2 * r_half / (1 + r_half)


def run_rsa(X, Y, rng):
    n_words, n_neurons_total = Y.shape
    max_pairs = n_words * (n_words - 1) // 2
    m = min(RSA_PAIR_SAMPLES, max_pairs)
    pair_i, pair_j = sample_pairs(n_words, m, rng)
    dGPT = cosine_distance_pairs(X, pair_i, pair_j)

    sizes = sorted(set(min(s, n_neurons_total) for s in NEURON_SIZES if s >= 1))
    out = {"sizes": sizes, "rho_mean": [], "rho_lo": [], "rho_hi": [],
           "shuf_mean": [], "shuf_lo": [], "shuf_hi": [], "n_words": n_words, "n_pairs": m}

    for N in sizes:
        rhos = np.empty(RSA_N_REPEATS)
        for r in range(RSA_N_REPEATS):
            idxN = rng.choice(n_neurons_total, N, replace=False)
            dHIP = cosine_distance_pairs(Y[:, idxN], pair_i, pair_j)
            rhos[r] = spearmanr(dGPT, dHIP).correlation
        out["rho_mean"].append(float(np.nanmean(rhos)))
        lo, hi = np.nanpercentile(rhos, [2.5, 97.5])
        out["rho_lo"].append(float(lo)); out["rho_hi"].append(float(hi))

        shs = np.empty(N_SHUFFLE)
        for s in range(N_SHUFFLE):
            idxN = rng.choice(n_neurons_total, N, replace=False)
            perm = rng.permutation(n_words)
            dHIP_sh = cosine_distance_pairs(Y[perm][:, idxN], pair_i, pair_j)
            shs[s] = spearmanr(dGPT, dHIP_sh).correlation
        out["shuf_mean"].append(float(np.nanmean(shs)))
        lo, hi = np.nanpercentile(shs, [2.5, 97.5])
        out["shuf_lo"].append(float(lo)); out["shuf_hi"].append(float(hi))

        print(f"  N={N}: rho={out['rho_mean'][-1]:.4f} (95% CI [{out['rho_lo'][-1]:.4f}, {out['rho_hi'][-1]:.4f}])"
              f"  shuffle={out['shuf_mean'][-1]:.4f}")
    return out


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rates = load_rates()
    print(f"rates shape (words x neurons): {rates.shape}")

    results = {}
    reliabilities = {}
    for embedding_type, layer in EMB_LAYER_COMBOS:
        print(f"\n{'='*60}\n  {embedding_type} layer {layer}")
        X, Y, n_dropped = load_aligned(embedding_type, layer, rates)
        print(f"  aligned: {X.shape[0]} words x {Y.shape[1]} neurons ({n_dropped} words dropped for NaN)")
        res = run_rsa(X, Y, rng)
        results[(embedding_type, layer)] = res
        with open(os.path.join(OUT_ROOT, f"rsa_{embedding_type}_layer{layer}.pkl"), "wb") as f:
            pickle.dump(res, f)

        r_half_reliability = split_half_reliability(X, rng)
        reliabilities[(embedding_type, layer)] = r_half_reliability
        print(f"  GPT RDM split-half reliability: {r_half_reliability:.4f}")

    with open(os.path.join(OUT_ROOT, "gpt_rdm_reliabilities.pkl"), "wb") as f:
        pickle.dump(reliabilities, f)
    plot_combined(results)


def plot_combined(results):
    # combined raw figure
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
    ax.set_ylabel(r"Spearman $\rho$ (GPT RDM vs HIP RDM)")
    ax.set_title(f"RSA decimation scaling - Podcast\n(hippocampus, n={n_words} words, single patient)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"podcast_rsa_scaling.{ext}"), **kw)
    plt.close(fig)
    print(f"\nSaved combined figure")


def load_results():
    """Reload the saved per-(embedding, layer) RSA pkls - for replotting without recomputing."""
    out = {}
    for embedding_type, layer in EMB_LAYER_COMBOS:
        with open(os.path.join(OUT_ROOT, f"rsa_{embedding_type}_layer{layer}.pkl"), "rb") as f:
            out[(embedding_type, layer)] = pickle.load(f)
    return out


if __name__ == "__main__":
    import sys
    if "--replot" in sys.argv:
        plot_combined(load_results())
    else:
        main()
