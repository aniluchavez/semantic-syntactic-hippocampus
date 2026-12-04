"""
Single-embedding-type ridge encoding test for the podcast stimulus (single
patient, 498 hippocampal neurons, hpc_rates498.mat), matching the
ConvoData/Jabberwocky ridge_encoding_core.run_ridge_encoding pipeline:
per-neuron ridge regression (100 PCs) with 5-fold CV + permutation testing,
answering "does semantic content alone significantly encode this neuron's
firing" / "does syntax content alone" - at layer 0 (lexical) and layer 36
(compositional). 4 runs total (2 embedding types x 2 layers).

Uses the corrected, regenerated podcast embeddings (npy_csv/, 7346 rows,
"cat's" alignment fix applied - see prior session work) and hpc_rates498.mat.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u encoding/run_podcast_ridge_encoding.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import time
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ridge_encoding_core as rec

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
RATES_PATH = os.path.join(PROJECT_ROOT, "hpc_rates498.mat")
CSV_DIR = os.path.join(PROJECT_ROOT, "npy_csv")
OUT_ROOT = os.path.join(PROJECT_ROOT, "PodcastEncodingResults")
SUMMARY_PATH = os.path.join(OUT_ROOT, "summary.csv")

EMB_LAYER_COMBOS = [("semantic", 0), ("syntax", 0), ("semantic", 36), ("syntax", 36)]
EMB_FILES = {
    ("semantic", 0): "word_semantic_layer0.csv", ("syntax", 0): "word_syntax_layer0.csv",
    ("semantic", 36): "word_semantic.csv", ("syntax", 36): "word_syntax.csv",
}

Kfold = 5
nPC = 100
lambda_grid = np.logspace(-3, 5, 15)
n_perm = 500
alpha = 0.05
seed = 1

RED = "#B2182B"
GREEN = "#7FBF7B"
EMB_COLOR = {"semantic": RED, "syntax": GREEN}


def load_rates():
    with h5py.File(RATES_PATH, "r") as f:
        rates = f["rates"][:].T  # MATLAB [words x neurons] -> h5py reads transposed
    return rates.astype(np.float64)


def load_aligned(embedding_type, layer, rates):
    X = pd.read_csv(os.path.join(CSV_DIR, EMB_FILES[(embedding_type, layer)])).values.astype(np.float64)
    n = min(len(X), rates.shape[0])
    X, Y = X[:n], rates[:n]
    good = ~np.any(np.isnan(X), axis=1) & ~np.any(np.isnan(Y), axis=1)
    return X[good], Y[good]


def append_summary(row):
    os.makedirs(OUT_ROOT, exist_ok=True)
    df = pd.DataFrame([row])
    header = not os.path.exists(SUMMARY_PATH)
    df.to_csv(SUMMARY_PATH, mode="a", header=header, index=False)


def run_one(embedding_type, layer, rates, overwrite=False):
    outdir = os.path.join(OUT_ROOT, f"hippocampus_{embedding_type}_layer{layer}")
    pkl_path = os.path.join(outdir, "encoding_permutation_results.pkl")
    if os.path.exists(pkl_path) and not overwrite:
        print(f"[SKIP] podcast {embedding_type} L{layer} (already done)")
        return

    X, Y = load_aligned(embedding_type, layer, rates)
    n_words, n_neurons = X.shape[0], Y.shape[1]
    print(f"  aligned: {n_words} words x {n_neurons} neurons")

    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    results = rec.run_ridge_encoding(X, Y, Kfold=Kfold, nPC=nPC, lambda_grid=lambda_grid,
                                      n_perm=n_perm, alpha=alpha, seed=seed, verbose=True)
    dt = time.time() - t0
    nSig = results["nSig"]

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.hist(results["pval"], bins=np.arange(0, 1.025, 0.025), color=EMB_COLOR[embedding_type])
    ax.axvline(alpha, color="k", linestyle="--", linewidth=1.5)
    ax.set_xlabel("permutation p-value"); ax.set_ylabel("# neurons")
    ax.set_title(f"{nSig}/{n_neurons} ({100*nSig/n_neurons:.1f}%) encode {embedding_type}\n"
                 f"podcast  hippocampus  L{layer}  (p < {alpha})")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "pvalue_histogram.png"), dpi=150)
    fig.savefig(os.path.join(outdir, "pvalue_histogram.pdf"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.pie([nSig, n_neurons - nSig], colors=[EMB_COLOR[embedding_type], (0.85, 0.85, 0.85)],
           labels=[f"encodes ({nSig})", f"n.s. ({n_neurons-nSig})"])
    ax.set_title(f"{embedding_type} encoding  n = {nSig}/{n_neurons}\npodcast  hippocampus  L{layer}")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "significant_pie.png"), dpi=150)
    fig.savefig(os.path.join(outdir, "significant_pie.pdf"))
    plt.close(fig)

    with open(pkl_path, "wb") as f:
        pickle.dump({"embedding_type": embedding_type, "layer": layer, **results}, f)

    append_summary({
        "embedding_type": embedding_type, "layer": layer,
        "n_words": n_words, "n_neurons": n_neurons, "nSig": nSig,
        "pct_sig": 100 * nSig / n_neurons, "elapsed_s": round(dt, 1),
    })
    print(f"[DONE] podcast {embedding_type} L{layer}: {nSig}/{n_neurons} = "
          f"{100*nSig/n_neurons:.1f}%  (n_words={n_words}, {dt:.1f}s)")


def main():
    rates = load_rates()
    print(f"rates shape (words x neurons): {rates.shape}")
    for embedding_type, layer in EMB_LAYER_COMBOS:
        print(f"\n{'='*60}\n  {embedding_type} layer {layer}")
        run_one(embedding_type, layer, rates, overwrite=True)


if __name__ == "__main__":
    main()
