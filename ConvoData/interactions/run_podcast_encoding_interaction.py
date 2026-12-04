"""
Semantic x syntax three-model encoding test for the PODCAST stimulus (single
patient, 498 hippocampal neurons, hpc_rates498.mat), via
ridge_encoding_core.run_ridge_encoding_three_models:
  1. main     = intercept + semantic PCs + syntax PCs (no interaction)
  2. interact = intercept + semantic-PC x syntax-PC interaction terms only
  3. full     = intercept + semantic PCs + syntax PCs + interaction terms
each independently permutation-tested against the intercept-only null. Run
separately at layer 0 (lexical) and layer 36 (compositional).

Real single-patient neural data - only structural info (shapes/counts) is
ever printed, never actual rate values (same handling as run_podcast_rsa.py).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u interactions/run_podcast_encoding_interaction.py
    conda run -n gpt2_embed --no-capture-output python3 -u interactions/run_podcast_encoding_interaction.py --nPC_int 3
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import argparse
import pickle
import h5py
import numpy as np
import pandas as pd

import ridge_encoding_core as rec

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
RATES_PATH = os.path.join(PROJECT_ROOT, "hpc_rates498.mat")
CSV_DIR = os.path.join(PROJECT_ROOT, "npy_csv")
OUT_ROOT = os.path.join(PROJECT_ROOT, "PodcastEncodingInteractionResults")

LAYERS = [0, 36]
EMB_FILES = {
    ("semantic", 0): "word_semantic_layer0.csv", ("syntax", 0): "word_syntax_layer0.csv",
    ("semantic", 36): "word_semantic.csv", ("syntax", 36): "word_syntax.csv",
}

Kfold = 5
lambda_grid = np.logspace(-3, 5, 15)
n_perm = 500
alpha = 0.05
seed = 1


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nPC_int", type=int, default=8)
    args = ap.parse_args()
    nPC_int = args.nPC_int

    os.makedirs(OUT_ROOT, exist_ok=True)
    rates = load_rates()
    print(f"rates shape (words x neurons): {rates.shape}")
    print(f"nPC_int = {nPC_int}")

    for layer in LAYERS:
        print(f"\n{'='*60}\n  layer {layer}")
        sem_X, Y_sem = load_aligned("semantic", layer, rates)
        syn_X, Y_syn = load_aligned("syntax", layer, rates)
        n = min(len(sem_X), len(syn_X))
        sem_X, syn_X, Y = sem_X[:n], syn_X[:n], Y_sem[:n]
        print(f"  aligned: {n} words x {Y.shape[1]} neurons")

        results = rec.run_ridge_encoding_three_models(
            sem_X, syn_X, Y, Kfold=Kfold, nPC_int=nPC_int, lambda_grid=lambda_grid,
            n_perm=n_perm, alpha=alpha, seed=seed, verbose=True)

        out_name = f"three_models_layer{layer}_nPC{nPC_int}.pkl"
        with open(os.path.join(OUT_ROOT, out_name), "wb") as f:
            pickle.dump({"layer": layer, "nPC_int": nPC_int, **results}, f)
        for name in ("main", "interact", "full"):
            r = results[name]
            print(f"[DONE] podcast layer{layer} nPC{nPC_int} {name:10s}: {r['nSig']}/{results['n_neurons']} "
                  f"= {100*r['nSig']/results['n_neurons']:.1f}% significant")


if __name__ == "__main__":
    main()
