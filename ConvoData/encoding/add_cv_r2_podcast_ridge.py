"""
Adds cross-validated R^2 (ridge_encoding_core.cv_r2_at_best_lambda) to the
completed single-embedding-type podcast ridge encoding results
(run_podcast_ridge_encoding.py), post-hoc - no permutation rerun needed,
just rebuilds the same deterministic folds/PCs (same seed) and scores each
neuron at its already-selected best lambda (saved as "bestLambda" in the
existing results).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u encoding/add_cv_r2_podcast_ridge.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import ridge_encoding_core as rec

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
RATES_PATH = os.path.join(PROJECT_ROOT, "hpc_rates498.mat")
CSV_DIR = os.path.join(PROJECT_ROOT, "npy_csv")
OUT_ROOT = os.path.join(PROJECT_ROOT, "PodcastEncodingResults")

EMB_LAYER_COMBOS = [("semantic", 0), ("syntax", 0), ("semantic", 36), ("syntax", 36)]
EMB_FILES = {
    ("semantic", 0): "word_semantic_layer0.csv", ("syntax", 0): "word_syntax_layer0.csv",
    ("semantic", 36): "word_semantic.csv", ("syntax", 36): "word_syntax.csv",
}
Kfold = 5
seed = 1


def load_rates():
    with h5py.File(RATES_PATH, "r") as f:
        rates = f["rates"][:].T
    return rates.astype(np.float64)


def load_aligned(embedding_type, layer, rates):
    X = pd.read_csv(os.path.join(CSV_DIR, EMB_FILES[(embedding_type, layer)])).values.astype(np.float64)
    n = min(len(X), rates.shape[0])
    X, Y = X[:n], rates[:n]
    good = ~np.any(np.isnan(X), axis=1) & ~np.any(np.isnan(Y), axis=1)
    return X[good], Y[good]


def main():
    rates = load_rates()
    for embedding_type, layer in EMB_LAYER_COMBOS:
        pkl_path = os.path.join(OUT_ROOT, f"hippocampus_{embedding_type}_layer{layer}",
                                 "encoding_permutation_results.pkl")
        if not os.path.exists(pkl_path):
            print(f"[SKIP] {embedding_type} L{layer} (not done yet)")
            continue
        with open(pkl_path, "rb") as f:
            r = pickle.load(f)
        if "cv_r2" in r:
            print(f"[SKIP] {embedding_type} L{layer} (already has cv_r2)")
            continue

        X, Y = load_aligned(embedding_type, layer, rates)
        n_words, n_neurons = X.shape[0], Y.shape[1]
        assert n_words == r["n_words"], f"word count mismatch: {n_words} vs {r['n_words']}"

        nPC = r["nPC"]
        Xz = (X - X.mean(axis=0)) / (X.std(axis=0, ddof=0) + 1e-12)
        score, _ = rec.pca_svd_no_center(Xz)
        Xpc = score[:, :nPC]
        Xpc_i = np.concatenate([np.ones((n_words, 1)), Xpc], axis=1)

        kf = KFold(n_splits=Kfold, shuffle=True, random_state=seed)
        folds = list(kf.split(np.arange(n_words)))
        fold_data = rec.build_ridge_ops(Xpc_i, folds, r["lambda_grid"])

        bestLambda = r["bestLambda"]
        bestLamIdx = np.searchsorted(r["lambda_grid"], bestLambda)
        # exact match lookup (lambda_grid values are exact floats reused from bestLambda selection)
        bestLamIdx = np.array([np.argmin(np.abs(r["lambda_grid"] - bl)) for bl in bestLambda])

        cv_r2 = rec.cv_r2_at_best_lambda(Y, fold_data, bestLamIdx)
        r["cv_r2"] = cv_r2

        with open(pkl_path, "wb") as f:
            pickle.dump(r, f)

        sig = r["is_sig"]
        print(f"{embedding_type:10s} L{layer:<3d} mean cv_r2 (all)={cv_r2.mean():.5f}  "
              f"mean cv_r2 (sig, n={sig.sum()})={cv_r2[sig].mean() if sig.sum()>0 else float('nan'):.5f}")


if __name__ == "__main__":
    main()
