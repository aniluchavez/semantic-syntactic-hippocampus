"""
Adds cross-validated R^2 (ridge_encoding_core.cv_r2_at_best_lambda) to the
already-completed podcast three-model interaction results, without rerunning
the (expensive) permutation loop - just refits the CV at each neuron's best
lambda, which is cheap. Merges "cv_r2" into each model's dict in-place in the
existing pkls.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u encoding/add_cv_r2_podcast.py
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
RES_DIR = os.path.join(PROJECT_ROOT, "PodcastEncodingInteractionResults")

EMB_FILES = {
    ("semantic", 0): "word_semantic_layer0.csv", ("syntax", 0): "word_syntax_layer0.csv",
    ("semantic", 36): "word_semantic.csv", ("syntax", 36): "word_syntax.csv",
}
lambda_grid = np.logspace(-3, 5, 15)
Kfold = 5
seed = 1

RUNS = [
    ("three_models_layer0.pkl", 0, 8),
    ("three_models_layer36.pkl", 36, 8),
    ("three_models_layer0_nPC3.pkl", 0, 3),
    ("three_models_layer36_nPC3.pkl", 36, 3),
]

with h5py.File(RATES_PATH, "r") as f:
    rates = f["rates"][:].T.astype(np.float64)


def load_aligned(embedding_type, layer):
    X = pd.read_csv(os.path.join(CSV_DIR, EMB_FILES[(embedding_type, layer)])).values.astype(np.float64)
    n = min(len(X), rates.shape[0])
    X, Y = X[:n], rates[:n]
    good = ~np.any(np.isnan(X), axis=1) & ~np.any(np.isnan(Y), axis=1)
    return X[good], Y[good]


def main():
    for fname, layer, nPC_int in RUNS:
        path = os.path.join(RES_DIR, fname)
        if not os.path.exists(path):
            print(f"[SKIP] {fname} not found")
            continue
        with open(path, "rb") as f:
            r = pickle.load(f)

        sem_X, Y_sem = load_aligned("semantic", layer)
        syn_X, Y_syn = load_aligned("syntax", layer)
        n = min(len(sem_X), len(syn_X))
        sem_X, syn_X, Y = sem_X[:n], syn_X[:n], Y_sem[:n]
        n_words, n_neurons = Y.shape

        sem_pc, _ = rec._pc_scores(sem_X, nPC_int)
        syn_pc, _ = rec._pc_scores(syn_X, nPC_int)
        Xint = (sem_pc[:, :, None] * syn_pc[:, None, :]).reshape(n_words, nPC_int * nPC_int)
        ones = np.ones((n_words, 1))
        designs = {
            "main": np.concatenate([ones, sem_pc, syn_pc], axis=1),
            "interact": np.concatenate([ones, Xint], axis=1),
            "full": np.concatenate([ones, sem_pc, syn_pc, Xint], axis=1),
        }

        kf = KFold(n_splits=Kfold, shuffle=True, random_state=seed)
        folds = list(kf.split(np.arange(n_words)))
        nLam = len(lambda_grid)

        for name, X in designs.items():
            fold_data = rec.build_ridge_ops(X, folds, lambda_grid)
            cvLL = rec.cv_loglik_all(Y, fold_data, nLam)
            bestLamIdx = cvLL.argmax(axis=0)
            cv_r2 = rec.cv_r2_at_best_lambda(Y, fold_data, bestLamIdx)
            r[name]["cv_r2"] = cv_r2
            sig = r[name]["is_sig"]
            print(f"{fname:32s} {name:10s} mean cv_r2 (all)={cv_r2.mean():.5f}  "
                  f"mean cv_r2 (sig, n={sig.sum()})={cv_r2[sig].mean() if sig.sum()>0 else float('nan'):.5f}")

        with open(path, "wb") as f:
            pickle.dump(r, f)


if __name__ == "__main__":
    main()
