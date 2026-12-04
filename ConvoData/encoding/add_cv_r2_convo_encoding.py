"""
Adds cross-validated R^2 (ridge_encoding_core.cv_r2_at_best_lambda) to the completed
conversation single-embedding ridge encoding results (run_all_ridge_encoding.py,
ConvoDATAS/EncodingResults), post hoc - same deterministic folds/PCs (same seed) as the
original fit, each neuron scored at its already-selected best lambda.
Mirrors add_cv_r2_podcast_ridge.py / add_cv_r2_jabberwocky.py.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u encoding/add_cv_r2_convo_encoding.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import numpy as np
from sklearn.model_selection import KFold

import ridge_encoding_core as rec
import spike_rates as sr
from run_all_ridge_encoding import OUT_ROOT, REGION, EMB_LAYER_COMBOS, Kfold, seed


def main():
    patients = sorted(p for p in os.listdir(OUT_ROOT) if os.path.isdir(os.path.join(OUT_ROOT, p)))
    for pid in patients:
        for cond in ("self", "other"):
            for embedding_type, layer in EMB_LAYER_COMBOS:
                pkl_path = os.path.join(OUT_ROOT, pid, f"{REGION}_{cond}_{embedding_type}_layer{layer}",
                                        "encoding_permutation_results.pkl")
                if not os.path.exists(pkl_path):
                    continue
                with open(pkl_path, "rb") as f:
                    r = pickle.load(f)
                if "cv_r2" in r:
                    continue
                data = sr.load_embedding_and_rates(pid, REGION, cond, embedding_type=embedding_type, layer=layer)
                X, Y = data["X"], data["Y"]
                n_words = X.shape[0]
                assert n_words == r["n_words"], f"{pid} {cond}: word count mismatch {n_words} vs {r['n_words']}"
                assert Y.shape[1] == len(r["is_sig"]), f"{pid} {cond}: neuron count mismatch"
                Xz = (X - X.mean(axis=0)) / (X.std(axis=0, ddof=0) + 1e-12)
                score, _ = rec.pca_svd_no_center(Xz)
                Xpc_i = np.concatenate([np.ones((n_words, 1)), score[:, :r["nPC"]]], axis=1)
                folds = list(KFold(n_splits=Kfold, shuffle=True, random_state=seed).split(np.arange(n_words)))
                fold_data = rec.build_ridge_ops(Xpc_i, folds, r["lambda_grid"])
                bestLamIdx = np.array([np.argmin(np.abs(r["lambda_grid"] - bl)) for bl in r["bestLambda"]])
                r["cv_r2"] = rec.cv_r2_at_best_lambda(Y, fold_data, bestLamIdx)
                with open(pkl_path, "wb") as f:
                    pickle.dump(r, f)
                print(f"{pid} {cond} {embedding_type:8s} L{layer:<3d} n={len(r['cv_r2'])} mean cv_r2={r['cv_r2'].mean():.5f}", flush=True)


if __name__ == "__main__":
    main()
