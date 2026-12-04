"""
Adds cross-validated R^2 (ridge_encoding_core.cv_r2_at_best_lambda) to the
already-completed conversation-data three-model interaction results
(ConvoDATAS/EncodingInteractionResults/{patient}/{region}_{cond}_three_models_layer{layer}_nPC3.pkl),
without rerunning the permutation loop - cheap CV refit only.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u encoding/add_cv_r2_convo.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import numpy as np
from sklearn.model_selection import KFold

import spike_rates as sr
import ridge_encoding_core as rec

ALL_PATIENTS = [
    "PTYEU_task###", "PTYEV_task###", "PTYEY_task###", "PTYEZ_task###",
    "PTYFA_task###",  "PTYFC_task###", "PTYFF_task###", "PTYFG_task###",
    "PTYFI_task###",  "PTYFK_task###", "PTYFM_task###", "PTYFP_task###",
    "PTYFR_task###",  "PTYFS_task###", "PTYFU_task###",
]
CONDITIONS = ("self", "other")
REGION = "hippocampus"
LAYERS = [0, 36]
OUT_ROOT = "/scratch/aniluchavez/ConvoDATAS/EncodingInteractionResults"

lambda_grid = np.logspace(-3, 5, 15)
Kfold = 5
seed = 1
nPC_int = 3


def main():
    rows = []
    for patient_ID in ALL_PATIENTS:
        for cond in CONDITIONS:
            for layer in LAYERS:
                pkl_path = os.path.join(OUT_ROOT, patient_ID, f"{REGION}_{cond}_three_models_layer{layer}_nPC{nPC_int}.pkl")
                if not os.path.exists(pkl_path):
                    print(f"[SKIP] {patient_ID} {cond} L{layer} (no pkl)")
                    continue
                with open(pkl_path, "rb") as f:
                    r = pickle.load(f)
                if "cv_r2" in r.get("main", {}):
                    print(f"[SKIP] {patient_ID} {cond} L{layer} (already has cv_r2)")
                    continue

                sem = sr.load_embedding_and_rates(patient_ID, REGION, cond, embedding_type="semantic", layer=layer)
                syn = sr.load_embedding_and_rates(patient_ID, REGION, cond, embedding_type="syntax", layer=layer)
                if sem is None or syn is None:
                    print(f"[SKIP] {patient_ID} {cond} L{layer} (no data)")
                    continue
                n = min(sem["n_words"], syn["n_words"])
                sem_X, syn_X, Y = sem["X"][:n], syn["X"][:n], sem["Y"][:n]
                n_words, n_neurons = Y.shape
                if n_words < 20:
                    print(f"[SKIP] {patient_ID} {cond} L{layer} (too few words)")
                    continue

                sem_pc, _ = rec._pc_scores(sem_X, nPC_int)
                syn_pc, _ = rec._pc_scores(syn_X, nPC_int)
                Xint = (sem_pc[:, :, None] * syn_pc[:, None, :]).reshape(n_words, nPC_int * nPC_int)
                ones = np.ones((n_words, 1))
                designs = {
                    "main": np.concatenate([ones, sem_pc, syn_pc], axis=1),
                    "interact": np.concatenate([ones, Xint], axis=1),
                    "full": np.concatenate([ones, sem_pc, syn_pc, Xint], axis=1),
                }

                kf = KFold(n_splits=min(Kfold, n_words), shuffle=True, random_state=seed)
                folds = list(kf.split(np.arange(n_words)))
                nLam = len(lambda_grid)

                for name, X in designs.items():
                    fold_data = rec.build_ridge_ops(X, folds, lambda_grid)
                    cvLL = rec.cv_loglik_all(Y, fold_data, nLam)
                    bestLamIdx = cvLL.argmax(axis=0)
                    cv_r2 = rec.cv_r2_at_best_lambda(Y, fold_data, bestLamIdx)
                    r[name]["cv_r2"] = cv_r2
                    sig = r[name]["is_sig"]
                    rows.append({
                        "patient_ID": patient_ID, "condition": cond, "layer": layer, "model": name,
                        "mean_cv_r2_all": cv_r2.mean(),
                        "mean_cv_r2_sig": cv_r2[sig].mean() if sig.sum() > 0 else float("nan"),
                        "n_sig": int(sig.sum()),
                    })

                with open(pkl_path, "wb") as f:
                    pickle.dump(r, f)
                print(f"[DONE] {patient_ID} {cond} L{layer}")

    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(OUT_ROOT, "cv_r2_summary.csv"), index=False)
    print(f"Saved {os.path.join(OUT_ROOT, 'cv_r2_summary.csv')}")


if __name__ == "__main__":
    main()
