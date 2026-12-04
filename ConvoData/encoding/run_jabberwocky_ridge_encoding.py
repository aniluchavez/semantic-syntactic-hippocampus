"""
Batch driver for the ridge encoding analysis on the Jabberwocky stimulus:
7 patients x {layer0 semantic, layer0 syntax, layer36 semantic, layer36 syntax}
= 28 runs, hippocampus, listening condition only (passive-listening stimulus,
no speaker/self-other split).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u encoding/run_jabberwocky_ridge_encoding.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import jabberwocky_spike_rates as jsr
import ridge_encoding_core as rec

PATIENTS = ["PTYFC_task###", "PTYFD_task###", "PTYFF_task###", "PTYFG_task###",
            "PTYFI_task###", "PTYFK_task###", "PTYFP_task###", "PTYFX_task###"]
EMB_LAYER_COMBOS = [("semantic", 0), ("syntax", 0), ("semantic", 36), ("syntax", 36)]
REGION = "hippocampus"

OUT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/Jabberwocky/EncodingResults" + jsr.RESULT_SUFFIX
SUMMARY_PATH = os.path.join(OUT_ROOT, "summary.csv")

Kfold = 5
nPC = 100
lambda_grid = np.logspace(-3, 5, 15)
n_perm = 500
alpha = 0.05
seed = 1


def append_summary(row):
    os.makedirs(OUT_ROOT, exist_ok=True)
    df = pd.DataFrame([row])
    header = not os.path.exists(SUMMARY_PATH)
    df.to_csv(SUMMARY_PATH, mode="a", header=header, index=False)


def run_one(patient_ID, embedding_type, layer, overwrite=False):
    outdir = os.path.join(OUT_ROOT, patient_ID, f"{REGION}_listen_{embedding_type}_layer{layer}")
    pkl_path = os.path.join(outdir, "encoding_permutation_results.pkl")
    if os.path.exists(pkl_path) and not overwrite:
        print(f"[SKIP] {patient_ID} {embedding_type} L{layer} (already done)")
        return

    data = jsr.load_embedding_and_rates(patient_ID, embedding_type=embedding_type, layer=layer)
    if data is None or data["n_words"] < 50 or data["n_neurons"] == 0:
        print(f"[SKIP] {patient_ID} {embedding_type} L{layer} (no/insufficient data)")
        return

    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    results = rec.run_ridge_encoding(data["X"], data["Y"], Kfold=Kfold, nPC=nPC,
                                      lambda_grid=lambda_grid, n_perm=n_perm, alpha=alpha,
                                      seed=seed, verbose=False)
    dt = time.time() - t0
    nSig, n_neurons = results["nSig"], results["n_neurons"]

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.hist(results["pval"], bins=np.arange(0, 1.025, 0.025), color=(0.4, 0.55, 0.85))
    ax.axvline(alpha, color="r", linestyle="--", linewidth=1.5)
    ax.set_xlabel("permutation p-value"); ax.set_ylabel("# neurons")
    ax.set_title(f"{nSig}/{n_neurons} ({100*nSig/n_neurons:.1f}%) encode {embedding_type}\n"
                 f"{patient_ID}  {REGION}  listening  L{layer}  (p < {alpha})")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "pvalue_histogram.png"), dpi=150)
    plt.close(fig)

    with open(pkl_path, "wb") as f:
        pickle.dump({
            "patient_ID": patient_ID, "region": REGION, "condition": "listen",
            "embedding_type": embedding_type, "layer": layer, **results,
        }, f)

    append_summary({
        "patient_ID": patient_ID, "region": REGION, "condition": "listen",
        "embedding_type": embedding_type, "layer": layer,
        "n_words": data["n_words"], "n_neurons": n_neurons, "nSig": nSig,
        "pct_sig": 100 * nSig / n_neurons, "elapsed_s": round(dt, 1),
    })
    print(f"[DONE] {patient_ID} {embedding_type} L{layer}: {nSig}/{n_neurons} = "
          f"{100*nSig/n_neurons:.1f}%  (n_words={data['n_words']}, {dt:.1f}s)")


def main():
    total = len(PATIENTS) * len(EMB_LAYER_COMBOS)
    done = 0
    for patient_ID in PATIENTS:
        for embedding_type, layer in EMB_LAYER_COMBOS:
            run_one(patient_ID, embedding_type, layer)
            done += 1
            print(f"  progress: {done}/{total}")


if __name__ == "__main__":
    main()
