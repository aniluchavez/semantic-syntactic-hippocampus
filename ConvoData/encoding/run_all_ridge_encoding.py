"""
Batch driver for the ridge encoding analysis (01_ridge_encoding.ipynb's method,
via ridge_encoding_core.run_ridge_encoding), looped over:
  15 patients x {self=speaking, other=listening} x hippocampus x
  {layer0 semantic, layer0 syntax, layer36 semantic, layer36 syntax}
= 120 runs.

Each run's results are pickled to the same layout the notebook uses:
  ConvoDATAS/EncodingResults/{patient_ID}/{region}_{condition}_{embedding_type}_layer{layer}/
    encoding_permutation_results.pkl
    pvalue_histogram.png/.pdf
    significant_pie.png/.pdf

A summary CSV (nSig / n_neurons / n_words per combination) is written to
ConvoDATAS/EncodingResults/summary.csv, appended to (not overwritten) as runs
complete, so progress is inspectable mid-run.

Resumable: skips a combination if its .pkl already exists (use --overwrite to redo).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u encoding/run_all_ridge_encoding.py
    conda run -n gpt2_embed --no-capture-output python3 -u encoding/run_all_ridge_encoding.py --patients PTYEU_task###
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import argparse
import pickle
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import spike_rates as sr
import ridge_encoding_core as rec

ALL_PATIENTS = [
    "PTYEU_task###", "PTYEV_task###", "PTYEY_task###", "PTYEZ_task###",
    "PTYFA_task###",  "PTYFC_task###", "PTYFF_task###", "PTYFG_task###",
    "PTYFI_task###",  "PTYFK_task###", "PTYFM_task###", "PTYFP_task###",
    "PTYFR_task###",  "PTYFS_task###", "PTYFU_task###",
]
CONDITIONS = ("self", "other")          # self=speaking, other=listening
REGION = "hippocampus"
EMB_LAYER_COMBOS = [("semantic", 0), ("syntax", 0), ("semantic", 36), ("syntax", 36)]

OUT_ROOT = "/scratch/aniluchavez/ConvoDATAS/EncodingResults"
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


def run_one(patient_ID, region, cond, embedding_type, layer, overwrite=False):
    outdir = os.path.join(OUT_ROOT, patient_ID, f"{region}_{cond}_{embedding_type}_layer{layer}")
    pkl_path = os.path.join(outdir, "encoding_permutation_results.pkl")
    if os.path.exists(pkl_path) and not overwrite:
        print(f"[SKIP] {patient_ID} {region} {cond} {embedding_type} L{layer} (already done)")
        return

    data = sr.load_embedding_and_rates(patient_ID, region, cond, embedding_type=embedding_type, layer=layer)
    if data is None or data["n_words"] < 50 or data["n_neurons"] == 0:
        print(f"[SKIP] {patient_ID} {region} {cond} {embedding_type} L{layer} "
              f"(no/insufficient data: {None if data is None else (data['n_words'], data['n_neurons'])})")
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
                 f"{patient_ID}  {region}  {cond}  L{layer}  (p < {alpha})")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "pvalue_histogram.pdf"))
    fig.savefig(os.path.join(outdir, "pvalue_histogram.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.pie([nSig, n_neurons - nSig], colors=[(0.40, 0.55, 0.85), (0.80, 0.80, 0.80)],
           labels=[f"encodes ({nSig})", f"n.s. ({n_neurons-nSig})"])
    ax.set_title(f"{embedding_type} encoding  n = {nSig}/{n_neurons}\n{patient_ID}  {region}  {cond}  L{layer}")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "significant_pie.pdf"))
    fig.savefig(os.path.join(outdir, "significant_pie.png"), dpi=150)
    plt.close(fig)

    with open(pkl_path, "wb") as f:
        pickle.dump({
            "patient_ID": patient_ID, "region": region, "condition": cond,
            "embedding_type": embedding_type, "layer": layer, **results,
        }, f)

    append_summary({
        "patient_ID": patient_ID, "region": region, "condition": cond,
        "embedding_type": embedding_type, "layer": layer,
        "n_words": data["n_words"], "n_neurons": n_neurons, "nSig": nSig,
        "pct_sig": 100 * nSig / n_neurons, "elapsed_s": round(dt, 1),
    })
    print(f"[DONE] {patient_ID} {region} {cond} {embedding_type} L{layer}: "
          f"{nSig}/{n_neurons} = {100*nSig/n_neurons:.1f}%  "
          f"(n_words={data['n_words']}, {dt:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=str, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    patients = args.patients.split(",") if args.patients else ALL_PATIENTS

    total = len(patients) * len(CONDITIONS) * len(EMB_LAYER_COMBOS)
    done = 0
    for patient_ID in patients:
        for cond in CONDITIONS:
            for embedding_type, layer in EMB_LAYER_COMBOS:
                run_one(patient_ID, REGION, cond, embedding_type, layer, overwrite=args.overwrite)
                done += 1
                print(f"  progress: {done}/{total}")


if __name__ == "__main__":
    main()
