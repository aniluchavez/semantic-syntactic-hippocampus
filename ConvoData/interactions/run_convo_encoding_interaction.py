"""
Semantic x syntax three-model encoding test for the conversation-data
patients, via ridge_encoding_core.run_ridge_encoding_three_models:
  1. main     = intercept + semantic PCs + syntax PCs (no interaction)
  2. interact = intercept + semantic-PC x syntax-PC interaction terms only
  3. full     = intercept + semantic PCs + syntax PCs + interaction terms
each independently permutation-tested against the intercept-only null.
Looped over 15 patients x {self=speaking, other=listening} x hippocampus x
{layer 0, layer 36} = 60 runs.

Results pickled to ConvoDATAS/EncodingInteractionResults/{patient_ID}/
  {region}_{condition}_three_models_layer{layer}.pkl
A summary CSV is appended to as runs complete.
Resumable: skips a combination if its .pkl already exists (use --overwrite).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u interactions/run_convo_encoding_interaction.py
    conda run -n gpt2_embed --no-capture-output python3 -u interactions/run_convo_encoding_interaction.py --patients PTYEU_task###
    conda run -n gpt2_embed --no-capture-output python3 -u interactions/run_convo_encoding_interaction.py --nPC_int 3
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
SUMMARY_PATH = os.path.join(OUT_ROOT, "summary.csv")

Kfold = 5
lambda_grid = np.logspace(-3, 5, 15)
n_perm = 500
alpha = 0.05
seed = 1


def append_summary(row):
    os.makedirs(OUT_ROOT, exist_ok=True)
    df = pd.DataFrame([row])
    header = not os.path.exists(SUMMARY_PATH)
    df.to_csv(SUMMARY_PATH, mode="a", header=header, index=False)


def run_one(patient_ID, region, cond, layer, nPC_int, overwrite=False):
    outdir = os.path.join(OUT_ROOT, patient_ID)
    pkl_path = os.path.join(outdir, f"{region}_{cond}_three_models_layer{layer}_nPC{nPC_int}.pkl")
    if os.path.exists(pkl_path) and not overwrite:
        print(f"[SKIP] {patient_ID} {region} {cond} L{layer} (already done)")
        return

    sem = sr.load_embedding_and_rates(patient_ID, region, cond, embedding_type="semantic", layer=layer)
    syn = sr.load_embedding_and_rates(patient_ID, region, cond, embedding_type="syntax", layer=layer)
    if sem is None or syn is None or sem["n_words"] < 50 or sem["n_neurons"] == 0:
        print(f"[SKIP] {patient_ID} {region} {cond} L{layer} (no/insufficient data)")
        return
    n = min(sem["n_words"], syn["n_words"])
    if sem["n_words"] != syn["n_words"]:
        print(f"  [WARN] {patient_ID} {cond} L{layer}: semantic/syntax word counts differ "
              f"({sem['n_words']} vs {syn['n_words']}), truncating to {n}")
    sem_X, syn_X, Y = sem["X"][:n], syn["X"][:n], sem["Y"][:n]

    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    results = rec.run_ridge_encoding_three_models(
        sem_X, syn_X, Y, Kfold=Kfold, nPC_int=nPC_int, lambda_grid=lambda_grid,
        n_perm=n_perm, alpha=alpha, seed=seed, verbose=False)
    dt = time.time() - t0
    n_neurons = results["n_neurons"]

    with open(pkl_path, "wb") as f:
        pickle.dump({
            "patient_ID": patient_ID, "region": region, "condition": cond,
            "layer": layer, "nPC_int": nPC_int, **results,
        }, f)

    row = {
        "patient_ID": patient_ID, "region": region, "condition": cond, "layer": layer,
        "nPC_int": nPC_int, "n_words": n, "n_neurons": n_neurons, "elapsed_s": round(dt, 1),
    }
    for name in ("main", "interact", "full"):
        row[f"nSig_{name}"] = results[name]["nSig"]
        row[f"pct_sig_{name}"] = 100 * results[name]["nSig"] / n_neurons
    append_summary(row)
    print(f"[DONE] {patient_ID} {region} {cond} L{layer}: "
          f"main={results['main']['nSig']}/{n_neurons} "
          f"interact={results['interact']['nSig']}/{n_neurons} "
          f"full={results['full']['nSig']}/{n_neurons}  (n_words={n}, {dt:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=str, default=None)
    ap.add_argument("--nPC_int", type=int, default=3)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    patients = args.patients.split(",") if args.patients else ALL_PATIENTS

    total = len(patients) * len(CONDITIONS) * len(LAYERS)
    done = 0
    for patient_ID in patients:
        for cond in CONDITIONS:
            for layer in LAYERS:
                run_one(patient_ID, REGION, cond, layer, args.nPC_int, overwrite=args.overwrite)
                done += 1
                print(f"  progress: {done}/{total}")


if __name__ == "__main__":
    main()
