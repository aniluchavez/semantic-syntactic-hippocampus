"""
OLS version of the semantic x syntax three-model encoding test for the
conversation-data patients, via ridge_encoding_core.run_ols_three_models:
plain OLS (no ridge, no CV, no permutation), z-scored PC predictors,
orthogonalized interaction terms, adjusted R^2 + F-tests for significance.
Looped over 15 patients x {self=speaking, other=listening} x hippocampus x
{layer 0, layer 36} = 60 runs.

Results pickled to ConvoDATAS/EncodingInteractionResults/{patient_ID}/
  {region}_{condition}_three_models_ols_layer{layer}_nPC{n}.pkl
A summary CSV is appended to as runs complete.
Resumable: skips a combination if its .pkl already exists (use --overwrite).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u interactions/run_convo_encoding_interaction_ols.py
    conda run -n gpt2_embed --no-capture-output python3 -u interactions/run_convo_encoding_interaction_ols.py --nPC_int 3
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import argparse
import pickle
import time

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
SUMMARY_PATH = os.path.join(OUT_ROOT, "summary_ols.csv")
alpha = 0.05


def append_summary(row):
    os.makedirs(OUT_ROOT, exist_ok=True)
    df = pd.DataFrame([row])
    header = not os.path.exists(SUMMARY_PATH)
    df.to_csv(SUMMARY_PATH, mode="a", header=header, index=False)


def run_one(patient_ID, region, cond, layer, nPC_int, overwrite=False):
    outdir = os.path.join(OUT_ROOT, patient_ID)
    pkl_path = os.path.join(outdir, f"{region}_{cond}_three_models_ols_layer{layer}_nPC{nPC_int}.pkl")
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
    results = rec.run_ols_three_models(sem_X, syn_X, Y, nPC_int=nPC_int, alpha=alpha, verbose=False)
    dt = time.time() - t0
    n_neurons = results["n_neurons"]

    with open(pkl_path, "wb") as f:
        pickle.dump({
            "patient_ID": patient_ID, "region": region, "condition": cond,
            "layer": layer, "nPC_int": nPC_int, **results,
        }, f)

    row = {
        "patient_ID": patient_ID, "region": region, "condition": cond, "layer": layer,
        "nPC_int": nPC_int, "n_words": n, "n_neurons": n_neurons, "elapsed_s": round(dt, 2),
    }
    for name in ("main", "interact", "full"):
        row[f"nSig_{name}"] = results[name]["nSig"]
        row[f"pct_sig_{name}"] = 100 * results[name]["nSig"] / n_neurons
        row[f"mean_adj_r2_{name}"] = results[name]["adj_r2"].mean()
    row["nSig_full_vs_main"] = results["full"]["nSig_vs_main"]
    row["pct_sig_full_vs_main"] = 100 * results["full"]["nSig_vs_main"] / n_neurons
    append_summary(row)
    print(f"[DONE] {patient_ID} {region} {cond} L{layer}: "
          f"main={results['main']['nSig']}/{n_neurons} "
          f"interact={results['interact']['nSig']}/{n_neurons} "
          f"full={results['full']['nSig']}/{n_neurons}  (n_words={n}, {dt:.2f}s)")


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
