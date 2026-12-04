"""
Jabberwocky counterpart of postprocess_npy_to_csv.py (which targets
ConvoDATAS/SemSynEmbeds): converts word_original/word_syntax npy to CSV,
computes the semantic residual (original - syntax) per layer, and drops
PUNCT rows, writing the result to {pid}/npy_csv/ under
Jabberwocky/SemSynEmbeds/.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u embeddings/postprocess_jabberwocky_npy_to_csv.py --patients PTYFX_task###
"""
import os
import argparse
import numpy as np
import pandas as pd

OUT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/Jabberwocky/SemSynEmbeds"

NPY_FILES = [
    "word_original", "word_syntax", "word_original_layer0", "word_syntax_layer0",
]


def save_csv(arr, path):
    header = ",".join(f"d{i}" for i in range(arr.shape[1]))
    np.savetxt(path, arr, delimiter=",", header=header, comments="", fmt="%.6g")


def process_patient(pid, overwrite=False):
    pdir = os.path.join(OUT_ROOT, pid)
    meta_path = os.path.join(pdir, "word_meta.csv")
    if not os.path.exists(meta_path):
        print(f"[{pid}] SKIP - no word_meta.csv (run the embedding step first)")
        return

    csv_dir = os.path.join(pdir, "npy_csv")
    done_marker = os.path.join(csv_dir, "word_semantic.csv")
    if os.path.exists(done_marker) and not overwrite:
        print(f"[{pid}] SKIP (already postprocessed)")
        return
    os.makedirs(csv_dir, exist_ok=True)

    meta = pd.read_csv(meta_path)
    arrs = {name: np.load(os.path.join(pdir, f"{name}.npy")) for name in NPY_FILES}

    n = len(meta)
    for name, a in arrs.items():
        if a.shape[0] != n:
            raise ValueError(f"[{pid}] row mismatch: meta={n} {name}={a.shape[0]}")

    sem9 = arrs["word_original"] - arrs["word_syntax"]
    sem0 = arrs["word_original_layer0"] - arrs["word_syntax_layer0"]

    keep = (meta["pos"] != "PUNCT").to_numpy()

    save_csv(arrs["word_original"][keep], os.path.join(csv_dir, "word_original.csv"))
    save_csv(arrs["word_original_layer0"][keep], os.path.join(csv_dir, "word_original_layer0.csv"))
    save_csv(arrs["word_syntax"][keep], os.path.join(csv_dir, "word_syntax.csv"))
    save_csv(arrs["word_syntax_layer0"][keep], os.path.join(csv_dir, "word_syntax_layer0.csv"))
    save_csv(sem9[keep], os.path.join(csv_dir, "word_semantic.csv"))
    save_csv(sem0[keep], os.path.join(csv_dir, "word_semantic_layer0.csv"))
    meta[keep].to_csv(os.path.join(csv_dir, "word_meta.csv"), index=False)

    print(f"[{pid}] kept {keep.sum()}/{len(keep)} words ({(~keep).sum()} PUNCT removed) -> {csv_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=str, required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    for pid in args.patients.split(","):
        process_patient(pid, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
