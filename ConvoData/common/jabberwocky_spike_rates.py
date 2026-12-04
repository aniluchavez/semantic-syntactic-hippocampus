"""
Builds real firing-RATE matrices (spikes/sec) word-aligned to the Jabberwocky
SemSynEmbeds embeddings, using the listening windows from
generate_jabberwocky_windows.py (rate = spike_count / (regress_dur_ms/1000)).
"""
import os
import numpy as np
import pandas as pd

SPIKE_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/Jabberwocky/SpikeWindows"
SEMSYN_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/Jabberwocky/SemSynEmbeds"
REGION = "hippocampus"
# Default = windows rebuilt with the PTYFX clock fix (+574.9 s, transcript -> recording clock).
# Set JAB_WINDOW_TAG=listen_p80tooffsetp120 to reproduce the pre-fix results.
WINDOW_TAG = os.environ.get("JAB_WINDOW_TAG", "listen_p80tooffsetp120_yfxfix")
RESULT_SUFFIX = "_yfxfix" if WINDOW_TAG.endswith("_yfxfix") else ""


def spike_dir_for(patient_ID):
    d = os.path.join(SPIKE_ROOT, f"output_{patient_ID}_{WINDOW_TAG}")
    return d if os.path.isdir(d) else None


def load_embedding_and_rates(patient_ID, embedding_type="semantic", layer=36):
    pdir = os.path.join(SEMSYN_ROOT, patient_ID, "npy_csv")
    meta_path = os.path.join(pdir, "word_meta.csv")
    if not os.path.exists(meta_path):
        return None
    meta = pd.read_csv(meta_path)

    layer_suffix = "" if layer == 36 else "_layer0"
    emb_path = os.path.join(pdir, f"word_{embedding_type}{layer_suffix}.csv")
    if not os.path.exists(emb_path):
        return None
    X_full = pd.read_csv(emb_path).values.astype(np.float64)
    if len(X_full) != len(meta):
        raise ValueError(f"{patient_ID}: embedding rows ({len(X_full)}) != meta rows ({len(meta)})")

    dup = meta["src_word_row"].duplicated(keep="first")
    if dup.any():
        keep_idx = ~dup.values
        meta = meta.loc[keep_idx].reset_index(drop=True)
        X_full = X_full[keep_idx]

    spike_dir = spike_dir_for(patient_ID)
    if spike_dir is None:
        return None
    counts = np.load(os.path.join(spike_dir, f"{REGION}_spike_counts.npy"))
    dur_ms = np.load(os.path.join(spike_dir, "regress_dur.npy"))
    n_rows, n_neurons = counts.shape

    rate_full = np.full((n_rows, n_neurons), np.nan)
    valid = dur_ms > 0
    rate_full[valid] = counts[valid] / (dur_ms[valid, None] / 1000.0)

    src_rows = meta["src_word_row"].values
    in_range = (src_rows >= 0) & (src_rows < n_rows)
    Y = np.full((len(meta), n_neurons), np.nan)
    Y[in_range] = rate_full[src_rows[in_range]]

    keep = ~np.any(np.isnan(Y), axis=1)
    return {
        "X": X_full[keep],
        "Y": Y[keep],
        "word_meta": meta.loc[keep].reset_index(drop=True),
        "n_neurons": n_neurons,
        "n_words": int(keep.sum()),
    }
