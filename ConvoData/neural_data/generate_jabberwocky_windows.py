"""
Generates listening-window spike counts for the Jabberwocky stimulus (passive
listening only - no speaker columns, single continuous stream, so every word
uses the listening window: [onset + 80ms, offset + 120ms], same definition as
the conversation "other" condition in generate_listen_speak_windows.py).

Channel-to-region ranges are reused from the conversation session's
region_ranges (hippocampal-speaker-semantics/scripts/generate_varwindow_spikes.py)
even though the Jabberwocky session has a different total channel/unit count -
verified structurally that get_cells_by_region() filters by the `chan` field's
physical channel NUMBER (not array index), and that number matches exactly
between each patient's conversation and Jabberwocky sessions (more spike-sorted
units in Jabberwocky, same underlying channels/probe geometry). PTYFD has no
conversation-session counterpart; its range was provided directly.

Output layout under Jabberwocky/SpikeWindows/output_{pt..}_listen_p80tooffsetp120/:
  hippocampus_spike_counts.npy   [n_words x n_neurons] float32
  regress_dur.npy                [n_words] window length in ms (word_dur + 40)
  (row order matches that patient's own onset-sorted xlsx, i.e. src_word_row
  in SemSynEmbeds/{patient}/word_meta.csv)

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u neural_data/generate_jabberwocky_windows.py
"""
import os
import sys
import numpy as np
import pandas as pd

PROJECT = "/scratch/aniluchavez/hippocampal-speaker-semantics"
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "spike_processing", os.path.join(PROJECT, "neural_encoding", "spike_processing.py"))
_sp = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_sp)
load_mat_data = _sp.load_mat_data
get_cells_by_region = _sp.get_cells_by_region

JABBERWOCKY_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/Jabberwocky"
OUT_ROOT = os.path.join(JABBERWOCKY_DIR, "SpikeWindows")
REGION = "hippocampus"
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--start_shift", type=float, default=80, help="window start = onset + start_shift (ms)")
_ap.add_argument("--end_ref", choices=["onset", "offset"], default="offset")
_ap.add_argument("--end_shift", type=float, default=120, help="window end = end_ref + end_shift (ms)")
_ap.add_argument("--tag", default=None, help="output dir tag (default: listen_p{start}to{end_ref}p{end})")
_args, _ = _ap.parse_known_args()
START_SHIFT = _args.start_shift
END_REF = _args.end_ref
END_SHIFT = _args.end_shift
TAG = _args.tag or f"listen_p{int(START_SHIFT)}to{END_REF}p{int(END_SHIFT)}"
# PTYFX's jabberwocky xlsx is on the transcript clock, 574.9 s behind its spike/recording clock
# (verified by audio-envelope cross-correlation on Layth/spike_sorting/YFX_72/Audio_2542.NC5, z = 6.1)
CLOCK_OFFSET_MS = {"PTYFX_task###": 574900.0}

PATIENTS = {
    "PTYFC_task###":  {"mat": "ptYFC_task###_spikes.mat",  "xlsx": "PTYFC_task###_jabberwocky.xlsx",
                       "hippocampus": [(1, 8), (33, 48)]},
    "PTYFD_task###":  {"mat": "ptYFD_task###_spikes.mat",  "xlsx": "PTYFD_task###_jabberwocky.xlsx",
                       "hippocampus": [(1, 8), (17, 24)]},
    "PTYFF_task###":  {"mat": "ptYFF_task###_spikes.mat",  "xlsx": "PTYFF_task###_jabberwocky.xlsx",
                       "hippocampus": [(9, 16), (25, 40)]},
    "PTYFG_task###":  {"mat": "ptYFG_task###_spikes.mat",  "xlsx": "PTYFG_task###_jabberwocky.xlsx",
                       "hippocampus": [(9, 16)]},
    "PTYFI_task###":  {"mat": "ptYFI_task###_spikes.mat",  "xlsx": "PTYFI_task###_jabberwocky.xlsx",
                       "hippocampus": [(1, 8), (25, 40)]},
    "PTYFK_task###":  {"mat": "ptYFK_task###_spikes.mat",  "xlsx": "PTYFK_task###_jabberwocky.xlsx",
                       "hippocampus": [(1, 16), (25, 40)]},
    "PTYFP_task###": {"mat": "ptYFP_task###_spikes.mat", "xlsx": "PTYFP_task###_jabberwocky.xlsx",
                       "hippocampus": [(17, 24), (25, 32), (49, 56), (57, 64)]},
    "PTYFX_task###":  {"mat": "ptYFX_task###_spikes.mat",  "xlsx": "PTYFX_EMU-0072_jabberwocky.xlsx",
                       "hippocampus": [(49, 64)]},
}


def load_jabberwocky_timing(xlsx_path):
    df = pd.read_excel(xlsx_path)
    df["onset"] = pd.to_numeric(df["onset"], errors="coerce")
    df = df.dropna(subset=["onset"]).sort_values("onset").reset_index(drop=True)
    return df


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    for pid, cfg in PATIENTS.items():
        out_dir = os.path.join(OUT_ROOT, f"output_{pid}_{TAG}")
        counts_path = os.path.join(out_dir, f"{REGION}_spike_counts.npy")
        if os.path.exists(counts_path):
            print(f"[SKIP] {pid} (already done)")
            continue

        mat_path = os.path.join(JABBERWOCKY_DIR, cfg["mat"])
        xlsx_path = os.path.join(JABBERWOCKY_DIR, cfg["xlsx"])
        if not os.path.exists(mat_path) or not os.path.exists(xlsx_path):
            print(f"[SKIP] {pid} - missing mat or xlsx")
            continue

        print(f"\n{'='*60}\n  {pid}")
        spikes, qual, chan = load_mat_data(mat_path)
        region_cells = get_cells_by_region(chan, qual, {REGION: cfg[REGION]})
        neuron_idxs = region_cells.get(REGION, [])
        print(f"  {REGION}: {len(neuron_idxs)} neurons")
        if not neuron_idxs:
            print(f"  SKIP - no {REGION} neurons found for this range")
            continue

        df = load_jabberwocky_timing(xlsx_path)
        onset = df["onset"].values.astype(np.float64)
        offset = pd.to_numeric(df["offset"], errors="coerce").values.astype(np.float64)
        onset = onset + CLOCK_OFFSET_MS.get(pid, 0.0)
        offset = offset + CLOCK_OFFSET_MS.get(pid, 0.0)
        pre_onset = onset + START_SHIFT
        post_offset = (onset if END_REF == "onset" else offset) + END_SHIFT
        dur = post_offset - pre_onset

        T = spikes.shape[0]
        reg_spikes = spikes[:, neuron_idxs]
        n_words = len(df)
        counts = np.zeros((n_words, len(neuron_idxs)), dtype=np.float32)
        for wi in range(n_words):
            s = int(round(pre_onset[wi])); e = int(round(post_offset[wi])) + 1
            s = max(0, s); e = min(T, e)
            if e > s:
                counts[wi] = reg_spikes[s:e].sum(axis=0)

        os.makedirs(out_dir, exist_ok=True)
        np.save(counts_path, counts)
        np.save(os.path.join(out_dir, "regress_dur.npy"), dur.astype(np.float32))
        np.save(os.path.join(out_dir, "word_dur.npy"), (offset - onset).astype(np.float32))
        print(f"  saved {counts.shape} -> {out_dir}  mean_dur={float(dur[dur>0].mean()):.0f}ms "
              f"(n_nonpositive_dur={int((dur<=0).sum())})")

    print("\nAll done.")


if __name__ == "__main__":
    main()
