"""
Cuts ptYFX_task###_spikes.mat down to hippocampal neurons, computes firing
rates for the podcast stimulus using the same window definition as the rest
of the project (Chavez et al., 2025 method): window = [onset+80ms,
offset+120ms] (= word_dur + 40ms), rate = spike_count / (window_dur_ms/1000).

PTYFX_EMU-0072_podcast.xlsx has exactly 7346 rows, matching hpc_rates498.mat's
7346 columns 1:1 in order (same podcast stimulus, already canonically
timed) - so no text alignment step is needed, just direct positional
row indexing.

Appends the new neuron rows to hpc_rates498.mat's (n_neurons x 7346) rates
matrix (vstack along the neuron axis) and writes the result back out,
after backing up the original file.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u neural_data/add_yfx_podcast_rates.py
"""
import os
import shutil
import sys
import h5py
import numpy as np
import pandas as pd

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
HSS_ROOT = "/scratch/aniluchavez/hippocampal-speaker-semantics"
if HSS_ROOT not in sys.path:
    sys.path.insert(0, HSS_ROOT)
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "spike_processing", os.path.join(HSS_ROOT, "neural_encoding", "spike_processing.py"))
_sp = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_sp)
load_mat_data = _sp.load_mat_data
get_cells_by_region = _sp.get_cells_by_region

# PTYFX_EMU-0072_podcast.xlsx onsets are on a different clock from the spike file:
# recording_time = transcript_time + 574.9 s (audio-envelope x word-timing cross-correlation
# on Layth/spike_sorting/YFX_72/Audio_2542.NC5; confirmed by YFX encoding gain peaking at 574.9-575.3 s).
TRANSCRIPT_OFFSET_MS = 574900.0

MAT_PATH = os.path.join(PROJECT_ROOT, "ptYFX_task###_spikes.mat")
XLSX_PATH = os.path.join(PROJECT_ROOT, "PTYFX_EMU-0072_podcast.xlsx")
RATES_PATH = os.path.join(PROJECT_ROOT, "hpc_rates498.mat")
HIPPOCAMPUS_RANGE = [(49, 64)]
START_SHIFT = 80
END_SHIFT = 120


def main():
    spikes, qual, chan = load_mat_data(MAT_PATH)
    region_cells = get_cells_by_region(chan, qual, {"hippocampus": HIPPOCAMPUS_RANGE})
    neuron_idxs = region_cells["hippocampus"]
    print(f"hippocampus: {len(neuron_idxs)} neurons")

    df = pd.read_excel(XLSX_PATH)
    onset = pd.to_numeric(df["onset"], errors="coerce").values.astype(np.float64)
    offset = pd.to_numeric(df["offset"], errors="coerce").values.astype(np.float64)
    pre_onset = onset + TRANSCRIPT_OFFSET_MS + START_SHIFT
    post_offset = offset + TRANSCRIPT_OFFSET_MS + END_SHIFT
    dur_ms = post_offset - pre_onset

    T = spikes.shape[0]
    reg_spikes = spikes[:, neuron_idxs]
    n_words = len(df)
    n_neurons = len(neuron_idxs)
    counts = np.zeros((n_words, n_neurons), dtype=np.float64)
    for wi in range(n_words):
        s = int(round(pre_onset[wi])); e = int(round(post_offset[wi])) + 1
        s = max(0, s); e = min(T, e)
        if e > s:
            counts[wi] = reg_spikes[s:e].sum(axis=0)

    # always rebuild from the original 498-neuron file so re-running never double-appends YFX
    with h5py.File(RATES_PATH + ".pre_yfx_backup", "r") as f:
        rates_existing = f["rates"][:].T  # raw storage is [neurons x words]; .T -> [words x neurons]
    assert rates_existing.shape[1] == 498, rates_existing.shape
    print("existing rates shape (words x neurons):", rates_existing.shape)
    if rates_existing.shape[0] != n_words:
        raise ValueError(
            f"word-count mismatch: hpc_rates498.mat has {rates_existing.shape[0]} words, "
            f"YFX podcast xlsx has {n_words}")

    valid = dur_ms > 0
    print(f"n_nonpositive_dur={(~valid).sum()}")
    rate_yfx = np.full((n_words, n_neurons), np.nan, dtype=np.float64)
    rate_yfx[valid] = counts[valid] / (dur_ms[valid, None] / 1000.0)

    rates_new = np.hstack([rates_existing, rate_yfx])  # [words x (neurons_existing + neurons_yfx)]
    print("new rates shape (words x neurons):", rates_new.shape)

    misaligned_backup = RATES_PATH + ".yfx_misaligned_backup"
    if not os.path.exists(misaligned_backup):
        shutil.copy2(RATES_PATH, misaligned_backup)   # 528-neuron version built before the offset fix
        print(f"backed up previous file to {misaligned_backup}")

    with h5py.File(RATES_PATH, "w") as f:
        f.create_dataset("rates", data=rates_new.T)  # write back in original raw [neurons x words] storage convention

    print("done.")


if __name__ == "__main__":
    main()
