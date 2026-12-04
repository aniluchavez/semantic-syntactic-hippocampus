"""
Word-locked spike COUNTS for the podcast, 16 patients / 528 hippocampal units (single + multi),
for Poisson encoding models.

Window per word (same rule as the existing rate matrix): [onset + 80 ms, offset + 120 ms]
(= word duration + 40 ms). Counts are spikes in that window; exposure is the window length (s),
so rate = count / exposure.

Timing sources:
  - 15 patients: podcast_data_for_anilu/podcast_word_duration/wordstructs.mat ({pt}_word.onset/offset, ms,
    each patient on its own spike clock).
  - YFX: PTYFX_EMU-0072_podcast.xlsx + 574.9 s (transcript -> recording clock; see add_yfx_podcast_rates.py).
  - YEX: stories 1-2 (words 0-2205) set to NaN - their wordstructs times are on the task-### clock, but
    ptYEX_82neurons.mat is task ### then task ### stitched (join ~2698 s), offset not yet confirmed.
Words without an onset/offset for a patient are NaN for that patient's units.

Hippocampal units: channel ranges per patient (REGION_RANGES); YFU uses its *_HPC.mat file; YFX uses
channels 49-64 (as in add_yfx_podcast_rates.py).

Output (podcast_counts_528.mat, v7.3 via h5py-compatible layout written with scipy for MATLAB v5):
  counts    [7346 x 528]  spike counts (NaN = missing)
  exposure  [7346 x 528]  window length in seconds (NaN = missing)
  patient   [528]         patient ID per unit
  channel   [528]         recording channel per unit
  quality   [528]         5 = single unit, 4 = multi-unit
  unit_index[528]         unit index within that patient's spike file
  duration  [7346 x 528]  word duration (offset - onset, s), for duration covariates
With --fixed_ms L the window is [onset + S, onset + S + L], S = --start_ms (default 80; written to
*_fixed{L}.mat, or *_fixed{L}_start{S}.mat when S != 80).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u neural_data/build_podcast_counts.py
"""
import os
import argparse
import importlib.util as ilu
import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as ss

ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
DATA = os.path.join(ROOT, "podcast_data_for_anilu")
OUT = os.path.join(ROOT, "podcast_counts_528.mat")
N_WORDS = 7346
START_MS, END_MS = 80.0, 120.0
YFX_OFFSET_MS = 574900.0
YEX_HELD_OUT = np.arange(0, 2206)   # stories 1-2

PATIENTS = ["uta", "utc", "ute", "yex", "yey", "yez", "yfa", "yfb", "yfc", "yfd", "yff", "yfg", "yfi", "yfk", "yfu", "yfx"]
FILES = {"uta": "FR_HIP_ptUTA_podcast_spikes.mat", "utc": "FR_HIP_ptUTC_podcast_spikes.mat",
         "ute": "FR_HIP_ptUTE_podcast_spikes.mat", "yex": "FR_HPC_ptYEX_82neurons.mat", "yey": "FR_HPC_ptYEY.mat",
         "yez": "FR_HPC_ptYEZ.mat", "yfa": "FR_HPC_ptYFA.mat", "yfb": "FR_HPC_ptYFB.mat", "yfc": "FR_HPC_ptYFC.mat",
         "yfd": "FR_HPC_ptYFD.mat", "yff": "FR_HPC_ptYFF_task###_spikes.mat", "yfg": "FR_HPC_ptYFG.mat",
         "yfi": "FR_HPC_ptYFI.mat", "yfk": "FR_HPC_ptYFK_task###_spikes.mat", "yfu": "FR_HPC_ptYFU_timefiles_spikes.mat"}
HPC_ONLY_FILES = set(FILES)   # FR_* files already contain hippocampal units only (validIDX_* applied)
REGION_RANGES = {"uta": [(17, 24)], "utc": [(17, 24)], "ute": [(17, 24)], "yex": [(1, 16), (33, 48)], "yey": [(1, 16)],
                 "yez": [(1, 16)], "yfa": [(1, 16), (25, 40)], "yfb": [(1, 16), (25, 40)], "yfc": [(1, 8), (33, 48)],
                 "yfd": [(1, 8), (17, 24)], "yff": [(9, 16), (25, 40)], "yfg": [(9, 16)], "yfi": [(1, 8), (25, 40)],
                 "yfk": [(1, 16), (25, 40)], "yfx": [(49, 64)]}

_spec = ilu.spec_from_file_location("spike_processing",
                                    "/scratch/aniluchavez/hippocampal-speaker-semantics/neural_encoding/spike_processing.py")
_sp = ilu.module_from_spec(_spec)
_spec.loader.exec_module(_sp)


def load_spikes(path):
    """Returns (spikes [time_ms x units] csc, channel [units], quality [units])."""
    try:
        S, q, c = _sp.load_mat_data(path)
    except OSError:                                   # MATLAB v5 file (Utah)
        d = sio.loadmat(path)
        S, q, c = d["spikes"], d["qual"], d["chan"]
    S = S if ss.issparse(S) else ss.csr_matrix(S)
    if S.shape[0] < S.shape[1]:
        S = S.T
    return S.tocsc(), np.ravel(c).astype(float), np.ravel(q).astype(float)


def hippocampal(p, chan):
    if p in HPC_ONLY_FILES:                           # file already contains hippocampal units only
        return np.arange(len(chan))
    keep = np.zeros(len(chan), bool)
    for a, b in REGION_RANGES[p]:
        keep |= (chan >= a) & (chan <= b)
    return np.where(keep)[0]


def word_times(p):
    if p == "yfx":
        x = pd.read_excel(os.path.join(ROOT, "PTYFX_EMU-0072_podcast.xlsx"))
        on = pd.to_numeric(x["onset"], errors="coerce").values + YFX_OFFSET_MS
        off = pd.to_numeric(x["offset"], errors="coerce").values + YFX_OFFSET_MS
        return on, off
    W = h5py.File(os.path.join(DATA, "podcast_word_duration", "wordstructs.mat"), "r")

    def col(f):
        return np.array([float(np.array(W[r]).ravel()[0]) if np.array(W[r]).size else np.nan
                         for r in W[f"{p}_word"][f][0]])
    on, off = col("onset"), col("offset")
    if p == "yex":
        on[YEX_HELD_OUT] = np.nan
        off[YEX_HELD_OUT] = np.nan
    return on, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed_ms", type=float, default=None,
                    help="fixed window [onset+80, onset+80+fixed_ms] instead of [onset+80, offset+end_ms]")
    ap.add_argument("--start_ms", type=float, default=START_MS, help="window start: onset + start_ms")
    ap.add_argument("--end_ms", type=float, default=END_MS, help="variable window end: offset + end_ms")
    args = ap.parse_args()
    if args.fixed_ms is not None:
        out = OUT.replace(".mat", f"_fixed{int(args.fixed_ms)}.mat")
        if args.start_ms != START_MS:
            out = out.replace(".mat", f"_start{int(args.start_ms)}.mat")
    else:
        out = OUT if args.end_ms == END_MS else OUT.replace(".mat", f"_off{int(args.end_ms)}.mat")
    counts, exposure, duration, meta = [], [], [], []
    for p in PATIENTS:
        path = os.path.join(ROOT, "ptYFX_task###_spikes.mat") if p == "yfx" else os.path.join(DATA, FILES[p])
        S, chan, qual = load_spikes(path)
        units = hippocampal(p, chan)
        on, off = word_times(p)
        assert len(on) == N_WORDS, (p, len(on))
        T = S.shape[0]
        s = np.round(on + args.start_ms)
        if args.fixed_ms is None:
            e = np.round(off + args.end_ms) + 1       # inclusive end, matching add_yfx_podcast_rates.py
        else:
            e = s + args.fixed_ms
        ok = np.isfinite(s) & np.isfinite(e) & (e > s) & (s >= 0) & (e <= T)
        cum = np.vstack([np.zeros((1, len(units))), np.cumsum(S[:, units].toarray(), axis=0)])
        C = np.full((N_WORDS, len(units)), np.nan)
        C[ok] = cum[e[ok].astype(int)] - cum[s[ok].astype(int)]
        E = np.full((N_WORDS, len(units)), np.nan)
        E[ok] = ((e[ok] - s[ok]) / 1000.0)[:, None]
        Dw = np.full((N_WORDS, len(units)), np.nan)
        Dw[ok] = ((off[ok] - on[ok]) / 1000.0)[:, None]   # word duration (s), for duration covariates
        duration.append(Dw)
        counts.append(C)
        exposure.append(E)
        for j, u in enumerate(units):
            meta.append((p.upper(), chan[u], qual[u], int(u)))
        print(f"{p}: {len(units)} hippocampal units, {int(ok.sum())}/{N_WORDS} words with valid windows, "
              f"recording {T / 1000:.1f} s")
    counts = np.hstack(counts)
    exposure = np.hstack(exposure)
    duration = np.hstack(duration)
    info = pd.DataFrame(meta, columns=["patient", "channel", "quality", "unit_index"])
    print(f"total: {counts.shape[1]} units ({int((info.quality == 5).sum())} single, "
          f"{int((info.quality == 4).sum())} multi), {counts.shape[0]} words")
    sio.savemat(out, {"counts": counts, "exposure": exposure, "duration": duration,
                      "patient": info.patient.values.astype(object), "channel": info.channel.values,
                      "quality": info.quality.values, "unit_index": info.unit_index.values},
                do_compression=True)
    info.to_csv(out.replace(".mat", "_units.csv"), index_label="column")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
