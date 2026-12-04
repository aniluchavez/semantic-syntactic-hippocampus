"""
Generates SpikeWindows for the encoding-model firing-rate windows specified
for the ConvoData ridge-encoding port:

  Listening (other-speaker words): [onset + 80ms,  offset + 120ms]
      (~80ms response latency; length = word duration + 40ms, i.e.
       start=onset+80, length=word_dur+40 => end=onset+80+word_dur+40
       = offset+120, since offset=onset+word_dur)
  Speaking  (self/Speaker1 words): [onset - 100ms, offset]
      (pre-articulatory lead time; length = word_dur + 100ms. Average word
       durations are similar between self/other (~237ms vs ~244ms), so this
       keeps the average window length (~337ms) closer to listening's
       (~284ms) than the earlier -200ms version (~437ms), reducing
       window-length as a confound between conditions while still giving
       speaking more pre-onset lead time than listening's post-onset latency)

Reuses hippocampal-speaker-semantics/neural_encoding/spike_processing.py's
"target_vs_other_custom_bounds" mode (same mechanism as that project's
generate_varwindow_spikes.py, just different shift values) and its per-patient
region_ranges table, so region/neuron-channel definitions stay consistent
with the rest of ConvoDATAS.

Output dir tag: varwin_m200tooffset_p80tooffsetp40
  Speaker1/{region}_spike_counts.npy   — self/speaking window
  Speaker2.../{region}_spike_counts.npy — other/listening window
  {patient_ID}_with_regress_dur.xlsx   — regress_dur = actual window length used
                                          (word_dur + 200 for self, word_dur - 40 for other)

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u neural_data/generate_listen_speak_windows.py
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

_args = argparse.ArgumentParser()
_args.add_argument("--patients", type=str, default=None,
                    help="Comma-separated patient_IDs; all 15 if omitted")
PATIENT_FILTER = _args.parse_known_args()[0].patients
PATIENT_FILTER = set(PATIENT_FILTER.split(",")) if PATIENT_FILTER else None

PROJECT = "/scratch/aniluchavez/hippocampal-speaker-semantics"
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "spike_processing",
    os.path.join(PROJECT, "neural_encoding", "spike_processing.py"))
_sp = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_sp)

load_mat_data = _sp.load_mat_data
get_cells_by_region = _sp.get_cells_by_region
extract_speaker_events = _sp.extract_speaker_events
annotate_word_and_regress_durations = _sp.annotate_word_and_regress_durations

# ── PATHS ─────────────────────────────────────────────────────────────────────
MAT_ROOT        = "/scratch/aniluchavez/ConvoDATAS/SpikesMAT"
TRANSCRIPT_ROOT = "/scratch/aniluchavez/ConvoDATAS/Transcripts"
OUT_ROOT        = "/scratch/aniluchavez/ConvoDATAS/SpikeWindows"

_args.add_argument("--self_start", type=float, default=-100)
_args.add_argument("--self_end_ref", choices=["onset", "offset"], default="offset")
_args.add_argument("--self_end", type=float, default=0)
_args.add_argument("--other_start", type=float, default=80)
_args.add_argument("--other_end_ref", choices=["onset", "offset"], default="offset")
_args.add_argument("--other_end", type=float, default=120)
_args.add_argument("--tag", default=None)
_wa, _ = _args.parse_known_args()
WINDOW_TAG = _wa.tag or "varwin_m100tooffset_p80tooffsetp120"

WINDOW_CFG = dict(
    mode                = "target_vs_other_custom_bounds",
    speaker_of_interest = "Speaker1",
    # Speaking (self): [onset - 100ms, offset]
    target_start_ref    = "onset",
    target_start_shift  = _wa.self_start,
    target_end_ref      = _wa.self_end_ref,
    target_end_shift    = _wa.self_end,
    # Listening (other): [onset + 80ms, offset + 120ms]  (length = word_dur + 40ms)
    other_start_ref     = "onset",
    other_start_shift   = _wa.other_start,
    other_end_ref       = _wa.other_end_ref,
    other_end_shift     = _wa.other_end,
)

# ── PATIENTS (region_ranges copied from generate_varwindow_spikes.py) ─────────
PATIENTS = [
    {"patient_ID": "PTYEU_task###", "patient": "ptYEU_task###", "mat_subdir": "YEU",
     "region_ranges": {"hippocampus": [(1,16),(25,40)], "ACC": [(17,24),(41,48)]}},
    {"patient_ID": "PTYEV_task###",  "patient": "ptYEV_task###",  "mat_subdir": "YEV",
     "region_ranges": {"hippocampus": [(1,16),(25,40)], "ACC": [(17,24),(41,48)]}},
    {"patient_ID": "PTYEY_task###",  "patient": "ptYEY_task###",  "mat_subdir": "YEY",
     "region_ranges": {"hippocampus": [(1,16)]}},
    {"patient_ID": "PTYEZ_task###",  "patient": "ptYEZ_task###",  "mat_subdir": "YEZ",
     "region_ranges": {"hippocampus": [(1,16)],         "ACC": [(17,24)]}},
    {"patient_ID": "PTYFA_task###",  "patient": "ptYFA_task###",  "mat_subdir": "YFA",
     "region_ranges": {"hippocampus": [(1,16),(25,40)], "ACC": [(17,24)]}},
    {"patient_ID": "PTYFC_task###",  "patient": "ptYFC_task###",  "mat_subdir": "YFC",
     "region_ranges": {"hippocampus": [(1,8),(33,48)],  "ACC": [(17,32),(49,64)]}},
    {"patient_ID": "PTYFF_task###",  "patient": "ptYFF_task###",  "mat_subdir": "YFF",
     "region_ranges": {"hippocampus": [(9,16),(25,40)], "ACC": [(17,24),(41,48)]}},
    {"patient_ID": "PTYFG_task###",  "patient": "ptYFG_task###",  "mat_subdir": "YFG",
     "region_ranges": {"hippocampus": [(9,16)],         "ACC": [(25,56)]}},
    {"patient_ID": "PTYFI_task###",  "patient": "ptYFI_task###",  "mat_subdir": "YFI",
     "region_ranges": {"hippocampus": [(1,8),(25,40)],  "ACC": [(9,16)]}},
    {"patient_ID": "PTYFK_task###",  "patient": "ptYFK_task###",  "mat_subdir": "YFK",
     "region_ranges": {"hippocampus": [(1,16),(25,40)], "ACC": [(49,56)]}},
    {"patient_ID": "PTYFM_task###", "patient": "ptYFM_task###", "mat_subdir": "YFM",
     "region_ranges": {"hippocampus": [(33,48)]}},
    {"patient_ID": "PTYFP_task###",  "patient": "ptYFP_task###",  "mat_subdir": "YFP",
     "region_ranges": {"hippocampus": [(17,24),(25,32),(49,56),(57,64)]}},
    {"patient_ID": "PTYFR_task###",  "patient": "ptYFR_task###",  "mat_subdir": "YFR",
     "region_ranges": {"hippocampus": [(1,16),(41,56)]}},
    {"patient_ID": "PTYFS_task###",  "patient": "ptYFS_task###",  "mat_subdir": "YFS",
     "region_ranges": {"hippocampus": [(1,24)]}},
    {"patient_ID": "PTYFU_task###", "patient": "ptYFU_task###", "mat_subdir": "YFU",
     "region_ranges": {"hippocampus": [(17,32),(41,56)]}},
]

# ── MAIN ──────────────────────────────────────────────────────────────────────
for cfg in PATIENTS:
    pid = cfg["patient_ID"]
    pat = cfg["patient"]
    subdir = cfg["mat_subdir"]

    if PATIENT_FILTER and pid not in PATIENT_FILTER:
        continue

    out_dir = os.path.join(OUT_ROOT, f"output_{pat}_english_only_{WINDOW_TAG}")
    xlsx_out = os.path.join(out_dir, f"{pid}_with_regress_dur.xlsx")
    if os.path.exists(xlsx_out):
        print(f"[SKIP] {pid} - already done")
        continue

    print(f"\n{'='*60}\n  {pid}", flush=True)

    mat_path = os.path.join(MAT_ROOT, subdir, f"{pat}_new_spikes.mat")
    if not os.path.exists(mat_path):
        print(f"  SKIP - mat not found: {mat_path}")
        continue

    bertembeds_dir = "/scratch/aniluchavez/ConvoDATAS/BERTEmbeds"
    xlsx_candidates = [
        os.path.join(TRANSCRIPT_ROOT, f"{pid}_filtered_used_rows_withNP_withClusterIDNew.xlsx"),
        os.path.join(bertembeds_dir, f"{pid}_words_english_only",
                      f"{pid}_filtered_used_rows_withNP_withClusterIDNew.xlsx"),
        os.path.join(bertembeds_dir, f"{pid}_words_english_only",
                      f"{pid}_filtered_used_rows_withNP_withClusterID.xlsx"),
        # Reconstructed from our own SemSynEmbeds word_meta.csv + a prior
        # SpikeWindows regress_dur.xlsx, for patients whose original
        # Transcripts/ file went missing after we'd already processed it
        # (e.g. PTYFU_task###). Has onset/offset/Speaker*/CollapsedWord but
        # not CleanedWord/FinalClusterID - fine, extract_speaker_events only
        # needs onset/offset/SpeakerN.
        os.path.join(TRANSCRIPT_ROOT, f"{pid}_filtered_used_rows_withNP_withClusterIDNew_RECONSTRUCTED.xlsx"),
    ]
    xlsx_src = next((c for c in xlsx_candidates if os.path.exists(c)), None)
    if xlsx_src is None:
        print(f"  SKIP - transcript not found in any candidate location for {pid}")
        continue

    print("  Loading .mat...", flush=True)
    spikes, qual, chan = load_mat_data(mat_path)
    region_cells = get_cells_by_region(chan, qual, cfg["region_ranges"])
    for reg, idxs in region_cells.items():
        print(f"    {reg}: {len(idxs)} neurons", flush=True)

    print("  Extracting speaker events...", flush=True)
    speaker_events = extract_speaker_events(xlsx_src, **WINDOW_CFG)

    os.makedirs(out_dir, exist_ok=True)

    for speaker, ev_arr in speaker_events.items():
        spk_dir = os.path.join(out_dir, speaker)
        os.makedirs(spk_dir, exist_ok=True)
        n_words = ev_arr.shape[0]
        for region, neuron_idxs in region_cells.items():
            if not neuron_idxs:
                continue
            T = spikes.shape[0]
            reg_spikes = spikes[:, neuron_idxs]
            counts = np.zeros((n_words, len(neuron_idxs)), dtype=np.float32)
            pre_onsets = ev_arr[:, 1]
            post_offsets = ev_arr[:, 2]
            for wi in range(n_words):
                s = int(round(pre_onsets[wi]))
                e = int(round(post_offsets[wi])) + 1
                s = max(0, s); e = min(T, e)
                if e > s:
                    counts[wi] = reg_spikes[s:e].sum(axis=0)
            out_path = os.path.join(spk_dir, f"{region}_spike_counts.npy")
            np.save(out_path, counts)
            print(f"    {speaker}/{region}: {counts.shape}  "
                  f"mean_dur={float((post_offsets - pre_onsets).mean()):.0f}ms", flush=True)

    df = pd.read_excel(xlsx_src, keep_default_na=False)
    df_out = annotate_word_and_regress_durations(df, speaker_events=speaker_events, add_bounds_cols=True)
    df_out.to_excel(xlsx_out, index=False)
    print(f"  Saved: {xlsx_out}", flush=True)

    dur_col = df_out["regress_dur"].dropna()
    print(f"  regress_dur: min={dur_col.min():.0f}ms  max={dur_col.max():.0f}ms  "
          f"mean={dur_col.mean():.0f}ms  std={dur_col.std():.0f}ms", flush=True)

print("\nAll done.")
