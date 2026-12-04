"""
Word-locked PSTH for the conversation data: speaking vs listening, for a
single frequently-repeated word (given with --word), one hippocampal patient
(chosen as the most balanced high-count word/condition pair across the 15
patients).

Loads raw ms-resolution spikes directly from SpikesMAT (via
hippocampal-speaker-semantics/neural_encoding/spike_processing.py's
load_mat_data/get_cells_by_region, same convention used everywhere else in
ConvoDATAS), not the pre-binned window-rate files used for ridge encoding -
those only give one rate value per word, not a real peri-stimulus time course.

Firing rates are not PHI (user-confirmed) - actual rate values/PSTH curves
are fine to compute and display. Word identity ("like") is a single common
function word, not identifying content, and is used only to align trials -
also user-confirmed OK to select/label.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_convo_psth.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import sys
import re
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spike_rates as sr

PROJECT = "/scratch/aniluchavez/hippocampal-speaker-semantics"
sys.path.insert(0, PROJECT)
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("spike_processing",
                                      os.path.join(PROJECT, "neural_encoding", "spike_processing.py"))
_sp = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_sp)
load_mat_data = _sp.load_mat_data
get_cells_by_region = _sp.get_cells_by_region

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--patient_id", default="PTYFP_task###")
_ap.add_argument("--mat_path", default="/scratch/aniluchavez/ConvoDATAS/SpikesMAT/YFP/ptYFP_task###_new_spikes.mat")
_ap.add_argument("--word", required=True, help="word to align to (not stored in the code: conversation transcripts are protected)")
_ap.add_argument("--out_suffix", default="")
_ap.add_argument("--min_rate_hz", type=float, default=0.0)
_ap.add_argument("--unit", type=int, default=None, help="Force a specific channel index instead of auto-selecting")
_ap.add_argument("--podcast_format", action="store_true",
                 help="Match the podcast single-neuron panels: 4.4x3.2 in page, fixed margins, -50..350 ms, no title")
_args = _ap.parse_args()

REGION_RANGES_BY_PATIENT = {
    "PTYFP_task###": {"hippocampus": [(17, 24), (25, 32), (49, 56), (57, 64)]},
    "PTYFM_task###": {"hippocampus": [(33, 48)]},
    "PTYFU_task###": {"hippocampus": [(17, 32), (41, 56)]},
    "PTYFS_task###": {"hippocampus": [(1, 24)]},
    "PTYFR_task###": {"hippocampus": [(1, 16), (41, 56)]},
    "PTYFC_task###": {"hippocampus": [(1, 8), (33, 48)]},
    "PTYFK_task###": {"hippocampus": [(1, 16), (25, 40)]},
}

PATIENT_ID = _args.patient_id
MAT_PATH = _args.mat_path
REGION_RANGES = REGION_RANGES_BY_PATIENT[PATIENT_ID]
TARGET_WORD = _args.word
OUT_SUFFIX = _args.out_suffix
MIN_RATE_HZ = _args.min_rate_hz
FORCE_UNIT = _args.unit

PRE_MS, POST_MS = 500, 800     # window around word onset (for unit selection / trial extraction)
BIN_MS = 20
SMOOTH_BINS = 3                # boxcar smoothing width (bins) for the mean-rate line
BASELINE_WINDOW = (-500, -150) # ms, for onset-locked modulation scoring
RESPONSE_WINDOW = (0, 300)     # ms, for onset-locked modulation scoring

RED = "#B2182B"    # speaking
BLUE = "#3355CC"   # listening

OUT_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/6_figures"


def get_word_onsets(patient_ID, target_word):
    d = sr.spike_dir_for(patient_ID)
    path = sr._regress_dur_path(d)
    df = pd.read_excel(path)
    wcol = next(c for c in ("CleanedWord", "CollapsedWord", "AllWords") if c in df.columns)
    words = df[wcol].apply(lambda w: re.sub(r"[^a-z]", "", str(w).lower().strip()))
    assign, mask_self, mask_other, dir_membership, n = sr.load_speaker_assignment(d)
    hit = words == target_word
    onsets_self = df.loc[hit & mask_self, "onset"].to_numpy(dtype=np.float64)
    onsets_other = df.loc[hit & mask_other, "onset"].to_numpy(dtype=np.float64)
    return onsets_self, onsets_other


def build_trials(spikes_unit, onsets, pre_ms, post_ms):
    """spikes_unit: 1D array, one row per ms. Returns [n_trials x (pre+post)] binary matrix."""
    n_t = len(spikes_unit)
    trials = []
    for onset in onsets:
        c = int(round(onset))
        lo, hi = c - pre_ms, c + post_ms
        if lo < 0 or hi > n_t:
            continue
        trials.append(spikes_unit[lo:hi])
    return np.array(trials) if trials else np.zeros((0, pre_ms + post_ms))


def bin_rate(trials, bin_ms, pre_ms):
    """trials: [n_trials x n_ms]. Returns bin_centers_ms, mean_rate_hz, sem_rate_hz."""
    n_trials, n_ms = trials.shape
    n_bins = n_ms // bin_ms
    trimmed = trials[:, :n_bins * bin_ms].reshape(n_trials, n_bins, bin_ms)
    counts = trimmed.sum(axis=2)                 # spikes per bin, per trial
    rate = counts / (bin_ms / 1000.0)             # spikes/sec, per trial per bin
    mean_rate = rate.mean(axis=0)
    sem_rate = rate.std(axis=0, ddof=1) / np.sqrt(n_trials)
    centers = np.arange(n_bins) * bin_ms - pre_ms + bin_ms / 2
    return centers, mean_rate, sem_rate


def smooth(x, w):
    if w <= 1:
        return x
    kernel = np.ones(w) / w
    return np.convolve(x, kernel, mode="same")


def main():
    print(f"Loading raw spikes for {PATIENT_ID}...")
    spikes, qual, chan = load_mat_data(MAT_PATH)
    region_cells = get_cells_by_region(chan, qual, REGION_RANGES)
    hpc_idx = region_cells["hippocampus"]
    if MIN_RATE_HZ > 0:
        overall_rate = spikes[:, hpc_idx].mean(axis=0) * 1000
        hpc_idx = [u for u, r in zip(hpc_idx, overall_rate) if r >= MIN_RATE_HZ]
    print(f"  {len(hpc_idx)} good-quality hippocampal units (min_rate_hz={MIN_RATE_HZ}), spikes matrix shape={spikes.shape}")

    onsets_self, onsets_other = get_word_onsets(PATIENT_ID, TARGET_WORD)
    print(f"  word '{TARGET_WORD}': {len(onsets_self)} speaking trials, {len(onsets_other)} listening trials")

    # pick the hippocampal unit with the strongest ONSET-LOCKED phasic response
    # (response-window rate vs baseline-window rate, z-scored by the trial-to-trial
    # variability of that contrast) - unlike a raw peak-to-baseline score, this
    # specifically rewards a real word-locked transient rather than a unit that's
    # just tonically higher/lower overall in one condition vs the other. Also
    # reports the correlation between the two conditions' smoothed traces, to
    # flag units whose "modulation" is really just shared slow-state drift.
    best_unit, best_score, best_abs_score = None, 0.0, -1.0
    unit_trials_cache = {}
    unit_diagnostics = {}
    scan_units = [FORCE_UNIT] if FORCE_UNIT is not None else hpc_idx
    for u in scan_units:
        tr_self = build_trials(spikes[:, u], onsets_self, PRE_MS, POST_MS)
        tr_other = build_trials(spikes[:, u], onsets_other, PRE_MS, POST_MS)
        if len(tr_self) < 20 or len(tr_other) < 20:
            continue
        tr_all = np.concatenate([tr_self, tr_other], axis=0)

        base_lo, base_hi = BASELINE_WINDOW[0] + PRE_MS, BASELINE_WINDOW[1] + PRE_MS
        resp_lo, resp_hi = RESPONSE_WINDOW[0] + PRE_MS, RESPONSE_WINDOW[1] + PRE_MS
        base_rate = tr_all[:, base_lo:base_hi].mean(axis=1) * 1000
        resp_rate = tr_all[:, resp_lo:resp_hi].mean(axis=1) * 1000
        diff = resp_rate - base_rate
        score = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)) + 1e-9)  # paired t-like stat

        unit_trials_cache[u] = (tr_self, tr_other)
        unit_diagnostics[u] = score
        if abs(score) > best_abs_score:
            best_abs_score, best_score, best_unit = abs(score), score, u

    print(f"  selected unit (channel index) {best_unit}, onset-locked modulation t={best_score:.2f}")
    tr_self, tr_other = unit_trials_cache[best_unit]

    c_self, mean_self, _ = bin_rate(tr_self, BIN_MS, PRE_MS)
    c_other, mean_other, _ = bin_rate(tr_other, BIN_MS, PRE_MS)
    trace_corr = np.corrcoef(smooth(mean_self, SMOOTH_BINS), smooth(mean_other, SMOOTH_BINS))[0, 1]
    print(f"  speaking-vs-listening trace correlation (shape similarity): r={trace_corr:.3f}")

    # compact reference-style layout, but speaking+listening combined back
    # into one panel (red/blue overlay), matching the "pt.NN neuronNN" figure's
    # tight -50..+300ms window / corner title / dense raster / "Hz" corner label.
    PF = _args.podcast_format
    DISPLAY_PRE, DISPLAY_POST = (-50, 350) if PF else (-50, 300)

    fig, (ax_psth, ax_raster) = plt.subplots(
        2, 1, figsize=(4.4, 3.2) if PF else (3.0, 3.2), sharex=True,
        gridspec_kw={"height_ratios": [1, 1.3] if PF else [1.4, 1.6], "hspace": 0.08}
    )
    if PF:
        fig.patch.set_visible(False)

    for tr, color, label in ((tr_self, RED, "speaking"), (tr_other, BLUE, "listening")):
        centers, mean_rate, sem_rate = bin_rate(tr, BIN_MS, PRE_MS)
        mean_s = smooth(mean_rate, SMOOTH_BINS)
        sem_s = smooth(sem_rate, SMOOTH_BINS)
        ax_psth.plot(centers, mean_s, color=color, lw=1.3, label=f"{label} (n={tr.shape[0]})")
        ax_psth.fill_between(centers, mean_s - sem_s, mean_s + sem_s, color=color, alpha=0.3, linewidth=0)

    ax_psth.axvline(0, color="k", linestyle="--", linewidth=0.9)
    ax_psth.set_xlim(DISPLAY_PRE, DISPLAY_POST)
    ax_psth.set_ylim(0, None)
    ax_psth.text(0.03, 0.95, f"{PATIENT_ID.split('_')[0]}, unit {best_unit}",
                 transform=ax_psth.transAxes, ha="left", va="top", fontsize=6.5)
    ax_psth.legend(fontsize=6, loc="lower right", frameon=False, handlelength=1.2)
    ax_psth.spines["top"].set_visible(False)
    ax_psth.spines["right"].set_visible(False)
    ax_psth.tick_params(labelsize=7)
    ax_psth.set_ylabel("firing rate", fontsize=8)
    ax_psth.text(0.0, 1.08, "Hz", transform=ax_psth.transAxes, fontsize=7, ha="left")

    row = 0
    for tr, color in ((tr_self, RED), (tr_other, BLUE)):
        for trial in tr:
            spike_ms = np.nonzero(trial)[0] - PRE_MS
            spike_ms = spike_ms[(spike_ms >= DISPLAY_PRE) & (spike_ms <= DISPLAY_POST)]
            ax_raster.scatter(spike_ms, np.full_like(spike_ms, row, dtype=float),
                               s=0.8, color=color, marker="|", linewidths=0.5)
            row += 1
        row += 3  # gap between conditions

    ax_raster.axvline(0, color="k", linestyle="--", linewidth=0.9)
    ax_raster.set_xlim(DISPLAY_PRE, DISPLAY_POST)
    ax_raster.set_ylim(-1, row)
    ax_raster.set_xlabel("time from word onset (ms)", fontsize=7.5)
    ax_raster.tick_params(labelsize=7)
    ax_raster.set_yticks([])
    ax_raster.set_ylabel("words", fontsize=8)
    ax_raster.spines["top"].set_visible(False)
    ax_raster.spines["right"].set_visible(False)

    if PF:
        # podcast-panel styling: same label sizes, corner unit label, "firing rate (Hz)" / "trial", no title
        for t in list(ax_psth.texts):
            t.remove()
        ax_psth.text(0.97, 0.06, f"pt. {PATIENT_ID.split('_')[0][2:]} neuron {best_unit}", transform=ax_psth.transAxes,
                     ha="right", color="#1F3A93", fontsize=10)
        ax_psth.set_ylabel("firing rate (Hz)", fontsize=10); ax_raster.set_ylabel("trial", fontsize=10)
        ax_raster.set_xlabel("time from word onset (ms)", fontsize=10)
        ax_psth.tick_params(labelsize=10); ax_raster.tick_params(labelsize=10)
        ax_psth.legend(fontsize=7, loc="upper right", frameon=False, handlelength=1.2)
        fig.subplots_adjust(left=0.17, right=0.95, top=0.97, bottom=0.15)
    else:
        fig.suptitle(f'{PATIENT_ID}, hippocampal unit {best_unit} — word "{TARGET_WORD}"', fontsize=8.5, y=1.02)

    out_name = f"convo_psth_speaking_vs_listening{OUT_SUFFIX}"
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        if _args.podcast_format:
            fig.savefig(os.path.join(OUT_DIR, f"{out_name}.{ext}"), transparent=True, **kw)
        else:
            fig.savefig(os.path.join(OUT_DIR, f"{out_name}.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"Saved {out_name}.{{png,pdf,svg}} to {OUT_DIR}")


if __name__ == "__main__":
    main()
