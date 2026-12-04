"""
Adds YFP to the Fig. 1d recipe (reproduce_fig1d_franch.py). YFP's podcast (task###) and Jabberwocky (task###) are separate
recordings, sorted separately, so units must be matched across sorts:
  waveform : within each channel, one-to-one assignment on mean-waveform correlation (best lag); pairs kept at r >= R_MIN.
             Calibration: correlation of each podcast unit with its best Jabberwocky unit on a DIFFERENT channel.
  channel  : all units on a channel summed in each sort (no unit matching); one observation per channel shared by both sorts.
Rates: James's bundles (wordFR_duration80msDelay, published window convention). Words clusters 1-9, all Jabberwocky rows.
Sort differences can themselves change rates, so results are compared with and without YFP.

Usage: python3 -u word_nonword/add_yfp_fig1d.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon, spearmanr

import reproduce_fig1d_franch as RF

B = "/mnt/labworlds/Hayden/Hayden_Lab/Anilu/Podcast_Jabberwocky_WordSpikes_20260902/YFP_bundles/"
L = "/mnt/labworlds/Hayden/Hayden_Lab/languageStuff/ptYFP/offlineSorted161/ptYFP_task###Podcast_spikes.mat"
JS = os.path.join(RF.R, "Jabberwocky", "ptYFP_task###_spikes.mat")
R_MIN = 0.95


def spike_file(path):
    with h5py.File(path) as h:
        wf = h["waveform"][:]
        chan = h["chan"][:].ravel()
        jc = h["spikes/jc"][:] if "spikes" in h else None
        n_spikes = None
        if jc is not None and "spikes/ir" in h:
            ir = h["spikes/ir"][:]
    return wf.T if wf.shape[0] != 64 else wf, chan, ir


def waveforms(units, path, label):
    """mean waveform per bundle unit, located in the sort's spike file by whole-session spike count + channel."""
    wf, chan, ir = spike_file(path)
    wf = wf if wf.shape[1] == len(chan) else wf.T
    # time x units matrices are stored as columns = time, rows = units
    counts = np.bincount(ir.astype(int), minlength=len(chan))
    out, n_ok = [], 0
    for _, u in units.iterrows():
        hit = np.where((counts == u.n_spikes_whole_session) & (chan == u.chan_in_spikes_mat))[0]
        if len(hit) == 1:
            out.append(wf[:, hit[0]]); n_ok += 1
        else:
            out.append(np.full(wf.shape[0], np.nan))
    print(f"  {label}: located {n_ok}/{len(units)} units in spike file ({len(chan)} units, waveform {wf.shape})")
    return np.array(out)


def wcorr(a, b):
    """Best correlation sliding the shorter mean waveform along the longer (sorts saved 48 vs 64 samples)."""
    a, b = (a, b) if len(a) <= len(b) else (b, a)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return np.nan
    return max(np.corrcoef(a, b[k:k + len(a)])[0, 1] for k in range(len(b) - len(a) + 1))


def match_units(up, uj, wp, wj):
    rows = []
    for ch in sorted(set(up.br_channel_in_ns5) & set(uj.br_channel_in_ns5)):
        a, b = up.index[up.br_channel_in_ns5 == ch].values, uj.index[uj.br_channel_in_ns5 == ch].values
        C = np.array([[wcorr(wp[i], wj[j]) for j in b] for i in a])
        C = np.nan_to_num(C, nan=-1)
        r, c = linear_sum_assignment(-C)
        for i, j in zip(r, c):
            rows.append(dict(chan=ch, unit_pod=a[i], unit_jab=b[j], r=C[i, j], su_pod=up.quality[a[i]] == 5, su_jab=uj.quality[b[j]] == 5,
                             amp_ratio=np.ptp(wp[a[i]]) / max(np.ptp(wj[b[j]]), 1e-9)))
    return pd.DataFrame(rows)


def stat(lab, d):
    for sel, s in (("uncorrected", d[d.p < .05]), ("FDR", d[d.q < .05])):
        print(f"  {lab:40s} {sel:11s} n={len(s):3d}/{len(d):3d}  {s.rate_word.mean():6.2f} vs {s.rate_nonword.mean():6.2f}  "
              f"higher words/non-words {int((s.rate_word > s.rate_nonword).sum()):3d}/{int((s.rate_word < s.rate_nonword).sum()):3d}  P {wilcoxon(s.rate_word, s.rate_nonword).pvalue:.3g}")


def main():
    mask, _ = RF.critical_mask()
    data = RF.DC.load()
    P, J = sio.loadmat(B + "PTYFP_podcast.mat"), sio.loadmat(B + "PTYFP_jabberwocky.mat")
    up, uj = pd.read_csv(B + "PTYFP_podcast_units.csv"), pd.read_csv(B + "PTYFP_jabberwocky_units.csv")
    WP, WJ = P["wordFR_duration80msDelay"].astype(float), J["wordFR_duration80msDelay"].astype(float)
    up, uj = up[up.region_lab == "HPC"], uj[uj.region_lab == "HPC"]
    print(f"HPC units: podcast {len(up)}, Jabberwocky {len(uj)}; channels {up.br_channel_in_ns5.nunique()}, {uj.br_channel_in_ns5.nunique()}, "
          f"shared {len(set(up.br_channel_in_ns5) & set(uj.br_channel_in_ns5))}")

    # channel level
    rows = []
    for ch in sorted(set(up.br_channel_in_ns5) & set(uj.br_channel_in_ns5)):
        rows.append((ch, WP[:, up.index[up.br_channel_in_ns5 == ch]].sum(1), WJ[:, uj.index[uj.br_channel_in_ns5 == ch]].sum(1)))
    rp, rj = np.array([r[1].mean() for r in rows]), np.array([r[2].mean() for r in rows])
    print(f"channel rate, podcast vs Jabberwocky (all rows): total {rp.sum():.1f} vs {rj.sum():.1f}; median ratio {np.median(rp / np.maximum(rj, 1e-9)):.2f} "
          f"IQR {np.round(np.percentile(rp / np.maximum(rj, 1e-9), [25, 75]), 2)}; Spearman {spearmanr(rp, rj)[0]:.2f}")

    base = RF.table(data, RF.C4 + ["YFK", "YFX"], mask)
    print("\nwithout YFP:")
    stat("6 patients", base)
    data["YFPch"] = dict(W=np.column_stack([r[1] for r in rows]), N=np.column_stack([r[2] for r in rows]))
    print("\nchannel-level YFP:")
    ch = RF.table({"YFPch": data["YFPch"]}, ["YFPch"], mask)
    stat("YFP channels only", ch)
    ch7 = RF.table(data, RF.C4 + ["YFK", "YFX", "YFPch"], mask)
    stat("6 patients + YFP channels", ch7)

    print("\nwaveform matching:")
    try:
        wp, wj = waveforms(up, L, "podcast sort"), waveforms(uj, JS, "Jabberwocky sort")
    except Exception as e:
        print("  waveforms unavailable:", type(e).__name__, e)
        return
    wpd = {i: wp[k] for k, i in enumerate(up.index)}
    wjd = {i: wj[k] for k, i in enumerate(uj.index)}
    m = match_units(up, uj, wpd, wjd)
    null = []
    for i in up.index:
        o = [wcorr(wpd[i], wjd[j]) for j in uj.index if uj.br_channel_in_ns5[j] != up.br_channel_in_ns5[i]]
        o = np.array(o)[np.isfinite(o)]
        if len(o):
            null.append(o.max())
    print(f"  same-channel best-match r: median {m.r.median():.3f}, >= {R_MIN}: {int((m.r >= R_MIN).sum())}/{len(m)}; other-channel best r: median {np.median(null):.3f}, 95th {np.percentile(null, 95):.3f}; "
          f"amplitude ratio median {m.amp_ratio.median():.2f}; SU in both {int((m.su_pod & m.su_jab).sum())}")
    m.to_csv(os.path.join(RF.OUT, "yfp_unit_matches.csv"), index=False)
    rng = np.random.default_rng(0)
    other = [wcorr(wpd[a], wjd[rng.choice(uj.index[uj.br_channel_in_ns5 != up.br_channel_in_ns5[a]].values)]) for a in up.index for _ in range(20)]
    print(f"  fair baseline, random other-channel pair: median r {np.nanmedian(other):.3f}, 95th {np.nanpercentile(other, 95):.3f}; pairs at or above 0.95: {int((m.r >= R_MIN).sum())}")
    pr, jr = WP[:, m.unit_pod.values].mean(0), WJ[:, m.unit_jab.values].mean(0)
    print(f"  matched pairs' mean rates: Spearman {spearmanr(pr, jr)[0]:.2f}, median |diff| {np.median(np.abs(pr - jr)):.2f} sp/s; same-sort patients for comparison:")
    for k in ("YFD", "YFF", "YFI", "YFK", "YFX"):
        a, b = np.nanmean(data[k]["W"], 0), np.nanmean(data[k]["N"], 0)
        print(f"    {k}: Spearman {spearmanr(a, b)[0]:.2f}, median |diff| {np.median(np.abs(a - b)):.2f}")
    data["YFP"] = dict(W=WP[:, m.unit_pod.values], N=WJ[:, m.unit_jab.values])
    print("\nbest-match YFP (all 27 pairs, identity NOT verified):")
    stat("YFP best-match only", RF.table(data, ["YFP"], mask))
    d7 = RF.table(data, RF.C4 + ["YFK", "YFX", "YFP"], mask)
    stat("6 patients + YFP best-match", d7)
    d7.to_csv(os.path.join(RF.OUT, "fig1d_franch_recipe_7patients_bestmatch.csv"), index=False)
    print("  by patient, uncorrected (higher for words/total):", {k: f"{int((g.rate_word > g.rate_nonword).sum())}/{len(g)}" for k, g in d7[d7.p < .05].groupby("patient")})
    print(f"  all {len(d7)} neurons, no selection: {d7.rate_word.mean():.2f} vs {d7.rate_nonword.mean():.2f}, higher words {int((d7.rate_word > d7.rate_nonword).sum())}/{len(d7)}, P {wilcoxon(d7.rate_word, d7.rate_nonword).pvalue:.3g}")
    for tag, x in (("uncorrected", d7[d7.p < .05]), ("FDR", d7[d7.q < .05])):
        RF.DC.plot(x, os.path.join(RF.FIG, f"fig1d_franch_recipe_7patients_YFPbestmatch_{tag}"))
    print("saved 6_figures/fig1d_franch_recipe_7patients_YFPbestmatch_*")


if __name__ == "__main__":
    main()
