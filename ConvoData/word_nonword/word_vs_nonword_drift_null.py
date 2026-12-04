"""
Drift null for the Fig. 1d recipe (reproduce_fig1d_franch.py). Within each patient, compares an early podcast block
with a late podcast block matched to the Jabberwocky block's length and separated from the early block by the same gap
as podcast -> Jabberwocky. Both blocks are real words, so any difference reflects time in session (drift), not word type.

  drift_pure  : early clusters 1-9 vs late clusters 1-9
  actual      : clusters 1-9 vs all Jabberwocky rows (the recipe)
Tie-corrected rank-sum per neuron; signed-rank across neurons selected at uncorrected p < .05.
"Words higher" for the drift null means early > late, matching the podcast-before-Jabberwocky order.

Usage: python3 -u word_nonword/word_vs_nonword_drift_null.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import mannwhitneyu, wilcoxon, spearmanr

import reproduce_fig1d_franch as RF

D = RF.M.Cmb.D
PIDS = {"YFD": "PTYFD_task###", "YFF": "PTYFF_task###", "YFG": "PTYFG_task###", "YFI": "PTYFI_task###", "YFK": "PTYFK_task###", "YFX": "PTYFX_task###"}


def times(pt):
    pid = PIDS[pt]
    if pt == "YFX":
        p = pd.read_csv(os.path.join(RF.M.Cmb.YFX_TS, "PTYFX_podcast_onset_offset_recordingclock.csv"))
        j = pd.read_csv(os.path.join(RF.M.Cmb.YFX_TS, "PTYFX_jabberwocky_onset_offset_recordingclock.csv"))
        return p.onset_ms.values, p.offset_ms.values, j.onset_ms.values, j.offset_ms.values
    pon, poff = D.podcast_times(pid)
    df = D.G.load_jabberwocky_timing(os.path.join(D.JAB, D.G.PATIENTS[pid]["xlsx"]))
    return pon, poff, df["onset"].values.astype(float), pd.to_numeric(df["offset"], errors="coerce").values


def compare(A, B, pt, kind):
    rows = []
    for u in range(A.shape[1]):
        a, b = A[:, u][np.isfinite(A[:, u])], B[:, u][np.isfinite(B[:, u])]
        rows.append(dict(patient=pt, unit=u, kind=kind, first=a.mean(), second=b.mean(),
                         p=mannwhitneyu(a, b, alternative="two-sided", method="asymptotic", use_continuity=True).pvalue))
    return rows


def report(lab, x):
    s = x[x.p < .05]
    up, dn = int((s["first"] > s["second"]).sum()), int((s["first"] < s["second"]).sum())
    P = wilcoxon(s["first"], s["second"]).pvalue if len(s) > 5 else np.nan
    print(f"{lab:26s} sig {len(s):3d}/{len(x):3d} ({100 * len(s) / len(x):3.0f}%)  higher first/second {up:3d}/{dn:3d}  "
          f"{s['first'].mean():6.2f} vs {s['second'].mean():6.2f}  signed-rank P {P:.3g}")


def main():
    mask, _ = RF.critical_mask()
    data = RF.DC.load()
    rows = []
    for pt in PIDS:
        d = data[pt]
        pon, poff, jon, joff = times(pt)
        j_len, gap = np.nanmax(joff) - np.nanmin(jon), np.nanmin(jon) - np.nanmax(poff)
        late0 = np.nanmax(poff) - j_len
        early = mask & (poff <= late0 - max(gap, 0))
        late = mask & (pon >= late0)
        print(f"{pt}: Jabberwocky {j_len / 6e4:.1f} min, gap {gap / 1e3:.0f} s | early words {int(early.sum())}, late words {int(late.sum())}, actual words {int(mask.sum())}, Jabberwocky rows {len(d['N'])}")
        rows += compare(d["W"][early], d["W"][late], pt, "drift_pure")
        rows += compare(d["W"][mask], d["N"], pt, "actual")
    df = pd.DataFrame(rows)
    df["p"] = df["p"].fillna(1.0)
    df.to_csv(os.path.join(RF.OUT, "word_vs_nonword_drift_null.csv"), index=False)
    print("\nexpected by chance at p < .05: 5% of neurons, split evenly\n")
    for kind, title in (("actual", "ACTUAL (clusters 1-9 vs Jabberwocky): first = words"), ("drift_pure", "DRIFT NULL (early vs late podcast, all real words): first = early")):
        print(title)
        x = df[df.kind == kind]
        for pt in PIDS:
            report(pt, x[x.patient == pt])
        report("4 patients", x[x.patient.isin(RF.C4)])
        report("all 6", x)
        print()
    a, b = df[df.kind == "actual"], df[df.kind == "drift_pure"]
    print("per-neuron shift, |log ratio|-free: Spearman(actual diff, drift diff):")
    for pt in list(PIDS) + ["all"]:
        i = (a.patient == pt).values if pt != "all" else np.ones(len(a), bool)
        da, db = (a["first"] - a["second"]).values[i], (b["first"] - b["second"]).values[i]
        print(f"  {pt}: rho {spearmanr(da, db)[0]:+.2f}, median |diff| actual {np.median(np.abs(da)):.2f}, drift {np.median(np.abs(db)):.2f} sp/s")


if __name__ == "__main__":
    main()
