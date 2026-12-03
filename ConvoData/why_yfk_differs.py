"""
Diagnostics for why YFK lacks the words > non-words direction, compared with the other same-session patients.
Spikes: Jabberwocky/pt*_spikes.mat, hippocampal units as generate_jabberwocky_windows. Rate window [onset+80, offset+80] ms.
Words: clusters 1-9; non-words: all Jabberwocky rows.

(A) timing: stimulus structure vs YFF, block positions.
(B) decomposition per neuron: (words - non-words) = block shift + word-locked part
      block shift  = continuous rate over whole podcast block - over whole Jabberwocky block (no word locking)
      word-locked  = (word rate - podcast block rate) - (non-word rate - Jabberwocky block rate)
(C) stability: population rate per minute, within-block slopes, change across the gap.
(D) units: quality labels, rate distribution.
(E) word-class and duration sensitivity within blocks: clusters 1-9 vs 10-11 within podcast; rate vs duration.

Usage: python3 -u why_yfk_differs.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr, binomtest

import reproduce_fig1d_franch as RF
from word_vs_nonword_drift_null import times, PIDS

D = RF.M.Cmb.D


def block_rate(c, a, b):
    i, j = int(round(a)), int(round(b))
    return (c[j] - c[i]) / ((j - i) / 1000.0)


def main():
    mask, cl = RF.critical_mask()
    ref_pon, ref_poff, ref_jon, ref_joff = times("YFF")
    rows, summ = [], []
    print("(A) TIMING relative to YFF")
    for pt, pid in PIDS.items():
        pon, poff, jon, joff = times(pt)
        n = min(len(jon), len(ref_jon))
        ioi = np.diff(jon[:n]) - np.diff(ref_jon[:n]) if pt not in ("YFD", "YFX") else np.array([np.nan])
        print(f"  {pt}: podcast {np.nanmin(pon) / 6e4:.1f}-{np.nanmax(poff) / 6e4:.1f} min, Jabberwocky {np.nanmin(jon) / 6e4:.1f}-{np.nanmax(joff) / 6e4:.1f} min, "
              f"podcast onset offset vs YFF SD {np.nanstd(pon - ref_pon):.1f} ms, Jabberwocky IOI diff median |.| {np.nanmedian(np.abs(ioi)):.2f} ms")
    print("\n(B-D) per patient")
    for pt, pid in PIDS.items():
        cfg = D.G.PATIENTS[pid]
        S, qual, chan = D.G.load_mat_data(os.path.join(D.JAB, cfg["mat"]))
        units = D.G.get_cells_by_region(chan, qual, {"hippocampus": cfg["hippocampus"]})["hippocampus"]
        pon, poff, jon, joff = times(pt)
        x = S[:, units]
        x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
        c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
        D.START, D.END = 80.0, 80.0
        W, N = D.rates(S, units, pon, poff), D.rates(S, units, jon, joff)
        Rp = block_rate(c, np.nanmin(pon), np.nanmax(poff))
        Rj = block_rate(c, np.nanmin(jon), np.nanmax(joff))
        Rg = block_rate(c, np.nanmax(poff), np.nanmin(jon))
        ws = np.nanmean(W[mask], 0)
        ns = np.nanmean(N, 0)
        fw = np.nanmean(W[np.isin(cl, [10, 11])], 0)
        total, step, locked = ws - ns, Rp - Rj, (ws - Rp) - (ns - Rj)
        q = np.asarray(qual).ravel()[units]
        for u in range(len(units)):
            rows.append(dict(patient=pt, unit=u, total=total[u], block=step[u], locked=locked[u], Rp=Rp[u], Rj=Rj[u], Rgap=Rg[u], quality=q[u],
                             within_podcast_class=ws[u] - fw[u]))
        # minute-binned population
        m = x.shape[0] // 60000
        pm = x[:m * 60000].reshape(m, 60000, x.shape[1]).sum(1) / 60.0
        tm = np.arange(m) + .5
        keep = x.mean(0) * 1000 >= 1
        pop = pm[:, keep].mean(1)
        ip = (tm > np.nanmin(pon) / 6e4) & (tm < np.nanmax(poff) / 6e4)
        ij = (tm > np.nanmin(jon) / 6e4) & (tm < np.nanmax(joff) / 6e4)
        sp, sj = np.polyfit(tm[ip], pop[ip], 1)[0] * 10, np.polyfit(tm[ij], pop[ij], 1)[0] * 10
        pe, js = np.nanmax(poff), np.nanmin(jon)
        last5, first5 = block_rate(c, pe - 3e5, pe)[keep].mean(), block_rate(c, js, js + 3e5)[keep].mean()
        # per-neuron rate stability: fraction with >25% change between first and last third of the session
        thirds = np.array_split(pm[:, keep], 3)
        cv_unit = np.median(pm[:, keep].std(0) / np.maximum(pm[:, keep].mean(0), 1e-9))
        r_units = np.corrcoef(pm[ip | ij][:, keep].T)
        np.fill_diagonal(r_units, np.nan)
        # noise correlation of slow fluctuations; rate vs duration
        dW = poff - pon
        ok = np.isfinite(dW) & np.isfinite(W).all(1) & mask
        rd = np.median([spearmanr(dW[ok], W[ok, u])[0] for u in np.where(keep)[0]])
        summ.append(dict(patient=pt, units=len(units), kept=int(keep.sum()), pop_slope_podcast=sp, pop_slope_jab=sj, last5=last5, first5=first5,
                         gap_rate=Rg[keep].mean(), Rp=Rp[keep].mean(), Rj=Rj[keep].mean(), unit_CV=cv_unit, slow_corr=np.nanmedian(r_units), rate_dur_rho=rd,
                         median_rate=np.median(x.mean(0) * 1000), frac_lt1=np.mean(x.mean(0) * 1000 < 1), frac_gt20=np.mean(x.mean(0) * 1000 > 20)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RF.OUT, "why_yfk_decomposition.csv"), index=False)
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    print("\nDECOMPOSITION (sp/s, means across neurons; P = signed-rank vs 0; n+ = neurons > 0)")
    def line(lab, g):
        out = f"  {lab:7s} n={len(g):3d}"
        for k in ("total", "block", "locked"):
            out += f" | {k} {g[k].mean():+.3f} (median {g[k].median():+.3f}, n+ {int((g[k] > 0).sum())}, P {wilcoxon(g[k]).pvalue:.2g})"
        print(out + f" | rho(total,block) {spearmanr(g.total, g.block)[0]:+.2f}")
    for pt in PIDS:
        line(pt, df[df.patient == pt])
    line("others", df[df.patient != "YFK"])
    print("\nWITHIN-PODCAST clusters 1-9 minus clusters 10-11 (no block change involved)")
    for pt in PIDS:
        g = df[df.patient == pt]
        print(f"  {pt}: mean {g.within_podcast_class.mean():+.3f}, n+ {int((g.within_podcast_class > 0).sum())}/{len(g)}, P {wilcoxon(g.within_podcast_class).pvalue:.2g}")
    print("\nQUALITY labels by patient:")
    print(pd.crosstab(df.patient, df.quality))
    print("\nby quality, total diff:")
    print(df.groupby(["patient", "quality"]).total.agg(["size", "mean", "median"]).round(3).to_string())


if __name__ == "__main__":
    main()
