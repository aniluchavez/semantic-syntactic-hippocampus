"""
Content words vs non-words (content rows not in podcast vocabulary), 6 patients, 208 neurons, relaxed duration matching.
Grid: bin width (ms) x k (up to k words per non-word within a bin). k = 1 is equal n. 20 seeds, median.
Tie-corrected rank-sum, BH-FDR across 208; signed-rank on significant neurons and on all neurons.
Usage: python3 -u word_nonword/word_nonword_relaxed_matching.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon, false_discovery_control
from joblib import Parallel, delayed
import word_vs_nonword_duration_control as DC
from word_nonword_vocab_nonwords import setup
from word_nonword_matched_test import PTS

GRID = [(20, 1), (40, 1), (60, 1), (100, 1), (200, 1), (20, 2), (40, 2), (60, 2), (20, 3), (40, 3), (60, 3), (100, 3), (20, 4), (40, 4)]


def draw(d, iw, ij, width, k, rng):
    bw, bj = (d["dW"][iw] // width).astype(int), (d["dN"][ij] // width).astype(int)
    kw, kj = [], []
    for b in np.intersect1d(bw, bj):
        a, c = iw[bw == b], ij[bj == b]
        nj = min(len(c), len(a))
        nw = min(len(a), k * nj)
        kw.append(rng.choice(a, nw, replace=False)); kj.append(rng.choice(c, nj, replace=False))
    return np.concatenate(kw), np.concatenate(kj)


def run(data, mask, width, k, seed):
    rng = np.random.default_rng(seed)
    rows, nws, njs, dws, djs = [], [], [], [], []
    for pt in PTS:
        d = data[pt]
        iw, ij = DC.rows_for(d, mask, "content")
        kw, kj = draw(d, iw, ij, width, k, rng)
        nws.append(len(kw)); njs.append(len(kj)); dws.append(d["dW"][kw].mean()); djs.append(d["dN"][kj].mean())
        for u in range(d["W"].shape[1]):
            a, b = d["W"][kw, u], d["N"][kj, u]
            p = mannwhitneyu(a, b, method="asymptotic", use_continuity=True).pvalue if (a.any() or b.any()) else 1.0
            rows.append((a.mean(), b.mean(), 1.0 if np.isnan(p) else p))
    x = pd.DataFrame(rows, columns=["w", "n", "p"])
    q = false_discovery_control(x.p.values, method="bh")
    s = x[q < .05]
    return (np.median(nws), np.median(njs), np.mean(dws), np.mean(djs), len(s), (s.w > s.n).sum(), (s.w < s.n).sum(), s.w.mean(), s.n.mean(),
            wilcoxon(s.w, s.n).pvalue, x.w.mean(), x.n.mean(), wilcoxon(x.w, x.n).pvalue, (x.w > x.n).sum())


def main():
    F, content, crit, data, inv = setup()
    from decode_word_vs_nonword_franch import KEEP
    nw = {p: {**data[p], "jc": data[p]["jc"] & ~(inv if len(data[p]["N"]) == 1890 else inv[KEEP])} for p in PTS}
    out = []
    print("bin k | n words/non-words | dur ms | sig, words/non | selected sp/s, P [range] | all sp/s, P [range], words higher")
    for width, k in GRID:
        r = np.array(Parallel(n_jobs=20)(delayed(run)(nw, content, width, k, s) for s in range(20)), float)
        m = np.median(r, 0)
        out.append(dict(zip("bin k n_w n_n dur_w dur_n sig up dn sel_w sel_n P_sel P_sel_min P_sel_max all_w all_n P_all P_all_min P_all_max higher".split(),
                            [width, k, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], r[:, 9].min(), r[:, 9].max(), m[10], m[11], m[12], r[:, 12].min(), r[:, 12].max(), m[13]])))
        print(f"{width:3d} {k} | {m[0]:.0f}/{m[1]:.0f} | {m[2]:.0f}/{m[3]:.0f} | {m[4]:.0f}, {m[5]:.0f}/{m[6]:.0f} | {m[7]:.2f} vs {m[8]:.2f}, P {m[9]:.3g} [{r[:, 9].min():.2g}-{r[:, 9].max():.2g}] | "
              f"{m[10]:.2f} vs {m[11]:.2f}, P {m[12]:.3g} [{r[:, 12].min():.2g}-{r[:, 12].max():.2g}], {m[13]:.0f}/208", flush=True)
    pd.DataFrame(out).to_csv(DC.OUT + "/relaxed_matching_content_vs_vocab_nonwords.csv", index=False)


if __name__ == "__main__":
    main()
