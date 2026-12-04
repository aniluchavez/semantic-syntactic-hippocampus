"""
Words vs Jabberwocky with fixed spike-count windows, computed from spikes: 6 same-session patients, 203 hippocampal neurons.
Windows: variable [onset+80, offset+120] (for comparison), fixed [onset+80, onset+330] and [onset+80, onset+580].
Comparisons as word_nonword_function_control.py: all / content vs non-words / function vs function (control).
Per neuron tie-corrected rank-sum, BH-FDR; signed-rank across all neurons; linear SVM per patient (same n per class, 20 x 10-fold).
Usage: python3 -u word_nonword/word_nonword_fixed_windows.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon, false_discovery_control
from joblib import Parallel, delayed
import decode_word_vs_nonword as D
from word_nonword_function_control import dec

WINDOWS = {"variable": None, "fixed 250 ms": 250, "fixed 500 ms": 500}
CONTENT = {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}


def rate(cum, on, off, L):
    s = np.round(on + 80)
    e = np.round(off + 120) + 1 if L is None else s + L
    ok = np.isfinite(s) & np.isfinite(e) & (e > s) & (s >= 0) & (e < cum.shape[0])
    R = np.full((len(on), cum.shape[1]), np.nan)
    R[ok] = (cum[e[ok].astype(int)] - cum[s[ok].astype(int)]) / ((e[ok] - s[ok])[:, None] / 1000)
    return R


def main():
    F = pd.read_csv(os.path.join(D.ROOT, "features_noprunc.csv"))
    pc = F.pos.isin(CONTENT).values
    pats = {}
    for pid in D.PATIENTS:
        cfg = D.G.PATIENTS[pid]
        S, qual, chan = D.G.load_mat_data(os.path.join(D.JAB, cfg["mat"]))
        units = D.G.get_cells_by_region(chan, qual, {"hippocampus": cfg["hippocampus"]})["hippocampus"]
        sub = S[:, units]
        sub = sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub)
        cum = np.vstack([np.zeros((1, len(units))), np.cumsum(sub, 0)])
        pon, poff = D.podcast_times(pid)
        df = D.G.load_jabberwocky_timing(os.path.join(D.JAB, cfg["xlsx"]))
        o = D.G.CLOCK_OFFSET_MS.get(pid, 0.0)
        jon, joff = df["onset"].values.astype(float) + o, pd.to_numeric(df["offset"], errors="coerce").values + o
        meta = pd.read_csv(os.path.join(D.JAB, "SemSynEmbeds", pid, "npy_csv", "word_meta.csv")).drop_duplicates("src_word_row")
        pos = np.array([None] * len(df), dtype=object)
        pos[meta["src_word_row"].values] = meta["pos"].values
        jc = np.array([p is not None and p not in D.FUNCTION_POS for p in pos])
        jf = np.array([p in D.FUNCTION_POS for p in pos])
        pats[pid] = (cum, pon, poff, jon, joff, jc, jf, pos)
        print(f"{pid}: {len(units)} units, jab content {jc.sum()}, function {jf.sum()}", flush=True)
    for wname, L in WINDOWS.items():
        print(f"\n=== {wname} ===")
        res, dacc = {}, {k: [] for k in ("all", "content", "function")}
        for pid, (cum, pon, poff, jon, joff, jc, jf, pos) in pats.items():
            W, N = rate(cum, pon, poff, L), rate(cum, jon, joff, L)
            okw, okn = np.isfinite(W).all(1), np.isfinite(N).all(1)
            idx = {"all": (np.where(okw)[0], np.where(okn)[0]),
                   "content": (np.where(okw & pc)[0], np.where(okn & jc)[0]),
                   "function": (np.where(okw & ~pc)[0], np.where(okn & jf)[0])}
            n = min(min(len(a), len(b)) for a, b in idx.values())
            for k, (a, b) in idx.items():
                for u in range(W.shape[1]):
                    x, y = W[a, u], N[b, u]
                    p = mannwhitneyu(x, y, method="asymptotic", use_continuity=True).pvalue if (x.any() or y.any()) else 1.0
                    res.setdefault(k, []).append((x.mean(), y.mean(), 1.0 if np.isnan(p) else p))
                dacc[k].append(np.mean(Parallel(n_jobs=16)(delayed(dec)(W[a], N[b], n, s) for s in range(20))))
        for k in res:
            r = np.array(res[k])
            q = false_discovery_control(r[:, 2], method="bh")
            s = q < .05
            print(f"{k:9s} sig {s.sum()}/{len(r)}, higher words {(s & (r[:, 0] > r[:, 1])).sum()}, higher Jab {(s & (r[:, 0] < r[:, 1])).sum()}, "
                  f"mean {r[:, 0].mean():.2f} vs {r[:, 1].mean():.2f}, signed-rank P {wilcoxon(r[:, 0], r[:, 1]).pvalue:.3g}, "
                  f"decoding {100 * np.mean(dacc[k]):.1f} +- {100 * np.std(dacc[k], ddof=1) / np.sqrt(len(dacc[k])):.1f}% "
                  f"{np.round(100 * np.array(dacc[k]), 1).tolist()}", flush=True)
        d = np.array(dacc["content"]) - np.array(dacc["function"])
        print(f"content - function decoding: {100 * d.mean():.1f} points, {(d > 0).sum()}/6 patients positive, signed-rank P {wilcoxon(d).pvalue:.3g}")


if __name__ == "__main__":
    main()
