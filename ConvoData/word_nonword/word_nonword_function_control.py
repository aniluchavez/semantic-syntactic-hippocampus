"""
Words vs Jabberwocky with function words kept or split, 6 patients / 208 neurons (rates as word_vs_nonword_duration_control.py).
  all       : all podcast words vs all Jabberwocky rows
  content   : podcast content words vs Jabberwocky non-words (content rows)
  function  : podcast function words vs Jabberwocky function words (real words in both = control)
Per neuron: tie-corrected rank-sum, BH-FDR. Across neurons: signed-rank on mean rates, all neurons.
Duration-matched rerun (20-ms bins, 5 seeds, median). Decoding: linear SVM, C = 1, per patient, all comparisons
subsampled to the same n per class within a patient, z-scored in training folds, 20 x 10-fold.
Usage: python3 -u word_nonword/word_nonword_function_control.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon, false_discovery_control
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed
import word_vs_nonword_duration_control as DC

PTS = ["YFD", "YFF", "YFG", "YFI", "YFK", "YFX"]
CONTENT = ["NOUN", "VERB", "ADJ", "ADV", "PROPN"]


def sets(d, content):
    n = len(d["N"])
    return {"all": (np.ones(len(d["W"]), bool), np.ones(n, bool)), "content": (content, d["jc"]), "function": (~content, ~d["jc"])}


def good(R, dur, m):
    return np.where(m & np.isfinite(R).all(1) & np.isfinite(dur) & (dur > 0))[0]


def stats(data, content, name, seed=None):
    rows = []
    for pt in PTS:
        d = data[pt]
        mw, mn = sets(d, content)[name]
        iw, ij = good(d["W"], d["dW"], mw), good(d["N"], d["dN"], mn)
        if seed is not None:
            iw, ij = DC.matched(d, iw, ij, np.random.default_rng(seed))
        for u in range(d["W"].shape[1]):
            a, b = d["W"][iw, u], d["N"][ij, u]
            p = mannwhitneyu(a, b, method="asymptotic", use_continuity=True).pvalue if np.any(a) or np.any(b) else 1.0
            rows.append((pt, u, a.mean(), b.mean(), 1.0 if np.isnan(p) else p, len(iw), len(ij)))
    x = pd.DataFrame(rows, columns=["patient", "unit", "w", "n", "p", "nw", "nn"])
    x["q"] = false_discovery_control(x.p.values, method="bh")
    return x


def summ(x):
    s = x.q < .05
    return (s.sum(), (s & (x.w > x.n)).sum(), (s & (x.w < x.n)).sum(), x.w.mean(), x.n.mean(), wilcoxon(x.w, x.n).pvalue, np.median(np.abs(x.w - x.n)))


def dec(Xa, Xb, n, seed):
    rng = np.random.default_rng(seed)
    X = np.vstack([Xa[rng.choice(len(Xa), n, replace=False)], Xb[rng.choice(len(Xb), n, replace=False)]])
    y = np.r_[np.ones(n), np.zeros(n)]
    acc = []
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=seed).split(X, y):
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        acc.append(SVC(kernel="linear", C=1.0).fit((X[tr] - mu) / sd, y[tr]).score((X[te] - mu) / sd, y[te]))
    return np.mean(acc)


def main():
    F = pd.read_csv(os.path.join(DC.R, "features_noprunc.csv"))
    content = F.pos.isin(CONTENT).values
    data = DC.load()
    print("rows per class:", {pt: {k: (int(good(data[pt]["W"], data[pt]["dW"], v[0]).size), int(good(data[pt]["N"], data[pt]["dN"], v[1]).size))
                                   for k, v in sets(data[pt], content).items()} for pt in PTS}, flush=True)
    H = "sig, higher words, higher Jabberwocky, mean words, mean Jabberwocky, signed-rank P (all neurons), median |diff|"
    print("\n" + H)
    for name in ("all", "content", "function"):
        print(f"{name:9s} raw       ", np.round(summ(stats(data, content, name)), 4).tolist(), flush=True)
        r = np.array([summ(stats(data, content, name, s)) for s in range(5)])
        print(f"{name:9s} dur-match ", np.round(np.median(r, 0), 4).tolist(), flush=True)
    print("\ndecoding accuracy per patient, same n per class")
    res = {k: [] for k in ("all", "content", "function")}
    for pt in PTS:
        d = data[pt]
        S = sets(d, content)
        idx = {k: (good(d["W"], d["dW"], v[0]), good(d["N"], d["dN"], v[1])) for k, v in S.items()}
        n = min(min(len(a), len(b)) for a, b in idx.values())
        line = []
        for k, (a, b) in idx.items():
            acc = Parallel(n_jobs=16)(delayed(dec)(d["W"][a], d["N"][b], n, s) for s in range(20))
            res[k].append(np.mean(acc)); line.append(f"{k} {100 * np.mean(acc):.1f}")
        print(f"  {pt} n={n}: " + ", ".join(line), flush=True)
    for k, v in res.items():
        print(f"mean {k}: {100 * np.mean(v):.1f} +- {100 * np.std(v, ddof=1) / np.sqrt(len(v)):.1f}%")


if __name__ == "__main__":
    main()
