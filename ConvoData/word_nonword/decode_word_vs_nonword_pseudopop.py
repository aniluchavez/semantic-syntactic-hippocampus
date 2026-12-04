"""
Pseudo-population word vs non-word decoding: pools the hippocampal neurons of the 6 same-session patients
(decode_word_vs_nonword.py: same neurons, rate windows, word classes, Jabberwocky function words excluded)
into one population. A pseudo-trial of class c concatenates, for every patient, the firing rates of one
randomly drawn word of class c (the standard pseudo-population construction, Meyers et al. 2008). Each
iteration draws n pseudo-trials per class (n = smallest class size across patients, without replacement),
then linear SVM (C = 1), z-scoring inside training folds, 10-fold stratified CV, and a decoder on shuffled
labels as the null. The drift baseline (early vs late podcast blocks, as decode_word_vs_nonword.py
--drift_baseline) is built and decoded the same way. Accuracy is also computed for random subsets of k
neurons (neuron-dropping curve).

Output: Jabberwocky/WordNonwordDecoding/word_vs_nonword_pseudopop.pkl

Usage: python3 -u word_nonword/decode_word_vs_nonword_pseudopop.py [--n_iter 100] [--end 80]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import argparse
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

import decode_word_vs_nonword as D

SIZES = [10, 25, 50, 100, 150]


def patient_classes(pid):
    """Rates of real words, non-words, and early / late podcast blocks (drift baseline) for one patient."""
    cfg = D.G.PATIENTS[pid]
    S, qual, chan = D.G.load_mat_data(os.path.join(D.JAB, cfg["mat"]))
    units = D.G.get_cells_by_region(chan, qual, {"hippocampus": cfg["hippocampus"]})["hippocampus"]
    pon, poff = D.podcast_times(pid)
    Rr = D.rates(S, units, pon, poff)
    keep_r = np.isfinite(Rr).all(1)
    df = D.G.load_jabberwocky_timing(os.path.join(D.JAB, cfg["xlsx"]))
    off = D.G.CLOCK_OFFSET_MS.get(pid, 0.0)
    jon = df["onset"].values.astype(float) + off
    joff = pd.to_numeric(df["offset"], errors="coerce").values + off
    meta = pd.read_csv(os.path.join(D.JAB, "SemSynEmbeds", pid, "npy_csv", "word_meta.csv")).drop_duplicates("src_word_row")
    pos = np.array([None] * len(df), dtype=object)
    pos[meta["src_word_row"].values] = meta["pos"].values
    Rn = D.rates(S, units, jon, joff)
    keep_n = np.isfinite(Rn).all(1) & np.array([p is not None and p not in D.FUNCTION_POS for p in pos])
    j_len = np.nanmax(joff) - np.nanmin(jon)
    gap = np.nanmin(jon) - np.nanmax(poff)
    late0 = np.nanmax(poff) - j_len
    early = keep_r & (poff <= late0 - max(gap, 0))
    late = keep_r & (pon >= late0)
    return {"word": Rr[keep_r], "nonword": Rn[keep_n], "early": Rr[early], "late": Rr[late]}


def pseudo(P, a, b, n, rng):
    """n pseudo-trials of class a and of class b, each concatenating one random word per patient."""
    A = np.hstack([p[a][rng.choice(len(p[a]), n, replace=False)] for p in P])
    B = np.hstack([p[b][rng.choice(len(p[b]), n, replace=False)] for p in P])
    return np.vstack([A, B]), np.r_[np.ones(n), np.zeros(n)]


def cv_acc(X, y, rng):
    acc = []
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=int(rng.integers(1e9))).split(X, y):
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        clf = SVC(kernel="linear", C=1.0).fit((X[tr] - mu) / sd, y[tr])
        acc.append(clf.score((X[te] - mu) / sd, y[te]))
    return np.mean(acc)


def one_iteration(P, n, n_units, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for name, (a, b) in (("word_vs_nonword", ("word", "nonword")), ("drift", ("early", "late"))):
        X, y = pseudo(P, a, b, n, rng)
        out[name] = cv_acc(X, y, rng)
        out[name + "_shuffled"] = cv_acc(X, rng.permutation(y), rng)
        for k in SIZES:
            cols = rng.choice(n_units, k, replace=False)
            out[f"{name}_k{k}"] = cv_acc(X[:, cols], y, rng)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_iter", type=int, default=100)
    ap.add_argument("--end", type=float, default=D.END, help="rate window end = offset + END ms (paper: 80)")
    args = ap.parse_args()
    D.END = args.end
    print(f"rate window [onset+{D.START:.0f}, offset+{D.END:.0f}] ms", flush=True)
    P = [patient_classes(pid) for pid in D.PATIENTS]
    n_units = sum(p["word"].shape[1] for p in P)
    n = min(len(p[c]) for p in P for c in ("word", "nonword", "early", "late"))
    print(f"{len(P)} patients, {n_units} neurons, {n} pseudo-trials per class", flush=True)
    it = Parallel(n_jobs=32)(delayed(one_iteration)(P, n, n_units, 1000 * i + 7) for i in range(args.n_iter))
    res = {k: np.array([r[k] for r in it]) for k in it[0]}
    res.update({"n_neurons": n_units, "n_per_class": n, "sizes": SIZES + [n_units]})
    for name in ("word_vs_nonword", "drift"):
        te, sh = res[name], res[name + "_shuffled"]
        p = (1 + np.sum(sh >= te.mean())) / (1 + len(sh))
        lo, hi = np.percentile(te, [2.5, 97.5])
        curve = " ".join(f"k{k} {100 * res[f'{name}_k{k}'].mean():.1f}" for k in SIZES)
        print(f"{name}: {100 * te.mean():.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] vs shuffled {100 * sh.mean():.1f}% "
              f"(p = {p:.3g}) | {curve} k{n_units} {100 * te.mean():.1f}", flush=True)
    d = res["word_vs_nonword"] - res["drift"]
    print(f"word/non-word minus drift: {100 * d.mean():.1f} points, drift >= word/non-word in "
          f"{int(np.sum(d <= 0))}/{len(d)} iterations", flush=True)
    pickle.dump(res, open(os.path.join(D.OUT, "word_vs_nonword_pseudopop.pkl" if args.end == 120 else f"word_vs_nonword_pseudopop_end{args.end:.0f}.pkl"), "wb"))


if __name__ == "__main__":
    main()
