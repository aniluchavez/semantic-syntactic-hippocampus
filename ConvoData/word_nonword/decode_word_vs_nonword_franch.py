"""
Word vs non-word population decoding following Franch et al. ED Fig. 2c (published: median 73.6%, shuffled 50.0%, 100 iterations).
Their repo has no script for this panel; settings combine the legend ("linear decoding ... all neurons across four patients",
n = 125) with decodeSemanticCategory_SVM_NN.m (classes balanced by random subsampling, 10-fold CV, per-fold standardization,
shuffled labels, 100 iterations) and ranksumJab_manyPt_NN.m (clusters 1-9 vs all Jabberwocky rows).
Rows across patients are aligned by word index (same stimulus). Jabberwocky: the 1,878 rows common to all patients.
Conditions: words_vs_jab (the replication), early_vs_late (drift baseline: both real words, blocks as word_vs_nonword_drift_null.py).

Usage: python3 -u word_nonword/decode_word_vs_nonword_franch.py [--n_iter 100] [--n_jobs 32]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import argparse
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

import reproduce_fig1d_franch as RF
from word_vs_nonword_drift_null import times

KEEP = np.ones(1890, bool)
KEEP[1826:1838] = False      # rows missing from YFD's Jabberwocky


def iteration(A, B, seed):
    rng = np.random.default_rng(seed)
    n = min(len(A), len(B))
    X = np.vstack([A[rng.choice(len(A), n, replace=False)], B[rng.choice(len(B), n, replace=False)]])
    y = np.r_[np.ones(n), np.zeros(n)]
    out = []
    for lab in (y, rng.permutation(y)):
        acc = []
        for tr, te in KFold(10, shuffle=True, random_state=int(rng.integers(1e9))).split(X):
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1
            acc.append(SVC(kernel="linear", C=1.0).fit((X[tr] - mu) / sd, lab[tr]).score((X[te] - mu) / sd, lab[te]))
        out.append(100 * np.mean(acc))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_iter", type=int, default=100)
    ap.add_argument("--n_jobs", type=int, default=32)
    args = ap.parse_args()
    mask, _ = RF.critical_mask()
    data = RF.DC.load()
    res = {}
    for name, pts in (("4patients", RF.C4), ("6patients", RF.C4 + ["YFK", "YFX"])):
        W = np.hstack([data[p]["W"] for p in pts])
        N = np.hstack([data[p]["N"] if len(data[p]["N"]) == 1878 else data[p]["N"][KEEP] for p in pts])
        fin, finN = np.isfinite(W).all(1), np.isfinite(N).all(1)
        early, late = mask & fin, mask & fin
        for p in pts:
            pon, poff, jon, joff = times(p)
            j_len, gap = np.nanmax(joff) - np.nanmin(jon), np.nanmin(jon) - np.nanmax(poff)
            late0 = np.nanmax(poff) - j_len
            early = early & (poff <= late0 - max(gap, 0))
            late = late & (pon >= late0)
        for cond, A, B in (("words_vs_jab", W[mask & fin], N[finN]), ("early_vs_late", W[early], W[late])):
            r = np.array(Parallel(n_jobs=args.n_jobs)(delayed(iteration)(A, B, 1000 * i + 7) for i in range(args.n_iter)))
            res[f"{name}_{cond}"] = dict(acc=r[:, 0], shuffled=r[:, 1], n_neurons=W.shape[1], n_per_class=min(len(A), len(B)))
            print(f"{name} {cond}: {W.shape[1]} neurons, {min(len(A), len(B))}/class | median {np.median(r[:, 0]):.1f} "
                  f"[{r[:, 0].min():.1f}-{r[:, 0].max():.1f}] | shuffled {np.median(r[:, 1]):.1f} [{r[:, 1].min():.1f}-{r[:, 1].max():.1f}]", flush=True)
    pickle.dump(res, open(os.path.join(RF.OUT, "word_vs_nonword_decoding_franch.pkl"), "wb"))


if __name__ == "__main__":
    main()
