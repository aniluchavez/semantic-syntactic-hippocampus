"""
Word vs non-word population decoding with duration matched, 6 patients, 208 neurons, same SVM as decode_word_vs_nonword_franch.py.
Rows are aligned across patients by word index; row duration = median across patients. Jabberwocky: the 1,878 rows common to all.
Each iteration redraws a duration-matched set (20-ms bins, same n per bin) and decodes it, with shuffled labels.
Comparisons: all / content / clusters 1-9 podcast words vs Jabberwocky content rows; content words vs not-real-English content rows;
podcast function vs Jabberwocky function rows (control); early vs late podcast content words (drift baseline).
full n: each comparison at its own matched n. common n: all subsampled to the smallest matched n, so accuracies are comparable.
No word text is printed.
Usage: python3 -u word_nonword/decode_word_nonword_duration_matched.py [--n_iter 50] [--n_jobs 24]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import re
import pickle
import argparse
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from wordfreq import zipf_frequency
import word_vs_nonword_duration_control as DC
import reproduce_fig1d_franch as RF
from decode_word_vs_nonword_franch import iteration, KEEP
from word_vs_nonword_drift_null import times

PTS = ["YFD", "YFF", "YFG", "YFI", "YFK", "YFX"]
CONTENT = ["NOUN", "VERB", "ADJ", "ADV", "PROPN"]
norm = lambda s: re.sub(r"[^a-z']", "", str(s).lower())
trim = lambda v: v if len(v) == 1878 else v[KEEP]


def match(da, db, ia, ib, rng):
    ba, bb = (da[ia] // DC.BIN).astype(int), (db[ib] // DC.BIN).astype(int)
    ka, kb = [], []
    for b in np.intersect1d(ba, bb):
        a, c = ia[ba == b], ib[bb == b]
        n = min(len(a), len(c))
        ka.append(rng.choice(a, n, replace=False)); kb.append(rng.choice(c, n, replace=False))
    return np.concatenate(ka), np.concatenate(kb)


def one(XA, XB, dA, dB, ia, ib, seed, n=None):
    rng = np.random.default_rng(seed)
    ka, kb = match(dA, dB, ia, ib, rng)
    if n is not None:
        ka, kb = rng.choice(ka, n, replace=False), rng.choice(kb, n, replace=False)
    return iteration(XA[ka], XB[kb], seed + 1) + [len(ka), dA[ka].mean(), dB[kb].mean()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_iter", type=int, default=50)
    ap.add_argument("--n_jobs", type=int, default=24)
    args = ap.parse_args()
    F = pd.read_csv(os.path.join(DC.R, "features_noprunc.csv"))
    content = F.pos.isin(CONTENT).values
    crit, _ = RF.critical_mask()
    data = DC.load()
    X = pd.read_excel(os.path.join(DC.R, "Jabberwocky", "PTYFF_task###_jabberwocky.xlsx"))
    X["onset"] = pd.to_numeric(X.onset, errors="coerce")
    X = X.dropna(subset=["onset"]).sort_values("onset")
    txt = [norm(t) for t in X[[c for c in X.columns if c in ("text", "words")][0]]]
    vocab = {norm(w) for w in F.Word}
    real = np.array([(t in vocab) or zipf_frequency(t, "en") >= 2.0 for t in txt])[KEEP]
    W = np.hstack([data[p]["W"] for p in PTS])
    N = np.hstack([trim(data[p]["N"]) for p in PTS])
    dW = np.nanmedian(np.column_stack([data[p]["dW"] for p in PTS]), 1)
    dN = np.nanmedian(np.column_stack([trim(data[p]["dN"]) for p in PTS]), 1)
    jc_all = np.all([trim(data[p]["jc"]) for p in PTS], 0)
    jc_any = np.any([trim(data[p]["jc"]) for p in PTS], 0)
    fin = np.isfinite(W).all(1) & np.isfinite(dW) & (dW > 0)
    finN = np.isfinite(N).all(1) & np.isfinite(dN) & (dN > 0)
    early, late = content & fin, content & fin
    for p in PTS:
        pon, poff, jon, joff = times(p)
        j_len, gap = np.nanmax(joff) - np.nanmin(jon), np.nanmin(jon) - np.nanmax(poff)
        late0 = np.nanmax(poff) - j_len
        early, late = early & (poff <= late0 - max(gap, 0)), late & (pon >= late0)
    w = lambda m: np.where(m & fin)[0]
    j = lambda m: np.where(m & finN)[0]
    C = {"all words vs non-words": (W, N, dW, dN, w(np.ones(len(W), bool)), j(jc_all)),
         "content words vs non-words": (W, N, dW, dN, w(content), j(jc_all)),
         "clusters 1-9 vs non-words": (W, N, dW, dN, w(crit), j(jc_all)),
         "content vs not-real-English": (W, N, dW, dN, w(content), j(jc_all & ~real)),
         "function vs function CONTROL": (W, N, dW, dN, w(~content), j(~jc_any)),
         "early vs late content BASELINE": (W, W, dW, dW, np.where(early)[0], np.where(late)[0])}
    ns = {k: len(match(v[2], v[3], v[4], v[5], np.random.default_rng(0))[0]) for k, v in C.items()}
    common = int(min(ns.values())) - 15   # margin: matched n varies slightly across draws
    print("matched n/class:", ns, "| common n:", common, flush=True)
    res = {}
    for tag, n in (("common n", common), ("full n", None)):
        print(f"\n{tag}")
        for k, v in C.items():
            r = np.array(Parallel(n_jobs=args.n_jobs)(delayed(one)(*v, 1000 * i + 7, n) for i in range(args.n_iter)))
            res[f"{tag}|{k}"] = r
            print(f"  {k:32s} n/class {np.median(r[:, 2]):.0f}, dur {r[:, 3].mean():.0f}/{r[:, 4].mean():.0f} ms | median {np.median(r[:, 0]):.1f} [{r[:, 0].min():.1f}-{r[:, 0].max():.1f}] | shuffled {np.median(r[:, 1]):.1f} [{r[:, 1].min():.1f}-{r[:, 1].max():.1f}]", flush=True)
        pickle.dump(res, open(os.path.join(DC.OUT, "decode_word_nonword_duration_matched.pkl"), "wb"))


if __name__ == "__main__":
    main()
