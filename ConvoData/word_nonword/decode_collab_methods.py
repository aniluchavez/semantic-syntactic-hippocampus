"""
ED Fig. 2c decoding per the collaborator's methods text: linear SVM, default hyperparameters (C = 1), z-scored rates, balanced classes by random
subsampling, 100 iterations of 10-fold CV (1,000 test splits), separate decoder on shuffled labels each iteration, for each patient.
Non-words: Jabberwocky rows with function words excluded (content-POS rows). No duration matching in their text.
Their text does not say whether podcast function words were excluded, so word sets are: all podcast words, clusters 1-9, content POS.
Also pooled across patients (the legend's "all neurons across four patients"), and all Jabberwocky rows for comparison with the earlier replication.
Usage: python3 -u word_nonword/decode_collab_methods.py [--n_iter 100] [--n_jobs 32]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import argparse
import pickle
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
import word_vs_nonword_duration_control as DC
from word_nonword_vocab_nonwords import setup
from word_nonword_matched_test import PTS
from decode_word_vs_nonword_franch import iteration, KEEP
from decode_word_nonword_duration_matched import trim

C4 = ["YFD", "YFF", "YFG", "YFI"]


def run(A, B, n_iter, n_jobs):
    return np.array(Parallel(n_jobs=n_jobs)(delayed(iteration)(A, B, 1000 * i + 7) for i in range(n_iter)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_iter", type=int, default=100)
    ap.add_argument("--n_jobs", type=int, default=32)
    a = ap.parse_args()
    F, content, crit, data, inv = setup()
    words = {"all words": np.ones(len(F), bool), "clusters 1-9": crit, "content POS": content}
    res, rows = {}, []
    print("PER PATIENT, Jabberwocky function words excluded", flush=True)
    for wn, wm in words.items():
        for pt in PTS:
            d = data[pt]
            A = d["W"][wm & np.isfinite(d["W"]).all(1)]
            B = d["N"][d["jc"] & np.isfinite(d["N"]).all(1)]
            r = run(A, B, a.n_iter, a.n_jobs)
            res[f"patient|{wn}|{pt}"] = r
            rows.append(dict(words=wn, patient=pt, neurons=A.shape[1], n_class=min(len(A), len(B)), acc=r[:, 0].mean(), acc_median=np.median(r[:, 0]), shuffled=r[:, 1].mean()))
            print(f"  {wn:13s} {pt}: {A.shape[1]} neurons, {min(len(A), len(B))}/class | mean {r[:, 0].mean():.1f} | shuffled {r[:, 1].mean():.1f}", flush=True)
        t = pd.DataFrame(rows); t = t[t.words == wn]
        for lab, x in (("4 patients", t[t.patient.isin(C4)]), ("6 patients", t)):
            v = x.acc.values
            print(f"  == {wn}, {lab}: {v.mean():.1f} +- {v.std(ddof=1) / np.sqrt(len(v)):.1f} s.e.m. across patients, range {v.min():.1f}-{v.max():.1f}; shuffled {x.shuffled.mean():.1f}; signed-rank P {wilcoxon(v, x.shuffled.values).pvalue:.3g}", flush=True)
    pd.DataFrame(rows).to_csv(DC.OUT + "/decode_collab_methods_per_patient.csv", index=False)
    print("\nPOOLED pseudopopulation", flush=True)
    for pn, pts in (("4 patients", C4), ("6 patients", PTS)):
        W = np.hstack([data[p]["W"] for p in pts])
        N = np.hstack([trim(data[p]["N"]) for p in pts])
        fin, finN = np.isfinite(W).all(1), np.isfinite(N).all(1)
        jc = np.all([trim(data[p]["jc"]) for p in pts], 0)
        for wn, wm in words.items():
            for jn, jm in (("no function words", jc), ("all rows", np.ones(len(N), bool))):
                A, B = W[wm & fin], N[jm & finN]
                r = run(A, B, a.n_iter, a.n_jobs)
                res[f"pooled|{pn}|{wn}|{jn}"] = r
                print(f"  {pn}, {wn:13s} vs Jabberwocky {jn:17s}: {W.shape[1]} neurons, {min(len(A), len(B))}/class | median {np.median(r[:, 0]):.1f} [{r[:, 0].min():.1f}-{r[:, 0].max():.1f}] mean {r[:, 0].mean():.1f}, s.e.m. iterations {r[:, 0].std(ddof=1) / np.sqrt(len(r)):.2f} | shuffled {np.median(r[:, 1]):.1f}", flush=True)
            pickle.dump(res, open(DC.OUT + "/decode_collab_methods.pkl", "wb"))


if __name__ == "__main__":
    main()
