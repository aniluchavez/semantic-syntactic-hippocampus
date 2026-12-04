"""
Per-patient decoding: content words vs non-words (content rows not in podcast vocabulary), duration matched within patient
(20-ms bins, redrawn each iteration), linear SVM as decode_word_vs_nonword_franch.iteration (10-fold CV, per-fold standardization, shuffled labels).
Reports each patient's median over iterations, then mean +- s.e.m. across patients.
Usage: python3 -u word_nonword/decode_word_nonword_per_patient.py [--n_iter 50] [--n_jobs 24]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import argparse
import pickle
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon, ttest_1samp
import word_vs_nonword_duration_control as DC
from word_nonword_vocab_nonwords import setup
from word_nonword_matched_test import PTS
from decode_word_vs_nonword_franch import iteration, KEEP


def one(d, iw, ij, seed):
    kw, kj = DC.matched(d, iw, ij, np.random.default_rng(seed))
    return iteration(d["W"][kw], d["N"][kj], seed + 1) + [len(kw), d["dW"][kw].mean(), d["dN"][kj].mean()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_iter", type=int, default=50)
    ap.add_argument("--n_jobs", type=int, default=24)
    a = ap.parse_args()
    F, content, crit, data, inv = setup()
    rows, res = [], {}
    for pt in PTS:
        d = {**data[pt], "jc": data[pt]["jc"] & ~(inv if len(data[pt]["N"]) == 1890 else inv[KEEP])}
        iw, ij = DC.rows_for(d, content, "content")
        r = np.array(Parallel(n_jobs=a.n_jobs)(delayed(one)(d, iw, ij, 1000 * i + 7) for i in range(a.n_iter)))
        res[pt] = r
        rows.append(dict(patient=pt, neurons=d["W"].shape[1], n_class=np.median(r[:, 2]), dur_w=r[:, 3].mean(), dur_n=r[:, 4].mean(), acc_median=np.median(r[:, 0]),
                         acc_min=r[:, 0].min(), acc_max=r[:, 0].max(), acc_mean=r[:, 0].mean(), shuffled=np.median(r[:, 1])))
        print(pd.DataFrame(rows[-1:]).round(1).to_string(index=False, header=len(rows) == 1), flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(DC.OUT + "/decode_per_patient_content_vs_vocab_nonwords.csv", index=False)
    pickle.dump(res, open(DC.OUT + "/decode_per_patient_content_vs_vocab_nonwords.pkl", "wb"))
    for lab, x in (("6 patients", t), ("without YFG", t[t.patient != "YFG"])):
        v = x.acc_median.values
        print(f"{lab}: mean {v.mean():.2f} +- {v.std(ddof=1) / np.sqrt(len(v)):.2f} s.e.m., median {np.median(v):.2f}, range {v.min():.1f}-{v.max():.1f}; shuffled {x.shuffled.mean():.2f}; "
              f"signed-rank vs shuffled P {wilcoxon(v, x.shuffled.values).pvalue:.3g}; t vs 50 P {ttest_1samp(v, 50).pvalue:.3g}; neuron-count rho {np.corrcoef(x.neurons, v)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
