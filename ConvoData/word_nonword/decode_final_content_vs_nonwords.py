"""
Final pooled decoder: content words vs non-words (content rows in all patients, not in the podcast vocabulary), duration matched (20-ms bins,
redrawn each iteration), 6 patients, 208 neurons, linear SVM, 10-fold CV, 100 iterations. Same seeds as the 50-iteration run for iterations 0-49.
Usage: python3 -u word_nonword/decode_final_content_vs_nonwords.py [--n_iter 100] [--n_jobs 24]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import argparse
import numpy as np
from joblib import Parallel, delayed
import word_vs_nonword_duration_control as DC
from word_nonword_vocab_nonwords import setup
from word_nonword_matched_test import PTS
from decode_word_vs_nonword_franch import KEEP
from decode_word_nonword_duration_matched import one, trim

ap = argparse.ArgumentParser()
ap.add_argument("--n_iter", type=int, default=100)
ap.add_argument("--n_jobs", type=int, default=24)
a = ap.parse_args()
F, content, crit, data, inv = setup()
W = np.hstack([data[p]["W"] for p in PTS])
N = np.hstack([trim(data[p]["N"]) for p in PTS])
dW = np.nanmedian(np.column_stack([data[p]["dW"] for p in PTS]), 1)
dN = np.nanmedian(np.column_stack([trim(data[p]["dN"]) for p in PTS]), 1)
jc = np.all([trim(data[p]["jc"]) for p in PTS], 0)
iw = np.where(content & np.isfinite(W).all(1) & np.isfinite(dW) & (dW > 0))[0]
ij = np.where(jc & ~inv[KEEP] & np.isfinite(N).all(1) & np.isfinite(dN) & (dN > 0))[0]
r = np.array(Parallel(n_jobs=a.n_jobs)(delayed(one)(W, N, dW, dN, iw, ij, 1000 * i + 7) for i in range(a.n_iter)))
np.save(DC.OUT + "/decode_final_content_vs_nonwords_100iter.npy", r)
x, s = r[:, 0], r[:, 1]
print(f"{W.shape[1]} neurons, iterations {len(r)}, n/class {np.median(r[:, 2]):.0f}, dur {r[:, 3].mean():.1f}/{r[:, 4].mean():.1f} ms")
print(f"accuracy median {np.median(x):.2f}, mean {x.mean():.2f}, range {x.min():.2f}-{x.max():.2f}, SD {x.std(ddof=1):.2f}, 2.5-97.5 pct {np.percentile(x, 2.5):.2f}-{np.percentile(x, 97.5):.2f}")
print(f"shuffled median {np.median(s):.2f}, mean {s.mean():.2f}, range {s.min():.2f}-{s.max():.2f}; iterations with accuracy <= max shuffled: {int((x <= s.max()).sum())}")
