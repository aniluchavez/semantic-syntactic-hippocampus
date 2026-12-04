"""
Is the neural-embedding RSA driven by a per-word scalar rather than pairwise geometry?
Per word: neural similarity to the mean pattern, total population rate, log duration; embedding projection on its own mean direction.
Pair level (3 draws of 3,000 words, full matrices): Spearman model RDM vs neural RDM: raw; double-centered on ranks (removes each word's average distance);
partial given duration terms (sum and |difference| of log duration); word-label shuffle null for double-centered (200). Word text not used.
Usage: python3 -u rsa/rsa_wordlevel_check.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import h5py
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from joblib import Parallel, delayed
import word_vs_nonword_duration_control as DC

R = DC.R
FILES = {"lexical syntactic": "word_syntax_layer0.csv", "compositional syntactic": "word_syntax.csv",
         "lexical semantic": "word_semantic_layer0.csv", "compositional semantic": "word_semantic.csv"}
F = pd.read_csv(os.path.join(R, "features_noprunc.csv")); n = len(F)
dur = DC.load()["YFF"]["dW"].astype(float)
with h5py.File(os.path.join(R, "hpc_rates498.mat")) as f:
    Y = f["rates"][:].T.astype(np.float32)
E = {k: pd.read_csv(os.path.join(R, "npy_csv", v)).values[:n].astype(np.float32) for k, v in FILES.items()}
ok = ~np.isnan(Y).any(1) & np.isfinite(dur) & (dur > 0)
for X in E.values():
    ok &= np.isfinite(X).all(1) & (np.linalg.norm(X, axis=1) > 0)
idx = np.where(ok)[0]; Y, ld = Y[idx], np.log(dur[idx]); content = F.is_content.values[idx].astype(bool)
unit = lambda A: A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
E = {k: unit(v[idx]) for k, v in E.items()}
U = unit(Y); mu = U.mean(0); mu /= np.linalg.norm(mu)
simn = U @ mu; pop = Y.mean(1)
print(f"words {len(idx)}; neural similarity to mean pattern vs log duration rho {spearmanr(simn, ld)[0]:+.3f}, vs population rate {spearmanr(simn, pop)[0]:+.3f}; content vs function median similarity {np.median(simn[content]):.3f}/{np.median(simn[~content]):.3f}, duration {np.exp(np.median(ld[content])):.0f}/{np.exp(np.median(ld[~content])):.0f} ms")
for k, V in E.items():
    m = V.mean(0); m /= np.linalg.norm(m); p = V @ m
    print(f"{k:24s} projection on mean direction vs neural similarity rho {spearmanr(p, simn)[0]:+.3f}, vs log duration {spearmanr(p, ld)[0]:+.3f}", flush=True)


def dc(D):
    return D - D.mean(0, keepdims=True) - D.mean(1, keepdims=True) + D.mean()


def rk(D):
    a, b = np.triu_indices(len(D), 1)
    R_ = np.zeros_like(D, dtype=np.float64); r = rankdata(D[a, b]); R_[a, b] = r; R_[b, a] = r
    np.fill_diagonal(R_, r.mean())
    return R_


rng = np.random.default_rng(1)
rows = []
for s in range(3):
    w = np.sort(rng.choice(len(idx), 3000, replace=False)); a, b = np.triu_indices(3000, 1)
    N = rk(1 - U[w] @ U[w].T); Nd = dc(N)
    l = ld[w]; base = np.column_stack([np.ones(len(a)), rankdata(l[a] + l[b]), rankdata(np.abs(l[a] - l[b]))]); Q, _ = np.linalg.qr(base)
    res = lambda v: v - Q @ (Q.T @ v)
    ny, nyr = N[a, b], res(N[a, b])
    print(f"draw {s}: R2 of neural RDM from duration terms {1 - np.sum(nyr ** 2) / np.sum((ny - ny.mean()) ** 2):.3f}", flush=True)
    def nulls(M, seed):
        p = np.random.default_rng(seed).permutation(3000)
        return np.corrcoef(M[a, b], Nd[np.ix_(p, p)][a, b])[0, 1]
    for k, V in E.items():
        M = rk(1 - V[w] @ V[w].T); Md = dc(M)
        x = M[a, b]; xr = res(x)
        d = np.corrcoef(Md[a, b], Nd[a, b])[0, 1]
        nl = np.array(Parallel(n_jobs=20)(delayed(nulls)(Md, 100 + i) for i in range(200)))
        rows.append(dict(rdm=k, draw=s, raw=np.corrcoef(x, ny)[0, 1], given_duration=np.corrcoef(xr, nyr)[0, 1], double_centered=d, null_sd=nl.std(), P=(1 + np.sum(np.abs(nl) >= abs(d))) / 201))
T = pd.DataFrame(rows)
T.to_csv(os.path.join(R, "Jabberwocky", "SyntacticRDM", "rsa_wordlevel_check.csv"), index=False)
print(T.groupby("rdm", sort=False).mean(numeric_only=True).drop(columns="draw").round(4).to_string())
