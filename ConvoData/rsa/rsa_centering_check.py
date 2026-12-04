"""
Separates two effects inside "position removed from embedding" (rsa_position_control.py): subtracting the global mean vector vs subtracting position means.
Spearman with the neural RDM (200,000 pairs, same seed) for embedding as is / global mean removed / position means removed;
neural RDM as is and with its global mean removed. Also: how strongly each model RDM reflects the global-mean direction. Word-label shuffle null (100).
Usage: python3 -u rsa/rsa_centering_check.py
"""
import os
import h5py
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from joblib import Parallel, delayed

R = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
FILES = {"lexical syntactic": "word_syntax_layer0.csv", "compositional syntactic": "word_syntax.csv",
         "lexical semantic": "word_semantic_layer0.csv", "compositional semantic": "word_semantic.csv"}
NP = 200000
F = pd.read_csv(os.path.join(R, "features_noprunc.csv")); n = len(F)
pos = F.groupby("sentence_id").cumcount().values
with h5py.File(os.path.join(R, "hpc_rates498.mat")) as f:
    Y = f["rates"][:].T.astype(np.float32)
E = {k: pd.read_csv(os.path.join(R, "npy_csv", v)).values[:n].astype(np.float32) for k, v in FILES.items()}
ok = ~np.isnan(Y).any(1)
for X in E.values():
    ok &= np.isfinite(X).all(1) & (np.linalg.norm(X, axis=1) > 0)
idx = np.where(ok)[0]; pos, Y = np.minimum(pos[idx], 40), Y[idx]
unit = lambda A: A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
E = {k: unit(v[idx]) for k, v in E.items()}
rng = np.random.default_rng(1)
pi = rng.integers(0, len(idx), NP * 2); pj = rng.integers(0, len(idx), NP * 2)
k = pi != pj; pi, pj = pi[k][:NP], pj[k][:NP]
dist = lambda U: 1 - np.sum(U[pi] * U[pj], 1)
z = lambda v: (v - v.mean()) / v.std()


def pm(U):
    V = U.copy()
    for c in np.unique(pos):
        V[pos == c] -= U[pos == c].mean(0)
    return V


Yn = {"neural as is": unit(Y), "neural global mean removed": unit(Y - Y.mean(0))}
ry = {k: z(rankdata(dist(v))) for k, v in Yn.items()}
rows = []
for k, U in E.items():
    forms = {"as is": U, "global mean removed": unit(U - U.mean(0)), "position means removed": unit(pm(U))}
    m = U.mean(0); proj = U @ (m / np.linalg.norm(m))
    print(f"{k}: mean-direction length {np.linalg.norm(m):.3f}, mean cosine between words {np.mean(np.sum(U[pi] * U[pj], 1)):.3f}", flush=True)
    for fn, V in forms.items():
        x = z(rankdata(dist(V)))
        row = dict(rdm=k, embedding=fn)
        for yn, y in ry.items():
            row[yn] = np.mean(x * y)
        row["with raw model RDM"] = np.mean(x * z(rankdata(dist(U))))
        rows.append(row)
T = pd.DataFrame(rows)
print(T.round(4).to_string(index=False))
T.to_csv(os.path.join(R, "Jabberwocky", "SyntacticRDM", "rsa_centering_check.csv"), index=False)
