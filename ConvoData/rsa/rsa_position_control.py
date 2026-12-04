"""
Does the embedding-neural RSA survive controlling for word position in the sentence? Podcast, hpc_rates498.mat (528 neurons), same cosine RDMs as run_podcast_rsa.py.
Position RDM: |position difference| and cosine distance between position-mean vectors of the lexical syntactic embedding.
For each of the four model RDMs (Spearman; 200,000 word pairs):
  raw rho; partial rho given position (nested comparison on ranks, equivalent to the added variance of the model over position);
  rho after subtracting each position's mean vector from the embedding; position's partial rho given the model.
Nulls: raw = word-label shuffle of neural rows; position-controlled stats = shuffle within exact position (keeps position's relation to neural activity), 500 each. Two-sided empirical P.
Sensitivity: without the YFX neurons. No word text is used.
Usage: python3 -u rsa/rsa_position_control.py
"""
import os
import h5py
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from joblib import Parallel, delayed

R = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
OUT = os.path.join(R, "Jabberwocky", "SyntacticRDM")
FILES = {"lexical syntactic": "word_syntax_layer0.csv", "compositional syntactic": "word_syntax.csv",
         "lexical semantic": "word_semantic_layer0.csv", "compositional semantic": "word_semantic.csv"}
NP, NPERM = 200000, 500
F = pd.read_csv(os.path.join(R, "features_noprunc.csv"))
n = len(F)
pos = F.groupby("sentence_id").cumcount().values
with h5py.File(os.path.join(R, "hpc_rates498.mat")) as f:
    Y = f["rates"][:].T.astype(np.float32)
assert Y.shape[0] == n
E = {k: pd.read_csv(os.path.join(R, "npy_csv", v)).values[:n].astype(np.float32) for k, v in FILES.items()}
ok = ~np.isnan(Y).any(1)
for X in E.values():
    ok &= np.isfinite(X).all(1) & (np.linalg.norm(X, axis=1) > 0)
idx = np.where(ok)[0]
print("words", len(idx), "neurons", Y.shape[1], flush=True)
pos, Y = pos[idx], Y[idx]
unit = lambda A: A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
E = {k: unit(v[idx]) for k, v in E.items()}
rng = np.random.default_rng(1)
pi = rng.integers(0, len(idx), NP * 2); pj = rng.integers(0, len(idx), NP * 2)
k = pi != pj; pi, pj = pi[k][:NP], pj[k][:NP]
dist = lambda U: 1 - np.sum(U[pi] * U[pj], 1)
z = lambda v: (v - v.mean()) / v.std()
capped = np.minimum(pos, 40)
strata = [np.where(capped == c)[0] for c in np.unique(capped)]


def demean_position(U):
    V = U.copy()
    for s in strata:
        V[s] -= U[s].mean(0)
    return unit(V)


# position regressors
M = np.zeros_like(E["lexical syntactic"])
for s in strata:
    M[s] = E["lexical syntactic"][s].mean(0)
M = unit(M)
base = np.column_stack([np.ones(NP), z(rankdata(np.abs(pos[pi] - pos[pj]))), z(rankdata(dist(M)))])
Q, _ = np.linalg.qr(base)
res = lambda v: v - Q @ (Q.T @ v)
models = {k: z(rankdata(dist(v))) for k, v in E.items()}
models_dm = {k: z(rankdata(dist(demean_position(v)))) for k, v in E.items()}
print("model RDM vs position RDM (Spearman with |position difference|, position-mean distance):")
for k, v in models.items():
    print(f"  {k:24s} {np.corrcoef(v, base[:, 1])[0, 1]:+.3f}, {np.corrcoef(v, base[:, 2])[0, 1]:+.3f}", flush=True)
mres = {k: res(v) for k, v in models.items()}


def stats(Yn):
    y = z(rankdata(dist(Yn)))
    ry = res(y)
    out = {"position1": np.mean(y * base[:, 1]), "position2": np.mean(y * base[:, 2]), "position R": np.sqrt(max(1 - np.sum(ry ** 2) / np.sum(y ** 2), 0))}
    for k in models:
        out[k + "|raw"] = np.mean(y * models[k])
        out[k + "|partial"] = np.sum(ry * mres[k]) / np.sqrt(np.sum(ry ** 2) * np.sum(mres[k] ** 2))
        out[k + "|demeaned"] = np.mean(y * models_dm[k])
        Qm, _ = np.linalg.qr(np.column_stack([np.ones(NP), models[k]]))
        rb = lambda v: v - Qm @ (Qm.T @ v)
        a, b = rb(y), rb(base[:, 1])
        out[k + "|position given model"] = np.sum(a * b) / np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
    return out


def perm(Un, seed, within):
    r = np.random.default_rng(seed)
    p = np.arange(len(Un))
    if within:
        for s in strata:
            p[s] = r.permutation(s)
    else:
        p = r.permutation(len(Un))
    return stats(Un[p])


def run(lab, Yy):
    Un = unit(Yy.copy())
    o = stats(Un)
    A = pd.DataFrame(Parallel(n_jobs=20)(delayed(perm)(Un, i, False) for i in range(NPERM)))
    B = pd.DataFrame(Parallel(n_jobs=20)(delayed(perm)(Un, 10000 + i, True) for i in range(NPERM)))
    pv = lambda v, nul: (1 + np.sum(np.abs(nul) >= abs(v))) / (len(nul) + 1)
    print(f"\n{lab}: position vs neural: rho |position difference| {o['position1']:+.4f} (shuffle P {pv(o['position1'], A['position1']):.3g}), position-mean distance {o['position2']:+.4f} (P {pv(o['position2'], A['position2']):.3g})")
    rows = []
    for k in models:
        r = dict(set=lab, rdm=k, raw=o[k + "|raw"], raw_P=pv(o[k + "|raw"], A[k + "|raw"]), partial=o[k + "|partial"], partial_null=B[k + "|partial"].mean(), partial_P=pv(o[k + "|partial"] - B[k + "|partial"].mean(), B[k + "|partial"] - B[k + "|partial"].mean()),
                 demeaned=o[k + "|demeaned"], demeaned_null=B[k + "|demeaned"].mean(), demeaned_P=pv(o[k + "|demeaned"] - B[k + "|demeaned"].mean(), B[k + "|demeaned"] - B[k + "|demeaned"].mean()),
                 pos_given=o[k + "|position given model"], pos_given_P=pv(o[k + "|position given model"], A[k + "|position given model"]))
        rows.append(r)
        print(f"  {k:24s} raw {r['raw']:+.4f} (P {r['raw_P']:.3g}) | partial given position {r['partial']:+.4f} (null {r['partial_null']:+.4f}, P {r['partial_P']:.3g}) | position removed from embedding {r['demeaned']:+.4f} (null {r['demeaned_null']:+.4f}, P {r['demeaned_P']:.3g}) | position given model {r['pos_given']:+.4f} (P {r['pos_given_P']:.3g})", flush=True)
    return rows


rows = run("all 528 neurons", Y)
u = pd.read_csv(os.path.join(R, "podcast_counts_528_fixed1000_units.csv"))
pc = [c for c in u.columns if "pat" in c.lower() or "pt" in c.lower()]
if pc and len(u) == Y.shape[1]:
    m = u[pc[0]].astype(str).str.contains("YFX").values
    print("YFX neurons", int(m.sum()), flush=True)
    if m.any():
        rows += run("without YFX", Y[:, ~m])
pd.DataFrame(rows).to_csv(os.path.join(OUT, "rsa_position_control.csv"), index=False)
