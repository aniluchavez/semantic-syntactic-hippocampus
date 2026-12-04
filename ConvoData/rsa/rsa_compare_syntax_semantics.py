"""
Is the syntactic RSA larger than the semantic RSA? Dependent overlapping correlations (both share the neural RDM).
Spearman on all word pairs, ranks fixed from the full sample. Neural RDMs: rates (hpc_rates498, duration windows) and fixed-window counts (250, 500, 1000 ms).
Controls by partial correlation: duration (sum and |difference| of log duration), duration + position (|position difference|, position-mean distance); also double-centered RDMs.
Tests:
  cocor-style analytic z (Steiger 1980, Meng 1992, Hittner 2003; Zou 2007 CI), n = word pairs and n = words: these assume independent observations.
  bootstrap of the difference, resampling sentences and resampling words (pair weights w_i*w_j, same word pairs dropped; regressions refit under the weights; double-centering stays fixed).
  bootstrap over neurons and over patients on a fixed draw of 3,000 words (RDM and ranks recomputed).
No word text used. Usage: python3 -u rsa/rsa_compare_syntax_semantics.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
os.environ.setdefault("OMP_NUM_THREADS", "20"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "20")
import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import norm, rankdata
from joblib import Parallel, delayed
import word_vs_nonword_duration_control as DC

R = DC.R
OUT = os.path.join(R, "Jabberwocky", "SyntacticRDM")
FILES = {"lex_syn": "word_syntax_layer0.csv", "comp_syn": "word_syntax.csv", "lex_sem": "word_semantic_layer0.csv", "comp_sem": "word_semantic.csv"}
PAIRS = {"compositional": ("comp_syn", "comp_sem"), "lexical": ("lex_syn", "lex_sem")}
B, B_NEU = 2000, 500
F = pd.read_csv(os.path.join(R, "features_noprunc.csv")); n = len(F)
dur = DC.load()["YFF"]["dW"].astype(float)
pos = F.groupby("sentence_id").cumcount().values
sent = F.sentence_id.values
with h5py.File(os.path.join(R, "hpc_rates498.mat")) as f:
    Yr = f["rates"][:].T.astype(np.float64)
units = pd.read_csv(os.path.join(R, "podcast_counts_528_fixed500_units.csv")).patient.values
NEURAL = {"rates (published)": Yr}
for w in (250, 500, 1000):
    C = sio.loadmat(os.path.join(R, f"podcast_counts_528_fixed{w}.mat"))["counts"].astype(np.float64)
    print(f"fixed{w}: words with any missing neuron {np.isnan(C).any(1).sum()}, missing entries {np.isnan(C).mean():.4f}; filled with neuron mean", flush=True)
    NEURAL[f"fixed {w} ms"] = np.where(np.isnan(C), np.nanmean(C, 0, keepdims=True), C)
E_ = {k: pd.read_csv(os.path.join(R, "npy_csv", v)).values[:n].astype(np.float64) for k, v in FILES.items()}
ok = ~np.isnan(Yr).any(1) & np.isfinite(dur) & (dur > 0)
for X in E_.values():
    ok &= np.isfinite(X).all(1) & (np.linalg.norm(X, axis=1) > 0)
for Y in NEURAL.values():
    ok &= np.linalg.norm(Y, axis=1) > 0
idx = np.where(ok)[0]; m = len(idx)
unit = lambda A: A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
ld, pos, sent = np.log(dur[idx]), pos[idx], sent[idx]
E_ = {k: unit(v[idx]) for k, v in E_.items()}
NEURAL = {k: v[idx] for k, v in NEURAL.items()}
print(f"words {m}, pairs {m * (m - 1) // 2}, sentences {len(np.unique(sent))}", flush=True)
A, Bb = np.triu_indices(m, 1)


def to_rank(D):
    r = rankdata(D[A, Bb]).astype(np.float64); r = (r - r.mean()) / r.std()
    Z = np.zeros((m, m)); Z[A, Bb] = r; Z[Bb, A] = r
    return Z


def dc(Z):
    rm = Z.sum(1) / (m - 1); g = Z.sum() / (m * (m - 1))
    D = Z - rm[:, None] - rm[None, :] + g
    np.fill_diagonal(D, 0)
    return D


cap = np.minimum(pos, 40)
pm = np.zeros_like(E_["lex_syn"])
for c in np.unique(cap):
    pm[cap == c] = E_["lex_syn"][cap == c].mean(0)
pm = unit(pm)
print("building RDMs", flush=True)
V = {k: to_rank(1 - v @ v.T) for k, v in E_.items()}
V["dur_sum"] = to_rank(ld[:, None] + ld[None, :])
V["dur_diff"] = to_rank(np.abs(ld[:, None] - ld[None, :]))
V["pos_diff"] = to_rank(np.abs(pos[:, None] - pos[None, :]).astype(float))
V["pos_mean"] = to_rank(1 - pm @ pm.T)
for k, Y in NEURAL.items():
    U = unit(Y); V["N:" + k] = to_rank(1 - U @ U.T)
for k in list(FILES) + ["N:" + k for k in NEURAL]:
    V["dc:" + k] = dc(V[k])
print("RDMs built", flush=True)

rng = np.random.default_rng(7)
_, sid = np.unique(sent, return_inverse=True); S = sid.max() + 1
Ws = np.ones((m, B + 1)); Ww = np.ones((m, B + 1))
for b in range(1, B + 1):
    Ws[:, b] = rng.multinomial(S, np.ones(S) / S)[sid]
    Ww[:, b] = rng.multinomial(m, np.ones(m) / m)


def corr_stack(names, W):
    """weighted correlation matrices, shape (B+1, p, p); pair weight w_i w_j, i<j"""
    cnt = (W.sum(0) ** 2 - (W ** 2).sum(0)) / 2
    q = lambda X: (W * (X @ W)).sum(0) / 2 / cnt
    mu = [q(V[k]) for k in names]; p = len(names)
    S_ = np.zeros((W.shape[1], p, p))
    for i in range(p):
        for j in range(i, p):
            c = q(V[names[i]] * V[names[j]]) - mu[i] * mu[j]
            S_[:, i, j] = S_[:, j, i] = c
    d = np.sqrt(np.einsum("bii->bi", S_))
    return S_ / d[:, :, None] / d[:, None, :]


def partial(Rm, i, ctrl):
    """partial correlation of variable 0 with variable i given ctrl, per bootstrap"""
    sel = [0, i] + ctrl
    P = np.linalg.inv(Rm[:, sel][:, :, sel])
    return -P[:, 0, 1] / np.sqrt(P[:, 0, 0] * P[:, 1, 1])


def analytic(r1, r2, r12, N):
    zd = np.arctanh(r1) - np.arctanh(r2)
    rm = (r1 + r2) / 2                                     # Steiger 1980 pooled; Hittner 2003 uses averaged Fisher z
    def cov(rbar):
        psi = r12 * (1 - 2 * rbar ** 2) - .5 * rbar ** 2 * (1 - 2 * rbar ** 2 - r12 ** 2)
        return psi / (1 - rbar ** 2) ** 2
    st = zd * np.sqrt(N - 3) / np.sqrt(2 - 2 * cov(rm))
    hi = zd * np.sqrt(N - 3) / np.sqrt(2 - 2 * cov(np.tanh((np.arctanh(r1) + np.arctanh(r2)) / 2)))
    r2m = (r1 ** 2 + r2 ** 2) / 2; f = min((1 - r12) / (2 * (1 - r2m)), 1); h = (1 - f * r2m) / (1 - r2m)
    me = zd * np.sqrt((N - 3) / (2 * (1 - r12) * h))
    c = ((r12 - .5 * r1 * r2) * (1 - r1 ** 2 - r2 ** 2 - r12 ** 2) + r12 ** 3) / ((1 - r1 ** 2) * (1 - r2 ** 2))
    def fz(r, s):
        z = np.arctanh(r); return np.tanh(z + s * 1.96 / np.sqrt(N - 3))
    l1, u1, l2, u2 = fz(r1, -1), fz(r1, 1), fz(r2, -1), fz(r2, 1)
    d = r1 - r2
    L = d - np.sqrt((r1 - l1) ** 2 + (u2 - r2) ** 2 - 2 * c * (r1 - l1) * (u2 - r2))
    U = d + np.sqrt((u1 - r1) ** 2 + (r2 - l2) ** 2 - 2 * c * (u1 - r1) * (r2 - l2))
    return {"steiger_z": st, "hittner_z": hi, "meng_z": me, "zou_lo": L, "zou_hi": U,
            "steiger_P": 2 * norm.sf(abs(st)), "meng_P": 2 * norm.sf(abs(me))}


def summ(x):
    d = x[1:]; P = min(1., 2 * min((1 + np.sum(d <= 0)) / (B + 1), (1 + np.sum(d >= 0)) / (B + 1)))
    return d.std(), np.percentile(d, 2.5), np.percentile(d, 97.5), P


rows = []
CTRL = {"raw": [], "given duration": ["dur_sum", "dur_diff"], "given duration + position": ["dur_sum", "dur_diff", "pos_diff", "pos_mean"]}
for nk in NEURAL:
    for pk, (a, b) in PAIRS.items():
        for pre, ctrls in [("", CTRL), ("dc:", {"double-centered": []})]:
            for cn, ctrl in ctrls.items():
                names = [pre + "N:" + nk, pre + a, pre + b] + ctrl
                Rs = corr_stack(names, Ws); Rw = corr_stack(names, Ww)
                ci = list(range(3, len(names)))
                get = lambda Rm: (partial(Rm, 1, ci), partial(Rm, 2, ci)) if ci else (Rm[:, 0, 1], Rm[:, 0, 2])
                s1, s2 = get(Rs); w1, w2 = get(Rw)
                r1, r2 = s1[0], s2[0]
                # correlation between the two model RDMs after the same controls
                if ci:
                    P = np.linalg.inv(Rs[:, [1, 2] + ci][:, :, [1, 2] + ci]); r12 = (-P[:, 0, 1] / np.sqrt(P[:, 0, 0] * P[:, 1, 1]))[0]
                else:
                    r12 = Rs[0, 1, 2]
                ds, ls, us, ps = summ(s1 - s2); dw, lw, uw, pw = summ(w1 - w2)
                N = m * (m - 1) // 2
                an = analytic(r1, r2, r12, N); an2 = analytic(r1, r2, r12, m)
                rows.append(dict(neural=nk, level=pk, control=cn, rho_syn=r1, rho_sem=r2, diff=r1 - r2, r_syn_sem=r12,
                                 syn_ci=str(np.round(np.percentile(s1[1:], [2.5, 97.5]), 4)), sem_ci=str(np.round(np.percentile(s2[1:], [2.5, 97.5]), 4)),
                                 sent_se=ds, sent_lo=ls, sent_hi=us, sent_P=ps, word_se=dw, word_lo=lw, word_hi=uw, word_P=pw,
                                 steiger_z_pairs=an["steiger_z"], meng_z_pairs=an["meng_z"], hittner_z_pairs=an["hittner_z"], zou_lo_pairs=an["zou_lo"], zou_hi_pairs=an["zou_hi"], steiger_P_pairs=an["steiger_P"],
                                 steiger_z_words=an2["steiger_z"], steiger_P_words=an2["steiger_P"]))
                r_ = rows[-1]
                print(f"{nk:18s} {pk:13s} {cn:26s} syn {r1:+.4f} sem {r2:+.4f} diff {r1 - r2:+.4f} r12 {r12:+.3f} | sentence boot [{ls:+.4f},{us:+.4f}] P {ps:.3g} | word boot [{lw:+.4f},{uw:+.4f}] P {pw:.3g} | Steiger z pairs {an['steiger_z']:.1f}, z words {an2['steiger_z']:.2f}", flush=True)
                pd.DataFrame(rows).to_csv(os.path.join(OUT, "rsa_compare_syntax_semantics.csv"), index=False)

# neurons and patients, fixed draw of 3,000 words
wd = np.sort(np.random.default_rng(11).choice(m, 3000, replace=False)); a3, b3 = np.triu_indices(3000, 1)
rk = lambda D: rankdata(D[a3, b3])
M3 = {k: rk(1 - v[wd] @ v[wd].T) for k, v in E_.items()}
base = np.column_stack([np.ones(len(a3)), rk(ld[wd][:, None] + ld[wd][None, :]), rk(np.abs(ld[wd][:, None] - ld[wd][None, :]))])
Q, _ = np.linalg.qr(base); res = lambda v: v - Q @ (Q.T @ v)
M3r = {k: res(v) for k, v in M3.items()}
del V


def stat(Y):
    U = unit(Y[wd]); y = rk(1 - U @ U.T); yr = res(y); out = []
    for a, b in PAIRS.values():
        out += [np.corrcoef(y, M3[a])[0, 1] - np.corrcoef(y, M3[b])[0, 1], np.corrcoef(yr, M3r[a])[0, 1] - np.corrcoef(yr, M3r[b])[0, 1]]
    return out


pats = np.unique(units); rows2 = []
labels = ["compositional raw", "compositional given duration", "lexical raw", "lexical given duration"]
for nk in ("rates (published)", "fixed 500 ms"):
    Y = NEURAL[nk]; pt = stat(Y)
    g = np.random.default_rng(5)
    neu = [g.integers(0, Y.shape[1], Y.shape[1]) for _ in range(B_NEU)]
    pat = [np.concatenate([np.where(units == p)[0] for p in g.choice(pats, len(pats))]) for _ in range(B_NEU)]
    for name, sets in (("neurons", neu), ("patients", pat)):
        X = np.array(Parallel(n_jobs=20)(delayed(stat)(Y[:, s]) for s in sets))
        for i, l in enumerate(labels):
            d = X[:, i]; P = min(1., 2 * min((1 + np.sum(d <= 0)) / (B_NEU + 1), (1 + np.sum(d >= 0)) / (B_NEU + 1)))
            rows2.append(dict(neural=nk, resample=name, test=l, diff=pt[i], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), P=P))
            print(f"{nk:18s} {name:9s} {l:30s} diff {pt[i]:+.4f} [{rows2[-1]['lo']:+.4f},{rows2[-1]['hi']:+.4f}] P {P:.3g}", flush=True)
        pd.DataFrame(rows2).to_csv(os.path.join(OUT, "rsa_compare_syntax_semantics_neurons.csv"), index=False)
print("done", flush=True)
