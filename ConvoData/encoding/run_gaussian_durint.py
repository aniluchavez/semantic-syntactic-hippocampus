"""
Gaussian ridge encoding WITH duration control ("Gaussian durint"): the original Gaussian ridge
(ridge_encoding_core.run_ridge_encoding: firing rates in the original windows, 100 z-scored embedding PCs,
5-fold CV with KFold(shuffle, random_state=1), lambda per neuron from logspace(-3, 5, 15), Gaussian CV
log-likelihood with training-residual variance) plus z-scored log(word duration) (unpenalized) and the 100
PC x log(duration) interactions (penalized).

Nulls (from the same fit): 500 random shuffles (as in the original) and 100 circular shifts (>= 100 words,
or n/5 for very short datasets). Rates and duration are moved together against a fixed embedding, so a
significant neuron is one whose firing the embedding explains beyond word duration. Fitting is per patient
(the duration vector differs by patient).

Data (the original Gaussian inputs):
  podcast  hpc_rates498.mat (528 neurons, YFX clock-fixed), durations from podcast_counts_528_off80.mat
  convo    spike_rates.load_embedding_and_rates (varwin_m100tooffset_p80tooffsetp120), durations = window - 100 (self) / - 40 (other)
  jabber   jabberwocky_spike_rates (listen_p80tooffsetp120_yfxfix), durations from word_dur.npy

Usage:
    python3 -u encoding/run_gaussian_durint.py --dataset podcast --emb semantic:36
    python3 -u encoding/run_gaussian_durint.py --dataset convo --cond other --emb syntax:0
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import time
import pickle
import argparse
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from sklearn.model_selection import KFold

ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
OUT_ROOT = os.path.join(ROOT, "GaussianDurintResults")
LAMBDAS = np.logspace(-3, 5, 15)
NPC, KFOLD, SEED, ALPHA, MIN_SHIFT, MIN_WORDS = 100, 5, 1, 0.05, 100, 50
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.float64


def zs(a):
    return (a - a.mean(0)) / (a.std(0) + 1e-12)


def pcs(X):
    U, S, _ = np.linalg.svd(zs(X), full_matrices=False)
    return (U * S)[:, :NPC]


def cv_loglik(P, D, Y, folds, pen):
    """Best-lambda CV Gaussian LL per neuron for design [P, D*P]. P [n x p], D [n], Y [n x U] (torch)."""
    Xd = torch.cat([P, D[:, None] * P], 1)
    tot = torch.zeros(len(LAMBDAS), Y.shape[1], dtype=DT, device=DEV)
    for tr, te in folds:
        Xtr, Xte, Ytr, Yte = Xd[tr], Xd[te], Y[tr], Y[te]
        G, B = Xtr.T @ Xtr, Xtr.T @ Ytr
        for li, lam in enumerate(LAMBDAS):
            W = torch.linalg.solve(G + lam * pen, B)
            sig2 = (Ytr - Xtr @ W).var(0, unbiased=False) + 1e-8
            r2 = ((Yte - Xte @ W) ** 2).sum(0)
            T = len(te)
            tot[li] += -0.5 * T * np.log(2 * np.pi) - 0.5 * T * torch.log(sig2) - 0.5 * r2 / sig2
    return tot.max(0).values


def run_unit_set(X, Y, dur, rng, n_shuffle, n_shift):
    good = np.isfinite(X).all(1) & np.isfinite(Y).all(1) & np.isfinite(dur) & (dur > 0)
    X, Y, dur = X[good], Y[good], dur[good]
    n, U = Y.shape
    if n < MIN_WORDS:
        return None
    P = torch.tensor(np.c_[np.ones(n), zs(pcs(X))], dtype=DT, device=DEV)
    p = P.shape[1]
    pen = torch.diag(torch.tensor([0.0] + [1.0] * (p - 1) + [0.0] + [1.0] * (p - 1), dtype=DT, device=DEV))
    D = torch.tensor(zs(np.log(dur)), dtype=DT, device=DEV)
    Yt = torch.tensor(Y, dtype=DT, device=DEV)
    folds = [(torch.as_tensor(a, device=DEV), torch.as_tensor(b, device=DEV))
             for a, b in KFold(KFOLD, shuffle=True, random_state=SEED).split(np.arange(n))]
    obs = cv_loglik(P, D, Yt, folds, pen)
    res = {"n_words": n, "n_neurons": U, "cvLL": obs.cpu().numpy()}
    ms = min(MIN_SHIFT, n // 5)
    for kind, N in (("shuffle", n_shuffle), ("shift", n_shift)):
        null = torch.empty(N, U, dtype=DT, device=DEV)
        for i in range(N):
            idx = rng.permutation(n) if kind == "shuffle" else np.roll(np.arange(n), int(rng.integers(ms, n - ms)))
            idx = torch.as_tensor(idx, device=DEV)
            null[i] = cv_loglik(P, D[idx], Yt[idx], folds, pen)          # rates + duration move together
        pv = ((1 + (null >= obs).sum(0)) / (1 + N)).cpu().numpy()
        res[f"pval_{kind}"], res[f"is_sig_{kind}"] = pv, pv < ALPHA
    res["min_shift"] = ms
    return res


# ---------------------------------------------------------------- data loaders (original Gaussian inputs)
def podcast_sets(emb):
    import h5py
    import run_podcast_ridge_encoding as PR
    rates = np.asarray(h5py.File(PR.RATES_PATH, "r")["rates"][:], float).T            # words x 528
    if emb in PR.EMB_FILES:
        Xall = pd.read_csv(os.path.join(PR.CSV_DIR, PR.EMB_FILES[emb])).values.astype(float)
    else:                                                    # other layers: embed_podcast_all_layers.py
        Xall = np.load(os.path.join(ROOT, "npy_csv_layers", f"word_{emb[0]}_layer{emb[1]}.npy")).astype(float)
    d = sio.loadmat(os.path.join(ROOT, "podcast_counts_528_off80.mat"))
    pat = np.array([str(np.ravel(x)[0]).strip() for x in np.ravel(d["patient"])])
    n = min(len(Xall), len(rates))
    for p in dict.fromkeys(pat):
        cols = np.where(pat == p)[0]
        yield p, Xall[:n], rates[:n, cols], d["duration"][:n, cols[0]], cols


def convo_sets(emb, cond):
    import spike_rates as SR
    from run_convo_jabber_poisson import CONVO_PATIENTS
    ext = 100.0 if cond == "self" else 40.0
    for pid in CONVO_PATIENTS:
        data = SR.load_embedding_and_rates(pid, "hippocampus", cond, embedding_type=emb[0], layer=emb[1])
        if data is None:
            continue
        win = SR.load_regress_dur_ms(SR.spike_dir_for(pid))
        dur = win[data["word_meta"]["src_word_row"].values] - ext
        yield pid, data["X"], data["Y"], dur, None


def jabber_sets(emb):
    import jabberwocky_spike_rates as JS
    from run_convo_jabber_poisson import JAB_PATIENTS
    for pid in JAB_PATIENTS:
        data = JS.load_embedding_and_rates(pid, embedding_type=emb[0], layer=emb[1])
        if data is None:
            continue
        wd = np.load(os.path.join(JS.spike_dir_for(pid), "word_dur.npy"))
        yield pid, data["X"], data["Y"], wd[data["word_meta"]["src_word_row"].values], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["podcast", "convo", "jabber"])
    ap.add_argument("--cond", default="listen", choices=["self", "other", "listen"])
    ap.add_argument("--emb", required=True)
    ap.add_argument("--n_shuffle", type=int, default=500)
    ap.add_argument("--n_shift", type=int, default=100)
    ap.add_argument("--patients", nargs="+", default=None)
    args = ap.parse_args()
    t, l = args.emb.split(":")
    emb = (t, int(l))
    cond = args.cond if args.dataset == "convo" else "listen"
    os.makedirs(OUT_ROOT, exist_ok=True)
    out = os.path.join(OUT_ROOT, f"gaussian_durint_{args.dataset}_{cond}_{t}_layer{l}.pkl")
    res = {"dataset": args.dataset, "cond": cond, "embedding_type": t, "layer": int(l), "lambdas": LAMBDAS,
           "n_shuffle": args.n_shuffle, "n_shift": args.n_shift, "patients": {}, "complete": False}
    if os.path.exists(out):
        res["patients"] = pickle.load(open(out, "rb"))["patients"]
    gen = {"podcast": lambda: podcast_sets(emb), "convo": lambda: convo_sets(emb, cond),
           "jabber": lambda: jabber_sets(emb)}[args.dataset]()
    rng = np.random.default_rng(SEED)
    for pid, X, Y, dur, cols in gen:
        if pid in res["patients"] or (args.patients and pid not in args.patients):
            continue
        t0 = time.time()
        r = run_unit_set(X, Y, dur, rng, args.n_shuffle, args.n_shift)
        if r is None:
            print(f"  {pid}: too few words", flush=True)
            continue
        r["columns"] = cols
        res["patients"][pid] = r
        tmp = out + ".tmp"
        pickle.dump(res, open(tmp, "wb"))
        os.replace(tmp, out)
        print(f"  {pid}: {r['n_neurons']} units, {r['n_words']} words | sig shuffle {int(r['is_sig_shuffle'].sum())}, "
              f"shift {int(r['is_sig_shift'].sum())} | {time.time() - t0:.0f}s", flush=True)
    for kind in ("shuffle", "shift"):
        s = np.concatenate([v[f"is_sig_{kind}"] for v in res["patients"].values()])
        print(f"gaussian durint {args.dataset} {cond} {t} L{l} [{kind}]: {s.sum()}/{len(s)} = {100 * s.mean():.1f}%", flush=True)
    res["complete"] = True
    pickle.dump(res, open(out + ".tmp", "wb"))
    os.replace(out + ".tmp", out)


if __name__ == "__main__":
    main()
