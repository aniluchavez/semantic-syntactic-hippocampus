"""
Poisson ridge encoding matched to the Gaussian ridge (ridge_encoding_core.run_ridge_encoding):
single 5-fold CV (KFold shuffle, random_state=1), lambda chosen per neuron by the summed held-out
log-likelihood, statistic = that best CV log-likelihood. Each run computes BOTH nulls from the same fit:
  shuffle  random permutations of words (as in the Gaussian ridge)
  shift    circular shifts >= 100 words (keeps slow drifts)
Counts, offset/exposure and duration are permuted or shifted together, against a fixed embedding.

Analyses (--analysis):
  matched   counts in [onset+80, offset+120] (the Gaussian ridge window), offset = log(window length)
            -> same data as the Gaussian rates, only the likelihood differs
  fixed500  counts in [onset+80, onset+580]; PCs only (duration control by equal windows)
  fixed250  counts in [onset+80, onset+330]; PCs only (shorter window: less overlap with neighboring words)
  durint    counts in [onset+80, offset+80]; PCs + log(duration) + PC x log(duration)
            (log duration z-scored; duration and intercept unpenalized; duration control by covariates)

Usage:
    python3 -u encoding/run_podcast_poisson_matched.py --analysis matched --emb semantic:36 [--patients all] [--n_null 100]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import time
import argparse
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from sklearn.model_selection import KFold

import run_podcast_poisson_encoding as R

ANALYSES = {"matched": ("podcast_counts_528.mat", "none", "exposure"),
            "fixed500": ("podcast_counts_528_fixed500.mat", "none", None),
            "fixed250": ("podcast_counts_528_fixed250.mat", "none", None),
            "durint": ("podcast_counts_528_off80.mat", "int", None)}
LAMBDAS = np.logspace(7, -1, 17)
KFOLD, SEED, MIN_SHIFT, ALPHA = 5, 1, 100, 0.05


def cv_stat(P, Y, O, D, mode, folds, chunk, lambdas):
    """Summed held-out LL at each neuron's best lambda (single CV, as in the Gaussian ridge). [B]"""
    B = Y.shape[0]
    out = torch.empty(B, dtype=R.DT, device=R.DEV)
    for s in range(0, B, chunk):
        sl = slice(s, s + chunk)
        cv = 0
        for tr, te in folds:
            Pt = P[tr]
            cv = cv + R.fit_path(Pt, (Pt[:, :, None] * Pt[:, None, :]).reshape(len(tr), -1),
                                 Y[sl][:, tr], O[sl][:, tr], D[sl][:, tr], mode,
                                 P[te], Y[sl][:, te], O[sl][:, te], D[sl][:, te], lambdas)
        out[sl] = cv.max(0).values
    return out


def run(analysis, emb, patients, n_null, chunk, out_path):
    counts_file, mode, offset = ANALYSES[analysis]
    d = sio.loadmat(os.path.join(R.ROOT, counts_file))
    counts, expo, dur = d["counts"], d["exposure"], d["duration"]
    pat = np.array([str(np.ravel(x)[0]).strip() for x in np.ravel(d["patient"])])
    Xraw = pd.read_csv(os.path.join(R.CSV_DIR, R.EMB_FILES[emb])).values.astype(np.float64)
    good_emb = np.isfinite(Xraw).all(1)
    PC = np.full((len(Xraw), R.NPC), np.nan)
    PC[good_emb] = R.pcs(Xraw[good_emb])
    res = {"analysis": analysis, "embedding_type": emb[0], "layer": emb[1], "counts_file": counts_file,
           "lambdas": LAMBDAS, "n_null": n_null, "patients": {}, "complete": False}
    rng = np.random.default_rng(SEED)
    for p in patients:
        cols = np.where(pat == p)[0]
        rows = np.where(good_emb & np.isfinite(counts[:, cols]).all(1) & (dur[:, cols[0]] > 0))[0]
        n, U = len(rows), len(cols)
        P = torch.tensor(np.c_[np.ones(n), R.zs(PC[rows])], dtype=R.DT, device=R.DEV)
        Y = torch.tensor(counts[np.ix_(rows, cols)].T, dtype=R.DT, device=R.DEV)
        D = torch.tensor(np.tile(R.zs(np.log(dur[rows, cols[0]])), (U, 1)), dtype=R.DT, device=R.DEV)
        O0 = np.log(expo[np.ix_(rows, cols)]).T if offset == "exposure" else np.zeros((U, n))
        O = torch.tensor(O0, dtype=R.DT, device=R.DEV)
        folds = list(KFold(KFOLD, shuffle=True, random_state=SEED).split(np.arange(n)))
        t0 = time.time()
        obs = cv_stat(P, Y, O, D, mode, folds, chunk, LAMBDAS)
        base = cv_stat(P[:, :1], Y, O, D, "pred" if mode == "int" else "none", folds, chunk, np.array([0.0]))
        icpt = cv_stat(P[:, :1], Y, O, D, "none", folds, chunk, np.array([0.0]))
        nulls = {}
        per = max(1, chunk // U)
        for kind in ("shuffle", "shift"):
            if kind == "shuffle":
                idx = [torch.as_tensor(rng.permutation(n), device=R.DEV) for _ in range(n_null)]
            else:
                idx = [torch.roll(torch.arange(n, device=R.DEV), int(k))
                       for k in rng.integers(MIN_SHIFT, n - MIN_SHIFT, size=n_null)]
            null = torch.empty(n_null, U, dtype=R.DT, device=R.DEV)
            for s in range(0, n_null, per):
                ii = idx[s:s + per]
                null[s:s + len(ii)] = cv_stat(P, torch.cat([Y[:, j] for j in ii]), torch.cat([O[:, j] for j in ii]),
                                              torch.cat([D[:, j] for j in ii]), mode, folds, chunk,
                                              LAMBDAS).view(len(ii), U)
            nulls[kind] = null
        r = {"columns": cols, "n_words": n, "cvLL": obs.cpu().numpy(), "cvLL_baseline": base.cpu().numpy(),
             "cvLL_intercept": icpt.cpu().numpy(), "mcfadden_r2": (1 - obs / icpt).cpu().numpy()}
        for kind, null in nulls.items():
            pv = ((1 + (null >= obs).sum(0)) / (1 + n_null)).cpu().numpy()
            r[f"nullLL_{kind}"] = null.cpu().numpy()
            r[f"pval_{kind}"] = pv
            r[f"is_sig_{kind}"] = pv < ALPHA
        res["patients"][p] = r
        R.save(res, out_path)
        print(f"  {p}: {U} units, {n} words | sig shuffle-null {int(r['is_sig_shuffle'].sum())}, "
              f"shift-null {int(r['is_sig_shift'].sum())} | {time.time() - t0:.0f}s", flush=True)
    for kind in ("shuffle", "shift"):
        sig = np.concatenate([v[f"is_sig_{kind}"] for v in res["patients"].values()])
        print(f"{analysis} {emb[0]} L{emb[1]} [{kind} null]: {sig.sum()}/{len(sig)} = {100 * sig.mean():.1f}%", flush=True)
    res["complete"] = True
    R.save(res, out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True, choices=list(ANALYSES))
    ap.add_argument("--emb", required=True)
    ap.add_argument("--patients", nargs="+", default=["all"])
    ap.add_argument("--n_null", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    patients = R.PATIENTS_ALL if args.patients == ["all"] else args.patients
    t, l = args.emb.split(":")
    os.makedirs(R.OUT_ROOT, exist_ok=True)
    run(args.analysis, (t, int(l)), patients, args.n_null, args.chunk,
        os.path.join(R.OUT_ROOT, f"poisson_matchedcv_{args.analysis}_{t}_layer{l}{args.tag}.pkl"))


if __name__ == "__main__":
    main()
