"""
Adds cross-validated R^2 (at each neuron's selected lambda) to the Gaussian durint result files, matching
ridge_encoding_core.cv_r2_at_best_lambda: R^2 = 1 - SS_res / SS_tot over all held-out words, with SS_tot
relative to each fold's training mean. Same data, design, folds and lambda grid as run_gaussian_durint.py.

Usage: python3 -u encoding/add_cv_r2_gaussian_durint.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import numpy as np
import torch
from sklearn.model_selection import KFold

import run_gaussian_durint as GD


def cv_r2(X, Y, dur):
    good = np.isfinite(X).all(1) & np.isfinite(Y).all(1) & np.isfinite(dur) & (dur > 0)
    X, Y, dur = X[good], Y[good], dur[good]
    n = len(Y)
    P = torch.tensor(np.c_[np.ones(n), GD.zs(GD.pcs(X))], dtype=GD.DT, device=GD.DEV)
    p = P.shape[1]
    pen = torch.diag(torch.tensor([0.0] + [1.0] * (p - 1) + [0.0] + [1.0] * (p - 1), dtype=GD.DT, device=GD.DEV))
    D = torch.tensor(GD.zs(np.log(dur)), dtype=GD.DT, device=GD.DEV)
    Yt = torch.tensor(Y, dtype=GD.DT, device=GD.DEV)
    Xd = torch.cat([P, D[:, None] * P], 1)
    folds = list(KFold(GD.KFOLD, shuffle=True, random_state=GD.SEED).split(np.arange(n)))
    L = len(GD.LAMBDAS)
    ll = torch.zeros(L, Y.shape[1], dtype=GD.DT, device=GD.DEV)
    ssr = torch.zeros(L, Y.shape[1], dtype=GD.DT, device=GD.DEV)
    sst = torch.zeros(Y.shape[1], dtype=GD.DT, device=GD.DEV)
    for tr, te in folds:
        Xtr, Xte, Ytr, Yte = Xd[tr], Xd[te], Yt[tr], Yt[te]
        G, B = Xtr.T @ Xtr, Xtr.T @ Ytr
        sst += ((Yte - Ytr.mean(0)) ** 2).sum(0)
        for li, lam in enumerate(GD.LAMBDAS):
            W = torch.linalg.solve(G + lam * pen, B)
            sig2 = (Ytr - Xtr @ W).var(0, unbiased=False) + 1e-8
            r2 = ((Yte - Xte @ W) ** 2).sum(0)
            T = len(te)
            ll[li] += -0.5 * T * np.log(2 * np.pi) - 0.5 * T * torch.log(sig2) - 0.5 * r2 / sig2
            ssr[li] += r2
    best = ll.argmax(0)
    return (1 - ssr.gather(0, best[None])[0] / (sst + 1e-12)).cpu().numpy()


def main():
    for f in sorted(os.listdir(GD.OUT_ROOT)):
        if not f.endswith(".pkl"):
            continue
        path = os.path.join(GD.OUT_ROOT, f)
        res = pickle.load(open(path, "rb"))
        emb = (res["embedding_type"], res["layer"])
        gen = {"podcast": lambda: GD.podcast_sets(emb), "convo": lambda: GD.convo_sets(emb, res["cond"]),
               "jabber": lambda: GD.jabber_sets(emb)}[res["dataset"]]()
        for pid, X, Y, dur, _ in gen:
            if pid in res["patients"]:
                res["patients"][pid]["cv_r2"] = cv_r2(X, Y, dur)
        pickle.dump(res, open(path + ".tmp", "wb"))
        os.replace(path + ".tmp", path)
        print(f"added cv_r2 to {f}", flush=True)


if __name__ == "__main__":
    main()
