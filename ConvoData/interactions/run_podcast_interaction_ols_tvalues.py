"""Per-coefficient t values (and block partial F) for the podcast OLS
main / full models (same design as ridge_encoding_core.run_ols_three_models).
Only summary stats printed, never rates."""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os, pickle, numpy as np
from scipy import stats
import ridge_encoding_core as rec
from run_podcast_encoding_interaction_ols import load_rates, load_aligned, OUT_ROOT

nPC = 3
def ols_t(X, Y):
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    B = XtXi @ X.T @ Y
    res = Y - X @ B
    ssr = (res**2).sum(0); df = n - k
    se = np.sqrt(np.outer(np.diag(XtXi), ssr / df))
    t = B / se
    return B, se, t, 2*stats.t.sf(np.abs(t), df), ssr, df

def blockF(X, Y, ssr_full, df_full, lo, hi):
    keep = [c for c in range(X.shape[1]) if not lo <= c < hi]
    Xr = X[:, keep]; Br = np.linalg.lstsq(Xr, Y, rcond=None)[0]
    ssr_r = ((Y - Xr @ Br)**2).sum(0); q = hi - lo
    F = ((ssr_r - ssr_full)/q)/(ssr_full/df_full)
    return F, stats.f.sf(F, q, df_full)

rates = load_rates()
for layer in (0, 36):
    sX, Ys = load_aligned("semantic", layer, rates); yX, _ = load_aligned("syntax", layer, rates)
    n = min(len(sX), len(yX)); sX, yX, Y = sX[:n], yX[:n], Ys[:n]
    sem = rec.zscore(rec._pc_scores(sX, nPC)[0]); syn = rec.zscore(rec._pc_scores(yX, nPC)[0])
    M = np.concatenate([sem, syn], 1)
    I = rec.zscore(rec.orthogonalize_interactions((sem[:, :, None]*syn[:, None, :]).reshape(n, nPC*nPC), M))
    one = np.ones((n, 1))
    names = ["intercept"] + [f"sem{i+1}" for i in range(nPC)] + [f"syn{i+1}" for i in range(nPC)] + \
            [f"sem{i+1}xsyn{j+1}" for i in range(nPC) for j in range(nPC)]
    out = {"layer": layer, "n_words": n, "n_neurons": Y.shape[1], "names": names, "rates": "hpc_rates498.mat (current)"}
    for mname, X in (("main", np.concatenate([one, M], 1)), ("full", np.concatenate([one, M, I], 1))):
        B, se, t, p, ssr, df = ols_t(X, Y)
        d = {"Beta": B, "SE": se, "t": t, "p": p, "df_resid": df}
        groups = {"semantic": (1, 1+nPC), "syntax": (1+nPC, 1+2*nPC)}
        if mname == "full": groups["interaction"] = (1+2*nPC, 1+2*nPC+nPC*nPC)
        for g, (lo, hi) in groups.items():
            d[f"F_{g}"], d[f"Fp_{g}"] = blockF(X, Y, ssr, df, lo, hi)
        out[mname] = d
        print(f"\n=== layer {layer} {mname}  ({n} words, {Y.shape[1]} neurons, df={df})")
        for g in groups: print(f"  block {g:12s} partial F sig: {(d['Fp_'+g]<.05).sum()}")
        for c, nm in enumerate(names[1:X.shape[1]], 1):
            print(f"  {nm:12s} mean|t|={np.abs(t[c]).mean():.2f}  median|t|={np.median(np.abs(t[c])):.2f}  n p<.05={(p[c]<.05).sum():3d} ({100*(p[c]<.05).mean():.1f}%)")
    with open(os.path.join(OUT_ROOT, f"ols_tvalues_layer{layer}_nPC{nPC}.pkl"), "wb") as f: pickle.dump(out, f)
