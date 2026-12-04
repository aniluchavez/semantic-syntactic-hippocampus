"""
Poisson ridge encoding of word-locked spike COUNTS (podcast), following Franch et al. (bioRxiv
2025.02.21.639601, Methods "Regressing spike counts on word embeddings"), in four variants:

  fixed      counts in [onset+80, onset+330] ms;   log mu = b0 + PC.b
  durpred    counts in [onset+80, offset+80] ms;   log mu = b0 + PC.b + c*dur
  durint     counts in [onset+80, offset+80] ms;   log mu = b0 + PC.b + c*dur + (PC x dur).g   (Franch et al.)
  duroffset  counts in [onset+80, offset+80] ms;   log mu = b0 + PC.b + log(dur)              (fixed offset)

PC = first 100 principal components of the embedding (z-scored); dur = word duration (z-scored within
patient). L2 penalty on PC and PC x dur coefficients; intercept and duration unpenalized.

Evaluation (per neuron): 5 random 80/20 train/test splits; within each training set, 5-fold CV picks
lambda by held-out Poisson log-likelihood; the model refit on the training set at that lambda is scored on
the test set. Statistic = test log-likelihood summed over the 5 splits.
Null: 100 circular shifts (>= 100 words) of the embedding relative to the neural data + duration
(implemented by rolling counts/duration/offset together; identical to shifting the embedding).
dLLH = actual - mean(null); p = (1 + #null >= actual) / 101. A neuron is "fit" if dLLH > 0, p < 0.05 and
McFadden pseudo-R^2 (vs intercept-only, on test data) > 0.

Fitting: batched penalized Newton (IRLS) on GPU across neurons x shifts. With p = [1, PCs], the durint
design is [p, dur*p], so all Hessian blocks come from the shared outer products Z = p p^T weighted by
mu, mu*dur and mu*dur^2.

Usage:
    python3 -u encoding/run_podcast_poisson_encoding.py --variant durint --emb semantic:36 [--patients ...] [--n_shift 100]
"""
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
CSV_DIR = os.path.join(ROOT, "npy_csv")
OUT_ROOT = os.path.join(ROOT, "PodcastPoissonEncodingResults")
EMB_FILES = {("semantic", 0): "word_semantic_layer0.csv", ("syntax", 0): "word_syntax_layer0.csv",
             ("semantic", 36): "word_semantic.csv", ("syntax", 36): "word_syntax.csv"}
VARIANTS = {"fixed": ("podcast_counts_528_fixed250.mat", "none"),
            "durpred": ("podcast_counts_528_off80.mat", "pred"),
            "durint": ("podcast_counts_528_off80.mat", "int"),
            "duroffset": ("podcast_counts_528_off80.mat", "offset")}
PATIENTS_ALL = ["UTA", "UTC", "UTE", "YEX", "YEY", "YEZ", "YFA", "YFB", "YFC", "YFD", "YFF", "YFG",
                "YFI", "YFK", "YFU", "YFX"]
PATIENTS_12 = ["UTA", "YEX", "YEY", "YEZ", "YFA", "YFB", "YFC", "YFD", "YFF", "YFI", "YFK", "YFU"]
NPC, N_OUTER, TEST_FRAC, N_INNER, SEED, ALPHA = 100, 5, 0.2, 5, 1, 0.05
N_SHIFT, MIN_SHIFT = 100, 100
LAMBDAS = np.logspace(7, -1, 17)          # descending: warm-start from heavily penalized fits
MAX_ITER, TOL = 30, 1e-7
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.float64


def zs(a):
    return (a - a.mean(0)) / (a.std(0) + 1e-12)


def pcs(X):
    U, S, _ = np.linalg.svd(zs(X), full_matrices=False)
    return (U * S)[:, :NPC]


def poisson_ll(y, eta):
    return (y * eta - torch.exp(eta) - torch.lgamma(y + 1)).sum(-1)


def fit_path(P, Z, Y, O, D, mode, Pte, Yte, Ote, Dte, lambdas):
    """Batched penalized Poisson fits along a descending lambda path; returns test LL [nLam x B].
    P [n x p] shared design [1, PCs] (Z its rowwise outer products), Y/O/D [B x n] counts/offset/duration.
    mode: 'none' (also used for offset), 'pred' (+ c*dur), 'int' (+ dur*[1, PCs])."""
    B, p = Y.shape[0], P.shape[1]
    q = {"none": p, "pred": p + 1, "int": 2 * p}[mode]
    pen = torch.ones(q, dtype=DT, device=DEV)
    pen[0] = 0
    if mode != "none":
        pen[p] = 0                                   # duration main effect unpenalized
    beta = torch.zeros(B, q, dtype=DT, device=DEV)
    beta[:, 0] = torch.log((Y.sum(1) + 0.5) / torch.exp(O).sum(1))

    def eta_of(beta, P, O, D):
        e = beta[:, :p] @ P.T + O
        if mode == "pred":
            e = e + beta[:, p:p + 1] * D
        elif mode == "int":
            e = e + D * (beta[:, p:] @ P.T)
        return e.clamp(max=30)

    out = torch.empty(len(lambdas), B, dtype=DT, device=DEV)
    for li, lam in enumerate(lambdas):
        L = lam * pen
        for _ in range(MAX_ITER):
            mu = torch.exp(eta_of(beta, P, O, D))
            r = Y - mu
            g = torch.empty(B, q, dtype=DT, device=DEV)
            H = torch.empty(B, q, q, dtype=DT, device=DEV)
            g[:, :p] = r @ P
            H[:, :p, :p] = (mu @ Z).view(B, p, p)
            if mode == "pred":
                g[:, p] = (r * D).sum(1)
                hc = (mu * D) @ P
                H[:, :p, p] = hc
                H[:, p, :p] = hc
                H[:, p, p] = (mu * D * D).sum(1)
            elif mode == "int":
                g[:, p:] = (r * D) @ P
                H12 = ((mu * D) @ Z).view(B, p, p)
                H[:, :p, p:] = H12
                H[:, p:, :p] = H12
                H[:, p:, p:] = ((mu * D * D) @ Z).view(B, p, p)
            g = g - beta * L
            H = H + torch.diag(L)
            step = torch.linalg.solve(H, g.unsqueeze(-1)).squeeze(-1)
            beta = beta + step
            if step.abs().max() < TOL:
                break
        out[li] = poisson_ll(Yte, eta_of(beta, Pte, Ote, Dte))
    return out


def outer_inner_splits(n, rng):
    outers = []
    for _ in range(N_OUTER):
        perm = rng.permutation(n)
        nte = int(round(TEST_FRAC * n))
        te, tr = np.sort(perm[:nte]), np.sort(perm[nte:])
        inner = [(tr[a], tr[b]) for a, b in KFold(N_INNER, shuffle=True, random_state=int(rng.integers(1e9))).split(tr)]
        outers.append((tr, te, inner))
    return outers


def evaluate(P, Y, O, D, mode, splits, chunk, lambdas):
    """Nested-CV test LL summed over outer splits [B], and chosen lambda index per split [N_OUTER x B]."""
    B = Y.shape[0]
    total = torch.zeros(B, dtype=DT, device=DEV)
    best = torch.empty(len(splits), B, dtype=torch.long, device=DEV)
    for k, (tr, te, inner) in enumerate(splits):
        for s in range(0, B, chunk):
            sl = slice(s, s + chunk)
            Ys, Os, Ds = Y[sl], O[sl], D[sl]
            cv = 0
            for a, b in inner:
                Pa = P[a]
                cv = cv + fit_path(Pa, (Pa[:, :, None] * Pa[:, None, :]).reshape(len(a), -1),
                                   Ys[:, a], Os[:, a], Ds[:, a], mode, P[b], Ys[:, b], Os[:, b], Ds[:, b], lambdas)
            bi = cv.argmax(0)
            Pt = P[tr]
            test = fit_path(Pt, (Pt[:, :, None] * Pt[:, None, :]).reshape(len(tr), -1),
                            Ys[:, tr], Os[:, tr], Ds[:, tr], mode, P[te], Ys[:, te], Os[:, te], Ds[:, te], lambdas)
            total[sl] += test.gather(0, bi[None]).squeeze(0)
            best[k, sl] = bi
    return total, best


def save(res, out_path):
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(res, f)
    os.replace(tmp, out_path)                         # atomic: readers never see a half-written file


def run(variant, emb, patients, n_shift, chunk, rng, out_path, resume=False, counts_override=None, log_dur=False):
    counts_file, mode = VARIANTS[variant]
    if counts_override:
        counts_file = counts_override
    d = sio.loadmat(os.path.join(ROOT, counts_file))
    counts, dur = d["counts"], d["duration"]
    pat = np.array([str(np.ravel(x)[0]).strip() for x in np.ravel(d["patient"])])
    Xraw = pd.read_csv(os.path.join(CSV_DIR, EMB_FILES[emb])).values.astype(np.float64)
    good_emb = np.isfinite(Xraw).all(1)
    PC = np.full((len(Xraw), NPC), np.nan)
    PC[good_emb] = pcs(Xraw[good_emb])
    res = {"log_duration": log_dur, "variant": variant, "embedding_type": emb[0], "layer": emb[1], "counts_file": counts_file,
           "lambdas": LAMBDAS, "n_shift": n_shift, "patients": {}, "complete": False}
    fit_mode = "none" if mode == "offset" else mode
    if resume and os.path.exists(out_path):
        try:
            with open(out_path, "rb") as f:
                prev = pickle.load(f)
            res["patients"] = prev["patients"]
            print(f"  resuming: {list(res['patients'])} already done", flush=True)
        except Exception as e:                        # unreadable partial file -> start over
            print(f"  could not read {out_path} ({e}); starting over", flush=True)
    for p in patients:
        cols = np.where(pat == p)[0]
        if len(cols) == 0:
            raise ValueError(f"no units for patient {p}")
        rows = np.where(good_emb & np.isfinite(counts[:, cols]).all(1) & (dur[:, cols[0]] > 0))[0]
        n, U = len(rows), len(cols)
        if p in res["patients"]:                      # done earlier: replay rng draws so later patients match
            outer_inner_splits(n, rng)
            rng.integers(MIN_SHIFT, n - MIN_SHIFT, size=n_shift)
            continue
        P = torch.tensor(np.c_[np.ones(n), zs(PC[rows])], dtype=DT, device=DEV)
        Y = torch.tensor(counts[np.ix_(rows, cols)].T, dtype=DT, device=DEV)
        dsec = dur[rows, cols[0]]
        D = torch.tensor(np.tile(zs(np.log(dsec) if log_dur else dsec), (U, 1)), dtype=DT, device=DEV)
        O = torch.tensor(np.tile(np.log(dsec) if mode == "offset" else np.zeros(n), (U, 1)), dtype=DT, device=DEV)
        splits = outer_inner_splits(n, rng)
        t0 = time.time()
        actual, best = evaluate(P, Y, O, D, fit_mode, splits, chunk, LAMBDAS)
        null_int, _ = evaluate(P[:, :1], Y, O, D, "none", splits, chunk, np.array([0.0]))   # intercept (+offset)
        base = null_int
        if mode in ("pred", "int"):
            base, _ = evaluate(P[:, :1], Y, O, D, "pred", splits, chunk, np.array([0.0]))    # intercept + duration
        # circular-shift null: roll (counts, offset, duration) together relative to the embedding
        shifts = rng.integers(MIN_SHIFT, n - MIN_SHIFT, size=n_shift)
        null = torch.empty(n_shift, U, dtype=DT, device=DEV)
        per = max(1, chunk // U)
        for s in range(0, n_shift, per):
            ks = shifts[s:s + per]
            Yp = torch.cat([torch.roll(Y, int(k), 1) for k in ks])
            Op = torch.cat([torch.roll(O, int(k), 1) for k in ks])
            Dp = torch.cat([torch.roll(D, int(k), 1) for k in ks])
            null[s:s + len(ks)] = evaluate(P, Yp, Op, Dp, fit_mode, splits, chunk, LAMBDAS)[0].view(len(ks), U)
        dll = (actual - null.mean(0)).cpu().numpy()
        pval = ((1 + (null >= actual).sum(0)) / (1 + n_shift)).cpu().numpy()
        r2 = (1 - actual / null_int).cpu().numpy()                 # McFadden pseudo-R^2 vs intercept-only
        fit = (dll > 0) & (pval < ALPHA) & (r2 > 0)
        res["patients"][p] = {"columns": cols, "n_words": n, "testLL": actual.cpu().numpy(),
                              "testLL_baseline": base.cpu().numpy(), "testLL_intercept": null_int.cpu().numpy(),
                              "nullLL": null.cpu().numpy(), "shifts": shifts, "deltaLLH": dll, "pval": pval,
                              "mcfadden_r2": r2, "is_fit": fit, "best_lambda_idx": best.cpu().numpy()}
        save(res, out_path)                             # checkpoint after every patient
        edge = int(np.isin(best.cpu().numpy(), [0, len(LAMBDAS) - 1]).sum())
        print(f"  {p}: {U} units, {n} words, {int(fit.sum())} fit, lambda at grid edge {edge}/{best.numel()}, "
              f"{time.time() - t0:.0f}s", flush=True)
    fit = np.concatenate([r["is_fit"] for r in res["patients"].values()])
    print(f"{variant} {emb[0]} layer {emb[1]}: {fit.sum()} / {len(fit)} = {100 * fit.mean():.1f}% fit", flush=True)
    res["complete"] = True
    save(res, out_path)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--emb", nargs="+", default=["semantic:0", "syntax:0", "semantic:36", "syntax:36"])
    ap.add_argument("--patients", nargs="+", default=PATIENTS_12, help="patient IDs, or 'all' for all 16")
    ap.add_argument("--n_shift", type=int, default=N_SHIFT)
    ap.add_argument("--chunk", type=int, default=1000, help="models fit at once on the GPU")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", action="store_true", help="skip patients already saved in the output file")
    ap.add_argument("--log_dur", action="store_true", help="use z-scored log(duration) instead of z-scored duration")
    ap.add_argument("--counts", default=None, help="override the variant's counts file (e.g. another fixed window)")
    args = ap.parse_args()
    os.makedirs(OUT_ROOT, exist_ok=True)
    if args.patients == ["all"]:
        args.patients = PATIENTS_ALL
    for e in args.emb:
        t, l = e.split(":")
        rng = np.random.default_rng(SEED)          # same splits and shifts for every embedding
        print(f"=== {args.variant}: {t} layer {l} ===", flush=True)
        run(args.variant, (t, int(l)), args.patients, args.n_shift, args.chunk, rng,
            os.path.join(OUT_ROOT, f"poisson_{args.variant}_{t}_layer{l}{args.tag}.pkl"), args.resume, args.counts, args.log_dur)


if __name__ == "__main__":
    main()
