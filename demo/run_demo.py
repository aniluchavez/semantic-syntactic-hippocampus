"""
Runs the project's main analyses on the simulated demo dataset (make_demo_data.py), using the
same functions as the real analyses in ConvoData/:

  1. Poisson ridge encoding with duration control ("durint"; run_podcast_poisson_encoding.py):
     nested cross-validation, circular-shift null. Per neuron and embedding: encodes or not.
  2. Semantic x syntactic interaction test (ridge_encoding_core.run_ols_three_models):
     main vs full OLS models, nested F-test, adjusted R^2.
  3. Representational similarity analysis (run_podcast_rsa.run_rsa): embedding RDM vs neural
     RDM as a function of the number of neurons, with a shuffle null.

Because the data are simulated, the ground truth is known, and the script prints how often each
analysis recovers it. Settings are reduced (fewer PCs, shifts and repeats) so the demo runs on a
CPU in a few minutes; the real analyses use the defaults in each script.

Usage (from the repository root):
    python3 demo/make_demo_data.py
    python3 demo/run_demo.py
Outputs: printed summary, demo/output/demo_summary.csv
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ConvoData"))

import ridge_encoding_core as rec                     # noqa: E402
import run_podcast_poisson_encoding as pois           # noqa: E402
import run_podcast_rsa as rsa                         # noqa: E402

DATA = os.path.join(HERE, "data", "demo_dataset.npz")
OUT_DIR = os.path.join(HERE, "output")
SEED = 1

# reduced settings for a quick CPU run
N_PC = 10              # real analysis: 100
N_SHIFT = 40           # real analysis: 100 circular shifts
pois.LAMBDAS = np.logspace(5, -1, 7)
rsa.RSA_PAIR_SAMPLES, rsa.RSA_N_REPEATS, rsa.N_SHUFFLE = 20000, 50, 20
rsa.NEURON_SIZES = [5, 10, 20, 40]

EMBS = [("semantic", "L0"), ("syntax", "L0"), ("semantic", "L36"), ("syntax", "L36")]
LEVEL = {"L0": "lexical", "L36": "compositional"}


def poisson_durint(X, counts, duration, rng):
    """Same model and null as run_podcast_poisson_encoding.run (variant durint, log duration)."""
    torch, DT, DEV = pois.torch, pois.DT, pois.DEV
    n, U = counts.shape
    PC = pois.zs(pois.zs(X) @ np.linalg.svd(pois.zs(X), full_matrices=False)[2].T[:, :N_PC])
    P = torch.tensor(np.c_[np.ones(n), PC], dtype=DT, device=DEV)
    Y = torch.tensor(counts.T, dtype=DT, device=DEV)
    D = torch.tensor(np.tile(pois.zs(np.log(duration)), (U, 1)), dtype=DT, device=DEV)
    O = torch.zeros(U, n, dtype=DT, device=DEV)
    splits = pois.outer_inner_splits(n, rng)
    actual, _ = pois.evaluate(P, Y, O, D, "int", splits, 4000, pois.LAMBDAS)
    null_int, _ = pois.evaluate(P[:, :1], Y, O, D, "none", splits, 4000, np.array([0.0]))
    shifts = rng.integers(pois.MIN_SHIFT, n - pois.MIN_SHIFT, size=N_SHIFT)
    Yp = torch.cat([torch.roll(Y, int(k), 1) for k in shifts])
    Dp = torch.cat([torch.roll(D, int(k), 1) for k in shifts])
    Op = torch.zeros_like(Yp)
    null = pois.evaluate(P, Yp, Op, Dp, "int", splits, 4000, pois.LAMBDAS)[0].view(N_SHIFT, U)
    dll = (actual - null.mean(0)).cpu().numpy()
    pval = ((1 + (null >= actual).sum(0)) / (1 + N_SHIFT)).cpu().numpy()
    r2 = (1 - actual / null_int).cpu().numpy()
    return (dll > 0) & (pval < pois.ALPHA) & (r2 > 0)


def main():
    if not os.path.exists(DATA):
        sys.exit("demo data not found: run  python3 demo/make_demo_data.py  first")
    d = np.load(DATA)
    counts, rates, duration, truth = d["counts"], d["rates"], d["duration"], d["truth"]
    types = ["semantic", "syntax", "interaction", "none"]
    rng = np.random.default_rng(SEED)
    rows = []
    print(f"demo data: {counts.shape[0]} words, {counts.shape[1]} neurons "
          f"(10 each: {', '.join(types)})\n")

    # 1. Poisson durint encoding -------------------------------------------------------------
    print("1. Poisson ridge encoding with duration control (durint), circular-shift null")
    t0 = time.time()
    for kind, lay in EMBS:
        fit = poisson_durint(d[f"emb_{kind}_{lay}"], counts, duration, rng)
        by_type = {t: int(fit[truth == t].sum()) for t in types}
        print(f"   {LEVEL[lay]:13s} {kind:8s}: {int(fit.sum()):2d}/40 encode  | by true type: {by_type}")
        rows.append({"analysis": "poisson_durint", "embedding": f"{kind}_{lay}", "n_sig": int(fit.sum()),
                     **{f"sig_{t}": v for t, v in by_type.items()}})
    print(f"   ({time.time() - t0:.0f} s)\n")

    # 2. Interaction test ----------------------------------------------------------------------
    print("2. Semantic x syntactic interaction test (OLS: main vs full model, nested F-test)")
    for lay in ("L0", "L36"):
        r = rec.run_ols_three_models(d[f"emb_semantic_{lay}"], d[f"emb_syntax_{lay}"], rates,
                                     nPC_int=3, verbose=False)
        sig = r["full"]["is_sig_vs_main"]
        full, main_ = r["full"]["adj_r2"], r["main"]["adj_r2"]
        t = ttest_rel(full, main_)
        by_type = {k: int(sig[truth == k].sum()) for k in types}
        print(f"   {LEVEL[lay]:13s}: interaction beyond main effects in {int(sig.sum()):2d}/40 | by true type: {by_type}")
        print(f"   {'':13s}  mean adjusted R2 full {full.mean():.4f} vs main {main_.mean():.4f} "
              f"(paired t = {t.statistic:.2f}, p = {t.pvalue:.2g}; Wilcoxon p = {wilcoxon(full, main_).pvalue:.2g})")
        rows.append({"analysis": "ols_interaction", "embedding": lay, "n_sig": int(sig.sum()),
                     **{f"sig_{k}": v for k, v in by_type.items()}})
    print()

    # 3. RSA -----------------------------------------------------------------------------------
    print("3. RSA: embedding RDM vs neural RDM (Spearman), by number of neurons; shuffle null")
    for kind, lay in EMBS:
        print(f"   {LEVEL[lay]} {kind}:")
        o = rsa.run_rsa(d[f"emb_{kind}_{lay}"], rates, rng)
        rows.append({"analysis": "rsa", "embedding": f"{kind}_{lay}", "rho_all_neurons": o["rho_mean"][-1],
                     "rho_shuffle": o["shuf_mean"][-1]})

    os.makedirs(OUT_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "demo_summary.csv"), index=False)
    print(f"\nsaved {os.path.join(OUT_DIR, 'demo_summary.csv')}")


if __name__ == "__main__":
    main()
