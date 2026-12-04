"""
Runs the project's main analyses on the simulated demo dataset (make_demo_data.py), using the
same functions as the real analyses in ConvoData/ (encoding/, common/, rsa/):

  1. Poisson ridge encoding with duration control ("durint"; run_podcast_poisson_encoding.py):
     nested cross-validation, circular-shift null. Per neuron and embedding: encodes or not.
  2. Semantic x syntactic interaction test (ridge_encoding_core.run_ols_three_models):
     main vs interaction-only vs full OLS models, nested F-test, adjusted R^2.
  3. Representational similarity analysis (run_podcast_rsa.run_rsa): embedding RDM vs neural
     RDM as a function of the number of neurons, with a shuffle null.

Because the data are simulated, the ground truth is known, and the script prints how often each
analysis recovers it. Results are saved in the same file formats as the real analyses, so the
real figure scripts can plot them (demo/make_demo_figures.py). Settings are reduced (fewer PCs,
shifts and repeats) so the demo runs on a CPU in a few minutes; the real analyses use the
defaults in each script.

Usage (from the repository root):
    python3 demo/make_demo_data.py
    python3 demo/run_demo.py
Outputs: printed summary, demo/output/demo_summary.csv, demo/output/results/
"""
import os
import sys
import time
import pickle
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ConvoData"))
import convo_paths  # noqa: F401,E402  (ConvoData code folders)

import ridge_encoding_core as rec                     # noqa: E402
import run_podcast_poisson_encoding as pois           # noqa: E402
import run_podcast_rsa as rsa                         # noqa: E402

DATA = os.path.join(HERE, "data", "demo_dataset.npz")
OUT_DIR = os.path.join(HERE, "output")
RES_DIR = os.path.join(OUT_DIR, "results")
SEED = 1

# reduced settings for a quick CPU run
N_PC = 10              # real analysis: 100
N_SHIFT = 40           # real analysis: 100 circular shifts
pois.LAMBDAS = np.logspace(5, -1, 7)
rsa.RSA_PAIR_SAMPLES, rsa.RSA_N_REPEATS, rsa.N_SHUFFLE = 20000, 50, 20
rsa.NEURON_SIZES = [5, 10, 20, 40, 80, 160, 200]

EMBS = [("semantic", 0), ("syntax", 0), ("semantic", 36), ("syntax", 36)]
LEVEL = {0: "lexical", 36: "compositional"}
TYPES = ["semantic", "syntax", "mixed", "interaction", "none"]


def poisson_durint(X, counts, duration, rng):
    """Same model and null as run_podcast_poisson_encoding.run (variant durint, log duration)."""
    torch, DT, DEV = pois.torch, pois.DT, pois.DEV
    n, U = counts.shape
    Xz = pois.zs(X)
    PC = pois.zs(Xz @ np.linalg.svd(Xz, full_matrices=False)[2].T[:, :N_PC])
    P = torch.tensor(np.c_[np.ones(n), PC], dtype=DT, device=DEV)
    Y = torch.tensor(counts.T, dtype=DT, device=DEV)
    D = torch.tensor(np.tile(pois.zs(np.log(duration)), (U, 1)), dtype=DT, device=DEV)
    O = torch.zeros(U, n, dtype=DT, device=DEV)
    splits = pois.outer_inner_splits(n, rng)
    actual, _ = pois.evaluate(P, Y, O, D, "int", splits, 4000, pois.LAMBDAS)
    null_int, _ = pois.evaluate(P[:, :1], Y, O, D, "none", splits, 4000, np.array([0.0]))
    shifts = rng.integers(pois.MIN_SHIFT, n - pois.MIN_SHIFT, size=N_SHIFT)
    null = torch.empty(N_SHIFT, U, dtype=DT, device=DEV)
    per = max(1, 4000 // U)
    for s in range(0, N_SHIFT, per):
        ks = shifts[s:s + per]
        Yp = torch.cat([torch.roll(Y, int(k), 1) for k in ks])
        Dp = torch.cat([torch.roll(D, int(k), 1) for k in ks])
        null[s:s + len(ks)] = pois.evaluate(P, Yp, torch.zeros_like(Yp), Dp, "int", splits, 4000,
                                            pois.LAMBDAS)[0].view(len(ks), U)
    dll = (actual - null.mean(0)).cpu().numpy()
    pval = ((1 + (null >= actual).sum(0)) / (1 + N_SHIFT)).cpu().numpy()
    r2 = (1 - actual / null_int).cpu().numpy()
    return {"is_fit": (dll > 0) & (pval < pois.ALPHA) & (r2 > 0), "pval": pval, "deltaLLH": dll}


def dump(obj, name):
    with open(os.path.join(RES_DIR, name), "wb") as f:
        pickle.dump(obj, f)


def main():
    if not os.path.exists(DATA):
        sys.exit("demo data not found: run  python3 demo/make_demo_data.py  first")
    d = np.load(DATA)
    counts, rates, duration, truth = d["counts"], d["rates"], d["duration"], d["truth"]
    os.makedirs(RES_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    n_by = {t: int((truth == t).sum()) for t in TYPES}
    print(f"demo data: {counts.shape[0]} words, {counts.shape[1]} neurons ({n_by})\n")

    # 1. Poisson durint encoding -------------------------------------------------------------
    print("1. Poisson ridge encoding with duration control (durint), circular-shift null")
    t0 = time.time()
    for kind, lay in EMBS:
        r = poisson_durint(d[f"emb_{kind}_L{lay}"], counts, duration, rng)
        dump(r, f"poisson_durint_{kind}_layer{lay}.pkl")
        fit = r["is_fit"]
        by_type = {t: int(fit[truth == t].sum()) for t in TYPES}
        print(f"   {LEVEL[lay]:13s} {kind:8s}: {int(fit.sum()):3d}/{len(fit)} encode | by true type: {by_type}")
        rows.append({"analysis": "poisson_durint", "embedding": f"{kind}_L{lay}", "n_sig": int(fit.sum()),
                     **{f"sig_{t}": v for t, v in by_type.items()}})
    print(f"   ({time.time() - t0:.0f} s)\n")

    # 2. Interaction test ----------------------------------------------------------------------
    print("2. Semantic x syntactic interaction test (OLS: main vs full model, nested F-test)")
    for lay in (0, 36):
        r = rec.run_ols_three_models(d[f"emb_semantic_L{lay}"], d[f"emb_syntax_L{lay}"], rates,
                                     nPC_int=3, verbose=False)
        dump({"layer": lay, "nPC_int": 3, **r}, f"three_models_ols_layer{lay}_nPC3.pkl")
        sig = r["full"]["is_sig_vs_main"]
        full, main_ = r["full"]["adj_r2"], r["main"]["adj_r2"]
        t = ttest_rel(full, main_)
        by_type = {k: int(sig[truth == k].sum()) for k in TYPES}
        print(f"   {LEVEL[lay]:13s}: interaction beyond main effects in {int(sig.sum()):3d}/{len(sig)} "
              f"| by true type: {by_type}")
        print(f"   {'':13s}  mean adjusted R2 full {full.mean():.4f} vs main {main_.mean():.4f} "
              f"(paired t = {t.statistic:.2f}, p = {t.pvalue:.2g}; Wilcoxon p = {wilcoxon(full, main_).pvalue:.2g})")
        rows.append({"analysis": "ols_interaction", "embedding": f"L{lay}", "n_sig": int(sig.sum()),
                     **{f"sig_{k}": v for k, v in by_type.items()}})
    print()

    # 3. RSA -----------------------------------------------------------------------------------
    print("3. RSA: embedding RDM vs neural RDM (Spearman), by number of neurons; shuffle null")
    for kind, lay in EMBS:
        print(f"   {LEVEL[lay]} {kind}:")
        o = rsa.run_rsa(d[f"emb_{kind}_L{lay}"], rates, rng)
        dump(o, f"rsa_{kind}_layer{lay}.pkl")
        rows.append({"analysis": "rsa", "embedding": f"{kind}_L{lay}", "rho_all_neurons": o["rho_mean"][-1],
                     "rho_shuffle": o["shuf_mean"][-1]})

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "demo_summary.csv"), index=False)
    print(f"\nsaved demo/output/demo_summary.csv and results in demo/output/results/")


if __name__ == "__main__":
    main()
