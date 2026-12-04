"""
Null-corrected beta magnitudes for the podcast OLS full model (main effects + orthogonalized
interactions, nPC_int = 3), same design as ridge_encoding_core.run_ols_three_models.

Mean |beta| is biased upward by noise (|beta| > 0 even for a null predictor), and the bias is
not equal across blocks. Here firing rates are z-scored per neuron (fully standardized betas),
and a null is built by circularly shifting the firing rates relative to the words (same shift
for all neurons, keeps each neuron's autocorrelation). For each block (semantic, syntax,
interaction) we report observed mean |beta|, null mean |beta|, null-corrected excess, and
permutation p-values for (a) block > null and (b) interaction - main-effect contrasts.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u interactions/beta_null_permtest_podcast.py [--n_perm 1000]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import argparse
import os
import pickle
import numpy as np
from scipy.stats import wilcoxon

import ridge_encoding_core as rec
import run_podcast_encoding_interaction_ols as S

OUT = os.path.join(S.PROJECT_ROOT, "PodcastEncodingInteractionResults", "beta_null_permtest_nPC3.pkl")
MIN_SHIFT = 500  # words; keeps shifted rates far from their true alignment


def design(sem_raw, syn_raw, nPC=3):
    sem_pc = rec.zscore(rec._pc_scores(sem_raw, nPC)[0])
    syn_pc = rec.zscore(rec._pc_scores(syn_raw, nPC)[0])
    n = len(sem_pc)
    Xmain = np.concatenate([sem_pc, syn_pc], axis=1)
    Xint = rec.zscore(rec.orthogonalize_interactions(
        (sem_pc[:, :, None] * syn_pc[:, None, :]).reshape(n, nPC * nPC), Xmain))
    X = np.concatenate([np.ones((n, 1)), Xmain, Xint], axis=1)
    blocks = {"semantic": slice(1, 1 + nPC), "syntax": slice(1 + nPC, 1 + 2 * nPC),
              "interaction": slice(1 + 2 * nPC, 1 + 2 * nPC + nPC * nPC)}
    return X, blocks


def block_mags(P, Y, blocks):
    B = P @ Y
    return {k: np.abs(B[s]).mean(axis=0) for k, s in blocks.items()}   # per neuron


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rates = S.load_rates()
    saved = {}

    for L in (0, 36):
        sem_X, Y = S.load_aligned("semantic", L, rates)
        syn_X, _ = S.load_aligned("syntax", L, rates)
        n = min(len(sem_X), len(syn_X))
        sem_X, syn_X, Y = sem_X[:n], syn_X[:n], Y[:n]
        sd = Y.std(axis=0, ddof=1)
        keep = sd > 0
        Y = (Y[:, keep] - Y[:, keep].mean(0)) / sd[keep]
        X, blocks = design(sem_X, syn_X)
        P = np.linalg.pinv(X)

        obs = block_mags(P, Y, blocks)
        null = {k: np.zeros((args.n_perm, Y.shape[1])) for k in blocks}
        for i in range(args.n_perm):
            Ys = np.roll(Y, rng.integers(MIN_SHIFT, n - MIN_SHIFT), axis=0)
            for k, v in block_mags(P, Ys, blocks).items():
                null[k][i] = v

        print(f"\n=== layer {L}: {n} words x {Y.shape[1]} neurons, {args.n_perm} circular shifts ===")
        exc = {}
        for k in blocks:
            o, nm = obs[k].mean(), null[k].mean()
            p = (1 + np.sum(null[k].mean(1) >= o)) / (1 + args.n_perm)
            exc[k] = obs[k] - null[k].mean(0)          # per-neuron null-corrected excess
            print(f"  {k:11s} obs {o:.4f}  null {nm:.4f}  excess {o - nm:+.4f}  "
                  f"({100 * (o - nm) / nm:+.1f}% of null)  p(block > null) = {p:.4f}")
        saved[L] = {"excess": exc, "p_block": {}, "p_contrast": {}, "obs_mean": {k: obs[k].mean() for k in blocks},
                    "null_mean": {k: null[k].mean() for k in blocks}}
        for k in blocks:
            saved[L]["p_block"][k] = (1 + np.sum(null[k].mean(1) >= obs[k].mean())) / (1 + args.n_perm)
        for m in ("semantic", "syntax"):
            d_obs = obs["interaction"].mean() - obs[m].mean()
            d_null = null["interaction"].mean(1) - null[m].mean(1)
            p2 = (1 + np.sum(np.abs(d_null - d_null.mean()) >= abs(d_obs - d_null.mean()))) / (1 + args.n_perm)
            w = wilcoxon(exc["interaction"], exc[m])
            print(f"  interaction - {m:8s}: raw diff {d_obs:+.4f}, null diff {d_null.mean():+.4f}, "
                  f"corrected {d_obs - d_null.mean():+.4f}, perm p = {p2:.4f} | "
                  f"Wilcoxon on corrected excess p = {w.pvalue:.2g}")
            saved[L]["p_contrast"][m] = p2
    saved["n_perm"] = args.n_perm
    with open(OUT, "wb") as f:
        pickle.dump(saved, f)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
