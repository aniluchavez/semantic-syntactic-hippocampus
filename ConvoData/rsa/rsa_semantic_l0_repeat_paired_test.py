"""
Paired version of rsa_semantic_l0_exclude_repeats.py.

The original script compared rho from two INDEPENDENTLY drawn pair samples
(unrestricted vs distinct-word-only), so the observed shift (-0.0151 vs
-0.0117) confounds (a) genuinely removing any same-word-pair bias with
(b) ordinary sampling noise between two different draws of 60000 pairs.

This version draws ONE unrestricted sample of pairs, computes rho on the
full sample and on the same subset with same-word pairs masked out, and
bootstraps the delta (rho_all - rho_distinct) directly by resampling pair
indices with replacement -- giving a clean paired estimate of how much
same-word pairs are actually contributing to the negative correlation.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u rsa/rsa_semantic_l0_repeat_paired_test.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import run_jabberwocky_rsa as jrsa
import run_podcast_rsa as prsa

N_PERM = 1000
N_BOOT = 2000
SEED = 1
M_PAIRS = 60000
PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"


def main():
    rates = prsa.load_rates()
    X, Y, n_dropped = prsa.load_aligned("semantic", 0, rates)

    meta = pd.read_csv(os.path.join(PROJECT_ROOT, "npy_csv", "word_meta.csv"))
    words_full = meta["Word"].astype(str).str.strip().str.lower().tolist()
    Xraw = pd.read_csv(os.path.join(PROJECT_ROOT, "npy_csv", "word_semantic_layer0.csv")).values.astype(np.float64)
    n_align = min(len(Xraw), rates.shape[0])
    Xraw, Yraw = Xraw[:n_align], rates[:n_align]
    good = ~np.any(np.isnan(Xraw), axis=1) & ~np.any(np.isnan(Yraw), axis=1)
    words = np.array([words_full[i] for i in range(n_align) if good[i]])
    assert len(words) == X.shape[0], f"word list length {len(words)} != X rows {X.shape[0]}"

    n_words, n_neurons = Y.shape
    print(f"n_words={n_words}  n_neurons={n_neurons}  n_distinct_word_types={len(set(words))}")

    rng = np.random.default_rng(SEED)
    pi, pj = jrsa.sample_pairs(n_words, M_PAIRS, rng)
    same_word = words[pi] == words[pj]
    print(f"drew {M_PAIRS} unrestricted pairs; {same_word.sum()} ({100*same_word.mean():.2f}%) are same-word pairs")

    dGPT = jrsa.cosine_distance_pairs(X, pi, pj)
    dHIP = jrsa.cosine_distance_pairs(Y, pi, pj)

    rho_all = spearmanr(dGPT, dHIP).correlation
    rho_distinct = spearmanr(dGPT[~same_word], dHIP[~same_word]).correlation
    delta_obs = rho_all - rho_distinct
    print(f"\nrho_all (unrestricted, N={len(dGPT)}) = {rho_all:.5f}")
    print(f"rho_distinct (same pairs, same-word masked out, N={(~same_word).sum()}) = {rho_distinct:.5f}")
    print(f"observed delta (rho_all - rho_distinct) = {delta_obs:.5f}")

    # Permutation p-values for each (shuffle neural row assignment), for reference
    null_all = np.empty(N_PERM)
    null_distinct = np.empty(N_PERM)
    for s in range(N_PERM):
        perm = rng.permutation(n_words)
        dHIP_sh = jrsa.cosine_distance_pairs(Y[perm], pi, pj)
        null_all[s] = spearmanr(dGPT, dHIP_sh).correlation
        null_distinct[s] = spearmanr(dGPT[~same_word], dHIP_sh[~same_word]).correlation
    p_all = (np.sum(np.abs(null_all) >= np.abs(rho_all)) + 1) / (N_PERM + 1)
    p_distinct = (np.sum(np.abs(null_distinct) >= np.abs(rho_distinct)) + 1) / (N_PERM + 1)
    print(f"\nrho_all perm p = {p_all:.4f}")
    print(f"rho_distinct perm p = {p_distinct:.4f}")

    # Paired bootstrap over the SAME drawn pairs: resample pair indices with
    # replacement, recompute rho_all and rho_distinct (masking within the
    # resample) each time, track the delta's sampling distribution.
    m = len(dGPT)
    deltas = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, m, size=m)
        dG_b, dH_b, sw_b = dGPT[idx], dHIP[idx], same_word[idx]
        r_all_b = spearmanr(dG_b, dH_b).correlation
        r_dist_b = spearmanr(dG_b[~sw_b], dH_b[~sw_b]).correlation
        deltas[b] = r_all_b - r_dist_b

    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
    p_delta = (np.sum(deltas <= 0) + 1) / (N_BOOT + 1) if delta_obs > 0 else (np.sum(deltas >= 0) + 1) / (N_BOOT + 1)
    print(f"\nbootstrap delta: mean={deltas.mean():.5f}  95% CI=[{ci_lo:.5f}, {ci_hi:.5f}]  "
          f"one-sided p(delta<=0 given obs>0)={p_delta:.4f}  (N_boot={N_BOOT})")


if __name__ == "__main__":
    main()
