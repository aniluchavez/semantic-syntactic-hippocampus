"""
Formal permutation test for whether the full-population RSA correlation
(GPT RDM vs neural RDM, all neurons) significantly diverges from chance,
for both podcast and Jabberwocky, all embedding-type x layer combos.

The saved rsa_{type}_layer{layer}.pkl files only kept summary percentiles
(2.5/97.5) from N_SHUFFLE=50 shuffle draws per neuron-count point - too few
to get a precise p-value, and no permutation was run specifically at the
full (non-subsampled) population. This reruns just the full-population
point: fixed word-pair sample (same seed/logic as run_jabberwocky_rsa.py /
run_podcast_rsa.py), real rho computed once (deterministic, all neurons),
then compares against a null built from N_PERM=1000 word-label permutations
at that same full population size. Empirical two-sided p-value = fraction
of |null rho| >= |observed rho|.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u rsa/rsa_full_population_permtest.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import numpy as np
from scipy.stats import spearmanr

import run_jabberwocky_rsa as jrsa
import run_podcast_rsa as prsa

N_PERM = 1000
SEED = 1


def full_pop_perm_test(X, Y, rng, n_perm=N_PERM):
    n_words, n_neurons = Y.shape
    max_pairs = n_words * (n_words - 1) // 2
    m = min(60000, max_pairs)
    pair_i, pair_j = jrsa.sample_pairs(n_words, m, rng)
    dGPT = jrsa.cosine_distance_pairs(X, pair_i, pair_j)
    dHIP = jrsa.cosine_distance_pairs(Y, pair_i, pair_j)
    rho_obs = spearmanr(dGPT, dHIP).correlation

    null = np.empty(n_perm)
    for s in range(n_perm):
        perm = rng.permutation(n_words)
        dHIP_sh = jrsa.cosine_distance_pairs(Y[perm], pair_i, pair_j)
        null[s] = spearmanr(dGPT, dHIP_sh).correlation

    p = (np.sum(np.abs(null) >= np.abs(rho_obs)) + 1) / (n_perm + 1)
    return rho_obs, null, p


def main():
    print("\n=== Podcast (single patient, 498 neurons) ===")
    rng = np.random.default_rng(SEED)
    rates = prsa.load_rates()
    for embedding_type, layer in [("semantic", 0), ("syntax", 0), ("semantic", 36), ("syntax", 36)]:
        X, Y, _ = prsa.load_aligned(embedding_type, layer, rates)
        rho, null, p = full_pop_perm_test(X, Y, rng)
        print(f"  {embedding_type:9s} L{layer:<3d} n_words={X.shape[0]:5d} n_neurons={Y.shape[1]:4d}  "
              f"rho={rho:.5f}  null mean={null.mean():.5f} std={null.std():.5f}  "
              f"perm p={p:.4f} (n_perm={N_PERM})")


def main_jabberwocky():
    print("\n=== Jabberwocky (pooled across patients) ===")
    rng = np.random.default_rng(SEED)
    for embedding_type, layer in [("semantic", 0), ("syntax", 0), ("semantic", 36), ("syntax", 36)]:
        X, Y, n_words = jrsa.build_pooled_matrix(embedding_type, layer)
        rho, null, p = full_pop_perm_test(X, Y, rng)
        print(f"  {embedding_type:9s} L{layer:<3d} n_words={X.shape[0]:5d} n_neurons={Y.shape[1]:4d}  "
              f"rho={rho:.5f}  null mean={null.mean():.5f} std={null.std():.5f}  "
              f"perm p={p:.4f} (n_perm={N_PERM})")


if __name__ == "__main__":
    import sys
    if "--jabberwocky" in sys.argv:
        main_jabberwocky()
    else:
        main()
        main_jabberwocky()
