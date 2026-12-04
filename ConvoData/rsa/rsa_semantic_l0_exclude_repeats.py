"""
Tests whether the podcast layer-0 semantic RDM anti-correlation (ρ=-0.015,
p=0.003 at full population, see rsa_full_population_permtest.py) survives
excluding same-word-type pairs from the RSA word-pair sample.

Motivation: layer-0 (static) GPT-2 embeddings give every occurrence of a
word type the identical vector, so any two tokens of the same word have
dGPT=0 by construction. If hippocampal responses to repeated words drift
across occurrences (e.g. repetition suppression, distinct episodic
context per occurrence), that would inject neural distance specifically
into these same-word pairs without a matching embedding-space signal,
which could bias the RSA correlation negative as an artifact of pooling
same-word-type pairs together with genuinely-different-word pairs. This
is a competing explanation to the "repulsive/pattern-separation" account
(hippocampus actively decorrelates similar-but-distinct concepts), which
predicts the anti-correlation should NOT depend on including repeated-word
pairs, since it concerns genuinely distinct concepts being pushed apart.

Reruns the exact full-population permutation test from
rsa_full_population_permtest.py / run_podcast_rsa.py's sample_pairs +
cosine_distance_pairs machinery, but drawing pairs only from DISTINCT word
types (case-insensitive match on the aligned npy_csv/word_meta.csv "Word"
column), semantic layer 0 only.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u rsa/rsa_semantic_l0_exclude_repeats.py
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
SEED = 1
PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"


def sample_pairs_distinct_word(words, n, m, rng):
    """Same rejection-sampling scheme as jrsa.sample_pairs, but also
    rejects any pair (i, j) where words[i].lower() == words[j].lower()."""
    seen = set()
    pi = np.empty(m, dtype=int)
    pj = np.empty(m, dtype=int)
    k = 0
    tries = 0
    max_tries = m * 200
    while k < m and tries < max_tries:
        tries += 1
        i = int(rng.integers(0, n - 1))
        j = int(rng.integers(i + 1, n))
        if words[i] == words[j]:
            continue
        key = (i, j)
        if key not in seen:
            seen.add(key)
            pi[k] = i
            pj[k] = j
            k += 1
    if k < m:
        pi, pj = pi[:k], pj[:k]
        print(f"  [warn] only found {k}/{m} distinct-word pairs after {tries} tries")
    return pi, pj


def main():
    rates = prsa.load_rates()
    X, Y, n_dropped = prsa.load_aligned("semantic", 0, rates)

    meta = pd.read_csv(os.path.join(PROJECT_ROOT, "npy_csv", "word_meta.csv"))
    words_full = meta["Word"].astype(str).str.strip().str.lower().tolist()
    # reapply the exact same NaN-drop mask load_aligned used, at the same length
    Xraw = pd.read_csv(os.path.join(PROJECT_ROOT, "npy_csv", "word_semantic_layer0.csv")).values.astype(np.float64)
    n_align = min(len(Xraw), rates.shape[0])
    Xraw, Yraw = Xraw[:n_align], rates[:n_align]
    good = ~np.any(np.isnan(Xraw), axis=1) & ~np.any(np.isnan(Yraw), axis=1)
    words = [words_full[i] for i in range(n_align) if good[i]]
    assert len(words) == X.shape[0], f"word list length {len(words)} != X rows {X.shape[0]}"

    n_words, n_neurons = Y.shape
    print(f"n_words={n_words}  n_neurons={n_neurons}  n_distinct_word_types={len(set(words))}")

    rng = np.random.default_rng(SEED)
    m = 60000
    pi, pj = sample_pairs_distinct_word(words, n_words, m, rng)
    n_same = sum(1 for a, b in zip(*jrsa.sample_pairs(n_words, m, np.random.default_rng(SEED)))
                 if words[a] == words[b])
    print(f"  drew {len(pi)} distinct-word pairs "
          f"(for reference: an equal-size same-seed unrestricted sample had ~{n_same} same-word pairs)")

    dGPT = jrsa.cosine_distance_pairs(X, pi, pj)
    dHIP = jrsa.cosine_distance_pairs(Y, pi, pj)
    rho_obs = spearmanr(dGPT, dHIP).correlation

    null = np.empty(N_PERM)
    for s in range(N_PERM):
        perm = rng.permutation(n_words)
        dHIP_sh = jrsa.cosine_distance_pairs(Y[perm], pi, pj)
        null[s] = spearmanr(dGPT, dHIP_sh).correlation
    p = (np.sum(np.abs(null) >= np.abs(rho_obs)) + 1) / (N_PERM + 1)

    print(f"\nsemantic L0, DISTINCT-WORD-ONLY pairs: rho={rho_obs:.5f}  "
          f"null mean={null.mean():.5f} std={null.std():.5f}  perm p={p:.4f} (n_perm={N_PERM})")
    print("(compare to unrestricted full-population result: rho=-0.01506, p=0.0030)")


if __name__ == "__main__":
    main()
