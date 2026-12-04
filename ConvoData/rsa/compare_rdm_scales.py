"""
Computes the raw pairwise-distance distribution (cosine distance) of the GPT
embedding RDM for semantic vs syntax, layer 0 vs layer 36, for both the
podcast (root project) and Jabberwocky (pooled canonical) stimuli - this is
NOT the neuron-scaling analysis, just the word-embedding distance scale
itself, to check whether semantic and syntax RDMs occupy comparable ranges.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u rsa/compare_rdm_scales.py
"""
import os
import numpy as np
import pandas as pd

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
SEED = 1
N_PAIRS = 60000


def cosine_distance_pairs(A, pi, pj):
    Ai, Aj = A[pi], A[pj]
    num = np.sum(Ai * Aj, axis=1)
    den = np.linalg.norm(Ai, axis=1) * np.linalg.norm(Aj, axis=1) + 1e-12
    return 1 - num / den


def sample_pairs(n, m, rng):
    seen = set()
    pi = np.empty(m, dtype=int); pj = np.empty(m, dtype=int)
    k = 0
    while k < m:
        i = int(rng.integers(0, n - 1))
        j = int(rng.integers(i + 1, n))
        key = (i, j)
        if key not in seen:
            seen.add(key)
            pi[k] = i; pj[k] = j
            k += 1
    return pi, pj


def describe_distances(name, X, rng):
    n = X.shape[0]
    m = min(N_PAIRS, n * (n - 1) // 2)
    pi, pj = sample_pairs(n, m, rng)
    d = cosine_distance_pairs(X, pi, pj)
    print(f"{name:40s} n_words={n:5d} embed_dim={X.shape[1]:4d}  "
          f"dist: mean={d.mean():.4f} std={d.std():.4f} min={d.min():.4f} "
          f"median={np.median(d):.4f} max={d.max():.4f}")
    return d


def main():
    rng = np.random.default_rng(SEED)

    print("=== PODCAST (root project npy_csv/) ===")
    podcast_csv = os.path.join(PROJECT_ROOT, "npy_csv")
    for label, fname in [("semantic L0", "word_semantic_layer0.csv"), ("syntax L0", "word_syntax_layer0.csv"),
                          ("semantic L36", "word_semantic.csv"), ("syntax L36", "word_syntax.csv")]:
        path = os.path.join(podcast_csv, fname)
        if not os.path.exists(path):
            print(f"{label}: MISSING {path}")
            continue
        X = pd.read_csv(path).values.astype(np.float64)
        describe_distances(f"podcast {label}", X, rng)

    print("\n=== JABBERWOCKY (canonical, pooled) ===")
    jab_csv = os.path.join(PROJECT_ROOT, "Jabberwocky", "SemSynEmbeds", "_canonical", "npy_csv")
    for label, fname in [("semantic L0", "word_semantic_layer0.csv"), ("syntax L0", "word_syntax_layer0.csv"),
                          ("semantic L36", "word_semantic.csv"), ("syntax L36", "word_syntax.csv")]:
        path = os.path.join(jab_csv, fname)
        if not os.path.exists(path):
            print(f"{label}: MISSING {path}")
            continue
        X = pd.read_csv(path).values.astype(np.float64)
        describe_distances(f"jabberwocky {label}", X, rng)


if __name__ == "__main__":
    main()
