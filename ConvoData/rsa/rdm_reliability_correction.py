"""
Noise-ceiling / reliability correction for the semantic vs syntax GPT RDMs.

Since the GPT embeddings are deterministic (no repeated trials/subjects to
split-half in the usual RSA sense), reliability is estimated by splitting the
1280 embedding DIMENSIONS into two random halves, computing the cosine-
distance RDM from each half separately (same sampled word pairs), and
Spearman-correlating the two half-RDMs - a representational analog of
psychometric split-half reliability (are the same distance relationships
recoverable from independent subsets of the representational dimensions?).
Averaged over repeats, then Spearman-Brown corrected to estimate the full
(not half-length) embedding's reliability:  reliability = 2r / (1 + r).

This reliability is the ceiling on how well ANY external variable (neural
data included) could possibly correlate with that RDM - classical test
theory attenuation. Since the neural RDM is the same on both sides of a
semantic-vs-syntax comparison, dividing each embedding-RDM's observed
correlation-to-neural-data by sqrt(its own reliability) gives a fairer,
ceiling-corrected comparison between semantic and syntax.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u rsa/rdm_reliability_correction.py
"""
import os
import pickle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
JAB_RSA_DIR = os.path.join(PROJECT_ROOT, "Jabberwocky", "RSAResults")
SEED = 1
N_PAIRS = 60000
N_SPLIT_REPEATS = 30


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


def split_half_reliability(X, rng, n_repeats=N_SPLIT_REPEATS):
    n, d = X.shape
    m = min(N_PAIRS, n * (n - 1) // 2)
    pi, pj = sample_pairs(n, m, rng)
    rs = np.empty(n_repeats)
    dims = np.arange(d)
    for r in range(n_repeats):
        rng.shuffle(dims)
        half_a, half_b = dims[: d // 2], dims[d // 2:]
        da = cosine_distance_pairs(X[:, half_a], pi, pj)
        db = cosine_distance_pairs(X[:, half_b], pi, pj)
        rs[r] = spearmanr(da, db).correlation
    r_half = float(np.mean(rs))
    reliability = 2 * r_half / (1 + r_half)  # Spearman-Brown correction
    return r_half, reliability


def main():
    rng = np.random.default_rng(SEED)

    print("=== Split-half reliability of the GPT embedding RDMs ===")
    reliabilities = {}
    jab_csv = os.path.join(PROJECT_ROOT, "Jabberwocky", "SemSynEmbeds", "_canonical", "npy_csv")
    for embedding_type, layer, fname in [
        ("semantic", 0, "word_semantic_layer0.csv"), ("syntax", 0, "word_syntax_layer0.csv"),
        ("semantic", 36, "word_semantic.csv"), ("syntax", 36, "word_syntax.csv"),
    ]:
        X = pd.read_csv(os.path.join(jab_csv, fname)).values.astype(np.float64)
        r_half, reliability = split_half_reliability(X, rng)
        reliabilities[(embedding_type, layer)] = reliability
        print(f"  jabberwocky {embedding_type:8s} L{layer:<3d} r_half={r_half:.4f}  "
              f"reliability(Spearman-Brown)={reliability:.4f}")

    with open(os.path.join(JAB_RSA_DIR, "gpt_rdm_reliabilities.pkl"), "wb") as f:
        pickle.dump(reliabilities, f)
    print(f"\nSaved reliabilities -> {os.path.join(JAB_RSA_DIR, 'gpt_rdm_reliabilities.pkl')}")

    print("\n=== Ceiling-corrected Jabberwocky RSA-vs-neural rho (at max N=267) ===")
    for embedding_type, layer in [("semantic", 0), ("syntax", 0), ("semantic", 36), ("syntax", 36)]:
        with open(os.path.join(JAB_RSA_DIR, f"rsa_{embedding_type}_layer{layer}.pkl"), "rb") as f:
            res = pickle.load(f)
        rho_raw = res["rho_mean"][-1]
        reliability = reliabilities[(embedding_type, layer)]
        rho_corrected = rho_raw / np.sqrt(reliability) if reliability > 0 else float("nan")
        print(f"  {embedding_type:8s} L{layer:<3d}  raw rho={rho_raw:.4f}   "
              f"reliability={reliability:.4f}   ceiling-corrected rho={rho_corrected:.4f}")


if __name__ == "__main__":
    main()
