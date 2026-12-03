"""
Simulated demo dataset (no patient data) for the semantic/syntactic encoding code.

Builds, with a fixed seed:
  - 1,200 "words", each with a duration (s)
  - four word embeddings, 32 dimensions each, in the same roles as the real ones:
      semantic_L0, syntax_L0   (lexical: noisier, weaker structure)
      semantic_L36, syntax_L36 (compositional: cleaner structure)
    built from hidden semantic factors S and syntactic factors T
  - 40 simulated hippocampal neurons, 10 of each ground-truth type:
      semantic    firing depends on S (meaning)
      syntax      firing depends on T (structure)
      interaction firing depends on the product S1 x T1 (nonlinear mixing) plus weak main effects
      none        firing unrelated to either (noise)
    spike counts ~ Poisson(duration x rate), rate = exp(baseline + tuning)

Writes demo/data/demo_dataset.npz:
  emb_semantic_L0, emb_syntax_L0, emb_semantic_L36, emb_syntax_L36   [words x 32]
  counts [words x neurons], rates [words x neurons] (spikes/s), duration [words]
  truth [neurons] (ground-truth type), seed

Usage:
    python3 demo/make_demo_data.py
"""
import os
import numpy as np

SEED = 2026
N_WORDS, DIM, N_PER_TYPE = 1200, 32, 10
N_FACTORS = 4
TYPES = ["semantic", "syntax", "interaction", "none"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "demo_dataset.npz")


def embed(F, rng, noise):
    """Linear map of hidden factors into DIM dimensions plus isotropic noise.
    Factor 1 gets the largest loading so it dominates PC1."""
    scale = np.array([3.0, 2.0, 1.5, 1.0])[: F.shape[1]]
    A = rng.normal(size=(F.shape[1], DIM))
    return (F * scale) @ A + noise * rng.normal(size=(len(F), DIM))


def main():
    rng = np.random.default_rng(SEED)
    S = rng.normal(size=(N_WORDS, N_FACTORS))           # hidden semantic factors
    T = rng.normal(size=(N_WORDS, N_FACTORS))           # hidden syntactic factors
    duration = np.exp(rng.normal(np.log(0.28), 0.35, N_WORDS))   # ~280 ms words

    emb = {
        "emb_semantic_L36": embed(S, rng, noise=1.0),
        "emb_syntax_L36": embed(T, rng, noise=1.0),
        "emb_semantic_L0": embed(S, rng, noise=6.0),    # lexical: same factors, much noisier
        "emb_syntax_L0": embed(T, rng, noise=6.0),
    }

    truth = np.repeat(TYPES, N_PER_TYPE)
    n_neurons = len(truth)
    base = np.log(rng.uniform(3, 10, n_neurons))         # baseline rates 3-10 spikes/s
    gain = 0.25
    drive = np.zeros((N_WORDS, n_neurons))
    for j, t in enumerate(truth):
        w = rng.normal(size=2)
        w /= np.linalg.norm(w)
        if t == "semantic":
            drive[:, j] = gain * (S[:, :2] @ w)
        elif t == "syntax":
            drive[:, j] = gain * (T[:, :2] @ w)
        elif t == "interaction":
            drive[:, j] = gain * (S[:, 0] * T[:, 0]) * rng.choice([-1, 1]) \
                + 0.08 * (S[:, 0] * w[0] + T[:, 0] * w[1])
    rate = np.exp(base + drive)
    counts = rng.poisson(rate * duration[:, None])
    rates = counts / duration[:, None]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, counts=counts.astype(np.int32), rates=rates, duration=duration,
                        truth=truth, seed=SEED, **emb)
    print(f"wrote {OUT}: {N_WORDS} words, {n_neurons} neurons "
          f"({', '.join(f'{N_PER_TYPE} {t}' for t in TYPES)}), embeddings {DIM}-d")


if __name__ == "__main__":
    main()
