"""
Simulated demo dataset (no patient data) for the semantic/syntactic encoding code.

Builds, with a fixed seed:
  - 1,500 "words", each with a duration (s) and word properties:
      part of speech (5 classes) and syntactic tree depth  -> driven by hidden SYNTACTIC factors T
      word frequency (Zipf) and a 20-d word vector         -> driven by hidden SEMANTIC factors S
  - GPT-2-like embeddings (64 dimensions) in the same roles as the real ones:
      syntax_L*   = X-bar (syntactic embedding), built from T
      semantic_L* = X - X-bar (semantic embedding), built from S
      original_L* = X = X-bar + semantic part
    L36 (compositional) is clean; L0 (lexical) is much noisier, so less is recoverable from it
  - 200 simulated hippocampal neurons with known tuning:
      30 semantic    firing depends on S (meaning)
      30 syntax      firing depends on T (structure)
      50 mixed       firing depends on both S and T
      30 interaction firing depends on the product S1 x T1 (nonlinear mixing), plus weak main effects
      60 none        firing unrelated to either
    spike counts ~ Poisson(duration x rate), rate = exp(baseline + tuning)

Writes demo/data/demo_dataset.npz

Usage:
    python3 demo/make_demo_data.py
"""
import os
import numpy as np

SEED = 2026
N_WORDS, DIM, N_FACT = 1500, 64, 6
TYPES = {"semantic": 30, "syntax": 30, "mixed": 50, "interaction": 30, "none": 60}
POS_NAMES = np.array(["NOUN", "VERB", "ADJ", "DET", "ADP"])
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "demo_dataset.npz")


def embed(F, rng, noise):
    """Linear map of hidden factors into DIM dimensions plus isotropic noise.
    Earlier factors get larger loadings, so factor 1 dominates PC1."""
    scale = np.linspace(3.0, 1.0, F.shape[1])
    A = rng.normal(size=(F.shape[1], DIM))
    return (F * scale) @ A + noise * rng.normal(size=(len(F), DIM))


def main():
    rng = np.random.default_rng(SEED)
    S = rng.normal(size=(N_WORDS, N_FACT))            # hidden semantic factors
    T = rng.normal(size=(N_WORDS, N_FACT))            # hidden syntactic factors
    duration = np.exp(rng.normal(np.log(0.28), 0.35, N_WORDS))

    # word properties
    pos = POS_NAMES[np.argmax(T[:, :5] + 0.3 * rng.normal(size=(N_WORDS, 5)), axis=1)]
    tree_depth = np.clip(np.round(3 + 1.2 * T[:, 5] + 0.6 * T[:, 0] + 0.5 * rng.normal(size=N_WORDS)), 1, None)
    zipf_freq = 4 + 0.8 * S[:, 0] + 0.4 * S[:, 1] + 0.3 * rng.normal(size=N_WORDS)
    word_vector = S @ rng.normal(size=(N_FACT, 20)) + 0.8 * rng.normal(size=(N_WORDS, 20))
    is_content = np.isin(pos, ["NOUN", "VERB", "ADJ"])

    data = {}
    for lay, noise in (("L36", 1.0), ("L0", 7.0)):
        syn = embed(T, rng, noise)
        sem = embed(S, rng, noise)
        data[f"emb_syntax_{lay}"] = syn
        data[f"emb_semantic_{lay}"] = sem
        data[f"emb_original_{lay}"] = syn + sem

    truth = np.concatenate([[t] * n for t, n in TYPES.items()])
    n_neurons = len(truth)
    base = np.log(rng.uniform(3, 10, n_neurons))      # baseline rates 3-10 spikes/s
    gain = 0.25
    drive = np.zeros((N_WORDS, n_neurons))
    for j, t in enumerate(truth):
        ws, wt = rng.normal(size=2), rng.normal(size=2)
        ws /= np.linalg.norm(ws); wt /= np.linalg.norm(wt)
        if t == "semantic":
            drive[:, j] = gain * (S[:, :2] @ ws)
        elif t == "syntax":
            drive[:, j] = gain * (T[:, :2] @ wt)
        elif t == "mixed":
            a = rng.uniform(0.25, 0.75)
            drive[:, j] = gain * (np.sqrt(a) * (S[:, :2] @ ws) + np.sqrt(1 - a) * (T[:, :2] @ wt))
        elif t == "interaction":
            drive[:, j] = gain * (S[:, 0] * T[:, 0]) * rng.choice([-1, 1]) \
                + 0.08 * (S[:, 0] * ws[0] + T[:, 0] * wt[0])
    rate = np.exp(base + drive)
    counts = rng.poisson(rate * duration[:, None])
    rates = counts / duration[:, None]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, counts=counts.astype(np.int32), rates=rates, duration=duration, truth=truth,
                        pos=pos, tree_depth=tree_depth, zipf_freq=zipf_freq, word_vector=word_vector,
                        is_content=is_content, seed=SEED, **data)
    print(f"wrote {OUT}: {N_WORDS} words, {n_neurons} neurons "
          f"({', '.join(f'{n} {t}' for t, n in TYPES.items())}), embeddings {DIM}-d")


if __name__ == "__main__":
    main()
