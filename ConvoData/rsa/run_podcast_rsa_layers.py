"""
Podcast RSA for any GPT-2-large layer (embeddings from embed_podcast_all_layers.py, npy_csv_layers/), same
methods as layers 0/36: full-population permutation test (rsa_full_population_permtest.full_pop_perm_test,
60,000 word pairs, 1,000 word-label permutations, two-sided) and the neuron-decimation scaling curve
(run_podcast_rsa.run_rsa).

Output: PodcastRSAResults/rsa_{type}_layer{L}.pkl (scaling) and rsa_fullpop_{type}_layer{L}.pkl (perm test)

Usage: python3 -u rsa/run_podcast_rsa_layers.py --layers 24
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import argparse
import numpy as np

import run_podcast_rsa as prsa
import rsa_full_population_permtest as perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    args = ap.parse_args()
    rates = prsa.load_rates()
    for L in args.layers:
        for t in ("semantic", "syntax"):
            X = np.load(os.path.join(prsa.PROJECT_ROOT, "npy_csv_layers", f"word_{t}_layer{L}.npy")).astype(np.float64)
            n = min(len(X), rates.shape[0])
            X, Y = X[:n], rates[:n]
            good = ~np.isnan(X).any(1) & ~np.isnan(Y).any(1)
            X, Y = X[good], Y[good]
            rng = np.random.default_rng(perm.SEED)
            rho, null, p = perm.full_pop_perm_test(X, Y, rng)
            print(f"{t} L{L}: {X.shape[0]} words x {Y.shape[1]} neurons | rho = {rho:.5f}, null mean {null.mean():.5f} "
                  f"sd {null.std():.5f}, perm p = {p:.4f}", flush=True)
            with open(os.path.join(prsa.OUT_ROOT, f"rsa_fullpop_{t}_layer{L}.pkl"), "wb") as f:
                pickle.dump({"rho": rho, "null": null, "p": p, "n_words": X.shape[0]}, f)
            res = prsa.run_rsa(X, Y, np.random.default_rng(prsa.SEED))
            with open(os.path.join(prsa.OUT_ROOT, f"rsa_{t}_layer{L}.pkl"), "wb") as f:
                pickle.dump(res, f)


if __name__ == "__main__":
    main()
