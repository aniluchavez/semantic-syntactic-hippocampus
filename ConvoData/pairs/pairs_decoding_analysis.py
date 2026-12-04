"""
PAIRS analysis on DECODING axes (not encoding), correctly matching Raposo,
Kaufman & Churchland (2014)'s feature-based method: train a population-level
linear decoder for semantic content (all neurons jointly -> semantic PC1)
and a separate decoder for syntax content (all neurons jointly -> syntax
PC1), Gram-Schmidt orthogonalize the two decoder weight vectors (they're
nearly but not perfectly orthogonal), then each neuron's coordinate in this
2D orthogonalized decoder space is (semantic_weight, syntax_weight). PAIRS
is run on the angular distribution of these per-neuron decoder weights - a
neuron's weight reflects its contribution to a population-level readout,
not its own individual tuning (which is what the earlier encoding-based
version measured).

Decoders are ridge regression (population firing rates as predictors, CV-
selected lambda) since 498 correlated neural predictors invite overfitting
even with n_words >> n_neurons.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u pairs/pairs_decoding_analysis.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# editable text in Illustrator: TrueType/CID embedding (not Type 3 outlines), Helvetica-metric font,
# and math text in the same font so it stays editable too
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans",
    "mathtext.it": "Nimbus Sans:italic", "mathtext.bf": "Nimbus Sans:bold",
})

import ridge_encoding_core as rec
from pairs_analysis import pairs_test, FIG_DIR

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
RATES_PATH = os.path.join(PROJECT_ROOT, "hpc_rates498.mat")
CSV_DIR = os.path.join(PROJECT_ROOT, "npy_csv")
DECODE_RES_DIR = os.path.join(PROJECT_ROOT, "PodcastEncodingInteractionResults")

EMB_FILES = {
    ("semantic", 0): "word_semantic_layer0.csv", ("syntax", 0): "word_syntax_layer0.csv",
    ("semantic", 36): "word_semantic.csv", ("syntax", 36): "word_syntax.csv",
}
LAMBDA_GRID = np.logspace(-3, 5, 15)
KFOLD = 5
SEED = 1


def load_rates():
    with h5py.File(RATES_PATH, "r") as f:
        rates = f["rates"][:].T
    return rates.astype(np.float64)


def load_aligned(embedding_type, layer, rates):
    X = pd.read_csv(os.path.join(CSV_DIR, EMB_FILES[(embedding_type, layer)])).values.astype(np.float64)
    n = min(len(X), rates.shape[0])
    X, Y = X[:n], rates[:n]
    good = ~np.any(np.isnan(X), axis=1) & ~np.any(np.isnan(Y), axis=1)
    return X[good], Y[good]


def fit_population_decoder(Yneurons, target, lambda_grid, seed=SEED):
    """
    Ridge decoder: target (n_words,) ~ Yneurons (n_words x n_neurons).
    CV-selects lambda by held-out MSE, refits on all data at that lambda.
    Returns weight vector [n_neurons].
    """
    n_words, n_neurons = Yneurons.shape
    Xz = rec.zscore(Yneurons)
    target_z = (target - target.mean()) / (target.std() + 1e-12)

    kf = KFold(n_splits=KFOLD, shuffle=True, random_state=seed)
    mse_by_lambda = np.zeros(len(lambda_grid))
    for tr, te in kf.split(np.arange(n_words)):
        Xtr, Xte = Xz[tr], Xz[te]
        ytr, yte = target_z[tr], target_z[te]
        XtX = Xtr.T @ Xtr
        Xty = Xtr.T @ ytr
        for li, lam in enumerate(lambda_grid):
            w = np.linalg.solve(XtX + lam * np.eye(n_neurons), Xty)
            pred = Xte @ w
            mse_by_lambda[li] += np.mean((pred - yte) ** 2)
    best_lambda = lambda_grid[mse_by_lambda.argmin()]

    XtX_full = Xz.T @ Xz
    Xty_full = Xz.T @ target_z
    w_full = np.linalg.solve(XtX_full + best_lambda * np.eye(n_neurons), Xty_full)
    return w_full, best_lambda


def gram_schmidt(v1, v2):
    """Orthogonalize v2 against v1 (v1 kept as-is); both normalized to unit length."""
    v1u = v1 / np.linalg.norm(v1)
    v2_orth = v2 - np.dot(v2, v1u) * v1u
    v2u = v2_orth / np.linalg.norm(v2_orth)
    return v1u, v2u


def main():
    rates = load_rates()
    for layer in (0, 36):
        print(f"\n=== Podcast layer {layer}: decoding-based PAIRS ===")
        sem_X, Y_sem = load_aligned("semantic", layer, rates)
        syn_X, Y_syn = load_aligned("syntax", layer, rates)
        n = min(len(sem_X), len(syn_X))
        sem_X, syn_X, Y = sem_X[:n], syn_X[:n], Y_sem[:n]

        sem_pc, _ = rec._pc_scores(sem_X, 3)
        syn_pc, _ = rec._pc_scores(syn_X, 3)
        sem_pc1 = rec.zscore(sem_pc)[:, 0]
        syn_pc1 = rec.zscore(syn_pc)[:, 0]

        print("  fitting semantic PC1 decoder (population -> semantic PC1)...")
        w_sem, lam_sem = fit_population_decoder(Y, sem_pc1, LAMBDA_GRID)
        print(f"    best lambda={lam_sem:.3g}")
        print("  fitting syntax PC1 decoder (population -> syntax PC1)...")
        w_syn, lam_syn = fit_population_decoder(Y, syn_pc1, LAMBDA_GRID)
        print(f"    best lambda={lam_syn:.3g}")

        cos_before = np.dot(w_sem, w_syn) / (np.linalg.norm(w_sem) * np.linalg.norm(w_syn))
        print(f"  cosine(w_sem, w_syn) before orthogonalization: {cos_before:.4f}")

        w_sem_orth, w_syn_orth = gram_schmidt(w_sem, w_syn)

        # each neuron's coordinate: projection onto each orthogonalized decoder axis
        # (use signed projection, then take abs for the nonnegative-quadrant PAIRS framing,
        # matching the encoding-based analysis' convention)
        coord_sem = np.abs(w_sem_orth)
        coord_syn = np.abs(w_syn_orth)
        features = np.stack([coord_sem, coord_syn], axis=1)

        res = pairs_test(features, k=24)

        with open(os.path.join(DECODE_RES_DIR, f"pairs_decoding_layer{layer}.pkl"), "wb") as f:
            pickle.dump({"angles": res["angles"], "pairs_stat": res["pairs_stat"],
                         "pval": res["pval"], "cos_before": cos_before,
                         "lam_sem": lam_sem, "lam_syn": lam_syn}, f)

        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        bins = np.linspace(0, np.pi / 2, 25)
        ax.hist(np.degrees(res["angles"]), bins=np.degrees(bins), color="#2A6F7A", alpha=0.75,
                density=True, label="observed neurons (decoder weights)")
        rng = np.random.default_rng(SEED + 2)
        null_example = rng.uniform(0, np.pi / 2, size=len(res["angles"]))
        ax.hist(np.degrees(null_example), bins=np.degrees(bins), color="0.6", alpha=0.4,
                density=True, label="uniform null (example draw)", zorder=0)
        ax.set_xlabel("angle (deg): 0=pure semantic decoder, 90=pure syntax decoder")
        ax.set_ylabel("density")
        ax.set_title(f"Podcast layer {layer}: neuron decoder-weight angle distribution\n"
                     f"PAIRS={res['pairs_stat']:.3f}, p={res['pval']:.4f}, k=24 "
                     f"(pre-orth cos={cos_before:.3f})", fontsize=10)
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        for ext in ("png", "pdf", "svg"):
            kw = {"dpi": 200} if ext == "png" else {}
            fig.savefig(os.path.join(FIG_DIR, f"pairs_decoding_layer{layer}.{ext}"), **kw)
        plt.close(fig)
        print(f"Saved pairs_decoding_layer{layer}.{{png,pdf,svg}}")


if __name__ == "__main__":
    main()
