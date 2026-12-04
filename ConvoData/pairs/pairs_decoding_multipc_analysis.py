"""
Decoding-based PAIRS, multi-PC version: instead of decoding only semantic
PC1 / syntax PC1 (which left most of the known signal on the table - the
encoding models found real tuning using all 3 PCs per modality), this
jointly decodes all 3 semantic PCs (and separately all 3 syntax PCs) via
multi-output ridge regression (population firing rates -> PC scores),
producing a weight MATRIX per modality [n_neurons x 3]. Each modality's
weight matrix is reduced to a single "dominant decoding axis" (length
n_neurons) via its first left singular vector (SVD) - the combination of
neurons that most consistently contributes across all 3 target PCs. These
two axes (semantic, syntax) are then Gram-Schmidt orthogonalized and PAIRS
is run on the per-neuron projection magnitudes, same as the PC1-only
version but built on much more of the actually-decodable signal.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u pairs/pairs_decoding_multipc_analysis.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import numpy as np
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
from pairs_decoding_analysis import load_rates, load_aligned, LAMBDA_GRID, KFOLD, SEED, DECODE_RES_DIR, gram_schmidt


def fit_multi_pc_decoder(Yneurons, targets, lambda_grid, seed=SEED):
    """
    Multi-output ridge: targets (n_words x nPC) ~ Yneurons (n_words x n_neurons).
    Selects one lambda minimizing average held-out MSE across all target
    columns jointly. Returns weight matrix [n_neurons x nPC], best_lambda,
    and per-target held-out R^2 (from the CV folds, at best_lambda).
    """
    n_words, n_neurons = Yneurons.shape
    nPC = targets.shape[1]
    Xz = rec.zscore(Yneurons)
    Tz = rec.zscore(targets)

    kf = KFold(n_splits=KFOLD, shuffle=True, random_state=seed)
    folds = list(kf.split(np.arange(n_words)))
    mse_by_lambda = np.zeros(len(lambda_grid))
    r2_by_lambda = np.zeros((len(lambda_grid), nPC))
    for tr, te in folds:
        Xtr, Xte = Xz[tr], Xz[te]
        Ttr, Tte = Tz[tr], Tz[te]
        XtX = Xtr.T @ Xtr
        XtT = Xtr.T @ Ttr
        ss_tot = np.sum((Tte - Tte.mean(axis=0)) ** 2, axis=0)
        for li, lam in enumerate(lambda_grid):
            W = np.linalg.solve(XtX + lam * np.eye(n_neurons), XtT)
            pred = Xte @ W
            mse_by_lambda[li] += np.mean((pred - Tte) ** 2)
            ss_res = np.sum((Tte - pred) ** 2, axis=0)
            r2_by_lambda[li] += 1 - ss_res / (ss_tot + 1e-12)
    r2_by_lambda /= KFOLD
    best_idx = mse_by_lambda.argmin()
    best_lambda = lambda_grid[best_idx]
    best_r2_per_target = r2_by_lambda[best_idx]

    XtX_full = Xz.T @ Xz
    XtT_full = Xz.T @ Tz
    W_full = np.linalg.solve(XtX_full + best_lambda * np.eye(n_neurons), XtT_full)
    return W_full, best_lambda, best_r2_per_target


def dominant_axis(W):
    """First left singular vector of W [n_neurons x nPC] + fraction of variance it explains."""
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    frac_var = (S[0] ** 2) / (S ** 2).sum()
    return U[:, 0], frac_var


def run_one(layer, nPC_int, rates, save_fig=True):
    print(f"\n=== Podcast layer {layer}, nPC={nPC_int}: multi-PC decoding-based PAIRS ===")
    sem_X, Y_sem = load_aligned("semantic", layer, rates)
    syn_X, Y_syn = load_aligned("syntax", layer, rates)
    n = min(len(sem_X), len(syn_X))
    sem_X, syn_X, Y = sem_X[:n], syn_X[:n], Y_sem[:n]

    sem_pc, sem_expl = rec._pc_scores(sem_X, nPC_int)
    syn_pc, syn_expl = rec._pc_scores(syn_X, nPC_int)
    print(f"  {nPC_int} semantic PCs explain {sem_expl:.2f}% of embedding variance, "
          f"{nPC_int} syntax PCs explain {syn_expl:.2f}%")

    W_sem, lam_sem, r2_sem = fit_multi_pc_decoder(Y, sem_pc, LAMBDA_GRID)
    print(f"  semantic decoder: best lambda={lam_sem:.3g}  "
          f"held-out R2 per PC (first 5)={np.round(r2_sem[:5], 4)}  max={r2_sem.max():.4f}")
    W_syn, lam_syn, r2_syn = fit_multi_pc_decoder(Y, syn_pc, LAMBDA_GRID)
    print(f"  syntax decoder: best lambda={lam_syn:.3g}  "
          f"held-out R2 per PC (first 5)={np.round(r2_syn[:5], 4)}  max={r2_syn.max():.4f}")

    axis_sem, frac_sem = dominant_axis(W_sem)
    axis_syn, frac_syn = dominant_axis(W_syn)
    print(f"  dominant-axis variance explained: semantic={frac_sem:.3f}  syntax={frac_syn:.3f}")

    cos_before = np.dot(axis_sem, axis_syn) / (np.linalg.norm(axis_sem) * np.linalg.norm(axis_syn))
    print(f"  cosine(axis_sem, axis_syn) before orthogonalization: {cos_before:.4f}")

    axis_sem_orth, axis_syn_orth = gram_schmidt(axis_sem, axis_syn)
    features = np.stack([np.abs(axis_sem_orth), np.abs(axis_syn_orth)], axis=1)

    res = pairs_test(features, k=24)

    out = {"angles": res["angles"], "pairs_stat": res["pairs_stat"],
           "pval": res["pval"], "cos_before": cos_before,
           "r2_sem": r2_sem, "r2_syn": r2_syn,
           "frac_sem": frac_sem, "frac_syn": frac_syn, "nPC_int": nPC_int}
    with open(os.path.join(DECODE_RES_DIR, f"pairs_decoding_multipc_layer{layer}_nPC{nPC_int}.pkl"), "wb") as f:
        pickle.dump(out, f)

    if save_fig:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        bins = np.linspace(0, np.pi / 2, 25)
        ax.hist(np.degrees(res["angles"]), bins=np.degrees(bins), color="#2A6F7A", alpha=0.75,
                density=True, label="observed neurons (multi-PC decoder weights)")
        rng = np.random.default_rng(SEED + 3)
        null_example = rng.uniform(0, np.pi / 2, size=len(res["angles"]))
        ax.hist(np.degrees(null_example), bins=np.degrees(bins), color="0.6", alpha=0.4,
                density=True, label="uniform null (example draw)", zorder=0)
        ax.set_xlabel("angle (deg): 0=pure semantic decoder, 90=pure syntax decoder")
        ax.set_ylabel("density")
        ax.set_title(f"Podcast layer {layer}, nPC={nPC_int}: multi-PC decoder-weight angle distribution\n"
                     f"PAIRS={res['pairs_stat']:.3f}, p={res['pval']:.4f}, k=24", fontsize=10)
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        for ext in ("png", "pdf", "svg"):
            kw = {"dpi": 200} if ext == "png" else {}
            fig.savefig(os.path.join(FIG_DIR, f"pairs_decoding_multipc_layer{layer}_nPC{nPC_int}.{ext}"), **kw)
        plt.close(fig)
        print(f"Saved pairs_decoding_multipc_layer{layer}_nPC{nPC_int}.{{png,pdf,svg}}")

    return out


def main():
    rates = load_rates()
    for nPC_int in (3, 10, 20, 40):
        for layer in (0, 36):
            run_one(layer, nPC_int, rates, save_fig=(nPC_int == 3))


if __name__ == "__main__":
    main()
