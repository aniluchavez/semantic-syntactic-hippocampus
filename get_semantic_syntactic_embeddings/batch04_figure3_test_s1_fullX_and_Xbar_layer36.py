"""
Python port of batch04_figure3_test_s1_fullX_and_Xbar_layer36.m - reproduces
Caucheteux et al. (2021) Figure 3 from the podcast CSVs written by the
embedding pipeline:

  Xbar (syntactic embedding, red)  = word_syntax.csv
  X    (full activations, grey)    = word_original.csv  ( = X^(comp layer) )

Decodes semantic features (word freq [, word vector if available]) and
syntactic features (POS, tree depth) from Xbar vs X. Expected: syntactic
decode works from BOTH; semantic decode works from X but collapses toward 0
on Xbar.

Setup (Appendix C): 10-fold CV (contiguous folds, not shuffled - matches the
original .m script exactly), ridge lambda chosen per-fold by generalized
cross-validation (GCV) over 10 log-spaced values in [1e-3, 1e6]; R^2 for
continuous targets, ADJUSTED balanced accuracy (chance = 0) for categorical;
semantic features restricted to content words only (is_content == 1).

No word-vector CSV exists locally (Podcast_FastText_Embeddings.csv), so that
bar is omitted, same as the .m script's optional-file handling.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u batch04_figure3_test_s1_fullX_and_Xbar_layer36.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# editable text in Illustrator: TrueType/CID embedding (not Type 3 outlines), Helvetica-metric font
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans",
    "mathtext.it": "Nimbus Sans:italic", "mathtext.bf": "Nimbus Sans:bold",
})

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
CSV_DIR = os.path.join(PROJECT_ROOT, "npy_csv")
FEAT_FILE = os.path.join(PROJECT_ROOT, "features_noprunc.csv")
VEC_FILE = os.path.join(CSV_DIR, "Podcast_FastText_Embeddings.csv")
OUT_PATH = os.path.join(PROJECT_ROOT, "6_figures", "figure3_replication.png")

K = 10
LAMBDAS = np.logspace(-3, 6, 10)
SEED = None  # contiguous folds, no shuffling - matches kfold_contiguous


def kfold_contiguous(n, k):
    sizes = np.full(k, n // k)
    sizes[: n % k] += 1
    folds = []
    e = 0
    for s in sizes:
        folds.append(np.arange(e, e + s))
        e += s
    return folds


def r2_uniform(Ytrue, Yhat):
    mu = Ytrue.mean(axis=0)
    ss_res = np.sum((Ytrue - Yhat) ** 2, axis=0)
    ss_tot = np.sum((Ytrue - mu) ** 2, axis=0)
    ss_tot = np.where(ss_tot == 0, np.finfo(float).eps, ss_tot)
    return np.mean(1 - ss_res / ss_tot)


def adj_balanced_accuracy(ytrue, ypred):
    classes = np.unique(ytrue)
    rec = np.array([np.mean(ypred[ytrue == c] == c) for c in classes])
    bal = rec.mean()
    chance = 1.0 / len(classes)
    return (bal - chance) / (1 - chance)


def ridge_svd_fit_predict(Etr, Ytr, Ete, lambdas):
    """SVD-based ridge with per-lambda GCV, matches the .m script's `decode` inner loop."""
    ntr = Etr.shape[0]
    ybar = Ytr.mean(axis=0)
    Ytc = Ytr - ybar
    U, s, Vt = np.linalg.svd(Etr, full_matrices=False)
    V = Vt.T
    s2 = s ** 2
    UtY = U.T @ Ytc

    best_lambda, best_gcv = lambdas[0], np.inf
    for lam in lambdas:
        filt = s2 / (s2 + lam)
        dof = filt.sum()
        Rres = Ytc - U @ (filt[:, None] * UtY)
        gcv = np.sum(Rres ** 2) / (ntr - dof) ** 2
        if gcv < best_gcv:
            best_gcv, best_lambda = gcv, lam

    filt = s / (s2 + best_lambda)
    W = V @ (filt[:, None] * UtY)
    Yhat = Ete @ W + ybar
    return Yhat


def decode(E, Y, ttype, lambdas, k):
    n = E.shape[0]
    folds = kfold_contiguous(n, k)
    is_clf = ttype == "clf"

    if is_clf:
        classes, Ynum = np.unique(Y, return_inverse=True)
        n_classes = len(classes)

    scores = np.zeros(k)
    for ki in range(k):
        te = folds[ki]
        tr = np.setdiff1d(np.arange(n), te)

        mu = E[tr].mean(axis=0)
        sd = E[tr].std(axis=0, ddof=0)
        sd[sd == 0] = 1
        Etr = (E[tr] - mu) / sd
        Ete = (E[te] - mu) / sd

        if is_clf:
            Ytr = -np.ones((len(tr), n_classes))
            for c in range(n_classes):
                Ytr[Ynum[tr] == c, c] = 1
        else:
            Ytr = Y[tr]
            if Ytr.ndim == 1:
                Ytr = Ytr[:, None]

        Yhat = ridge_svd_fit_predict(Etr, Ytr, Ete, lambdas)

        if is_clf:
            pred = np.argmax(Yhat, axis=1)
            scores[ki] = adj_balanced_accuracy(Ynum[te], pred)
        else:
            Yte = Y[te]
            if Yte.ndim == 1:
                Yte = Yte[:, None]
            scores[ki] = r2_uniform(Yte, Yhat)
    return scores


def main():
    Xbar = pd.read_csv(os.path.join(CSV_DIR, "word_syntax.csv")).values.astype(np.float64)
    X = pd.read_csv(os.path.join(CSV_DIR, "word_original.csv")).values.astype(np.float64)
    print(f"[load] Xbar {Xbar.shape[0]}x{Xbar.shape[1]} | X {X.shape[0]}x{X.shape[1]} | "
          f"NaN rows (dropped sents)={np.any(np.isnan(Xbar), axis=1).sum()}")

    F = pd.read_csv(FEAT_FILE)
    pos = F["pos"].astype(str).values
    tree_depth = F["tree_depth"].astype(float).values
    zipf_freq = F["zipf_freq"].astype(float).values
    is_content = F["is_content"].astype(bool).values

    has_vec = os.path.exists(VEC_FILE)
    wordvec = None
    if has_vec:
        wv = pd.read_csv(VEC_FILE).values[:, 1:].astype(np.float64)
        if wv.shape[0] == X.shape[0]:
            wordvec = wv
            print(f"[info] loaded word vectors {wv.shape[0]}x{wv.shape[1]} from {VEC_FILE}")
        else:
            has_vec = False
            print(f"[warn] word_vectors.csv has {wv.shape[0]} rows but X has {X.shape[0]}; skipping.")
    else:
        print(f"[info] no {VEC_FILE} -> word-vector bar omitted.")

    n_rows = X.shape[0]
    feat = [
        ("POS", "clf", np.ones(n_rows, dtype=bool), pos),
        ("Tree depth", "reg", np.ones(n_rows, dtype=bool), tree_depth),
        ("Word freq", "reg", is_content, zipf_freq),
    ]
    if has_vec:
        feat.append(("Word vector", "reg", is_content, wordvec))

    is_syn = [True, True, False, False][: len(feat)]

    print(f"\n{'feature':<12} | {'Xbar (syntactic)':<20} | {'X (full)':<20}")
    print("-" * 58)

    results = []
    fin_xbar = np.all(np.isfinite(Xbar), axis=1)
    fin_x = np.all(np.isfinite(X), axis=1)
    for name, ttype, mask, Y in feat:
        keep = mask & fin_xbar & fin_x
        if ttype == "reg":
            Yarr = np.asarray(Y)
            fin_y = np.isfinite(Yarr) if Yarr.ndim == 1 else np.all(np.isfinite(Yarr), axis=1)
            keep = keep & fin_y
        else:
            Yarr = np.asarray(Y)
            keep = keep & (Yarr != "") & (Yarr != "nan")

        Eb, Ef, Yk = Xbar[keep], X[keep], Yarr[keep]
        sb = decode(Eb, Yk, ttype, LAMBDAS, K)
        sf = decode(Ef, Yk, ttype, LAMBDAS, K)
        results.append({
            "name": name, "type": ttype,
            "bar_mean": sb.mean(), "bar_sem": sb.std(ddof=1) / np.sqrt(K),
            "full_mean": sf.mean(), "full_sem": sf.std(ddof=1) / np.sqrt(K),
        })
        print(f"{name:<12} | {sb.mean():6.3f} +/- {sb.std(ddof=1)/np.sqrt(K):5.3f}      | "
              f"{sf.mean():6.3f} +/- {sf.std(ddof=1)/np.sqrt(K):5.3f}     (n={keep.sum()}, {ttype})")
        # paired comparison across the same K held-out folds (Xbar vs X)
        from scipy.stats import ttest_rel, wilcoxon
        t, p_t = ttest_rel(sb, sf)
        p_w = wilcoxon(sb, sf).pvalue
        results[-1].update({"t": t, "p_ttest": p_t, "p_wilcoxon": p_w, "folds_bar": sb, "folds_full": sf})
        print(f"{'':<12}   paired t({K-1}) = {t:6.2f}, p = {p_t:.2g};  Wilcoxon signed-rank p = {p_w:.2g};"
              f"  Xbar>X in {(sb > sf).sum()}/{K} folds")

    plot_figure3(results, is_syn)


def plot_figure3(res, is_syn):
    names = [r["name"] for r in res]
    barm = np.array([r["bar_mean"] for r in res])
    bars = np.array([r["bar_sem"] for r in res])
    fullm = np.array([r["full_mean"] for r in res])
    fulls = np.array([r["full_sem"] for r in res])
    ng = len(res)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xc = np.arange(1, ng + 1)
    w = 0.38
    ax.bar(xc - w / 2, fullm, w, color=(.7, .7, .7), edgecolor="none", label="X (full GPT-2)")
    ax.bar(xc + w / 2, barm, w, color="#662D91", edgecolor="none", label="Xbar (syntactic embedding)")
    ax.errorbar(xc - w / 2, fullm, yerr=fulls, fmt="none", ecolor="k", capsize=4)
    ax.errorbar(xc + w / 2, barm, yerr=bars, fmt="none", ecolor="k", capsize=4)

    ylo, yhi = ax.get_ylim()
    ylo = min(0, ylo)
    ax.set_ylim(ylo, yhi)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(xc)
    ax.set_xticklabels(names)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel("Decoding performance  (R$^2$ / adj. balanced acc.)")
    ax.legend(loc="best", frameon=False)
    ax.set_title("Figure 3 replication: information encoded in Xbar vs X")

    for i, r in enumerate(res):
        if r["type"] == "clf":
            ax.text(xc[i], max(fullm[i], barm[i]) + 0.03, "*", ha="center", fontsize=14)

    is_syn = np.array(is_syn)
    if np.any(~is_syn):
        ax.text(xc[~is_syn].mean(), ax.get_ylim()[1] * 0.97, "semantic", ha="center", color=(.3, .3, .3))
        ax.text(xc[is_syn].mean(), ax.get_ylim()[1] * 0.97, "syntactic", ha="center", color=(.3, .3, .3))

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=200)
    fig.savefig(OUT_PATH.replace(".png", ".pdf"))
    fig.savefig(OUT_PATH.replace(".png", ".svg"))
    print(f"\n[plot] saved {OUT_PATH}")


if __name__ == "__main__":
    main()
