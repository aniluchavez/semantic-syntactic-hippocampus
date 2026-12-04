"""
Python port of 1_ANALYSES_encoding_ridge/batch_01_1_gpt2large_layer{0,36}_{semantics,syntactics}.m

Per-neuron ridge encoding test: for each neuron, fit a ridge regression
(embedding PCs -> firing rate) with K-fold CV + best-lambda search, then test
the cross-validated log-likelihood against a shuffled-label permutation null.
A neuron "encodes" if permutation p < alpha.

Matches the MATLAB script's exact method:
  - PCA via SVD on z-scored embeddings, no additional centering (mirrors
    MATLAB's pca(X,'Centered',false) applied to already-zscored X)
  - Design matrix = [intercept, first nPC PCs]
  - K-fold CV; per fold, ridge operator W = (X'X + lambda*I0)^-1 X' precomputed
    once per lambda (intercept unpenalized: I0 has a 0 in the [0,0] entry)
  - Observed statistic = best-lambda (max over grid) CV Gaussian log-likelihood
    per neuron; permutation null also maxes over the same lambda grid each
    draw, so lambda search cannot inflate significance
  - Permutation: row-shuffle Y (labels), recompute max-CV-LL; since X (and the
    precomputed ridge operators) don't change under a row shuffle, only
    B = W_fold @ Y_train_shuffled needs recomputing per permutation - fast
  - p = (1 + #{null >= obs}) / (n_perm + 1)
  - Beta refit on all words at each neuron's selected lambda (interpretability)
"""
import numpy as np
from scipy import stats
from sklearn.model_selection import KFold


def pca_svd_no_center(X):
    """Mirrors MATLAB's pca(X,'Centered',false): SVD of X directly (X already zscored)."""
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    score = U * S  # [n x n_components]
    explained = (S ** 2)
    explained = explained / explained.sum() * 100.0
    return score, explained


def build_ridge_ops(X, folds, lambdas):
    """
    X: [n x p] design matrix (intercept + PCs).
    folds: list of (train_idx, test_idx) arrays.
    lambdas: [nLam] array.
    Returns per-fold train/test blocks + precomputed ridge solve operators
    W[k][li] = (Xtr'Xtr + lambda*I0)^-1 Xtr'  (intercept unpenalized).
    """
    p = X.shape[1]
    I0 = np.eye(p)
    I0[0, 0] = 0.0
    fold_data = []
    for tr, te in folds:
        Xtr, Xte = X[tr], X[te]
        XtX = Xtr.T @ Xtr
        W_li = []
        for lam in lambdas:
            W = np.linalg.solve(XtX + lam * I0, Xtr.T)
            W_li.append(W)
        fold_data.append({"tr": tr, "te": te, "Xtr": Xtr, "Xte": Xte, "W": W_li})
    return fold_data


def gaussian_ll_perneuron(Y, Yhat, sig2):
    """Per-neuron Gaussian log-likelihood summed over test rows. Y,Yhat: [T x N], sig2: [N]."""
    T = Y.shape[0]
    resid2 = np.sum((Y - Yhat) ** 2, axis=0)
    return -0.5 * T * np.log(2 * np.pi) - 0.5 * T * np.log(sig2) - 0.5 * resid2 / sig2


def cv_loglik_all(Y, fold_data, nLam):
    """Cross-validated Gaussian log-likelihood per neuron, every lambda. Returns [nLam x N]."""
    N = Y.shape[1]
    cvLL = np.zeros((nLam, N))
    for fd in fold_data:
        Ytr, Yte = Y[fd["tr"]], Y[fd["te"]]
        Xtr = fd["Xtr"]
        for li in range(nLam):
            B = fd["W"][li] @ Ytr
            Yhat = fd["Xte"] @ B
            Rtr = Ytr - Xtr @ B
            sig2 = Rtr.var(axis=0, ddof=0) + 1e-8
            cvLL[li] += gaussian_ll_perneuron(Yte, Yhat, sig2)
    return cvLL


def cv_loglik_intercept(Y, fold_data):
    """CV Gaussian log-likelihood per neuron for the intercept-only model. Returns [N]."""
    N = Y.shape[1]
    ll = np.zeros(N)
    for fd in fold_data:
        Ytr, Yte = Y[fd["tr"]], Y[fd["te"]]
        mu = Ytr.mean(axis=0)
        Yhat = np.tile(mu, (Yte.shape[0], 1))
        Rtr = Ytr - mu
        sig2 = Rtr.var(axis=0, ddof=0) + 1e-8
        ll += gaussian_ll_perneuron(Yte, Yhat, sig2)
    return ll


def zscore(X):
    return (X - X.mean(axis=0)) / (X.std(axis=0, ddof=0) + 1e-12)


def orthogonalize_interactions(Xint, Xmain):
    """
    Residualize each interaction column against the main-effect predictors:
    regress Xint[:, k] on [1, Xmain] via OLS and keep the residual. Removes
    variance in the interaction terms already explainable by main effects,
    so the 'interact' model's contribution isn't confounded with 'main'.
    """
    n = Xmain.shape[0]
    design = np.concatenate([np.ones((n, 1)), Xmain], axis=1)
    beta, *_ = np.linalg.lstsq(design, Xint, rcond=None)
    return Xint - design @ beta


def adjusted_r2_insample(X, Y, Beta):
    """
    Standard adjusted R^2 (in-sample, OLS-style formula) for a ridge fit
    refit on all data: 1 - (1-R2)*(n-1)/(n-p-1), where p excludes the
    intercept column. X includes the intercept column.
    """
    n, p_with_intercept = X.shape
    p = p_with_intercept - 1
    Yhat = X @ Beta
    ss_res = np.sum((Y - Yhat) ** 2, axis=0)
    ss_tot = np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
    r2 = 1 - ss_res / (ss_tot + 1e-12)
    denom = n - p - 1
    if denom <= 0:
        return np.full(Y.shape[1], np.nan)
    return 1 - (1 - r2) * (n - 1) / denom


def cv_r2_at_best_lambda(Y, fold_data, bestLamIdx):
    """
    Held-out (cross-validated) R^2 per neuron, each neuron scored at its own
    best lambda: R2 = 1 - SS_res / SS_tot, where SS_res uses the model's
    held-out predictions and SS_tot uses the fold's training-mean prediction
    (i.e. the intercept-only baseline) - concatenated across all K folds so
    every word contributes as a held-out point exactly once. This is the
    classical out-of-sample R^2, distinct from the Cox-Snell pseudo-R^2
    derived from log-likelihood.
    """
    N = Y.shape[1]
    SS_res = np.zeros(N)
    SS_tot = np.zeros(N)
    for fd in fold_data:
        Ytr, Yte = Y[fd["tr"]], Y[fd["te"]]
        mu = Ytr.mean(axis=0)
        for lam_idx in np.unique(bestLamIdx):
            sel = bestLamIdx == lam_idx
            if not np.any(sel):
                continue
            B = fd["W"][lam_idx] @ Ytr[:, sel]
            Yhat = fd["Xte"] @ B
            SS_res[sel] += np.sum((Yte[:, sel] - Yhat) ** 2, axis=0)
            SS_tot[sel] += np.sum((Yte[:, sel] - mu[sel]) ** 2, axis=0)
    return 1 - SS_res / (SS_tot + 1e-12)


def run_ridge_encoding(X_raw, Y, *, Kfold=5, nPC=100, lambda_grid=None, n_perm=500,
                        alpha=0.05, seed=1, rng=None, verbose=True):
    """
    X_raw: [n_words x embed_dim] raw embedding.
    Y:     [n_words x n_neurons] firing rate.
    Returns dict of results (pval, is_sig, obsStat, nullStat, deltaLL_obs,
    bestLambda, Beta_pc, cvLL_intercept, nSig, n_neurons, explained_var_pct).
    """
    if lambda_grid is None:
        lambda_grid = np.logspace(-3, 5, 15)
    if rng is None:
        rng = np.random.default_rng(seed)

    n_words, n_neurons = Y.shape
    Xz = (X_raw - X_raw.mean(axis=0)) / (X_raw.std(axis=0, ddof=0) + 1e-12)
    score, explained = pca_svd_no_center(Xz)
    Xpc = score[:, :nPC]
    Xpc_i = np.concatenate([np.ones((n_words, 1)), Xpc], axis=1)
    expl100 = explained[:nPC].sum()
    if verbose:
        print(f"PCA: {nPC} PCs explain {expl100:.2f}% of variance")

    kf = KFold(n_splits=Kfold, shuffle=True, random_state=seed)
    folds = list(kf.split(np.arange(n_words)))
    fold_data = build_ridge_ops(Xpc_i, folds, lambda_grid)
    nLam = len(lambda_grid)

    cvLL_obs = cv_loglik_all(Y, fold_data, nLam)          # [nLam x n_neurons]
    bestLamIdx = cvLL_obs.argmax(axis=0)
    obsStat = cvLL_obs[bestLamIdx, np.arange(n_neurons)]
    bestLambda = lambda_grid[bestLamIdx]

    # Beta refit on all words at each neuron's selected lambda
    p = Xpc_i.shape[1]
    I0 = np.eye(p); I0[0, 0] = 0.0
    XtX = Xpc_i.T @ Xpc_i
    XtY = Xpc_i.T @ Y
    Beta = np.zeros((p, n_neurons))
    for lam in np.unique(bestLambda):
        sel = bestLambda == lam
        Beta[:, sel] = np.linalg.solve(XtX + lam * I0, XtY[:, sel])
    intercepts = Beta[0, :]
    Beta_pc = Beta[1:, :]

    cvLL_intercept = cv_loglik_intercept(Y, fold_data)
    deltaLL_obs = obsStat - cvLL_intercept

    if verbose:
        print(f"Running {n_perm} permutations x {n_neurons} neurons x {nLam} lambdas...")
    geCount = np.zeros(n_neurons)
    nullStat = np.zeros((n_perm, n_neurons))
    for s in range(n_perm):
        perm = rng.permutation(n_words)
        Yperm = Y[perm]
        ns = cv_loglik_all(Yperm, fold_data, nLam).max(axis=0)
        nullStat[s] = ns
        geCount += (ns >= obsStat)
        if verbose and (s + 1) % 100 == 0:
            print(f"  perm {s + 1}/{n_perm} done")

    pval = (1 + geCount) / (n_perm + 1)
    is_sig = pval < alpha
    nSig = int(is_sig.sum())

    if verbose:
        print(f"Encoding (p < {alpha}): {nSig} / {n_neurons} = {100 * nSig / n_neurons:.1f}%")

    return {
        "pval": pval, "is_sig": is_sig, "obsStat": obsStat, "nullStat": nullStat,
        "deltaLL_obs": deltaLL_obs, "bestLambda": bestLambda, "cvLL_obs": cvLL_obs,
        "cvLL_intercept": cvLL_intercept, "nSig": nSig, "n_neurons": n_neurons,
        "alpha": alpha, "n_perm": n_perm, "lambda_grid": lambda_grid, "nPC": nPC,
        "Beta_pc": Beta_pc, "intercepts": intercepts, "explained_var_pct": expl100,
        "n_words": n_words,
    }


def _pc_scores(X_raw, nPC):
    """z-score + PCA (no additional centering), returns first nPC PC scores."""
    Xz = (X_raw - X_raw.mean(axis=0)) / (X_raw.std(axis=0, ddof=0) + 1e-12)
    score, explained = pca_svd_no_center(Xz)
    return score[:, :nPC], explained[:nPC].sum()


def run_ridge_encoding_interaction(sem_raw, syn_raw, Y, *, Kfold=5, nPC_int=8,
                                    lambda_grid=None, n_perm=500, alpha=0.05,
                                    seed=1, rng=None, verbose=True):
    """
    Nested-deviance test for semantic x syntax interaction terms, following the
    same nested-comparison logic already validated for confound control
    (compare a base model against base+extra-predictors, permutation-test the
    CV log-likelihood GAIN rather than residualizing).

    Base model  A: intercept + semantic PCs(nPC_int) + syntax PCs(nPC_int)
    Full model  B: A + pairwise interaction terms (elementwise products of
                   each semantic PC with each syntax PC -> nPC_int**2 columns)

    Only a few PCs per modality are used (not the full 100 used for the
    single-modality encoding test) because the interaction block scales as
    nPC_int**2 and would badly overfit at 100x100 given typical word counts.

    Permutation test: row-shuffle Y, refit both A and B (max over the lambda
    grid each), null = maxCV-LL(B) - maxCV-LL(A) under the shuffle. Since X
    doesn't change under a row permutation, the per-fold ridge operators for
    A and B are precomputed once and reused across all permutations (same
    trick as run_ridge_encoding).

    Returns dict of results (pval, is_sig, deltaLL_obs = obsStat_B - obsStat_A,
    obsStat_A, obsStat_B, nullStat, plus PC counts / explained variance for
    both modalities).
    """
    if lambda_grid is None:
        lambda_grid = np.logspace(-3, 5, 15)
    if rng is None:
        rng = np.random.default_rng(seed)

    n_words, n_neurons = Y.shape
    sem_pc, sem_expl = _pc_scores(sem_raw, nPC_int)
    syn_pc, syn_expl = _pc_scores(syn_raw, nPC_int)
    if verbose:
        print(f"PCA: {nPC_int} semantic PCs explain {sem_expl:.2f}%, "
              f"{nPC_int} syntax PCs explain {syn_expl:.2f}%")

    # interaction block: elementwise product of every (semantic PC, syntax PC) pair
    Xint = (sem_pc[:, :, None] * syn_pc[:, None, :]).reshape(n_words, nPC_int * nPC_int)

    ones = np.ones((n_words, 1))
    Xa = np.concatenate([ones, sem_pc, syn_pc], axis=1)
    Xb = np.concatenate([Xa, Xint], axis=1)

    kf = KFold(n_splits=Kfold, shuffle=True, random_state=seed)
    folds = list(kf.split(np.arange(n_words)))
    fold_data_a = build_ridge_ops(Xa, folds, lambda_grid)
    fold_data_b = build_ridge_ops(Xb, folds, lambda_grid)
    nLam = len(lambda_grid)

    cvLL_a = cv_loglik_all(Y, fold_data_a, nLam)
    cvLL_b = cv_loglik_all(Y, fold_data_b, nLam)
    obsStat_A = cvLL_a.max(axis=0)
    obsStat_B = cvLL_b.max(axis=0)
    deltaLL_obs = obsStat_B - obsStat_A

    if verbose:
        print(f"Running {n_perm} permutations x {n_neurons} neurons x {nLam} lambdas "
              f"(base p={Xa.shape[1]}, full p={Xb.shape[1]})...")
    geCount = np.zeros(n_neurons)
    nullStat = np.zeros((n_perm, n_neurons))
    for s in range(n_perm):
        perm = rng.permutation(n_words)
        Yperm = Y[perm]
        ns_a = cv_loglik_all(Yperm, fold_data_a, nLam).max(axis=0)
        ns_b = cv_loglik_all(Yperm, fold_data_b, nLam).max(axis=0)
        ns = ns_b - ns_a
        nullStat[s] = ns
        geCount += (ns >= deltaLL_obs)
        if verbose and (s + 1) % 100 == 0:
            print(f"  perm {s + 1}/{n_perm} done")

    pval = (1 + geCount) / (n_perm + 1)
    is_sig = pval < alpha
    nSig = int(is_sig.sum())

    if verbose:
        print(f"Interaction encoding (p < {alpha}): {nSig} / {n_neurons} = {100 * nSig / n_neurons:.1f}%")

    return {
        "pval": pval, "is_sig": is_sig, "deltaLL_obs": deltaLL_obs,
        "obsStat_A": obsStat_A, "obsStat_B": obsStat_B, "nullStat": nullStat,
        "nSig": nSig, "n_neurons": n_neurons, "alpha": alpha, "n_perm": n_perm,
        "lambda_grid": lambda_grid, "nPC_int": nPC_int,
        "sem_explained_var_pct": sem_expl, "syn_explained_var_pct": syn_expl,
        "n_words": n_words, "p_base": Xa.shape[1], "p_full": Xb.shape[1],
    }


def run_ridge_encoding_three_models(sem_raw, syn_raw, Y, *, Kfold=5, nPC_int=8,
                                     lambda_grid=None, n_perm=500, alpha=0.05,
                                     seed=1, rng=None, verbose=True):
    """
    Three-model comparison using the top nPC_int PCs per modality (same
    reasoning as run_ridge_encoding_interaction: full 100x100 interaction
    terms would overfit, so a small PC count is used for all three models
    here for a fair comparison):

      1. main    = intercept + semantic PCs + syntax PCs           (no interaction)
      2. interact= intercept + pairwise semantic-PC x syntax-PC products only
      3. full    = intercept + semantic PCs + syntax PCs + interaction terms

    Each model is independently permutation-tested against the SAME
    intercept-only null (row-shuffle Y, recompute max-over-lambda CV-LL for
    all three models using the same permuted draw each round, for a paired
    comparison) - same per-neuron significance framework as
    run_ridge_encoding, just three design matrices instead of one.

    Returns a dict with keys "main", "interact", "full", each holding
    {pval, is_sig, obsStat, deltaLL_obs, bestLambda, nSig, ...}, plus shared
    keys (n_neurons, n_words, nPC_int, p_main/p_interact/p_full).
    """
    if lambda_grid is None:
        lambda_grid = np.logspace(-3, 5, 15)
    if rng is None:
        rng = np.random.default_rng(seed)

    n_words, n_neurons = Y.shape
    sem_pc, sem_expl = _pc_scores(sem_raw, nPC_int)
    syn_pc, syn_expl = _pc_scores(syn_raw, nPC_int)
    # z-score + mean-center every predictor (PC scores from PCA aren't unit-variance
    # by construction - each column's scale shrinks with its singular value)
    sem_pc = zscore(sem_pc)
    syn_pc = zscore(syn_pc)
    if verbose:
        print(f"PCA: {nPC_int} semantic PCs explain {sem_expl:.2f}%, "
              f"{nPC_int} syntax PCs explain {syn_expl:.2f}%")

    Xmain = np.concatenate([sem_pc, syn_pc], axis=1)
    Xint_raw = (sem_pc[:, :, None] * syn_pc[:, None, :]).reshape(n_words, nPC_int * nPC_int)
    # orthogonalize interaction terms w.r.t. main effects so interaction variance
    # isn't confounded with (already-explained-by) main-effect variance
    Xint = orthogonalize_interactions(Xint_raw, Xmain)
    Xint = zscore(Xint)
    ones = np.ones((n_words, 1))

    designs = {
        "main": np.concatenate([ones, sem_pc, syn_pc], axis=1),
        "interact": np.concatenate([ones, Xint], axis=1),
        "full": np.concatenate([ones, sem_pc, syn_pc, Xint], axis=1),
    }

    kf = KFold(n_splits=Kfold, shuffle=True, random_state=seed)
    folds = list(kf.split(np.arange(n_words)))
    fold_data = {name: build_ridge_ops(X, folds, lambda_grid) for name, X in designs.items()}
    nLam = len(lambda_grid)

    cvLL_intercept = cv_loglik_intercept(Y, [{"tr": tr, "te": te} for tr, te in folds])

    obsStat = {}
    bestLamIdx = {}
    cv_r2 = {}
    adj_r2 = {}
    for name, X in designs.items():
        cvLL = cv_loglik_all(Y, fold_data[name], nLam)
        bestLamIdx[name] = cvLL.argmax(axis=0)
        obsStat[name] = cvLL[bestLamIdx[name], np.arange(n_neurons)]
        cv_r2[name] = cv_r2_at_best_lambda(Y, fold_data[name], bestLamIdx[name])

        # refit on all data at each neuron's best lambda, for adjusted R^2 (in-sample)
        p = X.shape[1]
        I0 = np.eye(p); I0[0, 0] = 0.0
        XtX = X.T @ X
        XtY = X.T @ Y
        Beta = np.zeros((p, n_neurons))
        bestLambda_vals = lambda_grid[bestLamIdx[name]]
        for lam in np.unique(bestLambda_vals):
            sel = bestLambda_vals == lam
            Beta[:, sel] = np.linalg.solve(XtX + lam * I0, XtY[:, sel])
        adj_r2[name] = adjusted_r2_insample(X, Y, Beta)

    if verbose:
        print(f"Running {n_perm} permutations x {n_neurons} neurons x {nLam} lambdas "
              f"x 3 models (p_main={designs['main'].shape[1]}, "
              f"p_interact={designs['interact'].shape[1]}, p_full={designs['full'].shape[1]})...")

    geCount = {name: np.zeros(n_neurons) for name in designs}
    for s in range(n_perm):
        perm = rng.permutation(n_words)
        Yperm = Y[perm]
        for name in designs:
            ns = cv_loglik_all(Yperm, fold_data[name], nLam).max(axis=0)
            geCount[name] += (ns >= obsStat[name])
        if verbose and (s + 1) % 100 == 0:
            print(f"  perm {s + 1}/{n_perm} done")

    out = {
        "n_neurons": n_neurons, "n_words": n_words, "nPC_int": nPC_int,
        "sem_explained_var_pct": sem_expl, "syn_explained_var_pct": syn_expl,
        "cvLL_intercept": cvLL_intercept, "alpha": alpha, "n_perm": n_perm,
        "lambda_grid": lambda_grid,
    }
    for name in designs:
        pval = (1 + geCount[name]) / (n_perm + 1)
        is_sig = pval < alpha
        nSig = int(is_sig.sum())
        deltaLL_obs = obsStat[name] - cvLL_intercept
        if verbose:
            print(f"{name:10s} encoding (p < {alpha}): {nSig} / {n_neurons} = {100 * nSig / n_neurons:.1f}%")
        out[name] = {
            "pval": pval, "is_sig": is_sig, "obsStat": obsStat[name],
            "deltaLL_obs": deltaLL_obs, "nSig": nSig, "p_predictors": designs[name].shape[1],
            "cv_r2": cv_r2[name], "adj_r2": adj_r2[name],
        }
    return out


def _ols_fit(X, Y):
    """Closed-form OLS: Beta = (X'X)^-1 X'Y. X includes an intercept column."""
    XtX = X.T @ X
    XtY = X.T @ Y
    Beta = np.linalg.solve(XtX, XtY)
    return Beta


def _ols_r2_and_ftest(X, Y, Beta, p_reduced=0):
    """
    In-sample R^2, adjusted R^2, and an F-test of the model against an
    intercept-only null (p_reduced=0) or against a reduced model with
    p_reduced predictors (nested F-test, e.g. full vs main).
    X includes the intercept column; p = X.shape[1]-1 predictors (excluding intercept).
    """
    n, p_with_intercept = X.shape
    p = p_with_intercept - 1
    Yhat = X @ Beta
    ss_res = np.sum((Y - Yhat) ** 2, axis=0)
    ss_tot = np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
    r2 = 1 - ss_res / (ss_tot + 1e-12)
    denom = n - p - 1
    adj_r2 = np.full_like(r2, np.nan) if denom <= 0 else 1 - (1 - r2) * (n - 1) / denom

    df1 = p - p_reduced
    df2 = n - p - 1
    if p_reduced == 0:
        ss_res_reduced = ss_tot
    else:
        ss_res_reduced = None  # filled in by caller for nested tests
    return r2, adj_r2, ss_res, df1, df2


def run_ols_three_models(sem_raw, syn_raw, Y, *, nPC_int=3, alpha=0.05, verbose=True):
    """
    Plain OLS version of the three-model semantic x syntax interaction test
    (no ridge regularization, no CV, no permutation - matches a fixed-effects
    OLS methods spec):
      1. main     = intercept + z-scored semantic PCs + z-scored syntax PCs
      2. interact = intercept + orthogonalized semantic-PC x syntax-PC interactions
                    (each interaction column residualized against [1, main effects]
                    via OLS before being used as a predictor, so interaction
                    variance isn't confounded with main-effect variance)
      3. full     = intercept + main effects + orthogonalized interaction terms

    Model quality is reported via adjusted R^2 (in-sample, OLS formula:
    1-(1-R2)*(n-1)/(n-p-1)), which penalizes model complexity directly - no
    permutation testing needed since OLS significance follows the standard
    F-distribution in closed form. Two F-tests are reported per model:
    vs. intercept-only (is this model's fit better than chance), and (for
    'full' only) vs. 'main' (nested F-test: do interaction terms add
    significant explanatory power beyond main effects alone).

    Returns dict with keys "main", "interact", "full", each holding
    {r2, adj_r2, f_stat, f_pval, is_sig, nSig, p_predictors}, plus for "full"
    additionally {f_stat_vs_main, f_pval_vs_main, is_sig_vs_main, nSig_vs_main}.
    """
    n_words, n_neurons = Y.shape
    sem_pc, sem_expl = _pc_scores(sem_raw, nPC_int)
    syn_pc, syn_expl = _pc_scores(syn_raw, nPC_int)
    sem_pc = zscore(sem_pc)
    syn_pc = zscore(syn_pc)
    if verbose:
        print(f"PCA: {nPC_int} semantic PCs explain {sem_expl:.2f}%, "
              f"{nPC_int} syntax PCs explain {syn_expl:.2f}%")

    Xmain_noint = np.concatenate([sem_pc, syn_pc], axis=1)
    Xint_raw = (sem_pc[:, :, None] * syn_pc[:, None, :]).reshape(n_words, nPC_int * nPC_int)
    Xint = orthogonalize_interactions(Xint_raw, Xmain_noint)
    # re-standardize after residualizing - orthogonalization shrinks variance
    # (the shared part with main effects is removed), so without this the
    # interaction columns are no longer unit-variance and their betas aren't
    # on the same standardized scale as the word/context betas
    Xint = zscore(Xint)
    ones = np.ones((n_words, 1))

    designs = {
        "main": np.concatenate([ones, sem_pc, syn_pc], axis=1),
        "interact": np.concatenate([ones, Xint], axis=1),
        "full": np.concatenate([ones, sem_pc, syn_pc, Xint], axis=1),
    }

    out = {"n_neurons": n_neurons, "n_words": n_words, "nPC_int": nPC_int,
           "sem_explained_var_pct": sem_expl, "syn_explained_var_pct": syn_expl,
           "alpha": alpha,
           # column ranges within "full" model's Beta (index 0 = intercept)
           "full_predictor_groups": {
               "word": (1, 1 + nPC_int),
               "context": (1 + nPC_int, 1 + 2 * nPC_int),
               "interaction": (1 + 2 * nPC_int, 1 + 2 * nPC_int + nPC_int * nPC_int),
           }}

    fits = {}
    for name, X in designs.items():
        Beta = _ols_fit(X, Y)
        r2, adj_r2, ss_res, df1, df2 = _ols_r2_and_ftest(X, Y, Beta, p_reduced=0)
        ss_tot = np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
        f_stat = ((ss_tot - ss_res) / df1) / (ss_res / df2 + 1e-12)
        f_pval = stats.f.sf(f_stat, df1, df2)
        is_sig = f_pval < alpha
        nSig = int(is_sig.sum())
        fits[name] = {"Beta": Beta, "ss_res": ss_res}
        out[name] = {
            "r2": r2, "adj_r2": adj_r2, "f_stat": f_stat, "f_pval": f_pval,
            "is_sig": is_sig, "nSig": nSig, "p_predictors": X.shape[1] - 1,
            "Beta": Beta,  # standardized coefficients: [intercept, ...predictors], predictors already z-scored
        }
        if verbose:
            print(f"{name:10s} OLS (F-test vs intercept, p<{alpha}): {nSig}/{n_neurons} = "
                  f"{100*nSig/n_neurons:.1f}%   mean adj_r2={adj_r2.mean():.5f}")

    # nested F-test: full vs main (does adding interaction terms help beyond main effects?)
    p_full = designs["full"].shape[1] - 1
    p_main = designs["main"].shape[1] - 1
    df1 = p_full - p_main
    df2 = n_words - p_full - 1
    f_stat_nested = ((fits["main"]["ss_res"] - fits["full"]["ss_res"]) / df1) / (fits["full"]["ss_res"] / df2 + 1e-12)
    f_pval_nested = stats.f.sf(f_stat_nested, df1, df2)
    is_sig_nested = f_pval_nested < alpha
    out["full"]["f_stat_vs_main"] = f_stat_nested
    out["full"]["f_pval_vs_main"] = f_pval_nested
    out["full"]["is_sig_vs_main"] = is_sig_nested
    out["full"]["nSig_vs_main"] = int(is_sig_nested.sum())
    if verbose:
        print(f"full vs main (nested F-test, p<{alpha}): {out['full']['nSig_vs_main']}/{n_neurons} = "
              f"{100*out['full']['nSig_vs_main']/n_neurons:.1f}% - interaction adds signal beyond main effects")

    def partial_ftest(X_full, ss_res_full, drop_lo, drop_hi):
        """Type-III partial F-test: is the block X_full[:, drop_lo:drop_hi]
        significant, controlling for every other column in X_full?"""
        keep_cols = [c for c in range(X_full.shape[1]) if not (drop_lo <= c < drop_hi)]
        X_reduced = X_full[:, keep_cols]
        Beta_r = _ols_fit(X_reduced, Y)
        ss_res_reduced = np.sum((Y - X_reduced @ Beta_r) ** 2, axis=0)
        p_full_ = X_full.shape[1] - 1
        p_reduced_ = X_reduced.shape[1] - 1
        df1_ = p_full_ - p_reduced_
        df2_ = n_words - p_full_ - 1
        f_stat_ = ((ss_res_reduced - ss_res_full) / df1_) / (ss_res_full / df2_ + 1e-12)
        f_pval_ = stats.f.sf(f_stat_, df1_, df2_)
        return f_pval_ < alpha

    # per-predictor-block significance within "main" (word, context - each controlling for the other)
    Xmain = designs["main"]
    sig_word_main = partial_ftest(Xmain, fits["main"]["ss_res"], 1, 1 + nPC_int)
    sig_context_main = partial_ftest(Xmain, fits["main"]["ss_res"], 1 + nPC_int, 1 + 2 * nPC_int)
    out["main"]["block_sig"] = {"word": sig_word_main, "context": sig_context_main}

    # per-predictor-block significance within "full" (word, context, interaction -
    # each controlling for the other two; interaction block = same test as full_vs_main)
    Xfull = designs["full"]
    g = out["full_predictor_groups"]
    sig_word_full = partial_ftest(Xfull, fits["full"]["ss_res"], *g["word"])
    sig_context_full = partial_ftest(Xfull, fits["full"]["ss_res"], *g["context"])
    sig_interaction_full = is_sig_nested  # dropping interaction from full = main
    out["full"]["block_sig"] = {"word": sig_word_full, "context": sig_context_full,
                                 "interaction": sig_interaction_full}

    if verbose:
        for name, blocks in (("main", out["main"]["block_sig"]), ("full", out["full"]["block_sig"])):
            counts = {k: int(v.sum()) for k, v in blocks.items()}
            print(f"{name} block-significance counts: {counts}")

    return out
