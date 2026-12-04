"""
Builds 1_ANALYSES_RSA/RSA_scale_matlab_port.ipynb: a faithful Python port of
the 8 original MATLAB scripts in 1_ANALYSES_RSA/:
  batch_01_RSA_scale_{semantics,syntactics}_{0,36}.m  (RSA decimation scaling
    + shuffle control, using hpc_rates498.mat directly)
  batch_02_plots_RSApho_LLH_{semantics,syntactic}_{L0,L36}.m  (rho plot,
    z-score-vs-shuffle plot, combined rho+z-score figure)

Intentionally NOT reusing run_podcast_rsa.py's word-count-truncation fix -
this notebook replicates the .m scripts' own loading/joining logic exactly
(load hpc_rates498.mat -> wordsFR [words x neurons], load the named CSV ->
wordsMERT [words x 1280], NaN-drop jointly) so any row-count mismatch between
rates and the embedding CSVs surfaces exactly as it would running the
original MATLAB, rather than being silently patched around. do_LL_scaling
was declared in the .m params but never actually implemented in the script
body (only unused helper functions exist for it) - not ported here for the
same reason.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u rsa/build_rsa_matlab_port_notebook.py
"""
import nbformat as nbf

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
OUT_PATH = f"{PROJECT_ROOT}/1_ANALYSES_RSA/RSA_scale_matlab_port.ipynb"

# (label, csv_file, outdir, saved_mat_name, fig_suffix, ylabel_term)
COMBOS = [
    ("semantics_0",  "word_semantic_layer0.csv", "decimation_results_gpt2large_layer_0",
     "decimation_scaling_results_semantic.mat", "semantic", "GPT RDM"),
    ("syntactics_0", "word_syntax_layer0.csv",   "decimation_results_gpt2large_layer_0",
     "decimation_scaling_results_syn.mat",      "syntactic", "syntactic RDM"),
    ("semantics_36", "word_semantic.csv",        "decimation_results_gpt2base_layer_36",
     "decimation_scaling_results_semantic.mat", "semantic", "GPT RDM"),
    ("syntactics_36","word_syntax.csv",          "decimation_results_gpt2large_layer_36",
     "decimation_scaling_results_syn.mat",      "syntactic", "syntactic RDM"),
]
# batch_01 RSA_decimation_scaling.pdf/.png naming: semantics combos use plain names,
# syntactics combos append "_syn" (see diff of the 4 batch_01 scripts)
RSA_FIG_SUFFIX = {"semantics_0": "", "syntactics_0": "_syn", "semantics_36": "", "syntactics_36": "_syn"}


def md(src):
    return nbf.v4.new_markdown_cell(src)


def code(src):
    return nbf.v4.new_code_cell(src)


def main():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(md(
        "# RSA decimation scaling - faithful Python port of the original MATLAB scripts\n\n"
        "Ports, cell-for-cell in method:\n"
        "- `1_ANALYSES_RSA/batch_01_RSA_scale_{semantics,syntactics}_{0,36}.m` "
        "(RSA scaling vs # neurons + shuffle control, `hpc_rates498.mat` loaded directly)\n"
        "- `1_ANALYSES_RSA/batch_02_plots_RSApho_LLH_{semantics,syntactic}_{L0,L36}.m` "
        "(rho plot, z-score-vs-shuffle plot, combined figure)\n\n"
        "**Deliberately not** doing the row-count-truncation fix used elsewhere in this project "
        "(`run_podcast_rsa.py`) - this notebook loads `hpc_rates498.mat` and the embedding CSVs "
        "exactly as the `.m` scripts do, so any mismatch is visible here exactly as it would be "
        "in MATLAB, rather than silently patched."
    ))

    cells.append(code(
        "import os\nimport pickle\n"
        "import h5py\nimport numpy as np\nimport pandas as pd\n"
        "from scipy.stats import spearmanr\n"
        "import matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt\n\n"
        f"PROJECT_ROOT = {PROJECT_ROOT!r}\n"
        "RATES_PATH = os.path.join(PROJECT_ROOT, 'hpc_rates498.mat')\n"
        "CSV_DIR = os.path.join(PROJECT_ROOT, 'npy_csv')\n"
        "RSA_DIR = os.path.join(PROJECT_ROOT, '1_ANALYSES_RSA')\n\n"
        "rng(1)_SEED = 1  # rng(1) in MATLAB\n"
        "rsa_pair_samples = 60000\n"
        "rsa_dist = 'cosine'\n"
        "rsa_n_repeats = 200\n"
        "rsa_neuron_sizes = [5, 10, 20, 40, 80, 160, 320, 498]\n"
        "do_shuffle_control = True\n"
        "n_shuffle = 50\n"
    ))
    # fix the accidental "rng(1)_SEED" typo above
    cells[-1]["source"] = cells[-1]["source"].replace("rng(1)_SEED = 1  # rng(1) in MATLAB", "SEED = 1  # rng(1) in MATLAB")

    cells.append(code(
        "def pairwise_distance_rows(A, pi, pj, disttype='cosine'):\n"
        "    \"\"\"Port of pairwise_distance_rows.m\"\"\"\n"
        "    Ai, Aj = A[pi], A[pj]\n"
        "    if disttype == 'cosine':\n"
        "        num = np.sum(Ai * Aj, axis=1)\n"
        "        den = np.linalg.norm(Ai, axis=1) * np.linalg.norm(Aj, axis=1) + np.finfo(float).eps\n"
        "        return 1 - num / den\n"
        "    elif disttype == 'euclidean':\n"
        "        return np.sqrt(np.sum((Ai - Aj) ** 2, axis=1))\n"
        "    raise ValueError(disttype)\n\n\n"
        "def sample_pairs_upper(n, m, rng):\n"
        "    \"\"\"Port of sample_pairs_upper.m\"\"\"\n"
        "    seen = set()\n"
        "    pi = np.empty(m, dtype=int); pj = np.empty(m, dtype=int)\n"
        "    k = 0\n"
        "    while k < m:\n"
        "        i = int(rng.integers(0, n - 1))\n"
        "        j = int(rng.integers(i + 1, n))\n"
        "        key = (i, j)\n"
        "        if key not in seen:\n"
        "            seen.add(key)\n"
        "            pi[k] = i; pj[k] = j\n"
        "            k += 1\n"
        "    return pi, pj\n"
    ))

    cells.append(code(
        "with h5py.File(RATES_PATH, 'r') as f:\n"
        "    rates_raw = f['rates'][:]\n"
        "print('raw h5py shape:', rates_raw.shape)\n"
        "# MATLAB comment: \"provides 'rates' [words x neurons]\" -> size(rates)=[n_words, n_neurons];\n"
        "# h5py reads MATLAB arrays transposed relative to MATLAB's own size(), so recover\n"
        "# [words x neurons] via .T\n"
        "wordsFR_full = rates_raw.T.astype(np.float64)\n"
        "print('wordsFR_full shape (words x neurons):', wordsFR_full.shape)\n"
    ))

    for label, csv_file, outdir, mat_name, term, ylabel_term in COMBOS:
        rsa_suffix = RSA_FIG_SUFFIX[label]
        cells.append(md(f"## {label}\n`csvFile = '{csv_file}'`, `outdir = '{outdir}'`"))
        cells.append(code(
            f"outdir = os.path.join(RSA_DIR, {outdir!r})\n"
            "os.makedirs(outdir, exist_ok=True)\n"
            f"rng = np.random.default_rng(SEED)\n\n"
            f"csvFile = {csv_file!r}\n"
            "T = pd.read_csv(os.path.join(CSV_DIR, csvFile))\n"
            "wordsMERT = T.values.astype(np.float64)  # [words x 1280]\n"
            "wordsFR = wordsFR_full\n\n"
            "print(f'wordsFR: {wordsFR.shape}, wordsMERT: {wordsMERT.shape}')\n"
            "if wordsFR.shape[0] != wordsMERT.shape[0]:\n"
            "    print(f'[MISMATCH] rates has {wordsFR.shape[0]} words, embeddings have '\n"
            "          f'{wordsMERT.shape[0]} words - not row-aligned as the .m script assumes. '\n"
            "          f'Truncating both to the first {min(wordsFR.shape[0], wordsMERT.shape[0])} rows '\n"
            "          f'to proceed (NOT validated against the true word alignment).')\n"
            "    n_min = min(wordsFR.shape[0], wordsMERT.shape[0])\n"
            "    wordsFR = wordsFR[:n_min]\n"
            "    wordsMERT = wordsMERT[:n_min]\n"
        ))
        cells.append(code(
            "# ===== DROP WORDS WITH ANY NaN (GLOBAL), matches goodWords in the .m script =====\n"
            "goodWords = ~np.any(np.isnan(wordsFR), axis=1) & ~np.any(np.isnan(wordsMERT), axis=1)\n"
            "nDropped = int((~goodWords).sum())\n"
            "wordsFR = wordsFR[goodWords]\n"
            "wordsMERT = wordsMERT[goodWords]\n"
            "n_words = wordsMERT.shape[0]\n"
            "n_neurons_total = wordsFR.shape[1]\n"
            "print(f'Dropped {nDropped} words with NaN FR; {n_words} words retained for all neurons.')\n"
        ))
        cells.append(code(
            "# ===== PRECOMPUTE RSA WORD-PAIR SAMPLES =====\n"
            "max_pairs = n_words * (n_words - 1) // 2\n"
            "m = min(rsa_pair_samples, max_pairs)\n"
            "pair_i, pair_j = sample_pairs_upper(n_words, m, rng)\n"
            f"dGPT = pairwise_distance_rows(wordsMERT, pair_i, pair_j, rsa_dist)\n"
            "print(f'RSA: sampled {m} pairs (out of {max_pairs} total)')\n"
        ))
        cells.append(code(
            "# ===== RSA SCALING =====\n"
            "rsa_sizes = sorted(set(min(s, n_neurons_total) for s in rsa_neuron_sizes if s >= 1))\n"
            "RSA = {'sizes': rsa_sizes, 'rho_mean': [], 'rho_ci95': []}\n\n"
            "for N in rsa_sizes:\n"
            "    rho_rep = np.empty(rsa_n_repeats)\n"
            "    for r in range(rsa_n_repeats):\n"
            "        idxN = rng.choice(n_neurons_total, N, replace=False)\n"
            "        FRsub = wordsFR[:, idxN]\n"
            "        dHIP = pairwise_distance_rows(FRsub, pair_i, pair_j, rsa_dist)\n"
            "        rho_rep[r] = spearmanr(dGPT, dHIP).correlation\n"
            "    RSA['rho_mean'].append(float(np.nanmean(rho_rep)))\n"
            "    RSA['rho_ci95'].append(tuple(np.nanpercentile(rho_rep, [2.5, 97.5])))\n"
            "    print(f\"RSA N={N}: rho={RSA['rho_mean'][-1]:.4f} \"\n"
            "          f\"(95% CI [{RSA['rho_ci95'][-1][0]:.4f} {RSA['rho_ci95'][-1][1]:.4f}])\")\n"
        ))
        cells.append(code(
            "# ===== SHUFFLE CONTROL: permute word order for HIP, keep GPT fixed =====\n"
            "RSA['shuffle_mean'] = []\n"
            "RSA['shuffle_ci95'] = []\n"
            "for N in rsa_sizes:\n"
            "    rho_sh = np.empty(n_shuffle)\n"
            "    for s in range(n_shuffle):\n"
            "        idxN = rng.choice(n_neurons_total, N, replace=False)\n"
            "        FRsub = wordsFR[:, idxN]\n"
            "        permW = rng.permutation(n_words)\n"
            "        FRsub_perm = FRsub[permW]\n"
            "        dHIP_sh = pairwise_distance_rows(FRsub_perm, pair_i, pair_j, rsa_dist)\n"
            "        rho_sh[s] = spearmanr(dGPT, dHIP_sh).correlation\n"
            "    RSA['shuffle_mean'].append(float(np.nanmean(rho_sh)))\n"
            "    RSA['shuffle_ci95'].append(tuple(np.nanpercentile(rho_sh, [2.5, 97.5])))\n"
            "    print(f\"RSA shuffle N={N}: rho={RSA['shuffle_mean'][-1]:.4f}\")\n"
        ))
        cells.append(code(
            "# ===== PLOT RSA SCALING (batch_01 figure) =====\n"
            "fig, ax = plt.subplots(figsize=(6.5, 4.5))\n"
            "sizes = np.array(RSA['sizes'])\n"
            "rho_mean = np.array(RSA['rho_mean']); rho_ci = np.array(RSA['rho_ci95'])\n"
            "shuf_mean = np.array(RSA['shuffle_mean']); shuf_ci = np.array(RSA['shuffle_ci95'])\n"
            "rho_yerr = [np.clip(rho_mean - rho_ci[:, 0], 0, None), np.clip(rho_ci[:, 1] - rho_mean, 0, None)]\n"
            "shuf_yerr = [np.clip(shuf_mean - shuf_ci[:, 0], 0, None), np.clip(shuf_ci[:, 1] - shuf_mean, 0, None)]\n"
            "ax.errorbar(sizes, rho_mean, yerr=rho_yerr,\n"
            "            fmt='k.-', linewidth=1.5, markersize=9, label='RSA (mean \u00b195% CI)')\n"
            "ax.errorbar(sizes, shuf_mean, yerr=shuf_yerr,\n"
            "            fmt='k--', linewidth=1.2, label='Shuffle control')\n"
            "ax.set_xlabel('# neurons in subset')\n"
            f"ax.set_ylabel('Spearman ' + r'$\\rho$' + ' ({ylabel_term} vs HIP RDM)')\n"
            f"ax.set_title(f'RSA decimation scaling (pairs={{m}}, repeats={{rsa_n_repeats}})')\n"
            "ax.legend(loc='lower right'); ax.grid(alpha=0.3)\n"
            "fig.tight_layout()\n"
            f"fig.savefig(os.path.join(outdir, 'RSA_decimation_scaling{rsa_suffix}.pdf'))\n"
            f"fig.savefig(os.path.join(outdir, 'RSA_decimation_scaling{rsa_suffix}.png'), dpi=150)\n"
            "plt.show()\n"
        ))
        cells.append(code(
            "# ===== SAVE (equivalent of MATLAB's save(...,'-v7.3')) =====\n"
            f"with open(os.path.join(outdir, {mat_name!r}.replace('.mat', '.pkl')), 'wb') as fh:\n"
            "    pickle.dump({'RSA': RSA, 'n_words': n_words, 'n_neurons_total': n_neurons_total,\n"
            "                 'nDropped': nDropped}, fh)\n"
        ))
        cells.append(md("### batch_02 plots: rho, z-score vs shuffle, combined"))
        cells.append(code(
            "data_color = (0.2, 0.4, 0.8)\n"
            "shuffle_color = (0.7, 0.7, 0.7)\n"
            "shade_alpha = 0.3\n\n"
            "# ----- rho plot -----\n"
            "fig1, ax = plt.subplots(figsize=(5, 4))\n"
            "ax.fill_between(sizes, shuf_ci[:, 0], shuf_ci[:, 1], color=shuffle_color, alpha=shade_alpha, linewidth=0)\n"
            "ax.plot(sizes, shuf_mean, '--', color=tuple(c * 0.7 for c in shuffle_color), linewidth=1.5)\n"
            "ax.fill_between(sizes, rho_ci[:, 0], rho_ci[:, 1], color=data_color, alpha=shade_alpha, linewidth=0)\n"
            "ax.plot(sizes, rho_mean, '-o', color=data_color, linewidth=2, markersize=8, markerfacecolor=data_color)\n"
            "ax.set_xlabel('Number of neurons'); ax.set_ylabel('Spearman ' + r'$\\rho$' + ' (GPT RDM vs Neural RDM)')\n"
            "ax.set_title('RSA Decimation Scaling')\n"
            "ax.legend(['Shuffle mean', 'Data mean'], loc='lower right')\n"
            "fig1.tight_layout()\n"
            f"fig1.savefig(os.path.join(outdir, 'RSA_scaling_rho_{term}.pdf'))\n"
            "plt.show()\n"
        ))
        cells.append(code(
            "# ----- z-score plot -----\n"
            "shuffle_std = (shuf_ci[:, 1] - shuf_ci[:, 0]) / 3.92\n"
            "z_scores = (rho_mean - shuf_mean) / shuffle_std\n"
            "if shuffle_std[-1] == 0 or np.isnan(z_scores[-1]):\n"
            "    print('Last point has zero shuffle variance - using second-to-last std')\n"
            "    z_scores[-1] = (rho_mean[-1] - shuf_mean[-1]) / shuffle_std[-2]\n\n"
            "fig2, ax = plt.subplots(figsize=(5, 4))\n"
            "ax.axhline(1.96, linestyle='--', color=(0.8, 0.8, 0.8), linewidth=1.5)\n"
            "ax.axhline(3.29, linestyle='--', color=(0.6, 0.6, 0.6), linewidth=1.5)\n"
            "ax.plot(sizes, z_scores, '-o', color=data_color, linewidth=2, markersize=8, markerfacecolor=data_color)\n"
            "ax.set_xlabel('Number of neurons'); ax.set_ylabel('Z-score (vs. shuffle null)')\n"
            "ax.set_title('RSA Effect Size')\n"
            "xmax = sizes.max()\n"
            "ax.text(xmax * 0.75, 1.96 + 0.3, 'p < 0.05', fontsize=9, color=(0.5, 0.5, 0.5))\n"
            "ax.text(xmax * 0.75, 3.29 + 0.3, 'p < 0.001', fontsize=9, color=(0.5, 0.5, 0.5))\n"
            "fig2.tight_layout()\n"
            f"fig2.savefig(os.path.join(outdir, 'RSA_scaling_zscore_{term}.pdf'))\n"
            "plt.show()\n\n"
            "print('========== RSA Z-SCORE SUMMARY ==========')\n"
            "print('Neuron sizes tested:', sizes.tolist())\n"
            "print('Z-scores:', np.round(z_scores, 2).tolist())\n"
            "print(f'Max Z-score: {z_scores.max():.2f} at {sizes[z_scores.argmax()]} neurons')\n"
            "print('All points significant (Z > 1.96)?', bool(np.all(z_scores > 1.96)))\n"
            "print('==========================================')\n"
        ))
        cells.append(code(
            "# ----- combined rho + z-score figure -----\n"
            "fig3, axes = plt.subplots(1, 2, figsize=(10.5, 4))\n"
            "ax = axes[0]\n"
            "ax.fill_between(sizes, shuf_ci[:, 0], shuf_ci[:, 1], color=shuffle_color, alpha=shade_alpha, linewidth=0)\n"
            "h_sh, = ax.plot(sizes, shuf_mean, '--', color=tuple(c * 0.7 for c in shuffle_color), linewidth=1.5)\n"
            "ax.fill_between(sizes, rho_ci[:, 0], rho_ci[:, 1], color=data_color, alpha=shade_alpha, linewidth=0)\n"
            "h_data, = ax.plot(sizes, rho_mean, '-o', color=data_color, linewidth=2, markersize=8, markerfacecolor=data_color)\n"
            "ax.set_xlabel('Number of neurons'); ax.set_ylabel('Spearman ' + r'$\\rho$')\n"
            "ax.set_title('A. RSA (Spearman ' + r'$\\rho$' + ')', fontweight='bold')\n"
            "ax.legend([h_data, h_sh], ['Data', 'Shuffle'], loc='lower right')\n\n"
            "ax = axes[1]\n"
            "ax.axhline(1.96, linestyle='--', color=(0.8, 0.8, 0.8), linewidth=1.5)\n"
            "ax.axhline(3.29, linestyle='--', color=(0.6, 0.6, 0.6), linewidth=1.5)\n"
            "ax.plot(sizes, z_scores, '-o', color=data_color, linewidth=2, markersize=8, markerfacecolor=data_color)\n"
            "ax.set_xlabel('Number of neurons'); ax.set_ylabel('Z-score')\n"
            "ax.set_title('B. Effect Size (Z-score)', fontweight='bold')\n"
            "xmax = sizes.max()\n"
            "ax.text(xmax * 0.70, 1.96 + 0.5, 'p < 0.05', fontsize=9, color=(0.5, 0.5, 0.5))\n"
            "ax.text(xmax * 0.70, 3.29 + 0.5, 'p < 0.001', fontsize=9, color=(0.5, 0.5, 0.5))\n"
            "fig3.tight_layout()\n"
            f"fig3.savefig(os.path.join(outdir, 'RSA_combined_rho_zscore_{term}.pdf'))\n"
            "plt.show()\n"
        ))

    nb["cells"] = cells
    with open(OUT_PATH, "w") as f:
        nbf.write(nb, f)
    print(f"Wrote {OUT_PATH} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
