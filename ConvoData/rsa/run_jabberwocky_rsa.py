"""
Python port of 1_ANALYSES_RSA/batch_01_RSA_scale_{semantics,syntactics}_{0,36}.m
(RSA decimation scaling: Spearman rho between GPT-embedding RDM and neural RDM
vs number of neurons pooled), applied to the Jabberwocky stimulus.

Only Jabberwocky supports the pooled-neuron design the original script uses:
5 patients (PTYFF_task###, PTYFG_task###, PTYFI_task###, PTYFK_task###,
PTYFP_task###) heard the IDENTICAL 1890-word stimulus, so their neurons can be
horizontally concatenated into one pooled population (187 neurons total) all
indexed by the same word sequence - same assumption the original single-session
498-neuron script relies on. (Conversation-data patients heard different
transcripts, so this pooling isn't valid there - would need a per-patient
version instead.)

Method (unchanged from the .m script):
  - Sample ~60000 unique word pairs (i<j) once per (embedding_type, layer)
  - dGPT = cosine distance between GPT embeddings, on those pairs
  - For each neuron-subset size N: 200 repeats of {randomly pick N of the 187
    pooled neurons, compute dHIP on the same word pairs, Spearman rho(dGPT,dHIP)}
  - Shuffle control: same but with HIP word order permuted (breaks the
    embedding<->neural mapping) - 50 repeats per size, the null/noise floor

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u rsa/run_jabberwocky_rsa.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# editable text in Illustrator: TrueType/CID embedding (not Type 3 outlines), Helvetica-metric font,
# and math text (rho) in the same font so it stays editable too
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans",
    "mathtext.it": "Nimbus Sans:italic", "mathtext.bf": "Nimbus Sans:bold",
})

import jabberwocky_spike_rates as jsr

PATIENTS = ["PTYFC_task###", "PTYFD_task###", "PTYFF_task###", "PTYFG_task###",
            "PTYFI_task###", "PTYFK_task###", "PTYFP_task###", "PTYFX_task###"]
EMB_LAYER_COMBOS = [("semantic", 0), ("syntax", 0), ("semantic", 36), ("syntax", 36)]

OUT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/Jabberwocky/RSAResults" + jsr.RESULT_SUFFIX
FIG_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/6_figures"

RSA_PAIR_SAMPLES = 60000
RSA_N_REPEATS = 200
N_SHUFFLE = 50
NEURON_SIZES = [5, 10, 20, 40, 80, 160, 297]
SEED = 1

# same pink/purple used for the Jabberwocky encoding figure
PINK = "#D6336C"    # semantic
PURPLE = "#6741D9"  # syntax


def build_pooled_matrix(embedding_type, layer):
    datas = {p: jsr.load_embedding_and_rates(p, embedding_type, layer) for p in PATIENTS}
    row_sets = [set(d["word_meta"]["src_word_row"].tolist()) for d in datas.values()]
    inter = sorted(set.intersection(*row_sets))

    X = None
    Y_blocks = []
    for i, p in enumerate(PATIENTS):
        d = datas[p]
        meta = d["word_meta"]
        idx_map = {row: j for j, row in enumerate(meta["src_word_row"].tolist())}
        sel = [idx_map[r] for r in inter]
        if i == 0:
            X = d["X"][sel]
        Y_blocks.append(d["Y"][sel])
    Y = np.concatenate(Y_blocks, axis=1)
    return X, Y, len(inter)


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


def run_rsa(X, Y, rng):
    n_words, n_neurons_total = Y.shape
    max_pairs = n_words * (n_words - 1) // 2
    m = min(RSA_PAIR_SAMPLES, max_pairs)
    pair_i, pair_j = sample_pairs(n_words, m, rng)
    dGPT = cosine_distance_pairs(X, pair_i, pair_j)

    sizes = sorted(set(min(s, n_neurons_total) for s in NEURON_SIZES if s >= 1))
    out = {"sizes": sizes, "rho_mean": [], "rho_lo": [], "rho_hi": [],
           "shuf_mean": [], "shuf_lo": [], "shuf_hi": [], "n_words": n_words, "n_pairs": m}

    for N in sizes:
        rhos = np.empty(RSA_N_REPEATS)
        for r in range(RSA_N_REPEATS):
            idxN = rng.choice(n_neurons_total, N, replace=False)
            dHIP = cosine_distance_pairs(Y[:, idxN], pair_i, pair_j)
            rhos[r] = spearmanr(dGPT, dHIP).correlation
        out["rho_mean"].append(float(np.nanmean(rhos)))
        lo, hi = np.nanpercentile(rhos, [2.5, 97.5])
        out["rho_lo"].append(float(lo)); out["rho_hi"].append(float(hi))

        shs = np.empty(N_SHUFFLE)
        for s in range(N_SHUFFLE):
            idxN = rng.choice(n_neurons_total, N, replace=False)
            perm = rng.permutation(n_words)
            dHIP_sh = cosine_distance_pairs(Y[perm][:, idxN], pair_i, pair_j)
            shs[s] = spearmanr(dGPT, dHIP_sh).correlation
        out["shuf_mean"].append(float(np.nanmean(shs)))
        lo, hi = np.nanpercentile(shs, [2.5, 97.5])
        out["shuf_lo"].append(float(lo)); out["shuf_hi"].append(float(hi))

        print(f"  N={N}: rho={out['rho_mean'][-1]:.4f} (95% CI [{out['rho_lo'][-1]:.4f}, {out['rho_hi'][-1]:.4f}])"
              f"  shuffle={out['shuf_mean'][-1]:.4f}")
    return out


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    results = {}
    for embedding_type, layer in EMB_LAYER_COMBOS:
        print(f"\n{'='*60}\n  {embedding_type} layer {layer}")
        X, Y, n_words = build_pooled_matrix(embedding_type, layer)
        print(f"  pooled: {n_words} words x {Y.shape[1]} neurons")
        res = run_rsa(X, Y, rng)
        results[(embedding_type, layer)] = res
        with open(os.path.join(OUT_ROOT, f"rsa_{embedding_type}_layer{layer}.pkl"), "wb") as f:
            pickle.dump(res, f)
    plot_combined(results)


def plot_combined(results):
    # combined figure: 4 curves + one averaged shuffle-null band
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_box_aspect(1)  # square plotting area
    styles = {
        ("semantic", 0): dict(color=PINK, linestyle="--", marker="o", label="semantic L0"),
        ("syntax", 0): dict(color=PURPLE, linestyle="--", marker="o", label="syntax L0"),
        ("semantic", 36): dict(color=PINK, linestyle="-", marker="s", label="semantic L36"),
        ("syntax", 36): dict(color=PURPLE, linestyle="-", marker="s", label="syntax L36"),
    }
    all_shuf_mean = []
    for key, res in results.items():
        sizes = res["sizes"]; n_words = res["n_words"]
        positions = np.arange(len(sizes))  # evenly spaced regardless of numeric gaps
        rho = np.array(res["rho_mean"])
        lo = np.array(res["rho_lo"]); hi = np.array(res["rho_hi"])
        st = styles[key]
        ax.plot(positions, rho, **st, linewidth=1.8, markersize=6)
        ax.fill_between(positions, lo, hi, color=st["color"], alpha=0.15, linewidth=0)
        all_shuf_mean.append(res["shuf_mean"])
    shuf_avg = np.mean(all_shuf_mean, axis=0)
    ax.plot(positions, shuf_avg, color="gray", linestyle=":", linewidth=1.5, label="shuffle null (avg)")

    ax.set_xticks(positions)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("# neurons in subset")
    ax.set_ylabel(r"Spearman $\rho$ (GPT RDM vs HIP RDM)")
    ax.set_title(f"RSA decimation scaling - Jabberwocky\n(hippocampus, pooled n={n_words} words, {len(PATIENTS)} patients)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out_png = os.path.join(FIG_DIR, f"jabberwocky_rsa_scaling{jsr.RESULT_SUFFIX}.png")
    out_pdf = os.path.join(FIG_DIR, f"jabberwocky_rsa_scaling{jsr.RESULT_SUFFIX}.pdf")
    out_svg = os.path.join(FIG_DIR, f"jabberwocky_rsa_scaling{jsr.RESULT_SUFFIX}.svg")
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    fig.savefig(out_svg)
    print(f"\nSaved: {out_png}, {out_pdf}, {out_svg}")


def load_results():
    """Reload the saved per-(embedding, layer) RSA pkls - for replotting without recomputing."""
    out = {}
    for embedding_type, layer in EMB_LAYER_COMBOS:
        with open(os.path.join(OUT_ROOT, f"rsa_{embedding_type}_layer{layer}.pkl"), "rb") as f:
            out[(embedding_type, layer)] = pickle.load(f)
    return out


if __name__ == "__main__":
    import sys
    if "--replot" in sys.argv:
        plot_combined(load_results())
    else:
        main()
