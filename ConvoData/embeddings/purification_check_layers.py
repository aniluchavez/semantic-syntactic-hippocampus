"""
Purification check (Caucheteux et al. 2021, Fig. 3) at any GPT-2-large layer, with the exact decoder of
batch04_figure3_test_s1_fullX_and_Xbar_layer36.py (10 contiguous folds, ridge with GCV lambda, R^2 /
adjusted balanced accuracy, semantic features on content words only). Decodes syntactic (POS, tree depth)
and semantic (Zipf frequency, FastText vector) features from X (full), Xbar (syntax) and X - Xbar
(semantics). Layers 0/36 read npy_csv/ (as the original), other layers npy_csv_layers/.

Output: PurificationCheck/purification_layers.csv

Usage: python3 -u embeddings/purification_check_layers.py --layers 0 24 36
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
sys.path.insert(0, os.path.join(ROOT, "get_semantic_syntactic_embeddings"))
import batch04_figure3_test_s1_fullX_and_Xbar_layer36 as B

OUT = os.path.join(ROOT, "PurificationCheck")


def load(L):
    if L in (0, 36):
        f = "_layer0" if L == 0 else ""
        syn = pd.read_csv(os.path.join(B.CSV_DIR, f"word_syntax{f}.csv")).values.astype(np.float64)
        sem = pd.read_csv(os.path.join(B.CSV_DIR, f"word_semantic{f}.csv")).values.astype(np.float64)
    else:
        syn = np.load(os.path.join(ROOT, "npy_csv_layers", f"word_syntax_layer{L}.npy")).astype(np.float64)
        sem = np.load(os.path.join(ROOT, "npy_csv_layers", f"word_semantic_layer{L}.npy")).astype(np.float64)
    return {"X": syn + sem, "Xbar": syn, "X-Xbar": sem}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 24, 36])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    F = pd.read_csv(B.FEAT_FILE)
    content = F["is_content"].astype(bool).values
    wv = pd.read_csv(B.VEC_FILE).values[:, 1:].astype(np.float64)
    feats = [("POS", "clf", np.ones(len(F), bool), F["pos"].astype(str).values),
             ("Tree depth", "reg", np.ones(len(F), bool), F["tree_depth"].astype(float).values),
             ("Word freq", "reg", content, F["zipf_freq"].astype(float).values),
             ("Word vector", "reg", content, wv)]
    rows = []
    for L in args.layers:
        E = load(L)
        fin = np.all([np.isfinite(e).all(1) for e in E.values()], 0)
        for name, tt, mask, Y in feats:
            Y = np.asarray(Y)
            keep = mask & fin
            keep &= (np.isfinite(Y) if Y.ndim == 1 else np.isfinite(Y).all(1)) if tt == "reg" else (Y != "nan")
            sc = {k: B.decode(e[keep], Y[keep], tt, B.LAMBDAS, B.K) for k, e in E.items()}
            r = {"layer": L, "feature": name, "n": int(keep.sum())}
            for k, s in sc.items():
                r[f"{k}_mean"], r[f"{k}_sem"] = s.mean(), s.std(ddof=1) / np.sqrt(B.K)
            r["p_Xbar_vs_X"] = wilcoxon(sc["Xbar"], sc["X"]).pvalue
            r["p_sem_vs_X"] = wilcoxon(sc["X-Xbar"], sc["X"]).pvalue
            rows.append(r)
            print(f"L{L:2d} {name:<11} X {r['X_mean']:.3f}  Xbar {r['Xbar_mean']:.3f}  X-Xbar {r['X-Xbar_mean']:.3f}  "
                  f"(n={r['n']})", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "purification_layers.csv"), index=False)


if __name__ == "__main__":
    main()
