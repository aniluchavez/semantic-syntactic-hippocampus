"""
Real word (podcast) vs non-word (Jabberwocky) decoding from hippocampal population activity, per patient
(Franch et al. Extended Data Fig. 2c procedure): linear-kernel SVM (C = 1) on z-scored firing rates of all
hippocampal neurons; classes balanced by random subsampling of the larger class, repeated 100 times;
10-fold stratified CV within each repetition (1,000 test splits); a decoder trained on shuffled labels in
every repetition gives the null. Training accuracy is stored to check for overfitting.

Only patients whose podcast and Jabberwocky were recorded in the SAME session (same spike sort, so the same
neurons) are used: PTYFD, PTYFF, PTYFG, PTYFI, PTYFK, PTYFX. (PTYFC and PTYFP heard Jabberwocky in a separate
Jabberwocky-only recording.) Firing rate per word = spike count in [onset+80, offset+120] ms / window length.
Jabberwocky function words (closed-class POS, which keep their real-word form) are excluded.
  --real all      podcast class = all podcast words (as in the original methods)
  --real content  podcast class = content words only (NOUN/VERB/ADJ/ADV/PROPN), matched to the
                  non-word class's word types (control for function vs content differences)

Usage: python3 -u word_nonword/decode_word_vs_nonword.py [--real all|content] [--n_iter 100]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd
import h5py
from scipy.stats import wilcoxon
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
sys.path.insert(0, os.path.join(ROOT, "ConvoData"))
import generate_jabberwocky_windows as G          # spike loader, hippocampal channel ranges, YFX clock offset

JAB = os.path.join(ROOT, "Jabberwocky")
OUT = os.path.join(ROOT, "Jabberwocky", "WordNonwordDecoding")
PATIENTS = ["PTYFD_task###", "PTYFF_task###", "PTYFG_task###", "PTYFI_task###", "PTYFK_task###", "PTYFX_task###"]
FUNCTION_POS = {"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ", "INTJ", "NUM"}
CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}
START, END = 80.0, 120.0


def rates(spikes, units, on, off):
    sub = spikes[:, units]
    sub = sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub)
    cum = np.vstack([np.zeros((1, len(units))), np.cumsum(sub, 0)])
    s, e = np.round(on + START), np.round(off + END) + 1
    ok = np.isfinite(s) & np.isfinite(e) & (e > s) & (s >= 0) & (e < cum.shape[0])
    R = np.full((len(on), len(units)), np.nan)
    R[ok] = (cum[e[ok].astype(int)] - cum[s[ok].astype(int)]) / ((e[ok] - s[ok])[:, None] / 1000)
    return R


def podcast_times(pid):
    off = G.CLOCK_OFFSET_MS.get(pid, 0.0)
    if pid == "PTYFX_task###":
        x = pd.read_excel(os.path.join(ROOT, "PTYFX_EMU-0072_podcast.xlsx"))
        return pd.to_numeric(x.onset, errors="coerce").values + off, pd.to_numeric(x.offset, errors="coerce").values + off
    W = h5py.File(os.path.join(ROOT, "podcast_data_for_anilu", "podcast_word_duration", "wordstructs.mat"), "r")
    g = f"{pid[2:5].lower()}_word"
    col = lambda f: np.array([float(np.array(W[r]).ravel()[0]) if np.array(W[r]).size else np.nan for r in W[g][f][0]])
    return col("onset"), col("offset")


def one_iteration(Xr, Xn, seed):
    rng = np.random.default_rng(seed)
    n = min(len(Xr), len(Xn))
    X = np.vstack([Xr[rng.choice(len(Xr), n, replace=False)], Xn[rng.choice(len(Xn), n, replace=False)]])
    y = np.r_[np.ones(n), np.zeros(n)]
    ys = rng.permutation(y)
    out = []
    for labels in (y, ys):
        te_acc, tr_acc = [], []
        for tr, te in StratifiedKFold(10, shuffle=True, random_state=int(rng.integers(1e9))).split(X, labels):
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1
            clf = SVC(kernel="linear", C=1.0).fit((X[tr] - mu) / sd, labels[tr])
            te_acc.append(clf.score((X[te] - mu) / sd, labels[te]))
            tr_acc.append(clf.score((X[tr] - mu) / sd, labels[tr]))
        out.append((np.mean(te_acc), np.mean(tr_acc)))
    return out[0][0], out[0][1], out[1][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", choices=["all", "content"], default="all")
    ap.add_argument("--n_iter", type=int, default=100)
    ap.add_argument("--drift_baseline", action="store_true",
                    help="decode early vs late PODCAST blocks (both real words), with the late block as long as the "
                         "Jabberwocky block and separated from the early block by the same gap as podcast->Jabberwocky")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    feats = pd.read_csv(os.path.join(ROOT, "features_noprunc.csv"))          # podcast POS, positional (7,346 rows)
    res = {}
    for pid in PATIENTS:
        cfg = G.PATIENTS[pid]
        S, qual, chan = G.load_mat_data(os.path.join(JAB, cfg["mat"]))
        units = G.get_cells_by_region(chan, qual, {"hippocampus": cfg["hippocampus"]})["hippocampus"]
        # real words: podcast
        pon, poff = podcast_times(pid)
        Rr = rates(S, units, pon, poff)
        keep_r = np.isfinite(Rr).all(1)
        if args.real == "content":
            keep_r &= feats["pos"].isin(CONTENT_POS).values[:len(keep_r)]
        # non-words: Jabberwocky, excluding function words
        df = G.load_jabberwocky_timing(os.path.join(JAB, cfg["xlsx"]))
        jon = df["onset"].values.astype(float) + G.CLOCK_OFFSET_MS.get(pid, 0.0)
        joff = pd.to_numeric(df["offset"], errors="coerce").values + G.CLOCK_OFFSET_MS.get(pid, 0.0)
        meta = pd.read_csv(os.path.join(JAB, "SemSynEmbeds", pid, "npy_csv", "word_meta.csv")).drop_duplicates("src_word_row")
        pos = np.array([None] * len(df), dtype=object)
        pos[meta["src_word_row"].values] = meta["pos"].values
        Rn = rates(S, units, jon, joff)
        keep_n = np.isfinite(Rn).all(1) & np.array([p is not None and p not in FUNCTION_POS for p in pos])
        Xr, Xn = Rr[keep_r], Rn[keep_n]
        timing = {}
        if args.drift_baseline:
            j_len = np.nanmax(joff) - np.nanmin(jon)                     # Jabberwocky block length
            gap = np.nanmin(jon) - np.nanmax(poff)                       # podcast end -> Jabberwocky start
            late0 = np.nanmax(poff) - j_len
            in_late = keep_r & (pon >= late0)
            in_early = keep_r & (poff <= late0 - max(gap, 0))
            Xr, Xn = Rr[in_early], Rr[in_late]
            timing = {"jabber_len_s": j_len / 1000, "gap_s": gap / 1000, "late_start_s": late0 / 1000}
            print(f"  drift baseline: early block {np.nanmin(pon[in_early])/1000:.0f}-{np.nanmax(poff[in_early])/1000:.0f}s "
                  f"vs late block {late0/1000:.0f}-{np.nanmax(poff)/1000:.0f}s (gap {gap/1000:.0f}s)", flush=True)
        it = Parallel(n_jobs=16)(delayed(one_iteration)(Xr, Xn, 1000 * i + 7) for i in range(args.n_iter))
        te, tr, sh = map(np.array, zip(*it))
        p_perm = (1 + np.sum(sh >= te.mean())) / (1 + len(sh))
        res[pid] = {"n_neurons": len(units), "n_real": len(Xr), "n_nonword": len(Xn), "test_acc": te, "train_acc": tr,
                    "shuffled_acc": sh, "p_vs_shuffled": p_perm, **timing}
        print(f"{pid}: {len(units)} neurons | real {len(Xr)}, non-words {len(Xn)} | test {100*te.mean():.1f}% "
              f"(train {100*tr.mean():.1f}%) vs shuffled {100*sh.mean():.1f}% | p = {p_perm:.3g}", flush=True)
    te = np.array([r["test_acc"].mean() for r in res.values()]); sh = np.array([r["shuffled_acc"].mean() for r in res.values()])
    w = wilcoxon(te, sh, alternative="greater")
    print(f"ALL ({len(res)} patients): test {100*te.mean():.1f} ± {100*te.std(ddof=1)/np.sqrt(len(te)):.1f}% vs shuffled "
          f"{100*sh.mean():.1f}% (mean ± s.e.m. across patients); Wilcoxon signed-rank p = {w.pvalue:.3g}")
    res["_summary"] = {"drift_baseline": args.drift_baseline, "real_class": args.real, "test_mean_by_patient": te, "shuffled_mean_by_patient": sh, "wilcoxon_p": w.pvalue}
    pickle.dump(res, open(os.path.join(OUT, ("drift_baseline_podcast_early_vs_late.pkl" if args.drift_baseline else f"word_vs_nonword_real{args.real}.pkl")), "wb"))


if __name__ == "__main__":
    main()
