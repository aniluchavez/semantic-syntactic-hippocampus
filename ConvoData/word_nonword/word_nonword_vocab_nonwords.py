"""
Words vs non-words with non-words = Jabberwocky content-POS rows whose token is not in the podcast vocabulary (no Zipf filter).
6 patients, 208 neurons. Stage "rates": duration matching (20 seeds) and quasi-Poisson GLM, as word_nonword_matched_test.py.
Stage "decode": duration-matched pseudopopulation SVM, as decode_word_nonword_duration_matched.py, at each comparison's own n and at a shared n.
No word text is printed.
Usage: python3 -u word_nonword/word_nonword_vocab_nonwords.py rates | decode [--n_iter 50] [--n_jobs 24]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import re
import sys
import copy
import pickle
import argparse
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
import word_vs_nonword_duration_control as DC
import reproduce_fig1d_franch as RF
from word_nonword_matched_test import line, PTS
from decode_word_vs_nonword_franch import KEEP
from decode_word_nonword_duration_matched import one, match, trim, CONTENT
from word_vs_nonword_drift_null import times

norm = lambda s: re.sub(r"[^a-z']", "", str(s).lower())


def setup():
    F = pd.read_csv(os.path.join(DC.R, "features_noprunc.csv"))
    content = F.pos.isin(CONTENT).values
    crit, _ = RF.critical_mask()
    data = DC.load()
    X = pd.read_excel(os.path.join(DC.R, "Jabberwocky", "PTYFF_task###_jabberwocky.xlsx"))
    X["onset"] = pd.to_numeric(X.onset, errors="coerce")
    X = X.dropna(subset=["onset"]).sort_values("onset")
    vocab = {norm(w) for w in F.Word}
    inv = np.array([norm(t) in vocab for t in X.text])
    assert len(inv) == 1890
    return F, content, crit, data, inv


def rates():
    F, content, crit, data, inv = setup()
    nw = {p: {**data[p], "jc": data[p]["jc"] & ~(inv if len(data[p]["N"]) == 1890 else inv[KEEP])} for p in PTS}
    print("non-word rows:", {p: int(nw[p]["jc"].sum()) for p in PTS}, flush=True)
    ctrl = copy.copy(data)
    for pt in PTS:
        ctrl[pt] = dict(data[pt]); ctrl[pt]["jc"] = ~data[pt]["jc"]
    sets = (("all words vs non-words      ", nw, np.ones(len(F), bool)), ("content words vs non-words  ", nw, content),
            ("clusters 1-9 vs non-words   ", nw, crit), ("function vs function CONTROL", ctrl, ~content))
    print("=== duration matched, equal n, 20 seeds, median ===")
    for name, d, m in sets:
        line(name, d, m, "content")
    print("\n=== quasi-Poisson GLM, count ~ log(dur) + word ===")
    for name, d, m in sets:
        g = DC.run_glm(d, PTS, m, "content").dropna(subset=["rate_word", "rate_nonword"])
        if name.startswith("content"):
            g.to_csv(os.path.join(DC.OUT, "glm_content_vs_vocab_nonwords_6patients.csv"), index=False)
            DC.plot(g[g.q < .05], os.path.join(DC.R, "6_figures", "fig1d_glm_content_vocab_nonwords_6patients_FDR"))
        s = g[g.q < .05]
        print(f"{name}: sig {len(s)}, words/non {int((s.beta > 0).sum())}/{int((s.beta < 0).sum())}, adj sel {s.rate_word.mean():.2f} vs {s.rate_nonword.mean():.2f}, "
              f"P {wilcoxon(s.rate_word, s.rate_nonword).pvalue:.3g} | ALL adj {g.rate_word.mean():.2f} vs {g.rate_nonword.mean():.2f}, "
              f"P {wilcoxon(g.rate_word, g.rate_nonword).pvalue:.3g}, words higher {int((g.beta > 0).sum())}/{len(g)}", flush=True)
        if name.startswith("content"):
            for pt in PTS:
                o = g[g.patient == pt]
                print(f"    {pt}: {o.rate_word.mean():.2f} vs {o.rate_nonword.mean():.2f}, higher {int((o.beta > 0).sum())}/{len(o)}, P {wilcoxon(o.rate_word, o.rate_nonword).pvalue:.3g}", flush=True)


def decode(n_iter, n_jobs):
    F, content, crit, data, inv = setup()
    W = np.hstack([data[p]["W"] for p in PTS])
    N = np.hstack([trim(data[p]["N"]) for p in PTS])
    dW = np.nanmedian(np.column_stack([data[p]["dW"] for p in PTS]), 1)
    dN = np.nanmedian(np.column_stack([trim(data[p]["dN"]) for p in PTS]), 1)
    jc_all = np.all([trim(data[p]["jc"]) for p in PTS], 0)
    jc_any = np.any([trim(data[p]["jc"]) for p in PTS], 0)
    fin = np.isfinite(W).all(1) & np.isfinite(dW) & (dW > 0)
    finN = np.isfinite(N).all(1) & np.isfinite(dN) & (dN > 0)
    early, late = content & fin, content & fin
    for p in PTS:
        pon, poff, jon, joff = times(p)
        j_len, gap = np.nanmax(joff) - np.nanmin(jon), np.nanmin(jon) - np.nanmax(poff)
        late0 = np.nanmax(poff) - j_len
        early, late = early & (poff <= late0 - max(gap, 0)), late & (pon >= late0)
    nonw = np.where(jc_all & ~inv[KEEP] & finN)[0]
    w = lambda m: np.where(m & fin)[0]
    C = {"all words vs non-words": (W, N, dW, dN, w(np.ones(len(W), bool)), nonw),
         "content words vs non-words": (W, N, dW, dN, w(content), nonw),
         "clusters 1-9 vs non-words": (W, N, dW, dN, w(crit), nonw),
         "function vs function CONTROL": (W, N, dW, dN, w(~content), np.where(~jc_any & finN)[0]),
         "early vs late content BASELINE": (W, W, dW, dW, np.where(early)[0], np.where(late)[0])}
    ns = {k: len(match(v[2], v[3], v[4], v[5], np.random.default_rng(0))[0]) for k, v in C.items()}
    common = int(min(ns.values())) - 15
    print("non-word rows:", len(nonw), "| matched n/class:", ns, "| shared n:", common, flush=True)
    res = {}
    for tag, n in (("shared n", common), ("own n", None)):
        print(f"\n{tag}", flush=True)
        for k, v in C.items():
            r = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(*v, 1000 * i + 7, n) for i in range(n_iter)))
            res[f"{tag}|{k}"] = r
            print(f"  {k:32s} n/class {np.median(r[:, 2]):.0f}, dur {r[:, 3].mean():.0f}/{r[:, 4].mean():.0f} ms | median {np.median(r[:, 0]):.1f} [{r[:, 0].min():.1f}-{r[:, 0].max():.1f}] | shuffled {np.median(r[:, 1]):.1f} [{r[:, 1].min():.1f}-{r[:, 1].max():.1f}]", flush=True)
        pickle.dump(res, open(os.path.join(DC.OUT, "decode_vocab_nonwords_duration_matched.pkl"), "wb"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["rates", "decode"])
    ap.add_argument("--n_iter", type=int, default=50)
    ap.add_argument("--n_jobs", type=int, default=24)
    a = ap.parse_args()
    rates() if a.stage == "rates" else decode(a.n_iter, a.n_jobs)
