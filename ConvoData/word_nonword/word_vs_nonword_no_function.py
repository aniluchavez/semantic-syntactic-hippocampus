"""
Words vs non-words with NO function words on either side, Fig. 1d recipe and ED Fig. 2c-style decoder otherwise.

  podcast words   : clusters 1-9 AND content POS (NOUN, VERB, ADJ, ADV). No function words, no proper nouns.
  jab_content     : Jabberwocky rows with content POS (function words removed; some tokens are still real English words).
  jab_nonword     : jab_content minus real English tokens (in the podcast vocabulary or wordfreq Zipf >= 2), so actual non-words.
Rank-sum (tie-corrected) per neuron, BH-FDR; signed-rank across selected neurons; linear SVM decoding with balanced classes,
10-fold CV, per-fold standardization. Early vs late podcast (same word filter) is the drift baseline.
No word text is printed.

Usage: python3 -u word_nonword/word_vs_nonword_no_function.py [--n_iter 30] [--n_jobs 8]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import re
import argparse
import pickle
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from joblib import Parallel, delayed
from wordfreq import zipf_frequency

import reproduce_fig1d_franch as RF
from word_vs_nonword_drift_null import times
from decode_word_vs_nonword_franch import iteration, KEEP

norm = lambda s: re.sub(r"[^a-z']", "", str(s).lower())
C4, C6 = RF.C4, RF.C4 + ["YFK", "YFX"]


def line(lab, x):
    print(f"  {lab:26s} n={len(x):3d}  {x.rate_word.mean():6.2f} vs {x.rate_nonword.mean():6.2f}  higher words/non-words "
          f"{int((x.rate_word > x.rate_nonword).sum()):3d}/{int((x.rate_word < x.rate_nonword).sum()):3d}  signed-rank P {wilcoxon(x.rate_word, x.rate_nonword).pvalue:.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_iter", type=int, default=30)
    ap.add_argument("--n_jobs", type=int, default=8)
    args = ap.parse_args()
    F = pd.read_csv(os.path.join(RF.R, "features_noprunc.csv"))
    crit, cl = RF.critical_mask()
    content = F.pos.isin(["NOUN", "VERB", "ADJ", "ADV"]).values
    func = F.pos.isin(RF.M.FUNC).values
    words = crit & content
    print(f"podcast: clusters 1-9 = {int(crit.sum())} words, of which function POS {int((crit & func).sum())}, proper nouns {int((crit & (F.pos == 'PROPN').values).sum())}, "
          f"other POS {int((crit & ~content & ~func & (F.pos != 'PROPN').values).sum())}; kept {int(words.sum())}")
    data = RF.DC.load()
    x = pd.read_excel(os.path.join(RF.Cmb_path if hasattr(RF, "Cmb_path") else RF.R, "Jabberwocky", "PTYFF_task###_jabberwocky.xlsx"))
    x["onset"] = pd.to_numeric(x.onset, errors="coerce")
    x = x.dropna(subset=["onset"]).sort_values("onset")
    txt = [norm(t) for t in x[[c for c in x.columns if c in ("text", "words")][0]]]
    vocab = {norm(w) for w in F.Word}
    real = np.array([(t in vocab) or zipf_frequency(t, "en") >= 2.0 for t in txt])
    print(f"Jabberwocky (YFF rows): {len(txt)} rows, content POS {int(data['YFF']['jc'].sum())}, of those real English {int((data['YFF']['jc'] & real).sum())}, actual non-words {int((data['YFF']['jc'] & ~real).sum())}; "
          f"function-POS rows {int((~data['YFF']['jc']).sum())}")
    dW, dN = data["YFF"]["dW"], data["YFF"]["dN"]
    print(f"median duration ms: podcast kept {np.nanmedian(dW[words]):.0f}; Jabberwocky content {np.nanmedian(dN[data['YFF']['jc']]):.0f}; actual non-words {np.nanmedian(dN[data['YFF']['jc'] & ~real]):.0f}\n")

    def jmask(d, strict):
        r = real if len(d["N"]) == 1890 else real[KEEP]
        return d["jc"] & ~r if strict else d["jc"]

    out = {}
    for name, strict in (("jab_content", False), ("jab_nonword", True)):
        print(f"RATES, Jabberwocky = {name}")
        for pn, pts in (("4 patients", C4), ("6 patients", C6)):
            df = RF.table(data, pts, words, jab_rows=lambda d: jmask(d, strict))
            df.to_csv(os.path.join(RF.OUT, f"no_function_{name}_{pn[0]}patients.csv"), index=False)
            line(f"{pn}, all neurons", df)
            line(f"{pn}, uncorrected", df[df.p < .05])
            line(f"{pn}, FDR", df[df.q < .05])
            print("    by patient FDR (higher words/total):", {k: f"{int((g.rate_word > g.rate_nonword).sum())}/{len(g)}" for k, g in df[df.q < .05].groupby("patient")})
            RF.DC.plot(df[df.q < .05], os.path.join(RF.FIG, f"fig1d_no_function_{name}_{pn[0]}patients_FDR"))
            RF.DC.plot(df[df.p < .05], os.path.join(RF.FIG, f"fig1d_no_function_{name}_{pn[0]}patients_uncorrected"))
    print(f"\nDECODING, {args.n_iter} iterations")
    for pn, pts in (("4 patients", C4), ("6 patients", C6)):
        W = np.hstack([data[p]["W"] for p in pts])
        N = np.hstack([data[p]["N"] if len(data[p]["N"]) == 1878 else data[p]["N"][KEEP] for p in pts])
        jc_all = np.all([data[p]["jc"] if len(data[p]["jc"]) == 1878 else data[p]["jc"][KEEP] for p in pts], axis=0)
        fin, finN = np.isfinite(W).all(1), np.isfinite(N).all(1)
        early, late = words & fin, words & fin
        for p in pts:
            pon, poff, jon, joff = times(p)
            j_len, gap = np.nanmax(joff) - np.nanmin(jon), np.nanmin(jon) - np.nanmax(poff)
            late0 = np.nanmax(poff) - j_len
            early, late = early & (poff <= late0 - max(gap, 0)), late & (pon >= late0)
        conds = (("words vs jab_content", W[words & fin], N[finN & jc_all]),
                 ("words vs jab_nonword", W[words & fin], N[finN & jc_all & ~real[KEEP]]),
                 ("early vs late podcast", W[early], W[late]))
        for c, A, B in conds:
            r = np.array(Parallel(n_jobs=args.n_jobs)(delayed(iteration)(A, B, 1000 * i + 7) for i in range(args.n_iter)))
            out[f"{pn}_{c}"] = r
            print(f"  {pn}, {c:22s}: {W.shape[1]} neurons, {min(len(A), len(B))}/class | median {np.median(r[:, 0]):.1f} [{r[:, 0].min():.1f}-{r[:, 0].max():.1f}] | shuffled {np.median(r[:, 1]):.1f}", flush=True)
    pickle.dump(out, open(os.path.join(RF.OUT, "no_function_decoding.pkl"), "wb"))


if __name__ == "__main__":
    main()
