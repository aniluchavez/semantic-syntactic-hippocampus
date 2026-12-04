"""
Tests whether restricting podcast words to content words reproduces the published Fig. 1d right panel
(source data 41593_2026_2436_MOESM2_ESM.xlsx, sheet figure1d-f: 71 neurons, 14.78 vs 13.93 sp/s, 54 up / 17 down,
signed-rank P = 5.8e-5).

Rates: collaborator podcast matrix (HPC_YEXthurYFP_WordFRMatrix_Duration80msDelay.mat) and Jabberwocky matrix
(HPC_YFCthurYFI_JabFRMatrix_Duration80msDelay.mat) for YFD, YFF, YFG, YFI; our rates for YFK, YFX with
[onset+80, offset+80] ms (word_vs_nonword_combined.load_all).
Per neuron two-sided Wilcoxon rank-sum with tie correction, BH-FDR across neurons; two-sided signed-rank across selected neurons' means.

Usage: python3 -u figures/make_fig1d_content_words.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon, mannwhitneyu, false_discovery_control

import word_vs_nonword_combined as Cmb

R = Cmb.R
SRC = "/scratch/aniluchavez/41593_2026_2436_MOESM2_ESM.xlsx"
POD = os.path.join(R, "HPC_YEXthurYFP_WordFRMatrix_Duration80msDelay.mat")
OUT_CSV = os.path.join(R, "Jabberwocky", "WordNonwordDecoding", "fig1d_content_words_{}.csv")
OUT_FIG = os.path.join(R, "6_figures", "fig1d_content_words_{}")
COLLAB = ["yfd", "yff", "yfg", "yfi"]
C_WORD, C_NON = "#56B4E9", "#3A9A47"
FUNC = ["ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ", "INTJ", "NUM"]


def published_dots():
    d = pd.read_excel(SRC, sheet_name="figure1d-f", header=None)
    a, b = pd.to_numeric(d[0], errors="coerce"), pd.to_numeric(d[1], errors="coerce")
    m = a.notna() & b.notna()
    return a[m].values, b[m].values


def load_units(include_ours, data):
    """list of (patient, podcast rates, Jabberwocky rates, Jabberwocky content mask)"""
    P, J = sio.loadmat(POD), sio.loadmat(Cmb.COLLAB_JAB)
    units = []
    for k in COLLAB:
        jon = Cmb.mstruct(J[f"{k}_jab"], "onset")
        pid = next(p for p in Cmb.D.G.PATIENTS if p[2:5].lower() == k)
        units.append((k.upper(), P[f"{k}_rates"], J[f"{k}_jabRates"], Cmb.is_content(Cmb.jab_pos(pid, jon))))
    if include_ours:
        for pid in ["PTYFK_task###", "PTYFX_task###"]:
            units.append((pid[2:5], data[pid]["W"], data[pid]["N"], data[pid]["content"]))
    return units


def table(units, word_mask, nonword):
    rows = []
    for pt, W, N, jc in units:
        Ws, Ns = W[word_mask], (N[jc] if nonword == "content" else N)
        for u in range(W.shape[1]):
            a, b = Ws[:, u][np.isfinite(Ws[:, u])], Ns[:, u][np.isfinite(Ns[:, u])]
            # tie-corrected rank-sum, as MATLAB ranksum (scipy.stats.ranksums has no tie correction: too conservative
            # for low-rate neurons, whose per-word rates are mostly zeros)
            rows.append(dict(patient=pt, unit=u, rate_word=a.mean(), rate_nonword=b.mean(),
                             p=mannwhitneyu(a, b, alternative="two-sided", method="asymptotic", use_continuity=True).pvalue))
    df = pd.DataFrame(rows)
    df["p"] = df["p"].fillna(1.0)
    df["q"] = false_discovery_control(df["p"].values, method="bh")
    return df


def overlap_with_published(df, tw, tn):
    """Assign published dots to units on their (word, non-word) values; report value error and overlap by selection."""
    D = np.abs(tw[:, None] - df.rate_word.values[None, :]) + np.abs(tn[:, None] - df.rate_nonword.values[None, :])
    r, c = linear_sum_assignment(D)
    pub = np.zeros(len(df), bool)
    pub[c] = True
    return pub, np.median(D[r, c]), int(np.sum(D[r, c] < 0.01))


def plot(s, tag):
    p = wilcoxon(s.rate_word, s.rate_nonword).pvalue
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, b = plt.subplots(figsize=(3.4, 3.4))
    for _, r in s.iterrows():
        b.plot([0, 1], [r.rate_word, r.rate_nonword], color="k", lw=0.7, alpha=0.6, zorder=1)
    b.scatter(np.zeros(len(s)), s.rate_word, s=40, color=C_WORD, alpha=0.6, zorder=2)
    b.scatter(np.ones(len(s)), s.rate_nonword, s=40, color=C_NON, alpha=0.6, zorder=2)
    b.plot([0, 1], [s.rate_word.mean(), s.rate_nonword.mean()], color="red", lw=2, zorder=3)
    b.set_xticks([0, 1]); b.set_xticklabels(["words", "non-words"]); b.set_xlim(-0.25, 1.25)
    b.set_ylabel("firing rate (sp/s)"); b.set_ylim(bottom=0)
    b.set_title("***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else "n.s.", fontsize=16)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{OUT_FIG.format(tag)}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    F = pd.read_csv(os.path.join(R, "features_noprunc.csv"))
    masks = {"POS content (N/V/ADJ/ADV/PROPN)": F.pos.isin(["NOUN", "VERB", "ADJ", "ADV", "PROPN"]).values,
             "POS content, no PROPN": F.pos.isin(["NOUN", "VERB", "ADJ", "ADV"]).values,
             "not function POS": (~F.pos.isin(FUNC)).values,
             "is_content column": F.is_content.astype(bool).values,
             "all words": np.ones(len(F), bool)}
    tw, tn = published_dots()
    print(f"published: n={len(tw)}, words {tw.mean():.2f}, non-words {tn.mean():.2f}, up {np.sum(tw > tn)}, "
          f"down {np.sum(tw < tn)}, signed-rank P = {wilcoxon(tw, tn).pvalue:.2g}\n")
    data = Cmb.load_all()
    collab = load_units(False, data)
    res = []
    for mn, m in masks.items():
        for nw in ("all", "content"):
            df = table(collab, m, nw)
            pub, err, exact = overlap_with_published(df, tw, tn)
            for sel, s in (("FDR", df.q < .05), ("p<.05", df.p < .05)):
                x = df[s]
                res.append(dict(word_set=mn, n_words=int(m.sum()), jab_rows=nw, sel=sel, n=len(x), words=x.rate_word.mean(),
                                non=x.rate_nonword.mean(), up=int((x.rate_word > x.rate_nonword).sum()),
                                down=int((x.rate_word < x.rate_nonword).sum()), P=wilcoxon(x.rate_word, x.rate_nonword).pvalue,
                                in_71=int((s & pub).sum()), dot_err=err, dots_exact=exact))
    print(pd.DataFrame(res).to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    m = masks["POS content (N/V/ADJ/ADV/PROPN)"]
    for tag, units in (("collab4", collab), ("plus_ours", load_units(True, data))):
        df = table(units, m, "all")
        df.to_csv(OUT_CSV.format(tag), index=False)
        s = df[df.q < .05]
        print(f"\nfigure {tag}: {len(s)}/{len(df)} FDR-significant; words {s.rate_word.mean():.2f}, non-words {s.rate_nonword.mean():.2f}; "
              f"up {(s.rate_word > s.rate_nonword).sum()}, down {(s.rate_word < s.rate_nonword).sum()}; "
              f"signed-rank P = {wilcoxon(s.rate_word, s.rate_nonword).pvalue:.2g}")
        print("  by patient (sig, higher for words):",
              {k: (len(g), int((g.rate_word > g.rate_nonword).sum())) for k, g in s.groupby("patient")})
        print(f"  all {len(df)} neurons: words {df.rate_word.mean():.2f}, non-words {df.rate_nonword.mean():.2f}, "
              f"signed-rank P = {wilcoxon(df.rate_word, df.rate_nonword).pvalue:.2g}")
        plot(s, tag)
        print("  saved", OUT_FIG.format(tag) + ".png")


if __name__ == "__main__":
    main()
