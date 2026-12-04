"""
Reproduces Franch et al. (Nat Neurosci 2026) Fig. 1d right panel following their public code,
github.com/mcfranch/PopulationCodeForSemanticsHippocampus, ranksumJab_manyPt_NN.m:

  words     : rows of the podcast rate matrix with semantic cluster clusID 1-9 (from yff_word), after removing NaN rows,
              proper nouns (clusID 12) and words without embeddings (clusID -100). Clusters 10 and 11 are not used.
  non-words : ALL Jabberwocky rows (their comment: "Use all jab words and only critical words from real").
  per neuron: MATLAB ranksum (tie-corrected, continuity-corrected); mafdr BHFDR across neurons.
  across    : signrank on the selected neurons' means.
Their plot adds jitter (0.01 * randn) to the values; the source-data Excel appears to hold the jittered values.

Rates: collaborator matrices for YFD, YFF, YFG, YFI; ours for YFK, YFX ([onset+80, offset+80] ms; YFX corrected timing).
Usage: python3 -u word_nonword/reproduce_fig1d_franch.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu, wilcoxon, false_discovery_control

import word_vs_nonword_duration_control as DC

M, Cmb = DC.M, DC.M.Cmb
R = M.R
OUT = os.path.join(R, "Jabberwocky", "WordNonwordDecoding")
FIG = os.path.join(R, "6_figures")
C4 = ["YFD", "YFF", "YFG", "YFI"]


def critical_mask():
    C = sio.loadmat(M.POD)
    cl = Cmb.mstruct(C["yff_word"], "clusID")
    keep = ~np.isnan(C["yff_rates"][:, 0])
    return keep & np.isin(cl, np.arange(1, 10)), cl


def table(data, pts, mask, jab_rows=None):
    rows = []
    for pt in pts:
        d = data[pt]
        W, N = d["W"][mask], d["N"] if jab_rows is None else d["N"][jab_rows(d)]
        for u in range(W.shape[1]):
            a, b = W[:, u][np.isfinite(W[:, u])], N[:, u][np.isfinite(N[:, u])]
            rows.append(dict(patient=pt, unit=u, rate_word=a.mean(), rate_nonword=b.mean(),
                             p=mannwhitneyu(a, b, alternative="two-sided", method="asymptotic", use_continuity=True).pvalue))
    df = pd.DataFrame(rows)
    df["p"] = df["p"].fillna(1.0)
    df["q"] = false_discovery_control(df["p"].values, method="bh")
    return df


def line(lab, x):
    print(f"{lab:48s} n={len(x):3d}  words {x.rate_word.mean():.3f}  non-words {x.rate_nonword.mean():.3f}  "
          f"higher for words/non-words {int((x.rate_word > x.rate_nonword).sum())}/{int((x.rate_word < x.rate_nonword).sum())}  "
          f"signed-rank P {wilcoxon(x.rate_word, x.rate_nonword).pvalue:.3g}")


def main():
    tw, tn = M.published_dots()
    mask, cl = critical_mask()
    F = pd.read_csv(os.path.join(R, "features_noprunc.csv"))
    print("cluster composition (share of content POS; median duration ms, YFF):")
    C = sio.loadmat(M.POD)
    dur = Cmb.mstruct(C["yff_word"], "Duration")
    content = F.pos.isin(["NOUN", "VERB", "ADJ", "ADV", "PROPN"]).values
    for name, m in (("clusters 1-9", np.isin(cl, np.arange(1, 10))), ("cluster 10", cl == 10), ("cluster 11", cl == 11), ("cluster 12", cl == 12)):
        print(f"  {name:13s} n={int(m.sum()):5d}  content POS {100 * content[m].mean():.0f}%  median dur {np.nanmedian(dur[m]):.0f}")
    data = DC.load()
    print(f"  Jabberwocky all rows, YFF: n={len(data['YFF']['dN'])}, median dur {np.nanmedian(data['YFF']['dN']):.0f}")
    print(f"critical words: {int(mask.sum())}\n")

    df = table(data, C4, mask)
    df.to_csv(os.path.join(OUT, "fig1d_franch_recipe_4patients.csv"), index=False)
    print(f"{'published source data (Excel, jittered)':48s} n= 71  words {tw.mean():.3f}  non-words {tn.mean():.3f}  "
          f"higher for words/non-words {(tw > tn).sum()}/{(tw < tn).sum()}  signed-rank P {wilcoxon(tw, tn).pvalue:.3g}")
    line("their recipe, uncorrected p < .05", df[df.p < .05])
    line("their recipe, FDR q < .05", df[df.q < .05])

    u = df[df.p < .05]
    D = np.abs(tw[:, None] - u.rate_word.values[None, :]) + np.abs(tn[:, None] - u.rate_nonword.values[None, :])
    r, c = linear_sum_assignment(D)
    ew, en = tw[r] - u.rate_word.values[c], tn[r] - u.rate_nonword.values[c]
    print(f"\nExcel vs uncorrected set, matched one-to-one: word residual SD {ew.std():.4f}, non-word residual SD {en.std():.4f}, "
          f"expected from jitter 0.0100")
    print(f"  largest word residuals {np.round(np.sort(np.abs(ew))[-3:], 3)}, largest non-word residuals {np.round(np.sort(np.abs(en))[-3:], 3)}")
    bad = np.where((np.abs(ew) > .05) | (np.abs(en) > .05))[0]
    for i in bad:
        x = u.iloc[c[i]]
        print(f"  outlier: {x.patient} unit {int(x.unit)}: Excel {tw[r[i]]:.3f}/{tn[r[i]]:.3f}, ours {x.rate_word:.3f}/{x.rate_nonword:.3f}")

    print("\nby patient (higher for words / total), 4 patients:")
    for lab, x in (("uncorrected", df[df.p < .05]), ("FDR", df[df.q < .05])):
        print(f"  {lab}:", {k: f"{int((g.rate_word > g.rate_nonword).sum())}/{len(g)}" for k, g in x.groupby("patient")})
    line("\nall 125 neurons, no selection", df)

    all6 = table(data, C4 + ["YFK", "YFX"], mask)
    all6.to_csv(os.path.join(OUT, "fig1d_franch_recipe_6patients.csv"), index=False)
    print()
    line("6 patients, uncorrected p < .05", all6[all6.p < .05])
    line("6 patients, FDR q < .05", all6[all6.q < .05])
    line("all 208 neurons, no selection", all6)
    print("by patient FDR (higher for words / total):", {k: f"{int((g.rate_word > g.rate_nonword).sum())}/{len(g)}" for k, g in all6[all6.q < .05].groupby("patient")})

    nw = table(data, C4, mask, jab_rows=lambda d: d["jc"])
    print()
    line("4 patients, clusters 1-9 vs Jabberwocky content rows, FDR", nw[nw.q < .05])
    nw6 = table(data, C4 + ["YFK", "YFX"], mask, jab_rows=lambda d: d["jc"])
    line("6 patients, clusters 1-9 vs Jabberwocky content rows, FDR", nw6[nw6.q < .05])

    print("\nduration-matched, clusters 1-9, 20 resamples, FDR (median [range] of P):")
    for pn, pts in (("4 patients", C4), ("6 patients", C4 + ["YFK", "YFX"])):
        for jn in ("all", "content"):
            res = np.array([DC.summ(DC.run_match(data, pts, mask, jn, s)) for s in range(DC.SEEDS)])
            med = np.median(res, 0)
            print(f"  {pn}, Jabberwocky {jn:7s}: sig {med[0]:.0f}, higher for words/non-words {med[1]:.0f}/{med[2]:.0f}, "
                  f"{med[3]:.2f} vs {med[4]:.2f}, P {med[5]:.2g} [{res[:, 5].min():.2g}-{res[:, 5].max():.2g}]")

    for tag, x in (("4patients_uncorrected", df[df.p < .05]), ("4patients_FDR", df[df.q < .05]),
                   ("6patients_uncorrected", all6[all6.p < .05]), ("6patients_FDR", all6[all6.q < .05])):
        DC.plot(x, os.path.join(FIG, f"fig1d_franch_recipe_{tag}"))
    print("\nsaved figures: 6_figures/fig1d_franch_recipe_*")


if __name__ == "__main__":
    main()
