"""
Franch et al. Fig. 1F-style figure: (left) example hippocampal unit PSTH time-locked to word onset, podcast words
vs Jabberwocky non-words (mean ± s.e.m. across words, Gaussian-smoothed 1-ms bins); (right) per-neuron mean
firing rate, words vs non-words, paired lines, red = population mean, two-sided Wilcoxon signed-rank test.

Same patients/neurons/windows/word classes as single_neuron_word_vs_nonword.py (6 same-session patients,
hippocampus, rate window [onset+80, offset+80] ms
(Franch et al.: spikes during the word with an 80-ms delay / word duration x 1000), Jabberwocky function words excluded).

Usage: python3 -u figures/make_word_vs_nonword_figure.py [--pid PTYFD_task### --unit 3]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.stats import ranksums, wilcoxon, false_discovery_control

import decode_word_vs_nonword as D

FIG = os.path.join(D.ROOT, "6_figures")
PRE, POST, SIGMA = 50, 260, 10          # ms
D.START, D.END = 80.0, 80.0              # rate window [onset+80, offset+80] ms
C_WORD, C_NON = "#56B4E9", "#3A9A47"


def psth(S, unit, on):
    x = S[:, unit]
    x = np.asarray(x.toarray() if hasattr(x, "toarray") else x).ravel()
    on = np.round(on[np.isfinite(on)]).astype(int)
    on = on[(on - PRE >= 0) & (on + POST < len(x))]
    M = np.stack([x[o - PRE:o + POST] for o in on]).astype(float) * 1000.0
    return gaussian_filter1d(M, SIGMA, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid"); ap.add_argument("--unit", type=int)
    args = ap.parse_args()
    rows, store = [], {}
    for pid in D.PATIENTS:
        cfg = D.G.PATIENTS[pid]
        S, qual, chan = D.G.load_mat_data(os.path.join(D.JAB, cfg["mat"]))
        units = D.G.get_cells_by_region(chan, qual, {"hippocampus": cfg["hippocampus"]})["hippocampus"]
        pon, poff = D.podcast_times(pid)
        Rr = D.rates(S, units, pon, poff)
        kr = np.isfinite(Rr).all(1)
        df = D.G.load_jabberwocky_timing(os.path.join(D.JAB, cfg["xlsx"]))
        off = D.G.CLOCK_OFFSET_MS.get(pid, 0.0)
        jon = df["onset"].values.astype(float) + off
        joff = pd.to_numeric(df["offset"], errors="coerce").values + off
        meta = pd.read_csv(os.path.join(D.JAB, "SemSynEmbeds", pid, "npy_csv", "word_meta.csv")).drop_duplicates("src_word_row")
        pos = np.array([None] * len(df), dtype=object)
        pos[meta["src_word_row"].values] = meta["pos"].values
        Rn = D.rates(S, units, jon, joff)
        kn = np.isfinite(Rn).all(1) & np.array([p is not None and p not in D.FUNCTION_POS for p in pos])
        store[pid] = (S, units, pon[kr], jon[kn])
        for u in range(len(units)):
            rows.append({"patient": pid, "unit": u, "rate_word": Rr[kr, u].mean(), "rate_nonword": Rn[kn, u].mean(),
                         "p": ranksums(Rr[kr, u], Rn[kn, u]).pvalue})
    df = pd.DataFrame(rows)
    df["p"] = df["p"].fillna(1.0)
    df["q"] = false_discovery_control(df["p"].values, method="bh")
    w = wilcoxon(df.rate_word, df.rate_nonword)
    print(f"N = {len(df)} neurons; mean words {df.rate_word.mean():.2f}, non-words {df.rate_nonword.mean():.2f} sp/s; "
          f"signed-rank p = {w.pvalue:.3g}; {(df.q < .05).sum()} sig (q<.05), "
          f"{((df.q < .05) & (df.rate_word > df.rate_nonword)).sum()} words>non-words")

    # example unit: most significant words > non-words unit (unless specified)
    if args.pid is not None:
        ex = df[(df.patient == args.pid) & (df.unit == args.unit)].iloc[0]
    else:
        ex = df[df.rate_word > df.rate_nonword].sort_values("p").iloc[0]
    S, units, on_w, on_n = store[ex.patient]
    Pw, Pn = psth(S, units[int(ex.unit)], on_w), psth(S, units[int(ex.unit)], on_n)
    print(f"example: {ex.patient} unit {int(ex.unit)} (p = {ex.p:.2g}, q = {ex.q:.2g}; "
          f"{len(Pw)} words, {len(Pn)} non-words)")

    plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"wspace": 0.45})
    t = np.arange(-PRE, POST)
    for P, c, lab in [(Pw, C_WORD, "words"), (Pn, C_NON, "non-words")]:
        m, se = P.mean(0), P.std(0, ddof=1) / np.sqrt(len(P))
        a.fill_between(t, m - se, m + se, color=c, alpha=0.35, lw=0)
        a.plot(t, m, color=c, lw=2)
    a.axvline(0, color="k", ls="--", lw=1.2)
    a.set_xlim(-PRE, POST - 10); a.set_xticks([0, 100, 200])
    a.set_xlabel("time from word onset (ms)"); a.set_ylabel("firing rate (sp/s)")
    a.text(0.55, 0.64, "words", color=C_WORD, transform=a.transAxes, fontsize=14)
    a.text(0.55, 0.53, "non-words", color=C_NON, transform=a.transAxes, fontsize=14)
    a.text(0.98, 0.03, f"{ex.patient.split('_')[0]}, unit {int(ex.unit)}", ha="right", transform=a.transAxes, fontsize=9)

    jit = np.zeros(len(df))
    b.scatter(jit, df.rate_word, s=40, color=C_WORD, alpha=0.6, edgecolor=C_WORD, zorder=2)
    b.scatter(jit + 1, df.rate_nonword, s=40, color=C_NON, alpha=0.6, edgecolor=C_NON, zorder=2)
    b.plot([0, 1], [df.rate_word.mean(), df.rate_nonword.mean()], color="red", lw=2, zorder=3)
    b.set_xticks([0, 1]); b.set_xticklabels(["words", "non-words"]); b.set_xlim(-0.25, 1.25)
    b.set_ylabel("firing rate (sp/s)"); b.set_ylim(bottom=0)
    p = w.pvalue
    stars = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else "n.s."
    b.set_title(stars, fontsize=16)
    out = os.path.join(FIG, "word_vs_nonword_fig1F_delay80")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    df.to_csv(os.path.join(D.OUT, "single_neuron_word_vs_nonword_fig1F_delay80.csv"), index=False)
    print("saved", out + ".png")


if __name__ == "__main__":
    main()
