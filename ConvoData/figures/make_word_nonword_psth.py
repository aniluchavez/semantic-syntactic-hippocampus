"""
Word vs non-word PSTHs for the 6 same-session patients: spikes aligned to word onset (10 ms bins, Gaussian sigma 10 ms).
Words = podcast semantic clusters 1-9 and non-words = all Jabberwocky rows (Franch et al. recipe, reproduce_fig1d_franch.py).
Per unit, two rank-sum tests with BH FDR across units:
  level:    rate in [-50, 300] ms, words vs non-words
  response: rate in [80, 300] minus rate in [-100, 0] ms, per word, words vs non-words
Examples: level q < .05, both rates >= min_rate, ranked by the response difference.
Uses onset/offset times only.

Output: 6_figures/word_nonword_psth/ (stats CSV, panel_* for the top units in each direction, contact sheet)
Usage: python3 -u figures/make_word_nonword_psth.py [--n_examples 6] [--min_rate 2]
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
from scipy.stats import mannwhitneyu, false_discovery_control

import decode_word_vs_nonword as D
import reproduce_fig1d_franch as RF
import make_podcast_psth_v2 as P

OUT = os.path.join(D.ROOT, "6_figures", "word_nonword_psth")
COLOR = {"words": RF.M.C_WORD, "non-words": RF.M.C_NON}
ORDER = [p.upper() for p in P.B.PATIENTS]          # podcast patient order gives the Pt number (YFC = Pt9)


def panel(rels, name, label, xlim=(-50, 300), narrow=False):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, a = plt.subplots(figsize=(2.2, 2.6) if narrow else (2.6, 2.6))
    w = (P.CENTERS >= xlim[0]) & (P.CENTERS <= xlim[1])
    lo, hi = np.inf, -np.inf
    for c in ("words", "non-words"):
        m, se = P.psth(rels[c])
        a.fill_between(P.CENTERS[w], (m - se)[w], (m + se)[w], color=COLOR[c], alpha=0.3, linewidth=0)
        a.plot(P.CENTERS[w], m[w], color=COLOR[c], linewidth=2)
        lo, hi = min(lo, (m - se)[w].min()), max(hi, (m + se)[w].max())
    a.set_ylim(lo - (0.02 if narrow else 0.18) * (hi - lo), hi + 0.05 * (hi - lo))
    a.yaxis.set_major_locator(plt.MaxNLocator(nbins=2, integer=True, min_n_ticks=3))
    a.axvline(0, color="k", linewidth=1.5, dashes=(3, 2))
    a.set_xlim(*xlim)
    a.set_xticks([0, 100, 200, 300])
    a.set_xlabel("time from word onset (ms)", fontsize=10)
    a.set_ylabel("firing rate (sp/s)", fontsize=10)
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(labelsize=10)
    a.text(0.98, 1.09, "words", color=COLOR["words"], transform=a.transAxes, ha="right", va="bottom", fontsize=10)
    a.text(0.98, 1.01, "non-words", color=COLOR["non-words"], transform=a.transAxes, ha="right", va="bottom", fontsize=10)
    if narrow:                                                  # no room inside the tight y-range: label goes above the axis
        a.text(0.0, 1.01, label, transform=a.transAxes, ha="left", va="bottom", fontsize=9)
    else:
        a.text(0.98, 0.03, label, transform=a.transAxes, ha="right", va="bottom", fontsize=9)
    P.save(fig, name, OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_examples", type=int, default=6)
    ap.add_argument("--min_rate", type=float, default=2.0)
    ap.add_argument("--unit", default=None, help="PATIENT_ID:unit, redraw this unit only as a narrow, tight-y panel")
    args = ap.parse_args()
    P.SIGMA = 10
    os.makedirs(OUT, exist_ok=True)
    mask, _ = RF.critical_mask()
    rows, keep = [], {}
    only = args.unit.split(":") if args.unit else None
    for pid in D.PATIENTS:
        if only and pid != only[0]:
            continue
        cfg = D.G.PATIENTS[pid]
        S, qual, chan = D.G.load_mat_data(os.path.join(D.JAB, cfg["mat"]))
        units = D.G.get_cells_by_region(chan, qual, {"hippocampus": cfg["hippocampus"]})["hippocampus"]
        pon, _ = D.podcast_times(pid)
        jon = D.G.load_jabberwocky_timing(os.path.join(D.JAB, cfg["xlsx"]))["onset"].values.astype(float) + D.G.CLOCK_OFFSET_MS.get(pid, 0.0)
        T = S.shape[0]
        ons = {"words": pon[mask], "non-words": jon}
        ons = {c: x[np.isfinite(x) & (x - P.PRE >= 0) & (x + P.POST <= T)] for c, x in ons.items()}
        for u in units:
            if only and int(u) != int(only[1]):
                continue
            col = S[:, u]
            st = np.sort(np.flatnonzero(col.toarray().ravel() if hasattr(col, "toarray") else np.asarray(col).ravel())).astype(float)
            rel = {c: P.aligned(st, x) for c, x in ons.items()}
            lev = {c: P.rate_in(r, -50, 300) for c, r in rel.items()}
            resp = {c: P.rate_in(r, 80, 300) - P.rate_in(r, -100, 0) for c, r in rel.items()}
            rows.append({"patient": pid, "unit": int(u), "n_words": len(lev["words"]), "n_nonwords": len(lev["non-words"]),
                         "rate_words": lev["words"].mean(), "rate_nonwords": lev["non-words"].mean(),
                         "resp_words": resp["words"].mean(), "resp_nonwords": resp["non-words"].mean(),
                         "p_level": mannwhitneyu(lev["words"], lev["non-words"]).pvalue,
                         "p_resp": mannwhitneyu(resp["words"], resp["non-words"]).pvalue})
            keep[(pid, int(u))] = rel
        print(f"{pid}: {len(units)} units, {len(ons['words'])} words, {len(ons['non-words'])} non-words", flush=True)
    if only:
        u = int(only[1])
        panel(keep[(only[0], u)], f"panel_{only[0]}_u{u}_narrow", f"Pt{ORDER.index(only[0][2:5]) + 1}, unit {u}", narrow=True)
        return
    df = pd.DataFrame(rows)
    df["q_level"] = false_discovery_control(df.p_level.values, method="bh")
    df["q_resp"] = false_discovery_control(df.p_resp.values, method="bh")
    df.to_csv(os.path.join(OUT, "word_nonword_psth_stats.csv"), index=False)
    lev, res = df.q_level < .05, df.q_resp < .05
    print(f"level [-50, 300]: {lev.sum()}/{len(df)} differ, {(lev & (df.rate_words > df.rate_nonwords)).sum()} higher for words")
    print(f"response: {res.sum()}/{len(df)} differ, {(res & (df.resp_words > df.resp_nonwords)).sum()} larger for words")
    ok = lev & (df[["rate_words", "rate_nonwords"]].min(1) >= args.min_rate)
    df["resp_diff"] = df.resp_words - df.resp_nonwords
    names = []
    for lab, sel, asc in (("wordsup", ok & (df.resp_diff > 0) & (df.resp_words > 0) & (df.rate_words > df.rate_nonwords), False),
                          ("nonwordsup", ok & (df.resp_diff < 0) & (df.resp_nonwords > 0) & (df.rate_nonwords > df.rate_words), True)):
        print(f"{lab}: {sel.sum()} candidates")
        for _, r in df[sel].sort_values("resp_diff", ascending=asc).head(args.n_examples).iterrows():
            pt = ORDER.index(r.patient[2:5]) + 1
            name = f"panel_{lab}_{r.patient}_u{r.unit}"
            panel(keep[(r.patient, r.unit)], name, f"Pt{pt}, unit {r.unit}")
            names.append(name)
            print(f"  {name}: response {r.resp_words:.1f} vs {r.resp_nonwords:.1f} Hz (p = {r.p_resp:.2g}, q = {r.q_resp:.2g}), "
                  f"rate {r.rate_words:.1f} vs {r.rate_nonwords:.1f} (q = {r.q_level:.2g})")
    if names:
        n = int(np.ceil(len(names) / 6))
        fig, ax = plt.subplots(n, 6, figsize=(18, 3.2 * n), squeeze=False)
        for a in ax.flat:
            a.axis("off")
        for a, f in zip(ax.flat, names):
            a.imshow(plt.imread(os.path.join(OUT, f + ".png")))
            a.set_title(f.replace("panel_", ""), fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "contact_sheet.png"), dpi=110)


if __name__ == "__main__":
    main()
