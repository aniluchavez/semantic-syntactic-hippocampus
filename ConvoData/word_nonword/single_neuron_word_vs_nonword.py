"""
Single-neuron word vs non-word firing (Figure 1E-style), on the same 6 same-session patients, neurons, rate
windows and word classes as decode_word_vs_nonword.py: per neuron, two-sided Wilcoxon rank-sum test of
per-word firing rate (podcast words vs Jabberwocky non-words, function words excluded), Benjamini-Hochberg
FDR across all neurons; across neurons, two-sided Wilcoxon signed-rank test on mean rates.

Usage: python3 -u word_nonword/single_neuron_word_vs_nonword.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import numpy as np
import pandas as pd
from scipy.stats import ranksums, wilcoxon, false_discovery_control

import decode_word_vs_nonword as D


def main():
    rows = []
    for pid in D.PATIENTS:
        cfg = D.G.PATIENTS[pid]
        S, qual, chan = D.G.load_mat_data(os.path.join(D.JAB, cfg["mat"]))
        units = D.G.get_cells_by_region(chan, qual, {"hippocampus": cfg["hippocampus"]})["hippocampus"]
        pon, poff = D.podcast_times(pid)
        Rr = D.rates(S, units, pon, poff)
        Rr = Rr[np.isfinite(Rr).all(1)]
        df = D.G.load_jabberwocky_timing(os.path.join(D.JAB, cfg["xlsx"]))
        off = D.G.CLOCK_OFFSET_MS.get(pid, 0.0)
        jon = df["onset"].values.astype(float) + off
        joff = pd.to_numeric(df["offset"], errors="coerce").values + off
        meta = pd.read_csv(os.path.join(D.JAB, "SemSynEmbeds", pid, "npy_csv", "word_meta.csv")).drop_duplicates("src_word_row")
        pos = np.array([None] * len(df), dtype=object)
        pos[meta["src_word_row"].values] = meta["pos"].values
        Rn = D.rates(S, units, jon, joff)
        Rn = Rn[np.isfinite(Rn).all(1) & np.array([p is not None and p not in D.FUNCTION_POS for p in pos])]
        for u in range(len(units)):
            rows.append({"patient": pid, "unit": u, "rate_word": Rr[:, u].mean(), "rate_nonword": Rn[:, u].mean(),
                         "p": ranksums(Rr[:, u], Rn[:, u]).pvalue})
    df = pd.DataFrame(rows)
    df["p"] = df["p"].fillna(1.0)
    df["q"] = false_discovery_control(df["p"].values, method="bh")
    sig = df["q"] < 0.05
    lower = sig & (df.rate_nonword < df.rate_word)
    w = wilcoxon(df.rate_word, df.rate_nonword)
    print(f"{sig.sum()}/{len(df)} neurons ({100 * sig.mean():.1f}%) differ (FDR q < 0.05); "
          f"{lower.sum()} lower for non-words, {(sig & ~lower).sum()} higher")
    print(f"mean rate words {df.rate_word.mean():.2f} vs non-words {df.rate_nonword.mean():.2f} sp/s; "
          f"signed-rank p = {w.pvalue:.2g}")
    print(df.groupby("patient").apply(lambda g: f"{(g.q < 0.05).sum()}/{len(g)}"))
    df.to_csv(os.path.join(D.OUT, "single_neuron_word_vs_nonword.csv"), index=False)


if __name__ == "__main__":
    main()
