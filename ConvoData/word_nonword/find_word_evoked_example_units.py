"""
Find example hippocampal units for a Fig. 1F-style PSTH (words vs non-words): rank units by how much more the
onset-evoked response (rate in [80, 200] ms minus rate in [-50, 0] ms, per word) is for podcast words than for
Jabberwocky non-words (Welch t across words), keeping units whose pre-onset baselines are similar.
Same 6 same-session patients / hippocampal units / non-word set (Jabberwocky content-POS tokens) as
make_word_vs_nonword_figure.py. Plots the top candidates as a grid of PSTHs.

Usage: python3 -u word_nonword/find_word_evoked_example_units.py [--top 12]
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
from scipy.stats import ttest_ind

import decode_word_vs_nonword as D
from make_word_vs_nonword_figure import psth, PRE, POST, C_WORD, C_NON, FIG


def window_rate(x, on, a, b):
    c = np.r_[0, np.cumsum(x)]
    on = np.round(on[np.isfinite(on)]).astype(int)
    on = on[(on + a >= 0) & (on + b < len(x))]
    return (c[on + b] - c[on + a]) / ((b - a) / 1000.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()
    rows, store = [], {}
    for pid in D.PATIENTS:
        cfg = D.G.PATIENTS[pid]
        S, qual, chan = D.G.load_mat_data(os.path.join(D.JAB, cfg["mat"]))
        units = D.G.get_cells_by_region(chan, qual, {"hippocampus": cfg["hippocampus"]})["hippocampus"]
        pon, _ = D.podcast_times(pid)
        df = D.G.load_jabberwocky_timing(os.path.join(D.JAB, cfg["xlsx"]))
        jon = df["onset"].values.astype(float) + D.G.CLOCK_OFFSET_MS.get(pid, 0.0)
        meta = pd.read_csv(os.path.join(D.JAB, "SemSynEmbeds", pid, "npy_csv", "word_meta.csv")).drop_duplicates("src_word_row")
        pos = np.array([None] * len(df), dtype=object)
        pos[meta["src_word_row"].values] = meta["pos"].values
        jon = jon[np.array([p is not None and p not in D.FUNCTION_POS for p in pos])]
        pon = pon[np.isfinite(pon)]
        store[pid] = (S, units, pon, jon)
        for u, col in enumerate(units):
            x = S[:, col]
            x = np.asarray(x.toarray() if hasattr(x, "toarray") else x).ravel().astype(float)
            ew = window_rate(x, pon, 80, 200) - window_rate(x, pon, -50, 0)
            en = window_rate(x, jon, 80, 200) - window_rate(x, jon, -50, 0)
            bw, bn = window_rate(x, pon, -50, 0).mean(), window_rate(x, jon, -50, 0).mean()
            t, p = ttest_ind(ew, en, equal_var=False)
            rows.append(dict(patient=pid, unit=u, evoked_word=ew.mean(), evoked_nonword=en.mean(), t=t, p=p,
                             base_word=bw, base_nonword=bn, mean_rate=x.mean() * 1000))
    df = pd.DataFrame(rows)
    df["base_ratio"] = np.abs(df.base_word - df.base_nonword) / np.maximum(df[["base_word", "base_nonword"]].mean(1), 1e-9)
    print(f"units with word-evoked > non-word-evoked (Welch p < .05): {((df.t > 0) & (df.p < .05)).sum()}/{len(df)}; "
          f"opposite: {((df.t < 0) & (df.p < .05)).sum()}")
    cand = df[(df.mean_rate >= 2) & (df.base_ratio < 0.15)].sort_values("t", ascending=False).head(args.top)
    print(cand[["patient", "unit", "evoked_word", "evoked_nonword", "t", "p", "base_word", "base_nonword"]].round(3).to_string(index=False))
    df.to_csv(os.path.join(D.OUT, "word_evoked_example_units.csv"), index=False)

    nc = 4; nr = int(np.ceil(len(cand) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.6 * nr), squeeze=False)
    t = np.arange(-PRE, POST)
    for ax, (_, r) in zip(axs.flat, cand.iterrows()):
        S, units, pon, jon = store[r.patient]
        for on, c in [(pon, C_WORD), (jon, C_NON)]:
            P = psth(S, units[int(r.unit)], on); m, se = P.mean(0), P.std(0, ddof=1) / np.sqrt(len(P))
            ax.fill_between(t, m - se, m + se, color=c, alpha=0.35, lw=0); ax.plot(t, m, color=c, lw=1.8)
        ax.axvline(0, color="k", ls="--", lw=1); ax.set_xlim(-PRE, POST - 10)
        ax.set_title(f"{r.patient.split('_')[0]} unit {int(r.unit)}  t={r.t:.1f}", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axs.flat[len(cand):]: ax.axis("off")
    fig.tight_layout()
    out = os.path.join(FIG, "word_evoked_example_candidates.png")
    fig.savefig(out, dpi=200); print("saved", out)


if __name__ == "__main__":
    main()
