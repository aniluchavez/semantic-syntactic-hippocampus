"""
Words (podcast) vs non-words (Jabberwocky) per hippocampal neuron, combining collaborator rate matrices with our own
rates for the remaining valid same-session patients. Rate per word = spikes in [onset+80, offset+80] ms / duration.

  YFD, YFF, YFI : collaborator podcast rates (podcast_data_for_anilu/FR_HPC_*.mat, HPC_firingrates) and collaborator
                  Jabberwocky rates (drive-download-20261103T175204Z-1-001/HPC_YFCthurYFI_JabFRMatrix_Duration80msDelay.mat)
                  -- validated: our recompute from their spikes matches both (median r ~0.99).
  YFG           : ours (Jabberwocky/ptYFG_task###_spikes.mat) -- collaborator YFG Jabberwocky matrix is a different
                  unit set from their YFG podcast units (r ~0.2), so it is not used.
  YFK           : ours.
  YFX           : ours, recording-clock timing from YFX_corrected_timestamps/ (+574.9 s; repeated sentence removed).
  YFC, YFP      : excluded (Jabberwocky recorded in a separate session; neurons cannot be paired).

Non-word sets: "all" = every Jabberwocky token (as in the collaborator matrix); "content" = Jabberwocky tokens with
non-function POS (the actual non-words). Per neuron two-sided Wilcoxon rank-sum, BH-FDR across neurons; across
neurons two-sided Wilcoxon signed-rank on mean rates (all neurons, and significant neurons as in the paper caption).

Usage: python3 -u word_nonword/word_vs_nonword_combined.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, ranksums, false_discovery_control

import decode_word_vs_nonword as D
from make_word_vs_nonword_figure import psth, PRE, POST, C_WORD, C_NON, FIG

D.START, D.END = 80.0, 80.0
R = D.ROOT
COLLAB_JAB = os.path.join(R, "drive-download-20261103T175204Z-1-001", "HPC_YFCthurYFI_JabFRMatrix_Duration80msDelay.mat")
COLLAB_FR = {"PTYFD_task###": "FR_HPC_ptYFD.mat", "PTYFF_task###": "FR_HPC_ptYFF_task###_spikes.mat",
             "PTYFI_task###": "FR_HPC_ptYFI.mat"}
OURS = ["PTYFG_task###", "PTYFK_task###", "PTYFX_task###"]
YFX_TS = os.path.join(R, "YFX_corrected_timestamps")


def mstruct(s, f):
    return np.array([float(np.ravel(x)[0]) if np.size(x) else np.nan for x in s[f].ravel()])


def jab_pos(pid, onsets_rel):
    """POS per Jabberwocky row, matched to our xlsx rows by onset (ms, original clock)."""
    df = D.G.load_jabberwocky_timing(os.path.join(D.JAB, D.G.PATIENTS[pid]["xlsx"]))
    meta = pd.read_csv(os.path.join(D.JAB, "SemSynEmbeds", pid, "npy_csv", "word_meta.csv")).drop_duplicates("src_word_row")
    pos = np.array([None] * len(df), dtype=object)
    pos[meta["src_word_row"].values] = meta["pos"].values
    idx = {round(o, 1): i for i, o in enumerate(df["onset"].values.astype(float))}
    out = np.array([pos[idx[round(o, 1)]] if round(o, 1) in idx else None for o in onsets_rel], dtype=object)
    return out


def is_content(pos):
    return np.array([p is not None and p not in D.FUNCTION_POS for p in pos])


def load_all():
    data = {}
    J = sio.loadmat(COLLAB_JAB)
    for pid, f in COLLAB_FR.items():
        k = pid[2:5].lower()
        with h5py.File(os.path.join(R, "podcast_data_for_anilu", f)) as h:
            g = h["spikes"]
            W = h["HPC_firingrates"][:]
            W = W.T if W.shape[0] != 7346 else W
            S = sp.csc_matrix((g["data"][:], g["ir"][:], g["jc"][:]), shape=(W.shape[1], len(g["jc"]) - 1)).T.tocsc()
        N = J[f"{k}_jabRates"]
        jon = mstruct(J[f"{k}_jab"], "onset")
        pon, _ = D.podcast_times(pid)
        data[pid] = dict(W=W, N=N, content=is_content(jab_pos(pid, jon)), S=S, units=np.arange(W.shape[1]),
                         pon=pon, jon=jon, source="collaborator")
    for pid in OURS:
        cfg = D.G.PATIENTS[pid]
        S, qual, chan = D.G.load_mat_data(os.path.join(D.JAB, cfg["mat"]))
        units = D.G.get_cells_by_region(chan, qual, {"hippocampus": cfg["hippocampus"]})["hippocampus"]
        if pid == "PTYFX_task###":
            p = pd.read_csv(os.path.join(YFX_TS, "PTYFX_podcast_onset_offset_recordingclock.csv"))
            j = pd.read_csv(os.path.join(YFX_TS, "PTYFX_jabberwocky_onset_offset_recordingclock.csv"))
            pon, poff = p.onset_ms.values, p.offset_ms.values
            jon, joff = j.onset_ms.values, j.offset_ms.values
            pos = jab_pos(pid, jon - D.G.CLOCK_OFFSET_MS[pid])
        else:
            pon, poff = D.podcast_times(pid)
            df = D.G.load_jabberwocky_timing(os.path.join(D.JAB, cfg["xlsx"]))
            jon = df["onset"].values.astype(float)
            joff = pd.to_numeric(df["offset"], errors="coerce").values
            pos = jab_pos(pid, jon)
        data[pid] = dict(W=D.rates(S, units, pon, poff), N=D.rates(S, units, jon, joff), content=is_content(pos),
                         S=S, units=units, pon=pon, jon=jon, source="ours")
    return data


def stats(data, nonword):
    rows = []
    for pid, d in data.items():
        W, N = d["W"], d["N"]
        sel = d["content"] if nonword == "content" else np.ones(len(N), bool)
        N = N[sel]
        for u in range(W.shape[1]):
            w, n = W[:, u][np.isfinite(W[:, u])], N[:, u][np.isfinite(N[:, u])]
            rows.append(dict(patient=pid, unit=u, source=d["source"], rate_word=w.mean(), rate_nonword=n.mean(),
                             p=ranksums(w, n).pvalue))
    df = pd.DataFrame(rows)
    df["p"] = df["p"].fillna(1.0)
    df["q"] = false_discovery_control(df["p"].values, method="bh")
    return df


def summarize(df, label):
    print(f"\n=== non-words = {label} ===")
    w = wilcoxon(df.rate_word, df.rate_nonword)
    print(f"all {len(df)} neurons: words {df.rate_word.mean():.2f} vs non-words {df.rate_nonword.mean():.2f} sp/s, "
          f"signed-rank p = {w.pvalue:.3g}, {np.sum(df.rate_word > df.rate_nonword)}/{len(df)} words > non-words")
    for crit, s in [("FDR q<.05", df.q < .05), ("uncorrected p<.05", df.p < .05)]:
        x = df[s]
        print(f"{crit:18s}: {s.sum()}/{len(df)} sig | sig means words {x.rate_word.mean():.2f} vs non {x.rate_nonword.mean():.2f}, "
              f"signed-rank p = {wilcoxon(x.rate_word, x.rate_nonword).pvalue:.3g} | words>non {np.sum(x.rate_word > x.rate_nonword)}, "
              f"non>words {np.sum(x.rate_word < x.rate_nonword)}")
    for pid, g in df.groupby("patient"):
        s = g[g.q < .05]
        print(f"   {pid} ({g.source.iloc[0]}): {len(g)} units, words {g.rate_word.mean():.2f} vs non {g.rate_nonword.mean():.2f}, "
              f"p = {wilcoxon(g.rate_word, g.rate_nonword).pvalue:.2g}; FDR sig {len(s)} ({np.sum(s.rate_word > s.rate_nonword)} words>non)")


def figure(data, df, tag):
    ex = df[(df.q < .05) & (df.rate_word > df.rate_nonword)].sort_values("p").iloc[0]
    d = data[ex.patient]
    Pw, Pn = psth(d["S"], d["units"][int(ex.unit)], d["pon"]), psth(d["S"], d["units"][int(ex.unit)], d["jon"][d["content"]] if tag == "content" else d["jon"])
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"wspace": 0.45})
    t = np.arange(-PRE, POST)
    for P, c in [(Pw, C_WORD), (Pn, C_NON)]:
        m, se = P.mean(0), P.std(0, ddof=1) / np.sqrt(len(P))
        a.fill_between(t, m - se, m + se, color=c, alpha=0.35, lw=0)
        a.plot(t, m, color=c, lw=2)
    a.axvline(0, color="k", ls="--", lw=1.2)
    a.set_xlim(-PRE, POST - 10); a.set_xticks([0, 100, 200])
    a.set_xlabel("time from word onset (ms)"); a.set_ylabel("firing rate (sp/s)")
    a.text(0.55, 0.64, "words", color=C_WORD, transform=a.transAxes, fontsize=14)
    a.text(0.55, 0.53, "non-words", color=C_NON, transform=a.transAxes, fontsize=14)
    a.text(0.98, 0.03, f"{ex.patient.split('_')[0]}, unit {int(ex.unit)}", ha="right", transform=a.transAxes, fontsize=9)
    s = df[df.q < .05]
    b.scatter(np.zeros(len(s)), s.rate_word, s=40, color=C_WORD, alpha=0.6, zorder=2)
    b.scatter(np.ones(len(s)), s.rate_nonword, s=40, color=C_NON, alpha=0.6, zorder=2)
    b.plot([0, 1], [s.rate_word.mean(), s.rate_nonword.mean()], color="red", lw=2, zorder=3)
    b.set_xticks([0, 1]); b.set_xticklabels(["words", "non-words"]); b.set_xlim(-0.25, 1.25)
    b.set_ylabel("firing rate (sp/s)"); b.set_ylim(bottom=0)
    p = wilcoxon(s.rate_word, s.rate_nonword).pvalue
    b.set_title("***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else "n.s.", fontsize=16)
    out = os.path.join(FIG, f"word_vs_nonword_combined_{tag}")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    print(f"figure ({tag}): example {ex.patient} unit {int(ex.unit)}; right panel = {len(s)} FDR-significant neurons; saved {out}.png")


def main():
    data = load_all()
    for pid, d in data.items():
        print(f"{pid}: {d['source']}, {d['W'].shape[1]} units, {len(d['N'])} Jabberwocky rows ({d['content'].sum()} content-POS)")
    for tag in ("all", "content"):
        df = stats(data, tag)
        summarize(df, tag)
        df.to_csv(os.path.join(D.OUT, f"word_vs_nonword_combined_{tag}.csv"), index=False)
        figure(data, df, tag)


if __name__ == "__main__":
    main()
