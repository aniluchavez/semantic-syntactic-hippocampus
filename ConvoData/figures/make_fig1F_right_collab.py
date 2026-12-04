"""
Fig. 1F right panel (Franch et al. caption design) from collaborator rate matrices only:
podcast word rates  = HPC_YEXthurYFP_WordFRMatrix_Duration80msDelay.mat (yfd/yff/yfg/yfi_rates)
Jabberwocky rates   = drive-download-20261103T175204Z-1-001/HPC_YFCthurYFI_JabFRMatrix_Duration80msDelay.mat
                      (yfd/yff/yfg/yfi_jabRates, all Jabberwocky rows)
Both use spikes in [onset+80, offset+80] ms / duration. These two files hold the same YFG units (the FR_HPC_ptYFG.mat
podcast file holds a different YFG unit set and is not used).
Per neuron two-sided Wilcoxon rank-sum (words vs non-words), BH-FDR across all neurons; plotted = FDR-significant
neurons; two-sided Wilcoxon signed-rank between those neurons' means; red line = mean of those neurons.

Usage: python3 -u figures/make_fig1F_right_collab.py [--add_ours] [--frhpc_podcast]   (--add_ours: also our YFK + YFX; --frhpc_podcast: FR_HPC podcast rates, YFG mismatched, diagnostic)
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
from scipy.stats import wilcoxon, ranksums, false_discovery_control

R = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
POD = os.path.join(R, "HPC_YEXthurYFP_WordFRMatrix_Duration80msDelay.mat")
JAB = os.path.join(R, "drive-download-20261103T175204Z-1-001", "HPC_YFCthurYFI_JabFRMatrix_Duration80msDelay.mat")
OUT_FIG = os.path.join(R, "6_figures", "fig1F_right_collab")
OUT_CSV = os.path.join(R, "Jabberwocky", "WordNonwordDecoding", "fig1F_right_collab.csv")
PATIENTS = ["yfd", "yff", "yfg", "yfi"]
C_WORD, C_NON = "#56B4E9", "#3A9A47"
import sys
ADD_OURS = "--add_ours" in sys.argv       # also include our YFK + YFX (same-session, not in collaborator files)
FRHPC = "--frhpc_podcast" in sys.argv     # podcast rates from podcast_data_for_anilu/FR_HPC_*.mat instead (YFG units
                                          # there do NOT match the YFG Jabberwocky units -> mismatched pairing, diagnostic only)
if FRHPC:
    OUT_FIG += "_YFGmismatch"
    OUT_CSV = OUT_CSV.replace(".csv", "_YFGmismatch.csv")
if ADD_OURS:
    OUT_FIG += "_plus_ours"
    OUT_CSV = OUT_CSV.replace(".csv", "_plus_ours.csv")
UNCORR = "--uncorrected" in sys.argv      # plot neurons with uncorrected rank-sum p < .05 instead of FDR q < .05
if UNCORR:
    OUT_FIG += "_uncorrected"


def main():
    P, J = sio.loadmat(POD), sio.loadmat(JAB)
    if FRHPC:
        import h5py
        F = {"yfd": "FR_HPC_ptYFD.mat", "yff": "FR_HPC_ptYFF_task###_spikes.mat", "yfg": "FR_HPC_ptYFG.mat", "yfi": "FR_HPC_ptYFI.mat"}
        for k, f in F.items():
            with h5py.File(os.path.join(R, "podcast_data_for_anilu", f)) as h:
                W = h["HPC_firingrates"][:]
            P[f"{k}_rates"] = W.T if W.shape[0] != 7346 else W
    rows = []
    for k in PATIENTS:
        W, N = P[f"{k}_rates"], J[f"{k}_jabRates"]
        assert W.shape[1] == N.shape[1]
        for u in range(W.shape[1]):
            w, n = W[:, u][np.isfinite(W[:, u])], N[:, u][np.isfinite(N[:, u])]
            rows.append(dict(patient=k.upper(), unit=u, rate_word=w.mean(), rate_nonword=n.mean(), p=ranksums(w, n).pvalue))
    if ADD_OURS:     # our same-session patients the collaborator did not provide (all Jabberwocky rows, like theirs)
        import word_vs_nonword_combined as Cmb
        data = Cmb.load_all()
        for pid in ["PTYFK_task###", "PTYFX_task###"]:
            W, N = data[pid]["W"], data[pid]["N"]
            for u in range(W.shape[1]):
                w, n = W[:, u][np.isfinite(W[:, u])], N[:, u][np.isfinite(N[:, u])]
                rows.append(dict(patient=pid[2:5], unit=u, rate_word=w.mean(), rate_nonword=n.mean(), p=ranksums(w, n).pvalue))
    df = pd.DataFrame(rows)
    df["p"] = df["p"].fillna(1.0)
    df["q"] = false_discovery_control(df["p"].values, method="bh")
    df.to_csv(OUT_CSV, index=False)
    s = df[df.p < 0.05] if UNCORR else df[df.q < 0.05]
    p = wilcoxon(s.rate_word, s.rate_nonword).pvalue
    mw, mn = s.rate_word.mean(), s.rate_nonword.mean()
    print(f"{len(s)} of {len(df)} neurons from {df.patient.nunique()} patients significant ({'uncorrected p' if UNCORR else 'FDR q'} < 0.05); "
          f"{np.sum(s.rate_word > s.rate_nonword)} words > non-words, {np.sum(s.rate_word < s.rate_nonword)} non-words > words")
    print(f"signed-rank P = {p:.2g}; means words {mw:.2f}, non-words {mn:.2f} sp/s")
    print(s.groupby("patient").size().to_dict())

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, b = plt.subplots(figsize=(3.4, 3.4))
    for _, r in s.iterrows():                     # black line per neuron, words -> non-words
        b.plot([0, 1], [r.rate_word, r.rate_nonword], color="k", lw=0.7, alpha=0.6, zorder=1)
    b.scatter(np.zeros(len(s)), s.rate_word, s=40, color=C_WORD, alpha=0.6, zorder=2)
    b.scatter(np.ones(len(s)), s.rate_nonword, s=40, color=C_NON, alpha=0.6, zorder=2)
    b.plot([0, 1], [mw, mn], color="red", lw=2, zorder=3)
    b.set_xticks([0, 1]); b.set_xticklabels(["words", "non-words"]); b.set_xlim(-0.25, 1.25)
    b.set_ylabel("firing rate (sp/s)"); b.set_ylim(bottom=0)
    b.set_title("***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else "n.s.", fontsize=16)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{OUT_FIG}.{ext}", dpi=300, bbox_inches="tight")
    print("saved", OUT_FIG + ".png")


if __name__ == "__main__":
    main()
