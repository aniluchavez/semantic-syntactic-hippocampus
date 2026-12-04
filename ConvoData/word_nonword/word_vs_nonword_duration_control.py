"""
Words (podcast) vs Jabberwocky firing with word duration controlled, per hippocampal neuron.
Rates as make_fig1d_content_words.py: collaborator matrices for YFD, YFF, YFG, YFI; ours for YFK, YFX ([onset+80, offset+80] ms).

(1) Duration matching: within each patient, words and Jabberwocky rows are subsampled per 20-ms duration bin to the same
    count in each bin (seeds 0..19). Tie-corrected rank-sum per neuron, BH-FDR, signed-rank across selected neurons.
(2) Poisson GLM on spike counts (count = rate x duration / 1000), nested deviance with a quasi-Poisson F test
    (scale = Pearson dispersion of the larger model):
        add    : count ~ log(dur) + word                      vs count ~ log(dur)
        durint : count ~ log(dur) + word + word x log(dur)    vs count ~ log(dur)
    Direction = word coefficient of the additive model (rate ratio at equal duration). Across neurons, signed-rank on
    model-adjusted rates at the patient's median duration.

Word sets: "content" (POS N/V/ADJ/ADV/PROPN) or "all" podcast words. Jabberwocky rows: "all" or "content" (non-words).
Usage: python3 -u word_nonword/word_vs_nonword_duration_control.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import warnings
import numpy as np
import pandas as pd
import scipy.io as sio
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, mannwhitneyu, false_discovery_control, f as f_dist

import make_fig1d_content_words as M

warnings.filterwarnings("ignore")
R, D = M.R, M.Cmb.D
OUT = os.path.join(R, "Jabberwocky", "WordNonwordDecoding")
BIN, SEEDS = 20, 20


def load():
    """patient -> dict(W, N, dW, dN, jc): rates and durations (ms) on identical rows."""
    data = M.Cmb.load_all()
    P, J = sio.loadmat(M.POD), sio.loadmat(M.Cmb.COLLAB_JAB)
    out = {}
    for pt, W, N, jc in M.load_units(False, data):
        k = pt.lower()
        out[pt] = dict(W=W, N=N, jc=jc, dW=M.Cmb.mstruct(P[f"{k}_word"], "Duration"), dN=M.Cmb.mstruct(J[f"{k}_jab"], "Duration"))
    for pid in ["PTYFK_task###", "PTYFX_task###"]:
        pt = pid[2:5]
        if pid == "PTYFX_task###":
            p = pd.read_csv(os.path.join(M.Cmb.YFX_TS, "PTYFX_podcast_onset_offset_recordingclock.csv"))
            j = pd.read_csv(os.path.join(M.Cmb.YFX_TS, "PTYFX_jabberwocky_onset_offset_recordingclock.csv"))
            dW, dN = p.duration_ms.values, j.duration_ms.values
        else:
            pon, poff = D.podcast_times(pid)
            df = D.G.load_jabberwocky_timing(os.path.join(D.JAB, D.G.PATIENTS[pid]["xlsx"]))
            dW, dN = poff - pon, pd.to_numeric(df["offset"], errors="coerce").values - df["onset"].values.astype(float)
        out[pt] = dict(W=data[pid]["W"], N=data[pid]["N"], jc=data[pid]["content"], dW=dW, dN=dN)
    return out


def rows_for(d, mask, jab):
    """Row indices usable for this word / Jabberwocky set: finite rates and positive duration."""
    iw = np.where(mask & np.isfinite(d["W"]).all(1) & np.isfinite(d["dW"]) & (d["dW"] > 0))[0]
    jm = d["jc"] if jab == "content" else np.ones(len(d["N"]), bool)
    ij = np.where(jm & np.isfinite(d["N"]).all(1) & np.isfinite(d["dN"]) & (d["dN"] > 0))[0]
    return iw, ij


def matched(d, iw, ij, rng):
    bw, bj = (d["dW"][iw] // BIN).astype(int), (d["dN"][ij] // BIN).astype(int)
    kw, kj = [], []
    for b in np.intersect1d(bw, bj):
        a, c = iw[bw == b], ij[bj == b]
        n = min(len(a), len(c))
        kw.append(rng.choice(a, n, replace=False)); kj.append(rng.choice(c, n, replace=False))
    return np.concatenate(kw), np.concatenate(kj)


def run_match(data, pts, mask, jab, seed):
    rows = []
    rng = np.random.default_rng(seed)
    for pt in pts:
        d = data[pt]
        iw, ij = rows_for(d, mask, jab)
        kw, kj = matched(d, iw, ij, rng)
        for u in range(d["W"].shape[1]):
            a, b = d["W"][kw, u], d["N"][kj, u]
            p = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic", use_continuity=True).pvalue if (a.any() or b.any()) else 1.0
            rows.append(dict(patient=pt, unit=u, rate_word=a.mean(), rate_nonword=b.mean(), p=p, n_each=len(kw),
                             dur_word=d["dW"][kw].mean(), dur_non=d["dN"][kj].mean()))
    df = pd.DataFrame(rows)
    df["p"] = df["p"].fillna(1.0)
    df["q"] = false_discovery_control(df["p"].values, method="bh")
    return df


def summ(df):
    s = df[df.q < .05]
    up, dn = int((s.rate_word > s.rate_nonword).sum()), int((s.rate_word < s.rate_nonword).sum())
    return len(s), up, dn, s.rate_word.mean(), s.rate_nonword.mean(), wilcoxon(s.rate_word, s.rate_nonword).pvalue if len(s) > 5 else np.nan


def nested_f(y, X0, X1):
    m0 = sm.GLM(y, X0, family=sm.families.Poisson()).fit()
    m1 = sm.GLM(y, X1, family=sm.families.Poisson()).fit()
    ddf = X1.shape[1] - X0.shape[1]
    scale = max(np.sum(m1.resid_pearson ** 2) / m1.df_resid, 1e-12)
    F = max(m0.deviance - m1.deviance, 0) / ddf / scale
    return f_dist.sf(F, ddf, m1.df_resid), m1, scale


def run_glm(data, pts, mask, jab):
    rows = []
    for pt in pts:
        d = data[pt]
        iw, ij = rows_for(d, mask, jab)
        dur = np.r_[d["dW"][iw], d["dN"][ij]]
        ld = np.log(dur) - np.mean(np.log(dur))
        lab = np.r_[np.ones(len(iw)), np.zeros(len(ij))]
        c = np.ones(len(dur))
        X0, X1, X2 = np.c_[c, ld], np.c_[c, ld, lab], np.c_[c, ld, lab, lab * ld]
        for u in range(d["W"].shape[1]):
            y = np.round(np.r_[d["W"][iw, u], d["N"][ij, u]] * dur / 1000.0)
            base = dict(patient=pt, unit=u, rate_raw_word=d["W"][iw, u].mean(), rate_raw_non=d["N"][ij, u].mean())
            if y.sum() < 5:
                rows.append({**base, "p_add": 1.0, "p_int": 1.0, "beta": 0.0, "rate_word": 0.0, "rate_nonword": 0.0, "scale": np.nan})
                continue
            try:
                p_add, m1, sc = nested_f(y, X0, X1)
                p_int = nested_f(y, X0, X2)[0]
            except Exception:
                rows.append({**base, "p_add": 1.0, "p_int": 1.0, "beta": 0.0, "rate_word": np.nan, "rate_nonword": np.nan, "scale": np.nan})
                continue
            # adjusted rate (sp/s) at the patient's median duration
            md = np.median(dur)
            x = np.log(md) - np.mean(np.log(dur))
            pw, pn = np.exp(m1.params[0] + m1.params[1] * x + m1.params[2]), np.exp(m1.params[0] + m1.params[1] * x)
            rows.append({**base, "p_add": p_add, "p_int": p_int, "beta": m1.params[2], "rate_word": pw / md * 1000,
                         "rate_nonword": pn / md * 1000, "scale": sc})
    df = pd.DataFrame(rows)
    df["q"] = false_discovery_control(df.p_add.fillna(1).values, method="bh")
    df["q_int"] = false_discovery_control(df.p_int.fillna(1).values, method="bh")
    return df


def plot(s, path, figsize=(3.4, 3.4)):
    p = wilcoxon(s.rate_word, s.rate_nonword).pvalue
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, b = plt.subplots(figsize=figsize)
    for _, r in s.iterrows():
        b.plot([0, 1], [r.rate_word, r.rate_nonword], color="k", lw=0.7, alpha=0.6, zorder=1)
    b.scatter(np.zeros(len(s)), s.rate_word, s=40, color=M.C_WORD, alpha=0.6, zorder=2)
    b.scatter(np.ones(len(s)), s.rate_nonword, s=40, color=M.C_NON, alpha=0.6, zorder=2)
    b.plot([0, 1], [s.rate_word.mean(), s.rate_nonword.mean()], color="red", lw=2, zorder=3)
    b.set_xticks([0, 1]); b.set_xticklabels(["words", "non-words"]); b.set_xlim(-0.25, 1.25)
    b.set_ylabel("firing rate (sp/s)"); b.set_ylim(bottom=0)
    b.set_title("***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else "n.s.", fontsize=16)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    F = pd.read_csv(os.path.join(R, "features_noprunc.csv"))
    content = F.pos.isin(["NOUN", "VERB", "ADJ", "ADV", "PROPN"]).values
    masks = {"content": content, "all": np.ones(len(F), bool)}
    data = load()
    C4 = ["YFD", "YFF", "YFG", "YFI"]
    ALL = C4 + ["YFK", "YFX"]
    print("median duration (ms) by set, YFD:",
          {"all words": np.nanmedian(data["YFD"]["dW"]), "content words": np.nanmedian(data["YFD"]["dW"][content]),
           "all Jabberwocky": np.nanmedian(data["YFD"]["dN"]), "Jabberwocky non-words": np.nanmedian(data["YFD"]["dN"][data["YFD"]["jc"]])})
    print("\n=== (1) duration matched, 20 seeds: median [min-max] ===")
    for pn, pts in (("4 patients", C4), ("6 patients", ALL)):
        for wn, jn in (("content", "all"), ("content", "content"), ("all", "all"), ("all", "content")):
            res = np.array([summ(run_match(data, pts, masks[wn], jn, s)) for s in range(SEEDS)])
            med = np.median(res, 0)
            first = run_match(data, pts, masks[wn], jn, 0)
            print(f"{pn} | words={wn:7s} jab={jn:7s}: sig {med[0]:.0f}/{len(first)} [{res[:,0].min():.0f}-{res[:,0].max():.0f}] "
                  f"up {med[1]:.0f} down {med[2]:.0f} | {med[3]:.2f} vs {med[4]:.2f} | P median {med[5]:.2g} [{res[:,5].min():.2g}-{res[:,5].max():.2g}] "
                  f"| {first.groupby('patient').n_each.first().iloc[0]} rows each | mean dur {first.dur_word.mean():.0f}/{first.dur_non.mean():.0f} ms")
            if jn == "all" and wn == "content":
                tag = "collab4" if pts is C4 else "plus_ours"
                first.to_csv(os.path.join(OUT, f"duration_matched_content_{tag}.csv"), index=False)
                plot(first[first.q < .05], os.path.join(R, "6_figures", f"fig1d_content_durationmatched_{tag}"))
    print("\n=== (2) quasi-Poisson GLM nested deviance ===")
    for pn, pts in (("4 patients", C4), ("6 patients", ALL)):
        for wn, jn in (("content", "all"), ("content", "content"), ("all", "all"), ("all", "content")):
            g = run_glm(data, pts, masks[wn], jn)
            g.to_csv(os.path.join(OUT, f"duration_glm_{wn}_{jn}_{'collab4' if pts is C4 else 'plus_ours'}.csv"), index=False)
            ok = g.dropna(subset=["rate_word", "rate_nonword"])
            s = ok[ok.q < .05]
            si = ok[ok.q_int < .05]
            print(f"{pn} | words={wn:7s} jab={jn:7s}: add sig {len(s)}/{len(g)}, up {int((s.beta > 0).sum())} down {int((s.beta < 0).sum())} | "
                  f"adj {s.rate_word.mean():.2f} vs {s.rate_nonword.mean():.2f}, P {wilcoxon(s.rate_word, s.rate_nonword).pvalue:.2g} | "
                  f"all neurons adj {ok.rate_word.mean():.2f} vs {ok.rate_nonword.mean():.2f}, P {wilcoxon(ok.rate_word, ok.rate_nonword).pvalue:.2g}, "
                  f"up {int((ok.beta > 0).sum())}/{len(ok)} | durint sig {len(si)} | median dispersion {ok.scale.median():.2f}")
            if pn == "6 patients" and wn == "content" and jn == "all":
                print("   by patient (add sig, up):", {k: (len(x), int((x.beta > 0).sum())) for k, x in s.groupby("patient")})


if __name__ == "__main__":
    main()
