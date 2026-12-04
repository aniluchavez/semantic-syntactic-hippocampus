"""
Count-matched word vs non-word firing, 6 patients, rates only. Each comparison subsamples the larger side to the smaller side's
count, per patient (20 draws; medians reported). Tie-corrected rank-sum per neuron, BH-FDR, signed-rank across selected neurons.
Content = clusters 1-9 AND POS NOUN/VERB/ADJ/ADV on the podcast; POS content rows in Jabberwocky. No word text is printed.
Usage: python3 -u word_nonword/word_vs_nonword_count_matched.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os, re
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu, false_discovery_control
from wordfreq import zipf_frequency
import reproduce_fig1d_franch as RF
from decode_word_vs_nonword_franch import KEEP

norm = lambda s: re.sub(r"[^a-z']", "", str(s).lower())
C6 = RF.C4 + ["YFK", "YFX"]
F = pd.read_csv(os.path.join(RF.R, "features_noprunc.csv"))
crit, cl = RF.critical_mask()
pw = crit & F.pos.isin(["NOUN", "VERB", "ADJ", "ADV"]).values
pf = np.isin(cl, [10, 11]) & F.pos.isin(RF.M.FUNC).values
x = pd.read_excel(os.path.join(RF.R, "Jabberwocky", "PTYFF_task###_jabberwocky.xlsx"))
x["onset"] = pd.to_numeric(x.onset, errors="coerce"); x = x.dropna(subset=["onset"]).sort_values("onset")
txt = [norm(t) for t in x[[c for c in x.columns if c in ("text", "words")][0]]]
vocab = {norm(w) for w in F.Word}
real = np.array([(t in vocab) or zipf_frequency(t, "en") >= 2.0 for t in txt])
data = RF.DC.load()
rl = lambda d: real if len(d["N"]) == 1890 else real[KEEP]
CONDS = {"podcast content vs Jabberwocky all rows": lambda d: (d["W"][pw], d["N"]),
         "podcast content vs Jabberwocky content": lambda d: (d["W"][pw], d["N"][d["jc"]]),
         "podcast content vs actual non-words": lambda d: (d["W"][pw], d["N"][d["jc"] & ~rl(d)]),
         "WITHIN podcast: content vs function": lambda d: (d["W"][pw], d["W"][pf]),
         "WITHIN Jabberwocky: content vs function": lambda d: (d["N"][d["jc"]], d["N"][~d["jc"]])}

def run(fn, seed):
    rng = np.random.default_rng(seed); rows = []
    for pt in C6:
        A, B = fn(data[pt]); A, B = A[np.isfinite(A).all(1)], B[np.isfinite(B).all(1)]
        n = min(len(A), len(B)); A, B = A[rng.choice(len(A), n, replace=False)], B[rng.choice(len(B), n, replace=False)]
        for u in range(A.shape[1]):
            p = mannwhitneyu(A[:, u], B[:, u], alternative="two-sided", method="asymptotic", use_continuity=True).pvalue if (A[:, u].any() or B[:, u].any()) else 1.0
            rows.append(dict(patient=pt, unit=u, rate_word=A[:, u].mean(), rate_nonword=B[:, u].mean(), p=p, n=n))
    d = pd.DataFrame(rows); d["p"] = d.p.fillna(1.0); d["q"] = false_discovery_control(d.p.values); return d

def summ(s):
    return [len(s), (s.rate_word > s.rate_nonword).sum(), (s.rate_word < s.rate_nonword).sum(), s.rate_word.mean(), s.rate_nonword.mean(), wilcoxon(s.rate_word, s.rate_nonword).pvalue]

for name, fn in CONDS.items():
    ds = [run(fn, s) for s in range(20)]
    print(f"\n{name} | n per side by patient: {ds[0].groupby('patient').n.first().to_dict()}")
    for lab, sel in (("all neurons", lambda d: d), ("uncorrected", lambda d: d[d.p < .05]), ("FDR", lambda d: d[d.q < .05])):
        r = np.array([summ(sel(d)) for d in ds]); m = np.median(r, 0)
        print(f"  {lab:12s} n {m[0]:.0f}  first/second higher {m[1]:.0f}/{m[2]:.0f}  {m[3]:.2f} vs {m[4]:.2f}  P median {m[5]:.3g} [{r[:, 5].min():.2g}-{r[:, 5].max():.2g}]")
    s = ds[0][ds[0].q < .05]
    print("  FDR by patient, draw 0 (first higher/total):", {k: f"{int((g.rate_word > g.rate_nonword).sum())}/{len(g)}" for k, g in s.groupby("patient")})
    tag = re.sub(r"[^a-z]+", "_", name.lower()).strip("_")
    ds[0].to_csv(os.path.join(RF.OUT, f"count_matched_{tag}.csv"), index=False)
    if not name.startswith("WITHIN"):
        RF.DC.plot(s, os.path.join(RF.FIG, f"fig1d_count_matched_{tag}_FDR"))
