"""
Do words fire more than non-words with equal samples matched on duration? 6 patients, 208 neurons.
Matching: DC.run_match (20-ms bins, same n in each bin, 20 seeds, median). Nested quasi-Poisson GLM (DC.run_glm) as the second control.
Word sets vs Jabberwocky non-words (content rows); control = podcast function vs Jabberwocky function words.
Usage: python3 -u word_nonword/word_nonword_matched_test.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import copy
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest
import word_vs_nonword_duration_control as DC
import reproduce_fig1d_franch as RF

PTS = ["YFD", "YFF", "YFG", "YFI", "YFK", "YFX"]


def line(name, data, mask, jab):
    res = []
    for s in range(DC.SEEDS):
        x = DC.run_match(data, PTS, mask, jab, s)
        sel = x[x.q < .05]
        up_all = int((x.rate_word > x.rate_nonword).sum())
        n_up, n_dn = int((sel.rate_word > sel.rate_nonword).sum()), int((sel.rate_word < sel.rate_nonword).sum())
        res.append((len(sel), n_up, n_dn, sel.rate_word.mean(), sel.rate_nonword.mean(), wilcoxon(sel.rate_word, sel.rate_nonword).pvalue,
                    x.rate_word.mean(), x.rate_nonword.mean(), wilcoxon(x.rate_word, x.rate_nonword).pvalue, up_all,
                    binomtest(n_up, n_up + n_dn).pvalue, x.dur_word.mean(), x.dur_non.mean(), x.groupby("patient").n_each.first().median()))
    r = np.array(res, float); m = np.median(r, 0)
    print(f"{name}: n/class {m[13]:.0f}, dur {m[11]:.0f}/{m[12]:.0f} ms | sig {m[0]:.0f}, words/non {m[1]:.0f}/{m[2]:.0f} (binom P {m[10]:.3g}), "
          f"mean sel {m[3]:.2f} vs {m[4]:.2f}, P {m[5]:.3g} [{r[:, 5].min():.2g}-{r[:, 5].max():.2g}] | "
          f"ALL {m[6]:.2f} vs {m[7]:.2f}, P {m[8]:.3g} [{r[:, 8].min():.2g}-{r[:, 8].max():.2g}], words higher {m[9]:.0f}/208", flush=True)


def main():
    F = pd.read_csv(os.path.join(DC.R, "features_noprunc.csv"))
    content = F.pos.isin(["NOUN", "VERB", "ADJ", "ADV", "PROPN"]).values
    crit, _ = RF.critical_mask()
    data = DC.load()
    print("=== duration matched, equal n ===")
    line("all words vs non-words      ", data, np.ones(len(F), bool), "content")
    line("content words vs non-words  ", data, content, "content")
    line("clusters 1-9 vs non-words   ", data, crit, "content")
    ctrl = copy.copy(data)
    for pt in PTS:
        ctrl[pt] = dict(data[pt]); ctrl[pt]["jc"] = ~data[pt]["jc"]
    line("function vs function CONTROL", ctrl, ~content, "content")
    print("\n=== quasi-Poisson GLM, count ~ log(dur) + word ===")
    for name, d, mask in (("all words vs non-words      ", data, np.ones(len(F), bool)), ("content words vs non-words  ", data, content),
                          ("clusters 1-9 vs non-words   ", data, crit), ("function vs function CONTROL", ctrl, ~content)):
        g = DC.run_glm(d, PTS, mask, "content").dropna(subset=["rate_word", "rate_nonword"])
        s = g[g.q < .05]
        print(f"{name}: sig {len(s)}, words/non {int((s.beta > 0).sum())}/{int((s.beta < 0).sum())}, adj sel {s.rate_word.mean():.2f} vs {s.rate_nonword.mean():.2f}, "
              f"P {wilcoxon(s.rate_word, s.rate_nonword).pvalue:.3g} | ALL adj {g.rate_word.mean():.2f} vs {g.rate_nonword.mean():.2f}, "
              f"P {wilcoxon(g.rate_word, g.rate_nonword).pvalue:.3g}, words higher {int((g.beta > 0).sum())}/{len(g)}", flush=True)


if __name__ == "__main__":
    main()
