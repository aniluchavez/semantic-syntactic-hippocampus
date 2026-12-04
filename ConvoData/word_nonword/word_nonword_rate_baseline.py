"""
Early vs late podcast content words, rate test matching word_nonword_vocab_nonwords.py rates stage. Blocks as the decoder baseline
(intersection across patients). rate_word = early, rate_nonword = late. Duration matched (20 seeds) and quasi-Poisson GLM.
Usage: python3 -u word_nonword/word_nonword_rate_baseline.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import word_vs_nonword_duration_control as DC
from word_nonword_matched_test import line, PTS
from word_vs_nonword_drift_null import times
from decode_word_nonword_duration_matched import CONTENT

F = pd.read_csv(os.path.join(DC.R, "features_noprunc.csv"))
content = F.pos.isin(CONTENT).values
data = DC.load()
early, late = content.copy(), content.copy()
for p in PTS:
    pon, poff, jon, joff = times(p)
    j_len, gap = np.nanmax(joff) - np.nanmin(jon), np.nanmin(jon) - np.nanmax(poff)
    late0 = np.nanmax(poff) - j_len
    early, late = early & (poff <= late0 - max(gap, 0)), late & (pon >= late0)
print("early rows", int(early.sum()), "late rows", int(late.sum()))
d = {p: dict(W=data[p]["W"][early], dW=data[p]["dW"][early], N=data[p]["W"][late], dN=data[p]["dW"][late], jc=np.ones(int(late.sum()), bool)) for p in PTS}
m = np.ones(int(early.sum()), bool)
print("duration matched (first = early, second = late):")
line("early vs late content", d, m, "content")
g = DC.run_glm(d, PTS, m, "content").dropna(subset=["rate_word", "rate_nonword"])
s = g[g.q < .05]
print(f"GLM: sig {len(s)}, early/late {int((s.beta > 0).sum())}/{int((s.beta < 0).sum())}, adj sel {s.rate_word.mean():.2f} vs {s.rate_nonword.mean():.2f}, P {wilcoxon(s.rate_word, s.rate_nonword).pvalue:.3g} | "
      f"ALL {g.rate_word.mean():.2f} vs {g.rate_nonword.mean():.2f}, P {wilcoxon(g.rate_word, g.rate_nonword).pvalue:.3g}, early higher {int((g.beta > 0).sum())}/{len(g)}")
for pt in PTS:
    o = g[g.patient == pt]
    print(f"  {pt}: {o.rate_word.mean():.2f} vs {o.rate_nonword.mean():.2f}, early higher {int((o.beta > 0).sum())}/{len(o)}, P {wilcoxon(o.rate_word, o.rate_nonword).pvalue:.3g}")
