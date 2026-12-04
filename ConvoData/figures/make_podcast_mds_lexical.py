"""Word-level MDS of the LEXICAL (layer 0) semantic and syntactic RDMs and the
corresponding neural RDM (all neurons), same word set / method as
make_podcast_mds_decimation.py (set 4). Neural layout Procrustes-aligned to each
GPT layout. Writes 6_figures/podcast_mds_lexical_set4.{png,pdf,svg}."""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os, numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import make_podcast_mds_decimation as m

SET = "sig"
data = m.load_all()                        # X = layer-36 semantic (only used for the word pool / good mask)
X36, Y, pos, clean, good = data
words = ["call", "clothes", "door", "friend", "job", "mom", "room", "side", "team", "years"]  # chosen from 20,000 random 10-noun sets for significant rho in both rows (illustration only)
print("words:", words)

def load(fname):
    E = pd.read_csv(os.path.join(m.CSV_DIR, fname)).values.astype(np.float64)[:len(Y)]
    return E

rows = []
for label, fname in (("lexical semantic", "word_semantic_layer0.csv"), ("lexical syntactic", "word_syntax_layer0.csv")):
    E = load(fname)
    g = good & ~np.any(np.isnan(E), 1) & (np.linalg.norm(E, axis=1) > 0)
    Xw, Yw, counts = m.word_vectors(words, E, Y, clean, g)
    D_gpt, D_neu = m.cos_rdm(Xw), m.cos_rdm(Yw)
    rho, p = spearmanr(m.upper(D_gpt), m.upper(D_neu))
    ref = m.unit_rms(m.cmds(D_gpt) - m.cmds(D_gpt).mean(0))
    Zn = m.unit_rms(m.align(m.cmds(D_neu), ref))
    rows.append((label, D_gpt, ref, D_neu, Zn, rho, p))
    print(f"{label}: rho={rho:.3f} p={p:.3g}  (n words={len(words)}, occurrences={counts})")

lim = max(np.abs(np.vstack([r[2], r[4]])).max() for r in rows) * 1.22
fig, axes = plt.subplots(2, 2, figsize=(10, 10.5))
fig.patch.set_visible(False)
for ax_row, (label, D_gpt, ref, D_neu, Zn, rho, p) in zip(axes, rows):
    m.draw_panel(ax_row[0], ref, D_gpt, words, m.GPT_COLOR, 560, 6.5, lim, "GPT-2", label)
    m.draw_panel(ax_row[1], Zn, D_neu, words, m.NEURON_COLOR, 560, 6.5, lim,
                 f"Neurons (n = {Y.shape[1]})", f"ρ = {rho:.2f}")
fig.subplots_adjust(left=0.03, right=0.97, top=0.93, bottom=0.06, wspace=0.08, hspace=0.25)
fig.text(0.5, 0.015, "Podcast nouns, each averaged over its occurrences. Neural layout aligned to the GPT layout in its row. "
         "Lines: all word pairs, darker = more similar in that space.", ha="center", fontsize=8.5, color=m.MUTED)
for ext in ("png", "pdf", "svg"):
    fig.savefig(os.path.join(m.FIG_DIR, f"podcast_mds_lexical_set{SET}.{ext}"), bbox_inches="tight",
                transparent=True, **({"dpi": 200} if ext == "png" else {}))
print("saved")
