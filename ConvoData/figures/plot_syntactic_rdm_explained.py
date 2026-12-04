"""
Clustered syntactic RDMs and what explains them. Inputs from syntactic_rdm_explained.py. No word text.
Usage: python3 -u figures/plot_syntactic_rdm_explained.py
"""
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

R = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
IN = os.path.join(R, "Jabberwocky", "SyntacticRDM")
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "text.color": "#0b0b0b", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.edgecolor": "#c3c2b7"})
clu = pickle.load(open(os.path.join(IN, "rdm_clustering.pkl"), "rb"))
V = pd.read_csv(os.path.join(IN, "rdm_token_variance.csv")).set_index("rdm")
GROUPS = [("Nouns", ["NOUN", "PROPN"], "#2a78d6"), ("Verbs", ["VERB", "AUX"], "#eb6834"), ("Adjectives, adverbs", ["ADJ", "ADV"], "#1baf7a"),
          ("Pronouns", ["PRON"], "#eda100"), ("Determiners", ["DET"], "#e87ba4"), ("Other function words", ["ADP", "CCONJ", "SCONJ", "PART", "INTJ", "NUM", "X", "PUNCT"], "#008300")]
g = np.zeros(len(clu["pos"]), int)
for k, (_, ps, _) in enumerate(GROUPS):
    g[np.isin(clu["pos"], ps)] = k
cat = ListedColormap([x[2] for x in GROUPS])
dist = LinearSegmentedColormap.from_list("d", ["#0d366b", "#256abf", "#86b6ef", "#fcfcfb"])
seq = LinearSegmentedColormap.from_list("p", ["#cde2fb", "#3987e5", "#0d366b"])

fig = plt.figure(figsize=(11, 4.4), facecolor="#fcfcfb")
gs = fig.add_gridspec(2, 6, height_ratios=[0.05, 1], width_ratios=[1, .012, .1, 1, .5, .85], hspace=.015, wspace=.03, left=.05, right=.98, top=.86, bottom=.2)


def rdm(col, name, title, strip, scm, vmax=None):
    C = clu[name]; o = C["order"]; D = C["D"][np.ix_(o, o)]
    top = fig.add_subplot(gs[0, col]); ax = fig.add_subplot(gs[1, col])
    top.imshow(strip[o][None], aspect="auto", cmap=scm, vmin=0, vmax=vmax, interpolation="nearest"); top.axis("off")
    im = ax.imshow(D, aspect="auto", cmap=dist, vmin=np.percentile(D, 1), vmax=np.percentile(D, 99), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("1,500 words, ordered by hierarchical clustering")
    top.set_title(title, loc="left", fontsize=10, pad=6)
    return ax, im


ax, im = rdm(0, "lexical syntactic", "Lexical syntactic: organized by position", np.minimum(clu["position"], 25).astype(float), seq, 25)
cax = fig.add_axes([.075, .1, .13, .018])
cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 25), seq), cax=cax, orientation="horizontal"); cb.set_ticks([0, 25]); cb.set_ticklabels(["1st word", "26th+ word"]); cb.outline.set_visible(False)
cb.set_label("Strip: position in sentence", fontsize=8, labelpad=1)
ax, im = rdm(3, "compositional syntactic", "Compositional syntactic: organized by word class", g.astype(float), cat, len(GROUPS) - 1)
fig.legend(handles=[Patch(color=x[2], label=x[0]) for x in GROUPS], loc="lower left", bbox_to_anchor=(.335, .0), ncol=3, frameon=False, fontsize=8, handlelength=1, columnspacing=1, title="Strip: word class", title_fontsize=8)
b = fig.add_subplot(gs[:, 5])
labs = ["Position in sentence", "Word class ×\ndependency relation"]
cols = ["position (0-15+)", "POS x relation"]
y = np.arange(2)[::-1]
for k, (nm, c) in enumerate((("lexical syntactic", "#2a78d6"), ("compositional syntactic", "#eb6834"))):
    v = V.loc[nm, cols].values.astype(float)
    bars = b.barh(y + (.19 if k == 0 else -.19), v, height=.34, color=c, label=nm.capitalize())
    for yy, val in zip(y + (.19 if k == 0 else -.19), v):
        b.text(val + 1, yy, f"{val:.0f}%", va="center", fontsize=9)
b.set_yticks(y); b.set_yticklabels(labs); b.set_xlim(0, 65); b.set_xlabel("Share of embedding variance (%)")
for s in ("top", "right"):
    b.spines[s].set_visible(False)
b.legend(frameon=False, loc="lower right", fontsize=8, bbox_to_anchor=(1.05, -.3))
b.set_title("What explains the variance", loc="left", fontsize=10, pad=6)
for ext in ("png", "pdf", "svg"):
    fig.savefig(os.path.join(R, "6_figures", f"syntactic_rdm_clustered.{ext}"), dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
