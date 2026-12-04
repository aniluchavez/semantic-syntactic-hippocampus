"""Sankey (main -> full model neuron classification) from the current-rates
OLS refit (ols_tvalues_layer{0,36}_nPC3.pkl, block partial F p<.05), 528 neurons.
Writes 6_figures/sankey_main_full_layer{0,36}.{png,pdf,svg}; old sankey_m2_m3_* untouched."""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os, pickle
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["pdf.fonttype"] = 42; matplotlib.rcParams["svg.fonttype"] = "none"
from make_sankey_m2_m3 import classify_m2, classify_m3, draw_sankey, PODCAST_RES, FIG_DIR

LEVEL = {0: "lexical (layer 0)", 36: "compositional (layer 36)"}
for layer in (0, 36):
    r = pickle.load(open(os.path.join(PODCAST_RES, f"ols_tvalues_layer{layer}_nPC3.pkl"), "rb"))
    a = .05
    m2 = classify_m2(r["main"]["Fp_semantic"] < a, r["main"]["Fp_syntax"] < a)
    m3 = classify_m3(r["full"]["Fp_semantic"] < a, r["full"]["Fp_syntax"] < a, r["full"]["Fp_interaction"] < a)
    fig, ax = plt.subplots(figsize=(9, 8))
    draw_sankey(ax, m2, m3, f"Podcast, {LEVEL[layer]}: main model → full model (n = {len(m2)})")
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(FIG_DIR, f"sankey_main_full_layer{layer}.{ext}"), **({"dpi": 200} if ext == "png" else {}))
    plt.close(fig)
    import collections
    print(layer, dict(collections.Counter(m2)), dict(collections.Counter(m3)))
    import numpy as np
    for c2 in ("semantic only","syntax only","semantic+syntax","none"):
        print("   ", c2, "->", dict(collections.Counter(m3[m2==c2])))
