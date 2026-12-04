"""
Recreates the manuscript's main figure panels from the SIMULATED demo results, by calling the
project's own figure scripts with their input and output paths pointed at the demo files:

  purification check (X vs X-bar decoding)  get_semantic_syntactic_embeddings/batch04_figure3_test_s1_fullX_and_Xbar_layer36.py
  encoding pies + Venn diagrams             ConvoData/figures/make_podcast_encoding_figure_vennscale.py
  adjusted R^2 by model                     ConvoData/figures/make_adj_r2_swarm_podcast_semBox_tightzoom.py
  standardized beta magnitudes              ConvoData/figures/make_beta_magnitude_bars_dots.py
  PAIRS mixed-selectivity test              ConvoData/figures/make_pairs_summary_figure.py
  RSA vs number of neurons                  ConvoData/figures/make_podcast_rsa_4panel.py

Every figure title is prefixed "SIMULATED DATA" so demo figures cannot be mistaken for results.

Usage (from the repository root, after demo/run_demo.py):
    python3 demo/make_demo_figures.py
Writes demo/output/figures/*.{png,pdf,svg}
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.figure

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "ConvoData"))
import convo_paths  # noqa: F401,E402  (ConvoData code folders)
sys.path.insert(0, os.path.join(ROOT, "get_semantic_syntactic_embeddings"))

DATA = os.path.join(HERE, "data", "demo_dataset.npz")
RES = os.path.join(HERE, "output", "results")
FIGS = os.path.join(HERE, "output", "figures")

# label every demo figure as simulated: prefix suptitles, and stamp figures that have none
_suptitle = matplotlib.figure.Figure.suptitle
matplotlib.figure.Figure.suptitle = lambda self, t, **kw: _suptitle(self, "SIMULATED DATA - " + t, **kw)
_savefig = matplotlib.figure.Figure.savefig


def _stamped_savefig(self, *a, **kw):
    if self._suptitle is None and not getattr(self, "_sim_stamp", False):
        self.text(0.01, 0.995, "SIMULATED DATA", ha="left", va="top", fontsize=9, fontweight="bold", color="#B00020")
        self._sim_stamp = True
    return _savefig(self, *a, **kw)


matplotlib.figure.Figure.savefig = _stamped_savefig


def purification():
    """Decode word properties from X (full) and X-bar (syntactic), layer-36 demo embeddings."""
    import batch04_figure3_test_s1_fullX_and_Xbar_layer36 as bm
    d = np.load(DATA)
    csv = os.path.join(RES, "csv")
    os.makedirs(csv, exist_ok=True)
    pd.DataFrame(d["emb_syntax_L36"]).to_csv(os.path.join(csv, "word_syntax.csv"), index=False)
    pd.DataFrame(d["emb_original_L36"]).to_csv(os.path.join(csv, "word_original.csv"), index=False)
    pd.DataFrame({"pos": d["pos"], "tree_depth": d["tree_depth"], "zipf_freq": d["zipf_freq"],
                  "is_content": d["is_content"]}).to_csv(os.path.join(csv, "features.csv"), index=False)
    wv = pd.DataFrame(d["word_vector"]); wv.insert(0, "row", np.arange(len(wv)))
    wv.to_csv(os.path.join(csv, "word_vectors.csv"), index=False)
    bm.CSV_DIR, bm.FEAT_FILE = csv, os.path.join(csv, "features.csv")
    bm.VEC_FILE = os.path.join(csv, "word_vectors.csv")
    bm.OUT_PATH = os.path.join(FIGS, "purification_check.png")
    bm.main()


def encoding_pies():
    import pickle
    import make_podcast_encoding_figure_vennscale as m

    def load_is_sig(embedding_type, layer):
        with open(os.path.join(RES, f"poisson_durint_{embedding_type}_layer{layer}.pkl"), "rb") as f:
            return pickle.load(f)["is_fit"]
    m.load_is_sig, m.OUT_DIR = load_is_sig, FIGS
    m.main()


def point(mod_name):
    import importlib
    m = importlib.import_module(mod_name)
    for attr in ("PODCAST_RES", "RSA_DIR"):
        if hasattr(m, attr):
            setattr(m, attr, RES)
    m.FIG_DIR = FIGS
    if mod_name == "make_pairs_summary_figure":
        import pairs_analysis
        pairs_analysis.PODCAST_RES, pairs_analysis.FIG_DIR = RES, FIGS
    m.main()


def main():
    if not os.path.exists(os.path.join(RES, "three_models_ols_layer36_nPC3.pkl")):
        sys.exit("demo results not found: run  python3 demo/run_demo.py  first")
    os.makedirs(FIGS, exist_ok=True)
    print("== purification check"); purification()
    print("== encoding pies and Venn diagrams"); encoding_pies()
    for mod in ("make_adj_r2_swarm_podcast_semBox_tightzoom", "make_beta_magnitude_bars_dots",
                "make_pairs_summary_figure", "make_podcast_rsa_4panel"):
        print(f"== {mod}"); point(mod)
    print(f"\nfigures written to demo/output/figures/")


if __name__ == "__main__":
    main()
