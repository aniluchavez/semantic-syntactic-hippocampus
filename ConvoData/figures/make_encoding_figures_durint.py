"""
Re-makes the encoding pie/Venn figures (podcast, conversation, Jabberwocky; standard and Venn-to-scale
versions) from the Poisson durint results instead of the Gaussian ridge, with identical drawing code.
Each original script's load_is_sig() is swapped for one that reads is_sig_shuffle (random-shuffle null,
as in the Gaussian ridge) from the durint result files, and OUT_DIR is redirected to 6_figures/durint/,
so the Gaussian figures are never overwritten. File names are unchanged inside that folder.

durint = Poisson ridge on counts in word-length windows (listening [on+80, off+80], speaking
[on-100, off-100]) with 100 PCs + log(duration) + PC x log(duration); see run_podcast_poisson_matched.py /
run_convo_jabber_poisson.py.

Usage:
    python3 -u figures/make_encoding_figures_durint.py [--null shuffle|shift]
"""
import os
import pickle
import argparse
import importlib
import numpy as np

ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
PODCAST = os.path.join(ROOT, "PodcastPoissonEncodingResults", "poisson_matchedcv_durint_{t}_layer{l}.pkl")
CJ = os.path.join(ROOT, "ConvoJabberPoissonResults", "poisson_{ds}_{cond}_durint_{t}_layer{l}.pkl")
# --model gaussian: Gaussian ridge + log(duration) + PC x log(duration) (run_gaussian_durint.py)
G_PODCAST = os.path.join(ROOT, "GaussianDurintResults", "gaussian_durint_podcast_listen_{t}_layer{l}.pkl")
G_CJ = os.path.join(ROOT, "GaussianDurintResults", "gaussian_durint_{ds}_{cond}_{t}_layer{l}.pkl")


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def podcast_loader(key):
    def load_is_sig(embedding_type, layer):
        r = _load(PODCAST.format(t=embedding_type, l=layer))
        sig = np.zeros(528, bool)
        for v in r["patients"].values():
            sig[v["columns"]] = v[key]
        return sig
    return load_is_sig


def patient_loader(ds, key, cond=None):
    def load_is_sig(*args):
        if ds == "convo":
            condition, embedding_type, layer = args
        else:
            (embedding_type, layer), condition = args, "listen"
        r = _load(CJ.format(ds=ds, cond=condition if ds == "convo" else "listen", t=embedding_type, l=layer))
        # fixed (sorted) patient order, identical for semantic and syntax so neurons line up
        return np.concatenate([r["patients"][p][key] for p in sorted(r["patients"])])
    return load_is_sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--null", choices=["shuffle", "shift"], default="shuffle")
    ap.add_argument("--model", choices=["poisson", "gaussian"], default="poisson")
    args = ap.parse_args()
    global PODCAST, CJ
    if args.model == "gaussian":
        PODCAST, CJ = G_PODCAST, G_CJ
    key = f"is_sig_{args.null}"
    base = "durint" if args.model == "poisson" else "gaussian_durint"
    out_dir = os.path.join(ROOT, "6_figures", base if args.null == "shuffle" else base + "_circularshift")
    os.makedirs(out_dir, exist_ok=True)

    jobs = [("make_podcast_encoding_figure", podcast_loader(key), "main"),
            ("make_podcast_encoding_figure_vennscale", podcast_loader(key), "main"),
            ("make_encoding_figure", patient_loader("convo", key), "make_combined_figure"),
            ("make_convo_encoding_vennscale", patient_loader("convo", key), None),
            ("make_jabberwocky_figure", patient_loader("jabber", key), "make_figure"),
            ("make_jabberwocky_figure_vennscale", patient_loader("jabber", key), "make_figure")]
    for modname, loader, entry in jobs:
        m = importlib.import_module(modname)
        m.load_is_sig = loader
        m.OUT_DIR = out_dir
        if hasattr(m, "SUFFIX"):
            m.SUFFIX = ""                            # durint figures carry their own folder, not the _yfxfix tag
        fn = entry or ("make_combined_figure" if hasattr(m, "make_combined_figure") else "main")
        print(f"== {modname}.{fn}", flush=True)
        getattr(m, fn)()
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
