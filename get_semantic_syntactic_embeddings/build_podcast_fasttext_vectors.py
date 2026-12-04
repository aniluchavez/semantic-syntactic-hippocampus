"""
Builds npy_csv/Podcast_FastText_Embeddings.csv for
batch04_figure3_test_s1_fullX_and_Xbar_layer36.py's optional "Word vector"
decoding target, from the pretrained wiki-news-300d-1M FastText vectors
(https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip).

Row-aligns one FastText vector per token in features_noprunc.csv's "Word"
column (7346 rows, same row order as word_original.csv/word_syntax.csv),
matching the .m script's expected file format: a header row followed by
7346 data rows, first column dropped (readmatrix(...)([2:end],[2:end])), so
we write a dummy first column ("row") and 300 vector-dim columns
("d0".."d299"). Out-of-vocabulary words (case-insensitive lookup, falling
back to lowercased/stripped-punctuation form) get an all-NaN row, which
batch04's `keep` mask (isfinite) then excludes, same as any other missing
row.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u build_podcast_fasttext_vectors.py
"""
import os
import re
import numpy as np
import pandas as pd

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
FEAT_FILE = os.path.join(PROJECT_ROOT, "features_noprunc.csv")
VEC_TXT = "/tmp/claude-1009/-scratch-aniluchavez/47551ae0-1ecc-4be7-b549-0cd2bc354684/scratchpad/fasttext/wiki-news-300d-1M.vec"
OUT_PATH = os.path.join(PROJECT_ROOT, "npy_csv", "Podcast_FastText_Embeddings.csv")


def clean(w):
    return re.sub(r"[^a-z']", "", str(w).lower().strip())


def main():
    feat = pd.read_csv(FEAT_FILE)
    words = feat["Word"].astype(str).tolist()
    needed = set(clean(w) for w in words)
    needed.discard("")
    print(f"looking up {len(needed)} distinct word forms across {len(words)} tokens")

    vecs = {}
    with open(VEC_TXT, "r", encoding="utf-8", newline="\n", errors="ignore") as f:
        header = f.readline()
        n_vocab, dim = map(int, header.split())
        print(f"fasttext file: {n_vocab} words, dim={dim}")
        for line in f:
            parts = line.rstrip("\n").split(" ")
            w = parts[0]
            if w in needed and w not in vecs:
                vecs[w] = np.array(parts[1 : 1 + dim], dtype=np.float64)
                if len(vecs) == len(needed):
                    break
    print(f"found {len(vecs)}/{len(needed)} distinct word forms in FastText")

    dim = 300
    rows = []
    n_oov = 0
    for w in words:
        c = clean(w)
        v = vecs.get(c)
        if v is None:
            v = np.full(dim, np.nan)
            n_oov += 1
        rows.append(v)
    mat = np.array(rows)
    print(f"{n_oov}/{len(words)} tokens OOV (all-NaN rows, excluded by the decode script's finite-row mask)")

    cols = [f"d{i}" for i in range(dim)]
    df = pd.DataFrame(mat, columns=cols)
    df.insert(0, "row", np.arange(len(words)))
    df.to_csv(OUT_PATH, index=False)
    print(f"saved {OUT_PATH}: {df.shape}")


if __name__ == "__main__":
    main()
