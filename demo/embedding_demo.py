"""
Demo of the semantic / syntactic embedding pipeline (Caucheteux et al., 2021) on a few made-up
sentences, using the project's own functions from batch01_podcast_no_benepar.py.

For each sentence:
  1. parse it (spaCy part of speech + morphology, SuPar biaffine dependency parse)
  2. generate many "syntax-matched" variants: every word is replaced by a random word with the same
     part of speech, dependency relation and morphology, drawn from a vocabulary pool
  3. keep the variants whose dependency tree matches the original (tree correlation >= 0.9)
  4. embed the original and each variant with GPT-2 at layer 0 (lexical) and the last layer
     (compositional)
  5. syntactic embedding X-bar = mean over the variants; semantic embedding = X - X-bar

The vocabulary pool and the demo sentences are simulated: they are built from templates and
small word lists below, so no stimulus or patient text is involved.

Usage (from the repository root):
    python3 demo/embedding_demo.py                 # GPT-2 large (layers 0 and 36), as in the paper
    python3 demo/embedding_demo.py --model gpt2    # small GPT-2 (layers 0 and 12), faster
Models are downloaded on first use (GPT-2 large about 3 GB; spaCy en_core_web_lg; SuPar biaffine-dep-en).
Writes demo/output/demo_embeddings.npz
"""
import os
import sys
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "get_semantic_syntactic_embeddings"))
import batch01_podcast_no_benepar as emb    # noqa: E402

# --- simulated text ------------------------------------------------------------------------
NOUNS = ["dog", "teacher", "river", "doctor", "garden", "letter", "child", "window", "farmer", "song",
         "city", "boat", "painter", "forest", "student", "kitchen", "mountain", "artist", "lamp", "bird"]
VERBS = ["found", "opened", "painted", "watched", "carried", "cleaned", "followed", "visited", "built", "heard"]
ADJS = ["old", "quiet", "bright", "small", "happy", "green", "tall", "cold", "young", "strange"]
ADVS = ["quickly", "slowly", "quietly", "carefully", "happily", "suddenly"]
TEMPLATES = [
    "The {a} {n} {v} the {n2} .",
    "A {n} {v} the {a} {n2} {r} .",
    "The {n} {r} {v} a {n2} .",
    "My {a} {n} {v} the {n2} in the {n3} .",
]
DEMO_SENTENCES = [
    "The old farmer opened the window .",
    "A child visited the quiet garden slowly .",
    "The teacher carefully painted a boat .",
]


def make_corpus(n, rng):
    out = []
    for _ in range(n):
        t = TEMPLATES[rng.integers(len(TEMPLATES))]
        s = t.format(a=rng.choice(ADJS), n=rng.choice(NOUNS), n2=rng.choice(NOUNS), n3=rng.choice(NOUNS),
                     v=rng.choice(VERBS), r=rng.choice(ADVS))
        out.append(s.split())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-large", help="gpt2-large (paper) or gpt2 (quick)")
    ap.add_argument("--k_prime", type=int, default=100, help="variants generated per sentence (paper: 300)")
    ap.add_argument("--k_final", type=int, default=10, help="variants kept per sentence (paper: 10)")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    corpus = make_corpus(400, rng)
    sentences = [s.split() for s in DEMO_SENTENCES]

    print(f"device: {emb.DEVICE}\nparsing the simulated vocabulary corpus ({len(corpus)} sentences)")
    parser = emb.SyntaxParser()
    pool = emb.build_pool(parser, corpus + sentences)

    last = {"gpt2": 12, "gpt2-medium": 24, "gpt2-large": 36, "gpt2-xl": 48}.get(args.model, 36)
    lex = emb.GPT2Embedder(layer=0, model_name=args.model)
    comp = emb.GPT2Embedder(layer=last, model_name=args.model)

    out = {"words": [], "sentence": [], "X_L0": [], "Xbar_L0": [], f"X_L{last}": [], f"Xbar_L{last}": []}
    for si, toks in enumerate(sentences):
        a = parser.analyse(toks)
        kept = emb.select_variants(parser, a, emb.generate_variants(a, pool, args.k_prime), args.k_final)
        if not kept:
            print(f"  no syntax-matched variants for: {' '.join(toks)}")
            continue
        print(f"\nsentence: {' '.join(toks)}")
        print(f"  parse (POS / relation): {' '.join(f'{p}/{r}' for p, r in zip(a['pos'], a['rels']))}")
        print(f"  {len(kept)} syntax-matched variants kept, tree correlation "
              f"{min(v['tree_r'] for v in kept):.2f}-{max(v['tree_r'] for v in kept):.2f}; first three:")
        for v in kept[:3]:
            print("    " + " ".join(v["tokens"]))
        for model, L in ((lex, 0), (comp, last)):
            X = model.embed_words(toks)
            Xbar = np.mean([model.embed_words(v["tokens"]) for v in kept], axis=0)
            out[f"X_L{L}"].append(X)
            out[f"Xbar_L{L}"].append(Xbar)
        out["words"] += toks
        out["sentence"] += [si] * len(toks)

    res = {k: (np.concatenate(v) if k.startswith("X") else np.array(v)) for k, v in out.items()}
    for L, name in ((0, "lexical"), (last, "compositional")):
        X, Xbar = res[f"X_L{L}"], res[f"Xbar_L{L}"]
        res[f"syntax_L{L}"] = Xbar
        res[f"semantic_L{L}"] = X - Xbar
        share = (np.linalg.norm(Xbar, axis=1) ** 2 / np.linalg.norm(X, axis=1) ** 2).mean()
        print(f"\n{name} (layer {L}): {X.shape[0]} words x {X.shape[1]} dims; "
              f"syntactic part carries {100 * share:.0f}% of the embedding's squared norm on average")

    os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
    path = os.path.join(HERE, "output", "demo_embeddings.npz")
    np.savez(path, **res)
    print(f"\nsaved {path}: words, sentence, X_*, Xbar_*, syntax_* (= Xbar), semantic_* (= X - Xbar)")


if __name__ == "__main__":
    main()
