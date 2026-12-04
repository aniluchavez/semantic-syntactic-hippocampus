"""
Scoped check: are syntax-matched-variant tree-correlation scores (tree_r)
systematically lower for Jabberwocky than for the podcast? This would
support the hypothesis that nonsense words are harder to POS/dependency-tag
correctly (no normal lexical cues), making the syntax-matched variant set a
worse match to the target's true syntactic structure, and potentially
leaving residual syntactic structure in the "semantic" (residualized)
embeddings for Jabberwocky.

Reuses each dataset's own actual pipeline (own SyntaxParser class, own
cached vocab pool, own K_PRIME/K_FINAL/MIN_TREE_R) on a sample of sentences
from each stimulus, calling the real generate_variants -> select_variants
functions, and compares the resulting tree_r distributions.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u embeddings/check_tree_r_podcast_vs_jabberwocky.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import sys
import json
import random
import numpy as np
import pandas as pd

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
sys.path.insert(0, os.path.join(PROJECT_ROOT, "get_semantic_syntactic_embeddings"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "ConvoData"))

import batch01_podcast_no_benepar as podcast_mod
import run_jabberwocky_embeddings as jw_mod
base = jw_mod.base  # run_convo_semantic_syntax_embeddings

N_SAMPLE_SENTENCES = 40
SEED = 1


def load_pool(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {eval(k): v for k, v in raw.items()}


def sample_podcast_sentences(n):
    narr = podcast_mod.load_narratives(os.path.join(PROJECT_ROOT, podcast_mod.EXCEL_PATH))
    toks_only = [toks for (sid, toks, src) in narr]
    rng = random.Random(SEED)
    return rng.sample(toks_only, min(n, len(toks_only)))


def sample_jabberwocky_sentences(n):
    xlsx_path = os.path.join(PROJECT_ROOT, "Jabberwocky", jw_mod.XLSX_FILES[jw_mod.CANONICAL_PATIENT])
    words, df = jw_mod.load_jabberwocky(xlsx_path)
    sentences = jw_mod.segment_sentences_simple(words)
    toks_only = [toks for (sid, toks, src) in sentences]
    rng = random.Random(SEED)
    return rng.sample(toks_only, min(n, len(toks_only)))


def run_sample(name, sentences, pool, parser_cls, generate_variants, select_variants):
    parser = parser_cls()
    kept_r_all, scored_r_all = [], []
    n_used = 0
    for toks in sentences:
        if len(toks) < 3:
            continue
        try:
            analysis = parser.analyse(toks)
            variants = generate_variants(analysis, pool, base.K_PRIME)
            kept = select_variants(parser, analysis, variants, base.K_FINAL)
        except Exception as e:
            print(f"  [{name}] skip (len={len(toks)}): {e}")
            continue
        if not kept:
            continue
        rs = [v["tree_r"] for v in kept]
        kept_r_all.extend(rs)
        n_used += 1
        print(f"  [{name}] sentence len={len(toks)}: {len(kept)} kept, "
              f"mean tree_r={np.mean(rs):.3f}, max={max(rs):.3f}")
    return np.array(kept_r_all), n_used


def main():
    print("=== loading pools ===")
    podcast_pool = load_pool(os.path.join(PROJECT_ROOT, "vocab_pool_cache.json"))
    jw_pool = load_pool(base.POOL_CACHE_PATH)
    print(f"podcast pool: {len(podcast_pool)} keys, jabberwocky pool: {len(jw_pool)} keys")

    print("=== sampling sentences ===")
    podcast_sents = sample_podcast_sentences(N_SAMPLE_SENTENCES)
    jw_sents = sample_jabberwocky_sentences(N_SAMPLE_SENTENCES)
    print(f"podcast: {len(podcast_sents)} sentences sampled, jabberwocky: {len(jw_sents)} sentences sampled")

    print("\n=== podcast: running own pipeline (own SyntaxParser, own pool) ===")
    podcast_r, n1 = run_sample("podcast", podcast_sents, podcast_pool,
                                podcast_mod.SyntaxParser, podcast_mod.generate_variants, podcast_mod.select_variants)

    print("\n=== jabberwocky: running own pipeline (own SyntaxParser, own pool) ===")
    jw_r, n2 = run_sample("jabberwocky", jw_sents, jw_pool,
                           base.SyntaxParser, base.generate_variants, base.select_variants)

    from scipy.stats import mannwhitneyu
    print("\n=== summary (kept, top-K_FINAL variants per sentence) ===")
    print(f"podcast:     n_sentences_used={n1}  n_variants={len(podcast_r)}  "
          f"mean={podcast_r.mean():.4f}  median={np.median(podcast_r):.4f}  std={podcast_r.std():.4f}")
    print(f"jabberwocky: n_sentences_used={n2}  n_variants={len(jw_r)}  "
          f"mean={jw_r.mean():.4f}  median={np.median(jw_r):.4f}  std={jw_r.std():.4f}")
    stat, p = mannwhitneyu(podcast_r, jw_r)
    print(f"Mann-Whitney U: U={stat:.1f}  p={p:.6f}")

    n1, n2 = len(podcast_r), len(jw_r)
    pooled_sd = np.sqrt(((n1 - 1) * podcast_r.var(ddof=1) + (n2 - 1) * jw_r.var(ddof=1)) / (n1 + n2 - 2))
    cohens_d = (podcast_r.mean() - jw_r.mean()) / pooled_sd
    print(f"Cohen's d (podcast - jabberwocky): {cohens_d:.4f}")

    import pickle
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tree_r_comparison.pkl"), "wb") as f:
        pickle.dump({"podcast_r": podcast_r, "jw_r": jw_r}, f)


if __name__ == "__main__":
    main()
