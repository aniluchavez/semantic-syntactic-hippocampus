"""
Rebuilds PTYFC_task### and PTYFD_task###'s Jabberwocky embeddings as a HYBRID
of the canonical stimulus (for the ~95-99.7% of their content that's actually
identical to canonical, once compared with matching tokenization - see
session notes) and fresh independent processing (for the small number of
locally-inserted/deleted/replaced blocks that genuinely differ).

Word-level alignment (difflib SequenceMatcher, canonical Word stream vs each
patient's own tokenized stream) identifies which of the patient's OWN
sentences are entirely covered by an "equal" block AND correspond exactly to
one complete canonical sentence (safe to reuse canonical's embeddings +
corrected tags directly - the best possible correction, since it's literally
the same words) vs which sentences overlap a genuine local difference (must
be freshly parsed/embedded, same as the original independent pipeline).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u embeddings/run_jabberwocky_fcfd_hybrid.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import sys
import difflib
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_jabberwocky_embeddings as J
import run_convo_semantic_syntax_embeddings as base

CANONICAL_DIR = os.path.join(J.OUT_ROOT, "_canonical")
PATIENTS = {
    "PTYFC_task###": "PTYFC_task###_jabberwocky.xlsx",
    "PTYFD_task###": "PTYFD_task###_jabberwocky.xlsx",
}


def build_word_alignment(canon_words, own_flat_words):
    sm = difflib.SequenceMatcher(a=canon_words, b=own_flat_words, autojunk=False)
    own_to_canon = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                own_to_canon[j1 + k] = i1 + k
    return own_to_canon


def classify_sentences(sentences, own_to_canon, canon_meta):
    """
    Returns per-sentence classification: list of dicts with
    {sid, toks, src, reuse (bool), canon_sentence_id (if reuse)}.
    A sentence is reusable iff every token maps to canonical AND the mapped
    canonical rows are contiguous and form exactly one complete canonical
    sentence (same word count, same relative order).
    """
    canon_sent_rowsets = {sid: set(g["row"]) for sid, g in canon_meta.groupby("sentence_id")}
    canon_row_to_sent = dict(zip(canon_meta["row"], canon_meta["sentence_id"]))

    out = []
    flat_idx = 0
    for sid, toks, src in sentences:
        idxs = list(range(flat_idx, flat_idx + len(toks)))
        flat_idx += len(toks)
        canon_rows = [own_to_canon.get(i) for i in idxs]
        reuse = False
        canon_sid = None
        if all(r is not None for r in canon_rows):
            csids = {canon_row_to_sent.get(r) for r in canon_rows}
            if len(csids) == 1:
                csid = next(iter(csids))
                if canon_sent_rowsets.get(csid) == set(canon_rows) and \
                   sorted(canon_rows) == canon_rows:
                    reuse = True
                    canon_sid = csid
        out.append({"sid": sid, "toks": toks, "src": src, "reuse": reuse, "canon_sid": canon_sid})
    return out


def run_hybrid(name, xlsx_path, pool, parser, embedder36, embedder0, out_dir):
    words, df = J.load_jabberwocky(xlsx_path)
    sentences = J.segment_sentences_simple(words)

    canon_meta = pd.read_csv(os.path.join(CANONICAL_DIR, "word_meta.csv"))
    canon_words = canon_meta.sort_values("row")["Word"].astype(str).str.lower().tolist()
    own_flat_words = [t.lower() for _, toks, _ in sentences for t in toks]

    own_to_canon = build_word_alignment(canon_words, own_flat_words)
    classified = classify_sentences(sentences, own_to_canon, canon_meta)
    n_reuse = sum(c["reuse"] for c in classified)
    print(f"[{name}] {len(classified)} sentences: {n_reuse} reusable from canonical, "
          f"{len(classified)-n_reuse} need fresh processing")

    canon_word_orig = np.load(os.path.join(CANONICAL_DIR, "word_original.npy"))
    canon_word_syn = np.load(os.path.join(CANONICAL_DIR, "word_syntax.npy"))
    canon_word_orig0 = np.load(os.path.join(CANONICAL_DIR, "word_original_layer0.npy"))
    canon_word_syn0 = np.load(os.path.join(CANONICAL_DIR, "word_syntax_layer0.npy"))
    canon_row_to_npy_idx = {row: i for i, row in enumerate(canon_meta.sort_values("row")["row"])}
    canon_by_row = canon_meta.set_index("row")

    os.makedirs(out_dir, exist_ok=True)
    W_orig, W_syn, W_meta = [], [], []
    S_orig, S_syn, S_ids, S_nwords = [], [], [], []
    W_orig0, W_syn0 = [], []
    S_orig0, S_syn0 = [], []

    for c in tqdm(classified, desc=name):
        sid, toks, src = c["sid"], c["toks"], c["src"]
        if not toks:
            continue

        if c["reuse"]:
            csid = c["canon_sid"]
            crows = canon_meta[canon_meta["sentence_id"] == csid].sort_values("row")
            npy_idx = [canon_row_to_npy_idx[r] for r in crows["row"]]
            emb_orig = canon_word_orig[npy_idx]
            emb_syn = canon_word_syn[npy_idx]
            emb_orig0 = canon_word_orig0[npy_idx]
            emb_syn0 = canon_word_syn0[npy_idx]
            pos_list = crows["pos"].tolist()
            head_list = crows["head"].tolist()
            rel_list = crows["rel"].tolist()

            W_orig.append(emb_orig); W_syn.append(emb_syn)
            W_orig0.append(emb_orig0); W_syn0.append(emb_syn0)
            for k, w in enumerate(toks):
                W_meta.append((w, sid, pos_list[k], head_list[k], rel_list[k], src[k], True))
            S_orig.append(emb_orig.mean(axis=0)); S_syn.append(emb_syn.mean(axis=0))
            S_orig0.append(emb_orig0.mean(axis=0)); S_syn0.append(emb_syn0.mean(axis=0))
        else:
            analysis = parser.analyse(toks)
            emb_orig = embedder36.embed_words(toks)
            emb_orig0 = embedder0.embed_words(toks)
            variants = base.generate_variants(analysis, pool, base.K_PRIME)
            kept = base.select_variants(parser, analysis, variants, base.K_FINAL)
            if not kept:
                kept = [{"tokens": toks, "pos": analysis["pos"], "heads": analysis["heads"],
                          "rels": analysis["rels"], "tree_r": 1.0}]
            emb_var_list, emb_var0_list = [], []
            for v in kept:
                emb_var_list.append(embedder36.embed_words(v["tokens"]))
                emb_var0_list.append(embedder0.embed_words(v["tokens"]))
            emb_var = np.stack(emb_var_list); emb_var0 = np.stack(emb_var0_list)

            W_orig.append(emb_orig); W_syn.append(emb_var.mean(axis=0))
            W_orig0.append(emb_orig0); W_syn0.append(emb_var0.mean(axis=0))
            for k, w in enumerate(toks):
                W_meta.append((w, sid, analysis["pos"][k], analysis["heads"][k],
                                analysis["rels"][k], src[k], False))
            S_orig.append(emb_orig.mean(axis=0)); S_syn.append(emb_var.mean(axis=1).mean(axis=0))
            S_orig0.append(emb_orig0.mean(axis=0)); S_syn0.append(emb_var0.mean(axis=1).mean(axis=0))

        S_ids.append(sid); S_nwords.append(len(toks))

    np.save(os.path.join(out_dir, "word_original.npy"), np.concatenate(W_orig, 0))
    np.save(os.path.join(out_dir, "word_syntax.npy"), np.concatenate(W_syn, 0))
    np.save(os.path.join(out_dir, "sentence_original.npy"), np.stack(S_orig, 0))
    np.save(os.path.join(out_dir, "sentence_syntax.npy"), np.stack(S_syn, 0))
    np.save(os.path.join(out_dir, "word_original_layer0.npy"), np.concatenate(W_orig0, 0))
    np.save(os.path.join(out_dir, "word_syntax_layer0.npy"), np.concatenate(W_syn0, 0))
    np.save(os.path.join(out_dir, "sentence_original_layer0.npy"), np.stack(S_orig0, 0))
    np.save(os.path.join(out_dir, "sentence_syntax_layer0.npy"), np.stack(S_syn0, 0))

    meta_cols = ["Word", "sentence_id", "pos", "head", "rel", "src_word_row", "tags_corrected"]
    meta_df = pd.DataFrame(W_meta, columns=meta_cols)
    timing = df[["onset", "offset", "Duration"]].reset_index().rename(columns={"index": "src_word_row"})
    meta_df = meta_df.merge(timing, on="src_word_row", how="left")
    meta_df.to_csv(os.path.join(out_dir, "word_meta.csv"), index_label="row")
    pd.DataFrame({"sentence_id": S_ids, "n_words": S_nwords}).to_csv(
        os.path.join(out_dir, "sentence_meta.csv"), index_label="row")
    print(f"[{name}] done: {len(W_meta)} words ({meta_df['tags_corrected'].sum()} reused from canonical), "
          f"{len(S_ids)} sentences -> {out_dir}")


def main():
    print(f"Running on device: {base.DEVICE}")
    parser = base.SyntaxParser()
    pool = base.load_or_build_pool(parser)
    embedder36 = base.GPT2Embedder(layer=base.LAYER)
    embedder0 = base.GPT2Embedder(layer=base.LAYER_EMBED)

    for name, xlsx in PATIENTS.items():
        out_dir = os.path.join(J.OUT_ROOT, name)
        run_hybrid(name, os.path.join(J.JABBERWOCKY_DIR, xlsx), pool, parser, embedder36, embedder0, out_dir)


if __name__ == "__main__":
    main()
