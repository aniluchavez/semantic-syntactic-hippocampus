"""
Port of run_convo_semantic_syntax_embeddings.py (batch01: semantic + syntax-
matched GPT-2-large embeddings) to the Jabberwocky stimulus set.

Jabberwocky/*.xlsx format is simpler than the conversation transcripts: one
word per row (`text` column, already tokenized, no speaker columns - it's a
passive-listening stimulus), sentence-final punctuation attached to the word
(e.g. "word." / "word?"), monotonic onset.

5 of 7 patients (PTYFF_task###, PTYFG_task###, PTYFI_task###, PTYFK_task###,
PTYFP_task###) share the identical 1890-word stimulus text (PTYFK/PTYFP each
differ from the other three at exactly row 271 - some later annotation fix).
PTYFC_task### and PTYFD_task### have genuinely different word sequences
(scattered inserted/deleted blocks, not just truncation) - different session
versions, not timing variants.

Because syntax-matched-variant generation is randomized, running the full
pipeline independently per patient would give the identical stimulus text
different "syntax" embeddings each time. So: compute the embeddings ONCE on
the canonical stimulus (from PTYFF_task###), reuse them for the other 4
shared-text patients (attaching each patient's own onset/offset/Duration by
row index, and excluding row 271 for PTYFK/PTYFP since that word differs from
the canonical text), and run PTYFC/PTYFD independently since their text
genuinely differs.

Output layout under Jabberwocky/SemSynEmbeds/:
  _canonical/                  - the actual batch01 run (npy + word_meta.csv)
  PTYFF_task###/, PTYFG_task###/, PTYFI_task###/, PTYFK_task###/, PTYFP_task###/
                                - symlinked npy + patient-specific word_meta.csv
                                  (canonical embeddings + this patient's own
                                  onset/offset/Duration, row-271 excluded for
                                  FK/FP)
  PTYFC_task###/, PTYFD_task###/ - independent full runs (own text)

Usage:
    cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
    CONDA_PREFIX=/scratch/aniluchavez/miniforge3/envs/gpt2_embed \
    LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" \
    conda run -n gpt2_embed --no-capture-output python3 -u embeddings/run_jabberwocky_embeddings.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_convo_semantic_syntax_embeddings as base

JABBERWOCKY_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/Jabberwocky"
OUT_ROOT = os.path.join(JABBERWOCKY_DIR, "SemSynEmbeds")

XLSX_FILES = {
    "PTYFC_task###":  "PTYFC_task###_jabberwocky.xlsx",
    "PTYFD_task###":  "PTYFD_task###_jabberwocky.xlsx",
    "PTYFF_task###":  "PTYFF_task###_jabberwocky.xlsx",
    "PTYFG_task###":  "PTYFG_task###_jabberwocky.xlsx",
    "PTYFI_task###":  "PTYFI_task###_jabberwocky.xlsx",
    "PTYFK_task###":  "PTYFK_task###_jabberwocky.xlsx",
    "PTYFP_task###": "PTYFP_task###_jabberwocky.xlsx",
}
CANONICAL_PATIENT = "PTYFF_task###"
SHARED_PATIENTS = ["PTYFG_task###", "PTYFI_task###", "PTYFK_task###", "PTYFP_task###"]
INDEPENDENT_PATIENTS = ["PTYFC_task###", "PTYFD_task###"]
# rows where PTYFK/PTYFP's text differs from the canonical (PTYFF) text
KNOWN_TEXT_MISMATCH_ROWS = {"PTYFK_task###": {271}, "PTYFP_task###": {271}}


def load_jabberwocky(xlsx_path):
    df = pd.read_excel(xlsx_path)
    df["onset"] = pd.to_numeric(df["onset"], errors="coerce")
    df = df.dropna(subset=["onset"]).sort_values("onset").reset_index(drop=True)
    col = "text" if "text" in df.columns else "words"
    words = df[col].astype(str).str.strip().tolist()
    return words, df


def segment_sentences_simple(words):
    """Punctuation-only segmentation (no speaker turns - single stream)."""
    sentences = []
    sid = 0
    buf_tokens, buf_src = [], []
    for row_idx, raw in enumerate(words):
        if not raw or raw.lower() == "nan":
            continue
        for tok in base.tokenize_word(raw):
            if base.SENT_FINAL_RE.match(tok):
                if buf_tokens:
                    buf_tokens.append(tok)
                    buf_src.append(row_idx)
                    sentences.append((sid, buf_tokens, buf_src))
                    sid += 1
                    buf_tokens, buf_src = [], []
                continue
            buf_tokens.append(tok)
            buf_src.append(row_idx)
    if buf_tokens:
        sentences.append((sid, buf_tokens, buf_src))
    return sentences


def run_full_pipeline(name, xlsx_path, pool, parser, embedder36, embedder0, out_dir,
                       tag_overrides=None):
    """
    Mirrors base.process_patient's per-sentence loop, no speaker column.

    tag_overrides: optional DataFrame (align_jabberwocky_podcast.py's
    corrected_tags.csv), same row order as the token-emission loop below
    (guaranteed by deterministic tokenization/segmentation on the same input).
    Where tags_corrected=True, the podcast-derived pos/head/rel replace the
    spaCy/supar tags on the nonsense words before variant generation/selection
    - this only affects the syntax-matched-variant embedding (and therefore
    the semantic = orig - syntax residual computed later), not word_original
    itself, which is the GPT-2 embedding of the actual stimulus text and
    doesn't depend on POS/dep tags at all.
    """
    words, df = load_jabberwocky(xlsx_path)
    sentences = segment_sentences_simple(words)
    print(f"[{name}] {len(sentences)} sentences, {sum(len(s[1]) for s in sentences)} tokens")
    os.makedirs(out_dir, exist_ok=True)

    W_orig, W_syn, W_meta = [], [], []
    S_orig, S_syn, S_ids, S_nwords = [], [], [], []
    W_orig0, W_syn0 = [], []
    S_orig0, S_syn0 = [], []

    override_row = 0
    for sid, toks, src in tqdm(sentences, desc=name):
        if not toks:
            continue
        analysis = parser.analyse(toks)

        tags_corrected_flags = [False] * len(toks)
        if tag_overrides is not None:
            for k in range(len(toks)):
                o = tag_overrides.iloc[override_row + k]
                if o["tags_corrected"]:
                    analysis["pos"][k] = o["pos"]
                    analysis["heads"][k] = int(o["head"])
                    analysis["rels"][k] = o["rel"]
                    tags_corrected_flags[k] = True
            override_row += len(toks)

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
        emb_var = np.stack(emb_var_list)
        emb_var0 = np.stack(emb_var0_list)

        W_orig.append(emb_orig); W_syn.append(emb_var.mean(axis=0))
        W_orig0.append(emb_orig0); W_syn0.append(emb_var0.mean(axis=0))

        for k, w in enumerate(toks):
            W_meta.append((w, sid, analysis["pos"][k], analysis["heads"][k],
                            analysis["rels"][k], src[k], tags_corrected_flags[k]))

        S_orig.append(emb_orig.mean(axis=0))
        S_syn.append(emb_var.mean(axis=1).mean(axis=0))
        S_orig0.append(emb_orig0.mean(axis=0))
        S_syn0.append(emb_var0.mean(axis=1).mean(axis=0))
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
    # attach this stimulus file's own onset/offset/Duration by row index
    timing = df[["onset", "offset", "Duration"]].reset_index().rename(columns={"index": "src_word_row"})
    meta_df = meta_df.merge(timing, on="src_word_row", how="left")
    meta_df.to_csv(os.path.join(out_dir, "word_meta.csv"), index_label="row")
    pd.DataFrame({"sentence_id": S_ids, "n_words": S_nwords}).to_csv(
        os.path.join(out_dir, "sentence_meta.csv"), index_label="row")
    print(f"[{name}] done: {len(W_meta)} words, {len(S_ids)} sentences -> {out_dir}")


WORD_NPY_FILES = ["word_original.npy", "word_syntax.npy", "word_original_layer0.npy", "word_syntax_layer0.npy"]
SENT_NPY_FILES = ["sentence_original.npy", "sentence_syntax.npy",
                   "sentence_original_layer0.npy", "sentence_syntax_layer0.npy"]


def attach_shared_patient(name, canonical_dir, out_dir):
    """Reuse canonical embeddings; swap in this patient's own onset/offset/Duration."""
    os.makedirs(out_dir, exist_ok=True)

    canon_meta = pd.read_csv(os.path.join(canonical_dir, "word_meta.csv"))
    canon_meta = canon_meta.drop(columns=["onset", "offset", "Duration"], errors="ignore")

    _, df = load_jabberwocky(os.path.join(JABBERWOCKY_DIR, XLSX_FILES[name]))
    timing = df[["onset", "offset", "Duration"]].reset_index().rename(columns={"index": "src_word_row"})
    meta = canon_meta.merge(timing, on="src_word_row", how="left")

    mismatch_rows = KNOWN_TEXT_MISMATCH_ROWS.get(name, set())
    for fname in SENT_NPY_FILES + ["sentence_meta.csv"]:
        src = os.path.join(canonical_dir, fname)
        dst = os.path.join(out_dir, fname)
        if os.path.exists(dst) or os.path.islink(dst):
            os.remove(dst)
        os.symlink(src, dst)

    if mismatch_rows:
        # word-level npy rows need to drop the same rows as the filtered meta,
        # so symlinking (whole-array reuse) would break row alignment - copy +
        # filter instead.
        keep_mask = (~canon_meta["src_word_row"].isin(mismatch_rows)).values
        for fname in WORD_NPY_FILES:
            arr = np.load(os.path.join(canonical_dir, fname))
            np.save(os.path.join(out_dir, fname), arr[keep_mask])
        before = len(meta)
        meta = meta[~meta["src_word_row"].isin(mismatch_rows)].reset_index(drop=True)
        print(f"[{name}] excluded {before - len(meta)} word(s) at known text-mismatch row(s) {mismatch_rows}"
              f" (word-level npy filtered accordingly; sentence-level npy still symlinked - "
              f"those sentences' aggregate embeddings are computed from the canonical text, "
              f"a 1-word difference in a ~12-word sentence)")
    else:
        for fname in WORD_NPY_FILES:
            src = os.path.join(canonical_dir, fname)
            dst = os.path.join(out_dir, fname)
            if os.path.exists(dst) or os.path.islink(dst):
                os.remove(dst)
            os.symlink(src, dst)

    meta.to_csv(os.path.join(out_dir, "word_meta.csv"), index=False)
    print(f"[{name}] attached own timing to canonical embeddings -> {out_dir} ({len(meta)} words)")


def main():
    print(f"Running on device: {base.DEVICE}")
    parser = base.SyntaxParser()
    pool = base.load_or_build_pool(parser)
    embedder36 = base.GPT2Embedder(layer=base.LAYER)
    embedder0 = base.GPT2Embedder(layer=base.LAYER_EMBED)

    canonical_dir = os.path.join(OUT_ROOT, "_canonical")
    if not os.path.exists(os.path.join(canonical_dir, "word_meta.csv")):
        run_full_pipeline(CANONICAL_PATIENT, os.path.join(JABBERWOCKY_DIR, XLSX_FILES[CANONICAL_PATIENT]),
                           pool, parser, embedder36, embedder0, canonical_dir)
    else:
        print(f"[_canonical] SKIP (already done)")

    ff_dir = os.path.join(OUT_ROOT, CANONICAL_PATIENT)
    attach_shared_patient(CANONICAL_PATIENT, canonical_dir, ff_dir)

    for name in SHARED_PATIENTS:
        out_dir = os.path.join(OUT_ROOT, name)
        if os.path.exists(os.path.join(out_dir, "word_meta.csv")):
            print(f"[{name}] SKIP (already done)")
            continue
        attach_shared_patient(name, canonical_dir, out_dir)

    for name in INDEPENDENT_PATIENTS:
        out_dir = os.path.join(OUT_ROOT, name)
        if os.path.exists(os.path.join(out_dir, "word_meta.csv")):
            print(f"[{name}] SKIP (already done)")
            continue
        run_full_pipeline(name, os.path.join(JABBERWOCKY_DIR, XLSX_FILES[name]),
                           pool, parser, embedder36, embedder0, out_dir)


if __name__ == "__main__":
    main()
