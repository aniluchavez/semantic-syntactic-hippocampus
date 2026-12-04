"""
Port of ../get_semantic_syntactic_embeddings/batch01_semantic_syntax5_gpt2large.py to real conversation transcripts
in /scratch/aniluchavez/ConvoDATAS.

Differences from the original narrative-sentence version:
  - Corpus comes from ConvoDATAS/Transcripts/*.xlsx (real patient conversations),
    one run per patient, instead of word_sentence_for_Shaonan.xlsx.
  - Sentence boundaries are derived from punctuation in CollapsedWord (which
    keeps punctuation attached), split additionally on speaker-turn changes.
  - Dependency parsing uses supar's biaffine-dep-en (same as original) but POS
    tagging + dependency parsing are used for the variant-selection tree_corr
    step only; benepar constituency parsing is NOT run here (incompatible
    with this env's transformers version). Complexity/node-count metrics that
    depended on it are produced separately by benepar_complexity_metrics.py
    in an isolated conda env (benepar_parse) and are optional.
  - Vocab substitution pool is built from wiki_text.txt only (not from the
    conversation transcripts themselves), to avoid writing patient words into
    a shared pool-cache file.

Outputs per patient, under /scratch/aniluchavez/ConvoDATAS/SemSynEmbeds/{patient_ID}/:
  word_original.npy / word_syntax.npy                 (GPT-2-large layer 36)
  word_original_layer0.npy / word_syntax_layer0.npy   (GPT-2-large layer 0)
  sentence_original.npy / sentence_syntax.npy
  sentence_original_layer0.npy / sentence_syntax_layer0.npy
  word_meta.csv   (Word, sentence_id, pos, head, rel, src_word_row, speaker)
  sentence_meta.csv (sentence_id, n_words)

Usage (run from this directory, gpt2_embed conda env, with the conda-env lib
dir prepended to LD_LIBRARY_PATH so supar's sqlite3/libicu chain resolves):

    cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
    CONDA_PREFIX=/scratch/aniluchavez/miniforge3/envs/gpt2_embed \
    LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" \
    conda run -n gpt2_embed --no-capture-output python3 -u \
        run_convo_semantic_syntax_embeddings.py --patients PTYEU_task### --limit_sentences 20
"""
import os
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import re
import json
import argparse
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import torch
import spacy
from spacy.tokens import Doc
from transformers import AutoTokenizer, AutoModel
from supar import Parser
from tqdm import tqdm

# Old supar checkpoints were saved before torch's weights_only default flipped
# to True in 2.6; the source (official yzhangcs/parser release) is trusted.
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load(*args, **kwargs)
torch.load = _patched_load

# ----------------------------- CONFIG -----------------------------
PROJECT_ROOT   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WIKI_TXT_PATH  = os.path.join(PROJECT_ROOT, "wiki_text.txt")
POOL_CACHE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "convo_vocab_pool_cache.json")

TRANSCRIPT_DIR  = "/scratch/aniluchavez/ConvoDATAS/Transcripts"
BERTEMBEDS_DIR  = "/scratch/aniluchavez/ConvoDATAS/BERTEmbeds"
OUT_ROOT        = "/scratch/aniluchavez/ConvoDATAS/SemSynEmbeds"

ALL_PATIENTS = [
    "PTYEU_task###", "PTYEV_task###", "PTYEY_task###", "PTYEZ_task###",
    "PTYFA_task###",  "PTYFC_task###", "PTYFF_task###", "PTYFG_task###",
    "PTYFI_task###",  "PTYFK_task###", "PTYFM_task###", "PTYFP_task###",
    "PTYFR_task###",  "PTYFS_task###", "PTYFU_task###",
]

LAYER       = 36
LAYER_EMBED = 0
K_FINAL     = 10
K_PRIME     = 300
MATCH_MORPH = True
MIN_TREE_R  = 0.90
SEED        = 0
MAX_WIKI_SENTS = 12000

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

SUPAR_BATCH = 512
BENEPAR_MODEL_UNUSED = None  # constituency parsing not run in this env
rng = np.random.default_rng(SEED)

SENT_FINAL_RE = re.compile(r"^[.!?]+$")

# ----------------------------- HELPERS (unchanged from batch01) -----------------------------
def split_affix(word):
    m = re.match(r'^(\W*)(.*?)(\W*)$', word, re.UNICODE)
    return m.group(1), m.group(2), m.group(3)

def tokenize_word(word):
    pre, core, suf = split_affix(word)
    out = []
    out.extend(list(pre))
    if core:
        out.append(core)
    out.extend(list(suf))
    return [t for t in out if t != ""]

def match_case(template, word):
    return word.capitalize() if template[:1].isupper() else word

def pool_key(pos, dep, morph):
    return (pos, morph, dep) if MATCH_MORPH else (pos, dep)

def build_adj(heads):
    adj = defaultdict(list)
    for i, h in enumerate(heads):
        child = i + 1
        adj[child].append(h)
        adj[h].append(child)
    return adj

def tree_distances(heads):
    n = len(heads)
    adj = build_adj(heads)
    D = np.zeros((n, n))
    for s in range(1, n + 1):
        dist = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        for t in range(1, n + 1):
            D[s - 1, t - 1] = dist.get(t, n)
    return D

def tree_corr(D1, D2):
    if D1.shape != D2.shape or D1.shape[0] < 3:
        return -1.0
    iu = np.triu_indices_from(D1, k=1)
    a, b = D1[iu], D2[iu]
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])

# ----------------------------- SYNTAX PARSER (POS + dependency only; no benepar) -----------------------------
class SyntaxParser:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_lg", disable=["parser", "lemmatizer", "ner"])
        self.nlp.max_length = 300000000
        if "sentencizer" not in self.nlp.pipe_names:
            self.nlp.add_pipe("sentencizer")
        self.dep = Parser.load("biaffine-dep-en")
        self._tag_pipes = list(self.nlp.pipeline)

    def spacy_tag_batch(self, list_of_tokens):
        docs = [Doc(self.nlp.vocab, words=t) for t in list_of_tokens]
        for name, proc in self._tag_pipes:
            docs = list(proc.pipe(docs, batch_size=256))
        return [([t.pos_ for t in d], [str(t.morph) for t in d]) for d in docs]

    def spacy_tag(self, tokens):
        return self.spacy_tag_batch([tokens])[0]

    def dep_parse_batch(self, list_of_tokens):
        ds = self.dep.predict(list_of_tokens, verbose=False)
        heads_all, rels_all = [], []
        for sent in ds.sentences:
            heads_all.append(list(sent.arcs))
            rels_all.append(list(sent.rels))
        return heads_all, rels_all

    def analyse(self, tokens):
        pos, morph = self.spacy_tag(tokens)
        heads, rels = self.dep_parse_batch([tokens])
        return {"tokens": tokens, "pos": pos, "morph": morph,
                "heads": heads[0], "rels": rels[0]}

# ----------------------------- VOCAB POOL (wiki-only, unchanged mechanics) -----------------------------
def load_wiki_sentences(parser, path):
    if path is None or not os.path.exists(path):
        return []
    split_pat = re.compile(r'[.!?]')
    max_line_chars = 1_000_000
    chunk_buffer = []
    batch_nlp_size = 256
    early_stop_threshold = int(MAX_WIKI_SENTS * 1.2)
    sents = []

    print(f"Loading wiki pool corpus from {path} (target {MAX_WIKI_SENTS} sentences)")
    with open(path, encoding="utf-8", errors="ignore") as f:
        for raw_line in tqdm(f, desc="Reading wiki lines"):
            line = raw_line.strip()
            if not line or len(line) > max_line_chars:
                continue
            for chunk in split_pat.split(line):
                chunk = chunk.strip()
                if 15 <= len(chunk) <= 50000:
                    chunk_buffer.append(chunk)
                if len(chunk_buffer) >= batch_nlp_size:
                    for doc in parser.nlp.pipe(chunk_buffer, batch_size=batch_nlp_size):
                        for sent in doc.sents:
                            tokens = [t.text for t in sent if not t.is_space]
                            if 3 <= len(tokens) <= 60:
                                sents.append(tokens)
                                if len(sents) >= early_stop_threshold:
                                    chunk_buffer.clear()
                                    f.close()
                                    return _sample(sents)
                    chunk_buffer.clear()
        if chunk_buffer:
            for doc in parser.nlp.pipe(chunk_buffer, batch_size=batch_nlp_size):
                for sent in doc.sents:
                    tokens = [t.text for t in sent if not t.is_space]
                    if 3 <= len(tokens) <= 60:
                        sents.append(tokens)
                        if len(sents) >= early_stop_threshold:
                            return _sample(sents)
    return _sample(sents)

def _sample(sents):
    rng.shuffle(sents)
    if len(sents) > MAX_WIKI_SENTS:
        sents = sents[:MAX_WIKI_SENTS]
    print(f"Wiki pool corpus: {len(sents)} sentences sampled")
    return sents

def build_pool(parser, corpus_sentences):
    pool = defaultdict(set)
    light_nlp = spacy.load("en_core_web_lg", disable=["parser", "lemmatizer", "ner"])
    light_nlp.max_length = 300000000
    if "sentencizer" not in light_nlp.pipe_names:
        light_nlp.add_pipe("sentencizer")
    light_tag_pipes = list(light_nlp.pipeline)

    def light_spacy_tag_batch(list_tokens):
        docs = [Doc(light_nlp.vocab, words=t) for t in list_tokens]
        for _, proc in light_tag_pipes:
            docs = list(proc.pipe(docs, batch_size=256))
        return [([t.pos_ for t in d], [str(t.morph) for t in d]) for d in docs]

    for i in tqdm(range(0, len(corpus_sentences), SUPAR_BATCH), desc="Building pool"):
        batch = corpus_sentences[i:i + SUPAR_BATCH]
        _, rels_b = parser.dep_parse_batch(batch)
        tags_b = light_spacy_tag_batch(batch)
        for toks, rels, (pos, morph) in zip(batch, rels_b, tags_b):
            for w, p, m, d in zip(toks, pos, morph, rels):
                _, core, _ = split_affix(w)
                if core.isalpha():
                    pool[pool_key(p, d, m)].add(core.lower())

    print(f"Vocab pool groups: {len(pool)}")
    return {k: sorted(v) for k, v in pool.items()}

def load_or_build_pool(parser):
    if os.path.exists(POOL_CACHE_PATH):
        print(f"Loading cached vocab pool from {POOL_CACHE_PATH}")
        with open(POOL_CACHE_PATH, "r", encoding="utf-8") as f:
            raw_pool = json.load(f)
        return {eval(k): v for k, v in raw_pool.items()}
    wiki_sents = load_wiki_sentences(parser, WIKI_TXT_PATH)
    pool = build_pool(parser, wiki_sents)
    with open(POOL_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in pool.items()}, f, indent=1)
    print(f"Vocab pool saved to {POOL_CACHE_PATH}")
    return pool

# ----------------------------- VARIANT GENERATE & SELECT (unchanged) -----------------------------
def generate_variants(analysis, pool, k_prime):
    toks, pos, morph, rels = analysis["tokens"], analysis["pos"], analysis["morph"], analysis["rels"]
    variants = []
    for _ in range(k_prime):
        new = list(toks)
        for i, (w, p, m, d) in enumerate(zip(toks, pos, morph, rels)):
            pre, core, suf = split_affix(w)
            cands = pool.get(pool_key(p, d, m), [])
            if core.isalpha() and len(cands) > 1:
                repl = cands[rng.integers(len(cands))]
                new[i] = pre + match_case(core, repl) + suf
        variants.append(new)
    return variants

def select_variants(parser, analysis, variants, k_final):
    target_pos = analysis["pos"]
    target_tok = analysis["tokens"]
    target_D = tree_distances(analysis["heads"])
    cand = [v for v in variants if len(v) == len(target_tok) and v != target_tok]
    if not cand:
        return []
    scored = []
    for i in range(0, len(cand), SUPAR_BATCH):
        batch = cand[i:i + SUPAR_BATCH]
        heads_b, rels_b = parser.dep_parse_batch(batch)
        tags_b = parser.spacy_tag_batch(batch)
        for toks, heads, rels, (pos, _) in zip(batch, heads_b, rels_b, tags_b):
            if pos != target_pos:
                continue
            r = tree_corr(target_D, tree_distances(heads))
            scored.append({"tokens": toks, "pos": pos, "heads": heads, "rels": rels, "tree_r": r})
    if not scored:
        return []
    scored.sort(key=lambda x: x["tree_r"], reverse=True)
    kept = [s for s in scored if s["tree_r"] >= MIN_TREE_R][:k_final]
    if len(kept) < k_final:
        kept = scored[:k_final]
    return kept

# ----------------------------- GPT2 EMBEDDER (unchanged) -----------------------------
class GPT2Embedder:
    def __init__(self, layer, device=DEVICE):
        self.layer = layer
        self.device = device
        self.tok = AutoTokenizer.from_pretrained("gpt2-large", add_prefix_space=True)
        self.model = AutoModel.from_pretrained("gpt2-large", output_hidden_states=True).to(self.device).eval()
        self.tok.pad_token = self.tok.eos_token

    @torch.no_grad()
    def embed_words(self, tokens):
        seq_len = len(tokens)
        if seq_len == 0:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
        enc = self.tok(tokens, is_split_into_words=True, return_tensors="pt",
                        truncation=True, max_length=1024).to(self.device)
        out = self.model(**enc)
        layer_hidden = out.hidden_states[self.layer]
        wid = enc.word_ids(0)
        hidden_dim = layer_hidden.size(-1)
        vecs = []
        for wi in range(seq_len):
            sub = [j for j, w in enumerate(wid) if w == wi]
            if sub:
                vec = layer_hidden[0, sub].mean(dim=0)
            else:
                vec = torch.zeros(hidden_dim, device=self.device)
            vecs.append(vec)
        vecs = torch.stack(vecs, dim=0).float()
        vecs = torch.nn.functional.normalize(vecs, p=2, dim=-1)
        return vecs.cpu().numpy()

# ----------------------------- REAL-TRANSCRIPT LOADING -----------------------------
def find_transcript_path(pid):
    candidates = [
        os.path.join(TRANSCRIPT_DIR, f"{pid}_filtered_used_rows_withNP_withClusterIDNew.xlsx"),
        os.path.join(BERTEMBEDS_DIR, f"{pid}_words_english_only",
                      f"{pid}_filtered_used_rows_withNP_withClusterIDNew.xlsx"),
        os.path.join(BERTEMBEDS_DIR, f"{pid}_words_english_only",
                      f"{pid}_filtered_used_rows_withNP_withClusterID.xlsx"),
    ]
    return next((c for c in candidates if os.path.exists(c)), None)

def load_transcript_words(pid):
    """Returns list of (raw_word_with_punct, speaker_col) in temporal order, or None."""
    path = find_transcript_path(pid)
    if path is None:
        return None
    xl = pd.ExcelFile(path)
    sheet = "Sheet1" if "Sheet1" in xl.sheet_names else xl.sheet_names[0]
    df = xl.parse(sheet, keep_default_na=False)
    df["onset"] = pd.to_numeric(df["onset"], errors="coerce")
    df = df.dropna(subset=["onset"]).sort_values("onset").reset_index(drop=True)
    speaker_cols = sorted([c for c in df.columns if c.lower().startswith("speaker")])

    if "CollapsedWord" not in df.columns:
        def _collapsed(row):
            for c in speaker_cols:
                v = str(row[c]).strip()
                if v not in ("", "nan", "xxx"):
                    return v
            return ""
        df["CollapsedWord"] = df.apply(_collapsed, axis=1)

    def _speaker(row):
        for c in speaker_cols:
            v = str(row[c]).strip()
            if v not in ("", "nan", "xxx"):
                return c
        return "unknown"
    speakers = df.apply(_speaker, axis=1).tolist()
    words = df["CollapsedWord"].astype(str).str.strip().tolist()
    return list(zip(words, speakers))

def segment_sentences(word_speaker_pairs):
    """
    Splits the word stream into sentences on sentence-final punctuation tokens
    (produced by tokenize_word) and on speaker-turn changes.
    Returns list of (sentence_id, tokens, src_rows, speaker).
    """
    sentences = []
    sid = 0
    buf_tokens, buf_src = [], []
    buf_speaker = None
    turn_speaker = None
    for row_idx, (raw, spk) in enumerate(word_speaker_pairs):
        if not raw:
            continue
        if turn_speaker is not None and spk != turn_speaker and buf_tokens:
            sentences.append((sid, buf_tokens, buf_src, buf_speaker))
            sid += 1
            buf_tokens, buf_src = [], []
        turn_speaker = spk
        for tok in tokenize_word(raw):
            if SENT_FINAL_RE.match(tok):
                if buf_tokens:
                    buf_tokens.append(tok)
                    buf_src.append(row_idx)
                    buf_speaker = spk
                    sentences.append((sid, buf_tokens, buf_src, buf_speaker))
                    sid += 1
                    buf_tokens, buf_src = [], []
                continue
            buf_tokens.append(tok)
            buf_src.append(row_idx)
            buf_speaker = spk
    if buf_tokens:
        sentences.append((sid, buf_tokens, buf_src, buf_speaker))
    return sentences

# ----------------------------- PER-PATIENT PIPELINE -----------------------------
def process_patient(pid, pool, parser, embedder36, embedder0, limit_sentences=None,
                     overwrite=False, tokens_only=False):
    """
    tokens_only=True skips GPT-2 embedding entirely and instead dumps, per
    sentence, the original tokens + the exact kept syntax-variant token lists
    to sentence_tokens.jsonl. Variant selection happens before any embedding
    call and depends only on the seeded RNG + supar's dependency parse (no
    randomness downstream of embedding), so this reproduces byte-identical
    kept variants to a prior full run over the same sentences - used to
    backfill benepar constituency inputs for patients already embedded,
    without re-running the expensive GPT-2 forward passes.
    """
    out_dir = os.path.join(OUT_ROOT, pid)
    done_marker = os.path.join(out_dir, "sentence_tokens.jsonl" if tokens_only else "sentence_meta.csv")
    if os.path.exists(done_marker) and not overwrite:
        print(f"[{pid}] SKIP (already done)")
        return

    pairs = load_transcript_words(pid)
    if pairs is None:
        print(f"[{pid}] SKIP - transcript not found")
        return

    sentences = segment_sentences(pairs)
    if limit_sentences:
        sentences = sentences[:limit_sentences]
    n_tokens = sum(len(s[1]) for s in sentences)
    print(f"[{pid}] {len(sentences)} sentences, {n_tokens} tokens")

    os.makedirs(out_dir, exist_ok=True)

    if tokens_only:
        f_tok = open(os.path.join(out_dir, "sentence_tokens.jsonl"), "w", encoding="utf-8")
    else:
        W_orig, W_syn, W_meta = [], [], []
        S_orig, S_syn, S_ids, S_nwords = [], [], [], []
        W_orig0, W_syn0 = [], []
        S_orig0, S_syn0 = [], []

    for sid, toks, src, speaker in tqdm(sentences, desc=pid):
        if not toks:
            continue
        analysis = parser.analyse(toks)

        variants = generate_variants(analysis, pool, K_PRIME)
        kept = select_variants(parser, analysis, variants, K_FINAL)
        if not kept:
            kept = [{"tokens": toks, "pos": analysis["pos"], "heads": analysis["heads"],
                      "rels": analysis["rels"], "tree_r": 1.0}]

        if tokens_only:
            f_tok.write(json.dumps({
                "sentence_id": sid,
                "orig_tokens": toks,
                "variant_tokens": [v["tokens"] for v in kept],
            }) + "\n")
            continue

        emb_orig = embedder36.embed_words(toks)
        emb_orig0 = embedder0.embed_words(toks)

        emb_var_list, emb_var0_list = [], []
        for v in kept:
            emb_var_list.append(embedder36.embed_words(v["tokens"]))
            emb_var0_list.append(embedder0.embed_words(v["tokens"]))
        emb_var = np.stack(emb_var_list)
        emb_var0 = np.stack(emb_var0_list)

        W_orig.append(emb_orig)
        W_syn.append(emb_var.mean(axis=0))
        W_orig0.append(emb_orig0)
        W_syn0.append(emb_var0.mean(axis=0))

        for k, w in enumerate(toks):
            W_meta.append((w, sid, analysis["pos"][k], analysis["heads"][k],
                            analysis["rels"][k], src[k], speaker))

        S_orig.append(emb_orig.mean(axis=0))
        S_syn.append(emb_var.mean(axis=1).mean(axis=0))
        S_orig0.append(emb_orig0.mean(axis=0))
        S_syn0.append(emb_var0.mean(axis=1).mean(axis=0))
        S_ids.append(sid)
        S_nwords.append(len(toks))

    if tokens_only:
        f_tok.close()
        print(f"[{pid}] tokens dumped -> {os.path.join(out_dir, 'sentence_tokens.jsonl')}")
        return

    if not S_ids:
        print(f"[{pid}] no sentences produced, skipping save")
        return

    np.save(os.path.join(out_dir, "word_original.npy"), np.concatenate(W_orig, 0))
    np.save(os.path.join(out_dir, "word_syntax.npy"), np.concatenate(W_syn, 0))
    np.save(os.path.join(out_dir, "sentence_original.npy"), np.stack(S_orig, 0))
    np.save(os.path.join(out_dir, "sentence_syntax.npy"), np.stack(S_syn, 0))
    np.save(os.path.join(out_dir, "word_original_layer0.npy"), np.concatenate(W_orig0, 0))
    np.save(os.path.join(out_dir, "word_syntax_layer0.npy"), np.concatenate(W_syn0, 0))
    np.save(os.path.join(out_dir, "sentence_original_layer0.npy"), np.stack(S_orig0, 0))
    np.save(os.path.join(out_dir, "sentence_syntax_layer0.npy"), np.stack(S_syn0, 0))

    meta_cols = ["Word", "sentence_id", "pos", "head", "rel", "src_word_row", "speaker"]
    pd.DataFrame(W_meta, columns=meta_cols).to_csv(os.path.join(out_dir, "word_meta.csv"), index_label="row")
    pd.DataFrame({"sentence_id": S_ids, "n_words": S_nwords}).to_csv(
        os.path.join(out_dir, "sentence_meta.csv"), index_label="row")

    print(f"[{pid}] done: {len(W_meta)} words, {len(S_ids)} sentences -> {out_dir}")

# ----------------------------- MAIN -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=str, default=None,
                     help="Comma-separated patient_IDs; all 15 if omitted")
    ap.add_argument("--limit_sentences", type=int, default=None,
                     help="Truncate each patient to first N sentences (testing only)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--tokens_only", action="store_true",
                     help="Skip GPT-2 embedding; only dump original+kept-variant "
                          "tokens per sentence to sentence_tokens.jsonl (fast; "
                          "reproduces identical variants to a prior full run).")
    args = ap.parse_args()

    patients = args.patients.split(",") if args.patients else ALL_PATIENTS

    print(f"Running on device: {DEVICE}")
    parser = SyntaxParser()
    pool = load_or_build_pool(parser)

    if args.tokens_only:
        embedder36 = embedder0 = None
    else:
        embedder36 = GPT2Embedder(layer=LAYER)
        embedder0 = GPT2Embedder(layer=LAYER_EMBED)

    for pid in patients:
        process_patient(pid, pool, parser, embedder36, embedder0,
                         limit_sentences=args.limit_sentences, overwrite=args.overwrite,
                         tokens_only=args.tokens_only)

if __name__ == "__main__":
    main()
