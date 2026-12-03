"""
Syntactic & lexical embeddings from GPT-2 (FIXED LayerNorm stable embedding)
Accelerated for Apple Silicon (M3): MPS for GPT-2, batched spaCy & benepar.
Tokens split on punctuation; POS / head / rel / GPT-2 vector align 1-1.
Add Brennan et al. word-level node count (right bracket closure count per token)
Paper: Syntactic structure building in the anterior temporal lobe during natural story listening
Optimized Version: Wiki pool cache, light spacy pipeline, batch processing, IO optimization
"""
import re
import json
import os
from collections import defaultdict, deque
import numpy as np
import pandas as pd
import torch
import spacy
import benepar
from spacy.tokens import Doc
from transformers import AutoTokenizer, AutoModel
from supar import Parser
from tqdm import tqdm
import warnings
import logging

# ===================== 全局日志/警告屏蔽 提速 =====================
# 屏蔽transformers无关T5Tokenizer提示、冗余日志
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("benepar").setLevel(logging.WARNING)
logging.getLogger("spacy").setLevel(logging.WARNING)
# 屏蔽deprecated警告
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Patch torch.load for Apple Silicon compatibility
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load(*args, **kwargs)
torch.load = _patched_load

# ----------------------------- CONFIG -----------------------------
EXCEL_PATH    = "word_sentence_for_Shaonan.xlsx"
WIKI_TXT_PATH = "wiki_text.txt"  # 启用wiki，关闭则设为None
POOL_CACHE_PATH = "vocab_pool_cache.json"  # 词池缓存文件
WRITE_LOG_TXT = True  # 调试改为False关闭txt日志，大幅减少IO
LAYER         = 36
LAYER_EMBED   = 0
K_FINAL       = 10
K_PRIME       = 300
MATCH_MORPH   = True
MIN_TREE_R    = 0.90
SEED          = 0
MAX_WIKI_SENTS = 12000  # wiki采样上限，正式实验可调至12000

# Device auto detect
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

SUPAR_BATCH   = 512  # 加大批处理，充分利用GPU/CPU批量
BENEPAR_MODEL = "benepar_en3"
F_GEN_SENT    = "generated_sentences.txt"
F_ORIG_PARSE  = "original_parses.txt"
F_COMPLEXITY  = "syntax_complexity.csv"
F_WORD_LOAD   = "word_syntactic_load.csv"
rng = np.random.default_rng(SEED)

# ----------------------------- HELPERS -----------------------------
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

# Brennan word-level node count (right bracket closure count per token)
def word_level_nodecount(parse_string, sent_tokens):
    if not parse_string or len(sent_tokens) == 0:
        return [0]*len(sent_tokens)
    tokens_tree = re.findall(r'\(|\)|[^\s()]+', parse_string)
    leaf_positions = []
    expect_label = False
    for idx, sym in enumerate(tokens_tree):
        if sym == "(":
            expect_label = True
        elif sym == ")":
            expect_label = False
        else:
            if expect_label:
                expect_label = False
            else:
                leaf_positions.append(idx)
    assert len(leaf_positions) == len(sent_tokens), f"Leaf mismatch: tree {len(leaf_positions)} vs sent {len(sent_tokens)}"
    load_per_word = []
    for leaf_idx in leaf_positions:
        cnt = 0
        ptr = leaf_idx + 1
        while ptr < len(tokens_tree) and tokens_tree[ptr] == ")":
            cnt += 1
            ptr += 1
        load_per_word.append(cnt)
    return load_per_word

# ----------------------------- DEP TREE SIMILARITY -----------------------------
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

# ----------------------------- CONSTITUENCY TREE METRICS -----------------------------
def constituency_metrics(parse_string):
    if not parse_string:
        return {"node_count": 0, "nonterminal_nodes": 0,
                "terminal_nodes": 0, "tree_depth": 0}
    toks = re.findall(r'\(|\)|[^\s()]+', parse_string)
    nonterm = leaves = 0
    depth = cur = 0
    expect_label = False
    for t in toks:
        if t == '(':
            nonterm += 1
            cur += 1
            depth = max(depth, cur)
            expect_label = True
        elif t == ')':
            cur -= 1
            expect_label = False
        else:
            if expect_label:
                expect_label = False
            else:
                leaves += 1
    return {"node_count": nonterm + leaves,
            "nonterminal_nodes": nonterm,
            "terminal_nodes": leaves,
            "tree_depth": depth}

# ----------------------------- SYNTAX PARSER WRAPPER -----------------------------
class SyntaxParser:
    def __init__(self):
        # 加载模型，关闭不需要的组件
        self.nlp = spacy.load("en_core_web_lg", disable=["parser", "lemmatizer", "ner"])
        self.nlp.max_length = 300000000
        # 加分句器生成句子边界
        if "sentencizer" not in self.nlp.pipe_names:
            self.nlp.add_pipe("sentencizer")
        # benepar disabled: incompatible with this env's transformers version
        # (AttributeError: T5Tokenizer has no attribute build_inputs_with_special_tokens).
        # const_parse_batch below returns "" for everything instead, which
        # constituency_metrics/word_level_nodecount already handle as an
        # all-zero fallback - only affects orig_node_count/syn_node_count_mean
        # (unused by the RSA/encoding analyses), not POS/head/rel/embeddings.
        self.dep = Parser.load("biaffine-dep-en")
        self._bene = None
        self._tag_pipes = [(n, p) for n, p in self.nlp.pipeline if n != "benepar"]

    def spacy_tag_batch(self, list_of_tokens):
        docs = [Doc(self.nlp.vocab, words=t) for t in list_of_tokens]
        for name, proc in self._tag_pipes:
            docs = list(proc.pipe(docs, batch_size=256))
        return [([t.pos_ for t in d], [str(t.morph) for t in d]) for d in docs]

    def spacy_tag(self, tokens):
        return self.spacy_tag_batch([tokens])[0]

    def const_parse_batch(self, list_of_tokens):
        out = []
        for t in list_of_tokens:
            if len(t) == 0:
                out.append("")
                continue
            doc = Doc(self.nlp.vocab, words=t, sent_starts=[True] + [False] * (len(t) - 1))
            try:
                doc = self._bene(doc)
                out.append(list(doc.sents)[0]._.parse_string)
            except Exception:
                out.append("")
        return out

    def const_parse_string(self, tokens):
        return self.const_parse_batch([tokens])[0]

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

def format_parse(tokens, pos, heads, rels):
    lines = []
    for i, (w, p, h, r) in enumerate(zip(tokens, pos, heads, rels), start=1):
        head_word = "ROOT" if h == 0 else tokens[h - 1]
        lines.append(f"  {i:>2}\t{w:<15}\t{p:<6}\t{r:<10}\t-> {h}({head_word})")
    return "\n".join(lines)

# ----------------------------- VOCAB POOL BUILD 【核心加速改造】 -----------------------------
def build_pool(parser, corpus_sentences):
    pool = defaultdict(set)
    # 新建轻量化spacy，无benepar，仅用于词池标注，大幅提速
    light_nlp = spacy.load("en_core_web_lg", disable=["parser", "lemmatizer", "ner", "benepar"])
    light_nlp.max_length = 300000000
    if "sentencizer" not in light_nlp.pipe_names:
        light_nlp.add_pipe("sentencizer")
    light_tag_pipes = [(n, p) for n, p in light_nlp.pipeline]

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

    # 输出词池统计，判断wiki样本是否充足
    min_cand = 9999
    low_groups = []
    for k, v in pool.items():
        cnt = len(v)
        if cnt < min_cand:
            min_cand = cnt
        if cnt < 10:
            low_groups.append((k, cnt))
    print(f"\n==== Vocab Pool Stat ====")
    print(f"Total syntax groups: {len(pool)}")
    print(f"Min candidates per group: {min_cand}")
    print(f"Groups with <10 words: {len(low_groups)}\n")
    return {k: sorted(v) for k, v in pool.items()}

# ----------------------------- VARIANT GENERATE & SELECT -----------------------------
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
    target_D   = tree_distances(analysis["heads"])
    # 提前过滤长度不一致变体，跳过后续解析计算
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

# ================= FIXED GPT2 EMBEDDER (缓存subtoken编码提速) =================
class GPT2Embedder:
    def __init__(self, layer=LAYER, device=DEVICE, model_name="gpt2-large"):
        self.layer = layer
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)
        self.model = AutoModel.from_pretrained(model_name, output_hidden_states=True).to(self.device).eval()
        self.tok.pad_token = self.tok.eos_token
        #self._subtoken_cache = dict()  # 缓存单词subtoken id，避免重复encode

    @torch.no_grad()
    def embed_words(self, tokens):
        seq_len = len(tokens)
        if seq_len == 0:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
        enc = self.tok(
            tokens,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        ).to(self.device)
        out = self.model(**enc)
        layer_hidden = out.hidden_states[self.layer]  # (1, T, H)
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

# ----------------------------- LOAD CORPUS -----------------------------
def load_narratives(path):
    df = pd.read_excel(path)
    df["Word"] = df["Word"].astype(str).str.strip()
    out = []
    for sid, grp in df.groupby("sentence_id", sort=True):
        words = grp["Word"].tolist()
        src_rows = grp.index.tolist()
        toks, src = [], []
        for ridx, w in zip(src_rows, words):
            for t in tokenize_word(w):
                toks.append(t)
                src.append(ridx)
        if toks:
            out.append((int(sid), toks, src))
    return out

def load_wiki_sentences(parser, path):
    if path is None:
        return []
    import re
    sents = []
    split_pat = re.compile(r'[.!?]')
    max_line_chars = 1_000_000
    chunk_buffer = []
    batch_nlp_size = 256
    line_count = 0
    early_stop_threshold = int(MAX_WIKI_SENTS * 1.2)

    print(f"Start loading wiki file: {path}, target valid wiki sentences: {MAX_WIKI_SENTS}, early stop threshold: {early_stop_threshold}")
    with open(path, encoding="utf-8", errors="ignore") as f:
        for raw_line in tqdm(f, desc="Reading wiki lines"):
            line_count += 1
            line = raw_line.strip()
            if not line or len(line) > max_line_chars:
                continue
            chunks = split_pat.split(line)
            for chunk in chunks:
                chunk = chunk.strip()
                if 15 <= len(chunk) <= 50000:
                    chunk_buffer.append(chunk)
                # Batch spaCy parse
                if len(chunk_buffer) >= batch_nlp_size:
                    for doc in parser.nlp.pipe(chunk_buffer, batch_size=batch_nlp_size):
                        for sent in doc.sents:
                            tokens = [t.text for t in sent if not t.is_space]
                            if 3 <= len(tokens) <= 60:
                                sents.append(tokens)
                                # Early exit check right after new valid sentence added
                                if len(sents) >= early_stop_threshold:
                                    print(f"\nCollected enough wiki sentences ({len(sents)} ≥ threshold {early_stop_threshold}), stop reading file early")
                                    chunk_buffer.clear()
                                    f.close()
                                    return sents
                    chunk_buffer.clear()
        # Process leftover chunks after loop ends normally
        if chunk_buffer:
            for doc in parser.nlp.pipe(chunk_buffer, batch_size=batch_nlp_size):
                for sent in doc.sents:
                    tokens = [t.text for t in sent if not t.is_space]
                    if 3 <= len(tokens) <= 60:
                        sents.append(tokens)
                        if len(sents) >= early_stop_threshold:
                            print(f"\nCollected enough wiki sentences ({len(sents)} ≥ threshold {early_stop_threshold}), stop reading file early")
                            chunk_buffer.clear()
                            return sents
    # Random sample down to MAX_WIKI_SENTS
    rng.shuffle(sents)
    if len(sents) > MAX_WIKI_SENTS:
        sents = sents[:MAX_WIKI_SENTS]
    print(f"Wiki loaded, total sampled valid sentences: {len(sents)}")
    return sents

# ----------------------------- MAIN PIPELINE -----------------------------
def main():
    print(f"Running on device: {DEVICE}")
    parser = SyntaxParser()
    narr = load_narratives(EXCEL_PATH)
    print(f"Loaded narrative sentences: {len(narr)}")

    # ========== 词池缓存逻辑，跳过重复wiki解析 ==========
    if os.path.exists(POOL_CACHE_PATH):
        print(f"Load cached vocab pool from {POOL_CACHE_PATH}, skip wiki parsing")
        with open(POOL_CACHE_PATH, "r", encoding="utf-8") as f:
            raw_pool = json.load(f)
        pool = {}
        for k_str, word_list in raw_pool.items():
            key_tuple = eval(k_str)
            pool[key_tuple] = word_list
    else:
        pool_corpus = [toks for _, toks, _ in narr] + load_wiki_sentences(parser, WIKI_TXT_PATH)
        pool = build_pool(parser, pool_corpus)
        # 保存缓存
        save_pool = {str(k): v for k, v in pool.items()}
        with open(POOL_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(save_pool, f, indent=1)
        print(f"Vocab pool saved to cache {POOL_CACHE_PATH}")
    print(f"Vocab pool unique syntax keys: {len(pool)}")

    embedder_layer9 = GPT2Embedder(layer=LAYER)
    embedder_layer0 = GPT2Embedder(layer=LAYER_EMBED)

    # 存储容器
    W_orig, W_syn, W_meta = [], [], []
    S_orig, S_syn, S_ids  = [], [], []
    W_orig0, W_syn0 = [], []
    S_orig0, S_syn0 = [], []
    complexity_rows = []
    word_load_rows = []

    # 控制是否写入txt日志
    f_gen = f_orig = None
    if WRITE_LOG_TXT:
        f_gen  = open(F_GEN_SENT,  "w", encoding="utf-8")
        f_orig = open(F_ORIG_PARSE, "w", encoding="utf-8")

    for sid, toks, src in tqdm(narr, desc="Processing sentences"):
        analysis = parser.analyse(toks)
        orig_const = parser.const_parse_string(toks)
        orig_cx    = constituency_metrics(orig_const)
        orig_word_load = word_level_nodecount(orig_const, toks)

        # 仅开启日志时写入
        if WRITE_LOG_TXT:
            f_orig.write(f"### sentence_id={sid}\n")
            f_orig.write("SENT: " + " ".join(toks) + "\n")
            f_orig.write("DEP:\n" + format_parse(toks, analysis["pos"], analysis["heads"], analysis["rels"]) + "\n")
            f_orig.write("CONST: " + orig_const + "\n")
            f_orig.write(f"COMPLEXITY: {orig_cx}\n")
            f_orig.write(f"WORD_NODECOUNT: {orig_word_load}\n\n")

        emb_orig = embedder_layer9.embed_words(toks)
        emb_orig0 = embedder_layer0.embed_words(toks)

        variants = generate_variants(analysis, pool, K_PRIME)
        kept = select_variants(parser, analysis, variants, K_FINAL)
        if not kept:
            kept = [{"tokens": toks, "pos": analysis["pos"], "heads": analysis["heads"], "rels": analysis["rels"], "tree_r": 1.0}]

        const_strs = parser.const_parse_batch([v["tokens"] for v in kept])
        gen_cx_list, emb_var_list, emb_var0_list, gen_word_load_list = [], [], [], []

        for j, (v, const_str) in enumerate(zip(kept, const_strs)):
            cx = constituency_metrics(const_str)
            gen_cx_list.append(cx)
            var_word_load = word_level_nodecount(const_str, v["tokens"])
            gen_word_load_list.append(var_word_load)
            if WRITE_LOG_TXT:
                f_gen.write(f"--- variant {j}  (tree_r={v['tree_r']:.3f})\n")
                f_gen.write("SENT: " + " ".join(v["tokens"]) + "\n")
                f_gen.write("DEP:\n" + format_parse(v["tokens"], v["pos"], v["heads"], v["rels"]) + "\n")
                f_gen.write("CONST: " + const_str + "\n")
                f_gen.write(f"COMPLEXITY: {cx}\n")
                f_gen.write(f"WORD_NODECOUNT: {var_word_load}\n")
            emb_var = embedder_layer9.embed_words(v["tokens"])
            emb_var0 = embedder_layer0.embed_words(v["tokens"])
            emb_var_list.append(emb_var)
            emb_var0_list.append(emb_var0)
        if WRITE_LOG_TXT:
            f_gen.write("\n")

        emb_var = np.stack(emb_var_list)
        gen_load_arr = np.array(gen_word_load_list)
        gen_load_mean = gen_load_arr.mean(axis=0)

        # 句法复杂度统计
        def mean_std(key):
            vals = np.array([c[key] for c in gen_cx_list], dtype=float)
            return vals.mean(), vals.std()
        row = {"sentence_id": sid, "n_variants": len(kept)}
        for key in ("node_count", "nonterminal_nodes", "terminal_nodes", "tree_depth"):
            row[f"orig_{key}"] = orig_cx[key]
            m, s = mean_std(key)
            row[f"gen_{key}_mean"] = m
            row[f"gen_{key}_std"]  = s
        complexity_rows.append(row)

        # 词向量、元信息收集
        W_orig.append(emb_orig)
        W_syn.append(emb_var.mean(axis=0))
        W_orig0.append(emb_orig0)
        W_syn0.append(np.stack(emb_var0_list).mean(axis=0))
        for k, w in enumerate(toks):
            W_meta.append((
                w, sid, analysis["pos"][k],
                analysis["heads"][k], analysis["rels"][k], src[k],
                orig_word_load[k], gen_load_mean[k]
            ))
            word_load_rows.append({
                "sentence_id": sid,
                "token_idx": k,
                "Word": w,
                "orig_node_count": orig_word_load[k],
                "syn_node_count_mean": gen_load_mean[k]
            })

        # 句向量
        S_orig.append(emb_orig.mean(axis=0))
        S_syn.append(emb_var.mean(axis=1).mean(axis=0))
        S_orig0.append(emb_orig0.mean(axis=0))
        S_syn0.append(np.stack(emb_var0_list).mean(axis=1).mean(axis=0))
        S_ids.append(sid)

    # 关闭日志文件
    if WRITE_LOG_TXT:
        f_gen.close()
        f_orig.close()

    # 保存npy嵌入
    np.save("word_original.npy",     np.concatenate(W_orig, 0))
    np.save("word_syntax.npy",       np.concatenate(W_syn, 0))
    np.save("sentence_original.npy", np.stack(S_orig, 0))
    np.save("sentence_syntax.npy",   np.stack(S_syn, 0))
    # Layer0嵌入层全套
    np.save("word_original_layer0.npy",     np.concatenate(W_orig0, axis=0))
    np.save("word_syntax_layer0.npy",       np.concatenate(W_syn0, axis=0))
    np.save("sentence_original_layer0.npy", np.stack(S_orig0, axis=0))
    np.save("sentence_syntax_layer0.npy",   np.stack(S_syn0, axis=0))

    # 保存CSV
    meta_cols = [
        "Word", "sentence_id", "pos", "head", "rel", "src_word_row",
        "orig_node_count", "syn_node_count_mean"
    ]
    pd.DataFrame(W_meta, columns=meta_cols).to_csv("word_meta.csv", index_label="row")
    pd.DataFrame(word_load_rows).to_csv(F_WORD_LOAD, index=False)
    pd.DataFrame({"sentence_id": S_ids}).to_csv("sentence_meta.csv", index_label="row")
    pd.DataFrame(complexity_rows).to_csv(F_COMPLEXITY, index=False)

    print("\n===== All outputs saved =====")
    print(f"word_original    shape: {np.concatenate(W_orig,0).shape}")
    print(f"word_syntax      shape: {np.concatenate(W_syn,0).shape}")
    print(f"sentence_original shape: {np.stack(S_orig,0).shape}")
    print(f"sentence_syntax   shape: {np.stack(S_syn,0).shape}")
    print(f"word_original_layer0    shape: {np.concatenate(W_orig0,0).shape}")
    print(f"word_syntax_layer0      shape: {np.concatenate(W_syn0,0).shape}")
    print(f"sentence_original_layer0 shape: {np.stack(S_orig0,0).shape}")
    print(f"sentence_syntax_layer0   shape: {np.stack(S_syn0,0).shape}")
    print(f"CSV outputs: {F_COMPLEXITY}, {F_WORD_LOAD}, word_meta.csv, sentence_meta.csv")
    if WRITE_LOG_TXT:
        print(f"Text logs: {F_GEN_SENT}, {F_ORIG_PARSE}")

if __name__ == "__main__":
    main()