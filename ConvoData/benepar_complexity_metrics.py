"""
Constituency-parse complexity metrics for the ConvoDATAS semantic/syntax
embeddings — the benepar-dependent half of ../get_semantic_syntactic_embeddings/batch01_semantic_syntax5_gpt2large.py
that couldn't run in the gpt2_embed env (transformers-version conflict; see
ConvoData/run_convo_semantic_syntax_embeddings.py docstring).

Reads sentence_tokens.jsonl (written by run_convo_semantic_syntax_embeddings.py
--tokens_only: original + kept-variant tokens per sentence, identical to what
was actually embedded). For each sentence, constituency-parses the original
tokens and each kept variant with benepar, exactly mirroring batch01's
constituency_metrics() / word_level_nodecount() (Brennan et al. right-bracket
closure count).

Outputs per patient, under ConvoDATAS/SemSynEmbeds/{patient_ID}/:
  syntax_complexity.csv    (sentence_id, n_variants, orig_/gen_{key}_mean/std
                             for node_count, nonterminal_nodes, terminal_nodes,
                             tree_depth)
  word_syntactic_load.csv  (sentence_id, token_idx, Word, orig_node_count,
                             syn_node_count_mean)
  word_meta.csv is rewritten in place with two added columns:
    orig_node_count, syn_node_count_mean

Must run in the isolated benepar_parse conda env (torch 2.0.1 + transformers
4.30.2 CPU-only), NOT gpt2_embed:

    CONDA_PREFIX=/scratch/aniluchavez/miniforge3/envs/benepar_parse \
    LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" \
    conda run -n benepar_parse --no-capture-output python3 -u \
        benepar_complexity_metrics.py
"""
import os
import re
import json
import argparse

import numpy as np
import pandas as pd
import torch

_orig_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load(*args, **kwargs)
torch.load = _patched_load

import spacy
import benepar
from spacy.tokens import Doc
from tqdm import tqdm

OUT_ROOT = "/scratch/aniluchavez/ConvoDATAS/SemSynEmbeds"

ALL_PATIENTS = [
    "PTYEU_task###", "PTYEV_task###", "PTYEY_task###", "PTYEZ_task###",
    "PTYFA_task###",  "PTYFC_task###", "PTYFF_task###", "PTYFG_task###",
    "PTYFI_task###",  "PTYFK_task###", "PTYFM_task###", "PTYFP_task###",
    "PTYFR_task###",  "PTYFS_task###", "PTYFU_task###",
]

BENEPAR_MODEL = "benepar_en3"
CX_KEYS = ("node_count", "nonterminal_nodes", "terminal_nodes", "tree_depth")


# ----------------------------- CONSTITUENCY HELPERS (unchanged from batch01) -----------------------------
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


def word_level_nodecount(parse_string, sent_tokens):
    if not parse_string or len(sent_tokens) == 0:
        return [0] * len(sent_tokens)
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
    if len(leaf_positions) != len(sent_tokens):
        # benepar occasionally retokenizes in ways that don't align 1-1 with
        # our tokens (rare); fall back to zeros rather than crash a whole run.
        return [0] * len(sent_tokens)
    load_per_word = []
    for leaf_idx in leaf_positions:
        cnt = 0
        ptr = leaf_idx + 1
        while ptr < len(tokens_tree) and tokens_tree[ptr] == ")":
            cnt += 1
            ptr += 1
        load_per_word.append(cnt)
    return load_per_word


class ConstParser:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_lg", disable=["parser", "lemmatizer", "ner"])
        self.nlp.max_length = 300000000
        if "sentencizer" not in self.nlp.pipe_names:
            self.nlp.add_pipe("sentencizer")
        self.nlp.add_pipe("benepar", config={"model": BENEPAR_MODEL})
        self._bene = self.nlp.get_pipe("benepar")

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


# ----------------------------- PER-PATIENT -----------------------------
def process_patient(pid, parser, overwrite=False):
    pdir = os.path.join(OUT_ROOT, pid)
    tokens_path = os.path.join(pdir, "sentence_tokens.jsonl")
    if not os.path.exists(tokens_path):
        print(f"[{pid}] SKIP - no sentence_tokens.jsonl (run --tokens_only first)")
        return

    out_complexity = os.path.join(pdir, "syntax_complexity.csv")
    if os.path.exists(out_complexity) and not overwrite:
        print(f"[{pid}] SKIP (already done)")
        return

    with open(tokens_path, encoding="utf-8") as f:
        sentences = [json.loads(line) for line in f]

    complexity_rows = []
    word_load_rows = []

    for rec in tqdm(sentences, desc=pid):
        sid = rec["sentence_id"]
        orig_tokens = rec["orig_tokens"]
        variant_tokens = rec["variant_tokens"]

        orig_const = parser.const_parse_string(orig_tokens)
        orig_cx = constituency_metrics(orig_const)
        orig_word_load = word_level_nodecount(orig_const, orig_tokens)

        const_strs = parser.const_parse_batch(variant_tokens)
        gen_cx_list, gen_word_load_list = [], []
        for v_toks, const_str in zip(variant_tokens, const_strs):
            gen_cx_list.append(constituency_metrics(const_str))
            gen_word_load_list.append(word_level_nodecount(const_str, v_toks))

        gen_load_arr = np.array(gen_word_load_list)
        gen_load_mean = gen_load_arr.mean(axis=0)

        row = {"sentence_id": sid, "n_variants": len(variant_tokens)}
        for key in CX_KEYS:
            vals = np.array([c[key] for c in gen_cx_list], dtype=float)
            row[f"orig_{key}"] = orig_cx[key]
            row[f"gen_{key}_mean"] = vals.mean()
            row[f"gen_{key}_std"] = vals.std()
        complexity_rows.append(row)

        for k, w in enumerate(orig_tokens):
            word_load_rows.append({
                "sentence_id": sid,
                "token_idx": k,
                "Word": w,
                "orig_node_count": orig_word_load[k],
                "syn_node_count_mean": gen_load_mean[k],
            })

    pd.DataFrame(complexity_rows).to_csv(out_complexity, index=False)
    word_load_df = pd.DataFrame(word_load_rows)
    word_load_df.to_csv(os.path.join(pdir, "word_syntactic_load.csv"), index=False)

    # merge into word_meta.csv: rows are in the same per-sentence order as
    # sentence_tokens.jsonl's orig_tokens, so a per-sentence cumulative count
    # reconstructs token_idx.
    meta_path = os.path.join(pdir, "word_meta.csv")
    meta = pd.read_csv(meta_path)
    meta["token_idx"] = meta.groupby("sentence_id").cumcount()
    meta = meta.merge(
        word_load_df[["sentence_id", "token_idx", "orig_node_count", "syn_node_count_mean"]],
        on=["sentence_id", "token_idx"], how="left",
    )
    meta = meta.drop(columns=["token_idx"])
    meta.to_csv(meta_path, index=False)

    print(f"[{pid}] done: {len(complexity_rows)} sentences, {len(word_load_rows)} words -> {pdir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=str, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    patients = args.patients.split(",") if args.patients else ALL_PATIENTS

    parser = ConstParser()
    for pid in patients:
        process_patient(pid, parser, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
