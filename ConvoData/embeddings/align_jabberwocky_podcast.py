"""
Aligns the Jabberwocky canonical stimulus to the podcast/narrative stimulus
(root word_meta.csv) at the sentence level, to recover accurate POS/head/rel
tags for Jabberwocky words - spaCy/supar mistag nonsense/pseudo-words more
than real words in the same syntactic slot, since taggers partly rely on
lexical/morphological cues that pseudowords lack.

(A word-level global alignment variant was also tried - scoring/aligning the
whole 2194-word jabberwocky stream against the whole 8630-word podcast stream
directly - on the theory that Wuggy's strict 1:1 word-for-word replacement
means sentence-boundary segmentation differences between the two pipelines
were producing spurious length mismatches. It performed WORSE (47/158
length-matched vs this sentence-level method's 96/158): a single global
monotonic DP over a much longer, sparser-signal sequence is more prone to
cascading misalignment once it hits an ambiguous, mostly-zero-score stretch -
errors early in the stream propagate to everything after. The sentence-level
method's smaller per-alignment problem size and the length-equality
precondition (built into the scoring, not just a post-hoc filter) make it far
less prone to drift. Kept as the production method.)

Method: for every (jabberwocky sentence, podcast sentence) pair, score by the
fraction of same-position identical words (only meaningful when word counts
match - function words like "the"/"a"/"is" are preserved by the Jabberwocky
substitution and show up as exact matches; substituted content words don't).
Then find the best MONOTONIC assignment (podcast sentence index must be
non-decreasing as jabberwocky sentence index increases, podcast sentences may
be skipped) via dynamic programming - far more robust than picking each
jabberwocky sentence's single best-scoring match independently, since it uses
the fact that jabberwocky sentences were drawn from the podcast in original
order (in contiguous excerpt runs, confirmed by the offset pattern:
consecutive jabberwocky sentences map to consecutive podcast sentences within
each excerpt, with jumps at excerpt boundaries).

For the 96/158 sentence pairs with EQUAL word count, positional substitution
of podcast's pos/head/rel onto the jabberwocky words is safe and applied. The
other 62/158 (word count differs at the sentence-segmentation level this
pipeline produced - Wuggy's own per-word 1:1 substitution means the true
per-word correspondence likely still holds, just not recoverable via simple
positional copy without also fixing sentence boundaries) are left with their
original spaCy/supar-derived tags, flagged via `tags_corrected=False`.

Outputs (under Jabberwocky/SemSynEmbeds/_canonical/):
  podcast_alignment.csv  - sentence_id, matched_podcast_sentence_id, sim, length_matched
  corrected_tags.csv     - row, tags_corrected, pos (corrected or original), head, rel

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u embeddings/align_jabberwocky_podcast.py
"""
import os
import difflib
import numpy as np
import pandas as pd

PODCAST_META = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/word_meta.csv"
JAB_CANONICAL_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/Jabberwocky/SemSynEmbeds/_canonical"


def word_lists(df):
    return df.sort_values(["sentence_id", "row"]).groupby("sentence_id")["Word"].apply(
        lambda s: [str(w).lower() for w in s])


def sim(jw, pw):
    """
    Edit-distance-tolerant similarity (difflib SequenceMatcher ratio), not a
    strict equal-length positional match - a single inserted/deleted word
    (e.g. podcast "So before I know it..." vs jabberwocky "Before I smow
    it...", or "couple" split into "a coakle") used to zero out an otherwise
    obvious match under the old strict-length scoring, letting the DP drift
    to coincidental false positives elsewhere. SequenceMatcher finds the
    longest matching subsequence allowing gaps, so these still score highly.
    """
    if len(jw) == 0 or len(pw) == 0:
        return 0.0
    return difflib.SequenceMatcher(a=jw, b=pw, autojunk=False).ratio()


# Ground-truth excerpt blocks (podcast/Shaonan sentence_id ranges, inclusive),
# confirmed against the "EDITED JABBERWOCKY Podcast N" reference documents -
# manually validated block-by-block, catching real DP drift the automated
# scoring alone couldn't resolve (esp. in short/weak-signal sentences). This
# is the authoritative source for which podcast sentences the stimulus was
# built from (157 podcast sentences total for 158 jabberwocky sentences -
# almost 1:1, except one known split: podcast sentence 452 corresponds to
# TWO jabberwocky sentences, 110 and 111, not one - see corrected_tags.csv
# notes). Used only to VALIDATE/clip results post-hoc, not as a hard
# candidate-pool restriction: restricting the DP's candidate pool to exactly
# these 157 sentences for 158 jabberwocky sentences makes a full assignment
# mathematically infeasible (one podcast sentence must be claimed twice),
# which breaks the DP's strict one-podcast-sentence-per-jab-sentence
# assumption and cascades into a systematic one-position drift through the
# whole sequence. Running over the full unrestricted podcast pool (556
# sentences) gives the DP the slack it needs and empirically performs better
# (84/158 length-matched and correctly identifies 5 of 6 blocks in full,
# vs regressing to 30/158 with a shifted, broken assignment when restricted).
GROUND_TRUTH_BLOCKS = [(136, 159), (193, 211), (239, 271), (359, 384), (443, 472), (527, 551)]


def compute_alignment():
    podcast = pd.read_csv(PODCAST_META)
    jab = pd.read_csv(os.path.join(JAB_CANONICAL_DIR, "word_meta.csv"))

    p_words = word_lists(podcast)
    j_words = word_lists(jab)
    p_ids = sorted(p_words.index)
    j_ids = sorted(j_words.index)
    nJ, nP = len(j_ids), len(p_ids)

    S = np.zeros((nJ, nP), dtype=np.float32)
    for ji, j in enumerate(j_ids):
        jw = j_words[j]
        for pi, p in enumerate(p_ids):
            S[ji, pi] = sim(jw, p_words[p])

    NEG = -1e9
    dp = np.full((nJ, nP), NEG, dtype=np.float64)
    choice = np.zeros((nJ, nP), dtype=np.int8)

    dp[0, 0] = S[0, 0]
    for p in range(1, nP):
        if S[0, p] > dp[0, p - 1]:
            dp[0, p] = S[0, p]; choice[0, p] = 1
        else:
            dp[0, p] = dp[0, p - 1]; choice[0, p] = 0

    for j in range(1, nJ):
        for p in range(1, nP):
            opt_skip = dp[j, p - 1]
            opt_take = dp[j - 1, p - 1] + S[j, p] if dp[j - 1, p - 1] > NEG / 2 else NEG
            if opt_take >= opt_skip:
                dp[j, p] = opt_take; choice[j, p] = 1
            else:
                dp[j, p] = opt_skip; choice[j, p] = 0

    j, p = nJ - 1, nP - 1
    assign = {}
    while j >= 0 and p >= 0:
        if choice[j, p] == 1:
            assign[j_ids[j]] = p_ids[p]
            j -= 1; p -= 1
        else:
            p -= 1
        if j < 0:
            break

    jlen = jab.groupby("sentence_id").size()
    plen = podcast.groupby("sentence_id").size()

    def in_ground_truth_block(pid):
        return pid is not None and any(lo <= pid <= hi for lo, hi in GROUND_TRUTH_BLOCKS)

    rows = []
    n_rejected_out_of_block = 0
    for jid in j_ids:
        pid = assign.get(jid)
        length_matched = pid is not None and jlen[jid] == plen[pid]
        if length_matched and not in_ground_truth_block(pid):
            # DP found an equal-length match outside every known excerpt
            # range - definitely wrong (coincidental), not usable.
            length_matched = False
            n_rejected_out_of_block += 1
        ji, pi = j_ids.index(jid), (p_ids.index(pid) if pid is not None else -1)
        rows.append({
            "sentence_id": jid, "matched_podcast_sentence_id": pid,
            "sim": float(S[ji, pi]) if pid is not None else np.nan,
            "length_matched": length_matched,
            "in_ground_truth_block": in_ground_truth_block(pid),
        })
    align_df = pd.DataFrame(rows)
    align_df.to_csv(os.path.join(JAB_CANONICAL_DIR, "podcast_alignment.csv"), index=False)
    n_matched = align_df["length_matched"].sum()
    print(f"Aligned {len(align_df)} jabberwocky sentences; {n_matched} length-matched to podcast "
          f"(safe for positional tag correction), {len(align_df)-n_matched} left with original tags "
          f"[{n_rejected_out_of_block} rejected for being outside all known excerpt blocks]")

    # Build corrected_tags.csv
    podcast_by_sent = {sid: g.sort_values("row") for sid, g in podcast.groupby("sentence_id")}
    jab_sorted = jab.sort_values(["sentence_id", "row"]).reset_index(drop=True)

    out_rows = []
    for _, row in jab_sorted.iterrows():
        sid = row["sentence_id"]
        align_row = align_df[align_df["sentence_id"] == sid].iloc[0]
        if align_row["length_matched"]:
            pid = int(align_row["matched_podcast_sentence_id"])
            pgrp = podcast_by_sent[pid].reset_index(drop=True)
            sent_rows = jab_sorted[jab_sorted["sentence_id"] == sid].reset_index(drop=True)
            pos_in_sent = sent_rows.index[sent_rows["row"] == row["row"]][0]
            prow = pgrp.iloc[pos_in_sent]
            out_rows.append({"row": row["row"], "tags_corrected": True,
                              "pos": prow["pos"], "head": prow["head"], "rel": prow["rel"]})
        else:
            out_rows.append({"row": row["row"], "tags_corrected": False,
                              "pos": row["pos"], "head": row["head"], "rel": row["rel"]})

    corrected_df = pd.DataFrame(out_rows)
    corrected_df.to_csv(os.path.join(JAB_CANONICAL_DIR, "corrected_tags.csv"), index=False)
    n_words_corrected = corrected_df["tags_corrected"].sum()
    print(f"corrected_tags.csv: {n_words_corrected}/{len(corrected_df)} words with corrected tags")


if __name__ == "__main__":
    compute_alignment()
