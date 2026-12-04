"""
Regenerates the Jabberwocky canonical embeddings using podcast-corrected
POS/head/rel tags (align_jabberwocky_podcast.py's corrected_tags.csv) for the
96/158 sentences where a safe positional correction was possible, then
propagates: attach_shared_patient for FF/FG/FI/FK/FP (unaffected FC/FD stay
independent, no podcast-alignment done for them - different stimulus text).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u embeddings/rerun_jabberwocky_corrected.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_jabberwocky_embeddings as J

CORRECTED_TAGS_PATH = os.path.join(J.OUT_ROOT, "_canonical", "corrected_tags.csv")


def main():
    tag_overrides = pd.read_csv(CORRECTED_TAGS_PATH)

    print(f"Running on device: {J.base.DEVICE}")
    parser = J.base.SyntaxParser()
    pool = J.base.load_or_build_pool(parser)
    embedder36 = J.base.GPT2Embedder(layer=J.base.LAYER)
    embedder0 = J.base.GPT2Embedder(layer=J.base.LAYER_EMBED)

    canonical_dir = os.path.join(J.OUT_ROOT, "_canonical")
    J.run_full_pipeline(J.CANONICAL_PATIENT, os.path.join(J.JABBERWOCKY_DIR, J.XLSX_FILES[J.CANONICAL_PATIENT]),
                         pool, parser, embedder36, embedder0, canonical_dir, tag_overrides=tag_overrides)

    for name in [J.CANONICAL_PATIENT] + J.SHARED_PATIENTS:
        out_dir = os.path.join(J.OUT_ROOT, name)
        J.attach_shared_patient(name, canonical_dir, out_dir)

    print("\nDone. FC_task###/FD_task### left unchanged (independent stimulus, no podcast alignment done).")


if __name__ == "__main__":
    main()
