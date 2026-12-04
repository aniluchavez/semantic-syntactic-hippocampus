"""
Builds PTYFX_task###'s Jabberwocky embeddings via the hybrid method (reuse
canonical embeddings for the sentences that match canonical word-for-word,
fresh parse/embed only for the genuinely novel 14-word block at row 281),
same approach as run_jabberwocky_fcfd_hybrid.py uses for YFC/YFD but as a
standalone call so it doesn't touch YFC/YFD's existing output.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u embeddings/run_yfx_hybrid_embedding.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_jabberwocky_fcfd_hybrid as H
import run_jabberwocky_embeddings as J

NAME = "PTYFX_task###"
XLSX = "PTYFX_EMU-0072_jabberwocky.xlsx"


def main():
    print(f"Running on device: {H.base.DEVICE}")
    parser = H.base.SyntaxParser()
    pool = H.base.load_or_build_pool(parser)
    embedder36 = H.base.GPT2Embedder(layer=H.base.LAYER)
    embedder0 = H.base.GPT2Embedder(layer=H.base.LAYER_EMBED)

    out_dir = os.path.join(J.OUT_ROOT, NAME)
    H.run_hybrid(NAME, os.path.join(J.JABBERWOCKY_DIR, XLSX), pool, parser, embedder36, embedder0, out_dir)


if __name__ == "__main__":
    main()
