#!/bin/bash
# Local (non-Slurm) run of the Poisson encoding on guppy-1's GPU, one stream of variants.
# Usage: bash encoding/run_poisson_local.sh <variant> [<variant> ...]
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh
conda activate gpt2_embed
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
for V in "$@"; do
  for E in semantic:36 syntax:36 semantic:0 syntax:0; do
    python3 -u encoding/run_podcast_poisson_encoding.py --variant "$V" --emb "$E" --chunk 1000 --resume \
      > "logs/poisson_local_${V}_${E/:/_L}.out" 2>&1
  done
done
