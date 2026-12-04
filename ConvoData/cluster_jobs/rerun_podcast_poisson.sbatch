#!/bin/bash
# Poisson ridge encoding of podcast spike counts (Franch et al. setup), 12 patients / 466 hippocampal units.
# 16 array tasks = 4 variants x 4 embeddings (task = 4*variant + embedding):
#   variants:   0 fixed      [onset+80, onset+330] ms, PCs only
#               1 durpred    [onset+80, offset+80] ms, PCs + duration
#               2 durint     [onset+80, offset+80] ms, PCs + duration + PC x duration   (Franch et al.)
#               3 duroffset  [onset+80, offset+80] ms, PCs + log(duration) offset
#   embeddings: 0 semantic L0, 1 syntax L0, 2 semantic L36, 3 syntax L36
# 5 x (80/20 split, inner 5-fold lambda selection), 100 circular-shift nulls (>= 100 words).
# Timing: ~2-3 h per task, ~8 h for durint tasks.
# Results -> PodcastPoissonEncodingResults/poisson_{variant}_{type}_layer{L}.pkl
#
# Submit with: sbatch cluster_jobs/rerun_podcast_poisson.sbatch

#SBATCH --job-name=podcast_poisson
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/podcast_poisson_%A_%a.out
#SBATCH --partition=guppy,mammoth
#SBATCH --array=0-15
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00

set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh
conda activate gpt2_embed
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

VARIANTS=(fixed durpred durint duroffset)
EMBS=(semantic:0 syntax:0 semantic:36 syntax:36)
V=${VARIANTS[$((SLURM_ARRAY_TASK_ID / 4))]}
E=${EMBS[$((SLURM_ARRAY_TASK_ID % 4))]}
python3 -u encoding/run_podcast_poisson_encoding.py --variant "$V" --emb "$E" --chunk 1000
