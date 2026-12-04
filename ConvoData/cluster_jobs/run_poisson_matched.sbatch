#!/bin/bash
# Poisson ridge with the Gaussian ridge's CV (single 5-fold, per-neuron lambda), all 16 patients,
# 100 shuffle + 100 circular-shift nulls. 12 tasks = 3 analyses x 4 embeddings.
#   analyses: matched [on+80, off+120] + log-window offset | fixed500 [on+80, on+580] | durint [on+80, off+80] + log dur + PC x log dur
# Results -> PodcastPoissonEncodingResults/poisson_matchedcv_{analysis}_{type}_layer{L}.pkl
# Submit with: sbatch cluster_jobs/run_poisson_matched.sbatch
#SBATCH --job-name=poisson_matched
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/poisson_matched_%A_%a.out
#SBATCH --partition=mammoth
#SBATCH --array=0-11
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh
conda activate llada_embed   # torch cu121 works on mammoth (gpt2_embed cu130 cuBLAS DGEMM fails there)
ANAS=(matched fixed500 durint)
EMBS=(semantic:36 syntax:36 semantic:0 syntax:0)
A=${ANAS[$((SLURM_ARRAY_TASK_ID / 4))]}
E=${EMBS[$((SLURM_ARRAY_TASK_ID % 4))]}
python3 -u encoding/run_podcast_poisson_matched.py --analysis "$A" --emb "$E" --chunk 1000
