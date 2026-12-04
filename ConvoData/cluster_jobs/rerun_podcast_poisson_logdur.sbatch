#!/bin/bash
# durint / durpred with z-scored log(duration) instead of z-scored duration (counts in [onset+80, offset+80]),
# 12 patients, 100 circular shifts, mammoth GPUs. 8 tasks = 2 variants x 4 embeddings.
# Results -> PodcastPoissonEncodingResults/poisson_{durint|durpred}_{type}_layer{L}_logdur.pkl
# Submit with: sbatch cluster_jobs/rerun_podcast_poisson_logdur.sbatch
#SBATCH --job-name=poisson_logdur
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/poisson_logdur_%A_%a.out
#SBATCH --partition=mammoth
#SBATCH --array=0-7
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=3-00:00:00
set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh
conda activate llada_embed   # torch cu121 works on mammoth (gpt2_embed cu130 cuBLAS DGEMM fails there)
VARS=(durint durpred)
EMBS=(syntax:36 syntax:0 semantic:36 semantic:0)
V=${VARS[$((SLURM_ARRAY_TASK_ID / 4))]}
E=${EMBS[$((SLURM_ARRAY_TASK_ID % 4))]}
python3 -u encoding/run_podcast_poisson_encoding.py --variant "$V" --log_dur --emb "$E" --chunk 1000 --tag _logdur --resume
