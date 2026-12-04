#!/bin/bash
# Fixed-window sweep: [onset+80, onset+80+L] ms, L = 250/500/750/1000; all 16 patients (528 units);
# 4 embeddings; 50 circular shifts. 16 tasks = 4 windows x 4 embeddings (task = 4*window + embedding).
# Results -> PodcastPoissonEncodingResults/poisson_fixed_{type}_layer{L}_win{W}_all.pkl
# Submit with: sbatch cluster_jobs/run_fixed_window_sweep.sbatch
#SBATCH --job-name=poisson_fixsweep
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/poisson_fixsweep_%A_%a.out
#SBATCH --partition=chipmunk
#SBATCH --array=0-15

#SBATCH --cpus-per-task=28
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh
conda activate gpt2_embed
export CUDA_VISIBLE_DEVICES=""          # CPU run (chipmunk has no GPUs)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
WINS=(250 500 750 1000)
EMBS=(semantic:36 syntax:36 semantic:0 syntax:0)
W=${WINS[$((SLURM_ARRAY_TASK_ID / 4))]}
E=${EMBS[$((SLURM_ARRAY_TASK_ID % 4))]}
python3 -u encoding/run_podcast_poisson_encoding.py --variant fixed --counts "podcast_counts_528_fixed${W}.mat" \
    --emb "$E" --patients all --n_shift 50 --chunk 1000 --tag "_win${W}_all" --resume
