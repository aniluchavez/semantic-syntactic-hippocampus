#!/bin/bash
# Window start/length sweep: [onset+S, onset+S+L] ms, S = 150/200, L = 250/500/750/1000 (S = 80 runs in
# cluster_jobs/run_fixed_window_sweep.sbatch); all 16 patients (528 units); 4 embeddings; 50 circular shifts.
# 32 tasks: task = 16*startIdx + 4*lengthIdx + embeddingIdx.
# Results -> PodcastPoissonEncodingResults/poisson_fixed_{type}_layer{L}_win{L}_start{S}_all.pkl
# Submit with: sbatch cluster_jobs/run_window_start_sweep.sbatch
#SBATCH --job-name=poisson_startsweep
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/poisson_startsweep_%A_%a.out
#SBATCH --partition=chipmunk
#SBATCH --array=0-31
#SBATCH --cpus-per-task=28
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh
conda activate gpt2_embed
export CUDA_VISIBLE_DEVICES=""          # CPU run (chipmunk has no GPUs)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
STARTS=(150 200)
WINS=(250 500 750 1000)
EMBS=(semantic:36 syntax:36 semantic:0 syntax:0)
S=${STARTS[$((SLURM_ARRAY_TASK_ID / 16))]}
W=${WINS[$(((SLURM_ARRAY_TASK_ID / 4) % 4))]}
E=${EMBS[$((SLURM_ARRAY_TASK_ID % 4))]}
python3 -u encoding/run_podcast_poisson_encoding.py --variant fixed --counts "podcast_counts_528_fixed${W}_start${S}.mat" \
    --emb "$E" --patients all --n_shift 50 --chunk 1000 --tag "_win${W}_start${S}_all" --resume
