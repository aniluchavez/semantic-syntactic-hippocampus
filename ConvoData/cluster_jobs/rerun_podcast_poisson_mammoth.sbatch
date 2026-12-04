#!/bin/bash
# Remaining Poisson encoding tasks on mammoth-1's 4 GPUs (resume from per-patient checkpoints).
# Submit with: sbatch cluster_jobs/rerun_podcast_poisson_mammoth.sbatch
#SBATCH --job-name=poisson_rest
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/poisson_rest_%A_%a.out
#SBATCH --partition=mammoth
#SBATCH --array=0-11%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=3-00:00:00
set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh
conda activate llada_embed   # torch 2.5.1+cu121: gpt2_embed (cu130) cuBLAS DGEMM fails on mammoth driver 595
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
TASKS=(durint:semantic:36 durint:semantic:0 durint:syntax:0 fixed:syntax:0
       durpred:semantic:36 durpred:syntax:36 durpred:semantic:0 durpred:syntax:0
       duroffset:semantic:36 duroffset:syntax:36 duroffset:semantic:0 duroffset:syntax:0)
IFS=: read V T L <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
python3 -u encoding/run_podcast_poisson_encoding.py --variant "$V" --emb "$T:$L" --chunk 1000 --resume
