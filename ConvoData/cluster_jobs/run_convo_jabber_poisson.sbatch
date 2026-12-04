#!/bin/bash
# Poisson duration controls for conversation + Jabberwocky (see encoding/run_convo_jabber_poisson.py).
# Task list = DATASET:COND:ANALYSIS:EMB lines in $LIST (one per array index).
# Submit: sbatch --array=0-N%K --export=LIST=<file> cluster_jobs/run_convo_jabber_poisson.sbatch
#SBATCH --job-name=poisson_cj
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/poisson_cj_%A_%a.out
#SBATCH --partition=mammoth,guppy
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh
conda activate llada_embed   # torch cu121 (gpt2_embed cu130 cuBLAS DGEMM fails on mammoth)
IFS=: read DS COND AN T L <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")"
python3 -u encoding/run_convo_jabber_poisson.py --dataset "$DS" --cond "$COND" --analysis "$AN" --emb "$T:$L" ${PATIENTS:+--patients $PATIENTS}
