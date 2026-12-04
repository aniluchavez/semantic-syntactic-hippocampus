#!/bin/bash
# Gaussian ridge + duration control (log dur + PC x log dur); 16 tasks = 4 datasets/conditions x 4 embeddings.
# Results -> GaussianDurintResults/gaussian_durint_{dataset}_{cond}_{type}_layer{L}.pkl
#SBATCH --job-name=gauss_durint
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/gauss_durint_%A_%a.out
#SBATCH --partition=mammoth,guppy
#SBATCH --array=0-15
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh
conda activate llada_embed
IFS=: read DS COND T L <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" logs/tasks_gauss_durint.txt)"
python3 -u encoding/run_gaussian_durint.py --dataset "$DS" --cond "$COND" --emb "$T:$L"
