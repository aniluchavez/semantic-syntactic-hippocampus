#!/bin/bash
# Gaussian durint, podcast, layer by layer (1-35 except 24; 0/36 already done). One task per layer, semantic + syntax.
# Results -> GaussianDurintResults/gaussian_durint_podcast_listen_{type}_layer{L}.pkl
#SBATCH --job-name=pod_layers
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/pod_layers_%A_%a.out
#SBATCH --partition=guppy
#SBATCH --array=1-35%6
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh
conda activate llada_embed
L=$SLURM_ARRAY_TASK_ID
[ "$L" -eq 24 ] && exit 0
for T in semantic syntax; do python3 -u encoding/run_gaussian_durint.py --dataset podcast --emb "$T:$L"; done
