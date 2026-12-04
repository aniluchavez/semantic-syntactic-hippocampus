#!/bin/bash
#SBATCH --job-name=L24_r2
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/L24_r2_%j.out
#SBATCH --partition=guppy
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh; conda activate llada_embed
python3 -u encoding/add_cv_r2_layer.py 24
