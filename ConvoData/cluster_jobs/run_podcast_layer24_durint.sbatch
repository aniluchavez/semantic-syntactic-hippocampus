#!/bin/bash
# Step 1: podcast embeddings for all GPT-2-large layers (embeddings/embed_podcast_all_layers.py, checks layers 0/36).
# Step 2: Gaussian durint, podcast, layer 24 (semantic + syntax).
#SBATCH --job-name=pod_L24
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/pod_L24_%j.out
#SBATCH --partition=guppy
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh
conda activate llada_embed
python3 -u embeddings/embed_podcast_all_layers.py
for T in semantic syntax; do python3 -u encoding/run_gaussian_durint.py --dataset podcast --emb "$T:24"; done
