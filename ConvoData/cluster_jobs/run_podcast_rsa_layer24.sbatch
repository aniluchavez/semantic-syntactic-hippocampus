#!/bin/bash
# Podcast RSA at layer 24 (full-population permutation test + decimation curve), semantic + syntax.
#SBATCH --job-name=pod_rsa24
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/pod_rsa24_%j.out
#SBATCH --partition=guppy
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh
conda activate llada_embed
python3 -u rsa/run_podcast_rsa_layers.py --layers 24
