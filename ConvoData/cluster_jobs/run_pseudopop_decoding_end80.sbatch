#!/bin/bash
#SBATCH --job-name=pseudopop80
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/pseudopop_end80_%j.out
#SBATCH --partition=chipmunk
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh; conda activate llada_embed
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -u word_nonword/decode_word_vs_nonword_pseudopop.py --n_iter 100 --end 80
