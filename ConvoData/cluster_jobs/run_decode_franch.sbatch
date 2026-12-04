#!/bin/bash
#SBATCH --job-name=decodeFranch
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/decode_franch_%j.out
#SBATCH --partition=chipmunk
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/scratch/aniluchavez/miniforge3/envs/gpt2_embed/bin/python3 -u word_nonword/decode_word_vs_nonword_franch.py --n_iter 100 --n_jobs 32
