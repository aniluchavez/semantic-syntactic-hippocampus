#!/bin/bash
# Full Jabberwocky Gaussian pipeline on PTYFX clock-fixed windows -> *_yfxfix outputs.
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh; conda activate gpt2_embed
export CUDA_VISIBLE_DEVICES=""
set -x
python3 -u run_jabberwocky_ridge_encoding.py
python3 -u add_cv_r2_jabberwocky.py
python3 -u run_jabberwocky_rsa.py
python3 -u rsa_full_population_permtest.py --jabberwocky
python3 -u make_jabberwocky_figure.py
python3 -u make_jabberwocky_figure_vennscale.py
python3 -u make_jabberwocky_rsa_4panel.py
python3 -u make_jabberwocky_rsa_corrected.py
