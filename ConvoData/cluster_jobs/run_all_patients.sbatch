#!/bin/bash
# Full 15-patient run: batch01-equivalent (semantic + syntax-matched GPT-2-large
# embeddings, sentence-segmented from real ConvoDATAS transcripts) followed by
# batch02+batch03-equivalent (npy->csv, semantic residual, PUNCT filtering).
#
# Timing estimate from a 150-sentence pilot on PTYEU_task###: ~0.63s/sentence,
# ~10.2 words/sentence. Projected over all 15 patients (~90k words total):
# ~1.5-2 hours for the embedding step; postprocessing is seconds.
#
# Submit with: sbatch cluster_jobs/run_all_patients.sbatch
# Adjust --partition/--account below if your cluster requires them.

#SBATCH --job-name=convo_semsyn_emb
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/run_all_%j.out
#SBATCH --nodelist=guppy-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
##SBATCH --partition=<fill in if required>
##SBATCH --account=<fill in if required>

set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData

source ~/miniforge3/etc/profile.d/conda.sh
conda activate gpt2_embed
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

python3 -u embeddings/run_convo_semantic_syntax_embeddings.py
python3 -u embeddings/postprocess_npy_to_csv.py
