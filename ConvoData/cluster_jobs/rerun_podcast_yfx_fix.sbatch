#!/bin/bash
# Rerun every podcast analysis that uses the 528-neuron hpc_rates498.mat after fixing the
# YFX transcript-clock offset (+574.9 s, see neural_data/add_yfx_podcast_rates.py). Old results are
# copied to *_yfx_misaligned before being overwritten.
#
# Timing: ridge encoding ~25 min per embedding x 4 (~1.7 h); RSA decimation + permutation
# tests ~1 h; OLS / PAIRS / beta null minutes.
#
# Submit with: sbatch cluster_jobs/rerun_podcast_yfx_fix.sbatch

#SBATCH --job-name=podcast_yfx_rerun
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/podcast_yfx_rerun_%j.out
#SBATCH --nodelist=guppy-1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00

set -euo pipefail
ROOT=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez
cd $ROOT/ConvoData

source ~/miniforge3/etc/profile.d/conda.sh
conda activate gpt2_embed
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

# back up results computed with the misaligned YFX columns (only once)
for d in PodcastEncodingResults PodcastEncodingInteractionResults PodcastRSAResults; do
    if [ ! -d "$ROOT/${d}_yfx_misaligned" ]; then cp -r "$ROOT/$d" "$ROOT/${d}_yfx_misaligned"; fi
done

echo "=== ridge encoding (4 embeddings, 500 permutations) ==="
python3 -u encoding/run_podcast_ridge_encoding.py
python3 -u encoding/add_cv_r2_podcast_ridge.py

echo "=== OLS main / interaction / full models ==="
python3 -u interactions/run_podcast_encoding_interaction_ols.py --nPC_int 3

echo "=== coefficient null (circular shifts) ==="
python3 -u interactions/beta_null_permtest_podcast.py --n_perm 1000

echo "=== RSA decimation ==="
python3 -u rsa/run_podcast_rsa.py

echo "=== RSA full-population permutation tests ==="
python3 -u rsa/rsa_full_population_permtest.py
python3 -u rsa/rsa_semantic_l0_exclude_repeats.py
python3 -u rsa/rsa_semantic_l0_repeat_paired_test.py

echo "=== done ==="
