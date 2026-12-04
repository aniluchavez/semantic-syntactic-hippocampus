#!/bin/bash
# durint (then durpred) Poisson encoding on a dedicated Slurm GPU. On start it signals guppy-1 to stop the
# local stream doing the same work, waits for confirmation, then resumes from the saved per-patient results.
#
# Submit with: sbatch cluster_jobs/rerun_podcast_poisson_durint.sbatch

#SBATCH --job-name=poisson_durint
#SBATCH --output=/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData/logs/poisson_durint_%j.out
#SBATCH --partition=guppy,mammoth
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=7-00:00:00

set -euo pipefail
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
source ~/miniforge3/etc/profile.d/conda.sh
conda activate gpt2_embed
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

touch logs/durint_handoff.start
for i in $(seq 1 30); do [ -f logs/durint_handoff.killed ] && break; sleep 10; done
echo "local stream stopped: $( [ -f logs/durint_handoff.killed ] && echo yes || echo NO - proceeding anyway )"
for V in durint durpred; do
  for E in semantic:36 syntax:36 semantic:0 syntax:0; do
    python3 -u encoding/run_podcast_poisson_encoding.py --variant "$V" --emb "$E" --chunk 1000 --resume
  done
done
