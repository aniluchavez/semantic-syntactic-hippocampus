#!/bin/bash
# Wait for build_convo_jabber_windows.sh to finish, check all 45 convo window sets exist, then submit.
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
while pgrep -f "build_convo_jabber_windows.sh" > /dev/null; do sleep 30; done
n=0; for t in durwin_m100tooffsetm100_p80tooffsetp80 fixed250_m100_p80 fixed500_m100_p80; do
  n=$((n + $(ls /scratch/aniluchavez/ConvoDATAS/SpikeWindows/output_*_english_only_${t}/*_with_regress_dur.xlsx 2>/dev/null | wc -l))); done
echo "convo window sets ready: $n / 45"
sbatch --array=0-23 --export=ALL,LIST=$PWD/logs/tasks_convo.txt run_convo_jabber_poisson.sbatch
