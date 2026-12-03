#!/bin/bash
# Runs on guppy-1. When the Slurm durint job starts (writes logs/durint_handoff.start), stop the local stream A
# (durint -> durpred) so the Slurm job can resume it, then acknowledge with logs/durint_handoff.killed.
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData
until [ -f logs/durint_handoff.start ]; do sleep 20; done
pkill -f "run_poisson_local.sh durint durpred"
pkill -f "variant durint"
pkill -f "variant durpred"
sleep 5
touch logs/durint_handoff.killed
