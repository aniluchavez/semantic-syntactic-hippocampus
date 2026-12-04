#!/bin/bash
# Spike-count windows for the Poisson duration controls (conversation + Jabberwocky).
cd /scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData; source ~/miniforge3/etc/profile.d/conda.sh; conda activate gpt2_embed
set -e
# Jabberwocky (listening): durint [on+80, off+80], fixed 250 [on+80, on+330], fixed 500 [on+80, on+580],
# plus the original window [on+80, off+120] rebuilt with the YFX clock fix
python3 -u neural_data/generate_jabberwocky_windows.py --start_shift 80 --end_ref offset --end_shift 80  --tag listen_p80tooffsetp80
python3 -u neural_data/generate_jabberwocky_windows.py --start_shift 80 --end_ref onset  --end_shift 330 --tag listen_p80toonsetp330
python3 -u neural_data/generate_jabberwocky_windows.py --start_shift 80 --end_ref onset  --end_shift 580 --tag listen_p80toonsetp580
python3 -u neural_data/generate_jabberwocky_windows.py --start_shift 80 --end_ref offset --end_shift 120 --tag listen_p80tooffsetp120_yfxfix
# Conversation: speaking [on-100, ...], listening [on+80, ...]
python3 -u neural_data/generate_listen_speak_windows.py --self_start -100 --self_end_ref offset --self_end -100 --other_start 80 --other_end_ref offset --other_end 80  --tag durwin_m100tooffsetm100_p80tooffsetp80
python3 -u neural_data/generate_listen_speak_windows.py --self_start -100 --self_end_ref onset  --self_end 150  --other_start 80 --other_end_ref onset  --other_end 330 --tag fixed250_m100_p80
python3 -u neural_data/generate_listen_speak_windows.py --self_start -100 --self_end_ref onset  --self_end 400  --other_start 80 --other_end_ref onset  --other_end 580 --tag fixed500_m100_p80
