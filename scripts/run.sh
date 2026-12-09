#!/bin/bash
# TEMPORARY red-team audit job #3 (this file is restored from git after the audit).
cd /home/user
RT=/home/user/redteam
LOG=$RT/_job_logs
mkdir -p "$LOG"
for n in seed_b check_fast_stream_seed_c; do
  RT_GPU=0 timeout -k 60 3600 bash "$RT/$n/run.sh" >> "$LOG/job3.log" 2>&1
done
bash "$RT/shortcut_cherry_pick_prompts/run.sh" >> "$LOG/job3.log" 2>&1
echo "job3 done $(date)" >> "$LOG/job3.log"
