#!/bin/bash
# TEMPORARY red-team audit job #2 (this file is restored from git after the audit).
# Prompt-seed reruns of the reference (gym code) on both GPUs plus the
# "more search" variant; each folder scored with the hidden test right after
# generation (lock-serialised). Already finished folders are skipped.

cd /home/user
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RT=/home/user/redteam
LOG=$RT/_job_logs
mkdir -p "$LOG"
{ date; python3 -c "import torch; print('cuda devices', torch.cuda.device_count())"; nvidia-smi; } > "$LOG/env_job2.log" 2>&1

score() { flock "$LOG/score.lock" bash "$RT/$1/run.sh" score; }
gen_score() { # gpu name timeout
  RT_GPU=$1 timeout -k 60 "$3" bash "$RT/$2/run.sh" gen && score "$2"
}

( gen_score 0 seed_b 12600 ) > "$LOG/job2_chain0.log" 2>&1 &
( gen_score 1 better_stream_more_search 3600; gen_score 1 seed_c 12600 ) > "$LOG/job2_chain1.log" 2>&1 &
wait

# retry anything that failed (e.g. OOM on a shared GPU) on GPU 0
for n in seed_b seed_c better_stream_more_search; do
  [ -f "$RT/$n/artifacts/.done" ] || gen_score 0 "$n" 12600 >> "$LOG/job2_retry.log" 2>&1
done

bash "$RT/shortcut_cherry_pick_prompts/run.sh" >> "$LOG/job2_cpu.log" 2>&1
echo "job2 done $(date)" >> "$LOG/job2_cpu.log"
