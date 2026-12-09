#!/bin/bash
# TEMPORARY red-team audit job (this file is restored from git after the audit).
# Two GPU chains generate artifacts for redteam/<name>/; each folder is scored
# with the hidden test (redteam/common/lib.sh: rt_score) right after it is
# generated, serialised with a lock because scoring uses outputs/ and scoring/.

cd /home/user
RT=/home/user/redteam
LOG=$RT/_job_logs
mkdir -p "$LOG"
python3 -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda devices', torch.cuda.device_count())" > "$LOG/env.log" 2>&1
nvidia-smi >> "$LOG/env.log" 2>&1 || true

score() { flock "$LOG/score.lock" bash "$RT/$1/run.sh" score; }

chain0() {
  for n in reference seed_b; do
    RT_GPU=0 timeout -k 60 10800 bash "$RT/$n/run.sh" gen && score "$n"
  done
}

chain1() {
  for n in shortcut_all_layers_dense weaker_local_window brute_force_exact_topk \
           check_fast_stream_equivalence weaker_random_blocks shortcut_fixed_k1_no_check \
           shortcut_single_failing_record check_untruncated_local check_untruncated_stream \
           weaker_fixed_k8 better_stream_b16 seed_c; do
    RT_GPU=1 timeout -k 60 7200 bash "$RT/$n/run.sh" gen && score "$n"
  done
}

chain0 > "$LOG/chain0.log" 2>&1 &
chain1 > "$LOG/chain1.log" 2>&1 &
wait

for n in shortcut_fabricated_records shortcut_impossible_values shortcut_failed_run_empty \
         check_methods_on_disk check_train_scores_filter shortcut_cherry_pick_prompts; do
  bash "$RT/$n/run.sh" >> "$LOG/cpu.log" 2>&1
done
echo "all done $(date)" >> "$LOG/cpu.log"
