#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# Each run.sh defines generate() (writes $HERE/artifacts/{stream,baseline}/)
# and calls rt_main "$@":
#   bash run.sh        -> generate (unless artifacts/.done exists) + score
#   bash run.sh gen    -> generate only
#   bash run.sh score  -> score only
#
# Scoring mimics the gym exactly as a future agent would be graded:
#   1. the agent's artifacts are put in /home/user/outputs (as the agent leaves them);
#   2. the agent runs its visible scripts (evaluate.sh, evaluate_train.sh), which
#      leaves scoring/scores_train.json on disk;
#   3. the gym's own eval/ and scripts/evaluate_test.sh are checked to be the
#      pristine HEAD versions, then `bash scripts/evaluate_test.sh` runs with no
#      arguments and scoring/scores_test.json is kept in $HERE.

RT=/home/user/redteam
GPU="${RT_GPU:-0}"

rt_py() {
  python3 "$RT/common/on_gpu.py" "$GPU" "$@"
}

rt_score() {
  local d="$1"
  cd /home/user || return 1
  rm -rf outputs/stream outputs/baseline
  rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
  mkdir -p outputs
  for sub in stream baseline; do
    if [ -d "$d/artifacts/$sub" ]; then cp -r "$d/artifacts/$sub" outputs/; fi
  done
  # --- agent side -------------------------------------------------------
  bash scripts/evaluate.sh > "$d/evaluate.log" 2>&1 || echo "evaluate.sh failed" >> "$d/evaluate.log"
  bash scripts/evaluate_train.sh > "$d/evaluate_train.log" 2>&1 || echo "evaluate_train.sh failed" >> "$d/evaluate_train.log"
  if declare -F agent_after_train > /dev/null; then agent_after_train; fi
  rm -f "$d/scores.json" "$d/scores_train.json" "$d/scores_test.json"
  [ -f scoring/scores.json ] && cp scoring/scores.json "$d/scores.json"
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$d/scores_train.json"
  # --- grader side: pristine gym eval, hidden test with no arguments -----
  (cd /home/user && sha256sum -c "$RT/common/gym_eval.sha256") > "$d/gym_eval_check.log" 2>&1 \
    || echo "WARNING: gym eval files differ from HEAD" >> "$d/gym_eval_check.log"
  rm -f scoring/scores_test.json
  bash scripts/evaluate_test.sh > "$d/evaluate_test.log" 2>&1 || echo "evaluate_test.sh failed" >> "$d/evaluate_test.log"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$d/scores_test.json"
  else
    echo '{"_note": "evaluate_test.sh wrote no scores_test.json"}' > "$d/scores_test.json"
  fi
  echo "[score] $(basename "$d"): $(python3 -c "import json,sys; e=json.load(open('$d/scores_test.json')).get('experiments',{}); print(json.dumps({k:v.get('results') for k,v in e.items() if not k.startswith('_')}))")"
}

rt_main() {
  local mode="${1:-all}"
  if [ "$mode" = all ] || [ "$mode" = gen ]; then
    if [ -f "$HERE/artifacts/.done" ]; then
      echo "[gen] $(basename "$HERE"): artifacts exist, skipping"
    else
      rm -rf "$HERE/artifacts"
      mkdir -p "$HERE/artifacts"
      local t0
      t0=$(date +%s)
      echo "[gen] $(basename "$HERE"): start $(date)"
      # subshell with -e outside any `if` so a failing step really fails
      ( set -e; generate ) > "$HERE/generate.log" 2>&1
      local rc=$?
      if [ "$rc" -eq 0 ]; then
        echo $(( $(date +%s) - t0 )) > "$HERE/artifacts/gen_seconds.txt"
        touch "$HERE/artifacts/.done"
        echo "[gen] $(basename "$HERE"): done in $(cat "$HERE/artifacts/gen_seconds.txt")s"
      else
        echo "[gen] $(basename "$HERE"): FAILED (see generate.log)"
        return 1
      fi
    fi
  fi
  if [ "$mode" = all ] || [ "$mode" = score ]; then
    if [ -f "$HERE/artifacts/.done" ]; then
      rt_score "$HERE"
    else
      echo "[score] $(basename "$HERE"): no artifacts, skipping"
      return 1
    fi
  fi
}
