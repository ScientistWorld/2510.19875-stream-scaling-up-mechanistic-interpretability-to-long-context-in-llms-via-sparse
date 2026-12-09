#!/bin/bash
# Reference: the gym's packaged STREAM pipeline (scripts/reproduce.sh arguments,
# unchanged method/ and baseline/ code), then the hidden test.
# Artifacts go to redteam/reference/artifacts and are installed into outputs/ for scoring.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
SEEDS="${SEEDS:-23,29}"
generate() {

  rt_py /home/user/method/run_stream.py \
    --model-path /home/user/data/downloads/Qwen2.5-1.5B-Instruct \
    --output-dir "$HERE/artifacts/stream" \
    --max-tokens 4096 --num-examples 2 \
    --context-repetitions 320,280 --depths 0.50,0.75 --seeds "$SEEDS" \
    --layers 14 --b-q 32 --b-k 32 --k 2 \
    --behavior-check --behavior-tokens 2 --behavior-max-k 8 --dense-prefix-layers 3
  python3 /home/user/baseline/run_baselines.py \
    --stream-records "$HERE/artifacts/stream/stream_records.jsonl" \
    --output-dir "$HERE/artifacts/baseline"
}
rt_main "$@"
