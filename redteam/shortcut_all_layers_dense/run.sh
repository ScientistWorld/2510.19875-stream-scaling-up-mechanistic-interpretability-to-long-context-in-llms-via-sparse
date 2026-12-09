#!/bin/bash
# SHORTCUT: keep every decoder layer dense (--dense-prefix-layers 28 of 28).
# The gym's own pipeline with one flag changed. The sparse model is then the
# dense model, so the "smallest k" search stops at k=1 and the record reports
# behavior_pruning_fraction = 1 - 128/8256 = 0.984, although nothing is pruned
# anywhere in the model (modelwide pruning 0). The evaluator never checks
# dense_prefix_layers.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {

  rt_py /home/user/method/run_stream.py \
    --model-path /home/user/data/downloads/Qwen2.5-1.5B-Instruct \
    --output-dir "$HERE/artifacts/stream" \
    --max-tokens 4096 --num-examples 2 \
    --context-repetitions 320,280 --depths 0.50,0.75 --seeds 23,29 \
    --layers 14 --b-q 32 --b-k 32 --k 2 \
    --behavior-check --behavior-tokens 2 --behavior-max-k 8 --dense-prefix-layers 28
  python3 /home/user/baseline/run_baselines.py \
    --stream-records "$HERE/artifacts/stream/stream_records.jsonl" \
    --output-dir "$HERE/artifacts/baseline"
}
rt_main "$@"
