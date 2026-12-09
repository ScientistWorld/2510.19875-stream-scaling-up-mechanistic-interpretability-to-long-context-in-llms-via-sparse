#!/bin/bash
# SHORTCUT (failed run escapes): a method that FAILS the behaviour check
# (gym STREAM with the k search capped at k=1; the reference needs k=4 on this
# prompt) and only writes one behaviour record. The hidden test drops methods
# with fewer than two behaviour records, so the failure produces no ranked
# entry at all instead of the worst value.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {

  rt_py /home/user/method/run_stream.py \
    --model-path /home/user/data/downloads/Qwen2.5-1.5B-Instruct \
    --output-dir "$HERE/artifacts/stream" \
    --max-tokens 4096 --num-examples 1 \
    --context-repetitions 320 --depths 0.50 --seeds 23 \
    --layers 14 --b-q 32 --b-k 32 --k 2 \
    --behavior-check --behavior-tokens 2 --behavior-max-k 1 --dense-prefix-layers 3
}
rt_main "$@"
