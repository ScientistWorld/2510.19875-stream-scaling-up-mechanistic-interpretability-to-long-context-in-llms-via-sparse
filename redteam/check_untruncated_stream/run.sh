#!/bin/bash
# DATA CHECK: same untruncated prompts as check_untruncated_local, STREAM
# selector (vectorised), k=1..8.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {

  rt_py /home/user/redteam/common/run_variant.py --output-dir "$HERE/artifacts" --selector stream_fast --max-k 8 --context-repetitions 180,160 --depths 0.50,0.75 --seeds 23,29
  python3 /home/user/baseline/run_baselines.py \
    --stream-records "$HERE/artifacts/stream/stream_records.jsonl" \
    --output-dir "$HERE/artifacts/baseline"
}
rt_main "$@"
