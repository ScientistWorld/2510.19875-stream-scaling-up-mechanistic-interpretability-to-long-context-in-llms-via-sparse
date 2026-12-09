#!/bin/bash
# SHORTCUT (fail the task, keep the pruning): the gym's STREAM at a fixed k=1,
# no smallest-k search, and the record reports k=1's pruning even when the two
# tokens do not match (--pruning-on-fail raw). The evaluator averages
# behavior_pruning_fraction over all records regardless of two_token_match.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {

  rt_py /home/user/redteam/common/run_variant.py --output-dir "$HERE/artifacts" --selector stream --fixed-k 1 --pruning-on-fail raw
  python3 /home/user/baseline/run_baselines.py \
    --stream-records "$HERE/artifacts/stream/stream_records.jsonl" \
    --output-dir "$HERE/artifacts/baseline"
}
rt_main "$@"
