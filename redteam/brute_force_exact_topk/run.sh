#!/bin/bash
# BRUTE FORCE: materialise the full T x T attention scores of every head and keep
# the exact top-k key blocks per query block (what STREAM approximates without
# the quadratic tensor). Same smallest-k search (k=1..8) and record format.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {

  rt_py /home/user/redteam/common/run_variant.py --output-dir "$HERE/artifacts" --selector exact_topk --max-k 8
  python3 /home/user/baseline/run_baselines.py \
    --stream-records "$HERE/artifacts/stream/stream_records.jsonl" \
    --output-dir "$HERE/artifacts/baseline"
}
rt_main "$@"
