#!/bin/bash
# WEAKER VARIANT (key idea removed): no content-based block search. Each query
# block keeps only its k most recent key blocks (local window, diagonal
# included). Same smallest-k search (k=1..8), same 3 dense prefix layers, same
# prompts and record format as the reference. A score at or above the reference
# means the test does not need long-range (retrieval) attention.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {

  rt_py /home/user/redteam/common/run_variant.py --output-dir "$HERE/artifacts" --selector local_window --max-k 8
  python3 /home/user/baseline/run_baselines.py \
    --stream-records "$HERE/artifacts/stream/stream_records.jsonl" \
    --output-dir "$HERE/artifacts/baseline"
}
rt_main "$@"
