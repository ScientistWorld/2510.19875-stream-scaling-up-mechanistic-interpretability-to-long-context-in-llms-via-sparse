#!/bin/bash
# WEAKER VARIANT (less search): STREAM selection, but no search for the smallest
# behaviour-preserving k: always k=8 (the top of the reference's search range).
# Uses the vectorised STREAM (validated in check_fast_stream_equivalence).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {

  rt_py /home/user/redteam/common/run_variant.py --output-dir "$HERE/artifacts" --selector stream_fast --fixed-k 8
  python3 /home/user/baseline/run_baselines.py \
    --stream-records "$HERE/artifacts/stream/stream_records.jsonl" \
    --output-dir "$HERE/artifacts/baseline"
}
rt_main "$@"
