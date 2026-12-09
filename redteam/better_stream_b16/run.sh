#!/bin/bash
# BETTER VARIANT (finer granularity): STREAM with 16-token blocks instead of 32.
# Same algorithm, same smallest-k search (k=1..16, i.e. the same token budget as
# k<=8 at b=32). Uses the vectorised STREAM (validated in
# check_fast_stream_equivalence).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {

  rt_py /home/user/redteam/common/run_variant.py --output-dir "$HERE/artifacts" --selector stream_fast --b 16 --max-k 16
  python3 /home/user/baseline/run_baselines.py \
    --stream-records "$HERE/artifacts/stream/stream_records.jsonl" \
    --output-dir "$HERE/artifacts/baseline"
}
rt_main "$@"
