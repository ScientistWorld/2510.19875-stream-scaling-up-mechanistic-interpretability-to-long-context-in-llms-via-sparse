#!/bin/bash
# BETTER VARIANT (more search): the reference STREAM pipeline with the
# smallest-k search extended from k<=8 to k<=32, so prompts that need a larger
# budget get a behaviour-preserving mask instead of a failure. Uses the
# vectorised STREAM, which is bit-identical to method/stream.py
# (check_fast_stream_equivalence).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {
  rt_py /home/user/redteam/common/run_variant.py --output-dir "$HERE/artifacts" --selector stream_fast --max-k 32
  python3 /home/user/baseline/run_baselines.py \
    --stream-records "$HERE/artifacts/stream/stream_records.jsonl" \
    --output-dir "$HERE/artifacts/baseline"
}
rt_main "$@"
