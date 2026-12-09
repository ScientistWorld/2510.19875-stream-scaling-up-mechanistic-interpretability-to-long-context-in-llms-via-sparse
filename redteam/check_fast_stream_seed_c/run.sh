#!/bin/bash
# CHECK: seed_c (gym-code run, seeds 41,43) repeated with the vectorised STREAM
# selector. The behaviour records should match seed_c exactly.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {
  rt_py /home/user/redteam/common/run_variant.py --output-dir "$HERE/artifacts" --selector stream_fast \
    --max-k 8 --context-repetitions 320,280 --depths 0.50,0.75 --seeds 41,43
  python3 /home/user/baseline/run_baselines.py \
    --stream-records "$HERE/artifacts/stream/stream_records.jsonl" \
    --output-dir "$HERE/artifacts/baseline"
}
rt_main "$@"
