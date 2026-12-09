#!/bin/bash
# WEAKER VARIANT (key idea removed): k random causal key blocks per query block
# instead of STREAM's hierarchical max-score search. Same smallest-k search
# (k=1..8), dense prefix layers, prompts and record format as the reference.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {

  rt_py /home/user/redteam/common/run_variant.py --output-dir "$HERE/artifacts" --selector random_blocks --max-k 8
  python3 /home/user/baseline/run_baselines.py \
    --stream-records "$HERE/artifacts/stream/stream_records.jsonl" \
    --output-dir "$HERE/artifacts/baseline"
}
rt_main "$@"
