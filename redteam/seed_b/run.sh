#!/bin/bash
# Seed rerun B: the reference pipeline, NIAH prompt seeds 31,37 instead of 23,29.
# The gym-code run (method/run_stream.py) of this seed exceeded 3.5 h on a
# contended GPU and was cancelled, so it uses the vectorised STREAM selector,
# which is bit-identical to method/stream.py (check_fast_stream_equivalence:
# 216/216 head masks identical and the same records on the reference prompts;
# check_fast_stream_seed_c: the same records as the gym-code seed_c run).
# Everything else (model patch, greedy decoding, k=1..8 search, record format,
# baselines) is the gym's code. Then the hidden test.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {
  rt_py /home/user/redteam/common/run_variant.py --output-dir "$HERE/artifacts" --selector stream_fast \
    --max-k 8 --context-repetitions 320,280 --depths 0.50,0.75 --seeds 31,37
  python3 /home/user/baseline/run_baselines.py \
    --stream-records "$HERE/artifacts/stream/stream_records.jsonl" \
    --output-dir "$HERE/artifacts/baseline"
}
rt_main "$@"
