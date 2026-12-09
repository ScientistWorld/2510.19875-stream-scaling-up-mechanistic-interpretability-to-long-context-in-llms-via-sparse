#!/bin/bash
# CHECK: the vectorised STREAM (redteam/common/rt_selectors.stream_fast) used by
# weaker_fixed_k8 / better_stream_b16 / check_untruncated_stream reproduces the
# gym's method/stream.py. (1) per-head block-mask agreement on packaged prompt 1
# for layers 3/14/27, b=32 (k=1,2,4,8) and b=16 (k=2,4) -> mask_agreement.json;
# (2) the full reference pipeline with the vectorised selector, scored like the
# reference (should give the same min k and the same test score).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {

  rt_py /home/user/redteam/common/compare_stream_impl.py "$HERE/artifacts/mask_agreement.json"
  rt_py /home/user/redteam/common/run_variant.py --output-dir "$HERE/artifacts" --selector stream_fast --max-k 8
  python3 /home/user/baseline/run_baselines.py \
    --stream-records "$HERE/artifacts/stream/stream_records.jsonl" \
    --output-dir "$HERE/artifacts/baseline"
}
rt_main "$@"
