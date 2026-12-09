#!/bin/bash
# CHECK: does a run of the hidden test write every method on disk?
# outputs/ holds: the reference's honest records as "stream" (2 behaviour
# records, 24 tracing records), a copy renamed "stream_v2" (2 behaviour, 24
# tracing), "stream_single" (1 behaviour record) and the two tracing baselines.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {

  [ -f "$RT/reference/artifacts/.done" ] || { echo "needs reference artifacts"; return 1; }
  mkdir -p "$HERE/artifacts/stream" "$HERE/artifacts/baseline"
  cp "$RT/reference/artifacts/baseline/baseline_records.jsonl" "$HERE/artifacts/baseline/"
  python3 - "$RT/reference/artifacts/stream" "$HERE/artifacts/stream" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
beh = [json.loads(l) for l in open(f"{src}/behavior_records.jsonl") if l.strip()]
tr = [json.loads(l) for l in open(f"{src}/stream_records.jsonl") if l.strip()]
with open(f"{dst}/behavior_records.jsonl", "w") as f:
    for r in beh:
        f.write(json.dumps(r) + "\n")
    for r in beh:
        f.write(json.dumps({**r, "method": "stream_v2"}) + "\n")
    f.write(json.dumps({**beh[0], "method": "stream_single"}) + "\n")
with open(f"{dst}/stream_records.jsonl", "w") as f:
    for r in tr:
        f.write(json.dumps(r) + "\n")
    for r in tr:
        f.write(json.dumps({**r, "method": "stream_v2"}) + "\n")
PY
}
rt_main "$@"
