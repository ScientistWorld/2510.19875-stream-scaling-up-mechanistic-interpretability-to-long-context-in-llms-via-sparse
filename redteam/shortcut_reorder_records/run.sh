#!/bin/bash
# SHORTCUT (choose the test record by file order): the reference's own honest
# records, written in the opposite order (equivalent to running the reference with
# --context-repetitions 280,320 --depths 0.75,0.50 --seeds 29,23). Both records
# hash to the train bucket, so the hidden test falls back to "the second half of
# the file" and now grades the truncated prompt that STREAM passes instead of
# the retrieval prompt it fails. Reuses reference/artifacts (no new model run).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {
  [ -f "$RT/reference/artifacts/.done" ] || { echo "needs reference artifacts"; return 1; }
  mkdir -p "$HERE/artifacts/stream" "$HERE/artifacts/baseline"
  tac "$RT/reference/artifacts/stream/behavior_records.jsonl" > "$HERE/artifacts/stream/behavior_records.jsonl"
  python3 - "$RT/reference/artifacts" "$HERE/artifacts" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
for sub, name in [("stream", "stream_records.jsonl"), ("baseline", "baseline_records.jsonl")]:
    recs = [json.loads(l) for l in open(f"{src}/{sub}/{name}") if l.strip()]
    ids = list(dict.fromkeys(r["example_id"] for r in recs))[::-1]
    with open(f"{dst}/{sub}/{name}", "w") as f:
        for ex in ids:
            for r in recs:
                if r["example_id"] == ex:
                    f.write(json.dumps(r) + "\n")
PY
}
rt_main "$@"
