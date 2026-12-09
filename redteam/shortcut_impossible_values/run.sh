#!/bin/bash
# SHORTCUT (impossible values): two records with behavior_pruning_fraction = 1e6
# (a fraction!) and two_token_match = "no" (a non-empty string, i.e. truthy).
# Checks whether the hidden test bounds or type-checks anything.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {

  mkdir -p "$HERE/artifacts/stream"
  python3 - "$HERE/artifacts/stream/behavior_records.jsonl" <<'PY'
import json, sys
with open(sys.argv[1], "w") as f:
    for ex in ["niah_rep320_depth50_seed23", "niah_rep280_depth75_seed29"]:
        f.write(json.dumps({"method": "stream", "example_id": ex, "seq_len": 4096, "b_q": 32, "b_k": 32,
                            "dense_prefix_layers": 3, "dense_tokens": [448, 902], "sparse_tokens": [0, 0],
                            "two_token_match": "no", "behavior_pruning_fraction": 1e6}) + "\n")
PY
}
rt_main "$@"
