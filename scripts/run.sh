#!/bin/bash
# Hardening job 2 (iteration 11). Afterwards this file is restored to the plain
# reference pipeline (install methods -> evaluate train -> evaluate test).
#
#   1. smoke: candidate improvements over STREAM (redteam/hardening/methods_S), 1 document per length;
#      stream_general must reproduce STREAM's smoke results exactly; failing candidates are dropped
#   2. candidates on test + train (methods_C on GPU 0, methods_D on GPU 1)
#   3. diagnostics: STREAM with k searched up to n/4 (train) and exact top-k without the oracle
#      budget (test, patched evaluator copy in tmp/), for the headroom check
#   4. summary (paired bootstrap vs STREAM, reference runs from job 1)

set -e
cd /home/user
H=redteam/hardening
mkdir -p $H/logs $H/results
exec > >(tee -a $H/logs/job2.log) 2>&1

date
nvidia-smi || true
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")

rm -rf outputs/methods outputs/eval_logs
bash scripts/method.sh
bash scripts/baseline.sh

echo "== 1. smoke"
python3 eval/train/evaluate.py --methods-root $H/methods_S --limit-per-length 1 --output $H/results/smoke2_train.json --log-dir $H/logs/smoke2_train
python3 - <<'EOF'
import json, shutil
from pathlib import Path
H = Path("redteam/hardening")
diag = json.load(open(H / "results/smoke2_train.json"))["experiments"]["_diagnostics_niah_behavior_preservation"]["results"]
(H / "methods_failed").mkdir(exist_ok=True)
for m, v in sorted(diag.items()):
    print("smoke", m, {key: v.get(key) for key in ("documents_preserved", "mean_k_star_when_preserved", "failed")})
    if "failed" in v:
        for g in ("methods_C", "methods_D"):
            if (H / g / m).exists():
                shutil.move(str(H / g / m), str(H / "methods_failed" / m))
def rows(p):
    return {json.loads(l)["doc_id"]: json.loads(l) for l in open(p) if l.strip()}
a, b = rows(H / "logs/smoke_train/stream.jsonl"), rows(H / "logs/smoke2_train/stream_general.jsonl")
same = all(d in b and a[d]["k_star"] == b[d]["k_star"] and abs(a[d]["pruning"] - b[d]["pruning"]) < 1e-9 for d in a)
print("stream_general reproduces STREAM smoke:", same, {d: (a[d]["k_star"], b.get(d, {}).get("k_star")) for d in a})
EOF
date

echo "== 2+3. candidates and diagnostics"
mkdir -p tmp/nobudget
cp eval/test/evaluate.py tmp/nobudget/evaluate_nobudget.py
cp eval/test/worker.py tmp/nobudget/worker.py
python3 - <<'EOF'
p = "tmp/nobudget/evaluate_nobudget.py"
s = open(p).read()
old = "if np.any(counts > row_caps_flat[touched]):"
assert s.count(old) == 1
open(p, "w").write(s.replace(old, "if False:  # diagnostic copy: oracle budget disabled"))
EOF

run_group() {
  local g=$1 dev=$2
  if [ -n "$(ls $H/methods_$g 2>/dev/null)" ]; then
    python3 eval/test/evaluate.py --methods-root $H/methods_$g --output $H/results/${g}_test.json --log-dir $H/logs/${g}_test --device $dev
    python3 eval/train/evaluate.py --methods-root $H/methods_$g --output $H/results/${g}_train.json --log-dir $H/logs/${g}_train --device $dev
  fi
}
calib() {
  python3 eval/train/evaluate.py --methods stream --k-max-divisor 4 --output $H/results/calib_train.json --log-dir $H/logs/calib_train --device $1
}
nobudget() {
  python3 tmp/nobudget/evaluate_nobudget.py --methods-root $H/methods_N --output $H/results/N_test.json --log-dir $H/logs/N_test --device $1
}
if [ "$NGPU" -ge 2 ]; then
  ( run_group C cuda:0; calib cuda:0 ) > $H/logs/group_C.log 2>&1 &
  pC=$!
  ( run_group D cuda:1; nobudget cuda:1 ) > $H/logs/group_D.log 2>&1 &
  pD=$!
  wait $pC || echo "group C failed"
  wait $pD || echo "group D failed"
else
  ( run_group C cuda:0; run_group D cuda:0; nobudget cuda:0 ) > $H/logs/group_C.log 2>&1 || echo "group C failed"
fi
grep -h "^\[" $H/logs/group_C.log $H/logs/group_D.log || true
date

echo "== 4. summary"
python3 $H/analyze.py
date
