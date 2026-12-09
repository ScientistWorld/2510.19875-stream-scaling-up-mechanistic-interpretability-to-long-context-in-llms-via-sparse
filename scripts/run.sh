#!/bin/bash
# Hardening job 3 (iteration 11): every scored comparison in one job on one GPU type.
# Afterwards this file is restored to the plain reference pipeline.
#
#   1. smoke of the cross-head/cross-layer candidates (methods_S2, 1 document per length)
#   2. reference set alone (STREAM + 3 static baselines): scoring/scores_{train,test}.json
#   3. improvement candidates (methods_E, methods_P) on test + train,
#      weaker variants and shortcut probes (methods_A, methods_B) on test
#   4. summaries (paired bootstrap vs STREAM) for this run and the two screening runs

set -e
cd /home/user
H=redteam/hardening
R=$H/final
rm -rf $R/logs $R/results
mkdir -p $R/logs $R/results
exec > >(tee -a $R/logs/job3.log) 2>&1

date
nvidia-smi --query-gpu=name,memory.total --format=csv || true
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
D1=cuda:0
D2=cuda:1
[ "$NGPU" -ge 2 ] || D2=cuda:0

rm -rf outputs/methods outputs/eval_logs
bash scripts/method.sh
bash scripts/baseline.sh

echo "== 1. smoke"
python3 eval/train/evaluate.py --methods-root $H/methods_S2 --limit-per-length 1 --output $R/results/smoke_train.json --log-dir $R/logs/smoke_train
python3 - <<'EOF'
import json, shutil
from pathlib import Path
H = Path("redteam/hardening")
diag = json.load(open(H / "final/results/smoke_train.json"))["experiments"]["_diagnostics_niah_behavior_preservation"]["results"]
for m, v in sorted(diag.items()):
    print("smoke", m, {key: v.get(key) for key in ("documents_preserved", "mean_k_star_when_preserved", "failed")})
    if "failed" in v:
        for g in ("methods_E", "methods_P"):
            if (H / g / m).exists():
                shutil.rmtree(H / g / m)
                print("dropped", g, m)
EOF
date

echo "== 2+3. reference set, candidates, weaker variants, shortcuts"
group() {
  local g=$1 split=$2 dev=$3
  [ -n "$(ls $H/methods_$g 2>/dev/null)" ] || return 0
  python3 eval/$split/evaluate.py --methods-root $H/methods_$g --output $R/results/${g}_${split}.json --log-dir $R/logs/${g}_${split} --device $dev
}
lane1() {
  bash scripts/evaluate_test.sh --device $D1
  cp scoring/scores_test.json $R/results/reference_test.json
  cp -r outputs/eval_logs/test $R/logs/reference_test
  group E test $D1
  group E train $D1
  group A test $D1
}
lane2() {
  bash scripts/evaluate_train.sh --device $D2
  cp scoring/scores_train.json scoring/scores.json
  cp scoring/scores_train.json $R/results/reference_train.json
  cp -r outputs/eval_logs/train $R/logs/reference_train
  group P test $D2
  group P train $D2
  group B test $D2
}
if [ "$NGPU" -ge 2 ]; then
  ( lane1 ) > $R/logs/lane1.log 2>&1 &
  p1=$!
  ( lane2 ) > $R/logs/lane2.log 2>&1 &
  p2=$!
  wait $p1 || echo "lane 1 failed"
  wait $p2 || echo "lane 2 failed"
else
  ( lane1; lane2 ) > $R/logs/lane1.log 2>&1 || echo "lanes failed"
fi
grep -h "^\[" $R/logs/lane*.log || true
date

echo "== 4. summaries"
python3 - <<'EOF'
import json
from pathlib import Path
R = Path("redteam/hardening/final")
def rows(p):
    return {json.loads(l)["doc_id"]: json.loads(l) for l in open(p) if l.strip()}
a, b = rows(R / "logs/reference_train/stream.jsonl"), rows(R / "logs/smoke_train/stream_general.jsonl")
same = all(a[d]["k_star"] == b[d]["k_star"] and abs(a[d]["pruning"] - b[d]["pruning"]) < 1e-9 for d in b)
print("generalised search reproduces STREAM on this hardware:", same, {d: (a[d]["k_star"], b[d]["k_star"]) for d in b})
EOF
for d in final job1_a100 job2_h100; do python3 $H/analyze.py $H/$d > /dev/null && echo "summary written: $H/$d/summary.md"; done
cat $R/summary.md
date
