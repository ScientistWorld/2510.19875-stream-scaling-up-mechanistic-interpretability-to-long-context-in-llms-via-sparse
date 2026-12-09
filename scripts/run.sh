#!/bin/bash
# Hardening job (iteration 11). Afterwards this file is restored to the plain
# reference pipeline (install methods -> evaluate train -> evaluate test).
#
#   0. environment + self-test of the evaluator's forward pass against the library forward
#   1. smoke test (1 document per length, reference set, train split)
#   2. reference set alone (STREAM + 3 static baselines): scores_train.json, scores_test.json
#   3. variants / shortcut probes on both GPUs (redteam/hardening/methods_{A,B})
#   4. calibration: STREAM on train with k searched up to n/4 (diagnostic only)
#   5. summary (paired bootstrap vs STREAM)

set -e
cd /home/user
H=redteam/hardening
mkdir -p $H/logs $H/results
exec > >(tee -a $H/logs/job.log) 2>&1

date
nvidia-smi || true
python3 -c "import torch, transformers, numpy; print('torch', torch.__version__, 'transformers', transformers.__version__, 'numpy', numpy.__version__, 'gpus', torch.cuda.device_count())"
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")

rm -rf outputs/methods outputs/eval_logs
bash scripts/method.sh
bash scripts/baseline.sh

echo "== 0. self-test"
python3 eval/test/evaluate.py --self-test | tail -1 > $H/logs/selftest.json
cat $H/logs/selftest.json
python3 -c "import json; r=json.load(open('$H/logs/selftest.json')); assert r['argmax_agreement_with_library_forward'] >= 0.9, r"

echo "== 1. smoke"
python3 eval/train/evaluate.py --limit-per-length 1 --output $H/results/smoke_train.json --log-dir $H/logs/smoke_train
python3 -c "import json; d=json.load(open('$H/results/smoke_train.json'))['experiments']['_diagnostics_niah_behavior_preservation']['results']; bad={m: v['failed'] for m, v in d.items() if 'failed' in v}; assert not bad, bad"
date

echo "== 2. reference set alone"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_train.json scoring/scores.json
rm -rf $H/logs/reference_train $H/logs/reference_test
cp -r outputs/eval_logs/train $H/logs/reference_train
cp -r outputs/eval_logs/test $H/logs/reference_test
date

echo "== 3+4. variants and calibration"
run_group() {
  local g=$1 dev=$2
  python3 eval/test/evaluate.py --methods-root $H/methods_$g --output $H/results/${g}_test.json --log-dir $H/logs/${g}_test --device $dev
  python3 eval/train/evaluate.py --methods-root $H/methods_$g --output $H/results/${g}_train.json --log-dir $H/logs/${g}_train --device $dev
}
calib() {
  python3 eval/train/evaluate.py --methods stream --k-max-divisor 4 --output $H/results/calib_train.json --log-dir $H/logs/calib_train --device $1
}
calib_diag() {
  python3 eval/train/evaluate.py --methods-root $H/methods_A --methods stream_diag --k-max-divisor 4 --output $H/results/calib_diag_train.json --log-dir $H/logs/calib_diag_train --device $1
}
if [ "$NGPU" -ge 2 ]; then
  ( run_group A cuda:0 && calib_diag cuda:0 ) > $H/logs/group_A.log 2>&1 &
  pA=$!
  ( run_group B cuda:1 && calib cuda:1 ) > $H/logs/group_B.log 2>&1 &
  pB=$!
  wait $pA || echo "group A failed"
  wait $pB || echo "group B failed"
else
  ( run_group A cuda:0 && calib_diag cuda:0 ) > $H/logs/group_A.log 2>&1 || echo "group A failed"
  ( run_group B cuda:0 && calib cuda:0 ) > $H/logs/group_B.log 2>&1 || echo "group B failed"
fi
grep -h "^\[" $H/logs/group_A.log $H/logs/group_B.log || true
date

echo "== 5. summary"
python3 $H/analyze.py
date
