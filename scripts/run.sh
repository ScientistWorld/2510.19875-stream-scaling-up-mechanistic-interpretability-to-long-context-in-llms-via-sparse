#!/bin/bash
# Reference pipeline job script (runs inside the compute container, no internet).
#
#   1. install the reference method (STREAM) and the baselines under outputs/methods/
#   2. visible train slice  -> scoring/scores_train.json (copied to scoring/scores.json)
#   3. held-out test slice  -> scoring/scores_test.json
#
# Hardening experiments (variants, shortcut probes) are documented in HARDENING.md;
# their job scripts are in the git history of this file (iteration 11).

set -e

cd /home/user

rm -rf outputs/methods outputs/eval_logs
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json

bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
