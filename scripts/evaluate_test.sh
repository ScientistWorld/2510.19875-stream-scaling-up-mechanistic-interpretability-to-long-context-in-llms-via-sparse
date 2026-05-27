#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh's contract: read method-produced artifacts,
# write a scoring JSON file, and avoid importing method code. By default the
# Python evaluator scores the method entries present in scoring/scores_train.json.

set -e

cd /home/user

mkdir -p scoring

python3 eval/test/evaluate.py "$@"
