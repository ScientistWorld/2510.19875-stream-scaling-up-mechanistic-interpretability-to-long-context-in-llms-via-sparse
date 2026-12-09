#!/bin/bash
# Reproduce the reference end to end: install STREAM and the baselines as
# methods, then score them on the visible documents (scoring/scores.json).
# The held-out split is scored by scripts/evaluate_test.sh.

set -e
cd /home/user
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
