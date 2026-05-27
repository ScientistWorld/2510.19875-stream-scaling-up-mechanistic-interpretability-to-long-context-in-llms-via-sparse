#!/bin/bash
# Run diagnostic sanity baselines.
#
# These baselines are not paper-reported methods; they are sanity checks used
# in PROGRESS.md to verify that STREAM beats trivial matched-pruning masks.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

python3 baseline/run_baselines.py "$@"
bash scripts/evaluate.sh
