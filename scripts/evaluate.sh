#!/bin/bash
# Agent-side evaluation: scores every method under outputs/methods/ on the
# visible train documents and writes scoring/scores.json.
#
# Self-contained: uses only eval/ (never method/). Runs the model on a GPU.
#
# Usage:
#   bash scripts/evaluate.sh                    # all methods on disk
#   bash scripts/evaluate.sh --methods stream   # a subset

set -e
cd /home/user
mkdir -p scoring
python3 eval/train/evaluate.py --output scoring/scores.json --log-dir outputs/eval_logs/dev "$@"
