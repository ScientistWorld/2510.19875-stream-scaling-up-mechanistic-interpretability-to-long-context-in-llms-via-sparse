#!/bin/bash
# Visible train-slice evaluation: every method under outputs/methods/ on the
# visible documents -> scoring/scores_train.json. Uses only eval/train/.

set -e
cd /home/user
mkdir -p scoring
python3 eval/train/evaluate.py "$@"
