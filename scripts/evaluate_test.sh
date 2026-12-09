#!/bin/bash
# Held-out test evaluation: every method under outputs/methods/ on the held-out
# documents -> scoring/scores_test.json. Uses only eval/test/. No arguments needed.

set -e
cd /home/user
mkdir -p scoring
python3 eval/test/evaluate.py "$@"
