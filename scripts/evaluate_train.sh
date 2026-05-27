#!/bin/bash
# Visible train-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh's contract: read method-produced artifacts,
# write a scoring JSON file, and avoid importing method code.

set -e

cd /home/user

mkdir -p scoring

python3 eval/train/evaluate.py "$@"
