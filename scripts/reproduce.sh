#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

python3 method/run_stream.py \
  --model-path /home/user/data/downloads/Qwen2.5-1.5B-Instruct \
  --output-dir /home/user/outputs/stream \
  --max-tokens 4096 \
  --num-examples 2 \
  --context-repetitions 320,280 \
  --depths 0.50,0.75 \
  --seeds 23,29 \
  --layers 14 \
  --b-q 32 \
  --b-k 32 \
  --k 2 \
  --behavior-check \
  --behavior-tokens 2 \
  --behavior-max-k 8 \
  --dense-prefix-layers 3
python3 baseline/run_baselines.py \
  --stream-records /home/user/outputs/stream/stream_records.jsonl \
  --output-dir /home/user/outputs/baseline
bash scripts/evaluate.sh
