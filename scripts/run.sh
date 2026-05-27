#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

python3 method/run_stream.py \
  --model-path /home/user/data/downloads/Qwen2.5-1.5B-Instruct \
  --output-dir /home/user/outputs/stream \
  --max-tokens 1536 \
  --num-examples 1 \
  --layers 3,14,27 \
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
