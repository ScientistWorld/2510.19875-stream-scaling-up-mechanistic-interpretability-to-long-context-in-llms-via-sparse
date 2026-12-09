#!/bin/bash
# Install the static baselines as scored methods (no content-based selection).
#
# Usage: bash scripts/baseline.sh

set -e
cd /home/user
for name in local_window sink_local random_blocks; do
  mkdir -p "outputs/methods/$name"
  cp "baseline/$name.py" "outputs/methods/$name/estimator.py"
done
