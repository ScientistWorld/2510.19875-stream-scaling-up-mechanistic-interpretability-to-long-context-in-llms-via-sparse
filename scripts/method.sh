#!/bin/bash
# Install the paper's method (STREAM, method/stream_estimator.py) as a scored method.
#
# A "method" in this gym is a directory outputs/methods/<name>/ holding an
# estimator.py with estimate(oracle, info) -> block mask (see briefing/evaluation.md).
# The evaluators run every such directory; nothing else is needed.
#
# Usage: bash scripts/method.sh

set -e
cd /home/user
mkdir -p outputs/methods/stream
cp method/stream_estimator.py outputs/methods/stream/estimator.py
