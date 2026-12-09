#!/bin/bash
# Download all data and models needed for this environment (run on a node with internet).
#
# Idempotent: every fetch is skipped when its target already exists.
# Writes only to data/downloads/ (gitignored); works from an empty data/downloads/.
#
# Estimated total download size: ~3.1 GB (model 3.1 GB, essays 0.6 MB)

set -e

cd /home/user
mkdir -p data/downloads

# 1. Model: Qwen2.5-1.5B-Instruct (Apache-2.0)
if [ ! -e data/downloads/Qwen2.5-1.5B-Instruct/model.safetensors ]; then
  if command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir data/downloads/Qwen2.5-1.5B-Instruct
  else
    hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir data/downloads/Qwen2.5-1.5B-Instruct
  fi
fi

# 2. Haystack corpus: the Paul Graham essays used by RULER / needle-in-a-haystack
#    (49 essays from github.com/gkamradt/LLMTest_NeedleInAHaystack, pinned commit).
PG_COMMIT=021385d68d3202e37893e9d3cd29011c569abe30
if [ ! -e data/downloads/paul_graham_essays/apple.txt ]; then
  tmpdir=$(mktemp -d)
  git clone --filter=blob:none --no-checkout https://github.com/gkamradt/LLMTest_NeedleInAHaystack "$tmpdir/repo"
  git -C "$tmpdir/repo" sparse-checkout set needlehaystack/PaulGrahamEssays
  git -C "$tmpdir/repo" checkout "$PG_COMMIT"
  mkdir -p data/downloads/paul_graham_essays
  cp "$tmpdir"/repo/needlehaystack/PaulGrahamEssays/*.txt data/downloads/paul_graham_essays/
  rm -rf "$tmpdir"
fi
test "$(ls data/downloads/paul_graham_essays/*.txt | wc -l)" -eq 49
