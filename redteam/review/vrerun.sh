#!/bin/bash
# Review rerun on one GPU, from a copy of the final code (Paul Graham essays and Qwen2.5-1.5B-Instruct bound read-only).
cd /home/user
# 1. stored estimators (STREAM and the three static baselines) through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# 2. STREAM, HARDENING.md's best variant (stream_shared_lse), strided top-k (hierarchy removed) and the review
#    probe (strided scoring that spends the full per-row oracle budget) in one run
mkdir -p vmethods/{stream,stream_shared_lse,strided_topk,vprobe_strided_fullbudget}
cp outputs/methods/stream/estimator.py vmethods/stream/
cp redteam/hardening/methods_E/stream_shared_lse/estimator.py vmethods/stream_shared_lse/
cp redteam/hardening/methods_A/strided_topk/estimator.py vmethods/strided_topk/
cp redteam/review/vprobe_strided_fullbudget.py vmethods/vprobe_strided_fullbudget/estimator.py
python3 eval/test/evaluate.py --methods-root /home/user/vmethods --output redteam/review/vvariants_test.json
