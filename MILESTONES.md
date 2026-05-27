# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-05-27 13:05] - none
- Read the paper and extracted STREAM's hierarchical sparse attention mask algorithm.
- Implemented initial method, data, baseline, evaluation, scripts, and environment packaging.
- Validated workspace structure with `python validate.py`.

### [2026-05-27 14:00] - none
- Reviewed failed smoke-test logs; method did not start because `python` was missing in the CUDA container.
- Patched job scripts to use `python3` and updated the container to expose `python`.

### [2026-05-27 14:08] - none
- Reviewed second smoke-test logs; model loading succeeded and execution reached Q/K/V extraction.
- Patched Qwen rotary embedding application for the installed Transformers API.

### [2026-05-27 14:28] - method_runs
- Reviewed successful GPU smoke-test artifacts from job 07385372-687.
- STREAM ran end to end on Qwen2.5-1.5B-Instruct needle prompts, wrote method artifacts, ran baselines, and produced `scoring/scores.json`.
- Smoke-test STREAM recall was 0.792 versus 0.534 local-window and 0.296 random baselines at matched pruning.
- Held back from `core_claim` because the smoke test pruned 71.5%, below the sparse-regime target.

### [2026-05-27 14:38] - method_runs
- Reviewed failed expanded job 70c971e7-885.
- Diagnosed cross-device Qwen rotary tensors caused by automatic model sharding.
- Patched the runner to keep the model on one CUDA device and retried the expanded sparse-regime experiment.

### [2026-05-27 14:50] - core_claim
- Reviewed successful expanded job a0721ac0-145.
- STREAM reached 0.822 top-k block recall with 0.244 attention-output relative error while pruning 90.5% of causal block interactions.
- Matched-pruning baselines were much weaker: local-window recall 0.307 and random-block recall 0.096.
- The result supports the central claim that hierarchical sparse tracing can preserve important dense attention structure under a strong memory/pruning constraint.

### [2026-05-27 15:02] - core_claim
- Fixed validation by removing non-paper sanity baselines from `reference.json`.
- Kept the sanity baselines as generated artifacts while restricting official `scores.json` output to paper-reference methods by default.

## Stop Justification
- Completed at milestone `core_claim`.
