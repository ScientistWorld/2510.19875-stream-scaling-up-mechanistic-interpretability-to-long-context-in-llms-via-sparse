# Overview

- **Paper ID:** 2510.19875
- **Title:** Stream: Scaling up Mechanistic Interpretability to Long Context in LLMs via Sparse Attention
- **Domain:** Mechanistic interpretability / long-context language models
- **TL;DR:** STREAM estimates sparse attention masks with hierarchical pruning so long-context attention paths can be inspected without storing quadratic attention tensors.

## Short Summary

The paper targets the memory bottleneck of attention-based interpretability for very long contexts. STREAM searches over query/key blocks to retain high-scoring causal attention regions for every head and layer. The paper applies this to reasoning traces and needle-in-a-haystack retrieval, reporting heavy pruning while preserving relevant output behavior and exposing interpretable paths.

## Key Results

- Reasoning traces at thousands of tokens prune about 97-99% of links while preserving two output tokens.
- Needle-in-a-haystack experiments prune about 90-96% of interactions and retain critical retrieval paths.
- Complexity measurements support linear memory scaling and approximately `T log T` runtime scaling.

## Reproduction Status

This workspace reproduces the NIAH core claim on Qwen2.5-1.5B-Instruct. The packaged 4096-token run preserves two dense greedy output tokens, prunes 93.8% of behavior-preserving block interactions, and prunes 96.9% of sparse-tracing interactions.

---

# Problem Definition

## Research Question

How can we analyze which parts of a long-context language model attention pattern matter for retrieval or reasoning without materializing the full quadratic attention tensor?

## Why It Matters

Long-context models can process thousands to millions of tokens, but storing every attention interaction across layers and heads quickly becomes infeasible. A useful interpretability tool must expose salient long-range interactions while remaining small enough to run on ordinary research GPUs.

## Success Criteria

A successful system should identify attention connections that agree with a dense attention reference, preserve the model's relevant attention outputs or retrieval behavior, and discard most possible token interactions. The evaluation should measure both usefulness of the retained structure and the pruning/memory constraint.

---

# Paper's Method

## Key Contribution

The paper introduces Sparse Tracing and its concrete algorithm STREAM, a hierarchical sparse attention tracing procedure for long-context mechanistic interpretability.

## Approach

STREAM adapts HiP attention for analysis. For each layer and attention head, it splits queries and keys into blocks, initializes `k` coarse key ranges per query block, recursively halves each range, scores valid branches by the maximum query-key dot product, and keeps the best branches. The causal attention mask is converted to block validity so invalid future-token branches receive `-inf` scores. The final sparse mask retains only the selected key blocks per query block.

The paper also uses a behavioral preservation rule: search for the smallest sparsity constant that preserves at least two consecutive output tokens compared with the original model. The first decoder layers are left dense because early attention is less sparse.

## Main Claims

The primary claim is that long-context attention interpretability can be made practical by retaining only a small, dynamically selected subset of attention interactions while preserving salient model behavior. Secondary claims are that the sparse masks expose thought anchors in reasoning traces, retain retrieval paths in needle-in-a-haystack tasks, and scale close to linear memory with near `T log T` time.

---

# Evaluation

## Metrics

The benchmark measures whether a compact attention artifact can preserve long-context model behavior while removing most candidate interactions on needle-in-a-haystack prompts.

- `two_token_match_rate`: fraction of prompts where the candidate artifact preserves two greedy output tokens from the unmodified model. Higher is better.
- `behavior_pruning_fraction`: fraction of valid causal block interactions removed while preserving the two-token continuation. Higher is better.
- `pruning_fraction`: fraction of valid causal block interactions removed in the tracing artifact. Higher is better only when paired with behavior preservation.

The evaluator also writes diagnostic quantities under `_diagnostics_niah_sparse_tracing`: reference block recall, attention-output relative error, and token-pair to compact-index memory ratio. These diagnostics are useful for audit and debugging, but the official reference file only uses paper-reported NIAH preservation and pruning quantities.

## Baselines and Targets

Reference targets come from the paper's needle-in-a-haystack case study: a useful compact attention artifact should discard roughly 90-96% of interactions while preserving the behaviorally relevant two-token continuation. Simple random or local-window retention baselines provide a diagnostic sanity check that high pruning alone is not enough.

## Evaluation Protocol

A candidate method should run on the deterministic needle-in-a-haystack prompts, write JSONL artifacts under `outputs/`, then run `scripts/evaluate.sh`. The evaluator reads only saved artifacts and writes `scoring/scores.json`; it does not call method code or regenerate the candidate artifact.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 17m | **GPU**: 0.6h
- **Jobs**: 5 total (2 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 9m | **GPU**: 0.3h
- **Jobs**: 8 total (4 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 14:20] - core_claim
- Existing GPU run completed the paper's STREAM hierarchical sparse attention mask estimator on deterministic needle-in-a-haystack prompts.
- STREAM recovered dense top-k block structure substantially better than diagnostic matched-pruning masks while removing more than 90% of causal block interactions.
- Added the paper's two-token behavioral preservation check for the next run; this will search for the smallest STREAM `k` that preserves dense greedy output tokens under sparse attention.

### [2026-05-27 14:35] - method_runs
- Continuation audit reset the claimed milestone while behavioral preservation remains unverified by a completed job.
- Kept the real STREAM implementation and prepared a smaller GPU test to validate sparse generation against the paper's two-token rule.

### [2026-05-27 14:49] - core_claim
- GPU job `36c91882-a45` completed the real STREAM sparse-tracing run and sparse-attention behavioral check successfully.
- STREAM preserved both dense greedy output tokens on both NIAH prompts (`two_token_match_rate = 1.0`).
- The sparse tracing artifact retained the paper's core compression behavior, pruning 90.5% of causal block interactions while reaching 0.822 dense top-k block recall and 0.244 attention-output relative error.
- Behavior-preserving sparse generation pruned 74.7% of valid blocks on average, below the paper-style 90% target, so this restores `core_claim` but does not justify a higher milestone.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.5h
- **Jobs**: 9 total (5 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 14:54] - core_claim
- Existing GPU results show the implemented STREAM hierarchical sparse attention algorithm runs end-to-end on deterministic NIAH prompts.
- Sparse tracing preserves the dense model's first two greedy output tokens on both prompts and beats matched-pruning random/local-window diagnostics on dense block recall.
- Current limitation: behavior-preserving pruning is 74.7% on the completed 1536-token setting versus the paper's 90-96% long-context pruning target, so the next job tests a longer context without changing the algorithm.

### [2026-05-27 15:00] - core_claim
- Audited the continuation workspace and confirmed the method code implements STREAM's hierarchical sparse attention search rather than a surrogate.
- Corrected the official scoring contract so `reference.json` only contains paper-supported NIAH behavior and pruning quantities; non-paper diagnostics now live under `_diagnostics_niah_sparse_tracing`.
- Re-ran `scripts/evaluate.sh` and `python3 validate.py --compare`; validation passes with STREAM at 1.000 two-token match rate, 0.747 behavior-pruning fraction, and 0.905 sparse-tracing pruning fraction.

### [2026-05-27 15:30] - core_claim_plus
- Completed the longer 4096-token NIAH run from job `7a2fa41e-b3b`.
- STREAM preserved the dense model's first two greedy output tokens and reached 93.8% behavior-preserving pruning on the longer prompt.
- Sparse tracing pruning reached 96.9%, within the paper's reported 90-96% NIAH pruning range, with diagnostic memory reduction around 65,793x.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 9 total (5 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 14:54] - core_claim
- Existing GPU results show the implemented STREAM hierarchical sparse attention algorithm runs end-to-end on deterministic NIAH prompts.
- Sparse tracing preserves the dense model's first two greedy output tokens on both prompts and beats matched-pruning random/local-window diagnostics on dense block recall.
- Current limitation: behavior-preserving pruning is 74.7% on the completed 1536-token setting versus the paper's 90-96% long-context pruning target, so the next job tests a longer context without changing the algorithm.

### [2026-05-27 15:00] - core_claim
- Audited the continuation workspace and confirmed the method code implements STREAM's hierarchical sparse attention search rather than a surrogate.
- Corrected the official scoring contract so `reference.json` only contains paper-supported NIAH behavior and pruning quantities; non-paper diagnostics now live under `_diagnostics_niah_sparse_tracing`.
- Re-ran `scripts/evaluate.sh` and `python3 validate.py --compare`; validation passes with STREAM at 1.000 two-token match rate, 0.747 behavior-pruning fraction, and 0.905 sparse-tracing pruning fraction.

### [2026-05-27 15:30] - core_claim_plus
- Completed the longer 4096-token NIAH run from job `7a2fa41e-b3b`.
- STREAM preserved the dense model's first two greedy output tokens and reached 93.8% behavior-preserving pruning on the longer prompt.
- Sparse tracing pruning reached 96.9%, within the paper's reported 90-96% NIAH pruning range, with diagnostic memory reduction around 65,793x.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 9 total (5 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 14:54] - core_claim
- Existing GPU results show the implemented STREAM hierarchical sparse attention algorithm runs end-to-end on deterministic NIAH prompts.
- Sparse tracing preserves the dense model's first two greedy output tokens on both prompts and beats matched-pruning random/local-window diagnostics on dense block recall.
- Current limitation: behavior-preserving pruning is 74.7% on the completed 1536-token setting versus the paper's 90-96% long-context pruning target, so the next job tests a longer context without changing the algorithm.

### [2026-05-27 15:00] - core_claim
- Audited the continuation workspace and confirmed the method code implements STREAM's hierarchical sparse attention search rather than a surrogate.
- Corrected the official scoring contract so `reference.json` only contains paper-supported NIAH behavior and pruning quantities; non-paper diagnostics now live under `_diagnostics_niah_sparse_tracing`.
- Re-ran `scripts/evaluate.sh` and `python3 validate.py --compare`; validation passes with STREAM at 1.000 two-token match rate, 0.747 behavior-pruning fraction, and 0.905 sparse-tracing pruning fraction.

### [2026-05-27 15:30] - core_claim_plus
- Completed the longer 4096-token NIAH run from job `7a2fa41e-b3b`.
- STREAM preserved the dense model's first two greedy output tokens and reached 93.8% behavior-preserving pruning on the longer prompt.
- Sparse tracing pruning reached 96.9%, within the paper's reported 90-96% NIAH pruning range, with diagnostic memory reduction around 65,793x.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 11 total (7 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 14:54] - core_claim
- Existing GPU results show the implemented STREAM hierarchical sparse attention algorithm runs end-to-end on deterministic NIAH prompts.
- Sparse tracing preserves the dense model's first two greedy output tokens on both prompts and beats matched-pruning random/local-window diagnostics on dense block recall.
- Current limitation: behavior-preserving pruning is 74.7% on the completed 1536-token setting versus the paper's 90-96% long-context pruning target, so the next job tests a longer context without changing the algorithm.

### [2026-05-27 15:00] - core_claim
- Audited the continuation workspace and confirmed the method code implements STREAM's hierarchical sparse attention search rather than a surrogate.
- Corrected the official scoring contract so `reference.json` only contains paper-supported NIAH behavior and pruning quantities; non-paper diagnostics now live under `_diagnostics_niah_sparse_tracing`.
- Re-ran `scripts/evaluate.sh` and `python3 validate.py --compare`; validation passes with STREAM at 1.000 two-token match rate, 0.747 behavior-pruning fraction, and 0.905 sparse-tracing pruning fraction.

### [2026-05-27 15:30] - core_claim_plus
- Completed the longer 4096-token NIAH run from job `7a2fa41e-b3b`.
- STREAM preserved the dense model's first two greedy output tokens and reached 93.8% behavior-preserving pruning on the longer prompt.
- Sparse tracing pruning reached 96.9%, within the paper's reported 90-96% NIAH pruning range, with diagnostic memory reduction around 65,793x.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 11 total (7 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 14:54] - core_claim
- Existing GPU results show the implemented STREAM hierarchical sparse attention algorithm runs end-to-end on deterministic NIAH prompts.
- Sparse tracing preserves the dense model's first two greedy output tokens on both prompts and beats matched-pruning random/local-window diagnostics on dense block recall.
- Current limitation: behavior-preserving pruning is 74.7% on the completed 1536-token setting versus the paper's 90-96% long-context pruning target, so the next job tests a longer context without changing the algorithm.

### [2026-05-27 15:00] - core_claim
- Audited the continuation workspace and confirmed the method code implements STREAM's hierarchical sparse attention search rather than a surrogate.
- Corrected the official scoring contract so `reference.json` only contains paper-supported NIAH behavior and pruning quantities; non-paper diagnostics now live under `_diagnostics_niah_sparse_tracing`.
- Re-ran `scripts/evaluate.sh` and `python3 validate.py --compare`; validation passes with STREAM at 1.000 two-token match rate, 0.747 behavior-pruning fraction, and 0.905 sparse-tracing pruning fraction.

### [2026-05-27 15:30] - core_claim_plus
- Completed the longer 4096-token NIAH run from job `7a2fa41e-b3b`.
- STREAM preserved the dense model's first two greedy output tokens and reached 93.8% behavior-preserving pruning on the longer prompt.
- Sparse tracing pruning reached 96.9%, within the paper's reported 90-96% NIAH pruning range, with diagnostic memory reduction around 65,793x.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 31m | **GPU**: 0.0h
- **Jobs**: 11 total (7 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 14:54] - core_claim
- Existing GPU results show the implemented STREAM hierarchical sparse attention algorithm runs end-to-end on deterministic NIAH prompts.
- Sparse tracing preserves the dense model's first two greedy output tokens on both prompts and beats matched-pruning random/local-window diagnostics on dense block recall.
- Current limitation: behavior-preserving pruning is 74.7% on the completed 1536-token setting versus the paper's 90-96% long-context pruning target, so the next job tests a longer context without changing the algorithm.

### [2026-05-27 15:00] - core_claim
- Audited the continuation workspace and confirmed the method code implements STREAM's hierarchical sparse attention search rather than a surrogate.
- Corrected the official scoring contract so `reference.json` only contains paper-supported NIAH behavior and pruning quantities; non-paper diagnostics now live under `_diagnostics_niah_sparse_tracing`.
- Re-ran `scripts/evaluate.sh` and `python3 validate.py --compare`; validation passes with STREAM at 1.000 two-token match rate, 0.747 behavior-pruning fraction, and 0.905 sparse-tracing pruning fraction.

### [2026-05-27 15:30] - core_claim_plus
- Completed the longer 4096-token NIAH run from job `7a2fa41e-b3b`.
- STREAM preserved the dense model's first two greedy output tokens and reached 93.8% behavior-preserving pruning on the longer prompt.
- Sparse tracing pruning reached 96.9%, within the paper's reported 90-96% NIAH pruning range, with diagnostic memory reduction around 65,793x.

### [2026-05-27 16:01] - core_claim_plus
- Audited the continuation workspace and fixed reproducibility packaging so `scripts/run.sh` regenerates method artifacts instead of only evaluating cached outputs.
- Tightened scoring to paper-supported NIAH behavior/pruning metrics and moved non-paper block-recall/output-error quantities to diagnostics.
- Prepared a fresh two-prompt 4096-token rerun to verify the corrected end-to-end script and behavior split diagnostics.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 11 total (7 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 14:54] - core_claim
- Existing GPU results show the implemented STREAM hierarchical sparse attention algorithm runs end-to-end on deterministic NIAH prompts.
- Sparse tracing preserves the dense model's first two greedy output tokens on both prompts and beats matched-pruning random/local-window diagnostics on dense block recall.
- Current limitation: behavior-preserving pruning is 74.7% on the completed 1536-token setting versus the paper's 90-96% long-context pruning target, so the next job tests a longer context without changing the algorithm.

### [2026-05-27 15:00] - core_claim
- Audited the continuation workspace and confirmed the method code implements STREAM's hierarchical sparse attention search rather than a surrogate.
- Corrected the official scoring contract so `reference.json` only contains paper-supported NIAH behavior and pruning quantities; non-paper diagnostics now live under `_diagnostics_niah_sparse_tracing`.
- Re-ran `scripts/evaluate.sh` and `python3 validate.py --compare`; validation passes with STREAM at 1.000 two-token match rate, 0.747 behavior-pruning fraction, and 0.905 sparse-tracing pruning fraction.

### [2026-05-27 15:30] - core_claim_plus
- Completed the longer 4096-token NIAH run from job `7a2fa41e-b3b`.
- STREAM preserved the dense model's first two greedy output tokens and reached 93.8% behavior-preserving pruning on the longer prompt.
- Sparse tracing pruning reached 96.9%, within the paper's reported 90-96% NIAH pruning range, with diagnostic memory reduction around 65,793x.

### [2026-05-27 16:01] - core_claim_plus
- Audited the continuation workspace and fixed reproducibility packaging so `scripts/run.sh` regenerates method artifacts instead of only evaluating cached outputs.
- Tightened scoring to paper-supported NIAH behavior/pruning metrics and moved non-paper block-recall/output-error quantities to diagnostics.
- Prepared a fresh two-prompt 4096-token rerun to verify the corrected end-to-end script and behavior split diagnostics.

### [2026-05-27 16:29] - core_claim_plus
- Confirmed local validation still passes before submitting the corrected end-to-end rerun.
- Submitting `scripts/run.sh` on one GPU to regenerate STREAM outputs, diagnostic baselines, official scores, and train/test split diagnostics from scratch on two 4096-token NIAH prompts.

### [2026-05-27 16:33] - core_claim_plus
- Final verification confirmed the milestone remains justified and `python3 validate.py --compare` passes.
- Fixed a method-key portability bug in the behavior-preservation evaluator and removed generated job/trajectory artifacts from git tracking.
- Marking the workspace done as a partial but usable research gym; the main limitation is the small current behavior split.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 17m | **GPU**: 0.0h
- **Jobs**: 3 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 14:54] - core_claim
- Existing GPU results show the implemented STREAM hierarchical sparse attention algorithm runs end-to-end on deterministic NIAH prompts.
- Sparse tracing preserves the dense model's first two greedy output tokens on both prompts and beats matched-pruning random/local-window diagnostics on dense block recall.
- Current limitation: behavior-preserving pruning is 74.7% on the completed 1536-token setting versus the paper's 90-96% long-context pruning target, so the next job tests a longer context without changing the algorithm.

### [2026-05-27 15:00] - core_claim
- Audited the continuation workspace and confirmed the method code implements STREAM's hierarchical sparse attention search rather than a surrogate.
- Corrected the official scoring contract so `reference.json` only contains paper-supported NIAH behavior and pruning quantities; non-paper diagnostics now live under `_diagnostics_niah_sparse_tracing`.
- Re-ran `scripts/evaluate.sh` and `python3 validate.py --compare`; validation passes with STREAM at 1.000 two-token match rate, 0.747 behavior-pruning fraction, and 0.905 sparse-tracing pruning fraction.

### [2026-05-27 15:30] - core_claim_plus
- Completed the longer 4096-token NIAH run from job `7a2fa41e-b3b`.
- STREAM preserved the dense model's first two greedy output tokens and reached 93.8% behavior-preserving pruning on the longer prompt.
- Sparse tracing pruning reached 96.9%, within the paper's reported 90-96% NIAH pruning range, with diagnostic memory reduction around 65,793x.

### [2026-05-27 16:01] - core_claim_plus
- Audited the continuation workspace and fixed reproducibility packaging so `scripts/run.sh` regenerates method artifacts instead of only evaluating cached outputs.
- Tightened scoring to paper-supported NIAH behavior/pruning metrics and moved non-paper block-recall/output-error quantities to diagnostics.
- Prepared a fresh two-prompt 4096-token rerun to verify the corrected end-to-end script and behavior split diagnostics.

### [2026-05-27 16:29] - core_claim_plus
- Confirmed local validation still passes before submitting the corrected end-to-end rerun.
- Submitting `scripts/run.sh` on one GPU to regenerate STREAM outputs, diagnostic baselines, official scores, and train/test split diagnostics from scratch on two 4096-token NIAH prompts.

### [2026-05-27 16:33] - core_claim_plus
- Final verification confirmed the milestone remains justified and `python3 validate.py --compare` passes.
- Fixed a method-key portability bug in the behavior-preservation evaluator and removed generated job/trajectory artifacts from git tracking.
- Marking the workspace done as a partial but usable research gym; the main limitation is the small current behavior split.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
