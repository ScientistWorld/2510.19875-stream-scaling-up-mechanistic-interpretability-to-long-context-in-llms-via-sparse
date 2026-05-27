# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification
- Reached `core_claim`: the paper's actual STREAM/HiP-style hierarchical sparse attention algorithm runs end-to-end and preserves the paper's two-token behavioral criterion on the minimum reproduced setting. Higher milestones would require broader task coverage or stronger behavior-preserving pruning.
