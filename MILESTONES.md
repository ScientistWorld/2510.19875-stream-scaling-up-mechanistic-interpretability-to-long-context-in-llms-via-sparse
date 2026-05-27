# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-27 14:20] - core_claim
- Existing GPU run completed the paper's STREAM hierarchical sparse attention mask estimator on deterministic needle-in-a-haystack prompts.
- STREAM recovered dense top-k block structure substantially better than diagnostic matched-pruning masks while removing more than 90% of causal block interactions.
- Added the paper's two-token behavioral preservation check for the next run; this will search for the smallest STREAM `k` that preserves dense greedy output tokens under sparse attention.

### [2026-05-27 14:35] - method_runs
- Continuation audit reset the claimed milestone while behavioral preservation remains unverified by a completed job.
- Kept the real STREAM implementation and prepared a smaller GPU test to validate sparse generation against the paper's two-token rule.

## Stop Justification
- Not stopped. Preparing an expansion job to score behavioral preservation directly.
