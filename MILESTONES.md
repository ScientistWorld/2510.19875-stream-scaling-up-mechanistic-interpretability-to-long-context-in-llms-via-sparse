# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-27 14:20] - core_claim
- Existing GPU run completed the paper's STREAM hierarchical sparse attention mask estimator on deterministic needle-in-a-haystack prompts.
- STREAM recovered dense top-k block structure substantially better than diagnostic matched-pruning masks while removing more than 90% of causal block interactions.
- Added the paper's two-token behavioral preservation check for the next run; this will search for the smallest STREAM `k` that preserves dense greedy output tokens under sparse attention.

## Stop Justification
- Not stopped. Preparing an expansion job to score behavioral preservation directly.
