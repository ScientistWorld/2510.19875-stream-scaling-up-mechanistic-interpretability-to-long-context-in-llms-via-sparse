# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-27 14:54] - core_claim
- Existing GPU results show the implemented STREAM hierarchical sparse attention algorithm runs end-to-end on deterministic NIAH prompts.
- Sparse tracing preserves the dense model's first two greedy output tokens on both prompts and beats matched-pruning random/local-window diagnostics on dense block recall.
- Current limitation: behavior-preserving pruning is 74.7% on the completed 1536-token setting versus the paper's 90-96% long-context pruning target, so the next job tests a longer context without changing the algorithm.
