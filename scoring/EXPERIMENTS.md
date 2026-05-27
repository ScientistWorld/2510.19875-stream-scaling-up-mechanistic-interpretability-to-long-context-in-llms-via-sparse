# Experiment Overview

## niah_behavior_preservation

Tests whether a compact attention artifact can preserve the model behavior used by the paper as its practical success criterion: two consecutive dense greedy output tokens. This experiment measures both matching success and how aggressively the attention artifact can be pruned while maintaining that behavior.

## niah_sparse_tracing

Tests whether a compact attention artifact can preserve important long-context retrieval structure while discarding most candidate interactions. This experiment is intended to capture the paper's central tradeoff: useful interpretability signal under a strict memory/pruning constraint.

Current reproduced setting: one deterministic retrieval prompt at a 4096-token cap, one middle transformer layer, all query heads, and matched retained-block budgets for the proposed sparse artifact and diagnostic baselines. The official score for this experiment is pruning fraction because that is the paper-reported quantity available for the NIAH setting. Additional block-recall, output-error, and memory-ratio diagnostics are stored in `_diagnostics_niah_sparse_tracing`.

The behavior-preservation experiment applies the saved sparse masks inside generation and scans small branch budgets (`k = 1..8`) to find the most compact artifact that still matches the first two dense greedy output tokens.
