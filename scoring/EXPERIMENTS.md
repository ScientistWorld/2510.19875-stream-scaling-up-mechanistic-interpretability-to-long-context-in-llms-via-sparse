# Experiment Overview

## niah_behavior_preservation

Tests whether a compact attention artifact can preserve the model behavior used by the paper as its practical success criterion: two consecutive dense greedy output tokens. This experiment measures both matching success and how aggressively the attention artifact can be pruned while maintaining that behavior.

## niah_sparse_tracing

Tests whether a compact attention artifact can preserve important long-context retrieval structure while discarding most candidate interactions. This experiment is intended to capture the paper's central tradeoff: useful interpretability signal under a strict memory/pruning constraint.

Current reproduced setting: two deterministic 1536-token retrieval prompts, three transformer layers, all query heads, and matched retained-block budgets for the proposed sparse artifact and baselines.
