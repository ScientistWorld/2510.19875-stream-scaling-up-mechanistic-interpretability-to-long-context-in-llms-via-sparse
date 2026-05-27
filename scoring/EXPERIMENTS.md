# Experiment Overview

## niah_behavior_preservation

Tests whether a compact attention artifact can preserve the model behavior used as the practical success criterion: two consecutive greedy output tokens from the unmodified model. This experiment measures both matching success and how aggressively the candidate interaction set can be pruned while maintaining that behavior.

## niah_sparse_tracing

Tests whether a compact attention artifact can preserve important long-context retrieval structure while discarding most candidate interactions. This experiment is intended to capture the paper's central tradeoff: useful interpretability signal under a strict memory/pruning constraint.

Current reproduced setting: one deterministic retrieval prompt at a 4096-token cap, one middle transformer layer, all query heads, and matched retained-block budgets for the candidate artifact and diagnostic baselines. The official paper-comparison metric is pruning fraction, matching the paper's reported long-context compression claim. Block recall, attention-output error, memory ratio, and matched-budget baselines are retained only as diagnostics because they are useful for future method development but are not direct paper-reported numbers.

The behavior-preservation experiment applies the saved artifact during generation and reports the most compact setting that still matches the first two greedy output tokens from the unmodified model.

The current split run has only one behavior-preservation record, so the train/test harness reports that record as a diagnostic rather than ranking agents on a non-held-out singleton.
