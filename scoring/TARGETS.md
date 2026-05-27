# Evaluation Targets

## Primary: niah_sparse_tracing
Tests whether sparse attention artifacts retain the same important block-level connections as a dense reference on long-context retrieval prompts.
- **Metric**: `topk_block_recall` (higher is better)
- **Current target**: STREAM should substantially exceed the matched-pruning random and local-window baselines.
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: niah_sparse_tracing
Tests whether retained sparse artifacts still approximate dense attention output while removing most valid interactions.
- **Metrics**: `attention_output_rel_error` (lower is better), `pruning_fraction` (higher is better), `memory_reduction_x` (higher is better)
- **Current target**: at least 90% causal-block pruning while keeping STREAM output error far below matched-pruning baselines.
- **Run**: `bash scripts/evaluate.sh`
