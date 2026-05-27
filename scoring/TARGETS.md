# Evaluation Targets

## Primary: niah_behavior_preservation
Tests whether sparse attention preserves the original model's next-token behavior under the paper's two-token matching rule.
- **Metrics**: `two_token_match_rate` (higher is better), `mean_min_k_for_2match` (lower is better), `behavior_pruning_fraction` (higher is better)
- **Current target**: sparse STREAM generation should match two dense greedy tokens while pruning at least 90% of valid block interactions.
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Diagnostic: niah_sparse_tracing
Tests whether sparse attention artifacts retain the same important block-level connections as a dense reference on long-context retrieval prompts.
- **Metric**: `topk_block_recall` (higher is better)
- **Current target**: STREAM should approach the paper's sparse-tracing recall target under strong pruning. Diagnostic matched-pruning baselines are generated under `outputs/baseline/` but are not paper-reference methods in `scoring/scores.json`.
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: niah_sparse_tracing
Tests whether retained sparse artifacts still approximate dense attention output while removing most valid interactions.
- **Metrics**: `attention_output_rel_error` (lower is better), `pruning_fraction` (higher is better), `memory_reduction_x` (higher is better)
- **Current target**: at least 90% causal-block pruning while keeping STREAM output error near the paper-reference target.
- **Run**: `bash scripts/evaluate.sh`
