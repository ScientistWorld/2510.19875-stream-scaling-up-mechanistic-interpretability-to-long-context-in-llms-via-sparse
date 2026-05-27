# Evaluation Targets

## Primary: niah_behavior_preservation
Tests whether a compact attention artifact preserves the original model's next-token behavior under the paper's two-token matching rule.
- **Metrics**: `two_token_match_rate` (higher is better), `behavior_pruning_fraction` (higher is better)
- **Current target**: candidate generation should match two greedy tokens from the unmodified model while pruning at least 90% of valid causal block interactions. Model-wide pruning is tracked as a diagnostic in split score files when available.
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Diagnostic: niah_sparse_tracing
Tests whether compact attention artifacts remove most valid interactions on long-context retrieval prompts.
- **Official metric**: `pruning_fraction` (higher is better)
- **Current target**: candidate artifacts should approach the paper's reported 90-96% NIAH pruning range. Diagnostic block recall, attention-output error, memory ratio, and matched-pruning baselines are written under `_diagnostics_niah_sparse_tracing`, but they are not paper-reference metrics.
- **Run**: `bash scripts/evaluate.sh`
