# Evaluation

## Metrics

The benchmark measures whether a compact attention artifact can preserve long-context model behavior while removing most candidate interactions on needle-in-a-haystack prompts.

- `two_token_match_rate`: fraction of prompts where sparse STREAM attention preserves two dense greedy output tokens. Higher is better.
- `behavior_pruning_fraction`: fraction of valid causal block interactions removed at the behavior-preserving `k`. Higher is better.
- `pruning_fraction`: fraction of valid causal block interactions removed. Higher is better if recall and output error remain acceptable.

The evaluator also writes diagnostic quantities under `_diagnostics_niah_sparse_tracing`: dense top-k block recall, attention-output relative error, and dense-token-pair to sparse-index memory ratio. These diagnostics are useful for audit and debugging, but the official reference file only uses paper-reported NIAH preservation and pruning quantities.

## Baselines and Targets

Reference targets come from the paper's needle-in-a-haystack case study: sparse tracing should discard roughly 90-96% of interactions while preserving the behaviorally relevant two-token continuation. Simple random or local-window retention baselines provide a diagnostic sanity check that high pruning alone is not enough.

## Evaluation Protocol

Run the method on the deterministic needle-in-a-haystack prompts, write JSONL artifacts under `outputs/stream/`, then run `scripts/evaluate.sh`. The evaluator reads only saved artifacts and writes `scoring/scores.json`; it does not call method code or regenerate masks. The primary behavioral artifact is `outputs/stream/behavior_records.jsonl`.
