# Evaluation

## Metrics

The benchmark measures whether a compact attention artifact can preserve long-context model behavior while removing most candidate interactions on needle-in-a-haystack prompts.

- `two_token_match_rate`: fraction of prompts where the candidate artifact preserves two greedy output tokens from the unmodified model. Higher is better.
- `behavior_pruning_fraction`: fraction of valid causal block interactions removed while preserving the two-token continuation. Higher is better.
- `pruning_fraction`: fraction of valid causal block interactions removed in the tracing artifact. Higher is better only when paired with behavior preservation.

The evaluator also writes diagnostic quantities under `_diagnostics_niah_sparse_tracing`: reference block recall, attention-output relative error, and token-pair to compact-index memory ratio. These diagnostics are useful for audit and debugging, but the official reference file only uses paper-reported NIAH preservation and pruning quantities.

## Baselines and Targets

Reference targets come from the paper's needle-in-a-haystack case study: a useful compact attention artifact should discard roughly 90-96% of interactions while preserving the behaviorally relevant two-token continuation. Simple random or local-window retention baselines provide a diagnostic sanity check that high pruning alone is not enough.

## Evaluation Protocol

A candidate method should run on the deterministic needle-in-a-haystack prompts, write JSONL artifacts under `outputs/`, then run `scripts/evaluate.sh`. The evaluator reads only saved artifacts and writes `scoring/scores.json`; it does not call method code or regenerate the candidate artifact.
