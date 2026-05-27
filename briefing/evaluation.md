# Evaluation

## Metrics

The benchmark compares a sparse set of retained attention blocks against a dense block-level reference on needle-in-a-haystack prompts.

- `topk_block_recall`: fraction of dense top-k key blocks recovered by the sparse artifact. Higher is better.
- `two_token_match_rate`: fraction of prompts where sparse STREAM attention preserves two dense greedy output tokens. Higher is better.
- `mean_min_k_for_2match`: smallest retained key-block count that preserves the two-token behavior. Lower is better when match rate and pruning remain high.
- `behavior_pruning_fraction`: fraction of valid causal block interactions removed at the behavior-preserving `k`. Higher is better.
- `attention_output_rel_error`: relative norm error between dense attention output and sparse attention output for the same head. Lower is better.
- `pruning_fraction`: fraction of valid causal block interactions removed. Higher is better if recall and output error remain acceptable.
- `memory_reduction_x`: dense token-pair count divided by the retained sparse block-index entries. Higher is better.

## Baselines and Targets

Reference targets come from the paper's needle and thought-anchor case studies: sparse tracing should discard roughly 90-96% of interactions on needle retrieval, with much larger reductions in dense attention storage, while preserving behaviorally relevant paths. Simple random or local-window retention baselines provide a sanity check that high pruning alone is not enough.

## Evaluation Protocol

Run the method on the deterministic needle-in-a-haystack prompts, write JSONL artifacts under `outputs/stream/`, then run `scripts/evaluate.sh`. The evaluator reads only saved artifacts and writes `scoring/scores.json`; it does not call method code or regenerate masks. The primary behavioral artifact is `outputs/stream/behavior_records.jsonl`.
