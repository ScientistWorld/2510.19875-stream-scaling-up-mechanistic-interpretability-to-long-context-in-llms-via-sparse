# Train/Test Evaluation Design Notes

## Checks performed

- Read `eval/train/evaluate.py` and `eval/test/evaluate.py` side by side for copy-paste errors, output paths, method discovery, and method-code imports.
- Checked `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` with `bash -n`.
- Grepped for train/test cross-imports, hardcoded method defaults in the split scripts, paper-agreement metric names, and early `scoring/scores_train.json` / `scoring/scores_test.json` stubs.
- Confirmed the split evaluators read saved JSONL artifacts from `outputs/` rather than regenerating STREAM masks or importing `method/`.

## Changes made

- Fixed a shortcut risk in both split evaluators: train/test assignment no longer hashes the contestant-controlled `method` field. The split is now based on example and configuration identity, so renaming a method cannot move records between visible and held-out slices.
- Promoted sparse-tracing fidelity metrics into the official train/test score output: `topk_block_recall`, `attention_output_rel_error`, and `memory_reduction_x` are now emitted beside `pruning_fraction`.
- Updated `scoring/reference.json` so every scored metric has `higher_is_better`, `coefficient`, and `description`.
- Added scored fidelity/error constraints to `niah_sparse_tracing`. This makes high pruning alone insufficient: a shortcut that keeps a tiny or arbitrary mask should lose recall and/or increase output error.
- Kept test method selection method-agnostic but ignored diagnostic experiments when deriving the method list from `scores_train.json`, preventing `_split_diagnostics` entries from affecting held-out scoring.

## Remaining runtime concerns for the next iteration

- The current reproduced behavior artifact appears to contain only one behavior-preservation record. With a singleton, both split evaluators must score that same behavior record, so `niah_behavior_preservation` is not a strong train/test holdout until the runner produces multiple prompts/configurations.
- The sparse tracing split is stronger because it has many per-head records, but it is still one prompt in the current run. A future runner pass should prefer multiple needle depths, context lengths, or seeds so the held-out slice can test configuration-level generalization rather than only head-level variation.
- `scripts/evaluate.sh` and `eval/evaluate_stream.py` were left untouched per this iteration's scope. They may not emit the newly promoted sparse fidelity metrics; the split evaluators do emit them.
- I did not execute either evaluator or generate numbers in this pass.
