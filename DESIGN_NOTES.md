# Train/Test Evaluation Design Notes

> **Superseded (iteration 11 hardening).** This file describes the pre-hardening gym (artifact-reading evaluator, `data/niah.py`, `niah_sparse_tracing`). The current gym runs the model inside `eval/{train,test}/evaluate.py` with oracle-mediated mask estimators; see `HARDENING.md`, `briefing/evaluation.md` and `scoring/TARGETS.md`.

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

- The split evaluators were executed by compute jobs `6b93a63e-ea4` and `17bb4b86-f62`. The final run completed with exit code 0 and wrote `scoring/scores_train.json` and `scoring/scores_test.json`.
- The behavior-preservation artifact contains one record. Both split evaluators therefore report it only under `_split_diagnostics`; it is a real behavior check in `scoring/scores.json` but not a ranked train/test holdout until the runner produces multiple prompts/configurations. Its experiment weight was reduced after seeing this runtime signal.
- The sparse tracing split is the useful held-out signal in this artifact. It has six train and six test records for each sparse-tracing method. The proposed method scores similarly on train/test while clearly separating from the matched-budget baselines on recall and output-fidelity metrics.
- Raw pruning fraction and raw memory reduction are reported but no longer directly scored because the current diagnostic baselines use matched retained-block budgets. The scored sparse-tracing metrics now combine compression with fidelity so a method cannot win by either keeping all blocks or pruning arbitrary blocks.
- `scripts/evaluate.sh` and `eval/evaluate_stream.py` were left untouched per this iteration's scope. They may not emit the split-specific compression-adjusted sparse metrics; `eval/train/evaluate.py` and `eval/test/evaluate.py` do emit them.
