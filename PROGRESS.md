# Progress

## Iteration 11 (hardening) — current state

- The hidden test now runs Qwen2.5-1.5B-Instruct itself (`eval/{train,test}/evaluate.py`). Methods are `outputs/methods/<name>/estimator.py` with `estimate(oracle, info)`. They return key-block masks and see the input only through a budgeted block-score oracle (`eval/<split>/worker.py`, isolated `python -I` process).
- The reference method `method/stream_estimator.py` implements STREAM Algorithm 2 vectorised. Baselines: `baseline/{local_window,sink_local,random_blocks}.py`.
- Documents: RULER-style needle in Paul Graham essays (2032, 4080 and 8176 tokens), with the question at depth 0.5–0.9 followed by trailing text. The check is the two needle digits. k is binary searched in [1, n/16]. Test: 72 documents; train: 36.
- Reference scores, H200 (`scoring/scores_test.json`, `scores_train.json`):

  | split | `two_token_match_rate` | `behavior_pruning_fraction` |
  |---|---|---|
  | test | 0.556 | 0.505 |
  | train | 0.417 | 0.377 |

  Preserved documents are pruned at about 91%. The baselines score 0 to 0.03.
- A budget-respecting improvement (cross-head / cross-layer sharing of the spare lookup round) scores 0.944 / 0.884 on test (z = +7.4 vs STREAM). Weaker ablations score significantly lower. All shortcut probes fail with worst values. Details are in `HARDENING.md`.
- Removed the old artifact pipeline: `method/run_stream.py`, `method/sparse_qwen.py`, `method/stream.py`, `data/niah.py`, `baseline/run_baselines.py`, `eval/evaluate_stream.py`.
- Everything below this section describes earlier iterations (pre-hardening gym).


## What Works

- Read the paper and identified STREAM as a HiP-style hierarchical sparse attention mask estimator.
- Added a PyTorch implementation of the paper's STREAM block refinement algorithm in `method/stream.py`.
- Added deterministic needle-in-a-haystack prompts, a method runner, baseline artifact generation, and an evaluator that reads saved artifacts only.
- `python validate.py` passes before the first job submission.
- GPU smoke test completed successfully: Qwen2.5-1.5B-Instruct loads locally, STREAM runs across selected layers/heads, baselines run, and `scripts/evaluate.sh` writes `scoring/scores.json`.
- Added a sparse Qwen attention patch that applies STREAM masks inside generation so the paper's `n_match = 2` behavioral preservation criterion can be measured directly.
- GPU behavioral test completed successfully: STREAM masks were applied inside Qwen generation and matched the dense model's first two greedy tokens on both reproduced prompts.

## Results

Smoke test on one 640-token prompt, layers 3 and 14, all 12 query heads:

- STREAM: top-k block recall 0.792, attention output relative error 0.000, pruning fraction 0.715, memory reduction 6847x.
- Local-window baseline: top-k block recall 0.534 at the same pruning level.
- Random-block baseline: top-k block recall 0.296 at the same pruning level.

The expanded sparse-regime run on two 1536-token prompts, layers 3/14/27, all 12 query heads, and `k=2` reached the first core-claim reproduction:

- STREAM official score: pruning fraction 0.905 versus the paper's 0.96 NIAH pruning reference.
- STREAM diagnostics: top-k block recall 0.822, attention output relative error 0.244, memory reduction 21698x.
- Local-window baseline: top-k block recall 0.307 and output relative error 0.693 at the same pruning level.
- Random-block baseline: top-k block recall 0.096 and output relative error 0.905 at the same pruning level.

This reaches `core_claim`: the paper's sparse tracing algorithm preserves useful dense-attention structure much better than simple baselines while discarding more than 90% of causal block interactions and maintaining an explicit trace-storage constraint.

Behavior-preservation run on two prompts using exhaustive `k = 1..8` search:

- STREAM: two-token match rate 1.000.
- Minimum behavior-preserving branch counts: `k=6` for the 1087-token prompt and `k=4` for the 1536-token prompt.
- Behavior-preserving pruning fraction: 0.747 average over the two prompts.

This reaches `core_claim`: the paper's actual sparse tracing algorithm executes end-to-end, preserves useful dense-attention structure under a strict trace-storage constraint, and satisfies the paper's two-token behavioral preservation criterion on the minimum reproduced NIAH setting. It does not reach `core_claim_plus` because the behavior-preserving pruning fraction is below the paper-style 90% target and no additional paper case study has been reproduced.

Longer-context job `7a2fa41e-b3b` reached `core_claim_plus` on a 4096-token NIAH prompt, layer 14, all 12 query heads, and `k=2`:

- STREAM official sparse-tracing score: pruning fraction 0.969 versus the paper's 0.96 NIAH pruning reference.
- STREAM behavior preservation: two-token match rate 1.000 and behavior-preserving pruning fraction 0.938 versus the paper's 0.90 reference.
- STREAM diagnostics: top-k block recall 0.741, attention output relative error 0.000034, memory reduction 65793x.

## Remaining

- Higher milestones would require reproducing additional paper case studies such as thought anchors and other long-context tasks, or reproducing the paper's empirical scaling fits.
- The current environment is packaged for future agents to improve the same NIAH sparse tracing target.
- Future work can sweep layers, block sizes, and `k` budgets on more prompts to improve the diagnostic dense-block recall without changing the method.

## Issues

- The upstream repository's Gemma scripts hardcode author-local checkpoint paths, so the portable reproduction uses HuggingFace Qwen2.5-1.5B-Instruct while preserving the STREAM algorithm.
- First GPU test job failed before running the method because the CUDA container exposed `python3` but not `python`. Patched scripts to call `python3` and added a `python` symlink in `environment/container.def`.
- Second GPU test job loaded Qwen successfully and reached Q/K/V projection. It failed on a Transformers version mismatch in `apply_rotary_pos_emb`; patched the call to support both old and new Qwen2 signatures.
- Corrected `memory_reduction_x` to use retained sparse block-index entries, matching STREAM trace storage, while keeping `sparse_token_area` in artifacts for auditability.
- Expanded sparse-regime job failed before STREAM scoring because HuggingFace `device_map="auto"` split the model across visible GPUs, putting rotary embeddings and projected Q/K tensors on different CUDA devices. Patched model loading to place the full 1.5B model on a single assigned device and made the rotary API dispatch signature-based.
- Retried the expanded sparse-regime job successfully after the single-device fix.
- Fixed validation after final packaging: `reference.json` now only contains paper-reference STREAM targets. The random and local-window baselines remain in `scores.json` as reproduction sanity checks, but they are not paper-reported numbers.
- Updated the official evaluator to write only paper-reference methods to `scoring/scores.json` by default. Random and local-window baselines remain generated artifacts for diagnostics.
- Sub-agent review identified that dense block recall alone was weaker than the paper's behavioral preservation rule. Patched method-side sparse attention generation and added a behavior-preservation experiment to `reference.json`.
- Behavioral test job `0dbbe8ac-659` failed inside the sparse Qwen attention patch because Transformers 5.9 Qwen2 decoder layers now unpack two attention return values, not three. Patched `method/sparse_qwen.py` to return `(attn_output, attn_weights)`.
- Behavioral retry job `11112874-479` completed, but validation failed because the evaluator emitted an unregistered diagnostic metric. It also revealed a search bookkeeping bug: a later failed sparse token sequence could overwrite the successful `k` found by binary search. Patched the evaluator and replaced binary search with an exhaustive small-`k` scan because sparse generated tokens are not guaranteed monotonic in `k`.
- Since the one-example behavior run completed in roughly four minutes, restored `scripts/run.sh` to two examples for the next test job.
- Behavioral job `36c91882-a45` completed successfully and `validate.py --compare` passed. The remaining quantitative gap is pruning under the behavioral sparse-generation criterion: 74.7% reproduced versus the 90% target encoded from the paper's claimed sparse regime.
- Continuation audit found that `reference.json` included diagnostic block-recall, output-error, and memory-ratio values that are not directly reported in the paper. Fixed the official score contract to paper-supported NIAH behavior/pruning metrics and moved those quantities under `_diagnostics_niah_sparse_tracing` in `scoring/scores.json`.
- Longer-context job `7a2fa41e-b3b` completed successfully in about 28 minutes and closed the behavior-pruning gap without changing the STREAM procedure.
- Continuation audit found that `scripts/run.sh` was only evaluating existing artifacts. Patched it to regenerate STREAM outputs, baselines, official scores, and train/test diagnostics from scratch.
- Tightened the official paper-comparison contract: `reference.json` now contains only paper-supported NIAH behavior/pruning metrics, while block recall, output error, and memory-ratio quantities remain diagnostics.
- Clarified that `behavior_pruning_fraction` is the post-prefix sparse-layer pruning fraction because the paper keeps the first decoder layers dense. New behavior artifacts also record model-wide pruning as a diagnostic.
- The prepared two-prompt rerun did not replace the current scored artifacts; final verification leaves the workspace at the completed one-prompt behavior split and documents this as the main limitation.
- Final verification fixed the official evaluator so behavior-preservation results are grouped by artifact method name instead of being hardcoded to `stream`, preserving reuse for future candidate methods.
- Final verification removed generated job logs and trajectory files from git tracking; those directories remain ignored generated artifacts.

## Deviations from Paper

- Paper NIAH model: Gemma 3 1B. Reproduction model: Qwen2.5-1.5B-Instruct, already available in the shared model cache and downloadable from HuggingFace. This is a model/resource substitution; the sparse tracing algorithm is unchanged.
- Paper scale: contexts up to 20k tokens. Completed core-claim-plus scale: one 4096-token prompt and one middle layer across all heads. A prepared two-prompt rerun did not replace the current scored artifacts, so the train/test split remains diagnostic rather than a strong hidden benchmark. The procedure and metrics remain the same.
- Paper describes binary search over `k`; the reproduction scans `k = 1..8` exhaustively and returns the first successful value because sparse generated continuations were not monotonic in earlier runs. This preserves the paper's minimum-`k` objective while avoiding invalid binary-search assumptions at the scaled setting.
