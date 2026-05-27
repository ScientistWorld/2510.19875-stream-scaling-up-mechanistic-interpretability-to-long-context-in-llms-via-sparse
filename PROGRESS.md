# Progress

## What Works

- Read the paper and identified STREAM as a HiP-style hierarchical sparse attention mask estimator.
- Added a PyTorch implementation of the paper's STREAM block refinement algorithm in `method/stream.py`.
- Added deterministic needle-in-a-haystack prompts, a method runner, baseline artifact generation, and an evaluator that reads saved artifacts only.
- `python validate.py` passes before the first job submission.

## Results

No compute-node results yet. The next submitted GPU test job will run STREAM on one small Qwen2.5-1.5B-Instruct needle prompt and write `scoring/scores.json`.

## Remaining

- Run the GPU smoke job and fix any container/model integration issues.
- If the smoke job succeeds, expand to more prompts, layers, and context lengths.
- Compare reproduced pruning and recall against the paper's reported sparse-tracing behavior.

## Issues

- The upstream repository's Gemma scripts hardcode author-local checkpoint paths, so the portable reproduction uses HuggingFace Qwen2.5-1.5B-Instruct while preserving the STREAM algorithm.
- First GPU test job failed before running the method because the CUDA container exposed `python3` but not `python`. Patched scripts to call `python3` and added a `python` symlink in `environment/container.def`.
- Second GPU test job loaded Qwen successfully and reached Q/K/V projection. It failed on a Transformers version mismatch in `apply_rotary_pos_emb`; patched the call to support both old and new Qwen2 signatures.

## Deviations from Paper

- Paper NIAH model: Gemma 3 1B. Reproduction model: Qwen2.5-1.5B-Instruct, already available in the shared model cache and downloadable from HuggingFace. This is a model/resource substitution; the sparse tracing algorithm is unchanged.
- Paper scale: contexts up to 20k tokens. Initial job scale: 640-token smoke test to validate the environment before spending more GPU budget. The procedure and metrics remain the same.
