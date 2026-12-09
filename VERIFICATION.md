# Verification Report

> **Superseded (iteration 11 hardening).** This file describes the pre-hardening gym (artifact-reading evaluator, `data/niah.py`, `niah_sparse_tracing`). The current gym runs the model inside `eval/{train,test}/evaluate.py` with oracle-mediated mask estimators; see `HARDENING.md`, `briefing/evaluation.md` and `scoring/TARGETS.md`.

## Initial Assessment

The workspace started at `core_claim_plus`. The claimed milestone is justified: the implemented method is a faithful STREAM-style hierarchical sparse attention tracing implementation, the reproduced NIAH setting preserves the dense model's first two greedy tokens, and `scoring/scores.json` reports both the benefit metric (`pruning_fraction`) and the behavioral constraint (`two_token_match_rate` plus behavior-preserving pruning).

The current scored artifacts are from the completed 4096-token run with one behavior-preservation prompt. A later prepared two-prompt rerun did not replace those artifacts, so the train/test split remains diagnostic rather than a strong hidden benchmark.

## Issues Found

- Critical: `eval/evaluate_stream.py` hardcoded behavior-preservation results under the method key `stream`. A future method emitting valid behavior artifacts under another method name would be misreported.
- Minor: Generated job logs and trajectory files were still tracked by git even though `jobs/` and `trajectory/` are ignored generated-output directories.
- Minor: The held-out split has only one behavior-preservation record in the current artifacts, so it cannot provide a meaningful hidden behavior ranking yet.

## Fixes Applied

- Fixed `eval/evaluate_stream.py` to group behavior-preservation records by their artifact `method` field, matching the tracing evaluator behavior.
- Removed generated job and trajectory artifacts from git tracking while leaving local ignored files available for audit.
- Removed generated Python cache files from the workspace.
- Verified the HuggingFace model page resolves with HTTP 200, `scripts/download.sh` is self-contained and `shared/`-free, eval/data do not import from `method/`, and `python3 validate.py --compare` passes.

## Final Judgment

The workspace is ready for improve-mode gym use and partially ready for from-scratch mode. The main score captures the paper's central tradeoff: preserve model behavior while pruning most long-context attention interactions. The benchmark is still small and scaled, so future agents should treat the train/test split as diagnostics until more behavior-preservation prompts are generated.

- Milestone: core_claim_plus
- Ready for gym use: partial
- Confidence: medium
- Key limitation: scaled Qwen needle-in-a-haystack reproduction with one completed behavior prompt; train/test split is diagnostic-only until more behavior records are produced.
