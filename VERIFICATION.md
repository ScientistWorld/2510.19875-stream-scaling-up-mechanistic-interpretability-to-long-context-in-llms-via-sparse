# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with a completed 4096-token needle-in-a-haystack reproduction, working method and baseline artifacts, and `python3 validate.py --compare` passing. The claimed milestone is justified: the implemented method runs end-to-end and reproduces the core paper claim on the packaged scaled setting, with behavior preservation and high pruning both present in `scoring/scores.json`.

## Issues Found

- Critical: Strictly method-agnostic documentation leaked paper-specific implementation wording, including method names, sparse masks, branch budgets, and output-path details. This would compromise from-scratch mode.
- Minor: `scoring/reference.json` weighted the pruning-only tracing experiment more heavily than behavior preservation. That over-rewarded an easy-to-game benefit metric relative to the constraint the paper is designed to preserve.
- Minor: The current train/test split artifacts are diagnostic-only because the completed run has one behavior-preservation record. Validation passes, but the hidden split should be regenerated after the prepared two-prompt rerun for stronger anti-shortcut scoring.

## Fixes Applied

- Rewrote method-agnostic and method-safe guidance in `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to describe the problem and allowed research direction without revealing implementation mechanics.
- Rebalanced `scoring/reference.json` weights to emphasize `niah_behavior_preservation` (`0.7`) over pruning-only `niah_sparse_tracing` (`0.3`), while keeping coefficients on scientific quantities rather than reproduction error.
- Cleaned method-specific wording from data, baseline, and eval docstrings without changing working interfaces.
- Verified the HuggingFace model URL resolves, `scripts/download.sh` is `shared/`-free with a paired real fetch, eval remains independent from `method/`, and `python3 validate.py --compare` passes.

## Final Judgment

The workspace is usable as a research gym in improve mode and partially usable in from-scratch mode. The core score now measures the real tradeoff: preserve the model continuation while pruning most candidate attention interactions. The main remaining limitation is the small scaled reproduction and diagnostic-only held-out split; future iterations should run the already-prepared two-prompt job before relying heavily on train/test comparisons.

- Milestone: core_claim_plus
- Ready for gym use: partial
- Confidence: medium
- Key limitation: scaled Qwen needle-in-a-haystack reproduction with one completed behavior prompt; train/test split is diagnostic-only until the prepared two-prompt rerun is completed.
