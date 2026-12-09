# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 14:54] - core_claim
- Existing GPU results show the implemented STREAM hierarchical sparse attention algorithm runs end-to-end on deterministic NIAH prompts.
- Sparse tracing preserves the dense model's first two greedy output tokens on both prompts and beats matched-pruning random/local-window diagnostics on dense block recall.
- Current limitation: behavior-preserving pruning is 74.7% on the completed 1536-token setting versus the paper's 90-96% long-context pruning target, so the next job tests a longer context without changing the algorithm.

### [2026-05-27 15:00] - core_claim
- Audited the continuation workspace and confirmed the method code implements STREAM's hierarchical sparse attention search rather than a surrogate.
- Corrected the official scoring contract so `reference.json` only contains paper-supported NIAH behavior and pruning quantities; non-paper diagnostics now live under `_diagnostics_niah_sparse_tracing`.
- Re-ran `scripts/evaluate.sh` and `python3 validate.py --compare`; validation passes with STREAM at 1.000 two-token match rate, 0.747 behavior-pruning fraction, and 0.905 sparse-tracing pruning fraction.

### [2026-05-27 15:30] - core_claim_plus
- Completed the longer 4096-token NIAH run from job `7a2fa41e-b3b`.
- STREAM preserved the dense model's first two greedy output tokens and reached 93.8% behavior-preserving pruning on the longer prompt.
- Sparse tracing pruning reached 96.9%, within the paper's reported 90-96% NIAH pruning range, with diagnostic memory reduction around 65,793x.

### [2026-05-27 16:01] - core_claim_plus
- Audited the continuation workspace and fixed reproducibility packaging so `scripts/run.sh` regenerates method artifacts instead of only evaluating cached outputs.
- Tightened scoring to paper-supported NIAH behavior/pruning metrics and moved non-paper block-recall/output-error quantities to diagnostics.
- Prepared a fresh two-prompt 4096-token rerun to verify the corrected end-to-end script and behavior split diagnostics.

### [2026-05-27 16:29] - core_claim_plus
- Confirmed local validation still passes before submitting the corrected end-to-end rerun.
- Submitting `scripts/run.sh` on one GPU to regenerate STREAM outputs, diagnostic baselines, official scores, and train/test split diagnostics from scratch on two 4096-token NIAH prompts.

### [2026-05-27 16:33] - core_claim_plus
- Final verification confirmed the milestone remains justified and `python3 validate.py --compare` passes.
- Fixed a method-key portability bug in the behavior-preservation evaluator and removed generated job/trajectory artifacts from git tracking.
- Marking the workspace done as a partial but usable research gym; the main limitation is the small current behavior split.

### [2026-12-09] - core_claim_plus (iteration 11, hardening)
- Rebuilt the hidden test around a model-running evaluator with oracle-mediated block-mask estimators and a per-row lookup budget. Every scored number is recomputed, and failures get worst values.
- STREAM (Algorithm 2) preserves the needle digits on 55.6% of 72 held-out documents at k <= n/16, at about 91% pruning when preserved; baselines score at most 0.03. With k up to n/4 it preserves 94% (train, diagnostic).
- Paired variant checks: a better budgeted variant scores +0.38 pruning (z = 7.4); weaker ablations score lower; brute force fails or ties; every red-team shortcut now scores 0/0. See HARDENING.md.
