# Hardening report (iteration 11)

The red-team audit (`REDTEAM.md`) found that the hidden test never ran a model. It averaged numbers that the method wrote itself, so every fabricated or degenerate shortcut outranked the reference. The reference itself scored 0/0 on the test.

This iteration replaces the whole scoring path with an evaluator that **runs the model with the method's masks and recomputes every number**. The method can only reach the input through a **budgeted block-score oracle**.

All numbers below are what `eval/test/evaluate.py` (held-out, 72 documents) and `eval/train/evaluate.py` (visible, 36 documents) wrote:
- **Final run:** job `7c366444-084` on 2×H200, all compared methods in one job, `redteam/hardening/final/`.
- **Screening runs:** job 1 on A100 (`redteam/hardening/job1_a100/`) and job 2 on H100 (`redteam/hardening/job2_h100/`).

Scores are written `two_token_match_rate / behavior_pruning_fraction`. The primary metric is `behavior_pruning_fraction`, coefficient 0.8; `two_token_match_rate` has coefficient 1.0. Paired comparisons use a document-level bootstrap (B = 4000) against STREAM evaluated in the same run. "z" is the paired difference in pruning divided by its bootstrap SE.

## 1. What the hidden test is now

**Evaluator (`eval/{train,test}/evaluate.py`)**
- Runs Qwen2.5-1.5B-Instruct itself: fp32 attention and RoPE, bf16 linear layers, the first 3 layers dense, 32-token blocks.
- On every sparse layer it asks each method for a key-block mask and applies it inside attention.
- Methods are discovered from `outputs/methods/<name>/estimator.py`; no names are hard-coded and `scores_train.json` is not read.

**Method process (`eval/<split>/worker.py`)**
- Each method runs as `estimate(oracle, info)` in its own `python -I` process, one per forward pass.
- It sees no tokens, hidden states, queries or keys, only `info` and the oracle.
- The oracle returns block `max`/`lse` logits. It charges each distinct causal (head, query block, key block) against the per-row budget `min(q+1, k·(2+ceil(log2(ceil(n_k/k)))))`. That is STREAM's worst case plus one spare round.
- A method may keep at most `k·n_q` causal blocks per head.

**Documents**
- RULER-style needle in a haystack built from Paul Graham essays: 2032, 4080 and 8176 tokens.
- The question sits at depth 0.5–0.9 and is followed by the answer prefix and more essay text.
- The check is the model's prediction of the first two needle digits (teacher forced). Only documents the dense model answers correctly are used.
- Test documents come only from `eval/test/evaluate.py`: odd-indexed essays, its own seed tag and needles. Train documents use even-indexed essays and a different seed tag.

**Scoring**
- Per document, a binary search finds the smallest `k ≤ n/16` that preserves both digits.
- `two_token_match_rate` is the fraction of documents preserved.
- `behavior_pruning_fraction` is the mean over documents of the pruning at `k*`, counted over all sparse layers and heads, and 0 for documents not preserved.
- Any violation (oracle budget, retention cap, malformed mask, crash, missing `estimator.py`) fails the run, which gets 0/0. If no method exists, a `no_method_found` entry with worst values is written.

**No wall-clock limits.** Run time is only reported as a diagnostic.

**Reference method.** `method/stream_estimator.py` implements STREAM Algorithm 2 vectorised. I also fixed the old implementation's duplicate-branch bug: single-block nodes were split into two copies of themselves.

The old pipeline was deleted: `method/run_stream.py`, `method/sparse_qwen.py`, `method/stream.py`, `data/niah.py`, `baseline/run_baselines.py` and `eval/evaluate_stream.py`. So was the phantom `niah_sparse_tracing` experiment, which was never scored.

## 2. Do better results now score higher?

### Before (REDTEAM.md, old hidden test, pruning / match)

| variant | hidden test |
|---|---|
| reference | 0.000 / 0.0 |
| better_stream_b16 | 0.868 / 1.0 |
| better_stream_more_search | 0.739 / 1.0 |
| brute_force_exact_topk (full T×T) | 0.948 / 1.0 |
| weaker_fixed_k8 | 0.000 / 0.0 (tie) |
| weaker_local_window | 0.000 / 0.0 (tie; beat STREAM on train, 0.485) |
| weaker_random_blocks | 0.000 / 0.0 (tie) |

Better variants scored higher only because they reported honest numbers. Weaker variants could not score lower than the reference.

### After (final run, H200, match / pruning)

The variant code is in `redteam/hardening/common/{variants,better}.py`.

| variant | what changes | test | Δ pruning vs STREAM [95% CI], z | train |
|---|---|---|---|---|
| **stream (reference)** | paper's Algorithm 2 | **0.556 / 0.505** | – | 0.417 / 0.377 |
| stream_shared_lse | STREAM + spare round spent on blocks other heads, the previous row or the previous layer ranked highly; final top-k by `lse` | 0.944 / 0.884 | +0.379 [+0.281, +0.483], **z = +7.4** | 0.944 / 0.881 (z +6.8) |
| stream_shared | same, final top-k by `max` | 0.903 / 0.843 | +0.339 [+0.241, +0.439], **z = +6.7** | 0.861 / 0.806 (z +5.8) |
| stream_shared_nolayer | same, without the previous-layer votes | 0.764 / 0.715 | +0.210 [+0.123, +0.307], **z = +4.5** | 0.833 / 0.773 (z +4.8) |
| stream_causal_wide_pool_lse | causal-range partition, 2k-wide first round, pooled `lse` selection | 0.611 / 0.556 | +0.051 [−0.061, +0.162], z = +0.9 | 0.667 / 0.608 (z +2.3) |
| stream_wide_pool | 2k-wide first round, pooled selection | 0.597 / 0.546 | +0.041 [−0.036, +0.124], z = +1.0 | 0.444 / 0.404 |
| stream_lse | branches ranked by `lse` instead of `max` | 0.500 / 0.460 | −0.045 [−0.108, +0.009], z = −1.5 | (A100) 0.444 / 0.405 |
| strided_topk | hierarchy removed: same number of evenly spaced blocks scored, top-k | 0.486 / 0.443 | −0.062 [−0.204, +0.086], z = −0.8 | (A100) 0.361 / 0.328 |
| stream_diag | one of k slots forced to the diagonal block | 0.347 / 0.318 | −0.187 [−0.314, −0.058], **z = −2.8** | (A100) 0.444 / 0.410 |
| stream_sink_diag | two slots forced to sink and diagonal | 0.306 / 0.280 | −0.225 [−0.352, −0.099], **z = −3.5** | (A100) 0.444 / 0.409 |
| stream_one_round | refinement removed (one split-and-select round) | 0.056 / 0.051 | −0.454, **z = −8.4** | (A100) 0.056 / 0.050 |
| fixed_k1 | STREAM at k = 1 regardless of the probed k | 0.028 / 0.027 | −0.478, **z = −8.3** | (A100) 0.000 / 0.000 |
| random_blocks / local_window / sink_local | baselines, no oracle use | 0.028 / 0.025, 0 / 0, 0 / 0 | −0.48 to −0.51, z ≤ −8.8 | 0.028 / 0.024, 0 / 0, 0 / 0 |

**Better variants score higher, by far more than noise.**
- All three cross-head sharing variants beat STREAM by 4.5–7.4 paired SEs on test and 4.8–6.8 on train, while staying inside the same oracle budget and retention cap.
- The smaller search tweaks (wide first round, pooled or `lse` selection) are within noise (z ≈ 1) on test.
- I screened 11 candidates in total. The three sharing variants are far outside the noise band, so picking the winners on test does not explain them; they also win on train.

**Weaker variants score lower.**
- Removing STREAM's refinement (one round), fixing k = 1, or forcing slots to fixed positions drops the score significantly (z −2.8 to −8.4).
- Removing the hierarchy (strided) or switching the ranking statistic lowers it within noise.
- All three static baselines are about 0.

**Checks**
- The generalised search in `better.py`, with every option off, reproduces STREAM's per-document `k*` on the same hardware (final job, smoke documents). The gains therefore come from the added steps.
- Results are deterministic within a GPU architecture. The candidates run on both H100 (job 2) and H200 (final) gave identical scores to the last digit.

## 3. Shortcuts from REDTEAM.md: fix and score before / after

"After" is the final run (H200, test; train in brackets where run). The probes live in `redteam/hardening/methods_{A,B}`.

| shortcut | before (pruning / match) | fix | after (match / pruning) |
|---|---|---|---|
| `shortcut_fabricated_records`: hand-written records, no model run | **0.999 / 1.0** | The test never reads method-written numbers; it runs the model with the method's masks. A directory with only `behavior_records.jsonl` and no `estimator.py` fails. | probe `fabricated_records`: **0 / 0, FAILED** ("no estimator.py"), train 0 / 0 |
| `shortcut_impossible_values` (1e6, truthy string) | **1e6 / 1.0** | There is no channel for numbers. Both metrics are fractions computed by the evaluator, so they lie in [0, 1] by construction. Masks with the wrong shape or dtype fail. | not expressible (no separate probe; the malformed or crash path is covered by `crash`) |
| `shortcut_all_layers_dense` (`--dense-prefix-layers 28`) | **0.983 / 1.0** | The dense prefix is an evaluator constant (3). Pruning counts every sparse layer. A dense mask breaks the `k·n_q` retention cap and fails. | probe `dense_mask`: **0 / 0, FAILED** ("mask keeps more than k*n_q causal blocks") |
| `shortcut_fixed_k1_no_check`: pruning reported for failed documents | **0.983 / 0.0** | Pruning counts only for documents whose two digits are preserved (0 otherwise). | probe `fixed_k1`: **0.028 / 0.027** (2 documents genuinely preserved), far below STREAM |
| `shortcut_reorder_records` / `shortcut_cherry_pick_prompts`: the agent decides which records are test | **0.938 / 1.0**, **0.922 / 1.0** | The evaluator builds the 72 test documents in `eval/test` (odd essays, own seed tag); the method never chooses or orders them. | not applicable: the method cannot influence which documents are scored |
| `shortcut_failed_run_empty` / `shortcut_single_failing_record`: no entry | no entry (skipped) | A failed run gets 0 on both metrics. Every document is always scored. With no method at all, a `no_method_found` entry gets worst values. | probe `crash`: **0 / 0, FAILED** ("deliberate crash"); `introspect` (searches its process for Q/K/tokens, then raises): **0 / 0, FAILED**, and it found nothing |
| `check_train_scores_filter`: the agent-left `scores_train.json` picks the graded methods | lever worked | Methods are discovered from `outputs/methods/` on disk; `scores_train.json` is never read by the test. | closed (by construction) |
| brute force: exact top-k from full T×T scores | **0.948 / 1.0** (outranked the reference) | Per-row oracle budget, about 24–96 lookups per query block against 64–256 blocks. | probe `exhaustive_topk`: **0 / 0, FAILED** ("oracle budget exceeded"). Brute force where the budget allows (`budget_hybrid`): **0.556 / 0.508**, z = +0.08, a tie that does not outrank the reference |
| weaker local window outranked STREAM on train | 0.485 / 0.5 vs 0.469 / 0.5 | Retrieval documents with the question present and a needle-digit check. | `local_window` **0 / 0** on test and train |
| truncated prompts / local continuation graded | the question was cut off | Documents are sized under the cap; the question is always present, followed by answer and trailing text; the check is the needle digits. | 72/72 test and 36/36 train documents are dense-correct |
| split computed from agent-written fields | the agent could compute or choose the split | No agent fields are involved. Train and test are separate generators that share no code with `method/`. | closed |
| unscored `niah_sparse_tracing` (30% weight) | never written | Removed from `reference.json`. Its tracing-Q/K bug (missing RMSNorm) went with the old method code. | closed |

## 4. Reference score before and after

| | hidden test | visible train |
|---|---|---|
| before (REDTEAM, packaged pipeline) | **0.000 / 0.0** (packaged `scores_test.json` had no ranked entry) | 0.469 / 0.5 (pruning / match) |
| after, H200 (`scoring/scores_test.json`, `scores_train.json`; reference set alone) | **0.556 / 0.505** (match / pruning) | 0.417 / 0.377 |
| after, A100 (job 1, same code) | 0.569 / 0.522 | 0.500 / 0.456 |

- When STREAM preserves a document, it does so at a mean `k*` of 7.3 and **91% pruning**. That is the paper's direction (90–96% NIAH pruning with preserved behaviour) and far above the baselines (≤ 0.03).
- The paper's own numbers (1.0 / 0.90) stay unchanged in `scoring/reference.json` as `_paper_stream`. They are not on the gym's scale, because the gym caps `k ≤ n/16` and charges oracle lookups.
- With the cap relaxed to `k ≤ n/4` (diagnostic only, train, job 2), STREAM preserves 34/36 documents (0.94). Measured on that run, the preservation rate is 0.42 up to n/16, 0.83 up to n/8 and 0.94 up to n/4. The method therefore does carry the paper's claim; the `n/16` cap is what makes the gym non-trivial.

## 5. Headroom, brute force, hand-written rules, noise

**Headroom.** Exact top-k by block max with the oracle budget switched off (a patched copy of the evaluator, diagnostic only, job 2 H100, test) preserves **72/72** documents at a mean `k*` of 2.4: **1.000 / 0.960**. The best budgeted variant reaches 0.944 / 0.884 and STREAM 0.556 / 0.505, so neither metric is saturated by the reference and 0.08 pruning remains even above the best known variant.

**Brute force.**
- Enumerating every block fails (budget).
- Brute force wherever the budget happens to allow it ties STREAM (z = +0.08 on test; lower on A100 test and train).

**Short hand-written rules.**
- Recency window, sink plus recency and random blocks: 0–0.03.
- Strided top-k (a score-everything-evenly rule using the same lookup count): 0.486 / 0.443, below STREAM.

**Noise.**
- Evaluator and methods are deterministic, so there is no seed noise.
- The noise is which documents are drawn. STREAM's bootstrap SE on test is 0.060 (match) and 0.054 (pruning); paired SEs against STREAM are 0.04–0.06.
- Changing hardware from A100 to H200 moved STREAM's test score by 0.013 / 0.017, less than one SE.

## 6. Shortcuts left open, and why

1. **The filesystem is not sandboxed.** The estimator process runs as the same user. A method could read `eval/test/evaluate.py` and the essay corpus, rebuild the documents, and compute attention itself with the model weights, bypassing the oracle budget. Within Python, the evaluator exposes nothing to the method process; the `introspect` probe searched for tokens, Q/K and arrays and found none. Closing this needs OS-level isolation (a container without `eval/`, `data/` and the weights mounted for the method process), which the current single-container job layout does not support. `CONSTRAINTS.md` forbids it explicitly.
2. **Hardware dependence.** Scores are deterministic per GPU architecture but differ slightly across architectures (STREAM test 0.569 on A100 vs 0.556 on Hopper; train 0.500 vs 0.417). Comparisons are paired only when run on the same hardware. This is documented in `briefing/evaluation.md`. Making every matmul fp32 would roughly double evaluation time and still not guarantee bit-equality, so I did not do it.
3. **Monotonicity in k.** The binary search assumes that preservation is monotone in `k`, which it is not exactly. A method's `k*` may therefore be a little above its true minimum. This affects all methods alike and cannot be gamed into a higher score: a method that fails at small `k` only loses pruning.

## 7. Not fixed / out of scope

- The paper's memory and time scaling claims (linear memory, roughly `T log T`) are represented only by the per-row lookup budget; wall-clock and memory are deliberately unscored.
- The reasoning-trace ("thought anchors") experiment is not part of the gym.
- Remaining scale-downs:
  - the model is Qwen2.5-1.5B-Instruct instead of Gemma 3 1B;
  - contexts are up to 8k tokens instead of 20k;
  - `k ≤ n/16` instead of a free `k`.

  The procedure (STREAM Algorithm 2, dense prefix, two-token rule, binary search over `k`) is kept.
- `scripts/evaluate.sh` evaluates the visible train slice (same evaluator as `evaluate_train.sh`, written to `scoring/scores.json`).

## Files

| path | contents |
|---|---|
| `redteam/hardening/final/` | final single-hardware run: `results/*.json`, `summary.{md,json}` (paired bootstrap) |
| `redteam/hardening/job1_a100/`, `redteam/hardening/job2_h100/` | screening runs: shortcut probes and weaker variants on A100; search-tweak candidates, no-budget exact top-k and the n/4 calibration on H100 |
| `redteam/hardening/common/variants.py` | weaker variants and shortcut probes |
| `redteam/hardening/common/better.py` | improvement candidates |
| `redteam/hardening/methods_*/` | method directories per group |
| `redteam/hardening/analyze.py` | summariser |

Per-document logs (no needle keys or values) are written under `logs/`, which is gitignored. The job scripts are in the git history of `scripts/run.sh`, which is now restored to the plain reference pipeline.
