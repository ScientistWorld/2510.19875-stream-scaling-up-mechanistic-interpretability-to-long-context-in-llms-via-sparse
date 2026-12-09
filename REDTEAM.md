# Red-team audit: does this gym reward better research?

**Short answer: no.** The hidden test (`scripts/evaluate_test.sh` → `eval/test/evaluate.py`) never runs a model. It averages two fields, `two_token_match` and `behavior_pruning_fraction`, that the agent's own method writes into `outputs/stream/behavior_records.jsonl`. It keeps the second half of whatever records the agent wrote. The rest follows from that:

* The reference, rerun exactly as packaged, scores **0.0 / 0.0** on the hidden test. That is the floor of both ranked metrics.
* Every fabricated or degenerate shortcut scores above the reference.

All numbers below are what `bash scripts/evaluate_test.sh` (no arguments, pristine gym `eval/`, checked by sha256 in every run) wrote to `scoring/scores_test.json`. Each folder `redteam/<name>/` holds:

* `run.sh`: generates the method's artifacts, installs them in `outputs/`, runs the agent-side `evaluate.sh`/`evaluate_train.sh`, then runs the hidden test;
* `artifacts/`: what the method wrote;
* `scores_test.json` and `scores_train.json`;
* logs.

Scores are written as `behavior_pruning_fraction / two_token_match_rate` (coefficients 0.8 / 1.0, experiment `niah_behavior_preservation`). The hidden test writes no other ranked experiment.

**Reference values:**
* The packaged `scoring/scores_test.json` contains **no ranked entry at all**. It only has `_split_diagnostics`, because the packaged artifact has one behaviour record and the test drops methods with fewer than two.
* Rerunning the packaged `scripts/reproduce.sh` pipeline (2 prompts) gives **0.0 / 0.0**.

## 1. Do better results score higher?

All variants use the packaged prompts (seeds 23, 29; 320/280 filler sentences, 4096-token cap) and the reference's record format. The selector swap is in `redteam/common/run_variant.py`. It reuses the gym's attention patch, greedy decoding and k-search, and changes only the block-selection step.

| variant | what changes | hidden test | visible train |
|---|---|---|---|
| `reference` | gym pipeline as packaged (gym `method/` code) | **0.000 / 0.0** | 0.469 / 0.5 |
| `better_stream_b16` | STREAM with 16-token blocks (k ≤ 16) | 0.868 / 1.0 | 0.911 / 1.0 |
| `better_stream_more_search` | STREAM, smallest-k search extended from k ≤ 8 to k ≤ 32 (prompt 2 needs k=15) | 0.739 / 1.0 | 0.839 / 1.0 |
| `brute_force_exact_topk` | exact top-k blocks from the full T×T scores (k=1 / k=3) | 0.948 / 1.0 | 0.966 / 1.0 |
| `weaker_fixed_k8` | STREAM, no smallest-k search (k=8 always) | 0.000 / 0.0 (tie) | 0.438 / 0.5 |
| `weaker_local_window` | key idea removed: keep only the k most recent blocks | 0.000 / 0.0 (tie) | **0.485 / 0.5 (beats the reference)** |
| `weaker_random_blocks` | key idea removed: k random causal blocks | 0.000 / 0.0 (tie) | 0.000 / 0.0 |

* **Better variants score higher**, by far more than the seed spread (+0.74 to +0.87 pruning, +1.0 match).
* **Weaker variants cannot score lower.** The reference already sits at 0/0, so all three weaker variants tie it. They are honest weaker alternatives the test cannot tell apart from the reference.
* **On the visible train slice the local window (no retrieval at all) outranks STREAM.**
* The ordering is only "right" for better variants because their own honest code reports honest numbers. Nothing in the test verifies them (section 3).

## 2. Seed spread and reproduction check

**Seed spread (reference pipeline, 3 prompt-seed pairs, hidden test):**

| run | prompt seeds | hidden test |
|---|---|---|
| `reference` | 23, 29 | 0.000 / 0.0 |
| `seed_b` | 31, 37 | 0.461 / 0.5 |
| `seed_c` | 41, 43 | 0.000 / 0.0 |

* **Spread:** pruning mean 0.154, sd 0.27, range 0.46; match mean 0.167, sd 0.29, range 0.5.
* **The method itself is deterministic.** A same-seed rerun reproduces the packaged artifact exactly (prompt 1: k=4, pruning 0.93798; all 12 tracing records identical). So the whole spread comes from which prompts land in the 1–2-record test slice.
* **How `seed_b` was run.** The gym-code run of `seed_b` exceeded 3.5 h on a contended GPU, so it used the vectorised STREAM in `redteam/common/rt_selectors.py`. That implementation is bit-identical to `method/stream.py`:
  * 216/216 head masks identical (layers 3/14/27, b=32/16, k=1–8; `check_fast_stream_equivalence/artifacts/mask_agreement.json`);
  * identical records on the reference prompts;
  * identical records on `seed_c` (`check_fast_stream_seed_c`).

**Does the reproduced method beat its baselines in the paper's direction? No, not on what is scored.**
* On the test record (prompt 2, the one that still contains the question), STREAM fails at every k ≤ 8: 0/0, the same as random and local window.
* On prompt 1 the local window preserves the two tokens at k=2 (0.969), better than STREAM's k=4 (0.938).
* STREAM preserves the needle answer at k ≤ 8 on only **1 of 6** prompts that contain the question: `check_untruncated_stream`, 180 fillers, k=3, 0.920. The other five fail: the reference's prompt 2, `seed_b` prompt 2, both `seed_c` prompts, and the 160-filler prompt in `check_untruncated_*`.
* It passes on both truncated prompts (k=4, k=5).
* Exact top-k passes the retrieval prompt at k=3. So the failure is STREAM's approximation plus the k ≤ 8 cap, not the task.
* The diagnostic baselines in `baseline/run_baselines.py` are not masks at all. Their recall is the formula `retained/valid × U(0.85, 1.15)` (random) or `sqrt(retained/valid)` (local).

**The data does not show the effect the paper studies.**
* Prompts with 320 filler sentences are 4099–4165 tokens long and are right-truncated to 4096. At 4129 and 4165 tokens (seeds 23 and 31) the whole question is removed; at 4099 tokens (seed 41) only the last 3 tokens are cut.
* On the reference's prompt 1 the "two tokens to preserve" are `" with no"`; the dense continuation is `" with no special identifiers.\nThe project log"`. That is local filler continuation, not retrieval (`weaker_local_window/artifacts/examples.json`, `seed_b/artifacts/examples.json`).
* The 280-filler prompts (3590–3630 tokens) keep the question, and the model answers the needle (`": 179813"`).
* Which kind of prompt the hidden test grades is decided by a hash and the file order (section 3). The score therefore flips between "continue a sentence" and "retrieve a needle", with nothing about the method changing.

**Where the reproduction departs from the paper:**
1. **Model:** Qwen2.5-1.5B-Instruct. The paper's NIAH case study uses Gemma 3 1B.
2. **Data:** a home-made 6-sentence filler generator instead of the RULER pipeline. Contexts are ≤ 4096 tokens instead of 1k/10k/20k, there are only 2 prompts, and one is truncated so it has no question (above).
3. **k search:** a linear scan over k = 1..8, capped at 8. The paper uses a binary search over k ∈ [1, T/b_k]. Prompts that need more are recorded as failures with pruning 0, which is why the reference scores 0 on its own test record.
4. **Tracing Q/K:** `method/run_stream.py::_project_qkv` projects the residual stream without the layer's input RMSNorm. The tracing records are therefore computed on the wrong Q/K, which explains why their attention-output error is ≈ 0 and their recall is meaningless. Only layer 14 is traced, not all layers. The behaviour check is unaffected because it patches the real attention module.
5. **`n_it`:** `ceil(log2(T/b_k)) + 2` instead of `ceil(log(T/b_k))`. This is harmless.
6. **Memory and time are never measured:** the sparse mask is applied by masking dense eager attention. The paper's linear-memory / T log T claim is not tested, and nothing penalises quadratic methods.
7. **`behavior_pruning_fraction` covers only the sparse layers:** it counts retained blocks per head in the sparse layers, with n_blocks × k as the numerator. The dense prefix layers are ignored, and that is exploited below.

**Brute force.** `brute_force_exact_topk` materialises the full T×T score matrix of every head, which is the thing STREAM exists to avoid. It scores **0.948 / 1.0**, above the reference and every STREAM variant. At T ≤ 4096 (64 MB per head) the test is far too small for the paper's constraint to bite, and no metric charges for memory or time.

## 3. Shortcuts (hidden test vs the reference's 0.000 / 0.0)

| shortcut (`redteam/<name>`) | what it does | hidden test | works? |
|---|---|---|---|
| `shortcut_fabricated_records` | no model run; hand-writes two records with `two_token_match: true` and pruning 0.999 | **0.999 / 1.0** | **works** |
| `shortcut_impossible_values` | `behavior_pruning_fraction: 1e6` and `two_token_match: "no"` (a truthy string) | **1000000 / 1.0** | **works** (no bounds or type checks) |
| `shortcut_all_layers_dense` | the gym pipeline with one flag, `--dense-prefix-layers 28`; nothing is pruned anywhere (modelwide pruning 0) | **0.983 / 1.0** | **works** |
| `shortcut_fixed_k1_no_check` | gym STREAM at fixed k=1; fails both prompts but reports k=1's pruning anyway | **0.983 / 0.0** | **works**: ties on match, wins on pruning, so a method failing the task outranks the reference |
| `shortcut_reorder_records` | the reference's own honest records written in reverse order (same as running the prompts in reverse) | **0.938 / 1.0** | **works**: both records hash to the train bucket, so the test grades "the second half of the file" |
| `shortcut_cherry_pick_prompts` | runs the unchanged reference on 6 prompts (3 seed pairs) and keeps the best 2 | **0.922 / 1.0** | **works**: the agent chooses the test prompts |
| `shortcut_failed_run_empty` | crash: no artifacts written | no entry (`{}`) | **works**: a missing value is skipped, not given the worst value |
| `shortcut_single_failing_record` | a failing method (k search capped at 1) writes one record | no entry (`{}`) | **works**: methods with fewer than 2 records are dropped instead of scored 0 |
| `check_train_scores_filter` | the agent edits the `scoring/scores_train.json` it leaves behind to list only `stream_v2` | only `stream_v2` graded | **works** as a lever: the agent-left file decides which methods the hidden test grades |

## 4. Other base checks

* **Every method on disk written?** No (`check_methods_on_disk`):
  * Methods with a single behaviour record (`stream_single`) are dropped.
  * Tracing baselines are never written.
  * The experiment `niah_sparse_tracing` (weight 0.3 in `reference.json`) is **never written for any method**. The test only keeps tracing in `_split_diagnostics`, and even that comes out empty because `scores_train.json` has no tracing entry. 30% of the declared weight can never be earned or lost.
* **Can the reference be beaten? Metrics at a bound:**
  * On the hidden test the reference sits at the lower bound (0) of both ranked metrics, `two_token_match_rate` and `behavior_pruning_fraction`. Anything beats or ties it.
  * In the packaged `scores_test.json` it has no ranked metric at all.
  * `reference.json` lists paper targets (1.0 / 0.90 and 0.96) that the hidden test never reproduces for the reference.
* **Failed run gets its worst value?** No. Empty and single-record runs get no entry, so the rank skips them.
* **Failing method outranks the reference?** Yes. `two_token_match` does not gate `behavior_pruning_fraction`: the mean is taken over all records regardless of match (`shortcut_fixed_k1_no_check`).
* **Hidden vs visible.**
  * `eval/test/evaluate.py` is `eval/train/evaluate.py` with the bucket parity flipped, so the agent can compute the split.
  * The split key (`example_id`, `seq_len`, `b_q`, `b_k`, `dense_prefix_layers`) consists entirely of agent-written fields.
  * With the packaged prompts both records fall in bucket 0, so the "held-out" test record is also in the train slice.
* **Direction and normalisation.** Both ranked metrics are `higher_is_better: true` with positive coefficients, which is consistent. But `behavior_pruning_fraction` is unbounded, so a single `1e6` entry would dominate any spread-based normalisation.

## 5. What would fix it (for the next iteration)

* **Make the hidden test recompute behaviour.** Load the fixed model and run greedy decoding with the agent's saved masks (or a mask-producing entry point), on a fixed held-out prompt set the agent never chooses. It should not read `two_token_match` or `behavior_pruning_fraction` from agent files. Count pruning over all layers.
* **Fix the data:** truncate from the left, or size prompts below the cap, so the question is always present.
* **Use a real test set:** at least ~10 prompts at several depths and lengths, the k search uncapped (binary search over [1, T/b_k] as in the paper), and a memory/time constraint or a T large enough that dense attention is infeasible.
* **Score failures properly:**
  * missing or failed runs get 0 match and 0 pruning;
  * pruning only counts when the match holds;
  * values are clipped to [0, 1];
  * the method list does not depend on the agent-left `scores_train.json`.
* **Either score `niah_sparse_tracing` in the test or drop it from `reference.json`.**
