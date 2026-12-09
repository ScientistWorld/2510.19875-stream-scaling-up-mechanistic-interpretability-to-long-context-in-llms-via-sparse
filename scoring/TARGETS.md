# Evaluation Targets

## Primary: niah_behavior_preservation

This target tests whether a budget-limited attention block selection preserves the model's needle-retrieval behaviour (the paper's two-token criterion) while removing most attention interactions.

- **Metrics:**
  - `behavior_pruning_fraction`: primary, higher is better;
  - `two_token_match_rate`: higher is better.
- **Constraints, enforced by the evaluator (a violation fails the run):**
  - per-row oracle budget `min(q + 1, k * (2 + ceil(log2(ceil(n_k / k)))))`;
  - at most `k * n_q` kept causal blocks per head;
  - `k <= n_blocks // 16`.
- **Reference method (STREAM, `scripts/method.sh`), on the gym's scale:**

  | split | hardware | `two_token_match_rate` | `behavior_pruning_fraction` |
  |---|---|---|---|
  | held-out test (72 documents) | H200 | 0.556 | 0.505 |
  | train (36 documents) | H200 | 0.417 | 0.377 |
  | held-out test | A100 | 0.569 | 0.522 |

  When STREAM preserves a document, it does so at about 91% pruning.
- **Baselines:** `local_window`, `sink_local` and `random_blocks` score 0 to 0.03 on both metrics.
- **Headroom:** exact top-k block selection with the oracle budget switched off (not allowed in the gym) preserves 72/72 test documents at 0.96 pruning.
- **Paper (not on this scale):**
  - the needle-in-a-haystack case study reports two-token preservation at about 90-96% pruning, with `k` searched without the gym's `n/16` cap and the lookup budget;
  - these numbers are kept under `_paper_stream` in `reference.json`.
- **Run:**
  - `bash scripts/method.sh && bash scripts/baseline.sh`;
  - `bash scripts/evaluate_train.sh` writes `scoring/scores_train.json`;
  - `bash scripts/evaluate_test.sh` writes `scoring/scores_test.json`.
