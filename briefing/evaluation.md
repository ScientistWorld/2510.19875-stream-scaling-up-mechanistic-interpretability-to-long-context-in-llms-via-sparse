# Evaluation

## What a method provides

A method is a directory `outputs/methods/<name>/` containing `estimator.py` with

```python
def estimate(oracle, info) -> mask  # bool/int array [num_heads, n_q, n_k]
```

`mask[h, q, j]` keeps key block `j` for query block `q` in head `h`. Non-causal entries (`j > q`) are ignored. The evaluator discovers every directory under `outputs/methods/` (no names are hard-coded), so several methods can be scored side by side. `scripts/method.sh` installs the reference method and `scripts/baseline.sh` installs the baselines.

`estimate` is called once per sparse decoder layer (layers 3-27) of one forward pass. It runs in a separate Python process started with `python -I`, which lives for exactly one forward pass (so state may be carried across the layers of that pass, but not across documents or `k` values). The process only receives `info` and the oracle; it never sees tokens, hidden states, queries or keys. Anything it prints goes to a log.

`info` keys: `layer`, `num_layers`, `dense_prefix_layers`, `num_heads` (12), `num_kv_heads` (2), `block_size` (32), `seq_len`, `n_q`, `n_k` (= number of 32-token blocks, 64/128/256), `k` (the sparsity constant being probed), `row_budget`, `max_retained_per_head`.

## The oracle and the constraints

`oracle(heads, q_blocks, k_blocks, stat="max")` takes integer index arrays (broadcast together) and returns float32 scores of the same shape:

- `stat="max"`: the largest scaled logit `q.k / sqrt(d)` over the causal token pairs of the (query block, key block) pair, in that head and layer;
- `stat="lse"`: the log-sum-exp of the same logits.

Non-causal pairs return `-inf` and are free. Every distinct causal (head, query block, key block) triple revealed during one `estimate` call is charged once, regardless of which statistic is asked or how often. The budget per (head, query block) row is `min(q + 1, k * (2 + ceil(log2(ceil(n_k / k)))))` distinct key blocks (`info["row_budget"]` is the second term). `oracle.used()` and `oracle.remaining()` report the per-row usage.

The run fails, and every metric gets its worst value (0), if a method:

- exceeds the oracle budget in any row of any call;
- keeps more than `k * n_q` causal blocks in any head (`info["max_retained_per_head"]`);
- returns a malformed mask, raises, exits, or has no `estimator.py`.

## Documents

Needle-in-a-haystack documents are built inside the evaluator from Paul Graham essays (the train and test slices use disjoint essays, different seeds and different needles). Each document is `32n - 16` tokens long for `n` in {64, 128, 256} (2032, 4080 and 8176 tokens). It contains:

- one needle sentence with a random key and a 7-digit value, at a random depth;
- the question about that key, at depth 0.5-0.9;
- the start of the answer ("... is " followed by the value), then more essay text.

The behaviour checked is the model's prediction of the first two digits of the value at the answer position. Predictions are teacher forced, which equals greedy two-token decoding because only documents where the dense model predicts both digits correctly are used.

## Search over k and metrics

For each document the evaluator searches for the smallest `k` in `[1, k_max]`, with `k_max = n // 16` (4, 8 and 16 key blocks per query block), at which the sparse model still predicts both digits. It probes `k_max` first; if that fails, the document counts as not preserved. Otherwise it binary searches below `k_max`.

Experiment `niah_behavior_preservation`:

- `two_token_match_rate`: the fraction of documents preserved at some `k <= k_max`. Higher is better.
- `behavior_pruning_fraction`: the primary metric, higher is better. For each document it is the fraction of causal (query block, key block) pairs removed across all sparse layers and heads at the smallest preserving `k`, or 0 if the document is not preserved; the metric is the mean over documents. It rewards preserving more documents and preserving them with fewer kept blocks.

`_diagnostics_niah_behavior_preservation` adds:

- per-length match rates;
- the mean `k*` and mean pruning over preserved documents;
- run time;
- the failure reason, if any.

## Splits and scripts

| split | documents | script | output |
|---|---|---|---|
| train (visible) | 36 (12 per length) | `scripts/evaluate_train.sh` (also `scripts/evaluate.sh`) | `scoring/scores_train.json` (`scoring/scores.json`) |
| test (held out) | 72 (24 per length) | `scripts/evaluate_test.sh` | `scoring/scores_test.json` |

Both scripts run with no arguments and score every method on disk. Per-document logs, which contain no needle keys or values, go to `outputs/eval_logs/<split>/`. Scores are deterministic for a given GPU architecture. Across architectures (A100 vs H100/H200), floating-point differences flip a few borderline documents. The reference method's test match rate was 0.569 on A100 and 0.556 on H200, so compare methods evaluated on the same hardware.

## Baselines

These baselines use no oracle calls:

- `local_window`: the `k` most recent blocks;
- `sink_local`: block 0 plus the `k - 1` most recent blocks;
- `random_blocks`: `k` random causal blocks.

All three score about 0, which shows that retrieval needs input-dependent selection.
