# Paper's Method

## Key Contribution

The paper introduces Sparse Tracing and its concrete algorithm STREAM, a hierarchical sparse-attention tracing procedure for long-context mechanistic interpretability.

## Approach

STREAM adapts HiP attention for analysis. For each layer, attention head and query block, it works as follows:

1. Initialise `k` coarse key ranges.
2. Repeatedly halve each range into two branches.
3. Score each branch by the maximum query-key dot product of a representative key block.
4. Keep the best `k` branches.
5. Stop when every range is a single block. The selected blocks form the sparse mask.

Invalid, future-token branches get `-inf` scores under the causal mask. Each query block evaluates about `k * (1 + log2(n / k))` block scores instead of `n`.

The paper also uses a behavioural preservation rule. It searches for the smallest sparsity constant that preserves at least two consecutive output tokens of the original model. The first decoder layers stay dense, because early attention is less sparse.

## In This Gym

`method/stream_estimator.py` implements Algorithm 2 as an `estimate(oracle, info)` estimator, vectorised over heads and query blocks:

- `k` contiguous initial nodes over the key-block axis;
- branches `[f, m]` and `[m + 1, l]`, each scored by the oracle's block max at its first causal block;
- stable top-`k` selection;
- the first block of each final node is kept.

The evaluator enforces the method's own worst-case lookup count plus one spare round as a budget. It runs the two-token search over `k <= n_blocks / 16`, with the first 3 layers dense.

## Main Claims

The primary claim is that long-context attention interpretability becomes practical if only a small, dynamically selected subset of attention interactions is kept, while salient model behaviour is preserved. The secondary claims are:

- the sparse masks expose thought anchors in reasoning traces;
- they keep retrieval paths in needle-in-a-haystack tasks;
- they scale with close to linear memory and roughly `T log T` time.
