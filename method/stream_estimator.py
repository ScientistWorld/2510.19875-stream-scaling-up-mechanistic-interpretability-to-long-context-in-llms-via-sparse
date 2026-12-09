"""STREAM (Rosser et al., 2025, Algorithm 2) as a block-mask estimator.

Interface (see ``briefing/evaluation.md``): ``estimate(oracle, info)`` is called
once per sparse decoder layer and returns a boolean mask
``[num_heads, n_q, n_k]`` of kept (query block, key block) pairs.
``oracle(heads, q_blocks, k_blocks, stat="max")`` returns the block score
``max_{m in Q_q, n in K_r} q_m . k_n / sqrt(d)`` over causal token pairs, the
quantity STREAM ranks branches by.

Algorithm, per head and query block ``q`` (vectorised over both):
1. Split the key-block axis ``[0, n_k)`` into ``k`` contiguous nodes.
2. Repeat until every node is a single block: split each node ``[f, l]`` at
   ``m = (f + l) // 2`` into branches ``[f, m]`` and ``[m + 1, l]``; score each
   branch by its first causally valid block (``-inf`` if it has none); keep
   the top-``k`` of the ``2k`` branches as the new nodes.
3. Keep the first valid block of each final node.

A node that is already a single block is carried forward as one branch instead
of being split into two copies of itself (the earlier gym implementation
duplicated it, wasting a top-k slot whenever ``n_k / k`` is not a power of two;
Algorithm 2 never selects the same block twice). Scores of left branches
repeat their parent's representative, so the distinct blocks STREAM scores per
query block are at most ``k * (1 + ceil(log2(ceil(n_k / k))))``.
"""

from __future__ import annotations

import math

import numpy as np


def stream_select(oracle, num_heads: int, n_q: int, n_k: int, k: int, stat: str = "max") -> np.ndarray:
    """Return the STREAM key-block mask [num_heads, n_q, n_k] for sparsity constant ``k``."""
    kk = max(1, min(int(k), n_k))
    ar = np.arange(kk)
    starts0 = np.rint(ar * n_k / kk).astype(np.int64)
    ends0 = np.minimum(np.rint((ar + 1) * n_k / kk).astype(np.int64) - 1, n_k - 1)
    shape = (num_heads, n_q, kk)
    starts = np.broadcast_to(starts0, shape).copy()
    ends = np.broadcast_to(ends0, shape).copy()
    qi = np.arange(n_q)[None, :, None]
    hh = np.broadcast_to(np.arange(num_heads)[:, None, None], (num_heads, n_q, 2 * kk))
    qq = np.broadcast_to(qi, (num_heads, n_q, 2 * kk))
    active = np.ones((num_heads, n_q), dtype=bool)
    n_it = int(math.ceil(math.log2(max(n_k, 2)))) + 2

    for _ in range(n_it):
        active &= ~np.all(ends <= starts, axis=-1)
        if not active.any():
            break
        single = ends == starts
        empty = ends < starts
        mids = (starts + ends) // 2
        left_s = starts
        left_e = np.where(single, starts, np.where(empty, ends, mids))
        right_s = np.where(single | empty, 1, mids + 1)
        right_e = np.where(single | empty, 0, ends)
        bs = np.concatenate([left_s, right_s], axis=-1)
        be = np.concatenate([left_e, right_e], axis=-1)
        ok = (be >= bs) & (bs <= qi) & active[..., None]
        sc = np.full(bs.shape, -np.inf, dtype=np.float32)
        if ok.any():
            sc[ok] = oracle(hh[ok], qq[ok], bs[ok], stat=stat)
        active &= np.isfinite(sc).any(axis=-1)
        order = np.argsort(-sc, axis=-1, kind="stable")[..., :kk]
        new_s = np.take_along_axis(bs, order, axis=-1)
        new_e = np.take_along_axis(be, order, axis=-1)
        upd = active[..., None]
        starts = np.where(upd, new_s, starts)
        ends = np.where(upd, new_e, ends)

    keep = (ends >= starts) & (starts <= qi)
    mask = np.zeros((num_heads, n_q, n_k), dtype=bool)
    h_idx, q_idx, j_idx = np.nonzero(keep)
    mask[h_idx, q_idx, starts[h_idx, q_idx, j_idx]] = True
    return mask


def estimate(oracle, info):
    return stream_select(oracle, int(info["num_heads"]), int(info["n_q"]), int(info["n_k"]), int(info["k"]))
