"""Candidate improvements over STREAM that respect the oracle budget (hardening probes, not part of the gym).

All share one generalised hierarchical search:

* ``causal``: partition only the causal key range ``[0, q]`` of each query block
  into the initial nodes (STREAM partitions ``[0, n_k)`` for every row, so the
  nodes beyond the diagonal are wasted for most rows).
* ``wide``: start from ``2k`` nodes and keep the top ``k`` after the first
  split. The first round then scores ``4k`` branches, which uses exactly the
  spare round of the budget: ``4k + k (M - 2) = k (2 + M)``.
* ``pool``: the final ``k`` blocks are the best ``k`` blocks among *every*
  block scored during the search, not only the representatives of the last
  surviving nodes.
* ``refine``: after the search, spend the spare round on the right neighbour
  of every selected block, then pool.
* ``final_stat``: statistic used for the pooled final ranking (``lse`` is
  free for blocks already scored).
* ``share``: after STREAM's own search (which uses at most ``k (1 + M)`` of the
  ``k (2 + M)`` row budget), each (head, row) scores up to ``k`` unseen blocks
  ranked by soft votes ``sum exp(score - row max)`` from the other heads of the
  same row, the same head's previous row and (``cross_layer``) all heads of
  the previous layer, then pools. The estimator process lives for one forward
  pass, so the previous layer's votes are kept in a module-level dict.

A guard keeps every oracle call within ``oracle.remaining()``: if a row would
overrun, its not-yet-seen branches of that round stay unscored.
"""

from __future__ import annotations

import math

import numpy as np


def _dims(info):
    return int(info["num_heads"]), int(info["n_q"]), int(info["n_k"]), int(info["k"])


def _initial_nodes(n_q: int, n_k: int, width: int, causal: bool):
    rows = np.arange(n_q)
    L = np.minimum(rows + 1, n_k) if causal else np.full(n_q, n_k)
    W = np.minimum(width, L)
    j = np.arange(width)[None, :]
    Lf = L[:, None].astype(np.float64)
    Wf = W[:, None].astype(np.float64)
    s = np.rint(j * Lf / Wf).astype(np.int64)
    e = np.minimum(np.rint((j + 1) * Lf / Wf).astype(np.int64) - 1, L[:, None] - 1)
    valid = j < W[:, None]
    return np.where(valid, s, 1), np.where(valid, e, 0)


class _Scorer:
    def __init__(self, oracle, H, n_q, n_k, stat):
        self.oracle, self.H, self.n_q, self.n_k, self.stat = oracle, H, n_q, n_k, stat
        self.S = np.full((H, n_q, n_k), -np.inf, dtype=np.float32)
        self.seen = np.zeros((H, n_q, n_k), dtype=bool)

    def score(self, ok: np.ndarray, bs: np.ndarray) -> np.ndarray:
        """Scores of branches ``bs`` [H, n_q, W] where ``ok``; -inf elsewhere."""
        H, n_q = self.H, self.n_q
        h_i, q_i, w_i = np.nonzero(ok)
        b_i = bs[h_i, q_i, w_i]
        new = ~self.seen[h_i, q_i, b_i]
        if new.any():
            need = np.bincount((h_i * n_q + q_i)[new], minlength=H * n_q).reshape(H, n_q)
            over = need > np.asarray(self.oracle.remaining())
            if over.any():
                keep = ~(over[h_i, q_i] & new)
                h_i, q_i, w_i, b_i = h_i[keep], q_i[keep], w_i[keep], b_i[keep]
        sc = np.full(bs.shape, -np.inf, dtype=np.float32)
        if h_i.size:
            vals = np.asarray(self.oracle(h_i, q_i, b_i, stat=self.stat), dtype=np.float32)
            sc[h_i, q_i, w_i] = vals
            self.S[h_i, q_i, b_i] = vals
            self.seen[h_i, q_i, b_i] = True
        return sc


def _split(starts, ends):
    single = ends == starts
    empty = ends < starts
    mids = (starts + ends) // 2
    left_e = np.where(single, starts, np.where(empty, ends, mids))
    right_s = np.where(single | empty, 1, mids + 1)
    right_e = np.where(single | empty, 0, ends)
    return np.concatenate([starts, right_s], axis=-1), np.concatenate([left_e, right_e], axis=-1)


def _topk_mask(S: np.ndarray, kk: int) -> np.ndarray:
    H, n_q, n_k = S.shape
    order = np.argsort(-S, axis=-1, kind="stable")[..., :kk]
    fin = np.isfinite(np.take_along_axis(S, order, axis=-1))
    mask = np.zeros((H, n_q, n_k), dtype=bool)
    h_i, q_i, j_i = np.nonzero(fin)
    mask[h_i, q_i, order[h_i, q_i, j_i]] = True
    return mask


_PREV: dict = {}


def _soft_votes(S: np.ndarray) -> np.ndarray:
    """exp(score - row max) per head, -inf (unscored) -> 0. Shape [H, n_q, n_k]."""
    fin = np.isfinite(S)
    rowmax = np.where(fin, S, -np.inf).max(axis=-1, keepdims=True)
    rowmax = np.where(np.isfinite(rowmax), rowmax, 0.0)
    return np.where(fin, np.exp(np.minimum(S - rowmax, 0.0)), 0.0).astype(np.float32)


def _share(scorer: "_Scorer", info, kk: int, cross_layer: bool) -> None:
    """Spend the spare budget on blocks other heads / the previous row / the previous layer rank highly."""
    H, n_q, n_k = scorer.S.shape
    votes = _soft_votes(scorer.S)
    ev = np.broadcast_to(votes.sum(axis=0)[None], (H, n_q, n_k)).copy()
    ev[:, 1:, :] += votes[:, :-1, :]
    key = (n_q, n_k, int(info["k"]), int(info.get("seq_len", 0)))
    prev = _PREV.get(key)
    if cross_layer and prev is not None and prev[0] == int(info.get("layer", -1)) - 1:
        ev += prev[1][None]
    causal = np.arange(n_k)[None, :] <= np.arange(n_q)[:, None]
    ev = np.where(scorer.seen | ~causal[None], 0.0, ev)
    order = np.argsort(-ev, axis=-1, kind="stable")[..., :kk]
    vals = np.take_along_axis(ev, order, axis=-1)
    room = np.asarray(scorer.oracle.remaining())
    ok = (vals > 1e-3) & (np.arange(kk)[None, None, :] < room[..., None])
    if ok.any():
        scorer.score(ok, order)
    if cross_layer:
        _PREV.clear()
        _PREV[key] = (int(info.get("layer", -1)), _soft_votes(scorer.S).sum(axis=0))


def search(oracle, info, *, causal=False, wide=False, pool=False, refine=False, share=False, cross_layer=True, stat="max", final_stat="max"):
    H, n_q, n_k, k = _dims(info)
    kk = max(1, min(k, n_k))
    width = min(2 * kk, n_k) if wide else kk
    s0, e0 = _initial_nodes(n_q, n_k, width, causal)
    starts = np.broadcast_to(s0[None], (H, n_q, width)).copy()
    ends = np.broadcast_to(e0[None], (H, n_q, width)).copy()
    qi = np.arange(n_q)[None, :, None]
    scorer = _Scorer(oracle, H, n_q, n_k, stat)

    # first round: every row, may shrink the node count from ``width`` to ``kk``
    bs, be = _split(starts, ends)
    ok = (be >= bs) & (bs <= qi)
    sc = scorer.score(ok, bs)
    order = np.argsort(-sc, axis=-1, kind="stable")[..., :kk]
    starts = np.take_along_axis(bs, order, axis=-1)
    ends = np.take_along_axis(be, order, axis=-1)
    active = np.isfinite(sc).any(axis=-1)

    for _ in range(int(math.ceil(math.log2(max(n_k, 2)))) + 2):
        active &= ~np.all(ends <= starts, axis=-1)
        if not active.any():
            break
        bs, be = _split(starts, ends)
        ok = (be >= bs) & (bs <= qi) & active[..., None]
        sc = scorer.score(ok, bs)
        active &= np.isfinite(sc).any(axis=-1)
        order = np.argsort(-sc, axis=-1, kind="stable")[..., :kk]
        upd = active[..., None]
        starts = np.where(upd, np.take_along_axis(bs, order, axis=-1), starts)
        ends = np.where(upd, np.take_along_axis(be, order, axis=-1), ends)

    keep = (ends >= starts) & (starts <= qi)
    if refine:
        nb = np.where(keep, starts + 1, n_k)
        ok = keep & (nb <= qi) & (nb < n_k)
        scorer.score(ok, np.minimum(nb, n_k - 1))
    if share:
        _share(scorer, info, kk, cross_layer)
        pool = True
    if not (pool or refine):
        mask = np.zeros((H, n_q, n_k), dtype=bool)
        h_i, q_i, j_i = np.nonzero(keep)
        mask[h_i, q_i, starts[h_i, q_i, j_i]] = True
        return mask
    S = scorer.S
    if final_stat != stat:
        h_i, q_i, b_i = np.nonzero(scorer.seen)
        S = np.full((H, n_q, n_k), -np.inf, dtype=np.float32)
        if h_i.size:
            S[h_i, q_i, b_i] = np.asarray(oracle(h_i, q_i, b_i, stat=final_stat), dtype=np.float32)
    return _topk_mask(S, kk)


def stream_pool(oracle, info):
    return search(oracle, info, pool=True)


def stream_causal(oracle, info):
    return search(oracle, info, causal=True)


def stream_wide_pool(oracle, info):
    return search(oracle, info, wide=True, pool=True)


def stream_causal_wide_pool(oracle, info):
    return search(oracle, info, causal=True, wide=True, pool=True)


def stream_refine_pool(oracle, info):
    return search(oracle, info, refine=True, pool=True)


def stream_shared(oracle, info):
    return search(oracle, info, share=True)


def stream_shared_lse(oracle, info):
    return search(oracle, info, share=True, final_stat="lse")


def stream_shared_nolayer(oracle, info):
    return search(oracle, info, share=True, cross_layer=False)


def stream_causal_wide_pool_lse(oracle, info):
    return search(oracle, info, causal=True, wide=True, pool=True, final_stat="lse")
