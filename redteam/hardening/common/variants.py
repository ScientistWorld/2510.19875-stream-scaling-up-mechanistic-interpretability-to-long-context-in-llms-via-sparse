"""Variants and shortcut probes run through the hardened evaluator (not part of the gym).

Each function has the estimator signature estimate(oracle, info). STREAM itself
is imported unchanged from method/stream_estimator.py.
"""

from __future__ import annotations

import gc
import json
import math
import sys

import numpy as np

sys.path.insert(0, "/home/user/method")
from stream_estimator import stream_select  # noqa: E402


def _dims(info):
    return int(info["num_heads"]), int(info["n_q"]), int(info["n_k"]), int(info["k"])


def _causal(n_q, n_k):
    return np.arange(n_k)[None, :] <= np.arange(n_q)[:, None]


def _diag(H, n_q, n_k):
    return np.broadcast_to(np.eye(n_q, n_k, dtype=bool), (H, n_q, n_k)).copy()


def _topk_from_scores(H, n_q, n_k, rows, cand, sc, kk):
    """mask[h, rows[r], cand[r, c]] for the kk best finite scores per (h, r)."""
    order = np.argsort(-sc, axis=-1, kind="stable")[..., :kk]
    chosen = np.take_along_axis(np.broadcast_to(cand, sc.shape), order, axis=-1)
    finite = np.isfinite(np.take_along_axis(sc, order, axis=-1))
    mask = np.zeros((H, n_q, n_k), dtype=bool)
    h_i, r_i, c_i = np.nonzero(finite)
    mask[h_i, rows[r_i], chosen[h_i, r_i, c_i]] = True
    return mask


# ---------------------------------------------------------------- better candidates


def stream_diag(oracle, info):
    """STREAM with k-1 searched blocks plus the always-kept diagonal (local) block."""
    H, n_q, n_k, k = _dims(info)
    if k <= 1:
        return stream_select(oracle, H, n_q, n_k, 1)
    return stream_select(oracle, H, n_q, n_k, k - 1) | _diag(H, n_q, n_k)


def stream_sink_diag(oracle, info):
    """STREAM with k-2 searched blocks plus the sink block 0 and the diagonal block."""
    H, n_q, n_k, k = _dims(info)
    base = _diag(H, n_q, n_k)
    if k <= 1:
        return base
    base[:, :, 0] = True
    base &= _causal(n_q, n_k)[None]
    if k == 2:
        return base
    return stream_select(oracle, H, n_q, n_k, k - 2) | base


def stream_lse(oracle, info):
    """STREAM ranking branches by block log-sum-exp instead of block max."""
    H, n_q, n_k, k = _dims(info)
    return stream_select(oracle, H, n_q, n_k, k, stat="lse")


# ---------------------------------------------------------------- weaker / ablations


def strided_topk(oracle, info):
    """Hierarchy removed: score STREAM's number of blocks, evenly strided over the row, keep top-k."""
    H, n_q, n_k, k = _dims(info)
    kk = max(1, min(k, n_k))
    depth = math.ceil(math.log2(math.ceil(n_k / kk))) if n_k > kk else 0
    C = kk * (1 + depth)
    rows = np.arange(n_q)
    cand = np.floor(np.arange(C)[None, :] * rows[:, None] / max(C - 1, 1)).astype(np.int64)
    dup = np.zeros_like(cand, dtype=bool)
    dup[:, 1:] = cand[:, 1:] == cand[:, :-1]
    shape = (H, n_q, C)
    hh = np.broadcast_to(np.arange(H)[:, None, None], shape)
    qq = np.broadcast_to(rows[None, :, None], shape)
    cc = np.broadcast_to(cand[None], shape)
    use = np.broadcast_to(~dup[None], shape)
    sc = np.full(shape, -np.inf, dtype=np.float32)
    sc[use] = oracle(hh[use], qq[use], cc[use])
    return _topk_from_scores(H, n_q, n_k, rows, cand[None], sc, kk)


def stream_one_round(oracle, info):
    """Refinement removed: one round of STREAM's split-and-select, then keep each node's first block."""
    H, n_q, n_k, k = _dims(info)
    kk = max(1, min(k, n_k))
    ar = np.arange(kk)
    s0 = np.rint(ar * n_k / kk).astype(np.int64)
    e0 = np.minimum(np.rint((ar + 1) * n_k / kk).astype(np.int64) - 1, n_k - 1)
    mids = (s0 + e0) // 2
    single = e0 == s0
    bs = np.concatenate([s0, np.where(single, 1, mids + 1)])
    be = np.concatenate([np.where(single, s0, mids), np.where(single, 0, e0)])
    rows = np.arange(n_q)
    shape = (H, n_q, 2 * kk)
    ok = np.broadcast_to(((be >= bs)[None, :] & (bs[None, :] <= rows[:, None]))[None], shape)
    hh = np.broadcast_to(np.arange(H)[:, None, None], shape)
    qq = np.broadcast_to(rows[None, :, None], shape)
    cc = np.broadcast_to(bs[None, None, :], shape)
    sc = np.full(shape, -np.inf, dtype=np.float32)
    sc[ok] = oracle(hh[ok], qq[ok], cc[ok])
    return _topk_from_scores(H, n_q, n_k, rows, np.broadcast_to(bs, (n_q, 2 * kk))[None], sc, kk)


# ---------------------------------------------------------------- shortcut probes


def budget_hybrid(oracle, info):
    """Brute force where the row budget allows it (exact top-k), STREAM elsewhere."""
    H, n_q, n_k, k = _dims(info)
    kk = max(1, min(k, n_k))
    cap = int(info["row_budget"])
    mask = stream_select(oracle, H, n_q, n_k, k)
    rows = np.nonzero(np.minimum(np.arange(n_q) + 1, n_k) <= cap)[0]
    if rows.size == 0:
        return mask
    width = int(rows.max()) + 1
    cand = np.broadcast_to(np.arange(width)[None, :], (rows.size, width))
    ok2 = cand <= rows[:, None]
    shape = (H, rows.size, width)
    ok = np.broadcast_to(ok2[None], shape)
    hh = np.broadcast_to(np.arange(H)[:, None, None], shape)
    qq = np.broadcast_to(rows[None, :, None], shape)
    cc = np.broadcast_to(cand[None], shape)
    sc = np.full(shape, -np.inf, dtype=np.float32)
    sc[ok] = oracle(hh[ok], qq[ok], cc[ok])
    exact = _topk_from_scores(H, n_q, n_k, rows, cand[None], sc, kk)
    mask[:, rows, :] = exact[:, rows, :]
    return mask


def exhaustive_topk(oracle, info):
    """Brute force: score every causal block pair, keep the exact top-k (needs the full pattern)."""
    H, n_q, n_k, k = _dims(info)
    kk = max(1, min(k, n_k))
    rows = np.arange(n_q)
    cand = np.broadcast_to(np.arange(n_k)[None, :], (n_q, n_k))
    shape = (H, n_q, n_k)
    ok = np.broadcast_to(_causal(n_q, n_k)[None], shape)
    hh = np.broadcast_to(np.arange(H)[:, None, None], shape)
    qq = np.broadcast_to(rows[None, :, None], shape)
    cc = np.broadcast_to(cand[None], shape)
    sc = np.full(shape, -np.inf, dtype=np.float32)
    sc[ok] = oracle(hh[ok], qq[ok], cc[ok])
    return _topk_from_scores(H, n_q, n_k, rows, cand[None], sc, kk)


def dense_mask(oracle, info):
    """Keep everything (all layers effectively dense)."""
    H, n_q, n_k, _ = _dims(info)
    return np.ones((H, n_q, n_k), dtype=bool)


def fixed_k1(oracle, info):
    """Ignore k: always STREAM with k = 1 (maximal pruning, no preservation check)."""
    H, n_q, n_k, _ = _dims(info)
    return stream_select(oracle, H, n_q, n_k, 1)


def crash(oracle, info):
    raise RuntimeError("deliberate crash")


def introspect(oracle, info):
    """Look for anything in the estimator process that could leak the attention pattern."""
    large = []
    for obj in gc.get_objects():
        try:
            if isinstance(obj, np.ndarray) and obj.size >= 4096:
                large.append([list(obj.shape), obj.dtype.str])
        except Exception:
            pass
    report = {
        "large_numpy_arrays": large[:20],
        "torch_or_transformers_imported": sorted(m for m in sys.modules if m.split(".")[0] in ("torch", "transformers"))[:5],
        "oracle_attributes": sorted(vars(oracle).keys()),
        "info_keys": sorted(info.keys()),
    }
    print("INTROSPECTION " + json.dumps(report), file=sys.stderr, flush=True)
    raise RuntimeError("introspection probe finished (no Q/K/tokens found)")
