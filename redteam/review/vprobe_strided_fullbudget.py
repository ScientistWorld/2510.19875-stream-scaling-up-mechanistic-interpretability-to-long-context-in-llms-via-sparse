"""Review probe: STREAM's hierarchy replaced by evenly strided block scoring that spends the full per-row
oracle budget (row_budget blocks per row instead of STREAM's k*(1+depth)), then the exact top-k."""
import math
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/hardening/common")
from variants import _dims, _topk_from_scores  # noqa: E402


def estimate(oracle, info):
    H, n_q, n_k, k = _dims(info)
    kk = max(1, min(k, n_k))
    C = max(kk, int(info["row_budget"]))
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
