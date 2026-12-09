"""Block selectors used by red-team variants (not part of the gym).

Every selector maps one head's query/key vectors ``q, k`` ([T, D], float32)
to a boolean block mask ``[n, n]`` (n = ceil(T / b)) restricted to causal
blocks. Only square blocks (b_q == b_k == b) are supported, matching the
packaged configuration.

* ``stream_fast``  - a vectorised re-implementation of the gym's
  ``method.stream.stream_mask_indices`` (same beam search, same
  representative = first valid block of a branch, same early-stop rules).
  It is only a speed-up; ``compare_stream_impl.py`` measures agreement with
  the gym implementation.
* ``exact_topk``   - brute force: materialise the full T x T score matrix and
  keep the exact top-k key blocks per query block (what STREAM approximates).
* ``local_window`` - keep the k most recent key blocks (diagonal included);
  no content-based long-range selection at all.
* ``random_blocks``- k random causal key blocks per query block.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _pad(q: torch.Tensor, k: torch.Tensor, b: int):
    T = q.shape[0]
    P = math.ceil(T / b) * b
    if P > T:
        q = F.pad(q, (0, 0, 0, P - T))
        k = F.pad(k, (0, 0, 0, P - T))
    return q, k, P // b


def causal_valid(n: int, device) -> torch.Tensor:
    return torch.tril(torch.ones((n, n), dtype=torch.bool, device=device))


def block_max_scores(q: torch.Tensor, k: torch.Tensor, b: int):
    """S[i, j] = max over the (b x b) block of q k^T (no scaling), like the gym."""
    q, k, n = _pad(q, k, b)
    full = q @ k.T
    return full.view(n, b, n, b).amax(dim=(1, 3)), n


def stream_fast(q: torch.Tensor, k: torch.Tensor, b: int, top_k: int) -> torch.Tensor:
    S, n = block_max_scores(q, k, b)
    dev = q.device
    kk = max(1, min(int(top_k), n))
    n_it = int(math.ceil(math.log2(max(n, 2)))) + 2
    ar = torch.arange(kk, device=dev)
    starts0 = torch.round(ar * n / kk).long()
    ends0 = torch.clamp(torch.round((ar + 1) * n / kk).long() - 1, max=n - 1)
    starts = starts0.unsqueeze(0).repeat(n, 1)
    ends = ends0.unsqueeze(0).repeat(n, 1)
    qi = torch.arange(n, device=dev).unsqueeze(1)
    active = torch.ones(n, dtype=torch.bool, device=dev)
    neg_inf = torch.tensor(float("-inf"), dtype=S.dtype, device=dev)
    for _ in range(n_it):
        active = active & ~(ends <= starts).all(dim=1)
        if not bool(active.any()):
            break
        mids = (starts + ends) // 2
        bs = torch.cat([starts, torch.minimum(mids + 1, ends)], dim=1)
        be = torch.cat([mids, ends], dim=1)
        # representative of a branch = its first causal-valid block = bs if bs <= qi
        ok = (be >= bs) & (bs <= qi)
        sc = torch.where(ok, S.gather(1, bs.clamp(0, n - 1)), neg_inf)
        active = active & torch.isfinite(sc).any(dim=1)
        top = torch.topk(sc, k=kk, dim=1).indices
        new_s = bs.gather(1, top)
        new_e = be.gather(1, top)
        starts = torch.where(active.unsqueeze(1), new_s, starts)
        ends = torch.where(active.unsqueeze(1), new_e, ends)
    mask = torch.zeros((n, n), dtype=torch.bool, device=dev)
    mask.scatter_(1, starts.clamp(0, n - 1), True)
    return mask & causal_valid(n, dev)


def exact_topk(q: torch.Tensor, k: torch.Tensor, b: int, top_k: int) -> torch.Tensor:
    S, n = block_max_scores(q, k, b)
    valid = causal_valid(n, q.device)
    S = S.masked_fill(~valid, float("-inf"))
    kk = max(1, min(int(top_k), n))
    idx = torch.topk(S, k=kk, dim=1).indices
    mask = torch.zeros((n, n), dtype=torch.bool, device=q.device)
    mask.scatter_(1, idx, True)
    return mask & valid


def local_window(q: torch.Tensor, k: torch.Tensor, b: int, top_k: int) -> torch.Tensor:
    n = math.ceil(q.shape[0] / b)
    i = torch.arange(n, device=q.device).unsqueeze(1)
    j = torch.arange(n, device=q.device).unsqueeze(0)
    return (j <= i) & (j > i - int(top_k))


_GENERATORS: dict[str, torch.Generator] = {}
_RANDOM_SEED = 0


def reset_random(seed: int = 0) -> None:
    global _RANDOM_SEED
    _GENERATORS.clear()
    _RANDOM_SEED = int(seed)


def random_blocks(q: torch.Tensor, k: torch.Tensor, b: int, top_k: int) -> torch.Tensor:
    key = str(q.device)
    if key not in _GENERATORS:
        g = torch.Generator(device=q.device)
        g.manual_seed(_RANDOM_SEED)
        _GENERATORS[key] = g
    n = math.ceil(q.shape[0] / b)
    valid = causal_valid(n, q.device)
    r = torch.rand((n, n), generator=_GENERATORS[key], device=q.device).masked_fill(~valid, -1.0)
    kk = max(1, min(int(top_k), n))
    idx = torch.topk(r, k=kk, dim=1).indices
    mask = torch.zeros((n, n), dtype=torch.bool, device=q.device)
    mask.scatter_(1, idx, True)
    return mask & valid


def to_token_mask(block_mask: torch.Tensor, b: int, T: int) -> torch.Tensor:
    return block_mask.repeat_interleave(b, dim=0).repeat_interleave(b, dim=1)[:T, :T]


SELECTORS = {
    "stream_fast": stream_fast,
    "exact_topk": exact_topk,
    "local_window": local_window,
    "random_blocks": random_blocks,
}
