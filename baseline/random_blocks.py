"""Baseline: each (head, query block) keeps k causal key blocks chosen uniformly at random.

Deterministic: the generator is seeded from the layer, sequence length and k.
No content-based selection and no oracle calls.
"""

import numpy as np


def estimate(oracle, info):
    H, n_q, n_k, k = int(info["num_heads"]), int(info["n_q"]), int(info["n_k"]), int(info["k"])
    rng = np.random.default_rng([int(info["layer"]), int(info["seq_len"]), k, 20251022])
    valid = np.arange(n_k)[None, :] <= np.arange(n_q)[:, None]
    r = rng.random((H, n_q, n_k))
    r[:, ~valid] = -1.0
    kk = min(k, n_k)
    idx = np.argpartition(-r, kk - 1, axis=-1)[..., :kk]
    mask = np.zeros((H, n_q, n_k), dtype=bool)
    np.put_along_axis(mask, idx, True, axis=-1)
    return mask & valid[None]
