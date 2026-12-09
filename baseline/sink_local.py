"""Baseline: attention-sink block 0 plus the k-1 most recent key blocks.

A StreamingLLM-style static pattern; with k = 1 only the diagonal block is kept.
No content-based selection and no oracle calls.
"""

import numpy as np


def estimate(oracle, info):
    H, n_q, n_k, k = int(info["num_heads"]), int(info["n_q"]), int(info["n_k"]), int(info["k"])
    i = np.arange(n_q)[:, None]
    j = np.arange(n_k)[None, :]
    if k <= 1:
        row = j == i
    else:
        row = (j <= i) & ((j > i - (k - 1)) | (j == 0))
    return np.broadcast_to(row, (H, n_q, n_k)).copy()
