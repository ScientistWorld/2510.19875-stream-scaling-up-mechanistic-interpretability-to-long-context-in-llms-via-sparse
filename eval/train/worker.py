"""Estimator host process for the visible train-slice evaluator.

Started by ``eval/train/evaluate.py`` as ``python -I worker.py <estimator.py>``.
It loads the submitted ``estimate(oracle, info)`` function and answers the
evaluator's requests over stdin/stdout (length-prefixed JSON + .npy frames).
The estimator's own prints go to stderr. Nothing from the evaluator's memory
(tokens, hidden states, queries, keys) exists in this process: the only window
on the attention pattern is the block-score oracle below.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import struct
import sys
import traceback
from pathlib import Path

import numpy as np


def _write_msg(fh, header, arrays=()):
    body = io.BytesIO()
    for arr in arrays:
        np.lib.format.write_array(body, np.ascontiguousarray(arr), allow_pickle=False)
    head = json.dumps({**header, "narrays": len(arrays)}).encode("utf-8")
    payload = body.getvalue()
    fh.write(struct.pack("<QQ", len(head), len(payload)) + head + payload)
    fh.flush()


def _read_exact(fh, n):
    chunks, remaining = [], n
    while remaining > 0:
        chunk = fh.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_msg(fh):
    raw = _read_exact(fh, 16)
    if raw is None:
        return None
    n_head, n_body = struct.unpack("<QQ", raw)
    head = _read_exact(fh, n_head)
    body = _read_exact(fh, n_body)
    if head is None or body is None:
        return None
    header = json.loads(head.decode("utf-8"))
    stream = io.BytesIO(body)
    arrays = [np.lib.format.read_array(stream, allow_pickle=False) for _ in range(int(header.get("narrays", 0)))]
    return header, arrays


class OracleClosed(Exception):
    pass


class BlockScoreOracle:
    """Block scores for one decoder layer, all heads.

    ``oracle(heads, q_blocks, k_blocks, stat="max")`` returns float32 scores
    with the broadcast shape of the three index arrays. ``stat="max"`` is the
    largest scaled logit q.k/sqrt(d) over the causal token pairs of the block
    pair; ``stat="lse"`` is their log-sum-exp. Non-causal pairs
    (``k_block > q_block``) return ``-inf`` and are free. Every distinct causal
    (head, q_block, k_block) revealed during this ``estimate`` call is charged
    once (whatever the stat) against that (head, q_block) row's budget
    ``min(q_block + 1, info["row_budget"])``. Exceeding it fails the run.
    """

    def __init__(self, fin, fout, info):
        self._fin, self._fout = fin, fout
        self.num_heads = int(info["num_heads"])
        self.n_q = int(info["n_q"])
        self.n_k = int(info["n_k"])
        self.row_budget = np.minimum(np.minimum(np.arange(self.n_q) + 1, self.n_k), int(info["row_budget"]))
        self._seen = np.zeros((self.num_heads, self.n_q, self.n_k), dtype=bool)

    def __call__(self, heads, q_blocks, k_blocks, stat="max"):
        h, q, k = np.broadcast_arrays(np.asarray(heads), np.asarray(q_blocks), np.asarray(k_blocks))
        h, q, k = (np.ascontiguousarray(a, dtype=np.int64) for a in (h, q, k))
        _write_msg(self._fout, {"op": "query", "stat": stat}, [h, q, k])
        msg = _read_msg(self._fin)
        if msg is None or msg[0].get("op") != "scores":
            raise OracleClosed("evaluator rejected the oracle query")
        causal = k <= q
        if causal.any():
            self._seen[h[causal], q[causal], k[causal]] = True
        return msg[1][0]

    def used(self):
        """Distinct causal key blocks already scored, per (head, q_block)."""
        return self._seen.sum(axis=-1)

    def remaining(self):
        """Budget left, per (head, q_block)."""
        return self.row_budget[None, :] - self.used()


def main():
    estimator_path = Path(sys.argv[1]).resolve()
    fin = os.fdopen(os.dup(0), "rb")
    fout = os.fdopen(os.dup(1), "wb")
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    sys.path.insert(0, str(estimator_path.parent))
    try:
        spec = importlib.util.spec_from_file_location("submitted_estimator", estimator_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        estimate = module.estimate
    except BaseException:
        _write_msg(fout, {"op": "error", "msg": traceback.format_exc()})
        return
    _write_msg(fout, {"op": "ready"})
    while True:
        msg = _read_msg(fin)
        if msg is None or msg[0].get("op") == "exit":
            return
        header, _ = msg
        if header.get("op") != "estimate":
            return
        info = dict(header["info"])
        oracle = BlockScoreOracle(fin, fout, info)
        try:
            mask = np.asarray(estimate(oracle, info))
            if mask.dtype == bool:
                mask = mask.astype(np.uint8)
        except OracleClosed:
            return
        except BaseException:
            _write_msg(fout, {"op": "error", "msg": traceback.format_exc()})
            return
        try:
            _write_msg(fout, {"op": "mask"}, [mask])
        except BaseException:
            _write_msg(fout, {"op": "error", "msg": traceback.format_exc()})
            return


if __name__ == "__main__":
    main()
