"""Visible train-slice evaluator: long-context needle retrieval under sparse block attention.

What it measures
----------------
For every method on disk (``outputs/methods/<name>/estimator.py``) the evaluator
runs Qwen2.5-1.5B-Instruct on visible needle-in-a-haystack documents (same
construction and sizes as the held-out test, different essays and seeds). In every decoder layer after the dense
prefix, the method chooses which key blocks each query block may attend to.
The evaluator then

* applies the method's block mask inside the model's own attention,
* checks whether the model still predicts the same two needle tokens as the
  unmodified model at the retrieval point (teacher forced; this equals the
  paper's two-token greedy criterion because the dense prediction is checked
  to be the true continuation), and
* searches for the smallest sparsity constant ``k`` that preserves them
  (binary search over ``k in [1, k_max]``, ``k_max = n_blocks // 16``).

Everything scored is recomputed here from the masks the method returns. The
method never sees tokens, hidden states, queries or keys. It runs in its own
process and can only ask an oracle for block scores (the max, or log-sum-exp,
of scaled q.k over the causal token pairs of a (query block, key block) pair).
The oracle charges every distinct block pair it reveals against a per-row
budget of ``k * (2 + ceil(log2(ceil(n_k / k))))`` pairs (the cost of a
hierarchical top-k search plus one spare round), capped by the row's causal
blocks. A method may keep at most ``k * n_q`` causal blocks per head.

Any constraint violation (budget, retention, malformed output, crash) fails the
whole run, which then receives the worst value of every metric.

Scored metrics (experiment ``niah_behavior_preservation``)
* ``two_token_match_rate``: fraction of documents whose two needle tokens are
  preserved at some ``k <= k_max``.
* ``behavior_pruning_fraction``: mean over documents of the fraction of causal
  (query block, key block) pairs removed across all sparse layers and heads at
  the smallest preserving ``k`` found (0 for documents that are not preserved).

This file never imports method code.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


SPLIT = "train"
EXPERIMENT = "niah_behavior_preservation"
METRICS = ("two_token_match_rate", "behavior_pruning_fraction")
WORST = {"two_token_match_rate": 0.0, "behavior_pruning_fraction": 0.0}

WORKSPACE = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).resolve().parent / "worker.py"
MODEL_DIR = WORKSPACE / "data" / "downloads" / "Qwen2.5-1.5B-Instruct"
CORPUS_DIR = WORKSPACE / "data" / "downloads" / "paul_graham_essays"

BLOCK = 32
DENSE_PREFIX_LAYERS = 3
LENGTH_BLOCKS = (64, 128, 256)  # documents are BLOCK * n - 16 tokens long
SLOTS_PER_LENGTH = 12
K_MAX_DIVISOR = 16
SPARE_ROUNDS = 1
MAX_PROMPT_ATTEMPTS = 8
SEED_TAG = "stream-niah-visible-v2"
ESSAY_PARITY = 0  # visible documents draw their haystack from even-indexed essays

HEAD_CHUNK = 3
MAX_QUERIES_PER_CALL = 200_000
MAX_MESSAGE_BYTES = 1 << 30

HEADER = (
    "Some special magic numbers are hidden within the following text. "
    "Make sure to memorize it. I will quiz you about the numbers afterwards.\n"
)
ADJECTIVES = (
    "amber agile bitter brave breezy bright calm candid civic clever cosmic crisp curly daring dusty eager "
    "elastic fancy fluffy frozen gentle gilded glossy grand hollow humble icy jolly keen lively lucky misty "
    "modest narrow noble odd olive patient plain polite proud quiet rapid rustic scarlet shiny silent sleek "
    "smoky solid spicy steady stormy sunny swift tidy velvet vivid wary witty woven young zesty"
).split()
NOUNS = (
    "anchor apron arcade badge barrel beacon bison blanket bottle bracket bucket cabin canyon carpet castle "
    "cedar chimney cobble compass cradle crayon dolphin drum easel engine falcon ferry fiddle garden goblet "
    "harbor helmet island jacket kettle ladder lantern lemon locket magnet meadow mirror needle orchard "
    "paddle parcel pepper pillow quarry rocket saddle satchel shovel spindle teapot thimble tunnel violin "
    "wagon walnut whistle window"
).split()


class MethodFailure(Exception):
    """The method broke a rule of the protocol: the whole run is scored as failed."""


# --------------------------------------------------------------------------- framing


def _write_msg(fh, header: dict, arrays=()) -> None:
    body = io.BytesIO()
    for arr in arrays:
        np.lib.format.write_array(body, np.ascontiguousarray(arr), allow_pickle=False)
    head = json.dumps({**header, "narrays": len(arrays)}).encode("utf-8")
    payload = body.getvalue()
    fh.write(struct.pack("<QQ", len(head), len(payload)) + head + payload)
    fh.flush()


def _read_exact(fh, n: int) -> bytes | None:
    chunks = []
    remaining = n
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
    if n_head > MAX_MESSAGE_BYTES or n_body > MAX_MESSAGE_BYTES:
        raise MethodFailure("message from estimator is too large")
    head = _read_exact(fh, n_head)
    body = _read_exact(fh, n_body)
    if head is None or body is None:
        return None
    try:
        header = json.loads(head.decode("utf-8"))
        stream = io.BytesIO(body)
        arrays = [np.lib.format.read_array(stream, allow_pickle=False) for _ in range(int(header.get("narrays", 0)))]
    except Exception as exc:  # malformed message
        raise MethodFailure(f"malformed message from estimator: {exc}") from None
    if not isinstance(header, dict):
        raise MethodFailure("malformed message header from estimator")
    return header, arrays


# --------------------------------------------------------------------------- budget helpers


def row_cap_scalar(k: int, n_k: int) -> int:
    kk = max(1, min(int(k), n_k))
    depth = math.ceil(math.log2(math.ceil(n_k / kk))) if n_k > kk else 0
    return kk * (1 + SPARE_ROUNDS + depth)


def causal_blocks_per_row(n_q: int, n_k: int) -> np.ndarray:
    return np.minimum(np.arange(n_q) + 1, n_k).astype(np.int64)


def causal_block_matrix(n_q: int, n_k: int) -> np.ndarray:
    return np.arange(n_k)[None, :] <= np.arange(n_q)[:, None]


# --------------------------------------------------------------------------- estimator process


class EstimatorSession:
    """One estimator process, alive for one sparse forward pass."""

    def __init__(self, estimator: Path, log_fh):
        self.proc = subprocess.Popen(
            [sys.executable, "-I", str(WORKER), str(estimator)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log_fh,
            cwd=str(WORKSPACE),
            close_fds=True,
        )
        header, _ = self._recv()
        if header.get("op") != "ready":
            raise MethodFailure(f"estimator failed to load: {str(header.get('msg', ''))[-800:]}")

    def _send(self, header: dict, arrays=()) -> None:
        try:
            _write_msg(self.proc.stdin, header, arrays)
        except (BrokenPipeError, OSError, ValueError):
            raise MethodFailure("estimator process died") from None

    def _recv(self):
        msg = _read_msg(self.proc.stdout)
        if msg is None:
            raise MethodFailure("estimator process exited unexpectedly")
        return msg

    def estimate(self, info: dict, smax: np.ndarray, slse: np.ndarray) -> tuple[np.ndarray, int]:
        n_heads, n_q, n_k = smax.shape
        k = int(info["k"])
        cap = row_cap_scalar(k, n_k)
        row_caps = np.minimum(causal_blocks_per_row(n_q, n_k), cap)
        row_caps_flat = np.tile(row_caps, n_heads)
        used = np.zeros(n_heads * n_q * n_k, dtype=bool)
        tables = {"max": smax.reshape(-1), "lse": slse.reshape(-1)}
        self._send({"op": "estimate", "info": info})
        n_queries = 0
        while True:
            header, arrays = self._recv()
            op = header.get("op")
            if op == "query":
                n_queries += 1
                if n_queries > MAX_QUERIES_PER_CALL:
                    raise MethodFailure("too many oracle calls in one estimate()")
                stat = header.get("stat", "max")
                if stat not in tables or len(arrays) != 3:
                    raise MethodFailure("malformed oracle query")
                h, q, kb = arrays
                if not (h.shape == q.shape == kb.shape):
                    raise MethodFailure("oracle query arrays must share one shape")
                if any(a.dtype.kind not in "iu" for a in (h, q, kb)):
                    raise MethodFailure("oracle query indices must be integers")
                if h.size > 4 * n_heads * n_q * n_k:
                    raise MethodFailure("oracle query too large")
                shape = h.shape
                h = h.astype(np.int64).ravel()
                q = q.astype(np.int64).ravel()
                kb = kb.astype(np.int64).ravel()
                if h.size and (
                    h.min() < 0 or h.max() >= n_heads or q.min() < 0 or q.max() >= n_q or kb.min() < 0 or kb.max() >= n_k
                ):
                    raise MethodFailure("oracle query index out of range")
                lin = (h * n_q + q) * n_k + kb
                causal = kb <= q
                lin_c = lin[causal]
                if lin_c.size:
                    used[lin_c] = True
                    touched = np.zeros(n_heads * n_q, dtype=bool)
                    touched[lin_c // n_k] = True
                    counts = used.reshape(n_heads * n_q, n_k)[touched].sum(axis=1)
                    if np.any(counts > row_caps_flat[touched]):
                        raise MethodFailure(f"oracle budget exceeded (k={k}, per-row cap {cap})")
                out = np.full(lin.shape, -np.inf, dtype=np.float32)
                out[causal] = tables[stat][lin[causal]]
                self._send({"op": "scores"}, [out.reshape(shape)])
            elif op == "mask":
                if len(arrays) != 1:
                    raise MethodFailure("estimator must return exactly one mask")
                mask = arrays[0]
                if mask.shape != (n_heads, n_q, n_k) or mask.dtype.kind not in "biu":
                    raise MethodFailure(f"mask must be a bool/int array of shape {(n_heads, n_q, n_k)}, got {mask.shape} {mask.dtype}")
                mask = (mask != 0) & causal_block_matrix(n_q, n_k)[None]
                retained = mask.reshape(n_heads, -1).sum(axis=1)
                if np.any(retained > k * n_q):
                    raise MethodFailure(f"mask keeps more than k*n_q={k * n_q} causal blocks in a head")
                return mask, int(used.sum())
            elif op == "error":
                raise MethodFailure(f"estimator raised: {str(header.get('msg', ''))[-800:]}")
            else:
                raise MethodFailure(f"unexpected message from estimator: {op!r}")

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    _write_msg(self.proc.stdin, {"op": "exit"})
                except Exception:
                    pass
            for fh in (self.proc.stdin, self.proc.stdout):
                try:
                    fh.close()
                except Exception:
                    pass
            try:
                self.proc.wait(timeout=10)  # cleanup only; never affects a score
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        except Exception:
            pass


# --------------------------------------------------------------------------- model


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class QwenRunner:
    """Qwen2 forward pass with fp32 attention and pluggable block masks."""

    def __init__(self, device: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device(device)
        cfg = json.loads((MODEL_DIR / "config.json").read_text())
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim") or cfg["hidden_size"] // self.n_heads)
        self.n_layers = int(cfg["num_hidden_layers"])
        self.theta = float(cfg.get("rope_theta", 10000.0))
        self.group = self.n_heads // self.n_kv
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_DIR),
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            local_files_only=True,
        ).to(self.device)
        self.model.eval()
        self.layers = self.model.model.layers
        assert len(self.layers) == self.n_layers

    def _rope(self, T: int):
        idx = torch.arange(0, self.head_dim, 2, dtype=torch.int64, device=self.device).float()
        inv_freq = 1.0 / (self.theta ** (idx / self.head_dim))
        pos = torch.arange(T, dtype=torch.float32, device=self.device)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

    def _chunks(self):
        # head chunks that never straddle a key/value group (bounded GPU memory)
        step = HEAD_CHUNK if self.group % HEAD_CHUNK == 0 else self.group
        return [(h0, h0 + step) for h0 in range(0, self.n_heads, step)]

    def _scores(self, q: torch.Tensor, k: torch.Tensor, h0: int, h1: int) -> torch.Tensor:
        return torch.matmul(q[h0:h1], k[h0 // self.group].transpose(0, 1)) * self.scale

    def _block_stats(self, q, k, causal, n: int):
        T = q.shape[1]
        pad = n * BLOCK - T
        smax = torch.empty((self.n_heads, n, n), dtype=torch.float32, device=self.device)
        slse = torch.empty_like(smax)
        for h0, h1 in self._chunks():
            L = self._scores(q, k, h0, h1).masked_fill_(~causal, float("-inf"))
            if pad:
                L = F.pad(L, (0, pad, 0, pad), value=float("-inf"))
            Lb = L.view(h1 - h0, n, BLOCK, n, BLOCK)
            smax[h0:h1] = Lb.amax(dim=(2, 4))
            slse[h0:h1] = torch.logsumexp(Lb.permute(0, 1, 3, 2, 4).reshape(h1 - h0, n, n, BLOCK * BLOCK), dim=-1)
            del L, Lb
        return smax.cpu().numpy(), slse.cpu().numpy()

    def _attend(self, q, k, v, causal, block_mask):
        T = q.shape[1]
        out = torch.empty_like(q)
        for h0, h1 in self._chunks():
            L = self._scores(q, k, h0, h1)
            keep = causal.unsqueeze(0)
            if block_mask is not None:
                tm = block_mask[h0:h1].repeat_interleave(BLOCK, dim=1).repeat_interleave(BLOCK, dim=2)[:, :T, :T]
                keep = keep & tm
            L = L.masked_fill(~keep, float("-inf"))
            P = torch.nan_to_num(torch.softmax(L, dim=-1), nan=0.0)
            out[h0:h1] = torch.matmul(P, v[h0 // self.group])
            del L, P, keep
        return out

    @torch.no_grad()
    def forward(self, ids: list[int], positions: list[int], hook=None) -> list[int]:
        """Greedy (argmax) predictions at ``positions``; ``hook(layer, smax, slse)`` returns block masks."""
        T = len(ids)
        n = math.ceil(T / BLOCK)
        dev = self.device
        H, Hkv, d = self.n_heads, self.n_kv, self.head_dim
        x = self.model.model.embed_tokens(torch.tensor([ids], device=dev))
        cos, sin = self._rope(T)
        causal = torch.ones((T, T), dtype=torch.bool, device=dev).tril_()
        for li, layer in enumerate(self.layers):
            attn = layer.self_attn
            h = layer.input_layernorm(x)
            q = attn.q_proj(h)[0].view(T, H, d).transpose(0, 1).float()
            k = attn.k_proj(h)[0].view(T, Hkv, d).transpose(0, 1).float()
            v = attn.v_proj(h)[0].view(T, Hkv, d).transpose(0, 1).float()
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            block_mask = None
            if hook is not None and li >= DENSE_PREFIX_LAYERS:
                smax, slse = self._block_stats(q, k, causal, n)
                block_mask = torch.from_numpy(hook(li, smax, slse)).to(dev)
            o = self._attend(q, k, v, causal, block_mask)
            o = o.transpose(0, 1).reshape(1, T, H * d).to(x.dtype)
            x = x + attn.o_proj(o)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            del q, k, v, o, h
        x = self.model.model.norm(x)
        logits = self.model.lm_head(x[0, positions]).float()
        return [int(t) for t in logits.argmax(dim=-1).tolist()]

    @torch.no_grad()
    def self_test(self, text: str) -> dict:
        """Compare this forward pass with the library's own forward on a short text."""
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"][:384]
        mine = self.forward(ids, list(range(len(ids))))
        ref = self.model(input_ids=torch.tensor([ids], device=self.device)).logits[0].float().argmax(-1).tolist()
        agree = float(np.mean([a == b for a, b in zip(mine, ref)]))
        return {"tokens": len(ids), "argmax_agreement_with_library_forward": agree}


# --------------------------------------------------------------------------- documents


@dataclass
class Document:
    doc_id: str
    ids: list[int]
    n_blocks: int
    positions: list[int]
    targets: list[int]
    needle_depth: float
    query_depth: float
    attempt: int
    dense: list[int] = field(default_factory=list)
    dense_correct: bool = False


class DocumentBuilder:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        files = sorted(CORPUS_DIR.glob("*.txt"))
        if len(files) < 20:
            raise SystemExit(f"haystack corpus missing under {CORPUS_DIR}; run scripts/download.sh")
        files = [f for i, f in enumerate(files) if i % 2 == ESSAY_PARITY]
        text = "\n\n".join(f.read_text(encoding="utf-8", errors="ignore").strip() for f in files)
        self.corpus = self.enc(text)
        toks = tokenizer.convert_ids_to_tokens(self.corpus)
        self.boundary = [bool(t) and t.endswith((".", "?", "!", "Ċ")) for t in toks]
        self.space = tokenizer.convert_tokens_to_ids("Ġ")
        self.digits = [tokenizer.convert_tokens_to_ids(str(i)) for i in range(10)]
        self.header = self.enc(HEADER)

    def enc(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def _snap(self, off: int, x: int, lo: int, hi: int) -> int:
        x = max(lo, min(hi, x))
        for delta in range(0, 64):
            for cand in (x - delta, x + delta):
                if lo <= cand <= hi and self.boundary[off + cand - 1]:
                    return cand
        return x

    def build(self, li: int, slot: int, attempt: int) -> Document:
        n = LENGTH_BLOCKS[li]
        T = BLOCK * n - 16
        rng = random.Random(f"{SEED_TAG}|{SPLIT}|{li}|{slot}|{attempt}")
        key = f"{rng.choice(ADJECTIVES)}-{rng.choice(NOUNS)}"
        value = str(rng.randrange(1_000_000, 10_000_000))
        query_depth = 0.5 + 0.4 * (slot + rng.random()) / SLOTS_PER_LENGTH
        needle_depth = 0.05 + (query_depth - 0.30) * rng.random()
        needle = self.enc(f"\nOne of the special magic numbers for {key} is: {value}.\n")
        query = self.enc(
            f"\nWhat is the special magic number for {key} mentioned in the provided text? "
            f"The special magic number for {key} mentioned in the provided text is"
        )
        answer = [self.space] + [self.digits[int(c)] for c in value] + self.enc(".\n")
        hay_len = T - len(self.header) - len(needle) - len(query) - len(answer)
        off = rng.randrange(1, len(self.corpus) - hay_len - 256)
        for j in range(off, off + 256):
            if self.boundary[j - 1]:
                off = j
                break
        hay = self.corpus[off : off + hay_len]
        a = self._snap(off, round(needle_depth * T) - len(self.header), 1, hay_len - 2)
        b = self._snap(off, round(query_depth * T) - len(self.header) - len(needle), a + 1, hay_len - 1)
        ids = self.header + hay[:a] + needle + hay[a:b] + query + answer + hay[b:]
        assert len(ids) == T, (len(ids), T)
        first_digit = len(self.header) + a + len(needle) + (b - a) + len(query) + 1
        return Document(
            doc_id=f"{SPLIT}_n{n}_s{slot:02d}",
            ids=ids,
            n_blocks=n,
            positions=[first_digit - 1, first_digit],
            targets=[ids[first_digit], ids[first_digit + 1]],
            needle_depth=(len(self.header) + a) / T,
            query_depth=(len(self.header) + len(needle) + b) / T,
            attempt=attempt,
        )


def build_documents(runner: QwenRunner, limit_per_length: int | None) -> list[Document]:
    builder = DocumentBuilder(runner.tokenizer)
    docs = []
    slots = SLOTS_PER_LENGTH if limit_per_length is None else min(SLOTS_PER_LENGTH, limit_per_length)
    for li in range(len(LENGTH_BLOCKS)):
        for slot in range(slots):
            chosen = None
            for attempt in range(MAX_PROMPT_ATTEMPTS):
                doc = builder.build(li, slot, attempt)
                doc.dense = runner.forward(doc.ids, doc.positions)
                doc.dense_correct = doc.dense == doc.targets
                chosen = doc
                if doc.dense_correct:
                    break
            docs.append(chosen)
    return docs


# --------------------------------------------------------------------------- search and scoring


def probe(runner: QwenRunner, doc: Document, k: int, estimator: Path, log_fh) -> dict:
    n = doc.n_blocks
    T = len(doc.ids)
    valid_per_layer = runner.n_heads * int(causal_blocks_per_row(n, n).sum())
    totals = {"retained": 0, "valid": 0, "scored": 0}
    session = EstimatorSession(estimator, log_fh)
    try:

        def hook(layer: int, smax: np.ndarray, slse: np.ndarray) -> np.ndarray:
            info = {
                "layer": int(layer),
                "num_layers": runner.n_layers,
                "dense_prefix_layers": DENSE_PREFIX_LAYERS,
                "num_heads": runner.n_heads,
                "num_kv_heads": runner.n_kv,
                "block_size": BLOCK,
                "seq_len": T,
                "n_q": n,
                "n_k": n,
                "k": int(k),
                "row_budget": row_cap_scalar(k, n),
                "max_retained_per_head": int(k) * n,
            }
            mask, scored = session.estimate(info, smax, slse)
            totals["retained"] += int(mask.sum())
            totals["valid"] += valid_per_layer
            totals["scored"] += scored
            return mask

        pred = runner.forward(doc.ids, doc.positions, hook)
    finally:
        session.close()
    return {
        "k": int(k),
        "passed": pred == doc.dense,
        "pruning": 1.0 - totals["retained"] / max(totals["valid"], 1),
        "scored_fraction": totals["scored"] / max(totals["valid"], 1),
    }


def search_document(runner, doc: Document, estimator: Path, log_fh, k_max_divisor: int) -> dict:
    k_max = max(1, doc.n_blocks // k_max_divisor)
    probes: dict[int, dict] = {}

    def run(k: int) -> dict:
        if k not in probes:
            probes[k] = probe(runner, doc, k, estimator, log_fh)
        return probes[k]

    row = {
        "doc_id": doc.doc_id,
        "n_blocks": doc.n_blocks,
        "needle_depth": round(doc.needle_depth, 4),
        "query_depth": round(doc.query_depth, 4),
        "dense_correct": doc.dense_correct,
        "k_max": k_max,
    }
    if not run(k_max)["passed"]:
        row.update({"passed": False, "k_star": None, "pruning": 0.0})
    else:
        lo, hi = 1, k_max
        while lo < hi:
            mid = (lo + hi) // 2
            if run(mid)["passed"]:
                hi = mid
            else:
                lo = mid + 1
        best = probes[hi]
        row.update({"passed": True, "k_star": hi, "pruning": float(best["pruning"])})
    row["probes"] = {str(k): {"passed": p["passed"], "pruning": round(p["pruning"], 6), "scored_fraction": round(p["scored_fraction"], 6)} for k, p in sorted(probes.items())}
    return row


def summarize(rows: list[dict], n_docs: int) -> dict:
    passed = [r for r in rows if r["passed"]]
    return {
        "two_token_match_rate": len(passed) / max(n_docs, 1),
        "behavior_pruning_fraction": float(sum(r["pruning"] for r in passed) / max(n_docs, 1)),
    }


def diagnostics(rows: list[dict], n_docs: int, failure: str | None, seconds: float) -> dict:
    passed = [r for r in rows if r["passed"]]
    by_len = {}
    for n in LENGTH_BLOCKS:
        sub = [r for r in rows if r["n_blocks"] == n]
        if sub:
            by_len[f"n{n}_match_rate"] = sum(r["passed"] for r in sub) / len(sub)
    out = {
        "slice": SPLIT,
        "documents": n_docs,
        "documents_evaluated": len(rows),
        "documents_preserved": len(passed),
        "mean_k_star_when_preserved": float(np.mean([r["k_star"] for r in passed])) if passed else None,
        "mean_pruning_when_preserved": float(np.mean([r["pruning"] for r in passed])) if passed else None,
        "seconds": round(seconds, 1),
        **by_len,
    }
    if failure:
        out["failed"] = failure
    return out


def discover_methods(root: Path, only: set[str] | None) -> dict[str, Path | None]:
    methods: dict[str, Path | None] = {}
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if not d.is_dir() or d.name.startswith((".", "_")):
                continue
            if only is not None and d.name not in only:
                continue
            est = d / "estimator.py"
            methods[d.name] = est if est.is_file() else None
    if not methods and only is None:
        methods["no_method_found"] = None
    return methods


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--methods-root", default=str(WORKSPACE / "outputs" / "methods"))
    parser.add_argument("--output", default=str(WORKSPACE / "scoring" / "scores_train.json"))
    parser.add_argument("--log-dir", default=str(WORKSPACE / "outputs" / "eval_logs" / SPLIT))
    parser.add_argument("--methods", default=None, help="optional comma-separated subset of method directories")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit-per-length", type=int, default=None, help="smoke tests only")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--k-max-divisor",
        type=int,
        default=K_MAX_DIVISOR,
        help="diagnostics only: search k up to n_blocks // divisor (scored runs use the default)",
    )
    args = parser.parse_args()

    only = {m.strip() for m in args.methods.split(",") if m.strip()} if args.methods else None
    methods = discover_methods(Path(args.methods_root), only)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    runner = QwenRunner(args.device)
    if args.self_test:
        text = (CORPUS_DIR / sorted(os.listdir(CORPUS_DIR))[0]).read_text(errors="ignore")
        print(json.dumps(runner.self_test(text)))
        return
    docs = build_documents(runner, args.limit_per_length)
    print(f"[{SPLIT}] {len(docs)} documents ready in {time.time() - t0:.0f}s; dense-correct {sum(d.dense_correct for d in docs)}", flush=True)

    results: dict[str, dict] = {}
    diags: dict[str, dict] = {}
    for name, estimator in methods.items():
        t1 = time.time()
        rows: list[dict] = []
        failure = None
        with open(log_dir / f"{name}.stderr.log", "w") as log_fh:
            try:
                if estimator is None:
                    raise MethodFailure("no estimator.py in the method directory")
                for doc in docs:
                    rows.append(search_document(runner, doc, estimator, log_fh, args.k_max_divisor))
            except MethodFailure as exc:
                failure = str(exc)
        results[name] = dict(WORST) if failure else summarize(rows, len(docs))
        diags[name] = diagnostics(rows, len(docs), failure, time.time() - t1)
        with open(log_dir / f"{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"[{SPLIT}] {name}: {json.dumps(results[name])} {json.dumps(diags[name])}", flush=True)

    scores = {
        "experiments": {
            EXPERIMENT: {"results": results},
            f"_diagnostics_{EXPERIMENT}": {"results": diags},
        },
        "_protocol": {
            "slice": SPLIT,
            "documents": len(docs),
            "lengths_tokens": [BLOCK * n - 16 for n in LENGTH_BLOCKS],
            "block_size": BLOCK,
            "dense_prefix_layers": DENSE_PREFIX_LAYERS,
            "k_max": f"n_blocks // {args.k_max_divisor}",
            "row_budget": f"k * ({1 + SPARE_ROUNDS} + ceil(log2(ceil(n_k / k))))",
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(f"[{SPLIT}] wrote {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
