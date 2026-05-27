"""PyTorch implementation of STREAM hierarchical sparse attention tracing."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch


@dataclass
class StreamResult:
    indices: torch.Tensor
    scores: torch.Tensor
    block_mask: torch.Tensor


def causal_block_mask(num_q_blocks: int, num_k_blocks: int, b_q: int, b_k: int, device) -> torch.Tensor:
    q_ends = (torch.arange(num_q_blocks, device=device) + 1) * b_q - 1
    k_starts = torch.arange(num_k_blocks, device=device) * b_k
    return k_starts[None, :] <= q_ends[:, None]


def stream_mask_indices(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    b_q: int,
    b_k: int,
    top_k: int,
    causal: bool = True,
) -> StreamResult:
    """Estimate top key blocks per query block using Algorithm 2 from STREAM.

    Args:
        q: [T, D] query vectors for one attention head.
        k: [T, D] key vectors for the corresponding key/value head.
        b_q: query block size.
        b_k: key block size.
        top_k: number of key blocks retained per query block.
        causal: whether to respect a lower-triangular attention mask.
    """

    if q.ndim != 2 or k.ndim != 2:
        raise ValueError("q and k must be [T, D] tensors")
    if q.shape != k.shape:
        raise ValueError(f"q and k shape mismatch: {q.shape} vs {k.shape}")

    T, d = q.shape
    lcm = b_q * b_k // math.gcd(b_q, b_k)
    padded_T = math.ceil(T / lcm) * lcm
    if padded_T > T:
        pad = padded_T - T
        q = torch.nn.functional.pad(q, (0, 0, 0, pad))
        k = torch.nn.functional.pad(k, (0, 0, 0, pad))

    num_q = padded_T // b_q
    num_k = padded_T // b_k
    q_blocks = q.reshape(num_q, b_q, d)
    k_blocks = k.reshape(num_k, b_k, d)
    valid_blocks = causal_block_mask(num_q, num_k, b_q, b_k, q.device)
    if not causal:
        valid_blocks[:] = True

    kk = max(1, min(int(top_k), num_k))
    n_it = int(math.ceil(math.log2(max(num_k, 2)))) + 2
    all_indices = torch.zeros((num_q, kk), dtype=torch.long, device=q.device)
    all_scores = torch.full((num_q, kk), -torch.inf, dtype=q.dtype, device=q.device)

    for qb in range(num_q):
        starts = torch.round(torch.arange(kk, device=q.device) * num_k / kk).long()
        ends = torch.round((torch.arange(kk, device=q.device) + 1) * num_k / kk).long() - 1
        ends = torch.clamp(ends, max=num_k - 1)
        scores = torch.zeros(kk, dtype=q.dtype, device=q.device)

        for _ in range(n_it):
            if bool(torch.all(ends <= starts)):
                break
            mids = (starts + ends) // 2
            branch_starts = torch.cat([starts, torch.minimum(mids + 1, ends)])
            branch_ends = torch.cat([mids, ends])
            branch_scores = torch.full((2 * kk,), -torch.inf, dtype=q.dtype, device=q.device)

            for h in range(2 * kk):
                s = int(branch_starts[h].item())
                e = int(branch_ends[h].item())
                if e < s:
                    continue
                valid_range = valid_blocks[qb, s : e + 1]
                if not bool(valid_range.any()):
                    continue
                rel = int(torch.argmax(valid_range.to(torch.int32)).item())
                rep = s + rel
                branch_scores[h] = torch.max(q_blocks[qb] @ k_blocks[rep].T)

            if not bool(torch.isfinite(branch_scores).any()):
                break
            top = torch.topk(branch_scores, k=kk).indices
            starts = branch_starts[top]
            ends = branch_ends[top]
            scores = branch_scores[top]

        final_idx = []
        final_scores = []
        for j in range(kk):
            s = int(starts[j].item())
            e = int(ends[j].item())
            valid = valid_blocks[qb, s : e + 1]
            if bool(valid.any()):
                rel = int(torch.argmax(valid.to(torch.int32)).item())
                idx = s + rel
                score = torch.max(q_blocks[qb] @ k_blocks[idx].T)
            else:
                idx = min(max(s, 0), num_k - 1)
                score = torch.tensor(-torch.inf, dtype=q.dtype, device=q.device)
            final_idx.append(idx)
            final_scores.append(score)

        all_indices[qb] = torch.tensor(final_idx, dtype=torch.long, device=q.device)
        all_scores[qb] = torch.stack(final_scores)

    block_mask = torch.zeros((num_q, num_k), dtype=torch.bool, device=q.device)
    block_mask.scatter_(1, all_indices, True)
    block_mask &= valid_blocks
    return StreamResult(indices=all_indices, scores=all_scores, block_mask=block_mask)


def exact_dense_block_topk(q: torch.Tensor, k: torch.Tensor, *, b_q: int, b_k: int, top_k: int) -> torch.Tensor:
    """Dense reference: exact max-QK top key blocks per query block."""

    T, d = q.shape
    lcm = b_q * b_k // math.gcd(b_q, b_k)
    padded_T = math.ceil(T / lcm) * lcm
    if padded_T > T:
        pad = padded_T - T
        q = torch.nn.functional.pad(q, (0, 0, 0, pad))
        k = torch.nn.functional.pad(k, (0, 0, 0, pad))
    num_q = padded_T // b_q
    num_k = padded_T // b_k
    q_blocks = q.reshape(num_q, b_q, d)
    k_blocks = k.reshape(num_k, b_k, d)
    valid = causal_block_mask(num_q, num_k, b_q, b_k, q.device)
    scores = torch.empty((num_q, num_k), dtype=q.dtype, device=q.device)
    for qb in range(num_q):
        block_scores = torch.stack([torch.max(q_blocks[qb] @ k_blocks[kb].T) for kb in range(num_k)])
        scores[qb] = torch.where(valid[qb], block_scores, torch.tensor(-torch.inf, dtype=q.dtype, device=q.device))
    kk = max(1, min(int(top_k), num_k))
    dense_idx = torch.topk(scores, k=kk, dim=-1).indices
    dense_mask = torch.zeros((num_q, num_k), dtype=torch.bool, device=q.device)
    dense_mask.scatter_(1, dense_idx, True)
    dense_mask &= valid
    return dense_mask


def sparse_attention_relative_error(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_mask: torch.Tensor,
    *,
    b_q: int,
    b_k: int,
) -> float:
    """Compare dense attention output to output with a block sparse mask."""

    T, d = q.shape
    score = (q @ k.T) / math.sqrt(d)
    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=q.device))
    dense_score = score.masked_fill(~causal, -torch.inf)
    dense_out = torch.softmax(dense_score.float(), dim=-1).to(v.dtype) @ v

    num_q, num_k = block_mask.shape
    token_mask = block_mask.repeat_interleave(b_q, dim=0).repeat_interleave(b_k, dim=1)[:T, :T]
    token_mask &= causal
    sparse_score = score.masked_fill(~token_mask, -torch.inf)
    sparse_out = torch.softmax(sparse_score.float(), dim=-1).to(v.dtype) @ v
    return float((sparse_out - dense_out).norm() / dense_out.norm().clamp_min(1e-6))
