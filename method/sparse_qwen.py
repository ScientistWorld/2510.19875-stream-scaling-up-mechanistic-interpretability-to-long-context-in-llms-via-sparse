"""Sparse STREAM attention patching for Qwen2-style causal LMs.

This module is intentionally method-side code: it applies STREAM masks inside
Qwen attention layers so the paper's two-token preservation criterion can be
measured from actual sparse-attention model outputs.
"""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import math
from types import MethodType
from typing import Iterator

import torch

from method.stream import stream_mask_indices


def _apply_rope(q, k, cos, sin, position_ids):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    signature = inspect.signature(apply_rotary_pos_emb)
    if "position_ids" in signature.parameters:
        return apply_rotary_pos_emb(q, k, cos, sin, position_ids)
    return apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _stream_token_mask(q: torch.Tensor, k: torch.Tensor, *, b_q: int, b_k: int, top_k: int) -> torch.Tensor:
    result = stream_mask_indices(q.float(), k.float(), b_q=b_q, b_k=b_k, top_k=top_k, causal=True)
    token_mask = result.block_mask.repeat_interleave(b_q, dim=0).repeat_interleave(b_k, dim=1)
    return token_mask[: q.shape[0], : k.shape[0]]


def make_sparse_attention_forward(attn, layer_idx: int, *, b_q: int, b_k: int, top_k: int, dense_prefix_layers: int):
    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        if past_key_value is not None or use_cache:
            raise NotImplementedError("STREAM behavioral check runs with use_cache=False")

        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        num_heads = getattr(self, "num_heads", self.config.num_attention_heads)
        num_kv_heads = getattr(self, "num_key_value_heads", self.config.num_key_value_heads)
        head_dim = getattr(self, "head_dim", self.config.hidden_size // self.config.num_attention_heads)

        query_states = query_states.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)

        if hasattr(self, "q_norm"):
            query_states = self.q_norm(query_states)
        if hasattr(self, "k_norm"):
            key_states = self.k_norm(key_states)

        if position_embeddings is None:
            if position_ids is None:
                position_ids = torch.arange(q_len, device=hidden_states.device).unsqueeze(0)
            try:
                cos, sin = self.rotary_emb(value_states, position_ids)
            except AttributeError:
                cos, sin = self.model.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        query_states, key_states = _apply_rope(query_states, key_states, cos, sin, position_ids)

        kv_groups = num_heads // num_kv_heads
        key_for_scores = _repeat_kv(key_states, kv_groups)
        value_for_scores = _repeat_kv(value_states, kv_groups)
        attn_weights = torch.matmul(query_states, key_for_scores.transpose(2, 3)) / math.sqrt(head_dim)

        causal = torch.tril(torch.ones((q_len, q_len), dtype=torch.bool, device=hidden_states.device))
        keep = causal.unsqueeze(0).unsqueeze(0).expand(bsz, num_heads, q_len, q_len).clone()

        if layer_idx >= dense_prefix_layers:
            for batch_idx in range(bsz):
                for head_idx in range(num_heads):
                    kv_idx = head_idx // kv_groups
                    head_mask = _stream_token_mask(
                        query_states[batch_idx, head_idx],
                        key_states[batch_idx, kv_idx],
                        b_q=b_q,
                        b_k=b_k,
                        top_k=top_k,
                    )
                    keep[batch_idx, head_idx] &= head_mask

        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                keep &= attention_mask[:, :, :q_len, :q_len].to(torch.bool)
                attn_weights = attn_weights.masked_fill(~keep, torch.finfo(attn_weights.dtype).min)
            else:
                attn_weights = attn_weights + attention_mask[:, :, :q_len, :q_len]
                attn_weights = attn_weights.masked_fill(~keep, torch.finfo(attn_weights.dtype).min)
        else:
            attn_weights = attn_weights.masked_fill(~keep, torch.finfo(attn_weights.dtype).min)

        attn_weights = torch.softmax(attn_weights.float(), dim=-1).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_for_scores)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, num_heads * head_dim)
        attn_output = self.o_proj(attn_output)
        return attn_output, (attn_weights if output_attentions else None), None

    return MethodType(forward, attn)


@contextmanager
def patch_qwen_stream_attention(
    model,
    *,
    b_q: int,
    b_k: int,
    top_k: int,
    dense_prefix_layers: int = 3,
) -> Iterator[None]:
    originals = []
    for layer_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        originals.append((attn, attn.forward))
        attn.forward = make_sparse_attention_forward(
            attn,
            layer_idx,
            b_q=b_q,
            b_k=b_k,
            top_k=top_k,
            dense_prefix_layers=dense_prefix_layers,
        )
    try:
        yield
    finally:
        for attn, original in originals:
            attn.forward = original
