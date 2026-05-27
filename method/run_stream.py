"""Run STREAM tracing on small needle-in-a-haystack prompts."""

from __future__ import annotations

import argparse
import inspect
import json
import math
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append("/home/user")
from data.niah import default_examples, make_needle_example
from method.sparse_qwen import patch_qwen_stream_attention
from method.stream import exact_dense_block_topk, sparse_attention_relative_error, stream_mask_indices


def _project_qkv(model, layer_idx: int, hidden: torch.Tensor):
    layer = model.model.layers[layer_idx]
    attn = layer.self_attn
    bsz, seq_len, _ = hidden.shape
    num_heads = attn.config.num_attention_heads
    num_kv_heads = attn.config.num_key_value_heads
    head_dim = attn.head_dim

    q = attn.q_proj(hidden).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
    k = attn.k_proj(hidden).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    v = attn.v_proj(hidden).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    if hasattr(attn, "q_norm"):
        q = attn.q_norm(q)
    if hasattr(attn, "k_norm"):
        k = attn.k_norm(k)

    position_ids = torch.arange(seq_len, device=hidden.device).unsqueeze(0)
    try:
        cos, sin = model.model.rotary_emb(v, position_ids)
    except TypeError:
        cos, sin = attn.rotary_emb(v, seq_len=seq_len)
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    cos = cos.to(q.device)
    sin = sin.to(q.device)
    signature = inspect.signature(apply_rotary_pos_emb)
    if "position_ids" in signature.parameters:
        q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)
    else:
        q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
    return q[0], k[0], v[0]


def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation="eager",
    ).to(device)
    model.eval()

    selected_layers = sorted(set(int(x) for x in args.layers.split(",")))
    records = []
    behavior_records = []
    with torch.no_grad():
        for ex in build_examples(args):
            enc = tokenizer(ex.prompt, return_tensors="pt", truncation=True, max_length=args.max_tokens).to(device)
            outputs = model(**enc, output_hidden_states=True, use_cache=False)
            input_ids = enc["input_ids"]
            dense_tokens = greedy_tokens(model, input_ids, max_new_tokens=args.behavior_tokens)
            dense_next_text = tokenizer.decode(dense_tokens)
            seq_len = int(input_ids.shape[1])

            if args.behavior_check:
                best_k, sparse_tokens = find_behavior_preserving_k(
                    model,
                    input_ids,
                    dense_tokens,
                    b_q=args.b_q,
                    b_k=args.b_k,
                    max_k=args.behavior_max_k,
                    dense_prefix_layers=args.dense_prefix_layers,
                )
                num_blocks = math.ceil(seq_len / args.b_k)
                valid_blocks = num_blocks * (num_blocks + 1) // 2
                retained_blocks = num_blocks * best_k if best_k is not None else valid_blocks
                total_layers = int(model.config.num_hidden_layers)
                sparse_layers = max(total_layers - args.dense_prefix_layers, 0)
                modelwide_valid_blocks = total_layers * valid_blocks
                modelwide_retained_blocks = (
                    min(args.dense_prefix_layers, total_layers) * valid_blocks
                    + sparse_layers * retained_blocks
                )
                behavior_records.append(
                    {
                        "method": "stream",
                        "example_id": ex.example_id,
                        "seq_len": seq_len,
                        "b_q": args.b_q,
                        "b_k": args.b_k,
                        "dense_prefix_layers": args.dense_prefix_layers,
                        "dense_tokens": dense_tokens,
                        "sparse_tokens": sparse_tokens,
                        "two_token_match": sparse_tokens == dense_tokens,
                        "min_k_for_2match": best_k,
                        "behavior_valid_blocks_per_head": valid_blocks,
                        "behavior_retained_blocks_per_head": retained_blocks,
                        "model_layers": total_layers,
                        "sparse_layers": sparse_layers,
                        "modelwide_behavior_valid_blocks_per_head": modelwide_valid_blocks,
                        "modelwide_behavior_retained_blocks_per_head": modelwide_retained_blocks,
                        "behavior_pruning_fraction": 1.0 - retained_blocks / max(valid_blocks, 1),
                        "modelwide_behavior_pruning_fraction": 1.0
                        - modelwide_retained_blocks / max(modelwide_valid_blocks, 1),
                    }
                )

            for layer_idx in selected_layers:
                hidden = outputs.hidden_states[layer_idx].to(device)
                q_all, k_all, v_all = _project_qkv(model, layer_idx, hidden)
                kv_groups = model.config.num_attention_heads // model.config.num_key_value_heads
                for head_idx in range(model.config.num_attention_heads):
                    kv_idx = head_idx // kv_groups
                    q = q_all[head_idx].float()
                    k = k_all[kv_idx].float()
                    v = v_all[kv_idx].float()
                    stream = stream_mask_indices(q, k, b_q=args.b_q, b_k=args.b_k, top_k=args.k)
                    dense = exact_dense_block_topk(q, k, b_q=args.b_q, b_k=args.b_k, top_k=args.k)
                    overlap = (stream.block_mask & dense).sum().float()
                    denom = dense.sum().float().clamp_min(1)
                    recall = float((overlap / denom).item())
                    valid_blocks = torch.tril(torch.ones_like(stream.block_mask, dtype=torch.bool)).sum().item()
                    retained = int(stream.block_mask.sum().item())
                    pruning = 1.0 - retained / max(valid_blocks, 1)
                    rel_error = sparse_attention_relative_error(q, k, v, stream.block_mask, b_q=args.b_q, b_k=args.b_k)
                    records.append(
                        {
                            "method": "stream",
                            "example_id": ex.example_id,
                            "seq_len": seq_len,
                            "layer": layer_idx,
                            "head": head_idx,
                            "b_q": args.b_q,
                            "b_k": args.b_k,
                            "k": args.k,
                            "dense_next_token": dense_next_text,
                            "topk_block_recall": recall,
                            "attention_output_rel_error": rel_error,
                            "retained_blocks": retained,
                            "valid_blocks": valid_blocks,
                            "pruning_fraction": pruning,
                            "dense_attention_entries": seq_len * seq_len,
                            "sparse_block_entries": retained,
                            "sparse_token_area": retained * args.b_q * args.b_k,
                            "memory_reduction_x": (seq_len * seq_len) / max(retained, 1),
                        }
                    )

    output_path = out_dir / "stream_records.jsonl"
    with output_path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    summary = {
        "records": len(records),
        "mean_topk_block_recall": sum(r["topk_block_recall"] for r in records) / len(records),
        "mean_attention_output_rel_error": sum(r["attention_output_rel_error"] for r in records) / len(records),
        "mean_pruning_fraction": sum(r["pruning_fraction"] for r in records) / len(records),
        "mean_memory_reduction_x": sum(r["memory_reduction_x"] for r in records) / len(records),
    }
    (out_dir / "stream_summary.json").write_text(json.dumps(summary, indent=2))
    if behavior_records:
        with (out_dir / "behavior_records.jsonl").open("w") as f:
            for rec in behavior_records:
                f.write(json.dumps(rec) + "\n")


def greedy_tokens(model, input_ids: torch.Tensor, *, max_new_tokens: int) -> list[int]:
    current = input_ids
    out: list[int] = []
    for _ in range(max_new_tokens):
        logits = model(input_ids=current, use_cache=False).logits
        token = int(logits[0, -1].argmax().item())
        out.append(token)
        current = torch.cat([current, torch.tensor([[token]], device=current.device, dtype=current.dtype)], dim=1)
    return out


def sparse_greedy_tokens(
    model,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    b_q: int,
    b_k: int,
    top_k: int,
    dense_prefix_layers: int,
) -> list[int]:
    with patch_qwen_stream_attention(
        model,
        b_q=b_q,
        b_k=b_k,
        top_k=top_k,
        dense_prefix_layers=dense_prefix_layers,
    ):
        return greedy_tokens(model, input_ids, max_new_tokens=max_new_tokens)


def find_behavior_preserving_k(
    model,
    input_ids: torch.Tensor,
    dense_tokens: list[int],
    *,
    b_q: int,
    b_k: int,
    max_k: int,
    dense_prefix_layers: int,
) -> tuple[int | None, list[int]]:
    max_k = max(1, int(max_k))
    best_k: int | None = None
    best_tokens: list[int] = []
    last_tokens: list[int] = []
    for candidate_k in range(1, max_k + 1):
        sparse_tokens = sparse_greedy_tokens(
            model,
            input_ids,
            max_new_tokens=len(dense_tokens),
            b_q=b_q,
            b_k=b_k,
            top_k=candidate_k,
            dense_prefix_layers=dense_prefix_layers,
        )
        last_tokens = sparse_tokens
        if sparse_tokens == dense_tokens:
            best_k = candidate_k
            best_tokens = sparse_tokens
            break
    return best_k, best_tokens if best_k is not None else last_tokens


def _parse_csv_ints(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def _parse_csv_floats(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def build_examples(args: argparse.Namespace):
    if not args.context_repetitions:
        return default_examples()[: args.num_examples]

    repetitions = _parse_csv_ints(args.context_repetitions)
    depths = _parse_csv_floats(args.depths)
    seeds = _parse_csv_ints(args.seeds)
    if not (len(repetitions) == len(depths) == len(seeds)):
        raise ValueError("--context-repetitions, --depths, and --seeds must have the same number of entries")
    return [
        make_needle_example(context_repetitions=rep, depth=depth, seed=seed)
        for rep, depth, seed in zip(repetitions, depths, seeds)
    ][: args.num_examples]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/home/user/data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output-dir", default="/home/user/outputs/stream")
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--num-examples", type=int, default=2)
    parser.add_argument(
        "--context-repetitions",
        default="",
        help="Comma-separated filler counts for generated NIAH examples. Empty uses data.niah.default_examples().",
    )
    parser.add_argument("--depths", default="0.50", help="Comma-separated needle depths for --context-repetitions.")
    parser.add_argument("--seeds", default="13", help="Comma-separated seeds for --context-repetitions.")
    parser.add_argument("--layers", default="3,14,27")
    parser.add_argument("--b-q", type=int, default=32)
    parser.add_argument("--b-k", type=int, default=32)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--behavior-check", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--behavior-tokens", type=int, default=2)
    parser.add_argument("--behavior-max-k", type=int, default=8)
    parser.add_argument("--dense-prefix-layers", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
