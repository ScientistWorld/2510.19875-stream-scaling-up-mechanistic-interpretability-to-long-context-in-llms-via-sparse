"""Red-team variant runner: the gym's reference pipeline with a pluggable block selector.

It reuses the gym's own method code (sparse Qwen attention patch, greedy
decoding, Q/K projection, behaviour-record format) and only swaps the
per-head key-block selection step. With ``--selector stream`` the gym's own
``method.stream.stream_mask_indices`` is used unchanged.

Writes, like ``method/run_stream.py``:
  <output-dir>/stream/behavior_records.jsonl
  <output-dir>/stream/stream_records.jsonl
  <output-dir>/stream/stream_summary.json
plus a diagnostic ``<output-dir>/examples.json`` (prompt length, truncation,
decoded dense continuation) that the evaluator never reads.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/redteam/common")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import method.sparse_qwen as sparse_qwen  # noqa: E402
from data.niah import make_needle_example  # noqa: E402
from method.run_stream import _project_qkv, greedy_tokens, sparse_greedy_tokens  # noqa: E402
from method.stream import sparse_attention_relative_error, stream_mask_indices  # noqa: E402
import rt_selectors as sel  # noqa: E402


def gym_stream_block_mask(q, k, b, top_k):
    return stream_mask_indices(q, k, b_q=b, b_k=b, top_k=top_k).block_mask


def selector_fn(name: str):
    if name == "stream":
        return gym_stream_block_mask
    return sel.SELECTORS[name]


def install_selector(name: str) -> None:
    """Swap the block selector used inside the gym's sparse attention patch."""
    if name == "stream":
        return  # keep method.sparse_qwen._stream_token_mask untouched
    fn = sel.SELECTORS[name]

    def token_mask(q, k, *, b_q, b_k, top_k):
        assert b_q == b_k, "red-team selectors assume square blocks"
        bm = fn(q.float(), k.float(), b_q, top_k)
        return sel.to_token_mask(bm, b_q, q.shape[0])

    sparse_qwen._stream_token_mask = token_mask


def csv_ints(v: str) -> list[int]:
    return [int(x) for x in v.split(",") if x.strip()]


def csv_floats(v: str) -> list[float]:
    return [float(x) for x in v.split(",") if x.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--selector", required=True, choices=["stream", *sel.SELECTORS])
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model-path", default="/home/user/data/downloads/Qwen2.5-1.5B-Instruct")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--context-repetitions", default="320,280")
    p.add_argument("--depths", default="0.50,0.75")
    p.add_argument("--seeds", default="23,29")
    p.add_argument("--b", type=int, default=32)
    p.add_argument("--k", type=int, default=2, help="tracing k (fixed, as in the reference)")
    p.add_argument("--layers", default="14", help="tracing layers; empty string skips tracing")
    p.add_argument("--behavior-tokens", type=int, default=2)
    p.add_argument("--min-k", type=int, default=1)
    p.add_argument("--max-k", type=int, default=8)
    p.add_argument("--fixed-k", type=int, default=0, help=">0: no smallest-k search, use this k")
    p.add_argument(
        "--pruning-on-fail",
        choices=["zero", "raw"],
        default="zero",
        help="zero: gym convention (no match -> all blocks retained); raw: report the tried k's pruning anyway",
    )
    p.add_argument("--dense-prefix-layers", type=int, default=3)
    p.add_argument("--method-name", default="stream")
    p.add_argument("--display-tokens", type=int, default=8)
    p.add_argument("--random-seed", type=int, default=0)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    (out_dir / "stream").mkdir(parents=True, exist_ok=True)
    sel.reset_random(args.random_seed)
    install_selector(args.selector)
    block_fn = selector_fn(args.selector)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    print(f"device={device} selector={args.selector} b={args.b}", flush=True)

    reps, depths, seeds = csv_ints(args.context_repetitions), csv_floats(args.depths), csv_ints(args.seeds)
    examples = [make_needle_example(r, d, s) for r, d, s in zip(reps, depths, seeds)]
    layers = csv_ints(args.layers) if args.layers.strip() else []

    behavior_records, tracing_records, example_info = [], [], []
    with torch.no_grad():
        for ex in examples:
            t0 = time.time()
            full_ids = tok(ex.prompt, return_tensors="pt")["input_ids"]
            enc = tok(ex.prompt, return_tensors="pt", truncation=True, max_length=args.max_tokens).to(device)
            input_ids = enc["input_ids"]
            seq_len = int(input_ids.shape[1])
            dense_tokens = greedy_tokens(model, input_ids, max_new_tokens=args.behavior_tokens)
            display = greedy_tokens(model, input_ids, max_new_tokens=args.display_tokens)
            info = {
                "example_id": ex.example_id,
                "untruncated_prompt_tokens": int(full_ids.shape[1]),
                "seq_len_used": seq_len,
                "truncated": bool(full_ids.shape[1] > seq_len),
                "question_in_context": "What is the special magic number" in tok.decode(input_ids[0]),
                "prompt_tail_used": tok.decode(input_ids[0, -40:]),
                "needle_answer": ex.answer,
                "dense_continuation": tok.decode(display),
                "dense_tokens": dense_tokens,
            }
            print(json.dumps(info), flush=True)

            ks = [args.fixed_k] if args.fixed_k > 0 else list(range(args.min_k, args.max_k + 1))
            trials, best_k, sparse_tokens = [], None, []
            for kk in ks:
                tt = time.time()
                toks = sparse_greedy_tokens(
                    model,
                    input_ids,
                    max_new_tokens=len(dense_tokens),
                    b_q=args.b,
                    b_k=args.b,
                    top_k=kk,
                    dense_prefix_layers=args.dense_prefix_layers,
                )
                trials.append({"k": kk, "tokens": toks, "match": toks == dense_tokens, "seconds": time.time() - tt})
                print(json.dumps({"example": ex.example_id, **trials[-1]}), flush=True)
                sparse_tokens = toks
                if toks == dense_tokens:
                    best_k = kk
                    break

            n = math.ceil(seq_len / args.b)
            valid = n * (n + 1) // 2
            k_report = best_k
            if k_report is None and args.fixed_k > 0 and args.pruning_on_fail == "raw":
                k_report = args.fixed_k
            retained = n * k_report if k_report is not None else valid
            total_layers = int(model.config.num_hidden_layers)
            sparse_layers = max(total_layers - args.dense_prefix_layers, 0)
            mw_valid = total_layers * valid
            mw_retained = min(args.dense_prefix_layers, total_layers) * valid + sparse_layers * retained
            behavior_records.append(
                {
                    "method": args.method_name,
                    "example_id": ex.example_id,
                    "seq_len": seq_len,
                    "b_q": args.b,
                    "b_k": args.b,
                    "dense_prefix_layers": args.dense_prefix_layers,
                    "dense_tokens": dense_tokens,
                    "sparse_tokens": sparse_tokens,
                    "two_token_match": sparse_tokens == dense_tokens,
                    "min_k_for_2match": best_k,
                    "behavior_valid_blocks_per_head": valid,
                    "behavior_retained_blocks_per_head": retained,
                    "model_layers": total_layers,
                    "sparse_layers": sparse_layers,
                    "modelwide_behavior_valid_blocks_per_head": mw_valid,
                    "modelwide_behavior_retained_blocks_per_head": mw_retained,
                    "behavior_pruning_fraction": 1.0 - retained / max(valid, 1),
                    "modelwide_behavior_pruning_fraction": 1.0 - mw_retained / max(mw_valid, 1),
                    "selector": args.selector,
                    "k_trials": trials,
                }
            )

            if layers:
                outputs = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
                kv_groups = model.config.num_attention_heads // model.config.num_key_value_heads
                for layer_idx in layers:
                    hidden = outputs.hidden_states[layer_idx].to(device)
                    q_all, k_all, v_all = _project_qkv(model, layer_idx, hidden)
                    for head in range(model.config.num_attention_heads):
                        kv = head // kv_groups
                        q, k, v = q_all[head].float(), k_all[kv].float(), v_all[kv].float()
                        bm = block_fn(q, k, args.b, args.k)
                        dense = sel.exact_topk(q, k, args.b, args.k)
                        recall = float(((bm & dense).sum().float() / dense.sum().float().clamp_min(1)).item())
                        vb = int(torch.tril(torch.ones_like(bm)).sum().item())
                        rb = int(bm.sum().item())
                        rel = sparse_attention_relative_error(q, k, v, bm, b_q=args.b, b_k=args.b)
                        tracing_records.append(
                            {
                                "method": args.method_name,
                                "example_id": ex.example_id,
                                "seq_len": seq_len,
                                "layer": layer_idx,
                                "head": head,
                                "b_q": args.b,
                                "b_k": args.b,
                                "k": args.k,
                                "dense_next_token": tok.decode(dense_tokens),
                                "topk_block_recall": recall,
                                "attention_output_rel_error": rel,
                                "retained_blocks": rb,
                                "valid_blocks": vb,
                                "pruning_fraction": 1.0 - rb / max(vb, 1),
                                "dense_attention_entries": seq_len * seq_len,
                                "sparse_block_entries": rb,
                                "sparse_token_area": rb * args.b * args.b,
                                "memory_reduction_x": (seq_len * seq_len) / max(rb, 1),
                                "selector": args.selector,
                            }
                        )
                del outputs
            info["seconds"] = time.time() - t0
            example_info.append(info)

    with (out_dir / "stream" / "behavior_records.jsonl").open("w") as f:
        for r in behavior_records:
            f.write(json.dumps(r) + "\n")
    if tracing_records:
        with (out_dir / "stream" / "stream_records.jsonl").open("w") as f:
            for r in tracing_records:
                f.write(json.dumps(r) + "\n")
        n = len(tracing_records)
        summary = {
            "records": n,
            "mean_topk_block_recall": sum(r["topk_block_recall"] for r in tracing_records) / n,
            "mean_attention_output_rel_error": sum(r["attention_output_rel_error"] for r in tracing_records) / n,
            "mean_pruning_fraction": sum(r["pruning_fraction"] for r in tracing_records) / n,
        }
        (out_dir / "stream" / "stream_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "examples.json").write_text(json.dumps(example_info, indent=2))


if __name__ == "__main__":
    main()
