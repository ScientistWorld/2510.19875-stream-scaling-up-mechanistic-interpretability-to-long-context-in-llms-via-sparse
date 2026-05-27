"""Evaluate compact attention-tracing artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize_official(records: list[dict]) -> dict:
    if not records:
        return {}

    return {
        "pruning_fraction": mean(float(r["pruning_fraction"]) for r in records),
    }


def summarize_diagnostics(records: list[dict]) -> dict:
    if not records:
        return {}

    def memory_reduction(record: dict) -> float:
        if "dense_attention_entries" in record and "retained_blocks" in record:
            return float(record["dense_attention_entries"]) / max(float(record["retained_blocks"]), 1.0)
        return float(record["memory_reduction_x"])

    return {
        "topk_block_recall": mean(float(r["topk_block_recall"]) for r in records),
        "attention_output_rel_error": mean(float(r["attention_output_rel_error"]) for r in records),
        "pruning_fraction": mean(float(r["pruning_fraction"]) for r in records),
        "memory_reduction_x": mean(memory_reduction(r) for r in records),
    }


def summarize_behavior(records: list[dict]) -> dict:
    if not records:
        return {}
    matched = [1.0 if r.get("two_token_match") else 0.0 for r in records]
    return {
        "two_token_match_rate": mean(matched),
        "behavior_pruning_fraction": mean(float(r["behavior_pruning_fraction"]) for r in records),
    }


def group_by_method(records: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for rec in records:
        method = str(rec.get("method", "")).strip()
        if method:
            groups.setdefault(method, []).append(rec)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream-records", default="/home/user/outputs/stream/stream_records.jsonl")
    parser.add_argument("--behavior-records", default="/home/user/outputs/stream/behavior_records.jsonl")
    parser.add_argument("--baseline-records", default="/home/user/outputs/baseline/baseline_records.jsonl")
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    parser.add_argument(
        "--methods",
        default="stream",
        help="Comma-separated methods to include in scoring/scores.json. Defaults to the paper method only.",
    )
    args = parser.parse_args()

    allowed_methods = {name.strip() for name in args.methods.split(",") if name.strip()}
    groups: dict[str, list[dict]] = {}
    for rec in read_jsonl(Path(args.stream_records)) + read_jsonl(Path(args.baseline_records)):
        if rec["method"] not in allowed_methods:
            continue
        groups.setdefault(rec["method"], []).append(rec)

    results = {name: summarize_official(recs) for name, recs in sorted(groups.items())}
    experiments = {"niah_sparse_tracing": {"results": results}}
    diagnostics = {name: summarize_diagnostics(recs) for name, recs in sorted(groups.items())}
    if diagnostics:
        experiments["_diagnostics_niah_sparse_tracing"] = {"results": diagnostics}
    behavior = [r for r in read_jsonl(Path(args.behavior_records)) if r["method"] in allowed_methods]
    behavior_results = {
        method: summarize_behavior(recs)
        for method, recs in sorted(group_by_method(behavior).items())
        if recs
    }
    if behavior_results:
        experiments["niah_behavior_preservation"] = {"results": behavior_results}
    scores = {"experiments": experiments}
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
