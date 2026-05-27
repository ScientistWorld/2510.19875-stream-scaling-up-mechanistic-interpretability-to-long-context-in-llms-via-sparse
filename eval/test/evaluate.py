"""Held-out test-slice evaluator for compact attention-tracing artifacts.

This evaluator is method-agnostic: it reads JSONL artifacts produced under
outputs/ and never imports method code. The test slice is the complementary
deterministic half of available evaluation records. When a train score file is
available, the test pass restricts itself to the exact method entries present
there so train/test comparisons cover the same submitted methods.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Iterable


SLICE = "test"
MIN_BEHAVIOR_SPLIT_RECORDS = 2


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def stable_bucket(parts: Iterable[object]) -> int:
    key = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % 2


def tracing_key(record: dict) -> tuple[object, ...]:
    return (
        record.get("example_id", ""),
        record.get("layer", ""),
        record.get("head", ""),
        record.get("seq_len", ""),
        record.get("b_q", ""),
        record.get("b_k", ""),
        record.get("k", ""),
    )


def behavior_key(record: dict) -> tuple[object, ...]:
    return (
        record.get("example_id", ""),
        record.get("seq_len", ""),
        record.get("b_q", ""),
        record.get("b_k", ""),
        record.get("dense_prefix_layers", ""),
    )


def select_test(records: list[dict], key_fn) -> list[dict]:
    if len(records) <= 1:
        return records
    selected = [record for record in records if stable_bucket(key_fn(record)) == 1]
    return selected or records[len(records) // 2 :]


def parse_methods(value: str | None) -> set[str] | None:
    if value is None:
        return None
    methods = {name.strip() for name in value.split(",") if name.strip()}
    return methods or None


def train_methods(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text())
    experiments = payload.get("experiments", {})
    methods_by_experiment: dict[str, set[str]] = {}
    for experiment, body in experiments.items():
        if experiment.startswith("_"):
            continue
        results = body.get("results", {})
        if isinstance(results, dict):
            methods_by_experiment[experiment] = {
                str(name) for name, metrics in results.items() if isinstance(metrics, dict)
            }
    return methods_by_experiment


def filter_methods(records: list[dict], allowed_methods: set[str] | None) -> list[dict]:
    if allowed_methods is None:
        return records
    return [record for record in records if record.get("method") in allowed_methods]


def group_by_method(records: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for record in records:
        method = str(record.get("method", "")).strip()
        if not method:
            continue
        groups.setdefault(method, []).append(record)
    return groups


def select_test_by_method(records: list[dict], key_fn) -> dict[str, list[dict]]:
    return {
        method: select_test(method_records, key_fn)
        for method, method_records in sorted(group_by_method(records).items())
    }


def memory_reduction(record: dict) -> float:
    if "dense_attention_entries" in record and "retained_blocks" in record:
        return float(record["dense_attention_entries"]) / max(float(record["retained_blocks"]), 1.0)
    return float(record["memory_reduction_x"])


def summarize_tracing(records: list[dict]) -> dict:
    if not records:
        return {}
    return {
        "pruning_fraction": mean(float(record["pruning_fraction"]) for record in records),
    }


def summarize_diagnostics(records: list[dict]) -> dict:
    if not records:
        return {}
    pruning_fraction = mean(float(record["pruning_fraction"]) for record in records)
    topk_block_recall = mean(float(record["topk_block_recall"]) for record in records)
    attention_output_rel_error = mean(float(record["attention_output_rel_error"]) for record in records)
    return {
        "slice": SLICE,
        "record_count": len(records),
        "split_note": "method-independent stable hash of example/configuration fields",
        "topk_block_recall": topk_block_recall,
        "attention_output_rel_error": attention_output_rel_error,
        "memory_reduction_x": mean(memory_reduction(record) for record in records),
        "sparsity_weighted_topk_recall": pruning_fraction * topk_block_recall,
        "sparsity_weighted_output_fidelity": pruning_fraction / (1.0 + attention_output_rel_error),
    }


def summarize_behavior(records: list[dict]) -> dict:
    if not records:
        return {}
    matched = [1.0 if record.get("two_token_match") else 0.0 for record in records]
    return {
        "two_token_match_rate": mean(matched),
        "behavior_pruning_fraction": mean(float(record["behavior_pruning_fraction"]) for record in records),
    }


def summarize_behavior_diagnostics(records: list[dict]) -> dict:
    if not records:
        return {}
    diagnostic = {"slice": SLICE, "record_count": len(records)}
    modelwide = [record for record in records if "modelwide_behavior_pruning_fraction" in record]
    if modelwide:
        diagnostic["modelwide_behavior_pruning_fraction"] = mean(
            float(record["modelwide_behavior_pruning_fraction"]) for record in modelwide
        )
    if len(records) < MIN_BEHAVIOR_SPLIT_RECORDS:
        diagnostic["ranked_score_omitted"] = True
        diagnostic["omit_reason"] = "behavior split requires at least two records"
    return diagnostic


def requested_methods(args_methods: str | None, train_path: Path) -> dict[str, set[str]] | None:
    explicit = parse_methods(args_methods)
    if explicit is not None:
        return {
            "niah_sparse_tracing": explicit,
            "niah_behavior_preservation": explicit,
        }
    from_train = train_methods(train_path)
    if from_train:
        return from_train
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream-records", default="/home/user/outputs/stream/stream_records.jsonl")
    parser.add_argument("--behavior-records", default="/home/user/outputs/stream/behavior_records.jsonl")
    parser.add_argument("--baseline-records", default="/home/user/outputs/baseline/baseline_records.jsonl")
    parser.add_argument("--train-scores", default="/home/user/scoring/scores_train.json")
    parser.add_argument("--output", default="/home/user/scoring/scores_test.json")
    parser.add_argument(
        "--methods",
        default=None,
        help="Optional comma-separated methods to score. By default methods are read from scores_train.json, then all artifacts.",
    )
    args = parser.parse_args()

    methods_by_experiment = requested_methods(args.methods, Path(args.train_scores))
    tracing_methods = None if methods_by_experiment is None else methods_by_experiment.get("niah_sparse_tracing", set())
    behavior_methods = None if methods_by_experiment is None else methods_by_experiment.get("niah_behavior_preservation")

    tracing_records = filter_methods(
        read_jsonl(Path(args.stream_records)) + read_jsonl(Path(args.baseline_records)),
        tracing_methods,
    )
    behavior_records = filter_methods(read_jsonl(Path(args.behavior_records)), behavior_methods)

    tracing_test = select_test_by_method(tracing_records, tracing_key)
    behavior_by_method = group_by_method(behavior_records)
    behavior_test = {
        method: select_test(method_records, behavior_key)
        for method, method_records in sorted(behavior_by_method.items())
        if len(method_records) >= MIN_BEHAVIOR_SPLIT_RECORDS
    }

    tracing_results = {
        method: summarize_tracing(records)
        for method, records in tracing_test.items()
        if records and method == "stream"
    }
    behavior_results = {
        method: summarize_behavior(records)
        for method, records in behavior_test.items()
        if records
    }

    experiments: dict[str, dict] = {}
    # The sparse tracing pruning budget is matched across heads and baselines, so
    # it is useful as a paper-comparison metric in scores.json but not as a
    # train/test ranking signal. Keep it in split diagnostics only.
    if behavior_results:
        experiments["niah_behavior_preservation"] = {"results": behavior_results}

    diagnostics = {
        method: summarize_diagnostics(records)
        for method, records in tracing_test.items()
        if records
    }
    behavior_diagnostics = {
        method: summarize_behavior_diagnostics(records)
        for method, records in sorted(behavior_by_method.items())
        if records
    }
    if diagnostics or behavior_diagnostics:
        experiments["_split_diagnostics"] = {
            "results": {
                "tracing": diagnostics,
                "behavior": behavior_diagnostics,
            }
        }

    scores = {"experiments": experiments}
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
