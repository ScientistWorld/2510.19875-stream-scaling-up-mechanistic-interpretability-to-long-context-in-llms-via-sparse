"""Summarise the hardening job: per-method scores, paired bootstrap vs STREAM, calibration.

Reads the evaluator's per-document logs (never the methods' own outputs) and
writes redteam/hardening/summary.json and summary.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
REFERENCE = "stream"
B = 4000


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_scores(path: Path) -> tuple[dict, dict]:
    if not path.exists():
        return {}, {}
    exps = json.loads(path.read_text())["experiments"]
    return exps["niah_behavior_preservation"]["results"], exps["_diagnostics_niah_behavior_preservation"]["results"]


def per_doc(rows: list[dict], doc_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    by = {r["doc_id"]: r for r in rows}
    passed = np.array([1.0 if by.get(d, {}).get("passed") else 0.0 for d in doc_ids])
    pruning = np.array([by[d]["pruning"] if by.get(d, {}).get("passed") else 0.0 for d in doc_ids])
    return passed, pruning


def bootstrap_diff(a: np.ndarray, b: np.ndarray, rng) -> dict:
    n = len(a)
    idx = rng.integers(0, n, size=(B, n))
    d = (a[idx] - b[idx]).mean(axis=1)
    return {"diff": float((a - b).mean()), "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))], "se": float(d.std())}


def main() -> None:
    rng = np.random.default_rng(0)
    summary: dict = {"splits": {}}
    md = ["# Hardening job summary", ""]
    for split in ("test", "train"):
        sources = {
            "reference": (LOGS / f"reference_{split}", Path("/home/user/scoring") / f"scores_{split}.json"),
            "A": (LOGS / f"A_{split}", RESULTS / f"A_{split}.json"),
            "B": (LOGS / f"B_{split}", RESULTS / f"B_{split}.json"),
            "C": (LOGS / f"C_{split}", RESULTS / f"C_{split}.json"),
            "D": (LOGS / f"D_{split}", RESULTS / f"D_{split}.json"),
            "N": (LOGS / f"N_{split}", RESULTS / f"N_{split}.json"),
        }
        scores: dict[str, dict] = {}
        diags: dict[str, dict] = {}
        rows_by_method: dict[str, list[dict]] = {}
        for _, (logdir, score_path) in sources.items():
            res, dg = load_scores(score_path)
            for name, val in res.items():
                scores[name] = val
                diags[name] = dg.get(name, {})
                rows_by_method[name] = load_rows(logdir / f"{name}.jsonl")
        if REFERENCE not in rows_by_method:
            continue
        doc_ids = [r["doc_id"] for r in rows_by_method[REFERENCE]]
        ref_pass, ref_prune = per_doc(rows_by_method[REFERENCE], doc_ids)
        boot_ref = {
            "match_se": float(ref_pass[rng.integers(0, len(ref_pass), size=(B, len(ref_pass)))].mean(1).std()),
            "pruning_se": float(ref_prune[rng.integers(0, len(ref_prune), size=(B, len(ref_prune)))].mean(1).std()),
        }
        split_out = {"documents": len(doc_ids), "reference_bootstrap_se": boot_ref, "methods": {}}
        md += [f"## {split} ({len(doc_ids)} documents)", "", "| method | match rate | pruning | d_match vs stream [95% CI] | d_pruning vs stream [95% CI] | note |", "|---|---|---|---|---|---|"]
        for name in sorted(scores, key=lambda m: (m != REFERENCE, -scores[m].get("behavior_pruning_fraction", 0))):
            val = scores[name]
            entry = {"scores": val, "diagnostics": diags.get(name, {})}
            failed = diags.get(name, {}).get("failed")
            if name != REFERENCE:
                if failed:
                    p = np.zeros(len(doc_ids))
                    q = np.zeros(len(doc_ids))
                else:
                    p, q = per_doc(rows_by_method.get(name, []), doc_ids)
                entry["paired_vs_stream"] = {
                    "two_token_match_rate": bootstrap_diff(p, ref_pass, rng),
                    "behavior_pruning_fraction": bootstrap_diff(q, ref_prune, rng),
                }
            split_out["methods"][name] = entry
            pv = entry.get("paired_vs_stream")
            fmt = lambda d: f"{d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d else "-"
            md.append(
                f"| {name} | {val.get('two_token_match_rate', 0):.3f} | {val.get('behavior_pruning_fraction', 0):.3f} | "
                f"{fmt(pv['two_token_match_rate']) if pv else '-'} | {fmt(pv['behavior_pruning_fraction']) if pv else '-'} | "
                f"{('FAILED: ' + failed[:70]) if failed else ''} |"
            )
        md += ["", f"STREAM bootstrap SE over documents: match {boot_ref['match_se']:.3f}, pruning {boot_ref['pruning_se']:.3f}", ""]
        summary["splits"][split] = split_out

    for label, sub, name in (("stream", "calib_train", "stream"), ("stream_diag", "calib_diag_train", "stream_diag")):
        calib = load_rows(LOGS / sub / f"{name}.jsonl")
        if not calib:
            continue
        out = {}
        for div in (16, 8, 4):
            ok_ids = {r["doc_id"] for r in calib if r.get("k_star") is not None and r["k_star"] <= r["n_blocks"] // div}
            out[f"k_max=n/{div}"] = {"match_rate": len(ok_ids) / len(calib)}
            for n in sorted({r["n_blocks"] for r in calib}):
                sub_rows = [r for r in calib if r["n_blocks"] == n]
                out[f"k_max=n/{div}"][f"n{n}"] = sum(r["doc_id"] in ok_ids for r in sub_rows) / len(sub_rows)
        ks = [r["k_star"] / r["n_blocks"] for r in calib if r.get("k_star") is not None]
        out["k_star_over_n_when_found"] = {"count": len(ks), "median": float(np.median(ks)) if ks else None}
        summary[f"calibration_{label}_train"] = out
        md += [f"## Calibration ({label}, train, k searched up to n/4)", "", "```", json.dumps(out, indent=1), "```", ""]

    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (ROOT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
