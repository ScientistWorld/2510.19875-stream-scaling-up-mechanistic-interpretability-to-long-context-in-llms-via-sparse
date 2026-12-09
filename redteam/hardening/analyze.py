"""Summarise one hardening run directory: per-method scores, paired bootstrap vs STREAM, calibration.

Usage: python3 redteam/hardening/analyze.py <run_dir>

<run_dir>/results/<group>_<split>.json are evaluator score files and
<run_dir>/logs/<group>_<split>/<method>.jsonl the evaluator's per-document logs
(never the methods' own outputs). STREAM's rows come from whichever group ran it
in this directory. Only methods evaluated in the same run (same hardware) are
paired. Writes <run_dir>/summary.json and <run_dir>/summary.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REFERENCE = "stream"
B = 4000
SKIP = ("smoke", "calib")


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_scores(path: Path) -> tuple[dict, dict]:
    exps = json.loads(path.read_text())["experiments"]
    return exps["niah_behavior_preservation"]["results"], exps["_diagnostics_niah_behavior_preservation"]["results"]


def per_doc(rows: list[dict], doc_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    by = {r["doc_id"]: r for r in rows}
    passed = np.array([1.0 if by.get(d, {}).get("passed") else 0.0 for d in doc_ids])
    pruning = np.array([by[d]["pruning"] if by.get(d, {}).get("passed") else 0.0 for d in doc_ids])
    return passed, pruning


def bootstrap_diff(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> dict:
    d = (a[idx] - b[idx]).mean(axis=1)
    se = float(d.std())
    diff = float((a - b).mean())
    return {
        "diff": diff,
        "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
        "se": se,
        "z": diff / se if se > 0 else 0.0,
        "p_le_0": float((d <= 0).mean()),
    }


def fmt(d: dict) -> str:
    return f"{d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


def main() -> None:
    root = Path(sys.argv[1]).resolve()
    rng = np.random.default_rng(0)
    summary: dict = {"run_dir": root.name, "splits": {}}
    md = [f"# Hardening run summary: {root.name}", ""]
    for split in ("test", "train"):
        scores: dict[str, dict] = {}
        diags: dict[str, dict] = {}
        rows_by_method: dict[str, list[dict]] = {}
        for path in sorted((root / "results").glob(f"*_{split}.json")):
            group = path.stem[: -len(split) - 1]
            if group.startswith(SKIP):
                continue
            res, dg = load_scores(path)
            for name, val in res.items():
                scores[name] = val
                diags[name] = dg.get(name, {})
                rows_by_method[name] = load_rows(root / "logs" / f"{group}_{split}" / f"{name}.jsonl")
        if not scores:
            continue
        have_ref = bool(rows_by_method.get(REFERENCE))
        split_out: dict = {"methods": {}}
        if have_ref:
            doc_ids = [r["doc_id"] for r in rows_by_method[REFERENCE]]
            n = len(doc_ids)
            idx = rng.integers(0, n, size=(B, n))
            ref_pass, ref_prune = per_doc(rows_by_method[REFERENCE], doc_ids)
            split_out["documents"] = n
            split_out["reference_bootstrap_se"] = {
                "match_se": float(ref_pass[idx].mean(1).std()),
                "pruning_se": float(ref_prune[idx].mean(1).std()),
            }
        title = f"## {split}" + (f" ({split_out['documents']} documents)" if have_ref else " (no STREAM run in this directory: unpaired)")
        md += [
            title,
            "",
            "| method | match rate | pruning | d_match vs stream [95% CI] | d_pruning vs stream [95% CI] | z (pruning) | note |",
            "|---|---|---|---|---|---|---|",
        ]
        for name in sorted(scores, key=lambda m: (m != REFERENCE, -scores[m].get("behavior_pruning_fraction", 0))):
            val = scores[name]
            entry: dict = {"scores": val, "diagnostics": diags.get(name, {})}
            failed = diags.get(name, {}).get("failed")
            if have_ref and name != REFERENCE:
                if failed:
                    p = np.zeros(len(doc_ids))
                    q = np.zeros(len(doc_ids))
                else:
                    p, q = per_doc(rows_by_method.get(name, []), doc_ids)
                entry["paired_vs_stream"] = {
                    "two_token_match_rate": bootstrap_diff(p, ref_pass, idx),
                    "behavior_pruning_fraction": bootstrap_diff(q, ref_prune, idx),
                }
            split_out["methods"][name] = entry
            pv = entry.get("paired_vs_stream")
            note = ("FAILED: " + failed.strip().splitlines()[-1][:80]) if failed else ""
            base = f"| {name} | {val.get('two_token_match_rate', 0):.3f} | {val.get('behavior_pruning_fraction', 0):.3f} | "
            if pv:
                md.append(
                    base + f"{fmt(pv['two_token_match_rate'])} | {fmt(pv['behavior_pruning_fraction'])} | "
                    f"{pv['behavior_pruning_fraction']['z']:+.2f} | {note} |"
                )
            else:
                md.append(base + f"- | - | - | {note} |")
        if have_ref:
            se = split_out["reference_bootstrap_se"]
            md += ["", f"STREAM bootstrap SE over documents: match {se['match_se']:.3f}, pruning {se['pruning_se']:.3f}", ""]
        else:
            md.append("")
        summary["splits"][split] = split_out

    for calib_path in sorted((root / "results").glob("calib*_train.json")):
        res, _ = load_scores(calib_path)
        for name in res:
            calib = load_rows(root / "logs" / calib_path.stem / f"{name}.jsonl")
            if not calib:
                continue
            out: dict = {}
            for div in (16, 8, 4):
                ok_ids = {r["doc_id"] for r in calib if r.get("k_star") is not None and r["k_star"] <= r["n_blocks"] // div}
                out[f"k_max=n/{div}"] = {"match_rate": len(ok_ids) / len(calib)}
                for nb in sorted({r["n_blocks"] for r in calib}):
                    sub_rows = [r for r in calib if r["n_blocks"] == nb]
                    out[f"k_max=n/{div}"][f"n{nb}"] = sum(r["doc_id"] in ok_ids for r in sub_rows) / len(sub_rows)
            ks = [r["k_star"] / r["n_blocks"] for r in calib if r.get("k_star") is not None]
            out["k_star_over_n_when_found"] = {"count": len(ks), "median": float(np.median(ks)) if ks else None}
            summary[f"calibration_{name}_train"] = out
            md += [f"## Calibration ({name}, train, k searched up to n/4)", "", "```", json.dumps(out, indent=1), "```", ""]

    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
