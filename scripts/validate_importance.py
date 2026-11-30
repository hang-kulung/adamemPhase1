#!/usr/bin/env python
"""Read-only importance validation and distribution report."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).resolve().parent.parent


def load_json(path: Path, default=None):
    if not path.is_file():
        return default
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def quantile(values: list[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def distribution(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "min": None, "q25": None, "median": None,
                "q75": None, "max": None, "mean": None}
    return {
        "count": len(values),
        "min": min(values),
        "q25": quantile(values, 0.25),
        "median": quantile(values, 0.50),
        "q75": quantile(values, 0.75),
        "max": max(values),
        "mean": sum(values) / len(values),
    }


def roc_auc(labels_scores: list[tuple[bool, float]]) -> Optional[float]:
    positives = [score for label, score in labels_scores if label]
    negatives = [score for label, score in labels_scores if not label]
    if not positives or not negatives:
        return None
    concordant = 0.0
    comparisons = 0
    for positive in positives:
        for negative in negatives:
            comparisons += 1
            if positive > negative:
                concordant += 1.0
            elif positive == negative:
                concordant += 0.5
    return concordant / comparisons


def collect_importance_values(root: Path, benchmark: str) -> tuple[list[float], list[tuple[bool, float]]]:
    values: list[float] = []
    auc_rows: list[tuple[bool, float]] = []

    for config_path in sorted((root / "raw").rglob("config.json") if (root / "raw").is_dir() else []):
        run_dir = config_path.parent
        status = load_json(run_dir / "status.json", {}) or {}
        if status.get("status") != "EVALUATED":
            continue
        run_strategy = run_dir.parent.name
        if run_strategy != "episodic":
            continue

        writes = load_json(run_dir / "writes.json", []) or []
        write_importance = {}
        for write in writes:
            details = write.get("strategy_specific") or {}
            value = details.get("importance")
            if value is not None:
                write_importance[write["memory_id"]] = float(value)
                values.append(float(value))

        if benchmark == "locomo":
            conversation = load_json(run_dir / "conversation.json", []) or []
            ingests = [item for item in conversation if item.get("role") == "ingest"]
            ingest_position = {item["turn_id"]: index for index, item in enumerate(ingests)}
            gold_turn_ids = {
                evidence
                for item in conversation
                if item.get("role") == "query"
                for evidence in (item.get("evidence_turn_ids") or [])
            }
            for write in writes:
                if write.get("memory_id") not in write_importance:
                    continue
                source_turn = write.get("turn_id")
                if source_turn not in ingest_position:
                    continue
                auc_rows.append((source_turn in gold_turn_ids, write_importance[write["memory_id"]]))

        elif benchmark == "adamem":
            conversation = load_json(run_dir / "conversation.json", []) or []
            evidence_ids = set()
            for item in conversation:
                if item.get("role") == "query":
                    evidence_ids.update(item.get("evidence_turn_ids") or [])
            for write in writes:
                details = write.get("strategy_specific") or {}
                if write.get("memory_id") not in write_importance:
                    continue
                source_turn = write.get("turn_id")
                auc_rows.append((source_turn in evidence_ids,
                                 write_importance[write["memory_id"]]))

    return values, auc_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, action="append", required=True,
                        help="Saved run root; repeat for LoCoMo/custom AdaMem/MAB/AMA roots")
    parser.add_argument("--benchmark", choices=("locomo", "adamem", "memoryagentbench", "ama_bench"),
                        action="append", required=True,
                        help="Benchmark corresponding to each --root, in the same order")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/validate_importance_phase3")
    args = parser.parse_args()
    if len(args.root) != len(args.benchmark):
        parser.error("--root and --benchmark must have the same number of values")

    report = {"benchmarks": {}}
    for root, benchmark in zip(args.root, args.benchmark):
        resolved = root.resolve()
        values, auc_rows = collect_importance_values(resolved, benchmark)
        report["benchmarks"][benchmark] = {
            "root": str(resolved),
            "distribution": distribution(values),
            "auc_gold_evidence": roc_auc(auc_rows) if benchmark in {"locomo", "adamem"} else None,
            "gold_evidence_status": "computed" if benchmark in {"locomo", "adamem"} and auc_rows
                                   else "distribution_only_unverified",
        }

    args.output.resolve().mkdir(parents=True, exist_ok=False)
    (args.output.resolve() / "validation_importance.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    lines = ["Importance Validation", ""]
    for benchmark, result in report["benchmarks"].items():
        dist = result["distribution"]
        lines.append(f"{benchmark}: count={dist['count']} min={dist['min']} q25={dist['q25']} median={dist['median']} q75={dist['q75']} max={dist['max']} mean={dist['mean']}")
        lines.append(f"  AUC gold evidence: {result['auc_gold_evidence']}")
    (args.output.resolve() / "validation_importance.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
