#!/usr/bin/env python
"""Print a compact summary of evaluated MemoryAgentBench runs.

    python scripts/summarize_mab.py outputs/<run>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", help="run folder, e.g. outputs/<benchmark>__<variant>__<timestamp>")
    parser.add_argument("--datasets", default=None)
    args = parser.parse_args()
    root = Path(args.root)
    if args.datasets is None and (root / "datasets").is_dir():
        args.datasets = root / "datasets"
    configs = sorted((root / "raw" / "memoryagentbench").rglob("config.json"))
    print("== RUNS ==")
    print("session | strategy | seed | status | substring success | strict exact | scored | retrieval recall | total s")
    for config_path in configs:
        run_dir = config_path.parent
        config = load(config_path, {})
        status = load(run_dir / "status.json", {})
        metrics = load(run_dir / "metrics.json", {}) or {}
        fmt = lambda value: "-" if value is None else f"{value:.3f}"
        print(f"{run_dir.parent.parent.name} | {run_dir.parent.name} | {run_dir.name} | {status.get('status')} | "
              f"{fmt(metrics.get('task_success_rate'))} | {fmt(metrics.get('answer_accuracy'))} | "
              f"{metrics.get('num_scored_turns', 0)} | {fmt(metrics.get('retrieval_recall_mean'))} | "
              f"{fmt((metrics.get('total_ms') or 0) / 1000)}")
        if status.get("status") == "FAILED":
            print(f"  FAILED at {status.get('failed_at')}: {status.get('error_type')}: {status.get('error')}")

    analysis = load(root / "analysis_mab.json", {}) or {}
    summary = analysis.get("summary", {})
    if summary:
        print("\n== ANALYSIS ==")
        print(f"scoring={summary.get('scoring_versions')} evidence_coverage=unavailable (no gold evidence annotations)")
        for strategy, values in summary.get("overall", {}).items():
            ci = values.get("substring_match_wilson_95", [None, None])
            print(f"{strategy}: substring success={values.get('substring_match_success')} "
                  f"95% CI={ci} strict exact={values.get('strict_exact_match')} n={values.get('questions')}")

    if args.datasets:
        print("\n== LABEL DATASETS ==")
        for name in ("read_mlp", "write_mlp", "importance_scorer"):
            metadata = load(Path(args.datasets) / name / "metadata.json")
            if metadata:
                selected = {key: value for key, value in metadata.items() if key != "feature_names"}
                print(f"{name}: {json.dumps(selected, ensure_ascii=False)[:500]}")


if __name__ == "__main__":
    main()
