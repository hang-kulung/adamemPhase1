#!/usr/bin/env python
"""Analyze saved MemoryAgentBench FactConsolidation runs without model calls.

    python scripts/analyze_mab.py outputs/<run>

Writes analysis_mab.json, analysis_mab.txt, and analysis_mab_questions.csv
under the experiment root. Gold evidence positions are not supplied by this
benchmark subset, so evidence coverage and stale-answer analyses are omitted.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any


def load(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def mean(values: list[Any]) -> float | None:
    numbers = [float(value) for value in values if value is not None]
    return sum(numbers) / len(numbers) if numbers else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, center - radius), min(1.0, center + radius)


def sign_test_p(only_a: int, only_b: int) -> float:
    """Two-sided exact binomial test for paired binary outcomes."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def collect(root: Path) -> list[dict[str, Any]]:
    rows = []
    for config_path in sorted((root / "raw" / "memoryagentbench").rglob("config.json")):
        run_dir = config_path.parent
        if load(run_dir / "status.json", {}).get("status") != "EVALUATED":
            continue
        config = load(config_path, {})
        session_id, strategy, seed = run_dir.parent.parent.name, run_dir.parent.name, run_dir.name
        session_meta = config.get("session_metadata", {})
        evaluations = load(run_dir / "evaluation.json", {}).get("turn_evals", [])
        conversations = {turn["turn_id"]: turn for turn in load(run_dir / "conversation.json", [])}
        run_metrics = load(run_dir / "metrics.json", {}) or {}
        for evaluation in evaluations:
            if evaluation.get("metric") != "mab_match":
                continue
            details = evaluation.get("details") or {}
            turn = conversations.get(evaluation["turn_id"], {})
            metadata = turn.get("turn_metadata") or {}
            gold = details.get("gold_used")
            if gold is None:
                gold = metadata.get("answers", turn.get("expected_answer"))
            answer = details.get("extracted_answer", turn.get("response", ""))
            rows.append({
                "benchmark": "memoryagentbench",
                "session": session_id,
                "seed": seed,
                "qid": evaluation.get("turn_id"),
                "task_id": evaluation.get("task_id", turn.get("task_id")),
                "strategy": strategy,
                "subset": metadata.get("subset", session_meta.get("subset")),
                "context_len": metadata.get("context_len", session_meta.get("context_len")),
                "source": metadata.get("source", session_meta.get("source")),
                "source_row_index": metadata.get("source_row_index", session_meta.get("source_row_index")),
                "context_group_id": metadata.get("context_group_id", session_meta.get("conv_id")),
                "question": turn.get("observation"),
                "gold_aliases": gold,
                "answer": answer,
                "success": bool(details.get("substring_exact_match", evaluation.get("task_success"))),
                "exact_match": bool(details.get("exact_match", False)),
                "abstained": bool(details.get("abstained", False)),
                "answer_tokens": details.get("answer_tokens"),
                "matched_alias": details.get("matched_alias"),
                "scoring_version": details.get("scoring_version", run_metrics.get("scoring_version")),
                "evidence_annotation_available": False,
                "evidence_coverage": None,
                "latency_ms": run_metrics.get("total_ms"),
            })
    return rows


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successes = sum(row["success"] for row in rows)
    return {
        "questions": len(rows),
        "substring_match_success": successes / len(rows) if rows else None,
        "substring_match_wilson_95": wilson(successes, len(rows)),
        "strict_exact_match": mean([row["exact_match"] for row in rows]),
        "abstain_rate": mean([row["abstained"] for row in rows]),
        "mean_answer_tokens": mean([row["answer_tokens"] for row in rows]),
        "mean_run_latency_ms": mean(list({(r["session"], r["seed"]): r["latency_ms"] for r in rows}.values())),
        "evidence_coverage": None,
        "evidence_annotation_available": False,
    }


def analyze(rows: list[dict[str, Any]]) -> dict[str, Any]:
    strategies = sorted({row["strategy"] for row in rows})
    groups = {}
    for key, group in (
        ("by_subset", "subset"),
        ("by_context_len", "context_len"),
    ):
        groups[key] = {}
        for strategy in strategies:
            values = sorted({row[group] for row in rows if row["strategy"] == strategy}, key=str)
            groups[key][strategy] = {
                str(value): metrics([r for r in rows if r["strategy"] == strategy and r[group] == value])
                for value in values
            }
    overall = {strategy: metrics([r for r in rows if r["strategy"] == strategy]) for strategy in strategies}

    key = lambda row: (row["session"], row["seed"], row["qid"])
    comparisons = {}
    for i, a in enumerate(strategies):
        for b in strategies[i + 1:]:
            a_rows = {key(r): r for r in rows if r["strategy"] == a}
            b_rows = {key(r): r for r in rows if r["strategy"] == b}
            common = sorted(set(a_rows) & set(b_rows))
            both = sum(a_rows[k]["success"] and b_rows[k]["success"] for k in common)
            only_a = sum(a_rows[k]["success"] and not b_rows[k]["success"] for k in common)
            only_b = sum(b_rows[k]["success"] and not a_rows[k]["success"] for k in common)
            comparisons[f"{a}__{b}"] = {
                "paired_questions": len(common), "both_correct": both,
                "only_a_correct": only_a, "only_b_correct": only_b,
                "neither_correct": len(common) - both - only_a - only_b,
                "sign_test_p": sign_test_p(only_a, only_b),
            }
    sessions = sorted({row["session"] for row in rows})
    versions = sorted({row["scoring_version"] for row in rows if row["scoring_version"]})
    return {
        "benchmark": "memoryagentbench",
        "task": "Conflict_Resolution / FactConsolidation",
        "sessions": len(sessions),
        "session_ids": sessions,
        "strategies": strategies,
        "scoring_versions": versions,
        "overall": overall,
        **groups,
        "paired_comparisons": comparisons,
        "limitations": [
            "This analysis uses the upstream-compatible substring exact-match metric; strict exact match is diagnostic.",
            "The dataset supplies no gold evidence positions, so retrieval evidence coverage and evidence-conditioned reader skill are unavailable.",
            "No structured old-answer labels are supplied, so stale-answer accuracy is unavailable.",
            "Question-level confidence intervals and paired tests do not account for dependence within a context.",
        ],
    }


def write_analysis(root: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "analysis_mab.json").write_text(
        json.dumps({"summary": summary, "questions": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    with (root / "analysis_mab_questions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})

    def fmt(value: Any) -> str:
        return "-" if value is None else f"{value:.3f}"

    lines = [
        "MemoryAgentBench FactConsolidation analysis",
        f"sessions={summary['sessions']} questions={len(rows)} strategies={', '.join(summary['strategies'])}",
        f"scoring versions={', '.join(summary['scoring_versions']) or 'unknown'}",
        "",
        "strategy | n | substring success [Wilson 95% CI] | strict exact | abstain | answer tokens | run latency ms",
    ]
    for strategy in summary["strategies"]:
        m = summary["overall"][strategy]
        lo, hi = m["substring_match_wilson_95"]
        lines.append(f"{strategy} | {m['questions']} | {fmt(m['substring_match_success'])} [{lo:.3f}, {hi:.3f}] | "
                     f"{fmt(m['strict_exact_match'])} | {fmt(m['abstain_rate'])} | "
                     f"{fmt(m['mean_answer_tokens'])} | {fmt(m['mean_run_latency_ms'])}")
    lines.extend(["", "== BY SUBSET / CONTEXT LENGTH =="])
    for group_name in ("by_subset", "by_context_len"):
        lines.append(group_name)
        for strategy in summary["strategies"]:
            for label, m in summary[group_name][strategy].items():
                lines.append(f"  {strategy} {label}: success={fmt(m['substring_match_success'])} "
                             f"exact={fmt(m['strict_exact_match'])} n={m['questions']}")
    lines.extend(["", "== PAIRED STRATEGY COMPARISONS =="])
    for pair, result in summary["paired_comparisons"].items():
        lines.append(f"{pair}: n={result['paired_questions']} both={result['both_correct']} "
                     f"only_a={result['only_a_correct']} only_b={result['only_b_correct']} "
                     f"neither={result['neither_correct']} sign_test_p={result['sign_test_p']:.4g}")
    lines.extend(["", "== LIMITATIONS ==", *[f"- {item}" for item in summary["limitations"]]])
    text = "\n".join(lines) + "\n"
    (root / "analysis_mab.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"[analyze_mab] saved {root / 'analysis_mab.json'}, analysis_mab.txt, analysis_mab_questions.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", help="run folder, e.g. outputs/<benchmark>__<variant>__<timestamp>")
    args = parser.parse_args()
    root = Path(args.root)
    rows = collect(root)
    if not rows:
        sys.exit("no evaluated MemoryAgentBench runs found")
    write_analysis(root, rows, analyze(rows))


if __name__ == "__main__":
    main()
