#!/usr/bin/env python
"""Model-free analysis of saved AdaMem Phase 1 run artifacts."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_WORD = re.compile(r"[a-z0-9]+", re.I)
_ARTICLES = {"a", "an", "the"}


def _tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _ARTICLES]


def token_recall(context: str, gold: str) -> float:
    c, g = Counter(_tokens(context)), Counter(_tokens(gold))
    return sum((c & g).values()) / sum(g.values()) if g else 0.0


def _load(path: Path, default: Any):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _mean(rows: list[dict], key: str):
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _metrics(rows: list[dict]) -> dict:
    return {
        "tasks": len(rows),
        "judge_parse_failure_rate": _mean([{"rate": bool(r.get("judge_parse_error"))} for r in rows], "rate"),
        "judge_accuracy": _mean(rows, "judge_correct"),
        "deterministic_accuracy": _mean(rows, "deterministic_correct"),
        "mean_judge_score": _mean(rows, "judge_score"),
        "memory_retrieval_precision": _mean(rows, "memory_precision"),
        "memory_retrieval_recall": _mean(rows, "memory_recall"),
        "staleness_rate": _mean(rows, "staleness_rate"),
        "active_memory_retrievals": sum(r["active_retrieved_count"] for r in rows),
        "obsolete_memory_retrievals": sum(r["obsolete_retrieved_count"] for r in rows),
        "judge_parse_failures": sum(bool(r.get("judge_parse_error")) for r in rows),
    }


def collect(root: Path) -> list[dict]:
    out = []
    for config_path in sorted((root / "raw" / "adamem").rglob("config.json")):
        run_dir = config_path.parent
        if _load(run_dir / "status.json", {}).get("status") != "EVALUATED":
            continue
        config = _load(config_path, {})
        session_meta = config.get("session_metadata", {})
        strategy = config.get("strategy", run_dir.parent.name)
        seed = config.get("seed")
        conv = _load(run_dir / "conversation.json", [])
        query = next((c for c in conv if (c.get("turn_metadata") or {}).get("metric") == "adamem_hybrid"), None)
        if query is None:
            continue
        evals = _load(run_dir / "evaluation.json", {}).get("turn_evals", [])
        evaluation = next((e for e in evals if e.get("turn_id") == query["turn_id"]), None)
        if evaluation is None:
            continue

        task_meta = query.get("turn_metadata", {})
        required = set(task_meta.get("required_memory_ids", []))
        distractors = set(task_meta.get("distractor_memory_ids", []))
        nodes = {n["memory_id"]: n for n in session_meta.get("memory_nodes", [])}
        by_turn = session_meta.get("memory_ids_by_turn", {})
        retrievals = {r["turn_id"]: r for r in _load(run_dir / "retrieval.json", [])}
        retrieval = retrievals.get(query["turn_id"], {})
        items = retrieval.get("retrieved_items", [])
        is_mem1 = strategy == "mem1"
        if is_mem1:
            context = "\n".join(str(i.get("content", "")) for i in items)
            retrieved_ids = {mid for mid, node in nodes.items()
                             if token_recall(context, node.get("content", "")) >= 0.7}
            mapping = "is_state_content_proxy_0.7"
        else:
            source_ids = {sid for item in items for sid in item.get("source_turn_ids", [])}
            retrieved_ids = {mid for sid in source_ids for mid in by_turn.get(sid, []) if mid in nodes}
            mapping = "introduced_turn_source_mapping"

        hits = retrieved_ids & required
        precision = len(hits) / len(retrieved_ids) if retrieved_ids else 0.0
        recall = len(hits) / len(required) if required else None
        obsolete = {mid for mid in retrieved_ids if nodes.get(mid, {}).get("status_at_evaluation") == "obsolete"}
        active = {mid for mid in retrieved_ids if nodes.get(mid, {}).get("status_at_evaluation") != "obsolete"}
        type_counts = Counter(nodes[mid].get("memory_type", "unknown") for mid in retrieved_ids if mid in nodes)
        required_type_counts = Counter(nodes[mid].get("memory_type", "unknown")
                                       for mid in required if mid in nodes)
        status_counts = Counter(nodes[mid].get("status_at_evaluation", "unknown")
                                for mid in retrieved_ids if mid in nodes)
        details = evaluation.get("details") or {}
        judge = evaluation.get("judge") or {}
        out.append({
            "benchmark": "adamem", "source_session_id": session_meta.get("source_session_id"),
            "task_id": session_meta.get("task_id"), "run_id": config.get("experiment_id"),
            "seed": seed, "strategy": strategy,
            "agent_model": (config.get("model") or {}).get("hf_name") or (config.get("model") or {}).get("backbone"),
            "domain": session_meta.get("domain"), "scenario_template": session_meta.get("scenario_template"),
            "memory_category": task_meta.get("memory_category"), "difficulty": task_meta.get("difficulty"),
            "session_tier": session_meta.get("session_tier"), "schema_version": session_meta.get("schema_version"),
            "content_format": task_meta.get("content_format", "prose"),
            "evaluation_turn": task_meta.get("evaluation_turn"), "question": query.get("observation"),
            "expected_answer": query.get("expected_answer"), "agent_answer": details.get("extracted_answer"),
            "required_memory_ids": sorted(required), "distractor_memory_ids": sorted(distractors),
            "retrieved_memory_ids": sorted(retrieved_ids),
            "retrieved_required_memory_ids": sorted(hits),
            "retrieved_distractor_memory_ids": sorted(retrieved_ids & distractors),
            "retrieval_mapping": mapping,
            "deterministic_correct": bool(details.get("deterministic_correct")),
            "judge_correct": bool(evaluation.get("task_success")), "judge_score": evaluation.get("answer_accuracy"),
            "judge_reason": judge.get("brief_reason"), "judge_parse_error": details.get("judge_parse_error"),
            "memory_precision": precision, "memory_recall": recall,
            "staleness_rate": len(obsolete) / len(retrieved_ids) if retrieved_ids else 0.0,
            "active_retrieved_count": len(active), "obsolete_retrieved_count": len(obsolete),
            "retrieved_memory_type_counts": dict(type_counts),
            "required_memory_type_counts": dict(required_type_counts),
            "retrieved_memory_status_counts": dict(status_counts),
            "judge_model": details.get("judge_model"), "latency_ms": ( _load(run_dir / "metrics.json", {}) or {}).get("total_ms"),
        })
    return out


def analyze(rows: list[dict]) -> dict:
    strategies = sorted({r["strategy"] for r in rows})
    unique_tasks = {(r["source_session_id"], r["task_id"]) for r in rows}
    result = {"benchmark": "adamem", "task_count": len(unique_tasks), "evaluation_count": len(rows),
              "strategies": strategies,
              "overall": {}, "by_source_session": {}, "by_domain": {}, "by_memory_category": {},
              "by_difficulty": {}, "by_schema_version": {}, "by_session_tier": {},
              "by_content_format": {}, "by_memory_type": {}}
    for strategy in strategies:
        selected = [r for r in rows if r["strategy"] == strategy]
        result["overall"][strategy] = _metrics(selected)
        for field, key in (("source_session_id", "by_source_session"), ("domain", "by_domain"),
                           ("memory_category", "by_memory_category"), ("difficulty", "by_difficulty"),
                           ("schema_version", "by_schema_version"), ("session_tier", "by_session_tier"),
                           ("content_format", "by_content_format")):
            groups: dict[str, list[dict]] = defaultdict(list)
            for row in selected:
                groups[str(row.get(field) or "unknown")].append(row)
            result[key][strategy] = {name: _metrics(group) for name, group in sorted(groups.items())}
        counts: Counter = Counter()
        required_counts: Counter = Counter()
        stale_counts: Counter = Counter()
        for row in selected:
            for mem_type, count in row["retrieved_memory_type_counts"].items():
                counts[mem_type] += count
            for mem_type, count in row["required_memory_type_counts"].items():
                required_counts[mem_type] += count
            stale_counts.update(row["retrieved_memory_status_counts"])
        type_metrics = {}
        for mem_type in sorted(set(counts) | set(required_counts)):
            dependent = [r for r in selected if r["required_memory_type_counts"].get(mem_type, 0)]
            type_metrics[mem_type] = {
                **_metrics(dependent), "retrieval_count": counts[mem_type],
                "required_count": required_counts[mem_type],
            }
        result["by_memory_type"][strategy] = type_metrics
        result.setdefault("by_memory_status", {})[strategy] = dict(stale_counts)
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()} for r in rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", help="run folder, e.g. outputs/<benchmark>__<variant>__<timestamp>")
    args = parser.parse_args()
    root = Path(args.root)
    rows = collect(root)
    if not rows:
        sys.exit("no evaluated AdaMem runs found")
    summary = analyze(rows)
    write_analysis(root, rows, summary)


def write_analysis(root: Path, rows: list[dict] | None = None, summary: dict | None = None) -> None:
    rows = collect(root) if rows is None else rows
    if not rows:
        raise ValueError("no evaluated AdaMem runs found")
    summary = analyze(rows) if summary is None else summary
    (root / "analysis_adamem.json").write_text(json.dumps({"summary": summary, "tasks": rows}, indent=2), encoding="utf-8")
    write_csv(root / "analysis_adamem_tasks.csv", rows)
    lines = [f"AdaMem tasks: {summary['task_count']} ({summary['evaluation_count']} strategy evaluations)",
             "strategy | tasks | judge accuracy | deterministic | precision | recall | staleness"]
    for strategy, m in summary["overall"].items():
        lines.append(f"{strategy} | {m['tasks']} | {m['judge_accuracy']} | {m['deterministic_accuracy']} | "
                     f"{m['memory_retrieval_precision']} | {m['memory_retrieval_recall']} | {m['staleness_rate']}")
    (root / "analysis_adamem.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[analyze_adamem] {len(rows)} task runs -> {root / 'analysis_adamem.txt'}")


if __name__ == "__main__":
    main()
