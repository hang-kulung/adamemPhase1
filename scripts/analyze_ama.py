#!/usr/bin/env python
"""Analyze saved AMA-Bench runs without model calls.

    python scripts/analyze_ama.py outputs/<run>

Writes strategy/type/domain/evidence/failure/paired summaries plus JSON and CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluator.locomo_metrics import _token_recall  # noqa: E402

COMPETENCIES = {
    "A": ("Recall", "Tool Output Recall"),
    "B": ("Causal Inference", "Input/Output Association"),
    "C": ("State Updating", "Historical Tool Output Tracking"),
    "D": ("State Abstraction", "Structured Tool-I/O Consolidation"),
}
TAXONOMY = (
    "CORRECT", "FORMAT_ONLY", "ABSTAIN_EVIDENCE_PRESENT", "ABSTAIN_EVIDENCE_MISSING",
    "WRONG_EVIDENCE_PRESENT", "WRONG_EVIDENCE_MISSING",
)
EVIDENCE_COLUMNS = {"is_gold_evidence", "num_questions_depending", "evidence_used_correctly",
                    "label_evidence_v1"}
MOCK_COLUMNS = {"success_rag", "success_episodic", "success_mem1", "label"}


def load(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def mean(values: list[Any]) -> float | None:
    numbers = [float(x) for x in values if x is not None]
    return sum(numbers) / len(numbers) if numbers else None


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def sign_test_p(only_a: int, only_b: int) -> float:
    """Two-sided exact binomial test on discordant paired query outcomes."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def collect(root: Path) -> list[dict[str, Any]]:
    rows = []
    for config_path in sorted((root / "raw" / "ama_bench").rglob("config.json")):
        run_dir = config_path.parent
        if load(run_dir / "status.json", {}).get("status") != "EVALUATED":
            continue
        strategy, session_id, seed = run_dir.parent.name, run_dir.parent.parent.name, run_dir.name
        conversations = {c["turn_id"]: c for c in load(run_dir / "conversation.json", [])}
        retrieval = {r["turn_id"]: r for r in load(run_dir / "retrieval.json", [])}
        evaluations = load(run_dir / "evaluation.json", {}).get("turn_evals", [])
        for evaluation in evaluations:
            if evaluation.get("metric") != "ama_match":
                continue
            turn = conversations.get(evaluation["turn_id"], {})
            metadata = turn.get("turn_metadata") or {}
            details = evaluation.get("details") or {}
            ret = retrieval.get(evaluation["turn_id"], {})
            items = ret.get("retrieved_items", [])
            context = "\n".join(str(item.get("content", "")) for item in items)
            gold = str(details.get("gold_used", turn.get("expected_answer", "")) or "")
            # No AMA QA item supplies annotated evidence turn IDs. This is an
            # explicitly approximate signal, shared across every strategy.
            gold_in_context = bool(gold) and _token_recall(context, gold) >= 0.7
            success = bool(details.get("success", evaluation.get("task_success", False)))
            abstained = bool(details.get("abstained", False))
            content_hit = bool(details.get("content_hit", False))
            if success:
                taxonomy = "CORRECT"
            elif content_hit:
                taxonomy = "FORMAT_ONLY"
            elif abstained:
                taxonomy = "ABSTAIN_EVIDENCE_PRESENT" if gold_in_context else "ABSTAIN_EVIDENCE_MISSING"
            else:
                taxonomy = "WRONG_EVIDENCE_PRESENT" if gold_in_context else "WRONG_EVIDENCE_MISSING"
            ama_type = metadata.get("ama_type", "unknown")
            official, adapted = COMPETENCIES.get(ama_type, ("unknown", "unknown"))
            rows.append({
                "session": session_id, "seed": seed, "strategy": strategy,
                "qid": evaluation["turn_id"], "domain": metadata.get("domain", "unknown"),
                "task_type": metadata.get("task_type", "unknown"), "ama_type": ama_type,
                "ama_capability": official, "tool_use_competency": adapted,
                "question": turn.get("observation", ""), "gold": gold,
                "answer": details.get("extracted_answer", turn.get("response", "")),
                "success": success, "success_lenient": bool(details.get("success_lenient", success)),
                "f1": float(details.get("token_f1", evaluation.get("answer_accuracy", 0.0))),
                "exact": bool(details.get("exact", False)), "content_hit": content_hit,
                "contains_gold": bool(details.get("contains_gold", False)),
                "numeric_match": details.get("numeric_match"), "abstained": abstained,
                "answer_tokens": details.get("answer_tokens"),
                "gold_text_in_context": gold_in_context, "evidence_available_proxy": gold_in_context,
                "taxonomy": taxonomy, "scoring_version": details.get("scoring_version"),
            })
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def metrics(group: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(group),
            "proxy_success": mean([r["success"] for r in group]),
            "token_f1": mean([r["f1"] for r in group]),
            "abstain_rate": mean([r["abstained"] for r in group]),
            "content_hit_rate": mean([r["content_hit"] for r in group]),
            "mean_answer_tokens": mean([r["answer_tokens"] for r in group]),
        }

    strategies = sorted({r["strategy"] for r in rows})
    domains = sorted({r["domain"] for r in rows})
    types = [x for x in "ABCD" if any(r["ama_type"] == x for r in rows)]
    overall = {s: metrics([r for r in rows if r["strategy"] == s]) for s in strategies}
    by_type = {s: {t: metrics([r for r in rows if r["strategy"] == s and r["ama_type"] == t])
                   for t in types} for s in strategies}
    by_domain = {s: {d: metrics([r for r in rows if r["strategy"] == s and r["domain"] == d])
                     for d in domains} for s in strategies}
    evidence = {}
    taxonomy = {}
    for strategy in strategies:
        group = [r for r in rows if r["strategy"] == strategy]
        present = [r for r in group if r["gold_text_in_context"]]
        missing = [r for r in group if not r["gold_text_in_context"]]
        evidence[strategy] = {
            "proxy_rate": mean([r["gold_text_in_context"] for r in group]),
            "n_present": len(present), "success_given_present": mean([r["success"] for r in present]),
            "n_missing": len(missing), "success_given_missing": mean([r["success"] for r in missing]),
        }
        counts = Counter(r["taxonomy"] for r in group)
        taxonomy[strategy] = {key: {"count": counts[key], "rate": counts[key] / len(group) if group else None}
                              for key in TAXONOMY}

    pairwise = {}
    for i, a in enumerate(strategies):
        map_a = {(r["session"], r["seed"], r["qid"]): r for r in rows if r["strategy"] == a}
        for b in strategies[i + 1:]:
            map_b = {(r["session"], r["seed"], r["qid"]): r for r in rows if r["strategy"] == b}
            common = sorted(map_a.keys() & map_b.keys())
            both = sum(map_a[k]["success"] and map_b[k]["success"] for k in common)
            only_a = sum(map_a[k]["success"] and not map_b[k]["success"] for k in common)
            only_b = sum(map_b[k]["success"] and not map_a[k]["success"] for k in common)
            pairwise[f"{a}__{b}"] = {
                "n_paired": len(common), "both_correct": both, "only_a_correct": only_a,
                "only_b_correct": only_b, "neither_correct": len(common) - both - only_a - only_b,
                "sign_test_p": sign_test_p(only_a, only_b),
            }
    return {
        "benchmark": "ama_bench", "scoring_versions": sorted({r["scoring_version"] for r in rows}),
        "n_questions_per_strategy": {s: overall[s]["n"] for s in strategies},
        "n_episodes": len({r["session"] for r in rows}), "strategies": strategies,
        "overall": overall, "by_question_type": by_type, "by_domain": by_domain,
        "evidence_availability_proxy": evidence, "failure_taxonomy": taxonomy,
        "paired_comparisons": pairwise,
        "competency_mapping": {t: {"ama_capability": COMPETENCIES[t][0],
                                    "tool_use_competency": COMPETENCIES[t][1]} for t in types},
        "limitations": [
            "Proxy metrics are lexical diagnostics, not the AMA-Bench LLM-judge score.",
            "Token overlap is a weak correctness proxy for causal inference (B) and state abstraction (D).",
            "The benchmark provides no annotated gold evidence turn IDs; evidence availability is approximated by token recall >= 0.7 between the gold answer and retrieved context/state.",
            "Question-level paired tests do not account for correlation among questions from the same episode.",
        ],
    }


def label_constant_columns(datasets_root: Path | None, *, mock_run: bool = False) -> list[dict[str, Any]]:
    if datasets_root is None or not datasets_root.exists():
        return []
    findings = []
    for path in sorted(datasets_root.rglob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            records = list(reader)
            if not records:
                if path.name == "train.csv" and path.parent.name == "read_mlp":
                    findings.append({"file": str(path.relative_to(datasets_root)), "rows": 0,
                                     "column": "<training_examples>", "value": "empty",
                                     "reason": "every mock question was a three-strategy tie, so the read labeler emitted only ties.csv and no train examples"})
                continue
            for column in reader.fieldnames or []:
                values = {record.get(column, "") for record in records}
                if len(values) == 1:
                    value = next(iter(values))
                    if column in EVIDENCE_COLUMNS:
                        reason = "no AMA question has annotated evidence turn IDs; this column cannot express evidence labels"
                    elif column in MOCK_COLUMNS or column in {"label", "label_evidence_v1"}:
                        reason = ("constant in this mock run; mock answers/comparison outcomes are not predictive results"
                                  if mock_run else "constant in this run/CSV partition; a one-episode result cannot establish a benchmark-wide constant")
                    elif column.startswith("task_type_"):
                        reason = "all AMA sessions use TaskSession task_type=tool_use"
                    else:
                        reason = ("constant in this mock run or CSV partition" if mock_run
                                  else "constant in this sampled run/CSV partition")
                    findings.append({"file": str(path.relative_to(datasets_root)), "rows": len(records),
                                     "column": column, "value": value, "reason": reason})
    read_metadata_path = datasets_root / "read_mlp" / "metadata.json"
    read_metadata = load(read_metadata_path, {}) or {}
    if read_metadata.get("num_query_examples") == 0 and read_metadata.get("num_ties", 0) > 0:
        findings.append({"file": "read_mlp/train.csv", "rows": 0, "column": "<training_examples>",
                         "value": "no file emitted",
                         "reason": "every mock question was a three-strategy tie; the labeler stores them in ties.csv"})
    return findings


def write_outputs(root: Path, rows: list[dict[str, Any]], summary: dict[str, Any],
                  degeneracies: list[dict[str, Any]]) -> None:
    summary["label_constant_columns"] = degeneracies
    (root / "analysis_ama.json").write_text(
        json.dumps({"summary": summary, "questions": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_fields = ["session", "seed", "strategy", "qid", "domain", "task_type", "ama_type",
                  "ama_capability", "tool_use_competency", "success", "f1", "abstained", "exact",
                  "contains_gold", "content_hit", "numeric_match", "answer_tokens", "gold_text_in_context", "taxonomy"]
    with (root / "analysis_ama_questions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in csv_fields} for row in rows)

    lines = [
        "AMA-Bench Phase 1 analysis (deterministic proxy; not official judge accuracy)",
        f"episodes={summary['n_episodes']} questions/strategy={summary['n_questions_per_strategy']} "
        f"scoring={summary['scoring_versions']}",
        "",
        "== HEADLINE ==",
        "strategy | n | proxy success | token F1 | abstain rate | content hit",
    ]
    for strategy, m in summary["overall"].items():
        lines.append(f"{strategy} | {m['n']} | {fmt(m['proxy_success'])} | {fmt(m['token_f1'])} | "
                     f"{fmt(m['abstain_rate'])} | {fmt(m['content_hit_rate'])}")
    lines.extend(["", "== BY AMA QUESTION TYPE ==", "type | AMA capability | tool-use competency | "
                  + " | ".join(summary["strategies"])])
    for qtype, names in summary["competency_mapping"].items():
        cells = []
        for strategy in summary["strategies"]:
            m = summary["by_question_type"][strategy][qtype]
            cells.append(f"success={fmt(m['proxy_success'])}, F1={fmt(m['token_f1'])}, "
                         f"abstain={fmt(m['abstain_rate'])}, n={m['n']}")
        lines.append(f"{qtype} | {names['ama_capability']} | {names['tool_use_competency']} | " + " | ".join(cells))
    lines.extend(["", "== BY DOMAIN ==", "domain | " + " | ".join(summary["strategies"])])
    domains = sorted({r["domain"] for r in rows})
    for domain in domains:
        cells = []
        for strategy in summary["strategies"]:
            m = summary["by_domain"][strategy][domain]
            cells.append(f"success={fmt(m['proxy_success'])}, F1={fmt(m['token_f1'])}, "
                         f"abstain={fmt(m['abstain_rate'])}, n={m['n']}")
        lines.append(f"{domain} | " + " | ".join(cells))
    lines.extend(["", "== EVIDENCE AVAILABILITY PROXY ==",
                  "gold text in returned context/state means normalized gold token recall >= 0.70; it is not annotated evidence.",
                  "strategy | availability | P(success|present) | P(success|missing) | present n | missing n"])
    for strategy, m in summary["evidence_availability_proxy"].items():
        lines.append(f"{strategy} | {fmt(m['proxy_rate'])} | {fmt(m['success_given_present'])} | "
                     f"{fmt(m['success_given_missing'])} | {m['n_present']} | {m['n_missing']}")
    lines.extend(["", "== FAILURE TAXONOMY (share per strategy) ==", "strategy | " + " | ".join(TAXONOMY)])
    for strategy, counts in summary["failure_taxonomy"].items():
        lines.append(strategy + " | " + " | ".join(fmt(counts[k]["rate"]) for k in TAXONOMY))
    lines.extend(["", "== PAIRED COMPARISONS (exact sign test on discordant query outcomes) =="])
    for pair, m in summary["paired_comparisons"].items():
        lines.append(f"{pair}: n={m['n_paired']} both={m['both_correct']} only_a={m['only_a_correct']} "
                     f"only_b={m['only_b_correct']} neither={m['neither_correct']} p={m['sign_test_p']:.4g}")
    lines.extend(["", "== CONSTANT LABEL COLUMNS =="])
    if degeneracies:
        for item in degeneracies:
            lines.append(f"{item['file']} ({item['rows']} rows): {item['column']}={item['value']!r} — {item['reason']}")
    else:
        lines.append("No label CSVs were supplied or no constant columns were found.")
    lines.extend(["", "== LIMITATIONS ==", *[f"- {item}" for item in summary["limitations"]]])
    text = "\n".join(lines) + "\n"
    (root / "analysis_ama.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"[analyze_ama] saved {root / 'analysis_ama.json'}, analysis_ama.txt, analysis_ama_questions.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", help="run folder, e.g. outputs/<benchmark>__<variant>__<timestamp>")
    parser.add_argument("--datasets", type=Path, default=None,
                        help="label dataset root to inspect for constant columns")
    args = parser.parse_args()
    root = Path(args.root)
    if args.datasets is None and (root / "datasets").is_dir():
        args.datasets = root / "datasets"
    rows = collect(root)
    if not rows:
        sys.exit("no evaluated AMA-Bench runs found")
    config_paths = sorted((root / "raw" / "ama_bench").rglob("config.json"))
    backends = {(load(path, {}) or {}).get("model", {}).get("generation_backend") for path in config_paths}
    mock_run = bool(backends) and backends == {"mock"}
    write_outputs(root, rows, summarize(rows), label_constant_columns(args.datasets, mock_run=mock_run))


if __name__ == "__main__":
    main()
