#!/usr/bin/env python
"""Read-only Episodic importance ablation comparison for LoCoMo saved runs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).resolve().parent.parent


def load_json(path: Path, default=None):
    if not path.is_file():
        return default
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (max(0.0, center - radius), min(1.0, center + radius))


def sign_test_p(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def mean(values: Iterable[Optional[float]]) -> Optional[float]:
    values = [float(value) for value in values if value is not None]
    return sum(values) / len(values) if values else None


def evidence_age(turn: dict, conversation: list[dict]) -> str:
    evidence_ids = turn.get("evidence_turn_ids") or turn.get("ground_truth_evidence_turn_ids") or []
    ingest_ids = [item["turn_id"] for item in conversation if item.get("role") == "ingest"]
    positions = {turn_id: index for index, turn_id in enumerate(ingest_ids)}
    evidence_positions = [positions[eid] for eid in evidence_ids if eid in positions]
    if not evidence_positions:
        return "no_evidence"
    fraction = (len(ingest_ids) - 1 - max(evidence_positions)) / max(len(ingest_ids), 1)
    if fraction < 1 / 3:
        return "recent"
    if fraction < 2 / 3:
        return "middle"
    return "old"


def collect_run(root: Path, strategy: Optional[str] = None) -> dict[tuple[str, str, str], dict]:
    rows: dict[tuple[str, str, str], dict] = {}
    raw = root / "raw"
    if not raw.is_dir():
        return rows

    for config_path in sorted(raw.rglob("config.json")):
        run_dir = config_path.parent
        status = load_json(run_dir / "status.json", {}) or {}
        if status.get("status") != "EVALUATED":
            continue
        config = load_json(config_path, {}) or {}
        session_id = run_dir.parent.parent.name
        seed = run_dir.name.replace("seed", "")
        evaluation = load_json(run_dir / "evaluation.json", {"turn_evals": []}) or {}
        conversation = load_json(run_dir / "conversation.json", []) or []
        retrieval = load_json(run_dir / "retrieval.json", []) or []
        writes = load_json(run_dir / "writes.json", []) or []
        metrics = load_json(run_dir / "metrics.json", {}) or {}

        run_strategy = run_dir.parent.name
        if strategy is not None and run_strategy != strategy:
            continue

        retrieval_by_turn = {item["turn_id"]: item for item in retrieval}
        importance = []
        reflections = 0
        for write in writes:
            details = write.get("strategy_specific") or {}
            value = details.get("importance")
            if value is not None:
                importance.append(float(value))
            if details.get("is_reflection"):
                reflections += 1

        for evaluation_row in evaluation.get("turn_evals", []):
            if evaluation_row.get("metric") != "locomo_f1":
                continue
            turn_id = evaluation_row["turn_id"]
            conversation_row = next((item for item in conversation
                                     if item.get("turn_id") == turn_id), {})
            details = evaluation_row.get("details") or {}
            retrieved = (retrieval_by_turn.get(turn_id) or {}).get("retrieved_items", [])
            gold_ids = conversation_row.get("evidence_turn_ids") or []
            retrieved_source_ids = {
                source_id
                for item in retrieved
                for source_id in (item.get("source_turn_ids") or [])
            }
            evidence_available = bool(retrieved_source_ids & set(gold_ids))
            reflection_items = sum(bool(item.get("is_reflection") or item.get("is_reflection") is True)
                                   for item in retrieved)

            key = (session_id, seed, turn_id)
            rows[key] = {
                "session": session_id,
                "seed": seed,
                "qid": turn_id,
                "strategy": strategy,
                "success": bool(evaluation_row.get("task_success")),
                "f1": float(details.get("f1", evaluation_row.get("answer_accuracy", 0.0))),
                "abstained": bool(details.get("abstained", False)),
                "evidence_available": evidence_available,
                "evidence_age": evidence_age(conversation_row, conversation),
                "reflection_retrieved_items": reflection_items,
                "retrieved_items": len(retrieved),
                "run_importance": importance,
                "reflection_writes": reflections,
                "run_metrics": metrics,
                "config": config,
            }
    return rows


def wilson_summary(rows: list[dict]) -> dict:
    n = len(rows)
    successes = sum(bool(row["success"]) for row in rows)
    evidence = [row for row in rows if row["evidence_available"]]
    evidenced_successes = sum(bool(row["success"]) for row in evidence)
    return {
        "n": n,
        "success": successes / n if n else None,
        "success_wilson_95": wilson(successes, n),
        "mean_f1": mean(row["f1"] for row in rows),
        "abstain_rate": mean(int(row["abstained"]) for row in rows),
        "evidence_coverage": len(evidence) / n if n else None,
        "reader_skill_given_evidence": evidenced_successes / len(evidence) if evidence else None,
    }


def cluster_bootstrap(success_difference: list[float], groups: list[str],
                      iterations: int = 2000, seed: int = 1337) -> tuple[float, float]:
    if not success_difference:
        return (0.0, 0.0)
    by_group: dict[str, list[float]] = defaultdict(list)
    for group, difference in zip(groups, success_difference):
        by_group[group].append(difference)
    unique_groups = sorted(by_group)
    rng = random.Random(seed)
    estimates = []
    for _ in range(iterations):
        sampled = rng.choices(unique_groups, k=len(unique_groups))
        values = [difference for group in sampled for difference in by_group[group]]
        estimates.append(mean(values) if values else 0.0)
    estimates.sort()
    return (estimates[int(0.025 * len(estimates))],
            estimates[int(0.975 * len(estimates)) - 1])


def join_runs(baseline_root: Path, epis_root: Optional[Path],
              mode: str) -> tuple[dict, dict]:
    baseline = collect_run(baseline_root, "rag")
    episodic = collect_run(epis_root, "episodic") if epis_root else {}
    keys = sorted(set(baseline) & set(episodic))

    paired = []
    rag_rows = []
    epi_rows = []
    for session, seed, qid in keys:
        rag_row = baseline.get((session, seed, qid))
        epi_row = episodic.get((session, seed, qid))
        if rag_row is None or epi_row is None:
            continue
        rag_rows.append(rag_row)
        epi_rows.append(epi_row)
        paired.append((rag_row, epi_row))

    return {"keys": keys, "rag_rows": rag_rows, "epi_rows": epi_rows,
            "paired": paired, "mode": mode}, baseline


def build_report(rag_root: Path, epi_roots: dict[str, Optional[Path]],
                 mem1_root: Optional[Path] = None) -> dict:
    rag = collect_run(rag_root, "rag")
    mem1 = collect_run(mem1_root, "mem1") if mem1_root else {}
    modes = {}

    for mode, epi_root in epi_roots.items():
        epi = collect_run(epi_root, "episodic") if epi_root else {}
        common = sorted(set(rag) & set(epi))
        rag_rows = [rag[key] for key in common if rag[key]["strategy"] == "rag"]
        epi_rows = [epi[key] for key in common if epi[key]["strategy"] == "episodic"]

        both = only_rag = only_epi = neither = 0
        differences = []
        session_differences = defaultdict(list)
        for key in common:
            rag_success = rag[key]["success"]
            epi_success = epi[key]["success"]
            if rag_success and epi_success:
                both += 1
            elif rag_success:
                only_rag += 1
            elif epi_success:
                only_epi += 1
            else:
                neither += 1
            difference = float(epi[key]["success"] - rag[key]["success"])
            differences.append(difference)
            session_differences[rag[key]["session"]].append(difference)

        ci = cluster_bootstrap(difference_values := differences,
                               [rag[key]["session"] for key in common])

        by_age = {}
        for age in ("recent", "middle", "old", "no_evidence"):
            rows = [row for row in epi_rows if row["evidence_age"] == age]
            by_age[age] = wilson_summary(rows)

        importance_values = [value
                             for row in epi_rows
                             for value in row["run_importance"]]
        reflected_retrieved = sum(row["reflection_retrieved_items"] for row in epi_rows)
        retrieved_total = sum(row["retrieved_items"] for row in epi_rows)

        modes[mode] = {
            "n": len(common),
            "episodic": wilson_summary(epi_rows),
            "rag": wilson_summary(rag_rows),
            "evidence_age": by_age,
            "abstain_rate": wilson_summary(epi_rows)["abstain_rate"],
            "reflection_share_retrieved": reflected_retrieved / retrieved_total if retrieved_total else None,
            "importance_mean": mean(importance_values),
            "importance_std": statistics.pstdev(importance_values) if len(importance_values) > 1 else (0.0 if importance_values else None),
            "paired_vs_rag": {
                "both": both,
                "only_rag": only_rag,
                "only_episodic": only_epi,
                "neither": neither,
                "sign_test_p": sign_test_p(only_rag, only_epi),
                "window_cluster_bootstrap_95": ci,
            },
        }

    mem1_present = bool(mem1)
    return {
        "source_roots": {
            "rag": str(rag_root),
            "episodic_modes": {mode: str(root) if root else None
                               for mode, root in epi_roots.items()},
            "mem1": str(mem1_root) if mem1_root else None,
        },
        "modes": modes,
        "mem1": wilson_summary(list(mem1.values())) if mem1_present else "n/a: no run",
    }


def write_report(report: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "comparison_episodic_importance.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    lines = ["Episodic Importance Ablation Comparison", ""]
    lines.append("mode | n | strict success [Wilson] | mean F1 | evidence coverage | P(correct|evidence) | abstain | reflection share | importance mean ± std")
    for mode, result in report["modes"].items():
        epi = result["episodic"]
        low, high = epi["success_wilson_95"]
        importance_std = result["importance_std"]
        if epi["n"] == 0:
            lines.append(f"{mode} | n/a: no paired RAG/Episodic rows")
        else:
            lines.append(f"{mode} | {epi['n']} | {epi['success']:.3f} [{low:.3f}-{high:.3f}] | "
                         f"{epi['mean_f1']:.3f} | {epi['evidence_coverage']:.3f} | "
                         f"{epi['reader_skill_given_evidence']:.3f} | {epi['abstain_rate']:.3f} | "
                         f"{result['reflection_share_retrieved']:.3f} | "
                         f"{result['importance_mean']:.2f} ± {importance_std:.2f}" if importance_std is not None
                         else f"{mode} | n/a: no importance values")
    lines.append("")
    lines.append(f"MEM1: {report['mem1']}")
    (output_dir / "comparison_episodic_importance.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with (output_dir / "comparison_episodic_importance.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["mode", "n", "strict_success", "mean_f1", "evidence_coverage",
                      "reader_skill_given_evidence", "abstain_rate", "reflection_share_retrieved",
                      "importance_mean", "importance_std", "paired_both", "paired_only_rag",
                      "paired_only_episodic", "paired_neither", "paired_sign_test_p",
                      "cluster_bootstrap_low", "cluster_bootstrap_high"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for mode, result in report["modes"].items():
            epi = result["episodic"]
            pair = result["paired_vs_rag"]
            writer.writerow({
                "mode": mode,
                "n": epi["n"],
                "strict_success": epi["success"],
                "mean_f1": epi["mean_f1"],
                "evidence_coverage": epi["evidence_coverage"],
                "reader_skill_given_evidence": epi["reader_skill_given_evidence"],
                "abstain_rate": epi["abstain_rate"],
                "reflection_share_retrieved": result["reflection_share_retrieved"],
                "importance_mean": result["importance_mean"],
                "importance_std": result["importance_std"],
                "paired_both": pair["both"],
                "paired_only_rag": pair["only_rag"],
                "paired_only_episodic": pair["only_episodic"],
                "paired_neither": pair["neither"],
                "paired_sign_test_p": pair["sign_test_p"],
                "cluster_bootstrap_low": pair["window_cluster_bootstrap_95"][0],
                "cluster_bootstrap_high": pair["window_cluster_bootstrap_95"][1],
            })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rag", required=True, type=Path)
    parser.add_argument("--episodic-constant", type=Path)
    parser.add_argument("--episodic-none", type=Path)
    parser.add_argument("--episodic-heuristic", type=Path)
    parser.add_argument("--mem1", type=Path)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "comparison_epistemic_importance_phase3")
    args = parser.parse_args()

    report = build_report(args.rag.resolve(), {
        "constant": args.episodic_constant.resolve() if args.episodic_constant else None,
        "none": args.episodic_none.resolve() if args.episodic_none else None,
        "heuristic": args.episodic_heuristic.resolve() if args.episodic_heuristic else None,
    }, args.mem1.resolve() if args.mem1 else None)
    write_report(report, args.output.resolve())


if __name__ == "__main__":
    main()
