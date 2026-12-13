#!/usr/bin/env python
"""Judged MemoryAgentBench analysis (CPU only). Reads saved run folders plus judge output; writes new files only.

    python scripts/analyze_mab_judged.py --root <run_root> [--root <run_root2>] \
        --judge-dir <judge output dir> [--strategies rag episodic mem1] [--out <dir>] [--top N]

Writes analysis_mab_judged.txt/.json and questions_merged.csv (default: <judge-dir>/analysis).

There are only two independent contexts (6k and 32k; the sh and mh sessions of the same
length share one context). Pooled intervals treat questions as independent and are
therefore optimistic; per-session results and the same-direction check carry the weight.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_locomo_judged import ci, f, jload, mean, pct, table  # noqa: E402
from evaluator import judge_stats as st  # noqa: E402
from evaluator import locomo_judge as lj  # noqa: E402
from evaluator import mab_diagnostics as mdiag  # noqa: E402
from evaluator import mab_judge as mj  # noqa: E402
from judge_locomo import load_judged  # noqa: E402

CLASSES = ["correct_with_evidence", "correct_without_evidence", "evidence_present_wrong",
           "evidence_present_abstained", "evidence_missing_abstained", "evidence_missing_wrong",
           "format_failure", "unjudged"]
SENSITIVITY = [("score>=3", lambda s: s >= 3), ("score>=4", lambda s: s >= 4), ("score=5", lambda s: s == 5)]
SUBSETS = ("fc_sh", "fc_mh")
LENGTHS = (6000, 32000)
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 1337
RUN_CAVEAT = "RAG and Episodic ran in parallel on different GPUs, so absolute times are only approximately comparable."

_CHUNK_RX = re.compile(r"C(\d{4})")


# --------------------------------------------------------------------------- statistics / helpers

def bootstrap_ci(values: list[float], b: int = BOOTSTRAP, seed: int = BOOTSTRAP_SEED
                 ) -> tuple[Optional[float], Optional[float]]:
    """Question-level percentile bootstrap for a mean (optimistic; questions are correlated)."""
    values = [float(value) for value in values if value is not None]
    if not values:
        return (None, None)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(b):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (means[int(0.025 * (b - 1))], means[int(0.975 * (b - 1))])


def mean_line(values: list[float]) -> str:
    values = [value for value in values if value is not None]
    lo, hi = bootstrap_ci(values)
    return f"{f(mean(values))} (n={len(values)}) boot {ci(lo, hi)}"


def rate_line(values: list[int]) -> str:
    values = [int(bool(value)) for value in values]
    k, n = sum(values), len(values)
    lo, hi = st.wilson(k, n)
    return f"{f(k / n if n else None)} (n={n}) wilson {ci(lo, hi)}"


def _sign(value: Optional[float]) -> int:
    if value is None:
        return 0
    return 1 if value > 1e-12 else -1 if value < -1e-12 else 0


def _item_chunks(item: dict) -> list[int]:
    indices = []
    for source in item.get("source_turn_ids") or []:
        match = re.fullmatch(r"C(\d{4})", str(source))
        if match:
            indices.append(int(match.group(1)))
    if not indices:
        match = _CHUNK_RX.search(str(item.get("memory_id", "")))
        if match:
            indices.append(int(match.group(1)))
    return indices


def _answer_is_abstained(row: dict) -> bool:
    return bool(row.get("abstained") or row.get("skip_reason") == "abstain")


def _evidence_present(row: dict, mode: str = "auto"):
    """True/False for evidence presence, or None when the judge context call was not run.

    ``mode='judge'`` always uses ``ctx_class``; ``mode='deterministic'`` uses the deterministic
    ``gold_in_context``/``target_fact_retrieved`` fields; ``auto`` uses the judge when present and
    falls back to the deterministic fields for answer-only runs.
    """
    has_ctx = row.get("ctx_class") is not None
    if mode == "judge" or (mode == "auto" and has_ctx):
        if row.get("ctx_class") is None:
            return None
        return row.get("ctx_class") == "answerable"
    target = row.get("target_fact_retrieved")
    if target is not None:
        return bool(target)
    return bool(row.get("gold_in_context"))


def classify(row: dict, evidence: str = "auto") -> str:
    if row.get("format_ok") is False:
        return "format_failure"
    if row.get("answer_score") is None:
        return "unjudged"
    if row.get("skip_reason") == "no_answer":
        return "evidence_missing_abstained"
    present = _evidence_present(row, evidence)
    if row.get("skip_reason") == "abstain" or row.get("abstained"):
        return "evidence_present_abstained" if present else "evidence_missing_abstained"
    if present is None:
        return "unjudged"
    if row.get("answer_class") == "correct":
        return "correct_with_evidence" if present else "correct_without_evidence"
    return "evidence_present_wrong" if present else "evidence_missing_wrong"


def _outdated_wrong(row: dict) -> bool:
    return row.get("answer_status") in ("outdated", "both") or row.get("uses_outdated") is True


def _key(row: dict) -> tuple:
    return (row["session"], row["seed"], row["turn_id"])


# --------------------------------------------------------------------------- data

def build(roots, judge_dir: Path, strategies):
    runs, excluded = [], []
    for root in roots:
        found, exc = mj.discover_runs(root, strategies)
        runs += found
        excluded += exc
    have = sorted({run.strategy for run in runs})
    compared = [strategy for strategy in strategies if strategy in have]
    done = {strategy: {(run.session, run.seed) for run in runs if run.strategy == strategy}
            for strategy in compared}
    scope = set.intersection(*done.values()) if done else set()
    out_of_scope = sorted({key for values in done.values() for key in values} - scope)
    judged = {record["item_id"]: record for record in load_judged(judge_dir)}
    rows, run_meta = [], []

    for run in runs:
        if (run.session, run.seed) not in scope:
            continue
        path = run.path
        config = jload(path / "config.json", {})
        session_meta = config.get("session_metadata") or {}
        conversation = jload(path / "conversation.json", [])
        by_turn = {turn["turn_id"]: turn for turn in conversation}
        session_diag = mdiag.SessionDiagnostics(conversation, strategy=run.strategy)
        retrieval = {entry["turn_id"]: entry for entry in jload(path / "retrieval.json", [])}
        timings = {entry["turn_id"]: entry for entry in (jload(path / "timings.json", {}) or {}).get("per_turn", [])}
        writes = jload(path / "writes.json", [])
        importance = mdiag.importance_from_writes(run)
        n_query = 0

        for evaluation in jload(path / "evaluation.json", {"turn_evals": []})["turn_evals"]:
            if evaluation.get("metric") != "mab_match":
                continue
            n_query += 1
            turn_id = evaluation["turn_id"]
            details = evaluation.get("details") or {}
            turn = by_turn.get(turn_id, {})
            metadata = lj._as_dict(turn.get("turn_metadata"))
            strategy_specific = turn.get("strategy_specific") or {}
            gold, aliases = mj._gold_fields(turn, metadata, details)
            answer = mj._extracted(details, turn)
            retrieved_items = (retrieval.get(turn_id) or {}).get("retrieved_items", [])
            diag = session_diag.diagnose(turn_id, retrieved_items, answer)
            item_id = f"mab|{run.session}|{run.strategy}|{run.seed}|{turn_id}"
            judged_item = judged.get(item_id) or {}

            if "skip_reason" in judged_item:
                skip_reason = judged_item.get("skip_reason")
            else:
                abstained = details.get("abstained", lj.is_abstention(answer))
                skip_reason = "no_answer" if not answer else "abstain" if abstained else None

            gold_chunk = diag.get("gold_chunk") or []
            gold_scores, gold_importances = [], []
            for retrieved in retrieved_items:
                if set(_item_chunks(retrieved)) & set(gold_chunk):
                    if retrieved.get("score") is not None:
                        gold_scores.append(float(retrieved["score"]))
                    if retrieved.get("importance_score") is not None:
                        gold_importances.append(float(retrieved["importance_score"]))

            turn_timing = timings.get(turn_id, {})
            row = {
                "strategy": run.strategy, "session": run.session, "seed": run.seed,
                "turn_id": turn_id, "qa_pair_id": metadata.get("qa_pair_id"),
                "question": turn.get("observation", ""), "gold": gold, "gold_aliases": aliases,
                "answer": answer,
                "subset": metadata.get("subset") or session_meta.get("subset"),
                "context_len": metadata.get("context_len") or session_meta.get("context_len"),
                "context_group_id": metadata.get("context_group_id") or session_meta.get("conv_id"),
                "source": metadata.get("source") or session_meta.get("source"),
                "source_row_index": metadata.get("source_row_index") or session_meta.get("source_row_index"),
                "format_ok": strategy_specific.get("format_ok"),
                "closed_tag": strategy_specific.get("closed_tag"),
                "prompt_tokens": strategy_specific.get("prompt_tokens"),
                "completion_tokens": strategy_specific.get("completion_tokens"),
                "substring_exact_match": details.get("substring_exact_match"),
                "exact_match": details.get("exact_match"),
                "success": details.get("success", details.get("substring_exact_match")),
                "abstained": details.get("abstained", lj.is_abstention(answer)),
                "answer_tokens": details.get("answer_tokens"),
                "judged": bool(judged_item),
                "answer_score": judged_item.get("answer_score") if judged_item else None,
                "answer_class": judged_item.get("answer_class"),
                "uses_outdated": judged_item.get("uses_outdated_fact"),
                "answer_reason": judged_item.get("answer_reason"),
                "skip_reason": skip_reason,
                "ctx_skip": judged_item.get("ctx_skip_reason"),
                "ctx_score": judged_item.get("ctx_score") if judged_item else None,
                "ctx_class": judged_item.get("ctx_class"),
                "ctx_supporting_ids": judged_item.get("ctx_supporting_ids", []),
                "ctx_truncated": judged_item.get("ctx_truncated"),
                "ctx_excerpt_map": judged_item.get("ctx_excerpt_map", {}),
                "ctx_reason": judged_item.get("ctx_reason"),
                "parse_status": judged_item.get("parse_status", {}),
                "cache_hit": judged_item.get("cache_hit", {}),
                "latency_s": judged_item.get("latency_s", {}),
                "ctx_prompt_tokens": judged_item.get("ctx_prompt_tokens"),
                "gold_chunk_score": mean(gold_scores) if gold_scores else None,
                "gold_chunk_importance": mean(gold_importances) if gold_importances else None,
                "n_ingest": len([turn for turn in conversation if turn.get("role") == "ingest"]),
                "ret_ms": turn_timing.get("retrieval_latency_ms"),
                "gen_ms": turn_timing.get("generation_latency_ms"),
                "total_ms": turn_timing.get("total_turn_ms"),
                **diag,
            }
            rows.append(row)

        reflections = [write for write in writes if str(write.get("memory_id", "")).startswith("refl_")]
        reflection_turns = {write["turn_id"] for write in reflections}
        ingest_turns = [turn for turn in conversation if turn.get("role") == "ingest"]
        ingest_timings = [timings[turn["turn_id"]] for turn in ingest_turns
                          if turn["turn_id"] in timings and turn["turn_id"] not in reflection_turns]
        write_details = [write.get("strategy_specific") or {} for write in writes]
        run_meta.append({
            "strategy": run.strategy, "session": run.session, "seed": run.seed,
            "n_ingest": len(ingest_turns), "n_query": n_query,
            "n_writes": len(writes), "n_reflections": len(reflections),
            "ingest_ms": [entry.get("write_latency_ms") for entry in ingest_timings],
            "total_ms": (jload(path / "timings.json", {}) or {}).get("total_ms"),
            "importance": importance["importance"], "importance_by_chunk": importance["by_chunk"],
            "importance_rule": importance["rule"],
            "state_tokens": [details.get("state_token_count") for details in write_details
                             if details.get("state_token_count") is not None],
            "format_ok_writes": [details.get("format_ok", details.get("state_updated")) for details in write_details
                                 if details.get("format_ok", details.get("state_updated")) is not None],
            "prompt_tokens": [turn.get("strategy_specific", {}).get("prompt_tokens") for turn in conversation
                              if turn.get("role") == "query"],
            "completion_tokens": [turn.get("strategy_specific", {}).get("completion_tokens") for turn in conversation
                                  if turn.get("role") == "query"],
        })

    rows.sort(key=lambda row: (row["session"], row["strategy"], row["turn_id"]))
    run_meta.sort(key=lambda meta: (meta["session"], meta["strategy"]))
    return rows, run_meta, compared, excluded, out_of_scope


# --------------------------------------------------------------------------- report sections

def _per_session_block(rows, compared, sessions, p):
    headers = ["session", "subset", "len", f"n ({'/'.join(s[:1].upper() for s in compared)})",
               "judge mean", "judge>=4", "lexical success", "abstain"]
    table_rows = []
    for session in sessions:
        session_rows = [row for row in rows if row["session"] == session]
        if not session_rows:
            continue
        first = session_rows[0]

        def joined(fn, fmt=f):
            values = []
            for strategy in compared:
                sub = [row for row in session_rows if row["strategy"] == strategy]
                if not sub:
                    values.append("n/a")
                else:
                    values.append(fmt(fn(sub)))
            return "/".join(values)

        def judged_fn(fn):
            def wrapped(sub):
                judged = [row for row in sub if row["answer_score"] is not None]
                return fn(judged) if judged else None
            return wrapped

        table_rows.append([
            session, first.get("subset", "unknown"), first.get("context_len", "unknown"),
            joined(lambda sub: len(sub), lambda value: str(value)),
            joined(judged_fn(lambda sub: mean(row["answer_score"] for row in sub))),
            joined(judged_fn(lambda sub: mean(int(row["answer_score"] >= 4) for row in sub))),
            joined(lambda sub: mean(int(bool(row["success"])) for row in sub)),
            joined(lambda sub: mean(int(_answer_is_abstained(row)) for row in sub)),
        ])
    p("\n== PER-SESSION RESULTS (read these first; 4 sessions x strategies) ==")
    p(f"sessions={len(sessions)}; contexts={len({row['context_group_id'] for row in rows})} independent contexts. "
      "Questions within a session are correlated; do not treat these as independent samples.")
    p("judge mean includes abstentions/no-answers as 0; lexical success is mab_match_v1 substring exact match.")
    p("\n".join(table(headers, table_rows)))


def _coverage(rows, compared, excluded, out_of_scope, info, p, res):
    p("\n== A. COVERAGE AND VALIDITY ==")
    p(f"compared strategies: {compared}; sessions in scope: {len({row['session'] for row in rows})}; "
      f"questions: {len(rows)}; excluded (not EVALUATED for every compared strategy): "
      f"{len(out_of_scope)} {[f'{a}#{b}' for a, b in out_of_scope][:20]}")
    p(f"ctx_budget_tokens={info.get('ctx_budget_tokens')}; run_info ctx_truncated={info.get('ctx_truncated_counts')}")
    if excluded:
        p(f"discover excluded: {excluded[:20]}")
    headers = ["strategy", "sessions", "questions", "judged", "skip(abstain)", "skip(no_answer)",
               "ctx skipped", "parse_failed(answer)", "parse_failed(ctx)", "format_ok", "closed_tag", "ctx_truncated"]
    table_rows = []
    for strategy in compared:
        sub = [row for row in rows if row["strategy"] == strategy]
        fmt = [row for row in sub if row["format_ok"] is not None]
        closed = [row for row in sub if row["closed_tag"] is not None]
        table_rows.append([
            strategy, len({row["session"] for row in sub}), len(sub),
            sum(row["judged"] for row in sub),
            sum(row["skip_reason"] == "abstain" for row in sub),
            sum(row["skip_reason"] == "no_answer" for row in sub),
            sum(bool(row.get("ctx_skip")) for row in sub),
            sum(row.get("parse_status", {}).get("answer") == "failed" for row in sub),
            sum(row.get("parse_status", {}).get("ctx") == "failed" for row in sub),
            f(mean(int(bool(row["format_ok"])) for row in fmt)) if fmt else "n/a",
            f(mean(int(bool(row["closed_tag"])) for row in closed)) if closed else "n/a",
            sum(bool(row.get("ctx_truncated")) for row in sub),
        ])
    p("\n".join(table(headers, table_rows)))
    res["coverage"] = {strategy: len([row for row in rows if row["strategy"] == strategy]) for strategy in compared}


def _correctness(rows, compared, p, res):
    p("\n== B. CORRECTNESS (judge score 0-5) ==")
    p("pooled intervals are question-level bootstrap (seed 1337) for means and Wilson for rates; "
      "both treat questions as independent and are optimistic because the contexts are shared.")
    res["correctness"] = {}
    for strategy in compared:
        sub = [row for row in rows if row["strategy"] == strategy]
        judged = [row for row in sub if row["answer_score"] is not None]
        answered = [row for row in judged if not row["skip_reason"]]
        p(f"\n[{strategy}] judged n={len(judged)} of {len(sub)}")
        p(f"  mean judge score (abstain=0): {mean_line([row['answer_score'] for row in judged])}")
        p(f"  answered-only mean: {mean_line([row['answer_score'] for row in answered])}")
        for name, fn in SENSITIVITY:
            p(f"  {name}: {rate_line([int(fn(row['answer_score'])) for row in judged])}")
        p(f"  lexical substring success: {rate_line([int(bool(row['success'])) for row in sub])}")
        p(f"  abstain rate: {rate_line([int(_answer_is_abstained(row)) for row in sub])}")
        p(f"  gold in retrieved context: {rate_line([int(bool(row['gold_in_context'])) for row in sub])}")
        target = [row for row in sub if row.get("target_fact_retrieved") is not None]
        p(f"  target/current gold fact retrieved (single-hop only): "
          f"{rate_line([int(bool(row['target_fact_retrieved'])) for row in target])}")
        stale = [row for row in sub if row.get("stale_in_context") is not None]
        p(f"  stale_in_context (single-hop determined conflicts): "
          f"{rate_line([int(bool(row['stale_in_context'])) for row in stale])}")
        res["correctness"][strategy] = {
            "n": len(judged), "mean": mean([row["answer_score"] for row in judged]),
            "mean_answered": mean([row["answer_score"] for row in answered]),
            "rate_ge4": mean([int(row["answer_score"] >= 4) for row in judged]),
            "lexical_success": mean([int(bool(row["success"])) for row in sub]),
            "abstain": mean([int(_answer_is_abstained(row)) for row in sub]),
        }

    p("\nscore distribution (counts 0..5)")
    p("\n".join(table(["strategy", "n", "0", "1", "2", "3", "4", "5"],
                      [[strategy, len([row for row in rows if row["strategy"] == strategy and row["answer_score"] is not None])] +
                       [sum(row["answer_score"] == k for row in rows if row["strategy"] == strategy) for k in range(6)]
                       for strategy in compared])))

    p("\nby subset / context length: mean judge score (n) | judge>=4 | lexical success | abstain | gold_in_context")
    for subset in SUBSETS:
        for length in LENGTHS:
            for strategy in compared:
                sub = [row for row in rows if row["strategy"] == strategy and row["subset"] == subset
                       and row["context_len"] == length]
                if not sub:
                    continue
                judged = [row for row in sub if row["answer_score"] is not None]
                p(f"  {subset}/{length} {strategy}: {f(mean(row['answer_score'] for row in judged))} (n={len(judged)}) | "
                  f"{f(mean(int(row['answer_score'] >= 4) for row in judged))} | "
                  f"{f(mean(int(bool(row['success'])) for row in sub))} | "
                  f"{f(mean(int(_answer_is_abstained(row)) for row in sub))} | "
                  f"{f(mean(int(bool(row['gold_in_context'])) for row in sub))}")

    p("\ncross-table mab_match_v1 substring exact vs judge score>=4")
    for strategy in compared:
        sub = [row for row in rows if row["strategy"] == strategy and row["answer_score"] is not None
               and row["substring_exact_match"] is not None]
        both = sum(row["answer_score"] >= 4 and bool(row["substring_exact_match"]) for row in sub)
        judge_only = sum(row["answer_score"] >= 4 and not bool(row["substring_exact_match"]) for row in sub)
        lexical_only = sum(row["answer_score"] < 4 and bool(row["substring_exact_match"]) for row in sub)
        neither = len(sub) - both - judge_only - lexical_only
        agreement = (both + neither) / len(sub) if sub else None
        p(f"  {strategy}: n={len(sub)} both={both} judge_only={judge_only} lexical_only={lexical_only} "
          f"neither={neither} agreement={f(agreement)}")
        p(f"    strict exact match rate: {f(mean(int(bool(row['exact_match'])) for row in sub))} (n={len(sub)})")


def _paired(rows, compared, sessions, p, res):
    p("\n== C. PAIRED COMPARISON ==")
    p("Paired by (session, seed, turn_id). Per-session rows come before the pooled test; "
      "exact McNemar uses the discordant pairs only. Do not claim significance from pooled p-values alone.")
    res["pairs"] = {}
    for a, b in combinations(compared, 2):
        A = {_key(row): row for row in rows if row["strategy"] == a}
        B = {_key(row): row for row in rows if row["strategy"] == b}
        common = sorted(key for key in set(A) & set(B)
                        if A[key]["answer_score"] is not None and B[key]["answer_score"] is not None)
        diffs = [A[key]["answer_score"] - B[key]["answer_score"] for key in common]
        lo, hi = bootstrap_ci(diffs)
        p(f"\n{a} vs {b}: n={len(common)} mean paired difference ({a}-{b}) = {f(mean(diffs), 3)} "
          f"boot {ci(lo, hi, 3)} wilcoxon p={f(st.wilcoxon_p(diffs), 4)}")
        p(f"  per-question: {a} higher {sum(diff > 0 for diff in diffs)}, {b} higher "
          f"{sum(diff < 0 for diff in diffs)}, tie {sum(diff == 0 for diff in diffs)}")
        entry = {"n": len(common), "mean_diff": mean(diffs), "wilcoxon_p": st.wilcoxon_p(diffs)}
        for label, fn in (("judge>=4", lambda row: row["answer_score"] >= 4),
                          ("lexical success", lambda row: bool(row["success"]))):
            keys = common
            both = sum(fn(A[key]) and fn(B[key]) for key in keys)
            only_a = sum(fn(A[key]) and not fn(B[key]) for key in keys)
            only_b = sum(fn(B[key]) and not fn(A[key]) for key in keys)
            p_value = st.sign_test_p(only_a, only_b)
            p(f"  {label}: both={both} only-{a}={only_a} only-{b}={only_b} "
              f"neither={len(keys) - both - only_a - only_b} (n={len(keys)}) exact McNemar p={p_value:.4f}")
            entry[label] = {"both": both, "only_a": only_a, "only_b": only_b, "p": p_value}
        p("  per session:")
        for session in sessions:
            keys = [key for key in common if key[0] == session]
            if not keys:
                continue
            session_diffs = [A[key]["answer_score"] - B[key]["answer_score"] for key in keys]
            only_a = sum(A[key]["answer_score"] >= 4 and B[key]["answer_score"] < 4 for key in keys)
            only_b = sum(B[key]["answer_score"] >= 4 and A[key]["answer_score"] < 4 for key in keys)
            p(f"    {session}: n={len(keys)} mean diff={f(mean(session_diffs), 3)} "
              f"only-{a}={only_a} only-{b}={only_b} p={st.sign_test_p(only_a, only_b):.4f}")
            entry.setdefault("per_session", {})[session] = {
                "n": len(keys), "mean_diff": mean(session_diffs), "only_a": only_a, "only_b": only_b}
        res["pairs"][f"{a}__{b}"] = entry

    p("\nsame-direction check across the two contexts of each subset (RAG vs Episodic)")
    primary = ("rag", "episodic") if "rag" in compared and "episodic" in compared else tuple(compared[:2])
    if len(primary) < 2:
        p("  n/a: fewer than two strategies with runs")
    else:
        a, b = primary
        for subset in SUBSETS:
            entries = []
            for length in LENGTHS:
                A = {_key(row): row for row in rows if row["strategy"] == a
                     and row["subset"] == subset and row["context_len"] == length}
                B = {_key(row): row for row in rows if row["strategy"] == b
                     and row["subset"] == subset and row["context_len"] == length}
                common = sorted(key for key in set(A) & set(B)
                                if A[key]["answer_score"] is not None and B[key]["answer_score"] is not None)
                if not common:
                    entries.append((length, None, None))
                    continue
                score_diff = mean([A[key]["answer_score"] - B[key]["answer_score"] for key in common])
                success_diff = mean([int(bool(A[key]["success"])) - int(bool(B[key]["success"])) for key in common])
                entries.append((length, score_diff, success_diff))
            signs = [_sign(entry[1]) for entry in entries if entry[1] is not None]
            same = len(set(signs)) == 1 and 0 not in signs if len(signs) > 1 else None
            detail = "; ".join(f"{length}: score diff {f(score, 3)}, success diff {f(success, 3)}"
                               for length, score, success in entries if score is not None)
            p(f"  {subset}: {detail or 'n/a'}; same direction: "
              f"{'yes' if same else 'no' if same is False else 'n/a'}")


def _evidence(rows, compared, sessions, p, res, evidence):
    p("\n== D. EVIDENCE AND CONFLICT HANDLING ==")
    p("gold_in_context is the literal string check; target_fact_retrieved is the question-relevant/current fact. "
      "stale_in_context is an outdated fact retrieved without the target current fact (single-hop determined conflicts only).")
    if evidence == "deterministic" or not any(row.get("ctx_class") is not None for row in rows):
        p("answer-only or deterministic evidence: judge ctx_class is absent; use gold_in_context / "
          "target_fact_retrieved / stale_in_context as the evidence signal.")
    headers = ["session", "strategy", "n", "gold_in_context", "gold_fact", "target fact", "stale",
               "coverage trivial", "distinct sets", "distinct seq", "jaccard",
               "ctx answerable/partial/not", "gold_in_context vs ctx agreement"]
    table_rows = []
    for session in sessions:
        for strategy in compared:
            sub = [row for row in rows if row["session"] == session and row["strategy"] == strategy]
            if not sub:
                continue
            summary = mdiag.summarize(sub)
            target = [row for row in sub if row.get("target_fact_retrieved") is not None]
            stale = [row for row in sub if row.get("stale_in_context") is not None]
            ctx = [row for row in sub if row.get("ctx_class") is not None]
            ctx_rates = "/".join(f(mean(int(row["ctx_class"] == cls) for row in ctx)) if ctx else "n/a"
                                 for cls in ("answerable", "partial", "not_answerable"))
            gold_vs_ctx = [row for row in ctx if row.get("gold_in_context") is not None]
            both = sum(row["gold_in_context"] and row["ctx_class"] == "answerable" for row in gold_vs_ctx)
            neither = sum((not row["gold_in_context"]) and row["ctx_class"] != "answerable" for row in gold_vs_ctx)
            agreement = (both + neither) / len(gold_vs_ctx) if gold_vs_ctx else None
            table_rows.append([
                session, strategy, len(sub),
                f(mean(int(bool(row["gold_in_context"])) for row in sub)),
                f(mean(int(bool(row["gold_fact_retrieved"])) for row in sub))
                if any(row.get("gold_fact_retrieved") is not None for row in sub) else "n/a",
                f(mean(int(bool(row["target_fact_retrieved"])) for row in target)) if target else "n/a",
                f(mean(int(bool(row["stale_in_context"])) for row in stale)) if stale else "n/a",
                f(mean(int(bool(row["coverage_trivial"])) for row in sub if row.get("coverage_trivial") is not None))
                if any(row.get("coverage_trivial") is not None for row in sub) else "n/a",
                summary["distinct_retrieved_sets"], summary["distinct_retrieved_sequences"],
                f(summary["mean_jaccard"]), ctx_rates, f(agreement),
            ])
    p("\n".join(table(headers, table_rows)))

    p("\nanswer score by coverage (judge score; n)")
    for strategy in compared:
        sub = [row for row in rows if row["strategy"] == strategy and row["answer_score"] is not None]
        for flag in (True, False):
            gc = [row for row in sub if bool(row["gold_in_context"]) is flag]
            target = [row for row in sub if row.get("target_fact_retrieved") is flag]
            p(f"  {strategy} gold_in_context={flag}: {f(mean(row['answer_score'] for row in gc))} (n={len(gc)}) | "
              f"target_fact_retrieved={flag}: "
              f"{f(mean(row['answer_score'] for row in target)) if target else 'n/a'} (n={len(target)})")

    p("\nanswer_status breakdown (deterministic)")
    for strategy in compared:
        sub = [row for row in rows if row["strategy"] == strategy]
        counts = Counter(row.get("answer_status") or "unknown" for row in sub)
        p(f"  {strategy}: " + ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))

    p("\njudge uses_outdated_fact vs deterministic answer_status (judged rows)")
    for strategy in compared:
        sub = [row for row in rows if row["strategy"] == strategy and row["uses_outdated"] is not None]
        p(f"  {strategy}:")
        for status in ("current", "outdated", "both", "neither"):
            part = [row for row in sub if row.get("answer_status") == status]
            p(f"    {status}: judge flag true {sum(row['uses_outdated'] is True for row in part)} / "
              f"false {sum(row['uses_outdated'] is False for row in part)}")

    p("\n6k session isolates the reader (coverage is trivial); 32k also depends on retrieval")
    for length in LENGTHS:
        for strategy in compared:
            sub = [row for row in rows if row["strategy"] == strategy and row["context_len"] == length]
            if not sub:
                continue
            target = [row for row in sub if row.get("target_fact_retrieved") is not None]
            p(f"  {length} {strategy}: target fact retrieved "
              f"{f(mean(int(bool(row['target_fact_retrieved'])) for row in target)) if target else 'n/a'} "
              f"(n={len(target)}); mean judge score by target: " +
              ", ".join(f"{flag}={f(mean(row['answer_score'] for row in target if bool(row['target_fact_retrieved']) is flag))}"
                        for flag in (True, False)))
    p("\nretrieval-set diversity: distinct_sets counts unordered chunk sets; distinct_seq counts rank-ordered sequences "
      "(the observed 99/76 number is the latter).")


def _taxonomy(rows, compared, p, res, evidence):
    p("\n== E. FAILURE TAXONOMY (count (share); n in rows) ==")
    p("format_failure takes precedence; no_answer/empty answers are counted under evidence_missing_abstained; "
      "partial answers are a separate column.")
    p(f"evidence mode: {evidence}" + (" (deterministic gold_in_context/target_fact_retrieved)"
                                      if evidence == "deterministic" else ""))
    groups = {strategy: [row for row in rows if row["strategy"] == strategy] for strategy in compared}
    for subset in SUBSETS:
        for length in LENGTHS:
            group = [row for row in rows if row["subset"] == subset and row["context_len"] == length]
            if group:
                groups[f"{subset}/{length}"] = group
    headers = ["group", "n"] + CLASSES + ["of which outdated", "of which other wrong", "partial answers"]
    table_rows = []
    for label, group in groups.items():
        if not group:
            continue
        counts = Counter(classify(row, evidence) for row in group)
        wrong = [row for row in group if classify(row, evidence) == "evidence_present_wrong"]
        outdated = sum(_outdated_wrong(row) for row in wrong)
        table_rows.append([
            label, len(group)] + [f"{counts[cls]} ({f(mean(int(classify(row, evidence) == cls) for row in group))})"
                                  for cls in CLASSES] +
            [f"{outdated} ({f(outdated / len(wrong) if wrong else None)})",
             f"{len(wrong) - outdated} ({f((len(wrong) - outdated) / len(wrong) if wrong else None)})",
             sum(row.get("answer_class") == "partial" for row in group)])
    p("\n".join(table(headers, table_rows)))
    for strategy in compared:
        group = [row for row in rows if row["strategy"] == strategy]
        cwe = sum(classify(row, evidence) == "correct_without_evidence" for row in group)
        if cwe:
            p(f"FLAG: {strategy} has {cwe} correct_without_evidence questions (should be near zero).")
    res["taxonomy"] = {strategy: dict(Counter(classify(row, evidence) for row in rows if row["strategy"] == strategy))
                       for strategy in compared}


def _efficiency(rows, run_meta, compared, p, res):
    p("\n== F. EFFICIENCY ==")
    p("caveat: " + RUN_CAVEAT)
    for strategy in compared:
        metas = [meta for meta in run_meta if meta["strategy"] == strategy]
        sub = [row for row in rows if row["strategy"] == strategy]
        ingest = [value for meta in metas for value in meta["ingest_ms"] if value is not None]
        p(f"\n[{strategy}]")
        p(f"  ingest write ms/chunk median {f(pct(ingest, .5), 1)} p95 {f(pct(ingest, .95), 1)} "
          f"(n={len(ingest)}; chunks/session mean {f(mean(meta['n_ingest'] for meta in metas), 1)})")
        p(f"  retrieval ms median {f(pct([row['ret_ms'] for row in sub], .5), 1)} "
          f"p95 {f(pct([row['ret_ms'] for row in sub], .95), 1)} | "
          f"generation ms median {f(pct([row['gen_ms'] for row in sub], .5), 1)} "
          f"p95 {f(pct([row['gen_ms'] for row in sub], .95), 1)} | "
          f"query total median {f(pct([row['total_ms'] for row in sub], .5), 1)}")
        p(f"  prompt tokens mean {f(mean(row['prompt_tokens'] for row in sub), 0)} "
          f"min {f(min((row['prompt_tokens'] for row in sub if row['prompt_tokens'] is not None), default=None), 0)} "
          f"max {f(max((row['prompt_tokens'] for row in sub if row['prompt_tokens'] is not None), default=None), 0)} | "
          f"completion tokens mean {f(mean(row['completion_tokens'] for row in sub), 1)}")
        for length in LENGTHS:
            token_values = [row["prompt_tokens"] for row in sub if row["context_len"] == length]
            if token_values:
                p(f"    prompt tokens at {length}: mean {f(mean(token_values), 0)}")
        memory = (f"state tokens mean {f(mean(x for meta in metas for x in meta['state_tokens']), 0)}"
                  if strategy == "mem1" else f"memories per session mean {f(mean(meta['n_writes'] for meta in metas), 1)}")
        p(f"  memory size: {memory}; reflections {sum(meta['n_reflections'] for meta in metas)}; "
          f"LLM calls per session mean {f(mean(meta['n_query'] for meta in metas), 1)}")


def _strategy_specific(rows, run_meta, compared, p, res):
    p("\n== G. STRATEGY-SPECIFIC ==")
    if "episodic" in compared:
        metas = [meta for meta in run_meta if meta["strategy"] == "episodic"]
        importance = [value for meta in metas for value in meta["importance"]]
        rules = sorted({rule for meta in metas for rule in meta["importance_rule"]})
        p(f"[episodic] importance mean {f(mean(importance))} sd {f(statistics.pstdev(importance) if importance else None)} "
          f"(n={len(importance)}); rule {', '.join(rules) or 'n/a'}; reflections "
          f"{sum(meta['n_reflections'] for meta in metas)}")
        target = [row for row in rows if row["strategy"] == "episodic" and row.get("target_fact_retrieved") is not None]
        rag_target = [row for row in rows if row["strategy"] == "rag" and row.get("target_fact_retrieved") is not None]
        p(f"  target current fact retrieved: episodic {f(mean(int(bool(row['target_fact_retrieved'])) for row in target))} "
          f"(n={len(target)}) vs rag {f(mean(int(bool(row['target_fact_retrieved'])) for row in rag_target))} "
          f"(n={len(rag_target)})")
        gold_importance, other_importance = [], []
        for meta in metas:
            by_chunk = meta["importance_by_chunk"]
            for row in rows:
                if row["session"] != meta["session"] or row["strategy"] != "episodic":
                    continue
                gold_chunks = set(row.get("gold_chunk") or [])
                gold_values = [by_chunk[c] for c in gold_chunks if c in by_chunk]
                other_values = [by_chunk[c] for c in (row.get("retrieved_chunks") or [])
                                if c not in gold_chunks and c in by_chunk]
                if gold_values:
                    gold_importance.append(mean(gold_values))
                if other_values:
                    other_importance.append(mean(other_values))
        p(f"  importance per question: target chunk(s) mean {f(mean(gold_importance))} (n={len(gold_importance)} rows) vs "
          f"retrieved non-target chunks mean {f(mean(other_importance))} (n={len(other_importance)} rows)")
    else:
        p("[episodic] n/a: no run")

    if "rag" in compared:
        rag = [row for row in rows if row["strategy"] == "rag" and row.get("gold_chunk_score") is not None]
        p(f"[rag] gold-chunk retrieval score mean {f(mean(row['gold_chunk_score'] for row in rag))} (n={len(rag)}); "
          f"target fact retrieved rate "
          f"{f(mean(int(bool(row['target_fact_retrieved'])) for row in rows if row['strategy'] == 'rag' and row.get('target_fact_retrieved') is not None))}")
    else:
        p("[rag] n/a: no run")

    if "mem1" in compared:
        metas = [meta for meta in run_meta if meta["strategy"] == "mem1"]
        sub = [row for row in rows if row["strategy"] == "mem1"]
        query_format = [row["format_ok"] for row in sub if row["format_ok"] is not None]
        write_format = [value for meta in metas for value in meta["format_ok_writes"]]
        state_tokens = [value for meta in metas for value in meta["state_tokens"]]
        ctx = [row for row in sub if row["ctx_score"] is not None]
        p(f"[mem1] format_ok queries {f(mean(int(bool(x)) for x in query_format))} (n={len(query_format)}) "
          f"ingest {f(mean(int(bool(x)) for x in write_format))} (n={len(write_format)}); "
          f"state tokens mean {f(mean(state_tokens), 0)}; ctx_score on the state {f(mean(row['ctx_score'] for row in ctx))} "
          f"(n={len(ctx)}; a 512-token state cannot hold about 2,300 facts, so large loss is expected by design)")
    else:
        p("[mem1] n/a: no run")


def _review(rows, p, res, topn):
    p(f"\n== H. REVIEW LISTS (top {topn} for disagreements; all serial-rule violations) ==")

    def line(row, extra=""):
        return (f"- {row['strategy']} {row['session']} {row['turn_id']} judge={row['answer_score']} "
                f"lexical={row['substring_exact_match']} gold_in_context={row['gold_in_context']} "
                f"target={row.get('target_fact_retrieved')} stale={row.get('stale_in_context')} "
                f"status={row.get('answer_status')} conflict={row.get('conflict_status')}{extra} | "
                f"Q: {row['question']} | gold: {row['gold']} | outdated: {row.get('outdated_values')} | "
                f"answer: {row['answer']} | reason: {row.get('answer_reason')}")

    disagreements = [row for row in rows if row["answer_score"] is not None
                     and row["substring_exact_match"] is not None
                     and ((row["answer_score"] >= 4 and not row["substring_exact_match"])
                          or (row["answer_score"] <= 1 and row["substring_exact_match"]))]
    disagreements.sort(key=lambda row: -abs(row["answer_score"] - 5 * int(bool(row["substring_exact_match"]))))
    p("-- judge vs mab_match_v1 substring --")
    p("\n".join(line(row) for row in disagreements[:topn]) or "(none)")

    context_disagreements = [row for row in rows if row.get("ctx_class") is not None
                             and ((row["gold_in_context"] and row["ctx_class"] != "answerable")
                                  or (not row["gold_in_context"] and row["ctx_class"] == "answerable"))]
    p("-- gold_in_context vs judged context support --")
    p("\n".join(line(row) for row in context_disagreements[:topn]) or "(none)")

    outdated = [row for row in rows if row.get("conflict_status") == "determined"
                and row.get("answer_status") in ("outdated", "both")]
    p(f"-- all answers matching an older parsed value (outdated/both): {len(outdated)} --")
    p("\n".join(line(row) for row in outdated) or "(none)")

    candidates = [row for row in rows if row.get("conflict_status") == "determined"
                  and row.get("answer_status") == "neither"]
    p(f"-- unmatched answers (neither gold nor a parsed older value; possible real-world values, review only): "
      f"{len(candidates)} (top {topn} shown; the CSV has all) --")
    p("\n".join(line(row) for row in candidates[:topn]) or "(none)")

    serial = [row for row in rows if row.get("serial_rule_ok") is False]
    p(f"-- serial-number rule violations: {len(serial)} --")
    p("\n".join(line(row) for row in serial) or "(none)")

    res["disagreements"] = {
        "judge_vs_lexical": len(disagreements),
        "gold_in_context_vs_ctx": len(context_disagreements),
        "outdated_answers": len(outdated),
        "unmatched_answers": len(candidates),
        "serial_rule_violations": len(serial),
    }


# --------------------------------------------------------------------------- analysis

def analyze(rows, run_meta, compared, excluded, out_of_scope, judge_info, requested, topn, evidence="auto"):
    by = {strategy: [row for row in rows if row["strategy"] == strategy] for strategy in compared}
    sessions = sorted({row["session"] for row in rows})
    contexts = sorted({row["context_group_id"] for row in rows if row.get("context_group_id")})
    out: list[str] = []
    p = out.append
    res: dict[str, Any] = {}
    res["evidence"] = evidence
    missing = [strategy for strategy in requested if strategy not in compared]

    p("== MemoryAgentBench judged analysis ==")
    p(f"judge: {judge_info.get('judge_model')} revision={judge_info.get('model_revision')} "
      f"quant={judge_info.get('quantization')} prompts={judge_info.get('prompt_version')} "
      f"cutoffs={judge_info.get('cutoffs_version')}")
    p(f"sessions={len(sessions)}; independent contexts={len(contexts)} {contexts}; "
      f"questions={len({(row['session'], row['turn_id']) for row in rows})} per strategy.")
    p("Pooled intervals treat questions as independent; the contexts are shared, so they are optimistic. "
      "Per-session results and the same-direction check carry the weight.")
    p("These scores are NOT comparable to published MemoryAgentBench results (different backbone, 4-bit, restricted subsets).")
    p(f"evidence mode: {evidence}" + (" (deterministic gold_in_context/target_fact_retrieved)"
                                      if evidence == "deterministic" else
                                      " (judge ctx_class when present, deterministic otherwise)" if evidence == "auto"
                                      else " (judge ctx_class)"))
    for strategy in missing:
        p(f"{strategy}: n/a: no run")

    _per_session_block(rows, compared, sessions, p)
    _coverage(rows, compared, excluded, out_of_scope, judge_info, p, res)
    _correctness(rows, compared, p, res)
    _paired(rows, compared, sessions, p, res)
    _evidence(rows, compared, sessions, p, res, evidence)
    _taxonomy(rows, compared, p, res, evidence)
    _efficiency(rows, run_meta, compared, p, res)
    _strategy_specific(rows, run_meta, compared, p, res)
    _review(rows, p, res, topn)
    return out, res


# --------------------------------------------------------------------------- main

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", action="append", required=True, type=Path)
    parser.add_argument("--judge-dir", required=True, type=Path)
    parser.add_argument("--strategies", nargs="+", default=["rag", "episodic", "mem1"])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--evidence", choices=["auto", "judge", "deterministic"], default="auto",
                        help="judge ctx_class when present (auto), always judge, or deterministic evidence")
    args = parser.parse_args(argv)

    out_dir = args.out or args.judge_dir / "analysis"
    lj.assert_outside(out_dir, args.root)
    info_path = args.judge_dir / "run_info.json"
    info = jload(info_path) or jload(next(iter(sorted(args.judge_dir.glob("run_info.shard*.json"))), info_path), {})
    rows, run_meta, compared, excluded, out_of_scope = build(args.root, args.judge_dir, args.strategies)
    if not rows:
        raise SystemExit("no evaluated MemoryAgentBench runs in scope")
    lines, result = analyze(rows, run_meta, compared, excluded, out_of_scope, info or {}, args.strategies, args.top,
                            args.evidence)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis_mab_judged.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "analysis_mab_judged.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    columns = ["strategy", "session", "subset", "context_len", "seed", "turn_id", "qa_pair_id",
               "question", "gold", "answer", "answer_score", "answer_class", "uses_outdated",
               "skip_reason", "ctx_skip", "ctx_score", "ctx_class", "ctx_supporting_ids",
               "ctx_truncated", "substring_exact_match", "exact_match", "success", "abstained",
               "format_ok", "closed_tag", "prompt_tokens", "completion_tokens",
               "gold_in_context", "gold_fact_retrieved", "target_fact_retrieved",
               "outdated_fact_retrieved", "stale_in_context", "answer_status", "conflict_status",
               "serial_rule_ok", "gold_serials", "gold_fact_serial", "outdated_serials",
               "gold_chunk", "gold_chunk_rank", "gold_chunk_score", "gold_chunk_importance",
               "coverage_trivial", "retrieved_chunks", "retrieved_importance",
               "answer_reason", "ctx_reason", "parse_status", "ret_ms", "gen_ms", "total_ms"]
    with (out_dir / "questions_merged.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
