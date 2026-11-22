"""Comparison engine: success rate first, mean accuracy as tie-break.

Fixes two problems of the first version: (1) a boolean `rate >= 0.5` made most sessions tie, and
(2) ties silently went to whichever strategy came first (always RAG). Ties are now reported as
winner="tie" with the tied strategies listed, and failed runs are excluded from the contest.
"""
from __future__ import annotations

from typing import Any


def compare_strategies(session_id: str, results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    valid = {s: r for s, r in results.items() if r.get("status", "EVALUATED") == "EVALUATED"}
    failed = sorted(set(results) - set(valid))

    def key(s: str) -> tuple[float, float]:
        r = valid[s]
        rate = r.get("task_success_rate", float(r.get("task_success", 0.0)))
        return (round(float(rate), 9), round(float(r["answer_accuracy"]), 9))

    if len(valid) < 2:
        winner, tied = "invalid", []
    else:
        best = max(key(s) for s in valid)
        tied = [s for s in valid if key(s) == best]
        winner = tied[0] if len(tied) == 1 else "tie"
    return {"session_id": session_id, **results, "winner": winner, "tied": tied, "failed_runs": failed,
            "winner_rule": "task_success_rate_then_mean_accuracy"}
