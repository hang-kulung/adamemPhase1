"""
Comparison engine (plan §21). Runs after all three strategies complete the
SAME session. Never influences the agents themselves — pure post-hoc analysis.
"""
from __future__ import annotations

from typing import Any


def compare_strategies(session_id: str, results_by_strategy: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """results_by_strategy: {"rag": {"task_success": bool, "answer_accuracy": float}, ...}"""
    def sort_key(strategy: str) -> tuple[float, float]:
        r = results_by_strategy[strategy]
        return (float(r["task_success"]), float(r["answer_accuracy"]))

    winner = max(results_by_strategy.keys(), key=sort_key)

    return {
        "session_id": session_id,
        **{s: results_by_strategy[s] for s in results_by_strategy},
        "winner": winner,
        "winner_rule": "task_success_then_accuracy",
    }
