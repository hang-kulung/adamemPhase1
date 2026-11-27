"""Hand-checked scoring cases for the MAB FactConsolidation metric."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluator.evaluator import evaluate_turn
from evaluator.mab_metrics import SCORING_VERSION, normalize_mab_answer, score_mab
from llm.qwen_wrapper import MockBackend
from schema.task_session import TaskSession, Turn


def _turn(aliases, **metadata) -> Turn:
    return Turn("q0000", "task0", "Question?", expected_answer=aliases[0], role="query",
                category="FC-single-hop", metadata={"metric": "mab_match", "answers": aliases, **metadata})


def test_upstream_normalization_and_alias_match():
    assert normalize_mab_answer("The A Plus!") == "plus"
    turn = _turn([["Portland", "Portland, Oregon"]])
    result = score_mab(turn, "The answer is Portland, Oregon.")
    assert result["success"] is True
    assert result["substring_exact_match"] is True
    assert result["exact_match"] is False
    assert result["matched_alias"] == "Portland"
    assert result["gold_used"] == ["Portland", "Portland, Oregon"]
    assert result["scoring_version"] == SCORING_VERSION


def test_strict_exact_match_pitfall_is_diagnostic_only():
    turn = _turn(["43"])
    result = score_mab(turn, "label: 43")
    assert result["substring_exact_match"] is True
    assert result["success"] is True
    assert result["exact_match"] is False
    assert result["accuracy"] == 1.0


def test_abstention_is_reported_and_does_not_match_answerable_item():
    turn = _turn(["Seattle"])
    result = score_mab(turn, "<IS>Seattle</IS><answer>No information available.</answer>")
    assert result["extracted_answer"] == "No information available."
    assert result["abstained"] is True
    assert result["success"] is False
    assert result["accuracy"] == 0.0


def test_stale_answer_diagnostic_only_when_old_answer_is_supplied():
    turn = _turn(["Nara"], stale_answer="Mira")
    stale = score_mab(turn, "Mira")
    current = score_mab(turn, "Nara")
    absent = score_mab(_turn(["Nara"]), "Mira")
    assert stale["stale_answer"] is True and stale["success"] is False
    assert current["stale_answer"] is False and current["success"] is True
    assert "stale_answer" not in absent


def test_evaluator_dispatch_uses_mab_accuracy_without_judging():
    turn = _turn(["Ottawa"])
    session = TaskSession("mab_fc_sh_6k_r4", "memoryagentbench", "factual_recall", "dense", [turn])
    result = evaluate_turn(session, turn, "Ottawa.", MockBackend())
    assert result.task_success is True
    assert result.answer_accuracy == 1.0
    assert result.judge is None
    assert result.details["category"] == "FC-single-hop"
    assert result.details["success_lenient"] is True
    assert result.details["content_hit"] is True


if __name__ == "__main__":
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print("ok  ", test.__name__)
    print("all MAB metric checks passed")
