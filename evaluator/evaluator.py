"""
Evaluation layer — kept fully separate from agent implementations (plan §20).
Each benchmark's ground-truth format maps onto exact_match or llm_judge.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llm.qwen_wrapper import LLMBackend
from schema.task_session import TaskSession


@dataclass
class EvalResult:
    task_success: bool
    answer_accuracy: float
    judge: dict[str, Any] | None = None


def exact_match(response: str, expected: Any) -> EvalResult:
    normalized_response = str(response).strip().lower()
    normalized_expected = str(expected).strip().lower()
    is_match = normalized_expected in normalized_response
    return EvalResult(task_success=is_match, answer_accuracy=1.0 if is_match else 0.0)


SIMPLE_JUDGE_RUBRIC_TEMPLATE = """You are grading an AI agent's response for correctness and completeness.

User request: {request}
Expected answer requirements: {requirements}
Agent's final response: {response}

Score the response from 0.0 (completely wrong/irrelevant) to 1.0 (fully correct
and complete). Respond with only a number between 0.0 and 1.0, followed by a
one-sentence reason.
"""


def llm_judge(
    llm: LLMBackend,
    request: str,
    requirements: str,
    response: str,
    judge_version: str = "judge_v1_simple",
) -> EvalResult:
    """Simple judge: same backbone model, separate rubric prompt. Documented
    known limitation (self-judging bias) — scale to a separate/stronger judge
    model before drawing strong conclusions from implicit-reward results.
    See configs/phase1_pilot.yaml -> judge.known_limitation.
    """
    prompt = SIMPLE_JUDGE_RUBRIC_TEMPLATE.format(request=request, requirements=requirements, response=response)
    gen = llm.generate(prompt, max_new_tokens=100, temperature=0.0)
    raw = gen.response.strip()

    score = _parse_score(raw)
    judge_record = {
        "prompt": prompt,
        "rubric_template": "judge_v1_simple",
        "raw_response": raw,
        "parsed_score": score,
        "judge_model": "same_as_backbone",
        "judge_version": judge_version,
    }
    return EvalResult(task_success=score >= 0.5, answer_accuracy=score, judge=judge_record)


def _parse_score(raw: str) -> float:
    import re

    match = re.search(r"(\d\.\d+|\d)", raw)
    if not match:
        return 0.0
    try:
        return max(0.0, min(1.0, float(match.group(1))))
    except ValueError:
        return 0.0


def evaluate_turn(session: TaskSession, turn_id: str, response: str, llm: LLMBackend) -> EvalResult:
    turn = next(t for t in session.turns if t.turn_id == turn_id)
    if session.reward_type == "dense" and turn.expected_answer is not None:
        return exact_match(response, turn.expected_answer)
    if session.reward_type in ("sparse", "implicit"):
        requirements = str(turn.metadata.get("requirements", turn.expected_answer or "N/A"))
        return llm_judge(llm, request=turn.observation, requirements=requirements, response=response)
    # No expected answer available — cannot evaluate this turn.
    return EvalResult(task_success=False, answer_accuracy=0.0, judge={"note": "no_ground_truth_available"})


def retrieval_metrics(retrieved_ids: list[str], gold_evidence_ids: list[str]) -> dict[str, float]:
    if not gold_evidence_ids:
        return {"precision": None, "recall": None, "mrr": None}
    retrieved_set = set(retrieved_ids)
    gold_set = set(gold_evidence_ids)
    hits = retrieved_set & gold_set
    precision = len(hits) / len(retrieved_set) if retrieved_set else 0.0
    recall = len(hits) / len(gold_set) if gold_set else 0.0
    mrr = 0.0
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in gold_set:
            mrr = 1.0 / rank
            break
    return {"precision": precision, "recall": recall, "mrr": mrr}


def efficiency_metrics(timings: dict[str, Any]) -> dict[str, float]:
    per_turn = timings.get("per_turn", [])
    return {
        "total_ms": timings.get("total_ms", 0.0),
        "num_turns": len(per_turn),
        "avg_turn_ms": (sum(t.get("total_turn_ms", 0.0) for t in per_turn) / len(per_turn)) if per_turn else 0.0,
    }


def memory_metrics(memory_state_snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    if not memory_state_snapshots:
        return {}
    final = memory_state_snapshots[-1]
    return {"final_state": final}
