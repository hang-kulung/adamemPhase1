"""Evaluation layer, separate from the agents. evaluate_turn dispatches on turn.metadata["metric"]."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from evaluator.locomo_metrics import score_locomo
from evaluator.adamem_metrics import score_adamem
from evaluator.ama_metrics import score_ama
from evaluator.mab_metrics import score_mab
from llm.qwen_wrapper import LLMBackend
from schema.task_session import TaskSession, Turn


@dataclass
class EvalResult:
    task_success: bool
    answer_accuracy: float
    judge: Optional[dict[str, Any]] = None
    details: Optional[dict[str, Any]] = None


def exact_match(response: str, expected: Any) -> EvalResult:
    ok = str(expected).strip().lower() in str(response).strip().lower()
    return EvalResult(ok, 1.0 if ok else 0.0)


SIMPLE_JUDGE_RUBRIC_TEMPLATE = """You are grading an AI agent's response for correctness and completeness.

User request: {request}
Expected answer requirements: {requirements}
Agent's final response: {response}

Score the response from 0.0 (completely wrong/irrelevant) to 1.0 (fully correct
and complete). Respond with only a number between 0.0 and 1.0, followed by a
one-sentence reason.
"""


def _parse_score(raw: str) -> float:
    m = re.search(r"(\d\.\d+|\d)", raw)
    return max(0.0, min(1.0, float(m.group(1)))) if m else 0.0


def llm_judge(llm: LLMBackend, request: str, requirements: str, response: str,
              judge_version: str = "judge_v1_simple") -> EvalResult:
    prompt = SIMPLE_JUDGE_RUBRIC_TEMPLATE.format(request=request, requirements=requirements, response=response)
    raw = llm.generate(prompt, max_new_tokens=100, temperature=0.0).response.strip()
    score = _parse_score(raw)
    return EvalResult(score >= 0.5, score, judge={
        "prompt": prompt, "rubric_template": "judge_v1_simple", "raw_response": raw, "parsed_score": score,
        "judge_model": "same_as_backbone", "judge_version": judge_version})


def evaluate_turn(session: TaskSession, turn: Turn, response: str, llm: LLMBackend,
                  params: Optional[dict[str, Any]] = None) -> EvalResult:
    params = params or {}
    metric = turn.metadata.get("metric")
    if metric == "locomo_f1":
        d = score_locomo(int(turn.metadata["category_id"]), response, turn.expected_answer,
                         params.get("success_f1", 0.5))
        return EvalResult(d["success"], d["f1"], details=d)
    if metric == "adamem_hybrid":
        d = score_adamem(turn, response, llm, params.get("judge_model", "unknown"))
        return EvalResult(d["task_success"], d["answer_accuracy"], judge=d["judge"], details=d["details"])
    if metric == "mab_match":
        d = score_mab(turn, response)
        return EvalResult(d["success"], d["accuracy"], details=d)
    if metric == "ama_match":
        d = score_ama(response, turn.expected_answer, turn.metadata.get("ama_type"))
        return EvalResult(d["success"], d["token_f1"], details=d)
    if turn.expected_answer is not None and session.reward_type == "dense":
        return exact_match(response, turn.expected_answer)
    if "requirements" in turn.metadata:
        return llm_judge(llm, turn.observation, str(turn.metadata["requirements"]), response)
    return EvalResult(False, 0.0, judge={"note": "no_ground_truth_available"})


def retrieval_metrics(retrieved_ids: list[str], gold_ids: list[str]) -> dict[str, Optional[float]]:
    if not gold_ids:
        return {"precision": None, "recall": None, "mrr": None}
    got, gold = set(retrieved_ids), set(gold_ids)
    hits = got & gold
    mrr = next((1.0 / r for r, x in enumerate(retrieved_ids, 1) if x in gold), 0.0)
    return {"precision": len(hits) / len(got) if got else 0.0, "recall": len(hits) / len(gold), "mrr": mrr}


def efficiency_metrics(timings: dict[str, Any]) -> dict[str, float]:
    pt = timings.get("per_turn", [])
    return {"total_ms": timings.get("total_ms", 0.0), "num_turns": len(pt),
            "avg_turn_ms": sum(t.get("total_turn_ms", 0.0) for t in pt) / len(pt) if pt else 0.0}
