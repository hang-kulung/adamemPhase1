"""Hybrid deterministic and LLM-judge scoring for AdaMem tasks."""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Optional

from llm.qwen_wrapper import LLMBackend
from schema.task_session import Turn

_ARTICLES = {"a", "an", "the"}
JUDGE_DEFERRED = "deferred"   # evaluation.judge_model value: skip the LLM judge during the run
_JUDGE_PROMPT = """Judge the answer to this memory benchmark task.
Return only a JSON object with exactly these fields:
{{"correct": true or false, "score": number from 0 to 1, "brief_reason": "..."}}

Task category: {category}
Question: {question}
Agent answer: {answer}
Full expected answer: {expected_answer}
Acceptable short answers: {expected_short}
Expected reasoning (judge context only): {expected_reasoning}

Judge semantic correctness, not wording. Accept concise answers that convey the required fact.
For irrelevant_memory_rejection, mark correct only if the answer says the requested information
was unavailable or unspecified; plausible unsupported guesses are incorrect.
"""


def normalize_deterministic(text: str) -> str:
    text = unicodedata.normalize("NFKC", text.lower())
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    words = [w for w in text.split() if w not in _ARTICLES]
    return " ".join(words)


def deterministic_match(response: str, expected: Any, expected_short: Any = None) -> tuple[bool, list[str]]:
    candidates = expected_short if isinstance(expected_short, list) and expected_short else [expected]
    normalized = normalize_deterministic(response)
    choices = [normalize_deterministic(str(x)) for x in candidates if x is not None]
    return normalized in choices, choices


def _answer_text(response: str) -> str:
    m = re.search(r"<output>(.*?)</output>", response, flags=re.I | re.S)
    if m:
        return m.group(1).strip()
    m = re.search(r"<answer>(.*?)</answer>", response, flags=re.I | re.S)
    if m:
        return m.group(1).strip()
    return re.sub(r"<IS>.*?</IS>", "", response, flags=re.I | re.S).strip()


def _parse_judge(raw: str) -> tuple[bool, float, str, Optional[str]]:
    candidate = raw.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.I)
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", candidate, flags=re.S)
        try:
            obj = json.loads(match.group(0)) if match else None
        except json.JSONDecodeError:
            obj = None
    if not isinstance(obj, dict) or not isinstance(obj.get("correct"), bool):
        return False, 0.0, "Judge response was not valid structured JSON.", "invalid_judge_json"
    try:
        score = float(obj["score"])
    except (KeyError, TypeError, ValueError):
        return False, 0.0, "Judge JSON did not contain a numeric score.", "invalid_judge_score"
    if not 0.0 <= score <= 1.0:
        return False, 0.0, "Judge score was outside [0, 1].", "invalid_judge_score"
    return obj["correct"], score, str(obj.get("brief_reason", "")), None


def score_adamem(turn: Turn, response: str, llm: LLMBackend,
                 judge_model: str) -> dict[str, Any]:
    md = turn.metadata
    answer = _answer_text(response)
    deterministic, variants = deterministic_match(
        answer, turn.expected_answer, md.get("expected_answer_short"))
    prompt = _JUDGE_PROMPT.format(
        category=md.get("memory_category", turn.category or "unknown"),
        question=turn.observation,
        answer=answer,
        expected_answer=turn.expected_answer,
        expected_short=json.dumps(md.get("expected_answer_short") or []),
        expected_reasoning=md.get("expected_reasoning") or "not supplied",
    )
    if judge_model == JUDGE_DEFERRED:
        # No judge during the run (evaluation.judge_model: deferred). The saved success is the
        # deterministic match only, marked provisional; a later judge pass replaces it.
        correct, score, reason, error = deterministic, float(deterministic), "judge deferred", None
        judge = {"model": None, "deferred": True, "prompt": prompt}
    else:
        raw = llm.generate(prompt, max_new_tokens=160, temperature=0.0).response.strip()
        correct, score, reason, error = _parse_judge(raw)
        judge = {"model": judge_model, "prompt": prompt, "raw_response": raw,
                 "correct": correct, "score": score, "brief_reason": reason}
        if error:
            judge["parse_error"] = error
    return {
        "task_success": correct,
        "answer_accuracy": score,
        "judge": judge,
        "details": {
            "scoring_version": "adamem_hybrid_v1",
            "extracted_answer": answer,
            "deterministic_correct": deterministic,
            "deterministic_normalized_candidates": variants,
            "judge_correct": correct,
            "judge_score": score,
            "judge_parse_error": error,
            "judge_model": judge_model,
            "judge_deferred": judge_model == JUDGE_DEFERRED,
            "memory_category": md.get("memory_category"),
            "difficulty": md.get("difficulty"),
        },
    }
