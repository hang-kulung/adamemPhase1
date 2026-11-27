"""Upstream-compatible scoring for MemoryAgentBench FactConsolidation tasks."""
from __future__ import annotations

import re
import string
from typing import Any

from evaluator.locomo_metrics import extract_answer, is_abstention
from schema.task_session import Turn

SCORING_VERSION = "mab_match_v1"
_PUNCTUATION = set(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_mab_answer(text: str) -> str:
    """Match the upstream normalization: lowercase, ASCII punctuation/articles out, spaces fixed."""
    text = str(text).lower()
    text = "".join(char for char in text if char not in _PUNCTUATION)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def _string_values(value: Any) -> list[str]:
    """Flatten MAB's nested answer aliases into strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [item for child in value for item in _string_values(child)]
    return [str(value)]


def _matches_any(normalized_prediction: str, aliases: list[str], *, exact: bool) -> str | None:
    if not exact:
        # Prefer a full alias match when the response also contains a shorter alias.
        for alias in aliases:
            normalized_alias = normalize_mab_answer(alias)
            if normalized_alias and normalized_prediction == normalized_alias:
                return alias
    for alias in aliases:
        normalized_alias = normalize_mab_answer(alias)
        if not normalized_alias:
            continue
        matched = (normalized_prediction == normalized_alias if exact
                   else normalized_alias in normalized_prediction)
        if matched:
            return alias
    return None


def score_mab(turn: Turn, response: str) -> dict[str, Any]:
    """Score an MAB query with substring exact match as the primary task metric.

    Upstream's strict exact match is retained as a diagnostic. FC answer aliases are
    evaluated independently, with a match against any alias counting as correct.
    """
    answer = extract_answer(response)
    aliases = _string_values(turn.metadata.get("answers"))
    if not aliases:
        aliases = _string_values(turn.expected_answer)
    if not aliases:
        raise ValueError(f"MAB turn {turn.turn_id} has no answer aliases")

    normalized_prediction = normalize_mab_answer(answer)
    substring_alias = _matches_any(normalized_prediction, aliases, exact=False)
    exact_alias = _matches_any(normalized_prediction, aliases, exact=True)
    success = substring_alias is not None
    abstained = is_abstention(answer)
    details: dict[str, Any] = {
        "extracted_answer": answer,
        "gold_used": aliases,
        "matched_alias": substring_alias,
        "substring_exact_match": success,
        "exact_match": exact_alias is not None,
        "accuracy": 1.0 if success else 0.0,
        "success": success,
        # FC has no separate lenient threshold; this mirrors its primary verdict.
        "success_lenient": success,
        "content_hit": success,
        "abstained": abstained,
        "answer_tokens": len(normalized_prediction.split()),
        "category": turn.category or turn.metadata.get("subset", "unknown"),
        "scoring_version": SCORING_VERSION,
    }

    stale_aliases = _string_values(turn.metadata.get("stale_answer"))
    if not stale_aliases:
        stale_aliases = _string_values(turn.metadata.get("pre_edit_answer"))
    if stale_aliases:
        details["stale_answer"] = (
            _matches_any(normalized_prediction, stale_aliases, exact=False) is not None
            and not success
        )
    return details
