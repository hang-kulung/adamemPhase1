"""Deterministic diagnostic proxy metrics for AMA-Bench open-ended answers.

These lexical metrics are not the official AMA-Bench LLM-judge score. They are
reproducible, inexpensive signals for pilot runs and must be reported by AMA type.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from evaluator.locomo_metrics import extract_answer, is_abstention, normalize_answer

SCORING_VERSION = "ama_proxy_v1"
_WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90, "hundred": 100, "thousand": 1000,
}
_NUMBER_WORD_PATTERN = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)"
    r"(?:[ -]+(?:and[ -]+)?(?:zero|one|two|three|four|five|six|seven|eight|nine|"
    r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
    r"nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand))*\b"
)
_DIGIT_PATTERN = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w.])")
_ONLY_NUMBER_WORDS = re.compile(
    r"^(?:(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|and)\s*)+$"
)


def _parse_number_words(text: str) -> float:
    total = current = 0
    for word in re.findall(r"[a-z]+", text.lower()):
        if word == "and":
            continue
        value = _WORD_NUMBERS[word]
        if value == 100:
            current = max(current, 1) * value
        elif value == 1000:
            total += max(current, 1) * value
            current = 0
        else:
            current += value
    return float(total + current)


def extract_numbers(text: str) -> list[float]:
    """Extract digit and common English number forms in textual order."""
    matches: list[tuple[int, int, float]] = []
    for match in _DIGIT_PATTERN.finditer(text):
        raw = match.group().replace(",", "")
        percent = raw.endswith("%")
        if percent:
            raw = raw[:-1]
        try:
            value = float(raw)
        except ValueError:
            continue
        matches.append((match.start(), match.end(), value / 100 if percent else value))
    for match in _NUMBER_WORD_PATTERN.finditer(text.lower()):
        # Do not count a number-word substring inside an already matched digit span.
        if any(match.start() < end and start < match.end() for start, end, _ in matches):
            continue
        matches.append((match.start(), match.end(), _parse_number_words(match.group())))
    return [value for _, _, value in sorted(matches)]


def _is_numeric_gold(gold: str, numbers: list[float]) -> bool:
    normalized = normalize_answer(gold)
    return bool(numbers) and (
        normalized.replace(" ", "").replace("%", "").replace("$", "").replace("€", "").replace("£", "").isdigit()
        or bool(_ONLY_NUMBER_WORDS.fullmatch(normalized))
    )


def _contains_phrase(prediction: str, gold: str) -> bool:
    if not gold:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(gold)}(?!\w)", prediction))


def score_ama(response: str, gold: Any, ama_type: str | None = None) -> dict[str, Any]:
    """Score one response with `ama_proxy_v1`; no model or network calls are made.

    Headline proxy success is numeric equivalence for standalone numeric golds,
    otherwise token F1 >= 0.5, with normalized phrase containment as an additional
    pass condition only for golds of at most five tokens. Types B and D are free
    text reasoning tasks, so their lexical scores are especially weak proxies.
    """
    answer = extract_answer(str(response))
    expected = "" if gold is None else str(gold)
    pred_norm, gold_norm = normalize_answer(answer), normalize_answer(expected)
    pred_tokens, gold_tokens = pred_norm.split(), gold_norm.split()
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    token_f1 = (2 * overlap / (len(pred_tokens) + len(gold_tokens))
                if pred_tokens and gold_tokens else float(not pred_tokens and not gold_tokens))
    exact = pred_norm == gold_norm
    contains_gold = _contains_phrase(pred_norm, gold_norm)
    abstained = is_abstention(answer)
    gold_numbers, predicted_numbers = extract_numbers(expected), extract_numbers(answer)
    numeric_match: bool | None = None
    if gold_numbers:
        predicted_counts = Counter(predicted_numbers)
        gold_counts = Counter(gold_numbers)
        numeric_match = all(predicted_counts[value] >= count for value, count in gold_counts.items())
    numeric_gold = _is_numeric_gold(expected, gold_numbers)

    if numeric_gold:
        success = bool(numeric_match)
        lenient = success or token_f1 >= 0.5
    else:
        success = token_f1 >= 0.5 or (len(gold_tokens) <= 5 and contains_gold)
        lenient = token_f1 >= 0.5 or contains_gold
    if not gold_tokens:
        success = lenient = False
    if abstained:
        success = lenient = False

    content_hit = contains_gold or (numeric_match is True)
    return {
        "extracted_answer": answer,
        "gold_used": expected,
        "success": success,
        "success_lenient": lenient,
        "content_hit": content_hit,
        "exact": exact,
        "contains_gold": contains_gold,
        "token_f1": token_f1,
        "f1": token_f1,
        "numeric_match": numeric_match,
        "gold_numeric": numeric_gold,
        "abstained": abstained,
        "answer_tokens": len(pred_tokens),
        "gold_tokens": len(gold_tokens),
        "ama_type": ama_type,
        "proxy_scope": "lexical_proxy_limited_for_causal_and_abstraction" if ama_type in {"B", "D"}
                       else "lexical_proxy_not_official_judge_score",
        "scoring_version": SCORING_VERSION,
    }
