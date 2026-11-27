"""LoCoMo scoring, following the official task_eval/evaluation.py of snap-research/locomo:

    category 1 (multi-hop)   : gold split on ',' ; mean over gold parts of the best token-F1 vs predicted parts
    category 2,3,4           : stemmed token F1 (category 3 uses only the gold text before the first ';')
    category 5 (adversarial) : 1 if the output contains "no information available" or "not mentioned"

Scoring v2 (strict) adds, on top of the official F1 (kept as `f1_raw`):
    * abstentions ("No information available", ...) score 0 on answerable questions (the official F1
      gives partial credit through shared words such as "no")
    * date answers must match the gold date AND its qualifier ("the week before 6 July" != "6 July"
      != "7 July"); success is no longer a token-overlap accident
    * all other answers: stemmed F1 >= success_f1
    * diagnostics that make the strategies comparable: content_hit (gold tokens present regardless of
      verbosity), abstained, answer length, date_anchor_ok (right date, wrong/missing qualifier),
      and the old lenient verdict (success_lenient) so the inflation stays visible

Normalization: drop commas, lowercase, drop punctuation, drop the words a/an/the/and, fix whitespace.
Stemmer: nltk PorterStemmer when installed (recorded in STEMMER); otherwise tokens are not stemmed
and scores can differ slightly from the official numbers.
"""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any

try:
    from nltk.stem import PorterStemmer
    _ps = PorterStemmer()
    STEMMER = "nltk_porter"
except ImportError:  # pragma: no cover
    _ps = None
    STEMMER = "none"

CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
_PUNCT = set(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the|and)\b")


def normalize_answer(s: str) -> str:
    s = s.replace(",", "").lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", s).split())


def _tokens(s: str) -> list[str]:
    toks = normalize_answer(s).split()
    return [_ps.stem(w) for w in toks] if _ps else toks


def f1_score(prediction: str, ground_truth: str) -> float:
    p, g = _tokens(prediction), _tokens(ground_truth)
    same = sum((Counter(p) & Counter(g)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def f1_multi(prediction: str, ground_truth: str) -> float:
    preds = [x.strip() for x in prediction.split(",")]
    golds = [x.strip() for x in ground_truth.split(",")]
    return sum(max(f1_score(p, g) for p in preds) for g in golds) / len(golds)


_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_OUTPUT = re.compile(r"<output>(.*?)</output>", re.DOTALL | re.IGNORECASE)
_IS_BLOCK = re.compile(r"<IS>.*?</IS>", re.DOTALL)


def extract_answer(response: str) -> str:
    """Pull the answer out of a response. MEM1 replies may carry an <IS> memory block, which must
    never be scored as the answer (it could contain the gold fact without answering the question)."""
    output = _OUTPUT.search(response)
    if output:
        return output.group(1).strip()
    m = _ANSWER.search(response)
    if m:
        return m.group(1).strip()
    if "<answer>" in response.lower():
        return re.split(r"<answer>", response, flags=re.IGNORECASE)[-1].strip()
    return _IS_BLOCK.sub("", response).strip()


SCORING_VERSION = "v2_strict"
_ABSTAIN = re.compile(
    r"no information available|not mentioned|not enough information|(does|do|did) not (contain|mention|provide|say)|"
    r"(doesn't|don't|didn't) (contain|mention|provide|say)|cannot (be )?determine|can't (be )?determine|"
    r"not provided|i (do not|don't) know|unable to (find|determine|answer)|no (relevant )?(mention|record)", re.I)

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], 1)}
_MONTHS.update({"jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
                "oct": 10, "nov": 11, "dec": 12})
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DMY = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MON})\b\.?,?\s*(\d{{4}})?(?!\d)", re.I)
_MDY = re.compile(rf"\b({_MON})\b\.?\s+(\d{{1,2}})(?!\d)(?:st|nd|rd|th)?(?:\s*,?\s*(\d{{4}}))?", re.I)
_MY = re.compile(rf"\b({_MON})\b\.?,?\s+(\d{{4}})\b", re.I)
_Y = re.compile(r"\b(19\d{2}|20\d{2})\b")
_QUAL = {"before", "after", "week", "weeks", "weekend", "weekends", "ago", "last", "next", "since", "until",
         "around", "approximately", "about"}


def parse_dates(text: str) -> list[tuple]:
    """Return (year|None, month|None, day|None) mentions found in text."""
    t, taken, out = text.lower(), [], []

    def free(span):
        return all(span[1] <= a or span[0] >= b for a, b in taken)

    for rx, order in ((_DMY, "dmy"), (_MDY, "mdy"), (_MY, "my")):
        for m in rx.finditer(t):
            if not free(m.span()):
                continue
            g = m.groups()
            if order == "dmy":
                d, mo, y = int(g[0]), _MONTHS[g[1]], g[2]
            elif order == "mdy":
                mo, d, y = _MONTHS[g[0]], int(g[1]), g[2]
            else:
                mo, d, y = _MONTHS[g[0]], None, g[1]
            if d is not None and not 1 <= d <= 31:
                continue
            taken.append(m.span())
            out.append((int(y) if y else None, mo, d))
    for m in _Y.finditer(t):
        if free(m.span()):
            out.append((int(m.group(1)), None, None))
    return out


def _qualifiers(text: str) -> set[str]:
    words = {w.rstrip("s") if w in ("weeks", "weekends") else w for w in re.findall(r"[a-z]+", text.lower())}
    return {w for w in words if w in {q.rstrip("s") if q in ("weeks", "weekends") else q for q in _QUAL}}


def _date_hit(g: tuple, a: tuple) -> bool:
    gy, gm, gd = g
    ay, am, ad = a
    if gd is not None:
        return ad == gd and am == gm and (ay is None or gy is None or ay == gy)
    if gm is not None:
        return am == gm and (gy is None or ay == gy)
    return ay == gy


def date_match(gold: str, answer: str) -> tuple[bool, bool]:
    """(exact, anchor_only): exact = every gold date found in the answer and the same qualifier words;
    anchor_only = the dates match but the qualifier differs (right date, wrong 'week before' etc.)."""
    gd, ad = parse_dates(gold), parse_dates(answer)
    anchor = bool(gd) and all(any(_date_hit(g, a) for a in ad) for g in gd)
    return anchor and _qualifiers(gold) == _qualifiers(answer), anchor


def _is_date_gold(category_id: int, gold: str) -> bool:
    return category_id in (1, 2) and bool(parse_dates(gold)) and len(normalize_answer(gold).split()) <= 8


def _token_recall(prediction: str, ground_truth: str) -> float:
    p, g = Counter(_tokens(prediction)), Counter(_tokens(ground_truth))
    return sum((p & g).values()) / sum(g.values()) if g else 0.0


def is_abstention(answer: str) -> bool:
    return bool(_ABSTAIN.search(answer))


def score_locomo(category_id: int, response: str, gold: Any, success_f1: float = 0.5,
                 content_recall_min: float = 0.7) -> dict[str, Any]:
    answer = extract_answer(response)
    gold = "" if gold is None else str(gold)
    base = {"extracted_answer": answer, "category_id": category_id, "scoring_version": SCORING_VERSION,
            "category": CATEGORY_NAMES.get(category_id, "unknown"), "success_f1_threshold": success_f1,
            "stemmer": STEMMER, "answer_tokens": len(_tokens(answer))}
    if category_id == 5:
        text = (answer + " " + response).lower()
        score = 1.0 if ("no information available" in text or "not mentioned" in text) else 0.0
        return {**base, "gold_used": gold, "f1": score, "f1_raw": score, "success": score == 1.0,
                "success_lenient": score == 1.0, "content_hit": score == 1.0, "abstained": score == 1.0,
                "gold_tokens": 0}
    if category_id == 3:
        gold = gold.split(";")[0].strip()
    f1_raw = f1_multi(answer, gold) if category_id == 1 else f1_score(answer, gold)
    abstained = is_abstention(answer)
    f1 = 0.0 if abstained else f1_raw
    lenient = f1_raw >= success_f1
    date_gold = _is_date_gold(category_id, gold)
    out = {**base, "gold_used": gold, "gold_tokens": len(_tokens(gold)), "abstained": abstained,
           "f1": f1, "f1_raw": f1_raw, "success_lenient": lenient, "date_gold": date_gold}
    if date_gold:
        exact, anchor = (False, False) if abstained else date_match(gold, answer)
        out.update(date_exact=exact, date_anchor_ok=anchor, success=exact, content_hit=anchor)
    else:
        rec = 0.0 if abstained else _token_recall(answer, gold)
        out.update(content_recall=rec, content_hit=rec >= content_recall_min, success=f1 >= success_f1)
    return out
