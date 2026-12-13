"""Deterministic date-resolution diagnostic for LoCoMo temporal answers (no model, standard library only).

resolve_answer_date() turns an answer or gold string into day/week/month/year intervals against the session
date; compare_to_gold() classifies the answer as exact / compatible / incompatible / unresolvable / not_a_date.
Ambiguous expressions are never guessed: they come back as "unresolvable".
Weeks are Monday-Sunday; "the week before D" is the 7 days ending the day before D.
"""
from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta
from typing import Any, Optional

from evaluator.locomo_metrics import _DMY, _MDY, _MONTHS, _MY, _Y, date_match, parse_dates

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_WD = "|".join(_WEEKDAYS)
_NUMS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
_NUM = "|".join(list(_NUMS) + [r"\d+"])

_ANCHORED = re.compile(rf"\b(?:the\s+)?(week|weekend|day|{_WD})\s+(before|after)\b", re.I)
_AGO = re.compile(rf"\b({_NUM})\s+(day|week|month|year)s?\s+ago\b", re.I)
_VAGUE_AGO = re.compile(r"\b(?:a\s+)?(?:few|couple(?:\s+of)?|several|some)\s+(?:day|week|month|year)s?\s+ago\b", re.I)
_SIMPLE = re.compile(r"\b(yesterday|today|tomorrow)\b", re.I)
_LAST_NEXT = re.compile(rf"\b(last|next|this)\s+(week|weekend|month|year|{_WD})\b", re.I)
_FULL_MONTHS = [m for m in _MONTHS if len(m) > 3]
_BARE_MONTH = re.compile(rf"^\W*(?:(?:in|during)\s+)?({'|'.join(_FULL_MONTHS)})\W*$|\b(?:in|during)\s+({'|'.join(_FULL_MONTHS)})\b", re.I)
_VAGUE = re.compile(r"\b(soon|recently|lately|sometime|some\s+time\s+ago|a\s+while\s+ago|long\s+ago|the\s+other\s+day|"
                    rf"at\s+some\s+point|{_WD})\b", re.I)


def _week_start(d: date) -> date:
    return d - timedelta(days=d.weekday())


def _add_months(d: date, n: int) -> date:
    idx = d.year * 12 + d.month - 1 + n
    return date(idx // 12, idx % 12 + 1, 1)


def _month_end(d: date) -> date:
    return date(d.year, d.month, calendar.monthrange(d.year, d.month)[1])


def _interval(start: date, end: date, gran: str, **extra) -> dict[str, Any]:
    return {"start": start.isoformat(), "end": end.isoformat(), "granularity": gran, **extra}


def _day(d: date) -> dict:
    return _interval(d, d, "day")


def _week(start: date) -> dict:
    return _interval(start, start + timedelta(days=6), "week")


def _month(d: date) -> dict:
    return _interval(date(d.year, d.month, 1), _month_end(d), "month")


def _year(y: int) -> dict:
    return _interval(date(y, 1, 1), date(y, 12, 31), "year")


def parse_session_date(s) -> date:
    """Accepts a date, datetime or a string such as '8:18 pm on 6 July, 2023'."""
    if isinstance(s, datetime):
        return s.date()
    if isinstance(s, date):
        return s
    for y, m, d in parse_dates(str(s)):
        if y and m and d:
            return date(y, m, d)
    raise ValueError(f"cannot parse session date {s!r}")


def _prev_weekday(d: date, wd: int) -> date:
    d = d - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - wd) % 7)


def _next_weekday(d: date, wd: int) -> date:
    d = d + timedelta(days=1)
    return d + timedelta(days=(wd - d.weekday()) % 7)


def _weekend_before(d: date) -> dict:
    last = d - timedelta(days=2)
    sat = last - timedelta(days=(last.weekday() - 5) % 7)
    return _interval(sat, sat + timedelta(days=1), "week")


def _weekend_after(d: date) -> dict:
    sat = _next_weekday(d, 5)
    return _interval(sat, sat + timedelta(days=1), "week")


def _blank(text: str, span: tuple[int, int]) -> str:
    return text[:span[0]] + " " * (span[1] - span[0]) + text[span[1]:]


def _first_date_span(text: str) -> Optional[tuple[int, int]]:
    spans = [m.span() for rx in (_DMY, _MDY, _MY, _Y) for m in [rx.search(text)] if m]
    return min(spans) if spans else None


def _anchor_date(text: str, ref: Optional[date]) -> tuple[Optional[date], Optional[tuple[int, int]]]:
    span = _first_date_span(text)
    if span is None:
        return None, None
    for y, m, d in parse_dates(text[:span[1]])[:1]:
        if d is None or m is None:
            return None, span
        y = y or (ref.year if ref else None)
        if y is None:
            return None, span
        try:
            return date(y, m, d), span
        except ValueError:
            return None, span
    return None, span


def _abs_interval(y: Optional[int], m: Optional[int], d: Optional[int], ref: Optional[date]) -> Optional[dict]:
    assumed = y is None
    if assumed:
        if ref is None:
            return None
        y = ref.year
    try:
        if d is not None:
            iv = _day(date(y, m, d))
        elif m is not None:
            iv = _month(date(y, m, 1))
        else:
            iv = _year(y)
    except ValueError:
        return None
    if assumed:
        iv["year_assumed"] = True
    return iv


def resolve_answer_date(answer: str, session_date, reference_date=None) -> dict[str, Any]:
    """Status here is 'resolved', 'unresolvable' or 'not_a_date'; compare_to_gold gives the final verdict."""
    text = str(answer or "")
    try:
        ref = parse_session_date(reference_date if reference_date is not None else session_date)
    except ValueError:
        ref = None
    work = text
    found: list[tuple[str, dict]] = []
    unresolvable = False

    def add(expr: str, iv: Optional[dict]) -> None:
        nonlocal unresolvable
        if iv is None:
            unresolvable = True
        else:
            found.append((expr, iv))

    for m in list(_ANCHORED.finditer(work)):
        rest_start = m.end()
        anchor, span = _anchor_date(work[rest_start:], ref)
        if span is None:
            continue
        kind, direction = m.group(1).lower(), m.group(2).lower()
        iv = None
        if anchor is not None:
            sign = -1 if direction == "before" else 1
            if kind == "week":
                iv = _interval(anchor - timedelta(days=7), anchor - timedelta(days=1), "week") if sign < 0 else \
                    _interval(anchor + timedelta(days=1), anchor + timedelta(days=7), "week")
            elif kind == "weekend":
                iv = _weekend_before(anchor) if sign < 0 else _weekend_after(anchor)
            elif kind == "day":
                iv = _day(anchor + timedelta(days=sign))
            else:
                wd = _WEEKDAYS.index(kind)
                iv = _day(_prev_weekday(anchor, wd) if sign < 0 else _next_weekday(anchor, wd))
        add(work[m.start():rest_start + span[1]].strip(), iv)
        work = _blank(work, (m.start(), rest_start + span[1]))

    for m in list(_VAGUE_AGO.finditer(work)):
        add(m.group(0), None)
        work = _blank(work, m.span())

    for m in list(_AGO.finditer(work)):
        n = int(m.group(1)) if m.group(1).isdigit() else _NUMS[m.group(1).lower()]
        unit = m.group(2).lower()
        iv = None
        if ref is not None:
            if unit == "day":
                iv = _day(ref - timedelta(days=n))
            elif unit == "week":
                iv = _week(_week_start(ref - timedelta(days=7 * n)))
            elif unit == "month":
                iv = _month(_add_months(ref, -n))
            else:
                iv = _year(ref.year - n)
        add(m.group(0), iv)
        work = _blank(work, m.span())

    for m in list(_SIMPLE.finditer(work)):
        word = m.group(1).lower()
        add(m.group(0), None if ref is None else _day(ref + timedelta(days={"yesterday": -1, "today": 0, "tomorrow": 1}[word])))
        work = _blank(work, m.span())

    for m in list(_LAST_NEXT.finditer(work)):
        which, unit = m.group(1).lower(), m.group(2).lower()
        iv = None
        if ref is not None:
            step = {"last": -1, "next": 1, "this": 0}[which]
            if unit == "week":
                iv = _week(_week_start(ref) + timedelta(days=7 * step))
            elif unit == "month":
                iv = _month(_add_months(ref, step))
            elif unit == "year":
                iv = _year(ref.year + step)
            elif unit == "weekend":
                iv = None if step == 0 else (_weekend_before(ref) if step < 0 else _weekend_after(ref))
            else:
                wd = _WEEKDAYS.index(unit)
                iv = None if step == 0 else _day(_prev_weekday(ref, wd) if step < 0 else _next_weekday(ref, wd))
        add(m.group(0), iv)
        work = _blank(work, m.span())

    relative = [e for e, _ in found]
    absolute = []
    for y, mo, d in parse_dates(work):
        iv = _abs_interval(y, mo, d, ref)
        if iv is None:
            unresolvable = True
        else:
            absolute.append(iv)
    if not found and not absolute:
        bm = _BARE_MONTH.search(work)
        if bm:
            iv = _abs_interval(None, _MONTHS[(bm.group(1) or bm.group(2)).lower()], None, ref)
            if iv:
                absolute.append(iv)
    if not found and not absolute and _VAGUE.search(work):
        unresolvable = True

    intervals = [iv for _, iv in found] + absolute
    if intervals:
        status = "resolved"
    elif unresolvable or _VAGUE.search(work):
        status = "unresolvable"
    else:
        status = "not_a_date"
    return {"status": status, "reference_date": ref.isoformat() if ref else None,
            "relative_expression": relative[0] if relative else None,
            "resolved_interval": intervals[0] if intervals else None, "intervals": intervals,
            "is_absolute": bool(absolute), "partly_unresolvable": unresolvable and bool(intervals)}


def _dates(iv: dict) -> tuple[date, date]:
    return date.fromisoformat(iv["start"]), date.fromisoformat(iv["end"])


def _shift_year(iv: dict, year: int) -> dict:
    s, e = _dates(iv)
    try:
        return {**iv, "start": s.replace(year=year).isoformat(), "end": e.replace(year=year).isoformat()}
    except ValueError:
        return iv


def _relation(a: dict, g: dict) -> str:
    if a.get("year_assumed"):
        a = _shift_year(a, _dates(g)[0].year)
    (as_, ae), (gs, ge) = _dates(a), _dates(g)
    if (as_, ae, a["granularity"]) == (gs, ge, g["granularity"]):
        return "exact"
    return "compatible" if as_ <= ge and gs <= ae else "incompatible"


def compare_to_gold(answer_info: dict, gold: str, session_date) -> dict[str, Any]:
    g = resolve_answer_date(gold, session_date)
    out: dict[str, Any] = {"status": "not_a_date", "needs_absolute": False,
                           "gold_interval": g["resolved_interval"], "gold_status": g["status"],
                           "date_match_exact": None}
    if g["status"] == "unresolvable":
        out["status"] = "unresolvable"
        return out
    if g["status"] != "resolved":
        return out
    if answer_info["status"] != "resolved":
        out["status"] = answer_info["status"]
        return out
    ranks = {"exact": 2, "compatible": 1, "incompatible": 0}
    per_gold = []
    for gi in g["intervals"]:
        per_gold.append(max((_relation(ai, gi) for ai in answer_info["intervals"]), key=ranks.get))
    out["status"] = min(per_gold, key=ranks.get)
    out["needs_absolute"] = bool(answer_info["relative_expression"] and not answer_info["is_absolute"]
                                 and not g["relative_expression"])
    out["answer_is_absolute"] = answer_info["is_absolute"]
    return out


def resolve_and_compare(answer: str, gold: str, session_date) -> dict[str, Any]:
    info = resolve_answer_date(answer, session_date)
    cmp = compare_to_gold(info, gold, session_date)
    cmp["date_match_exact"] = date_match(str(gold), str(answer))[0]
    return {**{k: info[k] for k in ("relative_expression", "resolved_interval", "is_absolute")}, **cmp}
