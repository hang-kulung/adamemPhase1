from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluator.date_resolution import compare_to_gold, parse_session_date, resolve_and_compare, resolve_answer_date

S = "8:18 pm on 6 July, 2023"  # a Thursday


def cmp(answer, gold):
    return compare_to_gold(resolve_answer_date(answer, S), gold, S)


def iv(answer):
    r = resolve_answer_date(answer, S)["resolved_interval"]
    return (r["start"], r["end"], r["granularity"]) if r else None


def test_session_date_parsing():
    assert parse_session_date(S).isoformat() == "2023-07-06" and parse_session_date(S).weekday() == 3
    assert parse_session_date("1:56 pm on 8 May, 2023").isoformat() == "2023-05-08"


def test_relative_resolution():
    assert iv("Yesterday") == ("2023-07-05", "2023-07-05", "day")
    assert iv("Last Friday") == ("2023-06-30", "2023-06-30", "day")
    assert iv("2 days ago") == ("2023-07-04", "2023-07-04", "day")
    assert iv("last week") == ("2023-06-26", "2023-07-02", "week")
    assert iv("last year") == ("2022-01-01", "2022-12-31", "year")
    assert iv("three months ago") == ("2023-04-01", "2023-04-30", "month")
    assert iv("The Sunday before 25 May 2023") == ("2023-05-21", "2023-05-21", "day")
    assert iv("The weekend before 20 October 2023") == ("2023-10-14", "2023-10-15", "week")


def test_status_cases():
    assert cmp("Yesterday", "5 July 2023")["status"] == "exact"
    assert cmp("Yesterday", "5 July 2023")["needs_absolute"] is True
    assert cmp("last week", "The week before 6 July 2023")["status"] == "compatible"
    assert cmp("last year", "2022")["status"] == "exact"
    assert cmp("sometime soon", "5 July 2023")["status"] == "unresolvable"
    assert cmp("a few weeks ago", "5 July 2023")["status"] == "unresolvable"
    assert cmp("On Friday", "5 July 2023")["status"] == "unresolvable"
    assert cmp("She likes pottery", "5 July 2023")["status"] == "not_a_date"
    assert cmp("6 August 2023", "5 July 2023")["status"] == "incompatible"
    assert cmp("5 July 2023", "5 July 2023")["status"] == "exact"
    assert cmp("June", "June 2023")["status"] == "exact"


def test_absolute_flag():
    assert resolve_answer_date("5 July 2023", S)["is_absolute"] is True
    assert resolve_answer_date("Yesterday", S)["is_absolute"] is False
    assert resolve_answer_date("The week before 6 July 2023", S)["is_absolute"] is False
    assert cmp("5 July 2023", "5 July 2023")["needs_absolute"] is False


def test_non_date_gold():
    assert cmp("Yesterday", "a blue car")["status"] == "not_a_date"


def test_combined_helper():
    r = resolve_and_compare("Yesterday", "5 July 2023", S)
    assert r["status"] == "exact" and r["relative_expression"] == "Yesterday" and r["date_match_exact"] is False
