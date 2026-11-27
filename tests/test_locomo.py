"""Checks for the LoCoMo loader and scorer. Run from the repo root:  python tests/test_locomo.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.locomo import build_all_windows, load_locomo, parse_evidence
from evaluator.locomo_metrics import extract_answer, f1_score, normalize_answer, score_locomo

DATA = Path(__file__).resolve().parent.parent / "benchmarks/locomo/data/locomo10.json"


def test_evidence_parsing():
    assert parse_evidence(["D2:8"]) == [(2, 8)]
    assert parse_evidence(["D8:6; D9:17"]) == [(8, 6), (9, 17)]
    assert parse_evidence(["D:11:26"]) == [(11, 26)]
    assert parse_evidence(["D9:1 D4:4 D4:6"]) == [(9, 1), (4, 4), (4, 6)]
    assert parse_evidence(["D"]) == [] and parse_evidence([]) == []


def test_scorer():
    assert normalize_answer("The Dogs, and Cats!") == "dogs cats"
    assert f1_score("adoption agencies", "Adoption agencies") == 1.0
    assert f1_score("", "blue") == 0.0
    assert 0 < f1_score("a blue car", "blue") < 1
    assert score_locomo(1, "<answer>pottery, camping</answer>", "pottery, camping")["f1"] == 1.0
    assert score_locomo(1, "pottery", "pottery, camping")["f1"] == 0.5          # partial credit per sub-answer
    assert score_locomo(3, "psychology", "Psychology; counseling")["f1"] == 1.0  # text after ';' ignored
    assert score_locomo(5, "Not mentioned in the chat", None)["success"] is True
    assert score_locomo(5, "She said hello", None)["success"] is False
    # the <IS> memory block must never be scored as the answer
    r = "<IS>Caroline researched adoption agencies.</IS><answer>unknown</answer>"
    assert extract_answer(r) == "unknown" and score_locomo(4, r, "adoption agencies")["success"] is False
    assert extract_answer("<IS>blue</IS> I do not know") == "I do not know"
    assert extract_answer("<IS>state</IS><output>contract answer</output>") == "contract answer"
    assert extract_answer("<answer>legacy answer</answer>") == "legacy answer"
    assert extract_answer("<answer>legacy</answer><IS>state</IS><output>preferred</output>") == "preferred"


def test_window_counts():
    w1 = build_all_windows(DATA, 1, (1, 2, 3, 4))
    assert len(w1) == 272, len(w1)
    assert sum(w.metadata["num_ingest"] for w in w1) == 5882
    assert sum(1 for w in w1 if w.metadata["num_queries"] >= 1) == 269
    assert sum(w.metadata["num_queries"] for w in w1) == 1203
    for w in w1:
        w.validate()                       # evidence ids resolve to earlier ingest turns
        ids = [t.turn_id for t in w.turns]
        assert len(ids) == len(set(ids))
    w2 = build_all_windows(DATA, 2, (1, 2, 3, 4))
    assert len(w2) == 139 and sum(w.metadata["num_queries"] for w in w2) == 1225
    w_all = build_all_windows(DATA, 1, (1, 2, 3, 4, 5))
    assert sum(w.metadata["num_queries"] for w in w_all) > 1203   # category 5 questions are added


def test_content_and_order():
    w = build_all_windows(DATA, 1, (1, 2, 3, 4), conv_ids=["conv-26"])[0]
    assert w.session_id == "locomo_conv-26_s01"
    roles = [t.role for t in w.turns]
    assert roles == sorted(roles, key=lambda r: r != "ingest")    # all ingest turns first, queries after
    first = w.turns[0]
    assert first.observation.startswith("[1:56 pm on 8 May, 2023] Caroline: Hey Mel!"), first.observation
    q = next(t for t in w.turns if t.role == "query")
    assert q.expected_answer and q.ground_truth_evidence_turn_ids and q.metadata["metric"] == "locomo_f1"
    assert any("[shares an image:" in t.observation for sess in build_all_windows(DATA, 1) for t in sess.turns)


def test_selection_is_deterministic():
    a = [s.session_id for s in load_locomo(DATA, num_windows=5, min_questions=3, seed=1337)]
    b = [s.session_id for s in load_locomo(DATA, num_windows=5, min_questions=3, seed=1337)]
    c = [s.session_id for s in load_locomo(DATA, num_windows=5, min_questions=3, seed=7)]
    assert a == b and len(a) == 5 and a != c


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
    print("all LoCoMo checks passed")
