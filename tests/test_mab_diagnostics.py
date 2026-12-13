"""Phase 2 tests for deterministic MAB fact-conflict diagnostics (no model)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluator import locomo_judge as lj
from evaluator import mab_diagnostics as md

CHUNK0 = ("Here is a list of facts:\n"
          "0. Thomas Kyd was born in London. "
          "1. goaltender is associated with the sport of ice hockey.")
CHUNK1 = ("2. goaltender is associated with the sport of pesäpallo. "
          "3. The capital of France is Paris. "
          "4. The archivist plays the lute. "
          "5. The agent code is MI5. "
          "6. The broadcaster is Channel 4. "
          "7. Paris is big. "
          "8.")
CHUNK2 = "The archivist plays the theorbo. 9. The capital of Portugal is Lisbon."

QUERIES = [
    {"tid": "q0000", "question": "Which sport is goaltender associated with?", "gold": "pesäpallo",
     "subset": "fc_sh", "answer": "Association football", "chunks": [1, 0, 2]},
    {"tid": "q0001", "question": "Which sport is goaltender associated with?", "gold": "pesäpallo",
     "subset": "fc_sh", "answer": "pesäpallo", "chunks": [1]},
    {"tid": "q0002", "question": "Which sport is goaltender associated with?", "gold": "pesäpallo",
     "subset": "fc_sh", "answer": "There is no information available.", "chunks": [0]},
    {"tid": "q0003", "question": "Is Paris big?", "gold": "Paris",
     "subset": "fc_sh", "answer": "yes", "chunks": [1]},
    {"tid": "q0004", "question": "Which city is the birthplace of the person who plays the theorbo?",
     "gold": "Lisbon", "subset": "fc_mh", "answer": "Portugal", "chunks": [1, 2]},
    {"tid": "q0005", "question": "Where is Atlantis?", "gold": "Atlantis",
     "subset": "fc_sh", "answer": "Atlantis", "chunks": [0]},
]


def conversation() -> list[dict]:
    turns = [
        {"turn_id": "C0000", "role": "ingest", "observation": CHUNK0,
         "turn_metadata": {"chunk_index": 0}},
        {"turn_id": "C0001", "role": "ingest", "observation": CHUNK1,
         "turn_metadata": {"chunk_index": 1}},
        {"turn_id": "C0002", "role": "ingest", "observation": CHUNK2,
         "turn_metadata": {"chunk_index": 2}},
    ]
    for query in QUERIES:
        turns.append({
            "turn_id": query["tid"], "role": "query", "observation": query["question"],
            "expected_answer": query["gold"],
            "turn_metadata": {"metric": "mab_match", "subset": query["subset"],
                              "answers": [query["gold"]], "context_len": 6000,
                              "qa_pair_id": f"test_no{len(turns)}"},
        })
    return turns


def _retrieved(turn_id: str) -> list[dict]:
    query = next(query for query in QUERIES if query["tid"] == turn_id)
    chunks = [CHUNK0, CHUNK1, CHUNK2]
    return [{"memory_id": f"rag_C{index:04d}", "rank": rank,
             "content": chunks[index], "source_turn_ids": [f"C{index:04d}"]}
            for rank, index in enumerate(query["chunks"], 1)]


def _diagnose_all(diag: md.SessionDiagnostics) -> list[dict]:
    return [{"strategy": "rag", "session_id": "test", **diag.diagnose(
        query["tid"], _retrieved(query["tid"]), query["answer"])} for query in QUERIES]


def test_parse_facts_continuity_split_and_false_candidate():
    diag = md.SessionDiagnostics(conversation())
    report = diag.parse_report
    assert report["candidates"] == 11
    assert report["accepted"] == 10
    assert report["first_serial"] == 0 and report["last_serial"] == 9
    assert report["continuity"] is True
    assert report["empty_facts"] == 0
    assert len(report["skipped_candidates"]) == 1
    skipped = report["skipped_candidates"][0]
    assert skipped["serial"] == 4 and "Channel 4." in skipped["context"]
    # The "5." inside MI5 is not a fact marker, so the fact keeps its text.
    assert diag.facts[5]["text"] == "The agent code is MI5."
    assert diag.facts[8]["text"] == "The archivist plays the theorbo."
    assert diag.split_facts == [{"serial": 8, "chunks": [1, 2]}]


def test_gold_template_outdated_and_serial_rule():
    diag = md.SessionDiagnostics(conversation())
    out = diag.diagnose("q0000", _retrieved("q0000"), "Association football")
    assert out["gold_serials"] == [2]
    assert out["gold_fact_serial"] == 2
    assert out["gold_fact_overlap"] and out["gold_fact_overlap"] > 0
    assert out["conflict_status"] == "determined"
    assert out["outdated_candidates"] == ["ice hockey"]
    assert out["outdated_serials"] == [1]
    assert out["outdated_values"] == {"1": "ice hockey"}
    assert out["serial_rule_ok"] is True
    assert out["answer_status"] == "neither"
    assert out["gold_in_context"] is True
    assert out["gold_fact_retrieved"] is True
    assert out["target_fact_retrieved"] is True
    assert out["outdated_fact_retrieved"] is True
    assert out["stale_in_context"] is False
    assert out["retrieved_chunks"] == [1, 0, 2]
    assert out["gold_chunk"] == [1] and out["gold_chunk_rank"] == 1
    assert out["coverage_trivial"] is True


def test_current_abstained_and_stale_in_context():
    diag = md.SessionDiagnostics(conversation())
    current = diag.diagnose("q0001", _retrieved("q0001"), "pesäpallo")
    assert current["answer_status"] == "current"
    assert current["gold_in_context"] is True
    assert current["target_fact_retrieved"] is True
    assert current["outdated_fact_retrieved"] is False
    assert current["stale_in_context"] is False

    abstained = diag.diagnose("q0002", _retrieved("q0002"), "There is no information available.")
    assert abstained["answer_status"] == "abstained"
    assert abstained["gold_in_context"] is False
    assert abstained["target_fact_retrieved"] is False
    assert abstained["outdated_fact_retrieved"] is True
    assert abstained["stale_in_context"] is True
    assert abstained["gold_chunk"] == [1] and abstained["gold_chunk_rank"] is None


def test_not_determined_when_template_is_too_generic():
    diag = md.SessionDiagnostics(conversation())
    out = diag.diagnose("q0003", _retrieved("q0003"), "yes")
    assert out["gold_serials"] == [3, 7]
    assert out["gold_fact_serial"] == 7
    assert out["gold_fact_text"] == "Paris is big."
    assert out["conflict_status"] == "not_determined"
    assert out["outdated_candidates"] == []
    assert out["serial_rule_ok"] is None
    assert out["target_fact_retrieved"] is True
    assert out["outdated_fact_retrieved"] is None
    assert out["stale_in_context"] is None
    assert out["gold_chunk"] == [1] and out["gold_chunk_rank"] == 1
    assert out["answer_status"] == "neither"


def test_multi_hop_and_no_gold_fact_are_not_determined():
    diag = md.SessionDiagnostics(conversation())
    multi = diag.diagnose("q0004", _retrieved("q0004"), "Portugal")
    assert multi["gold_serials"] == [9]
    assert multi["conflict_status"] == "not_determined"
    assert multi["gold_fact_serial"] is None
    assert multi["target_fact_retrieved"] is None
    assert multi["gold_fact_retrieved"] is True
    assert multi["outdated_fact_retrieved"] is None
    assert multi["stale_in_context"] is None
    assert multi["gold_chunk"] == [2] and multi["gold_chunk_rank"] == 2
    assert multi["coverage_trivial"] is False
    assert multi["gold_in_context"] is True
    assert multi["answer_status"] == "neither"

    missing = diag.diagnose("q0005", _retrieved("q0005"), "Atlantis")
    assert missing["gold_serials"] == []
    assert missing["conflict_status"] == "not_determined"
    assert missing["gold_fact_retrieved"] is False
    assert missing["target_fact_retrieved"] is None
    assert missing["gold_chunk"] == [] and missing["gold_chunk_rank"] is None
    assert missing["gold_in_context"] is False
    assert missing["answer_status"] == "current"


def test_mem1_diagnostics_use_state_text_without_chunks():
    diag = md.SessionDiagnostics(conversation(), strategy="mem1")
    state = [{"memory_id": "is_state", "rank": 1,
              "content": "State: goaltender is associated with pesäpallo."}]
    out = diag.diagnose("q0000", state, "pesäpallo")
    assert out["gold_in_context"] is True
    assert out["gold_fact_retrieved"] is None
    assert out["target_fact_retrieved"] is None
    assert out["outdated_fact_retrieved"] is None
    assert out["stale_in_context"] is None
    assert out["retrieved_chunks"] == []
    assert out["gold_chunk"] == [] and out["gold_chunk_rank"] is None
    assert out["coverage_trivial"] is None
    assert out["answer_status"] == "current"


def test_make_diagnoser_factory_rag_and_mem1(tmp_path):
    rag_run = lj.RunDir("session", "rag", "1337", tmp_path)
    rag_diag = md.make_diagnoser(rag_run, conversation())
    out = rag_diag("q0000", _retrieved("q0000"), "Association football")
    assert out["outdated_candidates"] == ["ice hockey"]

    mem1_run = lj.RunDir("session", "mem1", "1337", tmp_path)
    mem1_diag = md.make_diagnoser(mem1_run, conversation())
    out = mem1_diag("q0000", [{"memory_id": "is_state", "rank": 1,
                               "content": "State: goaltender is associated with pesäpallo."}], "pesäpallo")
    assert out["retrieved_chunks"] == [] and out["gold_in_context"] is True


def test_summarize_per_session_and_strategy():
    diag = md.SessionDiagnostics(conversation())
    items = _diagnose_all(diag)
    summary = md.summarize(items, importance=[5.0, 6.0])
    assert summary["n"] == 6
    assert summary["distinct_retrieved_sets"] == 4
    assert summary["distinct_retrieved_sequences"] == 4
    assert summary["mean_jaccard"] is not None and 0 <= summary["mean_jaccard"] <= 1
    assert summary["gold_in_context_rate"] == pytest.approx(4 / 6)
    assert summary["gold_fact_retrieved_rate"] == pytest.approx(4 / 6)
    assert summary["target_fact_retrieved_rate"] == pytest.approx(3 / 4)
    assert summary["stale_in_context_rate"] == pytest.approx(1 / 3)
    assert summary["coverage_trivial_rate"] == pytest.approx(1 / 6)
    assert summary["answer_status"] == {"current": 2, "neither": 3, "abstained": 1}
    assert summary["conflict_status"] == {"determined": 3, "not_determined": 3}
    assert summary["serial_rule_violations"] == 0
    assert summary["importance_mean"] == pytest.approx(5.5)
    assert summary["importance_sd"] == pytest.approx(0.5)
    assert summary["importance_n"] == 2

    # Same unordered set as q0000 but a different rank order: the set count is unchanged,
    # the sequence count grows by one.
    extra = {"retrieved_chunks": [0, 1, 2], "answer_status": "neither",
             "conflict_status": "not_determined"}
    ordered = md.summarize(items + [extra])
    assert ordered["distinct_retrieved_sets"] == 4
    assert ordered["distinct_retrieved_sequences"] == 5


def test_importance_from_writes(tmp_path):
    writes = [
        {"memory_id": "epi_C0000", "turn_id": "C0000",
         "strategy_specific": {"importance": 5.0, "importance_rule": "heuristic_v1"}},
        {"memory_id": "epi_C0001", "turn_id": "C0001",
         "strategy_specific": {"importance": 6.0, "importance_rule": "heuristic_v1"}},
        {"memory_id": "refl_C0001", "turn_id": "C0001",
         "strategy_specific": {"importance": 9.0, "importance_rule": "heuristic_v1"}},
    ]
    (tmp_path / "writes.json").write_text(json.dumps(writes), encoding="utf-8")
    result = md.importance_from_writes(tmp_path)
    assert result["importance"] == [5.0, 6.0]
    assert result["rule"] == ["heuristic_v1"]
    assert result["by_chunk"] == {0: 5.0, 1: 6.0}
    assert result["n"] == 2
    run = lj.RunDir("session", "episodic", "1337", tmp_path)
    assert md.importance_from_writes(run)["importance"] == [5.0, 6.0]


def test_importance_from_writes_missing_file(tmp_path):
    result = md.importance_from_writes(tmp_path)
    assert result == {"importance": [], "rule": [], "by_chunk": {}, "n": 0}
