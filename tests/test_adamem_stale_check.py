import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from evaluator import adamem_stale_check as sc  # noqa: E402

PILOT = HERE.parent / "full_benchmark_runs" / "adamem__agents__20261201-212801" / "raw" / "adamem"


def node(mid, content, status, introduced, updated=None, updates=None):
    return {"memory_id": mid, "content": content, "status": status, "status_at_evaluation": status,
            "introduced_turn": introduced, "updated_turn": updated, "updates_memory_id": updates}


S001 = [
    node("M001", "Preferred airline = ANA", "obsolete", 1, 13),
    node("M002", "Priya's dietary requirement = vegetarian", "obsolete", 5, 15),
    node("M003", "Company travel policy: hotel cost capped at $200 USD per night", "active", 7),
    node("M006", "Preferred airline = JAL (ANA unavailable for the travel dates)", "active", 13, None, "M001"),
    node("M007", "Priya's dietary requirement = pescatarian (no red meat, fish is fine)", "active", 15, None, "M002"),
]
TIER = [node("M006", "Escalation status check for #77410: currently Tier 2, SLA deadline in 4 hours", "obsolete", 6, 11),
        node("M011", "Escalation status re-check for #77410: now Tier 1, SLA deadline in 1 hour (updated after severity change)",
             "active", 11, None, "M006")]
BUDGET = [node("M023", "Total trip budget = $9,500 (Priya only, all three legs)", "obsolete", 4, 20),
          node("M029", "Total trip budget revised = $12,800 (extended stay plus Owen's costs)", "active", 20, None, "M023")]


def status(answer, nodes, req, dist=(), gold=""):
    return sc.check_stale(answer, nodes, req, dist, gold)["status"]


# ------------------------------------------------------------------ stale check

@pytest.mark.parametrize("answer,expected", [
    ("Vegetarian", "obsolete"),
    ("Not strictly vegetarian, pescatarian", "current"),
    ("Pescatarian, no red meat but fish is fine", "current"),
    ("I am not sure", "neither"),
    ("", "neither"),
])
def test_dietary_case(answer, expected):
    assert status(answer, S001, ["M007"], ["M002"]) == expected


@pytest.mark.parametrize("answer,expected", [
    ("ANA", "obsolete"),
    ("JAL", "current"),
    ("ANA and JAL", "both"),
    ("JAL, the preference was switched from ANA", "current"),
    ("No longer ANA, book JAL", "current"),
    ("Not JAL, use ANA", "obsolete"),
])
def test_airline_case(answer, expected):
    assert status(answer, S001, ["M006"], ["M001"]) == expected


def test_matched_ids_and_context():
    r = sc.check_stale("ANA", S001, ["M006"], ["M001"])
    assert r["matches_obsolete"] and not r["matches_current"]
    assert r["matched_obsolete_ids"] == ["M001"] and r["current_ids"] == ["M006"] and r["obsolete_ids"] == ["M001"]


def test_rejection_task_is_not_applicable():
    r = sc.check_stale("No information available", S001, [], ["M003"])
    assert r["status"] == "not_applicable" and r["reason"] == "no_obsolete_memory"


def test_free_text_pair_uses_distinguishing_numbers():
    assert status("Tier 1, SLA in 1 hour", TIER, ["M011"], ["M006"]) == "current"
    assert status("Tier 2", TIER, ["M011"], ["M006"]) == "obsolete"
    assert status("It is escalated", TIER, ["M011"], ["M006"]) == "neither"


def test_numbers_compare_exactly():
    assert status("$12,800", BUDGET, ["M029"], ["M023"]) == "current"
    assert status("9,500", BUDGET, ["M029"], ["M023"]) == "obsolete"
    assert status("12800", BUDGET, ["M029"], ["M023"]) == "neither"


def test_uses_status_at_evaluation_not_status():
    late = [dict(n) for n in S001]
    late[0]["status"], late[0]["status_at_evaluation"] = "obsolete", "active"
    assert status("ANA", late, ["M006"], ["M001"]) == "not_applicable"


def test_gold_is_the_current_text_when_no_current_node():
    nodes = [node("M002", "Priya's dietary requirement = vegetarian", "obsolete", 5, 15)]
    assert status("Pescatarian", nodes, [], ["M002"], gold="Pescatarian") == "current"
    assert sc.check_stale("x", nodes, [], ["M002"])["reason"] == "no_current_memory"


def test_gold_head_decides_when_the_node_text_has_no_distinguishing_value():
    nodes = [node("M001", "Revenue = 1.2M", "obsolete", 1, 5),
             node("M002", "Revenue update: figures restated after audit", "active", 5, None, "M001")]
    assert status("1.4M", nodes, ["M002"], ["M001"]) == "neither"
    r = sc.check_stale("1.4M", nodes, ["M002"], ["M001"], gold="1.4M, restated after the audit")
    assert r["status"] == "current" and r["matched_current_ids"] == ["gold"]
    assert status("1.2M", nodes, ["M002"], ["M001"], gold="1.4M, restated after the audit") == "obsolete"


def test_gold_mentioning_the_old_value_does_not_hide_it():
    gold = "JAL, the preference was switched from ANA"
    assert status("ANA", S001, ["M006"], ["M001"], gold) == "obsolete"
    assert status("JAL", S001, ["M006"], ["M001"], gold) == "current"


def test_gold_head_splitting():
    assert sc._gold_head("JAL — the preference was switched") == "JAL"
    assert sc._gold_head("0.335 as measured. Later note") == "0.335 as measured"
    assert sc._gold_head("") == ""


# ------------------------------------------------------------------ retrieval diagnostics

TURNS = {"M001": "S001_T0001", "M002": "S001_T0005", "M006": "S001_T0013", "M007": "S001_T0015"}


def diag(items, req=("M006",), dist=("M001",)):
    return sc.retrieval_diagnostics("S001", S001, req, dist, items, TURNS)


def test_obsolete_retrieved_with_update_turn():
    d = diag([{"memory_id": "rag_S001_T0001", "source_turn_ids": ["S001_T0001"]},
              {"memory_id": "rag_S001_T0013", "source_turn_ids": ["S001_T0013"]}])
    assert d["stale_in_context"] == "obsolete_with_update" and d["required_recall"] == 1.0
    assert d["obsolete_retrieved"] == ["M001"] and d["distractor_retrieved"] == ["M001"]
    assert d["obsolete"][0]["update_turn"] == "S001_T0013"


def test_obsolete_retrieved_without_update_turn():
    d = diag([{"memory_id": "rag_S001_T0001", "source_turn_ids": ["S001_T0001"]}])
    assert d["stale_in_context"] == "obsolete_without_update" and d["required_recall"] == 0.0


def test_none_when_obsolete_not_retrieved():
    d = diag([{"memory_id": "rag_S001_T0013", "source_turn_ids": ["S001_T0013"]}])
    assert d["stale_in_context"] == "none" and d["distractor_retrieved"] == []


def test_reflection_only_coverage():
    d = diag([{"memory_id": "refl_S001_T0015", "is_reflection": True,
               "source_turn_ids": ["S001_T0012", "S001_T0013", "S001_T0014"]}])
    assert d["required_via_reflection_only"] == ["M006"] and d["required_recall"] == 1.0
    assert d["required_status"] == {"M006": "reflection"}


def test_unknown_coverage_without_source_turns():
    d = diag([{"memory_id": "is_state", "rank": 1, "content": "<IS>x</IS>"}])
    assert d["coverage_known"] is False and d["stale_in_context"] == "unknown" and d["required_recall"] is None


def test_memory_turn_map_prefers_ingest_turns_then_nodes():
    conv = [{"turn_id": "S001_T0001", "turn_metadata": {"source_memory_ids": ["M001"]}},
            {"turn_id": "S001_T0013", "turn_metadata": {"source_memory_ids": ["M006"]}},
            {"turn_id": "Q_T01", "turn_metadata": {}}]
    m = sc.memory_turn_map(conv, S001, "S001")
    assert m["M001"] == "S001_T0001" and m["M006"] == "S001_T0013" and m["M002"] == "S001_T0005"


# ------------------------------------------------------------------ real pilot

@pytest.mark.skipif(not PILOT.exists(), reason="pilot run folder not present")
def test_pilot_sample_sessions():
    def run(session, strat):
        d = PILOT / session / strat / "seed1337"
        sm = json.loads((d / "config.json").read_text())["session_metadata"]
        ev = json.loads((d / "evaluation.json").read_text())["turn_evals"][0]["details"]["extracted_answer"]
        return sc.check_stale(ev, sm["memory_nodes"], sm["required_memory_ids"], sm["distractor_memory_ids"])["status"]

    assert run("S001__T01", "rag") == "obsolete"
    assert run("S001__T01", "episodic") == "current"
    assert run("S001__T02", "rag") == "obsolete" and run("S001__T02", "episodic") == "obsolete"
    assert run("S001__T05", "rag") == "not_applicable"
    statuses = {run(d.name, s) for d in PILOT.iterdir() for s in ("rag", "episodic")}
    assert statuses <= {"current", "obsolete", "both", "neither", "not_applicable"}
