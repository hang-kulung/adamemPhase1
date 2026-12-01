"""Offline loader checks for the MemoryAgentBench FactConsolidation adapter."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks import memoryagentbench as mab


class _WhitespaceEncoding:
    def encode(self, text, allowed_special=None):
        return text.split()


def _row(source: str, context: str, q_prefix: str) -> dict:
    return {
        "context": context,
        "questions": [f"{q_prefix} question 0?", f"{q_prefix} question 1?"],
        "answers": [[f"{q_prefix}-gold-0", f"alias-0"], [f"{q_prefix}-gold-1"]],
        "metadata": {
            "source": source,
            "qa_pair_ids": [f"{source}_no0", f"{source}_no1"],
            "previous_events": None,
        },
    }


def _fixture(path: Path) -> None:
    shared_6k = "A|B|C|D"
    shared_32k = "E|F|G|H"
    rows = [
        _row("factconsolidation_mh_6k", shared_6k, "mh6"),
        _row("factconsolidation_sh_6k", shared_6k, "sh6"),
        _row("factconsolidation_mh_32k", shared_32k, "mh32"),
        _row("factconsolidation_sh_32k", shared_32k, "sh32"),
    ]
    path.write_text(json.dumps(rows), encoding="utf-8")


def _load(path: Path, **kwargs):
    with patch.object(mab, "_encoding", return_value=_WhitespaceEncoding()), \
         patch.object(mab, "_sentence_split", side_effect=lambda text: text.split("|")):
        return mab.load_mab(path, chunk_tokens=2, **kwargs)


def test_chunking_uses_token_budget_and_stable_ids():
    chunks = mab._chunk_context("A|B|C|D", 2, _WhitespaceEncoding(), lambda text: text.split("|"))
    assert chunks == ["A B", "C D"]


def test_load_builds_ingest_then_query_and_preserves_aliases():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "mab.json"
        _fixture(path)
        sessions = _load(path, subsets=("fc_sh",), context_lengths=(6000,))

    assert len(sessions) == 1
    session = sessions[0]
    assert session.session_id == "mab_fc_sh_6k_r1"
    session.validate()
    ingest = [turn for turn in session.turns if turn.role == "ingest"]
    queries = [turn for turn in session.turns if turn.role == "query"]
    assert [turn.turn_id for turn in ingest] == ["C0000", "C0001"]
    assert [turn.observation for turn in ingest] == ["A B", "C D"]
    assert all("largest serial number" in turn.metadata["benchmark_rule"] for turn in ingest)
    assert [turn.turn_id for turn in queries] == ["q0000", "q0001"]
    assert all(session.turns.index(q) > session.turns.index(ingest[-1]) for q in queries)
    assert len({turn.turn_id for turn in session.turns}) == len(session.turns)
    assert queries[0].expected_answer == "sh6-gold-0"
    assert queries[0].metadata["answers"] == ["sh6-gold-0", "alias-0"]
    assert queries[0].metadata["metric"] == "mab_match"
    assert "largest serial number" in queries[0].metadata["benchmark_rule"]
    assert queries[0].category == "FC-single-hop"
    assert queries[0].ground_truth_evidence_turn_ids == []
    assert session.metadata["conv_id"] == queries[0].metadata["context_group_id"]


def test_context_sampling_is_deterministic_and_keeps_shared_hop_rows():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "mab.json"
        _fixture(path)
        a = _load(path, num_contexts=1, seed=31)
        b = _load(path, num_contexts=1, seed=31)

    assert [s.session_id for s in a] == [s.session_id for s in b]
    assert len(a) == 2
    assert len({s.metadata["conv_id"] for s in a}) == 1
    assert {s.metadata["subset"] for s in a} == {"fc_sh", "fc_mh"}


def test_explicit_session_ids_override_context_sampling():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "mab.json"
        _fixture(path)
        sessions = _load(path, num_contexts=0, session_ids=["mab_fc_mh_32k_r2"])

    assert [s.session_id for s in sessions] == ["mab_fc_mh_32k_r2"]


def test_write_manifest_records_context_groups():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "mab.json"
        _fixture(path)
        sessions = _load(path, subsets=("fc_sh", "fc_mh"), context_lengths=(6000,))
        manifest_path = Path(d) / "manifest.json"
        mab.write_mab_manifest(sessions, manifest_path, {"chunk_tokens": 4096})
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["num_sessions"] == 2
    assert manifest["num_contexts"] == 1
    assert {r["subset"] for r in manifest["sessions"]} == {"fc_sh", "fc_mh"}


if __name__ == "__main__":
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print("ok  ", test.__name__)
    print("all MAB loader checks passed")
