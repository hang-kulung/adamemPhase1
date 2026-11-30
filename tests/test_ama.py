"""Offline tests for the AMA-Bench loader; real data checks are optional."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import benchmarks.ama_bench as ama
from evaluator.ama_metrics import extract_numbers, score_ama
from evaluator.ama_judge import build_ama_judge_prompt, parse_ama_judgment
from evaluator.evaluator import evaluate_turn
from agents.episodic.agent import EpisodicAgent
from agents.mem1.agent import MEM1Agent
from agents.rag.agent import RAGAgent, SimpleEmbedder
from llm.qwen_wrapper import MockBackend


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def _episode(episode_id: int, domain: str = "TEXT2SQL", turns: int = 3) -> dict:
    return {
        "episode_id": episode_id,
        "task": f"Task {episode_id}",
        "task_type": "spider2" if domain == "TEXT2SQL" else "webarena",
        "domain": domain,
        "success": True,
        "num_turns": turns,
        "total_tokens": 10,
        "trajectory": [
            {"turn_idx": i, "action": f"run query {i}", "observation": f"result {i}"}
            for i in range(turns)
        ],
        "qa_pairs": [
            {"question": f"Question {kind}?", "answer": f"Answer {kind}",
             "question_uuid": f"uuid-{episode_id}-{kind}", "type": kind}
            for kind in "ABCD"
        ],
    }


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_build_session_preserves_source_and_maps_query_metadata():
    row = _episode(7)
    session = ama._build_session(row, 123, set("ABCD"), "abc")
    ingests = [turn for turn in session.turns if turn.role == "ingest"]
    queries = [turn for turn in session.turns if turn.role == "query"]

    assert session.session_id == "ama_text2sql_7"
    assert len(ingests) == row["num_turns"]
    assert [turn.turn_id for turn in ingests] == ["T0000", "T0001", "T0002"]
    assert ingests[0].observation == (
        "Task: Task 7\n\nStep 0:\nAction: run query 0\nObservation: result 0\n"
    )
    assert all(turn.role == "query" for turn in session.turns[len(ingests):])
    assert [turn.expected_answer for turn in queries] == [f"Answer {kind}" for kind in "ABCD"]
    assert [turn.metadata["ama_type"] for turn in queries] == list("ABCD")
    assert queries[0].metadata["metric"] == "ama_match"
    assert queries[0].metadata["tool_use_competency"] == "tool_output_recall"
    assert session.metadata["task"] == row["task"]
    assert session.metadata["serialized_token_count"] == 123
    session.validate()


def test_loader_applies_token_cap_and_samples_deterministically(tmp_path, monkeypatch):
    data = tmp_path / "episodes.jsonl"
    _write_rows(data, [
        _episode(1, "TEXT2SQL"), _episode(2, "TEXT2SQL"),
        _episode(3, "WEB"), _episode(4, "WEB"),
    ])
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["trajectory"][0]["action"] = f"run query {row['episode_id']}"
    _write_rows(data, rows)
    monkeypatch.setattr(ama, "_load_tokenizer", lambda: WordTokenizer())

    # The fixture uses predictable whitespace tokenization. Cap below episode 4's
    # measured count by overriding the counter to make the boundary explicit.
    counts = {1: 8, 2: 9, 3: 10, 4: 100}
    monkeypatch.setattr(
        ama, "_count_trajectory_tokens",
        lambda trajectory, tokenizer, task="": counts[int(trajectory[0]["action"].split()[-1])],
    )
    first = ama.load_ama(data, domains=("TEXT2SQL", "WEB"), max_total_tokens=50,
                         num_episodes=2, seed=19)
    second = ama.load_ama(data, domains=("TEXT2SQL", "WEB"), max_total_tokens=50,
                          num_episodes=2, seed=19)
    assert [s.session_id for s in first] == [s.session_id for s in second]
    assert len(first) == 2
    assert {s.metadata["domain"] for s in first} == {"TEXT2SQL", "WEB"}
    assert all(s.metadata["serialized_token_count"] < 50 for s in first)

    explicit = ama.load_ama(data, domains=("TEXT2SQL", "WEB"), max_total_tokens=50,
                            num_episodes=1, session_ids=["ama_web_3"])
    assert [s.session_id for s in explicit] == ["ama_web_3"]
    with pytest.raises(ValueError, match="over-limit"):
        ama.load_ama(data, domains=("TEXT2SQL", "WEB"), max_total_tokens=50,
                     session_ids=["ama_web_4"])


def test_loader_filters_question_types_and_writes_manifest(tmp_path, monkeypatch):
    data = tmp_path / "episodes.jsonl"
    _write_rows(data, [_episode(5)])
    monkeypatch.setattr(ama, "_load_tokenizer", lambda: WordTokenizer())
    sessions = ama.load_ama(data, domains=("TEXT2SQL",), max_total_tokens=1000,
                            question_types=("B", "D"))
    assert [t.metadata["ama_type"] for t in sessions[0].turns if t.role == "query"] == ["B", "D"]

    output = tmp_path / "manifest.json"
    ama.write_ama_manifest(sessions, output, {"seed": 1})
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["num_sessions"] == 1
    assert payload["sessions"][0]["session_id"] == "ama_text2sql_5"
    assert payload["params"] == {"seed": 1}


def test_real_data_loader_smoke_when_data_and_tokenizer_are_available():
    path = Path(__file__).resolve().parents[1] / "benchmarks/ama_bench/data/test/open_end_qa_set.jsonl"
    if not path.is_file():
        pytest.skip("AMA-Bench dataset is not present")
    try:
        sessions = ama.load_ama(path, domains=("TEXT2SQL", "WEB"), max_total_tokens=32768,
                                num_episodes=20, seed=1337)
    except RuntimeError as exc:
        pytest.skip(str(exc))
    assert len(sessions) == 20
    assert {s.metadata["domain"] for s in sessions} == {"TEXT2SQL", "WEB"}
    for session in sessions:
        session.validate()
        assert session.metadata["serialized_token_count"] < 32768
        assert [t.role for t in session.turns].count("ingest") == session.metadata["num_ingest"]
        assert all(t.role == "query" for t in session.turns[session.metadata["num_ingest"]:])


def test_numeric_proxy_accepts_digits_words_and_number_in_a_sentence():
    digit = score_ama("3", "3", "A")
    word = score_ama("three", "3", "A")
    sentence = score_ama("Three tests failed.", "3", "A")
    wrong = score_ama("4 tests failed.", "3", "A")
    assert digit["success"] and digit["numeric_match"] is True
    assert word["success"] and word["numeric_match"] is True
    assert sentence["success"] and sentence["numeric_match"] is True
    assert not wrong["success"] and wrong["numeric_match"] is False
    assert extract_numbers("one hundred and five") == [105.0]


def test_proxy_handles_long_and_list_answers():
    long_gold = "The agent opened the settings page, changed the account email, and saved the update."
    long_score = score_ama(long_gold, long_gold, "B")
    list_score = score_ama("The colors were apples, oranges, and pears.",
                           "apples, oranges, pears", "D")
    assert long_score["exact"] and long_score["success"]
    assert long_score["proxy_scope"].endswith("causal_and_abstraction")
    assert list_score["success"] and list_score["contains_gold"]


def test_abstention_never_counts_as_success_even_if_gold_words_overlap():
    score = score_ama("No information available. The answer is Paris.", "Paris", "A")
    assert score["abstained"]
    assert not score["success"]
    assert not score["success_lenient"]


def test_evaluator_dispatches_ama_without_calling_a_judge():
    class NoCallLLM:
        def generate(self, *args, **kwargs):
            raise AssertionError("AMA proxy evaluation must not call the model")

    session = ama._build_session(_episode(9), 12, set("ABCD"), "hash")
    query = next(turn for turn in session.turns if turn.role == "query")
    result = evaluate_turn(session, query, "Answer A", NoCallLLM())
    assert result.task_success
    assert result.answer_accuracy == 1.0
    assert result.details["scoring_version"] == "ama_proxy_v1"


def test_optional_judge_prompt_and_parser():
    prompt = build_ama_judge_prompt("What happened?", "The page was saved.", "It was saved.",
                                   task_type="webarena", episode_id="12", task_description="Edit a page")
    assert "Task Type: webarena" in prompt
    assert "Episode ID: 12" in prompt
    assert "Task Context: Edit a page" in prompt
    assert parse_ama_judgment("<think>brief rationale</think> yes") is True
    assert parse_ama_judgment("yes, but on review, no") is False
    assert parse_ama_judgment("unclear") is None


def test_ama_query_instruction_reaches_each_agent():
    session = ama._build_session(_episode(10), 12, set("ABCD"), "hash")
    query = next(turn for turn in session.turns if turn.role == "query")
    instruction = query.metadata["query_instruction"]
    llm, embedder = MockBackend(), SimpleEmbedder(8)
    for agent in (RAGAgent(llm, embedder), EpisodicAgent(llm, embedder)):
        prompt = agent.generate(query, "Relevant tool output").prompt
        user_block = prompt.rsplit("<user>\n", 1)[1].split("\n</user>", 1)[0]
        assert user_block.endswith(instruction) and user_block.startswith(query.observation)
    # MEM1's contract input has no slot for benchmark answer rules yet (benchmark stage).
    assert instruction not in MEM1Agent(llm).generate(query, "").prompt
