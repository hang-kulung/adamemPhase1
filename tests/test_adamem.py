"""Loader and hybrid metric checks for the AdaMem custom benchmark."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.adamem import _artifact_text, load_adamem
from evaluator.adamem_metrics import _answer_text, _parse_judge, deterministic_match
from evaluator.evaluator import evaluate_turn
from agents.rag.agent import RAGAgent, SimpleEmbedder
from llm.qwen_wrapper import GenerationResult, MockBackend
from runner.experiment_runner import run_phase1
from schema.task_session import TaskSession, Turn

DATA = Path(__file__).resolve().parent.parent / "benchmarks/adamem/data"


def test_loader_expands_independent_task_prefixes():
    sessions = load_adamem(DATA, "pilot")
    assert len(sessions) == 25
    assert len({s.metadata["source_session_id"] for s in sessions}) == 5
    s = next(x for x in sessions if x.metadata["source_session_id"] == "S001"
             and x.metadata["task_id"] == "T01")
    assert s.turns[-1].role == "query"
    assert s.turns[-1].metadata["metric"] == "adamem_hybrid"
    assert s.turns[-1].metadata["evaluation_turn"] == 17
    assert all(t.metadata["source_turn_number"] <= 17 for t in s.turns[:-1])
    assert s.turns[-1].ground_truth_evidence_turn_ids
    assert s.metadata["conv_id"] == "S001"


def test_main_loader_counts_and_memory_status_at_eval():
    sessions = load_adamem(DATA, "main")
    assert len(sessions) == 646
    assert len({s.metadata["source_session_id"] for s in sessions}) == 50
    queries = [s.turns[-1].metadata for s in sessions]
    assert sum(m.get("expected_answer_short") is not None for m in queries) == 631
    assert sum(m.get("expected_reasoning") is not None for m in queries) == 631
    s = next(x for x in sessions if x.metadata["source_session_id"] == "S001"
             and x.metadata["task_id"] == "T01")
    nodes = {n["memory_id"]: n for n in s.metadata["memory_nodes"]}
    assert nodes["M002"]["status_at_evaluation"] == "obsolete"
    assert nodes["M007"]["status_at_evaluation"] == "active"


def test_artifacts_are_ingested_and_tool_turns_are_static_text():
    sessions = load_adamem(DATA, "pilot", ["S001"])
    s = next(x for x in sessions if x.metadata["task_id"] == "T03")
    artifact_turn = next(t for t in s.turns if "[artifact A01:" in t.observation)
    assert "Hotel accommodation is reimbursed" in artifact_turn.observation
    tool_turn = next(t for t in s.turns if "| tool search_hotels]" in t.observation)
    assert tool_turn.role == "ingest" and not tool_turn.available_tool_calls
    assert s.tool_replays == {}


def test_artifact_file_references_resolve_inside_data_root():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "policy.txt").write_text("hotel cap is 200", encoding="utf-8")
        assert _artifact_text({"content_ref": "policy.txt"}, root) == "hotel cap is 200"


def test_long_inline_artifact_text_is_not_treated_as_a_path():
    text = "Policy: " + "hotel accommodation is reimbursed. " * 30
    with tempfile.TemporaryDirectory() as d:
        assert _artifact_text({"content_ref": text}, Path(d)) == text


def test_deterministic_normalization_and_judge_parse():
    assert deterministic_match("A Pescatarian!", "Pescatarian")[0]
    assert deterministic_match("fish is fine", "Pescatarian", ["Pescatarian", "fish is fine"])[0]
    assert deterministic_match("Economy — unless flight exceeds 6 hours", "Economy unless flight exceeds 6 hours")[0]
    assert not deterministic_match("not pescatarian", "Pescatarian")[0]
    assert _parse_judge('{"correct": true, "score": 0.9, "brief_reason": "supported"}') == (
        True, 0.9, "supported", None)
    assert _parse_judge("not json")[3] == "invalid_judge_json"


def test_output_answer_extraction_is_backward_compatible():
    assert _answer_text("<IS>state</IS><output>contract result</output>") == "contract result"
    assert _answer_text("<IS>state</IS><answer>legacy result</answer>") == "legacy result"


def test_hybrid_metric_dispatch_uses_judge_correctness():
    class JudgeBackend(MockBackend):
        def generate(self, prompt, max_new_tokens, temperature):
            assert "Expected reasoning" in prompt and "factual_recall" in prompt
            return GenerationResult('{"correct": true, "score": 0.8, "brief_reason": "correct fact"}', 1.0)

    turn = Turn("Q_T01", "T01", "What's the current preference?", expected_answer="Pescatarian",
                role="query", category="factual_recall",
                metadata={"metric": "adamem_hybrid", "memory_category": "factual_recall",
                          "expected_answer_short": ["Pescatarian"], "expected_reasoning": "This is the latest value."})
    session = TaskSession("S001__T01", "adamem", "factual_recall", "dense", [turn])
    result = evaluate_turn(session, turn, "Pescatarian", JudgeBackend(), {"judge_model": "unit-test-judge"})
    assert result.task_success is True and result.answer_accuracy == 0.8
    assert result.details["deterministic_correct"] is True
    assert result.judge["model"] == "unit-test-judge"


def test_shared_prefix_hidden_state_is_extracted_once():
    class CountingBackend(MockBackend):
        def __init__(self):
            self.extractions = 0

        def extract_hidden_state(self, prompt, response, layer_index=-1):
            self.extractions += 1
            return super().extract_hidden_state(prompt, response, layer_index)

    llm = CountingBackend()
    sessions = []
    for task_id in ("T01", "T02"):
        sessions.append(TaskSession(
            f"S001__{task_id}", "adamem", "factual_recall", "dense", [
                Turn("S001_T0001", None, "shared fact", role="ingest",
                     metadata={"hidden_state_cache_key": "S001:S001_T0001"}),
                Turn(f"Q_{task_id}", task_id, "Question?", expected_answer="answer", role="query",
                     metadata={"metric": "adamem_hybrid", "memory_category": "factual_recall",
                               "required_memory_ids": [], "expected_answer_short": None})]))

    with tempfile.TemporaryDirectory() as d:
        run_phase1(sessions, [1], ["rag"],
                   lambda _: RAGAgent(llm, SimpleEmbedder(16)), llm, Path(d),
                   {"model": {"hf_name": "mock"}}, "cache-test")
    assert llm.extractions == 3  # one shared ingest state plus one response state per task


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
    print("all AdaMem checks passed")
