"""Runner checks with the mock backend: legacy 'turn' sessions still run, ingest/query sessions
behave as specified, and a failed run is logged without crashing the loop.
Run from the repo root:  python tests/test_runner_roles.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.episodic.agent import EpisodicAgent
from agents.episodic_v2.agent import EpisodicV2Agent
from agents.mem1.agent import MEM1Agent
from agents.rag.agent import RAGAgent, SimpleEmbedder
from comparison.compare import compare_strategies
from llm.qwen_wrapper import MockBackend
from runner.experiment_runner import run_phase1
from schema.task_session import TaskSession, ToolReplayRecord, Turn

LLM, EMB = MockBackend(), SimpleEmbedder(32)


def builder(strategy):
    return {"rag": lambda: RAGAgent(LLM, EMB), "episodic": lambda: EpisodicV2Agent(LLM, EMB, 2),
            "mem1": lambda: MEM1Agent(LLM)}[strategy]()


def run(session, root):
    return run_phase1([session], [1], ["rag", "episodic", "mem1"], builder, LLM, Path(root), {"model": {}}, "t")


def test_legacy_turn_role():
    s = TaskSession("legacy", "synthetic", "tool_use", "dense", [
        Turn("turn_001", "t", "Look up the weather.", available_tool_calls=["tc1"],
             metadata={"requirements": "reports the weather"}),
        Turn("turn_002", "t", "What is my favorite color?", expected_answer="blue")],
        tool_replays={"tc1": ToolReplayRecord("tc1", "get_weather", {}, {"c": "rain"})})
    with tempfile.TemporaryDirectory() as d:
        comp = run(s, d)[0]
        assert comp["winner"] in ("rag", "episodic", "mem1", "tie")
        base = Path(d) / "raw/synthetic/legacy"
        conv = json.load(open(base / "rag/seed1/conversation.json"))
        assert [c["role"] for c in conv] == ["turn", "turn"]
        assert len(json.load(open(base / "rag/seed1/writes.json"))) == 2          # legacy turns write back
        assert len(json.load(open(base / "rag/seed1/tool_replay.json"))["calls"]) == 1


def test_ingest_query_protocol():
    turns = [Turn(f"D1_{i}", None, f"[d] A: fact number {i}", role="ingest") for i in range(1, 5)]
    turns += [Turn("q0001", "x", "What is fact number 2?", expected_answer="2",
                   ground_truth_evidence_turn_ids=["D1_2"], role="query", category="single-hop",
                   metadata={"metric": "locomo_f1", "category_id": 4}),
              Turn("q0002", "y", "What is fact number 3?", expected_answer="3",
                   ground_truth_evidence_turn_ids=["D1_3"], role="query", category="single-hop",
                   metadata={"metric": "locomo_f1", "category_id": 4})]
    s = TaskSession("lm", "locomo", "factual_recall", "dense", turns, metadata={"conv_id": "c1"})
    with tempfile.TemporaryDirectory() as d:
        run(s, d)
        base = Path(d) / "raw/locomo/lm"
        for strat in ("rag", "episodic", "mem1"):
            r = base / strat / "seed1"
            assert json.load(open(r / "status.json"))["status"] == "EVALUATED", strat
            assert len(json.load(open(r / "retrieval.json"))) == 2                    # queries only
            w = json.load(open(r / "writes.json"))
            assert all(x["turn_id"].startswith("D1_") for x in w), "query turns must not write"
            assert len(json.load(open(r / "evaluation.json"))["turn_evals"]) == 2     # ingest never scored
            man = json.load(open(r / "hidden_states/manifest.json"))
            assert {m["source"] for m in man} == {"observation", "response"}
        mem = json.load(open(base / "mem1/seed1/memory_state.json"))
        assert mem[-1]["is_state"] == mem[-2]["is_state"]                             # queries leave MEM1 state fixed
        rag_items = json.load(open(base / "rag/seed1/retrieval.json"))[0]["retrieved_items"]
        assert all("source_turn_ids" in i for i in rag_items)


def test_invalid_session_rejected():
    bad = TaskSession("bad", "locomo", "factual_recall", "dense", [
        Turn("D1_1", None, "x", role="ingest"),
        Turn("q1", "t", "?", expected_answer="a", ground_truth_evidence_turn_ids=["D9_9"], role="query")])
    try:
        bad.validate()
        raise AssertionError("validate should reject evidence that is not an earlier ingest turn")
    except ValueError:
        pass


def test_comparison_ties_and_failures():
    ok = lambda r, a: {"status": "EVALUATED", "task_success_rate": r, "answer_accuracy": a}
    assert compare_strategies("s", {"rag": ok(.5, .4), "episodic": ok(.5, .4), "mem1": ok(.2, .9)})["winner"] == "tie"
    assert compare_strategies("s", {"rag": ok(.5, .4), "episodic": ok(.5, .6), "mem1": ok(.2, .9)})["winner"] == "episodic"
    c = compare_strategies("s", {"rag": ok(.1, .1), "episodic": {"status": "FAILED", "task_success_rate": 0.0,
                                                                  "answer_accuracy": 0.0}, "mem1": ok(.3, .1)})
    assert c["winner"] == "mem1" and c["failed_runs"] == ["episodic"]


def test_episodic_v2_components_are_minmax_normalized():
    class _ControlledEmbedder:
        vectors = {"first": [1.0, 0.0], "second": [0.0, 1.0], "third": [0.5, 0.5], "query": [1.0, 0.0]}

        def encode(self, text):
            return np.asarray(self.vectors[text], dtype=np.float32)

    agent = EpisodicV2Agent(LLM, _ControlledEmbedder(), top_k=3)
    for i, text in enumerate(("first", "second", "third"), 1):
        agent.observe(Turn(f"D1_{i}", None, text, role="ingest"))
    items = agent.retrieve(Turn("q1", "q", "query", role="query"))[1].retrieved_items
    for key in ("normalized_recency_score", "normalized_relevance_score"):
        values = [item[key] for item in items]
        assert min(values) == 0.0 and max(values) == 1.0, (key, values)
    assert all(0.0 <= item["score"] <= 5.5 for item in items)     # weights 0.5 + 3 + 2


def test_episodic_components_are_minmax_normalized():
    class _ControlledEmbedder:
        vectors = {"first": [1.0, 0.0], "second": [0.0, 1.0], "third": [0.5, 0.5], "query": [1.0, 0.0]}

        def encode(self, text):
            return np.asarray(self.vectors[text], dtype=np.float32)

    agent = EpisodicAgent(LLM, _ControlledEmbedder(), reflection_interval_turns=99, top_k=3,
                          importance_config={"mode": "constant"})
    for i, text in enumerate(("first", "second", "third"), 1):
        agent.observe(Turn(f"D1_{i}", None, text, role="ingest"))
    _, record = agent.retrieve(Turn("q1", "q", "query", role="query"))
    items = record.retrieved_items
    for key in ("normalized_recency_score", "normalized_relevance_score"):
        values = [item[key] for item in items]
        assert min(values) == 0.0 and max(values) == 1.0, (key, values)
    assert {item["normalized_importance_score"] for item in items} == {0.0}  # constant placeholder component
    assert all(0.0 <= item["score"] <= 0.67 for item in items)


def test_single_strategy_can_skip_comparison_writes():
    s = TaskSession("solo", "locomo", "factual_recall", "dense", [
        Turn("D1_1", None, "a fact", role="ingest"),
        Turn("q0001", "q", "What fact?", expected_answer="fact",
             ground_truth_evidence_turn_ids=["D1_1"], role="query",
             metadata={"metric": "locomo_f1", "category_id": 4})])
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        comp_dir = root / "processed/locomo"
        comp_dir.mkdir(parents=True)
        comp_path = comp_dir / "solo__seed1__comparison.json"
        comp_path.write_text('{"baseline":"keep"}')
        run_phase1([s], [1], ["episodic"], builder, LLM, root, {"model": {}}, "new",
                   write_comparisons=False)
        assert json.loads(comp_path.read_text()) == {"baseline": "keep"}


class _StrategyBiasedLLM(MockBackend):
    """Answers '42' only for the RAG prompt and only when 42 is in its retrieved memories."""
    def generate(self, prompt, max_new_tokens, temperature, stop=None):
        r = super().generate(prompt, max_new_tokens, temperature, stop)
        # RAG prompt: its system example cites rag_ ids; the last <memories> block is the real one.
        if isinstance(prompt, str) and "[rag_" in prompt and "42" in prompt.rsplit("<memories>", 1)[-1]:
            r.response = "42</output>"
        return r


def test_labelers_on_non_tied_data():
    import csv
    from labeling.importance_labels import generate_importance_dataset
    from labeling.read_mlp_labels import generate_read_mlp_dataset
    from labeling.write_mlp_labels import generate_write_mlp_dataset
    llm = _StrategyBiasedLLM()
    turns = [Turn(f"D1_{i}", None, f"[d] A: note {i}" + (" the code is 42" if i == 2 else ""), role="ingest")
             for i in range(1, 5)]
    turns.append(Turn("q0001", "x", "What is the code?", expected_answer="42", ground_truth_evidence_turn_ids=["D1_2"],
                      role="query", category="single-hop", metadata={"metric": "locomo_f1", "category_id": 4}))
    s = TaskSession("lm2", "locomo", "factual_recall", "dense", turns, metadata={"conv_id": "c9"})
    b = {"rag": lambda: RAGAgent(llm, EMB), "episodic": lambda: EpisodicV2Agent(llm, EMB, 2), "mem1": lambda: MEM1Agent(llm)}
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        comp = run_phase1([s], [1], ["rag", "episodic", "mem1"], lambda x: b[x](), llm, root, {"model": {}}, "t")[0]
        assert comp["winner"] == "rag", comp["winner"]
        rd = list(csv.DictReader(open(generate_read_mlp_dataset(root, root / "ds/read"))))
        assert len(rd) == 1 and rd[0]["label"] == "rag" and rd[0]["success_rag"] == "1" and rd[0]["success_mem1"] == "0"
        assert rd[0]["group_id"] == "c9" and rd[0]["time_reference"] == "0.0"
        wr = list(csv.DictReader(open(generate_write_mlp_dataset(root, root / "ds/write"))))
        rag = [r for r in wr if r["strategy_written_to"] == "rag"]
        assert {r["label"] for r in rag} == {"USED_CORRECTLY"}
        assert [r["written_turn_id"] for r in rag if r["evidence_used_correctly"] == "True"] == ["D1_2"]
        imp = list(csv.DictReader(open(generate_importance_dataset(root, root / "ds/imp"))))
        hit = next(r for r in imp if r["strategy"] == "rag" and r["turn_id"] == "D1_2")
        assert hit["label"] == "8.0" and hit["is_gold_evidence"] == "True" and hit["num_questions_depending"] == "1"
        assert hit["hidden_state_source"] == "observation"
        other = next(r for r in imp if r["strategy"] == "rag" and r["turn_id"] == "D1_3")
        assert other["label"] == "8.0" and other["label_evidence_v1"] == "3.0" and other["evidence_used_correctly"] == "False"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
    print("all runner checks passed")
