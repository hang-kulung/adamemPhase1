"""Stage 2 tests: adaptive agent (mix mode). Real BGE embeddings, exact Qwen tokenizer, stubbed
scorer/router/selector so each write class and read weight is controlled.

    HF_HUB_OFFLINE=1 python -m pytest -q -p no:cacheprovider tests/test_adaptive_stage2.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from agents import prompting  # noqa: E402
from agents.adaptive.agent import AdaptiveAgent  # noqa: E402
from agents.adaptive.budget import QwenTokenCounter, allocate, pack_lines  # noqa: E402
from agents.adaptive.components import build_components, load_settings  # noqa: E402
from agents.adaptive.config import REPO_ROOT, load_yaml  # noqa: E402
from agents.rag.agent import NO_MEMORIES  # noqa: E402
from llm.qwen_wrapper import MockBackend  # noqa: E402
from schema.task_session import Turn  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "adaptive" / "stage2_mix.yaml"


class QueueScorer:
    def __init__(self, scores):
        self._s = list(scores)

    def scores(self, emb32):
        return np.array([self._s.pop(0)], dtype=np.float64)


class QueueRouter:
    threshold = 0.5

    def __init__(self, probs):
        self._p = list(probs)
        self._last = 0.0

    def p_epi(self, X):
        self._last = self._p.pop(0)
        return np.array([self._last])

    def to_episodic(self, X):
        return np.array([self._last > self.threshold])


class FixedSelector:
    def __init__(self, probs):
        self.probs = np.asarray(probs, dtype=np.float64)

    def probabilities(self, X):
        return np.array([self.probs])


@pytest.fixture(scope="module")
def cfg():
    return load_yaml(CONFIG)


@pytest.fixture(scope="module")
def embedder(cfg):
    from agents.adaptive.embedder import BGEEmbedder
    e = cfg["embedding"]
    return BGEEmbedder(e["model"], device=e["device"], dim=e["dim"],
                       max_tokens=e["max_tokens"], batch_size=e["batch_size"])


@pytest.fixture(scope="module")
def settings(cfg):
    return load_settings(cfg)


def make_parts(cfg, embedder, scores=(), probs=(), selector=(1 / 3, 1 / 3, 1 / 3)):
    return build_components(cfg, embedder=embedder, selector=FixedSelector(selector),
                            router=QueueRouter(probs), scorer=QueueScorer(scores))


def make_agent(cfg, embedder, settings, *, scores=(), probs=(), configuration="full",
               selector=(1 / 3, 1 / 3, 1 / 3)):
    parts = make_parts(cfg, embedder, scores, probs, selector)
    return AdaptiveAgent(parts, settings, MockBackend(), configuration)


def ingest(tid, text, bench="adamem", **meta):
    return Turn(turn_id=tid, task_id="S1", observation=text, role="ingest",
                metadata={"benchmark": bench, "mem1_state": f"state of {tid}", **meta})


def query(tid, text, eval_id=None):
    meta = {"benchmark": "adamem"}
    if eval_id is not None:
        meta["eval_turn_id"] = eval_id
    return Turn(turn_id=tid, task_id="S1", observation=text, expected_answer="x",
                role="query", metadata=meta, scored=False)


def obs(n, body):
    return f"[turn {n} | user] {body}"


TURNS = [
    ingest("S1_T01", obs(1, "I moved to Berlin last week.")),
    ingest("S1_T02", obs(2, "My sister Priya works as a nurse.")),
    ingest("S1_T03", obs(3, "I bought a blue bicycle for the trip.")),
    ingest("S1_T04", obs(4, "We planned the trip to Lisbon in May.")),
]
QUESTION = query("Q_S1", "Where did I move to?")


# --- budget and tokenizer ----------------------------------------------------
def test_pack_lines_stops_at_first_misfit():
    count = lambda s: len(s.split())
    kept, used, dropped = pack_lines(["aa bb", "cc bb cc", "d"], 3, count)
    assert kept == ["aa bb"] and used == 2 and dropped == 2


def test_allocate_floor_of_weights():
    assert allocate({"rag": 1 / 3, "epi": 1 / 3}, 800) == {"rag": 266, "epi": 266}
    with pytest.raises(ValueError):
        allocate({"rag": 0.7, "epi": 0.7}, 800)


def test_missing_tokenizer_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        QwenTokenCounter(tmp_path / "missing" / "tokenizer.json")


def test_qwen_counter_is_exact_and_no_special_tokens(cfg):
    counter = QwenTokenCounter(Path(cfg["tokenizer"]["tokenizer_json"]))
    assert counter.count("Where did I move?") == len(counter._tok.encode("Where did I move?", add_special_tokens=False).ids)
    assert counter.count("") == 0


# --- write classes -----------------------------------------------------------
def test_three_write_classes_and_destinations(cfg, embedder, settings):
    # class 0 (0.05); class 1 with p_epi 0.3 (RAG); class 2 (both stores, p_epi ignored)
    agent = make_agent(cfg, embedder, settings,
                       scores=[0.05, 0.25, 0.9, 0.9], probs=[0.3, 0.3, 0.9, 0.1])
    for t in TURNS:
        agent.observe(t)
    assert [r["turn_id"] for r in agent._rag] == ["S1_T02", "S1_T03", "S1_T04"]
    assert [e["turn_id"] for e in agent._epi] == ["S1_T03", "S1_T04"]
    dests = [(r["turn_id"], r["class"], r["destinations"]) for r in agent._routing["ingest"]]
    assert dests == [("S1_T01", 0, []), ("S1_T02", 1, ["rag"]),
                     ("S1_T03", 2, ["rag", "epi"]), ("S1_T04", 2, ["rag", "epi"])]
    # the saved state of each ingest turn is stored as text
    assert len(agent._state_after) == 4
    assert agent._state_after["S1_T04"] == "state of S1_T04"


def test_class_1_router_gate(cfg, embedder, settings):
    agent = make_agent(cfg, embedder, settings, scores=[0.25, 0.25], probs=[0.9, 0.1])
    agent.observe(TURNS[0])
    agent.observe(TURNS[1])
    assert [e["turn_id"] for e in agent._epi] == ["S1_T01"]
    assert [r["turn_id"] for r in agent._rag] == ["S1_T02"]


def test_no_router_sends_class_2_to_both_and_class_1_to_rag(cfg, embedder, settings):
    agent = make_agent(cfg, embedder, settings, configuration="no_router",
                       scores=[0.9, 0.25], probs=[0.1, 0.9])
    agent.observe(TURNS[0])
    agent.observe(TURNS[1])
    assert [e["turn_id"] for e in agent._epi] == ["S1_T01"]
    assert [r["turn_id"] for r in agent._rag] == ["S1_T01", "S1_T02"]


def test_no_scorer_treats_every_turn_as_class_2(cfg, embedder, settings):
    agent = make_agent(cfg, embedder, settings, configuration="no_scorer",
                       scores=[0.01, 0.01], probs=[0.9, 0.1])
    agent.observe(TURNS[0])
    agent.observe(TURNS[1])
    assert [e["turn_id"] for e in agent._epi] == ["S1_T01", "S1_T02"]
    assert [r["turn_id"] for r in agent._rag] == ["S1_T01", "S1_T02"]
    assert all(r["class_used"] == 2 for r in agent._routing["ingest"])


# --- query-side behavior -------------------------------------------------------
def test_empty_stores_give_no_memories(cfg, embedder, settings):
    agent = make_agent(cfg, embedder, settings)
    memories, record = agent.retrieve(query("Q_S1", "Where did I move?"))
    assert memories == NO_MEMORIES
    rec = record.strategy_specific
    assert rec["tokens_used"] == {"rag": 0, "epi": 0}
    assert rec["lines_total"] == {"rag": 0, "epi": 0}


def test_generate_answers_and_logs_prompt_tokens(cfg, embedder, settings):
    agent = make_agent(cfg, embedder, settings)
    q = query("Q_S1", "Where did I move?")
    memories, _ = agent.retrieve(q)
    gen = agent.generate(q, memories)
    assert "<output>" in gen.response
    logged = agent._routing["query"][-1]
    assert logged["turn_id"] == "Q_S1"
    assert logged["total_prompt_tokens"] == agent.parts.counter.count(gen.prompt) > 0


def test_same_turn_in_both_stores_appears_once(cfg, embedder, settings):
    agent = make_agent(cfg, embedder, settings, scores=[0.25], probs=[0.3])
    agent.observe(TURNS[0])  # class 1 -> RAG
    assert [r["turn_id"] for r in agent._rag] == ["S1_T01"]
    # Force the same turn into the episodic store as well (the normal gate never does this)
    vec = np.array(embedder.embed32([TURNS[0].observation])[0], dtype=np.float32)
    agent._epi.append({"turn_id": "S1_T01", "text": TURNS[0].observation, "vec": vec, "importance": 0.9})
    memories, record = agent.retrieve(query("Q_S1", "Where did I move to Berlin?"))
    assert memories.count("[rag_S1_T01 |") == 1
    assert "[epi_S1_T01 |" not in memories
    assert record.strategy_specific["episodic_deduplicated"] == 1


def test_query_writes_nothing(cfg, embedder, settings):
    agent = make_agent(cfg, embedder, settings,
                       scores=[0.9, 0.25, 0.9], probs=[0.9, 0.3, 0.1])
    for t in TURNS[:3]:
        agent.observe(t)
    before = agent.get_state_snapshot()
    rag_before, epi_before = list(agent._rag), list(agent._epi)
    n_ingest = len(agent._routing["ingest"])
    q = query("Q_S1", "Where did I move?")
    memories, _ = agent.retrieve(q)
    agent.generate(q, memories)
    assert agent.get_state_snapshot() == before
    assert agent._rag == rag_before and agent._epi == epi_before
    assert len(agent._routing["ingest"]) == n_ingest


def test_fresh_stores_per_session_and_reset(cfg, embedder, settings):
    agent = make_agent(cfg, embedder, settings, scores=[0.9, 0.25], probs=[0.9, 0.3])
    agent.observe(TURNS[0])
    agent.observe(TURNS[1])
    assert agent.get_state_snapshot()["ingested_turns"] == 2
    fresh = make_agent(cfg, embedder, settings)
    assert fresh.get_state_snapshot()["ingested_turns"] == 0
    assert fresh.get_state_snapshot()["rag_turn_ids"] == []
    agent.reset()
    snap = agent.get_state_snapshot()
    assert snap["ingested_turns"] == 0 and snap["rag_turn_ids"] == [] and snap["episodic_turn_ids"] == []
    assert snap["mem1_state_turn"] is None


def test_resume_gives_same_decisions(cfg, embedder, settings, tmp_path):
    scores = [0.05, 0.25, 0.9, 0.9]
    probs = [0.3, 0.3, 0.9, 0.1]

    straight = make_agent(cfg, embedder, settings, scores=scores, probs=probs)
    for t in TURNS:
        straight.observe(t)
    memories_a, _ = straight.retrieve(QUESTION)
    straight.generate(QUESTION, memories_a)

    first = make_agent(cfg, embedder, settings, scores=scores[:2], probs=probs[:2])
    first.observe(TURNS[0])
    first.observe(TURNS[1])
    first.export_state(tmp_path / "ckpt")

    resumed = make_agent(cfg, embedder, settings, scores=scores[2:], probs=probs[2:])
    resumed.restore_state(tmp_path / "ckpt")
    resumed.observe(TURNS[2])
    resumed.observe(TURNS[3])
    memories_b, _ = resumed.retrieve(QUESTION)
    resumed.generate(QUESTION, memories_b)

    assert resumed._routing["ingest"] == straight._routing["ingest"]
    assert resumed._routing["query"] == straight._routing["query"]
    assert resumed.get_state_snapshot() == straight.get_state_snapshot()
    assert memories_b == memories_a


def test_saved_state_is_text_and_not_budgeted(cfg, embedder, settings):
    import hashlib
    long_state = "\n".join(f"fact {i}: the user did thing {i} on day {i}." for i in range(300))
    agent = make_agent(cfg, embedder, settings, scores=[0.05], probs=[0.3])
    agent.observe(ingest("S1_T01", obs(1, "I moved to Berlin last week."), mem1_state=long_state))
    q = query("Q_S1", "Where did I move?")
    memories, record = agent.retrieve(q)
    rec = record.strategy_specific
    assert long_state.strip() in memories
    assert set(rec["budget"]) == {"rag", "epi"} and set(rec["tokens_used"]) == {"rag", "epi"}
    assert rec["state_tokens"] == agent.parts.counter.count(long_state) > 800
    assert rec["mem1_state_turn"] == "S1_T01"
    assert rec["mem1_state_sha256"] == hashlib.sha256(long_state.encode("utf-8")).hexdigest()
    gen = agent.generate(q, memories)
    assert long_state.strip() in gen.prompt


def test_missing_saved_state_raises(cfg, embedder, settings):
    agent = make_agent(cfg, embedder, settings)
    bare = Turn(turn_id="S1_T01", task_id="S1", observation=obs(1, "x"), role="ingest",
                metadata={"benchmark": "adamem"})
    with pytest.raises(ValueError, match="mem1_state"):
        agent.observe(bare)


def test_observe_rejects_query_and_retrieve_rejects_ingest(cfg, embedder, settings):
    agent = make_agent(cfg, embedder, settings)
    with pytest.raises(ValueError):
        agent.observe(QUESTION)
    with pytest.raises(ValueError):
        agent.retrieve(TURNS[0])
    with pytest.raises(NotImplementedError):
        agent.write(QUESTION, None)
