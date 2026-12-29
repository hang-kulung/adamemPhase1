"""Episodic v2: LLM ratings, importance-triggered summaries, ranking, saved replies (no model)."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.episodic_v2.agent import (EpisodicV2Agent, FALLBACK_IMPORTANCE, build_episodic_v2_agent,
                                       parse_rating, prepare_episodic_config)
from agents.episodic_v2.llm_cache import CACHE_ENV, LLMCallCache, open_cache
from llm.qwen_wrapper import GenerationResult, MockBackend
from runner.agent_runs import resolve_model
from schema.task_session import Turn

QUERY = Turn("q1", "q", "query", role="query")


class Embedder:
    """Text 'name|0.9|7' has cosine 0.9 with the query (and is rated 7 by the fake LLM)."""

    def encode(self, text):
        s = 1.0 if text == "query" else float(text.split("|")[1])
        return np.asarray([s, np.sqrt(1.0 - s * s)], dtype=np.float32)


class FakeLLM(MockBackend):
    def __init__(self, summary="summary|0.5</output>"):
        self.ratings, self.reflections, self.summary = [], [], summary

    def generate(self, prompt, max_new_tokens, temperature, stop=None):
        assert temperature == 0.0
        if prompt.endswith("<output>"):
            assert stop == ["</output>"]
            self.reflections.append(prompt)
            return GenerationResult(self.summary, 1.0)
        self.ratings.append(prompt)
        return GenerationResult(prompt.split("Memory: ")[1].split("\n")[0].split("|")[2], 1.0)


def make(llm=None, **kwargs):
    return EpisodicV2Agent(llm or FakeLLM(), Embedder(), **kwargs)


def feed(agent, ratings, start=1, sim=0.5):
    return [agent.observe(Turn(f"D1_{i}", None, f"m{i}|{sim}|{r}", role="ingest"))
            for i, r in enumerate(ratings, start)]


@pytest.mark.parametrize("reply, expected", [
    ("8", 8), ("10", 10), (" Rating: 7", 7), ("8/10", 8), ("7.", 7), ("On a scale of 1 to 10, 6", 6),
    ("On a scale of 1 to 10,", None), ("0", None), ("15", None), ("7.5", None), ("mundane", None), ("", None)])
def test_parse_rating(reply, expected):
    assert parse_rating(reply) == expected


def test_unreadable_rating_falls_back_and_is_logged():
    details = feed(make(), ["unclear"])[0][0][0].strategy_specific
    assert details["importance"] == FALLBACK_IMPORTANCE and details["rating_ok"] is False
    assert details["rating_response"] == "unclear"


def test_reflects_exactly_at_75_on_new_messages_only_with_one_call():
    llm = FakeLLM()
    agent = make(llm)
    out = feed(agent, [10] * 7 + [4])                       # 74: not yet
    assert not llm.reflections and all(gen is None for _, gen in out)
    writes, generation = feed(agent, [1], start=9)[0]       # 75
    assert len(llm.reflections) == 1 and len(llm.ratings) == 9
    assert [w.memory_id for w in writes] == ["epi_D1_9", "refl_D1_9"]
    details = writes[1].strategy_specific
    assert details["is_reflection"] and details["source_turn_ids"] == [f"D1_{i}" for i in range(1, 10)]
    assert details["source_importance_sum"] == 75 and details["importance"] == pytest.approx(75 / 9)
    assert writes[1].content == "summary|0.5"
    assert generation.prompt.startswith(f"<system>\n{agent.reflection_prompt}\n</system>\n\n<records>\nm1|")
    assert llm.reflections[0] == generation.prompt + "<output>"
    assert generation.strategy_specific["is_reflection_call"] and generation.strategy_specific["reflection_stored"]
    assert agent.get_state_snapshot() == {"num_episodes": 10, "num_reflections": 1,
                                          "importance_since_reflection": 0}
    feed(agent, [10] * 7, start=10)                         # the reflection's own rating does not count
    assert len(llm.reflections) == 1
    feed(agent, [5], start=17)
    assert len(llm.reflections) == 2
    second = llm.reflections[1].rsplit("<records>", 1)[1]
    assert "m10|" in second and "m9|" not in second and "summary|" not in second


@pytest.mark.parametrize("summary", ["  </output>", "cut off before the tag closes"])
def test_empty_or_unclosed_summary_is_not_stored_but_resets_the_total(summary):
    agent = make(FakeLLM(summary=summary), reflection_importance_threshold=10)
    writes, generation = feed(agent, [10])[0]
    assert len(writes) == 1 and generation.strategy_specific["reflection_stored"] is False
    assert agent.get_state_snapshot() == {"num_episodes": 1, "num_reflections": 0,
                                          "importance_since_reflection": 0}


def test_score_matches_hand_calculation():
    agent = make()
    for i, (sim, rating) in enumerate([(0.9, 2), (0.1, 10), (0.5, 4)], 1):
        agent.observe(Turn(f"D1_{i}", None, f"m{i}|{sim}|{rating}", role="ingest"))
    context, record = agent.retrieve(QUERY)
    items = {i["memory_id"]: i for i in record.retrieved_items}
    middle = (0.99 - 0.99 ** 2) / (1 - 0.99 ** 2)           # newest has decay 0.99**0
    assert items["epi_D1_1"]["score"] == pytest.approx(0.5 * 0 + 3 * 1 + 2 * 0)
    assert items["epi_D1_2"]["score"] == pytest.approx(0.5 * middle + 3 * 0 + 2 * 1)
    assert items["epi_D1_3"]["score"] == pytest.approx(0.5 * 1 + 3 * 0.5 + 2 * 0.25)
    assert [i["memory_id"] for i in record.retrieved_items] == ["epi_D1_1", "epi_D1_3", "epi_D1_2"]
    assert (items["epi_D1_1"]["recency_score"] < items["epi_D1_2"]["recency_score"]
            < items["epi_D1_3"]["recency_score"])
    assert context.splitlines()[0] == "1. [epi_D1_1 | episode | turn D1_1] m1|0.9|2"


def test_empty_and_single_memory_stores():
    agent = make()
    assert agent.retrieve(QUERY)[0] == "(no memories found)" and agent.retrieve(QUERY)[1].retrieved_items == []
    feed(agent, [5])
    assert [i["memory_id"] for i in agent.retrieve(QUERY)[1].retrieved_items] == ["epi_D1_1"]


def test_identical_calls_are_made_once_even_after_reloading_from_disk(tmp_path):
    path = tmp_path / "cache" / "m.jsonl"
    first = FakeLLM()
    cache = LLMCallCache(path, "model-a")
    for _ in range(2):                                      # two sessions sharing a conversation
        feed(make(first, cache=cache, reflection_importance_threshold=20), [10, 10, 3])
    assert len(first.ratings) == 3 and len(first.reflections) == 1
    assert cache.calls == {"rating": 3, "reflection": 1} and cache.reused == {"rating": 3, "reflection": 1}

    with path.open("a") as f:
        f.write('{"key": "cut o')                           # interrupted write
    later = FakeLLM()
    out = feed(make(later, cache=LLMCallCache(path, "model-a"), reflection_importance_threshold=20),
               [10, 10, 3, 4])
    assert len(later.ratings) == 1 and not later.reflections
    assert out[0][0][0].strategy_specific["rating_cached"] and not out[3][0][0].strategy_specific["rating_cached"]
    reloaded = FakeLLM()                                    # the entry after the cut-off line is readable
    feed(make(reloaded, cache=LLMCallCache(path, "model-a"), reflection_importance_threshold=20), [10, 10, 3, 4])
    assert not reloaded.ratings

    other = FakeLLM()
    feed(make(other, cache=LLMCallCache(path, "model-b")), [10])
    assert len(other.ratings) == 1                          # another model never reuses these ratings


def test_resume_continues_the_total_and_leaves_the_checkpoint_unchanged(tmp_path):
    ratings = [10] * 9 + [3, 6]
    full = make()
    feed(full, ratings)
    full.export_state(tmp_path)
    before = hashlib.sha256((tmp_path / "episodes.sqlite").read_bytes()).hexdigest()
    resumed = make()
    resumed.restore_state(tmp_path)
    assert resumed.get_state_snapshot() == full.get_state_snapshot()
    assert resumed.get_state_snapshot()["importance_since_reflection"] == 19
    for agent in (full, resumed):
        feed(agent, [10] * 6, start=12)
    assert resumed.get_state_snapshot() == full.get_state_snapshot()
    assert resumed.get_state_snapshot()["num_reflections"] == 2
    assert resumed.retrieve(QUERY)[1].retrieved_items == full.retrieve(QUERY)[1].retrieved_items
    assert hashlib.sha256((tmp_path / "episodes.sqlite").read_bytes()).hexdigest() == before


def test_reset_clears_memory():
    agent = make()
    feed(agent, [10] * 8)
    agent.reset()
    assert agent.get_state_snapshot() == {"num_episodes": 0, "num_reflections": 0,
                                          "importance_since_reflection": 0}


@pytest.mark.parametrize("kwargs", [{"retrieval_weights": {"recency": 1}}, {"recency_decay": 0},
                                    {"reflection_importance_threshold": 0}])
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        make(**kwargs)


def _load(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_old_configs_are_rejected_unless_episodic_is_not_run():
    config = _load("phase1_locomo_dev.yaml")
    with pytest.raises(ValueError, match="previous Episodic version"):
        prepare_episodic_config(config)
    config["strategies"] = ["rag"]
    prepare_episodic_config(config)
    assert "_episodic_importance" not in config


def test_phase5_configs_build_the_agent():
    paths = sorted((ROOT / "configs").glob("phase5_*.yaml"))
    assert len(paths) == 9
    for path in paths:
        config = _load(path.name)
        prepare_episodic_config(config)
        assert config["_episodic_version"] == "episodic_v2"
        assert config["_episodic_importance"]["rule_name"] == "llm_rating_v1"
        agent = build_episodic_v2_agent(FakeLLM(), Embedder(), config["episodic"], LLMCallCache())
        assert agent.reflection_importance_threshold == 75 and agent.recency_decay == 0.99
        assert agent.retrieval_weights == {"recency": 0.5, "relevance": 3.0, "importance": 2.0}


def test_cache_file_depends_on_the_model_and_mock_runs_write_nothing(tmp_path):
    config = _load("phase5_locomo_dev.yaml")
    small = open_cache(config, tmp_path)
    assert small.path.parent == tmp_path / "outputs" / "episodic_cache"
    config["model"]["hf_name"] = "Qwen/Qwen2.5-7B"
    assert open_cache(config, tmp_path).path != small.path
    config["model"]["generation_backend"] = "mock"
    mock = open_cache(config, tmp_path)
    feed(make(cache=mock), [5])
    assert mock.path is None and list(tmp_path.iterdir()) == []


AGENT_CONFIGS = sorted(p.name for p in (ROOT / "configs").glob("phase1_*_agents*.yaml"))


@pytest.mark.parametrize("name", AGENT_CONFIGS)
def test_agent_model_configs_run_episodic_v2(name, tmp_path, monkeypatch):
    """Includes the MAB 512-token arms: the files are frozen, the v2 settings come from agent_models.yaml."""
    monkeypatch.delenv(CACHE_ENV, raising=False)
    config, before = _load(name), _load(name)
    resolve_model(config, "episodic", mock=False)
    config["strategies"] = ["episodic"]
    prepare_episodic_config(config)
    assert config["_episodic_version"] == "episodic_v2" and config["benchmark"] == before["benchmark"]
    agent = build_episodic_v2_agent(FakeLLM(), Embedder(), config["episodic"], LLMCallCache())
    assert (agent.reflection_importance_threshold, agent.recency_decay, agent.top_k) == (75, 0.99, 5)
    assert agent.retrieval_weights == {"recency": 0.5, "relevance": 3.0, "importance": 2.0}
    assert open_cache(config, tmp_path).path.name.startswith("Qwen-Qwen2.5-7B__")
    monkeypatch.setenv(CACHE_ENV, str(tmp_path / "run" / "c.jsonl"))
    assert open_cache(config, tmp_path).path == tmp_path / "run" / "c.jsonl"


def test_kaggle_pilot_plan_runs_one_sample_per_benchmark():
    import argparse
    from scripts import kaggle_agent_runs as kaggle
    plan = kaggle.plan_for(argparse.Namespace(plan="epi2-pilot", smoke=False, mem1_ingest=None))
    assert plan["strategies"] == ["episodic"] and plan["model"] == "qwen25_7b_base"
    picked = {b: _load(f"phase1_{b}_{step.get('variant', 'agents')}.yaml")["benchmark"]
              for step in plan["steps"] for b in step["benchmarks"]}
    assert set(picked) == {"locomo", "ama", "adamem", "mab"} and picked["locomo"]["num_windows"] == 1
    assert all(len(picked[b]["session_ids"]) == 1 for b in ("ama", "adamem", "mab"))
    assert picked["mab"]["chunk_tokens"] == 512


def test_rag_runs_keep_their_config_block():
    config = _load("phase1_mab_agents_chunk512.yaml")
    resolve_model(config, "rag", mock=True)
    assert config["episodic"] == _load("phase1_mab_agents_chunk512.yaml")["episodic"]


def test_parallel_sessions_share_one_cache_file(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    path, llm = tmp_path / "c.jsonl", FakeLLM()
    cache = LLMCallCache(path, "m")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda k: feed(make(llm, cache=cache), [5] * 20, start=100 * k), range(8)))
    again = FakeLLM()
    reloaded = LLMCallCache(path, "m")
    for k in range(8):
        feed(make(again, cache=reloaded), [5] * 20, start=100 * k)
    assert not again.ratings and not again.reflections


def test_cache_uses_the_registry_model_that_serves_episodic(tmp_path):
    from llm.model_registry import attach_model_registry_metadata, load_model_registry
    config = _load("phase5_locomo_episodic_v2_7b.yaml")
    attach_model_registry_metadata(config, load_model_registry(config, ROOT))
    assert open_cache(config, tmp_path).path.name.startswith("Qwen-Qwen2.5-7B__")


@pytest.mark.parametrize("name", ["locomo", "adamem", "mab", "ama", "pilot"])
def test_runners_only_use_v2(name):
    source = (ROOT / "scripts" / f"run_{name}.py").read_text(encoding="utf-8")
    assert "agents.episodic_v2" in source and "agents.episodic." not in source
