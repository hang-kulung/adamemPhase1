"""MAB 512-token arms (docs/MAB_CHUNK512_EVAL_PLAN.md): chunking, the serial_rule_v1 prompt variant,
the arm configs and the driver/Kaggle selection. Default prompts are covered by test_default_prompts.py."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.episodic_v2.agent import EpisodicV2Agent  # noqa: E402
from agents.mem1.agent import MEM1Agent  # noqa: E402
from agents.rag.agent import RAGAgent, SimpleEmbedder  # noqa: E402
from benchmarks import memoryagentbench as mab  # noqa: E402
from llm.qwen_wrapper import MockBackend  # noqa: E402
from runner.agent_runs import agent_variant  # noqa: E402

STRATEGIES = ("rag", "episodic", "mem1")
DATA = ROOT / "benchmarks/memoryagentbench/data/Conflict_Resolution.parquet"


class _Whitespace:
    def encode(self, text, allowed_special=None):
        return text.split()


def _session(chunk_tokens=512, n_facts=300, **kwargs):
    facts = [f"{i}. subject {i} has value {i}." for i in range(n_facts)]          # 6 tokens each
    row = {"context": "|".join(facts), "questions": ["What is subject 1?", "What is subject 2?"],
           "answers": [["1"], ["2"]], "metadata": {"source": "factconsolidation_sh_6k", "qa_pair_ids": ["a", "b"]}}
    return mab._build_session(row, 4, "factconsolidation_sh_6k", "sh", 6000, chunk_tokens, None,
                              _Whitespace(), lambda text: text.split("|"), **kwargs)


def test_chunk_512_turns_ids_and_order():
    session = _session()
    session.validate()
    ingest = [t for t in session.turns if t.role == "ingest"]
    assert len(ingest) == 4                      # 85 facts (510 tokens) per chunk -> ceil(300 / 85)
    assert all(len(t.observation.split()) <= 512 for t in ingest)
    assert [t.turn_id for t in ingest] == ["C0000", "C0001", "C0002", "C0003"]
    assert " ".join(t.observation for t in ingest).split() == " ".join(
        f"{i}. subject {i} has value {i}." for i in range(300)).split()
    assert [t.role for t in session.turns] == ["ingest"] * 4 + ["query"] * 2
    assert len({t.turn_id for t in session.turns}) == len(session.turns)
    assert session.metadata["chunk_tokens"] == 512


def test_question_ids_do_not_depend_on_chunk_size():
    small, large = _session(512), _session(4096)
    key = lambda s: [(s.session_id, t.turn_id, t.observation, t.expected_answer) for t in s.turns if t.role == "query"]
    assert key(small) == key(large)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_variant_changes_query_turns_only(strategy):
    default, variant = _session(), _session(prompt_variant="serial_rule_v1", strategy=strategy)
    for a, b in zip(default.turns, variant.turns):
        assert a.observation == b.observation
        if a.role == "ingest":
            assert a.metadata == b.metadata
        else:
            assert a.metadata["benchmark_rule"] == mab._FC_RULE and "prompt_variant" not in a.metadata
            assert b.metadata["prompt_variant"] == "serial_rule_v1"
            assert b.metadata["benchmark_rule"] != mab._FC_RULE


def test_variant_needs_a_known_name_and_a_strategy():
    with pytest.raises(ValueError, match="Unknown MAB prompt_variant"):
        mab.query_rule("nope", "rag")
    with pytest.raises(ValueError, match="--strategy"):
        mab.query_rule("serial_rule_v1")


def test_variant_texts_share_the_rule_and_use_each_agent_format():
    texts = {s: mab.query_rule("serial_rule_v1", s) for s in STRATEGIES}
    assert len({t.split("\n\n")[0] for t in texts.values()}) == 1          # identical rule paragraph
    for strategy in ("rag", "episodic"):
        assert "exactly: No information available" in texts[strategy]
        assert texts[strategy].count("<memories>") == 2 and "<IS>" not in texts[strategy]
        assert texts[strategy].endswith("<output>Kaldor</output>")
    assert "1. [rag_C0000 | turn C0000] 3. The capital" in texts["rag"]
    assert "1. [epi_C0000 | episode | turn C0000] 3. The capital" in texts["episodic"]
    assert "<memories>" not in texts["mem1"] and texts["mem1"].count("</IS><output>") == 2


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_variant_prompt_equals_default_prompt_except_for_the_rule(strategy):
    def query_prompt(**kwargs):
        llm, emb = MockBackend(), SimpleEmbedder(16)
        agent = {"rag": RAGAgent, "episodic": EpisodicV2Agent}[strategy](llm, emb) if strategy != "mem1" else MEM1Agent(llm)
        session = _session(**kwargs)
        for turn in session.turns:
            if turn.role == "ingest":
                agent.observe(turn)
        query = next(t for t in session.turns if t.role == "query")
        return agent.generate(query, agent.retrieve(query)[0]).prompt

    default = query_prompt()
    variant = query_prompt(prompt_variant="serial_rule_v1", strategy=strategy)
    assert default.count(mab._FC_RULE) == 1
    assert variant == default.replace(mab._FC_RULE, mab.query_rule("serial_rule_v1", strategy))


def test_arm_configs_differ_from_the_baseline_only_as_planned():
    load = lambda v: yaml.safe_load((ROOT / f"configs/phase1_mab_{v}.yaml").read_text())
    for variant, serial, pilot in (("agents_chunk512", False, False), ("agents_chunk512_serial", True, False),
                                   ("agents_chunk512_pilot", False, True), ("agents_chunk512_serial_pilot", True, True)):
        expected = load("agents_full")
        expected["experiment"] = {"name": f"adamem_phase1_mab_{variant}", "version": variant}
        expected["benchmark"]["chunk_tokens"] = 512
        if serial:
            expected["benchmark"]["prompt_variant"] = "serial_rule_v1"
        if pilot:
            expected["benchmark"]["session_ids"] = ["mab_fc_sh_6k_r4"]
        assert load(variant) == expected, variant


def test_named_variant_folders_and_kaggle_pilot_plans():
    assert agent_variant(False, "tool_result", "agents_chunk512_pilot") == "agents_chunk512_pilot"
    assert agent_variant(False) == "agents" and agent_variant(True) == "agents_full"
    from scripts import kaggle_agent_runs as kaggle
    for name, strategies in (("mab512-pilot", ["rag", "episodic"]), ("mab512-pilot-mem1", ["mem1"])):
        plan = kaggle.plan_for(argparse.Namespace(plan=name, smoke=False, mem1_ingest=None))
        assert plan["strategies"] == strategies
        assert [s["variant"] for s in plan["steps"]] == ["agents_chunk512_pilot", "agents_chunk512_serial_pilot"]
        assert all((ROOT / f"configs/phase1_mab_{s['variant']}.yaml").is_file() and not s.get("full")
                   for s in plan["steps"])


def test_full_a1_plans_run_as_two_independent_notebooks(monkeypatch):
    from scripts import kaggle_agent_runs as kaggle
    for name, strategies in (("mab512-full", ["rag", "episodic"]), ("mab512-full-mem1", ["mem1"])):
        plan = kaggle.plan_for(argparse.Namespace(plan=name, smoke=False, mem1_ingest=None))
        assert plan["strategies"] == strategies and plan["stop_after_hours"] <= 11.0
        assert [(s["variant"], s["benchmarks"]) for s in plan["steps"]] == [("agents_chunk512", ["mab"])]
    for attr in ("STATE_PATH", "PROGRESS_SLUG", "KERNEL_SLUG", "KERNEL_TITLE"):
        monkeypatch.setattr(kaggle, attr, getattr(kaggle, attr))     # restored after the test
    before = (kaggle.STATE_PATH, kaggle.PROGRESS_SLUG, kaggle.KERNEL_SLUG)
    kaggle.use_track(None)
    assert (kaggle.STATE_PATH, kaggle.PROGRESS_SLUG, kaggle.KERNEL_SLUG) == before
    kaggle.use_track("mem1")
    after = (kaggle.STATE_PATH, kaggle.PROGRESS_SLUG, kaggle.KERNEL_SLUG)
    assert not set(before) & set(after) and kaggle.BUNDLE_STATE_PATH == before[0]
    assert kaggle.KERNEL_TITLE.lower().replace(" ", "-") == kaggle.KERNEL_SLUG   # Kaggle derives the slug


def test_invented_example_names_are_not_in_the_dataset():
    if not DATA.is_file():
        pytest.skip("MAB data not present")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = pq.read_table(DATA).to_pylist()
    corpus = " ".join(r["context"] for r in rows) + json.dumps([(r["questions"], r["answers"]) for r in rows])
    words = set(re.findall(r"\w+", corpus))
    names = "Veloria Marn Tolk Daren Hesh Ilvane Thorsk Quenbury Corvane Isel Varn Nora Quill Drossel Pellworth " \
            "Ostrel Kaldor Brenna Vost Marrowby".split()
    text = mab.query_rule("serial_rule_v1", "rag")
    assert all(n in text for n in names) and not words & set(names)
