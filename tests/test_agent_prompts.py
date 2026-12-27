"""Phase 1 agent prompts and entry points.

RAG and Episodic: own system prompts, tagged plain text, prefilled <output>, stop at </output>.
MEM1: the SFT system prompt and layout (details in test_mem1_contract.py).
Entry points: mock runs, session JSON, and the loaded-model check against a local server.
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents import prompting  # noqa: E402
from agents.episodic.agent import EpisodicAgent  # noqa: E402
from agents.episodic_v2.agent import EpisodicV2Agent  # noqa: E402
from agents.mem1.agent import MEM1Agent  # noqa: E402
from agents.rag.agent import RAGAgent, SimpleEmbedder  # noqa: E402
from llm.qwen_wrapper import GenerationResult, MockBackend  # noqa: E402
from schema.task_session import Turn  # noqa: E402


class Scripted(MockBackend):
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def generate(self, prompt, max_new_tokens, temperature, stop=None):
        self.calls.append({"prompt": prompt, "stop": stop})
        return GenerationResult(self.replies.pop(0), 1.0, 10, 2)


def _query(**metadata) -> Turn:
    return Turn("q0000", "task0", "What is the value?", expected_answer="12", role="query", metadata=metadata)


@pytest.mark.parametrize("cls,prompt_file", [(RAGAgent, "agents/rag/prompts/system.md"),
                                             (EpisodicAgent, "agents/episodic/prompts/system.md"),
                                             (EpisodicV2Agent, "agents/episodic/prompts/system.md")])
def test_base_agent_prompt_layout_prefill_and_stop(cls, prompt_file):
    llm = Scripted(["12</output>"])
    agent = cls(llm, SimpleEmbedder(16))
    gen = agent.generate(_query(), "1. [x_D1_1 | turn D1_1] Fact: 12")
    system = (ROOT / prompt_file).read_text(encoding="utf-8").strip()
    assert gen.prompt == (f"<system>\n{system}\n</system>\n\n<user>\nWhat is the value?\n</user>\n\n"
                          "<memories>\n1. [x_D1_1 | turn D1_1] Fact: 12\n</memories>\n\n")
    assert llm.calls == [{"prompt": gen.prompt + "<output>", "stop": ["</output>"]}]
    assert gen.response == "<output>12</output>"          # evaluators extract <output>...</output>
    assert gen.strategy_specific["parsed_output"] == "12" and gen.strategy_specific["format_ok"]


def test_each_agent_has_its_own_system_prompt():
    llm, emb = MockBackend(), SimpleEmbedder(16)
    rag, epi, mem1 = RAGAgent(llm, emb), EpisodicAgent(llm, emb), MEM1Agent(llm)
    systems = {rag.system_prompt, epi.system_prompt, mem1.contract.system_prompt()}
    assert len(systems) == 3 and all(systems)
    assert epi.reflection_prompt not in systems


def test_unclosed_answer_is_flagged_not_repaired():
    agent = RAGAgent(Scripted(["12 and then more text"]), SimpleEmbedder(16))
    gen = agent.generate(_query(), "")
    assert gen.response == "<output>12 and then more text"
    assert gen.strategy_specific["closed_tag"] is False and gen.strategy_specific["format_ok"] is False
    assert gen.strategy_specific["parsed_output"] is None
    assert "<memories>\n(no memories found)\n</memories>" in gen.prompt


@pytest.mark.parametrize("cls", [RAGAgent, EpisodicAgent, EpisodicV2Agent])
def test_benchmark_rule_follows_the_agent_system_prompt(cls):
    rule = "If facts conflict, use the newest fact."
    agent = cls(Scripted(["x</output>"]), SimpleEmbedder(16))
    gen = agent.generate(_query(benchmark_rule=rule), "m")
    assert gen.prompt.startswith(f"<system>\n{agent.system_prompt}\n\n{rule}\n</system>\n\n")
    assert "<user>\nWhat is the value?\n</user>" in gen.prompt


def test_reflection_is_stored_only_when_the_tag_closes():
    ok = EpisodicAgent(Scripted(["Ann met Bob on Monday.</output>"]), SimpleEmbedder(16),
                       reflection_interval_turns=2)
    ok.observe(Turn("D1_1", None, "Ann: hi Bob", role="ingest"))
    writes, gen = ok.observe(Turn("D1_2", None, "Bob: hi Ann, happy Monday", role="ingest"))
    assert [w.memory_id for w in writes] == ["epi_D1_2", "refl_D1_2"]
    assert writes[1].content == "Ann met Bob on Monday."
    assert "<episodes>\nAnn: hi Bob\nBob: hi Ann, happy Monday\n</episodes>\n\n" in gen.prompt

    bad = EpisodicAgent(Scripted(["rambling without a closing tag"]), SimpleEmbedder(16),
                        reflection_interval_turns=1)
    writes, gen = bad.observe(Turn("D1_1", None, "Ann: hi", role="ingest"))
    assert [w.memory_id for w in writes] == ["epi_D1_1"]
    assert gen.strategy_specific["reflection_stored"] is False
    assert bad.get_state_snapshot()["num_reflections"] == 0


def test_memory_lines_carry_ids_kinds_and_turns():
    llm, emb = MockBackend(), SimpleEmbedder(16)
    rag, epi = RAGAgent(llm, emb), EpisodicAgent(llm, emb, reflection_interval_turns=2)
    for i in (1, 2):
        t = Turn(f"D1_{i}", None, f"A: note {i}", role="ingest")
        rag.observe(t)
        epi.observe(t)
    rag_ctx, _ = rag.retrieve(_query())
    epi_ctx, _ = epi.retrieve(_query())
    assert all(line.split(". ", 1)[1].startswith("[rag_D1_") for line in rag_ctx.splitlines())
    assert "| reflection | turns D1_1, D1_2]" in epi_ctx and "| episode | turn D1_1]" in epi_ctx


# --- entry points ------------------------------------------------------------------
def test_entrypoints_run_the_demo_session_in_mock_mode(tmp_path):
    from entrypoints import episodic, mem1, rag
    for module in (mem1, rag, episodic):
        summary = module.run(mock=True, output_dir=tmp_path / module.STRATEGY, progress=False)
        assert [r["status"] for r in summary["results"]] == ["EVALUATED"]
        run = tmp_path / module.STRATEGY / "raw" / "demo" / "demo_s1" / module.STRATEGY / "seed0"
        conversation = json.loads((run / "conversation.json").read_text())
        assert [c["turn_id"] for c in conversation][-3:] == ["q0000", "q0001", "q0002"]
    with pytest.raises(FileExistsError):
        mem1.run(mock=True, output_dir=tmp_path / "mem1", progress=False)


def test_session_file_round_trip(tmp_path):
    from entrypoints.common import load_sessions
    data = {"session_id": "s", "turns": [
        {"turn_id": "D1_1", "role": "ingest", "observation": "A: x"},
        {"turn_id": "q0000", "role": "query", "observation": "x?", "expected_answer": "x",
         "ground_truth_evidence_turn_ids": ["D1_1"]}]}
    path = tmp_path / "s.json"
    path.write_text(json.dumps([data]))
    [session] = load_sessions(path)
    assert session.benchmark == "custom" and [t.role for t in session.turns] == ["ingest", "query"]
    data["turns"][0]["bogus"] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unknown fields"):
        load_sessions(path)


@pytest.fixture()
def model_server(monkeypatch, tmp_path):
    from remote.qwen_server import ModelHost, serve
    loads = []
    host = ModelHost(llm_factory=lambda spec: loads.append(spec) or MockBackend(),
                     embedder_factory=lambda name: SimpleEmbedder(384))
    srv = serve("127.0.0.1", 0, "tok", host)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("ADAMEM_REMOTE_URL", f"http://127.0.0.1:{srv.server_address[1]}")
    monkeypatch.setenv("ADAMEM_REMOTE_TOKEN", "tok")
    monkeypatch.setenv("ADAMEM_REMOTE_PROXY", "")
    monkeypatch.setenv("ADAMEM_REMOTE_RETRIES", "0")
    # Same models as configs/agent_models.yaml, but the adapter is a dummy file in tmp_path.
    config = yaml.safe_load((ROOT / "configs" / "agent_models.yaml").read_text())
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"dummy adapter")
    config["models"]["mem1_qwen25_7b_lora"]["adapter_path"] = str(adapter)
    # This test covers the Colab Transformers server, so MEM1 uses the run-3 entry here
    # (run 4 is served by vLLM; see tests/test_mem1_vllm.py).
    config["agents"]["mem1"]["model"] = "mem1_qwen25_7b_lora"
    config_path = tmp_path / "agent_models.yaml"
    config_path.write_text(yaml.safe_dump(config))
    yield config_path, loads
    srv.shutdown()
    srv.server_close()


def test_entrypoints_check_and_switch_the_colab_model(model_server):
    from entrypoints import mem1, rag
    from entrypoints.common import build_llm
    from llm.agent_models import load_agent_models
    from llm.model_spec import ModelMismatchError
    config_path, loads = model_server
    config = load_agent_models(config_path)
    assert mem1.check(config_path=config_path)["match"] is False          # nothing loaded yet

    build_llm("mem1", config, mock=False, switch_model=True)               # loads base + adapter
    assert mem1.check(config_path=config_path)["match"] is True
    assert rag.check(config_path=config_path)["match"] is False
    with pytest.raises(ModelMismatchError, match="switch models first"):
        build_llm("rag", config, mock=False, switch_model=False)           # validate only: refuse
    build_llm("rag", config, mock=False, switch_model=True)                # switch: reload base
    assert rag.check(config_path=config_path)["match"] is True
    build_llm("episodic", config, mock=False, switch_model=False)          # same base model: no reload
    assert [s["name"] for s in loads] == ["mem1_qwen25_7b_lora", "qwen25_7b_base"]
    assert loads[0]["adapter_sha256"] and loads[1]["adapter_path"] is None
