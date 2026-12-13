"""MEM1 on SFT run 4: contract v1.3 ingest framings / stop / closed-state rule, the vLLM backend
(no server: fake HTTP), the response cache, run-config overlay, and the parallel runner."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.mem1.agent import MEM1Agent  # noqa: E402
from agents.mem1.contract import ContractError, Mem1Contract  # noqa: E402
from llm.qwen_wrapper import GenerationResult, MockBackend  # noqa: E402
from llm.vllm_backend import ResponseCache, VllmBackend, VllmBackendError, check_merged_identity  # noqa: E402
from schema.task_session import Turn  # noqa: E402

CONTRACT = Mem1Contract.load(ROOT / "configs" / "mem1_contract.yaml")


class Scripted(MockBackend):
    def __init__(self, responses, finish=None):
        self.responses, self.finish, self.calls = list(responses), finish, []

    def generate(self, prompt, max_new_tokens, temperature, stop=None):
        self.calls.append({"prompt": prompt, "max_new_tokens": max_new_tokens, "stop": stop})
        return GenerationResult(self.responses.pop(0), 1.0, 100, 10, finish_reason=self.finish)


# --- contract v1.3 / agent ------------------------------------------------------------------
def test_user_observation_framing_matches_the_sft_v2_history_layout():
    agent = MEM1Agent(Scripted([]), contract=CONTRACT, ingest_framing="user_observation")
    agent._is_state = "USER: lives in Kathmandu"
    values, call = agent._ingest_values(Turn("D1_1", None, "[1 May 2023] Ana: I adopted a cat.", role="ingest"))
    assert call is None
    text = CONTRACT.render(values, mode="ingest")
    body = text.split("</system>\n\n", 1)[1]
    assert body == ("<user>\nObservation: [1 May 2023] Ana: I adopted a cat.\n</user>\n\n"
                    "<tools>\n{\"tools\":[]}\n</tools>\n\n<context>\n{}\n</context>\n\n"
                    "<IS>\nUSER: lives in Kathmandu\n</IS>")
    assert "read_observation" not in text and "<tool_result>" not in text


def test_unknown_framing_is_refused():
    with pytest.raises(ContractError):
        MEM1Agent(Scripted([]), contract=CONTRACT, ingest_framing="chat")


def test_ingest_stops_at_closing_state_and_state_only_reply_is_valid():
    backend = Scripted(["<IS>fact A</IS>"])
    agent = MEM1Agent(backend, contract=CONTRACT, max_new_tokens=2048, query_max_new_tokens=2560)
    writes, gen = agent.observe(Turn("D1_1", None, "A", role="ingest"))
    assert backend.calls[0]["stop"] == ["</IS>"] and backend.calls[0]["max_new_tokens"] == 2048
    d = writes[0].strategy_specific
    assert d["format_ok"] and d["state_updated"] and d["ingest_framing"] == "tool_result"
    assert agent.get_state_snapshot()["is_state"] == "fact A"
    # A query reply without <output> is still a format failure; query uses its own budget, no stop.
    backend.responses.append("<IS>fact A</IS>")
    q = agent.generate(Turn("q1", "t", "What?", role="query"), "")
    assert backend.calls[1]["stop"] is None and backend.calls[1]["max_new_tokens"] == 2560
    assert q.strategy_specific["format_ok"] is False


def test_runaway_unclosed_state_keeps_the_previous_state():
    backend = Scripted(["<IS>fact A</IS>", "<IS>fact A\nPROVIDED: x; y; z; x; y; z; x"], finish="length")
    agent = MEM1Agent(backend, contract=CONTRACT)
    agent.observe(Turn("D1_1", None, "A", role="ingest"))
    writes, _ = agent.observe(Turn("D1_2", None, "B", role="ingest"))
    d = writes[0].strategy_specific
    assert d["state_closed"] is False and d["state_updated"] is False and d["format_ok"] is False
    assert d["hit_token_cap"] is True
    assert agent.get_state_snapshot()["is_state"] == "fact A"


# --- vLLM backend -----------------------------------------------------------------------------
class FakeTokenizer:
    eos_token_id = 151643

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": list(range(len(text.split())))}

    def encode(self, text, add_special_tokens=False):
        return self(text)["input_ids"]


def make_backend(tmp_path=None, max_model_len=100, text="<IS>s</IS>", finish="stop"):
    posts = []

    def post(path, payload):
        posts.append((path, payload))
        return {"choices": [{"text": " " + text + "\n", "finish_reason": finish}],
                "usage": {"prompt_tokens": len(payload["prompt"]), "completion_tokens": 7}}

    cache = ResponseCache(tmp_path / "c.sqlite") if tmp_path else None
    spec = {"hf_name": "Qwen/Qwen2.5-7B", "adapter_sha256": "abc", "dtype": "float16",
            "quantization": "none", "prompt_format": "raw"}
    return VllmBackend(spec, url="http://x", served_model="mem1", tokenizer=FakeTokenizer(),
                       max_model_len=max_model_len, cache=cache, post=post), posts


def test_vllm_request_is_token_ids_greedy_with_stop_and_clamped_budget():
    backend, posts = make_backend(max_model_len=100)
    out = backend.generate("a b c d e", 2048, 0.0, stop=["</IS>"])
    path, payload = posts[0]
    assert path == "/v1/completions" and payload["prompt"] == [0, 1, 2, 3, 4]
    assert payload["max_tokens"] == 95                         # room left in max_model_len
    assert payload["stop"] == ["</IS>"] and payload["include_stop_str_in_output"] is True
    assert payload["stop_token_ids"] == [151643] and payload["temperature"] == 0.0
    assert out.response == "<IS>s</IS>" and out.finish_reason == "stop" and out.cache_hit is False
    assert backend.supports_hidden_states is False
    with pytest.raises(VllmBackendError):
        backend.extract_hidden_state("p", "r")
    with pytest.raises(VllmBackendError, match="does not fit"):
        backend.generate(" ".join(["w"] * 100), 10, 0.0)


def test_response_cache_reuses_identical_greedy_requests_only(tmp_path):
    backend, posts = make_backend(tmp_path)
    first = backend.generate("same prompt", 50, 0.0, stop=["</IS>"])
    again = backend.generate("same prompt", 50, 0.0, stop=["</IS>"])
    assert len(posts) == 1 and again.cache_hit and again.response == first.response
    assert again.completion_tokens == first.completion_tokens
    backend.generate("same prompt", 50, 0.0)              # different stop -> different request
    backend.generate("same prompt", 50, 0.7)              # sampling -> never cached
    backend.generate("same prompt", 50, 0.7)
    assert len(posts) == 4 and len(backend.cache) == 2


def test_merged_identity_is_checked(tmp_path):
    with pytest.raises(VllmBackendError, match="merge_meta.json"):
        check_merged_identity(str(tmp_path), "abc")
    (tmp_path / "merge_meta.json").write_text(json.dumps({"adapter_sha256": "other"}))
    with pytest.raises(VllmBackendError, match="holds a merge of adapter"):
        check_merged_identity(str(tmp_path), "abc")
    (tmp_path / "merge_meta.json").write_text(json.dumps({"adapter_sha256": "abc"}))
    assert check_merged_identity(str(tmp_path), "abc")["adapter_sha256"] == "abc"


# --- run config ---------------------------------------------------------------------------------
def test_resolve_model_overlays_mem1_settings_and_picks_vllm(monkeypatch):
    from runner.agent_runs import MEM1_INGEST_ENV, agent_variant, resolve_model
    if not (ROOT / "weights" / "best_adapter_run04" / "adapter_model.safetensors").is_file():
        pytest.skip("run 4 adapter not present")
    monkeypatch.setenv(MEM1_INGEST_ENV, "user_observation")
    config = {"model": {"source": "agent_models", "temperature": 0.0, "max_new_tokens": 256},
              "mem1": {"is_state_max_tokens": 512, "max_new_tokens": 1024}}
    resolve_model(config, "mem1", mock=False)
    assert config["model"]["generation_backend"] == "vllm" and config["model"]["serving"] == "vllm"
    assert config["model"]["adapter_sha256"]
    assert config["mem1"] == {"is_state_max_tokens": 1000, "max_new_tokens": 2048,
                              "query_max_new_tokens": 2560, "ingest_framing": "user_observation"}
    rag = {"model": {"source": "agent_models"}, "mem1": {"x": 1}}
    resolve_model(rag, "rag", mock=False)
    assert rag["model"]["generation_backend"] == "remote" and rag["mem1"] == {"x": 1}
    assert agent_variant(False, "user_observation") == "agents_obs"
    assert agent_variant(True, "tool_result") == "agents_full"


# --- parallel runner ----------------------------------------------------------------------------
def test_parallel_runner_groups_by_source_session_and_defers_hidden_states(tmp_path, monkeypatch):
    import threading

    from runner.experiment_runner import SESSION_WORKERS_ENV, run_phase1
    from schema.task_session import TaskSession

    class NoHidden(MockBackend):
        supports_hidden_states = False

        def extract_hidden_state(self, *a, **k):
            raise AssertionError("must not be called")

    order: dict[str, list[str]] = {}
    lock = threading.Lock()

    def builder(strategy):
        agent = MEM1Agent(NoHidden(), contract=CONTRACT)
        real = agent.observe

        def observe(turn):
            with lock:
                order.setdefault(threading.current_thread().name, []).append(turn.turn_id)
            return real(turn)
        agent.observe = observe
        return agent

    sessions = []
    for src in ("S1", "S2"):
        for task in ("T1", "T2"):
            sid = f"{src}__{task}"
            sessions.append(TaskSession(session_id=sid, benchmark="adamem", task_type="factual_recall",
                                        reward_type="dense", turns=[
                                            Turn(f"{sid}_D1", None, f"obs {sid}", role="ingest"),
                                            Turn(f"{sid}_q", sid, "question?", role="query",
                                                 expected_answer="x", metadata={"metric": "mab_match"})],
                                        metadata={"source_session_id": src}))
    monkeypatch.setenv(SESSION_WORKERS_ENV, "2")
    results = run_phase1(sessions, [1], ["mem1"], builder, NoHidden(), tmp_path, {"evaluation": {}}, "h",
                         write_comparisons=False)
    assert [c["session_id"] for c in results] == [f"{s.session_id}__seed1" for s in sessions]
    for ids in order.values():                    # one group per thread, its tasks in order
        assert ids in (["S1__T1_D1", "S1__T2_D1"], ["S2__T1_D1", "S2__T2_D1"],
                       ["S1__T1_D1", "S1__T2_D1", "S2__T1_D1", "S2__T2_D1"],
                       ["S2__T1_D1", "S2__T2_D1", "S1__T1_D1", "S1__T2_D1"])
    for s in sessions:
        run = tmp_path / "raw" / "adamem" / s.session_id / "mem1" / "seed1"
        assert json.loads((run / "status.json").read_text())["status"] == "EVALUATED"
        assert not list((run / "hidden_states").glob("*.npy"))
