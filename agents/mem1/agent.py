"""MEM1 agent: one compact <IS> working state, rewritten by the fine-tuned model.

Runs on the fine-tuned model (base Qwen2.5-7B + LoRA) with the exact SFT input layout and
system prompt (configs/mem1_contract.yaml v1.3, agents/mem1/prompts/instruction_tuned.md).

Every call  : a benchmark rule (turn metadata "benchmark_rule", MAB/AMA) is appended to the
              system block after the SFT prompt.
Ingest turn : framing `tool_result` (default): <user> = the fixed ingest instruction
              (prompts/ingest_user.txt); the observation arrives as the result of a host-executed
              `read_observation` call (the host writes both the <tool_call> and the <tool_result>).
              Framing `user_observation`: <user> = "Observation: " + the observation, no tools
              (the SFT v2 LongMemEval layout). Generation stops at </IS>; MEM1 keeps the new <IS>.
              Anything after </IS> is logged and never executed.
Query turn  : <user> = question, <tools> = {"tools":[]}, <context> = {}, <IS> = current state.
              The answer is the <output> block. The state the model writes here is discarded,
              so every question sees the same post-ingest memory. There is no agent loop in
              Phase 1: a tool call at query time is a format failure.
A reply without exactly one non-empty, closed <IS> keeps the previous state (logged, never repaired).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

from agents.base import GenerationRecord, MemoryAgent, RetrievalRecord, WriteRecord
from agents.mem1.contract import Mem1Contract
from agents.prompting import BENCHMARK_RULE_KEY
from llm.qwen_wrapper import LLMBackend
from schema.task_session import Turn

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT = ROOT / "configs" / "mem1_contract.yaml"
INTERFACE = "mem1_contract_v1_3"


def _approx_token_count(text: str) -> int:
    return len(text.split())


class MEM1Agent(MemoryAgent):
    strategy_name = "mem1"

    def __init__(self, llm: LLMBackend, is_state_max_tokens: int = 512,
                 max_new_tokens: int = 512, temperature: float = 0.0,
                 contract: Optional[Mem1Contract] = None, benchmark: Optional[str] = None,
                 model_key: Optional[str] = None, query_max_new_tokens: Optional[int] = None,
                 ingest_framing: Optional[str] = None):
        self.llm = llm
        self.is_state_max_tokens = is_state_max_tokens
        self.max_new_tokens = max_new_tokens                        # ingest cap
        self.query_max_new_tokens = query_max_new_tokens or max_new_tokens
        self.temperature = temperature
        self.contract = contract or Mem1Contract.load(DEFAULT_CONTRACT)
        self.contract.system_prompt()   # fail now if the SFT prompt file was edited
        self.ingest_framing = self.contract.ingest_framing(ingest_framing)
        self.benchmark = benchmark
        self.model_key = model_key
        self.reset()

    def reset(self) -> None:
        self._is_state = ""

    # --- memory ---------------------------------------------------------------
    def retrieve(self, turn: Turn) -> tuple[str, RetrievalRecord]:
        t0 = time.perf_counter()
        ctx = self._is_state
        record = RetrievalRecord(
            turn.turn_id, turn.observation,
            [{"memory_id": "is_state", "score": 1.0, "rank": 1, "content": ctx, "source_turn_ids": []}],
            (time.perf_counter() - t0) * 1000,
            {"is_state_before": ctx, "is_state_tokens": self._state_token_count(ctx),
             "interface_mode": INTERFACE, "model_key": self.model_key})
        return ctx, record

    def _state_token_count(self, text: str) -> int:
        tokenizer = getattr(self.llm, "tokenizer", None)
        if tokenizer is not None:
            try:
                return len(tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                pass
        return _approx_token_count(text)

    # --- inputs ---------------------------------------------------------------
    def _ingest_values(self, turn: Turn) -> tuple[dict[str, Any], Optional[str]]:
        data = self.contract.data
        ingest = data["ingest"]
        bindings = data["input_sources"]
        if self.ingest_framing == "user_observation":
            # SFT v2 LongMemEval layout: the observation is the <user> message, no tools.
            return {ingest["user_source"]: self.contract.observation_user_text(turn.observation),
                    bindings["tools"]: {"tools": []},
                    bindings["state"]: self._is_state}, None
        tool = self.contract.observation_tool()
        values = {ingest["user_source"]: self.contract.ingest_user_text(),
                  bindings["tools"]: {"tools": [tool]},
                  bindings["state"]: self._is_state,
                  bindings["tool_result"]: [self.contract.make_tool_result(turn.observation)]}
        return values, self.contract.tool_call_text(tool["name"], {})

    def _query_values(self, turn: Turn) -> dict[str, Any]:
        query = self.contract.data["query"]
        return {query["user_source"]: turn.observation, query["state_source"]: self._is_state}

    # --- generation -----------------------------------------------------------
    def _diagnostics(self, response: str, mode: str) -> dict[str, Any]:
        result = self.contract.validate(response, mode=mode)
        has_tool_call = result["has_tool_call"]
        if mode == "query" and has_tool_call:
            # No agent loop in Phase 1: a tool call at query time is a format failure.
            result["format_ok"] = False
            result["query_tool_call_is_format_failure"] = True
        else:
            result["query_tool_call_is_format_failure"] = False
        parsed_state_tokens = self._state_token_count(result["parsed_is"])
        alternatives = result["parsed_outputs"]
        result.update({
            "stray_tool_call_ingest": bool(mode == "ingest" and has_tool_call),
            "tool_call_at_query": bool(mode == "query" and has_tool_call),
            "retry_used": False,
            "interface_mode": INTERFACE,
            "ingest_framing": self.ingest_framing if mode == "ingest" else None,
            "model_key": self.model_key,
            "state_token_count": parsed_state_tokens,
            "state_length_exceeded": parsed_state_tokens > self.is_state_max_tokens,
            "parsed_output": next(iter(alternatives.get(self.contract.data["query"]["answer_tag"], [])), None),
            "parsed_tool_call": next(iter(alternatives.get(self.contract.tool_call_tag, [])), None),
        })
        return result

    def _generate(self, turn: Turn, mode: str) -> GenerationRecord:
        rule = turn.metadata.get(BENCHMARK_RULE_KEY)
        if mode == "ingest":
            values, previous_call = self._ingest_values(turn)
            prompt = self.contract.render(values, mode="ingest", previous_tool_call=previous_call,
                                          system_rule=rule)
            budget, stop = self.max_new_tokens, self.contract.ingest_stop()
        else:
            prompt = self.contract.render(self._query_values(turn), mode="query", system_rule=rule)
            budget, stop = self.query_max_new_tokens, []
        generated = self.llm.generate(prompt, budget, self.temperature, stop=stop or None)
        diagnostics = self._diagnostics(generated.response, mode)
        trained_len = self.contract.data["generation"].get("trained_max_seq_len")
        prompt_tokens, completion_tokens = generated.prompt_tokens, generated.completion_tokens
        diagnostics.update({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "attention_kernel": generated.attention_kernel,
            "finish_reason": generated.finish_reason,
            "hit_token_cap": (generated.finish_reason == "length" if generated.finish_reason is not None
                              else None),
            "cache_hit": generated.cache_hit,
            "max_new_tokens": budget,
            # The actual sequence (prompt + reply) against the length the adapter was trained on.
            "over_trained_length": (prompt_tokens + (completion_tokens or 0) > trained_len
                                    if prompt_tokens is not None and trained_len else None),
            "prompt_over_trained_length": (prompt_tokens > trained_len
                                           if prompt_tokens is not None and trained_len else None),
        })
        return GenerationRecord(turn.turn_id, prompt, generated.response,
                                generated.generation_latency_ms, strategy_specific=diagnostics)

    def generate(self, turn: Turn, retrieved_context: str) -> GenerationRecord:
        # The <IS> state is read directly; `retrieved_context` (the same state) is not re-sent.
        return self._generate(turn, "query")

    def observe(self, turn: Turn) -> tuple[list[WriteRecord], Optional[GenerationRecord]]:
        t0 = time.perf_counter()
        generation = self._generate(turn, "ingest")
        return [self._apply_state(turn, generation, t0)], generation

    def write(self, turn: Turn, generation: GenerationRecord) -> list[WriteRecord]:
        return [self._apply_state(turn, generation, time.perf_counter())]

    def _apply_state(self, turn: Turn, generation: GenerationRecord, t0: float) -> WriteRecord:
        details = generation.strategy_specific
        previous = self._is_state
        parsed = details.get("parsed_is", "")
        # Only exactly one non-empty, CLOSED <IS> block may replace the previous working state. An
        # <IS> cut off at the token cap (a runaway) is a format failure: the old state is kept.
        state_ok = details.get("n_is") == 1 and bool(details.get("state_closed")) and bool(parsed.strip())
        if state_ok:
            self._is_state = parsed.strip()
        details["state_updated"] = state_ok
        details["is_state_before"] = previous
        details["is_state_after"] = self._is_state
        details["state_token_count"] = self._state_token_count(self._is_state)
        return WriteRecord(
            turn.turn_id, f"is_state_{turn.turn_id}", self._is_state, "mem1_is",
            (time.perf_counter() - t0) * 1000,
            {**details, "state_updated": state_ok})

    # --- state ----------------------------------------------------------------
    def get_state_snapshot(self) -> dict[str, Any]:
        return {"is_state": self._is_state, "is_state_tokens": _approx_token_count(self._is_state)}

    def export_state(self, out_dir) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "state.json").write_text(json.dumps({"is_state": self._is_state}), encoding="utf-8")

    def restore_state(self, in_dir) -> None:
        payload = json.loads((Path(in_dir) / "state.json").read_text(encoding="utf-8"))
        self._is_state = str(payload.get("is_state", ""))


def build_mem1_agent(llm: LLMBackend, params: dict[str, Any], registry_content: Optional[dict[str, Any]],
                     project_root: str | Path, benchmark: str, temperature: float) -> MEM1Agent:
    """Construct the MEM1 agent (contract only; the legacy prompt interface was removed).

    `registry_content` may name a different contract file under mem1.contract_file."""
    model_params = (registry_content or {}).get("mem1", {})
    contract_path = Path(model_params.get("contract_file", DEFAULT_CONTRACT))
    if not contract_path.is_absolute():
        contract_path = Path(project_root) / contract_path
    model_key = (registry_content or {}).get("agents", {}).get("mem1")
    return MEM1Agent(llm, params.get("is_state_max_tokens", 512), params.get("max_new_tokens", 512),
                     temperature, contract=Mem1Contract.load(contract_path),
                     benchmark=benchmark, model_key=model_key,
                     query_max_new_tokens=params.get("query_max_new_tokens"),
                     ingest_framing=params.get("ingest_framing"))
