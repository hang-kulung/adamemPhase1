"""MEM1-style agent: one compact <IS> working-state string rewritten by the model.

Ingest turn : one LLM call rewrites <IS> to include the new message (observe).
Query turn  : the post-ingest <IS> is the context; the answer is generated; the state is NOT
              updated (query turns never call write), so every question sees the same memory.
Legacy turn : answer + updated <IS> in one response, parsed in write().
A failed parse keeps the previous state and logs format_ok=False (never saves refusals as memory).
"""
from __future__ import annotations

import time
import json
from pathlib import Path
from typing import Any, Optional

from agents.base import GenerationRecord, MemoryAgent, RetrievalRecord, WriteRecord
from agents.mem1.contract import Mem1Contract
from llm.qwen_wrapper import LLMBackend
from schema.task_session import Turn


def _approx_token_count(text: str) -> int:
    return len(text.split())


class MEM1Agent(MemoryAgent):
    strategy_name = "mem1"

    def __init__(self, llm: LLMBackend, is_state_max_tokens: int = 512,
                 max_new_tokens: int = 512, temperature: float = 0.0,
                 interface: str = "legacy_prompt", contract: Optional[Mem1Contract] = None,
                 prompt_profile: str = "tuned", benchmark: Optional[str] = None,
                 model_key: Optional[str] = None):
        self.llm = llm
        self.is_state_max_tokens = is_state_max_tokens
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.interface = interface
        self.contract = contract
        self.prompt_profile = prompt_profile
        self.benchmark = benchmark
        self.model_key = model_key
        if interface not in {"legacy_prompt", "contract_v1_1"}:
            raise ValueError(f"Unsupported MEM1 interface: {interface}")
        if interface == "contract_v1_1" and contract is None:
            raise ValueError("contract_v1_1 requires a loaded Mem1Contract")
        self.reset()

    def reset(self) -> None:
        self._is_state = ""

    @staticmethod
    def _extract_is_block(response: str) -> Optional[str]:
        if "<IS>" in response and "</IS>" in response:
            return response.split("<IS>", 1)[1].split("</IS>", 1)[0].strip()
        return None

    def _cap(self, text: str) -> str:
        words = text.split()
        return " ".join(words[-self.is_state_max_tokens:])  # keep the newest words

    def retrieve(self, turn: Turn) -> tuple[str, RetrievalRecord]:
        t0 = time.perf_counter()
        ctx = self._is_state
        record = RetrievalRecord(
            turn.turn_id, turn.observation,
            [{"memory_id": "is_state", "score": 1.0, "rank": 1, "content": ctx, "source_turn_ids": []}],
            (time.perf_counter() - t0) * 1000,
            {"is_state_before": ctx, "is_state_tokens": self._state_token_count(ctx),
             **({"interface_mode": self.interface, "model_key": self.model_key,
                 "prompt_profile": self.prompt_profile}
                if self.interface == "contract_v1_1" else {})})
        return ctx, record

    def _state_token_count(self, text: str) -> int:
        tokenizer = getattr(self.llm, "tokenizer", None)
        if tokenizer is not None:
            try:
                return len(tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                pass
        return _approx_token_count(text)

    def _contract_values(self, turn: Turn, mode: str) -> dict[str, Any]:
        assert self.contract is not None
        data = self.contract.data
        bindings = data["input_sources"]
        values: dict[str, Any] = {}
        if mode == "ingest":
            user_source = data["ingest"]["user_source"]
            user_text = self.contract.ingest_user_text()
            observation = turn.observation
            task_benchmark = data["ingest"].get("task_header_benchmark")
            prefix = data["ingest"].get("task_header_prefix", "")
            separator = data["ingest"].get("task_header_separator", "\n\n")
            if self.benchmark == task_benchmark and prefix and observation.startswith(prefix):
                task, marker, rest = observation[len(prefix):].partition(separator)
                if marker:
                    user_text = task.strip()
                    observation = rest
            values[user_source] = user_text
            slot = self.contract.observation_slot(self.benchmark, turn.metadata)
            slot_config = self.contract.input_tag(slot)
            if slot_config["format"] == "json":
                result = self.contract.make_tool_result(observation)
                values[slot_config["source"]] = result
            else:
                values[slot_config["source"]] = observation
            values[bindings["state"]] = self._is_state
        elif mode == "query":
            values[data["query"]["user_source"]] = turn.observation
            values[data["query"]["state_source"]] = self._is_state
            if turn.metadata.get("tool_results") is not None:
                values[bindings["tool_result"]] = turn.metadata["tool_results"]
            if turn.metadata.get("context") is not None:
                values[bindings["context"]] = turn.metadata["context"]
        else:
            raise ValueError(f"Unknown contract input mode {mode!r}")
        return values

    def _contract_prompt_stats(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        tokenizer = getattr(self.llm, "tokenizer", None)
        model = getattr(self.llm, "model", None)
        max_context = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        prompt_tokens = None
        if tokenizer is not None:
            try:
                prompt_tokens = len(tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True))
            except Exception:
                prompt_tokens = None
        length_exceeded = (prompt_tokens + self.max_new_tokens > max_context
                           if prompt_tokens is not None and max_context else None)
        return {"prompt_tokens": prompt_tokens, "max_context_tokens": max_context,
                "length_exceeded": length_exceeded, "truncated": False}

    def _contract_diagnostics(self, response: str, mode: str) -> dict[str, Any]:
        assert self.contract is not None
        result = self.contract.validate(response)
        has_tool_call = result["has_tool_call"]
        parsed_state_tokens = self._state_token_count(result["parsed_is"])
        if mode == "query" and has_tool_call:
            # User-selected policy: no retry; query tool calls count as a format
            # failure even when their XML/JSON is structurally valid.
            result["format_ok"] = False
            result["query_tool_call_is_format_failure"] = True
        else:
            result["query_tool_call_is_format_failure"] = False
        result.update({
            "stray_tool_call_ingest": bool(mode == "ingest" and has_tool_call),
            "tool_call_at_query": bool(mode == "query" and has_tool_call),
            "retry_used": False,
            "interface_mode": self.interface,
            "model_key": self.model_key,
            "prompt_profile": self.prompt_profile,
            "state_token_count": parsed_state_tokens,
            "state_length_exceeded": parsed_state_tokens > self.is_state_max_tokens,
        })
        assert self.contract is not None
        output_cfg = self.contract.data["output_tags"]
        alternatives = result["parsed_outputs"]
        answer_tag = self.contract.data["query"]["answer_tag"]
        tool_call_tag = output_cfg["tool_call_tag"]
        result["parsed_output"] = next(iter(alternatives.get(answer_tag, [])), None)
        result["parsed_tool_call"] = next(iter(alternatives.get(tool_call_tag, [])), None)
        return result

    def _generate_contract(self, turn: Turn, mode: str) -> GenerationRecord:
        assert self.contract is not None
        values = self._contract_values(turn, mode)
        body = (self.contract.build_ingest_input(values) if mode == "ingest"
                else self.contract.build_query_input(values))
        messages = self.contract.build_messages(self.prompt_profile, body)
        stats = self._contract_prompt_stats(messages)
        generated = self.llm.generate(messages, self.max_new_tokens, self.temperature)
        diagnostics = self._contract_diagnostics(generated.response, mode)
        diagnostics.update(stats)
        return GenerationRecord(turn.turn_id, messages, generated.response,
                                generated.generation_latency_ms, strategy_specific=diagnostics)

    def generate(self, turn: Turn, retrieved_context: str) -> GenerationRecord:
        if self.interface == "contract_v1_1":
            return self._generate_contract(turn, "query")
        state = retrieved_context.strip() or "(empty)"
        if turn.role == "query":
            query_instruction = turn.metadata.get("query_instruction")
            instruction = (f"{query_instruction.strip()}\n\n"
                           if query_instruction and query_instruction.strip() else "")
            prompt = (
                "Answer the question using only the memory below. If the memory does not contain "
                "the answer, say \"No information available\". Answer in a few words.\n\n"
                f"{instruction}"
                f"Memory: {state}\n\nQuestion: {turn.observation}\n"
                "Reply in exactly this format: <answer>your answer</answer>")
        else:
            prompt = (
                "You keep a short private memory of the conversation.\n\n"
                f"Current memory: {state}\nNew message: {turn.observation}\n\n"
                "Reply in exactly this format and nothing else:\n"
                "<IS>updated memory containing every fact worth keeping</IS>\n"
                "<answer>your reply to the new message</answer>\n\n"
                "Example\nCurrent memory: (empty)\nNew message: My dog is called Rex.\n"
                "<IS>User's dog is called Rex.</IS>\n<answer>Nice, Rex is a good name.</answer>")
        g = self.llm.generate(prompt, self.max_new_tokens, self.temperature)
        return GenerationRecord(turn.turn_id, prompt, g.response, g.generation_latency_ms)

    def _apply_state(self, turn: Turn, response: str, t0: float, prompt: str = "") -> WriteRecord:
        before = self._is_state
        parsed = self._extract_is_block(response)
        format_ok = parsed is not None and parsed != ""
        self._is_state = self._cap(parsed) if format_ok else before
        return WriteRecord(turn.turn_id, f"is_state_{turn.turn_id}", self._is_state, "mem1_is",
                           (time.perf_counter() - t0) * 1000,
                           {"is_state_before": before, "is_state_after": self._is_state,
                            "format_ok": format_ok})

    def observe(self, turn: Turn) -> tuple[list[WriteRecord], Optional[GenerationRecord]]:
        if self.interface == "contract_v1_1":
            t0 = time.perf_counter()
            generation = self._generate_contract(turn, "ingest")
            write = self._apply_contract_state(turn, generation, t0)
            return [write], generation
        t0 = time.perf_counter()
        state = self._is_state.strip() or "(empty)"
        prompt = (
            "You keep a short private memory of a long conversation.\n\n"
            f"Current memory: {state}\nNew message: {turn.observation}\n\n"
            "Write the updated memory: keep every fact worth remembering (people, events, dates, "
            f"preferences) from the current memory and the new message, in under "
            f"{self.is_state_max_tokens} words.\n"
            "Reply in exactly this format and nothing else:\n<IS>updated memory</IS>")
        g = self.llm.generate(prompt, self.max_new_tokens, self.temperature)
        write = self._apply_state(turn, g.response, t0)
        return [write], GenerationRecord(turn.turn_id, prompt, g.response, g.generation_latency_ms)

    def write(self, turn: Turn, generation: GenerationRecord) -> list[WriteRecord]:
        if self.interface == "contract_v1_1":
            return [self._apply_contract_state(turn, generation, time.perf_counter())]
        return [self._apply_state(turn, generation.response, time.perf_counter())]

    def _apply_contract_state(self, turn: Turn, generation: GenerationRecord,
                              t0: float) -> WriteRecord:
        details = generation.strategy_specific
        previous = self._is_state
        parsed = details.get("parsed_is", "")
        # Match the contract's failure rule: only exactly one nonempty state
        # block may replace the previous working state.
        state_ok = details.get("n_is") == 1 and bool(parsed.strip())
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

    def get_state_snapshot(self) -> dict[str, Any]:
        return {"is_state": self._is_state, "is_state_tokens": _approx_token_count(self._is_state)}

    def export_state(self, out_dir) -> None:
        from pathlib import Path
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "state.json").write_text(json.dumps({"is_state": self._is_state}), encoding="utf-8")

    def restore_state(self, in_dir) -> None:
        from pathlib import Path
        payload = json.loads((Path(in_dir) / "state.json").read_text(encoding="utf-8"))
        self._is_state = str(payload.get("is_state", ""))


def build_mem1_agent(llm: LLMBackend, params: dict[str, Any], registry_content: Optional[dict[str, Any]],
                     project_root: str | Path, benchmark: str, temperature: float) -> MEM1Agent:
    """Construct legacy MEM1 by default, or contract mode from the model registry."""
    model_params = registry_content.get("mem1", {}) if registry_content else {}
    interface = model_params.get("interface", "legacy_prompt")
    max_state = params.get("is_state_max_tokens", 512)
    max_new = params.get("max_new_tokens", 320)
    if interface == "legacy_prompt":
        return MEM1Agent(llm, max_state, max_new, temperature)
    if interface != "contract_v1_1":
        raise ValueError(f"Unsupported MEM1 interface {interface!r}")
    contract_path = Path(model_params["contract_file"])
    if not contract_path.is_absolute():
        contract_path = Path(project_root) / contract_path
    contract = Mem1Contract.load(contract_path)
    model_key = registry_content["agents"]["mem1"]
    return MEM1Agent(
        llm, max_state, max_new, temperature,
        interface=interface, contract=contract,
        prompt_profile=model_params.get("prompt_profile", "tuned"),
        benchmark=benchmark, model_key=model_key)
