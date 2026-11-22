"""MEM1-style agent: one compact <IS> working-state string rewritten by the model.

Ingest turn : one LLM call rewrites <IS> to include the new message (observe).
Query turn  : the post-ingest <IS> is the context; the answer is generated; the state is NOT
              updated (query turns never call write), so every question sees the same memory.
Legacy turn : answer + updated <IS> in one response, parsed in write().
A failed parse keeps the previous state and logs format_ok=False (never saves refusals as memory).
"""
from __future__ import annotations

import time
from typing import Any, Optional

from agents.base import GenerationRecord, MemoryAgent, RetrievalRecord, WriteRecord
from llm.qwen_wrapper import LLMBackend
from schema.task_session import Turn


def _approx_token_count(text: str) -> int:
    return len(text.split())


class MEM1Agent(MemoryAgent):
    strategy_name = "mem1"

    def __init__(self, llm: LLMBackend, is_state_max_tokens: int = 512,
                 max_new_tokens: int = 512, temperature: float = 0.0):
        self.llm = llm
        self.is_state_max_tokens = is_state_max_tokens
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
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
            {"is_state_before": ctx, "is_state_tokens": _approx_token_count(ctx)})
        return ctx, record

    def generate(self, turn: Turn, retrieved_context: str) -> GenerationRecord:
        state = retrieved_context.strip() or "(empty)"
        if turn.role == "query":
            prompt = (
                "Answer the question using only the memory below. If the memory does not contain "
                "the answer, say \"No information available\". Answer in a few words.\n\n"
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
        return [self._apply_state(turn, generation.response, time.perf_counter())]

    def get_state_snapshot(self) -> dict[str, Any]:
        return {"is_state": self._is_state, "is_state_tokens": _approx_token_count(self._is_state)}
